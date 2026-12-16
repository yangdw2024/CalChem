//! Tensor-free, Schwarz-screened quantum-mechanical solute potential and reaction-field
//! operator evaluation using McMurchie-Davidson Hermite contraction.
//!
//! Eliminates the legacy $O(N_{\text{tess}} N_{\text{ao}}^2)$ dense `v_tessera_ao` tensor
//! (which consumed `2.2 GiB` on 36-atom systems and OOM'd above ~80 atoms) in favor of
//! $O(N_{\text{pair}})$ compact Hermite shell-pair tables (`<= 5 MiB` for 36 atoms,
//! `<= 20 MiB` for 183 atoms) contracted directly on-the-fly in parallel across shell pairs.

use std::f64::consts::PI;
use std::sync::{Arc, OnceLock};

use calchem_basis::BasisSet;
use calchem_int::boys::boys_batch;
use calchem_int::cosx::{eval_md_r0, hermite_tuv_idx, n_hermite_terms};
use calchem_int::primitive::GaussianPair;
use calchem_model::{CalcError, Molecule};
use calchem_tensor::{Matrix2D, gemm_nn_into, gemm_nt_into};
use rayon::prelude::*;

use crate::cavity::MolecularCavity;
use crate::matrix::BoundaryMatrix;

/// Maximum number of 3D Hermite components for up to F+F (`l_sum <= 6`: `7*8*9/6 = 84`).
const MAX_HERMITE_TERMS: usize = 84;
/// Maximum number of AO component pairs in a single shell pair (`10 x 10 = 100` for F+F).
const MAX_SHELL_PAIR_COMPS: usize = 100;

/// Builds 1D McMurchie-Davidson expansion coefficients $E_t^{i, j}$ for $0 \le i \le l_a$,
/// $0 \le j \le l_b$, $0 \le t \le i + j$, returning `e[(i * (lb + 1) + j) * (max_t + 1) + t]`.
fn hermite_1d_table(la: usize, lb: usize, pa: f64, pb: f64, gamma: f64) -> Vec<f64> {
    let max_t = la + lb;
    let stride_t = max_t + 1;
    let stride_j = lb + 1;
    let mut e = vec![0.0f64; (la + 1) * stride_j * stride_t];
    let inv_2g = 0.5 / gamma;

    e[0] = 1.0;
    for i in 0..la {
        let src_base = i * stride_j * stride_t;
        let dst_base = (i + 1) * stride_j * stride_t;
        for t in 0..=i + 1 {
            let mut val = pa * e[src_base + t];
            if t >= 1 {
                val += inv_2g * e[src_base + (t - 1)];
            }
            if t < i {
                val += ((t + 1) as f64) * e[src_base + (t + 1)];
            }
            e[dst_base + t] = val;
        }
    }

    for i in 0..=la {
        for j in 0..lb {
            let src_base = (i * stride_j + j) * stride_t;
            let dst_base = (i * stride_j + (j + 1)) * stride_t;
            for t in 0..=(i + j + 1) {
                let mut val = pb * e[src_base + t];
                if t >= 1 {
                    val += inv_2g * e[src_base + (t - 1)];
                }
                if t < i + j {
                    val += ((t + 1) as f64) * e[src_base + (t + 1)];
                }
                e[dst_base + t] = val;
            }
        }
    }
    e
}

/// Compact sparse entry `(comp_idx, tuv_idx, weight * E_t * E_u * E_v)`.
#[derive(Debug, Clone, Copy)]
struct HermiteEntry {
    comp_idx: u8,
    tuv_idx: u8,
    coeff: f64,
}

/// Precomputed primitive pair in Hermite basis (tessera-independent).
#[derive(Debug, Clone)]
struct PrimHermitePair {
    gamma: f64,
    p_center: [f64; 3],
    /// `(2 * PI / gamma) * kab`.
    prefac: f64,
    entries: Vec<HermiteEntry>,
}

/// Schwarz/overlap-screened contracted shell pair.
#[derive(Debug, Clone)]
struct ScreenedShellPair {
    sh_a_ao: usize,
    sh_b_ao: usize,
    n_a: usize,
    n_b: usize,
    same_shell: bool,
    l_sum: usize,
    n_herm: usize,
    prims: Vec<PrimHermitePair>,
}

/// Fast scalar Boys $F_0(T)$ for the dominant `ss` (`l_sum == 0`) shell-pair path.
#[inline(always)]
fn boys0_fast(t: f64) -> f64 {
    if t > 36.0 {
        0.5 * (PI / t).sqrt()
    } else if t < 1e-12 {
        1.0 - t / 3.0
    } else {
        let mut buf = [0.0f64; 1];
        boys_batch(0, t, &mut buf);
        buf[0]
    }
}

const MAX_PACKED_V_CACHE_BYTES: usize = 1280 * 1024 * 1024;

#[derive(Debug, Clone, Copy)]
struct PackedPairSpan {
    sh_a_ao: usize,
    sh_b_ao: usize,
    n_a: usize,
    n_b: usize,
    same_shell: bool,
    offset: usize,
}

#[derive(Debug, Clone)]
struct PackedTesseraV {
    n_packed: usize,
    spans: Vec<PackedPairSpan>,
    /// Row-major `(n_packed x n_tesserae)` cache storing `V_{k, p}`.
    v_mat: Vec<f64>,
}

/// Tensor-free cavity potential operator engine.
///
/// Stores nuclear potentials $V_k^{\text{nuc}}$, tessera coordinates $\mathbf{s}_k$,
/// overlap-screened Hermite shell-pair tables, and a lazily-built packed tessera
/// integral table $V_{k,p}$ (`<= 1.25 GiB`) for BLAS/GEMM-accelerated SCF & CPKS contractions.
#[derive(Debug, Clone)]
pub struct CavityPotentialEngine {
    pub n_tesserae: usize,
    pub n_ao: usize,
    /// Nuclear electrostatic potential at each tessera (Hartree / e).
    pub v_nuc: Vec<f64>,
    /// Tessera Cartesian coordinates (Bohr).
    tessera_coords: Vec<[f64; 3]>,
    /// Overlap-screened shell pairs with precomputed Hermite expansion tables.
    shell_pairs: Vec<ScreenedShellPair>,
    /// Lazy packed `(n_packed x n_tesserae)` integral table shared across clones.
    v_cache: Arc<OnceLock<Option<PackedTesseraV>>>,
}

impl CavityPotentialEngine {
    /// Builds the tensor-free potential engine for a given molecule, basis set, and cavity.
    pub fn build(
        mol: &Molecule,
        basis: &BasisSet,
        cavity: &MolecularCavity,
    ) -> Result<Self, CalcError> {
        let n_tesserae = cavity.n_tesserae();
        let n_ao = basis.n_ao;

        if n_tesserae == 0 {
            return Err(CalcError::InvalidMolecule("Empty cavity tesserae".into()));
        }

        // 1. Nuclear potential at each tessera: V_k^nuc = sum_A Z_eff(A) / |s_k - R_A|
        let nuclei: Vec<([f64; 3], f64)> = mol
            .atoms
            .iter()
            .enumerate()
            .map(|(i, a)| (a.position_bohr, basis.effective_nuclear_charge(mol, i)))
            .collect();

        let tessera_coords: Vec<[f64; 3]> = cavity.tesserae.iter().map(|t| t.position_bohr).collect();

        let v_nuc: Vec<f64> = tessera_coords
            .iter()
            .map(|&s| {
                let mut v = 0.0;
                for &(r_a, z_a) in &nuclei {
                    let d = ((s[0] - r_a[0]).powi(2)
                        + (s[1] - r_a[1]).powi(2)
                        + (s[2] - r_a[2]).powi(2))
                    .sqrt()
                    .max(1e-10);
                    v += z_a / d;
                }
                v
            })
            .collect();

        // 2. Precompute overlap-screened Hermite shell pairs (parallel over outer shell index)
        let n_shells = basis.shells.len();
        let shell_pairs: Vec<ScreenedShellPair> = (0..n_shells)
            .into_par_iter()
            .flat_map_iter(|ia_sh| {
                let sh_a = &basis.shells[ia_sh];
                let comps_a = sh_a.components();
                let l_a = sh_a.shell_type.angular_momentum() as usize;
                let n_a = comps_a.len();
                let mut local_pairs = Vec::new();

                for sh_b in basis.shells.iter().skip(ia_sh) {
                    let comps_b = sh_b.components();
                    let l_b = sh_b.shell_type.angular_momentum() as usize;
                    let n_b = comps_b.len();
                    let l_sum = l_a + l_b;
                    let n_herm = n_hermite_terms(l_sum);
                    debug_assert!(n_herm <= MAX_HERMITE_TERMS);
                    debug_assert!(n_a * n_b <= MAX_SHELL_PAIR_COMPS);
                    let same_shell = std::ptr::eq(sh_a, sh_b);
                    let stride_t = l_sum + 1;
                    let stride_j = l_b + 1;

                    let mut prims = Vec::new();
                    for (pa_idx, pa) in sh_a.primitives.iter().enumerate() {
                        for (pb_idx, pb) in sh_b.primitives.iter().enumerate() {
                            let pair = GaussianPair::new(
                                pa.exponent,
                                sh_a.center,
                                pb.exponent,
                                sh_b.center,
                            );
                            if pair.kab < 1e-14 {
                                continue;
                            }
                            let prefac = (2.0 * PI / pair.gamma) * pair.kab;
                            let ex = hermite_1d_table(l_a, l_b, pair.pa[0], pair.pb[0], pair.gamma);
                            let ey = hermite_1d_table(l_a, l_b, pair.pa[1], pair.pb[1], pair.gamma);
                            let ez = hermite_1d_table(l_a, l_b, pair.pa[2], pair.pb[2], pair.gamma);

                            let mut entries = Vec::new();
                            for (ia, &ca) in comps_a.iter().enumerate() {
                                let norm_a = sh_a.primitive_norm_for(pa_idx, ca);
                                let (lax, lay, laz) =
                                    (ca[0] as usize, ca[1] as usize, ca[2] as usize);
                                for (ib, &cb) in comps_b.iter().enumerate() {
                                    let norm_b = sh_b.primitive_norm_for(pb_idx, cb);
                                    let weight = pa.coeff * pb.coeff * norm_a * norm_b;
                                    if (weight * pair.kab).abs() < 1e-15 {
                                        continue;
                                    }
                                    let (lbx, lby, lbz) =
                                        (cb[0] as usize, cb[1] as usize, cb[2] as usize);
                                    let comp_idx = (ia * n_b + ib) as u8;
                                    let bx = (lax * stride_j + lbx) * stride_t;
                                    let by = (lay * stride_j + lby) * stride_t;
                                    let bz = (laz * stride_j + lbz) * stride_t;

                                    for t in 0..=(lax + lbx) {
                                        let et = ex[bx + t];
                                        if et == 0.0 {
                                            continue;
                                        }
                                        let w_et = weight * et;
                                        for u in 0..=(lay + lby) {
                                            let eu = ey[by + u];
                                            if eu == 0.0 {
                                                continue;
                                            }
                                            let w_etu = w_et * eu;
                                            for v in 0..=(laz + lbz) {
                                                let ev = ez[bz + v];
                                                if ev == 0.0 {
                                                    continue;
                                                }
                                                let coeff = w_etu * ev;
                                                if (coeff * pair.kab).abs() >= 1e-16 {
                                                    entries.push(HermiteEntry {
                                                        comp_idx,
                                                        tuv_idx: hermite_tuv_idx(t, u, v) as u8,
                                                        coeff,
                                                    });
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            if !entries.is_empty() {
                                prims.push(PrimHermitePair {
                                    gamma: pair.gamma,
                                    p_center: pair.p,
                                    prefac,
                                    entries,
                                });
                            }
                        }
                    }
                    if !prims.is_empty() {
                        local_pairs.push(ScreenedShellPair {
                            sh_a_ao: sh_a.ao_offset,
                            sh_b_ao: sh_b.ao_offset,
                            n_a,
                            n_b,
                            same_shell,
                            l_sum,
                            n_herm,
                            prims,
                        });
                    }
                }
                local_pairs
            })
            .collect();

        Ok(Self {
            n_tesserae,
            n_ao,
            v_nuc,
            tessera_coords,
            shell_pairs,
            v_cache: Arc::new(OnceLock::new()),
        })
    }

    fn build_packed_v_cache(&self) -> Option<PackedTesseraV> {
        let n_tess = self.n_tesserae;
        if n_tess == 0 || self.shell_pairs.is_empty() {
            return None;
        }
        let mut spans = Vec::with_capacity(self.shell_pairs.len());
        let mut n_packed = 0usize;
        for sp in &self.shell_pairs {
            spans.push(PackedPairSpan {
                sh_a_ao: sp.sh_a_ao,
                sh_b_ao: sp.sh_b_ao,
                n_a: sp.n_a,
                n_b: sp.n_b,
                same_shell: sp.same_shell,
                offset: n_packed,
            });
            n_packed = n_packed.saturating_add(sp.n_a * sp.n_b);
        }
        if n_packed == 0 {
            return None;
        }
        let bytes = n_packed
            .checked_mul(n_tess)
            .and_then(|n| n.checked_mul(std::mem::size_of::<f64>()))?;
        if bytes > MAX_PACKED_V_CACHE_BYTES {
            return None;
        }

        let mut v_mat = vec![0.0f64; n_packed * n_tess];
        let slices: Vec<&mut [f64]> = {
            let mut out = Vec::with_capacity(self.shell_pairs.len());
            let mut rem = v_mat.as_mut_slice();
            for sp in &self.shell_pairs {
                let len = sp.n_a * sp.n_b * n_tess;
                let (head, tail) = rem.split_at_mut(len);
                out.push(head);
                rem = tail;
            }
            out
        };
        let coords = &self.tessera_coords;
        slices
            .into_par_iter()
            .zip(self.shell_pairs.par_iter())
            .for_each(|(sp_v, sp)| {
                let mut r_buf = [0.0f64; MAX_HERMITE_TERMS];
                for pr in &sp.prims {
                    if pr.entries.is_empty() {
                        continue;
                    }
                    let [px, py, pz] = pr.p_center;
                    if sp.l_sum == 0 {
                        let coeff_sum: f64 = pr.entries.iter().map(|e| e.coeff).sum();
                        let scale = coeff_sum * pr.prefac;
                        if scale.abs() < 1e-18 {
                            continue;
                        }
                        let g = pr.gamma;
                        for (k, &s_k) in coords.iter().enumerate() {
                            let dx = px - s_k[0];
                            let dy = py - s_k[1];
                            let dz = pz - s_k[2];
                            sp_v[k] += scale * boys0_fast(g * (dx * dx + dy * dy + dz * dz));
                        }
                    } else {
                        for (k, &s_k) in coords.iter().enumerate() {
                            let pc = [px - s_k[0], py - s_k[1], pz - s_k[2]];
                            eval_md_r0(sp.l_sum, pr.gamma, pr.prefac, pc, None, &mut r_buf);
                            for e in &pr.entries {
                                sp_v[(e.comp_idx as usize) * n_tess + k] +=
                                    e.coeff * r_buf[e.tuv_idx as usize];
                            }
                        }
                    }
                }
            });

        Some(PackedTesseraV {
            n_packed,
            spans,
            v_mat,
        })
    }

    #[inline]
    fn get_or_init_v_cache(&self) -> Option<&PackedTesseraV> {
        self.v_cache
            .get_or_init(|| self.build_packed_v_cache())
            .as_ref()
    }

    fn pack_sym_density(cache: &PackedTesseraV, p_data: &[f64], n_ao: usize, sign: f64, out: &mut [f64]) {
        for sp in &cache.spans {
            let sym = if sp.same_shell { sign } else { 2.0 * sign };
            for ia in 0..sp.n_a {
                let row = (sp.sh_a_ao + ia) * n_ao + sp.sh_b_ao;
                let dst = sp.offset + ia * sp.n_b;
                for ib in 0..sp.n_b {
                    out[dst + ib] = sym * p_data[row + ib];
                }
            }
        }
    }

    fn scatter_packed_rf(cache: &PackedTesseraV, blks: &[f64], n_ao: usize) -> Matrix2D {
        let mut v_rf_data = vec![0.0f64; n_ao * n_ao];
        for sp in &cache.spans {
            for ia in 0..sp.n_a {
                let mu = sp.sh_a_ao + ia;
                for ib in 0..sp.n_b {
                    let nu = sp.sh_b_ao + ib;
                    let val = blks[sp.offset + ia * sp.n_b + ib];
                    v_rf_data[mu * n_ao + nu] += val;
                    if !sp.same_shell {
                        v_rf_data[nu * n_ao + mu] += val;
                    }
                }
            }
        }
        Matrix2D {
            rows: n_ao,
            cols: n_ao,
            data: v_rf_data,
        }
    }

    /// Returns the approximate heap memory footprint of this engine in bytes.
    pub fn estimated_memory_bytes(&self) -> usize {
        let mut bytes = self.v_nuc.len() * std::mem::size_of::<f64>()
            + self.tessera_coords.len() * std::mem::size_of::<[f64; 3]>()
            + self.shell_pairs.len() * std::mem::size_of::<ScreenedShellPair>();
        for sp in &self.shell_pairs {
            bytes += sp.prims.len() * std::mem::size_of::<PrimHermitePair>();
            for pr in &sp.prims {
                bytes += pr.entries.len() * std::mem::size_of::<HermiteEntry>();
            }
        }
        if let Some(Some(cache)) = self.v_cache.get() {
            bytes += cache.v_mat.len() * std::mem::size_of::<f64>()
                + cache.spans.len() * std::mem::size_of::<PackedPairSpan>();
        }
        bytes
    }

    /// Evaluates the electronic potential $V_k^{\text{el}}[P] = \sum_{\mu\nu} P_{\mu\nu} V_{k, \mu\nu}$
    /// at all tesserae from the total density matrix `p`, using `PackedTesseraV` when within memory budget.
    pub fn compute_electronic_potential(&self, p: &Matrix2D) -> Vec<f64> {
        let n_ao = self.n_ao;
        let n_tess = self.n_tesserae;
        let p_data = &p.data;

        if let Some(cache) = self.get_or_init_v_cache() {
            let mut p_packed = vec![0.0f64; cache.n_packed];
            Self::pack_sym_density(cache, p_data, n_ao, 1.0, &mut p_packed);
            let n_threads = rayon::current_num_threads().max(1);
            let chunk_p = (cache.n_packed / (n_threads * 4)).clamp(256, cache.n_packed.max(256));
            return (0..cache.n_packed)
                .into_par_iter()
                .step_by(chunk_p)
                .map(|p0| {
                    let p1 = (p0 + chunk_p).min(cache.n_packed);
                    let mut v_loc = vec![0.0f64; n_tess];
                    gemm_nn_into(
                        1,
                        n_tess,
                        p1 - p0,
                        &p_packed[p0..p1],
                        &cache.v_mat[p0 * n_tess..p1 * n_tess],
                        &mut v_loc,
                    );
                    v_loc
                })
                .reduce(
                    || vec![0.0f64; n_tess],
                    |mut acc, local| {
                        for k in 0..n_tess {
                            acc[k] += local[k];
                        }
                        acc
                    },
                );
        }

        let coords = &self.tessera_coords;

        self.shell_pairs
            .par_iter()
            .fold(
                || vec![0.0f64; n_tess],
                |mut v_el, sp| {
                    let sym = if sp.same_shell { 1.0 } else { 2.0 };
                    let mut p_blk = [0.0f64; MAX_SHELL_PAIR_COMPS];
                    let mut p_max = 0.0f64;
                    for ia in 0..sp.n_a {
                        let row = (sp.sh_a_ao + ia) * n_ao + sp.sh_b_ao;
                        let dst = ia * sp.n_b;
                        for ib in 0..sp.n_b {
                            let val = sym * p_data[row + ib];
                            p_blk[dst + ib] = val;
                            p_max = p_max.max(val.abs());
                        }
                    }
                    if p_max < 1e-16 {
                        return v_el;
                    }

                    let mut m_tuv = [0.0f64; MAX_HERMITE_TERMS];
                    let mut r_buf = [0.0f64; MAX_HERMITE_TERMS];
                    for pr in &sp.prims {
                        for m in &mut m_tuv[..sp.n_herm] {
                            *m = 0.0;
                        }
                        for e in &pr.entries {
                            m_tuv[e.tuv_idx as usize] += p_blk[e.comp_idx as usize] * e.coeff;
                        }
                        let mut m_max = 0.0f64;
                        for &m in &m_tuv[..sp.n_herm] {
                            m_max = m_max.max(m.abs());
                        }
                        if m_max * pr.prefac.abs() < 1e-16 {
                            continue;
                        }

                        if sp.l_sum == 0 {
                            let scale = m_tuv[0] * pr.prefac;
                            let [px, py, pz] = pr.p_center;
                            let g = pr.gamma;
                            for (k, &s_k) in coords.iter().enumerate() {
                                let dx = px - s_k[0];
                                let dy = py - s_k[1];
                                let dz = pz - s_k[2];
                                let t = g * (dx * dx + dy * dy + dz * dz);
                                v_el[k] += scale * boys0_fast(t);
                            }
                        } else {
                            let [px, py, pz] = pr.p_center;
                            for (k, &s_k) in coords.iter().enumerate() {
                                let pc = [px - s_k[0], py - s_k[1], pz - s_k[2]];
                                eval_md_r0(sp.l_sum, pr.gamma, pr.prefac, pc, None, &mut r_buf);
                                let mut dot = 0.0;
                                for idx in 0..sp.n_herm {
                                    dot += m_tuv[idx] * r_buf[idx];
                                }
                                v_el[k] += dot;
                            }
                        }
                    }
                    v_el
                },
            )
            .reduce(
                || vec![0.0f64; n_tess],
                |mut acc, local| {
                    for k in 0..n_tess {
                        acc[k] += local[k];
                    }
                    acc
                },
            )
    }

    /// Evaluates total solute electrostatic potential $V_k^{\text{solute}} = V_k^{\text{nuc}} - V_k^{\text{el}}[P]$.
    pub fn compute_solute_potential(&self, p: &Matrix2D) -> Vec<f64> {
        let v_el = self.compute_electronic_potential(p);
        self.v_nuc
            .iter()
            .zip(v_el.iter())
            .map(|(&vn, &ve)| vn - ve)
            .collect()
    }

    /// Builds the reaction field Fock matrix $V^{\text{RF}}_{\mu\nu} = -\sum_k q_k V_{k, \mu\nu}$
    /// without materializing $V_{k,\mu\nu}$.
    pub fn compute_reaction_field_matrix(&self, q: &[f64]) -> Matrix2D {
        let n_ao = self.n_ao;
        let n_tess = self.n_tesserae;
        let q_slice = &q[..n_tess];

        if let Some(cache) = self.get_or_init_v_cache() {
            if q_slice.iter().all(|&qk| qk.abs() < 1e-18) {
                return Matrix2D::zeros(n_ao, n_ao);
            }
            let neg_q: Vec<f64> = q_slice.iter().map(|&qk| -qk).collect();
            let mut blks = vec![0.0f64; cache.n_packed];
            let n_threads = rayon::current_num_threads().max(1);
            let chunk_p = (cache.n_packed / (n_threads * 4)).clamp(256, cache.n_packed.max(256));
            blks.par_chunks_mut(chunk_p).enumerate().for_each(|(ci, blk_chunk)| {
                let p0 = ci * chunk_p;
                let p1 = p0 + blk_chunk.len();
                gemm_nt_into(
                    1,
                    p1 - p0,
                    n_tess,
                    &neg_q,
                    &cache.v_mat[p0 * n_tess..p1 * n_tess],
                    blk_chunk,
                );
            });
            return Self::scatter_packed_rf(cache, &blks, n_ao);
        }

        let coords = &self.tessera_coords;

        // Pre-filter active tesserae with non-negligible charges
        let active_q: Vec<([f64; 3], f64)> = coords
            .iter()
            .zip(q_slice.iter())
            .filter_map(|(&c, &qk)| (qk.abs() >= 1e-18).then_some((c, qk)))
            .collect();

        let pair_blocks: Vec<(usize, usize, usize, usize, bool, Vec<f64>)> = self
            .shell_pairs
            .par_iter()
            .map(|sp| {
                let mut blk = vec![0.0f64; sp.n_a * sp.n_b];
                if active_q.is_empty() {
                    return (sp.sh_a_ao, sp.sh_b_ao, sp.n_a, sp.n_b, sp.same_shell, blk);
                }

                let mut h_tuv = [0.0f64; MAX_HERMITE_TERMS];
                let mut r_buf = [0.0f64; MAX_HERMITE_TERMS];
                for pr in &sp.prims {
                    for h in &mut h_tuv[..sp.n_herm] {
                        *h = 0.0;
                    }
                    let [px, py, pz] = pr.p_center;
                    if sp.l_sum == 0 {
                        let g = pr.gamma;
                        let mut acc = 0.0;
                        for &(s_k, qk) in &active_q {
                            let dx = px - s_k[0];
                            let dy = py - s_k[1];
                            let dz = pz - s_k[2];
                            let t = g * (dx * dx + dy * dy + dz * dz);
                            acc += qk * boys0_fast(t);
                        }
                        h_tuv[0] = -acc * pr.prefac;
                    } else {
                        for &(s_k, qk) in &active_q {
                            let pc = [px - s_k[0], py - s_k[1], pz - s_k[2]];
                            eval_md_r0(sp.l_sum, pr.gamma, pr.prefac, pc, None, &mut r_buf);
                            for idx in 0..sp.n_herm {
                                h_tuv[idx] -= qk * r_buf[idx];
                            }
                        }
                    }

                    for e in &pr.entries {
                        blk[e.comp_idx as usize] += e.coeff * h_tuv[e.tuv_idx as usize];
                    }
                }
                (sp.sh_a_ao, sp.sh_b_ao, sp.n_a, sp.n_b, sp.same_shell, blk)
            })
            .collect();

        let mut v_rf_data = vec![0.0f64; n_ao * n_ao];
        for (ao_a, ao_b, n_a, n_b, same_shell, blk) in pair_blocks {
            for ia in 0..n_a {
                let mu = ao_a + ia;
                for ib in 0..n_b {
                    let nu = ao_b + ib;
                    let val = blk[ia * n_b + ib];
                    v_rf_data[mu * n_ao + nu] += val;
                    if !same_shell {
                        v_rf_data[nu * n_ao + mu] += val;
                    }
                }
            }
        }

        Matrix2D {
            rows: n_ao,
            cols: n_ao,
            data: v_rf_data,
        }
    }

    /// Evaluates batched linear-response reaction-field matrices $V^{\text{RF}}[D_{\text{sym}}]$
    /// for traceless symmetric transition densities (`solute_net_charge = None`).
    ///
    /// Evaluates each Hermite $R_{tuv}^{(0)}$ integral once per tessera and contracts across
    /// all `B = d_sym_list.len()` trial vectors simultaneously.
    pub fn contract_lr_response_batch(
        &self,
        response_boundary: &BoundaryMatrix,
        matrix_scale: f64,
        d_sym_list: &[Matrix2D],
    ) -> Vec<Matrix2D> {
        if d_sym_list.is_empty() {
            return Vec::new();
        }
        let n_ao = self.n_ao;
        let n_tess = self.n_tesserae;
        let n_vecs = d_sym_list.len();

        for d_sym in d_sym_list {
            assert_eq!(d_sym.rows, n_ao, "LR-PCM transition density rows mismatch");
            assert_eq!(d_sym.cols, n_ao, "LR-PCM transition density cols mismatch");
        }
        if matrix_scale.abs() < 1e-18 {
            return (0..n_vecs).map(|_| Matrix2D::zeros(n_ao, n_ao)).collect();
        }

        let dv_pack: Vec<f64> = if let Some(cache) = self.get_or_init_v_cache() {
            let n_packed = cache.n_packed;
            let mut d_packed = vec![0.0f64; n_vecs * n_packed];
            d_packed
                .par_chunks_exact_mut(n_packed)
                .zip(d_sym_list.par_iter())
                .for_each(|(dst, d_sym)| {
                    Self::pack_sym_density(cache, &d_sym.data, n_ao, -1.0, dst);
                });

            let n_threads = rayon::current_num_threads().max(1);
            if n_vecs >= n_threads {
                let mut dv = vec![0.0f64; n_vecs * n_tess];
                let v_chunk = n_vecs.div_ceil(n_threads).max(1);
                dv.par_chunks_mut(v_chunk * n_tess)
                    .zip(d_packed.par_chunks(v_chunk * n_packed))
                    .for_each(|(dv_ch, d_ch)| {
                        let vc = d_ch.len() / n_packed;
                        gemm_nn_into(vc, n_tess, n_packed, d_ch, &cache.v_mat, dv_ch);
                    });
                dv
            } else {
                let chunk_p = (n_packed / (n_threads * 2)).clamp(256, n_packed.max(256));
                (0..n_packed)
                    .into_par_iter()
                    .step_by(chunk_p)
                    .map(|p0| {
                        let p1 = (p0 + chunk_p).min(n_packed);
                        let p_len = p1 - p0;
                        let mut d_sub = vec![0.0f64; n_vecs * p_len];
                        for v_idx in 0..n_vecs {
                            d_sub[v_idx * p_len..(v_idx + 1) * p_len]
                                .copy_from_slice(&d_packed[v_idx * n_packed + p0..v_idx * n_packed + p1]);
                        }
                        let mut dv_loc = vec![0.0f64; n_vecs * n_tess];
                        gemm_nn_into(
                            n_vecs,
                            n_tess,
                            p_len,
                            &d_sub,
                            &cache.v_mat[p0 * n_tess..p1 * n_tess],
                            &mut dv_loc,
                        );
                        dv_loc
                    })
                    .reduce(
                        || vec![0.0f64; n_vecs * n_tess],
                        |mut acc, local| {
                            for i in 0..acc.len() {
                                acc[i] += local[i];
                            }
                            acc
                        },
                    )
            }
        } else {
            let coords = &self.tessera_coords;
            // Pass 1: delta_V[v][k] = -sum_{mu,nu} D_sym[v][mu,nu] V_{k, mu nu}
            self.shell_pairs
                .par_iter()
                .fold(
                    || vec![0.0f64; n_vecs * n_tess],
                    |mut dv, sp| {
                        let sym = if sp.same_shell { -1.0 } else { -2.0 };
                        let n_comps = sp.n_a * sp.n_b;
                        let mut d_blks = vec![0.0f64; n_vecs * n_comps];
                        let mut d_max = 0.0f64;
                        for (v_idx, d_sym) in d_sym_list.iter().enumerate() {
                            let base_v = v_idx * n_comps;
                            for ia in 0..sp.n_a {
                                let row = (sp.sh_a_ao + ia) * n_ao + sp.sh_b_ao;
                                let dst = base_v + ia * sp.n_b;
                                for ib in 0..sp.n_b {
                                    let val = sym * d_sym.data[row + ib];
                                    d_blks[dst + ib] = val;
                                    d_max = d_max.max(val.abs());
                                }
                            }
                        }
                        if d_max < 1e-16 {
                            return dv;
                        }

                        let mut m_tuv = vec![0.0f64; n_vecs * sp.n_herm];
                        let mut r_buf = [0.0f64; MAX_HERMITE_TERMS];
                        for pr in &sp.prims {
                            m_tuv.fill(0.0);
                            for v_idx in 0..n_vecs {
                                let d_v = &d_blks[v_idx * n_comps..(v_idx + 1) * n_comps];
                                let m_v = &mut m_tuv[v_idx * sp.n_herm..(v_idx + 1) * sp.n_herm];
                                for e in &pr.entries {
                                    m_v[e.tuv_idx as usize] += d_v[e.comp_idx as usize] * e.coeff;
                                }
                            }
                            let mut m_max = 0.0f64;
                            for &m in &m_tuv {
                                m_max = m_max.max(m.abs());
                            }
                            if m_max * pr.prefac.abs() < 1e-16 {
                                continue;
                            }

                            let [px, py, pz] = pr.p_center;
                            if sp.l_sum == 0 {
                                let g = pr.gamma;
                                let pre = pr.prefac;
                                for (k, &s_k) in coords.iter().enumerate() {
                                    let dx = px - s_k[0];
                                    let dy = py - s_k[1];
                                    let dz = pz - s_k[2];
                                    let f0 = pre * boys0_fast(g * (dx * dx + dy * dy + dz * dz));
                                    for v_idx in 0..n_vecs {
                                        dv[v_idx * n_tess + k] += m_tuv[v_idx] * f0;
                                    }
                                }
                            } else {
                                for (k, &s_k) in coords.iter().enumerate() {
                                    let pc = [px - s_k[0], py - s_k[1], pz - s_k[2]];
                                    eval_md_r0(sp.l_sum, pr.gamma, pr.prefac, pc, None, &mut r_buf);
                                    for v_idx in 0..n_vecs {
                                        let m_v = &m_tuv[v_idx * sp.n_herm..(v_idx + 1) * sp.n_herm];
                                        let mut dot = 0.0;
                                        for idx in 0..sp.n_herm {
                                            dot += m_v[idx] * r_buf[idx];
                                        }
                                        dv[v_idx * n_tess + k] += dot;
                                    }
                                }
                            }
                        }
                        dv
                    },
                )
                .reduce(
                    || vec![0.0f64; n_vecs * n_tess],
                    |mut acc, local| {
                        for i in 0..acc.len() {
                            acc[i] += local[i];
                        }
                        acc
                    },
                )
        };

        // Solve boundary equations for each vector in parallel (solute_net_charge = None)
        let q_rows: Vec<Vec<f64>> = (0..n_vecs)
            .into_par_iter()
            .map(|v_idx| {
                let dv = &dv_pack[v_idx * n_tess..(v_idx + 1) * n_tess];
                response_boundary
                    .solve_surface_charges_with_gauss(dv, matrix_scale, matrix_scale, None)
                    .expect("LR-PCM boundary dimensions must match cavity tesserae")
            })
            .collect();

        // Pass 2: V_rf[v][mu,nu] = -sum_k q[v][k] V_{k, mu nu}
        self.build_reaction_field_batch(&q_rows)
    }

    /// Evaluates batched reaction-field potential matrices $V^{\text{RF}}[q_v]$ for a slice of
    /// tessera charge vectors `q_rows` (`n_vecs x n_tess`).
    pub fn build_reaction_field_batch(&self, q_rows: &[Vec<f64>]) -> Vec<Matrix2D> {
        let n_ao = self.n_ao;
        let n_vecs = q_rows.len();
        if n_vecs == 0 || n_ao == 0 {
            return (0..n_vecs).map(|_| Matrix2D::zeros(n_ao, n_ao)).collect();
        }
        let n_tess = self.n_tesserae;
        if let Some(cache) = self.get_or_init_v_cache() {
            let n_packed = cache.n_packed;
            let mut neg_q = vec![0.0f64; n_vecs * n_tess];
            for (v_idx, q) in q_rows.iter().enumerate() {
                let dst = &mut neg_q[v_idx * n_tess..(v_idx + 1) * n_tess];
                for (d, &s) in dst.iter_mut().zip(q[..n_tess].iter()) {
                    *d = -s;
                }
            }
            let n_threads = rayon::current_num_threads().max(1);
            if n_vecs >= n_threads {
                let v_chunk = n_vecs.div_ceil(n_threads).max(1);
                let parts: Vec<Vec<Matrix2D>> = neg_q
                    .par_chunks(v_chunk * n_tess)
                    .map(|q_ch| {
                        let vc = q_ch.len() / n_tess;
                        let mut blks = vec![0.0f64; vc * n_packed];
                        gemm_nt_into(vc, n_packed, n_tess, q_ch, &cache.v_mat, &mut blks);
                        (0..vc)
                            .map(|v| {
                                Self::scatter_packed_rf(
                                    cache,
                                    &blks[v * n_packed..(v + 1) * n_packed],
                                    n_ao,
                                )
                            })
                            .collect()
                    })
                    .collect();
                return parts.into_iter().flatten().collect();
            } else {
                let mut blks_pn = vec![0.0f64; n_packed * n_vecs];
                let chunk_p = (n_packed / (n_threads * 2)).clamp(256, n_packed.max(256));
                blks_pn
                    .par_chunks_mut(chunk_p * n_vecs)
                    .enumerate()
                    .for_each(|(ci, dst)| {
                        let p0 = ci * chunk_p;
                        let p_len = dst.len() / n_vecs;
                        let p1 = p0 + p_len;
                        gemm_nt_into(
                            p_len,
                            n_vecs,
                            n_tess,
                            &cache.v_mat[p0 * n_tess..p1 * n_tess],
                            &neg_q,
                            dst,
                        );
                    });
                return (0..n_vecs)
                    .into_par_iter()
                    .map(|v| {
                        let mut v_rf_data = vec![0.0f64; n_ao * n_ao];
                        for sp in &cache.spans {
                            for ia in 0..sp.n_a {
                                let mu = sp.sh_a_ao + ia;
                                for ib in 0..sp.n_b {
                                    let nu = sp.sh_b_ao + ib;
                                    let val = blks_pn[(sp.offset + ia * sp.n_b + ib) * n_vecs + v];
                                    v_rf_data[mu * n_ao + nu] += val;
                                    if !sp.same_shell {
                                        v_rf_data[nu * n_ao + mu] += val;
                                    }
                                }
                            }
                        }
                        Matrix2D {
                            rows: n_ao,
                            cols: n_ao,
                            data: v_rf_data,
                        }
                    })
                    .collect();
            }
        }

        let coords = &self.tessera_coords;
        let pair_blocks: Vec<(usize, usize, usize, usize, bool, Vec<f64>)> = self
            .shell_pairs
            .par_iter()
            .map(|sp| {
                let n_comps = sp.n_a * sp.n_b;
                let mut blks = vec![0.0f64; n_vecs * n_comps];
                let mut h_tuv = vec![0.0f64; n_vecs * sp.n_herm];
                let mut r_buf = [0.0f64; MAX_HERMITE_TERMS];

                for pr in &sp.prims {
                    h_tuv.fill(0.0);
                    let [px, py, pz] = pr.p_center;
                    if sp.l_sum == 0 {
                        let g = pr.gamma;
                        let pre = pr.prefac;
                        for (k, &s_k) in coords.iter().enumerate() {
                            let dx = px - s_k[0];
                            let dy = py - s_k[1];
                            let dz = pz - s_k[2];
                            let f0 = -pre * boys0_fast(g * (dx * dx + dy * dy + dz * dz));
                            for v_idx in 0..n_vecs {
                                h_tuv[v_idx] += q_rows[v_idx][k] * f0;
                            }
                        }
                    } else {
                        for (k, &s_k) in coords.iter().enumerate() {
                            let pc = [px - s_k[0], py - s_k[1], pz - s_k[2]];
                            eval_md_r0(sp.l_sum, pr.gamma, pr.prefac, pc, None, &mut r_buf);
                            for v_idx in 0..n_vecs {
                                let qk = q_rows[v_idx][k];
                                if qk.abs() < 1e-18 {
                                    continue;
                                }
                                let h_v = &mut h_tuv[v_idx * sp.n_herm..(v_idx + 1) * sp.n_herm];
                                for idx in 0..sp.n_herm {
                                    h_v[idx] -= qk * r_buf[idx];
                                }
                            }
                        }
                    }

                    for v_idx in 0..n_vecs {
                        let h_v = &h_tuv[v_idx * sp.n_herm..(v_idx + 1) * sp.n_herm];
                        let b_v = &mut blks[v_idx * n_comps..(v_idx + 1) * n_comps];
                        for e in &pr.entries {
                            b_v[e.comp_idx as usize] += e.coeff * h_v[e.tuv_idx as usize];
                        }
                    }
                }
                (sp.sh_a_ao, sp.sh_b_ao, sp.n_a, sp.n_b, sp.same_shell, blks)
            })
            .collect();

        let mut outputs: Vec<Matrix2D> = (0..n_vecs).map(|_| Matrix2D::zeros(n_ao, n_ao)).collect();
        for (ao_a, ao_b, n_a, n_b, same_shell, blks) in pair_blocks {
            let n_comps = n_a * n_b;
            for v_idx in 0..n_vecs {
                let b_v = &blks[v_idx * n_comps..(v_idx + 1) * n_comps];
                let out_data = &mut outputs[v_idx].data;
                for ia in 0..n_a {
                    let mu = ao_a + ia;
                    for ib in 0..n_b {
                        let nu = ao_b + ib;
                        let val = b_v[ia * n_b + ib];
                        out_data[mu * n_ao + nu] += val;
                        if !same_shell {
                            out_data[nu * n_ao + mu] += val;
                        }
                    }
                }
            }
        }
        outputs
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cavity::CavityOptions;
    use calchem_int::primitive::nuclear_vrr;
    use calchem_model::{Atom, ScfOptions};
    use calchem_scf::rhf;

    /// Reference brute-force nuclear_vrr evaluation for exact numerical parity verification.
    fn reference_v_el_and_v_rf(
        basis: &BasisSet,
        cavity: &MolecularCavity,
        p: &Matrix2D,
        q: &[f64],
    ) -> (Vec<f64>, Matrix2D) {
        let n_ao = basis.n_ao;
        let n_tess = cavity.n_tesserae();
        let max_l = basis
            .shells
            .iter()
            .map(|sh| sh.shell_type.angular_momentum() as usize)
            .max()
            .unwrap_or(0);
        let mut boys_buf = vec![0.0f64; 2 * max_l + 1];
        let mut v_el = vec![0.0f64; n_tess];
        let mut v_rf = Matrix2D::zeros(n_ao, n_ao);

        for (k, t) in cavity.tesserae.iter().enumerate() {
            let s_k = t.position_bohr;
            let qk = q[k];
            for (ia_sh, sh_a) in basis.shells.iter().enumerate() {
                let comps_a = sh_a.components();
                let l_a = sh_a.shell_type.angular_momentum() as usize;
                for sh_b in basis.shells.iter().skip(ia_sh) {
                    let comps_b = sh_b.components();
                    let l_b = sh_b.shell_type.angular_momentum() as usize;
                    let same = std::ptr::eq(sh_a, sh_b);
                    let sym = if same { 1.0 } else { 2.0 };
                    for (pa_idx, pa) in sh_a.primitives.iter().enumerate() {
                        for (pb_idx, pb) in sh_b.primitives.iter().enumerate() {
                            let pair = GaussianPair::new(
                                pa.exponent,
                                sh_a.center,
                                pb.exponent,
                                sh_b.center,
                            );
                            if pair.kab < 1e-14 {
                                continue;
                            }
                            let pc2 = (pair.p[0] - s_k[0]).powi(2)
                                + (pair.p[1] - s_k[1]).powi(2)
                                + (pair.p[2] - s_k[2]).powi(2);
                            boys_batch(l_a + l_b, pair.gamma * pc2, &mut boys_buf);
                            for (ia, &ca) in comps_a.iter().enumerate() {
                                let mu = sh_a.ao_offset + ia;
                                let na = sh_a.primitive_norm_for(pa_idx, ca);
                                for (ib, &cb) in comps_b.iter().enumerate() {
                                    let nu = sh_b.ao_offset + ib;
                                    let nb = sh_b.primitive_norm_for(pb_idx, cb);
                                    let w = pa.coeff * pb.coeff * na * nb;
                                    let val = w * nuclear_vrr(ca, cb, 0, &pair, s_k, &boys_buf);
                                    v_el[k] += sym * p.get(mu, nu) * val;
                                    v_rf.data[mu * n_ao + nu] -= qk * val;
                                    if !same {
                                        v_rf.data[nu * n_ao + mu] -= qk * val;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        (v_el, v_rf)
    }

    #[test]
    fn test_tensor_free_cavity_engine_matches_exact_nuclear_vrr_to_machine_precision() {
        let h2o = Molecule::new(
            vec![
                Atom::from_angstrom("O", [0.0, 0.0, 0.1173]).unwrap(),
                Atom::from_angstrom("H", [0.0, 0.7572, -0.4692]).unwrap(),
                Atom::from_angstrom("H", [0.0, -0.7572, -0.4692]).unwrap(),
            ],
            0,
            1,
        );
        let basis = BasisSet::from_name("6-31g(d,p)", &h2o).unwrap();
        let wfn = rhf(&h2o, &basis, &ScfOptions::default()).unwrap();
        let p = Matrix2D {
            rows: basis.n_ao,
            cols: basis.n_ao,
            data: wfn.density_alpha.clone(),
        };
        let cavity = MolecularCavity::build(&h2o, &CavityOptions::uff_default());
        let engine = CavityPotentialEngine::build(&h2o, &basis, &cavity).unwrap();

        let q: Vec<f64> = (0..cavity.n_tesserae())
            .map(|k| ((k as f64) * 0.13).sin() * 0.01)
            .collect();

        let v_el = engine.compute_electronic_potential(&p);
        let v_rf = engine.compute_reaction_field_matrix(&q);
        let (v_el_ref, v_rf_ref) = reference_v_el_and_v_rf(&basis, &cavity, &p, &q);

        let max_vel_err = v_el
            .iter()
            .zip(v_el_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        let max_vrf_err = v_rf
            .data
            .iter()
            .zip(v_rf_ref.data.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);

        assert!(
            max_vel_err < 1e-12,
            "v_el mismatch vs exact nuclear_vrr: {max_vel_err:.3e}"
        );
        assert!(
            max_vrf_err < 1e-12,
            "v_rf mismatch vs exact nuclear_vrr: {max_vrf_err:.3e}"
        );
        assert!(
            engine.estimated_memory_bytes() < 5 * 1024 * 1024,
            "Expected tiny memory footprint, got {} bytes",
            engine.estimated_memory_bytes()
        );
    }

    #[test]
    fn test_packed_cache_matches_uncached_across_small_and_large_batches() {
        let h2o = Molecule::new(
            vec![
                Atom::from_angstrom("O", [0.0, 0.0, 0.1173]).unwrap(),
                Atom::from_angstrom("H", [0.0, 0.7572, -0.4692]).unwrap(),
                Atom::from_angstrom("H", [0.0, -0.7572, -0.4692]).unwrap(),
            ],
            0,
            1,
        );
        let basis = BasisSet::from_name("6-31g(d,p)", &h2o).unwrap();
        let cavity = MolecularCavity::build(&h2o, &CavityOptions::uff_default());
        let engine_cached = CavityPotentialEngine::build(&h2o, &basis, &cavity).unwrap();
        let mut engine_uncached = engine_cached.clone();
        engine_uncached.v_cache = Arc::new(OnceLock::from(None));

        let bmat = BoundaryMatrix::build(&cavity).unwrap();
        let n_ao = basis.n_ao;
        let d_vecs: Vec<Matrix2D> = (0..10)
            .map(|k| {
                let mut d = Matrix2D::zeros(n_ao, n_ao);
                for i in 0..n_ao {
                    for j in 0..=i {
                        let val = (((i * 17 + j * 31 + k * 7) as f64).sin()) * 0.05;
                        d.data[i * n_ao + j] = val;
                        d.data[j * n_ao + i] = val;
                    }
                }
                d
            })
            .collect();

        for &batch_len in &[2usize, 10usize] {
            let sub = &d_vecs[..batch_len];
            let res_c = engine_cached.contract_lr_response_batch(&bmat, 0.95, sub);
            let res_u = engine_uncached.contract_lr_response_batch(&bmat, 0.95, sub);
            let max_diff = res_c
                .iter()
                .zip(res_u.iter())
                .flat_map(|(a, b)| a.data.iter().zip(b.data.iter()).map(|(x, y)| (x - y).abs()))
                .fold(0.0f64, f64::max);
            assert!(
                max_diff < 1e-12,
                "batch_len={batch_len} cached vs uncached diff={max_diff:.3e}"
            );
        }
    }
}
