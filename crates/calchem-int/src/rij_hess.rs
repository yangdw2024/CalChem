//! Analytical RI-J Coulomb Skeleton Derivatives $J_{\text{RI}}^{[x]}[P]$
//! and Explicit Second Nuclear Derivatives $E_{J,\text{RI}}^{(xy)}[P]$.
//!
//! Uses fast McMurchie-Davidson Hermite tables (`hermite_1d_table`, `eval_md_r0`)
//! with translational invariance ($D_P = -(D_A + D_B)$) for 3-center integrals $(P|\mu\nu)$
//! and exact Obara-Saika 2nd derivatives for the 2-center Coulomb metric $(P|Q)$.

use std::f64::consts::PI;
use std::sync::atomic::Ordering;
use std::sync::Mutex;

use calchem_basis::{primitive_norm, BasisSet};
use calchem_model::{CalcError, Molecule};
use calchem_tensor::{gemm_nn_into, gemm_nt_into, Matrix2D};
use rayon::prelude::*;

use super::{
    compute_v_vec_on_the_fly, precompute_primary_pair_metas_3c, Eri2CenterData, RiJEngine,
};
use crate::cosx::{eval_md_r0, hermite_1d_table, hermite_tuv_idx, n_hermite_terms};
use crate::primitive::GaussianPair;
use crate::screening::shell_pair_bounds;

#[inline(always)]
fn deriv1_ladder(l: usize, alpha: f64) -> [(f64, isize); 2] {
    let li = l as isize;
    [(2.0 * alpha, li + 1), (-(li as f64), li - 1)]
}

#[inline(always)]
fn deriv2_same_ladder(l: usize, alpha: f64) -> [(f64, isize); 3] {
    let li = l as isize;
    [
        (4.0 * alpha * alpha, li + 2),
        (-2.0 * alpha * ((2 * li + 1) as f64), li),
        ((li * (li - 1)) as f64, li - 2),
    ]
}

/// Builds 3D contracted-derivative Hermite table slice `H[(a_fn*nb + b_fn) * n_herm_out + tuv]`
/// from 1D tables `(ex, ey, ez)` of max angular momentum `(la_tab, lb_tab)` (`stride_j = lb_tab + 1`, `stride_t = la_tab + lb_tab + 1`).
#[allow(clippy::too_many_arguments)]
fn add_shifted_hermite_3d(
    ex: &[f64],
    ey: &[f64],
    ez: &[f64],
    la_tab: usize,
    lb_tab: usize,
    ia: [isize; 3],
    ib: [isize; 3],
    scale: f64,
    out: &mut [f64],
) {
    if scale == 0.0 || ia.iter().any(|&v| v < 0) || ib.iter().any(|&v| v < 0) {
        return;
    }
    let ax = ia[0] as usize;
    let ay = ia[1] as usize;
    let az = ia[2] as usize;
    let bx = ib[0] as usize;
    let by = ib[1] as usize;
    let bz = ib[2] as usize;
    let stride_j = lb_tab + 1;
    let stride_t = la_tab + lb_tab + 1;
    let ex_row = &ex[(ax * stride_j + bx) * stride_t..];
    let ey_row = &ey[(ay * stride_j + by) * stride_t..];
    let ez_row = &ez[(az * stride_j + bz) * stride_t..];
    for tx in 0..=(ax + bx) {
        let vx = scale * ex_row[tx];
        for ty in 0..=(ay + by) {
            let vxy = vx * ey_row[ty];
            for tz in 0..=(az + bz) {
                out[hermite_tuv_idx(tx, ty, tz)] += vxy * ez_row[tz];
            }
        }
    }
}

/// Hermite expansion tables for a single primary primitive pair `(pa, pb)` up to 2nd orbital derivatives.
struct MdPrimPairDeriv3C {
    q: f64,
    p_center: [f64; 3],
    two_pi25_kab_over_q: f64,
    n_herm_d2: usize,
    /// Sparse non-zero entries `[(h_idx, coeff)]` indexed `[q][ab]` for `A` (0..3) and `B` (3..6).
    d1_nz: [Vec<Vec<(u16, f64)>>; 6],
    /// Sparse non-zero entries `[(h_idx, coeff)]` indexed `[idx][ab]` for AA (0..6), AB (6..15), BB (15..21).
    d2_nz: [Vec<Vec<(u16, f64)>>; 21],
}

#[inline(always)]
const fn sym3x3_idx(q: usize, p: usize) -> usize {
    let (a, b) = if q <= p { (q, p) } else { (p, q) };
    match (a, b) {
        (0, 0) => 0,
        (0, 1) => 1,
        (0, 2) => 2,
        (1, 1) => 3,
        (1, 2) => 4,
        _ => 5,
    }
}

fn symmetrize_matrix(m: &mut Matrix2D) {
    let n = m.rows;
    for i in 0..n {
        for j in (i + 1)..n {
            let v = 0.5 * (m.data[i * n + j] + m.data[j * n + i]);
            m.data[i * n + j] = v;
            m.data[j * n + i] = v;
        }
    }
}

impl RiJEngine {
    /// Computes $v_P = \sum_{\mu\nu} (P|\mu\nu) P_{\mu\nu}$ in Cartesian aux order
    /// using the fastest resident/GPU path with zero spurious fallbacks.
    fn compute_v_vec_cart(&self, primary: &BasisSet, density: &Matrix2D) -> Vec<f64> {
        let n_aux = self.aux_basis.n_aux;
        let cuda_avail = calchem_cuda::is_cuda_available();

        if let Some(ref packed_tensor) = self.packed_b {
            let compact = self.pack_density(density);
            let width = compact.len();
            let mut v_vec = vec![0.0; n_aux];
            if self.use_gpu && cuda_avail {
                if packed_tensor.view().contract_v(&compact, &mut v_vec, n_aux, width) {
                    self.gpu_kernel_invocations.fetch_add(1, Ordering::Relaxed);
                    return v_vec;
                } else {
                    self.gpu_fallback_invocations.fetch_add(1, Ordering::Relaxed);
                }
            }
            if !packed_tensor.is_device_only() {
                gemm_nt_into(1, n_aux, width, &compact, packed_tensor.as_slice(), &mut v_vec);
                return v_vec;
            }
        } else if let Some(ref stream_state) = self.gpu_streamer {
            if self.use_gpu && cuda_avail {
                let compact = self.pack_density(density);
                let mut v_vec = vec![0.0; n_aux];
                let mut ok = stream_state.streamer.pass1_begin(&compact);
                if ok {
                    for &(sh_start, sh_len, ao_start, chunk_n_aux) in &stream_state.chunks {
                        if stream_state.streamer.pass1_v_resident(
                            sh_start,
                            sh_len,
                            ao_start,
                            &mut v_vec[ao_start..ao_start + chunk_n_aux],
                        ) {
                            self.gpu_kernel_invocations.fetch_add(1, Ordering::Relaxed);
                        } else {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    return v_vec;
                }
                self.gpu_fallback_invocations.fetch_add(1, Ordering::Relaxed);
            }
        } else if let Some(b_tensor) = self.cached_b.as_deref() {
            let density_data = density.data.as_slice();
            let width = density_data.len();
            let mut v_vec = vec![0.0; n_aux];
            if self.use_gpu && cuda_avail {
                let gpu_tensor = calchem_cuda::RijTensorView::from(b_tensor);
                if gpu_tensor.contract_v(density_data, &mut v_vec, n_aux, width) {
                    self.gpu_kernel_invocations.fetch_add(1, Ordering::Relaxed);
                    return v_vec;
                } else {
                    self.gpu_fallback_invocations.fetch_add(1, Ordering::Relaxed);
                }
            }
            gemm_nt_into(1, n_aux, width, density_data, b_tensor, &mut v_vec);
            return v_vec;
        }

        let primary_bounds = shell_pair_bounds(primary);
        let pair_metas = precompute_primary_pair_metas_3c(primary, &primary_bounds, density, false);
        compute_v_vec_on_the_fly(&self.aux_basis, &self.aux_diag_bounds, primary, &pair_metas)
    }

    /// Evaluates Coulomb matrices $J[x_k] = \sum_P (P|\mu\nu) x_{k,P}$ for a batch of Cartesian
    /// auxiliary coefficient vectors `x_vecs` reusing resident tensors (CPU/GPU).
    pub fn build_coulomb_from_aux_batch(
        &self,
        primary: &BasisSet,
        x_vecs: &[Vec<f64>],
    ) -> Vec<Matrix2D> {
        let n_ao = primary.n_ao;
        let n_aux = self.aux_basis.n_aux;
        let n_vecs = x_vecs.len();
        if n_vecs == 0 || n_ao == 0 {
            return vec![Matrix2D::zeros(n_ao, n_ao); n_vecs];
        }
        let cuda_avail = calchem_cuda::is_cuda_available();

        if let Some(ref packed_tensor) = self.packed_b {
            let width = self.packed_pairs.len();
            if self.use_gpu && cuda_avail {
                let mut out = Vec::with_capacity(n_vecs);
                let mut j_data = vec![0.0; width];
                let mut all_ok = true;
                for x_vec in x_vecs {
                    j_data.fill(0.0);
                    if packed_tensor
                        .view()
                        .contract_coulomb(x_vec, &mut j_data, n_aux, width)
                    {
                        self.gpu_kernel_invocations.fetch_add(1, Ordering::Relaxed);
                        let mut j = Matrix2D::zeros(n_ao, n_ao);
                        for (&(uv, vu), &value) in self.packed_pairs.iter().zip(j_data.iter()) {
                            j.data[uv] = value;
                            j.data[vu] = value;
                        }
                        out.push(j);
                    } else {
                        all_ok = false;
                        break;
                    }
                }
                if all_ok {
                    return out;
                }
                self.gpu_fallback_invocations.fetch_add(1, Ordering::Relaxed);
            }
            if !packed_tensor.is_device_only() {
                let mut x_mat = Vec::with_capacity(n_vecs * n_aux);
                for x_vec in x_vecs {
                    x_mat.extend_from_slice(&x_vec[..n_aux]);
                }
                let mut j_mat = vec![0.0f64; n_vecs * width];
                gemm_nn_into(n_vecs, width, n_aux, &x_mat, packed_tensor.as_slice(), &mut j_mat);
                return j_mat
                    .chunks_exact(width)
                    .map(|j_data| {
                        let mut j = Matrix2D::zeros(n_ao, n_ao);
                        for (&(uv, vu), &value) in self.packed_pairs.iter().zip(j_data.iter()) {
                            j.data[uv] = value;
                            j.data[vu] = value;
                        }
                        j
                    })
                    .collect();
            }
        } else if let Some(ref stream_state) = self.gpu_streamer {
            if self.use_gpu && cuda_avail {
                let width = self.packed_pairs.len();
                let mut out = Vec::with_capacity(n_vecs);
                let mut all_ok = true;
                let mut j_data = vec![0.0; width];
                for x_vec in x_vecs {
                    j_data.fill(0.0);
                    let mut ok = stream_state.streamer.pass2_begin();
                    if ok {
                        for &(sh_start, sh_len, ao_start, chunk_n_aux) in &stream_state.chunks {
                            if stream_state.streamer.pass2_accum(
                                &x_vec[ao_start..ao_start + chunk_n_aux],
                                sh_start,
                                sh_len,
                                ao_start,
                            ) {
                                self.gpu_kernel_invocations.fetch_add(1, Ordering::Relaxed);
                            } else {
                                ok = false;
                                break;
                            }
                        }
                        if ok && stream_state.streamer.pass2_finish(&mut j_data) {
                            let mut j = Matrix2D::zeros(n_ao, n_ao);
                            for (&(uv, vu), &value) in self.packed_pairs.iter().zip(j_data.iter()) {
                                j.data[uv] = value;
                                j.data[vu] = value;
                            }
                            out.push(j);
                            continue;
                        }
                    }
                    all_ok = false;
                    break;
                }
                if all_ok {
                    return out;
                }
                self.gpu_fallback_invocations.fetch_add(1, Ordering::Relaxed);
            }
        } else if let Some(b_tensor) = self.cached_b.as_deref() {
            let width = n_ao * n_ao;
            let mut x_mat = Vec::with_capacity(n_vecs * n_aux);
            for x_vec in x_vecs {
                x_mat.extend_from_slice(&x_vec[..n_aux]);
            }
            let mut j_mat = vec![0.0f64; n_vecs * width];
            gemm_nn_into(n_vecs, width, n_aux, &x_mat, b_tensor, &mut j_mat);
            return j_mat
                .chunks_exact(width)
                .map(|j_data| Matrix2D {
                    rows: n_ao,
                    cols: n_ao,
                    data: j_data.to_vec(),
                })
                .collect();
        }

        // General on-the-fly fallback evaluating J[x_k] from auxiliary shells & primary pairs
        let primary_bounds = shell_pair_bounds(primary);
        let n_ps = primary.shells.len();
        let aux_h_tbls = self.precompute_aux_hermite_tables();
        let max_aux_bound = self.aux_diag_bounds.iter().copied().fold(0.0_f64, f64::max);
        let pair_idxs: Vec<(usize, usize)> = (0..n_ps)
            .flat_map(|i| (0..=i).map(move |j| (i, j)))
            .filter(|&(i, j)| max_aux_bound * primary_bounds[i * n_ps + j] >= 1e-12)
            .collect();

        let j_locks: Vec<Mutex<Matrix2D>> = (0..n_vecs)
            .map(|_| Mutex::new(Matrix2D::zeros(n_ao, n_ao)))
            .collect();

        pair_idxs.into_par_iter().for_each(|(i_idx, j_idx)| {
            let sh_i = &primary.shells[i_idx];
            let sh_j = &primary.shells[j_idx];
            let comps_i = sh_i.components();
            let comps_j = sh_j.components();
            let ni = comps_i.len();
            let nj = comps_j.len();
            let li = sh_i.shell_type.angular_momentum() as usize;
            let lj = sh_j.shell_type.angular_momentum() as usize;
            let l_ij = li + lj;
            let n_herm_ij = n_hermite_terms(l_ij);
            let q_ij = primary_bounds[i_idx * n_ps + j_idx];

            // Build value Hermite tables for each primitive pair (pi, pj)
            let mut prims_ij = Vec::new();
            for (ip, pa) in sh_i.primitives.iter().enumerate() {
                for (jp, pb) in sh_j.primitives.iter().enumerate() {
                    let g_pair = GaussianPair::new(pa.exponent, sh_i.center, pb.exponent, sh_j.center);
                    if g_pair.kab < 1e-18 {
                        continue;
                    }
                    let ex = hermite_1d_table(li, lj, g_pair.pa[0], g_pair.pb[0], g_pair.gamma);
                    let ey = hermite_1d_table(li, lj, g_pair.pa[1], g_pair.pb[1], g_pair.gamma);
                    let ez = hermite_1d_table(li, lj, g_pair.pa[2], g_pair.pb[2], g_pair.gamma);
                    let mut h0 = vec![0.0f64; ni * nj * n_herm_ij];
                    for (ii, &ci) in comps_i.iter().enumerate() {
                        let wi = pa.coeff * sh_i.primitive_norm_for(ip, ci);
                        for (jj, &cj) in comps_j.iter().enumerate() {
                            let w = wi * pb.coeff * sh_j.primitive_norm_for(jp, cj);
                            add_shifted_hermite_3d(
                                &ex,
                                &ey,
                                &ez,
                                l_ij,
                                lj,
                                ci.map(|v| v as isize),
                                cj.map(|v| v as isize),
                                w,
                                &mut h0[(ii * nj + jj) * n_herm_ij..(ii * nj + jj + 1) * n_herm_ij],
                            );
                        }
                    }
                    prims_ij.push((
                        g_pair.gamma,
                        g_pair.p,
                        2.0 * PI.powf(2.5) * g_pair.kab / g_pair.gamma,
                        h0,
                    ));
                }
            }

            let mut local_blks = vec![0.0f64; n_vecs * ni * nj];
            let mut r_md = Vec::new();
            let mut v_int = Vec::new();

            for (p_idx, p_shell) in self.aux_basis.shells.iter().enumerate() {
                if self.aux_diag_bounds[p_idx] * q_ij < 1e-12 {
                    continue;
                }
                let lp = p_shell.shell_type.angular_momentum() as usize;
                let np = p_shell.n_functions();
                let n_herm_p = n_hermite_terms(lp);
                let l_tot = lp + l_ij;
                r_md.resize(n_hermite_terms(l_tot), 0.0);
                v_int.clear();
                v_int.resize(np * ni * nj, 0.0);

                for (p_prim, &gamma_p) in p_shell.exponents.iter().enumerate() {
                    let hp_mat = &aux_h_tbls[p_idx][p_prim];
                    for (q_exp, p_center, two_pi25_kab_over_q, h0) in &prims_ij {
                        let zeta = gamma_p + *q_exp;
                        let rho = gamma_p * *q_exp / zeta;
                        let pref = *two_pi25_kab_over_q / (gamma_p * zeta.sqrt());
                        let diff = [
                            p_center[0] - p_shell.center[0],
                            p_center[1] - p_shell.center[1],
                            p_center[2] - p_shell.center[2],
                        ];
                        eval_md_r0(l_tot, rho, pref, diff, None, &mut r_md);

                        for pf in 0..np {
                            let hp_row = &hp_mat[pf * n_herm_p..(pf + 1) * n_herm_p];
                            // Contract P Hermite into R_ij[hij]
                            let mut r_ij = [0.0f64; 120];
                            for hp in 0..n_herm_p {
                                let w = hp_row[hp];
                                if w == 0.0 {
                                    continue;
                                }
                                let [tp, up, vp] = hermite_tuv_inv(hp);
                                for hij in 0..n_herm_ij {
                                    let [ti, ui, vi] = hermite_tuv_inv(hij);
                                    r_ij[hij] += w * r_md[hermite_tuv_idx(tp + ti, up + ui, vp + vi)];
                                }
                            }
                            let dst_row = &mut v_int[pf * (ni * nj)..(pf + 1) * (ni * nj)];
                            for ab in 0..(ni * nj) {
                                let h0_row = &h0[ab * n_herm_ij..(ab + 1) * n_herm_ij];
                                let mut s = 0.0;
                                for hij in 0..n_herm_ij {
                                    s += h0_row[hij] * r_ij[hij];
                                }
                                dst_row[ab] += s;
                            }
                        }
                    }
                }

                let p_off = p_shell.ao_offset;
                for vi in 0..n_vecs {
                    let xv = &x_vecs[vi][p_off..p_off + np];
                    let dst = &mut local_blks[vi * (ni * nj)..(vi + 1) * (ni * nj)];
                    for pf in 0..np {
                        let xp = xv[pf];
                        if xp == 0.0 {
                            continue;
                        }
                        let row = &v_int[pf * (ni * nj)..(pf + 1) * (ni * nj)];
                        for ab in 0..(ni * nj) {
                            dst[ab] += xp * row[ab];
                        }
                    }
                }
            }

            let same_sh = i_idx == j_idx;
            for vi in 0..n_vecs {
                let mut m = j_locks[vi].lock().expect("j lock");
                let blk = &local_blks[vi * (ni * nj)..(vi + 1) * (ni * nj)];
                for ia in 0..ni {
                    let mu = sh_i.ao_offset + ia;
                    for ib in 0..nj {
                        let nu = sh_j.ao_offset + ib;
                        let val = blk[ia * nj + ib];
                        m.data[mu * n_ao + nu] = val;
                        if !same_sh {
                            m.data[nu * n_ao + mu] = val;
                        }
                    }
                }
            }
        });

        j_locks
            .into_iter()
            .map(|l| l.into_inner().expect("j inner"))
            .collect()
    }

    fn precompute_aux_hermite_tables(&self) -> Vec<Vec<Vec<f64>>> {
        self.aux_basis
            .shells
            .iter()
            .map(|p_shell| {
                let lp = p_shell.shell_type.angular_momentum() as usize;
                let n_herm_p = n_hermite_terms(lp);
                let comps_p = p_shell.components();
                let np = comps_p.len();
                let stride_t = lp + 1;
                p_shell
                    .exponents
                    .iter()
                    .enumerate()
                    .map(|(pp_i, &gamma_p)| {
                        let c_base = p_shell.coeffs[pp_i];
                        let ep = hermite_1d_table(lp, 0, 0.0, 0.0, gamma_p);
                        let mut mat = vec![0.0f64; np * n_herm_p];
                        for (pf, &lmn_p) in comps_p.iter().enumerate() {
                            let cp_norm = c_base * primitive_norm(gamma_p, lmn_p);
                            let rx = (lmn_p[0] as usize) * stride_t;
                            let ry = (lmn_p[1] as usize) * stride_t;
                            let rz = (lmn_p[2] as usize) * stride_t;
                            let dst = &mut mat[pf * n_herm_p..(pf + 1) * n_herm_p];
                            for tx in 0..=(lmn_p[0] as usize) {
                                let ex = cp_norm * ep[rx + tx];
                                for ty in 0..=(lmn_p[1] as usize) {
                                    let exy = ex * ep[ry + ty];
                                    for tz in 0..=(lmn_p[2] as usize) {
                                        let sign = if ((tx + ty + tz) & 1) == 1 {
                                            -1.0
                                        } else {
                                            1.0
                                        };
                                        dst[hermite_tuv_idx(tx, ty, tz)] =
                                            sign * exy * ep[rz + tz];
                                    }
                                }
                            }
                        }
                        mat
                    })
                    .collect()
            })
            .collect()
    }

    /// Computes exact analytical RI-J Coulomb skeleton Fock derivatives $J_{\text{RI}}^{[x]}[P]$
    /// (`3N` symmetric `n_ao x n_ao` matrices) and explicit 2nd nuclear derivatives $E_{J,\text{RI}}^{(xy)}[P]$
    /// (`3N x 3N` symmetric Hessian) at fixed density $P$.
    pub fn compute_coulomb_skeleton_and_hessian(
        &self,
        mol: &Molecule,
        primary: &BasisSet,
        density: &Matrix2D,
    ) -> Result<(Vec<Matrix2D>, Matrix2D), CalcError> {
        let dim = 3 * mol.atoms.len();
        let n_ao = primary.n_ao;
        let mut j_skel: Vec<Matrix2D> = (0..dim).map(|_| Matrix2D::zeros(n_ao, n_ao)).collect();
        let hess_ri = self.compute_coulomb_skeleton_and_hessian_accum(
            mol,
            primary,
            density,
            &mut j_skel,
        )?;
        Ok((j_skel, hess_ri))
    }

    /// Accumulates exact analytical RI-J Coulomb skeleton Fock derivatives $J_{\text{RI}}^{[x]}[P]$
    /// directly into `f_skel_out` (avoiding a separate `3N x n_ao x n_ao` allocation) and returns
    /// the explicit 2nd nuclear derivatives $E_{J,\text{RI}}^{(xy)}[P]$.
    pub fn compute_coulomb_skeleton_and_hessian_accum(
        &self,
        mol: &Molecule,
        primary: &BasisSet,
        density: &Matrix2D,
        f_skel_out: &mut [Matrix2D],
    ) -> Result<Matrix2D, CalcError> {
        if self.metric_truncated_modes > 0 {
            return Err(CalcError::LinearAlgebra(format!(
                "Analytical RI-J Hessian is undefined when Coulomb metric inversion truncated {} near-singular eigenmode(s); full-rank metric required",
                self.metric_truncated_modes
            )));
        }
        let n_atoms = mol.atoms.len();
        let dim = 3 * n_atoms;
        let n_ao = primary.n_ao;
        let n_aux = self.aux_basis.n_aux;
        if f_skel_out.len() != dim {
            return Err(CalcError::Internal(format!(
                "RI-J Hessian f_skel_out length {} does not match 3N={}",
                f_skel_out.len(),
                dim
            )));
        }
        if n_atoms <= 1 || n_ao == 0 || n_aux == 0 {
            return Ok(Matrix2D::zeros(dim, dim));
        }

        // 1. Solve V x = v for the reference SCF density.
        let v_vec = self.compute_v_vec_cart(primary, density);
        let x_vec = self.solve_metric_cart(&v_vec);

        // 2. 2-center Coulomb metric derivatives:
        // dv2c[coord][P] = sum_Q V_{PQ}^{(coord)} x_Q
        // hess_2c[row, col] = -0.5 * sum_{P,Q} x_P x_Q V_{PQ}^{(row, col)}
        let n_aux_shells = self.aux_basis.shells.len();
        let aux_pairs: Vec<(usize, usize)> = (0..n_aux_shells)
            .flat_map(|p| (0..p).map(move |q| (p, q)))
            .filter(|&(p, q)| {
                self.aux_basis.shells[p].atom_index != self.aux_basis.shells[q].atom_index
            })
            .collect();

        let (dv2c, hess_2c) = aux_pairs
            .into_par_iter()
            .fold(
                || (vec![0.0f64; dim * n_aux], vec![0.0f64; dim * dim]),
                |(mut local_dv2c, mut local_h2c), (p_idx, q_idx)| {
                    let p_shell = &self.aux_basis.shells[p_idx];
                    let q_shell = &self.aux_basis.shells[q_idx];
                    let atom_p = p_shell.atom_index;
                    let atom_q = q_shell.atom_index;
                    let p_off = p_shell.ao_offset;
                    let q_off = q_shell.ao_offset;
                    let p_comps = p_shell.components();
                    let q_comps = q_shell.components();
                    let lp = p_shell.shell_type.angular_momentum() as usize;
                    let lq = q_shell.shell_type.angular_momentum() as usize;
                    let max_p = lp + 2;

                    for (p_prim, &gamma_p) in p_shell.exponents.iter().enumerate() {
                        let cp_raw = p_shell.coeffs[p_prim];
                        for (q_prim, &gamma_q) in q_shell.exponents.iter().enumerate() {
                            let cq_raw = q_shell.coeffs[q_prim];
                            let mut data = Eri2CenterData::new(
                                gamma_p,
                                p_shell.center,
                                gamma_q,
                                q_shell.center,
                                max_p,
                                lq,
                            );

                            for (p_fn, &p_lmn) in p_comps.iter().enumerate() {
                                let xp = x_vec[p_off + p_fn];
                                let cp = cp_raw * primitive_norm(gamma_p, p_lmn);
                                let pi_i = p_lmn.map(|v| v as isize);
                                for (q_fn, &q_lmn) in q_comps.iter().enumerate() {
                                    let xq = x_vec[q_off + q_fn];
                                    let cq = cq_raw * primitive_norm(gamma_q, q_lmn);
                                    let w = cp * cq;

                                    let mut eval_p = |p_s: [isize; 3]| -> f64 {
                                        if p_s.iter().any(|&v| v < 0) {
                                            0.0
                                        } else {
                                            data.vrr(p_s.map(|v| v as u8), q_lmn, 0)
                                        }
                                    };

                                    for q in 0..3 {
                                        let mut dp = 0.0;
                                        for (coef, l) in deriv1_ladder(pi_i[q] as usize, gamma_p) {
                                            if coef != 0.0 && l >= 0 {
                                                let mut ps = pi_i;
                                                ps[q] = l;
                                                dp += coef * eval_p(ps);
                                            }
                                        }
                                        let d_val = w * dp;
                                        // Since p_idx > q_idx, both (P, Q) and (Q, P) contribute:
                                        local_dv2c[(atom_p * 3 + q) * n_aux + (p_off + p_fn)] +=
                                            d_val * xq;
                                        local_dv2c[(atom_q * 3 + q) * n_aux + (p_off + p_fn)] -=
                                            d_val * xq;
                                        local_dv2c[(atom_p * 3 + q) * n_aux + (q_off + q_fn)] +=
                                            d_val * xp;
                                        local_dv2c[(atom_q * 3 + q) * n_aux + (q_off + q_fn)] -=
                                            d_val * xp;
                                    }

                                    let w2 = -xp * xq * w; // -1/2 * 2 off-diag * w
                                    if w2.abs() < 1e-18 {
                                        continue;
                                    }
                                    for q in 0..3 {
                                        for p in q..3 {
                                            let d2p = if q == p {
                                                let mut s = 0.0;
                                                for (coef, l) in
                                                    deriv2_same_ladder(pi_i[q] as usize, gamma_p)
                                                {
                                                    if coef != 0.0 && l >= 0 {
                                                        let mut ps = pi_i;
                                                        ps[q] = l;
                                                        s += coef * eval_p(ps);
                                                    }
                                                }
                                                s
                                            } else {
                                                let mut s = 0.0;
                                                for (c1, l1) in
                                                    deriv1_ladder(pi_i[q] as usize, gamma_p)
                                                {
                                                    if c1 == 0.0 || l1 < 0 {
                                                        continue;
                                                    }
                                                    for (c2, l2) in
                                                        deriv1_ladder(pi_i[p] as usize, gamma_p)
                                                    {
                                                        if c2 == 0.0 || l2 < 0 {
                                                            continue;
                                                        }
                                                        let mut ps = pi_i;
                                                        ps[q] = l1;
                                                        ps[p] = l2;
                                                        s += (c1 * c2) * eval_p(ps);
                                                    }
                                                }
                                                s
                                            };
                                            let val = w2 * d2p;
                                            let pq_x = atom_p * 3 + q;
                                            let pp_y = atom_p * 3 + p;
                                            let qq_x = atom_q * 3 + q;
                                            let qp_y = atom_q * 3 + p;
                                            local_h2c[pq_x * dim + pp_y] += val;
                                            local_h2c[qq_x * dim + qp_y] += val;
                                            local_h2c[pq_x * dim + qp_y] -= val;
                                            local_h2c[qq_x * dim + pp_y] -= val;
                                            if q != p {
                                                local_h2c[pp_y * dim + pq_x] += val;
                                                local_h2c[qp_y * dim + qq_x] += val;
                                                local_h2c[pp_y * dim + qq_x] -= val;
                                                local_h2c[qp_y * dim + pq_x] -= val;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    (local_dv2c, local_h2c)
                },
            )
            .reduce(
                || (vec![0.0f64; dim * n_aux], vec![0.0f64; dim * dim]),
                |(mut a_v, mut a_h), (b_v, b_h)| {
                    for (d, s) in a_v.iter_mut().zip(b_v.iter()) {
                        *d += *s;
                    }
                    for (d, s) in a_h.iter_mut().zip(b_h.iter()) {
                        *d += *s;
                    }
                    (a_v, a_h)
                },
            );

        // 3. 3-center integral 1st & 2nd derivatives via McMurchie-Davidson Hermite tables.
        let aux_h_tbls = self.precompute_aux_hermite_tables();
        let primary_bounds = shell_pair_bounds(primary);
        let n_ps = primary.shells.len();
        let max_aux_bound = self.aux_diag_bounds.iter().copied().fold(0.0_f64, f64::max);
        let x_shell_max: Vec<f64> = self
            .aux_basis
            .shells
            .iter()
            .map(|sh| {
                let off = sh.ao_offset;
                let np = sh.n_functions();
                x_vec[off..off + np]
                    .iter()
                    .fold(0.0f64, |m, &v| m.max(v.abs()))
            })
            .collect();
        let two_pi25 = 2.0 * PI.powf(2.5);

        let pair_idxs: Vec<(usize, usize)> = (0..n_ps)
            .flat_map(|i| (0..=i).map(move |j| (i, j)))
            .filter(|&(i, j)| max_aux_bound * primary_bounds[i * n_ps + j] >= 1e-12)
            .collect();

        let j_deriv_locks: Vec<Mutex<Matrix2D>> = (0..dim)
            .map(|_| Mutex::new(Matrix2D::zeros(n_ao, n_ao)))
            .collect();

        let (dv3c, hess_3c) = pair_idxs
            .into_par_iter()
            .fold(
                || (vec![0.0f64; dim * n_aux], vec![0.0f64; dim * dim]),
                |(mut local_dv3c, mut local_h3c), (i_idx, j_idx)| {
                    let sh_i = &primary.shells[i_idx];
                    let sh_j = &primary.shells[j_idx];
                    let atom_i = sh_i.atom_index;
                    let atom_j = sh_j.atom_index;
                    let comps_i = sh_i.components();
                    let comps_j = sh_j.components();
                    let ni = comps_i.len();
                    let nj = comps_j.len();
                    let nij = ni * nj;
                    let li = sh_i.shell_type.angular_momentum() as usize;
                    let lj = sh_j.shell_type.angular_momentum() as usize;
                    let l_d1 = li + lj + 1;
                    let l_d2 = li + lj + 2;
                    let n_herm_d1 = n_hermite_terms(l_d1);
                    let n_herm_d2 = n_hermite_terms(l_d2);
                    let q_ij = primary_bounds[i_idx * n_ps + j_idx];
                    let sym_fac = if i_idx == j_idx { 1.0 } else { 2.0 };

                    let mut p_blk = vec![0.0f64; nij];
                    let mut p_max_ij = 0.0f64;
                    for ia in 0..ni {
                        let mu = sh_i.ao_offset + ia;
                        for ib in 0..nj {
                            let nu = sh_j.ao_offset + ib;
                            let pv = sym_fac * density.get(mu, nu);
                            p_blk[ia * nj + ib] = pv;
                            p_max_ij = p_max_ij.max(pv.abs());
                        }
                    }

                    // Precompute derivative Hermite tables for every significant primitive pair (i, j).
                    let mut md_prims = Vec::new();
                    for (ip, pa) in sh_i.primitives.iter().enumerate() {
                        for (jp, pb) in sh_j.primitives.iter().enumerate() {
                            let g_pair =
                                GaussianPair::new(pa.exponent, sh_i.center, pb.exponent, sh_j.center);
                            if g_pair.kab < 1e-18 {
                                continue;
                            }
                            let alpha = pa.exponent;
                            let beta = pb.exponent;
                            let la_tab = li + 2;
                            let lb_tab = lj + 2;
                            let ex = hermite_1d_table(
                                la_tab,
                                lb_tab,
                                g_pair.pa[0],
                                g_pair.pb[0],
                                g_pair.gamma,
                            );
                            let ey = hermite_1d_table(
                                la_tab,
                                lb_tab,
                                g_pair.pa[1],
                                g_pair.pb[1],
                                g_pair.gamma,
                            );
                            let ez = hermite_1d_table(
                                la_tab,
                                lb_tab,
                                g_pair.pa[2],
                                g_pair.pb[2],
                                g_pair.gamma,
                            );

                            let mut d1: [Vec<f64>; 6] =
                                std::array::from_fn(|_| vec![0.0f64; nij * n_herm_d1]);
                            let mut d2: [Vec<f64>; 21] =
                                std::array::from_fn(|_| vec![0.0f64; nij * n_herm_d2]);

                            for (ia, &ci) in comps_i.iter().enumerate() {
                                let wi = pa.coeff * sh_i.primitive_norm_for(ip, ci);
                                let ci_s = ci.map(|v| v as isize);
                                for (ib, &cj) in comps_j.iter().enumerate() {
                                    let w = wi * pb.coeff * sh_j.primitive_norm_for(jp, cj);
                                    let cj_s = cj.map(|v| v as isize);
                                    let ab = ia * nj + ib;

                                    for q in 0..3 {
                                        for (c, l) in deriv1_ladder(ci[q] as usize, alpha) {
                                            let mut ci_mod = ci_s;
                                            ci_mod[q] = l;
                                            add_shifted_hermite_3d(
                                                &ex,
                                                &ey,
                                                &ez,
                                                la_tab,
                                                lb_tab,
                                                ci_mod,
                                                cj_s,
                                                w * c,
                                                &mut d1[q][ab * n_herm_d1..(ab + 1) * n_herm_d1],
                                            );
                                        }
                                        for (c, l) in deriv1_ladder(cj[q] as usize, beta) {
                                            let mut cj_mod = cj_s;
                                            cj_mod[q] = l;
                                            add_shifted_hermite_3d(
                                                &ex,
                                                &ey,
                                                &ez,
                                                la_tab,
                                                lb_tab,
                                                ci_s,
                                                cj_mod,
                                                w * c,
                                                &mut d1[3 + q]
                                                    [ab * n_herm_d1..(ab + 1) * n_herm_d1],
                                            );
                                        }
                                    }

                                    // 2nd derivatives AA (0..6), AB (6..15), BB (15..21)
                                    for q in 0..3 {
                                        for p in q..3 {
                                            let s_idx = sym3x3_idx(q, p);
                                            if q == p {
                                                for (c, l) in
                                                    deriv2_same_ladder(ci[q] as usize, alpha)
                                                {
                                                    let mut ci_mod = ci_s;
                                                    ci_mod[q] = l;
                                                    add_shifted_hermite_3d(
                                                        &ex,
                                                        &ey,
                                                        &ez,
                                                        la_tab,
                                                        lb_tab,
                                                        ci_mod,
                                                        cj_s,
                                                        w * c,
                                                        &mut d2[s_idx]
                                                            [ab * n_herm_d2..(ab + 1) * n_herm_d2],
                                                    );
                                                }
                                                for (c, l) in
                                                    deriv2_same_ladder(cj[q] as usize, beta)
                                                {
                                                    let mut cj_mod = cj_s;
                                                    cj_mod[q] = l;
                                                    add_shifted_hermite_3d(
                                                        &ex,
                                                        &ey,
                                                        &ez,
                                                        la_tab,
                                                        lb_tab,
                                                        ci_s,
                                                        cj_mod,
                                                        w * c,
                                                        &mut d2[15 + s_idx]
                                                            [ab * n_herm_d2..(ab + 1) * n_herm_d2],
                                                    );
                                                }
                                            } else {
                                                for (c1, l1) in
                                                    deriv1_ladder(ci[q] as usize, alpha)
                                                {
                                                    for (c2, l2) in
                                                        deriv1_ladder(ci[p] as usize, alpha)
                                                    {
                                                        let mut ci_mod = ci_s;
                                                        ci_mod[q] = l1;
                                                        ci_mod[p] = l2;
                                                        add_shifted_hermite_3d(
                                                            &ex,
                                                            &ey,
                                                            &ez,
                                                            la_tab,
                                                            lb_tab,
                                                            ci_mod,
                                                            cj_s,
                                                            w * c1 * c2,
                                                            &mut d2[s_idx][ab * n_herm_d2
                                                                ..(ab + 1) * n_herm_d2],
                                                        );
                                                    }
                                                }
                                                for (c1, l1) in deriv1_ladder(cj[q] as usize, beta)
                                                {
                                                    for (c2, l2) in
                                                        deriv1_ladder(cj[p] as usize, beta)
                                                    {
                                                        let mut cj_mod = cj_s;
                                                        cj_mod[q] = l1;
                                                        cj_mod[p] = l2;
                                                        add_shifted_hermite_3d(
                                                            &ex,
                                                            &ey,
                                                            &ez,
                                                            la_tab,
                                                            lb_tab,
                                                            ci_s,
                                                            cj_mod,
                                                            w * c1 * c2,
                                                            &mut d2[15 + s_idx][ab * n_herm_d2
                                                                ..(ab + 1) * n_herm_d2],
                                                        );
                                                    }
                                                }
                                            }
                                        }
                                        for p in 0..3 {
                                            for (c1, l1) in deriv1_ladder(ci[q] as usize, alpha) {
                                                for (c2, l2) in deriv1_ladder(cj[p] as usize, beta)
                                                {
                                                    let mut ci_mod = ci_s;
                                                    ci_mod[q] = l1;
                                                    let mut cj_mod = cj_s;
                                                    cj_mod[p] = l2;
                                                    add_shifted_hermite_3d(
                                                        &ex,
                                                        &ey,
                                                        &ez,
                                                        la_tab,
                                                        lb_tab,
                                                        ci_mod,
                                                        cj_mod,
                                                        w * c1 * c2,
                                                        &mut d2[6 + q * 3 + p]
                                                            [ab * n_herm_d2..(ab + 1) * n_herm_d2],
                                                    );
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            let d1_nz: [Vec<Vec<(u16, f64)>>; 6] = std::array::from_fn(|k| {
                                (0..nij)
                                    .map(|ab| {
                                        let row = &d1[k][ab * n_herm_d1..(ab + 1) * n_herm_d1];
                                        row.iter()
                                            .enumerate()
                                            .filter_map(|(h, &v)| if v != 0.0 { Some((h as u16, v)) } else { None })
                                            .collect()
                                    })
                                    .collect()
                            });
                            let d2_nz: [Vec<Vec<(u16, f64)>>; 21] = std::array::from_fn(|k| {
                                (0..nij)
                                    .map(|ab| {
                                        let row = &d2[k][ab * n_herm_d2..(ab + 1) * n_herm_d2];
                                        row.iter()
                                            .enumerate()
                                            .filter_map(|(h, &v)| if v != 0.0 { Some((h as u16, v)) } else { None })
                                            .collect()
                                    })
                                    .collect()
                            });
                            md_prims.push(MdPrimPairDeriv3C {
                                q: g_pair.gamma,
                                p_center: g_pair.p,
                                two_pi25_kab_over_q: two_pi25 * g_pair.kab / g_pair.gamma,
                                n_herm_d2,
                                d1_nz,
                                d2_nz,
                            });
                        }
                    }

                    // Pre-contract P_{ab} into Hermite 1st/2nd derivative tables once per md_prim
                    // (eliminates O(nij * np) redundant contractions inside the aux-shell loop).
                    let n_atoms = dim / 3;
                    let n_mp = md_prims.len();
                    let mut mp_p_d1_nz: Vec<[Vec<(u16, f64)>; 6]> = Vec::with_capacity(n_mp);
                    let mut mp_p_d2_nz: Vec<[Vec<(u16, f64)>; 21]> = Vec::with_capacity(n_mp);
                    for mp in &md_prims {
                        let d1_p: [Vec<(u16, f64)>; 6] = std::array::from_fn(|k| {
                            let mut dense = vec![0.0f64; n_herm_d1];
                            for ab in 0..nij {
                                let pw = p_blk[ab];
                                if pw == 0.0 {
                                    continue;
                                }
                                for &(h, c) in &mp.d1_nz[k][ab] {
                                    dense[h as usize] += pw * c;
                                }
                            }
                            dense
                                .into_iter()
                                .enumerate()
                                .filter_map(|(h, v)| if v != 0.0 { Some((h as u16, v)) } else { None })
                                .collect()
                        });
                        let d2_p: [Vec<(u16, f64)>; 21] = std::array::from_fn(|k| {
                            let mut dense = vec![0.0f64; n_herm_d2];
                            for ab in 0..nij {
                                let pw = p_blk[ab];
                                if pw == 0.0 {
                                    continue;
                                }
                                for &(h, c) in &mp.d2_nz[k][ab] {
                                    dense[h as usize] += pw * c;
                                }
                            }
                            dense
                                .into_iter()
                                .enumerate()
                                .filter_map(|(h, v)| if v != 0.0 { Some((h as u16, v)) } else { None })
                                .collect()
                        });
                        mp_p_d1_nz.push(d1_p);
                        mp_p_d2_nz.push(d2_p);
                    }

                    let mut r_xp_tot = vec![0.0f64; n_mp * n_herm_d1];
                    let mut r_xp_atom = vec![0.0f64; n_atoms * n_mp * n_herm_d1];
                    let mut atom_p_touched = vec![false; n_atoms];
                    let mut r_md = Vec::new();
                    let mut r_shifted = vec![0.0f64; n_herm_d2];
                    let mut w_hp = Vec::new();
                    let mut dv_herm = Vec::new();
                    let mut had_any_jh = false;

                    for (p_idx, p_shell) in self.aux_basis.shells.iter().enumerate() {
                        let abnd = self.aux_diag_bounds[p_idx] * q_ij;
                        if abnd < 1e-12 {
                            continue;
                        }
                        let do_dv3c = abnd * p_max_ij >= 1e-14;
                        let do_jh = abnd * x_shell_max[p_idx] >= 1e-14;
                        if !do_dv3c && !do_jh {
                            continue;
                        }
                        let atom_p = p_shell.atom_index;
                        if atom_p == atom_i && atom_p == atom_j {
                            continue;
                        }
                        let lp = p_shell.shell_type.angular_momentum() as usize;
                        let np = p_shell.n_functions();
                        let n_herm_p = n_hermite_terms(lp);
                        let l_tot = lp + l_d2;
                        r_md.resize(n_hermite_terms(l_tot), 0.0);
                        let p_off = p_shell.ao_offset;
                        let do_h2 = do_jh && (p_max_ij * x_shell_max[p_idx]) >= 1e-18;

                        if do_jh {
                            had_any_jh = true;
                            atom_p_touched[atom_p] = true;
                            w_hp.resize(n_herm_p, 0.0);
                        }
                        if do_dv3c {
                            dv_herm.resize(6 * n_herm_p, 0.0);
                        }
                        let mut h3c_p = [0.0f64; 21];

                        for (p_prim, &gamma_p) in p_shell.exponents.iter().enumerate() {
                            let hp_mat = &aux_h_tbls[p_idx][p_prim];
                            if do_jh {
                                w_hp.fill(0.0);
                                for pf in 0..np {
                                    let xp = x_vec[p_off + pf];
                                    if xp == 0.0 {
                                        continue;
                                    }
                                    let hp_row = &hp_mat[pf * n_herm_p..(pf + 1) * n_herm_p];
                                    for hp in 0..n_herm_p {
                                        w_hp[hp] += xp * hp_row[hp];
                                    }
                                }
                            }
                            if do_dv3c {
                                dv_herm.fill(0.0);
                            }

                            for (m_idx, mp) in md_prims.iter().enumerate() {
                                let zeta = gamma_p + mp.q;
                                let rho = gamma_p * mp.q / zeta;
                                let pref = mp.two_pi25_kab_over_q / (gamma_p * zeta.sqrt());
                                let diff = [
                                    mp.p_center[0] - p_shell.center[0],
                                    mp.p_center[1] - p_shell.center[1],
                                    mp.p_center[2] - p_shell.center[2],
                                ];
                                eval_md_r0(l_tot, rho, pref, diff, None, &mut r_md);

                                if do_dv3c {
                                    let p_d1 = &mp_p_d1_nz[m_idx];
                                    if n_herm_p == 1 {
                                        for q in 0..6 {
                                            let mut acc = 0.0;
                                            for &(h, c) in &p_d1[q] {
                                                acc += c * r_md[h as usize];
                                            }
                                            dv_herm[q] += acc;
                                        }
                                    } else {
                                        for hp in 0..n_herm_p {
                                            let [tp, up, vp] = hermite_tuv_inv_fast(hp);
                                            for q in 0..6 {
                                                let mut acc = 0.0;
                                                for &(h, c) in &p_d1[q] {
                                                    let [ti, ui, vi] = hermite_tuv_inv_fast(h as usize);
                                                    acc += c * r_md[hermite_tuv_idx(tp + ti, up + ui, vp + vi)];
                                                }
                                                dv_herm[q * n_herm_p + hp] += acc;
                                            }
                                        }
                                    }
                                }

                                if do_jh {
                                    let n_shift = if do_h2 { mp.n_herm_d2 } else { n_herm_d1 };
                                    if n_herm_p == 1 {
                                        let wh = w_hp[0];
                                        for h_ij in 0..n_shift {
                                            r_shifted[h_ij] = wh * r_md[h_ij];
                                        }
                                    } else {
                                        r_shifted[..n_shift].fill(0.0);
                                        for hp in 0..n_herm_p {
                                            let wh = w_hp[hp];
                                            if wh == 0.0 {
                                                continue;
                                            }
                                            let [tp, up, vp] = hermite_tuv_inv_fast(hp);
                                            for h_ij in 0..n_shift {
                                                let [ti, ui, vi] = hermite_tuv_inv_fast(h_ij);
                                                r_shifted[h_ij] += wh
                                                    * r_md[hermite_tuv_idx(tp + ti, up + ui, vp + vi)];
                                            }
                                        }
                                    }

                                    let tot_dst = &mut r_xp_tot[m_idx * n_herm_d1..(m_idx + 1) * n_herm_d1];
                                    let ap_off = (atom_p * n_mp + m_idx) * n_herm_d1;
                                    let ap_dst = &mut r_xp_atom[ap_off..ap_off + n_herm_d1];
                                    for h_ij in 0..n_herm_d1 {
                                        let rv = r_shifted[h_ij];
                                        tot_dst[h_ij] += rv;
                                        ap_dst[h_ij] += rv;
                                    }

                                    if do_h2 {
                                        let p_d2 = &mp_p_d2_nz[m_idx];
                                        for k in 0..21 {
                                            let mut acc = 0.0;
                                            for &(h, c) in &p_d2[k] {
                                                acc += c * r_shifted[h as usize];
                                            }
                                            h3c_p[k] += acc;
                                        }
                                    }
                                }
                            }

                            if do_dv3c {
                                for pf in 0..np {
                                    let hp_row = &hp_mat[pf * n_herm_p..(pf + 1) * n_herm_p];
                                    let p_global = p_off + pf;
                                    for q in 0..3 {
                                        let mut da = 0.0;
                                        let mut db = 0.0;
                                        for hp in 0..n_herm_p {
                                            let wh = hp_row[hp];
                                            da += wh * dv_herm[q * n_herm_p + hp];
                                            db += wh * dv_herm[(3 + q) * n_herm_p + hp];
                                        }
                                        let dp = -(da + db);
                                        let ax = atom_i * 3 + q;
                                        let bx = atom_j * 3 + q;
                                        let px = atom_p * 3 + q;
                                        local_dv3c[ax * n_aux + p_global] += da;
                                        local_dv3c[bx * n_aux + p_global] += db;
                                        local_dv3c[px * n_aux + p_global] += dp;
                                    }
                                }
                            }
                        }

                        if do_h2 && h3c_p.iter().any(|&v| v != 0.0) {
                            for q in 0..3 {
                                for p in 0..3 {
                                    let s_idx = sym3x3_idx(q, p);
                                    let v_aa = h3c_p[s_idx];
                                    let v_ab = h3c_p[6 + q * 3 + p];
                                    let v_ba = h3c_p[6 + p * 3 + q];
                                    let v_bb = h3c_p[15 + s_idx];
                                    let v_ap = -(v_aa + v_ab);
                                    let v_bp = -(v_ba + v_bb);
                                    let v_pp = v_aa + v_ab + v_ba + v_bb;

                                    let aq = atom_i * 3 + q;
                                    let ap = atom_i * 3 + p;
                                    let bq = atom_j * 3 + q;
                                    let bp = atom_j * 3 + p;
                                    let pq = atom_p * 3 + q;
                                    let pp = atom_p * 3 + p;

                                    local_h3c[aq * dim + ap] += v_aa;
                                    local_h3c[bq * dim + bp] += v_bb;
                                    local_h3c[pq * dim + pp] += v_pp;

                                    local_h3c[aq * dim + bp] += v_ab;
                                    local_h3c[bp * dim + aq] += v_ab;

                                    local_h3c[aq * dim + pp] += v_ap;
                                    local_h3c[pp * dim + aq] += v_ap;

                                    local_h3c[bq * dim + pp] += v_bp;
                                    local_h3c[pp * dim + bq] += v_bp;
                                }
                            }
                        }
                    }

                    if had_any_jh {
                        let same_sh = i_idx == j_idx;
                        let mut j_blk_a = vec![0.0f64; 3 * nij];
                        let mut j_blk_b = vec![0.0f64; 3 * nij];
                        for (m_idx, mp) in md_prims.iter().enumerate() {
                            let r_t = &r_xp_tot[m_idx * n_herm_d1..(m_idx + 1) * n_herm_d1];
                            for ab in 0..nij {
                                for q in 0..3 {
                                    let mut da = 0.0;
                                    let mut db = 0.0;
                                    for &(h, c) in &mp.d1_nz[q][ab] {
                                        da += c * r_t[h as usize];
                                    }
                                    for &(h, c) in &mp.d1_nz[3 + q][ab] {
                                        db += c * r_t[h as usize];
                                    }
                                    j_blk_a[q * nij + ab] += da;
                                    j_blk_b[q * nij + ab] += db;
                                }
                            }
                        }
                        for q in 0..3 {
                            let blk_a = &j_blk_a[q * nij..(q + 1) * nij];
                            let mut m = j_deriv_locks[atom_i * 3 + q].lock().expect("j_deriv lock");
                            for ia in 0..ni {
                                let mu = sh_i.ao_offset + ia;
                                for ib in 0..nj {
                                    let nu = sh_j.ao_offset + ib;
                                    let v = blk_a[ia * nj + ib];
                                    m.data[mu * n_ao + nu] += v;
                                    if !same_sh {
                                        m.data[nu * n_ao + mu] += v;
                                    }
                                }
                            }
                        }
                        for q in 0..3 {
                            let blk_b = &j_blk_b[q * nij..(q + 1) * nij];
                            let mut m = j_deriv_locks[atom_j * 3 + q].lock().expect("j_deriv lock");
                            for ia in 0..ni {
                                let mu = sh_i.ao_offset + ia;
                                for ib in 0..nj {
                                    let nu = sh_j.ao_offset + ib;
                                    let v = blk_b[ia * nj + ib];
                                    m.data[mu * n_ao + nu] += v;
                                    if !same_sh {
                                        m.data[nu * n_ao + mu] += v;
                                    }
                                }
                            }
                        }
                        let mut j_blk_p = vec![0.0f64; 3 * nij];
                        for atom_p in 0..n_atoms {
                            if !atom_p_touched[atom_p] {
                                continue;
                            }
                            j_blk_p.fill(0.0);
                            for (m_idx, mp) in md_prims.iter().enumerate() {
                                let ap_off = (atom_p * n_mp + m_idx) * n_herm_d1;
                                let r_ap = &r_xp_atom[ap_off..ap_off + n_herm_d1];
                                for ab in 0..nij {
                                    for q in 0..3 {
                                        let mut dab = 0.0;
                                        for &(h, c) in &mp.d1_nz[q][ab] {
                                            dab += c * r_ap[h as usize];
                                        }
                                        for &(h, c) in &mp.d1_nz[3 + q][ab] {
                                            dab += c * r_ap[h as usize];
                                        }
                                        j_blk_p[q * nij + ab] -= dab;
                                    }
                                }
                            }
                            for q in 0..3 {
                                let blk_p = &j_blk_p[q * nij..(q + 1) * nij];
                                let mut m = j_deriv_locks[atom_p * 3 + q].lock().expect("j_deriv lock");
                                for ia in 0..ni {
                                    let mu = sh_i.ao_offset + ia;
                                    for ib in 0..nj {
                                        let nu = sh_j.ao_offset + ib;
                                        let v = blk_p[ia * nj + ib];
                                        m.data[mu * n_ao + nu] += v;
                                        if !same_sh {
                                            m.data[nu * n_ao + mu] += v;
                                        }
                                    }
                                }
                            }
                        }
                    }

                    (local_dv3c, local_h3c)
                },
            )
            .reduce(
                || (vec![0.0f64; dim * n_aux], vec![0.0f64; dim * dim]),
                |(mut a_v, mut a_h), (b_v, b_h)| {
                    for (d, s) in a_v.iter_mut().zip(b_v.iter()) {
                        *d += *s;
                    }
                    for (d, s) in a_h.iter_mut().zip(b_h.iter()) {
                        *d += *s;
                    }
                    (a_v, a_h)
                },
            );

        // 4. Solve V dx[x] = rhs[x] = dv3c[x] - dv2c[x] and assemble H_RI and J_RI^{[x]}.
        let mut rhs_vecs = Vec::with_capacity(dim);
        let mut dx_vecs = Vec::with_capacity(dim);
        for coord in 0..dim {
            let mut rhs = vec![0.0f64; n_aux];
            for p in 0..n_aux {
                rhs[p] = dv3c[coord * n_aux + p] - dv2c[coord * n_aux + p];
            }
            let dx = self.solve_metric_cart(&rhs);
            rhs_vecs.push(rhs);
            dx_vecs.push(dx);
        }

        let j_resp = self.build_coulomb_from_aux_batch(primary, &dx_vecs);
        for ((lk, jr), dst_mat) in j_deriv_locks
            .into_iter()
            .zip(j_resp.into_iter())
            .zip(f_skel_out.iter_mut())
        {
            let mut m = lk.into_inner().expect("j_deriv inner");
            for (d, s) in m.data.iter_mut().zip(jr.data.iter()) {
                *d += *s;
            }
            symmetrize_matrix(&mut m);
            for (d, s) in dst_mat.data.iter_mut().zip(m.data.iter()) {
                *d += *s;
            }
        }

        let mut hess_ri = Matrix2D::zeros(dim, dim);
        for row in 0..dim {
            for col in row..dim {
                let r_dot: f64 = rhs_vecs[row]
                    .iter()
                    .zip(dx_vecs[col].iter())
                    .map(|(a, b)| a * b)
                    .sum();
                let v = hess_3c[row * dim + col] + hess_2c[row * dim + col] + r_dot;
                hess_ri.set(row, col, v);
                hess_ri.set(col, row, v);
            }
        }

        Ok(hess_ri)
    }
}

static HERMITE_INV_TABLE: std::sync::LazyLock<Vec<[usize; 3]>> =
    std::sync::LazyLock::new(|| (0..455).map(hermite_tuv_inv).collect());

#[inline(always)]
fn hermite_tuv_inv_fast(idx: usize) -> [usize; 3] {
    if let Some(&tuv) = HERMITE_INV_TABLE.get(idx) {
        tuv
    } else {
        hermite_tuv_inv(idx)
    }
}

/// Decodes `hermite_tuv_idx(t, u, v)` into `[t, u, v]`.
#[inline]
fn hermite_tuv_inv(idx: usize) -> [usize; 3] {
    let mut d = 0usize;
    loop {
        let off = (d * (d + 1) * (d + 2)) / 6;
        let next = ((d + 1) * (d + 2) * (d + 3)) / 6;
        if idx < next {
            let rem = idx - off;
            let mut s = 0usize;
            loop {
                let s_off = (s * (s + 1)) / 2;
                let s_next = ((s + 1) * (s + 2)) / 2;
                if rem < s_next {
                    let v = rem - s_off;
                    let u = s - v;
                    let t = d - s;
                    return [t, u, v];
                }
                s += 1;
            }
        }
        d += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use calchem_model::Atom;

    fn test_water() -> Molecule {
        Molecule::new(
            vec![
                Atom::from_angstrom("O", [0.0, 0.0, 0.1173]).unwrap(),
                Atom::from_angstrom("H", [0.0, 0.7572, -0.4692]).unwrap(),
                Atom::from_angstrom("H", [0.0, -0.7572, -0.4692]).unwrap(),
            ],
            0,
            1,
        )
    }

    fn make_dens(n: usize) -> Matrix2D {
        let mut p = Matrix2D::zeros(n, n);
        for i in 0..n {
            for j in 0..=i {
                let v = if i == j {
                    0.42 + 0.02 * (i as f64)
                } else {
                    0.05 * (((i * 5 + j * 3) % 7) as f64 - 3.0)
                };
                p.set(i, j, v);
                p.set(j, i, v);
            }
        }
        p
    }

    #[test]
    fn rij_skeleton_and_hessian_match_4pt_fd_cpu_and_gpu() {
        let mol = test_water();
        let basis = BasisSet::from_name("6-31G(d)", &mol).unwrap();
        let p = make_dens(basis.n_ao);

        let mut eng_cpu = RiJEngine::new(&mol, &basis).unwrap();
        eng_cpu.use_gpu = false;
        let (j_skel, h_ri) = eng_cpu
            .compute_coulomb_skeleton_and_hessian(&mol, &basis, &p)
            .unwrap();

        let h = 5e-4;
        for col in 0..9 {
            let a = col / 3;
            let q = col % 3;
            let eval_at = |delta: f64| -> (Matrix2D, Vec<[f64; 3]>) {
                let mut m_s = mol.clone();
                m_s.atoms[a].position_bohr[q] += delta;
                let b_s = BasisSet::from_name("6-31G(d)", &m_s).unwrap();
                let mut e_s = RiJEngine::new(&m_s, &b_s).unwrap();
                e_s.use_gpu = false;
                let j_s = e_s.build_coulomb(&b_s, &p);
                let g_s = e_s.compute_coulomb_gradient(3, &b_s, &p).unwrap();
                (j_s, g_s)
            };
            let (jp2, gp2) = eval_at(2.0 * h);
            let (jp1, gp1) = eval_at(h);
            let (jm1, gm1) = eval_at(-h);
            let (jm2, gm2) = eval_at(-2.0 * h);

            let mut max_j_err = 0.0f64;
            for i in 0..j_skel[col].data.len() {
                let fd = (-jp2.data[i] + 8.0 * jp1.data[i] - 8.0 * gm_get(&jm1, i) + jm2.data[i])
                    / (12.0 * h);
                max_j_err = max_j_err.max((j_skel[col].data[i] - fd).abs());
            }
            assert!(max_j_err < 1e-9, "RI-J col={col} J_skel err={max_j_err}");

            for row in 0..9 {
                let b = row / 3;
                let pq = row % 3;
                let fd_h = (-gp2[b][pq] + 8.0 * gp1[b][pq] - 8.0 * gm1[b][pq] + gm2[b][pq])
                    / (12.0 * h);
                assert!(
                    (h_ri.get(row, col) - fd_h).abs() < 1e-9,
                    "RI-J ({row},{col}): ana={} fd={fd_h}",
                    h_ri.get(row, col)
                );
            }
        }

        if calchem_cuda::is_cuda_available() {
            let mut eng_gpu = RiJEngine::new(&mol, &basis).unwrap();
            eng_gpu.use_gpu = true;
            let fb_before = eng_gpu.gpu_fallback_invocations.load(Ordering::Relaxed);
            let (j_g, h_g) = eng_gpu
                .compute_coulomb_skeleton_and_hessian(&mol, &basis, &p)
                .unwrap();
            let fb_after = eng_gpu.gpu_fallback_invocations.load(Ordering::Relaxed);
            assert_eq!(fb_after - fb_before, 0, "RI-J GPU skeleton must have 0 fallbacks");
            for col in 0..9 {
                for i in 0..j_g[col].data.len() {
                    assert!((j_g[col].data[i] - j_skel[col].data[i]).abs() < 1e-11);
                }
            }
            for i in 0..81 {
                assert!((h_g.data[i] - h_ri.data[i]).abs() < 1e-11);
            }
        }
    }

    #[inline(always)]
    fn gm_get(m: &Matrix2D, i: usize) -> f64 {
        m.data[i]
    }
}
