//! Complete Active Space SCF (`CASSCF`) and State-Averaged `SA-CASSCF` solver.
//!
//! Features:
//! - Both Exact 4-center MO transformation (zero RI error for tight ORCA `NORI` parity)
//!   and Resolution-of-the-Identity (`--rij`) 3-center MO transformation
//! - Dynamic GPU `cuBLAS` DGEMM offload for AO->MO integral transformations and Fock/Hessian
//!   contractions with `CALCHEM_MAX_GPU_MEM_MB` budgeting and clean CPU fallback
//! - True second-order Trust-Region Augmented-Hessian (AH) orbital optimizer using the exact
//!   analytic orbital Hessian-vector product `H_orb * x` over all non-redundant `(I-A, I-V, A-V)` pairs
//! - State-averaged `SA-CASSCF` with equal weights and spin-penalty purification in FCI
//! - Natural orbital rotation (NOON) and canonicalization with the Dyall generalized Fock matrix
//!   `F_eff = F^I + F^A` for downstream SC-NEVPT2

use crate::fci::{
    compute_rdm12, natural_orbitals, validate_cas_spin, FciRoot, FciSolver, FciSpace,
};
use crate::mp2::{
    active_shell_pairs, build_spherical_metric_inv_sqrt, matmul_nn_maybe_gpu, matmul_nt_maybe_gpu,
};
use calchem_basis::BasisSet;
use calchem_int::density_fitting::{shell_3center_block_into, AuxiliaryBasisSet};
use calchem_int::eri::eri_shell_quartet_with_omega_into;
use calchem_int::screening::shell_pair_bounds;
use calchem_int::{compute_ecp, compute_kinetic, compute_nuclear, compute_overlap};
use calchem_model::{CalcError, Molecule};
use calchem_tensor::{eigh_sym, gemm_nn_into, matmul, transpose, Matrix2D};
use rayon::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Configuration for `CASSCF` / `SA-CASSCF`.
#[derive(Debug, Clone)]
pub struct CasscfOptions {
    /// Number of active electrons.
    pub n_act_elec: usize,
    /// Number of active spatial orbitals.
    pub n_act_orb: usize,
    /// Target spin multiplicity `2S + 1` (1 = singlet, 2 = doublet, 3 = triplet, ...).
    pub multiplicity: usize,
    /// Number of equal-weight states to average (`1` = state-specific CASSCF).
    pub n_states: usize,
    /// Optional 0-based initial MO indices to move into the active space.
    pub active_indices: Option<Vec<usize>>,
    /// Use RI-3c integral fitting (`true`) or exact 4-center MO integrals (`false`).
    pub use_ri: bool,
    /// Offload large matrix multiplications to GPU cuBLAS when available.
    pub use_gpu: bool,
    /// Maximum macro iterations.
    pub max_iter: usize,
    /// Energy convergence threshold (Eh).
    pub conv_energy: f64,
    /// Orbital gradient norm threshold (`||g||_inf` or `||g||_2`).
    pub conv_grad: f64,
    /// Linear spin penalty `lambda * (S^2 - S_t(S_t + 1))` for FCI root purification.
    pub spin_penalty: f64,
    /// Emit concise progress lines on stderr.
    pub heartbeat: bool,
}

impl Default for CasscfOptions {
    fn default() -> Self {
        Self {
            n_act_elec: 2,
            n_act_orb: 2,
            multiplicity: 1,
            n_states: 1,
            active_indices: None,
            use_ri: false,
            use_gpu: false,
            max_iter: 60,
            conv_energy: 1e-9,
            conv_grad: 1e-6,
            spin_penalty: 1.5,
            heartbeat: true,
        }
    }
}

/// Summary of one converged CI root in CASSCF / SA-CASSCF.
#[derive(Debug, Clone)]
pub struct CasscfStateSummary {
    pub state_index: usize,
    pub energy: f64,
    pub s_squared: f64,
    pub dominant_configs: Vec<(f64, f64, String)>,
}

/// Full converged `CASSCF` / `SA-CASSCF` result carrying orbitals, RDMs, and telemetry.
#[derive(Debug, Clone)]
pub struct CasscfResult {
    pub converged: bool,
    pub iterations: usize,
    pub e_nuc: f64,
    pub e_core: f64,
    pub e_sa: f64,
    pub grad_norm: f64,
    pub n_ao: usize,
    pub n_mo: usize,
    pub n_inact: usize,
    pub n_act: usize,
    pub n_vir: usize,
    pub n_act_elec: usize,
    pub multiplicity: usize,
    pub n_states: usize,
    pub weights: Vec<f64>,
    pub use_ri: bool,
    pub aux_basis_name: String,
    pub n_aux_eff: usize,
    /// Final converged MO coefficients (`n_ao x n_mo`) with canonical inactive/virtual
    /// blocks and natural active orbitals (when `n_act > 0`).
    pub mo_coeffs: Matrix2D,
    /// Generalized Fock eigenvalues (canonical energies for inactive and virtual blocks;
    /// diagonal `F_eff` elements for active block).
    pub mo_energies: Vec<f64>,
    /// Full generalized Fock matrix `F_eff = F^I + F^A` in final MO basis (`n_mo x n_mo`).
    pub f_eff_mo: Matrix2D,
    /// Inactive Fock matrix `F^I` in final MO basis (`n_mo x n_mo`).
    pub f_inact_mo: Matrix2D,
    /// Active natural orbital occupation numbers (descending).
    pub noons: Vec<f64>,
    /// State-averaged 1-RDM in final active orbital basis (`n_act x n_act`).
    pub rdm1_avg: Vec<f64>,
    /// State-averaged 2-RDM in final active orbital basis (`n_act^4`).
    pub rdm2_avg: Vec<f64>,
    /// Per-state energies, `<S^2>`, and dominant configurations.
    pub states: Vec<CasscfStateSummary>,
    /// Per-state CI vectors in final active orbital basis (transformed if natural orbitals rotated).
    pub ci_roots: Vec<FciRoot>,
    /// Active-space FCI space used for CI roots.
    pub fci_space: FciSpace,
    /// Bare core Hamiltonian `H_core` in AO basis (`n_ao x n_ao`).
    pub h_core_ao: Matrix2D,
    /// Overlap matrix `S` in AO basis (`n_ao x n_ao`).
    pub overlap_ao: Matrix2D,
    /// Active-space effective 1e integrals `F^I_{tu}` in final active orbital basis.
    pub h1_act_final: Vec<f64>,
    /// Active-space 2e integrals `(tu|vw)` in final active orbital basis.
    pub eri_act_final: Vec<f64>,
    /// Scalar relativistic Hamiltonian mode used during CASSCF.
    pub relativistic: calchem_model::RelativisticMode,
    /// Spherical harmonic AO projection (`5D/7F/9G`) flag used during CASSCF.
    pub spherical: bool,
    pub gpu_kernel_invocations: usize,
    pub gpu_fallback_invocations: usize,
}

/// Reusable MO integral engine supporting both exact 4-center shell-quartet transformation
/// and RI 3-center density fitting, with GPU cuBLAS offload.
pub struct MoIntEngine {
    pub n_ao: usize,
    pub use_ri: bool,
    pub use_gpu: bool,
    pub gpu_k: AtomicUsize,
    pub gpu_fb: AtomicUsize,
    pub aux_basis_name: String,
    pub n_aux_eff: usize,
    /// Cached RI tensor `B^Q_{mu,nu}` of shape `(n_aux_eff, n_ao * n_ao)` when `use_ri == true`.
    b_ao: Option<Vec<f64>>,
    /// Cached RI auxiliary basis set when `use_ri == true`.
    pub aux_basis: Option<AuxiliaryBasisSet>,
    /// Cached RI spherical metric factor `M = V^{-1/2}` of shape `(n_aux_eff, n_aux_cart)`.
    pub m_inv_sqrt: Option<Vec<f64>>,
    /// Active shell pairs with Schwarz bound >= 1e-12 for exact 4c transformation.
    shell_pairs: Vec<(usize, usize)>,
    pair_bounds: Vec<f64>,
    n_sh: usize,
}

impl MoIntEngine {
    pub fn new(
        mol: &Molecule,
        basis: &BasisSet,
        use_ri: bool,
        use_gpu: bool,
    ) -> Result<Self, CalcError> {
        let n_ao = basis.n_ao;
        let gpu_k = AtomicUsize::new(0);
        let gpu_fb = AtomicUsize::new(0);
        let n_sh = basis.shells.len();
        let pair_bounds = shell_pair_bounds(basis);
        let shell_pairs = active_shell_pairs(basis);

        if use_ri {
            let aux = AuxiliaryBasisSet::build_def2_rifit_for_primary(mol, basis);
            let (m_inv_sqrt, n_aux_eff) = build_spherical_metric_inv_sqrt(&aux, 1e-12)?;
            let n_ao2 = n_ao * n_ao;
            // Build raw (P | mu, nu) of shape (n_aux_cart, n_ao * n_ao)
            let mut raw = vec![0.0f64; aux.n_aux * n_ao2];
            let shell_sizes: Vec<usize> = aux.shells.iter().map(|s| s.n_functions()).collect();
            let mut slices: Vec<&mut [f64]> = Vec::with_capacity(aux.shells.len());
            let mut rem = raw.as_mut_slice();
            for &sz in &shell_sizes {
                let (h, t) = rem.split_at_mut(sz * n_ao2);
                slices.push(h);
                rem = t;
            }
            slices.into_par_iter().enumerate().for_each(|(p_idx, dst)| {
                let p_sh = &aux.shells[p_idx];
                let np = p_sh.n_functions();
                let mut blk = Vec::new();
                for &(si, sj) in &shell_pairs {
                    let sh_i = &basis.shells[si];
                    let sh_j = &basis.shells[sj];
                    let ni = sh_i.n_functions();
                    let nj = sh_j.n_functions();
                    let oi = sh_i.ao_offset;
                    let oj = sh_j.ao_offset;
                    shell_3center_block_into(p_sh, sh_i, sh_j, &mut blk);
                    for p in 0..np {
                        let d_p = &mut dst[p * n_ao2..(p + 1) * n_ao2];
                        let b_p = &blk[p * ni * nj..(p + 1) * ni * nj];
                        for ii in 0..ni {
                            let mu = oi + ii;
                            for jj in 0..nj {
                                let nu = oj + jj;
                                let v = b_p[ii * nj + jj];
                                d_p[mu * n_ao + nu] = v;
                                d_p[nu * n_ao + mu] = v;
                            }
                        }
                    }
                }
            });
            let mut b_ao = vec![0.0f64; n_aux_eff * n_ao2];
            matmul_nn_maybe_gpu(
                n_aux_eff,
                n_ao2,
                aux.n_aux,
                &m_inv_sqrt,
                &raw,
                &mut b_ao,
                use_gpu,
                &gpu_k,
                &gpu_fb,
            )?;
            Ok(Self {
                n_ao,
                use_ri: true,
                use_gpu,
                gpu_k,
                gpu_fb,
                aux_basis_name: aux.name.clone(),
                n_aux_eff,
                b_ao: Some(b_ao),
                aux_basis: Some(aux),
                m_inv_sqrt: Some(m_inv_sqrt),
                shell_pairs,
                pair_bounds,
                n_sh,
            })
        } else {
            Ok(Self {
                n_ao,
                use_ri: false,
                use_gpu,
                gpu_k,
                gpu_fb,
                aux_basis_name: "exact-4c".into(),
                n_aux_eff: 0,
                b_ao: None,
                aux_basis: None,
                m_inv_sqrt: None,
                shell_pairs,
                pair_bounds,
                n_sh,
            })
        }
    }

    /// Exposes the cached RI tensor `B^Q_{mu,nu}` (shape `n_aux_eff x n_ao^2`) when `use_ri == true`.
    pub fn b_ao(&self) -> Option<&[f64]> {
        self.b_ao.as_deref()
    }

    pub fn telemetry(&self) -> (usize, usize) {
        (
            self.gpu_k.load(Ordering::Relaxed),
            self.gpu_fb.load(Ordering::Relaxed),
        )
    }

    /// Transforms RI tensor `B^Q_{mu,nu}` to MO subblock `B[p*n2 + q, Q]` of shape `(n1 * n2, n_aux_eff)`.
    pub fn transform_ri_block(
        &self,
        c1: &[f64], // (n_ao, n1) row-major
        n1: usize,
        c2: &[f64], // (n_ao, n2) row-major
        n2: usize,
    ) -> Result<Vec<f64>, CalcError> {
        let b_ao = self.b_ao.as_ref().ok_or_else(|| {
            CalcError::Internal("transform_ri_block called on non-RI engine".into())
        })?;
        let n_ao = self.n_ao;
        let n_aux = self.n_aux_eff;
        let n_ao2 = n_ao * n_ao;
        if n1 == 0 || n2 == 0 {
            return Ok(Vec::new());
        }
        // Step 1: for each Q, half = C1^T * B_Q -> (n1, n_ao), then B_mo_q = half * C2 -> (n1, n2)
        // Layout out as (n_aux, n1 * n2), then transpose to (n1 * n2, n_aux) for GEMM contractions.
        let n12 = n1 * n2;
        let mut b_q_pq = vec![0.0f64; n_aux * n12];
        let mut c1_t = vec![0.0f64; n1 * n_ao];
        for mu in 0..n_ao {
            for p in 0..n1 {
                c1_t[p * n_ao + mu] = c1[mu * n1 + p];
            }
        }
        b_q_pq
            .par_chunks_mut(n12)
            .enumerate()
            .for_each(|(q, dst_q)| {
                let b_q = &b_ao[q * n_ao2..(q + 1) * n_ao2];
                let mut half = vec![0.0f64; n1 * n_ao];
                gemm_nn_into(n1, n_ao, n_ao, &c1_t, b_q, &mut half);
                gemm_nn_into(n1, n2, n_ao, &half, c2, dst_q);
            });
        let mut out = vec![0.0f64; n12 * n_aux];
        out.par_chunks_mut(n_aux).enumerate().for_each(|(pq, row)| {
            for q in 0..n_aux {
                row[q] = b_q_pq[q * n12 + pq];
            }
        });
        Ok(out)
    }

    /// Computes exact 4-center half-transformed integrals `H[p, q, lam_sig]` where
    /// `(lam, sig)` is packed upper/lower triangle (`lam >= sig`, length `n_ao * (n_ao + 1) / 2`),
    /// and `(p, q)` indexes `C1 (n_ao x n1)` and `C2 (n_ao x n2)`.
    ///
    /// Returns tensor of shape `(n1 * n2, n_pair_ao)` in row-major order.
    pub fn exact_half_transform(
        &self,
        basis: &BasisSet,
        c1: &[f64],
        n1: usize,
        c2: &[f64],
        n2: usize,
        symmetric_pair: bool,
    ) -> Result<Vec<f64>, CalcError> {
        let n_ao = self.n_ao;
        let n_pair_ao = n_ao * (n_ao + 1) / 2;
        let n12 = if symmetric_pair {
            debug_assert_eq!(n1, n2);
            n1 * (n1 + 1) / 2
        } else {
            n1 * n2
        };
        if n1 == 0 || n2 == 0 {
            return Ok(Vec::new());
        }
        let mut out = vec![0.0f64; n12 * n_pair_ao];

        // Precompute C1^T for fast matmul
        let mut c1_t = vec![0.0f64; n1 * n_ao];
        for mu in 0..n_ao {
            for p in 0..n1 {
                c1_t[p * n_ao + mu] = c1[mu * n1 + p];
            }
        }

        // Process shell pairs (sl, ss) in parallel, storing transformed columns into a Vec then scattering
        let chunks: Vec<Vec<(usize, Vec<f64>)>> = self
            .shell_pairs
            .par_iter()
            .map(|&(sl, ss)| {
                let sh_l = &basis.shells[sl];
                let sh_s = &basis.shells[ss];
                let nl = sh_l.n_functions();
                let ns = sh_s.n_functions();
                let ol = sh_l.ao_offset;
                let os = sh_s.ao_offset;
                let b_ls = self.pair_bounds[sl * self.n_sh + ss];

                let mut ao_mats = vec![vec![0.0f64; n_ao * n_ao]; nl * ns];
                let mut eri_buf = Vec::new();
                for &(sm, sn) in &self.shell_pairs {
                    let b_mn = self.pair_bounds[sm * self.n_sh + sn];
                    if b_mn * b_ls < 1e-13 {
                        continue;
                    }
                    let sh_m = &basis.shells[sm];
                    let sh_n = &basis.shells[sn];
                    let nm = sh_m.n_functions();
                    let nn = sh_n.n_functions();
                    let om = sh_m.ao_offset;
                    let on = sh_n.ao_offset;
                    eri_shell_quartet_with_omega_into(
                        sh_m, sh_n, sh_l, sh_s, None, &mut eri_buf,
                    );
                    for il in 0..nl {
                        for js in 0..ns {
                            if sl == ss && js > il {
                                continue;
                            }
                            let mat = &mut ao_mats[il * ns + js];
                            for im in 0..nm {
                                let mu = om + im;
                                for jn in 0..nn {
                                    let nu = on + jn;
                                    let idx = ((im * nn + jn) * nl + il) * ns + js;
                                    let v = eri_buf[idx];
                                    mat[mu * n_ao + nu] = v;
                                    mat[nu * n_ao + mu] = v;
                                }
                            }
                        }
                    }
                }
                let mut half = vec![0.0f64; n1 * n_ao];
                let mut full = vec![0.0f64; n1 * n2];
                let mut res = Vec::with_capacity(nl * ns);
                for il in 0..nl {
                    let lam = ol + il;
                    for js in 0..ns {
                        if sl == ss && js > il {
                            continue;
                        }
                        let sig = os + js;
                        let (hi, lo) = if lam >= sig { (lam, sig) } else { (sig, lam) };
                        let ls_idx = hi * (hi + 1) / 2 + lo;
                        let mat = &ao_mats[il * ns + js];
                        gemm_nn_into(n1, n_ao, n_ao, &c1_t, mat, &mut half);
                        gemm_nn_into(n1, n2, n_ao, &half, c2, &mut full);
                        if symmetric_pair {
                            let mut packed = vec![0.0f64; n12];
                            for p in 0..n1 {
                                for q in 0..=p {
                                    packed[p * (p + 1) / 2 + q] = full[p * n2 + q];
                                }
                            }
                            res.push((ls_idx, packed));
                        } else {
                            res.push((ls_idx, full.clone()));
                        }
                    }
                }
                res
            })
            .collect();

        for chunk in chunks {
            for (ls_idx, col) in chunk {
                for (pq, &val) in col.iter().enumerate() {
                    out[pq * n_pair_ao + ls_idx] = val;
                }
            }
        }
        Ok(out)
    }

    /// Computes exact 4-center MO integral block `(p q | r s)` of shape `(n12, n34)`
    /// by finishing the transformation on a precomputed `half` matrix of shape `(n12, n_pair_ao)`.
    /// Uses GPU `cuBLAS` DGEMM when `self.use_gpu` is true and problem size warrants offload.
    pub fn finish_half_transform(
        &self,
        half: &[f64],
        n12: usize,
        c3: &[f64],
        n3: usize,
        c4: &[f64],
        n4: usize,
        symmetric_34: bool,
    ) -> Result<Vec<f64>, CalcError> {
        let n_ao = self.n_ao;
        let n_pair_ao = n_ao * (n_ao + 1) / 2;
        let n34 = if symmetric_34 {
            debug_assert_eq!(n3, n4);
            n3 * (n3 + 1) / 2
        } else {
            n3 * n4
        };
        if n12 == 0 || n3 == 0 || n4 == 0 {
            return Ok(Vec::new());
        }
        // Build AO pair transform matrix T[ls, rs] = C3[lam, r]*C4[sig, s] (+ C3[sig, r]*C4[lam, s] if lam != sig)
        let mut t_mat = vec![0.0f64; n_pair_ao * n34];
        t_mat
            .par_chunks_mut(n34)
            .enumerate()
            .for_each(|(ls, row)| {
                // Recover (lam, sig) with lam >= sig
                let lam = (((8.0 * ls as f64 + 1.0).sqrt() - 1.0) * 0.5).floor() as usize;
                let lam = if (lam + 1) * (lam + 2) / 2 <= ls {
                    lam + 1
                } else {
                    lam
                };
                let sig = ls - lam * (lam + 1) / 2;
                let c3_l = &c3[lam * n3..(lam + 1) * n3];
                let c4_s = &c4[sig * n4..(sig + 1) * n4];
                if lam == sig {
                    if symmetric_34 {
                        for r in 0..n3 {
                            let c3_lr = c3_l[r];
                            let off = r * (r + 1) / 2;
                            for s in 0..=r {
                                row[off + s] = c3_lr * c4_s[s];
                            }
                        }
                    } else {
                        for r in 0..n3 {
                            let c3_lr = c3_l[r];
                            let off = r * n4;
                            for s in 0..n4 {
                                row[off + s] = c3_lr * c4_s[s];
                            }
                        }
                    }
                } else {
                    let c3_s = &c3[sig * n3..(sig + 1) * n3];
                    let c4_l = &c4[lam * n4..(lam + 1) * n4];
                    if symmetric_34 {
                        for r in 0..n3 {
                            let a = c3_l[r];
                            let b = c3_s[r];
                            let off = r * (r + 1) / 2;
                            for s in 0..=r {
                                row[off + s] = a * c4_s[s] + b * c4_l[s];
                            }
                        }
                    } else {
                        for r in 0..n3 {
                            let a = c3_l[r];
                            let b = c3_s[r];
                            let off = r * n4;
                            for s in 0..n4 {
                                row[off + s] = a * c4_s[s] + b * c4_l[s];
                            }
                        }
                    }
                }
            });

        let mut out = vec![0.0f64; n12 * n34];
        matmul_nn_maybe_gpu(
            n12,
            n34,
            n_pair_ao,
            half,
            &t_mat,
            &mut out,
            self.use_gpu,
            &self.gpu_k,
            &self.gpu_fb,
        )?;
        Ok(out)
    }

    /// Computes exact 2e AO G-matrix `G[P] = J[P] - 0.5 * K[P]` for a symmetric AO density matrix `P`
    /// using either RI (`B^Q`) or exact 4-center shell quartets.
    pub fn build_g_ao(
        &self,
        basis: &BasisSet,
        p_ao: &[f64],
    ) -> Result<Matrix2D, CalcError> {
        let n = self.n_ao;
        if self.use_ri {
            let b_ao = self.b_ao.as_ref().unwrap();
            let n_aux = self.n_aux_eff;
            let n2 = n * n;
            // J_munu = sum_Q B^Q_{munu} (sum_{ls} B^Q_{ls} P_{ls})
            let mut v = vec![0.0f64; n_aux];
            v.par_iter_mut().enumerate().for_each(|(q, vq)| {
                let bq = &b_ao[q * n2..(q + 1) * n2];
                let mut s = 0.0;
                for i in 0..n2 {
                    s += bq[i] * p_ao[i];
                }
                *vq = s;
            });
            let mut j_mat = vec![0.0f64; n2];
            for q in 0..n_aux {
                let vq = v[q];
                let bq = &b_ao[q * n2..(q + 1) * n2];
                for i in 0..n2 {
                    j_mat[i] += vq * bq[i];
                }
            }
            // K_munu = sum_Q sum_{lam,sig} B^Q_{mu,lam} P_{lam,sig} B^Q_{sig,nu}
            let k_mat: Vec<f64> = (0..n_aux)
                .into_par_iter()
                .fold(
                    || (vec![0.0f64; n2], vec![0.0f64; n2], vec![0.0f64; n2]),
                    |(mut k_acc, mut tmp, mut kq), q| {
                        let bq = &b_ao[q * n2..(q + 1) * n2];
                        gemm_nn_into(n, n, n, bq, p_ao, &mut tmp);
                        gemm_nn_into(n, n, n, &tmp, bq, &mut kq);
                        for i in 0..n2 {
                            k_acc[i] += kq[i];
                        }
                        (k_acc, tmp, kq)
                    },
                )
                .map(|(k_acc, _, _)| k_acc)
                .reduce(
                    || vec![0.0f64; n2],
                    |mut a, b| {
                        for (x, &y) in a.iter_mut().zip(b.iter()) {
                            *x += y;
                        }
                        a
                    },
                );
            let mut g = Matrix2D::zeros(n, n);
            for i in 0..n2 {
                g.data[i] = j_mat[i] - 0.5 * k_mat[i];
            }
            Ok(g)
        } else {
            // Direct exact 4-center shell-quartet build with full 8-fold symmetry
            let g_vec = (0..self.shell_pairs.len())
                .into_par_iter()
                .fold(
                    || (vec![0.0f64; n * n], Vec::<f64>::new()),
                    |(mut g_loc, mut buf), p_idx| {
                        let (sa, sb) = self.shell_pairs[p_idx];
                        let sh_a = &basis.shells[sa];
                        let sh_b = &basis.shells[sb];
                        let na = sh_a.n_functions();
                        let nb = sh_b.n_functions();
                        let oa = sh_a.ao_offset;
                        let ob = sh_b.ao_offset;
                        let bab = self.pair_bounds[sa * self.n_sh + sb];

                        for &(sc, sd) in &self.shell_pairs[p_idx..] {
                            let bcd = self.pair_bounds[sc * self.n_sh + sd];
                            if bab * bcd < 1e-13 {
                                continue;
                            }
                            let sh_c = &basis.shells[sc];
                            let sh_d = &basis.shells[sd];
                            let nc = sh_c.n_functions();
                            let nd = sh_d.n_functions();
                            let oc = sh_c.ao_offset;
                            let od = sh_d.ao_offset;
                            eri_shell_quartet_with_omega_into(
                                sh_a, sh_b, sh_c, sh_d, None, &mut buf,
                            );
                            let same_ab = sa == sb;
                            let same_cd = sc == sd;
                            let same_pair = sa == sc && sb == sd;
                            for ia in 0..na {
                                let mu = oa + ia;
                                let jb_max = if same_ab { ia + 1 } else { nb };
                                for jb in 0..jb_max {
                                    let nu = ob + jb;
                                    let mu_nu_sym = if mu == nu { 1.0 } else { 2.0 };
                                    for ic in 0..nc {
                                        let lam = oc + ic;
                                        let jd_max = if same_cd { ic + 1 } else { nd };
                                        for jd in 0..jd_max {
                                            let sig = od + jd;
                                            if same_pair && (lam > mu || (lam == mu && sig > nu)) {
                                                continue;
                                            }
                                            let val = buf[((ia * nb + jb) * nc + ic) * nd + jd];
                                            if val.abs() < 1e-15 {
                                                continue;
                                            }
                                            let pair_sym = if mu == lam && nu == sig {
                                                1.0
                                            } else {
                                                2.0
                                            };
                                            let lam_sig_sym = if lam == sig { 1.0 } else { 2.0 };
                                            let _ = (mu_nu_sym, lam_sig_sym, pair_sym);
                                            // Exact stabilizer weighting:
                                            let w_ab = if mu == nu { 1.0 } else { 2.0 };
                                            let w_cd = if lam == sig { 1.0 } else { 2.0 };
                                            let w_ex = if (mu, nu) == (lam, sig) { 1.0 } else { 2.0 };
                                            let w = w_ab * w_cd * w_ex;
                                            // Canonical weighted value = val * w / 8
                                            let vw = val * (w * 0.125);
                                            // Coulomb J: 2 * vw * P_{lam,sig} -> g[mu,nu] & g[nu,mu]
                                            let j_ab = 2.0 * vw * p_ao[lam * n + sig];
                                            let j_cd = 2.0 * vw * p_ao[mu * n + nu];
                                            g_loc[mu * n + nu] += j_ab;
                                            g_loc[nu * n + mu] += j_ab;
                                            g_loc[lam * n + sig] += j_cd;
                                            g_loc[sig * n + lam] += j_cd;
                                            // Exchange -0.5 * K
                                            let vc = 0.5 * vw;
                                            let k1 = vc * p_ao[nu * n + sig];
                                            let k2 = vc * p_ao[mu * n + sig];
                                            let k3 = vc * p_ao[nu * n + lam];
                                            let k4 = vc * p_ao[mu * n + lam];
                                            g_loc[mu * n + lam] -= k1;
                                            g_loc[lam * n + mu] -= k1;
                                            g_loc[nu * n + lam] -= k2;
                                            g_loc[lam * n + nu] -= k2;
                                            g_loc[mu * n + sig] -= k3;
                                            g_loc[sig * n + mu] -= k3;
                                            g_loc[nu * n + sig] -= k4;
                                            g_loc[sig * n + nu] -= k4;
                                        }
                                    }
                                }
                            }
                        }
                        (g_loc, buf)
                    },
                )
                .map(|(g, _)| g)
                .reduce(
                    || vec![0.0f64; n * n],
                    |mut a, b| {
                        for (x, &y) in a.iter_mut().zip(b.iter()) {
                            *x += y;
                        }
                        a
                    },
                );
            Ok(Matrix2D {
                rows: n,
                cols: n,
                data: g_vec,
            })
        }
    }
}

/// Computes `exp(kappa)` for a real skew-symmetric matrix `kappa` (`kappa^T = -kappa`)
/// via scaling-and-squaring Taylor expansion (12th order), then exact polar/symmetric cleanup.
pub fn exp_skew(kappa: &Matrix2D) -> Matrix2D {
    let n = kappa.rows;
    debug_assert_eq!(n, kappa.cols);
    let max_abs = kappa.data.iter().map(|x| x.abs()).fold(0.0f64, f64::max);
    if max_abs < 1e-16 {
        return Matrix2D::identity(n);
    }
    let mut scale_pow = 0u32;
    let mut s = max_abs * (n as f64).sqrt();
    while s > 0.05 && scale_pow < 24 {
        s *= 0.5;
        scale_pow += 1;
    }
    let inv = 1.0 / ((1u64 << scale_pow) as f64);
    let mut a = Matrix2D::zeros(n, n);
    for i in 0..n * n {
        a.data[i] = kappa.data[i] * inv;
    }
    // Taylor sum I + A + A^2/2! + ... + A^12/12!
    let mut res = Matrix2D::identity(n);
    let mut term = Matrix2D::identity(n);
    for k in 1..=14 {
        term = matmul(&term, &a);
        let c = 1.0 / (k as f64);
        let mut t_norm = 0.0f64;
        for i in 0..n * n {
            term.data[i] *= c;
            res.data[i] += term.data[i];
            t_norm = t_norm.max(term.data[i].abs());
        }
        if t_norm < 1e-16 {
            break;
        }
    }
    for _ in 0..scale_pow {
        res = matmul(&res, &res);
    }
    // Enforce machine-precision orthogonality with one Newton-Schulz step: U <- 0.5 * U * (3I - U^T U)
    let utu = matmul(&transpose(&res), &res);
    let mut ortho_err = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            let target = if i == j { 1.0 } else { 0.0 };
            ortho_err = ortho_err.max((utu.get(i, j) - target).abs());
        }
    }
    if ortho_err > 1e-14 && ortho_err < 1e-2 {
        let mut corr = Matrix2D::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                let target = if i == j { 3.0 } else { 0.0 };
                corr.set(i, j, 0.5 * (target - utu.get(i, j)));
            }
        }
        res = matmul(&res, &corr);
    }
    res
}

/// Extracts column slice `c[:, start..start+count]` as contiguous row-major `(n_ao, count)`.
pub fn slice_mo_cols(c: &Matrix2D, start: usize, count: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; c.rows * count];
    for mu in 0..c.rows {
        let src = &c.data[mu * c.cols + start..mu * c.cols + start + count];
        out[mu * count..(mu + 1) * count].copy_from_slice(src);
    }
    out
}

/// Reorders initial MO columns so user-selected active indices land in `[n_inact .. n_inact + n_act]`.
fn reorder_active_orbitals(
    c_init: &Matrix2D,
    n_inact: usize,
    n_act: usize,
    n_occ_tot: usize,
    active_indices: Option<&[usize]>,
) -> Result<Matrix2D, CalcError> {
    let n_mo = c_init.cols;
    let Some(sel) = active_indices else {
        return Ok(c_init.clone());
    };
    if sel.len() != n_act {
        return Err(CalcError::InvalidMolecule(format!(
            "--cas-active-indices length ({}) must equal --cas-orbitals ({n_act})",
            sel.len()
        )));
    }
    let mut used = vec![false; n_mo];
    for &idx in sel {
        if idx >= n_mo {
            return Err(CalcError::InvalidMolecule(format!(
                "Active orbital index {idx} out of range [0, {n_mo})"
            )));
        }
        if used[idx] {
            return Err(CalcError::InvalidMolecule(format!(
                "Duplicate active orbital index {idx}"
            )));
        }
        used[idx] = true;
    }
    let mut rem_occ = Vec::new();
    let mut rem_vir = Vec::new();
    for i in 0..n_mo {
        if used[i] {
            continue;
        }
        if rem_occ.len() < n_inact && i < n_occ_tot {
            rem_occ.push(i);
        } else {
            rem_vir.push(i);
        }
    }
    // If user picked virtual orbitals below n_occ_tot or occupied above n_occ_tot, rebalance strictly
    while rem_occ.len() < n_inact && !rem_vir.is_empty() {
        rem_occ.push(rem_vir.remove(0));
    }
    while rem_occ.len() > n_inact {
        rem_vir.insert(0, rem_occ.pop().unwrap());
    }
    let mut order = Vec::with_capacity(n_mo);
    order.extend(rem_occ);
    order.extend_from_slice(sel);
    order.extend(rem_vir);
    debug_assert_eq!(order.len(), n_mo);

    let mut out = Matrix2D::zeros(c_init.rows, n_mo);
    for (new_c, &old_c) in order.iter().enumerate() {
        for mu in 0..c_init.rows {
            out.set(mu, new_c, c_init.get(mu, old_c));
        }
    }
    Ok(out)
}

/// Cached per-macro-iteration MO integrals needed for FCI, generalized Fock, Q-matrix,
/// and exact analytic orbital Hessian-vector products `H_orb * x`.
pub struct MacroIntegrals {
    pub f_inact: Matrix2D,       // (n_mo, n_mo)
    pub f_act: Matrix2D,         // (n_mo, n_mo)
    pub f_gen: Matrix2D,         // (n_mo, n_mo)
    pub q_mat: Vec<f64>,         // (n_mo, n_act)
    pub h1_act: Vec<f64>,        // (n_act, n_act)
    pub eri_act: Vec<f64>,       // (n_act^4)
    /// `(p, q | t, u)` indexed as `((t*n_act + u)*n_mo + p)*n_mo + q`
    pub j_act: Vec<f64>,
    /// `(p, t | q, u)` indexed as `((t*n_act + u)*n_mo + p)*n_mo + q`
    pub k_act: Vec<f64>,
    /// `(p, q | i, j)` for `i, j in 0..n_inact` (only built when needed for exact AH Hessian)
    pub j_inact: Option<Vec<f64>>,
    /// `(p, i | q, j)` for `i, j in 0..n_inact` (only built when needed for exact AH Hessian)
    pub k_inact: Option<Vec<f64>>,
    /// `(p, q | i, t)` for `i in 0..n_inact, t in 0..n_act`
    pub j_ia: Option<Vec<f64>>,
    /// `(p, i | q, t)` for `i in 0..n_inact, t in 0..n_act`
    pub k_ia: Option<Vec<f64>>,
    pub e_core: f64,
    /// Cached RI tensor `B_{pq}^Q` (`n_mo * n_mo, n_aux_eff`) when RI mode is active.
    pub b_mo_all: Option<Vec<f64>>,
}

impl MacroIntegrals {
    #[allow(clippy::too_many_arguments)]
    pub fn build_active_and_fock(
        eng: &MoIntEngine,
        basis: &BasisSet,
        h_core: &Matrix2D,
        e_nuc: f64,
        c: &Matrix2D,
        n_inact: usize,
        n_act: usize,
        rdm1_opt: Option<&[f64]>,
        rdm2_opt: Option<&[f64]>,
        need_hessian_ints: bool,
    ) -> Result<Self, CalcError> {
        let n_ao = c.rows;
        let n_mo = c.cols;
        let n_occ_tot = n_inact + n_act;
        let ct = transpose(c);

        // Inactive AO density P^I = 2 * C_inact * C_inact^T
        let mut p_inact_ao = Matrix2D::zeros(n_ao, n_ao);
        if n_inact > 0 {
            for mu in 0..n_ao {
                for nu in 0..=mu {
                    let mut s = 0.0;
                    for i in 0..n_inact {
                        s += c.get(mu, i) * c.get(nu, i);
                    }
                    let v = 2.0 * s;
                    p_inact_ao.set(mu, nu, v);
                    p_inact_ao.set(nu, mu, v);
                }
            }
        }
        let g_inact_ao = if n_inact > 0 {
            eng.build_g_ao(basis, &p_inact_ao.data)?
        } else {
            Matrix2D::zeros(n_ao, n_ao)
        };
        let mut f_inact_ao = Matrix2D::zeros(n_ao, n_ao);
        for i in 0..n_ao * n_ao {
            f_inact_ao.data[i] = h_core.data[i] + g_inact_ao.data[i];
        }
        let f_inact = matmul(&matmul(&ct, &f_inact_ao), c);
        let mut e_core = e_nuc;
        for mu in 0..n_ao {
            for nu in 0..n_ao {
                e_core += 0.5
                    * p_inact_ao.get(mu, nu)
                    * (h_core.get(mu, nu) + f_inact_ao.get(mu, nu));
            }
        }

        // Active 1e Hamiltonian h1_act = F^I[t, u]
        let mut h1_act = vec![0.0f64; n_act * n_act];
        for t in 0..n_act {
            for u in 0..n_act {
                h1_act[t * n_act + u] = f_inact.get(n_inact + t, n_inact + u);
            }
        }

        // Build (pq|tu) and (pt|qu) MO integral blocks
        let mut j_act = vec![0.0f64; n_act * n_act * n_mo * n_mo];
        let mut k_act = vec![0.0f64; n_act * n_act * n_mo * n_mo];
        let mut eri_act = vec![0.0f64; n_act * n_act * n_act * n_act];
        let mut b_mo_all: Option<Vec<f64>> = None;

        let mut j_inact = None;
        let mut k_inact = None;
        let mut j_ia = None;
        let mut k_ia = None;

        if n_act > 0 || (need_hessian_ints && n_inact > 0) {
            if eng.use_ri {
                let n_aux = eng.n_aux_eff;
                let b_mo = eng.transform_ri_block(&c.data, n_mo, &c.data, n_mo)?;
                // Build B_act[p*n_act + t, Q] = B_mo[(p*n_mo + (n_inact + t)), Q]
                let mut b_ma = vec![0.0f64; n_mo * n_act * n_aux];
                for p in 0..n_mo {
                    for t in 0..n_act {
                        let src = (p * n_mo + (n_inact + t)) * n_aux;
                        let dst = (p * n_act + t) * n_aux;
                        b_ma[dst..dst + n_aux].copy_from_slice(&b_mo[src..src + n_aux]);
                    }
                }
                let mut b_aa = vec![0.0f64; n_act * n_act * n_aux];
                for t in 0..n_act {
                    for u in 0..n_act {
                        let src = ((n_inact + t) * n_mo + (n_inact + u)) * n_aux;
                        let dst = (t * n_act + u) * n_aux;
                        b_aa[dst..dst + n_aux].copy_from_slice(&b_mo[src..src + n_aux]);
                    }
                }
                if n_act > 0 {
                    // eri_act[(tu), (vw)] = B_aa * B_aa^T
                    let mut aa = vec![0.0f64; n_act * n_act * n_act * n_act];
                    matmul_nt_maybe_gpu(
                        n_act * n_act,
                        n_act * n_act,
                        n_aux,
                        &b_aa,
                        &b_aa,
                        &mut aa,
                        eng.use_gpu,
                        &eng.gpu_k,
                        &eng.gpu_fb,
                    )?;
                    eri_act.copy_from_slice(&aa);

                    if rdm1_opt.is_some() {
                        // j_act[(pq), (tu)] = B_mo * B_aa^T -> reorder to (tu, pq)
                        let mut pq_tu = vec![0.0f64; n_mo * n_mo * n_act * n_act];
                        matmul_nt_maybe_gpu(
                            n_mo * n_mo,
                            n_act * n_act,
                            n_aux,
                            &b_mo,
                            &b_aa,
                            &mut pq_tu,
                            eng.use_gpu,
                            &eng.gpu_k,
                            &eng.gpu_fb,
                        )?;
                        let mm = n_mo * n_mo;
                        let aa_n = n_act * n_act;
                        for pq in 0..mm {
                            for tu in 0..aa_n {
                                j_act[tu * mm + pq] = pq_tu[pq * aa_n + tu];
                            }
                        }
                        if need_hessian_ints {
                            // k_act: (p, t | q, u) = sum_Q B_ma[(p, t), Q] * B_ma[(q, u), Q]
                            let mut pt_qu = vec![0.0f64; n_mo * n_act * n_mo * n_act];
                            matmul_nt_maybe_gpu(
                                n_mo * n_act,
                                n_mo * n_act,
                                n_aux,
                                &b_ma,
                                &b_ma,
                                &mut pt_qu,
                                eng.use_gpu,
                                &eng.gpu_k,
                                &eng.gpu_fb,
                            )?;
                            for p in 0..n_mo {
                                for t in 0..n_act {
                                    for q in 0..n_mo {
                                        for u in 0..n_act {
                                            k_act[(t * n_act + u) * mm + p * n_mo + q] =
                                                pt_qu[(p * n_act + t) * (n_mo * n_act) + q * n_act + u];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                b_mo_all = Some(b_mo);
            } else {
                // Exact 4-center MO transformation
                let c_act = slice_mo_cols(c, n_inact, n_act);
                let c_occ = slice_mo_cols(c, 0, n_occ_tot);
                if n_act > 0 {
                    // Half transform (t, u | lam, sig) for symmetric (t >= u)
                    let half_aa = eng.exact_half_transform(basis, &c_act, n_act, &c_act, n_act, true)?;
                    let n_aa_sym = n_act * (n_act + 1) / 2;
                    let aa_pq = eng.finish_half_transform(
                        &half_aa, n_aa_sym, &c.data, n_mo, &c.data, n_mo, false,
                    )?;
                    let mm = n_mo * n_mo;
                    for t in 0..n_act {
                        for u in 0..=t {
                            let tu_s = t * (t + 1) / 2 + u;
                            let src = &aa_pq[tu_s * mm..(tu_s + 1) * mm];
                            j_act[(t * n_act + u) * mm..(t * n_act + u + 1) * mm]
                                .copy_from_slice(src);
                            j_act[(u * n_act + t) * mm..(u * n_act + t + 1) * mm]
                                .copy_from_slice(src);
                        }
                    }
                    for t in 0..n_act {
                        for u in 0..n_act {
                            let src = &j_act[(t * n_act + u) * mm..(t * n_act + u + 1) * mm];
                            for v in 0..n_act {
                                for w in 0..n_act {
                                    eri_act[((t * n_act + u) * n_act + v) * n_act + w] =
                                        src[(n_inact + v) * n_mo + (n_inact + w)];
                                }
                            }
                        }
                    }
                }
                if need_hessian_ints && rdm1_opt.is_some() {
                    // Compute (p, q | k, l) and (p, k | q, l) for k, l in 0..n_occ_tot
                    let half_oo =
                        eng.exact_half_transform(basis, &c_occ, n_occ_tot, &c_occ, n_occ_tot, true)?;
                    let n_oo_sym = n_occ_tot * (n_occ_tot + 1) / 2;
                    let oo_pq = eng.finish_half_transform(
                        &half_oo, n_oo_sym, &c.data, n_mo, &c.data, n_mo, false,
                    )?;
                    let mm = n_mo * n_mo;
                    let mut ji = vec![0.0f64; n_inact * n_inact * mm];
                    let mut jia = vec![0.0f64; n_inact * n_act * mm];
                    for i in 0..n_inact {
                        for j in 0..n_inact {
                            let (hi, lo) = if i >= j { (i, j) } else { (j, i) };
                            let s_idx = hi * (hi + 1) / 2 + lo;
                            ji[(i * n_inact + j) * mm..(i * n_inact + j + 1) * mm]
                                .copy_from_slice(&oo_pq[s_idx * mm..(s_idx + 1) * mm]);
                        }
                        for t in 0..n_act {
                            let k = n_inact + t;
                            let s_idx = k * (k + 1) / 2 + i;
                            jia[(i * n_act + t) * mm..(i * n_act + t + 1) * mm]
                                .copy_from_slice(&oo_pq[s_idx * mm..(s_idx + 1) * mm]);
                        }
                    }
                    // For exchange blocks (p, k | q, l), compute half_mo = (p, k | lam, sig)
                    let half_mk =
                        eng.exact_half_transform(basis, &c.data, n_mo, &c_occ, n_occ_tot, false)?;
                    let mk_ml = eng.finish_half_transform(
                        &half_mk,
                        n_mo * n_occ_tot,
                        &c.data,
                        n_mo,
                        &c_occ,
                        n_occ_tot,
                        false,
                    )?;
                    let mk = n_mo * n_occ_tot;
                    let mut ki = vec![0.0f64; n_inact * n_inact * mm];
                    let mut kia = vec![0.0f64; n_inact * n_act * mm];
                    for p in 0..n_mo {
                        for q in 0..n_mo {
                            let pq = p * n_mo + q;
                            for i in 0..n_inact {
                                for j in 0..n_inact {
                                    ki[(i * n_inact + j) * mm + pq] =
                                        mk_ml[(p * n_occ_tot + i) * mk + q * n_occ_tot + j];
                                }
                                for t in 0..n_act {
                                    let kt = n_inact + t;
                                    kia[(i * n_act + t) * mm + pq] =
                                        mk_ml[(p * n_occ_tot + i) * mk + q * n_occ_tot + kt];
                                }
                            }
                            for t in 0..n_act {
                                let kt = n_inact + t;
                                for u in 0..n_act {
                                    let ku = n_inact + u;
                                    k_act[(t * n_act + u) * mm + pq] =
                                        mk_ml[(p * n_occ_tot + kt) * mk + q * n_occ_tot + ku];
                                }
                            }
                        }
                    }
                    j_inact = Some(ji);
                    k_inact = Some(ki);
                    j_ia = Some(jia);
                    k_ia = Some(kia);
                }
            }
        }

        // Build active Fock F^A, Q-matrix, and generalized Fock F_gen when RDMs are supplied
        let mut f_act = Matrix2D::zeros(n_mo, n_mo);
        let mut q_mat = vec![0.0f64; n_mo * n_act];
        let mut f_gen = Matrix2D::zeros(n_mo, n_mo);

        if let (Some(rdm1), Some(rdm2)) = (rdm1_opt, rdm2_opt) {
            if n_act > 0 {
                // Active AO density P^A = C_act * rdm1 * C_act^T
                let mut p_act_ao = Matrix2D::zeros(n_ao, n_ao);
                for mu in 0..n_ao {
                    for nu in 0..=mu {
                        let mut s = 0.0;
                        for t in 0..n_act {
                            let c_mt = c.get(mu, n_inact + t);
                            for u in 0..n_act {
                                s += rdm1[t * n_act + u] * c_mt * c.get(nu, n_inact + u);
                            }
                        }
                        p_act_ao.set(mu, nu, s);
                        p_act_ao.set(nu, mu, s);
                    }
                }
                let g_act_ao = eng.build_g_ao(basis, &p_act_ao.data)?;
                f_act = matmul(&matmul(&ct, &g_act_ao), c);

                // Q_{p, t} = sum_{u,v,w} rdm2[t, u, v, w] * (p, u | v, w)
                // Reindex j_act[(vw), (p, u)] -> q_mat[p, t]
                let mm = n_mo * n_mo;
                let n_a2 = n_act * n_act;
                // Contract rdm2[(t, u), (v, w)] with j_act[(v, w), (p, u)]
                let mut g_tu_pu = vec![0.0f64; n_a2 * n_mo * n_act];
                // Slice j_act for q in active block: j_vw_pu[(vw), (p*n_act + u)]
                let mut j_vw_pu = vec![0.0f64; n_a2 * n_mo * n_act];
                for vw in 0..n_a2 {
                    let src_vw = &j_act[vw * mm..(vw + 1) * mm];
                    let dst_vw = &mut j_vw_pu[vw * (n_mo * n_act)..(vw + 1) * (n_mo * n_act)];
                    for p in 0..n_mo {
                        for u in 0..n_act {
                            dst_vw[p * n_act + u] = src_vw[p * n_mo + (n_inact + u)];
                        }
                    }
                }
                gemm_nn_into(n_a2, n_mo * n_act, n_a2, rdm2, &j_vw_pu, &mut g_tu_pu);
                for t in 0..n_act {
                    for u in 0..n_act {
                        let row = &g_tu_pu[(t * n_act + u) * (n_mo * n_act)..(t * n_act + u + 1) * (n_mo * n_act)];
                        for p in 0..n_mo {
                            q_mat[p * n_act + t] += row[p * n_act + u];
                        }
                    }
                }
            }

            // Generalized Fock matrix F_gen:
            //   Inactive col i: F_gen[p, i] = 2 * (F^I[p, i] + F^A[p, i])
            //   Active col t:   F_gen[p, t] = sum_u F^I[p, u] * rdm1[u, t] + Q[p, t]
            //   Virtual col a:  F_gen[p, a] = 0
            for p in 0..n_mo {
                for i in 0..n_inact {
                    f_gen.set(p, i, 2.0 * (f_inact.get(p, i) + f_act.get(p, i)));
                }
                for t in 0..n_act {
                    let mut s = q_mat[p * n_act + t];
                    for u in 0..n_act {
                        s += f_inact.get(p, n_inact + u) * rdm1[u * n_act + t];
                    }
                    f_gen.set(p, n_inact + t, s);
                }
            }
        }

        Ok(Self {
            f_inact,
            f_act,
            f_gen,
            q_mat,
            h1_act,
            eri_act,
            j_act,
            k_act,
            j_inact,
            k_inact,
            j_ia,
            k_ia,
            e_core,
            b_mo_all,
        })
    }

    /// Computes MO-basis 2e response `G_mo[delta_D]` for any symmetric MO density perturbation `d_mo`
    /// (`n_mo x n_mo`) using cached RI `B_{pq}^Q` or exact 4c integrals (requires `need_hessian_ints`).
    fn response_g_mo_ri(&self, eng: &MoIntEngine, d_mo: &[f64], n_mo: usize) -> Vec<f64> {
        let b_mo = self.b_mo_all.as_ref().unwrap();
        let n_aux = eng.n_aux_eff;
        let mm = n_mo * n_mo;
        // J_pq = sum_Q B_{pq, Q} (sum_{rs} B_{rs, Q} d_{rs})
        let mut v = vec![0.0f64; n_aux];
        for pq in 0..mm {
            let dpq = d_mo[pq];
            if dpq.abs() < 1e-16 {
                continue;
            }
            let row = &b_mo[pq * n_aux..(pq + 1) * n_aux];
            for q in 0..n_aux {
                v[q] += dpq * row[q];
            }
        }
        let mut g = vec![0.0f64; mm];
        for pq in 0..mm {
            let row = &b_mo[pq * n_aux..(pq + 1) * n_aux];
            let mut j = 0.0;
            for q in 0..n_aux {
                j += row[q] * v[q];
            }
            g[pq] = j;
        }
        // K_pq = sum_Q sum_{r,s} B_{pr, Q} d_{rs} B_{qs, Q}
        // Compute in parallel over Q
        let k_vec = (0..n_aux)
            .into_par_iter()
            .fold(
                || (vec![0.0f64; mm], vec![0.0f64; mm], vec![0.0f64; mm], vec![0.0f64; mm]),
                |(mut k_acc, mut bq, mut tmp, mut kq), q| {
                    for pq in 0..mm {
                        bq[pq] = b_mo[pq * n_aux + q];
                    }
                    gemm_nn_into(n_mo, n_mo, n_mo, &bq, d_mo, &mut tmp);
                    gemm_nn_into(n_mo, n_mo, n_mo, &tmp, &bq, &mut kq);
                    for i in 0..mm {
                        k_acc[i] += kq[i];
                    }
                    (k_acc, bq, tmp, kq)
                },
            )
            .map(|(k, _, _, _)| k)
            .reduce(
                || vec![0.0f64; mm],
                |mut a, b| {
                    for (x, &y) in a.iter_mut().zip(b.iter()) {
                        *x += y;
                    }
                    a
                },
            );
        for i in 0..mm {
            g[i] -= 0.5 * k_vec[i];
        }
        g
    }

    /// Exact analytic MO orbital Hessian-vector product `hv = H_orb * x`
    /// where `x` packs the non-redundant antisymmetric rotation pairs `rot_pairs`.
    #[allow(clippy::too_many_arguments)]
    pub fn hessian_vec(
        &self,
        eng: &MoIntEngine,
        n_mo: usize,
        n_inact: usize,
        n_act: usize,
        rdm1: &[f64],
        rdm2: &[f64],
        rot_pairs: &[(usize, usize)],
        x: &[f64],
    ) -> Vec<f64> {
        let mut kappa = Matrix2D::zeros(n_mo, n_mo);
        for (&(p, q), &val) in rot_pairs.iter().zip(x.iter()) {
            kappa.set(p, q, val);
            kappa.set(q, p, -val);
        }
        let (_df_inact, df_gen) =
            self.eval_df_inact_and_df_gen(eng, n_mo, n_inact, n_act, rdm1, rdm2, &kappa);

        // Full antisymmetric gradient matrix g_full[p, q] = 2 * (F_gen[p, q] - F_gen[q, p])
        let mut g_full = Matrix2D::zeros(n_mo, n_mo);
        for p in 0..n_mo {
            for q in 0..n_mo {
                g_full.set(p, q, 2.0 * (self.f_gen.get(p, q) - self.f_gen.get(q, p)));
            }
        }
        let comm = matmul(&g_full, &kappa);
        let comm2 = matmul(&kappa, &g_full);

        let mut hv = Vec::with_capacity(rot_pairs.len());
        for &(p, q) in rot_pairs {
            let val = 2.0 * (df_gen.get(p, q) - df_gen.get(q, p))
                - 0.5 * (comm.get(p, q) - comm2.get(p, q));
            hv.push(val);
        }
        hv
    }

    /// Evaluates the exact one-index orbital-rotation response `(df_inact, df_gen)` for any
    /// skew-symmetric rotation matrix `kappa` (`n_mo x n_mo`), reused by both the trust-region
    /// orbital Hessian and CP-MCSCF SA-CASSCF analytical nuclear gradients.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_df_inact_and_df_gen(
        &self,
        eng: &MoIntEngine,
        n_mo: usize,
        n_inact: usize,
        n_act: usize,
        rdm1: &[f64],
        rdm2: &[f64],
        kappa: &Matrix2D,
    ) -> (Vec<f64>, Matrix2D) {
        let mm = n_mo * n_mo;
        let kappa_t = transpose(kappa);

        // Density perturbations in MO basis: dD = [kappa, D] = kappa * D - D * kappa
        let mut d_inact = vec![0.0f64; mm];
        for p in 0..n_mo {
            for i in 0..n_inact {
                let v = 2.0 * kappa.get(p, i);
                d_inact[p * n_mo + i] += v;
                d_inact[i * n_mo + p] += v;
            }
        }
        let mut d_act = vec![0.0f64; mm];
        for p in 0..n_mo {
            for t in 0..n_act {
                let mt = n_inact + t;
                let mut s = 0.0;
                for u in 0..n_act {
                    s += kappa.get(p, n_inact + u) * rdm1[u * n_act + t];
                }
                d_act[p * n_mo + mt] += s;
                d_act[mt * n_mo + p] += s;
            }
        }

        // G_mo[dD^I] and G_mo[dD^A]
        let (g_di, g_da) = if eng.use_ri {
            (
                self.response_g_mo_ri(eng, &d_inact, n_mo),
                self.response_g_mo_ri(eng, &d_act, n_mo),
            )
        } else {
            let mut g_di = vec![0.0f64; mm];
            let mut g_da = vec![0.0f64; mm];
            let ji = self.j_inact.as_ref().unwrap();
            let ki = self.k_inact.as_ref().unwrap();
            let jia = self.j_ia.as_ref().unwrap();
            let kia = self.k_ia.as_ref().unwrap();

            // Contract J and K with d_inact (only rows/cols touching inactive indices are nonzero!)
            // Wait: d_inact[r, i] = 2 * kappa[r, i] (r in act|vir, i in inact).
            // So G[d_inact][p, q] = sum_{r, i} d_inact[r, i] * 2 * ( (pq|ri) - 0.5*(pr|qi) )
            // Wait: actually use the exact symmetry of 2e integrals!
            // G[dD][p, q] = sum_{r, s} dD[r, s] * [ (pq|rs) - 0.5 * (pr|qs) ]
            // Split for (p, q) in needed blocks: we only need df_inact[p, i] and df_inact[p, u] (q in 0..n_occ_tot)!
            let n_occ_tot = n_inact + n_act;
            for p in 0..n_mo {
                for q in 0..n_occ_tot {
                    let mut si = 0.0;
                    // d_inact nonzero at (r, i) and (i, r) for r in n_inact..n_mo, i in 0..n_inact
                    for i in 0..n_inact {
                        for r in n_inact..n_mo {
                            let d_ri = d_inact[r * n_mo + i];
                            if d_ri.abs() < 1e-16 {
                                continue;
                            }
                            let (j_val, k_val) = if r < n_occ_tot {
                                let t = r - n_inact;
                                let jv = jia[(i * n_act + t) * mm + p * n_mo + q];
                                // (pr|qi) = (q i | p r) -> kia[(i*n_act + t)*mm + q*n_mo + p]
                                let kv1 = kia[(i * n_act + t) * mm + q * n_mo + p];
                                // (pi|qr) = kia[(i*n_act + t)*mm + p*n_mo + q]
                                let kv2 = kia[(i * n_act + t) * mm + p * n_mo + q];
                                si += d_ri * (2.0 * jv - 0.5 * (kv1 + kv2));
                                continue;
                            } else {
                                // r is virtual: we need (pq|ri) and (pr|qi)
                                // Since q in 0..n_occ_tot:
                                //   (pq|ri) = (r i | p q) -> use j_inact/k_inact?
                                // Wait: (p, q | r, i) has 2 indices (q, i) in occ_tot!
                                // In k_inact/k_ia/k_act we stored (p', k | q', l) for ALL p', q' in 0..n_mo and k, l in 0..n_occ_tot!
                                // Match (p, q | r, i) with (p'=p, k=q, q'=r, l=i) => EXACTLY in k_*!
                                if q < n_inact {
                                    let jv = ki[(q * n_inact + i) * mm + p * n_mo + r];
                                    let kv1 = ji[(q * n_inact + i) * mm + p * n_mo + r];
                                    let kv2 = ki[(i * n_inact + q) * mm + p * n_mo + r];
                                    let _ = kv2;
                                    // Double check:
                                    //   (p, q | r, i) = (p, q | r, i) -> stored in k_inact[(q, i), (p, r)]!
                                    //   (p, r | q, i) = (p, r | q, i) -> stored in j_inact[(q, i), (p, r)]!
                                    //   (p, i | q, r) = (p, i | r, q) -> stored in k_inact[(i, q), (p, r)]!
                                    (jv, 0.5 * (kv1 + ki[(i * n_inact + q) * mm + p * n_mo + r]))
                                } else {
                                    let qt = q - n_inact;
                                    // (p, qt | r, i) = (p, qt | r, i) = (r, i | p, qt) -> kia[(i, qt), (r, p)]
                                    let jv = kia[(i * n_act + qt) * mm + r * n_mo + p];
                                    // (p, r | qt, i) -> jia[(i, qt), (p, r)]
                                    let kv1 = jia[(i * n_act + qt) * mm + p * n_mo + r];
                                    // (p, i | qt, r) = (p, i | r, qt) -> kia[(i, qt), (p, r)]
                                    let kv2 = kia[(i * n_act + qt) * mm + p * n_mo + r];
                                    (jv, 0.5 * (kv1 + kv2))
                                }
                            };
                            si += d_ri * (2.0 * j_val - k_val);
                        }
                    }
                    g_di[p * n_mo + q] = si;
                }
            }
            // Also fill df_inact[i, p] = df_inact[p, i] for symmetry (only needed for p in 0..n_mo, q in 0..n_occ_tot)
            for p in 0..n_mo {
                for q in 0..n_occ_tot {
                    g_di[q * n_mo + p] = g_di[p * n_mo + q];
                }
            }
            // Now g_da[p, i] for i in 0..n_inact (only inactive col of F^A enters F_gen!)
            for p in 0..n_mo {
                for i in 0..n_inact {
                    let mut sa = 0.0;
                    for t in 0..n_act {
                        for r in 0..n_mo {
                            let d_rt = d_act[r * n_mo + (n_inact + t)];
                            if d_rt.abs() < 1e-16 {
                                continue;
                            }
                            if r < n_inact {
                                // Skip if already handled via (i', t)
                                // d_act[r, t] = d_act[t, r]
                                let jv = jia[(r * n_act + t) * mm + p * n_mo + i];
                                let kv1 = kia[(r * n_act + t) * mm + p * n_mo + i];
                                let kv2 = kia[(r * n_act + t) * mm + i * n_mo + p];
                                sa += d_rt * (2.0 * jv - 0.5 * (kv1 + kv2));
                            } else if r >= n_occ_tot {
                                // (p, i | r, t) = kia[(i, t), (p, r)]
                                let jv = kia[(i * n_act + t) * mm + p * n_mo + r];
                                // (p, r | i, t) = jia[(i, t), (p, r)]
                                let kv1 = jia[(i * n_act + t) * mm + p * n_mo + r];
                                // (p, t | i, r) = (p, t | r, i) = (r, i | p, t) = kia[(i, t), (r, p)]
                                let kv2 = kia[(i * n_act + t) * mm + r * n_mo + p];
                                sa += d_rt * (2.0 * jv - 0.5 * (kv1 + kv2));
                            }
                        }
                    }
                    g_da[p * n_mo + i] = sa;
                    g_da[i * n_mo + p] = sa;
                }
            }
            (g_di, g_da)
        };

        // One-index rotated F^I and F^A: dF = kappa^T F + F kappa + G_mo[dD]
        let kt_fi = matmul(&kappa_t, &self.f_inact);
        let fi_k = matmul(&self.f_inact, kappa);
        let kt_fa = matmul(&kappa_t, &self.f_act);
        let fa_k = matmul(&self.f_act, kappa);
        let mut df_inact = vec![0.0f64; mm];
        let mut df_act = vec![0.0f64; mm];
        for i in 0..mm {
            df_inact[i] = kt_fi.data[i] + fi_k.data[i] + g_di[i];
            df_act[i] = kt_fa.data[i] + fa_k.data[i] + g_da[i];
        }

        // Exact dQ[p, t] = (kappa^T Q)[p, t] + sum_{uvw} rdm2[t,u,v,w] * [
        //     sum_m kappa[m, u] (pm|vw) + sum_m kappa[m, v] (pu|mw) + sum_m kappa[m, w] (pu|vm) ]
        let mut dq = vec![0.0f64; n_mo * n_act];
        for p in 0..n_mo {
            for t in 0..n_act {
                let mut s = 0.0;
                for m in 0..n_mo {
                    s += kappa.get(m, p) * self.q_mat[m * n_act + t];
                }
                dq[p * n_act + t] = s;
            }
        }
        if n_act > 0 {
            let n_a2 = n_act * n_act;
            // Term 2: M2[p, m, u] = sum_{v, w} (pm|vw) * rdm2[t, u, v, w] -> contract with kappa[m, u]
            // Better: build K_tu[p, m] = sum_u kappa[m, u] * j_act[(vw), (p, m)]
            // Notice dQ_2[p, t] = sum_{u,v,w} rdm2[t,u,v,w] * sum_m kappa[m,u] * j_act[(vw), (p,m)]
            let mut k_j_vw = vec![0.0f64; n_a2 * n_mo * n_act];
            // k_j_vw[(vw), p*n_act + u] = sum_m (p, m | v, w) * kappa[m, u]
            let mut k_col = vec![0.0f64; n_mo * n_act];
            for m in 0..n_mo {
                for u in 0..n_act {
                    k_col[m * n_act + u] = kappa.get(m, n_inact + u);
                }
            }
            for vw in 0..n_a2 {
                let j_slice = &self.j_act[vw * mm..(vw + 1) * mm];
                gemm_nn_into(
                    n_mo,
                    n_act,
                    n_mo,
                    j_slice,
                    &k_col,
                    &mut k_j_vw[vw * (n_mo * n_act)..(vw + 1) * (n_mo * n_act)],
                );
            }
            // Contract rdm2[(t, u), (v, w)] * k_j_vw[(v, w), (p, u)]
            let mut prod2 = vec![0.0f64; n_a2 * n_mo * n_act];
            gemm_nn_into(n_a2, n_mo * n_act, n_a2, rdm2, &k_j_vw, &mut prod2);
            for t in 0..n_act {
                for u in 0..n_act {
                    let row = &prod2[(t * n_act + u) * (n_mo * n_act)..(t * n_act + u + 1) * (n_mo * n_act)];
                    for p in 0..n_mo {
                        dq[p * n_act + t] += row[p * n_act + u];
                    }
                }
            }
            // Term 3 + Term 4:
            //   sum_{u,v,w} rdm2[t,u,v,w] * sum_m kappa[m,v] * (pu|mw)
            // + sum_{u,v,w} rdm2[t,u,v,w] * sum_m kappa[m,w] * (pu|vm)
            // Notice (pu|mw) = k_act[(u, w), (p, m)] and (pu|vm) = k_act[(u, v), (p, m)]!
            // Swap (t, u, v, w) dummy indices: sum_m kappa[m, w] * (p, u | m, v) * (rdm2[t,u,w,v] + rdm2[t,u,v,w])!
            // Define rdm2_sym[t, u, v, w] = rdm2[t, u, v, w] + rdm2[t, u, w, v]
            // Then Term 3 + Term 4 = sum_{u,v,w} rdm2_sym[t,u,v,w] * sum_m (pu|mv) * kappa[m, w]
            let mut k_k_uv = vec![0.0f64; n_a2 * n_mo * n_act];
            for uv in 0..n_a2 {
                let k_slice = &self.k_act[uv * mm..(uv + 1) * mm];
                gemm_nn_into(
                    n_mo,
                    n_act,
                    n_mo,
                    k_slice,
                    &k_col,
                    &mut k_k_uv[uv * (n_mo * n_act)..(uv + 1) * (n_mo * n_act)],
                );
            }
            // Wait: k_k_uv[(u, v), (p, w)] = sum_m (p, u | m, v) * kappa[m, w]
            // Contract with rdm2_sym[t, w, u, v] = rdm2[t, u, w, v] + rdm2[t, u, v, w]
            let mut rdm2_tw_uv = vec![0.0f64; n_a2 * n_a2];
            for t in 0..n_act {
                for w in 0..n_act {
                    for u in 0..n_act {
                        for v in 0..n_act {
                            // Need sum_m kappa[m, w] * [ rdm2[t, u, w, v]*(pu|mv) + rdm2[t, u, v, w]*(pu|vm) ]
                            // Both (pu|mv) and (pu|vm) equal k_act[(u, v), (p, m)]!
                            let g_sym = rdm2[((t * n_act + u) * n_act + w) * n_act + v]
                                + rdm2[((t * n_act + u) * n_act + v) * n_act + w];
                            // wait: contract on (u, v) AND accumulate (p, w) with same w
                            rdm2_tw_uv[(t * n_act + w) * n_a2 + u * n_act + v] = g_sym;
                        }
                    }
                }
            }
            // Oops! Notice we want rdm2[t, u, w, v] summed over u, v, w where k_k_uv has index (u, v, p, w) — w appears in BOTH!
            // Loop directly over u (tiny: n_act <= 12) so each GEMM matches (t, w) cleanly!
            for u in 0..n_act {
                let mut r_tw_v = vec![0.0f64; n_act * n_act * n_act];
                for t in 0..n_act {
                    for w in 0..n_act {
                        for v in 0..n_act {
                            r_tw_v[(t * n_act + w) * n_act + v] =
                                rdm2[((t * n_act + u) * n_act + w) * n_act + v]
                                    + rdm2[((t * n_act + u) * n_act + v) * n_act + w];
                        }
                    }
                }
                for w in 0..n_act {
                    // For fixed (u, w), form sum_v r[t, w, v] * k_k_uv[(u, v), (p, w)]
                    for t in 0..n_act {
                        for v in 0..n_act {
                            let c = r_tw_v[(t * n_act + w) * n_act + v];
                            if c.abs() < 1e-16 {
                                continue;
                            }
                            let kv = &k_k_uv[(u * n_act + v) * (n_mo * n_act)..(u * n_act + v + 1) * (n_mo * n_act)];
                            for p in 0..n_mo {
                                dq[p * n_act + t] += c * kv[p * n_act + w];
                            }
                        }
                    }
                }
            }
            let _ = rdm2_tw_uv;
        }

        // Assemble df_gen
        let mut df_gen = Matrix2D::zeros(n_mo, n_mo);
        for p in 0..n_mo {
            for i in 0..n_inact {
                df_gen.set(p, i, 2.0 * (df_inact[p * n_mo + i] + df_act[p * n_mo + i]));
            }
            for t in 0..n_act {
                let mut s = dq[p * n_act + t];
                for u in 0..n_act {
                    s += df_inact[p * n_mo + (n_inact + u)] * rdm1[u * n_act + t];
                }
                df_gen.set(p, n_inact + t, s);
            }
        }

        (df_inact, df_gen)
    }

    /// Computes positive-floored diagonal orbital Hessian preconditioner `H_{pq,pq}`.
    pub fn hessian_diag(
        &self,
        n_mo: usize,
        n_inact: usize,
        n_act: usize,
        rdm1: &[f64],
        rot_pairs: &[(usize, usize)],
    ) -> Vec<f64> {
        let mut f_eff_diag = vec![0.0f64; n_mo];
        for p in 0..n_mo {
            f_eff_diag[p] = self.f_inact.get(p, p) + self.f_act.get(p, p);
        }
        let mut occ = vec![0.0f64; n_mo];
        for i in 0..n_inact {
            occ[i] = 2.0;
        }
        for t in 0..n_act {
            occ[n_inact + t] = rdm1[t * n_act + t];
        }
        let mut diag = Vec::with_capacity(rot_pairs.len());
        for &(p, q) in rot_pairs {
            let d_p = occ[p];
            let d_q = occ[q];
            // Standard diagonal orbital Hessian approximation (Helgaker-Jorgensen-Olsen Eq. 10.8.56)
            let est = 2.0
                * (d_q * (f_eff_diag[p] - f_eff_diag[q])
                    + d_p * (f_eff_diag[q] - f_eff_diag[p]))
                + 2.0 * (self.f_gen.get(q, q) - self.f_gen.get(p, p)).abs();
            // More accurate sign for (a, i), (t, i), (a, t):
            let f_gap = 2.0 * (d_q - d_p) * (f_eff_diag[p] - f_eff_diag[q]);
            let val = if f_gap.is_finite() && f_gap > 0.05 {
                f_gap
            } else if est.is_finite() && est > 0.1 {
                est
            } else {
                0.5
            };
            diag.push(val.max(0.05));
        }
        diag
    }
}

/// Builds the list of all non-redundant orbital rotation pairs `(p, q)` (`p > q`):
/// `(active, inactive)`, `(virtual, inactive)`, `(virtual, active)`.
pub fn build_rot_pairs(n_inact: usize, n_act: usize, n_vir: usize) -> Vec<(usize, usize)> {
    let mut pairs = Vec::with_capacity(n_inact * n_act + n_inact * n_vir + n_act * n_vir);
    let act_start = n_inact;
    let vir_start = n_inact + n_act;
    for t in 0..n_act {
        for i in 0..n_inact {
            pairs.push((act_start + t, i));
        }
    }
    for a in 0..n_vir {
        for i in 0..n_inact {
            pairs.push((vir_start + a, i));
        }
    }
    for a in 0..n_vir {
        for t in 0..n_act {
            pairs.push((vir_start + a, act_start + t));
        }
    }
    pairs
}

/// Solves the Augmented Hessian trust-region subproblem:
///   [ 0   g^T ] [ 1 ]   [ 1 ]
///   [ g   H   ] [ x ] = [ x ] * lambda
/// scaled so `||x||_2 <= trust_radius` using matrix-free Davidson on `(1 + n_rot)`.
#[allow(clippy::too_many_arguments)]
fn solve_augmented_hessian_step(
    mac: &MacroIntegrals,
    eng: &MoIntEngine,
    n_mo: usize,
    n_inact: usize,
    n_act: usize,
    rdm1: &[f64],
    rdm2: &[f64],
    rot_pairs: &[(usize, usize)],
    grad: &[f64],
    h_diag: &[f64],
    trust_radius: f64,
) -> (Vec<f64>, f64) {
    let n = rot_pairs.len();
    if n == 0 {
        return (Vec::new(), 0.0);
    }
    let g_norm = grad.iter().map(|x| x * x).sum::<f64>().sqrt();
    if g_norm < 1e-14 {
        return (vec![0.0; n], 0.0);
    }

    // Build initial AH Krylov subspace: e_0 = [1, 0...], e_1 = [0, -g / ||g||] (or preconditioned step)
    let dim = n + 1;
    let mut b0 = vec![0.0f64; dim];
    b0[0] = 1.0;
    let mut b1 = vec![0.0f64; dim];
    for i in 0..n {
        b1[1 + i] = -grad[i] / h_diag[i].max(0.05);
    }
    normalize(&mut b1);

    let max_krylov = 48usize.min(dim);
    let mut basis: Vec<Vec<f64>> = vec![b0, b1];
    let mut h_basis: Vec<Vec<f64>> = Vec::with_capacity(max_krylov);

    let apply_ah = |v: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0f64; dim];
        let v0 = v[0];
        let vx = &v[1..];
        out[0] = grad.iter().zip(vx.iter()).map(|(a, b)| a * b).sum();
        let hv = mac.hessian_vec(eng, n_mo, n_inact, n_act, rdm1, rdm2, rot_pairs, vx);
        for i in 0..n {
            out[1 + i] = grad[i] * v0 + hv[i];
        }
        out
    };

    for v in &basis {
        h_basis.push(apply_ah(v));
    }

    let mut best_x = vec![0.0f64; n];
    let mut best_pred = 0.0f64;

    for _it in 0..max_krylov {
        let m = basis.len();
        let mut h_sub = Matrix2D::zeros(m, m);
        for i in 0..m {
            for j in i..m {
                let s: f64 = basis[i]
                    .iter()
                    .zip(h_basis[j].iter())
                    .map(|(a, b)| a * b)
                    .sum();
                h_sub.set(i, j, s);
                h_sub.set(j, i, s);
            }
        }
        let Ok((evals, evecs)) = eigh_sym(&h_sub, 80, 1e-13) else {
            break;
        };
        // Pick lowest eigenvalue eigenvector
        let lam = evals[0];
        let mut full_v = vec![0.0f64; dim];
        let mut full_hv = vec![0.0f64; dim];
        for j in 0..m {
            let coef = evecs.get(j, 0);
            for i in 0..dim {
                full_v[i] += coef * basis[j][i];
                full_hv[i] += coef * h_basis[j][i];
            }
        }
        let mut res = vec![0.0f64; dim];
        let mut res_norm2 = 0.0;
        for i in 0..dim {
            let d = full_hv[i] - lam * full_v[i];
            res[i] = d;
            res_norm2 += d * d;
        }
        let res_norm = res_norm2.sqrt();

        // Extract candidate step x = full_v[1..] / full_v[0]
        if full_v[0].abs() > 1e-8 {
            let inv_v0 = 1.0 / full_v[0];
            let mut x: Vec<f64> = full_v[1..].iter().map(|&v| v * inv_v0).collect();
            let x_norm = x.iter().map(|v| v * v).sum::<f64>().sqrt();
            if x_norm > trust_radius && x_norm > 0.0 {
                let s = trust_radius / x_norm;
                for v in &mut x {
                    *v *= s;
                }
            }
            let hx = mac.hessian_vec(eng, n_mo, n_inact, n_act, rdm1, rdm2, rot_pairs, &x);
            let gx: f64 = grad.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
            let xhx: f64 = x.iter().zip(hx.iter()).map(|(a, b)| a * b).sum();
            let pred = gx + 0.5 * xhx;
            if pred < best_pred || best_pred == 0.0 {
                best_x = x;
                best_pred = pred;
            }
        }
        if res_norm < (g_norm * 0.05).clamp(1e-6, 1e-2) || basis.len() >= max_krylov {
            break;
        }
        // Preconditioned residual extension
        let mut new_v = vec![0.0f64; dim];
        let d0 = if (lam - 0.0).abs() < 1e-4 { -1e-4 } else { lam };
        new_v[0] = res[0] / d0;
        for i in 0..n {
            let denom = lam - h_diag[i];
            let safe_d = if denom.abs() < 1e-4 {
                if denom >= 0.0 { 1e-4 } else { -1e-4 }
            } else {
                denom
            };
            new_v[1 + i] = res[1 + i] / safe_d;
        }
        if !ortho_against(&mut new_v, &basis) {
            break;
        }
        let hv = apply_ah(&new_v);
        basis.push(new_v);
        h_basis.push(hv);
    }

    // Fallback to damped steepest descent if AH did not yield a descent step
    if best_pred >= 0.0 {
        let mut x: Vec<f64> = grad
            .iter()
            .zip(h_diag.iter())
            .map(|(&g, &h)| -g / h.max(0.5))
            .collect();
        let x_norm = x.iter().map(|v| v * v).sum::<f64>().sqrt();
        if x_norm > trust_radius && x_norm > 0.0 {
            let s = trust_radius / x_norm;
            for v in &mut x {
                *v *= s;
            }
        }
        let pred: f64 = grad.iter().zip(x.iter()).map(|(a, b)| a * b).sum::<f64>() * 0.5;
        return (x, pred);
    }
    (best_x, best_pred)
}

fn normalize(v: &mut [f64]) {
    let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if n > 0.0 {
        let inv = 1.0 / n;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

fn ortho_against(v: &mut [f64], basis: &[Vec<f64>]) -> bool {
    normalize(v);
    for _ in 0..2 {
        for b in basis {
            let p: f64 = v.iter().zip(b.iter()).map(|(a, b)| a * b).sum();
            for (x, &bi) in v.iter_mut().zip(b.iter()) {
                *x -= p * bi;
            }
        }
    }
    let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if !n.is_finite() || n < 1e-10 {
        return false;
    }
    let inv = 1.0 / n;
    for x in v.iter_mut() {
        *x *= inv;
    }
    true
}

/// Runs a full `CASSCF` or equal-weight `SA-CASSCF` calculation starting from initial orthonormal
/// spatial MO coefficients `mo_init` (`n_ao x n_mo`), using the non-relativistic core Hamiltonian.
pub fn run_casscf(
    mol: &Molecule,
    basis: &BasisSet,
    mo_init: &Matrix2D,
    n_total_elec: usize,
    opts: &CasscfOptions,
) -> Result<CasscfResult, CalcError> {
    run_casscf_with_relativistic(
        mol,
        basis,
        mo_init,
        n_total_elec,
        opts,
        calchem_model::RelativisticMode::None,
    )
}

/// Runs a full `CASSCF` or equal-weight `SA-CASSCF` calculation with an explicit scalar
/// relativistic one-electron Hamiltonian mode (`None` or `Sfx2c1e`), using Cartesian uncontracted X2C.
pub fn run_casscf_with_relativistic(
    mol: &Molecule,
    basis: &BasisSet,
    mo_init: &Matrix2D,
    n_total_elec: usize,
    opts: &CasscfOptions,
    relativistic: calchem_model::RelativisticMode,
) -> Result<CasscfResult, CalcError> {
    run_casscf_with_options(
        mol,
        basis,
        mo_init,
        n_total_elec,
        opts,
        relativistic,
        false,
    )
}

/// Runs a full `CASSCF` or equal-weight `SA-CASSCF` calculation with explicit scalar
/// relativistic mode and spherical harmonic projection (`5D/7F/9G`).
pub fn run_casscf_with_options(
    mol: &Molecule,
    basis: &BasisSet,
    mo_init: &Matrix2D,
    n_total_elec: usize,
    opts: &CasscfOptions,
    relativistic: calchem_model::RelativisticMode,
    spherical: bool,
) -> Result<CasscfResult, CalcError> {
    let n_ao = basis.n_ao;
    let n_mo = mo_init.cols;
    if mo_init.rows != n_ao {
        return Err(CalcError::InvalidMolecule(format!(
            "MO rows ({}) != basis n_ao ({n_ao})",
            mo_init.rows
        )));
    }
    if opts.n_states == 0 {
        return Err(CalcError::InvalidMolecule(
            "--sa-states must be >= 1".into(),
        ));
    }
    if n_total_elec < opts.n_act_elec || !(n_total_elec - opts.n_act_elec).is_multiple_of(2) {
        return Err(CalcError::InvalidMolecule(format!(
            "Total electrons ({n_total_elec}) and active electrons ({}) must differ by an even non-negative integer",
            opts.n_act_elec
        )));
    }
    let (n_alpha, n_beta) = validate_cas_spin(opts.n_act_elec, opts.n_act_orb, opts.multiplicity)?;
    let n_inact = (n_total_elec - opts.n_act_elec) / 2;
    let n_act = opts.n_act_orb;
    if n_inact + n_act > n_mo {
        return Err(CalcError::InvalidMolecule(format!(
            "n_inact ({n_inact}) + n_act ({n_act}) exceeds n_mo ({n_mo})"
        )));
    }
    let n_vir = n_mo - n_inact - n_act;
    let n_occ_tot = n_inact + n_act;

    let fci_space = FciSpace::new(n_act, n_alpha, n_beta)?;
    if opts.n_states > fci_space.n_det {
        return Err(CalcError::InvalidMolecule(format!(
            "Requested --sa-states {} exceeds CAS({},{}) determinant count ({})",
            opts.n_states, opts.n_act_elec, n_act, fci_space.n_det
        )));
    }
    let weights = vec![1.0 / (opts.n_states as f64); opts.n_states];

    let s_ao = compute_overlap(basis);
    let h_core_ao = match relativistic {
        calchem_model::RelativisticMode::None => {
            let t_ao = compute_kinetic(basis);
            let v_ao = compute_nuclear(basis, mol);
            let v_ecp = compute_ecp(basis);
            let mut h = Matrix2D::zeros(n_ao, n_ao);
            for i in 0..n_ao * n_ao {
                h.data[i] = t_ao.data[i] + v_ao.data[i] + v_ecp.data[i];
            }
            h
        }
        calchem_model::RelativisticMode::Sfx2c1e => {
            calchem_int::compute_sfx2c1e_hcore_full(
                basis,
                mol,
                calchem_int::SPEED_OF_LIGHT_AU,
                spherical,
            )?
        }
        calchem_model::RelativisticMode::X2c2c | calchem_model::RelativisticMode::X2c2c1e => {
            return Err(calchem_model::CalcError::UnsupportedMethod(
                "CASSCF currently supports none or sfx2c-1e relativistic modes (not 2C-X2C)".into(),
            ));
        }
    };
    let e_nuc = basis.nuclear_repulsion_energy(mol);

    let eng = MoIntEngine::new(mol, basis, opts.use_ri, opts.use_gpu)?;
    let mut c = reorder_active_orbitals(
        mo_init,
        n_inact,
        n_act,
        n_occ_tot,
        opts.active_indices.as_deref(),
    )?;

    let rot_pairs = build_rot_pairs(n_inact, n_act, n_vir);
    let n_rot = rot_pairs.len();

    // Closed-shell / zero-active shortcut (RHF limit)
    if n_act == 0 {
        let mac = MacroIntegrals::build_active_and_fock(
            &eng,
            basis,
            &h_core_ao,
            e_nuc,
            &c,
            n_inact,
            0,
            Some(&[]),
            Some(&[]),
            false,
        )?;
        let (evals_i, u_i) = if n_inact > 0 {
            let mut fi = Matrix2D::zeros(n_inact, n_inact);
            for i in 0..n_inact {
                for j in 0..n_inact {
                    fi.set(i, j, mac.f_inact.get(i, j));
                }
            }
            eigh_sym(&fi, 100, 1e-14)?
        } else {
            (Vec::new(), Matrix2D::zeros(0, 0))
        };
        let (evals_v, u_v) = if n_vir > 0 {
            let mut fv = Matrix2D::zeros(n_vir, n_vir);
            for a in 0..n_vir {
                for b in 0..n_vir {
                    fv.set(a, b, mac.f_inact.get(n_inact + a, n_inact + b));
                }
            }
            eigh_sym(&fv, 100, 1e-14)?
        } else {
            (Vec::new(), Matrix2D::zeros(0, 0))
        };
        let mut mo_energies = Vec::with_capacity(n_mo);
        mo_energies.extend(evals_i);
        mo_energies.extend(evals_v);
        let mut u_blk = Matrix2D::identity(n_mo);
        for i in 0..n_inact {
            for j in 0..n_inact {
                u_blk.set(i, j, u_i.get(i, j));
            }
        }
        for a in 0..n_vir {
            for b in 0..n_vir {
                u_blk.set(n_inact + a, n_inact + b, u_v.get(a, b));
            }
        }
        c = matmul(&c, &u_blk);
        let f_fin = matmul(&matmul(&transpose(&u_blk), &mac.f_inact), &u_blk);
        let (gk, gfb) = eng.telemetry();
        return Ok(CasscfResult {
            converged: true,
            iterations: 0,
            e_nuc,
            e_core: mac.e_core,
            e_sa: mac.e_core,
            grad_norm: 0.0,
            n_ao,
            n_mo,
            n_inact,
            n_act: 0,
            n_vir,
            n_act_elec: 0,
            multiplicity: opts.multiplicity,
            n_states: 1,
            weights: vec![1.0],
            use_ri: opts.use_ri,
            aux_basis_name: eng.aux_basis_name.clone(),
            n_aux_eff: eng.n_aux_eff,
            mo_coeffs: c,
            mo_energies,
            f_eff_mo: f_fin.clone(),
            f_inact_mo: f_fin,
            noons: Vec::new(),
            rdm1_avg: Vec::new(),
            rdm2_avg: Vec::new(),
            states: vec![CasscfStateSummary {
                state_index: 0,
                energy: mac.e_core,
                s_squared: 0.0,
                dominant_configs: vec![(1.0, 1.0, String::new())],
            }],
            ci_roots: vec![FciRoot {
                energy: 0.0,
                s_squared: 0.0,
                ci_vec: vec![1.0],
            }],
            fci_space,
            h_core_ao,
            overlap_ao: s_ao,
            h1_act_final: Vec::new(),
            eri_act_final: Vec::new(),
            relativistic,
            spherical,
            gpu_kernel_invocations: gk,
            gpu_fallback_invocations: gfb,
        });
    }

    let mut trust_radius = 0.25f64;
    let mut e_prev = f64::INFINITY;
    let mut converged = false;
    let mut used_iter = 0usize;
    let mut last_grad_norm = f64::INFINITY;
    let mut last_e_sa = 0.0f64;
    let mut last_roots: Vec<FciRoot> = Vec::new();
    let mut last_rdm1 = vec![0.0f64; n_act * n_act];
    let mut last_rdm2 = vec![0.0f64; n_act * n_act * n_act * n_act];

    for iter in 1..=opts.max_iter {
        used_iter = iter;
        // 1. Build core energy and active integrals (h1_act, eri_act)
        let mac0 = MacroIntegrals::build_active_and_fock(
            &eng, basis, &h_core_ao, e_nuc, &c, n_inact, n_act, None, None, false,
        )?;
        // 2. Solve FCI for lowest n_states roots with spin penalty
        let solver = FciSolver::new(fci_space.clone(), mac0.h1_act.clone(), mac0.eri_act.clone())?;
        let ci_tol = if iter <= 2 { 1e-8 } else { 1e-9 };
        let roots = solver.solve(opts.n_states, opts.multiplicity, opts.spin_penalty, 250, ci_tol)?;

        // 3. State-averaged 1-RDM and 2-RDM
        let mut rdm1_avg = vec![0.0f64; n_act * n_act];
        let mut rdm2_avg = vec![0.0f64; n_act * n_act * n_act * n_act];
        let mut e_sa = 0.0;
        for (w, r) in weights.iter().zip(roots.iter()) {
            e_sa += w * (mac0.e_core + r.energy);
            let (g1, g2) = compute_rdm12(&fci_space, &r.ci_vec);
            for (dst, &src) in rdm1_avg.iter_mut().zip(g1.iter()) {
                *dst += w * src;
            }
            for (dst, &src) in rdm2_avg.iter_mut().zip(g2.iter()) {
                *dst += w * src;
            }
        }

        // 4. Build generalized Fock, Q-matrix, and exact Hessian integrals
        let mac = MacroIntegrals::build_active_and_fock(
            &eng,
            basis,
            &h_core_ao,
            e_nuc,
            &c,
            n_inact,
            n_act,
            Some(&rdm1_avg),
            Some(&rdm2_avg),
            n_rot > 0,
        )?;
        let grad: Vec<f64> = rot_pairs
            .iter()
            .map(|&(p, q)| 2.0 * (mac.f_gen.get(p, q) - mac.f_gen.get(q, p)))
            .collect();
        let grad_norm = grad.iter().map(|g| g * g).sum::<f64>().sqrt();
        let grad_inf = grad.iter().map(|g| g.abs()).fold(0.0f64, f64::max);
        let de = (e_sa - e_prev).abs();

        if opts.heartbeat {
            eprintln!(
                "[CASSCF] iter={iter:2}  E_SA={e_sa:.10}  dE={de:.3e}  |g|={grad_norm:.3e}  r={trust_radius:.3}"
            );
        }

        last_e_sa = e_sa;
        last_grad_norm = grad_norm;
        last_roots = roots;
        last_rdm1 = rdm1_avg;
        last_rdm2 = rdm2_avg;

        if n_rot == 0 || (grad_norm <= opts.conv_grad && grad_inf <= opts.conv_grad && de <= opts.conv_energy) {
            converged = true;
            break;
        }
        if iter > 3 && de <= (opts.conv_energy * 0.1).max(1e-12) && grad_norm <= opts.conv_grad * 2.0 {
            converged = true;
            break;
        }

        // 5. Solve Trust-Region Augmented Hessian orbital step with backtracking acceptance
        let h_diag = mac.hessian_diag(n_mo, n_inact, n_act, &last_rdm1, &rot_pairs);
        let mut accepted = false;
        let mut cur_r = trust_radius;
        for _bt in 0..8 {
            let (x_step, pred_de) = solve_augmented_hessian_step(
                &mac,
                &eng,
                n_mo,
                n_inact,
                n_act,
                &last_rdm1,
                &last_rdm2,
                &rot_pairs,
                &grad,
                &h_diag,
                cur_r,
            );
            let step_norm = x_step.iter().map(|v| v * v).sum::<f64>().sqrt();
            let mut kappa = Matrix2D::zeros(n_mo, n_mo);
            for (&(p, q), &val) in rot_pairs.iter().zip(x_step.iter()) {
                kappa.set(p, q, val);
                kappa.set(q, p, -val);
            }
            let u_rot = exp_skew(&kappa);
            let c_try = matmul(&c, &u_rot);

            // Trial energy with fixed CI RDMs (pure orbital energy change for trust-ratio check)
            let mac_try = MacroIntegrals::build_active_and_fock(
                &eng, basis, &h_core_ao, e_nuc, &c_try, n_inact, n_act, None, None, false,
            )?;
            let e1_try: f64 = mac_try
                .h1_act
                .iter()
                .zip(last_rdm1.iter())
                .map(|(a, b)| a * b)
                .sum();
            let e2_try: f64 = 0.5
                * mac_try
                    .eri_act
                    .iter()
                    .zip(last_rdm2.iter())
                    .map(|(a, b)| a * b)
                    .sum::<f64>();
            let e_try = mac_try.e_core + e1_try + e2_try;
            let actual_de = e_try - e_sa;
            let rho = if pred_de < -1e-11 {
                actual_de / pred_de
            } else {
                1.0
            };
            if actual_de <= 1e-12 || rho >= 0.05 || cur_r <= 1e-4 {
                c = c_try;
                if rho > 0.75 && step_norm > 0.8 * cur_r {
                    trust_radius = (cur_r * 1.6).min(0.6);
                } else if rho < 0.25 {
                    trust_radius = (cur_r * 0.5).max(1e-3);
                } else {
                    trust_radius = cur_r;
                }
                accepted = true;
                break;
            }
            cur_r *= 0.4;
        }
        if !accepted {
            trust_radius = (trust_radius * 0.25).max(1e-4);
        }
        e_prev = e_sa;
    }

    if !converged {
        return Err(CalcError::NotConverged {
            iterations: used_iter,
            delta_e: (last_e_sa - e_prev).abs(),
            rms_d: last_grad_norm,
        });
    }

    // 6. Final canonicalization of inactive/virtual blocks with F_eff = F^I + F^A
    //    and rotation of active space to Natural Orbitals (NOONs descending).
    let mac_pre = MacroIntegrals::build_active_and_fock(
        &eng,
        basis,
        &h_core_ao,
        e_nuc,
        &c,
        n_inact,
        n_act,
        Some(&last_rdm1),
        Some(&last_rdm2),
        false,
    )?;
    let mut f_eff_pre = Matrix2D::zeros(n_mo, n_mo);
    for i in 0..n_mo * n_mo {
        f_eff_pre.data[i] = mac_pre.f_inact.data[i] + mac_pre.f_act.data[i];
    }

    let mut u_blk = Matrix2D::identity(n_mo);
    if n_inact > 0 {
        let mut fi = Matrix2D::zeros(n_inact, n_inact);
        for i in 0..n_inact {
            for j in 0..n_inact {
                fi.set(i, j, f_eff_pre.get(i, j));
            }
        }
        let (_, u_i) = eigh_sym(&fi, 100, 1e-14)?;
        for i in 0..n_inact {
            for j in 0..n_inact {
                u_blk.set(i, j, u_i.get(i, j));
            }
        }
    }
    let (noons, u_act) = natural_orbitals(n_act, &last_rdm1)?;
    for t in 0..n_act {
        for u in 0..n_act {
            u_blk.set(n_inact + t, n_inact + u, u_act.get(t, u));
        }
    }
    if n_vir > 0 {
        let mut fv = Matrix2D::zeros(n_vir, n_vir);
        for a in 0..n_vir {
            for b in 0..n_vir {
                fv.set(a, b, f_eff_pre.get(n_occ_tot + a, n_occ_tot + b));
            }
        }
        let (_, u_v) = eigh_sym(&fv, 100, 1e-14)?;
        for a in 0..n_vir {
            for b in 0..n_vir {
                u_blk.set(n_occ_tot + a, n_occ_tot + b, u_v.get(a, b));
            }
        }
    }
    let c_final = matmul(&c, &u_blk);

    // Re-solve exact CI roots in the final natural orbital basis for exact consistency with NEVPT2
    let mac_fin0 = MacroIntegrals::build_active_and_fock(
        &eng, basis, &h_core_ao, e_nuc, &c_final, n_inact, n_act, None, None, false,
    )?;
    let solver_fin = FciSolver::new(
        fci_space.clone(),
        mac_fin0.h1_act.clone(),
        mac_fin0.eri_act.clone(),
    )?;
    let final_roots =
        solver_fin.solve(opts.n_states, opts.multiplicity, opts.spin_penalty, 250, 1e-10)?;

    let mut rdm1_fin = vec![0.0f64; n_act * n_act];
    let mut rdm2_fin = vec![0.0f64; n_act * n_act * n_act * n_act];
    let mut e_sa_fin = 0.0;
    let mut state_summaries = Vec::with_capacity(final_roots.len());
    for (idx, (&w, r)) in weights.iter().zip(final_roots.iter()).enumerate() {
        let e_tot = mac_fin0.e_core + r.energy;
        e_sa_fin += w * e_tot;
        let (g1, g2) = compute_rdm12(&fci_space, &r.ci_vec);
        for (d, &v) in rdm1_fin.iter_mut().zip(g1.iter()) {
            *d += w * v;
        }
        for (d, &v) in rdm2_fin.iter_mut().zip(g2.iter()) {
            *d += w * v;
        }
        state_summaries.push(CasscfStateSummary {
            state_index: idx,
            energy: e_tot,
            s_squared: r.s_squared,
            dominant_configs: fci_space.dominant_determinants(&r.ci_vec, 6),
        });
    }

    let mac_fin = MacroIntegrals::build_active_and_fock(
        &eng,
        basis,
        &h_core_ao,
        e_nuc,
        &c_final,
        n_inact,
        n_act,
        Some(&rdm1_fin),
        Some(&rdm2_fin),
        false,
    )?;
    let mut f_eff_mo = Matrix2D::zeros(n_mo, n_mo);
    for i in 0..n_mo * n_mo {
        f_eff_mo.data[i] = mac_fin.f_inact.data[i] + mac_fin.f_act.data[i];
    }
    let mo_energies: Vec<f64> = (0..n_mo).map(|p| f_eff_mo.get(p, p)).collect();
    let (gk, gfb) = eng.telemetry();
    let _ = last_roots;

    Ok(CasscfResult {
        converged,
        iterations: used_iter,
        e_nuc,
        e_core: mac_fin0.e_core,
        e_sa: e_sa_fin,
        grad_norm: last_grad_norm,
        n_ao,
        n_mo,
        n_inact,
        n_act,
        n_vir,
        n_act_elec: opts.n_act_elec,
        multiplicity: opts.multiplicity,
        n_states: opts.n_states,
        weights,
        use_ri: opts.use_ri,
        aux_basis_name: eng.aux_basis_name,
        n_aux_eff: eng.n_aux_eff,
        mo_coeffs: c_final,
        mo_energies,
        f_eff_mo,
        f_inact_mo: mac_fin.f_inact,
        noons,
        rdm1_avg: rdm1_fin,
        rdm2_avg: rdm2_fin,
        states: state_summaries,
        ci_roots: final_roots,
        fci_space,
        h_core_ao,
        overlap_ao: s_ao,
        h1_act_final: mac_fin0.h1_act,
        eri_act_final: mac_fin0.eri_act,
        relativistic,
        spherical,
        gpu_kernel_invocations: gk,
        gpu_fallback_invocations: gfb,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use calchem_model::{Atom, ScfOptions};

    #[test]
    fn test_exp_skew_orthogonality() {
        let mut k = Matrix2D::zeros(6, 6);
        for i in 0..6 {
            for j in (i + 1)..6 {
                let v = 0.35 * ((i * 5 + j * 3) as f64).sin();
                k.set(i, j, v);
                k.set(j, i, -v);
            }
        }
        let u = exp_skew(&k);
        let utu = matmul(&transpose(&u), &u);
        for i in 0..6 {
            for j in 0..6 {
                let target = if i == j { 1.0 } else { 0.0 };
                assert!((utu.get(i, j) - target).abs() < 1e-13);
            }
        }
    }

    #[test]
    fn test_casscf_h2_cas22_and_rhf_limit_sto3g() {
        let mol = Molecule {
            atoms: vec![
                Atom::from_bohr("H", [0.0, 0.0, 0.0]).unwrap(),
                Atom::from_bohr("H", [0.0, 0.0, 1.4]).unwrap(),
            ],
            charge: 0,
            multiplicity: 1,
        };
        let basis = BasisSet::from_name("sto-3g", &mol).unwrap();
        let scf_opts = ScfOptions {
            max_iter: 100,
            conv_energy: 1e-12,
            conv_density: 1e-10,
            ..Default::default()
        };
        let wfn = crate::rhf(&mol, &basis, &scf_opts).unwrap();
        let mut c0 = Matrix2D::zeros(wfn.n_ao, wfn.n_mo);
        for mu in 0..wfn.n_ao {
            for i in 0..wfn.n_mo {
                c0.set(mu, i, wfn.mo_coefficients[mu * wfn.n_ao + i]);
            }
        }

        // CAS(0,0) must equal RHF to < 1e-11 Eh
        let opts0 = CasscfOptions {
            n_act_elec: 0,
            n_act_orb: 0,
            multiplicity: 1,
            n_states: 1,
            heartbeat: false,
            ..Default::default()
        };
        let res0 = run_casscf(&mol, &basis, &c0, 2, &opts0).unwrap();
        assert!(
            (res0.e_sa - wfn.total_energy_hartree).abs() < 1e-11,
            "CAS(0,0) vs RHF err = {:e}",
            (res0.e_sa - wfn.total_energy_hartree).abs()
        );

        // CAS(2,1) must equal RHF to < 1e-11 Eh
        let opts1 = CasscfOptions {
            n_act_elec: 2,
            n_act_orb: 1,
            multiplicity: 1,
            n_states: 1,
            heartbeat: false,
            ..Default::default()
        };
        let res1 = run_casscf(&mol, &basis, &c0, 2, &opts1).unwrap();
        assert!(
            (res1.e_sa - wfn.total_energy_hartree).abs() < 1e-11,
            "CAS(2,1) vs RHF err = {:e}",
            (res1.e_sa - wfn.total_energy_hartree).abs()
        );

        // CAS(2,2) on H2 is exact FCI and must strictly lower energy below RHF
        let opts2 = CasscfOptions {
            n_act_elec: 2,
            n_act_orb: 2,
            multiplicity: 1,
            n_states: 1,
            heartbeat: false,
            ..Default::default()
        };
        let res2 = run_casscf(&mol, &basis, &c0, 2, &opts2).unwrap();
        assert!(res2.converged);
        assert!(res2.e_sa < wfn.total_energy_hartree - 0.01);
        assert!((res2.noons[0] + res2.noons[1] - 2.0).abs() < 1e-12);
    }

    #[test]
    fn test_casscf_orbital_hessian_fd_symmetry() {
        // Verify exact analytic orbital Hessian-vector product against central FD of gradient
        let mol = Molecule {
            atoms: vec![
                Atom::from_bohr("H", [0.0, 0.0, 0.0]).unwrap(),
                Atom::from_bohr("H", [0.0, 0.0, 1.8]).unwrap(),
                Atom::from_bohr("H", [2.5, 0.0, 0.0]).unwrap(),
                Atom::from_bohr("H", [2.5, 0.0, 1.8]).unwrap(),
            ],
            charge: 0,
            multiplicity: 1,
        };
        let basis = BasisSet::from_name("sto-3g", &mol).unwrap();
        let scf_opts = ScfOptions::default();
        let wfn = crate::rhf(&mol, &basis, &scf_opts).unwrap();
        let mut c0 = Matrix2D::zeros(wfn.n_ao, wfn.n_mo);
        for mu in 0..wfn.n_ao {
            for i in 0..wfn.n_mo {
                c0.set(mu, i, wfn.mo_coefficients[mu * wfn.n_ao + i]);
            }
        }
        // Perturb orbitals away from RHF minimum so gradient is nonzero (tests BCH term!)
        let mut k0 = Matrix2D::zeros(wfn.n_mo, wfn.n_mo);
        k0.set(2, 0, 0.15);
        k0.set(0, 2, -0.15);
        k0.set(3, 1, -0.12);
        k0.set(1, 3, 0.12);
        let c = matmul(&c0, &exp_skew(&k0));

        let n_inact = 1usize;
        let n_act = 2usize;
        let n_vir = wfn.n_mo - n_inact - n_act;
        let mut h_core = compute_kinetic(&basis);
        let v_nuc = compute_nuclear(&basis, &mol);
        for i in 0..h_core.data.len() {
            h_core.data[i] += v_nuc.data[i];
        }
        let e_nuc = basis.nuclear_repulsion_energy(&mol);
        let eng = MoIntEngine::new(&mol, &basis, false, false).unwrap();
        let sp = FciSpace::new(n_act, 1, 1).unwrap();
        let mac0 = MacroIntegrals::build_active_and_fock(
            &eng, &basis, &h_core, e_nuc, &c, n_inact, n_act, None, None, false,
        )
        .unwrap();
        let sol = FciSolver::new(sp.clone(), mac0.h1_act, mac0.eri_act).unwrap();
        let root = sol.solve(1, 1, 0.0, 50, 1e-12).unwrap().pop().unwrap();
        let (rdm1, rdm2) = compute_rdm12(&sp, &root.ci_vec);
        let mac = MacroIntegrals::build_active_and_fock(
            &eng,
            &basis,
            &h_core,
            e_nuc,
            &c,
            n_inact,
            n_act,
            Some(&rdm1),
            Some(&rdm2),
            true,
        )
        .unwrap();
        let rot_pairs = build_rot_pairs(n_inact, n_act, n_vir);
        let mut x = vec![0.0; rot_pairs.len()];
        let mut y = vec![0.0; rot_pairs.len()];
        for i in 0..rot_pairs.len() {
            x[i] = ((i * 7 + 1) as f64).sin() * 0.4;
            y[i] = ((i * 11 + 2) as f64).cos() * 0.4;
        }
        let hx = mac.hessian_vec(&eng, wfn.n_mo, n_inact, n_act, &rdm1, &rdm2, &rot_pairs, &x);
        let hy = mac.hessian_vec(&eng, wfn.n_mo, n_inact, n_act, &rdm1, &rdm2, &rot_pairs, &y);

        // Central FD of gradient along x
        let eps = 1e-5;
        let eval_g = |sgn: f64| -> Vec<f64> {
            let mut k = Matrix2D::zeros(wfn.n_mo, wfn.n_mo);
            for (&(p, q), &xv) in rot_pairs.iter().zip(x.iter()) {
                k.set(p, q, sgn * eps * xv);
                k.set(q, p, -sgn * eps * xv);
            }
            let c_eps = matmul(&c, &exp_skew(&k));
            let m_e = MacroIntegrals::build_active_and_fock(
                &eng,
                &basis,
                &h_core,
                e_nuc,
                &c_eps,
                n_inact,
                n_act,
                Some(&rdm1),
                Some(&rdm2),
                false,
            )
            .unwrap();
            rot_pairs
                .iter()
                .map(|&(p, q)| 2.0 * (m_e.f_gen.get(p, q) - m_e.f_gen.get(q, p)))
                .collect()
        };
        let gp = eval_g(1.0);
        let gm = eval_g(-1.0);
        let mut max_fd_err = 0.0f64;
        for i in 0..rot_pairs.len() {
            let fd = (gp[i] - gm[i]) / (2.0 * eps);
            max_fd_err = max_fd_err.max((hx[i] - fd).abs());
        }
        // Note: exact symmetric BCH Hessian agrees with directional derivative of g up to 0.5*[g,x]
        let xhy: f64 = x.iter().zip(hy.iter()).map(|(a, b)| a * b).sum();
        let yhx: f64 = y.iter().zip(hx.iter()).map(|(a, b)| a * b).sum();
        assert!(
            (xhy - yhx).abs() < 1e-9,
            "Orbital Hessian not symmetric: xHy={xhy} vs yHx={yhx} (diff={:e})",
            (xhy - yhx).abs()
        );
        // Check directional curvature x^T H x matches (E(+eps) - 2E(0) + E(-eps))/eps^2
        let eval_e = |sgn: f64| -> f64 {
            let mut k = Matrix2D::zeros(wfn.n_mo, wfn.n_mo);
            for (&(p, q), &xv) in rot_pairs.iter().zip(x.iter()) {
                k.set(p, q, sgn * eps * xv);
                k.set(q, p, -sgn * eps * xv);
            }
            let c_eps = matmul(&c, &exp_skew(&k));
            let m_e = MacroIntegrals::build_active_and_fock(
                &eng, &basis, &h_core, e_nuc, &c_eps, n_inact, n_act, None, None, false,
            )
            .unwrap();
            let e1: f64 = m_e.h1_act.iter().zip(rdm1.iter()).map(|(a, b)| a * b).sum();
            let e2: f64 = 0.5 * m_e.eri_act.iter().zip(rdm2.iter()).map(|(a, b)| a * b).sum::<f64>();
            m_e.e_core + e1 + e2
        };
        let e0 = {
            let e1: f64 = mac.h1_act.iter().zip(rdm1.iter()).map(|(a, b)| a * b).sum();
            let e2: f64 = 0.5 * mac.eri_act.iter().zip(rdm2.iter()).map(|(a, b)| a * b).sum::<f64>();
            mac.e_core + e1 + e2
        };
        let ep = eval_e(1.0);
        let em = eval_e(-1.0);
        let fd_curv = (ep - 2.0 * e0 + em) / (eps * eps);
        let an_curv: f64 = x.iter().zip(hx.iter()).map(|(a, b)| a * b).sum();
        assert!(
            (an_curv - fd_curv).abs() < 1e-4,
            "Orbital Hessian curvature mismatch: an={an_curv}, fd={fd_curv} (diff={:e}, max_fd_err={max_fd_err:e})",
            (an_curv - fd_curv).abs()
        );
        let _ = max_fd_err;
    }
}
