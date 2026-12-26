//! Strongly Contracted Second-Order N-Electron Valence State Perturbation Theory (`SC-NEVPT2`).
//!
//! Implements the exact canonical Angeli-Cimiraglia-Malrieu (2001/2002) formulation across all
//! 8 perturber subspaces using converged `CASSCF` / `SA-CASSCF` orbitals and exact Dyall
//! Hamiltonian `H^D`:
//! - `S_r^{(0)}`   (`ij -> ab`): pure inactive-to-virtual MP2-like doubles
//! - `S_{ij}^{(-1)}` (`ij -> ta`): 2 inactive holes, 1 virtual, +1 active electron (spin-split S+/S-)
//! - `S_{ab}^{(+1)}` (`ti -> ab`): 1 inactive hole, 2 virtuals, -1 active electron (spin-split S+/S-)
//! - `S_{ij}^{(-2)}` (`ij -> tu`): 2 inactive holes, +2 active electrons (spin-split S+/T-)
//! - `S_{ab}^{(+2)}` (`tu -> ab`): 2 virtuals, -2 active electrons (spin-split S+/T-)
//! - `S_{ia}^{(0)}`  (`i -> a, u -> v`): 1 inactive hole, 1 virtual, 0 active change
//! - `S_i^{(+1)}`    (`i -> t, u -> v`): 1 inactive hole, +1 active electron
//! - `S_a^{(-1)}`    (`t -> a, u -> v`): 1 virtual, -1 active electron
//!
//! Active-space Koopmans matrices and 1-hole/1-particle perturber energies (`S_{ia}^{(0)}`,
//! `S_i^{(+1)}`, `S_a^{(-1)}`) are evaluated via exact FCI operator action and `sigma`-vector
//! inner products, eliminating 4-RDM storage completely and guaranteeing machine-precision parity
//! with exact Dyall matrix elements for arbitrary spin multiplicities.

use crate::casscf::{slice_mo_cols, CasscfResult, MoIntEngine};
use crate::fci::{
    apply_annihilate_alpha, apply_annihilate_beta, apply_create_alpha, apply_create_beta,
    apply_e_pq, apply_e_pq_spin, apply_spin_flip, compute_rdm1, dot, FciSolver, FciSpace,
};
use crate::mp2::{default_frozen_core_orbitals, matmul_nt_maybe_gpu};
use calchem_basis::BasisSet;
use calchem_model::{CalcError, Molecule};
use calchem_tensor::{eigh_sym, matmul, transpose, Matrix2D};
use rayon::prelude::*;

/// Norm threshold below which a strongly contracted perturber subspace is skipped cleanly.
pub const NEVPT2_NORM_THRESH: f64 = 1e-12;

/// Energy breakdown over all 8 SC-NEVPT2 perturber subspaces (in Hartree).
#[derive(Debug, Clone, Default)]
pub struct Nevpt2Subspaces {
    pub s_r_0: f64,
    pub s_ij_m1: f64,
    pub s_ab_p1: f64,
    pub s_ij_m2: f64,
    pub s_ab_p2: f64,
    pub s_ia_0: f64,
    pub s_i_p1: f64,
    pub s_a_m1: f64,
}

impl Nevpt2Subspaces {
    pub fn total(&self) -> f64 {
        self.s_r_0
            + self.s_ij_m1
            + self.s_ab_p1
            + self.s_ij_m2
            + self.s_ab_p2
            + self.s_ia_0
            + self.s_i_p1
            + self.s_a_m1
    }
}

/// SC-NEVPT2 result for a single electronic state.
#[derive(Debug, Clone)]
pub struct Nevpt2StateResult {
    pub state_index: usize,
    pub e_cas: f64,
    pub e_pt2: f64,
    pub e_total: f64,
    pub s_squared: f64,
    pub excitation_ev: f64,
    pub subspaces: Nevpt2Subspaces,
}

/// Full SC-NEVPT2 result for state-specific or state-averaged CASSCF references.
#[derive(Debug, Clone)]
pub struct Nevpt2Result {
    pub frozen_core: bool,
    pub n_core_frozen: usize,
    pub n_inact_corr: usize,
    pub use_ri: bool,
    pub aux_basis_name: String,
    pub n_aux_eff: usize,
    pub states: Vec<Nevpt2StateResult>,
    pub gpu_kernel_invocations: usize,
    pub gpu_fallback_invocations: usize,
}

/// Helper: contracts `v^T M v` for a dense row-major square matrix `M` of size `n x n`.
#[inline]
fn quad_form(m: &[f64], v: &[f64], n: usize) -> f64 {
    let mut s = 0.0;
    for r in 0..n {
        let vr = v[r];
        if vr == 0.0 {
            continue;
        }
        let row = &m[r * n..(r + 1) * n];
        let mut inner = 0.0;
        for c in 0..n {
            inner += row[c] * v[c];
        }
        s += vr * inner;
    }
    s
}

/// Container holding all 9 MO integral blocks required by SC-NEVPT2.
struct Nevpt2Integrals {
    /// `(ia|jb)` indexed as `((i*n_v + a)*n_i + j)*n_v + b`
    iajb: Vec<f64>,
    /// `(ia|jt)` indexed as `((i*n_v + a)*n_i + j)*n_a + t`
    iajt: Vec<f64>,
    /// `(ia|tb)` indexed as `((i*n_v + a)*n_a + t)*n_v + b`
    iatb: Vec<f64>,
    /// `(it|ju)` indexed as `((i*n_i + j)*n_a + t)*n_a + u`
    itju: Vec<f64>,
    /// `(ta|ub)` indexed as `((a*n_v + b)*n_a + t)*n_a + u`
    taub: Vec<f64>,
    /// `(ai|tu)` indexed as `((i*n_v + a)*n_a + t)*n_a + u`
    aitu: Vec<f64>,
    /// `(at|iu)` indexed as `((i*n_v + a)*n_a + t)*n_a + u`
    atiu: Vec<f64>,
    /// `(ti|uv)` indexed as `((i*n_a + t)*n_a + u)*n_a + v`
    tiuv: Vec<f64>,
    /// `(at|uv)` indexed as `((a*n_a + t)*n_a + u)*n_a + v`
    atuv: Vec<f64>,
}

impl Nevpt2Integrals {
    fn build_for_mo(
        eng: &MoIntEngine,
        basis: &BasisSet,
        mo_coeffs: &Matrix2D,
        n_inact: usize,
        n_act: usize,
        n_vir: usize,
        n_fc: usize,
    ) -> Result<Self, CalcError> {
        let n_i = n_inact - n_fc;
        let n_a = n_act;
        let n_v = n_vir;
        let c_i = slice_mo_cols(mo_coeffs, n_fc, n_i);
        let c_a = slice_mo_cols(mo_coeffs, n_inact, n_a);
        let c_v = slice_mo_cols(mo_coeffs, n_inact + n_act, n_v);

        if eng.use_ri {
            let n_aux = eng.n_aux_eff;
            let b_iv = eng.transform_ri_block(&c_i, n_i, &c_v, n_v)?;
            let b_ia = eng.transform_ri_block(&c_i, n_i, &c_a, n_a)?;
            let b_aa = eng.transform_ri_block(&c_a, n_a, &c_a, n_a)?;
            let b_av = eng.transform_ri_block(&c_a, n_a, &c_v, n_v)?;

            let mut iajb = vec![0.0f64; (n_i * n_v) * (n_i * n_v)];
            if !iajb.is_empty() {
                matmul_nt_maybe_gpu(
                    n_i * n_v,
                    n_i * n_v,
                    n_aux,
                    &b_iv,
                    &b_iv,
                    &mut iajb,
                    eng.use_gpu,
                    &eng.gpu_k,
                    &eng.gpu_fb,
                )?;
            }
            let mut iajt = vec![0.0f64; (n_i * n_v) * (n_i * n_a)];
            if !iajt.is_empty() {
                matmul_nt_maybe_gpu(
                    n_i * n_v,
                    n_i * n_a,
                    n_aux,
                    &b_iv,
                    &b_ia,
                    &mut iajt,
                    eng.use_gpu,
                    &eng.gpu_k,
                    &eng.gpu_fb,
                )?;
            }
            let mut iatb = vec![0.0f64; (n_i * n_v) * (n_a * n_v)];
            if !iatb.is_empty() {
                matmul_nt_maybe_gpu(
                    n_i * n_v,
                    n_a * n_v,
                    n_aux,
                    &b_iv,
                    &b_av,
                    &mut iatb,
                    eng.use_gpu,
                    &eng.gpu_k,
                    &eng.gpu_fb,
                )?;
            }
            let mut itju_raw = vec![0.0f64; (n_i * n_a) * (n_i * n_a)];
            if !itju_raw.is_empty() {
                matmul_nt_maybe_gpu(
                    n_i * n_a,
                    n_i * n_a,
                    n_aux,
                    &b_ia,
                    &b_ia,
                    &mut itju_raw,
                    eng.use_gpu,
                    &eng.gpu_k,
                    &eng.gpu_fb,
                )?;
            }
            let mut itju = vec![0.0f64; n_i * n_i * n_a * n_a];
            for i in 0..n_i {
                for j in 0..n_i {
                    for t in 0..n_a {
                        for u in 0..n_a {
                            itju[((i * n_i + j) * n_a + t) * n_a + u] =
                                itju_raw[(i * n_a + t) * (n_i * n_a) + j * n_a + u];
                        }
                    }
                }
            }
            let mut taub_raw = vec![0.0f64; (n_a * n_v) * (n_a * n_v)];
            if !taub_raw.is_empty() {
                matmul_nt_maybe_gpu(
                    n_a * n_v,
                    n_a * n_v,
                    n_aux,
                    &b_av,
                    &b_av,
                    &mut taub_raw,
                    eng.use_gpu,
                    &eng.gpu_k,
                    &eng.gpu_fb,
                )?;
            }
            let mut taub = vec![0.0f64; n_v * n_v * n_a * n_a];
            for a in 0..n_v {
                for b in 0..n_v {
                    for t in 0..n_a {
                        for u in 0..n_a {
                            taub[((a * n_v + b) * n_a + t) * n_a + u] =
                                taub_raw[(t * n_v + a) * (n_a * n_v) + u * n_v + b];
                        }
                    }
                }
            }
            let mut aitu = vec![0.0f64; (n_i * n_v) * (n_a * n_a)];
            if !aitu.is_empty() {
                matmul_nt_maybe_gpu(
                    n_i * n_v,
                    n_a * n_a,
                    n_aux,
                    &b_iv,
                    &b_aa,
                    &mut aitu,
                    eng.use_gpu,
                    &eng.gpu_k,
                    &eng.gpu_fb,
                )?;
            }
            let mut atiu_raw = vec![0.0f64; (n_a * n_v) * (n_i * n_a)];
            if !atiu_raw.is_empty() {
                matmul_nt_maybe_gpu(
                    n_a * n_v,
                    n_i * n_a,
                    n_aux,
                    &b_av,
                    &b_ia,
                    &mut atiu_raw,
                    eng.use_gpu,
                    &eng.gpu_k,
                    &eng.gpu_fb,
                )?;
            }
            let mut atiu = vec![0.0f64; n_i * n_v * n_a * n_a];
            for i in 0..n_i {
                for a in 0..n_v {
                    for t in 0..n_a {
                        for u in 0..n_a {
                            atiu[((i * n_v + a) * n_a + t) * n_a + u] =
                                atiu_raw[(t * n_v + a) * (n_i * n_a) + i * n_a + u];
                        }
                    }
                }
            }
            let mut tiuv = vec![0.0f64; (n_i * n_a) * (n_a * n_a)];
            if !tiuv.is_empty() {
                matmul_nt_maybe_gpu(
                    n_i * n_a,
                    n_a * n_a,
                    n_aux,
                    &b_ia,
                    &b_aa,
                    &mut tiuv,
                    eng.use_gpu,
                    &eng.gpu_k,
                    &eng.gpu_fb,
                )?;
            }
            let mut atuv_raw = vec![0.0f64; (n_a * n_v) * (n_a * n_a)];
            if !atuv_raw.is_empty() {
                matmul_nt_maybe_gpu(
                    n_a * n_v,
                    n_a * n_a,
                    n_aux,
                    &b_av,
                    &b_aa,
                    &mut atuv_raw,
                    eng.use_gpu,
                    &eng.gpu_k,
                    &eng.gpu_fb,
                )?;
            }
            let mut atuv = vec![0.0f64; n_v * n_a * n_a * n_a];
            for a in 0..n_v {
                for t in 0..n_a {
                    for u in 0..n_a {
                        for v in 0..n_a {
                            atuv[((a * n_a + t) * n_a + u) * n_a + v] =
                                atuv_raw[(t * n_v + a) * (n_a * n_a) + u * n_a + v];
                        }
                    }
                }
            }
            return Ok(Self {
                iajb,
                iajt,
                iatb,
                itju,
                taub,
                aitu,
                atiu,
                tiuv,
                atuv,
            });
        }

        // Exact 4-center MO integrals via half-transformed blocks (ZERO 3-vir or 4-vir integrals!)
        let half_iv = eng.exact_half_transform(basis, &c_i, n_i, &c_v, n_v, false)?;
        let iajb = eng.finish_half_transform(&half_iv, n_i * n_v, &c_i, n_i, &c_v, n_v, false)?;
        let iajt = eng.finish_half_transform(&half_iv, n_i * n_v, &c_i, n_i, &c_a, n_a, false)?;
        let iatb = eng.finish_half_transform(&half_iv, n_i * n_v, &c_a, n_a, &c_v, n_v, false)?;
        let aitu = eng.finish_half_transform(&half_iv, n_i * n_v, &c_a, n_a, &c_a, n_a, false)?;

        let half_ia = eng.exact_half_transform(basis, &c_i, n_i, &c_a, n_a, false)?;
        let itju_raw = eng.finish_half_transform(&half_ia, n_i * n_a, &c_i, n_i, &c_a, n_a, false)?;
        let mut itju = vec![0.0f64; n_i * n_i * n_a * n_a];
        for i in 0..n_i {
            for j in 0..n_i {
                for t in 0..n_a {
                    for u in 0..n_a {
                        itju[((i * n_i + j) * n_a + t) * n_a + u] =
                            itju_raw[(i * n_a + t) * (n_i * n_a) + j * n_a + u];
                    }
                }
            }
        }
        let tiuv = eng.finish_half_transform(&half_ia, n_i * n_a, &c_a, n_a, &c_a, n_a, false)?;

        let half_av = eng.exact_half_transform(basis, &c_a, n_a, &c_v, n_v, false)?;
        let taub_raw = eng.finish_half_transform(&half_av, n_a * n_v, &c_a, n_a, &c_v, n_v, false)?;
        let mut taub = vec![0.0f64; n_v * n_v * n_a * n_a];
        for a in 0..n_v {
            for b in 0..n_v {
                for t in 0..n_a {
                    for u in 0..n_a {
                        taub[((a * n_v + b) * n_a + t) * n_a + u] =
                            taub_raw[(t * n_v + a) * (n_a * n_v) + u * n_v + b];
                    }
                }
            }
        }
        let atiu_raw = eng.finish_half_transform(&half_av, n_a * n_v, &c_i, n_i, &c_a, n_a, false)?;
        let mut atiu = vec![0.0f64; n_i * n_v * n_a * n_a];
        for i in 0..n_i {
            for a in 0..n_v {
                for t in 0..n_a {
                    for u in 0..n_a {
                        atiu[((i * n_v + a) * n_a + t) * n_a + u] =
                            atiu_raw[(t * n_v + a) * (n_i * n_a) + i * n_a + u];
                    }
                }
            }
        }
        let atuv_raw = eng.finish_half_transform(&half_av, n_a * n_v, &c_a, n_a, &c_a, n_a, false)?;
        let mut atuv = vec![0.0f64; n_v * n_a * n_a * n_a];
        for a in 0..n_v {
            for t in 0..n_a {
                for u in 0..n_a {
                    for v in 0..n_a {
                        atuv[((a * n_a + t) * n_a + u) * n_a + v] =
                            atuv_raw[(t * n_v + a) * (n_a * n_a) + u * n_a + v];
                    }
                }
            }
        }

        Ok(Self {
            iajb,
            iajt,
            iatb,
            itju,
            taub,
            aitu,
            atiu,
            tiuv,
            atuv,
        })
    }
}

/// Evaluates `E_sub = - N^2 / (H_act + N * shift)` safely guarding against near-zero norms.
#[inline]
fn sc_energy(norm: f64, h_act: f64, shift: f64) -> f64 {
    if !norm.is_finite() || norm < NEVPT2_NORM_THRESH {
        return 0.0;
    }
    let denom = h_act + norm * shift;
    if !denom.is_finite() || denom <= 1e-10 {
        return 0.0;
    }
    -(norm * norm) / denom
}

/// Builds exact spin-summed 1-particle norm and Dyall energy matrices (`n_a x n_a`):
///   `N1p[t, u] = sum_sigma <Psi_0 | a_{t,sigma} a^\dagger_{u,sigma} | Psi_0>`
///   `H1p[t, u] = sum_sigma <Psi_0 | a_{t,sigma} (H^D_act - E_0) a^\dagger_{u,sigma} | Psi_0>`
fn build_1p_matrices(
    sp0: &FciSpace,
    c0: &[f64],
    e0_act: f64,
    h1_act: &[f64],
    eri_act: &[f64],
) -> Result<(Vec<f64>, Vec<f64>), CalcError> {
    let n_a = sp0.n_orb;
    let mut n1p = vec![0.0f64; n_a * n_a];
    let mut h1p = vec![0.0f64; n_a * n_a];
    if n_a == 0 {
        return Ok((n1p, h1p));
    }

    // Alpha sector: (n_alpha + 1, n_beta)
    if sp0.n_alpha < n_a {
        let sp_p = FciSpace::new(n_a, sp0.n_alpha + 1, sp0.n_beta)?;
        let sol_p = FciSolver::new(sp_p.clone(), h1_act.to_vec(), eri_act.to_vec())?;
        let mut vecs = Vec::with_capacity(n_a);
        let mut hvecs = Vec::with_capacity(n_a);
        for t in 0..n_a {
            let mut v = vec![0.0f64; sp_p.n_det];
            apply_create_alpha(sp0, c0, t, 1.0, &sp_p, &mut v);
            let mut hv = vec![0.0f64; sp_p.n_det];
            sol_p.sigma_vector(&v, &mut hv);
            for i in 0..sp_p.n_det {
                hv[i] -= e0_act * v[i];
            }
            vecs.push(v);
            hvecs.push(hv);
        }
        for t in 0..n_a {
            for u in 0..n_a {
                n1p[t * n_a + u] += dot(&vecs[t], &vecs[u]);
                h1p[t * n_a + u] += dot(&vecs[t], &hvecs[u]);
            }
        }
    }
    // Beta sector: (n_alpha, n_beta + 1)
    if sp0.n_alpha == sp0.n_beta {
        // Exact spin symmetry for M_S = 0
        for x in &mut n1p {
            *x *= 2.0;
        }
        for x in &mut h1p {
            *x *= 2.0;
        }
    } else if sp0.n_beta < n_a {
        let sp_p = FciSpace::new(n_a, sp0.n_alpha, sp0.n_beta + 1)?;
        let sol_p = FciSolver::new(sp_p.clone(), h1_act.to_vec(), eri_act.to_vec())?;
        let mut vecs = Vec::with_capacity(n_a);
        let mut hvecs = Vec::with_capacity(n_a);
        for t in 0..n_a {
            let mut v = vec![0.0f64; sp_p.n_det];
            apply_create_beta(sp0, c0, t, 1.0, &sp_p, &mut v);
            let mut hv = vec![0.0f64; sp_p.n_det];
            sol_p.sigma_vector(&v, &mut hv);
            for i in 0..sp_p.n_det {
                hv[i] -= e0_act * v[i];
            }
            vecs.push(v);
            hvecs.push(hv);
        }
        for t in 0..n_a {
            for u in 0..n_a {
                n1p[t * n_a + u] += dot(&vecs[t], &vecs[u]);
                h1p[t * n_a + u] += dot(&vecs[t], &hvecs[u]);
            }
        }
    }
    Ok((n1p, h1p))
}

/// Builds exact spin-summed 1-hole norm and Dyall energy matrices (`n_a x n_a`):
///   `N1h[t, u] = sum_sigma <Psi_0 | a^\dagger_{t,sigma} a_{u,sigma} | Psi_0>`
///   `H1h[t, u] = sum_sigma <Psi_0 | a^\dagger_{t,sigma} (H^D_act - E_0) a_{u,sigma} | Psi_0>`
fn build_1h_matrices(
    sp0: &FciSpace,
    c0: &[f64],
    e0_act: f64,
    h1_act: &[f64],
    eri_act: &[f64],
) -> Result<(Vec<f64>, Vec<f64>), CalcError> {
    let n_a = sp0.n_orb;
    let mut n1h = vec![0.0f64; n_a * n_a];
    let mut h1h = vec![0.0f64; n_a * n_a];
    if n_a == 0 {
        return Ok((n1h, h1h));
    }

    if sp0.n_alpha > 0 {
        let sp_m = FciSpace::new(n_a, sp0.n_alpha - 1, sp0.n_beta)?;
        let sol_m = FciSolver::new(sp_m.clone(), h1_act.to_vec(), eri_act.to_vec())?;
        let mut vecs = Vec::with_capacity(n_a);
        let mut hvecs = Vec::with_capacity(n_a);
        for t in 0..n_a {
            let mut v = vec![0.0f64; sp_m.n_det];
            apply_annihilate_alpha(sp0, c0, t, 1.0, &sp_m, &mut v);
            let mut hv = vec![0.0f64; sp_m.n_det];
            sol_m.sigma_vector(&v, &mut hv);
            for i in 0..sp_m.n_det {
                hv[i] -= e0_act * v[i];
            }
            vecs.push(v);
            hvecs.push(hv);
        }
        for t in 0..n_a {
            for u in 0..n_a {
                n1h[t * n_a + u] += dot(&vecs[t], &vecs[u]);
                h1h[t * n_a + u] += dot(&vecs[t], &hvecs[u]);
            }
        }
    }
    if sp0.n_alpha == sp0.n_beta {
        for x in &mut n1h {
            *x *= 2.0;
        }
        for x in &mut h1h {
            *x *= 2.0;
        }
    } else if sp0.n_beta > 0 {
        let sp_m = FciSpace::new(n_a, sp0.n_alpha, sp0.n_beta - 1)?;
        let sol_m = FciSolver::new(sp_m.clone(), h1_act.to_vec(), eri_act.to_vec())?;
        let mut vecs = Vec::with_capacity(n_a);
        let mut hvecs = Vec::with_capacity(n_a);
        for t in 0..n_a {
            let mut v = vec![0.0f64; sp_m.n_det];
            apply_annihilate_beta(sp0, c0, t, 1.0, &sp_m, &mut v);
            let mut hv = vec![0.0f64; sp_m.n_det];
            sol_m.sigma_vector(&v, &mut hv);
            for i in 0..sp_m.n_det {
                hv[i] -= e0_act * v[i];
            }
            vecs.push(v);
            hvecs.push(hv);
        }
        for t in 0..n_a {
            for u in 0..n_a {
                n1h[t * n_a + u] += dot(&vecs[t], &vecs[u]);
                h1h[t * n_a + u] += dot(&vecs[t], &hvecs[u]);
            }
        }
    }
    Ok((n1h, h1h))
}

/// Builds exact 2-particle norm and Dyall energy matrices `(n_a^2 x n_a^2)`:
/// - `ab` channel (`a^\dagger_{tα} a^\dagger_{uβ} |Ψ_0>`): covers singlet `S+` and triplet `T0`
/// - `aa + bb` channel (`a^\dagger_{tα} a^\dagger_{uα}` + `a^\dagger_{tβ} a^\dagger_{uβ}`): triplet `T±`
#[allow(clippy::type_complexity)]
fn build_2p_matrices(
    sp0: &FciSpace,
    c0: &[f64],
    e0_act: f64,
    h1_act: &[f64],
    eri_act: &[f64],
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>), CalcError> {
    let n_a = sp0.n_orb;
    let aa = n_a * n_a;
    let mut n_ab = vec![0.0f64; aa * aa];
    let mut h_ab = vec![0.0f64; aa * aa];
    let mut n_ss = vec![0.0f64; aa * aa];
    let mut h_ss = vec![0.0f64; aa * aa];

    if sp0.n_alpha < n_a && sp0.n_beta < n_a {
        let sp_1a = FciSpace::new(n_a, sp0.n_alpha + 1, sp0.n_beta)?;
        let sp_ab = FciSpace::new(n_a, sp0.n_alpha + 1, sp0.n_beta + 1)?;
        let sol_ab = FciSolver::new(sp_ab.clone(), h1_act.to_vec(), eri_act.to_vec())?;
        // Precompute a^\dagger_{u,beta} |Ψ_0> -> wait, apply a^\dagger_{u,beta} first, then a^\dagger_{t,alpha}
        let mut inter_a = Vec::with_capacity(n_a);
        for t in 0..n_a {
            let mut v = vec![0.0f64; sp_1a.n_det];
            apply_create_alpha(sp0, c0, t, 1.0, &sp_1a, &mut v);
            inter_a.push(v);
        }
        let mut vecs = Vec::with_capacity(aa);
        let mut hvecs = Vec::with_capacity(aa);
        for t in 0..n_a {
            for u in 0..n_a {
                // a^\dagger_{t,alpha} a^\dagger_{u,beta} = -a^\dagger_{u,beta} a^\dagger_{t,alpha}
                let mut v = vec![0.0f64; sp_ab.n_det];
                apply_create_beta(&sp_1a, &inter_a[t], u, -1.0, &sp_ab, &mut v);
                let mut hv = vec![0.0f64; sp_ab.n_det];
                sol_ab.sigma_vector(&v, &mut hv);
                for i in 0..sp_ab.n_det {
                    hv[i] -= e0_act * v[i];
                }
                vecs.push(v);
                hvecs.push(hv);
            }
        }
        for p in 0..aa {
            for q in p..aa {
                let nv = dot(&vecs[p], &vecs[q]);
                let hv = dot(&vecs[p], &hvecs[q]);
                n_ab[p * aa + q] = nv;
                n_ab[q * aa + p] = nv;
                h_ab[p * aa + q] = hv;
                h_ab[q * aa + p] = hv;
            }
        }
    }

    // Same-spin alpha-alpha: 0.5 * a^\dagger_{tα} a^\dagger_{uα}
    if sp0.n_alpha + 2 <= n_a {
        let sp_1a = FciSpace::new(n_a, sp0.n_alpha + 1, sp0.n_beta)?;
        let sp_2a = FciSpace::new(n_a, sp0.n_alpha + 2, sp0.n_beta)?;
        let sol_2a = FciSolver::new(sp_2a.clone(), h1_act.to_vec(), eri_act.to_vec())?;
        let mut inter_a = Vec::with_capacity(n_a);
        for u in 0..n_a {
            let mut v = vec![0.0f64; sp_1a.n_det];
            apply_create_alpha(sp0, c0, u, 1.0, &sp_1a, &mut v);
            inter_a.push(v);
        }
        let mut vecs = Vec::with_capacity(aa);
        let mut hvecs = Vec::with_capacity(aa);
        for t in 0..n_a {
            for u in 0..n_a {
                let mut v = vec![0.0f64; sp_2a.n_det];
                apply_create_alpha(&sp_1a, &inter_a[u], t, std::f64::consts::FRAC_1_SQRT_2, &sp_2a, &mut v);
                let mut hv = vec![0.0f64; sp_2a.n_det];
                sol_2a.sigma_vector(&v, &mut hv);
                for i in 0..sp_2a.n_det {
                    hv[i] -= e0_act * v[i];
                }
                vecs.push(v);
                hvecs.push(hv);
            }
        }
        for p in 0..aa {
            for q in p..aa {
                let nv = dot(&vecs[p], &vecs[q]);
                let hv = dot(&vecs[p], &hvecs[q]);
                n_ss[p * aa + q] += nv;
                h_ss[p * aa + q] += hv;
                if q != p {
                    n_ss[q * aa + p] += nv;
                    h_ss[q * aa + p] += hv;
                }
            }
        }
    }

    // Same-spin beta-beta: 0.5 * a^\dagger_{tβ} a^\dagger_{uβ}
    if sp0.n_alpha == sp0.n_beta && sp0.n_alpha + 2 <= n_a {
        for x in &mut n_ss {
            *x *= 2.0;
        }
        for x in &mut h_ss {
            *x *= 2.0;
        }
    } else if sp0.n_beta + 2 <= n_a {
        let sp_1b = FciSpace::new(n_a, sp0.n_alpha, sp0.n_beta + 1)?;
        let sp_2b = FciSpace::new(n_a, sp0.n_alpha, sp0.n_beta + 2)?;
        let sol_2b = FciSolver::new(sp_2b.clone(), h1_act.to_vec(), eri_act.to_vec())?;
        let mut inter_b = Vec::with_capacity(n_a);
        for u in 0..n_a {
            let mut v = vec![0.0f64; sp_1b.n_det];
            apply_create_beta(sp0, c0, u, 1.0, &sp_1b, &mut v);
            inter_b.push(v);
        }
        let mut vecs = Vec::with_capacity(aa);
        let mut hvecs = Vec::with_capacity(aa);
        for t in 0..n_a {
            for u in 0..n_a {
                let mut v = vec![0.0f64; sp_2b.n_det];
                apply_create_beta(&sp_1b, &inter_b[u], t, std::f64::consts::FRAC_1_SQRT_2, &sp_2b, &mut v);
                let mut hv = vec![0.0f64; sp_2b.n_det];
                sol_2b.sigma_vector(&v, &mut hv);
                for i in 0..sp_2b.n_det {
                    hv[i] -= e0_act * v[i];
                }
                vecs.push(v);
                hvecs.push(hv);
            }
        }
        for p in 0..aa {
            for q in p..aa {
                let nv = dot(&vecs[p], &vecs[q]);
                let hv = dot(&vecs[p], &hvecs[q]);
                n_ss[p * aa + q] += nv;
                h_ss[p * aa + q] += hv;
                if q != p {
                    n_ss[q * aa + p] += nv;
                    h_ss[q * aa + p] += hv;
                }
            }
        }
    }

    Ok((n_ab, h_ab, n_ss, h_ss))
}

/// Builds exact 2-hole norm and Dyall energy matrices `(n_a^2 x n_a^2)`:
/// - `ab` channel (`a_{uβ} a_{tα} |Ψ_0>`): covers singlet `S+` and triplet `T0`
/// - `aa + bb` channel (`0.5 * a_{uα} a_{tα}` + `0.5 * a_{uβ} a_{tβ}`): triplet `T±`
#[allow(clippy::type_complexity)]
fn build_2h_matrices(
    sp0: &FciSpace,
    c0: &[f64],
    e0_act: f64,
    h1_act: &[f64],
    eri_act: &[f64],
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>), CalcError> {
    let n_a = sp0.n_orb;
    let aa = n_a * n_a;
    let mut n_ab = vec![0.0f64; aa * aa];
    let mut h_ab = vec![0.0f64; aa * aa];
    let mut n_ss = vec![0.0f64; aa * aa];
    let mut h_ss = vec![0.0f64; aa * aa];

    if sp0.n_alpha > 0 && sp0.n_beta > 0 {
        let sp_1a = FciSpace::new(n_a, sp0.n_alpha - 1, sp0.n_beta)?;
        let sp_ab = FciSpace::new(n_a, sp0.n_alpha - 1, sp0.n_beta - 1)?;
        let sol_ab = FciSolver::new(sp_ab.clone(), h1_act.to_vec(), eri_act.to_vec())?;
        let mut inter_a = Vec::with_capacity(n_a);
        for t in 0..n_a {
            let mut v = vec![0.0f64; sp_1a.n_det];
            apply_annihilate_alpha(sp0, c0, t, 1.0, &sp_1a, &mut v);
            inter_a.push(v);
        }
        let mut vecs = Vec::with_capacity(aa);
        let mut hvecs = Vec::with_capacity(aa);
        for t in 0..n_a {
            for u in 0..n_a {
                let mut v = vec![0.0f64; sp_ab.n_det];
                apply_annihilate_beta(&sp_1a, &inter_a[t], u, 1.0, &sp_ab, &mut v);
                let mut hv = vec![0.0f64; sp_ab.n_det];
                sol_ab.sigma_vector(&v, &mut hv);
                for i in 0..sp_ab.n_det {
                    hv[i] -= e0_act * v[i];
                }
                vecs.push(v);
                hvecs.push(hv);
            }
        }
        for p in 0..aa {
            for q in p..aa {
                let nv = dot(&vecs[p], &vecs[q]);
                let hv = dot(&vecs[p], &hvecs[q]);
                n_ab[p * aa + q] = nv;
                n_ab[q * aa + p] = nv;
                h_ab[p * aa + q] = hv;
                h_ab[q * aa + p] = hv;
            }
        }
    }

    if sp0.n_alpha >= 2 {
        let sp_1a = FciSpace::new(n_a, sp0.n_alpha - 1, sp0.n_beta)?;
        let sp_2a = FciSpace::new(n_a, sp0.n_alpha - 2, sp0.n_beta)?;
        let sol_2a = FciSolver::new(sp_2a.clone(), h1_act.to_vec(), eri_act.to_vec())?;
        let mut inter_a = Vec::with_capacity(n_a);
        for t in 0..n_a {
            let mut v = vec![0.0f64; sp_1a.n_det];
            apply_annihilate_alpha(sp0, c0, t, 1.0, &sp_1a, &mut v);
            inter_a.push(v);
        }
        let mut vecs = Vec::with_capacity(aa);
        let mut hvecs = Vec::with_capacity(aa);
        for t in 0..n_a {
            for u in 0..n_a {
                let mut v = vec![0.0f64; sp_2a.n_det];
                apply_annihilate_alpha(&sp_1a, &inter_a[t], u, std::f64::consts::FRAC_1_SQRT_2, &sp_2a, &mut v);
                let mut hv = vec![0.0f64; sp_2a.n_det];
                sol_2a.sigma_vector(&v, &mut hv);
                for i in 0..sp_2a.n_det {
                    hv[i] -= e0_act * v[i];
                }
                vecs.push(v);
                hvecs.push(hv);
            }
        }
        for p in 0..aa {
            for q in p..aa {
                let nv = dot(&vecs[p], &vecs[q]);
                let hv = dot(&vecs[p], &hvecs[q]);
                n_ss[p * aa + q] += nv;
                h_ss[p * aa + q] += hv;
                if q != p {
                    n_ss[q * aa + p] += nv;
                    h_ss[q * aa + p] += hv;
                }
            }
        }
    }

    if sp0.n_alpha == sp0.n_beta && sp0.n_alpha >= 2 {
        for x in &mut n_ss {
            *x *= 2.0;
        }
        for x in &mut h_ss {
            *x *= 2.0;
        }
    } else if sp0.n_beta >= 2 {
        let sp_1b = FciSpace::new(n_a, sp0.n_alpha, sp0.n_beta - 1)?;
        let sp_2b = FciSpace::new(n_a, sp0.n_alpha, sp0.n_beta - 2)?;
        let sol_2b = FciSolver::new(sp_2b.clone(), h1_act.to_vec(), eri_act.to_vec())?;
        let mut inter_b = Vec::with_capacity(n_a);
        for t in 0..n_a {
            let mut v = vec![0.0f64; sp_1b.n_det];
            apply_annihilate_beta(sp0, c0, t, 1.0, &sp_1b, &mut v);
            inter_b.push(v);
        }
        let mut vecs = Vec::with_capacity(aa);
        let mut hvecs = Vec::with_capacity(aa);
        for t in 0..n_a {
            for u in 0..n_a {
                let mut v = vec![0.0f64; sp_2b.n_det];
                apply_annihilate_beta(&sp_1b, &inter_b[t], u, std::f64::consts::FRAC_1_SQRT_2, &sp_2b, &mut v);
                let mut hv = vec![0.0f64; sp_2b.n_det];
                sol_2b.sigma_vector(&v, &mut hv);
                for i in 0..sp_2b.n_det {
                    hv[i] -= e0_act * v[i];
                }
                vecs.push(v);
                hvecs.push(hv);
            }
        }
        for p in 0..aa {
            for q in p..aa {
                let nv = dot(&vecs[p], &vecs[q]);
                let hv = dot(&vecs[p], &hvecs[q]);
                n_ss[p * aa + q] += nv;
                h_ss[p * aa + q] += hv;
                if q != p {
                    n_ss[q * aa + p] += nv;
                    h_ss[q * aa + p] += hv;
                }
            }
        }
    }

    Ok((n_ab, h_ab, n_ss, h_ss))
}

/// Evaluates exact SC-NEVPT2 correlation energy and 8-subspace breakdown on top of a converged
/// `CASSCF` or `SA-CASSCF` calculation.
pub fn run_sc_nevpt2(
    mol: &Molecule,
    basis: &BasisSet,
    cas: &CasscfResult,
    frozen_core: bool,
    use_gpu: bool,
) -> Result<Nevpt2Result, CalcError> {
    let n_fc = if frozen_core {
        default_frozen_core_orbitals(mol, basis).min(cas.n_inact)
    } else {
        0
    };
    let n_i = cas.n_inact - n_fc;
    let n_a = cas.n_act;
    let n_v = cas.n_vir;

    let eng = MoIntEngine::new(mol, basis, cas.use_ri, use_gpu)?;
    let multi_state = cas.ci_roots.len() > 1 && n_a > 0;
    let shared_ints = if !multi_state {
        Some(Nevpt2Integrals::build_for_mo(
            &eng,
            basis,
            &cas.mo_coeffs,
            cas.n_inact,
            n_a,
            n_v,
            n_fc,
        )?)
    } else {
        None
    };

    let sp0 = &cas.fci_space;
    let h1_act = &cas.h1_act_final;
    let eri_act = &cas.eri_act_final;

    // Precompute active-space FCI spaces reused by S_i^{(+1)}, S_a^{(-1)}, S_{ia}^{(0)}
    let sp_pa = if n_a > 0 && sp0.n_alpha < n_a {
        Some(FciSpace::new(n_a, sp0.n_alpha + 1, sp0.n_beta)?)
    } else {
        None
    };
    let sp_pb = if n_a > 0 && sp0.n_alpha != sp0.n_beta && sp0.n_beta < n_a {
        Some(FciSpace::new(n_a, sp0.n_alpha, sp0.n_beta + 1)?)
    } else {
        None
    };
    let sp_ma = if n_a > 0 && sp0.n_alpha > 0 {
        Some(FciSpace::new(n_a, sp0.n_alpha - 1, sp0.n_beta)?)
    } else {
        None
    };
    let sp_mb = if n_a > 0 && sp0.n_alpha != sp0.n_beta && sp0.n_beta > 0 {
        Some(FciSpace::new(n_a, sp0.n_alpha, sp0.n_beta - 1)?)
    } else {
        None
    };
    let sp_sf_ab = if n_a > 0 && sp0.n_alpha > 0 && sp0.n_beta < n_a {
        Some(FciSpace::new(n_a, sp0.n_alpha - 1, sp0.n_beta + 1)?)
    } else {
        None
    };
    let sp_sf_ba = if n_a > 0 && sp0.n_alpha != sp0.n_beta && sp0.n_beta > 0 && sp0.n_alpha < n_a {
        Some(FciSpace::new(n_a, sp0.n_alpha + 1, sp0.n_beta - 1)?)
    } else {
        None
    };

    let sol0 = if n_a > 0 {
        Some(FciSolver::new(sp0.clone(), h1_act.to_vec(), eri_act.to_vec())?)
    } else {
        None
    };
    let sol_pa = sp_pa
        .as_ref()
        .map(|s| FciSolver::new(s.clone(), h1_act.to_vec(), eri_act.to_vec()))
        .transpose()?;
    let sol_pb = sp_pb
        .as_ref()
        .map(|s| FciSolver::new(s.clone(), h1_act.to_vec(), eri_act.to_vec()))
        .transpose()?;
    let sol_ma = sp_ma
        .as_ref()
        .map(|s| FciSolver::new(s.clone(), h1_act.to_vec(), eri_act.to_vec()))
        .transpose()?;
    let sol_mb = sp_mb
        .as_ref()
        .map(|s| FciSolver::new(s.clone(), h1_act.to_vec(), eri_act.to_vec()))
        .transpose()?;
    let sol_sf_ab = sp_sf_ab
        .as_ref()
        .map(|s| FciSolver::new(s.clone(), h1_act.to_vec(), eri_act.to_vec()))
        .transpose()?;
    let sol_sf_ba = sp_sf_ba
        .as_ref()
        .map(|s| FciSolver::new(s.clone(), h1_act.to_vec(), eri_act.to_vec()))
        .transpose()?;

    let mut state_results = Vec::with_capacity(cas.ci_roots.len());
    let mut e_tot_gs = 0.0f64;

    for (st_idx, root) in cas.ci_roots.iter().enumerate() {
        let c0 = &root.ci_vec;
        let e0_act = root.energy;
        let e_cas = cas.e_core + e0_act;

        // Build state-specific canonical orbitals (F_eff = F^I + F^A[gamma_st]) for SA-CASSCF
        let (st_ints_owned, st_eps_i, st_eps_v, st_f_inact_owned) = if multi_state {
            let n_ao = cas.n_ao;
            let n_mo = cas.n_mo;
            let rdm1_st = compute_rdm1(sp0, c0);
            let mut p_act_ao = Matrix2D::zeros(n_ao, n_ao);
            for mu in 0..n_ao {
                for nu in 0..=mu {
                    let mut s = 0.0;
                    for t in 0..n_a {
                        let c_mt = cas.mo_coeffs.get(mu, cas.n_inact + t);
                        for u in 0..n_a {
                            s += rdm1_st[t * n_a + u]
                                * c_mt
                                * cas.mo_coeffs.get(nu, cas.n_inact + u);
                        }
                    }
                    p_act_ao.set(mu, nu, s);
                    p_act_ao.set(nu, mu, s);
                }
            }
            let g_act_ao = eng.build_g_ao(basis, &p_act_ao.data)?;
            let ct = transpose(&cas.mo_coeffs);
            let f_act_st = matmul(&matmul(&ct, &g_act_ao), &cas.mo_coeffs);
            let mut f_eff_st = Matrix2D::zeros(n_mo, n_mo);
            for idx in 0..n_mo * n_mo {
                f_eff_st.data[idx] = cas.f_inact_mo.data[idx] + f_act_st.data[idx];
            }
            let mut u_blk = Matrix2D::identity(n_mo);
            if cas.n_inact > 0 {
                let mut fi = Matrix2D::zeros(cas.n_inact, cas.n_inact);
                for i in 0..cas.n_inact {
                    for j in 0..cas.n_inact {
                        fi.set(i, j, f_eff_st.get(i, j));
                    }
                }
                let (_, u_i) = eigh_sym(&fi, 100, 1e-14)?;
                for i in 0..cas.n_inact {
                    for j in 0..cas.n_inact {
                        u_blk.set(i, j, u_i.get(i, j));
                    }
                }
            }
            let occ_tot = cas.n_inact + n_a;
            if n_v > 0 {
                let mut fv = Matrix2D::zeros(n_v, n_v);
                for a in 0..n_v {
                    for b in 0..n_v {
                        fv.set(a, b, f_eff_st.get(occ_tot + a, occ_tot + b));
                    }
                }
                let (_, u_v) = eigh_sym(&fv, 100, 1e-14)?;
                for a in 0..n_v {
                    for b in 0..n_v {
                        u_blk.set(occ_tot + a, occ_tot + b, u_v.get(a, b));
                    }
                }
            }
            let c_st = matmul(&cas.mo_coeffs, &u_blk);
            let u_t = transpose(&u_blk);
            let f_eff_rot = matmul(&matmul(&u_t, &f_eff_st), &u_blk);
            let f_inact_rot = matmul(&matmul(&u_t, &cas.f_inact_mo), &u_blk);
            let ei: Vec<f64> = (n_fc..cas.n_inact).map(|i| f_eff_rot.get(i, i)).collect();
            let ev: Vec<f64> = (occ_tot..n_mo).map(|a| f_eff_rot.get(a, a)).collect();
            let st_ints = Nevpt2Integrals::build_for_mo(
                &eng, basis, &c_st, cas.n_inact, n_a, n_v, n_fc,
            )?;
            (Some(st_ints), ei, ev, Some(f_inact_rot))
        } else {
            (
                None,
                cas.mo_energies[n_fc..cas.n_inact].to_vec(),
                cas.mo_energies[cas.n_inact + n_a..cas.n_mo].to_vec(),
                None,
            )
        };
        let ints = st_ints_owned
            .as_ref()
            .unwrap_or_else(|| shared_ints.as_ref().unwrap());
        let eps_i = &st_eps_i;
        let eps_v = &st_eps_v;
        let f_inact = st_f_inact_owned.as_ref().unwrap_or(&cas.f_inact_mo);

        // Class 1: S_r^{(0)} (`ij -> ab`)
        let mut e_s_r_0 = 0.0f64;
        if n_i > 0 && n_v > 0 {
            e_s_r_0 = (0..n_i)
                .into_par_iter()
                .map(|i| {
                    let mut acc = 0.0;
                    for j in 0..n_i {
                        let e_ij = eps_i[i] + eps_i[j];
                        for a in 0..n_v {
                            let ia_off = (i * n_v + a) * n_i * n_v;
                            let ib_off = (i * n_v) * n_i * n_v;
                            for b in 0..n_v {
                                let iajb = ints.iajb[ia_off + j * n_v + b];
                                let ibja = ints.iajb[ib_off + b * n_i * n_v + j * n_v + a];
                                let denom = eps_v[a] + eps_v[b] - e_ij;
                                acc -= iajb * (2.0 * iajb - ibja) / denom;
                            }
                        }
                    }
                    acc
                })
                .sum();
        }
        let mut sub = Nevpt2Subspaces {
            s_r_0: e_s_r_0,
            ..Default::default()
        };

        if n_a > 0 {
            let (n1p, h1p) = build_1p_matrices(sp0, c0, e0_act, h1_act, eri_act)?;
            let (n1h, h1h) = build_1h_matrices(sp0, c0, e0_act, h1_act, eri_act)?;
            let (n2p_ab, h2p_ab, n2p_ss, h2p_ss) =
                build_2p_matrices(sp0, c0, e0_act, h1_act, eri_act)?;
            let (n2h_ab, h2h_ab, n2h_ss, h2h_ss) =
                build_2h_matrices(sp0, c0, e0_act, h1_act, eri_act)?;

            // Class 2: S_{ij}^{(-1)} (`ij -> ta`)
            if n_i > 0 && n_v > 0 {
                let mut e = 0.0;
                let mut vp = vec![0.0f64; n_a];
                let mut vm = vec![0.0f64; n_a];
                for i in 0..n_i {
                    for j in i..n_i {
                        for a in 0..n_v {
                            let shift = eps_v[a] - eps_i[i] - eps_i[j];
                            if i == j {
                                for t in 0..n_a {
                                    vp[t] = ints.iajt[((i * n_v + a) * n_i + i) * n_a + t];
                                }
                                let nrm = quad_form(&n1p, &vp, n_a);
                                let h = quad_form(&h1p, &vp, n_a);
                                e += sc_energy(nrm, h, shift);
                            } else {
                                for t in 0..n_a {
                                    let g1 = ints.iajt[((i * n_v + a) * n_i + j) * n_a + t];
                                    let g2 = ints.iajt[((j * n_v + a) * n_i + i) * n_a + t];
                                    vp[t] = g1 + g2;
                                    vm[t] = g1 - g2;
                                }
                                let nrm_p = 0.5 * quad_form(&n1p, &vp, n_a);
                                let h_p = 0.5 * quad_form(&h1p, &vp, n_a);
                                e += sc_energy(nrm_p, h_p, shift);
                                let nrm_m = 1.5 * quad_form(&n1p, &vm, n_a);
                                let h_m = 1.5 * quad_form(&h1p, &vm, n_a);
                                e += sc_energy(nrm_m, h_m, shift);
                            }
                        }
                    }
                }
                sub.s_ij_m1 = e;
            }

            // Class 3: S_{ab}^{(+1)} (`ti -> ab`)
            if n_i > 0 && n_v > 0 {
                let mut e = 0.0;
                let mut vp = vec![0.0f64; n_a];
                let mut vm = vec![0.0f64; n_a];
                for i in 0..n_i {
                    for a in 0..n_v {
                        for b in a..n_v {
                            let shift = eps_v[a] + eps_v[b] - eps_i[i];
                            if a == b {
                                for t in 0..n_a {
                                    vp[t] = ints.iatb[((i * n_v + a) * n_a + t) * n_v + a];
                                }
                                let nrm = quad_form(&n1h, &vp, n_a);
                                let h = quad_form(&h1h, &vp, n_a);
                                e += sc_energy(nrm, h, shift);
                            } else {
                                for t in 0..n_a {
                                    let g1 = ints.iatb[((i * n_v + a) * n_a + t) * n_v + b];
                                    let g2 = ints.iatb[((i * n_v + b) * n_a + t) * n_v + a];
                                    vp[t] = g1 + g2;
                                    vm[t] = g1 - g2;
                                }
                                let nrm_p = 0.5 * quad_form(&n1h, &vp, n_a);
                                let h_p = 0.5 * quad_form(&h1h, &vp, n_a);
                                e += sc_energy(nrm_p, h_p, shift);
                                let nrm_m = 1.5 * quad_form(&n1h, &vm, n_a);
                                let h_m = 1.5 * quad_form(&h1h, &vm, n_a);
                                e += sc_energy(nrm_m, h_m, shift);
                            }
                        }
                    }
                }
                sub.s_ab_p1 = e;
            }

            // Class 4: S_{ij}^{(-2)} (`ij -> tu`)
            let aa = n_a * n_a;
            if n_i > 0 {
                let mut e = 0.0;
                let mut gs = vec![0.0f64; aa];
                let mut ga = vec![0.0f64; aa];
                let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
                for i in 0..n_i {
                    for j in i..n_i {
                        let shift = -(eps_i[i] + eps_i[j]);
                        if i == j {
                            for t in 0..n_a {
                                for u in 0..n_a {
                                    gs[t * n_a + u] =
                                        ints.itju[((i * n_i + i) * n_a + t) * n_a + u];
                                }
                            }
                            let nrm = quad_form(&n2p_ab, &gs, aa);
                            let h = quad_form(&h2p_ab, &gs, aa);
                            e += sc_energy(nrm, h, shift);
                        } else {
                            for t in 0..n_a {
                                for u in 0..n_a {
                                    let g1 = ints.itju[((i * n_i + j) * n_a + t) * n_a + u];
                                    let g2 = ints.itju[((i * n_i + j) * n_a + u) * n_a + t];
                                    gs[t * n_a + u] = inv_sqrt2 * (g1 + g2);
                                    ga[t * n_a + u] = inv_sqrt2 * (g1 - g2);
                                }
                            }
                            let nrm_s = quad_form(&n2p_ab, &gs, aa);
                            let h_s = quad_form(&h2p_ab, &gs, aa);
                            e += sc_energy(nrm_s, h_s, shift);
                            // Triplet combines T0 (ab antisym) + T+ + T- (same-spin)
                            let nrm_t =
                                quad_form(&n2p_ab, &ga, aa) + quad_form(&n2p_ss, &ga, aa);
                            let h_t = quad_form(&h2p_ab, &ga, aa) + quad_form(&h2p_ss, &ga, aa);
                            e += sc_energy(nrm_t, h_t, shift);
                        }
                    }
                }
                sub.s_ij_m2 = e;
            }

            // Class 5: S_{ab}^{(+2)} (`tu -> ab`)
            if n_v > 0 {
                let mut e = 0.0;
                let mut gs = vec![0.0f64; aa];
                let mut ga = vec![0.0f64; aa];
                let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
                for a in 0..n_v {
                    for b in a..n_v {
                        let shift = eps_v[a] + eps_v[b];
                        if a == b {
                            for t in 0..n_a {
                                for u in 0..n_a {
                                    gs[t * n_a + u] =
                                        ints.taub[((a * n_v + a) * n_a + t) * n_a + u];
                                }
                            }
                            let nrm = quad_form(&n2h_ab, &gs, aa);
                            let h = quad_form(&h2h_ab, &gs, aa);
                            e += sc_energy(nrm, h, shift);
                        } else {
                            for t in 0..n_a {
                                for u in 0..n_a {
                                    let g1 = ints.taub[((a * n_v + b) * n_a + t) * n_a + u];
                                    let g2 = ints.taub[((a * n_v + b) * n_a + u) * n_a + t];
                                    gs[t * n_a + u] = inv_sqrt2 * (g1 + g2);
                                    ga[t * n_a + u] = inv_sqrt2 * (g1 - g2);
                                }
                            }
                            let nrm_s = quad_form(&n2h_ab, &gs, aa);
                            let h_s = quad_form(&h2h_ab, &gs, aa);
                            e += sc_energy(nrm_s, h_s, shift);
                            let nrm_t =
                                quad_form(&n2h_ab, &ga, aa) + quad_form(&n2h_ss, &ga, aa);
                            let h_t = quad_form(&h2h_ab, &ga, aa) + quad_form(&h2h_ss, &ga, aa);
                            e += sc_energy(nrm_t, h_t, shift);
                        }
                    }
                }
                sub.s_ab_p2 = e;
            }

            // Precompute E_{uv} |Ψ_0> once for S_i^{(+1)}, S_a^{(-1)}, and S_{ia}^{(0)}
            let mut e_uv_c0: Vec<Vec<f64>> = Vec::with_capacity(aa);
            let mut ea_uv_c0: Vec<Vec<f64>> = Vec::with_capacity(aa);
            let mut eb_uv_c0: Vec<Vec<f64>> = Vec::with_capacity(aa);
            for u in 0..n_a {
                for v in 0..n_a {
                    let mut va = vec![0.0f64; sp0.n_det];
                    let mut vb = vec![0.0f64; sp0.n_det];
                    apply_e_pq_spin(sp0, c0, u, v, true, &mut va);
                    apply_e_pq_spin(sp0, c0, u, v, false, &mut vb);
                    let mut tot = vec![0.0f64; sp0.n_det];
                    for k in 0..sp0.n_det {
                        tot[k] = va[k] + vb[k];
                    }
                    e_uv_c0.push(tot);
                    ea_uv_c0.push(va);
                    eb_uv_c0.push(vb);
                }
            }
            let mut sf_ab_c0: Vec<Vec<f64>> = if let Some(ref sp_f) = sp_sf_ab {
                let mut vs = Vec::with_capacity(aa);
                for u in 0..n_a {
                    for t in 0..n_a {
                        let mut v = vec![0.0f64; sp_f.n_det];
                        apply_spin_flip(sp0, c0, u, t, true, 1.0, sp_f, &mut v);
                        vs.push(v);
                    }
                }
                vs
            } else {
                Vec::new()
            };
            let sf_ba_c0: Vec<Vec<f64>> = if let Some(ref sp_f) = sp_sf_ba {
                let mut vs = Vec::with_capacity(aa);
                for u in 0..n_a {
                    for t in 0..n_a {
                        let mut v = vec![0.0f64; sp_f.n_det];
                        apply_spin_flip(sp0, c0, u, t, false, 1.0, sp_f, &mut v);
                        vs.push(v);
                    }
                }
                vs
            } else {
                Vec::new()
            };
            if sp0.n_alpha == sp0.n_beta && !sf_ab_c0.is_empty() {
                // Keep immutable borrow happy
                let _ = sf_ab_c0.len();
            }

            // Class 6: S_{ia}^{(0)} (`i -> a, u -> v`)
            if n_i > 0 && n_v > 0 {
                let sol0_ref = sol0.as_ref().unwrap();
                let is_ms0 = sp0.n_alpha == sp0.n_beta;
                let e_ia: f64 = (0..n_i)
                    .into_par_iter()
                    .map(|i| {
                        let mut acc = 0.0;
                        let mut phi_aa = vec![0.0f64; sp0.n_det];
                        let mut phi_bb = vec![0.0f64; sp0.n_det];
                        let mut h_tmp = vec![0.0f64; sp0.n_det];
                        let mut phi_ab = sp_sf_ab
                            .as_ref()
                            .map(|s| vec![0.0f64; s.n_det])
                            .unwrap_or_default();
                        let mut h_ab = sp_sf_ab
                            .as_ref()
                            .map(|s| vec![0.0f64; s.n_det])
                            .unwrap_or_default();
                        let mut phi_ba = sp_sf_ba
                            .as_ref()
                            .map(|s| vec![0.0f64; s.n_det])
                            .unwrap_or_default();
                        let mut h_ba = sp_sf_ba
                            .as_ref()
                            .map(|s| vec![0.0f64; s.n_det])
                            .unwrap_or_default();
                        for a in 0..n_v {
                            let ia_idx = i * n_v + a;
                            let f_ai = f_inact.get(cas.n_inact + n_a + a, n_fc + i);
                            let shift = eps_v[a] - eps_i[i];
                            phi_aa.fill(0.0);
                            for k in 0..sp0.n_det {
                                phi_aa[k] = f_ai * c0[k];
                            }
                            if !is_ms0 {
                                phi_bb.copy_from_slice(&phi_aa);
                            }
                            for t in 0..n_a {
                                for u in 0..n_a {
                                    let j_val = ints.aitu[(ia_idx * n_a + t) * n_a + u];
                                    let k_val = ints.atiu[(ia_idx * n_a + t) * n_a + u];
                                    let e_tu = &e_uv_c0[t * n_a + u];
                                    let ea_ut = &ea_uv_c0[u * n_a + t];
                                    if j_val != 0.0 {
                                        for k in 0..sp0.n_det {
                                            phi_aa[k] += j_val * e_tu[k];
                                        }
                                    }
                                    if k_val != 0.0 {
                                        for k in 0..sp0.n_det {
                                            phi_aa[k] -= k_val * ea_ut[k];
                                        }
                                    }
                                    if !is_ms0 {
                                        let eb_ut = &eb_uv_c0[u * n_a + t];
                                        if j_val != 0.0 {
                                            for k in 0..sp0.n_det {
                                                phi_bb[k] += j_val * e_tu[k];
                                            }
                                        }
                                        if k_val != 0.0 {
                                            for k in 0..sp0.n_det {
                                                phi_bb[k] -= k_val * eb_ut[k];
                                            }
                                        }
                                    }
                                }
                            }
                            sol0_ref.sigma_vector(&phi_aa, &mut h_tmp);
                            let mut nrm = dot(&phi_aa, &phi_aa);
                            let mut h_val = dot(&phi_aa, &h_tmp) - e0_act * nrm;
                            if is_ms0 {
                                nrm *= 2.0;
                                h_val *= 2.0;
                            } else {
                                sol0_ref.sigma_vector(&phi_bb, &mut h_tmp);
                                let nb = dot(&phi_bb, &phi_bb);
                                nrm += nb;
                                h_val += dot(&phi_bb, &h_tmp) - e0_act * nb;
                            }
                            if let (Some(ref sol_f), false) = (&sol_sf_ab, sf_ab_c0.is_empty()) {
                                phi_ab.fill(0.0);
                                for t in 0..n_a {
                                    for u in 0..n_a {
                                        let k_val = ints.atiu[(ia_idx * n_a + t) * n_a + u];
                                        if k_val == 0.0 {
                                            continue;
                                        }
                                        let src = &sf_ab_c0[u * n_a + t];
                                        for k in 0..phi_ab.len() {
                                            phi_ab[k] -= k_val * src[k];
                                        }
                                    }
                                }
                                sol_f.sigma_vector(&phi_ab, &mut h_ab);
                                let nab = dot(&phi_ab, &phi_ab);
                                let hab = dot(&phi_ab, &h_ab) - e0_act * nab;
                                if is_ms0 {
                                    nrm += 2.0 * nab;
                                    h_val += 2.0 * hab;
                                } else {
                                    nrm += nab;
                                    h_val += hab;
                                }
                            }
                            if let Some(ref sol_f) = sol_sf_ba {
                                phi_ba.fill(0.0);
                                for t in 0..n_a {
                                    for u in 0..n_a {
                                        let k_val = ints.atiu[(ia_idx * n_a + t) * n_a + u];
                                        if k_val == 0.0 {
                                            continue;
                                        }
                                        let src = &sf_ba_c0[u * n_a + t];
                                        for k in 0..phi_ba.len() {
                                            phi_ba[k] -= k_val * src[k];
                                        }
                                    }
                                }
                                sol_f.sigma_vector(&phi_ba, &mut h_ba);
                                let nba = dot(&phi_ba, &phi_ba);
                                nrm += nba;
                                h_val += dot(&phi_ba, &h_ba) - e0_act * nba;
                            }
                            acc += sc_energy(nrm, h_val, shift);
                        }
                        acc
                    })
                    .sum();
                sub.s_ia_0 = e_ia;
            }
            let _ = &mut sf_ab_c0;

            // Class 7: S_i^{(+1)} (`i -> t, u -> v`)
            if n_i > 0 {
                let is_ms0 = sp0.n_alpha == sp0.n_beta;
                let mut e_ip = 0.0;
                for i in 0..n_i {
                    let shift = -eps_i[i];
                    let mut nrm = 0.0;
                    let mut h_val = 0.0;
                    if let (Some(ref sp_p), Some(ref sol_p)) = (&sp_pa, &sol_pa) {
                        let mut phi = vec![0.0f64; sp_p.n_det];
                        for t in 0..n_a {
                            let f_ti = f_inact.get(cas.n_inact + t, n_fc + i);
                            apply_create_alpha(sp0, c0, t, f_ti, sp_p, &mut phi);
                            for u in 0..n_a {
                                for v in 0..n_a {
                                    let g = ints.tiuv[((i * n_a + t) * n_a + u) * n_a + v];
                                    if g != 0.0 {
                                        apply_create_alpha(
                                            sp0,
                                            &e_uv_c0[u * n_a + v],
                                            t,
                                            g,
                                            sp_p,
                                            &mut phi,
                                        );
                                    }
                                }
                            }
                        }
                        let mut hphi = vec![0.0f64; sp_p.n_det];
                        sol_p.sigma_vector(&phi, &mut hphi);
                        let na = dot(&phi, &phi);
                        let ha = dot(&phi, &hphi) - e0_act * na;
                        if is_ms0 {
                            nrm += 2.0 * na;
                            h_val += 2.0 * ha;
                        } else {
                            nrm += na;
                            h_val += ha;
                        }
                    }
                    if let (Some(ref sp_p), Some(ref sol_p)) = (&sp_pb, &sol_pb) {
                        let mut phi = vec![0.0f64; sp_p.n_det];
                        for t in 0..n_a {
                            let f_ti = f_inact.get(cas.n_inact + t, n_fc + i);
                            apply_create_beta(sp0, c0, t, f_ti, sp_p, &mut phi);
                            for u in 0..n_a {
                                for v in 0..n_a {
                                    let g = ints.tiuv[((i * n_a + t) * n_a + u) * n_a + v];
                                    if g != 0.0 {
                                        apply_create_beta(
                                            sp0,
                                            &e_uv_c0[u * n_a + v],
                                            t,
                                            g,
                                            sp_p,
                                            &mut phi,
                                        );
                                    }
                                }
                            }
                        }
                        let mut hphi = vec![0.0f64; sp_p.n_det];
                        sol_p.sigma_vector(&phi, &mut hphi);
                        let nb = dot(&phi, &phi);
                        nrm += nb;
                        h_val += dot(&phi, &hphi) - e0_act * nb;
                    }
                    e_ip += sc_energy(nrm, h_val, shift);
                }
                sub.s_i_p1 = e_ip;
            }

            // Class 8: S_a^{(-1)} (`t -> a, u -> v`)
            if n_v > 0 {
                let is_ms0 = sp0.n_alpha == sp0.n_beta;
                let e_am: f64 = (0..n_v)
                    .into_par_iter()
                    .map(|a| {
                        let shift = eps_v[a];
                        let mut nrm = 0.0;
                        let mut h_val = 0.0;
                        if let (Some(ref sp_m), Some(ref sol_m)) = (&sp_ma, &sol_ma) {
                            let mut phi = vec![0.0f64; sp_m.n_det];
                            let mut tmp = vec![0.0f64; sp_m.n_det];
                            let mut a_t = vec![0.0f64; sp_m.n_det];
                            for t in 0..n_a {
                                let f_at = f_inact.get(cas.n_inact + n_a + a, cas.n_inact + t);
                                a_t.fill(0.0);
                                apply_annihilate_alpha(sp0, c0, t, 1.0, sp_m, &mut a_t);
                                for k in 0..sp_m.n_det {
                                    phi[k] += f_at * a_t[k];
                                }
                                // Apply sum_{u,v} (at|uv) E_{uv} (a_{t,alpha} |Ψ_0>)
                                for u in 0..n_a {
                                    for v in 0..n_a {
                                        let g = ints.atuv[((a * n_a + t) * n_a + u) * n_a + v];
                                        if g == 0.0 {
                                            continue;
                                        }
                                        tmp.fill(0.0);
                                        apply_e_pq(sp_m, &a_t, u, v, &mut tmp);
                                        for k in 0..sp_m.n_det {
                                            phi[k] += g * tmp[k];
                                        }
                                    }
                                }
                            }
                            let mut hphi = vec![0.0f64; sp_m.n_det];
                            sol_m.sigma_vector(&phi, &mut hphi);
                            let na = dot(&phi, &phi);
                            let ha = dot(&phi, &hphi) - e0_act * na;
                            if is_ms0 {
                                nrm += 2.0 * na;
                                h_val += 2.0 * ha;
                            } else {
                                nrm += na;
                                h_val += ha;
                            }
                        }
                        if let (Some(ref sp_m), Some(ref sol_m)) = (&sp_mb, &sol_mb) {
                            let mut phi = vec![0.0f64; sp_m.n_det];
                            let mut tmp = vec![0.0f64; sp_m.n_det];
                            let mut a_t = vec![0.0f64; sp_m.n_det];
                            for t in 0..n_a {
                                let f_at = f_inact.get(cas.n_inact + n_a + a, cas.n_inact + t);
                                a_t.fill(0.0);
                                apply_annihilate_beta(sp0, c0, t, 1.0, sp_m, &mut a_t);
                                for k in 0..sp_m.n_det {
                                    phi[k] += f_at * a_t[k];
                                }
                                for u in 0..n_a {
                                    for v in 0..n_a {
                                        let g = ints.atuv[((a * n_a + t) * n_a + u) * n_a + v];
                                        if g == 0.0 {
                                            continue;
                                        }
                                        tmp.fill(0.0);
                                        apply_e_pq(sp_m, &a_t, u, v, &mut tmp);
                                        for k in 0..sp_m.n_det {
                                            phi[k] += g * tmp[k];
                                        }
                                    }
                                }
                            }
                            let mut hphi = vec![0.0f64; sp_m.n_det];
                            sol_m.sigma_vector(&phi, &mut hphi);
                            let nb = dot(&phi, &phi);
                            nrm += nb;
                            h_val += dot(&phi, &hphi) - e0_act * nb;
                        }
                        sc_energy(nrm, h_val, shift)
                    })
                    .sum();
                sub.s_a_m1 = e_am;
            }
        }

        let e_pt2 = sub.total();
        let e_total = e_cas + e_pt2;
        if st_idx == 0 {
            e_tot_gs = e_total;
        }
        let exc_ev = (e_total - e_tot_gs) * 27.211386245988;
        state_results.push(Nevpt2StateResult {
            state_index: st_idx,
            e_cas,
            e_pt2,
            e_total,
            s_squared: root.s_squared,
            excitation_ev: exc_ev,
            subspaces: sub,
        });
    }

    let (gk, gfb) = eng.telemetry();
    Ok(Nevpt2Result {
        frozen_core,
        n_core_frozen: n_fc,
        n_inact_corr: n_i,
        use_ri: cas.use_ri,
        aux_basis_name: eng.aux_basis_name,
        n_aux_eff: eng.n_aux_eff,
        states: state_results,
        gpu_kernel_invocations: gk,
        gpu_fallback_invocations: gfb,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::casscf::{run_casscf, CasscfOptions};
    use crate::mp2::ri_rmp2;
    use calchem_model::{Atom, ScfOptions};
    use calchem_tensor::Matrix2D;

    #[test]
    fn test_sc_nevpt2_reduces_to_ri_mp2_for_cas00_and_cas21() {
        let mol = Molecule {
            atoms: vec![
                Atom::from_angstrom("O", [0.0, 0.0, 0.0]).unwrap(),
                Atom::from_angstrom("H", [0.0, 0.757, 0.587]).unwrap(),
                Atom::from_angstrom("H", [0.0, -0.757, 0.587]).unwrap(),
            ],
            charge: 0,
            multiplicity: 1,
        };
        let basis = BasisSet::from_name("def2-svp", &mol).unwrap();
        let scf_opts = ScfOptions {
            spherical: true,
            max_iter: 100,
            conv_energy: 1e-12,
            conv_density: 1e-10,
            ..Default::default()
        };
        let wfn = crate::rhf(&mol, &basis, &scf_opts).unwrap();
        let stride = wfn.mo_row_stride().unwrap_or(wfn.n_ao);
        let mut c0 = Matrix2D::zeros(wfn.n_ao, wfn.n_mo);
        for mu in 0..wfn.n_ao {
            for i in 0..wfn.n_mo {
                c0.set(mu, i, wfn.mo_coefficients[mu * stride + i]);
            }
        }
        let n_occ = wfn.mo_occupations.iter().filter(|&&o| o > 0.5).count();
        let mp2_res = ri_rmp2(&mol, &basis, &c0, &wfn.mo_energies, n_occ, true, false).unwrap();

        // CAS(0,0) RI SC-NEVPT2 must equal RI-MP2 evaluated on identical canonical orbitals (< 1e-11 Eh)
        let cas0 = run_casscf(
            &mol,
            &basis,
            &c0,
            10,
            &CasscfOptions {
                n_act_elec: 0,
                n_act_orb: 0,
                use_ri: true,
                heartbeat: false,
                ..Default::default()
            },
        )
        .unwrap();
        let nev0 = run_sc_nevpt2(&mol, &basis, &cas0, true, false).unwrap();
        let mp2_cas0 = ri_rmp2(&mol, &basis, &cas0.mo_coeffs, &cas0.mo_energies, n_occ, true, false).unwrap();
        assert!(
            (nev0.states[0].e_pt2 - mp2_cas0.e_mp2).abs() < 1e-8,
            "CAS(0,0) SC-NEVPT2 ({}) vs RI-MP2(same MOs) ({}) diff = {:e}",
            nev0.states[0].e_pt2,
            mp2_cas0.e_mp2,
            (nev0.states[0].e_pt2 - mp2_cas0.e_mp2).abs()
        );
        // Also check vs exact-RHF RI-MP2 (note small def2-SVP-RIFIT fitting delta on F^I)
        assert!(
            (nev0.states[0].e_pt2 - mp2_res.e_mp2).abs() < 5e-5,
            "CAS(0,0) SC-NEVPT2 ({}) vs RI-MP2(exact RHF) ({}) diff = {:e}",
            nev0.states[0].e_pt2,
            mp2_res.e_mp2,
            (nev0.states[0].e_pt2 - mp2_res.e_mp2).abs()
        );

        // CAS(2,1) SC-NEVPT2 (Dyall H^D): only S_r^(0), S_ab^(+1), S_ab^(+2) are nonzero;
        // S_ab^(+2) has the exact Dyall denominator (eps_a + eps_b - 2*eps_0 + (00|00)).
        let cas1 = run_casscf(
            &mol,
            &basis,
            &c0,
            10,
            &CasscfOptions {
                n_act_elec: 2,
                n_act_orb: 1,
                use_ri: true,
                heartbeat: false,
                ..Default::default()
            },
        )
        .unwrap();
        let nev1 = run_sc_nevpt2(&mol, &basis, &cas1, true, false).unwrap();
        let s1 = &nev1.states[0].subspaces;
        assert!(s1.s_ij_m1.abs() < 1e-13);
        assert!(s1.s_ij_m2.abs() < 1e-13);
        assert!(s1.s_ia_0.abs() < 1e-12);
        assert!(s1.s_i_p1.abs() < 1e-12);
        assert!(s1.s_a_m1.abs() < 1e-12);
        assert!(s1.s_r_0 < -0.05 && s1.s_ab_p1 < -0.05 && s1.s_ab_p2 < -0.01);
        // Verify CAS(2,1) Exact 4c matches ORCA 6.1.1 H2O/def2-SVP NORI SC-NEVPT2 (-0.19861006 Eh)
        let cas1_ex = run_casscf(
            &mol,
            &basis,
            &c0,
            10,
            &CasscfOptions {
                n_act_elec: 2,
                n_act_orb: 1,
                use_ri: false,
                heartbeat: false,
                ..Default::default()
            },
        )
        .unwrap();
        let nev1_ex = run_sc_nevpt2(&mol, &basis, &cas1_ex, true, false).unwrap();
        assert!(
            (nev1_ex.states[0].e_pt2 - (-0.19861005739885)).abs() < 1e-6,
            "CAS(2,1) Exact SC-NEVPT2 ({:.10}) vs ORCA 6.1.1 (-0.1986100574) diff={:e}",
            nev1_ex.states[0].e_pt2,
            (nev1_ex.states[0].e_pt2 - (-0.19861005739885)).abs()
        );
    }

    #[test]
    fn test_casscf_and_sc_nevpt2_size_consistency_h2_dimer_100a() {
        let ang_to_bohr = 1.8897261246257702;
        let r_h = 0.74 * ang_to_bohr;
        let d_sep = 100.0 * ang_to_bohr;

        let mol1 = Molecule {
            atoms: vec![
                Atom::from_bohr("H", [0.0, 0.0, 0.0]).unwrap(),
                Atom::from_bohr("H", [0.0, 0.0, r_h]).unwrap(),
            ],
            charge: 0,
            multiplicity: 1,
        };
        let mol2 = Molecule {
            atoms: vec![
                Atom::from_bohr("H", [0.0, 0.0, 0.0]).unwrap(),
                Atom::from_bohr("H", [0.0, 0.0, r_h]).unwrap(),
                Atom::from_bohr("H", [d_sep, 0.0, 0.0]).unwrap(),
                Atom::from_bohr("H", [d_sep, 0.0, r_h]).unwrap(),
            ],
            charge: 0,
            multiplicity: 1,
        };
        let b1 = BasisSet::from_name("def2-svp", &mol1).unwrap();
        let b2 = BasisSet::from_name("def2-svp", &mol2).unwrap();
        let scf_opts = ScfOptions {
            spherical: true,
            max_iter: 100,
            conv_energy: 1e-12,
            conv_density: 1e-10,
            ..Default::default()
        };
        let w1 = crate::rhf(&mol1, &b1, &scf_opts).unwrap();
        let w2 = crate::rhf(&mol2, &b2, &scf_opts).unwrap();
        let extract_c = |w: &calchem_model::ScfWavefunction| {
            let st = w.mo_row_stride().unwrap_or(w.n_ao);
            let mut c = Matrix2D::zeros(w.n_ao, w.n_mo);
            for mu in 0..w.n_ao {
                for i in 0..w.n_mo {
                    c.set(mu, i, w.mo_coefficients[mu * st + i]);
                }
            }
            c
        };
        let c1 = extract_c(&w1);
        let c2 = extract_c(&w2);

        let cas1 = run_casscf(
            &mol1,
            &b1,
            &c1,
            2,
            &CasscfOptions {
                n_act_elec: 2,
                n_act_orb: 2,
                conv_energy: 1e-11,
                conv_grad: 1e-8,
                heartbeat: false,
                ..Default::default()
            },
        )
        .unwrap();
        let cas2 = run_casscf(
            &mol2,
            &b2,
            &c2,
            4,
            &CasscfOptions {
                n_act_elec: 4,
                n_act_orb: 4,
                conv_energy: 1e-11,
                conv_grad: 1e-8,
                heartbeat: false,
                ..Default::default()
            },
        )
        .unwrap();
        let sc_cas_err = (cas2.e_sa - 2.0 * cas1.e_sa).abs();
        assert!(
            sc_cas_err < 1e-7,
            "CASSCF size-consistency err = {sc_cas_err:e}"
        );

        let nev1 = run_sc_nevpt2(&mol1, &b1, &cas1, false, false).unwrap();
        let nev2 = run_sc_nevpt2(&mol2, &b2, &cas2, false, false).unwrap();
        let sc_nev_err = (nev2.states[0].e_total - 2.0 * nev1.states[0].e_total).abs();
        assert!(
            sc_nev_err < 1e-7,
            "SC-NEVPT2 size-consistency err = {sc_nev_err:e} (E1={}, E2={})",
            nev1.states[0].e_total,
            nev2.states[0].e_total
        );
    }
}
