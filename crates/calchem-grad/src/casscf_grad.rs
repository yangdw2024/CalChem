//! Exact analytical nuclear gradients for single-state `CASSCF` and state-averaged
//! `SA-CASSCF` (with full coupled-perturbed MCSCF / CP-MCSCF Z-vector response).
//!
//! Features:
//! - Single-state `CASSCF` (`n_states == 1`): direct stationary-point evaluation with zero Z-vector
//! - Equal-weight `SA-CASSCF` (`n_states > 1`, arbitrary `--root <k>`): exact coupled orbital +
//!   Q-space CI Lagrange multipliers solved via restarted preconditioned GMRES(30), strictly
//!   free of singular `1/(E_J - E_L)` state-gap denominators even right at conical intersections
//! - Both Exact 4-center shell-quartet derivatives and RI density-fitting 3c/2c derivatives
//!   (GPU `cuBLAS` accelerated via `matmul_nn_maybe_gpu` / `matmul_nt_maybe_gpu`)
//! - Automatic `SFX2C-1e` scalar relativistic 1e nuclear gradient support when
//!   `cas_res.relativistic == RelativisticMode::Sfx2c1e`
//!
//! References:
//! - P. Celani & H.-J. Werner, *J. Chem. Phys.* **2003**, *119*, 5044.
//! - B. H. Lengsfield & D. R. Yarkony, *Adv. Chem. Phys.* **1992**, *82*, 1.
//! - T. Helgaker, P. Jørgensen, J. Olsen, *Molecular Electronic-Structure Theory*, §10.8.

use std::sync::atomic::{AtomicUsize, Ordering};

use calchem_basis::BasisSet;
use calchem_int::density_fitting::{
    contract_2c_metric_gradient_matrix, contract_3c_gradient_dense,
};
use calchem_model::{CalcError, Molecule, RelativisticMode};
use calchem_scf::fci::{compute_rdm12, compute_rdm12_transition, FciSolver};
use calchem_scf::mp2::{matmul_nn_maybe_gpu, matmul_nt_maybe_gpu};
use calchem_scf::{build_rot_pairs, CasscfResult, MacroIntegrals, MoIntEngine};
use calchem_tensor::{gemm_nn_into, matmul, transpose, Matrix2D};
use rayon::prelude::*;

use crate::derivatives::{
    contract_eri_derivative_quartet_all_centers, contract_one_electron_gradient,
};
use crate::{check_geometry, GradientResult};

/// Configuration for `CASSCF` / `SA-CASSCF` analytical nuclear gradients.
#[derive(Debug, Clone)]
pub struct CasscfGradOptions {
    /// 0-based target CI root (`0` = ground state, `1` = first excited state, ...).
    pub root: usize,
    /// Infinity-norm residual convergence threshold for CP-MCSCF Z-vector GMRES.
    pub z_tol: f64,
    /// Maximum GMRES iterations (across restarts) for CP-MCSCF Z-vector.
    pub z_max_iter: usize,
    /// Enable CUDA GPU `cuBLAS` acceleration on RI transformations & contractions.
    pub use_gpu: bool,
    /// Spin-penalty shift `lambda * (S^2 - S_t(S_t+1))` used to keep the Q-space CI block
    /// well-conditioned when lower-energy intruder spin states exist (e.g., `T1` between `S0`/`S1`).
    pub spin_penalty: f64,
}

impl Default for CasscfGradOptions {
    fn default() -> Self {
        Self {
            root: 0,
            z_tol: 1e-10,
            z_max_iter: 180,
            use_gpu: false,
            spin_penalty: 1.5,
        }
    }
}

/// Result of a `CASSCF` or `SA-CASSCF` analytical nuclear gradient evaluation.
#[derive(Debug, Clone)]
pub struct CasscfGradResult {
    pub gradient: Vec<[f64; 3]>,
    pub root: usize,
    pub state_energy_hartree: f64,
    pub e_sa_hartree: f64,
    pub z_iterations: usize,
    pub z_residual_inf: f64,
    pub gpu_kernel_invocations: usize,
    pub gpu_fallback_invocations: usize,
}

#[inline]
fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

#[inline]
fn norm2(a: &[f64]) -> f64 {
    dot_slice(a, a).sqrt()
}

#[inline]
fn norm_inf(a: &[f64]) -> f64 {
    a.iter().fold(0.0f64, |m, &v| m.max(v.abs()))
}

#[inline]
fn symmetrize_inplace(m: &mut Matrix2D) {
    let n = m.rows;
    debug_assert_eq!(n, m.cols);
    for r in 0..n {
        for c in (r + 1)..n {
            let v = 0.5 * (m.get(r, c) + m.get(c, r));
            m.set(r, c, v);
            m.set(c, r, v);
        }
    }
}

#[inline]
fn slice_cols(c: &Matrix2D, start: usize, count: usize) -> Vec<f64> {
    let n_ao = c.rows;
    let mut out = vec![0.0f64; n_ao * count];
    for mu in 0..n_ao {
        for p in 0..count {
            out[mu * count + p] = c.get(mu, start + p);
        }
    }
    out
}

/// Projects `v` orthogonal to the entire state-averaged CI model space `{c_0, ..., c_{K-1}}`.
fn project_q_space(v: &mut [f64], model_vecs: &[&[f64]]) {
    for &c_l in model_vecs {
        let ov = dot_slice(c_l, v);
        if ov != 0.0 {
            for (vi, &ci) in v.iter_mut().zip(c_l.iter()) {
                *vi -= ov * ci;
            }
        }
    }
}

/// Forms the symmetric state-averaged transition 1-RDM and 2-RDM from projected CI multipliers
/// `c_bar_J`:
///   `d_tr[t, u]       = sum_J w_J ( <c_bar_J | E_{tu} | c_J> + <c_J | E_{tu} | c_bar_J> )`
///   `g_tr[t, u, v, w] = sum_J w_J ( <c_bar_J | e_{tuvw} | c_J> + <c_J | e_{tuvw} | c_bar_J> )`
fn build_symmetric_transition_rdms(
    cas: &CasscfResult,
    c_bars: &[&[f64]],
) -> (Vec<f64>, Vec<f64>) {
    let n_act = cas.n_act;
    let n_a2 = n_act * n_act;
    let n_a4 = n_a2 * n_a2;
    let mut d_tr = vec![0.0f64; n_a2];
    let mut g_tr = vec![0.0f64; n_a4];
    if n_act == 0 {
        return (d_tr, g_tr);
    }
    for (j, (&w_j, r_j)) in cas.weights.iter().zip(cas.ci_roots.iter()).enumerate() {
        let cb = c_bars[j];
        if norm2(cb) < 1e-18 {
            continue;
        }
        let (d_raw, g_raw) = compute_rdm12_transition(&cas.fci_space, cb, &r_j.ci_vec);
        for t in 0..n_act {
            for u in 0..n_act {
                let tu = t * n_act + u;
                let ut = u * n_act + t;
                d_tr[tu] += w_j * (d_raw[tu] + d_raw[ut]);
            }
        }
        // Symmetrize <cb | e_{tuvw} | c> + <c | e_{tuvw} | cb> = g_raw[t,u,v,w] + g_raw[u,t,w,v]
        for t in 0..n_act {
            for u in 0..n_act {
                let tu = t * n_act + u;
                let ut = u * n_act + t;
                for v in 0..n_act {
                    for w in 0..n_act {
                        let vw = v * n_act + w;
                        let wv = w * n_act + v;
                        g_tr[tu * n_a2 + vw] +=
                            w_j * (g_raw[tu * n_a2 + vw] + g_raw[ut * n_a2 + wv]);
                    }
                }
            }
        }
    }
    (d_tr, g_tr)
}

/// Builds `(F^A_tr, Q_tr, F_gen_tr)` in MO basis for a given symmetric transition RDM `(d_tr, g_tr)`
/// without adding the inactive-core `F^I` contribution to inactive columns (`p, i`).
/// Matches `H_oc * c_bar` identically.
#[allow(clippy::too_many_arguments)]
fn build_transition_f_gen(
    mac: &MacroIntegrals,
    eng: &MoIntEngine,
    basis: &BasisSet,
    c: &Matrix2D,
    n_mo: usize,
    n_inact: usize,
    n_act: usize,
    d_tr: &[f64],
    g_tr: &[f64],
) -> Result<(Matrix2D, Vec<f64>, Matrix2D), CalcError> {
    let n_ao = c.rows;
    let ct = transpose(c);
    let mut f_act_tr = Matrix2D::zeros(n_mo, n_mo);
    let mut q_tr = vec![0.0f64; n_mo * n_act];
    let mut f_gen_tr = Matrix2D::zeros(n_mo, n_mo);

    if n_act > 0 {
        // Active transition AO density P^A_tr = C_act * d_tr * C_act^T
        let mut p_act_ao = Matrix2D::zeros(n_ao, n_ao);
        for mu in 0..n_ao {
            for nu in 0..=mu {
                let mut s = 0.0;
                for t in 0..n_act {
                    let c_mt = c.get(mu, n_inact + t);
                    for u in 0..n_act {
                        s += d_tr[t * n_act + u] * c_mt * c.get(nu, n_inact + u);
                    }
                }
                p_act_ao.set(mu, nu, s);
                p_act_ao.set(nu, mu, s);
            }
        }
        let g_act_ao = eng.build_g_ao(basis, &p_act_ao.data)?;
        f_act_tr = matmul(&matmul(&ct, &g_act_ao), c);

        // Q_tr[p, t] = sum_{u,v,w} g_tr[t, u, v, w] * (p, u | v, w)
        let mm = n_mo * n_mo;
        let n_a2 = n_act * n_act;
        let mut j_vw_pu = vec![0.0f64; n_a2 * n_mo * n_act];
        for vw in 0..n_a2 {
            let src_vw = &mac.j_act[vw * mm..(vw + 1) * mm];
            let dst_vw = &mut j_vw_pu[vw * (n_mo * n_act)..(vw + 1) * (n_mo * n_act)];
            for p in 0..n_mo {
                for u in 0..n_act {
                    dst_vw[p * n_act + u] = src_vw[p * n_mo + (n_inact + u)];
                }
            }
        }
        let mut g_tu_pu = vec![0.0f64; n_a2 * n_mo * n_act];
        gemm_nn_into(n_a2, n_mo * n_act, n_a2, g_tr, &j_vw_pu, &mut g_tu_pu);
        for t in 0..n_act {
            for u in 0..n_act {
                let row = &g_tu_pu[(t * n_act + u) * (n_mo * n_act)
                    ..(t * n_act + u + 1) * (n_mo * n_act)];
                for p in 0..n_mo {
                    q_tr[p * n_act + t] += row[p * n_act + u];
                }
            }
        }
    }

    // F_gen_tr: NO core F^I contribution on inactive columns (orthogonal to c_J!)
    for p in 0..n_mo {
        for i in 0..n_inact {
            f_gen_tr.set(p, i, 2.0 * f_act_tr.get(p, i));
        }
        for t in 0..n_act {
            let mut s = q_tr[p * n_act + t];
            for u in 0..n_act {
                s += mac.f_inact.get(p, n_inact + u) * d_tr[u * n_act + t];
            }
            f_gen_tr.set(p, n_inact + t, s);
        }
    }
    Ok((f_act_tr, q_tr, f_gen_tr))
}

/// Computes the exact one-index transformed active-space integrals `(h1_tilde, eri_tilde)`
/// for a skew-symmetric orbital rotation matrix `kappa` (`n_mo x n_mo`), reusing `df_inact`
/// from `MacroIntegrals::eval_df_inact_and_df_gen`.
fn build_one_index_active_ints(
    mac: &MacroIntegrals,
    df_inact: &[f64],
    n_mo: usize,
    n_inact: usize,
    n_act: usize,
    kappa: &Matrix2D,
) -> (Vec<f64>, Vec<f64>) {
    let n_a2 = n_act * n_act;
    let n_a4 = n_a2 * n_a2;
    let mut h1_tilde = vec![0.0f64; n_a2];
    for t in 0..n_act {
        for u in 0..n_act {
            h1_tilde[t * n_act + u] = df_inact[(n_inact + t) * n_mo + (n_inact + u)];
        }
    }

    let mut eri_tilde = vec![0.0f64; n_a4];
    if n_act == 0 {
        return (h1_tilde, eri_tilde);
    }
    let mm = n_mo * n_mo;
    // half_t[t, u, v, w] = sum_m kappa[m, t] * (m, u | v, w)
    //                    = sum_m kappa[m, t] * j_act[(vw), (m, u)]
    let mut k_col = vec![0.0f64; n_mo * n_act];
    for m in 0..n_mo {
        for t in 0..n_act {
            k_col[m * n_act + t] = kappa.get(m, n_inact + t);
        }
    }
    let mut k_col_t = vec![0.0f64; n_act * n_mo];
    for m in 0..n_mo {
        for t in 0..n_act {
            k_col_t[t * n_mo + m] = k_col[m * n_act + t];
        }
    }
    let mut half_t = vec![0.0f64; n_a4];
    for vw in 0..n_a2 {
        let j_slice = &mac.j_act[vw * mm..(vw + 1) * mm];
        // j_act_ma[m, u] = j_slice[m * n_mo + (n_inact + u)]
        let mut j_ma = vec![0.0f64; n_mo * n_act];
        for m in 0..n_mo {
            for u in 0..n_act {
                j_ma[m * n_act + u] = j_slice[m * n_mo + (n_inact + u)];
            }
        }
        // prod[t, u] = sum_m k_col_t[t, m] * j_ma[m, u]
        let mut prod = vec![0.0f64; n_a2];
        gemm_nn_into(n_act, n_act, n_mo, &k_col_t, &j_ma, &mut prod);
        for tu in 0..n_a2 {
            half_t[tu * n_a2 + vw] = prod[tu];
        }
    }
    // Symmetrize all 4 active indices:
    //   g_tilde[t, u, v, w] = half_t[t, u, v, w] + half_t[u, t, v, w]
    //                       + half_t[v, w, t, u] + half_t[w, v, t, u]
    for t in 0..n_act {
        for u in 0..n_act {
            let tu = t * n_act + u;
            let ut = u * n_act + t;
            for v in 0..n_act {
                for w in 0..n_act {
                    let vw = v * n_act + w;
                    let wv = w * n_act + v;
                    eri_tilde[tu * n_a2 + vw] = half_t[tu * n_a2 + vw]
                        + half_t[ut * n_a2 + vw]
                        + half_t[vw * n_a2 + tu]
                        + half_t[wv * n_a2 + tu];
                }
            }
        }
    }
    (h1_tilde, eri_tilde)
}

/// Applies the full coupled CP-MCSCF Hessian operator `A * [kappa_bar; c_bar_0; ...; c_bar_{K-1}]`.
#[allow(clippy::too_many_arguments)]
fn apply_cpmcscf_hessian(
    cas: &CasscfResult,
    mac_sa: &MacroIntegrals,
    eng: &MoIntEngine,
    basis: &BasisSet,
    fci_solver: &FciSolver,
    rot_pairs: &[(usize, usize)],
    model_vecs: &[&[f64]],
    e_ci_roots: &[f64],
    s2_target: f64,
    spin_penalty: f64,
    v: &[f64],
) -> Result<Vec<f64>, CalcError> {
    let n_rot = rot_pairs.len();
    let n_det = cas.fci_space.n_det;
    let n_st = cas.n_states;
    let n_mo = cas.n_mo;
    let n_inact = cas.n_inact;
    let n_act = cas.n_act;

    let x_orb = &v[..n_rot];
    let mut kappa = Matrix2D::zeros(n_mo, n_mo);
    for (&(p, q), &val) in rot_pairs.iter().zip(x_orb.iter()) {
        kappa.set(p, q, val);
        kappa.set(q, p, -val);
    }

    let mut out = vec![0.0f64; v.len()];

    // 1. Orbital-Orbital block: H_oo * x_orb (and save df_inact for H_co!)
    let (df_inact, df_gen) = mac_sa.eval_df_inact_and_df_gen(
        eng,
        n_mo,
        n_inact,
        n_act,
        &cas.rdm1_avg,
        &cas.rdm2_avg,
        &kappa,
    );
    let mut g_full = Matrix2D::zeros(n_mo, n_mo);
    for p in 0..n_mo {
        for q in 0..n_mo {
            g_full.set(p, q, 2.0 * (mac_sa.f_gen.get(p, q) - mac_sa.f_gen.get(q, p)));
        }
    }
    let comm = matmul(&g_full, &kappa);
    let comm2 = matmul(&kappa, &g_full);
    for (idx, &(p, q)) in rot_pairs.iter().enumerate() {
        out[idx] = 2.0 * (df_gen.get(p, q) - df_gen.get(q, p))
            - 0.5 * (comm.get(p, q) - comm2.get(p, q));
    }

    // 2. Projected CI multipliers
    let mut c_bars_owned: Vec<Vec<f64>> = Vec::with_capacity(n_st);
    for j in 0..n_st {
        let mut cb = v[n_rot + j * n_det..n_rot + (j + 1) * n_det].to_vec();
        project_q_space(&mut cb, model_vecs);
        c_bars_owned.push(cb);
    }
    let c_bar_refs: Vec<&[f64]> = c_bars_owned.iter().map(|x| x.as_slice()).collect();

    // 3. Orbital-CI coupling: H_oc * c_bar
    let (d_tr, g_tr) = build_symmetric_transition_rdms(cas, &c_bar_refs);
    if norm2(&d_tr) > 1e-18 || norm2(&g_tr) > 1e-18 {
        let (_fa_tr, _q_tr, f_gen_tr) = build_transition_f_gen(
            mac_sa,
            eng,
            basis,
            &cas.mo_coeffs,
            n_mo,
            n_inact,
            n_act,
            &d_tr,
            &g_tr,
        )?;
        for (idx, &(p, q)) in rot_pairs.iter().enumerate() {
            out[idx] += 2.0 * (f_gen_tr.get(p, q) - f_gen_tr.get(q, p));
        }
    }

    // 4. CI-Orbital coupling: (H_oc)^T * x_orb = 2 * w_J * P_Q (H_tilde(kappa) * c_J)
    let mut h_tilde_solver = if n_rot > 0 && norm2(x_orb) > 1e-18 {
        let (h1_t, eri_t) =
            build_one_index_active_ints(mac_sa, &df_inact, n_mo, n_inact, n_act, &kappa);
        Some(FciSolver::new(cas.fci_space.clone(), h1_t, eri_t)?)
    } else {
        None
    };

    // 5. CI-CI block: 2 * w_J * P_Q (H_CI - E_J + lambda*(S^2 - s2_t)) P_Q c_bar_J
    let mut sigma_buf = vec![0.0f64; n_det];
    let mut s2_buf = vec![0.0f64; n_det];
    for j in 0..n_st {
        let w_j = cas.weights[j];
        let scale = 2.0 * w_j;
        let dst = &mut out[n_rot + j * n_det..n_rot + (j + 1) * n_det];
        if norm2(&c_bars_owned[j]) > 1e-18 {
            fci_solver.sigma_vector(&c_bars_owned[j], &mut sigma_buf);
            if spin_penalty > 0.0 {
                fci_solver.apply_s2(&c_bars_owned[j], &mut s2_buf);
                let e_j = e_ci_roots[j];
                for i in 0..n_det {
                    sigma_buf[i] = sigma_buf[i] - e_j * c_bars_owned[j][i]
                        + spin_penalty * (s2_buf[i] - s2_target * c_bars_owned[j][i]);
                }
            } else {
                let e_j = e_ci_roots[j];
                for i in 0..n_det {
                    sigma_buf[i] -= e_j * c_bars_owned[j][i];
                }
            }
            project_q_space(&mut sigma_buf, model_vecs);
            for i in 0..n_det {
                dst[i] += scale * sigma_buf[i];
            }
        }
        if let Some(ref mut ht) = h_tilde_solver {
            ht.sigma_vector(&cas.ci_roots[j].ci_vec, &mut sigma_buf);
            project_q_space(&mut sigma_buf, model_vecs);
            for i in 0..n_det {
                dst[i] += scale * sigma_buf[i];
            }
        }
    }
    Ok(out)
}

/// Solves the coupled CP-MCSCF Z-vector linear system `A z = b` using left-preconditioned
/// restarted GMRES(30) with exact Q-space projection on all CI blocks.
#[allow(clippy::too_many_arguments)]
fn solve_cpmcscf_gmres(
    cas: &CasscfResult,
    mac_sa: &MacroIntegrals,
    eng: &MoIntEngine,
    basis: &BasisSet,
    fci_solver: &FciSolver,
    rot_pairs: &[(usize, usize)],
    model_vecs: &[&[f64]],
    e_ci_roots: &[f64],
    s2_target: f64,
    spin_penalty: f64,
    rhs: &[f64],
    precond_inv: &[f64],
    tol: f64,
    max_iter: usize,
) -> Result<(Vec<f64>, usize, f64), CalcError> {
    let n = rhs.len();
    let n_rot = rot_pairs.len();
    let n_det = cas.fci_space.n_det;
    let n_st = cas.n_states;
    let mut x = vec![0.0f64; n];

    let apply_precond = |r: &[f64]| -> Vec<f64> {
        let mut z: Vec<f64> = r.iter().zip(precond_inv.iter()).map(|(&a, &b)| a * b).collect();
        for j in 0..n_st {
            project_q_space(
                &mut z[n_rot + j * n_det..n_rot + (j + 1) * n_det],
                model_vecs,
            );
        }
        z
    };

    let mut total_iters = 0usize;
    let restart = 30usize.min(n.max(1));
    let mut res_inf = norm_inf(rhs);
    if res_inf <= tol {
        return Ok((x, 0, res_inf));
    }

    while total_iters < max_iter {
        let ax = if total_iters == 0 {
            vec![0.0f64; n]
        } else {
            apply_cpmcscf_hessian(
                cas,
                mac_sa,
                eng,
                basis,
                fci_solver,
                rot_pairs,
                model_vecs,
                e_ci_roots,
                s2_target,
                spin_penalty,
                &x,
            )?
        };
        let mut r: Vec<f64> = rhs.iter().zip(ax.iter()).map(|(&bi, &ai)| bi - ai).collect();
        for j in 0..n_st {
            project_q_space(
                &mut r[n_rot + j * n_det..n_rot + (j + 1) * n_det],
                model_vecs,
            );
        }
        res_inf = norm_inf(&r);
        if res_inf <= tol {
            return Ok((x, total_iters, res_inf));
        }
        let z0 = apply_precond(&r);
        let beta = norm2(&z0);
        if !beta.is_finite() || beta < 1e-18 {
            return Ok((x, total_iters, res_inf));
        }

        let m_max = restart.min(max_iter - total_iters);
        let mut v_basis: Vec<Vec<f64>> = Vec::with_capacity(m_max + 1);
        v_basis.push(z0.iter().map(|&val| val / beta).collect());
        let mut h = vec![vec![0.0f64; m_max]; m_max + 1];
        let mut cs = vec![0.0f64; m_max];
        let mut sn = vec![0.0f64; m_max];
        let mut g = vec![0.0f64; m_max + 1];
        g[0] = beta;
        let mut k_done = 0usize;

        for k in 0..m_max {
            total_iters += 1;
            k_done = k + 1;
            let av = apply_cpmcscf_hessian(
                cas,
                mac_sa,
                eng,
                basis,
                fci_solver,
                rot_pairs,
                model_vecs,
                e_ci_roots,
                s2_target,
                spin_penalty,
                &v_basis[k],
            )?;
            let mut w = apply_precond(&av);
            // Modified Gram-Schmidt (2 passes for tight orthogonality)
            for _pass in 0..2 {
                for j in 0..=k {
                    let proj = dot_slice(&v_basis[j], &w);
                    h[j][k] += proj;
                    for (wi, &vj) in w.iter_mut().zip(v_basis[j].iter()) {
                        *wi -= proj * vj;
                    }
                }
            }
            let h_next = norm2(&w);
            h[k + 1][k] = h_next;
            if h_next > 1e-16 {
                v_basis.push(w.iter().map(|&val| val / h_next).collect());
            } else {
                v_basis.push(vec![0.0; n]);
            }

            // Apply previous Givens rotations
            for i in 0..k {
                let tmp = cs[i] * h[i][k] + sn[i] * h[i + 1][k];
                h[i + 1][k] = -sn[i] * h[i][k] + cs[i] * h[i + 1][k];
                h[i][k] = tmp;
            }
            let denom = h[k][k].hypot(h[k + 1][k]);
            if denom > 0.0 {
                cs[k] = h[k][k] / denom;
                sn[k] = h[k + 1][k] / denom;
            } else {
                cs[k] = 1.0;
                sn[k] = 0.0;
            }
            h[k][k] = cs[k] * h[k][k] + sn[k] * h[k + 1][k];
            h[k + 1][k] = 0.0;
            let g_next = -sn[k] * g[k];
            g[k] *= cs[k];
            g[k + 1] = g_next;

            if g[k + 1].abs() <= tol * 0.5 || h_next < 1e-15 {
                break;
            }
        }

        // Back-substitution for y
        let mut y = vec![0.0f64; k_done];
        for i in (0..k_done).rev() {
            let mut s = g[i];
            for j in (i + 1)..k_done {
                s -= h[i][j] * y[j];
            }
            y[i] = if h[i][i].abs() > 1e-18 {
                s / h[i][i]
            } else {
                0.0
            };
        }
        for j in 0..k_done {
            let yj = y[j];
            for (xi, &vj) in x.iter_mut().zip(v_basis[j].iter()) {
                *xi += yj * vj;
            }
        }
        for j in 0..n_st {
            project_q_space(
                &mut x[n_rot + j * n_det..n_rot + (j + 1) * n_det],
                model_vecs,
            );
        }
    }

    // Final true residual check
    let ax = apply_cpmcscf_hessian(
        cas,
        mac_sa,
        eng,
        basis,
        fci_solver,
        rot_pairs,
        model_vecs,
        e_ci_roots,
        s2_target,
        spin_penalty,
        &x,
    )?;
    let mut r_fin: Vec<f64> = rhs.iter().zip(ax.iter()).map(|(&bi, &ai)| bi - ai).collect();
    for j in 0..n_st {
        project_q_space(
            &mut r_fin[n_rot + j * n_det..n_rot + (j + 1) * n_det],
            model_vecs,
        );
    }
    res_inf = norm_inf(&r_fin);
    Ok((x, total_iters, res_inf))
}

/// Builds AO matrix `C_left * M * C_right^T`, optionally symmetrized.
fn mo_to_ao(c_left: &[f64], n1: usize, c_right: &[f64], n2: usize, m: &[f64], n_ao: usize) -> Matrix2D {
    let mut tmp = vec![0.0f64; n_ao * n2];
    gemm_nn_into(n_ao, n2, n1, c_left, m, &mut tmp);
    let mut c_right_t = vec![0.0f64; n2 * n_ao];
    for mu in 0..n_ao {
        for q in 0..n2 {
            c_right_t[q * n_ao + mu] = c_right[mu * n2 + q];
        }
    }
    let mut out = vec![0.0f64; n_ao * n_ao];
    gemm_nn_into(n_ao, n_ao, n2, &tmp, &c_right_t, &mut out);
    Matrix2D {
        rows: n_ao,
        cols: n_ao,
        data: out,
    }
}

/// Transforms a 4-index active-space tensor `g[t, u, v, w]` (`n_act^4`) into the AO basis
/// `G_ao[mu, nu, rho, sigma] = sum_{tuvw} g[t,u,v,w] c1[mu,t] c2[nu,u] c3[rho,v] c4[sigma,w]`.
fn transform_act4_to_ao(
    g: &[f64],
    c1: &[f64],
    c2: &[f64],
    c3: &[f64],
    c4: &[f64],
    n_act: usize,
    n_ao: usize,
) -> Vec<f64> {
    let n_a2 = n_act * n_act;
    let n_ao2 = n_ao * n_ao;
    let n_ao3 = n_ao2 * n_ao;
    if n_act == 0 {
        return vec![0.0; n_ao2 * n_ao2];
    }
    // Step 1: (t, u, v, w) -> (t, u, v, sig)
    let mut c4_t = vec![0.0f64; n_act * n_ao];
    for sig in 0..n_ao {
        for w in 0..n_act {
            c4_t[w * n_ao + sig] = c4[sig * n_act + w];
        }
    }
    let mut t1 = vec![0.0f64; n_a2 * n_act * n_ao];
    gemm_nn_into(n_a2 * n_act, n_ao, n_act, g, &c4_t, &mut t1);

    // Step 2: (t, u, v, sig) -> (t, u, rho, sig)
    let mut t2 = vec![0.0f64; n_a2 * n_ao2];
    for tu in 0..n_a2 {
        let src = &t1[tu * n_act * n_ao..(tu + 1) * n_act * n_ao];
        let dst = &mut t2[tu * n_ao2..(tu + 1) * n_ao2];
        gemm_nn_into(n_ao, n_ao, n_act, c3, src, dst);
    }
    drop(t1);

    // Step 3: (t, u, rs) -> (t, nu, rs)
    let mut t3 = vec![0.0f64; n_act * n_ao3];
    for t in 0..n_act {
        let src = &t2[t * n_act * n_ao2..(t + 1) * n_act * n_ao2];
        let dst = &mut t3[t * n_ao3..(t + 1) * n_ao3];
        gemm_nn_into(n_ao, n_ao2, n_act, c2, src, dst);
    }
    drop(t2);

    // Step 4: (t, nrs) -> (mu, nrs)
    let mut g_ao = vec![0.0f64; n_ao2 * n_ao2];
    gemm_nn_into(n_ao, n_ao3, n_act, c1, &t3, &mut g_ao);
    g_ao
}

/// Evaluates the exact 4-center nuclear derivative contraction for a general AO 2-RDM
/// `Gamma_tot[mu, nu, rho, sigma]` (contracting `0.5 * sum Gamma_tot * d(mu nu|rho sigma)/dR`
/// over unique canonical shell quartets with exact 8-fold permutation matching).
#[allow(clippy::too_many_arguments)]
fn contract_2e_exact_4c_gradient(
    basis: &BasisSet,
    n_atoms: usize,
    d_i: &Matrix2D,
    b_1: &Matrix2D,
    d_it: &Matrix2D,
    b_2: &Matrix2D,
    g_aa_ao: Option<&[f64]>,
    g_sa_ao: Option<&[f64]>,
) -> Vec<[f64; 3]> {
    let n_ao = basis.n_ao;
    let n_sh = basis.shells.len();
    let n_pairs = n_sh * (n_sh + 1) / 2;

    // Collect all unique canonical shell quartets (i >= j, k >= l, ij >= kl)
    let mut quartets: Vec<[usize; 4]> = Vec::with_capacity(n_pairs * (n_pairs + 1) / 2);
    for i in 0..n_sh {
        for j in 0..=i {
            let ij = i * (i + 1) / 2 + j;
            for k in 0..=i {
                let l_max = if k == i { j } else { k };
                for l in 0..=l_max {
                    let kl = k * (k + 1) / 2 + l;
                    if ij >= kl {
                        quartets.push([i, j, k, l]);
                    }
                }
            }
        }
    }

    let n_ao2 = n_ao * n_ao;
    let n_ao3 = n_ao2 * n_ao;
    let sep_weight = |a: usize, b: usize, c: usize, d: usize| -> f64 {
        let ab = a * n_ao + b;
        let cd = c * n_ao + d;
        let ac = a * n_ao + c;
        let bd = b * n_ao + d;
        // Separable energy:
        //   0.5 * ( D^I * B1 - 0.5 * D^I_x * B1_x + D_tilde^I * B2 - 0.5 * D_tilde^I_x * B2_x )
        let j_term = d_i.data[ab] * b_1.data[cd] + d_it.data[ab] * b_2.data[cd];
        let k_term = -0.5 * (d_i.data[ac] * b_1.data[bd] + d_it.data[ac] * b_2.data[bd]);
        0.5 * (j_term + k_term)
    };
    let aa_weight = |a: usize, b: usize, c: usize, d: usize| -> f64 {
        let idx = a * n_ao3 + b * n_ao2 + c * n_ao + d;
        let mut w = 0.0;
        if let Some(ga) = g_aa_ao {
            w += 0.5 * ga[idx];
        }
        if let Some(gs) = g_sa_ao {
            w += 2.0 * gs[idx];
        }
        w
    };

    quartets
        .into_par_iter()
        .fold(
            || vec![[0.0f64; 3]; n_atoms],
            |mut local_grad, [i, j, k, l]| {
                let sh_a = &basis.shells[i];
                let sh_b = &basis.shells[j];
                let sh_c = &basis.shells[k];
                let sh_d = &basis.shells[l];
                let atom_a = sh_a.atom_index;
                let atom_b = sh_b.atom_index;
                let atom_c = sh_c.atom_index;
                let atom_d = sh_d.atom_index;
                if atom_a == atom_b && atom_b == atom_c && atom_c == atom_d {
                    return local_grad;
                }
                let na = sh_a.n_functions();
                let nb = sh_b.n_functions();
                let nc = sh_c.n_functions();
                let nd = sh_d.n_functions();
                let off_i = sh_a.ao_offset;
                let off_j = sh_b.ao_offset;
                let off_k = sh_c.ao_offset;
                let off_l = sh_d.ao_offset;

                // Determine distinct shell permutations among the 8 raw permutations
                let raw_sh = [
                    [i, j, k, l],
                    [j, i, k, l],
                    [i, j, l, k],
                    [j, i, l, k],
                    [k, l, i, j],
                    [l, k, i, j],
                    [k, l, j, i],
                    [l, k, j, i],
                ];
                let mut use_perm = [false; 8];
                for p in 0..8 {
                    let mut dup = false;
                    for q in 0..p {
                        if raw_sh[q] == raw_sh[p] {
                            dup = true;
                            break;
                        }
                    }
                    use_perm[p] = !dup;
                }

                let mut weights = vec![0.0f64; na * nb * nc * nd];
                let mut max_w = 0.0f64;
                for ia in 0..na {
                    let mu = off_i + ia;
                    for ib in 0..nb {
                        let nu = off_j + ib;
                        for ic in 0..nc {
                            let rho = off_k + ic;
                            for id in 0..nd {
                                let sig = off_l + id;
                                let raw_ao = [
                                    [mu, nu, rho, sig],
                                    [nu, mu, rho, sig],
                                    [mu, nu, sig, rho],
                                    [nu, mu, sig, rho],
                                    [rho, sig, mu, nu],
                                    [sig, rho, mu, nu],
                                    [rho, sig, nu, mu],
                                    [sig, rho, nu, mu],
                                ];
                                let mut w = 0.0f64;
                                for p in 0..8 {
                                    if use_perm[p] {
                                        let [a, b, c, d] = raw_ao[p];
                                        w += sep_weight(a, b, c, d) + aa_weight(a, b, c, d);
                                    }
                                }
                                weights[((ia * nb + ib) * nc + ic) * nd + id] = w;
                                let aw = w.abs();
                                if aw > max_w {
                                    max_w = aw;
                                }
                            }
                        }
                    }
                }
                if max_w < 1e-16 {
                    return local_grad;
                }
                let g_q = contract_eri_derivative_quartet_all_centers(
                    [sh_a, sh_b, sh_c, sh_d],
                    &weights,
                    None,
                );
                let atoms = [atom_a, atom_b, atom_c, atom_d];
                for s in 0..4 {
                    let a_idx = atoms[s];
                    local_grad[a_idx][0] += g_q[s][0];
                    local_grad[a_idx][1] += g_q[s][1];
                    local_grad[a_idx][2] += g_q[s][2];
                }
                local_grad
            },
        )
        .reduce(
            || vec![[0.0f64; 3]; n_atoms],
            |mut a, b| {
                for i in 0..n_atoms {
                    for q in 0..3 {
                        a[i][q] += b[i][q];
                    }
                }
                a
            },
        )
}

/// Evaluates the exact RI 2e nuclear derivative contribution (3-center + 2-center metric)
/// with GPU `cuBLAS` acceleration, returning `(gradient_2e, gpu_kernels, gpu_fallbacks)`.
#[allow(clippy::too_many_arguments)]
fn contract_2e_ri_gradient(
    basis: &BasisSet,
    eng: &MoIntEngine,
    n_atoms: usize,
    d_i: &Matrix2D,
    b_1: &Matrix2D,
    d_it: &Matrix2D,
    b_2: &Matrix2D,
    c_act: &[f64],
    c_tilde_act: Option<&[f64]>,
    n_act: usize,
    g_aa_eff: &[f64],
    g_sa_opt: Option<&[f64]>,
    use_gpu: bool,
) -> Result<(Vec<[f64; 3]>, usize, usize), CalcError> {
    let n_ao = basis.n_ao;
    let n_ao2 = n_ao * n_ao;
    let n_eff = eng.n_aux_eff;
    let b_ao = eng.b_ao().ok_or_else(|| {
        CalcError::Internal("RI CASSCF gradient missing cached B_ao tensor".into())
    })?;
    let aux = eng.aux_basis.as_ref().ok_or_else(|| {
        CalcError::Internal("RI CASSCF gradient missing cached auxiliary basis".into())
    })?;
    let m_mat = eng.m_inv_sqrt.as_ref().ok_or_else(|| {
        CalcError::Internal("RI CASSCF gradient missing cached metric factor M".into())
    })?;
    let n_cart = aux.n_aux;
    let gpu_k = AtomicUsize::new(0);
    let gpu_fb = AtomicUsize::new(0);

    // Symmetrize effective AO response factor C_eff[Q, mu*n_ao + nu] such that
    //   dE_2e^RI / dB^Q_{mu,nu} = C_eff[Q, mu, nu]
    let mut c_eff = vec![0.0f64; n_eff * n_ao2];

    // Separable inactive/active Coulomb + Exchange terms:
    //   E_sep = 0.5 * sum_Q [ (B^Q . D^I)(B^Q . B1) - 0.5 * Tr(B^Q D^I B^Q B1)
    //                       + (B^Q . D_tilde^I)(B^Q . B2) - 0.5 * Tr(B^Q D_tilde^I B^Q B2) ]
    let sep_slices: Vec<Vec<f64>> = (0..n_eff)
        .into_par_iter()
        .map(|q| {
            let bq = &b_ao[q * n_ao2..(q + 1) * n_ao2];
            let s_di: f64 = bq.iter().zip(d_i.data.iter()).map(|(a, b)| a * b).sum();
            let s_b1: f64 = bq.iter().zip(b_1.data.iter()).map(|(a, b)| a * b).sum();
            let s_dit: f64 = bq.iter().zip(d_it.data.iter()).map(|(a, b)| a * b).sum();
            let s_b2: f64 = bq.iter().zip(b_2.data.iter()).map(|(a, b)| a * b).sum();
            let mut out = vec![0.0f64; n_ao2];
            // Coulomb derivative w.r.t. B^Q: 0.5 * (s_b1 * D^I + s_di * B1 + s_b2 * D_tilde^I + s_dit * B2)
            for idx in 0..n_ao2 {
                out[idx] = 0.5
                    * (s_b1 * d_i.data[idx]
                        + s_di * b_1.data[idx]
                        + s_b2 * d_it.data[idx]
                        + s_dit * b_2.data[idx]);
            }
            // Exchange derivative w.r.t. B^Q:
            //   -0.25 * ( D^I B^Q B1 + B1 B^Q D^I + D_tilde^I B^Q B2 + B2 B^Q D_tilde^I )
            let mut tmp = vec![0.0f64; n_ao2];
            let mut k1 = vec![0.0f64; n_ao2];
            gemm_nn_into(n_ao, n_ao, n_ao, &d_i.data, bq, &mut tmp);
            gemm_nn_into(n_ao, n_ao, n_ao, &tmp, &b_1.data, &mut k1);
            let mut k2 = vec![0.0f64; n_ao2];
            gemm_nn_into(n_ao, n_ao, n_ao, &d_it.data, bq, &mut tmp);
            gemm_nn_into(n_ao, n_ao, n_ao, &tmp, &b_2.data, &mut k2);
            for r in 0..n_ao {
                for c in 0..n_ao {
                    let rc = r * n_ao + c;
                    let cr = c * n_ao + r;
                    out[rc] -= 0.25 * (k1[rc] + k1[cr] + k2[rc] + k2[cr]);
                }
            }
            out
        })
        .collect();
    for (q, row) in sep_slices.into_iter().enumerate() {
        c_eff[q * n_ao2..(q + 1) * n_ao2].copy_from_slice(&row);
    }

    // Non-separable active-active 2-RDM terms (GPU cuBLAS GEMM!)
    if n_act > 0 {
        let n_a2 = n_act * n_act;
        let b_aa = eng.transform_ri_block(c_act, n_act, c_act, n_act)?; // (n_a2, n_eff)
        // G_aa[tu, Q] = sum_{vw} g_aa_eff[tu, vw] * B_aa[vw, Q]
        let mut g_aa_q = vec![0.0f64; n_a2 * n_eff];
        matmul_nn_maybe_gpu(
            n_a2,
            n_eff,
            n_a2,
            g_aa_eff,
            &b_aa,
            &mut g_aa_q,
            use_gpu,
            &gpu_k,
            &gpu_fb,
        )?;
        // Project G_aa_q back to AO: c_eff[Q, mu, nu] += sum_{tu} C_act[mu,t] C_act[nu,u] G_aa_q[tu, Q]
        let mut g_aa_qt = vec![0.0f64; n_eff * n_a2];
        for tu in 0..n_a2 {
            for q in 0..n_eff {
                g_aa_qt[q * n_a2 + tu] = g_aa_q[tu * n_eff + q];
            }
        }
        let mut c_act_t = vec![0.0f64; n_act * n_ao];
        for mu in 0..n_ao {
            for t in 0..n_act {
                c_act_t[t * n_ao + mu] = c_act[mu * n_act + t];
            }
        }
        let aa_ao: Vec<Vec<f64>> = (0..n_eff)
            .into_par_iter()
            .map(|q| {
                let mut tmp = vec![0.0f64; n_ao * n_act];
                let mut out = vec![0.0f64; n_ao2];
                gemm_nn_into(n_ao, n_act, n_act, c_act, &g_aa_qt[q * n_a2..(q + 1) * n_a2], &mut tmp);
                gemm_nn_into(n_ao, n_ao, n_act, &tmp, &c_act_t, &mut out);
                out
            })
            .collect();
        for (q, row) in aa_ao.into_iter().enumerate() {
            let dst = &mut c_eff[q * n_ao2..(q + 1) * n_ao2];
            for idx in 0..n_ao2 {
                dst[idx] += row[idx];
            }
        }

        // SA orbital-response active-active term:
        //   E_sa_aa = 2.0 * sum_{tuvw, Q} g_sa[t,u,v,w] * B_tilde[t,u,Q] * B_aa[v,w,Q]
        if let (Some(ct_act), Some(g_sa)) = (c_tilde_act, g_sa_opt) {
            let b_ta = eng.transform_ri_block(ct_act, n_act, c_act, n_act)?; // (n_a2, n_eff)
            // Contribution to B_tilde[t, u, Q]: 2.0 * sum_{vw} g_sa[tu, vw] * B_aa[vw, Q]
            let mut g_sa_ta = vec![0.0f64; n_a2 * n_eff];
            matmul_nn_maybe_gpu(
                n_a2,
                n_eff,
                n_a2,
                g_sa,
                &b_aa,
                &mut g_sa_ta,
                use_gpu,
                &gpu_k,
                &gpu_fb,
            )?;
            // Contribution to B_aa[v, w, Q]: 2.0 * sum_{tu} g_sa[tu, vw] * B_tilde[tu, Q]
            let mut g_sa_aa = vec![0.0f64; n_a2 * n_eff];
            matmul_nn_maybe_gpu(
                n_a2,
                n_eff,
                n_a2,
                g_sa,
                &b_ta,
                &mut g_sa_aa,
                use_gpu,
                &gpu_k,
                &gpu_fb,
            )?;
            let mut sa_ao_rows: Vec<Vec<f64>> = (0..n_eff)
                .into_par_iter()
                .map(|q| {
                    let mut m_ta = vec![0.0f64; n_a2];
                    let mut m_aa = vec![0.0f64; n_a2];
                    for tu in 0..n_a2 {
                        m_ta[tu] = 2.0 * g_sa_ta[tu * n_eff + q];
                        m_aa[tu] = 2.0 * g_sa_aa[tu * n_eff + q];
                    }
                    let mut tmp = vec![0.0f64; n_ao * n_act];
                    let mut out1 = vec![0.0f64; n_ao2];
                    gemm_nn_into(n_ao, n_act, n_act, ct_act, &m_ta, &mut tmp);
                    gemm_nn_into(n_ao, n_ao, n_act, &tmp, &c_act_t, &mut out1);
                    let mut out2 = vec![0.0f64; n_ao2];
                    gemm_nn_into(n_ao, n_act, n_act, c_act, &m_aa, &mut tmp);
                    gemm_nn_into(n_ao, n_ao, n_act, &tmp, &c_act_t, &mut out2);
                    // Symmetrize over (mu, nu)
                    let mut out = vec![0.0f64; n_ao2];
                    for r in 0..n_ao {
                        for c in 0..n_ao {
                            let rc = r * n_ao + c;
                            let cr = c * n_ao + r;
                            out[rc] = 0.5 * (out1[rc] + out1[cr]) + out2[rc];
                        }
                    }
                    out
                })
                .collect();
            for (q, row) in sa_ao_rows.drain(..).enumerate() {
                let dst = &mut c_eff[q * n_ao2..(q + 1) * n_ao2];
                for idx in 0..n_ao2 {
                    dst[idx] += row[idx];
                }
            }
        }
    }

    // G_eff[Q, Q'] = C_eff * B_ao^T  (n_eff x n_eff) via GPU cuBLAS!
    let mut g_eff = vec![0.0f64; n_eff * n_eff];
    matmul_nt_maybe_gpu(
        n_eff,
        n_eff,
        n_ao2,
        &c_eff,
        b_ao,
        &mut g_eff,
        use_gpu,
        &gpu_k,
        &gpu_fb,
    )?;

    // gamma_pq = M^T * G_eff * M  (n_cart x n_cart)
    let mut m_t = vec![0.0f64; n_cart * n_eff];
    for q in 0..n_eff {
        for p in 0..n_cart {
            m_t[p * n_eff + q] = m_mat[q * n_cart + p];
        }
    }
    let mut mg_tmp = vec![0.0f64; n_cart * n_eff];
    let mut gamma_pq = vec![0.0f64; n_cart * n_cart];
    matmul_nn_maybe_gpu(
        n_cart,
        n_eff,
        n_eff,
        &m_t,
        &g_eff,
        &mut mg_tmp,
        use_gpu,
        &gpu_k,
        &gpu_fb,
    )?;
    matmul_nn_maybe_gpu(
        n_cart,
        n_cart,
        n_eff,
        &mg_tmp,
        m_mat,
        &mut gamma_pq,
        use_gpu,
        &gpu_k,
        &gpu_fb,
    )?;

    // c_p_mn = M^T * C_eff  (n_cart x n_ao^2)
    let mut c_p_mn = vec![0.0f64; n_cart * n_ao2];
    matmul_nn_maybe_gpu(
        n_cart,
        n_ao2,
        n_eff,
        &m_t,
        &c_eff,
        &mut c_p_mn,
        use_gpu,
        &gpu_k,
        &gpu_fb,
    )?;

    let g_2c = contract_2c_metric_gradient_matrix(aux, n_atoms, &gamma_pq);
    let g_3c = contract_3c_gradient_dense(basis, aux, n_atoms, &c_p_mn, 1e-12);
    let mut g_tot = vec![[0.0f64; 3]; n_atoms];
    for a in 0..n_atoms {
        for q in 0..3 {
            g_tot[a][q] = g_2c[a][q] + g_3c[a][q];
        }
    }
    let (ek, efb) = eng.telemetry();
    Ok((
        g_tot,
        ek + gpu_k.load(Ordering::Relaxed),
        efb + gpu_fb.load(Ordering::Relaxed),
    ))
}

/// Computes the exact analytical nuclear gradient (Eh/Bohr) of a converged `CASSCF`
/// (`n_states == 1`) or equal-weight `SA-CASSCF` (`n_states > 1`) root `opts.root`.
pub fn casscf_nuclear_gradient(
    mol: &Molecule,
    basis: &BasisSet,
    cas: &CasscfResult,
    opts: &CasscfGradOptions,
) -> Result<CasscfGradResult, CalcError> {
    if !cas.converged {
        return Err(CalcError::NotConverged {
            iterations: cas.iterations,
            delta_e: 0.0,
            rms_d: cas.grad_norm,
        });
    }
    if opts.root >= cas.n_states {
        return Err(CalcError::InvalidMolecule(format!(
            "Requested CASSCF gradient root {} out of range (n_states = {})",
            opts.root, cas.n_states
        )));
    }
    check_geometry(mol, basis)?;
    let n_atoms = mol.atoms.len();
    let target_e = cas.states[opts.root].energy;
    if n_atoms == 1 {
        return Ok(CasscfGradResult {
            gradient: vec![[0.0, 0.0, 0.0]],
            root: opts.root,
            state_energy_hartree: target_e,
            e_sa_hartree: cas.e_sa,
            z_iterations: 0,
            z_residual_inf: 0.0,
            gpu_kernel_invocations: 0,
            gpu_fallback_invocations: 0,
        });
    }

    let n_ao = basis.n_ao;
    let n_mo = cas.n_mo;
    let n_inact = cas.n_inact;
    let n_act = cas.n_act;
    let n_vir = cas.n_vir;
    let c = &cas.mo_coeffs;
    let use_ri = cas.use_ri;

    let eng = MoIntEngine::new(mol, basis, use_ri, opts.use_gpu)?;
    let rot_pairs = build_rot_pairs(n_inact, n_act, n_vir);
    let n_rot = rot_pairs.len();

    // Target state RDMs & generalized Fock matrix
    let (rdm1_i, rdm2_i) = if cas.n_states == 1 || n_act == 0 {
        (cas.rdm1_avg.clone(), cas.rdm2_avg.clone())
    } else {
        compute_rdm12(&cas.fci_space, &cas.ci_roots[opts.root].ci_vec)
    };
    let mac_i = MacroIntegrals::build_active_and_fock(
        &eng,
        basis,
        &cas.h_core_ao,
        cas.e_nuc,
        c,
        n_inact,
        n_act,
        Some(&rdm1_i),
        Some(&rdm2_i),
        false,
    )?;

    // Solve CP-MCSCF Z-vector only for state-averaged CASSCF (n_states > 1)
    let mut kappa_bar = Matrix2D::zeros(n_mo, n_mo);
    let mut d_tr = vec![0.0f64; n_act * n_act];
    let mut g_tr = vec![0.0f64; n_act * n_act * n_act * n_act];
    let mut w_z_mo = Matrix2D::zeros(n_mo, n_mo);
    let mut w_tr_mo = Matrix2D::zeros(n_mo, n_mo);
    let mut z_iters = 0usize;
    let mut z_res = 0.0f64;
    let mut has_z = false;

    if cas.n_states > 1 && n_act > 0 {
        let mac_sa = MacroIntegrals::build_active_and_fock(
            &eng,
            basis,
            &cas.h_core_ao,
            cas.e_nuc,
            c,
            n_inact,
            n_act,
            Some(&cas.rdm1_avg),
            Some(&cas.rdm2_avg),
            n_rot > 0,
        )?;
        let fci_solver = FciSolver::new(
            cas.fci_space.clone(),
            mac_sa.h1_act.clone(),
            mac_sa.eri_act.clone(),
        )?;
        let n_det = cas.fci_space.n_det;
        let n_st = cas.n_states;
        let total_dim = n_rot + n_st * n_det;
        let mut rhs = vec![0.0f64; total_dim];
        for (idx, &(p, q)) in rot_pairs.iter().enumerate() {
            rhs[idx] = -2.0 * (mac_i.f_gen.get(p, q) - mac_i.f_gen.get(q, p));
        }

        if norm_inf(&rhs) > opts.z_tol {
            has_z = true;
            let model_vecs: Vec<&[f64]> =
                cas.ci_roots.iter().map(|r| r.ci_vec.as_slice()).collect();
            let e_ci_roots: Vec<f64> = cas.ci_roots.iter().map(|r| r.energy).collect();
            let s_val = (cas.multiplicity as f64 - 1.0) * 0.5;
            let s2_target = s_val * (s_val + 1.0);
            let h_diag_orb = mac_sa.hessian_diag(n_mo, n_inact, n_act, &cas.rdm1_avg, &rot_pairs);
            let h_diag_ci = fci_solver.compute_h_diag();
            let mut precond_inv = vec![0.0f64; total_dim];
            for i in 0..n_rot {
                precond_inv[i] = 1.0 / h_diag_orb[i].max(0.1);
            }
            for j in 0..n_st {
                let w_j = cas.weights[j];
                let e_j = e_ci_roots[j];
                let scale = 2.0 * w_j;
                for d in 0..n_det {
                    let diag = scale * (h_diag_ci[d] - e_j);
                    precond_inv[n_rot + j * n_det + d] = if diag.abs() > 0.1 {
                        1.0 / diag
                    } else if diag >= 0.0 {
                        1.0 / 0.1
                    } else {
                        -1.0 / 0.1
                    };
                }
            }

            let (z_sol, iters, res) = solve_cpmcscf_gmres(
                cas,
                &mac_sa,
                &eng,
                basis,
                &fci_solver,
                &rot_pairs,
                &model_vecs,
                &e_ci_roots,
                s2_target,
                opts.spin_penalty,
                &rhs,
                &precond_inv,
                opts.z_tol,
                opts.z_max_iter,
            )?;
            z_iters = iters;
            z_res = res;

            for (idx, &(p, q)) in rot_pairs.iter().enumerate() {
                let v = z_sol[idx];
                kappa_bar.set(p, q, v);
                kappa_bar.set(q, p, -v);
            }
            // Exact orbital response Pulay matrix:
            //   W_z = sym( df_gen_SA(kappa_bar) + (kappa_bar * F_gen_SA - F_gen_SA * kappa_bar) )
            let (_df_inact, df_gen_sa) = mac_sa.eval_df_inact_and_df_gen(
                &eng,
                n_mo,
                n_inact,
                n_act,
                &cas.rdm1_avg,
                &cas.rdm2_avg,
                &kappa_bar,
            );
            let mut f_sa_sym = mac_sa.f_gen.clone();
            symmetrize_inplace(&mut f_sa_sym);
            let kf = matmul(&kappa_bar, &f_sa_sym);
            let fk = matmul(&f_sa_sym, &kappa_bar);
            for idx in 0..n_mo * n_mo {
                w_z_mo.data[idx] = df_gen_sa.data[idx] + (kf.data[idx] - fk.data[idx]);
            }
            symmetrize_inplace(&mut w_z_mo);

            // Transition RDMs & transition Pulay matrix from projected c_bar_J
            let mut c_bars_owned: Vec<Vec<f64>> = Vec::with_capacity(n_st);
            for j in 0..n_st {
                let mut cb = z_sol[n_rot + j * n_det..n_rot + (j + 1) * n_det].to_vec();
                project_q_space(&mut cb, &model_vecs);
                c_bars_owned.push(cb);
            }
            let c_bar_refs: Vec<&[f64]> = c_bars_owned.iter().map(|x| x.as_slice()).collect();
            let (dt, gt) = build_symmetric_transition_rdms(cas, &c_bar_refs);
            if norm2(&dt) > 1e-18 || norm2(&gt) > 1e-18 {
                let (_fa_tr, _q_tr, fg_tr) = build_transition_f_gen(
                    &mac_sa,
                    &eng,
                    basis,
                    c,
                    n_mo,
                    n_inact,
                    n_act,
                    &dt,
                    &gt,
                )?;
                w_tr_mo = fg_tr;
                symmetrize_inplace(&mut w_tr_mo);
            }
            d_tr = dt;
            g_tr = gt;
        }
    }

    // Assemble AO densities: D^I, D^{A,I}, D^{A,SA}, D_tilde^I, D_tilde^{A,SA}, D^{A,tr}
    let c_inact = slice_cols(c, 0, n_inact);
    let c_act = slice_cols(c, n_inact, n_act);
    let d_i_ao = if n_inact > 0 {
        let m = {
            let mut m = vec![0.0f64; n_inact * n_inact];
            for i in 0..n_inact {
                m[i * n_inact + i] = 2.0;
            }
            m
        };
        mo_to_ao(&c_inact, n_inact, &c_inact, n_inact, &m, n_ao)
    } else {
        Matrix2D::zeros(n_ao, n_ao)
    };
    let d_a_i_ao = if n_act > 0 {
        mo_to_ao(&c_act, n_act, &c_act, n_act, &rdm1_i, n_ao)
    } else {
        Matrix2D::zeros(n_ao, n_ao)
    };
    let d_a_sa_ao = if n_act > 0 && has_z {
        mo_to_ao(&c_act, n_act, &c_act, n_act, &cas.rdm1_avg, n_ao)
    } else {
        Matrix2D::zeros(n_ao, n_ao)
    };
    let d_a_tr_ao = if n_act > 0 && has_z {
        mo_to_ao(&c_act, n_act, &c_act, n_act, &d_tr, n_ao)
    } else {
        Matrix2D::zeros(n_ao, n_ao)
    };

    // One-index rotated MOs: C_tilde = C * kappa_bar
    let c_tilde = if has_z {
        Some(matmul(c, &kappa_bar))
    } else {
        None
    };
    let c_tilde_inact = c_tilde.as_ref().map(|ct| slice_cols(ct, 0, n_inact));
    let c_tilde_act = c_tilde.as_ref().map(|ct| slice_cols(ct, n_inact, n_act));

    let d_it_ao = if let Some(ref cti) = c_tilde_inact {
        if n_inact > 0 {
            let mut m = Matrix2D::zeros(n_ao, n_ao);
            let half = mo_to_ao(cti, n_inact, &c_inact, n_inact, &{
                let mut id = vec![0.0f64; n_inact * n_inact];
                for i in 0..n_inact {
                    id[i * n_inact + i] = 2.0;
                }
                id
            }, n_ao);
            for r in 0..n_ao {
                for col in 0..n_ao {
                    m.set(r, col, half.get(r, col) + half.get(col, r));
                }
            }
            m
        } else {
            Matrix2D::zeros(n_ao, n_ao)
        }
    } else {
        Matrix2D::zeros(n_ao, n_ao)
    };

    let d_at_sa_ao = if let Some(ref cta) = c_tilde_act {
        if n_act > 0 {
            let half = mo_to_ao(cta, n_act, &c_act, n_act, &cas.rdm1_avg, n_ao);
            let mut m = Matrix2D::zeros(n_ao, n_ao);
            for r in 0..n_ao {
                for col in 0..n_ao {
                    m.set(r, col, half.get(r, col) + half.get(col, r));
                }
            }
            m
        } else {
            Matrix2D::zeros(n_ao, n_ao)
        }
    } else {
        Matrix2D::zeros(n_ao, n_ao)
    };

    // Total effective 1-RDM for 1e Hamiltonian h^R
    let mut d_eff_ao = Matrix2D::zeros(n_ao, n_ao);
    for idx in 0..n_ao * n_ao {
        d_eff_ao.data[idx] = d_i_ao.data[idx]
            + d_a_i_ao.data[idx]
            + d_it_ao.data[idx]
            + d_at_sa_ao.data[idx]
            + d_a_tr_ao.data[idx];
    }
    symmetrize_inplace(&mut d_eff_ao);

    // Total effective Pulay matrix W^AO for -S^R
    let mut w_mo = mac_i.f_gen.clone();
    symmetrize_inplace(&mut w_mo);
    for idx in 0..n_mo * n_mo {
        w_mo.data[idx] += w_z_mo.data[idx] + w_tr_mo.data[idx];
    }
    symmetrize_inplace(&mut w_mo);
    let mut w_eff_ao = matmul(&matmul(c, &w_mo), &transpose(c));
    symmetrize_inplace(&mut w_eff_ao);

    // 1e + E_nn + Pulay gradient (seamlessly switches to SFX2C-1e when requested!)
    let mut grad = match cas.relativistic {
        RelativisticMode::None => contract_one_electron_gradient(mol, basis, &d_eff_ao, &w_eff_ao),
        RelativisticMode::Sfx2c1e => {
            let zero_pt = Matrix2D::zeros(n_ao, n_ao);
            let mut g_nn_s = contract_one_electron_gradient(mol, basis, &zero_pt, &w_eff_ao);
            let g_x2c = calchem_int::compute_sfx2c1e_gradient(
                basis,
                mol,
                &d_eff_ao,
                calchem_int::SPEED_OF_LIGHT_AU,
                cas.spherical,
            )?;
            for a in 0..n_atoms {
                for q in 0..3 {
                    g_nn_s[a][q] += g_x2c[a][q];
                }
            }
            g_nn_s
        }
        RelativisticMode::X2c2c | RelativisticMode::X2c2c1e => {
            return Err(CalcError::UnsupportedMethod(
                "CASSCF gradients do not support 2C-X2C".into(),
            ));
        }
    };

    // Separable 2e factors:
    //   B1 = D^I + 2 * (D^{A,I} + D_tilde^{A,SA} + D^{A,tr})
    //   B2 = 2 * (D^I + D^{A,SA})
    let mut b_1 = Matrix2D::zeros(n_ao, n_ao);
    let mut b_2 = Matrix2D::zeros(n_ao, n_ao);
    for idx in 0..n_ao * n_ao {
        b_1.data[idx] = d_i_ao.data[idx]
            + 2.0 * (d_a_i_ao.data[idx] + d_at_sa_ao.data[idx] + d_a_tr_ao.data[idx]);
        b_2.data[idx] = 2.0 * (d_i_ao.data[idx] + d_a_sa_ao.data[idx]);
    }

    // Combined non-separable active-active 2-RDM: Gamma_eff = Gamma^(I) + Gamma_tr
    let mut g_aa_eff = rdm2_i;
    if has_z && n_act > 0 {
        for (dst, &src) in g_aa_eff.iter_mut().zip(g_tr.iter()) {
            *dst += src;
        }
    }

    let (g_2e, gpu_k, gpu_fb) = if use_ri {
        contract_2e_ri_gradient(
            basis,
            &eng,
            n_atoms,
            &d_i_ao,
            &b_1,
            &d_it_ao,
            &b_2,
            &c_act,
            c_tilde_act.as_deref(),
            n_act,
            &g_aa_eff,
            if has_z { Some(&cas.rdm2_avg) } else { None },
            opts.use_gpu,
        )?
    } else {
        let g_aa_ao = if n_act > 0 {
            Some(transform_act4_to_ao(
                &g_aa_eff, &c_act, &c_act, &c_act, &c_act, n_act, n_ao,
            ))
        } else {
            None
        };
        let g_sa_ao = if has_z && n_act > 0 {
            c_tilde_act.as_ref().map(|cta| {
                transform_act4_to_ao(&cas.rdm2_avg, cta, &c_act, &c_act, &c_act, n_act, n_ao)
            })
        } else {
            None
        };
        let g = contract_2e_exact_4c_gradient(
            basis,
            n_atoms,
            &d_i_ao,
            &b_1,
            &d_it_ao,
            &b_2,
            g_aa_ao.as_deref(),
            g_sa_ao.as_deref(),
        );
        (g, 0, 0)
    };

    for a in 0..n_atoms {
        for q in 0..3 {
            grad[a][q] += g_2e[a][q];
        }
    }

    Ok(CasscfGradResult {
        gradient: grad,
        root: opts.root,
        state_energy_hartree: target_e,
        e_sa_hartree: cas.e_sa,
        z_iterations: z_iters,
        z_residual_inf: z_res,
        gpu_kernel_invocations: gpu_k,
        gpu_fallback_invocations: gpu_fb,
    })
}

/// Convenience wrapper returning a standard [`GradientResult`] for `calchem-opt`.
pub fn casscf_gradient_result(
    mol: &Molecule,
    basis: &BasisSet,
    cas: &CasscfResult,
    opts: &CasscfGradOptions,
) -> Result<GradientResult, CalcError> {
    let r = casscf_nuclear_gradient(mol, basis, cas, opts)?;
    Ok(GradientResult {
        gradient: r.gradient,
        gpu_kernel_invocations: r.gpu_kernel_invocations,
        gpu_fallback_invocations: r.gpu_fallback_invocations,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use calchem_model::{Atom, ScfOptions};
    use calchem_scf::{rhf, run_casscf, CasscfOptions};

    fn rhf_mo_matrix(wfn: &calchem_model::ScfWavefunction) -> Matrix2D {
        let stride = wfn.mo_row_stride().unwrap();
        let mut c = Matrix2D::zeros(wfn.n_ao, wfn.n_mo);
        for mu in 0..wfn.n_ao {
            for i in 0..wfn.n_mo {
                c.set(mu, i, wfn.mo_coefficients[mu * stride + i]);
            }
        }
        c
    }

    #[test]
    fn test_casscf_single_state_h2o_cas44_fd() {
        // Slightly asymmetric H2O avoids the C2v symmetry-broken saddle in STO-3G CAS(4,4)
        let mol = Molecule::new(
            vec![
                Atom::from_angstrom("O", [0.0, 0.0, 0.1173]).unwrap(),
                Atom::from_angstrom("H", [0.0, 0.78, -0.45]).unwrap(),
                Atom::from_angstrom("H", [0.0, -0.72, -0.50]).unwrap(),
            ],
            0,
            1,
        );
        let bs = BasisSet::from_name("sto-3g", &mol).unwrap();
        let scf_opts = ScfOptions {
            conv_energy: 1e-12,
            conv_density: 1e-10,
            ..Default::default()
        };
        // First verify CAS(0,0) matches exact RHF analytical gradient to < 1e-11
        let wfn_ref = rhf(&mol, &bs, &scf_opts).unwrap();
        let cas00 = run_casscf(
            &mol,
            &bs,
            &rhf_mo_matrix(&wfn_ref),
            10,
            &CasscfOptions {
                n_act_elec: 0,
                n_act_orb: 0,
                max_iter: 20,
                heartbeat: false,
                ..Default::default()
            },
        )
        .unwrap();
        let g_cas00 =
            casscf_nuclear_gradient(&mol, &bs, &cas00, &CasscfGradOptions::default()).unwrap();
        let g_rhf = crate::rhf_gradient(&mol, &bs, &wfn_ref).unwrap();
        let mut rhf_diff = 0.0f64;
        for a in 0..mol.atoms.len() {
            for q in 0..3 {
                rhf_diff = rhf_diff.max((g_cas00.gradient[a][q] - g_rhf[a][q]).abs());
            }
        }
        assert!(
            rhf_diff < 1e-11,
            "CAS(0,0) vs RHF grad mismatch: {rhf_diff:.3e}"
        );

        let h = 2e-3_f64;
        for &use_ri in &[false, true] {
            let cas_opts = CasscfOptions {
                n_act_elec: 4,
                n_act_orb: 4,
                multiplicity: 1,
                n_states: 1,
                use_ri,
                max_iter: 120,
                conv_energy: 1e-11,
                conv_grad: 1e-7,
                heartbeat: false,
                ..Default::default()
            };
            let cas0 = run_casscf(&mol, &bs, &rhf_mo_matrix(&wfn_ref), 10, &cas_opts).unwrap();
            let g_ana =
                casscf_nuclear_gradient(&mol, &bs, &cas0, &CasscfGradOptions::default()).unwrap();
            let eval_e = |a: usize, q: usize, d: f64| -> f64 {
                let mut atoms = mol.atoms.clone();
                atoms[a].position_bohr[q] += d;
                let m = Molecule::new(atoms, 0, 1);
                let b = BasisSet::from_name("sto-3g", &m).unwrap();
                let wf = rhf(&m, &b, &scf_opts).unwrap();
                run_casscf(&m, &b, &rhf_mo_matrix(&wf), 10, &cas_opts)
                    .unwrap()
                    .states[0]
                    .energy
            };
            let mut max_err = 0.0f64;
            for a in 0..mol.atoms.len() {
                for q in 0..3 {
                    let g_fd = (-eval_e(a, q, 2.0 * h) + 8.0 * eval_e(a, q, h)
                        - 8.0 * eval_e(a, q, -h)
                        + eval_e(a, q, -2.0 * h))
                        / (12.0 * h);
                    max_err = max_err.max((g_ana.gradient[a][q] - g_fd).abs());
                }
            }
            eprintln!("[CASSCF grad FD] H2O (4,4)/STO-3G ri={use_ri} max_err={max_err:.3e}");
            assert!(max_err < 1e-6, "CASSCF FD err (ri={use_ri}) = {max_err:.3e}");
        }
    }

    #[test]
    fn test_sa_casscf_h2o_sa2_cas44_fd_roots_0_1() {
        let mol = Molecule::new(
            vec![
                Atom::from_angstrom("O", [0.0, 0.0, 0.1173]).unwrap(),
                Atom::from_angstrom("H", [0.0, 0.78, -0.45]).unwrap(),
                Atom::from_angstrom("H", [0.0, -0.72, -0.50]).unwrap(),
            ],
            0,
            1,
        );
        let bs = BasisSet::from_name("sto-3g", &mol).unwrap();
        let scf_opts = ScfOptions {
            conv_energy: 1e-12,
            conv_density: 1e-10,
            ..Default::default()
        };
        let wfn0 = rhf(&mol, &bs, &scf_opts).unwrap();
        let h = 2e-3_f64;

        for &use_ri in &[false, true] {
            let cas_opts = CasscfOptions {
                n_act_elec: 4,
                n_act_orb: 4,
                multiplicity: 1,
                n_states: 2,
                use_ri,
                max_iter: 120,
                conv_energy: 1e-11,
                conv_grad: 1e-8,
                heartbeat: false,
                ..Default::default()
            };
            let cas0 = run_casscf(&mol, &bs, &rhf_mo_matrix(&wfn0), 10, &cas_opts).unwrap();
            for root in 0..2 {
                let g_ana = casscf_nuclear_gradient(
                    &mol,
                    &bs,
                    &cas0,
                    &CasscfGradOptions {
                        root,
                        ..Default::default()
                    },
                )
                .unwrap();
                let eval_e = |a: usize, q: usize, d: f64| -> f64 {
                    let mut atoms = mol.atoms.clone();
                    atoms[a].position_bohr[q] += d;
                    let m = Molecule::new(atoms, 0, 1);
                    let b = BasisSet::from_name("sto-3g", &m).unwrap();
                    let wf = rhf(&m, &b, &scf_opts).unwrap();
                    run_casscf(&m, &b, &rhf_mo_matrix(&wf), 10, &cas_opts)
                        .unwrap()
                        .states[root]
                        .energy
                };
                let mut max_err = 0.0f64;
                for a in 0..mol.atoms.len() {
                    for q in 0..3 {
                        let g_fd = (-eval_e(a, q, 2.0 * h) + 8.0 * eval_e(a, q, h)
                            - 8.0 * eval_e(a, q, -h)
                            + eval_e(a, q, -2.0 * h))
                            / (12.0 * h);
                        max_err = max_err.max((g_ana.gradient[a][q] - g_fd).abs());
                    }
                }
                eprintln!(
                    "[SA-CASSCF grad FD] H2O SA2-(4,4)/STO-3G ri={use_ri} root={root} z_it={} z_res={:.2e} max_err={max_err:.3e}",
                    g_ana.z_iterations, g_ana.z_residual_inf
                );
                assert!(
                    max_err < 1e-6,
                    "SA-CASSCF ri={use_ri} root={root} FD err = {max_err:.3e}"
                );
            }
        }
    }
}
