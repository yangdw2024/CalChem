//! Closed-shell RHF/RKS GIAO (Gauge-Including Atomic Orbital) NMR magnetic shielding tensors.
//!
//! Implements the exact Ditchfield / Wolinski-Hinton-Pulay GIAO equations:
//! - One-electron GIAO overlap $S^{(B_q)}$ and core Hamiltonian $h^{(B_q)}$ derivatives
//! - Exact two-electron GIAO skeleton Coulomb $\tilde{J}^{(q)}$ and exact-exchange $\tilde{K}^{(q)}$
//!   derivatives (supporting global hybrids and range-separated hybrids $\omega$)
//! - DFT exchange-correlation GIAO phase derivative $\tilde{V}^{(q)}_{\text{xc}}$ (LDA/GGA/Hybrid/RSH/meta-GGA)
//! - Purely imaginary 3-RHS CPKS linear solver for $B_x, B_y, B_z$ (1-shot closed-form for pure DFT,
//!   preconditioned DIIS for HF/Hybrid/RSH)
//! - Diamagnetic $\sigma^{\text{dia}}_A$ and paramagnetic $\sigma^{\text{para}}_A$ shielding tensors in ppm.

use std::sync::atomic::Ordering;

use calchem_basis::BasisSet;
use calchem_dft::{eval_xc_spin_mgga, GridLevel, MolecularGrid, XcFunctional};
use calchem_cuda::{AoCompGpu, AoPrimGpu, AoShellGpu};
use calchem_int::{
    compute_giao_2e_jk_ao_with_gpu, compute_giao_diamagnetic_ao, compute_giao_hcore_ao,
    compute_giao_overlap_ao, compute_giao_pso_ao, compute_giao_pso_phase_ao, compute_k_antisym_ao,
    CosxEngine, DirectFockEngine,
};
use calchem_model::{CalcError, Molecule, ScfOptions, ScfSummary, ScfWavefunction};
use calchem_prop::nmr::{build_atom_nmr_shielding, NmrResult};
use calchem_scf::{
    rhf_with_guess_with_engines, rks_with_grid_and_guess_with_engines, ScfReusableEngines,
};
use calchem_solv::{run_scrf_solvated_only_with_grid_and_engines, SolvationOptions};
use calchem_tensor::Matrix2D;
use rayon::prelude::*;

use crate::cpks::gemm_nn;
use crate::hessian::VibMethod;

/// $\alpha_{\text{fs}}^2 \times 10^6$ (CODATA 2018 fine-structure constant $\alpha^{-1} = 137.035999084$).
pub const ALPHA_FS_SQ_PPM: f64 = (1.0 / 137.035_999_084_f64) * (1.0 / 137.035_999_084_f64) * 1.0e6;

/// Output of a closed-shell GIAO NMR shielding calculation.
#[derive(Debug, Clone)]
pub struct NmrOutput {
    pub nmr: NmrResult,
    pub scf_summary: ScfSummary,
    pub cpks_iterations: usize,
    pub max_residual_inf: f64,
    pub gpu_kernel_invocations: usize,
    pub gpu_fallback_invocations: usize,
}

#[inline]
fn mat_transpose(rows: usize, cols: usize, a: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0f64; rows * cols];
    for i in 0..rows {
        for j in 0..cols {
            out[j * rows + i] = a[i * cols + j];
        }
    }
    out
}

/// Evaluates `C_l^T * M * C_r` where `C_l` is `(n_ao, nl)`, `M` is `(n_ao, n_ao)`, `C_r` is `(n_ao, nr)`.
#[inline]
fn project_mo(
    n_ao: usize,
    nl: usize,
    nr: usize,
    c_l_t: &[f64],
    m: &[f64],
    c_r: &[f64],
) -> Vec<f64> {
    let m_cr = gemm_nn(n_ao, nr, n_ao, m, c_r);
    gemm_nn(nl, nr, n_ao, c_l_t, &m_cr)
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn pow_d0_d1(x: f64, l: u8) -> (f64, f64) {
    match l {
        0 => (1.0, 0.0),
        1 => (x, 1.0),
        2 => (x * x, 2.0 * x),
        3 => (x * x * x, 3.0 * x * x),
        _ => {
            let lf = l as f64;
            (x.powi(l as i32), lf * x.powi(l as i32 - 1))
        }
    }
}

/// Computes the exact imaginary part of the GIAO phase derivative of the Kohn-Sham XC matrix:
/// $$\tilde{V}^{(q)}_{\text{xc},\mu\nu} = \frac{1}{2} \int (\mathbf{R}_{\mu\nu}\times\mathbf{r})_q
/// \left[ v_\rho \phi_\mu \phi_\nu + \mathbf{v}_g \cdot \nabla(\phi_\mu \phi_\nu) + v_\tau \nabla\phi_\mu\cdot\nabla\phi_\nu \right] d\mathbf{r}.$$
/// The returned matrices are exact real antisymmetric and satisfy exact translation covariance.
fn compute_giao_vxc_ao(
    basis: &BasisSet,
    p_tot: &Matrix2D,
    func: XcFunctional,
    grid: &MolecularGrid,
) -> [Matrix2D; 3] {
    let n = basis.n_ao;
    let nn = n * n;
    let is_mgga = func.is_meta_gga();

    let mut centers = vec![[0.0f64; 3]; n];
    for sh in &basis.shells {
        for ia in 0..sh.n_functions() {
            centers[sh.ao_offset + ia] = sh.center;
        }
    }

    let pts = &grid.points;
    let chunk_size = 256usize;
    let n_chunks = pts.len().div_ceil(chunk_size);

    let vxc_flat = (0..n_chunks)
        .into_par_iter()
        .fold(
            || vec![0.0f64; 3 * nn],
            |mut v_loc, c_idx| {
                let start = c_idx * chunk_size;
                let end = (start + chunk_size).min(pts.len());
                let mut active_idx = Vec::with_capacity(n);
                let mut active_val = Vec::with_capacity(n);
                let mut active_grad = Vec::<[f64; 3]>::with_capacity(n);
                let mut phi_p = Vec::with_capacity(n);

                for gp in &pts[start..end] {
                    let w = gp.weight;
                    if w <= 0.0 {
                        continue;
                    }
                    let rg = gp.coords;
                    active_idx.clear();
                    active_val.clear();
                    active_grad.clear();

                    for sh in &basis.shells {
                        let dx = rg[0] - sh.center[0];
                        let dy = rg[1] - sh.center[1];
                        let dz = rg[2] - sh.center[2];
                        let r2 = dx * dx + dy * dy + dz * dz;
                        let comps = sh.components();
                        let mut c_sum = 0.0f64;
                        let mut dc_sum = 0.0f64;
                        for prim in &sh.primitives {
                            let e = (-prim.exponent * r2).exp();
                            if e < 1e-22 {
                                continue;
                            }
                            let c = prim.coeff * prim.norm * e;
                            c_sum += c;
                            dc_sum += -2.0 * prim.exponent * c;
                        }
                        if c_sum.abs() < 1e-18 && dc_sum.abs() < 1e-18 {
                            continue;
                        }
                        let lead_norm = sh.primitives.first().map(|p| p.norm).unwrap_or(1.0);
                        for (ia, &ca) in comps.iter().enumerate() {
                            let scale = if lead_norm == 0.0 {
                                1.0
                            } else {
                                sh.primitive_norm_for(0, ca) / lead_norm
                            };
                            let (px, dpx) = pow_d0_d1(dx, ca[0]);
                            let (py, dpy) = pow_d0_d1(dy, ca[1]);
                            let (pz, dpz) = pow_d0_d1(dz, ca[2]);
                            let ang = px * py * pz;
                            let val = scale * ang * c_sum;
                            let gx = scale * (dpx * py * pz * c_sum + ang * dx * dc_sum);
                            let gy = scale * (px * dpy * pz * c_sum + ang * dy * dc_sum);
                            let gz = scale * (px * py * dpz * c_sum + ang * dz * dc_sum);
                            if val.abs() > 1e-16
                                || gx.abs() > 1e-16
                                || gy.abs() > 1e-16
                                || gz.abs() > 1e-16
                            {
                                active_idx.push(sh.ao_offset + ia);
                                active_val.push(val);
                                active_grad.push([gx, gy, gz]);
                            }
                        }
                    }

                    let m = active_idx.len();
                    if m == 0 {
                        continue;
                    }

                    phi_p.clear();
                    let mut rho_t = 0.0f64;
                    let mut grad_rho_t = [0.0f64; 3];
                    let mut tau_t = 0.0f64;
                    for i in 0..m {
                        let mu = active_idx[i];
                        let row = &p_tot.data[mu * n..(mu + 1) * n];
                        let mut s = 0.0f64;
                        let mut sg = [0.0f64; 3];
                        for j in 0..m {
                            let p_ij = row[active_idx[j]];
                            s += p_ij * active_val[j];
                            if is_mgga {
                                let gj = active_grad[j];
                                sg[0] += p_ij * gj[0];
                                sg[1] += p_ij * gj[1];
                                sg[2] += p_ij * gj[2];
                            }
                        }
                        phi_p.push(s);
                        rho_t += active_val[i] * s;
                        grad_rho_t[0] += 2.0 * active_grad[i][0] * s;
                        grad_rho_t[1] += 2.0 * active_grad[i][1] * s;
                        grad_rho_t[2] += 2.0 * active_grad[i][2] * s;
                        if is_mgga {
                            tau_t += dot3(active_grad[i], sg);
                        }
                    }

                    if rho_t < 1e-15 {
                        continue;
                    }
                    let rho_s = 0.5 * rho_t;
                    let g_ss = 0.25 * dot3(grad_rho_t, grad_rho_t);
                    let tau_s = 0.5 * tau_t.max(0.0);
                    let out = eval_xc_spin_mgga(func, rho_s, rho_s, g_ss, g_ss, g_ss, tau_s, tau_s);

                    let u_scale = out.v_gamma_aa + 0.5 * out.v_gamma_ab;
                    let u_vec = [
                        u_scale * grad_rho_t[0],
                        u_scale * grad_rho_t[1],
                        u_scale * grad_rho_t[2],
                    ];
                    let half_wv = 0.5 * w * out.v_rho_a;
                    let half_w_vtau = if is_mgga { 0.5 * w * out.v_tau_a } else { 0.0 };

                    let z_vec: Vec<f64> = (0..m)
                        .map(|i| half_wv * active_val[i] + w * dot3(u_vec, active_grad[i]))
                        .collect();

                    for i in 0..m {
                        let mu = active_idx[i];
                        let r_mu = centers[mu];
                        let phi_i = active_val[i];
                        let z_i = z_vec[i];
                        let gi = active_grad[i];
                        for j in (i + 1)..m {
                            let nu = active_idx[j];
                            let r_nu = centers[nu];
                            let rab = [r_mu[0] - r_nu[0], r_mu[1] - r_nu[1], r_mu[2] - r_nu[2]];
                            if rab[0] == 0.0 && rab[1] == 0.0 && rab[2] == 0.0 {
                                continue;
                            }
                            let mut elem = z_i * active_val[j] + phi_i * z_vec[j];
                            if half_w_vtau != 0.0 {
                                elem += half_w_vtau * dot3(gi, active_grad[j]);
                            }
                            let f = 0.5 * elem;
                            let fp = 0.5 * w * phi_i * active_val[j];
                            let c0 = f * (rab[1] * rg[2] - rab[2] * rg[1])
                                + fp * (rab[1] * u_vec[2] - rab[2] * u_vec[1]);
                            let c1 = f * (rab[2] * rg[0] - rab[0] * rg[2])
                                + fp * (rab[2] * u_vec[0] - rab[0] * u_vec[2]);
                            let c2 = f * (rab[0] * rg[1] - rab[1] * rg[0])
                                + fp * (rab[0] * u_vec[1] - rab[1] * u_vec[0]);
                            v_loc[mu * n + nu] += c0;
                            v_loc[nu * n + mu] -= c0;
                            v_loc[nn + mu * n + nu] += c1;
                            v_loc[nn + nu * n + mu] -= c1;
                            v_loc[2 * nn + mu * n + nu] += c2;
                            v_loc[2 * nn + nu * n + mu] -= c2;
                        }
                    }
                }
                v_loc
            },
        )
        .reduce(
            || vec![0.0f64; 3 * nn],
            |mut a, b| {
                for i in 0..a.len() {
                    a[i] += b[i];
                }
                a
            },
        );

    let mut mats = [
        Matrix2D::zeros(n, n),
        Matrix2D::zeros(n, n),
        Matrix2D::zeros(n, n),
    ];
    for q in 0..3 {
        mats[q].data.copy_from_slice(&vxc_flat[q * nn..(q + 1) * nn]);
    }
    mats
}

/// GPU-accelerated wrapper around `compute_giao_vxc_ao` for LDA/GGA/Hybrid/RSH functionals.
fn compute_giao_vxc_ao_with_gpu(
    basis: &BasisSet,
    p_tot: &Matrix2D,
    func: XcFunctional,
    grid: &MolecularGrid,
    use_gpu: bool,
) -> ([Matrix2D; 3], usize, usize) {
    let func_id = func.gpu_func_id();
    if use_gpu && (0..=8).contains(&func_id) && calchem_cuda::is_cuda_available() {
        let n = basis.n_ao;
        let nn = n * n;
        let mut ao_centers = vec![0.0f64; n * 3];
        let mut gpu_shells = Vec::with_capacity(basis.shells.len());
        let mut gpu_prims = Vec::new();
        let mut gpu_comps = Vec::new();
        for sh in &basis.shells {
            let comps = sh.components();
            let prim_start = gpu_prims.len() as i32;
            let comp_start = gpu_comps.len() as i32;
            let mut min_exp = f64::INFINITY;
            for prim in &sh.primitives {
                min_exp = min_exp.min(prim.exponent);
                gpu_prims.push(AoPrimGpu {
                    exponent: prim.exponent,
                    weighted_norm: prim.coeff * prim.norm,
                });
            }
            let r2_cutoff = if min_exp.is_finite() && min_exp > 0.0 {
                (52.0 / min_exp).max(1.0)
            } else {
                0.0
            };
            let lead_norm = sh.primitives.first().map(|p| p.norm).unwrap_or(1.0);
            for (ia, &ca) in comps.iter().enumerate() {
                let mu = sh.ao_offset + ia;
                ao_centers[3 * mu] = sh.center[0];
                ao_centers[3 * mu + 1] = sh.center[1];
                ao_centers[3 * mu + 2] = sh.center[2];
                let scale = if lead_norm == 0.0 {
                    1.0
                } else {
                    sh.primitive_norm_for(0, ca) / lead_norm
                };
                gpu_comps.push(AoCompGpu {
                    scale,
                    lx: ca[0] as i32,
                    ly: ca[1] as i32,
                    lz: ca[2] as i32,
                    _pad: 0,
                });
            }
            gpu_shells.push(AoShellGpu {
                center: sh.center,
                r2_cutoff,
                ao_offset: sh.ao_offset as i32,
                n_funcs: comps.len() as i32,
                prim_start,
                n_prims: sh.primitives.len() as i32,
                comp_start,
                atom_index: sh.atom_index as i32,
            });
        }
        let mut pt_coords = Vec::with_capacity(grid.points.len() * 3);
        let mut pt_weights = Vec::with_capacity(grid.points.len());
        for gp in &grid.points {
            if gp.weight > 0.0 {
                pt_coords.push(gp.coords[0]);
                pt_coords.push(gp.coords[1]);
                pt_coords.push(gp.coords[2]);
                pt_weights.push(gp.weight);
            }
        }
        let mut vxc_flat = vec![0.0f64; 3 * nn];
        if calchem_cuda::compute_giao_vxc_rks_gpu(
            &gpu_shells,
            &gpu_prims,
            &gpu_comps,
            &ao_centers,
            &pt_coords,
            &pt_weights,
            &p_tot.data,
            n,
            func_id,
            &mut vxc_flat,
        ) {
            let mut mats = [
                Matrix2D::zeros(n, n),
                Matrix2D::zeros(n, n),
                Matrix2D::zeros(n, n),
            ];
            for q in 0..3 {
                mats[q].data.copy_from_slice(&vxc_flat[q * nn..(q + 1) * nn]);
            }
            return (mats, 1, 0);
        }
        return (compute_giao_vxc_ao(basis, p_tot, func, grid), 0, 1);
    }
    (compute_giao_vxc_ao(basis, p_tot, func, grid), 0, 0)
}

/// Evaluates the exact-exchange antisymmetric response operator
/// $G^{\text{asym}}(P^{\text{asym}}) = -\frac{1}{2} [c_{\text{HF}} K^{\text{asym}}(P) + c_{\text{LR}} K^{\text{asym}}_\omega(P)]$.
fn eval_g_asym_with_gpu(
    basis: &BasisSet,
    p_asym: &Matrix2D,
    c_hf: f64,
    lr_exx: Option<(f64, f64)>,
    screen_threshold: f64,
    cosx_gpu: Option<&CosxEngine>,
    direct_gpu: Option<&DirectFockEngine>,
) -> Matrix2D {
    let n = basis.n_ao;
    let mut out = Matrix2D::zeros(n, n);
    if c_hf != 0.0 {
        let k = if let Some(cx) = cosx_gpu {
            let mut ka = cx.build_k_batch_general(
                &[p_asym.data.as_slice()],
                &[true],
                None,
                screen_threshold.max(1e-10),
            );
            Matrix2D {
                rows: n,
                cols: n,
                data: ka.pop().unwrap_or_else(|| vec![0.0f64; n * n]),
            }
        } else if let Some(df) = direct_gpu {
            let (_, _, mut ka) = df.build_tddft_response_batch(
                basis,
                &[],
                std::slice::from_ref(p_asym),
                false,
                true,
                None,
                screen_threshold,
            );
            ka.pop().unwrap_or_else(|| Matrix2D::zeros(n, n))
        } else {
            compute_k_antisym_ao(basis, p_asym, None, screen_threshold)
        };
        let scale = -0.5 * c_hf;
        for i in 0..out.data.len() {
            out.data[i] += scale * k.data[i];
        }
    }
    if let Some((c_lr, omega)) = lr_exx {
        if c_lr != 0.0 {
            let k_lr = if let Some(cx) = cosx_gpu {
                let mut ka = cx.build_k_batch_general(
                    &[p_asym.data.as_slice()],
                    &[true],
                    Some(omega),
                    screen_threshold.max(1e-10),
                );
                Matrix2D {
                    rows: n,
                    cols: n,
                    data: ka.pop().unwrap_or_else(|| vec![0.0f64; n * n]),
                }
            } else if let Some(df) = direct_gpu {
                let (_, _, mut ka) = df.build_tddft_response_batch(
                    basis,
                    &[],
                    std::slice::from_ref(p_asym),
                    false,
                    true,
                    Some(omega),
                    screen_threshold,
                );
                ka.pop().unwrap_or_else(|| Matrix2D::zeros(n, n))
            } else {
                compute_k_antisym_ao(basis, p_asym, Some(omega), screen_threshold)
            };
            let scale = -0.5 * c_lr;
            for i in 0..out.data.len() {
                out.data[i] += scale * k_lr.data[i];
            }
        }
    }
    out
}

/// Evaluates the exact-exchange antisymmetric response operator
/// $G^{\text{asym}}(P^{\text{asym}}) = -\frac{1}{2} [c_{\text{HF}} K^{\text{asym}}(P) + c_{\text{LR}} K^{\text{asym}}_\omega(P)]$.
#[allow(dead_code)]
fn eval_g_asym(
    basis: &BasisSet,
    p_asym: &Matrix2D,
    c_hf: f64,
    lr_exx: Option<(f64, f64)>,
    screen_threshold: f64,
) -> Matrix2D {
    eval_g_asym_with_gpu(basis, p_asym, c_hf, lr_exx, screen_threshold, None, None)
}

/// Solves a small real linear system using Gaussian elimination with partial pivoting (for DIIS).
fn solve_linear_system(n: usize, mut a: Vec<f64>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    for col in 0..n {
        let mut pivot_row = col;
        let mut max_val = a[col * n + col].abs();
        for r in (col + 1)..n {
            let v = a[r * n + col].abs();
            if v > max_val {
                max_val = v;
                pivot_row = r;
            }
        }
        if max_val < 1e-18 {
            return None;
        }
        if pivot_row != col {
            for j in col..n {
                a.swap(col * n + j, pivot_row * n + j);
            }
            b.swap(col, pivot_row);
        }
        let piv = a[col * n + col];
        for r in (col + 1)..n {
            let factor = a[r * n + col] / piv;
            a[r * n + col] = 0.0;
            for j in (col + 1)..n {
                a[r * n + j] -= factor * a[col * n + j];
            }
            b[r] -= factor * b[col];
        }
    }
    let mut x = vec![0.0f64; n];
    for r in (0..n).rev() {
        let mut s = b[r];
        for j in (r + 1)..n {
            s -= a[r * n + j] * x[j];
        }
        x[r] = s / a[r * n + r];
    }
    Some(x)
}

/// Computes closed-shell GIAO NMR shielding tensors from an already converged wavefunction.
#[allow(clippy::too_many_arguments)]
pub fn compute_giao_nmr_from_wfn(
    mol: &Molecule,
    basis: &BasisSet,
    wf: &ScfWavefunction,
    scf_opts: &ScfOptions,
    method: VibMethod,
    grid: Option<&MolecularGrid>,
    engines: &ScfReusableEngines,
    tol: f64,
    max_iter: usize,
) -> Result<(NmrResult, usize, f64, usize, usize), CalcError> {
    compute_giao_nmr_from_wfn_with_cpks_hooks(
        mol, basis, wf, scf_opts, method, grid, engines, tol, max_iter, None, None,
    )
}

/// Variant of `compute_giao_nmr_from_wfn` accepting optional imaginary-CPKS warm-start `seed_u`
/// and periodic checkpoint callback `on_iter(iter, max_residual_inf, u_vecs)`.
#[allow(clippy::too_many_arguments)]
pub fn compute_giao_nmr_from_wfn_with_cpks_hooks(
    mol: &Molecule,
    basis: &BasisSet,
    wf: &ScfWavefunction,
    scf_opts: &ScfOptions,
    method: VibMethod,
    grid: Option<&MolecularGrid>,
    engines: &ScfReusableEngines,
    tol: f64,
    max_iter: usize,
    seed_u: Option<&[Vec<f64>]>,
    mut on_iter: Option<&mut dyn FnMut(usize, f64, &[Vec<f64>])>,
) -> Result<(NmrResult, usize, f64, usize, usize), CalcError> {
    let xc = match method {
        VibMethod::Rhf => None,
        VibMethod::Rks(f) => Some(f),
        VibMethod::Uhf | VibMethod::Uks(_) => {
            return Err(CalcError::UnsupportedMethod(
                "GIAO NMR currently supports closed-shell RHF/RKS".into(),
            ));
        }
    };

    let n_ao = basis.n_ao;
    let n_mo = wf.n_mo;
    let stride = wf.mo_row_stride().ok_or_else(|| {
        CalcError::InvalidMolecule("Wavefunction MO coefficient buffer has inconsistent stride".into())
    })?;
    let (n_occ, n_beta) = basis.validate_rhf_valence(mol)?;
    if n_occ != n_beta || n_mo < n_occ {
        return Err(CalcError::UnsupportedMethod(
            "Closed-shell GIAO NMR requires balanced valence orbitals and n_mo >= n_occ".into(),
        ));
    }
    let n_virt = n_mo - n_occ;
    let n_vo = n_virt * n_occ;

    let mut c_occ = vec![0.0f64; n_ao * n_occ];
    let mut c_virt = vec![0.0f64; n_ao * n_virt];
    for mu in 0..n_ao {
        let src_row = &wf.mo_coefficients[mu * stride..(mu + 1) * stride];
        c_occ[mu * n_occ..(mu + 1) * n_occ].copy_from_slice(&src_row[..n_occ]);
        if n_virt > 0 {
            c_virt[mu * n_virt..(mu + 1) * n_virt].copy_from_slice(&src_row[n_occ..n_occ + n_virt]);
        }
    }
    let c_occ_t = mat_transpose(n_ao, n_occ, &c_occ);
    let c_virt_t = mat_transpose(n_ao, n_virt, &c_virt);
    let eps_occ = &wf.mo_energies[..n_occ];
    let eps_virt = &wf.mo_energies[n_occ..n_mo];

    // Total closed-shell density P = 2 * C_occ * C_occ^T (stored in wf.density_alpha by RHF/RKS)
    let p_tot = Matrix2D {
        rows: n_ao,
        cols: n_ao,
        data: wf.density_alpha.clone(),
    };

    let (c_hf, lr_exx) = match xc {
        None => (1.0, None),
        Some(func) => {
            let c = func.exact_exchange_fraction();
            let lr = func.range_separated_params().map(|(_a, b, w)| (b, w));
            (c, lr)
        }
    };

    let screen_tol = 1e-12_f64;
    let use_gpu = scf_opts.use_gpu;
    let mut op_gpu_k = 0usize;
    let mut op_gpu_fb = 0usize;

    let t_nmr_p0 = std::time::Instant::now();
    // 1) One-electron GIAO overlap & core Hamiltonian derivatives
    let s_b = compute_giao_overlap_ao(basis);
    let h_b = compute_giao_hcore_ao(basis, mol);
    let t_nmr_1e = t_nmr_p0.elapsed().as_secs_f64();

    // 2) Two-electron GIAO skeleton Coulomb + exact exchange derivatives
    //    Use GPU RIJCOSX when engines.cosx + engines.rij + GPU are active; else GPU/CPU exact 4c.
    let cosx_gpu = if use_gpu { engines.cosx.as_deref() } else { None };
    let (j_b, k_b_full) = if let Some(cx) = cosx_gpu {
        if let Some(res) = cx.build_giao_2e_jk_rijcosx(
            basis,
            &p_tot,
            engines.rij.as_deref(),
            None,
            screen_tol.max(1e-10),
        ) {
            res
        } else {
            let (j, k, gk, gfb) = compute_giao_2e_jk_ao_with_gpu(basis, &p_tot, None, screen_tol, use_gpu);
            op_gpu_k += gk;
            op_gpu_fb += gfb;
            (j, k)
        }
    } else {
        let (j, k, gk, gfb) = compute_giao_2e_jk_ao_with_gpu(basis, &p_tot, None, screen_tol, use_gpu);
        op_gpu_k += gk;
        op_gpu_fb += gfb;
        (j, k)
    };
    let k_b_lr = lr_exx.map(|(_, omega)| {
        if let Some(cx) = cosx_gpu {
            if let Some((_, klr)) = cx.build_giao_2e_jk_rijcosx(
                basis,
                &p_tot,
                engines.rij.as_deref(),
                Some(omega),
                screen_tol.max(1e-10),
            ) {
                return klr;
            }
        }
        let (_, klr, gk, gfb) = compute_giao_2e_jk_ao_with_gpu(basis, &p_tot, Some(omega), screen_tol, use_gpu);
        op_gpu_k += gk;
        op_gpu_fb += gfb;
        klr
    });
    let t_nmr_2e = t_nmr_p0.elapsed().as_secs_f64();

    // 3) DFT XC GIAO phase derivative (GPU-accelerated for LDA/GGA/Hybrid/RSH)
    let vxc_b = if let Some(func) = xc {
        let g = grid.ok_or_else(|| {
            CalcError::InvalidMolecule("DFT GIAO NMR requires a molecular integration grid".into())
        })?;
        let (mats, vk, vfb) = compute_giao_vxc_ao_with_gpu(basis, &p_tot, func, g, use_gpu);
        op_gpu_k += vk;
        op_gpu_fb += vfb;
        Some(mats)
    } else {
        None
    };
    let t_nmr_vxc = t_nmr_p0.elapsed().as_secs_f64();

    // Assemble skeleton Fock derivative F^[B_q] (imaginary coefficient)
    let mut f_skel = [
        Matrix2D::zeros(n_ao, n_ao),
        Matrix2D::zeros(n_ao, n_ao),
        Matrix2D::zeros(n_ao, n_ao),
    ];
    for q in 0..3 {
        for i in 0..f_skel[q].data.len() {
            let mut v = h_b[q].data[i] + j_b[q].data[i] - 0.5 * c_hf * k_b_full[q].data[i];
            if let (Some((c_lr, _)), Some(ref klr)) = (lr_exx, &k_b_lr) {
                v -= 0.5 * c_lr * klr[q].data[i];
            }
            if let Some(ref vxc) = vxc_b {
                v += vxc[q].data[i];
            }
            f_skel[q].data[i] = v;
        }
    }

    // Occupied-occupied block U_{oo} = -0.5 * S_{oo} and corresponding AO density P_{oo}
    let mut p_oo = [
        Matrix2D::zeros(n_ao, n_ao),
        Matrix2D::zeros(n_ao, n_ao),
        Matrix2D::zeros(n_ao, n_ao),
    ];
    let mut q_rhs: [Vec<f64>; 3] = [
        vec![0.0f64; n_vo],
        vec![0.0f64; n_vo],
        vec![0.0f64; n_vo],
    ];

    let has_exx = c_hf != 0.0 || lr_exx.is_some_and(|(c_lr, _)| c_lr != 0.0);
    let direct_gpu = if has_exx && use_gpu && cosx_gpu.is_none() {
        Some(DirectFockEngine::new_with_gpu(basis, screen_tol, true))
    } else {
        None
    };

    for q in 0..3 {
        let s_oo = project_mo(n_ao, n_occ, n_occ, &c_occ_t, &s_b[q].data, &c_occ);
        // p_oo = -2.0 * C_o * S_oo * C_o^T
        let tmp = gemm_nn(n_ao, n_occ, n_occ, &c_occ, &s_oo);
        let p_oo_data = gemm_nn(n_ao, n_ao, n_occ, &tmp, &c_occ_t);
        p_oo[q].data.fill(0.0);
        for i in 0..p_oo_data.len() {
            p_oo[q].data[i] = -2.0 * p_oo_data[i];
        }
    }

    // Batch-evaluate G_asym(P_oo[0..3]) in ONE GPU call instead of 3 separate launches!
    let g_oo_all: Option<Vec<Matrix2D>> = if n_vo > 0 && has_exx {
        if let Some(cx) = cosx_gpu {
            let p_refs: Vec<&[f64]> = p_oo.iter().map(|p| p.data.as_slice()).collect();
            let anti_flags = [true; 3];
            let mut g_acc: Vec<Matrix2D> = (0..3).map(|_| Matrix2D::zeros(n_ao, n_ao)).collect();
            if c_hf != 0.0 {
                let ks = cx.build_k_batch_general(&p_refs, &anti_flags, None, screen_tol.max(1e-10));
                let scale = -0.5 * c_hf;
                for (g, k) in g_acc.iter_mut().zip(ks.iter()) {
                    for (dst, &kv) in g.data.iter_mut().zip(k.iter()) {
                        *dst += scale * kv;
                    }
                }
            }
            if let Some((c_lr, omega)) = lr_exx {
                if c_lr != 0.0 {
                    let ks = cx.build_k_batch_general(&p_refs, &anti_flags, Some(omega), screen_tol.max(1e-10));
                    let scale = -0.5 * c_lr;
                    for (g, k) in g_acc.iter_mut().zip(ks.iter()) {
                        for (dst, &kv) in g.data.iter_mut().zip(k.iter()) {
                            *dst += scale * kv;
                        }
                    }
                }
            }
            Some(g_acc)
        } else if let Some(ref df) = direct_gpu {
            let mut g_acc: Vec<Matrix2D> = (0..3).map(|_| Matrix2D::zeros(n_ao, n_ao)).collect();
            if c_hf != 0.0 {
                let (_, _, ks) = df.build_tddft_response_batch(basis, &[], &p_oo, false, true, None, screen_tol);
                let scale = -0.5 * c_hf;
                for (g, k) in g_acc.iter_mut().zip(ks.iter()) {
                    for (dst, &kv) in g.data.iter_mut().zip(k.data.iter()) {
                        *dst += scale * kv;
                    }
                }
            }
            if let Some((c_lr, omega)) = lr_exx {
                if c_lr != 0.0 {
                    let (_, _, ks) = df.build_tddft_response_batch(basis, &[], &p_oo, false, true, Some(omega), screen_tol);
                    let scale = -0.5 * c_lr;
                    for (g, k) in g_acc.iter_mut().zip(ks.iter()) {
                        for (dst, &kv) in g.data.iter_mut().zip(k.data.iter()) {
                            *dst += scale * kv;
                        }
                    }
                }
            }
            Some(g_acc)
        } else {
            Some(
                p_oo.iter()
                    .map(|p| eval_g_asym_with_gpu(basis, p, c_hf, lr_exx, screen_tol, None, None))
                    .collect(),
            )
        }
    } else {
        None
    };

    for q in 0..3 {
        if n_vo > 0 {
            let mut f_vo = project_mo(n_ao, n_virt, n_occ, &c_virt_t, &f_skel[q].data, &c_occ);
            let s_vo = project_mo(n_ao, n_virt, n_occ, &c_virt_t, &s_b[q].data, &c_occ);
            if let Some(ref g_oos) = g_oo_all {
                let g_oo_vo = project_mo(n_ao, n_virt, n_occ, &c_virt_t, &g_oos[q].data, &c_occ);
                for idx in 0..n_vo {
                    f_vo[idx] += g_oo_vo[idx];
                }
            }
            for a in 0..n_virt {
                for i in 0..n_occ {
                    let idx = a * n_occ + i;
                    q_rhs[q][idx] = f_vo[idx] - eps_occ[i] * s_vo[idx];
                }
            }
        }
    }

    // Solve purely imaginary 3-RHS CPKS for U_{vo}^{(q)}
    let mut denom = vec![0.0f64; n_vo];
    for a in 0..n_virt {
        for i in 0..n_occ {
            let d = eps_virt[a] - eps_occ[i];
            denom[a * n_occ + i] = if d.abs() < 1e-12 { 1e-12 } else { d };
        }
    }

    let mut u_vo: [Vec<f64>; 3] = [
        vec![0.0f64; n_vo],
        vec![0.0f64; n_vo],
        vec![0.0f64; n_vo],
    ];
    let seeded = seed_u.is_some_and(|s| s.len() == 3 && s.iter().all(|v| v.len() == n_vo));
    if let Some(seed) = seed_u {
        if seeded {
            for q in 0..3 {
                u_vo[q].copy_from_slice(&seed[q]);
            }
        }
    }
    if !seeded {
        for q in 0..3 {
            for idx in 0..n_vo {
                u_vo[q][idx] = -q_rhs[q][idx] / denom[idx];
            }
        }
    }

    let mut iterations = 1usize;
    let mut max_res_inf = 0.0f64;

    if has_exx && n_vo > 0 {
        let mut hist_u: [Vec<Vec<f64>>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut hist_r: [Vec<Vec<f64>>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let diis_max = 8usize;
        let mut converged = [false; 3];

        let eff_tol = if cosx_gpu.is_some() { tol.max(1e-6) } else { tol };
        for it in 1..=max_iter {
            iterations = it;
            max_res_inf = 0.0;

            // Build P_vo(U) for all unconverged axes and batch-evaluate K_asym in ONE GPU call!
            let active_qs: Vec<usize> = (0..3).filter(|&q| !converged[q]).collect();
            let p_vos: Vec<Matrix2D> = active_qs
                .iter()
                .map(|&q| {
                    let cv_u = gemm_nn(n_ao, n_occ, n_virt, &c_virt, &u_vo[q]);
                    let half = gemm_nn(n_ao, n_ao, n_occ, &cv_u, &c_occ_t);
                    let mut p_vo = Matrix2D::zeros(n_ao, n_ao);
                    for r in 0..n_ao {
                        for c in 0..n_ao {
                            p_vo.data[r * n_ao + c] = 2.0 * (half[r * n_ao + c] - half[c * n_ao + r]);
                        }
                    }
                    p_vo
                })
                .collect();
            let g_vos: Vec<Matrix2D> = if let Some(cx) = cosx_gpu {
                let p_refs: Vec<&[f64]> = p_vos.iter().map(|p| p.data.as_slice()).collect();
                let anti_flags = vec![true; active_qs.len()];
                let mut g_acc: Vec<Matrix2D> = (0..active_qs.len())
                    .map(|_| Matrix2D::zeros(n_ao, n_ao))
                    .collect();
                if c_hf != 0.0 {
                    let ks = cx.build_k_batch_general(&p_refs, &anti_flags, None, screen_tol.max(1e-10));
                    let scale = -0.5 * c_hf;
                    for (g, k) in g_acc.iter_mut().zip(ks.iter()) {
                        for (dst, &kv) in g.data.iter_mut().zip(k.iter()) {
                            *dst += scale * kv;
                        }
                    }
                }
                if let Some((c_lr, omega)) = lr_exx {
                    if c_lr != 0.0 {
                        let ks = cx.build_k_batch_general(&p_refs, &anti_flags, Some(omega), screen_tol.max(1e-10));
                        let scale = -0.5 * c_lr;
                        for (g, k) in g_acc.iter_mut().zip(ks.iter()) {
                            for (dst, &kv) in g.data.iter_mut().zip(k.iter()) {
                                *dst += scale * kv;
                            }
                        }
                    }
                }
                g_acc
            } else if let Some(ref df) = direct_gpu {
                let mut g_acc: Vec<Matrix2D> = (0..active_qs.len())
                    .map(|_| Matrix2D::zeros(n_ao, n_ao))
                    .collect();
                if c_hf != 0.0 {
                    let (_, _, ks) = df.build_tddft_response_batch(
                        basis,
                        &[],
                        &p_vos,
                        false,
                        true,
                        None,
                        screen_tol,
                    );
                    let scale = -0.5 * c_hf;
                    for (g, k) in g_acc.iter_mut().zip(ks.iter()) {
                        for (dst, &kv) in g.data.iter_mut().zip(k.data.iter()) {
                            *dst += scale * kv;
                        }
                    }
                }
                if let Some((c_lr, omega)) = lr_exx {
                    if c_lr != 0.0 {
                        let (_, _, ks) = df.build_tddft_response_batch(
                            basis,
                            &[],
                            &p_vos,
                            false,
                            true,
                            Some(omega),
                            screen_tol,
                        );
                        let scale = -0.5 * c_lr;
                        for (g, k) in g_acc.iter_mut().zip(ks.iter()) {
                            for (dst, &kv) in g.data.iter_mut().zip(k.data.iter()) {
                                *dst += scale * kv;
                            }
                        }
                    }
                }
                g_acc
            } else {
                p_vos
                    .iter()
                    .map(|p_vo| {
                        eval_g_asym_with_gpu(basis, p_vo, c_hf, lr_exx, screen_tol, None, None)
                    })
                    .collect()
            };

            for (&q, g_vo) in active_qs.iter().zip(g_vos.iter()) {
                let g_vo_mo = project_mo(n_ao, n_virt, n_occ, &c_virt_t, &g_vo.data, &c_occ);

                let mut res = vec![0.0f64; n_vo];
                let mut r_inf = 0.0f64;
                for idx in 0..n_vo {
                    let rv = denom[idx] * u_vo[q][idx] + g_vo_mo[idx] + q_rhs[q][idx];
                    res[idx] = rv;
                    r_inf = r_inf.max(rv.abs());
                }
                max_res_inf = max_res_inf.max(r_inf);
                if r_inf < eff_tol {
                    converged[q] = true;
                    continue;
                }

                let step: Vec<f64> = (0..n_vo).map(|idx| -res[idx] / denom[idx]).collect();
                hist_u[q].push(u_vo[q].clone());
                hist_r[q].push(step);
                if hist_u[q].len() > diis_max {
                    hist_u[q].remove(0);
                    hist_r[q].remove(0);
                }

                let m = hist_u[q].len();
                if m >= 2 {
                    let dim = m + 1;
                    let mut b = vec![0.0f64; dim * dim];
                    let mut rhs = vec![0.0f64; dim];
                    for i in 0..m {
                        b[i * dim + m] = -1.0;
                        b[m * dim + i] = -1.0;
                        for j in i..m {
                            let mut dot = 0.0f64;
                            for k in 0..n_vo {
                                dot += hist_r[q][i][k] * hist_r[q][j][k];
                            }
                            b[i * dim + j] = dot;
                            b[j * dim + i] = dot;
                        }
                    }
                    rhs[m] = -1.0;
                    if let Some(coeffs) = solve_linear_system(dim, b, rhs) {
                        let mut next_u = vec![0.0f64; n_vo];
                        for i in 0..m {
                            let ci = coeffs[i];
                            for k in 0..n_vo {
                                next_u[k] += ci * (hist_u[q][i][k] + hist_r[q][i][k]);
                            }
                        }
                        u_vo[q] = next_u;
                        continue;
                    }
                }
                // Fallback plain Jacobi step
                for k in 0..n_vo {
                    u_vo[q][k] += hist_r[q][m - 1][k];
                }
            }

            let all_conv = converged.iter().all(|&c| c);
            if let Some(ref mut cb) = on_iter {
                if it % 5 == 0 || all_conv {
                    cb(it, max_res_inf, &u_vo);
                }
            }
            if all_conv {
                break;
            }
        }
    } else if let Some(ref mut cb) = on_iter {
        cb(iterations, max_res_inf, &u_vo);
    }

    // Total first-order antisymmetric density P^(B_q) = P_oo + P_vo
    let mut p_b: [Matrix2D; 3] = [
        p_oo[0].clone(),
        p_oo[1].clone(),
        p_oo[2].clone(),
    ];
    if n_vo > 0 {
        for q in 0..3 {
            let cv_u = gemm_nn(n_ao, n_occ, n_virt, &c_virt, &u_vo[q]);
            let half = gemm_nn(n_ao, n_ao, n_occ, &cv_u, &c_occ_t);
            for r in 0..n_ao {
                for c in 0..n_ao {
                    p_b[q].data[r * n_ao + c] += 2.0 * (half[r * n_ao + c] - half[c * n_ao + r]);
                }
            }
        }
    }

    let t_nmr_cpks = t_nmr_p0.elapsed().as_secs_f64();
    // Assemble per-atom shielding tensors in ppm (parallel across atoms!)
    let atoms_out: Vec<_> = mol
        .atoms
        .par_iter()
        .enumerate()
        .map(|(atom_idx, atom)| {
            let h_dia = compute_giao_diamagnetic_ao(basis, atom.position_bohr);
            let h_pso = compute_giao_pso_ao(basis, atom.position_bohr);
            let h_pso_phase = compute_giao_pso_phase_ao(basis, atom.position_bohr);

            let mut dia_ppm = [[0.0f64; 3]; 3];
            let mut para_ppm = [[0.0f64; 3]; 3];
            for alpha in 0..3 {
                for beta in 0..3 {
                    let d_mat = &h_dia[alpha * 3 + beta];
                    let pp_mat = &h_pso_phase[alpha * 3 + beta];
                    let mut s_d = 0.0f64;
                    let mut s_pp = 0.0f64;
                    for i in 0..p_tot.data.len() {
                        s_d += p_tot.data[i] * d_mat.data[i];
                        s_pp += p_tot.data[i] * pp_mat.data[i];
                    }
                    dia_ppm[alpha][beta] = 0.5 * ALPHA_FS_SQ_PPM * s_d;

                    let mut s_p = 0.0f64;
                    for i in 0..p_b[beta].data.len() {
                        s_p += p_b[beta].data[i] * h_pso[alpha].data[i];
                    }
                    para_ppm[alpha][beta] = -ALPHA_FS_SQ_PPM * (s_p - s_pp);
                }
            }

            build_atom_nmr_shielding(atom_idx, &atom.symbol, dia_ppm, para_ppm, None)
        })
        .collect();
    if std::env::var_os("CALCHEM_PROFILE").is_some() {
        eprintln!(
            "[nmr_prof] 1e={t_nmr_1e:.2}s 2e={:.2}s vxc={:.2}s cpks={:.2}s shield={:.2}s",
            t_nmr_2e - t_nmr_1e,
            t_nmr_vxc - t_nmr_2e,
            t_nmr_cpks - t_nmr_vxc,
            t_nmr_p0.elapsed().as_secs_f64() - t_nmr_cpks,
        );
    }

    if let Some(ref df) = direct_gpu {
        let (dk, dfb) = df.gpu_telemetry();
        op_gpu_k += dk;
        op_gpu_fb += dfb;
    }
    let method_name = match xc {
        None => "RHF".to_string(),
        Some(f) => format!("{f:?}").to_uppercase(),
    };
    let nmr = NmrResult {
        method: method_name,
        basis: basis.name.clone(),
        gauge_origin: "GIAO".to_string(),
        atoms: atoms_out,
        gpu_kernel_invocations: op_gpu_k,
        gpu_fallback_invocations: op_gpu_fb,
    };

    Ok((nmr, iterations, max_res_inf, op_gpu_k, op_gpu_fb))
}

/// Runs tight SCF (gas phase or PCM/SMD) followed by closed-shell GIAO NMR shielding analysis.
pub fn compute_giao_nmr(
    mol: &Molecule,
    basis_name: &str,
    method: VibMethod,
    scf_opts: &ScfOptions,
    grid_level: GridLevel,
    solvation: Option<&SolvationOptions>,
) -> Result<NmrOutput, CalcError> {
    let ne = mol.nelectron()?;
    if matches!(method, VibMethod::Uhf | VibMethod::Uks(_)) {
        return Err(CalcError::UnsupportedMethod(
            "GIAO NMR currently supports closed-shell RHF/RKS".into(),
        ));
    }
    if mol.multiplicity != 1 || ne % 2 != 0 {
        return Err(CalcError::UnsupportedMethod(
            "Closed-shell GIAO NMR requires multiplicity=1 and even electron count".into(),
        ));
    }

    let basis = BasisSet::from_name(basis_name, mol)?;
    let xc_opt = method.xc_functional();
    let grid_opt = xc_opt.map(|_| MolecularGrid::build_for_basis(mol, &basis, grid_level));

    let mut tight_scf = scf_opts.clone();
    if tight_scf.use_cosx {
        tight_scf.conv_energy = tight_scf.conv_energy.min(1e-9);
        tight_scf.conv_density = tight_scf.conv_density.min(1e-8);
    } else {
        tight_scf.conv_energy = tight_scf.conv_energy.min(1e-11);
        tight_scf.conv_density = tight_scf.conv_density.min(1e-10);
    }
    if tight_scf.max_iter >= 10 && tight_scf.max_iter <= 100 {
        tight_scf.max_iter = 150;
    }

    let (wf, engines, solv_e_opt) = if let Some(solv_opts) = solvation {
        let (solv_res, engines) = run_scrf_solvated_only_with_grid_and_engines(
            mol,
            &basis,
            &tight_scf,
            solv_opts,
            xc_opt,
            grid_opt.as_ref(),
        )?;
        (solv_res.wavefunction, engines, Some(solv_res.solvated_energy))
    } else {
        match xc_opt {
            None => {
                let (wf, engines) = rhf_with_guess_with_engines(mol, &basis, &tight_scf, None)?;
                (wf, engines, None)
            }
            Some(func) => {
                let g = grid_opt.as_ref().expect("grid built for RKS");
                let (wf, engines) =
                    rks_with_grid_and_guess_with_engines(mol, &basis, func, g, &tight_scf, None)?;
                (wf, engines, None)
            }
        }
    };

    let mut summary = ScfSummary::from(&wf);
    if let Some(se) = solv_e_opt {
        summary.total_energy_hartree = se;
    }

    let (mut nmr, iters, max_r, op_k, op_fb) = compute_giao_nmr_from_wfn(
        mol,
        &basis,
        &wf,
        &tight_scf,
        method,
        grid_opt.as_ref(),
        &engines,
        1e-9,
        100,
    )?;
    let eng_k = engines
        .rij
        .as_ref()
        .map_or(0, |r| r.gpu_kernel_invocations.load(Ordering::Relaxed))
        + engines
            .cosx
            .as_ref()
            .map_or(0, |c| c.gpu_kernel_invocations());
    let eng_fb = engines
        .rij
        .as_ref()
        .map_or(0, |r| r.gpu_fallback_invocations.load(Ordering::Relaxed))
        + engines
            .cosx
            .as_ref()
            .map_or(0, |c| c.gpu_fallback_invocations());
    let gpu_k = op_k + eng_k;
    let gpu_fb = op_fb + eng_fb;
    nmr.gpu_kernel_invocations = gpu_k;
    nmr.gpu_fallback_invocations = gpu_fb;

    Ok(NmrOutput {
        nmr,
        scf_summary: summary,
        cpks_iterations: iters,
        max_residual_inf: max_r,
        gpu_kernel_invocations: gpu_k,
        gpu_fallback_invocations: gpu_fb,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use calchem_model::Atom;

    fn water(shift_ang: [f64; 3]) -> Molecule {
        Molecule::new(
            vec![
                Atom::from_angstrom("O", [shift_ang[0], shift_ang[1], 0.1173 + shift_ang[2]])
                    .unwrap(),
                Atom::from_angstrom(
                    "H",
                    [shift_ang[0], 0.7572 + shift_ang[1], -0.4692 + shift_ang[2]],
                )
                .unwrap(),
                Atom::from_angstrom(
                    "H",
                    [shift_ang[0], -0.7572 + shift_ang[1], -0.4692 + shift_ang[2]],
                )
                .unwrap(),
            ],
            0,
            1,
        )
    }

    #[test]
    fn test_h2o_rhf_giao_nmr_translation_invariance() {
        let mut scf_opts = ScfOptions::default();
        scf_opts.use_gpu = false;
        scf_opts.density_fitting = false;
        scf_opts.use_cosx = false;
        scf_opts.conv_energy = 1e-12;
        scf_opts.conv_density = 1e-11;

        let out1 = compute_giao_nmr(
            &water([0.0, 0.0, 0.0]),
            "sto-3g",
            VibMethod::Rhf,
            &scf_opts,
            GridLevel::Fine,
            None,
        )
        .unwrap();
        let out2 = compute_giao_nmr(
            &water([5.0, -3.0, 7.0]),
            "sto-3g",
            VibMethod::Rhf,
            &scf_opts,
            GridLevel::Fine,
            None,
        )
        .unwrap();

        let mut max_diff = 0.0f64;
        for (a1, a2) in out1.nmr.atoms.iter().zip(out2.nmr.atoms.iter()) {
            let d = (a1.isotropic_ppm - a2.isotropic_ppm).abs();
            max_diff = max_diff.max(d);
            eprintln!(
                "RHF {} iso1={:.8} iso2={:.8} diff={:.3e} (dia={:.4} para={:.4})",
                a1.symbol,
                a1.isotropic_ppm,
                a2.isotropic_ppm,
                d,
                a1.diamagnetic_iso_ppm,
                a1.paramagnetic_iso_ppm
            );
        }
        assert!(
            max_diff < 1e-6,
            "RHF GIAO NMR not translation invariant: max_diff={max_diff:.3e} ppm"
        );
    }

    #[test]
    fn test_h2o_b3lyp_giao_nmr_translation_invariance() {
        let mut scf_opts = ScfOptions::default();
        scf_opts.use_gpu = false;
        scf_opts.density_fitting = false;
        scf_opts.use_cosx = false;
        scf_opts.conv_energy = 1e-12;
        scf_opts.conv_density = 1e-11;

        let out1 = compute_giao_nmr(
            &water([0.0, 0.0, 0.0]),
            "sto-3g",
            VibMethod::Rks(XcFunctional::B3lyp),
            &scf_opts,
            GridLevel::Fine,
            None,
        )
        .unwrap();
        let out2 = compute_giao_nmr(
            &water([5.0, -3.0, 7.0]),
            "sto-3g",
            VibMethod::Rks(XcFunctional::B3lyp),
            &scf_opts,
            GridLevel::Fine,
            None,
        )
        .unwrap();

        let mut max_diff = 0.0f64;
        for (a1, a2) in out1.nmr.atoms.iter().zip(out2.nmr.atoms.iter()) {
            let d = (a1.isotropic_ppm - a2.isotropic_ppm).abs();
            max_diff = max_diff.max(d);
            eprintln!(
                "B3LYP {} iso1={:.8} iso2={:.8} diff={:.3e} (dia={:.4} para={:.4})",
                a1.symbol,
                a1.isotropic_ppm,
                a2.isotropic_ppm,
                d,
                a1.diamagnetic_iso_ppm,
                a1.paramagnetic_iso_ppm
            );
        }
        assert!(
            max_diff < 1e-5,
            "B3LYP GIAO NMR not translation invariant: max_diff={max_diff:.3e} ppm"
        );
    }
}
