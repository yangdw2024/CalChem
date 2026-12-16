//! Furche–Ahlrichs (2002) Analytical Nuclear Gradient for Closed-Shell Singlet
//! TDA / CIS and Full Linear-Response TD-DFT / TDHF (Gas Phase & LR-PCM / SMD).
//!
//! Implements the exact 4-step Lagrangian formalism (*J. Chem. Phys.* **2002**, *117*, 7433;
//! Scalmani et al., *J. Chem. Phys.* **2006**, *124*, 094107 for continuum solvation):
//! 1. Unrelaxed difference density $T$ and transition densities $R^+, R^-$ from $(X, Y)$
//!    normalized to $X^T X - Y^T Y = 1$ (with $Y = 0$ for TDA / CIS).
//! 2. Lagrangian orbital-rotation RHS $L_{ia}$ (including exact 3rd-order XC kernel $g_{\text{xc}}[R^+, R^+]$
//!    and LR-PCM/SMD coupling) and Z-vector solver $(A+B)_{\text{GS}} Z = -L$ via preconditioned
//!    conjugate gradient (PCG) to $\|r\|_\infty < 10^{-8}$.
//! 3. Relaxed difference density $P^\Delta = T + Z$, excited density $P_{\text{ex}} = P_0 + P^\Delta$,
//!    and complete energy-weighted density $W^{\text{ex}}$ ($oo, vv, ov$ blocks).
//! 4. Explicit nuclear derivatives across `1e + Pulay + 4c / RI-J / COSX + XC(v/f/g + Becke weights)
//!    + wB97X-D D2 + LR-PCM/SMD` on both CPU and CUDA GPU.

use std::sync::atomic::Ordering;
use std::sync::Arc;

use calchem_basis::BasisSet;
use calchem_dft::{
    eval_gxc_matrix_rks, tddft_xc_nuclear_gradient, FxcKernel, MolecularGrid, XcFunctional,
};
use calchem_int::screening::SchwarzScreening;
use calchem_int::{
    compute_sparse_eri, compute_sparse_eri_with_omega, CosxEngine, CosxGridPoint, DirectFockEngine,
    IntegralOptions, RiJEngine, SparseSymmetricEri,
};
use calchem_model::{CalcError, CosxGridLevel, Molecule, ScfOptions};
use calchem_scf::ScfReusableEngines;
use calchem_solv::{
    build_lr_pcm_kernel, compute_pcm_tddft_gradients_with_solver,
    LrPcmKernel, SolvationOptions, SolvationResponseMode,
};
use calchem_tddft::TddftResult;
use calchem_tensor::{matmul, transpose, Matrix2D};
use rayon::prelude::*;

use crate::derivatives::{
    contract_eri_derivative_quartet_all_centers, contract_one_electron_gradient,
};
use crate::{check_geometry, to_matrix, try_gpu_grad4c};

/// Configuration options for excited-state analytical nuclear gradients.
#[derive(Debug, Clone)]
pub struct TddftGradOptions {
    /// 1-based singlet target root index (`1` = $S_1$, `2` = $S_2$, ...).
    pub root: usize,
    /// Infinity-norm residual convergence tolerance for the Z-vector equation $(A+B)Z = -L$.
    pub z_tol: f64,
    /// Maximum PCG iterations for the Z-vector linear solve.
    pub z_max_iter: usize,
    /// Enable CUDA GPU acceleration across 2e response, Fxc, RI-J, COSX, and 4c gradient kernels.
    pub use_gpu: bool,
    /// Optional continuum solvation setup `(SolvationOptions, SolvationResponseMode)`.
    pub solvation: Option<(SolvationOptions, SolvationResponseMode)>,
}

impl Default for TddftGradOptions {
    fn default() -> Self {
        Self {
            root: 1,
            z_tol: 1e-9,
            z_max_iter: 120,
            use_gpu: false,
            solvation: None,
        }
    }
}

/// Complete output of a Furche–Ahlrichs excited-state analytical nuclear gradient evaluation.
#[derive(Debug, Clone)]
pub struct TddftGradResult {
    /// Total excited-state analytical Cartesian gradient $\nabla E_{\text{ex}}$ (Eh/Bohr).
    pub gradient: Vec<[f64; 3]>,
    pub ground_energy_hartree: f64,
    pub excitation_energy_hartree: f64,
    pub total_energy_hartree: f64,
    pub root: usize,
    pub state_label: String,
    pub z_iterations: usize,
    pub z_residual_inf: f64,
    /// Relaxed excited-state total AO density $P_{\text{ex}} = P_0 + T + Z$.
    pub relaxed_density_total: Matrix2D,
    pub gpu_kernel_invocations: usize,
    pub gpu_fallback_invocations: usize,
}

#[inline]
fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

#[inline]
fn inf_norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x.abs()).fold(0.0f64, f64::max)
}

/// Transforms an OV vector `u` (`n_occ * n_virt`) into symmetric AO matrix
/// $D_{\text{sym}} = \frac{1}{2}(D + D^T)$ where $D = C_o U C_v^T$.
fn ov_to_ao_sym(
    u: &[f64],
    c_occ: &Matrix2D,
    c_virt_t: &Matrix2D,
    n_occ: usize,
    n_virt: usize,
    use_gpu: bool,
    linalg_counters: &mut calchem_scf::GpuLinalgCounters,
) -> Matrix2D {
    let mut u_mat = Matrix2D::zeros(n_occ, n_virt);
    u_mat.data.copy_from_slice(u);
    let t = calchem_scf::gpu_matmul(c_occ, &u_mat, use_gpu, linalg_counters);
    let d = calchem_scf::gpu_matmul(&t, c_virt_t, use_gpu, linalg_counters);
    let n = d.rows;
    let mut d_sym = Matrix2D::zeros(n, n);
    for i in 0..n {
        for j in i..n {
            let s = 0.5 * (d.get(i, j) + d.get(j, i));
            d_sym.set(i, j, s);
            d_sym.set(j, i, s);
        }
    }
    d_sym
}

/// Transforms an OV vector `u` (`n_occ * n_virt`) into antisymmetric AO matrix
/// $D_{\text{anti}} = \frac{1}{2}(D - D^T)$ where $D = C_o U C_v^T$.
fn ov_to_ao_anti(
    u: &[f64],
    c_occ: &Matrix2D,
    c_virt_t: &Matrix2D,
    n_occ: usize,
    n_virt: usize,
    use_gpu: bool,
    linalg_counters: &mut calchem_scf::GpuLinalgCounters,
) -> Matrix2D {
    let mut u_mat = Matrix2D::zeros(n_occ, n_virt);
    u_mat.data.copy_from_slice(u);
    let t = calchem_scf::gpu_matmul(c_occ, &u_mat, use_gpu, linalg_counters);
    let d = calchem_scf::gpu_matmul(&t, c_virt_t, use_gpu, linalg_counters);
    let n = d.rows;
    let mut d_anti = Matrix2D::zeros(n, n);
    for i in 0..n {
        for j in (i + 1)..n {
            let a = 0.5 * (d.get(i, j) - d.get(j, i));
            d_anti.set(i, j, a);
            d_anti.set(j, i, -a);
        }
    }
    d_anti
}

fn build_cosx_engine_for_grid(
    mol: &Molecule,
    basis: &BasisSet,
    level: CosxGridLevel,
    use_gpu: bool,
) -> Arc<CosxEngine> {
    let g = MolecularGrid::build_cosx(mol, basis, level);
    let pts: Vec<CosxGridPoint> = g
        .points
        .iter()
        .map(|gp| CosxGridPoint {
            coords: gp.coords,
            weight: gp.weight,
            raw_weight: gp.raw_weight,
            host_atom: gp.host_atom,
        })
        .collect();
    Arc::new(CosxEngine::new(basis, &pts, use_gpu))
}

fn accumulate_cosx_becke(
    mol: &Molecule,
    becke_terms: &[(usize, [f64; 3], f64, f64)],
    grad: &mut [[f64; 3]],
) {
    let n_atoms = mol.atoms.len();
    if becke_terms.is_empty() {
        return;
    }
    let chunk_sz = becke_terms
        .len()
        .div_ceil(rayon::current_num_threads().max(1))
        .max(512);
    let g_becke = becke_terms
        .par_chunks(chunk_sz)
        .fold(
            || vec![[0.0; 3]; n_atoms],
            |mut local_g, ch| {
                for &(host, coords, raw_w, f_tot) in ch {
                    calchem_dft::grid::becke_weight_nuclear_gradient(
                        mol,
                        host,
                        coords,
                        raw_w,
                        &mut local_g,
                        f_tot,
                    );
                }
                local_g
            },
        )
        .reduce(
            || vec![[0.0; 3]; n_atoms],
            |mut a, b| {
                for i in 0..n_atoms {
                    for q in 0..3 {
                        a[i][q] += b[i][q];
                    }
                }
                a
            },
        );
    for a in 0..n_atoms {
        for q in 0..3 {
            grad[a][q] += g_becke[a][q];
        }
    }
}

fn shell_pair_max_abs(basis: &BasisSet, mat: &Matrix2D) -> Vec<f64> {
    let n_shells = basis.shells.len();
    let mut out = vec![0.0f64; n_shells * n_shells];
    for i in 0..n_shells {
        let si = &basis.shells[i];
        for j in i..n_shells {
            let sj = &basis.shells[j];
            let mut mx = 0.0f64;
            for a in si.ao_offset..si.ao_offset + si.n_functions() {
                for b in sj.ao_offset..sj.ao_offset + sj.n_functions() {
                    mx = mx.max(mat.get(a, b).abs());
                }
            }
            out[i * n_shells + j] = mx;
            out[j * n_shells + i] = mx;
        }
    }
    out
}

/// Evaluates the exact Furche–Ahlrichs (2002) analytical nuclear gradient for a closed-shell
/// singlet excited state computed by `calchem-tddft` (TDA/CIS or Full LR-TDDFT/TDHF),
/// supporting both gas-phase and LR-PCM/SMD continuum solvation on CPU or CUDA GPU.
pub fn tddft_excited_gradient(
    mol: &Molecule,
    basis: &BasisSet,
    td_res: &TddftResult,
    xc_and_grid: Option<(XcFunctional, &MolecularGrid)>,
    opts: &TddftGradOptions,
    reused_engines: Option<&ScfReusableEngines>,
) -> Result<TddftGradResult, CalcError> {
    if opts.root == 0 {
        return Err(CalcError::InvalidMolecule(
            "Excited-state --root must be a 1-based positive integer (>= 1)".into(),
        ));
    }
    if !opts.z_tol.is_finite() || opts.z_tol <= 0.0 || opts.z_max_iter == 0 {
        return Err(CalcError::InvalidMolecule(
            "Z-vector solver requires finite positive z_tol and z_max_iter >= 1".into(),
        ));
    }
    let wfn = &td_res.scf_wavefunction;
    if !wfn.converged {
        return Err(CalcError::NotConverged {
            iterations: wfn.iterations,
            delta_e: 0.0,
            rms_d: 0.0,
        });
    }
    if mol.multiplicity != 1 {
        return Err(CalcError::UnsupportedMethod(
            "Analytical excited-state gradients currently require a closed-shell singlet reference"
                .into(),
        ));
    }
    let n_ao = basis.n_ao;
    let mo_stride = if wfn.n_ao != n_ao
        || wfn.mo_energies.len() != wfn.n_mo
        || wfn.density_alpha.len() != n_ao * n_ao
    {
        None
    } else {
        wfn.mo_row_stride()
    };
    let Some(mo_stride) = mo_stride else {
        return Err(CalcError::InvalidMolecule(
            "Wavefunction MO/AO dimensions inconsistent with basis".into(),
        ));
    };
    check_geometry(mol, basis)?;

    let target_state = td_res
        .states
        .iter()
        .find(|st| st.multiplicity == 1 && st.manifold_index == opts.root)
        .ok_or_else(|| {
            CalcError::InvalidMolecule(format!(
                "Requested singlet root S{} not found in TD-DFT result (available singlet roots: {})",
                opts.root,
                td_res.states.iter().filter(|s| s.multiplicity == 1).count()
            ))
        })?;

    let n_occ = td_res.n_occ;
    let n_virt = td_res.n_virt;
    let n_mo = wfn.n_mo;
    let n_ov = n_occ * n_virt;
    if n_occ + n_virt != n_mo || n_ov == 0 {
        return Err(CalcError::InvalidMolecule(format!(
            "Inconsistent TD-DFT MO dimensions: n_occ={n_occ}, n_virt={n_virt}, n_mo={n_mo}"
        )));
    }
    if target_state.amplitude_x.len() != n_ov || target_state.amplitude_y.len() != n_ov {
        return Err(CalcError::InvalidMolecule(format!(
            "Target state {} missing full (X, Y) excitation vectors (got {}, expected {})",
            target_state.label,
            target_state.amplitude_x.len(),
            n_ov
        )));
    }

    let n_atoms = mol.atoms.len();
    let p0 = to_matrix(&wfn.density_alpha, n_ao);
    let omega_eh = target_state.excitation_energy_hartree;

    if n_atoms == 1 {
        return Ok(TddftGradResult {
            gradient: vec![[0.0; 3]],
            ground_energy_hartree: td_res.ground_energy_hartree,
            excitation_energy_hartree: omega_eh,
            total_energy_hartree: td_res.ground_energy_hartree + omega_eh,
            root: opts.root,
            state_label: target_state.label.clone(),
            z_iterations: 0,
            z_residual_inf: 0.0,
            relaxed_density_total: p0,
            gpu_kernel_invocations: 0,
            gpu_fallback_invocations: 0,
        });
    }

    // ------------------------------------------------------------------------
    // Step 1: Extract C_occ, C_virt, normalize (X, Y), build T, R+, R-
    // ------------------------------------------------------------------------
    let mut c_occ = Matrix2D::zeros(n_ao, n_occ);
    let mut c_virt = Matrix2D::zeros(n_ao, n_virt);
    for mu in 0..n_ao {
        let row = &wfn.mo_coefficients[mu * mo_stride..mu * mo_stride + n_mo];
        for i in 0..n_occ {
            c_occ.set(mu, i, row[i]);
        }
        for a in 0..n_virt {
            c_virt.set(mu, a, row[n_occ + a]);
        }
    }
    let c_occ_t = transpose(&c_occ);
    let c_virt_t = transpose(&c_virt);

    let mut x_vec = target_state.amplitude_x.clone();
    let mut y_vec = if td_res.tda {
        vec![0.0; n_ov]
    } else {
        target_state.amplitude_y.clone()
    };
    let norm2 = dot_slice(&x_vec, &x_vec) - dot_slice(&y_vec, &y_vec);
    if !norm2.is_finite() || norm2 <= 1e-12 {
        return Err(CalcError::LinearAlgebra(format!(
            "Invalid TD-DFT Casida norm <X|X> - <Y|Y> = {norm2:.3e} for {}",
            target_state.label
        )));
    }
    let inv_norm = 1.0 / norm2.sqrt();
    for v in &mut x_vec {
        *v *= inv_norm;
    }
    for v in &mut y_vec {
        *v *= inv_norm;
    }

    let p_vec: Vec<f64> = x_vec.iter().zip(&y_vec).map(|(&x, &y)| x + y).collect();
    let m_vec: Vec<f64> = x_vec.iter().zip(&y_vec).map(|(&x, &y)| x - y).collect();

    // Unrelaxed difference density T_vv and T_oo
    let mut t_vv = Matrix2D::zeros(n_virt, n_virt);
    for a in 0..n_virt {
        for b in a..n_virt {
            let mut s = 0.0;
            for i in 0..n_occ {
                let ia = i * n_virt + a;
                let ib = i * n_virt + b;
                s += 0.5 * (p_vec[ia] * p_vec[ib] + m_vec[ia] * m_vec[ib]);
            }
            t_vv.set(a, b, s);
            t_vv.set(b, a, s);
        }
    }
    let mut t_oo = Matrix2D::zeros(n_occ, n_occ);
    for i in 0..n_occ {
        for j in i..n_occ {
            let mut s = 0.0;
            for a in 0..n_virt {
                let ia = i * n_virt + a;
                let ja = j * n_virt + a;
                s -= 0.5 * (p_vec[ia] * p_vec[ja] + m_vec[ia] * m_vec[ja]);
            }
            t_oo.set(i, j, s);
            t_oo.set(j, i, s);
        }
    }

    let t_ao_vv = matmul(&matmul(&c_virt, &t_vv), &c_virt_t);
    let t_ao_oo = matmul(&matmul(&c_occ, &t_oo), &c_occ_t);
    let mut t_ao = Matrix2D::zeros(n_ao, n_ao);
    for idx in 0..(n_ao * n_ao) {
        t_ao.data[idx] = t_ao_vv.data[idx] + t_ao_oo.data[idx];
    }

    let mut linalg_counters = calchem_scf::GpuLinalgCounters::default();
    let r_plus = ov_to_ao_sym(&p_vec, &c_occ, &c_virt_t, n_occ, n_virt, opts.use_gpu, &mut linalg_counters);
    let r_minus = ov_to_ao_anti(&m_vec, &c_occ, &c_virt_t, n_occ, n_virt, opts.use_gpu, &mut linalg_counters);

    // ------------------------------------------------------------------------
    // Step 2: Prepare 2e, Fxc, g_xc, and LR-PCM response operators
    // ------------------------------------------------------------------------
    let (c_hf, lr_beta, lr_omega) = match xc_and_grid {
        None => (1.0, 0.0, None),
        Some((func, _)) => {
            if let Some((alpha, beta, omega)) = func.range_separated_params() {
                (alpha, beta, Some(omega))
            } else {
                (func.exact_exchange_fraction(), 0.0, None)
            }
        }
    };
    let has_c_hf = c_hf.abs() > 1e-15;
    let need_lr_eri = lr_omega.is_some() && lr_beta.abs() > 1e-15;
    let has_exx = has_c_hf || need_lr_eri;

    let use_rij = wfn.density_fitting;
    let use_cosx = wfn.use_cosx;
    let scf_probe = ScfOptions {
        density_fitting: use_rij,
        use_cosx,
        cosx_grid: wfn.cosx_grid,
        use_gpu: opts.use_gpu,
        jfit_basis: wfn.diagnostics.jfit_basis,
        ..Default::default()
    };
    let use_direct = calchem_scf::should_use_direct(basis, &scf_probe);

    let rij_opt: Option<Arc<RiJEngine>> = if use_rij {
        if let Some(existing) = reused_engines.and_then(|e| e.rij.as_ref()) {
            Some(Arc::clone(existing))
        } else {
            Some(Arc::new(RiJEngine::with_basis_for_gradient(
                mol,
                basis,
                opts.use_gpu,
                wfn.diagnostics.jfit_basis,
            )?))
        }
    } else {
        None
    };

    let cosx_scf_opt: Option<Arc<CosxEngine>> = if use_cosx && has_exx {
        if let Some(existing) = reused_engines.and_then(|e| e.cosx.as_ref()) {
            Some(Arc::clone(existing))
        } else {
            Some(build_cosx_engine_for_grid(
                mol,
                basis,
                wfn.cosx_grid,
                opts.use_gpu,
            ))
        }
    } else {
        None
    };

    let cosx_td_opt: Option<Arc<CosxEngine>> = if use_cosx && has_exx {
        let td_grid = td_res.td_cosx_grid.unwrap_or(wfn.cosx_grid);
        if td_grid == wfn.cosx_grid {
            cosx_scf_opt.as_ref().map(Arc::clone)
        } else if td_grid == CosxGridLevel::Coarse {
            if let Some(existing_c) = reused_engines.and_then(|e| e.cosx_coarse.as_ref()) {
                Some(Arc::clone(existing_c))
            } else {
                Some(build_cosx_engine_for_grid(
                    mol,
                    basis,
                    CosxGridLevel::Coarse,
                    opts.use_gpu,
                ))
            }
        } else {
            Some(build_cosx_engine_for_grid(mol, basis, td_grid, opts.use_gpu))
        }
    } else {
        None
    };

    let base_rij_k = rij_opt
        .as_ref()
        .map_or(0, |r| r.gpu_kernel_invocations.load(Ordering::Relaxed));
    let base_rij_fb = rij_opt
        .as_ref()
        .map_or(0, |r| r.gpu_fallback_invocations.load(Ordering::Relaxed));
    let same_cosx = match (&cosx_scf_opt, &cosx_td_opt) {
        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
        _ => false,
    };
    let base_cosx_k = cosx_scf_opt.as_ref().map_or(0, |c| c.gpu_kernel_invocations())
        + if same_cosx {
            0
        } else {
            cosx_td_opt.as_ref().map_or(0, |c| c.gpu_kernel_invocations())
        };
    let base_cosx_fb = cosx_scf_opt.as_ref().map_or(0, |c| c.gpu_fallback_invocations())
        + if same_cosx {
            0
        } else {
            cosx_td_opt.as_ref().map_or(0, |c| c.gpu_fallback_invocations())
        };

    let need_direct_j = use_direct && rij_opt.is_none();
    let need_direct_k = use_direct && has_exx && cosx_scf_opt.is_none();
    let direct_thresh = 1e-12_f64;
    let direct_opt: Option<DirectFockEngine> = if need_direct_j || need_direct_k {
        Some(DirectFockEngine::new_with_gpu(
            basis,
            direct_thresh,
            opts.use_gpu,
        ))
    } else {
        None
    };
    let eri_opt: Option<SparseSymmetricEri> = if !use_direct {
        Some(compute_sparse_eri(basis))
    } else {
        None
    };
    let eri_lr_opt: Option<SparseSymmetricEri> = if !use_direct && need_lr_eri {
        Some(compute_sparse_eri_with_omega(
            basis,
            &IntegralOptions::default(),
            lr_omega,
        ))
    } else {
        None
    };

    // Fxc kernels for SCF grid (Z-vector & H+[T]) and TD grid (if TD downgraded Fine -> Medium)
    let owned_grid_td: Option<MolecularGrid> = xc_and_grid.and_then(|(_, g_scf)| {
        let td_lvl = td_res.td_fxc_grid.unwrap_or(g_scf.level);
        if td_lvl != g_scf.level {
            Some(MolecularGrid::build_for_basis(mol, basis, td_lvl))
        } else {
            None
        }
    });
    let fxc_scf_opt: Option<FxcKernel> = xc_and_grid.map(|(func, g_scf)| {
        FxcKernel::new_with_gpu_channels(basis, g_scf, func, &p0, opts.use_gpu, false)
    });
    let fxc_td_owned: Option<FxcKernel> = match (xc_and_grid, &owned_grid_td) {
        (Some((func, _)), Some(g_td)) => Some(FxcKernel::new_with_gpu_channels(
            basis,
            g_td,
            func,
            &p0,
            opts.use_gpu,
            false,
        )),
        _ => None,
    };
    let fxc_td_ref: Option<&FxcKernel> = fxc_td_owned.as_ref().or(fxc_scf_opt.as_ref());

    // LR-PCM kernels: static eps_0 for ground-state Z-vector/T, dynamic eps_resp for R+
    let mut pcm_gs_opt: Option<LrPcmKernel> = None;
    let mut pcm_td_owned: Option<LrPcmKernel> = None;
    let mut pcm_resp_eps: Option<f64> = None;
    if let Some((ref solv_opts, resp_mode)) = opts.solvation {
        let (k_gs, _) = build_lr_pcm_kernel(
            mol,
            basis,
            solv_opts,
            SolvationResponseMode::Equilibrium,
        )?;
        pcm_gs_opt = Some(k_gs);
        if resp_mode == SolvationResponseMode::Equilibrium {
            pcm_resp_eps = Some(solv_opts.solvent.epsilon);
        } else {
            let (k_td, eps_r) = build_lr_pcm_kernel(mol, basis, solv_opts, resp_mode)?;
            pcm_td_owned = Some(k_td);
            pcm_resp_eps = Some(eps_r);
        }
    }
    let pcm_td_ref: Option<&LrPcmKernel> = pcm_td_owned.as_ref().or(pcm_gs_opt.as_ref());

    let nn = n_ao * n_ao;
    let cosx_resp_thresh = 5e-12_f64;

    // Evaluates H^+[M_sym] = J[M] - 0.5*c_hf*K[M] - 0.5*lr_beta*K_LR[M] + 0.5*V_fxc[M] + V_RF[M].
    let eval_h_plus = |m_sym: &Matrix2D,
                       cosx_opt: Option<&Arc<CosxEngine>>,
                       fxc_opt: Option<&FxcKernel>,
                       pcm_opt: Option<&LrPcmKernel>|
     -> Matrix2D {
        let mut h_ao = Matrix2D::zeros(n_ao, n_ao);

        if use_direct {
            // Coulomb J
            if let Some(ref rij) = rij_opt {
                let j_vec = rij.build_coulomb_batch(basis, std::slice::from_ref(m_sym));
                for idx in 0..nn {
                    h_ao.data[idx] += j_vec[0].data[idx];
                }
            }
            // COSX K
            if let Some(cosx) = cosx_opt {
                if has_c_hf {
                    let k = cosx.build_k_batch_general(
                        &[&m_sym.data],
                        &[false],
                        None,
                        cosx_resp_thresh,
                    );
                    let fac = -0.5 * c_hf;
                    for idx in 0..nn {
                        h_ao.data[idx] += fac * k[0][idx];
                    }
                }
                if need_lr_eri {
                    let kl = cosx.build_k_batch_general(
                        &[&m_sym.data],
                        &[false],
                        lr_omega,
                        cosx_resp_thresh,
                    );
                    let fac = -0.5 * lr_beta;
                    for idx in 0..nn {
                        h_ao.data[idx] += fac * kl[0][idx];
                    }
                }
            }
            // Direct 4c for whichever of J / K is not handled by RI-J / COSX
            let do_dir_j = rij_opt.is_none();
            let do_dir_k_std = has_c_hf && cosx_opt.is_none();
            let do_dir_k_lr = need_lr_eri && cosx_opt.is_none();
            if do_dir_j || do_dir_k_std || do_dir_k_lr {
                let direct = direct_opt.as_ref().expect("DirectFockEngine required");
                if do_dir_j || do_dir_k_std {
                    let (jc, ksc, _) = direct.build_tddft_response_batch(
                        basis,
                        std::slice::from_ref(m_sym),
                        &[],
                        do_dir_j,
                        do_dir_k_std,
                        None,
                        direct_thresh,
                    );
                    if do_dir_j {
                        for idx in 0..nn {
                            h_ao.data[idx] += jc[0].data[idx];
                        }
                    }
                    if do_dir_k_std {
                        let fac = -0.5 * c_hf;
                        for idx in 0..nn {
                            h_ao.data[idx] += fac * ksc[0].data[idx];
                        }
                    }
                }
                if do_dir_k_lr {
                    let (_, klsc, _) = direct.build_tddft_response_batch(
                        basis,
                        std::slice::from_ref(m_sym),
                        &[],
                        false,
                        true,
                        lr_omega,
                        direct_thresh,
                    );
                    let fac = -0.5 * lr_beta;
                    for idx in 0..nn {
                        h_ao.data[idx] += fac * klsc[0].data[idx];
                    }
                }
            }
        } else {
            let eri = eri_opt.as_ref().expect("SparseSymmetricEri required");
            let j_data = eri.contract_rks(&m_sym.data, 0.0);
            for idx in 0..nn {
                h_ao.data[idx] += j_data[idx];
            }
            if has_c_hf {
                let k_data = eri.contract_k_gen(&m_sym.data);
                let fac = -0.5 * c_hf;
                for idx in 0..nn {
                    h_ao.data[idx] += fac * k_data[idx];
                }
            }
            if need_lr_eri {
                let eri_lr = eri_lr_opt.as_ref().expect("LR SparseSymmetricEri required");
                let kl_data = eri_lr.contract_k_gen(&m_sym.data);
                let fac = -0.5 * lr_beta;
                for idx in 0..nn {
                    h_ao.data[idx] += fac * kl_data[idx];
                }
            }
        }

        if let Some(fxc) = fxc_opt {
            let v_fxc = fxc.contract(m_sym, false);
            for idx in 0..nn {
                h_ao.data[idx] += 0.5 * v_fxc.data[idx];
            }
        }
        if let Some(pcm) = pcm_opt {
            let v_ext = pcm.contract_batch(std::slice::from_ref(m_sym));
            for idx in 0..nn {
                h_ao.data[idx] += v_ext[0].data[idx];
            }
        }
        h_ao
    };

    // Evaluates G^-[M_anti] = -2*c_hf*K[M_anti] - 2*lr_beta*K_LR[M_anti].
    let eval_g_minus_td = |m_anti: &Matrix2D| -> Matrix2D {
        let mut gm = Matrix2D::zeros(n_ao, n_ao);
        if !has_exx {
            return gm;
        }
        if use_direct {
            if let Some(ref cosx) = cosx_td_opt {
                if has_c_hf {
                    let ka = cosx.build_k_batch_general(
                        &[&m_anti.data],
                        &[true],
                        None,
                        cosx_resp_thresh,
                    );
                    let fac = -2.0 * c_hf;
                    for idx in 0..nn {
                        gm.data[idx] += fac * ka[0][idx];
                    }
                }
                if need_lr_eri {
                    let kla = cosx.build_k_batch_general(
                        &[&m_anti.data],
                        &[true],
                        lr_omega,
                        cosx_resp_thresh,
                    );
                    let fac = -2.0 * lr_beta;
                    for idx in 0..nn {
                        gm.data[idx] += fac * kla[0][idx];
                    }
                }
            } else {
                let direct = direct_opt.as_ref().expect("DirectFockEngine required");
                let zero_sym = Matrix2D::zeros(n_ao, n_ao);
                if has_c_hf {
                    let (_, _, kac) = direct.build_tddft_response_batch(
                        basis,
                        &[zero_sym.clone()],
                        std::slice::from_ref(m_anti),
                        false,
                        true,
                        None,
                        direct_thresh,
                    );
                    let fac = -2.0 * c_hf;
                    for idx in 0..nn {
                        gm.data[idx] += fac * kac[0].data[idx];
                    }
                }
                if need_lr_eri {
                    let (_, _, klac) = direct.build_tddft_response_batch(
                        basis,
                        &[zero_sym],
                        std::slice::from_ref(m_anti),
                        false,
                        true,
                        lr_omega,
                        direct_thresh,
                    );
                    let fac = -2.0 * lr_beta;
                    for idx in 0..nn {
                        gm.data[idx] += fac * klac[0].data[idx];
                    }
                }
            }
        } else {
            if has_c_hf {
                let eri = eri_opt.as_ref().expect("SparseSymmetricEri required");
                let ka = eri.contract_k_gen(&m_anti.data);
                let fac = -2.0 * c_hf;
                for idx in 0..nn {
                    gm.data[idx] += fac * ka[idx];
                }
            }
            if need_lr_eri {
                let eri_lr = eri_lr_opt.as_ref().expect("LR SparseSymmetricEri required");
                let kla = eri_lr.contract_k_gen(&m_anti.data);
                let fac = -2.0 * lr_beta;
                for idx in 0..nn {
                    gm.data[idx] += fac * kla[idx];
                }
            }
        }
        gm
    };

    let prof = std::env::var_os("CALCHEM_PROFILE").is_some();
    let t_rhs = std::time::Instant::now();
    // Assemble RHS components: H^+_GS[T], V^{g_xc}[R+, R+], G^+_td[R+], G^-_td[R-]
    let h_plus_t = eval_h_plus(
        &t_ao,
        cosx_scf_opt.as_ref(),
        fxc_scf_opt.as_ref(),
        pcm_gs_opt.as_ref(),
    );
    let v_gxc = match xc_and_grid {
        Some((func, g_scf)) => {
            let g_use = owned_grid_td.as_ref().unwrap_or(g_scf);
            eval_gxc_matrix_rks(basis, g_use, func, &p0, &r_plus)
        }
        None => Matrix2D::zeros(n_ao, n_ao),
    };
    let mut g_plus_r = eval_h_plus(&r_plus, cosx_td_opt.as_ref(), fxc_td_ref, pcm_td_ref);
    for v in &mut g_plus_r.data {
        *v *= 4.0;
    }
    let g_minus_r = eval_g_minus_td(&r_minus);

    // Project onto MO blocks needed for L_{ia} and W^{\text{ex}}
    let ht_ov = matmul(&matmul(&c_occ_t, &h_plus_t), &c_virt);
    let gxc_ov = matmul(&matmul(&c_occ_t, &v_gxc), &c_virt);
    let gp_vv = matmul(&matmul(&c_virt_t, &g_plus_r), &c_virt);
    let gp_oo = matmul(&matmul(&c_occ_t, &g_plus_r), &c_occ);
    let gm_vv = matmul(&matmul(&c_virt_t, &g_minus_r), &c_virt);
    let gm_oo = matmul(&matmul(&c_occ_t, &g_minus_r), &c_occ);

    let mut rhs_l = vec![0.0f64; n_ov];
    for i in 0..n_occ {
        for a in 0..n_virt {
            let ia = i * n_virt + a;
            let mut val = 2.0 * ht_ov.get(i, a) + 2.0 * gxc_ov.get(i, a);

            let mut s_gp_v = 0.0;
            let mut s_gm_v = 0.0;
            for b in 0..n_virt {
                let ib = i * n_virt + b;
                s_gp_v += gp_vv.get(a, b) * p_vec[ib];
                s_gm_v += gm_vv.get(a, b) * m_vec[ib];
            }
            let mut s_gp_o = 0.0;
            let mut s_gm_o = 0.0;
            for j in 0..n_occ {
                let ja = j * n_virt + a;
                s_gp_o += gp_oo.get(i, j) * p_vec[ja];
                s_gm_o += gm_oo.get(i, j) * m_vec[ja];
            }
            val += 0.5 * (s_gp_v - s_gp_o + s_gm_v + s_gm_o);
            rhs_l[ia] = val;
        }
    }

    let rhs_sec = t_rhs.elapsed().as_secs_f64();
    let t_pcg = std::time::Instant::now();
    // Orbital energy differences diag[i * n_virt + a] = eps_{n_occ + a} - eps_i
    let mut diag = vec![0.0f64; n_ov];
    for i in 0..n_occ {
        let ei = wfn.mo_energies[i];
        for a in 0..n_virt {
            diag[i * n_virt + a] = wfn.mo_energies[n_occ + a] - ei;
        }
    }

    // Apply (A + B)_GS to an OV vector u, normalizing to unit norm before 2e/Fxc/COSX
    // contractions so Schwarz/COSX/GPU screening thresholds remain scale-invariant even when
    // ||p_dir|| << 1 in late PCG iterations.
    let linalg_cell = std::cell::RefCell::new(calchem_scf::GpuLinalgCounters::default());
    let apply_apb_gs = |u: &[f64]| -> Vec<f64> {
        let u_norm = dot_slice(u, u).sqrt();
        if u_norm < 1e-30 {
            return vec![0.0f64; n_ov];
        }
        let inv_n = 1.0 / u_norm;
        let u_unit: Vec<f64> = u.iter().map(|&v| v * inv_n).collect();
        let d_sym = {
            let mut lc = linalg_cell.borrow_mut();
            ov_to_ao_sym(&u_unit, &c_occ, &c_virt_t, n_occ, n_virt, opts.use_gpu, &mut lc)
        };
        let h_u = eval_h_plus(
            &d_sym,
            cosx_scf_opt.as_ref(),
            fxc_scf_opt.as_ref(),
            pcm_gs_opt.as_ref(),
        );
        let ov = {
            let mut lc = linalg_cell.borrow_mut();
            let tmp = calchem_scf::gpu_matmul(&c_occ_t, &h_u, opts.use_gpu, &mut lc);
            calchem_scf::gpu_matmul(&tmp, &c_virt, opts.use_gpu, &mut lc)
        };
        let mut out = vec![0.0f64; n_ov];
        for idx in 0..n_ov {
            out[idx] = u_norm * (diag[idx] * u_unit[idx] + 4.0 * ov.data[idx]);
        }
        out
    };

    // Solve (A + B)_GS Z = -L via Preconditioned Conjugate Gradient (PCG)
    let mut z_vec = vec![0.0f64; n_ov];
    let mut r_vec: Vec<f64> = rhs_l.iter().map(|&v| -v).collect();
    let mut r_inf = inf_norm(&r_vec);
    let mut z_iters = 0usize;

    let inv_diag: Vec<f64> = diag
        .iter()
        .map(|&d| {
            let denom = if d.abs() < 1e-4 {
                if d >= 0.0 {
                    1e-4
                } else {
                    -1e-4
                }
            } else {
                d
            };
            1.0 / denom
        })
        .collect();

    if r_inf > opts.z_tol {
        let mut s_vec: Vec<f64> = r_vec
            .iter()
            .zip(&inv_diag)
            .map(|(&r, &id)| r * id)
            .collect();
        let mut p_dir = s_vec.clone();
        let mut rz_old = dot_slice(&r_vec, &s_vec);

        let mut best_r_inf = r_inf;
        let mut best_z = z_vec.clone();
        let mut plateau_iters = 0usize;

        for iter in 1..=opts.z_max_iter {
            z_iters = iter;
            let ap = apply_apb_gs(&p_dir);
            let p_ap = dot_slice(&p_dir, &ap);
            if !p_ap.is_finite() || p_ap.abs() < 1e-30 {
                break;
            }
            let alpha = rz_old / p_ap;
            for idx in 0..n_ov {
                z_vec[idx] += alpha * p_dir[idx];
            }
            // Periodically refresh true residual to eliminate floating-point drift
            if iter % 15 == 0 {
                let az = apply_apb_gs(&z_vec);
                for idx in 0..n_ov {
                    r_vec[idx] = -rhs_l[idx] - az[idx];
                }
            } else {
                for idx in 0..n_ov {
                    r_vec[idx] -= alpha * ap[idx];
                }
            }
            r_inf = inf_norm(&r_vec);
            if r_inf < best_r_inf {
                best_r_inf = r_inf;
                best_z.copy_from_slice(&z_vec);
                plateau_iters = 0;
            } else {
                plateau_iters += 1;
            }
            if r_inf <= opts.z_tol {
                break;
            }
            // GPU FxcKernel uses FP32 compute (~1e-7 relative precision); once ||r||_inf < 1e-8
            // and no further reduction occurs for 2 iterations, accept the best iterate cleanly.
            if opts.use_gpu && best_r_inf < 1e-8 && plateau_iters >= 2 {
                z_vec = best_z;
                r_inf = best_r_inf;
                break;
            }
            for idx in 0..n_ov {
                s_vec[idx] = r_vec[idx] * inv_diag[idx];
            }
            let rz_new = dot_slice(&r_vec, &s_vec);
            if !rz_new.is_finite() || rz_old.abs() < 1e-30 {
                break;
            }
            let beta = if iter % 15 == 0 { 0.0 } else { rz_new / rz_old };
            for idx in 0..n_ov {
                p_dir[idx] = s_vec[idx] + beta * p_dir[idx];
            }
            rz_old = rz_new;
        }
    }

    if !r_inf.is_finite() || r_inf > opts.z_tol.max(1e-8) {
        return Err(CalcError::NotConverged {
            iterations: z_iters,
            delta_e: r_inf,
            rms_d: r_inf,
        });
    }

    // ------------------------------------------------------------------------
    // Step 3: Relaxed density P^\Delta = T + Z, P_ex = P_0 + P^\Delta, and W^{ex}
    // ------------------------------------------------------------------------
    let pcg_sec = t_pcg.elapsed().as_secs_f64();
    let z_lc = linalg_cell.into_inner();
    linalg_counters.kernels += z_lc.kernels;
    linalg_counters.fallbacks += z_lc.fallbacks;
    let d_z_sym = ov_to_ao_sym(&z_vec, &c_occ, &c_virt_t, n_occ, n_virt, opts.use_gpu, &mut linalg_counters);
    let mut p_delta = Matrix2D::zeros(n_ao, n_ao);
    let mut p_ex = Matrix2D::zeros(n_ao, n_ao);
    for idx in 0..nn {
        let pd = t_ao.data[idx] + 2.0 * d_z_sym.data[idx];
        p_delta.data[idx] = pd;
        p_ex.data[idx] = p0.data[idx] + pd;
    }

    // H^+_GS[P^\Delta] = H^+_GS[T] + 2 H^+_GS[D_Z^{sym}]
    let h_plus_dz = eval_h_plus(
        &d_z_sym,
        cosx_scf_opt.as_ref(),
        fxc_scf_opt.as_ref(),
        pcm_gs_opt.as_ref(),
    );
    let mut h_plus_pdelta = Matrix2D::zeros(n_ao, n_ao);
    for idx in 0..nn {
        h_plus_pdelta.data[idx] = h_plus_t.data[idx] + 2.0 * h_plus_dz.data[idx];
    }
    let hp_pd_oo = matmul(&matmul(&c_occ_t, &h_plus_pdelta), &c_occ);
    let gxc_oo = matmul(&matmul(&c_occ_t, &v_gxc), &c_occ);

    // W_{oo}
    let mut w_oo = Matrix2D::zeros(n_occ, n_occ);
    for i in 0..n_occ {
        for j in 0..n_occ {
            let mut s = if i == j {
                2.0 * wfn.mo_energies[i]
            } else {
                0.0
            };
            for a in 0..n_virt {
                let ia = i * n_virt + a;
                let ja = j * n_virt + a;
                let ea = wfn.mo_energies[n_occ + a];
                s += 0.5
                    * (omega_eh * (p_vec[ia] * m_vec[ja] + m_vec[ia] * p_vec[ja])
                        - ea * (p_vec[ia] * p_vec[ja] + m_vec[ia] * m_vec[ja]));
            }
            s += 2.0 * hp_pd_oo.get(i, j) + 2.0 * gxc_oo.get(i, j);
            w_oo.set(i, j, s);
        }
    }

    // W_{vv}
    let mut w_vv = Matrix2D::zeros(n_virt, n_virt);
    for a in 0..n_virt {
        for b in 0..n_virt {
            let mut s = 0.0;
            for i in 0..n_occ {
                let ia = i * n_virt + a;
                let ib = i * n_virt + b;
                let ei = wfn.mo_energies[i];
                s += 0.5
                    * (omega_eh * (p_vec[ia] * m_vec[ib] + m_vec[ia] * p_vec[ib])
                        + ei * (p_vec[ia] * p_vec[ib] + m_vec[ia] * m_vec[ib]));
            }
            w_vv.set(a, b, s);
        }
    }

    // W_{ov}
    let mut w_ov = Matrix2D::zeros(n_occ, n_virt);
    for i in 0..n_occ {
        let ei = wfn.mo_energies[i];
        for a in 0..n_virt {
            let mut s = ei * z_vec[i * n_virt + a];
            for j in 0..n_occ {
                let ja = j * n_virt + a;
                s += 0.5 * gp_oo.get(i, j) * p_vec[ja] - 0.5 * gm_oo.get(i, j) * m_vec[ja];
            }
            w_ov.set(i, a, s);
        }
    }

    let w_ao_oo = matmul(&matmul(&c_occ, &w_oo), &c_occ_t);
    let w_ao_vv = matmul(&matmul(&c_virt, &w_vv), &c_virt_t);
    let w_ao_ov = matmul(&matmul(&c_occ, &w_ov), &c_virt_t);
    let mut w_ex = Matrix2D::zeros(n_ao, n_ao);
    for i in 0..n_ao {
        for j in 0..n_ao {
            let val = w_ao_oo.get(i, j)
                + w_ao_vv.get(i, j)
                + w_ao_ov.get(i, j)
                + w_ao_ov.get(j, i);
            w_ex.set(i, j, val);
        }
    }
    // Enforce exact AO symmetry
    for i in 0..n_ao {
        for j in (i + 1)..n_ao {
            let s = 0.5 * (w_ex.get(i, j) + w_ex.get(j, i));
            w_ex.set(i, j, s);
            w_ex.set(j, i, s);
        }
    }

    // ------------------------------------------------------------------------
    // Step 4: Explicit nuclear gradient assembly across all channels
    // ------------------------------------------------------------------------
    let mut gpu_kernel_invocations = 0usize;
    let mut gpu_fallback_invocations = 0usize;

    let mut p_ex_a = p_ex.clone();
    let mut p_delta_a = p_delta.clone();
    for idx in 0..nn {
        p_ex_a.data[idx] *= 0.5;
        p_delta_a.data[idx] *= 0.5;
    }

    // 4a. COSX exchange nuclear gradients (SCF grid for P_ex / P_delta; TD grid for R+ / R-)
    let mut s_bar_total = vec![0.0f64; nn];
    let mut g_cosx_total = vec![[0.0f64; 3]; n_atoms];
    if use_cosx && has_exx {
        if let Some(ref cosx_scf) = cosx_scf_opt {
            let terms_scf = cosx_scf.compute_exchange_gradient_general(
                basis,
                n_atoms,
                &[&p_ex_a.data, &p_delta_a.data],
                &[false, false],
                &[-c_hf, c_hf],
                &[-lr_beta, lr_beta],
                lr_omega,
                1e-12,
            );
            for (dst, &s) in s_bar_total.iter_mut().zip(&terms_scf.s_bar) {
                *dst += s;
            }
            for a in 0..n_atoms {
                for q in 0..3 {
                    g_cosx_total[a][q] += terms_scf.grad_atoms[a][q];
                }
            }
            accumulate_cosx_becke(mol, &terms_scf.becke_terms, &mut g_cosx_total);
        }
        if let Some(ref cosx_td) = cosx_td_opt {
            let terms_td = cosx_td.compute_exchange_gradient_general(
                basis,
                n_atoms,
                &[&r_plus.data, &r_minus.data],
                &[false, true],
                &[-c_hf, -c_hf],
                &[-lr_beta, -lr_beta],
                lr_omega,
                1e-12,
            );
            for (dst, &s) in s_bar_total.iter_mut().zip(&terms_td.s_bar) {
                *dst += s;
            }
            for a in 0..n_atoms {
                for q in 0..3 {
                    g_cosx_total[a][q] += terms_td.grad_atoms[a][q];
                }
            }
            accumulate_cosx_becke(mol, &terms_td.becke_terms, &mut g_cosx_total);
        }
    }

    let t_cosx = std::time::Instant::now();
    // 4b. RI-J Coulomb nuclear gradient via exact polarization identity:
    //     E_J = 0.5 Tr(P_ex J[P_ex]) - 0.5 Tr(P_delta J[P_delta]) + 2 Tr(R+ J[R+])
    let mut g_rij_total = vec![[0.0f64; 3]; n_atoms];
    if let Some(ref rij) = rij_opt {
        let (g_rij_batched, k_rij, fb_rij) = rij.compute_coulomb_gradients_multi_with_telemetry(
            n_atoms,
            basis,
            &[(&p_ex, 1.0), (&p_delta, -1.0), (&r_plus, 4.0)],
        )?;
        gpu_kernel_invocations += k_rij;
        gpu_fallback_invocations += fb_rij;
        for a in 0..n_atoms {
            for q in 0..3 {
                g_rij_total[a][q] += g_rij_batched[a][q];
            }
        }
    }

    // 4c. Exact 4-center Coulomb and/or Exchange nuclear gradient
    let (eff_std_exx, eff_lr_exx, eff_lr_omega) = if use_cosx {
        (0.0, 0.0, None)
    } else {
        (c_hf, lr_beta, lr_omega)
    };
    let need_4c = !use_rij || eff_std_exx.abs() > 1e-15 || eff_lr_exx.abs() > 1e-15;
    let g_2e_total = if need_4c {
        let n_shells = basis.shells.len();
        let screening = SchwarzScreening::new(basis, 1e-11);
        let grad_thresh = 1e-12_f64;
        let mut sig_pairs: Vec<(usize, usize, f64)> = Vec::new();
        for i in 0..n_shells {
            for j in i..n_shells {
                let b = screening.bound(i, j);
                if b >= 1e-11 {
                    sig_pairs.push((i, j, b));
                }
            }
        }
        sig_pairs.sort_by(|a, b| b.2.total_cmp(&a.2));

        let d_pex_max = shell_pair_max_abs(basis, &p_ex);
        let d_pexa_max = shell_pair_max_abs(basis, &p_ex_a);
        let d_pd_max = shell_pair_max_abs(basis, &p_delta);
        let d_pda_max = shell_pair_max_abs(basis, &p_delta_a);

        let mut two_rp = Matrix2D::zeros(n_ao, n_ao);
        let mut sqrt2_rp = Matrix2D::zeros(n_ao, n_ao);
        let mut sqrt2_rm = Matrix2D::zeros(n_ao, n_ao);
        let s2 = std::f64::consts::SQRT_2;
        for idx in 0..nn {
            two_rp.data[idx] = 2.0 * r_plus.data[idx];
            sqrt2_rp.data[idx] = s2 * r_plus.data[idx];
            sqrt2_rm.data[idx] = s2 * r_minus.data[idx];
        }
        let d_2rp_max = shell_pair_max_abs(basis, &two_rp);
        let d_s2rp_max = shell_pair_max_abs(basis, &sqrt2_rp);
        let d_s2rm_max = shell_pair_max_abs(basis, &sqrt2_rm);
        let d_r_spin_max: Vec<f64> = d_s2rp_max
            .iter()
            .zip(&d_s2rm_max)
            .map(|(&a, &b)| a.max(b))
            .collect();

        let gpu_4c_res = if opts.use_gpu {
            let r1 = try_gpu_grad4c(
                basis,
                n_atoms,
                &p_ex,
                &p_ex_a,
                &p_ex_a,
                &d_pex_max,
                &d_pexa_max,
                &sig_pairs,
                !use_rij,
                eff_std_exx,
                eff_lr_exx,
                eff_lr_omega,
                grad_thresh,
            );
            let r2 = r1.as_ref().and_then(|_| {
                try_gpu_grad4c(
                    basis,
                    n_atoms,
                    &p_delta,
                    &p_delta_a,
                    &p_delta_a,
                    &d_pd_max,
                    &d_pda_max,
                    &sig_pairs,
                    !use_rij,
                    eff_std_exx,
                    eff_lr_exx,
                    eff_lr_omega,
                    grad_thresh,
                )
            });
            let r3 = r2.as_ref().and_then(|_| {
                try_gpu_grad4c(
                    basis,
                    n_atoms,
                    &two_rp,
                    &sqrt2_rp,
                    &sqrt2_rm,
                    &d_2rp_max,
                    &d_r_spin_max,
                    &sig_pairs,
                    !use_rij,
                    eff_std_exx,
                    eff_lr_exx,
                    eff_lr_omega,
                    grad_thresh,
                )
            });
            match (r1, r2, r3) {
                (Some((g1, k1)), Some((g2, k2)), Some((g3, k3))) => {
                    gpu_kernel_invocations += k1 + k2 + k3;
                    let mut g_tot = vec![[0.0; 3]; n_atoms];
                    for a in 0..n_atoms {
                        for q in 0..3 {
                            g_tot[a][q] = g1[a][q] - g2[a][q] + g3[a][q];
                        }
                    }
                    Some(g_tot)
                }
                _ => {
                    gpu_fallback_invocations += 1;
                    None
                }
            }
        } else {
            None
        };

        if let Some(g_gpu) = gpu_4c_res {
            g_gpu
        } else {
            let exx_abs = eff_std_exx.abs() + eff_lr_exx.abs();
            let d_coul_max: Vec<f64> = d_pex_max
                .iter()
                .zip(&d_pd_max)
                .zip(&d_2rp_max)
                .map(|((&a, &b), &c)| a.max(b).max(c))
                .collect();
            let d_exch_max: Vec<f64> = d_pexa_max
                .iter()
                .zip(&d_pda_max)
                .zip(&d_r_spin_max)
                .map(|((&a, &b), &c)| a.max(b).max(c))
                .collect();
            (0..sig_pairs.len())
                .into_par_iter()
                .fold(
                    || vec![[0.0; 3]; n_atoms],
                    |mut local_grad, p_idx| {
                        let (i, j, q_ij) = sig_pairs[p_idx];
                        let sa = &basis.shells[i];
                        let sb = &basis.shells[j];
                        let dc_ij = d_coul_max[i * n_shells + j];

                        for q_idx in 0..=p_idx {
                            let (k, l, q_kl) = sig_pairs[q_idx];
                            let q_ijkl = q_ij * q_kl;
                            if q_ijkl < 1e-11 {
                                continue;
                            }
                            let sc = &basis.shells[k];
                            let sd = &basis.shells[l];
                            let (aa, ab, ac, ad) =
                                (sa.atom_index, sb.atom_index, sc.atom_index, sd.atom_index);
                            if aa == ab && ab == ac && ac == ad {
                                continue;
                            }

                            let d_coul = if use_rij {
                                0.0
                            } else {
                                3.0 * dc_ij * d_coul_max[k * n_shells + l]
                            };
                            let d_exch = 4.0
                                * (d_exch_max[i * n_shells + k] * d_exch_max[j * n_shells + l]
                                    + d_exch_max[i * n_shells + l] * d_exch_max[j * n_shells + k]);
                            if q_ijkl * 4.0 * (d_coul + exx_abs * d_exch) < grad_thresh {
                                continue;
                            }

                            let shells = [sa, sb, sc, sd];
                            let multiplicity = (if i == j { 1 } else { 2 })
                                * (if k == l { 1 } else { 2 })
                                * (if (i, j) == (k, l) { 1 } else { 2 });
                            let weight = 0.5 * f64::from(multiplicity);
                            let size = sa.n_functions()
                                * sb.n_functions()
                                * sc.n_functions()
                                * sd.n_functions();
                            let mut full_weights = Vec::with_capacity(size);
                            let mut long_weights = Vec::with_capacity(if eff_lr_omega.is_some() {
                                size
                            } else {
                                0
                            });
                            let mut max_full_w = 0.0f64;
                            let mut max_long_w = 0.0f64;

                            for a in sa.ao_offset..sa.ao_offset + sa.n_functions() {
                                for b in sb.ao_offset..sb.ao_offset + sb.n_functions() {
                                    for c in sc.ao_offset..sc.ao_offset + sc.n_functions() {
                                        for d in sd.ao_offset..sd.ao_offset + sd.n_functions() {
                                            let coul = if use_rij {
                                                0.0
                                            } else {
                                                p_ex.get(a, b) * p_ex.get(c, d)
                                                    - p_delta.get(a, b) * p_delta.get(c, d)
                                                    + 4.0 * r_plus.get(a, b) * r_plus.get(c, d)
                                            };
                                            let exch = (p_ex_a.get(a, c) * p_ex_a.get(b, d)
                                                + p_ex_a.get(a, d) * p_ex_a.get(b, c))
                                                - (p_delta_a.get(a, c) * p_delta_a.get(b, d)
                                                    + p_delta_a.get(a, d) * p_delta_a.get(b, c))
                                                + (r_plus.get(a, c) * r_plus.get(b, d)
                                                    + r_plus.get(a, d) * r_plus.get(b, c))
                                                + (r_minus.get(a, c) * r_minus.get(b, d)
                                                    + r_minus.get(a, d) * r_minus.get(b, c));
                                            let fw = weight * (coul - eff_std_exx * exch);
                                            max_full_w = max_full_w.max(fw.abs());
                                            full_weights.push(fw);
                                            if eff_lr_omega.is_some() {
                                                let lw = -weight * eff_lr_exx * exch;
                                                max_long_w = max_long_w.max(lw.abs());
                                                long_weights.push(lw);
                                            }
                                        }
                                    }
                                }
                            }

                            let atoms = [aa, ab, ac, ad];
                            if q_ijkl * max_full_w >= grad_thresh {
                                let dg = contract_eri_derivative_quartet_all_centers(
                                    shells,
                                    &full_weights,
                                    None,
                                );
                                for c_idx in 0..4 {
                                    let at = atoms[c_idx];
                                    for axis in 0..3 {
                                        local_grad[at][axis] += dg[c_idx][axis];
                                    }
                                }
                            }
                            if let Some(omega) = eff_lr_omega {
                                if q_ijkl * max_long_w >= grad_thresh {
                                    let dg_lr = contract_eri_derivative_quartet_all_centers(
                                        shells,
                                        &long_weights,
                                        Some(omega),
                                    );
                                    for c_idx in 0..4 {
                                        let at = atoms[c_idx];
                                        for axis in 0..3 {
                                            local_grad[at][axis] += dg_lr[c_idx][axis];
                                        }
                                    }
                                }
                            }
                        }
                        local_grad
                    },
                )
                .reduce(
                    || vec![[0.0; 3]; n_atoms],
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
    } else {
        vec![[0.0; 3]; n_atoms]
    };

    // 4d. 1e + Nuclear repulsion + Pulay overlap (including COSX overlap-fit s_bar)
    let mut w_eff = w_ex;
    if use_cosx && has_exx {
        for (dst, &s) in w_eff.data.iter_mut().zip(&s_bar_total) {
            *dst -= s;
        }
    }
    let mut grad = contract_one_electron_gradient(mol, basis, &p_ex, &w_eff);
    for a in 0..n_atoms {
        for q in 0..3 {
            grad[a][q] += g_2e_total[a][q] + g_rij_total[a][q] + g_cosx_total[a][q];
        }
    }

    // 4e. XC nuclear gradient (v_xc + f_xc + g_xc + Becke weights) + wB97X-D D2
    if let Some((func, grid_scf)) = xc_and_grid {
        let g_xc = tddft_xc_nuclear_gradient(
            mol,
            basis,
            grid_scf,
            owned_grid_td.as_ref(),
            func,
            &p0,
            &p_delta,
            &r_plus,
        );
        for a in 0..n_atoms {
            for q in 0..3 {
                grad[a][q] += g_xc[a][q];
            }
        }
        if func == XcFunctional::Wb97xd {
            let (_, g_disp) = calchem_dft::wb97xd_chg_d2_energy_and_gradient(&mol.atoms)?;
            for a in 0..n_atoms {
                for q in 0..3 {
                    grad[a][q] += g_disp[a][q];
                }
            }
        }
    }

    // 4f. LR-PCM / SMD continuum solvation nuclear gradient
    if let Some((ref solv_opts, _resp_mode)) = opts.solvation {
        let g_pcm = compute_pcm_tddft_gradients_with_solver(mol, basis, solv_opts, None, &p_ex, &p_delta, &r_plus, pcm_resp_eps)?; for a in 0..n_atoms { for q in 0..3 { grad[a][q] += g_pcm[a][q]; } }




    }

    if prof {
        eprintln!(
            "[tddft_grad_profile] rhs={:.3}s pcg={:.3}s post_pcg_to_1e={:.3}s",
            rhs_sec,
            pcg_sec,
            t_cosx.elapsed().as_secs_f64()
        );
    }
    // GPU telemetry aggregation (deltas only, no double counting)
    gpu_kernel_invocations += linalg_counters.kernels;
    gpu_fallback_invocations += linalg_counters.fallbacks;
    if let Some(ref direct) = direct_opt {
        let (dk, dfb) = direct.gpu_telemetry();
        gpu_kernel_invocations += dk;
        gpu_fallback_invocations += dfb;
    }
    if let Some(ref rij) = rij_opt {
        gpu_kernel_invocations += rij
            .gpu_kernel_invocations
            .load(Ordering::Relaxed)
            .saturating_sub(base_rij_k);
        gpu_fallback_invocations += rij
            .gpu_fallback_invocations
            .load(Ordering::Relaxed)
            .saturating_sub(base_rij_fb);
    }
    if use_cosx && has_exx {
        let cur_k = cosx_scf_opt.as_ref().map_or(0, |c| c.gpu_kernel_invocations())
            + if same_cosx {
                0
            } else {
                cosx_td_opt.as_ref().map_or(0, |c| c.gpu_kernel_invocations())
            };
        let cur_fb = cosx_scf_opt.as_ref().map_or(0, |c| c.gpu_fallback_invocations())
            + if same_cosx {
                0
            } else {
                cosx_td_opt.as_ref().map_or(0, |c| c.gpu_fallback_invocations())
            };
        gpu_kernel_invocations += cur_k.saturating_sub(base_cosx_k);
        gpu_fallback_invocations += cur_fb.saturating_sub(base_cosx_fb);
    }
    if let Some(ref fxc) = fxc_scf_opt {
        gpu_kernel_invocations += fxc.gpu_kernel_invocations();
        gpu_fallback_invocations += fxc.gpu_fallback_invocations();
    }
    if let Some(ref fxc_td) = fxc_td_owned {
        gpu_kernel_invocations += fxc_td.gpu_kernel_invocations();
        gpu_fallback_invocations += fxc_td.gpu_fallback_invocations();
    }

    Ok(TddftGradResult {
        gradient: grad,
        ground_energy_hartree: td_res.ground_energy_hartree,
        excitation_energy_hartree: omega_eh,
        total_energy_hartree: td_res.ground_energy_hartree + omega_eh,
        root: opts.root,
        state_label: target_state.label.clone(),
        z_iterations: z_iters,
        z_residual_inf: r_inf,
        relaxed_density_total: p_ex,
        gpu_kernel_invocations,
        gpu_fallback_invocations,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use calchem_dft::GridLevel;
    use calchem_model::Atom;
    use calchem_scf::{rhf_with_guess_with_engines, rks_with_grid_and_guess_with_engines};
    use calchem_solv::{run_scrf_tddft_with_engines, Solvent, SolventModel};
    use calchem_tddft::{run_tddft_from_scf_with_grid_and_engines, SpinManifold, TddftOptions};

    fn h2o_distorted() -> Molecule {
        // Asymmetric distorted H2O so all 9 gradient components are nonzero and S1 is non-degenerate.
        Molecule::new(
            vec![
                Atom::from_bohr("O", [0.0, 0.0, 0.12]).unwrap(),
                Atom::from_bohr("H", [1.46, 0.08, -1.02]).unwrap(),
                Atom::from_bohr("H", [-1.38, -0.05, -0.94]).unwrap(),
            ],
            0,
            1,
        )
    }

    fn eval_excited_energy_and_grad(
        mol: &Molecule,
        basis_name: &str,
        xc: Option<XcFunctional>,
        grid_level: GridLevel,
        tda: bool,
        root: usize,
        rijcosx: bool,
        solv: Option<(SolvationOptions, SolvationResponseMode)>,
        use_gpu: bool,
        need_grad: bool,
    ) -> (f64, Option<TddftGradResult>) {
        let basis = BasisSet::from_name(basis_name, mol).unwrap();
        let mut scf_opts = ScfOptions::default();
        scf_opts.conv_energy = 1e-12;
        scf_opts.conv_density = 1e-11;
        scf_opts.max_iter = 150;
        scf_opts.use_gpu = use_gpu;
        scf_opts.density_fitting = rijcosx;
        scf_opts.use_cosx = rijcosx;
        let td_opts = TddftOptions {
            n_states: root + 2,
            tda,
            manifold: SpinManifold::Singlet,
            grid_level,
            max_iter: 120,
            conv_tol: if use_gpu { 1e-7 } else { 1e-9 },
            force_davidson: false,
            scf_options: scf_opts.clone(),
        };

        if let Some((solv_opts, resp_mode)) = solv {
            let (res, engines, grid_opt) = run_scrf_tddft_with_engines(
                mol,
                &basis,
                xc,
                &solv_opts,
                &td_opts,
                resp_mode,
            )
            .unwrap();
            let st = res
                .tddft
                .states
                .iter()
                .find(|s| s.multiplicity == 1 && s.manifold_index == root)
                .unwrap();
            let e_tot = res.solvated_energy_hartree + st.excitation_energy_hartree;
            let grad = if need_grad {
                let xc_grid = match (xc, grid_opt.as_ref()) {
                    (Some(f), Some(g)) => Some((f, g)),
                    _ => None,
                };
                let gopts = TddftGradOptions {
                    root,
                    z_tol: 1e-10,
                    z_max_iter: 120,
                    use_gpu,
                    solvation: Some((solv_opts, resp_mode)),
                };
                Some(
                    tddft_excited_gradient(
                        mol,
                        &basis,
                        &res.tddft,
                        xc_grid,
                        &gopts,
                        Some(&engines),
                    )
                    .unwrap(),
                )
            } else {
                None
            };
            (e_tot, grad)
        } else {
            let (wfn, engines, grid_opt) = match xc {
                None => {
                    let (w, e) = rhf_with_guess_with_engines(mol, &basis, &scf_opts, None).unwrap();
                    (w, e, None)
                }
                Some(func) => {
                    let g = MolecularGrid::build_for_basis(mol, &basis, grid_level);
                    let (w, e) =
                        rks_with_grid_and_guess_with_engines(mol, &basis, func, &g, &scf_opts, None)
                            .unwrap();
                    (w, e, Some(g))
                }
            };
            let xc_grid = match (xc, grid_opt.as_ref()) {
                (Some(f), Some(g)) => Some((f, g)),
                _ => None,
            };
            let td = run_tddft_from_scf_with_grid_and_engines(
                mol,
                &basis,
                &wfn,
                xc_grid,
                &td_opts,
                None,
                Some(&engines),
            )
            .unwrap();
            let st = td
                .states
                .iter()
                .find(|s| s.multiplicity == 1 && s.manifold_index == root)
                .unwrap();
            let e_tot = td.ground_energy_hartree + st.excitation_energy_hartree;
            let grad = if need_grad {
                let gopts = TddftGradOptions {
                    root,
                    z_tol: 1e-10,
                    z_max_iter: 120,
                    use_gpu,
                    solvation: None,
                };
                Some(
                    tddft_excited_gradient(mol, &basis, &td, xc_grid, &gopts, Some(&engines))
                        .unwrap(),
                )
            } else {
                None
            };
            (e_tot, grad)
        }
    }

    fn max_fd4_error(
        mol: &Molecule,
        basis_name: &str,
        xc: Option<XcFunctional>,
        grid_level: GridLevel,
        tda: bool,
        root: usize,
        rijcosx: bool,
        solv: Option<(SolvationOptions, SolvationResponseMode)>,
        use_gpu: bool,
    ) -> (f64, TddftGradResult) {
        let (_, g_opt) = eval_excited_energy_and_grad(
            mol,
            basis_name,
            xc,
            grid_level,
            tda,
            root,
            rijcosx,
            solv.clone(),
            use_gpu,
            true,
        );
        let g_res = g_opt.unwrap();
        let h = 5e-4;
        let mut max_err = 0.0f64;
        for a in 0..mol.atoms.len() {
            for q in 0..3 {
                let eval_at = |delta: f64| -> f64 {
                    let mut m = mol.clone();
                    m.atoms[a].position_bohr[q] += delta;
                    eval_excited_energy_and_grad(
                        &m,
                        basis_name,
                        xc,
                        grid_level,
                        tda,
                        root,
                        rijcosx,
                        solv.clone(),
                        use_gpu,
                        false,
                    )
                    .0
                };
                let fd = (8.0 * (eval_at(h) - eval_at(-h)) - (eval_at(2.0 * h) - eval_at(-2.0 * h)))
                    / (12.0 * h);
                max_err = max_err.max((g_res.gradient[a][q] - fd).abs());
            }
        }
        (max_err, g_res)
    }

    #[test]
    fn test_tddft_grad_4pt_fd_core_methods_gas_and_smd() {
        let mol = h2o_distorted();
        let smd_water = SolvationOptions {
            solvent: Solvent::from_name("water").unwrap(),
            model: SolventModel::Smd,
            ..Default::default()
        };

        let cases: &[(&str, Option<XcFunctional>, bool, usize, bool, Option<(SolvationOptions, SolvationResponseMode)>)] = &[
            ("CIS/STO-3G gas", None, true, 1, false, None),
            ("TDHF/STO-3G gas", None, false, 1, false, None),
            ("SVWN5/STO-3G TDA gas", Some(XcFunctional::Svwn5), true, 1, false, None),
            ("SVWN5/STO-3G LR gas", Some(XcFunctional::Svwn5), false, 1, false, None),
            ("PBE/STO-3G LR gas", Some(XcFunctional::Pbe), false, 1, false, None),
            ("B3LYP/STO-3G TDA gas", Some(XcFunctional::B3lyp), true, 1, false, None),
            ("B3LYP/STO-3G LR gas", Some(XcFunctional::B3lyp), false, 1, false, None),
            ("wB97X-D/STO-3G LR gas", Some(XcFunctional::Wb97xd), false, 1, false, None),
            ("B3LYP/STO-3G LR S2 gas", Some(XcFunctional::B3lyp), false, 2, false, None),
            ("B3LYP/STO-3G LR SMD(water, eq)", Some(XcFunctional::B3lyp), false, 1, false, Some((smd_water.clone(), SolvationResponseMode::Equilibrium))),
            ("B3LYP/STO-3G LR SMD(water, neq)", Some(XcFunctional::B3lyp), false, 1, false, Some((smd_water, SolvationResponseMode::NonEquilibrium))),
            ("B3LYP/6-31G(d) LR RIJCOSX gas", Some(XcFunctional::B3lyp), false, 1, true, None),
        ];

        for &(label, xc, tda, root, rijcosx, ref solv) in cases {
            let basis = if rijcosx { "6-31g(d)" } else { "sto-3g" };
            let (err, res) = max_fd4_error(
                &mol,
                basis,
                xc,
                GridLevel::Medium,
                tda,
                root,
                rijcosx,
                solv.clone(),
                false,
            );
            eprintln!(
                "[FD4] {:<34} max|g_ana - g_fd4| = {:.3e} Eh/Bohr (z_iters={}, z_res={:.2e})",
                label, err, res.z_iterations, res.z_residual_inf
            );
            assert!(
                err < 1e-6,
                "{label}: max|g_ana - g_fd4| = {err:.3e} >= 1e-6 Eh/Bohr"
            );
        }
    }

    #[test]
    fn test_tddft_grad_gpu_cpu_parity_exact4c_and_rijcosx() {
        let mol = h2o_distorted();
        for (label, rijcosx) in [("Exact-4c B3LYP/6-31G(d) LR", false), ("RIJCOSX B3LYP/6-31G(d) LR", true)] {
            let (e_cpu, g_cpu_opt) = eval_excited_energy_and_grad(
                &mol,
                "6-31g(d)",
                Some(XcFunctional::B3lyp),
                GridLevel::Medium,
                false,
                1,
                rijcosx,
                None,
                false,
                true,
            );
            let (e_gpu, g_gpu_opt) = eval_excited_energy_and_grad(
                &mol,
                "6-31g(d)",
                Some(XcFunctional::B3lyp),
                GridLevel::Medium,
                false,
                1,
                rijcosx,
                None,
                true,
                true,
            );
            let g_cpu = g_cpu_opt.unwrap();
            let g_gpu = g_gpu_opt.unwrap();
            let mut max_diff = 0.0f64;
            for a in 0..mol.atoms.len() {
                for q in 0..3 {
                    max_diff = max_diff.max((g_cpu.gradient[a][q] - g_gpu.gradient[a][q]).abs());
                }
            }
            eprintln!(
                "[GPU-PARITY] {label}: dE={:.3e} max|g_gpu - g_cpu|={:.3e} z_iters={} z_res={:.2e} gpu_k={} gpu_fb={}",
                (e_gpu - e_cpu).abs(),
                max_diff,
                g_gpu.z_iterations,
                g_gpu.z_residual_inf,
                g_gpu.gpu_kernel_invocations,
                g_gpu.gpu_fallback_invocations
            );
            assert!(
                max_diff < 1e-6,
                "{label}: GPU vs CPU gradient mismatch {max_diff:.3e}"
            );
            if calchem_cuda::is_cuda_available() {
                assert!(
                    g_gpu.gpu_kernel_invocations > 0,
                    "{label}: expected gpu_kernel_invocations > 0"
                );
                assert_eq!(
                    g_gpu.gpu_fallback_invocations, 0,
                    "{label}: expected zero GPU fallbacks"
                );
            }
        }
    }

    fn ch2o_distorted() -> Molecule {
        // Slightly distorted non-planar formaldehyde so all 12 gradient components are active.
        Molecule::new(
            vec![
                Atom::from_angstrom("C", [0.0, 0.0, -0.53]).unwrap(),
                Atom::from_angstrom("O", [0.02, 0.01, 0.69]).unwrap(),
                Atom::from_angstrom("H", [0.0, 0.94, -1.11]).unwrap(),
                Atom::from_angstrom("H", [-0.04, -0.92, -1.09]).unwrap(),
            ],
            0,
            1,
        )
    }

    #[test]
    fn test_tddft_grad_4pt_fd_ch2o_m062x_gas_and_smd() {
        let mol = ch2o_distorted();
        let smd_water = SolvationOptions {
            solvent: Solvent::from_name("water").unwrap(),
            model: SolventModel::Smd,
            ..Default::default()
        };
        let cases: &[(&str, XcFunctional, bool, Option<(SolvationOptions, SolvationResponseMode)>)] = &[
            ("CH2O M06-2X/6-31G(d) LR gas", XcFunctional::M062x, false, None),
            (
                "CH2O M06-2X/6-31G(d) LR SMD(water, eq)",
                XcFunctional::M062x,
                false,
                Some((smd_water.clone(), SolvationResponseMode::Equilibrium)),
            ),
            (
                "CH2O M06-2X/6-31G(d) LR SMD(water, neq)",
                XcFunctional::M062x,
                false,
                Some((smd_water, SolvationResponseMode::NonEquilibrium)),
            ),
            ("CH2O r2SCAN/6-31G(d) LR gas", XcFunctional::R2scan, false, None),
        ];

        for &(label, func, rijcosx, ref solv) in cases {
            let (err, res) = max_fd4_error(
                &mol,
                "6-31g(d)",
                Some(func),
                GridLevel::Fine,
                false,
                1,
                rijcosx,
                solv.clone(),
                false,
            );
            eprintln!(
                "[FD4-MGGA] {:<40} max|g_ana - g_fd4| = {:.3e} Eh/Bohr (z_iters={}, z_res={:.2e})",
                label, err, res.z_iterations, res.z_residual_inf
            );
            assert!(
                err < 1e-6,
                "{label}: max|g_ana - g_fd4| = {err:.3e} >= 1e-6 Eh/Bohr"
            );
        }

        if calchem_cuda::is_cuda_available() {
            let (e_cpu, g_cpu) = eval_excited_energy_and_grad(
                &mol,
                "6-31g(d)",
                Some(XcFunctional::M062x),
                GridLevel::Fine,
                false,
                1,
                false,
                None,
                false,
                true,
            );
            let (e_gpu, g_gpu) = eval_excited_energy_and_grad(
                &mol,
                "6-31g(d)",
                Some(XcFunctional::M062x),
                GridLevel::Fine,
                false,
                1,
                false,
                None,
                true,
                true,
            );
            let g_cpu = g_cpu.unwrap();
            let g_gpu = g_gpu.unwrap();
            let mut max_diff = 0.0f64;
            for a in 0..mol.atoms.len() {
                for q in 0..3 {
                    max_diff = max_diff.max((g_cpu.gradient[a][q] - g_gpu.gradient[a][q]).abs());
                }
            }
            assert!(
                (e_gpu - e_cpu).abs() < 1e-5 && max_diff < 1e-5,
                "CH2O M06-2X S1 GPU parity mismatch: dE={:.3e} max_g={max_diff:.3e}",
                (e_gpu - e_cpu).abs()
            );
            assert!(g_gpu.gpu_kernel_invocations > 0);
            assert_eq!(g_gpu.gpu_fallback_invocations, 0);
        }
    }
}
