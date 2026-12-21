//! Open-shell unrestricted linear-response excited-state engine (`UHF` CIS/TDHF and `UKS` TDA/Full LR-TDDFT).
//!
//! Solves the Casida equations in the joint spin-orbital space $(\alpha\text{-ov} \oplus \beta\text{-ov})$
//! supporting Exact 4-center, Direct-4c, RI-J + COSX (`--rijcosx`), CUDA GPU acceleration,
//! spin-polarized adiabatic $f_{\text{xc}}$ (`xc_ad` exact 2nd derivatives), and LR-PCM/SMD solvation.

use calchem_basis::BasisSet;
use calchem_dft::{GridLevel, MolecularGrid, UksFxcKernel, XcFunctional};
use calchem_int::{compute_sparse_eri, DirectFockEngine, RiJEngine, SparseSymmetricEri};
use calchem_model::{CalcError, Molecule, UhfWavefunction};
use calchem_scf::{uhf, uks_with_grid, CosxStageEngines, ScfReusableEngines};
use calchem_tensor::{matmul, transpose, Matrix2D};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

use crate::davidson::{
    solve_rpa_with_screening, solve_tda_with_screening, EigenMode, ScreeningStage,
};
use crate::{
    ao_to_ov, canonicalize_mode_phase, compute_ao_dipole_matrices, contract_j_sym, contract_k_gen,
    ov_to_ao_sym_anti, ExcitedState, OrbitalTransition, SingletResponseKernel, TddftOptions,
    EV_TO_NM, HARTREE_TO_EV,
};

/// Complete output of an unrestricted CIS / TDHF / TDA-DFT / LR-TDDFT calculation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UksTddftResult {
    pub ground_energy_hartree: f64,
    pub ground_s_squared: f64,
    pub xc_functional: Option<String>,
    pub tda: bool,
    pub n_occ_alpha: usize,
    pub n_virt_alpha: usize,
    pub n_occ_beta: usize,
    pub n_virt_beta: usize,
    pub homo_alpha_hartree: Option<f64>,
    pub lumo_alpha_hartree: Option<f64>,
    pub homo_beta_hartree: Option<f64>,
    pub lumo_beta_hartree: Option<f64>,
    pub davidson_iterations: usize,
    pub states: Vec<ExcitedState>,
    pub scf_wavefunction: UhfWavefunction,
    #[serde(default)]
    pub gpu_kernel_invocations: usize,
    #[serde(default)]
    pub gpu_fallback_invocations: usize,
    #[serde(default, skip_serializing)]
    pub td_cosx_grid: Option<calchem_model::CosxGridLevel>,
    #[serde(default, skip_serializing)]
    pub td_fxc_grid: Option<GridLevel>,
}

#[inline]
fn frob_sq(m: &Matrix2D) -> f64 {
    m.data.iter().map(|&v| v * v).sum()
}

/// Computes the exact Casida/Ipatov excited-state spin expectation value $\langle S^2 \rangle_k$
/// from the unrestricted ground state and normalized $(X^\alpha, X^\beta, Y^\alpha, Y^\beta)$ amplitudes:
/// $$\langle S^2 \rangle_k = \langle S^2 \rangle_0 + \Delta(X) - \Delta(Y)$$
/// where $\Delta(U) = \|S_{vv} (U^\beta)^T - (U^\alpha)^T S_{oo}\|_F^2 - \|U^\alpha S_{vo}\|_F^2 - \|S_{vo} U^\beta\|_F^2$.
#[allow(clippy::too_many_arguments)]
fn compute_excited_s_squared(
    ground_s2: f64,
    n_occ_a: usize,
    n_virt_a: usize,
    n_occ_b: usize,
    n_virt_b: usize,
    s_oo: &Matrix2D,
    s_vv: &Matrix2D,
    s_vo: &Matrix2D,
    x_a: &[f64],
    x_b: &[f64],
    y_a: &[f64],
    y_b: &[f64],
) -> f64 {
    if n_occ_b == 0 {
        return ground_s2;
    }

    let delta_block = |ua: &[f64], ub: &[f64]| -> f64 {
        let mut mat_a = Matrix2D::zeros(n_occ_a, n_virt_a);
        if !ua.is_empty() {
            mat_a.data.copy_from_slice(ua);
        }
        let mut mat_b = Matrix2D::zeros(n_occ_b, n_virt_b);
        if !ub.is_empty() {
            mat_b.data.copy_from_slice(ub);
        }

        // C1 = S_vv * U_b^T - U_a^T * S_oo   (shape n_virt_a x n_occ_b)
        let mut c1 = Matrix2D::zeros(n_virt_a, n_occ_b);
        if n_virt_a > 0 && n_occ_b > 0 {
            if n_virt_b > 0 {
                let t1 = matmul(s_vv, &transpose(&mat_b));
                for idx in 0..c1.data.len() {
                    c1.data[idx] += t1.data[idx];
                }
            }
            if n_occ_a > 0 {
                let t2 = matmul(&transpose(&mat_a), s_oo);
                for idx in 0..c1.data.len() {
                    c1.data[idx] -= t2.data[idx];
                }
            }
        }
        let term1 = frob_sq(&c1);

        // Term 2a: ||U_a * S_vo||_F^2   (n_occ_a x n_occ_b)
        let term2a = if n_occ_a > 0 && n_virt_a > 0 {
            frob_sq(&matmul(&mat_a, s_vo))
        } else {
            0.0
        };
        // Term 2b: ||S_vo * U_b||_F^2   (n_virt_a x n_virt_b)
        let term2b = if n_virt_a > 0 && n_virt_b > 0 {
            frob_sq(&matmul(s_vo, &mat_b))
        } else {
            0.0
        };

        term1 - term2a - term2b
    };

    let dx = delta_block(x_a, x_b);
    let has_y = y_a.iter().any(|&v| v != 0.0) || y_b.iter().any(|&v| v != 0.0);
    let dy = if has_y { delta_block(y_a, y_b) } else { 0.0 };
    ground_s2 + dx - dy
}

#[allow(clippy::too_many_arguments)]
fn build_uks_excited_state(
    mut mode: EigenMode,
    state_index: usize,
    ref_multiplicity: usize,
    ground_energy_hartree: f64,
    ground_s2: f64,
    n_occ_a: usize,
    n_virt_a: usize,
    n_occ_b: usize,
    n_virt_b: usize,
    c_occ_a: &Matrix2D,
    c_virt_a_t: &Matrix2D,
    c_occ_b: &Matrix2D,
    c_virt_b_t: &Matrix2D,
    s_oo: &Matrix2D,
    s_vv: &Matrix2D,
    s_vo: &Matrix2D,
    ao_dipoles: &[Matrix2D; 3],
) -> ExcitedState {
    canonicalize_mode_phase(&mut mode);
    let n_ov_a = n_occ_a * n_virt_a;
    let omega_eh = mode.omega;
    let omega_ev = omega_eh * HARTREE_TO_EV;
    let wavelength_nm = if omega_ev > 1e-12 {
        EV_TO_NM / omega_ev
    } else {
        f64::INFINITY
    };

    let xa = &mode.x[..n_ov_a];
    let xb = &mode.x[n_ov_a..];
    let ya = &mode.y[..n_ov_a];
    let yb = &mode.y[n_ov_a..];

    // Transition density D_tr = C_oa (Xa + Ya) C_va^T + C_ob (Xb + Yb) C_vb^T
    // Length-gauge electric transition dipole: mu_{0k, q} = -Tr[d_q^{AO} * D_tr]
    let n_ao = ao_dipoles[0].rows;
    let mut d_tr = Matrix2D::zeros(n_ao, n_ao);
    if n_ov_a > 0 {
        let mut xpy_a = Matrix2D::zeros(n_occ_a, n_virt_a);
        for idx in 0..n_ov_a {
            xpy_a.data[idx] = xa[idx] + ya[idx];
        }
        let da = matmul(&matmul(c_occ_a, &xpy_a), c_virt_a_t);
        for idx in 0..d_tr.data.len() {
            d_tr.data[idx] += da.data[idx];
        }
    }
    let n_ov_b = n_occ_b * n_virt_b;
    if n_ov_b > 0 {
        let mut xpy_b = Matrix2D::zeros(n_occ_b, n_virt_b);
        for idx in 0..n_ov_b {
            xpy_b.data[idx] = xb[idx] + yb[idx];
        }
        let db = matmul(&matmul(c_occ_b, &xpy_b), c_virt_b_t);
        for idx in 0..d_tr.data.len() {
            d_tr.data[idx] += db.data[idx];
        }
    }

    let mut tdip = [0.0f64; 3];
    for q in 0..3 {
        let s: f64 = ao_dipoles[q]
            .data
            .iter()
            .zip(d_tr.data.iter())
            .map(|(a, b)| a * b)
            .sum();
        tdip[q] = -s;
    }
    let dip_sq = tdip[0] * tdip[0] + tdip[1] * tdip[1] + tdip[2] * tdip[2];
    let osc = (2.0 / 3.0) * omega_eh * dip_sq;

    let s2 = compute_excited_s_squared(
        ground_s2, n_occ_a, n_virt_a, n_occ_b, n_virt_b, s_oo, s_vv, s_vo, xa, xb, ya, yb,
    );

    // Dominant spin-resolved orbital transitions
    let mut trans: Vec<OrbitalTransition> = Vec::with_capacity(n_ov_a + n_ov_b);
    for i in 0..n_occ_a {
        for a in 0..n_virt_a {
            let idx = i * n_virt_a + a;
            let xi = xa[idx];
            let yi = ya[idx];
            let w = xi * xi - yi * yi;
            trans.push(OrbitalTransition {
                spin: Some("alpha".to_string()),
                occ_index: i,
                virt_index: n_occ_a + a,
                amplitude_x: xi,
                amplitude_y: yi,
                weight: w,
            });
        }
    }
    for j in 0..n_occ_b {
        for b in 0..n_virt_b {
            let idx = j * n_virt_b + b;
            let xi = xb[idx];
            let yi = yb[idx];
            let w = xi * xi - yi * yi;
            trans.push(OrbitalTransition {
                spin: Some("beta".to_string()),
                occ_index: j,
                virt_index: n_occ_b + b,
                amplitude_x: xi,
                amplitude_y: yi,
                weight: w,
            });
        }
    }
    trans.sort_by(|a, b| b.weight.abs().total_cmp(&a.weight.abs()));

    let mut dominant = Vec::new();
    for (idx, t) in trans.into_iter().enumerate() {
        if idx == 0 || (idx < 8 && t.weight.abs() >= 0.02) {
            dominant.push(t);
        } else {
            break;
        }
    }

    ExcitedState {
        state_index,
        manifold_index: state_index,
        label: format!("U{state_index}"),
        multiplicity: ref_multiplicity,
        s_squared: Some(s2),
        excitation_energy_hartree: omega_eh,
        residual_norm_hartree: Some(mode.residual_norm),
        excitation_energy_ev: omega_ev,
        total_energy_hartree: ground_energy_hartree + omega_eh,
        wavelength_nm,
        transition_dipole_au: tdip,
        oscillator_strength: osc,
        velocity_transition_dipole_au: None,
        magnetic_transition_dipole_au: None,
        rotatory_strength_len_cgs: None,
        rotatory_strength_vel_cgs: None,
        dominant_transitions: dominant,
        amplitude_x: mode.x,
        amplitude_y: mode.y,
    }
}

/// Runs unrestricted CIS (`tda = true`) or TDHF (`tda = false`) from geometry.
pub fn run_uks_cis(
    mol: &Molecule,
    basis: &BasisSet,
    opts: &TddftOptions,
) -> Result<UksTddftResult, CalcError> {
    run_uks_tddft(mol, basis, None, opts)
}

/// Runs unrestricted UHF/UKS TDA (`tda = true`) or Full LR-TDDFT (`tda = false`) end-to-end from geometry.
pub fn run_uks_tddft(
    mol: &Molecule,
    basis: &BasisSet,
    xc: Option<XcFunctional>,
    opts: &TddftOptions,
) -> Result<UksTddftResult, CalcError> {
    if opts.n_states == 0 {
        return Err(CalcError::InvalidMolecule(
            "TddftOptions.n_states must be >= 1".into(),
        ));
    }
    if opts.max_iter == 0 || !opts.conv_tol.is_finite() || opts.conv_tol <= 0.0 {
        return Err(CalcError::InvalidMolecule(
            "TddftOptions.max_iter must be >= 1 and conv_tol must be finite and > 0".into(),
        ));
    }
    match xc {
        None => {
            let wfn = uhf(mol, basis, &opts.scf_options)?;
            run_uks_tddft_from_scf(mol, basis, &wfn, None, opts)
        }
        Some(func) => {
            let grid = MolecularGrid::build_for_basis(mol, basis, opts.grid_level);
            let wfn = uks_with_grid(mol, basis, func, &grid, &opts.scf_options)?;
            run_uks_tddft_from_scf_with_grid(mol, basis, &wfn, Some((func, &grid)), opts)
        }
    }
}

/// Runs unrestricted excited states atop an already-converged [`UhfWavefunction`].
pub fn run_uks_tddft_from_scf(
    mol: &Molecule,
    basis: &BasisSet,
    wfn: &UhfWavefunction,
    xc: Option<XcFunctional>,
    opts: &TddftOptions,
) -> Result<UksTddftResult, CalcError> {
    if opts.n_states == 0 {
        return Err(CalcError::InvalidMolecule(
            "TddftOptions.n_states must be >= 1".into(),
        ));
    }
    if opts.max_iter == 0 || !opts.conv_tol.is_finite() || opts.conv_tol <= 0.0 {
        return Err(CalcError::InvalidMolecule(
            "TddftOptions.max_iter must be >= 1 and conv_tol must be finite and > 0".into(),
        ));
    }
    match xc {
        None => run_uks_tddft_from_scf_with_grid(mol, basis, wfn, None, opts),
        Some(func) => {
            let grid = MolecularGrid::build_for_basis(mol, basis, opts.grid_level);
            run_uks_tddft_from_scf_with_grid(mol, basis, wfn, Some((func, &grid)), opts)
        }
    }
}

/// Runs unrestricted excited states atop an already-converged [`UhfWavefunction`] reusing a [`MolecularGrid`].
pub fn run_uks_tddft_from_scf_with_grid(
    mol: &Molecule,
    basis: &BasisSet,
    wfn: &UhfWavefunction,
    xc_and_grid: Option<(XcFunctional, &MolecularGrid)>,
    opts: &TddftOptions,
) -> Result<UksTddftResult, CalcError> {
    run_uks_tddft_from_scf_with_grid_and_response(mol, basis, wfn, xc_and_grid, opts, None)
}

/// Runs unrestricted excited states with an optional external Coulomb/reaction-field kernel (e.g. LR-PCM/SMD).
pub fn run_uks_tddft_from_scf_with_grid_and_response(
    mol: &Molecule,
    basis: &BasisSet,
    wfn: &UhfWavefunction,
    xc_and_grid: Option<(XcFunctional, &MolecularGrid)>,
    opts: &TddftOptions,
    extra_coulomb_kernel: Option<&dyn SingletResponseKernel>,
) -> Result<UksTddftResult, CalcError> {
    run_uks_tddft_from_scf_with_grid_and_engines(
        mol,
        basis,
        wfn,
        xc_and_grid,
        opts,
        extra_coulomb_kernel,
        None,
    )
}

/// Runs unrestricted UHF/UKS TDA or Full LR-TDDFT atop a converged [`UhfWavefunction`],
/// optionally reusing SCF-built `CosxEngine`/`RiJEngine` instances and an LR-PCM/SMD response kernel.
pub fn run_uks_tddft_from_scf_with_grid_and_engines(
    mol: &Molecule,
    basis: &BasisSet,
    wfn: &UhfWavefunction,
    xc_and_grid: Option<(XcFunctional, &MolecularGrid)>,
    opts: &TddftOptions,
    extra_coulomb_kernel: Option<&dyn SingletResponseKernel>,
    reused_engines: Option<&ScfReusableEngines>,
) -> Result<UksTddftResult, CalcError> {
    if opts.n_states == 0 {
        return Err(CalcError::InvalidMolecule(
            "TddftOptions.n_states must be >= 1".into(),
        ));
    }
    if opts.max_iter == 0 || !opts.conv_tol.is_finite() || opts.conv_tol <= 0.0 {
        return Err(CalcError::InvalidMolecule(
            "TddftOptions.max_iter must be >= 1 and conv_tol must be finite and > 0".into(),
        ));
    }
    let (n_alpha, n_beta) = basis.validate_uhf_valence(mol)?;
    let use_rij = opts.scf_options.density_fitting || wfn.density_fitting;
    let use_cosx = opts.scf_options.use_cosx || wfn.use_cosx;
    let effective_cosx_grid = if opts.scf_options.use_cosx {
        opts.scf_options.cosx_grid
    } else {
        wfn.cosx_grid
    };
    if opts.scf_options.direct == Some(false) && (use_rij || use_cosx) {
        return Err(CalcError::UnsupportedMethod(
            "RI-J / COSX TD-DFT response cannot be combined with stored-ERI mode".into(),
        ));
    }
    if let Some((func, _)) = xc_and_grid {
        func.validate_native()?;
    }

    let n_ao = basis.n_ao;
    let nn = n_ao * n_ao;
    let mo_stride = if !wfn.converged
        || wfn.n_ao != n_ao
        || wfn.n_alpha != n_alpha
        || wfn.n_beta != n_beta
        || wfn.density_alpha.len() != nn
        || wfn.density_beta.len() != nn
        || wfn.overlap_matrix.len() != nn
    {
        None
    } else {
        wfn.mo_row_stride()
    };
    let Some(mo_stride) = mo_stride else {
        return Err(CalcError::InvalidMolecule(
            "UKS TD-DFT requires a converged, dimensionally consistent UHF/UKS wavefunction".into(),
        ));
    };

    let mut effective_scf_opts = opts.scf_options.clone();
    effective_scf_opts.density_fitting = use_rij;
    effective_scf_opts.use_cosx = use_cosx;
    effective_scf_opts.cosx_grid = effective_cosx_grid;
    let use_direct = calchem_scf::should_use_direct(basis, &effective_scf_opts);
    if use_direct {
        calchem_scf::validate_direct_resources_for_method(
            basis,
            &calchem_model::ScfOptions {
                direct: Some(true),
                ..effective_scf_opts.clone()
            },
            true,
        )?;
    } else {
        calchem_scf::validate_open_shell_stored_resources(
            basis,
            &calchem_model::ScfOptions {
                direct: Some(false),
                ..effective_scf_opts.clone()
            },
        )?;
    }

    if let Some(kernel) = extra_coulomb_kernel {
        kernel.validate_n_ao(n_ao)?;
    }

    let n_mo = wfn.n_mo();
    if n_alpha > n_mo || n_beta > n_mo {
        return Err(CalcError::UnsupportedBasis(format!(
            "UKS TD-DFT requires n_mo ({n_mo}) >= max(n_alpha={n_alpha}, n_beta={n_beta})"
        )));
    }
    let n_virt_a = n_mo - n_alpha;
    let n_virt_b = n_mo - n_beta;
    let n_ov_a = n_alpha * n_virt_a;
    let n_ov_b = n_beta * n_virt_b;
    let n_ov = n_ov_a + n_ov_b;
    if n_ov == 0 {
        return Err(CalcError::UnsupportedBasis(format!(
            "UKS TD-DFT requires at least 1 occupied->virtual spin-orbital excitation (n_alpha={n_alpha}, n_beta={n_beta}, n_mo={n_mo})"
        )));
    }

    // Extract C_occ/C_virt for alpha & beta using actual MO row stride (supports n_mo < n_ao)
    let mut c_occ_a = Matrix2D::zeros(n_ao, n_alpha);
    let mut c_virt_a = Matrix2D::zeros(n_ao, n_virt_a);
    let mut c_occ_b = Matrix2D::zeros(n_ao, n_beta);
    let mut c_virt_b = Matrix2D::zeros(n_ao, n_virt_b);
    for mu in 0..n_ao {
        let row_a = &wfn.mo_coefficients_alpha[mu * mo_stride..mu * mo_stride + n_mo];
        let row_b = &wfn.mo_coefficients_beta[mu * mo_stride..mu * mo_stride + n_mo];
        for i in 0..n_alpha {
            c_occ_a.set(mu, i, row_a[i]);
        }
        for a in 0..n_virt_a {
            c_virt_a.set(mu, a, row_a[n_alpha + a]);
        }
        for j in 0..n_beta {
            c_occ_b.set(mu, j, row_b[j]);
        }
        for b in 0..n_virt_b {
            c_virt_b.set(mu, b, row_b[n_beta + b]);
        }
    }
    let c_occ_a_t = transpose(&c_occ_a);
    let c_virt_a_t = transpose(&c_virt_a);
    let c_occ_b_t = transpose(&c_occ_b);
    let c_virt_b_t = transpose(&c_virt_b);

    // Precompute alpha-beta MO overlap blocks for <S^2>
    let s_ao = Matrix2D {
        rows: n_ao,
        cols: n_ao,
        data: wfn.overlap_matrix.clone(),
    };
    let s_oo = if n_alpha > 0 && n_beta > 0 {
        matmul(&matmul(&c_occ_a_t, &s_ao), &c_occ_b)
    } else {
        Matrix2D::zeros(n_alpha, n_beta)
    };
    let s_vv = if n_virt_a > 0 && n_virt_b > 0 {
        matmul(&matmul(&c_virt_a_t, &s_ao), &c_virt_b)
    } else {
        Matrix2D::zeros(n_virt_a, n_virt_b)
    };
    let s_vo = if n_virt_a > 0 && n_beta > 0 {
        matmul(&matmul(&c_virt_a_t, &s_ao), &c_occ_b)
    } else {
        Matrix2D::zeros(n_virt_a, n_beta)
    };
    let sz = 0.5 * (n_alpha as f64 - n_beta as f64);
    let ground_s2 = sz * (sz + 1.0) + (n_beta as f64) - frob_sq(&s_oo);

    // Joint orbital energy differences: [alpha-ov | beta-ov]
    let mut diag = Vec::with_capacity(n_ov);
    for i in 0..n_alpha {
        let ei = wfn.mo_energies_alpha[i];
        for a in 0..n_virt_a {
            diag.push(wfn.mo_energies_alpha[n_alpha + a] - ei);
        }
    }
    for j in 0..n_beta {
        let ej = wfn.mo_energies_beta[j];
        for b in 0..n_virt_b {
            diag.push(wfn.mo_energies_beta[n_beta + b] - ej);
        }
    }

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

    let rij_opt: Option<Arc<RiJEngine>> = if use_rij {
        if let Some(existing) = reused_engines.and_then(|e| e.rij.as_ref()) {
            Some(Arc::clone(existing))
        } else {
            Some(Arc::new(RiJEngine::with_basis(
                mol,
                basis,
                opts.scf_options.use_gpu,
                opts.scf_options.jfit_basis,
            )?))
        }
    } else {
        None
    };

    let mut td_cosx_grid_used: Option<calchem_model::CosxGridLevel> = None;
    let cosx_stages_opt = if use_cosx && has_exx {
        if let Some(existing) = reused_engines.and_then(|e| e.cosx.as_ref()) {
            let td_coarse_resp = if effective_scf_opts.cosx_grid != calchem_model::CosxGridLevel::Coarse
                && std::env::var_os("CALCHEM_TD_STRICT_COSX_GRID").is_none()
            {
                td_cosx_grid_used = Some(calchem_model::CosxGridLevel::Coarse);
                if let Some(c_reused) = reused_engines.and_then(|e| e.cosx_coarse.as_ref()) {
                    Some(Arc::clone(c_reused))
                } else {
                    let g = MolecularGrid::build_cosx(mol, basis, calchem_model::CosxGridLevel::Coarse);
                    let pts: Vec<calchem_int::CosxGridPoint> = g
                        .points
                        .iter()
                        .map(|gp| calchem_int::CosxGridPoint {
                            coords: gp.coords,
                            weight: gp.weight,
                            raw_weight: gp.raw_weight,
                            host_atom: gp.host_atom,
                        })
                        .collect();
                    Some(Arc::new(calchem_int::CosxEngine::new(
                        basis,
                        &pts,
                        effective_scf_opts.use_gpu,
                    )))
                }
            } else {
                td_cosx_grid_used = Some(effective_scf_opts.cosx_grid);
                None
            };
            let target = td_coarse_resp.unwrap_or_else(|| Arc::clone(existing));
            Some(CosxStageEngines {
                target,
                coarse: None,
            })
        } else {
            let mut td_scf_opts = effective_scf_opts.clone();
            if td_scf_opts.cosx_grid != calchem_model::CosxGridLevel::Coarse
                && std::env::var_os("CALCHEM_TD_STRICT_COSX_GRID").is_none()
            {
                td_scf_opts.cosx_grid = calchem_model::CosxGridLevel::Coarse;
            }
            td_cosx_grid_used = Some(td_scf_opts.cosx_grid);
            calchem_scf::build_cosx_stages_if_needed(mol, basis, &td_scf_opts, true)?
        }
    } else {
        None
    };

    let base_rij_k = rij_opt
        .as_ref()
        .map_or(0, |r| r.gpu_kernel_invocations.load(std::sync::atomic::Ordering::Relaxed));
    let base_rij_fb = rij_opt
        .as_ref()
        .map_or(0, |r| r.gpu_fallback_invocations.load(std::sync::atomic::Ordering::Relaxed));
    let base_cosx_k = cosx_stages_opt.as_ref().map_or(0, |c| {
        c.target.gpu_kernel_invocations() + c.coarse.as_ref().map_or(0, |x| x.gpu_kernel_invocations())
    });
    let base_cosx_fb = cosx_stages_opt.as_ref().map_or(0, |c| {
        c.target.gpu_fallback_invocations()
            + c.coarse.as_ref().map_or(0, |x| x.gpu_fallback_invocations())
    });

    let need_direct_j = use_direct && rij_opt.is_none();
    let need_direct_k = use_direct && has_exx && cosx_stages_opt.is_none();

    let eri_opt: Option<SparseSymmetricEri> = if !use_direct {
        Some(compute_sparse_eri(basis))
    } else {
        None
    };
    let eri_lr_opt: Option<SparseSymmetricEri> = if !use_direct && need_lr_eri {
        Some(calchem_int::compute_sparse_eri_with_omega(
            basis,
            &calchem_int::IntegralOptions::default(),
            lr_omega,
        ))
    } else {
        None
    };

    let pinned_thresh = std::env::var("CALCHEM_DIRECT_THRESH")
        .ok()
        .and_then(|s| s.parse::<f64>().ok());
    let tight_thresh =
        pinned_thresh.unwrap_or_else(|| (opts.conv_tol * 1e-5).clamp(1e-12, 1e-11));
    let coarse_thresh =
        pinned_thresh.unwrap_or_else(|| (tight_thresh * 100.0).min(1e-9));
    let has_coarse_cosx = cosx_stages_opt
        .as_ref()
        .and_then(|c| c.coarse.as_ref())
        .is_some();
    let has_coarse_fxc = !use_cosx
        && xc_and_grid.is_some_and(|(_, g)| {
            g.level != calchem_dft::GridLevel::Coarse && g.points.len() > 25_000
        });
    let enable_coarse = pinned_thresh.is_none()
        && ((need_direct_j || need_direct_k) && coarse_thresh > tight_thresh
            || has_coarse_cosx
            || has_coarse_fxc);

    let direct_opt: Option<DirectFockEngine> = if need_direct_j || need_direct_k {
        Some(DirectFockEngine::new_with_gpu(
            basis,
            tight_thresh,
            opts.scf_options.use_gpu,
        ))
    } else {
        None
    };

    let pa_mat = Matrix2D {
        rows: n_ao,
        cols: n_ao,
        data: wfn.density_alpha.clone(),
    };
    let pb_mat = Matrix2D {
        rows: n_ao,
        cols: n_ao,
        data: wfn.density_beta.clone(),
    };
    let mut td_fxc_grid_used: Option<GridLevel> = None;
    let fxc_opt: Option<UksFxcKernel> = xc_and_grid.map(|(func, grid)| {
        if grid.level == GridLevel::Fine
            && grid.points.len() > 200_000
            && std::env::var_os("CALCHEM_TD_STRICT_FXC_GRID").is_none()
        {
            td_fxc_grid_used = Some(GridLevel::Medium);
            let mgrid = MolecularGrid::build_for_basis(mol, basis, GridLevel::Medium);
            UksFxcKernel::new_with_gpu(basis, &mgrid, func, &pa_mat, &pb_mat, opts.scf_options.use_gpu)
        } else {
            td_fxc_grid_used = Some(grid.level);
            UksFxcKernel::new_with_gpu(basis, grid, func, &pa_mat, &pb_mat, opts.scf_options.use_gpu)
        }
    });
    let fxc_coarse_opt: Option<UksFxcKernel> = if has_coarse_fxc && enable_coarse {
        xc_and_grid.and_then(|(func, grid)| {
            if grid.level != GridLevel::Coarse && grid.points.len() > 25_000 {
                let cgrid = MolecularGrid::build_for_basis(mol, basis, GridLevel::Coarse);
                Some(UksFxcKernel::new_with_gpu(basis, &cgrid, func, &pa_mat, &pb_mat, false))
            } else {
                None
            }
        })
    } else {
        None
    };

    let ao_dipoles = compute_ao_dipole_matrices(basis);
    let max_batch_chunk = ((256usize << 20) / (nn.saturating_mul(48).max(1))).max(1);

    struct UksBatchedContractions {
        j_tot: Vec<Matrix2D>,
        ka_sym: Vec<Matrix2D>,
        ka_anti: Vec<Matrix2D>,
        kb_sym: Vec<Matrix2D>,
        kb_anti: Vec<Matrix2D>,
        kla_sym: Vec<Matrix2D>,
        kla_anti: Vec<Matrix2D>,
        klb_sym: Vec<Matrix2D>,
        klb_anti: Vec<Matrix2D>,
        v_fxc: Vec<(Matrix2D, Matrix2D)>,
        v_ext_tot: Vec<Matrix2D>,
    }

    let eval_batched = |vecs: &[Vec<f64>], stage: ScreeningStage| -> UksBatchedContractions {
        let b_len = vecs.len();
        if b_len == 0 {
            return UksBatchedContractions {
                j_tot: Vec::new(),
                ka_sym: Vec::new(),
                ka_anti: Vec::new(),
                kb_sym: Vec::new(),
                kb_anti: Vec::new(),
                kla_sym: Vec::new(),
                kla_anti: Vec::new(),
                klb_sym: Vec::new(),
                klb_anti: Vec::new(),
                v_fxc: Vec::new(),
                v_ext_tot: Vec::new(),
            };
        }

        // Transform joint OV vectors -> (D_sym^a, D_anti^a, D_sym^b, D_anti^b, D_sym^tot)
        let ao_items: Vec<(Matrix2D, Option<Matrix2D>, Matrix2D, Option<Matrix2D>, Matrix2D)> = vecs
            .par_iter()
            .map(|u| {
                let (dsa, daa) = if n_ov_a > 0 {
                    ov_to_ao_sym_anti(&u[..n_ov_a], &c_occ_a, &c_virt_a_t, n_alpha, n_virt_a, has_exx)
                } else {
                    (Matrix2D::zeros(n_ao, n_ao), has_exx.then(|| Matrix2D::zeros(n_ao, n_ao)))
                };
                let (dsb, dab) = if n_ov_b > 0 {
                    ov_to_ao_sym_anti(&u[n_ov_a..], &c_occ_b, &c_virt_b_t, n_beta, n_virt_b, has_exx)
                } else {
                    (Matrix2D::zeros(n_ao, n_ao), has_exx.then(|| Matrix2D::zeros(n_ao, n_ao)))
                };
                let mut d_tot = Matrix2D::zeros(n_ao, n_ao);
                for idx in 0..nn {
                    d_tot.data[idx] = dsa.data[idx] + dsb.data[idx];
                }
                (dsa, daa, dsb, dab, d_tot)
            })
            .collect();

        let mut dsa_list = Vec::with_capacity(b_len);
        let mut daa_list = Vec::with_capacity(if has_exx { b_len } else { 0 });
        let mut dsb_list = Vec::with_capacity(b_len);
        let mut dab_list = Vec::with_capacity(if has_exx { b_len } else { 0 });
        let mut dtot_list = Vec::with_capacity(b_len);
        for (dsa, daa, dsb, dab, dtot) in ao_items {
            dsa_list.push(dsa);
            if let Some(m) = daa {
                daa_list.push(m);
            }
            dsb_list.push(dsb);
            if let Some(m) = dab {
                dab_list.push(m);
            }
            dtot_list.push(dtot);
        }

        let mut j_tot = Vec::with_capacity(b_len);
        let mut ka_sym = Vec::new();
        let mut ka_anti = Vec::new();
        let mut kb_sym = Vec::new();
        let mut kb_anti = Vec::new();
        let mut kla_sym = Vec::new();
        let mut kla_anti = Vec::new();
        let mut klb_sym = Vec::new();
        let mut klb_anti = Vec::new();

        if use_direct {
            let thresh = match stage {
                ScreeningStage::Coarse => coarse_thresh,
                ScreeningStage::Tight => tight_thresh,
            };

            // 1. RI-J Coulomb on D_sym^alpha + D_sym^beta
            if let Some(ref rij) = rij_opt {
                j_tot = rij.build_coulomb_batch(basis, &dtot_list);
            }

            // 2. COSX Exchange on alpha and beta spin channels
            if let Some(ref cosx_stages) = cosx_stages_opt {
                let cosx = match stage {
                    ScreeningStage::Coarse => cosx_stages.coarse.as_ref().unwrap_or(&cosx_stages.target),
                    ScreeningStage::Tight => &cosx_stages.target,
                };
                let mut mats: Vec<&[f64]> = Vec::with_capacity(b_len * 4);
                let mut is_anti: Vec<bool> = Vec::with_capacity(b_len * 4);
                for m in &dsa_list {
                    mats.push(&m.data);
                    is_anti.push(false);
                }
                for m in &daa_list {
                    mats.push(&m.data);
                    is_anti.push(true);
                }
                if n_ov_b > 0 {
                    for m in &dsb_list {
                        mats.push(&m.data);
                        is_anti.push(false);
                    }
                    for m in &dab_list {
                        mats.push(&m.data);
                        is_anti.push(true);
                    }
                }
                let cosx_base = if !enable_coarse && cosx_stages.coarse.is_none() {
                    (opts.conv_tol * 8e-5).clamp(1e-11, 5e-9)
                } else {
                    (opts.conv_tol * 1e-5).clamp(1e-12, 1e-10)
                };
                let unpack_k = |mut k_all: Vec<Vec<f64>>| {
                    let mut it = k_all.drain(..).map(|data| Matrix2D { rows: n_ao, cols: n_ao, data });
                    let kas: Vec<Matrix2D> = it.by_ref().take(b_len).collect();
                    let kaa: Vec<Matrix2D> = it.by_ref().take(b_len).collect();
                    let (kbs, kba) = if n_ov_b > 0 {
                        let s: Vec<Matrix2D> = it.by_ref().take(b_len).collect();
                        let a: Vec<Matrix2D> = it.by_ref().take(b_len).collect();
                        (s, a)
                    } else {
                        (vec![Matrix2D::zeros(n_ao, n_ao); b_len], vec![Matrix2D::zeros(n_ao, n_ao); b_len])
                    };
                    (kas, kaa, kbs, kba)
                };
                if has_c_hf {
                    let cosx_tight = cosx_base / c_hf.abs().max(0.05);
                    let cosx_thresh = match stage {
                        ScreeningStage::Coarse => (cosx_tight * 100.0).min(1e-8 / c_hf.abs().max(0.05)),
                        ScreeningStage::Tight => cosx_tight,
                    };
                    let k_all = cosx.build_k_batch_general(&mats, &is_anti, None, cosx_thresh);
                    let (kas, kaa, kbs, kba) = unpack_k(k_all);
                    ka_sym = kas;
                    ka_anti = kaa;
                    kb_sym = kbs;
                    kb_anti = kba;
                }
                if need_lr_eri {
                    let cosx_lr_tight = cosx_base / lr_beta.abs().max(0.05);
                    let lr_t = match stage {
                        ScreeningStage::Coarse => (cosx_lr_tight * 100.0).min(1e-8 / lr_beta.abs().max(0.05)),
                        ScreeningStage::Tight => cosx_lr_tight,
                    };
                    let kl_all = cosx.build_k_batch_general(&mats, &is_anti, lr_omega, lr_t);
                    let (kas, kaa, kbs, kba) = unpack_k(kl_all);
                    kla_sym = kas;
                    kla_anti = kaa;
                    klb_sym = kbs;
                    klb_anti = kba;
                }
            }

            // 3. Direct-4c for remaining J and/or K components
            let do_dir_j = rij_opt.is_none();
            let do_dir_k_std = has_c_hf && cosx_stages_opt.is_none();
            let do_dir_k_lr = need_lr_eri && cosx_stages_opt.is_none();
            if do_dir_j || do_dir_k_std || do_dir_k_lr {
                let direct = direct_opt.as_ref().expect("DirectFockEngine needed for UKS TD-DFT");
                for start in (0..b_len).step_by(max_batch_chunk) {
                    let end = (start + max_batch_chunk).min(b_len);
                    let chunk_len = end - start;
                    if do_dir_j && !do_dir_k_std {
                        let (jc, _, _) = direct.build_tddft_response_batch(
                            basis,
                            &dtot_list[start..end],
                            &[],
                            true,
                            false,
                            None,
                            thresh,
                        );
                        j_tot.extend(jc);
                    } else if do_dir_k_std {
                        // Single fused 4c pass over [alpha_chunk, beta_chunk] (sums J^a + J^b when do_dir_j)
                        let mut ds_ab = Vec::with_capacity(if n_ov_b > 0 { 2 * chunk_len } else { chunk_len });
                        let mut da_ab = Vec::with_capacity(if n_ov_b > 0 { 2 * chunk_len } else { chunk_len });
                        ds_ab.extend_from_slice(&dsa_list[start..end]);
                        da_ab.extend_from_slice(&daa_list[start..end]);
                        if n_ov_b > 0 {
                            ds_ab.extend_from_slice(&dsb_list[start..end]);
                            da_ab.extend_from_slice(&dab_list[start..end]);
                        }
                        let (mut jc, mut ksc, mut kac) = direct.build_tddft_response_batch(
                            basis,
                            &ds_ab,
                            &da_ab,
                            do_dir_j,
                            true,
                            None,
                            thresh,
                        );
                        if do_dir_j {
                            if n_ov_b > 0 {
                                let jb = jc.split_off(chunk_len);
                                for (mut ja, jbi) in jc.into_iter().zip(jb.into_iter()) {
                                    for idx in 0..nn {
                                        ja.data[idx] += jbi.data[idx];
                                    }
                                    j_tot.push(ja);
                                }
                            } else {
                                j_tot.extend(jc);
                            }
                        }
                        if n_ov_b > 0 {
                            let kbs = ksc.split_off(chunk_len);
                            let kba = kac.split_off(chunk_len);
                            ka_sym.extend(ksc);
                            ka_anti.extend(kac);
                            kb_sym.extend(kbs);
                            kb_anti.extend(kba);
                        } else {
                            ka_sym.extend(ksc);
                            ka_anti.extend(kac);
                            kb_sym.extend(vec![Matrix2D::zeros(n_ao, n_ao); chunk_len]);
                            kb_anti.extend(vec![Matrix2D::zeros(n_ao, n_ao); chunk_len]);
                        }
                    }

                    if do_dir_k_lr {
                        let mut ds_ab = Vec::with_capacity(if n_ov_b > 0 { 2 * chunk_len } else { chunk_len });
                        let mut da_ab = Vec::with_capacity(if n_ov_b > 0 { 2 * chunk_len } else { chunk_len });
                        ds_ab.extend_from_slice(&dsa_list[start..end]);
                        da_ab.extend_from_slice(&daa_list[start..end]);
                        if n_ov_b > 0 {
                            ds_ab.extend_from_slice(&dsb_list[start..end]);
                            da_ab.extend_from_slice(&dab_list[start..end]);
                        }
                        let (_, mut klsc, mut klac) = direct.build_tddft_response_batch(
                            basis,
                            &ds_ab,
                            &da_ab,
                            false,
                            true,
                            lr_omega,
                            thresh,
                        );
                        if n_ov_b > 0 {
                            let klbs = klsc.split_off(chunk_len);
                            let klba = klac.split_off(chunk_len);
                            kla_sym.extend(klsc);
                            kla_anti.extend(klac);
                            klb_sym.extend(klbs);
                            klb_anti.extend(klba);
                        } else {
                            kla_sym.extend(klsc);
                            kla_anti.extend(klac);
                            klb_sym.extend(vec![Matrix2D::zeros(n_ao, n_ao); chunk_len]);
                            klb_anti.extend(vec![Matrix2D::zeros(n_ao, n_ao); chunk_len]);
                        }
                    }
                }
            }
        } else {
            let eri = eri_opt.as_ref().expect("SparseSymmetricEri needed for UKS TD-DFT");
            j_tot = dtot_list.par_iter().map(|d| contract_j_sym(eri, d)).collect();
            if has_c_hf {
                ka_sym = dsa_list.par_iter().map(|d| contract_k_gen(eri, d)).collect();
                ka_anti = daa_list.par_iter().map(|d| contract_k_gen(eri, d)).collect();
                if n_ov_b > 0 {
                    kb_sym = dsb_list.par_iter().map(|d| contract_k_gen(eri, d)).collect();
                    kb_anti = dab_list.par_iter().map(|d| contract_k_gen(eri, d)).collect();
                } else {
                    kb_sym = vec![Matrix2D::zeros(n_ao, n_ao); b_len];
                    kb_anti = vec![Matrix2D::zeros(n_ao, n_ao); b_len];
                }
            }
            if need_lr_eri {
                let eri_lr = eri_lr_opt.as_ref().expect("SparseSymmetricEri needed for LR-K");
                kla_sym = dsa_list.par_iter().map(|d| contract_k_gen(eri_lr, d)).collect();
                kla_anti = daa_list.par_iter().map(|d| contract_k_gen(eri_lr, d)).collect();
                if n_ov_b > 0 {
                    klb_sym = dsb_list.par_iter().map(|d| contract_k_gen(eri_lr, d)).collect();
                    klb_anti = dab_list.par_iter().map(|d| contract_k_gen(eri_lr, d)).collect();
                } else {
                    klb_sym = vec![Matrix2D::zeros(n_ao, n_ao); b_len];
                    klb_anti = vec![Matrix2D::zeros(n_ao, n_ao); b_len];
                }
            }
        }

        let v_fxc = if let Some(ref fxc) = fxc_opt {
            let active_fxc = if stage == ScreeningStage::Coarse {
                fxc_coarse_opt.as_ref().unwrap_or(fxc)
            } else {
                fxc
            };
            let pairs: Vec<(Matrix2D, Matrix2D)> = dsa_list.into_iter().zip(dsb_list).collect();
            active_fxc.contract_batch(&pairs)
        } else {
            Vec::new()
        };

        let v_ext_tot = if let Some(kernel) = extra_coulomb_kernel {
            kernel.contract_batch(&dtot_list)
        } else {
            Vec::new()
        };

        UksBatchedContractions {
            j_tot,
            ka_sym,
            ka_anti,
            kb_sym,
            kb_anti,
            kla_sym,
            kla_anti,
            klb_sym,
            klb_anti,
            v_fxc,
            v_ext_tot,
        }
    };

    let manifold_enable_coarse = enable_coarse
        && (need_direct_j
            || (has_exx && (need_direct_k || has_coarse_cosx))
            || fxc_coarse_opt.is_some());

    let (modes, iters) = if opts.tda {
        let apply_a = |vecs: &[Vec<f64>], stage: ScreeningStage| -> Vec<Vec<f64>> {
            if vecs.is_empty() {
                return Vec::new();
            }
            let batch = eval_batched(vecs, stage);
            (0..vecs.len())
                .into_par_iter()
                .map(|b| {
                    let mut ga_ao = Matrix2D::zeros(n_ao, n_ao);
                    let mut gb_ao = Matrix2D::zeros(n_ao, n_ao);
                    let j_d = &batch.j_tot[b].data;
                    for idx in 0..nn {
                        ga_ao.data[idx] += j_d[idx];
                        gb_ao.data[idx] += j_d[idx];
                    }
                    if !batch.v_ext_tot.is_empty() {
                        let ext_d = &batch.v_ext_tot[b].data;
                        for idx in 0..nn {
                            ga_ao.data[idx] += ext_d[idx];
                            gb_ao.data[idx] += ext_d[idx];
                        }
                    }
                    if !batch.v_fxc.is_empty() {
                        let (ref fa, ref fb) = batch.v_fxc[b];
                        for idx in 0..nn {
                            ga_ao.data[idx] += fa.data[idx];
                            gb_ao.data[idx] += fb.data[idx];
                        }
                    }
                    if has_c_hf {
                        let kas = &batch.ka_sym[b].data;
                        let kaa = &batch.ka_anti[b].data;
                        let kbs = &batch.kb_sym[b].data;
                        let kba = &batch.kb_anti[b].data;
                        for idx in 0..nn {
                            ga_ao.data[idx] -= c_hf * (kas[idx] + kaa[idx]);
                            gb_ao.data[idx] -= c_hf * (kbs[idx] + kba[idx]);
                        }
                    }
                    if need_lr_eri {
                        let klas = &batch.kla_sym[b].data;
                        let klaa = &batch.kla_anti[b].data;
                        let klbs = &batch.klb_sym[b].data;
                        let klba = &batch.klb_anti[b].data;
                        for idx in 0..nn {
                            ga_ao.data[idx] -= lr_beta * (klas[idx] + klaa[idx]);
                            gb_ao.data[idx] -= lr_beta * (klbs[idx] + klba[idx]);
                        }
                    }

                    let mut out = Vec::with_capacity(n_ov);
                    if n_ov_a > 0 {
                        out.extend(ao_to_ov(&ga_ao, &c_occ_a_t, &c_virt_a));
                    }
                    if n_ov_b > 0 {
                        out.extend(ao_to_ov(&gb_ao, &c_occ_b_t, &c_virt_b));
                    }
                    let u = &vecs[b];
                    for idx in 0..n_ov {
                        out[idx] += diag[idx] * u[idx];
                    }
                    out
                })
                .collect()
        };

        solve_tda_with_screening(
            &diag,
            opts.n_states,
            opts.max_iter,
            opts.conv_tol,
            opts.force_davidson,
            manifold_enable_coarse,
            apply_a,
        )?
    } else {
        let apply_apb_amb =
            |vecs: &[Vec<f64>], stage: ScreeningStage| -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
                if vecs.is_empty() {
                    return (Vec::new(), Vec::new());
                }
                let batch = eval_batched(vecs, stage);
                (0..vecs.len())
                    .into_par_iter()
                    .map(|b| {
                        let mut gpa_ao = Matrix2D::zeros(n_ao, n_ao);
                        let mut gpb_ao = Matrix2D::zeros(n_ao, n_ao);
                        let j_d = &batch.j_tot[b].data;
                        for idx in 0..nn {
                            gpa_ao.data[idx] += 2.0 * j_d[idx];
                            gpb_ao.data[idx] += 2.0 * j_d[idx];
                        }
                        if !batch.v_ext_tot.is_empty() {
                            let ext_d = &batch.v_ext_tot[b].data;
                            for idx in 0..nn {
                                gpa_ao.data[idx] += 2.0 * ext_d[idx];
                                gpb_ao.data[idx] += 2.0 * ext_d[idx];
                            }
                        }
                        if !batch.v_fxc.is_empty() {
                            let (ref fa, ref fb) = batch.v_fxc[b];
                            for idx in 0..nn {
                                gpa_ao.data[idx] += 2.0 * fa.data[idx];
                                gpb_ao.data[idx] += 2.0 * fb.data[idx];
                            }
                        }
                        if has_c_hf {
                            let kas = &batch.ka_sym[b].data;
                            let kbs = &batch.kb_sym[b].data;
                            for idx in 0..nn {
                                gpa_ao.data[idx] -= 2.0 * c_hf * kas[idx];
                                gpb_ao.data[idx] -= 2.0 * c_hf * kbs[idx];
                            }
                        }
                        if need_lr_eri {
                            let klas = &batch.kla_sym[b].data;
                            let klbs = &batch.klb_sym[b].data;
                            for idx in 0..nn {
                                gpa_ao.data[idx] -= 2.0 * lr_beta * klas[idx];
                                gpb_ao.data[idx] -= 2.0 * lr_beta * klbs[idx];
                            }
                        }

                        let u = &vecs[b];
                        let mut apb = Vec::with_capacity(n_ov);
                        if n_ov_a > 0 {
                            apb.extend(ao_to_ov(&gpa_ao, &c_occ_a_t, &c_virt_a));
                        }
                        if n_ov_b > 0 {
                            apb.extend(ao_to_ov(&gpb_ao, &c_occ_b_t, &c_virt_b));
                        }
                        for idx in 0..n_ov {
                            apb[idx] += diag[idx] * u[idx];
                        }

                        let amb = if has_exx {
                            let mut gma_ao = Matrix2D::zeros(n_ao, n_ao);
                            let mut gmb_ao = Matrix2D::zeros(n_ao, n_ao);
                            if has_c_hf {
                                let kaa = &batch.ka_anti[b].data;
                                let kba = &batch.kb_anti[b].data;
                                for idx in 0..nn {
                                    gma_ao.data[idx] -= 2.0 * c_hf * kaa[idx];
                                    gmb_ao.data[idx] -= 2.0 * c_hf * kba[idx];
                                }
                            }
                            if need_lr_eri {
                                let klaa = &batch.kla_anti[b].data;
                                let klba = &batch.klb_anti[b].data;
                                for idx in 0..nn {
                                    gma_ao.data[idx] -= 2.0 * lr_beta * klaa[idx];
                                    gmb_ao.data[idx] -= 2.0 * lr_beta * klba[idx];
                                }
                            }
                            let mut v = Vec::with_capacity(n_ov);
                            if n_ov_a > 0 {
                                v.extend(ao_to_ov(&gma_ao, &c_occ_a_t, &c_virt_a));
                            }
                            if n_ov_b > 0 {
                                v.extend(ao_to_ov(&gmb_ao, &c_occ_b_t, &c_virt_b));
                            }
                            for idx in 0..n_ov {
                                v[idx] += diag[idx] * u[idx];
                            }
                            v
                        } else {
                            diag.iter().zip(u.iter()).map(|(&d, &ui)| d * ui).collect()
                        };

                        (apb, amb)
                    })
                    .unzip()
            };

        solve_rpa_with_screening(
            &diag,
            opts.n_states,
            opts.max_iter,
            opts.conv_tol,
            opts.force_davidson,
            manifold_enable_coarse,
            apply_apb_amb,
        )?
    };

    let mut states: Vec<ExcitedState> = modes
        .into_iter()
        .enumerate()
        .map(|(idx, m)| {
            build_uks_excited_state(
                m,
                idx + 1,
                mol.multiplicity,
                wfn.total_energy_hartree,
                ground_s2,
                n_alpha,
                n_virt_a,
                n_beta,
                n_virt_b,
                &c_occ_a,
                &c_virt_a_t,
                &c_occ_b,
                &c_virt_b_t,
                &s_oo,
                &s_vv,
                &s_vo,
                &ao_dipoles,
            )
        })
        .collect();
    states.sort_by(|a, b| {
        a.excitation_energy_hartree
            .total_cmp(&b.excitation_energy_hartree)
    });
    for (idx, st) in states.iter_mut().enumerate() {
        st.state_index = idx + 1;
        st.manifold_index = idx + 1;
        st.label = format!("U{}", idx + 1);
    }

    let (mut gpu_kernel_invocations, mut gpu_fallback_invocations) = direct_opt
        .as_ref()
        .map(|d| d.gpu_telemetry())
        .unwrap_or((0, 0));
    if let Some(ref rij) = rij_opt {
        gpu_kernel_invocations += rij
            .gpu_kernel_invocations
            .load(std::sync::atomic::Ordering::Relaxed)
            .saturating_sub(base_rij_k);
        gpu_fallback_invocations += rij
            .gpu_fallback_invocations
            .load(std::sync::atomic::Ordering::Relaxed)
            .saturating_sub(base_rij_fb);
    }
    if let Some(ref cosx_stages) = cosx_stages_opt {
        let cur_k = cosx_stages.target.gpu_kernel_invocations()
            + cosx_stages
                .coarse
                .as_ref()
                .map_or(0, |c| c.gpu_kernel_invocations());
        let cur_fb = cosx_stages.target.gpu_fallback_invocations()
            + cosx_stages
                .coarse
                .as_ref()
                .map_or(0, |c| c.gpu_fallback_invocations());
        gpu_kernel_invocations += cur_k.saturating_sub(base_cosx_k);
        gpu_fallback_invocations += cur_fb.saturating_sub(base_cosx_fb);
    }
    if let Some(ref fxc) = fxc_opt {
        gpu_kernel_invocations += fxc.gpu_kernel_invocations();
        gpu_fallback_invocations += fxc.gpu_fallback_invocations();
    }
    if opts.scf_options.use_gpu && !use_direct {
        gpu_fallback_invocations += 1;
    }

    Ok(UksTddftResult {
        ground_energy_hartree: wfn.total_energy_hartree,
        ground_s_squared: ground_s2,
        xc_functional: xc_and_grid.map(|(f, _)| f.canonical_name().to_string()),
        tda: opts.tda,
        n_occ_alpha: n_alpha,
        n_virt_alpha: n_virt_a,
        n_occ_beta: n_beta,
        n_virt_beta: n_virt_b,
        homo_alpha_hartree: n_alpha.checked_sub(1).and_then(|i| wfn.mo_energies_alpha.get(i)).copied(),
        lumo_alpha_hartree: wfn.mo_energies_alpha.get(n_alpha).copied(),
        homo_beta_hartree: n_beta.checked_sub(1).and_then(|i| wfn.mo_energies_beta.get(i)).copied(),
        lumo_beta_hartree: wfn.mo_energies_beta.get(n_beta).copied(),
        davidson_iterations: iters,
        states,
        scf_wavefunction: wfn.clone(),
        gpu_kernel_invocations,
        gpu_fallback_invocations,
        td_cosx_grid: td_cosx_grid_used,
        td_fxc_grid: td_fxc_grid_used,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{run_tddft, SpinManifold};
    use calchem_model::Atom;

    fn water_mol() -> Molecule {
        Molecule::new(
            vec![
                Atom::from_angstrom("O", [0.0, 0.0, 0.0]).unwrap(),
                Atom::from_angstrom("H", [0.0, 0.757, 0.586]).unwrap(),
                Atom::from_angstrom("H", [0.0, -0.757, 0.586]).unwrap(),
            ],
            0,
            1,
        )
    }

    fn ch3_radical() -> Molecule {
        let r = 1.079_f64;
        Molecule::new(
            vec![
                Atom::from_angstrom("C", [0.0, 0.0, 0.0]).unwrap(),
                Atom::from_angstrom("H", [r, 0.0, 0.0]).unwrap(),
                Atom::from_angstrom("H", [-0.5 * r, 0.8660254037844386 * r, 0.0]).unwrap(),
                Atom::from_angstrom("H", [-0.5 * r, -0.8660254037844386 * r, 0.0]).unwrap(),
            ],
            0,
            2,
        )
    }

    #[test]
    fn test_uks_tddft_closed_shell_equivalence_singlet_and_triplet() {
        let mol = water_mol();
        let basis = BasisSet::from_name("6-31g(d)", &mol).unwrap();
        for (xc, tda) in [
            (None, true),
            (None, false),
            (Some(XcFunctional::Pbe), false),
            (Some(XcFunctional::B3lyp), false),
            (Some(XcFunctional::Wb97xd), true),
        ] {
            let mut opts = TddftOptions {
                n_states: 3,
                tda,
                manifold: SpinManifold::Both,
                grid_level: GridLevel::Medium,
                conv_tol: 1e-6,
                ..Default::default()
            };
            opts.scf_options.conv_energy = 1e-11;
            opts.scf_options.conv_density = 1e-9;
            opts.scf_options.direct = Some(true);

            let rks_res = run_tddft(&mol, &basis, xc, &opts).unwrap();
            let mut u_opts = opts.clone();
            u_opts.n_states = 6;
            let uks_res = run_uks_tddft(&mol, &basis, xc, &u_opts).unwrap();

            // Lowest 4 roots of UKS on closed-shell H2O must match lowest 4 combined S+T roots of RKS!
            for k in 0..4 {
                let ref_st = &rks_res.states[k];
                let got_st = &uks_res.states[k];
                let de_ev = (ref_st.excitation_energy_ev - got_st.excitation_energy_ev).abs();
                let df = (ref_st.oscillator_strength - got_st.oscillator_strength).abs();
                let expected_s2 = if ref_st.multiplicity == 3 { 2.0 } else { 0.0 };
                let s2 = got_st.s_squared.expect("UKS state must report <S^2>");
                assert!(
                    de_ev < 5e-4,
                    "Closed-shell UKS vs RKS mismatch xc={xc:?} tda={tda} root {k}: ref={:.6} got={:.6} eV",
                    ref_st.excitation_energy_ev,
                    got_st.excitation_energy_ev
                );
                assert!(
                    df < 5e-4,
                    "Oscillator strength mismatch xc={xc:?} tda={tda} root {k}: ref={:.6} got={:.6}",
                    ref_st.oscillator_strength,
                    got_st.oscillator_strength
                );
                assert!(
                    (s2 - expected_s2).abs() < 1e-3,
                    "<S^2> mismatch xc={xc:?} tda={tda} root {k}: expected={expected_s2} got={s2:.6}"
                );
            }
        }
    }

    #[test]
    fn test_uks_tddft_ch3_radical_spherical_n_mo_lt_n_ao_and_rijcosx() {
        let mol = ch3_radical();
        // 6-311g(d,p) with spherical 5D/7F exercises n_mo < n_ao stride path!
        let basis = BasisSet::from_name("6-311g(d,p)", &mol).unwrap();
        let mut opts = TddftOptions {
            n_states: 4,
            tda: false,
            grid_level: GridLevel::Medium,
            conv_tol: 1e-5,
            ..Default::default()
        };
        opts.scf_options.spherical = true;
        opts.scf_options.direct = Some(true);

        let exact_res = run_uks_tddft(&mol, &basis, Some(XcFunctional::B3lyp), &opts).unwrap();
        assert!(exact_res.scf_wavefunction.n_mo() < basis.n_ao);
        assert_eq!(exact_res.states.len(), 4);
        for st in &exact_res.states {
            assert!(st.excitation_energy_ev > 3.0);
            assert!(st.s_squared.unwrap() >= 0.74);
            assert!(st.dominant_transitions.iter().all(|t| t.spin.is_some()));
        }

        // RIJCOSX must agree closely with Direct-4c exact
        opts.scf_options.density_fitting = true;
        opts.scf_options.use_cosx = true;
        let rijcosx_res = run_uks_tddft(&mol, &basis, Some(XcFunctional::B3lyp), &opts).unwrap();
        for (a, b) in exact_res.states.iter().zip(rijcosx_res.states.iter()) {
            assert!(
                (a.excitation_energy_ev - b.excitation_energy_ev).abs() < 0.02,
                "CH3 RIJCOSX vs Direct-4c mismatch: {:.4} vs {:.4} eV",
                a.excitation_energy_ev,
                b.excitation_energy_ev
            );
        }
    }
}
