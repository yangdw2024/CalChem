//! Linear-response continuum solvation (LR-PCM / SMD / C-PCM / COSMO / Onsager) for closed-shell TD-DFT and TDA.

use calchem_basis::BasisSet;
use calchem_dft::{MolecularGrid, XcFunctional};
use calchem_model::{CalcError, Molecule, ScfWavefunction, UhfWavefunction};
use calchem_tddft::{
    run_tddft_from_scf_with_grid_and_engines, run_uks_tddft_from_scf_with_grid_and_engines,
    SingletResponseKernel, TddftOptions, TddftResult, UksTddftResult,
};
use calchem_tensor::Matrix2D;
use serde::{Deserialize, Serialize};

use crate::matrix::BoundaryMatrix;
use crate::potential::CavityPotentialEngine;
use crate::scrf::{
    run_scrf_rhf_inner_with_engines, run_scrf_rks_inner_with_engines,
    run_scrf_unrestricted_inner_with_engines, ReactionFieldSolver, SolvationOptions,
};

/// Dielectric response regime used for dynamic solvation charges in LR-PCM TD-DFT.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SolvationResponseMode {
    /// Optical / fast response ($\varepsilon_{\text{resp}} = n^2$): standard vertical absorption (Gaussian default).
    #[default]
    NonEquilibrium,
    /// Full static dielectric relaxation ($\varepsilon_{\text{resp}} = \varepsilon_0$, equivalent to `eqsolv`).
    Equilibrium,
}

/// Linear-response reaction-field kernel for singlet AO transition densities $D_{\text{sym}}$.
#[derive(Debug, Clone)]
pub enum LrPcmKernel {
    Boundary {
        n_ao: usize,
        response_boundary: BoundaryMatrix,
        potential_engine: CavityPotentialEngine,
        matrix_scale: f64,
    },
    Onsager {
        n_ao: usize,
        g_resp: f64,
        dip_x: Matrix2D,
        dip_y: Matrix2D,
        dip_z: Matrix2D,
    },
}

impl SingletResponseKernel for LrPcmKernel {
    fn validate_n_ao(&self, n_ao: usize) -> Result<(), CalcError> {
        let kernel_n_ao = match self {
            Self::Boundary { n_ao, .. } | Self::Onsager { n_ao, .. } => *n_ao,
        };
        if kernel_n_ao != n_ao {
            return Err(CalcError::InvalidMolecule(format!(
                "LR-PCM kernel AO dimension {kernel_n_ao} does not match basis n_ao={n_ao}"
            )));
        }
        Ok(())
    }

    fn contract_batch(&self, d_sym_list: &[Matrix2D]) -> Vec<Matrix2D> {
        match self {
            Self::Boundary {
                response_boundary,
                potential_engine,
                matrix_scale,
                ..
            } => potential_engine.contract_lr_response_batch(
                response_boundary,
                *matrix_scale,
                d_sym_list,
            ),
            Self::Onsager {
                n_ao,
                g_resp,
                dip_x,
                dip_y,
                dip_z,
            } => {
                let n2 = n_ao * n_ao;
                d_sym_list
                    .iter()
                    .map(|d_sym| {
                        assert_eq!(d_sym.rows, *n_ao, "Onsager LR density rows mismatch");
                        assert_eq!(d_sym.cols, *n_ao, "Onsager LR density cols mismatch");
                        if g_resp.abs() < 1e-18 {
                            return Matrix2D::zeros(*n_ao, *n_ao);
                        }
                        let mut mu_tr = [0.0f64; 3];
                        for idx in 0..n2 {
                            let d = d_sym.data[idx];
                            mu_tr[0] += d * dip_x.data[idx];
                            mu_tr[1] += d * dip_y.data[idx];
                            mu_tr[2] += d * dip_z.data[idx];
                        }
                        let mut out = Matrix2D::zeros(*n_ao, *n_ao);
                        for idx in 0..n2 {
                            out.data[idx] = -g_resp
                                * (mu_tr[0] * dip_x.data[idx]
                                    + mu_tr[1] * dip_y.data[idx]
                                    + mu_tr[2] * dip_z.data[idx]);
                        }
                        out
                    })
                    .collect()
            }
        }
    }
}

/// Complete outcome of a closed-shell SCRF + LR-PCM/SMD TD-DFT calculation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SolvatedTddftResult {
    /// Ground-state solvated total free energy (Hartree, including CDS when enabled / SMD).
    pub solvated_energy_hartree: f64,
    /// Ground-state electrostatic reaction-field interaction $\frac{1}{2} \mathbf{q} \cdot \mathbf{V}^{\text{solute}}$ (kcal/mol).
    pub electrostatic_interaction_kcal_mol: f64,
    /// Non-electrostatic cavitation-dispersion-repulsion free energy (kcal/mol).
    pub cds_kcal_mol: f64,
    /// Cavity / SASA area (Angstrom^2).
    pub cavity_surface_area_angstrom2: f64,
    /// Net ground-state apparent surface charge $\sum_k q_k$.
    pub total_surface_charge: f64,
    /// Ground-state SCRF SCF iterations.
    pub scf_iterations: usize,
    /// Ground-state SCRF convergence status.
    pub converged: bool,
    /// Converged solvated ground-state wavefunction.
    pub wavefunction: ScfWavefunction,
    /// Dynamic response dielectric regime (`non_equilibrium` or `equilibrium`).
    pub response_mode: SolvationResponseMode,
    /// Effective response dielectric constant used in LR-PCM coupling ($\varepsilon_\infty = n^2$ or $\varepsilon_0$).
    pub response_epsilon: f64,
    /// Linear-response excited states evaluated atop the solvated ground state.
    pub tddft: TddftResult,
}

impl LrPcmKernel {
    /// Inherent wrapper around `SingletResponseKernel::contract_batch` for closed-shell CPKS.
    pub fn contract_batch(&self, d_sym_list: &[Matrix2D]) -> Vec<Matrix2D> {
        <Self as SingletResponseKernel>::contract_batch(self, d_sym_list)
    }
}

/// Builds a standalone linear-response reaction-field kernel (`LrPcmKernel`) for the requested
/// dielectric response regime (`Equilibrium` uses $\varepsilon_0$; `NonEquilibrium` uses $n^2$).
pub fn build_lr_pcm_kernel(
    mol: &Molecule,
    basis: &BasisSet,
    solv_opts: &SolvationOptions,
    response_mode: SolvationResponseMode,
) -> Result<(LrPcmKernel, f64), CalcError> {
    solv_opts.model.validate_native()?;
    let rf = ReactionFieldSolver::build(mol, basis, solv_opts)?;
    rf.into_lr_pcm_kernel(solv_opts, response_mode)
}

/// Executes closed-shell SCRF ground state followed by LR-PCM/SMD linear-response TD-DFT / TDA,
/// also returning the SCF reusable engines and optional DFT quadrature grid for excited-state gradients.
pub fn run_scrf_tddft_with_engines(
    mol: &Molecule,
    basis: &BasisSet,
    xc: Option<XcFunctional>,
    solv_opts: &SolvationOptions,
    td_opts: &TddftOptions,
    response_mode: SolvationResponseMode,
) -> Result<
    (
        SolvatedTddftResult,
        calchem_scf::ScfReusableEngines,
        Option<MolecularGrid>,
    ),
    CalcError,
> {
    run_scrf_tddft_inner_with_engines(mol, basis, xc, solv_opts, td_opts, response_mode, true)
}

/// Executes closed-shell SCRF ground state followed by TD-DFT / TDA in the frozen ground-state
/// static reaction field (no dynamic LR-PCM kernel), suitable for state-specific `cLR-PCM`
/// (`CorrectedLR`) correction.
pub fn run_scrf_tddft_gs_field_with_engines(
    mol: &Molecule,
    basis: &BasisSet,
    xc: Option<XcFunctional>,
    solv_opts: &SolvationOptions,
    td_opts: &TddftOptions,
    response_mode: SolvationResponseMode,
) -> Result<
    (
        SolvatedTddftResult,
        calchem_scf::ScfReusableEngines,
        Option<MolecularGrid>,
    ),
    CalcError,
> {
    run_scrf_tddft_inner_with_engines(mol, basis, xc, solv_opts, td_opts, response_mode, false)
}

fn run_scrf_tddft_inner_with_engines(
    mol: &Molecule,
    basis: &BasisSet,
    xc: Option<XcFunctional>,
    solv_opts: &SolvationOptions,
    td_opts: &TddftOptions,
    response_mode: SolvationResponseMode,
    include_lr_kernel: bool,
) -> Result<
    (
        SolvatedTddftResult,
        calchem_scf::ScfReusableEngines,
        Option<MolecularGrid>,
    ),
    CalcError,
> {
    solv_opts.model.validate_native()?;
    if td_opts.n_states == 0 {
        return Err(CalcError::InvalidMolecule(
            "TddftOptions.n_states must be >= 1".into(),
        ));
    }
    if td_opts.max_iter == 0 || !td_opts.conv_tol.is_finite() || td_opts.conv_tol <= 0.0 {
        return Err(CalcError::InvalidMolecule(
            "TddftOptions.max_iter must be >= 1 and conv_tol must be finite and > 0".into(),
        ));
    }
    if mol.multiplicity != 1 {
        return Err(CalcError::UnsupportedMethod(
            "Closed-shell solvated TD-DFT / CIS requires multiplicity = 1 (singlet reference)".into(),
        ));
    }
    let _ = basis.validate_rhf_valence(mol)?;

    let rf = ReactionFieldSolver::build(mol, basis, solv_opts)?;
    let ((scrf_res, scf_engines), grid_opt) = match xc {
        None => (
            run_scrf_rhf_inner_with_engines(mol, basis, &td_opts.scf_options, solv_opts, &rf, false)?,
            None,
        ),
        Some(func) => {
            func.validate_native()?;
            let grid = MolecularGrid::build_for_basis(mol, basis, td_opts.grid_level);
            let res = run_scrf_rks_inner_with_engines(
                mol,
                basis,
                &td_opts.scf_options,
                solv_opts,
                func,
                &grid,
                &rf,
                false,
            )?;
            (res, Some((func, grid)))
        }
    };

    let (kernel, response_epsilon) = rf.into_lr_pcm_kernel(solv_opts, response_mode)?;
    let xc_and_grid_ref = grid_opt.as_ref().map(|(f, g)| (*f, g));
    let tddft = run_tddft_from_scf_with_grid_and_engines(
        mol,
        basis,
        &scrf_res.wavefunction,
        xc_and_grid_ref,
        td_opts,
        if include_lr_kernel { Some(&kernel) } else { None },
        Some(&scf_engines),
    )?;

    let out = SolvatedTddftResult {
        solvated_energy_hartree: scrf_res.solvated_energy,
        electrostatic_interaction_kcal_mol: scrf_res.delta_g_elec_kcal_mol,
        cds_kcal_mol: scrf_res.delta_g_cds_kcal_mol,
        cavity_surface_area_angstrom2: scrf_res.cavity_surface_area_angstrom2,
        total_surface_charge: scrf_res.total_surface_charge,
        scf_iterations: scrf_res.scf_iterations,
        converged: scrf_res.converged,
        wavefunction: scrf_res.wavefunction,
        response_mode,
        response_epsilon,
        tddft,
    };
    Ok((out, scf_engines, grid_opt.map(|(_, g)| g)))
}

/// Executes closed-shell SCRF ground state followed by LR-PCM/SMD linear-response TD-DFT / TDA.
pub fn run_scrf_tddft(
    mol: &Molecule,
    basis: &BasisSet,
    xc: Option<XcFunctional>,
    solv_opts: &SolvationOptions,
    td_opts: &TddftOptions,
    response_mode: SolvationResponseMode,
) -> Result<SolvatedTddftResult, CalcError> {
    run_scrf_tddft_with_engines(mol, basis, xc, solv_opts, td_opts, response_mode).map(|(r, _, _)| r)
}

/// Complete outcome of an unrestricted open-shell SCRF + LR-PCM/SMD TD-DFT calculation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SolvatedUksTddftResult {
    pub solvated_energy_hartree: f64,
    pub electrostatic_interaction_kcal_mol: f64,
    pub cds_kcal_mol: f64,
    pub cavity_surface_area_angstrom2: f64,
    pub total_surface_charge: f64,
    pub scf_iterations: usize,
    pub converged: bool,
    pub wavefunction: UhfWavefunction,
    pub response_mode: SolvationResponseMode,
    pub response_epsilon: f64,
    pub tddft: UksTddftResult,
}

/// Executes unrestricted UHF/UKS SCRF ground state followed by LR-PCM/SMD linear-response TD-DFT / TDA,
/// reusing SCF engines and DFT grid.
pub fn run_scrf_uks_tddft_with_engines(
    mol: &Molecule,
    basis: &BasisSet,
    xc: Option<XcFunctional>,
    solv_opts: &SolvationOptions,
    td_opts: &TddftOptions,
    response_mode: SolvationResponseMode,
) -> Result<
    (
        SolvatedUksTddftResult,
        calchem_scf::ScfReusableEngines,
        Option<MolecularGrid>,
    ),
    CalcError,
> {
    solv_opts.model.validate_native()?;
    if td_opts.n_states == 0 {
        return Err(CalcError::InvalidMolecule(
            "TddftOptions.n_states must be >= 1".into(),
        ));
    }
    if td_opts.max_iter == 0 || !td_opts.conv_tol.is_finite() || td_opts.conv_tol <= 0.0 {
        return Err(CalcError::InvalidMolecule(
            "TddftOptions.max_iter must be >= 1 and conv_tol must be finite and > 0".into(),
        ));
    }
    let _ = basis.validate_uhf_valence(mol)?;
    if let Some(func) = xc {
        func.validate_native()?;
    }

    let rf = ReactionFieldSolver::build(mol, basis, solv_opts)?;
    let grid_opt = xc.map(|func| (func, MolecularGrid::build_for_basis(mol, basis, td_opts.grid_level)));
    let (scrf_res, uhf_wf, scf_engines) = run_scrf_unrestricted_inner_with_engines(
        mol,
        basis,
        &td_opts.scf_options,
        solv_opts,
        xc,
        grid_opt.as_ref().map(|(_, g)| g),
        &rf,
        false,
    )?;

    let (kernel, response_epsilon) = rf.into_lr_pcm_kernel(solv_opts, response_mode)?;
    let xc_and_grid_ref = grid_opt.as_ref().map(|(f, g)| (*f, g));
    let tddft = run_uks_tddft_from_scf_with_grid_and_engines(
        mol,
        basis,
        &uhf_wf,
        xc_and_grid_ref,
        td_opts,
        Some(&kernel),
        Some(&scf_engines),
    )?;

    let out = SolvatedUksTddftResult {
        solvated_energy_hartree: scrf_res.solvated_energy,
        electrostatic_interaction_kcal_mol: scrf_res.delta_g_elec_kcal_mol,
        cds_kcal_mol: scrf_res.delta_g_cds_kcal_mol,
        cavity_surface_area_angstrom2: scrf_res.cavity_surface_area_angstrom2,
        total_surface_charge: scrf_res.total_surface_charge,
        scf_iterations: scrf_res.scf_iterations,
        converged: scrf_res.converged,
        wavefunction: uhf_wf,
        response_mode,
        response_epsilon,
        tddft,
    };
    Ok((out, scf_engines, grid_opt.map(|(_, g)| g)))
}

/// Executes unrestricted UHF/UKS SCRF ground state followed by LR-PCM/SMD linear-response TD-DFT / TDA.
pub fn run_scrf_uks_tddft(
    mol: &Molecule,
    basis: &BasisSet,
    xc: Option<XcFunctional>,
    solv_opts: &SolvationOptions,
    td_opts: &TddftOptions,
    response_mode: SolvationResponseMode,
) -> Result<SolvatedUksTddftResult, CalcError> {
    run_scrf_uks_tddft_with_engines(mol, basis, xc, solv_opts, td_opts, response_mode)
        .map(|(r, _, _)| r)
}
