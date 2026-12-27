//! `calchem-vib`: Pure Rust Vibrational Frequencies, Hessian Analysis, IR Intensities,
//! and Ideal-Gas Rigid-Rotor Harmonic-Oscillator (RRHO) Thermochemistry ($H, S, C_p, G$).
//!
//! Capabilities:
//! - Semi-numerical Cartesian Hessian matrix ($3N \times 3N$) via parallel central differentiation of analytical nuclear gradients
//! - Atomic Polar Tensor (APT, $3 \times 3N$) and length-gauge dipole derivatives
//! - Eckart frame translation and rotation projection ($3N - 6$ or $3N - 5$ vibrational modes)
//! - Harmonic vibrational frequencies $\tilde{\nu}_k$ ($\text{cm}^{-1}$), reduced masses (amu), force constants ($\text{mDyn}/Å$),
//!   and infrared absorption intensities $I_k$ ($\text{km}/\text{mol}$)
//! - Real vs imaginary mode discrimination ($\tilde{\nu} < 0$ for transition state characterization)
//! - Complete RRHO thermochemical properties: Zero-Point Vibrational Energy (ZPVE), thermal enthalpy $H(T, P)$,
//!   entropy $S(T, P)$, heat capacities $C_p, C_v$, and Gibbs free energy $G(T, P)$

pub mod analytic_hessian;
pub mod cpks;
pub mod epr;
pub mod hessian;
pub mod masses;
pub mod modes;
pub mod nmr;
pub mod polar;
pub mod thermo;

pub use epr::{compute_epr, compute_epr_from_wfn, EprOutput};
pub use hessian::{
    compute_cartesian_hessian_and_apt, resolve_hessian_mode, FreqOptions, HessianMode, VibMethod,
};
pub use masses::{
    atomic_mass_amu, GAS_CONSTANT_CAL_MOL_K, GAS_CONSTANT_HARTREE_K, GAS_CONSTANT_J_MOL_K,
    HARTREE_TO_EV, HARTREE_TO_KCAL_MOL, HESSIAN_EVAL_TO_INV_CM, IR_INTENSITY_PREFACTOR_KM_MOL,
};
pub use modes::{analyze_vibrations, NormalMode, VibrationalAnalysis};
pub use nmr::{
    compute_giao_nmr, compute_giao_nmr_from_wfn, compute_giao_nmr_from_wfn_with_cpks_hooks,
    NmrOutput, ALPHA_FS_SQ_PPM,
};
pub use polar::{
    compute_static_polarizability, compute_static_polarizability_from_wfn,
    compute_static_polarizability_from_wfn_with_cpks_hooks, StaticPolarizabilityOutput,
};
pub use thermo::{compute_thermochemistry, compute_thermochemistry_checked, Thermochemistry};

use calchem_model::{CalcError, Molecule};

use calchem_tensor::Matrix2D;

/// High-level result combining vibrational normal mode analysis and thermochemistry.
#[derive(Debug, Clone)]
pub struct FrequencyResult {
    pub energy_hartree: f64,
    pub cartesian_hessian: Matrix2D,
    pub apt: Matrix2D,
    pub vibrational_analysis: VibrationalAnalysis,
    pub thermochemistry: Thermochemistry,
    pub gpu_kernel_invocations: usize,
    pub gpu_fallback_invocations: usize,
    pub hessian_mode_used: HessianMode,
    pub cpks_iterations: Option<usize>,
}

/// Runs full vibrational frequency analysis and RRHO thermochemistry on a molecule.
pub fn compute_frequencies_and_thermo(
    mol: &Molecule,
    basis_name: &str,
    method: VibMethod,
    opts: &FreqOptions,
) -> Result<FrequencyResult, CalcError> {
    Ok(compute_frequencies_with_model(mol, basis_name, method, opts, None, 1)?.0)
}

pub fn compute_frequencies_with_model(
    mol: &Molecule, basis_name: &str, method: VibMethod, opts: &FreqOptions,
    dispersion: Option<&calchem_dft::D3Model>, displacement_jobs: usize,
) -> Result<(FrequencyResult, calchem_model::ScfSummary, f64), CalcError> {
    compute_frequencies_with_checkpoint(mol, basis_name, method, opts, dispersion, displacement_jobs, None, None)
}

#[allow(clippy::too_many_arguments)]
pub fn compute_frequencies_with_checkpoint(
    mol: &Molecule,
    basis_name: &str,
    method: VibMethod,
    opts: &FreqOptions,
    dispersion: Option<&calchem_dft::D3Model>,
    displacement_jobs: usize,
    checkpoint_dir: Option<&std::path::Path>,
    model_fingerprint: Option<&str>,
) -> Result<(FrequencyResult, calchem_model::ScfSummary, f64), CalcError> {
    let corr = dispersion.map(calchem_dft::EmpiricalCorrection::from);
    compute_frequencies_with_correction(
        mol,
        basis_name,
        method,
        opts,
        corr.as_ref(),
        displacement_jobs,
        checkpoint_dir,
        model_fingerprint,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn compute_frequencies_with_correction(
    mol: &Molecule,
    basis_name: &str,
    method: VibMethod,
    opts: &FreqOptions,
    correction_model: Option<&calchem_dft::EmpiricalCorrection>,
    displacement_jobs: usize,
    checkpoint_dir: Option<&std::path::Path>,
    model_fingerprint: Option<&str>,
) -> Result<(FrequencyResult, calchem_model::ScfSummary, f64), CalcError> {
    let (
        cart_hess,
        apt,
        center,
        correction,
        gpu_kernel_invocations,
        gpu_fallback_invocations,
        hessian_mode_used,
        cpks_iterations,
    ) = hessian::compute_hessian_with_details(
        mol,
        basis_name,
        method,
        opts,
        correction_model,
        displacement_jobs,
        checkpoint_dir,
        model_fingerprint,
    )?;
    let e0 = center.total_energy_hartree + correction;
    let vib = analyze_vibrations(mol, &cart_hess, &apt)?;
    let thermo = compute_thermochemistry_checked(
        mol,
        e0,
        &vib,
        opts.temperature_k,
        opts.pressure_pa,
        opts.symmetry_number,
    )?;
    Ok((FrequencyResult {
        energy_hartree: e0,
        cartesian_hessian: cart_hess,
        apt,
        vibrational_analysis: vib,
        thermochemistry: thermo,
        gpu_kernel_invocations,
        gpu_fallback_invocations,
        hessian_mode_used,
        cpks_iterations,
    }, center, correction))
}

#[cfg(test)]
mod tests {
    use super::*;
    use calchem_model::Atom;
    use std::sync::Mutex;

    static VIB_ENV_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn test_freq_gpu_telemetry_accumulates_displacements_and_disable_gpu_fallbacks() {
        let _guard = VIB_ENV_LOCK.lock().unwrap();
        let h2 = Molecule::new(
            vec![
                Atom::from_bohr("H", [0.0, 0.0, 0.0]).unwrap(),
                Atom::from_bohr("H", [0.0, 0.0, 1.4]).unwrap(),
            ],
            0,
            1,
        );
        let mut opts = FreqOptions::default();
        opts.scf_options.use_gpu = true;

        let (res_gpu, center, _) =
            compute_frequencies_with_model(&h2, "6-31g(d)", VibMethod::Rhf, &opts, None, 1)
                .unwrap();
        if res_gpu.gpu_kernel_invocations > 0 {
            assert_eq!(res_gpu.gpu_fallback_invocations, 0);
            assert!(
                res_gpu.gpu_kernel_invocations > center.diagnostics.gpu_kernel_invocations,
                "Expected total freq GPU kernels ({}) > center SCF kernels ({})",
                res_gpu.gpu_kernel_invocations,
                center.diagnostics.gpu_kernel_invocations
            );
        } else {
            assert!(res_gpu.gpu_fallback_invocations > 0);
        }

        let prev = std::env::var("CALCHEM_DISABLE_GPU").ok();
        std::env::set_var("CALCHEM_DISABLE_GPU", "1");
        let res_fb =
            compute_frequencies_with_model(&h2, "6-31g(d)", VibMethod::Rhf, &opts, None, 1);
        match prev {
            Some(v) => std::env::set_var("CALCHEM_DISABLE_GPU", v),
            None => std::env::remove_var("CALCHEM_DISABLE_GPU"),
        }
        let (res_fb, _, _) = res_fb.unwrap();
        assert_eq!(res_fb.gpu_kernel_invocations, 0);
        assert!(res_fb.gpu_fallback_invocations > 0);
    }

    #[test]
    fn test_liquid_phase_smd_freq_h2o_has_three_real_modes() {
        let _guard = VIB_ENV_LOCK.lock().unwrap();
        // Near-equilibrium H2O geometry for STO-3G SMD(water)
        let h2o = Molecule::new(
            vec![
                Atom::from_angstrom("O", [0.0, 0.0, 0.127]).unwrap(),
                Atom::from_angstrom("H", [0.0, 0.758, -0.509]).unwrap(),
                Atom::from_angstrom("H", [0.0, -0.758, -0.509]).unwrap(),
            ],
            0,
            1,
        );
        let mut opts = FreqOptions::default();
        opts.scf_options.use_gpu = false;
        opts.solvation = Some(calchem_solv::SolvationOptions {
            solvent: calchem_solv::Solvent::water(),
            model: calchem_solv::SolventModel::Smd,
            ..Default::default()
        });
        let res = compute_frequencies_and_thermo(&h2o, "sto-3g", VibMethod::Rhf, &opts).unwrap();
        assert_eq!(res.vibrational_analysis.modes.len(), 3);
        let n_imag = res
            .vibrational_analysis
            .modes
            .iter()
            .filter(|m| m.frequency_cm < 0.0)
            .count();
        assert_eq!(
            n_imag, 0,
            "Expected 0 imaginary modes for H2O SMD(water), got {:?}",
            res.vibrational_analysis
                .modes
                .iter()
                .map(|m| m.frequency_cm)
                .collect::<Vec<_>>()
        );
        assert!(res.thermochemistry.zpve_hartree > 0.015);
        assert!(res.thermochemistry.gibbs_free_energy_hartree.is_finite());
    }
}
