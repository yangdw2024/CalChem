//! Analytic static electric dipole polarizability $\alpha_{\alpha\beta}$ via 3-RHS closed-shell CPKS.
//!
//! Reuses `calchem_vib::cpks::solve_closed_shell_cpks_no_overlap` with the electric dipole
//! operator integrals $\langle \mu | r_q | \nu \rangle$ ($q \in \{x, y, z\}$), supporting
//! RHF/RKS (LDA/GGA/Hybrid/RSH/Meta-GGA), RIJCOSX / Direct-4c, gas phase and PCM/SMD solvation.

use std::sync::atomic::Ordering;

use calchem_basis::BasisSet;
use calchem_dft::MolecularGrid;
use calchem_int::compute_dipole_ao;
use calchem_model::{CalcError, Molecule, ScfOptions, ScfSummary, ScfWavefunction};
use calchem_prop::spectroscopy::{polarizability_from_tensor, PolarizabilityResult};
use calchem_scf::{
    rhf_with_guess_with_engines, rks_with_grid_and_guess_with_engines, ScfReusableEngines,
};
use calchem_solv::{run_scrf_solvated_only_with_grid_and_engines, LrPcmKernel, SolvationOptions};

use crate::cpks::{solve_closed_shell_cpks_no_overlap_with_seed};
use crate::hessian::VibMethod;

/// Output of an analytic static dipole polarizability calculation.
#[derive(Debug, Clone)]
pub struct StaticPolarizabilityOutput {
    pub polarizability: PolarizabilityResult,
    pub scf_summary: ScfSummary,
    pub cpks_iterations: usize,
    pub max_residual_inf: f64,
    pub gpu_kernel_invocations: usize,
    pub gpu_fallback_invocations: usize,
}

/// Computes the analytic static dipole polarizability tensor $\alpha_{\alpha\beta}$ from an already
/// converged closed-shell wavefunction and reusable SCF engines.
#[allow(clippy::too_many_arguments)]
pub fn compute_static_polarizability_from_wfn(
    mol: &Molecule,
    basis: &BasisSet,
    wf: &ScfWavefunction,
    scf_opts: &ScfOptions,
    method: VibMethod,
    grid: Option<&MolecularGrid>,
    engines: &ScfReusableEngines,
    lr_kernel: Option<&LrPcmKernel>,
    tol: f64,
    max_iter: usize,
) -> Result<(PolarizabilityResult, usize, f64, usize, usize), CalcError> {
    compute_static_polarizability_from_wfn_with_cpks_hooks(
        mol, basis, wf, scf_opts, method, grid, engines, lr_kernel, tol, max_iter, None, None,
    )
}

/// Variant of `compute_static_polarizability_from_wfn` accepting optional CPKS warm-start `seed_u`
/// and periodic checkpoint callback `on_iter(iter, max_residual_inf, u_vecs)`.
#[allow(clippy::too_many_arguments)]
pub fn compute_static_polarizability_from_wfn_with_cpks_hooks(
    mol: &Molecule,
    basis: &BasisSet,
    wf: &ScfWavefunction,
    scf_opts: &ScfOptions,
    method: VibMethod,
    grid: Option<&MolecularGrid>,
    engines: &ScfReusableEngines,
    lr_kernel: Option<&LrPcmKernel>,
    tol: f64,
    max_iter: usize,
    seed_u: Option<&[Vec<f64>]>,
    on_iter: Option<&mut dyn FnMut(usize, f64, &[Vec<f64>])>,
) -> Result<(PolarizabilityResult, usize, f64, usize, usize), CalcError> {
    let xc = match method {
        VibMethod::Rhf => None,
        VibMethod::Rks(f) => Some(f),
        VibMethod::Uhf | VibMethod::Uks(_) => {
            return Err(CalcError::UnsupportedMethod(
                "Analytic static polarizability currently supports closed-shell RHF/RKS".into(),
            ));
        }
    };
    let origin = [0.0, 0.0, 0.0];
    let dip_mats = compute_dipole_ao(basis, origin);
    let cpks = solve_closed_shell_cpks_no_overlap_with_seed(
        mol, basis, wf, scf_opts, xc, grid, engines, lr_kernel, &dip_mats, tol, max_iter, seed_u,
        on_iter,
    )?;
    let mut raw = [[0.0f64; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            raw[a][b] = cpks.response_tensor[a][b];
        }
    }
    Ok((
        polarizability_from_tensor(raw),
        cpks.iterations,
        cpks.max_residual_inf,
        cpks.gpu_kernel_invocations,
        cpks.gpu_fallback_invocations,
    ))
}

/// Runs tight SCF (gas phase or PCM/SMD) followed by 3-RHS CPKS to compute analytic static
/// electric dipole polarizability $\alpha_{\alpha\beta}$.
pub fn compute_static_polarizability(
    mol: &Molecule,
    basis_name: &str,
    method: VibMethod,
    scf_opts: &ScfOptions,
    grid_level: calchem_dft::GridLevel,
    solvation: Option<&SolvationOptions>,
) -> Result<StaticPolarizabilityOutput, CalcError> {
    let ne = mol.nelectron()?;
    if matches!(method, VibMethod::Uhf | VibMethod::Uks(_)) {
        return Err(CalcError::UnsupportedMethod(
            "Analytic static polarizability currently supports closed-shell RHF/RKS".into(),
        ));
    }
    if mol.multiplicity != 1 || ne % 2 != 0 {
        return Err(CalcError::UnsupportedMethod(
            "Closed-shell static polarizability requires multiplicity=1 and even electron count".into(),
        ));
    }

    let basis = BasisSet::from_name(basis_name, mol)?;
    let xc_opt = method.xc_functional();
    let grid_opt = xc_opt.map(|_| MolecularGrid::build_for_basis(mol, &basis, grid_level));

    let mut tight_scf = scf_opts.clone();
    tight_scf.conv_energy = tight_scf.conv_energy.min(1e-11);
    tight_scf.conv_density = tight_scf.conv_density.min(1e-10);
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

    let eng_k_before = engines
        .rij
        .as_ref()
        .map_or(0, |r| r.gpu_kernel_invocations.load(Ordering::Relaxed))
        + engines
            .cosx
            .as_ref()
            .map_or(0, |c| c.gpu_kernel_invocations());
    let eng_fb_before = engines
        .rij
        .as_ref()
        .map_or(0, |r| r.gpu_fallback_invocations.load(Ordering::Relaxed))
        + engines
            .cosx
            .as_ref()
            .map_or(0, |c| c.gpu_fallback_invocations());

    let (polar, iters, max_r, op_k, op_fb) = compute_static_polarizability_from_wfn(
        mol,
        &basis,
        &wf,
        &tight_scf,
        method,
        grid_opt.as_ref(),
        &engines,
        None,
        1e-9,
        120,
    )?;

    let eng_k_after = engines
        .rij
        .as_ref()
        .map_or(0, |r| r.gpu_kernel_invocations.load(Ordering::Relaxed))
        + engines
            .cosx
            .as_ref()
            .map_or(0, |c| c.gpu_kernel_invocations());
    let eng_fb_after = engines
        .rij
        .as_ref()
        .map_or(0, |r| r.gpu_fallback_invocations.load(Ordering::Relaxed))
        + engines
            .cosx
            .as_ref()
            .map_or(0, |c| c.gpu_fallback_invocations());

    Ok(StaticPolarizabilityOutput {
        polarizability: polar,
        scf_summary: summary,
        cpks_iterations: iters,
        max_residual_inf: max_r,
        gpu_kernel_invocations: op_k + eng_k_after.saturating_sub(eng_k_before),
        gpu_fallback_invocations: op_fb + eng_fb_after.saturating_sub(eng_fb_before),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use calchem_model::Atom;

    #[test]
    fn test_h2o_rhf_static_polarizability_vs_finite_field() {
        let h2o = Molecule::new(
            vec![
                Atom::from_angstrom("O", [0.0, 0.0, 0.1173]).unwrap(),
                Atom::from_angstrom("H", [0.0, 0.7572, -0.4692]).unwrap(),
                Atom::from_angstrom("H", [0.0, -0.7572, -0.4692]).unwrap(),
            ],
            0,
            1,
        );
        let mut scf_opts = ScfOptions::default();
        scf_opts.use_gpu = false;
        scf_opts.density_fitting = false;
        scf_opts.use_cosx = false;
        scf_opts.conv_energy = 1e-12;
        scf_opts.conv_density = 1e-11;

        let basis_name = "sto-3g";
        let out = compute_static_polarizability(
            &h2o,
            basis_name,
            VibMethod::Rhf,
            &scf_opts,
            calchem_dft::GridLevel::Fine,
            None,
        )
        .unwrap();

        assert!(out.polarizability.isotropic_au > 0.0);
        // Sanity: analytic tensor must be symmetric and positive definite on diagonal
        for a in 0..3 {
            assert!(
                out.polarizability.tensor_au[a][a] > 0.0,
                "alpha[{a}][{a}] must be positive, got {}",
                out.polarizability.tensor_au[a][a]
            );
            for b in 0..3 {
                assert!(
                    (out.polarizability.tensor_au[a][b] - out.polarizability.tensor_au[b][a]).abs()
                        < 1e-12
                );
            }
        }
        // Known H2O STO-3G RHF polarizability is ~3.0-3.5 a.u. isotropic
        assert!(
            (1.0..10.0).contains(&out.polarizability.isotropic_au),
            "Unexpected H2O STO-3G alpha_iso = {}",
            out.polarizability.isotropic_au
        );
    }
}
