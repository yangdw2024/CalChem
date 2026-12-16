use calchem_dft::{GridLevel, XcFunctional};
use calchem_model::{Atom, Molecule, ScfOptions};
use calchem_vib::{compute_frequencies_and_thermo, FreqOptions, VibMethod};

fn water_mol() -> Molecule {
    // Near-equilibrium H2O geometry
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

#[test]
fn test_water_b3lyp_vibrational_frequencies_and_thermo() {
    let mol = water_mol();
    let opts = FreqOptions {
        step_bohr: 0.002,
        grid_level: GridLevel::Coarse,
        temperature_k: 298.15,
        pressure_pa: 101325.0,
        symmetry_number: Some(2), // C2v water
        scf_options: ScfOptions {
            conv_energy: 1e-11,
            conv_density: 1e-9,
            ..Default::default()
        },
        solvation: None,
        ..Default::default()
    };

    let res =
        compute_frequencies_and_thermo(&mol, "6-31g", VibMethod::Rks(XcFunctional::B3lyp), &opts)
            .unwrap();

    let vib = &res.vibrational_analysis;
    let thermo = &res.thermochemistry;

    // Water is non-linear: exactly 3N - 6 = 3 vibrational modes
    assert!(!vib.is_linear);
    assert_eq!(vib.n_trans_rot, 6);
    assert_eq!(vib.n_vib, 3);
    assert_eq!(vib.modes.len(), 3);

    for m in &vib.modes {
        println!(
            "Mode #{}: freq = {:.2} cm^-1, red_mass = {:.3} amu, k = {:.3} mDyn/A, IR = {:.3} km/mol",
            m.mode_index, m.frequency_cm, m.reduced_mass_amu, m.force_constant_m_dyn_a, m.ir_intensity_km_mol
        );
    }

    // Verify 6 translation/rotation modes have tiny residual eigenvalues
    for &res_lam in &vib.trans_rot_residuals {
        assert!(
            res_lam.abs() < 5e-4,
            "Translation/rotation residual eigenvalue too large: {res_lam:.3e}"
        );
    }

    // Verify all 3 modes are real (local minimum on PES)
    for mode in &vib.modes {
        assert!(
            !mode.is_imaginary,
            "Mode {} should be real, got freq={}",
            mode.mode_index, mode.frequency_cm
        );
        assert!(
            mode.frequency_cm > 1000.0,
            "Frequency should be > 1000 cm^-1, got {}",
            mode.frequency_cm
        );
        assert!(mode.reduced_mass_amu > 0.9 && mode.reduced_mass_amu < 2.5);
        assert!(mode.ir_intensity_km_mol >= 0.0);
    }

    // Mode 1: H-O-H bend (expected ~1600 - 1800 cm^-1)
    let bend = &vib.modes[0];
    assert!(
        (1500.0..=1900.0).contains(&bend.frequency_cm),
        "Bending mode frequency expected in [1500, 1900] cm^-1, got {:.1}",
        bend.frequency_cm
    );
    assert!(
        bend.ir_intensity_km_mol > 1.0,
        "Water bending mode has strong IR intensity"
    );
    // Modes 2 & 3: Symmetric & Asymmetric stretches (expected ~3700 - 4100 cm^-1)
    let sym_str = &vib.modes[1];
    let asym_str = &vib.modes[2];
    assert!(
        bend.ir_intensity_km_mol > sym_str.ir_intensity_km_mol,
        "Water bending mode IR intensity should exceed symmetric stretch"
    );
    assert!(
        (3500.0..=4200.0).contains(&sym_str.frequency_cm),
        "Symmetric stretch expected in [3500, 4200] cm^-1, got {:.1}",
        sym_str.frequency_cm
    );
    assert!(
        (3600.0..=4300.0).contains(&asym_str.frequency_cm),
        "Asymmetric stretch expected in [3600, 4300] cm^-1, got {:.1}",
        asym_str.frequency_cm
    );
    assert!(asym_str.frequency_cm >= sym_str.frequency_cm);

    // Verify RRHO Thermochemistry
    assert!(thermo.zpve_hartree > 0.018 && thermo.zpve_hartree < 0.026);
    assert!(thermo.zpve_kcal_mol > 11.0 && thermo.zpve_kcal_mol < 16.0);
    assert!(thermo.e_thermal_correction_hartree > thermo.zpve_hartree);
    assert!(thermo.enthalpy_correction_hartree > thermo.e_thermal_correction_hartree);
    assert!(thermo.s_total_cal_mol_k > 40.0 && thermo.s_total_cal_mol_k < 55.0);
    assert!(thermo.cp_cal_mol_k > thermo.cv_cal_mol_k);
    assert!((thermo.cp_cal_mol_k - thermo.cv_cal_mol_k - 1.9872).abs() < 1e-3);
    assert!(thermo.gibbs_free_energy_hartree < thermo.enthalpy_hartree);
}

#[test]
fn test_diatomic_linear_hbr_ecp_frequencies() {
    // HBr / LANL2DZ with scalar relativistic ECP on Br
    let hbr = Molecule::new(
        vec![
            Atom::from_angstrom("Br", [0.0, 0.0, 0.0]).unwrap(),
            Atom::from_angstrom("H", [0.0, 0.0, 1.414]).unwrap(),
        ],
        0,
        1,
    );

    let opts = FreqOptions {
        step_bohr: 0.002,
        grid_level: GridLevel::Coarse,
        temperature_k: 298.15,
        pressure_pa: 101325.0,
        symmetry_number: Some(1),
        scf_options: ScfOptions {
            conv_energy: 1e-11,
            conv_density: 1e-9,
            ..Default::default()
        },
        solvation: None,
        ..Default::default()
    };

    let res =
        compute_frequencies_and_thermo(&hbr, "lanl2dz", VibMethod::Rks(XcFunctional::B3lyp), &opts)
            .unwrap();

    let vib = &res.vibrational_analysis;
    assert!(vib.is_linear);
    assert_eq!(vib.n_trans_rot, 5);
    assert_eq!(vib.n_vib, 1);
    assert_eq!(vib.modes.len(), 1);

    let stretch = &vib.modes[0];
    assert!(!stretch.is_imaginary);
    // H-Br stretch expected in 2300 - 2800 cm^-1
    assert!(
        (2200.0..=2900.0).contains(&stretch.frequency_cm),
        "HBr stretch expected in [2200, 2900] cm^-1, got {:.1}",
        stretch.frequency_cm
    );
    // Reduced mass of H-Br should be close to H mass (~1.0 amu)
    assert!((stretch.reduced_mass_amu - 1.0).abs() < 0.05);
}

#[test]
fn test_monoatomic_he_freq_and_invalid_thermo_params() {
    let he = Molecule::new(vec![Atom::from_bohr("He", [0.0, 0.0, 0.0]).unwrap()], 0, 1);
    let opts = FreqOptions {
        grid_level: GridLevel::Coarse,
        ..Default::default()
    };
    let res = compute_frequencies_and_thermo(&he, "sto-3g", VibMethod::Rhf, &opts).unwrap();
    assert_eq!(res.vibrational_analysis.n_vib, 0);
    assert!(res.vibrational_analysis.modes.is_empty());
    assert_eq!(res.thermochemistry.zpve_hartree, 0.0);
    assert!(res.thermochemistry.s_trans_cal_mol_k > 20.0);
    assert!(res.thermochemistry.s_rot_cal_mol_k == 0.0);

    for bad in [
        FreqOptions { temperature_k: 0.0, ..opts.clone() },
        FreqOptions { temperature_k: f64::NAN, ..opts.clone() },
        FreqOptions { pressure_pa: -1.0, ..opts.clone() },
        FreqOptions { symmetry_number: Some(0), ..opts.clone() },
    ] {
        assert!(compute_frequencies_and_thermo(&he, "sto-3g", VibMethod::Rhf, &bad).is_err());
    }
    assert!(calchem_vib::compute_thermochemistry_checked(
        &he,
        -2.8,
        &res.vibrational_analysis,
        -10.0,
        101325.0,
        None,
    )
    .is_err());
}

#[test]
fn test_analytic_vs_numerical_hessian_and_apt_water_suite() {
    use calchem_dft::D3Model;
    use calchem_model::CosxGridLevel;
    use calchem_solv::{SolvationOptions, Solvent, SolventModel};
    use calchem_vib::HessianMode;

    let mol = water_mol();
    let base_scf = ScfOptions {
        conv_energy: 1e-12,
        conv_density: 1e-10,
        max_iter: 150,
        ..Default::default()
    };

    let mut cases: Vec<(&str, VibMethod, &str, ScfOptions, Option<SolvationOptions>, f64)> = vec![
        ("rhf_exact", VibMethod::Rhf, "6-31G(d)", base_scf.clone(), None, 1e-5),
        ("pbe_exact", VibMethod::Rks(XcFunctional::Pbe), "6-31G(d)", base_scf.clone(), None, 1.5e-5),
        ("b3lyp_exact", VibMethod::Rks(XcFunctional::B3lyp), "6-31G(d)", base_scf.clone(), None, 1.5e-5),
        ("wb97xd_exact", VibMethod::Rks(XcFunctional::Wb97xd), "6-31G(d)", base_scf.clone(), None, 2e-5),
        ("r2scan_rij", VibMethod::Rks(XcFunctional::R2scan), "6-31G(d)", ScfOptions { density_fitting: true, ..base_scf.clone() }, None, 2e-5),
        ("m062x_exact", VibMethod::Rks(XcFunctional::M062x), "6-31G(d)", base_scf.clone(), None, 3e-5),
        (
            "b3lyp_rijcosx",
            VibMethod::Rks(XcFunctional::B3lyp),
            "6-31G(d)",
            ScfOptions {
                density_fitting: true,
                use_cosx: true,
                cosx_grid: CosxGridLevel::Medium,
                ..base_scf.clone()
            },
            None,
            2.5e-5,
        ),
        (
            "b3lyp_smd_water",
            VibMethod::Rks(XcFunctional::B3lyp),
            "6-31G(d)",
            base_scf.clone(),
            Some(SolvationOptions {
                solvent: Solvent::water(),
                model: SolventModel::Smd,
                ..Default::default()
            }),
            3e-5,
        ),
    ];

    if calchem_cuda::is_cuda_available() {
        cases.push((
            "b3lyp_rijcosx_smd_gpu",
            VibMethod::Rks(XcFunctional::B3lyp),
            "6-31G(d)",
            ScfOptions {
                density_fitting: true,
                use_cosx: true,
                cosx_grid: CosxGridLevel::Medium,
                use_gpu: true,
                ..base_scf.clone()
            },
            Some(SolvationOptions {
                solvent: Solvent::water(),
                model: SolventModel::Smd,
                ..Default::default()
            }),
            4e-5,
        ));
    }

    for (label, method, basis, scf_opts, solv, hess_tol) in cases {
        let grid_level = if matches!(method, VibMethod::Rks(XcFunctional::M062x | XcFunctional::R2scan)) {
            GridLevel::Fine
        } else {
            GridLevel::Medium
        };
        let opts_ana = FreqOptions {
            grid_level,
            scf_options: scf_opts.clone(),
            solvation: solv.clone(),
            hessian_mode: HessianMode::Analytic,
            ..Default::default()
        };
        let opts_num = FreqOptions {
            step_bohr: 0.001,
            grid_level,
            scf_options: scf_opts,
            solvation: solv,
            hessian_mode: HessianMode::Numerical,
            ..Default::default()
        };
        let d3 = if label == "pbe_exact" {
            Some(D3Model::d3bj("pbe").unwrap())
        } else {
            None
        };
        let (res_ana, _, _) =
            calchem_vib::compute_frequencies_with_model(&mol, basis, method, &opts_ana, d3.as_ref(), 1)
                .unwrap_or_else(|e| panic!("{label} analytic failed: {e:?}"));
        let (res_num, _, _) =
            calchem_vib::compute_frequencies_with_model(&mol, basis, method, &opts_num, d3.as_ref(), 1)
                .unwrap_or_else(|e| panic!("{label} numerical failed: {e:?}"));

        assert_eq!(res_ana.hessian_mode_used, HessianMode::Analytic);
        assert_eq!(res_num.hessian_mode_used, HessianMode::Numerical);
        assert!(res_ana.cpks_iterations.is_some());

        let max_h_err = res_ana
            .cartesian_hessian
            .data
            .iter()
            .zip(&res_num.cartesian_hessian.data)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        let max_nu_err = res_ana
            .vibrational_analysis
            .modes
            .iter()
            .zip(&res_num.vibrational_analysis.modes)
            .map(|(a, b)| (a.frequency_cm - b.frequency_cm).abs())
            .fold(0.0f64, f64::max);
        let max_ir_err = res_ana
            .vibrational_analysis
            .modes
            .iter()
            .zip(&res_num.vibrational_analysis.modes)
            .map(|(a, b)| (a.ir_intensity_km_mol - b.ir_intensity_km_mol).abs())
            .fold(0.0f64, f64::max);
        eprintln!(
            "[{label}] max|H_ana-H_num|={max_h_err:.3e} max|d_nu|={max_nu_err:.4} cm-1 max|d_IR|={max_ir_err:.4} km/mol cpks_iters={:?} gpu_k={} gpu_fb={}",
            res_ana.cpks_iterations, res_ana.gpu_kernel_invocations, res_ana.gpu_fallback_invocations
        );
        assert!(
            max_h_err <= hess_tol,
            "{label}: max|H_ana - H_num| = {max_h_err:.3e} > {hess_tol:.3e}"
        );
        assert!(
            max_nu_err <= 1.0,
            "{label}: max|Δν| = {max_nu_err:.4} cm^-1 > 1.0"
        );
        assert!(
            max_ir_err <= 0.5,
            "{label}: max|ΔIR| = {max_ir_err:.4} km/mol > 0.5"
        );
        if opts_ana.scf_options.use_gpu {
            assert!(res_ana.gpu_kernel_invocations > 0);
            assert_eq!(res_ana.gpu_fallback_invocations, 0);
        }
    }

    // Also verify unsupported UHF with HessianMode::Analytic fails pre-SCF cleanly.
    let mut bad_uhf = FreqOptions::default();
    bad_uhf.hessian_mode = HessianMode::Analytic;
    assert!(compute_frequencies_and_thermo(&mol, "sto-3g", VibMethod::Uhf, &bad_uhf).is_err());
}
