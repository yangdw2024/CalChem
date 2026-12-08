use calchem_basis::BasisSet;
use calchem_dft::{GridLevel, XcFunctional};
use calchem_model::{Atom, Molecule, ScfOptions};
use calchem_solv::{
    run_scrf_tddft, BoundaryMatrix, CavityOptions, CavityPotentialEngine, LrPcmKernel,
    MolecularCavity, SolvationOptions, SolvationResponseMode, Solvent, SolventModel,
};
use calchem_tddft::{run_tddft, SingletResponseKernel, SpinManifold, TddftOptions};
use calchem_tensor::Matrix2D;

fn water_molecule() -> Molecule {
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
fn test_lr_pcm_vacuum_limit_matches_gas_tddft() {
    let mol = water_molecule();
    let basis = BasisSet::from_name("6-31g(d)", &mol).unwrap();
    let scf_opts = ScfOptions {
        conv_energy: 1e-10,
        conv_density: 1e-8,
        direct: Some(false),
        ..Default::default()
    };
    let td_opts = TddftOptions {
        n_states: 3,
        tda: false,
        manifold: SpinManifold::Both,
        grid_level: GridLevel::Medium,
        conv_tol: 1e-8,
        scf_options: scf_opts,
        ..Default::default()
    };

    let gas = run_tddft(&mol, &basis, Some(XcFunctional::B3lyp), &td_opts).unwrap();
    let vac_solvent = Solvent::custom("vacuum", 1.0, 1.0, 0.0, 0.0);

    for model in [SolventModel::IefPcm, SolventModel::Cpcm, SolventModel::Onsager] {
        let solv_opts = SolvationOptions {
            solvent: vac_solvent.clone(),
            model,
            include_cds: false,
            ..Default::default()
        };
        let vac = run_scrf_tddft(
            &mol,
            &basis,
            Some(XcFunctional::B3lyp),
            &solv_opts,
            &td_opts,
            SolvationResponseMode::NonEquilibrium,
        )
        .unwrap();

        assert!(
            (vac.solvated_energy_hartree - gas.ground_energy_hartree).abs() < 1e-10,
            "{model:?}: vacuum SCF energy mismatch"
        );
        for (vs, gs) in vac.tddft.states.iter().zip(gas.states.iter()) {
            assert_eq!(vs.label, gs.label);
            assert!(
                (vs.excitation_energy_hartree - gs.excitation_energy_hartree).abs() < 1e-10,
                "{model:?} {}: vac={} vs gas={}",
                vs.label,
                vs.excitation_energy_hartree,
                gs.excitation_energy_hartree
            );
        }
    }
}

#[test]
fn test_lr_pcm_kernel_matches_finite_difference_of_reaction_field() {
    let mol = water_molecule();
    let basis = BasisSet::from_name("6-31g(d)", &mol).unwrap();
    let n_ao = basis.n_ao;
    let solvent = Solvent::water();
    let eps_resp = solvent.refractive_index * solvent.refractive_index;

    let cavity = MolecularCavity::build(&mol, &CavityOptions::default());
    let response_boundary =
        BoundaryMatrix::build_for_model(&cavity, SolventModel::IefPcm, eps_resp).unwrap();
    let potential_engine = CavityPotentialEngine::build(&mol, &basis, &cavity).unwrap();

    // Build an arbitrary symmetric perturbation matrix d_sym and base density p0
    let mut p0 = Matrix2D::zeros(n_ao, n_ao);
    let mut d_sym = Matrix2D::zeros(n_ao, n_ao);
    for i in 0..n_ao {
        for j in i..n_ao {
            let pv = ((i * 5 + j * 3 + 1) as f64 * 0.17).cos() * 0.05;
            let dv = ((i * 7 + j * 11 + 2) as f64 * 0.29).sin() * 0.25;
            p0.set(i, j, pv);
            p0.set(j, i, pv);
            d_sym.set(i, j, dv);
            d_sym.set(j, i, dv);
        }
    }

    let eval_rf = |p: &Matrix2D| -> Matrix2D {
        let v_sol = potential_engine.compute_solute_potential(p);
        let q = response_boundary
            .solve_surface_charges_with_gauss(&v_sol, 1.0, 1.0, None)
            .unwrap();
        potential_engine.compute_reaction_field_matrix(&q)
    };

    let h = 1e-5;
    let mut p_plus = p0.clone();
    let mut p_minus = p0.clone();
    for idx in 0..(n_ao * n_ao) {
        p_plus.data[idx] += h * d_sym.data[idx];
        p_minus.data[idx] -= h * d_sym.data[idx];
    }
    let rf_plus = eval_rf(&p_plus);
    let rf_minus = eval_rf(&p_minus);

    let kernel = LrPcmKernel::Boundary {
        n_ao,
        response_boundary,
        potential_engine,
        matrix_scale: 1.0,
    };
    let batch = kernel.contract_batch(&[d_sym.clone()]);
    let ana = &batch[0];

    let mut max_err = 0.0f64;
    let mut max_asym = 0.0f64;
    let mut quad_form = 0.0f64;
    for i in 0..n_ao {
        for j in 0..n_ao {
            let fd = (rf_plus.get(i, j) - rf_minus.get(i, j)) / (2.0 * h);
            max_err = max_err.max((ana.get(i, j) - fd).abs());
            max_asym = max_asym.max((ana.get(i, j) - ana.get(j, i)).abs());
            quad_form += d_sym.get(i, j) * ana.get(i, j);
        }
    }

    assert!(
        max_err < 1e-10,
        "LR-PCM kernel analytic vs central FD mismatch: max_err={max_err:.3e}"
    );
    assert!(max_asym < 1e-12, "LR-PCM response matrix must be symmetric: {max_asym:.3e}");
    assert!(
        quad_form <= 1e-12,
        "LR-PCM reaction field must be negative-semidefinite, got Tr(D V_rf)={quad_form:.3e}"
    );
}

#[test]
fn test_lr_pcm_noneq_vs_eq_singlet_shift_and_triplet_invariance() {
    let mol = water_molecule();
    let basis = BasisSet::from_name("6-31g(d)", &mol).unwrap();
    let solv_opts = SolvationOptions {
        solvent: Solvent::water(),
        model: SolventModel::IefPcm,
        ..Default::default()
    };

    for tda in [true, false] {
        let td_opts = TddftOptions {
            n_states: 2,
            tda,
            manifold: SpinManifold::Both,
            grid_level: GridLevel::Medium,
            conv_tol: 1e-8,
            scf_options: ScfOptions {
                conv_energy: 1e-10,
                conv_density: 1e-8,
                direct: Some(false),
                ..Default::default()
            },
            ..Default::default()
        };

        let gas = run_tddft(&mol, &basis, Some(XcFunctional::B3lyp), &td_opts).unwrap();
        let neq = run_scrf_tddft(
            &mol,
            &basis,
            Some(XcFunctional::B3lyp),
            &solv_opts,
            &td_opts,
            SolvationResponseMode::NonEquilibrium,
        )
        .unwrap();
        let eq = run_scrf_tddft(
            &mol,
            &basis,
            Some(XcFunctional::B3lyp),
            &solv_opts,
            &td_opts,
            SolvationResponseMode::Equilibrium,
        )
        .unwrap();

        let s1_gas = gas.states.iter().find(|s| s.label == "S1").unwrap();
        let s1_neq = neq.tddft.states.iter().find(|s| s.label == "S1").unwrap();
        let s1_eq = eq.tddft.states.iter().find(|s| s.label == "S1").unwrap();
        let t1_neq = neq.tddft.states.iter().find(|s| s.label == "T1").unwrap();
        let t1_eq = eq.tddft.states.iter().find(|s| s.label == "T1").unwrap();

        // H2O S1 blue-shifts strongly in water due to ground-state dipole stabilization
        assert!(
            (s1_neq.excitation_energy_ev - s1_gas.excitation_energy_ev).abs() > 0.05,
            "tda={tda}: expected notable S1 solvatochromic shift in water"
        );
        // Equilibrium eps_0 response must lower S1 slightly vs optical n^2 response
        assert!(
            s1_eq.excitation_energy_hartree < s1_neq.excitation_energy_hartree - 1e-4,
            "tda={tda}: eq ({}) should screen singlet more strongly than non-eq ({})",
            s1_eq.excitation_energy_ev,
            s1_neq.excitation_energy_ev
        );
        // Triplet response kernel has zero spin-summed transition density -> identical eq vs non-eq
        assert!(
            (t1_eq.excitation_energy_hartree - t1_neq.excitation_energy_hartree).abs() < 1e-10,
            "tda={tda}: triplet eq ({}) vs non-eq ({}) should match",
            t1_eq.excitation_energy_hartree,
            t1_neq.excitation_energy_hartree
        );
    }
}

#[test]
fn test_smd_lr_pcm_tddft_spherical_diffuse() {
    let mol = water_molecule();
    let basis = BasisSet::from_name("6-31+g(d,p)", &mol).unwrap();
    let td_opts = TddftOptions {
        n_states: 2,
        tda: false,
        manifold: SpinManifold::Singlet,
        grid_level: GridLevel::Medium,
        conv_tol: 1e-7,
        scf_options: ScfOptions {
            conv_energy: 1e-9,
            conv_density: 1e-8,
            spherical: true,
            direct: Some(true),
            ..Default::default()
        },
        ..Default::default()
    };

    for solvent in [Solvent::water(), Solvent::chloroform()] {
        let solv_opts = SolvationOptions {
            solvent: solvent.clone(),
            model: SolventModel::Smd,
            ..Default::default()
        };
        let res = run_scrf_tddft(
            &mol,
            &basis,
            Some(XcFunctional::B3lyp),
            &solv_opts,
            &td_opts,
            SolvationResponseMode::NonEquilibrium,
        )
        .unwrap();
        assert!(res.converged);
        if solvent.name == "water" {
            assert!(
                res.cds_kcal_mol.abs() > 0.1,
                "water SMD CDS expected > 0.1 kcal/mol, got {}",
                res.cds_kcal_mol
            );
        } else {
            assert!(res.cds_kcal_mol.is_finite());
        }
        assert_eq!(res.tddft.states.len(), 2);
        for st in &res.tddft.states {
            assert!(
                st.residual_norm_hartree.unwrap_or(1.0) < 1e-5,
                "{}: residual {:?}",
                solvent.name,
                st.residual_norm_hartree
            );
        }
    }
}

#[test]
fn test_smd_lr_pcm_tddft_rijcosx_gpu_parity() {
    let mol = water_molecule();
    let basis = BasisSet::from_name("6-31+g(d,p)", &mol).unwrap();
    let solv_opts = SolvationOptions {
        solvent: Solvent::chloroform(),
        model: SolventModel::Smd,
        ..Default::default()
    };
    let exact_opts = TddftOptions {
        n_states: 2,
        tda: false,
        manifold: SpinManifold::Singlet,
        grid_level: GridLevel::Fine,
        conv_tol: 1e-7,
        scf_options: ScfOptions {
            conv_energy: 1e-9,
            conv_density: 1e-8,
            spherical: true,
            use_gpu: true,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut rijcosx_opts = exact_opts.clone();
    rijcosx_opts.scf_options.density_fitting = true;
    rijcosx_opts.scf_options.use_cosx = true;
    rijcosx_opts.scf_options.cosx_grid = calchem_model::CosxGridLevel::Medium;

    let res_exact = run_scrf_tddft(
        &mol,
        &basis,
        Some(XcFunctional::B3lyp),
        &solv_opts,
        &exact_opts,
        SolvationResponseMode::NonEquilibrium,
    )
    .unwrap();
    let res_rc = run_scrf_tddft(
        &mol,
        &basis,
        Some(XcFunctional::B3lyp),
        &solv_opts,
        &rijcosx_opts,
        SolvationResponseMode::NonEquilibrium,
    )
    .unwrap();

    assert!(res_rc.converged);
    assert!(res_rc.wavefunction.use_cosx);
    assert!(res_rc.wavefunction.density_fitting);
    assert_eq!(res_rc.wavefunction.diagnostics.rij_metric_truncated_modes, 0);
    let de_gs_kcal = (res_rc.solvated_energy_hartree - res_exact.solvated_energy_hartree).abs() * 627.509474;
    assert!(
        de_gs_kcal < 0.25,
        "SMD RIJCOSX diffuse ground-state mismatch: {de_gs_kcal:.4} kcal/mol"
    );
    for (a, b) in res_exact.tddft.states.iter().zip(res_rc.tddft.states.iter()) {
        let de_ev = (a.excitation_energy_ev - b.excitation_energy_ev).abs();
        assert!(
            de_ev < 0.015,
            "SMD RIJCOSX TD-DFT {} mismatch: exact={:.5} eV, rc={:.5} eV, diff={de_ev:.5} eV",
            a.label,
            a.excitation_energy_ev,
            b.excitation_energy_ev
        );
    }
    if calchem_int::is_cuda_available() {
        assert!(
            res_rc.tddft.gpu_kernel_invocations > 0 && res_rc.tddft.gpu_fallback_invocations == 0,
            "Expected clean GPU SMD RIJCOSX TD-DFT telemetry: k={}, fb={}",
            res_rc.tddft.gpu_kernel_invocations,
            res_rc.tddft.gpu_fallback_invocations
        );
        assert!(
            res_rc.wavefunction.diagnostics.gpu_kernel_invocations > 0
                && res_rc.wavefunction.diagnostics.gpu_fallback_invocations == 0,
            "Expected clean GPU SMD RIJCOSX SCF telemetry: k={}, fb={}",
            res_rc.wavefunction.diagnostics.gpu_kernel_invocations,
            res_rc.wavefunction.diagnostics.gpu_fallback_invocations
        );
    }
}
