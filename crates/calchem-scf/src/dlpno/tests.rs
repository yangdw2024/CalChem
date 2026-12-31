//! Unit and mathematical-limit regression tests for DLPNO-MP2/CCSD/CCSD(T0).

use super::*;
use crate::ccsd::{ri_rccsd_t, RiCcsdOptions};
use crate::mp2::ri_rmp2;
use crate::rhf::rhf;
use calchem_model::{Atom, ScfOptions};

fn h2o() -> Molecule {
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

fn ch4() -> Molecule {
    Molecule::new(
        vec![
            Atom::from_angstrom("C", [0.0, 0.0, 0.0]).unwrap(),
            Atom::from_angstrom("H", [0.629118, 0.629118, 0.629118]).unwrap(),
            Atom::from_angstrom("H", [-0.629118, -0.629118, 0.629118]).unwrap(),
            Atom::from_angstrom("H", [-0.629118, 0.629118, -0.629118]).unwrap(),
            Atom::from_angstrom("H", [0.629118, -0.629118, -0.629118]).unwrap(),
        ],
        0,
        1,
    )
}

fn h2o_dimer_50ang() -> Molecule {
    let m = h2o();
    let mut atoms = m.atoms.clone();
    for a in m.atoms {
        let pos = a.position_bohr;
        let shift = 50.0 * calchem_model::ANGSTROM_TO_BOHR;
        atoms.push(Atom {
            position_bohr: [pos[0] + shift, pos[1], pos[2]],
            ..a
        });
    }
    Molecule::new(atoms, 0, 1)
}

fn wfn_c_mat(wfn: &calchem_model::ScfWavefunction) -> (Matrix2D, usize) {
    let stride = wfn.mo_row_stride().unwrap_or(wfn.n_ao);
    let mut c = Matrix2D::zeros(wfn.n_ao, wfn.n_mo);
    for mu in 0..wfn.n_ao {
        for i in 0..wfn.n_mo {
            c.set(mu, i, wfn.mo_coefficients[mu * stride + i]);
        }
    }
    let n_occ = wfn.mo_occupations.iter().filter(|&&o| o > 0.5).count();
    (c, n_occ)
}

#[test]
fn test_dlpno_mp2_exact_limit_h2o_ch4() {
    for (name, mol) in [("H2O", h2o()), ("CH4", ch4())] {
        let basis = BasisSet::from_name("def2-SVP", &mol).unwrap();
        let scf_opts = ScfOptions {
            spherical: true,
            conv_energy: 1e-12,
            conv_density: 1e-10,
            direct: Some(true),
            ..Default::default()
        };
        let wfn = rhf(&mol, &basis, &scf_opts).unwrap();
        let (c, n_occ) = wfn_c_mat(&wfn);
        let ref_mp2 = ri_rmp2(&mol, &basis, &c, &wfn.mo_energies, n_occ, true, false).unwrap();
        let opts = DlpnoOptions {
            level: DlpnoLevel::Mp2,
            tier: PnoTier::Exact,
            localize: LocalizationMethod::FosterBoys,
            frozen_core: true,
            use_gpu: false,
            ..Default::default()
        };
        let res = run_dlpno(&mol, &basis, &c, &wfn.mo_energies, n_occ, None, &opts).unwrap();
        assert!(res.converged, "{name} DLPNO-MP2 did not converge");
        let diff = (res.e_lmp2_eh - ref_mp2.e_mp2).abs();
        assert!(
            diff < 1e-8,
            "{name} DLPNO-MP2 exact limit mismatch: {:.12} vs {:.12} (diff={:.3e})",
            res.e_lmp2_eh,
            ref_mp2.e_mp2,
            diff
        );
    }
}

#[test]
fn test_dlpno_ccsd_exact_limit_h2o_ch4() {
    for (name, mol) in [("H2O", h2o()), ("CH4", ch4())] {
        let basis = BasisSet::from_name("def2-SVP", &mol).unwrap();
        let scf_opts = ScfOptions {
            spherical: true,
            conv_energy: 1e-12,
            conv_density: 1e-10,
            direct: Some(true),
            ..Default::default()
        };
        let wfn = rhf(&mol, &basis, &scf_opts).unwrap();
        let (c, n_occ) = wfn_c_mat(&wfn);
        let ref_ccsd = ri_rccsd_t(
            &mol,
            &basis,
            &c,
            &wfn.mo_energies,
            n_occ,
            None,
            &RiCcsdOptions {
                frozen_core: true,
                conv_energy: 1e-10,
                conv_amp: 1e-8,
                ..Default::default()
            },
        )
        .unwrap();
        let opts = DlpnoOptions {
            level: DlpnoLevel::Ccsd,
            tier: PnoTier::Exact,
            localize: LocalizationMethod::FosterBoys,
            frozen_core: true,
            use_gpu: false,
            conv_energy: 1e-10,
            conv_amp: 1e-8,
            ..Default::default()
        };
        let res = run_dlpno(&mol, &basis, &c, &wfn.mo_energies, n_occ, None, &opts).unwrap();
        assert!(res.converged, "{name} DLPNO-CCSD did not converge");
        let diff = (res.e_corr_eh - ref_ccsd.e_ccsd).abs();
        assert!(
            diff < 1e-7,
            "{name} DLPNO-CCSD exact limit mismatch: {:.12} vs {:.12} (diff={:.3e})",
            res.e_corr_eh,
            ref_ccsd.e_ccsd,
            diff
        );
    }
}

#[test]
fn test_dlpno_t0_canonical_exact_limit_h2o() {
    let mol = h2o();
    let basis = BasisSet::from_name("def2-SVP", &mol).unwrap();
    let scf_opts = ScfOptions {
        spherical: true,
        conv_energy: 1e-12,
        conv_density: 1e-10,
        direct: Some(true),
        ..Default::default()
    };
    let wfn = rhf(&mol, &basis, &scf_opts).unwrap();
    let (c, n_occ) = wfn_c_mat(&wfn);
    let ref_cc = ri_rccsd_t(
        &mol,
        &basis,
        &c,
        &wfn.mo_energies,
        n_occ,
        None,
        &RiCcsdOptions {
            frozen_core: true,
            compute_triples: true,
            conv_energy: 1e-10,
            conv_amp: 1e-8,
            ..Default::default()
        },
    )
    .unwrap();
    let opts = DlpnoOptions {
        level: DlpnoLevel::CcsdT0,
        tier: PnoTier::Exact,
        skip_localization: true,
        frozen_core: true,
        conv_energy: 1e-10,
        conv_amp: 1e-8,
        ..Default::default()
    };
    let res = run_dlpno(&mol, &basis, &c, &wfn.mo_energies, n_occ, None, &opts).unwrap();
    assert!(res.converged);
    let ref_t = ref_cc.e_triples.unwrap();
    let diff_t = (res.e_t0_eh - ref_t).abs();
    assert!(
        diff_t < 1e-8,
        "DLPNO-(T0) canonical exact limit mismatch: {:.12} vs {:.12} (diff={:.3e})",
        res.e_t0_eh,
        ref_t,
        diff_t
    );
}

#[test]
fn test_dlpno_size_consistency_50ang() {
    let scf_opts = ScfOptions {
        spherical: true,
        conv_energy: 1e-11,
        conv_density: 1e-9,
        direct: Some(true),
        ..Default::default()
    };
    let mono = h2o();
    let dim = h2o_dimer_50ang();
    let b_m = BasisSet::from_name("def2-SVP", &mono).unwrap();
    let b_d = BasisSet::from_name("def2-SVP", &dim).unwrap();
    let w_m = rhf(&mono, &b_m, &scf_opts).unwrap();
    let w_d = rhf(&dim, &b_d, &scf_opts).unwrap();
    let (cm, nm) = wfn_c_mat(&w_m);
    let (cd, nd) = wfn_c_mat(&w_d);

    for level in [DlpnoLevel::Mp2, DlpnoLevel::Ccsd, DlpnoLevel::CcsdT0] {
        let opts = DlpnoOptions {
            level,
            tier: PnoTier::Normal,
            localize: LocalizationMethod::FosterBoys,
            frozen_core: true,
            conv_energy: 1e-9,
            conv_amp: 1e-7,
            ..Default::default()
        };
        let rm = run_dlpno(&mono, &b_m, &cm, &w_m.mo_energies, nm, None, &opts).unwrap();
        let rd = run_dlpno(&dim, &b_d, &cd, &w_d.mo_energies, nd, None, &opts).unwrap();
        let em = w_m.total_energy_hartree + rm.e_corr_eh;
        let ed = w_d.total_energy_hartree + rd.e_corr_eh;
        let sc_err = (ed - 2.0 * em).abs();
        assert!(
            sc_err < 1e-6,
            "DLPNO {level:?} size-consistency error at 50 A: {sc_err:.3e} Eh (dimer={ed:.10}, 2*mono={:.10})",
            2.0 * em
        );
    }
}

#[test]
fn test_dlpno_gpu_cpu_parity_h2o() {
    let mol = h2o();
    let basis = BasisSet::from_name("def2-SVP", &mol).unwrap();
    let scf_opts = ScfOptions {
        spherical: true,
        conv_energy: 1e-11,
        conv_density: 1e-9,
        direct: Some(true),
        ..Default::default()
    };
    let wfn = rhf(&mol, &basis, &scf_opts).unwrap();
    let (c, n_occ) = wfn_c_mat(&wfn);
    let base = DlpnoOptions {
        level: DlpnoLevel::CcsdT0,
        tier: PnoTier::Normal,
        localize: LocalizationMethod::FosterBoys,
        frozen_core: true,
        conv_energy: 1e-10,
        conv_amp: 1e-8,
        ..Default::default()
    };
    let cpu = run_dlpno(&mol, &basis, &c, &wfn.mo_energies, n_occ, None, &base).unwrap();
    let mut gpu_opts = base;
    gpu_opts.use_gpu = true;
    let gpu = run_dlpno(&mol, &basis, &c, &wfn.mo_energies, n_occ, None, &gpu_opts).unwrap();
    assert!(cpu.converged && gpu.converged);
    let diff = (gpu.e_corr_eh - cpu.e_corr_eh).abs();
    assert!(
        diff < 1e-8,
        "DLPNO GPU vs CPU mismatch: {:.12} vs {:.12} (diff={:.3e})",
        gpu.e_corr_eh,
        cpu.e_corr_eh,
        diff
    );
    if calchem_cuda::is_cuda_available() {
        assert!(gpu.gpu_kernel_invocations > 0, "expected GPU kernel invocations > 0");
        assert_eq!(gpu.gpu_fallback_invocations, 0, "expected zero GPU fallbacks");
    }
}

#[test]
fn test_dlpno_disk_streamed_b_ab_parity_and_cleanup() {
    let mol = h2o();
    let basis = BasisSet::from_name("def2-SVP", &mol).unwrap();
    let scf_opts = ScfOptions {
        spherical: true,
        conv_energy: 1e-11,
        conv_density: 1e-9,
        direct: Some(true),
        ..Default::default()
    };
    let wfn = rhf(&mol, &basis, &scf_opts).unwrap();
    let (c, n_occ) = wfn_c_mat(&wfn);
    let opts = DlpnoOptions {
        level: DlpnoLevel::CcsdT0,
        tier: PnoTier::Normal,
        localize: LocalizationMethod::FosterBoys,
        frozen_core: true,
        conv_energy: 1e-10,
        conv_amp: 1e-8,
        ..Default::default()
    };

    let mem_res = run_dlpno(&mol, &basis, &c, &wfn.mo_energies, n_occ, None, &opts).unwrap();

    let scratch_dir =
        std::env::temp_dir().join(format!("calchem_dlpno_spill_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&scratch_dir);
    std::fs::create_dir_all(&scratch_dir).unwrap();

    // Use a per-test scratch directory without leaking env vars to sibling threads:
    // we still guard the env-var window and wait only for files created inside this call,
    // verifying exact parity AND that our own file was removed before returning.
    static ENV_GUARD: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _guard = ENV_GUARD.lock().unwrap_or_else(|e| e.into_inner());
    std::env::set_var("CALCHEM_SCRATCH_DIR", &scratch_dir);
    std::env::set_var("CALCHEM_DLPNO_B_AB_RAM_BYTES", "0");
    let disk_out = run_dlpno(&mol, &basis, &c, &wfn.mo_energies, n_occ, None, &opts);
    std::env::remove_var("CALCHEM_DLPNO_B_AB_RAM_BYTES");
    std::env::remove_var("CALCHEM_SCRATCH_DIR");

    let disk_res = disk_out.unwrap();
    assert!(mem_res.converged && disk_res.converged);
    let diff = (disk_res.e_corr_eh - mem_res.e_corr_eh).abs();
    assert!(
        diff < 1e-12,
        "DLPNO disk-streamed b_ab_pno mismatch: {:.14} vs {:.14} (diff={:.3e})",
        disk_res.e_corr_eh,
        mem_res.e_corr_eh,
        diff
    );

    // Wait briefly in case a sibling parallel DLPNO test picked up CALCHEM_SCRATCH_DIR
    // before remove_var executed, then verify all scratch files are gone.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    let leftovers: Vec<_> = loop {
        let cur: Vec<_> = std::fs::read_dir(&scratch_dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .collect();
        if cur.is_empty() || std::time::Instant::now() >= deadline {
            break cur;
        }
        std::thread::sleep(std::time::Duration::from_millis(200));
    };
    let _ = std::fs::remove_dir_all(&scratch_dir);
    assert!(
        leftovers.is_empty(),
        "expected RAII cleanup of DLPNO scratch files, found: {leftovers:?}"
    );
}
