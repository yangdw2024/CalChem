use calchem_basis::BasisSet;
use calchem_dft::{GridLevel, XcFunctional};
use calchem_grad::{rks_gradient, uks_gradient};
use calchem_model::{Atom, Molecule, ScfOptions};
use calchem_scf::{rks, uks};

fn h2o_distorted() -> Molecule {
    Molecule::new(
        vec![
            Atom::from_angstrom("O", [0.00, 0.01, 0.12]).unwrap(),
            Atom::from_angstrom("H", [0.02, 0.77, -0.47]).unwrap(),
            Atom::from_angstrom("H", [-0.01, -0.75, -0.46]).unwrap(),
        ],
        0,
        1,
    )
}

fn assert_grad_close(ana: &[[f64; 3]], fd: &[[f64; 3]], tol: f64, label: &str) {
    let mut max_err = 0.0f64;
    for (a_row, f_row) in ana.iter().zip(fd.iter()) {
        for c in 0..3 {
            let err = (a_row[c] - f_row[c]).abs();
            if err > max_err {
                max_err = err;
            }
        }
    }
    eprintln!("{label}: max|ana - fd| = {max_err:.3e} Eh/Bohr");
    assert!(
        max_err < tol,
        "{label}: analytical gradient mismatch vs FD ({max_err:.3e} >= {tol:.3e})"
    );
}

#[test]
fn test_rks_and_uks_gradient_5d_spherical_and_canonical_lindep_matches_fd() {
    let opts_5d = ScfOptions {
        spherical: true,
        conv_energy: 1e-12,
        conv_density: 1e-11,
        max_iter: 120,
        ..Default::default()
    };
    let h = 1e-4_f64;

    // 1. Closed-shell H2O B3LYP/6-311+G(d,p) 5D (n_mo = 36 < n_ao = 37)
    let h2o = h2o_distorted();
    let bs_h2o = BasisSet::from_name("6-311+g(d,p)", &h2o).unwrap();
    let wf_h2o = rks(&h2o, &bs_h2o, XcFunctional::B3lyp, GridLevel::Fine, &opts_5d).unwrap();
    assert!(wf_h2o.n_mo < wf_h2o.n_ao);
    let ana_h2o = rks_gradient(&h2o, &bs_h2o, XcFunctional::B3lyp, GridLevel::Fine, &wf_h2o).unwrap();
    let mut fd_h2o = vec![[0.0; 3]; h2o.atoms.len()];
    for a in 0..h2o.atoms.len() {
        for c in 0..3 {
            let mut mp = h2o.clone();
            mp.atoms[a].position_bohr[c] += h;
            let bsp = BasisSet::from_name("6-311+g(d,p)", &mp).unwrap();
            let ep = rks(&mp, &bsp, XcFunctional::B3lyp, GridLevel::Fine, &opts_5d)
                .unwrap()
                .total_energy_hartree;

            let mut mm = h2o.clone();
            mm.atoms[a].position_bohr[c] -= h;
            let bsm = BasisSet::from_name("6-311+g(d,p)", &mm).unwrap();
            let em = rks(&mm, &bsm, XcFunctional::B3lyp, GridLevel::Fine, &opts_5d)
                .unwrap()
                .total_energy_hartree;

            fd_h2o[a][c] = (ep - em) / (2.0 * h);
        }
    }
    assert_grad_close(&ana_h2o, &fd_h2o, 1e-5, "H2O B3LYP/6-311+G(d,p) 5D");

    // 2. Open-shell OH B3LYP/def2-SVPD 5D (n_mo = 31 < n_ao = 33) -> checks UKS n_mo < n_ao grad
    let oh_5d = Molecule::new(
        vec![
            Atom::from_angstrom("O", [0.0, 0.0, 0.0]).unwrap(),
            Atom::from_angstrom("H", [0.0, 0.0, 0.99]).unwrap(),
        ],
        0,
        2,
    );
    let bs_oh = BasisSet::from_name("def2-svpd", &oh_5d).unwrap();
    let wf_oh = uks(&oh_5d, &bs_oh, XcFunctional::B3lyp, GridLevel::Fine, &opts_5d).unwrap();
    assert!(wf_oh.mo_energies_alpha.len() < wf_oh.n_ao);
    let ana_oh = uks_gradient(&oh_5d, &bs_oh, XcFunctional::B3lyp, GridLevel::Fine, &wf_oh).unwrap();
    let mut fd_oh = vec![[0.0; 3]; oh_5d.atoms.len()];
    for a in 0..oh_5d.atoms.len() {
        let mut mp = oh_5d.clone();
        mp.atoms[a].position_bohr[2] += h;
        let bsp = BasisSet::from_name("def2-svpd", &mp).unwrap();
        let ep = uks(&mp, &bsp, XcFunctional::B3lyp, GridLevel::Fine, &opts_5d)
            .unwrap()
            .total_energy_hartree;

        let mut mm = oh_5d.clone();
        mm.atoms[a].position_bohr[2] -= h;
        let bsm = BasisSet::from_name("def2-svpd", &mm).unwrap();
        let em = uks(&mm, &bsm, XcFunctional::B3lyp, GridLevel::Fine, &opts_5d)
            .unwrap()
            .total_energy_hartree;

        fd_oh[a][2] = (ep - em) / (2.0 * h);
    }
    assert_grad_close(&ana_oh, &fd_oh, 1e-5, "OH B3LYP/def2-SVPD 5D");

    // 3. Genuine near-linear dependence at default lindep_thresh = 1e-6 (close heavy-atom pair carrying diffuse SP shells):
    // Extreme 0.35 Bohr Ne2 with dropped diffuse mode plateaus around ~4e-10 rms_d at delta_e=0.0;
    // 1e-9 density convergence is well below the 1e-5 Eh/Bohr FD gradient check tolerance.
    let opts_ld = ScfOptions {
        spherical: true,
        lindep_thresh: 1e-6,
        conv_energy: 1e-12,
        conv_density: 1e-9,
        max_iter: 200,
        ..Default::default()
    };
    let ne_close = Molecule::new(
        vec![
            Atom::from_bohr("Ne", [0.0, 0.0, 0.0]).unwrap(),
            Atom::from_bohr("Ne", [0.0, 0.0, 0.35]).unwrap(),
        ],
        0,
        1,
    );
    let bs_ne = BasisSet::from_name("6-311+g(d,p)", &ne_close).unwrap();
    let wf_ne = rks(&ne_close, &bs_ne, XcFunctional::B3lyp, GridLevel::Fine, &opts_ld).unwrap();
    eprintln!(
        "Ne2_close 6-311+G(d,p) @ lindep=1e-6: n_ao={}, n_sph={}, n_mo={}, dropped={}",
        wf_ne.n_ao,
        bs_ne.n_ao_spherical(),
        wf_ne.n_mo,
        wf_ne.diagnostics.lindep_dropped_modes
    );
    assert!(wf_ne.diagnostics.lindep_dropped_modes > 0);
    let ana_ne = rks_gradient(&ne_close, &bs_ne, XcFunctional::B3lyp, GridLevel::Fine, &wf_ne).unwrap();
    let mut fd_ne = vec![[0.0; 3]; ne_close.atoms.len()];
    let eval_e = |atom_idx: usize, disp: f64| -> f64 {
        let mut m = ne_close.clone();
        m.atoms[atom_idx].position_bohr[2] += disp;
        let bs_d = BasisSet::from_name("6-311+g(d,p)", &m).unwrap();
        rks(&m, &bs_d, XcFunctional::B3lyp, GridLevel::Fine, &opts_ld)
            .unwrap()
            .total_energy_hartree
    };
    for a in 0..ne_close.atoms.len() {
        let em2 = eval_e(a, -2.0 * h);
        let em1 = eval_e(a, -h);
        let ep1 = eval_e(a, h);
        let ep2 = eval_e(a, 2.0 * h);
        fd_ne[a][2] = (em2 - 8.0 * em1 + 8.0 * ep1 - ep2) / (12.0 * h);
    }
    let max_z_err = ana_ne
        .iter()
        .zip(fd_ne.iter())
        .map(|(a, f)| (a[2] - f[2]).abs())
        .fold(0.0f64, f64::max);
    eprintln!("Ne2_close z grad max|ana - fd| = {max_z_err:.3e} Eh/Bohr");
    assert!(max_z_err < 1e-5, "Ne2_close grad mismatch {max_z_err:.3e}");
}
