use calchem_basis::BasisSet;
use calchem_dft::{GridLevel, XcFunctional};
use calchem_model::{Atom, Molecule, ScfOptions};
use calchem_tddft::{run_tddft, SpinManifold, TddftOptions};

#[test]
fn test_c2h3f_full_lr_singlet_matches_g16_nstates10() {
    let mol = Molecule::new(
        vec![
            Atom::from_angstrom("C", [0.0000, 0.6650, 0.0000]).unwrap(),
            Atom::from_angstrom("C", [0.0000, -0.6650, 0.0000]).unwrap(),
            Atom::from_angstrom("F", [1.1800, 1.3200, 0.0000]).unwrap(),
            Atom::from_angstrom("H", [-0.9300, 1.2200, 0.0000]).unwrap(),
            Atom::from_angstrom("H", [0.9400, -1.2000, 0.0000]).unwrap(),
            Atom::from_angstrom("H", [-0.9400, -1.2000, 0.0000]).unwrap(),
        ],
        0,
        1,
    );
    let basis = BasisSet::from_name("6-31g(d)", &mol).unwrap();
    let mut scf_opts = ScfOptions::default();
    scf_opts.conv_energy = 1e-10;
    scf_opts.conv_density = 1e-8;

    let td_opts = TddftOptions {
        n_states: 3,
        tda: false,
        manifold: SpinManifold::Singlet,
        grid_level: GridLevel::Fine,
        max_iter: 80,
        conv_tol: 1e-5,
        scf_options: scf_opts,
        ..TddftOptions::default()
    };
    let res = run_tddft(&mol, &basis, Some(XcFunctional::B3lyp), &td_opts).unwrap();
    assert_eq!(res.states.len(), 3);

    // Gaussian 16 #p td(nstates=10) b3lyp/6-31g(d) 6d 10f nosymm reference:
    // S1 = 8.0405 eV (f=0.3221), S2 = 8.7879 eV (f=0.0007), S3 = 8.8371 eV (f=0.0018)
    let ref_e = [8.0405_f64, 8.7879, 8.8371];
    let ref_f = [0.3221_f64, 0.0007, 0.0018];
    for (idx, st) in res.states.iter().enumerate() {
        let e_ev = st.excitation_energy_hartree * calchem_tddft::HARTREE_TO_EV;
        let dw = (e_ev - ref_e[idx]).abs();
        let df = (st.oscillator_strength - ref_f[idx]).abs();
        assert!(
            dw < 0.01,
            "C2H3F S{} energy mismatch: got {:.4} eV vs ref {:.4} eV (|dw|={:.4})",
            idx + 1,
            e_ev,
            ref_e[idx],
            dw
        );
        assert!(
            df < 0.005,
            "C2H3F S{} osc mismatch: got {:.4} vs ref {:.4} (|df|={:.4})",
            idx + 1,
            st.oscillator_strength,
            ref_f[idx],
            df
        );
    }
}
