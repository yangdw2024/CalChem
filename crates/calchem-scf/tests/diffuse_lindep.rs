use calchem_basis::BasisSet;
use calchem_dft::{GridLevel, XcFunctional};
use calchem_int::compute_overlap;
use calchem_model::{Atom, CalcError, Molecule, ScfOptions};

fn h2o_mol() -> Molecule {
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

fn oh_radical() -> Molecule {
    Molecule::new(
        vec![
            Atom::from_angstrom("O", [0.0, 0.0, 0.0]).unwrap(),
            Atom::from_angstrom("H", [0.0, 0.0, 0.97]).unwrap(),
        ],
        0,
        2,
    )
}

fn assert_orthonormal_mo(c_flat: &[f64], s_data: &[f64], n_ao: usize, n_mo: usize, stride: usize) {
    let mut max_err = 0.0f64;
    for a in 0..n_mo {
        for b in 0..=a {
            let mut dot = 0.0;
            for mu in 0..n_ao {
                let c_mu_a = c_flat[mu * stride + a];
                let mut s_c = 0.0;
                for nu in 0..n_ao {
                    s_c += s_data[mu * n_ao + nu] * c_flat[nu * stride + b];
                }
                dot += c_mu_a * s_c;
            }
            let target = if a == b { 1.0 } else { 0.0 };
            let err = (dot - target).abs();
            if err > max_err {
                max_err = err;
            }
        }
    }
    assert!(
        max_err < 1e-11,
        "Canonical MO overlap C^T S C != I_{n_mo} (max_err={max_err:.3e})"
    );
}

#[test]
fn test_canonical_orthogonalization_rhf_rks_uhf_uks_and_5d() {
    let h2o = h2o_mol();
    let oh = oh_radical();
    let bs_h2o = BasisSet::from_name("6-311+g(d,p)", &h2o).unwrap();
    let bs_oh = BasisSet::from_name("def2-svpd", &oh).unwrap();

    // Threshold 1e-2 drops diffuse near-linear-dependent eigenmodes cleanly across restricted & open-shell solvers.
    let opts = ScfOptions {
        spherical: true,
        lindep_thresh: 1e-2,
        conv_energy: 1e-9,
        conv_density: 1e-8,
        ..Default::default()
    };

    let wf_rhf = calchem_scf::rhf(&h2o, &bs_h2o, &opts).unwrap();
    assert!(wf_rhf.converged);
    assert!(wf_rhf.diagnostics.lindep_dropped_modes > 0);
    assert_eq!(
        wf_rhf.n_mo,
        bs_h2o.n_ao_spherical() - wf_rhf.diagnostics.lindep_dropped_modes
    );
    assert!(wf_rhf.n_mo < wf_rhf.n_ao);
    assert_eq!(wf_rhf.mo_energies.len(), wf_rhf.n_mo);
    assert_eq!(wf_rhf.mo_occupations.len(), wf_rhf.n_mo);
    let stride = wf_rhf.mo_row_stride().unwrap();
    assert_orthonormal_mo(
        &wf_rhf.mo_coefficients,
        &wf_rhf.overlap_matrix,
        wf_rhf.n_ao,
        wf_rhf.n_mo,
        stride,
    );

    let wf_rks = calchem_scf::rks(&h2o, &bs_h2o, XcFunctional::B3lyp, GridLevel::Fine, &opts).unwrap();
    assert!(wf_rks.converged);
    assert_eq!(wf_rks.diagnostics.lindep_dropped_modes, wf_rhf.diagnostics.lindep_dropped_modes);
    assert_eq!(wf_rks.n_mo, wf_rhf.n_mo);
    assert_orthonormal_mo(
        &wf_rks.mo_coefficients,
        &wf_rks.overlap_matrix,
        wf_rks.n_ao,
        wf_rks.n_mo,
        wf_rks.mo_row_stride().unwrap(),
    );

    let wf_uhf = calchem_scf::uhf(&oh, &bs_oh, &opts).unwrap();
    assert!(wf_uhf.converged);
    assert!(wf_uhf.diagnostics.lindep_dropped_modes > 0);
    let n_mo_uhf = wf_uhf.mo_energies_alpha.len();
    assert_eq!(n_mo_uhf, wf_uhf.mo_energies_beta.len());
    assert!(n_mo_uhf < wf_uhf.n_ao);
    assert_orthonormal_mo(
        &wf_uhf.mo_coefficients_alpha,
        &wf_uhf.overlap_matrix,
        wf_uhf.n_ao,
        n_mo_uhf,
        wf_uhf.n_ao,
    );
    assert_orthonormal_mo(
        &wf_uhf.mo_coefficients_beta,
        &wf_uhf.overlap_matrix,
        wf_uhf.n_ao,
        n_mo_uhf,
        wf_uhf.n_ao,
    );

    let wf_uks = calchem_scf::uks(&oh, &bs_oh, XcFunctional::B3lyp, GridLevel::Fine, &opts).unwrap();
    assert!(wf_uks.converged);
    assert_eq!(wf_uks.diagnostics.lindep_dropped_modes, wf_uhf.diagnostics.lindep_dropped_modes);
    assert_eq!(wf_uks.mo_energies_alpha.len(), n_mo_uhf);

    // Invalid lindep_thresh or over-aggressive threshold leaving fewer MOs than occupied must fail cleanly
    let bad_neg = ScfOptions {
        lindep_thresh: -1e-6,
        ..Default::default()
    };
    assert!(matches!(
        calchem_scf::rhf(&h2o, &bs_h2o, &bad_neg),
        Err(CalcError::InvalidMolecule(_))
    ));

    let s = compute_overlap(&bs_h2o);
    let too_strict = 10.0;
    let err = calchem_scf::build_orthogonalizer(&bs_h2o, &s, true, too_strict).unwrap_err();
    assert!(matches!(err, CalcError::LinearAlgebra(_)), "{err}");

    let (_, _, _) = calchem_scf::build_orthogonalizer(&bs_h2o, &s, true, 1e-2).unwrap();
    let (x_15, _, dropped_15) = calchem_scf::build_orthogonalizer(&bs_h2o, &s, true, 1.5).unwrap();
    eprintln!("H2O 6-311+G(d,p) 5D @ thresh=1.5: n_mo={}, dropped={dropped_15}", x_15.cols);
    let err_too_few = ScfOptions {
        spherical: true,
        lindep_thresh: 2.5,
        ..Default::default()
    };
    let res_too_few = calchem_scf::rhf(&h2o, &bs_h2o, &err_too_few);
    assert!(
        matches!(res_too_few, Err(CalcError::LinearAlgebra(_))),
        "Expected LinearAlgebra for lindep_thresh=2.5 leaving < n_occ MOs, got: {res_too_few:?}"
    );
}
