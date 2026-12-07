//! Regression tests verifying embedded MolSSI BSE `def2-SVP`, `def2-TZVP`, and `6-311G(d,p)`
//! basis sets and pure spherical harmonic (`5D/7F`) SCF against Gaussian 16 reference energies.

use calchem_basis::BasisSet;
use calchem_model::{Atom, Molecule, ScfOptions};
use calchem_scf::rhf;

fn h2o_g16_ref() -> Molecule {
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
fn test_def2_svp_tzvp_6311gdp_spherical_5d7f_and_cartesian_match_g16() {
    let mol = h2o_g16_ref();

    // (basis_name, spherical, expected_n_cart, expected_n_mo, g16_rhf_energy_hartree)
    let cases = [
        ("def2-svp", true, 25, 24, -75.9609839871_f64),
        ("def2-svp", false, 25, 25, -75.9622197550_f64),
        ("def2-tzvp", true, 48, 43, -76.0590047606_f64),
        ("6-311g(d,p)", true, 31, 30, -76.0464087449_f64),
    ];

    for (bname, spherical, exp_cart, exp_mo, g16_e) in cases {
        let bs = BasisSet::from_name(bname, &mol).unwrap();
        assert_eq!(bs.n_ao, exp_cart, "{bname}: Cartesian AO count mismatch");
        if spherical {
            assert_eq!(
                bs.n_ao_spherical(),
                exp_mo,
                "{bname}: Spherical 5D/7F AO count mismatch"
            );
        }
        let mut opts = ScfOptions::default();
        opts.spherical = spherical;
        opts.conv_energy = 1e-10;
        opts.conv_density = 1e-9;
        opts.use_gpu = false;

        let wf = rhf(&mol, &bs, &opts).unwrap();
        assert!(wf.converged, "{bname} (sph={spherical}) failed to converge");
        assert_eq!(wf.n_mo, exp_mo, "{bname} (sph={spherical}) n_mo mismatch");
        let err = (wf.total_energy_hartree - g16_e).abs();
        eprintln!(
            "H2O RHF/{bname} (5D/7F={spherical}): CalChem={:.10} G16={:.10} |dE|={err:.3e} Eh",
            wf.total_energy_hartree, g16_e
        );
        assert!(
            err < 1e-6,
            "{bname} (sph={spherical}): |CalChem - G16| = {err:.3e} Eh >= 1e-6 Eh"
        );
    }
}
