use calchem_basis::BasisSet;
use calchem_dft::{GridLevel, XcFunctional};
use calchem_model::{Atom, CosxGridLevel, Molecule, ScfOptions};
use calchem_scf::{rks, uks};

const HARTREE_TO_KCAL_MOL: f64 = 627.5094740631;

fn exact_4c_opts() -> ScfOptions {
    ScfOptions {
        conv_energy: 1e-8,
        conv_density: 1e-8,
        direct: Some(true),
        ..Default::default()
    }
}

fn rijcosx_opts(cosx_grid: CosxGridLevel, use_gpu: bool) -> ScfOptions {
    ScfOptions {
        conv_energy: 1e-8,
        conv_density: 1e-8,
        direct: Some(true),
        density_fitting: true,
        use_cosx: true,
        cosx_grid,
        use_gpu,
        ..Default::default()
    }
}

#[test]
fn test_cosx_rks_and_uks_parity_vs_exact_4c() {
    let h2o = Molecule::new(
        vec![
            Atom::from_angstrom("O", [0.0, 0.0, 0.1173]).unwrap(),
            Atom::from_angstrom("H", [0.0, 0.7572, -0.4692]).unwrap(),
            Atom::from_angstrom("H", [0.0, -0.7572, -0.4692]).unwrap(),
        ],
        0,
        1,
    );
    let bs_h2o = BasisSet::from_name("6-31g(d,p)", &h2o).unwrap();
    let e_h2o_exact = rks(&h2o, &bs_h2o, XcFunctional::B3lyp, GridLevel::Fine, &exact_4c_opts())
        .unwrap()
        .total_energy_hartree;
    let wf_h2o_cpu = rks(
        &h2o,
        &bs_h2o,
        XcFunctional::B3lyp,
        GridLevel::Fine,
        &rijcosx_opts(CosxGridLevel::Medium, false),
    )
    .unwrap();
    assert!(wf_h2o_cpu.use_cosx);
    assert_eq!(wf_h2o_cpu.cosx_grid, CosxGridLevel::Medium);
    let de_h2o = (wf_h2o_cpu.total_energy_hartree - e_h2o_exact).abs() * HARTREE_TO_KCAL_MOL;
    eprintln!("H2O B3LYP/6-31G(d,p) RIJCOSX(Medium) |dE| = {de_h2o:.6} kcal/mol");
    assert!(de_h2o < 0.15, "H2O RIJCOSX error {de_h2o:.6} kcal/mol >= 0.15");

    // Range-separated hybrid (wB97X-D) on H2O
    let e_wb_exact = rks(&h2o, &bs_h2o, XcFunctional::Wb97xd, GridLevel::Fine, &exact_4c_opts())
        .unwrap()
        .total_energy_hartree;
    let e_wb_cosx = rks(
        &h2o,
        &bs_h2o,
        XcFunctional::Wb97xd,
        GridLevel::Fine,
        &rijcosx_opts(CosxGridLevel::Medium, false),
    )
    .unwrap()
    .total_energy_hartree;
    let de_wb = (e_wb_cosx - e_wb_exact).abs() * HARTREE_TO_KCAL_MOL;
    eprintln!("H2O wB97X-D/6-31G(d,p) RIJCOSX(Medium) |dE| = {de_wb:.6} kcal/mol");
    assert!(de_wb < 0.15, "H2O wB97X-D RIJCOSX error {de_wb:.6} kcal/mol >= 0.15");

    // Thiophene C4H4S (aromatic + sulfur 3d polarization)
    let c4h4s = Molecule::new(
        vec![
            Atom::from_angstrom("S", [0.0000, 0.0000, 1.1869]).unwrap(),
            Atom::from_angstrom("C", [0.0000, 1.2400, -0.0258]).unwrap(),
            Atom::from_angstrom("C", [0.0000, -1.2400, -0.0258]).unwrap(),
            Atom::from_angstrom("C", [0.0000, 0.7131, -1.2899]).unwrap(),
            Atom::from_angstrom("C", [0.0000, -0.7131, -1.2899]).unwrap(),
            Atom::from_angstrom("H", [0.0000, 2.2800, 0.2580]).unwrap(),
            Atom::from_angstrom("H", [0.0000, -2.2800, 0.2580]).unwrap(),
            Atom::from_angstrom("H", [0.0000, 1.3200, -2.1860]).unwrap(),
            Atom::from_angstrom("H", [0.0000, -1.3200, -2.1860]).unwrap(),
        ],
        0,
        1,
    );
    let bs_c4h4s = BasisSet::from_name("6-31g(d,p)", &c4h4s).unwrap();
    let e_thio_exact = rks(&c4h4s, &bs_c4h4s, XcFunctional::B3lyp, GridLevel::Fine, &exact_4c_opts())
        .unwrap()
        .total_energy_hartree;
    let wf_thio_cpu = rks(
        &c4h4s,
        &bs_c4h4s,
        XcFunctional::B3lyp,
        GridLevel::Fine,
        &rijcosx_opts(CosxGridLevel::Medium, false),
    )
    .unwrap();
    let de_thio = (wf_thio_cpu.total_energy_hartree - e_thio_exact).abs() * HARTREE_TO_KCAL_MOL;
    eprintln!("C4H4S B3LYP/6-31G(d,p) RIJCOSX(Medium) |dE| = {de_thio:.6} kcal/mol");
    assert!(de_thio < 0.15, "C4H4S RIJCOSX error {de_thio:.6} kcal/mol >= 0.15");

    // Open-shell OH radical (UKS B3LYP/6-31G(d,p))
    let oh = Molecule::new(
        vec![
            Atom::from_angstrom("O", [0.0, 0.0, 0.0]).unwrap(),
            Atom::from_angstrom("H", [0.0, 0.0, 0.97]).unwrap(),
        ],
        0,
        2,
    );
    let bs_oh = BasisSet::from_name("6-31g(d,p)", &oh).unwrap();
    let e_oh_exact = uks(&oh, &bs_oh, XcFunctional::B3lyp, GridLevel::Fine, &exact_4c_opts())
        .unwrap()
        .total_energy_hartree;
    // Degenerate Pi-state OH radical benefits from a mild level shift under COSX
    // to prevent pi_x/pi_y orbital rotation across platform libm rounding.
    let mut oh_cosx_opts = rijcosx_opts(CosxGridLevel::Medium, false);
    oh_cosx_opts.level_shift = 0.2;
    let wf_oh_cpu = uks(
        &oh,
        &bs_oh,
        XcFunctional::B3lyp,
        GridLevel::Fine,
        &oh_cosx_opts,
    )
    .unwrap();
    assert!(wf_oh_cpu.use_cosx);
    let de_oh = (wf_oh_cpu.total_energy_hartree - e_oh_exact).abs() * HARTREE_TO_KCAL_MOL;
    eprintln!("OH radical UKS B3LYP/6-31G(d,p) RIJCOSX(Medium) |dE| = {de_oh:.6} kcal/mol");
    assert!(de_oh < 0.15, "OH UKS RIJCOSX error {de_oh:.6} kcal/mol >= 0.15");

    // Verify GPU RIJCOSX SCF matches CPU RIJCOSX SCF to < 1e-9 Eh with zero fallbacks
    if calchem_int::is_cuda_available() {
        let wf_thio_gpu = rks(
            &c4h4s,
            &bs_c4h4s,
            XcFunctional::B3lyp,
            GridLevel::Fine,
            &rijcosx_opts(CosxGridLevel::Medium, true),
        )
        .unwrap();
        let diff_gpu = (wf_thio_gpu.total_energy_hartree - wf_thio_cpu.total_energy_hartree).abs();
        assert!(
            wf_thio_gpu.diagnostics.gpu_kernel_invocations > 0,
            "Expected GPU COSX kernel invocations > 0"
        );
        assert_eq!(
            wf_thio_gpu.diagnostics.gpu_fallback_invocations, 0,
            "Expected 0 GPU fallbacks"
        );
        assert!(
            diff_gpu < 1e-9,
            "C4H4S GPU vs CPU RIJCOSX SCF diff={diff_gpu:.3e} Eh"
        );
    }
}
