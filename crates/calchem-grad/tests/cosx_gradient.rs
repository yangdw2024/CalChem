use calchem_basis::BasisSet;
use calchem_cuda::is_cuda_available;
use calchem_dft::{GridLevel, MolecularGrid, XcFunctional};
use calchem_grad::{
    rhf_gradient, rks_gradient, rks_gradient_with_gpu, uks_gradient,
};
use calchem_model::{Atom, CosxGridLevel, Molecule, ScfOptions};
use calchem_scf::{rhf, rks, uks};

fn max_abs_diff(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    a.iter()
        .zip(b.iter())
        .flat_map(|(x, y)| (0..3).map(move |q| (x[q] - y[q]).abs()))
        .fold(0.0f64, f64::max)
}

fn h2o_molecule() -> Molecule {
    Molecule::new(
        vec![
            Atom::from_bohr("O", [0.04, -0.02, 0.11]).unwrap(),
            Atom::from_bohr("H", [1.44, 0.08, -1.04]).unwrap(),
            Atom::from_bohr("H", [-1.37, -0.07, -1.11]).unwrap(),
        ],
        0,
        1,
    )
}

fn oh_radical() -> Molecule {
    Molecule::new(
        vec![
            Atom::from_bohr("O", [0.02, -0.01, 0.14]).unwrap(),
            Atom::from_bohr("H", [-0.03, 0.04, -1.73]).unwrap(),
        ],
        0,
        2,
    )
}

fn c4h4s_molecule() -> Molecule {
    Molecule::new(
        vec![
            Atom::from_angstrom("S", [0.0000, 0.0000, 1.1965]).unwrap(),
            Atom::from_angstrom("C", [0.0000, 1.2400, 0.0150]).unwrap(),
            Atom::from_angstrom("C", [0.0000, 0.7130, -1.2490]).unwrap(),
            Atom::from_angstrom("C", [0.0000, -0.7130, -1.2490]).unwrap(),
            Atom::from_angstrom("C", [0.0000, -1.2400, 0.0150]).unwrap(),
            Atom::from_angstrom("H", [0.0000, 2.2900, 0.2700]).unwrap(),
            Atom::from_angstrom("H", [0.0000, 1.3200, -2.1450]).unwrap(),
            Atom::from_angstrom("H", [0.0000, -1.3200, -2.1450]).unwrap(),
            Atom::from_angstrom("H", [0.0000, -2.2900, 0.2700]).unwrap(),
        ],
        0,
        1,
    )
}

fn tight_rijcosx_opts() -> ScfOptions {
    let mut opts = ScfOptions::default();
    opts.conv_energy = 1e-12;
    opts.conv_density = 1e-10;
    opts.max_iter = 150;
    opts.density_fitting = true;
    opts.use_cosx = true;
    opts.cosx_grid = CosxGridLevel::Medium;
    opts
}

#[test]
fn test_cosx_gradient_h2o_rhf_rks_wb97xd_matches_fd() {
    let mol = h2o_molecule();
    let bs = BasisSet::from_name("6-31g(d,p)", &mol).unwrap();
    let opts = tight_rijcosx_opts();
    let step = 1e-4_f64;

    // 1. RHF RIJCOSX
    let wf_rhf = rhf(&mol, &bs, &opts).unwrap();
    let ana_rhf = rhf_gradient(&mol, &bs, &wf_rhf).unwrap();
    let mut max_err_rhf = 0.0f64;
    for a in 0..mol.atoms.len() {
        for q in 0..3 {
            let mut mp = mol.clone();
            let mut mm = mol.clone();
            mp.atoms[a].position_bohr[q] += step;
            mm.atoms[a].position_bohr[q] -= step;
            let bsp = BasisSet::from_name("6-31g(d,p)", &mp).unwrap();
            let bsm = BasisSet::from_name("6-31g(d,p)", &mm).unwrap();
            let ep = rhf(&mp, &bsp, &opts).unwrap().total_energy_hartree;
            let em = rhf(&mm, &bsm, &opts).unwrap().total_energy_hartree;
            let fd = (ep - em) / (2.0 * step);
            max_err_rhf = max_err_rhf.max((ana_rhf[a][q] - fd).abs());
        }
    }
    assert!(
        max_err_rhf < 1e-5,
        "RHF RIJCOSX H2O analytical vs FD max_err={max_err_rhf}"
    );

    // 2. RKS B3LYP & wB97X-D RIJCOSX
    for xc in [XcFunctional::B3lyp, XcFunctional::Wb97xd] {
        let grid = MolecularGrid::build_for_basis(&mol, &bs, GridLevel::Fine);
        let wf = calchem_scf::rks_with_grid(&mol, &bs, xc, &grid, &opts).unwrap();
        let ana = calchem_grad::rks_gradient_with_grid(&mol, &bs, xc, &grid, &wf).unwrap();
        let mut max_err = 0.0f64;
        for a in 0..mol.atoms.len() {
            for q in 0..3 {
                let mut mp = mol.clone();
                let mut mm = mol.clone();
                mp.atoms[a].position_bohr[q] += step;
                mm.atoms[a].position_bohr[q] -= step;
                let bsp = BasisSet::from_name("6-31g(d,p)", &mp).unwrap();
                let bsm = BasisSet::from_name("6-31g(d,p)", &mm).unwrap();
                let ep = rks(&mp, &bsp, xc, GridLevel::Fine, &opts)
                    .unwrap()
                    .total_energy_hartree;
                let em = rks(&mm, &bsm, xc, GridLevel::Fine, &opts)
                    .unwrap()
                    .total_energy_hartree;
                let fd = (ep - em) / (2.0 * step);
                max_err = max_err.max((ana[a][q] - fd).abs());
            }
        }
        assert!(
            max_err < 1e-5,
            "RKS {:?} RIJCOSX H2O analytical vs FD max_err={max_err}",
            xc
        );
    }
}

#[test]
fn test_cosx_gradient_c4h4s_b3lyp_matches_fd_and_gpu_parity() {
    let mol = c4h4s_molecule();
    let bs = BasisSet::from_name("6-31g(d,p)", &mol).unwrap();
    let opts = tight_rijcosx_opts();

    // Central FD on representative S (0, z), C (1, y), and H (5, z) coordinates
    let fd_grid = GridLevel::Coarse;
    let wf_fd = rks(&mol, &bs, XcFunctional::B3lyp, fd_grid, &opts).unwrap();
    let g_fd_ana = rks_gradient(&mol, &bs, XcFunctional::B3lyp, fd_grid, &wf_fd).unwrap();
    let step = 1e-4_f64;
    let mut max_fd_err = 0.0f64;
    for (a, q) in [(0usize, 2usize), (1, 1), (5, 2)] {
        let mut mp = mol.clone();
        let mut mm = mol.clone();
        mp.atoms[a].position_bohr[q] += step;
        mm.atoms[a].position_bohr[q] -= step;
        let bsp = BasisSet::from_name("6-31g(d,p)", &mp).unwrap();
        let bsm = BasisSet::from_name("6-31g(d,p)", &mm).unwrap();
        let ep = rks(&mp, &bsp, XcFunctional::B3lyp, fd_grid, &opts)
            .unwrap()
            .total_energy_hartree;
        let em = rks(&mm, &bsm, XcFunctional::B3lyp, fd_grid, &opts)
            .unwrap()
            .total_energy_hartree;
        let fd = (ep - em) / (2.0 * step);
        max_fd_err = max_fd_err.max((g_fd_ana[a][q] - fd).abs());
    }
    assert!(
        max_fd_err < 1e-5,
        "C4H4S B3LYP RIJCOSX analytical vs FD max_err={max_fd_err}"
    );

    // Exact 4c reference gradient closeness & GPU parity on Fine grid
    let grid = GridLevel::Fine;
    let wf_cpu = rks(&mol, &bs, XcFunctional::B3lyp, grid, &opts).unwrap();
    let g_cpu = rks_gradient(&mol, &bs, XcFunctional::B3lyp, grid, &wf_cpu).unwrap();

    let mut exact_opts = opts.clone();
    exact_opts.density_fitting = false;
    exact_opts.use_cosx = false;
    exact_opts.use_gpu = is_cuda_available();
    let wf_exact = rks(&mol, &bs, XcFunctional::B3lyp, grid, &exact_opts).unwrap();
    let g_exact =
        rks_gradient_with_gpu(&mol, &bs, XcFunctional::B3lyp, grid, &wf_exact, exact_opts.use_gpu)
            .unwrap();
    let exact_diff = max_abs_diff(&g_cpu, &g_exact.gradient);
    assert!(
        exact_diff < 5e-4,
        "C4H4S RIJCOSX vs Exact 4c gradient diff={exact_diff}"
    );

    if is_cuda_available() {
        let mut gpu_opts = opts.clone();
        gpu_opts.use_gpu = true;
        let wf_gpu = rks(&mol, &bs, XcFunctional::B3lyp, grid, &gpu_opts).unwrap();
        let g_gpu =
            rks_gradient_with_gpu(&mol, &bs, XcFunctional::B3lyp, grid, &wf_gpu, true).unwrap();
        assert!(g_gpu.gpu_kernel_invocations > 0);
        assert_eq!(g_gpu.gpu_fallback_invocations, 0);
        let gpu_diff = max_abs_diff(&g_cpu, &g_gpu.gradient);
        assert!(
            gpu_diff < 1e-9,
            "C4H4S RIJCOSX GPU vs CPU gradient diff={gpu_diff}"
        );
    }
}

#[test]
fn test_cosx_gradient_oh_uks_matches_fd() {
    let mol = oh_radical();
    let bs = BasisSet::from_name("6-31g(d,p)", &mol).unwrap();
    let opts = tight_rijcosx_opts();
    let grid = GridLevel::Fine;

    let wf = uks(&mol, &bs, XcFunctional::B3lyp, grid, &opts).unwrap();
    let ana = uks_gradient(&mol, &bs, XcFunctional::B3lyp, grid, &wf).unwrap();
    let step = 1e-4_f64;
    let mut max_err = 0.0f64;
    for a in 0..mol.atoms.len() {
        for q in 0..3 {
            let mut mp = mol.clone();
            let mut mm = mol.clone();
            mp.atoms[a].position_bohr[q] += step;
            mm.atoms[a].position_bohr[q] -= step;
            let bsp = BasisSet::from_name("6-31g(d,p)", &mp).unwrap();
            let bsm = BasisSet::from_name("6-31g(d,p)", &mm).unwrap();
            let ep = uks(&mp, &bsp, XcFunctional::B3lyp, grid, &opts)
                .unwrap()
                .total_energy_hartree;
            let em = uks(&mm, &bsm, XcFunctional::B3lyp, grid, &opts)
                .unwrap()
                .total_energy_hartree;
            let fd = (ep - em) / (2.0 * step);
            max_err = max_err.max((ana[a][q] - fd).abs());
        }
    }
    assert!(
        max_err < 1e-5,
        "UKS B3LYP RIJCOSX OH analytical vs FD max_err={max_err}"
    );
}
