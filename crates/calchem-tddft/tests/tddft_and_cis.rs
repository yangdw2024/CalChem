use calchem_basis::BasisSet;
use calchem_dft::{evaluate_vxc_rks, evaluate_vxc_uks, GridLevel, MolecularGrid, XcFunctional};
use calchem_int::{compute_ecp, compute_eri, compute_kinetic, compute_nuclear, compute_overlap};
use calchem_model::{Atom, Molecule, ScfOptions};
use calchem_scf::{rhf, rks_with_grid, DiisState};
use calchem_tddft::{
    broaden_uv_vis_spectrum, compute_ao_dipole_matrices, orbital_hessian_apb_quad, run_tddft,
    run_tddft_from_scf, SpinManifold, TddftOptions, EV_TO_NM,
};
use calchem_tensor::{eigh_sym, matmul, rms_diff, transpose, Matrix2D, Tensor4D};

fn water_mol(shift_ang: [f64; 3]) -> Molecule {
    Molecule::new(
        vec![
            Atom::from_angstrom("O", [shift_ang[0], shift_ang[1], 0.1173 + shift_ang[2]]).unwrap(),
            Atom::from_angstrom(
                "H",
                [shift_ang[0], 0.7572 + shift_ang[1], -0.4692 + shift_ang[2]],
            )
            .unwrap(),
            Atom::from_angstrom(
                "H",
                [shift_ang[0], -0.7572 + shift_ang[1], -0.4692 + shift_ang[2]],
            )
            .unwrap(),
        ],
        0,
        1,
    )
}

#[test]
fn test_davidson_matches_dense_tda_and_rpa_singlet_and_triplet() {
    let mol = water_mol([0.0, 0.0, 0.0]);
    let bs = BasisSet::from_name("6-31g", &mol).unwrap();

    for xc in [None, Some(XcFunctional::B3lyp)] {
        for tda in [true, false] {
            let mut opts_dense = TddftOptions {
                n_states: 4,
                tda,
                manifold: SpinManifold::Both,
                grid_level: GridLevel::Coarse,
                max_iter: 80,
                conv_tol: 1e-10,
                force_davidson: false,
                scf_options: ScfOptions {
                    conv_energy: 1e-12,
                    conv_density: 1e-10,
                    ..ScfOptions::default()
                },
            };
            let res_dense = run_tddft(&mol, &bs, xc, &opts_dense).unwrap();

            opts_dense.force_davidson = true;
            let res_dav = run_tddft(&mol, &bs, xc, &opts_dense).unwrap();

            assert!(
                res_dav.davidson_iterations_singlet >= 2,
                "Forced Davidson should run iteratively"
            );
            assert_eq!(res_dense.states.len(), res_dav.states.len());

            for (sd, sv) in res_dense.states.iter().zip(res_dav.states.iter()) {
                assert_eq!(sd.multiplicity, sv.multiplicity);
                let de = (sd.excitation_energy_hartree - sv.excitation_energy_hartree).abs();
                let df = (sd.oscillator_strength - sv.oscillator_strength).abs();
                assert!(
                    de < 1e-9,
                    "xc={xc:?} tda={tda} state {} energy mismatch: dense={} vs dav={} (err={de:.3e})",
                    sd.label,
                    sd.excitation_energy_hartree,
                    sv.excitation_energy_hartree
                );
                assert!(
                    df < 1e-8,
                    "xc={xc:?} tda={tda} state {} osc mismatch: dense={} vs dav={} (err={df:.3e})",
                    sd.label,
                    sd.oscillator_strength,
                    sv.oscillator_strength
                );
            }
        }
    }
}

fn eval_uks_total_energy(
    mol: &Molecule,
    bs: &BasisSet,
    grid: &MolecularGrid,
    xc: XcFunctional,
    h_core: &Matrix2D,
    eri: &Tensor4D,
    pa: &Matrix2D,
    pb: &Matrix2D,
) -> f64 {
    let n = bs.n_ao;
    let c_hf = xc.exact_exchange_fraction();
    let e_nuc = bs.nuclear_repulsion_energy(mol);
    let mut e_1e = 0.0;
    let mut e_2e = 0.0;
    for mu in 0..n {
        for nu in 0..n {
            let pt_mn = pa.get(mu, nu) + pb.get(mu, nu);
            e_1e += pt_mn * h_core.get(mu, nu);
            let mut j = 0.0;
            let mut ka = 0.0;
            let mut kb = 0.0;
            for lam in 0..n {
                for sig in 0..n {
                    let coul = eri.get(mu, nu, lam, sig);
                    j += (pa.get(lam, sig) + pb.get(lam, sig)) * coul;
                    if c_hf.abs() > 1e-15 {
                        let exch = eri.get(mu, lam, nu, sig);
                        ka += pa.get(lam, sig) * exch;
                        kb += pb.get(lam, sig) * exch;
                    }
                }
            }
            e_2e += 0.5 * (pa.get(mu, nu) * (j - c_hf * ka) + pb.get(mu, nu) * (j - c_hf * kb));
        }
    }
    let (e_xc, _, _) = evaluate_vxc_uks(bs, grid, xc, pa, pb);
    e_nuc + e_1e + e_2e + e_xc
}

#[test]
fn test_thouless_orbital_rotation_hessian_singlet_and_triplet() {
    let mol = water_mol([0.0, 0.0, 0.0]);
    let bs = BasisSet::from_name("6-31g", &mol).unwrap();
    let grid_level = GridLevel::Coarse;
    let grid = MolecularGrid::build(&mol, grid_level);
    let n = bs.n_ao;

    let t = compute_kinetic(&bs);
    let v = compute_nuclear(&bs, &mol);
    let ecp = compute_ecp(&bs);
    let mut h_core = Matrix2D::zeros(n, n);
    for idx in 0..(n * n) {
        h_core.data[idx] = t.data[idx] + v.data[idx] + ecp.data[idx];
    }
    let eri = compute_eri(&bs);

    let scf_opts = ScfOptions {
        max_iter: 120,
        conv_energy: 1e-13,
        conv_density: 1e-11,
        ..ScfOptions::default()
    };

    for func in [XcFunctional::Pbe, XcFunctional::B3lyp] {
        let wfn = rks_with_grid(&mol, &bs, func, &grid, &scf_opts).unwrap();
        let n_occ = 5usize;
        let n_virt = n - n_occ;

        // Build normalized superposition phi_u = sum_i alpha_i phi_i, phi_v = sum_a beta_a phi_a
        // so u_ov = alpha (x) beta tests both diagonal and off-diagonal (A + B) couplings!
        let mut alpha = vec![0.35, -0.45, 0.50, -0.40, 0.52];
        let norm_a: f64 = alpha.iter().map(|x| x * x).sum::<f64>().sqrt();
        for x in &mut alpha {
            *x /= norm_a;
        }
        let mut beta: Vec<f64> = (0..n_virt).map(|a| (a as f64 * 1.3 + 0.7).cos()).collect();
        let norm_b: f64 = beta.iter().map(|x| x * x).sum::<f64>().sqrt();
        for x in &mut beta {
            *x /= norm_b;
        }

        let mut phi_u = vec![0.0f64; n];
        let mut phi_v = vec![0.0f64; n];
        for mu in 0..n {
            for i in 0..n_occ {
                phi_u[mu] += alpha[i] * wfn.mo_coefficients[mu * n + i];
            }
            for a in 0..n_virt {
                phi_v[mu] += beta[a] * wfn.mo_coefficients[mu * n + (n_occ + a)];
            }
        }

        let mut u_ov = vec![0.0f64; n_occ * n_virt];
        for i in 0..n_occ {
            for a in 0..n_virt {
                u_ov[i * n_virt + a] = alpha[i] * beta[a];
            }
        }

        let build_rotated_density = |tau: f64| -> Matrix2D {
            let s = tau.sin();
            let c = tau.cos();
            let sc = s * c;
            let s2 = s * s;
            let mut p = Matrix2D::zeros(n, n);
            for mu in 0..n {
                for nu in 0..n {
                    let p0 = 0.5 * wfn.density_alpha[mu * n + nu];
                    let lin = sc * (phi_u[mu] * phi_v[nu] + phi_v[mu] * phi_u[nu]);
                    let quad = s2 * (phi_v[mu] * phi_v[nu] - phi_u[mu] * phi_u[nu]);
                    p.set(mu, nu, p0 + lin + quad);
                }
            }
            p
        };

        let p0 = build_rotated_density(0.0);
        let e0 = eval_uks_total_energy(&mol, &bs, &grid, func, &h_core, &eri, &p0, &p0);
        assert!(
            (e0 - wfn.total_energy_hartree).abs() < 1e-11,
            "UKS energy at theta=0 must match RKS energy"
        );

        let theta = 5e-3;
        for (triplet, sign_b) in [(false, 1.0), (true, -1.0)] {
            let apb_ana =
                orbital_hessian_apb_quad(&mol, &bs, &wfn, Some(func), grid_level, &u_ov, triplet)
                    .unwrap();

            let eval_e = |th: f64| -> f64 {
                let ta = th / std::f64::consts::SQRT_2;
                let tb = sign_b * ta;
                let pa = build_rotated_density(ta);
                let pb = build_rotated_density(tb);
                eval_uks_total_energy(&mol, &bs, &grid, func, &h_core, &eri, &pa, &pb)
            };

            let em2 = eval_e(-2.0 * theta);
            let em1 = eval_e(-theta);
            let ep1 = eval_e(theta);
            let ep2 = eval_e(2.0 * theta);

            // Exact 4th-order coefficient of theta^2 in E(theta) = E(0) + [U^T(A+B)U] theta^2 + O(theta^4).
            // Dividing O(76 Eh) DFT grid energies by 24*theta^2 (~6e-4) has a cross-platform libm/FMA
            // round-off floor around ~1.0e-8 (relative err ~3e-9), so assert < 2.5e-8.
            let apb_fd =
                (-em2 + 16.0 * em1 - 30.0 * e0 + 16.0 * ep1 - ep2) / (24.0 * theta * theta);
            let err = (apb_ana - apb_fd).abs();
            assert!(
                err < 2.5e-8,
                "Thouless Hessian mismatch for {func:?} (triplet={triplet}): ana={apb_ana:.10} vs fd={apb_fd:.10} (err={err:.3e})"
            );
        }
    }
}

/// Self-consistent finite-field closed-shell RHF / RKS solver with $H_{\text{core}}(\mathcal{E}_q) = H_{\text{core}} + \mathcal{E}_q d_q^{\text{AO}}$.
fn run_finite_field_scf(
    mol: &Molecule,
    bs: &BasisSet,
    xc: Option<(XcFunctional, &MolecularGrid)>,
    field_axis: usize,
    field_au: f64,
) -> f64 {
    let n = bs.n_ao;
    let n_occ = bs.validate_rhf_valence(mol).unwrap().0;
    let s = compute_overlap(bs);
    let t = compute_kinetic(bs);
    let v = compute_nuclear(bs, mol);
    let ecp = compute_ecp(bs);
    let dips = compute_ao_dipole_matrices(bs);
    let eri = compute_eri(bs);
    let e_nuc = bs.nuclear_repulsion_energy(mol);

    let mut h_core = Matrix2D::zeros(n, n);
    for idx in 0..(n * n) {
        h_core.data[idx] =
            t.data[idx] + v.data[idx] + ecp.data[idx] + field_au * dips[field_axis].data[idx];
    }

    let (s_vals, s_vecs) = eigh_sym(&s, 120, 1e-14).unwrap();
    let mut s_inv_sqrt = Matrix2D::zeros(n, n);
    for (i, &val) in s_vals.iter().enumerate() {
        if val > 1e-10 {
            s_inv_sqrt.set(i, i, 1.0 / val.sqrt());
        }
    }
    let x = matmul(&matmul(&s_vecs, &s_inv_sqrt), &transpose(&s_vecs));
    let xt = transpose(&x);

    let diag_p = |fock: &Matrix2D| -> Matrix2D {
        let fp = matmul(&matmul(&xt, fock), &x);
        let (_, cp) = eigh_sym(&fp, 120, 1e-14).unwrap();
        let c = matmul(&x, &cp);
        let mut p = Matrix2D::zeros(n, n);
        for mu in 0..n {
            for nu in 0..n {
                let mut sum = 0.0;
                for i in 0..n_occ {
                    sum += c.get(mu, i) * c.get(nu, i);
                }
                p.set(mu, nu, 2.0 * sum);
            }
        }
        p
    };

    let c_hf = xc.map_or(1.0, |(f, _)| f.exact_exchange_fraction());
    let mut p = diag_p(&h_core);
    let mut diis = DiisState::new(8);
    let mut e_prev = 0.0;

    for _iter in 0..120 {
        let mut g_2e = Matrix2D::zeros(n, n);
        for mu in 0..n {
            for nu in mu..n {
                let mut g = 0.0;
                for lam in 0..n {
                    for sig in 0..n {
                        let pls = p.get(lam, sig);
                        let j = eri.get(mu, nu, lam, sig);
                        let k = if c_hf.abs() > 1e-15 {
                            eri.get(mu, lam, nu, sig)
                        } else {
                            0.0
                        };
                        g += pls * (j - 0.5 * c_hf * k);
                    }
                }
                g_2e.set(mu, nu, g);
                g_2e.set(nu, mu, g);
            }
        }

        let (e_xc, v_xc) = match xc {
            None => (0.0, Matrix2D::zeros(n, n)),
            Some((func, grid)) => evaluate_vxc_rks(bs, grid, func, &p),
        };

        let mut fock = Matrix2D::zeros(n, n);
        let mut e_elec = e_xc;
        for idx in 0..(n * n) {
            fock.data[idx] = h_core.data[idx] + g_2e.data[idx] + v_xc.data[idx];
            e_elec += p.data[idx] * (h_core.data[idx] + 0.5 * g_2e.data[idx]);
        }
        let e_tot = e_nuc + e_elec;

        let fps = matmul(&matmul(&fock, &p), &s);
        let spf = matmul(&matmul(&s, &p), &fock);
        let mut err_ao = Matrix2D::zeros(n, n);
        for idx in 0..(n * n) {
            err_ao.data[idx] = fps.data[idx] - spf.data[idx];
        }
        let err_orth = matmul(&matmul(&xt, &err_ao), &x);
        let f_extrap = diis.push_and_extrapolate(&fock, &err_orth);
        let p_new = diag_p(&f_extrap);
        let dp = rms_diff(&p_new, &p);
        p = p_new;
        if (e_tot - e_prev).abs() < 1e-13 && dp < 1e-11 {
            return e_tot;
        }
        e_prev = e_tot;
    }
    panic!("Finite-field SCF failed to converge");
}

#[test]
fn test_rpa_exact_static_polarizability_sum_rule_and_origin_invariance() {
    let mol = water_mol([0.0, 0.0, 0.0]);
    let bs = BasisSet::from_name("6-31g", &mol).unwrap();
    let grid = MolecularGrid::build(&mol, GridLevel::Coarse);
    let n_ov = 5 * (bs.n_ao - 5);

    let scf_opts = ScfOptions {
        max_iter: 120,
        conv_energy: 1e-13,
        conv_density: 1e-11,
        ..ScfOptions::default()
    };

    for xc in [None, Some(XcFunctional::B3lyp)] {
        let wfn = match xc {
            None => rhf(&mol, &bs, &scf_opts).unwrap(),
            Some(f) => rks_with_grid(&mol, &bs, f, &grid, &scf_opts).unwrap(),
        };
        let td_opts = TddftOptions {
            n_states: n_ov,
            tda: false,
            manifold: SpinManifold::Singlet,
            grid_level: GridLevel::Coarse,
            max_iter: 80,
            conv_tol: 1e-10,
            force_davidson: false,
            scf_options: scf_opts.clone(),
        };
        let res = run_tddft_from_scf(&mol, &bs, &wfn, xc, &td_opts).unwrap();
        assert_eq!(res.states.len(), n_ov);

        let xc_grid = xc.map(|f| (f, &grid));
        let e0 = run_finite_field_scf(&mol, &bs, xc_grid, 2, 0.0);
        let eps_f = 5e-4;

        for axis in [1usize, 2usize] {
            let ep = run_finite_field_scf(&mol, &bs, xc_grid, axis, eps_f);
            let em = run_finite_field_scf(&mol, &bs, xc_grid, axis, -eps_f);
            let alpha_ff = -(ep + em - 2.0 * e0) / (eps_f * eps_f);

            let alpha_sos: f64 = res
                .states
                .iter()
                .map(|st| {
                    let mu_q = st.transition_dipole_au[axis];
                    2.0 * (mu_q * mu_q) / st.excitation_energy_hartree
                })
                .sum();

            let rel_err = (alpha_sos - alpha_ff).abs() / alpha_ff.abs();
            assert!(
                rel_err < 1e-5,
                "Static polarizability sum rule failed for xc={xc:?} axis={axis}: SOS={alpha_sos:.8} vs FF={alpha_ff:.8} (rel_err={rel_err:.3e})"
            );
        }
    }

    // Origin / translation invariance of vertical excitation energies and transition dipoles
    let mol_shifted = water_mol([3.4, -2.1, 4.7]);
    let bs_shifted = BasisSet::from_name("6-31g", &mol_shifted).unwrap();
    let opts_inv = TddftOptions {
        n_states: 5,
        tda: false,
        manifold: SpinManifold::Singlet,
        grid_level: GridLevel::Coarse,
        conv_tol: 1e-9,
        scf_options: scf_opts,
        ..TddftOptions::default()
    };
    let r0 = run_tddft(&mol, &bs, Some(XcFunctional::B3lyp), &opts_inv).unwrap();
    let r1 = run_tddft(
        &mol_shifted,
        &bs_shifted,
        Some(XcFunctional::B3lyp),
        &opts_inv,
    )
    .unwrap();
    for (s0, s1) in r0.states.iter().zip(r1.states.iter()) {
        assert!(
            (s0.excitation_energy_ev - s1.excitation_energy_ev).abs() < 1e-7,
            "Translated excitation energy must be invariant"
        );
        assert!(
            (s0.oscillator_strength - s1.oscillator_strength).abs() < 1e-7,
            "Translated oscillator strength must be invariant"
        );
    }
}

#[test]
fn test_spectroscopy_benchmarks_ethylene_formaldehyde_ecp_and_uv_vis() {
    // 1. Ethylene (C2H4 / 6-31G, n_ov = 8 * 14 = 112 > 64 -> iterative Block Davidson!)
    let c2h4 = Molecule::new(
        vec![
            Atom::from_angstrom("C", [0.0, 0.0, 0.6695]).unwrap(),
            Atom::from_angstrom("C", [0.0, 0.0, -0.6695]).unwrap(),
            Atom::from_angstrom("H", [0.0, 0.9289, 1.2321]).unwrap(),
            Atom::from_angstrom("H", [0.0, -0.9289, 1.2321]).unwrap(),
            Atom::from_angstrom("H", [0.0, 0.9289, -1.2321]).unwrap(),
            Atom::from_angstrom("H", [0.0, -0.9289, -1.2321]).unwrap(),
        ],
        0,
        1,
    );
    let bs_eth = BasisSet::from_name("6-31g", &c2h4).unwrap();
    let opts_eth = TddftOptions {
        n_states: 4,
        tda: false,
        manifold: SpinManifold::Both,
        grid_level: GridLevel::Coarse,
        conv_tol: 1e-6,
        ..TddftOptions::default()
    };
    let eth_res = run_tddft(&c2h4, &bs_eth, Some(XcFunctional::B3lyp), &opts_eth).unwrap();

    let t1 = eth_res
        .states
        .iter()
        .find(|s| s.multiplicity == 3 && s.manifold_index == 1)
        .unwrap();
    assert!(
        (3.8..=4.9).contains(&t1.excitation_energy_ev),
        "Ethylene T1 (pi->pi*) expected in [3.8, 4.9] eV, got {:.3} eV",
        t1.excitation_energy_ev
    );
    assert_eq!(t1.oscillator_strength, 0.0);

    let bright_s = eth_res
        .states
        .iter()
        .filter(|s| s.multiplicity == 1)
        .max_by(|a, b| a.oscillator_strength.total_cmp(&b.oscillator_strength))
        .unwrap();
    assert!(
        bright_s.oscillator_strength > 0.25,
        "Ethylene bright pi->pi* singlet should have f > 0.25, got {:.4}",
        bright_s.oscillator_strength
    );
    assert!(
        (7.2..=8.6).contains(&bright_s.excitation_energy_ev),
        "Ethylene bright pi->pi* singlet expected in [7.2, 8.6] eV, got {:.3} eV",
        bright_s.excitation_energy_ev
    );
    assert!(
        eth_res.delta_est_ev.unwrap() > 2.5,
        "Ethylene Delta E_ST must be strongly positive (> 2.5 eV)"
    );

    // 2. Formaldehyde (CH2O / 6-31G): symmetry-forbidden dark n -> pi* S1!
    let ch2o = Molecule::new(
        vec![
            Atom::from_angstrom("C", [0.0, 0.0, -0.5290]).unwrap(),
            Atom::from_angstrom("O", [0.0, 0.0, 0.6770]).unwrap(),
            Atom::from_angstrom("H", [0.0, 0.9400, -1.1160]).unwrap(),
            Atom::from_angstrom("H", [0.0, -0.9400, -1.1160]).unwrap(),
        ],
        0,
        1,
    );
    let bs_ch2o = BasisSet::from_name("6-31g", &ch2o).unwrap();
    let ch2o_res = run_tddft(
        &ch2o,
        &bs_ch2o,
        Some(XcFunctional::B3lyp),
        &TddftOptions {
            n_states: 3,
            tda: false,
            manifold: SpinManifold::Singlet,
            grid_level: GridLevel::Coarse,
            ..TddftOptions::default()
        },
    )
    .unwrap();
    let ch2o_s1 = &ch2o_res.states[0];
    assert!(
        (3.5..=4.6).contains(&ch2o_s1.excitation_energy_ev),
        "Formaldehyde S1 (n->pi*) expected in [3.5, 4.6] eV, got {:.3} eV",
        ch2o_s1.excitation_energy_ev
    );
    assert!(
        ch2o_s1.oscillator_strength < 1e-5,
        "Formaldehyde C2v A2 n->pi* S1 must be electric-dipole forbidden (f < 1e-5), got {:.3e}",
        ch2o_s1.oscillator_strength
    );

    // 3. Heavy-element scalar relativistic ECP TD-DFT (HBr / LANL2DZ) + UV-Vis broadening
    let hbr = Molecule::new(
        vec![
            Atom::from_angstrom("Br", [0.0, 0.0, 0.0]).unwrap(),
            Atom::from_angstrom("H", [0.0, 0.0, 1.414]).unwrap(),
        ],
        0,
        1,
    );
    let bs_hbr = BasisSet::from_name("lanl2dz", &hbr).unwrap();
    let hbr_res = run_tddft(
        &hbr,
        &bs_hbr,
        Some(XcFunctional::B3lyp),
        &TddftOptions {
            n_states: 4,
            tda: true,
            manifold: SpinManifold::Singlet,
            grid_level: GridLevel::Coarse,
            ..TddftOptions::default()
        },
    )
    .unwrap();
    assert_eq!(hbr_res.n_occ, 4);
    assert!(hbr_res.optical_gap_ev.unwrap() > 4.0);

    let spec = broaden_uv_vis_spectrum(&eth_res.states, 120.0, 300.0, 361, 0.4).unwrap();
    let (peak_idx, &peak_eps) = spec
        .epsilon_l_mol_cm
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap();
    assert!(peak_eps > 1.0e4);
    let expected_peak_nm = EV_TO_NM / bright_s.excitation_energy_ev;
    assert!(
        (spec.wavelengths_nm[peak_idx] - expected_peak_nm).abs() < 1.0,
        "UV-Vis peak wavelength {:.2} nm should match bright state {:.2} nm",
        spec.wavelengths_nm[peak_idx],
        expected_peak_nm
    );
}

#[test]
fn test_direct_tddft_matches_stored_tda_and_rpa_b3lyp_and_camb3lyp() {
    let mol = water_mol([0.0, 0.0, 0.0]);
    let bs = BasisSet::from_name("6-31g(d)", &mol).unwrap();

    for (xc, tda, manifold) in [
        (XcFunctional::B3lyp, true, SpinManifold::Both),
        (XcFunctional::B3lyp, false, SpinManifold::Singlet),
        (XcFunctional::CamB3lyp, true, SpinManifold::Singlet),
        (XcFunctional::CamB3lyp, false, SpinManifold::Singlet),
    ] {
        let mut opts_stored = TddftOptions {
            n_states: 3,
            tda,
            manifold,
            grid_level: GridLevel::Coarse,
            ..TddftOptions::default()
        };
        opts_stored.scf_options.direct = Some(false);
        let res_stored = run_tddft(&mol, &bs, Some(xc), &opts_stored).unwrap();

        let mut opts_direct = opts_stored.clone();
        opts_direct.scf_options.direct = Some(true);
        let res_direct = run_tddft(&mol, &bs, Some(xc), &opts_direct).unwrap();

        assert_eq!(res_stored.states.len(), res_direct.states.len());
        for (s, d) in res_stored.states.iter().zip(&res_direct.states) {
            assert_eq!(s.label, d.label);
            let de = (s.excitation_energy_ev - d.excitation_energy_ev).abs();
            let df = (s.oscillator_strength - d.oscillator_strength).abs();
            assert!(
                de < 1e-6,
                "Direct vs stored TD mismatch ({xc:?}, tda={tda}): {} dE={de:.3e} eV",
                s.label
            );
            assert!(
                df < 1e-6,
                "Direct vs stored osc mismatch ({xc:?}, tda={tda}): {} df={df:.3e}",
                s.label
            );
        }
    }
}

#[test]
fn test_gpu_tddft_parity_and_disable_gpu_fallback_telemetry() {
    let mol = water_mol([0.0, 0.0, 0.0]);
    let bs = BasisSet::from_name("6-31g(d)", &mol).unwrap();

    // 1. Always verify CALCHEM_DISABLE_GPU=1 increments fallback cleanly (both direct=None and direct=Some(true))
    {
        let prev = std::env::var("CALCHEM_DISABLE_GPU").ok();
        std::env::set_var("CALCHEM_DISABLE_GPU", "1");
        for direct in [None, Some(true)] {
            let mut opts = TddftOptions {
                n_states: 2,
                tda: false,
                manifold: SpinManifold::Singlet,
                grid_level: GridLevel::Coarse,
                ..TddftOptions::default()
            };
            opts.scf_options.use_gpu = true;
            opts.scf_options.direct = direct;
            let res = run_tddft(&mol, &bs, Some(XcFunctional::B3lyp), &opts).unwrap();
            assert_eq!(res.gpu_kernel_invocations, 0);
            assert!(
                res.gpu_fallback_invocations >= 1,
                "Expected fallback >= 1 when CALCHEM_DISABLE_GPU=1 (direct={direct:?})"
            );
        }
        match prev {
            Some(v) => std::env::set_var("CALCHEM_DISABLE_GPU", v),
            None => std::env::remove_var("CALCHEM_DISABLE_GPU"),
        }
    }

    if !calchem_int::is_cuda_available() {
        return;
    }

    for (xc, tda, manifold) in [
        (XcFunctional::B3lyp, false, SpinManifold::Both),
        (XcFunctional::B3lyp, true, SpinManifold::Singlet),
        (XcFunctional::CamB3lyp, false, SpinManifold::Triplet),
        (XcFunctional::CamB3lyp, false, SpinManifold::Singlet),
    ] {
        let mut opts_cpu = TddftOptions {
            n_states: 3,
            tda,
            manifold,
            grid_level: GridLevel::Fine,
            ..TddftOptions::default()
        };
        opts_cpu.scf_options.direct = Some(true);
        opts_cpu.scf_options.use_gpu = false;
        let res_cpu = run_tddft(&mol, &bs, Some(xc), &opts_cpu).unwrap();
        assert_eq!(res_cpu.gpu_kernel_invocations, 0);
        assert_eq!(res_cpu.gpu_fallback_invocations, 0);

        let mut opts_gpu = opts_cpu.clone();
        opts_gpu.scf_options.use_gpu = true;
        let res_gpu = run_tddft(&mol, &bs, Some(xc), &opts_gpu).unwrap();
        assert!(
            res_gpu.gpu_kernel_invocations > 0,
            "Expected GPU kernel invocations > 0 for {xc:?} tda={tda} manifold={manifold:?}"
        );
        assert_eq!(
            res_gpu.gpu_fallback_invocations, 0,
            "Unexpected GPU fallback for {xc:?} tda={tda} manifold={manifold:?}"
        );
        assert_eq!(res_gpu.states.len(), res_cpu.states.len());
        for (sg, sc) in res_gpu.states.iter().zip(&res_cpu.states) {
            let de = (sg.excitation_energy_ev - sc.excitation_energy_ev).abs();
            let df = (sg.oscillator_strength - sc.oscillator_strength).abs();
            assert!(
                de <= 1e-4,
                "GPU vs CPU TD-DFT energy mismatch ({xc:?}, tda={tda}, {manifold:?}): {de:.3e} eV"
            );
            assert!(
                df <= 1e-4,
                "GPU vs CPU TD-DFT osc mismatch ({xc:?}, tda={tda}, {manifold:?}): {df:.3e}"
            );
        }
    }
}

#[test]
fn test_davidson_edge_cases_nstates_ge_dim_zero_bad_opts_and_rpa_instability() {
    use calchem_tddft::davidson::{solve_rpa_with_screening, solve_tda_with_screening};

    let (m0, it0) = solve_tda_with_screening(&[0.5, 1.0], 0, 10, 1e-6, false, false, |v, _| v.to_vec()).unwrap();
    assert!(m0.is_empty() && it0 == 0);
    let (me, ite) = solve_tda_with_screening(&[], 3, 10, 1e-6, false, false, |v, _| v.to_vec()).unwrap();
    assert!(me.is_empty() && ite == 0);

    let diag = vec![0.4, 0.4, 0.9, 1.5];
    let apply_diag = |vecs: &[Vec<f64>], _st: calchem_tddft::davidson::ScreeningStage| -> Vec<Vec<f64>> {
        vecs.iter()
            .map(|v| v.iter().zip(&diag).map(|(x, d)| x * d).collect())
            .collect()
    };
    let (modes, _) = solve_tda_with_screening(&diag, 10, 20, 1e-8, true, true, apply_diag).unwrap();
    assert_eq!(modes.len(), 4);
    assert!((modes[0].omega - 0.4).abs() < 1e-10);

    let diag_instab = vec![-0.1, 0.5];
    let err = solve_rpa_with_screening(
        &diag_instab,
        1,
        10,
        1e-6,
        false,
        false,
        |vecs, _| {
            let apb = vecs.iter().map(|v| vec![0.5 * v[0], 0.5 * v[1]]).collect();
            let amb = vecs.iter().map(|v| vec![-0.1 * v[0], 0.5 * v[1]]).collect();
            (apb, amb)
        },
    )
    .unwrap_err();
    assert!(matches!(err, calchem_model::CalcError::LinearAlgebra(_)), "{err}");

    let mol = water_mol([0.0, 0.0, 0.0]);
    let bs = BasisSet::from_name("sto-3g", &mol).unwrap();
    let bad_n = TddftOptions { n_states: 0, ..Default::default() };
    assert!(calchem_tddft::run_cis(&mol, &bs, &bad_n).is_err());

    // RI-J + stored-ERI combination must still be rejected cleanly
    let mut bad_df_stored = TddftOptions::default();
    bad_df_stored.scf_options.density_fitting = true;
    bad_df_stored.scf_options.direct = Some(false);
    assert!(run_tddft(&mol, &bs, Some(XcFunctional::B3lyp), &bad_df_stored).is_err());

    let wfn = rhf(&mol, &bs, &ScfOptions::default()).unwrap();
    let bad_iter = TddftOptions { max_iter: 0, ..Default::default() };
    assert!(calchem_tddft::run_tddft_from_scf(&mol, &bs, &wfn, None, &bad_iter).is_err());
    let bad_tol = TddftOptions { conv_tol: 0.0, ..Default::default() };
    assert!(calchem_tddft::run_tddft_from_scf(&mol, &bs, &wfn, None, &bad_tol).is_err());
}

#[test]
fn test_tddft_spherical_and_canonical_orth_n_mo_lt_n_ao() {
    let mol = water_mol([0.0, 0.0, 0.0]);
    let bs = BasisSet::from_name("6-311+g(d,p)", &mol).unwrap();

    let scf_5d = ScfOptions {
        spherical: true,
        conv_energy: 1e-10,
        conv_density: 1e-9,
        ..Default::default()
    };
    let td_opts_5d = TddftOptions {
        n_states: 2,
        tda: true,
        manifold: SpinManifold::Singlet,
        scf_options: scf_5d,
        ..Default::default()
    };
    let res_5d = run_tddft(&mol, &bs, Some(XcFunctional::B3lyp), &td_opts_5d).unwrap();
    assert!(res_5d.scf_wavefunction.n_mo < res_5d.scf_wavefunction.n_ao);
    assert_eq!(res_5d.states.len(), 2);
    assert!(res_5d.states[0].excitation_energy_ev > 5.0);

    // Canonical orthogonalization dropping diffuse linear-dependent modes (n_mo < n_sph < n_ao)
    let scf_ld = ScfOptions {
        spherical: true,
        lindep_thresh: 1e-2,
        conv_energy: 1e-10,
        conv_density: 1e-9,
        ..Default::default()
    };
    let td_opts_ld = TddftOptions {
        n_states: 2,
        tda: false,
        manifold: SpinManifold::Both,
        scf_options: scf_ld,
        ..Default::default()
    };
    let res_ld = run_tddft(&mol, &bs, Some(XcFunctional::B3lyp), &td_opts_ld).unwrap();
    assert!(res_ld.scf_wavefunction.diagnostics.lindep_dropped_modes > 0);
    assert!(res_ld.scf_wavefunction.n_mo < bs.n_ao_spherical());
    assert_eq!(res_ld.states.len(), 4);
}

#[test]
fn test_tddft_rijcosx_tda_and_full_lr_parity_gpu() {
    let mol = water_mol([0.0, 0.0, 0.0]);
    let bs = BasisSet::from_name("6-31g(d,p)", &mol).unwrap();

    for tda in [true, false] {
        let exact_opts = TddftOptions {
            n_states: 3,
            tda,
            manifold: SpinManifold::Both,
            grid_level: GridLevel::Fine,
            scf_options: ScfOptions {
                use_gpu: true,
                conv_energy: 1e-10,
                conv_density: 1e-9,
                ..Default::default()
            },
            ..Default::default()
        };
        let rijcosx_opts = TddftOptions {
            n_states: 3,
            tda,
            manifold: SpinManifold::Both,
            grid_level: GridLevel::Fine,
            scf_options: ScfOptions {
                use_gpu: true,
                density_fitting: true,
                use_cosx: true,
                cosx_grid: calchem_model::CosxGridLevel::Medium,
                conv_energy: 1e-10,
                conv_density: 1e-9,
                ..Default::default()
            },
            ..Default::default()
        };

        let ref_res = run_tddft(&mol, &bs, Some(XcFunctional::B3lyp), &exact_opts).unwrap();
        let rc_res = run_tddft(&mol, &bs, Some(XcFunctional::B3lyp), &rijcosx_opts).unwrap();
        assert_eq!(ref_res.states.len(), rc_res.states.len());
        for (a, b) in ref_res.states.iter().zip(rc_res.states.iter()) {
            assert_eq!(a.multiplicity, b.multiplicity);
            let de = (a.excitation_energy_ev - b.excitation_energy_ev).abs();
            assert!(
                de < 0.015,
                "RIJCOSX TD-DFT (tda={tda}) state {} mismatch: ref={:.5} eV, rc={:.5} eV, diff={de:.5} eV",
                a.label,
                a.excitation_energy_ev,
                b.excitation_energy_ev
            );
        }
        if calchem_int::is_cuda_available() {
            assert!(
                rc_res.gpu_kernel_invocations > 0 && rc_res.gpu_fallback_invocations == 0,
                "Expected clean GPU RIJCOSX TD-DFT telemetry: k={}, fb={}",
                rc_res.gpu_kernel_invocations,
                rc_res.gpu_fallback_invocations
            );
        }
    }
}
