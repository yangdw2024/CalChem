//! Unrestricted Kohn-Sham (UKS) Density Functional Theory solver for open-shell systems
//! (radical cations/anions, doublets, triplets, single-electron atoms) in pure Rust.

use crate::diis::DiisState;
use crate::fock_builder::{UksFockAccumulator, UksFockBuilder};
use crate::uhf::uhf_s_squared;
use calchem_basis::BasisSet;
use calchem_dft::{GridLevel, MolecularGrid, UksVxcEngine, XcFunctional};
use calchem_int::{compute_ecp, compute_kinetic, compute_nuclear, compute_overlap};
use calchem_model::{CalcError, Molecule, ScfDiagnostics, ScfOptions, UhfWavefunction};
use calchem_tensor::{eigh_sym, frobenius_norm, matmul, rms_diff, Matrix2D};

fn assemble_uks_fock_and_energy(
    h_core: &Matrix2D,
    pa: &Matrix2D,
    pb: &Matrix2D,
    builder: &UksFockBuilder,
    vxc_engine: &UksVxcEngine,
    basis: &BasisSet,
    grid: &MolecularGrid,
    xc: XcFunctional,
    base_thresh: f64,
) -> (Matrix2D, Matrix2D, f64, f64) {
    let n = h_core.rows;
    let (ga, gb) = builder.build_2e_with_thresh(
        basis,
        pa,
        pb,
        xc.exact_exchange_fraction(),
        xc.range_separated_params(),
        base_thresh,
    );
    let (e_xc, va, vb) = vxc_engine.evaluate(basis, grid, xc, pa, pb);

    let mut fa = Matrix2D::zeros(n, n);
    let mut fb = Matrix2D::zeros(n, n);
    let mut e_1e_2e = 0.0;
    for i in 0..n * n {
        fa.data[i] = h_core.data[i] + ga.data[i] + va.data[i];
        fb.data[i] = h_core.data[i] + gb.data[i] + vb.data[i];
        let pt_i = pa.data[i] + pb.data[i];
        e_1e_2e +=
            pt_i * h_core.data[i] + 0.5 * (pa.data[i] * ga.data[i] + pb.data[i] * gb.data[i]);
    }
    (fa, fb, e_1e_2e + e_xc, e_xc)
}

fn diagonalize_spin(
    fock: &Matrix2D,
    x: &Matrix2D,
    xt: &Matrix2D,
    n_occ: usize,
) -> Result<(Vec<f64>, Matrix2D, Matrix2D), CalcError> {
    let n = fock.rows;
    let fp = matmul(&matmul(xt, fock), x);
    let (eps, cp) = eigh_sym(&fp, 100, 1e-14)?;
    let c = matmul(x, &cp);
    let mut p = Matrix2D::zeros(n, n);
    for mu in 0..n {
        for nu in 0..n {
            let mut s = 0.0;
            for m in 0..n_occ {
                s += c.get(mu, m) * c.get(nu, m);
            }
            p.set(mu, nu, s);
        }
    }
    Ok((eps, c, p))
}

fn commutator(
    f: &Matrix2D,
    p: &Matrix2D,
    s: &Matrix2D,
    x: &Matrix2D,
    xt: &Matrix2D,
) -> Matrix2D {
    crate::scf_commutator(f, p, s, x, xt)
}

fn stack(a: &Matrix2D, b: &Matrix2D) -> Matrix2D {
    let mut out = Matrix2D::zeros(a.rows + b.rows, a.cols);
    out.data[..a.data.len()].copy_from_slice(&a.data);
    out.data[a.data.len()..].copy_from_slice(&b.data);
    out
}

fn unstack(m: &Matrix2D, n: usize) -> (Matrix2D, Matrix2D) {
    let mut a = Matrix2D::zeros(n, n);
    let mut b = Matrix2D::zeros(n, n);
    a.data.copy_from_slice(&m.data[..n * n]);
    b.data.copy_from_slice(&m.data[n * n..]);
    (a, b)
}

/// Runs an Unrestricted Kohn-Sham (UKS) DFT calculation.
pub fn uks(
    mol: &Molecule,
    basis: &BasisSet,
    xc: XcFunctional,
    grid_level: GridLevel,
    opts: &ScfOptions,
) -> Result<UhfWavefunction, CalcError> {
    crate::validate_resources_and_options(basis, opts)?;
    xc.validate_native()?;
    let grid = MolecularGrid::build_for_basis(mol, basis, grid_level);
    uks_with_grid(mol, basis, xc, &grid, opts)
}

/// Runs an Unrestricted Kohn-Sham (UKS) DFT calculation on a prebuilt [`MolecularGrid`].
pub fn uks_with_grid(
    mol: &Molecule,
    basis: &BasisSet,
    xc: XcFunctional,
    grid: &MolecularGrid,
    opts: &ScfOptions,
) -> Result<UhfWavefunction, CalcError> {
    uks_with_grid_and_guess(mol, basis, xc, grid, opts, None)
}

/// Runs an Unrestricted Kohn-Sham (UKS) DFT calculation on a prebuilt [`MolecularGrid`]
/// with an optional adjacent-geometry orbital projection guess.
pub fn uks_with_grid_and_guess(
    mol: &Molecule,
    basis: &BasisSet,
    xc: XcFunctional,
    grid: &MolecularGrid,
    opts: &ScfOptions,
    guess: Option<&crate::guess::InitialGuess>,
) -> Result<UhfWavefunction, CalcError> {
    uks_with_grid_and_guess_with_engines(mol, basis, xc, grid, opts, guess).map(|(wf, _)| wf)
}

/// Runs an Unrestricted Kohn-Sham (UKS) DFT calculation on a prebuilt [`MolecularGrid`]
/// and returns reusable 2e engines for downstream analytical gradients.
pub fn uks_with_grid_and_guess_with_engines(
    mol: &Molecule,
    basis: &BasisSet,
    xc: XcFunctional,
    grid: &MolecularGrid,
    opts: &ScfOptions,
    guess: Option<&crate::guess::InitialGuess>,
) -> Result<(UhfWavefunction, crate::ScfReusableEngines), CalcError> {
    uks_with_grid_and_guess_and_charges_with_engines(mol, basis, xc, grid, opts, guess, &[])
}

/// Runs an Unrestricted Kohn-Sham (UKS) DFT calculation with optional external MM point charges.
pub fn uks_with_grid_and_guess_and_charges_with_engines(
    mol: &Molecule,
    basis: &BasisSet,
    xc: XcFunctional,
    grid: &MolecularGrid,
    opts: &ScfOptions,
    guess: Option<&crate::guess::InitialGuess>,
    point_charges: &[calchem_model::PointCharge],
) -> Result<(UhfWavefunction, crate::ScfReusableEngines), CalcError> {
    let use_direct = crate::should_use_direct(basis, opts);
    if use_direct {
        crate::validate_direct_resources_for_method(basis, opts, true)?;
    } else {
        crate::validate_open_shell_stored_resources(basis, opts)?;
    }
    xc.validate_native()?;
    let (n_alpha, n_beta) = basis.validate_uhf_valence(mol)?;
    let n = basis.n_ao;
    if n == 0 || n_alpha > n {
        return Err(CalcError::UnsupportedBasis(format!(
            "Insufficient AO basis functions ({n}) for {n_alpha} alpha electrons"
        )));
    }

    if !point_charges.is_empty() {
        calchem_int::validate_point_charges(mol, point_charges)?;
    }
    let s = compute_overlap(basis);
    let t = compute_kinetic(basis);
    let v = compute_nuclear(basis, mol);
    let v_ecp = compute_ecp(basis);
    let v_mm = if point_charges.is_empty() {
        None
    } else {
        Some(calchem_int::compute_point_charge_potential(basis, point_charges))
    };
    let mut h_core = Matrix2D::zeros(n, n);
    for i in 0..n * n {
        let vm = v_mm.as_ref().map_or(0.0, |m| m.data[i]);
        h_core.data[i] = t.data[i] + v.data[i] + v_ecp.data[i] + vm;
    }
    let need_exx = xc.exact_exchange_fraction().abs() >= 1e-15 || xc.range_separated_params().is_some();
    let cosx_engine = crate::build_cosx_stages_if_needed(mol, basis, opts, need_exx)?;
    let fock_builder = UksFockBuilder::with_jfit_and_cosx_stages(
        mol,
        basis,
        use_direct,
        opts.density_fitting,
        opts.use_gpu,
        xc.range_separated_params(),
        opts.jfit_basis,
        cosx_engine,
    )?;
    let vxc_engine = UksVxcEngine::new_with_gpu(basis, grid, opts.use_gpu);
    let e_nuc = basis.nuclear_repulsion_energy(mol)
        + calchem_int::nuclear_point_charge_energy(mol, basis, point_charges);
    let e_disp = if xc == XcFunctional::Wb97xd {
        calchem_dft::wb97xd_chg_d2_energy_and_gradient(&mol.atoms)?.0
    } else {
        0.0
    };

    let (x, xt, lindep_dropped_modes) =
        crate::build_orthogonalizer(basis, &s, opts.spherical, opts.lindep_thresh)?;
    let n_mo = x.cols;
    if n_mo < n_alpha.max(n_beta) {
        return Err(CalcError::LinearAlgebra(format!(
            "Canonical orthogonalization left {n_mo} MOs, fewer than {} occupied spin orbitals",
            n_alpha.max(n_beta)
        )));
    }

    let projected = match guess {
        Some(crate::guess::InitialGuess::Unrestricted {
            n_ao,
            mo_alpha,
            mo_beta,
        }) if *n_ao == n => {
            let pa_opt = crate::guess::project_occupied_density(mo_alpha, n, n_alpha, &s, 1.0);
            let pb_opt = if n_beta == 0 {
                Some(Matrix2D::zeros(n, n))
            } else {
                crate::guess::project_occupied_density(mo_beta, n, n_beta, &s, 1.0)
            };
            pa_opt.zip(pb_opt)
        }
        _ => None,
    };
    let (mut pa, mut pb, used_sad_guess) = if let Some((pa_proj, pb_proj)) = projected {
        (pa_proj, pb_proj, false)
    } else {
        match crate::guess::sad_guess_uhf(mol, basis, &s, n_alpha, n_beta) {
            Ok((pa_sad, pb_sad)) => (pa_sad, pb_sad, true),
            Err(_) => {
                let (_, _, pa_h) = diagonalize_spin(&h_core, &x, &xt, n_alpha)?;
                let (_, _, pb_h) = diagonalize_spin(&h_core, &x, &xt, n_beta)?;
                (pa_h, pb_h, false)
            }
        }
    };

    let mut diis = DiisState::from_scf_options(opts);
    let mut diis_pushed = 0usize;
    let mut energy_history = Vec::new();
    let mut rms_history = Vec::new();
    let mut diis_err_history = Vec::new();
    let mut e_prev = 0.0;
    let mut converged = false;
    let mut used_iter = 0;
    let mut last_delta_e = f64::INFINITY;
    let mut last_rms_d = f64::INFINITY;
    let mut prev_diis_err = f64::INFINITY;

    let mut acc = UksFockAccumulator::new(n, &pa, &pb, opts.conv_density);
    let coarse_mg = if use_direct
        && !acc.in_tight_pass()
        && matches!(grid.level, GridLevel::Fine | GridLevel::UltraFine)
        && (grid.points.len() > 80_000 || grid.streaming.is_some())
        && std::env::var_os("CALCHEM_NO_MULTIGRID").is_none()
    {
        let cg = MolecularGrid::build_for_basis(mol, basis, GridLevel::Coarse);
        let cv = UksVxcEngine::new_with_gpu(basis, &cg, opts.use_gpu);
        Some((cg, cv))
    } else {
        None
    };

    for iter in 1..=opts.max_iter {
        used_iter = iter;

        let was_coarse = !acc.in_tight_pass();
        let mut fa = Matrix2D::zeros(n, n);
        let mut fb = Matrix2D::zeros(n, n);
        let mut e_1e_2e = 0.0;
        {
            let (ga_cur, gb_cur) = acc.update(
                &fock_builder,
                basis,
                &pa,
                &pb,
                xc.exact_exchange_fraction(),
                xc.range_separated_params(),
                iter,
                use_direct,
                last_rms_d,
                prev_diis_err,
            );
            for i in 0..n * n {
                fa.data[i] = h_core.data[i] + ga_cur.data[i];
                fb.data[i] = h_core.data[i] + gb_cur.data[i];
                let pt_i = pa.data[i] + pb.data[i];
                e_1e_2e += pt_i * h_core.data[i]
                    + 0.5 * (pa.data[i] * ga_cur.data[i] + pb.data[i] * gb_cur.data[i]);
            }
        }

        let in_tight_now = acc.in_tight_pass();
        if was_coarse && in_tight_now && (coarse_mg.is_some() || opts.use_cosx) {
            diis = DiisState::from_scf_options(opts);
            diis_pushed = 0;
        }

        let (e_xc, va, vb) = if !in_tight_now {
            if let Some((ref cg, ref cv)) = coarse_mg {
                cv.evaluate(basis, cg, xc, &pa, &pb)
            } else {
                vxc_engine.evaluate(basis, grid, xc, &pa, &pb)
            }
        } else {
            vxc_engine.evaluate(basis, grid, xc, &pa, &pb)
        };
        for i in 0..n * n {
            fa.data[i] += va.data[i];
            fb.data[i] += vb.data[i];
        }
        let e_tot = e_1e_2e + e_xc + e_nuc + e_disp;
        energy_history.push(e_tot);

        let err = stack(&commutator(&fa, &pa, &s, &x, &xt), &commutator(&fb, &pb, &s, &x, &xt));
        let diis_err = frobenius_norm(&err);
        diis_err_history.push(diis_err);

        let skip_diis_this_step = used_sad_guess && iter == 1;
        let f_stacked = stack(&fa, &fb);
        let (fa_ex, fb_ex) = if opts.use_diis && !skip_diis_this_step {
            diis_pushed += 1;
            let ex = diis
                .try_push_and_extrapolate(&f_stacked, &err)
                .map_err(|e| CalcError::Internal(format!("DIIS disk spill I/O error: {e}")))?;
            if diis_pushed >= 2 {
                unstack(&ex, n)
            } else {
                (fa.clone(), fb.clone())
            }
        } else {
            (fa.clone(), fb.clone())
        };

        let (_, _, mut pa_new) = diagonalize_spin(&fa_ex, &x, &xt, n_alpha)?;
        let (_, _, mut pb_new) = diagonalize_spin(&fb_ex, &x, &xt, n_beta)?;

        let effective_damping = if opts.damping > 0.0 && opts.damping < 1.0 {
            opts.damping
        } else if !skip_diis_this_step && diis_err > 0.15 && diis_err > prev_diis_err * 1.2 {
            0.3
        } else {
            0.0
        };
        if !skip_diis_this_step {
            prev_diis_err = diis_err;
        }
        if effective_damping > 0.0 {
            for i in 0..pa_new.data.len() {
                pa_new.data[i] =
                    (1.0 - effective_damping) * pa_new.data[i] + effective_damping * pa.data[i];
                pb_new.data[i] =
                    (1.0 - effective_damping) * pb_new.data[i] + effective_damping * pb.data[i];
            }
        }

        let delta_e = if iter == 1 {
            f64::INFINITY
        } else {
            (e_tot - e_prev).abs()
        };
        let rms_d = rms_diff(&pa_new, &pa).max(rms_diff(&pb_new, &pb));
        rms_history.push(rms_d);
        last_delta_e = delta_e;
        last_rms_d = rms_d;
        pa = pa_new;
        pb = pb_new;
        e_prev = e_tot;

        let comm_scale = ((n as f64) / 25.0).sqrt().max(1.0);
        let grad_tol = (opts.conv_density * 100.0).max(1e-6) * comm_scale;
        let e_plateau = (1e-11 * (e_tot.abs() / 100.0).max(1.0)).max(opts.conv_energy * 0.1);
        let d_plateau = (opts.conv_density * 0.5)
            .max(1e-10)
            .min(opts.conv_density.max(1e-8));
        let tight_plateau =
            iter > 8 && delta_e < e_plateau && rms_d < d_plateau && diis_err < grad_tol;
        let criteria_met = iter > 1
            && ((delta_e < opts.conv_energy && rms_d < opts.conv_density && diis_err < grad_tol)
                || tight_plateau);
        if criteria_met {
            if acc.in_tight_pass() || !use_direct {
                converged = true;
                break;
            } else {
                acc.request_tight_pass();
            }
        }
    }

    if !converged {
        return Err(CalcError::NotConverged {
            iterations: used_iter,
            delta_e: last_delta_e,
            rms_d: last_rms_d,
        });
    }

    // Gradient-grade fixed-point verification: 1 clean full tight rebuild at (pa, pb),
    // skipping Build #2 when commutator and candidate density step already satisfy tolerances.
    let tight_base = acc.tight_base();
    let (mut fa, mut fb, mut e_elec_final, _) = assemble_uks_fock_and_energy(
        &h_core,
        &pa,
        &pb,
        &fock_builder,
        &vxc_engine,
        basis,
        grid,
        xc,
        tight_base,
    );
    let fp_density_tol = opts.conv_density;
    let comm_scale = ((n as f64) / 25.0).sqrt().max(1.0);
    let fp_comm_tol = (opts.conv_density * 100.0).max(1e-6) * comm_scale;

    let err_0 = stack(&commutator(&fa, &pa, &s, &x, &xt), &commutator(&fb, &pb, &s, &x, &xt));
    let comm_norm_0 = frobenius_norm(&err_0);
    let (ea_cand, ca_cand, pa_cand) = diagonalize_spin(&fa, &x, &xt, n_alpha)?;
    let (eb_cand, cb_cand, pb_cand) = diagonalize_spin(&fb, &x, &xt, n_beta)?;
    let diff_cand = rms_diff(&pa_cand, &pa).max(rms_diff(&pb_cand, &pb));

    let mut eps_a = ea_cand;
    let mut eps_b = eb_cand;
    let mut ca = ca_cand;
    let mut cb = cb_cand;

    if !(comm_norm_0 <= fp_comm_tol && diff_cand < fp_density_tol) {
        let mut fp_diis = opts.use_diis.then(|| DiisState::new(opts.diis_max_vecs.max(6)));
        if let Some(ref mut d) = fp_diis {
            let _ = d
                .try_push_and_extrapolate(&stack(&fa, &fb), &err_0)
                .map_err(|e| CalcError::Internal(format!("DIIS disk spill I/O error: {e}")))?;
        }
        pa = pa_cand;
        pb = pb_cand;
        let (fa_1, fb_1, e_1, _) = assemble_uks_fock_and_energy(
            &h_core,
            &pa,
            &pb,
            &fock_builder,
            &vxc_engine,
            basis,
            grid,
            xc,
            tight_base,
        );
        fa = fa_1;
        fb = fb_1;
        e_elec_final = e_1;

        for fp_step in 1..60 {
            let err = stack(&commutator(&fa, &pa, &s, &x, &xt), &commutator(&fb, &pb, &s, &x, &xt));
            let comm_norm_cur = frobenius_norm(&err);
            if comm_norm_cur <= fp_comm_tol && fp_step == 1 {
                let (ea_c, ca_c, pa_c) = diagonalize_spin(&fa, &x, &xt, n_alpha)?;
                let (eb_c, cb_c, pb_c) = diagonalize_spin(&fb, &x, &xt, n_beta)?;
                if rms_diff(&pa_c, &pa).max(rms_diff(&pb_c, &pb)) < fp_density_tol {
                    eps_a = ea_c;
                    eps_b = eb_c;
                    ca = ca_c;
                    cb = cb_c;
                    break;
                }
            }
            let (fa_step, fb_step) = if let Some(ref mut d) = fp_diis {
                let f_stacked = stack(&fa, &fb);
                let ex = d
                    .try_push_and_extrapolate(&f_stacked, &err)
                    .map_err(|e| CalcError::Internal(format!("DIIS disk spill I/O error: {e}")))?;
                if fp_step >= 1 {
                    unstack(&ex, n)
                } else {
                    (fa.clone(), fb.clone())
                }
            } else {
                (fa.clone(), fb.clone())
            };

            let (ea, ca_new, mut pa_new) = diagonalize_spin(&fa_step, &x, &xt, n_alpha)?;
            let (eb, cb_new, mut pb_new) = diagonalize_spin(&fb_step, &x, &xt, n_beta)?;
            if !opts.use_diis {
                let damp = if opts.damping > 0.0 && opts.damping < 1.0 {
                    opts.damping
                } else {
                    0.2
                };
                for idx in 0..pa_new.data.len() {
                    pa_new.data[idx] = (1.0 - damp) * pa_new.data[idx] + damp * pa.data[idx];
                    pb_new.data[idx] = (1.0 - damp) * pb_new.data[idx] + damp * pb.data[idx];
                }
            }
            let diff = rms_diff(&pa_new, &pa).max(rms_diff(&pb_new, &pb));
            pa = pa_new;
            pb = pb_new;
            eps_a = ea;
            eps_b = eb;
            ca = ca_new;
            cb = cb_new;
            let (fa_reb, fb_reb, e_reb, _) = assemble_uks_fock_and_energy(
                &h_core,
                &pa,
                &pb,
                &fock_builder,
                &vxc_engine,
                basis,
                grid,
                xc,
                tight_base,
            );
            fa = fa_reb;
            fb = fb_reb;
            e_elec_final = e_reb;

            let err2 = stack(&commutator(&fa, &pa, &s, &x, &xt), &commutator(&fb, &pb, &s, &x, &xt));
            let comm_norm = frobenius_norm(&err2);

            if diff < fp_density_tol && comm_norm < fp_comm_tol {
                if fp_step < 2 {
                    break;
                }
                let (ea_ex, ca_ex, pa_ex) = diagonalize_spin(&fa, &x, &xt, n_alpha)?;
                let (eb_ex, cb_ex, pb_ex) = diagonalize_spin(&fb, &x, &xt, n_beta)?;
                eps_a = ea_ex;
                eps_b = eb_ex;
                ca = ca_ex;
                cb = cb_ex;
                pa = pa_ex;
                pb = pb_ex;
                let (fa_ex, fb_ex, e_ex, _) = assemble_uks_fock_and_energy(
                    &h_core,
                    &pa,
                    &pb,
                    &fock_builder,
                    &vxc_engine,
                    basis,
                    grid,
                    xc,
                    tight_base,
                );
                fa = fa_ex;
                fb = fb_ex;
                e_elec_final = e_ex;
                let exact_comm =
                    frobenius_norm(&stack(&commutator(&fa, &pa, &s, &x, &xt), &commutator(&fb, &pb, &s, &x, &xt)));
                if exact_comm.is_finite() && exact_comm <= fp_comm_tol {
                    break;
                }
            }
        }
    }

    // Recheck after the final exact diagonalization and density rebuild too.
    let final_error = stack(&commutator(&fa, &pa, &s, &x, &xt), &commutator(&fb, &pb, &s, &x, &xt));
    let final_comm_norm = frobenius_norm(&final_error);
    if !final_comm_norm.is_finite() || final_comm_norm > fp_comm_tol {
        return Err(CalcError::NotConverged {
            iterations: used_iter,
            delta_e: last_delta_e,
            rms_d: last_rms_d,
        });
    }

    let s2 = uhf_s_squared(&pa, &pb, &s, n_alpha, n_beta);
    let engines = fock_builder.reusable_engines();
    let (f_gpu_k, f_gpu_fb, rij_metric_truncated_modes) = fock_builder.telemetry();
    let (vxc_gpu_k, vxc_gpu_fb) = vxc_engine.telemetry();
    let (cv_k, cv_fb) = coarse_mg
        .as_ref()
        .map(|(_, cv)| cv.telemetry())
        .unwrap_or((0, 0));
    let gpu_kernel_invocations = f_gpu_k + vxc_gpu_k + cv_k;
    let gpu_fallback_invocations = f_gpu_fb + vxc_gpu_fb + cv_fb;
    let diis_disk_backed = diis.is_disk_backed();

    Ok((UhfWavefunction {
        density_fitting: opts.density_fitting,
        use_cosx: opts.use_cosx,
        cosx_grid: opts.cosx_grid,
        converged,
        iterations: used_iter,
        total_energy_hartree: e_elec_final + e_nuc + e_disp,
        electronic_energy_hartree: e_elec_final,
        nuclear_repulsion_hartree: e_nuc,
        n_ao: n,
        n_alpha,
        n_beta,
        mo_energies_alpha: eps_a,
        mo_energies_beta: eps_b,
        mo_coefficients_alpha: crate::pad_mo_to_cart(&ca, n),
        mo_coefficients_beta: crate::pad_mo_to_cart(&cb, n),
        density_alpha: pa.data,
        density_beta: pb.data,
        s_squared: s2,
        overlap_matrix: s.data,
        diagnostics: ScfDiagnostics {
            iterations: used_iter,
            energy_history,
            rms_density_history: rms_history,
            diis_error_history: diis_err_history,
            gpu_kernel_invocations,
            gpu_fallback_invocations,
            diis_disk_backed,
            rij_metric_truncated_modes,
            jfit_basis: opts.jfit_basis,
            lindep_dropped_modes,
        },
    }, engines))
}
