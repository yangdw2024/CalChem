//! Closed-shell Restricted Kohn-Sham (RKS) Density Functional Theory solver in pure Rust.
//!
//! Supports pure LDA/GGA (`c_HF = 0`, skipping exact-exchange ERI contraction) and
//! global hybrid functionals (`B3LYP`, `B3LYP5`, `PBE0`) as well as scalar relativistic ECPs.

use crate::diis::DiisState;
use crate::fock_builder::{RksFockAccumulator, RksFockBuilder};
use calchem_basis::BasisSet;
use calchem_dft::{GridLevel, MolecularGrid, RksVxcEngine, XcFunctional};
use calchem_int::{compute_ecp, compute_kinetic, compute_nuclear, compute_overlap};
use calchem_model::{CalcError, Molecule, ScfDiagnostics, ScfOptions, ScfWavefunction};
use calchem_tensor::{frobenius_norm, rms_diff, Matrix2D};
use std::time::{Duration, Instant};

/// Runs a closed-shell Restricted Kohn-Sham (RKS) DFT calculation.
pub fn rks(
    mol: &Molecule,
    basis: &BasisSet,
    xc: XcFunctional,
    grid_level: GridLevel,
    opts: &ScfOptions,
) -> Result<ScfWavefunction, CalcError> {
    crate::validate_resources_and_options(basis, opts)?;
    xc.validate_native()?;
    let grid = MolecularGrid::build_for_basis(mol, basis, grid_level);
    rks_with_grid(mol, basis, xc, &grid, opts)
}

/// Runs a closed-shell Restricted Kohn-Sham (RKS) DFT calculation on a prebuilt [`MolecularGrid`].
pub fn rks_with_grid(
    mol: &Molecule,
    basis: &BasisSet,
    xc: XcFunctional,
    grid: &MolecularGrid,
    opts: &ScfOptions,
) -> Result<ScfWavefunction, CalcError> {
    rks_with_grid_and_guess(mol, basis, xc, grid, opts, None)
}

/// Runs a closed-shell Restricted Kohn-Sham (RKS) DFT calculation on a prebuilt [`MolecularGrid`]
/// with an optional adjacent-geometry orbital projection guess (falls back to SAD if invalid).
pub fn rks_with_grid_and_guess(
    mol: &Molecule,
    basis: &BasisSet,
    xc: XcFunctional,
    grid: &MolecularGrid,
    opts: &ScfOptions,
    guess: Option<&crate::guess::InitialGuess>,
) -> Result<ScfWavefunction, CalcError> {
    rks_with_grid_and_guess_with_engines(mol, basis, xc, grid, opts, guess).map(|(wf, _)| wf)
}

/// Runs a closed-shell RKS calculation on a prebuilt [`MolecularGrid`] and also returns
/// reusable 2e engines (`Arc<CosxEngine>`, `Arc<RiJEngine>`) for downstream gradients/TD-DFT.
pub fn rks_with_grid_and_guess_with_engines(
    mol: &Molecule,
    basis: &BasisSet,
    xc: XcFunctional,
    grid: &MolecularGrid,
    opts: &ScfOptions,
    guess: Option<&crate::guess::InitialGuess>,
) -> Result<(ScfWavefunction, crate::ScfReusableEngines), CalcError> {
    rks_with_grid_and_guess_and_charges_with_engines(mol, basis, xc, grid, opts, guess, &[])
}

/// Runs a closed-shell RKS calculation with optional external MM point charges (electrostatic embedding).
pub fn rks_with_grid_and_guess_and_charges_with_engines(
    mol: &Molecule,
    basis: &BasisSet,
    xc: XcFunctional,
    grid: &MolecularGrid,
    opts: &ScfOptions,
    guess: Option<&crate::guess::InitialGuess>,
    point_charges: &[calchem_model::PointCharge],
) -> Result<(ScfWavefunction, crate::ScfReusableEngines), CalcError> {
    let use_direct = crate::should_use_direct(basis, opts);
    if use_direct {
        crate::validate_direct_resources_and_options(basis, opts)?;
    } else {
        crate::validate_resources_and_options(basis, opts)?;
    }
    xc.validate_native()?;
    let (n_alpha, n_beta) = basis.validate_rhf_valence(mol)?;
    if n_alpha != n_beta {
        return Err(CalcError::UnsupportedMethod(
            "RKS requires a closed-shell singlet state (n_alpha == n_beta)".into(),
        ));
    }
    let n_occ = n_alpha;
    let n = basis.n_ao;
    if n == 0 || n_occ > n {
        return Err(CalcError::UnsupportedBasis(format!(
            "Insufficient AO basis functions ({n}) for {n_occ} occupied orbitals"
        )));
    }

    if !point_charges.is_empty() {
        calchem_int::validate_point_charges(mol, point_charges)?;
    }
    let profile = std::env::var_os("CALCHEM_PROFILE").is_some();
    let t_start = Instant::now();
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
    let d_1e = t_start.elapsed();

    let t_b0 = Instant::now();
    let need_exx = xc.exact_exchange_fraction().abs() >= 1e-15 || xc.range_separated_params().is_some();
    let cosx_engine = crate::build_cosx_stages_if_needed(mol, basis, opts, need_exx)?;
    let fock_builder = RksFockBuilder::with_jfit_and_cosx_stages(
        mol,
        basis,
        use_direct,
        opts.density_fitting,
        opts.use_gpu,
        xc.range_separated_params(),
        opts.jfit_basis,
        cosx_engine,
    )?;
    let d_builder = t_b0.elapsed();
    let t_vxc_init = Instant::now();
    let vxc_engine = RksVxcEngine::new_with_gpu(basis, grid, opts.use_gpu);
    if profile {
        eprintln!(
            "[rks] vxc_engine ready in {:.3}s",
            t_vxc_init.elapsed().as_secs_f64()
        );
    }
    let e_nuc = basis.nuclear_repulsion_energy(mol)
        + calchem_int::nuclear_point_charge_energy(mol, basis, point_charges);
    let e_disp = if xc == XcFunctional::Wb97xd {
        calchem_dft::wb97xd_chg_d2_energy_and_gradient(&mol.atoms)?.0
    } else {
        0.0
    };

    let t_o0 = Instant::now();
    let mut la_cnt = crate::GpuLinalgCounters::default();
    let (x, xt, lindep_dropped_modes) = crate::build_orthogonalizer_with_gpu(
        basis,
        &s,
        opts.spherical,
        opts.lindep_thresh,
        opts.use_gpu,
        &mut la_cnt,
    )?;
    let n_mo = x.cols;
    if n_mo < n_occ {
        return Err(CalcError::LinearAlgebra(format!(
            "Canonical orthogonalization left {n_mo} MOs, fewer than {n_occ} occupied orbitals"
        )));
    }

    let projected = match guess {
        Some(crate::guess::InitialGuess::Restricted {
            n_ao,
            mo_coefficients,
        }) if *n_ao == n => crate::guess::project_occupied_density(mo_coefficients, n, n_occ, &s, 2.0),
        _ => None,
    };
    let (mut p, used_sad_guess, mut cp_prev) = if let Some(p_proj) = projected {
        (p_proj, false, None)
    } else {
        match crate::guess::sad_guess(mol, basis, &s, n_occ) {
            Ok(p_sad) => (p_sad, true, None),
            Err(_) => {
                let (_, _, p_h, cp_h) = crate::diagonalize_fock_with_shift_gpu(
                    &h_core, &x, &xt, n_occ, None, 0.0, 2.0, opts.use_gpu, &mut la_cnt,
                )?;
                (p_h, false, Some(cp_h))
            }
        }
    };
    let d_orth = t_o0.elapsed();
    let mut f;

    let mut d_2e = Duration::ZERO;
    let mut d_vxc = Duration::ZERO;
    let mut d_diag = Duration::ZERO;
    let mut d_comm = Duration::ZERO;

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

    let mut acc = RksFockAccumulator::new(n, &p, opts.conv_density);
    acc.set_has_lindep(lindep_dropped_modes > 0);
    let coarse_mg = if use_direct
        && !acc.in_tight_pass()
        && matches!(grid.level, GridLevel::Fine | GridLevel::UltraFine)
        && (grid.points.len() > 80_000 || grid.streaming.is_some())
        && std::env::var_os("CALCHEM_NO_MULTIGRID").is_none()
    {
        let cg = MolecularGrid::build_for_basis(mol, basis, GridLevel::Coarse);
        let cv = RksVxcEngine::new_with_gpu(basis, &cg, opts.use_gpu);
        Some((cg, cv))
    } else {
        None
    };

    for iter in 1..=opts.max_iter {
        used_iter = iter;

        let was_coarse = !acc.in_tight_pass();
        let was_had_f32 = acc.had_f32_inc();
        f = Matrix2D::zeros(n, n);
        let mut e_1e_2e = 0.0;
        let t_2e0 = Instant::now();
        {
            let g_2e = acc.update(
                &fock_builder,
                basis,
                &p,
                xc.exact_exchange_fraction(),
                xc.range_separated_params(),
                iter,
                use_direct,
                last_rms_d,
                prev_diis_err,
            );
            for i in 0..n * n {
                f.data[i] = h_core.data[i] + g_2e.data[i];
                e_1e_2e += p.data[i] * (h_core.data[i] + 0.5 * g_2e.data[i]);
            }
        }
        d_2e += t_2e0.elapsed();

        let in_tight_now = acc.in_tight_pass();
        let df_reset_now = was_had_f32 && !acc.had_f32_inc() && acc.is_clean_tight();
        if (was_coarse && in_tight_now && (coarse_mg.is_some() || opts.use_cosx)) || df_reset_now {
            diis = DiisState::from_scf_options(opts);
            diis_pushed = 0;
        }

        let t_vx0 = Instant::now();
        let (e_xc, v_xc) = if !in_tight_now {
            if let Some((ref cg, ref cv)) = coarse_mg {
                cv.evaluate_with_precision(basis, cg, xc, &p, false)
            } else {
                vxc_engine.evaluate_with_precision(basis, grid, xc, &p, false)
            }
        } else {
            let use_fp64_vxc = if lindep_dropped_modes > 0 { (acc.is_clean_tight() && prev_diis_err < 1e-3) || prev_diis_err < 1e-4 || last_rms_d < 2e-5 } else { prev_diis_err < 8e-5 || last_rms_d < 1e-5 };
            vxc_engine.evaluate_with_precision(basis, grid, xc, &p, use_fp64_vxc)
        };
        d_vxc += t_vx0.elapsed();
        for i in 0..n * n {
            f.data[i] += v_xc.data[i];
        }
        let e_tot = e_1e_2e + e_xc + e_nuc + e_disp;
        energy_history.push(e_tot);

        let t_c0 = Instant::now();
        let err = crate::scf_commutator_with_gpu(&f, &p, &s, &x, &xt, opts.use_gpu, &mut la_cnt);
        let diis_err = frobenius_norm(&err);
        diis_err_history.push(diis_err);
        d_comm += t_c0.elapsed();

        let skip_diis_this_step = used_sad_guess && iter == 1;
        let f_extrap = if opts.use_diis && !skip_diis_this_step {
            diis_pushed += 1;
            let extrap = diis
                .try_push_and_extrapolate(&f, &err)
                .map_err(|e| CalcError::Internal(format!("DIIS disk spill I/O error: {e}")))?;
            if diis_pushed >= 2 {
                extrap
            } else {
                f.clone()
            }
        } else {
            f.clone()
        };

        let level_shift = if n >= 40 && !skip_diis_this_step && diis_err > 0.08 {
            0.2
        } else {
            0.0
        };
        let t_d0 = Instant::now();
        let (_eps_new, _c_new, mut p_new, cp_new) = crate::diagonalize_fock_with_shift_gpu(
            &f_extrap,
            &x,
            &xt,
            n_occ,
            cp_prev.as_ref(),
            level_shift,
            2.0,
            opts.use_gpu,
            &mut la_cnt,
        )?;
        cp_prev = Some(cp_new);
        d_diag += t_d0.elapsed();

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
            for idx in 0..p_new.data.len() {
                p_new.data[idx] =
                    (1.0 - effective_damping) * p_new.data[idx] + effective_damping * p.data[idx];
            }
        }

        let delta_e = if iter == 1 {
            f64::INFINITY
        } else {
            (e_tot - e_prev).abs()
        };
        let rms_d = rms_diff(&p_new, &p);
        rms_history.push(rms_d);

        last_delta_e = delta_e;
        last_rms_d = rms_d;
        if std::env::var_os("CALCHEM_PROFILE").is_some() && n >= 1000 {
            eprintln!(
                "[rks_iter] iter={iter} 2e={:.2}s vxc={:.2}s comm={:.2}s diag={:.2}s E={e_tot:.6} dE={delta_e:.2e} rmsD={rms_d:.2e} diis={diis_err:.2e}",
                d_2e.as_secs_f64(),
                d_vxc.as_secs_f64(),
                d_comm.as_secs_f64(),
                d_diag.as_secs_f64(),
            );
        }
        p = p_new;
        e_prev = e_tot;

        let comm_scale = ((n as f64) / 25.0).sqrt().max(1.0);
        let grad_tol = (opts.conv_density * 100.0).max(1e-6) * comm_scale;
        let e_plateau = (1e-11 * (e_tot.abs() / 100.0).max(1.0)).max(opts.conv_energy * 0.1);
        let d_plateau = (opts.conv_density * 0.5)
            .max(1e-10)
            .min(opts.conv_density.max(1e-8));
        let lindep_plateau = lindep_dropped_modes > 0
            && acc.is_clean_tight()
            && delta_e < e_plateau
            && rms_d < (opts.conv_density * 10.0).max(1e-7)
            && diis_err < grad_tol;
        let tight_plateau = iter > 8
            && ((delta_e < e_plateau && rms_d < d_plateau && diis_err < grad_tol)
                || lindep_plateau);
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

    // Gradient-grade fixed-point verification: 1 clean full tight rebuild at P,
    // seeding acc so any tiny follow-up polish step evaluates only K(delta_P) without drift.
    let t_pol0 = Instant::now();
    let exx_frac = xc.exact_exchange_fraction();
    let range_sep = xc.range_separated_params();
    let need_full_polish = !acc.is_clean_tight();
    let mut rebuild_with_acc = |p_cur: &Matrix2D, force_full: bool| -> (Matrix2D, f64) {
        if force_full {
            acc.request_tight_pass();
        }
        let g_2e = acc.update(
            &fock_builder,
            basis,
            p_cur,
            exx_frac,
            range_sep,
            if force_full { 1 } else { 2 },
            use_direct,
            0.0,
            0.0,
        );
        let mut f_mat = Matrix2D::zeros(n, n);
        let mut e_1e_2e = 0.0;
        for i in 0..n * n {
            f_mat.data[i] = h_core.data[i] + g_2e.data[i];
            e_1e_2e += p_cur.data[i] * (h_core.data[i] + 0.5 * g_2e.data[i]);
        }
        let (e_xc, v_xc) = vxc_engine.evaluate_with_precision(basis, grid, xc, p_cur, true);
        for i in 0..n * n {
            f_mat.data[i] += v_xc.data[i];
        }
        (f_mat, e_1e_2e + e_xc)
    };
    let (mut final_f, mut e_elec_final) = rebuild_with_acc(&p, need_full_polish);
    let mut final_p = p.clone();
    let fp_density_tol = opts.conv_density;
    let comm_scale = ((n as f64) / 25.0).sqrt().max(1.0);
    let fp_comm_tol = (opts.conv_density * 100.0).max(1e-6) * comm_scale;

    let comm_0 = crate::scf_commutator_with_gpu(&final_f, &final_p, &s, &x, &xt, opts.use_gpu, &mut la_cnt);
    let comm_norm_0 = frobenius_norm(&comm_0);
    let (eps_cand, c_cand, p_cand, _) = crate::diagonalize_fock_with_shift_gpu(&final_f, &x, &xt, n_occ, None, 0.0, 2.0, opts.use_gpu, &mut la_cnt)?;
    let diff_cand = rms_diff(&p_cand, &final_p);
    if std::env::var_os("CALCHEM_PROFILE").is_some() && n >= 1000 {
        eprintln!(
            "[rks_polish0] comm={comm_norm_0:.3e} tol={fp_comm_tol:.3e} diff={diff_cand:.3e} d_tol={:.3e}",
            (fp_density_tol * 50.0).max(1e-7)
        );
    }
    let mut final_eps = eps_cand;
    let mut final_c = c_cand;

    if !(comm_norm_0 <= fp_comm_tol && diff_cand < (fp_density_tol * 50.0).max(1e-7)) {
        let mut fp_diis = opts.use_diis.then(|| DiisState::new(opts.diis_max_vecs.max(6)));
        if let Some(ref mut d) = fp_diis {
            let _ = d
                .try_push_and_extrapolate(&final_f, &comm_0)
                .map_err(|e| CalcError::Internal(format!("DIIS disk spill I/O error: {e}")))?;
        }
        final_p = p_cand;
        let (f_1, e_1) = rebuild_with_acc(&final_p, false);
        final_f = f_1;
        e_elec_final = e_1;

        let max_fp_steps = 50;
        for fp_step in 1..max_fp_steps {
            let comm = crate::scf_commutator_with_gpu(&final_f, &final_p, &s, &x, &xt, opts.use_gpu, &mut la_cnt);
            let comm_norm = frobenius_norm(&comm);
            if comm_norm <= fp_comm_tol && fp_step == 1 {
                let (eps_c, c_c, p_c, _) = crate::diagonalize_fock_with_shift_gpu(&final_f, &x, &xt, n_occ, None, 0.0, 2.0, opts.use_gpu, &mut la_cnt)?;
                if rms_diff(&p_c, &final_p) < fp_density_tol {
                    final_eps = eps_c;
                    final_c = c_c;
                    break;
                }
            }
            let f_step = if let Some(ref mut d) = fp_diis {
                let ex = d
                    .try_push_and_extrapolate(&final_f, &comm)
                    .map_err(|e| CalcError::Internal(format!("DIIS disk spill I/O error: {e}")))?;
                if fp_step >= 1 {
                    ex
                } else {
                    final_f.clone()
                }
            } else {
                final_f.clone()
            };

            let (eps_new, c_new, mut p_new, _) = crate::diagonalize_fock_with_shift_gpu(&f_step, &x, &xt, n_occ, None, 0.0, 2.0, opts.use_gpu, &mut la_cnt)?;
            if !opts.use_diis {
                let damp = if opts.damping > 0.0 && opts.damping < 1.0 {
                    opts.damping
                } else {
                    0.2
                };
                for idx in 0..p_new.data.len() {
                    p_new.data[idx] = (1.0 - damp) * p_new.data[idx] + damp * final_p.data[idx];
                }
            }
            let diff = rms_diff(&p_new, &final_p);
            final_p = p_new;
            final_eps = eps_new;
            final_c = c_new;
            let (f_rebuilt, e_rebuilt) = rebuild_with_acc(&final_p, false);
            final_f = f_rebuilt;
            e_elec_final = e_rebuilt;

            let comm2 = crate::scf_commutator_with_gpu(&final_f, &final_p, &s, &x, &xt, opts.use_gpu, &mut la_cnt);
            let comm_norm2 = frobenius_norm(&comm2);

            if diff < fp_density_tol && comm_norm2 < fp_comm_tol {
                if fp_step < 2 {
                    break;
                }
                let (eps_exact, c_exact, p_exact, _) = crate::diagonalize_fock_with_shift_gpu(&final_f, &x, &xt, n_occ, None, 0.0, 2.0, opts.use_gpu, &mut la_cnt)?;
                final_eps = eps_exact;
                final_c = c_exact;
                final_p = p_exact;
                let (f_exact, e_exact) = rebuild_with_acc(&final_p, false);
                final_f = f_exact;
                e_elec_final = e_exact;
                let comm_exact = crate::scf_commutator_with_gpu(&final_f, &final_p, &s, &x, &xt, opts.use_gpu, &mut la_cnt);
                let norm_exact = frobenius_norm(&comm_exact);
                if norm_exact.is_finite() && norm_exact <= fp_comm_tol {
                    break;
                }
            }
        }
    }

    {
        let comm = crate::scf_commutator_with_gpu(&final_f, &final_p, &s, &x, &xt, opts.use_gpu, &mut la_cnt);
        let comm_norm = frobenius_norm(&comm);
        if !comm_norm.is_finite() || comm_norm > fp_comm_tol {
            return Err(CalcError::NotConverged {
                iterations: used_iter,
                delta_e: last_delta_e,
                rms_d: last_rms_d,
            });
        }
    }

    let d_polish = t_pol0.elapsed();
    if profile {
        eprintln!(
            "[rks_profile] iters={} 1e={:.3}s builder_init={:.3}s orth_guess={:.3}s scf_2e={:.3}s scf_vxc={:.3}s scf_comm={:.3}s scf_diag={:.3}s polish={:.3}s",
            used_iter,
            d_1e.as_secs_f64(),
            d_builder.as_secs_f64(),
            d_orth.as_secs_f64(),
            d_2e.as_secs_f64(),
            d_vxc.as_secs_f64(),
            d_comm.as_secs_f64(),
            d_diag.as_secs_f64(),
            d_polish.as_secs_f64()
        );
    }

    let e_tot_final = e_elec_final + e_nuc + e_disp;
    let mut occ = vec![0.0; n_mo];
    for slot in occ.iter_mut().take(n_occ) {
        *slot = 2.0;
    }

    let engines = fock_builder.reusable_engines();
    let (f_gpu_k, f_gpu_fb, rij_metric_truncated_modes) = fock_builder.telemetry();
    let (vxc_gpu_k, vxc_gpu_fb) = vxc_engine.telemetry();
    let (cv_k, cv_fb) = coarse_mg
        .as_ref()
        .map(|(_, cv)| cv.telemetry())
        .unwrap_or((0, 0));
    let gpu_kernel_invocations = f_gpu_k + vxc_gpu_k + cv_k + la_cnt.kernels;
    let gpu_fallback_invocations = f_gpu_fb + vxc_gpu_fb + cv_fb + la_cnt.fallbacks;
    let diis_disk_backed = diis.is_disk_backed();

    Ok((ScfWavefunction {
        density_fitting: opts.density_fitting,
        use_cosx: opts.use_cosx,
        cosx_grid: opts.cosx_grid,
        converged,
        iterations: used_iter,
        total_energy_hartree: e_tot_final,
        electronic_energy_hartree: e_elec_final,
        nuclear_repulsion_hartree: e_nuc,
        n_ao: n,
        n_mo,
        mo_energies: final_eps,
        mo_occupations: occ,
        mo_coefficients: crate::pad_mo_to_cart(&final_c, n),
        density_alpha: final_p.data,
        density_beta: None,
        fock_alpha: final_f.data,
        overlap_matrix: s.data,
        h_core_matrix: h_core.data,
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
