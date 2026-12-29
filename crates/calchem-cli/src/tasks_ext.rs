use crate::args::{parse_grid_level, strip_utf8_bom, CliArgs, Method, Task};
use crate::checkpoint;
use calchem_basis::BasisSet;
use calchem_dft::{EmpiricalCorrection, GridLevel, XcFunctional};
use calchem_model::{Molecule, ScfOptions, ScfSummary};
use calchem_opt::{GasPoint, OptOptions, Reference};
use std::path::Path;
use std::time::{Duration, Instant};

pub(crate) enum OwnedFchkWfn {
    Restricted(calchem_model::ScfWavefunction),
    Unrestricted(calchem_model::UhfWavefunction),
}

pub(crate) struct ExtTaskOutcome {
    pub(crate) scf: ScfSummary,
    pub(crate) scf_time: Duration,
    pub(crate) task_converged: bool,
    pub(crate) final_energy: f64,
    pub(crate) e_disp: Option<f64>,
    pub(crate) e_gcp: Option<f64>,
    pub(crate) final_geom_hash: Option<String>,
    pub(crate) final_export_mol: Option<Molecule>,
    pub(crate) total_gpu_kernels_override: Option<usize>,
    pub(crate) total_gpu_fallbacks_override: Option<usize>,
    pub(crate) fchk_payload: Option<(Molecule, BasisSet, OwnedFchkWfn)>,
    pub(crate) settings: serde_json::Value,
}

pub(crate) fn eval_empirical_breakdown(
    correction: Option<&EmpiricalCorrection>,
    m: &Molecule,
) -> Result<(Option<f64>, Option<f64>, f64), String> {
    if let Some(corr) = correction {
        let bd = corr
            .breakdown(&m.atoms, m.charge as f64)
            .map_err(|e| e.to_string())?;
        let d = corr.dispersion.as_ref().map(|_| bd.dispersion_energy);
        let g = corr.gcp.as_ref().map(|_| bd.gcp_energy);
        Ok((d, g, bd.total()))
    } else {
        Ok((None, None, 0.0))
    }
}

pub(crate) fn auto_promote_open_shell_method(cli: &mut CliArgs, mol: &Molecule) {
    if cli.method_set {
        return;
    }
    if matches!(
        cli.task,
        Task::Coupling | Task::OpvParams | Task::Polar | Task::Nmr | Task::Adc2
    ) || cli.soc
        || cli.solv_clr
    {
        return;
    }
    let is_open_shell = mol.multiplicity > 1 || mol.nelectron().is_ok_and(|ne| ne % 2 == 1);
    if !is_open_shell {
        return;
    }
    let promoted = match cli.method {
        Method::Rks => Some(Method::Uks),
        Method::Rhf => Some(Method::Uhf),
        Method::Rmp2 if cli.task == Task::Energy => Some(Method::Ump2),
        Method::Rccsd if cli.task == Task::Energy => Some(Method::Uccsd),
        Method::RccsdT if cli.task == Task::Energy => Some(Method::UccsdT),
        _ => None,
    };
    if let Some(new_m) = promoted {
        eprintln!(
            "[calchem] Open-shell molecule detected (charge={}, mult={}): auto-selected {:?} (pass --method explicitly to override).",
            mol.charge, mol.multiplicity, new_m
        );
        cli.method = new_m;
    }
}

pub(crate) fn build_solvation_options(
    model: calchem_solv::SolventModel,
    solvent: calchem_solv::Solvent,
    cav_radii: Option<&str>,
) -> calchem_solv::SolvationOptions {
    let mut cavity_opts = match model {
        calchem_solv::SolventModel::Smd => calchem_solv::CavityOptions::default(),
        _ => match cav_radii {
            None | Some("uff") => calchem_solv::CavityOptions::uff_default(),
            Some("bondi") => calchem_solv::CavityOptions::default(),
            Some("smd") => calchem_solv::CavityOptions {
                scaling_factor: 1.0,
                radii_mode: calchem_solv::CavityRadiiMode::SmdIntrinsic {
                    alpha: solvent.smd.alpha,
                },
                ..Default::default()
            },
            _ => calchem_solv::CavityOptions::uff_default(),
        },
    };
    cavity_opts.lebedev_order = calchem_solv::CavityLebedevOrder::N110;
    calchem_solv::SolvationOptions {
        solvent,
        model,
        cavity_opts,
        ..Default::default()
    }
}

pub(crate) fn run_scan_task(
    cli: &CliArgs,
    mol: &Molecule,
    opts: &ScfOptions,
    reference: Reference,
    grid_level: GridLevel,
    point_charges: &[calchem_model::PointCharge],
) -> Result<ExtTaskOutcome, String> {
    let spec = cli.scan_coord.as_deref().ok_or_else(|| {
        "--task scan requires --scan-coord <kind:indices:start:end:steps>".to_string()
    })?;
    let coord = calchem_opt::ScanCoordinate::parse(spec).map_err(|e| e.to_string())?;
    let mut scan_scf_opts = opts.clone();
    if !cli.conv_energy_set {
        scan_scf_opts.conv_energy = scan_scf_opts.conv_energy.min(1e-10);
    }
    if !cli.conv_density_set {
        scan_scf_opts.conv_density = scan_scf_opts.conv_density.min(1e-9);
    }
    let scan_opts = calchem_opt::ScanOptions {
        coord,
        max_opt_steps: cli.opt_max_cycles,
        max_force: cli.optimizer.max_force,
        rms_force: cli.optimizer.rms_force,
        max_step_bohr: cli.optimizer.max_step_bohr,
        reference,
        grid_level,
        scf_options: scan_scf_opts,
        point_charges: point_charges.to_vec(),
    };
    let scan_res =
        calchem_opt::run_relaxed_scan(mol, &cli.basis, &scan_opts).map_err(|e| e.to_string())?;
    if let Some(ref tp) = cli.traj_out {
        calchem_opt::write_scan_xyz(Path::new(tp), &scan_res).map_err(|e| e.to_string())?;
        let csv_path = Path::new(tp).with_extension("csv");
        calchem_opt::write_scan_csv(&csv_path, &scan_res).map_err(|e| e.to_string())?;
    }
    let mut final_energy = 0.0;
    let mut final_geom_hash = None;
    let mut final_export_mol = None;
    if let Some(last) = scan_res.points.last() {
        final_energy = last.energy_hartree;
        final_geom_hash = Some(checkpoint::geometry_sha256(&last.molecule));
        final_export_mol = Some(last.molecule.clone());
    }
    let scf = ScfSummary {
        converged: scan_res.converged,
        iterations: scan_res.points.len(),
        total_energy_hartree: final_energy,
        electronic_energy_hartree: 0.0,
        nuclear_repulsion_hartree: 0.0,
        homo_hartree: None,
        lumo_hartree: None,
        diagnostics: calchem_model::ScfDiagnostics {
            iterations: scan_res.points.len(),
            energy_history: Vec::new(),
            rms_density_history: Vec::new(),
            diis_error_history: Vec::new(),
            gpu_kernel_invocations: scan_res.total_gpu_kernels,
            gpu_fallback_invocations: scan_res.total_gpu_fallbacks,
            diis_disk_backed: false,
            rij_metric_truncated_modes: 0,
            jfit_basis: opts.jfit_basis,
            lindep_dropped_modes: 0,
        },
    };
    let settings = serde_json::json!({
        "unit": scan_res.unit,
        "barrier_kcal_mol": scan_res.barrier_kcal_mol,
        "n_points": scan_res.points.len(),
        "points": scan_res.points.iter().map(|p| serde_json::json!({
            "index": p.index,
            "target": p.target_value,
            "actual": p.actual_value,
            "energy_hartree": p.energy_hartree,
            "rel_energy_kcal_mol": p.rel_energy_kcal_mol,
            "max_proj_force": p.max_proj_force,
            "opt_steps": p.opt_steps,
            "converged": p.converged,
        })).collect::<Vec<_>>(),
        "traj_xyz_path": cli.traj_out,
    });
    Ok(ExtTaskOutcome {
        scf,
        scf_time: Duration::ZERO,
        task_converged: scan_res.converged,
        final_energy,
        e_disp: None,
        e_gcp: None,
        final_geom_hash,
        final_export_mol,
        total_gpu_kernels_override: Some(scan_res.total_gpu_kernels),
        total_gpu_fallbacks_override: Some(scan_res.total_gpu_fallbacks),
        fchk_payload: None,
        settings,
    })
}

pub(crate) fn run_aimd_task(
    cli: &CliArgs,
    mol: &Molecule,
    opts: &ScfOptions,
    reference: Reference,
    grid_level: GridLevel,
    point_charges: &[calchem_model::PointCharge],
) -> Result<ExtTaskOutcome, String> {
    let mut md_scf_opts = opts.clone();
    if !cli.conv_energy_set {
        md_scf_opts.conv_energy = md_scf_opts.conv_energy.min(1e-9);
    }
    if !cli.conv_density_set {
        md_scf_opts.conv_density = md_scf_opts.conv_density.min(1e-8);
    }
    let aimd_opts = calchem_opt::AimdOptions {
        steps: cli.md_steps,
        dt_fs: cli.md_dt_fs,
        ensemble: cli.md_ensemble,
        temperature_k: cli.md_temp_k,
        thermostat_tau_fs: cli.md_tau_fs,
        seed: cli.md_seed,
        traj_xyz_path: cli.traj_out.clone(),
        reference,
        grid_level,
        scf_options: md_scf_opts,
        point_charges: point_charges.to_vec(),
    };
    let md_res = calchem_opt::run_aimd(mol, &cli.basis, &aimd_opts).map_err(|e| e.to_string())?;
    let final_energy = md_res.final_total_energy_hartree;
    let final_geom_hash = Some(checkpoint::geometry_sha256(&md_res.final_molecule));
    let scf = ScfSummary {
        converged: true,
        iterations: md_res.steps_completed,
        total_energy_hartree: final_energy,
        electronic_energy_hartree: 0.0,
        nuclear_repulsion_hartree: 0.0,
        homo_hartree: None,
        lumo_hartree: None,
        diagnostics: calchem_model::ScfDiagnostics {
            iterations: md_res.steps_completed,
            energy_history: Vec::new(),
            rms_density_history: Vec::new(),
            diis_error_history: Vec::new(),
            gpu_kernel_invocations: md_res.total_gpu_kernels,
            gpu_fallback_invocations: md_res.total_gpu_fallbacks,
            diis_disk_backed: false,
            rij_metric_truncated_modes: 0,
            jfit_basis: opts.jfit_basis,
            lindep_dropped_modes: 0,
        },
    };
    let settings = serde_json::json!({
        "ensemble": md_res.ensemble,
        "steps_completed": md_res.steps_completed,
        "dt_fs": md_res.dt_fs,
        "target_temperature_k": md_res.target_temperature_k,
        "mean_temperature_k": md_res.mean_temperature_k,
        "initial_total_energy_hartree": md_res.initial_total_energy_hartree,
        "final_total_energy_hartree": md_res.final_total_energy_hartree,
        "max_abs_drift_hartree": md_res.max_abs_drift_hartree,
        "traj_xyz_path": cli.traj_out,
        "history": md_res.history,
    });
    Ok(ExtTaskOutcome {
        scf,
        scf_time: Duration::ZERO,
        task_converged: true,
        final_energy,
        e_disp: None,
        e_gcp: None,
        final_geom_hash,
        final_export_mol: Some(md_res.final_molecule),
        total_gpu_kernels_override: Some(md_res.total_gpu_kernels),
        total_gpu_fallbacks_override: Some(md_res.total_gpu_fallbacks),
        fchk_payload: None,
        settings,
    })
}

pub(crate) fn run_epr_task(
    cli: &CliArgs,
    mol: &Molecule,
    basis: &BasisSet,
    opts: &ScfOptions,
    xc: XcFunctional,
    grid_level: GridLevel,
    correction: Option<&EmpiricalCorrection>,
) -> Result<ExtTaskOutcome, String> {
    if mol.multiplicity < 2 {
        return Err(format!(
            "--task epr requires an open-shell molecule (multiplicity >= 2); got multiplicity = {} (tip: pass --mult 2 for a doublet radical)",
            mol.multiplicity
        ));
    }
    let vib_method = match cli.method {
        Method::Uks | Method::Rks => calchem_vib::VibMethod::Uks(xc),
        Method::Uhf | Method::Rhf => calchem_vib::VibMethod::Uhf,
        _ => return Err("--task epr supports open-shell UHF/UKS only".into()),
    };
    eprintln!(
        "[epr] starting EPR g-tensor & hyperfine A-tensor ({} atoms, mult={}, {} AO, gpu={})...",
        mol.atoms.len(),
        mol.multiplicity,
        basis.n_ao,
        opts.use_gpu
    );
    let e_res = calchem_vib::compute_epr(mol, basis, vib_method, opts, grid_level)
        .map_err(|e| e.to_string())?;
    let final_energy = e_res.scf_summary.total_energy_hartree;
    let (e_disp, e_gcp, _) = eval_empirical_breakdown(correction, mol)?;
    let settings = serde_json::json!({
        "method": e_res.epr.method,
        "basis": e_res.epr.basis,
        "relativistic": opts.relativistic.as_str(),
        "multiplicity": e_res.epr.multiplicity,
        "spin_s": e_res.epr.spin_s,
        "s_squared": e_res.epr.s_squared,
        "g_tensor": e_res.epr.g_tensor,
        "hyperfine_couplings": e_res.epr.hyperfine_couplings,
        "cpks_iterations": e_res.epr.cpks_iterations,
        "cpks_max_residual_inf": e_res.epr.cpks_max_residual_inf,
        "gpu_kernel_invocations": e_res.gpu_kernel_invocations,
        "gpu_fallback_invocations": e_res.gpu_fallback_invocations,
    });
    Ok(ExtTaskOutcome {
        scf: e_res.scf_summary,
        scf_time: Duration::ZERO,
        task_converged: true,
        final_energy,
        e_disp,
        e_gcp,
        final_geom_hash: None,
        final_export_mol: None,
        total_gpu_kernels_override: Some(e_res.gpu_kernel_invocations),
        total_gpu_fallbacks_override: Some(e_res.gpu_fallback_invocations),
        fchk_payload: None,
        settings,
    })
}

pub(crate) fn run_conformers_task(
    cli: &CliArgs,
    mol: &Molecule,
    opts: &ScfOptions,
    reference: Reference,
    grid_level: GridLevel,
) -> Result<ExtTaskOutcome, String> {
    if cli.basis_file.is_some() {
        return Err("--task conformers currently requires a built-in --basis name".into());
    }
    let mut opt_opts = cli.optimizer.clone();
    opt_opts.max_steps = cli.opt_max_cycles;
    opt_opts.dispersion = cli.dispersion.clone();
    opt_opts.gcp = cli.is_r2scan3c;
    let conf_opts = calchem_opt::ConformerOptions {
        max_conformers: cli.max_conformers,
        ewin_kcal: cli.ewin_kcal,
        rmsd_thresh_ang: cli.rmsd_thresh_ang,
        temp_k: cli.temp_k,
        reference,
        grid_level,
        scf_options: opts.clone(),
        opt_options: opt_opts,
        out_xyz_path: cli.conformers_xyz.clone(),
    };
    let c_res = calchem_opt::run_conformer_search(mol, &cli.basis, &conf_opts)
        .map_err(|e| e.to_string())?;
    let final_energy = c_res.lowest_energy_hartree;
    let scf = ScfSummary {
        converged: true,
        iterations: c_res.n_optimized,
        total_energy_hartree: c_res.lowest_energy_hartree,
        electronic_energy_hartree: 0.0,
        nuclear_repulsion_hartree: 0.0,
        homo_hartree: None,
        lumo_hartree: None,
        diagnostics: calchem_model::ScfDiagnostics {
            iterations: c_res.n_optimized,
            energy_history: Vec::new(),
            rms_density_history: Vec::new(),
            diis_error_history: Vec::new(),
            gpu_kernel_invocations: c_res.gpu_kernel_invocations,
            gpu_fallback_invocations: c_res.gpu_fallback_invocations,
            diis_disk_backed: false,
            rij_metric_truncated_modes: 0,
            jfit_basis: opts.jfit_basis,
            lindep_dropped_modes: 0,
        },
    };
    let settings = serde_json::to_value(&c_res).map_err(|e| e.to_string())?;
    Ok(ExtTaskOutcome {
        scf,
        scf_time: Duration::ZERO,
        task_converged: true,
        final_energy,
        e_disp: None,
        e_gcp: None,
        final_geom_hash: None,
        final_export_mol: None,
        total_gpu_kernels_override: Some(c_res.gpu_kernel_invocations),
        total_gpu_fallbacks_override: Some(c_res.gpu_fallback_invocations),
        fchk_payload: None,
        settings,
    })
}

pub(crate) fn run_charges_task(
    cli: &CliArgs,
    mol: &Molecule,
    basis: &BasisSet,
    opts: &ScfOptions,
    reference: Reference,
    grid_level: GridLevel,
    correction: Option<&EmpiricalCorrection>,
) -> Result<ExtTaskOutcome, String> {
    let start = Instant::now();
    let point =
        GasPoint::solve(mol, basis, reference, grid_level, opts).map_err(|e| e.to_string())?;
    let scf_time = start.elapsed();
    let scf = point.summary();
    let task_converged = scf.converged;
    let (e_disp, e_gcp, corr_tot) = eval_empirical_breakdown(correction, mol)?;
    let final_energy = point.energy() + corr_tot;

    let p_tot = match &point {
        GasPoint::Restricted(w, _, _) => w.density_alpha.clone(),
        GasPoint::Unrestricted(w, _, _) => w.total_density(),
    };
    let resp_res = calchem_prop::compute_resp_charges(
        mol,
        basis,
        &p_tot,
        &calchem_prop::RespOptions::default(),
    )
    .map_err(|e| e.to_string())?;
    let cm5_res = calchem_prop::compute_hirshfeld_and_cm5(mol, basis, &p_tot, grid_level)
        .map_err(|e| e.to_string())?;

    let fchk_payload = if cli.write_fchk.is_some() {
        Some((
            mol.clone(),
            basis.clone(),
            match point {
                GasPoint::Restricted(w, _, _) => OwnedFchkWfn::Restricted(w),
                GasPoint::Unrestricted(w, _, _) => OwnedFchkWfn::Unrestricted(w),
            },
        ))
    } else {
        None
    };
    let settings = serde_json::json!({
        "resp_charges": resp_res.resp_charges,
        "stage1_resp_charges": resp_res.stage1_charges,
        "mk_esp_charges": resp_res.mk_esp_charges,
        "resp_n_grid_points": resp_res.n_grid_points,
        "esp_rmse_au": resp_res.esp_rmse_au,
        "esp_rrms": resp_res.esp_rrms,
        "resp_charge_sum": resp_res.charge_sum,
        "resp_stage1_iterations": resp_res.stage1_iterations,
        "resp_stage2_iterations": resp_res.stage2_iterations,
        "cm5_charges": cm5_res.cm5_charges,
        "hirshfeld_charges": cm5_res.hirshfeld_charges,
        "cm5_charge_sum": cm5_res.charge_sum,
        "integrated_electrons": cm5_res.integrated_electrons,
    });
    Ok(ExtTaskOutcome {
        scf,
        scf_time,
        task_converged,
        final_energy,
        e_disp,
        e_gcp,
        final_geom_hash: None,
        final_export_mol: None,
        total_gpu_kernels_override: None,
        total_gpu_fallbacks_override: None,
        fchk_payload,
        settings,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_opv_params_task(
    cli: &CliArgs,
    mol: &Molecule,
    basis: &BasisSet,
    opts: &ScfOptions,
    reference: Reference,
    is_dft: bool,
    xc: XcFunctional,
    functional: &str,
    grid_level: GridLevel,
    resolved_solvent_name: Option<String>,
    correction: Option<&EmpiricalCorrection>,
) -> Result<ExtTaskOutcome, String> {
    if cli.basis_file.is_some() {
        return Err("--task opv-params currently requires a built-in --basis name".into());
    }
    let start = Instant::now();
    let mut total_gk = 0usize;
    let mut total_gfb = 0usize;

    let monomer = if let Some(split) = cli.frag_split {
        if split == 0 || split >= mol.atoms.len() {
            return Err(format!(
                "--frag-split {split} must be in 1..{}",
                mol.atoms.len()
            ));
        }
        Molecule::new(mol.atoms[..split].to_vec(), 0, 1)
    } else {
        mol.clone()
    };

    let u_ref = match reference {
        Reference::Rhf => Reference::Uhf,
        Reference::Rks(f) => Reference::Uks(f),
        other => other,
    };
    let mut opt_scf_opts = opts.clone();
    if !cli.conv_energy_set {
        opt_scf_opts.conv_energy = opt_scf_opts.conv_energy.min(1e-9);
    }
    if !cli.conv_density_set {
        opt_scf_opts.conv_density = opt_scf_opts.conv_density.min(1e-8);
    }
    let make_opt_opts = |r: Reference| OptOptions {
        max_steps: cli.opt_max_cycles,
        reference: r,
        grid_level,
        dispersion: cli.dispersion.clone(),
        gcp: cli.is_r2scan3c,
        solvent: resolved_solvent_name.clone(),
        solvent_model: cli.solv_model.clone(),
        cav_radii: cli.cav_radii.clone(),
        scf_options: opt_scf_opts.clone(),
        ..cli.optimizer.clone()
    };

    let opt_0 = calchem_opt::optimize_geometry_with_options(
        &monomer,
        &cli.basis,
        &make_opt_opts(reference),
    )
    .map_err(|e| format!("OPV neutral monomer opt failed: {e}"))?;
    total_gk += opt_0.gpu_kernel_invocations;
    total_gfb += opt_0.gpu_fallback_invocations;
    let final_export_mol = Some(opt_0.molecule.clone());

    let mut mono_cat_init = opt_0.molecule.clone();
    mono_cat_init.charge = monomer.charge + 1;
    mono_cat_init.multiplicity = monomer.multiplicity + 1;
    let opt_p = calchem_opt::optimize_geometry_with_options(
        &mono_cat_init,
        &cli.basis,
        &make_opt_opts(u_ref),
    )
    .map_err(|e| format!("OPV cation monomer opt failed: {e}"))?;
    total_gk += opt_p.gpu_kernel_invocations;
    total_gfb += opt_p.gpu_fallback_invocations;

    let mut mono_ani_init = opt_0.molecule.clone();
    mono_ani_init.charge = monomer.charge - 1;
    mono_ani_init.multiplicity = monomer.multiplicity + 1;
    let opt_m = calchem_opt::optimize_geometry_with_options(
        &mono_ani_init,
        &cli.basis,
        &make_opt_opts(u_ref),
    )
    .map_err(|e| format!("OPV anion monomer opt failed: {e}"))?;
    total_gk += opt_m.gpu_kernel_invocations;
    total_gfb += opt_m.gpu_fallback_invocations;

    let mut eval_sp_e =
        |geom: &Molecule, chg: i32, mult: usize, open_shell: bool| -> Result<f64, String> {
            let mut m = geom.clone();
            m.charge = chg;
            m.multiplicity = mult;
            let bs = BasisSet::from_name(&cli.basis, &m).map_err(|e| e.to_string())?;
            let (_, _, corr) = eval_empirical_breakdown(correction, &m)?;
            let e_elec = if open_shell {
                let w = if is_dft {
                    calchem_scf::uks(&m, &bs, xc, grid_level, &opt_scf_opts)
                        .map_err(|e| e.to_string())?
                } else {
                    calchem_scf::uhf(&m, &bs, &opt_scf_opts).map_err(|e| e.to_string())?
                };
                if !w.converged {
                    return Err("OPV cross single-point (open-shell) did not converge".into());
                }
                total_gk += w.diagnostics.gpu_kernel_invocations;
                total_gfb += w.diagnostics.gpu_fallback_invocations;
                w.total_energy_hartree
            } else {
                let w = if is_dft {
                    calchem_scf::rks(&m, &bs, xc, grid_level, &opt_scf_opts)
                        .map_err(|e| e.to_string())?
                } else {
                    calchem_scf::rhf(&m, &bs, &opt_scf_opts).map_err(|e| e.to_string())?
                };
                if !w.converged {
                    return Err("OPV cross single-point (closed-shell) did not converge".into());
                }
                total_gk += w.diagnostics.gpu_kernel_invocations;
                total_gfb += w.diagnostics.gpu_fallback_invocations;
                w.total_energy_hartree
            };
            Ok(e_elec + corr)
        };

    let e0_q0 = opt_0.energy_hartree;
    let ep_qp = opt_p.energy_hartree;
    let em_qm = opt_m.energy_hartree;
    let ep_q0 = eval_sp_e(
        &opt_0.molecule,
        monomer.charge + 1,
        monomer.multiplicity + 1,
        true,
    )?;
    let e0_qp = eval_sp_e(&opt_p.molecule, monomer.charge, monomer.multiplicity, false)?;
    let em_q0 = eval_sp_e(
        &opt_0.molecule,
        monomer.charge - 1,
        monomer.multiplicity + 1,
        true,
    )?;
    let e0_qm = eval_sp_e(&opt_m.molecule, monomer.charge, monomer.multiplicity, false)?;

    const HARTREE_TO_EV: f64 = 27.211_386_245_988;
    let lambda_h_ev = ((ep_q0 - ep_qp) + (e0_qp - e0_q0)) * HARTREE_TO_EV;
    let lambda_e_ev = ((em_q0 - em_qm) + (e0_qm - e0_q0)) * HARTREE_TO_EV;

    let coupling_res = if let Some(split) = cli.frag_split {
        let c_opts = calchem_prop::CouplingOptions {
            frag_split: split,
            charge_a: 0,
            charge_b: mol.charge,
            basis_name: cli.basis.clone(),
            xc: is_dft.then_some(xc),
            grid_level,
            scf_options: opts.clone(),
            counterpoise: cli.counterpoise,
        };
        let c_res = calchem_prop::compute_dimer_electronic_coupling(mol, &c_opts)
            .map_err(|e| format!("OPV dimer electronic coupling failed: {e}"))?;
        total_gk += c_res.gpu_kernel_invocations;
        total_gfb += c_res.gpu_fallback_invocations;
        Some(c_res)
    } else {
        None
    };

    let point_in =
        GasPoint::solve(mol, basis, reference, grid_level, opts).map_err(|e| e.to_string())?;
    let scf_in = point_in.summary();
    total_gk += scf_in.diagnostics.gpu_kernel_invocations;
    total_gfb += scf_in.diagnostics.gpu_fallback_invocations;
    let p_tot = match &point_in {
        GasPoint::Restricted(w, _, _) => w.density_alpha.clone(),
        GasPoint::Unrestricted(w, _, _) => w.total_density(),
    };
    let resp_res = calchem_prop::compute_resp_charges(
        mol,
        basis,
        &p_tot,
        &calchem_prop::RespOptions::default(),
    )
    .map_err(|e| e.to_string())?;
    let cm5_res = calchem_prop::compute_hirshfeld_and_cm5(mol, basis, &p_tot, grid_level)
        .map_err(|e| e.to_string())?;

    let scf_time = start.elapsed();
    let task_converged = opt_0.converged && opt_p.converged && opt_m.converged && scf_in.converged;
    let (e_disp, e_gcp, corr_tot) = eval_empirical_breakdown(correction, mol)?;
    let final_energy = point_in.energy() + corr_tot;

    let v_hole_mev = coupling_res.as_ref().map(|c| c.hole_coupling.abs_v_da_mev);
    let v_electron_mev = coupling_res
        .as_ref()
        .map(|c| c.electron_coupling.abs_v_da_mev);
    let method_str = if is_dft {
        format!("RKS/{}", functional.to_ascii_uppercase())
    } else {
        "RHF".to_string()
    };

    let opv_doc = serde_json::json!({
        "schema": "opv.qc_couplings.v1",
        "geometry_sha256": checkpoint::geometry_sha256(mol),
        "method": method_str,
        "basis": cli.basis,
        "n_atoms": mol.atoms.len(),
        "frag_split": cli.frag_split,
        "lambda_h": lambda_h_ev,
        "lambda_e": lambda_e_ev,
        "lambda_h_ev": lambda_h_ev,
        "lambda_e_ev": lambda_e_ev,
        "v_hole_mev": v_hole_mev,
        "v_electron_mev": v_electron_mev,
        "resp_charges": resp_res.resp_charges,
        "cm5_charges": cm5_res.cm5_charges,
        "hirshfeld_charges": cm5_res.hirshfeld_charges,
        "resp_charge_sum": resp_res.charge_sum,
        "cm5_charge_sum": cm5_res.charge_sum,
        "esp_rmse_au": resp_res.esp_rmse_au,
        "esp_rrms": resp_res.esp_rrms,
        "four_point_energies_hartree": {
            "e0_q0": e0_q0,
            "ep_qp": ep_qp,
            "em_qm": em_qm,
            "ep_q0": ep_q0,
            "e0_qp": e0_qp,
            "em_q0": em_q0,
            "e0_qm": e0_qm,
        },
        "dimer_coupling": coupling_res,
        "gpu_kernel_invocations": total_gk,
        "gpu_fallback_invocations": total_gfb,
    });

    if let Some(ref opv_path) = cli.opv_out {
        let payload = serde_json::to_string_pretty(&opv_doc).map_err(|e| e.to_string())?;
        std::fs::write(opv_path, payload)
            .map_err(|e| format!("Failed to write opv.qc_couplings.v1 JSON '{opv_path}': {e}"))?;
    }
    let fchk_payload = if cli.write_fchk.is_some() {
        Some((
            mol.clone(),
            basis.clone(),
            match point_in {
                GasPoint::Restricted(w, _, _) => OwnedFchkWfn::Restricted(w),
                GasPoint::Unrestricted(w, _, _) => OwnedFchkWfn::Unrestricted(w),
            },
        ))
    } else {
        None
    };

    Ok(ExtTaskOutcome {
        scf: scf_in,
        scf_time,
        task_converged,
        final_energy,
        e_disp,
        e_gcp,
        final_geom_hash: None,
        final_export_mol,
        total_gpu_kernels_override: Some(total_gk),
        total_gpu_fallbacks_override: Some(total_gfb),
        fchk_payload,
        settings: opv_doc,
    })
}

pub(crate) fn run_vibronic(cli: &CliArgs) -> Result<(), String> {
    let init_path = cli
        .state_init
        .as_deref()
        .ok_or_else(|| "Missing --state-init".to_string())?;
    let final_path = cli
        .state_final
        .as_deref()
        .ok_or_else(|| "Missing --state-final".to_string())?;
    let init_str = std::fs::read_to_string(init_path)
        .map_err(|e| format!("Failed to read --state-init '{init_path}': {e}"))?;
    let final_str = std::fs::read_to_string(final_path)
        .map_err(|e| format!("Failed to read --state-final '{final_path}': {e}"))?;
    let initial: calchem_prop::vibronic::HarmonicState =
        serde_json::from_str(strip_utf8_bom(&init_str))
            .map_err(|e| format!("Failed to parse --state-init '{init_path}': {e}"))?;
    let final_state: calchem_prop::vibronic::HarmonicState =
        serde_json::from_str(strip_utf8_bom(&final_str))
            .map_err(|e| format!("Failed to parse --state-final '{final_path}': {e}"))?;
    let soc_cm1 = if let Some(ref sp) = cli.soc_json {
        let s = std::fs::read_to_string(sp)
            .map_err(|e| format!("Failed to read --soc-json '{sp}': {e}"))?;
        let val: serde_json::Value = serde_json::from_str(strip_utf8_bom(&s))
            .map_err(|e| format!("Failed to parse --soc-json '{sp}': {e}"))?;
        if let Some(x) = val.as_f64() {
            Some(x)
        } else {
            val.get("soc_cm1")
                .or_else(|| val.get("soc"))
                .and_then(|v| v.as_f64())
                .map(Some)
                .ok_or_else(|| "Missing numeric 'soc_cm1' or 'soc' in --soc-json".to_string())?
        }
    } else {
        None
    };
    let kind = cli
        .vibronic_kind
        .unwrap_or(calchem_prop::vibronic::VibronicKind::Fluorescence);
    let vopts = calchem_prop::vibronic::VibronicOptions {
        kind,
        temperature_k: cli.temp_k,
        soc_cm1,
        ..Default::default()
    };
    let res = calchem_prop::vibronic::compute_vibronic_spectrum(&initial, &final_state, &vopts);
    if let Some(ref csv_path) = cli.spectrum_csv {
        let mut csv = String::from("energy_ev,wavelength_nm,intensity\n");
        for (&e_ev, &inten) in res.energies_ev.iter().zip(res.intensities.iter()) {
            let wl = if e_ev > 1e-9 {
                1_239.841_984 / e_ev
            } else {
                0.0
            };
            csv.push_str(&format!("{e_ev:.8},{wl:.4},{inten:.10e}\n"));
        }
        std::fs::write(csv_path, csv)
            .map_err(|e| format!("Failed to write --spectrum-csv '{csv_path}': {e}"))?;
    }
    if cli.json || cli.out_path.is_some() {
        let payload = serde_json::json!({
            "status": "converged",
            "task": "vibronic",
            "kind": res.kind,
            "temperature_k": res.temperature_k,
            "adiabatic_energy_ev": res.adiabatic_energy_ev,
            "zpe_initial_ev": res.zpe_initial_ev,
            "zpe_final_ev": res.zpe_final_ev,
            "e00_ev": res.e00_ev,
            "e00_cm1": res.e00_cm1,
            "e00_nm": res.e00_nm,
            "peak_energy_ev": res.peak_energy_ev,
            "peak_nm": res.peak_nm,
            "radiative_rate_s1": res.radiative_rate_s1,
            "radiative_lifetime_ns": res.radiative_lifetime_ns,
            "isc_rate_s1": res.isc_rate_s1,
            "risc_rate_s1": res.risc_rate_s1,
            "fc_sum_rule_integral": res.duschinsky.fc_sum_rule_integral,
            "reorganization_energy_ev": res.duschinsky.reorganization_energy_ev,
            "huang_rhys": res.duschinsky.huang_rhys,
            "energies_ev": res.energies_ev,
            "intensities": res.intensities,
            "spectrum_csv": cli.spectrum_csv,
        });
        let text = serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?;
        if let Some(ref out) = cli.out_path {
            std::fs::write(out, format!("{text}\n"))
                .map_err(|e| format!("Failed to write '{out}': {e}"))?;
        }
        if cli.json {
            println!("{text}");
        }
    } else {
        println!(
            "Vibronic ({:?}) T={:.2} K | E_00={:.6} eV ({:.2} nm) | Peak={:.6} eV ({:.2} nm) | SumRule={:.8}",
            res.kind,
            res.temperature_k,
            res.e00_ev,
            res.e00_nm,
            res.peak_energy_ev,
            res.peak_nm,
            res.duschinsky.fc_sum_rule_integral
        );
        if let (Some(kr), Some(tau_ns)) = (res.radiative_rate_s1, res.radiative_lifetime_ns) {
            println!("k_r = {kr:.4e} s^-1 | tau_r = {tau_ns:.4} ns");
        }
        if let (Some(k_isc), Some(k_risc)) = (res.isc_rate_s1, res.risc_rate_s1) {
            println!("k_ISC = {k_isc:.4e} s^-1 | k_RISC = {k_risc:.4e} s^-1");
        }
    }
    Ok(())
}

pub(crate) fn run_crystal_embed_cli(cli: &CliArgs) -> Result<(), String> {
    let t_start = Instant::now();
    let cif_path = cli.cif_path.as_deref().ok_or("Missing --cif path")?;
    let cif =
        calchem_solv::crystal_embed::load_cif(Path::new(cif_path)).map_err(|e| e.to_string())?;
    let charge = cli.charge_override.unwrap_or(0);
    let mult = cli.mult_override.unwrap_or(1);
    let cluster = calchem_solv::crystal_embed::build_crystal_cluster(
        &cif,
        cli.crystal_radius_ang,
        charge,
        mult,
    )
    .map_err(|e| e.to_string())?;
    let mol = &cluster.central_mol;
    let basis = if let Some(ref bf) = cli.basis_file {
        BasisSet::from_external_file(Path::new(bf), mol)
            .map_err(|e| e.to_string())?
            .0
    } else {
        BasisSet::from_name(&cli.basis, mol).map_err(|e| e.to_string())?
    };
    let xc_opt = match cli.method {
        Method::Rhf | Method::Uhf => None,
        Method::Rks | Method::Uks => Some(if cli.is_r2scan3c {
            XcFunctional::R2scan
        } else {
            XcFunctional::from_name(&cli.xc).map_err(|e| e.to_string())?
        }),
        _ => return Err("--task crystal-embed supports RHF/UHF/RKS/UKS only".into()),
    };
    let grid_level = parse_grid_level(&cli.grid)?;
    let scf_opts = ScfOptions {
        max_iter: cli.max_iter,
        conv_energy: cli.conv_energy.min(1e-9),
        conv_density: cli.conv_density.min(1e-8),
        use_diis: true,
        diis_max_vecs: cli.diis_max_vecs,
        level_shift: 0.0,
        damping: 0.0,
        direct: cli.direct,
        density_fitting: cli.rij,
        use_gpu: cli.gpu,
        diis_disk: false,
        diis_dir: None,
        jfit_basis: cli.jfit_basis,
        spherical: cli.spherical,
        use_cosx: cli.cosx,
        use_df_jk: cli.df_scf,
        jk_aux_basis: cli.jk_aux_basis.clone(),
        cosx_grid: cli.cosx_grid,
        lindep_thresh: cli.lindep_thresh,
        relativistic: cli.relativistic,
    };
    let embed_opts = calchem_solv::crystal_embed::CrystalEmbedOptions {
        radius_ang: cli.crystal_radius_ang,
        charge_model: cli.embed_charge,
        max_iter: cli.embed_max_iter,
        damping: cli.embed_damping,
        dq_tol: 1e-4,
        de_tol: 1e-7,
        grid_level,
        write_pc_path: cli.write_pc_path.clone(),
    };
    let res = calchem_solv::crystal_embed::run_crystal_embed(
        &cif,
        &cluster,
        &basis,
        xc_opt,
        &scf_opts,
        &embed_opts,
    )
    .map_err(|e| e.to_string())?;
    let elapsed_s = t_start.elapsed().as_secs_f64();
    let payload = serde_json::json!({
        "status": if res.converged { "converged" } else { "not_converged" },
        "converged": res.converged,
        "task": "crystal-embed",
        "cif_path": cif_path,
        "energy_hartree": res.crystal_energy_hartree,
        "gas_energy_hartree": res.gas_energy_hartree,
        "polarization_stabilization_hartree": res.polarization_stabilization_hartree,
        "polarization_stabilization_kcal_mol": res.polarization_stabilization_kcal_mol,
        "homo_gas_ev": res.homo_gas_ev,
        "lumo_gas_ev": res.lumo_gas_ev,
        "gap_gas_ev": res.gap_gas_ev,
        "homo_crystal_ev": res.homo_crystal_ev,
        "lumo_crystal_ev": res.lumo_crystal_ev,
        "gap_crystal_ev": res.gap_crystal_ev,
        "homo_shift_ev": res.homo_shift_ev,
        "lumo_shift_ev": res.lumo_shift_ev,
        "iterations": res.iterations,
        "charge_model": res.charge_model,
        "space_group": res.space_group,
        "cell_params": res.cell_params,
        "cell_volume_ang3": res.cell_volume_ang3,
        "n_qm_atoms": res.n_qm_atoms,
        "n_unit_cell_atoms": res.n_unit_cell_atoms,
        "n_unit_cell_molecules": res.n_unit_cell_molecules,
        "n_env_molecules": res.n_env_molecules,
        "n_point_charges": res.n_point_charges,
        "crystal_radius_ang": res.crystal_radius_ang,
        "supercell_total_charge": res.supercell_total_charge,
        "final_charges": res.final_charges,
        "trace": res.trace,
        "gpu_kernel_invocations": res.gpu_kernel_invocations,
        "gpu_fallback_invocations": res.gpu_fallback_invocations,
        "relativistic": scf_opts.relativistic.as_str(),
        "wall_time_s": elapsed_s,
    });
    let out_str = if cli.json {
        serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?
    } else {
        format!(
            "MOL-CRYSTAL-QMMM | converged={} iters={} env_mols={} pcs={} E_gas={:.10} Ha E_crys={:.10} Ha dE_pol={:.4} kcal/mol HOMO_shift={:+.4} eV LUMO_shift={:+.4} eV wall={:.2}s",
            res.converged,
            res.iterations,
            res.n_env_molecules,
            res.n_point_charges,
            res.gas_energy_hartree,
            res.crystal_energy_hartree,
            res.polarization_stabilization_kcal_mol,
            res.homo_shift_ev,
            res.lumo_shift_ev,
            elapsed_s
        )
    };
    if let Some(ref op) = cli.out_path {
        std::fs::write(op, &out_str).map_err(|e| e.to_string())?;
    } else {
        println!("{out_str}");
    }
    if !res.converged {
        return Err("MOL-CRYSTAL-QMMM did not converge".into());
    }
    Ok(())
}

pub(crate) fn run_mecp_task(
    cli: &CliArgs,
    mol: &Molecule,
    opts: &ScfOptions,
    reference: Reference,
    grid_level: GridLevel,
    solv: Option<(calchem_solv::SolventModel, calchem_solv::Solvent)>,
) -> Result<ExtTaskOutcome, String> {
    let is_cas = cli.method == Method::Casscf;
    let default_spec = if is_cas { "0,1" } else { "s1,t1" };
    let spec = cli.mecp_states.as_deref().unwrap_or(default_spec);
    let states = calchem_opt::MecpStates::parse(spec, is_cas).map_err(|e| e.to_string())?;
    let mut mecp_scf_opts = opts.clone();
    if !cli.conv_energy_set {
        mecp_scf_opts.conv_energy = mecp_scf_opts.conv_energy.min(1e-11);
    }
    if !cli.conv_density_set {
        mecp_scf_opts.conv_density = mecp_scf_opts.conv_density.min(1e-9);
    }
    let solvation = solv.map(|(model, solvent)| {
        let s_opts = build_solvation_options(model, solvent, cli.cav_radii.as_deref());
        let mode = if cli.solv_neq {
            calchem_solv::SolvationResponseMode::NonEquilibrium
        } else {
            calchem_solv::SolvationResponseMode::Equilibrium
        };
        (s_opts, mode)
    });
    let casscf_options = if is_cas {
        let ne = cli.cas_electrons.ok_or("Missing --cas-electrons for CASSCF MECP")?;
        let no = cli.cas_orbitals.ok_or("Missing --cas-orbitals for CASSCF MECP")?;
        let n_st = match states {
            calchem_opt::MecpStates::CasscfCi { root1, root2 } => {
                cli.sa_states.max(root1 + 1).max(root2 + 1)
            }
            _ => cli.sa_states,
        };
        Some(calchem_scf::CasscfOptions {
            n_act_elec: ne,
            n_act_orb: no,
            multiplicity: mol.multiplicity,
            n_states: n_st,
            active_indices: cli.cas_active_indices.clone(),
            use_ri: cli.rij,
            use_gpu: opts.use_gpu,
            max_iter: cli.max_iter.min(150),
            conv_energy: if cli.conv_energy_set { cli.conv_energy } else { 1e-10 },
            conv_grad: if cli.conv_density_set { cli.conv_density } else { 1e-7 },
            spin_penalty: 1.5,
            heartbeat: false,
        })
    } else {
        None
    };
    let resume_checkpoint = if let Some(ref rpath) = cli.resume {
        let txt = std::fs::read_to_string(rpath)
            .map_err(|e| format!("Failed to read MECP resume checkpoint '{rpath}': {e}"))?;
        let cp: calchem_opt::MecpCheckpoint = serde_json::from_str(&txt)
            .map_err(|e| format!("Invalid MECP resume checkpoint '{rpath}': {e}"))?;
        Some(cp)
    } else {
        None
    };
    let mecp_opts = calchem_opt::MecpOptions {
        states,
        max_steps: cli.opt_max_cycles,
        gap_tol: cli.mecp_gap_tol,
        max_g_perp: cli.mecp_max_gperp,
        alpha: cli.mecp_alpha,
        max_step_bohr: cli.optimizer.max_step_bohr,
        scf_options: mecp_scf_opts,
        reference,
        grid_level,
        td_tda: cli.tda,
        td_nstates: cli.nstates,
        td_conv_tol: 1e-7,
        solvation,
        casscf_options,
        compute_soc: cli.soc || (!is_cas && spec.to_ascii_lowercase().contains("s1") && spec.to_ascii_lowercase().contains("t1")),
        checkpoint_path: cli.checkpoint.clone(),
        resume_checkpoint,
        heartbeat: true,
    };
    let t0 = Instant::now();
    let res = calchem_opt::optimize_mecp(mol, &cli.basis, &mecp_opts).map_err(|e| e.to_string())?;
    let elapsed = t0.elapsed();
    let final_geom_hash = Some(checkpoint::geometry_sha256(&res.molecule));
    let scf = ScfSummary {
        converged: res.converged,
        iterations: res.steps,
        total_energy_hartree: res.e1_hartree,
        electronic_energy_hartree: 0.0,
        nuclear_repulsion_hartree: 0.0,
        homo_hartree: None,
        lumo_hartree: None,
        diagnostics: calchem_model::ScfDiagnostics {
            iterations: res.steps,
            energy_history: Vec::new(),
            rms_density_history: Vec::new(),
            diis_error_history: Vec::new(),
            gpu_kernel_invocations: res.gpu_kernel_invocations,
            gpu_fallback_invocations: res.gpu_fallback_invocations,
            diis_disk_backed: false,
            rij_metric_truncated_modes: 0,
            jfit_basis: opts.jfit_basis,
            lindep_dropped_modes: 0,
        },
    };
    let settings = serde_json::json!({
        "mecp_states": spec,
        "mecp_converged": res.converged,
        "mecp_steps": res.steps,
        "e1_hartree": res.e1_hartree,
        "e2_hartree": res.e2_hartree,
        "gap_eh": res.gap_eh,
        "gap_ev": res.gap_ev,
        "g_perp_max": res.g_perp_max,
        "g_perp_norm": res.g_perp_norm,
        "g_eff_norm": res.g_eff_norm,
        "grad_angle_deg": res.grad_angle_deg,
        "crossing_type": res.crossing_type,
        "soc_cm1": res.soc_cm1,
        "history": res.history,
        "gpu_kernel_invocations": res.gpu_kernel_invocations,
        "gpu_fallback_invocations": res.gpu_fallback_invocations,
    });
    Ok(ExtTaskOutcome {
        scf,
        scf_time: elapsed,
        task_converged: res.converged,
        final_energy: res.e1_hartree,
        e_disp: None,
        e_gcp: None,
        final_geom_hash,
        final_export_mol: Some(res.molecule),
        total_gpu_kernels_override: Some(res.gpu_kernel_invocations),
        total_gpu_fallbacks_override: Some(res.gpu_fallback_invocations),
        fchk_payload: None,
        settings,
    })
}
