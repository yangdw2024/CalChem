mod args;
mod checkpoint;
mod qcschema;
mod tasks_ext;
mod tasks_m4;
mod ux;

pub(crate) use args::*;
use calchem_basis::BasisSet;
use calchem_dft::{EmpiricalCorrection, GridLevel, XcFunctional};
use calchem_model::{Molecule, ScfOptions, ScfSummary};
use calchem_opt::{GasPoint, Reference};
use calchem_tddft::SpinManifold;
use std::path::Path;
use std::time::Instant;
use tasks_ext::{
    auto_promote_open_shell_method, build_solvation_options, run_aimd_task, run_charges_task,
    run_conformers_task, run_crystal_embed_cli, run_epr_task, run_mecp_task, run_opv_params_task,
    run_scan_task, run_vibronic, OwnedFchkWfn,
};
use ux::{
    emit_output, init_examples, molecule_to_xyz_atoms, prepare_demo_args, print_presets,
    run_doctor, write_xyz_atoms_atomic, ExcitedStateJson, JsonReport, TimingBreakdown, UnitsJson,
};

fn run_with_args(raw_args: &[String]) -> Result<(), String> {
    let mut cli = parse_args_from(raw_args)?;
    if cli
        .out_path
        .as_deref()
        .is_some_and(|out| Path::new(out) == Path::new(&cli.input_path))
    {
        return Err("--out path must be separate from input file".into());
    }
    if let Some(ref xyz_p) = cli.write_xyz {
        let xp = Path::new(xyz_p);
        if xp == Path::new(&cli.input_path)
            || cli.out_path.as_deref().is_some_and(|out| xp == Path::new(out))
        {
            return Err("--write-xyz path must be separate from input and --out files".into());
        }
    }
    if let Some(ref fchk_p) = cli.write_fchk {
        let fp = Path::new(fchk_p);
        if fp == Path::new(&cli.input_path)
            || cli.out_path.as_deref().is_some_and(|out| fp == Path::new(out))
        {
            return Err("--write-fchk path must be separate from input and --out files".into());
        }
    }
    if cli.resume.is_some()
        && !matches!(
            cli.task,
            Task::Opt
                | Task::Energy
                | Task::Gradient
                | Task::TdDft
                | Task::Adc2
                | Task::Polar
                | Task::Nmr
                | Task::Neb
                | Task::NebTs
                | Task::Mecp
        )
    {
        return Err("--resume requires --task opt, energy, grad, tddft, polar, nmr, neb, or mecp".into());
    }
    if cli.checkpoint.is_some()
        && !matches!(
            cli.task,
            Task::Opt
                | Task::Freq
                | Task::Energy
                | Task::Gradient
                | Task::TdDft
                | Task::Adc2
                | Task::Polar
                | Task::Nmr
                | Task::Neb
                | Task::NebTs
                | Task::Mecp
        )
    {
        return Err(
            "--checkpoint requires --task opt, freq, energy, grad, tddft, polar, nmr, neb, or mecp"
                .into(),
        );
    }
    if let Some(n) = cli.threads {
        let _ = rayon::ThreadPoolBuilder::new().num_threads(n).build_global();
    }
    if cli.task == Task::Vibronic {
        return run_vibronic(&cli);
    }
    if cli.task == Task::CrystalEmbed {
        return run_crystal_embed_cli(&cli);
    }
    if cli.task == Task::Pbc {
        return tasks_m4::run_pbc_cli(&cli);
    }
    let t_total_start = Instant::now();

    let t0 = Instant::now();
    let mut mol = load_molecule_with_frame(&cli.input_path, cli.frame)?;
    if let Some(c) = cli.charge_override {
        mol.charge = c;
    }
    if let Some(m) = cli.mult_override {
        mol.multiplicity = m;
    }
    auto_promote_open_shell_method(&mut cli, &mol);
    let initial_geom_hash = checkpoint::geometry_sha256(&mol);
    let mut final_geom_hash = initial_geom_hash.clone();
    let mut final_export_mol: Option<Molecule> = None;
    let t_parse = t0.elapsed();

    let point_charges: Vec<calchem_model::PointCharge> =
        if let Some(ref pc_path) = cli.point_charges_path {
            let pcs = calchem_solv::qmmm::load_point_charges(
                Path::new(pc_path),
                cli.point_charge_units,
            )
            .map_err(|e| e.to_string())?;
            calchem_int::validate_point_charges(&mol, &pcs).map_err(|e| e.to_string())?;
            eprintln!(
                "Loaded {} external MM point charge(s) from {} ({:?})",
                pcs.len(),
                pc_path,
                cli.point_charge_units
            );
            pcs
        } else {
            Vec::new()
        };

    let t1 = Instant::now();
    let basis = if let Some(ref bf) = cli.basis_file {
        let (bs, _prefers_sph) =
            BasisSet::from_external_file(Path::new(bf), &mol).map_err(|e| e.to_string())?;
        bs
    } else {
        BasisSet::from_name(&cli.basis, &mol).map_err(|e| e.to_string())?
    };
    let custom_aux = if let Some(ref af) = cli.aux_basis_file {
        Some(
            calchem_int::density_fitting::AuxiliaryBasisSet::from_external_file(
                Path::new(af),
                &mol,
            )
            .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };
    let t_basis = t1.elapsed();

    if cli.relativistic.is_two_component() {
        return tasks_m4::run_ghf_x2c_cli(&cli, &mol, &basis);
    }

    let opts = ScfOptions {
        max_iter: cli.max_iter,
        conv_energy: cli.conv_energy,
        conv_density: cli.conv_density,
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

    let threads = rayon::current_num_threads();
    let preset_tag = cli
        .preset
        .map_or_else(String::new, |p| format!(" preset={}", p.as_str()));
    eprintln!(
        "CalChem | task={:?}{} file={} atoms={} charge={} mult={} method={:?} xc={} basis={} n_ao={} n_shells={} threads={}",
        cli.task,
        preset_tag,
        cli.input_path,
        mol.atoms.len(),
        mol.charge,
        mol.multiplicity,
        cli.method,
        cli.xc,
        cli.basis,
        basis.n_ao,
        basis.shells.len(),
        threads
    );

    let xc = if cli.is_r2scan3c {
        XcFunctional::R2scan
    } else {
        XcFunctional::from_name(&cli.xc).map_err(|e| e.to_string())?
    };
    let grid_level = parse_grid_level(&cli.grid)?;
    if cli.rij && cli.basis.trim().eq_ignore_ascii_case("sto-3g") {
        eprintln!(
            "Warning: --rij with minimal basis 'sto-3g' can exhibit >1 kcal/mol Coulomb fitting error; prefer --direct without --rij for minimal bases."
        );
    }
    if matches!(cli.method, Method::Rks | Method::Uks) && grid_level == GridLevel::Coarse {
        eprintln!(
            "Warning: --grid coarse is intended for quick screening only; use --grid fine or --grid ultrafine for production energies and gradients."
        );
    }

    let is_cas = matches!(cli.method, Method::Casscf | Method::Nevpt2);
    let is_nevpt2 = cli.method == Method::Nevpt2;
    if is_cas {
        let ne = cli
            .cas_electrons
            .ok_or("Missing --cas-electrons for CASSCF/NEVPT2")?;
        let no = cli
            .cas_orbitals
            .ok_or("Missing --cas-orbitals for CASSCF/NEVPT2")?;
        calchem_scf::validate_cas_spin(ne, no, mol.multiplicity).map_err(|e| e.to_string())?;
        let (na_e, nb_e) = basis.validate_uhf_valence(&mol).map_err(|e| e.to_string())?;
        let n_tot_e = na_e + nb_e;
        if n_tot_e < ne || (n_tot_e - ne) % 2 != 0 {
            return Err(format!(
                "Invalid active space CAS({ne},{no}) for molecule with {n_tot_e} electrons (difference must be even and non-negative)"
            ));
        }
    }
    let reference = match cli.method {
        Method::Rhf
        | Method::Rmp2
        | Method::Rccsd
        | Method::RccsdT
        | Method::DlpnoMp2
        | Method::DlpnoCcsd
        | Method::DlpnoCcsdT => Reference::Rhf,
        Method::Uhf | Method::Ump2 | Method::Uccsd | Method::UccsdT => Reference::Uhf,
        Method::Casscf | Method::Nevpt2 => {
            if mol.multiplicity == 1 {
                Reference::Rhf
            } else {
                Reference::Uhf
            }
        }
        Method::Rks => Reference::Rks(xc),
        Method::Uks => Reference::Uks(xc),
    };
    let is_dft = matches!(cli.method, Method::Rks | Method::Uks);
    let is_mp2 = matches!(cli.method, Method::Rmp2 | Method::Ump2);
    let is_ccsd = matches!(
        cli.method,
        Method::Rccsd | Method::RccsdT | Method::Uccsd | Method::UccsdT
    );
    let is_ccsd_triples = matches!(cli.method, Method::RccsdT | Method::UccsdT);
    let is_dlpno = matches!(
        cli.method,
        Method::DlpnoMp2 | Method::DlpnoCcsd | Method::DlpnoCcsdT
    );
    if is_dlpno {
        if cli.task != Task::Energy {
            return Err(format!(
                "Method '{:?}' currently supports single-point energy (--task energy) only",
                cli.method
            ));
        }
        if mol.multiplicity > 1 || mol.nelectron().is_ok_and(|ne| ne % 2 == 1) {
            return Err(format!(
                "DLPNO-MP2 / DLPNO-CCSD / DLPNO-CCSD(T0) currently supports closed-shell singlet references only (got charge={}, mult={})",
                mol.charge, mol.multiplicity
            ));
        }
    }
    let is_dh = is_dft && xc.is_double_hybrid();
    if is_ccsd && cli.task != Task::Energy {
        return Err(format!(
            "Method '{:?}' currently supports single-point energy (--task energy) only; analytic CCSD/CCSD(T) gradients, optimization, frequencies, and TD-DFT are not yet implemented",
            cli.method
        ));
    }
    if is_ccsd && cli.solv_model.is_some() {
        return Err(
            "RI-CCSD / RI-CCSD(T) does not currently support implicit solvation (--solv)".into(),
        );
    }
    if is_mp2 && cli.method == Method::Ump2 && cli.task != Task::Energy {
        return Err("Method 'ump2' currently supports single-point energy (--task energy) only; analytic UMP2 gradients, optimization, and frequencies are not yet implemented".into());
    }
    if is_dh && cli.method == Method::Uks && cli.task != Task::Energy {
        return Err(format!(
            "Open-shell double-hybrid '{}' currently supports single-point energy (--task energy) only",
            xc.canonical_name()
        ));
    }
    if (is_mp2 || is_dh) && !matches!(cli.task, Task::Energy | Task::Gradient | Task::Opt) {
        return Err(format!(
            "Method '{}' / XC '{}' currently supports single-point energy (--task energy) only; gradients, optimization, frequencies, TD-DFT, and coupling are not yet implemented",
            if is_mp2 {
                "ri-mp2"
            } else {
                xc.canonical_name()
            },
            xc.canonical_name()
        ));
    }
    if (is_mp2 || is_dh) && cli.solv_model.is_some() {
        return Err(
            "RI-MP2 and double-hybrid DFT do not currently support implicit solvation (--solv)"
                .into(),
        );
    }
    if cli.scs_mp2 && !is_mp2 {
        return Err("--scs-mp2 requires --method rmp2 or --method ump2".into());
    }
    let functional = if cli.is_r2scan3c {
        "r2scan-3c"
    } else if is_dft {
        xc.canonical_name()
    } else {
        "hf"
    };
    if is_dft && xc == XcFunctional::Wb97xd && cli.dispersion.is_some() {
        return Err(
            "wB97X-D already includes built-in D2 dispersion; do not combine with --disp".into(),
        );
    }
    let correction = if cli.is_r2scan3c || cli.dispersion.is_some() {
        Some(
            EmpiricalCorrection::from_options(
                cli.dispersion.as_deref(),
                functional,
                cli.is_r2scan3c,
            )
            .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };
    let eval_empirical = |m: &Molecule| -> Result<(Option<f64>, Option<f64>, f64), String> {
        if let Some(ref corr) = correction {
            let bd = corr
                .breakdown(&m.atoms, m.charge as f64)
                .map_err(|e| e.to_string())?;
            let d = corr.dispersion.as_ref().map(|_| bd.dispersion_energy);
            let g = corr.gcp.as_ref().map(|_| bd.gcp_energy);
            Ok((d, g, bd.total()))
        } else {
            Ok((None, None, 0.0))
        }
    };
    let solv = match cli.solv_model.as_deref() {
        Some("pcm" | "iefpcm") => Some(calchem_solv::SolventModel::IefPcm),
        Some("cpcm") => Some(calchem_solv::SolventModel::Cpcm),
        Some("smd") => Some(calchem_solv::SolventModel::Smd),
        Some(v) => return Err(format!("Unknown --solv model '{v}'")),
        None if cli.solvent.is_some() => return Err("--solvent requires --solv".into()),
        None => None,
    };
    let resolved_solvent = if solv.is_some() {
        let name = cli.solvent.as_deref().unwrap_or("water");
        let s = calchem_solv::Solvent::from_name(name)
            .ok_or_else(|| format!("Unknown solvent '{name}'"))?;
        Some((name.to_string(), s))
    } else {
        None
    };
    let resolved_cav_radii = solv.map(|m| {
        if m == calchem_solv::SolventModel::Smd {
            "smd".to_string()
        } else {
            cli.cav_radii.clone().unwrap_or_else(|| "uff".to_string())
        }
    });
    if cli.write_fchk.is_some()
        && solv.is_some()
        && cli.task != Task::TdDft
        && matches!(cli.method, Method::Uhf | Method::Uks)
    {
        return Err("--write-fchk with --solv currently requires a closed-shell restricted reference (rhf/rks) for non-TD tasks".into());
    }
    if cli.root.is_some() && mol.multiplicity != 1 && !matches!(cli.method, Method::Uhf | Method::Uks)
    {
        return Err(format!(
            "Closed-shell excited-state --root requires a singlet molecule (got multiplicity={}); pass --method uks/uhf for open-shell states",
            mol.multiplicity
        ));
    }
    let mut scf_time = std::time::Duration::ZERO;
    let scf;
    let mut task_converged = true;
    let t_post0 = Instant::now();
    let mut settings = serde_json::json!({});
    let mut grad_out = None;
    let mut max_g_val = None;
    let mut rms_g_val = None;
    let mut opt_atoms_out = None;
    let mut solv_energy_out = None;
    let mut freqs_out = None;
    let mut ir_out = None;
    let mut zpe_out = None;
    let mut gibbs_out = None;
    let mut excited_states_out = None;
    let mut total_gpu_kernels_override: Option<usize> = None;
    let mut total_gpu_fallbacks_override: Option<usize> = None;
    let mut extra_gpu_kernels = 0usize;
    let mut extra_gpu_fallbacks = 0usize;
    let mut fchk_payload: Option<(Molecule, BasisSet, OwnedFchkWfn)> = None;
    let mut fchk_ci_total_density: Option<Vec<f64>> = None;
    let mut fchk_ci_spin_density: Option<Vec<f64>> = None;
    let mut final_energy;
    let e_disp;
    let e_gcp;

    match cli.task {
        Task::Gradient if cli.root.is_some() && !is_cas && solv.is_some() => {
            let root = cli.root.ok_or("Missing --root")?;
            let (Some(model), Some((name, solvent))) = (solv, resolved_solvent) else {
                return Err("Internal solvation resolution mismatch".into());
            };
            let mut solv_opts = build_solvation_options(model, solvent, cli.cav_radii.as_deref());
            solv_opts.cavity_opts.lebedev_order = calchem_solv::CavityLebedevOrder::N110;
            let response_mode = if cli.solv_neq {
                calchem_solv::SolvationResponseMode::NonEquilibrium
            } else {
                calchem_solv::SolvationResponseMode::Equilibrium
            };
            let mut grad_scf_opts = opts.clone();
            if !cli.conv_energy_set {
                grad_scf_opts.conv_energy = grad_scf_opts.conv_energy.min(1e-11);
            }
            if !cli.conv_density_set {
                grad_scf_opts.conv_density = grad_scf_opts.conv_density.min(1e-9);
            }
            let td_manifold = if matches!(cli.method, Method::Uhf | Method::Uks) {
                SpinManifold::Both
            } else {
                cli.spin
            };
            let td_opts = calchem_tddft::TddftOptions {
                n_states: cli.nstates.max(root),
                tda: cli.tda,
                manifold: td_manifold,
                grid_level,
                max_iter: 120,
                conv_tol: if opts.use_gpu { 1e-7 } else { 1e-8 },
                force_davidson: false,
                scf_options: grad_scf_opts,
            };
            if matches!(cli.method, Method::Uhf | Method::Uks) {
                let start = Instant::now();
                let (res, engines, grid_opt) = calchem_solv::run_scrf_uks_tddft_with_engines(
                    &mol,
                    &basis,
                    is_dft.then_some(xc),
                    &solv_opts,
                    &td_opts,
                    response_mode,
                )
                .map_err(|e| e.to_string())?;
                scf_time = start.elapsed();
                scf = (&res.wavefunction).into();
                task_converged = res.converged;
                if cli.write_fchk.is_some() {
                    fchk_payload = Some((
                        mol.clone(),
                        basis.clone(),
                        OwnedFchkWfn::Unrestricted(res.wavefunction.clone()),
                    ));
                }
                let xc_grid_ref = match (is_dft.then_some(xc), grid_opt.as_ref()) {
                    (Some(f), Some(g)) => Some((f, g)),
                    _ => None,
                };
                let g_opts = calchem_grad::TddftGradOptions {
                    root,
                    manifold: SpinManifold::Singlet,
                    z_tol: 1e-9,
                    z_max_iter: 120,
                    use_gpu: opts.use_gpu,
                    solvation: Some((solv_opts, response_mode)),
                };
                let g_res = calchem_grad::uks_tddft_excited_gradient(
                    &mol,
                    &basis,
                    &res.tddft,
                    xc_grid_ref,
                    &g_opts,
                    Some(&engines),
                )
                .map_err(|e| e.to_string())?;
                let mut g = g_res.gradient;
                let (d_val, g_val, corr_tot) = eval_empirical(&mol)?;
                e_disp = d_val;
                e_gcp = g_val;
                if let Some(ref corr) = correction {
                    corr.add_gradient(&mol.atoms, mol.charge as f64, &mut g)
                        .map_err(|e| e.to_string())?;
                }
                final_energy =
                    res.solvated_energy_hartree + g_res.excitation_energy_hartree + corr_tot;
                extra_gpu_kernels +=
                    res.tddft.gpu_kernel_invocations + g_res.gpu_kernel_invocations;
                extra_gpu_fallbacks +=
                    res.tddft.gpu_fallback_invocations + g_res.gpu_fallback_invocations;
                let mut max_g: f64 = 0.0;
                let mut sum_g2: f64 = 0.0;
                for atom_g in &g {
                    for &comp in atom_g {
                        let a = comp.abs();
                        if a > max_g {
                            max_g = a;
                        }
                        sum_g2 += comp * comp;
                    }
                }
                max_g_val = Some(max_g);
                rms_g_val = Some((sum_g2 / (3.0 * mol.atoms.len() as f64)).sqrt());
                grad_out = Some(g);
                if cli.write_fchk.is_some() {
                    fchk_ci_total_density = Some(g_res.relaxed_density_total.data.clone());
                    let mut sp = vec![0.0f64; g_res.relaxed_density_alpha.data.len()];
                    for idx in 0..sp.len() {
                        sp[idx] = g_res.relaxed_density_alpha.data[idx]
                            - g_res.relaxed_density_beta.data[idx];
                    }
                    fchk_ci_spin_density = Some(sp);
                }
                settings = serde_json::json!({
                    "solvation": "lr_pcm",
                    "model": model,
                    "solvent": name,
                    "cav_radii": resolved_cav_radii,
                    "response_mode": res.response_mode,
                    "response_epsilon": res.response_epsilon,
                    "td_mode": if cli.tda { "tda" } else { "lr" },
                    "manifold": "unrestricted",
                    "root": root,
                    "state_label": g_res.state_label,
                    "ground_energy_hartree": res.solvated_energy_hartree + corr_tot,
                    "excitation_energy_hartree": g_res.excitation_energy_hartree,
                    "excitation_energy_ev": g_res.excitation_energy_hartree * calchem_tddft::HARTREE_TO_EV,
                    "z_iterations": g_res.z_iterations,
                    "z_residual_inf": g_res.z_residual_inf,
                    "tddft_gpu_kernel_invocations": res.tddft.gpu_kernel_invocations,
                    "gradient_gpu_kernel_invocations": g_res.gpu_kernel_invocations,
                    "gradient_gpu_fallback_invocations": g_res.gpu_fallback_invocations,
                });
                excited_states_out = Some(
                    res.tddft
                        .states
                        .iter()
                        .map(ExcitedStateJson::from)
                        .collect(),
                );
            } else {
                let start = Instant::now();
                let (res, engines, grid_opt) = calchem_solv::run_scrf_tddft_with_engines(
                    &mol,
                    &basis,
                    is_dft.then_some(xc),
                    &solv_opts,
                    &td_opts,
                    response_mode,
                )
                .map_err(|e| e.to_string())?;
                scf_time = start.elapsed();
                scf = (&res.wavefunction).into();
                task_converged = res.converged;
                if cli.write_fchk.is_some() {
                    fchk_payload = Some((
                        mol.clone(),
                        basis.clone(),
                        OwnedFchkWfn::Restricted(res.wavefunction.clone()),
                    ));
                }
                let xc_grid_ref = match (is_dft.then_some(xc), grid_opt.as_ref()) {
                    (Some(f), Some(g)) => Some((f, g)),
                    _ => None,
                };
                let g_opts = calchem_grad::TddftGradOptions {
                    root,
                    manifold: td_manifold,
                    z_tol: 1e-9,
                    z_max_iter: 120,
                    use_gpu: opts.use_gpu,
                    solvation: Some((solv_opts, response_mode)),
                };
                let g_res = calchem_grad::tddft_excited_gradient(
                    &mol,
                    &basis,
                    &res.tddft,
                    xc_grid_ref,
                    &g_opts,
                    Some(&engines),
                )
                .map_err(|e| e.to_string())?;
                let mut g = g_res.gradient;
                let (d_val, g_val, corr_tot) = eval_empirical(&mol)?;
                e_disp = d_val;
                e_gcp = g_val;
                if let Some(ref corr) = correction {
                    corr.add_gradient(&mol.atoms, mol.charge as f64, &mut g)
                        .map_err(|e| e.to_string())?;
                }
                final_energy =
                    res.solvated_energy_hartree + g_res.excitation_energy_hartree + corr_tot;
                extra_gpu_kernels +=
                    res.tddft.gpu_kernel_invocations + g_res.gpu_kernel_invocations;
                extra_gpu_fallbacks +=
                    res.tddft.gpu_fallback_invocations + g_res.gpu_fallback_invocations;
                let mut max_g: f64 = 0.0;
                let mut sum_g2: f64 = 0.0;
                for atom_g in &g {
                    for &comp in atom_g {
                        let a = comp.abs();
                        if a > max_g {
                            max_g = a;
                        }
                        sum_g2 += comp * comp;
                    }
                }
                max_g_val = Some(max_g);
                rms_g_val = Some((sum_g2 / (3.0 * mol.atoms.len() as f64)).sqrt());
                grad_out = Some(g);
                settings = serde_json::json!({
                    "solvation": "lr_pcm",
                    "model": model,
                    "solvent": name,
                    "cav_radii": resolved_cav_radii,
                    "response_mode": res.response_mode,
                    "response_epsilon": res.response_epsilon,
                    "td_mode": if cli.tda { "tda" } else { "lr" },
                    "root": root,
                    "state_label": g_res.state_label,
                    "ground_energy_hartree": res.solvated_energy_hartree + corr_tot,
                    "excitation_energy_hartree": g_res.excitation_energy_hartree,
                    "excitation_energy_ev": g_res.excitation_energy_hartree * calchem_tddft::HARTREE_TO_EV,
                    "z_iterations": g_res.z_iterations,
                    "z_residual_inf": g_res.z_residual_inf,
                    "tddft_gpu_kernel_invocations": res.tddft.gpu_kernel_invocations,
                    "gradient_gpu_kernel_invocations": g_res.gpu_kernel_invocations,
                    "gradient_gpu_fallback_invocations": g_res.gpu_fallback_invocations,
                });
                if cli.write_fchk.is_some() {
                    fchk_ci_total_density = Some(g_res.relaxed_density_total.data.clone());
                }
                excited_states_out = Some(
                    res.tddft
                        .states
                        .iter()
                        .map(ExcitedStateJson::from)
                        .collect(),
                );
            }
        }
        Task::Gradient if cli.root.is_some() && !is_cas => {
            let root = cli.root.ok_or("Missing --root")?;
            let mut grad_scf_opts = opts.clone();
            if !cli.conv_energy_set {
                grad_scf_opts.conv_energy = grad_scf_opts.conv_energy.min(1e-11);
            }
            if !cli.conv_density_set {
                grad_scf_opts.conv_density = grad_scf_opts.conv_density.min(1e-9);
            }
            let start = Instant::now();
            let point = GasPoint::solve(&mol, &basis, reference, grid_level, &grad_scf_opts)
                .map_err(|e| e.to_string())?;
            scf_time = start.elapsed();
            scf = point.summary();
            match point {
                GasPoint::Restricted(ref wfn, ref xc_grid, ref engines) => {
                    if cli.write_fchk.is_some() {
                        fchk_payload = Some((
                            mol.clone(),
                            basis.clone(),
                            OwnedFchkWfn::Restricted(wfn.clone()),
                        ));
                    }
                    let td_opts = calchem_tddft::TddftOptions {
                        n_states: cli.nstates.max(root),
                        tda: cli.tda,
                        manifold: cli.spin,
                        grid_level,
                        max_iter: 120,
                        conv_tol: if opts.use_gpu { 1e-7 } else { 1e-8 },
                        force_davidson: false,
                        scf_options: grad_scf_opts,
                    };
                    let td_res = calchem_tddft::run_tddft_from_scf_with_grid_and_engines(
                        &mol,
                        &basis,
                        wfn,
                        xc_grid.as_ref().map(|(f, g)| (*f, g)),
                        &td_opts,
                        None,
                        Some(engines),
                    )
                    .map_err(|e| e.to_string())?;
                    let g_opts = calchem_grad::TddftGradOptions {
                        root,
                        manifold: cli.spin,
                        z_tol: 1e-9,
                        z_max_iter: 120,
                        use_gpu: opts.use_gpu,
                        solvation: None,
                    };
                    let g_res = calchem_grad::tddft_excited_gradient(
                        &mol,
                        &basis,
                        &td_res,
                        xc_grid.as_ref().map(|(f, g)| (*f, g)),
                        &g_opts,
                        Some(engines),
                    )
                    .map_err(|e| e.to_string())?;
                    if cli.write_fchk.is_some() {
                        fchk_ci_total_density = Some(g_res.relaxed_density_total.data.clone());
                    }
                    let mut g = g_res.gradient;
                    let (d_val, g_val, corr_tot) = eval_empirical(&mol)?;
                    e_disp = d_val;
                    e_gcp = g_val;
                    if let Some(ref corr) = correction {
                        corr.add_gradient(&mol.atoms, mol.charge as f64, &mut g)
                            .map_err(|e| e.to_string())?;
                    }
                    final_energy = point.energy() + g_res.excitation_energy_hartree + corr_tot;
                    extra_gpu_kernels +=
                        td_res.gpu_kernel_invocations + g_res.gpu_kernel_invocations;
                    extra_gpu_fallbacks +=
                        td_res.gpu_fallback_invocations + g_res.gpu_fallback_invocations;
                    let mut max_g: f64 = 0.0;
                    let mut sum_g2: f64 = 0.0;
                    for atom_g in &g {
                        for &comp in atom_g {
                            let a = comp.abs();
                            if a > max_g {
                                max_g = a;
                            }
                            sum_g2 += comp * comp;
                        }
                    }
                    max_g_val = Some(max_g);
                    rms_g_val = Some((sum_g2 / (3.0 * mol.atoms.len() as f64)).sqrt());
                    grad_out = Some(g);
                    settings = serde_json::json!({
                        "td_mode": if cli.tda { "tda" } else { "lr" },
                        "manifold": cli.spin,
                        "root": root,
                        "state_label": g_res.state_label,
                        "ground_energy_hartree": point.energy() + corr_tot,
                        "excitation_energy_hartree": g_res.excitation_energy_hartree,
                        "excitation_energy_ev": g_res.excitation_energy_hartree * calchem_tddft::HARTREE_TO_EV,
                        "z_iterations": g_res.z_iterations,
                        "z_residual_inf": g_res.z_residual_inf,
                        "tddft_gpu_kernel_invocations": td_res.gpu_kernel_invocations,
                        "gradient_gpu_kernel_invocations": g_res.gpu_kernel_invocations,
                        "gradient_gpu_fallback_invocations": g_res.gpu_fallback_invocations,
                    });
                    excited_states_out =
                        Some(td_res.states.iter().map(ExcitedStateJson::from).collect());
                }
                GasPoint::Unrestricted(ref wfn, ref xc_grid, ref engines) => {
                    if cli.write_fchk.is_some() {
                        fchk_payload = Some((
                            mol.clone(),
                            basis.clone(),
                            OwnedFchkWfn::Unrestricted(wfn.clone()),
                        ));
                    }
                    let td_opts = calchem_tddft::TddftOptions {
                        n_states: cli.nstates.max(root),
                        tda: cli.tda,
                        manifold: SpinManifold::Both,
                        grid_level,
                        max_iter: 120,
                        conv_tol: if opts.use_gpu { 1e-7 } else { 1e-8 },
                        force_davidson: false,
                        scf_options: grad_scf_opts,
                    };
                    let td_res = calchem_tddft::run_uks_tddft_from_scf_with_grid_and_engines(
                        &mol,
                        &basis,
                        wfn,
                        xc_grid.as_ref().map(|(f, g)| (*f, g)),
                        &td_opts,
                        None,
                        Some(engines),
                    )
                    .map_err(|e| e.to_string())?;
                    let g_opts = calchem_grad::TddftGradOptions {
                        root,
                        manifold: SpinManifold::Singlet,
                        z_tol: 1e-9,
                        z_max_iter: 120,
                        use_gpu: opts.use_gpu,
                        solvation: None,
                    };
                    let g_res = calchem_grad::uks_tddft_excited_gradient(
                        &mol,
                        &basis,
                        &td_res,
                        xc_grid.as_ref().map(|(f, g)| (*f, g)),
                        &g_opts,
                        Some(engines),
                    )
                    .map_err(|e| e.to_string())?;
                    if cli.write_fchk.is_some() {
                        fchk_ci_total_density = Some(g_res.relaxed_density_total.data.clone());
                        let mut sp = vec![0.0f64; g_res.relaxed_density_alpha.data.len()];
                        for idx in 0..sp.len() {
                            sp[idx] = g_res.relaxed_density_alpha.data[idx]
                                - g_res.relaxed_density_beta.data[idx];
                        }
                        fchk_ci_spin_density = Some(sp);
                    }
                    let mut g = g_res.gradient;
                    let (d_val, g_val, corr_tot) = eval_empirical(&mol)?;
                    e_disp = d_val;
                    e_gcp = g_val;
                    if let Some(ref corr) = correction {
                        corr.add_gradient(&mol.atoms, mol.charge as f64, &mut g)
                            .map_err(|e| e.to_string())?;
                    }
                    final_energy = point.energy() + g_res.excitation_energy_hartree + corr_tot;
                    extra_gpu_kernels +=
                        td_res.gpu_kernel_invocations + g_res.gpu_kernel_invocations;
                    extra_gpu_fallbacks +=
                        td_res.gpu_fallback_invocations + g_res.gpu_fallback_invocations;
                    let mut max_g: f64 = 0.0;
                    let mut sum_g2: f64 = 0.0;
                    for atom_g in &g {
                        for &comp in atom_g {
                            let a = comp.abs();
                            if a > max_g {
                                max_g = a;
                            }
                            sum_g2 += comp * comp;
                        }
                    }
                    max_g_val = Some(max_g);
                    rms_g_val = Some((sum_g2 / (3.0 * mol.atoms.len() as f64)).sqrt());
                    grad_out = Some(g);
                    settings = serde_json::json!({
                        "td_mode": if cli.tda { "tda" } else { "lr" },
                        "manifold": "unrestricted",
                        "root": root,
                        "state_label": g_res.state_label,
                        "ground_energy_hartree": point.energy() + corr_tot,
                        "excitation_energy_hartree": g_res.excitation_energy_hartree,
                        "excitation_energy_ev": g_res.excitation_energy_hartree * calchem_tddft::HARTREE_TO_EV,
                        "z_iterations": g_res.z_iterations,
                        "z_residual_inf": g_res.z_residual_inf,
                        "tddft_gpu_kernel_invocations": td_res.gpu_kernel_invocations,
                        "gradient_gpu_kernel_invocations": g_res.gpu_kernel_invocations,
                        "gradient_gpu_fallback_invocations": g_res.gpu_fallback_invocations,
                    });
                    excited_states_out =
                        Some(td_res.states.iter().map(ExcitedStateJson::from).collect());
                }
            }
        }
        Task::Energy | Task::Gradient if solv.is_some() => {
            let (Some(model), Some((name, solvent))) = (solv, resolved_solvent) else {
                return Err("Internal solvation resolution mismatch".into());
            };
            let method_str = match cli.method {
                Method::Rhf
                | Method::Rmp2
                | Method::Rccsd
                | Method::RccsdT
                | Method::DlpnoMp2
                | Method::DlpnoCcsd
                | Method::DlpnoCcsdT => "rhf",
                Method::Uhf | Method::Ump2 | Method::Uccsd | Method::UccsdT => "uhf",
                Method::Casscf => "casscf",
                Method::Nevpt2 => "nevpt2",
                Method::Rks => "rks",
                Method::Uks => "uks",
            };
            let solv_opts = build_solvation_options(model, solvent, cli.cav_radii.as_deref());
            let start = Instant::now();
            let res = calchem_solv::run_scrf_with_grid(
                &mol,
                &basis,
                &opts,
                &solv_opts,
                method_str,
                is_dft.then_some(xc),
                grid_level,
            )
            .map_err(|e| e.to_string())?;
            scf_time = start.elapsed();
            scf = (&res.wavefunction).into();
            task_converged = res.converged;
            if cli.write_fchk.is_some() {
                fchk_payload = Some((
                    mol.clone(),
                    basis.clone(),
                    OwnedFchkWfn::Restricted(res.wavefunction.clone()),
                ));
            }
            let (d_val, g_val, corr_tot) = eval_empirical(&mol)?;
            e_disp = d_val;
            e_gcp = g_val;
            final_energy = res.solvated_energy + corr_tot;
            solv_energy_out = Some(res.delta_g_solv_kcal_mol);
            settings = serde_json::json!({
                "solvation": "scrf",
                "model": model,
                "solvent": name,
                "cav_radii": resolved_cav_radii,
                "gas_energy_hartree": res.gas_energy + corr_tot,
                "solvated_energy_hartree": final_energy,
                "delta_g_solv_kcal_mol": res.delta_g_solv_kcal_mol,
                "electrostatic_kcal_mol": res.delta_g_elec_kcal_mol,
                "cds_kcal_mol": res.delta_g_cds_kcal_mol,
                "cavity_surface_area_angstrom2": res.cavity_surface_area_angstrom2,
                "total_surface_charge": res.total_surface_charge,
            });
            if cli.task == Task::Gradient && !is_cas {
                let opt_opts = calchem_opt::OptOptions {
                    reference,
                    grid_level,
                    dispersion: cli.dispersion.clone(),
                    gcp: cli.is_r2scan3c,
                    solvent: Some(name),
                    solvent_model: cli.solv_model.clone(),
                    cav_radii: cli.cav_radii.clone(),
                    scf_options: opts.clone(),
                    ..calchem_opt::OptOptions::default()
                };
                let (_e_tot, g) =
                    calchem_opt::scf_energy_gradient_with_options(&mol, &basis, &opt_opts)
                        .map_err(|e| e.to_string())?;
                let mut max_g: f64 = 0.0;
                let mut sum_g2: f64 = 0.0;
                for atom_g in &g {
                    for &comp in atom_g {
                        let a = comp.abs();
                        if a > max_g {
                            max_g = a;
                        }
                        sum_g2 += comp * comp;
                    }
                }
                let rms_g = (sum_g2 / (3.0 * mol.atoms.len() as f64)).sqrt();
                max_g_val = Some(max_g);
                rms_g_val = Some(rms_g);
                grad_out = Some(g);
            }
        }
        Task::TdDft if solv.is_some() => {
            let (Some(model), Some((name, solvent))) = (solv, resolved_solvent) else {
                return Err("Internal solvation resolution mismatch".into());
            };
            let response_mode = if cli.solv_eq {
                calchem_solv::SolvationResponseMode::Equilibrium
            } else {
                calchem_solv::SolvationResponseMode::NonEquilibrium
            };
            let solv_opts = build_solvation_options(model, solvent, cli.cav_radii.as_deref());
            let td_opts = calchem_tddft::TddftOptions {
                n_states: cli.nstates,
                tda: cli.tda,
                manifold: cli.spin,
                grid_level,
                scf_options: opts.clone(),
                ..Default::default()
            };
            if matches!(cli.method, Method::Uhf | Method::Uks) {
                let res = calchem_solv::run_scrf_uks_tddft(
                    &mol,
                    &basis,
                    is_dft.then_some(xc),
                    &solv_opts,
                    &td_opts,
                    response_mode,
                )
                .map_err(|e| e.to_string())?;
                if res.tddft.states.len() != cli.nstates {
                    return Err(format!(
                        "Requested {} unrestricted roots, obtained {}",
                        cli.nstates,
                        res.tddft.states.len()
                    ));
                }
                scf = (&res.wavefunction).into();
                task_converged = res.converged;
                if cli.write_fchk.is_some() {
                    fchk_payload = Some((
                        mol.clone(),
                        basis.clone(),
                        OwnedFchkWfn::Unrestricted(res.wavefunction.clone()),
                    ));
                }
                let (d_val, g_val, corr_tot) = eval_empirical(&mol)?;
                e_disp = d_val;
                e_gcp = g_val;
                final_energy = res.solvated_energy_hartree + corr_tot;
                extra_gpu_kernels += res.tddft.gpu_kernel_invocations;
                extra_gpu_fallbacks += res.tddft.gpu_fallback_invocations;
                settings = serde_json::json!({
                    "solvation": "lr_pcm",
                    "model": model,
                    "solvent": name,
                    "cav_radii": resolved_cav_radii,
                    "response_mode": res.response_mode,
                    "response_epsilon": res.response_epsilon,
                    "solvated_energy_hartree": final_energy,
                    "electrostatic_interaction_kcal_mol": res.electrostatic_interaction_kcal_mol,
                    "cds_kcal_mol": res.cds_kcal_mol,
                    "cavity_surface_area_angstrom2": res.cavity_surface_area_angstrom2,
                    "total_surface_charge": res.total_surface_charge,
                    "td_mode": if cli.tda { "tda" } else { "lr" },
                    "manifold": "unrestricted",
                    "roots": cli.nstates,
                    "ground_s_squared": res.tddft.ground_s_squared,
                    "occupied_alpha": res.tddft.n_occ_alpha,
                    "virtual_alpha": res.tddft.n_virt_alpha,
                    "occupied_beta": res.tddft.n_occ_beta,
                    "virtual_beta": res.tddft.n_virt_beta,
                    "davidson_iterations": res.tddft.davidson_iterations,
                    "tddft_gpu_kernel_invocations": res.tddft.gpu_kernel_invocations,
                    "tddft_gpu_fallback_invocations": res.tddft.gpu_fallback_invocations
                });
                excited_states_out =
                    Some(res.tddft.states.iter().map(ExcitedStateJson::from).collect());
            } else {
                let (res, engines, grid_opt) = if cli.solv_clr {
                    calchem_solv::run_scrf_tddft_gs_field_with_engines(
                        &mol,
                        &basis,
                        is_dft.then_some(xc),
                        &solv_opts,
                        &td_opts,
                        response_mode,
                    )
                } else {
                    calchem_solv::run_scrf_tddft_with_engines(
                        &mol,
                        &basis,
                        is_dft.then_some(xc),
                        &solv_opts,
                        &td_opts,
                        response_mode,
                    )
                }
                .map_err(|e| e.to_string())?;
                let required = if cli.spin == SpinManifold::Both { 2 } else { 1 };
                if res.tddft.states.len() / required != cli.nstates {
                    return Err(format!(
                        "Requested {} roots per manifold, obtained {} total roots",
                        cli.nstates,
                        res.tddft.states.len()
                    ));
                }
                scf = (&res.wavefunction).into();
                task_converged = res.converged;
                if cli.write_fchk.is_some() {
                    fchk_payload = Some((
                        mol.clone(),
                        basis.clone(),
                        OwnedFchkWfn::Restricted(res.wavefunction.clone()),
                    ));
                }
                let (d_val, g_val, corr_tot) = eval_empirical(&mol)?;
                e_disp = d_val;
                e_gcp = g_val;
                final_energy = res.solvated_energy_hartree + corr_tot;
                extra_gpu_kernels += res.tddft.gpu_kernel_invocations;
                extra_gpu_fallbacks += res.tddft.gpu_fallback_invocations;
                settings = serde_json::json!({
                    "solvation": if cli.solv_clr { "clr_pcm" } else { "lr_pcm" },
                    "model": model,
                    "solvent": name,
                    "cav_radii": resolved_cav_radii,
                    "response_mode": res.response_mode,
                    "response_epsilon": res.response_epsilon,
                    "solvated_energy_hartree": final_energy,
                    "electrostatic_interaction_kcal_mol": res.electrostatic_interaction_kcal_mol,
                    "cds_kcal_mol": res.cds_kcal_mol,
                    "cavity_surface_area_angstrom2": res.cavity_surface_area_angstrom2,
                    "total_surface_charge": res.total_surface_charge,
                    "td_mode": if cli.tda { "tda" } else { "lr" },
                    "manifold": cli.spin,
                    "roots_per_manifold": cli.nstates,
                    "occupied": res.tddft.n_occ,
                    "virtual": res.tddft.n_virt,
                    "singlet_iterations": res.tddft.davidson_iterations_singlet,
                    "triplet_iterations": res.tddft.davidson_iterations_triplet,
                    "tddft_gpu_kernel_invocations": res.tddft.gpu_kernel_invocations,
                    "tddft_gpu_fallback_invocations": res.tddft.gpu_fallback_invocations
                });
                let target_root = cli.root.unwrap_or(1);
                let target_mult = if cli.spin == SpinManifold::Triplet {
                    3
                } else {
                    1
                };
                let target_state = res
                    .tddft
                    .states
                    .iter()
                    .find(|st| st.multiplicity == target_mult && st.manifold_index == target_root)
                    .or_else(|| res.tddft.states.get(target_root.saturating_sub(1)));
                let xc_grid_ref = match (is_dft.then_some(xc), grid_opt.as_ref()) {
                    (Some(f), Some(g)) => Some((f, g)),
                    _ => None,
                };
                if cli.solv_clr {
                    let clr_opts = calchem_grad::TddftGradOptions {
                        root: target_root,
                        manifold: if target_mult == 3 {
                            SpinManifold::Triplet
                        } else {
                            SpinManifold::Singlet
                        },
                        z_tol: 1e-9,
                        z_max_iter: 120,
                        use_gpu: opts.use_gpu,
                        solvation: None,
                    };
                    let clr = calchem_grad::compute_clr_pcm_correction(
                        &mol,
                        &basis,
                        &res.tddft,
                        xc_grid_ref,
                        &solv_opts,
                        response_mode,
                        &clr_opts,
                        Some(&engines),
                    )
                    .map_err(|e| e.to_string())?;
                    if cli.write_fchk.is_some() {
                        fchk_ci_total_density = Some(clr.relaxed_density_total.data.clone());
                    }
                    if let Some(obj) = settings.as_object_mut() {
                        obj.insert(
                            "clr_pcm".into(),
                            serde_json::json!({
                                "root": clr.root,
                                "state_label": clr.state_label,
                                "excitation_energy_gs_field_ev": clr.excitation_energy_gs_field_hartree * calchem_tddft::HARTREE_TO_EV,
                                "clr_correction_ev": clr.clr_correction_hartree * calchem_tddft::HARTREE_TO_EV,
                                "excitation_energy_clr_ev": clr.excitation_energy_clr_hartree * calchem_tddft::HARTREE_TO_EV,
                                "total_energy_clr_hartree": clr.total_energy_clr_hartree + corr_tot,
                                "response_epsilon": clr.response_epsilon,
                                "z_iterations": clr.z_iterations,
                                "z_residual_inf": clr.z_residual_inf,
                            }),
                        );
                    }
                } else if cli.write_fchk.is_some() && cli.root.is_some() {
                    let r_opts = calchem_grad::TddftGradOptions {
                        root: target_root,
                        manifold: if target_mult == 3 {
                            SpinManifold::Triplet
                        } else {
                            SpinManifold::Singlet
                        },
                        z_tol: 1e-9,
                        z_max_iter: 120,
                        use_gpu: opts.use_gpu,
                        solvation: Some((solv_opts.clone(), response_mode)),
                    };
                    let rel = calchem_grad::tddft_relaxed_density(
                        &mol,
                        &basis,
                        &res.tddft,
                        xc_grid_ref,
                        &r_opts,
                        Some(&engines),
                    )
                    .map_err(|e| e.to_string())?;
                    fchk_ci_total_density = Some(rel.relaxed_density_total.data.clone());
                }
                if cli.soc {
                    let soc_res = calchem_tddft::compute_tddft_soc(&mol, &basis, &res.tddft)
                        .map_err(|e| e.to_string())?;
                    if let Some(obj) = settings.as_object_mut() {
                        obj.insert(
                            "soc".into(),
                            serde_json::to_value(&soc_res).map_err(|e| e.to_string())?,
                        );
                    }
                }
                if let Some(ref log_path) = cli.write_g16_log {
                    calchem_prop::write_g16_tddft_log_atomic(
                        Path::new(log_path),
                        &mol,
                        &basis,
                        &res.tddft,
                        opts.spherical,
                    )
                    .map_err(|e| e.to_string())?;
                    if let Some(obj) = settings.as_object_mut() {
                        obj.insert("g16_log_path".into(), serde_json::json!(log_path));
                    }
                }
                if let (Some(ref nto_path), Some(st)) = (&cli.write_nto_fchk, target_state) {
                    let nto_meta = calchem_prop::FchkMetadata {
                        title: format!("CalChem {} ({})", cli.input_path, cli.basis),
                        job_type: "TD".into(),
                        method_label: format!("R{}", functional.to_ascii_uppercase()),
                        basis_name: cli.basis.clone(),
                        spherical: opts.spherical,
                        total_energy_hartree: Some(st.total_energy_hartree),
                        ..Default::default()
                    };
                    let lambdas = calchem_prop::write_nto_fchk_atomic(
                        Path::new(nto_path),
                        &mol,
                        &basis,
                        &res.tddft,
                        st,
                        &nto_meta,
                    )
                    .map_err(|e| e.to_string())?;
                    if let Some(obj) = settings.as_object_mut() {
                        obj.insert("nto_fchk_path".into(), serde_json::json!(nto_path));
                        obj.insert("nto_eigenvalues".into(), serde_json::json!(lambdas));
                    }
                }
                if cli.hole_electron {
                    if let Some(st) = target_state {
                        let he = calchem_prop::compute_hole_electron_analysis(
                            &mol,
                            &basis,
                            &res.tddft,
                            st,
                        )
                        .map_err(|e| e.to_string())?;
                        if let Some(obj) = settings.as_object_mut() {
                            obj.insert(
                                "hole_electron".into(),
                                serde_json::to_value(&he).map_err(|e| e.to_string())?,
                            );
                        }
                    }
                }
                excited_states_out =
                    Some(res.tddft.states.iter().map(ExcitedStateJson::from).collect());
            }
        }
        Task::Energy | Task::Gradient | Task::TdDft | Task::Adc2 => {
            let start = Instant::now();
            let model_fp = if cli.checkpoint.is_some() || cli.resume.is_some() {
                Some(checkpoint::scf_model_fingerprint(&cli, &mol, basis.n_ao)?)
            } else {
                None
            };
            let scf_ckpt_save = if is_ccsd {
                None
            } else {
                cli.checkpoint
                    .as_deref()
                    .map(|b| checkpoint::resolve_ckpt_path(b, "scf.checkpoint.json"))
            };
            let scf_ckpt_load = if is_ccsd {
                None
            } else {
                cli.resume
                    .as_deref()
                    .map(|b| checkpoint::resolve_ckpt_path(b, "scf.checkpoint.json"))
            };
            let point = if let (Some(ref lp), Some(ref fp)) = (&scf_ckpt_load, &model_fp) {
                let ckpt = checkpoint::load_scf_checkpoint(lp, fp, &initial_geom_hash)?;
                let xc_grid = if matches!(reference, Reference::Rks(_) | Reference::Uks(_)) {
                    Some((
                        xc,
                        calchem_dft::MolecularGrid::build_for_basis(&mol, &basis, grid_level),
                    ))
                } else {
                    None
                };
                if ckpt.converged {
                    if let Some(wf) = ckpt.restricted_wfn {
                        eprintln!(
                            "SCF checkpoint hit (converged, iter={}, E={:.12} Ha): skipping redundant SCF",
                            wf.iterations, wf.total_energy_hartree
                        );
                        GasPoint::Restricted(
                            wf,
                            xc_grid,
                            calchem_scf::ScfReusableEngines::default(),
                        )
                    } else if let Some(wf) = ckpt.unrestricted_wfn {
                        eprintln!(
                            "SCF checkpoint hit (converged, iter={}, E={:.12} Ha): skipping redundant SCF",
                            wf.iterations, wf.total_energy_hartree
                        );
                        GasPoint::Unrestricted(
                            wf,
                            xc_grid,
                            calchem_scf::ScfReusableEngines::default(),
                        )
                    } else {
                        let guess = ckpt.to_initial_guess();
                        match reference {
                            Reference::Rhf => {
                                let (wf, eng) = calchem_scf::rhf_with_guess_with_engines(
                                    &mol,
                                    &basis,
                                    &opts,
                                    guess.as_ref(),
                                )
                                .map_err(|e| e.to_string())?;
                                GasPoint::Restricted(wf, None, eng)
                            }
                            Reference::Rks(_) => {
                                let g = calchem_dft::MolecularGrid::build_for_basis(
                                    &mol, &basis, grid_level,
                                );
                                let (wf, eng) = calchem_scf::rks_with_grid_and_guess_with_engines(
                                    &mol,
                                    &basis,
                                    xc,
                                    &g,
                                    &opts,
                                    guess.as_ref(),
                                )
                                .map_err(|e| e.to_string())?;
                                GasPoint::Restricted(wf, Some((xc, g)), eng)
                            }
                            Reference::Uhf => {
                                let (wf, eng) = calchem_scf::uhf_with_guess_with_engines(
                                    &mol,
                                    &basis,
                                    &opts,
                                    guess.as_ref(),
                                )
                                .map_err(|e| e.to_string())?;
                                GasPoint::Unrestricted(wf, None, eng)
                            }
                            Reference::Uks(_) => {
                                let g = calchem_dft::MolecularGrid::build_for_basis(
                                    &mol, &basis, grid_level,
                                );
                                let (wf, eng) = calchem_scf::uks_with_grid_and_guess_with_engines(
                                    &mol,
                                    &basis,
                                    xc,
                                    &g,
                                    &opts,
                                    guess.as_ref(),
                                )
                                .map_err(|e| e.to_string())?;
                                GasPoint::Unrestricted(wf, Some((xc, g)), eng)
                            }
                            _ => GasPoint::solve(&mol, &basis, reference, grid_level, &opts)
                                .map_err(|e| e.to_string())?,
                        }
                    }
                } else {
                    let guess = ckpt.to_initial_guess();
                    eprintln!(
                        "SCF checkpoint warm-start (partial, iter={}, E={:.12} Ha)",
                        ckpt.iteration, ckpt.energy_hartree
                    );
                    match reference {
                        Reference::Rhf => {
                            let (wf, eng) = calchem_scf::rhf_with_guess_with_engines(
                                &mol,
                                &basis,
                                &opts,
                                guess.as_ref(),
                            )
                            .map_err(|e| e.to_string())?;
                            GasPoint::Restricted(wf, None, eng)
                        }
                        Reference::Rks(_) => {
                            let g = calchem_dft::MolecularGrid::build_for_basis(
                                &mol, &basis, grid_level,
                            );
                            let (wf, eng) = calchem_scf::rks_with_grid_and_guess_with_engines(
                                &mol,
                                &basis,
                                xc,
                                &g,
                                &opts,
                                guess.as_ref(),
                            )
                            .map_err(|e| e.to_string())?;
                            GasPoint::Restricted(wf, Some((xc, g)), eng)
                        }
                        Reference::Uhf => {
                            let (wf, eng) = calchem_scf::uhf_with_guess_with_engines(
                                &mol,
                                &basis,
                                &opts,
                                guess.as_ref(),
                            )
                            .map_err(|e| e.to_string())?;
                            GasPoint::Unrestricted(wf, None, eng)
                        }
                        Reference::Uks(_) => {
                            let g = calchem_dft::MolecularGrid::build_for_basis(
                                &mol, &basis, grid_level,
                            );
                            let (wf, eng) = calchem_scf::uks_with_grid_and_guess_with_engines(
                                &mol,
                                &basis,
                                xc,
                                &g,
                                &opts,
                                guess.as_ref(),
                            )
                            .map_err(|e| e.to_string())?;
                            GasPoint::Unrestricted(wf, Some((xc, g)), eng)
                        }
                        _ => GasPoint::solve(&mol, &basis, reference, grid_level, &opts)
                            .map_err(|e| e.to_string())?,
                    }
                }
            } else {
                GasPoint::solve_with_guess_and_charges(
                    &mol,
                    &basis,
                    reference,
                    grid_level,
                    &opts,
                    None,
                    &point_charges,
                )
                .map_err(|e| e.to_string())?
            };
            if let (Some(ref sp), Some(ref fp)) = (&scf_ckpt_save, &model_fp) {
                let method_str = format!("{:?}", cli.method).to_ascii_lowercase();
                let scf_ckpt = match &point {
                    GasPoint::Restricted(w, _, _) => checkpoint::ScfCheckpoint::from_restricted(
                        fp.clone(),
                        initial_geom_hash.clone(),
                        method_str,
                        functional.to_string(),
                        cli.basis.clone(),
                        w,
                    ),
                    GasPoint::Unrestricted(w, _, _) => {
                        checkpoint::ScfCheckpoint::from_unrestricted(
                            fp.clone(),
                            initial_geom_hash.clone(),
                            method_str,
                            functional.to_string(),
                            cli.basis.clone(),
                            w,
                        )
                    }
                };
                checkpoint::write_json_atomic(sp, &scf_ckpt)?;
            }
            scf_time = start.elapsed();
            scf = point.summary();
            if cli.write_fchk.is_some() {
                let owned = match &point {
                    GasPoint::Restricted(w, _, _) => OwnedFchkWfn::Restricted(w.clone()),
                    GasPoint::Unrestricted(w, _, _) => OwnedFchkWfn::Unrestricted(w.clone()),
                };
                fchk_payload = Some((mol.clone(), basis.clone(), owned));
            }
            let (d_val, g_val, corr_tot) = eval_empirical(&mol)?;
            e_disp = d_val;
            e_gcp = g_val;
            final_energy = point.energy() + corr_tot;
            if is_cas && matches!(cli.task, Task::Energy | Task::Gradient) {
                let ne = cli.cas_electrons.ok_or("Missing --cas-electrons")?;
                let no = cli.cas_orbitals.ok_or("Missing --cas-orbitals")?;
                let (na_e, nb_e) = basis.validate_uhf_valence(&mol).map_err(|e| e.to_string())?;
                let n_tot_e = na_e + nb_e;
                let c_init = match &point {
                    GasPoint::Restricted(wfn, _, _) => {
                        let stride = wfn.mo_row_stride().unwrap_or(wfn.n_ao);
                        let mut c_mat = calchem_tensor::Matrix2D::zeros(wfn.n_ao, wfn.n_mo);
                        for mu in 0..wfn.n_ao {
                            for i in 0..wfn.n_mo {
                                c_mat.set(mu, i, wfn.mo_coefficients[mu * stride + i]);
                            }
                        }
                        c_mat
                    }
                    GasPoint::Unrestricted(wfn, _, _) => {
                        let n_mo = wfn.n_mo();
                        let stride = wfn.mo_coefficients_alpha.len() / wfn.n_ao.max(1);
                        let mut ca = calchem_tensor::Matrix2D::zeros(wfn.n_ao, n_mo);
                        for mu in 0..wfn.n_ao {
                            for i in 0..n_mo {
                                ca.set(mu, i, wfn.mo_coefficients_alpha[mu * stride + i]);
                            }
                        }
                        ca
                    }
                };
                let cas_opts = calchem_scf::CasscfOptions {
                    n_act_elec: ne,
                    n_act_orb: no,
                    multiplicity: mol.multiplicity,
                    n_states: cli.sa_states,
                    active_indices: cli.cas_active_indices.clone(),
                    use_ri: cli.rij,
                    use_gpu: opts.use_gpu,
                    max_iter: cli.max_iter.min(250),
                    conv_energy: if cli.conv_energy_set {
                        cli.conv_energy
                    } else if cli.task == Task::Gradient {
                        1e-10
                    } else {
                        1e-9
                    },
                    conv_grad: if cli.conv_density_set {
                        cli.conv_density
                    } else if cli.task == Task::Gradient {
                        1e-8
                    } else {
                        1e-6
                    },
                    spin_penalty: 1.5,
                    heartbeat: true,
                };
                let cas_res = calchem_scf::run_casscf_with_options(
                    &mol,
                    &basis,
                    &c_init,
                    n_tot_e,
                    &cas_opts,
                    opts.relativistic,
                    cli.spherical,
                )
                .map_err(|e| e.to_string())?;
                extra_gpu_kernels += cas_res.gpu_kernel_invocations;
                extra_gpu_fallbacks += cas_res.gpu_fallback_invocations;

                let cas_states_json: Vec<serde_json::Value> = cas_res
                    .states
                    .iter()
                    .map(|st| {
                        let configs: Vec<serde_json::Value> = st
                            .dominant_configs
                            .iter()
                            .map(|(coef, wt, cfg)| {
                                serde_json::json!({
                                    "config": cfg,
                                    "coeff": coef,
                                    "weight": wt
                                })
                            })
                            .collect();
                        serde_json::json!({
                            "state_index": st.state_index,
                            "energy_hartree": st.energy,
                            "excitation_ev": (st.energy - cas_res.states[0].energy) * 27.211386245988,
                            "s_squared": st.s_squared,
                            "dominant_configs": configs
                        })
                    })
                    .collect();

                if is_nevpt2 {
                    let nev_res = calchem_scf::run_sc_nevpt2(
                        &mol,
                        &basis,
                        &cas_res,
                        !cli.full_core,
                        opts.use_gpu,
                    )
                    .map_err(|e| e.to_string())?;
                    extra_gpu_kernels += nev_res.gpu_kernel_invocations;
                    extra_gpu_fallbacks += nev_res.gpu_fallback_invocations;
                    let nev_states_json: Vec<serde_json::Value> = nev_res
                        .states
                        .iter()
                        .map(|st| {
                            serde_json::json!({
                                "state_index": st.state_index,
                                "e_cas_hartree": st.e_cas,
                                "e_pt2_hartree": st.e_pt2,
                                "e_total_hartree": st.e_total,
                                "excitation_ev": st.excitation_ev,
                                "s_squared": st.s_squared,
                                "subspaces": {
                                    "S_r_0": st.subspaces.s_r_0,
                                    "S_ij_m1": st.subspaces.s_ij_m1,
                                    "S_ab_p1": st.subspaces.s_ab_p1,
                                    "S_ij_m2": st.subspaces.s_ij_m2,
                                    "S_ab_p2": st.subspaces.s_ab_p2,
                                    "S_ia_0": st.subspaces.s_ia_0,
                                    "S_i_p1": st.subspaces.s_i_p1,
                                    "S_a_m1": st.subspaces.s_a_m1
                                }
                            })
                        })
                        .collect();
                    final_energy = nev_res.states[0].e_total + corr_tot;
                    task_converged = cas_res.converged;
                    settings = serde_json::json!({
                        "multireference": "sc_nevpt2",
                        "cas_electrons": ne,
                        "cas_orbitals": no,
                        "sa_states": cli.sa_states,
                        "multiplicity": mol.multiplicity,
                        "use_ri": cas_res.use_ri,
                        "aux_basis": cas_res.aux_basis_name,
                        "n_aux_eff": cas_res.n_aux_eff,
                        "n_inact": cas_res.n_inact,
                        "n_act": cas_res.n_act,
                        "n_vir": cas_res.n_vir,
                        "frozen_core": nev_res.frozen_core,
                        "n_core_frozen": nev_res.n_core_frozen,
                        "n_inact_corr": nev_res.n_inact_corr,
                        "casscf_converged": cas_res.converged,
                        "casscf_iterations": cas_res.iterations,
                        "casscf_grad_norm": cas_res.grad_norm,
                        "e_sa_hartree": cas_res.e_sa,
                        "e_cas_hartree": nev_res.states[0].e_cas,
                        "e_pt2_hartree": nev_res.states[0].e_pt2,
                        "e_total_hartree": nev_res.states[0].e_total,
                        "noons": cas_res.noons,
                        "cas_states": cas_states_json,
                        "nevpt2_states": nev_states_json,
                        "cas_gpu_kernel_invocations": cas_res.gpu_kernel_invocations,
                        "cas_gpu_fallback_invocations": cas_res.gpu_fallback_invocations,
                        "nevpt2_gpu_kernel_invocations": nev_res.gpu_kernel_invocations,
                        "nevpt2_gpu_fallback_invocations": nev_res.gpu_fallback_invocations
                    });
                } else if cli.task == Task::Gradient {
                    if is_nevpt2 {
                        return Err("NEVPT2 analytical gradient is not yet supported; use --method casscf".into());
                    }
                    let target_root = cli.root.unwrap_or(0);
                    let g_opts = calchem_grad::CasscfGradOptions {
                        root: target_root,
                        use_gpu: opts.use_gpu,
                        ..Default::default()
                    };
                    let cas_g = calchem_grad::casscf_nuclear_gradient(&mol, &basis, &cas_res, &g_opts)
                        .map_err(|e| e.to_string())?;
                    extra_gpu_kernels += cas_g.gpu_kernel_invocations;
                    extra_gpu_fallbacks += cas_g.gpu_fallback_invocations;
                    let mut g = cas_g.gradient;
                    if let Some(ref corr) = correction {
                        corr.add_gradient(&mol.atoms, mol.charge as f64, &mut g)
                            .map_err(|e| e.to_string())?;
                    }
                    let mut max_g: f64 = 0.0;
                    let mut sum_g2: f64 = 0.0;
                    for atom_g in &g {
                        for &comp in atom_g {
                            let a = comp.abs();
                            if a > max_g {
                                max_g = a;
                            }
                            sum_g2 += comp * comp;
                        }
                    }
                    let rms_g = (sum_g2 / (3.0 * mol.atoms.len() as f64)).sqrt();
                    max_g_val = Some(max_g);
                    rms_g_val = Some(rms_g);
                    grad_out = Some(g);
                    final_energy = cas_res.states[target_root].energy + corr_tot;
                    task_converged = cas_res.converged;
                    settings = serde_json::json!({
                        "multireference": if cli.sa_states > 1 { "sa_casscf" } else { "casscf" },
                        "cas_electrons": ne,
                        "cas_orbitals": no,
                        "sa_states": cli.sa_states,
                        "target_root": target_root,
                        "multiplicity": mol.multiplicity,
                        "relativistic": opts.relativistic.as_str(),
                        "spherical": cli.spherical,
                        "use_ri": cas_res.use_ri,
                        "aux_basis": cas_res.aux_basis_name,
                        "n_aux_eff": cas_res.n_aux_eff,
                        "n_inact": cas_res.n_inact,
                        "n_act": cas_res.n_act,
                        "n_vir": cas_res.n_vir,
                        "casscf_converged": cas_res.converged,
                        "casscf_iterations": cas_res.iterations,
                        "casscf_grad_norm": cas_res.grad_norm,
                        "zvec_iterations": cas_g.z_iterations,
                        "zvec_residual": cas_g.z_residual_inf,
                        "e_sa_hartree": cas_res.e_sa,
                        "e_cas_hartree": cas_res.states[target_root].energy,
                        "noons": cas_res.noons,
                        "cas_states": cas_states_json,
                        "cas_gpu_kernel_invocations": cas_res.gpu_kernel_invocations,
                        "cas_gpu_fallback_invocations": cas_res.gpu_fallback_invocations,
                        "gradient_gpu_kernel_invocations": cas_g.gpu_kernel_invocations,
                        "gradient_gpu_fallback_invocations": cas_g.gpu_fallback_invocations,
                    });
                } else {
                    final_energy = cas_res.states[0].energy + corr_tot;
                    task_converged = cas_res.converged;
                    settings = serde_json::json!({
                        "multireference": if cli.sa_states > 1 { "sa_casscf" } else { "casscf" },
                        "cas_electrons": ne,
                        "cas_orbitals": no,
                        "sa_states": cli.sa_states,
                        "multiplicity": mol.multiplicity,
                        "use_ri": cas_res.use_ri,
                        "aux_basis": cas_res.aux_basis_name,
                        "n_aux_eff": cas_res.n_aux_eff,
                        "n_inact": cas_res.n_inact,
                        "n_act": cas_res.n_act,
                        "n_vir": cas_res.n_vir,
                        "casscf_converged": cas_res.converged,
                        "casscf_iterations": cas_res.iterations,
                        "casscf_grad_norm": cas_res.grad_norm,
                        "e_sa_hartree": cas_res.e_sa,
                        "e_cas_hartree": cas_res.states[0].energy,
                        "noons": cas_res.noons,
                        "cas_states": cas_states_json,
                        "cas_gpu_kernel_invocations": cas_res.gpu_kernel_invocations,
                        "cas_gpu_fallback_invocations": cas_res.gpu_fallback_invocations
                    });
                }
            }
            if is_dlpno && cli.task == Task::Energy {
                // Reuse SCF DF-JK tensor only if it was built with a correlation (/C) rifit basis;
                // otherwise DLPNO builds the proper /C auxiliary basis (keeping /JK and /C separated).
                let shared_df_jk = if custom_aux.is_none() {
                    match &point {
                        GasPoint::Restricted(_, _, eng) | GasPoint::Unrestricted(_, _, eng) => {
                            eng.df_jk.clone().filter(|df| {
                                df.aux_basis.name.to_ascii_lowercase().contains("rifit")
                            })
                        }
                    }
                } else {
                    None
                };
                let dlpno_level = match cli.method {
                    Method::DlpnoMp2 => calchem_scf::DlpnoLevel::Mp2,
                    Method::DlpnoCcsd => calchem_scf::DlpnoLevel::Ccsd,
                    Method::DlpnoCcsdT => calchem_scf::DlpnoLevel::CcsdT0,
                    _ => unreachable!(),
                };
                let dlpno_opts = calchem_scf::DlpnoOptions {
                    level: dlpno_level,
                    tier: cli.pno_tier,
                    localize: cli.localize,
                    frozen_core: !cli.full_core,
                    use_gpu: opts.use_gpu,
                    max_iter: cli.max_iter.min(200),
                    conv_energy: if cli.conv_energy_set {
                        cli.conv_energy
                    } else {
                        1e-8
                    },
                    conv_amp: 1e-6,
                    diis_max_vecs: cli.diis_max_vecs,
                    heartbeat: true,
                    shared_df_jk,
                    skip_localization: false,
                };
                let dlpno_res = match &point {
                    GasPoint::Restricted(wfn, _, _) => {
                        let stride = wfn.mo_row_stride().unwrap_or(wfn.n_ao);
                        let mut c_mat = calchem_tensor::Matrix2D::zeros(wfn.n_ao, wfn.n_mo);
                        for mu in 0..wfn.n_ao {
                            for i in 0..wfn.n_mo {
                                c_mat.set(mu, i, wfn.mo_coefficients[mu * stride + i]);
                            }
                        }
                        calchem_scf::run_dlpno(
                            &mol,
                            &basis,
                            &c_mat,
                            &wfn.mo_energies,
                            wfn.mo_occupations.iter().filter(|&&occ| occ > 0.5).count(),
                            custom_aux.as_ref(),
                            &dlpno_opts,
                        )
                    }
                    GasPoint::Unrestricted(_, _, _) => {
                        return Err(
                            "DLPNO currently supports closed-shell singlet references only".into(),
                        );
                    }
                }
                .map_err(|e| e.to_string())?;
                let e_scf_only = point.energy();
                final_energy = e_scf_only + dlpno_res.e_corr_eh + corr_tot;
                task_converged = scf.converged && dlpno_res.converged;
                extra_gpu_kernels += dlpno_res.gpu_kernel_invocations;
                extra_gpu_fallbacks += dlpno_res.gpu_fallback_invocations;
                settings = serde_json::json!({
                    "correlation": dlpno_level.as_str(),
                    "pno_tier": cli.pno_tier.as_str(),
                    "localize": cli.localize.as_str(),
                    "converged": dlpno_res.converged,
                    "iterations": dlpno_res.iterations,
                    "lmp2_iterations": dlpno_res.lmp2_iterations,
                    "frozen_core": !cli.full_core,
                    "n_core": dlpno_res.n_core,
                    "n_occ_corr": dlpno_res.n_occ_corr,
                    "n_vir": dlpno_res.n_vir,
                    "n_pairs_total": dlpno_res.n_pairs_total,
                    "n_pairs_strong": dlpno_res.n_pairs_strong,
                    "n_pairs_weak": dlpno_res.n_pairs_weak,
                    "n_triples": dlpno_res.n_triples,
                    "avg_pnos_per_pair": dlpno_res.avg_pnos_per_pair,
                    "max_pnos_per_pair": dlpno_res.max_pnos_per_pair,
                    "pno_compression_ratio": dlpno_res.pno_compression_ratio,
                    "pno_fraction_retained": dlpno_res.pno_fraction_retained,
                    "lmo_unitarity_err": dlpno_res.lmo_unitarity_err,
                    "lmo_avg_atoms": dlpno_res.lmo_avg_atoms,
                    "lmo_avg_spread_bohr": dlpno_res.lmo_avg_spread_bohr,
                    "lmo_sweeps": dlpno_res.lmo_sweeps,
                    "e_scf_hartree": e_scf_only,
                    "e_lmp2_eh": dlpno_res.e_lmp2_eh,
                    "e_strong_ccsd_eh": dlpno_res.e_strong_ccsd_eh,
                    "e_weak_mp2_eh": dlpno_res.e_weak_mp2_eh,
                    "e_pno_corr_eh": dlpno_res.e_pno_corr_eh,
                    "e_t0_eh": dlpno_res.e_t0_eh,
                    "e_corr_eh": dlpno_res.e_corr_eh,
                    "aux_basis": dlpno_res.aux_basis_name,
                    "n_aux_cart": dlpno_res.n_aux_cart,
                    "n_aux_sph": dlpno_res.n_aux_sph,
                    "gpu_kernel_invocations": dlpno_res.gpu_kernel_invocations,
                    "gpu_fallback_invocations": dlpno_res.gpu_fallback_invocations,
                    "peak_ram_mib": dlpno_res.peak_ram_mib
                });
            }
            if is_ccsd && cli.task == Task::Energy {
                let resume_amps = if let Some(ref rpath) = cli.resume {
                    let txt = std::fs::read_to_string(rpath).map_err(|e| {
                        format!("Failed to read CCSD resume checkpoint '{rpath}': {e}")
                    })?;
                    let data: calchem_scf::CcsdCheckpointData = serde_json::from_str(&txt)
                        .map_err(|e| format!("Invalid CCSD resume checkpoint '{rpath}': {e}"))?;
                    Some(data)
                } else {
                    None
                };
                let shared_df_jk = if custom_aux.is_none() {
                    match &point {
                        GasPoint::Restricted(_, _, eng) | GasPoint::Unrestricted(_, _, eng) => {
                            eng.df_jk.clone().filter(|df| {
                                df.aux_basis.name.to_ascii_lowercase().contains("rifit")
                            })
                        }
                    }
                } else {
                    None
                };
                let ccsd_opts = calchem_scf::RiCcsdOptions {
                    frozen_core: !cli.full_core,
                    use_gpu: opts.use_gpu,
                    compute_triples: is_ccsd_triples,
                    max_iter: cli.max_iter.min(200),
                    conv_energy: if cli.conv_energy_set {
                        cli.conv_energy
                    } else {
                        1e-8
                    },
                    conv_amp: 1e-6,
                    diis_max_vecs: cli.diis_max_vecs,
                    heartbeat: true,
                    resume_amps,
                    shared_df_jk,
                };
                let ccsd_res = match &point {
                    GasPoint::Restricted(wfn, _, _) => {
                        let stride = wfn.mo_row_stride().unwrap_or(wfn.n_ao);
                        let mut c_mat = calchem_tensor::Matrix2D::zeros(wfn.n_ao, wfn.n_mo);
                        for mu in 0..wfn.n_ao {
                            for i in 0..wfn.n_mo {
                                c_mat.set(mu, i, wfn.mo_coefficients[mu * stride + i]);
                            }
                        }
                        calchem_scf::ri_rccsd_t(
                            &mol,
                            &basis,
                            &c_mat,
                            &wfn.mo_energies,
                            wfn.mo_occupations.iter().filter(|&&occ| occ > 0.5).count(),
                            custom_aux.as_ref(),
                            &ccsd_opts,
                        )
                    }
                    GasPoint::Unrestricted(wfn, _, _) => {
                        let n_mo = wfn.n_mo();
                        let stride = wfn.mo_coefficients_alpha.len() / wfn.n_ao.max(1);
                        let mut ca = calchem_tensor::Matrix2D::zeros(wfn.n_ao, n_mo);
                        let mut cb = calchem_tensor::Matrix2D::zeros(wfn.n_ao, n_mo);
                        for mu in 0..wfn.n_ao {
                            for i in 0..n_mo {
                                ca.set(mu, i, wfn.mo_coefficients_alpha[mu * stride + i]);
                                cb.set(mu, i, wfn.mo_coefficients_beta[mu * stride + i]);
                            }
                        }
                        calchem_scf::ri_uccsd_t(
                            &mol,
                            &basis,
                            &ca,
                            &wfn.mo_energies_alpha,
                            wfn.n_alpha,
                            &cb,
                            &wfn.mo_energies_beta,
                            wfn.n_beta,
                            custom_aux.as_ref(),
                            &ccsd_opts,
                        )
                    }
                }
                .map_err(|e| e.to_string())?;
                if let Some(ref cpath) = cli.checkpoint {
                    let payload = serde_json::to_string(&ccsd_res.checkpoint)
                        .map_err(|e| format!("Failed to serialize CCSD checkpoint: {e}"))?;
                    std::fs::write(cpath, payload).map_err(|e| {
                        format!("Failed to write CCSD checkpoint '{cpath}': {e}")
                    })?;
                }
                let e_scf_only = point.energy();
                let e_corr = ccsd_res.e_ccsd_t.unwrap_or(ccsd_res.e_ccsd);
                final_energy = e_scf_only + e_corr + corr_tot;
                task_converged = scf.converged && ccsd_res.converged;
                extra_gpu_kernels += ccsd_res.gpu_kernel_invocations;
                extra_gpu_fallbacks += ccsd_res.gpu_fallback_invocations;
                settings = serde_json::json!({
                    "correlation": match cli.method {
                        Method::Rccsd => "ri_rccsd",
                        Method::RccsdT => "ri_rccsd_t",
                        Method::Uccsd => "ri_uccsd",
                        Method::UccsdT => "ri_uccsd_t",
                        _ => "ri_ccsd",
                    },
                    "ccsd_converged": ccsd_res.converged,
                    "ccsd_iterations": ccsd_res.iterations,
                    "e_scf_hartree": e_scf_only,
                    "e_mp2_hartree": ccsd_res.e_mp2,
                    "e_ccsd_hartree": ccsd_res.e_ccsd,
                    "e_triples_hartree": ccsd_res.e_triples,
                    "e_ccsd_t_hartree": ccsd_res.e_ccsd_t,
                    "t1_diagnostic": ccsd_res.t1_diag,
                    "d1_diagnostic": ccsd_res.d1_diag,
                    "max_t1": ccsd_res.max_t1,
                    "max_t2": ccsd_res.max_t2,
                    "dominant_t1": ccsd_res.dominant_t1,
                    "dominant_t2": ccsd_res.dominant_t2,
                    "frozen_core": !cli.full_core,
                    "n_core": ccsd_res.n_core,
                    "aux_basis": ccsd_res.aux_basis_name,
                    "n_aux_cart": ccsd_res.n_aux_cart,
                    "n_aux_eff": ccsd_res.n_aux_eff,
                    "ccsd_gpu_kernel_invocations": ccsd_res.gpu_kernel_invocations,
                    "ccsd_gpu_fallback_invocations": ccsd_res.gpu_fallback_invocations
                });
            }
            if (is_mp2 || is_dh) && matches!(cli.task, Task::Energy | Task::Gradient) {
                let mp2_res = match &point {
                    GasPoint::Restricted(wfn, _, eng) => {
                        let stride = wfn.mo_row_stride().unwrap_or(wfn.n_ao);
                        let mut c_mat = calchem_tensor::Matrix2D::zeros(wfn.n_ao, wfn.n_mo);
                        for mu in 0..wfn.n_ao {
                            for i in 0..wfn.n_mo {
                                c_mat.set(mu, i, wfn.mo_coefficients[mu * stride + i]);
                            }
                        }
                        calchem_scf::ri_rmp2_with_df_jk(
                            &mol,
                            &basis,
                            &c_mat,
                            &wfn.mo_energies,
                            wfn.mo_occupations.iter().filter(|&&occ| occ > 0.5).count(),
                            !cli.full_core,
                            opts.use_gpu,
                            if custom_aux.is_none() {
                                eng.df_jk.as_deref().filter(|df| {
                                    df.aux_basis.name.to_ascii_lowercase().contains("rifit")
                                })
                            } else {
                                None
                            },
                        )
                    }
                    GasPoint::Unrestricted(wfn, _, eng) => {
                        let n_mo = wfn.n_mo();
                        let stride = wfn.mo_coefficients_alpha.len() / wfn.n_ao.max(1);
                        let mut ca = calchem_tensor::Matrix2D::zeros(wfn.n_ao, n_mo);
                        let mut cb = calchem_tensor::Matrix2D::zeros(wfn.n_ao, n_mo);
                        for mu in 0..wfn.n_ao {
                            for i in 0..n_mo {
                                ca.set(mu, i, wfn.mo_coefficients_alpha[mu * stride + i]);
                                cb.set(mu, i, wfn.mo_coefficients_beta[mu * stride + i]);
                            }
                        }
                        calchem_scf::ri_ump2_with_df_jk(
                            &mol,
                            &basis,
                            &ca,
                            &wfn.mo_energies_alpha,
                            wfn.n_alpha,
                            &cb,
                            &wfn.mo_energies_beta,
                            wfn.n_beta,
                            !cli.full_core,
                            opts.use_gpu,
                            if custom_aux.is_none() {
                                eng.df_jk.as_deref().filter(|df| {
                                    df.aux_basis.name.to_ascii_lowercase().contains("rifit")
                                })
                            } else {
                                None
                            },
                        )
                    }
                }
                .map_err(|e| e.to_string())?;
                let pt2_frac = if is_dh {
                    xc.pt2_correlation_fraction()
                } else {
                    1.0
                };
                let e_pt2_applied = if is_mp2 && cli.scs_mp2 {
                    mp2_res.e_scs_mp2
                } else {
                    pt2_frac * mp2_res.e_mp2
                };
                let e_scf_only = point.energy();
                final_energy = e_scf_only + e_pt2_applied + corr_tot;
                extra_gpu_kernels += mp2_res.gpu_kernel_invocations;
                extra_gpu_fallbacks += mp2_res.gpu_fallback_invocations;
                settings = serde_json::json!({
                    "correlation": if is_dh { "double_hybrid_pt2" } else if cli.scs_mp2 { "ri_scs_mp2" } else { "ri_mp2" },
                    "e_scf_hartree": e_scf_only,
                    "e_mp2_hartree": mp2_res.e_mp2,
                    "e_os_hartree": mp2_res.e_os,
                    "e_ss_hartree": mp2_res.e_ss,
                    "e_aa_hartree": mp2_res.e_aa,
                    "e_bb_hartree": mp2_res.e_bb,
                    "e_scs_mp2_hartree": mp2_res.e_scs_mp2,
                    "pt2_fraction": pt2_frac,
                    "e_pt2_applied_hartree": e_pt2_applied,
                    "frozen_core": !cli.full_core,
                    "n_core": mp2_res.n_core,
                    "aux_basis": mp2_res.aux_basis_name,
                    "n_aux_cart": mp2_res.n_aux_cart,
                    "n_aux_eff": mp2_res.n_aux_eff,
                    "mp2_gpu_kernel_invocations": mp2_res.gpu_kernel_invocations,
                    "mp2_gpu_fallback_invocations": mp2_res.gpu_fallback_invocations
                });
            }
            if cli.task == Task::Gradient && !is_cas {
                let (mut g_res, mm_grads) = point
                    .gradient_with_charges_and_telemetry(&mol, &basis, opts.use_gpu, &point_charges)
                    .map_err(|e| e.to_string())?;
                if is_mp2 || is_dh {
                    if let GasPoint::Restricted(wfn, xc_grid, _) = &point {
                        let n_occ = wfn.mo_occupations.iter().filter(|&&occ| occ > 0.5).count();
                        let n_core = if cli.full_core {
                            0
                        } else {
                            calchem_scf::default_frozen_core_orbitals(&mol, &basis)
                                .min(n_occ.saturating_sub(1))
                        };
                        let ref_xc = xc_grid.as_ref().and_then(|(f, _)| {
                            if f.is_double_hybrid() {
                                Some(*f)
                            } else {
                                None
                            }
                        });
                        let grid_ref = xc_grid.as_ref().map(|(_, g)| g);
                        let (c_pt2, c_os, c_ss) = if let Some(f) = ref_xc {
                            (f.pt2_correlation_fraction(), 1.0, 1.0)
                        } else if cli.scs_mp2 {
                            (1.0, 6.0 / 5.0, 1.0 / 3.0)
                        } else {
                            (1.0, 1.0, 1.0)
                        };
                        let mp2_g = calchem_grad::ri_mp2_gradient_closed_shell(
                            &mol,
                            &basis,
                            wfn,
                            &opts,
                            grid_ref,
                            &g_res.gradient,
                            calchem_grad::RiMp2GradParams {
                                c_pt2,
                                c_os,
                                c_ss,
                                n_core,
                                use_gpu: opts.use_gpu,
                                ref_xc,
                            },
                        )
                        .map_err(|e| e.to_string())?;
                        g_res.gpu_kernel_invocations += mp2_g.gpu_kernel_invocations;
                        g_res.gpu_fallback_invocations += mp2_g.gpu_fallback_invocations;
                        g_res.gradient = mp2_g.gradient;
                    } else {
                        return Err("MP2 and double-hybrid analytic gradients currently require closed-shell RHF/RKS references".into());
                    }
                }
                extra_gpu_kernels += g_res.gpu_kernel_invocations;
                extra_gpu_fallbacks += g_res.gpu_fallback_invocations;
                if point_charges.is_empty() {
                    settings = serde_json::json!({
                        "gradient_gpu_kernel_invocations": g_res.gpu_kernel_invocations,
                        "gradient_gpu_fallback_invocations": g_res.gpu_fallback_invocations
                    });
                } else {
                    let mm_forces = calchem_solv::qmmm::forces_from_gradients(&mm_grads);
                    settings = serde_json::json!({
                        "gradient_gpu_kernel_invocations": g_res.gpu_kernel_invocations,
                        "gradient_gpu_fallback_invocations": g_res.gpu_fallback_invocations,
                        "n_point_charges": point_charges.len(),
                        "mm_point_charge_gradients_au": mm_grads,
                        "mm_point_charge_forces_au": mm_forces,
                    });
                }
                let mut g = g_res.gradient;
                if let Some(ref corr) = correction {
                    corr.add_gradient(&mol.atoms, mol.charge as f64, &mut g)
                        .map_err(|e| e.to_string())?;
                }
                let mut max_g: f64 = 0.0;
                let mut sum_g2: f64 = 0.0;
                for atom_g in &g {
                    for &comp in atom_g {
                        let a = comp.abs();
                        if a > max_g {
                            max_g = a;
                        }
                        sum_g2 += comp * comp;
                    }
                }
                let rms_g = (sum_g2 / (3.0 * mol.atoms.len() as f64)).sqrt();
                max_g_val = Some(max_g);
                rms_g_val = Some(rms_g);
                grad_out = Some(g);
            }
            if cli.task == Task::Adc2 {
                let adc_t0 = Instant::now();
                match &point {
                    GasPoint::Restricted(wfn, _, _) => {
                        let adc_opts = calchem_tddft::Adc2Options {
                            n_states: cli.nstates,
                            manifold: cli.spin,
                            sos: cli.adc2_sos,
                            frozen_core: !cli.full_core,
                            use_gpu: opts.use_gpu,
                            ..Default::default()
                        };
                        eprintln!(
                            "[adc2] starting {} (nstates={}, spin={:?}, gpu={})...",
                            if cli.adc2_sos {
                                "SOS-ADC(2)"
                            } else {
                                "RI-ADC(2)"
                            },
                            cli.nstates,
                            cli.spin,
                            opts.use_gpu
                        );
                        let adc_res =
                            calchem_tddft::run_ri_adc2_from_scf(&mol, &basis, wfn, &adc_opts)
                                .map_err(|e| e.to_string())?;
                        let post_scf_sec = adc_t0.elapsed().as_secs_f64();
                        task_converged = adc_res.all_converged;
                        extra_gpu_kernels += adc_res.gpu_kernel_invocations;
                        extra_gpu_fallbacks += adc_res.gpu_fallback_invocations;
                        settings = serde_json::json!({
                            "td_mode": if cli.adc2_sos { "sos-adc2" } else { "adc2" },
                            "method": adc_res.method,
                            "sos": adc_res.sos,
                            "manifold": cli.spin,
                            "roots_per_manifold": cli.nstates,
                            "frozen_core": !cli.full_core,
                            "n_core": adc_res.n_core,
                            "occupied_active": adc_res.n_occ_active,
                            "virtual": adc_res.n_vir,
                            "n_aux_cart": adc_res.n_aux_cart,
                            "n_aux_eff": adc_res.n_aux_eff,
                            "aux_basis_name": adc_res.aux_basis_name,
                            "rhf_energy_hartree": adc_res.rhf_energy_hartree,
                            "mp2_corr_energy_hartree": adc_res.mp2_corr_energy_hartree,
                            "mp2_os_energy_hartree": adc_res.mp2_os_energy_hartree,
                            "mp2_ss_energy_hartree": adc_res.mp2_ss_energy_hartree,
                            "ground_energy_hartree": adc_res.ground_energy_hartree,
                            "optical_gap_ev": adc_res.optical_gap_ev,
                            "lowest_triplet_ev": adc_res.lowest_triplet_ev,
                            "delta_est_ev": adc_res.delta_est_ev,
                            "post_scf_wall_sec": post_scf_sec,
                            "tddft_gpu_kernel_invocations": adc_res.gpu_kernel_invocations,
                            "tddft_gpu_fallback_invocations": adc_res.gpu_fallback_invocations,
                        });
                        excited_states_out =
                            Some(adc_res.states.iter().map(ExcitedStateJson::from).collect());
                    }
                    GasPoint::Unrestricted(_, _, _) => {
                        return Err(
                            "RI-ADC(2)/SOS-ADC(2) currently supports closed-shell singlet RHF references only"
                                .into(),
                        );
                    }
                }
            } else if cli.task == Task::TdDft {
                let td_t0 = Instant::now();
                let td_opts = calchem_tddft::TddftOptions {
                    n_states: cli.nstates,
                    tda: cli.tda,
                    manifold: cli.spin,
                    grid_level,
                    scf_options: opts.clone(),
                    ..Default::default()
                };
                match &point {
                    GasPoint::Restricted(wfn, xc_grid, engines) => {
                        eprintln!(
                            "[tddft] starting {} {} (nstates={}, spin={:?}, gpu={})...",
                            if cli.tda { "TDA" } else { "LR" },
                            cli.td_approx,
                            cli.nstates,
                            cli.spin,
                            opts.use_gpu
                        );
                        let td_res = if cli.td_approx == "ris" {
                            let ris_opts = calchem_tddft::RisOptions {
                                use_gpu: opts.use_gpu,
                                ..Default::default()
                            };
                            calchem_tddft::run_tddft_ris_from_scf(
                                &mol,
                                &basis,
                                wfn.clone(),
                                xc_grid.as_ref().map(|(f, _)| *f),
                                &td_opts,
                                &ris_opts,
                            )
                            .map_err(|e| e.to_string())?
                        } else {
                            calchem_tddft::run_tddft_from_scf_with_grid_and_engines(
                                &mol,
                                &basis,
                                wfn,
                                xc_grid.as_ref().map(|(f, g)| (*f, g)),
                                &td_opts,
                                None,
                                Some(engines),
                            )
                            .map_err(|e| e.to_string())?
                        };
                        let _td_post_scf_sec = td_t0.elapsed().as_secs_f64();
                        let required = if cli.spin == SpinManifold::Both { 2 } else { 1 };
                        if td_res.states.len() / required != cli.nstates {
                            return Err(format!(
                                "Requested {} roots per manifold, obtained {} total roots",
                                cli.nstates,
                                td_res.states.len()
                            ));
                        }
                        extra_gpu_kernels += td_res.gpu_kernel_invocations;
                        extra_gpu_fallbacks += td_res.gpu_fallback_invocations;
                        settings = serde_json::json!({
                            "td_mode": if cli.tda { "tda" } else { "lr" },
                            "td_approx": cli.td_approx,
                            "post_scf_wall_sec": _td_post_scf_sec,
                            "manifold": cli.spin,
                            "roots_per_manifold": cli.nstates,
                            "occupied": td_res.n_occ,
                            "virtual": td_res.n_virt,
                            "singlet_iterations": td_res.davidson_iterations_singlet,
                            "triplet_iterations": td_res.davidson_iterations_triplet,
                            "tddft_gpu_kernel_invocations": td_res.gpu_kernel_invocations,
                            "tddft_gpu_fallback_invocations": td_res.gpu_fallback_invocations
                        });
                        let target_root = cli.root.unwrap_or(1);
                        let target_mult = if cli.spin == SpinManifold::Triplet {
                            3
                        } else {
                            1
                        };
                        let target_state = td_res
                            .states
                            .iter()
                            .find(|st| {
                                st.multiplicity == target_mult && st.manifold_index == target_root
                            })
                            .or_else(|| td_res.states.get(target_root.saturating_sub(1)));
                        if cli.write_fchk.is_some() && cli.root.is_some() {
                            let r_opts = calchem_grad::TddftGradOptions {
                                root: target_root,
                                manifold: if target_mult == 3 {
                                    SpinManifold::Triplet
                                } else {
                                    SpinManifold::Singlet
                                },
                                z_tol: 1e-9,
                                z_max_iter: 120,
                                use_gpu: opts.use_gpu,
                                solvation: None,
                            };
                            let rel = calchem_grad::tddft_relaxed_density(
                                &mol,
                                &basis,
                                &td_res,
                                xc_grid.as_ref().map(|(f, g)| (*f, g)),
                                &r_opts,
                                Some(engines),
                            )
                            .map_err(|e| e.to_string())?;
                            fchk_ci_total_density = Some(rel.relaxed_density_total.data.clone());
                        }
                        if cli.soc {
                            let soc_res = calchem_tddft::compute_tddft_soc(&mol, &basis, &td_res)
                                .map_err(|e| e.to_string())?;
                            if let Some(obj) = settings.as_object_mut() {
                                obj.insert(
                                    "soc".into(),
                                    serde_json::to_value(&soc_res).map_err(|e| e.to_string())?,
                                );
                            }
                        }
                        if let Some(ref log_path) = cli.write_g16_log {
                            calchem_prop::write_g16_tddft_log_atomic(
                                Path::new(log_path),
                                &mol,
                                &basis,
                                &td_res,
                                opts.spherical,
                            )
                            .map_err(|e| e.to_string())?;
                            if let Some(obj) = settings.as_object_mut() {
                                obj.insert("g16_log_path".into(), serde_json::json!(log_path));
                            }
                        }
                        if let (Some(ref nto_path), Some(st)) = (&cli.write_nto_fchk, target_state)
                        {
                            let nto_meta = calchem_prop::FchkMetadata {
                                title: format!("CalChem {} ({})", cli.input_path, cli.basis),
                                job_type: "TD".into(),
                                method_label: format!("R{}", functional.to_ascii_uppercase()),
                                basis_name: cli.basis.clone(),
                                spherical: opts.spherical,
                                total_energy_hartree: Some(st.total_energy_hartree),
                                ..Default::default()
                            };
                            let lambdas = calchem_prop::write_nto_fchk_atomic(
                                Path::new(nto_path),
                                &mol,
                                &basis,
                                &td_res,
                                st,
                                &nto_meta,
                            )
                            .map_err(|e| e.to_string())?;
                            if let Some(obj) = settings.as_object_mut() {
                                obj.insert("nto_fchk_path".into(), serde_json::json!(nto_path));
                                obj.insert("nto_eigenvalues".into(), serde_json::json!(lambdas));
                            }
                        }
                        if cli.hole_electron {
                            if let Some(st) = target_state {
                                let he = calchem_prop::compute_hole_electron_analysis(
                                    &mol, &basis, &td_res, st,
                                )
                                .map_err(|e| e.to_string())?;
                                if let Some(obj) = settings.as_object_mut() {
                                    obj.insert(
                                        "hole_electron".into(),
                                        serde_json::to_value(&he).map_err(|e| e.to_string())?,
                                    );
                                }
                            }
                        }
                        let es: Vec<ExcitedStateJson> =
                            td_res.states.iter().map(ExcitedStateJson::from).collect();
                        if let (Some(ref base), Some(ref fp)) = (&cli.checkpoint, &model_fp) {
                            let td_path =
                                checkpoint::resolve_ckpt_path(base, "tddft.checkpoint.json");
                            let td_ckpt = checkpoint::TddftCheckpoint {
                                schema_version: checkpoint::CKPT_SCHEMA_VERSION,
                                model_fingerprint: fp.clone(),
                                geometry_sha256: initial_geom_hash.clone(),
                                n_states: cli.nstates,
                                tda: cli.tda,
                                converged: true,
                                energies_ev: es.iter().map(|s| s.energy_ev).collect(),
                                oscillator_strengths: es
                                    .iter()
                                    .map(|s| s.oscillator_strength)
                                    .collect(),
                                states_json: serde_json::to_value(&es)
                                    .map_err(|e| e.to_string())?,
                            };
                            checkpoint::write_json_atomic(&td_path, &td_ckpt)?;
                        }
                        excited_states_out = Some(es);
                    }
                    GasPoint::Unrestricted(wfn, xc_grid, engines) => {
                        let td_res = calchem_tddft::run_uks_tddft_from_scf_with_grid_and_engines(
                            &mol,
                            &basis,
                            wfn,
                            xc_grid.as_ref().map(|(f, g)| (*f, g)),
                            &td_opts,
                            None,
                            Some(engines),
                        )
                        .map_err(|e| e.to_string())?;
                        if td_res.states.len() != cli.nstates {
                            return Err(format!(
                                "Requested {} unrestricted roots, obtained {}",
                                cli.nstates,
                                td_res.states.len()
                            ));
                        }
                        extra_gpu_kernels += td_res.gpu_kernel_invocations;
                        extra_gpu_fallbacks += td_res.gpu_fallback_invocations;
                        settings = serde_json::json!({
                            "td_mode": if cli.tda { "tda" } else { "lr" },
                            "manifold": "unrestricted",
                            "roots": cli.nstates,
                            "ground_s_squared": td_res.ground_s_squared,
                            "occupied_alpha": td_res.n_occ_alpha,
                            "virtual_alpha": td_res.n_virt_alpha,
                            "occupied_beta": td_res.n_occ_beta,
                            "virtual_beta": td_res.n_virt_beta,
                            "davidson_iterations": td_res.davidson_iterations,
                            "tddft_gpu_kernel_invocations": td_res.gpu_kernel_invocations,
                            "tddft_gpu_fallback_invocations": td_res.gpu_fallback_invocations
                        });
                        excited_states_out =
                            Some(td_res.states.iter().map(ExcitedStateJson::from).collect());
                    }
                }
            }
        }
        Task::Coupling => {
            let frag_split = cli.frag_split.ok_or("Missing --frag-split")?;
            let c_opts = calchem_prop::CouplingOptions {
                frag_split,
                charge_a: 0,
                charge_b: mol.charge,
                basis_name: cli.basis.clone(),
                xc: is_dft.then_some(xc),
                grid_level,
                scf_options: opts.clone(),
                counterpoise: cli.counterpoise,
            };
            let start = Instant::now();
            let c_res = calchem_prop::compute_dimer_electronic_coupling(&mol, &c_opts)
                .map_err(|e| e.to_string())?;
            scf_time = start.elapsed();
            scf = ScfSummary {
                converged: true,
                iterations: 0,
                total_energy_hartree: c_res.dimer_energy_hartree,
                electronic_energy_hartree: 0.0,
                nuclear_repulsion_hartree: 0.0,
                homo_hartree: None,
                lumo_hartree: None,
                diagnostics: calchem_model::ScfDiagnostics {
                    iterations: 0,
                    energy_history: Vec::new(),
                    rms_density_history: Vec::new(),
                    diis_error_history: Vec::new(),
                    gpu_kernel_invocations: 0,
                    gpu_fallback_invocations: 0,
                    diis_disk_backed: false,
                    rij_metric_truncated_modes: 0,
                    jfit_basis: cli.jfit_basis,
                    lindep_dropped_modes: 0,
                },
            };
            task_converged = true;
            e_disp = None;
            e_gcp = None;
            final_energy = c_res.dimer_energy_hartree;
            extra_gpu_kernels += c_res.gpu_kernel_invocations;
            extra_gpu_fallbacks += c_res.gpu_fallback_invocations;
            settings = serde_json::to_value(&c_res).map_err(|e| e.to_string())?;
        }
        Task::Opt if is_cas => {
            if is_nevpt2 {
                return Err("NEVPT2 geometry optimization is not yet supported; use --method casscf".into());
            }
            let ne = cli.cas_electrons.ok_or("Missing --cas-electrons for CASSCF opt")?;
            let no = cli.cas_orbitals.ok_or("Missing --cas-orbitals for CASSCF opt")?;
            let target_root = cli.root.unwrap_or(0);
            let cas_opts = calchem_scf::CasscfOptions {
                n_act_elec: ne,
                n_act_orb: no,
                multiplicity: mol.multiplicity,
                n_states: cli.sa_states,
                active_indices: cli.cas_active_indices.clone(),
                use_ri: cli.rij,
                use_gpu: opts.use_gpu,
                max_iter: cli.max_iter.min(150),
                conv_energy: if cli.conv_energy_set {
                    cli.conv_energy
                } else {
                    1e-10
                },
                conv_grad: if cli.conv_density_set {
                    cli.conv_density
                } else {
                    1e-7
                },
                spin_penalty: 1.5,
                heartbeat: true,
            };
            let t_cas_opt = Instant::now();
            let opt_res = calchem_opt::optimize_casscf_geometry(
                &mol,
                &cli.basis,
                &cas_opts,
                &opts,
                target_root,
                cli.opt_max_cycles,
                cli.optimizer.max_force,
                cli.optimizer.rms_force,
                cli.optimizer.max_step_bohr,
            )
            .map_err(|e| e.to_string())?;
            scf_time = t_cas_opt.elapsed();
            task_converged = opt_res.converged;
            e_disp = None;
            e_gcp = None;
            final_energy = opt_res.final_energy_hartree;
            final_geom_hash = checkpoint::geometry_sha256(&opt_res.molecule);
            final_export_mol = Some(opt_res.molecule.clone());
            opt_atoms_out = Some(molecule_to_xyz_atoms(&opt_res.molecule));
            total_gpu_kernels_override = Some(opt_res.gpu_kernel_invocations);
            total_gpu_fallbacks_override = Some(opt_res.gpu_fallback_invocations);
            max_g_val = Some(opt_res.max_force);
            rms_g_val = Some(opt_res.rms_force);
            scf = ScfSummary {
                converged: opt_res.converged,
                iterations: opt_res.steps,
                total_energy_hartree: opt_res.final_energy_hartree,
                electronic_energy_hartree: 0.0,
                nuclear_repulsion_hartree: 0.0,
                homo_hartree: None,
                lumo_hartree: None,
                diagnostics: calchem_model::ScfDiagnostics {
                    iterations: opt_res.steps,
                    energy_history: Vec::new(),
                    rms_density_history: Vec::new(),
                    diis_error_history: Vec::new(),
                    gpu_kernel_invocations: opt_res.gpu_kernel_invocations,
                    gpu_fallback_invocations: opt_res.gpu_fallback_invocations,
                    diis_disk_backed: false,
                    rij_metric_truncated_modes: 0,
                    jfit_basis: opts.jfit_basis,
                    lindep_dropped_modes: 0,
                },
            };
            settings = serde_json::json!({
                "multireference": if cli.sa_states > 1 { "sa_casscf" } else { "casscf" },
                "cas_electrons": ne,
                "cas_orbitals": no,
                "sa_states": cli.sa_states,
                "target_root": target_root,
                "relativistic": opts.relativistic.as_str(),
                "spherical": cli.spherical,
                "use_ri": cli.rij,
                "steps": opt_res.steps,
                "history": opt_res.history,
                "opt_gpu_kernel_invocations": opt_res.gpu_kernel_invocations,
                "opt_gpu_fallback_invocations": opt_res.gpu_fallback_invocations,
            });
        }
        Task::Opt => {
            let mut opt_scf_opts = opts.clone();
            if !cli.conv_energy_set {
                opt_scf_opts.conv_energy = opt_scf_opts
                    .conv_energy
                    .min(cli.optimizer.scf_options.conv_energy);
            }
            if !cli.conv_density_set {
                opt_scf_opts.conv_density = opt_scf_opts
                    .conv_density
                    .min(cli.optimizer.scf_options.conv_density);
            }
            let opt_opts = calchem_opt::OptOptions {
                max_steps: cli.opt_max_cycles,
                reference,
                grid_level,
                dispersion: cli.dispersion.clone(),
                gcp: cli.is_r2scan3c,
                solvent: resolved_solvent.as_ref().map(|(n, _)| n.clone()),
                solvent_model: cli.solv_model.clone(),
                cav_radii: cli.cav_radii.clone(),
                scf_options: opt_scf_opts.clone(),
                excited_root: cli.root,
                td_tda: cli.tda,
                td_manifold: cli.spin,
                td_nstates: cli.nstates,
                root_track: cli.root_track,
                solv_response_mode: if cli.solv_neq {
                    calchem_solv::SolvationResponseMode::NonEquilibrium
                } else {
                    calchem_solv::SolvationResponseMode::Equilibrium
                },
                mp2_corr: is_mp2,
                scs_mp2: cli.scs_mp2,
                full_core: cli.full_core,
                basis_file: cli.basis_file.clone(),
                ..cli.optimizer.clone()
            };
            let mut progress = checkpoint::Progress::new(&cli, &mol, &opt_opts)?;
            let resume = progress.load(cli.resume.as_deref())?;
            let opt_res = match calchem_opt::optimize_geometry_observed(
                &mol,
                &cli.basis,
                &opt_opts,
                resume,
                &mut progress,
            ) {
                Ok(r) => r,
                Err(e) => {
                    if let (Some(cp), Some((step, energy, max_f))) =
                        (progress.path(), progress.last_saved())
                    {
                        eprintln!(
                            "opt partial checkpoint preserved at {} (last_step={step} E={energy:.12} max_force={max_f:.4e})",
                            cp.display()
                        );
                    }
                    return Err(e.to_string());
                }
            };
            task_converged = opt_res.converged;
            final_geom_hash = checkpoint::geometry_sha256(&opt_res.molecule);
            final_export_mol = Some(opt_res.molecule.clone());
            scf = opt_res
                .final_scf
                .ok_or("Missing final SCF diagnostics")?;
            total_gpu_kernels_override = Some(opt_res.gpu_kernel_invocations);
            total_gpu_fallbacks_override = Some(opt_res.gpu_fallback_invocations);
            let (d_val, g_val, _) = eval_empirical(&opt_res.molecule)?;
            e_disp = d_val;
            e_gcp = g_val;
            let opt_final_td_wfn = opt_res
                .final_tddft
                .as_ref()
                .map(|td| td.scf_wavefunction.clone());
            if let Some(ref td_final) = opt_res.final_tddft {
                excited_states_out = Some(
                    td_final
                        .states
                        .iter()
                        .map(ExcitedStateJson::from)
                        .collect(),
                );
            }
            let target_mult = if cli.spin == SpinManifold::Triplet {
                3
            } else {
                1
            };
            let target_opt_ex_ev = cli.root.and_then(|r| {
                opt_res.final_tddft.as_ref().and_then(|td| {
                    td.states
                        .iter()
                        .find(|s| s.multiplicity == target_mult && s.manifold_index == r)
                        .map(|s| s.excitation_energy_ev)
                })
            });
            settings = serde_json::json!({
                "options": opt_opts,
                "steps": opt_res.steps,
                "history": opt_res.history,
                "checkpoint": progress.path().map(|p| p.display().to_string()),
                "excited_root": cli.root,
                "final_excitation_energy_ev": target_opt_ex_ev,
                "opt_gpu_kernel_invocations": opt_res.gpu_kernel_invocations,
                "opt_gpu_fallback_invocations": opt_res.gpu_fallback_invocations
            });
            if let Some(last) = opt_res.history.last() {
                max_g_val = Some(last.max_force);
                rms_g_val = Some(last.rms_force);
            }
            grad_out = Some(opt_res.gradient);
            final_energy = opt_res.energy_hartree;
            opt_atoms_out = Some(molecule_to_xyz_atoms(&opt_res.molecule));
            if cli.write_fchk.is_some() && opt_res.converged {
                let opt_mol = opt_res.molecule.clone();
                let opt_basis = if let Some(ref bf) = cli.basis_file {
                    let (bs, _) = BasisSet::from_external_file(Path::new(bf), &opt_mol)
                        .map_err(|e| e.to_string())?;
                    bs
                } else {
                    BasisSet::from_name(&cli.basis, &opt_mol).map_err(|e| e.to_string())?
                };
                let owned = if let Some(w_td) = opt_final_td_wfn {
                    OwnedFchkWfn::Restricted(w_td)
                } else if let (Some(model), Some((_, solvent))) = (solv, resolved_solvent) {
                    let solv_opts =
                        build_solvation_options(model, solvent, cli.cav_radii.as_deref());
                    let opt_grid = is_dft.then(|| {
                        calchem_dft::MolecularGrid::build_for_basis(&opt_mol, &opt_basis, grid_level)
                    });
                    let res = calchem_solv::run_scrf_solvated_only_with_grid(
                        &opt_mol,
                        &opt_basis,
                        &opt_scf_opts,
                        &solv_opts,
                        is_dft.then_some(xc),
                        opt_grid.as_ref(),
                    )
                    .map_err(|e| e.to_string())?;
                    OwnedFchkWfn::Restricted(res.wavefunction)
                } else {
                    let pt = GasPoint::solve(
                        &opt_mol,
                        &opt_basis,
                        reference,
                        grid_level,
                        &opt_scf_opts,
                    )
                    .map_err(|e| e.to_string())?;
                    match pt {
                        GasPoint::Restricted(w, _, _) => OwnedFchkWfn::Restricted(w),
                        GasPoint::Unrestricted(w, _, _) => OwnedFchkWfn::Unrestricted(w),
                    }
                };
                fchk_payload = Some((opt_mol, opt_basis, owned));
            }
        }
        Task::Neb | Task::NebTs => {
            let prod_path = cli
                .product_path
                .as_deref()
                .ok_or_else(|| "--task neb/neb-ts requires --product <product.xyz>".to_string())?;
            let mut prod_mol = load_molecule(prod_path)?;
            if let Some(c) = cli.charge_override {
                prod_mol.charge = c;
            }
            if let Some(m) = cli.mult_override {
                prod_mol.multiplicity = m;
            }
            let mut neb_scf_opts = opts.clone();
            if !cli.conv_energy_set {
                neb_scf_opts.conv_energy = neb_scf_opts.conv_energy.min(1e-10);
            }
            if !cli.conv_density_set {
                neb_scf_opts.conv_density = neb_scf_opts.conv_density.min(1e-9);
            }
            let resume_ckpt: Option<calchem_opt::NebCheckpoint> = if let Some(ref rp) = cli.resume {
                let txt = std::fs::read_to_string(rp)
                    .map_err(|e| format!("Failed reading NEB checkpoint '{rp}': {e}"))?;
                Some(
                    serde_json::from_str(strip_utf8_bom(&txt))
                        .map_err(|e| format!("Invalid NEB checkpoint JSON: {e}"))?,
                )
            } else {
                None
            };
            let neb_opts = calchem_opt::NebOptions {
                n_images: cli.n_images,
                max_iter: cli.opt_max_cycles,
                max_force: cli.optimizer.max_force,
                rms_force: cli.optimizer.rms_force,
                run_ts_refinement: cli.task == Task::NebTs,
                checkpoint_path: cli.checkpoint.clone(),
                reference,
                grid_level,
                hessian_mode: cli.hessian_mode,
                scf_options: neb_scf_opts.clone(),
                point_charges: point_charges.clone(),
                ..calchem_opt::NebOptions::default()
            };
            eprintln!(
                "[neb] starting {} ({} images, max_iter={})...",
                if cli.task == Task::NebTs {
                    "NEB-TS"
                } else {
                    "CI-NEB"
                },
                cli.n_images,
                cli.opt_max_cycles
            );
            let neb_res = calchem_opt::run_neb(
                &mol,
                &prod_mol,
                &cli.basis,
                &neb_opts,
                resume_ckpt.as_ref(),
            )
            .map_err(|e| e.to_string())?;
            if let Some(ref tp) = cli.traj_out {
                calchem_opt::write_neb_path_xyz(Path::new(tp), &neb_res)
                    .map_err(|e| e.to_string())?;
            }
            task_converged = if let Some(ref ts) = neb_res.ts_result {
                ts.converged
            } else {
                neb_res.converged
            };
            total_gpu_kernels_override = Some(neb_res.total_gpu_kernels);
            total_gpu_fallbacks_override = Some(neb_res.total_gpu_fallbacks);
            e_disp = None;
            e_gcp = None;
            final_energy = 0.0;
            if let Some(ref ts) = neb_res.ts_result {
                final_energy = ts.energy_hartree;
                final_geom_hash = checkpoint::geometry_sha256(&ts.molecule);
                final_export_mol = Some(ts.molecule.clone());
                grad_out = Some(ts.gradient.clone());
                opt_atoms_out = Some(molecule_to_xyz_atoms(&ts.molecule));
            } else if let Some(ci) = neb_res.images.get(neb_res.climbing_image_index) {
                final_energy = ci.energy_hartree;
                final_geom_hash = checkpoint::geometry_sha256(&ci.molecule);
                final_export_mol = Some(ci.molecule.clone());
            }
            scf = ScfSummary {
                converged: task_converged,
                iterations: neb_res.iterations,
                total_energy_hartree: final_energy,
                electronic_energy_hartree: 0.0,
                nuclear_repulsion_hartree: 0.0,
                homo_hartree: None,
                lumo_hartree: None,
                diagnostics: calchem_model::ScfDiagnostics {
                    iterations: neb_res.iterations,
                    energy_history: Vec::new(),
                    rms_density_history: Vec::new(),
                    diis_error_history: Vec::new(),
                    gpu_kernel_invocations: neb_res.total_gpu_kernels,
                    gpu_fallback_invocations: neb_res.total_gpu_fallbacks,
                    diis_disk_backed: false,
                    rij_metric_truncated_modes: 0,
                    jfit_basis: opts.jfit_basis,
                    lindep_dropped_modes: 0,
                },
            };
            settings = serde_json::json!({
                "neb_converged": neb_res.converged,
                "neb_iterations": neb_res.iterations,
                "n_images": neb_res.images.len(),
                "climbing_image_index": neb_res.climbing_image_index,
                "neb_barrier_forward_kcal_mol": neb_res.neb_barrier_forward_kcal_mol,
                "neb_barrier_reverse_kcal_mol": neb_res.neb_barrier_reverse_kcal_mol,
                "image_energies_hartree": neb_res.images.iter().map(|im| im.energy_hartree).collect::<Vec<_>>(),
                "image_rel_kcal_mol": neb_res.images.iter().map(|im| im.rel_energy_kcal_mol).collect::<Vec<_>>(),
                "ts_n_imag": neb_res.ts_n_imag,
                "ts_imaginary_frequencies_cm": neb_res.ts_imaginary_frequencies_cm,
                "ts_barrier_forward_kcal_mol": neb_res.ts_barrier_forward_kcal_mol,
                "ts_barrier_reverse_kcal_mol": neb_res.ts_barrier_reverse_kcal_mol,
                "traj_xyz_path": cli.traj_out,
            });
        }
        Task::Mecp => {
            let solv_pair = solv.zip(resolved_solvent.as_ref().map(|(_, s)| s.clone()));
            let out = run_mecp_task(&cli, &mol, &opts, reference, grid_level, solv_pair)?;
            task_converged = out.task_converged;
            scf_time = out.scf_time;
            e_disp = out.e_disp;
            e_gcp = out.e_gcp;
            final_energy = out.final_energy;
            if let Some(gh) = out.final_geom_hash {
                final_geom_hash = gh;
            }
            if let Some(ref em) = out.final_export_mol {
                opt_atoms_out = Some(molecule_to_xyz_atoms(em));
            }
            final_export_mol = out.final_export_mol;
            total_gpu_kernels_override = out.total_gpu_kernels_override;
            total_gpu_fallbacks_override = out.total_gpu_fallbacks_override;
            scf = out.scf;
            settings = out.settings;
        }
        Task::Scan | Task::Aimd => {
            let out = if cli.task == Task::Scan {
                run_scan_task(&cli, &mol, &opts, reference, grid_level, &point_charges)?
            } else {
                run_aimd_task(&cli, &mol, &opts, reference, grid_level, &point_charges)?
            };
            task_converged = out.task_converged;
            e_disp = out.e_disp;
            e_gcp = out.e_gcp;
            final_energy = out.final_energy;
            if let Some(gh) = out.final_geom_hash {
                final_geom_hash = gh;
            }
            final_export_mol = out.final_export_mol;
            total_gpu_kernels_override = out.total_gpu_kernels_override;
            total_gpu_fallbacks_override = out.total_gpu_fallbacks_override;
            scf = out.scf;
            settings = out.settings;
        }
        Task::Ts => {
            if (cli.cosx || cli.hessian_mode == calchem_vib::HessianMode::Analytic)
                && (mol.multiplicity != 1 || mol.nelectron().map(|ne| ne % 2 != 0).unwrap_or(true))
            {
                return Err(format!(
                    "--task ts analytical Hessian/--cosx requires closed-shell singlet (mult=1, even electrons; got mult={})",
                    mol.multiplicity
                ));
            }
            let mut ts_scf_opts = opts.clone();
            if !cli.conv_energy_set {
                ts_scf_opts.conv_energy = ts_scf_opts.conv_energy.min(1e-11);
            }
            if !cli.conv_density_set {
                ts_scf_opts.conv_density = ts_scf_opts.conv_density.min(1e-10);
            }
            let ts_opts = calchem_opt::TsOptions {
                max_steps: cli.opt_max_cycles,
                max_force: cli.optimizer.max_force,
                rms_force: cli.optimizer.rms_force,
                max_displacement: cli.optimizer.max_displacement,
                reference,
                grid_level,
                hessian_mode: cli.hessian_mode,
                scf_options: ts_scf_opts.clone(),
                ..calchem_opt::TsOptions::default()
            };
            let ts_res = calchem_opt::search_transition_state(&mol, &cli.basis, &ts_opts)
                .map_err(|e| e.to_string())?;
            task_converged = ts_res.converged;
            final_geom_hash = checkpoint::geometry_sha256(&ts_res.molecule);
            final_export_mol = Some(ts_res.molecule.clone());
            let ts_basis =
                BasisSet::from_name(&cli.basis, &ts_res.molecule).map_err(|e| e.to_string())?;
            let point =
                GasPoint::solve(&ts_res.molecule, &ts_basis, reference, grid_level, &ts_scf_opts)
                    .map_err(|e| e.to_string())?;
            scf = point.summary();
            e_disp = None;
            e_gcp = None;
            final_energy = ts_res.energy_hartree;
            grad_out = Some(ts_res.gradient.clone());
            if let Some(last) = ts_res.history.last() {
                max_g_val = Some(last.max_force);
                rms_g_val = Some(last.rms_force);
            }
            opt_atoms_out = Some(molecule_to_xyz_atoms(&ts_res.molecule));
            if cli.write_fchk.is_some() && ts_res.converged {
                let owned = match &point {
                    GasPoint::Restricted(w, _, _) => OwnedFchkWfn::Restricted(w.clone()),
                    GasPoint::Unrestricted(w, _, _) => OwnedFchkWfn::Unrestricted(w.clone()),
                };
                fchk_payload = Some((ts_res.molecule.clone(), ts_basis, owned));
            }
            settings = serde_json::json!({
                "options": ts_opts,
                "steps": ts_res.steps,
                "imaginary_frequency_cm": ts_res.imaginary_frequency_cm,
                "hessian_mode_requested": cli.hessian_mode,
                "history": ts_res.history,
            });
        }
        Task::Freq => {
            let solv_opts_opt = match (solv, resolved_solvent.as_ref()) {
                (Some(model), Some((_, solvent))) => {
                    let mut s = build_solvation_options(
                        model,
                        solvent.clone(),
                        cli.cav_radii.as_deref(),
                    );
                    s.cavity_opts.lebedev_order = calchem_solv::CavityLebedevOrder::N110;
                    Some(s)
                }
                _ => None,
            };
            let freq_opts = calchem_vib::FreqOptions {
                step_bohr: cli.freq_step,
                grid_level,
                temperature_k: 298.15,
                pressure_pa: 101325.0,
                symmetry_number: None,
                scf_options: opts.clone(),
                solvation: solv_opts_opt,
                hessian_mode: cli.hessian_mode,
            };
            let vib_method = match cli.method {
                Method::Rks => calchem_vib::VibMethod::Rks(xc),
                Method::Rhf
                | Method::Rmp2
                | Method::Rccsd
                | Method::RccsdT
                | Method::DlpnoMp2
                | Method::DlpnoCcsd
                | Method::DlpnoCcsdT => {
                    calchem_vib::VibMethod::Rhf
                }
                Method::Uks => calchem_vib::VibMethod::Uks(xc),
                Method::Uhf | Method::Ump2 | Method::Uccsd | Method::UccsdT => {
                    calchem_vib::VibMethod::Uhf
                }
                Method::Casscf | Method::Nevpt2 => {
                    return Err(
                        "Vibrational analysis is not supported for CASSCF / SC-NEVPT2".into(),
                    );
                }
            };
            let _planned_mode = calchem_vib::resolve_hessian_mode(&mol, vib_method, &freq_opts)
                .map_err(|e| e.to_string())?;
            eprintln!(
                "[freq] starting {:?} Hessian for {} atoms ({} AO, gpu={})...",
                _planned_mode,
                mol.atoms.len(),
                basis.n_ao,
                opts.use_gpu
            );
            let freq_cp_dir = cli.checkpoint.as_deref().map(Path::new);
            let freq_fp = if freq_cp_dir.is_some() {
                Some(checkpoint::freq_fingerprint(&cli, &mol, &freq_opts)?)
            } else {
                None
            };
            let (f_res, center, _correction_val) =
                calchem_vib::compute_frequencies_with_correction(
                    &mol,
                    &cli.basis,
                    vib_method,
                    &freq_opts,
                    correction.as_ref(),
                    cli.freq_jobs,
                    freq_cp_dir,
                    freq_fp.as_deref(),
                )
                .map_err(|e| e.to_string())?;
            final_energy = f_res.energy_hartree;
            scf = center;
            total_gpu_kernels_override = Some(f_res.gpu_kernel_invocations);
            total_gpu_fallbacks_override = Some(f_res.gpu_fallback_invocations);
            let (d_val, g_val, _) = eval_empirical(&mol)?;
            e_disp = d_val;
            e_gcp = g_val;
            settings = serde_json::json!({
                "hessian_mode": f_res.hessian_mode_used,
                "hessian_mode_requested": cli.hessian_mode,
                "cpks_iterations": f_res.cpks_iterations,
                "step_bohr": cli.freq_step,
                "displacement_jobs": cli.freq_jobs,
                "displaced_gradients": if f_res.hessian_mode_used == calchem_vib::HessianMode::Analytic { 0 } else { 6 * mol.atoms.len() },
                "checkpoint_dir": cli.checkpoint,
                "solvation": solv.map(|_| "scrf"),
                "model": solv,
                "solvent": resolved_solvent.as_ref().map(|(n, _)| n.as_str()),
                "cav_radii": resolved_cav_radii,
                "freq_gpu_kernel_invocations": f_res.gpu_kernel_invocations,
                "freq_gpu_fallback_invocations": f_res.gpu_fallback_invocations,
                "cartesian_hessian": if std::env::var_os("CALCHEM_EMIT_HESSIAN").is_some() {
                    Some(&f_res.cartesian_hessian.data)
                } else {
                    None
                }
            });
            freqs_out = Some(
                f_res
                    .vibrational_analysis
                    .modes
                    .iter()
                    .map(|m| m.frequency_cm)
                    .collect(),
            );
            ir_out = Some(
                f_res
                    .vibrational_analysis
                    .modes
                    .iter()
                    .map(|m| m.ir_intensity_km_mol)
                    .collect(),
            );
            zpe_out = Some(f_res.thermochemistry.zpve_hartree);
            gibbs_out = Some(f_res.thermochemistry.gibbs_free_energy_hartree);
            if cli.raman {
                if !matches!(
                    vib_method,
                    calchem_vib::VibMethod::Rhf | calchem_vib::VibMethod::Rks(_)
                ) {
                    return Err("--raman currently supports closed-shell RHF/RKS only".into());
                }
                let r_step = 0.01_f64;
                let mut raman_modes = Vec::with_capacity(f_res.vibrational_analysis.modes.len());
                let mut raman_acts = Vec::with_capacity(f_res.vibrational_analysis.modes.len());
                let mut raman_deps = Vec::with_capacity(f_res.vibrational_analysis.modes.len());
                let mut raman_gpu_k = 0usize;
                let mut raman_gpu_fb = 0usize;
                let r_solv = match (solv, resolved_solvent.as_ref()) {
                    (Some(model), Some((_, solvent))) => {
                        let mut s = build_solvation_options(
                            model,
                            solvent.clone(),
                            cli.cav_radii.as_deref(),
                        );
                        s.cavity_opts.lebedev_order = calchem_solv::CavityLebedevOrder::N110;
                        Some(s)
                    }
                    _ => None,
                };
                for m in &f_res.vibrational_analysis.modes {
                    let mut mol_p = mol.clone();
                    let mut mol_m = mol.clone();
                    for (ai, atom) in mol.atoms.iter().enumerate() {
                        for q in 0..3 {
                            let dq = r_step * m.displacements[3 * ai + q];
                            mol_p.atoms[ai].position_bohr[q] = atom.position_bohr[q] + dq;
                            mol_m.atoms[ai].position_bohr[q] = atom.position_bohr[q] - dq;
                        }
                    }
                    let ap = calchem_vib::compute_static_polarizability(
                        &mol_p,
                        &cli.basis,
                        vib_method,
                        &opts,
                        grid_level,
                        r_solv.as_ref(),
                    )
                    .map_err(|e| e.to_string())?;
                    let am = calchem_vib::compute_static_polarizability(
                        &mol_m,
                        &cli.basis,
                        vib_method,
                        &opts,
                        grid_level,
                        r_solv.as_ref(),
                    )
                    .map_err(|e| e.to_string())?;
                    raman_gpu_k += ap.gpu_kernel_invocations + am.gpu_kernel_invocations;
                    raman_gpu_fb += ap.gpu_fallback_invocations + am.gpu_fallback_invocations;
                    let inv_denom = 1.0 / (2.0 * r_step * m.reduced_mass_amu.max(1e-12).sqrt());
                    let mut dalpha_dq = [[0.0f64; 3]; 3];
                    for a in 0..3 {
                        for b in 0..3 {
                            dalpha_dq[a][b] = (ap.polarizability.tensor_au[a][b]
                                - am.polarizability.tensor_au[a][b])
                                * inv_denom;
                        }
                    }
                    let rm = calchem_prop::spectroscopy::raman_activity_from_derivative(
                        m.mode_index,
                        m.frequency_cm,
                        dalpha_dq,
                    );
                    raman_acts.push(rm.activity_ang4_amu);
                    raman_deps.push(rm.depolarization_ratio);
                    raman_modes.push(rm);
                }
                if let Some(obj) = settings.as_object_mut() {
                    obj.insert("raman_step_bohr".to_string(), serde_json::json!(r_step));
                    obj.insert(
                        "raman_activities_ang4_amu".to_string(),
                        serde_json::json!(raman_acts),
                    );
                    obj.insert(
                        "raman_depolarization_ratios".to_string(),
                        serde_json::json!(raman_deps),
                    );
                    obj.insert("raman_modes".to_string(), serde_json::json!(raman_modes));
                    obj.insert(
                        "raman_gpu_kernel_invocations".to_string(),
                        serde_json::json!(raman_gpu_k),
                    );
                    obj.insert(
                        "raman_gpu_fallback_invocations".to_string(),
                        serde_json::json!(raman_gpu_fb),
                    );
                }
                total_gpu_kernels_override = Some(f_res.gpu_kernel_invocations + raman_gpu_k);
                total_gpu_fallbacks_override =
                    Some(f_res.gpu_fallback_invocations + raman_gpu_fb);
            }
        }
        Task::Polar => {
            let solv_opts_opt = match (solv, resolved_solvent.as_ref()) {
                (Some(model), Some((_, solvent))) => {
                    let mut s = build_solvation_options(
                        model,
                        solvent.clone(),
                        cli.cav_radii.as_deref(),
                    );
                    s.cavity_opts.lebedev_order = calchem_solv::CavityLebedevOrder::N110;
                    Some(s)
                }
                _ => None,
            };
            let vib_method = match cli.method {
                Method::Rks => calchem_vib::VibMethod::Rks(xc),
                Method::Rhf => calchem_vib::VibMethod::Rhf,
                _ => return Err("--task polar currently supports closed-shell RHF/RKS only".into()),
            };
            let p_res = if cli.checkpoint.is_some() || cli.resume.is_some() {
                let model_fp = checkpoint::scf_model_fingerprint(&cli, &mol, basis.n_ao)?;
                let xc_opt = vib_method.xc_functional();
                let grid_opt = xc_opt
                    .map(|_| calchem_dft::MolecularGrid::build_for_basis(&mol, &basis, grid_level));
                let mut tight_scf = opts.clone();
                tight_scf.conv_energy = tight_scf.conv_energy.min(1e-11);
                tight_scf.conv_density = tight_scf.conv_density.min(1e-10);
                if tight_scf.max_iter >= 10 && tight_scf.max_iter <= 100 {
                    tight_scf.max_iter = 150;
                }
                let solve_polar_scf = |guess: Option<&calchem_scf::InitialGuess>| -> Result<
                    (
                        calchem_model::ScfWavefunction,
                        calchem_scf::ScfReusableEngines,
                    ),
                    String,
                > {
                    match (xc_opt, grid_opt.as_ref()) {
                        (None, _) => {
                            calchem_scf::rhf_with_guess_with_engines(&mol, &basis, &tight_scf, guess)
                                .map_err(|e| e.to_string())
                        }
                        (Some(func), Some(g)) => {
                            calchem_scf::rks_with_grid_and_guess_with_engines(
                                &mol, &basis, func, g, &tight_scf, guess,
                            )
                            .map_err(|e| e.to_string())
                        }
                        (Some(_), None) => Err("Missing DFT molecular grid".into()),
                    }
                };
                let (wf, engines) = if let Some(ref base) = cli.resume {
                    let sp = checkpoint::resolve_ckpt_path(base, "scf.checkpoint.json");
                    let ckpt = checkpoint::load_scf_checkpoint(&sp, &model_fp, &initial_geom_hash)?;
                    if ckpt.converged {
                        if let Some(wf) = ckpt.restricted_wfn {
                            eprintln!(
                                "Polar SCF checkpoint hit (converged, E={:.12} Ha): skipping redundant SCF",
                                wf.total_energy_hartree
                            );
                            (wf, calchem_scf::ScfReusableEngines::default())
                        } else {
                            let guess = ckpt.to_initial_guess();
                            solve_polar_scf(guess.as_ref())?
                        }
                    } else {
                        let guess = ckpt.to_initial_guess();
                        solve_polar_scf(guess.as_ref())?
                    }
                } else {
                    solve_polar_scf(None)?
                };
                if let Some(ref base) = cli.checkpoint {
                    let sp = checkpoint::resolve_ckpt_path(base, "scf.checkpoint.json");
                    let scf_ckpt = checkpoint::ScfCheckpoint::from_restricted(
                        model_fp.clone(),
                        initial_geom_hash.clone(),
                        format!("{:?}", cli.method).to_ascii_lowercase(),
                        functional.to_string(),
                        cli.basis.clone(),
                        &wf,
                    );
                    checkpoint::write_json_atomic(&sp, &scf_ckpt)?;
                }
                let seed_u: Option<Vec<Vec<f64>>> = if let Some(ref base) = cli.resume {
                    let cp = checkpoint::resolve_ckpt_path(base, "cpks_polar.checkpoint.json");
                    checkpoint::load_cpks_checkpoint(&cp, &model_fp, &initial_geom_hash, "polar")?
                        .map(|c| {
                            eprintln!(
                                "Polar CPKS checkpoint loaded (iter={}, max_res={:.3e})",
                                c.iteration, c.max_residual_inf
                            );
                            c.u_vecs
                        })
                } else {
                    None
                };
                let cpks_save_path = cli
                    .checkpoint
                    .as_deref()
                    .map(|b| checkpoint::resolve_ckpt_path(b, "cpks_polar.checkpoint.json"));
                let fp_cb = model_fp.clone();
                let gh_cb = initial_geom_hash.clone();
                let n_ao_cb = wf.n_ao;
                let n_mo_cb = wf.n_mo;
                let mut cb = |iter: usize, max_r: f64, u_vecs: &[Vec<f64>]| {
                    if let Some(ref path) = cpks_save_path {
                        let c = checkpoint::CpksCheckpoint {
                            schema_version: checkpoint::CKPT_SCHEMA_VERSION,
                            model_fingerprint: fp_cb.clone(),
                            geometry_sha256: gh_cb.clone(),
                            kind: "polar".into(),
                            n_ao: n_ao_cb,
                            n_mo: n_mo_cb,
                            iteration: iter,
                            max_residual_inf: max_r,
                            converged: max_r <= 1e-9,
                            u_vecs: u_vecs.to_vec(),
                        };
                        let _ = checkpoint::write_json_atomic(path, &c);
                    }
                };
                let (
                    polar,
                    cpks_iterations,
                    max_residual_inf,
                    gpu_kernel_invocations,
                    gpu_fallback_invocations,
                ) = calchem_vib::compute_static_polarizability_from_wfn_with_cpks_hooks(
                    &mol,
                    &basis,
                    &wf,
                    &tight_scf,
                    vib_method,
                    grid_opt.as_ref(),
                    &engines,
                    None,
                    1e-9,
                    120,
                    seed_u.as_deref(),
                    Some(&mut cb),
                )
                .map_err(|e| e.to_string())?;
                calchem_vib::StaticPolarizabilityOutput {
                    polarizability: polar,
                    scf_summary: ScfSummary::from(&wf),
                    cpks_iterations,
                    max_residual_inf,
                    gpu_kernel_invocations,
                    gpu_fallback_invocations,
                }
            } else {
                calchem_vib::compute_static_polarizability(
                    &mol,
                    &cli.basis,
                    vib_method,
                    &opts,
                    grid_level,
                    solv_opts_opt.as_ref(),
                )
                .map_err(|e| e.to_string())?
            };
            final_energy = p_res.scf_summary.total_energy_hartree;
            scf = p_res.scf_summary;
            total_gpu_kernels_override = Some(p_res.gpu_kernel_invocations);
            total_gpu_fallbacks_override = Some(p_res.gpu_fallback_invocations);
            let (d_val, g_val, _) = eval_empirical(&mol)?;
            e_disp = d_val;
            e_gcp = g_val;
            settings = serde_json::json!({
                "tensor_au": p_res.polarizability.tensor_au,
                "isotropic_au": p_res.polarizability.isotropic_au,
                "isotropic_ang3": p_res.polarizability.isotropic_ang3,
                "anisotropic_au": p_res.polarizability.anisotropic_au,
                "cpks_iterations": p_res.cpks_iterations,
                "max_residual_inf": p_res.max_residual_inf,
                "gpu_kernel_invocations": p_res.gpu_kernel_invocations,
                "gpu_fallback_invocations": p_res.gpu_fallback_invocations,
                "solvation": solv.map(|_| "scrf"),
                "model": solv,
                "solvent": resolved_solvent.as_ref().map(|(n, _)| n.as_str()),
                "cav_radii": resolved_cav_radii,
            });
        }
        Task::Nmr => {
            eprintln!(
                "[nmr] starting GIAO NMR for {} atoms ({} AO, gpu={})...",
                mol.atoms.len(),
                basis.n_ao,
                opts.use_gpu
            );
            let solv_opts_opt = match (solv, resolved_solvent.as_ref()) {
                (Some(model), Some((_, solvent))) => {
                    let mut s = build_solvation_options(
                        model,
                        solvent.clone(),
                        cli.cav_radii.as_deref(),
                    );
                    s.cavity_opts.lebedev_order = calchem_solv::CavityLebedevOrder::N110;
                    Some(s)
                }
                _ => None,
            };
            let vib_method = match cli.method {
                Method::Rks => calchem_vib::VibMethod::Rks(xc),
                Method::Rhf => calchem_vib::VibMethod::Rhf,
                _ => return Err("--task nmr currently supports closed-shell RHF/RKS only".into()),
            };
            let n_res = if cli.checkpoint.is_some() || cli.resume.is_some() {
                let model_fp = checkpoint::scf_model_fingerprint(&cli, &mol, basis.n_ao)?;
                let xc_opt = vib_method.xc_functional();
                let grid_opt = xc_opt
                    .map(|_| calchem_dft::MolecularGrid::build_for_basis(&mol, &basis, grid_level));
                let mut tight_scf = opts.clone();
                tight_scf.conv_energy = tight_scf.conv_energy.min(1e-11);
                tight_scf.conv_density = tight_scf.conv_density.min(1e-10);
                if tight_scf.max_iter >= 10 && tight_scf.max_iter <= 100 {
                    tight_scf.max_iter = 150;
                }
                let solve_nmr_scf = |guess: Option<&calchem_scf::InitialGuess>| -> Result<
                    (
                        calchem_model::ScfWavefunction,
                        calchem_scf::ScfReusableEngines,
                    ),
                    String,
                > {
                    match (xc_opt, grid_opt.as_ref()) {
                        (None, _) => {
                            calchem_scf::rhf_with_guess_with_engines(&mol, &basis, &tight_scf, guess)
                                .map_err(|e| e.to_string())
                        }
                        (Some(func), Some(g)) => {
                            calchem_scf::rks_with_grid_and_guess_with_engines(
                                &mol, &basis, func, g, &tight_scf, guess,
                            )
                            .map_err(|e| e.to_string())
                        }
                        (Some(_), None) => Err("Missing DFT molecular grid".into()),
                    }
                };
                let (wf, engines) = if let Some(ref base) = cli.resume {
                    let sp = checkpoint::resolve_ckpt_path(base, "scf.checkpoint.json");
                    let ckpt = checkpoint::load_scf_checkpoint(&sp, &model_fp, &initial_geom_hash)?;
                    if ckpt.converged {
                        if let Some(wf) = ckpt.restricted_wfn {
                            eprintln!(
                                "NMR SCF checkpoint hit (converged, E={:.12} Ha): skipping redundant SCF",
                                wf.total_energy_hartree
                            );
                            (wf, calchem_scf::ScfReusableEngines::default())
                        } else {
                            let guess = ckpt.to_initial_guess();
                            solve_nmr_scf(guess.as_ref())?
                        }
                    } else {
                        let guess = ckpt.to_initial_guess();
                        solve_nmr_scf(guess.as_ref())?
                    }
                } else {
                    solve_nmr_scf(None)?
                };
                if let Some(ref base) = cli.checkpoint {
                    let sp = checkpoint::resolve_ckpt_path(base, "scf.checkpoint.json");
                    let scf_ckpt = checkpoint::ScfCheckpoint::from_restricted(
                        model_fp.clone(),
                        initial_geom_hash.clone(),
                        format!("{:?}", cli.method).to_ascii_lowercase(),
                        functional.to_string(),
                        cli.basis.clone(),
                        &wf,
                    );
                    checkpoint::write_json_atomic(&sp, &scf_ckpt)?;
                }
                let seed_u: Option<Vec<Vec<f64>>> = if let Some(ref base) = cli.resume {
                    let cp = checkpoint::resolve_ckpt_path(base, "cpks_nmr.checkpoint.json");
                    checkpoint::load_cpks_checkpoint(&cp, &model_fp, &initial_geom_hash, "nmr")?
                        .map(|c| {
                            eprintln!(
                                "NMR CPKS checkpoint loaded (iter={}, max_res={:.3e})",
                                c.iteration, c.max_residual_inf
                            );
                            c.u_vecs
                        })
                } else {
                    None
                };
                let cpks_save_path = cli
                    .checkpoint
                    .as_deref()
                    .map(|b| checkpoint::resolve_ckpt_path(b, "cpks_nmr.checkpoint.json"));
                let fp_cb = model_fp.clone();
                let gh_cb = initial_geom_hash.clone();
                let n_ao_cb = wf.n_ao;
                let n_mo_cb = wf.n_mo;
                let mut cb = |iter: usize, max_r: f64, u_vecs: &[Vec<f64>]| {
                    if let Some(ref path) = cpks_save_path {
                        let c = checkpoint::CpksCheckpoint {
                            schema_version: checkpoint::CKPT_SCHEMA_VERSION,
                            model_fingerprint: fp_cb.clone(),
                            geometry_sha256: gh_cb.clone(),
                            kind: "nmr".into(),
                            n_ao: n_ao_cb,
                            n_mo: n_mo_cb,
                            iteration: iter,
                            max_residual_inf: max_r,
                            converged: max_r <= 1e-9,
                            u_vecs: u_vecs.to_vec(),
                        };
                        let _ = checkpoint::write_json_atomic(path, &c);
                    }
                };
                let (
                    mut nmr,
                    cpks_iterations,
                    max_residual_inf,
                    gpu_kernel_invocations,
                    gpu_fallback_invocations,
                ) = calchem_vib::compute_giao_nmr_from_wfn_with_cpks_hooks(
                    &mol,
                    &basis,
                    &wf,
                    &tight_scf,
                    vib_method,
                    grid_opt.as_ref(),
                    &engines,
                    1e-9,
                    100,
                    seed_u.as_deref(),
                    Some(&mut cb),
                )
                .map_err(|e| e.to_string())?;
                nmr.gpu_kernel_invocations = gpu_kernel_invocations;
                nmr.gpu_fallback_invocations = gpu_fallback_invocations;
                calchem_vib::NmrOutput {
                    nmr,
                    scf_summary: ScfSummary::from(&wf),
                    cpks_iterations,
                    max_residual_inf,
                    gpu_kernel_invocations,
                    gpu_fallback_invocations,
                }
            } else {
                calchem_vib::compute_giao_nmr(
                    &mol,
                    &cli.basis,
                    vib_method,
                    &opts,
                    grid_level,
                    solv_opts_opt.as_ref(),
                )
                .map_err(|e| e.to_string())?
            };
            final_energy = n_res.scf_summary.total_energy_hartree;
            scf = n_res.scf_summary;
            total_gpu_kernels_override = Some(n_res.gpu_kernel_invocations);
            total_gpu_fallbacks_override = Some(n_res.gpu_fallback_invocations);
            let (d_val, g_val, _) = eval_empirical(&mol)?;
            e_disp = d_val;
            e_gcp = g_val;
            settings = serde_json::json!({
                "method": n_res.nmr.method,
                "basis": n_res.nmr.basis,
                "gauge_origin": n_res.nmr.gauge_origin,
                "atoms": n_res.nmr.atoms,
                "cpks_iterations": n_res.cpks_iterations,
                "max_residual_inf": n_res.max_residual_inf,
                "gpu_kernel_invocations": n_res.gpu_kernel_invocations,
                "gpu_fallback_invocations": n_res.gpu_fallback_invocations,
                "solvation": solv.map(|_| "scrf"),
                "model": solv,
                "solvent": resolved_solvent.as_ref().map(|(n, _)| n.as_str()),
                "cav_radii": resolved_cav_radii,
            });
        }
        Task::Vibronic | Task::CrystalEmbed => {
            return Err("Special task already routed earlier".into())
        }
        Task::Epr | Task::Conformers | Task::Charges | Task::OpvParams => {
            let out = match cli.task {
                Task::Epr => run_epr_task(
                    &cli,
                    &mol,
                    &basis,
                    &opts,
                    xc,
                    grid_level,
                    correction.as_ref(),
                )?,
                Task::Conformers => {
                    run_conformers_task(&cli, &mol, &opts, reference, grid_level)?
                }
                Task::Charges => run_charges_task(
                    &cli,
                    &mol,
                    &basis,
                    &opts,
                    reference,
                    grid_level,
                    correction.as_ref(),
                )?,
                Task::OpvParams => run_opv_params_task(
                    &cli,
                    &mol,
                    &basis,
                    &opts,
                    reference,
                    is_dft,
                    xc,
                    functional,
                    grid_level,
                    resolved_solvent.as_ref().map(|(n, _)| n.clone()),
                    correction.as_ref(),
                )?,
                _ => return Err("Unreachable task arm".into()),
            };
            scf_time = out.scf_time;
            scf = out.scf;
            task_converged = out.task_converged;
            final_energy = out.final_energy;
            e_disp = out.e_disp;
            e_gcp = out.e_gcp;
            if let Some(gh) = out.final_geom_hash {
                final_geom_hash = gh;
            }
            if out.final_export_mol.is_some() {
                final_export_mol = out.final_export_mol;
            }
            total_gpu_kernels_override = out.total_gpu_kernels_override;
            total_gpu_fallbacks_override = out.total_gpu_fallbacks_override;
            fchk_payload = out.fchk_payload;
            settings = out.settings;
        }
        Task::Pbc => {
            return Err("PBC task should have been dispatched prior to molecular SCF".into());
        }
    }

    let t_post = t_post0.elapsed();
    let all_converged = scf.converged && task_converged;
    if !all_converged {
        return Err("Calculation did not converge".into());
    }

    // Export --write-xyz / --opt-xyz Cartesian geometry
    if let Some(ref xyz_path) = cli.write_xyz {
        let atoms_for_xyz = if let Some(ref opt_atoms) = opt_atoms_out {
            opt_atoms.clone()
        } else if let Some(ref exp_mol) = final_export_mol {
            molecule_to_xyz_atoms(exp_mol)
        } else {
            molecule_to_xyz_atoms(&mol)
        };
        let comment = format!(
            "CalChem {:?} {:?}/{} ({}) E={:.12} Eh",
            cli.task, cli.method, functional, cli.basis, final_energy
        );
        write_xyz_atoms_atomic(xyz_path, &comment, &atoms_for_xyz)?;
        eprintln!(
            "[calchem] Wrote {} Cartesian atom(s) to {}",
            atoms_for_xyz.len(),
            xyz_path
        );
        if let Some(obj) = settings.as_object_mut() {
            obj.insert("xyz_path".to_string(), serde_json::json!(xyz_path));
        }
    }

    if let (Some(ref fchk_path), Some((ref fchk_mol, ref fchk_basis, ref owned_wfn))) =
        (&cli.write_fchk, &fchk_payload)
    {
        let job_type = match cli.task {
            Task::Energy => "SP",
            Task::Gradient => "Force",
            Task::Opt => "FOpt",
            Task::Mecp => "MECP",
            Task::Ts => "TS",
            Task::Neb => "NEB",
            Task::NebTs => "NEB-TS",
            Task::Scan => "Scan",
            Task::Aimd => "AIMD",
            Task::TdDft => "TD",
            Task::Adc2 => "ADC(2)",
            Task::Freq => "Freq",
            Task::Coupling => "SP",
            Task::Polar => "Polar",
            Task::Vibronic => "Vibronic",
            Task::Nmr => "NMR",
            Task::Epr => "EPR",
            Task::CrystalEmbed => "CrystalEmbed",
            Task::Conformers => "Conformers",
            Task::Charges => "Charges",
            Task::OpvParams => "OpvParams",
            Task::Pbc => "PBC",
        };
        let spin_prefix = match cli.method {
            Method::Rhf
            | Method::Rks
            | Method::Rmp2
            | Method::Rccsd
            | Method::RccsdT
            | Method::DlpnoMp2
            | Method::DlpnoCcsd
            | Method::DlpnoCcsdT => "R",
            Method::Uhf | Method::Uks | Method::Ump2 | Method::Uccsd | Method::UccsdT => "U",
            Method::Casscf | Method::Nevpt2 => "CAS",
        };
        let method_label = format!("{spin_prefix}{}", functional.to_ascii_uppercase());
        let meta = calchem_prop::FchkMetadata {
            title: format!("CalChem {} ({})", cli.input_path, cli.basis),
            job_type: job_type.to_string(),
            method_label,
            basis_name: cli.basis.clone(),
            spherical: opts.spherical,
            total_energy_hartree: Some(final_energy),
            ci_total_density_cart: fchk_ci_total_density.clone(),
            ci_spin_density_cart: fchk_ci_spin_density.clone(),
        };
        let wfn_ref = match owned_wfn {
            OwnedFchkWfn::Restricted(w) => calchem_prop::FchkWavefunction::Restricted(w),
            OwnedFchkWfn::Unrestricted(w) => calchem_prop::FchkWavefunction::Unrestricted(w),
        };
        calchem_prop::write_fchk_atomic(
            Path::new(fchk_path),
            fchk_mol,
            fchk_basis,
            wfn_ref,
            &meta,
        )
        .map_err(|e| e.to_string())?;
        if let Some(obj) = settings.as_object_mut() {
            obj.insert("fchk_path".to_string(), serde_json::json!(fchk_path));
        }
    }
    let total_gpu_kernels = total_gpu_kernels_override
        .unwrap_or(scf.diagnostics.gpu_kernel_invocations + extra_gpu_kernels);
    let total_gpu_fallbacks = total_gpu_fallbacks_override
        .unwrap_or(scf.diagnostics.gpu_fallback_invocations + extra_gpu_fallbacks);
    let lindep_dropped_modes = scf.diagnostics.lindep_dropped_modes;
    let n_subspace = if opts.spherical {
        basis.n_ao_spherical()
    } else {
        basis.n_ao
    };
    let n_mo = n_subspace.saturating_sub(lindep_dropped_modes);
    if lindep_dropped_modes > 0 {
        eprintln!(
            "Canonical orthogonalization dropped {lindep_dropped_modes} linearly dependent AO mode(s) (n_ao={n_subspace}, n_mo={n_mo}, thresh={:.2e})",
            opts.lindep_thresh
        );
    }

    let report = JsonReport {
        status: if all_converged {
            "converged"
        } else {
            "not_converged"
        },
        file: cli.input_path.clone(),
        task: cli.task,
        method: cli.method,
        xc: functional.to_string(),
        basis: cli.basis.clone(),
        n_atoms: mol.atoms.len(),
        n_ao: basis.n_ao,
        n_mo,
        lindep_dropped_modes,
        threads,
        initial_geometry_sha256: initial_geom_hash,
        final_geometry_sha256: final_geom_hash,
        units: UnitsJson {
            energy: "hartree",
            coordinates: "angstrom",
            gradient: "hartree/bohr",
            frequencies: "cm^-1",
            excitation_energy: "eV",
            solvation_energy: "kcal/mol",
        },
        timing_sec: TimingBreakdown {
            parse_sec: t_parse.as_secs_f64(),
            basis_sec: t_basis.as_secs_f64(),
            grid_sec: 0.0,
            scf_sec: scf_time.as_secs_f64(),
            post_scf_sec: t_post.saturating_sub(scf_time).as_secs_f64(),
            total_wall_sec: t_total_start.elapsed().as_secs_f64(),
        },
        converged: all_converged,
        scf_iterations: scf.iterations,
        energy_hartree: final_energy,
        electronic_energy_hartree: scf.electronic_energy_hartree,
        nuclear_repulsion_hartree: scf.nuclear_repulsion_hartree,
        dispersion_energy_hartree: e_disp,
        gcp_energy_hartree: e_gcp,
        grid: is_dft.then_some(grid_level),
        direct_scf: calchem_scf::should_use_direct(&basis, &opts),
        density_fitting: opts.density_fitting,
        cosx: opts.use_cosx,
        cosx_grid: opts.cosx_grid.as_str(),
        gpu_requested: opts.use_gpu,
        gpu_kernel_invocations: total_gpu_kernels,
        gpu_fallback_invocations: total_gpu_fallbacks,
        scf,
        task_settings: settings,
        gradient_atomic_units: grad_out,
        max_gradient_atomic_units: max_g_val,
        rms_gradient_atomic_units: rms_g_val,
        optimized_atoms: opt_atoms_out,
        solvation_energy_kcal_mol: solv_energy_out,
        frequencies_cm1: freqs_out,
        ir_intensities_km_mol: ir_out,
        zero_point_energy_hartree: zpe_out,
        gibbs_free_energy_hartree: gibbs_out,
        excited_states: excited_states_out,
    };

    emit_output(&report, cli.json, cli.out_path.as_deref())
}

fn dispatch_cli(raw_args: &[String]) -> Result<(), String> {
    if let Some(first) = raw_args.first().map(|s| s.as_str()) {
        match first {
            "doctor" | "--doctor" => {
                let as_json = raw_args.iter().skip(1).any(|a| a == "--json");
                return run_doctor(as_json);
            }
            "presets" | "--list-presets" => {
                print_presets();
                return Ok(());
            }
            "init-examples" | "--init-examples" => {
                let dir = raw_args
                    .get(1)
                    .filter(|s| !s.starts_with('-'))
                    .map(String::as_str)
                    .unwrap_or("calchem_examples");
                return init_examples(Path::new(dir));
            }
            "demo" | "--demo" => {
                let (demo_xyz, full_args) = prepare_demo_args(&raw_args[1..])?;
                let res = run_with_args(&full_args);
                let _ = std::fs::remove_file(&demo_xyz);
                return res;
            }
            _ => {}
        }
    }

    let norm_args = normalize_raw_args(raw_args);
    if norm_args.iter().any(|a| a == "--doctor") {
        let as_json = norm_args.iter().any(|a| a == "--json");
        return run_doctor(as_json);
    }
    if norm_args.iter().any(|a| a == "--list-presets") {
        print_presets();
        return Ok(());
    }
    if let Some(pos) = norm_args.iter().position(|a| a == "--init-examples") {
        let dir = norm_args
            .get(pos + 1)
            .filter(|s| !s.starts_with('-'))
            .map(String::as_str)
            .unwrap_or("calchem_examples");
        return init_examples(Path::new(dir));
    }
    if let Some(pos) = norm_args.iter().position(|a| a == "--demo") {
        let mut rest = Vec::with_capacity(norm_args.len());
        for (idx, item) in norm_args.iter().enumerate() {
            if idx != pos {
                rest.push(item.clone());
            }
        }
        let (demo_xyz, full_args) = prepare_demo_args(&rest)?;
        let res = run_with_args(&full_args);
        let _ = std::fs::remove_file(&demo_xyz);
        return res;
    }
    if norm_args.iter().any(|a| a == "--qcschema") {
        return qcschema::run_qcschema_from_args(&norm_args);
    }
    run_with_args(raw_args)
}

fn main() {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    if let Err(e) = dispatch_cli(&raw_args) {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}
