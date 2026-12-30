//! CLI runners for M4 capabilities:
//! - Periodic Boundary Conditions (`--task pbc`: `KRHF` / `KRKS` + `RSGDF` + bands/DOS)
//! - Two-component spin-orbit `2C-X2C` / `amfX2C` / `SNSO` (`--rel x2c-2c` / `x2c-2c-1e`)

use crate::args::{CliArgs, Method};
use crate::load_molecule_with_frame;
use calchem_basis::BasisSet;
use calchem_dft::{GridLevel, XcFunctional};
use calchem_model::{
    load_cif, load_poscar, parse_kmesh_str, parse_lattice_str, Molecule, PeriodicCell,
    RelativisticMode, ScfOptions, SocScreeningMode,
};
use calchem_scf::{run_ghf_x2c, run_pbc_scf, PbcOptions};
use std::path::Path;
use std::time::Instant;

fn write_text_file(path: &str, text: &str) -> Result<(), String> {
    if let Some(parent) = Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("Failed creating parent dir: {e}"))?;
        }
    }
    std::fs::write(path, text).map_err(|e| format!("Failed writing '{path}': {e}"))
}

fn load_periodic_cell(cli: &CliArgs) -> Result<PeriodicCell, String> {
    let charge = cli.charge_override.unwrap_or(0);
    let mult = cli.mult_override.unwrap_or(1);

    if let Some(ref cif_p) = cli.cif_path {
        let cif = load_cif(Path::new(cif_p)).map_err(|e| e.to_string())?;
        return cif.to_periodic_cell(charge, mult).map_err(|e| e.to_string());
    }
    if let Some(ref pos_p) = cli.poscar_path {
        return load_poscar(Path::new(pos_p), charge, mult).map_err(|e| e.to_string());
    }

    let in_path = Path::new(&cli.input_path);
    let ext = in_path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let fname = in_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_uppercase();

    if ext == "cif" {
        let cif = load_cif(in_path).map_err(|e| e.to_string())?;
        return cif.to_periodic_cell(charge, mult).map_err(|e| e.to_string());
    }
    if matches!(ext.as_str(), "poscar" | "vasp") || fname == "POSCAR" || fname == "CONTCAR" {
        return load_poscar(in_path, charge, mult).map_err(|e| e.to_string());
    }

    let lat_str = cli.lattice_str.as_deref().ok_or_else(|| {
        "PBC requires either --cif <file.cif>, --poscar <POSCAR>, or an input .xyz/.gjf with --lattice \"ax ay az; bx by bz; cx cy cz\"".to_string()
    })?;
    let a_ang = parse_lattice_str(lat_str).map_err(|e| e.to_string())?;
    let mut mol = load_molecule_with_frame(&cli.input_path, cli.frame)?;
    if let Some(c) = cli.charge_override {
        mol.charge = c;
    }
    if let Some(m) = cli.mult_override {
        mol.multiplicity = m;
    }
    PeriodicCell::from_molecule_and_lattice(&mol, a_ang).map_err(|e| e.to_string())
}

pub(crate) fn run_pbc_cli(cli: &CliArgs) -> Result<(), String> {
    let t0 = Instant::now();
    if matches!(
        cli.method,
        Method::Rmp2
            | Method::Ump2
            | Method::Rccsd
            | Method::RccsdT
            | Method::Uccsd
            | Method::UccsdT
            | Method::DlpnoMp2
            | Method::DlpnoCcsd
            | Method::DlpnoCcsdT
            | Method::Casscf
            | Method::Nevpt2
    ) {
        return Err(format!(
            "PBC does not support post-HF/multi-reference method {:?}; use rhf or rks",
            cli.method
        ));
    }
    if cli.relativistic != RelativisticMode::None {
        return Err("PBC does not support --rel x2c / x2c-2c yet".into());
    }

    let cell = load_periodic_cell(cli)?;
    let kmesh = match cli.kmesh_str {
        Some(ref s) => parse_kmesh_str(s).map_err(|e| e.to_string())?,
        None => [1, 1, 1],
    };
    let basis = if let Some(ref bf) = cli.basis_file {
        let (bs, _prefers_sph) =
            BasisSet::from_external_file(Path::new(bf), &cell.molecule).map_err(|e| e.to_string())?;
        bs
    } else {
        BasisSet::from_name(&cli.basis, &cell.molecule).map_err(|e| e.to_string())?
    };

    let xc = match cli.method {
        Method::Rhf | Method::Uhf => None,
        _ => Some(XcFunctional::from_name(&cli.xc).map_err(|e| e.to_string())?),
    };
    let grid_level = GridLevel::from_name(&cli.grid);

    let opts = PbcOptions {
        kmesh,
        gamma_centered: true,
        trs_reduce: false,
        xc,
        grid_level,
        smearing_mode: cli.smearing_mode,
        smearing_ev: cli.smearing_ev,
        band_path: cli.band_path.clone(),
        band_npts: cli.band_npts,
        compute_dos: cli.dos,
        dos_sigma_ev: cli.dos_sigma_ev,
        dos_npts: 400,
        rsgdf_omega: cli.rsgdf_omega,
        ewald_exxdiv: !cli.no_ewald_exxdiv,
        max_iter: cli.max_iter,
        conv_energy: cli.conv_energy,
        conv_density: cli.conv_density,
        diis_max_vecs: cli.diis_max_vecs,
        damping: 0.0,
        use_gpu: cli.gpu,
        spherical: cli.spherical,
        lindep_thresh: cli.lindep_thresh,
    };

    eprintln!(
        "CalChem PBC | atoms={} vol={:.3} A^3 kmesh={:?} method={:?} xc={} basis={} n_ao={} gpu={} threads={}",
        cell.molecule.atoms.len(),
        cell.volume_ang3(),
        kmesh,
        cli.method,
        cli.xc,
        cli.basis,
        basis.n_ao,
        cli.gpu,
        rayon::current_num_threads()
    );

    let res = run_pbc_scf(&cell, &basis, &opts).map_err(|e| e.to_string())?;
    let wall_s = t0.elapsed().as_secs_f64();

    if let (Some(ref path), Some(ref bands)) = (&cli.band_csv, &res.band_structure) {
        let mut csv = String::from("k_index,dist_bohr_inv,kx,ky,kz");
        let n_b = bands.bands_ev.first().map_or(0, |v| v.len());
        for ib in 0..n_b {
            csv.push_str(&format!(",band_{ib}_ev"));
        }
        csv.push('\n');
        for (ik, evs) in bands.bands_ev.iter().enumerate() {
            let kf = bands.kpoints_frac[ik];
            csv.push_str(&format!(
                "{ik},{:.8},{:.6},{:.6},{:.6}",
                bands.distances_bohr_inv[ik], kf[0], kf[1], kf[2]
            ));
            for &e in evs {
                csv.push_str(&format!(",{e:.8}"));
            }
            csv.push('\n');
        }
        write_text_file(path, &csv)?;
    }

    if let (Some(ref path), Some(ref dos)) = (&cli.dos_csv, &res.dos) {
        let mut csv = String::from("energy_ev,total_dos");
        let elem_keys: Vec<String> = dos.pdos_by_element.keys().cloned().collect();
        let l_keys: Vec<String> = dos.pdos_by_l.keys().cloned().collect();
        for k in &elem_keys {
            csv.push_str(&format!(",pdos_{k}"));
        }
        for k in &l_keys {
            csv.push_str(&format!(",pdos_l_{k}"));
        }
        csv.push('\n');
        for (ie, &e_ev) in dos.energies_ev.iter().enumerate() {
            csv.push_str(&format!("{e_ev:.6},{:.8}", dos.total_dos[ie]));
            for k in &elem_keys {
                csv.push_str(&format!(",{:.8}", dos.pdos_by_element[k][ie]));
            }
            for k in &l_keys {
                csv.push_str(&format!(",{:.8}", dos.pdos_by_l[k][ie]));
            }
            csv.push('\n');
        }
        write_text_file(path, &csv)?;
    }

    let payload = serde_json::json!({
        "task": "pbc",
        "status": if res.converged { "converged" } else { "not_converged" },
        "converged": res.converged,
        "wall_time_s": wall_s,
        "threads": rayon::current_num_threads(),
        "use_gpu": cli.gpu,
        "method": res.method_label,
        "basis": cli.basis,
        "spherical": cli.spherical,
        "grid": cli.grid,
        "kmesh": res.kmesh,
        "n_kpts_full": res.n_kpts_full,
        "n_kpts_irred": res.n_kpts_irred,
        "n_atoms": cell.molecule.atoms.len(),
        "n_ao": res.n_ao,
        "n_aux": res.n_aux,
        "nelectron": res.nelectron,
        "n_electrons_integrated": res.n_electrons_integrated,
        "volume_ang3": cell.volume_ang3(),
        "rsgdf_omega": res.rsgdf_omega,
        "ewald_exxdiv": res.ewald_exxdiv,
        "madelung_xi": res.madelung_xi,
        "ewald_nuclear_hartree": res.ewald_nuclear_hartree,
        "electronic_energy_hartree": res.electronic_energy_hartree,
        "total_energy_hartree": res.total_energy_hartree,
        "energy_per_atom_hartree": res.energy_per_atom_hartree,
        "fermi_energy_hartree": res.fermi_energy_hartree,
        "fermi_energy_ev": res.fermi_energy_ev,
        "vbm_ev": res.vbm_ev,
        "cbm_ev": res.cbm_ev,
        "direct_gap_ev": res.direct_gap_ev,
        "indirect_gap_ev": res.indirect_gap_ev,
        "iterations": res.iterations,
        "gpu_kernel_invocations": res.diagnostics.gpu_kernel_invocations,
        "gpu_fallback_invocations": res.diagnostics.gpu_fallback_invocations,
        "kpoint_data": res.kpoint_data,
        "band_structure": res.band_structure,
        "dos": res.dos,
        "diagnostics": res.diagnostics,
    });
    let text = if cli.json {
        serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?
    } else {
        format!(
            "CalChem PBC | {} | converged={} ({} iters) | E_tot={:.10} Eh | E/atom={:.10} Eh | gap_dir={:?} eV | gap_ind={:?} eV | wall={:.3}s | gpu_k={} fb={}",
            res.method_label,
            res.converged,
            res.iterations,
            res.total_energy_hartree,
            res.energy_per_atom_hartree,
            res.direct_gap_ev,
            res.indirect_gap_ev,
            wall_s,
            res.diagnostics.gpu_kernel_invocations,
            res.diagnostics.gpu_fallback_invocations,
        )
    };
    if let Some(ref out_p) = cli.out_path {
        write_text_file(out_p, &text)?;
    } else {
        println!("{text}");
    }
    if !res.converged {
        return Err(format!("PBC SCF did not converge in {} iterations", res.iterations));
    }
    Ok(())
}

pub(crate) fn run_ghf_x2c_cli(
    cli: &CliArgs,
    mol: &Molecule,
    basis: &BasisSet,
) -> Result<(), String> {
    let t0 = Instant::now();
    let soc_screen = if cli.relativistic == RelativisticMode::X2c2c1e {
        SocScreeningMode::None
    } else {
        cli.soc_screen
    };
    let c_light = cli
        .c_light_au
        .unwrap_or(calchem_scf::default_speed_of_light_au());
    let xc = match cli.method {
        Method::Rhf | Method::Uhf => None,
        Method::Rks | Method::Uks => {
            Some(XcFunctional::from_name(&cli.xc).map_err(|e| e.to_string())?)
        }
        other => {
            return Err(format!(
                "2C-X2C (--rel {}) only supports rhf/uhf/rks/uks (GHF/GKS), got {:?}",
                cli.relativistic.as_str(),
                other
            ));
        }
    };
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
        use_cosx: false,
        use_df_jk: false,
        jk_aux_basis: None,
        cosx_grid: cli.cosx_grid,
        lindep_thresh: cli.lindep_thresh,
        relativistic: cli.relativistic,
    };
    let grid_level = GridLevel::from_name(&cli.grid);
    let res = run_ghf_x2c(mol, basis, xc, &opts, grid_level, soc_screen, c_light)
        .map_err(|e| e.to_string())?;
    let wall_s = t0.elapsed().as_secs_f64();

    let payload = serde_json::json!({
        "task": "energy",
        "relativistic": cli.relativistic.as_str(),
        "soc_screen": res.soc_screen.as_str(),
        "c_light_au": res.c_light_au,
        "status": if res.converged { "converged" } else { "not_converged" },
        "converged": res.converged,
        "wall_time_s": wall_s,
        "threads": rayon::current_num_threads(),
        "use_gpu": cli.gpu,
        "method": res.method_label,
        "basis": cli.basis,
        "spherical": cli.spherical,
        "n_atoms": mol.atoms.len(),
        "n_ao": res.n_ao,
        "n_spinor": res.n_spinor,
        "n_electrons": res.n_electrons,
        "total_energy_hartree": res.total_energy_hartree,
        "electronic_energy_hartree": res.electronic_energy_hartree,
        "nuclear_repulsion_hartree": res.nuclear_repulsion_hartree,
        "w_so_antisym_error": res.w_so_antisym_error,
        "soc_2e_correction_norm": res.soc_2e_correction_norm,
        "used_nr_limit_solver": res.used_nr_limit_solver,
        "spinor_energies_hartree": res.spinor_energies_hartree,
        "spin_expectation": res.spin_expectation,
        "max_kramers_splitting_ev": res.max_kramers_splitting_ev,
        "homo_soc_splitting_ev": res.homo_soc_splitting_ev,
        "homo_soc_splitting_cm1": res.homo_soc_splitting_cm1,
        "homo_hartree": res.homo_hartree,
        "lumo_hartree": res.lumo_hartree,
        "iterations": res.iterations,
        "gpu_kernel_invocations": res.diagnostics.gpu_kernel_invocations,
        "gpu_fallback_invocations": res.diagnostics.gpu_fallback_invocations,
        "diagnostics": res.diagnostics,
    });
    let text = if cli.json {
        serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?
    } else {
        format!(
            "CalChem {} | converged={} ({} iters) | E_tot={:.10} Eh | SOC_split={:?} eV ({:?} cm^-1) | wall={:.3}s | gpu_k={} fb={}",
            res.method_label,
            res.converged,
            res.iterations,
            res.total_energy_hartree,
            res.homo_soc_splitting_ev,
            res.homo_soc_splitting_cm1,
            wall_s,
            res.diagnostics.gpu_kernel_invocations,
            res.diagnostics.gpu_fallback_invocations,
        )
    };
    if let Some(ref out_p) = cli.out_path {
        write_text_file(out_p, &text)?;
    } else {
        println!("{text}");
    }
    if !res.converged {
        return Err(format!("2C-X2C SCF did not converge in {} iterations", res.iterations));
    }
    Ok(())
}
