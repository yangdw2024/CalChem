use crate::ux::print_usage;
use calchem_dft::GridLevel;
use calchem_model::{symbol_from_atomic_number, Atom, Molecule, ScfOptions};
use calchem_opt::OptOptions;
use calchem_tddft::SpinManifold;
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Preset {
    Fast,
    Standard,
    Accurate,
    Multiwfn,
    Gold,
}

impl Preset {
    pub(crate) fn from_name(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "fast" | "quick" | "screen" | "r2scan-3c" => Ok(Self::Fast),
            "standard" | "std" | "default" | "daily" => Ok(Self::Standard),
            "accurate" | "acc" | "pub" | "publication" | "tzvp" => Ok(Self::Accurate),
            "multiwfn" | "wavecraft" | "fchk" | "g16" | "gaussian" => Ok(Self::Multiwfn),
            "gold" | "benchmark" | "ccsdt" | "ccsd(t)" => Ok(Self::Gold),
            other => Err(format!(
                "Unknown --preset '{other}'; expected fast, standard, accurate, multiwfn, or gold (run 'calchem presets' for details)"
            )),
        }
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Fast => "fast",
            Self::Standard => "standard",
            Self::Accurate => "accurate",
            Self::Multiwfn => "multiwfn",
            Self::Gold => "gold",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Task {
    Energy,
    Gradient,
    Opt,
    Ts,
    Freq,
    TdDft,
    Coupling,
    Polar,
    Nmr,
    Vibronic,
    Adc2,
    Neb,
    NebTs,
    Scan,
    Aimd,
    Epr,
    CrystalEmbed,
    Conformers,
    Charges,
    OpvParams,
    Mecp,
    Pbc,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Method {
    Rks,
    Uks,
    Rhf,
    Uhf,
    Rmp2,
    Ump2,
    Rccsd,
    RccsdT,
    Uccsd,
    UccsdT,
    DlpnoMp2,
    DlpnoCcsd,
    DlpnoCcsdT,
    Casscf,
    Nevpt2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum XyzFrameSpec {
    First,
    Last,
    Index(usize),
}

#[derive(Debug, Clone)]
pub(crate) struct CliArgs {
    pub(crate) input_path: String,
    pub(crate) preset: Option<Preset>,
    pub(crate) task: Task,
    pub(crate) method: Method,
    pub(crate) method_set: bool,
    pub(crate) xc: String,
    pub(crate) basis: String,
    pub(crate) basis_file: Option<String>,
    pub(crate) aux_basis_file: Option<String>,
    pub(crate) jk_aux_basis: Option<String>,
    pub(crate) grid: String,
    pub(crate) rij: bool,
    pub(crate) df_scf: bool,
    pub(crate) cosx: bool,
    pub(crate) cosx_grid: calchem_model::CosxGridLevel,
    pub(crate) jfit_basis: calchem_model::JFitBasis,
    pub(crate) spherical: bool,
    pub(crate) is_r2scan3c: bool,
    pub(crate) lindep_thresh: f64,
    pub(crate) direct: Option<bool>,
    pub(crate) gpu: bool,
    pub(crate) charge_override: Option<i32>,
    pub(crate) mult_override: Option<usize>,
    pub(crate) max_iter: usize,
    pub(crate) conv_energy: f64,
    pub(crate) conv_density: f64,
    pub(crate) conv_energy_set: bool,
    pub(crate) conv_density_set: bool,
    pub(crate) diis_max_vecs: usize,
    pub(crate) solv_model: Option<String>,
    pub(crate) solvent: Option<String>,
    pub(crate) cav_radii: Option<String>,
    pub(crate) solv_eq: bool,
    pub(crate) solv_neq: bool,
    pub(crate) solv_clr: bool,
    pub(crate) dispersion: Option<String>,
    pub(crate) tda: bool,
    pub(crate) td_approx: String,
    pub(crate) adc2_sos: bool,
    pub(crate) spin: SpinManifold,
    pub(crate) root: Option<usize>,
    pub(crate) root_track: bool,
    pub(crate) soc: bool,
    pub(crate) hole_electron: bool,
    pub(crate) scs_mp2: bool,
    pub(crate) full_core: bool,
    pub(crate) pno_tier: calchem_scf::PnoTier,
    pub(crate) localize: calchem_scf::LocalizationMethod,
    pub(crate) cas_electrons: Option<usize>,
    pub(crate) cas_orbitals: Option<usize>,
    pub(crate) sa_states: usize,
    pub(crate) cas_active_indices: Option<Vec<usize>>,
    pub(crate) frag_split: Option<usize>,
    pub(crate) counterpoise: bool,
    pub(crate) threads: Option<usize>,
    pub(crate) freq_step: f64,
    pub(crate) freq_jobs: usize,
    pub(crate) hessian_mode: calchem_vib::HessianMode,
    pub(crate) checkpoint: Option<String>,
    pub(crate) resume: Option<String>,
    pub(crate) frame: Option<XyzFrameSpec>,
    pub(crate) optimizer: OptOptions,
    pub(crate) nstates: usize,
    pub(crate) opt_max_cycles: usize,
    pub(crate) json: bool,
    pub(crate) out_path: Option<String>,
    pub(crate) write_xyz: Option<String>,
    pub(crate) write_fchk: Option<String>,
    pub(crate) write_nto_fchk: Option<String>,
    pub(crate) write_g16_log: Option<String>,
    pub(crate) state_init: Option<String>,
    pub(crate) state_final: Option<String>,
    pub(crate) soc_json: Option<String>,
    pub(crate) vibronic_kind: Option<calchem_prop::vibronic::VibronicKind>,
    pub(crate) temp_k: f64,
    pub(crate) spectrum_csv: Option<String>,
    pub(crate) raman: bool,
    pub(crate) point_charges_path: Option<String>,
    pub(crate) point_charge_units: calchem_solv::qmmm::PointChargeUnits,
    pub(crate) product_path: Option<String>,
    pub(crate) n_images: usize,
    pub(crate) scan_coord: Option<String>,
    pub(crate) md_steps: usize,
    pub(crate) md_dt_fs: f64,
    pub(crate) md_ensemble: calchem_opt::AimdEnsemble,
    pub(crate) md_temp_k: f64,
    pub(crate) md_tau_fs: f64,
    pub(crate) md_seed: u64,
    pub(crate) traj_out: Option<String>,
    pub(crate) relativistic: calchem_model::RelativisticMode,
    pub(crate) cif_path: Option<String>,
    pub(crate) crystal_radius_ang: f64,
    pub(crate) embed_charge: calchem_solv::crystal_embed::EmbedChargeModel,
    pub(crate) embed_max_iter: usize,
    pub(crate) embed_damping: f64,
    pub(crate) write_pc_path: Option<String>,
    pub(crate) max_conformers: usize,
    pub(crate) ewin_kcal: f64,
    pub(crate) rmsd_thresh_ang: f64,
    pub(crate) conformers_xyz: Option<String>,
    pub(crate) opv_out: Option<String>,
    pub(crate) mecp_states: Option<String>,
    pub(crate) mecp_alpha: f64,
    pub(crate) mecp_gap_tol: f64,
    pub(crate) mecp_max_gperp: f64,
    pub(crate) lattice_str: Option<String>,
    pub(crate) poscar_path: Option<String>,
    pub(crate) kmesh_str: Option<String>,
    pub(crate) band_path: Option<String>,
    pub(crate) band_npts: usize,
    pub(crate) band_csv: Option<String>,
    pub(crate) dos: bool,
    pub(crate) dos_sigma_ev: f64,
    pub(crate) dos_csv: Option<String>,
    pub(crate) smearing_mode: calchem_scf::SmearingMode,
    pub(crate) smearing_ev: f64,
    pub(crate) rsgdf_omega: Option<f64>,
    pub(crate) no_ewald_exxdiv: bool,
    pub(crate) soc_screen: calchem_model::SocScreeningMode,
    pub(crate) c_light_au: Option<f64>,
}

const KNOWN_FLAGS: &[&str] = &[
    "--preset",
    "-p",
    "--input",
    "-i",
    "--task",
    "--method",
    "--xc",
    "--basis",
    "--basis-file",
    "--aux-basis",
    "--aux-basis-file",
    "--jk-aux-basis",
    "--grid",
    "--rij",
    "--no-rij",
    "--df-scf",
    "--rijk",
    "--cosx",
    "--rijcosx",
    "--cosx-grid",
    "--gpu",
    "--direct",
    "--stored",
    "--spherical",
    "--5d",
    "--cartesian",
    "--6d",
    "--lindep",
    "--charge",
    "--mult",
    "--max-iter",
    "--conv-e",
    "--conv-d",
    "--diis-max-vecs",
    "--solv",
    "--solvent",
    "--cav-radii",
    "--solv-eq",
    "--solv-neq",
    "--solv-clr",
    "--clr",
    "--disp",
    "--td-mode",
    "--td-approx",
    "--spin",
    "--root",
    "--root-track",
    "--soc",
    "--hole-electron",
    "--nstates",
    "--scs-mp2",
    "--frozen-core",
    "--full-core",
    "--pno-tier",
    "--localize",
    "--cas-electrons",
    "--cas-orbitals",
    "--sa-states",
    "--mecp-states",
    "--mecp-alpha",
    "--mecp-gap-tol",
    "--mecp-max-gperp",
    "--cas-active-indices",
    "--frag-split",
    "--cp",
    "--counterpoise",
    "--threads",
    "--freq-jobs",
    "--freq-step",
    "--hessian",
    "--raman",
    "--opt-max-cycles",
    "--max-force",
    "--rms-force",
    "--max-displacement",
    "--rms-displacement",
    "--max-step-bohr",
    "--max-line-searches",
    "--checkpoint",
    "--resume",
    "--frame",
    "--json",
    "--out",
    "--write-xyz",
    "--opt-xyz",
    "--write-fchk",
    "--write-nto-fchk",
    "--write-g16-log",
    "--qcschema",
    "--point-charges",
    "--pc-units",
    "--product",
    "--nimages",
    "--scan-coord",
    "--md-steps",
    "--md-dt",
    "--md-ensemble",
    "--md-temp",
    "--md-tau",
    "--md-seed",
    "--traj-out",
    "--rel",
    "--relativistic",
    "--soc-screen",
    "--c-light",
    "--lattice",
    "--poscar",
    "--kmesh",
    "--band-path",
    "--band-npts",
    "--band-csv",
    "--dos",
    "--dos-sigma",
    "--dos-csv",
    "--smearing",
    "--smearing-ev",
    "--rsgdf-omega",
    "--no-ewald-exxdiv",
    "--cif",
    "--crystal-radius",
    "--embed-charge",
    "--embed-max-iter",
    "--embed-damping",
    "--write-pc",
    "--max-conformers",
    "--ewin",
    "--rmsd-thresh",
    "--conformers-xyz",
    "--opv-out",
    "--state-init",
    "--state-final",
    "--soc-json",
    "--vibronic-kind",
    "--temp",
    "--spectrum-csv",
    "--doctor",
    "--demo",
    "--list-presets",
    "--init-examples",
    "--version",
    "--help",
];

fn edit_distance(a: &str, b: &str) -> usize {
    let ac: Vec<char> = a.chars().collect();
    let bc: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=bc.len()).collect();
    let mut curr = vec![0usize; bc.len() + 1];
    for (i, &ca) in ac.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in bc.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[bc.len()]
}

fn suggest_flag(unknown: &str) -> Option<&'static str> {
    let norm = unknown.to_ascii_lowercase();
    let mut best: Option<(&'static str, usize)> = None;
    for &cand in KNOWN_FLAGS {
        if cand.len() <= 2 {
            continue;
        }
        let d = edit_distance(&norm, cand);
        if d <= 3 && best.is_none_or(|(_, bd)| d < bd) {
            best = Some((cand, d));
        }
    }
    best.map(|(c, _)| c)
}

pub(crate) fn normalize_raw_args(raw_args: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(raw_args.len() + 4);
    for tok in raw_args {
        if (tok.starts_with("--") || tok.starts_with("-i=") || tok.starts_with("-p="))
            && tok.len() > 3
        {
            if let Some((k, v)) = tok.split_once('=') {
                out.push(k.to_string());
                out.push(v.to_string());
                continue;
            }
        }
        out.push(tok.clone());
    }
    out
}

pub(crate) fn positive_count(s: &str, flag: &str) -> Result<usize, String> {
    s.parse::<usize>()
        .ok()
        .filter(|v| *v > 0)
        .ok_or_else(|| format!("{flag} needs a positive integer"))
}

pub(crate) fn positive_float(s: &str, flag: &str) -> Result<f64, String> {
    s.parse::<f64>()
        .ok()
        .filter(|v| v.is_finite() && *v > 0.0)
        .ok_or_else(|| format!("{flag} needs a positive number"))
}

pub(crate) fn parse_args_from(raw_args: &[String]) -> Result<CliArgs, String> {
    let args = normalize_raw_args(raw_args);
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        print_usage();
        std::process::exit(if args.is_empty() { 2 } else { 0 });
    }
    if args.iter().any(|a| a == "-V" || a == "--version") {
        println!("calchem_cli {}", env!("CARGO_PKG_VERSION"));
        std::process::exit(0);
    }

    let mut input_path: Option<String> = None;
    let mut preset: Option<Preset> = None;
    let mut task = Task::Energy;
    let mut method = Method::Rks;
    let mut method_set = false;
    let mut xc = "b3lyp".to_string();
    let mut basis = "sto-3g".to_string();
    let mut basis_file: Option<String> = None;
    let mut aux_basis_file: Option<String> = None;
    let mut jk_aux_basis: Option<String> = None;
    let mut grid = "fine".to_string();
    let mut jfit_basis = calchem_model::JFitBasis::Auto;
    let mut basis_set = false;
    let mut aux_basis_set = false;
    let mut disp_set = false;
    let mut rij = false;
    let mut rij_set = false;
    let mut no_rij_flag = false;
    let mut df_scf = false;
    let mut df_scf_set = false;
    let mut cosx = false;
    let mut cosx_set = false;
    let default_scf = ScfOptions::default();
    let mut cosx_grid = calchem_model::CosxGridLevel::Medium;
    let mut cosx_grid_set = false;
    let mut spherical = false;
    let mut lindep_thresh = default_scf.lindep_thresh;
    let mut spherical_flag = false;
    let mut cartesian_flag = false;
    let mut direct: Option<bool> = None;
    let mut direct_flag = false;
    let mut stored_flag = false;
    let mut xc_set = false;
    let mut grid_set = false;
    let mut td_set = false;
    let mut freq_set = false;
    let mut hessian_set = false;
    let mut opt_set = false;
    let mut gpu = false;
    let mut charge_override = None;
    let mut mult_override = None;
    let mut max_iter = default_scf.max_iter;
    let mut conv_energy = default_scf.conv_energy;
    let mut conv_density = default_scf.conv_density;
    let mut conv_energy_set = false;
    let mut conv_density_set = false;
    let mut diis_max_vecs = default_scf.diis_max_vecs;
    let mut solv_model = None;
    let mut solvent = None;
    let mut cav_radii = None;
    let mut solv_eq = false;
    let mut solv_neq = false;
    let mut solv_clr = false;
    let mut dispersion = None;
    let mut tda = true;
    let mut td_approx = String::from("exact");
    let mut td_approx_set = false;
    let mut adc2_sos = false;
    let mut adc2_mode_requested = false;
    let mut spin = SpinManifold::Singlet;
    let mut root: Option<usize> = None;
    let mut root_track = false;
    let mut soc = false;
    let mut hole_electron = false;
    let mut scs_mp2 = false;
    let mut full_core = false;
    let mut pno_tier = calchem_scf::PnoTier::Normal;
    let mut pno_tier_set = false;
    let mut localize = calchem_scf::LocalizationMethod::FosterBoys;
    let mut localize_set = false;
    let mut cas_electrons: Option<usize> = None;
    let mut cas_orbitals: Option<usize> = None;
    let mut sa_states = 1usize;
    let mut sa_states_set = false;
    let mut cas_active_indices: Option<Vec<usize>> = None;
    let mut mecp_states: Option<String> = None;
    let mut mecp_alpha: f64 = 15.0;
    let mut mecp_gap_tol: f64 = 1e-5;
    let mut mecp_max_gperp: f64 = 5e-4;
    let mut frag_split: Option<usize> = None;
    let mut counterpoise = false;
    let mut nstates_set = false;
    let mut spin_set = false;
    let mut threads = None;
    let mut freq_step = 0.001;
    let mut freq_jobs = 1;
    let mut hessian_mode = calchem_vib::HessianMode::Auto;
    let mut checkpoint = None;
    let mut resume = None;
    let mut frame: Option<XyzFrameSpec> = None;
    let mut optimizer = OptOptions::default();
    let mut nstates = 3usize;
    let mut opt_max_cycles = 50usize;
    let mut json = false;
    let mut out_path = None;
    let mut write_xyz = None;
    let mut write_fchk = None;
    let mut write_nto_fchk = None;
    let mut write_g16_log = None;
    let mut state_init = None;
    let mut state_final = None;
    let mut soc_json = None;
    let mut vibronic_kind = None;
    let mut temp_k = 298.15_f64;
    let mut spectrum_csv = None;
    let mut raman = false;
    let mut point_charges_path: Option<String> = None;
    let mut point_charge_units = calchem_solv::qmmm::PointChargeUnits::Angstrom;
    let mut product_path: Option<String> = None;
    let mut n_images = 7usize;
    let mut scan_coord: Option<String> = None;
    let mut md_steps = 50usize;
    let mut md_dt_fs = 0.5_f64;
    let mut md_ensemble = calchem_opt::AimdEnsemble::Nve;
    let mut md_temp_k = 300.0_f64;
    let mut md_tau_fs = 25.0_f64;
    let mut md_seed = 42u64;
    let mut traj_out: Option<String> = None;
    let mut relativistic = calchem_model::RelativisticMode::None;
    let mut cif_path: Option<String> = None;
    let mut crystal_radius_ang = 20.0_f64;
    let mut embed_charge = calchem_solv::crystal_embed::EmbedChargeModel::Esp;
    let mut embed_max_iter = 25usize;
    let mut embed_damping = 0.5_f64;
    let mut write_pc_path: Option<String> = None;
    let mut max_conformers = 24usize;
    let mut ewin_kcal = 6.0_f64;
    let mut rmsd_thresh_ang = 0.25_f64;
    let mut conformers_xyz: Option<String> = None;
    let mut opv_out: Option<String> = None;
    let mut lattice_str: Option<String> = None;
    let mut poscar_path: Option<String> = None;
    let mut kmesh_str: Option<String> = None;
    let mut band_path: Option<String> = None;
    let mut band_npts: usize = 15;
    let mut band_csv: Option<String> = None;
    let mut dos = false;
    let mut dos_sigma_ev: f64 = 0.15;
    let mut dos_csv: Option<String> = None;
    let mut smearing_mode = calchem_scf::SmearingMode::None;
    let mut smearing_ev: f64 = 0.0;
    let mut rsgdf_omega: Option<f64> = None;
    let mut no_ewald_exxdiv = false;
    let mut soc_screen = calchem_model::SocScreeningMode::Snso;
    let mut c_light_au: Option<f64> = None;

    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        let next_val = |idx: &mut usize, flag: &str| -> Result<String, String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("Missing value for {flag}"))
        };

        match arg.as_str() {
            "-p" | "--preset" => {
                preset = Some(Preset::from_name(&next_val(&mut i, "--preset")?)?);
            }
            "-i" | "--input" => {
                let val = next_val(&mut i, "--input")?;
                if input_path.is_some() {
                    return Err(format!(
                        "Duplicate input file '{val}' (an input path was already provided)"
                    ));
                }
                input_path = Some(val);
            }
            "--task" => {
                let v = next_val(&mut i, "--task")?.to_ascii_lowercase();
                task = match v.as_str() {
                    "energy" | "sp" => Task::Energy,
                    "grad" | "gradient" | "force" => Task::Gradient,
                    "opt" | "optimize" | "optgeom" => Task::Opt,
                    "ts" | "transition_state" | "transition-state" => Task::Ts,
                    "freq" | "frequency" | "thermo" => Task::Freq,
                    "tddft" | "uvvis" | "excited" => Task::TdDft,
                    "coupling" | "marcus" | "vda" => Task::Coupling,
                    "polar" | "polarizability" => Task::Polar,
                    "vibronic" | "fc" => Task::Vibronic,
                    "nmr" | "giao" => Task::Nmr,
                    "adc2" | "ri-adc2" | "riadc2" => {
                        adc2_mode_requested = true;
                        Task::Adc2
                    }
                    "sos-adc2" | "sosadc2" => {
                        adc2_mode_requested = true;
                        adc2_sos = true;
                        Task::Adc2
                    }
                    "neb" | "ci-neb" | "cineb" => Task::Neb,
                    "neb-ts" | "nebts" | "neb_ts" => Task::NebTs,
                    "scan" | "pes-scan" | "pes" => Task::Scan,
                    "aimd" | "md" => Task::Aimd,
                    "epr" | "esr" => Task::Epr,
                    "crystal-embed" | "crystal_embed" | "crystal" | "mol-crystal-qmmm" => {
                        Task::CrystalEmbed
                    }
                    "conformers" | "conformer" | "conf" => Task::Conformers,
                    "charges" | "resp" | "cm5" => Task::Charges,
                    "opv-params" | "opv_params" | "opv" => Task::OpvParams,
                    "mecp" | "meci" | "ci-opt" | "crossing" => Task::Mecp,
                    "pbc" | "periodic" | "solid" | "crystal-scf" | "bands" => Task::Pbc,
                    _ => {
                        return Err(format!(
                            "Unsupported --task '{v}' (expected energy, grad, opt, mecp, ts, freq, tddft, nmr, epr, polar, charges, coupling, opv-params, conformers, neb, neb-ts, scan, aimd, vibronic, or crystal-embed)"
                        ))
                    }
                };
            }
            "--method" => {
                let v = next_val(&mut i, "--method")?.to_ascii_lowercase();
                method_set = true;
                method = match v.as_str() {
                    "rks" => Method::Rks,
                    "uks" => Method::Uks,
                    "rhf" => Method::Rhf,
                    "uhf" => Method::Uhf,
                    "rmp2" | "mp2" => Method::Rmp2,
                    "ump2" => Method::Ump2,
                    "ccsd" | "rccsd" | "ri-ccsd" | "ri-rccsd" => Method::Rccsd,
                    "ccsd(t)" | "rccsd(t)" | "ri-ccsd(t)" | "ri-rccsd(t)" => Method::RccsdT,
                    "uccsd" | "ri-uccsd" => Method::Uccsd,
                    "uccsd(t)" | "ri-uccsd(t)" => Method::UccsdT,
                    "dlpno-mp2" | "dlpno_mp2" | "dlpnomp2" => Method::DlpnoMp2,
                    "dlpno-ccsd" | "dlpno_ccsd" | "dlpnoccsd" => Method::DlpnoCcsd,
                    "dlpno-ccsd(t)" | "dlpno-ccsd(t0)" | "dlpno_ccsd_t" | "dlpno-ccsd-t" | "dlpno-ccsd-t0" => Method::DlpnoCcsdT,
                    "casscf" | "sa-casscf" | "cas" => Method::Casscf,
                    "nevpt2" | "sc-nevpt2" | "scnevpt2" => Method::Nevpt2,
                    _ => {
                        return Err(format!(
                            "Unsupported --method '{v}' (expected rks, uks, rhf, uhf, rmp2, ump2, ccsd, ccsd(t), uccsd, uccsd(t), dlpno-mp2, dlpno-ccsd, dlpno-ccsd(t), casscf, or nevpt2; note: DFT functionals like b3lyp/r2scan belong in --xc)"
                        ))
                    }
                };
            }
            "--point-charges" | "--pc" => {
                point_charges_path = Some(next_val(&mut i, "--point-charges")?);
            }
            "--pc-units" => {
                let u = next_val(&mut i, "--pc-units")?;
                point_charge_units = calchem_solv::qmmm::PointChargeUnits::from_name(&u)
                    .map_err(|e| e.to_string())?;
            }
            "--product" | "--prod" => {
                product_path = Some(next_val(&mut i, "--product")?);
            }
            "--nimages" | "--n-images" => {
                n_images = positive_count(&next_val(&mut i, "--nimages")?, "--nimages")?;
            }
            "--scan-coord" | "--scan" => {
                scan_coord = Some(next_val(&mut i, "--scan-coord")?);
            }
            "--md-steps" => {
                md_steps = next_val(&mut i, "--md-steps")?
                    .parse::<usize>()
                    .map_err(|_| "--md-steps needs a non-negative integer".to_string())?;
            }
            "--md-dt" => {
                md_dt_fs = positive_float(&next_val(&mut i, "--md-dt")?, "--md-dt")?;
            }
            "--md-ensemble" => {
                let e = next_val(&mut i, "--md-ensemble")?;
                md_ensemble =
                    calchem_opt::AimdEnsemble::from_name(&e).map_err(|er| er.to_string())?;
            }
            "--md-temp" => {
                let t: f64 = next_val(&mut i, "--md-temp")?
                    .parse()
                    .map_err(|_| "--md-temp needs a finite non-negative number".to_string())?;
                if !t.is_finite() || t < 0.0 {
                    return Err("--md-temp needs a finite non-negative number".into());
                }
                md_temp_k = t;
            }
            "--md-tau" => {
                md_tau_fs = positive_float(&next_val(&mut i, "--md-tau")?, "--md-tau")?;
            }
            "--md-seed" => {
                md_seed = next_val(&mut i, "--md-seed")?
                    .parse::<u64>()
                    .map_err(|_| "--md-seed needs a u64 integer".to_string())?;
            }
            "--traj-out" => {
                traj_out = Some(next_val(&mut i, "--traj-out")?);
            }
            "--rel" | "--relativistic" => {
                let v = next_val(&mut i, "--rel")?;
                relativistic =
                    calchem_model::RelativisticMode::from_name(&v).map_err(|e| e.to_string())?;
            }
            "--soc-screen" => {
                let v = next_val(&mut i, "--soc-screen")?;
                soc_screen =
                    calchem_model::SocScreeningMode::from_name(&v).map_err(|e| e.to_string())?;
            }
            "--c-light" => {
                let v = next_val(&mut i, "--c-light")?;
                let c: f64 = v.parse().map_err(|_| format!("Invalid --c-light '{v}'"))?;
                if !c.is_finite() || c <= 0.0 {
                    return Err("--c-light must be finite and positive".into());
                }
                c_light_au = Some(c);
            }
            "--lattice" => {
                lattice_str = Some(next_val(&mut i, "--lattice")?);
            }
            "--poscar" => {
                poscar_path = Some(next_val(&mut i, "--poscar")?);
            }
            "--kmesh" => {
                kmesh_str = Some(next_val(&mut i, "--kmesh")?);
            }
            "--band-path" => {
                band_path = Some(next_val(&mut i, "--band-path")?);
            }
            "--band-npts" => {
                let v = next_val(&mut i, "--band-npts")?;
                band_npts = v.parse().map_err(|_| format!("Invalid --band-npts '{v}'"))?;
            }
            "--band-csv" => {
                band_csv = Some(next_val(&mut i, "--band-csv")?);
            }
            "--dos" => {
                dos = true;
            }
            "--dos-sigma" => {
                let v = next_val(&mut i, "--dos-sigma")?;
                dos_sigma_ev = v.parse().map_err(|_| format!("Invalid --dos-sigma '{v}'"))?;
            }
            "--dos-csv" => {
                dos_csv = Some(next_val(&mut i, "--dos-csv")?);
            }
            "--smearing" => {
                let v = next_val(&mut i, "--smearing")?;
                smearing_mode =
                    calchem_scf::SmearingMode::from_name(&v).map_err(|e| e.to_string())?;
            }
            "--smearing-ev" => {
                let v = next_val(&mut i, "--smearing-ev")?;
                smearing_ev = v.parse().map_err(|_| format!("Invalid --smearing-ev '{v}'"))?;
            }
            "--rsgdf-omega" => {
                let v = next_val(&mut i, "--rsgdf-omega")?;
                let w: f64 = v.parse().map_err(|_| format!("Invalid --rsgdf-omega '{v}'"))?;
                if !w.is_finite() || w <= 0.0 {
                    return Err("--rsgdf-omega must be finite and positive".into());
                }
                rsgdf_omega = Some(w);
            }
            "--no-ewald-exxdiv" => {
                no_ewald_exxdiv = true;
            }
            "--cif" => {
                cif_path = Some(next_val(&mut i, "--cif")?);
            }
            "--crystal-radius" => {
                crystal_radius_ang = positive_float(
                    &next_val(&mut i, "--crystal-radius")?,
                    "--crystal-radius",
                )?;
            }
            "--embed-charge" => {
                let v = next_val(&mut i, "--embed-charge")?;
                embed_charge = calchem_solv::crystal_embed::EmbedChargeModel::from_name(&v)
                    .map_err(|e| e.to_string())?;
            }
            "--embed-max-iter" => {
                embed_max_iter = positive_count(
                    &next_val(&mut i, "--embed-max-iter")?,
                    "--embed-max-iter",
                )?;
            }
            "--embed-damping" => {
                let d = positive_float(&next_val(&mut i, "--embed-damping")?, "--embed-damping")?;
                if d > 1.0 {
                    return Err("--embed-damping must lie in (0, 1]".into());
                }
                embed_damping = d;
            }
            "--write-pc" => {
                write_pc_path = Some(next_val(&mut i, "--write-pc")?);
            }
            "--max-conformers" => {
                max_conformers = positive_count(
                    &next_val(&mut i, "--max-conformers")?,
                    "--max-conformers",
                )?;
            }
            "--ewin" => {
                ewin_kcal = positive_float(&next_val(&mut i, "--ewin")?, "--ewin")?;
            }
            "--rmsd-thresh" => {
                rmsd_thresh_ang =
                    positive_float(&next_val(&mut i, "--rmsd-thresh")?, "--rmsd-thresh")?;
            }
            "--conformers-xyz" => {
                conformers_xyz = Some(next_val(&mut i, "--conformers-xyz")?);
            }
            "--xc" => {
                xc = next_val(&mut i, "--xc")?;
                xc_set = true;
            }
            "--basis" => {
                basis = next_val(&mut i, "--basis")?;
                basis_set = true;
            }
            "--basis-file" => {
                basis_file = Some(next_val(&mut i, "--basis-file")?);
            }
            "--aux-basis-file" => {
                aux_basis_file = Some(next_val(&mut i, "--aux-basis-file")?);
            }
            "--jk-aux-basis" => {
                if no_rij_flag {
                    return Err("--no-rij cannot be combined with --jk-aux-basis".into());
                }
                jk_aux_basis = Some(next_val(&mut i, "--jk-aux-basis")?);
            }
            "--grid" => {
                grid = next_val(&mut i, "--grid")?;
                grid_set = true;
            }
            "--rij" => {
                if no_rij_flag {
                    return Err("--no-rij cannot be combined with --rij".into());
                }
                rij = true;
                rij_set = true;
            }
            "--df-scf" | "--rijk" => {
                if no_rij_flag {
                    return Err("--no-rij cannot be combined with --df-scf/--rijk".into());
                }
                df_scf = true;
                df_scf_set = true;
            }
            "--no-rij" => {
                if rij_set || aux_basis_set || df_scf || jk_aux_basis.is_some() {
                    return Err(
                        "--no-rij cannot be combined with --rij, --df-scf/--rijk, --aux-basis, or --jk-aux-basis"
                            .into(),
                    );
                }
                rij = false;
                no_rij_flag = true;
            }
            "--cosx" => {
                cosx = true;
                cosx_set = true;
            }
            "--rijcosx" => {
                if no_rij_flag {
                    return Err("--no-rij cannot be combined with --rijcosx".into());
                }
                rij = true;
                rij_set = true;
                cosx = true;
                cosx_set = true;
            }
            "--cosx-grid" => {
                cosx_grid_set = true;
                cosx_grid = calchem_model::CosxGridLevel::from_name(&next_val(&mut i, arg)?)
                    .map_err(|e| e.to_string())?;
            }
            "--aux-basis" => {
                if no_rij_flag {
                    return Err("--no-rij cannot be combined with --aux-basis".into());
                }
                rij = true;
                rij_set = true;
                aux_basis_set = true;
                let v = next_val(&mut i, arg)?.to_ascii_lowercase();
                jfit_basis = match v.as_str() {
                    "auto-jfit" => calchem_model::JFitBasis::Auto,
                    "def2-jfit-f" => calchem_model::JFitBasis::Def2UpToF,
                    "def2-mtzvpp-j" | "def2-mtzvpp/j" => calchem_model::JFitBasis::Def2MtzvppJ,
                    _ => return Err(format!("Unknown RI-J auxiliary basis '{v}'")),
                }
            }
            "--gpu" => gpu = true,
            "--direct" => {
                if stored_flag {
                    return Err("--direct and --stored cannot be combined".into());
                }
                direct_flag = true;
                direct = Some(true);
            }
            "--stored" => {
                if direct_flag {
                    return Err("--direct and --stored cannot be combined".into());
                }
                stored_flag = true;
                direct = Some(false);
            }
            "--spherical" | "--5d" => {
                if cartesian_flag {
                    return Err("--spherical and --cartesian cannot be combined".into());
                }
                spherical_flag = true;
                spherical = true;
            }
            "--cartesian" | "--6d" => {
                if spherical_flag {
                    return Err("--spherical and --cartesian cannot be combined".into());
                }
                cartesian_flag = true;
                spherical = false;
            }
            "--lindep" => {
                let v = next_val(&mut i, "--lindep")?;
                let parsed = v
                    .parse::<f64>()
                    .map_err(|e| format!("Invalid --lindep '{v}': {e}"))?;
                if !parsed.is_finite() || parsed < 0.0 {
                    return Err(format!("--lindep must be finite and >= 0, got '{v}'"));
                }
                lindep_thresh = parsed;
            }
            "--charge" => {
                let v = next_val(&mut i, "--charge")?;
                charge_override = Some(
                    v.parse::<i32>()
                        .map_err(|e| format!("Invalid --charge '{v}': {e}"))?,
                );
            }
            "--mult" => {
                let v = next_val(&mut i, "--mult")?;
                mult_override = Some(positive_count(&v, "--mult")?);
            }
            "--max-iter" => {
                let v = next_val(&mut i, "--max-iter")?;
                max_iter = positive_count(&v, "--max-iter")?;
            }
            "--conv-e" => {
                let v = next_val(&mut i, "--conv-e")?;
                conv_energy = positive_float(&v, "--conv-e")?;
                conv_energy_set = true;
            }
            "--conv-d" => {
                let v = next_val(&mut i, "--conv-d")?;
                conv_density = positive_float(&v, "--conv-d")?;
                conv_density_set = true;
            }
            "--diis-max-vecs" => {
                let v = next_val(&mut i, "--diis-max-vecs")?;
                let cnt = positive_count(&v, "--diis-max-vecs")?;
                if !(2..=64).contains(&cnt) {
                    return Err(format!(
                        "--diis-max-vecs must be between 2 and 64, got {cnt}"
                    ));
                }
                diis_max_vecs = cnt;
            }
            "--solv" => solv_model = Some(next_val(&mut i, "--solv")?.to_ascii_lowercase()),
            "--solvent" => solvent = Some(next_val(&mut i, "--solvent")?.to_ascii_lowercase()),
            "--cav-radii" => {
                let v = next_val(&mut i, "--cav-radii")?.to_ascii_lowercase();
                if !matches!(v.as_str(), "uff" | "bondi" | "smd") {
                    return Err(format!(
                        "Unknown --cav-radii '{v}'; expected uff, bondi, or smd"
                    ));
                }
                cav_radii = Some(v);
            }
            "--solv-eq" => solv_eq = true,
            "--solv-neq" => solv_neq = true,
            "--solv-clr" | "--clr" => solv_clr = true,
            "--disp" => {
                disp_set = true;
                let d_val = next_val(&mut i, "--disp")?.to_ascii_lowercase();
                if d_val == "none" || d_val == "off" {
                    dispersion = None;
                    disp_set = false;
                } else {
                    dispersion = Some(d_val);
                }
            }
            "--td-mode" => {
                td_set = true;
                let v = next_val(&mut i, arg)?.to_ascii_lowercase();
                match v.as_str() {
                    "tda" => tda = true,
                    "lr" | "rpa" => tda = false,
                    "adc2" | "ri-adc2" | "riadc2" => {
                        adc2_mode_requested = true;
                    }
                    "sos-adc2" | "sosadc2" => {
                        adc2_mode_requested = true;
                        adc2_sos = true;
                    }
                    _ => {
                        return Err(format!(
                            "Invalid TD mode '{v}'; expected tda, lr, rpa, adc2, or sos-adc2"
                        ))
                    }
                }
            }
            "--td-approx" => {
                td_set = true;
                td_approx_set = true;
                let v = next_val(&mut i, arg)?.to_ascii_lowercase();
                match v.as_str() {
                    "exact" | "full" => td_approx = "exact".to_string(),
                    "ris" | "tddft-ris" | "tda-ris" => td_approx = "ris".to_string(),
                    _ => return Err(format!("Invalid --td-approx '{v}'; expected exact or ris")),
                }
            }
            "--frozen-core" => {
                full_core = false;
            }
            "--spin" => {
                td_set = true;
                spin_set = true;
                spin =
                    SpinManifold::from_name(&next_val(&mut i, arg)?).map_err(|e| e.to_string())?;
            }
            "--root" => {
                let v = next_val(&mut i, "--root")?;
                root = Some(
                    v.parse::<usize>()
                        .map_err(|e| format!("Invalid --root value '{v}': {e}"))?,
                );
            }
            "--threads" => threads = Some(positive_count(&next_val(&mut i, arg)?, arg)?),
            "--freq-jobs" => {
                freq_set = true;
                freq_jobs = positive_count(&next_val(&mut i, arg)?, arg)?;
            }
            "--freq-step" => {
                freq_set = true;
                freq_step = positive_float(&next_val(&mut i, arg)?, arg)?;
            }
            "--hessian" => {
                hessian_set = true;
                let v = next_val(&mut i, arg)?.to_ascii_lowercase();
                hessian_mode = match v.as_str() {
                    "auto" => calchem_vib::HessianMode::Auto,
                    "analytic" | "analytical" | "cpks" | "cphf" => {
                        calchem_vib::HessianMode::Analytic
                    }
                    "numerical" | "numeric" | "fd" => calchem_vib::HessianMode::Numerical,
                    _ => {
                        return Err(format!(
                            "Unsupported --hessian mode '{v}'; expected auto, analytic, or numerical"
                        ))
                    }
                };
            }
            "--max-force" => {
                opt_set = true;
                optimizer.max_force = positive_float(&next_val(&mut i, arg)?, arg)?;
            }
            "--rms-force" => {
                opt_set = true;
                optimizer.rms_force = positive_float(&next_val(&mut i, arg)?, arg)?;
            }
            "--max-displacement" => {
                opt_set = true;
                optimizer.max_displacement = positive_float(&next_val(&mut i, arg)?, arg)?;
            }
            "--rms-displacement" => {
                opt_set = true;
                optimizer.rms_displacement = positive_float(&next_val(&mut i, arg)?, arg)?;
            }
            "--frame" => {
                let raw_f = next_val(&mut i, "--frame")?;
                frame = Some(parse_frame_spec(&raw_f)?);
            }
            "--max-step-bohr" => {
                opt_set = true;
                optimizer.max_step_bohr = positive_float(&next_val(&mut i, arg)?, arg)?;
            }
            "--max-line-searches" => {
                opt_set = true;
                optimizer.max_line_searches = positive_count(&next_val(&mut i, arg)?, arg)?;
            }
            "--checkpoint" => checkpoint = Some(next_val(&mut i, arg)?),
            "--resume" => resume = Some(next_val(&mut i, arg)?),
            "--nstates" => {
                td_set = true;
                nstates_set = true;
                let v = next_val(&mut i, "--nstates")?;
                nstates = positive_count(&v, "--nstates")?;
            }
            "--opt-max-cycles" => {
                opt_set = true;
                let v = next_val(&mut i, "--opt-max-cycles")?;
                opt_max_cycles = positive_count(&v, "--opt-max-cycles")?;
            }
            "--json" => json = true,
            "--out" => out_path = Some(next_val(&mut i, "--out")?),
            "--write-xyz" | "--opt-xyz" => {
                write_xyz = Some(next_val(&mut i, "--write-xyz")?);
            }
            "--write-fchk" => write_fchk = Some(next_val(&mut i, "--write-fchk")?),
            "--write-nto-fchk" => write_nto_fchk = Some(next_val(&mut i, "--write-nto-fchk")?),
            "--write-g16-log" => write_g16_log = Some(next_val(&mut i, "--write-g16-log")?),
            "--root-track" => root_track = true,
            "--soc" => soc = true,
            "--hole-electron" => hole_electron = true,
            "--scs-mp2" => scs_mp2 = true,
            "--full-core" => full_core = true,
            "--pno-tier" => {
                pno_tier = calchem_scf::PnoTier::from_name(&next_val(&mut i, "--pno-tier")?)?;
                pno_tier_set = true;
            }
            "--localize" => {
                localize =
                    calchem_scf::LocalizationMethod::from_name(&next_val(&mut i, "--localize")?)?;
                localize_set = true;
            }
            "--cas-electrons" | "--cas-ne" => {
                cas_electrons = Some(
                    next_val(&mut i, "--cas-electrons")?
                        .parse::<usize>()
                        .map_err(|e| format!("Invalid --cas-electrons value: {e}"))?,
                );
            }
            "--cas-orbitals" | "--cas-no" => {
                cas_orbitals = Some(
                    next_val(&mut i, "--cas-orbitals")?
                        .parse::<usize>()
                        .map_err(|e| format!("Invalid --cas-orbitals value: {e}"))?,
                );
            }
            "--sa-states" => {
                sa_states = positive_count(&next_val(&mut i, "--sa-states")?, "--sa-states")?;
                sa_states_set = true;
            }
            "--mecp-states" => {
                mecp_states = Some(next_val(&mut i, "--mecp-states")?);
            }
            "--mecp-alpha" => {
                mecp_alpha = next_val(&mut i, "--mecp-alpha")?
                    .parse::<f64>()
                    .map_err(|e| format!("Invalid --mecp-alpha value: {e}"))?;
                if !mecp_alpha.is_finite() || mecp_alpha <= 0.0 {
                    return Err("--mecp-alpha must be finite and > 0".into());
                }
            }
            "--mecp-gap-tol" => {
                mecp_gap_tol = next_val(&mut i, "--mecp-gap-tol")?
                    .parse::<f64>()
                    .map_err(|e| format!("Invalid --mecp-gap-tol value: {e}"))?;
                if !mecp_gap_tol.is_finite() || mecp_gap_tol <= 0.0 {
                    return Err("--mecp-gap-tol must be finite and > 0".into());
                }
            }
            "--mecp-max-gperp" => {
                mecp_max_gperp = next_val(&mut i, "--mecp-max-gperp")?
                    .parse::<f64>()
                    .map_err(|e| format!("Invalid --mecp-max-gperp value: {e}"))?;
                if !mecp_max_gperp.is_finite() || mecp_max_gperp <= 0.0 {
                    return Err("--mecp-max-gperp must be finite and > 0".into());
                }
            }
            "--cas-active-indices" => {
                let raw = next_val(&mut i, "--cas-active-indices")?;
                let mut idxs = Vec::new();
                for tok in raw.split(',') {
                    let t = tok.trim();
                    if t.is_empty() {
                        continue;
                    }
                    let v = t
                        .parse::<usize>()
                        .map_err(|e| format!("Invalid index '{t}' in --cas-active-indices: {e}"))?;
                    idxs.push(v);
                }
                cas_active_indices = Some(idxs);
            }
            "--frag-split" => {
                frag_split = Some(positive_count(
                    &next_val(&mut i, "--frag-split")?,
                    "--frag-split",
                )?)
            }
            "--cp" | "--counterpoise" => counterpoise = true,
            "--state-init" => state_init = Some(next_val(&mut i, "--state-init")?),
            "--state-final" => state_final = Some(next_val(&mut i, "--state-final")?),
            "--soc-json" => soc_json = Some(next_val(&mut i, "--soc-json")?),
            "--vibronic-kind" => {
                let v = next_val(&mut i, "--vibronic-kind")?.to_ascii_lowercase();
                vibronic_kind = Some(match v.as_str() {
                    "absorption" | "abs" => calchem_prop::vibronic::VibronicKind::Absorption,
                    "fluorescence" | "fl" | "em" | "emission" => {
                        calchem_prop::vibronic::VibronicKind::Fluorescence
                    }
                    "phosphorescence" | "ph" | "phos" => {
                        calchem_prop::vibronic::VibronicKind::Phosphorescence
                    }
                    _ => return Err(format!("Unsupported --vibronic-kind '{v}'")),
                });
            }
            "--temp" => {
                let v = next_val(&mut i, "--temp")?;
                temp_k = positive_float(&v, "--temp")?;
            }
            "--spectrum-csv" => spectrum_csv = Some(next_val(&mut i, "--spectrum-csv")?),
            "--raman" => raman = true,
            "--opv-out" => opv_out = Some(next_val(&mut i, "--opv-out")?),
            s if s.starts_with('-') => {
                let mut msg = format!("Unknown option flag '{s}'");
                if let Some(hint) = suggest_flag(s) {
                    msg.push_str(&format!(". Did you mean '{hint}'?"));
                } else {
                    msg.push_str(". Run 'calchem --help' or 'calchem presets' for usage examples.");
                }
                return Err(msg);
            }
            pos => {
                if input_path.is_some() {
                    return Err(format!("Unexpected extra positional argument '{pos}'"));
                }
                input_path = Some(pos.to_string());
            }
        }
        i += 1;
    }

    // Apply --preset recipe defaults only to parameters not explicitly overridden by the user.
    if let Some(p) = preset {
        let is_hf_override = matches!(method, Method::Rhf | Method::Uhf);
        match p {
            Preset::Fast => {
                if task == Task::Ts && !xc_set {
                    // P-RFO TS requires dispersion-free gradient/Hessian consistency.
                    xc = "b3lyp".to_string();
                    if !basis_set && basis_file.is_none() {
                        basis = "def2-svp".to_string();
                    }
                    if !spherical_flag && !cartesian_flag {
                        spherical = true;
                    }
                    if !no_rij_flag && !stored_flag && !df_scf_set {
                        rij = true;
                        if !cosx_set {
                            cosx = true;
                        }
                    }
                    eprintln!(
                        "[preset=fast] Using dispersion-free B3LYP/def2-SVP (RIJCOSX, 5D) for --task ts P-RFO saddle search."
                    );
                } else if !is_hf_override
                    && !xc_set
                    && !basis_set
                    && basis_file.is_none()
                    && !cartesian_flag
                    && !stored_flag
                    && !no_rij_flag
                    && !cosx_set
                    && !df_scf_set
                {
                    xc = "r2scan-3c".to_string();
                    if !grid_set {
                        grid = "fine".to_string();
                    }
                } else {
                    if !is_hf_override && !xc_set {
                        xc = "r2scan".to_string();
                    }
                    if !basis_set && basis_file.is_none() {
                        basis = "def2-svp".to_string();
                    }
                    if !spherical_flag && !cartesian_flag {
                        spherical = true;
                    }
                    if !no_rij_flag && !stored_flag && !df_scf_set {
                        rij = true;
                    }
                    if !is_hf_override && !disp_set && task != Task::Ts {
                        dispersion = Some("d4".to_string());
                    }
                }
            }
            Preset::Standard => {
                if !is_hf_override && !xc_set {
                    xc = "b3lyp".to_string();
                }
                if !basis_set && basis_file.is_none() {
                    basis = "def2-svp".to_string();
                }
                if !is_hf_override && !grid_set {
                    grid = "fine".to_string();
                }
                if !spherical_flag && !cartesian_flag {
                    spherical = true;
                }
                if !no_rij_flag && !stored_flag && !df_scf_set {
                    rij = true;
                    if !cosx_set {
                        cosx = true;
                    }
                }
                if !is_hf_override && !disp_set && xc != "wb97x-d" && xc != "r2scan-3c" {
                    if task == Task::Ts {
                        eprintln!(
                            "[preset=standard] Note: omitting D3(BJ) during --task ts P-RFO saddle search; run single-point --preset accurate afterwards for barrier energetics."
                        );
                    } else {
                        dispersion = Some("d3bj".to_string());
                    }
                }
            }
            Preset::Accurate => {
                if !is_hf_override && !xc_set {
                    xc = "b3lyp".to_string();
                }
                if !basis_set && basis_file.is_none() {
                    basis = "def2-tzvp".to_string();
                }
                if !is_hf_override && !grid_set {
                    grid = "ultrafine".to_string();
                }
                if !spherical_flag && !cartesian_flag {
                    spherical = true;
                }
                if !no_rij_flag && !stored_flag && !df_scf_set {
                    rij = true;
                    if !cosx_set {
                        cosx = true;
                    }
                }
                if !is_hf_override && !disp_set && xc != "wb97x-d" && xc != "r2scan-3c" {
                    if task == Task::Ts {
                        eprintln!(
                            "[preset=accurate] Note: omitting D3(BJ) during --task ts P-RFO saddle search."
                        );
                    } else {
                        dispersion = Some("d3bj".to_string());
                    }
                }
            }
            Preset::Multiwfn => {
                if !is_hf_override && !xc_set {
                    xc = "b3lyp".to_string();
                }
                if !basis_set && basis_file.is_none() {
                    basis = "6-31g(d,p)".to_string();
                }
                if !is_hf_override && !grid_set {
                    grid = "fine".to_string();
                }
                if !spherical_flag && !cartesian_flag {
                    spherical = false; // 6D/10F Cartesian for Gaussian / Multiwfn / WaveCraft parity
                }
                if !direct_flag && !stored_flag {
                    direct = Some(true);
                }
                if !is_hf_override && !disp_set && xc != "wb97x-d" && xc != "r2scan-3c" && task != Task::Ts {
                    dispersion = Some("d3bj".to_string());
                }
            }
            Preset::Gold => {
                if !method_set {
                    method = Method::RccsdT;
                }
                if !basis_set && basis_file.is_none() {
                    basis = "cc-pvtz".to_string();
                }
                if !spherical_flag && !cartesian_flag {
                    spherical = true;
                }
                if !no_rij_flag && !stored_flag && !cosx_set {
                    df_scf = true;
                }
            }
        }
    }

    if stored_flag && (rij || df_scf) {
        return Err("--stored cannot be combined with --rij, --df-scf/--rijk, or --aux-basis".into());
    }
    if df_scf && cosx {
        return Err("--df-scf/--rijk cannot be combined with --cosx/--rijcosx".into());
    }
    if cosx_grid_set && !cosx {
        return Err("--cosx-grid requires --cosx".into());
    }
    if cosx && stored_flag {
        return Err(
            "--cosx cannot be combined with --stored; use --rij --cosx or --direct --cosx".into(),
        );
    }
    if solv_eq && solv_model.is_none() {
        return Err("--solv-eq requires --solv".into());
    }
    if solv_neq && solv_model.is_none() {
        return Err("--solv-neq requires --solv".into());
    }
    if solv_eq && solv_neq {
        return Err("--solv-eq and --solv-neq cannot be combined".into());
    }
    if solv_clr && solv_model.is_none() {
        return Err("--solv-clr requires --solv".into());
    }
    if solv_clr && task != Task::TdDft {
        return Err("--solv-clr is only supported with --task tddft".into());
    }
    if solv_clr && matches!(method, Method::Uhf | Method::Uks) {
        return Err(
            "--solv-clr currently supports closed-shell restricted references (rhf/rks) only"
                .into(),
        );
    }
    if cav_radii.is_some() && solv_model.is_none() {
        return Err("--cav-radii requires --solv".into());
    }
    if solv_model.as_deref() == Some("smd") && cav_radii.as_deref().is_some_and(|r| r != "smd") {
        return Err("--solv smd requires SMD intrinsic radii (--cav-radii smd)".into());
    }
    if let Some(r) = root {
        if method != Method::Casscf && r == 0 {
            return Err(format!(
                "--root must be >= 1 for {:?} (0-based --root 0 is only valid for --method casscf)",
                method
            ));
        }
        if !matches!(task, Task::Gradient | Task::Opt | Task::TdDft) {
            return Err(
                "--root is only supported with --task grad, --task opt, or --task tddft".into(),
            );
        }
        if matches!(task, Task::Gradient | Task::Opt) && spin_set && spin == SpinManifold::Both {
            return Err(
                "Excited-state --root gradient/optimization requires --spin singlet or --spin triplet (not both)"
                    .into(),
            );
        }
        if matches!(task, Task::Gradient | Task::Opt)
            && spin_set
            && matches!(method, Method::Uhf | Method::Uks)
        {
            return Err(
                "--spin is only valid for closed-shell rhf/rks excited-state --root grad/opt; open-shell uhf/uks solves the full spin-orbital manifold"
                    .into(),
            );
        }
        if method != Method::Casscf && nstates_set && r > nstates {
            return Err(format!("--root {r} cannot exceed --nstates {nstates}"));
        }
        if method != Method::Casscf && !nstates_set && r > nstates {
            nstates = r + 2;
        }
        if method == Method::Casscf && r >= sa_states {
            return Err(format!(
                "CASSCF 0-based --root {r} must be < --sa-states {sa_states}"
            ));
        }
    }
    if root_track && (task != Task::Opt || root.is_none()) {
        return Err("--root-track requires --task opt with --root".into());
    }
    if soc && !matches!(task, Task::TdDft | Task::Mecp) {
        return Err("--soc requires --task tddft or --task mecp".into());
    }
    if soc && matches!(method, Method::Uhf | Method::Uks) {
        return Err("--soc currently requires a closed-shell restricted reference (rhf/rks)".into());
    }
    if soc && !spin_set {
        spin = SpinManifold::Both;
    } else if soc && task == Task::TdDft && spin != SpinManifold::Both {
        return Err("--soc requires --spin both (singlet and triplet manifolds)".into());
    }
    if (write_nto_fchk.is_some() || write_g16_log.is_some() || hole_electron) && task != Task::TdDft
    {
        return Err("--write-nto-fchk/--write-g16-log/--hole-electron require --task tddft".into());
    }
    if (write_nto_fchk.is_some() || hole_electron) && root.is_none() {
        root = Some(1);
    }
    if task == Task::Coupling && frag_split.is_none() {
        return Err("--task coupling requires --frag-split <N>".into());
    }
    if matches!(task, Task::Coupling | Task::OpvParams)
        && matches!(method, Method::Uhf | Method::Uks)
    {
        return Err(
            "--task coupling/opv-params require a closed-shell restricted neutral reference (rhf/rks)"
                .into(),
        );
    }
    if (frag_split.is_some() || counterpoise) && !matches!(task, Task::Coupling | Task::OpvParams)
    {
        return Err("--frag-split/--cp require --task coupling or --task opv-params".into());
    }
    if solv_eq && task != Task::TdDft && root.is_none() {
        return Err(
            "--solv-eq is only supported with --task tddft or excited-state --root grad/opt".into(),
        );
    }
    if solv_neq && root.is_none() {
        return Err("--solv-neq is only supported with excited-state --root grad/opt".into());
    }
    if write_fchk.is_some() && task == Task::Freq {
        return Err("--write-fchk is supported for energy, grad, opt, and tddft tasks".into());
    }
    let is_dlpno_cli = matches!(
        method,
        Method::DlpnoMp2 | Method::DlpnoCcsd | Method::DlpnoCcsdT
    );
    if !is_dlpno_cli && (pno_tier_set || localize_set) {
        return Err(
            "--pno-tier and --localize require --method dlpno-mp2, dlpno-ccsd, or dlpno-ccsd(t)"
                .into(),
        );
    }
    if is_dlpno_cli && task != Task::Energy {
        return Err(format!(
            "Method '{:?}' currently supports single-point energy (--task energy) only; gradients, optimization, frequencies, and TD-DFT are not supported for DLPNO",
            method
        ));
    }
    if is_dlpno_cli && solv_model.is_some() {
        return Err(
            "DLPNO-MP2 / DLPNO-CCSD / DLPNO-CCSD(T0) does not currently support implicit solvation (--solv)"
                .into(),
        );
    }
    if matches!(method, Method::Rhf | Method::Uhf) && (xc_set || grid_set) {
        return Err("--xc/--grid cannot be used with Hartree-Fock methods (rhf/uhf)".into());
    }
    if is_dlpno_cli && (xc_set || grid_set) {
        return Err("--xc/--grid cannot be used with DLPNO methods".into());
    }
    if adc2_mode_requested {
        if matches!(task, Task::Gradient | Task::Opt | Task::Ts | Task::Freq) {
            return Err(
                "Analytic gradients/opt/freq are not supported for RI-ADC(2)/SOS-ADC(2)".into(),
            );
        }
        if task == Task::TdDft {
            task = Task::Adc2;
        }
        if matches!(method, Method::Uhf | Method::Uks | Method::Ump2) {
            return Err(
                "RI-ADC(2)/SOS-ADC(2) currently supports closed-shell singlet RHF references only (open-shell uhf/uks/ump2 rejected)"
                    .into(),
            );
        }
        method = Method::Rhf;
        method_set = true;
    }
    if td_approx_set && td_approx == "ris" {
        if task != Task::TdDft {
            return Err("--td-approx ris requires --task tddft".into());
        }
        if matches!(method, Method::Uhf | Method::Uks | Method::Ump2) {
            return Err(
                "--td-approx ris currently supports closed-shell singlet references (rhf/rks) only"
                    .into(),
            );
        }
    }
    if !matches!(task, Task::TdDft | Task::Adc2 | Task::Mecp) && td_set && root.is_none() {
        return Err(
            "--td-mode/--spin/--nstates require --task tddft or --task mecp (or --root with --task grad/opt)"
                .into(),
        );
    }
    if task == Task::TdDft && spin_set && matches!(method, Method::Uhf | Method::Uks) {
        return Err(
            "--spin (singlet/triplet/both) is only valid for closed-shell rhf/rks TD-DFT; unrestricted uhf/uks TD-DFT solves the full spin-orbital manifold automatically"
                .into(),
        );
    }
    if raman && task != Task::Freq {
        return Err("--raman requires --task freq".into());
    }
    if task != Task::Freq && freq_set {
        return Err("--freq-step/--freq-jobs require --task freq".into());
    }
    if !matches!(task, Task::Freq | Task::Ts | Task::NebTs) && hessian_set {
        return Err("--hessian requires --task freq, --task ts, or --task neb-ts".into());
    }
    if !matches!(
        task,
        Task::Opt | Task::Mecp | Task::Ts | Task::Neb | Task::NebTs | Task::Scan
    ) && opt_set
    {
        return Err(
            "Optimization flags (--opt-max-cycles, --max-force, ...) require --task opt, mecp, ts, neb, neb-ts, or scan"
                .into(),
        );
    }
    if task == Task::Ts && solv_model.is_some() {
        return Err(
            "--task ts currently supports gas-phase P-RFO only; verify solvated frequencies via --task freq --solv ..."
                .into(),
        );
    }
    if task == Task::Ts && (disp_set || xc.trim().eq_ignore_ascii_case("r2scan-3c")) {
        return Err(
            "--task ts does not currently wire empirical dispersion/gCP terms into P-RFO; do not silently drop them"
                .into(),
        );
    }
    let norm_xc = xc.trim().to_ascii_lowercase().replace(['-', '_'], "");
    let is_r2scan3c = norm_xc == "r2scan3c";
    if is_r2scan3c {
        if basis_set && !basis.trim().eq_ignore_ascii_case("def2-mtzvpp") {
            return Err(format!(
                "--xc r2scan-3c fixes basis to 'def2-mtzvpp'; conflicting --basis '{basis}' is not allowed"
            ));
        }
        if aux_basis_set && jfit_basis != calchem_model::JFitBasis::Def2MtzvppJ {
            return Err(
                "--xc r2scan-3c fixes RI-J auxiliary basis to 'def2-mtzvpp-j'; conflicting --aux-basis is not allowed"
                    .into(),
            );
        }
        if disp_set {
            return Err(
                "r2SCAN-3c already includes built-in D4 dispersion and gCP; do not combine with --disp"
                    .into(),
            );
        }
        if cartesian_flag {
            return Err(
                "--xc r2scan-3c requires pure spherical 5D/7F orbitals; --cartesian/--6d is not allowed"
                    .into(),
            );
        }
        if stored_flag {
            return Err("--xc r2scan-3c requires RI-J; --stored is not allowed".into());
        }
        if no_rij_flag {
            return Err("--xc r2scan-3c requires RI-J; --no-rij is not allowed".into());
        }
        if cosx_set || cosx_grid_set {
            return Err(
                "--xc r2scan-3c is pure meta-GGA RI-J without COSX; --cosx/--rijcosx is not allowed"
                    .into(),
            );
        }
        xc = "r2scan-3c".to_string();
        basis = "def2-mtzvpp".to_string();
        jfit_basis = calchem_model::JFitBasis::Def2MtzvppJ;
        rij = true;
        spherical = true;
        if dispersion.is_none() {
            dispersion = Some("d4".to_string());
        }
    }
    if task == Task::Vibronic {
        if state_init.is_none() || state_final.is_none() {
            return Err(
                "--task vibronic requires --state-init <json> and --state-final <json>".into(),
            );
        }
    } else if state_init.is_some()
        || state_final.is_some()
        || soc_json.is_some()
        || vibronic_kind.is_some()
        || spectrum_csv.is_some()
    {
        return Err(
            "--state-init/--state-final/--soc-json/--vibronic-kind/--spectrum-csv require --task vibronic"
                .into(),
        );
    }
    let is_cas_cli = matches!(method, Method::Casscf | Method::Nevpt2);
    if !is_cas_cli
        && (cas_electrons.is_some()
            || cas_orbitals.is_some()
            || sa_states_set
            || cas_active_indices.is_some())
    {
        return Err(
            "--cas-electrons/--cas-orbitals/--sa-states/--cas-active-indices require --method casscf or --method nevpt2"
                .into(),
        );
    }
    if is_cas_cli {
        let (Some(_ne), Some(no)) = (cas_electrons, cas_orbitals) else {
            return Err(
                "--method casscf/nevpt2 requires both --cas-electrons <ne> and --cas-orbitals <no>"
                    .into(),
            );
        };
        if method == Method::Nevpt2 && task != Task::Energy {
            return Err(format!(
                "Method 'nevpt2' currently supports single-point energy (--task energy) only (got --task {:?})",
                task
            ));
        }
        if method == Method::Casscf
            && !matches!(task, Task::Energy | Task::Gradient | Task::Opt | Task::Mecp)
        {
            return Err(format!(
                "Method 'casscf' supports energy, grad, opt, and mecp (got --task {:?})",
                task
            ));
        }
        if solv_model.is_some() {
            return Err(
                "CASSCF / SC-NEVPT2 does not currently support implicit solvation (--solv)".into(),
            );
        }
        if let Some(ref idxs) = cas_active_indices {
            if idxs.len() != no {
                return Err(format!(
                    "--cas-active-indices length ({}) must equal --cas-orbitals ({no})",
                    idxs.len()
                ));
            }
        }
    }
    if task == Task::CrystalEmbed && cif_path.is_none() {
        return Err("--task crystal-embed requires --cif <file.cif>".into());
    }
    let has_pbc_flags = lattice_str.is_some()
        || poscar_path.is_some()
        || kmesh_str.is_some()
        || band_path.is_some()
        || dos;
    if has_pbc_flags && task != Task::Pbc {
        if task == Task::Energy {
            task = Task::Pbc;
        } else {
            return Err(format!(
                "PBC flags (--lattice/--poscar/--kmesh/--band-path/--dos) cannot be combined with --task {:?}; use --task pbc",
                task
            ));
        }
    }
    if relativistic.is_two_component() && task != Task::Energy {
        return Err(format!(
            "--rel {} (2C-X2C GHF/GKS) currently supports only --task energy (got {:?})",
            relativistic.as_str(),
            task
        ));
    }
    if relativistic.is_x2c()
        && !relativistic.is_two_component()
        && matches!(
            task,
            Task::Ts
                | Task::Freq
                | Task::Neb
                | Task::NebTs
                | Task::Scan
                | Task::Aimd
                | Task::Conformers
                | Task::Pbc
        )
    {
        return Err(format!(
            "--rel x2c (SFX2C-1e) supports energy, grad, opt, mecp, tddft, nmr, epr, polar, coupling, crystal-embed, mp2, ccsd(t), casscf, nevpt2 (got --task {:?})",
            task
        ));
    }
    let input_path = if matches!(task, Task::Vibronic | Task::CrystalEmbed | Task::Pbc) {
        input_path.unwrap_or_else(|| {
            cif_path
                .clone()
                .or_else(|| poscar_path.clone())
                .unwrap_or_default()
        })
    } else {
        input_path.ok_or_else(|| {
            "Missing input .gjf/.xyz/.json file path (tip: pass <molecule.xyz>, -i <molecule.xyz>, or run 'calchem demo' / 'calchem doctor')".to_string()
        })?
    };
    Ok(CliArgs {
        input_path,
        preset,
        task,
        method,
        method_set,
        xc,
        basis,
        basis_file,
        aux_basis_file,
        jk_aux_basis,
        grid,
        rij,
        df_scf,
        cosx,
        cosx_grid,
        jfit_basis,
        spherical,
        is_r2scan3c,
        lindep_thresh,
        direct,
        gpu,
        charge_override,
        mult_override,
        max_iter,
        conv_energy,
        conv_density,
        conv_energy_set,
        conv_density_set,
        diis_max_vecs,
        solv_model,
        solvent,
        cav_radii,
        solv_eq,
        solv_neq,
        solv_clr,
        dispersion,
        tda,
        td_approx,
        adc2_sos,
        spin,
        root,
        root_track,
        soc,
        hole_electron,
        scs_mp2,
        full_core,
        pno_tier,
        localize,
        cas_electrons,
        cas_orbitals,
        sa_states,
        cas_active_indices,
        frag_split,
        counterpoise,
        threads,
        freq_step,
        freq_jobs,
        hessian_mode,
        optimizer,
        checkpoint,
        resume,
        frame,
        nstates,
        opt_max_cycles,
        json,
        out_path,
        write_xyz,
        write_fchk,
        write_nto_fchk,
        write_g16_log,
        state_init,
        state_final,
        soc_json,
        vibronic_kind,
        temp_k,
        spectrum_csv,
        raman,
        point_charges_path,
        point_charge_units,
        product_path,
        n_images,
        scan_coord,
        md_steps,
        md_dt_fs,
        md_ensemble,
        md_temp_k,
        md_tau_fs,
        md_seed,
        traj_out,
        relativistic,
        cif_path,
        crystal_radius_ang,
        embed_charge,
        embed_max_iter,
        embed_damping,
        write_pc_path,
        max_conformers,
        ewin_kcal,
        rmsd_thresh_ang,
        conformers_xyz,
        opv_out,
        mecp_states,
        mecp_alpha,
        mecp_gap_tol,
        mecp_max_gperp,
        lattice_str,
        poscar_path,
        kmesh_str,
        band_path,
        band_npts,
        band_csv,
        dos,
        dos_sigma_ev,
        dos_csv,
        smearing_mode,
        smearing_ev,
        rsgdf_omega,
        no_ewald_exxdiv,
        soc_screen,
        c_light_au,
    })
}

fn parse_atom_token(tok: &str) -> Result<String, String> {
    let base = tok.split('(').next().unwrap_or(tok).trim();
    if let Ok(z) = base.parse::<u8>() {
        return symbol_from_atomic_number(z).map_err(|e| e.to_string());
    }
    Ok(base.to_string())
}

fn parse_atom_line(line: &str, in_bohr: bool) -> Result<Atom, String> {
    let parts: Vec<&str> = line.split_whitespace().collect();
    if parts.len() < 4 {
        return Err(format!("Invalid coordinate line: '{line}'"));
    }
    let sym = parse_atom_token(parts[0])?;
    let x: f64 = parts[1]
        .parse()
        .map_err(|e| format!("Bad x in '{line}': {e}"))?;
    let y: f64 = parts[2]
        .parse()
        .map_err(|e| format!("Bad y in '{line}': {e}"))?;
    let z: f64 = parts[3]
        .parse()
        .map_err(|e| format!("Bad z in '{line}': {e}"))?;
    if in_bohr {
        Atom::from_bohr(&sym, [x, y, z]).map_err(|e| e.to_string())
    } else {
        Atom::from_angstrom(&sym, [x, y, z]).map_err(|e| e.to_string())
    }
}

pub(crate) fn parse_frame_spec(raw: &str) -> Result<XyzFrameSpec, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "first" => Ok(XyzFrameSpec::First),
        "last" => Ok(XyzFrameSpec::Last),
        other => other
            .parse::<usize>()
            .map(XyzFrameSpec::Index)
            .map_err(|_| {
                format!(
                    "Invalid --frame value '{raw}'; expected first, last, or 0-based index"
                )
            }),
    }
}

pub(crate) fn strip_utf8_bom(s: &str) -> &str {
    s.strip_prefix('\u{feff}').unwrap_or(s)
}

pub(crate) fn parse_xyz_frames(content: &str) -> Result<Vec<Molecule>, String> {
    let lines: Vec<&str> = strip_utf8_bom(content).lines().collect();
    let mut idx = 0usize;
    let mut frames = Vec::new();
    while idx < lines.len() {
        while idx < lines.len() && lines[idx].trim().is_empty() {
            idx += 1;
        }
        if idx >= lines.len() {
            break;
        }
        let count = positive_count(lines[idx].trim(), "XYZ atom count")?;
        idx += 1;
        if idx >= lines.len() {
            return Err("Missing XYZ comment line".to_string());
        }
        idx += 1;
        let mut atoms = Vec::with_capacity(count.min(4096));
        for a in 0..count {
            if idx >= lines.len() {
                return Err(format!(
                    "XYZ frame {} declared {count} atoms, but EOF reached after {a} atoms",
                    frames.len()
                ));
            }
            let line = lines[idx];
            idx += 1;
            if line.trim().is_empty() {
                return Err(format!(
                    "Unexpected blank line inside XYZ frame {} at atom {a}/{count}",
                    frames.len()
                ));
            }
            atoms.push(parse_atom_line(line, false)?);
        }
        frames.push(Molecule::new(atoms, 0, 1));
    }
    if frames.is_empty() {
        return Err("No frames parsed from XYZ input".to_string());
    }
    Ok(frames)
}

pub(crate) fn load_molecule(path_str: &str) -> Result<Molecule, String> {
    load_molecule_with_frame(path_str, None)
}

pub(crate) fn load_molecule_with_frame(
    path_str: &str,
    frame: Option<XyzFrameSpec>,
) -> Result<Molecule, String> {
    let p = Path::new(path_str);
    if !p.exists() {
        return Err(format!("Input file not found: {path_str}"));
    }
    let raw = std::fs::read_to_string(p).map_err(|e| format!("Failed to read '{path_str}': {e}"))?;
    let content = strip_utf8_bom(&raw);
    let ext = p
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    if ext == "json" {
        let val: serde_json::Value = serde_json::from_str(content)
            .map_err(|e| format!("Failed to parse JSON input '{path_str}': {e}"))?;
        let schema = val.get("schema").and_then(|v| v.as_str()).unwrap_or("");
        if schema != "opv.molecule.v1" {
            return Err(format!(
                "Unsupported JSON input schema '{schema}' in '{path_str}' (expected 'opv.molecule.v1'; for QCSchema input use '--qcschema <input.json>')"
            ));
        }
        let mol_obj = val.get("molecule").ok_or_else(|| {
            format!("opv.molecule.v1 file '{path_str}' is missing required 'molecule' object")
        })?;
        let charge = mol_obj.get("charge").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
        let mult = mol_obj
            .get("multiplicity")
            .and_then(|v| v.as_u64())
            .unwrap_or(1) as usize;
        let mut parsed_mol = if let Some(arr) = mol_obj.get("atoms").and_then(|v| v.as_array()) {
            let mut atoms = Vec::with_capacity(arr.len());
            for (idx, item) in arr.iter().enumerate() {
                let sym = item
                    .get("symbol")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| format!("opv.molecule.v1 atom #{idx} missing 'symbol'"))?;
                let xyz = item
                    .get("xyz_angstrom")
                    .or_else(|| item.get("xyz"))
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| {
                        format!("opv.molecule.v1 atom #{idx} missing 'xyz_angstrom'")
                    })?;
                if xyz.len() != 3 {
                    return Err(format!(
                        "opv.molecule.v1 atom #{idx} coordinates must have length 3"
                    ));
                }
                let x = xyz[0].as_f64().ok_or("Invalid x coordinate")?;
                let y = xyz[1].as_f64().ok_or("Invalid y coordinate")?;
                let z = xyz[2].as_f64().ok_or("Invalid z coordinate")?;
                atoms.push(Atom::from_angstrom(sym, [x, y, z]).map_err(|e| e.to_string())?);
            }
            Molecule::new(atoms, charge, mult)
        } else if let Some(xyz_val) = mol_obj.get("geometry_xyz").and_then(|v| v.as_str()) {
            if xyz_val.contains('\n') {
                let frames = parse_xyz_frames(xyz_val)?;
                frames
                    .into_iter()
                    .next()
                    .ok_or("Empty inline geometry_xyz in opv.molecule.v1")?
            } else {
                let rel = Path::new(xyz_val);
                let resolved = if rel.is_absolute() {
                    rel.to_path_buf()
                } else {
                    p.parent().unwrap_or_else(|| Path::new(".")).join(rel)
                };
                let xyz_text = std::fs::read_to_string(&resolved).map_err(|e| {
                    format!(
                        "Failed to read geometry_xyz '{}' referenced by '{}': {e}",
                        resolved.display(),
                        path_str
                    )
                })?;
                let frames = parse_xyz_frames(strip_utf8_bom(&xyz_text))?;
                frames
                    .into_iter()
                    .next()
                    .ok_or("Empty geometry_xyz file in opv.molecule.v1")?
            }
        } else {
            return Err(format!(
                "opv.molecule.v1 file '{path_str}' requires 'molecule.geometry_xyz' or 'molecule.atoms'"
            ));
        };
        parsed_mol.charge = charge;
        parsed_mol.multiplicity = mult;
        return Ok(parsed_mol);
    }

    if ext == "xyz" {
        let frames = parse_xyz_frames(content)?;
        let selected_idx = match frame {
            None => {
                if frames.len() > 1 {
                    return Err(format!(
                        "XYZ file '{path_str}' contains {} frames; pass --frame first, --frame last, or --frame <0-based-index> (tip: use --frame last for the final geometry)",
                        frames.len()
                    ));
                }
                0
            }
            Some(XyzFrameSpec::First) => 0,
            Some(XyzFrameSpec::Last) => frames.len() - 1,
            Some(XyzFrameSpec::Index(k)) => {
                if k >= frames.len() {
                    return Err(format!(
                        "Requested --frame {k} is out of range for '{path_str}' ({} frames, valid 0..={})",
                        frames.len(),
                        frames.len() - 1
                    ));
                }
                k
            }
        };
        return Ok(frames[selected_idx].clone());
    }

    // Default: Gaussian .gjf / .com format
    let mut in_route = false;
    let mut in_bohr = false;
    let mut charge_mult: Option<(i32, usize)> = None;
    let mut atoms = Vec::new();
    let mut passed_blank_after_route = false;
    let mut title_seen = false;
    let mut post_title_blank = false;

    for raw in content.lines() {
        let line = raw.trim();
        if !passed_blank_after_route {
            if line.starts_with('#') {
                in_route = true;
                let lower = line.to_ascii_lowercase();
                if lower.contains("units=bohr") || lower.contains("units(bohr)") {
                    in_bohr = true;
                }
                continue;
            }
            if in_route {
                if line.is_empty() {
                    passed_blank_after_route = true;
                } else {
                    let lower = line.to_ascii_lowercase();
                    if lower.contains("units=bohr") || lower.contains("units(bohr)") {
                        in_bohr = true;
                    }
                }
                continue;
            }
            continue;
        }

        if !title_seen {
            title_seen = true;
            if line.is_empty() {
                post_title_blank = true;
            }
            continue;
        }

        if !post_title_blank {
            if line.is_empty() {
                post_title_blank = true;
            }
            continue;
        }

        if charge_mult.is_none() {
            if line.is_empty() {
                continue;
            }
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() >= 2 {
                let c: i32 = parts[0]
                    .parse()
                    .map_err(|e| format!("Bad charge in '{line}': {e}"))?;
                let m: usize = parts[1]
                    .parse()
                    .map_err(|e| format!("Bad mult in '{line}': {e}"))?;
                charge_mult = Some((c, m));
                continue;
            }
            return Err(format!("Invalid charge and multiplicity: {line}"));
        }

        if line.is_empty() {
            if !atoms.is_empty() {
                break;
            }
            continue;
        }

        if atoms.is_empty() && line.starts_with('@') {
            continue;
        }

        atoms.push(parse_atom_line(line, in_bohr)?);
    }

    if atoms.is_empty() {
        return Err(format!("No atom coordinates parsed from '{path_str}'"));
    }
    let (charge, mult) = charge_mult.ok_or("Missing Gaussian charge/multiplicity")?;
    Ok(Molecule::new(atoms, charge, mult))
}

pub(crate) fn parse_grid_level(s: &str) -> Result<GridLevel, String> {
    match s.to_ascii_lowercase().as_str() {
        "coarse" => Ok(GridLevel::Coarse),
        "medium" => Ok(GridLevel::Medium),
        "fine" => Ok(GridLevel::Fine),
        "ultrafine" => Ok(GridLevel::UltraFine),
        other => Err(format!(
            "Unknown grid level '{other}' (expected coarse, medium, fine, or ultrafine)"
        )),
    }
}

#[cfg(test)]
mod dlpno_args_tests {
    use super::*;

    fn parse(tokens: &[&str]) -> Result<CliArgs, String> {
        let v: Vec<String> = tokens.iter().map(|s| s.to_string()).collect();
        parse_args_from(&v)
    }

    #[test]
    fn test_dlpno_flags_and_aliases() {
        let a = parse(&[
            "mol.xyz",
            "--method",
            "dlpno-ccsd(t0)",
            "--basis",
            "def2-SVP",
            "--pno-tier",
            "tight",
            "--localize",
            "boys",
        ])
        .unwrap();
        assert_eq!(a.method, Method::DlpnoCcsdT);
        assert_eq!(a.pno_tier, calchem_scf::PnoTier::Tight);
        assert_eq!(a.localize, calchem_scf::LocalizationMethod::FosterBoys);

        let b = parse(&["mol.xyz", "--method", "dlpno-mp2", "--basis", "def2-SVP"]).unwrap();
        assert_eq!(b.method, Method::DlpnoMp2);
        assert_eq!(b.pno_tier, calchem_scf::PnoTier::Normal);
        assert_eq!(b.localize, calchem_scf::LocalizationMethod::FosterBoys);
    }

    #[test]
    fn test_dlpno_rejects_invalid_combinations() {
        assert!(parse(&[
            "mol.xyz",
            "--method",
            "dlpno-ccsd(t)",
            "--basis",
            "def2-SVP",
            "--task",
            "grad"
        ])
        .is_err());
        assert!(parse(&[
            "mol.xyz",
            "--method",
            "dlpno-ccsd(t)",
            "--basis",
            "def2-SVP",
            "--solv",
            "pcm"
        ])
        .is_err());
        assert!(parse(&[
            "mol.xyz",
            "--method",
            "rhf",
            "--basis",
            "def2-SVP",
            "--pno-tier",
            "tight"
        ])
        .is_err());
    }
}
