use calchem_basis::BasisSet;
use calchem_dft::{EmpiricalCorrection, GridLevel, XcFunctional};
use calchem_model::{symbol_from_atomic_number, Atom, Molecule, ScfOptions, ScfSummary};
use calchem_opt::{GasPoint, OptOptions, Reference};
use calchem_tddft::SpinManifold;
mod checkpoint;
mod qcschema;
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Task {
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
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Method {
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
    Casscf,
    Nevpt2,
}

#[derive(Debug, Clone)]
struct CliArgs {
    input_path: String,
    task: Task,
    method: Method,
    xc: String,
    basis: String,
    basis_file: Option<String>,
    aux_basis_file: Option<String>,
    grid: String,
    rij: bool,
    df_scf: bool,
    cosx: bool,
    cosx_grid: calchem_model::CosxGridLevel,
    jfit_basis: calchem_model::JFitBasis,
    spherical: bool,
    is_r2scan3c: bool,
    lindep_thresh: f64,
    direct: Option<bool>,
    gpu: bool,
    charge_override: Option<i32>,
    mult_override: Option<usize>,
    max_iter: usize,
    conv_energy: f64,
    conv_density: f64,
    conv_energy_set: bool,
    conv_density_set: bool,
    diis_max_vecs: usize,
    solv_model: Option<String>,
    solvent: Option<String>,
    cav_radii: Option<String>,
    solv_eq: bool,
    solv_neq: bool,
    solv_clr: bool,
    dispersion: Option<String>,
    tda: bool,
    td_approx: String,
    adc2_sos: bool,
    spin: SpinManifold,
    root: Option<usize>,
    root_track: bool,
    soc: bool,
    hole_electron: bool,
    scs_mp2: bool,
    full_core: bool,
    cas_electrons: Option<usize>,
    cas_orbitals: Option<usize>,
    sa_states: usize,
    cas_active_indices: Option<Vec<usize>>,
    frag_split: Option<usize>,
    counterpoise: bool,
    threads: Option<usize>,
    freq_step: f64,
    freq_jobs: usize,
    hessian_mode: calchem_vib::HessianMode,
    checkpoint: Option<String>,
    resume: Option<String>,
    frame: Option<XyzFrameSpec>,
    optimizer: OptOptions,
    nstates: usize,
    opt_max_cycles: usize,
    json: bool,
    out_path: Option<String>,
    write_fchk: Option<String>,
    write_nto_fchk: Option<String>,
    write_g16_log: Option<String>,
    state_init: Option<String>,
    state_final: Option<String>,
    soc_json: Option<String>,
    vibronic_kind: Option<calchem_prop::vibronic::VibronicKind>,
    temp_k: f64,
    spectrum_csv: Option<String>,
    raman: bool,
    point_charges_path: Option<String>,
    point_charge_units: calchem_solv::qmmm::PointChargeUnits,
    product_path: Option<String>,
    n_images: usize,
    scan_coord: Option<String>,
    md_steps: usize,
    md_dt_fs: f64,
    md_ensemble: calchem_opt::AimdEnsemble,
    md_temp_k: f64,
    md_tau_fs: f64,
    md_seed: u64,
    traj_out: Option<String>,
    relativistic: calchem_model::RelativisticMode,
    cif_path: Option<String>,
    crystal_radius_ang: f64,
    embed_charge: calchem_solv::crystal_embed::EmbedChargeModel,
    embed_max_iter: usize,
    embed_damping: f64,
    write_pc_path: Option<String>,
    max_conformers: usize,
    ewin_kcal: f64,
    rmsd_thresh_ang: f64,
    conformers_xyz: Option<String>,
    opv_out: Option<String>,
}

fn print_usage() {
    eprintln!(
        "CalChem Native Quantum Chemistry Engine\n\
         Usage: calchem [options] <input.gjf|input.xyz>\n\n\
         Task Selection:\n\
         \t--task <energy|grad|opt|ts|freq|tddft|coupling|polar|vibronic|nmr|epr|crystal-embed|conformers|charges|opv-params> (default: energy)\n\n\
         Electronic Structure Options:\n\
         \t--method <rks|uks|rhf|uhf|rmp2|ump2|ccsd|ccsd(t)|uccsd|uccsd(t)|casscf|nevpt2> (default: rks)\n\
         \t--cas-electrons <uint>               Number of active electrons for CASSCF/SC-NEVPT2\n\
         \t--cas-orbitals <uint>                Number of active spatial orbitals for CASSCF/SC-NEVPT2\n\
         \t--sa-states <uint>                   Number of equal-weight SA-CASSCF states (default: 1)\n\
         \t--cas-active-indices <i,j,...>       0-based initial MO indices for active space\n\
         \t--scs-mp2                            Use Grimme SCS-MP2 scaling (c_OS=6/5, c_SS=1/3)\n\
         \t--frozen-core                        Freeze core orbitals in RI-MP2/RI-CCSD (default)\n\
         \t--full-core                          Correlate all core orbitals in RI-MP2/RI-CCSD/double-hybrids\n\
         \t--xc <functional>                    (default: b3lyp; supports r2scan, m06-2x, tpss, tpssh, r2scan-3c)\n\
         \t--basis <basis>                      (default: sto-3g; supports 6-31G(d,p), 6-31+G(d,p), 6-311G(d,p), 6-311+G(d,p), def2-SVP, def2-SVPD, def2-TZVP, def2-mTZVPP, cc-pVDZ, cc-pVTZ, aug-cc-pVDZ, LANL2DZ)\n\
         \t--basis-file <path>                  Load orbital basis (and optional ECP) from Gaussian .gbs or MolSSI BSE .json\n\
         \t--aux-basis-file <path>              Load auxiliary basis from Gaussian .gbs or MolSSI BSE .json\n\\
         \t--spherical                          Use pure spherical harmonic 5D/7F AO basis\n\
         \t--cartesian                          Use Cartesian 6D/10F AO basis (default)\n\
         \t--lindep <float>                     Canonical orthogonalization overlap cutoff (default: 1e-6)\n\
         \t--grid <coarse|medium|fine|ultrafine> (default: fine)\n\
         \t--rij                                Enable RI-J density fitting\n\
         \t--no-rij                             Disable RI-J density fitting\n\
         \t--df-scf | --rijk                    Enable fused DF-RHF/RI-JK (shared with RI-MP2/CCSD(T))\n\
         \t--cosx                               Enable COSX semi-numerical exchange (RIJCOSX with --rij)\n\\
         \t--rijcosx                            Shorthand for --rij --cosx (RIJCOSX)\n\
         \t--cosx-grid <coarse|medium|tight>    COSX quadrature grid level (default: medium)\n\
         \t--gpu                                Enable native CUDA GPU acceleration\n\
         \t--rel <none|x2c|sfx2c-1e>            All-electron scalar relativistic SFX2C-1e (default: none)\n\
         \t--cif <file.cif>                     Crystal structure input for --task crystal-embed\n\
         \t--crystal-radius <angstrom>          Embedding cluster radius in Angstrom (default: 20.0)\n\
         \t--embed-charge <esp|cm5|mulliken|lowdin> Charge model for crystal embedding (default: esp)\n\
         \t--max-conformers <uint>              Max conformer candidates (default: 24)\n\
         \t--ewin <kcal>                        Conformer energy window in kcal/mol (default: 6.0)\n\
         \t--rmsd-thresh <angstrom>             Heavy-atom Kabsch RMSD cutoff (default: 0.25)\n\
         \t--conformers-xyz <path>              Export conformer ensemble multi-frame XYZ\n\
         \t--direct                             Enable Direct SCF (on-the-fly ERIs)\n\
         \t--stored                             Disable Direct SCF (use stored ERIs)\n\
         \t--charge <int>                       Override net molecular charge\n\
         \t--mult <uint>                        Override spin multiplicity\n\
         \t--max-iter <uint>                    SCF iteration limit (default: 100)\n\
         \t--conv-e <float>                     Energy convergence threshold (default: 1e-8)\n\
         \t--conv-d <float>                     Density convergence threshold (default: 1e-8)\n\
         \t--diis-max-vecs <uint>               DIIS subspace size (default: 6)\n\n\
         Physical Environments & Properties:\n\
         \t--solv <pcm|iefpcm|cpcm|smd>         Implicit continuum solvation model (SCRF)\n\
         \t--solvent <name>                     Solvent name (e.g. water, chloroform)\n\
         \t--cav-radii <uff|bondi|smd>          Cavity radii set (default: uff alpha=1.10 for IEF-PCM/C-PCM, smd for SMD)\n\
         \t--solv-eq                            Use equilibrium (eps_0) instead of optical (n^2) dielectric for solvated TD-DFT\n\
         \t--solv-neq                           Use optical (n^2) non-equilibrium dielectric for solvated excited-state grad/opt\n\
         \t--solv-clr, --clr                    Enable state-specific cLR-PCM (CorrectedLR) correction for solvated TD-DFT\n\
         \t--disp <d3bj|d4>                     Grimme empirical dispersion correction (D3(BJ)/D3(0) or DFT-D4)\n\
         \t--nstates <uint>                     Excited states count for TD-DFT (default: 3)\n\
         \t--root <uint>                        1-based excited-state root for grad/opt/tddft properties (e.g. 1 for S1/T1/D1)\n\
         \t--root-track                         Enable AO-overlap-aware excited-state root tracking during --task opt\n\
         \t--soc                                Compute SOMF(1X) Spin-Orbit Coupling matrix elements (--task tddft --spin both)\n\
         \t--hole-electron                      Compute Multiwfn-compatible Hole-Electron analysis (--task tddft --root N)\n\
         \t--frag-split <uint>                  Leading atom count of Fragment A for --task coupling\n\
         \t--cp, --counterpoise                 Enable Boys-Bernardi Counterpoise ghost basis for --task coupling\n\
         \t--opt-max-cycles <uint>              Max geometry optimization steps (default: 50)\n\n\
         --aux-basis <auto-jfit|def2-jfit-f|def2-mtzvpp-j> (RI-J auxiliary basis)\n\
         --threads N  --td-mode <tda|lr>  --spin <singlet|triplet|both>\n\
         --freq-step BOHR  --freq-jobs N (concurrent displacement SCFs, default 1)\n\
         --hessian <auto|analytic|numerical> (Hessian mode for --task freq/ts, default: auto)\n\
         --max-force F  --rms-force F  --max-displacement BOHR  --rms-displacement BOHR  --max-step-bohr BOHR\n\
         --frame <first|last|N>  (select 0-based frame from multi-frame .xyz)\n\
         --max-line-searches N  --checkpoint FILE  --resume FILE\n\
         Output Formats:\n\
         \t--json                               Emit structured machine-readable JSON\n\
         \t--qcschema <input.json>              Run MolSSI QCSchema AtomicInput JSON mode\n\
         \t--out <file>                         Write output to specified file\n\
         \t--write-fchk <file>                  Export Gaussian v3 formatted checkpoint (.fchk) for Multiwfn\n\
         \t--write-nto-fchk <file>              Export Natural Transition Orbital (.fchk) for target --root\n\
         \t--write-g16-log <file>               Export Gaussian 16 compatible TD-DFT .log for Multiwfn Function 18\n\
         \t-V, --version                        Show CalChem version\n\
         \t-h, --help                           Show this help message"
    );
}

fn positive_count(s: &str, flag: &str) -> Result<usize,String> {
    s.parse::<usize>().ok().filter(|v| *v > 0).ok_or_else(||format!("{flag} needs a positive integer"))
}
fn positive_float(s: &str, flag: &str) -> Result<f64,String> {
    s.parse::<f64>().ok().filter(|v| v.is_finite() && *v > 0.0).ok_or_else(||format!("{flag} needs a positive number"))
}

fn parse_args() -> Result<CliArgs, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        print_usage();
        std::process::exit(if args.is_empty() { 2 } else { 0 });
    }
    if args.iter().any(|a| a == "-V" || a == "--version") {
        println!("calchem_cli {}", env!("CARGO_PKG_VERSION"));
        std::process::exit(0);
    }

    let mut input_path: Option<String> = None;
    let mut task = Task::Energy;
    let mut method = Method::Rks;
    let mut xc = "b3lyp".to_string();
    let mut basis = "sto-3g".to_string();
    let mut basis_file: Option<String> = None;
    let mut aux_basis_file: Option<String> = None;
    let mut grid = "fine".to_string();
    let mut jfit_basis = calchem_model::JFitBasis::Auto;
    let mut basis_set = false;
    let mut aux_basis_set = false;
    let mut disp_set = false;
    let mut rij = false;
    let mut rij_set = false;
    let mut no_rij_flag = false;
    let mut df_scf = false;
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
    let mut cas_electrons: Option<usize> = None;
    let mut cas_orbitals: Option<usize> = None;
    let mut sa_states = 1usize;
    let mut sa_states_set = false;
    let mut cas_active_indices: Option<Vec<usize>> = None;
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
                    "adc2" | "ri-adc2" | "riadc2" => { adc2_mode_requested = true; Task::Adc2 }
                    "sos-adc2" | "sosadc2" => { adc2_mode_requested = true; adc2_sos = true; Task::Adc2 }
                    "neb" | "ci-neb" | "cineb" => Task::Neb,
                    "neb-ts" | "nebts" | "neb_ts" => Task::NebTs,
                    "scan" | "pes-scan" | "pes" => Task::Scan,
                    "aimd" | "md" => Task::Aimd,
                    "epr" | "esr" => Task::Epr,
                    "crystal-embed" | "crystal_embed" | "crystal" | "mol-crystal-qmmm" => Task::CrystalEmbed,
                    "conformers" | "conformer" | "conf" => Task::Conformers,
                    "charges" | "resp" | "cm5" => Task::Charges,
                    "opv-params" | "opv_params" | "opv" => Task::OpvParams,
                    _ => return Err(format!("Unsupported task '{v}'")),
                };
            }
            "--method" => {
                let v = next_val(&mut i, "--method")?.to_ascii_lowercase();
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
                    "casscf" | "sa-casscf" | "cas" => Method::Casscf,
                    "nevpt2" | "sc-nevpt2" | "scnevpt2" => Method::Nevpt2,
                    _ => return Err(format!("Unsupported method '{v}'")),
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
                md_ensemble = calchem_opt::AimdEnsemble::from_name(&e).map_err(|er| er.to_string())?;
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
                relativistic = calchem_model::RelativisticMode::from_name(&v).map_err(|e| e.to_string())?;
            }
            "--cif" => {
                cif_path = Some(next_val(&mut i, "--cif")?);
            }
            "--crystal-radius" => {
                crystal_radius_ang = positive_float(&next_val(&mut i, "--crystal-radius")?, "--crystal-radius")?;
            }
            "--embed-charge" => {
                let v = next_val(&mut i, "--embed-charge")?;
                embed_charge = calchem_solv::crystal_embed::EmbedChargeModel::from_name(&v).map_err(|e| e.to_string())?;
            }
            "--embed-max-iter" => {
                embed_max_iter = positive_count(&next_val(&mut i, "--embed-max-iter")?, "--embed-max-iter")?;
            }
            "--embed-damping" => {
                let d = positive_float(&next_val(&mut i, "--embed-damping")?, "--embed-damping")?;
                if d > 1.0 { return Err("--embed-damping must lie in (0, 1]".into()); }
                embed_damping = d;
            }
            "--write-pc" => {
                write_pc_path = Some(next_val(&mut i, "--write-pc")?);
            }
            "--max-conformers" => {
                max_conformers = positive_count(&next_val(&mut i, "--max-conformers")?, "--max-conformers")?;
            }
            "--ewin" => {
                ewin_kcal = positive_float(&next_val(&mut i, "--ewin")?, "--ewin")?;
            }
            "--rmsd-thresh" => {
                rmsd_thresh_ang = positive_float(&next_val(&mut i, "--rmsd-thresh")?, "--rmsd-thresh")?;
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
            }
            "--no-rij" => {
                if rij_set || aux_basis_set || df_scf {
                    return Err("--no-rij cannot be combined with --rij, --df-scf/--rijk, or --aux-basis".into());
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
                charge_override = Some(v.parse::<i32>().map_err(|e| format!("Invalid --charge '{v}': {e}"))?);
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
                    return Err(format!("--diis-max-vecs must be between 2 and 64, got {cnt}"));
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
                dispersion = Some(next_val(&mut i, "--disp")?.to_ascii_lowercase());
            }
            "--td-mode" => {
                td_set = true;
                let v = next_val(&mut i, arg)?.to_ascii_lowercase();
                match v.as_str() {
                    "tda" => tda = true,
                    "lr" | "rpa" => tda = false,
                    "adc2" | "ri-adc2" | "riadc2" => { adc2_mode_requested = true; }
                    "sos-adc2" | "sosadc2" => { adc2_mode_requested = true; adc2_sos = true; }
                    _ => return Err(format!("Invalid TD mode '{v}'; expected tda, lr, rpa, adc2, or sos-adc2")),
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
            "--frozen-core" => { full_core = false; }
            "--spin" => {
                td_set = true;
                spin_set = true;
                spin = SpinManifold::from_name(&next_val(&mut i, arg)?).map_err(|e| e.to_string())?;
            }
            "--root" => {
                let v = next_val(&mut i, "--root")?;
                root = Some(positive_count(&v, "--root")?);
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
                    "analytic" | "analytical" | "cpks" | "cphf" => calchem_vib::HessianMode::Analytic,
                    "numerical" | "numeric" | "fd" => calchem_vib::HessianMode::Numerical,
                    _ => return Err(format!("Unsupported --hessian mode '{v}'; expected auto, analytic, or numerical")),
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
            "--write-fchk" => write_fchk = Some(next_val(&mut i, "--write-fchk")?),
            "--write-nto-fchk" => write_nto_fchk = Some(next_val(&mut i, "--write-nto-fchk")?),
            "--write-g16-log" => write_g16_log = Some(next_val(&mut i, "--write-g16-log")?),
            "--root-track" => root_track = true,
            "--soc" => soc = true,
            "--hole-electron" => hole_electron = true,
            "--scs-mp2" => scs_mp2 = true,
            "--full-core" => full_core = true,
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
            "--frag-split" => frag_split = Some(positive_count(&next_val(&mut i, "--frag-split")?, "--frag-split")?),
            "--cp" | "--counterpoise" => counterpoise = true,
            "--state-init" => state_init = Some(next_val(&mut i, "--state-init")?),
            "--state-final" => state_final = Some(next_val(&mut i, "--state-final")?),
            "--soc-json" => soc_json = Some(next_val(&mut i, "--soc-json")?),
            "--vibronic-kind" => {
                let v = next_val(&mut i, "--vibronic-kind")?.to_ascii_lowercase();
                vibronic_kind = Some(match v.as_str() {
                    "absorption" | "abs" => calchem_prop::vibronic::VibronicKind::Absorption,
                    "fluorescence" | "fl" | "em" | "emission" => calchem_prop::vibronic::VibronicKind::Fluorescence,
                    "phosphorescence" | "ph" | "phos" => calchem_prop::vibronic::VibronicKind::Phosphorescence,
                    _ => return Err(format!("Unsupported --vibronic-kind '{v}'")),
                });
            }
            "--temp" => { let v = next_val(&mut i, "--temp")?; temp_k = positive_float(&v, "--temp")?; }
            "--spectrum-csv" => spectrum_csv = Some(next_val(&mut i, "--spectrum-csv")?),
            "--raman" => raman = true,
            "--opv-out" => opv_out = Some(next_val(&mut i, "--opv-out")?),
            s if s.starts_with('-') => return Err(format!("Unknown option flag '{s}'")),
            pos => {
                if input_path.is_some() {
                    return Err(format!("Unexpected extra positional argument '{pos}'"));
                }
                input_path = Some(pos.to_string());
            }
        }
        i += 1;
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
        return Err("--cosx cannot be combined with --stored; use --rij --cosx or --direct --cosx".into());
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
        return Err("--solv-clr currently supports closed-shell restricted references (rhf/rks) only".into());
    }
    if cav_radii.is_some() && solv_model.is_none() {
        return Err("--cav-radii requires --solv".into());
    }
    if solv_model.as_deref() == Some("smd")
        && cav_radii.as_deref().is_some_and(|r| r != "smd")
    {
        return Err("--solv smd requires SMD intrinsic radii (--cav-radii smd)".into());
    }
    if let Some(r) = root {
        if !matches!(task, Task::Gradient | Task::Opt | Task::TdDft) {
            return Err("--root is only supported with --task grad, --task opt, or --task tddft".into());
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
        if nstates_set && r > nstates {
            return Err(format!(
                "--root {r} cannot exceed --nstates {nstates}"
            ));
        }
        if !nstates_set && r > nstates {
            nstates = r + 2;
        }
    }
    if root_track && (task != Task::Opt || root.is_none()) {
        return Err("--root-track requires --task opt with --root".into());
    }
    if soc && task != Task::TdDft {
        return Err("--soc requires --task tddft".into());
    }
    if soc && matches!(method, Method::Uhf | Method::Uks) {
        return Err("--soc currently requires a closed-shell restricted reference (rhf/rks)".into());
    }
    if soc && !spin_set {
        spin = SpinManifold::Both;
    } else if soc && spin != SpinManifold::Both {
        return Err("--soc requires --spin both (singlet and triplet manifolds)".into());
    }
    if (write_nto_fchk.is_some() || write_g16_log.is_some() || hole_electron) && task != Task::TdDft {
        return Err("--write-nto-fchk/--write-g16-log/--hole-electron require --task tddft".into());
    }
    if (write_nto_fchk.is_some() || hole_electron) && root.is_none() {
        root = Some(1);
    }
    if task == Task::Coupling && frag_split.is_none() {
        return Err("--task coupling requires --frag-split <N>".into());
    }
    if matches!(task, Task::Coupling | Task::OpvParams) && matches!(method, Method::Uhf | Method::Uks) {
        return Err("--task coupling/opv-params require a closed-shell restricted neutral reference (rhf/rks)".into());
    }
    if (frag_split.is_some() || counterpoise) && !matches!(task, Task::Coupling | Task::OpvParams) {
        return Err("--frag-split/--cp require --task coupling or --task opv-params".into());
    }
    if solv_eq && task != Task::TdDft && root.is_none() {
        return Err("--solv-eq is only supported with --task tddft or excited-state --root grad/opt".into());
    }
    if solv_neq && root.is_none() {
        return Err("--solv-neq is only supported with excited-state --root grad/opt".into());
    }
    if write_fchk.is_some() && task == Task::Freq {
        return Err("--write-fchk is supported for energy, grad, opt, and tddft tasks".into());
    }
    if matches!(method, Method::Rhf | Method::Uhf) && (xc_set || grid_set) {
        return Err("--xc/--grid cannot be used with Hartree-Fock methods (rhf/uhf)".into());
    }
    if adc2_mode_requested {
        if matches!(task, Task::Gradient | Task::Opt | Task::Ts | Task::Freq) {
            return Err("Analytic gradients/opt/freq are not supported for RI-ADC(2)/SOS-ADC(2)".into());
        }
        if task == Task::TdDft {
            task = Task::Adc2;
        }
        if matches!(method, Method::Uhf | Method::Uks | Method::Ump2) {
            return Err("RI-ADC(2)/SOS-ADC(2) currently supports closed-shell singlet RHF references only (open-shell uhf/uks/ump2 rejected)".into());
        }
        method = Method::Rhf;
    }
    if td_approx_set && td_approx == "ris" {
        if task != Task::TdDft {
            return Err("--td-approx ris requires --task tddft".into());
        }
        if matches!(method, Method::Uhf | Method::Uks | Method::Ump2) {
            return Err("--td-approx ris currently supports closed-shell singlet references (rhf/rks) only".into());
        }
    }
    if task != Task::TdDft && task != Task::Adc2 && td_set && root.is_none() {
        return Err("--td-mode/--spin/--nstates require --task tddft (or --root with --task grad/opt)".into());
    }
    if task == Task::TdDft && spin_set && matches!(method, Method::Uhf | Method::Uks) {
        return Err("--spin (singlet/triplet/both) is only valid for closed-shell rhf/rks TD-DFT; unrestricted uhf/uks TD-DFT solves the full spin-orbital manifold automatically".into());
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
    if !matches!(task, Task::Opt | Task::Ts | Task::Neb | Task::NebTs | Task::Scan) && opt_set {
        return Err("Optimization flags (--opt-max-cycles, --max-force, ...) require --task opt, ts, neb, neb-ts, or scan".into());
    }
    if task == Task::Ts && solv_model.is_some() {
        return Err("--task ts currently supports gas-phase P-RFO only; verify solvated frequencies via --task freq --solv ...".into());
    }
    if task == Task::Ts && (disp_set || xc.trim().eq_ignore_ascii_case("r2scan-3c")) {
        return Err("--task ts does not currently wire empirical dispersion/gCP terms into P-RFO; do not silently drop them".into());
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
            return Err("--xc r2scan-3c is pure meta-GGA RI-J without COSX; --cosx/--rijcosx is not allowed".into());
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
            return Err("--task vibronic requires --state-init <json> and --state-final <json>".into());
        }
    } else if state_init.is_some() || state_final.is_some() || soc_json.is_some() || vibronic_kind.is_some() || spectrum_csv.is_some() {
        return Err("--state-init/--state-final/--soc-json/--vibronic-kind/--spectrum-csv require --task vibronic".into());
    }
    let is_cas_cli = matches!(method, Method::Casscf | Method::Nevpt2);
    if !is_cas_cli && (cas_electrons.is_some() || cas_orbitals.is_some() || sa_states_set || cas_active_indices.is_some()) {
        return Err("--cas-electrons/--cas-orbitals/--sa-states/--cas-active-indices require --method casscf or --method nevpt2".into());
    }
    if is_cas_cli {
        if cas_electrons.is_none() || cas_orbitals.is_none() {
            return Err("--method casscf/nevpt2 requires both --cas-electrons <ne> and --cas-orbitals <no>".into());
        }
        if task != Task::Energy {
            return Err(format!(
                "Method '{:?}' currently supports single-point energy (--task energy) only; analytic gradients, optimization, frequencies, and TD-DFT are not yet implemented",
                method
            ));
        }
        if solv_model.is_some() {
            return Err("CASSCF / SC-NEVPT2 does not currently support implicit solvation (--solv)".into());
        }
        if let Some(ref idxs) = cas_active_indices {
            if idxs.len() != cas_orbitals.unwrap() {
                return Err(format!(
                    "--cas-active-indices length ({}) must equal --cas-orbitals ({})",
                    idxs.len(),
                    cas_orbitals.unwrap()
                ));
            }
        }
    }
    if task == Task::CrystalEmbed && cif_path.is_none() {
        return Err("--task crystal-embed requires --cif <file.cif>".into());
    }
    if relativistic.is_x2c() && matches!(task, Task::Gradient | Task::Opt | Task::Ts | Task::Freq | Task::Neb | Task::NebTs | Task::Scan | Task::Aimd | Task::Conformers) {
        return Err(format!("--rel x2c (SFX2C-1e) currently supports single-point and property tasks (energy, tddft, nmr, epr, polar, coupling, crystal-embed, mp2, ccsd(t), casscf, nevpt2); analytic nuclear gradients for SFX2C-1e are not yet implemented (got --task {:?})", task));
    }
    let input_path = if matches!(task, Task::Vibronic | Task::CrystalEmbed) { input_path.unwrap_or_else(|| cif_path.clone().unwrap_or_default()) } else { input_path.ok_or_else(|| "Missing input .gjf/.xyz file path".to_string())? };
    Ok(CliArgs {
        input_path,
        task,
        method,
        xc,
        basis,
        basis_file,
        aux_basis_file,
        grid,
        rij, df_scf, cosx, cosx_grid, jfit_basis, spherical, is_r2scan3c, lindep_thresh,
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
        tda, td_approx, adc2_sos, spin, root, root_track, soc, hole_electron, scs_mp2, full_core, cas_electrons, cas_orbitals, sa_states, cas_active_indices, frag_split, counterpoise, threads, freq_step, freq_jobs, hessian_mode, optimizer, checkpoint, resume, frame,
        nstates,
        opt_max_cycles,
        json,
        out_path,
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
    let x: f64 = parts[1].parse().map_err(|e| format!("Bad x in '{line}': {e}"))?;
    let y: f64 = parts[2].parse().map_err(|e| format!("Bad y in '{line}': {e}"))?;
    let z: f64 = parts[3].parse().map_err(|e| format!("Bad z in '{line}': {e}"))?;
    if in_bohr {
        Atom::from_bohr(&sym, [x, y, z]).map_err(|e| e.to_string())
    } else {
        Atom::from_angstrom(&sym, [x, y, z]).map_err(|e| e.to_string())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum XyzFrameSpec {
    First,
    Last,
    Index(usize),
}

fn parse_frame_spec(raw: &str) -> Result<XyzFrameSpec, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "first" => Ok(XyzFrameSpec::First),
        "last" => Ok(XyzFrameSpec::Last),
        other => other
            .parse::<usize>()
            .map(XyzFrameSpec::Index)
            .map_err(|_| format!("Invalid --frame value '{raw}'; expected first, last, or 0-based index")),
    }
}

fn strip_utf8_bom(s: &str) -> &str {
    s.strip_prefix('\u{feff}').unwrap_or(s)
}

fn parse_xyz_frames(content: &str) -> Result<Vec<Molecule>, String> {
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

fn load_molecule(path_str: &str) -> Result<Molecule, String> {
    load_molecule_with_frame(path_str, None)
}

fn load_molecule_with_frame(path_str: &str, frame: Option<XyzFrameSpec>) -> Result<Molecule, String> {
    let p = Path::new(path_str);
    if !p.exists() {
        return Err(format!("Input file not found: {path_str}"));
    }
    let raw = std::fs::read_to_string(p).map_err(|e| format!("Failed to read '{path_str}': {e}"))?;
    let content = strip_utf8_bom(&raw);
    let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();

    if ext == "json" {
        let val: serde_json::Value = serde_json::from_str(content)
            .map_err(|e| format!("Failed to parse JSON input '{path_str}': {e}"))?;
        let schema = val.get("schema").and_then(|v| v.as_str()).unwrap_or("");
        if schema != "opv.molecule.v1" {
            return Err(format!(
                "Unsupported JSON input schema '{schema}' in '{path_str}' (expected 'opv.molecule.v1')"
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
                    .ok_or_else(|| format!("opv.molecule.v1 atom #{idx} missing 'xyz_angstrom'"))?;
                if xyz.len() != 3 {
                    return Err(format!("opv.molecule.v1 atom #{idx} coordinates must have length 3"));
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
                frames.into_iter().next().ok_or("Empty inline geometry_xyz in opv.molecule.v1")?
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
                frames.into_iter().next().ok_or("Empty geometry_xyz file in opv.molecule.v1")?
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
                let c: i32 = parts[0].parse().map_err(|e| format!("Bad charge in '{line}': {e}"))?;
                let m: usize = parts[1].parse().map_err(|e| format!("Bad mult in '{line}': {e}"))?;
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

fn parse_grid_level(s: &str) -> Result<GridLevel, String> {
    match s.to_ascii_lowercase().as_str() {
        "coarse" => Ok(GridLevel::Coarse),
        "medium" => Ok(GridLevel::Medium),
        "fine" => Ok(GridLevel::Fine),
        "ultrafine" => Ok(GridLevel::UltraFine),
        other => Err(format!("Unknown grid level '{other}'")),
    }
}

#[derive(Serialize)]
struct UnitsJson {
    energy: &'static str,
    coordinates: &'static str,
    gradient: &'static str,
    frequencies: &'static str,
    excitation_energy: &'static str,
    solvation_energy: &'static str,
}

#[derive(Serialize)]
struct JsonReport {
    status: &'static str,
    file: String,
    task: Task,
    method: Method,
    xc: String,
    basis: String,
    n_atoms: usize,
    n_ao: usize,
    n_mo: usize,
    lindep_dropped_modes: usize,
    threads: usize,
    initial_geometry_sha256: String,
    final_geometry_sha256: String,
    units: UnitsJson,
    timing_sec: TimingBreakdown,
    converged: bool,
    scf_iterations: usize,
    grid: Option<GridLevel>,
    direct_scf: bool,
    density_fitting: bool,
    cosx: bool,
    cosx_grid: &'static str,
    gpu_requested: bool,
    gpu_kernel_invocations: usize,
    gpu_fallback_invocations: usize,
    scf: ScfSummary,
    task_settings: serde_json::Value,
    energy_hartree: f64,
    electronic_energy_hartree: f64,
    nuclear_repulsion_hartree: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    dispersion_energy_hartree: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    gcp_energy_hartree: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    gradient_atomic_units: Option<Vec<[f64; 3]>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_gradient_atomic_units: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rms_gradient_atomic_units: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    optimized_atoms: Option<Vec<OptimizedAtomJson>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    solvation_energy_kcal_mol: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    frequencies_cm1: Option<Vec<f64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    ir_intensities_km_mol: Option<Vec<f64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    zero_point_energy_hartree: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    gibbs_free_energy_hartree: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    excited_states: Option<Vec<ExcitedStateJson>>,
}

#[derive(Serialize)]
struct TimingBreakdown {
    parse_sec: f64,
    basis_sec: f64,
    grid_sec: f64,
    scf_sec: f64,
    post_scf_sec: f64,
    total_wall_sec: f64,
}

#[derive(Serialize)]
struct OptimizedAtomJson {
    symbol: String,
    x_angstrom: f64,
    y_angstrom: f64,
    z_angstrom: f64,
}

#[derive(Serialize)]
struct ExcitedStateJson {
    label: String,
    residual_norm_hartree: Option<f64>,
    multiplicity: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    s_squared: Option<f64>,
    dominant_transitions: Vec<calchem_tddft::OrbitalTransition>,
    state: usize,
    energy_ev: f64,
    wavelength_nm: f64,
    oscillator_strength: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    velocity_transition_dipole_au: Option<[f64; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    magnetic_transition_dipole_au: Option<[f64; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rotatory_strength_len_cgs: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rotatory_strength_vel_cgs: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    doubles_weight_percent: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cis_energy_ev: Option<f64>,
}

impl From<&calchem_tddft::ExcitedState> for ExcitedStateJson {
    fn from(state: &calchem_tddft::ExcitedState) -> Self {
        Self {
            state: state.state_index,
            label: state.label.clone(),
            residual_norm_hartree: state.residual_norm_hartree,
            multiplicity: state.multiplicity,
            s_squared: state.s_squared,
            dominant_transitions: state.dominant_transitions.clone(),
            energy_ev: state.excitation_energy_ev,
            wavelength_nm: state.wavelength_nm,
            oscillator_strength: state.oscillator_strength,
            velocity_transition_dipole_au: state.velocity_transition_dipole_au,
            magnetic_transition_dipole_au: state.magnetic_transition_dipole_au,
            rotatory_strength_len_cgs: state.rotatory_strength_len_cgs,
            rotatory_strength_vel_cgs: state.rotatory_strength_vel_cgs,
            doubles_weight_percent: None,
            cis_energy_ev: None,
        }
    }
}

impl From<&calchem_tddft::Adc2State> for ExcitedStateJson {
    fn from(state: &calchem_tddft::Adc2State) -> Self {
        Self {
            state: state.state_index,
            label: state.label.clone(),
            residual_norm_hartree: Some(state.residual_norm_hartree),
            multiplicity: state.multiplicity,
            s_squared: None,
            dominant_transitions: state.dominant_transitions.clone(),
            energy_ev: state.excitation_energy_ev,
            wavelength_nm: state.wavelength_nm,
            oscillator_strength: state.oscillator_strength,
            velocity_transition_dipole_au: None,
            magnetic_transition_dipole_au: None,
            rotatory_strength_len_cgs: None,
            rotatory_strength_vel_cgs: None,
            doubles_weight_percent: Some(state.doubles_weight_percent),
            cis_energy_ev: Some(state.cis_energy_ev),
        }
    }
}

fn emit_output(report: &JsonReport, as_json: bool, out_file: Option<&str>) -> Result<(), String> {
    let out_str = if as_json {
        serde_json::to_string_pretty(report).map_err(|e| format!("JSON serialization error: {e}"))?
    } else {
        let mut s = String::new();
        s.push_str("\n======================================================================\n");
        s.push_str("                       CALCHEM QUANTUM RESULTS                        \n");
        s.push_str("======================================================================\n");
        s.push_str(&format!("Final Electronic Energy    : {:.12} Hartree\n", report.electronic_energy_hartree));
        s.push_str(&format!("Nuclear Repulsion Energy   : {:.12} Hartree\n", report.nuclear_repulsion_hartree));
        if let Some(edisp) = report.dispersion_energy_hartree {
            s.push_str(&format!("Empirical Dispersion       : {:.12} Hartree\n", edisp));
        }
        if let Some(egcp) = report.gcp_energy_hartree {
            s.push_str(&format!("Geometric Counterpoise gCP : {:.12} Hartree\n", egcp));
        }
        if let Some(esolv) = report.solvation_energy_kcal_mol {
            s.push_str(&format!("Solvation Free Energy      : {:.4} kcal/mol\n", esolv));
        }
        s.push_str(&format!("TOTAL MOLECULAR ENERGY     : {:.12} Hartree\n", report.energy_hartree));
        s.push_str(&format!("SCF Convergence Status     : {} ({} iterations)\n", if report.converged { "CONVERGED" } else { "NOT CONVERGED" }, report.scf_iterations));

        if let (Some(max_g), Some(rms_g)) = (report.max_gradient_atomic_units, report.rms_gradient_atomic_units) {
            s.push_str("\n----------------------------------------------------------------------\n");
            s.push_str(&format!("Max Force: {:.6e} Eh/Bohr | RMS Force: {:.6e} Eh/Bohr\n", max_g, rms_g));
        }

        if let Some(ref states) = report.excited_states {
            s.push_str("\n----------------------------------------------------------------------\n");
            s.push_str("                     TD-DFT EXCITED STATE SPECTRUM                   \n");
            s.push_str("----------------------------------------------------------------------\n");
            let has_s2 = states.iter().any(|st| st.s_squared.is_some());
            if has_s2 {
                s.push_str(" State     Energy (eV)     Wavelength (nm)     Oscillator Strength (f)    <S^2>\n");
                for st in states {
                    let s2_str = st.s_squared.map_or_else(|| "   -  ".to_string(), |v| format!("{v:.4}"));
                    s.push_str(&format!(
                        "  {:>3}       {:.4}           {:.2}                 {:.6}              {}\n",
                        st.label, st.energy_ev, st.wavelength_nm, st.oscillator_strength, s2_str
                    ));
                }
            } else {
                s.push_str(" State     Energy (eV)     Wavelength (nm)     Oscillator Strength (f)\n");
                for st in states {
                    s.push_str(&format!("  {:>3}       {:.4}           {:.2}                 {:.6}\n", st.label, st.energy_ev, st.wavelength_nm, st.oscillator_strength));
                }
            }
        }

        if let Some(ref freqs) = report.frequencies_cm1 {
            s.push_str("\n----------------------------------------------------------------------\n");
            s.push_str("                     HARMONIC VIBRATIONAL FREQUENCIES                 \n");
            s.push_str("----------------------------------------------------------------------\n");
            for (i, f) in freqs.iter().enumerate() {
                if let Some(ir) = report.ir_intensities_km_mol.as_ref().and_then(|v| v.get(i)) {
                    s.push_str(&format!(" Mode {:03}: {:10.2} cm^-1  (IR: {:8.3} km/mol)\n", i + 1, f, ir));
                } else {
                    s.push_str(&format!(" Mode {:03}: {:10.2} cm^-1\n", i + 1, f));
                }
            }
            if let Some(zpe) = report.zero_point_energy_hartree {
                s.push_str(&format!("\nZero-Point Energy (ZPE)    : {:.6} Hartree\n", zpe));
            }
            if let Some(g) = report.gibbs_free_energy_hartree {
                s.push_str(&format!("Gibbs Free Energy G(298K)  : {:.6} Hartree\n", g));
            }
        }

        s.push_str("======================================================================\n");
        s.push_str(&format!("Total Wall-Clock Runtime   : {:.4} seconds\n", report.timing_sec.total_wall_sec));
        s.push_str("======================================================================\n");
        s
    };

    println!("{out_str}");
    if let Some(path) = out_file {
        let p = Path::new(path);
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("Failed to create output directory: {e}"))?;
            }
        }
        let tmp = p.with_file_name(format!(
            "{}.{}.tmp",
            p.file_name().unwrap_or_default().to_string_lossy(),
            std::process::id()
        ));
        std::fs::write(&tmp, out_str)
            .map_err(|e| format!("Failed to write temp output '{path}': {e}"))?;
        std::fs::rename(&tmp, p)
            .map_err(|e| format!("Failed to atomically move output to '{path}': {e}"))?;
    }
    Ok(())
}

fn build_solvation_options(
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

enum OwnedFchkWfn {
    Restricted(calchem_model::ScfWavefunction),
    Unrestricted(calchem_model::UhfWavefunction),
}

fn run_vibronic(cli: &CliArgs) -> Result<(), String> {
    let init_path = cli.state_init.as_deref().ok_or_else(|| "Missing --state-init".to_string())?;
    let final_path = cli.state_final.as_deref().ok_or_else(|| "Missing --state-final".to_string())?;
    let init_str = std::fs::read_to_string(init_path).map_err(|e| format!("Failed to read --state-init '{init_path}': {e}"))?;
    let final_str = std::fs::read_to_string(final_path).map_err(|e| format!("Failed to read --state-final '{final_path}': {e}"))?;
    let initial: calchem_prop::vibronic::HarmonicState = serde_json::from_str(strip_utf8_bom(&init_str)).map_err(|e| format!("Failed to parse --state-init '{init_path}': {e}"))?;
    let final_state: calchem_prop::vibronic::HarmonicState = serde_json::from_str(strip_utf8_bom(&final_str)).map_err(|e| format!("Failed to parse --state-final '{final_path}': {e}"))?;
    let soc_cm1 = if let Some(ref sp) = cli.soc_json {
        let s = std::fs::read_to_string(sp).map_err(|e| format!("Failed to read --soc-json '{sp}': {e}"))?;
        let val: serde_json::Value = serde_json::from_str(strip_utf8_bom(&s)).map_err(|e| format!("Failed to parse --soc-json '{sp}': {e}"))?;
        if let Some(x) = val.as_f64() { Some(x) } else {
            val.get("soc_cm1").or_else(|| val.get("soc")).and_then(|v| v.as_f64()).map(Some)
                .ok_or_else(|| "Missing numeric 'soc_cm1' or 'soc' in --soc-json".to_string())?
        }
    } else { None };
    let kind = cli.vibronic_kind.unwrap_or(calchem_prop::vibronic::VibronicKind::Fluorescence);
    let vopts = calchem_prop::vibronic::VibronicOptions { kind, temperature_k: cli.temp_k, soc_cm1, ..Default::default() };
    let res = calchem_prop::vibronic::compute_vibronic_spectrum(&initial, &final_state, &vopts);
    if let Some(ref csv_path) = cli.spectrum_csv {
        let mut csv = String::from("energy_ev,wavelength_nm,intensity\n");
        for (&e_ev, &inten) in res.energies_ev.iter().zip(res.intensities.iter()) {
            let wl = if e_ev > 1e-9 { 1_239.841_984 / e_ev } else { 0.0 };
            csv.push_str(&format!("{e_ev:.8},{wl:.4},{inten:.10e}\n"));
        }
        std::fs::write(csv_path, csv).map_err(|e| format!("Failed to write --spectrum-csv '{csv_path}': {e}"))?;
    }
    if cli.json || cli.out_path.is_some() {
        let payload = serde_json::json!({
            "status": "converged", "task": "vibronic", "kind": res.kind, "temperature_k": res.temperature_k,
            "adiabatic_energy_ev": res.adiabatic_energy_ev, "zpe_initial_ev": res.zpe_initial_ev, "zpe_final_ev": res.zpe_final_ev,
            "e00_ev": res.e00_ev, "e00_cm1": res.e00_cm1, "e00_nm": res.e00_nm,
            "peak_energy_ev": res.peak_energy_ev, "peak_nm": res.peak_nm,
            "radiative_rate_s1": res.radiative_rate_s1, "radiative_lifetime_ns": res.radiative_lifetime_ns,
            "isc_rate_s1": res.isc_rate_s1, "risc_rate_s1": res.risc_rate_s1,
            "fc_sum_rule_integral": res.duschinsky.fc_sum_rule_integral,
            "reorganization_energy_ev": res.duschinsky.reorganization_energy_ev,
            "huang_rhys": res.duschinsky.huang_rhys,
            "energies_ev": res.energies_ev, "intensities": res.intensities, "spectrum_csv": cli.spectrum_csv,
        });
        let text = serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?;
        if let Some(ref out) = cli.out_path { std::fs::write(out, format!("{text}\n")).map_err(|e| format!("Failed to write '{out}': {e}"))?; }
        if cli.json { println!("{text}"); }
    } else {
        println!("Vibronic ({:?}) T={:.2} K | E_00={:.6} eV ({:.2} nm) | Peak={:.6} eV ({:.2} nm) | SumRule={:.8}", res.kind, res.temperature_k, res.e00_ev, res.e00_nm, res.peak_energy_ev, res.peak_nm, res.duschinsky.fc_sum_rule_integral);
        if let (Some(kr), Some(tau_ns)) = (res.radiative_rate_s1, res.radiative_lifetime_ns) { println!("k_r = {kr:.4e} s^-1 | tau_r = {tau_ns:.4} ns"); }
        if let (Some(k_isc), Some(k_risc)) = (res.isc_rate_s1, res.risc_rate_s1) { println!("k_ISC = {k_isc:.4e} s^-1 | k_RISC = {k_risc:.4e} s^-1"); }
    }
    Ok(())
}

fn run() -> Result<(), String> {
    let cli = parse_args()?;
    if cli.out_path.as_deref().is_some_and(|out| Path::new(out) == Path::new(&cli.input_path)) {
        return Err("--out path must be separate from input file".into());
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
            Task::Opt | Task::Energy | Task::Gradient | Task::TdDft | Task::Adc2 | Task::Polar | Task::Nmr
        )
    {
        return Err("--resume requires --task opt, energy, grad, tddft, polar, or nmr".into());
    }
    if cli.checkpoint.is_some()
        && !matches!(
            cli.task,
            Task::Opt | Task::Freq | Task::Energy | Task::Gradient | Task::TdDft | Task::Adc2 | Task::Polar | Task::Nmr
        )
    {
        return Err("--checkpoint requires --task opt, freq, energy, grad, tddft, polar, or nmr".into());
    }
    if let Some(n) = cli.threads {
        rayon::ThreadPoolBuilder::new().num_threads(n).build_global().map_err(|e| e.to_string())?;
    }
    if cli.task == Task::Vibronic { return run_vibronic(&cli); }
    if cli.task == Task::CrystalEmbed { return run_crystal_embed_cli(&cli); }
    let t_total_start = Instant::now();

    let t0 = Instant::now();
    let mut mol = load_molecule_with_frame(&cli.input_path, cli.frame)?;
    if let Some(c) = cli.charge_override {
        mol.charge = c;
    }
    if let Some(m) = cli.mult_override {
        mol.multiplicity = m;
    }
    let initial_geom_hash = checkpoint::geometry_sha256(&mol);
    let mut final_geom_hash = initial_geom_hash.clone();
    let t_parse = t0.elapsed();

    let point_charges: Vec<calchem_model::PointCharge> = if let Some(ref pc_path) = cli.point_charges_path {
        let pcs = calchem_solv::qmmm::load_point_charges(Path::new(pc_path), cli.point_charge_units)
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
        let (bs, _prefers_sph) = BasisSet::from_external_file(Path::new(bf), &mol)
            .map_err(|e| e.to_string())?;
        bs
    } else {
        BasisSet::from_name(&cli.basis, &mol).map_err(|e| e.to_string())?
    };
    let custom_aux = if let Some(ref af) = cli.aux_basis_file {
        Some(
            calchem_int::density_fitting::AuxiliaryBasisSet::from_external_file(Path::new(af), &mol)
                .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };
    let t_basis = t1.elapsed();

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
        cosx_grid: cli.cosx_grid,
        lindep_thresh: cli.lindep_thresh,
        relativistic: cli.relativistic,
    };

    let threads = rayon::current_num_threads();
    eprintln!(
        "CalChem | task={:?} file={} atoms={} charge={} mult={} method={:?} xc={} basis={} n_ao={} n_shells={} threads={}",
        cli.task,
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
        let ne = cli.cas_electrons.unwrap();
        let no = cli.cas_orbitals.unwrap();
        calchem_scf::validate_cas_spin(ne, no, mol.multiplicity)
            .map_err(|e| e.to_string())?;
        let (na_e, nb_e) = basis.validate_uhf_valence(&mol).map_err(|e| e.to_string())?;
        let n_tot_e = na_e + nb_e;
        if n_tot_e < ne || (n_tot_e - ne) % 2 != 0 {
            return Err(format!(
                "Invalid active space CAS({ne},{no}) for molecule with {n_tot_e} electrons (difference must be even and non-negative)"
            ));
        }
    }
    let reference = match cli.method {
        Method::Rhf | Method::Rmp2 | Method::Rccsd | Method::RccsdT => Reference::Rhf,
        Method::Uhf | Method::Ump2 | Method::Uccsd | Method::UccsdT => Reference::Uhf,
        Method::Casscf | Method::Nevpt2 => {
            if mol.multiplicity == 1 { Reference::Rhf } else { Reference::Uhf }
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
    let is_dh = is_dft && xc.is_double_hybrid();
    if is_ccsd && cli.task != Task::Energy {
        return Err(format!(
            "Method '{:?}' currently supports single-point energy (--task energy) only; analytic CCSD/CCSD(T) gradients, optimization, frequencies, and TD-DFT are not yet implemented",
            cli.method
        ));
    }
    if is_ccsd && cli.solv_model.is_some() {
        return Err("RI-CCSD / RI-CCSD(T) does not currently support implicit solvation (--solv)".into());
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
            if is_mp2 { "ri-mp2" } else { xc.canonical_name() },
            xc.canonical_name()
        ));
    }
    if (is_mp2 || is_dh) && cli.solv_model.is_some() {
        return Err("RI-MP2 and double-hybrid DFT do not currently support implicit solvation (--solv)".into());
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
        return Err("wB97X-D already includes built-in D2 dispersion; do not combine with --disp".into());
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
    if cli.root.is_some() && mol.multiplicity != 1 && !matches!(cli.method, Method::Uhf | Method::Uks) {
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
        Task::Gradient if cli.root.is_some() && solv.is_some() => {
            let root = cli.root.expect("root checked");
            let (Some(model), Some((name, solvent))) = (solv, resolved_solvent) else {
                unreachable!("solv.is_some() guarantees resolved_solvent");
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
                        if a > max_g { max_g = a; }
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
        Task::Gradient if cli.root.is_some() => {
            let root = cli.root.expect("root checked");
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
                    extra_gpu_kernels += td_res.gpu_kernel_invocations + g_res.gpu_kernel_invocations;
                    extra_gpu_fallbacks += td_res.gpu_fallback_invocations + g_res.gpu_fallback_invocations;
                    let mut max_g: f64 = 0.0;
                    let mut sum_g2: f64 = 0.0;
                    for atom_g in &g {
                        for &comp in atom_g {
                            let a = comp.abs();
                            if a > max_g { max_g = a; }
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
                    excited_states_out = Some(
                        td_res.states.iter().map(ExcitedStateJson::from).collect(),
                    );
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
                    extra_gpu_kernels += td_res.gpu_kernel_invocations + g_res.gpu_kernel_invocations;
                    extra_gpu_fallbacks += td_res.gpu_fallback_invocations + g_res.gpu_fallback_invocations;
                    let mut max_g: f64 = 0.0;
                    let mut sum_g2: f64 = 0.0;
                    for atom_g in &g {
                        for &comp in atom_g {
                            let a = comp.abs();
                            if a > max_g { max_g = a; }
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
                    excited_states_out = Some(
                        td_res.states.iter().map(ExcitedStateJson::from).collect(),
                    );
                }
            }
        }
        Task::Energy | Task::Gradient if solv.is_some() => {
            let (Some(model), Some((name, solvent))) = (solv, resolved_solvent) else {
                unreachable!("solv.is_some() guarantees resolved_solvent");
            };
            let method_str = match cli.method {
                Method::Rhf | Method::Rmp2 | Method::Rccsd | Method::RccsdT => "rhf",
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
            if cli.task == Task::Gradient {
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
                let (_e_tot, g) = calchem_opt::scf_energy_gradient_with_options(&mol, &basis, &opt_opts)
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
                unreachable!("solv.is_some() guarantees resolved_solvent");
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
                excited_states_out = Some(res.tddft.states.iter().map(ExcitedStateJson::from).collect());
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
                let target_mult = if cli.spin == SpinManifold::Triplet { 3 } else { 1 };
                let target_state = res.tddft.states.iter()
                    .find(|st| st.multiplicity == target_mult && st.manifold_index == target_root)
                    .or_else(|| res.tddft.states.get(target_root.saturating_sub(1)));
                let xc_grid_ref = match (is_dft.then_some(xc), grid_opt.as_ref()) {
                    (Some(f), Some(g)) => Some((f, g)),
                    _ => None,
                };
                if cli.solv_clr {
                    let clr_opts = calchem_grad::TddftGradOptions {
                        root: target_root,
                        manifold: if target_mult == 3 { SpinManifold::Triplet } else { SpinManifold::Singlet },
                        z_tol: 1e-9,
                        z_max_iter: 120,
                        use_gpu: opts.use_gpu,
                        solvation: None,
                    };
                    let clr = calchem_grad::compute_clr_pcm_correction(
                        &mol, &basis, &res.tddft, xc_grid_ref, &solv_opts, response_mode, &clr_opts, Some(&engines),
                    ).map_err(|e| e.to_string())?;
                    if cli.write_fchk.is_some() {
                        fchk_ci_total_density = Some(clr.relaxed_density_total.data.clone());
                    }
                    if let Some(obj) = settings.as_object_mut() {
                        obj.insert("clr_pcm".into(), serde_json::json!({
                            "root": clr.root,
                            "state_label": clr.state_label,
                            "excitation_energy_gs_field_ev": clr.excitation_energy_gs_field_hartree * calchem_tddft::HARTREE_TO_EV,
                            "clr_correction_ev": clr.clr_correction_hartree * calchem_tddft::HARTREE_TO_EV,
                            "excitation_energy_clr_ev": clr.excitation_energy_clr_hartree * calchem_tddft::HARTREE_TO_EV,
                            "total_energy_clr_hartree": clr.total_energy_clr_hartree + corr_tot,
                            "response_epsilon": clr.response_epsilon,
                            "z_iterations": clr.z_iterations,
                            "z_residual_inf": clr.z_residual_inf,
                        }));
                    }
                } else if cli.write_fchk.is_some() && cli.root.is_some() {
                    let r_opts = calchem_grad::TddftGradOptions {
                        root: target_root,
                        manifold: if target_mult == 3 { SpinManifold::Triplet } else { SpinManifold::Singlet },
                        z_tol: 1e-9,
                        z_max_iter: 120,
                        use_gpu: opts.use_gpu,
                        solvation: Some((solv_opts.clone(), response_mode)),
                    };
                    let rel = calchem_grad::tddft_relaxed_density(
                        &mol, &basis, &res.tddft, xc_grid_ref, &r_opts, Some(&engines),
                    ).map_err(|e| e.to_string())?;
                    fchk_ci_total_density = Some(rel.relaxed_density_total.data.clone());
                }
                if cli.soc {
                    let soc_res = calchem_tddft::compute_tddft_soc(&mol, &basis, &res.tddft)
                        .map_err(|e| e.to_string())?;
                    if let Some(obj) = settings.as_object_mut() {
                        obj.insert("soc".into(), serde_json::to_value(&soc_res).map_err(|e| e.to_string())?);
                    }
                }
                if let Some(ref log_path) = cli.write_g16_log {
                    calchem_prop::write_g16_tddft_log_atomic(
                        Path::new(log_path), &mol, &basis, &res.tddft, opts.spherical,
                    ).map_err(|e| e.to_string())?;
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
                        Path::new(nto_path), &mol, &basis, &res.tddft, st, &nto_meta,
                    ).map_err(|e| e.to_string())?;
                    if let Some(obj) = settings.as_object_mut() {
                        obj.insert("nto_fchk_path".into(), serde_json::json!(nto_path));
                        obj.insert("nto_eigenvalues".into(), serde_json::json!(lambdas));
                    }
                }
                if cli.hole_electron {
                    if let Some(st) = target_state {
                        let he = calchem_prop::compute_hole_electron_analysis(&mol, &basis, &res.tddft, st)
                            .map_err(|e| e.to_string())?;
                        if let Some(obj) = settings.as_object_mut() {
                            obj.insert("hole_electron".into(), serde_json::to_value(&he).map_err(|e| e.to_string())?);
                        }
                    }
                }
                excited_states_out = Some(res.tddft.states.iter().map(ExcitedStateJson::from).collect());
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
                    Some((xc, calchem_dft::MolecularGrid::build_for_basis(&mol, &basis, grid_level)))
                } else {
                    None
                };
                if ckpt.converged {
                    if let Some(wf) = ckpt.restricted_wfn {
                        eprintln!("SCF checkpoint hit (converged, iter={}, E={:.12} Ha): skipping redundant SCF", wf.iterations, wf.total_energy_hartree);
                        GasPoint::Restricted(wf, xc_grid, calchem_scf::ScfReusableEngines::default())
                    } else if let Some(wf) = ckpt.unrestricted_wfn {
                        eprintln!("SCF checkpoint hit (converged, iter={}, E={:.12} Ha): skipping redundant SCF", wf.iterations, wf.total_energy_hartree);
                        GasPoint::Unrestricted(wf, xc_grid, calchem_scf::ScfReusableEngines::default())
                    } else {
                        let guess = ckpt.to_initial_guess();
                        match reference {
                            Reference::Rhf => {
                                let (wf, eng) = calchem_scf::rhf_with_guess_with_engines(&mol, &basis, &opts, guess.as_ref()).map_err(|e| e.to_string())?;
                                GasPoint::Restricted(wf, None, eng)
                            }
                            Reference::Rks(_) => {
                                let g = calchem_dft::MolecularGrid::build_for_basis(&mol, &basis, grid_level);
                                let (wf, eng) = calchem_scf::rks_with_grid_and_guess_with_engines(&mol, &basis, xc, &g, &opts, guess.as_ref()).map_err(|e| e.to_string())?;
                                GasPoint::Restricted(wf, Some((xc, g)), eng)
                            }
                            Reference::Uhf => {
                                let (wf, eng) = calchem_scf::uhf_with_guess_with_engines(&mol, &basis, &opts, guess.as_ref()).map_err(|e| e.to_string())?;
                                GasPoint::Unrestricted(wf, None, eng)
                            }
                            Reference::Uks(_) => {
                                let g = calchem_dft::MolecularGrid::build_for_basis(&mol, &basis, grid_level);
                                let (wf, eng) = calchem_scf::uks_with_grid_and_guess_with_engines(&mol, &basis, xc, &g, &opts, guess.as_ref()).map_err(|e| e.to_string())?;
                                GasPoint::Unrestricted(wf, Some((xc, g)), eng)
                            }
                            _ => GasPoint::solve(&mol, &basis, reference, grid_level, &opts).map_err(|e| e.to_string())?,
                        }
                    }
                } else {
                    let guess = ckpt.to_initial_guess();
                    eprintln!("SCF checkpoint warm-start (partial, iter={}, E={:.12} Ha)", ckpt.iteration, ckpt.energy_hartree);
                    match reference {
                        Reference::Rhf => {
                            let (wf, eng) = calchem_scf::rhf_with_guess_with_engines(&mol, &basis, &opts, guess.as_ref()).map_err(|e| e.to_string())?;
                            GasPoint::Restricted(wf, None, eng)
                        }
                        Reference::Rks(_) => {
                            let g = calchem_dft::MolecularGrid::build_for_basis(&mol, &basis, grid_level);
                            let (wf, eng) = calchem_scf::rks_with_grid_and_guess_with_engines(&mol, &basis, xc, &g, &opts, guess.as_ref()).map_err(|e| e.to_string())?;
                            GasPoint::Restricted(wf, Some((xc, g)), eng)
                        }
                        Reference::Uhf => {
                            let (wf, eng) = calchem_scf::uhf_with_guess_with_engines(&mol, &basis, &opts, guess.as_ref()).map_err(|e| e.to_string())?;
                            GasPoint::Unrestricted(wf, None, eng)
                        }
                        Reference::Uks(_) => {
                            let g = calchem_dft::MolecularGrid::build_for_basis(&mol, &basis, grid_level);
                            let (wf, eng) = calchem_scf::uks_with_grid_and_guess_with_engines(&mol, &basis, xc, &g, &opts, guess.as_ref()).map_err(|e| e.to_string())?;
                            GasPoint::Unrestricted(wf, Some((xc, g)), eng)
                        }
                        _ => GasPoint::solve(&mol, &basis, reference, grid_level, &opts).map_err(|e| e.to_string())?,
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
                        fp.clone(), initial_geom_hash.clone(), method_str, functional.to_string(), cli.basis.clone(), w,
                    ),
                    GasPoint::Unrestricted(w, _, _) => checkpoint::ScfCheckpoint::from_unrestricted(
                        fp.clone(), initial_geom_hash.clone(), method_str, functional.to_string(), cli.basis.clone(), w,
                    ),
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
            if is_cas && cli.task == Task::Energy {
                let ne = cli.cas_electrons.unwrap();
                let no = cli.cas_orbitals.unwrap();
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
                    max_iter: cli.max_iter.min(120),
                    conv_energy: if cli.conv_energy_set { cli.conv_energy } else { 1e-9 },
                    conv_grad: if cli.conv_density_set { cli.conv_density } else { 1e-6 },
                    spin_penalty: 1.5,
                    heartbeat: true,
                };
                let cas_res = calchem_scf::run_casscf_with_relativistic(&mol, &basis, &c_init, n_tot_e, &cas_opts, opts.relativistic)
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
                            eng.df_jk.clone()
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
                    conv_energy: if cli.conv_energy_set { cli.conv_energy } else { 1e-8 },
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
                            if custom_aux.is_none() { eng.df_jk.as_deref() } else { None },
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
                            if custom_aux.is_none() { eng.df_jk.as_deref() } else { None },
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
            if cli.task == Task::Gradient {
                let (mut g_res, mm_grads) = point
                    .gradient_with_charges_and_telemetry(&mol, &basis, opts.use_gpu, &point_charges)
                    .map_err(|e| e.to_string())?;
                if is_mp2 || is_dh {
                    if let GasPoint::Restricted(wfn, xc_grid, _) = &point {
                        let n_occ = wfn.mo_occupations.iter().filter(|&&occ| occ > 0.5).count();
                        let n_core = if cli.full_core { 0 } else { calchem_scf::default_frozen_core_orbitals(&mol, &basis).min(n_occ.saturating_sub(1)) };
                        let ref_xc = xc_grid.as_ref().and_then(|(f, _)| if f.is_double_hybrid() { Some(*f) } else { None });
                        let grid_ref = xc_grid.as_ref().map(|(_, g)| g);
                        let (c_pt2, c_os, c_ss) = if let Some(f) = ref_xc { (f.pt2_correlation_fraction(), 1.0, 1.0) } else if cli.scs_mp2 { (1.0, 6.0 / 5.0, 1.0 / 3.0) } else { (1.0, 1.0, 1.0) };
                        let mp2_g = calchem_grad::ri_mp2_gradient_closed_shell(&mol, &basis, wfn, &opts, grid_ref, &g_res.gradient, calchem_grad::RiMp2GradParams { c_pt2, c_os, c_ss, n_core, use_gpu: opts.use_gpu, ref_xc }).map_err(|e| e.to_string())?;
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
                    if a > max_g { max_g = a; }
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
                        eprintln!("[adc2] starting {} (nstates={}, spin={:?}, gpu={})...", if cli.adc2_sos { "SOS-ADC(2)" } else { "RI-ADC(2)" }, cli.nstates, cli.spin, opts.use_gpu);
                let adc_res = calchem_tddft::run_ri_adc2_from_scf(&mol, &basis, wfn, &adc_opts)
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
                        excited_states_out = Some(adc_res.states.iter().map(ExcitedStateJson::from).collect());
                    }
                    GasPoint::Unrestricted(_, _, _) => {
                        return Err("RI-ADC(2)/SOS-ADC(2) currently supports closed-shell singlet RHF references only".into());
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
                        eprintln!("[tddft] starting {} {} (nstates={}, spin={:?}, gpu={})...", if cli.tda { "TDA" } else { "LR" }, cli.td_approx, cli.nstates, cli.spin, opts.use_gpu);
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
                        let target_mult = if cli.spin == SpinManifold::Triplet { 3 } else { 1 };
                        let target_state = td_res.states.iter()
                            .find(|st| st.multiplicity == target_mult && st.manifold_index == target_root)
                            .or_else(|| td_res.states.get(target_root.saturating_sub(1)));
                        if cli.write_fchk.is_some() && cli.root.is_some() {
                            let r_opts = calchem_grad::TddftGradOptions {
                                root: target_root,
                                manifold: if target_mult == 3 { SpinManifold::Triplet } else { SpinManifold::Singlet },
                                z_tol: 1e-9,
                                z_max_iter: 120,
                                use_gpu: opts.use_gpu,
                                solvation: None,
                            };
                            let rel = calchem_grad::tddft_relaxed_density(
                                &mol, &basis, &td_res, xc_grid.as_ref().map(|(f, g)| (*f, g)), &r_opts, Some(engines),
                            ).map_err(|e| e.to_string())?;
                            fchk_ci_total_density = Some(rel.relaxed_density_total.data.clone());
                        }
                        if cli.soc {
                            let soc_res = calchem_tddft::compute_tddft_soc(&mol, &basis, &td_res)
                                .map_err(|e| e.to_string())?;
                            if let Some(obj) = settings.as_object_mut() {
                                obj.insert("soc".into(), serde_json::to_value(&soc_res).map_err(|e| e.to_string())?);
                            }
                        }
                        if let Some(ref log_path) = cli.write_g16_log {
                            calchem_prop::write_g16_tddft_log_atomic(
                                Path::new(log_path), &mol, &basis, &td_res, opts.spherical,
                            ).map_err(|e| e.to_string())?;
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
                                Path::new(nto_path), &mol, &basis, &td_res, st, &nto_meta,
                            ).map_err(|e| e.to_string())?;
                            if let Some(obj) = settings.as_object_mut() {
                                obj.insert("nto_fchk_path".into(), serde_json::json!(nto_path));
                                obj.insert("nto_eigenvalues".into(), serde_json::json!(lambdas));
                            }
                        }
                        if cli.hole_electron {
                            if let Some(st) = target_state {
                                let he = calchem_prop::compute_hole_electron_analysis(&mol, &basis, &td_res, st)
                                    .map_err(|e| e.to_string())?;
                                if let Some(obj) = settings.as_object_mut() {
                                    obj.insert("hole_electron".into(), serde_json::to_value(&he).map_err(|e| e.to_string())?);
                                }
                            }
                        }
                        let es: Vec<ExcitedStateJson> = td_res.states.iter().map(ExcitedStateJson::from).collect();
                        if let (Some(ref base), Some(ref fp)) = (&cli.checkpoint, &model_fp) {
                            let td_path = checkpoint::resolve_ckpt_path(base, "tddft.checkpoint.json");
                            let td_ckpt = checkpoint::TddftCheckpoint {
                                schema_version: checkpoint::CKPT_SCHEMA_VERSION,
                                model_fingerprint: fp.clone(),
                                geometry_sha256: initial_geom_hash.clone(),
                                n_states: cli.nstates,
                                tda: cli.tda,
                                converged: true,
                                energies_ev: es.iter().map(|s| s.energy_ev).collect(),
                                oscillator_strengths: es.iter().map(|s| s.oscillator_strength).collect(),
                                states_json: serde_json::to_value(&es).map_err(|e| e.to_string())?,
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
                        excited_states_out = Some(td_res.states.iter().map(ExcitedStateJson::from).collect());
                    }
                }
            }
        }
        Task::Coupling => {
            let frag_split = cli.frag_split.expect("validated");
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
                mp2_corr: is_mp2, scs_mp2: cli.scs_mp2, full_core: cli.full_core, ..cli.optimizer.clone()
            };
            let mut progress = checkpoint::Progress::new(&cli, &mol, &opt_opts)?;
            let resume = progress.load(cli.resume.as_deref())?;
            let opt_res = match calchem_opt::optimize_geometry_observed(&mol, &cli.basis, &opt_opts, resume, &mut progress) {
                Ok(r) => r,
                Err(e) => {
                    if let (Some(cp), Some((step, energy, max_f))) = (progress.path(), progress.last_saved()) {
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
            scf = opt_res.final_scf.ok_or("Missing final SCF diagnostics")?;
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
            let target_mult = if cli.spin == SpinManifold::Triplet { 3 } else { 1 };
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
            if let Some(last) = opt_res.history.last() { max_g_val = Some(last.max_force); rms_g_val = Some(last.rms_force); }
            grad_out = Some(opt_res.gradient);
            final_energy = opt_res.energy_hartree;
            let mut atoms_list = Vec::new();
            for a in &opt_res.molecule.atoms {
                let x = a.position_bohr[0] * calchem_model::BOHR_TO_ANGSTROM;
                let y = a.position_bohr[1] * calchem_model::BOHR_TO_ANGSTROM;
                let z = a.position_bohr[2] * calchem_model::BOHR_TO_ANGSTROM;
                atoms_list.push(OptimizedAtomJson {
                    symbol: a.symbol.clone(),
                    x_angstrom: x,
                    y_angstrom: y,
                    z_angstrom: z,
                });
            }
            opt_atoms_out = Some(atoms_list);
            if cli.write_fchk.is_some() && opt_res.converged {
                let opt_mol = opt_res.molecule.clone();
                let opt_basis =
                    BasisSet::from_name(&cli.basis, &opt_mol).map_err(|e| e.to_string())?;
                let owned = if let Some(w_td) = opt_final_td_wfn {
                    OwnedFchkWfn::Restricted(w_td)
                } else if let (Some(model), Some((_, solvent))) = (solv, resolved_solvent) {
                    let solv_opts =
                        build_solvation_options(model, solvent, cli.cav_radii.as_deref());
                    let opt_grid = is_dft
                        .then(|| calchem_dft::MolecularGrid::build_for_basis(&opt_mol, &opt_basis, grid_level));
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
                let txt = std::fs::read_to_string(rp).map_err(|e| format!("Failed reading NEB checkpoint '{rp}': {e}"))?;
                Some(serde_json::from_str(strip_utf8_bom(&txt)).map_err(|e| format!("Invalid NEB checkpoint JSON: {e}"))?)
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
            eprintln!("[neb] starting {} ({} images, max_iter={})...", if cli.task == Task::NebTs { "NEB-TS" } else { "CI-NEB" }, cli.n_images, cli.opt_max_cycles);
            let neb_res = calchem_opt::run_neb(
                &mol,
                &prod_mol,
                &cli.basis,
                &neb_opts,
                resume_ckpt.as_ref(),
            )
            .map_err(|e| e.to_string())?;
            if let Some(ref tp) = cli.traj_out {
                calchem_opt::write_neb_path_xyz(Path::new(tp), &neb_res).map_err(|e| e.to_string())?;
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
                grad_out = Some(ts.gradient.clone());
                opt_atoms_out = Some(
                    ts.molecule
                        .atoms
                        .iter()
                        .map(|a| OptimizedAtomJson {
                            symbol: a.symbol.clone(),
                            x_angstrom: a.position_bohr[0] * calchem_model::BOHR_TO_ANGSTROM,
                            y_angstrom: a.position_bohr[1] * calchem_model::BOHR_TO_ANGSTROM,
                            z_angstrom: a.position_bohr[2] * calchem_model::BOHR_TO_ANGSTROM,
                        })
                        .collect(),
                );
            } else if let Some(ci) = neb_res.images.get(neb_res.climbing_image_index) {
                final_energy = ci.energy_hartree;
                final_geom_hash = checkpoint::geometry_sha256(&ci.molecule);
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
        Task::Scan => {
            let spec = cli
                .scan_coord
                .as_deref()
                .ok_or_else(|| "--task scan requires --scan-coord <kind:indices:start:end:steps>".to_string())?;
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
                point_charges: point_charges.clone(),
            };
            let scan_res = calchem_opt::run_relaxed_scan(&mol, &cli.basis, &scan_opts)
                .map_err(|e| e.to_string())?;
            if let Some(ref tp) = cli.traj_out {
                calchem_opt::write_scan_xyz(Path::new(tp), &scan_res).map_err(|e| e.to_string())?;
                let csv_path = Path::new(tp).with_extension("csv");
                calchem_opt::write_scan_csv(&csv_path, &scan_res).map_err(|e| e.to_string())?;
            }
            task_converged = scan_res.converged;
            total_gpu_kernels_override = Some(scan_res.total_gpu_kernels);
            total_gpu_fallbacks_override = Some(scan_res.total_gpu_fallbacks);
            e_disp = None;
            e_gcp = None;
            final_energy = 0.0;
            if let Some(last) = scan_res.points.last() {
                final_energy = last.energy_hartree;
                final_geom_hash = checkpoint::geometry_sha256(&last.molecule);
            }
            scf = ScfSummary {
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
            settings = serde_json::json!({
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
        }
        Task::Aimd => {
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
                point_charges: point_charges.clone(),
            };
            let md_res = calchem_opt::run_aimd(&mol, &cli.basis, &aimd_opts)
                .map_err(|e| e.to_string())?;
            task_converged = true;
            e_disp = None;
            e_gcp = None;
            final_energy = md_res.final_total_energy_hartree;
            final_geom_hash = checkpoint::geometry_sha256(&md_res.final_molecule);
            total_gpu_kernels_override = Some(md_res.total_gpu_kernels);
            total_gpu_fallbacks_override = Some(md_res.total_gpu_fallbacks);
            scf = ScfSummary {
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
            settings = serde_json::json!({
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
            let ts_basis = BasisSet::from_name(&cli.basis, &ts_res.molecule).map_err(|e| e.to_string())?;
            let point = GasPoint::solve(&ts_res.molecule, &ts_basis, reference, grid_level, &ts_scf_opts)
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
            let mut atoms_list = Vec::new();
            for a in &ts_res.molecule.atoms {
                atoms_list.push(OptimizedAtomJson {
                    symbol: a.symbol.clone(),
                    x_angstrom: a.position_bohr[0] * calchem_model::BOHR_TO_ANGSTROM,
                    y_angstrom: a.position_bohr[1] * calchem_model::BOHR_TO_ANGSTROM,
                    z_angstrom: a.position_bohr[2] * calchem_model::BOHR_TO_ANGSTROM,
                });
            }
            opt_atoms_out = Some(atoms_list);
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
                Method::Rhf | Method::Rmp2 | Method::Rccsd | Method::RccsdT => calchem_vib::VibMethod::Rhf,
                Method::Uks => calchem_vib::VibMethod::Uks(xc),
                Method::Uhf | Method::Ump2 | Method::Uccsd | Method::UccsdT => calchem_vib::VibMethod::Uhf,
                Method::Casscf | Method::Nevpt2 => {
                    return Err("Vibrational analysis is not supported for CASSCF / SC-NEVPT2".into());
                }
            };
            let _planned_mode = calchem_vib::resolve_hessian_mode(&mol, vib_method, &freq_opts)
                .map_err(|e| e.to_string())?;
            eprintln!("[freq] starting {:?} Hessian for {} atoms ({} AO, gpu={})...", _planned_mode, mol.atoms.len(), basis.n_ao, opts.use_gpu);
            let freq_cp_dir = cli.checkpoint.as_deref().map(Path::new);
            let freq_fp = if freq_cp_dir.is_some() {
                Some(checkpoint::freq_fingerprint(&cli, &mol, &freq_opts)?)
            } else {
                None
            };
            let (f_res, center, _correction_val) = calchem_vib::compute_frequencies_with_correction(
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
            freqs_out = Some(f_res.vibrational_analysis.modes.iter().map(|m| m.frequency_cm).collect());
            ir_out = Some(f_res.vibrational_analysis.modes.iter().map(|m| m.ir_intensity_km_mol).collect());
            zpe_out = Some(f_res.thermochemistry.zpve_hartree);
            gibbs_out = Some(f_res.thermochemistry.gibbs_free_energy_hartree);
            if cli.raman {
                if !matches!(vib_method, calchem_vib::VibMethod::Rhf | calchem_vib::VibMethod::Rks(_)) {
                    return Err("--raman currently supports closed-shell RHF/RKS only".into());
                }
                let r_step = 0.01_f64; // Bohr along unit-norm Cartesian mode vector
                let mut raman_modes = Vec::with_capacity(f_res.vibrational_analysis.modes.len());
                let mut raman_acts = Vec::with_capacity(f_res.vibrational_analysis.modes.len());
                let mut raman_deps = Vec::with_capacity(f_res.vibrational_analysis.modes.len());
                let mut raman_gpu_k = 0usize;
                let mut raman_gpu_fb = 0usize;
                let r_solv = match (solv, resolved_solvent.as_ref()) {
                    (Some(model), Some((_, solvent))) => {
                        let mut s = build_solvation_options(model, solvent.clone(), cli.cav_radii.as_deref());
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
                    let ap = calchem_vib::compute_static_polarizability(&mol_p, &cli.basis, vib_method, &opts, grid_level, r_solv.as_ref()).map_err(|e| e.to_string())?;
                    let am = calchem_vib::compute_static_polarizability(&mol_m, &cli.basis, vib_method, &opts, grid_level, r_solv.as_ref()).map_err(|e| e.to_string())?;
                    raman_gpu_k += ap.gpu_kernel_invocations + am.gpu_kernel_invocations;
                    raman_gpu_fb += ap.gpu_fallback_invocations + am.gpu_fallback_invocations;
                    let inv_denom = 1.0 / (2.0 * r_step * m.reduced_mass_amu.max(1e-12).sqrt());
                    let mut dalpha_dq = [[0.0f64; 3]; 3];
                    for a in 0..3 {
                        for b in 0..3 {
                            dalpha_dq[a][b] = (ap.polarizability.tensor_au[a][b] - am.polarizability.tensor_au[a][b]) * inv_denom;
                        }
                    }
                    let rm = calchem_prop::spectroscopy::raman_activity_from_derivative(m.mode_index, m.frequency_cm, dalpha_dq);
                    raman_acts.push(rm.activity_ang4_amu);
                    raman_deps.push(rm.depolarization_ratio);
                    raman_modes.push(rm);
                }
                if let Some(obj) = settings.as_object_mut() {
                    obj.insert("raman_step_bohr".to_string(), serde_json::json!(r_step));
                    obj.insert("raman_activities_ang4_amu".to_string(), serde_json::json!(raman_acts));
                    obj.insert("raman_depolarization_ratios".to_string(), serde_json::json!(raman_deps));
                    obj.insert("raman_modes".to_string(), serde_json::json!(raman_modes));
                    obj.insert("raman_gpu_kernel_invocations".to_string(), serde_json::json!(raman_gpu_k));
                    obj.insert("raman_gpu_fallback_invocations".to_string(), serde_json::json!(raman_gpu_fb));
                }
                total_gpu_kernels_override = Some(f_res.gpu_kernel_invocations + raman_gpu_k);
                total_gpu_fallbacks_override = Some(f_res.gpu_fallback_invocations + raman_gpu_fb);
            }
        }
        Task::Polar => {
            let solv_opts_opt = match (solv, resolved_solvent.as_ref()) {
                (Some(model), Some((_, solvent))) => {
                    let mut s = build_solvation_options(model, solvent.clone(), cli.cav_radii.as_deref());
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
                let grid_opt = xc_opt.map(|_| calchem_dft::MolecularGrid::build_for_basis(&mol, &basis, grid_level));
                let mut tight_scf = opts.clone();
                tight_scf.conv_energy = tight_scf.conv_energy.min(1e-11);
                tight_scf.conv_density = tight_scf.conv_density.min(1e-10);
                if tight_scf.max_iter >= 10 && tight_scf.max_iter <= 100 { tight_scf.max_iter = 150; }
                let (wf, engines) = if let Some(ref base) = cli.resume {
                    let sp = checkpoint::resolve_ckpt_path(base, "scf.checkpoint.json");
                    let ckpt = checkpoint::load_scf_checkpoint(&sp, &model_fp, &initial_geom_hash)?;
                    if ckpt.converged {
                        if let Some(wf) = ckpt.restricted_wfn {
                            eprintln!("Polar SCF checkpoint hit (converged, E={:.12} Ha): skipping redundant SCF", wf.total_energy_hartree);
                            (wf, calchem_scf::ScfReusableEngines::default())
                        } else {
                            let guess = ckpt.to_initial_guess();
                            match xc_opt {
                                None => calchem_scf::rhf_with_guess_with_engines(&mol, &basis, &tight_scf, guess.as_ref()).map_err(|e| e.to_string())?,
                                Some(func) => calchem_scf::rks_with_grid_and_guess_with_engines(&mol, &basis, func, grid_opt.as_ref().unwrap(), &tight_scf, guess.as_ref()).map_err(|e| e.to_string())?,
                            }
                        }
                    } else {
                        let guess = ckpt.to_initial_guess();
                        match xc_opt {
                            None => calchem_scf::rhf_with_guess_with_engines(&mol, &basis, &tight_scf, guess.as_ref()).map_err(|e| e.to_string())?,
                            Some(func) => calchem_scf::rks_with_grid_and_guess_with_engines(&mol, &basis, func, grid_opt.as_ref().unwrap(), &tight_scf, guess.as_ref()).map_err(|e| e.to_string())?,
                        }
                    }
                } else {
                    match xc_opt {
                        None => calchem_scf::rhf_with_guess_with_engines(&mol, &basis, &tight_scf, None).map_err(|e| e.to_string())?,
                        Some(func) => calchem_scf::rks_with_grid_and_guess_with_engines(&mol, &basis, func, grid_opt.as_ref().unwrap(), &tight_scf, None).map_err(|e| e.to_string())?,
                    }
                };
                if let Some(ref base) = cli.checkpoint {
                    let sp = checkpoint::resolve_ckpt_path(base, "scf.checkpoint.json");
                    let scf_ckpt = checkpoint::ScfCheckpoint::from_restricted(
                        model_fp.clone(), initial_geom_hash.clone(), format!("{:?}", cli.method).to_ascii_lowercase(), functional.to_string(), cli.basis.clone(), &wf,
                    );
                    checkpoint::write_json_atomic(&sp, &scf_ckpt)?;
                }
                let seed_u: Option<Vec<Vec<f64>>> = if let Some(ref base) = cli.resume {
                    let cp = checkpoint::resolve_ckpt_path(base, "cpks_polar.checkpoint.json");
                    checkpoint::load_cpks_checkpoint(&cp, &model_fp, &initial_geom_hash, "polar")?.map(|c| {
                        eprintln!("Polar CPKS checkpoint loaded (iter={}, max_res={:.3e})", c.iteration, c.max_residual_inf);
                        c.u_vecs
                    })
                } else {
                    None
                };
                let cpks_save_path = cli.checkpoint.as_deref().map(|b| checkpoint::resolve_ckpt_path(b, "cpks_polar.checkpoint.json"));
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
                let (polar, cpks_iterations, max_residual_inf, gpu_kernel_invocations, gpu_fallback_invocations) =
                    calchem_vib::compute_static_polarizability_from_wfn_with_cpks_hooks(
                        &mol, &basis, &wf, &tight_scf, vib_method, grid_opt.as_ref(), &engines, None, 1e-9, 120,
                        seed_u.as_deref(), Some(&mut cb),
                    ).map_err(|e| e.to_string())?;
                calchem_vib::StaticPolarizabilityOutput {
                    polarizability: polar,
                    scf_summary: ScfSummary::from(&wf),
                    cpks_iterations,
                    max_residual_inf,
                    gpu_kernel_invocations,
                    gpu_fallback_invocations,
                }
            } else {
                calchem_vib::compute_static_polarizability(&mol, &cli.basis, vib_method, &opts, grid_level, solv_opts_opt.as_ref()).map_err(|e| e.to_string())?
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
            eprintln!("[nmr] starting GIAO NMR for {} atoms ({} AO, gpu={})...", mol.atoms.len(), basis.n_ao, opts.use_gpu);
            let solv_opts_opt = match (solv, resolved_solvent.as_ref()) {
                (Some(model), Some((_, solvent))) => {
                    let mut s = build_solvation_options(model, solvent.clone(), cli.cav_radii.as_deref());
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
                let grid_opt = xc_opt.map(|_| calchem_dft::MolecularGrid::build_for_basis(&mol, &basis, grid_level));
                let mut tight_scf = opts.clone();
                tight_scf.conv_energy = tight_scf.conv_energy.min(1e-11);
                tight_scf.conv_density = tight_scf.conv_density.min(1e-10);
                if tight_scf.max_iter >= 10 && tight_scf.max_iter <= 100 { tight_scf.max_iter = 150; }
                let (wf, engines) = if let Some(ref base) = cli.resume {
                    let sp = checkpoint::resolve_ckpt_path(base, "scf.checkpoint.json");
                    let ckpt = checkpoint::load_scf_checkpoint(&sp, &model_fp, &initial_geom_hash)?;
                    if ckpt.converged {
                        if let Some(wf) = ckpt.restricted_wfn {
                            eprintln!("NMR SCF checkpoint hit (converged, E={:.12} Ha): skipping redundant SCF", wf.total_energy_hartree);
                            (wf, calchem_scf::ScfReusableEngines::default())
                        } else {
                            let guess = ckpt.to_initial_guess();
                            match xc_opt {
                                None => calchem_scf::rhf_with_guess_with_engines(&mol, &basis, &tight_scf, guess.as_ref()).map_err(|e| e.to_string())?,
                                Some(func) => calchem_scf::rks_with_grid_and_guess_with_engines(&mol, &basis, func, grid_opt.as_ref().unwrap(), &tight_scf, guess.as_ref()).map_err(|e| e.to_string())?,
                            }
                        }
                    } else {
                        let guess = ckpt.to_initial_guess();
                        match xc_opt {
                            None => calchem_scf::rhf_with_guess_with_engines(&mol, &basis, &tight_scf, guess.as_ref()).map_err(|e| e.to_string())?,
                            Some(func) => calchem_scf::rks_with_grid_and_guess_with_engines(&mol, &basis, func, grid_opt.as_ref().unwrap(), &tight_scf, guess.as_ref()).map_err(|e| e.to_string())?,
                        }
                    }
                } else {
                    match xc_opt {
                        None => calchem_scf::rhf_with_guess_with_engines(&mol, &basis, &tight_scf, None).map_err(|e| e.to_string())?,
                        Some(func) => calchem_scf::rks_with_grid_and_guess_with_engines(&mol, &basis, func, grid_opt.as_ref().unwrap(), &tight_scf, None).map_err(|e| e.to_string())?,
                    }
                };
                if let Some(ref base) = cli.checkpoint {
                    let sp = checkpoint::resolve_ckpt_path(base, "scf.checkpoint.json");
                    let scf_ckpt = checkpoint::ScfCheckpoint::from_restricted(
                        model_fp.clone(), initial_geom_hash.clone(), format!("{:?}", cli.method).to_ascii_lowercase(), functional.to_string(), cli.basis.clone(), &wf,
                    );
                    checkpoint::write_json_atomic(&sp, &scf_ckpt)?;
                }
                let seed_u: Option<Vec<Vec<f64>>> = if let Some(ref base) = cli.resume {
                    let cp = checkpoint::resolve_ckpt_path(base, "cpks_nmr.checkpoint.json");
                    checkpoint::load_cpks_checkpoint(&cp, &model_fp, &initial_geom_hash, "nmr")?.map(|c| {
                        eprintln!("NMR CPKS checkpoint loaded (iter={}, max_res={:.3e})", c.iteration, c.max_residual_inf);
                        c.u_vecs
                    })
                } else {
                    None
                };
                let cpks_save_path = cli.checkpoint.as_deref().map(|b| checkpoint::resolve_ckpt_path(b, "cpks_nmr.checkpoint.json"));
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
                let (mut nmr, cpks_iterations, max_residual_inf, gpu_kernel_invocations, gpu_fallback_invocations) =
                    calchem_vib::compute_giao_nmr_from_wfn_with_cpks_hooks(
                        &mol, &basis, &wf, &tight_scf, vib_method, grid_opt.as_ref(), &engines, 1e-9, 100,
                        seed_u.as_deref(), Some(&mut cb),
                    ).map_err(|e| e.to_string())?;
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
                calchem_vib::compute_giao_nmr(&mol, &cli.basis, vib_method, &opts, grid_level, solv_opts_opt.as_ref()).map_err(|e| e.to_string())?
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
        Task::Vibronic => unreachable!("Task::Vibronic handled before molecule load"),
        Task::CrystalEmbed => unreachable!("Task::CrystalEmbed handled before molecule load"),
        Task::Epr => {
            if mol.multiplicity < 2 {
                return Err(format!("--task epr requires an open-shell molecule (multiplicity >= 2); got multiplicity = {}", mol.multiplicity));
            }
            let vib_method = match cli.method {
                Method::Uks | Method::Rks => calchem_vib::VibMethod::Uks(xc),
                Method::Uhf | Method::Rhf => calchem_vib::VibMethod::Uhf,
                _ => return Err("--task epr supports open-shell UHF/UKS only".into()),
            };
            eprintln!("[epr] starting EPR g-tensor & hyperfine A-tensor ({} atoms, mult={}, {} AO, gpu={})...", mol.atoms.len(), mol.multiplicity, basis.n_ao, opts.use_gpu);
            let e_res = calchem_vib::compute_epr(&mol, &basis, vib_method, &opts, grid_level)
                .map_err(|e| e.to_string())?;
            final_energy = e_res.scf_summary.total_energy_hartree;
            scf = e_res.scf_summary;
            total_gpu_kernels_override = Some(e_res.gpu_kernel_invocations);
            total_gpu_fallbacks_override = Some(e_res.gpu_fallback_invocations);
            let (d_val, g_val, _) = eval_empirical(&mol)?;
            e_disp = d_val;
            e_gcp = g_val;
            settings = serde_json::json!({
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
        }
        Task::Conformers => {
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
            let c_res = calchem_opt::run_conformer_search(&mol, &cli.basis, &conf_opts)
                .map_err(|e| e.to_string())?;
            final_energy = c_res.lowest_energy_hartree;
            e_disp = None;
            e_gcp = None;
            scf = ScfSummary {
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
            total_gpu_kernels_override = Some(c_res.gpu_kernel_invocations);
            total_gpu_fallbacks_override = Some(c_res.gpu_fallback_invocations);
            settings = serde_json::to_value(&c_res).map_err(|e| e.to_string())?;
        }
        Task::Charges => {
            let start = Instant::now();
            let point = GasPoint::solve(&mol, &basis, reference, grid_level, &opts)
                .map_err(|e| e.to_string())?;
            scf_time = start.elapsed();
            scf = point.summary();
            task_converged = scf.converged;
            let (d_val, g_val, corr_tot) = eval_empirical(&mol)?;
            e_disp = d_val;
            e_gcp = g_val;
            final_energy = point.energy() + corr_tot;

            let p_tot = match &point {
                GasPoint::Restricted(w, _, _) => w.density_alpha.clone(),
                GasPoint::Unrestricted(w, _, _) => w.total_density(),
            };
            let resp_res = calchem_prop::compute_resp_charges(
                &mol,
                &basis,
                &p_tot,
                &calchem_prop::RespOptions::default(),
            )
            .map_err(|e| e.to_string())?;
            let cm5_res =
                calchem_prop::compute_hirshfeld_and_cm5(&mol, &basis, &p_tot, grid_level)
                    .map_err(|e| e.to_string())?;

            if cli.write_fchk.is_some() {
                fchk_payload = Some((
                    mol.clone(),
                    basis.clone(),
                    match point {
                        GasPoint::Restricted(w, _, _) => OwnedFchkWfn::Restricted(w),
                        GasPoint::Unrestricted(w, _, _) => OwnedFchkWfn::Unrestricted(w),
                    },
                ));
            }
            settings = serde_json::json!({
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
        }
        Task::OpvParams => {
            if cli.basis_file.is_some() {
                return Err("--task opv-params currently requires a built-in --basis name".into());
            }
            let start = Instant::now();
            let mut total_gk = 0usize;
            let mut total_gfb = 0usize;

            // Monomer for 4-point internal reorganization energies lambda_h / lambda_e:
            // if --frag-split <N> is given on a dimer, evaluate monomer reorganization on Fragment A.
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
                solvent: resolved_solvent.as_ref().map(|(n, _)| n.clone()),
                solvent_model: cli.solv_model.clone(),
                cav_radii: cli.cav_radii.clone(),
                scf_options: opt_scf_opts.clone(),
                ..cli.optimizer.clone()
            };

            // 1. Optimize neutral (Q0), cation (Q+), and anion (Q-) monomer geometries
            let opt_0 = calchem_opt::optimize_geometry_with_options(&monomer, &cli.basis, &make_opt_opts(reference))
                .map_err(|e| format!("OPV neutral monomer opt failed: {e}"))?;
            total_gk += opt_0.gpu_kernel_invocations;
            total_gfb += opt_0.gpu_fallback_invocations;

            let mut mono_cat_init = opt_0.molecule.clone();
            mono_cat_init.charge = monomer.charge + 1;
            mono_cat_init.multiplicity = monomer.multiplicity + 1;
            let opt_p = calchem_opt::optimize_geometry_with_options(&mono_cat_init, &cli.basis, &make_opt_opts(u_ref))
                .map_err(|e| format!("OPV cation monomer opt failed: {e}"))?;
            total_gk += opt_p.gpu_kernel_invocations;
            total_gfb += opt_p.gpu_fallback_invocations;

            let mut mono_ani_init = opt_0.molecule.clone();
            mono_ani_init.charge = monomer.charge - 1;
            mono_ani_init.multiplicity = monomer.multiplicity + 1;
            let opt_m = calchem_opt::optimize_geometry_with_options(&mono_ani_init, &cli.basis, &make_opt_opts(u_ref))
                .map_err(|e| format!("OPV anion monomer opt failed: {e}"))?;
            total_gk += opt_m.gpu_kernel_invocations;
            total_gfb += opt_m.gpu_fallback_invocations;

            // Helper for cross single-point energy at given (geom, charge, mult, is_open_shell)
            let mut eval_sp_e = |geom: &Molecule, chg: i32, mult: usize, open_shell: bool| -> Result<f64, String> {
                let mut m = geom.clone();
                m.charge = chg;
                m.multiplicity = mult;
                let bs = BasisSet::from_name(&cli.basis, &m).map_err(|e| e.to_string())?;
                let (_, _, corr) = eval_empirical(&m)?;
                let e_elec = if open_shell {
                    let w = if is_dft {
                        calchem_scf::uks(&m, &bs, xc, grid_level, &opt_scf_opts).map_err(|e| e.to_string())?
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
                        calchem_scf::rks(&m, &bs, xc, grid_level, &opt_scf_opts).map_err(|e| e.to_string())?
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
            let ep_q0 = eval_sp_e(&opt_0.molecule, monomer.charge + 1, monomer.multiplicity + 1, true)?;
            let e0_qp = eval_sp_e(&opt_p.molecule, monomer.charge, monomer.multiplicity, false)?;
            let em_q0 = eval_sp_e(&opt_0.molecule, monomer.charge - 1, monomer.multiplicity + 1, true)?;
            let e0_qm = eval_sp_e(&opt_m.molecule, monomer.charge, monomer.multiplicity, false)?;

            const HARTREE_TO_EV: f64 = 27.211_386_245_988;
            let lambda_h_ev = ((ep_q0 - ep_qp) + (e0_qp - e0_q0)) * HARTREE_TO_EV;
            let lambda_e_ev = ((em_q0 - em_qm) + (e0_qm - e0_q0)) * HARTREE_TO_EV;

            // 2. Optional dimer hole/electron transfer integrals V_h / V_e (meV)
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
                let c_res = calchem_prop::compute_dimer_electronic_coupling(&mol, &c_opts)
                    .map_err(|e| format!("OPV dimer electronic coupling failed: {e}"))?;
                total_gk += c_res.gpu_kernel_invocations;
                total_gfb += c_res.gpu_fallback_invocations;
                Some(c_res)
            } else {
                None
            };

            // 3. Atomic RESP & CM5 charges on the input neutral geometry
            let point_in = GasPoint::solve(&mol, &basis, reference, grid_level, &opts)
                .map_err(|e| e.to_string())?;
            let scf_in = point_in.summary();
            total_gk += scf_in.diagnostics.gpu_kernel_invocations;
            total_gfb += scf_in.diagnostics.gpu_fallback_invocations;
            let p_tot = match &point_in {
                GasPoint::Restricted(w, _, _) => w.density_alpha.clone(),
                GasPoint::Unrestricted(w, _, _) => w.total_density(),
            };
            let resp_res = calchem_prop::compute_resp_charges(
                &mol,
                &basis,
                &p_tot,
                &calchem_prop::RespOptions::default(),
            )
            .map_err(|e| e.to_string())?;
            let cm5_res =
                calchem_prop::compute_hirshfeld_and_cm5(&mol, &basis, &p_tot, grid_level)
                    .map_err(|e| e.to_string())?;

            scf_time = start.elapsed();
            scf = scf_in;
            task_converged = opt_0.converged && opt_p.converged && opt_m.converged && scf.converged;
            let (d_val, g_val, corr_tot) = eval_empirical(&mol)?;
            e_disp = d_val;
            e_gcp = g_val;
            final_energy = point_in.energy() + corr_tot;
            total_gpu_kernels_override = Some(total_gk);
            total_gpu_fallbacks_override = Some(total_gfb);

            let v_hole_mev = coupling_res.as_ref().map(|c| c.hole_coupling.abs_v_da_mev);
            let v_electron_mev = coupling_res.as_ref().map(|c| c.electron_coupling.abs_v_da_mev);
            let method_str = if is_dft {
                format!("RKS/{}", functional.to_ascii_uppercase())
            } else {
                "RHF".to_string()
            };

            let opv_doc = serde_json::json!({
                "schema": "opv.qc_couplings.v1",
                "geometry_sha256": checkpoint::geometry_sha256(&mol),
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
            if cli.write_fchk.is_some() {
                fchk_payload = Some((
                    mol.clone(),
                    basis.clone(),
                    match point_in {
                        GasPoint::Restricted(w, _, _) => OwnedFchkWfn::Restricted(w),
                        GasPoint::Unrestricted(w, _, _) => OwnedFchkWfn::Unrestricted(w),
                    },
                ));
            }
            settings = opv_doc;
        }

    }
    let t_post = t_post0.elapsed();
    let all_converged = scf.converged && task_converged;
    if !all_converged {
        return Err("Calculation did not converge".into());
    }
    if let (Some(ref fchk_path), Some((ref fchk_mol, ref fchk_basis, ref owned_wfn))) =
        (&cli.write_fchk, &fchk_payload)
    {
        let job_type = match cli.task {
            Task::Energy => "SP",
            Task::Gradient => "Force",
            Task::Opt => "FOpt",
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
        };
        let spin_prefix = match cli.method {
            Method::Rhf | Method::Rks | Method::Rmp2 | Method::Rccsd | Method::RccsdT => "R",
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
    let total_gpu_kernels =
        total_gpu_kernels_override.unwrap_or(scf.diagnostics.gpu_kernel_invocations + extra_gpu_kernels);
    let total_gpu_fallbacks =
        total_gpu_fallbacks_override.unwrap_or(scf.diagnostics.gpu_fallback_invocations + extra_gpu_fallbacks);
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
        status: if all_converged { "converged" } else { "not_converged" },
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

fn main() {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    let res = if raw_args.iter().any(|a| a == "--qcschema") {
        qcschema::run_qcschema_from_args(&raw_args)
    } else {
        run()
    };
    if let Err(e) = res {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}

fn run_crystal_embed_cli(cli: &CliArgs) -> Result<(), String> {
    let t_start = Instant::now();
    let cif_path = cli.cif_path.as_deref().ok_or("Missing --cif path")?;
    let cif = calchem_solv::crystal_embed::load_cif(Path::new(cif_path)).map_err(|e| e.to_string())?;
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
        BasisSet::from_external_file(Path::new(bf), mol).map_err(|e| e.to_string())?.0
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
            res.converged, res.iterations, res.n_env_molecules, res.n_point_charges,
            res.gas_energy_hartree, res.crystal_energy_hartree,
            res.polarization_stabilization_kcal_mol, res.homo_shift_ev, res.lumo_shift_ev, elapsed_s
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
