use crate::args::{Method, Task};
use calchem_basis::BasisSet;
use calchem_dft::{GridLevel, XcFunctional};
use calchem_model::{Atom, Molecule, ScfOptions, ScfSummary};
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::time::Instant;

const HARTREE_TO_EV: f64 = 27.211_386_245_988;

pub(crate) const SAMPLE_WATER_XYZ: &str = "\
3
Water (H2O) equilibrium geometry (Angstrom)
O    0.00000000    0.00000000    0.11730000
H    0.00000000    0.75720000   -0.46920000
H    0.00000000   -0.75720000   -0.46920000
";

const SAMPLE_FORMALDEHYDE_XYZ: &str = "\
4
Formaldehyde (H2CO) for TD-DFT UV-Vis / NTO / Vibrational Frequencies
C    0.00000000    0.00000000   -0.52900000
O    0.00000000    0.00000000    0.67700000
H    0.00000000    0.93800000   -1.11400000
H    0.00000000   -0.93800000   -1.11400000
";

const SAMPLE_CH3_RADICAL_XYZ: &str = "\
4
Methyl radical (CH3, open-shell doublet: pass --mult 2)
C    0.00000000    0.00000000    0.00000000
H    1.07900000    0.00000000    0.00000000
H   -0.53950000    0.93444141    0.00000000
H   -0.53950000   -0.93444141    0.00000000
";

const SAMPLE_THIOPHENE_XYZ: &str = "\
9
Thiophene (C4H4S) pi-conjugated OPV building block
S    0.00000000    0.00000000    1.17040000
C    0.00000000    1.23920000   -0.01690000
C    0.00000000    0.71450000   -1.27880000
C    0.00000000   -0.71450000   -1.27880000
C    0.00000000   -1.23920000   -0.01690000
H    0.00000000    2.27560000    0.29230000
H    0.00000000    1.31890000   -2.17780000
H    0.00000000   -1.31890000   -2.17780000
H    0.00000000   -2.27560000    0.29230000
";

const SAMPLE_WATER_DIMER_XYZ: &str = "\
6
Water dimer (Fragment A = first 3 atoms: --task coupling --frag-split 3)
O   -1.55100700   -0.11452000    0.00000000
H   -1.93425900    0.76250300    0.00000000
H   -0.59967700    0.04071200    0.00000000
O    1.35062500    0.11146900    0.00000000
H    1.68039800   -0.37374100   -0.75856100
H    1.68039800   -0.37374100    0.75856100
";

const SAMPLE_EXAMPLES_README: &str = "\
# CalChem Quickstart Examples

Run any of these commands directly from this directory:

```bash
# 1. Single-point energy + HOMO/LUMO + WaveCraft/Multiwfn .fchk export
calchem 01_water.xyz --preset multiwfn --write-fchk water.fchk

# 2. Geometry optimization + save optimized .xyz
calchem 01_water.xyz --task opt --preset standard --write-xyz water_opt.xyz

# 3. Vibrational frequencies + IR + ZPE & Gibbs G(298.15 K)
calchem 01_water.xyz --task freq --preset standard

# 4. TD-DFT UV-Vis excited states + Natural Transition Orbitals (NTO) + Gaussian .log
calchem 02_formaldehyde.xyz --task tddft --preset standard --nstates 5 --hole-electron --write-nto-fchk h2co_s1_nto.fchk --write-g16-log h2co_td.log

# 5. Open-shell radical EPR g-tensor & hyperfine A-tensors (auto-promotes RKS -> UKS)
calchem 03_ch3_radical.xyz --mult 2 --task epr --preset standard

# 6. GIAO NMR chemical shieldings & RESP/CM5/Hirshfeld atomic charges
calchem 04_thiophene.xyz --task nmr --preset standard
calchem 04_thiophene.xyz --task charges --preset standard

# 7. Dimer electronic coupling V_DA (with Boys-Bernardi Counterpoise)
calchem 05_water_dimer.xyz --task coupling --frag-split 3 --cp --preset standard
```
";

pub(crate) fn print_usage() {
    eprintln!(
        "CalChem Native Quantum Chemistry Engine v{ver}\n\
         Pure-Rust + CUDA Analytical DFT, Coupled-Cluster, Multi-Reference & Excited-State Workstation\n\n\
         30-Second Quick Start:\n\
         \tcalchem doctor                                              # Check CPU, CUDA GPU & run <30 ms live self-test\n\
         \tcalchem demo                                                # Run built-in H2O demo (no input file required!)\n\
         \tcalchem init-examples ./examples                            # Generate 5 ready-to-run .xyz molecules + recipes\n\
         \tcalchem presets                                             # Show the 5 one-flag scientific presets\n\
         \tcalchem mol.xyz --preset standard                           # Single-point B3LYP-D3(BJ)/def2-SVP (RIJCOSX)\n\
         \tcalchem mol.xyz --task opt --preset standard --write-xyz opt.xyz\n\
         \tcalchem mol.xyz --task freq --preset standard               # Analytic Hessian IR frequencies + ZPE + G(298K)\n\
         \tcalchem mol.xyz --task tddft --preset standard --nstates 5  # UV-Vis excited states (add --write-g16-log td.log)\n\
         \tcalchem mol.xyz --preset multiwfn --write-fchk mol.fchk     # Export Gaussian v3 .fchk for WaveCraft / Multiwfn\n\n\
         Usage:\n\
         \tcalchem [options] <input.xyz|input.gjf|input.json>\n\
         \tcalchem [options] -i <input.xyz|input.gjf|input.json>\n\
         \tcalchem <doctor|demo|presets|init-examples>\n\n\
         One-Flag Scientific Presets (-p / --preset, overridable by any explicit flag):\n\
         \t-p, --preset <fast|standard|accurate|multiwfn|gold>\n\
         \t    fast      : r2SCAN-3c (def2-mTZVPP + RI-J + D4 + gCP, 5D) — rapid screening & conformers\n\
         \t    standard  : B3LYP-D3(BJ)/def2-SVP + RIJCOSX + 5D + fine grid — recommended daily DFT\n\
         \t    accurate  : B3LYP-D3(BJ)/def2-TZVP + RIJCOSX + 5D + ultrafine — publication energetics/spectra\n\
         \t    multiwfn  : B3LYP-D3(BJ)/6-31G(d,p) + 6D Cartesian + Direct 4c — WaveCraft / Multiwfn / G16 parity\n\
         \t    gold      : RI-CCSD(T)/cc-pVTZ + DF-SCF + 5D — coupled-cluster single-point benchmark\n\n\
         Task Selection:\n\
         \t--task <energy|grad|opt|mecp|ts|freq|tddft|adc2|nmr|epr|polar|charges|coupling|opv-params|conformers|neb|neb-ts|scan|aimd|vibronic|crystal-embed> (default: energy)\n\n\
         Electronic Structure Options:\n\
         \t--method <rks|uks|rhf|uhf|rmp2|ump2|ccsd|ccsd(t)|uccsd|uccsd(t)|dlpno-mp2|dlpno-ccsd|dlpno-ccsd(t)|casscf|nevpt2> (default: rks; auto-promotes to uks/uhf when mult >= 2)\n\
         \t--pno-tier <loose|normal|tight>     DLPNO truncation tier (default: normal)\n\
         \t--localize <pm|boys>                 DLPNO occupied localization: Pipek-Mezey or Foster-Boys (default: pm)\n\
         \t--xc <functional>                    (default: b3lyp; supports pbe, pbe0, blyp, bp86, tpss, tpssh, r2scan, r2scan-3c, m06-2x, camb3lyp, wb97x, wb97x-d, b2plyp)\n\
         \t--basis <basis>                      (default: sto-3g without --preset; supports 6-31G(d), 6-31G(d,p), 6-31+G(d,p), 6-311+G(d,p), def2-SVP, def2-SVPD, def2-TZVP, def2-mTZVPP, cc-pVDZ, cc-pVTZ, aug-cc-pVDZ, LANL2DZ)\n\
         \t--basis-file <path>                  Load custom basis/ECP from Gaussian .gbs or MolSSI BSE .json\n\
         \t--aux-basis <auto-jfit|def2-jfit-f|def2-mtzvpp-j>  Built-in RI-J auxiliary basis\n\
         \t--aux-basis-file <path>              Load auxiliary basis from Gaussian .gbs or MolSSI BSE .json\n\
         \t--spherical | --5d                   Pure spherical harmonic 5D/7F AO basis\n\
         \t--cartesian | --6d                   Cartesian 6D/10F AO basis (default without --preset)\n\
         \t--grid <coarse|medium|fine|ultrafine> (default: fine)\n\
         \t--rij / --no-rij                     Enable / disable RI-J Coulomb density fitting\n\
         \t--cosx / --rijcosx                   Enable COSX semi-numerical exchange (--rijcosx = --rij --cosx)\n\
         \t--cosx-grid <coarse|medium|tight>    COSX quadrature grid level (default: medium)\n\
         \t--df-scf | --rijk                    Enable fused DF-RHF/RI-JK (shared with RI-MP2/CCSD(T))\n\
         \t--direct / --stored                  Force Direct on-the-fly ERIs / stored ERIs\n\
         \t--gpu                                Enable native NVIDIA CUDA GPU acceleration\n\
         \t--threads <uint>                     Set CPU Rayon worker threads\n\
         \t--charge <int>  --mult <uint>        Override net molecular charge and spin multiplicity (2S+1)\n\
         \t--disp <d3bj|d4|none>                Grimme empirical dispersion correction\n\
         \t--rel <none|x2c|sfx2c-1e>            All-electron scalar relativistic SFX2C-1e\n\
         \t--scs-mp2  --frozen-core  --full-core  MP2/CCSD correlation controls\n\
         \t--cas-electrons <ne> --cas-orbitals <no> [--sa-states <N>] [--cas-active-indices <i,j,...>]\n\
         \t--max-iter <uint> --conv-e <float> --conv-d <float> --diis-max-vecs <2..64> --lindep <float>\n\n\
         Solvation, Excited States, Dynamics & Properties:\n\
         \t--solv <pcm|iefpcm|cpcm|smd> --solvent <water|chloroform|toluene|dmso|acetonitrile|thf|...>\n\
         \t--cav-radii <uff|bondi|smd>  --solv-eq  --solv-neq  --solv-clr (--clr)\n\
         \t--nstates <uint> --td-mode <tda|lr|adc2|sos-adc2> --td-approx <exact|ris> --spin <singlet|triplet|both>\n\
         \t--root <uint> --root-track --soc --hole-electron\n\
         \t--opt-max-cycles <uint> --max-force <F> --rms-force <F> --hessian <auto|analytic|numerical> --raman\n\
         \t--frag-split <N> [--cp]              Dimer electronic coupling / OPV reorganization parameters\n\
         \t--product <prod.xyz> [--nimages <N>] Reaction path CI-NEB (--task neb) / NEB-TS (--task neb-ts)\n\
         \t--scan-coord <bond:0,1:0.9:1.8:10>   Relaxed PES scan (--task scan, supports bond/angle/dihedral)\n\
         \t--md-steps <N> --md-dt <fs> --md-ensemble <nve|nvt> --md-temp <K> --traj-out <traj.xyz>\n\
         \t--max-conformers <N> --ewin <kcal> --rmsd-thresh <ang> --conformers-xyz <ens.xyz>\n\
         \t--cif <crystal.cif> [--crystal-radius <ang>] [--embed-charge <esp|cm5|mulliken|lowdin>]\n\
         \t--point-charges <pc.txt> [--pc-units <angstrom|bohr>]\n\
         \t--checkpoint <path>  --resume <path>  --frame <first|last|N>\n\n\
         Output & Ecosystem Interop (WaveCraft / Multiwfn / MolNova / MolForge):\n\
         \t--write-xyz, --opt-xyz <file.xyz>    Save final/optimized Cartesian coordinates (.xyz) for MolNova\n\
         \t--write-fchk <file.fchk>             Export Gaussian v3 .fchk for WaveCraft & Multiwfn (MO/ESP/RDG/ELF)\n\
         \t--write-nto-fchk <file.fchk>         Export Natural Transition Orbitals (.fchk) for --task tddft\n\
         \t--write-g16-log <file.log>           Export Gaussian 16 compatible TD-DFT .log for Multiwfn Function 18\n\
         \t--opv-out <file.json>                Export opv.qc_couplings.v1 JSON for DynaMol KMC transport\n\
         \t--json                               Emit structured machine-readable JSON to stdout\n\
         \t--qcschema <input.json>              Run MolSSI QCSchema AtomicInput JSON mode\n\
         \t--out <file>                         Atomically write human report or JSON (--json) to file\n\
         \t--doctor | --demo | --list-presets | --init-examples [dir]\n\
         \t-V, --version                        Show CalChem version\n\
         \t-h, --help                           Show this help message",
        ver = env!("CARGO_PKG_VERSION")
    );
}

pub(crate) fn print_presets() {
    println!(
        "CalChem Scientific Presets (--preset <name> or -p <name>)\n\
         ================================================================================\n\
         Preset      Expansion & Acceleration                                Best For\n\
         --------------------------------------------------------------------------------\n\
         fast        r2SCAN-3c (def2-mTZVPP + def2-mTZVPP/J RI-J + D4 + gCP) Rapid 3D pre-opt, conformer\n\
                     5D spherical, fine grid                                 ensembles, quick screening\n\n\
         standard    B3LYP-D3(BJ) / def2-SVP + RIJCOSX + 5D spherical        Recommended daily opt, freq,\n\
                     fine grid                                               TD-DFT, NMR, EPR, charges\n\n\
         accurate    B3LYP-D3(BJ) / def2-TZVP + RIJCOSX + 5D spherical       Publication energies, UV-Vis\n\
                     ultrafine grid                                          spectra, NMR shifts, OPV lambda\n\n\
         multiwfn    B3LYP-D3(BJ) / 6-31G(d,p) + 6D Cartesian + Direct 4c    1:1 Gaussian 16 / WaveCraft /\n\
                     fine grid (pair with --write-fchk mol.fchk)             Multiwfn HOMO-LUMO, ESP, IGMH\n\n\
         gold        RI-CCSD(T) / cc-pVTZ + DF-SCF + 5D spherical            Coupled-cluster benchmark\n\
                     frozen-core (single-point --task energy)                reaction & barrier energies\n\
         ================================================================================\n\
         Notes:\n\
         1. Any explicit CLI flag (e.g. '--preset standard --xc wb97x-d' or '--preset fast --gpu')\n\
            cleanly overrides that single parameter while keeping the rest of the preset.\n\
         2. Open-shell molecules (e.g. '--mult 2' radicals or '--mult 3' triplets) automatically\n\
            promote RKS -> UKS and RI-RCCSD(T) -> RI-UCCSD(T) unless '--method' is explicitly set."
    );
}

pub(crate) fn init_examples(target_dir: &Path) -> Result<(), String> {
    std::fs::create_dir_all(target_dir).map_err(|e| {
        format!(
            "Failed to create examples directory '{}': {e}",
            target_dir.display()
        )
    })?;
    let files: &[(&str, &str)] = &[
        ("01_water.xyz", SAMPLE_WATER_XYZ),
        ("02_formaldehyde.xyz", SAMPLE_FORMALDEHYDE_XYZ),
        ("03_ch3_radical.xyz", SAMPLE_CH3_RADICAL_XYZ),
        ("04_thiophene.xyz", SAMPLE_THIOPHENE_XYZ),
        ("05_water_dimer.xyz", SAMPLE_WATER_DIMER_XYZ),
        ("README.md", SAMPLE_EXAMPLES_README),
    ];
    for (name, content) in files {
        let path = target_dir.join(name);
        std::fs::write(&path, content)
            .map_err(|e| format!("Failed to write '{}': {e}", path.display()))?;
    }
    println!(
        "Created 5 sample molecules + quickstart recipes in '{}':",
        target_dir.display()
    );
    for (name, _) in files {
        println!("  - {}", target_dir.join(name).display());
    }
    println!("\nTry your first calculation right now:");
    println!(
        "  calchem \"{}\" --preset standard",
        target_dir.join("01_water.xyz").display()
    );
    println!(
        "  calchem \"{}\" --task opt --preset standard --write-xyz water_opt.xyz",
        target_dir.join("01_water.xyz").display()
    );
    println!(
        "  calchem \"{}\" --preset multiwfn --write-fchk water.fchk",
        target_dir.join("01_water.xyz").display()
    );
    Ok(())
}

pub(crate) fn prepare_demo_args(extra_args: &[String]) -> Result<(PathBuf, Vec<String>), String> {
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let demo_xyz = std::env::temp_dir().join(format!(
        "calchem_demo_h2o_{}_{}.xyz",
        std::process::id(),
        ts
    ));
    std::fs::write(&demo_xyz, SAMPLE_WATER_XYZ)
        .map_err(|e| format!("Failed to write temporary demo H2O geometry: {e}"))?;

    let norm = crate::args::normalize_raw_args(extra_args);
    let has_preset_or_basis = norm.iter().any(|a| {
        matches!(
            a.as_str(),
            "-p" | "--preset" | "--basis" | "--basis-file" | "--xc"
        )
    });
    let mut full = Vec::with_capacity(norm.len() + 4);
    full.push(demo_xyz.to_string_lossy().to_string());
    if !has_preset_or_basis {
        full.push("--preset".to_string());
        full.push("standard".to_string());
    }
    full.extend(norm);
    eprintln!(
        "[calchem demo] Running built-in Water (H2O) calculation ({})...",
        if has_preset_or_basis {
            "custom flags"
        } else {
            "--preset standard: B3LYP-D3(BJ)/def2-SVP RIJCOSX"
        }
    );
    Ok((demo_xyz, full))
}

pub(crate) fn run_doctor(as_json: bool) -> Result<(), String> {
    let version = env!("CARGO_PKG_VERSION");
    let os = std::env::consts::OS;
    let arch = std::env::consts::ARCH;
    let logical_cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let rayon_threads = rayon::current_num_threads();
    let gpu_disabled_env = std::env::var("CALCHEM_DISABLE_GPU").is_ok_and(|v| v == "1");
    let cuda_available = calchem_cuda::is_cuda_available();
    let cuda_mem = if cuda_available {
        calchem_cuda::get_cuda_memory_info().ok()
    } else {
        None
    };

    // Live <30 ms in-memory H2O RKS B3LYP/STO-3G sanity test
    let t0 = Instant::now();
    let atoms = vec![
        Atom::from_angstrom("O", [0.0, 0.0, 0.1173]).map_err(|e| e.to_string())?,
        Atom::from_angstrom("H", [0.0, 0.7572, -0.4692]).map_err(|e| e.to_string())?,
        Atom::from_angstrom("H", [0.0, -0.7572, -0.4692]).map_err(|e| e.to_string())?,
    ];
    let mol = Molecule::new(atoms, 0, 1);
    let basis = BasisSet::from_name("sto-3g", &mol).map_err(|e| e.to_string())?;
    let opts = ScfOptions::default();
    let wfn = calchem_scf::rks(&mol, &basis, XcFunctional::B3lyp, GridLevel::Coarse, &opts)
        .map_err(|e| format!("In-memory H2O SCF self-test failed: {e}"))?;
    let self_test_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let energy_ok = wfn.converged
        && wfn.total_energy_hartree.is_finite()
        && (wfn.total_energy_hartree - (-75.312)).abs() < 0.05;

    if !energy_ok {
        return Err(format!(
            "Doctor SCF self-test failed: converged={}, E={:.8} Eh",
            wfn.converged, wfn.total_energy_hartree
        ));
    }

    if as_json {
        let payload = serde_json::json!({
            "status": "healthy",
            "version": version,
            "os": os,
            "arch": arch,
            "logical_cpus": logical_cpus,
            "rayon_threads": rayon_threads,
            "cuda_available": cuda_available,
            "cuda_disabled_by_env": gpu_disabled_env,
            "cuda_free_bytes": cuda_mem.map(|(f, _)| f),
            "cuda_total_bytes": cuda_mem.map(|(_, t)| t),
            "self_test": {
                "system": "H2O RKS B3LYP/STO-3G",
                "converged": wfn.converged,
                "iterations": wfn.iterations,
                "energy_hartree": wfn.total_energy_hartree,
                "elapsed_ms": self_test_ms,
            }
        });
        let txt = serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?;
        println!("{txt}");
        return Ok(());
    }

    println!("======================================================================");
    println!("                    CALCHEM ENVIRONMENT DOCTOR                        ");
    println!("======================================================================");
    println!("Engine Version             : calchem_cli v{version}");
    println!("Platform / Architecture    : {os} / {arch}");
    println!("CPU Parallelism (Rayon)    : {rayon_threads} active worker threads ({logical_cpus} logical cores)");
    if cuda_available {
        if let Some((free_b, total_b)) = cuda_mem {
            println!(
                "NVIDIA CUDA Acceleration   : AVAILABLE ({:.2} GiB free / {:.2} GiB total VRAM; pass --gpu to enable)",
                free_b as f64 / (1024.0 * 1024.0 * 1024.0),
                total_b as f64 / (1024.0 * 1024.0 * 1024.0),
            );
        } else {
            println!("NVIDIA CUDA Acceleration   : AVAILABLE (pass --gpu to enable)");
        }
    } else if gpu_disabled_env {
        println!("NVIDIA CUDA Acceleration   : DISABLED (CALCHEM_DISABLE_GPU=1)");
    } else {
        println!("NVIDIA CUDA Acceleration   : CPU-ONLY MODE (no active CUDA device or CPU build; multi-core SIMD active)");
    }
    println!(
        "Live Quantum Self-Test     : PASS (H2O B3LYP/STO-3G converged in {} iters, E = {:.8} Eh, {:.1} ms)",
        wfn.iterations, wfn.total_energy_hartree, self_test_ms
    );
    println!("======================================================================");
    println!("Next Steps:");
    println!("  1. Run built-in H2O demo : calchem demo");
    println!("  2. Unpack 5 sample files : calchem init-examples ./examples");
    println!("  3. View 5 easy presets   : calchem presets");
    Ok(())
}

#[derive(Serialize)]
pub(crate) struct UnitsJson {
    pub(crate) energy: &'static str,
    pub(crate) coordinates: &'static str,
    pub(crate) gradient: &'static str,
    pub(crate) frequencies: &'static str,
    pub(crate) excitation_energy: &'static str,
    pub(crate) solvation_energy: &'static str,
}

#[derive(Serialize)]
pub(crate) struct JsonReport {
    pub(crate) status: &'static str,
    pub(crate) file: String,
    pub(crate) task: Task,
    pub(crate) method: Method,
    pub(crate) xc: String,
    pub(crate) basis: String,
    pub(crate) n_atoms: usize,
    pub(crate) n_ao: usize,
    pub(crate) n_mo: usize,
    pub(crate) lindep_dropped_modes: usize,
    pub(crate) threads: usize,
    pub(crate) initial_geometry_sha256: String,
    pub(crate) final_geometry_sha256: String,
    pub(crate) units: UnitsJson,
    pub(crate) timing_sec: TimingBreakdown,
    pub(crate) converged: bool,
    pub(crate) scf_iterations: usize,
    pub(crate) grid: Option<GridLevel>,
    pub(crate) direct_scf: bool,
    pub(crate) density_fitting: bool,
    pub(crate) cosx: bool,
    pub(crate) cosx_grid: &'static str,
    pub(crate) gpu_requested: bool,
    pub(crate) gpu_kernel_invocations: usize,
    pub(crate) gpu_fallback_invocations: usize,
    pub(crate) scf: ScfSummary,
    pub(crate) task_settings: serde_json::Value,
    pub(crate) energy_hartree: f64,
    pub(crate) electronic_energy_hartree: f64,
    pub(crate) nuclear_repulsion_hartree: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) dispersion_energy_hartree: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) gcp_energy_hartree: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) gradient_atomic_units: Option<Vec<[f64; 3]>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) max_gradient_atomic_units: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) rms_gradient_atomic_units: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) optimized_atoms: Option<Vec<OptimizedAtomJson>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) solvation_energy_kcal_mol: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) frequencies_cm1: Option<Vec<f64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) ir_intensities_km_mol: Option<Vec<f64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) zero_point_energy_hartree: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) gibbs_free_energy_hartree: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) excited_states: Option<Vec<ExcitedStateJson>>,
}

#[derive(Serialize)]
pub(crate) struct TimingBreakdown {
    pub(crate) parse_sec: f64,
    pub(crate) basis_sec: f64,
    pub(crate) grid_sec: f64,
    pub(crate) scf_sec: f64,
    pub(crate) post_scf_sec: f64,
    pub(crate) total_wall_sec: f64,
}

#[derive(Clone, Serialize)]
pub(crate) struct OptimizedAtomJson {
    pub(crate) symbol: String,
    pub(crate) x_angstrom: f64,
    pub(crate) y_angstrom: f64,
    pub(crate) z_angstrom: f64,
}

#[derive(Serialize)]
pub(crate) struct ExcitedStateJson {
    pub(crate) label: String,
    pub(crate) residual_norm_hartree: Option<f64>,
    pub(crate) multiplicity: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) s_squared: Option<f64>,
    pub(crate) dominant_transitions: Vec<calchem_tddft::OrbitalTransition>,
    pub(crate) state: usize,
    pub(crate) energy_ev: f64,
    pub(crate) wavelength_nm: f64,
    pub(crate) oscillator_strength: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) velocity_transition_dipole_au: Option<[f64; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) magnetic_transition_dipole_au: Option<[f64; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) rotatory_strength_len_cgs: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) rotatory_strength_vel_cgs: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) doubles_weight_percent: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) cis_energy_ev: Option<f64>,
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

pub(crate) fn write_text_atomic(path_str: &str, content: &str) -> Result<(), String> {
    let p = Path::new(path_str);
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
    std::fs::write(&tmp, content)
        .map_err(|e| format!("Failed to write temp output '{path_str}': {e}"))?;
    std::fs::rename(&tmp, p)
        .map_err(|e| format!("Failed to atomically move output to '{path_str}': {e}"))
}

pub(crate) fn write_xyz_atoms_atomic(
    path_str: &str,
    comment: &str,
    atoms: &[OptimizedAtomJson],
) -> Result<(), String> {
    let mut s = String::with_capacity(atoms.len() * 64 + 128);
    s.push_str(&format!("{}\n{}\n", atoms.len(), comment));
    for a in atoms {
        s.push_str(&format!(
            "{:<3} {:16.10} {:16.10} {:16.10}\n",
            a.symbol, a.x_angstrom, a.y_angstrom, a.z_angstrom
        ));
    }
    write_text_atomic(path_str, &s)
}

pub(crate) fn molecule_to_xyz_atoms(mol: &Molecule) -> Vec<OptimizedAtomJson> {
    mol.atoms
        .iter()
        .map(|a| OptimizedAtomJson {
            symbol: a.symbol.clone(),
            x_angstrom: a.position_bohr[0] * calchem_model::BOHR_TO_ANGSTROM,
            y_angstrom: a.position_bohr[1] * calchem_model::BOHR_TO_ANGSTROM,
            z_angstrom: a.position_bohr[2] * calchem_model::BOHR_TO_ANGSTROM,
        })
        .collect()
}

fn format_human_report(report: &JsonReport) -> String {
    let mut s = String::with_capacity(2048);
    s.push_str("\n======================================================================\n");
    s.push_str("                       CALCHEM QUANTUM RESULTS                        \n");
    s.push_str("======================================================================\n");
    let accel_tag = match (report.density_fitting, report.cosx, report.gpu_requested) {
        (true, true, true) => "RIJCOSX + CUDA GPU",
        (true, true, false) => "RIJCOSX",
        (true, false, true) => "RI-J/DF + CUDA GPU",
        (true, false, false) => "RI-J/DF",
        (false, true, true) => "COSX + CUDA GPU",
        (false, true, false) => "COSX",
        (false, false, true) => "Exact 4c + CUDA GPU",
        (false, false, false) => {
            if report.direct_scf {
                "Direct 4c"
            } else {
                "Stored 4c"
            }
        }
    };
    s.push_str(&format!(
        "Task / Model               : {:?} | {:?} ({}) / {} [{}]\n",
        report.task,
        report.method,
        report.xc.to_ascii_uppercase(),
        report.basis,
        accel_tag
    ));
    s.push_str(&format!(
        "System / Basis Dimension   : {} atoms | {} AOs ({} MOs) | {} threads\n",
        report.n_atoms, report.n_ao, report.n_mo, report.threads
    ));
    if report.gpu_requested {
        s.push_str(&format!(
            "CUDA GPU Telemetry         : {} kernel launches ({} CPU fallbacks)\n",
            report.gpu_kernel_invocations, report.gpu_fallback_invocations
        ));
    }
    if report.electronic_energy_hartree != 0.0 || report.nuclear_repulsion_hartree != 0.0 {
        s.push_str(&format!(
            "Final Electronic Energy    : {:.12} Hartree\n",
            report.electronic_energy_hartree
        ));
        s.push_str(&format!(
            "Nuclear Repulsion Energy   : {:.12} Hartree\n",
            report.nuclear_repulsion_hartree
        ));
    }
    if let Some(edisp) = report.dispersion_energy_hartree {
        s.push_str(&format!(
            "Empirical Dispersion       : {:.12} Hartree ({:+.4} kcal/mol)\n",
            edisp,
            edisp * 627.509_474_063
        ));
    }
    if let Some(egcp) = report.gcp_energy_hartree {
        s.push_str(&format!(
            "Geometric Counterpoise gCP : {:.12} Hartree\n",
            egcp
        ));
    }
    if let Some(esolv) = report.solvation_energy_kcal_mol {
        s.push_str(&format!(
            "Solvation Free Energy      : {:+.4} kcal/mol\n",
            esolv
        ));
    }
    s.push_str(&format!(
        "TOTAL MOLECULAR ENERGY     : {:.12} Hartree\n",
        report.energy_hartree
    ));
    s.push_str(&format!(
        "SCF Convergence Status     : {} ({} iterations)\n",
        if report.converged {
            "CONVERGED"
        } else {
            "NOT CONVERGED"
        },
        report.scf_iterations
    ));

    // Frontier Molecular Orbitals (HOMO / LUMO / Gap)
    if let (Some(homo_eh), Some(lumo_eh)) = (report.scf.homo_hartree, report.scf.lumo_hartree) {
        let gap_eh = lumo_eh - homo_eh;
        s.push_str("\n----------------------------------------------------------------------\n");
        s.push_str("                     FRONTIER MOLECULAR ORBITALS                      \n");
        s.push_str("----------------------------------------------------------------------\n");
        s.push_str(&format!(
            "HOMO Energy                : {:11.6} Eh  ({:10.4} eV)\n",
            homo_eh,
            homo_eh * HARTREE_TO_EV
        ));
        s.push_str(&format!(
            "LUMO Energy                : {:11.6} Eh  ({:10.4} eV)\n",
            lumo_eh,
            lumo_eh * HARTREE_TO_EV
        ));
        s.push_str(&format!(
            "HOMO-LUMO Gap              : {:11.6} Eh  ({:10.4} eV)\n",
            gap_eh,
            gap_eh * HARTREE_TO_EV
        ));
    }

    let ts = &report.task_settings;

    // Post-HF / Coupled-Cluster / Multi-Reference Correlation Breakdown
    if let Some(corr_kind) = ts.get("correlation").and_then(|v| v.as_str()) {
        s.push_str("\n----------------------------------------------------------------------\n");
        s.push_str("                     ELECTRON CORRELATION SUMMARY                     \n");
        s.push_str("----------------------------------------------------------------------\n");
        s.push_str(&format!("Correlation Model          : {corr_kind}\n"));
        if let Some(escf) = ts.get("e_scf_hartree").and_then(|v| v.as_f64()) {
            s.push_str(&format!("Reference SCF Energy       : {escf:.12} Hartree\n"));
        }
        if let Some(emp2) = ts.get("e_mp2_hartree").and_then(|v| v.as_f64()) {
            s.push_str(&format!("RI-MP2 Correlation         : {emp2:.12} Hartree\n"));
        }
        if let Some(escs) = ts.get("e_scs_mp2_hartree").and_then(|v| v.as_f64()) {
            s.push_str(&format!("RI-SCS-MP2 Correlation     : {escs:.12} Hartree\n"));
        }
        if let Some(ecc) = ts.get("e_ccsd_hartree").and_then(|v| v.as_f64()) {
            s.push_str(&format!("RI-CCSD Correlation        : {ecc:.12} Hartree\n"));
        }
        if let Some(et) = ts.get("e_triples_hartree").and_then(|v| v.as_f64()) {
            s.push_str(&format!("(T) Perturbative Triples   : {et:.12} Hartree\n"));
        }
        if let (Some(t1), Some(d1)) = (
            ts.get("t1_diagnostic").and_then(|v| v.as_f64()),
            ts.get("d1_diagnostic").and_then(|v| v.as_f64()),
        ) {
            let reliability = if t1 < 0.02 {
                "single-reference reliable (T1 < 0.02)"
            } else {
                "multi-reference character detected (consider CASSCF/NEVPT2)"
            };
            s.push_str(&format!(
                "T1 / D1 Diagnostics        : T1 = {t1:.5} | D1 = {d1:.5} ({reliability})\n"
            ));
        }
    }

    if let Some(mr_kind) = ts.get("multireference").and_then(|v| v.as_str()) {
        s.push_str("\n----------------------------------------------------------------------\n");
        s.push_str("                  CASSCF / SC-NEVPT2 ACTIVE SPACE                     \n");
        s.push_str("----------------------------------------------------------------------\n");
        let ne = ts.get("cas_electrons").and_then(|v| v.as_u64()).unwrap_or(0);
        let no = ts.get("cas_orbitals").and_then(|v| v.as_u64()).unwrap_or(0);
        s.push_str(&format!(
            "Method / Active Space      : {} | CAS({ne}e, {no}o)\n",
            mr_kind.to_ascii_uppercase()
        ));
        if let Some(noons) = ts.get("noons").and_then(|v| v.as_array()) {
            let formatted: Vec<String> = noons
                .iter()
                .filter_map(|v| v.as_f64())
                .map(|x| format!("{x:.4}"))
                .collect();
            s.push_str(&format!("Natural Orbital Occ (NOON) : [{}]\n", formatted.join(", ")));
        }
        if let Some(nev_states) = ts.get("nevpt2_states").and_then(|v| v.as_array()) {
            for st in nev_states {
                let idx = st.get("state_index").and_then(|v| v.as_u64()).unwrap_or(0);
                let etot = st.get("e_total_hartree").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let ept2 = st.get("e_pt2_hartree").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let ex_ev = st.get("excitation_ev").and_then(|v| v.as_f64()).unwrap_or(0.0);
                s.push_str(&format!(
                    "  State {idx:>2}: E_total = {etot:.10} Eh (E_PT2 = {ept2:.8} Eh, dE = {ex_ev:.4} eV)\n"
                ));
            }
        } else if let Some(cas_states) = ts.get("cas_states").and_then(|v| v.as_array()) {
            for st in cas_states {
                let idx = st.get("state_index").and_then(|v| v.as_u64()).unwrap_or(0);
                let ecas = st.get("energy_hartree").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let ex_ev = st.get("excitation_ev").and_then(|v| v.as_f64()).unwrap_or(0.0);
                s.push_str(&format!(
                    "  State {idx:>2}: E_CAS   = {ecas:.10} Eh (dE = {ex_ev:.4} eV)\n"
                ));
            }
        }
    }

    // Forces & Optimized / TS Coordinates
    if let (Some(max_g), Some(rms_g)) = (
        report.max_gradient_atomic_units,
        report.rms_gradient_atomic_units,
    ) {
        s.push_str("\n----------------------------------------------------------------------\n");
        if let Some(steps) = ts.get("steps").and_then(|v| v.as_u64()) {
            if let Some(imag) = ts.get("imaginary_frequency_cm").and_then(|v| v.as_f64()) {
                s.push_str(&format!(
                    "TS Saddle Converged in {steps} steps | Imaginary Mode = {imag:.2} cm^-1\n"
                ));
            } else {
                s.push_str(&format!("Geometry Converged in {steps} optimization steps\n"));
            }
        }
        s.push_str(&format!(
            "Max Force: {:.6e} Eh/Bohr | RMS Force: {:.6e} Eh/Bohr\n",
            max_g, rms_g
        ));
    }

    if let Some(ref atoms) = report.optimized_atoms {
        s.push_str("\n----------------------------------------------------------------------\n");
        s.push_str("               OPTIMIZED CARTESIAN COORDINATES (ANGSTROM)             \n");
        s.push_str("----------------------------------------------------------------------\n");
        s.push_str("  Atom   Symbol          X (A)             Y (A)             Z (A)\n");
        let show_n = atoms.len().min(60);
        for (idx, a) in atoms.iter().take(show_n).enumerate() {
            s.push_str(&format!(
                "  {:>4}     {:<3}    {:14.8}    {:14.8}    {:14.8}\n",
                idx + 1,
                a.symbol,
                a.x_angstrom,
                a.y_angstrom,
                a.z_angstrom
            ));
        }
        if atoms.len() > show_n {
            s.push_str(&format!(
                "  ... ({} more atoms omitted; pass --write-xyz opt.xyz to save full structure)\n",
                atoms.len() - show_n
            ));
        }
    }

    // Excited States (TD-DFT / ADC(2))
    if let Some(ref states) = report.excited_states {
        s.push_str("\n----------------------------------------------------------------------\n");
        s.push_str("                     EXCITED STATE SPECTRUM                           \n");
        s.push_str("----------------------------------------------------------------------\n");
        let has_s2 = states.iter().any(|st| st.s_squared.is_some());
        if has_s2 {
            s.push_str(
                " State     Energy (eV)     Wavelength (nm)     Oscillator Strength (f)    <S^2>\n",
            );
            for st in states {
                let s2_str = st
                    .s_squared
                    .map_or_else(|| "   -  ".to_string(), |v| format!("{v:.4}"));
                s.push_str(&format!(
                    "  {:>3}       {:8.4}           {:8.2}                 {:10.6}            {}\n",
                    st.label, st.energy_ev, st.wavelength_nm, st.oscillator_strength, s2_str
                ));
            }
        } else {
            s.push_str(
                " State     Energy (eV)     Wavelength (nm)     Oscillator Strength (f)\n",
            );
            for st in states {
                s.push_str(&format!(
                    "  {:>3}       {:8.4}           {:8.2}                 {:10.6}\n",
                    st.label, st.energy_ev, st.wavelength_nm, st.oscillator_strength
                ));
            }
        }
        if let Some(clr) = ts.get("clr_pcm") {
            if let (Some(lbl), Some(e_clr), Some(d_clr)) = (
                clr.get("state_label").and_then(|v| v.as_str()),
                clr.get("excitation_energy_clr_ev").and_then(|v| v.as_f64()),
                clr.get("clr_correction_ev").and_then(|v| v.as_f64()),
            ) {
                s.push_str(&format!(
                    "cLR-PCM State-Specific ({lbl}) : {e_clr:.4} eV (shift = {d_clr:+.4} eV)\n"
                ));
            }
        }
        if let Some(he) = ts.get("hole_electron") {
            if let (Some(d_ang), Some(sr), Some(t_ang)) = (
                he.get("d_index_angstrom").and_then(|v| v.as_f64()),
                he.get("sr_index").and_then(|v| v.as_f64()),
                he.get("t_index_angstrom").and_then(|v| v.as_f64()),
            ) {
                s.push_str(&format!(
                    "Hole-Electron Analysis     : D = {d_ang:.3} A | Sr = {sr:.4} | t = {t_ang:+.3} A\n"
                ));
            }
        }
    }

    // Vibrational Frequencies & Thermochemistry
    if let Some(ref freqs) = report.frequencies_cm1 {
        s.push_str("\n----------------------------------------------------------------------\n");
        s.push_str("                     HARMONIC VIBRATIONAL FREQUENCIES                 \n");
        s.push_str("----------------------------------------------------------------------\n");
        let raman_acts = ts
            .get("raman_activities_ang4_amu")
            .and_then(|v| v.as_array());
        let n_imag = freqs.iter().filter(|&&f| f < -1.0).count();
        for (i, f) in freqs.iter().enumerate() {
            let ir_opt = report
                .ir_intensities_km_mol
                .as_ref()
                .and_then(|v| v.get(i))
                .copied();
            let ram_opt = raman_acts.and_then(|v| v.get(i)).and_then(|v| v.as_f64());
            match (ir_opt, ram_opt) {
                (Some(ir), Some(ram)) => s.push_str(&format!(
                    " Mode {:03}: {:10.2} cm^-1  (IR: {:8.3} km/mol | Raman: {:8.3} A^4/amu)\n",
                    i + 1,
                    f,
                    ir,
                    ram
                )),
                (Some(ir), None) => s.push_str(&format!(
                    " Mode {:03}: {:10.2} cm^-1  (IR: {:8.3} km/mol)\n",
                    i + 1,
                    f,
                    ir
                )),
                _ => s.push_str(&format!(" Mode {:03}: {:10.2} cm^-1\n", i + 1, f)),
            }
        }
        s.push_str(&format!(
            "\nStationary Point Check     : {} imaginary frequency mode(s){}\n",
            n_imag,
            if n_imag == 0 {
                " (true local minimum)"
            } else if n_imag == 1 {
                " (first-order transition state saddle)"
            } else {
                " (higher-order saddle point)"
            }
        ));
        if let Some(zpe) = report.zero_point_energy_hartree {
            s.push_str(&format!(
                "Zero-Point Energy (ZPE)    : {:.6} Hartree ({:.2} kcal/mol)\n",
                zpe,
                zpe * 627.509_474_063
            ));
        }
        if let Some(g) = report.gibbs_free_energy_hartree {
            s.push_str(&format!(
                "Gibbs Free Energy G(298K)  : {:.6} Hartree\n",
                g
            ));
        }
    }

    // Atomic Charges (RESP / CM5 / Hirshfeld)
    if report.task == Task::Charges {
        if let (Some(resp), Some(cm5), Some(hirsh)) = (
            ts.get("resp_charges").and_then(|v| v.as_array()),
            ts.get("cm5_charges").and_then(|v| v.as_array()),
            ts.get("hirshfeld_charges").and_then(|v| v.as_array()),
        ) {
            s.push_str("\n----------------------------------------------------------------------\n");
            s.push_str("               POPULATION & ATOMIC CHARGES (e)                        \n");
            s.push_str("----------------------------------------------------------------------\n");
            s.push_str("  Atom        RESP (2-stage)          CM5             Hirshfeld\n");
            for idx in 0..resp.len() {
                let r = resp.get(idx).and_then(|v| v.as_f64()).unwrap_or(0.0);
                let c = cm5.get(idx).and_then(|v| v.as_f64()).unwrap_or(0.0);
                let h = hirsh.get(idx).and_then(|v| v.as_f64()).unwrap_or(0.0);
                s.push_str(&format!(
                    "  {:>4}        {:12.6}       {:12.6}       {:12.6}\n",
                    idx + 1,
                    r,
                    c,
                    h
                ));
            }
            if let Some(rrms) = ts.get("esp_rrms").and_then(|v| v.as_f64()) {
                s.push_str(&format!("ESP Fit Relative RMS (RRMS): {rrms:.6}\n"));
            }
        }
    }

    // Static Polarizability
    if report.task == Task::Polar {
        if let (Some(iso_au), Some(iso_ang), Some(aniso_au)) = (
            ts.get("isotropic_au").and_then(|v| v.as_f64()),
            ts.get("isotropic_ang3").and_then(|v| v.as_f64()),
            ts.get("anisotropic_au").and_then(|v| v.as_f64()),
        ) {
            s.push_str("\n----------------------------------------------------------------------\n");
            s.push_str("                  STATIC DIPOLE POLARIZABILITY                        \n");
            s.push_str("----------------------------------------------------------------------\n");
            s.push_str(&format!(
                "Isotropic Polarizability   : {iso_au:.4} a.u. ({iso_ang:.4} A^3)\n"
            ));
            s.push_str(&format!("Anisotropic Polarizability : {aniso_au:.4} a.u.\n"));
        }
    }

    // GIAO NMR Shieldings
    if report.task == Task::Nmr {
        if let Some(atoms) = ts.get("atoms").and_then(|v| v.as_array()) {
            s.push_str("\n----------------------------------------------------------------------\n");
            s.push_str("               GIAO NMR MAGNETIC SHIELDING TENSORS                    \n");
            s.push_str("----------------------------------------------------------------------\n");
            s.push_str("  Atom   Symbol     Isotropic Shielding (ppm)     Anisotropy (ppm)\n");
            for item in atoms {
                let idx = item
                    .get("atom_index")
                    .and_then(|v| v.as_u64())
                    .map(|k| k + 1)
                    .unwrap_or(0);
                let sym = item.get("symbol").and_then(|v| v.as_str()).unwrap_or("?");
                let iso = item
                    .get("isotropic_ppm")
                    .or_else(|| item.get("isotropic"))
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0);
                let aniso = item
                    .get("anisotropy_ppm")
                    .or_else(|| item.get("anisotropy"))
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0);
                s.push_str(&format!(
                    "  {:>4}     {:<3}             {:12.4}             {:12.4}\n",
                    idx, sym, iso, aniso
                ));
            }
        }
    }

    // EPR g-Tensor & Hyperfine Couplings
    if report.task == Task::Epr {
        s.push_str("\n----------------------------------------------------------------------\n");
        s.push_str("               EPR g-TENSOR & HYPERFINE A-TENSORS                     \n");
        s.push_str("----------------------------------------------------------------------\n");
        if let Some(gt) = ts.get("g_tensor") {
            let g_iso = gt.get("g_iso").and_then(|v| v.as_f64()).unwrap_or(2.002319);
            let dg_ppm = gt
                .get("delta_g_iso_ppm")
                .and_then(|v| v.as_f64())
                .unwrap_or((g_iso - 2.002_319_3) * 1e6);
            s.push_str(&format!(
                "Isotropic g-factor         : {g_iso:.7} (shift = {dg_ppm:+.1} ppm)\n"
            ));
            if let Some(pv) = gt.get("principal_values").and_then(|v| v.as_array()) {
                let vals: Vec<String> = pv
                    .iter()
                    .filter_map(|v| v.as_f64())
                    .map(|x| format!("{x:.6}"))
                    .collect();
                if !vals.is_empty() {
                    s.push_str(&format!("Principal g-values         : [{}]\n", vals.join(", ")));
                }
            }
        }
        if let Some(hfcs) = ts.get("hyperfine_couplings").and_then(|v| v.as_array()) {
            s.push_str("  Atom   Isotope        A_iso (MHz)        A_iso (Gauss)\n");
            for h in hfcs {
                let idx = h
                    .get("atom_index")
                    .and_then(|v| v.as_u64())
                    .map(|k| k + 1)
                    .unwrap_or(0);
                let iso_lbl = h
                    .get("isotope")
                    .or_else(|| h.get("symbol"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("?");
                let a_mhz = h
                    .get("a_iso_mhz")
                    .or_else(|| h.get("isotropic_mhz"))
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0);
                let a_gauss = h
                    .get("a_iso_gauss")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(a_mhz / 2.802_495);
                s.push_str(&format!(
                    "  {:>4}   {:<8}       {:11.4}          {:11.4}\n",
                    idx, iso_lbl, a_mhz, a_gauss
                ));
            }
        }
    }

    // Electronic Coupling & OPV Parameters
    if report.task == Task::Coupling {
        s.push_str("\n----------------------------------------------------------------------\n");
        s.push_str("                  DIMER ELECTRONIC COUPLING (MARCUS V_DA)             \n");
        s.push_str("----------------------------------------------------------------------\n");
        if let Some(hc) = ts.get("hole_coupling") {
            if let Some(vh) = hc.get("abs_v_da_mev").and_then(|v| v.as_f64()) {
                s.push_str(&format!("Hole Transfer |V_h| (HOMO) : {vh:.3} meV\n"));
            }
        }
        if let Some(ec) = ts.get("electron_coupling") {
            if let Some(ve) = ec.get("abs_v_da_mev").and_then(|v| v.as_f64()) {
                s.push_str(&format!("Elec Transfer |V_e| (LUMO) : {ve:.3} meV\n"));
            }
        }
    } else if report.task == Task::OpvParams {
        s.push_str("\n----------------------------------------------------------------------\n");
        s.push_str("               OPV CHARGE-TRANSPORT PARAMETERS (MARCUS)               \n");
        s.push_str("----------------------------------------------------------------------\n");
        if let Some(lh) = ts.get("lambda_h_ev").and_then(|v| v.as_f64()) {
            s.push_str(&format!("Hole Reorganization (lambda_h)     : {lh:.4} eV\n"));
        }
        if let Some(le) = ts.get("lambda_e_ev").and_then(|v| v.as_f64()) {
            s.push_str(&format!("Electron Reorganization (lambda_e) : {le:.4} eV\n"));
        }
        if let Some(vh) = ts.get("v_hole_mev").and_then(|v| v.as_f64()) {
            s.push_str(&format!("Dimer Hole Coupling |V_h|          : {vh:.3} meV\n"));
        }
        if let Some(ve) = ts.get("v_electron_mev").and_then(|v| v.as_f64()) {
            s.push_str(&format!("Dimer Electron Coupling |V_e|      : {ve:.3} meV\n"));
        }
    }

    // Reaction Paths / Conformers / AIMD
    if matches!(report.task, Task::Neb | Task::NebTs) {
        s.push_str("\n----------------------------------------------------------------------\n");
        s.push_str("                  CI-NEB / NEB-TS REACTION BARRIER                    \n");
        s.push_str("----------------------------------------------------------------------\n");
        if let (Some(bf), Some(br)) = (
            ts.get("neb_barrier_forward_kcal_mol").and_then(|v| v.as_f64()),
            ts.get("neb_barrier_reverse_kcal_mol").and_then(|v| v.as_f64()),
        ) {
            s.push_str(&format!(
                "CI-NEB Barrier (Fwd / Rev) : {bf:.3} kcal/mol  /  {br:.3} kcal/mol\n"
            ));
        }
        if let (Some(tbf), Some(tbr)) = (
            ts.get("ts_barrier_forward_kcal_mol").and_then(|v| v.as_f64()),
            ts.get("ts_barrier_reverse_kcal_mol").and_then(|v| v.as_f64()),
        ) {
            s.push_str(&format!(
                "Refined TS Barrier         : {tbf:.3} kcal/mol  /  {tbr:.3} kcal/mol\n"
            ));
        }
    } else if report.task == Task::Scan {
        if let (Some(npts), Some(bar)) = (
            ts.get("n_points").and_then(|v| v.as_u64()),
            ts.get("barrier_kcal_mol").and_then(|v| v.as_f64()),
        ) {
            s.push_str("\n----------------------------------------------------------------------\n");
            s.push_str(&format!(
                "Relaxed PES Scan           : {npts} points | Max Relative Barrier = {bar:.3} kcal/mol\n"
            ));
        }
    } else if report.task == Task::Aimd {
        if let (Some(steps), Some(t_mean), Some(drift)) = (
            ts.get("steps_completed").and_then(|v| v.as_u64()),
            ts.get("mean_temperature_k").and_then(|v| v.as_f64()),
            ts.get("max_abs_drift_hartree").and_then(|v| v.as_f64()),
        ) {
            s.push_str("\n----------------------------------------------------------------------\n");
            s.push_str(&format!(
                "Ab Initio MD Trajectory    : {steps} steps | <T> = {t_mean:.2} K | Max |dE| = {drift:.3e} Eh\n"
            ));
        }
    } else if report.task == Task::Conformers {
        if let Some(confs) = ts.get("conformers").and_then(|v| v.as_array()) {
            s.push_str("\n----------------------------------------------------------------------\n");
            s.push_str("                  BOLTZMANN CONFORMER ENSEMBLE                        \n");
            s.push_str("----------------------------------------------------------------------\n");
            for (idx, c) in confs.iter().take(10).enumerate() {
                let rel = c
                    .get("rel_energy_kcal_mol")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0);
                let bw = c
                    .get("boltzmann_weight")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0);
                s.push_str(&format!(
                    "  Conformer #{:<2} : +{rel:6.3} kcal/mol  (Boltzmann weight: {:5.1}%)\n",
                    idx + 1,
                    bw * 100.0
                ));
            }
        }
    }

    // Exported files summary
    let mut exports: Vec<(&str, &str)> = Vec::new();
    for (key, label) in [
        ("xyz_path", "Cartesian Geometry (.xyz)"),
        ("fchk_path", "Gaussian v3 Wavefunction (.fchk)"),
        ("nto_fchk_path", "Natural Transition Orbitals (.fchk)"),
        ("g16_log_path", "Gaussian TD-DFT Spectrum (.log)"),
        ("traj_xyz_path", "Trajectory / Path (.xyz)"),
    ] {
        if let Some(p) = ts.get(key).and_then(|v| v.as_str()) {
            exports.push((label, p));
        }
    }
    if !exports.is_empty() {
        s.push_str("\n----------------------------------------------------------------------\n");
        s.push_str("                     EXPORTED FILES & NEXT STEPS                      \n");
        s.push_str("----------------------------------------------------------------------\n");
        for (lbl, p) in &exports {
            s.push_str(&format!("  * {lbl:<35}: {p}\n"));
        }
        if exports.iter().any(|(_, p)| p.ends_with(".fchk")) {
            s.push_str("  Tip: Open .fchk directly in WaveCraft or Multiwfn for HOMO/LUMO, ESP & IGMH!\n");
        }
    }

    s.push_str("======================================================================\n");
    s.push_str(&format!(
        "Total Wall-Clock Runtime   : {:.4} seconds\n",
        report.timing_sec.total_wall_sec
    ));
    s.push_str("======================================================================\n");
    s
}

pub(crate) fn emit_output(
    report: &JsonReport,
    as_json: bool,
    out_file: Option<&str>,
) -> Result<(), String> {
    let out_str = if as_json {
        serde_json::to_string_pretty(report).map_err(|e| format!("JSON serialization error: {e}"))?
    } else {
        format_human_report(report)
    };

    println!("{out_str}");
    if let Some(path) = out_file {
        write_text_atomic(path, &out_str)?;
    }
    Ok(())
}
