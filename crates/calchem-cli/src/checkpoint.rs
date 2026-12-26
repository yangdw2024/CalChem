use super::CliArgs;
use calchem_model::{CalcError, Molecule, ScfSummary, ScfWavefunction, UhfWavefunction};
use calchem_opt::{OptCheckpoint, OptObserver, OptOptions, OptStep};
use calchem_scf::InitialGuess;
use calchem_tensor::Matrix2D;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs;
use std::io::{BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Deterministic bit-level SHA-256 fingerprint of molecular geometry, charge, and multiplicity.
pub fn geometry_sha256(mol: &Molecule) -> String {
    let mut hash = Sha256::new();
    hash.update(mol.charge.to_le_bytes());
    hash.update((mol.multiplicity as u64).to_le_bytes());
    hash.update((mol.atoms.len() as u64).to_le_bytes());
    for a in &mol.atoms {
        hash.update(a.symbol.as_bytes());
        hash.update([0u8, a.z]);
        for &c in &a.position_bohr {
            hash.update(c.to_bits().to_le_bytes());
        }
    }
    format!("{:x}", hash.finalize())
}

fn hash_env_overrides(hash: &mut Sha256) -> Result<(), String> {
    for key in [
        "CALCHEM_AUTO_AUX_MAX_L",
        "CALCHEM_DIRECT_THRESH",
        "CALCHEM_AUX_BASIS",
        "CALCHEM_AUX_PROFILE",
        "CALCHEM_STREAM_GRID",
    ] {
        hash.update(serde_json::to_vec(&(key, std::env::var(key).ok())).map_err(|e| e.to_string())?);
    }
    Ok(())
}

pub(super) fn freq_fingerprint(
    cli: &CliArgs,
    mol: &Molecule,
    freq_opts: &calchem_vib::FreqOptions,
) -> Result<String, String> {
    let mut hash = Sha256::new();
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    hash.update(fs::read(exe).map_err(|e| e.to_string())?);
    hash.update(
        serde_json::to_vec(&(
            mol,
            &cli.basis,
            &cli.method,
            &cli.xc,
            &cli.dispersion,
            &cli.jfit_basis,
            cli.spherical,
            cli.is_r2scan3c,
            freq_opts,
        ))
        .map_err(|e| e.to_string())?,
    );
    hash_env_overrides(&mut hash)?;
    Ok(format!("{:x}", hash.finalize()))
}

#[derive(Serialize, Deserialize)]
struct FileCheckpoint {
    model: String,
    state: OptCheckpoint,
}

pub struct Progress {
    path: Option<PathBuf>,
    model: String,
    start_time: Instant,
    last_saved: Option<(usize, f64, f64)>,
}

impl Progress {
    pub(super) fn new(cli: &CliArgs, mol: &Molecule, options: &OptOptions) -> Result<Self, String> {
        let path = cli
            .checkpoint
            .clone()
            .or_else(|| cli.resume.clone())
            .or_else(|| cli.out_path.as_ref().map(|p| format!("{p}.checkpoint.json")))
            .map(PathBuf::from);
        if path.as_deref().is_some_and(|p| {
            cli.out_path
                .as_deref()
                .is_some_and(|out| p == Path::new(out))
                || p == Path::new(&cli.input_path)
        }) {
            return Err("Checkpoint path must be separate from input and output".into());
        }
        let mut config = options.clone();
        config.max_steps = 0; // A restart may extend the step budget.
        let mut hash = Sha256::new();
        if path.is_some() {
            let exe = std::env::current_exe().map_err(|e| e.to_string())?;
            hash.update(fs::read(exe).map_err(|e| e.to_string())?);
            hash.update(serde_json::to_vec(&(mol, &cli.basis, &config)).map_err(|e| e.to_string())?);
            hash_env_overrides(&mut hash)?;
        }
        Ok(Self {
            path,
            model: format!("{:x}", hash.finalize()),
            start_time: Instant::now(),
            last_saved: None,
        })
    }

    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    pub fn last_saved(&self) -> Option<(usize, f64, f64)> {
        self.last_saved
    }

    pub fn load(&self, path: Option<&str>) -> Result<Option<OptCheckpoint>, String> {
        let Some(p) = path else { return Ok(None) };
        let f = fs::File::open(p).map_err(|e| format!("Cannot open checkpoint {p}: {e}"))?;
        let checkpoint: FileCheckpoint = serde_json::from_reader(BufReader::new(f))
            .map_err(|e| format!("Invalid checkpoint {p}: {e}"))?;
        if self.model != checkpoint.model {
            return Err("Checkpoint binary, initial molecule or calculation settings differ".into());
        }
        Ok(Some(checkpoint.state))
    }
}

impl OptObserver for Progress {
    fn step(
        &mut self,
        mol: &Molecule,
        h: &Matrix2D,
        history: &[OptStep],
        gradient: &[[f64; 3]],
        scf: Option<&ScfSummary>,
    ) -> Result<(), CalcError> {
        let last = history
            .last()
            .ok_or_else(|| CalcError::Internal("Missing optimizer history".into()))?;
        let elapsed = self.start_time.elapsed().as_secs_f64();
        eprintln!(
            "opt step={} E={:.12} max_force={:.4e} rms_force={:.4e} max_disp={:.4e} rms_disp={:.4e} scf_iter={} trials={} alpha={:.4e} elapsed={:.2}s",
            last.step,
            last.energy_hartree,
            last.max_force,
            last.rms_force,
            last.max_displacement,
            last.rms_displacement,
            last.scf_iterations,
            last.line_search_trials,
            last.step_alpha,
            elapsed
        );
        self.last_saved = Some((last.step, last.energy_hartree, last.max_force));
        let Some(p) = &self.path else { return Ok(()) };
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| {
                    CalcError::Internal(format!(
                        "Cannot create checkpoint dir {}: {e}",
                        parent.display()
                    ))
                })?;
            }
        }
        let state = OptCheckpoint {
            molecule: mol.clone(),
            inverse_hessian: h.data.clone(),
            history: history.to_vec(),
            gradient: gradient.to_vec(),
            final_scf: scf.cloned(),
        };
        let tmp = p.with_file_name(format!(
            "{}.{}.tmp",
            p.file_name().unwrap_or_default().to_string_lossy(),
            std::process::id()
        ));
        let save = || -> std::io::Result<()> {
            let file = fs::File::create(&tmp)?;
            let mut writer = BufWriter::new(file);
            serde_json::to_writer(
                &mut writer,
                &FileCheckpoint {
                    model: self.model.clone(),
                    state,
                },
            )?;
            writer.flush()?;
            writer.get_ref().sync_all()?;
            drop(writer);
            fs::rename(&tmp, p)
        };
        save().map_err(|e| {
            CalcError::Internal(format!("Cannot write checkpoint {}: {e}", p.display()))
        })
    }

    fn trial(
        &mut self,
        step: usize,
        attempt: usize,
        alpha: f64,
        result: Result<f64, &CalcError>,
        accepted: bool,
    ) {
        match result {
            Ok(energy) => eprintln!(
                "opt step={step} trial={attempt} alpha={alpha:.4e} E={energy:.12} accepted={accepted}"
            ),
            Err(e) => eprintln!("opt step={step} trial={attempt} alpha={alpha:.4e} error={e}"),
        }
    }
}

pub const CKPT_SCHEMA_VERSION: u32 = 1;

/// Deterministic model fingerprint for SCF / CPKS / TDDFT checkpoints (excludes step budget & GPU flag
/// so a Colab/workstation disconnect can seamlessly resume on a different GPU or thread count).
pub(super) fn scf_model_fingerprint(
    cli: &CliArgs,
    mol: &Molecule,
    n_ao: usize,
) -> Result<String, String> {
    let mut hash = Sha256::new();
    hash.update(
        serde_json::to_vec(&(
            (
                CKPT_SCHEMA_VERSION,
                geometry_sha256(mol),
                n_ao,
                &cli.method,
                &cli.xc,
                &cli.basis,
                &cli.grid,
                cli.spherical,
                cli.is_r2scan3c,
            ),
            (
                cli.rij,
                cli.cosx,
                cli.cosx_grid.as_str(),
                &cli.jfit_basis,
                cli.direct,
                &cli.solv_model,
                &cli.solvent,
                &cli.cav_radii,
                &cli.dispersion,
            ),
        ))
        .map_err(|e| e.to_string())?,
    );
    hash_env_overrides(&mut hash)?;
    Ok(format!("{:x}", hash.finalize()))
}

/// Resolves a checkpoint file path from either a directory or a `.json` file path.
pub fn resolve_ckpt_path(base: &str, filename: &str) -> PathBuf {
    let p = Path::new(base);
    if p.extension().is_some_and(|e| e.eq_ignore_ascii_case("json")) {
        if filename == "scf.checkpoint.json" {
            p.to_path_buf()
        } else {
            p.with_file_name(format!(
                "{}.{}",
                p.file_stem().unwrap_or_default().to_string_lossy(),
                filename
            ))
        }
    } else {
        p.join(filename)
    }
}

/// Atomically writes a JSON checkpoint via temp file + `sync_all()` + `rename()`.
pub fn write_json_atomic<T: Serialize>(path: &Path, value: &T) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Cannot create checkpoint dir {}: {e}", parent.display()))?;
        }
    }
    let tmp = path.with_file_name(format!(
        "{}.{}.tmp",
        path.file_name().unwrap_or_default().to_string_lossy(),
        std::process::id()
    ));
    let write_res = (|| -> std::io::Result<()> {
        let file = fs::File::create(&tmp)?;
        let mut writer = BufWriter::new(file);
        serde_json::to_writer(&mut writer, value)?;
        writer.flush()?;
        writer.get_ref().sync_all()?;
        drop(writer);
        fs::rename(&tmp, path)
    })();
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(format!("Cannot write checkpoint {}: {e}", path.display()));
    }
    Ok(())
}

/// Reusable SCF checkpoint payload supporting both partial warm-start and full post-SCF skip.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScfCheckpoint {
    pub schema_version: u32,
    pub model_fingerprint: String,
    pub geometry_sha256: String,
    pub method: String,
    pub xc: String,
    pub basis: String,
    pub n_ao: usize,
    pub n_mo: usize,
    pub converged: bool,
    pub iteration: usize,
    pub energy_hartree: f64,
    pub electronic_energy_hartree: f64,
    pub nuclear_repulsion_hartree: f64,
    pub density_alpha: Vec<f64>,
    #[serde(default)]
    pub density_beta: Option<Vec<f64>>,
    #[serde(default)]
    pub mo_coefficients: Option<Vec<f64>>,
    #[serde(default)]
    pub mo_energies: Option<Vec<f64>>,
    #[serde(default)]
    pub mo_occupations: Option<Vec<f64>>,
    #[serde(default)]
    pub restricted_wfn: Option<ScfWavefunction>,
    #[serde(default)]
    pub unrestricted_wfn: Option<UhfWavefunction>,
}

impl ScfCheckpoint {
    pub fn from_restricted(
        model_fingerprint: String,
        geometry_sha256: String,
        method: String,
        xc: String,
        basis: String,
        wf: &ScfWavefunction,
    ) -> Self {
        Self {
            schema_version: CKPT_SCHEMA_VERSION,
            model_fingerprint,
            geometry_sha256,
            method,
            xc,
            basis,
            n_ao: wf.n_ao,
            n_mo: wf.n_mo,
            converged: wf.converged,
            iteration: wf.iterations,
            energy_hartree: wf.total_energy_hartree,
            electronic_energy_hartree: wf.electronic_energy_hartree,
            nuclear_repulsion_hartree: wf.nuclear_repulsion_hartree,
            density_alpha: wf.density_alpha.clone(),
            density_beta: wf.density_beta.clone(),
            mo_coefficients: Some(wf.mo_coefficients.clone()),
            mo_energies: Some(wf.mo_energies.clone()),
            mo_occupations: Some(wf.mo_occupations.clone()),
            restricted_wfn: Some(wf.clone()),
            unrestricted_wfn: None,
        }
    }

    pub fn from_unrestricted(
        model_fingerprint: String,
        geometry_sha256: String,
        method: String,
        xc: String,
        basis: String,
        wf: &UhfWavefunction,
    ) -> Self {
        Self {
            schema_version: CKPT_SCHEMA_VERSION,
            model_fingerprint,
            geometry_sha256,
            method,
            xc,
            basis,
            n_ao: wf.n_ao,
            n_mo: wf.n_mo(),
            converged: wf.converged,
            iteration: wf.iterations,
            energy_hartree: wf.total_energy_hartree,
            electronic_energy_hartree: wf.electronic_energy_hartree,
            nuclear_repulsion_hartree: wf.nuclear_repulsion_hartree,
            density_alpha: wf.density_alpha.clone(),
            density_beta: Some(wf.density_beta.clone()),
            mo_coefficients: Some(wf.mo_coefficients_alpha.clone()),
            mo_energies: Some(wf.mo_energies_alpha.clone()),
            mo_occupations: None,
            restricted_wfn: None,
            unrestricted_wfn: Some(wf.clone()),
        }
    }

    pub fn to_initial_guess(&self) -> Option<InitialGuess> {
        if let Some(ref wf) = self.unrestricted_wfn {
            return Some(InitialGuess::Unrestricted {
                n_ao: wf.n_ao,
                mo_alpha: wf.mo_coefficients_alpha.clone(),
                mo_beta: wf.mo_coefficients_beta.clone(),
            });
        }
        if let Some(ref c) = self.mo_coefficients {
            if self.density_beta.is_none() {
                return Some(InitialGuess::Restricted {
                    n_ao: self.n_ao,
                    mo_coefficients: c.clone(),
                });
            }
        }
        None
    }

    #[allow(dead_code)]
    pub fn summary(&self) -> Option<ScfSummary> {
        if let Some(ref wf) = self.restricted_wfn {
            return Some(ScfSummary::from(wf));
        }
        if let Some(ref wf) = self.unrestricted_wfn {
            return Some(ScfSummary::from(wf));
        }
        None
    }
}

pub fn load_scf_checkpoint(
    path: &Path,
    expected_model: &str,
    expected_geom: &str,
) -> Result<ScfCheckpoint, String> {
    let f = fs::File::open(path)
        .map_err(|e| format!("Cannot open SCF checkpoint {}: {e}", path.display()))?;
    let ckpt: ScfCheckpoint = serde_json::from_reader(BufReader::new(f))
        .map_err(|e| format!("Invalid SCF checkpoint {}: {e}", path.display()))?;
    if ckpt.schema_version != CKPT_SCHEMA_VERSION {
        return Err(format!(
            "SCF checkpoint schema mismatch: got {}, expected {}",
            ckpt.schema_version, CKPT_SCHEMA_VERSION
        ));
    }
    if ckpt.geometry_sha256 != expected_geom {
        return Err(format!(
            "SCF checkpoint geometry_sha256 mismatch (ckpt={}, current={})",
            ckpt.geometry_sha256, expected_geom
        ));
    }
    if ckpt.model_fingerprint != expected_model {
        return Err(format!(
            "SCF checkpoint model_fingerprint mismatch (ckpt={}, current={})",
            ckpt.model_fingerprint, expected_model
        ));
    }
    Ok(ckpt)
}

/// Atomic checkpoint for closed-shell CPKS linear response (`polar` / `nmr`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CpksCheckpoint {
    pub schema_version: u32,
    pub model_fingerprint: String,
    pub geometry_sha256: String,
    pub kind: String,
    pub n_ao: usize,
    pub n_mo: usize,
    pub iteration: usize,
    pub max_residual_inf: f64,
    pub converged: bool,
    pub u_vecs: Vec<Vec<f64>>,
}

pub fn load_cpks_checkpoint(
    path: &Path,
    expected_model: &str,
    expected_geom: &str,
    expected_kind: &str,
) -> Result<Option<CpksCheckpoint>, String> {
    if !path.exists() {
        return Ok(None);
    }
    let f = fs::File::open(path)
        .map_err(|e| format!("Cannot open CPKS checkpoint {}: {e}", path.display()))?;
    let ckpt: CpksCheckpoint = serde_json::from_reader(BufReader::new(f))
        .map_err(|e| format!("Invalid CPKS checkpoint {}: {e}", path.display()))?;
    if ckpt.schema_version != CKPT_SCHEMA_VERSION {
        return Err(format!(
            "CPKS checkpoint schema mismatch: got {}, expected {}",
            ckpt.schema_version, CKPT_SCHEMA_VERSION
        ));
    }
    if ckpt.geometry_sha256 != expected_geom {
        return Err(format!(
            "CPKS checkpoint geometry_sha256 mismatch (ckpt={}, current={})",
            ckpt.geometry_sha256, expected_geom
        ));
    }
    if ckpt.model_fingerprint != expected_model {
        return Err(format!(
            "CPKS checkpoint model_fingerprint mismatch (ckpt={}, current={})",
            ckpt.model_fingerprint, expected_model
        ));
    }
    if ckpt.kind != expected_kind {
        return Err(format!(
            "CPKS checkpoint kind mismatch (ckpt={}, current={})",
            ckpt.kind, expected_kind
        ));
    }
    Ok(Some(ckpt))
}

/// Atomic checkpoint for converged/partial TDDFT excitation spectra.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TddftCheckpoint {
    pub schema_version: u32,
    pub model_fingerprint: String,
    pub geometry_sha256: String,
    pub n_states: usize,
    pub tda: bool,
    pub converged: bool,
    pub energies_ev: Vec<f64>,
    pub oscillator_strengths: Vec<f64>,
    pub states_json: serde_json::Value,
}

/// Reserved checkpoint loader for converged/partial TDDFT excitation spectra
/// (exercised by unit tests; CLI TDDFT currently resumes SCF only).
#[allow(dead_code)]
pub fn load_tddft_checkpoint(
    path: &Path,
    expected_model: &str,
    expected_geom: &str,
    expected_n_states: usize,
    expected_tda: bool,
) -> Result<Option<TddftCheckpoint>, String> {
    if !path.exists() {
        return Ok(None);
    }
    let f = fs::File::open(path)
        .map_err(|e| format!("Cannot open TDDFT checkpoint {}: {e}", path.display()))?;
    let ckpt: TddftCheckpoint = serde_json::from_reader(BufReader::new(f))
        .map_err(|e| format!("Invalid TDDFT checkpoint {}: {e}", path.display()))?;
    if ckpt.schema_version != CKPT_SCHEMA_VERSION {
        return Err(format!(
            "TDDFT checkpoint schema mismatch: got {}, expected {}",
            ckpt.schema_version, CKPT_SCHEMA_VERSION
        ));
    }
    if ckpt.geometry_sha256 != expected_geom {
        return Err(format!(
            "TDDFT checkpoint geometry_sha256 mismatch (ckpt={}, current={})",
            ckpt.geometry_sha256, expected_geom
        ));
    }
    if ckpt.model_fingerprint != expected_model {
        return Err(format!(
            "TDDFT checkpoint model_fingerprint mismatch (ckpt={}, current={})",
            ckpt.model_fingerprint, expected_model
        ));
    }
    if ckpt.n_states != expected_n_states || ckpt.tda != expected_tda {
        return Err(format!(
            "TDDFT checkpoint options mismatch (ckpt n_states={} tda={}, current n_states={} tda={})",
            ckpt.n_states, ckpt.tda, expected_n_states, expected_tda
        ));
    }
    Ok(Some(ckpt))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_scf_checkpoint_roundtrip_and_mismatch_rejection() {
        let dir = std::env::temp_dir().join(format!("calchem_ckpt_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let path = resolve_ckpt_path(dir.to_str().unwrap(), "scf.checkpoint.json");
        let ckpt = ScfCheckpoint {
            schema_version: CKPT_SCHEMA_VERSION,
            model_fingerprint: "abc123".into(),
            geometry_sha256: "geom999".into(),
            method: "rks".into(),
            xc: "b3lyp".into(),
            basis: "6-31g(d,p)".into(),
            n_ao: 2,
            n_mo: 2,
            converged: true,
            iteration: 7,
            energy_hartree: -76.419,
            electronic_energy_hartree: -85.0,
            nuclear_repulsion_hartree: 8.581,
            density_alpha: vec![1.0, 0.0, 0.0, 1.0],
            density_beta: None,
            mo_coefficients: Some(vec![1.0, 0.0, 0.0, 1.0]),
            mo_energies: Some(vec![-0.5, 0.5]),
            mo_occupations: Some(vec![2.0, 0.0]),
            restricted_wfn: None,
            unrestricted_wfn: None,
        };
        write_json_atomic(&path, &ckpt).unwrap();
        let loaded = load_scf_checkpoint(&path, "abc123", "geom999").unwrap();
        assert_eq!(loaded.iteration, 7);
        assert!((loaded.energy_hartree - (-76.419)).abs() < 1e-12);
        assert!(load_scf_checkpoint(&path, "WRONG", "geom999").is_err());
        assert!(load_scf_checkpoint(&path, "abc123", "WRONG").is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_cpks_checkpoint_roundtrip_and_kind_rejection() {
        let dir = std::env::temp_dir().join(format!("calchem_cpks_ckpt_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let path = resolve_ckpt_path(dir.to_str().unwrap(), "cpks_polar.checkpoint.json");
        let ckpt = CpksCheckpoint {
            schema_version: CKPT_SCHEMA_VERSION,
            model_fingerprint: "fp1".into(),
            geometry_sha256: "g1".into(),
            kind: "polar".into(),
            n_ao: 3,
            n_mo: 3,
            iteration: 5,
            max_residual_inf: 1e-6,
            converged: false,
            u_vecs: vec![vec![0.1, 0.2], vec![0.3, 0.4], vec![0.5, 0.6]],
        };
        write_json_atomic(&path, &ckpt).unwrap();
        let loaded = load_cpks_checkpoint(&path, "fp1", "g1", "polar").unwrap().unwrap();
        assert_eq!(loaded.u_vecs.len(), 3);
        assert!(!loaded.converged);
        assert!(load_cpks_checkpoint(&path, "fp1", "g1", "nmr").is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_tddft_checkpoint_roundtrip_and_mismatch_rejection() {
        let dir = std::env::temp_dir().join(format!("calchem_tddft_ckpt_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let path = resolve_ckpt_path(dir.to_str().unwrap(), "tddft.checkpoint.json");
        let ckpt = TddftCheckpoint {
            schema_version: CKPT_SCHEMA_VERSION,
            model_fingerprint: "fp1".into(),
            geometry_sha256: "g1".into(),
            n_states: 3,
            tda: true,
            converged: true,
            energies_ev: vec![3.1, 3.5, 3.9],
            oscillator_strengths: vec![0.1, 0.0, 0.4],
            states_json: serde_json::json!([]),
        };
        write_json_atomic(&path, &ckpt).unwrap();
        let loaded = load_tddft_checkpoint(&path, "fp1", "g1", 3, true).unwrap().unwrap();
        assert_eq!(loaded.energies_ev.len(), 3);
        assert!(loaded.converged);
        assert!(load_tddft_checkpoint(&path, "WRONG", "g1", 3, true).is_err());
        assert!(load_tddft_checkpoint(&path, "fp1", "WRONG", 3, true).is_err());
        assert!(load_tddft_checkpoint(&path, "fp1", "g1", 5, true).is_err());
        assert!(load_tddft_checkpoint(&path, "fp1", "g1", 3, false).is_err());
        let _ = fs::remove_dir_all(&dir);
    }
}
