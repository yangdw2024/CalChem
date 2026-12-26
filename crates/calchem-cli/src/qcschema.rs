//! MolSSI QCSchema JSON CLI mode (`--qcschema <input.json>`).
//!
//! Supports `AtomicInput` with `driver` in `{"energy", "gradient", "hessian"}`
//! and emits standard `AtomicResult` (`schema_name = "qcschema_output"`).

use calchem_basis::BasisSet;
use calchem_dft::{GridLevel, XcFunctional};
use calchem_grad::{rhf_gradient, rks_gradient, uhf_gradient, uks_gradient};
use calchem_model::{Atom, Molecule, ScfOptions};
use calchem_scf::{rhf, rks, uhf, uks};
use calchem_vib::{compute_frequencies_and_thermo, FreqOptions, HessianMode, VibMethod};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
pub struct QcSchemaMolecule {
    pub symbols: Vec<String>,
    /// Flat Cartesian coordinates in Bohr (`[x0, y0, z0, x1, y1, z1, ...]`).
    pub geometry: Vec<f64>,
    #[serde(default)]
    pub molecular_charge: f64,
    #[serde(default = "default_mult")]
    pub molecular_multiplicity: usize,
    #[serde(default)]
    pub name: Option<String>,
}

fn default_mult() -> usize {
    1
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct QcSchemaModel {
    pub method: String,
    pub basis: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct QcSchemaInput {
    #[serde(default = "default_input_schema")]
    pub schema_name: String,
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    pub driver: String,
    pub model: QcSchemaModel,
    pub molecule: QcSchemaMolecule,
    #[serde(default)]
    pub keywords: Map<String, Value>,
}

fn default_input_schema() -> String {
    "qcschema_input".to_string()
}

fn default_schema_version() -> u32 {
    1
}

#[derive(Debug, Clone, Serialize)]
pub struct QcSchemaProvenance {
    pub creator: String,
    pub version: String,
    pub routine: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct QcSchemaError {
    pub error_type: String,
    pub error_message: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct QcSchemaOutput {
    pub schema_name: String,
    pub schema_version: u32,
    pub driver: String,
    pub model: QcSchemaModel,
    pub molecule: Value,
    pub properties: Value,
    pub return_result: Value,
    pub provenance: QcSchemaProvenance,
    pub success: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<QcSchemaError>,
}

fn build_provenance() -> QcSchemaProvenance {
    QcSchemaProvenance {
        creator: "CalChem".to_string(),
        version: env!("CARGO_PKG_VERSION").to_string(),
        routine: "calchem_cli --qcschema".to_string(),
    }
}

fn parse_grid(keywords: &Map<String, Value>) -> GridLevel {
    match keywords
        .get("grid")
        .and_then(|v| v.as_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("coarse") => GridLevel::Coarse,
        Some("medium") => GridLevel::Medium,
        Some("ultrafine") => GridLevel::UltraFine,
        _ => GridLevel::Fine,
    }
}

fn build_molecule(m: &QcSchemaMolecule) -> Result<Molecule, String> {
    if m.symbols.is_empty() {
        return Err("QCSchema molecule.symbols cannot be empty".into());
    }
    if m.geometry.len() != m.symbols.len() * 3 {
        return Err(format!(
            "QCSchema geometry length {} does not match 3 * symbols.len() ({})",
            m.geometry.len(),
            m.symbols.len() * 3
        ));
    }
    let charge = m.molecular_charge.round() as i32;
    if (m.molecular_charge - charge as f64).abs() > 1e-6 {
        return Err(format!(
            "Non-integer molecular_charge {} is not supported",
            m.molecular_charge
        ));
    }
    if m.molecular_multiplicity == 0 {
        return Err("QCSchema molecular_multiplicity must be >= 1".into());
    }
    let mut atoms = Vec::with_capacity(m.symbols.len());
    for (i, sym) in m.symbols.iter().enumerate() {
        let pos = [m.geometry[3 * i], m.geometry[3 * i + 1], m.geometry[3 * i + 2]];
        atoms.push(Atom::from_bohr(sym, pos).map_err(|e| e.to_string())?);
    }
    Ok(Molecule::new(atoms, charge, m.molecular_multiplicity))
}

fn build_scf_options(
    keywords: &Map<String, Value>,
    basis_name: &str,
    cli_gpu: bool,
    cli_spherical: bool,
) -> ScfOptions {
    let mut opts = ScfOptions::default();
    let lower_basis = basis_name.trim().to_ascii_lowercase();
    opts.spherical = cli_spherical
        || keywords
            .get("spherical")
            .and_then(|v| v.as_bool())
            .unwrap_or_else(|| lower_basis.starts_with("def2-"));
    opts.use_gpu = cli_gpu
        || keywords
            .get("gpu")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
    if let Some(df) = keywords.get("rij").or_else(|| keywords.get("density_fitting")).and_then(|v| v.as_bool()) {
        opts.density_fitting = df;
    }
    if let Some(cx) = keywords.get("cosx").and_then(|v| v.as_bool()) {
        opts.use_cosx = cx;
    }
    if let Some(rcx) = keywords.get("rijcosx").and_then(|v| v.as_bool()) {
        if rcx {
            opts.density_fitting = true;
            opts.use_cosx = true;
        }
    }
    if let Some(mi) = keywords.get("max_iter").or_else(|| keywords.get("maxiter")).and_then(|v| v.as_u64()) {
        if mi > 0 {
            opts.max_iter = mi as usize;
        }
    }
    if let Some(ce) = keywords.get("conv_energy").or_else(|| keywords.get("e_convergence")).and_then(|v| v.as_f64()) {
        if ce > 0.0 {
            opts.conv_energy = ce;
        }
    }
    if let Some(cd) = keywords.get("conv_density").or_else(|| keywords.get("d_convergence")).and_then(|v| v.as_f64()) {
        if cd > 0.0 {
            opts.conv_density = cd;
        }
    }
    opts
}

pub fn execute_qcschema(
    input: &QcSchemaInput,
    cli_gpu: bool,
    cli_spherical: bool,
) -> QcSchemaOutput {
    let mol_json = json!({
        "symbols": input.molecule.symbols,
        "geometry": input.molecule.geometry,
        "molecular_charge": input.molecule.molecular_charge,
        "molecular_multiplicity": input.molecule.molecular_multiplicity,
        "name": input.molecule.name,
    });
    match execute_qcschema_inner(input, cli_gpu, cli_spherical) {
        Ok((return_result, properties)) => QcSchemaOutput {
            schema_name: "qcschema_output".to_string(),
            schema_version: 1,
            driver: input.driver.to_ascii_lowercase(),
            model: input.model.clone(),
            molecule: mol_json,
            properties,
            return_result,
            provenance: build_provenance(),
            success: true,
            error: None,
        },
        Err(msg) => QcSchemaOutput {
            schema_name: "qcschema_output".to_string(),
            schema_version: 1,
            driver: input.driver.to_ascii_lowercase(),
            model: input.model.clone(),
            molecule: mol_json,
            properties: json!({}),
            return_result: Value::Null,
            provenance: build_provenance(),
            success: false,
            error: Some(QcSchemaError {
                error_type: "input_or_runtime_error".to_string(),
                error_message: msg,
            }),
        },
    }
}

fn execute_qcschema_inner(
    input: &QcSchemaInput,
    cli_gpu: bool,
    cli_spherical: bool,
) -> Result<(Value, Value), String> {
    if !input.schema_name.is_empty() && !input.schema_name.eq_ignore_ascii_case("qcschema_input") {
        return Err(format!(
            "Unsupported QCSchema schema_name '{}'; expected 'qcschema_input'",
            input.schema_name
        ));
    }
    if input.schema_version != 1 {
        return Err(format!(
            "Unsupported QCSchema schema_version {}; expected 1",
            input.schema_version
        ));
    }
    let driver = input.driver.trim().to_ascii_lowercase();
    if !matches!(driver.as_str(), "energy" | "gradient" | "hessian") {
        return Err(format!(
            "Unsupported QCSchema driver '{}'; expected energy, gradient, or hessian",
            input.driver
        ));
    }

    let mol = build_molecule(&input.molecule)?;
    let basis = BasisSet::from_name(&input.model.basis, &mol).map_err(|e| e.to_string())?;
    let grid = parse_grid(&input.keywords);
    let opts = build_scf_options(&input.keywords, &input.model.basis, cli_gpu, cli_spherical);
    let method_lc = input.model.method.trim().to_ascii_lowercase();
    let is_hf = matches!(method_lc.as_str(), "hf" | "rhf" | "uhf");
    let is_open = mol.multiplicity > 1 || matches!(method_lc.as_str(), "uhf" | "uks");

    let xc_opt = if is_hf {
        None
    } else {
        Some(XcFunctional::from_name(&method_lc).map_err(|e| e.to_string())?)
    };

    let n_basis = if opts.spherical {
        basis.n_ao_spherical()
    } else {
        basis.n_ao
    };

    match driver.as_str() {
        "energy" => {
            let (e_tot, iters, converged, gpu_k, gpu_fb) = if is_hf {
                if is_open {
                    let w = uhf(&mol, &basis, &opts).map_err(|e| e.to_string())?;
                    (
                        w.total_energy_hartree,
                        w.iterations,
                        w.converged,
                        w.diagnostics.gpu_kernel_invocations,
                        w.diagnostics.gpu_fallback_invocations,
                    )
                } else {
                    let w = rhf(&mol, &basis, &opts).map_err(|e| e.to_string())?;
                    (
                        w.total_energy_hartree,
                        w.iterations,
                        w.converged,
                        w.diagnostics.gpu_kernel_invocations,
                        w.diagnostics.gpu_fallback_invocations,
                    )
                }
            } else {
                let xc = xc_opt.expect("DFT xc");
                if is_open {
                    let w = uks(&mol, &basis, xc, grid, &opts).map_err(|e| e.to_string())?;
                    (
                        w.total_energy_hartree,
                        w.iterations,
                        w.converged,
                        w.diagnostics.gpu_kernel_invocations,
                        w.diagnostics.gpu_fallback_invocations,
                    )
                } else {
                    let w = rks(&mol, &basis, xc, grid, &opts).map_err(|e| e.to_string())?;
                    (
                        w.total_energy_hartree,
                        w.iterations,
                        w.converged,
                        w.diagnostics.gpu_kernel_invocations,
                        w.diagnostics.gpu_fallback_invocations,
                    )
                }
            };
            if !converged {
                return Err("SCF did not converge".into());
            }
            let props = json!({
                "calcinfo_nbasis": n_basis,
                "calcinfo_natom": mol.atoms.len(),
                "scf_iterations": iters,
                "scf_total_energy": e_tot,
                "return_energy": e_tot,
                "gpu_kernel_invocations": gpu_k,
                "gpu_fallback_invocations": gpu_fb,
            });
            Ok((json!(e_tot), props))
        }
        "gradient" => {
            let (e_tot, grad, iters, gpu_k, gpu_fb) = if is_hf {
                if is_open {
                    let w = uhf(&mol, &basis, &opts).map_err(|e| e.to_string())?;
                    let g = uhf_gradient(&mol, &basis, &w).map_err(|e| e.to_string())?;
                    (
                        w.total_energy_hartree,
                        g,
                        w.iterations,
                        w.diagnostics.gpu_kernel_invocations,
                        w.diagnostics.gpu_fallback_invocations,
                    )
                } else {
                    let w = rhf(&mol, &basis, &opts).map_err(|e| e.to_string())?;
                    let g = rhf_gradient(&mol, &basis, &w).map_err(|e| e.to_string())?;
                    (
                        w.total_energy_hartree,
                        g,
                        w.iterations,
                        w.diagnostics.gpu_kernel_invocations,
                        w.diagnostics.gpu_fallback_invocations,
                    )
                }
            } else {
                let xc = xc_opt.expect("DFT xc");
                if is_open {
                    let w = uks(&mol, &basis, xc, grid, &opts).map_err(|e| e.to_string())?;
                    let g = uks_gradient(&mol, &basis, xc, grid, &w).map_err(|e| e.to_string())?;
                    (
                        w.total_energy_hartree,
                        g,
                        w.iterations,
                        w.diagnostics.gpu_kernel_invocations,
                        w.diagnostics.gpu_fallback_invocations,
                    )
                } else {
                    let w = rks(&mol, &basis, xc, grid, &opts).map_err(|e| e.to_string())?;
                    let g = rks_gradient(&mol, &basis, xc, grid, &w).map_err(|e| e.to_string())?;
                    (
                        w.total_energy_hartree,
                        g,
                        w.iterations,
                        w.diagnostics.gpu_kernel_invocations,
                        w.diagnostics.gpu_fallback_invocations,
                    )
                }
            };
            let flat: Vec<f64> = grad.iter().flat_map(|row| row.iter().copied()).collect();
            let props = json!({
                "calcinfo_nbasis": n_basis,
                "calcinfo_natom": mol.atoms.len(),
                "scf_iterations": iters,
                "scf_total_energy": e_tot,
                "return_energy": e_tot,
                "gpu_kernel_invocations": gpu_k,
                "gpu_fallback_invocations": gpu_fb,
            });
            Ok((json!(flat), props))
        }
        "hessian" => {
            let vib_method = if is_hf {
                if is_open {
                    VibMethod::Uhf
                } else {
                    VibMethod::Rhf
                }
            } else {
                let xc = xc_opt.expect("DFT xc");
                if is_open {
                    VibMethod::Uks(xc)
                } else {
                    VibMethod::Rks(xc)
                }
            };
            let fopts = FreqOptions {
                grid_level: grid,
                scf_options: opts,
                hessian_mode: HessianMode::Auto,
                ..FreqOptions::default()
            };
            let fres = compute_frequencies_and_thermo(&mol, &input.model.basis, vib_method, &fopts)
                .map_err(|e| e.to_string())?;
            let flat_h: Vec<f64> = fres.cartesian_hessian.data.clone();
            let props = json!({
                "calcinfo_nbasis": n_basis,
                "calcinfo_natom": mol.atoms.len(),
                "return_energy": fres.energy_hartree,
                "frequencies_cm1": fres
                    .vibrational_analysis
                    .modes
                    .iter()
                    .map(|m| m.frequency_cm)
                    .collect::<Vec<_>>(),
            });
            Ok((json!(flat_h), props))
        }
        _ => unreachable!(),
    }
}

/// Entrypoint when `--qcschema <input.json>` is present in CLI args.
pub fn run_qcschema_from_args(args: &[String]) -> Result<(), String> {
    let mut qc_input_path: Option<String> = None;
    let mut out_path: Option<String> = None;
    let mut gpu = false;
    let mut spherical = false;
    let mut threads: Option<usize> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--qcschema" => {
                i += 1;
                qc_input_path = Some(
                    args.get(i)
                        .ok_or_else(|| "--qcschema requires an input JSON path".to_string())?
                        .clone(),
                );
            }
            "--out" | "-o" => {
                i += 1;
                out_path = Some(
                    args.get(i)
                        .ok_or_else(|| "--out requires a file path".to_string())?
                        .clone(),
                );
            }
            "--gpu" => gpu = true,
            "--spherical" | "--5d" => spherical = true,
            "--threads" => {
                i += 1;
                let s = args
                    .get(i)
                    .ok_or_else(|| "--threads requires a positive integer".to_string())?;
                threads = Some(
                    s.parse::<usize>()
                        .ok()
                        .filter(|v| *v > 0)
                        .ok_or_else(|| "--threads requires a positive integer".to_string())?,
                );
            }
            other => {
                return Err(format!("Unsupported flag '{other}' with --qcschema"));
            }
        }
        i += 1;
    }

    if let Some(n) = threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build_global()
            .map_err(|e| e.to_string())?;
    }

    let in_path = qc_input_path.ok_or_else(|| "Missing --qcschema input path".to_string())?;
    let raw = fs::read_to_string(Path::new(&in_path))
        .map_err(|e| format!("Failed to read QCSchema input '{in_path}': {e}"))?;
    let raw = raw.strip_prefix('\u{feff}').unwrap_or(&raw);
    let input: QcSchemaInput = serde_json::from_str(raw)
        .map_err(|e| format!("Invalid QCSchema AtomicInput JSON: {e}"))?;

    let output = execute_qcschema(&input, gpu, spherical);
    let rendered = serde_json::to_string_pretty(&output).map_err(|e| e.to_string())?;

    if let Some(op) = out_path {
        fs::write(Path::new(&op), format!("{rendered}\n"))
            .map_err(|e| format!("Failed to write QCSchema output '{op}': {e}"))?;
    } else {
        println!("{rendered}");
    }

    if !output.success {
        let msg = output
            .error
            .map(|e| e.error_message)
            .unwrap_or_else(|| "QCSchema execution failed".to_string());
        return Err(msg);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_qcschema_h2_energy_and_gradient_contract() {
        let input_e: QcSchemaInput = serde_json::from_value(json!({
            "schema_name": "qcschema_input",
            "schema_version": 1,
            "driver": "energy",
            "model": {"method": "rhf", "basis": "sto-3g"},
            "molecule": {
                "symbols": ["H", "H"],
                "geometry": [0.0, 0.0, 0.0, 0.0, 0.0, 1.4],
                "molecular_charge": 0.0,
                "molecular_multiplicity": 1
            },
            "keywords": {}
        }))
        .expect("parse energy input");

        let out_e = execute_qcschema(&input_e, false, false);
        assert!(out_e.success, "energy failed: {:?}", out_e.error);
        assert_eq!(out_e.schema_name, "qcschema_output");
        assert_eq!(out_e.provenance.creator, "CalChem");
        let e = out_e.return_result.as_f64().expect("numeric energy");
        assert!(e < -1.0 && e > -1.3, "unexpected H2 RHF/STO-3G energy: {e}");
        assert_eq!(out_e.properties["calcinfo_nbasis"], 2);

        let mut input_g = input_e;
        input_g.driver = "gradient".to_string();
        let out_g = execute_qcschema(&input_g, false, false);
        assert!(out_g.success, "gradient failed: {:?}", out_g.error);
        let grad = out_g.return_result.as_array().expect("gradient array");
        assert_eq!(grad.len(), 6);
        let gz0 = grad[2].as_f64().unwrap();
        let gz1 = grad[5].as_f64().unwrap();
        assert!((gz0 + gz1).abs() < 1e-8, "Newton's 3rd law violated");
    }

    #[test]
    fn test_qcschema_invalid_driver_returns_structured_error() {
        let input: QcSchemaInput = serde_json::from_value(json!({
            "driver": "bogus",
            "model": {"method": "rhf", "basis": "sto-3g"},
            "molecule": {
                "symbols": ["H", "H"],
                "geometry": [0.0, 0.0, 0.0, 0.0, 0.0, 1.4]
            }
        }))
        .expect("parse input");
        let out = execute_qcschema(&input, false, false);
        assert!(!out.success);
        assert_eq!(out.schema_name, "qcschema_output");
        assert!(out.error.is_some());
    }
}
