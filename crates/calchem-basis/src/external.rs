//! External basis set and ECP parsers supporting:
//! - Standard **Gaussian `.gbs`** format (including `SP` combined shells, Fortran `D` exponents,
//!   and trailing `ECP` pseudopotential blocks)
//! - **MolSSI Basis Set Exchange `.json`** (`schema_version: "0.1"`) including general contractions
//!   and `ecp_potentials` (`local` = `U_{l_max}`, `semilocal[l]` = `U_l - U_{l_max}`)
//! - CalChem native JSON basis format (`{"elements": {"H": [...]}}`)
//!
//! All parsers validate exponents, coefficients, shell angular momenta (`S/P/D/F/G`),
//! and element coverage strictly before SCF begins.

use crate::{BasisSet, RawBasisFile, RawEcpChannel, RawEcpTerm, RawElementEcp, RawShellData, ShellType};
use calchem_model::{atomic_number_from_symbol, symbol_from_atomic_number, CalcError, Molecule};
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;

/// Parsed raw basis + optional ECP table plus basis convention metadata.
#[derive(Debug, Clone)]
pub struct ExternalBasisData {
    pub name: String,
    pub(crate) elements: HashMap<String, Vec<RawShellData>>,
    pub(crate) ecp: HashMap<String, RawElementEcp>,
    /// `Some(true)` if the source explicitly declared spherical harmonics (e.g., BSE `gto_spherical`),
    /// `Some(false)` if explicitly Cartesian (`gto_cartesian`), `None` if unspecified (`.gbs`).
    pub prefers_spherical: Option<bool>,
}

impl ExternalBasisData {
    /// Parses an external basis file from disk, auto-detecting MolSSI BSE JSON, CalChem JSON,
    /// or Gaussian `.gbs` format from file content and extension.
    pub fn from_file(path: &Path) -> Result<Self, CalcError> {
        let content = std::fs::read_to_string(path).map_err(|e| {
            CalcError::UnsupportedBasis(format!(
                "Failed to read external basis file '{}': {e}",
                path.display()
            ))
        })?;
        let default_name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("external")
            .to_string();
        Self::from_str_auto(&content, &default_name)
    }

    /// Parses an external basis string, auto-detecting JSON vs Gaussian `.gbs`.
    pub fn from_str_auto(content: &str, default_name: &str) -> Result<Self, CalcError> {
        let trimmed = content.trim_start_matches('\u{feff}').trim();
        if trimmed.is_empty() {
            return Err(CalcError::UnsupportedBasis(format!(
                "External basis '{default_name}' is empty"
            )));
        }
        if trimmed.starts_with('{') {
            let val: Value = serde_json::from_str(trimmed).map_err(|e| {
                CalcError::UnsupportedBasis(format!(
                    "Invalid JSON in external basis '{default_name}': {e}"
                ))
            })?;
            if val.get("molssi_bse_schema").is_some() {
                parse_molssi_bse_json(&val, default_name)
            } else {
                parse_native_json(&val, default_name)
            }
        } else {
            parse_gaussian_gbs(trimmed, default_name)
        }
    }

    /// Converts this external basis data into a validated `BasisSet` for `mol`.
    pub fn to_basis_set(&self, mol: &Molecule) -> Result<BasisSet, CalcError> {
        let raw = RawBasisFile {
            name: self.name.clone(),
            source: Some("external".to_string()),
            elements: self.elements.clone(),
            ecp: self.ecp.clone(),
        };
        BasisSet::build(raw, mol)
    }

    /// Returns contracted auxiliary shells `(ShellType, exponents, raw_coeffs)` for an element Z.
    pub fn aux_shells_for_element(
        &self,
        atomic_number: u8,
    ) -> Result<Option<Vec<(ShellType, Vec<f64>, Vec<f64>)>>, CalcError> {
        let sym = symbol_from_atomic_number(atomic_number)?;
        let Some(raw_shells) = self.elements.get(&sym) else {
            return Ok(None);
        };
        let mut out = Vec::with_capacity(raw_shells.len());
        for rs in raw_shells {
            let st = ShellType::from_str(&rs.shell_type)?;
            out.push((st, rs.exponents.clone(), rs.coefficients.clone()));
        }
        Ok(Some(out))
    }
}

impl BasisSet {
    /// Loads a basis set (and any attached ECP definitions) from an external Gaussian `.gbs`
    /// or MolSSI BSE `.json` file.
    pub fn from_external_file(path: &Path, mol: &Molecule) -> Result<(Self, Option<bool>), CalcError> {
        let data = ExternalBasisData::from_file(path)?;
        let prefers_sph = data.prefers_spherical;
        let bs = data.to_basis_set(mol)?;
        Ok((bs, prefers_sph))
    }
}

fn parse_float(tok: &str, ctx: &str) -> Result<f64, CalcError> {
    let normalized = tok.trim().replace(['D', 'd'], "E");
    let v: f64 = normalized.parse().map_err(|_| {
        CalcError::UnsupportedBasis(format!("Invalid floating-point number '{tok}' in {ctx}"))
    })?;
    if !v.is_finite() {
        return Err(CalcError::UnsupportedBasis(format!(
            "Non-finite number '{tok}' in {ctx}"
        )));
    }
    Ok(v)
}

fn parse_molssi_float(val: &Value, ctx: &str) -> Result<f64, CalcError> {
    match val {
        Value::String(s) => parse_float(s, ctx),
        Value::Number(n) => n
            .as_f64()
            .filter(|v| v.is_finite())
            .ok_or_else(|| CalcError::UnsupportedBasis(format!("Invalid number '{n}' in {ctx}"))),
        _ => Err(CalcError::UnsupportedBasis(format!(
            "Expected numeric value in {ctx}"
        ))),
    }
}

fn l_to_shell_str(l: u64, ctx: &str) -> Result<&'static str, CalcError> {
    match l {
        0 => Ok("s"),
        1 => Ok("p"),
        2 => Ok("d"),
        3 => Ok("f"),
        4 => Ok("g"),
        other => Err(CalcError::UnsupportedBasis(format!(
            "Unsupported angular momentum L={other} in {ctx} (CalChem supports S..G, L<=4)"
        ))),
    }
}

/// Converts a raw map of `l -> Vec<RawEcpTerm>` from MolSSI BSE schema 0.1 into
/// CalChem's `RawElementEcp`.
/// Note: MolSSI BSE stores `U_{l_max}` in the `l_max` channel and already stores
/// `U_l - U_{l_max}` in each semilocal channel (`l < l_max`), so no subtraction is applied.
fn finalize_ecp_channels(
    core_electrons: u8,
    mut channels: HashMap<u8, Vec<RawEcpTerm>>,
    ctx: &str,
) -> Result<RawElementEcp, CalcError> {
    if channels.is_empty() {
        return Err(CalcError::UnsupportedBasis(format!(
            "ECP block for {ctx} contains no angular momentum channels"
        )));
    }
    let l_max = *channels.keys().max().unwrap();
    let local = channels.remove(&l_max).unwrap_or_default();

    let mut semilocal = Vec::new();
    for l in 0..l_max {
        if let Some(terms) = channels.remove(&l) {
            if !terms.is_empty() {
                semilocal.push(RawEcpChannel {
                    angular_momentum: l,
                    terms,
                });
            }
        }
    }

    Ok(RawElementEcp {
        core_electrons,
        l_max,
        local,
        semilocal,
    })
}

fn parse_molssi_bse_json(root: &Value, default_name: &str) -> Result<ExternalBasisData, CalcError> {
    let schema_ver = root
        .get("molssi_bse_schema")
        .and_then(|s| s.get("schema_version"))
        .and_then(|v| v.as_str())
        .unwrap_or("unknown");
    if schema_ver != "0.1" {
        return Err(CalcError::UnsupportedBasis(format!(
            "Unsupported MolSSI BSE schema_version '{schema_ver}' (expected '0.1')"
        )));
    }

    let name = root
        .get("name")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(default_name)
        .to_string();

    let prefers_spherical = root
        .get("function_types")
        .and_then(|v| v.as_array())
        .and_then(|arr| {
            let has_sph = arr.iter().any(|x| x.as_str() == Some("gto_spherical"));
            let has_cart = arr.iter().any(|x| x.as_str() == Some("gto_cartesian"));
            if has_sph {
                Some(true)
            } else if has_cart {
                Some(false)
            } else {
                None
            }
        });

    let elements_obj = root
        .get("elements")
        .and_then(|v| v.as_object())
        .ok_or_else(|| {
            CalcError::UnsupportedBasis(format!(
                "MolSSI BSE JSON '{name}' is missing 'elements' object"
            ))
        })?;

    let mut elements: HashMap<String, Vec<RawShellData>> = HashMap::new();
    let mut ecp_map: HashMap<String, RawElementEcp> = HashMap::new();

    for (z_str, elem_val) in elements_obj {
        let z: u8 = z_str.trim().parse().map_err(|_| {
            CalcError::UnsupportedBasis(format!(
                "Invalid atomic number key '{z_str}' in MolSSI BSE JSON '{name}'"
            ))
        })?;
        let sym = symbol_from_atomic_number(z)?;
        let ctx = format!("BSE '{name}' element {sym} (Z={z})");

        let shells_arr = elem_val
            .get("electron_shells")
            .and_then(|v| v.as_array())
            .ok_or_else(|| {
                CalcError::UnsupportedBasis(format!("{ctx} missing 'electron_shells' array"))
            })?;

        let mut parsed_shells = Vec::new();
        for sh in shells_arr {
            let am_arr = sh
                .get("angular_momentum")
                .and_then(|v| v.as_array())
                .ok_or_else(|| CalcError::UnsupportedBasis(format!("{ctx} shell missing angular_momentum")))?;
            let exps_arr = sh
                .get("exponents")
                .and_then(|v| v.as_array())
                .ok_or_else(|| CalcError::UnsupportedBasis(format!("{ctx} shell missing exponents")))?;
            let coeffs_arr = sh
                .get("coefficients")
                .and_then(|v| v.as_array())
                .ok_or_else(|| CalcError::UnsupportedBasis(format!("{ctx} shell missing coefficients")))?;

            if am_arr.is_empty() || exps_arr.is_empty() || coeffs_arr.is_empty() {
                return Err(CalcError::UnsupportedBasis(format!(
                    "{ctx} contains empty shell arrays"
                )));
            }

            let mut exps = Vec::with_capacity(exps_arr.len());
            for ev in exps_arr {
                let e = parse_molssi_float(ev, &ctx)?;
                if e <= 0.0 {
                    return Err(CalcError::UnsupportedBasis(format!(
                        "{ctx} has non-positive exponent {e}"
                    )));
                }
                exps.push(e);
            }

            // BSE stores either:
            // - SP/L-shell: len(am_arr) == len(coeffs_arr) (one coeff row per AM)
            // - General contraction: len(am_arr) == 1, len(coeffs_arr) >= 1 (one coeff row per contracted shell)
            let is_sp = am_arr.len() > 1;
            if is_sp && coeffs_arr.len() != am_arr.len() {
                return Err(CalcError::UnsupportedBasis(format!(
                    "{ctx} SP/combined shell has {} angular momenta but {} coefficient rows",
                    am_arr.len(),
                    coeffs_arr.len()
                )));
            }

            for (row_idx, crow_val) in coeffs_arr.iter().enumerate() {
                let l_val = if is_sp {
                    am_arr[row_idx].as_u64()
                } else {
                    am_arr[0].as_u64()
                }
                .ok_or_else(|| {
                    CalcError::UnsupportedBasis(format!("{ctx} invalid angular momentum integer"))
                })?;
                let shell_type = l_to_shell_str(l_val, &ctx)?.to_string();

                let crow = crow_val.as_array().ok_or_else(|| {
                    CalcError::UnsupportedBasis(format!("{ctx} coefficient row must be an array"))
                })?;
                if crow.len() != exps.len() {
                    return Err(CalcError::UnsupportedBasis(format!(
                        "{ctx} exponent count ({}) != coefficient count ({})",
                        exps.len(),
                        crow.len()
                    )));
                }

                // Drop zero-coefficient primitives from general contractions to avoid redundant work
                let mut sh_exps = Vec::new();
                let mut sh_coeffs = Vec::new();
                for (&e, cv) in exps.iter().zip(crow.iter()) {
                    let c = parse_molssi_float(cv, &ctx)?;
                    if c != 0.0 {
                        sh_exps.push(e);
                        sh_coeffs.push(c);
                    }
                }
                if sh_exps.is_empty() {
                    return Err(CalcError::UnsupportedBasis(format!(
                        "{ctx} has an all-zero contraction row"
                    )));
                }
                parsed_shells.push(RawShellData {
                    shell_type,
                    exponents: sh_exps,
                    coefficients: sh_coeffs,
                });
            }
        }
        elements.insert(sym.clone(), parsed_shells);

        // Optional ECP block
        if let Some(ecp_pots) = elem_val.get("ecp_potentials").and_then(|v| v.as_array()) {
            let core_e = elem_val
                .get("ecp_electrons")
                .and_then(|v| v.as_u64())
                .ok_or_else(|| {
                    CalcError::UnsupportedBasis(format!(
                        "{ctx} has ecp_potentials but missing ecp_electrons"
                    ))
                })? as u8;
            let mut channels: HashMap<u8, Vec<RawEcpTerm>> = HashMap::new();
            for pot in ecp_pots {
                let am_arr = pot
                    .get("angular_momentum")
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| {
                        CalcError::UnsupportedBasis(format!("{ctx} ECP term missing angular_momentum"))
                    })?;
                if am_arr.len() != 1 {
                    return Err(CalcError::UnsupportedBasis(format!(
                        "{ctx} ECP term expected single angular momentum"
                    )));
                }
                let l = am_arr[0].as_u64().ok_or_else(|| {
                    CalcError::UnsupportedBasis(format!("{ctx} ECP invalid angular momentum"))
                })? as u8;
                let r_exps = pot
                    .get("r_exponents")
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| {
                        CalcError::UnsupportedBasis(format!("{ctx} ECP missing r_exponents"))
                    })?;
                let g_exps = pot
                    .get("gaussian_exponents")
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| {
                        CalcError::UnsupportedBasis(format!("{ctx} ECP missing gaussian_exponents"))
                    })?;
                let coeffs_outer = pot
                    .get("coefficients")
                    .and_then(|v| v.as_array())
                    .and_then(|a| a.first())
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| {
                        CalcError::UnsupportedBasis(format!("{ctx} ECP missing coefficients[0]"))
                    })?;
                if r_exps.len() != g_exps.len() || r_exps.len() != coeffs_outer.len() {
                    return Err(CalcError::UnsupportedBasis(format!(
                        "{ctx} ECP array lengths mismatch"
                    )));
                }
                let entry = channels.entry(l).or_default();
                for ((rv, gv), cv) in r_exps.iter().zip(g_exps.iter()).zip(coeffs_outer.iter()) {
                    let r_pow = rv.as_u64().ok_or_else(|| {
                        CalcError::UnsupportedBasis(format!("{ctx} ECP invalid r_exponent"))
                    })? as u8;
                    let exponent = parse_molssi_float(gv, &ctx)?;
                    let coeff = parse_molssi_float(cv, &ctx)?;
                    if exponent <= 0.0 {
                        return Err(CalcError::UnsupportedBasis(format!(
                            "{ctx} ECP has non-positive exponent {exponent}"
                        )));
                    }
                    entry.push(RawEcpTerm {
                        r_power: r_pow,
                        exponent,
                        coeff,
                    });
                }
            }
            ecp_map.insert(sym, finalize_ecp_channels(core_e, channels, &ctx)?);
        }
    }

    Ok(ExternalBasisData {
        name,
        elements,
        ecp: ecp_map,
        prefers_spherical,
    })
}

fn parse_native_json(root: &Value, default_name: &str) -> Result<ExternalBasisData, CalcError> {
    let raw: RawBasisFile = serde_json::from_value(root.clone()).map_err(|e| {
        CalcError::UnsupportedBasis(format!("Invalid CalChem basis JSON '{default_name}': {e}"))
    })?;
    let mut elements = HashMap::new();
    for (k, v) in raw.elements {
        let sym = if let Ok(z) = k.trim().parse::<u8>() {
            symbol_from_atomic_number(z)?
        } else {
            let z = atomic_number_from_symbol(&k)?;
            symbol_from_atomic_number(z)?
        };
        for sh in &v {
            let _ = ShellType::from_str(&sh.shell_type)?;
        }
        elements.insert(sym, v);
    }
    let name = if raw.name.trim().is_empty() {
        default_name.to_string()
    } else {
        raw.name
    };
    Ok(ExternalBasisData {
        name,
        elements,
        ecp: raw.ecp,
        prefers_spherical: None,
    })
}

fn parse_ecp_channel_label(label: &str) -> Option<(u8, bool)> {
    // Examples: "f potential", "d-f potential", "s-f", "g"
    let s = label.trim().to_ascii_lowercase();
    let first_tok = s.split_whitespace().next()?;
    let ch = first_tok.split('-').next()?;
    let is_local = !first_tok.contains('-');
    let l = match ch {
        "s" => 0,
        "p" => 1,
        "d" => 2,
        "f" => 3,
        "g" => 4,
        "h" => 5,
        _ => return None,
    };
    Some((l, is_local))
}

fn parse_gaussian_gbs(content: &str, default_name: &str) -> Result<ExternalBasisData, CalcError> {
    let lines: Vec<&str> = content.lines().collect();
    let mut elements: HashMap<String, Vec<RawShellData>> = HashMap::new();
    let mut ecp_map: HashMap<String, RawElementEcp> = HashMap::new();

    let mut i = 0usize;
    let mut in_ecp_section = false;

    while i < lines.len() {
        let raw_line = lines[i].trim();
        i += 1;
        if raw_line.is_empty() || raw_line.starts_with('!') || raw_line == "****" {
            continue;
        }
        // Check for optional leading "-" on element symbol (e.g. "-Au 0" in EMSL/BSE .gbs)
        let toks: Vec<&str> = raw_line.split_whitespace().collect();
        if toks.is_empty() {
            continue;
        }
        let header_sym = toks[0].trim_start_matches('-');

        // Detect ECP element header (e.g. "AU 0" followed by "AU-ECP 3 60" or inline "AU-ECP")
        let next_nonempty = lines[i..]
            .iter()
            .map(|l| l.trim())
            .find(|l| !l.is_empty() && !l.starts_with('!'));
        if !in_ecp_section {
            if let Some(nl) = next_nonempty {
                let ntoks: Vec<&str> = nl.split_whitespace().collect();
                if ntoks.len() >= 3 && ntoks[0].to_ascii_uppercase().contains("-ECP") {
                    in_ecp_section = true;
                }
            }
        }

        if in_ecp_section {
            let z = atomic_number_from_symbol(header_sym).map_err(|_| {
                CalcError::UnsupportedBasis(format!(
                    "Invalid element symbol '{header_sym}' in ECP section of '{default_name}'"
                ))
            })?;
            let sym = symbol_from_atomic_number(z)?;
            let ctx = format!("GBS '{default_name}' ECP {sym}");

            // Read "SYM-ECP l_max n_core"
            let mut ecp_hdr_toks: Option<Vec<&str>> = None;
            while i < lines.len() {
                let l = lines[i].trim();
                i += 1;
                if l.is_empty() || l.starts_with('!') {
                    continue;
                }
                ecp_hdr_toks = Some(l.split_whitespace().collect());
                break;
            }
            let ecp_hdr = ecp_hdr_toks.ok_or_else(|| {
                CalcError::UnsupportedBasis(format!("{ctx}: unexpected EOF waiting for ECP header"))
            })?;
            if ecp_hdr.len() < 3 {
                return Err(CalcError::UnsupportedBasis(format!(
                    "{ctx}: invalid ECP header '{}'",
                    ecp_hdr.join(" ")
                )));
            }
            let l_max: u8 = ecp_hdr[1].parse().map_err(|_| {
                CalcError::UnsupportedBasis(format!("{ctx}: invalid l_max '{}'", ecp_hdr[1]))
            })?;
            let core_e: u8 = ecp_hdr[2].parse().map_err(|_| {
                CalcError::UnsupportedBasis(format!("{ctx}: invalid core_electrons '{}'", ecp_hdr[2]))
            })?;

            // In Gaussian .gbs ECP format:
            //   local channel U_{l_max} is listed FIRST (no subtraction needed)
            //   subsequent channels already store U_l - U_{l_max} directly!
            let mut local_terms: Option<Vec<RawEcpTerm>> = None;
            let mut semilocal: Vec<RawEcpChannel> = Vec::new();
            let n_channels = (l_max as usize) + 1;
            for _ in 0..n_channels {
                // Read channel label line
                let label = loop {
                    if i >= lines.len() {
                        return Err(CalcError::UnsupportedBasis(format!(
                            "{ctx}: unexpected EOF waiting for ECP channel label"
                        )));
                    }
                    let l = lines[i].trim();
                    i += 1;
                    if !l.is_empty() && !l.starts_with('!') {
                        break l;
                    }
                };
                let (ch_l, is_local_hint) = parse_ecp_channel_label(label).ok_or_else(|| {
                    CalcError::UnsupportedBasis(format!(
                        "{ctx}: unrecognized ECP channel label '{label}'"
                    ))
                })?;
                // Read n_terms
                let n_terms_str = loop {
                    if i >= lines.len() {
                        return Err(CalcError::UnsupportedBasis(format!(
                            "{ctx}: unexpected EOF waiting for ECP term count"
                        )));
                    }
                    let l = lines[i].trim();
                    i += 1;
                    if !l.is_empty() && !l.starts_with('!') {
                        break l;
                    }
                };
                let n_terms: usize = n_terms_str
                    .split_whitespace()
                    .next()
                    .ok_or_else(|| CalcError::UnsupportedBasis(format!("{ctx}: empty term count")))?
                    .parse()
                    .map_err(|_| {
                        CalcError::UnsupportedBasis(format!(
                            "{ctx}: invalid ECP term count '{n_terms_str}'"
                        ))
                    })?;
                let mut terms = Vec::with_capacity(n_terms);
                for _ in 0..n_terms {
                    let tline = loop {
                        if i >= lines.len() {
                            return Err(CalcError::UnsupportedBasis(format!(
                                "{ctx}: unexpected EOF inside ECP terms"
                            )));
                        }
                        let l = lines[i].trim();
                        i += 1;
                        if !l.is_empty() && !l.starts_with('!') {
                            break l;
                        }
                    };
                    let ttoks: Vec<&str> = tline.split_whitespace().collect();
                    if ttoks.len() < 3 {
                        return Err(CalcError::UnsupportedBasis(format!(
                            "{ctx}: malformed ECP term '{tline}'"
                        )));
                    }
                    let r_power: u8 = ttoks[0].parse().map_err(|_| {
                        CalcError::UnsupportedBasis(format!("{ctx}: invalid r_power '{}'", ttoks[0]))
                    })?;
                    let exponent = parse_float(ttoks[1], &ctx)?;
                    let coeff = parse_float(ttoks[2], &ctx)?;
                    if exponent <= 0.0 {
                        return Err(CalcError::UnsupportedBasis(format!(
                            "{ctx}: non-positive ECP exponent {exponent}"
                        )));
                    }
                    terms.push(RawEcpTerm {
                        r_power,
                        exponent,
                        coeff,
                    });
                }
                if local_terms.is_none() || (is_local_hint && ch_l == l_max) {
                    local_terms = Some(terms);
                } else {
                    semilocal.push(RawEcpChannel {
                        angular_momentum: ch_l,
                        terms,
                    });
                }
            }

            ecp_map.insert(
                sym,
                RawElementEcp {
                    core_electrons: core_e,
                    l_max,
                    local: local_terms.unwrap_or_default(),
                    semilocal,
                },
            );
            continue;
        }

        // Standard orbital basis element block: "SYM 0"
        let z = atomic_number_from_symbol(header_sym).map_err(|_| {
            CalcError::UnsupportedBasis(format!(
                "Invalid element symbol '{header_sym}' in Gaussian .gbs '{default_name}'"
            ))
        })?;
        let sym = symbol_from_atomic_number(z)?;
        let ctx = format!("GBS '{default_name}' element {sym}");

        let mut parsed_shells = Vec::new();
        while i < lines.len() {
            let line = lines[i].trim();
            i += 1;
            if line.is_empty() || line.starts_with('!') {
                continue;
            }
            if line == "****" {
                break;
            }
            let stoks: Vec<&str> = line.split_whitespace().collect();
            if stoks.len() < 2 {
                return Err(CalcError::UnsupportedBasis(format!(
                    "{ctx}: malformed shell header '{line}'"
                )));
            }
            let shell_tag = stoks[0].to_ascii_uppercase();
            let n_prim: usize = stoks[1].parse().map_err(|_| {
                CalcError::UnsupportedBasis(format!(
                    "{ctx}: invalid primitive count '{}' in '{line}'",
                    stoks[1]
                ))
            })?;
            if n_prim == 0 {
                return Err(CalcError::UnsupportedBasis(format!(
                    "{ctx}: shell '{shell_tag}' has 0 primitives"
                )));
            }
            let is_sp = shell_tag == "SP" || shell_tag == "L";
            if !is_sp {
                let _ = ShellType::from_str(&shell_tag)?;
            }

            let mut exps = Vec::with_capacity(n_prim);
            let mut c1 = Vec::with_capacity(n_prim);
            let mut c2 = Vec::with_capacity(if is_sp { n_prim } else { 0 });
            for _ in 0..n_prim {
                let pline = loop {
                    if i >= lines.len() {
                        return Err(CalcError::UnsupportedBasis(format!(
                            "{ctx}: unexpected EOF reading primitives for shell '{shell_tag}'"
                        )));
                    }
                    let l = lines[i].trim();
                    i += 1;
                    if !l.is_empty() && !l.starts_with('!') {
                        break l;
                    }
                };
                let ptoks: Vec<&str> = pline.split_whitespace().collect();
                let need = if is_sp { 3 } else { 2 };
                if ptoks.len() < need {
                    return Err(CalcError::UnsupportedBasis(format!(
                        "{ctx}: primitive line '{pline}' has {} cols, expected >= {need}",
                        ptoks.len()
                    )));
                }
                let e = parse_float(ptoks[0], &ctx)?;
                if e <= 0.0 {
                    return Err(CalcError::UnsupportedBasis(format!(
                        "{ctx}: non-positive exponent {e}"
                    )));
                }
                exps.push(e);
                c1.push(parse_float(ptoks[1], &ctx)?);
                if is_sp {
                    c2.push(parse_float(ptoks[2], &ctx)?);
                }
            }
            if is_sp {
                parsed_shells.push(RawShellData {
                    shell_type: "s".to_string(),
                    exponents: exps.clone(),
                    coefficients: c1,
                });
                parsed_shells.push(RawShellData {
                    shell_type: "p".to_string(),
                    exponents: exps,
                    coefficients: c2,
                });
            } else {
                parsed_shells.push(RawShellData {
                    shell_type: shell_tag.to_ascii_lowercase(),
                    exponents: exps,
                    coefficients: c1,
                });
            }
        }
        elements.entry(sym).or_default().extend(parsed_shells);
    }

    if elements.is_empty() {
        return Err(CalcError::UnsupportedBasis(format!(
            "Gaussian .gbs '{default_name}' contained no element basis blocks"
        )));
    }

    Ok(ExternalBasisData {
        name: default_name.to_string(),
        elements,
        ecp: ecp_map,
        prefers_spherical: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use calchem_model::Atom;

    #[test]
    fn test_parse_gbs_and_bse_json_roundtrip() {
        let gbs = r#"
! Test STO-3G H
H 0
S 3 1.00
 0.3425250914D+01 0.1543289673D+00
 0.6239137298D+00 0.5353281423D+00
 0.1688554040D+00 0.4446345422D+00
****
"#;
        let bse = r#"{
  "molssi_bse_schema": { "schema_type": "complete", "schema_version": "0.1" },
  "name": "test-sto3g",
  "function_types": ["gto", "gto_spherical"],
  "elements": {
    "1": {
      "electron_shells": [
        {
          "function_type": "gto",
          "angular_momentum": [0],
          "exponents": ["3.425250914", "0.6239137298", "0.1688554040"],
          "coefficients": [["0.1543289673", "0.5353281423", "0.4446345422"]]
        }
      ]
    }
  }
}"#;
        let h2 = Molecule::new(
            vec![
                Atom::from_bohr("H", [0.0, 0.0, 0.0]).unwrap(),
                Atom::from_bohr("H", [0.0, 0.0, 1.4]).unwrap(),
            ],
            0,
            1,
        );
        let bs_gbs = ExternalBasisData::from_str_auto(gbs, "gbs-h")
            .unwrap()
            .to_basis_set(&h2)
            .unwrap();
        let d_bse = ExternalBasisData::from_str_auto(bse, "bse-h").unwrap();
        assert_eq!(d_bse.prefers_spherical, Some(true));
        let bs_bse = d_bse.to_basis_set(&h2).unwrap();
        assert_eq!(bs_gbs.n_ao, 2);
        assert_eq!(bs_bse.n_ao, 2);
        for (a, b) in bs_gbs.shells[0].primitives.iter().zip(&bs_bse.shells[0].primitives) {
            assert!((a.exponent - b.exponent).abs() < 1e-14);
            assert!((a.coeff - b.coeff).abs() < 1e-14);
        }
    }

    #[test]
    fn test_reject_invalid_external_basis() {
        assert!(ExternalBasisData::from_str_auto("", "empty").is_err());
        assert!(ExternalBasisData::from_str_auto("{bad json", "bad").is_err());
        assert!(ExternalBasisData::from_str_auto("Zz 0\nS 1 1.0\n1.0 1.0\n****", "badel").is_err());
    }
}
