//! Crystallographic `.cif` and VASP `POSCAR`/`CONTCAR` parsing, periodic unit cells,
//! reciprocal lattices, Monkhorst–Pack k-meshes with time-reversal symmetry reduction,
//! high-symmetry band paths, and 2e spin-orbit screening options.

use crate::{
    atomic_number_from_symbol, Atom, CalcError, Molecule, ANGSTROM_TO_BOHR, BOHR_TO_ANGSTROM,
};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;
use std::path::Path;

/// Two-electron spin-orbit coupling screening scheme for `2C-X2C` calculations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum SocScreeningMode {
    /// Bare one-electron `2C-X2C-1e` (no 2e spin-orbit screening).
    None,
    /// Row-dependent Screened Nuclear Spin-Orbit (Boettger 2000; default PySCF SNSO style).
    #[default]
    Snso,
    /// Atomic Mean-Field two-electron spin-orbit screening (`amfX2C`).
    Amf,
}

impl SocScreeningMode {
    pub fn from_name(name: &str) -> Result<Self, CalcError> {
        match name.trim().to_ascii_lowercase().replace(['-', '_'], "").as_str() {
            "none" | "1e" | "bare" | "off" => Ok(Self::None),
            "snso" | "boettger" | "x2csnso" => Ok(Self::Snso),
            "amf" | "amfx2c" | "atomicmeanfield" => Ok(Self::Amf),
            other => Err(CalcError::UnsupportedMethod(format!(
                "Unknown --soc-screen mode '{other}'; expected none, snso, or amf"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Snso => "snso",
            Self::Amf => "amf",
        }
    }
}

/// Affine crystallographic space-group symmetry operation `x' = R * x + t` in fractional coords.
#[derive(Debug, Clone, PartialEq)]
pub struct SymOp {
    pub rot: [[f64; 3]; 3],
    pub trans: [f64; 3],
    pub expr: String,
}

impl SymOp {
    pub fn identity() -> Self {
        Self {
            rot: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            trans: [0.0, 0.0, 0.0],
            expr: "x,y,z".to_string(),
        }
    }

    pub fn apply(&self, f: [f64; 3]) -> [f64; 3] {
        [
            self.rot[0][0] * f[0] + self.rot[0][1] * f[1] + self.rot[0][2] * f[2] + self.trans[0],
            self.rot[1][0] * f[0] + self.rot[1][1] * f[1] + self.rot[1][2] * f[2] + self.trans[1],
            self.rot[2][0] * f[0] + self.rot[2][1] * f[1] + self.rot[2][2] * f[2] + self.trans[2],
        ]
    }
}

/// One asymmetric-unit atomic site parsed from a `.cif` file.
#[derive(Debug, Clone)]
pub struct CifAtomSite {
    pub label: String,
    pub symbol: String,
    pub z: u8,
    pub frac: [f64; 3],
    pub occupancy: f64,
}

/// Parsed crystal structure from a `.cif` file.
#[derive(Debug, Clone)]
pub struct CifStructure {
    pub a_ang: f64,
    pub b_ang: f64,
    pub c_ang: f64,
    pub alpha_deg: f64,
    pub beta_deg: f64,
    pub gamma_deg: f64,
    /// `3x3` fractional-to-Cartesian matrix (Angstrom). Columns are lattice vectors `a, b, c`.
    pub frac_to_cart: [[f64; 3]; 3],
    /// `3x3` inverse Cartesian-to-fractional matrix (Angstrom^-1).
    pub cart_to_frac: [[f64; 3]; 3],
    pub volume_ang3: f64,
    pub space_group_name: Option<String>,
    pub sym_ops: Vec<SymOp>,
    pub asym_atoms: Vec<CifAtomSite>,
}

impl CifStructure {
    pub fn frac_to_cart_ang(&self, f: [f64; 3]) -> [f64; 3] {
        let m = &self.frac_to_cart;
        [
            m[0][0] * f[0] + m[0][1] * f[1] + m[0][2] * f[2],
            m[1][0] * f[0] + m[1][1] * f[1] + m[1][2] * f[2],
            m[2][0] * f[0] + m[2][1] * f[1] + m[2][2] * f[2],
        ]
    }

    pub fn cart_to_frac_ang(&self, c: [f64; 3]) -> [f64; 3] {
        let m = &self.cart_to_frac;
        [
            m[0][0] * c[0] + m[0][1] * c[1] + m[0][2] * c[2],
            m[1][0] * c[0] + m[1][1] * c[1] + m[1][2] * c[2],
            m[2][0] * c[0] + m[2][1] * c[1] + m[2][2] * c[2],
        ]
    }

    /// Lattice vectors `[a, b, c]` in Bohr (each entry is a Cartesian 3-vector).
    pub fn lattice_vectors_bohr(&self) -> [[f64; 3]; 3] {
        let m = &self.frac_to_cart;
        [
            [
                m[0][0] * ANGSTROM_TO_BOHR,
                m[1][0] * ANGSTROM_TO_BOHR,
                m[2][0] * ANGSTROM_TO_BOHR,
            ],
            [
                m[0][1] * ANGSTROM_TO_BOHR,
                m[1][1] * ANGSTROM_TO_BOHR,
                m[2][1] * ANGSTROM_TO_BOHR,
            ],
            [
                m[0][2] * ANGSTROM_TO_BOHR,
                m[1][2] * ANGSTROM_TO_BOHR,
                m[2][2] * ANGSTROM_TO_BOHR,
            ],
        ]
    }

    /// Expands asymmetric-unit sites using all space-group symmetry operations into a deduplicated
    /// `PeriodicCell` wrapped into `[0, 1)^3`.
    pub fn to_periodic_cell(&self, charge: i32, multiplicity: usize) -> Result<PeriodicCell, CalcError> {
        let mut atoms: Vec<Atom> = Vec::new();
        let mut fracs: Vec<[f64; 3]> = Vec::new();
        for site in &self.asym_atoms {
            for op in &self.sym_ops {
                let raw = op.apply(site.frac);
                let f = [
                    raw[0].rem_euclid(1.0),
                    raw[1].rem_euclid(1.0),
                    raw[2].rem_euclid(1.0),
                ];
                let cart_ang = self.frac_to_cart_ang(f);
                let mut dup = false;
                for (existing_a, existing_f) in atoms.iter().zip(fracs.iter()) {
                    if existing_a.z != site.z {
                        continue;
                    }
                    let df = [
                        (f[0] - existing_f[0]) - (f[0] - existing_f[0]).round(),
                        (f[1] - existing_f[1]) - (f[1] - existing_f[1]).round(),
                        (f[2] - existing_f[2]) - (f[2] - existing_f[2]).round(),
                    ];
                    let dc = self.frac_to_cart_ang(df);
                    let dist2 = dc[0] * dc[0] + dc[1] * dc[1] + dc[2] * dc[2];
                    if dist2 < 0.05 * 0.05 {
                        dup = true;
                        break;
                    }
                }
                if !dup {
                    atoms.push(Atom::from_angstrom(&site.symbol, cart_ang)?);
                    fracs.push(f);
                }
            }
        }
        PeriodicCell::new(atoms, self.lattice_vectors_bohr(), charge, multiplicity)
    }
}

/// Strips crystallographic uncertainty suffix like `8.235(5)` -> `8.235`.
fn parse_cif_number(raw: &str) -> Result<f64, CalcError> {
    let s = raw.trim().trim_matches('\'').trim_matches('"');
    let base = s.split('(').next().unwrap_or(s).trim();
    if base == "." || base == "?" || base.is_empty() {
        return Err(CalcError::InvalidMolecule(format!(
            "Missing numeric value in CIF token '{raw}'"
        )));
    }
    let val: f64 = base.parse().map_err(|_| {
        CalcError::InvalidMolecule(format!("Invalid numeric value '{raw}' in CIF"))
    })?;
    if !val.is_finite() {
        return Err(CalcError::InvalidMolecule(format!(
            "Non-finite numeric value '{raw}' in CIF"
        )));
    }
    Ok(val)
}

/// Infers a clean element symbol from `_atom_site_type_symbol` or `_atom_site_label`
/// (e.g. `C1A` -> `C`, `Cl2` -> `Cl`, `O1'` -> `O`, `Fe3+` -> `Fe`).
fn normalize_element_symbol(raw: &str) -> Result<(String, u8), CalcError> {
    let s = raw.trim().trim_matches('\'').trim_matches('"');
    let mut letters = String::new();
    for ch in s.chars() {
        if ch.is_ascii_alphabetic() {
            letters.push(ch);
            if letters.len() == 2 {
                break;
            }
        } else {
            break;
        }
    }
    let mut chars = letters.chars();
    let Some(first) = chars.next() else {
        return Err(CalcError::InvalidMolecule(format!(
            "Cannot infer element symbol from CIF atom token '{raw}'"
        )));
    };
    if let Some(second) = chars.next() {
        let two = format!("{}{}", first.to_ascii_uppercase(), second.to_ascii_lowercase());
        if let Ok(z) = atomic_number_from_symbol(&two) {
            return Ok((two, z));
        }
    }
    let one = first.to_ascii_uppercase().to_string();
    let z = atomic_number_from_symbol(&one)?;
    Ok((one, z))
}

/// Tokenizes a CIF line respecting single- and double-quoted strings and `#` comments.
fn tokenize_cif_line(line: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] == b'#' {
            break;
        }
        if bytes[i] == b'\'' || bytes[i] == b'"' {
            let quote = bytes[i];
            i += 1;
            let start = i;
            while i < bytes.len() {
                if bytes[i] == quote
                    && (i + 1 == bytes.len() || bytes[i + 1].is_ascii_whitespace())
                {
                    break;
                }
                i += 1;
            }
            tokens.push(line[start..i].to_string());
            if i < bytes.len() {
                i += 1;
            }
        } else {
            let start = i;
            while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            tokens.push(line[start..i].to_string());
        }
    }
    tokens
}

/// Parses one affine component of a space-group symop like `1/2-x+y` or `-0.5+z`.
fn parse_symop_component(raw: &str) -> Result<([f64; 3], f64), CalcError> {
    let clean: String = raw.chars().filter(|c| !c.is_whitespace()).collect();
    if clean.is_empty() {
        return Err(CalcError::InvalidMolecule(format!(
            "Empty symmetry operation component in '{raw}'"
        )));
    }
    let s = clean.to_ascii_lowercase();
    let mut coeffs = [0.0f64; 3];
    let mut trans = 0.0f64;

    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let mut sign = 1.0f64;
        while i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
            if bytes[i] == b'-' {
                sign = -sign;
            }
            i += 1;
        }
        let start = i;
        while i < bytes.len() && bytes[i] != b'+' && bytes[i] != b'-' {
            i += 1;
        }
        let term = &s[start..i];
        if term.is_empty() {
            continue;
        }
        let axis = if term.ends_with('x') {
            Some(0usize)
        } else if term.ends_with('y') {
            Some(1usize)
        } else if term.ends_with('z') {
            Some(2usize)
        } else {
            None
        };
        let num_str = match axis {
            Some(_) => term[..term.len() - 1].trim_end_matches('*'),
            None => term,
        };
        let val = if num_str.is_empty() {
            if axis.is_some() {
                1.0
            } else {
                0.0
            }
        } else if let Some((num, den)) = num_str.split_once('/') {
            let n: f64 = num.parse().map_err(|_| {
                CalcError::InvalidMolecule(format!("Bad fraction numerator '{num}' in symop '{raw}'"))
            })?;
            let d: f64 = den.parse().map_err(|_| {
                CalcError::InvalidMolecule(format!("Bad fraction denominator '{den}' in symop '{raw}'"))
            })?;
            if !d.is_finite() || d.abs() < 1e-15 {
                return Err(CalcError::InvalidMolecule(format!(
                    "Zero denominator in symop '{raw}'"
                )));
            }
            n / d
        } else {
            num_str.parse::<f64>().map_err(|_| {
                CalcError::InvalidMolecule(format!("Invalid term '{term}' in symop '{raw}'"))
            })?
        };
        match axis {
            Some(k) => coeffs[k] += sign * val,
            None => trans += sign * val,
        }
    }
    Ok((coeffs, trans))
}

/// Parses a space-group symmetry operation string such as `"1/2-x, 1/2+y, -z"`.
pub fn parse_symop(expr: &str) -> Result<SymOp, CalcError> {
    let trimmed = expr.trim().trim_matches('\'').trim_matches('"');
    let parts: Vec<&str> = trimmed.split(',').collect();
    if parts.len() != 3 {
        return Err(CalcError::InvalidMolecule(format!(
            "Expected 3 comma-separated components in symmetry operation '{expr}'"
        )));
    }
    let mut rot = [[0.0f64; 3]; 3];
    let mut trans = [0.0f64; 3];
    for row in 0..3 {
        let (c, t) = parse_symop_component(parts[row])?;
        rot[row] = c;
        trans[row] = t;
    }
    Ok(SymOp {
        rot,
        trans,
        expr: trimmed.to_string(),
    })
}

fn invert_3x3(m: [[f64; 3]; 3]) -> Result<[[f64; 3]; 3], CalcError> {
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    if !det.is_finite() || det.abs() < 1e-12 {
        return Err(CalcError::InvalidMolecule(
            "Singular crystallographic unit cell metric tensor (zero volume)".into(),
        ));
    }
    let inv_det = 1.0 / det;
    Ok([
        [
            (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * inv_det,
            (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * inv_det,
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv_det,
        ],
        [
            (m[1][2] * m[2][0] - m[1][0] * m[2][2]) * inv_det,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv_det,
            (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * inv_det,
        ],
        [
            (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * inv_det,
            (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * inv_det,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv_det,
        ],
    ])
}

/// Parses a crystallographic `.cif` text payload into a validated `CifStructure`.
pub fn parse_cif(content: &str) -> Result<CifStructure, CalcError> {
    let text = content.strip_prefix('\u{feff}').unwrap_or(content);
    let mut a_ang: Option<f64> = None;
    let mut b_ang: Option<f64> = None;
    let mut c_ang: Option<f64> = None;
    let mut alpha_deg: Option<f64> = None;
    let mut beta_deg: Option<f64> = None;
    let mut gamma_deg: Option<f64> = None;
    let mut space_group_name: Option<String> = None;
    let mut sym_ops: Vec<SymOp> = Vec::new();
    let mut asym_atoms: Vec<CifAtomSite> = Vec::new();

    let lines: Vec<&str> = text.lines().collect();
    let mut li = 0usize;
    while li < lines.len() {
        let trimmed = lines[li].trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            li += 1;
            continue;
        }
        if trimmed.eq_ignore_ascii_case("loop_") {
            li += 1;
            let mut tags = Vec::new();
            while li < lines.len() {
                let t = lines[li].trim();
                if t.is_empty() || t.starts_with('#') {
                    li += 1;
                    continue;
                }
                if t.starts_with('_') {
                    tags.push(t.split_whitespace().next().unwrap_or(t).to_ascii_lowercase());
                    li += 1;
                } else {
                    break;
                }
            }
            if tags.is_empty() {
                continue;
            }
            let mut raw_tokens: Vec<String> = Vec::new();
            while li < lines.len() {
                let t = lines[li].trim();
                if t.is_empty() || t.starts_with('#') {
                    li += 1;
                    continue;
                }
                let lower = t.to_ascii_lowercase();
                if t.starts_with('_')
                    || lower == "loop_"
                    || lower.starts_with("data_")
                    || t.starts_with(';')
                {
                    break;
                }
                raw_tokens.extend(tokenize_cif_line(t));
                li += 1;
            }
            let n_cols = tags.len();
            if raw_tokens.len() < n_cols {
                continue;
            }

            let sym_col = tags.iter().position(|t| {
                matches!(
                    t.as_str(),
                    "_symmetry_equiv_pos_as_xyz" | "_space_group_symop_operation_xyz"
                )
            });
            if let Some(sc) = sym_col {
                for row in raw_tokens.chunks_exact(n_cols) {
                    sym_ops.push(parse_symop(&row[sc])?);
                }
                continue;
            }

            let fx_col = tags.iter().position(|t| t == "_atom_site_fract_x");
            let fy_col = tags.iter().position(|t| t == "_atom_site_fract_y");
            let fz_col = tags.iter().position(|t| t == "_atom_site_fract_z");
            if let (Some(cx), Some(cy), Some(cz)) = (fx_col, fy_col, fz_col) {
                let lbl_col = tags.iter().position(|t| t == "_atom_site_label");
                let sym_c = tags.iter().position(|t| t == "_atom_site_type_symbol");
                let occ_col = tags.iter().position(|t| t == "_atom_site_occupancy");
                for row in raw_tokens.chunks_exact(n_cols) {
                    let occ = if let Some(oc) = occ_col {
                        let o_str = row[oc].trim();
                        if o_str == "." || o_str == "?" {
                            1.0
                        } else {
                            parse_cif_number(o_str)?
                        }
                    } else {
                        1.0
                    };
                    if occ <= 1e-4 {
                        continue;
                    }
                    let label = lbl_col
                        .map(|c| row[c].clone())
                        .unwrap_or_else(|| format!("X{}", asym_atoms.len() + 1));
                    let elem_raw = sym_c
                        .map(|c| row[c].as_str())
                        .filter(|s| *s != "." && *s != "?")
                        .unwrap_or(label.as_str());
                    let (symbol, z) = normalize_element_symbol(elem_raw)?;
                    let frac = [
                        parse_cif_number(&row[cx])?,
                        parse_cif_number(&row[cy])?,
                        parse_cif_number(&row[cz])?,
                    ];
                    asym_atoms.push(CifAtomSite {
                        label,
                        symbol,
                        z,
                        frac,
                        occupancy: occ,
                    });
                }
            }
            continue;
        }

        let toks = tokenize_cif_line(trimmed);
        if toks.len() >= 2 && toks[0].starts_with('_') {
            let key = toks[0].to_ascii_lowercase();
            match key.as_str() {
                "_cell_length_a" => a_ang = Some(parse_cif_number(&toks[1])?),
                "_cell_length_b" => b_ang = Some(parse_cif_number(&toks[1])?),
                "_cell_length_c" => c_ang = Some(parse_cif_number(&toks[1])?),
                "_cell_angle_alpha" => alpha_deg = Some(parse_cif_number(&toks[1])?),
                "_cell_angle_beta" => beta_deg = Some(parse_cif_number(&toks[1])?),
                "_cell_angle_gamma" => gamma_deg = Some(parse_cif_number(&toks[1])?),
                "_symmetry_space_group_name_h-m" | "_space_group_name_h-m_alt" => {
                    space_group_name = Some(toks[1..].join(" "));
                }
                _ => {}
            }
        }
        li += 1;
    }

    let a = a_ang.ok_or_else(|| CalcError::InvalidMolecule("CIF missing _cell_length_a".into()))?;
    let b = b_ang.ok_or_else(|| CalcError::InvalidMolecule("CIF missing _cell_length_b".into()))?;
    let c = c_ang.ok_or_else(|| CalcError::InvalidMolecule("CIF missing _cell_length_c".into()))?;
    let alpha = alpha_deg.unwrap_or(90.0);
    let beta = beta_deg.unwrap_or(90.0);
    let gamma = gamma_deg.unwrap_or(90.0);
    if a <= 0.0 || b <= 0.0 || c <= 0.0 {
        return Err(CalcError::InvalidMolecule(
            "CIF unit cell lengths must be strictly positive".into(),
        ));
    }
    if !(0.0 < alpha && alpha < 180.0 && 0.0 < beta && beta < 180.0 && 0.0 < gamma && gamma < 180.0)
    {
        return Err(CalcError::InvalidMolecule(
            "CIF unit cell angles must lie in (0, 180) degrees".into(),
        ));
    }
    if asym_atoms.is_empty() {
        return Err(CalcError::InvalidMolecule(
            "CIF contains no valid _atom_site_* atomic coordinates".into(),
        ));
    }
    if sym_ops.is_empty() {
        sym_ops.push(SymOp::identity());
    }

    let ar = alpha.to_radians();
    let br = beta.to_radians();
    let gr = gamma.to_radians();
    let (ca, cb, cg) = (ar.cos(), br.cos(), gr.cos());
    let sg = gr.sin();
    let vol_factor_sq = 1.0 - ca * ca - cb * cb - cg * cg + 2.0 * ca * cb * cg;
    if vol_factor_sq <= 1e-10 {
        return Err(CalcError::InvalidMolecule(
            "Invalid CIF unit cell angles (non-positive cell volume)".into(),
        ));
    }
    let vol_factor = vol_factor_sq.sqrt();
    let volume_ang3 = a * b * c * vol_factor;

    let frac_to_cart = [
        [a, b * cg, c * cb],
        [0.0, b * sg, c * (ca - cb * cg) / sg],
        [0.0, 0.0, c * vol_factor / sg],
    ];
    let cart_to_frac = invert_3x3(frac_to_cart)?;

    Ok(CifStructure {
        a_ang: a,
        b_ang: b,
        c_ang: c,
        alpha_deg: alpha,
        beta_deg: beta,
        gamma_deg: gamma,
        frac_to_cart,
        cart_to_frac,
        volume_ang3,
        space_group_name,
        sym_ops,
        asym_atoms,
    })
}

/// Loads a `.cif` structure from disk.
pub fn load_cif(path: &Path) -> Result<CifStructure, CalcError> {
    let text = std::fs::read_to_string(path).map_err(|e| {
        CalcError::InvalidMolecule(format!("Failed to read CIF file '{}': {e}", path.display()))
    })?;
    parse_cif(&text)
}

/// Covalent radius table (Angstrom) used for periodic bond-graph reconstruction.
pub fn covalent_radius_ang(z: u8) -> f64 {
    match z {
        1 => 0.31,
        2 => 0.28,
        3 => 1.28,
        4 => 0.96,
        5 => 0.84,
        6 => 0.76,
        7 => 0.71,
        8 => 0.66,
        9 => 0.57,
        10 => 0.58,
        11 => 1.66,
        12 => 1.41,
        13 => 1.21,
        14 => 1.11,
        15 => 1.07,
        16 => 1.05,
        17 => 1.02,
        18 => 1.06,
        26 => 1.32,
        27 => 1.26,
        28 => 1.24,
        29 => 1.32,
        30 => 1.22,
        34 => 1.20,
        35 => 1.20,
        53 => 1.39,
        _ => 1.35,
    }
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// One Brillouin-zone wavevector in both fractional (reciprocal lattice) and Cartesian (`Bohr^-1`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct KPoint {
    pub frac: [f64; 3],
    pub cart_bohr_inv: [f64; 3],
    pub weight: f64,
}

/// Monkhorst–Pack k-point mesh with optional time-reversal symmetry reduction (`k <-> -k`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KMesh {
    pub dims: [usize; 3],
    pub gamma_centered: bool,
    pub trs_reduced: bool,
    pub kpoints: Vec<KPoint>,
}

/// Periodic crystal unit cell in atomic units (Bohr).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PeriodicCell {
    pub molecule: Molecule,
    /// Direct lattice vectors `[a, b, c]` in Bohr (row `i` is vector `a_i`).
    pub a_vecs: [[f64; 3]; 3],
    /// Reciprocal lattice vectors `[b_0, b_1, b_2]` in Bohr^-1 satisfying `a_i · b_j = 2π δ_ij`.
    pub b_vecs: [[f64; 3]; 3],
    /// Unit-cell volume in Bohr^3 (`|a · (b × c)|`).
    pub volume_bohr3: f64,
}

impl PeriodicCell {
    pub fn new(
        atoms: Vec<Atom>,
        a_vecs: [[f64; 3]; 3],
        charge: i32,
        multiplicity: usize,
    ) -> Result<Self, CalcError> {
        if atoms.is_empty() {
            return Err(CalcError::InvalidMolecule(
                "Periodic cell must contain at least one atom".into(),
            ));
        }
        for v in &a_vecs {
            if !v.iter().all(|c| c.is_finite()) {
                return Err(CalcError::InvalidMolecule(
                    "Lattice vectors contain non-finite entries".into(),
                ));
            }
        }
        let c0 = cross3(a_vecs[1], a_vecs[2]);
        let det = dot3(a_vecs[0], c0);
        if !det.is_finite() || det.abs() < 1e-6 {
            return Err(CalcError::InvalidMolecule(
                "Periodic lattice vectors are linearly dependent or have near-zero volume".into(),
            ));
        }
        let scale = (2.0 * PI) / det;
        let c1 = cross3(a_vecs[2], a_vecs[0]);
        let c2 = cross3(a_vecs[0], a_vecs[1]);
        let b_vecs = [
            [c0[0] * scale, c0[1] * scale, c0[2] * scale],
            [c1[0] * scale, c1[1] * scale, c1[2] * scale],
            [c2[0] * scale, c2[1] * scale, c2[2] * scale],
        ];
        // Validate pairwise minimum-image atomic separation
        let cell_tmp = Self {
            molecule: Molecule::new(atoms, charge, multiplicity),
            a_vecs,
            b_vecs,
            volume_bohr3: det.abs(),
        };
        let n = cell_tmp.molecule.atoms.len();
        for i in 0..n {
            let fi = cell_tmp.cart_to_frac_bohr(cell_tmp.molecule.atoms[i].position_bohr);
            for j in (i + 1)..n {
                let fj = cell_tmp.cart_to_frac_bohr(cell_tmp.molecule.atoms[j].position_bohr);
                let df = [
                    (fi[0] - fj[0]) - (fi[0] - fj[0]).round(),
                    (fi[1] - fj[1]) - (fi[1] - fj[1]).round(),
                    (fi[2] - fj[2]) - (fi[2] - fj[2]).round(),
                ];
                let dr = cell_tmp.frac_to_cart_bohr(df);
                let r = (dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2]).sqrt();
                if r < 1e-3 {
                    return Err(CalcError::InvalidMolecule(format!(
                        "Periodic atoms {i} and {j} overlap under PBC (min-image r = {r:.3e} Bohr)"
                    )));
                }
            }
        }
        Ok(cell_tmp)
    }

    pub fn from_molecule_and_lattice(
        mol: &Molecule,
        a_vecs_ang: [[f64; 3]; 3],
    ) -> Result<Self, CalcError> {
        let a_bohr = [
            [
                a_vecs_ang[0][0] * ANGSTROM_TO_BOHR,
                a_vecs_ang[0][1] * ANGSTROM_TO_BOHR,
                a_vecs_ang[0][2] * ANGSTROM_TO_BOHR,
            ],
            [
                a_vecs_ang[1][0] * ANGSTROM_TO_BOHR,
                a_vecs_ang[1][1] * ANGSTROM_TO_BOHR,
                a_vecs_ang[1][2] * ANGSTROM_TO_BOHR,
            ],
            [
                a_vecs_ang[2][0] * ANGSTROM_TO_BOHR,
                a_vecs_ang[2][1] * ANGSTROM_TO_BOHR,
                a_vecs_ang[2][2] * ANGSTROM_TO_BOHR,
            ],
        ];
        Self::new(mol.atoms.clone(), a_bohr, mol.charge, mol.multiplicity)
    }

    #[inline]
    pub fn frac_to_cart_bohr(&self, f: [f64; 3]) -> [f64; 3] {
        let a = &self.a_vecs;
        [
            f[0] * a[0][0] + f[1] * a[1][0] + f[2] * a[2][0],
            f[0] * a[0][1] + f[1] * a[1][1] + f[2] * a[2][1],
            f[0] * a[0][2] + f[1] * a[1][2] + f[2] * a[2][2],
        ]
    }

    #[inline]
    pub fn cart_to_frac_bohr(&self, r: [f64; 3]) -> [f64; 3] {
        let inv2pi = 1.0 / (2.0 * PI);
        [
            dot3(r, self.b_vecs[0]) * inv2pi,
            dot3(r, self.b_vecs[1]) * inv2pi,
            dot3(r, self.b_vecs[2]) * inv2pi,
        ]
    }

    #[inline]
    pub fn k_frac_to_cart(&self, kf: [f64; 3]) -> [f64; 3] {
        let b = &self.b_vecs;
        [
            kf[0] * b[0][0] + kf[1] * b[1][0] + kf[2] * b[2][0],
            kf[0] * b[0][1] + kf[1] * b[1][1] + kf[2] * b[2][1],
            kf[0] * b[0][2] + kf[1] * b[1][2] + kf[2] * b[2][2],
        ]
    }

    /// Returns the perpendicular heights `(h0, h1, h2)` of the unit cell faces in Bohr.
    pub fn cell_heights_bohr(&self) -> [f64; 3] {
        let v = self.volume_bohr3;
        let b0 = (dot3(self.b_vecs[0], self.b_vecs[0])).sqrt();
        let b1 = (dot3(self.b_vecs[1], self.b_vecs[1])).sqrt();
        let b2 = (dot3(self.b_vecs[2], self.b_vecs[2])).sqrt();
        let _ = v;
        [2.0 * PI / b0, 2.0 * PI / b1, 2.0 * PI / b2]
    }

    /// Unit-cell volume in Angstrom^3.
    pub fn volume_ang3(&self) -> f64 {
        self.volume_bohr3 * BOHR_TO_ANGSTROM.powi(3)
    }

    /// Builds a Gamma-centered Monkhorst–Pack k-point mesh matching PySCF `cell.make_kpts(kmesh)`.
    /// When `use_trs` is true, folds `-k` into `k` (keeping weights summing to `1.0`).
    pub fn make_kmesh(&self, dims: [usize; 3], gamma_centered: bool, use_trs: bool) -> Result<KMesh, CalcError> {
        if dims[0] == 0 || dims[1] == 0 || dims[2] == 0 {
            return Err(CalcError::InvalidMolecule(
                "k-mesh dimensions must all be >= 1".into(),
            ));
        }
        let n_tot = dims[0] * dims[1] * dims[2];
        let mut raw_fracs: Vec<[f64; 3]> = Vec::with_capacity(n_tot);
        for i in 0..dims[0] {
            let fx = if gamma_centered {
                let v = (i as f64) / (dims[0] as f64);
                if v >= 0.5 { v - 1.0 } else { v }
            } else {
                (2.0 * (i as f64) - (dims[0] as f64) + 1.0) / (2.0 * (dims[0] as f64))
            };
            for j in 0..dims[1] {
                let fy = if gamma_centered {
                    let v = (j as f64) / (dims[1] as f64);
                    if v >= 0.5 { v - 1.0 } else { v }
                } else {
                    (2.0 * (j as f64) - (dims[1] as f64) + 1.0) / (2.0 * (dims[1] as f64))
                };
                for k in 0..dims[2] {
                    let fz = if gamma_centered {
                        let v = (k as f64) / (dims[2] as f64);
                        if v >= 0.5 { v - 1.0 } else { v }
                    } else {
                        (2.0 * (k as f64) - (dims[2] as f64) + 1.0) / (2.0 * (dims[2] as f64))
                    };
                    raw_fracs.push([fx, fy, fz]);
                }
            }
        }

        // Canonical order: Gamma first when present
        raw_fracs.sort_by(|a, b| {
            let na = a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
            let nb = b[0] * b[0] + b[1] * b[1] + b[2] * b[2];
            na.partial_cmp(&nb).unwrap_or(std::cmp::Ordering::Equal)
        });

        let w_unit = 1.0 / (n_tot as f64);
        let mut kpoints: Vec<KPoint> = Vec::new();
        if !use_trs {
            for f in raw_fracs {
                kpoints.push(KPoint {
                    frac: f,
                    cart_bohr_inv: self.k_frac_to_cart(f),
                    weight: w_unit,
                });
            }
        } else {
            let mut visited = vec![false; n_tot];
            for i in 0..n_tot {
                if visited[i] {
                    continue;
                }
                visited[i] = true;
                let fi = raw_fracs[i];
                let mut mult = 1usize;
                for j in (i + 1)..n_tot {
                    if visited[j] {
                        continue;
                    }
                    let fj = raw_fracs[j];
                    let dx = (fi[0] + fj[0]) - (fi[0] + fj[0]).round();
                    let dy = (fi[1] + fj[1]) - (fi[1] + fj[1]).round();
                    let dz = (fi[2] + fj[2]) - (fi[2] + fj[2]).round();
                    if dx.abs() < 1e-10 && dy.abs() < 1e-10 && dz.abs() < 1e-10 {
                        visited[j] = true;
                        mult += 1;
                    }
                }
                kpoints.push(KPoint {
                    frac: fi,
                    cart_bohr_inv: self.k_frac_to_cart(fi),
                    weight: (mult as f64) * w_unit,
                });
            }
        }
        Ok(KMesh {
            dims,
            gamma_centered,
            trs_reduced: use_trs,
            kpoints,
        })
    }
}

/// Parses `--lattice "ax ay az; bx by bz; cx cy cz"` (in Angstrom).
pub fn parse_lattice_str(raw: &str) -> Result<[[f64; 3]; 3], CalcError> {
    let rows: Vec<&str> = raw.split(';').map(|s| s.trim()).filter(|s| !s.is_empty()).collect();
    if rows.len() != 3 {
        return Err(CalcError::InvalidMolecule(format!(
            "Expected 3 semicolon-separated lattice vectors in --lattice, got '{raw}'"
        )));
    }
    let mut out = [[0.0f64; 3]; 3];
    for (i, r) in rows.iter().enumerate() {
        let cols: Vec<&str> = r
            .split(|c: char| c.is_ascii_whitespace() || c == ',')
            .filter(|s| !s.is_empty())
            .collect();
        if cols.len() != 3 {
            return Err(CalcError::InvalidMolecule(format!(
                "Lattice vector {i} must have 3 components, got '{r}'"
            )));
        }
        for j in 0..3 {
            let v: f64 = cols[j].parse().map_err(|_| {
                CalcError::InvalidMolecule(format!("Invalid number '{}' in --lattice", cols[j]))
            })?;
            if !v.is_finite() {
                return Err(CalcError::InvalidMolecule(
                    "Non-finite entry in --lattice".into(),
                ));
            }
            out[i][j] = v;
        }
    }
    Ok(out)
}

/// Parses `--kmesh "kx,ky,kz"` (or space-separated).
pub fn parse_kmesh_str(raw: &str) -> Result<[usize; 3], CalcError> {
    let parts: Vec<&str> = raw
        .split(|c: char| c == ',' || c == 'x' || c == 'X' || c.is_ascii_whitespace())
        .filter(|s| !s.is_empty())
        .collect();
    if parts.len() != 3 {
        return Err(CalcError::InvalidMolecule(format!(
            "Expected 3 positive integers in --kmesh (e.g. '2,2,2'), got '{raw}'"
        )));
    }
    let mut dims = [0usize; 3];
    for i in 0..3 {
        let v: usize = parts[i].parse().map_err(|_| {
            CalcError::InvalidMolecule(format!("Invalid integer '{}' in --kmesh", parts[i]))
        })?;
        if v == 0 {
            return Err(CalcError::InvalidMolecule(
                "--kmesh entries must all be >= 1".into(),
            ));
        }
        dims[i] = v;
    }
    Ok(dims)
}

/// Parses a VASP `POSCAR` / `CONTCAR` file payload (VASP5 format with species line).
pub fn parse_poscar(content: &str, charge: i32, multiplicity: usize) -> Result<PeriodicCell, CalcError> {
    let text = content.strip_prefix('\u{feff}').unwrap_or(content);
    let lines: Vec<&str> = text.lines().collect();
    if lines.len() < 8 {
        return Err(CalcError::InvalidMolecule(
            "POSCAR file is too short (expected >= 8 lines)".into(),
        ));
    }
    let scale: f64 = lines[1].trim().parse().map_err(|_| {
        CalcError::InvalidMolecule(format!("Invalid POSCAR scale factor '{}'", lines[1].trim()))
    })?;
    if !scale.is_finite() || scale == 0.0 {
        return Err(CalcError::InvalidMolecule(
            "POSCAR scale factor must be finite and non-zero".into(),
        ));
    }
    let mut a_ang = [[0.0f64; 3]; 3];
    for i in 0..3 {
        let toks: Vec<&str> = lines[2 + i].split_whitespace().collect();
        if toks.len() < 3 {
            return Err(CalcError::InvalidMolecule(format!(
                "POSCAR lattice line {} has < 3 numbers",
                i + 1
            )));
        }
        for j in 0..3 {
            a_ang[i][j] = toks[j].parse::<f64>().map_err(|_| {
                CalcError::InvalidMolecule(format!("Invalid POSCAR lattice value '{}'", toks[j]))
            })?;
        }
    }
    let vol_raw = dot3(a_ang[0], cross3(a_ang[1], a_ang[2])).abs();
    let eff_scale = if scale > 0.0 {
        scale
    } else {
        (-scale / vol_raw.max(1e-30)).cbrt()
    };
    let mut a_bohr = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            a_bohr[i][j] = a_ang[i][j] * eff_scale * ANGSTROM_TO_BOHR;
        }
    }

    let species: Vec<&str> = lines[5].split_whitespace().collect();
    if species.is_empty() {
        return Err(CalcError::InvalidMolecule("POSCAR missing species line".into()));
    }
    let counts_line = lines[6].split_whitespace().collect::<Vec<&str>>();
    if counts_line.len() != species.len() {
        return Err(CalcError::InvalidMolecule(
            "POSCAR species count line length does not match species names (use VASP5 format)"
                .into(),
        ));
    }
    let mut symbols: Vec<String> = Vec::new();
    for (&sp, &cnt_s) in species.iter().zip(counts_line.iter()) {
        let _ = atomic_number_from_symbol(sp)?;
        let cnt: usize = cnt_s.parse().map_err(|_| {
            CalcError::InvalidMolecule(format!("Invalid POSCAR atom count '{cnt_s}'"))
        })?;
        for _ in 0..cnt {
            symbols.push(sp.to_string());
        }
    }

    let mut coord_line = 7usize;
    let first_ch = lines[coord_line]
        .trim()
        .chars()
        .next()
        .unwrap_or(' ')
        .to_ascii_lowercase();
    if first_ch == 's' {
        coord_line += 1;
    }
    if coord_line >= lines.len() {
        return Err(CalcError::InvalidMolecule(
            "POSCAR missing coordinate mode line".into(),
        ));
    }
    let mode_ch = lines[coord_line]
        .trim()
        .chars()
        .next()
        .unwrap_or(' ')
        .to_ascii_lowercase();
    let is_direct = matches!(mode_ch, 'd');
    if !matches!(mode_ch, 'd' | 'c' | 'k') {
        return Err(CalcError::InvalidMolecule(format!(
            "Unsupported POSCAR coordinate mode '{}'",
            lines[coord_line].trim()
        )));
    }
    coord_line += 1;

    if coord_line + symbols.len() > lines.len() {
        return Err(CalcError::InvalidMolecule(
            "POSCAR truncated before reading all atomic coordinates".into(),
        ));
    }
    let mut atoms = Vec::with_capacity(symbols.len());
    for (idx, sym) in symbols.iter().enumerate() {
        let toks: Vec<&str> = lines[coord_line + idx].split_whitespace().collect();
        if toks.len() < 3 {
            return Err(CalcError::InvalidMolecule(format!(
                "POSCAR atom {idx} has fewer than 3 coordinates"
            )));
        }
        let c0: f64 = toks[0].parse().map_err(|_| {
            CalcError::InvalidMolecule(format!("Invalid POSCAR coordinate '{}'", toks[0]))
        })?;
        let c1: f64 = toks[1].parse().map_err(|_| {
            CalcError::InvalidMolecule(format!("Invalid POSCAR coordinate '{}'", toks[1]))
        })?;
        let c2: f64 = toks[2].parse().map_err(|_| {
            CalcError::InvalidMolecule(format!("Invalid POSCAR coordinate '{}'", toks[2]))
        })?;
        let pos_bohr = if is_direct {
            [
                c0 * a_bohr[0][0] + c1 * a_bohr[1][0] + c2 * a_bohr[2][0],
                c0 * a_bohr[0][1] + c1 * a_bohr[1][1] + c2 * a_bohr[2][1],
                c0 * a_bohr[0][2] + c1 * a_bohr[1][2] + c2 * a_bohr[2][2],
            ]
        } else {
            [
                c0 * eff_scale * ANGSTROM_TO_BOHR,
                c1 * eff_scale * ANGSTROM_TO_BOHR,
                c2 * eff_scale * ANGSTROM_TO_BOHR,
            ]
        };
        atoms.push(Atom::from_bohr(sym, pos_bohr)?);
    }
    PeriodicCell::new(atoms, a_bohr, charge, multiplicity)
}

/// Loads a VASP `POSCAR` / `CONTCAR` file from disk.
pub fn load_poscar(path: &Path, charge: i32, multiplicity: usize) -> Result<PeriodicCell, CalcError> {
    let text = std::fs::read_to_string(path).map_err(|e| {
        CalcError::InvalidMolecule(format!("Failed to read POSCAR '{}': {e}", path.display()))
    })?;
    parse_poscar(&text, charge, multiplicity)
}

/// Named high-symmetry point on a Brillouin-zone band path.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BandPointLabel {
    pub label: String,
    pub frac: [f64; 3],
    pub index: usize,
    pub dist_bohr_inv: f64,
}

/// Generated k-point path for electronic band structure calculation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BandPath {
    pub path_str: String,
    pub kpoints: Vec<KPoint>,
    pub labels: Vec<BandPointLabel>,
    pub distances_bohr_inv: Vec<f64>,
}

/// Resolves standard FCC / simple cubic / monoclinic high-symmetry k-point labels.
pub fn lookup_high_sym_kpt(label: &str) -> Result<[f64; 3], CalcError> {
    match label.trim().to_ascii_uppercase().as_str() {
        "G" | "GAMMA" | "Γ" => Ok([0.0, 0.0, 0.0]),
        // Standard FCC Brillouin zone (matching Diamond / Silicon primitive cell)
        "X" => Ok([0.5, 0.0, 0.5]),
        "W" => Ok([0.5, 0.25, 0.75]),
        "K" => Ok([0.375, 0.375, 0.75]),
        "L" => Ok([0.5, 0.5, 0.5]),
        "U" => Ok([0.625, 0.25, 0.625]),
        // Common orthorhombic / monoclinic labels
        "Y" => Ok([0.0, 0.5, 0.0]),
        "Z" => Ok([0.0, 0.0, 0.5]),
        "M" => Ok([0.5, 0.5, 0.0]),
        "R" => Ok([0.5, 0.5, 0.5]),
        "A" => Ok([0.0, 0.5, 0.5]),
        "B" => Ok([0.5, 0.0, 0.0]),
        "C" => Ok([0.0, 0.5, 0.5]),
        "D" => Ok([0.5, 0.0, 0.5]),
        "E" => Ok([0.5, 0.5, 0.5]),
        other => Err(CalcError::InvalidMolecule(format!(
            "Unknown high-symmetry k-point label '{other}' in --band-path"
        ))),
    }
}

/// Builds a band-structure k-point path from `--band-path` (e.g. `"L-G-X-U-K-G"` or
/// custom comma-separated fractional coords `"0,0,0:0.5,0,0.5:0.5,0.5,0.5"`).
pub fn build_band_path(
    cell: &PeriodicCell,
    spec: &str,
    npts_per_seg: usize,
) -> Result<BandPath, CalcError> {
    if npts_per_seg < 2 {
        return Err(CalcError::InvalidMolecule(
            "--band-npts must be >= 2".into(),
        ));
    }
    let vertices: Vec<(String, [f64; 3])> = if spec.contains(':') {
        spec.split(':')
            .filter(|s| !s.trim().is_empty())
            .enumerate()
            .map(|(idx, tok)| {
                let coords: Vec<&str> = tok.split(',').collect();
                if coords.len() != 3 {
                    return Err(CalcError::InvalidMolecule(format!(
                        "Custom band vertex '{tok}' must have 3 fractional coordinates"
                    )));
                }
                let f0: f64 = coords[0].trim().parse().map_err(|_| {
                    CalcError::InvalidMolecule(format!("Bad k-coord '{}'", coords[0]))
                })?;
                let f1: f64 = coords[1].trim().parse().map_err(|_| {
                    CalcError::InvalidMolecule(format!("Bad k-coord '{}'", coords[1]))
                })?;
                let f2: f64 = coords[2].trim().parse().map_err(|_| {
                    CalcError::InvalidMolecule(format!("Bad k-coord '{}'", coords[2]))
                })?;
                Ok((format!("K{idx}"), [f0, f1, f2]))
            })
            .collect::<Result<Vec<_>, CalcError>>()?
    } else {
        spec.split(['-', ' ', '>'])
            .filter(|s| !s.trim().is_empty())
            .map(|lbl| {
                let name = lbl.trim().to_ascii_uppercase();
                let frac = lookup_high_sym_kpt(&name)?;
                Ok((name, frac))
            })
            .collect::<Result<Vec<_>, CalcError>>()?
    };

    if vertices.len() < 2 {
        return Err(CalcError::InvalidMolecule(
            "--band-path requires at least 2 k-point vertices".into(),
        ));
    }

    let mut kpoints: Vec<KPoint> = Vec::new();
    let mut distances: Vec<f64> = Vec::new();
    let mut labels: Vec<BandPointLabel> = Vec::new();
    let mut cum_dist = 0.0f64;

    for seg in 0..(vertices.len() - 1) {
        let (ref lbl_a, fa) = vertices[seg];
        let (ref lbl_b, fb) = vertices[seg + 1];
        let start_idx = if seg == 0 {
            labels.push(BandPointLabel {
                label: lbl_a.clone(),
                frac: fa,
                index: 0,
                dist_bohr_inv: 0.0,
            });
            0usize
        } else {
            1usize
        };
        let mut prev_cart = cell.k_frac_to_cart(fa);
        for i in start_idx..npts_per_seg {
            let t = (i as f64) / ((npts_per_seg - 1) as f64);
            let f = [
                fa[0] + t * (fb[0] - fa[0]),
                fa[1] + t * (fb[1] - fa[1]),
                fa[2] + t * (fb[2] - fa[2]),
            ];
            let cart = cell.k_frac_to_cart(f);
            if !kpoints.is_empty() {
                let dx = cart[0] - prev_cart[0];
                let dy = cart[1] - prev_cart[1];
                let dz = cart[2] - prev_cart[2];
                cum_dist += (dx * dx + dy * dy + dz * dz).sqrt();
            }
            prev_cart = cart;
            kpoints.push(KPoint {
                frac: f,
                cart_bohr_inv: cart,
                weight: 1.0,
            });
            distances.push(cum_dist);
        }
        labels.push(BandPointLabel {
            label: lbl_b.clone(),
            frac: fb,
            index: kpoints.len() - 1,
            dist_bohr_inv: cum_dist,
        });
    }

    Ok(BandPath {
        path_str: spec.to_string(),
        kpoints,
        labels,
        distances_bohr_inv: distances,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_diamond_kmesh_and_band_path() {
        let a = 3.567;
        let lat = [
            [0.0, 0.5 * a, 0.5 * a],
            [0.5 * a, 0.0, 0.5 * a],
            [0.5 * a, 0.5 * a, 0.0],
        ];
        let mol = Molecule::new(
            vec![
                Atom::from_angstrom("C", [0.0, 0.0, 0.0]).unwrap(),
                Atom::from_angstrom("C", [0.25 * a, 0.25 * a, 0.25 * a]).unwrap(),
            ],
            0,
            1,
        );
        let cell = PeriodicCell::from_molecule_and_lattice(&mol, lat).unwrap();
        let km = cell.make_kmesh([2, 2, 2], true, true).unwrap();
        let wsum: f64 = km.kpoints.iter().map(|k| k.weight).sum();
        assert!((wsum - 1.0).abs() < 1e-12);
        assert_eq!(km.kpoints.len(), 8); // All 2x2x2 Gamma-centered points are TRIM (k == -k mod G)
        let km3 = cell.make_kmesh([3, 3, 3], true, true).unwrap();
        assert_eq!(km3.kpoints.len(), 14); // 1 Gamma + 13 pairs
        let wsum3: f64 = km3.kpoints.iter().map(|k| k.weight).sum();
        assert!((wsum3 - 1.0).abs() < 1e-12);
        let bp = build_band_path(&cell, "L-G-X-U-K-G", 10).unwrap();
        assert_eq!(bp.labels.len(), 6);
        assert_eq!(bp.kpoints.len(), 10 + 4 * 9);
    }

    #[test]
    fn test_poscar_roundtrip() {
        let poscar = "\
Silicon
5.431
 0.0 0.5 0.5
 0.5 0.0 0.5
 0.5 0.5 0.0
Si
2
Direct
 0.00 0.00 0.00
 0.25 0.25 0.25
";
        let cell = parse_poscar(poscar, 0, 1).unwrap();
        assert_eq!(cell.molecule.atoms.len(), 2);
        let vol_exp = (5.431_f64.powi(3) / 4.0) * ANGSTROM_TO_BOHR.powi(3);
        assert!((cell.volume_bohr3 - vol_exp).abs() / vol_exp < 1e-12);
    }
}
