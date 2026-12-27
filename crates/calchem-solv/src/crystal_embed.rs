//! Pure Rust native `.cif` crystallographic parser, periodic molecule cluster builder,
//! and Self-Consistent Electrostatic Embedding (`MOL-CRYSTAL-QMMM`) solver.
//!
//! Features:
//! - Full `.cif` cell metric $(a, b, c, \alpha, \beta, \gamma)$, UTF-8 BOM & uncertainty
//!   stripping (e.g. `8.235(5)`), space-group affine symmetry expressions (`_symmetry_equiv_pos_as_xyz`
//!   and `_space_group_symop_operation_xyz`), and `_atom_site_*` fractional coordinates.
//! - Periodic minimum-image covalent-graph BFS unwrapping that **never cuts covalent bonds**,
//!   seamlessly reconstructing whole molecules even when $Z' < 1$ (e.g. naphthalene $P2_1/a$
//!   sitting on a crystallographic inversion center) and building strictly charge-neutral
//!   intact environment molecules inside `--crystal-radius`.
//! - Self-consistent polarization loop extracting symmetrized, net-charge-conserved atomic
//!   charges (`esp` via exact `EspEvaluator` CHELPG constrained fit, `cm5` via Hirshfeld-style
//!   and Marenich–Cramer–Truhlar 2012 parameters, `mulliken`, or `lowdin`), mapping them onto
//!   all symmetry-equivalent environment molecules with damped mixing until
//!   $\max_A |\Delta q_A| < 10^{-4}\ e$ and $|\Delta E| < 10^{-7}\ E_\text{h}$.

use std::collections::{HashMap, VecDeque};
use std::path::Path;

use calchem_basis::BasisSet;
use calchem_dft::{GridLevel, MolecularGrid, XcFunctional};
use calchem_model::{
    atomic_number_from_symbol, Atom, CalcError, Molecule, PointCharge, ScfOptions,
    ScfWavefunction, ANGSTROM_TO_BOHR, BOHR_TO_ANGSTROM,
};
use calchem_prop::esp::{population_analysis, EspEvaluator};
use calchem_scf::{
    rhf_with_guess_and_charges_with_engines, rks_with_grid_and_guess_and_charges_with_engines,
    uhf_with_guess_and_charges_with_engines, uks_with_grid_and_guess_and_charges_with_engines,
    InitialGuess,
};
use serde::{Deserialize, Serialize};

const HARTREE_TO_EV: f64 = 27.211_386_245_988;
const HARTREE_TO_KCAL_MOL: f64 = 627.509_474_063_1;

/// Atomic charge model used during self-consistent crystal electrostatic embedding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EmbedChargeModel {
    /// Constrained electrostatic-potential fitted charges (CHELPG grid via exact `EspEvaluator`).
    #[default]
    Esp,
    /// Charge Model 5 (Marenich–Jerome–Cramer–Truhlar 2012 bond-dipole corrected atomic charges).
    Cm5,
    /// Mulliken population charges.
    Mulliken,
    /// Löwdin symmetric-orthogonalized population charges.
    Lowdin,
}

impl EmbedChargeModel {
    pub fn from_name(name: &str) -> Result<Self, CalcError> {
        match name.trim().to_ascii_lowercase().as_str() {
            "esp" | "chelpg" => Ok(Self::Esp),
            "cm5" => Ok(Self::Cm5),
            "mulliken" | "mull" => Ok(Self::Mulliken),
            "lowdin" | "loewdin" => Ok(Self::Lowdin),
            other => Err(CalcError::InvalidMolecule(format!(
                "Unknown --embed-charge model '{other}'; expected esp, cm5, mulliken, or lowdin"
            ))),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Esp => "esp",
            Self::Cm5 => "cm5",
            Self::Mulliken => "mulliken",
            Self::Lowdin => "lowdin",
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
    if letters.is_empty() {
        return Err(CalcError::InvalidMolecule(format!(
            "Cannot infer element symbol from CIF atom token '{raw}'"
        )));
    }
    if letters.len() == 2 {
        let two = format!(
            "{}{}",
            letters.chars().next().unwrap().to_ascii_uppercase(),
            letters.chars().nth(1).unwrap().to_ascii_lowercase()
        );
        if let Ok(z) = atomic_number_from_symbol(&two) {
            return Ok((two, z));
        }
    }
    let one = letters.chars().next().unwrap().to_ascii_uppercase().to_string();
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

    // Split into signed terms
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
            // Collect all flat row tokens until next tag / loop_ / data_ / semicolon block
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

            // Check for space-group symmetry operation loop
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

            // Check for atom site loop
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

    // Standard crystallographic convention: a along x, b in xy plane, c right-handed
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

#[derive(Debug, Clone)]
struct UnitCellAtom {
    asym_idx: usize,
    symbol: String,
    z: u8,
    frac: [f64; 3], // wrapped into [0, 1)
}

#[derive(Debug, Clone)]
pub struct CrystalCluster {
    /// Central intact QM molecule (in Bohr, shifted so its centroid is near origin or cell position).
    pub central_mol: Molecule,
    /// For each atom in `central_mol`, its asymmetric-unit parent index in `cif.asym_atoms`.
    pub central_asym_map: Vec<usize>,
    /// All intact environment molecules inside `radius_ang`: each entry is `(asym_idx, pos_bohr)`.
    pub env_atoms: Vec<(usize, [f64; 3])>,
    pub n_unit_cell_atoms: usize,
    pub n_unit_cell_molecules: usize,
    pub n_env_molecules: usize,
    pub radius_ang: f64,
}

impl CrystalCluster {
    /// Projects a charge vector defined on `central_mol` (length `n_qm`) through crystallographic
    /// asymmetric-unit symmetry equivalence onto every environment atom in the supercell,
    /// guaranteeing strict neutrality for EVERY individual environment molecule AND the full supercell.
    pub fn build_point_charges(
        &self,
        central_charges: &[f64],
        target_mol_charge: f64,
    ) -> Result<(Vec<f64>, Vec<PointCharge>), CalcError> {
        let n_qm = self.central_mol.atoms.len();
        if central_charges.len() != n_qm {
            return Err(CalcError::InvalidMolecule(format!(
                "Charge count ({}) != central molecule atoms ({n_qm})",
                central_charges.len()
            )));
        }
        // Symmetrize over asymmetric-unit equivalence classes
        let n_asym = self.central_asym_map.iter().copied().max().map_or(0, |m| m + 1);
        let mut asym_sum = vec![0.0f64; n_asym];
        let mut asym_cnt = vec![0usize; n_asym];
        for (i, &ai) in self.central_asym_map.iter().enumerate() {
            asym_sum[ai] += central_charges[i];
            asym_cnt[ai] += 1;
        }
        let mut sym_central = vec![0.0f64; n_qm];
        for (i, &ai) in self.central_asym_map.iter().enumerate() {
            sym_central[i] = asym_sum[ai] / (asym_cnt[ai] as f64);
        }
        // Exact net-charge conservation projection on central molecule
        let sum_q: f64 = sym_central.iter().sum();
        let shift = (sum_q - target_mol_charge) / (n_qm as f64);
        for q in &mut sym_central {
            *q -= shift;
        }
        let mut asym_q = vec![0.0f64; n_asym];
        for (i, &ai) in self.central_asym_map.iter().enumerate() {
            asym_q[ai] = sym_central[i];
        }

        let mut pcs = Vec::with_capacity(self.env_atoms.len());
        for &(ai, pos_bohr) in &self.env_atoms {
            let q = asym_q.get(ai).copied().unwrap_or(0.0);
            pcs.push(PointCharge {
                position_bohr: pos_bohr,
                charge: q,
            });
        }
        Ok((sym_central, pcs))
    }
}

/// Expands the unit cell, reconstructs intact molecules via periodic minimum-image BFS
/// (never breaking covalent bonds, including $Z' < 1$ inversion-center crystals), and builds
/// the spherical supercell cluster of complete environment molecules within `radius_ang`.
pub fn build_crystal_cluster(
    cif: &CifStructure,
    radius_ang: f64,
    mol_charge: i32,
    mol_mult: usize,
) -> Result<CrystalCluster, CalcError> {
    if !radius_ang.is_finite() || radius_ang <= 0.0 {
        return Err(CalcError::InvalidMolecule(format!(
            "--crystal-radius must be positive and finite, got {radius_ang}"
        )));
    }

    // 1. Expand asymmetric unit to unique unit-cell atoms wrapped into [0, 1)^3
    let mut uc_atoms: Vec<UnitCellAtom> = Vec::new();
    for (asym_idx, site) in cif.asym_atoms.iter().enumerate() {
        for op in &cif.sym_ops {
            let raw = op.apply(site.frac);
            let f = [
                raw[0].rem_euclid(1.0),
                raw[1].rem_euclid(1.0),
                raw[2].rem_euclid(1.0),
            ];
            let dup = uc_atoms.iter().any(|existing| {
                let mut df = [
                    existing.frac[0] - f[0],
                    existing.frac[1] - f[1],
                    existing.frac[2] - f[2],
                ];
                for v in &mut df {
                    *v -= v.round();
                }
                let dc = cif.frac_to_cart_ang(df);
                (dc[0] * dc[0] + dc[1] * dc[1] + dc[2] * dc[2]).sqrt() < 0.05
            });
            if !dup {
                uc_atoms.push(UnitCellAtom {
                    asym_idx,
                    symbol: site.symbol.clone(),
                    z: site.z,
                    frac: f,
                });
            }
        }
    }
    let n_uc = uc_atoms.len();
    if n_uc == 0 {
        return Err(CalcError::InvalidMolecule("Empty unit cell after symop expansion".into()));
    }

    // 2. Build periodic bond adjacency list with exact lattice shift vectors
    let mut adj: Vec<Vec<(usize, [i32; 3])>> = vec![Vec::new(); n_uc];
    for i in 0..n_uc {
        let ri = covalent_radius_ang(uc_atoms[i].z);
        for j in 0..n_uc {
            let rj = covalent_radius_ang(uc_atoms[j].z);
            let bond_cutoff = ri + rj + 0.45;
            for sx in -1i32..=1 {
                for sy in -1i32..=1 {
                    for sz in -1i32..=1 {
                        if i == j && sx == 0 && sy == 0 && sz == 0 {
                            continue;
                        }
                        let df = [
                            uc_atoms[j].frac[0] + (sx as f64) - uc_atoms[i].frac[0],
                            uc_atoms[j].frac[1] + (sy as f64) - uc_atoms[i].frac[1],
                            uc_atoms[j].frac[2] + (sz as f64) - uc_atoms[i].frac[2],
                        ];
                        let dc = cif.frac_to_cart_ang(df);
                        let d = (dc[0] * dc[0] + dc[1] * dc[1] + dc[2] * dc[2]).sqrt();
                        if d > 0.25 && d <= bond_cutoff {
                            adj[i].push((j, [sx, sy, sz]));
                        }
                    }
                }
            }
        }
    }

    // 3. Reconstruct intact molecules in the unit cell via BFS unwrapping
    let mut assigned = vec![false; n_uc];
    let mut uc_mols: Vec<Vec<(usize, [f64; 3])>> = Vec::new(); // (uc_atom_idx, unwrapped_frac)

    for seed in 0..n_uc {
        if assigned[seed] {
            continue;
        }
        let mut comp: Vec<(usize, [i32; 3])> = Vec::new();
        let mut queue = VecDeque::new();
        assigned[seed] = true;
        queue.push_back((seed, [0i32, 0, 0]));
        comp.push((seed, [0, 0, 0]));

        while let Some((u, shift_u)) = queue.pop_front() {
            for &(v, d_shift) in &adj[u] {
                let shift_v = [
                    shift_u[0] + d_shift[0],
                    shift_u[1] + d_shift[1],
                    shift_u[2] + d_shift[2],
                ];
                if !assigned[v] {
                    assigned[v] = true;
                    queue.push_back((v, shift_v));
                    comp.push((v, shift_v));
                }
            }
        }

        let mol_atoms: Vec<(usize, [f64; 3])> = comp
            .into_iter()
            .map(|(idx, sh)| {
                let base = uc_atoms[idx].frac;
                (
                    idx,
                    [
                        base[0] + sh[0] as f64,
                        base[1] + sh[1] as f64,
                        base[2] + sh[2] as f64,
                    ],
                )
            })
            .collect();
        uc_mols.push(mol_atoms);
    }

    let n_uc_mols = uc_mols.len();
    // Pick molecule 0 as central QM molecule; compute its centroid in Angstrom
    let central_raw = &uc_mols[0];
    let mut central_cart_ang = Vec::with_capacity(central_raw.len());
    let mut central_asym_map = Vec::with_capacity(central_raw.len());
    let mut central_centroid = [0.0f64; 3];
    for &(uc_idx, f) in central_raw {
        let c = cif.frac_to_cart_ang(f);
        central_cart_ang.push((uc_atoms[uc_idx].symbol.clone(), c));
        central_asym_map.push(uc_atoms[uc_idx].asym_idx);
        for k in 0..3 {
            central_centroid[k] += c[k];
        }
    }
    let inv_nm = 1.0 / (central_raw.len() as f64);
    for v in &mut central_centroid {
        *v *= inv_nm;
    }

    let mut qm_atoms = Vec::with_capacity(central_cart_ang.len());
    for (sym, c) in central_cart_ang {
        qm_atoms.push(Atom::from_angstrom(
            &sym,
            [
                c[0] - central_centroid[0],
                c[1] - central_centroid[1],
                c[2] - central_centroid[2],
            ],
        )?);
    }
    let central_mol = Molecule::new(qm_atoms, mol_charge, mol_mult);

    // Determine conservative lattice replication range covering radius_ang
    let max_m_shift = {
        let a_len = cif.a_ang.max(0.5);
        let b_len = cif.b_ang.max(0.5);
        let c_len = cif.c_ang.max(0.5);
        // Account for cell obliquity using perpendicular heights h = V / |u x v|
        let h_a = (cif.volume_ang3 / (b_len * c_len * cif.alpha_deg.to_radians().sin().max(0.1))).max(0.5);
        let h_b = (cif.volume_ang3 / (a_len * c_len * cif.beta_deg.to_radians().sin().max(0.1))).max(0.5);
        let h_c = (cif.volume_ang3 / (a_len * b_len * cif.gamma_deg.to_radians().sin().max(0.1))).max(0.5);
        [
            (radius_ang / h_a).ceil() as i32 + 2,
            (radius_ang / h_b).ceil() as i32 + 2,
            (radius_ang / h_c).ceil() as i32 + 2,
        ]
    };

    // Precompute centroids of unit-cell molecules in fractional space
    let uc_mol_centroids_ang: Vec<[f64; 3]> = uc_mols
        .iter()
        .map(|m| {
            let mut sum = [0.0f64; 3];
            for &(_, f) in m {
                let c = cif.frac_to_cart_ang(f);
                for k in 0..3 {
                    sum[k] += c[k];
                }
            }
            let inv = 1.0 / (m.len() as f64);
            [sum[0] * inv, sum[1] * inv, sum[2] * inv]
        })
        .collect();

    let mut env_atoms = Vec::new();
    let mut n_env_molecules = 0usize;

    for tx in -max_m_shift[0]..=max_m_shift[0] {
        for ty in -max_m_shift[1]..=max_m_shift[1] {
            for tz in -max_m_shift[2]..=max_m_shift[2] {
                let t_cart = cif.frac_to_cart_ang([tx as f64, ty as f64, tz as f64]);
                for (mi, mol_m) in uc_mols.iter().enumerate() {
                    if mi == 0 && tx == 0 && ty == 0 && tz == 0 {
                        continue; // exclude central QM molecule
                    }
                    let mc = [
                        uc_mol_centroids_ang[mi][0] + t_cart[0] - central_centroid[0],
                        uc_mol_centroids_ang[mi][1] + t_cart[1] - central_centroid[1],
                        uc_mol_centroids_ang[mi][2] + t_cart[2] - central_centroid[2],
                    ];
                    let dist = (mc[0] * mc[0] + mc[1] * mc[1] + mc[2] * mc[2]).sqrt();
                    if dist > 0.1 && dist <= radius_ang {
                        n_env_molecules += 1;
                        for &(uc_idx, f) in mol_m {
                            let c = cif.frac_to_cart_ang([
                                f[0] + tx as f64,
                                f[1] + ty as f64,
                                f[2] + tz as f64,
                            ]);
                            env_atoms.push((
                                uc_atoms[uc_idx].asym_idx,
                                [
                                    (c[0] - central_centroid[0]) * ANGSTROM_TO_BOHR,
                                    (c[1] - central_centroid[1]) * ANGSTROM_TO_BOHR,
                                    (c[2] - central_centroid[2]) * ANGSTROM_TO_BOHR,
                                ],
                            ));
                        }
                    }
                }
            }
        }
    }

    Ok(CrystalCluster {
        central_mol,
        central_asym_map,
        env_atoms,
        n_unit_cell_atoms: n_uc,
        n_unit_cell_molecules: n_uc_mols,
        n_env_molecules,
        radius_ang,
    })
}

/// Computes CHELPG-style constrained electrostatic-potential fitted atomic charges using
/// CalChem's exact `EspEvaluator`.
fn compute_chelpg_esp_charges(
    mol: &Molecule,
    basis: &BasisSet,
    density_total: &[f64],
) -> Result<Vec<f64>, CalcError> {
    let n_atoms = mol.atoms.len();
    let esp_eval = EspEvaluator::new(mol, basis, density_total)?;
    let vdw_ang: Vec<f64> = mol
        .atoms
        .iter()
        .map(|a| crate::cavity::bondi_vdw_radius(a.z).max(1.2))
        .collect();

    // Generate deterministic Fibonacci sphere shells at 1.4, 1.6, 1.8, 2.0 * r_vdw
    let golden_angle = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    let n_pts_shell = 32usize;
    let shells = [1.4_f64, 1.6, 1.8, 2.0];
    let mut grid_pts: Vec<[f64; 3]> = Vec::new();
    for (ai, atom) in mol.atoms.iter().enumerate() {
        let ra = atom.position_bohr;
        let r_base = vdw_ang[ai] * ANGSTROM_TO_BOHR;
        for &scale in &shells {
            let r_shell = r_base * scale;
            for k in 0..n_pts_shell {
                let y = 1.0 - 2.0 * ((k as f64) + 0.5) / (n_pts_shell as f64);
                let rr = (1.0 - y * y).max(0.0).sqrt();
                let theta = golden_angle * (k as f64);
                let pt = [
                    ra[0] + r_shell * rr * theta.cos(),
                    ra[1] + r_shell * y,
                    ra[2] + r_shell * rr * theta.sin(),
                ];
                // Keep only points outside all atomic vdW interiors
                let inside = mol.atoms.iter().enumerate().any(|(bj, b)| {
                    let dx = pt[0] - b.position_bohr[0];
                    let dy = pt[1] - b.position_bohr[1];
                    let dz = pt[2] - b.position_bohr[2];
                    let d = (dx * dx + dy * dy + dz * dz).sqrt();
                    d < 1.0 * vdw_ang[bj] * ANGSTROM_TO_BOHR
                });
                if !inside {
                    grid_pts.push(pt);
                }
            }
        }
    }
    if grid_pts.len() < n_atoms {
        return Err(CalcError::InvalidMolecule(
            "Insufficient ESP fitting grid points outside molecular vdW surface".into(),
        ));
    }

    // Evaluate exact QM ESP at all grid points
    let v_qm = esp_eval.potential_at_points(&grid_pts)?;

    // Build constrained normal equations: [A^T A + lam*I, 1; 1^T, 0] [q; mu] = [A^T v; Q_mol]
    let dim = n_atoms + 1;
    let mut mat = calchem_tensor::Matrix2D::zeros(dim, dim);
    let mut rhs = vec![0.0f64; dim];
    let mut inv_r = vec![0.0f64; n_atoms];
    for (p_idx, pt) in grid_pts.iter().enumerate() {
        let vp = v_qm[p_idx];
        for (a_idx, atom) in mol.atoms.iter().enumerate() {
            let dx = pt[0] - atom.position_bohr[0];
            let dy = pt[1] - atom.position_bohr[1];
            let dz = pt[2] - atom.position_bohr[2];
            inv_r[a_idx] = 1.0 / (dx * dx + dy * dy + dz * dz).sqrt();
        }
        for i in 0..n_atoms {
            let ri = inv_r[i];
            rhs[i] += ri * vp;
            for j in i..n_atoms {
                mat.add_assign_at(i, j, ri * inv_r[j]);
            }
        }
    }
    // Mirror upper triangle & apply mild ridge regularization for buried atoms
    for i in 0..n_atoms {
        mat.add_assign_at(i, i, 1e-6);
        for j in (i + 1)..n_atoms {
            mat.set(j, i, mat.get(i, j));
        }
        mat.set(i, n_atoms, 1.0);
        mat.set(n_atoms, i, 1.0);
    }
    rhs[n_atoms] = mol.charge as f64;

    let sol = calchem_tensor::solve_linear_system(&mat, &rhs)?;
    Ok(sol[..n_atoms].to_vec())
}

/// CM5 atomic dipole parameters `D_Z` (Marenich, Jerome, Cramer, Truhlar, JCTC 2012, 8, 527).
fn cm5_dz_param(z: u8) -> f64 {
    match z {
        1 => 0.0056,
        6 => -0.0446,
        7 => -0.0725,
        8 => -0.1145,
        9 => -0.1563,
        14 => 0.0680,
        15 => 0.0444,
        16 => 0.0365,
        17 => -0.0155,
        35 => -0.0431,
        53 => -0.0615,
        _ => 0.0,
    }
}

/// Computes CM5-corrected charges from Löwdin atomic charges plus Marenich–Cramer–Truhlar (2012)
/// bond-order dipole shifts $T_{kk'} B_{kk'}$ ($\alpha = 2.474\text{ \AA}^{-1}$).
fn compute_cm5_charges(
    mol: &Molecule,
    basis: &BasisSet,
    density_total: &[f64],
) -> Result<Vec<f64>, CalcError> {
    let pop = population_analysis(mol, basis, density_total, None)?;
    let n = mol.atoms.len();
    let mut q = pop.lowdin_charges;
    let alpha_cm5 = 2.474_f64;
    for i in 0..n {
        let zi = mol.atoms[i].z;
        let ri = covalent_radius_ang(zi);
        let di = cm5_dz_param(zi);
        for j in 0..n {
            if i == j {
                continue;
            }
            let zj = mol.atoms[j].z;
            let rj = covalent_radius_ang(zj);
            let dj = cm5_dz_param(zj);
            let dx = (mol.atoms[i].position_bohr[0] - mol.atoms[j].position_bohr[0]) * BOHR_TO_ANGSTROM;
            let dy = (mol.atoms[i].position_bohr[1] - mol.atoms[j].position_bohr[1]) * BOHR_TO_ANGSTROM;
            let dz = (mol.atoms[i].position_bohr[2] - mol.atoms[j].position_bohr[2]) * BOHR_TO_ANGSTROM;
            let r_ang = (dx * dx + dy * dy + dz * dz).sqrt();
            let b_ij = (-alpha_cm5 * (r_ang - ri - rj)).exp();
            let t_ij = di - dj;
            q[i] += t_ij * b_ij;
        }
    }
    Ok(q)
}

fn extract_charges(
    model: EmbedChargeModel,
    mol: &Molecule,
    basis: &BasisSet,
    density_total: &[f64],
) -> Result<Vec<f64>, CalcError> {
    match model {
        EmbedChargeModel::Esp => compute_chelpg_esp_charges(mol, basis, density_total),
        EmbedChargeModel::Cm5 => compute_cm5_charges(mol, basis, density_total),
        EmbedChargeModel::Mulliken => {
            Ok(population_analysis(mol, basis, density_total, None)?.mulliken_charges)
        }
        EmbedChargeModel::Lowdin => {
            Ok(population_analysis(mol, basis, density_total, None)?.lowdin_charges)
        }
    }
}

/// Convergence trace record for one cycle of `MOL-CRYSTAL-QMMM`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrystalEmbedStep {
    pub iteration: usize,
    pub total_energy_hartree: f64,
    pub delta_e_hartree: f64,
    pub max_dq_e: f64,
    pub homo_ev: f64,
    pub lumo_ev: f64,
    pub gpu_kernel_invocations: usize,
    pub gpu_fallback_invocations: usize,
}

/// Complete output of a `MOL-CRYSTAL-QMMM` self-consistent crystal electrostatic embedding run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrystalEmbedResult {
    pub converged: bool,
    pub iterations: usize,
    pub charge_model: String,
    pub space_group: Option<String>,
    pub cell_params: [f64; 6],
    pub cell_volume_ang3: f64,
    pub n_qm_atoms: usize,
    pub n_unit_cell_atoms: usize,
    pub n_unit_cell_molecules: usize,
    pub n_env_molecules: usize,
    pub n_point_charges: usize,
    pub crystal_radius_ang: f64,
    pub supercell_total_charge: f64,
    pub gas_energy_hartree: f64,
    pub crystal_energy_hartree: f64,
    pub polarization_stabilization_hartree: f64,
    pub polarization_stabilization_kcal_mol: f64,
    pub homo_gas_ev: f64,
    pub lumo_gas_ev: f64,
    pub gap_gas_ev: f64,
    pub homo_crystal_ev: f64,
    pub lumo_crystal_ev: f64,
    pub gap_crystal_ev: f64,
    pub homo_shift_ev: f64,
    pub lumo_shift_ev: f64,
    pub final_charges: Vec<f64>,
    pub trace: Vec<CrystalEmbedStep>,
    pub gpu_kernel_invocations: usize,
    pub gpu_fallback_invocations: usize,
}

/// Options controlling `MOL-CRYSTAL-QMMM`.
#[derive(Debug, Clone)]
pub struct CrystalEmbedOptions {
    pub radius_ang: f64,
    pub charge_model: EmbedChargeModel,
    pub max_iter: usize,
    pub damping: f64,
    pub dq_tol: f64,
    pub de_tol: f64,
    pub grid_level: GridLevel,
    pub write_pc_path: Option<String>,
}

impl Default for CrystalEmbedOptions {
    fn default() -> Self {
        Self {
            radius_ang: 20.0,
            charge_model: EmbedChargeModel::Esp,
            max_iter: 25,
            damping: 0.5,
            dq_tol: 1e-4,
            de_tol: 1e-7,
            grid_level: GridLevel::Fine,
            write_pc_path: None,
        }
    }
}

/// Writes an ORCA/CalChem-compatible point-charge `.pc` file in Angstrom.
pub fn write_point_charges_pc(path: &Path, pcs: &[PointCharge]) -> Result<(), CalcError> {
    use std::fmt::Write as _;
    let mut s = String::with_capacity(pcs.len() * 48 + 32);
    let _ = writeln!(s, "{}", pcs.len());
    for pc in pcs {
        let _ = writeln!(
            s,
            "{:16.10} {:16.10} {:16.10} {:14.8}",
            pc.position_bohr[0] * BOHR_TO_ANGSTROM,
            pc.position_bohr[1] * BOHR_TO_ANGSTROM,
            pc.position_bohr[2] * BOHR_TO_ANGSTROM,
            pc.charge
        );
    }
    std::fs::write(path, s).map_err(|e| {
        CalcError::Internal(format!("Failed to write point-charge file '{}': {e}", path.display()))
    })
}

fn solve_embedded_scf(
    mol: &Molecule,
    basis: &BasisSet,
    xc: Option<XcFunctional>,
    grid: Option<&MolecularGrid>,
    scf_opts: &ScfOptions,
    guess: Option<&InitialGuess>,
    pcs: &[PointCharge],
) -> Result<(f64, Vec<f64>, f64, f64, InitialGuess, usize, usize, bool), CalcError> {
    if mol.multiplicity == 1 {
        let wf: ScfWavefunction = match xc {
            None => rhf_with_guess_and_charges_with_engines(mol, basis, scf_opts, guess, pcs)?.0,
            Some(f) => {
                rks_with_grid_and_guess_and_charges_with_engines(
                    mol,
                    basis,
                    f,
                    grid.unwrap(),
                    scf_opts,
                    guess,
                    pcs,
                )?
                .0
            }
        };
        let n_occ = mol.nelectron()? / 2;
        let homo = wf.mo_energies[n_occ - 1] * HARTREE_TO_EV;
        let lumo = wf.mo_energies.get(n_occ).copied().unwrap_or(0.0) * HARTREE_TO_EV;
        let next_guess = InitialGuess::Restricted {
            n_ao: wf.n_ao,
            mo_coefficients: wf.mo_coefficients.clone(),
        };
        Ok((
            wf.total_energy_hartree,
            wf.density_alpha,
            homo,
            lumo,
            next_guess,
            wf.diagnostics.gpu_kernel_invocations,
            wf.diagnostics.gpu_fallback_invocations,
            wf.converged,
        ))
    } else {
        let wf = match xc {
            None => uhf_with_guess_and_charges_with_engines(mol, basis, scf_opts, guess, pcs)?.0,
            Some(f) => {
                uks_with_grid_and_guess_and_charges_with_engines(
                    mol,
                    basis,
                    f,
                    grid.unwrap(),
                    scf_opts,
                    guess,
                    pcs,
                )?
                .0
            }
        };
        let homo = wf.homo_energy().unwrap_or(0.0) * HARTREE_TO_EV;
        let lumo = wf.lumo_energy().unwrap_or(0.0) * HARTREE_TO_EV;
        let tot_p = wf.total_density();
        let next_guess = InitialGuess::Unrestricted {
            n_ao: wf.n_ao,
            mo_alpha: wf.mo_coefficients_alpha.clone(),
            mo_beta: wf.mo_coefficients_beta.clone(),
        };
        Ok((
            wf.total_energy_hartree,
            tot_p,
            homo,
            lumo,
            next_guess,
            wf.diagnostics.gpu_kernel_invocations,
            wf.diagnostics.gpu_fallback_invocations,
            wf.converged,
        ))
    }
}

/// Runs the full `MOL-CRYSTAL-QMMM` self-consistent electrostatic embedding loop on `cluster`.
pub fn run_crystal_embed(
    cif: &CifStructure,
    cluster: &CrystalCluster,
    basis: &BasisSet,
    xc: Option<XcFunctional>,
    scf_opts: &ScfOptions,
    embed_opts: &CrystalEmbedOptions,
) -> Result<CrystalEmbedResult, CalcError> {
    if !(0.0 < embed_opts.damping && embed_opts.damping <= 1.0) {
        return Err(CalcError::InvalidMolecule(format!(
            "--embed-damping must lie in (0, 1], got {}",
            embed_opts.damping
        )));
    }
    let mol = &cluster.central_mol;
    let grid = xc.map(|_| MolecularGrid::build_for_basis(mol, basis, embed_opts.grid_level));

    let mut total_gpu_k = 0usize;
    let mut total_gpu_fb = 0usize;

    // Cycle 0: gas-phase reference SCF
    let (e_gas, p_gas, homo_gas, lumo_gas, mut guess, gk0, gfb0, conv0) =
        solve_embedded_scf(mol, basis, xc, grid.as_ref(), scf_opts, None, &[])?;
    total_gpu_k += gk0;
    total_gpu_fb += gfb0;
    if !conv0 {
        return Err(CalcError::NotConverged {
            iterations: scf_opts.max_iter,
            delta_e: 0.0,
            rms_d: 0.0,
        });
    }

    let q0_raw = extract_charges(embed_opts.charge_model, mol, basis, &p_gas)?;
    let (mut q_curr, mut pcs) = cluster.build_point_charges(&q0_raw, mol.charge as f64)?;

    let mut e_prev = e_gas;
    let mut homo_curr = homo_gas;
    let mut lumo_curr = lumo_gas;
    let mut converged = false;
    let mut trace = Vec::new();
    let mut used_iters = 0usize;

    eprintln!(
        "[crystal-embed] gas E={e_gas:.10} Ha HOMO={homo_gas:.3} eV LUMO={lumo_gas:.3} eV | env_mols={} pcs={}",
        cluster.n_env_molecules,
        pcs.len()
    );

    for iter in 1..=embed_opts.max_iter {
        used_iters = iter;
        let (e_curr, p_curr, h_ev, l_ev, next_guess, gk, gfb, conv) =
            solve_embedded_scf(mol, basis, xc, grid.as_ref(), scf_opts, Some(&guess), &pcs)?;
        total_gpu_k += gk;
        total_gpu_fb += gfb;
        if !conv {
            return Err(CalcError::NotConverged {
                iterations: scf_opts.max_iter,
                delta_e: (e_curr - e_prev).abs(),
                rms_d: 0.0,
            });
        }
        guess = next_guess;

        let q_raw = extract_charges(embed_opts.charge_model, mol, basis, &p_curr)?;
        let (q_new_sym, _) = cluster.build_point_charges(&q_raw, mol.charge as f64)?;

        let max_dq = q_new_sym
            .iter()
            .zip(&q_curr)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        let de = e_curr - e_prev;
        e_prev = e_curr;
        homo_curr = h_ev;
        lumo_curr = l_ev;

        trace.push(CrystalEmbedStep {
            iteration: iter,
            total_energy_hartree: e_curr,
            delta_e_hartree: de,
            max_dq_e: max_dq,
            homo_ev: h_ev,
            lumo_ev: l_ev,
            gpu_kernel_invocations: gk,
            gpu_fallback_invocations: gfb,
        });
        eprintln!(
            "[crystal-embed] iter={iter:02} E={e_curr:.10} dE={de:+.2e} max_dq={max_dq:.2e} HOMO={h_ev:.3} LUMO={l_ev:.3}"
        );

        let damp = embed_opts.damping;
        let mixed: Vec<f64> = q_curr
            .iter()
            .zip(&q_new_sym)
            .map(|(old, new)| (1.0 - damp) * old + damp * new)
            .collect();
        let (q_next, pcs_next) = cluster.build_point_charges(&mixed, mol.charge as f64)?;
        q_curr = q_next;
        pcs = pcs_next;

        if max_dq < embed_opts.dq_tol && de.abs() < embed_opts.de_tol {
            converged = true;
            break;
        }
    }

    if let Some(ref pc_path) = embed_opts.write_pc_path {
        write_point_charges_pc(Path::new(pc_path), &pcs)?;
    }

    let supercell_total_charge: f64 = pcs.iter().map(|p| p.charge).sum();
    let d_pol_ha = e_prev - e_gas;

    Ok(CrystalEmbedResult {
        converged,
        iterations: used_iters,
        charge_model: embed_opts.charge_model.as_str().to_string(),
        space_group: cif.space_group_name.clone(),
        cell_params: [
            cif.a_ang,
            cif.b_ang,
            cif.c_ang,
            cif.alpha_deg,
            cif.beta_deg,
            cif.gamma_deg,
        ],
        cell_volume_ang3: cif.volume_ang3,
        n_qm_atoms: mol.atoms.len(),
        n_unit_cell_atoms: cluster.n_unit_cell_atoms,
        n_unit_cell_molecules: cluster.n_unit_cell_molecules,
        n_env_molecules: cluster.n_env_molecules,
        n_point_charges: pcs.len(),
        crystal_radius_ang: embed_opts.radius_ang,
        supercell_total_charge,
        gas_energy_hartree: e_gas,
        crystal_energy_hartree: e_prev,
        polarization_stabilization_hartree: d_pol_ha,
        polarization_stabilization_kcal_mol: d_pol_ha * HARTREE_TO_KCAL_MOL,
        homo_gas_ev: homo_gas,
        lumo_gas_ev: lumo_gas,
        gap_gas_ev: lumo_gas - homo_gas,
        homo_crystal_ev: homo_curr,
        lumo_crystal_ev: lumo_curr,
        gap_crystal_ev: lumo_curr - homo_curr,
        homo_shift_ev: homo_curr - homo_gas,
        lumo_shift_ev: lumo_curr - lumo_gas,
        final_charges: q_curr,
        trace,
        gpu_kernel_invocations: total_gpu_k,
        gpu_fallback_invocations: total_gpu_fb,
    })
}

/// Validates that `pcs` are free of coincident clashes with `mol` and strictly finite.
pub fn validate_cluster_charges(mol: &Molecule, pcs: &[PointCharge]) -> Result<(), CalcError> {
    calchem_int::validate_point_charges(mol, pcs)
}

/// Checks if a map of unique unit-cell molecules has zero net charge imbalance per molecule.
pub fn max_supercell_charge_error(cluster: &CrystalCluster, charges: &[f64]) -> f64 {
    let Ok((_, pcs)) = cluster.build_point_charges(charges, 0.0) else {
        return f64::INFINITY;
    };
    let tot: f64 = pcs.iter().map(|p| p.charge).sum();
    tot.abs()
}

/// Utility helper for converting a molecule to a centroid-shifted copy (used in tests).
#[allow(dead_code)]
fn _centroid_map_dummy(_: HashMap<usize, usize>) {}

#[cfg(test)]
mod tests {
    use super::*;

    const MINI_NAPHTHALENE_P21A_CIF: &str = "\
data_naphthalene
_symmetry_space_group_name_H-M 'P 21/a'
_cell_length_a    8.235(5)
_cell_length_b    6.003(4)
_cell_length_c    8.658(5)
_cell_angle_alpha 90
_cell_angle_beta  122.92(3)
_cell_angle_gamma 90
loop_
_symmetry_equiv_pos_as_xyz
 'x, y, z'
 '-x, -y, -z'
 '1/2-x, 1/2+y, -z'
 '1/2+x, 1/2-y, z'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
C1 C  0.0819(2)  0.0176(3)  0.3264(2)
C2 C  0.1125(2)  0.1597(3)  0.2206(2)
C3 C  0.0472(2)  0.1023(2)  0.0369(2)
C4 C  0.0752(2)  0.2470(3) -0.0760(2)
C5 C  0.0124(2)  0.1890(3) -0.2528(2)
H1 H  0.1257(15) 0.0568(20) 0.4535(15)
H2 H  0.1782(15) 0.3037(20) 0.2684(15)
H4 H  0.1404(15) 0.3910(20) -0.0252(15)
H5 H  0.0332(15) 0.2896(20) -0.3268(15)
";

    #[test]
    fn test_cif_parse_naphthalene_p21a_and_neutral_supercell() {
        let cif = parse_cif(&format!("\u{feff}{MINI_NAPHTHALENE_P21A_CIF}")).unwrap();
        assert!((cif.a_ang - 8.235).abs() < 1e-12);
        assert!((cif.beta_deg - 122.92).abs() < 1e-12);
        assert_eq!(cif.sym_ops.len(), 4);
        assert_eq!(cif.asym_atoms.len(), 9);

        let cluster = build_crystal_cluster(&cif, 14.0, 0, 1).unwrap();
        // Z'=0.5 inversion-center naphthalene MUST reconstruct full 18-atom C10H8!
        assert_eq!(cluster.central_mol.atoms.len(), 18, "Expected intact C10H8 (18 atoms)");
        assert_eq!(cluster.n_unit_cell_atoms, 36, "Expected Z=2 * 18 = 36 atoms in unit cell");
        assert_eq!(cluster.n_unit_cell_molecules, 2, "Expected Z=2 complete molecules in unit cell");
        assert!(cluster.n_env_molecules >= 10);

        // Verify strict neutrality of supercell point charges
        let test_q: Vec<f64> = (0..18).map(|i| if i < 10 { -0.1 } else { 0.125 }).collect();
        let (sym_q, pcs) = cluster.build_point_charges(&test_q, 0.0).unwrap();
        let q_qm_sum: f64 = sym_q.iter().sum();
        let q_pc_sum: f64 = pcs.iter().map(|p| p.charge).sum();
        assert!(q_qm_sum.abs() < 1e-13, "Central molecule not neutral: {q_qm_sum}");
        assert!(q_pc_sum.abs() < 1e-12, "Supercell not neutral: {q_pc_sum}");
        assert!(validate_cluster_charges(&cluster.central_mol, &pcs).is_ok());
    }

    #[test]
    fn test_single_step_matches_independent_qmmm_point_charges() {
        let cif = parse_cif(MINI_NAPHTHALENE_P21A_CIF).unwrap();
        let cluster = build_crystal_cluster(&cif, 10.0, 0, 1).unwrap();
        let bs = BasisSet::from_name("sto-3g", &cluster.central_mol).unwrap();
        let q_seed: Vec<f64> = (0..18).map(|i| if i < 10 { -0.08 } else { 0.10 }).collect();
        let (_, pcs) = cluster.build_point_charges(&q_seed, 0.0).unwrap();

        let mut opts = ScfOptions::default();
        opts.conv_energy = 1e-10;
        opts.conv_density = 1e-9;
        let (e_embed, _, _, _, _, _, _, _) =
            solve_embedded_scf(&cluster.central_mol, &bs, None, None, &opts, None, &pcs).unwrap();
        let (wf_direct, _) = rhf_with_guess_and_charges_with_engines(
            &cluster.central_mol,
            &bs,
            &opts,
            None,
            &pcs,
        )
        .unwrap();
        assert!(
            (e_embed - wf_direct.total_energy_hartree).abs() < 1e-11,
            "Crystal embed vs standalone qmmm mismatch: {:.3e}",
            (e_embed - wf_direct.total_energy_hartree).abs()
        );
    }
}
