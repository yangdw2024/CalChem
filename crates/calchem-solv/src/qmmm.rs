//! Electrostatic-embedding QM/MM utilities, point-charge file I/O, and Link-Atom projection.
//!
//! Designed to consume external MM point-charge snapshots directly (e.g. from GROMACS thin-film
//! trajectories) in either Bohr or Angstrom coordinates:
//!
//! ```text
//! # optional comment lines starting with '#'
//! # optional leading integer line giving point-charge count (ORCA .pc compatibility)
//! x  y  z  q
//! ```

use calchem_model::{CalcError, PointCharge, ANGSTROM_TO_BOHR};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Coordinate length unit for external point-charge files.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PointChargeUnits {
    /// Coordinates in Angstrom (converted to Bohr on load).
    #[default]
    Angstrom,
    /// Coordinates in Bohr (atomic units).
    Bohr,
}

impl PointChargeUnits {
    pub fn from_name(name: &str) -> Result<Self, CalcError> {
        match name.trim().to_ascii_lowercase().as_str() {
            "ang" | "angstrom" | "a" | "angs" => Ok(Self::Angstrom),
            "bohr" | "au" | "b" => Ok(Self::Bohr),
            other => Err(CalcError::InvalidMolecule(format!(
                "Unknown point-charge coordinate unit '{other}'; expected angstrom or bohr"
            ))),
        }
    }
}

/// Parses an external point-charge file in `x y z q` format (supports `#` comments and an
/// optional single-integer header count line compatible with ORCA `.pc` files).
pub fn parse_point_charges(
    content: &str,
    units: PointChargeUnits,
) -> Result<Vec<PointCharge>, CalcError> {
    let content = content.strip_prefix('\u{feff}').unwrap_or(content);
    let scale = match units {
        PointChargeUnits::Angstrom => ANGSTROM_TO_BOHR,
        PointChargeUnits::Bohr => 1.0,
    };
    let mut charges = Vec::new();
    let mut expected_count: Option<usize> = None;
    let mut seen_data = false;

    for (line_idx, raw_line) in content.lines().enumerate() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        if !seen_data && parts.len() == 1 {
            if let Ok(n) = parts[0].parse::<usize>() {
                expected_count = Some(n);
                continue;
            }
        }
        if parts.len() < 4 {
            return Err(CalcError::InvalidMolecule(format!(
                "Malformed point-charge line {} (expected 'x y z q', got '{}')",
                line_idx + 1,
                raw_line.trim()
            )));
        }
        let parse_f = |s: &str, label: &str| -> Result<f64, CalcError> {
            let v: f64 = s.parse().map_err(|_| {
                CalcError::InvalidMolecule(format!(
                    "Invalid {label} value '{s}' on point-charge line {}",
                    line_idx + 1
                ))
            })?;
            if !v.is_finite() {
                return Err(CalcError::InvalidMolecule(format!(
                    "Non-finite {label} value on point-charge line {}",
                    line_idx + 1
                )));
            }
            Ok(v)
        };
        let x = parse_f(parts[0], "x")? * scale;
        let y = parse_f(parts[1], "y")? * scale;
        let z = parse_f(parts[2], "z")? * scale;
        let q = parse_f(parts[3], "q")?;
        charges.push(PointCharge {
            position_bohr: [x, y, z],
            charge: q,
        });
        seen_data = true;
    }

    if let Some(n) = expected_count {
        if n != charges.len() {
            return Err(CalcError::InvalidMolecule(format!(
                "Point-charge count header ({n}) does not match parsed entries ({})",
                charges.len()
            )));
        }
    }
    Ok(charges)
}

/// Loads external MM point charges from a file on disk.
pub fn load_point_charges(
    path: &Path,
    units: PointChargeUnits,
) -> Result<Vec<PointCharge>, CalcError> {
    let text = std::fs::read_to_string(path).map_err(|e| {
        CalcError::InvalidMolecule(format!(
            "Failed to read point-charge file '{}': {e}",
            path.display()
        ))
    })?;
    parse_point_charges(&text, units)
}

/// Specification of a hydrogen Link-Atom placed along a cleaved QM-MM covalent bond.
///
/// The Link-Atom position is placed strictly along the bond vector:
/// `R_L = R_QM + g * (R_MM - R_QM)`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct LinkAtom {
    /// 0-based index of the boundary QM atom.
    pub qm_atom_index: usize,
    /// 0-based index of the boundary MM atom (host).
    pub mm_atom_index: usize,
    /// Fractional distance ratio `g = d(QM-H) / d(QM-MM)` (typical C-C -> C-H value ~ 0.723).
    pub scale_factor_g: f64,
}

impl LinkAtom {
    /// Typical C(sp3)–H / C(sp3)–C(sp3) link-atom bond-length ratio.
    pub const DEFAULT_CC_SCALE: f64 = 0.723;

    pub fn new(qm_atom_index: usize, mm_atom_index: usize, scale_factor_g: f64) -> Result<Self, CalcError> {
        if !scale_factor_g.is_finite() || scale_factor_g <= 0.0 || scale_factor_g >= 1.0 {
            return Err(CalcError::InvalidMolecule(format!(
                "Link-atom scale factor g must lie in (0, 1), got {scale_factor_g}"
            )));
        }
        Ok(Self {
            qm_atom_index,
            mm_atom_index,
            scale_factor_g,
        })
    }

    /// Computes the Link-Atom Cartesian position from the QM and MM boundary atom coordinates.
    pub fn position_bohr(&self, qm_pos: [f64; 3], mm_pos: [f64; 3]) -> [f64; 3] {
        let g = self.scale_factor_g;
        [
            qm_pos[0] + g * (mm_pos[0] - qm_pos[0]),
            qm_pos[1] + g * (mm_pos[1] - qm_pos[1]),
            qm_pos[2] + g * (mm_pos[2] - qm_pos[2]),
        ]
    }

    /// Chain-rule projection of the Link-Atom energy gradient `grad_link` onto the boundary
    /// QM and MM host atoms:
    /// - `grad_qm += (1 - g) * grad_link`
    /// - `grad_mm += g * grad_link`
    pub fn project_gradient(
        &self,
        grad_link: [f64; 3],
        grad_qm: &mut [f64; 3],
        grad_mm: &mut [f64; 3],
    ) {
        let g = self.scale_factor_g;
        let one_minus_g = 1.0 - g;
        for c in 0..3 {
            grad_qm[c] += one_minus_g * grad_link[c];
            grad_mm[c] += g * grad_link[c];
        }
    }
}

/// Computes the MM point-charge electrostatic force vectors `F_M = -grad_M` from energy gradients.
pub fn forces_from_gradients(grad_mm: &[[f64; 3]]) -> Vec<[f64; 3]> {
    grad_mm.iter().map(|g| [-g[0], -g[1], -g[2]]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_pc_angstrom_and_bohr_with_header_and_comments() {
        let txt = "\
# TIP3P water point charges
3
0.000  0.000  0.000  -0.834  # O
0.757  0.586  0.000   0.417  # H1
-0.757 0.586  0.000   0.417  # H2
";
        let pcs = parse_point_charges(txt, PointChargeUnits::Angstrom).unwrap();
        assert_eq!(pcs.len(), 3);
        assert!((pcs[0].charge + 0.834).abs() < 1e-12);
        assert!((pcs[1].position_bohr[0] - 0.757 * ANGSTROM_TO_BOHR).abs() < 1e-12);

        let pcs_bohr = parse_point_charges("1.0 2.0 3.0 -0.5\n", PointChargeUnits::Bohr).unwrap();
        assert_eq!(pcs_bohr.len(), 1);
        assert_eq!(pcs_bohr[0].position_bohr, [1.0, 2.0, 3.0]);
        assert_eq!(pcs_bohr[0].charge, -0.5);
    }

    #[test]
    fn link_atom_position_and_force_projection_conserve_sum() {
        let la = LinkAtom::new(0, 1, 0.723).unwrap();
        let qm = [0.0, 0.0, 0.0];
        let mm = [2.0, 1.0, -1.0];
        let pos = la.position_bohr(qm, mm);
        assert!((pos[0] - 1.446).abs() < 1e-12);
        let g_link = [0.1, -0.2, 0.3];
        let mut g_qm = [0.0; 3];
        let mut g_mm = [0.0; 3];
        la.project_gradient(g_link, &mut g_qm, &mut g_mm);
        for c in 0..3 {
            assert!((g_qm[c] + g_mm[c] - g_link[c]).abs() < 1e-15);
        }
    }
}
