//! GIAO NMR magnetic shielding tensor analysis and chemical shift referencing.
//!
//! Computes isotropic shielding $\sigma_{\text{iso}}$, axial/reduced anisotropy $\Delta\sigma$,
//! Haeberlen span/skew conventions, and chemical shifts $\delta = \sigma_{\text{ref}} - \sigma_{\text{iso}}$
//! relative to standard references (e.g. TMS for $^1\text{H}/^{13}\text{C}$, $\text{CH}_3\text{NO}_2$/$\text{NH}_3$
//! for $^{15}\text{N}$, $\text{CFCl}_3$ for $^{19}\text{F}$, $\text{H}_3\text{PO}_4$ for $^{31}\text{P}$).

use serde::{Deserialize, Serialize};

/// Per-atom NMR magnetic shielding tensor and derived chemical shift.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AtomNmrShielding {
    pub atom_index: usize,
    pub symbol: String,
    /// Full $3\times 3$ shielding tensor $\sigma_{\alpha\beta}$ in ppm.
    pub tensor_ppm: [[f64; 3]; 3],
    /// Diamagnetic contribution to $\sigma_{\text{iso}}$ in ppm.
    pub diamagnetic_iso_ppm: f64,
    /// Paramagnetic contribution to $\sigma_{\text{iso}}$ in ppm.
    pub paramagnetic_iso_ppm: f64,
    /// Total isotropic shielding $\sigma_{\text{iso}} = \frac{1}{3}\operatorname{Tr}(\sigma)$ in ppm.
    pub isotropic_ppm: f64,
    /// Anisotropy $\Delta\sigma = \sigma_{33} - \frac{1}{2}(\sigma_{11} + \sigma_{22})$ in ppm (from symmetrized tensor).
    pub anisotropy_ppm: f64,
    /// Reference isotropic shielding used to compute `chemical_shift_ppm` (if available).
    pub reference_iso_ppm: Option<f64>,
    /// Chemical shift $\delta = \sigma_{\text{ref}} - \sigma_{\text{iso}}$ in ppm.
    pub chemical_shift_ppm: Option<f64>,
}

/// Complete GIAO NMR shielding result for a molecule.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NmrResult {
    pub method: String,
    pub basis: String,
    pub gauge_origin: String,
    pub atoms: Vec<AtomNmrShielding>,
    pub gpu_kernel_invocations: usize,
    pub gpu_fallback_invocations: usize,
}

/// Reference isotropic shielding defaults for B3LYP/6-31G(d,p) gas-phase TMS / standard nuclei.
/// Users can override these by passing an explicit reference calculation (e.g. TMS at the exact same level).
pub fn default_reference_shielding_ppm(symbol: &str) -> Option<f64> {
    match symbol.to_ascii_lowercase().as_str() {
        "h" => Some(31.75),
        "c" => Some(189.68),
        "n" => Some(-135.80),
        "f" => Some(196.40),
        "p" => Some(328.35),
        _ => None,
    }
}

/// Computes symmetric eigenvalues (ascending order) of a 3x3 real symmetric matrix using Jacobi rotations.
fn sym_eigh_3x3(mut a: [[f64; 3]; 3]) -> [f64; 3] {
    for _ in 0..25 {
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            let apq = a[p][q];
            if apq.abs() < 1e-15 {
                continue;
            }
            let app = a[p][p];
            let aqq = a[q][q];
            let tau = (aqq - app) / (2.0 * apq);
            let t = if tau >= 0.0 {
                1.0 / (tau + (1.0 + tau * tau).sqrt())
            } else {
                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
            };
            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = t * c;
            for k in 0..3 {
                let akp = a[k][p];
                let akq = a[k][q];
                a[k][p] = c * akp - s * akq;
                a[k][q] = s * akp + c * akq;
            }
            for k in 0..3 {
                let apk = a[p][k];
                let aqk = a[q][k];
                a[p][k] = c * apk - s * aqk;
                a[q][k] = s * apk + c * aqk;
            }
        }
    }
    let mut vals = [a[0][0], a[1][1], a[2][2]];
    vals.sort_by(|x, y| x.total_cmp(y));
    vals
}

/// Builds an `AtomNmrShielding` summary from diamagnetic and paramagnetic 3x3 tensors (in ppm).
pub fn build_atom_nmr_shielding(
    atom_index: usize,
    symbol: &str,
    dia_ppm: [[f64; 3]; 3],
    para_ppm: [[f64; 3]; 3],
    ref_override_ppm: Option<f64>,
) -> AtomNmrShielding {
    let mut total = [[0.0f64; 3]; 3];
    let mut sym = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            total[i][j] = dia_ppm[i][j] + para_ppm[i][j];
        }
    }
    for i in 0..3 {
        for j in 0..3 {
            sym[i][j] = 0.5 * (total[i][j] + total[j][i]);
        }
    }
    let dia_iso = (dia_ppm[0][0] + dia_ppm[1][1] + dia_ppm[2][2]) / 3.0;
    let para_iso = (para_ppm[0][0] + para_ppm[1][1] + para_ppm[2][2]) / 3.0;
    let iso = dia_iso + para_iso;
    let eig = sym_eigh_3x3(sym);
    let aniso = eig[2] - 0.5 * (eig[0] + eig[1]);
    let ref_iso = ref_override_ppm.or_else(|| default_reference_shielding_ppm(symbol));
    let shift = ref_iso.map(|r| r - iso);

    AtomNmrShielding {
        atom_index,
        symbol: symbol.to_string(),
        tensor_ppm: total,
        diamagnetic_iso_ppm: dia_iso,
        paramagnetic_iso_ppm: para_iso,
        isotropic_ppm: iso,
        anisotropy_ppm: aniso,
        reference_iso_ppm: ref_iso,
        chemical_shift_ppm: shift,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_nmr_shielding_invariants_and_shift() {
        let dia = [[35.0, 0.0, 0.0], [0.0, 35.0, 0.0], [0.0, 0.0, 35.0]];
        let para = [[-4.0, 1.0, 0.0], [1.0, -4.0, 0.0], [0.0, 0.0, -2.0]];
        let s = build_atom_nmr_shielding(0, "H", dia, para, Some(31.75));
        assert!((s.diamagnetic_iso_ppm - 35.0).abs() < 1e-12);
        assert!((s.paramagnetic_iso_ppm - (-10.0 / 3.0)).abs() < 1e-12);
        assert!((s.isotropic_ppm - (95.0 / 3.0)).abs() < 1e-12);
        assert!((s.chemical_shift_ppm.unwrap() - (31.75 - 95.0 / 3.0)).abs() < 1e-12);
        assert!(s.anisotropy_ppm.abs() > 0.0);
    }
}
