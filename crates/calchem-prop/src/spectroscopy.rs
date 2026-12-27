//! Spectroscopy analysis utilities for CalChem v0.8.0-M2:
//! - Static electric dipole polarizability tensor metrics ($\bar{\alpha}$, $\Delta\alpha$)
//! - Off-resonance Raman scattering activities ($\text{Å}^4/\text{amu}$) and depolarization ratios
//! - Electronic Circular Dichroism (ECD) Gaussian-broadened $\Delta\varepsilon(\lambda)$ spectra.

use calchem_tddft::TddftResult;
use serde::{Deserialize, Serialize};

/// Bohr^3 to Angstrom^3 conversion factor (`0.529177210903^3`).
pub const BOHR3_TO_ANG3: f64 = 0.148_184_711_472;

/// Static dipole polarizability result in atomic units (and $\text{Å}^3$).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolarizabilityResult {
    /// Symmetric $3\times 3$ polarizability tensor $\alpha_{\alpha\beta}$ in a.u.
    pub tensor_au: [[f64; 3]; 3],
    /// Isotropic polarizability $\bar{\alpha} = \frac{1}{3}(\alpha_{xx} + \alpha_{yy} + \alpha_{zz})$ in a.u.
    pub isotropic_au: f64,
    /// Isotropic polarizability in $\text{Å}^3$.
    pub isotropic_ang3: f64,
    /// Anisotropic polarizability $\Delta\alpha$ in a.u.
    pub anisotropic_au: f64,
}

/// Computes isotropic and anisotropic invariants from a $3\times 3$ polarizability tensor (a.u.).
pub fn polarizability_from_tensor(raw: [[f64; 3]; 3]) -> PolarizabilityResult {
    let mut tensor = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            tensor[i][j] = 0.5 * (raw[i][j] + raw[j][i]);
        }
    }
    let iso = (tensor[0][0] + tensor[1][1] + tensor[2][2]) / 3.0;
    let dxx_yy = tensor[0][0] - tensor[1][1];
    let dyy_zz = tensor[1][1] - tensor[2][2];
    let dzz_xx = tensor[2][2] - tensor[0][0];
    let off = tensor[0][1].powi(2) + tensor[1][2].powi(2) + tensor[0][2].powi(2);
    let aniso = (0.5 * (dxx_yy * dxx_yy + dyy_zz * dyy_zz + dzz_xx * dzz_xx) + 3.0 * off).sqrt();
    PolarizabilityResult {
        tensor_au: tensor,
        isotropic_au: iso,
        isotropic_ang3: iso * BOHR3_TO_ANG3,
        anisotropic_au: aniso,
    }
}

/// Per-mode off-resonance Raman scattering result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RamanModeActivity {
    pub mode_index: usize,
    pub frequency_cm1: f64,
    /// Mean polarizability derivative invariant $\alpha' = \frac{1}{3}(\alpha'_{xx} + \alpha'_{yy} + \alpha'_{zz})$.
    pub alpha_prime_au: f64,
    /// Anisotropy derivative squared $(\gamma')^2$.
    pub gamma_prime_sq_au: f64,
    /// Raman scattering activity $S_k = 45 (\alpha')^2 + 7 (\gamma')^2$ in $\text{Å}^4/\text{amu}$.
    pub activity_ang4_amu: f64,
    /// Natural-light depolarization ratio $\rho_k = \frac{3 (\gamma')^2}{45 (\alpha')^2 + 4 (\gamma')^2}$.
    pub depolarization_ratio: f64,
}

/// Computes Raman scattering activity ($\text{Å}^4/\text{amu}$) and depolarization ratio
/// from the normal-mode polarizability derivative tensor $\partial\alpha/\partial Q_k$
/// given in $\text{Bohr}^2 / \sqrt{\text{amu}}$ (converted via `BOHR_TO_ANG^4`).
pub fn raman_activity_from_derivative(
    mode_index: usize,
    frequency_cm1: f64,
    dalpha_dq_bohr2_sqrtamu: [[f64; 3]; 3],
) -> RamanModeActivity {
    // Convert dalpha/dQ from Bohr^2/amu^(1/2) to Angstrom^2/amu^(1/2)
    let bohr2_to_ang2 = 0.529_177_210_903_f64.powi(2);
    let mut t = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            t[i][j] = 0.5
                * (dalpha_dq_bohr2_sqrtamu[i][j] + dalpha_dq_bohr2_sqrtamu[j][i])
                * bohr2_to_ang2;
        }
    }
    let a_p = (t[0][0] + t[1][1] + t[2][2]) / 3.0;
    let d1 = t[0][0] - t[1][1];
    let d2 = t[1][1] - t[2][2];
    let d3 = t[2][2] - t[0][0];
    let off = t[0][1].powi(2) + t[1][2].powi(2) + t[0][2].powi(2);
    let g_p_sq = 0.5 * (d1 * d1 + d2 * d2 + d3 * d3) + 3.0 * off;
    let s_k = 45.0 * a_p * a_p + 7.0 * g_p_sq;
    let denom = 45.0 * a_p * a_p + 4.0 * g_p_sq;
    let rho = if denom > 1e-24 {
        (3.0 * g_p_sq / denom).clamp(0.0, 0.75)
    } else {
        0.0
    };
    RamanModeActivity {
        mode_index,
        frequency_cm1,
        alpha_prime_au: a_p,
        gamma_prime_sq_au: g_p_sq,
        activity_ang4_amu: s_k,
        depolarization_ratio: rho,
    }
}

/// Gaussian-broadened Electronic Circular Dichroism (ECD) spectrum $\Delta\varepsilon(\lambda)$.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EcdSpectrum {
    pub wavelengths_nm: Vec<f64>,
    pub energies_ev: Vec<f64>,
    pub delta_epsilon_len: Vec<f64>,
    pub delta_epsilon_vel: Vec<f64>,
    pub fwhm_ev: f64,
}

/// Builds a Gaussian-broadened ECD spectrum from TD-DFT excited states.
/// Uses standard prefactor `1 / (2.296e-39 * sqrt(pi) * sigma_eV)` mapping `R` in `10^-40 cgs`.
pub fn build_ecd_spectrum(
    tddft: &TddftResult,
    min_nm: f64,
    max_nm: f64,
    n_points: usize,
    fwhm_ev: f64,
) -> EcdSpectrum {
    let n = n_points.max(16);
    let sigma = (fwhm_ev.max(0.02)) / (2.0 * (2.0_f64.ln() * 2.0).sqrt());
    // Standard Stephens-Harada prefactor: Delta_eps (L mol^-1 cm^-1) from R (10^-40 cgs)
    let pref = 1.0e-40 / (2.296e-39 * std::f64::consts::PI.sqrt() * sigma);

    let mut wavelengths_nm = Vec::with_capacity(n);
    let mut energies_ev = Vec::with_capacity(n);
    let mut delta_epsilon_len = Vec::with_capacity(n);
    let mut delta_epsilon_vel = Vec::with_capacity(n);

    let step = (max_nm - min_nm) / ((n - 1) as f64);
    for i in 0..n {
        let wl = min_nm + (i as f64) * step;
        let e = 1_239.841_984 / wl.max(1.0);
        let mut de_len = 0.0f64;
        let mut de_vel = 0.0f64;
        for st in &tddft.states {
            let de = e - st.excitation_energy_ev;
            let gauss = e * (-0.5 * (de / sigma).powi(2)).exp();
            if let Some(rl) = st.rotatory_strength_len_cgs {
                de_len += pref * rl * gauss;
            }
            if let Some(rv) = st.rotatory_strength_vel_cgs {
                de_vel += pref * rv * gauss;
            }
        }
        wavelengths_nm.push(wl);
        energies_ev.push(e);
        delta_epsilon_len.push(de_len);
        delta_epsilon_vel.push(de_vel);
    }

    EcdSpectrum {
        wavelengths_nm,
        energies_ev,
        delta_epsilon_len,
        delta_epsilon_vel,
        fwhm_ev,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_polarizability_and_raman_invariants() {
        let p = polarizability_from_tensor([
            [10.0, 0.0, 0.0],
            [0.0, 10.0, 0.0],
            [0.0, 0.0, 10.0],
        ]);
        assert!((p.isotropic_au - 10.0).abs() < 1e-12);
        assert!(p.anisotropic_au.abs() < 1e-12);

        let r_iso = raman_activity_from_derivative(
            1,
            1000.0,
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        );
        assert!(r_iso.depolarization_ratio.abs() < 1e-12);
        assert!(r_iso.activity_ang4_amu > 0.0);

        let r_depol = raman_activity_from_derivative(
            2,
            1200.0,
            [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        );
        assert!((r_depol.depolarization_ratio - 0.75).abs() < 1e-12);
    }
}
