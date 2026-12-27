//! Time-domain Thermal Vibration Correlation Function (TVCF / Generating Function)
//! Franck-Condon vibronic absorption, fluorescence, and phosphorescence spectra,
//! Duschinsky rotation matrix with Eckart alignment, Einstein spontaneous emission
//! rate ($k_r$, $\tau_r$), and Marcus-Levich-Jortner / TVCF intersystem crossing
//! ($k_{\text{ISC}}$ / $k_{\text{RISC}}$) rates.

use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// Physical constants (CODATA 2018).
const HBAR_J_S: f64 = 1.054_571_817e-34;
const KB_J_K: f64 = 1.380_649e-23;
const C_CM_S: f64 = 2.997_924_58e10;
const C_M_S: f64 = 2.997_924_58e8;
const EV_TO_J: f64 = 1.602_176_634e-19;
const EV_TO_CM1: f64 = 8_065.544_005;
const HARTREE_TO_EV: f64 = 27.211_386_245_988;
const AMU_TO_KG: f64 = 1.660_539_066_60e-27;
const ANG_TO_M: f64 = 1.0e-10;
const CM1_TO_EV: f64 = 1.0 / EV_TO_CM1;
const CM1_TO_RAD_S: f64 = 2.0 * PI * C_CM_S;
const EPS0: f64 = 8.854_187_812_8e-12;
const E_CHARGE: f64 = 1.602_176_634e-19;
const BOHR_M: f64 = 5.291_772_109_03e-11;

/// Vibronic transition type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VibronicKind {
    Absorption,
    Fluorescence,
    Phosphorescence,
}

/// Converged harmonic-frequency state summary passed into the vibronic engine.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HarmonicState {
    pub label: String,
    /// Total electronic energy (Hartree) at the equilibrium geometry.
    pub energy_hartree: f64,
    /// Atomic masses in amu (length `N`).
    pub masses_amu: Vec<f64>,
    /// Equilibrium Cartesian coordinates in Angstrom (length `N`).
    pub coords_angstrom: Vec<[f64; 3]>,
    /// Positive harmonic vibrational frequencies in cm^-1 (length `n_modes`).
    pub freqs_cm1: Vec<f64>,
    /// Mass-weighted orthonormal normal-mode vectors `L` (column-major or `n_modes` vectors of length `3N`).
    pub normal_modes: Vec<Vec<f64>>,
    /// Electronic transition dipole moment vector in atomic units (e * a0), if applicable.
    #[serde(default)]
    pub transition_dipole_au: Option<[f64; 3]>,
}

/// Options controlling the TVCF vibronic spectrum and rate calculation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VibronicOptions {
    pub kind: VibronicKind,
    /// Temperature in Kelvin (default `298.15`).
    pub temperature_k: f64,
    /// Gaussian HWHM / broadening parameter in cm^-1 (default `150.0`).
    pub broadening_cm1: f64,
    /// Half-width of time-correlation integration window in femtoseconds (default `500.0`).
    pub max_time_fs: f64,
    /// Number of time-grid points for FFT/quadrature (default `2048`).
    pub n_time_steps: usize,
    /// Spectral energy grid lower bound relative to E_00 in cm^-1 (default `-4000.0`).
    pub rel_min_cm1: f64,
    /// Spectral energy grid upper bound relative to E_00 in cm^-1 (default `12000.0`).
    pub rel_max_cm1: f64,
    /// Number of spectral output points (default `1024`).
    pub n_energy_points: usize,
    /// Optional spin-orbit coupling constant `<T|H_SO|S>` in cm^-1 for `k_ISC` / `k_RISC`.
    pub soc_cm1: Option<f64>,
    /// Optional effective high-frequency intramolecular mode energy in cm^-1 for MLJ rate (default `1400.0`).
    pub mlj_mode_cm1: Option<f64>,
    /// Optional low-frequency solvent/bath reorganization energy in eV for MLJ rate (default `0.15`).
    pub lambda_solv_ev: Option<f64>,
}

impl Default for VibronicOptions {
    fn default() -> Self {
        Self {
            kind: VibronicKind::Fluorescence,
            temperature_k: 298.15,
            broadening_cm1: 150.0,
            max_time_fs: 500.0,
            n_time_steps: 2048,
            rel_min_cm1: -4000.0,
            rel_max_cm1: 12000.0,
            n_energy_points: 1024,
            soc_cm1: None,
            mlj_mode_cm1: Some(1400.0),
            lambda_solv_ev: Some(0.15),
        }
    }
}

/// Duschinsky transformation parameters between initial and final harmonic surfaces.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DuschinskyParams {
    /// Duschinsky rotation matrix `J = L_f^T * L_i` (dimension `n_modes x n_modes`).
    pub matrix_j: Vec<Vec<f64>>,
    /// Normal-mode displacement vector `K = L_f^T * M^{1/2} * (R_i - R_f)` in `sqrt(amu) * Angstrom`.
    pub shift_k: Vec<f64>,
    /// Dimensionless Huang-Rhys factor `S_k = 0.5 * omega_k * K_k^2 / hbar` per final mode.
    pub huang_rhys: Vec<f64>,
    /// Total reorganization energy `lambda = sum_k S_k * hbar * omega_k` in eV.
    pub reorganization_energy_ev: f64,
    /// Unitless sum-rule check (integral of normalized FC line shape over energy).
    pub fc_sum_rule_integral: f64,
}

/// Complete TVCF vibronic spectrum and photophysical rate result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VibronicResult {
    pub kind: VibronicKind,
    pub temperature_k: f64,
    pub adiabatic_energy_ev: f64,
    pub zpe_initial_ev: f64,
    pub zpe_final_ev: f64,
    /// 0-0 transition energy `E_00 = (E_elec_i + ZPE_i) - (E_elec_f + ZPE_f)` in eV (signed for abs/em).
    pub e00_ev: f64,
    pub e00_cm1: f64,
    pub e00_nm: f64,
    pub peak_energy_ev: f64,
    pub peak_nm: f64,
    pub duschinsky: DuschinskyParams,
    /// Energy grid in eV.
    pub energies_ev: Vec<f64>,
    /// Normalized vibronic intensity lineshape (integrates to ~1 over eV).
    pub intensities: Vec<f64>,
    /// Einstein spontaneous emission radiative rate `k_r` in s^-1 (when transition dipole is provided).
    pub radiative_rate_s1: Option<f64>,
    /// Natural radiative lifetime `tau_r = 1 / k_r` in ns.
    pub radiative_lifetime_ns: Option<f64>,
    /// Marcus-Levich-Jortner intersystem crossing rate `k_ISC` in s^-1 (when SOC is provided).
    pub isc_rate_s1: Option<f64>,
    /// Marcus-Levich-Jortner reverse ISC rate `k_RISC` in s^-1 (when SOC is provided).
    pub risc_rate_s1: Option<f64>,
}

/// Centers coordinates at the center of mass in Angstrom.
fn center_of_mass_shift(masses: &[f64], coords: &[[f64; 3]]) -> Vec<[f64; 3]> {
    let mut m_tot = 0.0;
    let mut com = [0.0; 3];
    for (m, c) in masses.iter().zip(coords.iter()) {
        m_tot += *m;
        for q in 0..3 {
            com[q] += m * c[q];
        }
    }
    if m_tot > 0.0 {
        for q in 0..3 {
            com[q] /= m_tot;
        }
    }
    coords
        .iter()
        .map(|c| [c[0] - com[0], c[1] - com[1], c[2] - com[2]])
        .collect()
}

/// Computes mass-weighted Kabsch/Eckart optimal 3x3 rotation matrix mapping `initial` onto `final_ref`.
fn kabsch_rotation(masses: &[f64], initial: &[[f64; 3]], final_ref: &[[f64; 3]]) -> [[f64; 3]; 3] {
    let mut h = [[0.0f64; 3]; 3];
    for ((m, p), q) in masses.iter().zip(initial.iter()).zip(final_ref.iter()) {
        for i in 0..3 {
            for j in 0..3 {
                h[i][j] += m * p[i] * q[j];
            }
        }
    }
    // Simple 3x3 SVD via Jacobi diagonalization of H^T H.
    let mut a = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let mut s = 0.0;
            for k in 0..3 {
                s += h[k][i] * h[k][j];
            }
            a[i][j] = s;
        }
    }
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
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
            for k in 0..3 {
                let vkp = v[k][p];
                let vkq = v[k][q];
                v[k][p] = c * vkp - s * vkq;
                v[k][q] = s * vkp + c * vkq;
            }
        }
    }
    // U columns = H * V / sigma
    let mut u = [[0.0f64; 3]; 3];
    for j in 0..3 {
        let mut norm2 = 0.0;
        let mut col = [0.0; 3];
        for i in 0..3 {
            let mut s = 0.0;
            for k in 0..3 {
                s += h[i][k] * v[k][j];
            }
            col[i] = s;
            norm2 += s * s;
        }
        let norm = norm2.sqrt();
        if norm > 1e-12 {
            for i in 0..3 {
                u[i][j] = col[i] / norm;
            }
        } else {
            u[j][j] = 1.0;
        }
    }
    // R = V * U^T (ensuring det(R) = +1)
    let mut r = [[0.0f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let mut s = 0.0;
            for k in 0..3 {
                s += v[i][k] * u[j][k];
            }
            r[i][j] = s;
        }
    }
    let det = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
        - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
        + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0]);
    if det < 0.0 {
        // Flip smallest singular value column sign in U and recompute R
        let mut min_j = 0;
        if a[1][1] < a[min_j][min_j] {
            min_j = 1;
        }
        if a[2][2] < a[min_j][min_j] {
            min_j = 2;
        }
        for i in 0..3 {
            u[i][min_j] = -u[i][min_j];
        }
        for i in 0..3 {
            for j in 0..3 {
                let mut s = 0.0;
                for k in 0..3 {
                    s += v[i][k] * u[j][k];
                }
                r[i][j] = s;
            }
        }
    }
    r
}

/// Computes the Duschinsky matrix `J`, mass-weighted shift `K`, Huang-Rhys factors `S_k`,
/// and reorganization energy after mass-weighted Eckart alignment.
pub fn compute_duschinsky(initial: &HarmonicState, final_state: &HarmonicState) -> DuschinskyParams {
    let n_atoms = initial.masses_amu.len();
    let n_modes = initial.normal_modes.len().min(final_state.normal_modes.len());
    let ci = center_of_mass_shift(&initial.masses_amu, &initial.coords_angstrom);
    let cf = center_of_mass_shift(&final_state.masses_amu, &final_state.coords_angstrom);
    let rot = kabsch_rotation(&initial.masses_amu, &ci, &cf);

    // Rotate initial coordinates and normal modes into final Eckart frame.
    let mut dq_mw = vec![0.0f64; 3 * n_atoms];
    for a in 0..n_atoms {
        let sqrt_m = initial.masses_amu[a].sqrt();
        for i in 0..3 {
            let ri = rot[i][0] * ci[a][0] + rot[i][1] * ci[a][1] + rot[i][2] * ci[a][2];
            dq_mw[3 * a + i] = sqrt_m * (ri - cf[a][i]);
        }
    }

    let mut shift_k = vec![0.0f64; n_modes];
    let mut huang_rhys = vec![0.0f64; n_modes];
    let mut reorg_ev = 0.0f64;
    for k in 0..n_modes {
        let lf = &final_state.normal_modes[k];
        let mut s = 0.0f64;
        for idx in 0..lf.len().min(dq_mw.len()) {
            s += lf[idx] * dq_mw[idx];
        }
        shift_k[k] = s;
        let omega = final_state.freqs_cm1[k].max(0.0) * CM1_TO_RAD_S;
        let k_si = s * AMU_TO_KG.sqrt() * ANG_TO_M;
        let sk = 0.5 * omega * k_si * k_si / HBAR_J_S;
        huang_rhys[k] = sk;
        reorg_ev += sk * final_state.freqs_cm1[k].max(0.0) * CM1_TO_EV;
    }

    let mut matrix_j = vec![vec![0.0f64; n_modes]; n_modes];
    for i in 0..n_modes {
        let lf = &final_state.normal_modes[i];
        for j in 0..n_modes {
            let li = &initial.normal_modes[j];
            let mut dot = 0.0f64;
            for a in 0..n_atoms {
                let b0 = 3 * a;
                let lx = li[b0];
                let ly = li[b0 + 1];
                let lz = li[b0 + 2];
                let rx = rot[0][0] * lx + rot[0][1] * ly + rot[0][2] * lz;
                let ry = rot[1][0] * lx + rot[1][1] * ly + rot[1][2] * lz;
                let rz = rot[2][0] * lx + rot[2][1] * ly + rot[2][2] * lz;
                dot += lf[b0] * rx + lf[b0 + 1] * ry + lf[b0 + 2] * rz;
            }
            matrix_j[i][j] = dot;
        }
    }

    DuschinskyParams {
        matrix_j,
        shift_k,
        huang_rhys,
        reorganization_energy_ev: reorg_ev,
        fc_sum_rule_integral: 0.0,
    }
}

/// Evaluates the exact finite-temperature generating function (TVCF) for the displaced
/// harmonic oscillator manifold at time `t` (in seconds):
///
/// $$G(t) = \exp\left(\sum_k S_k \left[ (n_k + 1) e^{\pm i\omega_k t} + n_k e^{\mp i\omega_k t} - (2 n_k + 1) \right] - \frac{\gamma^2 t^2}{2}\right)$$
/// where `sign = +1` for absorption (energy above `E_00`) and `-1` for emission (energy below `E_00`).
#[inline]
fn tvcf_value(
    t_s: f64,
    freqs_cm1: &[f64],
    huang_rhys: &[f64],
    temp_k: f64,
    sigma_rad_s: f64,
    emission: bool,
) -> (f64, f64) {
    let mut re = -0.5 * sigma_rad_s * sigma_rad_s * t_s * t_s;
    let mut im = 0.0f64;
    let sign = if emission { -1.0 } else { 1.0 };

    for (&nu, &sk) in freqs_cm1.iter().zip(huang_rhys.iter()) {
        if sk <= 0.0 || nu <= 0.0 {
            continue;
        }
        let omega = nu * CM1_TO_RAD_S;
        let x = HBAR_J_S * omega / (KB_J_K * temp_k.max(1.0e-3));
        let n_bose = if x > 80.0 {
            0.0
        } else {
            1.0 / (x.exp() - 1.0)
        };
        let phase = omega * t_s;
        let c = phase.cos();
        let s = phase.sin();
        re += sk * (2.0 * n_bose + 1.0) * (c - 1.0);
        im += sk * sign * s;
    }
    let mag = re.exp();
    (mag * im.cos(), mag * im.sin())
}

/// Computes the Einstein spontaneous emission rate `k_r` (in s^-1) from transition dipole `mu` (a.u.)
/// and photon energy `e_ev` (eV):
/// $$k_r = \frac{\omega^3 |\mu|^2}{3 \pi \varepsilon_0 \hbar c^3}$$
pub fn einstein_radiative_rate(e_ev: f64, mu_au: [f64; 3]) -> f64 {
    if e_ev <= 0.0 {
        return 0.0;
    }
    let omega = e_ev * EV_TO_J / HBAR_J_S;
    let mu2_au = mu_au[0] * mu_au[0] + mu_au[1] * mu_au[1] + mu_au[2] * mu_au[2];
    let mu2_si = mu2_au * (E_CHARGE * BOHR_M) * (E_CHARGE * BOHR_M);
    omega.powi(3) * mu2_si / (3.0 * PI * EPS0 * HBAR_J_S * C_M_S.powi(3))
}

/// Computes the Marcus-Levich-Jortner (MLJ) nonradiative ISC / RISC rate constant (in s^-1).
pub fn mlj_rate(
    soc_cm1: f64,
    delta_e_ev: f64,
    lambda_solv_ev: f64,
    lambda_int_ev: f64,
    mode_cm1: f64,
    temp_k: f64,
) -> f64 {
    if soc_cm1 <= 0.0 {
        return 0.0;
    }
    let v_j = soc_cm1 * CM1_TO_EV * EV_TO_J;
    let kbt_ev = KB_J_K * temp_k.max(1.0) / EV_TO_J;
    let ls = lambda_solv_ev.max(1.0e-4);
    let hbar_omega_ev = (mode_cm1 * CM1_TO_EV).max(1.0e-3);
    let s_eff = (lambda_int_ev / hbar_omega_ev).max(0.0);

    let prefactor = (2.0 * PI / HBAR_J_S) * v_j * v_j / (4.0 * PI * ls * kbt_ev * EV_TO_J * EV_TO_J).sqrt();
    let exp_neg_s = (-s_eff).exp();
    let mut sum = 0.0f64;
    let mut s_pow_over_nfact = 1.0f64;
    for n in 0..40 {
        if n > 0 {
            s_pow_over_nfact *= s_eff / (n as f64);
        }
        let numer = delta_e_ev + ls + (n as f64) * hbar_omega_ev;
        let arg = -(numer * numer) / (4.0 * ls * kbt_ev);
        if arg > -700.0 {
            sum += s_pow_over_nfact * arg.exp();
        }
    }
    prefactor * exp_neg_s * sum
}

/// Computes the finite-temperature TVCF vibronic spectrum and photophysical rates.
pub fn compute_vibronic_spectrum(
    initial: &HarmonicState,
    final_state: &HarmonicState,
    opts: &VibronicOptions,
) -> VibronicResult {
    let mut dusch = compute_duschinsky(initial, final_state);
    let zpe_i_ev: f64 = 0.5 * initial.freqs_cm1.iter().filter(|&&f| f > 0.0).sum::<f64>() * CM1_TO_EV;
    let zpe_f_ev: f64 = 0.5 * final_state.freqs_cm1.iter().filter(|&&f| f > 0.0).sum::<f64>() * CM1_TO_EV;
    let adiabatic_ev = (initial.energy_hartree - final_state.energy_hartree).abs() * HARTREE_TO_EV;
    let emission = matches!(
        opts.kind,
        VibronicKind::Fluorescence | VibronicKind::Phosphorescence
    );
    let e00_ev = if emission {
        ((initial.energy_hartree - final_state.energy_hartree) * HARTREE_TO_EV + (zpe_i_ev - zpe_f_ev)).abs()
    } else {
        ((final_state.energy_hartree - initial.energy_hartree) * HARTREE_TO_EV + (zpe_f_ev - zpe_i_ev)).abs()
    };
    let e00_cm1 = e00_ev * EV_TO_CM1;
    let e00_nm = if e00_ev > 1e-9 { 1_239.841_984 / e00_ev } else { 0.0 };

    // Time-domain quadrature on [-T, +T] using Hermitian symmetry G(-t) = G*(t).
    let n_t = opts.n_time_steps.max(256);
    let t_max_s = opts.max_time_fs * 1.0e-15;
    let dt = t_max_s / (n_t as f64);
    let sigma_rad_s = opts.broadening_cm1.max(1.0) * CM1_TO_RAD_S;

    let mut t_grid = Vec::with_capacity(n_t + 1);
    let mut g_re = Vec::with_capacity(n_t + 1);
    let mut g_im = Vec::with_capacity(n_t + 1);
    for k in 0..=n_t {
        let t = (k as f64) * dt;
        let (gr, gi) = tvcf_value(
            t,
            &final_state.freqs_cm1,
            &dusch.huang_rhys,
            opts.temperature_k,
            sigma_rad_s,
            emission,
        );
        t_grid.push(t);
        g_re.push(gr);
        g_im.push(gi);
    }

    let n_e = opts.n_energy_points.max(64);
    let d_rel_cm1 = (opts.rel_max_cm1 - opts.rel_min_cm1) / ((n_e - 1) as f64);
    let mut energies_ev = Vec::with_capacity(n_e);
    let mut intensities = Vec::with_capacity(n_e);
    let norm = 1.0 / (2.0 * PI);
    let mut peak_val = -1.0f64;
    let mut peak_ev = e00_ev;

    for idx in 0..n_e {
        let rel_cm1 = opts.rel_min_cm1 + (idx as f64) * d_rel_cm1;
        let delta_omega = rel_cm1 * CM1_TO_RAD_S;
        let e_ev = if emission {
            e00_ev - rel_cm1 * CM1_TO_EV
        } else {
            e00_ev + rel_cm1 * CM1_TO_EV
        };
        // Integral over [-T, +T] of Re[exp(-/+i * delta_omega * t) * G(t)] dt
        // = 2 * Integral_0^T (cos(dw*t)*G_re +/- sin(dw*t)*G_im) dt (trapezoidal rule)
        // With G(t) phase +i*w*t (abs) / -i*w*t (em) and e_ev = e00 +/- rel_cm1,
        // both absorption and emission progressions appear at rel_cm1 > 0.
        let mut integral = 0.0f64;
        for k in 0..=n_t {
            let w = if k == 0 || k == n_t { 0.5 } else { 1.0 };
            let phase = delta_omega * t_grid[k];
            let integrand = if emission {
                phase.cos() * g_re[k] - phase.sin() * g_im[k]
            } else {
                phase.cos() * g_re[k] + phase.sin() * g_im[k]
            };
            integral += w * integrand;
        }
        let val = (2.0 * integral * dt * norm * EV_TO_J / HBAR_J_S).max(0.0);
        if val > peak_val {
            peak_val = val;
            peak_ev = e_ev;
        }
        energies_ev.push(e_ev);
        intensities.push(val);
    }

    // Sum-rule check: integral of normalized lineshape over energy (eV)
    let de_ev = (d_rel_cm1 * CM1_TO_EV).abs();
    let mut sum_rule = 0.0f64;
    for (idx, &y) in intensities.iter().enumerate() {
        let w = if idx == 0 || idx + 1 == n_e { 0.5 } else { 1.0 };
        sum_rule += w * y * de_ev;
    }
    dusch.fc_sum_rule_integral = sum_rule;

    let (radiative_rate_s1, radiative_lifetime_ns) = if let Some(mu) = initial
        .transition_dipole_au
        .or(final_state.transition_dipole_au)
    {
        let kr = einstein_radiative_rate(peak_ev.max(e00_ev), mu);
        let tau_ns = if kr > 0.0 { Some(1.0e9 / kr) } else { None };
        (Some(kr), tau_ns)
    } else {
        (None, None)
    };

    let (isc_rate_s1, risc_rate_s1) = if let Some(soc) = opts.soc_cm1 {
        let ls = opts.lambda_solv_ev.unwrap_or(0.15);
        let mode = opts.mlj_mode_cm1.unwrap_or(1400.0);
        // Convention: exothermic ISC uses -e00_ev; endothermic RISC uses +e00_ev.
        let k_isc = mlj_rate(soc, -e00_ev, ls, dusch.reorganization_energy_ev, mode, opts.temperature_k);
        let k_risc = mlj_rate(soc, e00_ev, ls, dusch.reorganization_energy_ev, mode, opts.temperature_k);
        (Some(k_isc), Some(k_risc))
    } else {
        (None, None)
    };

    let peak_nm = if peak_ev > 1e-9 { 1_239.841_984 / peak_ev } else { 0.0 };

    VibronicResult {
        kind: opts.kind,
        temperature_k: opts.temperature_k,
        adiabatic_energy_ev: adiabatic_ev,
        zpe_initial_ev: zpe_i_ev,
        zpe_final_ev: zpe_f_ev,
        e00_ev,
        e00_cm1,
        e00_nm,
        peak_energy_ev: peak_ev,
        peak_nm,
        duschinsky: dusch,
        energies_ev,
        intensities,
        radiative_rate_s1,
        radiative_lifetime_ns,
        isc_rate_s1,
        risc_rate_s1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tvcf_displaced_harmonic_oscillator_sum_rule() {
        let s_target = 1.25_f64;
        let nu_cm1 = 1200.0_f64;
        let omega = nu_cm1 * CM1_TO_RAD_S;
        let k_si = (2.0 * s_target * HBAR_J_S / omega).sqrt();
        let k_mw = k_si / (AMU_TO_KG.sqrt() * ANG_TO_M);
        let m = 12.0_f64;
        let dx = k_mw * (2.0 / m).sqrt();

        let initial = HarmonicState {
            label: "S1".into(),
            energy_hartree: -100.0,
            masses_amu: vec![m, m],
            coords_angstrom: vec![[-0.5 - 0.5 * dx, 0.0, 0.0], [0.5 + 0.5 * dx, 0.0, 0.0]],
            freqs_cm1: vec![nu_cm1],
            normal_modes: vec![vec![-1.0 / 2.0_f64.sqrt(), 0.0, 0.0, 1.0 / 2.0_f64.sqrt(), 0.0, 0.0]],
            transition_dipole_au: Some([1.0, 0.0, 0.0]),
        };
        let final_state = HarmonicState {
            label: "S0".into(),
            energy_hartree: -100.1,
            masses_amu: vec![m, m],
            coords_angstrom: vec![[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0]],
            freqs_cm1: vec![nu_cm1],
            normal_modes: vec![vec![-1.0 / 2.0_f64.sqrt(), 0.0, 0.0, 1.0 / 2.0_f64.sqrt(), 0.0, 0.0]],
            transition_dipole_au: None,
        };

        let opts = VibronicOptions {
            kind: VibronicKind::Fluorescence,
            temperature_k: 298.15,
            broadening_cm1: 200.0,
            max_time_fs: 300.0,
            n_time_steps: 1024,
            rel_min_cm1: -6000.0,
            rel_max_cm1: 20000.0,
            n_energy_points: 2601,
            soc_cm1: Some(1.5),
            mlj_mode_cm1: Some(1200.0),
            lambda_solv_ev: Some(0.1),
        };
        let res = compute_vibronic_spectrum(&initial, &final_state, &opts);
        let err = (res.duschinsky.fc_sum_rule_integral - 1.0).abs();
        assert!(
            err < 1e-4,
            "TVCF sum rule violated: integral={:.8}, err={err:.3e}",
            res.duschinsky.fc_sum_rule_integral
        );
        assert!(res.radiative_rate_s1.unwrap() > 1e7);
        assert!(res.isc_rate_s1.unwrap() > 0.0);
        // For a TADF-like small singlet-triplet gap (0.10 eV), endothermic RISC rate is finite and > 0.
        let k_risc_tadf = mlj_rate(1.5, 0.10, 0.15, 0.15, 1200.0, 298.15);
        assert!(k_risc_tadf > 0.0 && k_risc_tadf.is_finite());
    }
}
