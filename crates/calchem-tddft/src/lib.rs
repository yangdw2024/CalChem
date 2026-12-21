//! `calchem-tddft`: Pure Rust Linear-Response Excited-State Engine (TD-DFT, TDA, TDHF, CIS).
//!
//! Capabilities:
//! - Full linear-response Casida TD-DFT / TDHF (`RPA`, `tda = false`) with exact Casida normalization $X^T X - Y^T Y = 1$
//! - Tamm-Dancoff Approximation (`TDA` / `CIS`, `tda = true`, $A X = \omega X$)
//! - Closed-shell RHF and RKS references across all 6 functionals (`SVWN5`, `BLYP`, `PBE`, `B3LYP`, `B3LYP5`, `PBE0`) + ECPs (`LANL2DZ`)
//! - Spin-adapted Singlet ($S_n$), Triplet ($T_n$), and combined (`Both`, yielding $\Delta E_{ST}$) manifolds
//! - Block Davidson subspace solvers with automatic degenerate-shell completion & dense fast-path
//! - Length-gauge transition electric dipole moments $\boldsymbol{\mu}_{0k}$, oscillator strengths $f_k$,
//!   dominant orbital transitions, and Gaussian-broadened UV-Vis molar absorption spectra $\varepsilon(\lambda)$

pub mod adc2;
pub mod davidson;
pub mod ris;
pub mod soc;
pub mod uks;

pub use adc2::{run_ri_adc2_from_scf, Adc2Options, Adc2Result, Adc2State, SOS_ADC2_OS_SCALE};
pub use ris::{run_tddft_ris_from_scf, RisOptions};
pub use soc::{compute_tddft_soc, SocCouplingEntry, SocResult, HARTREE_TO_INV_CM};

pub use uks::{
    run_uks_cis, run_uks_tddft, run_uks_tddft_from_scf, run_uks_tddft_from_scf_with_grid,
    run_uks_tddft_from_scf_with_grid_and_engines, run_uks_tddft_from_scf_with_grid_and_response,
    UksTddftResult,
};

use calchem_basis::BasisSet;
use calchem_dft::{FxcKernel, GridLevel, MolecularGrid, XcFunctional};
use calchem_int::primitive::{overlap_primitive, GaussianPair};
use calchem_int::{compute_sparse_eri, DirectFockEngine, RiJEngine, SparseSymmetricEri};
use calchem_model::{CalcError, Molecule, ScfOptions, ScfWavefunction};
use calchem_scf::{rhf, rks_with_grid, CosxStageEngines, ScfReusableEngines};
use calchem_tensor::{matmul, transpose, Matrix2D};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

use crate::davidson::{
    solve_rpa_with_screening, solve_tda_with_screening, EigenMode, ScreeningStage,
};

/// CODATA 2018 Hartree to electron-volt conversion factor.
pub const HARTREE_TO_EV: f64 = 27.211386245988;
/// CODATA 2018 $hc$ conversion factor (`nm * eV`).
pub const EV_TO_NM: f64 = 1239.8419843320028;
/// Wavenumber per eV (`cm^-1 / eV`).
pub const EV_TO_INV_CM: f64 = 8065.54393734921;
/// IUPAC prefactor for Gaussian-broadened molar decadic extinction coefficient
/// (`epsilon_max = UV_VIS_GAUSS_PREFACTOR * f / FWHM_cm^-1` in `L mol^-1 cm^-1`).
const UV_VIS_GAUSS_PREFACTOR: f64 = 2.1748105e8;

/// Target excited-state spin manifold(s) from a closed-shell singlet reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum SpinManifold {
    #[default]
    Singlet,
    Triplet,
    Both,
}

impl SpinManifold {
    pub fn from_name(name: &str) -> Result<Self, CalcError> {
        match name.trim().to_ascii_lowercase().as_str() {
            "singlet" | "singlets" | "s" => Ok(Self::Singlet),
            "triplet" | "triplets" | "t" => Ok(Self::Triplet),
            "both" | "all" | "singlet+triplet" | "st" => Ok(Self::Both),
            other => Err(CalcError::UnsupportedMethod(format!(
                "Unknown TD-DFT spin manifold '{other}'; expected 'singlet', 'triplet', or 'both'"
            ))),
        }
    }
}

/// Configuration options for CIS / TDHF / TDA-DFT / TD-DFT excited-state calculations.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TddftOptions {
    /// Number of lowest excited states to compute per spin manifold.
    pub n_states: usize,
    /// If `true`, use Tamm-Dancoff Approximation (`TDA` / `CIS`, $B = 0$);
    /// if `false`, solve full linear-response Casida `TD-DFT` / `TDHF` (`RPA`).
    pub tda: bool,
    /// Spin manifold(s) to solve (`Singlet`, `Triplet`, or `Both`).
    pub manifold: SpinManifold,
    /// DFT molecular quadrature grid level (used for RKS ground state and $f_{\text{xc}}$ kernel).
    pub grid_level: GridLevel,
    /// Maximum Block Davidson iterations.
    pub max_iter: usize,
    /// Residual norm convergence threshold (Hartree).
    pub conv_tol: f64,
    /// Force iterative Block Davidson solver even when `n_ov <= 64` (primarily for solver verification).
    pub force_davidson: bool,
    /// Underlying SCF options when running from geometry.
    pub scf_options: ScfOptions,
}

impl Default for TddftOptions {
    fn default() -> Self {
        Self {
            n_states: 5,
            tda: false,
            manifold: SpinManifold::Singlet,
            grid_level: GridLevel::Medium,
            max_iter: 80,
            conv_tol: 5e-5,
            force_davidson: false,
            scf_options: ScfOptions::default(),
        }
    }
}

/// Single occupied -> virtual canonical MO contribution to an excited state.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OrbitalTransition {
    /// Optional spin channel (`"alpha"` or `"beta"`) for unrestricted UHF/UKS TD-DFT; `None` for closed-shell RHF/RKS.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spin: Option<String>,
    /// 0-based canonical occupied MO index (`0..n_occ`, where `n_occ - 1` is HOMO).
    pub occ_index: usize,
    /// 0-based canonical virtual MO index (`n_occ..n_mo`, where `n_occ` is LUMO).
    pub virt_index: usize,
    /// Excitation amplitude $X_{ia}$.
    pub amplitude_x: f64,
    /// De-excitation amplitude $Y_{ia}$ (`0.0` in TDA/CIS).
    pub amplitude_y: f64,
    /// Normalized Casida weight $X_{ia}^2 - Y_{ia}^2$ (sums to `1.0` over all OV pairs).
    pub weight: f64,
}

/// Computed electronic excited state and spectroscopic observables.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExcitedState {
    /// 1-based energy-ordered state index across all computed states.
    pub state_index: usize,
    /// 1-based state index within its spin manifold (e.g. `1` for `S1` or `T1`).
    pub manifold_index: usize,
    /// Spectroscopic state label (`"S1"`, `"T1"`, ...).
    pub label: String,
    /// Spin multiplicity (`1` for Singlet, `3` for Triplet; reference multiplicity for unrestricted).
    pub multiplicity: usize,
    /// Excited-state spin expectation value $\langle S^2 \rangle$ for unrestricted UHF/UKS TD-DFT (`None` for closed-shell).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub s_squared: Option<f64>,
    /// Vertical excitation energy $\omega_k$ in Hartree.
    pub excitation_energy_hartree: f64,
    #[serde(default)]
    pub residual_norm_hartree: Option<f64>,
    /// Vertical excitation energy $\omega_k$ in eV.
    pub excitation_energy_ev: f64,
    /// Excited-state total vertical energy $E_0 + \omega_k$ in Hartree.
    pub total_energy_hartree: f64,
    /// Photon wavelength $\lambda_k = hc / \omega_k$ in nm.
    pub wavelength_nm: f64,
    /// Length-gauge electric transition dipole moment $\boldsymbol{\mu}_{0k}$ in atomic units ($e a_0$).
    pub transition_dipole_au: [f64; 3],
    /// Dimensionless dipole-length oscillator strength $f_k = \frac{2}{3} \omega_k |\boldsymbol{\mu}_{0k}|^2$.
    pub oscillator_strength: f64,
    /// Velocity-gauge electric transition dipole moment $\langle 0 | \nabla | k \rangle$ in atomic units.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub velocity_transition_dipole_au: Option<[f64; 3]>,
    /// Imaginary part of magnetic transition dipole moment $\operatorname{Im}\langle 0 | \hat{\mathbf{m}} | k \rangle$ in atomic units.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub magnetic_transition_dipole_au: Option<[f64; 3]>,
    /// Length-gauge ECD rotatory strength $R_{\text{len}}$ in $10^{-40}\text{ erg}\cdot\text{esu}\cdot\text{cm}/\text{Gauss}$.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotatory_strength_len_cgs: Option<f64>,
    /// Velocity-gauge ECD rotatory strength $R_{\text{vel}}$ in $10^{-40}\text{ erg}\cdot\text{esu}\cdot\text{cm}/\text{Gauss}$ (origin-invariant).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rotatory_strength_vel_cgs: Option<f64>,
    /// Dominant canonical MO pair transitions ordered by descending `|weight|`.
    pub dominant_transitions: Vec<OrbitalTransition>,
    /// Full excitation amplitude vector $X_{ia}$ (`n_occ * n_virt`), normalized with $X^T X - Y^T Y = 1$.
    #[serde(default, skip_serializing)]
    pub amplitude_x: Vec<f64>,
    /// Full de-excitation amplitude vector $Y_{ia}$ (`n_occ * n_virt`; all zeros in TDA/CIS).
    #[serde(default, skip_serializing)]
    pub amplitude_y: Vec<f64>,
}

/// Gaussian-broadened UV-Vis absorption spectrum.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UvVisSpectrum {
    pub wavelengths_nm: Vec<f64>,
    pub energies_ev: Vec<f64>,
    /// Molar decadic absorption coefficient $\varepsilon(\lambda)$ in $\text{L mol}^{-1}\text{ cm}^{-1}$.
    pub epsilon_l_mol_cm: Vec<f64>,
    pub fwhm_ev: f64,
}

/// Complete output of a CIS / TDHF / TDA-DFT / TD-DFT calculation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TddftResult {
    pub ground_energy_hartree: f64,
    pub xc_functional: Option<String>,
    pub tda: bool,
    pub n_occ: usize,
    pub n_virt: usize,
    pub homo_energy_hartree: f64,
    pub lumo_energy_hartree: f64,
    pub ks_gap_ev: f64,
    /// Lowest singlet vertical excitation energy $E(S_1)$ in eV (optical gap $E_g^{\text{opt}}$).
    pub optical_gap_ev: Option<f64>,
    /// Lowest triplet vertical excitation energy $E(T_1)$ in eV.
    pub lowest_triplet_ev: Option<f64>,
    /// Singlet-triplet splitting $\Delta E_{ST} = E(S_1) - E(T_1)$ in eV (when both manifolds are computed).
    pub delta_est_ev: Option<f64>,
    pub davidson_iterations_singlet: usize,
    pub davidson_iterations_triplet: usize,
    pub states: Vec<ExcitedState>,
    pub scf_wavefunction: ScfWavefunction,
    #[serde(default)]
    pub gpu_kernel_invocations: usize,
    #[serde(default)]
    pub gpu_fallback_invocations: usize,
    /// Effective COSX grid level actually used by TD-DFT response (`None` if COSX was not active).
    #[serde(default, skip_serializing)]
    pub td_cosx_grid: Option<calchem_model::CosxGridLevel>,
    /// Effective DFT grid level actually used by `FxcKernel` (`None` if HF/CIS).
    #[serde(default, skip_serializing)]
    pub td_fxc_grid: Option<GridLevel>,
}

/// Computes the 3 Cartesian AO electric dipole integral matrices $\langle \mu | r_q | \nu \rangle$ ($q \in \{x,y,z\}$).
pub fn compute_ao_dipole_matrices(basis: &BasisSet) -> [Matrix2D; 3] {
    let n = basis.n_ao;
    let mut mats = [
        Matrix2D::zeros(n, n),
        Matrix2D::zeros(n, n),
        Matrix2D::zeros(n, n),
    ];

    for sh_a in &basis.shells {
        let comps_a = sh_a.components();
        for sh_b in &basis.shells {
            if sh_b.ao_offset < sh_a.ao_offset {
                continue;
            }
            let comps_b = sh_b.components();
            for (ia, &ca) in comps_a.iter().enumerate() {
                let mu = sh_a.ao_offset + ia;
                let ca_i32 = ca.map(|v| v as i32);
                for (ib, &cb) in comps_b.iter().enumerate() {
                    let nu = sh_b.ao_offset + ib;
                    if nu < mu {
                        continue;
                    }
                    let cb_i32 = cb.map(|v| v as i32);

                    let mut dip = [0.0f64; 3];
                    for (pa_idx, pa) in sh_a.primitives.iter().enumerate() {
                        let norm_a = sh_a.primitive_norm_for(pa_idx, ca);
                        for (pb_idx, pb) in sh_b.primitives.iter().enumerate() {
                            let norm_b = sh_b.primitive_norm_for(pb_idx, cb);
                            let weight = pa.coeff * pb.coeff * norm_a * norm_b;
                            let pair = GaussianPair::new(
                                pa.exponent,
                                sh_a.center,
                                pb.exponent,
                                sh_b.center,
                            );
                            let s0 = overlap_primitive(ca_i32, cb_i32, &pair);
                            for q in 0..3 {
                                let mut ca_plus = ca_i32;
                                ca_plus[q] += 1;
                                let s_plus = overlap_primitive(ca_plus, cb_i32, &pair);
                                dip[q] += weight * (s_plus + sh_a.center[q] * s0);
                            }
                        }
                    }

                    for q in 0..3 {
                        mats[q].set(mu, nu, dip[q]);
                        mats[q].set(nu, mu, dip[q]);
                    }
                }
            }
        }
    }

    mats
}

/// Coulomb contraction $J_{\mu\nu}[M] = \sum_{\lambda\sigma} (\mu\nu|\lambda\sigma) M_{\lambda\sigma}$
/// for symmetric $M$ using sparse 8-fold symmetric ERIs.
pub(crate) fn contract_j_sym(eri: &SparseSymmetricEri, m_sym: &Matrix2D) -> Matrix2D {
    let n = m_sym.rows;
    Matrix2D {
        rows: n,
        cols: n,
        data: eri.contract_rks(&m_sym.data, 0.0),
    }
}

/// Exact-exchange contraction $K_{\mu\nu}[X] = \sum_{\lambda\sigma} (\mu\lambda|\nu\sigma) X_{\lambda\sigma}$
/// for a general (non-symmetric, symmetric, or antisymmetric) AO transition density $X$.
pub(crate) fn contract_k_gen(eri: &SparseSymmetricEri, x_ao: &Matrix2D) -> Matrix2D {
    let n = x_ao.rows;
    Matrix2D {
        rows: n,
        cols: n,
        data: eri.contract_k_gen(&x_ao.data),
    }
}

/// Transforms an OV vector `u` (`n_occ * n_virt`) into symmetric AO transition density
/// $D_{\text{sym}} = \frac{1}{2}(D + D^T)$ and optionally antisymmetric $D_{\text{anti}} = \frac{1}{2}(D - D^T)$,
/// where $D = C_{\text{occ}} U C_{\text{virt}}^T$.
pub(crate) fn ov_to_ao_sym_anti(
    u: &[f64],
    c_occ: &Matrix2D,
    c_virt_t: &Matrix2D,
    n_occ: usize,
    n_virt: usize,
    need_anti: bool,
) -> (Matrix2D, Option<Matrix2D>) {
    let mut u_mat = Matrix2D::zeros(n_occ, n_virt);
    u_mat.data.copy_from_slice(u);
    let tmp = matmul(c_occ, &u_mat);
    let d = matmul(&tmp, c_virt_t);
    let n = d.rows;
    let mut d_sym = Matrix2D::zeros(n, n);
    let mut d_anti = if need_anti {
        Some(Matrix2D::zeros(n, n))
    } else {
        None
    };
    for i in 0..n {
        for j in i..n {
            let dij = d.get(i, j);
            let dji = d.get(j, i);
            let s = 0.5 * (dij + dji);
            d_sym.set(i, j, s);
            d_sym.set(j, i, s);
            if let Some(ref mut da) = d_anti {
                let a = 0.5 * (dij - dji);
                da.set(i, j, a);
                da.set(j, i, -a);
            }
        }
    }
    (d_sym, d_anti)
}

/// Transforms an OV vector `u` (`n_occ * n_virt`) into AO transition density $D = C_{\text{occ}} U C_{\text{virt}}^T$,
/// plus its symmetric part $D_{\text{sym}} = \frac{1}{2}(D + D^T)$ and antisymmetric part $D_{\text{anti}} = \frac{1}{2}(D - D^T)$.
fn ov_to_ao_densities(
    u: &[f64],
    c_occ: &Matrix2D,
    c_virt_t: &Matrix2D,
    n_occ: usize,
    n_virt: usize,
) -> (Matrix2D, Matrix2D, Matrix2D) {
    let mut u_mat = Matrix2D::zeros(n_occ, n_virt);
    u_mat.data.copy_from_slice(u);
    let tmp = matmul(c_occ, &u_mat);
    let d = matmul(&tmp, c_virt_t);
    let n = d.rows;
    let mut d_sym = Matrix2D::zeros(n, n);
    let mut d_anti = Matrix2D::zeros(n, n);
    for i in 0..n {
        for j in i..n {
            let dij = d.get(i, j);
            let dji = d.get(j, i);
            let s = 0.5 * (dij + dji);
            let a = 0.5 * (dij - dji);
            d_sym.set(i, j, s);
            d_sym.set(j, i, s);
            d_anti.set(i, j, a);
            d_anti.set(j, i, -a);
        }
    }
    (d, d_sym, d_anti)
}

/// Projects an AO Fock-like response matrix $G$ (`n_ao x n_ao`) onto the MO OV block: $(C_{\text{occ}}^T G C_{\text{virt}})_{ia}$.
pub(crate) fn ao_to_ov(g_ao: &Matrix2D, c_occ_t: &Matrix2D, c_virt: &Matrix2D) -> Vec<f64> {
    let tmp = matmul(c_occ_t, g_ao);
    matmul(&tmp, c_virt).data
}

/// Canonicalizes the overall $\pm 1$ phase of `(X, Y)` so the largest-magnitude element of `X` is positive.
pub(crate) fn canonicalize_mode_phase(mode: &mut EigenMode) {
    let mut best_idx = 0usize;
    let mut best_abs = -1.0f64;
    for (idx, &v) in mode.x.iter().enumerate() {
        let a = v.abs();
        if a > best_abs + 1e-14 {
            best_abs = a;
            best_idx = idx;
        }
    }
    if !mode.x.is_empty() && mode.x[best_idx] < 0.0 {
        for v in &mut mode.x {
            *v = -*v;
        }
        for v in &mut mode.y {
            *v = -*v;
        }
    }
}

/// Conversion factor from atomic units of rotatory strength to `10^-40 erg*esu*cm/Gauss`.
pub const ROTATORY_AU_TO_CGS: f64 = 471.443_607;

/// Builds an [`ExcitedState`] record from a converged [`EigenMode`].
#[allow(clippy::too_many_arguments)]
fn build_excited_state(
    mut mode: EigenMode,
    manifold_index: usize,
    triplet: bool,
    ground_energy_hartree: f64,
    n_occ: usize,
    n_virt: usize,
    c_occ: &Matrix2D,
    c_virt_t: &Matrix2D,
    ao_dipoles: &[Matrix2D; 3],
    ao_nabla: &[Matrix2D; 3],
    ao_ang: &[Matrix2D; 3],
) -> ExcitedState {
    canonicalize_mode_phase(&mut mode);
    let omega_eh = mode.omega;
    let omega_ev = omega_eh * HARTREE_TO_EV;
    let wavelength_nm = if omega_ev > 1e-12 {
        EV_TO_NM / omega_ev
    } else {
        f64::INFINITY
    };

    // Length-gauge electric transition dipole moment (zero by spin orthogonality for triplets):
    // mu_{0k, q} = -sqrt(2) * Tr[ d_q^{AO} * C_occ * (X_k + Y_k) * C_virt^T ]
    let mut tdip = [0.0f64; 3];
    let mut tdip_vel = [0.0f64; 3];
    let mut mdip_im = [0.0f64; 3];
    let mut r_len_cgs = 0.0f64;
    let mut r_vel_cgs = 0.0f64;
    if !triplet {
        let mut xpy_mat = Matrix2D::zeros(n_occ, n_virt);
        let mut xmy_mat = Matrix2D::zeros(n_occ, n_virt);
        for idx in 0..(n_occ * n_virt) {
            xpy_mat.data[idx] = mode.x[idx] + mode.y[idx];
            xmy_mat.data[idx] = mode.x[idx] - mode.y[idx];
        }
        let d_tr = matmul(&matmul(c_occ, &xpy_mat), c_virt_t);
        let d_tr_minus = matmul(&matmul(c_occ, &xmy_mat), c_virt_t);
        let pref = -std::f64::consts::SQRT_2;
        for q in 0..3 {
            let s: f64 = ao_dipoles[q]
                .data
                .iter()
                .zip(d_tr.data.iter())
                .map(|(a, b)| a * b)
                .sum();
            tdip[q] = pref * s;
            let sn: f64 = ao_nabla[q]
                .data
                .iter()
                .zip(d_tr_minus.data.iter())
                .map(|(a, b)| a * b)
                .sum();
            tdip_vel[q] = std::f64::consts::SQRT_2 * sn;
            let sl: f64 = ao_ang[q]
                .data
                .iter()
                .zip(d_tr_minus.data.iter())
                .map(|(a, b)| a * b)
                .sum();
            mdip_im[q] = -0.5 * std::f64::consts::SQRT_2 * sl;
        }
        let dot_len = tdip[0] * mdip_im[0] + tdip[1] * mdip_im[1] + tdip[2] * mdip_im[2];
        r_len_cgs = dot_len * ROTATORY_AU_TO_CGS;
        if omega_eh > 1e-12 {
            let dot_vel =
                tdip_vel[0] * mdip_im[0] + tdip_vel[1] * mdip_im[1] + tdip_vel[2] * mdip_im[2];
            r_vel_cgs = -(dot_vel / omega_eh) * ROTATORY_AU_TO_CGS;
        }
    }
    let dip_sq = tdip[0] * tdip[0] + tdip[1] * tdip[1] + tdip[2] * tdip[2];
    let osc = (2.0 / 3.0) * omega_eh * dip_sq;

    // Dominant canonical orbital transitions
    let mut trans: Vec<OrbitalTransition> = Vec::with_capacity(n_occ * n_virt);
    for i in 0..n_occ {
        for a in 0..n_virt {
            let idx = i * n_virt + a;
            let xi = mode.x[idx];
            let yi = mode.y[idx];
            let w = xi * xi - yi * yi;
            trans.push(OrbitalTransition {
                spin: None,
                occ_index: i,
                virt_index: n_occ + a,
                amplitude_x: xi,
                amplitude_y: yi,
                weight: w,
            });
        }
    }
    trans.sort_by(|a, b| b.weight.abs().total_cmp(&a.weight.abs()));

    let mut dominant = Vec::new();
    for (idx, t) in trans.into_iter().enumerate() {
        if idx == 0 || (idx < 6 && t.weight.abs() >= 0.02) {
            dominant.push(t);
        } else {
            break;
        }
    }

    let multiplicity = if triplet { 3 } else { 1 };
    let label = if triplet {
        format!("T{manifold_index}")
    } else {
        format!("S{manifold_index}")
    };

    ExcitedState {
        state_index: 0,
        manifold_index,
        label,
        multiplicity,
        s_squared: None,
        excitation_energy_hartree: omega_eh,
        residual_norm_hartree: Some(mode.residual_norm),
        excitation_energy_ev: omega_ev,
        total_energy_hartree: ground_energy_hartree + omega_eh,
        wavelength_nm,
        transition_dipole_au: tdip,
        oscillator_strength: osc,
        velocity_transition_dipole_au: (!triplet).then_some(tdip_vel),
        magnetic_transition_dipole_au: (!triplet).then_some(mdip_im),
        rotatory_strength_len_cgs: (!triplet).then_some(r_len_cgs),
        rotatory_strength_vel_cgs: (!triplet).then_some(r_vel_cgs),
        dominant_transitions: dominant,
        amplitude_x: mode.x,
        amplitude_y: mode.y,
    }
}

/// Runs CIS (`tda = true`) or TDHF (`tda = false`) from geometry on a closed-shell molecule.
pub fn run_cis(
    mol: &Molecule,
    basis: &BasisSet,
    opts: &TddftOptions,
) -> Result<TddftResult, CalcError> {
    if opts.n_states == 0 {
        return Err(CalcError::InvalidMolecule(
            "TddftOptions.n_states must be >= 1".into(),
        ));
    }
    if opts.max_iter == 0 || !opts.conv_tol.is_finite() || opts.conv_tol <= 0.0 {
        return Err(CalcError::InvalidMolecule(
            "TddftOptions.max_iter must be >= 1 and conv_tol must be finite and > 0".into(),
        ));
    }
    let wfn = rhf(mol, basis, &opts.scf_options)?;
    run_tddft_from_scf(mol, basis, &wfn, None, opts)
}

/// Runs TD-DFT (`tda = false`) or TDA-DFT (`tda = true`) — or CIS/TDHF when `xc` is `None` —
/// end-to-end starting from molecular geometry.
pub fn run_tddft(
    mol: &Molecule,
    basis: &BasisSet,
    xc: Option<XcFunctional>,
    opts: &TddftOptions,
) -> Result<TddftResult, CalcError> {
    if opts.n_states == 0 {
        return Err(CalcError::InvalidMolecule(
            "TddftOptions.n_states must be >= 1".into(),
        ));
    }
    if opts.max_iter == 0 || !opts.conv_tol.is_finite() || opts.conv_tol <= 0.0 {
        return Err(CalcError::InvalidMolecule(
            "TddftOptions.max_iter must be >= 1 and conv_tol must be finite and > 0".into(),
        ));
    }
    match xc {
        None => {
            let wfn = rhf(mol, basis, &opts.scf_options)?;
            run_tddft_from_scf(mol, basis, &wfn, None, opts)
        }
        Some(func) => {
            let grid = MolecularGrid::build_for_basis(mol, basis, opts.grid_level);
            let wfn = rks_with_grid(mol, basis, func, &grid, &opts.scf_options)?;
            run_tddft_from_scf_with_grid(mol, basis, &wfn, Some((func, &grid)), opts)
        }
    }
}

/// Runs linear-response excited states atop an already-converged closed-shell [`ScfWavefunction`].
pub fn run_tddft_from_scf(
    mol: &Molecule,
    basis: &BasisSet,
    wfn: &ScfWavefunction,
    xc: Option<XcFunctional>,
    opts: &TddftOptions,
) -> Result<TddftResult, CalcError> {
    if opts.n_states == 0 {
        return Err(CalcError::InvalidMolecule(
            "TddftOptions.n_states must be >= 1".into(),
        ));
    }
    if opts.max_iter == 0 || !opts.conv_tol.is_finite() || opts.conv_tol <= 0.0 {
        return Err(CalcError::InvalidMolecule(
            "TddftOptions.max_iter must be >= 1 and conv_tol must be finite and > 0".into(),
        ));
    }
    match xc {
        None => run_tddft_from_scf_with_grid(mol, basis, wfn, None, opts),
        Some(func) => {
            let grid = MolecularGrid::build_for_basis(mol, basis, opts.grid_level);
            run_tddft_from_scf_with_grid(mol, basis, wfn, Some((func, &grid)), opts)
        }
    }
}

/// Runs linear-response excited states atop an already-converged closed-shell [`ScfWavefunction`]
/// while reusing an existing SCF [`MolecularGrid`] when available.
pub fn run_tddft_from_scf_with_grid(
    mol: &Molecule,
    basis: &BasisSet,
    wfn: &ScfWavefunction,
    xc_and_grid: Option<(XcFunctional, &MolecularGrid)>,
    opts: &TddftOptions,
) -> Result<TddftResult, CalcError> {
    run_tddft_from_scf_with_grid_and_response(mol, basis, wfn, xc_and_grid, opts, None)
}

/// Optional external singlet symmetric response kernel (e.g. LR-PCM / SMD continuum solvation)
/// contracted against symmetric AO transition densities $D_{\text{sym}}$ during singlet TD-DFT / TDA.
pub trait SingletResponseKernel: Sync {
    /// Validates that the kernel's AO dimension matches `n_ao`.
    fn validate_n_ao(&self, n_ao: usize) -> Result<(), CalcError>;
    /// Contracts a batch of symmetric AO transition densities $D_{\text{sym}}$ into AO response matrices.
    fn contract_batch(&self, d_sym_list: &[Matrix2D]) -> Vec<Matrix2D>;
}

/// Runs linear-response excited states atop an already-converged closed-shell [`ScfWavefunction`]
/// with an optional external singlet response kernel (such as LR-PCM / SMD reaction-field response).
pub fn run_tddft_from_scf_with_grid_and_response(
    mol: &Molecule,
    basis: &BasisSet,
    wfn: &ScfWavefunction,
    xc_and_grid: Option<(XcFunctional, &MolecularGrid)>,
    opts: &TddftOptions,
    extra_singlet_kernel: Option<&dyn SingletResponseKernel>,
) -> Result<TddftResult, CalcError> {
    run_tddft_from_scf_with_grid_and_engines(
        mol,
        basis,
        wfn,
        xc_and_grid,
        opts,
        extra_singlet_kernel,
        None,
    )
}

/// Runs linear-response excited states atop an already-converged closed-shell [`ScfWavefunction`]
/// while reusing SCF-built `CosxEngine`/`RiJEngine` instances when available.
pub fn run_tddft_from_scf_with_grid_and_engines(
    mol: &Molecule,
    basis: &BasisSet,
    wfn: &ScfWavefunction,
    xc_and_grid: Option<(XcFunctional, &MolecularGrid)>,
    opts: &TddftOptions,
    extra_singlet_kernel: Option<&dyn SingletResponseKernel>,
    reused_engines: Option<&ScfReusableEngines>,
) -> Result<TddftResult, CalcError> {
    if opts.n_states == 0 {
        return Err(CalcError::InvalidMolecule(
            "TddftOptions.n_states must be >= 1".into(),
        ));
    }
    if opts.max_iter == 0 || !opts.conv_tol.is_finite() || opts.conv_tol <= 0.0 {
        return Err(CalcError::InvalidMolecule(
            "TddftOptions.max_iter must be >= 1 and conv_tol must be finite and > 0".into(),
        ));
    }
    let (n_alpha, n_beta) = basis.validate_rhf_valence(mol)?;
    let use_rij = opts.scf_options.density_fitting || wfn.density_fitting;
    let use_cosx = opts.scf_options.use_cosx || wfn.use_cosx;
    let effective_cosx_grid = if opts.scf_options.use_cosx {
        opts.scf_options.cosx_grid
    } else {
        wfn.cosx_grid
    };
    if opts.scf_options.direct == Some(false) && (use_rij || use_cosx) {
        return Err(CalcError::UnsupportedMethod(
            "RI-J / COSX TD-DFT response cannot be combined with stored-ERI mode".into(),
        ));
    }
    if let Some((func, _)) = xc_and_grid {
        func.validate_native()?;
    }
    let mo_stride = if !wfn.converged
        || wfn.n_ao != basis.n_ao
        || wfn.mo_energies.len() != wfn.n_mo
        || wfn.density_alpha.len() != basis.n_ao * basis.n_ao
    {
        None
    } else {
        wfn.mo_row_stride()
    };
    let Some(mo_stride) = mo_stride else {
        return Err(CalcError::InvalidMolecule(
            "TD-DFT requires a converged, dimensionally consistent SCF wavefunction".into(),
        ));
    };
    let mut effective_scf_opts = opts.scf_options.clone();
    effective_scf_opts.density_fitting = use_rij;
    effective_scf_opts.use_cosx = use_cosx;
    effective_scf_opts.cosx_grid = effective_cosx_grid;
    let use_direct = calchem_scf::should_use_direct(basis, &effective_scf_opts);
    calchem_scf::validate_resources_and_options(
        basis,
        &calchem_model::ScfOptions {
            direct: Some(use_direct),
            ..effective_scf_opts.clone()
        },
    )?;
    if n_alpha != n_beta {
        return Err(CalcError::UnsupportedMethod(
            "Closed-shell TD-DFT / CIS requires n_alpha == n_beta (multiplicity = 1)".into(),
        ));
    }
    let n_occ = n_alpha;
    let n_ao = basis.n_ao;
    if let Some(kernel) = extra_singlet_kernel {
        kernel.validate_n_ao(n_ao)?;
    }
    let n_mo = wfn.n_mo;
    if n_occ == 0 || n_occ >= n_mo {
        return Err(CalcError::UnsupportedBasis(format!(
            "TD-DFT requires at least 1 occupied and 1 virtual MO (got n_occ={n_occ}, n_mo={n_mo})"
        )));
    }
    let n_virt = n_mo - n_occ;
    let n_ov = n_occ * n_virt;

    // Extract C_occ (n_ao x n_occ) and C_virt (n_ao x n_virt) using actual MO row stride
    let mut c_occ = Matrix2D::zeros(n_ao, n_occ);
    let mut c_virt = Matrix2D::zeros(n_ao, n_virt);
    for mu in 0..n_ao {
        let row = &wfn.mo_coefficients[mu * mo_stride..mu * mo_stride + n_mo];
        for i in 0..n_occ {
            c_occ.set(mu, i, row[i]);
        }
        for a in 0..n_virt {
            c_virt.set(mu, a, row[n_occ + a]);
        }
    }
    let c_occ_t = transpose(&c_occ);
    let c_virt_t = transpose(&c_virt);

    // Orbital energy differences diag[i * n_virt + a] = eps_{n_occ + a} - eps_i
    let mut diag = vec![0.0f64; n_ov];
    for i in 0..n_occ {
        let ei = wfn.mo_energies[i];
        for a in 0..n_virt {
            diag[i * n_virt + a] = wfn.mo_energies[n_occ + a] - ei;
        }
    }

    let (c_hf, lr_beta, lr_omega) = match xc_and_grid {
        None => (1.0, 0.0, None),
        Some((func, _)) => {
            if let Some((alpha, beta, omega)) = func.range_separated_params() {
                (alpha, beta, Some(omega))
            } else {
                (func.exact_exchange_fraction(), 0.0, None)
            }
        }
    };

    // Precompute 2e response engines (RI-J Coulomb, COSX Exchange, Direct-4c, or Stored ERI)
    let need_singlet = matches!(opts.manifold, SpinManifold::Singlet | SpinManifold::Both);
    let need_triplet = matches!(opts.manifold, SpinManifold::Triplet | SpinManifold::Both);
    let has_c_hf = c_hf.abs() > 1e-15;
    let need_lr_eri = lr_omega.is_some() && lr_beta.abs() > 1e-15;
    let has_exx = has_c_hf || need_lr_eri;
    let need_eri = need_singlet || has_c_hf;

    let rij_opt: Option<Arc<RiJEngine>> = if use_rij && need_singlet {
        if let Some(existing) = reused_engines.and_then(|e| e.rij.as_ref()) {
            Some(Arc::clone(existing))
        } else {
            Some(Arc::new(RiJEngine::with_basis(
                mol,
                basis,
                opts.scf_options.use_gpu,
                opts.scf_options.jfit_basis,
            )?))
        }
    } else {
        None
    };
    let mut td_cosx_grid_used: Option<calchem_model::CosxGridLevel> = None;
    let cosx_stages_opt = if use_cosx && has_exx {
        if let Some(existing) = reused_engines.and_then(|e| e.cosx.as_ref()) {
            let td_coarse_resp = if effective_scf_opts.cosx_grid != calchem_model::CosxGridLevel::Coarse
                && std::env::var_os("CALCHEM_TD_STRICT_COSX_GRID").is_none()
            {
                td_cosx_grid_used = Some(calchem_model::CosxGridLevel::Coarse);
                if let Some(c_reused) = reused_engines.and_then(|e| e.cosx_coarse.as_ref()) {
                    Some(Arc::clone(c_reused))
                } else {
                    let g = MolecularGrid::build_cosx(mol, basis, calchem_model::CosxGridLevel::Coarse);
                    let pts: Vec<calchem_int::CosxGridPoint> = g
                        .points
                        .iter()
                        .map(|gp| calchem_int::CosxGridPoint {
                            coords: gp.coords,
                            weight: gp.weight,
                            raw_weight: gp.raw_weight,
                            host_atom: gp.host_atom,
                        })
                        .collect();
                    Some(Arc::new(calchem_int::CosxEngine::new(
                        basis,
                        &pts,
                        effective_scf_opts.use_gpu,
                    )))
                }
            } else {
                td_cosx_grid_used = Some(effective_scf_opts.cosx_grid);
                None
            };
            let target = td_coarse_resp.unwrap_or_else(|| Arc::clone(existing));
            Some(CosxStageEngines {
                target,
                coarse: None,
            })
        } else {
            let mut td_scf_opts = effective_scf_opts.clone();
            if td_scf_opts.cosx_grid != calchem_model::CosxGridLevel::Coarse
                && std::env::var_os("CALCHEM_TD_STRICT_COSX_GRID").is_none()
            {
                td_scf_opts.cosx_grid = calchem_model::CosxGridLevel::Coarse;
            }
            td_cosx_grid_used = Some(td_scf_opts.cosx_grid);
            calchem_scf::build_cosx_stages_if_needed(mol, basis, &td_scf_opts, true)?
        }
    } else {
        None
    };
    let base_rij_k = rij_opt
        .as_ref()
        .map_or(0, |r| r.gpu_kernel_invocations.load(std::sync::atomic::Ordering::Relaxed));
    let base_rij_fb = rij_opt
        .as_ref()
        .map_or(0, |r| r.gpu_fallback_invocations.load(std::sync::atomic::Ordering::Relaxed));
    let base_cosx_k = cosx_stages_opt.as_ref().map_or(0, |c| {
        c.target.gpu_kernel_invocations() + c.coarse.as_ref().map_or(0, |x| x.gpu_kernel_invocations())
    });
    let base_cosx_fb = cosx_stages_opt.as_ref().map_or(0, |c| {
        c.target.gpu_fallback_invocations()
            + c.coarse.as_ref().map_or(0, |x| x.gpu_fallback_invocations())
    });

    let need_direct_j = use_direct && need_singlet && rij_opt.is_none();
    let need_direct_k = use_direct && has_exx && cosx_stages_opt.is_none();

    let eri_opt: Option<SparseSymmetricEri> = if !use_direct && need_eri {
        Some(compute_sparse_eri(basis))
    } else {
        None
    };
    let eri_lr_opt: Option<SparseSymmetricEri> = if !use_direct && need_lr_eri {
        Some(calchem_int::compute_sparse_eri_with_omega(
            basis,
            &calchem_int::IntegralOptions::default(),
            lr_omega,
        ))
    } else {
        None
    };
    let pinned_thresh = std::env::var("CALCHEM_DIRECT_THRESH")
        .ok()
        .and_then(|s| s.parse::<f64>().ok());
    let tight_thresh =
        pinned_thresh.unwrap_or_else(|| (opts.conv_tol * 1e-5).clamp(1e-12, 1e-11));
    let coarse_thresh =
        pinned_thresh.unwrap_or_else(|| (tight_thresh * 100.0).min(1e-9));
    let has_coarse_cosx = cosx_stages_opt
        .as_ref()
        .and_then(|c| c.coarse.as_ref())
        .is_some();
    let has_coarse_fxc = !use_cosx
        && xc_and_grid.is_some_and(|(_, g)| {
            g.level != calchem_dft::GridLevel::Coarse && g.points.len() > 25_000
        });
    let enable_coarse = pinned_thresh.is_none()
        && ((need_direct_j || need_direct_k) && coarse_thresh > tight_thresh
            || has_coarse_cosx
            || has_coarse_fxc);
    let direct_opt: Option<DirectFockEngine> = if need_direct_j || need_direct_k {
        Some(DirectFockEngine::new_with_gpu(
            basis,
            tight_thresh,
            opts.scf_options.use_gpu,
        ))
    } else {
        None
    };

    let mut td_fxc_grid_used: Option<GridLevel> = None;
    let fxc_opt: Option<FxcKernel> = xc_and_grid.map(|(func, grid)| {
        let mut p_tot = Matrix2D::zeros(n_ao, n_ao);
        p_tot.data.copy_from_slice(&wfn.density_alpha);
        if grid.level == calchem_dft::GridLevel::Fine
            && grid.points.len() > 200_000
            && std::env::var_os("CALCHEM_TD_STRICT_FXC_GRID").is_none()
        {
            td_fxc_grid_used = Some(calchem_dft::GridLevel::Medium);
            let mgrid = calchem_dft::MolecularGrid::build_for_basis(
                mol,
                basis,
                calchem_dft::GridLevel::Medium,
            );
            FxcKernel::new_with_gpu_channels(
                basis,
                &mgrid,
                func,
                &p_tot,
                opts.scf_options.use_gpu,
                need_triplet,
            )
        } else {
            td_fxc_grid_used = Some(grid.level);
            FxcKernel::new_with_gpu_channels(
                basis,
                grid,
                func,
                &p_tot,
                opts.scf_options.use_gpu,
                need_triplet,
            )
        }
    });
    let fxc_coarse_opt: Option<FxcKernel> = if has_coarse_fxc && enable_coarse {
        xc_and_grid.and_then(|(func, grid)| {
            if grid.level != calchem_dft::GridLevel::Coarse && grid.points.len() > 25_000 {
                let mut p_tot = Matrix2D::zeros(n_ao, n_ao);
                p_tot.data.copy_from_slice(&wfn.density_alpha);
                let cgrid = calchem_dft::MolecularGrid::build_for_basis(
                    mol,
                    basis,
                    calchem_dft::GridLevel::Coarse,
                );
                Some(FxcKernel::new_with_gpu_channels(
                    basis,
                    &cgrid,
                    func,
                    &p_tot,
                    false,
                    need_triplet,
                ))
            } else {
                None
            }
        })
    } else {
        None
    };

    let ao_dipoles = compute_ao_dipole_matrices(basis);
    let ao_nabla = calchem_int::compute_nabla_ao(basis);
    let ao_ang = calchem_int::compute_angular_momentum_ao(basis, [0.0, 0.0, 0.0]);
    let nn = n_ao * n_ao;
    let max_batch_chunk = ((256usize << 20) / (nn.saturating_mul(24).max(1))).max(1);
    let profile_td = std::env::var_os("CALCHEM_PROFILE").is_some();
    let prof_rij_ns = std::sync::atomic::AtomicU64::new(0);
    let prof_cosx_ns = std::sync::atomic::AtomicU64::new(0);
    let prof_dir_ns = std::sync::atomic::AtomicU64::new(0);
    let prof_fxc_ns = std::sync::atomic::AtomicU64::new(0);
    let prof_ext_ns = std::sync::atomic::AtomicU64::new(0);
    let prof_vecs = std::sync::atomic::AtomicUsize::new(0);

    struct BatchedAoContractions {
        j_sym: Vec<Matrix2D>,
        k_sym: Vec<Matrix2D>,
        k_anti: Vec<Matrix2D>,
        k_lr_sym: Vec<Matrix2D>,
        k_lr_anti: Vec<Matrix2D>,
        v_fxc: Vec<Matrix2D>,
        v_ext_singlet: Vec<Matrix2D>,
    }

    let eval_batched_contractions =
        |vecs: &[Vec<f64>], triplet: bool, stage: ScreeningStage| -> BatchedAoContractions {
            let b_len = vecs.len();
            if b_len == 0 {
                return BatchedAoContractions {
                    j_sym: Vec::new(),
                    k_sym: Vec::new(),
                    k_anti: Vec::new(),
                    k_lr_sym: Vec::new(),
                    k_lr_anti: Vec::new(),
                    v_fxc: Vec::new(),
                    v_ext_singlet: Vec::new(),
                };
            }

            let d_pairs: Vec<(Matrix2D, Option<Matrix2D>)> = vecs
                .par_iter()
                .map(|u| ov_to_ao_sym_anti(u, &c_occ, &c_virt_t, n_occ, n_virt, has_exx))
                .collect();
            let mut d_sym_list = Vec::with_capacity(b_len);
            let mut d_anti_list = Vec::with_capacity(if has_exx { b_len } else { 0 });
            for (ds, da_opt) in d_pairs {
                d_sym_list.push(ds);
                if let Some(da) = da_opt {
                    d_anti_list.push(da);
                }
            }

            let mut j_sym = if !triplet {
                Vec::with_capacity(b_len)
            } else {
                Vec::new()
            };
            let mut k_sym = if has_c_hf {
                Vec::with_capacity(b_len)
            } else {
                Vec::new()
            };
            let mut k_anti = if has_c_hf {
                Vec::with_capacity(b_len)
            } else {
                Vec::new()
            };
            let mut k_lr_sym = if need_lr_eri {
                Vec::with_capacity(b_len)
            } else {
                Vec::new()
            };
            let mut k_lr_anti = if need_lr_eri {
                Vec::with_capacity(b_len)
            } else {
                Vec::new()
            };

            if use_direct {
                let thresh = match stage {
                    ScreeningStage::Coarse => coarse_thresh,
                    ScreeningStage::Tight => tight_thresh,
                };

                // 1. RI-J Coulomb batch (when --rij is active)
                prof_vecs.fetch_add(b_len, std::sync::atomic::Ordering::Relaxed);
                if !triplet {
                    if let Some(ref rij) = rij_opt {
                        let t0 = std::time::Instant::now();
                        j_sym = rij.build_coulomb_batch(basis, &d_sym_list);
                        if profile_td {
                            prof_rij_ns.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                }

                // 2. COSX batched symmetric + antisymmetric exchange (when --cosx is active)
                if let Some(ref cosx_stages) = cosx_stages_opt {
                    let t0 = std::time::Instant::now();
                    let cosx = match stage {
                        ScreeningStage::Coarse => cosx_stages.coarse.as_ref().unwrap_or(&cosx_stages.target),
                        ScreeningStage::Tight => &cosx_stages.target,
                    };
                    if has_c_hf || need_lr_eri {
                        let mut mats: Vec<&[f64]> = Vec::with_capacity(b_len * 2);
                        let mut is_anti: Vec<bool> = Vec::with_capacity(b_len * 2);
                        for ds in &d_sym_list {
                            mats.push(&ds.data);
                            is_anti.push(false);
                        }
                        for da in &d_anti_list {
                            mats.push(&da.data);
                            is_anti.push(true);
                        }
                        let cosx_base = if !enable_coarse && cosx_stages.coarse.is_none() {
                            (opts.conv_tol * 8e-5).clamp(1e-11, 5e-9)
                        } else {
                            (opts.conv_tol * 1e-5).clamp(1e-12, 1e-10)
                        };
                        let cosx_tight = cosx_base / c_hf.abs().max(0.05);
                        let cosx_thresh = match stage {
                            ScreeningStage::Coarse => (cosx_tight * 100.0).min(1e-8 / c_hf.abs().max(0.05)),
                            ScreeningStage::Tight => cosx_tight,
                        };
                        if has_c_hf {
                            let mut k_all = cosx.build_k_batch_general(&mats, &is_anti, None, cosx_thresh);
                            let ka_raw = k_all.split_off(b_len);
                            k_sym = k_all
                                .into_iter()
                                .map(|data| Matrix2D { rows: n_ao, cols: n_ao, data })
                                .collect();
                            k_anti = ka_raw
                                .into_iter()
                                .map(|data| Matrix2D { rows: n_ao, cols: n_ao, data })
                                .collect();
                        }
                        if need_lr_eri {
                            let cosx_lr_thresh = cosx_base / lr_beta.abs().max(0.05);
                            let lr_t = match stage {
                                ScreeningStage::Coarse => (cosx_lr_thresh * 100.0).min(1e-8 / lr_beta.abs().max(0.05)),
                                ScreeningStage::Tight => cosx_lr_thresh,
                            };
                            let mut kl_all = cosx.build_k_batch_general(&mats, &is_anti, lr_omega, lr_t);
                            let kla_raw = kl_all.split_off(b_len);
                            k_lr_sym = kl_all
                                .into_iter()
                                .map(|data| Matrix2D { rows: n_ao, cols: n_ao, data })
                                .collect();
                            k_lr_anti = kla_raw
                                .into_iter()
                                .map(|data| Matrix2D { rows: n_ao, cols: n_ao, data })
                                .collect();
                        }
                    }
                    if profile_td {
                        prof_cosx_ns.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                    }
                }

                // 3. Direct-4c for whichever components (J and/or K) are not handled by RI-J / COSX
                let do_dir_j = !triplet && rij_opt.is_none();
                let do_dir_k_std = has_c_hf && cosx_stages_opt.is_none();
                let do_dir_k_lr = need_lr_eri && cosx_stages_opt.is_none();
                if do_dir_j || do_dir_k_std || do_dir_k_lr {
                    let t0 = std::time::Instant::now();
                    let direct = direct_opt.as_ref().expect("DirectFockEngine needed for TD-DFT");
                    for start in (0..b_len).step_by(max_batch_chunk) {
                        let end = (start + max_batch_chunk).min(b_len);
                        let ds_chunk = &d_sym_list[start..end];
                        let da_chunk = if do_dir_k_std || do_dir_k_lr {
                            &d_anti_list[start..end]
                        } else {
                            &[][..]
                        };

                        if do_dir_j || do_dir_k_std {
                            let (jc, ksc, kac) = direct.build_tddft_response_batch(
                                basis,
                                ds_chunk,
                                if do_dir_k_std { da_chunk } else { &[][..] },
                                do_dir_j,
                                do_dir_k_std,
                                None,
                                thresh,
                            );
                            if do_dir_j {
                                j_sym.extend(jc);
                            }
                            if do_dir_k_std {
                                k_sym.extend(ksc);
                                k_anti.extend(kac);
                            }
                        }

                        if do_dir_k_lr {
                            let (_, klsc, klac) = direct.build_tddft_response_batch(
                                basis,
                                ds_chunk,
                                da_chunk,
                                false,
                                true,
                                lr_omega,
                                thresh,
                            );
                            k_lr_sym.extend(klsc);
                            k_lr_anti.extend(klac);
                        }
                    }
                    if profile_td {
                        prof_dir_ns.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            } else {
                if !triplet || has_c_hf {
                    let eri = eri_opt.as_ref().expect("SparseSymmetricEri needed for TD-DFT");
                    if !triplet {
                        j_sym = d_sym_list
                            .par_iter()
                            .map(|ds| contract_j_sym(eri, ds))
                            .collect();
                    }
                    if has_c_hf {
                        k_sym = d_sym_list
                            .par_iter()
                            .map(|ds| contract_k_gen(eri, ds))
                            .collect();
                        k_anti = d_anti_list
                            .par_iter()
                            .map(|da| contract_k_gen(eri, da))
                            .collect();
                    }
                }
                if need_lr_eri {
                    let eri_lr = eri_lr_opt
                        .as_ref()
                        .expect("SparseSymmetricEri needed for LR-K");
                    k_lr_sym = d_sym_list
                        .par_iter()
                        .map(|ds| contract_k_gen(eri_lr, ds))
                        .collect();
                    k_lr_anti = d_anti_list
                        .par_iter()
                        .map(|da| contract_k_gen(eri_lr, da))
                        .collect();
                }
            }

            let v_fxc = if let Some(ref fxc) = fxc_opt {
                let t0 = std::time::Instant::now();
                let active_fxc = if stage == ScreeningStage::Coarse {
                    fxc_coarse_opt.as_ref().unwrap_or(fxc)
                } else {
                    fxc
                };
                let out = active_fxc.contract_batch(&d_sym_list, triplet);
                if profile_td {
                    prof_fxc_ns.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                }
                out
            } else {
                Vec::new()
            };
            let v_ext_singlet = if !triplet {
                if let Some(kernel) = extra_singlet_kernel {
                    let t0 = std::time::Instant::now();
                    let out = kernel.contract_batch(&d_sym_list);
                    if profile_td {
                        prof_ext_ns.fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                    }
                    out
                } else {
                    Vec::new()
                }
            } else {
                Vec::new()
            };

            if profile_td {
                let r_ms = prof_rij_ns.load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-6;
                let c_ms = prof_cosx_ns.load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-6;
                let f_ms = prof_fxc_ns.load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-6;
                let e_ms = prof_ext_ns.load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-6;
                eprintln!(
                    "[tddft_batch] stage={:?} triplet={} b_len={} cum_vecs={} | cum_ms: rij={:.1} cosx={:.1} fxc={:.1} ext={:.1}",
                    stage, triplet, b_len, prof_vecs.load(std::sync::atomic::Ordering::Relaxed), r_ms, c_ms, f_ms, e_ms
                );
            }

            BatchedAoContractions {
                j_sym,
                k_sym,
                k_anti,
                k_lr_sym,
                k_lr_anti,
                v_fxc,
                v_ext_singlet,
            }
        };

    let solve_manifold = |triplet: bool| -> Result<(Vec<ExcitedState>, usize), CalcError> {
        let manifold_enable_coarse = enable_coarse
            && ((!triplet && need_direct_j)
                || (has_exx && (need_direct_k || has_coarse_cosx))
                || fxc_coarse_opt.is_some());
        let (modes, iters) = if opts.tda {
            let apply_a = |vecs: &[Vec<f64>], stage: ScreeningStage| -> Vec<Vec<f64>> {
                if vecs.is_empty() {
                    return Vec::new();
                }
                let batch = eval_batched_contractions(vecs, triplet, stage);
                (0..vecs.len())
                    .into_par_iter()
                    .map(|b| {
                        let mut g_ao = Matrix2D::zeros(n_ao, n_ao);
                        if !triplet {
                            let j_data = &batch.j_sym[b].data;
                            for idx in 0..nn {
                                g_ao.data[idx] += 2.0 * j_data[idx];
                            }
                        }
                        if has_c_hf {
                            let ks_data = &batch.k_sym[b].data;
                            let ka_data = &batch.k_anti[b].data;
                            for idx in 0..nn {
                                g_ao.data[idx] -= c_hf * (ks_data[idx] + ka_data[idx]);
                            }
                        }
                        if need_lr_eri {
                            let kls_data = &batch.k_lr_sym[b].data;
                            let kla_data = &batch.k_lr_anti[b].data;
                            for idx in 0..nn {
                                g_ao.data[idx] -= lr_beta * (kls_data[idx] + kla_data[idx]);
                            }
                        }
                        if !batch.v_fxc.is_empty() {
                            let fxc_data = &batch.v_fxc[b].data;
                            for idx in 0..nn {
                                g_ao.data[idx] += fxc_data[idx];
                            }
                        }
                        if !triplet && !batch.v_ext_singlet.is_empty() {
                            let ext_data = &batch.v_ext_singlet[b].data;
                            for idx in 0..nn {
                                g_ao.data[idx] += 2.0 * ext_data[idx];
                            }
                        }

                        let mut au = ao_to_ov(&g_ao, &c_occ_t, &c_virt);
                        let u = &vecs[b];
                        for idx in 0..n_ov {
                            au[idx] += diag[idx] * u[idx];
                        }
                        au
                    })
                    .collect()
            };

            solve_tda_with_screening(
                &diag,
                opts.n_states,
                opts.max_iter,
                opts.conv_tol,
                opts.force_davidson,
                manifold_enable_coarse,
                apply_a,
            )?
        } else {
            let apply_apb_amb =
                |vecs: &[Vec<f64>], stage: ScreeningStage| -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
                    if vecs.is_empty() {
                        return (Vec::new(), Vec::new());
                    }
                    let batch = eval_batched_contractions(vecs, triplet, stage);
                    (0..vecs.len())
                        .into_par_iter()
                        .map(|b| {
                            let mut gp_ao = Matrix2D::zeros(n_ao, n_ao);
                            if !triplet {
                                let j_data = &batch.j_sym[b].data;
                                for idx in 0..nn {
                                    gp_ao.data[idx] += 4.0 * j_data[idx];
                                }
                            }
                            if has_c_hf {
                                let ks_data = &batch.k_sym[b].data;
                                for idx in 0..nn {
                                    gp_ao.data[idx] -= 2.0 * c_hf * ks_data[idx];
                                }
                            }
                            if need_lr_eri {
                                let kls_data = &batch.k_lr_sym[b].data;
                                for idx in 0..nn {
                                    gp_ao.data[idx] -= 2.0 * lr_beta * kls_data[idx];
                                }
                            }
                            if !batch.v_fxc.is_empty() {
                                let fxc_data = &batch.v_fxc[b].data;
                                for idx in 0..nn {
                                    gp_ao.data[idx] += 2.0 * fxc_data[idx];
                                }
                            }
                            if !triplet && !batch.v_ext_singlet.is_empty() {
                                let ext_data = &batch.v_ext_singlet[b].data;
                                for idx in 0..nn {
                                    gp_ao.data[idx] += 4.0 * ext_data[idx];
                                }
                            }
                            let mut apb_u = ao_to_ov(&gp_ao, &c_occ_t, &c_virt);
                            let u = &vecs[b];
                            for idx in 0..n_ov {
                                apb_u[idx] += diag[idx] * u[idx];
                            }

                            let amb_u = if has_exx {
                                let mut gm_ao = Matrix2D::zeros(n_ao, n_ao);
                                if has_c_hf {
                                    let ka_data = &batch.k_anti[b].data;
                                    for idx in 0..nn {
                                        gm_ao.data[idx] -= 2.0 * c_hf * ka_data[idx];
                                    }
                                }
                                if need_lr_eri {
                                    let kla_data = &batch.k_lr_anti[b].data;
                                    for idx in 0..nn {
                                        gm_ao.data[idx] -= 2.0 * lr_beta * kla_data[idx];
                                    }
                                }
                                let mut v = ao_to_ov(&gm_ao, &c_occ_t, &c_virt);
                                for idx in 0..n_ov {
                                    v[idx] += diag[idx] * u[idx];
                                }
                                v
                            } else {
                                diag.iter().zip(u.iter()).map(|(&d, &ui)| d * ui).collect()
                            };

                            (apb_u, amb_u)
                        })
                        .unzip()
                };

            solve_rpa_with_screening(
                &diag,
                opts.n_states,
                opts.max_iter,
                opts.conv_tol,
                opts.force_davidson,
                manifold_enable_coarse,
                apply_apb_amb,
            )?
        };

        let built: Vec<ExcitedState> = modes
            .into_iter()
            .enumerate()
            .map(|(idx, m)| {
                build_excited_state(
                    m,
                    idx + 1,
                    triplet,
                    wfn.total_energy_hartree,
                    n_occ,
                    n_virt,
                    &c_occ,
                    &c_virt_t,
                    &ao_dipoles,
                    &ao_nabla,
                    &ao_ang,
                )
            })
            .collect();

        Ok((built, iters))
    };

    let mut all_states = Vec::new();
    let mut iters_s = 0usize;
    let mut iters_t = 0usize;
    let mut s1_ev: Option<f64> = None;
    let mut t1_ev: Option<f64> = None;

    if need_singlet {
        let (s_states, it) = solve_manifold(false)?;
        iters_s = it;
        if let Some(first) = s_states.first() {
            s1_ev = Some(first.excitation_energy_ev);
        }
        all_states.extend(s_states);
    }
    if need_triplet {
        let (t_states, it) = solve_manifold(true)?;
        iters_t = it;
        if let Some(first) = t_states.first() {
            t1_ev = Some(first.excitation_energy_ev);
        }
        all_states.extend(t_states);
    }

    // Order combined state list by ascending vertical excitation energy
    all_states.sort_by(|a, b| {
        a.excitation_energy_hartree
            .total_cmp(&b.excitation_energy_hartree)
    });
    for (idx, st) in all_states.iter_mut().enumerate() {
        st.state_index = idx + 1;
    }

    let homo_eh = wfn.mo_energies[n_occ - 1];
    let lumo_eh = wfn.mo_energies[n_occ];
    let ks_gap_ev = (lumo_eh - homo_eh) * HARTREE_TO_EV;
    let delta_est_ev = match (s1_ev, t1_ev) {
        (Some(s), Some(t)) => Some(s - t),
        _ => None,
    };

    let (mut gpu_kernel_invocations, mut gpu_fallback_invocations) = direct_opt
        .as_ref()
        .map(|d| d.gpu_telemetry())
        .unwrap_or((0, 0));
    if let Some(ref rij) = rij_opt {
        gpu_kernel_invocations += rij
            .gpu_kernel_invocations
            .load(std::sync::atomic::Ordering::Relaxed)
            .saturating_sub(base_rij_k);
        gpu_fallback_invocations += rij
            .gpu_fallback_invocations
            .load(std::sync::atomic::Ordering::Relaxed)
            .saturating_sub(base_rij_fb);
    }
    if let Some(ref cosx_stages) = cosx_stages_opt {
        let cur_k = cosx_stages.target.gpu_kernel_invocations()
            + cosx_stages
                .coarse
                .as_ref()
                .map_or(0, |c| c.gpu_kernel_invocations());
        let cur_fb = cosx_stages.target.gpu_fallback_invocations()
            + cosx_stages
                .coarse
                .as_ref()
                .map_or(0, |c| c.gpu_fallback_invocations());
        gpu_kernel_invocations += cur_k.saturating_sub(base_cosx_k);
        gpu_fallback_invocations += cur_fb.saturating_sub(base_cosx_fb);
    }
    if let Some(ref fxc) = fxc_opt {
        gpu_kernel_invocations += fxc.gpu_kernel_invocations();
        gpu_fallback_invocations += fxc.gpu_fallback_invocations();
    }
    if opts.scf_options.use_gpu && (need_eri || need_lr_eri) && !use_direct {
        gpu_fallback_invocations += 1;
    }
    if profile_td {
        eprintln!(
            "[tddft_profile] vecs={} rij={:.3}s cosx={:.3}s direct={:.3}s fxc={:.3}s ext={:.3}s",
            prof_vecs.load(std::sync::atomic::Ordering::Relaxed),
            prof_rij_ns.load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9,
            prof_cosx_ns.load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9,
            prof_dir_ns.load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9,
            prof_fxc_ns.load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9,
            prof_ext_ns.load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9,
        );
    }

    Ok(TddftResult {
        ground_energy_hartree: wfn.total_energy_hartree,
        xc_functional: xc_and_grid.map(|(f, _)| f.canonical_name().to_string()),
        tda: opts.tda,
        n_occ,
        n_virt,
        homo_energy_hartree: homo_eh,
        lumo_energy_hartree: lumo_eh,
        ks_gap_ev,
        optical_gap_ev: s1_ev,
        lowest_triplet_ev: t1_ev,
        delta_est_ev,
        davidson_iterations_singlet: iters_s,
        davidson_iterations_triplet: iters_t,
        states: all_states,
        scf_wavefunction: wfn.clone(),
        gpu_kernel_invocations,
        gpu_fallback_invocations,
        td_cosx_grid: td_cosx_grid_used,
        td_fxc_grid: td_fxc_grid_used,
    })
}

/// Generates a Gaussian-broadened UV-Vis molar decadic absorption spectrum $\varepsilon(\lambda)$
/// (`L mol^-1 cm^-1`) over `[min_nm, max_nm]` with `n_points` uniformly spaced wavelengths.
pub fn broaden_uv_vis_spectrum(
    states: &[ExcitedState],
    min_nm: f64,
    max_nm: f64,
    n_points: usize,
    fwhm_ev: f64,
) -> Result<UvVisSpectrum, CalcError> {
    if !min_nm.is_finite() || !max_nm.is_finite() || min_nm <= 0.0 || max_nm <= min_nm {
        return Err(CalcError::InvalidMolecule(format!(
            "Invalid UV-Vis wavelength window [{min_nm}, {max_nm}] nm"
        )));
    }
    if n_points < 2 {
        return Err(CalcError::InvalidMolecule(
            "UV-Vis spectrum requires n_points >= 2".into(),
        ));
    }
    if !fwhm_ev.is_finite() || fwhm_ev <= 0.0 {
        return Err(CalcError::InvalidMolecule(format!(
            "UV-Vis FWHM must be positive and finite, got {fwhm_ev} eV"
        )));
    }

    let fwhm_cm = fwhm_ev * EV_TO_INV_CM;
    let four_ln2 = 4.0 * std::f64::consts::LN_2;
    let inv_fwhm_sq = 1.0 / (fwhm_ev * fwhm_ev);
    let step = (max_nm - min_nm) / ((n_points - 1) as f64);

    let mut wavelengths_nm = Vec::with_capacity(n_points);
    let mut energies_ev = Vec::with_capacity(n_points);
    let mut epsilon = Vec::with_capacity(n_points);

    for k in 0..n_points {
        let lam = min_nm + (k as f64) * step;
        let e_ev = EV_TO_NM / lam;
        let mut eps_val = 0.0f64;
        for st in states {
            if st.oscillator_strength <= 0.0 {
                continue;
            }
            let de = e_ev - st.excitation_energy_ev;
            let gauss = (-four_ln2 * de * de * inv_fwhm_sq).exp();
            eps_val += UV_VIS_GAUSS_PREFACTOR * (st.oscillator_strength / fwhm_cm) * gauss;
        }
        wavelengths_nm.push(lam);
        energies_ev.push(e_ev);
        epsilon.push(eps_val);
    }

    Ok(UvVisSpectrum {
        wavelengths_nm,
        energies_ev,
        epsilon_l_mol_cm: epsilon,
        fwhm_ev,
    })
}

/// Evaluates the closed-shell Singlet (`triplet = false`) or Triplet (`triplet = true`)
/// SCF orbital stability Hessian quadratic form $U^T (A + B) U$ for an OV rotation vector `u_ov`.
pub fn orbital_hessian_apb_quad(
    mol: &Molecule,
    basis: &BasisSet,
    wfn: &ScfWavefunction,
    xc: Option<XcFunctional>,
    grid_level: GridLevel,
    u_ov: &[f64],
    triplet: bool,
) -> Result<f64, CalcError> {
    let (n_alpha, _) = basis.validate_rhf_valence(mol)?;
    let n_occ = n_alpha;
    let n_ao = basis.n_ao;
    let n_mo = wfn.n_mo;
    let n_virt = n_mo - n_occ;
    let n_ov = n_occ * n_virt;
    if u_ov.len() != n_ov {
        return Err(CalcError::InvalidMolecule(format!(
            "Expected OV vector of length {n_ov}, got {}",
            u_ov.len()
        )));
    }

    let mo_stride = wfn.mo_row_stride().ok_or_else(|| {
        CalcError::InvalidMolecule(
            "Orbital Hessian requires a dimensionally consistent SCF wavefunction".into(),
        )
    })?;
    let mut c_occ = Matrix2D::zeros(n_ao, n_occ);
    let mut c_virt = Matrix2D::zeros(n_ao, n_virt);
    for mu in 0..n_ao {
        let row = &wfn.mo_coefficients[mu * mo_stride..mu * mo_stride + n_mo];
        for i in 0..n_occ {
            c_occ.set(mu, i, row[i]);
        }
        for a in 0..n_virt {
            c_virt.set(mu, a, row[n_occ + a]);
        }
    }
    let c_occ_t = transpose(&c_occ);
    let c_virt_t = transpose(&c_virt);

    let (_, d_sym, _) = ov_to_ao_densities(u_ov, &c_occ, &c_virt_t, n_occ, n_virt);
    let c_hf = xc.map_or(1.0, |f| f.exact_exchange_fraction());

    let mut gp_ao = Matrix2D::zeros(n_ao, n_ao);
    if !triplet || c_hf.abs() > 1e-15 {
        let eri = compute_sparse_eri(basis);
        if !triplet {
            let j_mat = contract_j_sym(&eri, &d_sym);
            for idx in 0..(n_ao * n_ao) {
                gp_ao.data[idx] += 4.0 * j_mat.data[idx];
            }
        }
        if c_hf.abs() > 1e-15 {
            let k_sym = contract_k_gen(&eri, &d_sym);
            for idx in 0..(n_ao * n_ao) {
                gp_ao.data[idx] -= 2.0 * c_hf * k_sym.data[idx];
            }
        }
    }

    if let Some(func) = xc {
        let grid = MolecularGrid::build(mol, grid_level);
        let mut p_tot = Matrix2D::zeros(n_ao, n_ao);
        p_tot.data.copy_from_slice(&wfn.density_alpha);
        let fxc = FxcKernel::new(basis, &grid, func, &p_tot);
        let v_fxc = fxc.contract(&d_sym, triplet);
        for idx in 0..(n_ao * n_ao) {
            gp_ao.data[idx] += 2.0 * v_fxc.data[idx];
        }
    }

    let mut apb_u = ao_to_ov(&gp_ao, &c_occ_t, &c_virt);
    for i in 0..n_occ {
        let ei = wfn.mo_energies[i];
        for a in 0..n_virt {
            let idx = i * n_virt + a;
            apb_u[idx] += (wfn.mo_energies[n_occ + a] - ei) * u_ov[idx];
        }
    }

    Ok(u_ov.iter().zip(apb_u.iter()).map(|(x, y)| x * y).sum())
}
