//! Native Gaussian periodic boundary conditions (`PBC`) solver:
//! complex Hermitian `KRHF` / `KRKS` SCF, periodic Becke-grid DFT (`SVWN5`, `PBE`, `r2SCAN`,
//! `B3LYP`, `PBE0`, `HSE06`), band-structure interpolation, and DOS / PDOS.

pub mod band_dos;
pub mod solver;
pub mod vxc;

pub use band_dos::{compute_band_structure, compute_dos};
pub use solver::{pbc_gpu_cmatmul, run_pbc_scf};
pub use vxc::{eval_pbc_vxc_rks, PbcGridDensityCache};

use calchem_dft::{GridLevel, XcFunctional};
use calchem_model::ScfDiagnostics;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Electronic smearing scheme for Brillouin-zone occupation near the Fermi level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum SmearingMode {
    #[default]
    None,
    Gaussian,
    FermiDirac,
}

impl SmearingMode {
    pub fn from_name(name: &str) -> Result<Self, calchem_model::CalcError> {
        match name.trim().to_ascii_lowercase().replace(['-', '_'], "").as_str() {
            "none" | "off" | "fixed" => Ok(Self::None),
            "gaussian" | "gauss" => Ok(Self::Gaussian),
            "fermidirac" | "fermi" | "fd" => Ok(Self::FermiDirac),
            other => Err(calchem_model::CalcError::InvalidMolecule(format!(
                "Unknown --smearing mode '{other}'; expected none, gaussian, or fermi-dirac"
            ))),
        }
    }
}

/// Options controlling periodic `KRHF` / `KRKS` SCF, band structure, and DOS calculations.
#[derive(Debug, Clone)]
pub struct PbcOptions {
    pub kmesh: [usize; 3],
    pub gamma_centered: bool,
    pub trs_reduce: bool,
    pub xc: Option<XcFunctional>,
    pub grid_level: GridLevel,
    pub smearing_mode: SmearingMode,
    pub smearing_ev: f64,
    pub band_path: Option<String>,
    pub band_npts: usize,
    pub compute_dos: bool,
    pub dos_sigma_ev: f64,
    pub dos_npts: usize,
    pub rsgdf_omega: Option<f64>,
    pub ewald_exxdiv: bool,
    pub max_iter: usize,
    pub conv_energy: f64,
    pub conv_density: f64,
    pub diis_max_vecs: usize,
    pub damping: f64,
    pub use_gpu: bool,
    pub spherical: bool,
    pub lindep_thresh: f64,
}

impl Default for PbcOptions {
    fn default() -> Self {
        Self {
            kmesh: [1, 1, 1],
            gamma_centered: true,
            trs_reduce: false,
            xc: Some(XcFunctional::Pbe),
            grid_level: GridLevel::Medium,
            smearing_mode: SmearingMode::None,
            smearing_ev: 0.0,
            band_path: None,
            band_npts: 15,
            compute_dos: false,
            dos_sigma_ev: 0.15,
            dos_npts: 400,
            rsgdf_omega: None,
            ewald_exxdiv: true,
            max_iter: 100,
            conv_energy: 1e-8,
            conv_density: 1e-7,
            diis_max_vecs: 6,
            damping: 0.0,
            use_gpu: false,
            spherical: false,
            lindep_thresh: 1e-7,
        }
    }
}

/// Converged eigenvalues and occupations at one k-point of the SCF mesh.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PbcKpointData {
    pub frac: [f64; 3],
    pub weight: f64,
    pub energies_hartree: Vec<f64>,
    pub occupations: Vec<f64>,
}

/// Band-structure point label for JSON/CSV export.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BandLabelOut {
    pub label: String,
    pub frac: [f64; 3],
    pub index: usize,
    pub dist_bohr_inv: f64,
}

/// Electronic band structure along a high-symmetry Brillouin-zone path.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BandStructureResult {
    pub path_str: String,
    pub distances_bohr_inv: Vec<f64>,
    pub kpoints_frac: Vec<[f64; 3]>,
    pub labels: Vec<BandLabelOut>,
    /// Eigenvalues in eV relative to vacuum/cell reference (`[n_k][n_mo]`).
    pub bands_ev: Vec<Vec<f64>>,
    pub fermi_ev: f64,
    pub vbm_ev: f64,
    pub cbm_ev: f64,
    pub vbm_k_frac: [f64; 3],
    pub cbm_k_frac: [f64; 3],
    pub direct_gap_ev: f64,
    pub indirect_gap_ev: f64,
    pub valence_bandwidth_ev: f64,
    pub conduction_bandwidth_ev: f64,
}

/// Gaussian-broadened total DOS and atom/angular-momentum projected PDOS.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DosResult {
    pub energies_ev: Vec<f64>,
    pub total_dos: Vec<f64>,
    pub pdos_by_element: BTreeMap<String, Vec<f64>>,
    pub pdos_by_l: BTreeMap<String, Vec<f64>>,
    pub fermi_ev: f64,
    pub sigma_ev: f64,
}

/// Full output of a periodic `KRHF` / `KRKS` calculation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PbcResult {
    pub converged: bool,
    pub iterations: usize,
    pub total_energy_hartree: f64,
    pub energy_per_atom_hartree: f64,
    pub electronic_energy_hartree: f64,
    pub ewald_nuclear_hartree: f64,
    pub madelung_xi: f64,
    pub nelectron: usize,
    pub n_electrons_integrated: Option<f64>,
    pub fermi_energy_hartree: f64,
    pub fermi_energy_ev: f64,
    pub vbm_ev: Option<f64>,
    pub cbm_ev: Option<f64>,
    pub direct_gap_ev: Option<f64>,
    pub indirect_gap_ev: Option<f64>,
    pub n_ao: usize,
    pub n_aux: usize,
    pub kmesh: [usize; 3],
    pub n_kpts_full: usize,
    pub n_kpts_irred: usize,
    pub method_label: String,
    pub rsgdf_omega: f64,
    pub ewald_exxdiv: bool,
    pub kpoint_data: Vec<PbcKpointData>,
    pub band_structure: Option<BandStructureResult>,
    pub dos: Option<DosResult>,
    pub diagnostics: ScfDiagnostics,
}
