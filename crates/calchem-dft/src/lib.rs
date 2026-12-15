//! `calchem-dft`: Pure Rust Kohn-Sham Density Functional Theory Engine.
//!
//! Provides:
//! - Exact octahedral Lebedev-Laikov spherical quadrature (`lebedev`)
//! - Multicenter Becke ($k=3$) + Murray-Handy-Laming radial molecular grids & weight gradients (`grid`)
//! - Shell-screened AO value, gradient, and Hessian evaluation on DFT grids (`ao_grid`)
//! - Spin-polarized LDA, GGA, and Hybrid XC functionals (`SVWN5`, `BLYP`, `PBE`, `B3LYP`, `B3LYP5`, `PBE0`) (`xc`)
//! - Parallel Kohn-Sham XC matrix assembly ($E_{\text{xc}}, V^{\text{xc}}$) and exact analytical nuclear gradients (`vxc`)

pub mod ao_grid;
pub mod d3;
pub mod d4;
pub mod fxc;
pub mod gcp;
pub mod grid;
pub mod lebedev;
pub mod mgga;
pub mod vxc;
pub mod xc;
pub mod xc_ad;

pub use d3::{
    covalent_radius_bohr, vdw_radius_bohr, wb97xd_chg_d2_energy_and_gradient, D3Model,
    DampingScheme,
};
pub use d4::{D4Breakdown, D4Damping, D4Model};
pub use fxc::{FxcKernel, UksFxcKernel};
pub use gcp::{GcpMethod, GcpModel};
pub use grid::{GridLevel, GridPoint, MolecularGrid};
pub use mgga::{
    eval_mgga_rks_derivs1, eval_xc_rks_mgga_derivs3, eval_xc_uks_mgga_derivs2, Jet3D3, Jet7D2,
    XcRksMggaDerivs3, XcUksMggaDerivs2,
};
pub use vxc::{
    evaluate_vxc_rks, evaluate_vxc_uks, xc_nuclear_gradient, xc_nuclear_gradient_with_gpu,
    RksVxcEngine, UksVxcEngine,
};
pub use xc::{eval_xc_spin, eval_xc_spin_mgga, XcFunctional, XcPointOut};
pub use xc_ad::{
    eval_gxc_matrix_rks, eval_xc_rks_derivs3, eval_xc_spin_hd3, eval_xc_spin_mgga_hd3,
    eval_xc_uks_derivs2, tddft_xc_nuclear_gradient, HyperDual3, Jet2D3, Jet5D2, XcRksDerivs3,
    XcUksDerivs2,
};

use calchem_model::{Atom, CalcError};
use serde::{Deserialize, Serialize};

/// Unified empirical dispersion model (`D3(0)/D3(BJ)/wB97X-D` or `DFT-D4`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum DispersionModel {
    D3(D3Model),
    D4(D4Model),
}

impl DispersionModel {
    pub fn from_scheme(scheme: &str, functional: &str) -> Result<Self, CalcError> {
        let norm = scheme
            .trim()
            .to_ascii_lowercase()
            .replace(['-', '_', '(', ')'], "");
        match norm.as_str() {
            "d4" | "dftd4" | "bjeeqatm" | "d4bj" => {
                Ok(Self::D4(D4Model::from_scheme(scheme, functional)?))
            }
            _ => Ok(Self::D3(D3Model::from_scheme(scheme, functional)?)),
        }
    }

    pub fn energy(&self, atoms: &[Atom], charge: f64) -> Result<f64, CalcError> {
        match self {
            Self::D3(m) => m.energy(atoms),
            Self::D4(m) => m.energy(atoms, charge),
        }
    }

    pub fn energy_and_gradient(
        &self,
        atoms: &[Atom],
        charge: f64,
        compute_gradient: bool,
    ) -> Result<(f64, Vec<[f64; 3]>), CalcError> {
        match self {
            Self::D3(m) => m.energy_and_gradient(atoms, compute_gradient),
            Self::D4(m) => m.energy_and_gradient(atoms, charge, compute_gradient),
        }
    }

    pub fn add_gradient(
        &self,
        atoms: &[Atom],
        charge: f64,
        gradient: &mut [[f64; 3]],
    ) -> Result<f64, CalcError> {
        match self {
            Self::D3(m) => m.add_gradient(atoms, gradient),
            Self::D4(m) => m.add_gradient(atoms, charge, gradient),
        }
    }
}

/// Separate empirical energy contributions (Hartree).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct EmpiricalBreakdown {
    pub dispersion_energy: f64,
    pub gcp_energy: f64,
}

impl EmpiricalBreakdown {
    pub fn total(&self) -> f64 {
        self.dispersion_energy + self.gcp_energy
    }
}

/// Combined post-SCF empirical atom-pairwise corrections (dispersion + optional gCP).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct EmpiricalCorrection {
    pub dispersion: Option<DispersionModel>,
    pub gcp: Option<GcpModel>,
}

impl From<&D3Model> for EmpiricalCorrection {
    fn from(d3: &D3Model) -> Self {
        Self {
            dispersion: Some(DispersionModel::D3(d3.clone())),
            gcp: None,
        }
    }
}

impl EmpiricalCorrection {
    pub fn from_options(
        scheme: Option<&str>,
        functional: &str,
        is_r2scan3c: bool,
    ) -> Result<Self, CalcError> {
        if is_r2scan3c {
            return Ok(Self {
                dispersion: Some(DispersionModel::D4(D4Model::from_functional("r2scan-3c")?)),
                gcp: Some(GcpModel::r2scan3c()),
            });
        }
        let dispersion = scheme
            .map(|s| DispersionModel::from_scheme(s, functional))
            .transpose()?;
        Ok(Self {
            dispersion,
            gcp: None,
        })
    }

    pub fn is_active(&self) -> bool {
        self.dispersion.is_some() || self.gcp.is_some()
    }

    pub fn breakdown(&self, atoms: &[Atom], charge: f64) -> Result<EmpiricalBreakdown, CalcError> {
        let dispersion_energy = self
            .dispersion
            .as_ref()
            .map(|d| d.energy(atoms, charge))
            .transpose()?
            .unwrap_or(0.0);
        let gcp_energy = self
            .gcp
            .as_ref()
            .map(|g| g.energy(atoms))
            .transpose()?
            .unwrap_or(0.0);
        Ok(EmpiricalBreakdown {
            dispersion_energy,
            gcp_energy,
        })
    }

    pub fn energy(&self, atoms: &[Atom], charge: f64) -> Result<f64, CalcError> {
        Ok(self.breakdown(atoms, charge)?.total())
    }

    pub fn energy_and_gradient(
        &self,
        atoms: &[Atom],
        charge: f64,
        compute_gradient: bool,
    ) -> Result<(f64, Vec<[f64; 3]>), CalcError> {
        let mut total_e = 0.0;
        let mut total_g = if compute_gradient {
            vec![[0.0; 3]; atoms.len()]
        } else {
            Vec::new()
        };
        if let Some(d) = &self.dispersion {
            let (e_d, g_d) = d.energy_and_gradient(atoms, charge, compute_gradient)?;
            total_e += e_d;
            if compute_gradient {
                for (dst, src) in total_g.iter_mut().zip(g_d) {
                    dst[0] += src[0];
                    dst[1] += src[1];
                    dst[2] += src[2];
                }
            }
        }
        if let Some(g) = &self.gcp {
            let (e_g, g_g) = g.energy_and_gradient(atoms, compute_gradient)?;
            total_e += e_g;
            if compute_gradient {
                for (dst, src) in total_g.iter_mut().zip(g_g) {
                    dst[0] += src[0];
                    dst[1] += src[1];
                    dst[2] += src[2];
                }
            }
        }
        Ok((total_e, total_g))
    }

    pub fn add_gradient(
        &self,
        atoms: &[Atom],
        charge: f64,
        gradient: &mut [[f64; 3]],
    ) -> Result<f64, CalcError> {
        let mut total_e = 0.0;
        if let Some(d) = &self.dispersion {
            total_e += d.add_gradient(atoms, charge, gradient)?;
        }
        if let Some(g) = &self.gcp {
            total_e += g.add_gradient(atoms, gradient)?;
        }
        Ok(total_e)
    }
}

#[cfg(test)]
pub(crate) static GPU_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
