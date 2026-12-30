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
pub mod pbc_grid;
pub mod vxc;
pub mod xc;
pub mod xc_ad;
pub mod xc_hess;
pub mod xc_hess_uks;

pub use d3::{
    covalent_radius_bohr, vdw_radius_bohr, wb97xd_chg_d2_energy_and_gradient,
    wb97xd_chg_d2_hessian, D3Model, DampingScheme,
};
pub use d4::{D4Breakdown, D4Damping, D4Model};
pub use fxc::{FxcKernel, UksFxcKernel};
pub use gcp::{GcpMethod, GcpModel};
pub use grid::{GridLevel, GridPoint, MolecularGrid};
pub use mgga::{
    eval_mgga_rks_derivs1, eval_xc_rks_mgga_derivs2, eval_xc_rks_mgga_derivs3,
    eval_xc_uks_mgga_derivs2, Jet3D2, Jet3D3, Jet7D2, XcRksMggaDerivs3, XcUksMggaDerivs2,
};
pub use pbc_grid::{build_pbc_grid, eval_pbc_ao_at_point};
pub use vxc::{
    evaluate_vxc_rks, evaluate_vxc_uks, xc_nuclear_gradient, xc_nuclear_gradient_with_gpu,
    RksVxcEngine, UksVxcEngine,
};
pub use xc::{eval_xc_spin, eval_xc_spin_mgga, XcFunctional, XcPointOut};
pub use xc_ad::{
    eval_gxc_matrix_rks, eval_gxc_matrix_spin, eval_xc_rks_derivs3, eval_xc_spin_hd3,
    eval_xc_spin_mgga_hd3, eval_xc_uks_derivs2, tddft_xc_nuclear_gradient,
    tddft_xc_nuclear_gradient_spin, HyperDual3, Jet2D3, Jet5D2, XcRksDerivs3, XcUksDerivs2,
};
pub use xc_hess::{
    xc_skeleton_fock_and_hessian, xc_skeleton_fock_and_hessian_accum_with_gpu,
    xc_skeleton_fock_and_hessian_with_gpu,
};
pub use xc_hess_uks::xc_skeleton_fock_and_hessian_uks;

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

    /// Nuclear Hessian (Eh/Bohr^2) of D3/D4/gCP empirical corrections via central finite difference
    /// of the analytical nuclear gradient (`h = 1e-5` Bohr; < 1e-10 Eh/Bohr^2 accuracy).
    pub fn hessian(&self, atoms: &[Atom], charge: f64) -> Result<calchem_tensor::Matrix2D, CalcError> {
        let n = atoms.len();
        let dim = 3 * n;
        let mut hess = calchem_tensor::Matrix2D::zeros(dim, dim);
        if n == 0 || !self.is_active() {
            return Ok(hess);
        }
        let h = 1e-5;
        let inv_2h = 0.5 / h;
        let mut displaced = atoms.to_vec();
        for a in 0..n {
            for q in 0..3 {
                let col = a * 3 + q;
                let orig = displaced[a].position_bohr[q];
                displaced[a].position_bohr[q] = orig + h;
                let (_, gp) = self.energy_and_gradient(&displaced, charge, true)?;
                displaced[a].position_bohr[q] = orig - h;
                let (_, gm) = self.energy_and_gradient(&displaced, charge, true)?;
                displaced[a].position_bohr[q] = orig;
                for b in 0..n {
                    for p in 0..3 {
                        let row = b * 3 + p;
                        hess.set(row, col, (gp[b][p] - gm[b][p]) * inv_2h);
                    }
                }
            }
        }
        for i in 0..dim {
            for j in (i + 1)..dim {
                let v = 0.5 * (hess.get(i, j) + hess.get(j, i));
                hess.set(i, j, v);
                hess.set(j, i, v);
            }
        }
        Ok(hess)
    }
}

#[cfg(test)]
pub(crate) static GPU_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
mod empirical_hessian_tests {
    use super::*;

    #[test]
    fn d3_d4_gcp_wb97xd2_hessians_match_fd() {
        let mol = calchem_model::Molecule::new(
            vec![
                Atom::from_angstrom("O", [0.0, 0.0, 0.1173]).unwrap(),
                Atom::from_angstrom("H", [0.0, 0.7572, -0.4692]).unwrap(),
                Atom::from_angstrom("H", [0.0, -0.7572, -0.4692]).unwrap(),
            ],
            0,
            1,
        );
        let emp = EmpiricalCorrection::from_options(None, "r2SCAN-3c", true).unwrap();
        let h_emp = emp.hessian(&mol.atoms, 0.0).unwrap();
        let h_wb = wb97xd_chg_d2_hessian(&mol.atoms).unwrap();

        let h = 1e-4;
        for col in 0..9 {
            let a = col / 3;
            let q = col % 3;
            let mut mp = mol.atoms.clone();
            let mut mm = mol.atoms.clone();
            mp[a].position_bohr[q] += h;
            mm[a].position_bohr[q] -= h;
            let (_, gp) = emp.energy_and_gradient(&mp, 0.0, true).unwrap();
            let (_, gm) = emp.energy_and_gradient(&mm, 0.0, true).unwrap();
            let (_, wgp) = wb97xd_chg_d2_energy_and_gradient(&mp).unwrap();
            let (_, wgm) = wb97xd_chg_d2_energy_and_gradient(&mm).unwrap();
            for row in 0..9 {
                let b = row / 3;
                let p = row % 3;
                let fd_e = (gp[b][p] - gm[b][p]) / (2.0 * h);
                let fd_w = (wgp[b][p] - wgm[b][p]) / (2.0 * h);
                assert!((h_emp.get(row, col) - fd_e).abs() < 1e-9);
                assert!((h_wb.get(row, col) - fd_w).abs() < 1e-9);
            }
        }
    }
}
