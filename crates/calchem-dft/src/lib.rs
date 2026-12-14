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
pub mod fxc;
pub mod grid;
pub mod lebedev;
pub mod vxc;
pub mod xc;
pub mod xc_ad;

pub use d3::{
    covalent_radius_bohr, vdw_radius_bohr, wb97xd_chg_d2_energy_and_gradient, D3Model,
    DampingScheme,
};
pub use fxc::{FxcKernel, UksFxcKernel};
pub use grid::{GridLevel, GridPoint, MolecularGrid};
pub use vxc::{
    evaluate_vxc_rks, evaluate_vxc_uks, xc_nuclear_gradient, xc_nuclear_gradient_with_gpu,
    RksVxcEngine, UksVxcEngine,
};
pub use xc::{eval_xc_spin, XcFunctional, XcPointOut};
pub use xc_ad::{
    eval_gxc_matrix_rks, eval_xc_rks_derivs3, eval_xc_spin_hd3, eval_xc_uks_derivs2,
    tddft_xc_nuclear_gradient, HyperDual3, Jet2D3, Jet5D2, XcRksDerivs3, XcUksDerivs2,
};

#[cfg(test)]
pub(crate) static GPU_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
