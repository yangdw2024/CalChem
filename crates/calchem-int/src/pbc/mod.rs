//! Native Gaussian periodic boundary conditions (`PBC`): lattice sums, Ewald/Madelung
//! summation, and Range-Separated Gaussian Density Fitting (`RSGDF` / `GDF`).

pub mod ewald;
pub mod lattice;
pub mod one_electron;
pub mod rsgdf;

pub use ewald::{compute_ewald_nuclear_energy, compute_madelung_constant, default_ewald_eta, erfc_approx};
pub use lattice::{
    build_g_vectors, build_lattice_vectors, build_lattice_vectors_extended, estimate_rcut,
};
pub use one_electron::{
    assemble_vnuc_lr_k, aux_shell_ft_into, bloch_sum, boys_sr_batch, compute_vnuc_sr_realspace,
    md_e_1d, md_ft_1d, shell_pair_ft_into, PbcOneElectronData,
};
pub use rsgdf::{auto_rsgdf_omega, eval_md_r_table, RsgdfEngine};
