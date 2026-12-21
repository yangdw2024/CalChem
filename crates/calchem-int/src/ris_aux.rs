//! Minimal s-type auxiliary basis generator and compact 3-center RI builder
//! for `TDDFT-ris` / `TDA-ris` (Zhou et al., *J. Chem. Theory Comput.* 2023, 19, 1445;
//! GPU4PySCF 2025-2026 fast excited-state response).
//!
//! Each atom receives 1..=3 normalized s-type Gaussian auxiliary functions whose
//! exponents scale inversely with the square of the atomic radius:
//! `alpha_k = theta_k / R_A^2` (with `R_A` in Bohr).

use calchem_basis::{BasisSet, ShellType};
use calchem_model::{CalcError, Molecule};
use calchem_tensor::gemm_nn_into;
use rayon::prelude::*;

use crate::density_fitting::{
    compute_2center_coulomb_metric, shell_3center_block_into, AuxiliaryBasisSet, AuxiliaryShell,
};
use crate::screening::shell_pair_bounds;

/// Default universal exponent scaling parameter `theta` for `TDDFT-ris`.
pub const RIS_DEFAULT_THETA: f64 = 0.2;

/// Default number of s-type fitting functions per atom for minimal `TDDFT-ris`.
pub const RIS_DEFAULT_N_S: usize = 1;

/// Configuration for building a minimal s-type `TDDFT-ris` auxiliary basis.
#[derive(Debug, Clone, Copy)]
pub struct RisAuxParams {
    /// Universal exponent scaling factor `theta` in `alpha = theta / R_A^2`.
    pub theta: f64,
    /// Number of s-type Gaussian functions per atom (`1..=3`).
    pub n_s: usize,
    /// Optional eigenvalue threshold for symmetric inverse-sqrt Coulomb metric.
    pub eig_thresh: f64,
}

impl Default for RisAuxParams {
    fn default() -> Self {
        Self {
            theta: RIS_DEFAULT_THETA,
            n_s: RIS_DEFAULT_N_S,
            eig_thresh: 1e-10,
        }
    }
}

/// Empirical/covalent atomic radii in Bohr (Pyykko-Atsumi / Zhou et al. `tddft-ris` convention).
pub fn ris_atomic_radius_bohr(z: u8) -> f64 {
    const ANG_TO_BOHR: f64 = 1.889_726_124_625_770_2;
    let r_ang = match z {
        1 => 0.31,  // H
        2 => 0.28,  // He
        3 => 1.28,  // Li
        4 => 0.96,  // Be
        5 => 0.84,  // B
        6 => 0.76,  // C
        7 => 0.71,  // N
        8 => 0.66,  // O
        9 => 0.57,  // F
        10 => 0.58, // Ne
        11 => 1.66, // Na
        12 => 1.41, // Mg
        13 => 1.21, // Al
        14 => 1.11, // Si
        15 => 1.07, // P
        16 => 1.05, // S
        17 => 1.02, // Cl
        18 => 1.06, // Ar
        19 => 2.03, // K
        20 => 1.76, // Ca
        21 => 1.70, // Sc
        22 => 1.60, // Ti
        23 => 1.53, // V
        24 => 1.39, // Cr
        25 => 1.39, // Mn
        26 => 1.32, // Fe
        27 => 1.26, // Co
        28 => 1.24, // Ni
        29 => 1.32, // Cu
        30 => 1.22, // Zn
        31 => 1.22, // Ga
        32 => 1.20, // Ge
        33 => 1.19, // As
        34 => 1.20, // Se
        35 => 1.20, // Br
        36 => 1.16, // Kr
        37 => 2.20, // Rb
        38 => 1.95, // Sr
        42 => 1.54, // Mo
        44 => 1.46, // Ru
        45 => 1.42, // Rh
        46 => 1.39, // Pd
        47 => 1.45, // Ag
        48 => 1.44, // Cd
        49 => 1.42, // In
        50 => 1.39, // Sn
        51 => 1.39, // Sb
        52 => 1.38, // Te
        53 => 1.39, // I
        54 => 1.40, // Xe
        78 => 1.36, // Pt
        79 => 1.36, // Au
        80 => 1.32, // Hg
        82 => 1.46, // Pb
        83 => 1.48, // Bi
        _ => 1.50,
    };
    r_ang * ANG_TO_BOHR
}

/// Builds the minimal s-type `AuxiliaryBasisSet` for `TDDFT-ris` / `TDA-ris`.
pub fn build_ris_auxiliary_basis(mol: &Molecule, params: RisAuxParams) -> AuxiliaryBasisSet {
    let n_s = params.n_s.clamp(1, 3);
    let scales: &[f64] = match n_s {
        1 => &[1.0],
        2 => &[0.55, 2.2],
        _ => &[0.35, 1.0, 2.8],
    };
    let theta = if params.theta.is_finite() && params.theta > 0.0 {
        params.theta
    } else {
        RIS_DEFAULT_THETA
    };

    let mut shells = Vec::with_capacity(mol.atoms.len() * n_s);
    let mut ao_offset = 0usize;
    for (atom_idx, atom) in mol.atoms.iter().enumerate() {
        let r_bohr = ris_atomic_radius_bohr(atom.z);
        let base_alpha = (theta / (r_bohr * r_bohr)).max(1e-4);
        for &sc in scales {
            let alpha = base_alpha * sc;
            shells.push(AuxiliaryShell {
                center: atom.position_bohr,
                atom_index: atom_idx,
                shell_type: ShellType::S,
                exponents: vec![alpha],
                coeffs: vec![1.0],
                ao_offset,
            });
            ao_offset += 1;
        }
    }

    AuxiliaryBasisSet {
        name: format!("ris-s{n_s}-theta{theta:.2}"),
        shells,
        n_aux: ao_offset,
    }
}

/// Builds the inverse square root of the s-type Coulomb metric `V^{-1/2}`
/// of shape `(n_aux_eff, n_aux)` in row-major order.
pub fn build_ris_metric_inv_sqrt(
    aux: &AuxiliaryBasisSet,
    eig_thresh: f64,
) -> Result<(Vec<f64>, usize), CalcError> {
    let n_aux = aux.n_aux;
    if n_aux == 0 {
        return Err(CalcError::LinearAlgebra(
            "TDDFT-ris auxiliary basis is empty".into(),
        ));
    }
    let v_mat = compute_2center_coulomb_metric(aux);
    let eig = calchem_tensor::eigh_symmetric(&v_mat)?;
    let mut kept = Vec::with_capacity(n_aux);
    for (k, &ev) in eig.eigenvalues.iter().enumerate() {
        if ev > eig_thresh {
            kept.push((k, 1.0 / ev.sqrt()));
        }
    }
    let n_eff = kept.len();
    if n_eff == 0 {
        return Err(CalcError::LinearAlgebra(
            "TDDFT-ris auxiliary Coulomb metric has no positive eigenvalues".into(),
        ));
    }
    let mut m = vec![0.0f64; n_eff * n_aux];
    for (r, &(k, inv_s)) in kept.iter().enumerate() {
        for c in 0..n_aux {
            m[r * n_aux + c] = inv_s * eig.eigenvectors.get(c, k);
        }
    }
    Ok((m, n_eff))
}

/// Computes the metric-free 3-center MO tensor `T[A][p][q] = sum_{mu,nu} (A | mu nu) C_{mu,p} C_{nu,q}`
/// stored in row-major order of shape `(n_aux, n_p * n_q)`.
///
/// Only shell pairs with Schwarz bound `>= screen_tol` are evaluated.
pub fn compute_ris_3center_mo_raw(
    primary: &BasisSet,
    aux: &AuxiliaryBasisSet,
    c_left: &[f64],  // (n_ao, n_p) row-major
    n_p: usize,
    c_right: &[f64], // (n_ao, n_q) row-major
    n_q: usize,
    screen_tol: f64,
) -> Vec<f64> {
    let n_ao = primary.n_ao;
    let n_aux = aux.n_aux;
    let n_sh = primary.shells.len();
    let bounds = shell_pair_bounds(primary);
    let mut pairs = Vec::with_capacity(n_sh * (n_sh + 1) / 2);
    for i in 0..n_sh {
        for j in 0..=i {
            if bounds[i * n_sh + j] >= screen_tol {
                pairs.push((i, j));
            }
        }
    }

    let n_pq = n_p * n_q;
    let mut out = vec![0.0f64; n_aux * n_pq];
    out.par_chunks_mut(n_pq)
        .enumerate()
        .for_each(|(p_idx, dst)| {
            let p_sh = &aux.shells[p_idx];
            let mut half = vec![0.0f64; n_p * n_ao];
            let mut blk3c = Vec::new();
            for &(si, sj) in &pairs {
                let sh_i = &primary.shells[si];
                let sh_j = &primary.shells[sj];
                let ni = sh_i.n_functions();
                let nj = sh_j.n_functions();
                let oi = sh_i.ao_offset;
                let oj = sh_j.ao_offset;
                shell_3center_block_into(p_sh, sh_i, sh_j, &mut blk3c);

                let sym = si != sj;
                for ii in 0..ni {
                    let mu = oi + ii;
                    let c_mu = &c_left[mu * n_p..(mu + 1) * n_p];
                    for jj in 0..nj {
                        let nu = oj + jj;
                        let val = blk3c[ii * nj + jj];
                        if val.abs() < 1e-13 {
                            continue;
                        }
                        for p in 0..n_p {
                            half[p * n_ao + nu] += val * c_mu[p];
                        }
                    }
                }
                if sym {
                    for jj in 0..nj {
                        let nu = oj + jj;
                        let c_nu = &c_left[nu * n_p..(nu + 1) * n_p];
                        for ii in 0..ni {
                            let mu = oi + ii;
                            let val = blk3c[ii * nj + jj];
                            if val.abs() < 1e-13 {
                                continue;
                            }
                            for p in 0..n_p {
                                half[p * n_ao + mu] += val * c_nu[p];
                            }
                        }
                    }
                }
            }
            gemm_nn_into(n_p, n_q, n_ao, &half, c_right, dst);
        });

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use calchem_model::Atom;

    #[test]
    fn test_ris_aux_basis_counts_and_spd_metric() {
        let mol = Molecule::new(
            vec![
                Atom::from_bohr("O", [0.0, 0.0, 0.0]).expect("O"),
                Atom::from_bohr("H", [0.0, 1.43, 1.11]).expect("H"),
                Atom::from_bohr("H", [0.0, -1.43, 1.11]).expect("H"),
            ],
            0,
            1,
        );
        for n_s in [1usize, 2, 3] {
            let aux = build_ris_auxiliary_basis(
                &mol,
                RisAuxParams {
                    theta: 0.2,
                    n_s,
                    eig_thresh: 1e-10,
                },
            );
            assert_eq!(aux.n_aux, 3 * n_s);
            let (m, n_eff) = build_ris_metric_inv_sqrt(&aux, 1e-10).expect("metric inv sqrt");
            assert_eq!(n_eff, aux.n_aux);
            assert_eq!(m.len(), n_eff * aux.n_aux);
            assert!(m.iter().all(|v| v.is_finite()));
        }
    }
}
