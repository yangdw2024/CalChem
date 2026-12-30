//! Exact 3D Ewald summation for periodic nuclear-nuclear repulsion energy and
//! Born–von Karman supercell Madelung constant (`exxdiv = "ewald"`).

use crate::boys::erf_approx;
use crate::pbc::lattice::{build_g_vectors, build_lattice_vectors, max_atom_span_bohr};
use calchem_model::PeriodicCell;
use std::f64::consts::PI;

#[inline]
pub fn erfc_approx(x: f64) -> f64 {
    1.0 - erf_approx(x)
}

/// Computes the optimal Ewald splitting parameter `ew_eta` (Bohr^-1) balancing real-space
/// and reciprocal-space convergence costs for unit-cell volume `vol` and atom count `n_atoms`.
#[inline]
pub fn default_ewald_eta(vol_bohr3: f64, n_atoms: usize) -> f64 {
    let n = (n_atoms.max(1)) as f64;
    (PI.sqrt() * n.powf(1.0 / 6.0) / vol_bohr3.cbrt()).clamp(0.1, 2.0)
}

/// Exact 3D Ewald nuclear-nuclear repulsion energy (Hartree) including the uniform
/// neutralizing background `G = 0` term matching PySCF `cell.ewald()`.
pub fn compute_ewald_nuclear_energy(cell: &PeriodicCell) -> f64 {
    let atoms = &cell.molecule.atoms;
    if atoms.is_empty() {
        return 0.0;
    }
    let vol = cell.volume_bohr3;
    let eta = default_ewald_eta(vol, atoms.len());
    let prec = 1e-12_f64;
    let log_inv_prec = (-prec.ln()).sqrt();
    let rcut = (log_inv_prec / eta).max(8.0);
    let gcut = (2.0 * eta * log_inv_prec).max(2.0);

    let span = max_atom_span_bohr(cell);
    let ls = build_lattice_vectors(cell, rcut + span);
    let (g_vecs, g_sq) = build_g_vectors(cell, gcut);

    // Real-space erfc sum
    let mut e_real = 0.0f64;
    let na = atoms.len();
    for i in 0..na {
        let zi = atoms[i].z as f64;
        let ri = atoms[i].position_bohr;
        for j in i..na {
            let zj = atoms[j].z as f64;
            let rj = atoms[j].position_bohr;
            let weight = if i == j { 0.5 } else { 1.0 };
            let mut sum_t = 0.0f64;
            for (t_idx, t) in ls.iter().enumerate() {
                if i == j && t_idx == 0 {
                    continue;
                }
                let dx = ri[0] - rj[0] - t[0];
                let dy = ri[1] - rj[1] - t[1];
                let dz = ri[2] - rj[2] - t[2];
                let r = (dx * dx + dy * dy + dz * dz).sqrt();
                if r < 1e-12 {
                    continue;
                }
                let arg = eta * r;
                if arg < 6.0 {
                    sum_t += erfc_approx(arg) / r;
                }
            }
            e_real += weight * zi * zj * sum_t;
        }
    }

    // Reciprocal-space sum (skip G=0 at index 0)
    let inv_4eta2 = 1.0 / (4.0 * eta * eta);
    let four_pi_over_2vol = 2.0 * PI / vol;
    let mut e_recip = 0.0f64;
    for (g_idx, g) in g_vecs.iter().enumerate().skip(1) {
        let g2 = g_sq[g_idx];
        let coeff = (four_pi_over_2vol / g2) * (-g2 * inv_4eta2).exp();
        let mut s_re = 0.0f64;
        let mut s_im = 0.0f64;
        for a in atoms {
            let z = a.z as f64;
            let r = a.position_bohr;
            let phase = g[0] * r[0] + g[1] * r[1] + g[2] * r[2];
            s_re += z * phase.cos();
            s_im += z * phase.sin();
        }
        e_recip += coeff * (s_re * s_re + s_im * s_im);
    }

    // Self-interaction and neutralizing G=0 background terms
    let sum_z2: f64 = atoms.iter().map(|a| (a.z as f64).powi(2)).sum();
    let sum_z: f64 = atoms.iter().map(|a| a.z as f64).sum();
    let e_self = -(eta / PI.sqrt()) * sum_z2;
    let e_bg = -(PI / (2.0 * vol * eta * eta)) * sum_z * sum_z;

    e_real + e_recip + e_self + e_bg
}

/// Computes the exact Born–von Karman supercell Madelung constant `xi_sc` (Bohr^-1)
/// matching PySCF `tools.pbc.madelung(cell, kpts)` for `exxdiv = "ewald"`.
///
/// For a simple cubic cell of side `L` at Gamma (`kmesh = [1, 1, 1]`),
/// `xi_sc = 2.83729747948549 / L`.
pub fn compute_madelung_constant(cell: &PeriodicCell, kmesh: [usize; 3]) -> f64 {
    let sc_a = [
        [
            cell.a_vecs[0][0] * (kmesh[0] as f64),
            cell.a_vecs[0][1] * (kmesh[0] as f64),
            cell.a_vecs[0][2] * (kmesh[0] as f64),
        ],
        [
            cell.a_vecs[1][0] * (kmesh[1] as f64),
            cell.a_vecs[1][1] * (kmesh[1] as f64),
            cell.a_vecs[1][2] * (kmesh[1] as f64),
        ],
        [
            cell.a_vecs[2][0] * (kmesh[2] as f64),
            cell.a_vecs[2][1] * (kmesh[2] as f64),
            cell.a_vecs[2][2] * (kmesh[2] as f64),
        ],
    ];
    let dummy_atom = cell.molecule.atoms[0].clone();
    let Ok(sc_cell) = PeriodicCell::new(vec![dummy_atom], sc_a, 0, 1) else {
        return 0.0;
    };
    let vol_sc = sc_cell.volume_bohr3;
    let eta = (PI.sqrt() / vol_sc.cbrt()).clamp(0.05, 1.5);
    let log_inv_prec = (-1e-12_f64.ln()).sqrt();
    let rcut = (log_inv_prec / eta).max(8.0);
    let gcut = (2.0 * eta * log_inv_prec).max(2.0);

    let ls = build_lattice_vectors(&sc_cell, rcut);
    let (_, g_sq) = build_g_vectors(&sc_cell, gcut);

    let mut real_sum = 0.0f64;
    for t in ls.iter().skip(1) {
        let r = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
        if r > 1e-12 {
            let arg = eta * r;
            if arg < 6.0 {
                real_sum += erfc_approx(arg) / r;
            }
        }
    }

    let inv_4eta2 = 1.0 / (4.0 * eta * eta);
    let four_pi_over_vol = 4.0 * PI / vol_sc;
    let mut recip_sum = 0.0f64;
    for &g2 in g_sq.iter().skip(1) {
        recip_sum += (four_pi_over_vol / g2) * (-g2 * inv_4eta2).exp();
    }

    let self_term = -2.0 * eta / PI.sqrt();
    let bg_term = -PI / (vol_sc * eta * eta);
    -(real_sum + recip_sum + self_term + bg_term)
}

#[cfg(test)]
mod tests {
    use super::*;
    use calchem_model::{Atom, Molecule};

    #[test]
    fn test_simple_cubic_madelung_constant() {
        let l = 10.0;
        let lat = [[l, 0.0, 0.0], [0.0, l, 0.0], [0.0, 0.0, l]];
        let mol = Molecule::new(vec![Atom::from_bohr("H", [0.0, 0.0, 0.0]).unwrap()], 0, 1);
        let cell = PeriodicCell::new(mol.atoms, lat, 0, 1).unwrap();
        let xi = compute_madelung_constant(&cell, [1, 1, 1]);
        let expected = 2.837_297_479_485_49 / l;
        assert!(
            (xi - expected).abs() < 1e-9,
            "SC Madelung xi={xi:.12} expected={expected:.12}"
        );
    }

    #[test]
    fn test_naphthalene_cif_ewald_diag() {
        let cif_txt = "\
data_naphthalene
_symmetry_space_group_name_H-M 'P 21/a'
_cell_length_a    8.235(5)
_cell_length_b    6.003(4)
_cell_length_c    8.658(5)
_cell_angle_alpha 90
_cell_angle_beta  122.92(3)
_cell_angle_gamma 90
loop_
_symmetry_equiv_pos_as_xyz
 'x, y, z'
 '-x, -y, -z'
 '1/2-x, 1/2+y, -z'
 '1/2+x, 1/2-y, z'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
C1 C  0.0819(2)  0.0176(3)  0.3264(2)
C2 C  0.1125(2)  0.1597(3)  0.2206(2)
C3 C  0.0472(2)  0.1023(2)  0.0369(2)
C4 C  0.0752(2)  0.2470(3) -0.0760(2)
C5 C  0.0124(2)  0.1890(3) -0.2528(2)
H1 H  0.1257(15) 0.0568(20) 0.4535(15)
H2 H  0.1782(15) 0.3037(20) 0.2684(15)
H4 H  0.1404(15) 0.3910(20) -0.0252(15)
H5 H  0.0332(15) 0.2896(20) -0.3268(15)
";
        let cif = calchem_model::parse_cif(cif_txt).unwrap();
        let cell = cif.to_periodic_cell(0, 1).unwrap();
        let e = compute_ewald_nuclear_energy(&cell);
        assert_eq!(atoms_count(&cell), 36);
        assert!(
            (e - (-88.663_912_810_9)).abs() < 1e-8,
            "Naphthalene Ewald E={e:.10} expected=-88.6639128109"
        );
    }

    fn atoms_count(cell: &PeriodicCell) -> usize {
        cell.molecule.atoms.len()
    }

    #[test]
    fn test_ewald_nuclear_rocksalt_check() {
        // Simple cubic lattice of unit charges: E_ewald = -0.5 * 2.83729747948549 / L
        let l = 8.0;
        let lat = [[l, 0.0, 0.0], [0.0, l, 0.0], [0.0, 0.0, l]];
        let mol = Molecule::new(vec![Atom::from_bohr("H", [0.0, 0.0, 0.0]).unwrap()], 0, 1);
        let cell = PeriodicCell::new(mol.atoms, lat, 0, 1).unwrap();
        let e_ew = compute_ewald_nuclear_energy(&cell);
        let expected = -0.5 * 2.837_297_479_485_49 / l;
        assert!(
            (e_ew - expected).abs() < 1e-9,
            "SC Ewald E={e_ew:.12} expected={expected:.12}"
        );
    }
}
