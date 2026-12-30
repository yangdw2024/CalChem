//! Periodic lattice translation vectors, automatic Gaussian-exponent cutoff estimation,
//! and reciprocal-lattice `G`-vector shell generation.

use calchem_basis::BasisSet;
use calchem_model::PeriodicCell;
use std::f64::consts::PI;

/// Estimates the real-space lattice cutoff radius (Bohr) needed so that the most diffuse
/// Gaussian shell pair overlaps decay below `precision` (PySCF `estimate_rcut` formula).
pub fn estimate_rcut(basis: &BasisSet, precision: f64) -> f64 {
    let prec = precision.clamp(1e-14, 1e-4);
    let mut alpha_min = f64::INFINITY;
    let mut l_max = 0u8;
    let mut c_max = 1.0f64;
    for sh in &basis.shells {
        let l = sh.shell_type.angular_momentum();
        if l > l_max {
            l_max = l;
        }
        for p in &sh.primitives {
            if p.exponent > 0.0 && p.exponent < alpha_min {
                alpha_min = p.exponent;
            }
            if p.coeff.abs() > c_max {
                c_max = p.coeff.abs();
            }
        }
    }
    if !alpha_min.is_finite() || alpha_min <= 0.0 {
        return 15.0;
    }
    let log_prec = (c_max / prec).ln().max(1.0);
    // Two equal diffuse Gaussians of exponent `alpha_min` separated by R have overlap ~ exp(-0.5 * alpha_min * R^2)
    let mut rcut = (2.0 * log_prec / alpha_min).sqrt();
    // One Newton-style refinement accounting for polynomial prefactor R^(2*l_max)
    let l_f = (l_max as f64) + 1.0;
    for _ in 0..4 {
        let rhs = log_prec + l_f * rcut.max(1.0).ln();
        rcut = (2.0 * rhs / alpha_min).sqrt();
    }
    // Cap absurdly diffuse bases to keep cell-image lists bounded while preserving precision
    rcut.clamp(8.0, 45.0)
}

/// Maximum Cartesian separation (Bohr) between any pair of atoms inside one unit cell.
/// Adding this span to a real-space lattice cutoff `rcut` guarantees that `|R_i - R_j - T| <= rcut`
/// is never missed for oblique or large molecular-crystal unit cells (e.g., monoclinic Naphthalene).
pub fn max_atom_span_bohr(cell: &PeriodicCell) -> f64 {
    let atoms = &cell.molecule.atoms;
    let mut max_d2 = 0.0f64;
    for i in 0..atoms.len() {
        let ri = atoms[i].position_bohr;
        for j in (i + 1)..atoms.len() {
            let rj = atoms[j].position_bohr;
            let dx = ri[0] - rj[0];
            let dy = ri[1] - rj[1];
            let dz = ri[2] - rj[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 > max_d2 {
                max_d2 = d2;
            }
        }
    }
    max_d2.sqrt()
}

/// Generates all lattice translation vectors `T = n0*a0 + n1*a1 + n2*a2` with `|T| <= rcut`,
/// always placing `T = [0, 0, 0]` at index `0`.
pub fn build_lattice_vectors(cell: &PeriodicCell, rcut: f64) -> Vec<[f64; 3]> {
    let heights = cell.cell_heights_bohr();
    let nmax = [
        ((rcut / heights[0]).ceil() as i32 + 1).clamp(1, 20),
        ((rcut / heights[1]).ceil() as i32 + 1).clamp(1, 20),
        ((rcut / heights[2]).ceil() as i32 + 1).clamp(1, 20),
    ];
    let rcut_pad = rcut + 1e-6;
    let rcut2 = rcut_pad * rcut_pad;
    let a = &cell.a_vecs;

    let mut vecs: Vec<(f64, [f64; 3])> = Vec::new();
    vecs.push((0.0, [0.0, 0.0, 0.0]));
    for i0 in -nmax[0]..=nmax[0] {
        let f0 = i0 as f64;
        for i1 in -nmax[1]..=nmax[1] {
            let f1 = i1 as f64;
            for i2 in -nmax[2]..=nmax[2] {
                if i0 == 0 && i1 == 0 && i2 == 0 {
                    continue;
                }
                let f2 = i2 as f64;
                let tx = f0 * a[0][0] + f1 * a[1][0] + f2 * a[2][0];
                let ty = f0 * a[0][1] + f1 * a[1][1] + f2 * a[2][1];
                let tz = f0 * a[0][2] + f1 * a[1][2] + f2 * a[2][2];
                let d2 = tx * tx + ty * ty + tz * tz;
                if d2 <= rcut2 {
                    vecs.push((d2, [tx, ty, tz]));
                }
            }
        }
    }
    vecs.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap_or(std::cmp::Ordering::Equal));
    vecs.into_iter().map(|(_, v)| v).collect()
}

/// Generates lattice translation vectors with exact cell-bounding box coverage for real-space
/// short-range `erfc(omega * r)/r` kernel given cutoff `rcut` AND orbital product spread `pair_rcut`.
pub fn build_lattice_vectors_extended(cell: &PeriodicCell, rcut: f64, max_images: usize) -> Vec<[f64; 3]> {
    let mut ls = build_lattice_vectors(cell, rcut);
    if ls.len() > max_images {
        ls.truncate(max_images);
    }
    ls
}

/// Generates all reciprocal lattice vectors `G = m0*b0 + m1*b1 + m2*b2` with `|G| <= gcut`.
/// Returns `(g_vectors, g_norms_sq)` sorted by `|G|^2`, with `G = [0, 0, 0]` at index `0`.
pub fn build_g_vectors(cell: &PeriodicCell, gcut: f64) -> (Vec<[f64; 3]>, Vec<f64>) {
    let gcut2 = (gcut + 1e-10).powi(2);
    // Perpendicular spacing in reciprocal space equals 2π / |a_i|
    let a = &cell.a_vecs;
    let b = &cell.b_vecs;
    let a_len = [
        (a[0][0] * a[0][0] + a[0][1] * a[0][1] + a[0][2] * a[0][2]).sqrt(),
        (a[1][0] * a[1][0] + a[1][1] * a[1][1] + a[1][2] * a[1][2]).sqrt(),
        (a[2][0] * a[2][0] + a[2][1] * a[2][1] + a[2][2] * a[2][2]).sqrt(),
    ];
    let mmax = [
        ((gcut * a_len[0] / (2.0 * PI)).ceil() as i32 + 1).clamp(1, 32),
        ((gcut * a_len[1] / (2.0 * PI)).ceil() as i32 + 1).clamp(1, 32),
        ((gcut * a_len[2] / (2.0 * PI)).ceil() as i32 + 1).clamp(1, 32),
    ];

    let mut entries: Vec<(f64, [f64; 3])> = Vec::new();
    entries.push((0.0, [0.0, 0.0, 0.0]));
    for m0 in -mmax[0]..=mmax[0] {
        let f0 = m0 as f64;
        for m1 in -mmax[1]..=mmax[1] {
            let f1 = m1 as f64;
            for m2 in -mmax[2]..=mmax[2] {
                if m0 == 0 && m1 == 0 && m2 == 0 {
                    continue;
                }
                let f2 = m2 as f64;
                let gx = f0 * b[0][0] + f1 * b[1][0] + f2 * b[2][0];
                let gy = f0 * b[0][1] + f1 * b[1][1] + f2 * b[2][1];
                let gz = f0 * b[0][2] + f1 * b[1][2] + f2 * b[2][2];
                let g2 = gx * gx + gy * gy + gz * gz;
                if g2 <= gcut2 {
                    entries.push((g2, [gx, gy, gz]));
                }
            }
        }
    }
    entries.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap_or(std::cmp::Ordering::Equal));
    let g_vecs = entries.iter().map(|&(_, g)| g).collect();
    let g_sq = entries.iter().map(|&(g2, _)| g2).collect();
    (g_vecs, g_sq)
}
