//! Multicenter molecular DFT quadrature grid:
//! - Murray-Handy-Laming Euler-Maclaurin radial quadrature ($q = 2$)
//! - Radial-shell pruned Lebedev-Laikov spherical quadrature
//! - Becke (1988) $k = 3$ fuzzy-Voronoi atomic partitioning with Bragg-Slater heteronuclear adjustment
//! - Exact analytical nuclear derivatives $\frac{dw_g}{d\mathbf{R}_A}$ of Becke quadrature weights

use calchem_model::{Molecule, ANGSTROM_TO_BOHR};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::lebedev::LebedevDegree;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum GridLevel {
    Coarse,
    #[default]
    Medium,
    Fine,
    UltraFine,
}

impl GridLevel {
    pub fn from_name(name: &str) -> Self {
        match name.trim().to_ascii_lowercase().as_str() {
            "coarse" | "small" | "1" => Self::Coarse,
            "fine" | "3" => Self::Fine,
            "ultrafine" | "ultra_fine" | "4" => Self::UltraFine,
            _ => Self::Medium,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct GridPoint {
    pub coords: [f64; 3],
    /// Total quadrature weight `raw_weight * becke_weight`.
    pub weight: f64,
    /// Single-center radial * spherical weight (`w_rad * w_ang`) before Becke partitioning.
    pub raw_weight: f64,
    /// Index of the parent nucleus $H(g)$ with which `coords = R_H + u_g` co-moves.
    pub host_atom: usize,
}

#[derive(Debug, Clone)]
pub struct MolecularGrid {
    pub points: Vec<GridPoint>,
    pub level: GridLevel,
    /// When `Some((mol, radial_min))` and `points.is_empty()`, grid points are generated
    /// on-the-fly in small atomic radial-shell batches with zero full-grid RAM residency.
    pub streaming: Option<(Molecule, usize)>,
}

/// Number of radial shells grouped into a single streaming batch (~800–1600 points per batch).
pub const STREAMING_RADIAL_BATCH_SHELLS: usize = 8;

/// Bragg-Slater empirical atomic radii in Angstrom for `Z = 1..=86`
/// (Becke, *J. Chem. Phys.* **88**, 2547, 1988, Appendix; `H` = 0.35 Å).
pub fn bragg_slater_radius_bohr(z: u8) -> f64 {
    let ang = match z {
        1 => 0.35,
        2 => 0.35,
        3 => 1.45,
        4 => 1.05,
        5 => 0.85,
        6 => 0.70,
        7 => 0.65,
        8 => 0.60,
        9 => 0.50,
        10 => 0.45,
        11 => 1.80,
        12 => 1.50,
        13 => 1.25,
        14 => 1.10,
        15 => 1.00,
        16 => 1.00,
        17 => 1.00,
        18 => 1.00,
        19 => 2.20,
        20 => 1.80,
        21..=30 => 1.40,
        31 => 1.30,
        32 => 1.25,
        33 => 1.15,
        34 => 1.15,
        35 => 1.15, // Br
        36 => 1.10,
        37 => 2.35,
        38 => 2.00,
        39..=48 => 1.55,
        49 => 1.55,
        50 => 1.45,
        51 => 1.45,
        52 => 1.40,
        53 => 1.40, // I
        54 => 1.35,
        55 => 2.60,
        56 => 2.15,
        _ => 1.75,
    };
    ang * ANGSTROM_TO_BOHR
}

/// Becke heteronuclear boundary shift parameter $a_{CD} \in [-0.5, 0.5]$.
#[inline]
pub fn becke_asymmetry_param(z_c: u8, z_d: u8) -> f64 {
    if z_c == z_d {
        return 0.0;
    }
    let rc = bragg_slater_radius_bohr(z_c);
    let rd = bragg_slater_radius_bohr(z_d);
    let chi = rc / rd;
    let u = (chi - 1.0) / (chi + 1.0);
    let a = u / (u * u - 1.0);
    a.clamp(-0.5, 0.5)
}

/// Stratmann-Scuseria-Frisch (SSF, 1996) compact-support cutoff parameter $a = 0.64$.
const SSF_A: f64 = 0.64;

/// Evaluates SSF (1996) step function $s(\mu) = \frac{1}{2}(1 - g(\mu/a))$ and derivative $s'(\mu)$.
#[inline]
fn becke_step_and_deriv(mu: f64) -> (f64, f64) {
    if mu <= -SSF_A {
        return (1.0, 0.0);
    }
    if mu >= SSF_A {
        return (0.0, 0.0);
    }
    let x = mu / SSF_A;
    let x2 = x * x;
    let g = (1.0 / 16.0) * x * (35.0 + x2 * (-35.0 + x2 * (21.0 - 5.0 * x2)));
    let omx2 = 1.0 - x2;
    let dg_dx = (35.0 / 16.0) * omx2 * omx2 * omx2;
    (0.5 * (1.0 - g), -0.5 * dg_dx / SSF_A)
}

fn radial_shell_count(z: u8, level: GridLevel) -> usize {
    match level {
        GridLevel::Coarse => {
            if z <= 2 {
                25
            } else if z <= 18 {
                35
            } else {
                45
            }
        }
        GridLevel::Medium => {
            if z <= 2 {
                35
            } else if z <= 18 {
                50
            } else {
                65
            }
        }
        GridLevel::Fine => {
            if z <= 2 {
                55
            } else if z <= 18 {
                75
            } else {
                90
            }
        }
        GridLevel::UltraFine => {
            if z <= 18 {
                99
            } else {
                115
            }
        }
    }
}

/// SG-1 / SG-3 / Treutler-style radial-region angular pruning based on `r / R_BS`.
fn pruned_angular_degree(r_bohr: f64, r_bs: f64, level: GridLevel) -> LebedevDegree {
    let ratio = r_bohr / r_bs.max(0.3);
    match level {
        GridLevel::Coarse => {
            if ratio < 0.25 {
                LebedevDegree::N26
            } else if ratio < 0.75 {
                LebedevDegree::N50
            } else if ratio < 4.5 {
                LebedevDegree::N110
            } else {
                LebedevDegree::N50
            }
        }
        GridLevel::Medium => {
            if ratio < 0.20 {
                LebedevDegree::N26
            } else if ratio < 0.55 {
                LebedevDegree::N50
            } else if ratio < 1.10 {
                LebedevDegree::N110
            } else if ratio < 4.50 {
                LebedevDegree::N194
            } else {
                LebedevDegree::N110
            }
        }
        GridLevel::Fine => {
            if ratio < 0.18 {
                LebedevDegree::N50
            } else if ratio < 0.50 {
                LebedevDegree::N110
            } else if ratio < 0.95 {
                LebedevDegree::N194
            } else if ratio < 5.00 {
                LebedevDegree::N302
            } else {
                LebedevDegree::N194
            }
        }
        // Pruned (99, 590) SG-3/UltraFine-class angular rule matching Gaussian 16 UltraFine density.
        GridLevel::UltraFine => {
            if ratio < 0.15 {
                LebedevDegree::N50
            } else if ratio < 0.45 {
                LebedevDegree::N110
            } else if ratio < 0.85 {
                LebedevDegree::N194
            } else if ratio < 1.35 {
                LebedevDegree::N302
            } else if ratio < 5.50 {
                LebedevDegree::N590
            } else {
                LebedevDegree::N302
            }
        }
    }
}

/// Computes normalized Becke cell weight $B_H(\mathbf{r})$ for host atom `host` at point `r`.
pub fn becke_partition_weight(mol: &Molecule, host: usize, r: [f64; 3]) -> f64 {
    let n_atoms = mol.atoms.len();
    if n_atoms <= 1 {
        return 1.0;
    }

    let mut dist_r = vec![0.0f64; n_atoms];
    for (c, atom) in mol.atoms.iter().enumerate() {
        let dx = r[0] - atom.position_bohr[0];
        let dy = r[1] - atom.position_bohr[1];
        let dz = r[2] - atom.position_bohr[2];
        dist_r[c] = (dx * dx + dy * dy + dz * dz).sqrt();
    }

    let mut cell_p = vec![1.0f64; n_atoms];
    for c in 0..n_atoms {
        for d in (c + 1)..n_atoms {
            let ac = mol.atoms[c].position_bohr;
            let ad = mol.atoms[d].position_bohr;
            let r_cd =
                ((ac[0] - ad[0]).powi(2) + (ac[1] - ad[1]).powi(2) + (ac[2] - ad[2]).powi(2))
                    .sqrt();
            if r_cd < 1e-14 {
                continue;
            }
            let mu = ((dist_r[c] - dist_r[d]) / r_cd).clamp(-1.0, 1.0);
            let a_cd = becke_asymmetry_param(mol.atoms[c].z, mol.atoms[d].z);
            let nu_cd = mu + a_cd * (1.0 - mu * mu);
            let (s_cd, _) = becke_step_and_deriv(nu_cd);
            // Note: nu_dc = -mu + (-a_cd)*(1 - mu^2) = -nu_cd => s(nu_dc) = 1 - s(nu_cd)!
            let s_dc = 1.0 - s_cd;
            cell_p[c] *= s_cd;
            cell_p[d] *= s_dc;
        }
    }

    let sum_p: f64 = cell_p.iter().sum();
    if sum_p <= 1e-30 {
        0.0
    } else {
        cell_p[host] / sum_p
    }
}

/// Precomputed pairwise inverse distances and Becke asymmetry factors for a molecule.
struct BeckeAtomTable {
    n_atoms: usize,
    coords: Vec<[f64; 3]>,
    inv_rij: Vec<f64>,
    a_ij: Vec<f64>,
}

struct BeckeScratch {
    dist_r: Vec<f64>,
    s_hb: Vec<f64>,
    active: Vec<usize>,
}

impl BeckeScratch {
    fn new(n_atoms: usize) -> Self {
        Self {
            dist_r: vec![0.0; n_atoms],
            s_hb: vec![0.0; n_atoms],
            active: Vec::with_capacity(n_atoms),
        }
    }
}

impl BeckeAtomTable {
    fn new(mol: &Molecule) -> Self {
        let n = mol.atoms.len();
        let coords: Vec<[f64; 3]> = mol.atoms.iter().map(|a| a.position_bohr).collect();
        let mut inv_rij = vec![0.0; n * n];
        let mut a_ij = vec![0.0; n * n];
        for i in 0..n {
            for j in (i + 1)..n {
                let dx = coords[i][0] - coords[j][0];
                let dy = coords[i][1] - coords[j][1];
                let dz = coords[i][2] - coords[j][2];
                let rij = (dx * dx + dy * dy + dz * dz).sqrt();
                let inv = if rij >= 1e-14 { 1.0 / rij } else { 0.0 };
                let a = becke_asymmetry_param(mol.atoms[i].z, mol.atoms[j].z);
                inv_rij[i * n + j] = inv;
                inv_rij[j * n + i] = inv;
                a_ij[i * n + j] = a;
                a_ij[j * n + i] = -a;
            }
        }
        Self {
            n_atoms: n,
            coords,
            inv_rij,
            a_ij,
        }
    }
}

#[inline(always)]
fn becke_step_fast(mu: f64) -> f64 {
    if mu <= -SSF_A {
        return 1.0;
    }
    if mu >= SSF_A {
        return 0.0;
    }
    let x = mu / SSF_A;
    let x2 = x * x;
    let g = (1.0 / 16.0) * x * (35.0 + x2 * (-35.0 + x2 * (21.0 - 5.0 * x2)));
    0.5 * (1.0 - g)
}

/// Screened zero-allocation Becke partition weight for grid point `r` centered on `host`.
///
/// Pass 1 evaluates `host` against all atoms with early exit when `P_host < 1e-20`, recording
/// atoms with `1 - s(nu_{host,b}) > 1e-17`. Pass 2 evaluates only those active atoms.
fn becke_partition_weight_fast(
    table: &BeckeAtomTable,
    scratch: &mut BeckeScratch,
    host: usize,
    r: [f64; 3],
) -> f64 {
    let n = table.n_atoms;
    if n <= 1 {
        return 1.0;
    }

    for (a, c) in table.coords.iter().enumerate() {
        let dx = r[0] - c[0];
        let dy = r[1] - c[1];
        let dz = r[2] - c[2];
        scratch.dist_r[a] = (dx * dx + dy * dy + dz * dz).sqrt();
    }

    let r_host = scratch.dist_r[host];
    let row_host = host * n;
    let mut p_host = 1.0_f64;
    scratch.active.clear();

    for b in 0..n {
        if b == host {
            continue;
        }
        let inv_r = table.inv_rij[row_host + b];
        if inv_r == 0.0 {
            continue;
        }
        let mu = ((r_host - scratch.dist_r[b]) * inv_r).clamp(-1.0, 1.0);
        let a_hb = table.a_ij[row_host + b];
        let nu = mu + a_hb * (1.0 - mu * mu);
        let s_hb = becke_step_fast(nu);
        p_host *= s_hb;
        if p_host < 1e-20 {
            return 0.0;
        }
        scratch.s_hb[b] = s_hb;
        if 1.0 - s_hb > 1e-17 {
            scratch.active.push(b);
        }
    }

    if scratch.active.is_empty() {
        return 1.0;
    }

    let mut sum_p = p_host;
    for &a in &scratch.active {
        let r_a = scratch.dist_r[a];
        let row_a = a * n;
        let mut p_a = 1.0 - scratch.s_hb[a];
        if p_a < 1e-20 {
            continue;
        }
        for b in 0..n {
            if b == host || b == a {
                continue;
            }
            let inv_r = table.inv_rij[row_a + b];
            if inv_r == 0.0 {
                continue;
            }
            let mu = ((r_a - scratch.dist_r[b]) * inv_r).clamp(-1.0, 1.0);
            let a_ab = table.a_ij[row_a + b];
            let nu = mu + a_ab * (1.0 - mu * mu);
            p_a *= becke_step_fast(nu);
            if p_a < 1e-20 {
                break;
            }
        }
        sum_p += p_a;
    }

    if sum_p <= 0.0 {
        0.0
    } else {
        p_host / sum_p
    }
}

#[derive(Default)]
struct BeckeGradScratch {
    vec_ra: Vec<[f64; 3]>,
    dist_r: Vec<f64>,
    s_mat: Vec<f64>,
    ds_dmu: Vec<f64>,
    cell_p: Vec<f64>,
}

thread_local! {
    static BECKE_GRAD_SCRATCH: std::cell::RefCell<BeckeGradScratch> =
        std::cell::RefCell::new(BeckeGradScratch::default());
}

/// Computes the exact total nuclear gradient $\frac{d w_g}{d \mathbf{R}_A}$ (`A = 0..n_atoms`)
/// of a grid point $\mathbf{r}_g = \mathbf{R}_H + \mathbf{u}_g$ co-moving with `host` ($H$).
pub fn becke_weight_nuclear_gradient(
    mol: &Molecule,
    host: usize,
    r: [f64; 3],
    raw_weight: f64,
    out_grad: &mut [[f64; 3]],
    f_xc_val: f64,
) {
    let n_atoms = mol.atoms.len();
    if n_atoms <= 1 || f_xc_val.abs() < 1e-18 || raw_weight == 0.0 {
        return;
    }

    BECKE_GRAD_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        if sc.vec_ra.len() < n_atoms {
            sc.vec_ra.resize(n_atoms, [0.0; 3]);
            sc.dist_r.resize(n_atoms, 0.0);
            sc.cell_p.resize(n_atoms, 1.0);
        }
        let nn = n_atoms * n_atoms;
        if sc.s_mat.len() < nn {
            sc.s_mat.resize(nn, 1.0);
            sc.ds_dmu.resize(nn, 0.0);
        }

        let BeckeGradScratch {
            ref mut vec_ra,
            ref mut dist_r,
            ref mut s_mat,
            ref mut ds_dmu,
            ref mut cell_p,
        } = *sc;

        for (c, atom) in mol.atoms.iter().enumerate() {
            let dx = r[0] - atom.position_bohr[0];
            let dy = r[1] - atom.position_bohr[1];
            let dz = r[2] - atom.position_bohr[2];
            vec_ra[c] = [dx, dy, dz];
            dist_r[c] = (dx * dx + dy * dy + dz * dz).sqrt();
        }

        // Fast SSF compact-support early exit:
        let r_host = dist_r[host];
        let pos_host = mol.atoms[host].position_bohr;
        let mut any_boundary = false;
        for b in 0..n_atoms {
            if b == host {
                continue;
            }
            let pb = mol.atoms[b].position_bohr;
            let r_hb = ((pos_host[0] - pb[0]).powi(2)
                + (pos_host[1] - pb[1]).powi(2)
                + (pos_host[2] - pb[2]).powi(2))
            .sqrt();
            if r_hb < 1e-14 {
                continue;
            }
            let mu = ((r_host - dist_r[b]) / r_hb).clamp(-1.0, 1.0);
            let a_hb = becke_asymmetry_param(mol.atoms[host].z, mol.atoms[b].z);
            let nu = mu + a_hb * (1.0 - mu * mu);
            if nu >= SSF_A {
                return;
            }
            if nu > -SSF_A {
                any_boundary = true;
            }
        }
        if !any_boundary {
            return;
        }

        s_mat[..nn].fill(1.0);
        ds_dmu[..nn].fill(0.0);
        cell_p[..n_atoms].fill(1.0);

        for c in 0..n_atoms {
            for d in (c + 1)..n_atoms {
                let ac = mol.atoms[c].position_bohr;
                let ad = mol.atoms[d].position_bohr;
                let r_cd = ((ac[0] - ad[0]).powi(2)
                    + (ac[1] - ad[1]).powi(2)
                    + (ac[2] - ad[2]).powi(2))
                .sqrt();
                if r_cd < 1e-14 {
                    continue;
                }
                let mu = ((dist_r[c] - dist_r[d]) / r_cd).clamp(-1.0, 1.0);
                let a_cd = becke_asymmetry_param(mol.atoms[c].z, mol.atoms[d].z);
                let nu_cd = mu + a_cd * (1.0 - mu * mu);
                let (s_cd, ds_dnu) = becke_step_and_deriv(nu_cd);
                let s_dc = 1.0 - s_cd;
                let deriv_mu_cd = ds_dnu * (1.0 - 2.0 * a_cd * mu);

                s_mat[c * n_atoms + d] = s_cd;
                s_mat[d * n_atoms + c] = s_dc;
                ds_dmu[c * n_atoms + d] = deriv_mu_cd;
                ds_dmu[d * n_atoms + c] = deriv_mu_cd;

                cell_p[c] *= s_cd;
                cell_p[d] *= s_dc;
            }
        }

        let z_sum: f64 = cell_p[..n_atoms].iter().sum();
        if z_sum <= 1e-30 {
            return;
        }
        let w_norm = cell_p[host] / z_sum;
        let pref = raw_weight * f_xc_val / z_sum;

        let mut host_accum = [0.0f64; 3];

        for a in 0..n_atoms {
            if a == host {
                continue;
            }
            let ra = dist_r[a];
            if ra < 1e-14 {
                continue;
            }
            let pos_a = mol.atoms[a].position_bohr;
            let dr_a = [-vec_ra[a][0] / ra, -vec_ra[a][1] / ra, -vec_ra[a][2] / ra];

            let prod_except = |c: usize, skip: usize| -> f64 {
                let s_val = s_mat[c * n_atoms + skip];
                if s_val > 1e-12 {
                    cell_p[c] / s_val
                } else {
                    let mut p = 1.0;
                    for d in 0..n_atoms {
                        if d != c && d != skip {
                            p *= s_mat[c * n_atoms + d];
                        }
                    }
                    p
                }
            };

            let mut dp_host = [0.0f64; 3];
            let mut dz_sum = [0.0f64; 3];

            for b in 0..n_atoms {
                if b == a {
                    continue;
                }
                let slope = ds_dmu[a * n_atoms + b];
                if slope.abs() < 1e-30 {
                    continue;
                }
                let pos_b = mol.atoms[b].position_bohr;
                let rab_vec = [
                    pos_a[0] - pos_b[0],
                    pos_a[1] - pos_b[1],
                    pos_a[2] - pos_b[2],
                ];
                let rab = (rab_vec[0] * rab_vec[0]
                    + rab_vec[1] * rab_vec[1]
                    + rab_vec[2] * rab_vec[2])
                    .sqrt();
                if rab < 1e-14 {
                    continue;
                }
                let mu_ab = ((ra - dist_r[b]) / rab).clamp(-1.0, 1.0);
                let inv_rab = 1.0 / rab;
                let dmu_ab = [
                    (dr_a[0] - mu_ab * rab_vec[0] * inv_rab) * inv_rab,
                    (dr_a[1] - mu_ab * rab_vec[1] * inv_rab) * inv_rab,
                    (dr_a[2] - mu_ab * rab_vec[2] * inv_rab) * inv_rab,
                ];

                let p_a_no_b = prod_except(a, b);
                let p_b_no_a = prod_except(b, a);

                for q in 0..3 {
                    let ds_ab = slope * dmu_ab[q];
                    let dpa_term = p_a_no_b * ds_ab;
                    let dpb_term = -p_b_no_a * ds_ab;
                    dz_sum[q] += dpa_term + dpb_term;
                    if b == host {
                        dp_host[q] += dpb_term;
                    }
                }
            }

            for q in 0..3 {
                let dw_f = pref * (dp_host[q] - w_norm * dz_sum[q]);
                out_grad[a][q] += dw_f;
                host_accum[q] -= dw_f;
            }
        }

        for q in 0..3 {
            out_grad[host][q] += host_accum[q];
        }
    });
}

impl MolecularGrid {
    fn should_stream(mol: &Molecule, level: GridLevel, radial_min: usize) -> bool {
        let force_stream = std::env::var("CALCHEM_STREAM_GRID")
            .ok()
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        if force_stream || mol.atoms.len() >= 600 {
            return true;
        }
        let est_raw_pts: usize = mol
            .atoms
            .iter()
            .map(|a| radial_shell_count(a.z, level).max(radial_min).saturating_mul(320))
            .fold(0usize, usize::saturating_add);
        if level == GridLevel::UltraFine && est_raw_pts > 2_000_000 {
            return true;
        }
        if std::env::var("CALCHEM_MAX_MEMORY_BYTES")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&m| m > 0)
            .is_some_and(|max_mem| est_raw_pts.saturating_mul(160) > max_mem / 2)
        {
            return true;
        }
        false
    }

    pub fn build(mol: &Molecule, level: GridLevel) -> Self {
        if Self::should_stream(mol, level, 0) {
            Self::build_streaming_with_radial_min(mol, level, 0)
        } else {
            Self::build_with_radial_min(mol, level, 0)
        }
    }

    /// Resolve diffuse Gaussian tails from the basis exponents, not element radii.
    pub fn build_for_basis(
        mol: &Molecule,
        basis: &calchem_basis::BasisSet,
        level: GridLevel,
    ) -> Self {
        let radial_min = Self::radial_min_for_basis(basis);
        if Self::should_stream(mol, level, radial_min) {
            Self::build_streaming_with_radial_min(mol, level, radial_min)
        } else {
            Self::build_with_radial_min(mol, level, radial_min)
        }
    }

    /// Constructs a zero-full-grid-residency streaming [`MolecularGrid`] (`points.is_empty()`).
    pub fn build_streaming(mol: &Molecule, level: GridLevel) -> Self {
        Self::build_streaming_with_radial_min(mol, level, 0)
    }

    /// Constructs a zero-full-grid-residency streaming [`MolecularGrid`] for `basis` (`points.is_empty()`).
    pub fn build_streaming_for_basis(
        mol: &Molecule,
        basis: &calchem_basis::BasisSet,
        level: GridLevel,
    ) -> Self {
        Self::build_streaming_with_radial_min(mol, level, Self::radial_min_for_basis(basis))
    }

    pub fn radial_min_for_basis(basis: &calchem_basis::BasisSet) -> usize {
        let alpha = basis
            .shells
            .iter()
            .flat_map(|s| &s.primitives)
            .map(|p| p.exponent)
            .fold(f64::INFINITY, f64::min);
        let extra = if alpha < 1e-3 {
            (180.0 * (1e-4 / alpha.max(1e-12)).powf(0.25)).ceil() as usize
        } else {
            0
        };
        extra.min(4096)
    }

    pub fn build_streaming_with_radial_min(
        mol: &Molecule,
        level: GridLevel,
        radial_min: usize,
    ) -> Self {
        Self {
            points: Vec::new(),
            level,
            streaming: Some((mol.clone(), radial_min)),
        }
    }

    pub fn is_streaming(&self) -> bool {
        self.points.is_empty() && self.streaming.is_some()
    }

    /// Returns lightweight `(atom_idx, rad_start, rad_end)` task descriptors for streaming evaluation.
    pub fn streaming_tasks(&self) -> Vec<(usize, usize, usize)> {
        let Some((ref mol, radial_min)) = self.streaming else {
            return Vec::new();
        };
        let base_min = if matches!(self.level, GridLevel::Fine) {
            99
        } else {
            0
        };
        let mut tasks = Vec::new();
        for (atom_idx, atom) in mol.atoms.iter().enumerate() {
            let n_rad = radial_shell_count(atom.z, self.level)
                .max(radial_min)
                .max(base_min);
            let mut s = 1;
            while s <= n_rad {
                let e = (s + STREAMING_RADIAL_BATCH_SHELLS - 1).min(n_rad);
                tasks.push((atom_idx, s, e));
                s = e + 1;
            }
        }
        tasks
    }

    /// Generates the quadrature points for `(atom_idx, rad_start..=rad_end)` on-the-fly into `out`.
    pub fn generate_task_points(
        mol: &Molecule,
        level: GridLevel,
        radial_min: usize,
        atom_idx: usize,
        rad_start: usize,
        rad_end: usize,
        out: &mut Vec<GridPoint>,
    ) {
        let table = BeckeAtomTable::new(mol);
        let mut scratch = BeckeScratch::new(table.n_atoms);
        Self::generate_task_points_with_table(
            mol,
            &table,
            &mut scratch,
            level,
            radial_min,
            atom_idx,
            rad_start,
            rad_end,
            out,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_task_points_with_table(
        mol: &Molecule,
        table: &BeckeAtomTable,
        scratch: &mut BeckeScratch,
        level: GridLevel,
        radial_min: usize,
        atom_idx: usize,
        rad_start: usize,
        rad_end: usize,
        out: &mut Vec<GridPoint>,
    ) {
        let atom = &mol.atoms[atom_idx];
        let r_bs = bragg_slater_radius_bohr(atom.z);
        let base_min = if matches!(level, GridLevel::Fine) {
            99
        } else {
            0
        };
        let n_rad = radial_shell_count(atom.z, level)
            .max(radial_min)
            .max(base_min);
        let m = (n_rad + 1) as f64;

        for i in rad_start..=rad_end {
            let t = i as f64;
            let mt = m - t;
            // Murray-Handy-Laming q=2 Euler-Maclaurin mapping:
            let r = r_bs * (t * t) / (mt * mt);
            let w_rad = 2.0 * r_bs.powi(3) * m * t.powi(5) / mt.powi(7);
            let ang = pruned_angular_degree(r, r_bs, level).points();

            for &(u, w_ang) in ang {
                let raw_w = w_rad * w_ang;
                let coords = [
                    atom.position_bohr[0] + r * u[0],
                    atom.position_bohr[1] + r * u[1],
                    atom.position_bohr[2] + r * u[2],
                ];
                let bw = becke_partition_weight_fast(table, scratch, atom_idx, coords);
                let w_tot = raw_w * bw;
                if w_tot > 1e-18 {
                    out.push(GridPoint {
                        coords,
                        weight: w_tot,
                        raw_weight: raw_w,
                        host_atom: atom_idx,
                    });
                }
            }
        }
    }

    fn build_with_radial_min(mol: &Molecule, level: GridLevel, radial_min: usize) -> Self {
        let table = BeckeAtomTable::new(mol);
        let per_atom: Vec<Vec<GridPoint>> = (0..mol.atoms.len())
            .into_par_iter()
            .map_init(
                || BeckeScratch::new(table.n_atoms),
                |scratch, atom_idx| {
                    let atom = &mol.atoms[atom_idx];
                    let base_min = if matches!(level, GridLevel::Fine) {
                        99
                    } else {
                        0
                    };
                    let n_rad = radial_shell_count(atom.z, level)
                        .max(radial_min)
                        .max(base_min);
                    let mut local_pts = Vec::with_capacity(n_rad * 150);
                    Self::generate_task_points_with_table(
                        mol,
                        &table,
                        scratch,
                        level,
                        radial_min,
                        atom_idx,
                        1,
                        n_rad,
                        &mut local_pts,
                    );
                    local_pts
                },
            )
            .collect();

        let total_len: usize = per_atom.iter().map(|v| v.len()).sum();
        let mut points = Vec::with_capacity(total_len);
        for mut sub in per_atom {
            points.append(&mut sub);
        }

        Self {
            points,
            level,
            streaming: None,
        }
    }

    /// Constructs a compact non-streaming quadrature grid tailored for semi-numerical
    /// Chain-of-Spheres Exchange (COSX), using ORCA GridX-class radial/Lebedev pruning.
    pub fn build_cosx(
        mol: &Molecule,
        _basis: &calchem_basis::BasisSet,
        level: calchem_model::CosxGridLevel,
    ) -> Self {
        use calchem_model::CosxGridLevel;

        let table = BeckeAtomTable::new(mol);
        let per_atom: Vec<Vec<GridPoint>> = (0..mol.atoms.len())
            .into_par_iter()
            .map_init(
                || BeckeScratch::new(table.n_atoms),
                |scratch, atom_idx| {
                    let atom = &mol.atoms[atom_idx];
                    let r_bs = bragg_slater_radius_bohr(atom.z);
                    let n_rad = match level {
                        CosxGridLevel::Coarse => {
                            if atom.z <= 2 {
                                20
                            } else if atom.z <= 10 {
                                28
                            } else {
                                36
                            }
                        }
                        CosxGridLevel::Medium => {
                            if atom.z <= 2 {
                                28
                            } else if atom.z <= 10 {
                                42
                            } else {
                                52
                            }
                        }
                        CosxGridLevel::Tight => {
                            if atom.z <= 2 {
                                36
                            } else if atom.z <= 10 {
                                52
                            } else {
                                64
                            }
                        }
                    };
                    let m = (n_rad + 1) as f64;
                    let r_max_cut = 16.0 * r_bs.max(0.6);
                    let mut local_pts = Vec::with_capacity(n_rad * 72);
                    for i in 1..=n_rad {
                        let t = i as f64;
                        let mt = m - t;
                        let r = r_bs * (t * t) / (mt * mt);
                        if r > r_max_cut {
                            continue;
                        }
                        let w_rad = 2.0 * r_bs.powi(3) * m * t.powi(5) / mt.powi(7);
                        let ratio = r / r_bs.max(0.3);
                        let deg = match level {
                            CosxGridLevel::Coarse => {
                                if atom.z <= 2 {
                                    LebedevDegree::N26
                                } else if ratio < 0.40 {
                                    LebedevDegree::N26
                                } else if ratio < 3.00 {
                                    LebedevDegree::N50
                                } else {
                                    LebedevDegree::N26
                                }
                            }
                            CosxGridLevel::Medium => {
                                if atom.z <= 2 {
                                    if ratio < 0.45 {
                                        LebedevDegree::N26
                                    } else if ratio < 2.50 {
                                        LebedevDegree::N50
                                    } else {
                                        LebedevDegree::N26
                                    }
                                } else if ratio < 0.35 {
                                    LebedevDegree::N26
                                } else if ratio < 0.85 {
                                    LebedevDegree::N50
                                } else if ratio < 1.15 {
                                    LebedevDegree::N110
                                } else if ratio < 2.80 {
                                    LebedevDegree::N194
                                } else if ratio < 4.50 {
                                    LebedevDegree::N110
                                } else {
                                    LebedevDegree::N50
                                }
                            }
                            CosxGridLevel::Tight => {
                                if atom.z <= 2 {
                                    if ratio < 0.40 {
                                        LebedevDegree::N26
                                    } else if ratio < 2.80 {
                                        LebedevDegree::N110
                                    } else {
                                        LebedevDegree::N50
                                    }
                                } else if ratio < 0.30 {
                                    LebedevDegree::N26
                                } else if ratio < 0.70 {
                                    LebedevDegree::N110
                                } else if ratio < 3.80 {
                                    LebedevDegree::N194
                                } else {
                                    LebedevDegree::N110
                                }
                            }
                        };
                        for &(u, w_ang) in deg.points() {
                            let raw_w = w_rad * w_ang;
                            let coords = [
                                atom.position_bohr[0] + r * u[0],
                                atom.position_bohr[1] + r * u[1],
                                atom.position_bohr[2] + r * u[2],
                            ];
                            let bw = becke_partition_weight_fast(&table, scratch, atom_idx, coords);
                            let w_tot = raw_w * bw;
                            if w_tot > 1e-18 {
                                local_pts.push(GridPoint {
                                    coords,
                                    weight: w_tot,
                                    raw_weight: raw_w,
                                    host_atom: atom_idx,
                                });
                            }
                        }
                    }
                    local_pts
                },
            )
            .collect();

        let total_len: usize = per_atom.iter().map(|v| v.len()).sum();
        let mut points = Vec::with_capacity(total_len);
        for mut sub in per_atom {
            points.append(&mut sub);
        }

        let mapped_level = match level {
            CosxGridLevel::Coarse => GridLevel::Coarse,
            CosxGridLevel::Medium => GridLevel::Medium,
            CosxGridLevel::Tight => GridLevel::Fine,
        };
        Self {
            points,
            level: mapped_level,
            streaming: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use calchem_model::Atom;
    use std::f64::consts::PI;

    #[test]
    fn test_single_center_gaussian_3d_integral() {
        let mol = Molecule::new(vec![Atom::from_bohr("C", [0.0, 0.0, 0.0]).unwrap()], 0, 1);
        let grid = MolecularGrid::build(&mol, GridLevel::Medium);
        for alpha in [0.15_f64, 1.0, 8.5] {
            let exact = (PI / alpha).powf(1.5);
            let num: f64 = grid
                .points
                .iter()
                .map(|p| {
                    let r2 = p.coords[0].powi(2) + p.coords[1].powi(2) + p.coords[2].powi(2);
                    p.weight * (-alpha * r2).exp()
                })
                .sum();
            let rel_err = (num - exact).abs() / exact;
            assert!(
                rel_err < 1e-6,
                "alpha={alpha}: num={num}, exact={exact}, rel_err={rel_err:.3e}"
            );
        }
    }

    #[test]
    fn test_multicenter_becke_gaussian_sum_and_weight_gradient_fd() {
        let mol = Molecule::new(
            vec![
                Atom::from_angstrom("O", [0.02, -0.04, 0.12]).unwrap(),
                Atom::from_angstrom("H", [0.08, 0.78, -0.45]).unwrap(),
                Atom::from_angstrom("H", [-0.05, -0.74, -0.49]).unwrap(),
            ],
            0,
            1,
        );
        let grid = MolecularGrid::build(&mol, GridLevel::Medium);

        // Sum of Gaussians centered on all 3 atoms integrates to 3 * pi^{3/2}
        let exact = 3.0 * PI.powf(1.5);
        let num: f64 = grid
            .points
            .iter()
            .map(|gp| {
                let mut val = 0.0;
                for a in &mol.atoms {
                    let d2 = (gp.coords[0] - a.position_bohr[0]).powi(2)
                        + (gp.coords[1] - a.position_bohr[1]).powi(2)
                        + (gp.coords[2] - a.position_bohr[2]).powi(2);
                    val += (-d2).exp();
                }
                gp.weight * val
            })
            .sum();
        assert!((num - exact).abs() / exact < 2e-5);

        // Exact analytical Becke weight nuclear gradient vs central finite differences:
        // Pick a non-trivial valence grid point belonging to host atom 0 (O) and also host atom 1 (H).
        for test_host in [0usize, 1usize] {
            let u = [0.42_f64, -0.31, 0.57];
            let raw_w = 0.73;
            let f_val = -1.25;
            let r0 = [
                mol.atoms[test_host].position_bohr[0] + u[0],
                mol.atoms[test_host].position_bohr[1] + u[1],
                mol.atoms[test_host].position_bohr[2] + u[2],
            ];
            let mut ana = vec![[0.0; 3]; mol.atoms.len()];
            becke_weight_nuclear_gradient(&mol, test_host, r0, raw_w, &mut ana, f_val);

            let h = 1e-4;
            let eval_shifted = |atom_idx: usize, axis: usize, delta: f64| -> f64 {
                let mut m_s = mol.clone();
                m_s.atoms[atom_idx].position_bohr[axis] += delta;
                let r_s = [
                    m_s.atoms[test_host].position_bohr[0] + u[0],
                    m_s.atoms[test_host].position_bohr[1] + u[1],
                    m_s.atoms[test_host].position_bohr[2] + u[2],
                ];
                raw_w * becke_partition_weight(&m_s, test_host, r_s) * f_val
            };
            for a in 0..mol.atoms.len() {
                for q in 0..3 {
                    let wp2 = eval_shifted(a, q, 2.0 * h);
                    let wp1 = eval_shifted(a, q, h);
                    let wm1 = eval_shifted(a, q, -h);
                    let wm2 = eval_shifted(a, q, -2.0 * h);
                    let fd = (-wp2 + 8.0 * wp1 - 8.0 * wm1 + wm2) / (12.0 * h);
                    assert!(
                        (ana[a][q] - fd).abs() < 1e-11,
                        "host={test_host} atom={a} q={q}: ana={} vs fd={}",
                        ana[a][q],
                        fd
                    );
                }
            }
        }
    }

    #[test]
    fn test_ultrafine_streaming_threshold() {
        // 9-atom C4H4S (thiophene) -> <= 1.062M raw pts -> materialized (non-streaming)
        let c4h4s = Molecule::new(
            vec![
                Atom::from_angstrom("S", [0.0000, 0.0000, 1.1965]).unwrap(),
                Atom::from_angstrom("C", [0.0000, 1.2400, 0.0150]).unwrap(),
                Atom::from_angstrom("C", [0.0000, 0.7130, -1.2490]).unwrap(),
                Atom::from_angstrom("C", [0.0000, -0.7130, -1.2490]).unwrap(),
                Atom::from_angstrom("C", [0.0000, -1.2400, 0.0150]).unwrap(),
                Atom::from_angstrom("H", [0.0000, 2.2900, 0.2700]).unwrap(),
                Atom::from_angstrom("H", [0.0000, 1.3200, -2.1450]).unwrap(),
                Atom::from_angstrom("H", [0.0000, -1.3200, -2.1450]).unwrap(),
                Atom::from_angstrom("H", [0.0000, -2.2900, 0.2700]).unwrap(),
            ],
            0,
            1,
        );
        let grid_small = MolecularGrid::build(&c4h4s, GridLevel::UltraFine);
        assert!(
            !grid_small.is_streaming() && !grid_small.points.is_empty(),
            "9-atom C4H4S UltraFine should materialize instead of streaming"
        );

        // 80-atom molecule -> 80 * 99 * 320 = 2.53M est pts > 2.0M -> stays streaming
        let atoms_80: Vec<Atom> = (0..80)
            .map(|i| Atom::from_angstrom("C", [i as f64 * 1.5, 0.0, 0.0]).unwrap())
            .collect();
        let mol_80 = Molecule::new(atoms_80, 0, 1);
        let grid_large = MolecularGrid::build(&mol_80, GridLevel::UltraFine);
        assert!(
            grid_large.is_streaming() && grid_large.points.is_empty(),
            "80-atom UltraFine should stay streaming"
        );
    }
}
