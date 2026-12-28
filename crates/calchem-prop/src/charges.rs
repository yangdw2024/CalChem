//! Native quantum-chemical atomic partial charge engines for CalChem & the OPV 8-repo ecosystem:
//! - **Hirshfeld & Truhlar CM5** (Marenich, Jerome, Cramer & Truhlar, *J. Chem. Theory Comput.* **2012**, *8*, 527–541)
//!   using exact spherically averaged free-atom UHF promolecular densities on the molecular Becke quadrature grid.
//! - **Two-Stage Merz–Kollman RESP** (Bayly, Cieplak, Cornell & Kollman, *J. Phys. Chem.* **1993**, *97*, 10269–10280)
//!   with 4 concentric scaled vdW Connolly shells, exact quantum ESP evaluation, hyperbolic restraint penalty
//!   (`a1 = 0.0005`, `a2 = 0.001`, `b = 0.1` a.u.), automatic `CH2`/`CH3` methyl/methylene equivalence constraints,
//!   and exact total charge conservation.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use calchem_basis::BasisSet;
use calchem_dft::ao_grid::{eval_aos_grad, AoGradVal, PrecomputedAoShell};
use calchem_dft::{GridLevel, MolecularGrid, XcFunctional};
use calchem_model::{
    symbol_from_atomic_number, Atom, CalcError, Molecule, ScfOptions, ANGSTROM_TO_BOHR,
    BOHR_TO_ANGSTROM,
};
use calchem_scf::{sad_atomic_density_blocks, uks};
use calchem_tensor::{solve_linear_system, Matrix2D};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::esp::EspEvaluator;

/// Result of Hirshfeld + Truhlar CM5 atomic charge calculation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Cm5Result {
    /// Hirshfeld atomic partial charges (e).
    pub hirshfeld_charges: Vec<f64>,
    /// Truhlar CM5 atomic partial charges (e).
    pub cm5_charges: Vec<f64>,
    /// Numerical integral of molecular density on the grid (electrons).
    pub integrated_electrons: f64,
    /// Exact sum of CM5 charges (e).
    pub charge_sum: f64,
}

/// Configuration for two-stage Merz–Kollman RESP fitting.
#[derive(Debug, Clone)]
pub struct RespOptions {
    /// Hyperbolic restraint weight for Stage 1 (default `0.0005` a.u., Bayly 1993).
    pub restraint_stage1: f64,
    /// Hyperbolic restraint weight for Stage 2 on `CH2`/`CH3` groups (default `0.001` a.u., Bayly 1993).
    pub restraint_stage2: f64,
    /// Hyperbolic tightness parameter `b` (default `0.1` a.u., Bayly 1993).
    pub hyperbolic_b: f64,
    /// Target surface point density per shell in `points / Å²` (default `2.0`).
    pub point_density_per_ang2: f64,
    /// Scaled vdW shell factors (default `[1.4, 1.6, 1.8, 2.0]`, Merz–Kollman).
    pub shell_scales: [f64; 4],
    /// Run two-stage RESP (`true`, default) or single-stage RESP (`false`).
    pub two_stage: bool,
    /// Maximum IRLS iterations per stage (default `200`).
    pub max_iter: usize,
    /// Charge convergence tolerance in elementary charge `e` (default `1e-8`).
    pub conv_tol: f64,
}

impl Default for RespOptions {
    fn default() -> Self {
        Self {
            restraint_stage1: 0.0005,
            restraint_stage2: 0.001,
            hyperbolic_b: 0.1,
            point_density_per_ang2: 6.0,
            shell_scales: [1.4, 1.6, 1.8, 2.0],
            two_stage: true,
            max_iter: 200,
            conv_tol: 1e-8,
        }
    }
}

/// Result of two-stage Merz–Kollman RESP atomic charge fitting.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RespResult {
    /// Final RESP atomic partial charges (Stage 2 if `two_stage` & aliphatic groups present, else Stage 1).
    pub resp_charges: Vec<f64>,
    /// Stage 1 RESP atomic partial charges (e).
    pub stage1_charges: Vec<f64>,
    /// Unrestrained Merz–Kollman ESP charges (e).
    pub mk_esp_charges: Vec<f64>,
    /// Number of Connolly MK surface grid points retained after inner-sphere exclusion.
    pub n_grid_points: usize,
    /// Root-mean-square ESP fitting error in Hartree/e (`sqrt(mean((V_fit - V_qm)^2))`).
    pub esp_rmse_au: f64,
    /// Relative root-mean-square ESP fitting error (`RRMS`).
    pub esp_rrms: f64,
    /// Exact sum of final RESP charges (e).
    pub charge_sum: f64,
    /// Stage 1 IRLS iterations.
    pub stage1_iterations: usize,
    /// Stage 2 IRLS iterations.
    pub stage2_iterations: usize,
}

/// Pyykkö–Atsumi (2009) single-bond covalent radii in Ångström used in Marenich et al. (2012) CM5.
#[inline]
pub fn cm5_covalent_radius_angstrom(z: u8) -> f64 {
    match z {
        1 => 0.32,  // H
        2 => 0.46,  // He
        3 => 1.33,  // Li
        4 => 1.02,  // Be
        5 => 0.85,  // B
        6 => 0.75,  // C
        7 => 0.71,  // N
        8 => 0.63,  // O
        9 => 0.64,  // F
        10 => 0.67, // Ne
        11 => 1.55, // Na
        12 => 1.39, // Mg
        13 => 1.26, // Al
        14 => 1.16, // Si
        15 => 1.11, // P
        16 => 1.03, // S
        17 => 0.99, // Cl
        18 => 0.96, // Ar
        19 => 1.96, // K
        20 => 1.71, // Ca
        21 => 1.48, // Sc
        22 => 1.36, // Ti
        23 => 1.34, // V
        24 => 1.22, // Cr
        25 => 1.19, // Mn
        26 => 1.16, // Fe
        27 => 1.11, // Co
        28 => 1.10, // Ni
        29 => 1.12, // Cu
        30 => 1.18, // Zn
        31 => 1.24, // Ga
        32 => 1.21, // Ge
        33 => 1.21, // As
        34 => 1.16, // Se
        35 => 1.14, // Br
        36 => 1.17, // Kr
        37 => 2.10, // Rb
        38 => 1.85, // Sr
        44 => 1.25, // Ru
        45 => 1.25, // Rh
        46 => 1.20, // Pd
        47 => 1.28, // Ag
        48 => 1.36, // Cd
        49 => 1.42, // In
        50 => 1.40, // Sn
        51 => 1.40, // Sb
        52 => 1.36, // Te
        53 => 1.33, // I
        54 => 1.31, // Xe
        55 => 2.32, // Cs
        56 => 1.96, // Ba
        77 => 1.22, // Ir
        78 => 1.23, // Pt
        79 => 1.24, // Au
        80 => 1.33, // Hg
        81 => 1.44, // Tl
        82 => 1.44, // Pb
        83 => 1.51, // Bi
        _ => 1.50,
    }
}

/// Exact single-element CM5 parameters $D_Z$ from Table 1 of Marenich et al., *JCTC* **2012**, *8*, 527.
#[inline]
fn cm5_d_param(z: u8) -> f64 {
    match z {
        1 => 0.0056,   // H
        2 => -0.1543,  // He
        3 => 0.0000,   // Li
        4 => 0.0333,   // Be
        5 => -0.1030,  // B
        6 => -0.0446,  // C
        7 => -0.1072,  // N
        8 => -0.0802,  // O
        9 => -0.0629,  // F
        10 => -0.1088, // Ne
        11 => 0.0184,  // Na
        12 => 0.0000,  // Mg
        13 => -0.0726, // Al
        14 => -0.0790, // Si
        15 => -0.0756, // P
        16 => -0.0565, // S
        17 => -0.0444, // Cl
        18 => -0.0767, // Ar
        19 => 0.0130,  // K
        20 => 0.0000,  // Ca
        21 => 0.0000,  // Sc
        22 => 0.0000,  // Ti
        23 => 0.0000,  // V
        24 => 0.0000,  // Cr
        25 => 0.0000,  // Mn
        26 => 0.0000,  // Fe
        27 => 0.0000,  // Co
        28 => 0.0000,  // Ni
        29 => 0.0000,  // Cu
        30 => 0.0000,  // Zn
        31 => -0.0512, // Ga
        32 => -0.0557, // Ge
        33 => -0.0533, // As
        34 => -0.0399, // Se
        35 => -0.0313, // Br
        36 => -0.0541, // Kr
        37 => 0.0092,  // Rb
        38 => 0.0000,  // Sr
        49 => -0.0361, // In
        50 => -0.0393, // Sn
        51 => -0.0376, // Sb
        52 => -0.0281, // Te
        53 => -0.0220, // I
        54 => -0.0381, // Xe
        55 => 0.0065,  // Cs
        _ => 0.0,
    }
}

/// Pairwise CM5 parameter $T_{Z_1, Z_2}$ (antisymmetric: $T_{Z_2, Z_1} = -T_{Z_1, Z_2}$)
/// from Tables 1 & 2 of Marenich et al., *JCTC* **2012**, *8*, 527.
#[inline]
fn cm5_t_param(z1: u8, z2: u8) -> f64 {
    if z1 == z2 {
        return 0.0;
    }
    // 6 special organic pairwise parameters (Table 2, Marenich et al. 2012)
    match (z1, z2) {
        (1, 6) => 0.0502,
        (6, 1) => -0.0502,
        (1, 7) => 0.1747,
        (7, 1) => -0.1747,
        (1, 8) => 0.1671,
        (8, 1) => -0.1671,
        (6, 7) => 0.0556,
        (7, 6) => -0.0556,
        (6, 8) => 0.0234,
        (8, 6) => -0.0234,
        (7, 8) => -0.0346,
        (8, 7) => 0.0346,
        _ => cm5_d_param(z1) - cm5_d_param(z2),
    }
}

/// Exact Merz–Kollman van der Waals radii in Ångström (Besler–Merz–Kollman 1990 /
/// Gaussian `Pop=MK` & Multiwfn 3.8 default automatic MK radii).
#[inline]
pub fn mk_vdw_radius_angstrom(z: u8) -> f64 {
    match z {
        1 => 1.20,  // H
        2 => 1.40,  // He
        3 => 1.82,  // Li
        4 => 1.53,  // Be
        5 => 1.92,  // B
        6 => 1.50,  // C (MK default)
        7 => 1.50,  // N (MK default)
        8 => 1.40,  // O (MK default)
        9 => 1.35,  // F (MK default)
        10 => 1.54, // Ne
        11 => 2.27, // Na
        12 => 1.73, // Mg
        13 => 1.84, // Al
        14 => 2.10, // Si
        15 => 1.80, // P
        16 => 1.75, // S (MK default)
        17 => 1.70, // Cl (MK default)
        18 => 1.88, // Ar
        19 => 2.75, // K
        20 => 2.31, // Ca
        26 => 2.00, // Fe
        27 => 2.00, // Co
        28 => 1.63, // Ni
        29 => 1.40, // Cu
        30 => 1.39, // Zn
        34 => 1.90, // Se
        35 => 1.85, // Br
        53 => 1.98, // I
        _ => 1.70,
    }
}

/// Cached spherically-averaged free-atom UKS B3LYP/def2-TZVP radial density table (log-r grid).
struct AtomicRadialDensity {
    r_min: f64,
    log_step: f64,
    log_rho: Vec<f64>,
}

impl AtomicRadialDensity {
    #[inline]
    fn eval(&self, r: f64) -> f64 {
        if r <= self.r_min {
            return self.log_rho[0].exp();
        }
        let u = (r / self.r_min).ln() / self.log_step;
        let last = self.log_rho.len() - 1;
        if u >= last as f64 {
            return 0.0;
        }
        let i0 = u.floor() as usize;
        let f = u - (i0 as f64);
        let lr = self.log_rho[i0] * (1.0 - f) + self.log_rho[i0 + 1] * f;
        if lr < -70.0 {
            0.0
        } else {
            lr.exp()
        }
    }
}

static ATOMIC_B3LYP_RADIAL_CACHE: OnceLock<Mutex<HashMap<u8, Option<Arc<AtomicRadialDensity>>>>> =
    OnceLock::new();

/// Ground-state Hund's-rule spin multiplicity `2S + 1` for neutral free atoms.
fn ground_state_atom_multiplicity(z: u8) -> usize {
    match z {
        1 => 2,  // H  1s1
        2 => 1,  // He 1s2
        3 => 2,  // Li 2s1
        4 => 1,  // Be 2s2
        5 => 2,  // B  2p1
        6 => 3,  // C  2p2
        7 => 4,  // N  2p3
        8 => 3,  // O  2p4
        9 => 2,  // F  2p5
        10 => 1, // Ne 2p6
        11 => 2, // Na 3s1
        12 => 1, // Mg 3s2
        13 => 2, // Al 3p1
        14 => 3, // Si 3p2
        15 => 4, // P  3p3
        16 => 3, // S  3p4
        17 => 2, // Cl 3p5
        18 => 1, // Ar 3p6
        19 => 2, // K
        20 => 1, // Ca
        31 => 2, // Ga
        32 => 3, // Ge
        33 => 4, // As
        34 => 3, // Se
        35 => 2, // Br
        36 => 1, // Kr
        _ => if (z & 1) == 0 { 1 } else { 2 },
    }
}

/// 26-point octahedral Lebedev sphere quadrature directions & weights (exact up to L = 7)
/// for spherically averaging an open-shell free-atom density.
fn lebedev_26_sphere() -> Vec<([f64; 3], f64)> {
    let mut pts = Vec::with_capacity(26);
    let w1 = 1.0 / 21.0;
    let w2 = 4.0 / 105.0;
    let w3 = 27.0 / 840.0;
    let s2 = std::f64::consts::FRAC_1_SQRT_2;
    let s3 = 1.0 / 3.0_f64.sqrt();
    for s in [-1.0, 1.0] {
        pts.push(([s, 0.0, 0.0], w1));
        pts.push(([0.0, s, 0.0], w1));
        pts.push(([0.0, 0.0, s], w1));
    }
    for s1 in [-s2, s2] {
        for s2v in [-s2, s2] {
            pts.push(([s1, s2v, 0.0], w2));
            pts.push(([s1, 0.0, s2v], w2));
            pts.push(([0.0, s1, s2v], w2));
        }
    }
    for sx in [-s3, s3] {
        for sy in [-s3, s3] {
            for sz in [-s3, s3] {
                pts.push(([sx, sy, sz], w3));
            }
        }
    }
    pts
}

fn get_or_compute_atomic_radial_density(z: u8) -> Option<Arc<AtomicRadialDensity>> {
    let cache = ATOMIC_B3LYP_RADIAL_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(entry) = guard.get(&z) {
            return entry.clone();
        }
    }

    let computed = (|| -> Option<Arc<AtomicRadialDensity>> {
        let sym = symbol_from_atomic_number(z).ok()?;
        let mult = ground_state_atom_multiplicity(z);
        let atom_mol = Molecule::new(vec![Atom::from_bohr(&sym, [0.0, 0.0, 0.0]).ok()?], 0, mult);
        let bs = BasisSet::from_name("def2-TZVP", &atom_mol)
            .or_else(|_| BasisSet::from_name("def2-SVP", &atom_mol))
            .ok()?;
        if bs.core_electrons.first().copied().unwrap_or(0) > 0 {
            return None;
        }
        let scf_opts = ScfOptions {
            conv_energy: 1e-8,
            conv_density: 1e-7,
            max_iter: 120,
            spherical: true,
            use_gpu: false,
            ..Default::default()
        };
        let wfn = uks(&atom_mol, &bs, XcFunctional::B3lyp, GridLevel::Coarse, &scf_opts).ok()?;
        if !wfn.converged {
            return None;
        }
        let p_tot = wfn.total_density();
        let n_ao = bs.n_ao;
        let pre_shells = PrecomputedAoShell::from_basis(&bs);
        let sphere = lebedev_26_sphere();

        const N_RAD: usize = 320;
        const R_MIN: f64 = 1e-5;
        const R_MAX: f64 = 45.0;
        let log_step = (R_MAX / R_MIN).ln() / ((N_RAD - 1) as f64);
        let mut log_rho = Vec::with_capacity(N_RAD);
        let mut ao_vals = Vec::with_capacity(n_ao);

        for k in 0..N_RAD {
            let r = R_MIN * ((k as f64) * log_step).exp();
            let mut avg = 0.0f64;
            for &(dir, w) in &sphere {
                let pt = [r * dir[0], r * dir[1], r * dir[2]];
                eval_aos_grad(&pre_shells, pt, &mut ao_vals);
                let mut rho = 0.0f64;
                for (i, a) in ao_vals.iter().enumerate() {
                    let row = &p_tot[a.mu * n_ao..(a.mu + 1) * n_ao];
                    let mut s = 0.5 * row[a.mu] * a.val;
                    for b in &ao_vals[(i + 1)..] {
                        s += row[b.mu] * b.val;
                    }
                    rho += 2.0 * a.val * s;
                }
                avg += w * rho.max(0.0);
            }
            log_rho.push(avg.max(1e-35).ln());
        }
        Some(Arc::new(AtomicRadialDensity {
            r_min: R_MIN,
            log_step,
            log_rho,
        }))
    })();

    if let Ok(mut guard) = cache.lock() {
        guard.insert(z, computed.clone());
    }
    computed
}

/// Computes Hirshfeld and Truhlar CM5 atomic partial charges from a spin-summed total AO density
/// matrix `density_total` (`n_ao * n_ao`, row-major).
pub fn compute_hirshfeld_and_cm5(
    mol: &Molecule,
    basis: &BasisSet,
    density_total: &[f64],
    grid_level: GridLevel,
) -> Result<Cm5Result, CalcError> {
    let n_ao = basis.n_ao;
    let n_atoms = mol.atoms.len();
    if n_atoms == 0 {
        return Err(CalcError::InvalidMolecule(
            "Cannot compute Hirshfeld/CM5 charges for an empty molecule".into(),
        ));
    }
    if density_total.len() != n_ao * n_ao {
        return Err(CalcError::InvalidMolecule(format!(
            "Density matrix length {} does not match n_ao^2 ({n_ao}^2)",
            density_total.len()
        )));
    }

    // 1. Spherically averaged free-atom B3LYP/def2-TZVP radial densities (matching Multiwfn 3.8);
    //    fall back to molecular-basis SAD UHF blocks only for ECP atoms.
    let radial_tables: Vec<Option<Arc<AtomicRadialDensity>>> = mol
        .atoms
        .iter()
        .enumerate()
        .map(|(a_idx, atom)| {
            let n_core = basis.core_electrons.get(a_idx).copied().unwrap_or(0);
            if n_core == 0 {
                get_or_compute_atomic_radial_density(atom.z)
            } else {
                None
            }
        })
        .collect();
    let need_sad = radial_tables.iter().any(|r| r.is_none());
    let atomic_blocks = if need_sad {
        sad_atomic_density_blocks(mol, basis)
    } else {
        Vec::new()
    };
    let mut ao_to_atom_local: Vec<(usize, usize)> = vec![(usize::MAX, 0); n_ao];
    for (a_idx, (ao_list, _)) in atomic_blocks.iter().enumerate() {
        for (loc, &mu) in ao_list.iter().enumerate() {
            ao_to_atom_local[mu] = (a_idx, loc);
        }
    }
    let atom_m_ao: Vec<usize> = atomic_blocks.iter().map(|(v, _)| v.len()).collect();
    let atom_coords: Vec<[f64; 3]> = mol.atoms.iter().map(|a| a.position_bohr).collect();

    // 2. Build molecular Becke quadrature grid & precomputed AO shells
    let grid = MolecularGrid::build_for_basis(mol, basis, grid_level);
    let pre_shells = PrecomputedAoShell::from_basis(basis);

    // 3. Parallel integration of Hirshfeld atomic electron populations
    let (atom_elec, integrated_electrons) = grid
        .points
        .par_iter()
        .fold(
            || {
                (
                    vec![0.0f64; n_atoms],
                    0.0f64,
                    Vec::<AoGradVal>::with_capacity(n_ao),
                    vec![0.0f64; n_atoms],
                    vec![Vec::<(usize, f64)>::new(); if need_sad { n_atoms } else { 0 }],
                )
            },
            |(mut acc, mut n_tot, mut ao_vals, mut rho_a, mut atom_aos), gp| {
                eval_aos_grad(&pre_shells, gp.coords, &mut ao_vals);
                if ao_vals.is_empty() {
                    return (acc, n_tot, ao_vals, rho_a, atom_aos);
                }

                // Molecular density rho_mol = sum_{mu, nu} P_{mu, nu} phi_mu phi_nu
                let mut rho_mol = 0.0f64;
                for (i, a) in ao_vals.iter().enumerate() {
                    let row = &density_total[a.mu * n_ao..(a.mu + 1) * n_ao];
                    let mut s = 0.5 * row[a.mu] * a.val;
                    for b in &ao_vals[(i + 1)..] {
                        s += row[b.mu] * b.val;
                    }
                    rho_mol += 2.0 * a.val * s;
                }
                if rho_mol <= 1e-24 {
                    return (acc, n_tot, ao_vals, rho_a, atom_aos);
                }
                let w_rho = gp.weight * rho_mol;
                n_tot += w_rho;

                if need_sad {
                    for list in &mut atom_aos {
                        list.clear();
                    }
                    for a in &ao_vals {
                        let (a_idx, loc) = ao_to_atom_local[a.mu];
                        if a_idx < n_atoms {
                            atom_aos[a_idx].push((loc, a.val));
                        }
                    }
                }

                let mut rho_pro = 0.0f64;
                for a_idx in 0..n_atoms {
                    let ra = if let Some(ref rad) = radial_tables[a_idx] {
                        let c = atom_coords[a_idx];
                        let dx = gp.coords[0] - c[0];
                        let dy = gp.coords[1] - c[1];
                        let dz = gp.coords[2] - c[2];
                        rad.eval((dx * dx + dy * dy + dz * dz).sqrt())
                    } else {
                        let active = &atom_aos[a_idx];
                        if active.is_empty() {
                            0.0
                        } else {
                            let m_ao = atom_m_ao[a_idx];
                            let blk = &atomic_blocks[a_idx].1;
                            let mut val = 0.0f64;
                            for (i, &(li, vi)) in active.iter().enumerate() {
                                let row = &blk[li * m_ao..(li + 1) * m_ao];
                                let mut s = 0.5 * row[li] * vi;
                                for &(lj, vj) in &active[(i + 1)..] {
                                    s += row[lj] * vj;
                                }
                                val += 2.0 * vi * s;
                            }
                            val.max(0.0)
                        }
                    };
                    rho_a[a_idx] = ra;
                    rho_pro += ra;
                }

                if rho_pro > 1e-30 {
                    let fac = w_rho / rho_pro;
                    for a_idx in 0..n_atoms {
                        acc[a_idx] += fac * rho_a[a_idx];
                    }
                }
                (acc, n_tot, ao_vals, rho_a, atom_aos)
            },
        )
        .map(|(acc, n_tot, _, _, _)| (acc, n_tot))
        .reduce(
            || (vec![0.0f64; n_atoms], 0.0f64),
            |(mut a1, n1), (a2, n2)| {
                for (x, y) in a1.iter_mut().zip(a2.iter()) {
                    *x += *y;
                }
                (a1, n1 + n2)
            },
        );

    let mut hirshfeld_charges = Vec::with_capacity(n_atoms);
    for a_idx in 0..n_atoms {
        let z_eff = basis.effective_nuclear_charge(mol, a_idx);
        hirshfeld_charges.push(z_eff - atom_elec[a_idx]);
    }
    // Distribute sub-1e-5 quadrature integration residual uniformly so charge sum is exact
    let target_q = mol.charge as f64;
    let raw_sum: f64 = hirshfeld_charges.iter().sum();
    let corr = (target_q - raw_sum) / (n_atoms as f64);
    for q in &mut hirshfeld_charges {
        *q += corr;
    }

    // 4. Truhlar CM5 correction: q_k^{CM5} = q_k^{Hirsh} + sum_{k' != k} T_{k,k'} B_{k,k'}
    const CM5_ALPHA_INV_ANG: f64 = 2.474;
    let mut cm5_charges = hirshfeld_charges.clone();
    for k in 0..n_atoms {
        let zk = mol.atoms[k].z;
        let rk_cov = cm5_covalent_radius_angstrom(zk);
        let pk = mol.atoms[k].position_bohr;
        let mut delta = 0.0f64;
        for kp in 0..n_atoms {
            if k == kp {
                continue;
            }
            let zkp = mol.atoms[kp].z;
            let t_kkp = cm5_t_param(zk, zkp);
            if t_kkp == 0.0 {
                continue;
            }
            let pkp = mol.atoms[kp].position_bohr;
            let dx = (pk[0] - pkp[0]) * BOHR_TO_ANGSTROM;
            let dy = (pk[1] - pkp[1]) * BOHR_TO_ANGSTROM;
            let dz = (pk[2] - pkp[2]) * BOHR_TO_ANGSTROM;
            let r_ang = (dx * dx + dy * dy + dz * dz).sqrt();
            let b_kkp = (-CM5_ALPHA_INV_ANG * (r_ang - rk_cov - cm5_covalent_radius_angstrom(zkp))).exp();
            delta += t_kkp * b_kkp;
        }
        cm5_charges[k] += delta;
    }
    let charge_sum: f64 = cm5_charges.iter().sum();

    Ok(Cm5Result {
        hirshfeld_charges,
        cm5_charges,
        integrated_electrons,
        charge_sum,
    })
}

/// Generates uniform Fibonacci-sphere unit vectors for a shell with `n_pts` points.
fn fibonacci_sphere_directions(n_pts: usize) -> Vec<[f64; 3]> {
    let mut dirs = Vec::with_capacity(n_pts);
    if n_pts == 0 {
        return dirs;
    }
    let golden_angle = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    let n_f = n_pts as f64;
    for i in 0..n_pts {
        let y = 1.0 - (2.0 * (i as f64 + 0.5)) / n_f;
        let r = (1.0 - y * y).max(0.0).sqrt();
        let theta = golden_angle * (i as f64);
        dirs.push([theta.cos() * r, y, theta.sin() * r]);
    }
    dirs
}

/// Generates Merz–Kollman Connolly surface grid points in Bohr on 4 concentric scaled vdW shells.
fn generate_mk_surface_points(mol: &Molecule, opts: &RespOptions) -> Vec<[f64; 3]> {
    let n_atoms = mol.atoms.len();
    let vdw_bohr: Vec<f64> = mol
        .atoms
        .iter()
        .map(|a| mk_vdw_radius_angstrom(a.z) * ANGSTROM_TO_BOHR)
        .collect();
    let min_scale = opts
        .shell_scales
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);

    let mut points = Vec::new();
    for &scale in &opts.shell_scales {
        for i in 0..n_atoms {
            let r_i_bohr = scale * vdw_bohr[i];
            let r_i_ang = r_i_bohr * BOHR_TO_ANGSTROM;
            let area_ang2 = 4.0 * std::f64::consts::PI * r_i_ang * r_i_ang;
            let n_pts = ((area_ang2 * opts.point_density_per_ang2).round() as usize).max(20);
            let dirs = fibonacci_sphere_directions(n_pts);
            let ci = mol.atoms[i].position_bohr;
            for d in dirs {
                let p = [
                    ci[0] + r_i_bohr * d[0],
                    ci[1] + r_i_bohr * d[1],
                    ci[2] + r_i_bohr * d[2],
                ];
                let mut inside_other = false;
                for j in 0..n_atoms {
                    if j == i {
                        continue;
                    }
                    let cj = mol.atoms[j].position_bohr;
                    let dx = p[0] - cj[0];
                    let dy = p[1] - cj[1];
                    let dz = p[2] - cj[2];
                    // Standard Merz-Kollman exclusion: exclude points inside inner 1.4*r_vdW sphere of any other atom
                    let excl = (min_scale * vdw_bohr[j]) - 1e-6;
                    if dx * dx + dy * dy + dz * dz < excl * excl {
                        inside_other = true;
                        break;
                    }
                }
                if !inside_other {
                    points.push(p);
                }
            }
        }
    }
    points
}

/// Detects `CH2`/`CH3` aliphatic carbons and their attached equivalent hydrogens for RESP Stage 2.
/// Returns `(stage2_free_mask, equiv_h_groups)` where each group in `equiv_h_groups` lists
/// hydrogen atom indices bonded to the same `CH2`/`CH3` carbon.
fn detect_stage2_aliphatic_groups(mol: &Molecule) -> (Vec<bool>, Vec<Vec<usize>>) {
    let n = mol.atoms.len();
    let mut bonded_h: Vec<Vec<usize>> = vec![Vec::new(); n];
    for i in 0..n {
        if mol.atoms[i].z != 6 {
            continue;
        }
        let ri = cm5_covalent_radius_angstrom(6);
        let pi = mol.atoms[i].position_bohr;
        for j in 0..n {
            if mol.atoms[j].z != 1 {
                continue;
            }
            let rj = cm5_covalent_radius_angstrom(1);
            let pj = mol.atoms[j].position_bohr;
            let d_ang = ((pi[0] - pj[0]).powi(2) + (pi[1] - pj[1]).powi(2) + (pi[2] - pj[2]).powi(2))
                .sqrt()
                * BOHR_TO_ANGSTROM;
            if d_ang < 1.25 * (ri + rj) {
                bonded_h[i].push(j);
            }
        }
    }

    let mut free_mask = vec![false; n];
    let mut equiv_groups = Vec::new();
    for (c_idx, hs) in bonded_h.iter().enumerate() {
        if hs.len() >= 2 {
            free_mask[c_idx] = true;
            for &h in hs {
                free_mask[h] = true;
            }
            equiv_groups.push(hs.clone());
        }
    }
    (free_mask, equiv_groups)
}

/// Solves a single RESP IRLS stage with optional frozen atoms, hyperbolic restraint `a_vec`,
/// total charge constraint, and pairwise equality constraints `eq_pairs`.
#[allow(clippy::too_many_arguments)]
fn solve_resp_stage(
    a_mat: &[f64],
    b_vec: &[f64],
    n_atoms: usize,
    total_charge: f64,
    a_restraint: &[f64],
    b_hyp: f64,
    frozen_mask: &[bool],
    eq_pairs: &[(usize, usize)],
    q_init: &[f64],
    max_iter: usize,
    conv_tol: f64,
) -> Result<(Vec<f64>, usize), CalcError> {
    let free_indices: Vec<usize> = (0..n_atoms).filter(|&i| !frozen_mask[i]).collect();
    let nf = free_indices.len();
    if nf == 0 {
        return Ok((q_init.to_vec(), 0));
    }

    let mut global_to_free = vec![usize::MAX; n_atoms];
    for (loc, &g) in free_indices.iter().enumerate() {
        global_to_free[g] = loc;
    }

    let frozen_charge: f64 = (0..n_atoms)
        .filter(|&i| frozen_mask[i])
        .map(|i| q_init[i])
        .sum();
    let target_free_charge = total_charge - frozen_charge;

    // Effective RHS on free atoms after subtracting frozen-atom ESP contribution
    let mut b_eff = vec![0.0f64; nf];
    for (li, &gi) in free_indices.iter().enumerate() {
        let mut v = b_vec[gi];
        for gj in 0..n_atoms {
            if frozen_mask[gj] {
                v -= a_mat[gi * n_atoms + gj] * q_init[gj];
            }
        }
        b_eff[li] = v;
    }

    // Active equality constraints between free atoms
    let active_eq: Vec<(usize, usize)> = eq_pairs
        .iter()
        .filter_map(|&(i, j)| {
            let li = global_to_free[i];
            let lj = global_to_free[j];
            if li < nf && lj < nf && li != lj {
                Some((li, lj))
            } else {
                None
            }
        })
        .collect();

    let n_cons = 1 + active_eq.len();
    let dim = nf + n_cons;

    let mut q = q_init.to_vec();
    let mut iters = 0usize;

    for it in 1..=max_iter {
        iters = it;
        let mut sys = Matrix2D::zeros(dim, dim);
        let mut rhs = vec![0.0f64; dim];

        for (li, &gi) in free_indices.iter().enumerate() {
            for (lj, &gj) in free_indices.iter().enumerate() {
                sys.set(li, lj, a_mat[gi * n_atoms + gj]);
            }
            let a_i = a_restraint[gi];
            if a_i > 0.0 {
                // Standard AMBER / Multiwfn RESP hyperbolic restraint normal-equation term
                let diag_pen = a_i / (q[gi] * q[gi] + b_hyp * b_hyp).sqrt();
                sys.add_assign_at(li, li, diag_pen);
            }
            rhs[li] = b_eff[li];
            // Total charge constraint row/col (nf)
            sys.set(li, nf, 1.0);
            sys.set(nf, li, 1.0);
        }
        rhs[nf] = target_free_charge;

        // Equivalence constraints q_li - q_lj = 0
        for (c_idx, &(li, lj)) in active_eq.iter().enumerate() {
            let row = nf + 1 + c_idx;
            sys.set(li, row, 1.0);
            sys.set(lj, row, -1.0);
            sys.set(row, li, 1.0);
            sys.set(row, lj, -1.0);
            rhs[row] = 0.0;
        }

        let sol = solve_linear_system(&sys, &rhs)?;
        let mut max_dq = 0.0f64;
        for (li, &gi) in free_indices.iter().enumerate() {
            let dq = (sol[li] - q[gi]).abs();
            max_dq = max_dq.max(dq);
            q[gi] = sol[li];
        }
        if max_dq < conv_tol {
            break;
        }
    }

    Ok((q, iters))
}

/// Computes two-stage Merz–Kollman RESP atomic partial charges (Bayly et al., *JPC* **1993**)
/// from a spin-summed total AO density matrix `density_total` (`n_ao * n_ao`, row-major).
pub fn compute_resp_charges(
    mol: &Molecule,
    basis: &BasisSet,
    density_total: &[f64],
    opts: &RespOptions,
) -> Result<RespResult, CalcError> {
    let n_atoms = mol.atoms.len();
    if n_atoms == 0 {
        return Err(CalcError::InvalidMolecule(
            "Cannot compute RESP charges for an empty molecule".into(),
        ));
    }

    // 1. Generate Merz–Kollman Connolly surface points & evaluate exact quantum ESP
    let points = generate_mk_surface_points(mol, opts);
    if points.len() < n_atoms {
        return Err(CalcError::InvalidMolecule(format!(
            "Too few Merz-Kollman ESP grid points ({}) for {n_atoms} atoms",
            points.len()
        )));
    }
    let esp_qm = EspEvaluator::new(mol, basis, density_total)?.potential_at_points(&points)?;

    // 2. Assemble normal-equation matrix A_{kj} = sum_m 1/(r_km r_jm) and RHS B_k = sum_m V_m / r_km
    let mut a_mat = vec![0.0f64; n_atoms * n_atoms];
    let mut b_vec = vec![0.0f64; n_atoms];
    let mut inv_r_buf = vec![0.0f64; n_atoms];
    for (&pt, &v_m) in points.iter().zip(esp_qm.iter()) {
        for (k, atom) in mol.atoms.iter().enumerate() {
            let c = atom.position_bohr;
            let r = ((pt[0] - c[0]).powi(2) + (pt[1] - c[1]).powi(2) + (pt[2] - c[2]).powi(2))
                .sqrt()
                .max(1e-8);
            inv_r_buf[k] = 1.0 / r;
        }
        for k in 0..n_atoms {
            let ik = inv_r_buf[k];
            b_vec[k] += v_m * ik;
            let row = &mut a_mat[k * n_atoms..(k + 1) * n_atoms];
            for j in k..n_atoms {
                row[j] += ik * inv_r_buf[j];
            }
        }
    }
    for k in 0..n_atoms {
        for j in 0..k {
            a_mat[k * n_atoms + j] = a_mat[j * n_atoms + k];
        }
    }

    let total_q = mol.charge as f64;
    let q_zero = vec![total_q / (n_atoms as f64); n_atoms];
    let no_frozen = vec![false; n_atoms];
    let no_restraint = vec![0.0f64; n_atoms];

    // 3. Unrestrained Merz–Kollman ESP charges (initial guess for Stage 1)
    let (mk_esp_charges, _) = solve_resp_stage(
        &a_mat,
        &b_vec,
        n_atoms,
        total_q,
        &no_restraint,
        opts.hyperbolic_b,
        &no_frozen,
        &[],
        &q_zero,
        1,
        opts.conv_tol,
    )?;

    // 4. Stage 1 RESP: restrain all heavy atoms (Z > 1) with a1 = 0.0005, hydrogens unrestrained
    let a_s1: Vec<f64> = mol
        .atoms
        .iter()
        .map(|a| if a.z > 1 { opts.restraint_stage1 } else { 0.0 })
        .collect();
    let (stage1_charges, stage1_iterations) = solve_resp_stage(
        &a_mat,
        &b_vec,
        n_atoms,
        total_q,
        &a_s1,
        opts.hyperbolic_b,
        &no_frozen,
        &[],
        &mk_esp_charges,
        opts.max_iter,
        opts.conv_tol,
    )?;

    // 5. Stage 2 RESP: freeze non-aliphatic atoms, restrain CH2/CH3 carbons with a2 = 0.001,
    //    and enforce equivalent charges on hydrogens bonded to the same CH2/CH3 carbon.
    let (resp_charges, stage2_iterations) = if opts.two_stage {
        let (free_mask, equiv_groups) = detect_stage2_aliphatic_groups(mol);
        if free_mask.iter().any(|&f| f) {
            let frozen_mask: Vec<bool> = free_mask.iter().map(|&f| !f).collect();
            let a_s2: Vec<f64> = mol
                .atoms
                .iter()
                .enumerate()
                .map(|(i, a)| {
                    if free_mask[i] && a.z > 1 {
                        opts.restraint_stage2
                    } else {
                        0.0
                    }
                })
                .collect();
            let mut eq_pairs = Vec::new();
            for grp in &equiv_groups {
                for w in grp.windows(2) {
                    eq_pairs.push((w[0], w[1]));
                }
            }
            solve_resp_stage(
                &a_mat,
                &b_vec,
                n_atoms,
                total_q,
                &a_s2,
                opts.hyperbolic_b,
                &frozen_mask,
                &eq_pairs,
                &stage1_charges,
                opts.max_iter,
                opts.conv_tol,
            )?
        } else {
            (stage1_charges.clone(), 0)
        }
    } else {
        (stage1_charges.clone(), 0)
    };

    // 6. Compute ESP RMSE & RRMS quality metrics
    let mut sq_err = 0.0f64;
    let mut sq_ref = 0.0f64;
    for (&pt, &v_m) in points.iter().zip(esp_qm.iter()) {
        let mut v_fit = 0.0f64;
        for (k, atom) in mol.atoms.iter().enumerate() {
            let c = atom.position_bohr;
            let r = ((pt[0] - c[0]).powi(2) + (pt[1] - c[1]).powi(2) + (pt[2] - c[2]).powi(2))
                .sqrt()
                .max(1e-8);
            v_fit += resp_charges[k] / r;
        }
        let diff = v_fit - v_m;
        sq_err += diff * diff;
        sq_ref += v_m * v_m;
    }
    let esp_rmse_au = (sq_err / (points.len() as f64)).sqrt();
    let esp_rrms = if sq_ref > 1e-30 {
        (sq_err / sq_ref).sqrt()
    } else {
        0.0
    };
    let charge_sum: f64 = resp_charges.iter().sum();

    Ok(RespResult {
        resp_charges,
        stage1_charges,
        mk_esp_charges,
        n_grid_points: points.len(),
        esp_rmse_au,
        esp_rrms,
        charge_sum,
        stage1_iterations,
        stage2_iterations,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use calchem_dft::XcFunctional;
    use calchem_model::{Atom, ScfOptions};
    use calchem_scf::rks;

    #[test]
    fn test_resp_and_cm5_water_and_acetonitrile_conserve_charge() {
        // 1. Water (C2v)
        let h2o = Molecule::new(
            vec![
                Atom::from_angstrom("O", [0.0, 0.0, 0.0]).unwrap(),
                Atom::from_angstrom("H", [0.0, 0.757, 0.586]).unwrap(),
                Atom::from_angstrom("H", [0.0, -0.757, 0.586]).unwrap(),
            ],
            0,
            1,
        );
        let bs = BasisSet::from_name("6-31G(d,p)", &h2o).unwrap();
        let wfn = rks(&h2o, &bs, XcFunctional::B3lyp, GridLevel::Medium, &ScfOptions::default()).unwrap();
        assert!(wfn.converged);

        let cm5 = compute_hirshfeld_and_cm5(&h2o, &bs, &wfn.density_alpha, GridLevel::Medium).unwrap();
        assert!(cm5.charge_sum.abs() < 1e-10, "CM5 sum={}", cm5.charge_sum);
        assert!(cm5.cm5_charges[0] < -0.5 && cm5.cm5_charges[0] > -0.9, "O CM5={}", cm5.cm5_charges[0]);
        assert!((cm5.cm5_charges[1] - cm5.cm5_charges[2]).abs() < 1e-5);

        let resp = compute_resp_charges(&h2o, &bs, &wfn.density_alpha, &RespOptions::default()).unwrap();
        assert!(resp.charge_sum.abs() < 1e-10, "RESP sum={}", resp.charge_sum);
        assert!(resp.resp_charges[0] < -0.6 && resp.resp_charges[0] > -1.0, "O RESP={}", resp.resp_charges[0]);
        assert!((resp.resp_charges[1] - resp.resp_charges[2]).abs() < 1e-3);
        assert!(resp.esp_rrms < 0.15, "RESP RRMS={}", resp.esp_rrms);

        // 2. Acetonitrile (CH3CN) — tests two-stage RESP CH3 equivalence constraints!
        let ch3cn = Molecule::new(
            vec![
                Atom::from_angstrom("C", [0.0, 0.0, -1.179]).unwrap(),
                Atom::from_angstrom("C", [0.0, 0.0, 0.278]).unwrap(),
                Atom::from_angstrom("N", [0.0, 0.0, 1.435]).unwrap(),
                Atom::from_angstrom("H", [1.028, 0.0, -1.547]).unwrap(),
                Atom::from_angstrom("H", [-0.514, 0.890, -1.547]).unwrap(),
                Atom::from_angstrom("H", [-0.514, -0.890, -1.547]).unwrap(),
            ],
            0,
            1,
        );
        let bs2 = BasisSet::from_name("6-31G(d,p)", &ch3cn).unwrap();
        let wfn2 = rks(&ch3cn, &bs2, XcFunctional::B3lyp, GridLevel::Medium, &ScfOptions::default()).unwrap();
        assert!(wfn2.converged);

        let cm5_2 = compute_hirshfeld_and_cm5(&ch3cn, &bs2, &wfn2.density_alpha, GridLevel::Medium).unwrap();
        assert!(cm5_2.charge_sum.abs() < 1e-10);
        assert!(cm5_2.cm5_charges[2] < -0.25, "N CM5={}", cm5_2.cm5_charges[2]);

        let resp2 = compute_resp_charges(&ch3cn, &bs2, &wfn2.density_alpha, &RespOptions::default()).unwrap();
        assert!(resp2.charge_sum.abs() < 1e-10);
        assert!(resp2.stage2_iterations > 0, "Stage 2 should run on CH3CN");
        // All 3 methyl hydrogens MUST be strictly equal after Stage 2!
        assert!((resp2.resp_charges[3] - resp2.resp_charges[4]).abs() < 1e-10);
        assert!((resp2.resp_charges[3] - resp2.resp_charges[5]).abs() < 1e-10);
    }
}
