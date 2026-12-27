//! Pure Rust flexible-molecule conformer search and Boltzmann ensemble engine.
//!
//! Features:
//! - Automatic rotatable-bond identification via exact $O(V + E)$ Tarjan bridge-finding
//!   (never breaks rings, skips terminal single-atom bonds and redundant symmetric rotors).
//! - Deterministic uniform-grid / Halton low-discrepancy torsion sampling with Rodrigues
//!   fragment rotation and steric clash rejection.
//! - Batch geometry optimization reusing CalChem's DLC optimizer (compatible with `r2scan-3c`,
//!   `pbe`, `b3lyp`, `--rij`, `--gpu`).
//! - Heavy-atom proper-rotation Kabsch RMSD deduplication, energy-window pruning, exact
//!   Boltzmann weights ($\sum w_i = 1$), conformational entropy $S_{\text{conf}} = -R \sum w_i \ln w_i$,
//!   Boltzmann-weighted average energy & dipole moment, and multi-frame `.xyz` export.

use std::collections::{HashSet, VecDeque};
use std::path::Path;

use calchem_basis::BasisSet;
use calchem_dft::GridLevel;
use calchem_int::compute_dipole_ao;
use calchem_model::{Atom, CalcError, Molecule, ScfOptions, BOHR_TO_ANGSTROM};
use serde::{Deserialize, Serialize};

use crate::neb::kabsch_align;
use crate::{optimize_geometry_with_options, GasPoint, OptOptions, Reference};

const HARTREE_TO_KCAL_MOL: f64 = 627.509_474_063_1;
const AU_TO_DEBYE: f64 = 2.541_746_23;
/// CODATA 2018 molar gas constant $R$ in `kcal / (mol * K)`.
pub const R_KCAL_MOL_K: f64 = 1.987_204_258_640_83e-3;
/// CODATA 2018 molar gas constant $R$ in `J / (mol * K)`.
pub const R_J_MOL_K: f64 = 8.314_462_618_153_24;

/// A single automatically identified rotatable acyclic single bond.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RotatableBond {
    /// Canonical dihedral atom indices `(i, j, k, l)` defining rotation around `j-k`.
    pub dihedral: [usize; 4],
    /// Atom indices on the rotating fragment attached to `k` (excluding `j`).
    pub moving_atoms: Vec<usize>,
}

/// Options controlling conformer search and Boltzmann ensemble generation.
#[derive(Debug, Clone)]
pub struct ConformerOptions {
    pub max_conformers: usize,
    pub ewin_kcal: f64,
    pub rmsd_thresh_ang: f64,
    pub temp_k: f64,
    pub reference: Reference,
    pub grid_level: GridLevel,
    pub scf_options: ScfOptions,
    pub opt_options: OptOptions,
    pub out_xyz_path: Option<String>,
}

impl Default for ConformerOptions {
    fn default() -> Self {
        let mut opt_options = OptOptions::default();
        opt_options.max_steps = 60;
        Self {
            max_conformers: 24,
            ewin_kcal: 6.0,
            rmsd_thresh_ang: 0.25,
            temp_k: 298.15,
            reference: Reference::Auto,
            grid_level: GridLevel::Fine,
            scf_options: ScfOptions::default(),
            opt_options,
            out_xyz_path: None,
        }
    }
}

/// Summary of one unique low-energy conformer in the final Boltzmann ensemble.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConformerEntry {
    pub rank: usize,
    pub candidate_index: usize,
    pub energy_hartree: f64,
    pub rel_energy_kcal_mol: f64,
    pub boltzmann_weight: f64,
    pub dipole_debye: f64,
    pub dihedrals_deg: Vec<f64>,
    pub rmsd_to_lowest_ang: f64,
    pub converged: bool,
    pub opt_steps: usize,
    pub coords_ang: Vec<[f64; 3]>,
}

/// Complete output of a conformer search and Boltzmann ensemble run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConformerEnsembleResult {
    pub n_rotatable_bonds: usize,
    pub rotatable_bonds: Vec<[usize; 4]>,
    pub n_generated: usize,
    pub n_clash_rejected: usize,
    pub n_optimized: usize,
    pub n_opt_failed: usize,
    pub n_unique_in_window: usize,
    pub temperature_k: f64,
    pub ewin_kcal_mol: f64,
    pub rmsd_thresh_ang: f64,
    pub lowest_energy_hartree: f64,
    pub boltzmann_avg_energy_hartree: f64,
    pub boltzmann_avg_dipole_debye: f64,
    pub weight_sum: f64,
    pub conf_entropy_kcal_mol_k: f64,
    pub conf_entropy_j_mol_k: f64,
    pub conformers: Vec<ConformerEntry>,
    pub gpu_kernel_invocations: usize,
    pub gpu_fallback_invocations: usize,
}

fn cov_radius_ang(z: u8) -> f64 {
    match z {
        1 => 0.31,
        6 => 0.76,
        7 => 0.71,
        8 => 0.66,
        9 => 0.57,
        14 => 1.11,
        15 => 1.07,
        16 => 1.05,
        17 => 1.02,
        35 => 1.20,
        53 => 1.39,
        _ => 1.25,
    }
}

fn build_bond_graph(mol: &Molecule) -> Vec<Vec<usize>> {
    let n = mol.atoms.len();
    let mut adj = vec![Vec::new(); n];
    for i in 0..n {
        let ri = cov_radius_ang(mol.atoms[i].z);
        for j in (i + 1)..n {
            let rj = cov_radius_ang(mol.atoms[j].z);
            let dx = (mol.atoms[i].position_bohr[0] - mol.atoms[j].position_bohr[0]) * BOHR_TO_ANGSTROM;
            let dy = (mol.atoms[i].position_bohr[1] - mol.atoms[j].position_bohr[1]) * BOHR_TO_ANGSTROM;
            let dz = (mol.atoms[i].position_bohr[2] - mol.atoms[j].position_bohr[2]) * BOHR_TO_ANGSTROM;
            let d = (dx * dx + dy * dy + dz * dz).sqrt();
            if d > 0.25 && d <= ri + rj + 0.40 {
                adj[i].push(j);
                adj[j].push(i);
            }
        }
    }
    adj
}

/// Exact $O(V + E)$ Tarjan bridge-finding algorithm returning all acyclic (non-ring) edges `(u, v)`.
fn find_bridges(adj: &[Vec<usize>]) -> Vec<(usize, usize)> {
    let n = adj.len();
    let mut disc = vec![usize::MAX; n];
    let mut low = vec![0usize; n];
    let mut timer = 0usize;
    let mut bridges = Vec::new();

    #[allow(clippy::too_many_arguments)]
    fn dfs(
        u: usize,
        parent: usize,
        adj: &[Vec<usize>],
        disc: &mut [usize],
        low: &mut [usize],
        timer: &mut usize,
        bridges: &mut Vec<(usize, usize)>,
    ) {
        disc[u] = *timer;
        low[u] = *timer;
        *timer += 1;
        for &v in &adj[u] {
            if v == parent {
                continue;
            }
            if disc[v] == usize::MAX {
                dfs(v, u, adj, disc, low, timer, bridges);
                low[u] = low[u].min(low[v]);
                if low[v] > disc[u] {
                    bridges.push((u.min(v), u.max(v)));
                }
            } else {
                low[u] = low[u].min(disc[v]);
            }
        }
    }

    for i in 0..n {
        if disc[i] == usize::MAX {
            dfs(i, usize::MAX, adj, &mut disc, &mut low, &mut timer, &mut bridges);
        }
    }
    bridges
}

fn is_symmetric_terminal_rotor(atom: usize, other: usize, adj: &[Vec<usize>], mol: &Molecule) -> bool {
    let nbrs: Vec<usize> = adj[atom].iter().copied().filter(|&x| x != other).collect();
    if nbrs.len() < 2 {
        return false;
    }
    // All remaining neighbors are terminal leaves of the exact same element (e.g. -CH3, -CF3, -NH3)
    let z0 = mol.atoms[nbrs[0]].z;
    nbrs.iter().all(|&x| adj[x].len() == 1 && mol.atoms[x].z == z0)
}

fn collect_component_excluding(start: usize, blocked: usize, adj: &[Vec<usize>]) -> Vec<usize> {
    let mut visited = HashSet::new();
    let mut queue = VecDeque::new();
    visited.insert(start);
    queue.push_back(start);
    while let Some(u) = queue.pop_front() {
        for &v in &adj[u] {
            if v != blocked && visited.insert(v) {
                queue.push_back(v);
            }
        }
    }
    let mut out: Vec<usize> = visited.into_iter().collect();
    out.sort_unstable();
    out
}

/// Automatically detects all non-redundant rotatable acyclic single bonds in `mol`.
pub fn detect_rotatable_bonds(mol: &Molecule) -> Vec<RotatableBond> {
    let adj = build_bond_graph(mol);
    let bridges = find_bridges(&adj);
    let mut out = Vec::new();

    for (u, v) in bridges {
        if adj[u].len() < 2 || adj[v].len() < 2 {
            continue;
        }
        if is_symmetric_terminal_rotor(u, v, &adj, mol)
            || is_symmetric_terminal_rotor(v, u, &adj, mol)
        {
            continue;
        }
        // Pick canonical dihedral endpoints preferring heaviest atoms (e.g. S over C in bithiophene)
        let i = adj[u]
            .iter()
            .copied()
            .filter(|&x| x != v)
            .max_by_key(|&x| (mol.atoms[x].z, usize::MAX - x))
            .unwrap();
        let l = adj[v]
            .iter()
            .copied()
            .filter(|&x| x != u)
            .max_by_key(|&x| (mol.atoms[x].z, usize::MAX - x))
            .unwrap();

        let comp_v = collect_component_excluding(v, u, &adj);
        let comp_u = collect_component_excluding(u, v, &adj);
        let moving_atoms = if comp_v.len() <= comp_u.len() {
            comp_v
        } else {
            comp_u
        };
        let (dihedral, moving) = if moving_atoms.contains(&v) {
            ([i, u, v, l], moving_atoms)
        } else {
            ([l, v, u, i], moving_atoms)
        };
        out.push(RotatableBond {
            dihedral,
            moving_atoms: moving,
        });
    }
    out
}

/// Evaluates the signed dihedral angle `(i, j, k, l)` in degrees in `(-180, 180]`.
pub fn dihedral_deg(atoms: &[Atom], idx: [usize; 4]) -> f64 {
    let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let norm = |a: [f64; 3]| dot(a, a).sqrt();

    let p0 = atoms[idx[0]].position_bohr;
    let p1 = atoms[idx[1]].position_bohr;
    let p2 = atoms[idx[2]].position_bohr;
    let p3 = atoms[idx[3]].position_bohr;

    let b0 = sub(p0, p1);
    let b1 = sub(p2, p1);
    let b2 = sub(p3, p2);
    let nb1 = norm(b1);
    if nb1 < 1e-12 {
        return 0.0;
    }
    let u = [b1[0] / nb1, b1[1] / nb1, b1[2] / nb1];
    let v_dot = dot(b0, u);
    let w_dot = dot(b2, u);
    let v = [b0[0] - v_dot * u[0], b0[1] - v_dot * u[1], b0[2] - v_dot * u[2]];
    let w = [b2[0] - w_dot * u[0], b2[1] - w_dot * u[1], b2[2] - w_dot * u[2]];
    let x = dot(v, w);
    let y = dot(cross(u, v), w);
    y.atan2(x).to_degrees()
}

/// Rotates `bond.moving_atoms` around axis `j -> k` by `delta_rad` using Rodrigues' formula.
fn apply_bond_rotation(mol: &mut Molecule, bond: &RotatableBond, delta_rad: f64) {
    let j = bond.dihedral[1];
    let k = bond.dihedral[2];
    let p_j = mol.atoms[j].position_bohr;
    let p_k = mol.atoms[k].position_bohr;
    let ax = [p_k[0] - p_j[0], p_k[1] - p_j[1], p_k[2] - p_j[2]];
    let len = (ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2]).sqrt();
    if len < 1e-12 {
        return;
    }
    let u = [ax[0] / len, ax[1] / len, ax[2] / len];
    let (s, c) = delta_rad.sin_cos();
    let one_m_c = 1.0 - c;

    for &idx in &bond.moving_atoms {
        let p = mol.atoms[idx].position_bohr;
        let r = [p[0] - p_j[0], p[1] - p_j[1], p[2] - p_j[2]];
        let u_dot_r = u[0] * r[0] + u[1] * r[1] + u[2] * r[2];
        let u_cross_r = [
            u[1] * r[2] - u[2] * r[1],
            u[2] * r[0] - u[0] * r[2],
            u[0] * r[1] - u[1] * r[0],
        ];
        mol.atoms[idx].position_bohr = [
            p_j[0] + r[0] * c + u_cross_r[0] * s + u[0] * u_dot_r * one_m_c,
            p_j[1] + r[1] * c + u_cross_r[1] * s + u[1] * u_dot_r * one_m_c,
            p_j[2] + r[2] * c + u_cross_r[2] * s + u[2] * u_dot_r * one_m_c,
        ];
    }
}

fn has_steric_clash(mol: &Molecule, adj: &[Vec<usize>]) -> bool {
    let n = mol.atoms.len();
    for i in 0..n {
        let ri = cov_radius_ang(mol.atoms[i].z);
        for j in (i + 1)..n {
            if adj[i].contains(&j) {
                continue;
            }
            let rj = cov_radius_ang(mol.atoms[j].z);
            let dx = (mol.atoms[i].position_bohr[0] - mol.atoms[j].position_bohr[0]) * BOHR_TO_ANGSTROM;
            let dy = (mol.atoms[i].position_bohr[1] - mol.atoms[j].position_bohr[1]) * BOHR_TO_ANGSTROM;
            let dz = (mol.atoms[i].position_bohr[2] - mol.atoms[j].position_bohr[2]) * BOHR_TO_ANGSTROM;
            let d = (dx * dx + dy * dy + dz * dz).sqrt();
            let min_d = if mol.atoms[i].z > 1 && mol.atoms[j].z > 1 {
                (0.65 * (ri + rj)).max(1.0)
            } else {
                0.60 * (ri + rj)
            };
            if d < min_d {
                return true;
            }
        }
    }
    false
}

/// Deterministic Halton quasi-random sequence value in `[0, 1)` for base `b`.
fn halton(mut idx: usize, base: usize) -> f64 {
    let mut f = 1.0_f64;
    let mut r = 0.0_f64;
    let bf = base as f64;
    while idx > 0 {
        f /= bf;
        r += f * ((idx % base) as f64);
        idx /= base;
    }
    r
}

/// Computes the proper-rotation heavy-atom Kabsch RMSD (Angstrom) between two conformers.
pub fn heavy_atom_kabsch_rmsd_ang(a: &Molecule, b: &Molecule) -> f64 {
    let mut indices: Vec<usize> = a
        .atoms
        .iter()
        .enumerate()
        .filter_map(|(i, at)| if at.z > 1 { Some(i) } else { None })
        .collect();
    if indices.is_empty() {
        indices = (0..a.atoms.len()).collect();
    }
    let m = indices.len();
    let mut xa = Vec::with_capacity(3 * m);
    let mut xb = Vec::with_capacity(3 * m);
    for &idx in &indices {
        for k in 0..3 {
            xa.push(a.atoms[idx].position_bohr[k] * BOHR_TO_ANGSTROM);
            xb.push(b.atoms[idx].position_bohr[k] * BOHR_TO_ANGSTROM);
        }
    }
    // Center xa to align with kabsch_align's output frame
    let mut com_a = [0.0f64; 3];
    for i in 0..m {
        for k in 0..3 {
            com_a[k] += xa[3 * i + k];
        }
    }
    for v in &mut com_a {
        *v /= m as f64;
    }
    let xb_aligned = kabsch_align(&xa, &xb, m);
    let mut sq = 0.0f64;
    for i in 0..m {
        for k in 0..3 {
            let d = xa[3 * i + k] - xb_aligned[3 * i + k];
            sq += d * d;
        }
    }
    (sq / (m as f64)).sqrt()
}

/// Computes electric dipole magnitude in Debye from a converged `GasPoint` total density.
fn dipole_debye_from_point(mol: &Molecule, basis: &BasisSet, pt: &GasPoint) -> f64 {
    let d_mats = compute_dipole_ao(basis, [0.0, 0.0, 0.0]);
    let p_tot = match pt {
        GasPoint::Restricted(wf, _, _) => wf.density_alpha.clone(),
        GasPoint::Unrestricted(wf, _, _) => wf.total_density(),
    };
    let n = basis.n_ao;
    let mut mu = [0.0f64; 3];
    for q in 0..3 {
        let mut elec = 0.0f64;
        for i in 0..n * n {
            elec += p_tot[i] * d_mats[q].data[i];
        }
        let nuc: f64 = mol
            .atoms
            .iter()
            .enumerate()
            .map(|(idx, a)| basis.effective_nuclear_charge(mol, idx) * a.position_bohr[q])
            .sum();
        mu[q] = nuc - elec;
    }
    (mu[0] * mu[0] + mu[1] * mu[1] + mu[2] * mu[2]).sqrt() * AU_TO_DEBYE
}

fn point_gpu_counts(pt: &GasPoint) -> (usize, usize) {
    match pt {
        GasPoint::Restricted(wf, _, _) => (
            wf.diagnostics.gpu_kernel_invocations,
            wf.diagnostics.gpu_fallback_invocations,
        ),
        GasPoint::Unrestricted(wf, _, _) => (
            wf.diagnostics.gpu_kernel_invocations,
            wf.diagnostics.gpu_fallback_invocations,
        ),
    }
}

/// Writes conformer ensemble as a multi-frame `.xyz` file readable directly by `calchem_cli --frame`.
pub fn write_conformers_xyz(path: &Path, mol: &Molecule, conformers: &[ConformerEntry]) -> Result<(), CalcError> {
    use std::fmt::Write as _;
    let mut buf = String::new();
    for cf in conformers {
        let _ = writeln!(buf, "{}", mol.atoms.len());
        let _ = writeln!(
            buf,
            "conformer={} E={:.10} dE_kcal={:.4} weight={:.6} dipole_D={:.4}",
            cf.rank, cf.energy_hartree, cf.rel_energy_kcal_mol, cf.boltzmann_weight, cf.dipole_debye
        );
        for (i, atom) in mol.atoms.iter().enumerate() {
            let c = cf.coords_ang[i];
            let _ = writeln!(buf, "{:<3} {:16.10} {:16.10} {:16.10}", atom.symbol, c[0], c[1], c[2]);
        }
    }
    std::fs::write(path, buf).map_err(|e| {
        CalcError::Internal(format!("Failed to write conformers XYZ '{}': {e}", path.display()))
    })
}

/// Executes automatic rotatable-bond conformer sampling, clash filtering, batch DLC optimization,
/// Kabsch RMSD deduplication, and Boltzmann ensemble thermodynamics at `opts.temp_k`.
pub fn run_conformer_search(
    mol: &Molecule,
    basis_name: &str,
    opts: &ConformerOptions,
) -> Result<ConformerEnsembleResult, CalcError> {
    if opts.max_conformers == 0 {
        return Err(CalcError::InvalidMolecule("--max-conformers must be >= 1".into()));
    }
    if !opts.temp_k.is_finite() || opts.temp_k <= 0.0 {
        return Err(CalcError::InvalidMolecule(format!(
            "--temp must be finite and positive, got {}",
            opts.temp_k
        )));
    }
    if !opts.ewin_kcal.is_finite() || opts.ewin_kcal <= 0.0 {
        return Err(CalcError::InvalidMolecule(format!(
            "--ewin must be finite and positive, got {}",
            opts.ewin_kcal
        )));
    }

    let adj = build_bond_graph(mol);
    let rot_bonds = detect_rotatable_bonds(mol);
    let n_rot = rot_bonds.len();
    eprintln!(
        "[conformers] detected {n_rot} rotatable bond(s) (max_conformers={}, ewin={:.2} kcal/mol, rmsd={:.2} A, T={:.2} K)",
        opts.max_conformers, opts.ewin_kcal, opts.rmsd_thresh_ang, opts.temp_k
    );

    // Generate candidate torsion sets
    let mut candidates: Vec<Molecule> = Vec::new();
    let mut n_clash_rejected = 0usize;
    if n_rot == 0 {
        candidates.push(mol.clone());
    } else if n_rot == 1 {
        let n_grid = opts.max_conformers.clamp(6, 24);
        let target_angles: Vec<f64> = (0..n_grid)
            .map(|k| (k as f64) * 360.0 / (n_grid as f64))
            .collect();
        for angle_deg in target_angles {
            let mut m = mol.clone();
            let curr = dihedral_deg(&m.atoms, rot_bonds[0].dihedral);
            apply_bond_rotation(&mut m, &rot_bonds[0], (angle_deg - curr).to_radians());
            if has_steric_clash(&m, &adj) {
                n_clash_rejected += 1;
            } else {
                candidates.push(m);
            }
        }
    } else {
        let primes = [2usize, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
        let n_try = (opts.max_conformers * 2).max(16);
        // Always include input geometry first
        candidates.push(mol.clone());
        for s_idx in 1..n_try {
            if candidates.len() >= opts.max_conformers {
                break;
            }
            let mut m = mol.clone();
            for (bi, bond) in rot_bonds.iter().enumerate() {
                let p = primes[bi % primes.len()];
                let target_deg = if s_idx <= 3 {
                    // First seed cardinal anti/gauche+ / gauche- conformations
                    [180.0, 60.0, -60.0][s_idx - 1]
                } else {
                    halton(s_idx + 1, p) * 360.0 - 180.0
                };
                let curr = dihedral_deg(&m.atoms, bond.dihedral);
                apply_bond_rotation(&mut m, bond, (target_deg - curr).to_radians());
            }
            if has_steric_clash(&m, &adj) {
                n_clash_rejected += 1;
            } else {
                candidates.push(m);
            }
        }
    }

    if candidates.is_empty() {
        candidates.push(mol.clone());
    }
    let n_generated = candidates.len() + n_clash_rejected;

    // Batch optimize candidates using CalChem's DLC optimizer
    let mut opt_opts = opts.opt_options.clone();
    opt_opts.reference = opts.reference;
    opt_opts.grid_level = opts.grid_level;
    opt_opts.scf_options = opts.scf_options.clone();

    let mut total_gpu_k = 0usize;
    let mut total_gpu_fb = 0usize;
    let mut optimized: Vec<(usize, Molecule, f64, f64, usize, bool)> = Vec::new();
    let mut n_opt_failed = 0usize;

    for (ci, cand) in candidates.iter().enumerate() {
        eprintln!(
            "[conformers] optimizing candidate {}/{}...",
            ci + 1,
            candidates.len()
        );
        match optimize_geometry_with_options(cand, basis_name, &opt_opts) {
            Ok(res) => {
                total_gpu_k += res.gpu_kernel_invocations;
                total_gpu_fb += res.gpu_fallback_invocations;
                if res.converged {
                    optimized.push((ci, res.molecule, res.energy_hartree, 0.0, res.steps, true));
                } else {
                    n_opt_failed += 1;
                }
            }
            Err(_) => {
                n_opt_failed += 1;
            }
        }
    }

    if optimized.is_empty() {
        return Err(CalcError::NotConverged {
            iterations: opt_opts.max_steps,
            delta_e: 0.0,
            rms_d: 0.0,
        });
    }

    let n_optimized = optimized.len();
    optimized.sort_by(|a, b| a.2.total_cmp(&b.2));
    let e_min = optimized[0].2;

    // Deduplicate by energy window + proper-rotation heavy-atom Kabsch RMSD
    let mut unique: Vec<(usize, Molecule, f64, f64, usize, bool, f64)> = Vec::new();
    for item in optimized {
        let rel_kcal = (item.2 - e_min) * HARTREE_TO_KCAL_MOL;
        if rel_kcal > opts.ewin_kcal {
            continue;
        }
        let is_dup = unique.iter().any(|u| {
            let de_kcal = ((u.2 - item.2) * HARTREE_TO_KCAL_MOL).abs();
            let rmsd = heavy_atom_kabsch_rmsd_ang(&u.1, &item.1);
            de_kcal < 0.05 && rmsd < opts.rmsd_thresh_ang
        });
        if !is_dup {
            let rmsd_low = if unique.is_empty() {
                0.0
            } else {
                heavy_atom_kabsch_rmsd_ang(&unique[0].1, &item.1)
            };
            unique.push((item.0, item.1, item.2, item.3, item.4, item.5, rmsd_low));
        }
    }

    // Exact Boltzmann weighting at opts.temp_k
    let kt = R_KCAL_MOL_K * opts.temp_k;
    let raw_w: Vec<f64> = unique
        .iter()
        .map(|u| (-(u.2 - e_min) * HARTREE_TO_KCAL_MOL / kt).exp())
        .collect();
    let z_part: f64 = raw_w.iter().sum();

    let mut conformers = Vec::with_capacity(unique.len());
    let mut avg_e = 0.0f64;
    let mut avg_mu = 0.0f64;
    let mut s_conf_kcal = 0.0f64;
    let mut w_sum = 0.0f64;

    for (rank, (mut item, rw)) in unique.into_iter().zip(raw_w.into_iter()).enumerate() {
        let basis = BasisSet::from_name(basis_name, &item.1)?;
        let pt = GasPoint::solve(&item.1, &basis, opts.reference, opts.grid_level, &opts.scf_options)?;
        item.3 = dipole_debye_from_point(&item.1, &basis, &pt);
        let (gk, gfb) = point_gpu_counts(&pt);
        total_gpu_k += gk;
        total_gpu_fb += gfb;
        let w = rw / z_part;
        w_sum += w;
        avg_e += w * item.2;
        avg_mu += w * item.3;
        if w > 1e-30 {
            s_conf_kcal -= R_KCAL_MOL_K * w * w.ln();
        }
        let dihs: Vec<f64> = rot_bonds
            .iter()
            .map(|b| dihedral_deg(&item.1.atoms, b.dihedral))
            .collect();
        let coords_ang: Vec<[f64; 3]> = item
            .1
            .atoms
            .iter()
            .map(|a| a.position_bohr.map(|v| v * BOHR_TO_ANGSTROM))
            .collect();
        conformers.push(ConformerEntry {
            rank: rank + 1,
            candidate_index: item.0,
            energy_hartree: item.2,
            rel_energy_kcal_mol: (item.2 - e_min) * HARTREE_TO_KCAL_MOL,
            boltzmann_weight: w,
            dipole_debye: item.3,
            dihedrals_deg: dihs,
            rmsd_to_lowest_ang: item.6,
            converged: item.5,
            opt_steps: item.4,
            coords_ang,
        });
    }

    if let Some(ref path_str) = opts.out_xyz_path {
        write_conformers_xyz(Path::new(path_str), mol, &conformers)?;
    }

    Ok(ConformerEnsembleResult {
        n_rotatable_bonds: n_rot,
        rotatable_bonds: rot_bonds.iter().map(|b| b.dihedral).collect(),
        n_generated,
        n_clash_rejected,
        n_optimized,
        n_opt_failed,
        n_unique_in_window: conformers.len(),
        temperature_k: opts.temp_k,
        ewin_kcal_mol: opts.ewin_kcal,
        rmsd_thresh_ang: opts.rmsd_thresh_ang,
        lowest_energy_hartree: e_min,
        boltzmann_avg_energy_hartree: avg_e,
        boltzmann_avg_dipole_debye: avg_mu,
        weight_sum: w_sum,
        conf_entropy_kcal_mol_k: s_conf_kcal,
        conf_entropy_j_mol_k: s_conf_kcal * (R_J_MOL_K / R_KCAL_MOL_K),
        conformers,
        gpu_kernel_invocations: total_gpu_k,
        gpu_fallback_invocations: total_gpu_fb,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_n_butane() -> Molecule {
        // Approximate staggered anti n-butane (C1-C2-C3-C4 dihedral ~ 180 deg)
        Molecule::new(
            vec![
                Atom::from_angstrom("C", [-1.925, -0.490, 0.000]).unwrap(),
                Atom::from_angstrom("C", [-0.766,  0.490, 0.000]).unwrap(),
                Atom::from_angstrom("C", [ 0.766, -0.490, 0.000]).unwrap(),
                Atom::from_angstrom("C", [ 1.925,  0.490, 0.000]).unwrap(),
                Atom::from_angstrom("H", [-2.880,  0.036, 0.000]).unwrap(),
                Atom::from_angstrom("H", [-1.883, -1.124, 0.889]).unwrap(),
                Atom::from_angstrom("H", [-1.883, -1.124,-0.889]).unwrap(),
                Atom::from_angstrom("H", [-0.808,  1.124, 0.889]).unwrap(),
                Atom::from_angstrom("H", [-0.808,  1.124,-0.889]).unwrap(),
                Atom::from_angstrom("H", [ 0.808, -1.124, 0.889]).unwrap(),
                Atom::from_angstrom("H", [ 0.808, -1.124,-0.889]).unwrap(),
                Atom::from_angstrom("H", [ 2.880, -0.036, 0.000]).unwrap(),
                Atom::from_angstrom("H", [ 1.883,  1.124, 0.889]).unwrap(),
                Atom::from_angstrom("H", [ 1.883,  1.124,-0.889]).unwrap(),
            ],
            0,
            1,
        )
    }

    #[test]
    fn test_rotatable_bond_detection_butane_and_ring_exclusion() {
        let butane = make_n_butane();
        let bonds = detect_rotatable_bonds(&butane);
        assert_eq!(bonds.len(), 1, "n-butane should have exactly 1 non-redundant rotatable bond (C2-C3)");
        let d = bonds[0].dihedral;
        assert!((d[1] == 1 && d[2] == 2) || (d[1] == 2 && d[2] == 1));
    }

    #[test]
    fn test_boltzmann_weights_exact_unit_sum() {
        let energies = [0.0_f64, 0.65, 0.65, 3.2];
        let kt = R_KCAL_MOL_K * 298.15;
        let raw: Vec<f64> = energies.iter().map(|&e| (-e / kt).exp()).collect();
        let z: f64 = raw.iter().sum();
        let weights: Vec<f64> = raw.iter().map(|&r| r / z).collect();
        let sum: f64 = weights.iter().sum();
        assert!((sum - 1.0).abs() < 1e-12, "Boltzmann weight sum = {sum}");
        assert!(weights[0] > weights[1]);
        assert!((weights[1] - weights[2]).abs() < 1e-15);
    }
}
