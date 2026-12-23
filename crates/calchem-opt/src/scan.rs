//! Constrained geometry optimization and relaxed potential energy surface (PES) scans
//! for bond lengths (2 atoms), valence angles (3 atoms), and proper dihedrals (4 atoms).
//!
//! Uses projected-gradient BFGS with exact Newton manifold projection onto the constraint
//! surface `q(x) = q_target` and adjacent-step MO wavefunction guess reuse.

use calchem_basis::BasisSet;
use calchem_dft::GridLevel;
use calchem_model::{
    CalcError, Molecule, PointCharge, ScfOptions, ANGSTROM_TO_BOHR, BOHR_TO_ANGSTROM,
};
use calchem_scf::InitialGuess;
use serde::{Deserialize, Serialize};
use std::path::Path;

use crate::{coords_from_mol, dot_prod, mol_with_coords, GasPoint, Reference};

const HARTREE_TO_KCAL_MOL: f64 = 627.509_474_063_1;
const DEG_TO_RAD: f64 = std::f64::consts::PI / 180.0;
const RAD_TO_DEG: f64 = 180.0 / std::f64::consts::PI;

/// Specification of a 1D internal-coordinate relaxed PES scan.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum ScanCoordinate {
    /// Bond length scan between 0-based atoms `(i, j)` in Angstrom.
    Bond {
        i: usize,
        j: usize,
        start: f64,
        end: f64,
        steps: usize,
    },
    /// Valence angle scan `(i, j, k)` with vertex `j` in degrees.
    Angle {
        i: usize,
        j: usize,
        k: usize,
        start: f64,
        end: f64,
        steps: usize,
    },
    /// Proper dihedral/torsion scan `(i, j, k, l)` around bond `j-k` in degrees.
    Dihedral {
        i: usize,
        j: usize,
        k: usize,
        l: usize,
        start: f64,
        end: f64,
        steps: usize,
    },
}

impl ScanCoordinate {
    /// Parses CLI scan specification:
    /// - `"bond:i,j:start:end:steps"` (Angstrom, 0-based atom indices)
    /// - `"angle:i,j,k:start:end:steps"` (degrees)
    /// - `"dihedral:i,j,k,l:start:end:steps"` (degrees)
    pub fn parse(spec: &str) -> Result<Self, CalcError> {
        let parts: Vec<&str> = spec.trim().split(':').collect();
        if parts.len() != 5 {
            return Err(CalcError::InvalidMolecule(format!(
                "Invalid --scan-coord '{spec}'; expected kind:indices:start:end:steps"
            )));
        }
        let kind = parts[0].trim().to_ascii_lowercase();
        let idxs: Result<Vec<usize>, _> = parts[1]
            .split(',')
            .map(|s| s.trim().parse::<usize>())
            .collect();
        let idxs = idxs.map_err(|_| {
            CalcError::InvalidMolecule(format!("Invalid atom indices in --scan-coord '{spec}'"))
        })?;
        let start: f64 = parts[2].trim().parse().map_err(|_| {
            CalcError::InvalidMolecule(format!("Invalid start value in --scan-coord '{spec}'"))
        })?;
        let end: f64 = parts[3].trim().parse().map_err(|_| {
            CalcError::InvalidMolecule(format!("Invalid end value in --scan-coord '{spec}'"))
        })?;
        let steps: usize = parts[4].trim().parse().map_err(|_| {
            CalcError::InvalidMolecule(format!("Invalid steps count in --scan-coord '{spec}'"))
        })?;
        if !start.is_finite() || !end.is_finite() || steps < 2 {
            return Err(CalcError::InvalidMolecule(
                "Scan start/end must be finite and steps must be >= 2".into(),
            ));
        }

        match kind.as_str() {
            "bond" | "dist" | "distance" => {
                if idxs.len() != 2 || idxs[0] == idxs[1] {
                    return Err(CalcError::InvalidMolecule(
                        "Bond scan requires 2 distinct atom indices".into(),
                    ));
                }
                Ok(Self::Bond {
                    i: idxs[0],
                    j: idxs[1],
                    start,
                    end,
                    steps,
                })
            }
            "angle" => {
                if idxs.len() != 3
                    || idxs[0] == idxs[1]
                    || idxs[1] == idxs[2]
                    || idxs[0] == idxs[2]
                {
                    return Err(CalcError::InvalidMolecule(
                        "Angle scan requires 3 distinct atom indices".into(),
                    ));
                }
                Ok(Self::Angle {
                    i: idxs[0],
                    j: idxs[1],
                    k: idxs[2],
                    start,
                    end,
                    steps,
                })
            }
            "dihedral" | "torsion" => {
                if idxs.len() != 4 {
                    return Err(CalcError::InvalidMolecule(
                        "Dihedral scan requires 4 distinct atom indices".into(),
                    ));
                }
                for a in 0..4 {
                    for b in (a + 1)..4 {
                        if idxs[a] == idxs[b] {
                            return Err(CalcError::InvalidMolecule(
                                "Dihedral scan requires 4 distinct atom indices".into(),
                            ));
                        }
                    }
                }
                Ok(Self::Dihedral {
                    i: idxs[0],
                    j: idxs[1],
                    k: idxs[2],
                    l: idxs[3],
                    start,
                    end,
                    steps,
                })
            }
            other => Err(CalcError::InvalidMolecule(format!(
                "Unknown scan coordinate kind '{other}'; expected bond, angle, or dihedral"
            ))),
        }
    }

    pub fn unit_label(&self) -> &'static str {
        match self {
            Self::Bond { .. } => "angstrom",
            Self::Angle { .. } | Self::Dihedral { .. } => "deg",
        }
    }

    pub fn target_values_user(&self) -> Vec<f64> {
        let (start, end, steps) = match *self {
            Self::Bond { start, end, steps, .. }
            | Self::Angle { start, end, steps, .. }
            | Self::Dihedral { start, end, steps, .. } => (start, end, steps),
        };
        (0..steps)
            .map(|k| start + (end - start) * (k as f64) / ((steps - 1) as f64))
            .collect()
    }

    fn to_internal(&self, user_val: f64) -> f64 {
        match self {
            Self::Bond { .. } => user_val * ANGSTROM_TO_BOHR,
            Self::Angle { .. } | Self::Dihedral { .. } => user_val * DEG_TO_RAD,
        }
    }

    fn to_user(&self, internal_val: f64) -> f64 {
        match self {
            Self::Bond { .. } => internal_val * BOHR_TO_ANGSTROM,
            Self::Angle { .. } | Self::Dihedral { .. } => internal_val * RAD_TO_DEG,
        }
    }

    fn is_periodic(&self) -> bool {
        matches!(self, Self::Dihedral { .. })
    }

    fn validate_bounds(&self, n_atoms: usize) -> Result<(), CalcError> {
        let ok = match *self {
            Self::Bond { i, j, .. } => i < n_atoms && j < n_atoms,
            Self::Angle { i, j, k, .. } => i < n_atoms && j < n_atoms && k < n_atoms,
            Self::Dihedral { i, j, k, l, .. } => {
                i < n_atoms && j < n_atoms && k < n_atoms && l < n_atoms
            }
        };
        if !ok {
            return Err(CalcError::InvalidMolecule(format!(
                "Scan coordinate atom index out of bounds for molecule with {n_atoms} atoms"
            )));
        }
        Ok(())
    }
}

/// Options for relaxed PES scan.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScanOptions {
    pub coord: ScanCoordinate,
    /// Maximum constrained BFGS iterations per scan point.
    pub max_opt_steps: usize,
    /// Convergence threshold on projected max absolute gradient (Hartree / Bohr).
    pub max_force: f64,
    /// Convergence threshold on projected RMS gradient (Hartree / Bohr).
    pub rms_force: f64,
    /// Maximum Cartesian step size (Bohr).
    pub max_step_bohr: f64,
    #[serde(default)]
    pub reference: Reference,
    #[serde(default)]
    pub grid_level: GridLevel,
    pub scf_options: ScfOptions,
    #[serde(default)]
    pub point_charges: Vec<PointCharge>,
}

/// Single converged (or final) point along a relaxed PES scan.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScanPointResult {
    pub index: usize,
    pub target_value: f64,
    pub actual_value: f64,
    pub energy_hartree: f64,
    pub rel_energy_kcal_mol: f64,
    pub max_proj_force: f64,
    pub rms_proj_force: f64,
    pub opt_steps: usize,
    pub converged: bool,
    pub molecule: Molecule,
    pub gpu_kernels: usize,
    pub gpu_fallbacks: usize,
}

/// Complete relaxed PES scan result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScanResult {
    pub coordinate: ScanCoordinate,
    pub unit: String,
    pub converged: bool,
    pub barrier_kcal_mol: f64,
    pub points: Vec<ScanPointResult>,
    pub total_gpu_kernels: usize,
    pub total_gpu_fallbacks: usize,
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

#[inline]
fn atom_pos(x: &[f64], i: usize) -> [f64; 3] {
    [x[3 * i], x[3 * i + 1], x[3 * i + 2]]
}

#[inline]
fn wrap_pi(mut d: f64) -> f64 {
    while d > std::f64::consts::PI {
        d -= 2.0 * std::f64::consts::PI;
    }
    while d < -std::f64::consts::PI {
        d += 2.0 * std::f64::consts::PI;
    }
    d
}

/// Evaluates the scalar internal coordinate value `q` (Bohr or rad) and its Wilson B-row `dq/dx`.
pub fn eval_scan_coord_and_b(coord: &ScanCoordinate, x: &[f64]) -> (f64, Vec<f64>) {
    let mut b = vec![0.0; x.len()];
    match *coord {
        ScanCoordinate::Bond { i, j, .. } => {
            let ri = atom_pos(x, i);
            let rj = atom_pos(x, j);
            let u = sub3(ri, rj);
            let r = norm3(u).max(1e-12);
            for c in 0..3 {
                let g = u[c] / r;
                b[3 * i + c] = g;
                b[3 * j + c] = -g;
            }
            (r, b)
        }
        ScanCoordinate::Angle { i, j, k, .. } => {
            let ri = atom_pos(x, i);
            let rj = atom_pos(x, j);
            let rk = atom_pos(x, k);
            let u = sub3(ri, rj);
            let v = sub3(rk, rj);
            let lu = norm3(u).max(1e-12);
            let lv = norm3(v).max(1e-12);
            let eu = [u[0] / lu, u[1] / lu, u[2] / lu];
            let ev = [v[0] / lv, v[1] / lv, v[2] / lv];
            let cos_t = dot3(eu, ev).clamp(-1.0, 1.0);
            let theta = cos_t.acos();
            let sin_t = (1.0 - cos_t * cos_t).max(1e-12).sqrt();
            for c in 0..3 {
                let gi = (cos_t * eu[c] - ev[c]) / (lu * sin_t);
                let gk = (cos_t * ev[c] - eu[c]) / (lv * sin_t);
                b[3 * i + c] = gi;
                b[3 * k + c] = gk;
                b[3 * j + c] = -(gi + gk);
            }
            (theta, b)
        }
        ScanCoordinate::Dihedral { i, j, k, l, .. } => {
            let r1 = atom_pos(x, i);
            let r2 = atom_pos(x, j);
            let r3 = atom_pos(x, k);
            let r4 = atom_pos(x, l);
            let b1 = sub3(r2, r1);
            let b2 = sub3(r3, r2);
            let b3 = sub3(r4, r3);
            let b2_len = norm3(b2).max(1e-12);
            let b2_u = [b2[0] / b2_len, b2[1] / b2_len, b2[2] / b2_len];
            let n1 = cross3(b1, b2);
            let n2 = cross3(b2, b3);
            let n1_sq = dot3(n1, n1).max(1e-18);
            let n2_sq = dot3(n2, n2).max(1e-18);
            let m1 = cross3(n1, b2_u);
            let phi = (-dot3(m1, n2)).atan2(dot3(n1, n2));

            // Analytical Blondel & Karplus (1996) torsion derivatives
            let d1 = [
                -b2_len * n1[0] / n1_sq,
                -b2_len * n1[1] / n1_sq,
                -b2_len * n1[2] / n1_sq,
            ];
            let d4 = [
                b2_len * n2[0] / n2_sq,
                b2_len * n2[1] / n2_sq,
                b2_len * n2[2] / n2_sq,
            ];
            let c1 = dot3(b1, b2) / (b2_len * b2_len);
            let c3 = dot3(b3, b2) / (b2_len * b2_len);
            for c in 0..3 {
                b[3 * i + c] = d1[c];
                b[3 * l + c] = d4[c];
                b[3 * j + c] = (c1 - 1.0) * d1[c] - c3 * d4[c];
                b[3 * k + c] = (c3 - 1.0) * d4[c] - c1 * d1[c];
            }
            (phi, b)
        }
    }
}

/// Projects coordinates onto `q(x) = q_target` using iterative Newton updates along the B-row.
fn project_to_constraint(coord: &ScanCoordinate, x: &mut [f64], target: f64) {
    for _ in 0..25 {
        let (q, b) = eval_scan_coord_and_b(coord, x);
        let diff = if coord.is_periodic() {
            wrap_pi(q - target)
        } else {
            q - target
        };
        if diff.abs() < 1e-10 {
            break;
        }
        let b2 = dot_prod(&b, &b);
        if b2 < 1e-16 {
            break;
        }
        let alpha = diff / b2;
        for c in 0..x.len() {
            x[c] -= alpha * b[c];
        }
    }
}

/// Generates a clean initial geometry for a dihedral step by rotating the connected component
/// containing atom `l` around the `j-k` bond axis using Rodrigues' rotation formula.
fn rotate_dihedral_fragment(mol: &Molecule, x: &mut [f64], j: usize, k: usize, l: usize, delta_rad: f64) {
    let n = mol.atoms.len();
    // Build covalent connectivity graph excluding edge (j, k)
    let mut adj = vec![Vec::<usize>::new(); n];
    for a in 0..n {
        for b in (a + 1)..n {
            if (a == j && b == k) || (a == k && b == j) {
                continue;
            }
            let r = norm3(sub3(atom_pos(x, a), atom_pos(x, b)));
            let r_cut = if mol.atoms[a].z == 1 || mol.atoms[b].z == 1 {
                1.45 * ANGSTROM_TO_BOHR
            } else {
                1.95 * ANGSTROM_TO_BOHR
            };
            if r <= r_cut {
                adj[a].push(b);
                adj[b].push(a);
            }
        }
    }
    // BFS from l (without crossing j)
    let mut visited = vec![false; n];
    let mut stack = vec![l];
    visited[l] = true;
    while let Some(u) = stack.pop() {
        for &v in &adj[u] {
            if !visited[v] && v != j {
                visited[v] = true;
                stack.push(v);
            }
        }
    }
    // If graph remained connected (ring), fall back to Newton manifold projection
    if visited[j] {
        return;
    }

    let rj = atom_pos(x, j);
    let rk = atom_pos(x, k);
    let axis = sub3(rk, rj);
    let len = norm3(axis);
    if len < 1e-12 {
        return;
    }
    let u = [axis[0] / len, axis[1] / len, axis[2] / len];
    let cos_d = delta_rad.cos();
    let sin_d = delta_rad.sin();

    for a in 0..n {
        if !visited[a] || a == k {
            continue;
        }
        let p = sub3(atom_pos(x, a), rk);
        let u_cross_p = cross3(u, p);
        let u_dot_p = dot3(u, p);
        for c in 0..3 {
            x[3 * a + c] = rk[c] + p[c] * cos_d + u_cross_p[c] * sin_d + u[c] * u_dot_p * (1.0 - cos_d);
        }
    }
}

fn eval_eg(
    template: &Molecule,
    x: &[f64],
    basis_name: &str,
    opts: &ScanOptions,
    guess: Option<&InitialGuess>,
) -> Result<(f64, Vec<f64>, InitialGuess, usize, usize), CalcError> {
    let mol = mol_with_coords(template, x);
    let basis = BasisSet::from_name(basis_name, &mol)?;
    let pt = GasPoint::solve_with_guess_and_charges(
        &mol,
        &basis,
        opts.reference,
        opts.grid_level,
        &opts.scf_options,
        guess,
        &opts.point_charges,
    )?;
    let summary = pt.summary();
    let e = pt.energy();
    let next_guess = pt.mo_guess();
    let (g_res, _) = pt.gradient_with_charges_and_telemetry(
        &mol,
        &basis,
        opts.scf_options.use_gpu,
        &opts.point_charges,
    )?;
    let mut g_flat = Vec::with_capacity(x.len());
    for row in &g_res.gradient {
        g_flat.extend_from_slice(row);
    }
    Ok((
        e,
        g_flat,
        next_guess,
        summary.diagnostics.gpu_kernel_invocations + g_res.gpu_kernel_invocations,
        summary.diagnostics.gpu_fallback_invocations + g_res.gpu_fallback_invocations,
    ))
}

fn project_vec_orth(v: &[f64], b: &[f64]) -> Vec<f64> {
    let b2 = dot_prod(b, b);
    if b2 < 1e-16 {
        return v.to_vec();
    }
    let scale = dot_prod(v, b) / b2;
    v.iter().zip(b.iter()).map(|(&vi, &bi)| vi - scale * bi).collect()
}

/// Runs a relaxed 1D PES scan using projected-gradient BFGS with exact constraint projection.
pub fn run_relaxed_scan(
    mol: &Molecule,
    basis_name: &str,
    opts: &ScanOptions,
) -> Result<ScanResult, CalcError> {
    opts.coord.validate_bounds(mol.atoms.len())?;
    let targets = opts.coord.target_values_user();
    let mut x = coords_from_mol(mol);
    let dim = x.len();
    let mut prev_guess: Option<InitialGuess> = None;
    let mut points = Vec::with_capacity(targets.len());
    let mut total_gk = 0usize;
    let mut total_gf = 0usize;
    let mut all_conv = true;

    for (idx, &target_user) in targets.iter().enumerate() {
        let target_int = opts.coord.to_internal(target_user);

        // Clean rigid pre-rotation for dihedral scans before Newton projection
        if let ScanCoordinate::Dihedral { j, k, l, .. } = opts.coord {
            let (cur_q, _) = eval_scan_coord_and_b(&opts.coord, &x);
            let delta = wrap_pi(target_int - cur_q);
            if delta.abs() > 1e-5 {
                rotate_dihedral_fragment(mol, &mut x, j, k, l, delta);
            }
        }
        project_to_constraint(&opts.coord, &mut x, target_int);

        // Reset inverse Hessian to identity for each scan point
        let mut h_inv = vec![0.0f64; dim * dim];
        for i in 0..dim {
            h_inv[i * dim + i] = 1.0;
        }
        let mut prev_x: Option<Vec<f64>> = None;
        let mut prev_gp: Option<Vec<f64>> = None;
        let mut pt_gk = 0usize;
        let mut pt_gf = 0usize;
        let mut pt_conv = false;
        let mut e_cur = 0.0;
        let mut max_pf = 0.0;
        let mut rms_pf = 0.0;
        let mut steps_taken = 0usize;

        for step in 0..=opts.max_opt_steps {
            steps_taken = step;
            let (e, g, next_g, gk, gf) = eval_eg(mol, &x, basis_name, opts, prev_guess.as_ref())?;
            e_cur = e;
            prev_guess = Some(next_g);
            pt_gk += gk;
            pt_gf += gf;

            let (_, b) = eval_scan_coord_and_b(&opts.coord, &x);
            let gp = project_vec_orth(&g, &b);
            max_pf = gp.iter().map(|v| v.abs()).fold(0.0, f64::max);
            rms_pf = (dot_prod(&gp, &gp) / (dim as f64)).sqrt();

            if max_pf <= opts.max_force && rms_pf <= opts.rms_force {
                pt_conv = true;
                break;
            }
            if step == opts.max_opt_steps {
                break;
            }

            // BFGS update on projected gradients
            if let (Some(px), Some(pgp)) = (&prev_x, &prev_gp) {
                let s: Vec<f64> = (0..dim).map(|c| x[c] - px[c]).collect();
                let y: Vec<f64> = (0..dim).map(|c| gp[c] - pgp[c]).collect();
                let sy = dot_prod(&s, &y);
                let ss = dot_prod(&s, &s);
                if sy > 1e-10 && ss > 1e-16 {
                    let rho = 1.0 / sy;
                    let mut hy = vec![0.0; dim];
                    for r in 0..dim {
                        let mut acc = 0.0;
                        for c in 0..dim {
                            acc += h_inv[r * dim + c] * y[c];
                        }
                        hy[r] = acc;
                    }
                    let yhy = dot_prod(&y, &hy);
                    let fac = (1.0 + rho * yhy) * rho;
                    for r in 0..dim {
                        for c in 0..dim {
                            h_inv[r * dim + c] +=
                                fac * s[r] * s[c] - rho * (hy[r] * s[c] + s[r] * hy[c]);
                        }
                    }
                }
            }

            prev_x = Some(x.clone());
            prev_gp = Some(gp.clone());

            // Quasi-Newton step projected orthogonally to constraint B-row
            let mut d = vec![0.0; dim];
            for r in 0..dim {
                let mut acc = 0.0;
                for c in 0..dim {
                    acc -= h_inv[r * dim + c] * gp[c];
                }
                d[r] = acc;
            }
            let mut d_orth = project_vec_orth(&d, &b);
            if dot_prod(&d_orth, &gp) >= 0.0 {
                d_orth = gp.iter().map(|v| -v).collect();
            }
            let d_norm = dot_prod(&d_orth, &d_orth).sqrt();
            if d_norm > opts.max_step_bohr && d_norm > 1e-16 {
                let sc = opts.max_step_bohr / d_norm;
                for v in &mut d_orth {
                    *v *= sc;
                }
            }
            for c in 0..dim {
                x[c] += d_orth[c];
            }
            project_to_constraint(&opts.coord, &mut x, target_int);
        }

        if !pt_conv {
            all_conv = false;
        }
        let (actual_int, _) = eval_scan_coord_and_b(&opts.coord, &x);
        total_gk += pt_gk;
        total_gf += pt_gf;

        points.push(ScanPointResult {
            index: idx,
            target_value: target_user,
            actual_value: opts.coord.to_user(actual_int),
            energy_hartree: e_cur,
            rel_energy_kcal_mol: 0.0,
            max_proj_force: max_pf,
            rms_proj_force: rms_pf,
            opt_steps: steps_taken,
            converged: pt_conv,
            molecule: mol_with_coords(mol, &x),
            gpu_kernels: pt_gk,
            gpu_fallbacks: pt_gf,
        });
    }

    let e_min = points
        .iter()
        .map(|p| p.energy_hartree)
        .fold(f64::INFINITY, f64::min);
    let e_max = points
        .iter()
        .map(|p| p.energy_hartree)
        .fold(f64::NEG_INFINITY, f64::max);
    for p in &mut points {
        p.rel_energy_kcal_mol = (p.energy_hartree - e_min) * HARTREE_TO_KCAL_MOL;
    }

    Ok(ScanResult {
        unit: opts.coord.unit_label().to_string(),
        coordinate: opts.coord.clone(),
        converged: all_conv,
        barrier_kcal_mol: (e_max - e_min) * HARTREE_TO_KCAL_MOL,
        points,
        total_gpu_kernels: total_gk,
        total_gpu_fallbacks: total_gf,
    })
}

/// Writes the converged PES scan trajectory as a multi-frame XYZ file in Angstroms.
pub fn write_scan_xyz(path: &Path, result: &ScanResult) -> Result<(), CalcError> {
    let mut out = String::new();
    for p in &result.points {
        out.push_str(&format!("{}\n", p.molecule.atoms.len()));
        out.push_str(&format!(
            "step={} q={:.4} {} E={:.10} Eh rel={:.4} kcal/mol conv={}\n",
            p.index, p.actual_value, result.unit, p.energy_hartree, p.rel_energy_kcal_mol, p.converged
        ));
        for a in &p.molecule.atoms {
            out.push_str(&format!(
                "{:<2} {:16.10} {:16.10} {:16.10}\n",
                a.symbol,
                a.position_bohr[0] * BOHR_TO_ANGSTROM,
                a.position_bohr[1] * BOHR_TO_ANGSTROM,
                a.position_bohr[2] * BOHR_TO_ANGSTROM
            ));
        }
    }
    std::fs::write(path, out)
        .map_err(|e| CalcError::Internal(format!("Failed to write scan XYZ '{}': {e}", path.display())))
}

/// Writes the PES scan energy curve as CSV.
pub fn write_scan_csv(path: &Path, result: &ScanResult) -> Result<(), CalcError> {
    let mut out = format!(
        "step,target_{u},actual_{u},energy_hartree,rel_energy_kcal_mol,max_proj_force,opt_steps,converged\n",
        u = result.unit
    );
    for p in &result.points {
        out.push_str(&format!(
            "{},{:.6},{:.6},{:.12},{:.6},{:.6e},{},{}\n",
            p.index,
            p.target_value,
            p.actual_value,
            p.energy_hartree,
            p.rel_energy_kcal_mol,
            p.max_proj_force,
            p.opt_steps,
            p.converged
        ));
    }
    std::fs::write(path, out)
        .map_err(|e| CalcError::Internal(format!("Failed to write scan CSV '{}': {e}", path.display())))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_scan_coord_variants() {
        let b = ScanCoordinate::parse("bond:0,1:1.0:2.0:6").unwrap();
        assert_eq!(b.target_values_user().len(), 6);
        let d = ScanCoordinate::parse("dihedral:0,1,2,3:0:180:7").unwrap();
        assert_eq!(d.unit_label(), "deg");
        assert_eq!(d.target_values_user()[3], 90.0);
        assert!(ScanCoordinate::parse("dihedral:0,1,1,3:0:180:5").is_err());
    }

    #[test]
    fn dihedral_b_row_matches_central_fd() {
        let x = vec![
            0.0, 1.5, 0.0,
            0.0, 0.0, 0.0,
            2.6, 0.0, 0.0,
            2.6, 1.2, 1.1,
        ];
        let coord = ScanCoordinate::Dihedral {
            i: 0,
            j: 1,
            k: 2,
            l: 3,
            start: 0.0,
            end: 180.0,
            steps: 2,
        };
        let (_, b) = eval_scan_coord_and_b(&coord, &x);
        let h = 1e-6;
        for c in 0..x.len() {
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[c] += h;
            xm[c] -= h;
            let (qp, _) = eval_scan_coord_and_b(&coord, &xp);
            let (qm, _) = eval_scan_coord_and_b(&coord, &xm);
            let fd = wrap_pi(qp - qm) / (2.0 * h);
            assert!((b[c] - fd).abs() < 1e-8, "mismatch at {c}: analytic={} fd={}", b[c], fd);
        }
    }
}
