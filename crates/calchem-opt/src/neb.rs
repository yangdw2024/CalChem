//! Image-Dependent Pair Potential (IDPP) interpolation, Climbing-Image Nudged Elastic Band
//! (CI-NEB), and automatic NEB-TS transition-state search with P-RFO refinement and analytical
//! Hessian frequency verification.
//!
//! References:
//! - Smidstrup, Pedersen, Stokbro & Jónsson, *J. Chem. Phys.* **140**, 214106 (2014) [IDPP]
//! - Henkelman, Uberuaga & Jónsson, *J. Chem. Phys.* **113**, 9901 (2000) [CI-NEB]
//! - Henkelman & Jónsson, *J. Chem. Phys.* **113**, 9978 (2000) [Improved Tangent]
//! - Bitzek, Koskinen, Gähler, Moseler & Gumbsch, *Phys. Rev. Lett.* **97**, 170201 (2006) [FIRE]

use calchem_basis::BasisSet;
use calchem_dft::GridLevel;
use calchem_model::{
    CalcError, Molecule, PointCharge, ScfOptions, BOHR_TO_ANGSTROM,
};
use calchem_scf::InitialGuess;
use calchem_vib::{compute_frequencies_and_thermo, FreqOptions, HessianMode, VibMethod};
use serde::{Deserialize, Serialize};
use std::path::Path;

use crate::{
    coords_from_mol, dot_prod, mol_with_coords, search_transition_state, GasPoint, Reference,
    TsOptions, TsResult,
};

const HARTREE_TO_KCAL_MOL: f64 = 627.509_474_063_1;

/// Configuration options for CI-NEB and NEB-TS reaction-path searches.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NebOptions {
    /// Total number of images including both fixed endpoints (must be >= 3).
    pub n_images: usize,
    /// Maximum number of FIRE optimization iterations for the elastic band.
    pub max_iter: usize,
    /// Spring constant in atomic units (Hartree / Bohr^2).
    pub spring_k: f64,
    /// Convergence threshold on max absolute NEB force component (Hartree / Bohr).
    pub max_force: f64,
    /// Convergence threshold on RMS NEB force (Hartree / Bohr).
    pub rms_force: f64,
    /// Force threshold to activate the climbing image (Hartree / Bohr).
    pub ci_threshold: f64,
    /// Maximum per-image Cartesian step length (Bohr).
    pub max_step_bohr: f64,
    /// Initial FIRE time step (atomic-like optimization step).
    pub fire_dt_init: f64,
    /// Whether to run IDPP optimization on the initial interpolated path.
    pub use_idpp: bool,
    /// Whether to run the climbing image (CI-NEB).
    pub climbing_image: bool,
    /// If `true`, align product onto reactant via Kabsch rotation before interpolation.
    pub align_product: bool,
    /// If `true` (NEB-TS), hand off the climbing image to P-RFO + analytical frequency check.
    pub run_ts_refinement: bool,
    /// Optional checkpoint file path written after each NEB iteration.
    #[serde(default)]
    pub checkpoint_path: Option<String>,
    /// SCF / DFT reference level.
    #[serde(default)]
    pub reference: Reference,
    /// DFT quadrature grid level.
    #[serde(default)]
    pub grid_level: GridLevel,
    /// Hessian mode for NEB-TS refinement and frequency verification.
    #[serde(default)]
    pub hessian_mode: HessianMode,
    /// SCF solver options (including `--gpu`, `--rij`, etc.).
    pub scf_options: ScfOptions,
    /// Optional external MM point charges for electrostatic-embedding QM/MM paths.
    #[serde(default)]
    pub point_charges: Vec<PointCharge>,
}

impl Default for NebOptions {
    fn default() -> Self {
        let mut scf_opts = ScfOptions::default();
        scf_opts.conv_energy = 1e-10;
        scf_opts.conv_density = 1e-9;
        Self {
            n_images: 7,
            max_iter: 80,
            spring_k: 0.1,
            max_force: 1.5e-3,
            rms_force: 8.0e-4,
            ci_threshold: 0.02,
            max_step_bohr: 0.2,
            fire_dt_init: 0.1,
            use_idpp: true,
            climbing_image: true,
            align_product: true,
            run_ts_refinement: false,
            checkpoint_path: None,
            reference: Reference::Auto,
            grid_level: GridLevel::Medium,
            hessian_mode: HessianMode::Auto,
            scf_options: scf_opts,
            point_charges: Vec::new(),
        }
    }
}

/// Snapshot of one NEB iteration for checkpoint/resume.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NebCheckpoint {
    pub iteration: usize,
    pub images: Vec<Vec<f64>>,
    pub velocities: Vec<Vec<f64>>,
    pub energies: Vec<f64>,
    pub gradients: Vec<Vec<f64>>,
    pub ci_active: bool,
    pub fire_dt: f64,
    pub fire_alpha: f64,
    pub fire_n_pos: usize,
}

/// Per-image summary in the final converged (or last) NEB path.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NebImageSummary {
    pub index: usize,
    pub molecule: Molecule,
    pub energy_hartree: f64,
    pub rel_energy_kcal_mol: f64,
    pub reaction_coord_bohr: f64,
    pub is_climbing_image: bool,
}

/// Per-iteration diagnostic record for CI-NEB.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NebIterRecord {
    pub iteration: usize,
    pub max_neb_force: f64,
    pub rms_neb_force: f64,
    pub climbing_index: usize,
    pub ci_active: bool,
    pub barrier_forward_kcal_mol: f64,
    pub total_gpu_kernels: usize,
    pub total_gpu_fallbacks: usize,
}

/// Complete output of a CI-NEB or NEB-TS run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NebResult {
    pub converged: bool,
    pub iterations: usize,
    pub images: Vec<NebImageSummary>,
    pub climbing_image_index: usize,
    pub neb_barrier_forward_kcal_mol: f64,
    pub neb_barrier_reverse_kcal_mol: f64,
    pub history: Vec<NebIterRecord>,
    pub total_gpu_kernels: usize,
    pub total_gpu_fallbacks: usize,
    /// Optional P-RFO refined transition state (populated when `run_ts_refinement == true`).
    pub ts_result: Option<TsResult>,
    /// Imaginary frequencies (cm^-1, negative values) from post-TS analytical Hessian check.
    pub ts_imaginary_frequencies_cm: Vec<f64>,
    /// Count of imaginary modes from post-TS analytical Hessian check (`1` confirms a true TS).
    pub ts_n_imag: Option<usize>,
    /// Forward activation barrier from refined TS relative to reactant (kcal/mol).
    pub ts_barrier_forward_kcal_mol: Option<f64>,
    /// Reverse activation barrier from refined TS relative to product (kcal/mol).
    pub ts_barrier_reverse_kcal_mol: Option<f64>,
}

fn pairwise_distances(coords: &[f64], n_atoms: usize) -> Vec<f64> {
    let mut dists = Vec::with_capacity(n_atoms * (n_atoms - 1) / 2);
    for i in 0..n_atoms {
        for j in (i + 1)..n_atoms {
            let dx = coords[3 * i] - coords[3 * j];
            let dy = coords[3 * i + 1] - coords[3 * j + 1];
            let dz = coords[3 * i + 2] - coords[3 * j + 2];
            dists.push((dx * dx + dy * dy + dz * dz).sqrt());
        }
    }
    dists
}

/// Removes center-of-mass translation and applies Kabsch optimal rotation to align `prod` to `react`.
pub fn kabsch_align(react: &[f64], prod: &[f64], n_atoms: usize) -> Vec<f64> {
    if n_atoms == 0 {
        return Vec::new();
    }
    let mut com_r = [0.0; 3];
    let mut com_p = [0.0; 3];
    for i in 0..n_atoms {
        for c in 0..3 {
            com_r[c] += react[3 * i + c];
            com_p[c] += prod[3 * i + c];
        }
    }
    let inv_n = 1.0 / (n_atoms as f64);
    for c in 0..3 {
        com_r[c] *= inv_n;
        com_p[c] *= inv_n;
    }

    // Build 3x3 covariance matrix H = P_c^T * R_c
    let mut h = [[0.0f64; 3]; 3];
    for i in 0..n_atoms {
        let p = [
            prod[3 * i] - com_p[0],
            prod[3 * i + 1] - com_p[1],
            prod[3 * i + 2] - com_p[2],
        ];
        let r = [
            react[3 * i] - com_r[0],
            react[3 * i + 1] - com_r[1],
            react[3 * i + 2] - com_r[2],
        ];
        for a in 0..3 {
            for b in 0..3 {
                h[a][b] += p[a] * r[b];
            }
        }
    }

    // Horn (1987) exact quaternion Kabsch rotation using calchem_tensor::eigh_sym (zero extra deps)
    let sxx = h[0][0]; let sxy = h[0][1]; let sxz = h[0][2];
    let syx = h[1][0]; let syy = h[1][1]; let syz = h[1][2];
    let szx = h[2][0]; let szy = h[2][1]; let szz = h[2][2];

    let mut n_mat = calchem_tensor::Matrix2D::zeros(4, 4);
    let entries = [
        [sxx + syy + szz, syz - szy,       szx - sxz,       sxy - syx],
        [syz - szy,       sxx - syy - szz, sxy + syx,       szx + sxz],
        [szx - sxz,       sxy + syx,      -sxx + syy - szz, syz + szy],
        [sxy - syx,       szx + sxz,       syz + szy,      -sxx - syy + szz],
    ];
    for i in 0..4 {
        for j in 0..4 {
            n_mat.set(i, j, entries[i][j]);
        }
    }
    let (evals, evecs) = match calchem_tensor::eigh_sym(&n_mat, 100, 1e-14) {
        Ok(res) => res,
        Err(_) => return prod.to_vec(),
    };
    let best_col = evals
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(3);
    let qw = evecs.get(0, best_col);
    let qx = evecs.get(1, best_col);
    let qy = evecs.get(2, best_col);
    let qz = evecs.get(3, best_col);
    let q_norm = (qw * qw + qx * qx + qy * qy + qz * qz).sqrt();
    if !q_norm.is_finite() || q_norm < 1e-12 {
        let mut out = vec![0.0; 3 * n_atoms];
        for i in 0..n_atoms {
            for a in 0..3 {
                out[3 * i + a] = prod[3 * i + a] - com_p[a] + com_r[a];
            }
        }
        return out;
    }
    let (qw, qx, qy, qz) = (qw / q_norm, qx / q_norm, qy / q_norm, qz / q_norm);

    // Rotation matrix from unit quaternion (w, x, y, z)
    let rot = [
        [
            1.0 - 2.0 * (qy * qy + qz * qz),
            2.0 * (qx * qy - qz * qw),
            2.0 * (qx * qz + qy * qw),
        ],
        [
            2.0 * (qx * qy + qz * qw),
            1.0 - 2.0 * (qx * qx + qz * qz),
            2.0 * (qy * qz - qx * qw),
        ],
        [
            2.0 * (qx * qz - qy * qw),
            2.0 * (qy * qz + qx * qw),
            1.0 - 2.0 * (qx * qx + qy * qy),
        ],
    ];

    let mut out = vec![0.0; 3 * n_atoms];
    for i in 0..n_atoms {
        let p = [
            prod[3 * i] - com_p[0],
            prod[3 * i + 1] - com_p[1],
            prod[3 * i + 2] - com_p[2],
        ];
        for a in 0..3 {
            out[3 * i + a] = rot[a][0] * p[0] + rot[a][1] * p[1] + rot[a][2] * p[2] + com_r[a];
        }
    }
    out
}

/// Evaluates the IDPP objective `S` and its Cartesian gradient `dS/dR` for one image.
fn idpp_energy_and_gradient(
    coords: &[f64],
    target_dists: &[f64],
    n_atoms: usize,
) -> (f64, Vec<f64>) {
    let mut e = 0.0;
    let mut grad = vec![0.0; 3 * n_atoms];
    let mut idx = 0usize;
    for i in 0..n_atoms {
        for j in (i + 1)..n_atoms {
            let d_t = target_dists[idx];
            idx += 1;
            let dx = coords[3 * i] - coords[3 * j];
            let dy = coords[3 * i + 1] - coords[3 * j + 1];
            let dz = coords[3 * i + 2] - coords[3 * j + 2];
            let r2 = (dx * dx + dy * dy + dz * dz).max(1e-6);
            let r = r2.sqrt();
            let diff = r - d_t;
            // Weight w = r^-4
            let w = 1.0 / (r2 * r2);
            e += w * diff * diff;
            // d/dr [ r^-4 * (r - d_t)^2 ] = -4 r^-5 (r - d_t)^2 + 2 r^-4 (r - d_t)
            let de_dr = 2.0 * diff * (r - 2.0 * diff) / (r2 * r2 * r);
            let fac = de_dr / r;
            let gx = fac * dx;
            let gy = fac * dy;
            let gz = fac * dz;
            grad[3 * i] += gx;
            grad[3 * i + 1] += gy;
            grad[3 * i + 2] += gz;
            grad[3 * j] -= gx;
            grad[3 * j + 1] -= gy;
            grad[3 * j + 2] -= gz;
        }
    }
    (e, grad)
}

/// Generates an initial reaction path using linear interpolation followed by optional IDPP
/// pair-potential optimization for each interior image.
pub fn interpolate_idpp_path(
    react: &[f64],
    prod: &[f64],
    n_atoms: usize,
    n_images: usize,
    use_idpp: bool,
) -> Vec<Vec<f64>> {
    let dim = 3 * n_atoms;
    let d_r = pairwise_distances(react, n_atoms);
    let d_p = pairwise_distances(prod, n_atoms);
    let mut images = Vec::with_capacity(n_images);

    for k in 0..n_images {
        let f = (k as f64) / ((n_images - 1) as f64);
        let mut img = vec![0.0; dim];
        for c in 0..dim {
            img[c] = (1.0 - f) * react[c] + f * prod[c];
        }
        if use_idpp && k > 0 && k + 1 < n_images && n_atoms >= 3 {
            // Break collinear/coplanar symmetry when linear interpolation passes an atom through another
            let arch = 0.8 * (std::f64::consts::PI * f).sin();
            for i in 0..n_atoms {
                let mut too_close = false;
                for j in 0..n_atoms {
                    if i == j {
                        continue;
                    }
                    let dx = img[3 * i] - img[3 * j];
                    let dy = img[3 * i + 1] - img[3 * j + 1];
                    let dz = img[3 * i + 2] - img[3 * j + 2];
                    if (dx * dx + dy * dy + dz * dz).sqrt() < 0.7 {
                        too_close = true;
                        break;
                    }
                }
                if too_close {
                    // Find a perpendicular direction to the overall molecular axis
                    let mut axis = [
                        react[3 * ((i + 1) % n_atoms)] - react[3 * i],
                        react[3 * ((i + 1) % n_atoms) + 1] - react[3 * i + 1],
                        react[3 * ((i + 1) % n_atoms) + 2] - react[3 * i + 2],
                    ];
                    let al = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
                    if al > 1e-6 {
                        axis = [axis[0] / al, axis[1] / al, axis[2] / al];
                    } else {
                        axis = [0.0, 0.0, 1.0];
                    }
                    let ref_v = if axis[0].abs() < 0.8 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
                    let px = axis[1] * ref_v[2] - axis[2] * ref_v[1];
                    let py = axis[2] * ref_v[0] - axis[0] * ref_v[2];
                    let pz = axis[0] * ref_v[1] - axis[1] * ref_v[0];
                    let pl = (px * px + py * py + pz * pz).sqrt().max(1e-12);
                    img[3 * i] += arch * (px / pl);
                    img[3 * i + 1] += arch * (py / pl);
                    img[3 * i + 2] += arch * (pz / pl);
                }
            }
            let target: Vec<f64> = d_r
                .iter()
                .zip(d_p.iter())
                .map(|(&a, &b)| (1.0 - f) * a + f * b)
                .collect();
            let mut step_len = 0.05;
            for _ in 0..200 {
                let (e0, g) = idpp_energy_and_gradient(&img, &target, n_atoms);
                let gnorm = dot_prod(&g, &g).sqrt();
                if gnorm < 1e-4 {
                    break;
                }
                let mut accepted = false;
                let mut trial = vec![0.0; dim];
                for _ in 0..8 {
                    for c in 0..dim {
                        trial[c] = img[c] - step_len * (g[c] / gnorm);
                    }
                    let (e1, _) = idpp_energy_and_gradient(&trial, &target, n_atoms);
                    if e1 < e0 {
                        img.copy_from_slice(&trial);
                        step_len = (step_len * 1.2).min(0.1);
                        accepted = true;
                        break;
                    }
                    step_len *= 0.5;
                }
                if !accepted || step_len < 1e-6 {
                    break;
                }
            }
        }
        images.push(img);
    }
    images
}

/// Henkelman & Jónsson (2000) improved energy-weighted tangent vector for interior image `i`.
fn improved_tangent(
    r_prev: &[f64],
    r_cur: &[f64],
    r_next: &[f64],
    e_prev: f64,
    e_cur: f64,
    e_next: f64,
) -> Vec<f64> {
    let dim = r_cur.len();
    let mut tau_plus = vec![0.0; dim];
    let mut tau_minus = vec![0.0; dim];
    for c in 0..dim {
        tau_plus[c] = r_next[c] - r_cur[c];
        tau_minus[c] = r_cur[c] - r_prev[c];
    }
    let mut tau = if e_next > e_cur && e_cur > e_prev {
        tau_plus
    } else if e_next < e_cur && e_cur < e_prev {
        tau_minus
    } else {
        let de_max = (e_next - e_cur).abs().max((e_prev - e_cur).abs());
        let de_min = (e_next - e_cur).abs().min((e_prev - e_cur).abs());
        let (w_plus, w_minus) = if e_next > e_prev {
            (de_max, de_min)
        } else {
            (de_min, de_max)
        };
        (0..dim)
            .map(|c| w_plus * tau_plus[c] + w_minus * tau_minus[c])
            .collect()
    };
    let nrm = dot_prod(&tau, &tau).sqrt();
    if nrm > 1e-15 {
        for v in &mut tau {
            *v /= nrm;
        }
    }
    tau
}

/// Computes the NEB force on every interior image (`1..n_images-1`).
fn compute_neb_forces(
    images: &[Vec<f64>],
    energies: &[f64],
    gradients: &[Vec<f64>],
    spring_k: f64,
    climbing_idx: usize,
    ci_active: bool,
) -> Vec<Vec<f64>> {
    let n_img = images.len();
    let dim = images[0].len();
    let mut forces = vec![vec![0.0; dim]; n_img];

    for i in 1..(n_img - 1) {
        let tau = improved_tangent(
            &images[i - 1],
            &images[i],
            &images[i + 1],
            energies[i - 1],
            energies[i],
            energies[i + 1],
        );
        let g = &gradients[i];
        let g_dot_tau = dot_prod(g, &tau);

        if ci_active && i == climbing_idx {
            // Climbing image: invert true force along tangent, zero spring force
            for c in 0..dim {
                forces[i][c] = -g[c] + 2.0 * g_dot_tau * tau[c];
            }
        } else {
            let mut d_next_sq = 0.0;
            let mut d_prev_sq = 0.0;
            for c in 0..dim {
                let dp = images[i + 1][c] - images[i][c];
                let dm = images[i][c] - images[i - 1][c];
                d_next_sq += dp * dp;
                d_prev_sq += dm * dm;
            }
            let f_spring = spring_k * (d_next_sq.sqrt() - d_prev_sq.sqrt());
            for c in 0..dim {
                let f_perp = -g[c] + g_dot_tau * tau[c];
                forces[i][c] = f_perp + f_spring * tau[c];
            }
        }
    }
    forces
}

fn eval_image(
    template: &Molecule,
    coords: &[f64],
    basis_name: &str,
    opts: &NebOptions,
    guess: Option<&InitialGuess>,
) -> Result<(f64, Vec<f64>, InitialGuess, usize, usize), CalcError> {
    let mol = mol_with_coords(template, coords);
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
    let mut g_flat = Vec::with_capacity(coords.len());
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

/// Runs a CI-NEB (and optional NEB-TS) search connecting `reactant` and `product`.
pub fn run_neb(
    reactant: &Molecule,
    product: &Molecule,
    basis_name: &str,
    opts: &NebOptions,
    resume_checkpoint: Option<&NebCheckpoint>,
) -> Result<NebResult, CalcError> {
    let n_atoms = reactant.atoms.len();
    if n_atoms == 0 || product.atoms.len() != n_atoms {
        return Err(CalcError::InvalidMolecule(
            "NEB reactant and product must have the same non-zero atom count".into(),
        ));
    }
    for i in 0..n_atoms {
        if reactant.atoms[i].z != product.atoms[i].z {
            return Err(CalcError::InvalidMolecule(format!(
                "NEB atom ordering mismatch at index {i}: reactant Z={} vs product Z={}",
                reactant.atoms[i].z, product.atoms[i].z
            )));
        }
    }
    if opts.n_images < 3 {
        return Err(CalcError::InvalidMolecule(
            "NEB requires at least 3 images (--nimages >= 3)".into(),
        ));
    }

    let dim = 3 * n_atoms;
    let mut total_gpu_kernels = 0usize;
    let mut total_gpu_fallbacks = 0usize;

    let (mut images, mut velocities, mut energies, mut gradients, mut ci_active, mut fire_dt, mut fire_alpha, mut fire_n_pos, start_iter) =
        if let Some(ckpt) = resume_checkpoint {
            if ckpt.images.len() != opts.n_images {
                return Err(CalcError::InvalidMolecule(format!(
                    "NEB checkpoint image count ({}) does not match requested n_images ({})",
                    ckpt.images.len(),
                    opts.n_images
                )));
            }
            (
                ckpt.images.clone(),
                ckpt.velocities.clone(),
                ckpt.energies.clone(),
                ckpt.gradients.clone(),
                ckpt.ci_active,
                ckpt.fire_dt,
                ckpt.fire_alpha,
                ckpt.fire_n_pos,
                ckpt.iteration + 1,
            )
        } else {
            let r_coords = coords_from_mol(reactant);
            let p_raw = coords_from_mol(product);
            let p_coords = if opts.align_product {
                kabsch_align(&r_coords, &p_raw, n_atoms)
            } else {
                p_raw
            };
            let imgs = interpolate_idpp_path(&r_coords, &p_coords, n_atoms, opts.n_images, opts.use_idpp);
            let vels = vec![vec![0.0; dim]; opts.n_images];
            let ens = vec![0.0; opts.n_images];
            let grads = vec![vec![0.0; dim]; opts.n_images];
            (imgs, vels, ens, grads, false, opts.fire_dt_init, 0.1f64, 0usize, 0usize)
        };

    let mut guesses: Vec<Option<InitialGuess>> = vec![None; opts.n_images];

    // Evaluate endpoints once when starting fresh
    if resume_checkpoint.is_none() {
        for &end_idx in &[0usize, opts.n_images - 1] {
            let (e, g, mg, gk, gf) = eval_image(reactant, &images[end_idx], basis_name, opts, None)?;
            energies[end_idx] = e;
            gradients[end_idx] = g;
            guesses[end_idx] = Some(mg);
            total_gpu_kernels += gk;
            total_gpu_fallbacks += gf;
        }
        // Evaluate interior images using left neighbor MO guess on iteration 0
        for i in 1..(opts.n_images - 1) {
            let seed = guesses[i - 1].as_ref();
            let (e, g, mg, gk, gf) = eval_image(reactant, &images[i], basis_name, opts, seed)?;
            energies[i] = e;
            gradients[i] = g;
            guesses[i] = Some(mg);
            total_gpu_kernels += gk;
            total_gpu_fallbacks += gf;
        }
    }

    let dt_max = opts.fire_dt_init * 4.0;
    let f_inc = 1.1;
    let f_dec = 0.5;
    let alpha_start = 0.1;
    let f_alpha = 0.99;
    let n_min = 5usize;

    let mut history = Vec::new();
    let mut converged = false;
    let mut climbing_idx = 1usize;
    let mut last_iter = start_iter;

    for iter in start_iter..=opts.max_iter {
        last_iter = iter;
        // Identify highest-energy interior image
        climbing_idx = (1..(opts.n_images - 1))
            .max_by(|&a, &b| energies[a].total_cmp(&energies[b]))
            .unwrap_or(1);

        let neb_forces = compute_neb_forces(
            &images,
            &energies,
            &gradients,
            opts.spring_k,
            climbing_idx,
            ci_active,
        );

        let mut max_f = 0.0f64;
        let mut sum_f2 = 0.0f64;
        let mut n_dof = 0usize;
        for i in 1..(opts.n_images - 1) {
            for &fv in &neb_forces[i] {
                let af = fv.abs();
                if af > max_f {
                    max_f = af;
                }
                sum_f2 += fv * fv;
                n_dof += 1;
            }
        }
        let rms_f = if n_dof > 0 { (sum_f2 / (n_dof as f64)).sqrt() } else { 0.0 };
        let barrier_fwd = (energies[climbing_idx] - energies[0]) * HARTREE_TO_KCAL_MOL;

        history.push(NebIterRecord {
            iteration: iter,
            max_neb_force: max_f,
            rms_neb_force: rms_f,
            climbing_index: climbing_idx,
            ci_active,
            barrier_forward_kcal_mol: barrier_fwd,
            total_gpu_kernels,
            total_gpu_fallbacks,
        });

        if let Some(ref ckpt_path) = opts.checkpoint_path {
            let ckpt = NebCheckpoint {
                iteration: iter,
                images: images.clone(),
                velocities: velocities.clone(),
                energies: energies.clone(),
                gradients: gradients.clone(),
                ci_active,
                fire_dt,
                fire_alpha,
                fire_n_pos,
            };
            if let Ok(json) = serde_json::to_string_pretty(&ckpt) {
                let _ = std::fs::write(ckpt_path, json);
            }
        }

        if opts.climbing_image && !ci_active && (max_f < opts.ci_threshold || iter >= 3) {
            ci_active = true;
            // Reset velocities softly when activating climbing image
            for v in &mut velocities {
                v.fill(0.0);
            }
            fire_alpha = alpha_start;
            fire_n_pos = 0;
            continue;
        }

        if (ci_active || !opts.climbing_image) && max_f <= opts.max_force && rms_f <= opts.rms_force {
            converged = true;
            break;
        }
        if iter == opts.max_iter {
            break;
        }

        // FIRE velocity & position update across all interior images together
        let mut power = 0.0;
        let mut f_norm_sq = 0.0;
        let mut v_norm_sq = 0.0;
        for i in 1..(opts.n_images - 1) {
            for c in 0..dim {
                power += neb_forces[i][c] * velocities[i][c];
                f_norm_sq += neb_forces[i][c] * neb_forces[i][c];
                v_norm_sq += velocities[i][c] * velocities[i][c];
            }
        }
        let f_norm = f_norm_sq.sqrt();
        let v_norm = v_norm_sq.sqrt();
        if f_norm > 1e-16 {
            for i in 1..(opts.n_images - 1) {
                for c in 0..dim {
                    velocities[i][c] = (1.0 - fire_alpha) * velocities[i][c]
                        + fire_alpha * (neb_forces[i][c] / f_norm) * v_norm;
                }
            }
        }
        if power > 0.0 {
            fire_n_pos += 1;
            if fire_n_pos > n_min {
                fire_dt = (fire_dt * f_inc).min(dt_max);
                fire_alpha *= f_alpha;
            }
        } else {
            fire_n_pos = 0;
            fire_dt *= f_dec;
            fire_alpha = alpha_start;
            for i in 1..(opts.n_images - 1) {
                velocities[i].fill(0.0);
            }
        }

        // Semi-implicit Euler step with per-image step cap
        for i in 1..(opts.n_images - 1) {
            let mut step = vec![0.0; dim];
            for c in 0..dim {
                velocities[i][c] += fire_dt * neb_forces[i][c];
                step[c] = fire_dt * velocities[i][c];
            }
            let step_len = dot_prod(&step, &step).sqrt();
            if step_len > opts.max_step_bohr && step_len > 1e-16 {
                let s = opts.max_step_bohr / step_len;
                for c in 0..dim {
                    step[c] *= s;
                }
            }
            for c in 0..dim {
                images[i][c] += step[c];
            }
        }

        // Re-evaluate all interior images with per-image MO guess reuse
        for i in 1..(opts.n_images - 1) {
            let (e, g, mg, gk, gf) =
                eval_image(reactant, &images[i], basis_name, opts, guesses[i].as_ref())?;
            energies[i] = e;
            gradients[i] = g;
            guesses[i] = Some(mg);
            total_gpu_kernels += gk;
            total_gpu_fallbacks += gf;
        }
    }

    // Build path summary
    let mut s_coord = 0.0;
    let mut image_summaries = Vec::with_capacity(opts.n_images);
    for i in 0..opts.n_images {
        if i > 0 {
            let mut d2 = 0.0;
            for c in 0..dim {
                let d = images[i][c] - images[i - 1][c];
                d2 += d * d;
            }
            s_coord += d2.sqrt();
        }
        image_summaries.push(NebImageSummary {
            index: i,
            molecule: mol_with_coords(reactant, &images[i]),
            energy_hartree: energies[i],
            rel_energy_kcal_mol: (energies[i] - energies[0]) * HARTREE_TO_KCAL_MOL,
            reaction_coord_bohr: s_coord,
            is_climbing_image: i == climbing_idx,
        });
    }

    let neb_barrier_fwd = (energies[climbing_idx] - energies[0]) * HARTREE_TO_KCAL_MOL;
    let neb_barrier_rev =
        (energies[climbing_idx] - energies[opts.n_images - 1]) * HARTREE_TO_KCAL_MOL;

    // Optional NEB-TS P-RFO refinement + analytical Hessian frequency check
    let mut ts_result = None;
    let mut ts_imag_freqs = Vec::new();
    let mut ts_n_imag = None;
    let mut ts_barrier_fwd = None;
    let mut ts_barrier_rev = None;

    if opts.run_ts_refinement {
        let seed_mol = mol_with_coords(reactant, &images[climbing_idx]);
        let ts_opts = TsOptions {
            max_steps: 60,
            max_force: 3e-4,
            rms_force: 1.5e-4,
            max_displacement: 1.2e-3,
            trust_radius_bohr: 0.1,
            mode_index: None,
            recalc_hessian_interval: 0,
            reference: opts.reference,
            grid_level: opts.grid_level,
            hessian_mode: opts.hessian_mode,
            scf_options: opts.scf_options.clone(),
        };
        let ts_res = search_transition_state(&seed_mol, basis_name, &ts_opts)?;

        let vib_method = match opts.reference.resolve(&ts_res.molecule) {
            Reference::Rhf | Reference::Auto => VibMethod::Rhf,
            Reference::Uhf => VibMethod::Uhf,
            Reference::Rks(xc) => VibMethod::Rks(xc),
            Reference::Uks(xc) | Reference::DftAuto(xc) => VibMethod::Uks(xc),
        };
        let freq_opts = FreqOptions {
            step_bohr: 0.001,
            grid_level: opts.grid_level,
            temperature_k: 298.15,
            pressure_pa: 101325.0,
            symmetry_number: None,
            scf_options: opts.scf_options.clone(),
            solvation: None,
            hessian_mode: opts.hessian_mode,
        };
        let freq_res =
            compute_frequencies_and_thermo(&ts_res.molecule, basis_name, vib_method, &freq_opts)?;
        for m in &freq_res.vibrational_analysis.modes {
            if m.is_imaginary {
                ts_imag_freqs.push(m.frequency_cm);
            }
        }
        ts_n_imag = Some(ts_imag_freqs.len());
        ts_barrier_fwd = Some((ts_res.energy_hartree - energies[0]) * HARTREE_TO_KCAL_MOL);
        ts_barrier_rev =
            Some((ts_res.energy_hartree - energies[opts.n_images - 1]) * HARTREE_TO_KCAL_MOL);
        ts_result = Some(ts_res);
    }

    Ok(NebResult {
        converged,
        iterations: last_iter,
        images: image_summaries,
        climbing_image_index: climbing_idx,
        neb_barrier_forward_kcal_mol: neb_barrier_fwd,
        neb_barrier_reverse_kcal_mol: neb_barrier_rev,
        history,
        total_gpu_kernels,
        total_gpu_fallbacks,
        ts_result,
        ts_imaginary_frequencies_cm: ts_imag_freqs,
        ts_n_imag,
        ts_barrier_forward_kcal_mol: ts_barrier_fwd,
        ts_barrier_reverse_kcal_mol: ts_barrier_rev,
    })
}

/// Writes an NEB reaction path as a multi-frame XYZ trajectory in Angstroms.
pub fn write_neb_path_xyz(path: &Path, result: &NebResult) -> Result<(), CalcError> {
    let mut out = String::new();
    for img in &result.images {
        out.push_str(&format!("{}\n", img.molecule.atoms.len()));
        let tag = if img.is_climbing_image { " [CI]" } else { "" };
        out.push_str(&format!(
            "image={} E={:.10} Eh rel={:.4} kcal/mol s={:.4} Bohr{}\n",
            img.index, img.energy_hartree, img.rel_energy_kcal_mol, img.reaction_coord_bohr, tag
        ));
        for a in &img.molecule.atoms {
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
        .map_err(|e| CalcError::Internal(format!("Failed to write NEB trajectory '{}': {e}", path.display())))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kabsch_align_recovers_rotated_translated_coords() {
        let r = vec![0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.5, 0.0];
        // Rotate 90 deg around Z and translate by (+5, -3, +2)
        let p = vec![5.0, -3.0, 2.0, 5.0, -1.0, 2.0, 3.5, -3.0, 2.0];
        let aligned = kabsch_align(&r, &p, 3);
        for c in 0..r.len() {
            assert!((aligned[c] - r[c]).abs() < 1e-10);
        }
    }

    #[test]
    fn idpp_interpolation_produces_smooth_interior_images() {
        let r = vec![0.0, 0.0, 0.0, 2.0, 0.0, 0.0, -1.5, 1.0, 0.0];
        let p = vec![0.0, 0.0, 0.0, 2.0, 0.0, 0.0, -1.5, -1.0, 0.0];
        let path = interpolate_idpp_path(&r, &p, 3, 5, true);
        assert_eq!(path.len(), 5);
        assert_eq!(path[0], r);
        assert_eq!(path[4], p);
        // Midpoint image should avoid colliding atom 2 onto atom 0
        let dx = path[2][6] - path[2][0];
        let dy = path[2][7] - path[2][1];
        let dz = path[2][8] - path[2][2];
        assert!((dx * dx + dy * dy + dz * dz).sqrt() > 1.0);
    }

    #[test]
    fn improved_tangent_normalized_and_ci_inverts_parallel_force() {
        let images = vec![
            vec![0.0, 0.0, 0.0],
            vec![1.0, 0.0, 0.0],
            vec![2.0, 0.0, 0.0],
        ];
        let energies = vec![-1.0, 0.0, -0.5];
        let grads = vec![
            vec![0.0, 0.0, 0.0],
            vec![0.2, 0.3, 0.0],
            vec![0.0, 0.0, 0.0],
        ];
        let forces = compute_neb_forces(&images, &energies, &grads, 0.1, 1, true);
        // Tangent is along +x; CI force = -g + 2(g.tau)tau = (+0.2, -0.3, 0)
        assert!((forces[1][0] - 0.2).abs() < 1e-12);
        assert!((forces[1][1] + 0.3).abs() < 1e-12);
    }

    #[test]
    fn collinear_hcn_hnc_idpp_stays_finite_and_avoids_collision() {
        let r = vec![0.0, 0.0, 0.0, 0.0, 0.0, 2.18, 0.0, 0.0, -2.01];
        let p_raw = vec![0.0, 0.0, 0.0, 0.0, 0.0, 2.21, 0.0, 0.0, 4.09];
        let p = kabsch_align(&r, &p_raw, 3);
        assert!(p.iter().all(|v| v.is_finite()));
        let path = interpolate_idpp_path(&r, &p, 3, 7, true);
        for img in &path {
            assert!(img.iter().all(|v| v.is_finite()));
            for i in 0..3 {
                for j in (i + 1)..3 {
                    let dx = img[3 * i] - img[3 * j];
                    let dy = img[3 * i + 1] - img[3 * j + 1];
                    let dz = img[3 * i + 2] - img[3 * j + 2];
                    assert!((dx * dx + dy * dy + dz * dz).sqrt() > 0.5);
                }
            }
        }
    }
}
