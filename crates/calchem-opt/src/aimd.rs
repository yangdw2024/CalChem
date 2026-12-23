//! Lightweight Born-Oppenheimer Ab Initio Molecular Dynamics (AIMD).
//!
//! Supports:
//! - **NVE** (microcanonical Velocity-Verlet)
//! - **NVT** (canonical Bussi–Donadio–Parrinello CSVR stochastic velocity rescaling thermostat;
//!   *J. Chem. Phys.* **126**, 014101, 2007)
//!
//! Features adjacent-step MO wavefunction guess reuse, real-time `.xyz` trajectory writing,
//! and GPU acceleration telemetry.

use calchem_basis::BasisSet;
use calchem_dft::GridLevel;
use calchem_model::{
    CalcError, Molecule, PointCharge, ScfOptions, BOHR_TO_ANGSTROM,
};
use calchem_scf::InitialGuess;
use calchem_vib::masses::atomic_mass_amu;
use serde::{Deserialize, Serialize};
use std::io::Write;
use std::path::Path;

use crate::{coords_from_mol, mol_with_coords, GasPoint, Reference};

/// 1 atomic mass unit (amu) in electron masses (`m_e`).
const AMU_TO_ME: f64 = 1822.888_486_209;
/// 1 femtosecond in atomic units of time (`hbar / E_h`).
const FS_TO_AU_TIME: f64 = 41.341_373_335_182_114;
/// Boltzmann constant in atomic units (`E_h / K`).
const KB_AU: f64 = 3.166_811_563_455_6e-6;

/// Statistical ensemble for BO-AIMD propagation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AimdEnsemble {
    #[default]
    Nve,
    Nvt,
}

impl AimdEnsemble {
    pub fn from_name(name: &str) -> Result<Self, CalcError> {
        match name.trim().to_ascii_lowercase().as_str() {
            "nve" => Ok(Self::Nve),
            "nvt" => Ok(Self::Nvt),
            other => Err(CalcError::InvalidMolecule(format!(
                "Unknown AIMD ensemble '{other}'; expected nve or nvt"
            ))),
        }
    }
}

/// Configuration options for Born-Oppenheimer AIMD.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AimdOptions {
    pub steps: usize,
    /// Integration time step in femtoseconds (e.g. `0.5`).
    pub dt_fs: f64,
    pub ensemble: AimdEnsemble,
    /// Target temperature in Kelvin (used for initial velocity sampling and NVT thermostat).
    pub temperature_k: f64,
    /// CSVR thermostat relaxation time constant in femtoseconds (NVT only).
    pub thermostat_tau_fs: f64,
    /// Deterministic PRNG seed for reproducible initial velocities and CSVR noise.
    pub seed: u64,
    /// Optional real-time `.xyz` trajectory output path.
    #[serde(default)]
    pub traj_xyz_path: Option<String>,
    #[serde(default)]
    pub reference: Reference,
    #[serde(default)]
    pub grid_level: GridLevel,
    pub scf_options: ScfOptions,
    #[serde(default)]
    pub point_charges: Vec<PointCharge>,
}

impl Default for AimdOptions {
    fn default() -> Self {
        let mut scf_opts = ScfOptions::default();
        scf_opts.conv_energy = 1e-9;
        scf_opts.conv_density = 1e-8;
        Self {
            steps: 50,
            dt_fs: 0.5,
            ensemble: AimdEnsemble::Nve,
            temperature_k: 300.0,
            thermostat_tau_fs: 25.0,
            seed: 42,
            traj_xyz_path: None,
            reference: Reference::Auto,
            grid_level: GridLevel::Medium,
            scf_options: scf_opts,
            point_charges: Vec::new(),
        }
    }
}

/// Per-step telemetry record for AIMD.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AimdStepRecord {
    pub step: usize,
    pub time_fs: f64,
    pub potential_energy_hartree: f64,
    pub kinetic_energy_hartree: f64,
    pub total_energy_hartree: f64,
    pub drift_hartree: f64,
    pub temperature_k: f64,
    pub scf_iterations: usize,
    pub gpu_kernels: usize,
    pub gpu_fallbacks: usize,
}

/// Final summary and full trajectory time series of an AIMD run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AimdResult {
    pub ensemble: AimdEnsemble,
    pub steps_completed: usize,
    pub dt_fs: f64,
    pub target_temperature_k: f64,
    pub initial_total_energy_hartree: f64,
    pub final_total_energy_hartree: f64,
    pub max_abs_drift_hartree: f64,
    pub mean_temperature_k: f64,
    pub total_gpu_kernels: usize,
    pub total_gpu_fallbacks: usize,
    pub final_molecule: Molecule,
    pub history: Vec<AimdStepRecord>,
}

/// Lightweight deterministic PRNG (SplitMix64 + Box-Muller Gaussian).
struct Rng {
    state: u64,
    spare: Option<f64>,
}

impl Rng {
    fn new(seed: u64) -> Self {
        Self { state: seed, spare: None }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_uniform(&mut self) -> f64 {
        // Strictly in (0, 1)
        let u = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        u.max(1e-15).min(1.0 - 1e-15)
    }

    fn next_normal(&mut self) -> f64 {
        if let Some(s) = self.spare.take() {
            return s;
        }
        let u1 = self.next_uniform();
        let u2 = self.next_uniform();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        self.spare = Some(r * theta.sin());
        r * theta.cos()
    }
}

fn kinetic_energy(vel: &[f64], masses_au: &[f64]) -> f64 {
    let mut ke = 0.0;
    for (i, &m) in masses_au.iter().enumerate() {
        let vx = vel[3 * i];
        let vy = vel[3 * i + 1];
        let vz = vel[3 * i + 2];
        ke += 0.5 * m * (vx * vx + vy * vy + vz * vz);
    }
    ke
}

fn remove_com_velocity(vel: &mut [f64], masses_au: &[f64]) {
    let n = masses_au.len();
    if n < 2 {
        return;
    }
    let mut total_m = 0.0;
    let mut p_com = [0.0; 3];
    for (i, &m) in masses_au.iter().enumerate() {
        total_m += m;
        for c in 0..3 {
            p_com[c] += m * vel[3 * i + c];
        }
    }
    for c in 0..3 {
        p_com[c] /= total_m;
    }
    for i in 0..n {
        for c in 0..3 {
            vel[3 * i + c] -= p_com[c];
        }
    }
}

fn sample_initial_velocities(masses_au: &[f64], temp_k: f64, rng: &mut Rng) -> Vec<f64> {
    let n = masses_au.len();
    let mut vel = vec![0.0; 3 * n];
    if temp_k <= 0.0 {
        return vel;
    }
    for (i, &m) in masses_au.iter().enumerate() {
        let sigma = (KB_AU * temp_k / m).sqrt();
        for c in 0..3 {
            vel[3 * i + c] = sigma * rng.next_normal();
        }
    }
    remove_com_velocity(&mut vel, masses_au);
    let n_dof = if n >= 2 { 3 * n - 3 } else { 3 };
    let ke = kinetic_energy(&vel, masses_au);
    let ke_target = 0.5 * (n_dof as f64) * KB_AU * temp_k;
    if ke > 1e-18 {
        let scale = (ke_target / ke).sqrt();
        for v in &mut vel {
            *v *= scale;
        }
    }
    vel
}

/// Bussi–Donadio–Parrinello (2007) CSVR kinetic energy rescaling factor.
fn csvr_rescale_factor(ke: f64, target_ke: f64, n_dof: usize, dt_au: f64, tau_au: f64, rng: &mut Rng) -> f64 {
    if ke <= 1e-18 || target_ke <= 1e-18 || tau_au <= 0.0 {
        return 1.0;
    }
    let c = (-dt_au / tau_au).exp();
    let r1 = rng.next_normal();
    let mut sum_r2 = 0.0;
    for _ in 1..n_dof {
        let r = rng.next_normal();
        sum_r2 += r * r;
    }
    let nf = n_dof as f64;
    let ratio = target_ke / (nf * ke);
    let alpha_sq = c
        + ratio * (1.0 - c) * (sum_r2 + r1 * r1)
        + 2.0 * (c * (1.0 - c) * ratio).sqrt() * r1;
    alpha_sq.max(0.0).sqrt()
}

fn eval_bo_step(
    template: &Molecule,
    coords: &[f64],
    basis_name: &str,
    opts: &AimdOptions,
    guess: Option<&InitialGuess>,
) -> Result<(f64, Vec<f64>, InitialGuess, usize, usize, usize), CalcError> {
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
        summary.iterations,
        summary.diagnostics.gpu_kernel_invocations + g_res.gpu_kernel_invocations,
        summary.diagnostics.gpu_fallback_invocations + g_res.gpu_fallback_invocations,
    ))
}

fn append_xyz_frame(
    file: &mut Option<std::fs::File>,
    mol: &Molecule,
    step: usize,
    time_fs: f64,
    e_pot: f64,
    e_kin: f64,
    temp_k: f64,
) -> Result<(), CalcError> {
    if let Some(f) = file.as_mut() {
        writeln!(f, "{}", mol.atoms.len())
            .and_then(|_| {
                writeln!(
                    f,
                    "step={} t={:.3} fs Epot={:.10} Eh Ekin={:.10} Eh Etot={:.10} Eh T={:.2} K",
                    step,
                    time_fs,
                    e_pot,
                    e_kin,
                    e_pot + e_kin,
                    temp_k
                )
            })
            .and_then(|_| {
                for a in &mol.atoms {
                    writeln!(
                        f,
                        "{:<2} {:16.10} {:16.10} {:16.10}",
                        a.symbol,
                        a.position_bohr[0] * BOHR_TO_ANGSTROM,
                        a.position_bohr[1] * BOHR_TO_ANGSTROM,
                        a.position_bohr[2] * BOHR_TO_ANGSTROM
                    )?;
                }
                f.flush()
            })
            .map_err(|e| CalcError::Internal(format!("Failed writing AIMD XYZ frame: {e}")))?;
    }
    Ok(())
}

/// Runs a Born-Oppenheimer AIMD simulation (NVE or NVT CSVR) using Velocity-Verlet.
pub fn run_aimd(
    mol: &Molecule,
    basis_name: &str,
    opts: &AimdOptions,
) -> Result<AimdResult, CalcError> {
    if !opts.dt_fs.is_finite() || opts.dt_fs <= 0.0 {
        return Err(CalcError::InvalidMolecule(
            "AIMD time step (--md-dt) must be strictly positive".into(),
        ));
    }
    if !opts.temperature_k.is_finite() || opts.temperature_k < 0.0 {
        return Err(CalcError::InvalidMolecule(
            "AIMD temperature (--md-temp) must be finite and non-negative".into(),
        ));
    }
    let n = mol.atoms.len();
    if n == 0 {
        return Err(CalcError::InvalidMolecule("AIMD requires at least one atom".into()));
    }
    let dim = 3 * n;
    let n_dof = if n >= 2 { 3 * n - 3 } else { 3 };
    let masses_au: Vec<f64> = mol
        .atoms
        .iter()
        .map(|a| atomic_mass_amu(a.z) * AMU_TO_ME)
        .collect();
    let dt_au = opts.dt_fs * FS_TO_AU_TIME;
    let tau_au = opts.thermostat_tau_fs * FS_TO_AU_TIME;
    let target_ke = 0.5 * (n_dof as f64) * KB_AU * opts.temperature_k;

    let mut x = coords_from_mol(mol);
    let mut rng = Rng::new(opts.seed);
    let mut vel = sample_initial_velocities(&masses_au, opts.temperature_k, &mut rng);

    let mut traj_file = if let Some(ref p) = opts.traj_xyz_path {
        let f = std::fs::File::create(Path::new(p)).map_err(|e| {
            CalcError::Internal(format!("Failed to create AIMD trajectory file '{p}': {e}"))
        })?;
        Some(f)
    } else {
        None
    };

    let (mut e_pot, mut grad, mut guess, scf_it, gk0, gf0) =
        eval_bo_step(mol, &x, basis_name, opts, None)?;
    let mut total_gk = gk0;
    let mut total_gf = gf0;

    let mut ke = kinetic_energy(&vel, &masses_au);
    let e_tot_0 = e_pot + ke;
    let temp0 = 2.0 * ke / ((n_dof as f64) * KB_AU);
    let mut history = Vec::with_capacity(opts.steps + 1);
    history.push(AimdStepRecord {
        step: 0,
        time_fs: 0.0,
        potential_energy_hartree: e_pot,
        kinetic_energy_hartree: ke,
        total_energy_hartree: e_tot_0,
        drift_hartree: 0.0,
        temperature_k: temp0,
        scf_iterations: scf_it,
        gpu_kernels: gk0,
        gpu_fallbacks: gf0,
    });
    append_xyz_frame(&mut traj_file, mol, 0, 0.0, e_pot, ke, temp0)?;

    let mut max_abs_drift = 0.0f64;
    let mut temp_sum = temp0;

    for step in 1..=opts.steps {
        // 1. Half-step velocity update
        for i in 0..n {
            let inv_m = 1.0 / masses_au[i];
            for c in 0..3 {
                vel[3 * i + c] += 0.5 * dt_au * (-grad[3 * i + c] * inv_m);
            }
        }
        // 2. Full-step position update
        for c in 0..dim {
            x[c] += dt_au * vel[c];
        }
        // 3. New BO energy & gradient reusing previous MO guess
        let (ep, g_new, next_guess, scf_it, gk, gf) =
            eval_bo_step(mol, &x, basis_name, opts, Some(&guess))?;
        e_pot = ep;
        grad = g_new;
        guess = next_guess;
        total_gk += gk;
        total_gf += gf;
        // 4. Second half-step velocity update
        for i in 0..n {
            let inv_m = 1.0 / masses_au[i];
            for c in 0..3 {
                vel[3 * i + c] += 0.5 * dt_au * (-grad[3 * i + c] * inv_m);
            }
        }
        // 5. Optional NVT CSVR thermostat
        ke = kinetic_energy(&vel, &masses_au);
        if opts.ensemble == AimdEnsemble::Nvt {
            let alpha = csvr_rescale_factor(ke, target_ke, n_dof, dt_au, tau_au, &mut rng);
            for v in &mut vel {
                *v *= alpha;
            }
            ke = kinetic_energy(&vel, &masses_au);
        }

        let e_tot = e_pot + ke;
        let drift = e_tot - e_tot_0;
        if drift.abs() > max_abs_drift {
            max_abs_drift = drift.abs();
        }
        let temp_k = 2.0 * ke / ((n_dof as f64) * KB_AU);
        temp_sum += temp_k;
        let time_fs = (step as f64) * opts.dt_fs;

        history.push(AimdStepRecord {
            step,
            time_fs,
            potential_energy_hartree: e_pot,
            kinetic_energy_hartree: ke,
            total_energy_hartree: e_tot,
            drift_hartree: drift,
            temperature_k: temp_k,
            scf_iterations: scf_it,
            gpu_kernels: gk,
            gpu_fallbacks: gf,
        });
        let cur_mol = mol_with_coords(mol, &x);
        append_xyz_frame(&mut traj_file, &cur_mol, step, time_fs, e_pot, ke, temp_k)?;
    }

    let final_total = history.last().map_or(e_tot_0, |r| r.total_energy_hartree);
    let mean_temp = temp_sum / (history.len() as f64);

    Ok(AimdResult {
        ensemble: opts.ensemble,
        steps_completed: opts.steps,
        dt_fs: opts.dt_fs,
        target_temperature_k: opts.temperature_k,
        initial_total_energy_hartree: e_tot_0,
        final_total_energy_hartree: final_total,
        max_abs_drift_hartree: max_abs_drift,
        mean_temperature_k: mean_temp,
        total_gpu_kernels: total_gk,
        total_gpu_fallbacks: total_gf,
        final_molecule: mol_with_coords(mol, &x),
        history,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn initial_velocities_match_target_temperature_and_zero_com() {
        let masses = vec![16.0 * AMU_TO_ME, 1.0 * AMU_TO_ME, 1.0 * AMU_TO_ME];
        let mut rng = Rng::new(12345);
        let vel = sample_initial_velocities(&masses, 300.0, &mut rng);
        let mut p_com = [0.0; 3];
        for i in 0..3 {
            for c in 0..3 {
                p_com[c] += masses[i] * vel[3 * i + c];
            }
        }
        assert!(p_com.iter().all(|v| v.abs() < 1e-10));
        let ke = kinetic_energy(&vel, &masses);
        let t = 2.0 * ke / (6.0 * KB_AU);
        assert!((t - 300.0).abs() < 1e-8);
    }

    #[test]
    fn csvr_factor_is_finite_and_positive() {
        let mut rng = Rng::new(99);
        let alpha = csvr_rescale_factor(0.01, 0.005, 6, 20.0, 1000.0, &mut rng);
        assert!(alpha.is_finite() && alpha > 0.0);
    }
}
