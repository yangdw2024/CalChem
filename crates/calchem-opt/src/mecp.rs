//! Minimum Energy Crossing Point (`MECP`) optimizer using Harvey's (1998) gradient projection
//! method, plus state-specific `CASSCF` / `SA-CASSCF` geometry optimization with Löwdin warm-start.
//!
//! Supported crossing manifolds:
//! - `S1/T1` intersystem crossing (ISC) via closed-shell TD-DFT `S1` & `T1` analytical gradients
//!   (reuses a single ground-state SCF solution per geometry, supports `--rijcosx`, `--gpu`,
//!   continuum solvation PCM/SMD, and optional `SOMF(1X)` SOC evaluation at the converged MECP)
//! - `S0/T1` spin-crossing via closed-shell `RKS`/`RHF` ground state vs `TD-DFT T1` (or `UKS`/`UHF`
//!   triplet `mult = 3`)
//! - `S1/S0` (or arbitrary `r1,r2`) conical intersection via equal-weight `SA-CASSCF` analytical
//!   nuclear gradients with coupled-perturbed MCSCF Z-vector response
//!
//! Reference:
//! - J. N. Harvey, M. Aschi, H. Schwarz, W. Koch, *Theor. Chem. Acc.* **1998**, *99*, 95.

use std::path::Path;

use calchem_basis::BasisSet;
use calchem_dft::{GridLevel, MolecularGrid, XcFunctional};
use calchem_grad::{casscf_nuclear_gradient, tddft_excited_gradient, CasscfGradOptions, TddftGradOptions};
use calchem_model::{CalcError, Molecule, ScfOptions, BOHR_TO_ANGSTROM};
use calchem_scf::{
    rhf_with_guess_with_engines, rks_with_grid_and_guess_with_engines, run_casscf_with_options,
    CasscfOptions,
};
use calchem_solv::{SolvationOptions, SolvationResponseMode};
use calchem_tddft::{run_tddft_from_scf_with_grid_and_engines, SpinManifold, TddftOptions};
use calchem_tensor::{eigh_sym, matmul, transpose, Matrix2D};
use serde::{Deserialize, Serialize};

use crate::{coords_from_mol, dot_prod, mol_with_coords, GasPoint, Reference};

const HARTREE_TO_EV: f64 = 27.211_386_245_988;

/// Electronic state pair specification for Harvey (1998) MECP optimization.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum MecpStates {
    /// Closed-shell TD-DFT `S_{r1} / T_{r2}` intersystem crossing (1-based roots, default `(1, 1)`).
    S1T1 { s_root: usize, t_root: usize },
    /// Closed-shell ground state `S0` vs `TD-DFT T_{t_root}` (when `use_uks_triplet == false`)
    /// or `UKS`/`UHF` triplet `mult = 3` (when `use_uks_triplet == true`).
    S0T1 { t_root: usize, use_uks_triplet: bool },
    /// Equal-weight `SA-CASSCF` conical intersection between 0-based CI roots `(r1, r2)`.
    CasscfCi { root1: usize, root2: usize },
}

impl MecpStates {
    /// Parses CLI `--mecp-states` specifications such as `"s1,t1"`, `"s0,t1"`, `"s0,t1-uks"`,
    /// or `"0,1"` (for CASSCF CI).
    pub fn parse(spec: &str, is_casscf: bool) -> Result<Self, CalcError> {
        let parts: Vec<String> = spec
            .split(',')
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect();
        if parts.len() != 2 {
            return Err(CalcError::InvalidMolecule(format!(
                "Invalid --mecp-states '{spec}'; expected two comma-separated states (e.g. s1,t1, s0,t1, or 0,1)"
            )));
        }
        let (a, b) = (parts[0].as_str(), parts[1].as_str());
        if is_casscf {
            let r1 = parse_cas_root(a)?;
            let r2 = parse_cas_root(b)?;
            if r1 == r2 {
                return Err(CalcError::InvalidMolecule(format!(
                    "--mecp-states requires two distinct roots, got {r1},{r2}"
                )));
            }
            return Ok(Self::CasscfCi {
                root1: r1,
                root2: r2,
            });
        }
        let parse_st = |tok: &str| -> Result<(char, usize, bool), CalcError> {
            let uks_flag = tok.ends_with("-uks") || tok.ends_with("_uks");
            let base = tok
                .strip_suffix("-uks")
                .or_else(|| tok.strip_suffix("_uks"))
                .unwrap_or(tok);
            let mut chars = base.chars();
            let ch = chars.next().ok_or_else(|| {
                CalcError::InvalidMolecule(format!("Empty state label in --mecp-states '{spec}'"))
            })?;
            let idx_str: String = chars.collect();
            let idx = idx_str.parse::<usize>().map_err(|_| {
                CalcError::InvalidMolecule(format!(
                    "Invalid state label '{tok}' in --mecp-states '{spec}'; expected s0, s1, t1, ... or numeric CASSCF roots"
                ))
            })?;
            Ok((ch, idx, uks_flag))
        };
        let (ca, ia, ua) = parse_st(a)?;
        let (cb, ib, ub) = parse_st(b)?;
        match (ca, ia, cb, ib) {
            ('s', r, 't', t) if r >= 1 && t >= 1 => Ok(Self::S1T1 {
                s_root: r,
                t_root: t,
            }),
            ('t', t, 's', r) if r >= 1 && t >= 1 => Ok(Self::S1T1 {
                s_root: r,
                t_root: t,
            }),
            ('s', 0, 't', t) if t >= 1 => Ok(Self::S0T1 {
                t_root: t,
                use_uks_triplet: ua || ub,
            }),
            ('t', t, 's', 0) if t >= 1 => Ok(Self::S0T1 {
                t_root: t,
                use_uks_triplet: ua || ub,
            }),
            _ => Err(CalcError::UnsupportedMethod(format!(
                "Unsupported --mecp-states '{spec}' for single-reference method; expected s1,t1, s0,t1, or s0,t1-uks"
            ))),
        }
    }
}

fn parse_cas_root(tok: &str) -> Result<usize, CalcError> {
    let trimmed = tok.strip_prefix('s').unwrap_or(tok);
    trimmed.parse::<usize>().map_err(|_| {
        CalcError::InvalidMolecule(format!(
            "Invalid CASSCF root '{tok}'; expected non-negative integer (e.g. 0,1 or s0,s1)"
        ))
    })
}

/// Configuration for Harvey (1998) MECP optimization.
#[derive(Debug, Clone)]
pub struct MecpOptions {
    pub states: MecpStates,
    pub max_steps: usize,
    /// Energy gap convergence threshold `|E2 - E1| < gap_tol` (Eh).
    pub gap_tol: f64,
    /// Max absolute seam-orthogonal gradient component `max|g_perp| < max_g_perp` (Eh/Bohr).
    pub max_g_perp: f64,
    /// Harvey energy-difference penalty scale `alpha` (Bohr^-1) in `g_eff = alpha*(E2-E1)*x1 + g_perp`.
    pub alpha: f64,
    /// Maximum Cartesian displacement norm per step (Bohr).
    pub max_step_bohr: f64,
    /// SCF options (method flags, `--gpu`, `--rij`, `--cosx`, `--spherical`, `--rel`).
    pub scf_options: ScfOptions,
    /// Reference (used for TD-DFT / RKS / UKS / RHF / UHF MECP).
    pub reference: Reference,
    /// DFT quadrature grid level.
    pub grid_level: GridLevel,
    /// TD-DFT Tamm-Dancoff approximation flag.
    pub td_tda: bool,
    /// Number of TD-DFT roots requested per spin manifold.
    pub td_nstates: usize,
    /// TD-DFT Davidson residual convergence threshold (Eh).
    pub td_conv_tol: f64,
    /// Optional continuum solvation `(SolvationOptions, SolvationResponseMode)` for TD-DFT MECP.
    pub solvation: Option<(SolvationOptions, SolvationResponseMode)>,
    /// Optional CASSCF options (used when `states` is `MecpStates::CasscfCi`).
    pub casscf_options: Option<CasscfOptions>,
    /// Compute `SOMF(1X)` SOC matrix element at the converged `S1/T1` MECP.
    pub compute_soc: bool,
    /// Optional checkpoint JSON path updated after each step.
    pub checkpoint_path: Option<String>,
    /// Optional resume checkpoint JSON payload.
    pub resume_checkpoint: Option<MecpCheckpoint>,
    /// Emit concise per-step progress lines on stderr.
    pub heartbeat: bool,
}

impl Default for MecpOptions {
    fn default() -> Self {
        let mut scf_options = ScfOptions::default();
        scf_options.max_iter = 150;
        scf_options.conv_energy = 1e-11;
        scf_options.conv_density = 1e-9;
        Self {
            states: MecpStates::S1T1 {
                s_root: 1,
                t_root: 1,
            },
            max_steps: 60,
            gap_tol: 1e-5,
            max_g_perp: 5e-4,
            alpha: 15.0,
            max_step_bohr: 0.2,
            scf_options,
            reference: Reference::Auto,
            grid_level: GridLevel::Medium,
            td_tda: false,
            td_nstates: 3,
            td_conv_tol: 1e-7,
            solvation: None,
            casscf_options: None,
            compute_soc: false,
            checkpoint_path: None,
            resume_checkpoint: None,
            heartbeat: true,
        }
    }
}

/// Per-iteration MECP optimization telemetry record.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MecpStepRecord {
    pub step: usize,
    pub e1_hartree: f64,
    pub e2_hartree: f64,
    pub gap_eh: f64,
    pub gap_ev: f64,
    pub g_perp_max: f64,
    pub g_perp_norm: f64,
    pub g_eff_norm: f64,
    pub step_norm_bohr: f64,
    pub grad_angle_deg: f64,
    pub diff_grad_norm: f64,
}

/// Serializable MECP checkpoint for `--checkpoint` / `--resume`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MecpCheckpoint {
    pub step: usize,
    pub coords_bohr: Vec<f64>,
    pub prev_coords: Option<Vec<f64>>,
    pub prev_g_eff: Option<Vec<f64>>,
    pub h_inv: Vec<f64>,
    pub history: Vec<MecpStepRecord>,
}

/// Final MECP optimization result.
#[derive(Debug, Clone)]
pub struct MecpResult {
    pub converged: bool,
    pub steps: usize,
    pub molecule: Molecule,
    pub e1_hartree: f64,
    pub e2_hartree: f64,
    pub gap_eh: f64,
    pub gap_ev: f64,
    pub g_perp_max: f64,
    pub g_perp_norm: f64,
    pub g_eff_norm: f64,
    pub grad_angle_deg: f64,
    /// Crossing topology hint derived from `grad_angle_deg` (`"peaked"` vs `"sloped"`).
    pub crossing_type: String,
    /// Optional `SOMF(1X)` `<S1|H_SO|T1>` coupling magnitude (cm^-1) at converged `S1/T1` MECP.
    pub soc_cm1: Option<f64>,
    pub history: Vec<MecpStepRecord>,
    pub gpu_kernel_invocations: usize,
    pub gpu_fallback_invocations: usize,
}

/// Projects out global center-of-mass translation and infinitesimal rigid-body rotation
/// from a `3 * n_atoms` Cartesian vector (gradient or displacement).
fn project_tr_rot(mol: &Molecule, v: &mut [f64]) {
    let n_atoms = mol.atoms.len();
    if n_atoms <= 1 {
        return;
    }
    // 1. Remove mean translation
    let mut t_mean = [0.0f64; 3];
    for a in 0..n_atoms {
        for q in 0..3 {
            t_mean[q] += v[3 * a + q];
        }
    }
    let inv_n = 1.0 / (n_atoms as f64);
    for q in 0..3 {
        t_mean[q] *= inv_n;
    }
    for a in 0..n_atoms {
        for q in 0..3 {
            v[3 * a + q] -= t_mean[q];
        }
    }
    // 2. Build 3 orthonormal rotational basis vectors around geometric centroid
    let mut com = [0.0f64; 3];
    for atom in &mol.atoms {
        for q in 0..3 {
            com[q] += atom.position_bohr[q] * inv_n;
        }
    }
    let mut rot_vecs: Vec<Vec<f64>> = Vec::with_capacity(3);
    for axis in 0..3 {
        let mut r = vec![0.0f64; 3 * n_atoms];
        for (a, atom) in mol.atoms.iter().enumerate() {
            let p = [
                atom.position_bohr[0] - com[0],
                atom.position_bohr[1] - com[1],
                atom.position_bohr[2] - com[2],
            ];
            let cross = match axis {
                0 => [0.0, -p[2], p[1]],
                1 => [p[2], 0.0, -p[0]],
                _ => [-p[1], p[0], 0.0],
            };
            r[3 * a] = cross[0];
            r[3 * a + 1] = cross[1];
            r[3 * a + 2] = cross[2];
        }
        // Gram-Schmidt against previously kept rotational vectors
        for prev in &rot_vecs {
            let ov = dot_prod(&r, prev);
            for (ri, &pi) in r.iter_mut().zip(prev.iter()) {
                *ri -= ov * pi;
            }
        }
        let nrm = dot_prod(&r, &r).sqrt();
        if nrm > 1e-10 {
            let inv = 1.0 / nrm;
            for ri in &mut r {
                *ri *= inv;
            }
            rot_vecs.push(r);
        }
    }
    for rv in &rot_vecs {
        let ov = dot_prod(v, rv);
        for (vi, &ri) in v.iter_mut().zip(rv.iter()) {
            *vi -= ov * ri;
        }
    }
}

/// Löwdin-reorthogonalizes previous step MOs `c_prev` against the new AO overlap `S(R)`.
fn reorthogonalize_mo(c_prev: &Matrix2D, s_new: &Matrix2D) -> Option<Matrix2D> {
    if c_prev.rows != s_new.rows {
        return None;
    }
    let cs = matmul(&matmul(&transpose(c_prev), s_new), c_prev);
    let (evals, evecs) = eigh_sym(&cs, 100, 1e-14).ok()?;
    let m = evals.len();
    let mut inv_sqrt = Matrix2D::zeros(m, m);
    for k in 0..m {
        if !evals[k].is_finite() || evals[k] <= 1e-10 {
            return None;
        }
        let s = 1.0 / evals[k].sqrt();
        for r in 0..m {
            let vr = evecs.get(r, k) * s;
            for c in r..m {
                inv_sqrt.add_assign_at(r, c, vr * evecs.get(c, k));
            }
        }
    }
    for r in 0..m {
        for c in (r + 1)..m {
            inv_sqrt.set(c, r, inv_sqrt.get(r, c));
        }
    }
    Some(matmul(c_prev, &inv_sqrt))
}

fn flatten_grad(g: &[[f64; 3]]) -> Vec<f64> {
    let mut v = Vec::with_capacity(g.len() * 3);
    for atom_g in g {
        v.extend_from_slice(atom_g);
    }
    v
}

/// Writes an XYZ coordinate file for a molecule.
pub fn write_mol_xyz(path: &Path, mol: &Molecule, comment: &str) -> Result<(), CalcError> {
    let mut txt = format!("{}\n{comment}\n", mol.atoms.len());
    for a in &mol.atoms {
        txt.push_str(&format!(
            "{:<2} {:16.10} {:16.10} {:16.10}\n",
            a.symbol,
            a.position_bohr[0] * BOHR_TO_ANGSTROM,
            a.position_bohr[1] * BOHR_TO_ANGSTROM,
            a.position_bohr[2] * BOHR_TO_ANGSTROM
        ));
    }
    std::fs::write(path, txt).map_err(|e| CalcError::Internal(e.to_string()))
}

struct MecpEval {
    e1: f64,
    e2: f64,
    g1: Vec<f64>,
    g2: Vec<f64>,
    gpu_k: usize,
    gpu_fb: usize,
    soc_cm1: Option<f64>,
}

/// Evaluates `(E1, E2, g1, g2)` for one geometry across the selected MECP state pair.
#[allow(clippy::too_many_arguments)]
fn eval_mecp_point(
    mol: &Molecule,
    basis_name: &str,
    opts: &MecpOptions,
    cas_mo_cache: &mut Option<Matrix2D>,
    compute_soc_here: bool,
) -> Result<MecpEval, CalcError> {
    let bs = BasisSet::from_name(basis_name, mol)?;
    let resolved_ref = opts.reference.resolve(mol);

    match opts.states {
        MecpStates::S1T1 { s_root, t_root } => {
            if mol.multiplicity != 1 {
                return Err(CalcError::UnsupportedMethod(
                    "TD-DFT S1/T1 MECP requires closed-shell singlet reference (--mult 1)".into(),
                ));
            }
            let (wf, grid_opt, engines) = match resolved_ref {
                Reference::Rhf | Reference::Auto => {
                    let (w, eng) =
                        rhf_with_guess_with_engines(mol, &bs, &opts.scf_options, None)?;
                    (w, None, eng)
                }
                Reference::Rks(xc) => {
                    let g = MolecularGrid::build_for_basis(mol, &bs, opts.grid_level);
                    let (w, eng) = rks_with_grid_and_guess_with_engines(
                        mol,
                        &bs,
                        xc,
                        &g,
                        &opts.scf_options,
                        None,
                    )?;
                    (w, Some((xc, g)), eng)
                }
                _ => {
                    return Err(CalcError::UnsupportedMethod(
                        "TD-DFT S1/T1 MECP supports closed-shell RHF/RKS references only".into(),
                    ));
                }
            };
            let mut gpu_k = wf.diagnostics.gpu_kernel_invocations;
            let mut gpu_fb = wf.diagnostics.gpu_fallback_invocations;
            let xc_grid_ref: Option<(XcFunctional, &MolecularGrid)> =
                grid_opt.as_ref().map(|(x, g)| (*x, g));

            let td_n = opts.td_nstates.max(s_root).max(t_root).max(3);
            let td_opts_both = TddftOptions {
                n_states: td_n,
                tda: opts.td_tda,
                conv_tol: opts.td_conv_tol,
                grid_level: opts.grid_level,
                manifold: SpinManifold::Both,
                scf_options: opts.scf_options.clone(),
                ..Default::default()
            };
            let td_both = run_tddft_from_scf_with_grid_and_engines(
                mol,
                &bs,
                &wf,
                xc_grid_ref,
                &td_opts_both,
                None,
                Some(&engines),
            )?;
            gpu_k += td_both.gpu_kernel_invocations;
            gpu_fb += td_both.gpu_fallback_invocations;

            let gopts_s = TddftGradOptions {
                root: s_root,
                manifold: SpinManifold::Singlet,
                z_tol: 1e-9,
                z_max_iter: 120,
                use_gpu: opts.scf_options.use_gpu,
                solvation: opts.solvation.clone(),
            };
            let gopts_t = TddftGradOptions {
                root: t_root,
                manifold: SpinManifold::Triplet,
                z_tol: 1e-9,
                z_max_iter: 120,
                use_gpu: opts.scf_options.use_gpu,
                solvation: opts.solvation.clone(),
            };
            let gs_res =
                tddft_excited_gradient(mol, &bs, &td_both, xc_grid_ref, &gopts_s, Some(&engines))?;
            let gt_res =
                tddft_excited_gradient(mol, &bs, &td_both, xc_grid_ref, &gopts_t, Some(&engines))?;
            gpu_k += gs_res.gpu_kernel_invocations + gt_res.gpu_kernel_invocations;
            gpu_fb += gs_res.gpu_fallback_invocations + gt_res.gpu_fallback_invocations;

            let soc_cm1 = if compute_soc_here {
                calchem_tddft::compute_tddft_soc(mol, &bs, &td_both)
                    .ok()
                    .and_then(|sr| {
                        sr.couplings
                            .iter()
                            .find(|c| c.singlet_root == s_root && c.triplet_root == t_root)
                            .map(|c| c.rss_cm1)
                    })
            } else {
                None
            };

            Ok(MecpEval {
                e1: gs_res.total_energy_hartree,
                e2: gt_res.total_energy_hartree,
                g1: flatten_grad(&gs_res.gradient),
                g2: flatten_grad(&gt_res.gradient),
                gpu_k,
                gpu_fb,
                soc_cm1,
            })
        }
        MecpStates::S0T1 {
            t_root,
            use_uks_triplet,
        } => {
            if use_uks_triplet {
                let mut m_s0 = mol.clone();
                m_s0.multiplicity = 1;
                let mut m_t1 = mol.clone();
                m_t1.multiplicity = 3;
                let bs_s0 = BasisSet::from_name(basis_name, &m_s0)?;
                let bs_t1 = BasisSet::from_name(basis_name, &m_t1)?;
                let ref_s0 = match resolved_ref {
                    Reference::Rks(xc) | Reference::Uks(xc) | Reference::DftAuto(xc) => {
                        Reference::Rks(xc)
                    }
                    _ => Reference::Rhf,
                };
                let ref_t1 = match resolved_ref {
                    Reference::Rks(xc) | Reference::Uks(xc) | Reference::DftAuto(xc) => {
                        Reference::Uks(xc)
                    }
                    _ => Reference::Uhf,
                };
                let p1 = GasPoint::solve(&m_s0, &bs_s0, ref_s0, opts.grid_level, &opts.scf_options)?;
                let g1_res = p1.gradient_with_telemetry(&m_s0, &bs_s0, opts.scf_options.use_gpu)?;
                let p2 = GasPoint::solve(&m_t1, &bs_t1, ref_t1, opts.grid_level, &opts.scf_options)?;
                let g2_res = p2.gradient_with_telemetry(&m_t1, &bs_t1, opts.scf_options.use_gpu)?;
                let s1 = p1.summary();
                let s2 = p2.summary();
                Ok(MecpEval {
                    e1: p1.energy(),
                    e2: p2.energy(),
                    g1: flatten_grad(&g1_res.gradient),
                    g2: flatten_grad(&g2_res.gradient),
                    gpu_k: s1.diagnostics.gpu_kernel_invocations
                        + s2.diagnostics.gpu_kernel_invocations
                        + g1_res.gpu_kernel_invocations
                        + g2_res.gpu_kernel_invocations,
                    gpu_fb: s1.diagnostics.gpu_fallback_invocations
                        + s2.diagnostics.gpu_fallback_invocations
                        + g1_res.gpu_fallback_invocations
                        + g2_res.gpu_fallback_invocations,
                    soc_cm1: None,
                })
            } else {
                let p1 = GasPoint::solve(mol, &bs, resolved_ref, opts.grid_level, &opts.scf_options)?;
                let g1_res = p1.gradient_with_telemetry(mol, &bs, opts.scf_options.use_gpu)?;
                let s1 = p1.summary();
                let (wf, xc_grid_owned) = match &p1 {
                    GasPoint::Restricted(w, xg, _) => (w, xg.as_ref()),
                    GasPoint::Unrestricted(_, _, _) => {
                        return Err(CalcError::UnsupportedMethod(
                            "TD-DFT S0/T1 MECP requires closed-shell singlet reference".into(),
                        ));
                    }
                };
                let xc_grid_ref: Option<(XcFunctional, &MolecularGrid)> =
                    xc_grid_owned.map(|(x, g)| (*x, g));
                let td_opts_t = TddftOptions {
                    n_states: opts.td_nstates.max(t_root).max(3),
                    tda: opts.td_tda,
                    conv_tol: opts.td_conv_tol,
                    grid_level: opts.grid_level,
                    manifold: SpinManifold::Triplet,
                    scf_options: opts.scf_options.clone(),
                    ..Default::default()
                };
                let td_t = run_tddft_from_scf_with_grid_and_engines(
                    mol,
                    &bs,
                    wf,
                    xc_grid_ref,
                    &td_opts_t,
                    None,
                    Some(p1.reusable_engines()),
                )?;
                let gopts_t = TddftGradOptions {
                    root: t_root,
                    manifold: SpinManifold::Triplet,
                    z_tol: 1e-9,
                    z_max_iter: 120,
                    use_gpu: opts.scf_options.use_gpu,
                    solvation: opts.solvation.clone(),
                };
                let g2_res = tddft_excited_gradient(
                    mol,
                    &bs,
                    &td_t,
                    xc_grid_ref,
                    &gopts_t,
                    Some(p1.reusable_engines()),
                )?;
                Ok(MecpEval {
                    e1: p1.energy(),
                    e2: g2_res.total_energy_hartree,
                    g1: flatten_grad(&g1_res.gradient),
                    g2: flatten_grad(&g2_res.gradient),
                    gpu_k: s1.diagnostics.gpu_kernel_invocations
                        + g1_res.gpu_kernel_invocations
                        + td_t.gpu_kernel_invocations
                        + g2_res.gpu_kernel_invocations,
                    gpu_fb: s1.diagnostics.gpu_fallback_invocations
                        + g1_res.gpu_fallback_invocations
                        + td_t.gpu_fallback_invocations
                        + g2_res.gpu_fallback_invocations,
                    soc_cm1: None,
                })
            }
        }
        MecpStates::CasscfCi { root1, root2 } => {
            let mut cas_opts = opts.casscf_options.clone().ok_or_else(|| {
                CalcError::InvalidMolecule(
                    "SA-CASSCF MECP requires casscf_options to be supplied".into(),
                )
            })?;
            cas_opts.n_states = cas_opts.n_states.max(root1 + 1).max(root2 + 1);
            cas_opts.conv_grad = cas_opts.conv_grad.clamp(1e-6, 2e-6);
            cas_opts.conv_energy = cas_opts.conv_energy.min(1e-10);
            cas_opts.max_iter = cas_opts.max_iter.max(250);
            let n_tot_e = mol.nelectron()?;

            let mut gpu_k = 0usize;
            let mut gpu_fb = 0usize;
            let c_init = if let Some(ref prev_c) = cas_mo_cache {
                let s_new = calchem_int::compute_overlap(&bs);
                if let Some(re) = reorthogonalize_mo(prev_c, &s_new) {
                    re
                } else {
                    let (wfn, _) =
                        rhf_with_guess_with_engines(mol, &bs, &opts.scf_options, None)?;
                    gpu_k += wfn.diagnostics.gpu_kernel_invocations;
                    gpu_fb += wfn.diagnostics.gpu_fallback_invocations;
                    mo_matrix_from_rhf(&wfn)
                }
            } else {
                let (wfn, _) = rhf_with_guess_with_engines(mol, &bs, &opts.scf_options, None)?;
                gpu_k += wfn.diagnostics.gpu_kernel_invocations;
                gpu_fb += wfn.diagnostics.gpu_fallback_invocations;
                mo_matrix_from_rhf(&wfn)
            };

            let cas_res = run_casscf_with_options(
                mol,
                &bs,
                &c_init,
                n_tot_e,
                &cas_opts,
                opts.scf_options.relativistic,
                opts.scf_options.spherical,
            )?;
            gpu_k += cas_res.gpu_kernel_invocations;
            gpu_fb += cas_res.gpu_fallback_invocations;
            *cas_mo_cache = Some(cas_res.mo_coeffs.clone());

            let g1_res = casscf_nuclear_gradient(
                mol,
                &bs,
                &cas_res,
                &CasscfGradOptions {
                    root: root1,
                    use_gpu: opts.scf_options.use_gpu,
                    ..Default::default()
                },
            )?;
            let g2_res = casscf_nuclear_gradient(
                mol,
                &bs,
                &cas_res,
                &CasscfGradOptions {
                    root: root2,
                    use_gpu: opts.scf_options.use_gpu,
                    ..Default::default()
                },
            )?;
            gpu_k += g1_res.gpu_kernel_invocations + g2_res.gpu_kernel_invocations;
            gpu_fb += g1_res.gpu_fallback_invocations + g2_res.gpu_fallback_invocations;

            Ok(MecpEval {
                e1: g1_res.state_energy_hartree,
                e2: g2_res.state_energy_hartree,
                g1: flatten_grad(&g1_res.gradient),
                g2: flatten_grad(&g2_res.gradient),
                gpu_k,
                gpu_fb,
                soc_cm1: None,
            })
        }
    }
}

fn mo_matrix_from_rhf(wfn: &calchem_model::ScfWavefunction) -> Matrix2D {
    let stride = wfn.mo_row_stride().unwrap_or(wfn.n_ao);
    let mut c = Matrix2D::zeros(wfn.n_ao, wfn.n_mo);
    for mu in 0..wfn.n_ao {
        for i in 0..wfn.n_mo {
            c.set(mu, i, wfn.mo_coefficients[mu * stride + i]);
        }
    }
    c
}

/// Runs the Harvey (1998) gradient-projection MECP optimizer with global translation/rotation
/// projection, damped BFGS inverse Hessian updates, trust-radius step capping, and optional
/// checkpoint/resume.
pub fn optimize_mecp(
    mol_init: &Molecule,
    basis_name: &str,
    opts: &MecpOptions,
) -> Result<MecpResult, CalcError> {
    let n_atoms = mol_init.atoms.len();
    let ndof = 3 * n_atoms;
    if n_atoms < 2 {
        return Err(CalcError::InvalidMolecule(
            "MECP optimization requires at least 2 atoms".into(),
        ));
    }

    // For same-spin conical intersections (SA-CASSCF S1/S0), dispatch to the smooth C^inf
    // Levine-Coe-Martinez (2008) penalty-function optimizer so Berry-phase cusp flips at
    // delta_E -> 0 cannot derail convergence. Notice grad(F) = 0 identically implies g_perp = 0!
    if matches!(opts.states, MecpStates::CasscfCi { .. }) && opts.resume_checkpoint.is_none() {
        return optimize_ci_penalty_lcm(mol_init, basis_name, opts);
    }

    let (step_start, mut x, mut prev_x, mut prev_g, mut h_inv, mut history) =
        if let Some(ref cp) = opts.resume_checkpoint {
            if cp.coords_bohr.len() != ndof || cp.h_inv.len() != ndof * ndof {
                return Err(CalcError::InvalidMolecule(
                    "MECP resume checkpoint dimensions do not match molecule".into(),
                ));
            }
            (
                cp.step + 1,
                cp.coords_bohr.clone(),
                cp.prev_coords.clone(),
                cp.prev_g_eff.clone(),
                cp.h_inv.clone(),
                cp.history.clone(),
            )
        } else {
            let mut h0 = vec![0.0f64; ndof * ndof];
            for i in 0..ndof {
                h0[i * ndof + i] = 0.7;
            }
            (0usize, coords_from_mol(mol_init), None, None, h0, Vec::new())
        };

    let mut total_gpu_k = 0usize;
    let mut total_gpu_fb = 0usize;
    let mut cas_mo_cache: Option<Matrix2D> = None;
    let mut prev_dx: Option<Vec<f64>> = None;
    let mut prev_abs_gap: Option<f64> = None;
    let mut trust_r = opts.max_step_bohr.clamp(0.01, 0.25);
    let mut step_damp = 1.0f64;
    let mut converged = false;
    let mut last_e1 = 0.0;
    let mut last_e2 = 0.0;
    let mut last_gap = 0.0;
    let mut last_gp_max = f64::INFINITY;
    let mut last_gp_norm = f64::INFINITY;
    let mut last_ge_norm = f64::INFINITY;
    let mut last_angle = 0.0;
    let mut last_mol = mol_with_coords(mol_init, &x);
    let mut steps_done = step_start;

    for step in step_start..opts.max_steps {
        let cur_mol = mol_with_coords(mol_init, &x);
        let ev = eval_mecp_point(&cur_mol, basis_name, opts, &mut cas_mo_cache, false)?;
        total_gpu_k += ev.gpu_k;
        total_gpu_fb += ev.gpu_fb;

        // Compute crossing difference gradient vector (g2 - g1) and unit seam-normal x1_hat
        let mut dg: Vec<f64> = ev.g2.iter().zip(ev.g1.iter()).map(|(&a, &b)| a - b).collect();
        project_tr_rot(&cur_mol, &mut dg);
        let dg_norm = dot_prod(&dg, &dg).sqrt();
        let x1_hat: Vec<f64> = if dg_norm > 1e-12 {
            dg.iter().map(|&v| v / dg_norm).collect()
        } else {
            vec![0.0; ndof]
        };

        // Exact symmetric seam-tangent gradient:
        //   g_perp = g_avg - (g_avg . x1_hat) * x1_hat   (invariant to 1 <-> 2 swap!)
        let mut g_avg: Vec<f64> = ev
            .g1
            .iter()
            .zip(ev.g2.iter())
            .map(|(&a, &b)| 0.5 * (a + b))
            .collect();
        project_tr_rot(&cur_mol, &mut g_avg);
        let proj = dot_prod(&g_avg, &x1_hat);
        let mut g_perp: Vec<f64> = g_avg
            .iter()
            .zip(x1_hat.iter())
            .map(|(&ga, &xh)| ga - proj * xh)
            .collect();
        project_tr_rot(&cur_mol, &mut g_perp);

        let gap_eh = ev.e2 - ev.e1;
        let abs_gap = gap_eh.abs();
        let g_perp_max = g_perp.iter().fold(0.0f64, |m, &v| m.max(v.abs()));
        let g_perp_norm = dot_prod(&g_perp, &g_perp).sqrt();

        // Gradient angle between g1 and g2 distinguishes peaked (~180 deg) vs sloped crossings
        let n1 = dot_prod(&ev.g1, &ev.g1).sqrt();
        let n2 = dot_prod(&ev.g2, &ev.g2).sqrt();
        let cos_ang = if n1 > 1e-12 && n2 > 1e-12 {
            (dot_prod(&ev.g1, &ev.g2) / (n1 * n2)).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let grad_angle_deg = cos_ang.acos().to_degrees();

        // Harvey (1998) effective gradient:
        //   g_eff = alpha * (E2 - E1) * x1_hat + g_perp
        // Use a smooth soft-saturation at large gaps (exact alpha * gap_eh near the seam)
        // to avoid hard-clipping cliffs that cause BFGS ping-pong oscillations.
        let raw_f = opts.alpha * gap_eh;
        let f_cap = 1.5f64;
        let f_mag = raw_f / (1.0 + (raw_f / f_cap).powi(2)).sqrt();
        let mut g_eff: Vec<f64> = x1_hat
            .iter()
            .zip(g_perp.iter())
            .map(|(&xh, &gp)| f_mag * xh + gp)
            .collect();
        project_tr_rot(&cur_mol, &mut g_eff);
        let g_eff_norm = dot_prod(&g_eff, &g_eff).sqrt();

        last_e1 = ev.e1;
        last_e2 = ev.e2;
        last_gap = gap_eh;
        last_gp_max = g_perp_max;
        last_gp_norm = g_perp_norm;
        last_ge_norm = g_eff_norm;
        last_angle = grad_angle_deg;
        last_mol = cur_mol.clone();

        if abs_gap <= opts.gap_tol && g_perp_max <= opts.max_g_perp {
            converged = true;
            history.push(MecpStepRecord {
                step,
                e1_hartree: ev.e1,
                e2_hartree: ev.e2,
                gap_eh,
                gap_ev: gap_eh * HARTREE_TO_EV,
                g_perp_max,
                g_perp_norm,
                g_eff_norm,
                step_norm_bohr: 0.0,
                grad_angle_deg,
                diff_grad_norm: dg_norm,
            });
            if opts.heartbeat {
                eprintln!(
                    "[MECP] step={step:2} CONVERGED | E1={:.8} E2={:.8} gap={:+.3e} Eh ({:+.4} eV) max|g_perp|={g_perp_max:.3e} angle={grad_angle_deg:.1} deg",
                    ev.e1, ev.e2, gap_eh, gap_eh * HARTREE_TO_EV
                );
            }
            if let Some(ref cp_path) = opts.checkpoint_path {
                save_mecp_checkpoint(cp_path, step, &x, prev_x.as_ref(), prev_g.as_ref(), &h_inv, &history)?;
            }
            steps_done = step + 1;
            break;
        }

        // Damped BFGS inverse Hessian update
        if let (Some(ref px), Some(ref pg)) = (&prev_x, &prev_g) {
            let s: Vec<f64> = x.iter().zip(px.iter()).map(|(&a, &b)| a - b).collect();
            let y: Vec<f64> = g_eff.iter().zip(pg.iter()).map(|(&a, &b)| a - b).collect();
            let sy = dot_prod(&s, &y);
            let s_nrm = dot_prod(&s, &s).sqrt();
            let y_nrm = dot_prod(&y, &y).sqrt();
            if sy > 1e-12 && sy > 5e-3 * s_nrm * y_nrm && y_nrm / s_nrm < 200.0 {
                let rho = 1.0 / sy;
                let mut hy = vec![0.0f64; ndof];
                for i in 0..ndof {
                    let mut sum = 0.0;
                    for j in 0..ndof {
                        sum += h_inv[i * ndof + j] * y[j];
                    }
                    hy[i] = sum;
                }
                let yhy = dot_prod(&y, &hy);
                let factor = rho * (1.0 + rho * yhy);
                for i in 0..ndof {
                    for j in 0..ndof {
                        h_inv[i * ndof + j] +=
                            factor * s[i] * s[j] - rho * (hy[i] * s[j] + s[i] * hy[j]);
                    }
                }
            } else if sy < -1e-6 {
                // Curvature turned strongly negative (e.g. crossing flip): reset gently to scaled I
                h_inv.fill(0.0);
                for i in 0..ndof {
                    h_inv[i * ndof + i] = 0.5;
                }
            }
        }

        // Quasi-Newton step dx = -H_inv * g_eff with TR projection & trust-radius cap
        let mut dx = vec![0.0f64; ndof];
        for i in 0..ndof {
            let mut sum = 0.0;
            for j in 0..ndof {
                sum -= h_inv[i * ndof + j] * g_eff[j];
            }
            dx[i] = sum;
        }
        project_tr_rot(&cur_mol, &mut dx);
        // Ensure descent along g_eff
        if dot_prod(&dx, &g_eff) >= 0.0 {
            h_inv.fill(0.0);
            for i in 0..ndof {
                h_inv[i * ndof + i] = 0.5;
                dx[i] = -0.5 * g_eff[i];
            }
        }
        // Decompose step into seam-normal (x1_hat) and seam-tangent (perp) components so
        // normal-direction seam clamping never starves sliding progress along the seam valley.
        let mut dx_norm_c = dot_prod(&dx, &x1_hat);
        let mut dx_perp: Vec<f64> = dx
            .iter()
            .zip(x1_hat.iter())
            .map(|(&d, &xh)| d - dx_norm_c * xh)
            .collect();
        if let Some(ref pdx) = prev_dx {
            let p_nrm = dot_prod(pdx, pdx).sqrt();
            let step_n = dot_prod(&dx, &dx).sqrt();
            let dir_cos = if p_nrm > 1e-12 && step_n > 1e-12 {
                dot_prod(pdx, &dx) / (p_nrm * step_n)
            } else {
                0.0
            };
            let gap_worsened = prev_abs_gap.is_some_and(|pg| abs_gap > pg * 1.35 + 2e-5);
            if dir_cos < -0.45 {
                // Exact bounce across a crossing seam/cusp: damp step directly to bisect the seam
                step_damp = (step_damp * 0.5).max(0.02);
                trust_r = (trust_r * 0.5).max(5e-4);
            } else if gap_worsened {
                trust_r = (trust_r * 0.6).max(1e-3);
            } else if dir_cos > 0.35 && prev_abs_gap.is_some_and(|pg| abs_gap < pg * 0.95) {
                step_damp = (step_damp * 1.25).min(1.0);
                trust_r = (trust_r * 1.25).min(opts.max_step_bohr);
            }
        }
        // Exact Bearpark-Robb-Schlegel / Harvey linearized Newton step along the seam normal x1_hat
        // when close to the crossing seam (gap(x + dx) ≈ gap + dg_norm * dx_n = 0).
        if dg_norm > 1e-3 && abs_gap < 0.02 {
            let dx_newton_n = -gap_eh / dg_norm;
            let n_cap = trust_r.min(0.05);
            dx_norm_c = (dx_newton_n * step_damp).clamp(-n_cap, n_cap);
        } else if dg_norm > 1e-3 && abs_gap < 0.05 {
            let lin_dist = (abs_gap / dg_norm).max(5e-4);
            let n_cap = (1.5 * lin_dist).min(trust_r);
            if dx_norm_c.abs() > n_cap {
                dx_norm_c = dx_norm_c.signum() * n_cap;
            }
        }
        // Cap tangent component to trust_r and guard against bloated inverse-Hessian spikes
        // when close to the crossing minimum (g_perp_norm small).
        let perp_nrm = dot_prod(&dx_perp, &dx_perp).sqrt();
        let perp_cap = if g_perp_norm < 0.02 {
            trust_r.min((12.0 * g_perp_norm).max(1e-3))
        } else {
            trust_r
        };
        if perp_nrm > perp_cap && perp_nrm > 0.0 {
            let sc = perp_cap / perp_nrm;
            for v in &mut dx_perp {
                *v *= sc;
            }
        }
        dx = dx_perp
            .iter()
            .zip(x1_hat.iter())
            .map(|(&dp, &xh)| dp * step_damp + dx_norm_c * xh)
            .collect();
        let step_norm = dot_prod(&dx, &dx).sqrt();
        if step_norm > opts.max_step_bohr && step_norm > 0.0 {
            let scale = opts.max_step_bohr / step_norm;
            for v in &mut dx {
                *v *= scale;
            }
        }
        let applied_step = dot_prod(&dx, &dx).sqrt();

        history.push(MecpStepRecord {
            step,
            e1_hartree: ev.e1,
            e2_hartree: ev.e2,
            gap_eh,
            gap_ev: gap_eh * HARTREE_TO_EV,
            g_perp_max,
            g_perp_norm,
            g_eff_norm,
            step_norm_bohr: applied_step,
            grad_angle_deg,
            diff_grad_norm: dg_norm,
        });
        if opts.heartbeat {
            eprintln!(
                "[MECP] step={step:2} | E1={:.8} E2={:.8} gap={:+.3e} Eh max|g_perp|={g_perp_max:.3e} |g_eff|={g_eff_norm:.3e} |dx|={applied_step:.4} ang={grad_angle_deg:.1}",
                ev.e1, ev.e2, gap_eh
            );
        }

        prev_x = Some(x.clone());
        prev_g = Some(g_eff);
        prev_dx = Some(dx.clone());
        prev_abs_gap = Some(abs_gap);
        for i in 0..ndof {
            x[i] += dx[i];
        }
        if let Some(ref cp_path) = opts.checkpoint_path {
            save_mecp_checkpoint(cp_path, step, &x, prev_x.as_ref(), prev_g.as_ref(), &h_inv, &history)?;
        }
        steps_done = step + 1;
    }

    // Optional SOMF(1X) SOC evaluation at the converged S1/T1 MECP
    let soc_cm1 = if converged && opts.compute_soc && matches!(opts.states, MecpStates::S1T1 { .. }) {
        let ev_soc = eval_mecp_point(&last_mol, basis_name, opts, &mut cas_mo_cache, true)?;
        total_gpu_k += ev_soc.gpu_k;
        total_gpu_fb += ev_soc.gpu_fb;
        ev_soc.soc_cm1
    } else {
        None
    };

    let crossing_type = if last_angle >= 120.0 {
        "peaked".to_string()
    } else {
        "sloped".to_string()
    };

    Ok(MecpResult {
        converged,
        steps: steps_done,
        molecule: last_mol,
        e1_hartree: last_e1,
        e2_hartree: last_e2,
        gap_eh: last_gap,
        gap_ev: last_gap * HARTREE_TO_EV,
        g_perp_max: last_gp_max,
        g_perp_norm: last_gp_norm,
        g_eff_norm: last_ge_norm,
        grad_angle_deg: last_angle,
        crossing_type,
        soc_cm1,
        history,
        gpu_kernel_invocations: total_gpu_k,
        gpu_fallback_invocations: total_gpu_fb,
    })
}

/// Smooth C^inf Levine–Coe–Martínez (2008, *J. Phys. Chem. B* **112**, 405) penalty-function
/// optimizer for same-spin `SA-CASSCF` conical intersections:
///   F(x) = 0.5*(E1 + E2) + sigma * (dE^2 / (dE + alpha_p)),  dE = |E2 - E1|.
/// Adaptive outer sigma escalation drives `|dE| < opts.gap_tol` while BFGS guarantees `g_perp -> 0`.
fn optimize_ci_penalty_lcm(
    mol_init: &Molecule,
    basis_name: &str,
    opts: &MecpOptions,
) -> Result<MecpResult, CalcError> {
    let n_atoms = mol_init.atoms.len();
    let ndof = 3 * n_atoms;
    let alpha_p = 0.002f64;
    let mut sigma = 3.5f64;

    let mut x = coords_from_mol(mol_init);
    let mut h_inv = vec![0.0f64; ndof * ndof];
    for i in 0..ndof {
        h_inv[i * ndof + i] = 0.5;
    }
    let mut prev_x: Option<Vec<f64>> = None;
    let mut prev_gf: Option<Vec<f64>> = None;
    let mut accepted_x = x.clone();
    let mut accepted_f = f64::INFINITY;
    let mut history = Vec::new();
    let mut total_gpu_k = 0usize;
    let mut total_gpu_fb = 0usize;
    let mut cas_mo_cache: Option<Matrix2D> = None;

    let mut converged = false;
    let mut last_e1 = 0.0;
    let mut last_e2 = 0.0;
    let mut last_gap = 0.0;
    let mut last_gp_max = f64::INFINITY;
    let mut last_gp_norm = f64::INFINITY;
    let mut last_gf_norm = f64::INFINITY;
    let mut last_angle = 0.0;
    let mut last_mol = mol_with_coords(mol_init, &x);
    let mut steps_done = 0usize;
    let mut sigma_steps = 0usize;
    let mut trust_r = opts.max_step_bohr.clamp(0.02, 0.15);

    for step in 0..opts.max_steps {
        steps_done = step + 1;
        sigma_steps += 1;
        let cur_mol = mol_with_coords(mol_init, &x);
        let ev = eval_mecp_point(&cur_mol, basis_name, opts, &mut cas_mo_cache, false)?;
        total_gpu_k += ev.gpu_k;
        total_gpu_fb += ev.gpu_fb;

        let gap_eh = ev.e2 - ev.e1;
        let abs_gap = gap_eh.abs();
        let sign_g = if gap_eh >= 0.0 { 1.0 } else { -1.0 };

        let mut dg: Vec<f64> = ev.g2.iter().zip(ev.g1.iter()).map(|(&a, &b)| a - b).collect();
        project_tr_rot(&cur_mol, &mut dg);
        let dg_norm = dot_prod(&dg, &dg).sqrt();
        let x1_hat: Vec<f64> = if dg_norm > 1e-12 {
            dg.iter().map(|&v| v / dg_norm).collect()
        } else {
            vec![0.0; ndof]
        };
        let mut g_avg: Vec<f64> = ev
            .g1
            .iter()
            .zip(ev.g2.iter())
            .map(|(&a, &b)| 0.5 * (a + b))
            .collect();
        project_tr_rot(&cur_mol, &mut g_avg);
        let proj = dot_prod(&g_avg, &x1_hat);
        let mut g_perp: Vec<f64> = g_avg
            .iter()
            .zip(x1_hat.iter())
            .map(|(&ga, &xh)| ga - proj * xh)
            .collect();
        project_tr_rot(&cur_mol, &mut g_perp);
        let g_perp_max = g_perp.iter().fold(0.0f64, |m, &v| m.max(v.abs()));
        let g_perp_norm = dot_prod(&g_perp, &g_perp).sqrt();

        let n1 = dot_prod(&ev.g1, &ev.g1).sqrt();
        let n2 = dot_prod(&ev.g2, &ev.g2).sqrt();
        let cos_ang = if n1 > 1e-12 && n2 > 1e-12 {
            (dot_prod(&ev.g1, &ev.g2) / (n1 * n2)).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let grad_angle_deg = cos_ang.acos().to_degrees();

        // Smooth LCM penalty objective and exact gradient
        let denom = abs_gap + alpha_p;
        let f_val = 0.5 * (ev.e1 + ev.e2) + sigma * (abs_gap * abs_gap) / denom;
        let w_pen = sigma * (abs_gap * abs_gap + 2.0 * alpha_p * abs_gap) / (denom * denom) * sign_g;
        let mut g_f: Vec<f64> = g_avg
            .iter()
            .zip(dg.iter())
            .map(|(&ga, &d)| ga + w_pen * d)
            .collect();
        project_tr_rot(&cur_mol, &mut g_f);
        let gf_norm = dot_prod(&g_f, &g_f).sqrt();
        let gf_max = g_f.iter().fold(0.0f64, |m, &v| m.max(v.abs()));

        // Reject uphill steps (restore last accepted geometry and halve trust radius)
        if accepted_f.is_finite() && f_val > accepted_f + 1e-7 && trust_r > 5e-4 {
            trust_r = (trust_r * 0.4).max(5e-4);
            if let Some(ref pg) = prev_gf {
                let mut dx_r = vec![0.0f64; ndof];
                for i in 0..ndof {
                    dx_r[i] = -pg[i];
                }
                let ax_mol = mol_with_coords(mol_init, &accepted_x);
                project_tr_rot(&ax_mol, &mut dx_r);
                let rn = dot_prod(&dx_r, &dx_r).sqrt();
                if rn > trust_r && rn > 0.0 {
                    let sc = trust_r / rn;
                    for v in &mut dx_r {
                        *v *= sc;
                    }
                }
                for i in 0..ndof {
                    x[i] = accepted_x[i] + dx_r[i];
                }
                continue;
            }
        }
        accepted_x = x.clone();
        accepted_f = f_val;

        last_e1 = ev.e1;
        last_e2 = ev.e2;
        last_gap = gap_eh;
        last_gp_max = g_perp_max;
        last_gp_norm = g_perp_norm;
        last_gf_norm = gf_norm;
        last_angle = grad_angle_deg;
        last_mol = cur_mol.clone();

        if abs_gap <= opts.gap_tol && g_perp_max <= opts.max_g_perp {
            converged = true;
            history.push(MecpStepRecord {
                step,
                e1_hartree: ev.e1,
                e2_hartree: ev.e2,
                gap_eh,
                gap_ev: gap_eh * HARTREE_TO_EV,
                g_perp_max,
                g_perp_norm,
                g_eff_norm: gf_norm,
                step_norm_bohr: 0.0,
                grad_angle_deg,
                diff_grad_norm: dg_norm,
            });
            if opts.heartbeat {
                eprintln!(
                    "[MECP-CI] step={step:2} CONVERGED (sigma={sigma:.1}) | E1={:.8} E2={:.8} gap={:+.3e} Eh ({:+.5} eV) max|g_perp|={g_perp_max:.3e} angle={grad_angle_deg:.1} deg",
                    ev.e1, ev.e2, gap_eh, gap_eh * HARTREE_TO_EV
                );
            }
            if let Some(ref cp_path) = opts.checkpoint_path {
                save_mecp_checkpoint(cp_path, step, &x, prev_x.as_ref(), prev_gf.as_ref(), &h_inv, &history)?;
            }
            break;
        }

        // Escalate sigma smoothly once F(x) is near a stationary point for current penalty weight
        if (gf_max < opts.max_g_perp * 3.0 || sigma_steps >= 30) && abs_gap > opts.gap_tol {
            sigma = (sigma * 2.5).min(500.0);
            sigma_steps = 0;
            prev_x = None;
            prev_gf = None;
            h_inv.fill(0.0);
            for i in 0..ndof {
                h_inv[i * ndof + i] = 0.25;
            }
            trust_r = trust_r.min(0.02);
            let w_new = sigma * (abs_gap * abs_gap + 2.0 * alpha_p * abs_gap) / (denom * denom) * sign_g;
            g_f = g_avg
                .iter()
                .zip(dg.iter())
                .map(|(&ga, &d)| ga + w_new * d)
                .collect();
            project_tr_rot(&cur_mol, &mut g_f);
            accepted_f = 0.5 * (ev.e1 + ev.e2) + sigma * (abs_gap * abs_gap) / denom;
        } else {
            trust_r = (trust_r * 1.2).min(opts.max_step_bohr);
        }

        // Standard safeguarded BFGS update on smooth scalar potential F(x)
        if let (Some(ref px), Some(ref pg)) = (&prev_x, &prev_gf) {
            let s: Vec<f64> = x.iter().zip(px.iter()).map(|(&a, &b)| a - b).collect();
            let y: Vec<f64> = g_f.iter().zip(pg.iter()).map(|(&a, &b)| a - b).collect();
            let sy = dot_prod(&s, &y);
            let s_nrm = dot_prod(&s, &s).sqrt();
            let y_nrm = dot_prod(&y, &y).sqrt();
            if sy > 1e-12 && sy > 1e-3 * s_nrm * y_nrm {
                let rho = 1.0 / sy;
                let mut hy = vec![0.0f64; ndof];
                for i in 0..ndof {
                    let mut sum = 0.0;
                    for j in 0..ndof {
                        sum += h_inv[i * ndof + j] * y[j];
                    }
                    hy[i] = sum;
                }
                let yhy = dot_prod(&y, &hy);
                let factor = rho * (1.0 + rho * yhy);
                for i in 0..ndof {
                    for j in 0..ndof {
                        h_inv[i * ndof + j] +=
                            factor * s[i] * s[j] - rho * (hy[i] * s[j] + s[i] * hy[j]);
                    }
                }
            } else if sy < 0.0 {
                h_inv.fill(0.0);
                for i in 0..ndof {
                    h_inv[i * ndof + i] = 0.5;
                }
            }
        }

        let mut dx = vec![0.0f64; ndof];
        for i in 0..ndof {
            let mut sum = 0.0;
            for j in 0..ndof {
                sum -= h_inv[i * ndof + j] * g_f[j];
            }
            dx[i] = sum;
        }
        project_tr_rot(&cur_mol, &mut dx);
        if dot_prod(&dx, &g_f) >= 0.0 {
            h_inv.fill(0.0);
            for i in 0..ndof {
                h_inv[i * ndof + i] = 0.5;
                dx[i] = -0.5 * g_f[i];
            }
        }
        let sn = dot_prod(&dx, &dx).sqrt();
        if sn > trust_r && sn > 0.0 {
            let sc = trust_r / sn;
            for v in &mut dx {
                *v *= sc;
            }
        }
        let applied = dot_prod(&dx, &dx).sqrt();
        history.push(MecpStepRecord {
            step,
            e1_hartree: ev.e1,
            e2_hartree: ev.e2,
            gap_eh,
            gap_ev: gap_eh * HARTREE_TO_EV,
            g_perp_max,
            g_perp_norm,
            g_eff_norm: gf_norm,
            step_norm_bohr: applied,
            grad_angle_deg,
            diff_grad_norm: dg_norm,
        });
        if opts.heartbeat {
            eprintln!(
                "[MECP-CI] step={step:2} s={sigma:5.1} | E1={:.8} E2={:.8} gap={:+.3e} max|g_p|={g_perp_max:.3e} |gF|={gf_norm:.3e} |dx|={applied:.4} ang={grad_angle_deg:.1}",
                ev.e1, ev.e2, gap_eh
            );
        }
        prev_x = Some(x.clone());
        prev_gf = Some(g_f);
        for i in 0..ndof {
            x[i] += dx[i];
        }
        if let Some(ref cp_path) = opts.checkpoint_path {
            save_mecp_checkpoint(cp_path, step, &x, prev_x.as_ref(), prev_gf.as_ref(), &h_inv, &history)?;
        }
    }

    let crossing_type = if last_angle >= 120.0 {
        "peaked".to_string()
    } else {
        "sloped".to_string()
    };

    Ok(MecpResult {
        converged,
        steps: steps_done,
        molecule: last_mol,
        e1_hartree: last_e1,
        e2_hartree: last_e2,
        gap_eh: last_gap,
        gap_ev: last_gap * HARTREE_TO_EV,
        g_perp_max: last_gp_max,
        g_perp_norm: last_gp_norm,
        g_eff_norm: last_gf_norm,
        grad_angle_deg: last_angle,
        crossing_type,
        soc_cm1: None,
        history,
        gpu_kernel_invocations: total_gpu_k,
        gpu_fallback_invocations: total_gpu_fb,
    })
}

fn save_mecp_checkpoint(
    path: &str,
    step: usize,
    coords_bohr: &[f64],
    prev_coords: Option<&Vec<f64>>,
    prev_g_eff: Option<&Vec<f64>>,
    h_inv: &[f64],
    history: &[MecpStepRecord],
) -> Result<(), CalcError> {
    let cp = MecpCheckpoint {
        step,
        coords_bohr: coords_bohr.to_vec(),
        prev_coords: prev_coords.cloned(),
        prev_g_eff: prev_g_eff.cloned(),
        h_inv: h_inv.to_vec(),
        history: history.to_vec(),
    };
    let json = serde_json::to_string_pretty(&cp).map_err(|e| CalcError::Internal(e.to_string()))?;
    std::fs::write(path, json).map_err(|e| CalcError::Internal(e.to_string()))
}

/// Summary record for one step of state-specific `CASSCF` / `SA-CASSCF` geometry optimization.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CasscfOptStepRecord {
    pub step: usize,
    pub state_energy_hartree: f64,
    pub e_sa_hartree: f64,
    pub max_force: f64,
    pub rms_force: f64,
    pub step_norm_bohr: f64,
}

/// Result of a state-specific `CASSCF` / `SA-CASSCF` BFGS geometry optimization.
#[derive(Debug, Clone)]
pub struct CasscfOptResult {
    pub converged: bool,
    pub steps: usize,
    pub molecule: Molecule,
    pub final_energy_hartree: f64,
    pub e_sa_hartree: f64,
    pub max_force: f64,
    pub rms_force: f64,
    pub history: Vec<CasscfOptStepRecord>,
    pub gpu_kernel_invocations: usize,
    pub gpu_fallback_invocations: usize,
}

/// Optimizes a single-state `CASSCF` or equal-weight `SA-CASSCF` root (`root` 0-based)
/// using projected BFGS with Löwdin warm-start across geometry steps.
#[allow(clippy::too_many_arguments)]
pub fn optimize_casscf_geometry(
    mol_init: &Molecule,
    basis_name: &str,
    cas_opts_in: &CasscfOptions,
    scf_opts: &ScfOptions,
    root: usize,
    max_steps: usize,
    max_force_tol: f64,
    rms_force_tol: f64,
    max_step_bohr: f64,
) -> Result<CasscfOptResult, CalcError> {
    let n_atoms = mol_init.atoms.len();
    let ndof = 3 * n_atoms;
    let mut cas_opts = cas_opts_in.clone();
    cas_opts.conv_grad = cas_opts.conv_grad.min(1e-7);
    cas_opts.conv_energy = cas_opts.conv_energy.min(1e-10);
    cas_opts.max_iter = cas_opts.max_iter.max(250);
    let n_tot_e = mol_init.nelectron()?;

    let mut x = coords_from_mol(mol_init);
    let mut h_inv = vec![0.0f64; ndof * ndof];
    for i in 0..ndof {
        h_inv[i * ndof + i] = 0.7;
    }
    let mut prev_x: Option<Vec<f64>> = None;
    let mut prev_g: Option<Vec<f64>> = None;
    let mut mo_cache: Option<Matrix2D> = None;
    let mut history = Vec::new();
    let mut total_gpu_k = 0usize;
    let mut total_gpu_fb = 0usize;
    let mut converged = false;
    let mut last_e = 0.0;
    let mut last_esa = 0.0;
    let mut last_max_f = f64::INFINITY;
    let mut last_rms_f = f64::INFINITY;
    let mut last_mol = mol_with_coords(mol_init, &x);
    let mut steps_done = 0usize;

    for step in 0..max_steps {
        steps_done = step + 1;
        let cur_mol = mol_with_coords(mol_init, &x);
        let bs = BasisSet::from_name(basis_name, &cur_mol)?;
        let c_init = if let Some(ref prev_c) = mo_cache {
            let s_new = calchem_int::compute_overlap(&bs);
            if let Some(re) = reorthogonalize_mo(prev_c, &s_new) {
                re
            } else {
                let (wfn, _) = rhf_with_guess_with_engines(&cur_mol, &bs, scf_opts, None)?;
                total_gpu_k += wfn.diagnostics.gpu_kernel_invocations;
                total_gpu_fb += wfn.diagnostics.gpu_fallback_invocations;
                mo_matrix_from_rhf(&wfn)
            }
        } else {
            let (wfn, _) = rhf_with_guess_with_engines(&cur_mol, &bs, scf_opts, None)?;
            total_gpu_k += wfn.diagnostics.gpu_kernel_invocations;
            total_gpu_fb += wfn.diagnostics.gpu_fallback_invocations;
            mo_matrix_from_rhf(&wfn)
        };
        let cas_res = run_casscf_with_options(
            &cur_mol,
            &bs,
            &c_init,
            n_tot_e,
            &cas_opts,
            scf_opts.relativistic,
            scf_opts.spherical,
        )?;
        total_gpu_k += cas_res.gpu_kernel_invocations;
        total_gpu_fb += cas_res.gpu_fallback_invocations;
        mo_cache = Some(cas_res.mo_coeffs.clone());

        let g_res = casscf_nuclear_gradient(
            &cur_mol,
            &bs,
            &cas_res,
            &CasscfGradOptions {
                root,
                use_gpu: scf_opts.use_gpu,
                ..Default::default()
            },
        )?;
        total_gpu_k += g_res.gpu_kernel_invocations;
        total_gpu_fb += g_res.gpu_fallback_invocations;

        let mut g = flatten_grad(&g_res.gradient);
        project_tr_rot(&cur_mol, &mut g);
        let max_f = g.iter().fold(0.0f64, |m, &v| m.max(v.abs()));
        let rms_f = (dot_prod(&g, &g) / (ndof as f64)).sqrt();
        last_e = g_res.state_energy_hartree;
        last_esa = g_res.e_sa_hartree;
        last_max_f = max_f;
        last_rms_f = rms_f;
        last_mol = cur_mol.clone();

        if max_f <= max_force_tol && rms_f <= rms_force_tol {
            converged = true;
            history.push(CasscfOptStepRecord {
                step,
                state_energy_hartree: last_e,
                e_sa_hartree: last_esa,
                max_force: max_f,
                rms_force: rms_f,
                step_norm_bohr: 0.0,
            });
            if cas_opts.heartbeat {
                eprintln!(
                    "[CASSCF-OPT] step={step:2} CONVERGED | E(r{root})={last_e:.10} max_f={max_f:.3e} rms_f={rms_f:.3e}"
                );
            }
            break;
        }

        if let (Some(ref px), Some(ref pg)) = (&prev_x, &prev_g) {
            let s: Vec<f64> = x.iter().zip(px.iter()).map(|(&a, &b)| a - b).collect();
            let y: Vec<f64> = g.iter().zip(pg.iter()).map(|(&a, &b)| a - b).collect();
            let sy = dot_prod(&s, &y);
            if sy > 1e-12 {
                let rho = 1.0 / sy;
                let mut hy = vec![0.0f64; ndof];
                for i in 0..ndof {
                    let mut sum = 0.0;
                    for j in 0..ndof {
                        sum += h_inv[i * ndof + j] * y[j];
                    }
                    hy[i] = sum;
                }
                let yhy = dot_prod(&y, &hy);
                let factor = rho * (1.0 + rho * yhy);
                for i in 0..ndof {
                    for j in 0..ndof {
                        h_inv[i * ndof + j] +=
                            factor * s[i] * s[j] - rho * (hy[i] * s[j] + s[i] * hy[j]);
                    }
                }
            }
        }
        let mut dx = vec![0.0f64; ndof];
        for i in 0..ndof {
            let mut sum = 0.0;
            for j in 0..ndof {
                sum -= h_inv[i * ndof + j] * g[j];
            }
            dx[i] = sum;
        }
        project_tr_rot(&cur_mol, &mut dx);
        if dot_prod(&dx, &g) >= 0.0 {
            h_inv.fill(0.0);
            for i in 0..ndof {
                h_inv[i * ndof + i] = 0.5;
                dx[i] = -0.5 * g[i];
            }
        }
        let step_n = dot_prod(&dx, &dx).sqrt();
        if step_n > max_step_bohr && step_n > 0.0 {
            let sc = max_step_bohr / step_n;
            for v in &mut dx {
                *v *= sc;
            }
        }
        let applied = dot_prod(&dx, &dx).sqrt();
        history.push(CasscfOptStepRecord {
            step,
            state_energy_hartree: last_e,
            e_sa_hartree: last_esa,
            max_force: max_f,
            rms_force: rms_f,
            step_norm_bohr: applied,
        });
        if cas_opts.heartbeat {
            eprintln!(
                "[CASSCF-OPT] step={step:2} | E(r{root})={last_e:.10} max_f={max_f:.3e} rms_f={rms_f:.3e} |dx|={applied:.4}"
            );
        }
        prev_x = Some(x.clone());
        prev_g = Some(g);
        for i in 0..ndof {
            x[i] += dx[i];
        }
    }

    Ok(CasscfOptResult {
        converged,
        steps: steps_done,
        molecule: last_mol,
        final_energy_hartree: last_e,
        e_sa_hartree: last_esa,
        max_force: last_max_f,
        rms_force: last_rms_f,
        history,
        gpu_kernel_invocations: total_gpu_k,
        gpu_fallback_invocations: total_gpu_fb,
    })
}
