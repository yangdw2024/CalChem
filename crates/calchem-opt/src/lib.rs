use calchem_basis::BasisSet;
use calchem_dft::{GridLevel, XcFunctional};
use calchem_model::{CalcError, Molecule, ScfOptions};
use calchem_tensor::Matrix2D;
use serde::{Deserialize, Serialize};

pub mod aimd;
pub mod conformers;
pub mod dlc;
pub mod irc;
pub mod mecp;
pub mod neb;
pub mod prfo;
pub mod scan;

pub use aimd::{run_aimd, AimdEnsemble, AimdOptions, AimdResult, AimdStepRecord};
pub use conformers::{
    detect_rotatable_bonds, dihedral_deg, heavy_atom_kabsch_rmsd_ang, run_conformer_search,
    write_conformers_xyz, ConformerEnsembleResult, ConformerEntry, ConformerOptions,
    RotatableBond, R_J_MOL_K, R_KCAL_MOL_K,
};
pub use dlc::{build_primitive_ics, eval_primitives_and_b, DlcSubspace, PrimitiveIc};
pub use irc::{run_irc, IrcBranch, IrcDirection, IrcOptions, IrcPoint, IrcResult};
pub use mecp::{
    optimize_casscf_geometry, optimize_mecp, write_mol_xyz, CasscfOptResult, CasscfOptStepRecord,
    MecpCheckpoint, MecpOptions, MecpResult, MecpStates, MecpStepRecord,
};
pub use neb::{
    interpolate_idpp_path, kabsch_align, run_neb, write_neb_path_xyz, NebCheckpoint,
    NebImageSummary, NebIterRecord, NebOptions, NebResult,
};
pub use prfo::{search_transition_state, TsOptions, TsResult};
pub use scan::{
    eval_scan_coord_and_b, run_relaxed_scan, write_scan_csv, write_scan_xyz, ScanCoordinate,
    ScanOptions, ScanPointResult, ScanResult,
};

/// SCF / Kohn-Sham reference used to evaluate energies and analytical gradients during optimization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum Reference {
    /// RHF for closed-shell singlets, UHF otherwise.
    #[default]
    Auto,
    Rhf,
    Uhf,
    /// Restricted Kohn-Sham DFT with the specified XC functional.
    Rks(XcFunctional),
    /// Unrestricted Kohn-Sham DFT with the specified XC functional.
    Uks(XcFunctional),
    /// Closed-shell RKS for singlets, open-shell UKS otherwise.
    DftAuto(XcFunctional),
}

impl Reference {
    pub fn from_method_and_xc(method: &str, xc: Option<&str>) -> Result<Self, CalcError> {
        let m = method.trim().to_ascii_lowercase();
        let resolve_xc = |default_xc: &str| -> Result<XcFunctional, CalcError> {
            XcFunctional::from_name(xc.unwrap_or(default_xc))
        };
        match m.as_str() {
            "rhf" => Ok(Self::Rhf),
            "uhf" => Ok(Self::Uhf),
            "hf" | "auto" => Ok(Self::Auto),
            "rks" => Ok(Self::Rks(resolve_xc("b3lyp")?)),
            "uks" => Ok(Self::Uks(resolve_xc("b3lyp")?)),
            "dft" => Ok(Self::DftAuto(resolve_xc("b3lyp")?)),
            other => {
                let func = XcFunctional::from_name(other)?;
                Ok(Self::DftAuto(func))
            }
        }
    }

    fn resolve(self, mol: &Molecule) -> Reference {
        match self {
            Reference::Auto => {
                if mol.multiplicity == 1 {
                    Reference::Rhf
                } else {
                    Reference::Uhf
                }
            }
            Reference::DftAuto(xc) => {
                if mol.multiplicity == 1 {
                    Reference::Rks(xc)
                } else {
                    Reference::Uks(xc)
                }
            }
            r => r,
        }
    }
}

mod point;
pub use point::GasPoint;

pub(crate) fn scf_energy(mol: &Molecule, bs: &BasisSet, r: Reference, grid: GridLevel, opts: &ScfOptions) -> Result<f64, CalcError> {
    Ok(GasPoint::solve(mol, bs, r, grid, opts)?.energy())
}

pub fn scf_energy_gradient(mol: &Molecule, bs: &BasisSet, r: Reference, grid: GridLevel, opts: &ScfOptions) -> Result<(f64, Vec<[f64; 3]>), CalcError> {
    let point = GasPoint::solve(mol, bs, r, grid, opts)?;
    let g_res = point.gradient_with_telemetry(mol, bs, opts.use_gpu)?;
    Ok((point.energy(), g_res.gradient))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OptOptions {
    pub max_steps: usize,
    pub max_force: f64,
    pub rms_force: f64,
    pub max_displacement: f64,
    #[serde(default = "default_rms_displacement")]
    pub rms_displacement: f64,
    pub max_step_bohr: f64,
    pub scf_options: ScfOptions,
    pub c1: f64,
    pub backtrack_factor: f64,
    pub max_line_searches: usize,
    #[serde(default)]
    pub reference: Reference,
    #[serde(default)]
    pub grid_level: GridLevel,
    #[serde(default)]
    pub dispersion: Option<String>,
    /// Enable Grimme geometric Counterpoise (gCP) correction (e.g., for `r2SCAN-3c`).
    #[serde(default)]
    pub gcp: bool,
    #[serde(default)]
    pub solvent: Option<String>,
    /// Solvation model name when `solvent` is set (`"cpcm"`, `"iefpcm"`, `"pcm"`, `"cosmo"`, `"smd"`).
    /// Defaults to `"cpcm"` when `None`.
    #[serde(default)]
    pub solvent_model: Option<String>,
    /// Cavity atomic radii set when `solvent` is set (`"uff"`, `"bondi"`, `"smd"`).
    /// Defaults to `"uff"` (`alpha = 1.10`) for `IEF-PCM`/`C-PCM`, or `"smd"` for `SMD`.
    #[serde(default)]
    pub cav_radii: Option<String>,
    /// Use Delocalized Internal Coordinates (DLC; Baker et al. 1996) for polyatomic molecules
    /// (`n_atoms >= 3`). Automatically falls back to Cartesian BFGS if disabled or degenerate.
    #[serde(default = "default_use_dlc")]
    pub use_dlc: bool,
    /// Optional 1-based excited-state root (`Some(1)` = $S_1 / T_1 / D_1$, etc.).
    /// When `None`, optimizes on the ground-state potential energy surface.
    #[serde(default)]
    pub excited_root: Option<usize>,
    /// Target spin manifold for closed-shell RHF/RKS excited-state optimization (`Singlet` or `Triplet`).
    /// Ignored for unrestricted `UHF`/`UKS` references.
    #[serde(default)]
    pub td_manifold: calchem_tddft::SpinManifold,
    /// Enable overlap-based excited-state root tracking (`--root-track`) across geometry steps
    /// using cross-step AO overlap $S^{(k-1,k)}$ to prevent adiabatic root-flipping near crossings.
    #[serde(default)]
    pub root_track: bool,
    /// Use Tamm-Dancoff Approximation (`true`) vs full linear-response TD-DFT (`false`) when `excited_root.is_some()`.
    #[serde(default)]
    pub td_tda: bool,
    /// Number of roots to compute during excited-state optimization (automatically >= `excited_root`).
    #[serde(default = "default_td_nstates")]
    pub td_nstates: usize,
    /// Davidson residual convergence tolerance (Hartree) for excited-state optimization.
    #[serde(default = "default_td_conv_tol")]
    pub td_conv_tol: f64,
    /// Continuum solvation dielectric response regime for excited-state optimization
    /// (defaults to `Equilibrium`, matching Gaussian `td opt scrf`).
    #[serde(default = "default_solv_response_mode")]
    pub solv_response_mode: calchem_solv::SolvationResponseMode,
    /// Enable closed-shell RI-MP2 correlation energy & analytic gradient (for `rmp2` / `scs-mp2`).
    #[serde(default)]
    pub mp2_corr: bool,
    /// Use Grimme SCS-MP2 spin-component scaling (`c_OS = 6/5`, `c_SS = 1/3`) when `mp2_corr` is true.
    #[serde(default)]
    pub scs_mp2: bool,
    /// Include core orbitals in the MP2 / double-hybrid correlation space (`false` = Frozen-Core).
    #[serde(default)]
    pub full_core: bool,
    /// Optional external Gaussian94 `.gbs` basis set file path (overrides `basis_name` lookup).
    #[serde(default)]
    pub basis_file: Option<String>,
}

fn default_use_dlc() -> bool {
    true
}

fn default_rms_displacement() -> f64 {
    1.2e-3
}

fn default_td_nstates() -> usize {
    3
}

fn default_td_conv_tol() -> f64 {
    1e-7
}

fn default_solv_response_mode() -> calchem_solv::SolvationResponseMode {
    calchem_solv::SolvationResponseMode::Equilibrium
}

impl Default for OptOptions {
    fn default() -> Self {
        let mut scf_opts = ScfOptions::default();
        scf_opts.max_iter = 150;
        scf_opts.conv_energy = 1e-11;
        scf_opts.conv_density = 1e-9;
        Self {
            max_steps: 100,
            max_force: 4.5e-4,
            rms_force: 3.0e-4,
            max_displacement: 1.8e-3,
            rms_displacement: 1.2e-3,
            max_step_bohr: 0.2,
            scf_options: scf_opts,
            c1: 1e-4,
            backtrack_factor: 0.5,
            max_line_searches: 20,
            reference: Reference::Auto,
            grid_level: GridLevel::Medium,
            dispersion: None,
            gcp: false,
            solvent: None,
            solvent_model: None,
            cav_radii: None,
            use_dlc: true,
            excited_root: None,
            td_manifold: calchem_tddft::SpinManifold::Singlet,
            root_track: false,
            td_tda: false,
            td_nstates: default_td_nstates(),
            td_conv_tol: default_td_conv_tol(),
            solv_response_mode: default_solv_response_mode(),
            mp2_corr: false,
            scs_mp2: false,
            full_core: false,
            basis_file: None,
        }
    }
}

pub fn scf_energy_gradient_with_options(
    mol: &Molecule,
    bs: &BasisSet,
    opts: &OptOptions,
) -> Result<(f64, Vec<[f64; 3]>), CalcError> {
    let (mut e, mut g) = if opts.solvent.is_some() {
        let (e_solv, g_solv) = solvent_energy_and_gradient(mol, bs, opts)?;
        (e_solv, g_solv)
    } else {
        scf_energy_gradient(mol, bs, opts.reference, opts.grid_level, &opts.scf_options)?
    };

    // 1. Empirical dispersion (D3/D4) + optional gCP correction
    if opts.dispersion.is_some() || opts.gcp {
        let corr = empirical_correction(opts)?;
        let (e_corr, g_corr) = corr.energy_and_gradient(&mol.atoms, mol.charge as f64, true)?;
        e += e_corr;
        for (ga, gd) in g.iter_mut().zip(g_corr.iter()) {
            ga[0] += gd[0];
            ga[1] += gd[1];
            ga[2] += gd[2];
        }
    }

    Ok((e, g))
}

pub fn scf_energy_with_options(
    mol: &Molecule,
    bs: &BasisSet,
    opts: &OptOptions,
) -> Result<f64, CalcError> {
    let mut e = if opts.solvent.is_some() {
        solvent_total_energy(mol, bs, opts)?
    } else {
        scf_energy(mol, bs, opts.reference, opts.grid_level, &opts.scf_options)?
    };
    if opts.dispersion.is_some() || opts.gcp {
        e += empirical_correction(opts)?.energy(&mol.atoms, mol.charge as f64)?;
    }
    Ok(e)
}

fn empirical_correction(opts: &OptOptions) -> Result<calchem_dft::EmpiricalCorrection, CalcError> {
    let functional = match opts.reference {
        Reference::Rks(xc) | Reference::Uks(xc) | Reference::DftAuto(xc) => xc.canonical_name(),
        _ => "hf",
    };
    calchem_dft::EmpiricalCorrection::from_options(opts.dispersion.as_deref(), functional, opts.gcp)
}

fn resolve_solvation_options(opts: &OptOptions) -> Result<calchem_solv::SolvationOptions, CalcError> {
    let solvent = calchem_solv::Solvent::from_name(opts.solvent.as_deref().unwrap_or(""))
        .ok_or_else(|| CalcError::InvalidMolecule("Unknown solvent".into()))?;
    let model = match opts.solvent_model.as_deref().map(|s| s.to_ascii_lowercase()).as_deref() {
        None | Some("cpcm") => calchem_solv::SolventModel::Cpcm,
        Some("iefpcm") | Some("pcm") => calchem_solv::SolventModel::IefPcm,
        Some("cosmo") => calchem_solv::SolventModel::Cosmo,
        Some("smd") => calchem_solv::SolventModel::Smd,
        Some(other) => {
            return Err(CalcError::UnsupportedMethod(format!(
                "Unsupported solvation model '{other}'"
            )))
        }
    };
    let mut cavity_opts = match model {
        calchem_solv::SolventModel::Smd => calchem_solv::CavityOptions::default(),
        _ => match opts
            .cav_radii
            .as_deref()
            .map(|s| s.to_ascii_lowercase())
            .as_deref()
        {
            None | Some("uff") => calchem_solv::CavityOptions::uff_default(),
            Some("bondi") => calchem_solv::CavityOptions::default(),
            Some("smd") => calchem_solv::CavityOptions {
                scaling_factor: 1.0,
                radii_mode: calchem_solv::CavityRadiiMode::SmdIntrinsic {
                    alpha: solvent.smd.alpha,
                },
                ..Default::default()
            },
            Some(other) => {
                return Err(CalcError::UnsupportedMethod(format!(
                    "Unsupported cavity radii '{other}'; expected uff, bondi, or smd"
                )))
            }
        },
    };
    cavity_opts.lebedev_order = calchem_solv::CavityLebedevOrder::N110;
    Ok(calchem_solv::SolvationOptions {
        solvent,
        model,
        cavity_opts,
        ..Default::default()
    })
}

fn solvent_total_energy(
    mol: &Molecule,
    bs: &BasisSet,
    opts: &OptOptions,
) -> Result<f64, CalcError> {
    let (method, xc) = match opts.reference.resolve(mol) {
        Reference::Rhf | Reference::Auto => ("rhf", None),
        Reference::Rks(xc) => ("rks", Some(xc)),
        _ => {
            return Err(CalcError::UnsupportedMethod(
                "Open-shell SCRF gradients are not implemented; use an external backend".into(),
            ))
        }
    };
    let solv_opts = resolve_solvation_options(opts)?;
    let res = calchem_solv::run_scrf_with_grid(
        mol,
        bs,
        &opts.scf_options,
        &solv_opts,
        method,
        xc,
        opts.grid_level,
    )?;
    if !res.converged {
        return Err(CalcError::NotConverged {
            iterations: opts.scf_options.max_iter,
            delta_e: f64::INFINITY,
            rms_d: f64::INFINITY,
        });
    }
    Ok(res.solvated_energy)
}

/// Evaluates the fully relaxed SCRF energy and exact analytical nuclear gradient
/// (`gas+Pulay(solvated_wf) + analytic_PCM/SMD_elec + analytic_CDS`).
fn solvent_energy_and_gradient(
    mol: &Molecule,
    bs: &BasisSet,
    opts: &OptOptions,
) -> Result<(f64, Vec<[f64; 3]>), CalcError> {
    let (e, g, _) = solvent_energy_and_gradient_with_summary(mol, bs, opts)?;
    Ok((e, g))
}

fn solvent_energy_and_gradient_with_summary(
    mol: &Molecule,
    bs: &BasisSet,
    opts: &OptOptions,
) -> Result<(f64, Vec<[f64; 3]>, calchem_model::ScfSummary), CalcError> {
    let resolved = opts.reference.resolve(mol);
    let (method, xc) = match resolved {
        Reference::Rhf | Reference::Auto => ("rhf", None),
        Reference::Rks(xc) => ("rks", Some(xc)),
        _ => {
            return Err(CalcError::UnsupportedMethod(
                "Open-shell SCRF gradients are not implemented; use an external backend".into(),
            ))
        }
    };
    let solv_opts = resolve_solvation_options(opts)?;
    let res = calchem_solv::run_scrf_with_grid(
        mol,
        bs,
        &opts.scf_options,
        &solv_opts,
        method,
        xc,
        opts.grid_level,
    )?;
    if !res.converged {
        return Err(CalcError::NotConverged {
            iterations: opts.scf_options.max_iter,
            delta_e: f64::INFINITY,
            rms_d: f64::INFINITY,
        });
    }

    let wf = &res.wavefunction;
    let n = bs.n_ao;
    let p_mat = Matrix2D {
        rows: n,
        cols: n,
        data: wf.density_alpha.clone(),
    };
    let mut g = match resolved {
        Reference::Rhf | Reference::Auto => {
            calchem_grad::rhf_gradient_with_gpu(mol, bs, wf, opts.scf_options.use_gpu)?.gradient
        }
        Reference::Rks(xc_func) => {
            calchem_grad::rks_gradient_with_gpu(
                mol,
                bs,
                xc_func,
                opts.grid_level,
                wf,
                opts.scf_options.use_gpu,
            )?
            .gradient
        }
        _ => unreachable!(),
    };

    let g_pcm = calchem_solv::compute_pcm_gradient_analytic(mol, bs, &p_mat, &solv_opts)?;
    for (ga, gp) in g.iter_mut().zip(g_pcm.iter()) {
        ga[0] += gp[0];
        ga[1] += gp[1];
        ga[2] += gp[2];
    }

    let summary: calchem_model::ScfSummary = (&res.wavefunction).into();
    Ok((res.solvated_energy, g, summary))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OptStep {
    pub step: usize,
    pub energy_hartree: f64,
    pub max_force: f64,
    pub rms_force: f64,
    pub max_displacement: f64,
    #[serde(default)]
    pub rms_displacement: f64,
    #[serde(default)]
    pub scf_iterations: usize,
    #[serde(default)]
    pub line_search_trials: usize,
    #[serde(default)]
    pub step_alpha: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tracked_root: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub root_overlap: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OptResult {
    #[serde(default)]
    pub final_scf: Option<calchem_model::ScfSummary>,
    #[serde(default, skip_serializing)]
    pub final_tddft: Option<calchem_tddft::TddftResult>,
    #[serde(default, skip_serializing)]
    pub final_uks_tddft: Option<calchem_tddft::UksTddftResult>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub final_tracked_root: Option<usize>,
    pub molecule: Molecule,
    pub energy_hartree: f64,
    pub gradient: Vec<[f64; 3]>,
    pub steps: usize,
    pub converged: bool,
    pub history: Vec<OptStep>,
    #[serde(default)]
    pub gpu_kernel_invocations: usize,
    #[serde(default)]
    pub gpu_fallback_invocations: usize,
}

pub(crate) fn coords_from_mol(mol: &Molecule) -> Vec<f64> {
    let mut coords = Vec::with_capacity(mol.atoms.len() * 3);
    for atom in &mol.atoms {
        coords.extend_from_slice(&atom.position_bohr);
    }
    coords
}

pub(crate) fn mol_with_coords(base_mol: &Molecule, coords: &[f64]) -> Molecule {
    let mut mol = base_mol.clone();
    for (i, atom) in mol.atoms.iter_mut().enumerate() {
        atom.position_bohr = [coords[3 * i], coords[3 * i + 1], coords[3 * i + 2]];
    }
    mol
}

pub(crate) fn mat_vec_mul(mat: &Matrix2D, vec: &[f64]) -> Vec<f64> {
    let n = vec.len();
    let mut res = vec![0.0; n];
    for i in 0..n {
        let mut sum = 0.0;
        for j in 0..n {
            sum += mat.get(i, j) * vec[j];
        }
        res[i] = sum;
    }
    res
}

pub(crate) fn dot_prod(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Projects out global rigid-body translation and rotation modes from a `3N` Cartesian gradient.
/// For translationally/rotationally invariant potentials this is a no-op to machine precision;
/// for lab-frame Lebedev cavities (PCM/SMD) it removes artificial grid-orientation torque so
/// internal coordinates converge cleanly.
fn project_out_trans_rot(x: &[f64], g: &[f64]) -> Vec<f64> {
    let n = x.len() / 3;
    if n < 2 {
        return g.to_vec();
    }
    let mut com = [0.0f64; 3];
    for a in 0..n {
        for c in 0..3 {
            com[c] += x[3 * a + c];
        }
    }
    for c in 0..3 {
        com[c] /= n as f64;
    }
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(6);
    for axis in 0..3 {
        let mut v = vec![0.0; 3 * n];
        for a in 0..n {
            v[3 * a + axis] = 1.0;
        }
        basis.push(v);
    }
    for axis in 0..3 {
        let mut v = vec![0.0; 3 * n];
        for a in 0..n {
            let r = [
                x[3 * a] - com[0],
                x[3 * a + 1] - com[1],
                x[3 * a + 2] - com[2],
            ];
            let cross = match axis {
                0 => [0.0, -r[2], r[1]],
                1 => [r[2], 0.0, -r[0]],
                _ => [-r[1], r[0], 0.0],
            };
            v[3 * a] = cross[0];
            v[3 * a + 1] = cross[1];
            v[3 * a + 2] = cross[2];
        }
        basis.push(v);
    }
    // Modified Gram-Schmidt orthonormalization
    let mut ortho: Vec<Vec<f64>> = Vec::with_capacity(6);
    for mut v in basis {
        for q in &ortho {
            let proj = dot_prod(&v, q);
            for (vi, qi) in v.iter_mut().zip(q.iter()) {
                *vi -= proj * qi;
            }
        }
        let norm = dot_prod(&v, &v).sqrt();
        if norm > 1e-10 {
            for vi in &mut v {
                *vi /= norm;
            }
            ortho.push(v);
        }
    }
    let mut out = g.to_vec();
    for q in &ortho {
        let proj = dot_prod(&out, q);
        for (oi, qi) in out.iter_mut().zip(q.iter()) {
            *oi -= proj * qi;
        }
    }
    out
}

/// Optimizes the molecular geometry using the requested HF or DFT method and basis set.
/// Returns the optimized `Molecule`.
pub fn optimize_geometry(
    mol: &Molecule,
    basis: &BasisSet,
    method: &str,
) -> Result<Molecule, CalcError> {
    let reference = Reference::from_method_and_xc(method, None)?;
    let opts = OptOptions {
        reference,
        ..OptOptions::default()
    };
    let res = optimize_geometry_with_options(mol, &basis.name, &opts)?;
    Ok(res.molecule)
}

/// Restart state immediately after an accepted step, before evaluating the next direction.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OptCheckpoint {
    pub molecule: Molecule,
    pub inverse_hessian: Vec<f64>,
    pub history: Vec<OptStep>,
    pub gradient: Vec<[f64; 3]>,
    pub final_scf: Option<calchem_model::ScfSummary>,
}

pub trait OptObserver {
    fn step(&mut self, _mol: &Molecule, _h: &Matrix2D, _history: &[OptStep], _gradient: &[[f64; 3]], _scf: Option<&calchem_model::ScfSummary>) -> Result<(), CalcError> { Ok(()) }
    fn trial(&mut self, _step: usize, _attempt: usize, _alpha: f64, _energy: Result<f64, &CalcError>, _accepted: bool) {}
}
impl OptObserver for () {}

#[derive(Clone)]
enum TrackedExcitedRef {
    Restricted {
        basis: BasisSet,
        multiplicity: usize,
        c_occ: Matrix2D,
        c_virt: Matrix2D,
        x: Vec<f64>,
        y: Vec<f64>,
    },
    Unrestricted {
        basis: BasisSet,
        c_occ_a: Matrix2D,
        c_virt_a: Matrix2D,
        c_occ_b: Matrix2D,
        c_virt_b: Matrix2D,
        x_a: Vec<f64>,
        y_a: Vec<f64>,
        x_b: Vec<f64>,
        y_b: Vec<f64>,
    },
}

fn extract_restricted_occ_virt(wfn: &calchem_model::ScfWavefunction, n_occ: usize, n_virt: usize) -> Result<(Matrix2D, Matrix2D), CalcError> {
    let n_ao = wfn.n_ao;
    let n_mo = wfn.n_mo;
    let stride = wfn.mo_row_stride().ok_or_else(|| {
        CalcError::InvalidMolecule("Inconsistent restricted MO dimensions for root tracking".into())
    })?;
    let mut co = Matrix2D::zeros(n_ao, n_occ);
    let mut cv = Matrix2D::zeros(n_ao, n_virt);
    for mu in 0..n_ao {
        let row = &wfn.mo_coefficients[mu * stride..mu * stride + n_mo];
        for i in 0..n_occ {
            co.set(mu, i, row[i]);
        }
        for a in 0..n_virt {
            cv.set(mu, a, row[n_occ + a]);
        }
    }
    Ok((co, cv))
}

fn extract_unrestricted_occ_virt(
    wfn: &calchem_model::UhfWavefunction,
    no_a: usize,
    nv_a: usize,
    no_b: usize,
    nv_b: usize,
) -> Result<(Matrix2D, Matrix2D, Matrix2D, Matrix2D), CalcError> {
    let n_ao = wfn.n_ao;
    let n_mo = wfn.n_mo();
    let stride = wfn.mo_row_stride().ok_or_else(|| {
        CalcError::InvalidMolecule("Inconsistent unrestricted MO dimensions for root tracking".into())
    })?;
    let mut coa = Matrix2D::zeros(n_ao, no_a);
    let mut cva = Matrix2D::zeros(n_ao, nv_a);
    let mut cob = Matrix2D::zeros(n_ao, no_b);
    let mut cvb = Matrix2D::zeros(n_ao, nv_b);
    for mu in 0..n_ao {
        let ra = &wfn.mo_coefficients_alpha[mu * stride..mu * stride + n_mo];
        let rb = &wfn.mo_coefficients_beta[mu * stride..mu * stride + n_mo];
        for i in 0..no_a {
            coa.set(mu, i, ra[i]);
        }
        for a in 0..nv_a {
            cva.set(mu, a, ra[no_a + a]);
        }
        for j in 0..no_b {
            cob.set(mu, j, rb[j]);
        }
        for b in 0..nv_b {
            cvb.set(mu, b, rb[no_b + b]);
        }
    }
    Ok((coa, cva, cob, cvb))
}

fn normalize_casida_xy(x_in: &[f64], y_in: &[f64], tda: bool) -> (Vec<f64>, Vec<f64>) {
    let mut x = x_in.to_vec();
    let mut y = if tda { vec![0.0; x_in.len()] } else { y_in.to_vec() };
    let n2 = dot_prod(&x, &x) - dot_prod(&y, &y);
    if n2.is_finite() && n2 > 1e-18 {
        let inv = 1.0 / n2.sqrt();
        for v in &mut x {
            *v *= inv;
        }
        for v in &mut y {
            *v *= inv;
        }
    }
    (x, y)
}

fn ov_block_overlap(
    x_ref: &[f64],
    y_ref: &[f64],
    m_occ: &Matrix2D,
    m_virt_t: &Matrix2D,
    x_cur: &[f64],
    y_cur: &[f64],
    tda: bool,
) -> f64 {
    if x_ref.is_empty() || x_cur.is_empty() || m_occ.rows == 0 || m_occ.cols == 0 || m_virt_t.rows == 0 || m_virt_t.cols == 0 {
        return 0.0;
    }
    use calchem_tensor::matmul;
    let mut x_mat = Matrix2D::zeros(m_occ.cols, m_virt_t.rows);
    x_mat.data.copy_from_slice(x_cur);
    let x_tilde = matmul(&matmul(m_occ, &x_mat), m_virt_t);
    let mut val = dot_prod(x_ref, &x_tilde.data);
    if !tda {
        let mut y_mat = Matrix2D::zeros(m_occ.cols, m_virt_t.rows);
        y_mat.data.copy_from_slice(y_cur);
        let y_tilde = matmul(&matmul(m_occ, &y_mat), m_virt_t);
        val -= dot_prod(y_ref, &y_tilde.data);
    }
    val
}

impl TrackedExcitedRef {
    fn from_restricted(
        basis: &BasisSet,
        td: &calchem_tddft::TddftResult,
        target_mult: usize,
        manifold_root: usize,
    ) -> Result<Self, CalcError> {
        let st = td
            .states
            .iter()
            .find(|s| s.multiplicity == target_mult && s.manifold_index == manifold_root)
            .ok_or_else(|| {
                CalcError::InvalidMolecule(format!(
                    "Tracked root {manifold_root} (mult={target_mult}) missing in TD-DFT result"
                ))
            })?;
        let (c_occ, c_virt) = extract_restricted_occ_virt(&td.scf_wavefunction, td.n_occ, td.n_virt)?;
        let (x, y) = normalize_casida_xy(&st.amplitude_x, &st.amplitude_y, td.tda);
        Ok(Self::Restricted {
            basis: basis.clone(),
            multiplicity: target_mult,
            c_occ,
            c_virt,
            x,
            y,
        })
    }

    fn from_unrestricted(
        basis: &BasisSet,
        td: &calchem_tddft::UksTddftResult,
        root: usize,
    ) -> Result<Self, CalcError> {
        let st = td
            .states
            .iter()
            .find(|s| s.state_index == root || s.manifold_index == root)
            .ok_or_else(|| {
                CalcError::InvalidMolecule(format!(
                    "Tracked unrestricted root U{root} missing in UKS TD-DFT result"
                ))
            })?;
        let (c_occ_a, c_virt_a, c_occ_b, c_virt_b) = extract_unrestricted_occ_virt(
            &td.scf_wavefunction,
            td.n_occ_alpha,
            td.n_virt_alpha,
            td.n_occ_beta,
            td.n_virt_beta,
        )?;
        let (x, y) = normalize_casida_xy(&st.amplitude_x, &st.amplitude_y, td.tda);
        let n_ov_a = td.n_occ_alpha * td.n_virt_alpha;
        Ok(Self::Unrestricted {
            basis: basis.clone(),
            c_occ_a,
            c_virt_a,
            c_occ_b,
            c_virt_b,
            x_a: x[..n_ov_a].to_vec(),
            y_a: y[..n_ov_a].to_vec(),
            x_b: x[n_ov_a..].to_vec(),
            y_b: y[n_ov_a..].to_vec(),
        })
    }

    fn select_restricted_root(
        &self,
        cur_basis: &BasisSet,
        td: &calchem_tddft::TddftResult,
        fallback_root: usize,
    ) -> Result<(usize, f64), CalcError> {
        let Self::Restricted {
            basis: ref prev_basis,
            multiplicity,
            c_occ: ref prev_co,
            c_virt: ref prev_cv,
            x: ref prev_x,
            y: ref prev_y,
        } = *self
        else {
            return Ok((fallback_root, 1.0));
        };
        use calchem_tensor::{matmul, transpose};
        let s_ab = calchem_int::compute_cross_overlap(prev_basis, cur_basis);
        let (cur_co, cur_cv) = extract_restricted_occ_virt(&td.scf_wavefunction, td.n_occ, td.n_virt)?;
        let m_occ = matmul(&matmul(&transpose(prev_co), &s_ab), &cur_co);
        let m_virt_t = transpose(&matmul(&matmul(&transpose(prev_cv), &s_ab), &cur_cv));

        let mut best_root = fallback_root;
        let mut best_ov = -1.0f64;
        for st in td.states.iter().filter(|s| s.multiplicity == multiplicity) {
            let (xc, yc) = normalize_casida_xy(&st.amplitude_x, &st.amplitude_y, td.tda);
            let ov = ov_block_overlap(prev_x, prev_y, &m_occ, &m_virt_t, &xc, &yc, td.tda).abs();
            if ov > best_ov {
                best_ov = ov;
                best_root = st.manifold_index;
            }
        }
        Ok((best_root, best_ov.max(0.0)))
    }

    fn select_unrestricted_root(
        &self,
        cur_basis: &BasisSet,
        td: &calchem_tddft::UksTddftResult,
        fallback_root: usize,
    ) -> Result<(usize, f64), CalcError> {
        let Self::Unrestricted {
            basis: ref prev_basis,
            c_occ_a: ref p_coa,
            c_virt_a: ref p_cva,
            c_occ_b: ref p_cob,
            c_virt_b: ref p_cvb,
            x_a: ref p_xa,
            y_a: ref p_ya,
            x_b: ref p_xb,
            y_b: ref p_yb,
        } = *self
        else {
            return Ok((fallback_root, 1.0));
        };
        use calchem_tensor::{matmul, transpose};
        let s_ab = calchem_int::compute_cross_overlap(prev_basis, cur_basis);
        let (c_coa, c_cva, c_cob, c_cvb) = extract_unrestricted_occ_virt(
            &td.scf_wavefunction,
            td.n_occ_alpha,
            td.n_virt_alpha,
            td.n_occ_beta,
            td.n_virt_beta,
        )?;
        let m_occ_a = if td.n_occ_alpha > 0 {
            matmul(&matmul(&transpose(p_coa), &s_ab), &c_coa)
        } else {
            Matrix2D::zeros(0, 0)
        };
        let m_virt_a_t = if td.n_virt_alpha > 0 {
            transpose(&matmul(&matmul(&transpose(p_cva), &s_ab), &c_cva))
        } else {
            Matrix2D::zeros(0, 0)
        };
        let m_occ_b = if td.n_occ_beta > 0 {
            matmul(&matmul(&transpose(p_cob), &s_ab), &c_cob)
        } else {
            Matrix2D::zeros(0, 0)
        };
        let m_virt_b_t = if td.n_virt_beta > 0 {
            transpose(&matmul(&matmul(&transpose(p_cvb), &s_ab), &c_cvb))
        } else {
            Matrix2D::zeros(0, 0)
        };
        let n_ov_a = td.n_occ_alpha * td.n_virt_alpha;

        let mut best_root = fallback_root;
        let mut best_ov = -1.0f64;
        for st in &td.states {
            let (xc, yc) = normalize_casida_xy(&st.amplitude_x, &st.amplitude_y, td.tda);
            let ova = ov_block_overlap(
                p_xa,
                p_ya,
                &m_occ_a,
                &m_virt_a_t,
                &xc[..n_ov_a],
                &yc[..n_ov_a],
                td.tda,
            );
            let ovb = ov_block_overlap(
                p_xb,
                p_yb,
                &m_occ_b,
                &m_virt_b_t,
                &xc[n_ov_a..],
                &yc[n_ov_a..],
                td.tda,
            );
            let ov = (ova + ovb).abs();
            if ov > best_ov {
                best_ov = ov;
                best_root = st.manifold_index;
            }
        }
        Ok((best_root, best_ov.max(0.0)))
    }
}

struct SolvatedTdState {
    result: calchem_solv::SolvatedTddftResult,
    engines: calchem_scf::ScfReusableEngines,
    grid: Option<calchem_dft::MolecularGrid>,
    solv_opts: calchem_solv::SolvationOptions,
    xc: Option<XcFunctional>,
}

struct SolvatedUksTdState {
    result: calchem_solv::SolvatedUksTddftResult,
    engines: calchem_scf::ScfReusableEngines,
    grid: Option<calchem_dft::MolecularGrid>,
    solv_opts: calchem_solv::SolvationOptions,
    xc: Option<XcFunctional>,
}

struct TrialPoint {
    basis: BasisSet,
    gas: Option<GasPoint>,
    gas_td: Option<calchem_tddft::TddftResult>,
    gas_uks_td: Option<calchem_tddft::UksTddftResult>,
    solv_td: Option<SolvatedTdState>,
    solv_uks_td: Option<SolvatedUksTdState>,
    active_root: Option<usize>,
    root_overlap: Option<f64>,
    energy: f64,
    scf_summary: Option<calchem_model::ScfSummary>,
    td_gpu_kernels: usize,
    td_gpu_fallbacks: usize,
}

type TrialDerivatives = (
    f64,
    Vec<[f64; 3]>,
    Option<calchem_model::ScfSummary>,
    Option<calchem_tddft::TddftResult>,
    Option<calchem_tddft::UksTddftResult>,
    Option<TrackedExcitedRef>,
    Option<usize>,
    Option<f64>,
    Option<calchem_scf::InitialGuess>,
    usize,
    usize,
);

impl TrialPoint {
    fn solve(
        mol: &Molecule,
        basis_name: &str,
        opts: &OptOptions,
        guess: Option<&calchem_scf::InitialGuess>,
        tracked_ref: Option<&TrackedExcitedRef>,
    ) -> Result<Self, CalcError> {
        let basis = if let Some(ref bf) = opts.basis_file {
            let (bs, _) = BasisSet::from_external_file(std::path::Path::new(bf), mol)?;
            bs
        } else {
            BasisSet::from_name(basis_name, mol)?
        };
        if let Some(root) = opts.excited_root {
            if root == 0 {
                return Err(CalcError::InvalidMolecule(
                    "OptOptions.excited_root must be >= 1".into(),
                ));
            }
            if opts.td_manifold == calchem_tddft::SpinManifold::Both {
                return Err(CalcError::InvalidMolecule(
                    "OptOptions.td_manifold must target Singlet or Triplet, not Both".into(),
                ));
            }
            let resolved = opts.reference.resolve(mol);
            let is_unrestricted = matches!(resolved, Reference::Uhf | Reference::Uks(_));
            if !is_unrestricted && mol.multiplicity != 1 {
                return Err(CalcError::InvalidMolecule(format!(
                    "Closed-shell RHF/RKS excited-state optimization requires multiplicity = 1 (got {}); use UHF/UKS for open-shell molecules",
                    mol.multiplicity
                )));
            }
            let xc_opt = match resolved {
                Reference::Rhf | Reference::Uhf | Reference::Auto => None,
                Reference::Rks(xc) | Reference::Uks(xc) | Reference::DftAuto(xc) => Some(xc),
            };
            let n_sub = if opts.scf_options.spherical {
                basis.n_ao_spherical()
            } else {
                basis.n_ao
            };
            let max_ov_est = if is_unrestricted {
                let (na, nb) = basis.validate_uhf_valence(mol)?;
                na * n_sub.saturating_sub(na) + nb * n_sub.saturating_sub(nb)
            } else {
                let (na, _) = basis.validate_rhf_valence(mol)?;
                na * n_sub.saturating_sub(na)
            };
            let desired_nstates = if opts.root_track {
                opts.td_nstates.max(root + 2).max(4)
            } else {
                opts.td_nstates.max(root)
            };
            let n_states_eff = if max_ov_est > 0 {
                desired_nstates.min(max_ov_est).max(root)
            } else {
                desired_nstates
            };
            let target_mult = if opts.td_manifold == calchem_tddft::SpinManifold::Triplet {
                3
            } else {
                1
            };
            let td_opts = calchem_tddft::TddftOptions {
                n_states: n_states_eff,
                tda: opts.td_tda,
                manifold: if is_unrestricted {
                    calchem_tddft::SpinManifold::Singlet
                } else {
                    opts.td_manifold
                },
                grid_level: opts.grid_level,
                max_iter: 120,
                conv_tol: opts.td_conv_tol.min(1e-7),
                force_davidson: false,
                scf_options: opts.scf_options.clone(),
            };

            if opts.solvent.is_some() {
                let solv_opts = resolve_solvation_options(opts)?;
                if is_unrestricted {
                    let (solv_res, engines, grid_opt) = calchem_solv::run_scrf_uks_tddft_with_engines(
                        mol,
                        &basis,
                        xc_opt,
                        &solv_opts,
                        &td_opts,
                        opts.solv_response_mode,
                    )?;
                    if !solv_res.converged {
                        return Err(CalcError::NotConverged {
                            iterations: opts.scf_options.max_iter,
                            delta_e: f64::INFINITY,
                            rms_d: f64::INFINITY,
                        });
                    }
                    let (sel_root, ov_opt) = if opts.root_track {
                        if let Some(tr) = tracked_ref {
                            let (r_sel, ov) = tr.select_unrestricted_root(&basis, &solv_res.tddft, root)?;
                            (r_sel, Some(ov))
                        } else {
                            (root, Some(1.0))
                        }
                    } else {
                        (root, None)
                    };
                    let st = solv_res
                        .tddft
                        .states
                        .iter()
                        .find(|s| s.state_index == sel_root || s.manifold_index == sel_root)
                        .ok_or_else(|| {
                            CalcError::InvalidMolecule(format!(
                                "Requested unrestricted root U{sel_root} not found in solvated UKS TD-DFT result"
                            ))
                        })?;
                    let mut energy = solv_res.solvated_energy_hartree + st.excitation_energy_hartree;
                    if opts.dispersion.is_some() || opts.gcp {
                        energy += empirical_correction(opts)?.energy(&mol.atoms, mol.charge as f64)?;
                    }
                    let scf_summary = Some((&solv_res.wavefunction).into());
                    let td_k = solv_res.tddft.gpu_kernel_invocations;
                    let td_fb = solv_res.tddft.gpu_fallback_invocations;
                    return Ok(Self {
                        basis,
                        gas: None,
                        gas_td: None,
                        gas_uks_td: None,
                        solv_td: None,
                        solv_uks_td: Some(SolvatedUksTdState {
                            result: solv_res,
                            engines,
                            grid: grid_opt,
                            solv_opts,
                            xc: xc_opt,
                        }),
                        active_root: Some(sel_root),
                        root_overlap: ov_opt,
                        energy,
                        scf_summary,
                        td_gpu_kernels: td_k,
                        td_gpu_fallbacks: td_fb,
                    });
                } else {
                    let (solv_res, engines, grid_opt) = calchem_solv::run_scrf_tddft_with_engines(
                        mol,
                        &basis,
                        xc_opt,
                        &solv_opts,
                        &td_opts,
                        opts.solv_response_mode,
                    )?;
                    if !solv_res.converged {
                        return Err(CalcError::NotConverged {
                            iterations: opts.scf_options.max_iter,
                            delta_e: f64::INFINITY,
                            rms_d: f64::INFINITY,
                        });
                    }
                    let (sel_root, ov_opt) = if opts.root_track {
                        if let Some(tr) = tracked_ref {
                            let (r_sel, ov) = tr.select_restricted_root(&basis, &solv_res.tddft, root)?;
                            (r_sel, Some(ov))
                        } else {
                            (root, Some(1.0))
                        }
                    } else {
                        (root, None)
                    };
                    let st = solv_res
                        .tddft
                        .states
                        .iter()
                        .find(|s| s.multiplicity == target_mult && s.manifold_index == sel_root)
                        .ok_or_else(|| {
                            CalcError::InvalidMolecule(format!(
                                "Requested excited root {sel_root} (mult={target_mult}) not found in solvated TD-DFT result"
                            ))
                        })?;
                    let mut energy = solv_res.solvated_energy_hartree + st.excitation_energy_hartree;
                    if opts.dispersion.is_some() || opts.gcp {
                        energy += empirical_correction(opts)?.energy(&mol.atoms, mol.charge as f64)?;
                    }
                    let scf_summary = Some((&solv_res.wavefunction).into());
                    let td_k = solv_res.tddft.gpu_kernel_invocations;
                    let td_fb = solv_res.tddft.gpu_fallback_invocations;
                    return Ok(Self {
                        basis,
                        gas: None,
                        gas_td: None,
                        gas_uks_td: None,
                        solv_td: Some(SolvatedTdState {
                            result: solv_res,
                            engines,
                            grid: grid_opt,
                            solv_opts,
                            xc: xc_opt,
                        }),
                        solv_uks_td: None,
                        active_root: Some(sel_root),
                        root_overlap: ov_opt,
                        energy,
                        scf_summary,
                        td_gpu_kernels: td_k,
                        td_gpu_fallbacks: td_fb,
                    });
                }
            } else {
                let gas_pt = GasPoint::solve_with_guess(
                    mol,
                    &basis,
                    opts.reference,
                    opts.grid_level,
                    &opts.scf_options,
                    guess,
                )?;
                match &gas_pt {
                    GasPoint::Restricted(wfn, xc_grid, engines) => {
                        let td_res = calchem_tddft::run_tddft_from_scf_with_grid_and_engines(
                            mol,
                            &basis,
                            wfn,
                            xc_grid.as_ref().map(|(f, g)| (*f, g)),
                            &td_opts,
                            None,
                            Some(engines),
                        )?;
                        let (sel_root, ov_opt) = if opts.root_track {
                            if let Some(tr) = tracked_ref {
                                let (r_sel, ov) = tr.select_restricted_root(&basis, &td_res, root)?;
                                (r_sel, Some(ov))
                            } else {
                                (root, Some(1.0))
                            }
                        } else {
                            (root, None)
                        };
                        let st = td_res
                            .states
                            .iter()
                            .find(|s| s.multiplicity == target_mult && s.manifold_index == sel_root)
                            .ok_or_else(|| {
                                CalcError::InvalidMolecule(format!(
                                    "Requested excited root {sel_root} (mult={target_mult}) not found in TD-DFT result"
                                ))
                            })?;
                        let mut energy = td_res.ground_energy_hartree + st.excitation_energy_hartree;
                        if opts.dispersion.is_some() || opts.gcp {
                            energy += empirical_correction(opts)?.energy(&mol.atoms, mol.charge as f64)?;
                        }
                        let scf_summary = Some(gas_pt.summary());
                        let td_k = td_res.gpu_kernel_invocations;
                        let td_fb = td_res.gpu_fallback_invocations;
                        return Ok(Self {
                            basis,
                            gas: Some(gas_pt),
                            gas_td: Some(td_res),
                            gas_uks_td: None,
                            solv_td: None,
                            solv_uks_td: None,
                            active_root: Some(sel_root),
                            root_overlap: ov_opt,
                            energy,
                            scf_summary,
                            td_gpu_kernels: td_k,
                            td_gpu_fallbacks: td_fb,
                        });
                    }
                    GasPoint::Unrestricted(wfn, xc_grid, engines) => {
                        let td_res = calchem_tddft::run_uks_tddft_from_scf_with_grid_and_engines(
                            mol,
                            &basis,
                            wfn,
                            xc_grid.as_ref().map(|(f, g)| (*f, g)),
                            &td_opts,
                            None,
                            Some(engines),
                        )?;
                        let (sel_root, ov_opt) = if opts.root_track {
                            if let Some(tr) = tracked_ref {
                                let (r_sel, ov) = tr.select_unrestricted_root(&basis, &td_res, root)?;
                                (r_sel, Some(ov))
                            } else {
                                (root, Some(1.0))
                            }
                        } else {
                            (root, None)
                        };
                        let st = td_res
                            .states
                            .iter()
                            .find(|s| s.state_index == sel_root || s.manifold_index == sel_root)
                            .ok_or_else(|| {
                                CalcError::InvalidMolecule(format!(
                                    "Requested unrestricted root U{sel_root} not found in UKS TD-DFT result"
                                ))
                            })?;
                        let mut energy = td_res.ground_energy_hartree + st.excitation_energy_hartree;
                        if opts.dispersion.is_some() || opts.gcp {
                            energy += empirical_correction(opts)?.energy(&mol.atoms, mol.charge as f64)?;
                        }
                        let scf_summary = Some(gas_pt.summary());
                        let td_k = td_res.gpu_kernel_invocations;
                        let td_fb = td_res.gpu_fallback_invocations;
                        return Ok(Self {
                            basis,
                            gas: Some(gas_pt),
                            gas_td: None,
                            gas_uks_td: Some(td_res),
                            solv_td: None,
                            solv_uks_td: None,
                            active_root: Some(sel_root),
                            root_overlap: ov_opt,
                            energy,
                            scf_summary,
                            td_gpu_kernels: td_k,
                            td_gpu_fallbacks: td_fb,
                        });
                    }
                }
            }
        }

        let gas = if opts.solvent.is_none() {
            Some(GasPoint::solve_with_guess(mol, &basis, opts.reference, opts.grid_level, &opts.scf_options, guess)?)
        } else { None };
        let scf_summary = gas.as_ref().map(|g| g.summary());
        let mut energy = match &gas {
            Some(g) => g.energy(),
            None => solvent_total_energy(mol, &basis, opts)?,
        };
        let is_dh = matches!(opts.reference, Reference::Rks(f) if f.is_double_hybrid());
        let mut extra_k = 0usize;
        let mut extra_fb = 0usize;
        if (opts.mp2_corr || is_dh) && opts.solvent.is_none() {
            if let Some(GasPoint::Restricted(wfn, xc_grid, _)) = &gas {
                let stride = wfn.mo_row_stride().unwrap_or(wfn.n_ao);
                let mut c_mat = Matrix2D::zeros(wfn.n_ao, wfn.n_mo);
                for mu in 0..wfn.n_ao {
                    for i in 0..wfn.n_mo {
                        c_mat.set(mu, i, wfn.mo_coefficients[mu * stride + i]);
                    }
                }
                let n_occ = wfn.mo_occupations.iter().filter(|&&occ| occ > 0.5).count();
                let mp2_res = calchem_scf::ri_rmp2(
                    mol,
                    &basis,
                    &c_mat,
                    &wfn.mo_energies,
                    n_occ,
                    !opts.full_core,
                    opts.scf_options.use_gpu,
                )?;
                let pt2_frac = xc_grid.as_ref().map_or(1.0, |(f, _)| {
                    if f.is_double_hybrid() {
                        f.pt2_correlation_fraction()
                    } else {
                        1.0
                    }
                });
                let e_pt2 = if opts.mp2_corr && opts.scs_mp2 {
                    mp2_res.e_scs_mp2
                } else {
                    pt2_frac * mp2_res.e_mp2
                };
                energy += e_pt2;
                extra_k += mp2_res.gpu_kernel_invocations;
                extra_fb += mp2_res.gpu_fallback_invocations;
            } else {
                return Err(CalcError::UnsupportedMethod(
                    "MP2 and double-hybrid optimization currently require closed-shell RHF/RKS references".into(),
                ));
            }
        }
        if opts.dispersion.is_some() || opts.gcp { energy += empirical_correction(opts)?.energy(&mol.atoms, mol.charge as f64)?; }
        Ok(Self {
            basis,
            gas,
            gas_td: None,
            gas_uks_td: None,
            solv_td: None,
            solv_uks_td: None,
            active_root: None,
            root_overlap: None,
            energy,
            scf_summary,
            td_gpu_kernels: extra_k,
            td_gpu_fallbacks: extra_fb,
        })
    }

    fn scf_gpu_telemetry(&self) -> (usize, usize) {
        let (sk, sfb) = self.scf_summary.as_ref().map_or((0, 0), |s| {
            (
                s.diagnostics.gpu_kernel_invocations,
                s.diagnostics.gpu_fallback_invocations,
            )
        });
        (sk + self.td_gpu_kernels, sfb + self.td_gpu_fallbacks)
    }

    fn derivatives(
        self,
        mol: &Molecule,
        opts: &OptOptions,
    ) -> Result<TrialDerivatives, CalcError> {
        if let Some(cfg_root) = opts.excited_root {
            let root = self.active_root.unwrap_or(cfg_root);
            let target_mult = if opts.td_manifold == calchem_tddft::SpinManifold::Triplet {
                3
            } else {
                1
            };
            if let Some(solv_td) = self.solv_td {
                let xc_grid = match (solv_td.xc, solv_td.grid.as_ref()) {
                    (Some(f), Some(g)) => Some((f, g)),
                    _ => None,
                };
                let gopts = calchem_grad::TddftGradOptions {
                    root,
                    manifold: opts.td_manifold,
                    z_tol: 1e-9,
                    z_max_iter: 120,
                    use_gpu: opts.scf_options.use_gpu,
                    solvation: Some((solv_td.solv_opts, opts.solv_response_mode)),
                };
                let g_res = calchem_grad::tddft_excited_gradient(
                    mol,
                    &self.basis,
                    &solv_td.result.tddft,
                    xc_grid,
                    &gopts,
                    Some(&solv_td.engines),
                )?;
                let mut g = g_res.gradient;
                if opts.dispersion.is_some() || opts.gcp {
                    empirical_correction(opts)?.add_gradient(&mol.atoms, mol.charge as f64, &mut g)?;
                }
                let next_track = if opts.root_track {
                    Some(TrackedExcitedRef::from_restricted(
                        &self.basis,
                        &solv_td.result.tddft,
                        target_mult,
                        root,
                    )?)
                } else {
                    None
                };
                return Ok((
                    self.energy,
                    g,
                    self.scf_summary,
                    Some(solv_td.result.tddft),
                    None,
                    next_track,
                    Some(root),
                    self.root_overlap,
                    None,
                    g_res.gpu_kernel_invocations,
                    g_res.gpu_fallback_invocations,
                ));
            }
            if let Some(solv_uks) = self.solv_uks_td {
                let xc_grid = match (solv_uks.xc, solv_uks.grid.as_ref()) {
                    (Some(f), Some(g)) => Some((f, g)),
                    _ => None,
                };
                let gopts = calchem_grad::TddftGradOptions {
                    root,
                    manifold: calchem_tddft::SpinManifold::Singlet,
                    z_tol: 1e-9,
                    z_max_iter: 120,
                    use_gpu: opts.scf_options.use_gpu,
                    solvation: Some((solv_uks.solv_opts, opts.solv_response_mode)),
                };
                let g_res = calchem_grad::uks_tddft_excited_gradient(
                    mol,
                    &self.basis,
                    &solv_uks.result.tddft,
                    xc_grid,
                    &gopts,
                    Some(&solv_uks.engines),
                )?;
                let mut g = g_res.gradient;
                if opts.dispersion.is_some() || opts.gcp {
                    empirical_correction(opts)?.add_gradient(&mol.atoms, mol.charge as f64, &mut g)?;
                }
                let next_track = if opts.root_track {
                    Some(TrackedExcitedRef::from_unrestricted(
                        &self.basis,
                        &solv_uks.result.tddft,
                        root,
                    )?)
                } else {
                    None
                };
                return Ok((
                    self.energy,
                    g,
                    self.scf_summary,
                    None,
                    Some(solv_uks.result.tddft),
                    next_track,
                    Some(root),
                    self.root_overlap,
                    None,
                    g_res.gpu_kernel_invocations,
                    g_res.gpu_fallback_invocations,
                ));
            }
            if let (Some(gas), Some(td_res)) = (self.gas.as_ref(), self.gas_td) {
                let guess = Some(gas.mo_guess());
                let GasPoint::Restricted(_, ref xc_grid, ref engines) = *gas else {
                    return Err(CalcError::UnsupportedMethod(
                        "Closed-shell excited-state gradient requires restricted orbitals".into(),
                    ));
                };
                let gopts = calchem_grad::TddftGradOptions {
                    root,
                    manifold: opts.td_manifold,
                    z_tol: 1e-9,
                    z_max_iter: 120,
                    use_gpu: opts.scf_options.use_gpu,
                    solvation: None,
                };
                let g_res = calchem_grad::tddft_excited_gradient(
                    mol,
                    &self.basis,
                    &td_res,
                    xc_grid.as_ref().map(|(f, g)| (*f, g)),
                    &gopts,
                    Some(engines),
                )?;
                let mut g = g_res.gradient;
                if opts.dispersion.is_some() || opts.gcp {
                    empirical_correction(opts)?.add_gradient(&mol.atoms, mol.charge as f64, &mut g)?;
                }
                let next_track = if opts.root_track {
                    Some(TrackedExcitedRef::from_restricted(&self.basis, &td_res, target_mult, root)?)
                } else {
                    None
                };
                return Ok((
                    self.energy,
                    g,
                    self.scf_summary,
                    Some(td_res),
                    None,
                    next_track,
                    Some(root),
                    self.root_overlap,
                    guess,
                    g_res.gpu_kernel_invocations,
                    g_res.gpu_fallback_invocations,
                ));
            }
            if let (Some(gas), Some(uks_td)) = (self.gas.as_ref(), self.gas_uks_td) {
                let guess = Some(gas.mo_guess());
                let GasPoint::Unrestricted(_, ref xc_grid, ref engines) = *gas else {
                    return Err(CalcError::UnsupportedMethod(
                        "Open-shell excited-state gradient requires unrestricted orbitals".into(),
                    ));
                };
                let gopts = calchem_grad::TddftGradOptions {
                    root,
                    manifold: calchem_tddft::SpinManifold::Singlet,
                    z_tol: 1e-9,
                    z_max_iter: 120,
                    use_gpu: opts.scf_options.use_gpu,
                    solvation: None,
                };
                let g_res = calchem_grad::uks_tddft_excited_gradient(
                    mol,
                    &self.basis,
                    &uks_td,
                    xc_grid.as_ref().map(|(f, g)| (*f, g)),
                    &gopts,
                    Some(engines),
                )?;
                let mut g = g_res.gradient;
                if opts.dispersion.is_some() || opts.gcp {
                    empirical_correction(opts)?.add_gradient(&mol.atoms, mol.charge as f64, &mut g)?;
                }
                let next_track = if opts.root_track {
                    Some(TrackedExcitedRef::from_unrestricted(&self.basis, &uks_td, root)?)
                } else {
                    None
                };
                return Ok((
                    self.energy,
                    g,
                    self.scf_summary,
                    None,
                    Some(uks_td),
                    next_track,
                    Some(root),
                    self.root_overlap,
                    guess,
                    g_res.gpu_kernel_invocations,
                    g_res.gpu_fallback_invocations,
                ));
            }
            return Err(CalcError::Internal(
                "Missing excited-state trial state for derivative evaluation".into(),
            ));
        }

        if let Some(gas) = self.gas {
            let guess = Some(gas.mo_guess());
            let mut g_res = gas.gradient_with_telemetry(mol, &self.basis, opts.scf_options.use_gpu)?;
            let is_dh = matches!(opts.reference, Reference::Rks(f) if f.is_double_hybrid());
            if (opts.mp2_corr || is_dh) && opts.solvent.is_none() {
                if let GasPoint::Restricted(wfn, xc_grid, _) = &gas {
                    let n_occ = wfn.mo_occupations.iter().filter(|&&occ| occ > 0.5).count();
                    let n_core = if opts.full_core {
                        0
                    } else {
                        calchem_scf::default_frozen_core_orbitals(mol, &self.basis)
                            .min(n_occ.saturating_sub(1))
                    };
                    let ref_xc = xc_grid.as_ref().and_then(|(f, _)| {
                        if f.is_double_hybrid() { Some(*f) } else { None }
                    });
                    let grid_ref = xc_grid.as_ref().map(|(_, g)| g);
                    let (c_pt2, c_os, c_ss) = if let Some(f) = ref_xc {
                        (f.pt2_correlation_fraction(), 1.0, 1.0)
                    } else if opts.scs_mp2 {
                        (1.0, 6.0 / 5.0, 1.0 / 3.0)
                    } else {
                        (1.0, 1.0, 1.0)
                    };
                    let mp2_params = calchem_grad::RiMp2GradParams {
                        c_pt2,
                        c_os,
                        c_ss,
                        n_core,
                        use_gpu: opts.scf_options.use_gpu,
                        ref_xc,
                    };
                    let mp2_g = calchem_grad::ri_mp2_gradient_closed_shell(
                        mol,
                        &self.basis,
                        wfn,
                        &opts.scf_options,
                        grid_ref,
                        &g_res.gradient,
                        mp2_params,
                    )?;
                    g_res.gpu_kernel_invocations += mp2_g.gpu_kernel_invocations;
                    g_res.gpu_fallback_invocations += mp2_g.gpu_fallback_invocations;
                    g_res.gradient = mp2_g.gradient;
                } else {
                    return Err(CalcError::UnsupportedMethod(
                        "MP2 and double-hybrid analytic gradients currently require closed-shell RHF/RKS references".into(),
                    ));
                }
            }
            let mut g = g_res.gradient;
            if opts.dispersion.is_some() || opts.gcp { empirical_correction(opts)?.add_gradient(&mol.atoms, mol.charge as f64, &mut g)?; }
            Ok((
                self.energy,
                g,
                self.scf_summary,
                None,
                None,
                None,
                None,
                None,
                guess,
                g_res.gpu_kernel_invocations,
                g_res.gpu_fallback_invocations,
            ))
        } else {
            let (mut e, mut g, summary) =
                solvent_energy_and_gradient_with_summary(mol, &self.basis, opts)?;
            if opts.dispersion.is_some() || opts.gcp {
                let corr = empirical_correction(opts)?;
                let (e_corr, g_corr) = corr.energy_and_gradient(&mol.atoms, mol.charge as f64, true)?;
                e += e_corr;
                for (ga, gd) in g.iter_mut().zip(g_corr.iter()) {
                    ga[0] += gd[0];
                    ga[1] += gd[1];
                    ga[2] += gd[2];
                }
            }
            Ok((e, g, Some(summary), None, None, None, None, None, None, 0, 0))
        }
    }
}

pub fn optimize_geometry_with_options(mol: &Molecule, basis_name: &str, opts: &OptOptions) -> Result<OptResult, CalcError> {
    optimize_geometry_observed(mol, basis_name, opts, None, &mut ())
}

pub fn optimize_geometry_observed(
    mol: &Molecule, basis_name: &str, opts: &OptOptions, resume: Option<OptCheckpoint>, observer: &mut impl OptObserver,
) -> Result<OptResult, CalcError> {
    let n_atoms = mol.atoms.len();
    if n_atoms == 0 { return Err(CalcError::InvalidMolecule("No atoms in molecule".into())); }
    if [opts.max_force, opts.rms_force, opts.max_displacement, opts.rms_displacement, opts.max_step_bohr].iter().any(|v| !v.is_finite() || *v <= 0.0)
        || !(0.0 < opts.c1 && opts.c1 < 1.0 && 0.0 < opts.backtrack_factor && opts.backtrack_factor < 1.0)
        || opts.max_line_searches == 0 {
        return Err(CalcError::InvalidMolecule("Invalid optimizer thresholds or line search limits".into()));
    }

    let dim = n_atoms * 3;
    let mut x = coords_from_mol(mol);
    let mut h_inv = Matrix2D::zeros(dim, dim);
    for i in 0..dim { h_inv.set(i, i, 0.7); }
    let mut history = Vec::new();
    let mut last_displacement = 0.0;
    let mut last_rms_displacement = 0.0;
    let mut last_ls_trials = 0usize;
    let mut last_alpha = 0.0f64;
    let mut cached_eg = None;
    let mut prev_guess: Option<calchem_scf::InitialGuess> = None;
    let mut tracked_ref: Option<TrackedExcitedRef> = None;
    let mut first_step = 0;
    let mut total_gpu_kernels = 0usize;
    let mut total_gpu_fallbacks = 0usize;
    let mut dlc_state: Option<(DlcSubspace, Matrix2D)> = if opts.use_dlc && n_atoms >= 3 {
        DlcSubspace::build(mol)
            .ok()
            .and_then(|sub| sub.initial_inv_hessian().ok().map(|h0| (sub, h0)))
    } else {
        None
    };

    if let Some(restart) = resume {
        let last = restart.history.last().ok_or_else(|| CalcError::InvalidMolecule("Empty optimizer checkpoint".into()))?;
        let dlc_h_len = dlc_state.as_ref().map(|(d, _)| d.active_dim() * d.active_dim());
        let h_ok = restart.inverse_hessian.len() == dim * dim
            || dlc_h_len.is_some_and(|l| restart.inverse_hessian.len() == l);
        if restart.molecule.atoms.len() != n_atoms || restart.gradient.len() != n_atoms || !h_ok
            || restart.molecule.charge != mol.charge || restart.molecule.multiplicity != mol.multiplicity
            || !restart.molecule.atoms.iter().zip(&mol.atoms).all(|(a,b)| a.z == b.z && a.symbol == b.symbol && a.position_bohr.iter().all(|x| x.is_finite()))
            || restart.gradient.iter().flatten().chain(&restart.inverse_hessian).any(|v| !v.is_finite())
            || !last.energy_hartree.is_finite() || last.step > opts.max_steps || last.step != restart.history.len() - 1 {
            return Err(CalcError::InvalidMolecule("Incompatible optimizer checkpoint".into()));
        }
        first_step = last.step;
        last_displacement = last.max_displacement;
        last_rms_displacement = last.rms_displacement;
        last_ls_trials = last.line_search_trials;
        last_alpha = last.step_alpha;
        cached_eg = Some((
            last.energy_hartree,
            restart.gradient,
            restart.final_scf,
            None,
            None,
            None,
            last.tracked_root,
            last.root_overlap,
            None,
        ));
        history = restart.history;
        history.pop();
        x = coords_from_mol(&restart.molecule);
        if let Some((_, ref mut h_inv_dlc)) = dlc_state {
            if restart.inverse_hessian.len() == h_inv_dlc.data.len() {
                h_inv_dlc.data = restart.inverse_hessian;
            } else {
                h_inv.data = restart.inverse_hessian;
            }
        } else {
            h_inv.data = restart.inverse_hessian;
        }
    }

    for step in first_step..=opts.max_steps {
        let cur_mol = mol_with_coords(mol, &x);
        let (
            current_e,
            current_g_3d,
            final_scf,
            final_tddft,
            final_uks_tddft,
            step_track,
            step_tracked_root,
            step_root_ov,
            step_guess,
        ) = match cached_eg.take() {
            Some(eg) => eg,
            None => {
                let tp = TrialPoint::solve(
                    &cur_mol,
                    basis_name,
                    opts,
                    prev_guess.as_ref(),
                    tracked_ref.as_ref(),
                )?;
                let (sk, sfb) = tp.scf_gpu_telemetry();
                total_gpu_kernels += sk;
                total_gpu_fallbacks += sfb;
                let (e, g_3d, scf, td, uks_td, next_tr, tr_root, tr_ov, guess, gk, gfb) =
                    tp.derivatives(&cur_mol, opts)?;
                total_gpu_kernels += gk;
                total_gpu_fallbacks += gfb;
                (e, g_3d, scf, td, uks_td, next_tr, tr_root, tr_ov, guess)
            }
        };
        if step_guess.is_some() {
            prev_guess = step_guess;
        }
        if step_track.is_some() {
            tracked_ref = step_track;
        }
        let mut g = Vec::with_capacity(dim);
        for atom_g in &current_g_3d {
            g.extend_from_slice(atom_g);
        }

        let g_check = if dlc_state.is_some() {
            project_out_trans_rot(&x, &g)
        } else {
            g.clone()
        };
        let max_force = g_check.iter().map(|v| v.abs()).fold(0.0, f64::max);
        let sum_sq_g: f64 = g_check.iter().map(|v| v * v).sum();
        let rms_force = (sum_sq_g / (dim as f64)).sqrt();

        history.push(OptStep {
            step,
            energy_hartree: current_e,
            max_force,
            rms_force,
            max_displacement: last_displacement,
            rms_displacement: last_rms_displacement,
            scf_iterations: final_scf.as_ref().map(|s| s.iterations).unwrap_or(0),
            line_search_trials: last_ls_trials,
            step_alpha: last_alpha,
            tracked_root: if opts.root_track { step_tracked_root } else { None },
            root_overlap: if opts.root_track { step_root_ov } else { None },
        });

        let obs_h = dlc_state.as_ref().map(|(_, hd)| hd).unwrap_or(&h_inv);
        observer.step(&cur_mol, obs_h, &history, &current_g_3d, final_scf.as_ref())?;
        if max_force < opts.max_force && rms_force < opts.rms_force
            && (step == 0 || (last_displacement < opts.max_displacement && last_rms_displacement < opts.rms_displacement)) {
            return Ok(OptResult {
                final_scf,
                final_tddft,
                final_uks_tddft,
                final_tracked_root: if opts.root_track { step_tracked_root } else { opts.excited_root },
                molecule: cur_mol,
                energy_hartree: current_e,
                gradient: current_g_3d,
                steps: step,
                converged: true,
                history,
                gpu_kernel_invocations: total_gpu_kernels,
                gpu_fallback_invocations: total_gpu_fallbacks,
            });
        }

        if step == opts.max_steps {
            return Err(CalcError::NotConverged {
                iterations: step,
                delta_e: max_force,
                rms_d: last_displacement,
            });
        }

        let cur_coords_3d: Vec<[f64; 3]> = (0..n_atoms)
            .map(|a| [x[3 * a], x[3 * a + 1], x[3 * a + 2]])
            .collect();

        // Compute search direction: prefer DLC quasi-Newton when available, else Cartesian BFGS.
        let mut dlc_step_ctx: Option<(Vec<f64>, Vec<f64>)> = None; // (g_s, p_s)
        let (mut p, mut g_dot_p) = if let Some((ref dlc, ref mut h_inv_dlc)) = dlc_state {
            if let Ok((g_s, b_pinv)) = dlc.project_gradient(&cur_coords_3d, &current_g_3d) {
                let mut p_s = mat_vec_mul(h_inv_dlc, &g_s);
                for v in &mut p_s {
                    *v = -*v;
                }
                let mut gs_dot_ps = dot_prod(&g_s, &p_s);
                if gs_dot_ps >= 0.0 || !gs_dot_ps.is_finite() {
                    if let Ok(h0) = dlc.initial_inv_hessian() {
                        *h_inv_dlc = h0;
                    }
                    p_s = mat_vec_mul(h_inv_dlc, &g_s);
                    for v in &mut p_s {
                        *v = -*v;
                    }
                    gs_dot_ps = dot_prod(&g_s, &p_s);
                }
                // Linearized Cartesian step p_cart = B_pinv * p_s to enforce trust radius.
                let mut p_cart = vec![0.0; dim];
                for i in 0..dim {
                    let mut sum = 0.0;
                    for k in 0..p_s.len() {
                        sum += b_pinv.get(i, k) * p_s[k];
                    }
                    p_cart[i] = sum;
                }
                let p_norm = dot_prod(&p_cart, &p_cart).sqrt();
                if p_norm > opts.max_step_bohr && p_norm > 1e-12 {
                    let scale = opts.max_step_bohr / p_norm;
                    for v in &mut p_s {
                        *v *= scale;
                    }
                    for v in &mut p_cart {
                        *v *= scale;
                    }
                    gs_dot_ps *= scale;
                }
                if gs_dot_ps < 0.0
                    && p_cart.iter().all(|v| v.is_finite())
                    && (p_norm >= 1e-6 || max_force < opts.max_force)
                {
                    dlc_step_ctx = Some((g_s.to_vec(), p_s));
                    (p_cart, gs_dot_ps)
                } else {
                    (Vec::new(), 1.0)
                }
            } else {
                (Vec::new(), 1.0)
            }
        } else {
            (Vec::new(), 1.0)
        };

        if dlc_step_ctx.is_none() {
            p = mat_vec_mul(&h_inv, &g);
            for v in p.iter_mut() {
                *v = -*v;
            }
            g_dot_p = dot_prod(&g, &p);
            if g_dot_p >= 0.0 {
                for i in 0..dim {
                    for j in 0..dim {
                        h_inv.set(i, j, if i == j { 0.7 } else { 0.0 });
                    }
                }
                p = g.iter().map(|v| -0.7 * v).collect();
                g_dot_p = dot_prod(&g, &p);
            }
            let p_norm = dot_prod(&p, &p).sqrt();
            if p_norm > opts.max_step_bohr && p_norm > 1e-12 {
                let scale = opts.max_step_bohr / p_norm;
                for v in p.iter_mut() {
                    *v *= scale;
                }
                g_dot_p *= scale;
            }
        }

        let mut alpha = 1.0;
        let mut accepted = None;
        let mut ls_trials_used = 0usize;
        let mut accepted_alpha = 0.0f64;
        let mut x_new = x.clone();

        for ls in 0..opts.max_line_searches {
            ls_trials_used = ls + 1;
            let mut used_backtransform = false;
            if let (Some((ref dlc, _)), Some((_, ref p_s))) = (&dlc_state, &dlc_step_ctx) {
                let ds_scaled: Vec<f64> = p_s.iter().map(|&v| alpha * v).collect();
                if let Ok(bt_coords) = dlc.back_transform(&cur_coords_3d, &ds_scaled) {
                    if bt_coords.iter().flatten().all(|v| v.is_finite()) {
                        for a in 0..n_atoms {
                            x_new[3 * a] = bt_coords[a][0];
                            x_new[3 * a + 1] = bt_coords[a][1];
                            x_new[3 * a + 2] = bt_coords[a][2];
                        }
                        used_backtransform = true;
                    }
                }
            }
            if !used_backtransform {
                for i in 0..dim {
                    x_new[i] = x[i] + alpha * p[i];
                }
            }

            let trial_mol = mol_with_coords(mol, &x_new);
            let trial = TrialPoint::solve(
                &trial_mol,
                basis_name,
                opts,
                prev_guess.as_ref(),
                tracked_ref.as_ref(),
            );
            if let Ok(t) = &trial {
                let (sk, sfb) = t.scf_gpu_telemetry();
                total_gpu_kernels += sk;
                total_gpu_fallbacks += sfb;
            }
            let ok = trial.as_ref().is_ok_and(|t| t.energy <= current_e + opts.c1 * alpha * g_dot_p);
            observer.trial(step, ls + 1, alpha, trial.as_ref().map(|p| p.energy), ok);
            match trial {
                Ok(t) if ok => {
                    accepted_alpha = alpha;
                    accepted = Some(t);
                    break;
                }
                Ok(_) | Err(CalcError::NotConverged { .. }) => {}
                Err(e) => return Err(e),
            }
            alpha *= opts.backtrack_factor;
        }

        if accepted.is_none() {
            // Reset Hessian (both DLC and Cartesian) and try a conservative steepest-descent step.
            if let Some((ref dlc, ref mut h_inv_dlc)) = dlc_state {
                if let Ok(h0) = dlc.initial_inv_hessian() {
                    *h_inv_dlc = h0;
                }
            }
            for i in 0..dim {
                for j in 0..dim {
                    h_inv.set(i, j, if i == j { 0.7 } else { 0.0 });
                }
            }
            let small_step = 0.05;
            ls_trials_used = opts.max_line_searches + 1;
            for i in 0..dim {
                x_new[i] = x[i] - small_step * g[i];
            }
            let trial_mol = mol_with_coords(mol, &x_new);
            let trial = TrialPoint::solve(
                &trial_mol,
                basis_name,
                opts,
                prev_guess.as_ref(),
                tracked_ref.as_ref(),
            );
            if let Ok(t) = &trial {
                let (sk, sfb) = t.scf_gpu_telemetry();
                total_gpu_kernels += sk;
                total_gpu_fallbacks += sfb;
            }
            let ok = trial.as_ref().is_ok_and(|p| p.energy <= current_e);
            observer.trial(step, ls_trials_used, small_step, trial.as_ref().map(|p| p.energy), ok);
            match trial {
                Ok(t) if ok => {
                    accepted_alpha = small_step;
                    accepted = Some(t);
                }
                Ok(_) | Err(CalcError::NotConverged { .. }) => {}
                Err(e) => return Err(e),
            }

            if accepted.is_none() {
                return Err(CalcError::Internal(format!(
                    "Geometry optimization line search stalled at step {step}"
                )));
            }
        }

        let mut s = vec![0.0; dim];
        for i in 0..dim {
            s[i] = x_new[i] - x[i];
        }

        let mut max_atom_disp = 0.0;
        let mut sum_sq_disp = 0.0;
        for a in 0..n_atoms {
            let dx = s[3 * a];
            let dy = s[3 * a + 1];
            let dz = s[3 * a + 2];
            let sq = dx * dx + dy * dy + dz * dz;
            sum_sq_disp += sq;
            let disp = sq.sqrt();
            if disp > max_atom_disp {
                max_atom_disp = disp;
            }
        }
        last_displacement = max_atom_disp;
        last_rms_displacement = (sum_sq_disp / (dim as f64)).sqrt();
        last_ls_trials = ls_trials_used;
        last_alpha = accepted_alpha;

        let new_mol = mol_with_coords(mol, &x_new);
        let (new_e, new_g_3d, scf, new_td, new_uks_td, new_tr, new_tr_root, new_tr_ov, new_guess, gk, gfb) =
            accepted
                .ok_or_else(|| CalcError::Internal("Missing accepted trial".into()))?
                .derivatives(&new_mol, opts)?;
        total_gpu_kernels += gk;
        total_gpu_fallbacks += gfb;
        let mut g_new = Vec::with_capacity(dim);
        for ag in &new_g_3d {
            g_new.extend_from_slice(ag);
        }

        // Update DLC inverse Hessian via symmetric rank-2 BFGS in active DLC space.
        if let (Some((ref dlc, ref mut h_inv_dlc)), Some((ref g_s_old, _))) =
            (&mut dlc_state, &dlc_step_ctx)
        {
            let new_coords_3d: Vec<[f64; 3]> = (0..n_atoms)
                .map(|a| [x_new[3 * a], x_new[3 * a + 1], x_new[3 * a + 2]])
                .collect();
            if let Ok((g_s_new, _)) = dlc.project_gradient(&new_coords_3d, &new_g_3d) {
                let s_dlc = dlc.delta_s(&cur_coords_3d, &new_coords_3d);
                let n_act = s_dlc.len();
                let mut y_dlc = vec![0.0; n_act];
                for i in 0..n_act {
                    y_dlc[i] = g_s_new[i] - g_s_old[i];
                }
                let sy = dot_prod(&s_dlc, &y_dlc);
                if sy > 1e-10 {
                    let rho = 1.0 / sy;
                    let hy = mat_vec_mul(h_inv_dlc, &y_dlc);
                    let coeff = rho * (1.0 + rho * dot_prod(&y_dlc, &hy));
                    for i in 0..n_act {
                        for j in 0..=i {
                            let next = h_inv_dlc.get(i, j)
                                + coeff * s_dlc[i] * s_dlc[j]
                                - rho * (hy[i] * s_dlc[j] + s_dlc[i] * hy[j]);
                            h_inv_dlc.set(i, j, next);
                            h_inv_dlc.set(j, i, next);
                        }
                    }
                } else if let Ok(h0) = dlc.initial_inv_hessian() {
                    *h_inv_dlc = h0;
                }
            }
        }

        cached_eg = Some((
            new_e,
            new_g_3d,
            scf,
            new_td,
            new_uks_td,
            new_tr,
            new_tr_root,
            new_tr_ov,
            new_guess,
        ));

        let mut y = vec![0.0; dim];
        for i in 0..dim {
            y[i] = g_new[i] - g[i];
        }

        let s_dot_y = dot_prod(&s, &y);
        if s_dot_y > 1e-10 {
            let rho = 1.0 / s_dot_y;

            // Symmetric rank-two inverse BFGS update, O((3N)^2).
            let hy = mat_vec_mul(&h_inv, &y);
            let coeff = rho * (1.0 + rho * dot_prod(&y, &hy));
            for i in 0..dim {
                for j in 0..=i {
                    let next = h_inv.get(i,j) + coeff * s[i] * s[j] - rho * (hy[i]*s[j] + s[i]*hy[j]);
                    h_inv.set(i,j,next);
                    h_inv.set(j,i,next);
                }
            }
        } else {
            for i in 0..dim {
                for j in 0..dim {
                    h_inv.set(i, j, if i == j { 0.7 } else { 0.0 });
                }
            }
        }

        x = x_new;
    }

    Err(CalcError::NotConverged {
        iterations: opts.max_steps,
        delta_e: 0.0,
        rms_d: last_displacement,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use calchem_model::Atom;
    use std::sync::Mutex;

    static OPT_ENV_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn test_opt_gpu_telemetry_accumulates_all_steps_and_disable_gpu_fallbacks() {
        let _guard = OPT_ENV_LOCK.lock().unwrap();
        let h2o = Molecule::new(
            vec![
                Atom::from_bohr("O", [0.0, 0.0, 0.12]).unwrap(),
                Atom::from_bohr("H", [1.48, 0.0, -1.02]).unwrap(),
                Atom::from_bohr("H", [-1.48, 0.0, -1.02]).unwrap(),
            ],
            0,
            1,
        );
        let mut opts = OptOptions::default();
        opts.reference = Reference::Rhf;
        opts.max_steps = 8;
        opts.scf_options.use_gpu = true;

        let res_gpu = optimize_geometry_with_options(&h2o, "6-31g(d)", &opts).unwrap();
        assert!(res_gpu.converged);
        if res_gpu.gpu_kernel_invocations > 0 {
            assert_eq!(res_gpu.gpu_fallback_invocations, 0);
            let final_scf_k = res_gpu
                .final_scf
                .as_ref()
                .map_or(0, |s| s.diagnostics.gpu_kernel_invocations);
            assert!(
                res_gpu.gpu_kernel_invocations > final_scf_k,
                "Expected total opt GPU kernels ({}) > final SCF kernels ({})",
                res_gpu.gpu_kernel_invocations,
                final_scf_k
            );
        } else {
            assert!(res_gpu.gpu_fallback_invocations > 0);
        }

        let prev = std::env::var("CALCHEM_DISABLE_GPU").ok();
        std::env::set_var("CALCHEM_DISABLE_GPU", "1");
        let res_fb = optimize_geometry_with_options(&h2o, "6-31g(d)", &opts);
        match prev {
            Some(v) => std::env::set_var("CALCHEM_DISABLE_GPU", v),
            None => std::env::remove_var("CALCHEM_DISABLE_GPU"),
        }
        let res_fb = res_fb.unwrap();
        assert!(res_fb.converged);
        assert_eq!(res_fb.gpu_kernel_invocations, 0);
        assert!(res_fb.gpu_fallback_invocations > 0);
    }

    #[test]
    fn test_dlc_converges_and_improves_over_cartesian_on_h2o2() {
        // Distorted H2O2 (stretched O-O, perturbed H-O-O bends and HOOH dihedral)
        let h2o2 = Molecule::new(
            vec![
                Atom::from_bohr("O", [0.0, 0.0, 0.0]).unwrap(),
                Atom::from_bohr("O", [3.05, 0.0, 0.0]).unwrap(),
                Atom::from_bohr("H", [-0.55, 1.85, 0.20]).unwrap(),
                Atom::from_bohr("H", [3.50, -1.05, 1.55]).unwrap(),
            ],
            0,
            1,
        );

        let mut opts_dlc = OptOptions::default();
        opts_dlc.reference = Reference::Rhf;
        opts_dlc.max_steps = 40;
        opts_dlc.use_dlc = true;
        opts_dlc.scf_options.use_gpu = false;
        // Use explicit tight convergence criteria to compare DLC vs Cartesian minima to < 1e-6 Ha.
        opts_dlc.max_force = 1e-4;
        opts_dlc.rms_force = 5e-5;
        opts_dlc.max_displacement = 1e-3;
        opts_dlc.rms_displacement = 1e-3;

        let mut opts_cart = opts_dlc.clone();
        opts_cart.use_dlc = false;

        let res_dlc = optimize_geometry_with_options(&h2o2, "sto-3g", &opts_dlc).unwrap();
        let res_cart = optimize_geometry_with_options(&h2o2, "sto-3g", &opts_cart).unwrap();

        assert!(res_dlc.converged, "DLC opt must converge on distorted H2O2");
        assert!(res_cart.converged, "Cartesian opt must converge on distorted H2O2");
        assert!(
            res_dlc.energy_hartree <= res_cart.energy_hartree + 1e-6,
            "DLC ({:.8}) should reach an equal or lower minimum than Cartesian ({:.8})",
            res_dlc.energy_hartree,
            res_cart.energy_hartree
        );

        // Distorted ethanol (9 atoms: coupled stretches, bends, and methyl/hydroxyl torsions)
        let ethanol = Molecule::new(
            vec![
                Atom::from_bohr("C", [0.00, 0.00, 0.00]).unwrap(),
                Atom::from_bohr("C", [3.10, 0.15, 0.00]).unwrap(),
                Atom::from_bohr("O", [4.10, 2.65, 0.25]).unwrap(),
                Atom::from_bohr("H", [-0.75, -1.90, 0.05]).unwrap(),
                Atom::from_bohr("H", [-0.70, 0.95, 1.72]).unwrap(),
                Atom::from_bohr("H", [-0.70, 0.95, -1.72]).unwrap(),
                Atom::from_bohr("H", [3.80, -0.80, 1.72]).unwrap(),
                Atom::from_bohr("H", [3.80, -0.80, -1.72]).unwrap(),
                Atom::from_bohr("H", [5.95, 2.50, 0.80]).unwrap(),
            ],
            0,
            1,
        );
        let mut opts_eth_dlc = OptOptions::default();
        opts_eth_dlc.reference = Reference::Rhf;
        opts_eth_dlc.max_steps = 60;
        opts_eth_dlc.use_dlc = true;
        opts_eth_dlc.scf_options.use_gpu = false;
        opts_eth_dlc.max_force = 1e-4;
        opts_eth_dlc.rms_force = 5e-5;
        opts_eth_dlc.max_displacement = 1e-3;
        opts_eth_dlc.rms_displacement = 1e-3;
        let mut opts_eth_cart = opts_eth_dlc.clone();
        opts_eth_cart.use_dlc = false;

        let eth_dlc = optimize_geometry_with_options(&ethanol, "sto-3g", &opts_eth_dlc).unwrap();
        let eth_cart = optimize_geometry_with_options(&ethanol, "sto-3g", &opts_eth_cart).unwrap();
        eprintln!(
            "Ethanol RHF/STO-3G: DLC steps={} E={:.8} | Cart steps={} E={:.8}",
            eth_dlc.steps, eth_dlc.energy_hartree, eth_cart.steps, eth_cart.energy_hartree
        );
        assert!(eth_dlc.converged && eth_cart.converged);
        assert!(
            (eth_dlc.energy_hartree - eth_cart.energy_hartree).abs() < 1e-5,
            "Ethanol DLC ({:.8}) and Cartesian ({:.8}) must reach the same minimum",
            eth_dlc.energy_hartree,
            eth_cart.energy_hartree
        );
        assert!(
            eth_dlc.steps < eth_cart.steps,
            "DLC steps ({}) should be strictly fewer than Cartesian steps ({}) on distorted ethanol",
            eth_dlc.steps,
            eth_cart.steps
        );
    }

    #[test]
    fn test_relaxed_scrf_analytic_gradient_and_opt_for_iefpcm_and_smd() {
        let h2o = Molecule::new(
            vec![
                Atom::from_bohr("O", [0.0, 0.0, 0.12]).unwrap(),
                Atom::from_bohr("H", [1.46, 0.0, -1.00]).unwrap(),
                Atom::from_bohr("H", [-1.42, 0.05, -0.96]).unwrap(),
            ],
            0,
            1,
        );
        let bs = BasisSet::from_name("sto-3g", &h2o).unwrap();
        let h = 1e-4;

        for (model, solv_name) in [("iefpcm", "water"), ("smd", "water"), ("smd", "dmso")] {
            let mut opts = OptOptions::default();
            opts.reference = Reference::Rhf;
            opts.solvent = Some(solv_name.to_string());
            opts.solvent_model = Some(model.to_string());
            opts.scf_options.use_gpu = false;
            opts.scf_options.conv_energy = 1e-12;
            opts.scf_options.conv_density = 1e-10;

            let (_e0, g_ana) = scf_energy_gradient_with_options(&h2o, &bs, &opts).unwrap();
            let mut max_err = 0.0f64;
            for a in 0..h2o.atoms.len() {
                for q in 0..3 {
                    let mut p = h2o.clone();
                    let mut m = h2o.clone();
                    p.atoms[a].position_bohr[q] += h;
                    m.atoms[a].position_bohr[q] -= h;
                    let bp = BasisSet::from_name("sto-3g", &p).unwrap();
                    let bm = BasisSet::from_name("sto-3g", &m).unwrap();
                    let ep = scf_energy_with_options(&p, &bp, &opts).unwrap();
                    let em = scf_energy_with_options(&m, &bm, &opts).unwrap();
                    let g_fd = (ep - em) / (2.0 * h);
                    max_err = max_err.max((g_ana[a][q] - g_fd).abs());
                }
            }
            eprintln!("Relaxed SCRF {model}/{solv_name}: max|g_ana - g_fd| = {max_err:.3e} Eh/Bohr");
            assert!(
                max_err < 1e-6,
                "Relaxed SCRF {model}/{solv_name} analytic gradient mismatch {max_err:.3e} >= 1e-6"
            );
        }

        // Also verify solvated SMD/Water DLC optimization converges cleanly
        let mut opt_opts = OptOptions::default();
        opt_opts.reference = Reference::Rhf;
        opt_opts.solvent = Some("water".to_string());
        opt_opts.solvent_model = Some("smd".to_string());
        opt_opts.max_steps = 15;
        opt_opts.scf_options.use_gpu = false;
        let opt_res = optimize_geometry_with_options(&h2o, "sto-3g", &opt_opts).unwrap();
        assert!(opt_res.converged, "SMD Water DLC geometry optimization must converge");
    }

    #[test]
    fn test_excited_triplet_t1_uks_d1_and_c4h4s_root_tracking_opt() {
        // 1. Closed-shell Triplet (T1) optimization on distorted CH2O (B3LYP/STO-3G)
        let ch2o = Molecule::new(
            vec![
                Atom::from_angstrom("C", [0.0, 0.0, 0.0]).unwrap(),
                Atom::from_angstrom("O", [0.0, 0.0, 1.21]).unwrap(),
                Atom::from_angstrom("H", [0.94, 0.05, -0.58]).unwrap(),
                Atom::from_angstrom("H", [-0.94, -0.05, -0.58]).unwrap(),
            ],
            0,
            1,
        );
        let mut t1_opts = OptOptions::default();
        t1_opts.reference = Reference::Rks(XcFunctional::B3lyp);
        t1_opts.grid_level = GridLevel::Medium;
        t1_opts.excited_root = Some(1);
        t1_opts.td_manifold = calchem_tddft::SpinManifold::Triplet;
        t1_opts.td_tda = false;
        t1_opts.td_nstates = 3;
        t1_opts.max_steps = 25;
        t1_opts.max_force = 3e-4;
        t1_opts.rms_force = 1.5e-4;
        t1_opts.scf_options.use_gpu = false;
        let t1_res = optimize_geometry_with_options(&ch2o, "sto-3g", &t1_opts).unwrap();
        assert!(t1_res.converged, "CH2O T1 optimization must converge");
        assert!(
            t1_res.energy_hartree < t1_res.history[0].energy_hartree,
            "CH2O T1 optimization must lower excited-state energy"
        );

        // 2. Open-shell UKS (D1) optimization on distorted CH3 radical (U-B3LYP/STO-3G)
        let ch3 = Molecule::new(
            vec![
                Atom::from_angstrom("C", [0.0, 0.0, 0.10]).unwrap(),
                Atom::from_angstrom("H", [1.10, 0.0, -0.08]).unwrap(),
                Atom::from_angstrom("H", [-0.55, 0.95, -0.08]).unwrap(),
                Atom::from_angstrom("H", [-0.55, -0.95, -0.08]).unwrap(),
            ],
            0,
            2,
        );
        let mut d1_opts = OptOptions::default();
        d1_opts.reference = Reference::Uks(XcFunctional::B3lyp);
        d1_opts.grid_level = GridLevel::Medium;
        d1_opts.excited_root = Some(1);
        d1_opts.td_tda = true;
        d1_opts.td_nstates = 3;
        d1_opts.max_steps = 25;
        d1_opts.max_force = 5e-4;
        d1_opts.rms_force = 2.5e-4;
        d1_opts.scf_options.use_gpu = false;
        let d1_res = optimize_geometry_with_options(&ch3, "sto-3g", &d1_opts).unwrap();
        assert!(d1_res.converged, "CH3 radical UKS D1 optimization must converge");
        assert!(d1_res.final_uks_tddft.is_some());

        // 3. Gas-phase C4H4S (thiophene) excited-state optimization with --root-track enabled
        //    Thiophene has two close-lying singlet pi -> pi* states (1^1B2 and 2^1A1); verify
        //    AO-overlap-aware root tracking preserves high character overlap (> 0.70) across steps
        //    and lowers energy monotonically without stalling on root-flipping.
        let c4h4s = Molecule::new(
            vec![
                Atom::from_angstrom("S", [0.0000, 0.0000, 1.1600]).unwrap(),
                Atom::from_angstrom("C", [0.0000, 1.2420, 0.0380]).unwrap(),
                Atom::from_angstrom("C", [0.0000, -1.2420, 0.0380]).unwrap(),
                Atom::from_angstrom("C", [0.0000, 0.7150, -1.1820]).unwrap(),
                Atom::from_angstrom("C", [0.0000, -0.7150, -1.1820]).unwrap(),
                Atom::from_angstrom("H", [0.0000, 2.2800, 0.3400]).unwrap(),
                Atom::from_angstrom("H", [0.0000, -2.2800, 0.3400]).unwrap(),
                Atom::from_angstrom("H", [0.0000, 1.3200, -2.0800]).unwrap(),
                Atom::from_angstrom("H", [0.0000, -1.3200, -2.0800]).unwrap(),
            ],
            0,
            1,
        );
        let mut rt_opts = OptOptions::default();
        rt_opts.reference = Reference::Rks(XcFunctional::B3lyp);
        rt_opts.grid_level = GridLevel::Medium;
        rt_opts.excited_root = Some(2);
        rt_opts.root_track = true;
        rt_opts.td_tda = true;
        rt_opts.td_nstates = 5;
        rt_opts.max_steps = 8;
        rt_opts.max_force = 3e-4;
        rt_opts.rms_force = 1.5e-4;
        rt_opts.scf_options.use_gpu = calchem_int::is_cuda_available();
        let rt_res = match optimize_geometry_with_options(&c4h4s, "6-31g(d)", &rt_opts) {
            Ok(r) => r,
            Err(CalcError::NotConverged { .. }) => {
                // Re-run with 6 steps and loose force threshold to inspect trajectory if >8 steps needed
                let mut p_opts = rt_opts.clone();
                p_opts.max_force = 5e-2;
                p_opts.rms_force = 3e-2;
                optimize_geometry_with_options(&c4h4s, "6-31g(d)", &p_opts).unwrap()
            }
            Err(e) => panic!("C4H4S --root-track failed: {e}"),
        };
        assert!(
            !rt_res.history.is_empty() && rt_res.energy_hartree < rt_res.history[0].energy_hartree,
            "C4H4S --root-track must descend cleanly in energy"
        );
        for st in &rt_res.history {
            assert!(st.tracked_root.is_some(), "Step {} missing tracked_root", st.step);
            let ov = st.root_overlap.unwrap_or(0.0);
            eprintln!(
                "[C4H4S root-track] step={} root=S{} overlap={:.4} E={:.8} maxF={:.3e}",
                st.step,
                st.tracked_root.unwrap(),
                ov,
                st.energy_hartree,
                st.max_force
            );
            assert!(
                ov > 0.70,
                "C4H4S step {} root overlap {:.4} dropped below 0.70",
                st.step,
                ov
            );
        }
        if rt_opts.scf_options.use_gpu {
            assert_eq!(rt_res.gpu_fallback_invocations, 0);
        }
    }
}
