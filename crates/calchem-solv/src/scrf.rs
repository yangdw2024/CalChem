//! Self-Consistent Reaction Field (SCRF) solver and post-SCF PCM solvation engines.

use calchem_basis::BasisSet;
use calchem_dft::{GridLevel, MolecularGrid, RksVxcEngine, UksVxcEngine, XcFunctional};
use calchem_int::{
    compute_ecp, compute_kinetic, compute_nuclear, compute_overlap, overlap_primitive, GaussianPair,
};
use calchem_model::{
    CalcError, Molecule, ScfDiagnostics, ScfOptions, ScfWavefunction, UhfWavefunction,
    BOHR_TO_ANGSTROM,
};
use calchem_scf::{
    diis::DiisState, sad_guess, sad_guess_uhf, should_use_direct,
    validate_direct_resources_and_options, validate_direct_resources_for_method,
    validate_open_shell_stored_resources, validate_resources_and_options, RksFockAccumulator,
    RksFockBuilder, UksFockAccumulator, UksFockBuilder,
};
use calchem_tensor::{eigh_sym, frobenius_norm, matmul, rms_diff, Matrix2D};
use serde::{Deserialize, Serialize};

use crate::cavity::{bondi_vdw_radius, CavityOptions, CavityRadiiMode, MolecularCavity};
use crate::matrix::BoundaryMatrix;
use crate::potential::CavityPotentialEngine;
use crate::smd::compute_smd_cds_energy;
use crate::solvent::{Solvent, SolventModel};

/// Conversion constant from Hartree to kcal/mol.
pub const HARTREE_TO_KCAL_MOL: f64 = 627.509474063;

/// Options controlling SCRF and continuum solvation calculations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SolvationOptions {
    /// Continuum solvent specification (dielectric constant, refractive index, surface tension).
    pub solvent: Solvent,
    /// Solvation boundary element model (C-PCM, COSMO, IEF-PCM, Onsager).
    pub model: SolventModel,
    /// Molecular cavity boundary tessellation parameters.
    pub cavity_opts: CavityOptions,
    /// Whether to renormalize total surface charge to satisfy Gauss's law (-f(eps) * Q_net).
    pub renormalize_charge: bool,
    /// Whether to include non-electrostatic cavitation-dispersion-solvent structural reorganization (CDS).
    pub include_cds: bool,
}

impl Default for SolvationOptions {
    fn default() -> Self {
        Self {
            solvent: Solvent::water(),
            model: SolventModel::Cpcm,
            cavity_opts: CavityOptions::default(),
            // Matches Gaussian 16 default ("Charge compensation: None"): keeps q = Q_eff V
            // strictly linear/variational and avoids artificial escaped-charge inflation on ions
            // (especially anionic SMD cavities with tight intrinsic oxygen radii).
            renormalize_charge: false,
            // Standard C-PCM / IEF-PCM / COSMO energies are purely electrostatic by default
            // (matching Gaussian/ORCA); SMD always includes its parameterized CDS term.
            include_cds: false,
        }
    }
}

/// Comprehensive outcome of a continuum solvation calculation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SolvationResult {
    /// Total free energy in solution (Hartree).
    pub solvated_energy: f64,
    /// Reference gas-phase energy (Hartree).
    pub gas_energy: f64,
    /// Net solvation free energy $\Delta G_{\text{solv}} = G_{\text{sol}} - E_{\text{gas}}$ (Hartree).
    pub delta_g_solv: f64,
    /// Net solvation free energy (kcal/mol).
    pub delta_g_solv_kcal_mol: f64,
    /// Electrostatic solvation interaction free energy $\frac{1}{2} \mathbf{q}^T \mathbf{V}^{\text{solute}}$ (kcal/mol).
    pub delta_g_elec_kcal_mol: f64,
    /// Non-electrostatic cavitation-dispersion free energy (kcal/mol).
    pub delta_g_cds_kcal_mol: f64,
    /// Solvent-accessible cavity surface area (Angstrom^2).
    pub cavity_surface_area_angstrom2: f64,
    /// Net sum of apparent surface charges $\sum_k q_k$ (atomic units).
    pub total_surface_charge: f64,
    /// Discretized apparent surface charges $\{q_k\}$ on boundary tesserae.
    pub surface_charges: Vec<f64>,
    /// Coordinates of boundary tesserae centers (Bohr).
    pub tessera_coords_bohr: Vec<[f64; 3]>,
    /// Number of SCRF self-consistency iterations.
    pub scf_iterations: usize,
    /// Convergence status.
    pub converged: bool,
    /// Solvated converged wavefunction (molecular orbitals and density).
    pub wavefunction: ScfWavefunction,
}

pub enum ReactionFieldSolver {
    Boundary {
        cavity: MolecularCavity,
        boundary_matrix: BoundaryMatrix,
        potential_engine: CavityPotentialEngine,
        f_eps_scale: f64,
        gauss_factor: f64,
        net_charge: Option<f64>,
    },
    Onsager {
        cavity_area_a2: f64,
        a0_bohr: f64,
        g_factor: f64,
        dip_x: Matrix2D,
        dip_y: Matrix2D,
        dip_z: Matrix2D,
        nuc_dipole: [f64; 3],
    },
}

impl ReactionFieldSolver {
    pub(crate) fn build(mol: &Molecule, basis: &BasisSet, opts: &SolvationOptions) -> Result<Self, CalcError> {
        if !opts.solvent.epsilon.is_finite() || opts.solvent.epsilon < 1.0 {
            return Err(CalcError::InvalidMolecule(format!(
                "Solvent dielectric epsilon must be finite and >= 1.0, got {}",
                opts.solvent.epsilon
            )));
        }
        if !opts.cavity_opts.scaling_factor.is_finite() || opts.cavity_opts.scaling_factor <= 0.0 {
            return Err(CalcError::InvalidMolecule(format!(
                "Cavity scaling_factor must be finite and > 0.0, got {}",
                opts.cavity_opts.scaling_factor
            )));
        }
        if !opts.cavity_opts.probe_radius_angstrom.is_finite()
            || opts.cavity_opts.probe_radius_angstrom < 0.0
        {
            return Err(CalcError::InvalidMolecule(format!(
                "Cavity probe_radius_angstrom must be finite and >= 0.0, got {}",
                opts.cavity_opts.probe_radius_angstrom
            )));
        }
        if opts.model == SolventModel::Onsager {
            // Spherical cavity centered at nuclear center of charge, radius = max(|r_A - origin| + R_vdW) + 0.5 A
            let mut sum_z = 0.0;
            let mut origin = [0.0f64; 3];
            for atom in &mol.atoms {
                let z = atom.z as f64;
                sum_z += z;
                for k in 0..3 {
                    origin[k] += z * atom.position_bohr[k];
                }
            }
            if sum_z > 0.0 {
                for k in 0..3 {
                    origin[k] /= sum_z;
                }
            }
            let ang_to_bohr = 1.0 / BOHR_TO_ANGSTROM;
            let mut a0_bohr = 1.0f64;
            for atom in &mol.atoms {
                let dx = atom.position_bohr[0] - origin[0];
                let dy = atom.position_bohr[1] - origin[1];
                let dz = atom.position_bohr[2] - origin[2];
                let r_atom = (dx * dx + dy * dy + dz * dz).sqrt()
                    + (bondi_vdw_radius(atom.z) + 0.5) * ang_to_bohr;
                if r_atom > a0_bohr {
                    a0_bohr = r_atom;
                }
            }
            let eps = opts.solvent.epsilon;
            let g_factor = if (eps - 1.0).abs() < 1e-12 {
                0.0
            } else {
                2.0 * (eps - 1.0) / ((2.0 * eps + 1.0) * a0_bohr.powi(3))
            };
            let [dip_x, dip_y, dip_z] = compute_dipole_matrices(basis, origin);
            let mut nuc_dipole = [0.0f64; 3];
            for atom in &mol.atoms {
                let z = atom.z as f64;
                for k in 0..3 {
                    nuc_dipole[k] += z * (atom.position_bohr[k] - origin[k]);
                }
            }
            let a0_ang = a0_bohr * BOHR_TO_ANGSTROM;
            let cavity_area_a2 = 4.0 * std::f64::consts::PI * a0_ang * a0_ang;
            return Ok(Self::Onsager {
                cavity_area_a2,
                a0_bohr,
                g_factor,
                dip_x,
                dip_y,
                dip_z,
                nuc_dipole,
            });
        }

        let eff_cav_opts = if opts.model == SolventModel::Smd {
            CavityOptions {
                scaling_factor: 1.0,
                probe_radius_angstrom: 0.0,
                radii_mode: CavityRadiiMode::SmdIntrinsic {
                    alpha: opts.solvent.smd.alpha,
                },
                ..opts.cavity_opts
            }
        } else {
            opts.cavity_opts
        };

        let cavity = MolecularCavity::build(mol, &eff_cav_opts);
        let boundary_matrix = BoundaryMatrix::build_for_model(&cavity, opts.model, opts.solvent.epsilon)?;
        let potential_engine = CavityPotentialEngine::build(mol, basis, &cavity)?;
        let gauss_factor = opts.model.dielectric_factor(opts.solvent.epsilon);
        let f_eps_scale = match opts.model {
            SolventModel::IefPcm | SolventModel::Smd => 1.0,
            _ => gauss_factor,
        };
        let net_charge = if opts.renormalize_charge {
            Some(mol.charge as f64)
        } else {
            None
        };
        Ok(Self::Boundary {
            cavity,
            boundary_matrix,
            potential_engine,
            f_eps_scale,
            gauss_factor,
            net_charge,
        })
    }

    pub(crate) fn reaction_field(&self, density_total: &Matrix2D) -> Result<(f64, Matrix2D, Vec<f64>), CalcError> {
        let n = density_total.rows;
        match self {
            Self::Boundary {
                boundary_matrix,
                potential_engine,
                f_eps_scale,
                gauss_factor,
                net_charge,
                ..
            } => {
                let v_solute = potential_engine.compute_solute_potential(density_total);
                let q = boundary_matrix.solve_surface_charges_with_gauss(
                    &v_solute,
                    *f_eps_scale,
                    *gauss_factor,
                    *net_charge,
                )?;
                let v_rf = potential_engine.compute_reaction_field_matrix(&q);
                let e_solv_elec: f64 = 0.5
                    * q.iter()
                        .zip(v_solute.iter())
                        .map(|(&qk, &vk)| qk * vk)
                        .sum::<f64>();
                Ok((e_solv_elec, v_rf, q))
            }
            Self::Onsager {
                g_factor,
                dip_x,
                dip_y,
                dip_z,
                nuc_dipole,
                ..
            } => {
                let mut mu = *nuc_dipole;
                for k in 0..(n * n) {
                    let p_val = density_total.data[k];
                    mu[0] -= p_val * dip_x.data[k];
                    mu[1] -= p_val * dip_y.data[k];
                    mu[2] -= p_val * dip_z.data[k];
                }
                let mu2 = mu[0] * mu[0] + mu[1] * mu[1] + mu[2] * mu[2];
                let e_onsager = -0.5 * g_factor * mu2;
                let mut v_rf = Matrix2D::zeros(n, n);
                // Fock contribution of V_rf = d(E_onsager)/dP = +g * mu . r_AO (since mu_e = -Tr(P r))
                for k in 0..(n * n) {
                    v_rf.data[k] = g_factor
                        * (mu[0] * dip_x.data[k] + mu[1] * dip_y.data[k] + mu[2] * dip_z.data[k]);
                }
                Ok((e_onsager, v_rf, Vec::new()))
            }
        }
    }

    pub(crate) fn cavity_area_and_coords(&self) -> (f64, Vec<[f64; 3]>) {
        match self {
            Self::Boundary { cavity, .. } => (
                cavity.total_area_angstrom2,
                cavity.tesserae.iter().map(|t| t.position_bohr).collect(),
            ),
            Self::Onsager { cavity_area_a2, .. } => (*cavity_area_a2, Vec::new()),
        }
    }

    pub(crate) fn into_lr_pcm_kernel(
        self,
        opts: &SolvationOptions,
        response_mode: crate::tddft::SolvationResponseMode,
    ) -> Result<(crate::tddft::LrPcmKernel, f64), CalcError> {
        let n_ref = opts.solvent.refractive_index;
        if !n_ref.is_finite() || n_ref < 1.0 {
            return Err(CalcError::InvalidMolecule(format!(
                "Solvent refractive_index must be finite and >= 1.0, got {n_ref}"
            )));
        }
        let eps_resp = match response_mode {
            crate::tddft::SolvationResponseMode::NonEquilibrium => n_ref * n_ref,
            crate::tddft::SolvationResponseMode::Equilibrium => opts.solvent.epsilon,
        };
        match self {
            Self::Boundary {
                cavity,
                boundary_matrix,
                potential_engine,
                f_eps_scale,
                ..
            } => {
                let (response_boundary, matrix_scale) = match (response_mode, opts.model) {
                    (crate::tddft::SolvationResponseMode::Equilibrium, _) => {
                        (boundary_matrix, f_eps_scale)
                    }
                    (
                        crate::tddft::SolvationResponseMode::NonEquilibrium,
                        SolventModel::IefPcm | SolventModel::Smd,
                    ) => (
                        BoundaryMatrix::build_for_model(&cavity, opts.model, eps_resp)?,
                        1.0,
                    ),
                    (crate::tddft::SolvationResponseMode::NonEquilibrium, _) => (
                        boundary_matrix,
                        opts.model.dielectric_factor(eps_resp),
                    ),
                };
                let n_ao = potential_engine.n_ao;
                Ok((
                    crate::tddft::LrPcmKernel::Boundary {
                        n_ao,
                        response_boundary,
                        potential_engine,
                        matrix_scale,
                    },
                    eps_resp,
                ))
            }
            Self::Onsager {
                a0_bohr,
                dip_x,
                dip_y,
                dip_z,
                ..
            } => {
                let n_ao = dip_x.rows;
                let g_resp = if (eps_resp - 1.0).abs() < 1e-12 {
                    0.0
                } else {
                    2.0 * (eps_resp - 1.0) / ((2.0 * eps_resp + 1.0) * a0_bohr.powi(3))
                };
                Ok((
                    crate::tddft::LrPcmKernel::Onsager {
                        n_ao,
                        g_resp,
                        dip_x,
                        dip_y,
                        dip_z,
                    },
                    eps_resp,
                ))
            }
        }
    }
}

pub(crate) fn compute_cds_energy(
    mol: &Molecule,
    opts: &SolvationOptions,
    cavity_area_a2: f64,
) -> (f64, f64, f64) {
    if !opts.include_cds && opts.model != SolventModel::Smd {
        return (0.0, 0.0, cavity_area_a2);
    }
    if opts.model == SolventModel::Smd {
        let (g_cds_eh, sasa_a2) = compute_smd_cds_energy(mol, &opts.solvent);
        return (g_cds_eh, g_cds_eh * HARTREE_TO_KCAL_MOL, sasa_a2);
    }
    let cds_kcal = opts.solvent.surface_tension_kcal_mol_angstrom2() * cavity_area_a2;
    (cds_kcal / HARTREE_TO_KCAL_MOL, cds_kcal, cavity_area_a2)
}

/// Computes fast post-SCF PCM solvation from an existing converged gas-phase wavefunction.
pub fn compute_pcm_solvation(
    mol: &Molecule,
    basis: &BasisSet,
    gas_wf: &ScfWavefunction,
    opts: &SolvationOptions,
) -> Result<SolvationResult, CalcError> {
    let total_density: Vec<f64> = match &gas_wf.density_beta {
        Some(pb) => gas_wf
            .density_alpha
            .iter()
            .zip(pb.iter())
            .map(|(a, b)| a + b)
            .collect(),
        None => gas_wf.density_alpha.clone(),
    };
    let rs = frozen_density_correction(mol, basis, total_density, opts)?;
    Ok(SolvationResult {
        solvated_energy: gas_wf.total_energy_hartree + rs.delta_g_solv,
        gas_energy: gas_wf.total_energy_hartree,
        delta_g_solv: rs.delta_g_solv,
        delta_g_solv_kcal_mol: rs.delta_g_solv * HARTREE_TO_KCAL_MOL,
        delta_g_elec_kcal_mol: rs.delta_g_elec_kcal_mol,
        delta_g_cds_kcal_mol: rs.delta_g_cds_kcal_mol,
        cavity_surface_area_angstrom2: rs.cavity_surface_area_angstrom2,
        total_surface_charge: rs.total_surface_charge,
        surface_charges: rs.surface_charges,
        tessera_coords_bohr: rs.tessera_coords_bohr,
        scf_iterations: gas_wf.diagnostics.iterations,
        converged: gas_wf.converged,
        wavefunction: gas_wf.clone(),
    })
}

#[derive(Debug, Serialize)]
pub struct FrozenDensityCorrection {
    pub delta_g_solv: f64,
    pub delta_g_elec_kcal_mol: f64,
    pub delta_g_cds_kcal_mol: f64,
    pub cavity_surface_area_angstrom2: f64,
    pub total_surface_charge: f64,
    pub surface_charges: Vec<f64>,
    pub tessera_coords_bohr: Vec<[f64; 3]>,
}

pub fn frozen_density_correction(mol: &Molecule, basis: &BasisSet, total_density: Vec<f64>, opts: &SolvationOptions) -> Result<FrozenDensityCorrection, CalcError> {
    let n = basis.n_ao;
    if total_density.len() != n * n { return Err(CalcError::InvalidMolecule("Invalid PCM density dimensions".into())); }
    opts.model.validate_native()?;

    let rf = ReactionFieldSolver::build(mol, basis, opts)?;
    let density_mat = Matrix2D {
        rows: n,
        cols: n,
        data: total_density,
    };

    let (e_elec_hartree, _v_rf, q) = rf.reaction_field(&density_mat)?;
    let (cav_area_a2, tessera_coords) = rf.cavity_area_and_coords();
    let (cds_hartree, cds_kcal_mol, reported_area_a2) =
        compute_cds_energy(mol, opts, cav_area_a2);

    let delta_g_solv_hartree = e_elec_hartree + cds_hartree;
    let total_q: f64 = q.iter().sum();

    Ok(FrozenDensityCorrection {
        delta_g_solv: delta_g_solv_hartree,
        delta_g_elec_kcal_mol: e_elec_hartree * HARTREE_TO_KCAL_MOL,
        delta_g_cds_kcal_mol: cds_kcal_mol,
        cavity_surface_area_angstrom2: reported_area_a2,
        total_surface_charge: total_q,
        surface_charges: q,
        tessera_coords_bohr: tessera_coords,
    })
}

/// Executes full closed-shell Restricted Hartree-Fock SCRF in solution.
pub fn run_scrf_rhf(
    mol: &Molecule,
    basis: &BasisSet,
    scf_opts: &ScfOptions,
    opts: &SolvationOptions,
) -> Result<SolvationResult, CalcError> {
    opts.model.validate_native()?;
    let rf = ReactionFieldSolver::build(mol, basis, opts)?;
    run_scrf_rhf_inner(mol, basis, scf_opts, opts, &rf, true)
}

pub(crate) fn run_scrf_rhf_inner(
    mol: &Molecule,
    basis: &BasisSet,
    scf_opts: &ScfOptions,
    opts: &SolvationOptions,
    rf: &ReactionFieldSolver,
    compute_gas: bool,
) -> Result<SolvationResult, CalcError> {
    run_scrf_rhf_inner_with_engines(mol, basis, scf_opts, opts, rf, compute_gas).map(|(r, _)| r)
}

pub(crate) fn run_scrf_rhf_inner_with_engines(
    mol: &Molecule,
    basis: &BasisSet,
    scf_opts: &ScfOptions,
    opts: &SolvationOptions,
    rf: &ReactionFieldSolver,
    compute_gas: bool,
) -> Result<(SolvationResult, calchem_scf::ScfReusableEngines), CalcError> {
    opts.model.validate_native()?;
    let use_direct = should_use_direct(basis, scf_opts);
    if use_direct {
        validate_direct_resources_and_options(basis, scf_opts)?;
    } else {
        validate_resources_and_options(basis, scf_opts)?;
    }
    let n = basis.n_ao;
    let (n_occ, _) = basis.validate_rhf_valence(mol)?;

    // 1. One-electron integrals and Fock builder (Stored / Direct / RI-J)
    let s = compute_overlap(basis);
    let t = compute_kinetic(basis);
    let v = compute_nuclear(basis, mol);
    let v_ecp = compute_ecp(basis);
    let mut h_core = Matrix2D::zeros(n, n);
    for i in 0..n * n {
        h_core.data[i] = t.data[i] + v.data[i] + v_ecp.data[i];
    }
    let cosx_stages = calchem_scf::build_cosx_stages_if_needed(mol, basis, scf_opts, true)?;
    let fock_builder = RksFockBuilder::with_jfit_and_cosx_stages(
        mol,
        basis,
        use_direct,
        scf_opts.density_fitting,
        scf_opts.use_gpu,
        None,
        scf_opts.jfit_basis,
        cosx_stages,
    )?;
    let e_nuc = basis.nuclear_repulsion_energy(mol);

    // 3. Orthogonalizer (Cartesian symmetric, spherical 5D/7F, or canonical with lindep removal)
    let (x, xt, lindep_dropped_modes) =
        calchem_scf::build_orthogonalizer(basis, &s, scf_opts.spherical, scf_opts.lindep_thresh)?;
    let n_mo = x.cols;
    if n_mo < n_occ {
        return Err(CalcError::LinearAlgebra(format!(
            "Canonical orthogonalization left {n_mo} MOs, fewer than {n_occ} occupied orbitals"
        )));
    }

    // Initial guess from atomic-block SAD (fallback to core Hamiltonian)
    let (mut p, used_sad_guess) = match sad_guess(mol, basis, &s, n_occ) {
        Ok(p_sad) => (p_sad, true),
        Err(_) => (diagonalize_fock_rhf(&h_core, &x, &xt, n_occ)?.2, false),
    };

    let mut diis = DiisState::from_scf_options(scf_opts);
    let mut diis_pushed = 0usize;
    let mut energy_history = Vec::new();
    let mut rms_history = Vec::new();
    let mut diis_err_history = Vec::new();

    let mut e_prev = 0.0;
    let mut converged = false;
    let mut used_iter = 0;
    let mut last_delta_e = f64::INFINITY;
    let mut last_rms_d = f64::INFINITY;
    let mut prev_diis_err = f64::INFINITY;

    let mut acc = RksFockAccumulator::new(n, &p, scf_opts.conv_density);

    for iter in 1..=scf_opts.max_iter {
        used_iter = iter;

        let was_coarse = !acc.in_tight_pass();
        let (e_solv_elec, v_rf, _q) = rf.reaction_field(&p)?;
        let mut f_0 = Matrix2D::zeros(n, n);
        let mut f = Matrix2D::zeros(n, n);
        {
            let g_2e = acc.update(
                &fock_builder,
                basis,
                &p,
                1.0,
                None,
                iter,
                use_direct,
                last_rms_d,
                prev_diis_err,
            );
            for i in 0..n * n {
                let f0_val = h_core.data[i] + g_2e.data[i];
                f_0.data[i] = f0_val;
                f.data[i] = f0_val + v_rf.data[i];
            }
        }
        if was_coarse && acc.in_tight_pass() && scf_opts.use_cosx {
            diis = DiisState::from_scf_options(scf_opts);
            diis_pushed = 0;
        }

        let e_gas_like = compute_electronic_energy_rhf(&p, &h_core, &f_0);
        let e_tot = e_gas_like + e_nuc + e_solv_elec;
        energy_history.push(e_tot);

        // Pulay commutator error: e = F P S - S P F (or X^T (F P S - S P F) X when n_mo < n)
        let err = calchem_scf::scf_commutator(&f, &p, &s, &x, &xt);
        let diis_err = frobenius_norm(&err);
        diis_err_history.push(diis_err);

        let skip_diis_this_step = used_sad_guess && iter == 1;
        let f_extrap = if scf_opts.use_diis && !skip_diis_this_step {
            diis_pushed += 1;
            let extrap = diis
                .try_push_and_extrapolate(&f, &err)
                .map_err(|e| CalcError::Internal(format!("SCRF DIIS disk spill I/O error: {e}")))?;
            if diis_pushed >= 2 {
                extrap
            } else {
                f.clone()
            }
        } else {
            f.clone()
        };
        let (_evals, _c, mut p_new) = diagonalize_fock_rhf(&f_extrap, &x, &xt, n_occ)?;

        let effective_damping = if scf_opts.damping > 0.0 && scf_opts.damping < 1.0 {
            scf_opts.damping
        } else if !skip_diis_this_step && diis_err > 0.15 && diis_err > prev_diis_err * 1.2 {
            0.3
        } else {
            0.0
        };
        if !skip_diis_this_step {
            prev_diis_err = diis_err;
        }
        if effective_damping > 0.0 {
            for idx in 0..p_new.data.len() {
                p_new.data[idx] =
                    (1.0 - effective_damping) * p_new.data[idx] + effective_damping * p.data[idx];
            }
        }

        let delta_e = if iter == 1 {
            f64::INFINITY
        } else {
            (e_tot - e_prev).abs()
        };
        let rms_d = rms_diff(&p_new, &p);
        rms_history.push(rms_d);

        last_delta_e = delta_e;
        last_rms_d = rms_d;
        e_prev = e_tot;
        p = p_new;

        let grad_tol = (scf_opts.conv_density * 100.0).max(1e-6);
        let e_plateau = (1e-11 * (e_tot.abs() / 100.0).max(1.0)).max(scf_opts.conv_energy * 0.1);
        let d_plateau = (scf_opts.conv_density * 0.5)
            .max(1e-10)
            .min(scf_opts.conv_density.max(1e-8));
        let tight_plateau =
            iter > 8 && delta_e < e_plateau && rms_d < d_plateau && diis_err < grad_tol;
        let criteria_met = iter > 1
            && ((delta_e < scf_opts.conv_energy
                && rms_d < scf_opts.conv_density
                && diis_err < grad_tol)
                || tight_plateau);
        if criteria_met {
            if acc.in_tight_pass() || !use_direct {
                converged = true;
                break;
            } else {
                acc.request_tight_pass();
            }
        }
    }

    if !converged {
        return Err(CalcError::NotConverged {
            iterations: used_iter,
            delta_e: last_delta_e,
            rms_d: last_rms_d,
        });
    }

    // 1 clean full tight_base rebuild at the converged density `p`, with commutator/density verification.
    let fp_density_tol = scf_opts.conv_density;
    let fp_comm_tol = (scf_opts.conv_density * 100.0).max(1e-6);
    let build_rhf_scrf_fock = |p_cur: &Matrix2D| -> Result<(Vec<f64>, Matrix2D, f64, f64), CalcError> {
        let (e_solv_elec, v_rf, q) = rf.reaction_field(p_cur)?;
        let g_2e = fock_builder.build_2e_with_thresh(basis, p_cur, 1.0, None, acc.tight_base());
        let mut f_0 = Matrix2D::zeros(n, n);
        let mut f = Matrix2D::zeros(n, n);
        for i in 0..n * n {
            let f0_val = h_core.data[i] + g_2e.data[i];
            f_0.data[i] = f0_val;
            f.data[i] = f0_val + v_rf.data[i];
        }
        let e_tot = compute_electronic_energy_rhf(p_cur, &h_core, &f_0) + e_nuc + e_solv_elec;
        Ok((q, f, e_tot, e_solv_elec))
    };
    let comm_mat = |f_cur: &Matrix2D, p_cur: &Matrix2D| -> Matrix2D {
        calchem_scf::scf_commutator(f_cur, p_cur, &s, &x, &xt)
    };

    let (mut q_converged, mut final_fock, mut e_final, mut e_solv_elec_final) = build_rhf_scrf_fock(&p)?;
    let comm_0 = comm_mat(&final_fock, &p);
    let comm_norm_0 = frobenius_norm(&comm_0);
    let (mut final_evals, mut final_coeffs, p_cand) = diagonalize_fock_rhf(&final_fock, &x, &xt, n_occ)?;
    let diff_cand = rms_diff(&p_cand, &p);
    if !(comm_norm_0 <= fp_comm_tol && diff_cand < fp_density_tol) {
        let mut fp_diis = scf_opts.use_diis.then(|| DiisState::from_scf_options(scf_opts));
        if let Some(ref mut d) = fp_diis {
            let _ = d.try_push_and_extrapolate(&final_fock, &comm_0)
                .map_err(|e| CalcError::Internal(format!("SCRF DIIS disk spill I/O error: {e}")))?;
        }
        p = p_cand;
        let (q1, f1, e1, es1) = build_rhf_scrf_fock(&p)?;
        q_converged = q1;
        final_fock = f1;
        e_final = e1;
        e_solv_elec_final = es1;
        for fp_step in 1..25 {
            let comm = comm_mat(&final_fock, &p);
            let comm_norm = frobenius_norm(&comm);
            if comm_norm <= fp_comm_tol && fp_step == 1 {
                let (ec, cc, pc) = diagonalize_fock_rhf(&final_fock, &x, &xt, n_occ)?;
                if rms_diff(&pc, &p) < fp_density_tol {
                    final_evals = ec;
                    final_coeffs = cc;
                    break;
                }
            }
            let f_step = if let Some(ref mut d) = fp_diis {
                let ex = d.try_push_and_extrapolate(&final_fock, &comm)
                    .map_err(|e| CalcError::Internal(format!("SCRF DIIS disk spill I/O error: {e}")))?;
                if fp_step >= 1 { ex } else { final_fock.clone() }
            } else {
                final_fock.clone()
            };
            let (e_new, c_new, mut p_new) = diagonalize_fock_rhf(&f_step, &x, &xt, n_occ)?;
            if !scf_opts.use_diis {
                let damp = if scf_opts.damping > 0.0 && scf_opts.damping < 1.0 { scf_opts.damping } else { 0.2 };
                for idx in 0..p_new.data.len() {
                    p_new.data[idx] = (1.0 - damp) * p_new.data[idx] + damp * p.data[idx];
                }
            }
            let diff = rms_diff(&p_new, &p);
            p = p_new;
            final_evals = e_new;
            final_coeffs = c_new;
            let (qn, fn_mat, en, esn) = build_rhf_scrf_fock(&p)?;
            q_converged = qn;
            final_fock = fn_mat;
            e_final = en;
            e_solv_elec_final = esn;
            let norm_cur = frobenius_norm(&comm_mat(&final_fock, &p));
            if diff < fp_density_tol && norm_cur <= fp_comm_tol {
                let (ee, ce, pe) = diagonalize_fock_rhf(&final_fock, &x, &xt, n_occ)?;
                if rms_diff(&pe, &p) < fp_density_tol {
                    final_evals = ee;
                    final_coeffs = ce;
                    p = pe;
                    let (qe, fe, e_ex, ese) = build_rhf_scrf_fock(&p)?;
                    q_converged = qe;
                    final_fock = fe;
                    e_final = e_ex;
                    e_solv_elec_final = ese;
                    if frobenius_norm(&comm_mat(&final_fock, &p)) <= fp_comm_tol {
                        break;
                    }
                }
            }
        }
    }
    e_prev = e_final;
    let final_comm_norm = frobenius_norm(&comm_mat(&final_fock, &p));
    if !final_comm_norm.is_finite() || final_comm_norm > fp_comm_tol {
        return Err(CalcError::NotConverged {
            iterations: used_iter,
            delta_e: last_delta_e,
            rms_d: last_rms_d,
        });
    }

    let (cav_area_a2, tessera_coords) = rf.cavity_area_and_coords();
    let (cds_hartree, cds_kcal_mol, reported_area_a2) =
        compute_cds_energy(mol, opts, cav_area_a2);

    let solvated_energy = e_prev + cds_hartree;
    let (gas_energy, delta_g_solv_hartree, delta_g_elec_kcal_mol) = if compute_gas {
        let gas_e = calchem_scf::rhf(mol, basis, scf_opts)?.total_energy_hartree;
        let dg = solvated_energy - gas_e;
        (gas_e, dg, (dg - cds_hartree) * HARTREE_TO_KCAL_MOL)
    } else {
        (0.0, 0.0, e_solv_elec_final * HARTREE_TO_KCAL_MOL)
    };
    let engines = fock_builder.reusable_engines();
    let (gpu_k, gpu_fb, rij_trunc) = fock_builder.telemetry();

    let diag = ScfDiagnostics {
        iterations: used_iter,
        energy_history,
        rms_density_history: rms_history,
        diis_error_history: diis_err_history,
        gpu_kernel_invocations: gpu_k,
        gpu_fallback_invocations: gpu_fb,
        diis_disk_backed: diis.is_disk_backed(),
        rij_metric_truncated_modes: rij_trunc,
        jfit_basis: scf_opts.jfit_basis,
        lindep_dropped_modes,
    };

    let mut mo_occupations = vec![0.0f64; n_mo];
    for occ in mo_occupations.iter_mut().take(n_occ) {
        *occ = 2.0;
    }

    let wf = ScfWavefunction {
        density_fitting: scf_opts.density_fitting,
        use_cosx: scf_opts.use_cosx,
        cosx_grid: scf_opts.cosx_grid,
        converged,
        iterations: used_iter,
        total_energy_hartree: solvated_energy,
        electronic_energy_hartree: e_prev - e_nuc,
        nuclear_repulsion_hartree: e_nuc,
        n_ao: n,
        n_mo,
        mo_energies: final_evals,
        mo_occupations,
        mo_coefficients: calchem_scf::pad_mo_to_cart(&final_coeffs, n),
        density_alpha: p.data,
        density_beta: None,
        fock_alpha: final_fock.data,
        overlap_matrix: s.data,
        h_core_matrix: h_core.data,
        diagnostics: diag,
    };

    let total_q: f64 = q_converged.iter().sum();

    Ok((SolvationResult {
        solvated_energy,
        gas_energy,
        delta_g_solv: delta_g_solv_hartree,
        delta_g_solv_kcal_mol: delta_g_solv_hartree * HARTREE_TO_KCAL_MOL,
        delta_g_elec_kcal_mol,
        delta_g_cds_kcal_mol: cds_kcal_mol,
        cavity_surface_area_angstrom2: reported_area_a2,
        total_surface_charge: total_q,
        surface_charges: q_converged,
        tessera_coords_bohr: tessera_coords,
        scf_iterations: used_iter,
        converged,
        wavefunction: wf,
    }, engines))
}

/// Executes full closed-shell Restricted Kohn-Sham (RKS) SCRF in solution using `GridLevel::Fine`.
pub fn run_scrf_rks(
    mol: &Molecule,
    basis: &BasisSet,
    scf_opts: &ScfOptions,
    opts: &SolvationOptions,
    xc: XcFunctional,
) -> Result<SolvationResult, CalcError> {
    run_scrf_rks_with_grid(mol, basis, scf_opts, opts, xc, GridLevel::Fine)
}

/// Executes full closed-shell Restricted Kohn-Sham (RKS) SCRF in solution on an explicit DFT grid.
pub fn run_scrf_rks_with_grid(
    mol: &Molecule,
    basis: &BasisSet,
    scf_opts: &ScfOptions,
    opts: &SolvationOptions,
    xc: XcFunctional,
    grid_level: GridLevel,
) -> Result<SolvationResult, CalcError> {
    opts.model.validate_native()?;
    xc.validate_native()?;
    let grid = MolecularGrid::build_for_basis(mol, basis, grid_level);
    let rf = ReactionFieldSolver::build(mol, basis, opts)?;
    run_scrf_rks_inner(mol, basis, scf_opts, opts, xc, &grid, &rf, true)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_scrf_rks_inner(
    mol: &Molecule,
    basis: &BasisSet,
    scf_opts: &ScfOptions,
    opts: &SolvationOptions,
    xc: XcFunctional,
    grid: &MolecularGrid,
    rf: &ReactionFieldSolver,
    compute_gas: bool,
) -> Result<SolvationResult, CalcError> {
    run_scrf_rks_inner_with_engines(mol, basis, scf_opts, opts, xc, grid, rf, compute_gas)
        .map(|(r, _)| r)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_scrf_rks_inner_with_engines(
    mol: &Molecule,
    basis: &BasisSet,
    scf_opts: &ScfOptions,
    opts: &SolvationOptions,
    xc: XcFunctional,
    grid: &MolecularGrid,
    rf: &ReactionFieldSolver,
    compute_gas: bool,
) -> Result<(SolvationResult, calchem_scf::ScfReusableEngines), CalcError> {
    opts.model.validate_native()?;
    let use_direct = should_use_direct(basis, scf_opts);
    if use_direct {
        validate_direct_resources_and_options(basis, scf_opts)?;
    } else {
        validate_resources_and_options(basis, scf_opts)?;
    }
    xc.validate_native()?;
    let n = basis.n_ao;
    let (n_occ, _) = basis.validate_rhf_valence(mol)?;

    let s = compute_overlap(basis);
    let t = compute_kinetic(basis);
    let v = compute_nuclear(basis, mol);
    let v_ecp = compute_ecp(basis);
    let mut h_core = Matrix2D::zeros(n, n);
    for i in 0..n * n {
        h_core.data[i] = t.data[i] + v.data[i] + v_ecp.data[i];
    }
    let need_exx = xc.exact_exchange_fraction().abs() >= 1e-15 || xc.range_separated_params().is_some();
    let cosx_stages = calchem_scf::build_cosx_stages_if_needed(mol, basis, scf_opts, need_exx)?;
    let fock_builder = RksFockBuilder::with_jfit_and_cosx_stages(
        mol,
        basis,
        use_direct,
        scf_opts.density_fitting,
        scf_opts.use_gpu,
        xc.range_separated_params(),
        scf_opts.jfit_basis,
        cosx_stages,
    )?;
    let e_nuc = basis.nuclear_repulsion_energy(mol);
    let e_disp = if xc == XcFunctional::Wb97xd {
        calchem_dft::wb97xd_chg_d2_energy_and_gradient(&mol.atoms)?.0
    } else {
        0.0
    };
    let vxc_engine = RksVxcEngine::new_with_gpu(basis, grid, scf_opts.use_gpu);

    let (x, xt, lindep_dropped_modes) =
        calchem_scf::build_orthogonalizer(basis, &s, scf_opts.spherical, scf_opts.lindep_thresh)?;
    let n_mo = x.cols;
    if n_mo < n_occ {
        return Err(CalcError::LinearAlgebra(format!(
            "Canonical orthogonalization left {n_mo} MOs, fewer than {n_occ} occupied orbitals"
        )));
    }

    let (mut p, used_sad_guess) = match sad_guess(mol, basis, &s, n_occ) {
        Ok(p_sad) => (p_sad, true),
        Err(_) => (diagonalize_fock_rhf(&h_core, &x, &xt, n_occ)?.2, false),
    };

    let mut diis = DiisState::from_scf_options(scf_opts);
    let mut diis_pushed = 0usize;
    let mut energy_history = Vec::new();
    let mut rms_history = Vec::new();
    let mut diis_err_history = Vec::new();

    let mut e_prev = 0.0;
    let mut converged = false;
    let mut used_iter = 0;
    let mut last_delta_e = f64::INFINITY;
    let mut last_rms_d = f64::INFINITY;
    let mut prev_diis_err = f64::INFINITY;

    let mut acc = RksFockAccumulator::new(n, &p, scf_opts.conv_density);
    let coarse_mg = if use_direct
        && !acc.in_tight_pass()
        && matches!(grid.level, calchem_dft::GridLevel::Fine | calchem_dft::GridLevel::UltraFine)
        && (grid.points.len() > 80_000 || grid.streaming.is_some())
        && std::env::var_os("CALCHEM_NO_MULTIGRID").is_none()
    {
        let cg = calchem_dft::MolecularGrid::build_for_basis(mol, basis, calchem_dft::GridLevel::Coarse);
        let cv = RksVxcEngine::new_with_gpu(basis, &cg, scf_opts.use_gpu);
        Some((cg, cv))
    } else {
        None
    };

    for iter in 1..=scf_opts.max_iter {
        used_iter = iter;

        let was_coarse = !acc.in_tight_pass();
        let (e_solv_elec, v_rf, _q) = rf.reaction_field(&p)?;
        let (e_xc, v_xc) = if !acc.in_tight_pass() {
            if let Some((ref cg, ref cv)) = coarse_mg {
                cv.evaluate_with_precision(basis, cg, xc, &p, false)
            } else {
                vxc_engine.evaluate_with_precision(basis, grid, xc, &p, false)
            }
        } else {
            let use_fp64_vxc = prev_diis_err < 8e-5 || last_rms_d < 1e-5;
            vxc_engine.evaluate_with_precision(basis, grid, xc, &p, use_fp64_vxc)
        };

        let mut f = Matrix2D::zeros(n, n);
        let mut e_1e = 0.0;
        let mut e_2e = 0.0;
        {
            let g_2e = acc.update(
                &fock_builder,
                basis,
                &p,
                xc.exact_exchange_fraction(),
                xc.range_separated_params(),
                iter,
                use_direct,
                last_rms_d,
                prev_diis_err,
            );
            for i in 0..n * n {
                f.data[i] = h_core.data[i] + g_2e.data[i] + v_xc.data[i] + v_rf.data[i];
            }
            for mu in 0..n {
                for nu in 0..n {
                    let p_val = p.get(mu, nu);
                    e_1e += p_val * h_core.get(mu, nu);
                    e_2e += 0.5 * p_val * g_2e.get(mu, nu);
                }
            }
        }
        if was_coarse && acc.in_tight_pass() && (coarse_mg.is_some() || scf_opts.use_cosx) {
            diis = DiisState::from_scf_options(scf_opts);
            diis_pushed = 0;
        }
        let e_tot = e_1e + e_2e + e_xc + e_nuc + e_disp + e_solv_elec;
        energy_history.push(e_tot);

        let err = calchem_scf::scf_commutator(&f, &p, &s, &x, &xt);
        let diis_err = frobenius_norm(&err);
        diis_err_history.push(diis_err);

        let skip_diis_this_step = used_sad_guess && iter == 1;
        let f_extrap = if scf_opts.use_diis && !skip_diis_this_step {
            diis_pushed += 1;
            let extrap = diis
                .try_push_and_extrapolate(&f, &err)
                .map_err(|e| CalcError::Internal(format!("SCRF DIIS disk spill I/O error: {e}")))?;
            if diis_pushed >= 2 {
                extrap
            } else {
                f.clone()
            }
        } else {
            f.clone()
        };
        let (_evals, _c, mut p_new) = diagonalize_fock_rhf(&f_extrap, &x, &xt, n_occ)?;

        let effective_damping = if scf_opts.damping > 0.0 && scf_opts.damping < 1.0 {
            scf_opts.damping
        } else if !skip_diis_this_step && diis_err > 0.15 && diis_err > prev_diis_err * 1.2 {
            0.3
        } else {
            0.0
        };
        if !skip_diis_this_step {
            prev_diis_err = diis_err;
        }
        if effective_damping > 0.0 {
            for idx in 0..p_new.data.len() {
                p_new.data[idx] =
                    (1.0 - effective_damping) * p_new.data[idx] + effective_damping * p.data[idx];
            }
        }

        let delta_e = if iter == 1 {
            f64::INFINITY
        } else {
            (e_tot - e_prev).abs()
        };
        let rms_d = rms_diff(&p_new, &p);
        rms_history.push(rms_d);

        last_delta_e = delta_e;
        last_rms_d = rms_d;
        e_prev = e_tot;
        p = p_new;

        let grad_tol = (scf_opts.conv_density * 100.0).max(1e-6);
        let e_plateau = (1e-11 * (e_tot.abs() / 100.0).max(1.0)).max(scf_opts.conv_energy * 0.1);
        let d_plateau = (scf_opts.conv_density * 0.5)
            .max(1e-10)
            .min(scf_opts.conv_density.max(1e-8));
        let tight_plateau =
            iter > 8 && delta_e < e_plateau && rms_d < d_plateau && diis_err < grad_tol;
        let criteria_met = iter > 1
            && ((delta_e < scf_opts.conv_energy
                && rms_d < scf_opts.conv_density
                && diis_err < grad_tol)
                || tight_plateau);
        if criteria_met {
            if acc.in_tight_pass() || !use_direct {
                converged = true;
                break;
            } else {
                acc.request_tight_pass();
            }
        }
    }

    if !converged {
        return Err(CalcError::NotConverged {
            iterations: used_iter,
            delta_e: last_delta_e,
            rms_d: last_rms_d,
        });
    }

    // 1 clean full tight_base rebuild at the converged density `p`, with commutator/density verification.
    let fp_density_tol = scf_opts.conv_density;
    let fp_comm_tol = (scf_opts.conv_density * 100.0).max(1e-6);
    let mut build_rks_scrf_fock = |p_cur: &Matrix2D, force_full: bool| -> Result<(Vec<f64>, Matrix2D, f64, f64), CalcError> {
        let (e_solv_elec, v_rf, q) = rf.reaction_field(p_cur)?;
        if force_full {
            acc.request_tight_pass();
        }
        let g_2e = acc.update(
            &fock_builder,
            basis,
            p_cur,
            xc.exact_exchange_fraction(),
            xc.range_separated_params(),
            if force_full { 1 } else { 2 },
            use_direct,
            0.0,
            0.0,
        );
        let (e_xc, v_xc) = vxc_engine.evaluate_with_precision(basis, grid, xc, p_cur, true);
        let mut f = Matrix2D::zeros(n, n);
        let mut e_1e_2e = 0.0;
        for i in 0..n * n {
            f.data[i] = h_core.data[i] + g_2e.data[i] + v_xc.data[i] + v_rf.data[i];
            e_1e_2e += p_cur.data[i] * (h_core.data[i] + 0.5 * g_2e.data[i]);
        }
        let e_tot = e_1e_2e + e_xc + e_nuc + e_disp + e_solv_elec;
        Ok((q, f, e_tot, e_solv_elec))
    };
    let comm_mat = |f_cur: &Matrix2D, p_cur: &Matrix2D| -> Matrix2D {
        calchem_scf::scf_commutator(f_cur, p_cur, &s, &x, &xt)
    };

    let (mut q_converged, mut final_fock, mut e_final, mut e_solv_elec_final) = build_rks_scrf_fock(&p, true)?;
    let comm_0 = comm_mat(&final_fock, &p);
    let comm_norm_0 = frobenius_norm(&comm_0);
    let (mut final_evals, mut final_coeffs, p_cand) = diagonalize_fock_rhf(&final_fock, &x, &xt, n_occ)?;
    let diff_cand = rms_diff(&p_cand, &p);
    if !(comm_norm_0 <= fp_comm_tol && diff_cand < fp_density_tol) {
        let mut fp_diis = scf_opts.use_diis.then(|| DiisState::from_scf_options(scf_opts));
        if let Some(ref mut d) = fp_diis {
            let _ = d.try_push_and_extrapolate(&final_fock, &comm_0)
                .map_err(|e| CalcError::Internal(format!("SCRF DIIS disk spill I/O error: {e}")))?;
        }
        p = p_cand;
        let (q1, f1, e1, es1) = build_rks_scrf_fock(&p, false)?;
        q_converged = q1;
        final_fock = f1;
        e_final = e1;
        e_solv_elec_final = es1;
        for fp_step in 1..25 {
            let comm = comm_mat(&final_fock, &p);
            let comm_norm = frobenius_norm(&comm);
            if comm_norm <= fp_comm_tol && fp_step == 1 {
                let (ec, cc, pc) = diagonalize_fock_rhf(&final_fock, &x, &xt, n_occ)?;
                if rms_diff(&pc, &p) < fp_density_tol {
                    final_evals = ec;
                    final_coeffs = cc;
                    break;
                }
            }
            let f_step = if let Some(ref mut d) = fp_diis {
                let ex = d.try_push_and_extrapolate(&final_fock, &comm)
                    .map_err(|e| CalcError::Internal(format!("SCRF DIIS disk spill I/O error: {e}")))?;
                if fp_step >= 1 { ex } else { final_fock.clone() }
            } else {
                final_fock.clone()
            };
            let (e_new, c_new, mut p_new) = diagonalize_fock_rhf(&f_step, &x, &xt, n_occ)?;
            if !scf_opts.use_diis {
                let damp = if scf_opts.damping > 0.0 && scf_opts.damping < 1.0 { scf_opts.damping } else { 0.2 };
                for idx in 0..p_new.data.len() {
                    p_new.data[idx] = (1.0 - damp) * p_new.data[idx] + damp * p.data[idx];
                }
            }
            let diff = rms_diff(&p_new, &p);
            p = p_new;
            final_evals = e_new;
            final_coeffs = c_new;
            let (qn, fn_mat, en, esn) = build_rks_scrf_fock(&p, false)?;
            q_converged = qn;
            final_fock = fn_mat;
            e_final = en;
            e_solv_elec_final = esn;
            let norm_cur = frobenius_norm(&comm_mat(&final_fock, &p));
            if diff < fp_density_tol && norm_cur <= fp_comm_tol {
                let (ee, ce, pe) = diagonalize_fock_rhf(&final_fock, &x, &xt, n_occ)?;
                if rms_diff(&pe, &p) < fp_density_tol {
                    final_evals = ee;
                    final_coeffs = ce;
                    p = pe;
                    let (qe, fe, e_ex, ese) = build_rks_scrf_fock(&p, false)?;
                    q_converged = qe;
                    final_fock = fe;
                    e_final = e_ex;
                    e_solv_elec_final = ese;
                    if frobenius_norm(&comm_mat(&final_fock, &p)) <= fp_comm_tol {
                        break;
                    }
                }
            }
        }
    }
    e_prev = e_final;
    let final_comm_norm = frobenius_norm(&comm_mat(&final_fock, &p));
    if !final_comm_norm.is_finite() || final_comm_norm > fp_comm_tol {
        return Err(CalcError::NotConverged {
            iterations: used_iter,
            delta_e: last_delta_e,
            rms_d: last_rms_d,
        });
    }

    let (cav_area_a2, tessera_coords) = rf.cavity_area_and_coords();
    let (cds_hartree, cds_kcal_mol, reported_area_a2) =
        compute_cds_energy(mol, opts, cav_area_a2);

    let solvated_energy = e_prev + cds_hartree;
    let (gas_energy, delta_g_solv_hartree, delta_g_elec_kcal_mol) = if compute_gas {
        let gas_e =
            calchem_scf::rks_with_grid(mol, basis, xc, grid, scf_opts)?.total_energy_hartree;
        let dg = solvated_energy - gas_e;
        (gas_e, dg, (dg - cds_hartree) * HARTREE_TO_KCAL_MOL)
    } else {
        (0.0, 0.0, e_solv_elec_final * HARTREE_TO_KCAL_MOL)
    };
    let engines = fock_builder.reusable_engines();
    let (f_gpu_k, f_gpu_fb, rij_trunc) = fock_builder.telemetry();
    let (vxc_gpu_k, vxc_gpu_fb) = vxc_engine.telemetry();
    let (cv_k, cv_fb) = coarse_mg.as_ref().map(|(_, cv)| cv.telemetry()).unwrap_or((0, 0));
    let gpu_k = f_gpu_k + vxc_gpu_k + cv_k;
    let gpu_fb = f_gpu_fb + vxc_gpu_fb + cv_fb;

    let diag = ScfDiagnostics {
        iterations: used_iter,
        energy_history,
        rms_density_history: rms_history,
        diis_error_history: diis_err_history,
        gpu_kernel_invocations: gpu_k,
        gpu_fallback_invocations: gpu_fb,
        diis_disk_backed: diis.is_disk_backed(),
        rij_metric_truncated_modes: rij_trunc,
        jfit_basis: scf_opts.jfit_basis,
        lindep_dropped_modes,
    };

    let mut mo_occupations = vec![0.0f64; n_mo];
    for occ in mo_occupations.iter_mut().take(n_occ) {
        *occ = 2.0;
    }

    let wf = ScfWavefunction {
        density_fitting: scf_opts.density_fitting,
        use_cosx: scf_opts.use_cosx,
        cosx_grid: scf_opts.cosx_grid,
        converged,
        iterations: used_iter,
        total_energy_hartree: solvated_energy,
        electronic_energy_hartree: e_prev - e_nuc,
        nuclear_repulsion_hartree: e_nuc,
        n_ao: n,
        n_mo,
        mo_energies: final_evals,
        mo_occupations,
        mo_coefficients: calchem_scf::pad_mo_to_cart(&final_coeffs, n),
        density_alpha: p.data,
        density_beta: None,
        fock_alpha: final_fock.data,
        overlap_matrix: s.data,
        h_core_matrix: h_core.data,
        diagnostics: diag,
    };

    let total_q: f64 = q_converged.iter().sum();

    Ok((SolvationResult {
        solvated_energy,
        gas_energy,
        delta_g_solv: delta_g_solv_hartree,
        delta_g_solv_kcal_mol: delta_g_solv_hartree * HARTREE_TO_KCAL_MOL,
        delta_g_elec_kcal_mol,
        delta_g_cds_kcal_mol: cds_kcal_mol,
        cavity_surface_area_angstrom2: reported_area_a2,
        total_surface_charge: total_q,
        surface_charges: q_converged,
        tessera_coords_bohr: tessera_coords,
        scf_iterations: used_iter,
        converged,
        wavefunction: wf,
    }, engines))
}

/// Runs a Self-Consistent Reaction Field (SCRF) unrestricted UHF (`xc = None`) or UKS (`xc = Some(...)`)
/// calculation for open-shell molecules using `GridLevel::Medium`.
pub fn run_scrf_unrestricted(
    mol: &Molecule,
    basis: &BasisSet,
    scf_opts: &ScfOptions,
    opts: &SolvationOptions,
    xc: Option<XcFunctional>,
) -> Result<SolvationResult, CalcError> {
    run_scrf_unrestricted_with_grid(mol, basis, scf_opts, opts, xc, GridLevel::Medium)
}

/// Runs a Self-Consistent Reaction Field (SCRF) unrestricted UHF/UKS calculation on an explicit DFT grid.
pub fn run_scrf_unrestricted_with_grid(
    mol: &Molecule,
    basis: &BasisSet,
    scf_opts: &ScfOptions,
    opts: &SolvationOptions,
    xc: Option<XcFunctional>,
    grid_level: GridLevel,
) -> Result<SolvationResult, CalcError> {
    let rf = ReactionFieldSolver::build(mol, basis, opts)?;
    let grid_opt = xc.map(|_| MolecularGrid::build_for_basis(mol, basis, grid_level));
    run_scrf_unrestricted_inner_with_engines(
        mol,
        basis,
        scf_opts,
        opts,
        xc,
        grid_opt.as_ref(),
        &rf,
        true,
    )
    .map(|(res, _, _)| res)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_scrf_unrestricted_inner_with_engines(
    mol: &Molecule,
    basis: &BasisSet,
    scf_opts: &ScfOptions,
    opts: &SolvationOptions,
    xc: Option<XcFunctional>,
    grid_opt: Option<&MolecularGrid>,
    rf: &ReactionFieldSolver,
    compute_gas: bool,
) -> Result<(SolvationResult, UhfWavefunction, calchem_scf::ScfReusableEngines), CalcError> {
    opts.model.validate_native()?;
    if let Some(func) = xc {
        func.validate_native()?;
    }
    let use_direct = should_use_direct(basis, scf_opts);
    if use_direct {
        validate_direct_resources_for_method(basis, scf_opts, true)?;
    } else {
        validate_open_shell_stored_resources(basis, scf_opts)?;
    }

    let (n_alpha, n_beta) = basis.validate_uhf_valence(mol)?;
    let n = basis.n_ao;
    if n == 0 || n_alpha > n || n_beta > n {
        return Err(CalcError::UnsupportedBasis(format!(
            "Insufficient AO basis functions ({n}) for ({n_alpha}, {n_beta}) electrons"
        )));
    }

    let s = compute_overlap(basis);
    let t = compute_kinetic(basis);
    let v = compute_nuclear(basis, mol);
    let v_ecp = compute_ecp(basis);
    let mut h_core = Matrix2D::zeros(n, n);
    for i in 0..n * n {
        h_core.data[i] = t.data[i] + v.data[i] + v_ecp.data[i];
    }

    let need_exx_u = xc.map_or(true, |f| {
        f.exact_exchange_fraction().abs() >= 1e-15 || f.range_separated_params().is_some()
    });
    let cosx_stages = calchem_scf::build_cosx_stages_if_needed(mol, basis, scf_opts, need_exx_u)?;
    let fock_builder = UksFockBuilder::with_jfit_and_cosx_stages(
        mol,
        basis,
        use_direct,
        scf_opts.density_fitting,
        scf_opts.use_gpu,
        xc.and_then(|f| f.range_separated_params()),
        scf_opts.jfit_basis,
        cosx_stages,
    )?;
    let e_nuc = basis.nuclear_repulsion_energy(mol);
    let e_disp = if xc == Some(XcFunctional::Wb97xd) {
        calchem_dft::wb97xd_chg_d2_energy_and_gradient(&mol.atoms)?.0
    } else {
        0.0
    };

    let vxc_engine = match (xc, &grid_opt) {
        (Some(_), Some(grid)) => Some(UksVxcEngine::new_with_gpu(basis, grid, scf_opts.use_gpu)),
        _ => None,
    };

    let (x, xt, lindep_dropped_modes) =
        calchem_scf::build_orthogonalizer(basis, &s, scf_opts.spherical, scf_opts.lindep_thresh)?;
    let n_mo = x.cols;
    if n_mo < n_alpha.max(n_beta) {
        return Err(CalcError::LinearAlgebra(format!(
            "Canonical orthogonalization left {n_mo} MOs, fewer than {} occupied spin orbitals",
            n_alpha.max(n_beta)
        )));
    }

    let (mut pa, mut pb, used_sad_guess) = match sad_guess_uhf(mol, basis, &s, n_alpha, n_beta) {
        Ok((pa_sad, pb_sad)) => (pa_sad, pb_sad, true),
        Err(_) => {
            let (_, _, pa_h) = diagonalize_fock_uhf(&h_core, &x, &xt, n_alpha)?;
            let (_, _, pb_h) = diagonalize_fock_uhf(&h_core, &x, &xt, n_beta)?;
            (pa_h, pb_h, false)
        }
    };

    let stack_mat = |a: &Matrix2D, b: &Matrix2D| -> Matrix2D {
        let mut out = Matrix2D::zeros(a.rows + b.rows, a.cols);
        out.data[..a.data.len()].copy_from_slice(&a.data);
        out.data[a.data.len()..].copy_from_slice(&b.data);
        out
    };
    let unstack_mat = |m: &Matrix2D| -> (Matrix2D, Matrix2D) {
        let mut a = Matrix2D::zeros(n, n);
        let mut b = Matrix2D::zeros(n, n);
        a.data.copy_from_slice(&m.data[..n * n]);
        b.data.copy_from_slice(&m.data[n * n..]);
        (a, b)
    };

    let mut diis = DiisState::from_scf_options(scf_opts);
    let mut diis_pushed = 0usize;
    let mut e_prev = 0.0f64;
    let mut converged = false;
    let mut used_iter = 0usize;
    let mut last_delta_e = f64::INFINITY;
    let mut last_rms_d = f64::INFINITY;
    let mut prev_diis_err = f64::INFINITY;
    let mut energy_history = Vec::new();
    let mut rms_history = Vec::new();
    let mut diis_err_history = Vec::new();

    let exx_frac = xc.map_or(1.0, |f| f.exact_exchange_fraction());
    let range_sep = xc.and_then(|f| f.range_separated_params());
    let mut acc = UksFockAccumulator::new(n, &pa, &pb, scf_opts.conv_density);

    for iter in 1..=scf_opts.max_iter {
        used_iter = iter;
        let was_coarse = !acc.in_tight_pass();
        let (e_xc, va_xc, vb_xc) = match (xc, &grid_opt, &vxc_engine) {
            (Some(func), Some(grid), Some(eng)) => eng.evaluate(basis, grid, func, &pa, &pb),
            _ => (0.0, Matrix2D::zeros(n, n), Matrix2D::zeros(n, n)),
        };

        let mut p_tot = Matrix2D::zeros(n, n);
        for idx in 0..n * n {
            p_tot.data[idx] = pa.data[idx] + pb.data[idx];
        }
        let (e_solv_elec, v_rf, _q) = rf.reaction_field(&p_tot)?;

        let mut fa = Matrix2D::zeros(n, n);
        let mut fb = Matrix2D::zeros(n, n);
        let mut e_1e_2e = 0.0;
        {
            let (ga, gb) = acc.update(
                &fock_builder,
                basis,
                &pa,
                &pb,
                exx_frac,
                range_sep,
                iter,
                use_direct,
                last_rms_d,
                prev_diis_err,
            );
            for i in 0..n * n {
                fa.data[i] = h_core.data[i] + ga.data[i] + va_xc.data[i] + v_rf.data[i];
                fb.data[i] = h_core.data[i] + gb.data[i] + vb_xc.data[i] + v_rf.data[i];
                e_1e_2e += pa.data[i] * (h_core.data[i] + 0.5 * ga.data[i])
                    + pb.data[i] * (h_core.data[i] + 0.5 * gb.data[i]);
            }
        }
        if was_coarse && acc.in_tight_pass() && scf_opts.use_cosx {
            diis = DiisState::from_scf_options(scf_opts);
            diis_pushed = 0;
        }
        let e_tot = e_1e_2e + e_xc + e_nuc + e_disp + e_solv_elec;
        energy_history.push(e_tot);

        let err_a = calchem_scf::scf_commutator(&fa, &pa, &s, &x, &xt);
        let err_b = calchem_scf::scf_commutator(&fb, &pb, &s, &x, &xt);
        let err_stacked = stack_mat(&err_a, &err_b);
        let diis_err = frobenius_norm(&err_stacked);
        diis_err_history.push(diis_err);

        let skip_diis_this_step = used_sad_guess && iter == 1;
        let (fa_extrap, fb_extrap) = if scf_opts.use_diis && !skip_diis_this_step {
            diis_pushed += 1;
            let ex = diis
                .try_push_and_extrapolate(&stack_mat(&fa, &fb), &err_stacked)
                .map_err(|e| CalcError::Internal(format!("DIIS disk spill I/O error: {e}")))?;
            if diis_pushed >= 2 {
                unstack_mat(&ex)
            } else {
                (fa.clone(), fb.clone())
            }
        } else {
            (fa.clone(), fb.clone())
        };

        let (_eps_a, _ca_new, mut pa_new) = diagonalize_fock_uhf(&fa_extrap, &x, &xt, n_alpha)?;
        let (_eps_b, _cb_new, mut pb_new) = diagonalize_fock_uhf(&fb_extrap, &x, &xt, n_beta)?;

        let damping = if scf_opts.damping > 0.0 && scf_opts.damping < 1.0 {
            scf_opts.damping
        } else if !skip_diis_this_step && diis_err > 0.15 && diis_err > prev_diis_err * 1.2 {
            0.3
        } else {
            0.0
        };
        if !skip_diis_this_step {
            prev_diis_err = diis_err;
        }
        if damping > 0.0 {
            for idx in 0..pa_new.data.len() {
                pa_new.data[idx] = (1.0 - damping) * pa_new.data[idx] + damping * pa.data[idx];
                pb_new.data[idx] = (1.0 - damping) * pb_new.data[idx] + damping * pb.data[idx];
            }
        }

        let delta_e = if iter == 1 {
            f64::INFINITY
        } else {
            (e_tot - e_prev).abs()
        };
        let rms_d = rms_diff(&pa_new, &pa).max(rms_diff(&pb_new, &pb));
        rms_history.push(rms_d);
        last_delta_e = delta_e;
        last_rms_d = rms_d;
        pa = pa_new;
        pb = pb_new;
        e_prev = e_tot;

        let grad_tol = (scf_opts.conv_density * 100.0).max(1e-6);
        let e_plateau = (1e-11 * (e_tot.abs() / 100.0).max(1.0)).max(scf_opts.conv_energy * 0.1);
        let d_plateau = (scf_opts.conv_density * 0.5)
            .max(1e-10)
            .min(scf_opts.conv_density.max(1e-8));
        let tight_plateau =
            iter > 8 && delta_e < e_plateau && rms_d < d_plateau && diis_err < grad_tol;
        let criteria_met = iter > 1
            && ((delta_e < scf_opts.conv_energy
                && rms_d < scf_opts.conv_density
                && diis_err < grad_tol)
                || tight_plateau);
        if criteria_met {
            if acc.in_tight_pass() || !use_direct {
                converged = true;
                break;
            } else {
                acc.request_tight_pass();
            }
        }
    }

    if !converged {
        return Err(CalcError::NotConverged {
            iterations: used_iter,
            delta_e: last_delta_e,
            rms_d: last_rms_d,
        });
    }

    // 1 clean full tight_base rebuild at converged (pa, pb), with commutator/density verification.
    let fp_density_tol = scf_opts.conv_density;
    let fp_comm_tol = (scf_opts.conv_density * 100.0).max(1e-6);
    let build_uks_scrf_fock = |pa_cur: &Matrix2D, pb_cur: &Matrix2D| -> Result<(Vec<f64>, Matrix2D, Matrix2D, f64, f64), CalcError> {
        let (ga_full, gb_full) = fock_builder.build_2e_with_thresh(
            basis,
            pa_cur,
            pb_cur,
            exx_frac,
            range_sep,
            acc.tight_base(),
        );
        let (e_xc, va_xc, vb_xc) = match (xc, &grid_opt, &vxc_engine) {
            (Some(func), Some(grid), Some(eng)) => eng.evaluate(basis, grid, func, pa_cur, pb_cur),
            _ => (0.0, Matrix2D::zeros(n, n), Matrix2D::zeros(n, n)),
        };
        let mut p_tot = Matrix2D::zeros(n, n);
        for idx in 0..n * n {
            p_tot.data[idx] = pa_cur.data[idx] + pb_cur.data[idx];
        }
        let (e_solv_elec, v_rf, q) = rf.reaction_field(&p_tot)?;
        let mut fa = Matrix2D::zeros(n, n);
        let mut fb = Matrix2D::zeros(n, n);
        let mut e_1e_2e = 0.0;
        for i in 0..n * n {
            fa.data[i] = h_core.data[i] + ga_full.data[i] + va_xc.data[i] + v_rf.data[i];
            fb.data[i] = h_core.data[i] + gb_full.data[i] + vb_xc.data[i] + v_rf.data[i];
            e_1e_2e += pa_cur.data[i] * (h_core.data[i] + 0.5 * ga_full.data[i])
                + pb_cur.data[i] * (h_core.data[i] + 0.5 * gb_full.data[i]);
        }
        let e_tot = e_1e_2e + e_xc + e_nuc + e_disp + e_solv_elec;
        Ok((q, fa, fb, e_tot, e_solv_elec))
    };
    let comm_spin = |f_cur: &Matrix2D, p_cur: &Matrix2D| -> Matrix2D {
        calchem_scf::scf_commutator(f_cur, p_cur, &s, &x, &xt)
    };

    let (mut q_converged, mut final_fa, mut final_fb, mut e_final, mut e_solv_elec_final) =
        build_uks_scrf_fock(&pa, &pb)?;
    let err_0 = stack_mat(&comm_spin(&final_fa, &pa), &comm_spin(&final_fb, &pb));
    let comm_norm_0 = frobenius_norm(&err_0);
    let (mut final_evals, mut final_coeffs, pa_cand) = diagonalize_fock_uhf(&final_fa, &x, &xt, n_alpha)?;
    let (mut final_evals_b, mut final_coeffs_b, pb_cand) = diagonalize_fock_uhf(&final_fb, &x, &xt, n_beta)?;
    let diff_cand = rms_diff(&pa_cand, &pa).max(rms_diff(&pb_cand, &pb));

    if !(comm_norm_0 <= fp_comm_tol && diff_cand < fp_density_tol) {
        let mut fp_diis = scf_opts.use_diis.then(|| DiisState::from_scf_options(scf_opts));
        if let Some(ref mut d) = fp_diis {
            let _ = d.try_push_and_extrapolate(&stack_mat(&final_fa, &final_fb), &err_0)
                .map_err(|e| CalcError::Internal(format!("SCRF DIIS disk spill I/O error: {e}")))?;
        }
        pa = pa_cand;
        pb = pb_cand;
        let (q1, fa1, fb1, e1, es1) = build_uks_scrf_fock(&pa, &pb)?;
        q_converged = q1;
        final_fa = fa1;
        final_fb = fb1;
        e_final = e1;
        e_solv_elec_final = es1;

        for fp_step in 1..25 {
            let err_cur = stack_mat(&comm_spin(&final_fa, &pa), &comm_spin(&final_fb, &pb));
            let comm_norm = frobenius_norm(&err_cur);
            if comm_norm <= fp_comm_tol && fp_step == 1 {
                let (ea_c, ca_c, pa_c) = diagonalize_fock_uhf(&final_fa, &x, &xt, n_alpha)?;
                let (eb_c, cb_c, pb_c) = diagonalize_fock_uhf(&final_fb, &x, &xt, n_beta)?;
                if rms_diff(&pa_c, &pa).max(rms_diff(&pb_c, &pb)) < fp_density_tol {
                    final_evals = ea_c;
                    final_coeffs = ca_c;
                    final_evals_b = eb_c;
                    final_coeffs_b = cb_c;
                    break;
                }
            }
            let (fa_step, fb_step) = if let Some(ref mut d) = fp_diis {
                let ex = d.try_push_and_extrapolate(&stack_mat(&final_fa, &final_fb), &err_cur)
                    .map_err(|e| CalcError::Internal(format!("SCRF DIIS disk spill I/O error: {e}")))?;
                if fp_step >= 1 { unstack_mat(&ex) } else { (final_fa.clone(), final_fb.clone()) }
            } else {
                (final_fa.clone(), final_fb.clone())
            };
            let (ea_n, ca_n, mut pa_n) = diagonalize_fock_uhf(&fa_step, &x, &xt, n_alpha)?;
            let (eb_n, cb_n, mut pb_n) = diagonalize_fock_uhf(&fb_step, &x, &xt, n_beta)?;
            if !scf_opts.use_diis {
                let damp = if scf_opts.damping > 0.0 && scf_opts.damping < 1.0 { scf_opts.damping } else { 0.2 };
                for idx in 0..pa_n.data.len() {
                    pa_n.data[idx] = (1.0 - damp) * pa_n.data[idx] + damp * pa.data[idx];
                    pb_n.data[idx] = (1.0 - damp) * pb_n.data[idx] + damp * pb.data[idx];
                }
            }
            let diff = rms_diff(&pa_n, &pa).max(rms_diff(&pb_n, &pb));
            pa = pa_n;
            pb = pb_n;
            final_evals = ea_n;
            final_coeffs = ca_n;
            final_evals_b = eb_n;
            final_coeffs_b = cb_n;
            let (qn, fan, fbn, en, esn) = build_uks_scrf_fock(&pa, &pb)?;
            q_converged = qn;
            final_fa = fan;
            final_fb = fbn;
            e_final = en;
            e_solv_elec_final = esn;
            let norm_cur = frobenius_norm(&stack_mat(&comm_spin(&final_fa, &pa), &comm_spin(&final_fb, &pb)));
            if diff < fp_density_tol && norm_cur <= fp_comm_tol {
                let (ea_e, ca_e, pa_e) = diagonalize_fock_uhf(&final_fa, &x, &xt, n_alpha)?;
                let (eb_e, cb_e, pb_e) = diagonalize_fock_uhf(&final_fb, &x, &xt, n_beta)?;
                if rms_diff(&pa_e, &pa).max(rms_diff(&pb_e, &pb)) < fp_density_tol {
                    final_evals = ea_e;
                    final_coeffs = ca_e;
                    final_evals_b = eb_e;
                    final_coeffs_b = cb_e;
                    pa = pa_e;
                    pb = pb_e;
                    let (qe, fae, fbe, ee, ese) = build_uks_scrf_fock(&pa, &pb)?;
                    q_converged = qe;
                    final_fa = fae;
                    final_fb = fbe;
                    e_final = ee;
                    e_solv_elec_final = ese;
                    let norm_ex = frobenius_norm(&stack_mat(&comm_spin(&final_fa, &pa), &comm_spin(&final_fb, &pb)));
                    if norm_ex <= fp_comm_tol {
                        break;
                    }
                }
            }
        }
    }
    e_prev = e_final;
    let final_comm_norm = frobenius_norm(&stack_mat(&comm_spin(&final_fa, &pa), &comm_spin(&final_fb, &pb)));
    if !final_comm_norm.is_finite() || final_comm_norm > fp_comm_tol {
        return Err(CalcError::NotConverged {
            iterations: used_iter,
            delta_e: last_delta_e,
            rms_d: last_rms_d,
        });
    }

    let (cav_area_a2, tessera_coords) = rf.cavity_area_and_coords();
    let (cds_hartree, cds_kcal_mol, reported_area_a2) =
        compute_cds_energy(mol, opts, cav_area_a2);
    let solvated_energy = e_prev + cds_hartree;
    let (gas_energy, delta_g_solv_hartree, delta_g_elec_kcal_mol) = if compute_gas {
        let gas_wf = match (xc, grid_opt) {
            (None, _) => calchem_scf::uhf(mol, basis, scf_opts)?,
            (Some(func), Some(grid)) => calchem_scf::uks_with_grid(mol, basis, func, grid, scf_opts)?,
            _ => unreachable!(),
        };
        let gas_e = gas_wf.total_energy_hartree;
        let dg = solvated_energy - gas_e;
        (gas_e, dg, (dg - cds_hartree) * HARTREE_TO_KCAL_MOL)
    } else {
        (0.0, 0.0, e_solv_elec_final * HARTREE_TO_KCAL_MOL)
    };

    let engines = fock_builder.reusable_engines();
    let (f_gpu_k, f_gpu_fb, rij_trunc) = fock_builder.telemetry();
    let (vxc_gpu_k, vxc_gpu_fb) = vxc_engine.as_ref().map_or((0, 0), |e| e.telemetry());
    let gpu_k = f_gpu_k + vxc_gpu_k;
    let gpu_fb = f_gpu_fb + vxc_gpu_fb;
    let diag = ScfDiagnostics {
        iterations: used_iter,
        energy_history,
        rms_density_history: rms_history,
        diis_error_history: diis_err_history,
        gpu_kernel_invocations: gpu_k,
        gpu_fallback_invocations: gpu_fb,
        diis_disk_backed: diis.is_disk_backed(),
        rij_metric_truncated_modes: rij_trunc,
        jfit_basis: scf_opts.jfit_basis,
        lindep_dropped_modes,
    };

    let s_squared = calchem_scf::uhf_s_squared(&pa, &pb, &s, n_alpha, n_beta);
    let ca_padded = calchem_scf::pad_mo_to_cart(&final_coeffs, n);
    let cb_padded = calchem_scf::pad_mo_to_cart(&final_coeffs_b, n);

    let uhf_wf = UhfWavefunction {
        density_fitting: scf_opts.density_fitting,
        use_cosx: scf_opts.use_cosx,
        cosx_grid: scf_opts.cosx_grid,
        converged,
        iterations: used_iter,
        total_energy_hartree: solvated_energy,
        electronic_energy_hartree: e_prev - e_nuc,
        nuclear_repulsion_hartree: e_nuc,
        n_ao: n,
        n_alpha,
        n_beta,
        mo_energies_alpha: final_evals.clone(),
        mo_energies_beta: final_evals_b,
        mo_coefficients_alpha: ca_padded.clone(),
        mo_coefficients_beta: cb_padded,
        density_alpha: pa.data.clone(),
        density_beta: pb.data.clone(),
        s_squared,
        overlap_matrix: s.data.clone(),
        diagnostics: diag.clone(),
    };

    let mut mo_occupations = vec![0.0f64; n_mo];
    for occ in mo_occupations.iter_mut().take(n_alpha) {
        *occ = 1.0;
    }

    let wf = ScfWavefunction {
        density_fitting: scf_opts.density_fitting,
        use_cosx: scf_opts.use_cosx,
        cosx_grid: scf_opts.cosx_grid,
        converged,
        iterations: used_iter,
        total_energy_hartree: solvated_energy,
        electronic_energy_hartree: e_prev - e_nuc,
        nuclear_repulsion_hartree: e_nuc,
        n_ao: n,
        n_mo,
        mo_energies: final_evals,
        mo_occupations,
        mo_coefficients: ca_padded,
        density_alpha: pa.data,
        density_beta: Some(pb.data),
        fock_alpha: final_fa.data,
        overlap_matrix: s.data,
        h_core_matrix: h_core.data,
        diagnostics: diag,
    };

    let total_q: f64 = q_converged.iter().sum();

    Ok((
        SolvationResult {
            solvated_energy,
            gas_energy,
            delta_g_solv: delta_g_solv_hartree,
            delta_g_solv_kcal_mol: delta_g_solv_hartree * HARTREE_TO_KCAL_MOL,
            delta_g_elec_kcal_mol,
            delta_g_cds_kcal_mol: cds_kcal_mol,
            cavity_surface_area_angstrom2: reported_area_a2,
            total_surface_charge: total_q,
            surface_charges: q_converged,
            tessera_coords_bohr: tessera_coords,
            scf_iterations: used_iter,
            converged,
            wavefunction: wf,
        },
        uhf_wf,
        engines,
    ))
}

/// Unified entrypoint for SCRF solvation calculations across HF and DFT (default grid).
pub fn run_scrf(
    mol: &Molecule,
    basis: &BasisSet,
    scf_opts: &ScfOptions,
    opts: &SolvationOptions,
    method: &str,
    xc: Option<XcFunctional>,
) -> Result<SolvationResult, CalcError> {
    let m = method.trim().to_ascii_lowercase();
    let is_open_shell = mol.multiplicity > 1
        || mol.nelectron().map(|ne| ne % 2 != 0).unwrap_or(false)
        || m == "uhf"
        || m == "uks";
    let default_grid = if is_open_shell {
        GridLevel::Medium
    } else {
        GridLevel::Fine
    };
    run_scrf_with_grid(mol, basis, scf_opts, opts, method, xc, default_grid)
}

/// Executes closed-shell SCRF in solution without running a separate gas-phase reference SCF.
/// Ideal for nuclear gradients, geometry optimizations, and finite-difference Hessians.
pub fn run_scrf_solvated_only_with_grid(
    mol: &Molecule,
    basis: &BasisSet,
    scf_opts: &ScfOptions,
    opts: &SolvationOptions,
    xc: Option<XcFunctional>,
    grid: Option<&MolecularGrid>,
) -> Result<SolvationResult, CalcError> {
    run_scrf_solvated_only_with_grid_and_engines(mol, basis, scf_opts, opts, xc, grid)
        .map(|(r, _)| r)
}

/// Executes closed-shell SCRF in solution without a gas-phase reference SCF and also returns
/// reusable 2e engines (`Arc<CosxEngine>`, `Arc<RiJEngine>`) for analytical CPKS Hessians.
pub fn run_scrf_solvated_only_with_grid_and_engines(
    mol: &Molecule,
    basis: &BasisSet,
    scf_opts: &ScfOptions,
    opts: &SolvationOptions,
    xc: Option<XcFunctional>,
    grid: Option<&MolecularGrid>,
) -> Result<(SolvationResult, calchem_scf::ScfReusableEngines), CalcError> {
    opts.model.validate_native()?;
    let rf = ReactionFieldSolver::build(mol, basis, opts)?;
    match xc {
        None => run_scrf_rhf_inner_with_engines(mol, basis, scf_opts, opts, &rf, false),
        Some(func) => {
            func.validate_native()?;
            if let Some(g) = grid {
                run_scrf_rks_inner_with_engines(mol, basis, scf_opts, opts, func, g, &rf, false)
            } else {
                let g = MolecularGrid::build_for_basis(mol, basis, GridLevel::Medium);
                run_scrf_rks_inner_with_engines(mol, basis, scf_opts, opts, func, &g, &rf, false)
            }
        }
    }
}

/// Executes unrestricted SCRF in solution without a gas-phase reference SCF and also returns
/// the converged `UhfWavefunction` and reusable 2e engines for analytical open-shell CPKS Hessians.
pub fn run_scrf_unrestricted_solvated_only_with_grid_and_engines(
    mol: &Molecule,
    basis: &BasisSet,
    scf_opts: &ScfOptions,
    opts: &SolvationOptions,
    xc: Option<XcFunctional>,
    grid: Option<&MolecularGrid>,
) -> Result<(SolvationResult, UhfWavefunction, calchem_scf::ScfReusableEngines), CalcError> {
    opts.model.validate_native()?;
    let rf = ReactionFieldSolver::build(mol, basis, opts)?;
    let owned_grid = if xc.is_some() && grid.is_none() {
        Some(MolecularGrid::build_for_basis(mol, basis, GridLevel::Medium))
    } else {
        None
    };
    let g_ref = grid.or(owned_grid.as_ref());
    run_scrf_unrestricted_inner_with_engines(mol, basis, scf_opts, opts, xc, g_ref, &rf, false)
}

/// Unified entrypoint for SCRF solvation calculations across HF and DFT on an explicit DFT grid.
pub fn run_scrf_with_grid(
    mol: &Molecule,
    basis: &BasisSet,
    scf_opts: &ScfOptions,
    opts: &SolvationOptions,
    method: &str,
    xc: Option<XcFunctional>,
    grid_level: GridLevel,
) -> Result<SolvationResult, CalcError> {
    let m = method.trim().to_ascii_lowercase();
    let is_open_shell = mol.multiplicity > 1
        || mol.nelectron().map(|ne| ne % 2 != 0).unwrap_or(false)
        || m == "uhf"
        || m == "uks";

    if is_open_shell {
        return match m.as_str() {
            "uhf" | "rhf" | "hf" => {
                run_scrf_unrestricted_with_grid(mol, basis, scf_opts, opts, None, grid_level)
            }
            "uks" | "rks" | "dft" => {
                let func = xc.unwrap_or(XcFunctional::B3lyp);
                run_scrf_unrestricted_with_grid(mol, basis, scf_opts, opts, Some(func), grid_level)
            }
            "b3lyp" | "b3lyp5" | "pbe" | "blyp" | "svwn5" | "pbe0" | "camb3lyp" | "cam-b3lyp"
            | "wb97xd" | "wb97x-d" | "wb97x" => {
                let func = XcFunctional::from_name(method)?;
                if xc.is_some_and(|x| x != func) {
                    return Err(CalcError::UnsupportedMethod(
                        "Conflicting method and XC identities".into(),
                    ));
                }
                run_scrf_unrestricted_with_grid(mol, basis, scf_opts, opts, Some(func), grid_level)
            }
            other => Err(CalcError::UnsupportedMethod(format!(
                "Unsupported open-shell SCRF method: {other}"
            ))),
        };
    }

    match m.as_str() {
        "rhf" | "hf" => run_scrf_rhf(mol, basis, scf_opts, opts),
        "rks" | "dft" => {
            let func = xc.unwrap_or(XcFunctional::B3lyp);
            run_scrf_rks_with_grid(mol, basis, scf_opts, opts, func, grid_level)
        }
        "b3lyp" | "b3lyp5" | "pbe" | "blyp" | "svwn5" | "pbe0" | "camb3lyp" | "cam-b3lyp"
        | "wb97xd" | "wb97x-d" | "wb97x" => {
            let func = XcFunctional::from_name(method)?;
            if xc.is_some_and(|x| x != func) {
                return Err(CalcError::UnsupportedMethod(
                    "Conflicting method and XC identities".into(),
                ));
            }
            run_scrf_rks_with_grid(mol, basis, scf_opts, opts, func, grid_level)
        }
        other => Err(CalcError::UnsupportedMethod(format!(
            "Unsupported SCRF method: {other}"
        ))),
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn compute_electronic_energy_rhf(p: &Matrix2D, h_core: &Matrix2D, fock: &Matrix2D) -> f64 {
    let n = h_core.rows;
    let mut e_elec = 0.0;
    for mu in 0..n {
        for nu in 0..n {
            e_elec += 0.5 * p.get(mu, nu) * (h_core.get(mu, nu) + fock.get(mu, nu));
        }
    }
    e_elec
}

fn diagonalize_fock_uhf(
    fock: &Matrix2D,
    x: &Matrix2D,
    xt: &Matrix2D,
    n_occ: usize,
) -> Result<(Vec<f64>, Matrix2D, Matrix2D), CalcError> {
    let n = fock.rows;
    let fp = matmul(&matmul(xt, fock), x);
    let (eps, cp) = eigh_sym(&fp, 100, 1e-14)?;
    let c = matmul(x, &cp);
    let mut p = Matrix2D::zeros(n, n);
    for mu in 0..n {
        for nu in 0..n {
            let mut sum = 0.0;
            for m in 0..n_occ {
                sum += c.get(mu, m) * c.get(nu, m);
            }
            p.set(mu, nu, sum);
        }
    }
    Ok((eps, c, p))
}

fn diagonalize_fock_rhf(
    fock: &Matrix2D,
    x: &Matrix2D,
    xt: &Matrix2D,
    n_occ: usize,
) -> Result<(Vec<f64>, Matrix2D, Matrix2D), CalcError> {
    let n = fock.rows;
    let fp = matmul(&matmul(xt, fock), x);
    let (eps, cp) = eigh_sym(&fp, 100, 1e-14)?;
    let c = matmul(x, &cp);
    let mut p = Matrix2D::zeros(n, n);
    for mu in 0..n {
        for nu in 0..n {
            let mut sum = 0.0;
            for m in 0..n_occ {
                sum += c.get(mu, m) * c.get(nu, m);
            }
            p.set(mu, nu, 2.0 * sum);
        }
    }
    Ok((eps, c, p))
}

fn compute_dipole_matrices(basis: &BasisSet, origin: [f64; 3]) -> [Matrix2D; 3] {
    let n = basis.n_ao;
    let mut out = [
        Matrix2D::zeros(n, n),
        Matrix2D::zeros(n, n),
        Matrix2D::zeros(n, n),
    ];
    for q in 0..3 {
        for sh_a in &basis.shells {
            let comps_a = sh_a.components();
            for sh_b in &basis.shells {
                let comps_b = sh_b.components();
                for (ia, &ca) in comps_a.iter().enumerate() {
                    let mu = sh_a.ao_offset + ia;
                    for (ib, &cb) in comps_b.iter().enumerate() {
                        let nu = sh_b.ao_offset + ib;
                        let mut sum_prim = 0.0;
                        for (pa_idx, pa) in sh_a.primitives.iter().enumerate() {
                            let norm_a = sh_a.primitive_norm_for(pa_idx, ca);
                            for (pb_idx, pb) in sh_b.primitives.iter().enumerate() {
                                let norm_b = sh_b.primitive_norm_for(pb_idx, cb);
                                let weight = pa.coeff * pb.coeff * norm_a * norm_b;
                                let pair = GaussianPair::new(
                                    pa.exponent,
                                    sh_a.center,
                                    pb.exponent,
                                    sh_b.center,
                                );
                                let mut ca_plus = ca.map(|v| v as i32);
                                ca_plus[q] += 1;
                                let cb_i32 = cb.map(|v| v as i32);
                                let s_ab = overlap_primitive(ca.map(|v| v as i32), cb_i32, &pair);
                                let x_ab = overlap_primitive(ca_plus, cb_i32, &pair)
                                    + (sh_a.center[q] - origin[q]) * s_ab;
                                sum_prim += weight * x_ab;
                            }
                        }
                        out[q].set(mu, nu, sum_prim);
                    }
                }
            }
        }
    }
    out
}
