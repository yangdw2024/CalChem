//! Analytical and numerical nuclear gradients for Continuum Solvation (C-PCM / COSMO / IEF-PCM / SMD / Onsager).
//!
//! Evaluates the fixed-AO-density partial finite-difference nuclear gradient on the exact same
//! reaction-field and CDS energy surface as `scrf.rs` (`ReactionFieldSolver` + `compute_cds_energy`):
//! $$\mathbf{g}_A^{\text{solv}} = \nabla_{\mathbf{R}_A} \left( E_{\text{elec}}^{\text{RF}}(\mathbf{R}; \mathbf{P}) + \Delta G_{\text{CDS}}(\mathbf{R}) \right)$$

use calchem_basis::BasisSet;
use calchem_model::{CalcError, Molecule};
use calchem_tensor::Matrix2D; use rayon::prelude::*;

use crate::scrf::{compute_cds_energy, ReactionFieldSolver, SolvationOptions};

/// Continuum solvation energy for a specified total AO density matrix (Hartree),
/// using the exact same `ReactionFieldSolver` and `compute_cds_energy` surface as `scrf.rs`.
pub fn pcm_energy_for_density(
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix2D,
    opts: &SolvationOptions,
) -> Result<f64, CalcError> {
    opts.model.validate_native()?;
    let n = basis.n_ao;
    if density.rows != n || density.cols != n || density.data.len() != n * n {
        return Err(CalcError::InvalidMolecule(
            "Invalid PCM density dimensions".into(),
        ));
    }

    let rf = ReactionFieldSolver::build(mol, basis, opts)?;
    let (e_elec, _v_rf, _q) = rf.reaction_field(density)?;
    let (cav_area_a2, _) = rf.cavity_area_and_coords();
    let (e_cds, _, _) = compute_cds_energy(mol, opts, cav_area_a2);
    Ok(e_elec + e_cds)
}

/// Computes the nuclear gradient of the continuum solvation energy (Eh/Bohr) via central differences.
///
/// Central differences at FIXED AO density on the unified `SolvationOptions` energy surface
/// (supporting C-PCM, COSMO, IEF-PCM, SMD intrinsic radii + parameterized CDS, and Onsager).
/// This is a partial derivative; it excludes density response and is not the gradient of a
/// fully relaxed SCRF energy. Cavity topology is piecewise smooth.
pub fn compute_pcm_gradient_fd(
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix2D,
    opts: &SolvationOptions,
    h_bohr: f64,
) -> Result<Vec<[f64; 3]>, CalcError> {
    opts.model.validate_native()?;
    let n_atoms = mol.atoms.len();
    let mut grad = vec![[0.0, 0.0, 0.0]; n_atoms];

    if !h_bohr.is_finite() || h_bohr <= 0.0 {
        return Err(CalcError::InvalidMolecule(
            "PCM difference step must be finite and positive".into(),
        ));
    }
    let h = h_bohr;

    for i in 0..n_atoms {
        for c in 0..3 {
            let mut mol_plus = mol.clone();
            mol_plus.atoms[i].position_bohr[c] += h;
            let basis_plus = BasisSet::from_name(&basis.name, &mol_plus)?;
            let e_plus = pcm_energy_for_density(&mol_plus, &basis_plus, density, opts)?;

            let mut mol_minus = mol.clone();
            mol_minus.atoms[i].position_bohr[c] -= h;
            let basis_minus = BasisSet::from_name(&basis.name, &mol_minus)?;
            let e_minus = pcm_energy_for_density(&mol_minus, &basis_minus, density, opts)?;

            let g = (e_plus - e_minus) / (2.0 * h);
            grad[i][c] = g;
        }
    }

    Ok(grad)
}

/// Evaluates the analytical nuclear gradient of the PCM/SMD electrostatic boundary interaction
/// and non-electrostatic CDS energy at fixed AO density `P` (Eh/Bohr).
///
/// When evaluated at a converged variational SCRF density (`renormalize_charge == false`),
/// adding this term to the gas-phase analytical gradient evaluated at the solvated wavefunction
/// yields the exact total nuclear gradient of the fully relaxed SCRF free energy surface
/// (verified `< 1e-6 Eh/Bohr` vs central finite differences of reconverged SCRF energies).
pub fn compute_pcm_gradient_analytic(
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix2D,
    opts: &SolvationOptions,
) -> Result<Vec<[f64; 3]>, CalcError> {


    use calchem_model::BOHR_TO_ANGSTROM;


    opts.model.validate_native()?;
    if opts.model == crate::solvent::SolventModel::Onsager || opts.renormalize_charge {
        return compute_pcm_gradient_fd(mol, basis, density, opts, 1e-4);
    }

    let n_ao = basis.n_ao;
    if density.rows != n_ao || density.cols != n_ao || density.data.len() != n_ao * n_ao {
        return Err(CalcError::InvalidMolecule(
            "Invalid PCM density dimensions".into(),
        ));
    }

    let n_atoms = mol.atoms.len();
    let mut grad = vec![[0.0f64; 3]; n_atoms];
    if (opts.solvent.epsilon - 1.0).abs() < 1e-12 {
        return Ok(grad);
    }

    let rf = ReactionFieldSolver::build(mol, basis, opts)?;
    let (_e_elec, _v_rf, q_charges) = rf.reaction_field(density)?;

    let (cavity, potential_engine, f_eps_scale) = match &rf {
        ReactionFieldSolver::Boundary {
            cavity,
            potential_engine,
            f_eps_scale,
            ..
        } => (cavity, potential_engine, *f_eps_scale),
        ReactionFieldSolver::Onsager { .. } => {
            return compute_pcm_gradient_fd(mol, basis, density, opts, 1e-4);
        }
    };

    let v_solute = potential_engine.compute_solute_potential(density);

    // 1. Nuclear-tessera interaction derivative: q^T (d V^nuc / d R_A)
    let nuclei: Vec<([f64; 3], f64)> = mol
        .atoms
        .iter()
        .enumerate()
        .map(|(i, a)| (a.position_bohr, basis.effective_nuclear_charge(mol, i)))
        .collect();
    for (k, t) in cavity.tesserae.iter().enumerate() {
        let qk = q_charges[k];
        if qk.abs() < 1e-18 {
            continue;
        }
        let ak = t.atom_index;
        let s = t.position_bohr;
        for (b, &(r_b, z_b)) in nuclei.iter().enumerate() {
            if b == ak {
                continue;
            }
            let dx = s[0] - r_b[0];
            let dy = s[1] - r_b[1];
            let dz = s[2] - r_b[2];
            let r2 = dx * dx + dy * dy + dz * dz;
            let r = r2.sqrt().max(1e-10);
            let fac = qk * z_b / (r * r * r);
            // d/dR_b (1/|s - R_b|) = +(s - R_b)/|s - R_b|^3; d/dR_ak = -(s - R_b)/|s - R_b|^3
            grad[b][0] += fac * dx;
            grad[b][1] += fac * dy;
            grad[b][2] += fac * dz;
            grad[ak][0] -= fac * dx;
            grad[ak][1] -= fac * dy;
            grad[ak][2] -= fac * dz;
        }
    }

    // 2. Electronic-tessera interaction derivative via Schwarz-screened Hermite contraction
    let el_grad = compute_el_tessera_grad_hermite_multi(mol, basis, cavity, &[(density, &q_charges, 1.0)]); for i in 0..n_atoms { grad[i][0] += el_grad[i][0]; grad[i][1] += el_grad[i][1]; grad[i][2] += el_grad[i][2]; }

    // 3. Boundary operator derivative: 0.5 * V^T (d Q_eff / d R_A) V
    let b_grad = crate::matrix::BoundaryMatrix::boundary_energy_gradient(
        mol,
        cavity,
        opts.model,
        opts.solvent.epsilon,
        f_eps_scale,
        &v_solute,
        &q_charges,
    )?;
    for i in 0..n_atoms {
        grad[i][0] += b_grad[i][0];
        grad[i][1] += b_grad[i][1];
        grad[i][2] += b_grad[i][2];
    }

    // 4. Non-electrostatic CDS derivative
    if opts.model == crate::solvent::SolventModel::Smd {
        let (_, _, cds_grad) = crate::smd::compute_smd_cds_energy_and_gradient(mol, &opts.solvent);
        for i in 0..n_atoms {
            grad[i][0] += cds_grad[i][0];
            grad[i][1] += cds_grad[i][1];
            grad[i][2] += cds_grad[i][2];
        }
    } else if opts.include_cds {
        // Non-SMD CDS: E_cds = (surface_tension_kcal_mol_angstrom2 / HARTREE_TO_KCAL_MOL) * total_area_a2
        let factor = (opts.solvent.surface_tension_kcal_mol_angstrom2()
            / crate::scrf::HARTREE_TO_KCAL_MOL)
            * (BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM);
        for (k, t) in cavity.tesserae.iter().enumerate() {
            cavity.accumulate_switching_log_grad(mol, k, factor * t.area_bohr2, &mut grad);
        }
    }

    Ok(grad)
}

/// Evaluates the analytical nuclear gradient of the purely electronic quadratic continuum
/// solvation form $\frac{1}{2} \mathbf{v}_{\text{el}}[M]^T \mathbf{Q}(\varepsilon) \mathbf{v}_{\text{el}}[M]$
/// at fixed symmetric AO matrix `density` ($M$) and dielectric constant `epsilon_override`
/// (defaulting to `opts.solvent.epsilon` when `None`), excluding nuclear and CDS terms.
///
/// Used by Furche–Ahlrichs LR-PCM/SMD excited-state analytical nuclear gradients for both the
/// relaxed difference density ($P^\Delta$ at $\varepsilon_0$) and the transition density
/// ($R^+$ at $\varepsilon_{\text{resp}}$).
pub fn compute_pcm_electronic_quadratic_gradient(
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix2D,
    opts: &SolvationOptions,
    epsilon_override: Option<f64>,
) -> Result<Vec<[f64; 3]>, CalcError> {




    opts.model.validate_native()?;
    let eff_eps = epsilon_override.unwrap_or(opts.solvent.epsilon);
    let n_atoms = mol.atoms.len();
    let mut grad = vec![[0.0f64; 3]; n_atoms];
    if (eff_eps - 1.0).abs() < 1e-12 {
        return Ok(grad);
    }
    let n_ao = basis.n_ao;
    if density.rows != n_ao || density.cols != n_ao || density.data.len() != n_ao * n_ao {
        return Err(CalcError::InvalidMolecule(
            "Invalid PCM density dimensions".into(),
        ));
    }
    if opts.model == crate::solvent::SolventModel::Onsager || opts.renormalize_charge {
        // Finite-difference fallback for Onsager or non-variational renormalized PCM
        let h = 1e-4;
        let eval_e = |m: &Molecule, b: &BasisSet| -> Result<f64, CalcError> {
            let mut o = opts.clone();
            o.solvent.epsilon = eff_eps;
            o.renormalize_charge = false;
            let rf = ReactionFieldSolver::build(m, b, &o)?;
            match rf {
                ReactionFieldSolver::Boundary {
                    boundary_matrix,
                    potential_engine,
                    f_eps_scale,
                    gauss_factor,
                    ..
                } => {
                    let v_el: Vec<f64> = potential_engine
                        .compute_electronic_potential(density)
                        .into_iter()
                        .map(|v| -v)
                        .collect();
                    let q = boundary_matrix.solve_surface_charges_with_gauss(
                        &v_el,
                        f_eps_scale,
                        gauss_factor,
                        None,
                    )?;
                    Ok(0.5 * q.iter().zip(&v_el).map(|(a, b)| a * b).sum::<f64>())
                }
                ReactionFieldSolver::Onsager {
                    g_factor,
                    dip_x,
                    dip_y,
                    dip_z,
                    ..
                } => {
                    let mut mu = [0.0f64; 3];
                    for idx in 0..(b.n_ao * b.n_ao) {
                        let d = density.data[idx];
                        mu[0] -= d * dip_x.data[idx];
                        mu[1] -= d * dip_y.data[idx];
                        mu[2] -= d * dip_z.data[idx];
                    }
                    Ok(-0.5 * g_factor * (mu[0] * mu[0] + mu[1] * mu[1] + mu[2] * mu[2]))
                }
            }
        };
        for i in 0..n_atoms {
            for c in 0..3 {
                let mut mp = mol.clone();
                mp.atoms[i].position_bohr[c] += h;
                let bp = BasisSet::from_name(&basis.name, &mp)?;
                let ep = eval_e(&mp, &bp)?;
                let mut mm = mol.clone();
                mm.atoms[i].position_bohr[c] -= h;
                let bm = BasisSet::from_name(&basis.name, &mm)?;
                let em = eval_e(&mm, &bm)?;
                grad[i][c] = (ep - em) / (2.0 * h);
            }
        }
        return Ok(grad);
    }

    let mut eff_opts = opts.clone();
    eff_opts.solvent.epsilon = eff_eps;
    eff_opts.renormalize_charge = false;
    let rf = ReactionFieldSolver::build(mol, basis, &eff_opts)?;
    let (cavity, boundary_matrix, potential_engine, f_eps_scale, gauss_factor) = match &rf {
        ReactionFieldSolver::Boundary {
            cavity,
            boundary_matrix,
            potential_engine,
            f_eps_scale,
            gauss_factor,
            ..
        } => (
            cavity,
            boundary_matrix,
            potential_engine,
            *f_eps_scale,
            *gauss_factor,
        ),
        ReactionFieldSolver::Onsager { .. } => unreachable!(),
    };

    // Electronic potential with standard negative electron charge sign: v_el = -Tr(M V_k)
    let v_el: Vec<f64> = potential_engine
        .compute_electronic_potential(density)
        .into_iter()
        .map(|v| -v)
        .collect();
    let q_charges =
        boundary_matrix.solve_surface_charges_with_gauss(&v_el, f_eps_scale, gauss_factor, None)?;

    // 1. Electronic-tessera derivative via Schwarz-screened Hermite contraction
    let el_grad = compute_el_tessera_grad_hermite_multi(mol, basis, cavity, &[(density, &q_charges, 1.0)]); for i in 0..n_atoms { grad[i][0] += el_grad[i][0]; grad[i][1] += el_grad[i][1]; grad[i][2] += el_grad[i][2]; }

    // 2. Boundary operator derivative: 0.5 * V_el^T (d Q_eff / d R_A) V_el
    let b_grad = crate::matrix::BoundaryMatrix::boundary_energy_gradient(
        mol,
        cavity,
        eff_opts.model,
        eff_eps,
        f_eps_scale,
        &v_el,
        &q_charges,
    )?;
    for i in 0..n_atoms {
        grad[i][0] += b_grad[i][0];
        grad[i][1] += b_grad[i][1];
        grad[i][2] += b_grad[i][2];
    }

    Ok(grad)
}

/// Unified continuum solvation nuclear gradient entry point (analytic for C-PCM/COSMO/IEF-PCM/SMD).
pub fn run_pcm_gradient(
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix2D,
    opts: &SolvationOptions,
) -> Result<Vec<[f64; 3]>, CalcError> {
    compute_pcm_gradient_analytic(mol, basis, density, opts)
}

fn hermite_1d_table_grad(la: usize, lb: usize, pa: f64, pb: f64, gamma: f64) -> Vec<f64> {
    let max_t = la + lb;
    let stride_t = max_t + 1;
    let stride_j = lb + 1;
    let mut e = vec![0.0f64; (la + 1) * stride_j * stride_t];
    let inv_2g = 0.5 / gamma;

    e[0] = 1.0;
    for i in 0..la {
        let src_base = i * stride_j * stride_t;
        let dst_base = (i + 1) * stride_j * stride_t;
        for t in 0..=i + 1 {
            let mut val = pa * e[src_base + t];
            if t >= 1 {
                val += inv_2g * e[src_base + (t - 1)];
            }
            if t < i {
                val += ((t + 1) as f64) * e[src_base + (t + 1)];
            }
            e[dst_base + t] = val;
        }
    }

    for i in 0..=la {
        for j in 0..lb {
            let src_base = (i * stride_j + j) * stride_t;
            let dst_base = (i * stride_j + (j + 1)) * stride_t;
            for t in 0..=(i + j + 1) {
                let mut val = pb * e[src_base + t];
                if t >= 1 {
                    val += inv_2g * e[src_base + (t - 1)];
                }
                if t < i + j {
                    val += ((t + 1) as f64) * e[src_base + (t + 1)];
                }
                e[dst_base + t] = val;
            }
        }
    }
    e
}

/// Fused, Schwarz-screened McMurchie-Davidson Hermite electronic-tessera gradient:
/// accumulates `sum_d scale_d * (-sum_k q_d[k] sum_{mu,nu} P_d[mu,nu] dV_{k,mu nu}/dR_A)`
/// across one or more `(density, q_charges, scale)` terms in a single pass.
fn compute_el_tessera_grad_hermite_multi(
    mol: &Molecule,
    basis: &BasisSet,
    cavity: &crate::cavity::MolecularCavity,
    terms: &[(&Matrix2D, &[f64], f64)],
) -> Vec<[f64; 3]> {
    use calchem_int::cosx::{eval_md_r0, hermite_tuv_idx, n_hermite_terms};
    use calchem_int::primitive::GaussianPair;
    use calchem_int::SchwarzScreening;

    use std::f64::consts::PI;

    let n_atoms = mol.atoms.len();
    let n_ao = basis.n_ao;
    let n_tess = cavity.n_tesserae();
    let n_terms = terms.len();
    if n_atoms == 0 || n_ao == 0 || n_tess == 0 || n_terms == 0 {
        return vec![[0.0f64; 3]; n_atoms];
    }

    // Active tesserae with non-negligible weighted charge in any term
    let mut active_k: Vec<usize> = Vec::with_capacity(n_tess);
    for k in 0..n_tess {
        let mut max_wq = 0.0f64;
        for &(_, q, scale) in terms {
            max_wq = max_wq.max((scale * q[k]).abs());
        }
        if max_wq >= 1e-18 {
            active_k.push(k);
        }
    }
    if active_k.is_empty() {
        return vec![[0.0f64; 3]; n_atoms];
    }

    let screening = SchwarzScreening::new(basis, 1e-12);
    let n_shells = basis.shells.len();
    let mut sig_pairs: Vec<(usize, usize)> = Vec::new();
    for ia_sh in 0..n_shells {
        let sh_a = &basis.shells[ia_sh];
        let na = sh_a.components().len();
        for ib_sh in ia_sh..n_shells {
            let bound = screening.bound(ia_sh, ib_sh);
            if bound < 1e-13 {
                continue;
            }
            let sh_b = &basis.shells[ib_sh];
            let nb = sh_b.components().len();
            let mut max_p = 0.0f64;
            for &(p_mat, _, _) in terms {
                for ia in 0..na {
                    let row = &(p_mat.data[(sh_a.ao_offset + ia) * n_ao..]);
                    for ib in 0..nb {
                        max_p = max_p.max(row[sh_b.ao_offset + ib].abs());
                    }
                }
            }
            if bound * max_p >= 1e-14 {
                sig_pairs.push((ia_sh, ib_sh));
            }
        }
    }

    let max_l = basis
        .shells
        .iter()
        .map(|sh| sh.shell_type.angular_momentum() as usize)
        .max()
        .unwrap_or(0);
    let max_m = 2 * max_l + 1;
    let max_herm = n_hermite_terms(max_m);

    sig_pairs
        .par_iter()
        .fold(
            || {
                (
                    vec![[0.0f64; 3]; n_atoms],
                    vec![0.0f64; max_m + 1],
                    vec![0.0f64; max_herm],
                )
            },
            |(mut local_g, _boys_buf, mut r_buf), &(ia_sh, ib_sh)| {
                let sh_a = &basis.shells[ia_sh];
                let sh_b = &basis.shells[ib_sh];
                let comps_a = sh_a.components();
                let comps_b = sh_b.components();
                let la = sh_a.shell_type.angular_momentum() as usize;
                let lb = sh_b.shell_type.angular_momentum() as usize;
                let atom_a = sh_a.atom_index;
                let atom_b = sh_b.atom_index;
                let same_shell = ia_sh == ib_sh;
                let sym = if same_shell { 1.0 } else { 2.0 };
                let l_grad = la + lb + 1;
                let n_herm = n_hermite_terms(l_grad);
                let stride_t = (la + 1) + (lb + 1) + 1;
                let stride_j = (lb + 1) + 1;

                // Pre-allocate 6 * n_terms * n_herm Hermite derivative density buffers
                let mut d_vec = vec![0.0f64; n_terms * 6 * n_herm];

                for (pa_idx, pa) in sh_a.primitives.iter().enumerate() {
                    let alpha = pa.exponent;
                    for (pb_idx, pb) in sh_b.primitives.iter().enumerate() {
                        let beta = pb.exponent;
                        let pair = GaussianPair::new(alpha, sh_a.center, beta, sh_b.center);
                        let prefac = (2.0 * PI / pair.gamma) * pair.kab;
                        if prefac.abs() < 1e-18 {
                            continue;
                        }
                        let ex = hermite_1d_table_grad(
                            la + 1,
                            lb + 1,
                            pair.p[0] - sh_a.center[0],
                            pair.p[0] - sh_b.center[0],
                            pair.gamma,
                        );
                        let ey = hermite_1d_table_grad(
                            la + 1,
                            lb + 1,
                            pair.p[1] - sh_a.center[1],
                            pair.p[1] - sh_b.center[1],
                            pair.gamma,
                        );
                        let ez = hermite_1d_table_grad(
                            la + 1,
                            lb + 1,
                            pair.p[2] - sh_a.center[2],
                            pair.p[2] - sh_b.center[2],
                            pair.gamma,
                        );

                        d_vec.fill(0.0);
                        let mut any_nz = false;
                        for (ia, &ca) in comps_a.iter().enumerate() {
                            let mu = sh_a.ao_offset + ia;
                            let norm_a = sh_a.primitive_norm_for(pa_idx, ca);
                            let [ax, ay, az] = [ca[0] as usize, ca[1] as usize, ca[2] as usize];
                            for (ib, &cb) in comps_b.iter().enumerate() {
                                let nu = sh_b.ao_offset + ib;
                                let norm_b = sh_b.primitive_norm_for(pb_idx, cb);
                                let [bx, by, bz] = [cb[0] as usize, cb[1] as usize, cb[2] as usize];
                                let base_w = -sym * pa.coeff * pb.coeff * norm_a * norm_b * prefac;

                                let mut term_has_p = false;
                                for &(p_mat, _, _) in terms {
                                    if (base_w * p_mat.data[mu * n_ao + nu]).abs() >= 1e-18 {
                                        term_has_p = true;
                                        break;
                                    }
                                }
                                if !term_has_p {
                                    continue;
                                }
                                any_nz = true;

                                let ex_00 = &ex[(ax * stride_j + bx) * stride_t..];
                                let ey_00 = &ey[(ay * stride_j + by) * stride_t..];
                                let ez_00 = &ez[(az * stride_j + bz) * stride_t..];
                                let ex_p0 = &ex[((ax + 1) * stride_j + bx) * stride_t..];
                                let ey_p0 = &ey[((ay + 1) * stride_j + by) * stride_t..];
                                let ez_p0 = &ez[((az + 1) * stride_j + bz) * stride_t..];
                                let ex_0p = &ex[(ax * stride_j + (bx + 1)) * stride_t..];
                                let ey_0p = &ey[(ay * stride_j + (by + 1)) * stride_t..];
                                let ez_0p = &ez[(az * stride_j + (bz + 1)) * stride_t..];

                                let tmax_x = ax + bx + 1;
                                let tmax_y = ay + by + 1;
                                let tmax_z = az + bz + 1;

                                for t in 0..=tmax_x {
                                    let ex_v = if t <= ax + bx { ex_00[t] } else { 0.0 };
                                    let mut dax_t = 2.0 * alpha * ex_p0[t];
                                    if ax > 0 && t <= (ax - 1) + bx {
                                        let ex_m0 = &ex[((ax - 1) * stride_j + bx) * stride_t..];
                                        dax_t -= (ax as f64) * ex_m0[t];
                                    }
                                    let mut dbx_t = 2.0 * beta * ex_0p[t];
                                    if bx > 0 && t <= ax + (bx - 1) {
                                        let ex_0m = &ex[(ax * stride_j + (bx - 1)) * stride_t..];
                                        dbx_t -= (bx as f64) * ex_0m[t];
                                    }

                                    for u in 0..=tmax_y {
                                        let ey_v = if u <= ay + by { ey_00[u] } else { 0.0 };
                                        let mut day_u = 2.0 * alpha * ey_p0[u];
                                        if ay > 0 && u <= (ay - 1) + by {
                                            let ey_m0 = &ey[((ay - 1) * stride_j + by) * stride_t..];
                                            day_u -= (ay as f64) * ey_m0[u];
                                        }
                                        let mut dby_u = 2.0 * beta * ey_0p[u];
                                        if by > 0 && u <= ay + (by - 1) {
                                            let ey_0m = &ey[(ay * stride_j + (by - 1)) * stride_t..];
                                            dby_u -= (by as f64) * ey_0m[u];
                                        }

                                        for v in 0..=tmax_z {
                                            if t + u + v > l_grad {
                                                continue;
                                            }
                                            let ez_v = if v <= az + bz { ez_00[v] } else { 0.0 };
                                            let mut daz_v = 2.0 * alpha * ez_p0[v];
                                            if az > 0 && v <= (az - 1) + bz {
                                                let ez_m0 = &ez[((az - 1) * stride_j + bz) * stride_t..];
                                                daz_v -= (az as f64) * ez_m0[v];
                                            }
                                            let mut dbz_v = 2.0 * beta * ez_0p[v];
                                            if bz > 0 && v <= az + (bz - 1) {
                                                let ez_0m = &ez[(az * stride_j + (bz - 1)) * stride_t..];
                                                dbz_v -= (bz as f64) * ez_0m[v];
                                            }

                                            let hidx = hermite_tuv_idx(t, u, v);
                                            let c_ax = dax_t * ey_v * ez_v;
                                            let c_ay = ex_v * day_u * ez_v;
                                            let c_az = ex_v * ey_v * daz_v;
                                            let c_bx = dbx_t * ey_v * ez_v;
                                            let c_by = ex_v * dby_u * ez_v;
                                            let c_bz = ex_v * ey_v * dbz_v;

                                            for (ti, &(p_mat, _, _)) in terms.iter().enumerate() {
                                                let w = base_w * p_mat.data[mu * n_ao + nu];
                                                if w == 0.0 {
                                                    continue;
                                                }
                                                let base = ti * 6 * n_herm;
                                                d_vec[base + hidx] += w * c_ax;
                                                d_vec[base + n_herm + hidx] += w * c_ay;
                                                d_vec[base + 2 * n_herm + hidx] += w * c_az;
                                                d_vec[base + 3 * n_herm + hidx] += w * c_bx;
                                                d_vec[base + 4 * n_herm + hidx] += w * c_by;
                                                d_vec[base + 5 * n_herm + hidx] += w * c_bz;
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        if !any_nz {
                            continue;
                        }

                        for &k in &active_k {
                            let t_k = &cavity.tesserae[k];
                            let ak = t_k.atom_index;
                            let s_k = t_k.position_bohr;
                            eval_md_r0(
                                l_grad,
                                pair.gamma,
                                1.0, [pair.p[0] - s_k[0], pair.p[1] - s_k[1], pair.p[2] - s_k[2]], None,


                                &mut r_buf[..n_herm],

                            );
                            for (ti, &(_, q_vec, scale)) in terms.iter().enumerate() {
                                let wq = scale * q_vec[k];
                                if wq.abs() < 1e-18 {
                                    continue;
                                }
                                let base = ti * 6 * n_herm;
                                let mut s_ax = 0.0;
                                let mut s_ay = 0.0;
                                let mut s_az = 0.0;
                                let mut s_bx = 0.0;
                                let mut s_by = 0.0;
                                let mut s_bz = 0.0;
                                for h in 0..n_herm {
                                    let rv = r_buf[h];
                                    s_ax += d_vec[base + h] * rv;
                                    s_ay += d_vec[base + n_herm + h] * rv;
                                    s_az += d_vec[base + 2 * n_herm + h] * rv;
                                    s_bx += d_vec[base + 3 * n_herm + h] * rv;
                                    s_by += d_vec[base + 4 * n_herm + h] * rv;
                                    s_bz += d_vec[base + 5 * n_herm + h] * rv;
                                }
                                let fax = wq * s_ax;
                                let fay = wq * s_ay;
                                let faz = wq * s_az;
                                let fbx = wq * s_bx;
                                let fby = wq * s_by;
                                let fbz = wq * s_bz;
                                local_g[atom_a][0] += fax;
                                local_g[atom_a][1] += fay;
                                local_g[atom_a][2] += faz;
                                local_g[atom_b][0] += fbx;
                                local_g[atom_b][1] += fby;
                                local_g[atom_b][2] += fbz;
                                local_g[ak][0] -= fax + fbx;
                                local_g[ak][1] -= fay + fby;
                                local_g[ak][2] -= faz + fbz;
                            }
                        }
                    }
                }
                (local_g, _boys_buf, r_buf)
            },
        )
        .map(|(g, _, _)| g)
        .reduce(
            || vec![[0.0f64; 3]; n_atoms],
            |mut acc, g| {
                for i in 0..n_atoms {
                    acc[i][0] += g[i][0];
                    acc[i][1] += g[i][1];
                    acc[i][2] += g[i][2];
                }
                acc
            },
        )
}

/// Fused analytical LR-PCM / SMD nuclear gradient for excited-state TD-DFT
/// (`g_pcm(P_ex) - g_pcm_quad(P_delta, eps_0) + 4 * g_pcm_quad(R+, eps_resp)`)
/// reusing a prebuilt `ReactionFieldSolver` to avoid redundant cavity/BEM factorizations
/// and evaluating all 3 electronic-tessera derivatives in a single Hermite pass.
pub fn compute_pcm_tddft_gradients_with_solver(
    mol: &Molecule,
    basis: &BasisSet,
    opts: &SolvationOptions,
    rf_gs: Option<&ReactionFieldSolver>,
    p_ex: &Matrix2D,
    p_delta: &Matrix2D,
    r_plus: &Matrix2D,
    eps_resp: Option<f64>,
) -> Result<Vec<[f64; 3]>, CalcError> {
    use calchem_model::BOHR_TO_ANGSTROM;
    opts.model.validate_native()?;
    if opts.model == crate::solvent::SolventModel::Onsager || opts.renormalize_charge {
        let g_ex = compute_pcm_gradient_analytic(mol, basis, p_ex, opts)?;
        let g_pd = compute_pcm_electronic_quadratic_gradient(mol, basis, p_delta, opts, None)?;
        let g_rp = compute_pcm_electronic_quadratic_gradient(mol, basis, r_plus, opts, eps_resp)?;
        let mut g = vec![[0.0f64; 3]; mol.atoms.len()];
        for a in 0..mol.atoms.len() {
            for q in 0..3 {
                g[a][q] = g_ex[a][q] - g_pd[a][q] + 4.0 * g_rp[a][q];
            }
        }
        return Ok(g);
    }

    let n_atoms = mol.atoms.len();
    let mut grad = vec![[0.0f64; 3]; n_atoms];
    if (opts.solvent.epsilon - 1.0).abs() < 1e-12 {
        return Ok(grad);
    }

    let owned_rf_gs = if rf_gs.is_none() { Some(ReactionFieldSolver::build(mol, basis, opts)?) } else { None }; let rf_gs_ref = rf_gs.or(owned_rf_gs.as_ref()).unwrap(); let (cavity, bm_0, pot_engine, f_eps_0, gauss_0) = match rf_gs_ref {
        ReactionFieldSolver::Boundary {
            cavity,
            boundary_matrix,
            potential_engine,
            f_eps_scale,
            gauss_factor,
            ..
        } => (cavity, boundary_matrix, potential_engine, *f_eps_scale, *gauss_factor),
        ReactionFieldSolver::Onsager { .. } => unreachable!(),
    };

    // 1. P_ex total solute potential + charges
    let v_sol_ex = pot_engine.compute_solute_potential(p_ex);
    let q_ex = bm_0.solve_surface_charges_with_gauss(&v_sol_ex, f_eps_0, gauss_0, None)?;

    // Nuclear-tessera interaction derivative for P_ex
    let nuclei: Vec<([f64; 3], f64)> = mol
        .atoms
        .iter()
        .enumerate()
        .map(|(i, a)| (a.position_bohr, basis.effective_nuclear_charge(mol, i)))
        .collect();
    for (k, t) in cavity.tesserae.iter().enumerate() {
        let qk = q_ex[k];
        if qk.abs() < 1e-18 {
            continue;
        }
        let ak = t.atom_index;
        let s = t.position_bohr;
        for (b, &(r_b, z_b)) in nuclei.iter().enumerate() {
            if b == ak {
                continue;
            }
            let dx = s[0] - r_b[0];
            let dy = s[1] - r_b[1];
            let dz = s[2] - r_b[2];
            let r2 = dx * dx + dy * dy + dz * dz;
            let r = r2.sqrt().max(1e-10);
            let fac = qk * z_b / (r * r * r);
            grad[b][0] += fac * dx;
            grad[b][1] += fac * dy;
            grad[b][2] += fac * dz;
            grad[ak][0] -= fac * dx;
            grad[ak][1] -= fac * dy;
            grad[ak][2] -= fac * dz;
        }
    }

    // 2. P_delta electronic potential + charges (at eps_0)
    let v_el_pd: Vec<f64> = pot_engine
        .compute_electronic_potential(p_delta)
        .into_iter()
        .map(|v| -v)
        .collect();
    let q_pd = bm_0.solve_surface_charges_with_gauss(&v_el_pd, f_eps_0, gauss_0, None)?;

    // 3. R+ electronic potential + charges (at eps_resp)
    let eff_eps_resp = eps_resp.unwrap_or(opts.solvent.epsilon);
    let has_resp = (eff_eps_resp - 1.0).abs() >= 1e-12;
    #[allow(unused_assignments)] let mut owned_bm_resp = None;
    let (bm_resp, f_eps_resp, gauss_resp) = if !has_resp {
        (bm_0, 0.0, 0.0)
    } else if (eff_eps_resp - opts.solvent.epsilon).abs() < 1e-12 {
        (bm_0, f_eps_0, gauss_0)
    } else {
        let g_r = opts.model.dielectric_factor(eff_eps_resp);
        let f_r = match opts.model {
            crate::solvent::SolventModel::IefPcm | crate::solvent::SolventModel::Smd => 1.0,
            _ => g_r,
        };
        let bm_r = match opts.model {
            crate::solvent::SolventModel::IefPcm | crate::solvent::SolventModel::Smd => {
                owned_bm_resp = Some(crate::matrix::BoundaryMatrix::build_for_model(
                    cavity,
                    opts.model,
                    eff_eps_resp,
                )?);
                owned_bm_resp.as_ref().unwrap()
            }
            _ => bm_0,
        };
        (bm_r, f_r, g_r)
    };

    let (v_el_rp, q_rp) = if has_resp {
        let v: Vec<f64> = pot_engine
            .compute_electronic_potential(r_plus)
            .into_iter()
            .map(|v| -v)
            .collect();
        let q = bm_resp.solve_surface_charges_with_gauss(&v, f_eps_resp, gauss_resp, None)?;
        (v, q)
    } else {
        (vec![0.0; cavity.n_tesserae()], vec![0.0; cavity.n_tesserae()])
    };

    // 4. Fused electronic-tessera gradient across P_ex (+1), P_delta (-1), R+ (+4)
    let el_grad = if has_resp {
        compute_el_tessera_grad_hermite_multi(
            mol,
            basis,
            cavity,
            &[(p_ex, &q_ex, 1.0), (p_delta, &q_pd, -1.0), (r_plus, &q_rp, 4.0)],
        )
    } else {
        compute_el_tessera_grad_hermite_multi(
            mol,
            basis,
            cavity,
            &[(p_ex, &q_ex, 1.0), (p_delta, &q_pd, -1.0)],
        )
    };
    for i in 0..n_atoms {
        for q in 0..3 {
            grad[i][q] += el_grad[i][q];
        }
    }

    // 5. Boundary operator derivatives
    let b_ex = crate::matrix::BoundaryMatrix::boundary_energy_gradient(
        mol, cavity, opts.model, opts.solvent.epsilon, f_eps_0, &v_sol_ex, &q_ex,
    )?;
    let b_pd = crate::matrix::BoundaryMatrix::boundary_energy_gradient(
        mol, cavity, opts.model, opts.solvent.epsilon, f_eps_0, &v_el_pd, &q_pd,
    )?;
    for i in 0..n_atoms {
        for q in 0..3 {
            grad[i][q] += b_ex[i][q] - b_pd[i][q];
        }
    }
    if has_resp {
        let b_rp = crate::matrix::BoundaryMatrix::boundary_energy_gradient(
            mol, cavity, opts.model, eff_eps_resp, f_eps_resp, &v_el_rp, &q_rp,
        )?;
        for i in 0..n_atoms {
            for q in 0..3 {
                grad[i][q] += 4.0 * b_rp[i][q];
            }
        }
    }

    // 6. Non-electrostatic CDS derivative (from P_ex ground/excited state cavity)
    if opts.model == crate::solvent::SolventModel::Smd {
        let (_, _, cds_grad) = crate::smd::compute_smd_cds_energy_and_gradient(mol, &opts.solvent);
        for i in 0..n_atoms {
            for q in 0..3 {
                grad[i][q] += cds_grad[i][q];
            }
        }
    } else if opts.include_cds {
        let factor = (opts.solvent.surface_tension_kcal_mol_angstrom2()
            / crate::scrf::HARTREE_TO_KCAL_MOL)
            * (BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM);
        for (k, t) in cavity.tesserae.iter().enumerate() {
            cavity.accumulate_switching_log_grad(mol, k, factor * t.area_bohr2, &mut grad);
        }
    }

    Ok(grad)
}
