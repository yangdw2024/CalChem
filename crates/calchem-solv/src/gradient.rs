//! Analytical and numerical nuclear gradients for Continuum Solvation (C-PCM / COSMO / IEF-PCM / SMD / Onsager).
//!
//! Evaluates the fixed-AO-density partial finite-difference nuclear gradient on the exact same
//! reaction-field and CDS energy surface as `scrf.rs` (`ReactionFieldSolver` + `compute_cds_energy`):
//! $$\mathbf{g}_A^{\text{solv}} = \nabla_{\mathbf{R}_A} \left( E_{\text{elec}}^{\text{RF}}(\mathbf{R}; \mathbf{P}) + \Delta G_{\text{CDS}}(\mathbf{R}) \right)$$

use calchem_basis::BasisSet;
use calchem_model::{CalcError, Molecule};
use calchem_tensor::Matrix2D;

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
    use calchem_int::boys::boys_batch;
    use calchem_int::primitive::{nuclear_vrr, GaussianPair};
    use calchem_model::BOHR_TO_ANGSTROM;
    use rayon::prelude::*;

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

    // 2. Electronic-tessera interaction derivative: -sum_k q_k sum_{mu,nu} P_{mu,nu} dV_{k,mu nu}/dR_A
    let max_l = basis
        .shells
        .iter()
        .map(|sh| sh.shell_type.angular_momentum() as usize)
        .max()
        .unwrap_or(0);
    let max_m = 2 * max_l + 1;
    let p_data = &density.data;

    let el_grad = (0..cavity.n_tesserae())
        .into_par_iter()
        .fold(
            || (vec![[0.0f64; 3]; n_atoms], vec![0.0f64; max_m + 1]),
            |(mut local_g, mut boys_buf), k| {
                let qk = q_charges[k];
                if qk.abs() < 1e-18 {
                    return (local_g, boys_buf);
                }
                let t = &cavity.tesserae[k];
                let ak = t.atom_index;
                let s_k = t.position_bohr;

                for (ia_sh, sh_a) in basis.shells.iter().enumerate() {
                    let comps_a = sh_a.components();
                    let l_a = sh_a.shell_type.angular_momentum() as usize;
                    let atom_a = sh_a.atom_index;

                    for sh_b in basis.shells.iter().skip(ia_sh) {
                        let comps_b = sh_b.components();
                        let l_b = sh_b.shell_type.angular_momentum() as usize;
                        let atom_b = sh_b.atom_index;
                        let same_shell = std::ptr::eq(sh_a, sh_b);
                        let sym = if same_shell { 1.0 } else { 2.0 };
                        let sh_max_m = l_a + l_b + 1;

                        for (pa_idx, pa) in sh_a.primitives.iter().enumerate() {
                            let alpha = pa.exponent;
                            for (pb_idx, pb) in sh_b.primitives.iter().enumerate() {
                                let beta = pb.exponent;
                                let pair = GaussianPair::new(alpha, sh_a.center, beta, sh_b.center);
                                let pc2 = (pair.p[0] - s_k[0]).powi(2)
                                    + (pair.p[1] - s_k[1]).powi(2)
                                    + (pair.p[2] - s_k[2]).powi(2);
                                boys_batch(sh_max_m, pair.gamma * pc2, &mut boys_buf);

                                for (ia, &ca) in comps_a.iter().enumerate() {
                                    let mu = sh_a.ao_offset + ia;
                                    let norm_a = sh_a.primitive_norm_for(pa_idx, ca);
                                    for (ib, &cb) in comps_b.iter().enumerate() {
                                        let nu = sh_b.ao_offset + ib;
                                        let p_mn = p_data[mu * n_ao + nu];
                                        if p_mn.abs() < 1e-16 {
                                            continue;
                                        }
                                        let norm_b = sh_b.primitive_norm_for(pb_idx, cb);
                                        let w = -qk * sym * p_mn * pa.coeff * pb.coeff * norm_a * norm_b;

                                        for q in 0..3 {
                                            let mut ca_p = ca;
                                            ca_p[q] += 1;
                                            let mut dv_da =
                                                2.0 * alpha * nuclear_vrr(ca_p, cb, 0, &pair, s_k, &boys_buf);
                                            if ca[q] > 0 {
                                                let mut ca_m = ca;
                                                ca_m[q] -= 1;
                                                dv_da -= (ca[q] as f64)
                                                    * nuclear_vrr(ca_m, cb, 0, &pair, s_k, &boys_buf);
                                            }

                                            let mut cb_p = cb;
                                            cb_p[q] += 1;
                                            let mut dv_db =
                                                2.0 * beta * nuclear_vrr(ca, cb_p, 0, &pair, s_k, &boys_buf);
                                            if cb[q] > 0 {
                                                let mut cb_m = cb;
                                                cb_m[q] -= 1;
                                                dv_db -= (cb[q] as f64)
                                                    * nuclear_vrr(ca, cb_m, 0, &pair, s_k, &boys_buf);
                                            }

                                            let fa = w * dv_da;
                                            let fb = w * dv_db;
                                            local_g[atom_a][q] += fa;
                                            local_g[atom_b][q] += fb;
                                            local_g[ak][q] -= fa + fb;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                (local_g, boys_buf)
            },
        )
        .map(|(g, _)| g)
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
        );

    for i in 0..n_atoms {
        grad[i][0] += el_grad[i][0];
        grad[i][1] += el_grad[i][1];
        grad[i][2] += el_grad[i][2];
    }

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
    use calchem_int::boys::boys_batch;
    use calchem_int::primitive::{nuclear_vrr, GaussianPair};
    use rayon::prelude::*;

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

    // 1. Electronic-tessera derivative: -sum_k q_k sum_{mu,nu} M_{mu,nu} dV_{k,mu nu}/dR_A
    let max_l = basis
        .shells
        .iter()
        .map(|sh| sh.shell_type.angular_momentum() as usize)
        .max()
        .unwrap_or(0);
    let max_m = 2 * max_l + 1;
    let p_data = &density.data;

    let el_grad = (0..cavity.n_tesserae())
        .into_par_iter()
        .fold(
            || (vec![[0.0f64; 3]; n_atoms], vec![0.0f64; max_m + 1]),
            |(mut local_g, mut boys_buf), k| {
                let qk = q_charges[k];
                if qk.abs() < 1e-18 {
                    return (local_g, boys_buf);
                }
                let t = &cavity.tesserae[k];
                let ak = t.atom_index;
                let s_k = t.position_bohr;

                for (ia_sh, sh_a) in basis.shells.iter().enumerate() {
                    let comps_a = sh_a.components();
                    let l_a = sh_a.shell_type.angular_momentum() as usize;
                    let atom_a = sh_a.atom_index;

                    for sh_b in basis.shells.iter().skip(ia_sh) {
                        let comps_b = sh_b.components();
                        let l_b = sh_b.shell_type.angular_momentum() as usize;
                        let atom_b = sh_b.atom_index;
                        let same_shell = std::ptr::eq(sh_a, sh_b);
                        let sym = if same_shell { 1.0 } else { 2.0 };
                        let sh_max_m = l_a + l_b + 1;

                        for (pa_idx, pa) in sh_a.primitives.iter().enumerate() {
                            let alpha = pa.exponent;
                            for (pb_idx, pb) in sh_b.primitives.iter().enumerate() {
                                let beta = pb.exponent;
                                let pair = GaussianPair::new(alpha, sh_a.center, beta, sh_b.center);
                                let pc2 = (pair.p[0] - s_k[0]).powi(2)
                                    + (pair.p[1] - s_k[1]).powi(2)
                                    + (pair.p[2] - s_k[2]).powi(2);
                                boys_batch(sh_max_m, pair.gamma * pc2, &mut boys_buf);

                                for (ia, &ca) in comps_a.iter().enumerate() {
                                    let mu = sh_a.ao_offset + ia;
                                    let norm_a = sh_a.primitive_norm_for(pa_idx, ca);
                                    for (ib, &cb) in comps_b.iter().enumerate() {
                                        let nu = sh_b.ao_offset + ib;
                                        let p_mn = p_data[mu * n_ao + nu];
                                        if p_mn.abs() < 1e-16 {
                                            continue;
                                        }
                                        let norm_b = sh_b.primitive_norm_for(pb_idx, cb);
                                        let w = -qk * sym * p_mn * pa.coeff * pb.coeff * norm_a * norm_b;

                                        for q in 0..3 {
                                            let mut ca_p = ca;
                                            ca_p[q] += 1;
                                            let mut dv_da =
                                                2.0 * alpha * nuclear_vrr(ca_p, cb, 0, &pair, s_k, &boys_buf);
                                            if ca[q] > 0 {
                                                let mut ca_m = ca;
                                                ca_m[q] -= 1;
                                                dv_da -= (ca[q] as f64)
                                                    * nuclear_vrr(ca_m, cb, 0, &pair, s_k, &boys_buf);
                                            }

                                            let mut cb_p = cb;
                                            cb_p[q] += 1;
                                            let mut dv_db =
                                                2.0 * beta * nuclear_vrr(ca, cb_p, 0, &pair, s_k, &boys_buf);
                                            if cb[q] > 0 {
                                                let mut cb_m = cb;
                                                cb_m[q] -= 1;
                                                dv_db -= (cb[q] as f64)
                                                    * nuclear_vrr(ca, cb_m, 0, &pair, s_k, &boys_buf);
                                            }

                                            let fa = w * dv_da;
                                            let fb = w * dv_db;
                                            local_g[atom_a][q] += fa;
                                            local_g[atom_b][q] += fb;
                                            local_g[ak][q] -= fa + fb;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                (local_g, boys_buf)
            },
        )
        .map(|(g, _)| g)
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
        );

    for i in 0..n_atoms {
        grad[i][0] += el_grad[i][0];
        grad[i][1] += el_grad[i][1];
        grad[i][2] += el_grad[i][2];
    }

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
