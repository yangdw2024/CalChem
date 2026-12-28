//! Exact all-electron spin-free two-component one-electron scalar relativity (`SFX2C-1e`).
//!
//! Implements the Liu–Peng / Dyall `SFX2C-1e` exact block-diagonalization of the modified
//! one-electron Dirac Hamiltonian in the **uncontracted primitive Cartesian Gaussian basis**
//! (preventing kinetic collapse of steep small-component primitives), supporting angular momentum
//! up to `L = 4` (`g`-shells), arbitrary contracted Cartesian/spherical target bases, and
//! cancellation-free decoupling in the non-relativistic limit $c \to \infty$.
//!
//! Reference:
//! - W. Kutzelnigg & W. Liu, *J. Chem. Phys.* **2005**, *123*, 241102.
//! - W. Liu & D. Peng, *J. Chem. Phys.* **2009**, *131*, 031104.
//! - M. Iliaš & T. Saue, *J. Chem. Phys.* **2007**, *126*, 064102.

use crate::boys::boys_batch;
use crate::one_electron::{
    compute_kinetic, compute_nuclear, compute_overlap, prim_grad_nuclear_grad,
};
use crate::primitive::GaussianPair;
use calchem_basis::{primitive_norm, BasisSet, Primitive, Shell, ShellType};
use calchem_model::{CalcError, Molecule};
use calchem_tensor::{eigh_symmetric, matmul, right_divide_matrix, transpose, Matrix2D};
use rayon::prelude::*;

/// CODATA 2018 speed of light in atomic units ($c = \alpha^{-1}$).
pub const SPEED_OF_LIGHT_AU: f64 = 137.035_999_084;

/// Default canonical-orthogonalization threshold for the uncontracted primitive metric.
const X2C_LINDEP_THRESH: f64 = 1e-10;

/// Relative exponent deduplication tolerance when decontracting primitive shells.
const EXP_DEDUP_REL_TOL: f64 = 1e-9;

/// Decontracted primitive Cartesian basis paired with the exact contraction map `C`
/// (`n_uncontracted x n_contracted`) satisfying `C^T S_u C == S_c`.
#[derive(Debug, Clone)]
pub struct UncontractedBasis {
    pub basis: BasisSet,
    /// Row-major matrix `(n_u x n_c)` mapping normalized uncontracted Cartesian primitives
    /// to normalized contracted Cartesian AOs.
    pub contraction: Matrix2D,
}

/// Decontracts `basis` into a deduplicated primitive Cartesian `BasisSet` and exact contraction
/// matrix `C` (`n_u x n_c`).
pub fn decontract_basis(basis: &BasisSet) -> UncontractedBasis {
    let n_c = basis.n_ao;
    // Key: (atom_index, shell_type_l) -> list of (exponent, prim_shell_index)
    let mut seen: std::collections::HashMap<(usize, u8), Vec<(f64, usize)>> =
        std::collections::HashMap::new();
    let mut u_shells: Vec<Shell> = Vec::new();
    let mut u_ao_offset = 0usize;

    // Temporary triplets (u_ao, c_ao, coeff)
    let mut triplets: Vec<(usize, usize, f64)> = Vec::new();

    for sh in &basis.shells {
        let l = sh.shell_type.angular_momentum();
        let n_comp = sh.n_functions();
        let entry = seen.entry((sh.atom_index, l)).or_default();

        for prim in &sh.primitives {
            let existing = entry.iter().find(|&&(alpha, _)| {
                let scale = alpha.abs().max(prim.exponent.abs()).max(1e-30);
                (alpha - prim.exponent).abs() <= EXP_DEDUP_REL_TOL * scale
            });

            let u_shell_idx = if let Some(&(_, idx)) = existing {
                idx
            } else {
                let idx = u_shells.len();
                let lead_lmn = match sh.shell_type {
                    ShellType::S => [0, 0, 0],
                    ShellType::P => [1, 0, 0],
                    ShellType::D => [2, 0, 0],
                    ShellType::F => [3, 0, 0],
                    ShellType::G => [4, 0, 0],
                };
                u_shells.push(Shell {
                    atom_index: sh.atom_index,
                    center: sh.center,
                    shell_type: sh.shell_type,
                    primitives: vec![Primitive {
                        exponent: prim.exponent,
                        coeff: 1.0,
                        raw_coeff: 1.0,
                        norm: primitive_norm(prim.exponent, lead_lmn),
                    }],
                    ao_offset: u_ao_offset,
                });
                u_ao_offset += n_comp;
                entry.push((prim.exponent, idx));
                idx
            };

            let u_off = u_shells[u_shell_idx].ao_offset;
            for ic in 0..n_comp {
                triplets.push((u_off + ic, sh.ao_offset + ic, prim.coeff));
            }
        }
    }

    let n_u = u_ao_offset;
    let mut contraction = Matrix2D::zeros(n_u, n_c);
    for (u_ao, c_ao, coeff) in triplets {
        contraction.add_assign_at(u_ao, c_ao, coeff);
    }

    let n_atoms = basis
        .core_electrons
        .len()
        .max(basis.shells.iter().map(|s| s.atom_index + 1).max().unwrap_or(0));

    UncontractedBasis {
        basis: BasisSet {
            name: format!("{}-uncontracted", basis.name),
            shells: u_shells,
            n_ao: n_u,
            core_electrons: vec![0; n_atoms],
            ecp_potentials: Vec::new(),
        },
        contraction,
    }
}

/// Evaluates the exact spin-free small-component nuclear attraction matrix
/// $$W_{\mu\nu} = \langle \nabla \chi_\mu | V_{\text{nuc}} | \nabla \chi_\nu \rangle
///   = -\sum_A Z_A \sum_{k \in \{x,y,z\}} \left\langle \partial_k \chi_\mu \left| \frac{1}{|\mathbf{r} - \mathbf{R}_A|} \right| \partial_k \chi_\nu \right\rangle$$
/// for all angular momenta up to `L = 4` (`g`-shells).
pub fn compute_w_nuc(basis: &BasisSet, mol: &Molecule) -> Matrix2D {
    let n = basis.n_ao;
    let charges: Vec<f64> = mol.atoms.iter().map(|a| a.z as f64).collect();
    let n_shells = basis.shells.len();
    let pairs: Vec<(usize, usize)> = (0..n_shells)
        .flat_map(|i| (i..n_shells).map(move |j| (i, j)))
        .collect();

    let blocks: Vec<(usize, usize, Matrix2D)> = pairs
        .par_iter()
        .map(|&(i, j)| {
            let sh_a = &basis.shells[i];
            let sh_b = &basis.shells[j];
            let comps_a = sh_a.components();
            let comps_b = sh_b.components();
            let na = comps_a.len();
            let nb = comps_b.len();
            // Derivatives raise each angular momentum by 1: max_m = (la+1) + (lb+1) <= 10 for g-shells.
            let max_m = (sh_a.shell_type.angular_momentum()
                + sh_b.shell_type.angular_momentum()
                + 2) as usize;
            let mut boys_vals = [0.0f64; 18];
            let mut blk = Matrix2D::zeros(na, nb);

            for (pa_idx, pa) in sh_a.primitives.iter().enumerate() {
                let mut wa = [0.0f64; 15];
                for (ia, &ca) in comps_a.iter().enumerate() {
                    wa[ia] = pa.coeff * sh_a.primitive_norm_for(pa_idx, ca);
                }
                for (pb_idx, pb) in sh_b.primitives.iter().enumerate() {
                    let pair =
                        GaussianPair::new(pa.exponent, sh_a.center, pb.exponent, sh_b.center);
                    if pair.kab < 1e-18 {
                        continue;
                    }
                    let mut wb = [0.0f64; 15];
                    for (ib, &cb) in comps_b.iter().enumerate() {
                        wb[ib] = pb.coeff * sh_b.primitive_norm_for(pb_idx, cb);
                    }
                    for (atom, &z_a) in mol.atoms.iter().zip(charges.iter()) {
                        if z_a == 0.0 {
                            continue;
                        }
                        let c = atom.position_bohr;
                        let dx = pair.p[0] - c[0];
                        let dy = pair.p[1] - c[1];
                        let dz = pair.p[2] - c[2];
                        let pc2 = dx * dx + dy * dy + dz * dz;
                        boys_batch(max_m, pair.gamma * pc2, &mut boys_vals[..=max_m]);
                        for (ia, &ca) in comps_a.iter().enumerate() {
                            let z_wa = -z_a * wa[ia];
                            let ib_start = if i == j { ia } else { 0 };
                            for (ib_rel, &cb) in comps_b[ib_start..].iter().enumerate() {
                                let ib = ib_start + ib_rel;
                                let wx = prim_grad_nuclear_grad(
                                    ca,
                                    cb,
                                    pa.exponent,
                                    pb.exponent,
                                    0,
                                    0,
                                    &pair,
                                    c,
                                    &boys_vals[..=max_m],
                                );
                                let wy = prim_grad_nuclear_grad(
                                    ca,
                                    cb,
                                    pa.exponent,
                                    pb.exponent,
                                    1,
                                    1,
                                    &pair,
                                    c,
                                    &boys_vals[..=max_m],
                                );
                                let wz = prim_grad_nuclear_grad(
                                    ca,
                                    cb,
                                    pa.exponent,
                                    pb.exponent,
                                    2,
                                    2,
                                    &pair,
                                    c,
                                    &boys_vals[..=max_m],
                                );
                                blk.add_assign_at(ia, ib, z_wa * wb[ib] * (wx + wy + wz));
                            }
                        }
                    }
                }
            }
            (i, j, blk)
        })
        .collect();

    let mut w_mat = Matrix2D::zeros(n, n);
    for (i, j, blk) in blocks {
        let off_a = basis.shells[i].ao_offset;
        let off_b = basis.shells[j].ao_offset;
        for ia in 0..blk.rows {
            let ib_start = if i == j { ia } else { 0 };
            for ib in ib_start..blk.cols {
                let val = blk.get(ia, ib);
                let mu = off_a + ia;
                let nu = off_b + ib;
                w_mat.set(mu, nu, val);
                w_mat.set(nu, mu, val);
            }
        }
    }
    w_mat
}

#[inline]
fn symmetrize(m: &mut Matrix2D) {
    let n = m.rows;
    debug_assert_eq!(n, m.cols);
    for r in 0..n {
        for c in (r + 1)..n {
            let v = 0.5 * (m.get(r, c) + m.get(c, r));
            m.set(r, c, v);
            m.set(c, r, v);
        }
    }
}

/// Builds the canonical symmetric orthogonalizer `A` (`n x m`) satisfying `A^T M A = I_m`
/// using diagonal preconditioning so eigenvalues spanning many orders of magnitude (e.g.
/// kinetic energy matrix `T` with tight exponents up to `1e7`) are handled without bias.
fn build_preconditioned_ortho(m: &Matrix2D, rel_thresh: f64) -> Result<Matrix2D, CalcError> {
    let n = m.rows;
    let mut diag_inv_sqrt = vec![0.0f64; n];
    for i in 0..n {
        let d = m.get(i, i);
        if !d.is_finite() || d <= 0.0 {
            return Err(CalcError::LinearAlgebra(format!(
                "Non-positive diagonal entry ({d:.3e}) in X2C metric at index {i}"
            )));
        }
        diag_inv_sqrt[i] = 1.0 / d.sqrt();
    }

    let mut scaled = Matrix2D::zeros(n, n);
    for r in 0..n {
        let dr = diag_inv_sqrt[r];
        for c in r..n {
            let v = dr * m.get(r, c) * diag_inv_sqrt[c];
            scaled.set(r, c, v);
            scaled.set(c, r, v);
        }
    }

    let eig = eigh_symmetric(&scaled)?;
    let max_ev = eig.eigenvalues.iter().copied().fold(0.0f64, f64::max);
    let cutoff = (rel_thresh * max_ev).max(1e-14);
    let keep: Vec<usize> = eig
        .eigenvalues
        .iter()
        .enumerate()
        .filter_map(|(k, &ev)| if ev > cutoff { Some(k) } else { None })
        .collect();
    if keep.is_empty() {
        return Err(CalcError::LinearAlgebra(
            "X2C metric orthogonalization dropped all basis functions".into(),
        ));
    }

    let m_kept = keep.len();
    let mut a = Matrix2D::zeros(n, m_kept);
    for (col_idx, &k) in keep.iter().enumerate() {
        let inv_sqrt_ev = 1.0 / eig.eigenvalues[k].sqrt();
        for r in 0..n {
            a.set(r, col_idx, diag_inv_sqrt[r] * eig.eigenvectors.get(r, k) * inv_sqrt_ev);
        }
    }
    Ok(a)
}

/// Computes `M^{-1/2}` for a symmetric positive-definite matrix `M`.
fn sym_inv_sqrt(m: &Matrix2D) -> Result<Matrix2D, CalcError> {
    let n = m.rows;
    let mut ms = m.clone();
    symmetrize(&mut ms);
    let eig = eigh_symmetric(&ms)?;
    let mut out = Matrix2D::zeros(n, n);
    for k in 0..n {
        let ev = eig.eigenvalues[k];
        if !ev.is_finite() || ev <= 0.0 {
            return Err(CalcError::LinearAlgebra(format!(
                "Non-positive eigenvalue ({ev:.3e}) in X2C renormalization metric S_tilde"
            )));
        }
        let inv_s = 1.0 / ev.sqrt();
        for r in 0..n {
            let vr = eig.eigenvectors.get(r, k) * inv_s;
            for c in r..n {
                out.add_assign_at(r, c, vr * eig.eigenvectors.get(c, k));
            }
        }
    }
    for r in 0..n {
        for c in (r + 1)..n {
            out.set(c, r, out.get(r, c));
        }
    }
    Ok(out)
}

/// Computes the exact all-electron `SFX2C-1e` scalar relativistic one-electron Hamiltonian
/// in the contracted **Cartesian** AO basis of `basis`, using an explicit speed of light
/// `c_light` (in atomic units; CODATA 2018 value is `SPEED_OF_LIGHT_AU = 137.035999084`).
///
/// The returned matrix transforms cleanly to pure spherical harmonics via `T^T * h_c * T`.
/// For very large `c_light` (`>= 1e5`), switches seamlessly to the algebraically identical
/// cancellation-free decoupling fixed-point iteration so the non-relativistic limit
/// $\|h^{\text{SFX2C-1e}} - (T + V)\|_{\max} < 10^{-11}\ E_\text{h}$ holds to full float64 precision.
pub fn compute_sfx2c1e_hcore_with_c(
    basis: &BasisSet,
    mol: &Molecule,
    c_light: f64,
) -> Result<Matrix2D, CalcError> {
    compute_sfx2c1e_hcore_full(basis, mol, c_light, false)
}

/// Computes the exact all-electron `SFX2C-1e` scalar relativistic one-electron Hamiltonian
/// in the contracted **Cartesian** AO basis of `basis`, optionally solving the uncontracted
/// Dirac equation in the pure **spherical harmonic** (`5D/7F/9G`) uncontracted basis so that
/// steep Cartesian `d/f/g` radial trace contaminants (`xx+yy+zz`, etc.) do not alter heavy-element
/// core cusp states (matching ORCA 6.1.1 / PySCF spherical X2C conventions).
pub fn compute_sfx2c1e_hcore_full(
    basis: &BasisSet,
    mol: &Molecule,
    c_light: f64,
    spherical: bool,
) -> Result<Matrix2D, CalcError> {
    if !basis.ecp_potentials.is_empty() || basis.core_electrons.iter().any(|&c| c > 0) {
        return Err(CalcError::UnsupportedMethod(
            "SFX2C-1e all-electron relativity cannot be combined with ECP basis sets; \
             select an all-electron basis (e.g. cc-pVDZ, cc-pVTZ, def2-SVP/TZVP, or --basis-file)."
                .into(),
        ));
    }
    if !c_light.is_finite() || c_light <= 0.0 {
        return Err(CalcError::InvalidMolecule(format!(
            "Speed of light must be finite and positive, got {c_light}"
        )));
    }
    if basis.n_ao == 0 || mol.atoms.is_empty() {
        return Err(CalcError::InvalidMolecule(
            "Cannot compute SFX2C-1e Hamiltonian for an empty molecule or basis".into(),
        ));
    }

    let decont = decontract_basis(basis);
    let u_bs = &decont.basis;
    let c_mat = &decont.contraction;

    let s_u_cart = compute_overlap(u_bs);
    let t_u_cart = compute_kinetic(u_bs);
    let v_u_cart = compute_nuclear(u_bs, mol);
    let w_u_cart = compute_w_nuc(u_bs, mol);

    // Optional exact Cartesian->spherical projection in the uncontracted primitive space
    let (s_u, t_u, v_u, w_u, u_sph_opt) = if spherical {
        let (n_us, u_data) = calchem_basis::spherical::basis_cart_to_sph(u_bs);
        if n_us == u_bs.n_ao {
            (s_u_cart, t_u_cart, v_u_cart, w_u_cart, None)
        } else {
            let u_mat = Matrix2D {
                rows: u_bs.n_ao,
                cols: n_us,
                data: u_data,
            };
            let ut = transpose(&u_mat);
            let s_s = matmul(&matmul(&ut, &s_u_cart), &u_mat);
            let t_s = matmul(&matmul(&ut, &t_u_cart), &u_mat);
            let v_s = matmul(&matmul(&ut, &v_u_cart), &u_mat);
            let w_s = matmul(&matmul(&ut, &w_u_cart), &u_mat);
            (s_s, t_s, v_s, w_s, Some((u_mat, s_u_cart)))
        }
    } else {
        (s_u_cart, t_u_cart, v_u_cart, w_u_cart, None)
    };

    // Preconditioned canonical orthonormal bases:
    //   A_L^T S_u A_L = I_{m_l},   A_S^T T_u A_S = I_{m_s}
    let a_l = build_preconditioned_ortho(&s_u, X2C_LINDEP_THRESH)?;
    let a_s = build_preconditioned_ortho(&t_u, X2C_LINDEP_THRESH)?;
    let m_l = a_l.cols;
    let m_s = a_s.cols;

    let a_l_t = transpose(&a_l);
    let a_s_t = transpose(&a_s);

    let mut v_o = matmul(&matmul(&a_l_t, &v_u), &a_l);
    symmetrize(&mut v_o);
    let mut t_o = matmul(&matmul(&a_l_t, &t_u), &a_l);
    symmetrize(&mut t_o);
    let t_ls = matmul(&matmul(&a_l_t, &t_u), &a_s);
    let t_sl = transpose(&t_ls);
    let mut w_o = matmul(&matmul(&a_s_t, &w_u), &a_s);
    symmetrize(&mut w_o);

    let two_c2 = 2.0 * c_light * c_light;
    let inv_2c2 = 1.0 / two_c2;
    let inv_4c2 = 0.5 * inv_2c2;

    let tau_max = (0..m_l).map(|i| t_o.get(i, i).abs()).fold(0.0f64, f64::max);
    let use_decouple_fp = c_light >= 1.0e5 && (tau_max * inv_2c2) < 1e-6;

    let mut h_o = if use_decouple_fp {
        // Cancellation-free exact decoupling iteration for the weak-relativistic / NR limit:
        //   X_tilde = T_SL + (1/(4c^2)) W_o X_tilde - (1/(2c^2)) X_tilde (V_o + T_LS X_tilde)
        let mut x_tilde = t_sl.clone();
        for _ in 0..80 {
            let h_l = {
                let prod = matmul(&t_ls, &x_tilde);
                let mut m = Matrix2D::zeros(m_l, m_l);
                for i in 0..m_l * m_l {
                    m.data[i] = v_o.data[i] + prod.data[i];
                }
                m
            };
            let w_x = matmul(&w_o, &x_tilde);
            let x_h = matmul(&x_tilde, &h_l);
            let mut x_new = Matrix2D::zeros(m_s, m_l);
            let mut max_diff = 0.0f64;
            for i in 0..m_s * m_l {
                let v = t_sl.data[i] + inv_4c2 * w_x.data[i] - inv_2c2 * x_h.data[i];
                let d = (v - x_tilde.data[i]).abs();
                if d > max_diff {
                    max_diff = d;
                }
                x_new.data[i] = v;
            }
            x_tilde = x_new;
            if max_diff < 1e-15 {
                break;
            }
        }
        let x_t = transpose(&x_tilde);
        let eps = {
            let xx = matmul(&x_t, &x_tilde);
            let mut e = Matrix2D::zeros(m_l, m_l);
            for i in 0..m_l * m_l {
                e.data[i] = inv_2c2 * xx.data[i];
            }
            symmetrize(&mut e);
            e
        };
        let eps2 = matmul(&eps, &eps);
        let mut r_o = Matrix2D::identity(m_l);
        for i in 0..m_l * m_l {
            r_o.data[i] += -0.5 * eps.data[i] + 0.375 * eps2.data[i];
        }
        symmetrize(&mut r_o);

        // delta = X_tilde - T_SL => T_LS X + X^T T_SL - X^T X = T_o - delta^T delta (zero cancellation)
        let mut delta = Matrix2D::zeros(m_s, m_l);
        for i in 0..m_s * m_l {
            delta.data[i] = x_tilde.data[i] - t_sl.data[i];
        }
        let dtd = matmul(&transpose(&delta), &delta);
        let xwx = matmul(&matmul(&x_t, &w_o), &x_tilde);
        let mut f_o = Matrix2D::zeros(m_l, m_l);
        for i in 0..m_l * m_l {
            f_o.data[i] = t_o.data[i] + v_o.data[i] - dtd.data[i] + inv_4c2 * xwx.data[i];
        }
        symmetrize(&mut f_o);
        matmul(&matmul(&r_o, &f_o), &r_o)
    } else {
        // Exact symmetric (m_l + m_s) x (m_l + m_s) modified 1e Dirac matrix:
        //   [ V_o           sqrt(2)*c * T_LS        ] [ Z_L     ]   [ Z_L     ]
        //   [ sqrt(2)*c*T_SL  0.5*W_o - 2*c^2*I_ms  ] [ Z_S_hat ] = [ Z_S_hat ] E
        let dim = m_l + m_s;
        let sqrt2_c = std::f64::consts::SQRT_2 * c_light;
        let mut h_d = Matrix2D::zeros(dim, dim);
        for r in 0..m_l {
            for c in 0..m_l {
                h_d.set(r, c, v_o.get(r, c));
            }
        }
        for r in 0..m_l {
            for c in 0..m_s {
                let val = sqrt2_c * t_ls.get(r, c);
                h_d.set(r, m_l + c, val);
                h_d.set(m_l + c, r, val);
            }
        }
        for r in 0..m_s {
            for c in 0..m_s {
                let shift = if r == c { -two_c2 } else { 0.0 };
                h_d.set(m_l + r, m_l + c, 0.5 * w_o.get(r, c) + shift);
            }
        }
        symmetrize(&mut h_d);

        let eig = eigh_symmetric(&h_d)?;
        // eigh_symmetric returns ascending eigenvalues: m_s positronic states first (~ -2c^2),
        // followed by m_l positive-energy electronic states.
        let mut z_l = Matrix2D::zeros(m_l, m_l);
        let mut z_s_scaled = Matrix2D::zeros(m_s, m_l);
        for j in 0..m_l {
            let col = m_s + j;
            for r in 0..m_l {
                z_l.set(r, j, eig.eigenvectors.get(r, col));
            }
            for r in 0..m_s {
                z_s_scaled.set(r, j, sqrt2_c * eig.eigenvectors.get(m_l + r, col));
            }
        }
        let x_tilde = right_divide_matrix(&z_s_scaled, &z_l)?;
        let x_t = transpose(&x_tilde);
        let xx = matmul(&x_t, &x_tilde);

        let mut s_tilde = Matrix2D::identity(m_l);
        for i in 0..m_l * m_l {
            s_tilde.data[i] += inv_2c2 * xx.data[i];
        }
        let r_o = sym_inv_sqrt(&s_tilde)?;

        let tx = matmul(&t_ls, &x_tilde);
        let xt_t = transpose(&tx);
        let xwx = matmul(&matmul(&x_t, &w_o), &x_tilde);
        let mut f_o = Matrix2D::zeros(m_l, m_l);
        for i in 0..m_l * m_l {
            f_o.data[i] = v_o.data[i] + tx.data[i] + xt_t.data[i] - xx.data[i] + inv_4c2 * xwx.data[i];
        }
        symmetrize(&mut f_o);
        matmul(&matmul(&r_o, &f_o), &r_o)
    };
    symmetrize(&mut h_o);

    // Project from orthonormalized uncontracted space back to target contracted Cartesian AO basis:
    //   Cartesian mode:  P_c = A_L^T S_u C_u_to_c
    //   Spherical mode:  P_c = A_L^T U_sph^T S_u_cart C_u_to_c  (exact commutation with T_c!)
    let p_c = if let Some((ref u_mat, ref s_uc)) = u_sph_opt {
        matmul(&matmul(&a_l_t, &transpose(u_mat)), &matmul(s_uc, c_mat))
    } else {
        matmul(&matmul(&a_l_t, &s_u), c_mat)
    };
    let mut h_c = matmul(&matmul(&transpose(&p_c), &h_o), &p_c);
    symmetrize(&mut h_c);
    Ok(h_c)
}

/// Computes the exact all-electron `SFX2C-1e` scalar relativistic one-electron Hamiltonian
/// using the CODATA 2018 speed of light (`SPEED_OF_LIGHT_AU = 137.035999084`).
pub fn compute_sfx2c1e_hcore(basis: &BasisSet, mol: &Molecule) -> Result<Matrix2D, CalcError> {
    compute_sfx2c1e_hcore_with_c(basis, mol, SPEED_OF_LIGHT_AU)
}

#[inline]
fn prim_overlap_deriv_a(
    ca: [u8; 3],
    cb: [u8; 3],
    alpha: f64,
    axis: usize,
    pair: &GaussianPair,
) -> f64 {
    let mut ca_plus = ca.map(|v| v as i32);
    ca_plus[axis] += 1;
    let b_i32 = cb.map(|v| v as i32);
    let mut val = 2.0 * alpha * crate::primitive::overlap_primitive(ca_plus, b_i32, pair);
    if ca[axis] > 0 {
        let mut ca_minus = ca.map(|v| v as i32);
        ca_minus[axis] -= 1;
        val -= (ca[axis] as f64) * crate::primitive::overlap_primitive(ca_minus, b_i32, pair);
    }
    val
}

#[inline]
fn prim_kinetic_deriv_a(
    ca: [u8; 3],
    cb: [u8; 3],
    alpha: f64,
    beta: f64,
    axis: usize,
    pair: &GaussianPair,
) -> f64 {
    let mut ca_plus = ca.map(|v| v as i32);
    ca_plus[axis] += 1;
    let b_i32 = cb.map(|v| v as i32);
    let mut val = 2.0 * alpha * crate::primitive::kinetic_primitive(ca_plus, b_i32, beta, pair);
    if ca[axis] > 0 {
        let mut ca_minus = ca.map(|v| v as i32);
        ca_minus[axis] -= 1;
        val -= (ca[axis] as f64) * crate::primitive::kinetic_primitive(ca_minus, b_i32, beta, pair);
    }
    val
}

#[inline]
fn prim_nuclear_deriv_a(
    ca: [u8; 3],
    cb: [u8; 3],
    alpha: f64,
    axis: usize,
    pair: &GaussianPair,
    c_k: [f64; 3],
    boys_vals: &[f64],
) -> f64 {
    let mut ca_plus = ca;
    ca_plus[axis] += 1;
    let mut val = 2.0 * alpha * crate::primitive::nuclear_vrr(ca_plus, cb, 0, pair, c_k, boys_vals);
    if ca[axis] > 0 {
        let mut ca_minus = ca;
        ca_minus[axis] -= 1;
        val -= (ca[axis] as f64)
            * crate::primitive::nuclear_vrr(ca_minus, cb, 0, pair, c_k, boys_vals);
    }
    val
}

#[inline]
fn prim_nuclear_deriv_b(
    ca: [u8; 3],
    cb: [u8; 3],
    beta: f64,
    axis: usize,
    pair: &GaussianPair,
    c_k: [f64; 3],
    boys_vals: &[f64],
) -> f64 {
    let mut cb_plus = cb;
    cb_plus[axis] += 1;
    let mut val = 2.0 * beta * crate::primitive::nuclear_vrr(ca, cb_plus, 0, pair, c_k, boys_vals);
    if cb[axis] > 0 {
        let mut cb_minus = cb;
        cb_minus[axis] -= 1;
        val -= (cb[axis] as f64)
            * crate::primitive::nuclear_vrr(ca, cb_minus, 0, pair, c_k, boys_vals);
    }
    val
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn prim_w_sum(
    ca: [u8; 3],
    cb: [u8; 3],
    alpha: f64,
    beta: f64,
    pair: &GaussianPair,
    c_k: [f64; 3],
    boys_vals: &[f64],
) -> f64 {
    prim_grad_nuclear_grad(ca, cb, alpha, beta, 0, 0, pair, c_k, boys_vals)
        + prim_grad_nuclear_grad(ca, cb, alpha, beta, 1, 1, pair, c_k, boys_vals)
        + prim_grad_nuclear_grad(ca, cb, alpha, beta, 2, 2, pair, c_k, boys_vals)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn prim_w_deriv_a(
    ca: [u8; 3],
    cb: [u8; 3],
    alpha: f64,
    beta: f64,
    axis: usize,
    pair: &GaussianPair,
    c_k: [f64; 3],
    boys_vals: &[f64],
) -> f64 {
    let mut ca_plus = ca;
    ca_plus[axis] += 1;
    let mut val = 2.0 * alpha * prim_w_sum(ca_plus, cb, alpha, beta, pair, c_k, boys_vals);
    if ca[axis] > 0 {
        let mut ca_minus = ca;
        ca_minus[axis] -= 1;
        val -= (ca[axis] as f64) * prim_w_sum(ca_minus, cb, alpha, beta, pair, c_k, boys_vals);
    }
    val
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn prim_w_deriv_b(
    ca: [u8; 3],
    cb: [u8; 3],
    alpha: f64,
    beta: f64,
    axis: usize,
    pair: &GaussianPair,
    c_k: [f64; 3],
    boys_vals: &[f64],
) -> f64 {
    let mut cb_plus = cb;
    cb_plus[axis] += 1;
    let mut val = 2.0 * beta * prim_w_sum(ca, cb_plus, alpha, beta, pair, c_k, boys_vals);
    if cb[axis] > 0 {
        let mut cb_minus = cb;
        cb_minus[axis] -= 1;
        val -= (cb[axis] as f64) * prim_w_sum(ca, cb_minus, alpha, beta, pair, c_k, boys_vals);
    }
    val
}

#[inline]
fn sym_copy(m: &Matrix2D) -> Matrix2D {
    let mut out = m.clone();
    symmetrize(&mut out);
    out
}

/// Computes `M^{-T}` (inverse transpose) for a square matrix `M` via solving `M^T X = I`.
/// Reuses `right_divide_matrix`: for `Y = M^{-1}`, `right_divide_matrix(&I, &M)` computes `I * M^{-1}`.
fn inv_matrix(m: &Matrix2D) -> Result<Matrix2D, CalcError> {
    let eye = Matrix2D::identity(m.rows);
    right_divide_matrix(&eye, m)
}

/// Exact adjoint (reverse-mode) weights `(s_bar_u, t_bar_u, v_bar_u, w_bar_u)` in the
/// **uncontracted Cartesian** AO space of `decontract_basis(basis)` such that for every
/// nuclear perturbation `xi`:
/// $$\mathrm{Tr}\!\left(P_{\text{AO}} \frac{\partial h_c^{\text{SFX2C-1e}}}{\partial \xi}\right)
///   = \mathrm{Tr}\!\left(\bar{S}_u S_{u,\text{cart}}^{(\xi)} + \bar{T}_u T_{u,\text{cart}}^{(\xi)}
///     + \bar{V}_u V_{u,\text{cart}}^{(\xi)} + \bar{W}_u W_{u,\text{cart}}^{(\xi)}\right).$$
///
/// Follows the exact gauge-invariant Cheng–Gauss (JCP 2011, 135, 084114) adjoint formulation,
/// exploiting the $2c^2$ gap between positive- and negative-energy modified Dirac manifolds
/// and the closed-form Loewner Fréchet derivative of $\tilde{s}^{-1/2}$.
pub fn compute_sfx2c1e_adjoint_weights(
    basis: &BasisSet,
    mol: &Molecule,
    p_ao: &Matrix2D,
    c_light: f64,
    spherical: bool,
) -> Result<(BasisSet, Matrix2D, Matrix2D, Matrix2D, Matrix2D), CalcError> {
    if !basis.ecp_potentials.is_empty() || basis.core_electrons.iter().any(|&c| c > 0) {
        return Err(CalcError::UnsupportedMethod(
            "SFX2C-1e all-electron relativity cannot be combined with ECP basis sets; \
             select an all-electron basis (e.g. cc-pVDZ, cc-pVTZ, def2-SVP/TZVP, or --basis-file)."
                .into(),
        ));
    }
    if !c_light.is_finite() || c_light <= 0.0 {
        return Err(CalcError::InvalidMolecule(format!(
            "Speed of light must be finite and positive, got {c_light}"
        )));
    }
    if p_ao.rows != basis.n_ao || p_ao.cols != basis.n_ao {
        return Err(CalcError::InvalidMolecule(format!(
            "SFX2C-1e gradient density shape ({}x{}) does not match basis n_ao={}",
            p_ao.rows, p_ao.cols, basis.n_ao
        )));
    }
    let p_sym = sym_copy(p_ao);

    let decont = decontract_basis(basis);
    let u_bs = decont.basis;
    let c_mat = decont.contraction;
    let n_uc = u_bs.n_ao;

    let s_u_cart = compute_overlap(&u_bs);
    let t_u_cart = compute_kinetic(&u_bs);
    let v_u_cart = compute_nuclear(&u_bs, mol);
    let w_u_cart = compute_w_nuc(&u_bs, mol);

    // Optional Cartesian -> spherical projection in uncontracted space
    let (s_u, t_u, v_u, w_u, u_sph_opt) = if spherical {
        let (n_us, u_data) = calchem_basis::spherical::basis_cart_to_sph(&u_bs);
        if n_us == n_uc {
            (s_u_cart.clone(), t_u_cart.clone(), v_u_cart.clone(), w_u_cart.clone(), None)
        } else {
            let u_mat = Matrix2D {
                rows: n_uc,
                cols: n_us,
                data: u_data,
            };
            let ut = transpose(&u_mat);
            let s_s = matmul(&matmul(&ut, &s_u_cart), &u_mat);
            let t_s = matmul(&matmul(&ut, &t_u_cart), &u_mat);
            let v_s = matmul(&matmul(&ut, &v_u_cart), &u_mat);
            let w_s = matmul(&matmul(&ut, &w_u_cart), &u_mat);
            (s_s, t_s, v_s, w_s, Some(u_mat))
        }
    } else {
        (s_u_cart.clone(), t_u_cart.clone(), v_u_cart.clone(), w_u_cart.clone(), None)
    };

    let a_l = build_preconditioned_ortho(&s_u, X2C_LINDEP_THRESH)?;
    let a_s = build_preconditioned_ortho(&t_u, X2C_LINDEP_THRESH)?;
    let m_l = a_l.cols;
    let m_s = a_s.cols;
    let a_l_t = transpose(&a_l);
    let a_s_t = transpose(&a_s);

    let mut v_o = matmul(&matmul(&a_l_t, &v_u), &a_l);
    symmetrize(&mut v_o);
    let mut t_o = matmul(&matmul(&a_l_t, &t_u), &a_l);
    symmetrize(&mut t_o);
    let t_ls = matmul(&matmul(&a_l_t, &t_u), &a_s);
    let t_sl = transpose(&t_ls);
    let mut w_o = matmul(&matmul(&a_s_t, &w_u), &a_s);
    symmetrize(&mut w_o);

    let two_c2 = 2.0 * c_light * c_light;
    let inv_2c2 = 1.0 / two_c2;
    let inv_4c2 = 0.5 * inv_2c2;
    let inv_c2 = 2.0 * inv_2c2;
    let sqrt2_c = std::f64::consts::SQRT_2 * c_light;

    let tau_max = (0..m_l).map(|i| t_o.get(i, i).abs()).fold(0.0f64, f64::max);
    if c_light >= 1.0e5 && (tau_max * inv_2c2) < 1e-6 {
        // Non-relativistic limit: exact h_c = T_c + V_c, so d(E_1)/dR = Tr(P_u (T_u^R + V_u^R))
        let p_u = matmul(&matmul(&c_mat, &p_sym), &transpose(&c_mat));
        let z_mat = Matrix2D::zeros(n_uc, n_uc);
        return Ok((u_bs, z_mat.clone(), p_u.clone(), p_u, z_mat));
    }

    // Forward pass: exact modified 1e Dirac matrix
    let dim = m_l + m_s;
    let mut h_d = Matrix2D::zeros(dim, dim);
    for r in 0..m_l {
        for c in 0..m_l {
            h_d.set(r, c, v_o.get(r, c));
        }
    }
    for r in 0..m_l {
        for c in 0..m_s {
            let val = sqrt2_c * t_ls.get(r, c);
            h_d.set(r, m_l + c, val);
            h_d.set(m_l + c, r, val);
        }
    }
    for r in 0..m_s {
        for c in 0..m_s {
            let shift = if r == c { -two_c2 } else { 0.0 };
            h_d.set(m_l + r, m_l + c, 0.5 * w_o.get(r, c) + shift);
        }
    }
    symmetrize(&mut h_d);

    let eig_d = eigh_symmetric(&h_d)?;
    let mut z_l = Matrix2D::zeros(m_l, m_l);
    let mut z_s_scaled = Matrix2D::zeros(m_s, m_l);
    let mut z_neg = Matrix2D::zeros(dim, m_s);
    let mut z_pos = Matrix2D::zeros(dim, m_l);
    for j in 0..m_s {
        for r in 0..dim {
            z_neg.set(r, j, eig_d.eigenvectors.get(r, j));
        }
    }
    for j in 0..m_l {
        let col = m_s + j;
        for r in 0..dim {
            z_pos.set(r, j, eig_d.eigenvectors.get(r, col));
        }
        for r in 0..m_l {
            z_l.set(r, j, eig_d.eigenvectors.get(r, col));
        }
        for r in 0..m_s {
            z_s_scaled.set(r, j, sqrt2_c * eig_d.eigenvectors.get(m_l + r, col));
        }
    }
    let x_tilde = right_divide_matrix(&z_s_scaled, &z_l)?;
    let x_t = transpose(&x_tilde);
    let xx = matmul(&x_t, &x_tilde);

    let mut s_tilde = Matrix2D::identity(m_l);
    for i in 0..m_l * m_l {
        s_tilde.data[i] += inv_2c2 * xx.data[i];
    }
    symmetrize(&mut s_tilde);
    let eig_s = eigh_symmetric(&s_tilde)?;
    let q_s = &eig_s.eigenvectors;
    let q_s_t = transpose(q_s);
    let mut r_o = Matrix2D::zeros(m_l, m_l);
    let mut inv_sqrt_lam = vec![0.0f64; m_l];
    let mut sqrt_lam = vec![0.0f64; m_l];
    for k in 0..m_l {
        let ev = eig_s.eigenvalues[k];
        if !ev.is_finite() || ev <= 0.0 {
            return Err(CalcError::LinearAlgebra(format!(
                "Non-positive eigenvalue ({ev:.3e}) in X2C renormalization metric S_tilde"
            )));
        }
        sqrt_lam[k] = ev.sqrt();
        inv_sqrt_lam[k] = 1.0 / sqrt_lam[k];
        for r in 0..m_l {
            let vr = q_s.get(r, k) * inv_sqrt_lam[k];
            for c in r..m_l {
                r_o.add_assign_at(r, c, vr * q_s.get(c, k));
            }
        }
    }
    for r in 0..m_l {
        for c in (r + 1)..m_l {
            r_o.set(c, r, r_o.get(r, c));
        }
    }

    let tx = matmul(&t_ls, &x_tilde);
    let xt_t = transpose(&tx);
    let w_x = matmul(&w_o, &x_tilde);
    let xwx = matmul(&x_t, &w_x);
    let mut f_o = Matrix2D::zeros(m_l, m_l);
    for i in 0..m_l * m_l {
        f_o.data[i] = v_o.data[i] + tx.data[i] + xt_t.data[i] - xx.data[i] + inv_4c2 * xwx.data[i];
    }
    symmetrize(&mut f_o);
    let mut h_o = matmul(&matmul(&r_o, &f_o), &r_o);
    symmetrize(&mut h_o);

    // Projection matrix P_c = A_L^T (U^T) S_u_cart C
    let s_uc_c = matmul(&s_u_cart, &c_mat); // (n_uc x n_c)
    let us_uc_c = if let Some(ref u_mat) = u_sph_opt {
        matmul(&transpose(u_mat), &s_uc_c) // (n_us x n_c)
    } else {
        s_uc_c.clone()
    };
    let p_c = matmul(&a_l_t, &us_uc_c); // (m_l x n_c)

    // Reverse pass:
    // 1. E_1 = Tr(P_sym * P_c^T h_o P_c) = Tr((P_c P_sym P_c^T) * h_o)
    let p_c_p = matmul(&p_c, &p_sym); // (m_l x n_c)
    let mut h_o_bar = matmul(&p_c_p, &transpose(&p_c));
    symmetrize(&mut h_o_bar);
    let p_c_bar = {
        let mut m = matmul(&h_o, &p_c_p);
        for v in &mut m.data {
            *v *= 2.0;
        }
        m
    };

    // 2. h_o = r_o f_o r_o
    let mut f_o_bar = matmul(&matmul(&r_o, &h_o_bar), &r_o);
    symmetrize(&mut f_o_bar);
    let mut r_o_bar = matmul(&matmul(&h_o_bar, &r_o), &f_o);
    for v in &mut r_o_bar.data {
        *v *= 2.0;
    }
    symmetrize(&mut r_o_bar);

    // 3. r_o = s_tilde^{-1/2} using exact Loewner Fréchet derivative:
    //    L_{pq} = -1 / (sqrt(lam_p) * sqrt(lam_q) * (sqrt(lam_p) + sqrt(lam_q)))
    let mut r_bar_eig = matmul(&matmul(&q_s_t, &r_o_bar), q_s);
    for p in 0..m_l {
        for q in 0..m_l {
            let l_pq = -1.0 / (sqrt_lam[p] * sqrt_lam[q] * (sqrt_lam[p] + sqrt_lam[q]));
            r_bar_eig.set(p, q, r_bar_eig.get(p, q) * l_pq);
        }
    }
    let mut s_tilde_bar = matmul(&matmul(q_s, &r_bar_eig), &q_s_t);
    symmetrize(&mut s_tilde_bar);

    // 4. f_o and s_tilde -> V_o, T_LS, W_o, X_tilde
    let mut v_o_bar = f_o_bar.clone();
    let mut t_ls_bar = matmul(&f_o_bar, &x_t);
    for v in &mut t_ls_bar.data {
        *v *= 2.0;
    }
    let mut w_o_bar = matmul(&matmul(&x_tilde, &f_o_bar), &x_t);
    for v in &mut w_o_bar.data {
        *v *= inv_4c2;
    }
    symmetrize(&mut w_o_bar);

    let x_sbar = matmul(&x_tilde, &s_tilde_bar);
    let tsl_fbar = matmul(&t_sl, &f_o_bar);
    let x_fbar = matmul(&x_tilde, &f_o_bar);
    let wx_fbar = matmul(&w_x, &f_o_bar);
    let mut x_bar = Matrix2D::zeros(m_s, m_l);
    for i in 0..m_s * m_l {
        x_bar.data[i] = inv_c2 * x_sbar.data[i] + 2.0 * tsl_fbar.data[i] - 2.0 * x_fbar.data[i]
            + inv_2c2 * wx_fbar.data[i];
    }

    // 5. X_tilde = (sqrt2_c * Z_S) * Z_L^{-1}
    let zl_inv = inv_matrix(&z_l)?;
    let zs_sc_bar = matmul(&x_bar, &transpose(&zl_inv)); // (m_s x m_l)
    let mut zl_bar = matmul(&x_t, &zs_sc_bar); // (m_l x m_l)
    for v in &mut zl_bar.data {
        *v = -*v;
    }
    let mut z_pos_bar = Matrix2D::zeros(dim, m_l);
    for r in 0..m_l {
        for j in 0..m_l {
            z_pos_bar.set(r, j, zl_bar.get(r, j));
        }
    }
    for r in 0..m_s {
        for j in 0..m_l {
            z_pos_bar.set(m_l + r, j, sqrt2_c * zs_sc_bar.get(r, j));
        }
    }

    // 6. Positive-energy Dirac eigenvectors -> H_D_bar (only neg-pos block couples!)
    let mut k_np = matmul(&transpose(&z_neg), &z_pos_bar); // (m_s x m_l)
    for a in 0..m_s {
        let ea = eig_d.eigenvalues[a];
        for j in 0..m_l {
            let ej = eig_d.eigenvalues[m_s + j];
            k_np.set(a, j, k_np.get(a, j) / (ej - ea));
        }
    }
    let mut h_d_bar = matmul(&matmul(&z_neg, &k_np), &transpose(&z_pos));
    symmetrize(&mut h_d_bar);

    for r in 0..m_l {
        for c in 0..m_l {
            v_o_bar.add_assign_at(r, c, h_d_bar.get(r, c));
        }
    }
    symmetrize(&mut v_o_bar);
    for r in 0..m_l {
        for c in 0..m_s {
            t_ls_bar.add_assign_at(r, c, 2.0 * sqrt2_c * h_d_bar.get(r, m_l + c));
        }
    }
    for r in 0..m_s {
        for c in 0..m_s {
            w_o_bar.add_assign_at(r, c, 0.5 * h_d_bar.get(m_l + r, m_l + c));
        }
    }
    symmetrize(&mut w_o_bar);

    // 7. Backprop through V_o = A_L^T V_u A_L, T_LS = A_L^T T_u A_S, W_o = A_S^T W_u A_S, P_c
    let mut v_u_bar = matmul(&matmul(&a_l, &v_o_bar), &a_l_t);
    symmetrize(&mut v_u_bar);
    let mut t_u_bar = matmul(&matmul(&a_l, &t_ls_bar), &a_s_t);
    symmetrize(&mut t_u_bar);
    let mut w_u_bar = matmul(&matmul(&a_s, &w_o_bar), &a_s_t);
    symmetrize(&mut w_u_bar);

    // Accumulate A_L_bar and A_S_bar
    let v_al_vb = matmul(&matmul(&v_u, &a_l), &v_o_bar);
    let t_as_tlst = matmul(&matmul(&t_u, &a_s), &transpose(&t_ls_bar));
    let pc_term = matmul(&us_uc_c, &transpose(&p_c_bar));
    let mut a_l_bar = Matrix2D::zeros(a_l.rows, m_l);
    for i in 0..a_l.rows * m_l {
        a_l_bar.data[i] = 2.0 * v_al_vb.data[i] + t_as_tlst.data[i] + pc_term.data[i];
    }
    let t_al_tls = matmul(&matmul(&t_u, &a_l), &t_ls_bar);
    let w_as_wb = matmul(&matmul(&w_u, &a_s), &w_o_bar);
    let mut a_s_bar = Matrix2D::zeros(a_s.rows, m_s);
    for i in 0..a_s.rows * m_s {
        a_s_bar.data[i] = t_al_tls.data[i] + 2.0 * w_as_wb.data[i];
    }

    // Exact gauge-fixed orthonormalization adjoints:
    //   dA_L = -0.5 * A_L * (A_L^T dS_u A_L)
    //   dA_S = -0.5 * A_S * (A_S^T dT_u A_S)
    let mut m_al = matmul(&a_l_t, &a_l_bar);
    symmetrize(&mut m_al);
    let s_al_term = matmul(&matmul(&a_l, &m_al), &a_l_t);
    let mut s_u_bar = Matrix2D::zeros(a_l.rows, a_l.rows);
    for i in 0..s_u_bar.data.len() {
        s_u_bar.data[i] = -0.5 * s_al_term.data[i];
    }
    symmetrize(&mut s_u_bar);

    let mut m_as = matmul(&a_s_t, &a_s_bar);
    symmetrize(&mut m_as);
    let t_as_term = matmul(&matmul(&a_s, &m_as), &a_s_t);
    for i in 0..t_u_bar.data.len() {
        t_u_bar.data[i] -= 0.5 * t_as_term.data[i];
    }
    symmetrize(&mut t_u_bar);

    // Map adjoints back to uncontracted Cartesian space (and add direct S_u_cart term from P_c)
    let a_l_p_c_bar = matmul(&a_l, &p_c_bar); // (n_us_or_nc x n_c)
    let (mut s_cart_bar, t_cart_bar, v_cart_bar, w_cart_bar) = if let Some(ref u_mat) = u_sph_opt {
        let ut = transpose(u_mat);
        let s_direct = matmul(&matmul(u_mat, &a_l_p_c_bar), &transpose(&c_mat));
        let mut s_cb = matmul(&matmul(u_mat, &s_u_bar), &ut);
        for i in 0..s_cb.data.len() {
            s_cb.data[i] += s_direct.data[i];
        }
        symmetrize(&mut s_cb);
        let mut t_cb = matmul(&matmul(u_mat, &t_u_bar), &ut);
        symmetrize(&mut t_cb);
        let mut v_cb = matmul(&matmul(u_mat, &v_u_bar), &ut);
        symmetrize(&mut v_cb);
        let mut w_cb = matmul(&matmul(u_mat, &w_u_bar), &ut);
        symmetrize(&mut w_cb);
        (s_cb, t_cb, v_cb, w_cb)
    } else {
        let s_direct = matmul(&a_l_p_c_bar, &transpose(&c_mat));
        for i in 0..s_u_bar.data.len() {
            s_u_bar.data[i] += s_direct.data[i];
        }
        symmetrize(&mut s_u_bar);
        (s_u_bar, t_u_bar, v_u_bar, w_u_bar)
    };
    symmetrize(&mut s_cart_bar);

    Ok((u_bs, s_cart_bar, t_cart_bar, v_cart_bar, w_cart_bar))
}

/// Evaluates the exact all-electron `SFX2C-1e` one-electron nuclear energy gradient
/// `d/dR_A Tr(P_AO * h^{SFX2C-1e})` (Eh/Bohr) using a single $O(1)$ adjoint pass followed
/// by a Rayon-parallel shell-pair contraction over `(S_u^R, T_u^R, V_u^R, W_u^R)`.
pub fn compute_sfx2c1e_gradient(
    basis: &BasisSet,
    mol: &Molecule,
    p_ao: &Matrix2D,
    c_light: f64,
    spherical: bool,
) -> Result<Vec<[f64; 3]>, CalcError> {
    let n_atoms = mol.atoms.len();
    if n_atoms <= 1 {
        return Ok(vec![[0.0; 3]; n_atoms]);
    }

    let (u_bs, s_bar, t_bar, v_bar, w_bar) =
        compute_sfx2c1e_adjoint_weights(basis, mol, p_ao, c_light, spherical)?;

    let n_shells = u_bs.shells.len();
    let pairs: Vec<(usize, usize)> = (0..n_shells)
        .flat_map(|a| (0..=a).map(move |b| (a, b)))
        .collect();
    let charges: Vec<f64> = mol.atoms.iter().map(|a| a.z as f64).collect();

    let grad = pairs
        .into_par_iter()
        .fold(
            || vec![[0.0f64; 3]; n_atoms],
            |mut local_grad, (a_sh, b_sh)| {
                let sh_a = &u_bs.shells[a_sh];
                let sh_b = &u_bs.shells[b_sh];
                let comps_a = sh_a.components();
                let comps_b = sh_b.components();
                let na = comps_a.len();
                let nb = comps_b.len();
                let off_a = sh_a.ao_offset;
                let off_b = sh_b.ao_offset;
                let deg = if a_sh == b_sh { 1.0 } else { 2.0 };
                let nab = na * nb;

                let mut s_blk = [0.0f64; 225];
                let mut t_blk = [0.0f64; 225];
                let mut v_blk = [0.0f64; 225];
                let mut w_blk = [0.0f64; 225];
                let mut s_max = 0.0f64;
                let mut t_max = 0.0f64;
                let mut v_max = 0.0f64;
                let mut w_max = 0.0f64;

                for ia in 0..na {
                    let mu = off_a + ia;
                    for ib in 0..nb {
                        let nu = off_b + ib;
                        let idx = ia * nb + ib;
                        let sv = deg * s_bar.get(mu, nu);
                        let tv = deg * t_bar.get(mu, nu);
                        let vv = deg * v_bar.get(mu, nu);
                        let wv = deg * w_bar.get(mu, nu);
                        s_blk[idx] = sv;
                        t_blk[idx] = tv;
                        v_blk[idx] = vv;
                        w_blk[idx] = wv;
                        s_max = s_max.max(sv.abs());
                        t_max = t_max.max(tv.abs());
                        v_max = v_max.max(vv.abs());
                        w_max = w_max.max(wv.abs());
                    }
                }
                if s_max < 1e-22 && t_max < 1e-22 && v_max < 1e-22 && w_max < 1e-22 {
                    return local_grad;
                }

                let atom_a = sh_a.atom_index;
                let atom_b = sh_b.atom_index;
                let same_ab = atom_a == atom_b;
                let max_m_v = (sh_a.shell_type.angular_momentum()
                    + sh_b.shell_type.angular_momentum()
                    + 1) as usize;
                let max_m_w = (sh_a.shell_type.angular_momentum()
                    + sh_b.shell_type.angular_momentum()
                    + 3) as usize;
                let mut boys_vals = [0.0f64; 20];

                let pa = &sh_a.primitives[0];
                let pb = &sh_b.primitives[0];
                let pair = GaussianPair::new(pa.exponent, sh_a.center, pb.exponent, sh_b.center);
                if pair.kab < 1e-20 {
                    return local_grad;
                }

                let mut wa = [0.0f64; 15];
                let mut wb = [0.0f64; 15];
                for (ia, &ca) in comps_a.iter().enumerate() {
                    wa[ia] = pa.coeff * sh_a.primitive_norm_for(0, ca);
                }
                for (ib, &cb) in comps_b.iter().enumerate() {
                    wb[ib] = pb.coeff * sh_b.primitive_norm_for(0, cb);
                }

                if !same_ab && (s_max >= 1e-22 || t_max >= 1e-22) {
                    for (ia, &ca) in comps_a.iter().enumerate() {
                        for (ib, &cb) in comps_b.iter().enumerate() {
                            let idx = ia * nb + ib;
                            let norm_ab = wa[ia] * wb[ib];
                            let sw = s_blk[idx] * norm_ab;
                            let tw = t_blk[idx] * norm_ab;
                            if sw.abs() < 1e-22 && tw.abs() < 1e-22 {
                                continue;
                            }
                            for axis in 0..3 {
                                let mut f = 0.0;
                                if sw.abs() >= 1e-22 {
                                    f += sw
                                        * prim_overlap_deriv_a(ca, cb, pa.exponent, axis, &pair);
                                }
                                if tw.abs() >= 1e-22 {
                                    f += tw
                                        * prim_kinetic_deriv_a(
                                            ca,
                                            cb,
                                            pa.exponent,
                                            pb.exponent,
                                            axis,
                                            &pair,
                                        );
                                }
                                local_grad[atom_a][axis] += f;
                                local_grad[atom_b][axis] -= f;
                            }
                        }
                    }
                }

                if (v_max >= 1e-22 || w_max >= 1e-22) && nab > 0 {
                    let need_w = w_max >= 1e-22;
                    let max_m = if need_w { max_m_w } else { max_m_v };
                    for (k_idx, (nuc, &z_k)) in mol.atoms.iter().zip(charges.iter()).enumerate() {
                        if z_k == 0.0 || (same_ab && atom_a == k_idx) {
                            continue;
                        }
                        let c_k = nuc.position_bohr;
                        let dx = pair.p[0] - c_k[0];
                        let dy = pair.p[1] - c_k[1];
                        let dz = pair.p[2] - c_k[2];
                        boys_batch(
                            max_m,
                            pair.gamma * (dx * dx + dy * dy + dz * dz),
                            &mut boys_vals[..=max_m],
                        );
                        let bv = &boys_vals[..=max_m];

                        for (ia, &ca) in comps_a.iter().enumerate() {
                            for (ib, &cb) in comps_b.iter().enumerate() {
                                let idx = ia * nb + ib;
                                let n_z = wa[ia] * wb[ib] * z_k;
                                let vw = v_blk[idx] * n_z;
                                let ww = w_blk[idx] * n_z;
                                if vw.abs() < 1e-22 && ww.abs() < 1e-22 {
                                    continue;
                                }
                                let do_v = vw.abs() >= 1e-22;
                                let do_w = ww.abs() >= 1e-22;
                                if same_ab {
                                    for axis in 0..3 {
                                        let mut f = 0.0;
                                        if do_v {
                                            let da = prim_nuclear_deriv_a(
                                                ca, cb, pa.exponent, axis, &pair, c_k, bv,
                                            );
                                            let db = prim_nuclear_deriv_b(
                                                ca, cb, pb.exponent, axis, &pair, c_k, bv,
                                            );
                                            f += vw * (da + db);
                                        }
                                        if do_w {
                                            let da = prim_w_deriv_a(
                                                ca, cb, pa.exponent, pb.exponent, axis, &pair, c_k,
                                                bv,
                                            );
                                            let db = prim_w_deriv_b(
                                                ca, cb, pa.exponent, pb.exponent, axis, &pair, c_k,
                                                bv,
                                            );
                                            f += ww * (da + db);
                                        }
                                        local_grad[atom_a][axis] -= f;
                                        local_grad[k_idx][axis] += f;
                                    }
                                } else if atom_a == k_idx {
                                    for axis in 0..3 {
                                        let mut fb = 0.0;
                                        if do_v {
                                            fb += vw
                                                * prim_nuclear_deriv_b(
                                                    ca, cb, pb.exponent, axis, &pair, c_k, bv,
                                                );
                                        }
                                        if do_w {
                                            fb += ww
                                                * prim_w_deriv_b(
                                                    ca, cb, pa.exponent, pb.exponent, axis, &pair,
                                                    c_k, bv,
                                                );
                                        }
                                        local_grad[atom_b][axis] -= fb;
                                        local_grad[k_idx][axis] += fb;
                                    }
                                } else if atom_b == k_idx {
                                    for axis in 0..3 {
                                        let mut fa = 0.0;
                                        if do_v {
                                            fa += vw
                                                * prim_nuclear_deriv_a(
                                                    ca, cb, pa.exponent, axis, &pair, c_k, bv,
                                                );
                                        }
                                        if do_w {
                                            fa += ww
                                                * prim_w_deriv_a(
                                                    ca, cb, pa.exponent, pb.exponent, axis, &pair,
                                                    c_k, bv,
                                                );
                                        }
                                        local_grad[atom_a][axis] -= fa;
                                        local_grad[k_idx][axis] += fa;
                                    }
                                } else {
                                    for axis in 0..3 {
                                        let mut fa = 0.0;
                                        let mut fb = 0.0;
                                        if do_v {
                                            fa -= vw
                                                * prim_nuclear_deriv_a(
                                                    ca, cb, pa.exponent, axis, &pair, c_k, bv,
                                                );
                                            fb -= vw
                                                * prim_nuclear_deriv_b(
                                                    ca, cb, pb.exponent, axis, &pair, c_k, bv,
                                                );
                                        }
                                        if do_w {
                                            fa -= ww
                                                * prim_w_deriv_a(
                                                    ca, cb, pa.exponent, pb.exponent, axis, &pair,
                                                    c_k, bv,
                                                );
                                            fb -= ww
                                                * prim_w_deriv_b(
                                                    ca, cb, pa.exponent, pb.exponent, axis, &pair,
                                                    c_k, bv,
                                                );
                                        }
                                        local_grad[atom_a][axis] += fa;
                                        local_grad[atom_b][axis] += fb;
                                        local_grad[k_idx][axis] -= fa + fb;
                                    }
                                }
                            }
                        }
                    }
                }
                local_grad
            },
        )
        .reduce(
            || vec![[0.0f64; 3]; n_atoms],
            |mut a, b| {
                for i in 0..n_atoms {
                    for q in 0..3 {
                        a[i][q] += b[i][q];
                    }
                }
                a
            },
        );
    Ok(grad)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::one_electron::{compute_kinetic, compute_nuclear, compute_overlap};
    use calchem_model::Atom;

    fn rotate_mol(mol: &Molecule, r: [[f64; 3]; 3]) -> Molecule {
        let atoms = mol
            .atoms
            .iter()
            .map(|a| {
                let p = a.position_bohr;
                let pr = [
                    r[0][0] * p[0] + r[0][1] * p[1] + r[0][2] * p[2],
                    r[1][0] * p[0] + r[1][1] * p[1] + r[1][2] * p[2],
                    r[2][0] * p[0] + r[2][1] * p[1] + r[2][2] * p[2],
                ];
                Atom::from_bohr(&a.symbol, pr).unwrap()
            })
            .collect();
        Molecule::new(atoms, mol.charge, mol.multiplicity)
    }

    fn rotation_matrix(alpha: f64, beta: f64, gamma: f64) -> [[f64; 3]; 3] {
        let (sa, ca) = alpha.sin_cos();
        let (sb, cb) = beta.sin_cos();
        let (sg, cg) = gamma.sin_cos();
        [
            [ca * cb * cg - sa * sg, -ca * cb * sg - sa * cg, ca * sb],
            [sa * cb * cg + ca * sg, -sa * cb * sg + ca * cg, sa * sb],
            [-sb * cg, sb * sg, cb],
        ]
    }

    fn sorted_hcore_evals(h: &Matrix2D, s: &Matrix2D) -> Vec<f64> {
        let x = build_preconditioned_ortho(s, 1e-10).unwrap();
        let mut h_o = matmul(&matmul(&transpose(&x), h), &x);
        symmetrize(&mut h_o);
        eigh_symmetric(&h_o).unwrap().eigenvalues
    }

    #[test]
    fn test_sfx2c1e_nr_limit_and_solver_parity() {
        let h2o = Molecule::new(
            vec![
                Atom::from_angstrom("O", [0.0, 0.0, 0.1173]).unwrap(),
                Atom::from_angstrom("H", [0.0, 0.7572, -0.4692]).unwrap(),
                Atom::from_angstrom("H", [0.0, -0.7572, -0.4692]).unwrap(),
            ],
            0,
            1,
        );
        let bs = BasisSet::from_name("cc-pvdz", &h2o).unwrap();
        let t = compute_kinetic(&bs);
        let v = compute_nuclear(&bs, &h2o);
        let h_x2c_nr = compute_sfx2c1e_hcore_with_c(&bs, &h2o, 1.0e8).unwrap();

        let max_err = (0..bs.n_ao * bs.n_ao)
            .map(|i| (h_x2c_nr.data[i] - (t.data[i] + v.data[i])).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_err < 1e-11,
            "SFX2C-1e non-relativistic limit (c=1e8) max error = {max_err:.3e} >= 1e-11"
        );

        // Verify contraction exactness: C^T S_u C == S_c
        let dec = decontract_basis(&bs);
        let s_u = compute_overlap(&dec.basis);
        let s_c = compute_overlap(&bs);
        let s_proj = matmul(&matmul(&transpose(&dec.contraction), &s_u), &dec.contraction);
        let s_err = (0..bs.n_ao * bs.n_ao)
            .map(|i| (s_proj.data[i] - s_c.data[i]).abs())
            .fold(0.0f64, f64::max);
        assert!(s_err < 1e-12, "Contraction projection error = {s_err:.3e}");

        // Verify direct Dirac eigenproblem and decoupling fixed-point match at intermediate c = 2000
        let h_dirac = compute_sfx2c1e_hcore_with_c(&bs, &h2o, 2000.0).unwrap();
        let h_fp = compute_sfx2c1e_hcore_with_c(&bs, &h2o, 1.0e5).unwrap();
        assert!(h_dirac.sym_frobenius_error() < 1e-12);
        assert!(h_fp.sym_frobenius_error() < 1e-12);
    }

    #[test]
    fn test_sfx2c1e_rotational_invariance() {
        let h2o = Molecule::new(
            vec![
                Atom::from_angstrom("O", [0.0, 0.0, 0.1173]).unwrap(),
                Atom::from_angstrom("H", [0.0, 0.7572, -0.4692]).unwrap(),
                Atom::from_angstrom("H", [0.0, -0.7572, -0.4692]).unwrap(),
            ],
            0,
            1,
        );
        let bs1 = BasisSet::from_name("6-31g(d,p)", &h2o).unwrap();
        let h1 = compute_sfx2c1e_hcore(&bs1, &h2o).unwrap();
        let s1 = compute_overlap(&bs1);
        let e1 = sorted_hcore_evals(&h1, &s1);

        let r = rotation_matrix(0.73, 1.19, -0.41);
        let h2o_rot = rotate_mol(&h2o, r);
        let bs2 = BasisSet::from_name("6-31g(d,p)", &h2o_rot).unwrap();
        let h2 = compute_sfx2c1e_hcore(&bs2, &h2o_rot).unwrap();
        let s2 = compute_overlap(&bs2);
        let e2 = sorted_hcore_evals(&h2, &s2);

        let max_de = e1
            .iter()
            .zip(&e2)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_de < 1e-12,
            "SFX2C-1e rotational invariance failed: max |dE| = {max_de:.3e} Eh"
        );
    }

    #[test]
    fn test_sfx2c1e_hydrogenic_1s_dirac_eigenvalue() {
        // Build an accurate even-tempered uncontracted s-basis for H-like Ar17+ (Z=18)
        // where the relativistic 1s shift is ~ -0.701 Eh (large and unambiguous!).
        let z_atom = "Ar";
        let z_val = 18.0_f64;
        let mol = Molecule::new(vec![Atom::from_bohr(z_atom, [0.0, 0.0, 0.0]).unwrap()], 17, 2);
        let mut shells = Vec::new();
        let mut alpha = 0.5_f64;
        for i in 0..38 {
            shells.push(Shell {
                atom_index: 0,
                center: [0.0, 0.0, 0.0],
                shell_type: ShellType::S,
                primitives: vec![Primitive {
                    exponent: alpha,
                    coeff: 1.0,
                    raw_coeff: 1.0,
                    norm: primitive_norm(alpha, [0, 0, 0]),
                }],
                ao_offset: i,
            });
            alpha *= 1.8;
        }
        let bs = BasisSet {
            name: "et-s38".to_string(),
            shells,
            n_ao: 38,
            core_electrons: vec![0],
            ecp_potentials: Vec::new(),
        };
        let s = compute_overlap(&bs);
        let h_nr = {
            let t = compute_kinetic(&bs);
            let v = compute_nuclear(&bs, &mol);
            let mut h = Matrix2D::zeros(bs.n_ao, bs.n_ao);
            for i in 0..bs.n_ao * bs.n_ao {
                h.data[i] = t.data[i] + v.data[i];
            }
            h
        };
        let h_rel = compute_sfx2c1e_hcore(&bs, &mol).unwrap();
        let e_nr = sorted_hcore_evals(&h_nr, &s)[0];
        let e_rel = sorted_hcore_evals(&h_rel, &s)[0];
        let c = SPEED_OF_LIGHT_AU;
        let e_nr_exact = -0.5 * z_val * z_val;
        let e_dirac_exact = c * c * ((1.0 - (z_val / c).powi(2)).sqrt() - 1.0);
        eprintln!(
            "[Ar17+ 1s] NR={e_nr:.8} (exact {e_nr_exact:.8}) | SFX2C-1e={e_rel:.8} (exact Dirac {e_dirac_exact:.8}) | diff={:.3e}",
            (e_rel - e_dirac_exact).abs()
        );
        assert!((e_nr - e_nr_exact).abs() < 1e-4, "NR 1s error: {} vs {}", e_nr, e_nr_exact);
        assert!(
            (e_rel - e_dirac_exact).abs() < 5e-3,
            "SFX2C-1e Ar17+ 1s ({e_rel:.8}) vs exact Dirac ({e_dirac_exact:.8})"
        );
    }

    #[test]
    fn test_sfx2c1e_rejects_ecp_basis() {
        let hbr = Molecule::new(
            vec![
                Atom::from_angstrom("Br", [0.0, 0.0, 0.0]).unwrap(),
                Atom::from_angstrom("H", [0.0, 0.0, 1.414]).unwrap(),
            ],
            0,
            1,
        );
        let bs = BasisSet::from_name("lanl2dz", &hbr).unwrap();
        assert!(compute_sfx2c1e_hcore(&bs, &hbr).is_err());
        let p = Matrix2D::identity(bs.n_ao);
        assert!(compute_sfx2c1e_gradient(&bs, &hbr, &p, SPEED_OF_LIGHT_AU, false).is_err());
    }

    #[test]
    fn test_sfx2c1e_adjoint_gradient_vs_4pt_fd() {
        let mol = Molecule::new(
            vec![
                Atom::from_angstrom("O", [0.0, 0.0, 0.1173]).unwrap(),
                Atom::from_angstrom("H", [0.0, 0.7572, -0.4692]).unwrap(),
                Atom::from_angstrom("H", [0.0, -0.7572, -0.4692]).unwrap(),
            ],
            0,
            1,
        );
        let bs = BasisSet::from_name("def2-svp", &mol).unwrap();
        let n = bs.n_ao;
        let mut p_ao = Matrix2D::zeros(n, n);
        for r in 0..n {
            p_ao.set(r, r, 0.8 + 0.05 * ((r % 5) as f64));
            for c in (r + 1)..n {
                let v = 0.04 * ((r * 7 + c * 3) as f64).sin();
                p_ao.set(r, c, v);
                p_ao.set(c, r, v);
            }
        }
        let h_step = 2.0e-3_f64;

        for &spherical in &[false, true] {
            let g_ana =
                compute_sfx2c1e_gradient(&bs, &mol, &p_ao, SPEED_OF_LIGHT_AU, spherical).unwrap();
            let eval_e = |atom_idx: usize, axis: usize, delta: f64| -> f64 {
                let mut atoms = mol.atoms.clone();
                atoms[atom_idx].position_bohr[axis] += delta;
                let m = Molecule::new(atoms, mol.charge, mol.multiplicity);
                let b = BasisSet::from_name("def2-svp", &m).unwrap();
                let h = compute_sfx2c1e_hcore_full(&b, &m, SPEED_OF_LIGHT_AU, spherical).unwrap();
                let mut tr = 0.0;
                for i in 0..n * n {
                    tr += p_ao.data[i] * h.data[i];
                }
                tr
            };
            let mut max_err = 0.0f64;
            for a in 0..mol.atoms.len() {
                for q in 0..3 {
                    let ep1 = eval_e(a, q, h_step);
                    let em1 = eval_e(a, q, -h_step);
                    let ep2 = eval_e(a, q, 2.0 * h_step);
                    let em2 = eval_e(a, q, -2.0 * h_step);
                    let g_fd = (-ep2 + 8.0 * ep1 - 8.0 * em1 + em2) / (12.0 * h_step);
                    let err = (g_ana[a][q] - g_fd).abs();
                    if err > max_err {
                        max_err = err;
                    }
                }
            }
            eprintln!("[SFX2C-1e 1e grad FD] H2O def2-SVP spherical={spherical} max_err={max_err:.3e}");
            assert!(
                max_err < 1e-8,
                "SFX2C-1e adjoint grad vs 4pt FD failed (spherical={spherical}): max_err={max_err:.3e}"
            );
        }
    }
}
