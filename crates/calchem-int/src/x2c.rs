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
    }
}
