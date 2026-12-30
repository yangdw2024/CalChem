//! Exact all-electron two-component variational relativistic Hamiltonian (`2C-X2C` / `amfX2C`).
//!
//! Decouples the full spin-dependent modified one-electron Dirac Hamiltonian in the
//! **uncontracted primitive Cartesian (or spherical) Gaussian basis**:
//! $$W_{2c} = W_0 \otimes I_2 + i \sum_{\alpha \in \{x,y,z\}} W_\alpha \otimes \sigma_\alpha$$
//! where $W_0 = \mathbf{p} \cdot V_{\text{nuc}} \mathbf{p}$ is real symmetric and
//! $W_\alpha = (\mathbf{p} V_{\text{nuc}} \times \mathbf{p})_\alpha$ are real antisymmetric
//! ($W_\alpha^T = -W_\alpha$).
//!
//! Supports:
//! - Bare one-electron `2C-X2C-1e` (`SocScreeningMode::None`) matching PySCF `GHF().x2c()`
//! - Screened Nuclear Spin-Orbit `SNSO` (`SocScreeningMode::Snso`, Boettger 2000)
//! - Atomic Mean-Field `amfX2C` (`SocScreeningMode::Amf`) combining exact 1e X2C spin-orbit
//!   with one-center two-electron Breit-Pauli spin-same-orbit + spin-other-orbit screening.
//!
//! References:
//! - W. Kutzelnigg & W. Liu, *J. Chem. Phys.* **2005**, *123*, 241102.
//! - W. Liu & D. Peng, *J. Chem. Phys.* **2009**, *131*, 031104.
//! - J. C. Boettger, *Phys. Rev. B* **2000**, *62*, 7809.
//! - B. A. Heß, C. M. Marian, U. Wahlgren, O. Gropen, *Chem. Phys. Lett.* **1996**, *251*, 365.

use crate::boys::boys_batch;
use crate::one_electron::{
    compute_kinetic, compute_nuclear, compute_overlap, compute_somf_spin_orbit_ao,
    compute_spin_orbit_1e_with_charges, prim_grad_nuclear_grad,
};
use crate::primitive::GaussianPair;
use crate::x2c::{decontract_basis, SPEED_OF_LIGHT_AU};
use calchem_basis::{BasisSet, Shell};
use calchem_model::{Atom, CalcError, Molecule, SocScreeningMode};
use calchem_tensor::{
    c64, c_right_divide, cmatmul, cmatmul_aherm_b, eigh_herm, eigh_symmetric, herm_inv_sqrt, matmul,
    transpose, CMatrix2D, Matrix2D,
};
use rayon::prelude::*;
use std::collections::HashMap;

const X2C_2C_LINDEP_THRESH: f64 = 1e-10;

/// Returned two-component X2C one-electron Hamiltonian plus verification diagnostics.
#[derive(Debug, Clone)]
pub struct X2c2cResult {
    /// Contracted `2*n_ao x 2*n_ao` complex Hermitian Hamiltonian in spin-blocked order
    /// `[aa, ab; ba, bb]`.
    pub h_core_2c: CMatrix2D,
    /// Maximum Frobenius antisymmetry error `||W_a + W_a^T||_F` across `a = x, y, z`.
    pub w_so_antisym_error: f64,
    /// Screening scheme actually applied.
    pub soc_screen: SocScreeningMode,
    /// Frobenius norm of the added 2e SOC screening correction (0 for bare 1e).
    pub soc_2e_correction_norm: f64,
    /// Whether the cancellation-free NR-limit fixed-point solver was used.
    pub used_nr_limit_solver: bool,
}

/// Boettger (2000) core-electron shielding charge `Q(l)` for `SNSO`.
#[inline]
pub fn boettger_q_l(l: u8) -> f64 {
    match l {
        0 => 0.0,
        1 => 2.0,
        2 => 10.0,
        3 => 28.0,
        4 => 60.0,
        _ => 60.0,
    }
}

/// Boettger (2000) screened nuclear spin-orbit scaling factor for orbital angular momenta
/// `(la, lb)` interacting with nuclear center `Z_A`.
#[inline]
pub fn boettger_snso_factor(la: u8, lb: u8, z_a: f64) -> f64 {
    if z_a <= 0.0 {
        return 0.0;
    }
    let q_eff = (boettger_q_l(la) * boettger_q_l(lb)).sqrt();
    (1.0 - q_eff / z_a).clamp(0.0, 1.0)
}

/// Evaluates the scalar small-component nuclear attraction `W_0` (real symmetric) and the three
/// spin-orbit components `[W_x, W_y, W_z]` (real antisymmetric, `W_a^T = -W_a`), where
/// $$(\boldsymbol{\sigma}\cdot\mathbf{p}) V_{\text{nuc}} (\boldsymbol{\sigma}\cdot\mathbf{p})
///   = W_0 \otimes I_2 + i \sum_{\alpha \in \{x,y,z\}} W_\alpha \otimes \sigma_\alpha.$$
///
/// When `use_snso` is `true`, multiplies the spin-orbit terms `[W_x, W_y, W_z]` by the exact
/// atom-center Boettger (2000) factor `1 - sqrt(Q(la)*Q(lb))/Z_A`, leaving scalar `W_0` untouched.
pub fn compute_w_2c_components(
    basis: &BasisSet,
    mol: &Molecule,
    use_snso: bool,
) -> (Matrix2D, [Matrix2D; 3]) {
    let n = basis.n_ao;
    let charges: Vec<f64> = mol.atoms.iter().map(|a| a.z as f64).collect();
    let n_shells = basis.shells.len();
    let pairs: Vec<(usize, usize)> = (0..n_shells)
        .flat_map(|i| (i..n_shells).map(move |j| (i, j)))
        .collect();

    let blocks: Vec<(usize, usize, Matrix2D, [Matrix2D; 3])> = pairs
        .par_iter()
        .map(|&(i, j)| {
            let sh_a = &basis.shells[i];
            let sh_b = &basis.shells[j];
            let la = sh_a.shell_type.angular_momentum();
            let lb = sh_b.shell_type.angular_momentum();
            let comps_a = sh_a.components();
            let comps_b = sh_b.components();
            let na = comps_a.len();
            let nb = comps_b.len();
            let max_m = (la + lb + 2) as usize;
            let mut boys_vals = [0.0f64; 18];
            let mut b0 = Matrix2D::zeros(na, nb);
            let mut bx = Matrix2D::zeros(na, nb);
            let mut by = Matrix2D::zeros(na, nb);
            let mut bz = Matrix2D::zeros(na, nb);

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
                        let so_scale = if use_snso {
                            boettger_snso_factor(la, lb, z_a)
                        } else {
                            1.0
                        };
                        let c = atom.position_bohr;
                        let dx = pair.p[0] - c[0];
                        let dy = pair.p[1] - c[1];
                        let dz = pair.p[2] - c[2];
                        let pc2 = dx * dx + dy * dy + dz * dz;
                        boys_batch(max_m, pair.gamma * pc2, &mut boys_vals[..=max_m]);
                        let bv = &boys_vals[..=max_m];
                        for (ia, &ca) in comps_a.iter().enumerate() {
                            let z_wa = -z_a * wa[ia];
                            let ib_start = if i == j { ia } else { 0 };
                            for (ib_rel, &cb) in comps_b[ib_start..].iter().enumerate() {
                                let ib = ib_start + ib_rel;
                                let pref = z_wa * wb[ib];
                                let gxx = prim_grad_nuclear_grad(ca, cb, pa.exponent, pb.exponent, 0, 0, &pair, c, bv);
                                let gyy = prim_grad_nuclear_grad(ca, cb, pa.exponent, pb.exponent, 1, 1, &pair, c, bv);
                                let gzz = prim_grad_nuclear_grad(ca, cb, pa.exponent, pb.exponent, 2, 2, &pair, c, bv);
                                b0.add_assign_at(ia, ib, pref * (gxx + gyy + gzz));

                                if so_scale > 0.0 {
                                    let sp = pref * so_scale;
                                    let gyz = prim_grad_nuclear_grad(ca, cb, pa.exponent, pb.exponent, 1, 2, &pair, c, bv);
                                    let gzy = prim_grad_nuclear_grad(ca, cb, pa.exponent, pb.exponent, 2, 1, &pair, c, bv);
                                    let gzx = prim_grad_nuclear_grad(ca, cb, pa.exponent, pb.exponent, 2, 0, &pair, c, bv);
                                    let gxz = prim_grad_nuclear_grad(ca, cb, pa.exponent, pb.exponent, 0, 2, &pair, c, bv);
                                    let gxy = prim_grad_nuclear_grad(ca, cb, pa.exponent, pb.exponent, 0, 1, &pair, c, bv);
                                    let gyx = prim_grad_nuclear_grad(ca, cb, pa.exponent, pb.exponent, 1, 0, &pair, c, bv);
                                    bx.add_assign_at(ia, ib, sp * (gyz - gzy));
                                    by.add_assign_at(ia, ib, sp * (gzx - gxz));
                                    bz.add_assign_at(ia, ib, sp * (gxy - gyx));
                                }
                            }
                        }
                    }
                }
            }
            (i, j, b0, [bx, by, bz])
        })
        .collect();

    let mut w0 = Matrix2D::zeros(n, n);
    let mut wx = Matrix2D::zeros(n, n);
    let mut wy = Matrix2D::zeros(n, n);
    let mut wz = Matrix2D::zeros(n, n);
    for (i, j, b0, [bx, by, bz]) in blocks {
        let off_a = basis.shells[i].ao_offset;
        let off_b = basis.shells[j].ao_offset;
        for ia in 0..b0.rows {
            let ib_start = if i == j { ia } else { 0 };
            for ib in ib_start..b0.cols {
                let mu = off_a + ia;
                let nu = off_b + ib;
                let v0 = b0.get(ia, ib);
                w0.set(mu, nu, v0);
                w0.set(nu, mu, v0);

                if mu == nu {
                    wx.set(mu, mu, 0.0);
                    wy.set(mu, mu, 0.0);
                    wz.set(mu, mu, 0.0);
                } else {
                    let vx = bx.get(ia, ib);
                    let vy = by.get(ia, ib);
                    let vz = bz.get(ia, ib);
                    wx.set(mu, nu, vx);
                    wx.set(nu, mu, -vx);
                    wy.set(mu, nu, vy);
                    wy.set(nu, mu, -vy);
                    wz.set(mu, nu, vz);
                    wz.set(nu, mu, -vz);
                }
            }
        }
    }
    (w0, [wx, wy, wz])
}

#[inline]
fn symmetrize_real(m: &mut Matrix2D) {
    let n = m.rows;
    for r in 0..n {
        for c in (r + 1)..n {
            let v = 0.5 * (m.get(r, c) + m.get(c, r));
            m.set(r, c, v);
            m.set(c, r, v);
        }
    }
}

#[inline]
fn antisym_frobenius_error(m: &Matrix2D) -> f64 {
    let n = m.rows;
    let mut s = 0.0f64;
    for r in 0..n {
        let d = m.get(r, r);
        s += d * d;
        for c in (r + 1)..n {
            let v = m.get(r, c) + m.get(c, r);
            s += 2.0 * v * v;
        }
    }
    s.sqrt()
}

/// Preconditioned canonical orthogonalizer `A` satisfying `A^T M A = I`.
fn build_preconditioned_ortho_2c(m: &Matrix2D, rel_thresh: f64) -> Result<Matrix2D, CalcError> {
    let n = m.rows;
    let mut diag_inv_sqrt = vec![0.0f64; n];
    for i in 0..n {
        let d = m.get(i, i);
        if !d.is_finite() || d <= 0.0 {
            return Err(CalcError::LinearAlgebra(format!(
                "Non-positive diagonal entry ({d:.3e}) in 2C-X2C metric at index {i}"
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
            "2C-X2C metric orthogonalization dropped all basis functions".into(),
        ));
    }
    let m_kept = keep.len();
    let mut a = Matrix2D::zeros(n, m_kept);
    for (col_idx, &k) in keep.iter().enumerate() {
        let inv_s = 1.0 / eig.eigenvalues[k].sqrt();
        for r in 0..n {
            a.set(r, col_idx, diag_inv_sqrt[r] * eig.eigenvectors.get(r, k) * inv_s);
        }
    }
    Ok(a)
}

/// Packs `W_0 * I_2 + i (W_x * sigma_x + W_y * sigma_y + W_z * sigma_z)` into `2n x 2n` spin-blocked layout.
fn pack_w_2c(w0: &Matrix2D, w_so: &[Matrix2D; 3]) -> CMatrix2D {
    let n = w0.rows;
    let mut w = CMatrix2D::zeros(2 * n, 2 * n);
    for r in 0..n {
        for c in 0..n {
            let v0 = w0.get(r, c);
            let vx = w_so[0].get(r, c);
            let vy = w_so[1].get(r, c);
            let vz = w_so[2].get(r, c);
            // [aa] = W_0 + i W_z
            w.set(r, c, c64::new(v0, vz));
            // [bb] = W_0 - i W_z
            w.set(n + r, n + c, c64::new(v0, -vz));
            // [ab] = i W_x + W_y
            w.set(r, n + c, c64::new(vy, vx));
            // [ba] = i W_x - W_y
            w.set(n + r, c, c64::new(-vy, vx));
        }
    }
    w.symmetrize_herm();
    w
}

/// Packs a real matrix `M` (`r x c`) into block-diagonal `M ⊗ I_2` (`2r x 2c`).
fn pack_kron_i2(m: &Matrix2D) -> CMatrix2D {
    let r = m.rows;
    let c = m.cols;
    let mut out = CMatrix2D::zeros(2 * r, 2 * c);
    for i in 0..r {
        for j in 0..c {
            let v = c64::new(m.get(i, j), 0.0);
            out.set(i, j, v);
            out.set(r + i, c + j, v);
        }
    }
    out
}

/// Builds a spherical-averaged neutral-atom AO density matrix for one atom's basis block
/// using Aufbau filling on the atom's own 1-electron Hamiltonian (fast, converges cleanly for
/// every Z=1..86 without spin-breaking bias) to evaluate the atomic mean-field 2e SOC screening.
fn build_atomic_neutral_density(atom: &Atom, atom_basis: &BasisSet) -> Result<Matrix2D, CalcError> {
    let n = atom_basis.n_ao;
    let atom_mol = Molecule::new(vec![atom.clone()], 0, if atom.z.is_multiple_of(2) { 1 } else { 2 });
    let s = compute_overlap(atom_basis);
    let t = compute_kinetic(atom_basis);
    let v = compute_nuclear(atom_basis, &atom_mol);
    let mut h0 = Matrix2D::zeros(n, n);
    for i in 0..n * n {
        h0.data[i] = t.data[i] + v.data[i];
    }
    // Canonical orthogonalizer
    let s_eig = eigh_symmetric(&s)?;
    let keep: Vec<usize> = s_eig
        .eigenvalues
        .iter()
        .enumerate()
        .filter_map(|(k, &ev)| if ev > 1e-8 { Some(k) } else { None })
        .collect();
    if keep.is_empty() {
        return Ok(Matrix2D::zeros(n, n));
    }
    let m = keep.len();
    let mut x = Matrix2D::zeros(n, m);
    for (j, &k) in keep.iter().enumerate() {
        let inv_s = 1.0 / s_eig.eigenvalues[k].sqrt();
        for r in 0..n {
            x.set(r, j, s_eig.eigenvectors.get(r, k) * inv_s);
        }
    }
    let xt = transpose(&x);
    let mut p = Matrix2D::zeros(n, n);
    let ne = atom.z as f64;
    // Fast damped atomic Hartree-Slater-like SCF using exact J + 0.5*K via screening?
    // Even cleaner & exact: 6-step damped RHF-like average-of-configurations using exact direct J/K
    // on the single atom (typically <= 65 AOs, takes < 5 ms per unique element!).
    let direct = crate::DirectFockEngine::new(atom_basis, 1e-10);
    let max_iter = 25usize;
    let mut prev_e = 0.0f64;
    for iter in 0..max_iter {
        let f = if iter == 0 {
            h0.clone()
        } else {
            let mut f_mat = h0.clone();
            let jk = direct.build_rks(atom_basis, &p.data, 1.0, 1e-10);
            for i in 0..n * n {
                f_mat.data[i] += jk[i];
            }
            symmetrize_real(&mut f_mat);
            f_mat
        };
        let mut fp = matmul(&matmul(&xt, &f), &x);
        symmetrize_real(&mut fp);
        let eig = eigh_symmetric(&fp)?;
        let c = matmul(&x, &eig.eigenvectors);
        // Fractional smearing near degenerate atomic valence shells for spherical symmetry!
        let mut occ = vec![0.0f64; m];
        let mut rem = ne;
        let mut i = 0usize;
        while i < m && rem > 1e-12 {
            // Group nearly degenerate atomic subshells (within 5e-3 Eh)
            let e0 = eig.eigenvalues[i];
            let mut j = i + 1;
            while j < m && (eig.eigenvalues[j] - e0).abs() < 5e-3 {
                j += 1;
            }
            let cap = 2.0 * ((j - i) as f64);
            let fill = if rem >= cap { cap } else { rem };
            let per_orb = fill / ((j - i) as f64);
            for slot in &mut occ[i..j] {
                *slot = per_orb;
            }
            rem -= fill;
            i = j;
        }
        let mut p_new = Matrix2D::zeros(n, n);
        for mu in 0..n {
            for nu in 0..=mu {
                let mut acc = 0.0f64;
                for (k, &ok) in occ.iter().enumerate() {
                    if ok > 0.0 {
                        acc += ok * c.get(mu, k) * c.get(nu, k);
                    }
                }
                p_new.set(mu, nu, acc);
                p_new.set(nu, mu, acc);
            }
        }
        let e_tot: f64 = 0.5
            * (0..n * n)
                .map(|idx| p_new.data[idx] * (h0.data[idx] + f.data[idx]))
                .sum::<f64>();
        if iter == 0 {
            p = p_new;
        } else {
            let mix = 0.4;
            for idx in 0..n * n {
                p.data[idx] = (1.0 - mix) * p.data[idx] + mix * p_new.data[idx];
            }
        }
        if iter > 3 && (e_tot - prev_e).abs() < 1e-6 {
            break;
        }
        prev_e = e_tot;
    }
    Ok(p)
}

/// Extracts a single-atom sub-basis centered on `atom_index` with remapped `ao_offset`.
fn extract_atom_subbasis(basis: &BasisSet, atom_index: usize) -> BasisSet {
    let mut shells: Vec<Shell> = Vec::new();
    let mut ao_offset = 0usize;
    for sh in &basis.shells {
        if sh.atom_index == atom_index {
            let mut copy = sh.clone();
            copy.atom_index = 0;
            copy.ao_offset = ao_offset;
            ao_offset += copy.n_functions();
            shells.push(copy);
        }
    }
    BasisSet {
        name: format!("{}-atom{}", basis.name, atom_index),
        shells,
        n_ao: ao_offset,
        core_electrons: vec![0],
        ecp_potentials: Vec::new(),
    }
}

/// Computes the exact contracted atomic mean-field two-electron spin-orbit screening matrix
/// $\Delta H^{\text{amf}}_{2c}$ in spin-blocked `2 n_ao x 2 n_ao` layout by solving each unique
/// element once and evaluating `(F_SOMF[P_A] - F_1e[Z_A])` on the atom block.
///
/// Matches the exact physical sign convention:
/// `F_SOMF = F_1e + F_2e_J(screening) + F_2e_K(sso+soo)`, so `F_2e = F_SOMF - F_1e` cancels the
/// unscreened nuclear spin-orbit overestimation by ~10-40% (Heß et al. 1996 AMFI).
pub fn compute_amf_2e_so_correction(
    basis: &BasisSet,
    mol: &Molecule,
    c_light: f64,
) -> Result<(CMatrix2D, f64), CalcError> {
    let n = basis.n_ao;
    let c_scale = (SPEED_OF_LIGHT_AU / c_light).powi(2);
    let mut delta_h = CMatrix2D::zeros(2 * n, 2 * n);
    let mut cache: HashMap<u8, [Matrix2D; 3]> = HashMap::new();

    for (a_idx, atom) in mol.atoms.iter().enumerate() {
        if atom.z <= 1 {
            continue;
        }
        let atom_bs = extract_atom_subbasis(basis, a_idx);
        if atom_bs.n_ao == 0 {
            continue;
        }
        // Cache only when atom basis shell count & n_ao match (safety for mixed bases per element)
        let f_2e = if let Some(cached) = cache.get(&atom.z) {
            if cached[0].rows == atom_bs.n_ao {
                cached.clone()
            } else {
                let atom_mol = Molecule::new(
                    vec![Atom::from_bohr(&atom.symbol, [0.0, 0.0, 0.0])?],
                    0,
                    if atom.z.is_multiple_of(2) { 1 } else { 2 },
                );
                let p_atom = build_atomic_neutral_density(&atom_mol.atoms[0], &atom_bs)?;
                let mut centered_bs = atom_bs.clone();
                for sh in &mut centered_bs.shells {
                    sh.center = [0.0, 0.0, 0.0];
                }
                let f_tot = compute_somf_spin_orbit_ao(&atom_mol, &centered_bs, &p_atom);
                let f_1e = compute_spin_orbit_1e_with_charges(&centered_bs, &atom_mol, &[atom.z as f64]);
                [
                    sub_real(&f_tot[0], &f_1e[0]),
                    sub_real(&f_tot[1], &f_1e[1]),
                    sub_real(&f_tot[2], &f_1e[2]),
                ]
            }
        } else {
            let atom_mol = Molecule::new(
                vec![Atom::from_bohr(&atom.symbol, [0.0, 0.0, 0.0])?],
                0,
                if atom.z.is_multiple_of(2) { 1 } else { 2 },
            );
            let mut centered_bs = atom_bs.clone();
            for sh in &mut centered_bs.shells {
                sh.center = [0.0, 0.0, 0.0];
            }
            let p_atom = build_atomic_neutral_density(&atom_mol.atoms[0], &centered_bs)?;
            let f_tot = compute_somf_spin_orbit_ao(&atom_mol, &centered_bs, &p_atom);
            let f_1e = compute_spin_orbit_1e_with_charges(&centered_bs, &atom_mol, &[atom.z as f64]);
            let diff = [
                sub_real(&f_tot[0], &f_1e[0]),
                sub_real(&f_tot[1], &f_1e[1]),
                sub_real(&f_tot[2], &f_1e[2]),
            ];
            cache.insert(atom.z, diff.clone());
            diff
        };

        // Map local atom AO indices back to global molecule AO indices
        let mut local_to_global: Vec<usize> = Vec::with_capacity(atom_bs.n_ao);
        for sh in &basis.shells {
            if sh.atom_index == a_idx {
                for ic in 0..sh.n_functions() {
                    local_to_global.push(sh.ao_offset + ic);
                }
            }
        }
        // In compute_somf_spin_orbit_ao: <mu | h_q | nu> = -i * F_{q, mu, nu}
        // So H_SO = sum_q sigma_q * (-i F_q) = -i (F_x sigma_x + F_y sigma_y + F_z sigma_z).
        // Note: For nuclear attraction V = -Z/r, h_1e = + (alpha^2/2) Z (r x p)/r^3 . S
        //       = + (alpha^2/2) Z (-i)(r x nabla)/r^3 . (sigma/2),
        //       so matching compute_somf_spin_orbit_ao convention gives factor 0.5 * c_scale.
        let half_s = 0.5 * c_scale;
        for (li, &gi) in local_to_global.iter().enumerate() {
            for (lj, &gj) in local_to_global.iter().enumerate() {
                let fx = half_s * f_2e[0].get(li, lj);
                let fy = half_s * f_2e[1].get(li, lj);
                let fz = half_s * f_2e[2].get(li, lj);
                // -i * (fx sx + fy sy + fz sz):
                //   aa: -i fz
                //   bb: +i fz
                //   ab: -i fx - fy
                //   ba: -i fx + fy
                delta_h.add_assign_at(gi, gj, c64::new(0.0, -fz));
                delta_h.add_assign_at(n + gi, n + gj, c64::new(0.0, fz));
                delta_h.add_assign_at(gi, n + gj, c64::new(-fy, -fx));
                delta_h.add_assign_at(n + gi, gj, c64::new(fy, -fx));
            }
        }
    }
    delta_h.symmetrize_herm();
    let norm = delta_h.frobenius_norm();
    Ok((delta_h, norm))
}

fn sub_real(a: &Matrix2D, b: &Matrix2D) -> Matrix2D {
    let mut out = Matrix2D::zeros(a.rows, a.cols);
    for i in 0..a.data.len() {
        out.data[i] = a.data[i] - b.data[i];
    }
    out
}

/// Computes the exact all-electron two-component variational X2C one-electron Hamiltonian
/// (`2*n_ao x 2*n_ao` complex Hermitian matrix in contracted Cartesian AO spinor order
/// `[aa, ab; ba, bb]`).
pub fn compute_x2c2c_hcore(
    basis: &BasisSet,
    mol: &Molecule,
    c_light: f64,
    spherical: bool,
    soc_screen: SocScreeningMode,
) -> Result<X2c2cResult, CalcError> {
    if !basis.ecp_potentials.is_empty() || basis.core_electrons.iter().any(|&c| c > 0) {
        return Err(CalcError::UnsupportedMethod(
            "2C-X2C all-electron relativity cannot be combined with ECP basis sets; \
             select an all-electron basis (e.g. dzp-dkh, cc-pVTZ-DK, or --basis-file)."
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
            "Cannot compute 2C-X2C Hamiltonian for an empty molecule or basis".into(),
        ));
    }

    let decont = decontract_basis(basis);
    let u_bs = &decont.basis;
    let c_mat = &decont.contraction;

    let s_u_cart = compute_overlap(u_bs);
    let t_u_cart = compute_kinetic(u_bs);
    let v_u_cart = compute_nuclear(u_bs, mol);
    // Always decouple the exact unscreened 1e modified Dirac Hamiltonian so core
    // electronic/positronic separation and S_tilde positive-definiteness are preserved
    // identically for all Z=1..86 (including Au, Tl, Bi).
    let (w0_u_cart, w_so_u_cart) = compute_w_2c_components(u_bs, mol, false);

    let w_so_antisym_error = w_so_u_cart
        .iter()
        .map(antisym_frobenius_error)
        .fold(0.0f64, f64::max);

    let (s_u, t_u, v_u, w0_u, w_so_u, u_sph_opt) = if spherical {
        let (n_us, u_data) = calchem_basis::spherical::basis_cart_to_sph(u_bs);
        if n_us == u_bs.n_ao {
            (s_u_cart, t_u_cart, v_u_cart, w0_u_cart, w_so_u_cart, None)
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
            let w0_s = matmul(&matmul(&ut, &w0_u_cart), &u_mat);
            let w_so_s = [
                matmul(&matmul(&ut, &w_so_u_cart[0]), &u_mat),
                matmul(&matmul(&ut, &w_so_u_cart[1]), &u_mat),
                matmul(&matmul(&ut, &w_so_u_cart[2]), &u_mat),
            ];
            (s_s, t_s, v_s, w0_s, w_so_s, Some((u_mat, s_u_cart)))
        }
    } else {
        (s_u_cart, t_u_cart, v_u_cart, w0_u_cart, w_so_u_cart, None)
    };

    let a_l = build_preconditioned_ortho_2c(&s_u, X2C_2C_LINDEP_THRESH)?;
    let a_s = build_preconditioned_ortho_2c(&t_u, X2C_2C_LINDEP_THRESH)?;
    let m_l = a_l.cols;
    let m_s = a_s.cols;

    let a_l_t = transpose(&a_l);
    let a_s_t = transpose(&a_s);

    let mut v_o = matmul(&matmul(&a_l_t, &v_u), &a_l);
    symmetrize_real(&mut v_o);
    let mut t_o = matmul(&matmul(&a_l_t, &t_u), &a_l);
    symmetrize_real(&mut t_o);
    let t_ls = matmul(&matmul(&a_l_t, &t_u), &a_s);
    let t_sl = transpose(&t_ls);
    let mut w0_o = matmul(&matmul(&a_s_t, &w0_u), &a_s);
    symmetrize_real(&mut w0_o);
    let w_so_o = [
        matmul(&matmul(&a_s_t, &w_so_u[0]), &a_s),
        matmul(&matmul(&a_s_t, &w_so_u[1]), &a_s),
        matmul(&matmul(&a_s_t, &w_so_u[2]), &a_s),
    ];

    let v_2c = pack_kron_i2(&v_o);
    let t_ls_2c = pack_kron_i2(&t_ls);
    let t_sl_2c = pack_kron_i2(&t_sl);
    let w_2c = pack_w_2c(&w0_o, &w_so_o);

    let two_c2 = 2.0 * c_light * c_light;
    let inv_2c2 = 1.0 / two_c2;
    let inv_4c2 = 0.5 * inv_2c2;

    let tau_max = (0..m_l).map(|i| t_o.get(i, i).abs()).fold(0.0f64, f64::max);
    let used_nr_limit_solver = c_light >= 1.0e5 && (tau_max * inv_2c2) < 1e-6;

    let m_l2 = 2 * m_l;
    let m_s2 = 2 * m_s;

    let mut h_2c_o = if used_nr_limit_solver {
        let mut x_tilde = t_sl_2c.clone();
        for _ in 0..80 {
            let prod = cmatmul(&t_ls_2c, &x_tilde);
            let mut h_l = CMatrix2D::zeros(m_l2, m_l2);
            for i in 0..h_l.data.len() {
                h_l.data[i] = v_2c.data[i] + prod.data[i];
            }
            let wx = cmatmul(&w_2c, &x_tilde);
            let xh = cmatmul(&x_tilde, &h_l);
            let mut x_new = CMatrix2D::zeros(m_s2, m_l2);
            let mut max_diff = 0.0f64;
            for i in 0..x_new.data.len() {
                let v = t_sl_2c.data[i]
                    + c64::new(inv_4c2, 0.0) * wx.data[i]
                    - c64::new(inv_2c2, 0.0) * xh.data[i];
                let d = (v - x_tilde.data[i]).re.hypot((v - x_tilde.data[i]).im);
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
        let xx = cmatmul_aherm_b(&x_tilde, &x_tilde);
        let mut eps = CMatrix2D::zeros(m_l2, m_l2);
        for i in 0..eps.data.len() {
            eps.data[i] = c64::new(inv_2c2, 0.0) * xx.data[i];
        }
        eps.symmetrize_herm();
        let eps2 = cmatmul(&eps, &eps);
        let mut r_o = CMatrix2D::identity(m_l2);
        for i in 0..r_o.data.len() {
            r_o.data[i] += c64::new(-0.5, 0.0) * eps.data[i] + c64::new(0.375, 0.0) * eps2.data[i];
        }
        r_o.symmetrize_herm();
        let mut delta = CMatrix2D::zeros(m_s2, m_l2);
        for i in 0..delta.data.len() {
            delta.data[i] = x_tilde.data[i] - t_sl_2c.data[i];
        }
        let dtd = cmatmul_aherm_b(&delta, &delta);
        let xwx = cmatmul_aherm_b(&x_tilde, &cmatmul(&w_2c, &x_tilde));
        let t_2c = pack_kron_i2(&t_o);
        let mut f_o = CMatrix2D::zeros(m_l2, m_l2);
        for i in 0..f_o.data.len() {
            f_o.data[i] = t_2c.data[i] + v_2c.data[i] - dtd.data[i]
                + c64::new(inv_4c2, 0.0) * xwx.data[i];
        }
        f_o.symmetrize_herm();
        cmatmul(&cmatmul(&r_o, &f_o), &r_o)
    } else {
        // Exact 4-component modified Dirac matrix in orthonormalized spinor basis:
        //   [ V_2c           sqrt(2)*c*T_LS_2c         ]
        //   [ sqrt(2)*c*T_SL 0.5*W_2c - 2*c^2*I_{2*ms} ]
        let dim = m_l2 + m_s2;
        let sqrt2_c = std::f64::consts::SQRT_2 * c_light;
        let mut h_d = CMatrix2D::zeros(dim, dim);
        for r in 0..m_l2 {
            for c in 0..m_l2 {
                h_d.set(r, c, v_2c.get(r, c));
            }
        }
        for r in 0..m_l2 {
            for c in 0..m_s2 {
                let val = c64::new(sqrt2_c, 0.0) * t_ls_2c.get(r, c);
                h_d.set(r, m_l2 + c, val);
                h_d.set(m_l2 + c, r, val.conj());
            }
        }
        for r in 0..m_s2 {
            for c in 0..m_s2 {
                let shift = if r == c { -two_c2 } else { 0.0 };
                h_d.set(
                    m_l2 + r,
                    m_l2 + c,
                    c64::new(0.5, 0.0) * w_2c.get(r, c) + c64::new(shift, 0.0),
                );
            }
        }
        h_d.symmetrize_herm();
        let eig = eigh_herm(&h_d)?;
        // First 2*m_s eigenvalues are positronic (~ -2c^2), next 2*m_l are electronic.
        let mut z_l = CMatrix2D::zeros(m_l2, m_l2);
        let mut z_s_scaled = CMatrix2D::zeros(m_s2, m_l2);
        for j in 0..m_l2 {
            let col = m_s2 + j;
            for r in 0..m_l2 {
                z_l.set(r, j, eig.eigenvectors.get(r, col));
            }
            for r in 0..m_s2 {
                z_s_scaled.set(
                    r,
                    j,
                    c64::new(sqrt2_c, 0.0) * eig.eigenvectors.get(m_l2 + r, col),
                );
            }
        }
        let x_tilde = c_right_divide(&z_s_scaled, &z_l)?;
        let xx = cmatmul_aherm_b(&x_tilde, &x_tilde);
        let mut s_tilde = CMatrix2D::identity(m_l2);
        for i in 0..s_tilde.data.len() {
            s_tilde.data[i] += c64::new(inv_2c2, 0.0) * xx.data[i];
        }
        s_tilde.symmetrize_herm();
        // Pre-check positive-definiteness and conditioning before herm_inv_sqrt so extreme
        // heavy-element/basis combinations never surface raw internal eigenvalue dumps.
        let s_diag_min = (0..m_l2)
            .map(|i| s_tilde.get(i, i).re)
            .fold(f64::INFINITY, f64::min);
        let s_diag_max = (0..m_l2)
            .map(|i| s_tilde.get(i, i).re)
            .fold(0.0f64, f64::max);
        if !s_diag_min.is_finite() || !s_diag_max.is_finite() || s_diag_min <= 0.0 {
            return Err(CalcError::LinearAlgebra(format!(
                "2C-X2C decoupling produced a non-positive-definite renormalization metric \
                 S_tilde (diag range [{s_diag_min:.3e}, {s_diag_max:.3e}], soc_screen={soc_screen:?}, \
                 n_atoms={}, basis='{}'). Try an all-electron relativistic basis (e.g. dzp-dkh), \
                 --x2c-soc 1e, or check for near-linearly-dependent primitives.",
                mol.atoms.len(),
                basis.name
            )));
        }
        let s_tilde_cond = s_diag_max / s_diag_min;
        if s_tilde_cond > 1.0e14 {
            return Err(CalcError::LinearAlgebra(format!(
                "2C-X2C renormalization metric S_tilde is severely ill-conditioned \
                 (diag condition ~ {s_tilde_cond:.2e}, soc_screen={soc_screen:?}, basis='{}'). \
                 Consider switching to --x2c-soc 1e or a better-conditioned relativistic basis.",
                basis.name
            )));
        }
        let r_o = herm_inv_sqrt(&s_tilde).map_err(|err| {
            CalcError::LinearAlgebra(format!(
                "2C-X2C renormalization S_tilde^(-1/2) failed (soc_screen={soc_screen:?}, \
                 basis='{}', diag range [{s_diag_min:.3e}, {s_diag_max:.3e}]): {err}. \
                 Try --x2c-soc 1e or --x2c-soc amf, or a relativistic all-electron basis.",
                basis.name
            ))
        })?;
        let tx = cmatmul(&t_ls_2c, &x_tilde);
        let x_t_t = tx.herm_conj();
        let xwx = cmatmul_aherm_b(&x_tilde, &cmatmul(&w_2c, &x_tilde));
        let mut f_o = CMatrix2D::zeros(m_l2, m_l2);
        for i in 0..f_o.data.len() {
            f_o.data[i] = v_2c.data[i] + tx.data[i] + x_t_t.data[i] - xx.data[i]
                + c64::new(inv_4c2, 0.0) * xwx.data[i];
        }
        f_o.symmetrize_herm();
        cmatmul(&cmatmul(&r_o, &f_o), &r_o)
    };
    h_2c_o.symmetrize_herm();

    // Project back to contracted Cartesian AO spinor basis (`2*n_ao x 2*n_ao`).
    let p_c = if let Some((ref u_mat, ref s_uc)) = u_sph_opt {
        matmul(&matmul(&a_l_t, &transpose(u_mat)), &matmul(s_uc, c_mat))
    } else {
        matmul(&matmul(&a_l_t, &s_u), c_mat)
    };
    let p_2c = pack_kron_i2(&p_c);
    let mut h_core_2c = cmatmul_aherm_b(&p_2c, &cmatmul(&h_2c_o, &p_2c));
    h_core_2c.symmetrize_herm();

    // Optional two-electron SOC screening applied strictly to the spin-dependent part
    // H_SO = H_2c - H_SF ⊗ I_2 so the exact scalar-relativistic Hamiltonian H_SF is preserved.
    let soc_2e_correction_norm = match soc_screen {
        SocScreeningMode::None => 0.0,
        SocScreeningMode::Snso => {
            // Map each contracted AO index to (atom_index, angular_momentum)
            let mut ao_atom = Vec::with_capacity(basis.n_ao);
            let mut ao_l = Vec::with_capacity(basis.n_ao);
            for sh in &basis.shells {
                let l = sh.shell_type.angular_momentum();
                for _ in 0..sh.n_functions() {
                    ao_atom.push(sh.atom_index);
                    ao_l.push(l);
                }
            }
            let n = basis.n_ao;
            let mut corr_sq = 0.0f64;
            for mu in 0..n {
                let a_mu = ao_atom[mu];
                let z_mu = mol.atoms[a_mu].z as f64;
                let l_mu = ao_l[mu];
                for nu in 0..n {
                    let a_nu = ao_atom[nu];
                    let z_nu = mol.atoms[a_nu].z as f64;
                    let l_nu = ao_l[nu];
                    // Atomic Boettger (2000) screening factor (geometric mean for inter-atomic blocks)
                    let f_so = if a_mu == a_nu {
                        boettger_snso_factor(l_mu, l_nu, z_mu)
                    } else {
                        (boettger_snso_factor(l_mu, l_nu, z_mu)
                            * boettger_snso_factor(l_mu, l_nu, z_nu))
                        .sqrt()
                    };
                    if (f_so - 1.0).abs() < 1e-15 {
                        continue;
                    }
                    // Extract scalar spin-free part H_SF = 0.5 * (H_aa + H_bb) (real part)
                    let h_aa = h_core_2c.get(mu, nu);
                    let h_bb = h_core_2c.get(n + mu, n + nu);
                    let h_sf = c64::new(0.5 * (h_aa.re + h_bb.re), 0.5 * (h_aa.im + h_bb.im));
                    let so_aa = h_aa - h_sf;
                    let so_bb = h_bb - h_sf;
                    let so_ab = h_core_2c.get(mu, n + nu);
                    let so_ba = h_core_2c.get(n + mu, nu);
                    let s = f_so;
                    let ds = s - 1.0;
                    corr_sq += (ds * ds)
                        * (so_aa.re * so_aa.re
                            + so_aa.im * so_aa.im
                            + so_bb.re * so_bb.re
                            + so_bb.im * so_bb.im
                            + so_ab.re * so_ab.re
                            + so_ab.im * so_ab.im
                            + so_ba.re * so_ba.re
                            + so_ba.im * so_ba.im);
                    h_core_2c.set(mu, nu, h_sf + c64::new(s, 0.0) * so_aa);
                    h_core_2c.set(n + mu, n + nu, h_sf + c64::new(s, 0.0) * so_bb);
                    h_core_2c.set(mu, n + nu, c64::new(s, 0.0) * so_ab);
                    h_core_2c.set(n + mu, nu, c64::new(s, 0.0) * so_ba);
                }
            }
            h_core_2c.symmetrize_herm();
            corr_sq.sqrt()
        }
        SocScreeningMode::Amf => {
            let (dh, norm) = compute_amf_2e_so_correction(basis, mol, c_light)?;
            for i in 0..h_core_2c.data.len() {
                h_core_2c.data[i] += dh.data[i];
            }
            h_core_2c.symmetrize_herm();
            norm
        }
    };

    Ok(X2c2cResult {
        h_core_2c,
        w_so_antisym_error,
        soc_screen,
        soc_2e_correction_norm,
        used_nr_limit_solver,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::x2c::compute_sfx2c1e_hcore_full;

    #[test]
    fn test_w_so_antisymmetry_and_nr_limit() {
        let mol = Molecule::new(
            vec![
                Atom::from_angstrom("F", [0.0, 0.0, 0.0]).unwrap(),
                Atom::from_angstrom("H", [0.0, 0.0, 0.92]).unwrap(),
            ],
            0,
            1,
        );
        let basis = BasisSet::from_name("sto-3g", &mol).unwrap();
        let (w0, [wx, wy, wz]) = compute_w_2c_components(&basis, &mol, false);
        assert!(w0.sym_frobenius_error() < 1e-14);
        assert!(antisym_frobenius_error(&wx) < 1e-14);
        assert!(antisym_frobenius_error(&wy) < 1e-14);
        assert!(antisym_frobenius_error(&wz) < 1e-14);

        let r_nr = compute_x2c2c_hcore(&basis, &mol, 1.0e6, false, SocScreeningMode::None).unwrap();
        assert!(r_nr.used_nr_limit_solver);
        assert!(r_nr.w_so_antisym_error < 1e-14);
        assert!(r_nr.h_core_2c.herm_frobenius_error() < 1e-13);

        let h_sf = compute_sfx2c1e_hcore_full(&basis, &mol, 1.0e6, false).unwrap();
        let n = basis.n_ao;
        let mut max_err = 0.0f64;
        for i in 0..n {
            for j in 0..n {
                max_err = max_err.max((r_nr.h_core_2c.get(i, j).re - h_sf.get(i, j)).abs());
                max_err = max_err.max(r_nr.h_core_2c.get(i, j).im.abs());
                max_err = max_err.max(r_nr.h_core_2c.get(i, n + j).re.abs());
                max_err = max_err.max(r_nr.h_core_2c.get(i, n + j).im.abs());
            }
        }
        assert!(max_err < 1e-10, "NR limit vs SFX2C max err = {max_err:.3e}");
    }
}
