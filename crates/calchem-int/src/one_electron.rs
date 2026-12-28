use crate::boys::boys_batch;
use crate::primitive::{kinetic_primitive, nuclear_vrr, overlap_primitive, GaussianPair};
use calchem_basis::{BasisSet, Shell};
use calchem_model::Molecule;
use calchem_tensor::Matrix2D;

pub fn shell_overlap_block(sh_a: &Shell, sh_b: &Shell) -> Matrix2D {
    let comps_a = sh_a.components();
    let comps_b = sh_b.components();
    let mut block = Matrix2D::zeros(comps_a.len(), comps_b.len());

    for (ia, &ca) in comps_a.iter().enumerate() {
        let a_i32 = ca.map(|v| v as i32);
        for (ib, &cb) in comps_b.iter().enumerate() {
            let b_i32 = cb.map(|v| v as i32);
            let mut sum = 0.0;
            for (pa_idx, pa) in sh_a.primitives.iter().enumerate() {
                let norm_a = sh_a.primitive_norm_for(pa_idx, ca);
                for (pb_idx, pb) in sh_b.primitives.iter().enumerate() {
                    let norm_b = sh_b.primitive_norm_for(pb_idx, cb);
                    let pair =
                        GaussianPair::new(pa.exponent, sh_a.center, pb.exponent, sh_b.center);
                    let s = overlap_primitive(a_i32, b_i32, &pair);
                    sum += pa.coeff * pb.coeff * norm_a * norm_b * s;
                }
            }
            block.set(ia, ib, sum);
        }
    }
    block
}

pub fn shell_kinetic_block(sh_a: &Shell, sh_b: &Shell) -> Matrix2D {
    let comps_a = sh_a.components();
    let comps_b = sh_b.components();
    let mut block = Matrix2D::zeros(comps_a.len(), comps_b.len());

    for (ia, &ca) in comps_a.iter().enumerate() {
        let a_i32 = ca.map(|v| v as i32);
        for (ib, &cb) in comps_b.iter().enumerate() {
            let b_i32 = cb.map(|v| v as i32);
            let mut sum = 0.0;
            for (pa_idx, pa) in sh_a.primitives.iter().enumerate() {
                let norm_a = sh_a.primitive_norm_for(pa_idx, ca);
                for (pb_idx, pb) in sh_b.primitives.iter().enumerate() {
                    let norm_b = sh_b.primitive_norm_for(pb_idx, cb);
                    let pair =
                        GaussianPair::new(pa.exponent, sh_a.center, pb.exponent, sh_b.center);
                    let t = kinetic_primitive(a_i32, b_i32, pb.exponent, &pair);
                    sum += pa.coeff * pb.coeff * norm_a * norm_b * t;
                }
            }
            block.set(ia, ib, sum);
        }
    }
    block
}

pub fn shell_nuclear_block(sh_a: &Shell, sh_b: &Shell, mol: &Molecule) -> Matrix2D {
    let charges: Vec<f64> = mol.atoms.iter().map(|a| a.z as f64).collect();
    shell_nuclear_block_with_charges(sh_a, sh_b, mol, &charges)
}

pub fn shell_nuclear_block_with_charges(
    sh_a: &Shell,
    sh_b: &Shell,
    mol: &Molecule,
    charges: &[f64],
) -> Matrix2D {
    let comps_a = sh_a.components();
    let comps_b = sh_b.components();
    let na = comps_a.len();
    let nb = comps_b.len();
    let max_m = (sh_a.shell_type.angular_momentum() + sh_b.shell_type.angular_momentum()) as usize;
    let mut boys_vals = [0.0f64; 16];
    let mut block = Matrix2D::zeros(na, nb);

    for (pa_idx, pa) in sh_a.primitives.iter().enumerate() {
        let mut wa = [0.0f64; 15];
        for (ia, &ca) in comps_a.iter().enumerate() {
            wa[ia] = pa.coeff * sh_a.primitive_norm_for(pa_idx, ca);
        }
        for (pb_idx, pb) in sh_b.primitives.iter().enumerate() {
            let pair = GaussianPair::new(pa.exponent, sh_a.center, pb.exponent, sh_b.center);
            if pair.kab < 1e-18 {
                continue;
            }
            let mut wb = [0.0f64; 15];
            for (ib, &cb) in comps_b.iter().enumerate() {
                wb[ib] = pb.coeff * sh_b.primitive_norm_for(pb_idx, cb);
            }
            for (atom, &z_eff) in mol.atoms.iter().zip(charges.iter()) {
                if z_eff == 0.0 {
                    continue;
                }
                let c = atom.position_bohr;
                let dx = pair.p[0] - c[0];
                let dy = pair.p[1] - c[1];
                let dz = pair.p[2] - c[2];
                let pc2 = dx * dx + dy * dy + dz * dz;
                boys_batch(max_m, pair.gamma * pc2, &mut boys_vals[..=max_m]);
                for (ia, &ca) in comps_a.iter().enumerate() {
                    let z_wa = z_eff * wa[ia];
                    for (ib, &cb) in comps_b.iter().enumerate() {
                        let v = nuclear_vrr(ca, cb, 0, &pair, c, &boys_vals[..=max_m]);
                        block.add_assign_at(ia, ib, -z_wa * wb[ib] * v);
                    }
                }
            }
        }
    }
    block
}

pub fn compute_overlap(basis: &BasisSet) -> Matrix2D {
    let mut s_mat = Matrix2D::zeros(basis.n_ao, basis.n_ao);
    for sh_a in &basis.shells {
        for sh_b in &basis.shells {
            let block = shell_overlap_block(sh_a, sh_b);
            for ia in 0..block.rows {
                for ib in 0..block.cols {
                    s_mat.set(sh_a.ao_offset + ia, sh_b.ao_offset + ib, block.get(ia, ib));
                }
            }
        }
    }
    s_mat
}

/// Computes the rectangular AO overlap matrix $S_{AB,\mu\nu} = \langle \phi_\mu^{(A)} | \phi_\nu^{(B)} \rangle$
/// between two arbitrary basis sets (e.g., consecutive geometry optimization steps or monomer/dimer fragments).
pub fn compute_cross_overlap(basis_a: &BasisSet, basis_b: &BasisSet) -> Matrix2D {
    let mut s_mat = Matrix2D::zeros(basis_a.n_ao, basis_b.n_ao);
    for sh_a in &basis_a.shells {
        for sh_b in &basis_b.shells {
            let block = shell_overlap_block(sh_a, sh_b);
            for ia in 0..block.rows {
                for ib in 0..block.cols {
                    s_mat.set(sh_a.ao_offset + ia, sh_b.ao_offset + ib, block.get(ia, ib));
                }
            }
        }
    }
    s_mat
}

pub fn compute_kinetic(basis: &BasisSet) -> Matrix2D {
    let mut t_mat = Matrix2D::zeros(basis.n_ao, basis.n_ao);
    for sh_a in &basis.shells {
        for sh_b in &basis.shells {
            let block = shell_kinetic_block(sh_a, sh_b);
            for ia in 0..block.rows {
                for ib in 0..block.cols {
                    t_mat.set(sh_a.ao_offset + ia, sh_b.ao_offset + ib, block.get(ia, ib));
                }
            }
        }
    }
    t_mat
}

pub fn compute_nuclear(basis: &BasisSet, mol: &Molecule) -> Matrix2D {
    let charges: Vec<f64> = (0..mol.atoms.len())
        .map(|i| basis.effective_nuclear_charge(mol, i))
        .collect();
    let mut v_mat = Matrix2D::zeros(basis.n_ao, basis.n_ao);
    use rayon::prelude::*;
    let rows: Vec<_> = basis.shells.par_iter().enumerate().map(|(i, a)| {
        basis.shells[..=i].iter().map(|b| shell_nuclear_block_with_charges(a,b,mol,&charges))
            .collect::<Vec<_>>()
    }).collect();
    for (i,row) in rows.into_iter().enumerate() {
        for (j,block) in row.into_iter().enumerate() {
            for ia in 0..block.rows {
                for ib in 0..block.cols {
                    let u = basis.shells[i].ao_offset+ia;
                    let v = basis.shells[j].ao_offset+ib;
                    v_mat.set(u,v,block.get(ia,ib));
                    v_mat.set(v,u,block.get(ia,ib));
                }
            }
        }
    }
    v_mat
}

/// Validates external MM point charges against finiteness and minimum distance to QM nuclei.
pub fn validate_point_charges(
    mol: &Molecule,
    charges: &[calchem_model::PointCharge],
) -> Result<(), calchem_model::CalcError> {
    for (m_idx, pc) in charges.iter().enumerate() {
        if !pc.position_bohr.iter().all(|v| v.is_finite()) || !pc.charge.is_finite() {
            return Err(calchem_model::CalcError::InvalidMolecule(format!(
                "Point charge {m_idx} has non-finite position or charge"
            )));
        }
        for (a_idx, atom) in mol.atoms.iter().enumerate() {
            let dx = atom.position_bohr[0] - pc.position_bohr[0];
            let dy = atom.position_bohr[1] - pc.position_bohr[1];
            let dz = atom.position_bohr[2] - pc.position_bohr[2];
            let r = (dx * dx + dy * dy + dz * dz).sqrt();
            if r < 1e-3 {
                return Err(calchem_model::CalcError::InvalidMolecule(format!(
                    "Point charge {m_idx} is too close to QM atom {a_idx} (r = {r:.3e} Bohr < 1e-3 Bohr)"
                )));
            }
        }
    }
    Ok(())
}

/// Computes the shell block of the electrostatic-embedding MM point-charge potential:
/// `V_MM(r) = -sum_M q_M / |r - R_M|`.
pub fn shell_point_charge_block(
    sh_a: &Shell,
    sh_b: &Shell,
    charges: &[calchem_model::PointCharge],
) -> Matrix2D {
    let comps_a = sh_a.components();
    let comps_b = sh_b.components();
    let na = comps_a.len();
    let nb = comps_b.len();
    let max_m = (sh_a.shell_type.angular_momentum() + sh_b.shell_type.angular_momentum()) as usize;
    let mut boys_vals = [0.0f64; 16];
    let mut block = Matrix2D::zeros(na, nb);
    if charges.is_empty() {
        return block;
    }

    for (pa_idx, pa) in sh_a.primitives.iter().enumerate() {
        let mut wa = [0.0f64; 15];
        for (ia, &ca) in comps_a.iter().enumerate() {
            wa[ia] = pa.coeff * sh_a.primitive_norm_for(pa_idx, ca);
        }
        for (pb_idx, pb) in sh_b.primitives.iter().enumerate() {
            let pair = GaussianPair::new(pa.exponent, sh_a.center, pb.exponent, sh_b.center);
            if pair.kab < 1e-18 {
                continue;
            }
            let mut wb = [0.0f64; 15];
            for (ib, &cb) in comps_b.iter().enumerate() {
                wb[ib] = pb.coeff * sh_b.primitive_norm_for(pb_idx, cb);
            }
            for pc in charges {
                let q = pc.charge;
                if q == 0.0 {
                    continue;
                }
                let c = pc.position_bohr;
                let dx = pair.p[0] - c[0];
                let dy = pair.p[1] - c[1];
                let dz = pair.p[2] - c[2];
                let pc2 = dx * dx + dy * dy + dz * dz;
                boys_batch(max_m, pair.gamma * pc2, &mut boys_vals[..=max_m]);
                for (ia, &ca) in comps_a.iter().enumerate() {
                    let q_wa = q * wa[ia];
                    for (ib, &cb) in comps_b.iter().enumerate() {
                        let v = nuclear_vrr(ca, cb, 0, &pair, c, &boys_vals[..=max_m]);
                        block.add_assign_at(ia, ib, -q_wa * wb[ib] * v);
                    }
                }
            }
        }
    }
    block
}

/// Computes the AO matrix of the external MM point-charge electrostatic potential.
pub fn compute_point_charge_potential(
    basis: &BasisSet,
    charges: &[calchem_model::PointCharge],
) -> Matrix2D {
    let mut v_mat = Matrix2D::zeros(basis.n_ao, basis.n_ao);
    if charges.is_empty() {
        return v_mat;
    }
    use rayon::prelude::*;
    let rows: Vec<_> = basis
        .shells
        .par_iter()
        .enumerate()
        .map(|(i, a)| {
            basis.shells[..=i]
                .iter()
                .map(|b| shell_point_charge_block(a, b, charges))
                .collect::<Vec<_>>()
        })
        .collect();
    for (i, row) in rows.into_iter().enumerate() {
        for (j, block) in row.into_iter().enumerate() {
            for ia in 0..block.rows {
                for ib in 0..block.cols {
                    let u = basis.shells[i].ao_offset + ia;
                    let v = basis.shells[j].ao_offset + ib;
                    v_mat.set(u, v, block.get(ia, ib));
                    v_mat.set(v, u, block.get(ia, ib));
                }
            }
        }
    }
    v_mat
}

/// Computes the classical Coulomb repulsion energy between QM nuclei (with effective ECP charges)
/// and external MM point charges: `sum_{A,M} Z_eff_A * q_M / |R_A - R_M|`.
pub fn nuclear_point_charge_energy(
    mol: &Molecule,
    basis: &BasisSet,
    charges: &[calchem_model::PointCharge],
) -> f64 {
    if charges.is_empty() {
        return 0.0;
    }
    let mut e = 0.0;
    for (i, atom) in mol.atoms.iter().enumerate() {
        let z_a = basis.effective_nuclear_charge(mol, i);
        let r_a = atom.position_bohr;
        for pc in charges {
            if pc.charge == 0.0 {
                continue;
            }
            let dx = r_a[0] - pc.position_bohr[0];
            let dy = r_a[1] - pc.position_bohr[1];
            let dz = r_a[2] - pc.position_bohr[2];
            let r = (dx * dx + dy * dy + dz * dz).sqrt();
            if r > 1e-12 {
                e += z_a * pc.charge / r;
            }
        }
    }
    e
}


/// CODATA 2018 $\alpha^2 / 2 = 1 / (2 c^2)$ relativistic fine-structure prefactor in atomic units.
pub const ALPHA_FS_SQ_HALF: f64 = 0.5 / (137.035_999_084 * 137.035_999_084);

#[inline]
pub(crate) fn prim_grad_nuclear_grad(
    ca: [u8; 3],
    cb: [u8; 3],
    alpha: f64,
    beta: f64,
    u: usize,
    v: usize,
    pair: &GaussianPair,
    c_atom: [f64; 3],
    boys_vals: &[f64],
) -> f64 {
    let mut ca_p = ca;
    ca_p[u] += 1;
    let mut cb_p = cb;
    cb_p[v] += 1;
    let mut sum = (-2.0 * alpha) * (-2.0 * beta) * nuclear_vrr(ca_p, cb_p, 0, pair, c_atom, boys_vals);
    if ca[u] > 0 {
        let mut ca_m = ca;
        ca_m[u] -= 1;
        sum += (ca[u] as f64) * (-2.0 * beta) * nuclear_vrr(ca_m, cb_p, 0, pair, c_atom, boys_vals);
        if cb[v] > 0 {
            let mut cb_m = cb;
            cb_m[v] -= 1;
            sum += (ca[u] as f64) * (cb[v] as f64) * nuclear_vrr(ca_m, cb_m, 0, pair, c_atom, boys_vals);
        }
    }
    if cb[v] > 0 {
        let mut cb_m = cb;
        cb_m[v] -= 1;
        sum += (-2.0 * alpha) * (cb[v] as f64) * nuclear_vrr(ca_p, cb_m, 0, pair, c_atom, boys_vals);
    }
    sum
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn prim_grad_eri_grad(
    epd: &crate::eri::EriPairData,
    scratch: &mut crate::eri::EriVrrScratch,
    ca: [u8; 3],
    cb: [u8; 3],
    alpha: f64,
    beta: f64,
    cc: [u8; 3],
    cd: [u8; 3],
    u: usize,
    v: usize,
) -> f64 {
    let mut ca_p = ca;
    ca_p[u] += 1;
    let mut cb_p = cb;
    cb_p[v] += 1;
    let mut sum = (-2.0 * alpha) * (-2.0 * beta) * epd.hrr_bra_with_scratch(scratch, ca_p, cb_p, cc, cd);
    if ca[u] > 0 {
        let mut ca_m = ca;
        ca_m[u] -= 1;
        sum += (ca[u] as f64) * (-2.0 * beta) * epd.hrr_bra_with_scratch(scratch, ca_m, cb_p, cc, cd);
        if cb[v] > 0 {
            let mut cb_m = cb;
            cb_m[v] -= 1;
            sum += (ca[u] as f64) * (cb[v] as f64) * epd.hrr_bra_with_scratch(scratch, ca_m, cb_m, cc, cd);
        }
    }
    if cb[v] > 0 {
        let mut cb_m = cb;
        cb_m[v] -= 1;
        sum += (-2.0 * alpha) * (cb[v] as f64) * epd.hrr_bra_with_scratch(scratch, ca_p, cb_m, cc, cd);
    }
    sum
}

/// Evaluates the exact 1-electron Breit-Pauli spatial spin-orbit AO matrices
/// $[F^{(1e)}_x, F^{(1e)}_y, F^{(1e)}_z]$ (real antisymmetric, in Hartree), where
/// $\langle \mu | \hat{h}^{(1e)}_q | \nu \rangle = -i F^{(1e)}_{q,\mu\nu}$ and
/// $$F^{(1e)}_{q,\mu\nu} = \frac{\alpha^2}{2} \sum_A Z_{A,\text{eff}} \left\langle \mu \left| \frac{[(\mathbf{r}-\mathbf{R}_A)\times\nabla]_q}{|\mathbf{r}-\mathbf{R}_A|^3} \right| \nu \right\rangle.$$
pub fn compute_spin_orbit_1e_with_charges(
    basis: &BasisSet,
    mol: &Molecule,
    charges: &[f64],
) -> [Matrix2D; 3] {
    use rayon::prelude::*;
    let n = basis.n_ao;
    let n_shells = basis.shells.len();
    let pairs: Vec<(usize, usize)> = (0..n_shells)
        .flat_map(|i| (i..n_shells).map(move |j| (i, j)))
        .collect();

    let blocks: Vec<(usize, usize, [Matrix2D; 3])> = pairs
        .par_iter()
        .map(|&(i, j)| {
            let sh_a = &basis.shells[i];
            let sh_b = &basis.shells[j];
            let comps_a = sh_a.components();
            let comps_b = sh_b.components();
            let na = comps_a.len();
            let nb = comps_b.len();
            let max_m =
                (sh_a.shell_type.angular_momentum() + sh_b.shell_type.angular_momentum() + 2) as usize;
            let mut boys_vals = [0.0f64; 18];
            let mut bx = Matrix2D::zeros(na, nb);
            let mut by = Matrix2D::zeros(na, nb);
            let mut bz = Matrix2D::zeros(na, nb);

            for (pa_idx, pa) in sh_a.primitives.iter().enumerate() {
                let mut wa = [0.0f64; 15];
                for (ia, &ca) in comps_a.iter().enumerate() {
                    wa[ia] = pa.coeff * sh_a.primitive_norm_for(pa_idx, ca);
                }
                for (pb_idx, pb) in sh_b.primitives.iter().enumerate() {
                    let pair = GaussianPair::new(pa.exponent, sh_a.center, pb.exponent, sh_b.center);
                    if pair.kab < 1e-18 {
                        continue;
                    }
                    let mut wb = [0.0f64; 15];
                    for (ib, &cb) in comps_b.iter().enumerate() {
                        wb[ib] = pb.coeff * sh_b.primitive_norm_for(pb_idx, cb);
                    }
                    for (atom, &z_eff) in mol.atoms.iter().zip(charges.iter()) {
                        if z_eff == 0.0 {
                            continue;
                        }
                        let c = atom.position_bohr;
                        let dx = pair.p[0] - c[0];
                        let dy = pair.p[1] - c[1];
                        let dz = pair.p[2] - c[2];
                        let pc2 = dx * dx + dy * dy + dz * dz;
                        boys_batch(max_m, pair.gamma * pc2, &mut boys_vals[..=max_m]);
                        let z_pref = ALPHA_FS_SQ_HALF * z_eff;
                        for (ia, &ca) in comps_a.iter().enumerate() {
                            let ib_start = if i == j { ia + 1 } else { 0 };
                            let w_ia = z_pref * wa[ia];
                            for (ib_rel, &cb) in comps_b[ib_start..].iter().enumerate() {
                                let ib = ib_start + ib_rel;
                                let w = w_ia * wb[ib];
                                let yz = prim_grad_nuclear_grad(ca, cb, pa.exponent, pb.exponent, 1, 2, &pair, c, &boys_vals[..=max_m]);
                                let zy = prim_grad_nuclear_grad(ca, cb, pa.exponent, pb.exponent, 2, 1, &pair, c, &boys_vals[..=max_m]);
                                let zx = prim_grad_nuclear_grad(ca, cb, pa.exponent, pb.exponent, 2, 0, &pair, c, &boys_vals[..=max_m]);
                                let xz = prim_grad_nuclear_grad(ca, cb, pa.exponent, pb.exponent, 0, 2, &pair, c, &boys_vals[..=max_m]);
                                let xy = prim_grad_nuclear_grad(ca, cb, pa.exponent, pb.exponent, 0, 1, &pair, c, &boys_vals[..=max_m]);
                                let yx = prim_grad_nuclear_grad(ca, cb, pa.exponent, pb.exponent, 1, 0, &pair, c, &boys_vals[..=max_m]);
                                bx.add_assign_at(ia, ib, w * (yz - zy));
                                by.add_assign_at(ia, ib, w * (zx - xz));
                                bz.add_assign_at(ia, ib, w * (xy - yx));
                            }
                        }
                    }
                }
            }
            (i, j, [bx, by, bz])
        })
        .collect();

    let mut out = [
        Matrix2D::zeros(n, n),
        Matrix2D::zeros(n, n),
        Matrix2D::zeros(n, n),
    ];
    for (i, j, blks) in blocks {
        let off_a = basis.shells[i].ao_offset;
        let off_b = basis.shells[j].ao_offset;
        for q in 0..3 {
            let b = &blks[q];
            for ia in 0..b.rows {
                let ib_start = if i == j { ia + 1 } else { 0 };
                for ib in ib_start..b.cols {
                    let v = b.get(ia, ib);
                    let mu = off_a + ia;
                    let nu = off_b + ib;
                    out[q].set(mu, nu, v);
                    out[q].set(nu, mu, -v);
                }
            }
        }
    }
    out
}

/// Evaluates Neese's Breit-Pauli 1e + 2e Spin-Orbit Mean-Field (`SOMF(1X)`) spatial AO operator
/// $[F^{\text{SOMF}}_x, F^{\text{SOMF}}_y, F^{\text{SOMF}}_z]$ (real antisymmetric, in Hartree;
/// *J. Chem. Phys.* **2005**, *122*, 034107, eqs. 12–17):
/// 1. Exact multi-center 1-electron nuclear spin-orbit attraction ($+\frac{\alpha^2}{2} Z_A$).
/// 2. Multi-center 2-electron Coulomb spin-orbit screening ($-\frac{\alpha^2}{2} \sum_{\kappa\lambda} P_{\kappa\lambda} g^{\text{SO}}_q(\mu,\nu|\kappa,\lambda)$).
/// 3. One-center 2-electron spin-same-orbit + spin-other-orbit exchange ($+\frac{3}{4} \frac{\alpha^2}{2}$).
pub fn compute_somf_spin_orbit_ao(
    mol: &Molecule,
    basis: &BasisSet,
    total_density: &Matrix2D,
) -> [Matrix2D; 3] {
    compute_somf_spin_orbit_ao_with_gpu(mol, basis, total_density, false).0
}

/// GPU-accelerated Breit-Pauli `SOMF(1X)` spatial AO spin-orbit operator builder
/// (Part 2 multi-center 2e Coulomb SO screening offloaded to CUDA for L <= 2, with clean CPU fallback).
/// Returns `(f_so, gpu_kernel_invocations, gpu_fallback_invocations)`.
pub fn compute_somf_spin_orbit_ao_with_gpu(
    mol: &Molecule,
    basis: &BasisSet,
    total_density: &Matrix2D,
    use_gpu: bool,
) -> ([Matrix2D; 3], usize, usize) {
    use crate::eri::{EriPairData, EriVrrScratch};
    use crate::screening::SchwarzScreening;
    use rayon::prelude::*;

    let n = basis.n_ao;
    assert_eq!(total_density.rows, n);
    assert_eq!(total_density.cols, n);

    let charges: Vec<f64> = (0..mol.atoms.len())
        .map(|i| basis.effective_nuclear_charge(mol, i))
        .collect();
    let mut f_so = compute_spin_orbit_1e_with_charges(basis, mol, &charges);

    let n_shells = basis.shells.len();
    if n_shells == 0 {
        return (f_so, 0, 0);
    }

    let mut gpu_k = 0usize;
    let mut gpu_fb = 0usize;

    // --- Part 2: Multi-center 2e Coulomb SO screening ---
    let screening = SchwarzScreening::new(basis, 1e-10);
    let mut ket_pairs: Vec<(usize, usize, f64)> = Vec::new();
    for k in 0..n_shells {
        let sk = &basis.shells[k];
        for l in k..n_shells {
            let sl = &basis.shells[l];
            let b_kl = screening.bound(k, l);
            if b_kl < 1e-10 {
                continue;
            }
            let mut d_max = 0.0f64;
            for c in sk.ao_offset..sk.ao_offset + sk.n_functions() {
                for d in sl.ao_offset..sl.ao_offset + sl.n_functions() {
                    d_max = d_max.max(total_density.get(c, d).abs());
                }
            }
            if d_max * b_kl >= 1e-9 {
                ket_pairs.push((k, l, d_max * b_kl));
            }
        }
    }

    let mut bra_pairs: Vec<(usize, usize, f64)> = Vec::new();
    for i in 0..n_shells {
        let si = &basis.shells[i];
        let max_a = si.primitives.iter().map(|p| p.exponent).fold(0.0f64, f64::max);
        for j in i..n_shells {
            let sj = &basis.shells[j];
            let b_ij = screening.bound(i, j);
            if b_ij < 1e-10 {
                continue;
            }
            let max_b = sj.primitives.iter().map(|p| p.exponent).fold(0.0f64, f64::max);
            let grad_scale = (1.0 + 2.0 * max_a.sqrt()) * (1.0 + 2.0 * max_b.sqrt());
            bra_pairs.push((i, j, b_ij * grad_scale));
        }
    }

    // Try GPU Part 2 multi-center 2e Coulomb SO screening (supports L <= 2)
    let mut part2_gpu_done = false;
    if use_gpu
        && calchem_cuda::is_cuda_available()
        && !bra_pairs.is_empty()
        && !ket_pairs.is_empty()
    {
        let max_l = basis
            .shells
            .iter()
            .map(|s| s.shell_type.angular_momentum())
            .max()
            .unwrap_or(0);
        if max_l <= 2 {
            let mut gpu_shells = Vec::with_capacity(n_shells);
            for shell in &basis.shells {
                let l = shell.shell_type.angular_momentum();
                let lead_norm_1 = calchem_basis::primitive_norm(1.0, [l, 0, 0]);
                let mut comp_scales = [0.0f64; 10];
                for (idx, &lmn) in shell.shell_type.components().iter().enumerate() {
                    comp_scales[idx] = calchem_basis::primitive_norm(1.0, lmn) / lead_norm_1;
                }
                gpu_shells.push(calchem_cuda::Grad4cShellGpu {
                    center: shell.center,
                    comp_scales,
                    l: l as i32,
                    ao_offset: shell.ao_offset as i32,
                    n_funcs: shell.n_functions() as i32,
                    atom_index: shell.atom_index as i32,
                });
            }
            let mut gpu_bra = Vec::with_capacity(bra_pairs.len());
            let mut gpu_ket = Vec::with_capacity(ket_pairs.len());
            let mut gpu_prims = Vec::new();
            let mut push_pair = |sa_idx: usize, sb_idx: usize, est: f64, dst: &mut Vec<calchem_cuda::Grad4cShellPairGpu>| {
                let sa = &basis.shells[sa_idx];
                let sb = &basis.shells[sb_idx];
                let la = sa.shell_type.angular_momentum();
                let lb = sb.shell_type.angular_momentum();
                let prim_start = gpu_prims.len() as i32;
                for (pa_idx, pa_prim) in sa.primitives.iter().enumerate() {
                    let ca_lead = pa_prim.coeff * sa.primitive_norm_for(pa_idx, [la, 0, 0]);
                    for (pb_idx, pb_prim) in sb.primitives.iter().enumerate() {
                        let gp = GaussianPair::new(pa_prim.exponent, sa.center, pb_prim.exponent, sb.center);
                        if gp.kab < 1e-18 {
                            continue;
                        }
                        let cb_lead = pb_prim.coeff * sb.primitive_norm_for(pb_idx, [lb, 0, 0]);
                        gpu_prims.push(calchem_cuda::Grad4cPrimPairGpu {
                            gamma: gp.gamma,
                            kab_w: gp.kab * ca_lead * cb_lead,
                            alpha: pa_prim.exponent,
                            beta: pb_prim.exponent,
                            p: gp.p,
                            pa: gp.pa,
                        });
                    }
                }
                let n_pp = (gpu_prims.len() as i32) - prim_start;
                if n_pp > 0 {
                    dst.push(calchem_cuda::Grad4cShellPairGpu {
                        shell_i: sa_idx as i32,
                        shell_j: sb_idx as i32,
                        bound: est,
                        prim_pair_start: prim_start,
                        n_prim_pairs: n_pp,
                    });
                }
            };
            for &(i, j, est) in &bra_pairs {
                push_pair(i, j, est, &mut gpu_bra);
            }
            for &(k, l, est) in &ket_pairs {
                push_pair(k, l, est, &mut gpu_ket);
            }
            if !gpu_bra.is_empty() && !gpu_ket.is_empty() && !gpu_prims.is_empty() {
                let nn = n * n;
                let mut f_raw = vec![0.0f64; 3 * nn];
                if calchem_cuda::cuda_somf_2e_coulomb(
                    &gpu_shells,
                    &gpu_bra,
                    &gpu_ket,
                    &gpu_prims,
                    &total_density.data,
                    n,
                    1e-9,
                    &mut f_raw,
                ) {
                    for q in 0..3 {
                        let off = q * nn;
                        for mu in 0..n {
                            for nu in 0..n {
                                let v = f_raw[off + mu * n + nu];
                                if v != 0.0 {
                                    f_so[q].add_assign_at(mu, nu, v);
                                    f_so[q].add_assign_at(nu, mu, -v);
                                }
                            }
                        }
                    }
                    gpu_k += 1;
                    part2_gpu_done = true;
                } else {
                    gpu_fb += 1;
                }
            }
        } else {
            gpu_fb += 1;
        }
    }

    let coul_blocks: Vec<(usize, usize, [Matrix2D; 3])> = if part2_gpu_done {
        Vec::new()
    } else {
        bra_pairs
        .par_iter()
        .map(|&(i, j, bra_est)| {
            let sh_a = &basis.shells[i];
            let sh_b = &basis.shells[j];
            let comps_a = sh_a.components();
            let comps_b = sh_b.components();
            let na = comps_a.len();
            let nb = comps_b.len();
            let la = sh_a.shell_type.angular_momentum() as usize;
            let lb = sh_b.shell_type.angular_momentum() as usize;
            let mut bx = Matrix2D::zeros(na, nb);
            let mut by = Matrix2D::zeros(na, nb);
            let mut bz = Matrix2D::zeros(na, nb);
            let mut scratch = EriVrrScratch::default();

            for &(k, l, ket_est) in &ket_pairs {
                if bra_est * ket_est < 1e-9 {
                    continue;
                }
                let sh_c = &basis.shells[k];
                let sh_d = &basis.shells[l];
                let comps_c = sh_c.components();
                let comps_d = sh_d.components();
                let lc = sh_c.shell_type.angular_momentum() as usize;
                let ld = sh_d.shell_type.angular_momentum() as usize;
                let mult_kl = if k == l { 1.0 } else { 2.0 };

                // Precompute density slice for (k, l)
                let nc = comps_c.len();
                let nd = comps_d.len();
                let mut p_cd_blk = vec![0.0f64; nc * nd];
                let mut any_p = false;
                for ic in 0..nc {
                    for id in 0..nd {
                        let pv = mult_kl * total_density.get(sh_c.ao_offset + ic, sh_d.ao_offset + id);
                        p_cd_blk[ic * nd + id] = pv;
                        if pv.abs() > 1e-14 {
                            any_p = true;
                        }
                    }
                }
                if !any_p {
                    continue;
                }

                for (pa_idx, pa) in sh_a.primitives.iter().enumerate() {
                    let mut wa = [0.0f64; 15];
                    for (ia, &ca) in comps_a.iter().enumerate() {
                        wa[ia] = pa.coeff * sh_a.primitive_norm_for(pa_idx, ca);
                    }
                    for (pb_idx, pb) in sh_b.primitives.iter().enumerate() {
                        let pair_ab = GaussianPair::new(pa.exponent, sh_a.center, pb.exponent, sh_b.center);
                        if pair_ab.kab < 1e-14 {
                            continue;
                        }
                        let mut wb = [0.0f64; 15];
                        for (ib, &cb) in comps_b.iter().enumerate() {
                            wb[ib] = pb.coeff * sh_b.primitive_norm_for(pb_idx, cb);
                        }
                        for (pc_idx, pc) in sh_c.primitives.iter().enumerate() {
                            let mut wc = [0.0f64; 15];
                            for (ic, &cc) in comps_c.iter().enumerate() {
                                wc[ic] = pc.coeff * sh_c.primitive_norm_for(pc_idx, cc);
                            }
                            for (pd_idx, pd) in sh_d.primitives.iter().enumerate() {
                                let pair_cd = GaussianPair::new(pc.exponent, sh_c.center, pd.exponent, sh_d.center);
                                if pair_ab.kab * pair_cd.kab < 1e-15 {
                                    continue;
                                }
                                let mut wd = [0.0f64; 15];
                                for (id, &cd) in comps_d.iter().enumerate() {
                                    wd[id] = pd.coeff * sh_d.primitive_norm_for(pd_idx, cd);
                                }
                                let epd = EriPairData::new_with_omega_scratch(
                                    &mut scratch,
                                    pair_ab,
                                    pair_cd,
                                    la + lb + 2,
                                    lc + ld,
                                    None,
                                );
                                for (ia, &ca) in comps_a.iter().enumerate() {
                                    let ib_start = if i == j { ia + 1 } else { 0 };
                                    for (ib_rel, &cb) in comps_b[ib_start..].iter().enumerate() {
                                        let ib = ib_start + ib_rel;
                                        let w_ab = -ALPHA_FS_SQ_HALF * wa[ia] * wb[ib];
                                        let mut sx = 0.0;
                                        let mut sy = 0.0;
                                        let mut sz = 0.0;
                                        for (ic, &cc) in comps_c.iter().enumerate() {
                                            for (id, &cd) in comps_d.iter().enumerate() {
                                                let p_w = p_cd_blk[ic * nd + id] * wc[ic] * wd[id];
                                                if p_w.abs() < 1e-15 {
                                                    continue;
                                                }
                                                let yz = prim_grad_eri_grad(&epd, &mut scratch, ca, cb, pa.exponent, pb.exponent, cc, cd, 1, 2);
                                                let zy = prim_grad_eri_grad(&epd, &mut scratch, ca, cb, pa.exponent, pb.exponent, cc, cd, 2, 1);
                                                let zx = prim_grad_eri_grad(&epd, &mut scratch, ca, cb, pa.exponent, pb.exponent, cc, cd, 2, 0);
                                                let xz = prim_grad_eri_grad(&epd, &mut scratch, ca, cb, pa.exponent, pb.exponent, cc, cd, 0, 2);
                                                let xy = prim_grad_eri_grad(&epd, &mut scratch, ca, cb, pa.exponent, pb.exponent, cc, cd, 0, 1);
                                                let yx = prim_grad_eri_grad(&epd, &mut scratch, ca, cb, pa.exponent, pb.exponent, cc, cd, 1, 0);
                                                sx += p_w * (yz - zy);
                                                sy += p_w * (zx - xz);
                                                sz += p_w * (xy - yx);
                                            }
                                        }
                                        bx.add_assign_at(ia, ib, w_ab * sx);
                                        by.add_assign_at(ia, ib, w_ab * sy);
                                        bz.add_assign_at(ia, ib, w_ab * sz);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            (i, j, [bx, by, bz])
        })
        .collect()
    };

    for (i, j, blks) in coul_blocks {
        let off_a = basis.shells[i].ao_offset;
        let off_b = basis.shells[j].ao_offset;
        for q in 0..3 {
            let b = &blks[q];
            for ia in 0..b.rows {
                let ib_start = if i == j { ia + 1 } else { 0 };
                for ib in ib_start..b.cols {
                    let v = b.get(ia, ib);
                    let mu = off_a + ia;
                    let nu = off_b + ib;
                    f_so[q].add_assign_at(mu, nu, v);
                    f_so[q].add_assign_at(nu, mu, -v);
                }
            }
        }
    }

    // --- Part 3: One-center 2e Spin-Same-Orbit + Spin-Other-Orbit Exchange (`1X`) ---
    let mut atom_shells: Vec<Vec<usize>> = vec![Vec::new(); mol.atoms.len()];
    for (si, sh) in basis.shells.iter().enumerate() {
        if sh.atom_index < atom_shells.len() {
            atom_shells[sh.atom_index].push(si);
        }
    }

    let exch_pref = 1.5 * ALPHA_FS_SQ_HALF;
    let atom_exch: Vec<Vec<(usize, usize, [f64; 3])>> = atom_shells
        .par_iter()
        .map(|sh_list| {
            let mut local_contribs: Vec<(usize, usize, [f64; 3])> = Vec::new();
            if sh_list.is_empty() {
                return local_contribs;
            }
            let mut scratch = EriVrrScratch::default();
            for &i in sh_list {
                let sh_a = &basis.shells[i];
                let comps_a = sh_a.components();
                let la = sh_a.shell_type.angular_momentum() as usize;
                for &j in sh_list {
                    if j < i {
                        continue;
                    }
                    let sh_b = &basis.shells[j];
                    let comps_b = sh_b.components();
                    let lb = sh_b.shell_type.angular_momentum() as usize;
                    for &k in sh_list {
                        let sh_c = &basis.shells[k];
                        let comps_c = sh_c.components();
                        let lc = sh_c.shell_type.angular_momentum() as usize;
                        for &l in sh_list {
                            if l < k {
                                continue;
                            }
                            let sh_d = &basis.shells[l];
                            let comps_d = sh_d.components();
                            let ld = sh_d.shell_type.angular_momentum() as usize;

                            let na = comps_a.len();
                            let nb = comps_b.len();
                            let nc = comps_c.len();
                            let nd = comps_d.len();
                            let mut q_x = vec![0.0f64; na * nb * nc * nd];
                            let mut q_y = vec![0.0f64; na * nb * nc * nd];
                            let mut q_z = vec![0.0f64; na * nb * nc * nd];

                            for (pa_idx, pa) in sh_a.primitives.iter().enumerate() {
                                let mut wa = [0.0f64; 15];
                                for (ia, &ca) in comps_a.iter().enumerate() {
                                    wa[ia] = pa.coeff * sh_a.primitive_norm_for(pa_idx, ca);
                                }
                                for (pb_idx, pb) in sh_b.primitives.iter().enumerate() {
                                    let pair_ab = GaussianPair::new(pa.exponent, sh_a.center, pb.exponent, sh_b.center);
                                    let mut wb = [0.0f64; 15];
                                    for (ib, &cb) in comps_b.iter().enumerate() {
                                        wb[ib] = pb.coeff * sh_b.primitive_norm_for(pb_idx, cb);
                                    }
                                    for (pc_idx, pc) in sh_c.primitives.iter().enumerate() {
                                        let mut wc = [0.0f64; 15];
                                        for (ic, &cc) in comps_c.iter().enumerate() {
                                            wc[ic] = pc.coeff * sh_c.primitive_norm_for(pc_idx, cc);
                                        }
                                        for (pd_idx, pd) in sh_d.primitives.iter().enumerate() {
                                            let pair_cd = GaussianPair::new(pc.exponent, sh_c.center, pd.exponent, sh_d.center);
                                            let mut wd = [0.0f64; 15];
                                            for (id, &cd) in comps_d.iter().enumerate() {
                                                wd[id] = pd.coeff * sh_d.primitive_norm_for(pd_idx, cd);
                                            }
                                            let epd = EriPairData::new_with_omega_scratch(
                                                &mut scratch,
                                                pair_ab,
                                                pair_cd,
                                                la + lb + 2,
                                                lc + ld,
                                                None,
                                            );
                                            for (ia, &ca) in comps_a.iter().enumerate() {
                                                let ib_start = if i == j { ia + 1 } else { 0 };
                                                for (ib_rel, &cb) in comps_b[ib_start..].iter().enumerate() {
                                                    let ib = ib_start + ib_rel;
                                                    let w_ab = wa[ia] * wb[ib];
                                                    for (ic, &cc) in comps_c.iter().enumerate() {
                                                        let id_start = if k == l { ic } else { 0 };
                                                        for (id_rel, &cd) in comps_d[id_start..].iter().enumerate() {
                                                            let id = id_start + id_rel;
                                                            let w = w_ab * wc[ic] * wd[id];
                                                            let idx = ((ia * nb + ib) * nc + ic) * nd + id;
                                                            let yz = prim_grad_eri_grad(&epd, &mut scratch, ca, cb, pa.exponent, pb.exponent, cc, cd, 1, 2);
                                                            let zy = prim_grad_eri_grad(&epd, &mut scratch, ca, cb, pa.exponent, pb.exponent, cc, cd, 2, 1);
                                                            let zx = prim_grad_eri_grad(&epd, &mut scratch, ca, cb, pa.exponent, pb.exponent, cc, cd, 2, 0);
                                                            let xz = prim_grad_eri_grad(&epd, &mut scratch, ca, cb, pa.exponent, pb.exponent, cc, cd, 0, 2);
                                                            let xy = prim_grad_eri_grad(&epd, &mut scratch, ca, cb, pa.exponent, pb.exponent, cc, cd, 0, 1);
                                                            let yx = prim_grad_eri_grad(&epd, &mut scratch, ca, cb, pa.exponent, pb.exponent, cc, cd, 1, 0);
                                                            q_x[idx] += w * (yz - zy);
                                                            q_y[idx] += w * (zx - xz);
                                                            q_z[idx] += w * (xy - yx);
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            // Scatter all unique AO pairs (mu, lam) from (i <= j) and (kap, nu) from (k <= l):
                            // g(b, a | c, d) = -g(a, b | c, d); g(a, b | d, c) = +g(a, b | c, d)
                            for ia in 0..na {
                                let ib_start = if i == j { ia + 1 } else { 0 };
                                for ib in ib_start..nb {
                                    let a_ao = sh_a.ao_offset + ia;
                                    let b_ao = sh_b.ao_offset + ib;
                                    for ic in 0..nc {
                                        let id_start = if k == l { ic } else { 0 };
                                        for id in id_start..nd {
                                            let c_ao = sh_c.ao_offset + ic;
                                            let d_ao = sh_d.ao_offset + id;
                                            let idx = ((ia * nb + ib) * nc + ic) * nd + id;
                                            let g = [
                                                exch_pref * q_x[idx],
                                                exch_pref * q_y[idx],
                                                exch_pref * q_z[idx],
                                            ];
                                            // Bra permutations: (a, b) with +g and (b, a) with -g
                                            let bra_perms = [(a_ao, b_ao, 1.0), (b_ao, a_ao, -1.0)];
                                            // Ket permutations: (c, d) and (if c != d) (d, c), both with +1
                                            let n_ket = if c_ao == d_ao { 1 } else { 2 };
                                            let ket_perms = [(c_ao, d_ao), (d_ao, c_ao)];
                                            for &(u_ao, v_ao, sgn) in &bra_perms {
                                                for &(r_ao, s_ao) in &ket_perms[..n_ket] {
                                                    // g_q(u_ao, v_ao | r_ao, s_ao) = sgn * g
                                                    // Term 1: F(u_ao, s_ao) += P(r_ao, v_ao) * sgn * g
                                                    // Term 2: F(r_ao, v_ao) += P(u_ao, s_ao) * sgn * g
                                                    let p1 = total_density.get(r_ao, v_ao) * sgn;
                                                    if p1.abs() > 1e-16 {
                                                        local_contribs.push((u_ao, s_ao, [p1 * g[0], p1 * g[1], p1 * g[2]]));
                                                    }
                                                    let p2 = total_density.get(u_ao, s_ao) * sgn;
                                                    if p2.abs() > 1e-16 {
                                                        local_contribs.push((r_ao, v_ao, [p2 * g[0], p2 * g[1], p2 * g[2]]));
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            local_contribs
        })
        .collect();

    for list in atom_exch {
        for (mu, nu, dv) in list {
            for q in 0..3 {
                f_so[q].add_assign_at(mu, nu, dv[q]);
            }
        }
    }

    // Symmetrize antisymmetry to machine precision: F_q = 0.5 * (F_q - F_q^T)
    for f in &mut f_so {
        for r in 0..n {
            f.set(r, r, 0.0);
            for c in (r + 1)..n {
                let v = 0.5 * (f.get(r, c) - f.get(c, r));
                f.set(r, c, v);
                f.set(c, r, -v);
            }
        }
    }

    (f_so, gpu_k, gpu_fb)
}

#[cfg(test)]
mod somf_gpu_tests {
    use super::*;
    use calchem_model::Atom;

    #[test]
    fn test_somf_2e_coulomb_gpu_cpu_parity_def2_svp() {
        let mol = Molecule::new(
            vec![
                Atom::from_angstrom("O", [0.0, 0.0, 0.0]).unwrap(),
                Atom::from_angstrom("H", [0.0, 0.757, 0.586]).unwrap(),
                Atom::from_angstrom("H", [0.0, -0.757, 0.586]).unwrap(),
            ],
            0,
            1,
        );
        let basis = BasisSet::from_name("def2-SVP", &mol).unwrap();
        let n = basis.n_ao;
        let mut p_tot = Matrix2D::zeros(n, n);
        for i in 0..n {
            p_tot.set(i, i, 0.6 / ((i % 4 + 1) as f64));
            for j in (i + 1)..n {
                let v = 0.03 / ((i + j + 1) as f64);
                p_tot.set(i, j, v);
                p_tot.set(j, i, v);
            }
        }
        let (f_cpu, _, _) = compute_somf_spin_orbit_ao_with_gpu(&mol, &basis, &p_tot, false);
        let (f_gpu, gk, gfb) = compute_somf_spin_orbit_ao_with_gpu(&mol, &basis, &p_tot, true);
        assert_eq!(gfb, 0, "unexpected GPU fallback on SOMF def2-SVP");
        if calchem_cuda::is_cuda_available() {
            assert!(gk > 0, "expected GPU kernel invocation on SOMF def2-SVP");
        }
        let mut max_err = 0.0f64;
        for q in 0..3 {
            for idx in 0..n * n {
                max_err = max_err.max((f_gpu[q].data[idx] - f_cpu[q].data[idx]).abs());
            }
        }
        assert!(
            max_err < 1e-10,
            "SOMF GPU vs CPU mismatch on def2-SVP: max_err={max_err:.3e}"
        );
    }
}
