use calchem_basis::{AtomEcp, BasisSet, Shell};
use calchem_int::boys::boys_batch;
use calchem_int::ecp::ecp_atom_primitive;
use calchem_int::eri::{EriPairData, EriVrrScratch};
use calchem_int::primitive::{kinetic_primitive, nuclear_vrr, overlap_primitive, GaussianPair};
use std::cell::RefCell;

thread_local! {
    static ERI_VRR_SCRATCH: RefCell<EriVrrScratch> = RefCell::new(EriVrrScratch::default());
}
use calchem_model::Molecule;
use calchem_tensor::Matrix2D;
use rayon::prelude::*;

pub fn nuclear_repulsion_derivative(mol: &Molecule, atom: usize, axis: usize) -> f64 {
    let mut grad = 0.0;
    let r_a = mol.atoms[atom].position_bohr;
    let z_a = mol.atoms[atom].z as f64;

    for (b_idx, atom_b) in mol.atoms.iter().enumerate() {
        if b_idx == atom {
            continue;
        }
        let r_b = atom_b.position_bohr;
        let z_b = atom_b.z as f64;
        let dx = r_a[0] - r_b[0];
        let dy = r_a[1] - r_b[1];
        let dz = r_a[2] - r_b[2];
        let dist = (dx * dx + dy * dy + dz * dz).sqrt();
        if dist > 1e-12 {
            let diff_axis = r_a[axis] - r_b[axis];
            grad -= z_a * z_b * diff_axis / (dist * dist * dist);
        }
    }
    grad
}

pub fn nuclear_repulsion_derivative_with_basis(
    mol: &Molecule,
    basis: &BasisSet,
    atom: usize,
    axis: usize,
) -> f64 {
    let mut grad = 0.0;
    let r_a = mol.atoms[atom].position_bohr;
    let z_a = basis.effective_nuclear_charge(mol, atom);

    for (b_idx, atom_b) in mol.atoms.iter().enumerate() {
        if b_idx == atom {
            continue;
        }
        let r_b = atom_b.position_bohr;
        let z_b = basis.effective_nuclear_charge(mol, b_idx);
        let dx = r_a[0] - r_b[0];
        let dy = r_a[1] - r_b[1];
        let dz = r_a[2] - r_b[2];
        let dist = (dx * dx + dy * dy + dz * dz).sqrt();
        if dist > 1e-12 {
            let diff_axis = r_a[axis] - r_b[axis];
            grad -= z_a * z_b * diff_axis / (dist * dist * dist);
        }
    }
    grad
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
    let mut val = 2.0 * alpha * overlap_primitive(ca_plus, b_i32, pair);
    if ca[axis] > 0 {
        let mut ca_minus = ca.map(|v| v as i32);
        ca_minus[axis] -= 1;
        val -= (ca[axis] as f64) * overlap_primitive(ca_minus, b_i32, pair);
    }
    val
}

#[inline]
fn prim_overlap_deriv_b(
    ca: [u8; 3],
    cb: [u8; 3],
    beta: f64,
    axis: usize,
    pair: &GaussianPair,
) -> f64 {
    let a_i32 = ca.map(|v| v as i32);
    let mut cb_plus = cb.map(|v| v as i32);
    cb_plus[axis] += 1;
    let mut val = 2.0 * beta * overlap_primitive(a_i32, cb_plus, pair);
    if cb[axis] > 0 {
        let mut cb_minus = cb.map(|v| v as i32);
        cb_minus[axis] -= 1;
        val -= (cb[axis] as f64) * overlap_primitive(a_i32, cb_minus, pair);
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
    let mut val = 2.0 * alpha * kinetic_primitive(ca_plus, b_i32, beta, pair);
    if ca[axis] > 0 {
        let mut ca_minus = ca.map(|v| v as i32);
        ca_minus[axis] -= 1;
        val -= (ca[axis] as f64) * kinetic_primitive(ca_minus, b_i32, beta, pair);
    }
    val
}

#[inline]
fn prim_kinetic_deriv_b(
    ca: [u8; 3],
    cb: [u8; 3],
    _alpha: f64,
    beta: f64,
    axis: usize,
    pair: &GaussianPair,
) -> f64 {
    let a_i32 = ca.map(|v| v as i32);
    let mut cb_plus = cb.map(|v| v as i32);
    cb_plus[axis] += 1;
    let mut val = 2.0 * beta * kinetic_primitive(a_i32, cb_plus, beta, pair);
    if cb[axis] > 0 {
        let mut cb_minus = cb.map(|v| v as i32);
        cb_minus[axis] -= 1;
        val -= (cb[axis] as f64) * kinetic_primitive(a_i32, cb_minus, beta, pair);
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
    let mut val = 2.0 * alpha * nuclear_vrr(ca_plus, cb, 0, pair, c_k, boys_vals);
    if ca[axis] > 0 {
        let mut ca_minus = ca;
        ca_minus[axis] -= 1;
        val -= (ca[axis] as f64) * nuclear_vrr(ca_minus, cb, 0, pair, c_k, boys_vals);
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
    let mut val = 2.0 * beta * nuclear_vrr(ca, cb_plus, 0, pair, c_k, boys_vals);
    if cb[axis] > 0 {
        let mut cb_minus = cb;
        cb_minus[axis] -= 1;
        val -= (cb[axis] as f64) * nuclear_vrr(ca, cb_minus, 0, pair, c_k, boys_vals);
    }
    val
}

#[inline]
fn prim_ecp_deriv_a(
    ca: [u8; 3],
    cb: [u8; 3],
    alpha: f64,
    r_a: [f64; 3],
    beta: f64,
    r_b: [f64; 3],
    axis: usize,
    ecp: &AtomEcp,
) -> f64 {
    let mut ca_plus = ca;
    ca_plus[axis] += 1;
    let mut val = 2.0 * alpha * ecp_atom_primitive(ca_plus, cb, alpha, r_a, beta, r_b, ecp);
    if ca[axis] > 0 {
        let mut ca_minus = ca;
        ca_minus[axis] -= 1;
        val -= (ca[axis] as f64) * ecp_atom_primitive(ca_minus, cb, alpha, r_a, beta, r_b, ecp);
    }
    val
}

#[inline]
fn prim_ecp_deriv_b(
    ca: [u8; 3],
    cb: [u8; 3],
    alpha: f64,
    r_a: [f64; 3],
    beta: f64,
    r_b: [f64; 3],
    axis: usize,
    ecp: &AtomEcp,
) -> f64 {
    let mut cb_plus = cb;
    cb_plus[axis] += 1;
    let mut val = 2.0 * beta * ecp_atom_primitive(ca, cb_plus, alpha, r_a, beta, r_b, ecp);
    if cb[axis] > 0 {
        let mut cb_minus = cb;
        cb_minus[axis] -= 1;
        val -= (cb[axis] as f64) * ecp_atom_primitive(ca, cb_minus, alpha, r_a, beta, r_b, ecp);
    }
    val
}

/// Evaluates one-electron integral derivatives `(dS, dT, dV_eff_plus_ecp)` for differentiation of
/// atom `atom` along coordinate axis `axis` (0=x, 1=y, 2=z).
pub fn one_electron_derivative(
    mol: &Molecule,
    basis: &BasisSet,
    atom: usize,
    axis: usize,
) -> (Matrix2D, Matrix2D, Matrix2D) {
    let n = basis.n_ao;
    let mut ds = Matrix2D::zeros(n, n);
    let mut dt = Matrix2D::zeros(n, n);
    let mut dv = Matrix2D::zeros(n, n);

    for sh_a in &basis.shells {
        let comps_a = sh_a.components();
        let sh_a_is_atom = sh_a.atom_index == atom;

        for sh_b in &basis.shells {
            let comps_b = sh_b.components();
            let sh_b_is_atom = sh_b.atom_index == atom;

            // Maximum angular momentum needed for Boys function:
            // Since derivative raises angular momentum by 1, we need max_m = la + lb + 1.
            let max_m = (sh_a.shell_type.angular_momentum() + sh_b.shell_type.angular_momentum())
                as usize
                + 1;
            let mut boys_vals = vec![0.0; max_m + 1];

            for (ia, &ca) in comps_a.iter().enumerate() {
                let mu = sh_a.ao_offset + ia;
                for (ib, &cb) in comps_b.iter().enumerate() {
                    let nu = sh_b.ao_offset + ib;

                    let mut s_deriv = 0.0;
                    let mut t_deriv = 0.0;
                    let mut v_deriv = 0.0;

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

                            // Overlap derivative:
                            if sh_a_is_atom {
                                s_deriv +=
                                    weight * prim_overlap_deriv_a(ca, cb, pa.exponent, axis, &pair);
                            }
                            if sh_b_is_atom {
                                s_deriv +=
                                    weight * prim_overlap_deriv_b(ca, cb, pb.exponent, axis, &pair);
                            }

                            // Kinetic derivative:
                            if sh_a_is_atom {
                                t_deriv += weight
                                    * prim_kinetic_deriv_a(
                                        ca,
                                        cb,
                                        pa.exponent,
                                        pb.exponent,
                                        axis,
                                        &pair,
                                    );
                            }
                            if sh_b_is_atom {
                                t_deriv += weight
                                    * prim_kinetic_deriv_b(
                                        ca,
                                        cb,
                                        pa.exponent,
                                        pb.exponent,
                                        axis,
                                        &pair,
                                    );
                            }

                            // Nuclear attraction derivative (using effective core charge Z_eff):
                            for (k_idx, nuc) in mol.atoms.iter().enumerate() {
                                let k_is_atom = k_idx == atom;
                                if (sh_a_is_atom == k_is_atom) && (sh_b_is_atom == k_is_atom) {
                                    continue;
                                }
                                let c_k = nuc.position_bohr;
                                let z_k = basis.effective_nuclear_charge(mol, k_idx);
                                let pc2 = (pair.p[0] - c_k[0]).powi(2)
                                    + (pair.p[1] - c_k[1]).powi(2)
                                    + (pair.p[2] - c_k[2]).powi(2);
                                boys_batch(max_m, pair.gamma * pc2, &mut boys_vals);

                                let da = prim_nuclear_deriv_a(
                                    ca,
                                    cb,
                                    pa.exponent,
                                    axis,
                                    &pair,
                                    c_k,
                                    &boys_vals,
                                );
                                let db = prim_nuclear_deriv_b(
                                    ca,
                                    cb,
                                    pb.exponent,
                                    axis,
                                    &pair,
                                    c_k,
                                    &boys_vals,
                                );

                                if sh_a_is_atom {
                                    v_deriv -= z_k * weight * da;
                                }
                                if sh_b_is_atom {
                                    v_deriv -= z_k * weight * db;
                                }
                                if k_is_atom {
                                    v_deriv += z_k * weight * (da + db);
                                }
                            }

                            // Scalar ECP derivative (Type-1 local + Type-2 semilocal):
                            for ecp in &basis.ecp_potentials {
                                let c_is_atom = ecp.atom_index == atom;
                                if (sh_a_is_atom == c_is_atom) && (sh_b_is_atom == c_is_atom) {
                                    continue;
                                }
                                let ecp_da = prim_ecp_deriv_a(
                                    ca,
                                    cb,
                                    pa.exponent,
                                    sh_a.center,
                                    pb.exponent,
                                    sh_b.center,
                                    axis,
                                    ecp,
                                );
                                let ecp_db = prim_ecp_deriv_b(
                                    ca,
                                    cb,
                                    pa.exponent,
                                    sh_a.center,
                                    pb.exponent,
                                    sh_b.center,
                                    axis,
                                    ecp,
                                );
                                if sh_a_is_atom {
                                    v_deriv += weight * ecp_da;
                                }
                                if sh_b_is_atom {
                                    v_deriv += weight * ecp_db;
                                }
                                if c_is_atom {
                                    v_deriv -= weight * (ecp_da + ecp_db);
                                }
                            }
                        }
                    }

                    if sh_a_is_atom || sh_b_is_atom {
                        ds.set(mu, nu, s_deriv);
                        dt.set(mu, nu, t_deriv);
                    }
                    dv.set(mu, nu, v_deriv);
                }
            }
        }
    }

    (ds, dt, dv)
}

/// Evaluates the full one-electron + nuclear-repulsion energy gradient contribution in a single
/// Rayon-parallel pass over upper-triangular shell pairs using translational invariance:
///   `grad[A] += dE_nn/dR_A + sum_{mu,nu} [ P_{mu,nu} d(T+V)_{mu,nu}/dR_A - W_{mu,nu} dS_{mu,nu}/dR_A ]`
pub fn contract_one_electron_gradient(
    mol: &Molecule,
    basis: &BasisSet,
    pt: &Matrix2D,
    w_eff: &Matrix2D,
) -> Vec<[f64; 3]> {
    let n_atoms = mol.atoms.len();
    let mut grad = vec![[0.0f64; 3]; n_atoms];
    for a in 0..n_atoms {
        let r_a = mol.atoms[a].position_bohr;
        let z_a = basis.effective_nuclear_charge(mol, a);
        for b in (a + 1)..n_atoms {
            let r_b = mol.atoms[b].position_bohr;
            let z_b = basis.effective_nuclear_charge(mol, b);
            let dx = r_a[0] - r_b[0];
            let dy = r_a[1] - r_b[1];
            let dz = r_a[2] - r_b[2];
            let dist = (dx * dx + dy * dy + dz * dz).sqrt();
            if dist > 1e-12 {
                let factor = -z_a * z_b / (dist * dist * dist);
                let gx = factor * dx;
                let gy = factor * dy;
                let gz = factor * dz;
                grad[a][0] += gx;
                grad[a][1] += gy;
                grad[a][2] += gz;
                grad[b][0] -= gx;
                grad[b][1] -= gy;
                grad[b][2] -= gz;
            }
        }
    }

    let n_shells = basis.shells.len();
    if n_shells == 0 || n_atoms <= 1 {
        return grad;
    }

    let pairs: Vec<(usize, usize)> = (0..n_shells)
        .flat_map(|a| (0..=a).map(move |b| (a, b)))
        .collect();
    let has_ecp = !basis.ecp_potentials.is_empty();

    let g_1e = pairs
        .into_par_iter()
        .fold(
            || vec![[0.0f64; 3]; n_atoms],
            |mut local_grad, (a_sh, b_sh)| {
                let sh_a = &basis.shells[a_sh];
                let sh_b = &basis.shells[b_sh];
                let comps_a = sh_a.components();
                let comps_b = sh_b.components();
                let na = comps_a.len();
                let nb = comps_b.len();
                let off_a = sh_a.ao_offset;
                let off_b = sh_b.ao_offset;
                let deg = if a_sh == b_sh { 1.0 } else { 2.0 };

                let mut p_blk = [0.0f64; 100];
                let mut w_blk = [0.0f64; 100];
                let use_stack = na * nb <= 100;
                let mut p_heap = if use_stack { Vec::new() } else { vec![0.0f64; na * nb] };
                let mut w_heap = if use_stack { Vec::new() } else { vec![0.0f64; na * nb] };
                let (p_slice, w_slice): (&mut [f64], &mut [f64]) = if use_stack {
                    (&mut p_blk[..na * nb], &mut w_blk[..na * nb])
                } else {
                    (&mut p_heap, &mut w_heap)
                };
                let mut p_max = 0.0f64;
                let mut w_max = 0.0f64;
                for ia in 0..na {
                    let mu = off_a + ia;
                    for ib in 0..nb {
                        let nu = off_b + ib;
                        let pv = 0.5 * deg * (pt.get(mu, nu) + pt.get(nu, mu));
                        let wv = 0.5 * deg * (w_eff.get(mu, nu) + w_eff.get(nu, mu));
                        p_slice[ia * nb + ib] = pv;
                        w_slice[ia * nb + ib] = wv;
                        p_max = p_max.max(pv.abs());
                        w_max = w_max.max(wv.abs());
                    }
                }
                if p_max < 1e-18 && w_max < 1e-18 {
                    return local_grad;
                }

                let atom_a = sh_a.atom_index;
                let atom_b = sh_b.atom_index;
                let same_ab = atom_a == atom_b;
                let max_m = (sh_a.shell_type.angular_momentum()
                    + sh_b.shell_type.angular_momentum()) as usize
                    + 1;
                let mut boys_vals = [0.0f64; 16];
                let mut boys_heap = if max_m < 16 {
                    Vec::new()
                } else {
                    vec![0.0f64; max_m + 1]
                };
                let boys_buf = if max_m < 16 {
                    &mut boys_vals[..=max_m]
                } else {
                    &mut boys_heap[..=max_m]
                };

                for (pa_idx, pa) in sh_a.primitives.iter().enumerate() {
                    let mut wa = [0.0f64; 10];
                    let mut wa_heap = Vec::new();
                    let wa_sl = if na <= 10 {
                        &mut wa[..na]
                    } else {
                        wa_heap.resize(na, 0.0);
                        &mut wa_heap
                    };
                    for (ia, &ca) in comps_a.iter().enumerate() {
                        wa_sl[ia] = pa.coeff * sh_a.primitive_norm_for(pa_idx, ca);
                    }
                    for (pb_idx, pb) in sh_b.primitives.iter().enumerate() {
                        let pair = GaussianPair::new(
                            pa.exponent,
                            sh_a.center,
                            pb.exponent,
                            sh_b.center,
                        );
                        if !has_ecp && pair.kab < 1e-18 {
                            continue;
                        }
                        let mut wb = [0.0f64; 10];
                        let mut wb_heap = Vec::new();
                        let wb_sl = if nb <= 10 {
                            &mut wb[..nb]
                        } else {
                            wb_heap.resize(nb, 0.0);
                            &mut wb_heap
                        };
                        for (ib, &cb) in comps_b.iter().enumerate() {
                            wb_sl[ib] = pb.coeff * sh_b.primitive_norm_for(pb_idx, cb);
                        }

                        if !same_ab && pair.kab >= 1e-18 {
                            for (ia, &ca) in comps_a.iter().enumerate() {
                                for (ib, &cb) in comps_b.iter().enumerate() {
                                    let idx = ia * nb + ib;
                                    let norm_ab = wa_sl[ia] * wb_sl[ib];
                                    let pw = p_slice[idx] * norm_ab;
                                    let ww = w_slice[idx] * norm_ab;
                                    if pw.abs() < 1e-18 && ww.abs() < 1e-18 {
                                        continue;
                                    }
                                    for axis in 0..3 {
                                        let ds_a =
                                            prim_overlap_deriv_a(ca, cb, pa.exponent, axis, &pair);
                                        let dt_a = prim_kinetic_deriv_a(
                                            ca,
                                            cb,
                                            pa.exponent,
                                            pb.exponent,
                                            axis,
                                            &pair,
                                        );
                                        let f = pw * dt_a - ww * ds_a;
                                        local_grad[atom_a][axis] += f;
                                        local_grad[atom_b][axis] -= f;
                                    }
                                }
                            }
                        }

                        if p_max >= 1e-18 && pair.kab >= 1e-18 {
                            for (k_idx, nuc) in mol.atoms.iter().enumerate() {
                                if same_ab && atom_a == k_idx {
                                    continue;
                                }
                                let c_k = nuc.position_bohr;
                                let z_k = basis.effective_nuclear_charge(mol, k_idx);
                                if z_k == 0.0 {
                                    continue;
                                }
                                let dx = pair.p[0] - c_k[0];
                                let dy = pair.p[1] - c_k[1];
                                let dz = pair.p[2] - c_k[2];
                                boys_batch(max_m, pair.gamma * (dx * dx + dy * dy + dz * dz), boys_buf);

                                for (ia, &ca) in comps_a.iter().enumerate() {
                                    for (ib, &cb) in comps_b.iter().enumerate() {
                                        let pw_z = p_slice[ia * nb + ib] * wa_sl[ia] * wb_sl[ib] * z_k;
                                        if pw_z.abs() < 1e-18 {
                                            continue;
                                        }
                                        if same_ab {
                                            for axis in 0..3 {
                                                let da = prim_nuclear_deriv_a(
                                                    ca,
                                                    cb,
                                                    pa.exponent,
                                                    axis,
                                                    &pair,
                                                    c_k,
                                                    boys_buf,
                                                );
                                                let db = prim_nuclear_deriv_b(
                                                    ca,
                                                    cb,
                                                    pb.exponent,
                                                    axis,
                                                    &pair,
                                                    c_k,
                                                    boys_buf,
                                                );
                                                let f = pw_z * (da + db);
                                                local_grad[atom_a][axis] -= f;
                                                local_grad[k_idx][axis] += f;
                                            }
                                        } else if atom_a == k_idx {
                                            for axis in 0..3 {
                                                let db = prim_nuclear_deriv_b(
                                                    ca,
                                                    cb,
                                                    pb.exponent,
                                                    axis,
                                                    &pair,
                                                    c_k,
                                                    boys_buf,
                                                );
                                                let fb = pw_z * db;
                                                local_grad[atom_b][axis] -= fb;
                                                local_grad[k_idx][axis] += fb;
                                            }
                                        } else if atom_b == k_idx {
                                            for axis in 0..3 {
                                                let da = prim_nuclear_deriv_a(
                                                    ca,
                                                    cb,
                                                    pa.exponent,
                                                    axis,
                                                    &pair,
                                                    c_k,
                                                    boys_buf,
                                                );
                                                let fa = pw_z * da;
                                                local_grad[atom_a][axis] -= fa;
                                                local_grad[k_idx][axis] += fa;
                                            }
                                        } else {
                                            for axis in 0..3 {
                                                let da = prim_nuclear_deriv_a(
                                                    ca,
                                                    cb,
                                                    pa.exponent,
                                                    axis,
                                                    &pair,
                                                    c_k,
                                                    boys_buf,
                                                );
                                                let db = prim_nuclear_deriv_b(
                                                    ca,
                                                    cb,
                                                    pb.exponent,
                                                    axis,
                                                    &pair,
                                                    c_k,
                                                    boys_buf,
                                                );
                                                let fa = -pw_z * da;
                                                let fb = -pw_z * db;
                                                local_grad[atom_a][axis] += fa;
                                                local_grad[atom_b][axis] += fb;
                                                local_grad[k_idx][axis] -= fa + fb;
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        if has_ecp && p_max >= 1e-18 {
                            for ecp in &basis.ecp_potentials {
                                let c_idx = ecp.atom_index;
                                if same_ab && atom_a == c_idx {
                                    continue;
                                }
                                for (ia, &ca) in comps_a.iter().enumerate() {
                                    for (ib, &cb) in comps_b.iter().enumerate() {
                                        let pw = p_slice[ia * nb + ib] * wa_sl[ia] * wb_sl[ib];
                                        if pw.abs() < 1e-18 {
                                            continue;
                                        }
                                        for axis in 0..3 {
                                            let ecp_da = prim_ecp_deriv_a(
                                                ca,
                                                cb,
                                                pa.exponent,
                                                sh_a.center,
                                                pb.exponent,
                                                sh_b.center,
                                                axis,
                                                ecp,
                                            );
                                            let ecp_db = prim_ecp_deriv_b(
                                                ca,
                                                cb,
                                                pa.exponent,
                                                sh_a.center,
                                                pb.exponent,
                                                sh_b.center,
                                                axis,
                                                ecp,
                                            );
                                            local_grad[atom_a][axis] += pw * ecp_da;
                                            local_grad[atom_b][axis] += pw * ecp_db;
                                            local_grad[c_idx][axis] -= pw * (ecp_da + ecp_db);
                                        }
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

    for i in 0..n_atoms {
        for q in 0..3 {
            grad[i][q] += g_1e[i][q];
        }
    }
    grad
}

/// Evaluates the contracted ERI derivatives for quartet `(sh_a sh_b | sh_c sh_d)`
/// differentiated with respect to the coordinate of atom `atom` along `axis`.
///
/// Output length is `na * nb * nc * nd` in row-major layout `((ia * nb + ib) * nc + ic) * nd + id`.
pub fn eri_derivative_quartet(shells: [&Shell; 4], atom: usize, axis: usize) -> Vec<f64> {
    eri_derivative_quartet_with_omega(shells, atom, axis, None)
}

pub fn eri_derivative_quartet_with_omega(
    shells: [&Shell; 4],
    atom: usize,
    axis: usize,
    omega: Option<f64>,
) -> Vec<f64> {
    let [sh_a, sh_b, sh_c, sh_d] = shells;
    let comps_a = sh_a.components();
    let comps_b = sh_b.components();
    let comps_c = sh_c.components();
    let comps_d = sh_d.components();
    let na = comps_a.len();
    let nb = comps_b.len();
    let nc = comps_c.len();
    let nd = comps_d.len();
    let total_len = na * nb * nc * nd;

    let sh_a_is_atom = sh_a.atom_index == atom;
    let sh_b_is_atom = sh_b.atom_index == atom;
    let sh_c_is_atom = sh_c.atom_index == atom;
    let sh_d_is_atom = sh_d.atom_index == atom;

    if !sh_a_is_atom && !sh_b_is_atom && !sh_c_is_atom && !sh_d_is_atom {
        return vec![0.0; total_len];
    }

    let max_ab = (sh_a.shell_type.angular_momentum() + sh_b.shell_type.angular_momentum()) as usize
        + if sh_a_is_atom || sh_b_is_atom { 1 } else { 0 };
    let max_cd = (sh_c.shell_type.angular_momentum() + sh_d.shell_type.angular_momentum()) as usize
        + if sh_c_is_atom || sh_d_is_atom { 1 } else { 0 };

    let mut out = vec![0.0; total_len];

    for (pa_idx, pa) in sh_a.primitives.iter().enumerate() {
        for (pb_idx, pb) in sh_b.primitives.iter().enumerate() {
            for (pc_idx, pc) in sh_c.primitives.iter().enumerate() {
                for (pd_idx, pd) in sh_d.primitives.iter().enumerate() {
                    let c_abcd = pa.coeff * pb.coeff * pc.coeff * pd.coeff;
                    let mut rec = EriPairData::new_with_omega(
                        pa.exponent,
                        sh_a.center,
                        pb.exponent,
                        sh_b.center,
                        pc.exponent,
                        sh_c.center,
                        pd.exponent,
                        sh_d.center,
                        max_ab,
                        max_cd,
                        omega,
                    );

                    for (ia, &ca) in comps_a.iter().enumerate() {
                        let norm_a = sh_a.primitive_norm_for(pa_idx, ca);
                        for (ib, &cb) in comps_b.iter().enumerate() {
                            let norm_ab = norm_a * sh_b.primitive_norm_for(pb_idx, cb);
                            for (ic, &cc) in comps_c.iter().enumerate() {
                                let norm_abc = norm_ab * sh_c.primitive_norm_for(pc_idx, cc);
                                for (id, &cd) in comps_d.iter().enumerate() {
                                    let weight =
                                        c_abcd * norm_abc * sh_d.primitive_norm_for(pd_idx, cd);
                                    let idx = ((ia * nb + ib) * nc + ic) * nd + id;

                                    let mut d_eri = 0.0;

                                    // Center A derivative
                                    if sh_a_is_atom {
                                        let mut ca_plus = ca;
                                        ca_plus[axis] += 1;
                                        let eri_plus = rec.hrr_bra(ca_plus, cb, cc, cd);
                                        d_eri += 2.0 * pa.exponent * eri_plus;
                                        if ca[axis] > 0 {
                                            let mut ca_minus = ca;
                                            ca_minus[axis] -= 1;
                                            let eri_minus = rec.hrr_bra(ca_minus, cb, cc, cd);
                                            d_eri -= (ca[axis] as f64) * eri_minus;
                                        }
                                    }

                                    // Center B derivative
                                    if sh_b_is_atom {
                                        let mut cb_plus = cb;
                                        cb_plus[axis] += 1;
                                        let eri_plus = rec.hrr_bra(ca, cb_plus, cc, cd);
                                        d_eri += 2.0 * pb.exponent * eri_plus;
                                        if cb[axis] > 0 {
                                            let mut cb_minus = cb;
                                            cb_minus[axis] -= 1;
                                            let eri_minus = rec.hrr_bra(ca, cb_minus, cc, cd);
                                            d_eri -= (cb[axis] as f64) * eri_minus;
                                        }
                                    }

                                    // Center C derivative
                                    if sh_c_is_atom {
                                        let mut cc_plus = cc;
                                        cc_plus[axis] += 1;
                                        let eri_plus = rec.hrr_bra(ca, cb, cc_plus, cd);
                                        d_eri += 2.0 * pc.exponent * eri_plus;
                                        if cc[axis] > 0 {
                                            let mut cc_minus = cc;
                                            cc_minus[axis] -= 1;
                                            let eri_minus = rec.hrr_bra(ca, cb, cc_minus, cd);
                                            d_eri -= (cc[axis] as f64) * eri_minus;
                                        }
                                    }

                                    // Center D derivative
                                    if sh_d_is_atom {
                                        let mut cd_plus = cd;
                                        cd_plus[axis] += 1;
                                        let eri_plus = rec.hrr_bra(ca, cb, cc, cd_plus);
                                        d_eri += 2.0 * pd.exponent * eri_plus;
                                        if cd[axis] > 0 {
                                            let mut cd_minus = cd;
                                            cd_minus[axis] -= 1;
                                            let eri_minus = rec.hrr_bra(ca, cb, cc, cd_minus);
                                            d_eri -= (cd[axis] as f64) * eri_minus;
                                        }
                                    }

                                    out[idx] += weight * d_eri;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    out
}

/// Evaluates and contracts the 4-center ERI nuclear derivatives for all 4 shell centers (A, B, C, D)
/// and all 3 Cartesian axes in a SINGLE primitive + Boys + VRR pass, using translational invariance
/// `dD = -(dA + dB + dC)`. Returns `[[d/dx, d/dy, d/dz]; 4]` for shells `[A, B, C, D]`.
pub fn contract_eri_derivative_quartet_all_centers(
    shells: [&Shell; 4],
    ao_weights: &[f64],
    omega: Option<f64>,
) -> [[f64; 3]; 4] {
    let [sh_a, sh_b, sh_c, sh_d] = shells;
    let atom_a = sh_a.atom_index;
    let atom_b = sh_b.atom_index;
    let atom_c = sh_c.atom_index;
    let atom_d = sh_d.atom_index;
    if atom_a == atom_b && atom_b == atom_c && atom_c == atom_d {
        return [[0.0; 3]; 4];
    }

    let comps_a = sh_a.components();
    let comps_b = sh_b.components();
    let comps_c = sh_c.components();
    let comps_d = sh_d.components();
    let na = comps_a.len();
    let nb = comps_b.len();
    let nc = comps_c.len();
    let nd = comps_d.len();

    // Only differentiate centers distinct from D; D is recovered via translational invariance!
    let need_a = atom_a != atom_d;
    let need_b = atom_b != atom_d;
    let need_c = atom_c != atom_d;

    let max_ab = (sh_a.shell_type.angular_momentum() + sh_b.shell_type.angular_momentum()) as usize
        + if need_a || need_b { 1 } else { 0 };
    let max_cd = (sh_c.shell_type.angular_momentum() + sh_d.shell_type.angular_momentum()) as usize
        + if need_c { 1 } else { 0 };

    let r_ab2 = (sh_a.center[0] - sh_b.center[0]).powi(2)
        + (sh_a.center[1] - sh_b.center[1]).powi(2)
        + (sh_a.center[2] - sh_b.center[2]).powi(2);
    let r_cd2 = (sh_c.center[0] - sh_d.center[0]).powi(2)
        + (sh_c.center[1] - sh_d.center[1]).powi(2)
        + (sh_c.center[2] - sh_d.center[2]).powi(2);

    // Precompute active AO quartet entries (skip exact zeros in ao_weights)
    let mut active_indices: Vec<(usize, usize, usize, usize, f64)> = Vec::new();
    for ia in 0..na {
        for ib in 0..nb {
            for ic in 0..nc {
                for id in 0..nd {
                    let w = ao_weights[((ia * nb + ib) * nc + ic) * nd + id];
                    if w.abs() > 1e-18 {
                        active_indices.push((ia, ib, ic, id, w));
                    }
                }
            }
        }
    }
    if active_indices.is_empty() {
        return [[0.0; 3]; 4];
    }

    let mut grad_a = [0.0f64; 3];
    let mut grad_b = [0.0f64; 3];
    let mut grad_c = [0.0f64; 3];

    // Precompute primitive pairs for AB and CD once per shell quartet (instead of inside 4-nested loop).
    let mut pairs_ab = Vec::with_capacity(sh_a.primitives.len() * sh_b.primitives.len());
    for (pa_idx, pa) in sh_a.primitives.iter().enumerate() {
        for (pb_idx, pb) in sh_b.primitives.iter().enumerate() {
            let p_ab = pa.exponent + pb.exponent;
            let k_ab = (-pa.exponent * pb.exponent / p_ab * r_ab2).exp();
            if k_ab < 1e-16 {
                continue;
            }
            let pair_ab = GaussianPair::new(pa.exponent, sh_a.center, pb.exponent, sh_b.center);
            pairs_ab.push((
                pa_idx,
                pb_idx,
                2.0 * pa.exponent,
                2.0 * pb.exponent,
                pa.coeff * pb.coeff,
                k_ab,
                pair_ab,
            ));
        }
    }
    if pairs_ab.is_empty() {
        return [[0.0; 3]; 4];
    }

    let mut pairs_cd = Vec::with_capacity(sh_c.primitives.len() * sh_d.primitives.len());
    for (pc_idx, pc) in sh_c.primitives.iter().enumerate() {
        for (pd_idx, pd) in sh_d.primitives.iter().enumerate() {
            let p_cd = pc.exponent + pd.exponent;
            let k_cd = (-pc.exponent * pd.exponent / p_cd * r_cd2).exp();
            if k_cd < 1e-16 {
                continue;
            }
            let pair_cd = GaussianPair::new(pc.exponent, sh_c.center, pd.exponent, sh_d.center);
            pairs_cd.push((
                pc_idx,
                pd_idx,
                2.0 * pc.exponent,
                pc.coeff * pd.coeff,
                k_cd,
                pair_cd,
            ));
        }
    }
    if pairs_cd.is_empty() {
        return [[0.0; 3]; 4];
    }

    ERI_VRR_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        for &(pa_idx, pb_idx, two_ea, two_eb, c_ab, k_ab, pair_ab) in &pairs_ab {
            for &(pc_idx, pd_idx, two_ec, c_cd, k_cd, pair_cd) in &pairs_cd {
                if k_ab * k_cd < 1e-18 {
                    continue;
                }
                let c_abcd = c_ab * c_cd;
                let rec = EriPairData::new_with_omega_scratch(
                    &mut scratch,
                    pair_ab,
                    pair_cd,
                    max_ab,
                    max_cd,
                    omega,
                );

                for &(ia, ib, ic, id, w_ao) in &active_indices {
                    let ca = comps_a[ia];
                    let cb = comps_b[ib];
                    let cc = comps_c[ic];
                    let cd = comps_d[id];
                    let weight = w_ao
                        * c_abcd
                        * sh_a.primitive_norm_for(pa_idx, ca)
                        * sh_b.primitive_norm_for(pb_idx, cb)
                        * sh_c.primitive_norm_for(pc_idx, cc)
                        * sh_d.primitive_norm_for(pd_idx, cd);

                    if need_a {
                        for axis in 0..3 {
                            let mut ca_p = ca;
                            ca_p[axis] += 1;
                            let mut d_val =
                                two_ea * rec.hrr_bra_with_scratch(&mut scratch, ca_p, cb, cc, cd);
                            if ca[axis] > 0 {
                                let mut ca_m = ca;
                                ca_m[axis] -= 1;
                                d_val -= (ca[axis] as f64)
                                    * rec.hrr_bra_with_scratch(&mut scratch, ca_m, cb, cc, cd);
                            }
                            grad_a[axis] += weight * d_val;
                        }
                    }

                    if need_b {
                        for axis in 0..3 {
                            let mut cb_p = cb;
                            cb_p[axis] += 1;
                            let mut d_val =
                                two_eb * rec.hrr_bra_with_scratch(&mut scratch, ca, cb_p, cc, cd);
                            if cb[axis] > 0 {
                                let mut cb_m = cb;
                                cb_m[axis] -= 1;
                                d_val -= (cb[axis] as f64)
                                    * rec.hrr_bra_with_scratch(&mut scratch, ca, cb_m, cc, cd);
                            }
                            grad_b[axis] += weight * d_val;
                        }
                    }

                    if need_c {
                        for axis in 0..3 {
                            let mut cc_p = cc;
                            cc_p[axis] += 1;
                            let mut d_val =
                                two_ec * rec.hrr_bra_with_scratch(&mut scratch, ca, cb, cc_p, cd);
                            if cc[axis] > 0 {
                                let mut cc_m = cc;
                                cc_m[axis] -= 1;
                                d_val -= (cc[axis] as f64)
                                    * rec.hrr_bra_with_scratch(&mut scratch, ca, cb, cc_m, cd);
                            }
                            grad_c[axis] += weight * d_val;
                        }
                    }
                }
            }
        }
    });

    let grad_d = [
        -(grad_a[0] + grad_b[0] + grad_c[0]),
        -(grad_a[1] + grad_b[1] + grad_c[1]),
        -(grad_a[2] + grad_b[2] + grad_c[2]),
    ];
    [grad_a, grad_b, grad_c, grad_d]
}

/// Computes exact analytical electrostatic-embedding QM/MM energy gradients `(grad_qm, grad_mm)`
/// in Hartree/Bohr for a converged total spin-summed density matrix `p_tot` (`P_alpha + P_beta`).
///
/// The returned MM forces are `-grad_mm`.
/// By translational invariance, `sum_A grad_qm[A] + sum_M grad_mm[M] == 0` to machine precision.
pub fn point_charge_gradients(
    mol: &Molecule,
    basis: &BasisSet,
    p_tot: &Matrix2D,
    charges: &[calchem_model::PointCharge],
) -> (Vec<[f64; 3]>, Vec<[f64; 3]>) {
    let n_atoms = mol.atoms.len();
    let n_mm = charges.len();
    if n_mm == 0 {
        return (vec![[0.0; 3]; n_atoms], Vec::new());
    }

    let mut grad_qm = vec![[0.0; 3]; n_atoms];
    let mut grad_mm = vec![[0.0; 3]; n_mm];

    // 1. Nuclear - MM point charge Coulomb repulsion derivative
    for (a_idx, atom_a) in mol.atoms.iter().enumerate() {
        let z_a = basis.effective_nuclear_charge(mol, a_idx);
        let r_a = atom_a.position_bohr;
        for (m_idx, pc) in charges.iter().enumerate() {
            if pc.charge == 0.0 {
                continue;
            }
            let dx = r_a[0] - pc.position_bohr[0];
            let dy = r_a[1] - pc.position_bohr[1];
            let dz = r_a[2] - pc.position_bohr[2];
            let r2 = dx * dx + dy * dy + dz * dz;
            let r = r2.sqrt();
            if r > 1e-12 {
                let fac = z_a * pc.charge / (r2 * r);
                grad_qm[a_idx][0] -= fac * dx;
                grad_qm[a_idx][1] -= fac * dy;
                grad_qm[a_idx][2] -= fac * dz;
                grad_mm[m_idx][0] += fac * dx;
                grad_mm[m_idx][1] += fac * dy;
                grad_mm[m_idx][2] += fac * dz;
            }
        }
    }

    // 2. Electronic - MM point charge derivative (AO Pulay on QM + Hellmann-Feynman on MM)
    let n_shells = basis.shells.len();
    let pair_indices: Vec<(usize, usize)> = (0..n_shells)
        .flat_map(|i| (0..=i).map(move |j| (i, j)))
        .collect();

    let (e_qm, e_mm) = pair_indices
        .into_par_iter()
        .fold(
            || (vec![[0.0; 3]; n_atoms], vec![[0.0; 3]; n_mm]),
            |(mut gq, mut gm), (i, j)| {
                let sh_a = &basis.shells[i];
                let sh_b = &basis.shells[j];
                let comps_a = sh_a.components();
                let comps_b = sh_b.components();
                let na = comps_a.len();
                let nb = comps_b.len();
                let sym_fac = if i == j { 1.0 } else { 2.0 };

                let mut p_slice = vec![0.0f64; na * nb];
                let mut p_max = 0.0f64;
                for ia in 0..na {
                    let mu = sh_a.ao_offset + ia;
                    for ib in 0..nb {
                        let nu = sh_b.ao_offset + ib;
                        let val = sym_fac * p_tot.get(mu, nu);
                        p_slice[ia * nb + ib] = val;
                        if val.abs() > p_max {
                            p_max = val.abs();
                        }
                    }
                }
                if p_max < 1e-18 {
                    return (gq, gm);
                }

                let atom_a = sh_a.atom_index;
                let atom_b = sh_b.atom_index;
                let max_m = (sh_a.shell_type.angular_momentum()
                    + sh_b.shell_type.angular_momentum()) as usize
                    + 1;
                let mut boys_vals = [0.0f64; 16];
                let mut boys_heap = if max_m < 16 {
                    Vec::new()
                } else {
                    vec![0.0f64; max_m + 1]
                };
                let boys_buf = if max_m < 16 {
                    &mut boys_vals[..=max_m]
                } else {
                    &mut boys_heap[..=max_m]
                };

                for (pa_idx, pa) in sh_a.primitives.iter().enumerate() {
                    let mut wa = [0.0f64; 10];
                    let mut wa_heap = Vec::new();
                    let wa_sl = if na <= 10 {
                        &mut wa[..na]
                    } else {
                        wa_heap.resize(na, 0.0);
                        &mut wa_heap
                    };
                    for (ia, &ca) in comps_a.iter().enumerate() {
                        wa_sl[ia] = pa.coeff * sh_a.primitive_norm_for(pa_idx, ca);
                    }
                    for (pb_idx, pb) in sh_b.primitives.iter().enumerate() {
                        let pair = GaussianPair::new(
                            pa.exponent,
                            sh_a.center,
                            pb.exponent,
                            sh_b.center,
                        );
                        if pair.kab < 1e-18 {
                            continue;
                        }
                        let mut wb = [0.0f64; 10];
                        let mut wb_heap = Vec::new();
                        let wb_sl = if nb <= 10 {
                            &mut wb[..nb]
                        } else {
                            wb_heap.resize(nb, 0.0);
                            &mut wb_heap
                        };
                        for (ib, &cb) in comps_b.iter().enumerate() {
                            wb_sl[ib] = pb.coeff * sh_b.primitive_norm_for(pb_idx, cb);
                        }

                        for (m_idx, pc) in charges.iter().enumerate() {
                            let q_m = pc.charge;
                            if q_m == 0.0 {
                                continue;
                            }
                            let c_m = pc.position_bohr;
                            let dx = pair.p[0] - c_m[0];
                            let dy = pair.p[1] - c_m[1];
                            let dz = pair.p[2] - c_m[2];
                            boys_batch(max_m, pair.gamma * (dx * dx + dy * dy + dz * dz), boys_buf);

                            for (ia, &ca) in comps_a.iter().enumerate() {
                                for (ib, &cb) in comps_b.iter().enumerate() {
                                    let pw_q = p_slice[ia * nb + ib] * wa_sl[ia] * wb_sl[ib] * q_m;
                                    if pw_q.abs() < 1e-18 {
                                        continue;
                                    }
                                    for axis in 0..3 {
                                        let da = prim_nuclear_deriv_a(
                                            ca,
                                            cb,
                                            pa.exponent,
                                            axis,
                                            &pair,
                                            c_m,
                                            boys_buf,
                                        );
                                        let db = prim_nuclear_deriv_b(
                                            ca,
                                            cb,
                                            pb.exponent,
                                            axis,
                                            &pair,
                                            c_m,
                                            boys_buf,
                                        );
                                        let fa = pw_q * da;
                                        let fb = pw_q * db;
                                        gq[atom_a][axis] -= fa;
                                        gq[atom_b][axis] -= fb;
                                        gm[m_idx][axis] += fa + fb;
                                    }
                                }
                            }
                        }
                    }
                }
                (gq, gm)
            },
        )
        .reduce(
            || (vec![[0.0; 3]; n_atoms], vec![[0.0; 3]; n_mm]),
            |(mut gq1, mut gm1), (gq2, gm2)| {
                for a in 0..n_atoms {
                    for c in 0..3 {
                        gq1[a][c] += gq2[a][c];
                    }
                }
                for m in 0..n_mm {
                    for c in 0..3 {
                        gm1[m][c] += gm2[m][c];
                    }
                }
                (gq1, gm1)
            },
        );

    for a in 0..n_atoms {
        for c in 0..3 {
            grad_qm[a][c] += e_qm[a][c];
        }
    }
    for m in 0..n_mm {
        for c in 0..3 {
            grad_mm[m][c] += e_mm[m][c];
        }
    }
    (grad_qm, grad_mm)
}
