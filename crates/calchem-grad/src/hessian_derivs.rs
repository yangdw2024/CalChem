//! Analytical 1st & 2nd nuclear derivatives for 1-electron (`S`, `T`, `V_nuc`, `V_ecp`, dipole)
//! and 2-electron 4-center (`Exact-4c`, including range-separated `omega`) integrals for CPKS/CPHF
//! analytical Hessians and infrared intensities (APT).

use std::cell::RefCell;
use std::sync::Mutex;

use calchem_basis::BasisSet;
use calchem_int::boys::boys_batch;
use calchem_int::ecp::ecp_atom_primitive;
use calchem_int::eri::{EriPairData, EriVrrScratch};
use calchem_int::primitive::{kinetic_primitive, nuclear_vrr, overlap_primitive, GaussianPair};
use calchem_int::screening::SchwarzScreening;
use calchem_model::Molecule;
use calchem_tensor::Matrix2D;
use rayon::prelude::*;

thread_local! {
    static HESS_VRR_SCRATCH: RefCell<EriVrrScratch> = RefCell::new(EriVrrScratch::default());
}

/// Container for all 1-electron skeleton derivatives and explicit 2nd-derivative Hessian terms.
#[derive(Debug, Clone)]
pub struct OneElectronHessianResult {
    /// Overlap first derivatives $S^{(x)}$ (`3N` matrices, each `n_ao x n_ao`).
    pub ds: Vec<Matrix2D>,
    /// Core Hamiltonian first derivatives $h^{(x)} = T^{(x)} + V_{\text{nuc}}^{(x)} + V_{\text{ecp}}^{(x)}$ (`3N` matrices).
    pub dh: Vec<Matrix2D>,
    /// $\operatorname{Tr}(P h^{(xy)})$ (`3N x 3N` symmetric matrix).
    pub hess_h: Matrix2D,
    /// $-\operatorname{Tr}(W S^{(xy)})$ (`3N x 3N` symmetric matrix).
    pub hess_s: Matrix2D,
    /// Nuclear-nuclear repulsion Hessian $E_{\text{nn}}^{(xy)}$ (`3N x 3N` symmetric matrix, using ECP effective charges).
    pub hess_nn: Matrix2D,
}

/// 1D Gaussian derivative ladder coefficients for `d/dR_center` on Cartesian angular momentum `l`
/// with exponent `alpha`: `[(coeff, l_shifted); 2]` (`l_shifted` may be `-1`, which evaluates to 0).
#[inline(always)]
fn deriv1_ladder(l: i32, alpha: f64) -> [(f64, i32); 2] {
    [(2.0 * alpha, l + 1), (-(l as f64), l - 1)]
}

/// Same-axis, same-center 2nd derivative ladder coefficients for `d^2/dR_center^2`:
/// `[(4*alpha^2, l+2), (-2*alpha*(2l+1), l), (l*(l-1), l-2)]`.
#[inline(always)]
fn deriv2_same_ladder(l: i32, alpha: f64) -> [(f64, i32); 3] {
    [
        (4.0 * alpha * alpha, l + 2),
        (-2.0 * alpha * ((2 * l + 1) as f64), l),
        ((l * (l - 1)) as f64, l - 2),
    ]
}

#[inline]
fn shifted_prim_val<F: FnMut([i32; 3], [i32; 3]) -> f64>(
    a: [i32; 3],
    b: [i32; 3],
    f: &mut F,
) -> f64 {
    if a.iter().any(|&v| v < 0) || b.iter().any(|&v| v < 0) {
        0.0
    } else {
        f(a, b)
    }
}

/// Differentiates once wrt center `A` along `axis`.
#[inline]
fn eval_d1_a<F: FnMut([i32; 3], [i32; 3]) -> f64>(
    a: [i32; 3],
    b: [i32; 3],
    alpha: f64,
    axis: usize,
    f: &mut F,
) -> f64 {
    let mut sum = 0.0;
    for (c, l) in deriv1_ladder(a[axis], alpha) {
        if c != 0.0 && l >= 0 {
            let mut aa = a;
            aa[axis] = l;
            sum += c * shifted_prim_val(aa, b, f);
        }
    }
    sum
}

/// Differentiates once wrt center `B` along `axis`.
#[inline]
fn eval_d1_b<F: FnMut([i32; 3], [i32; 3]) -> f64>(
    a: [i32; 3],
    b: [i32; 3],
    beta: f64,
    axis: usize,
    f: &mut F,
) -> f64 {
    let mut sum = 0.0;
    for (c, l) in deriv1_ladder(b[axis], beta) {
        if c != 0.0 && l >= 0 {
            let mut bb = b;
            bb[axis] = l;
            sum += c * shifted_prim_val(a, bb, f);
        }
    }
    sum
}

/// Differentiates twice wrt center `A` along `(q, p)`.
#[inline]
fn eval_d2_aa<F: FnMut([i32; 3], [i32; 3]) -> f64>(
    a: [i32; 3],
    b: [i32; 3],
    alpha: f64,
    q: usize,
    p: usize,
    f: &mut F,
) -> f64 {
    let mut sum = 0.0;
    if q == p {
        for (c, l) in deriv2_same_ladder(a[q], alpha) {
            if c != 0.0 && l >= 0 {
                let mut aa = a;
                aa[q] = l;
                sum += c * shifted_prim_val(aa, b, f);
            }
        }
    } else {
        for (c1, l1) in deriv1_ladder(a[q], alpha) {
            if c1 == 0.0 || l1 < 0 {
                continue;
            }
            for (c2, l2) in deriv1_ladder(a[p], alpha) {
                if c2 == 0.0 || l2 < 0 {
                    continue;
                }
                let mut aa = a;
                aa[q] = l1;
                aa[p] = l2;
                sum += (c1 * c2) * shifted_prim_val(aa, b, f);
            }
        }
    }
    sum
}

/// Differentiates twice wrt center `B` along `(q, p)`.
#[inline]
fn eval_d2_bb<F: FnMut([i32; 3], [i32; 3]) -> f64>(
    a: [i32; 3],
    b: [i32; 3],
    beta: f64,
    q: usize,
    p: usize,
    f: &mut F,
) -> f64 {
    let mut sum = 0.0;
    if q == p {
        for (c, l) in deriv2_same_ladder(b[q], beta) {
            if c != 0.0 && l >= 0 {
                let mut bb = b;
                bb[q] = l;
                sum += c * shifted_prim_val(a, bb, f);
            }
        }
    } else {
        for (c1, l1) in deriv1_ladder(b[q], beta) {
            if c1 == 0.0 || l1 < 0 {
                continue;
            }
            for (c2, l2) in deriv1_ladder(b[p], beta) {
                if c2 == 0.0 || l2 < 0 {
                    continue;
                }
                let mut bb = b;
                bb[q] = l1;
                bb[p] = l2;
                sum += (c1 * c2) * shifted_prim_val(a, bb, f);
            }
        }
    }
    sum
}

/// Mixed second derivative: `d/dA_q d/dB_p`.
#[inline]
fn eval_d2_ab<F: FnMut([i32; 3], [i32; 3]) -> f64>(
    a: [i32; 3],
    b: [i32; 3],
    alpha: f64,
    beta: f64,
    q: usize,
    p: usize,
    f: &mut F,
) -> f64 {
    let mut sum = 0.0;
    for (ca, la) in deriv1_ladder(a[q], alpha) {
        if ca == 0.0 || la < 0 {
            continue;
        }
        for (cb, lb) in deriv1_ladder(b[p], beta) {
            if cb == 0.0 || lb < 0 {
                continue;
            }
            let mut aa = a;
            aa[q] = la;
            let mut bb = b;
            bb[p] = lb;
            sum += (ca * cb) * shifted_prim_val(aa, bb, f);
        }
    }
    sum
}

/// Nuclear-nuclear repulsion Hessian (Eh/Bohr^2) accounting for ECP effective charges.
pub fn nuclear_repulsion_hessian(mol: &Molecule, basis: &BasisSet) -> Matrix2D {
    let n = mol.atoms.len();
    let dim = 3 * n;
    let mut hess = Matrix2D::zeros(dim, dim);
    for i in 0..n {
        let z_i = basis.effective_nuclear_charge(mol, i);
        let ri = mol.atoms[i].position_bohr;
        for j in (i + 1)..n {
            let z_j = basis.effective_nuclear_charge(mol, j);
            let rj = mol.atoms[j].position_bohr;
            let u = [ri[0] - rj[0], ri[1] - rj[1], ri[2] - rj[2]];
            let r2 = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
            if r2 < 1e-24 {
                continue;
            }
            let r5 = r2 * r2 * r2.sqrt();
            let pref = z_i * z_j / r5;
            for q in 0..3 {
                for p in 0..3 {
                    let delta = if q == p { 1.0 } else { 0.0 };
                    let v = pref * (3.0 * u[q] * u[p] - r2 * delta);
                    let iq = i * 3 + q;
                    let ip = i * 3 + p;
                    let jq = j * 3 + q;
                    let jp = j * 3 + p;
                    hess.add_assign_at(iq, ip, v);
                    hess.add_assign_at(jq, jp, v);
                    hess.add_assign_at(iq, jp, -v);
                    hess.add_assign_at(jq, ip, -v);
                }
            }
        }
    }
    hess
}

/// Evaluates AO electric dipole matrices $D_{\mu\nu}^{(q)} = \langle \mu | r_q | \nu \rangle$ (`q = 0,1,2`)
/// and the explicit Pulay dipole derivatives $\operatorname{Tr}(P D^{(q; x)})$ at fixed total density $P$.
///
/// Used directly for analytical Atomic Polar Tensor (APT) / IR intensities:
/// $\mathrm{APT}_{qx} = Z_{\text{eff}}(A_x) \delta_{q, \text{axis}_x} - \operatorname{Tr}(P D^{(q; x)}) - \operatorname{Tr}(P^{(x)} D^{(q)})$.
pub fn dipole_deriv_explicit(
    mol: &Molecule,
    basis: &BasisSet,
    p_tot: &Matrix2D,
) -> ([Matrix2D; 3], Vec<[f64; 3]>) {
    let n = basis.n_ao;
    let dim = 3 * mol.atoms.len();
    let mut dip_ao = [
        Matrix2D::zeros(n, n),
        Matrix2D::zeros(n, n),
        Matrix2D::zeros(n, n),
    ];
    let mut tr_pd_deriv = vec![[0.0f64; 3]; dim];

    for sh_a in &basis.shells {
        let comps_a = sh_a.components();
        let atom_a = sh_a.atom_index;
        for sh_b in &basis.shells {
            let comps_b = sh_b.components();
            let atom_b = sh_b.atom_index;
            let b_pos = sh_b.center;

            for (pa_idx, pa) in sh_a.primitives.iter().enumerate() {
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
                    let c_ab = pa.coeff * pb.coeff;
                    for (ia, &ca) in comps_a.iter().enumerate() {
                        let mu = sh_a.ao_offset + ia;
                        let na_norm = sh_a.primitive_norm_for(pa_idx, ca);
                        for (ib, &cb) in comps_b.iter().enumerate() {
                            let nu = sh_b.ao_offset + ib;
                            let w = c_ab * na_norm * sh_b.primitive_norm_for(pb_idx, cb);
                            let pw = w * p_tot.get(mu, nu);
                            let ca_i = ca.map(|v| v as i32);
                            let cb_i = cb.map(|v| v as i32);

                            for q in 0..3 {
                                let mut eval_rq = |ia_p: [i32; 3], ib_p: [i32; 3]| -> f64 {
                                    let mut ib_plus = ib_p;
                                    ib_plus[q] += 1;
                                    overlap_primitive(ia_p, ib_plus, &pair)
                                        + b_pos[q] * overlap_primitive(ia_p, ib_p, &pair)
                                };
                                let val_q = eval_rq(ca_i, cb_i);
                                dip_ao[q].add_assign_at(mu, nu, w * val_q);

                                if pw.abs() > 1e-18 {
                                    for axis in 0..3 {
                                        let d_a =
                                            eval_d1_a(ca_i, cb_i, pa.exponent, axis, &mut eval_rq);
                                        let d_b =
                                            eval_d1_b(ca_i, cb_i, pb.exponent, axis, &mut eval_rq);
                                        tr_pd_deriv[atom_a * 3 + axis][q] += pw * d_a;
                                        tr_pd_deriv[atom_b * 3 + axis][q] += pw * d_b;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    (dip_ao, tr_pd_deriv)
}

/// Evaluates all 1-electron skeleton derivative matrices (`ds`, `dh`) and explicit 2nd derivatives
/// (`hess_h`, `hess_s`, `hess_nn`), including ECP contributions if enabled on `basis`.
pub fn one_electron_hessian_and_skeleton(
    mol: &Molecule,
    basis: &BasisSet,
    p_tot: &Matrix2D,
    w_tot: &Matrix2D,
) -> OneElectronHessianResult {
    let n = basis.n_ao;
    let n_atoms = mol.atoms.len();
    let dim = 3 * n_atoms;
    let hess_nn = nuclear_repulsion_hessian(mol, basis);

    if n == 0 || n_atoms <= 1 {
        return OneElectronHessianResult {
            ds: (0..dim).map(|_| Matrix2D::zeros(n, n)).collect(),
            dh: (0..dim).map(|_| Matrix2D::zeros(n, n)).collect(),
            hess_h: Matrix2D::zeros(dim, dim),
            hess_s: Matrix2D::zeros(dim, dim),
            hess_nn,
        };
    }

    let ds_locks: Vec<Mutex<Matrix2D>> = (0..dim).map(|_| Mutex::new(Matrix2D::zeros(n, n))).collect();
    let dh_locks: Vec<Mutex<Matrix2D>> = (0..dim).map(|_| Mutex::new(Matrix2D::zeros(n, n))).collect();
    let hh_lock = Mutex::new(Matrix2D::zeros(dim, dim));
    let hs_lock = Mutex::new(Matrix2D::zeros(dim, dim));

    let shells = &basis.shells;
    let pairs: Vec<(usize, usize)> = (0..shells.len())
        .flat_map(|i| (i..shells.len()).map(move |j| (i, j)))
        .collect();

    pairs.into_par_iter().for_each(|(i, j)| {
        let sh_a = &shells[i];
        let sh_b = &shells[j];
        let comps_a = sh_a.components();
        let comps_b = sh_b.components();
        let na = comps_a.len();
        let nb = comps_b.len();
        let atom_a = sh_a.atom_index;
        let atom_b = sh_b.atom_index;
        let sym_pair_fac = if i == j { 1.0 } else { 2.0 };

        let max_m_boys =
            (sh_a.shell_type.angular_momentum() + sh_b.shell_type.angular_momentum()) as usize + 2;
        let mut boys_buf = vec![0.0f64; max_m_boys + 1];

        // Accumulate shell-pair derivative blocks locally
        let mut ds_a = [vec![0.0f64; na * nb], vec![0.0f64; na * nb], vec![0.0f64; na * nb]];
        let mut dh_atom: Vec<(usize, [f64; 3], Vec<f64>)> = Vec::new();
        let mut local_hh = vec![0.0f64; dim * dim];
        let mut local_hs = vec![0.0f64; dim * dim];

        // Dense scratch for nuclear-attraction skeleton derivative over all nuclei in this shell pair
        let mut dh_pair = vec![0.0f64; dim * na * nb];

        for (pa_idx, pa) in sh_a.primitives.iter().enumerate() {
            for (pb_idx, pb) in sh_b.primitives.iter().enumerate() {
                let pair = GaussianPair::new(pa.exponent, sh_a.center, pb.exponent, sh_b.center);
                if pair.kab < 1e-18 {
                    continue;
                }
                let c_ab = pa.coeff * pb.coeff;
                let alpha = pa.exponent;
                let beta = pb.exponent;

                // 1. Overlap & Kinetic (zero identically when atom_a == atom_b by translational invariance)
                if atom_a != atom_b {
                    for (ia, &ca) in comps_a.iter().enumerate() {
                        let mu = sh_a.ao_offset + ia;
                        let na_norm = sh_a.primitive_norm_for(pa_idx, ca);
                        for (ib, &cb) in comps_b.iter().enumerate() {
                            let nu = sh_b.ao_offset + ib;
                            let w = c_ab * na_norm * sh_b.primitive_norm_for(pb_idx, cb);
                            let idx_ab = ia * nb + ib;
                            let pw = sym_pair_fac * p_tot.get(mu, nu) * w;
                            let ww = sym_pair_fac * w_tot.get(mu, nu) * w;

                            let ca_i = ca.map(|v| v as i32);
                            let cb_i = cb.map(|v| v as i32);
                            let mut s_eval = |aa: [i32; 3], bb: [i32; 3]| overlap_primitive(aa, bb, &pair);
                            let mut t_eval =
                                |aa: [i32; 3], bb: [i32; 3]| kinetic_primitive(aa, bb, beta, &pair);

                            for q in 0..3 {
                                let ds_val = eval_d1_a(ca_i, cb_i, alpha, q, &mut s_eval);
                                let dt_val = eval_d1_a(ca_i, cb_i, alpha, q, &mut t_eval);
                                ds_a[q][idx_ab] += w * ds_val;
                                dh_pair[(atom_a * 3 + q) * (na * nb) + idx_ab] += w * dt_val;
                                dh_pair[(atom_b * 3 + q) * (na * nb) + idx_ab] -= w * dt_val;
                            }

                            if pw.abs() > 1e-18 || ww.abs() > 1e-18 {
                                for q in 0..3 {
                                    for p in q..3 {
                                        let d2s = eval_d2_aa(ca_i, cb_i, alpha, q, p, &mut s_eval);
                                        let d2t = eval_d2_aa(ca_i, cb_i, alpha, q, p, &mut t_eval);
                                        let val_s = -ww * d2s;
                                        let val_t = pw * d2t;
                                        let aq = atom_a * 3 + q;
                                        let ap = atom_a * 3 + p;
                                        let bq = atom_b * 3 + q;
                                        let bp = atom_b * 3 + p;
                                        local_hs[aq * dim + ap] += val_s;
                                        local_hs[bq * dim + bp] += val_s;
                                        local_hs[aq * dim + bp] -= val_s;
                                        local_hs[bq * dim + ap] -= val_s;
                                        local_hh[aq * dim + ap] += val_t;
                                        local_hh[bq * dim + bp] += val_t;
                                        local_hh[aq * dim + bp] -= val_t;
                                        local_hh[bq * dim + ap] -= val_t;
                                        if q != p {
                                            local_hs[ap * dim + aq] += val_s;
                                            local_hs[bp * dim + bq] += val_s;
                                            local_hs[ap * dim + bq] -= val_s;
                                            local_hs[bp * dim + aq] -= val_s;
                                            local_hh[ap * dim + aq] += val_t;
                                            local_hh[bp * dim + bq] += val_t;
                                            local_hh[ap * dim + bq] -= val_t;
                                            local_hh[bp * dim + aq] -= val_t;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // 2. Nuclear attraction V_nuc (all atoms C)
                for (k_idx, nuc) in mol.atoms.iter().enumerate() {
                    let z_k = basis.effective_nuclear_charge(mol, k_idx);
                    if z_k == 0.0 || (atom_a == atom_b && atom_a == k_idx) {
                        continue;
                    }
                    let c_k = nuc.position_bohr;
                    let dx = pair.p[0] - c_k[0];
                    let dy = pair.p[1] - c_k[1];
                    let dz = pair.p[2] - c_k[2];
                    boys_batch(max_m_boys, pair.gamma * (dx * dx + dy * dy + dz * dz), &mut boys_buf);

                    for (ia, &ca) in comps_a.iter().enumerate() {
                        let mu = sh_a.ao_offset + ia;
                        let na_norm = sh_a.primitive_norm_for(pa_idx, ca);
                        for (ib, &cb) in comps_b.iter().enumerate() {
                            let nu = sh_b.ao_offset + ib;
                            let w = -z_k * c_ab * na_norm * sh_b.primitive_norm_for(pb_idx, cb);
                            let idx_ab = ia * nb + ib;
                            let pw = sym_pair_fac * p_tot.get(mu, nu) * w;

                            let ca_i = ca.map(|v| v as i32);
                            let cb_i = cb.map(|v| v as i32);
                            let mut v_eval = |aa: [i32; 3], bb: [i32; 3]| {
                                nuclear_vrr(
                                    aa.map(|v| v as u8),
                                    bb.map(|v| v as u8),
                                    0,
                                    &pair,
                                    c_k,
                                    &boys_buf,
                                )
                            };

                            for q in 0..3 {
                                let da = eval_d1_a(ca_i, cb_i, alpha, q, &mut v_eval);
                                let db = eval_d1_b(ca_i, cb_i, beta, q, &mut v_eval);
                                dh_pair[(atom_a * 3 + q) * (na * nb) + idx_ab] += w * da;
                                dh_pair[(atom_b * 3 + q) * (na * nb) + idx_ab] += w * db;
                                dh_pair[(k_idx * 3 + q) * (na * nb) + idx_ab] -= w * (da + db);
                            }

                            if pw.abs() > 1e-18 {
                                accumulate_3center_hessian(
                                    atom_a, atom_b, k_idx, alpha, beta, ca_i, cb_i, pw, dim,
                                    &mut v_eval, &mut local_hh,
                                );
                            }
                        }
                    }
                }

                // 3. ECP contribution (all ECP atoms C)
                for ecp in &basis.ecp_potentials {
                    let c_idx = ecp.atom_index;
                    if atom_a == atom_b && atom_a == c_idx {
                        continue;
                    }
                    for (ia, &ca) in comps_a.iter().enumerate() {
                        let mu = sh_a.ao_offset + ia;
                        let na_norm = sh_a.primitive_norm_for(pa_idx, ca);
                        for (ib, &cb) in comps_b.iter().enumerate() {
                            let nu = sh_b.ao_offset + ib;
                            let w = c_ab * na_norm * sh_b.primitive_norm_for(pb_idx, cb);
                            let idx_ab = ia * nb + ib;
                            let pw = sym_pair_fac * p_tot.get(mu, nu) * w;

                            let ca_i = ca.map(|v| v as i32);
                            let cb_i = cb.map(|v| v as i32);
                            let mut ecp_eval = |aa: [i32; 3], bb: [i32; 3]| {
                                ecp_atom_primitive(
                                    aa.map(|v| v as u8),
                                    bb.map(|v| v as u8),
                                    alpha,
                                    sh_a.center,
                                    beta,
                                    sh_b.center,
                                    ecp,
                                )
                            };

                            for q in 0..3 {
                                let da = eval_d1_a(ca_i, cb_i, alpha, q, &mut ecp_eval);
                                let db = eval_d1_b(ca_i, cb_i, beta, q, &mut ecp_eval);
                                dh_pair[(atom_a * 3 + q) * (na * nb) + idx_ab] += w * da;
                                dh_pair[(atom_b * 3 + q) * (na * nb) + idx_ab] += w * db;
                                dh_pair[(c_idx * 3 + q) * (na * nb) + idx_ab] -= w * (da + db);
                            }

                            if pw.abs() > 1e-18 {
                                accumulate_3center_hessian(
                                    atom_a, atom_b, c_idx, alpha, beta, ca_i, cb_i, pw, dim,
                                    &mut ecp_eval, &mut local_hh,
                                );
                            }
                        }
                    }
                }
            }
        }

        let _ = &mut dh_atom;

        // Scatter S^{(x)} (only atom_a and atom_b when atom_a != atom_b)
        if atom_a != atom_b {
            for q in 0..3 {
                let mut m_a = ds_locks[atom_a * 3 + q].lock().expect("ds lock");
                scatter_pair_sym(&mut m_a, sh_a.ao_offset, sh_b.ao_offset, na, nb, i == j, &ds_a[q], 1.0);
                drop(m_a);
                let mut m_b = ds_locks[atom_b * 3 + q].lock().expect("ds lock");
                scatter_pair_sym(&mut m_b, sh_a.ao_offset, sh_b.ao_offset, na, nb, i == j, &ds_a[q], -1.0);
            }
        }

        // Scatter h^{(x)}
        for x in 0..dim {
            let sl = &dh_pair[x * (na * nb)..(x + 1) * (na * nb)];
            if sl.iter().all(|&v| v == 0.0) {
                continue;
            }
            let mut m_h = dh_locks[x].lock().expect("dh lock");
            scatter_pair_sym(&mut m_h, sh_a.ao_offset, sh_b.ao_offset, na, nb, i == j, sl, 1.0);
        }

        // Accumulate 2nd-derivative matrices
        if local_hs.iter().any(|&v| v != 0.0) {
            let mut hs = hs_lock.lock().expect("hs lock");
            for (d, s) in hs.data.iter_mut().zip(local_hs.iter()) {
                *d += *s;
            }
        }
        if local_hh.iter().any(|&v| v != 0.0) {
            let mut hh = hh_lock.lock().expect("hh lock");
            for (d, s) in hh.data.iter_mut().zip(local_hh.iter()) {
                *d += *s;
            }
        }
    });

    let ds: Vec<Matrix2D> = ds_locks
        .into_iter()
        .map(|l| l.into_inner().expect("ds inner"))
        .collect();
    let dh: Vec<Matrix2D> = dh_locks
        .into_iter()
        .map(|l| l.into_inner().expect("dh inner"))
        .collect();
    let mut hess_h = hh_lock.into_inner().expect("hh inner");
    let mut hess_s = hs_lock.into_inner().expect("hs inner");
    symmetrize_mat(&mut hess_h);
    symmetrize_mat(&mut hess_s);

    OneElectronHessianResult {
        ds,
        dh,
        hess_h,
        hess_s,
        hess_nn,
    }
}

/// Exploits 3-center translational invariance (C = -(A + B)) to evaluate ALL 2nd derivatives of `I(A, B, C)`
/// using only orbital-center derivatives `D_{AA}, D_{AB}, D_{BB}`.
#[allow(clippy::too_many_arguments)]
fn accumulate_3center_hessian<F: FnMut([i32; 3], [i32; 3]) -> f64>(
    atom_a: usize,
    atom_b: usize,
    atom_c: usize,
    alpha: f64,
    beta: f64,
    ca: [i32; 3],
    cb: [i32; 3],
    weight: f64,
    dim: usize,
    eval: &mut F,
    hess: &mut [f64],
) {
    let mut d_aa = [[0.0f64; 3]; 3];
    let mut d_ab = [[0.0f64; 3]; 3];
    let mut d_bb = [[0.0f64; 3]; 3];
    for q in 0..3 {
        for p in 0..3 {
            if p >= q {
                let vaa = eval_d2_aa(ca, cb, alpha, q, p, eval);
                let vbb = eval_d2_bb(ca, cb, beta, q, p, eval);
                d_aa[q][p] = vaa;
                d_aa[p][q] = vaa;
                d_bb[q][p] = vbb;
                d_bb[p][q] = vbb;
            }
            d_ab[q][p] = eval_d2_ab(ca, cb, alpha, beta, q, p, eval);
        }
    }

    for q in 0..3 {
        for p in 0..3 {
            let v_aa = weight * d_aa[q][p];
            let v_ab = weight * d_ab[q][p];
            let v_bb = weight * d_bb[q][p];
            let v_ac = -(v_aa + v_ab);
            let v_bc = -(v_ab + v_bb); // Note: D_ba[q][p] = D_ab[p][q] -> careful!
            let v_ba = weight * d_ab[p][q];
            let v_bc_exact = -(v_ba + v_bb);
            let v_cc = -(weight * (-(d_aa[q][p] + d_ab[p][q]) + -(d_ab[q][p] + d_bb[q][p]))) / weight * weight;
            // Direct check:
            // D_AC[q,p] = -(D_AA[q,p] + D_AB[q,p])
            // D_BC[q,p] = -(D_BA[q,p] + D_BB[q,p]) where D_BA[q,p] = D_AB[p,q]
            // D_CC[q,p] = -(D_AC[q,p] + D_BC[q,p]) = D_AA[q,p] + D_AB[q,p] + D_AB[p,q] + D_BB[q,p]
            let _ = v_bc;
            let _ = v_cc;
            let v_cc_exact = v_aa + v_ab + v_ba + v_bb;

            let aq = atom_a * 3 + q;
            let ap = atom_a * 3 + p;
            let bq = atom_b * 3 + q;
            let bp = atom_b * 3 + p;
            let cq = atom_c * 3 + q;
            let cp = atom_c * 3 + p;

            hess[aq * dim + ap] += v_aa;
            hess[bq * dim + bp] += v_bb;
            hess[cq * dim + cp] += v_cc_exact;

            hess[aq * dim + bp] += v_ab;
            hess[bp * dim + aq] += v_ab;

            hess[aq * dim + cp] += v_ac;
            hess[cp * dim + aq] += v_ac;

            hess[bq * dim + cp] += v_bc_exact;
            hess[cp * dim + bq] += v_bc_exact;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn scatter_pair_sym(
    mat: &mut Matrix2D,
    off_a: usize,
    off_b: usize,
    na: usize,
    nb: usize,
    same_shell: bool,
    vals: &[f64],
    scale: f64,
) {
    let n = mat.cols;
    for ia in 0..na {
        let mu = off_a + ia;
        for ib in 0..nb {
            let nu = off_b + ib;
            let v = scale * vals[ia * nb + ib];
            mat.data[mu * n + nu] += v;
            if !same_shell {
                mat.data[nu * n + mu] += v;
            }
        }
    }
}

fn symmetrize_mat(m: &mut Matrix2D) {
    let n = m.rows;
    for i in 0..n {
        for j in (i + 1)..n {
            let v = 0.5 * (m.data[i * n + j] + m.data[j * n + i]);
            m.data[i * n + j] = v;
            m.data[j * n + i] = v;
        }
    }
}

/// Evaluates Exact 4-center ERI skeleton Fock derivatives
/// $G_{4c}^{[x]}[P] = J_{4c}^{[x]}[P] - \frac{1}{2} c_{\text{HF}} K_{4c}^{[x]}[P] - \frac{1}{2} \beta_{\text{LR}} K_{\text{LR}, 4c}^{[x]}[P]$
/// and explicit 2nd derivatives $E_{4c}^{(xy)}[P]$.
pub fn eri_4c_skeleton_and_hessian(
    mol: &Molecule,
    basis: &BasisSet,
    p_tot: &Matrix2D,
    c_hf: f64,
    omega: Option<f64>,
    lr_beta: f64,
) -> (Vec<Matrix2D>, Matrix2D) {
    let n = basis.n_ao;
    let n_atoms = mol.atoms.len();
    let dim = 3 * n_atoms;
    let mut g_skel = (0..dim).map(|_| Matrix2D::zeros(n, n)).collect::<Vec<_>>();
    let mut h_2e = Matrix2D::zeros(dim, dim);
    if n == 0 || n_atoms <= 1 {
        return (g_skel, h_2e);
    }

    // Pass 1: full-range Coulomb (1.0) + exact exchange (c_hf)
    accumulate_4c_pass(
        mol,
        basis,
        p_tot,
        1.0,
        c_hf,
        None,
        &mut g_skel,
        &mut h_2e,
    );

    // Pass 2: long-range erf(omega r)/r exchange (0.0 Coulomb, lr_beta exchange)
    if let Some(om) = omega {
        if lr_beta.abs() > 1e-15 {
            accumulate_4c_pass(
                mol,
                basis,
                p_tot,
                0.0,
                lr_beta,
                Some(om),
                &mut g_skel,
                &mut h_2e,
            );
        }
    }

    for m in &mut g_skel {
        symmetrize_mat(m);
    }
    symmetrize_mat(&mut h_2e);
    (g_skel, h_2e)
}

/// Evaluates Exact 4-center ERI spin-resolved skeleton Fock derivatives
/// $G_{4c,\sigma}^{[x]}[P_\alpha, P_\beta] = J_{4c}^{[x]}[P_{\text{tot}}] - c_{\text{HF}} K_{4c}^{[x]}[P_\sigma] - \beta_{\text{LR}} K_{\text{LR}, 4c}^{[x]}[P_\sigma]$
/// and explicit 2nd derivatives $E_{4c}^{(xy)}[P_\alpha, P_\beta]$.
pub fn eri_4c_skeleton_and_hessian_uhf(
    mol: &Molecule,
    basis: &BasisSet,
    p_alpha: &Matrix2D,
    p_beta: &Matrix2D,
    c_hf: f64,
    omega: Option<f64>,
    lr_beta: f64,
) -> (Vec<Matrix2D>, Vec<Matrix2D>, Matrix2D) {
    let n = basis.n_ao;
    let n_atoms = mol.atoms.len();
    let dim = 3 * n_atoms;
    let mut g_alpha = (0..dim).map(|_| Matrix2D::zeros(n, n)).collect::<Vec<_>>();
    let mut g_beta = (0..dim).map(|_| Matrix2D::zeros(n, n)).collect::<Vec<_>>();
    let mut h_2e = Matrix2D::zeros(dim, dim);
    if n == 0 || n_atoms <= 1 {
        return (g_alpha, g_beta, h_2e);
    }

    let mut p_tot = Matrix2D::zeros(n, n);
    for (dst, (&a, &b)) in p_tot
        .data
        .iter_mut()
        .zip(p_alpha.data.iter().zip(p_beta.data.iter()))
    {
        *dst = a + b;
    }

    accumulate_4c_pass_impl(
        mol,
        basis,
        &p_tot,
        Some((p_alpha, p_beta)),
        1.0,
        c_hf,
        None,
        &mut g_alpha,
        Some(&mut g_beta),
        &mut h_2e,
    );

    if let Some(om) = omega {
        if lr_beta.abs() > 1e-15 {
            accumulate_4c_pass_impl(
                mol,
                basis,
                &p_tot,
                Some((p_alpha, p_beta)),
                0.0,
                lr_beta,
                Some(om),
                &mut g_alpha,
                Some(&mut g_beta),
                &mut h_2e,
            );
        }
    }

    for m in &mut g_alpha {
        symmetrize_mat(m);
    }
    for m in &mut g_beta {
        symmetrize_mat(m);
    }
    symmetrize_mat(&mut h_2e);
    (g_alpha, g_beta, h_2e)
}

#[allow(clippy::too_many_arguments)]
fn accumulate_4c_pass(
    mol: &Molecule,
    basis: &BasisSet,
    p_tot: &Matrix2D,
    c_j: f64,
    c_k: f64,
    omega: Option<f64>,
    g_skel: &mut [Matrix2D],
    h_2e: &mut Matrix2D,
) {
    accumulate_4c_pass_impl(mol, basis, p_tot, None, c_j, c_k, omega, g_skel, None, h_2e);
}

#[allow(clippy::too_many_arguments)]
fn accumulate_4c_pass_impl(
    mol: &Molecule,
    basis: &BasisSet,
    p_tot: &Matrix2D,
    spin_p: Option<(&Matrix2D, &Matrix2D)>,
    c_j: f64,
    c_k: f64,
    omega: Option<f64>,
    g_skel: &mut [Matrix2D],
    g_skel_b: Option<&mut [Matrix2D]>,
    h_2e: &mut Matrix2D,
) {
    if c_j.abs() < 1e-15 && c_k.abs() < 1e-15 {
        return;
    }
    let n = basis.n_ao;
    let n_atoms = mol.atoms.len();
    let dim = 3 * n_atoms;
    let shells = &basis.shells;
    let screening = SchwarzScreening::new(basis, 1e-12);

    let g_locks: Vec<Mutex<Matrix2D>> = (0..dim).map(|_| Mutex::new(Matrix2D::zeros(n, n))).collect();
    let g_b_locks: Option<Vec<Mutex<Matrix2D>>> = if g_skel_b.is_some() {
        Some((0..dim).map(|_| Mutex::new(Matrix2D::zeros(n, n))).collect())
    } else {
        None
    };
    let h_lock = Mutex::new(Matrix2D::zeros(dim, dim));

    let mut quartets: Vec<(usize, usize, usize, usize)> = Vec::new();
    for si in 0..shells.len() {
        for sj in 0..=si {
            let ij = si * (si + 1) / 2 + sj;
            for sk in 0..shells.len() {
                for sl in 0..=sk {
                    let kl = sk * (sk + 1) / 2 + sl;
                    if kl > ij {
                        continue;
                    }
                    let bound = screening.bound(si, sj) * screening.bound(sk, sl);
                    if bound < 1e-12 {
                        continue;
                    }
                    let ai = shells[si].atom_index;
                    let aj = shells[sj].atom_index;
                    let ak = shells[sk].atom_index;
                    let al = shells[sl].atom_index;
                    if ai == aj && ai == ak && ai == al {
                        continue;
                    }
                    quartets.push((si, sj, sk, sl));
                }
            }
        }
    }

    quartets.into_par_iter().for_each_init(
        || vec![0.0f64; dim * dim],
        |local_h, (si, sj, sk, sl)| {
            local_h.fill(0.0);
            let perms = distinct_quartet_slot_perms(si, sj, sk, sl);
            let sh_a = &shells[si];
            let sh_b = &shells[sj];
            let sh_c = &shells[sk];
            let sh_d = &shells[sl];
            let comps_a = sh_a.components();
            let comps_b = sh_b.components();
            let comps_c = sh_c.components();
            let comps_d = sh_d.components();
            let na = comps_a.len();
            let nb = comps_b.len();
            let nc = comps_c.len();
            let nd = comps_d.len();

            // Precompute AO two-body Hessian density weights W[ia,ib,ic,id] and check if quartet can contribute
            let mut weights_2e = vec![0.0f64; na * nb * nc * nd];
            let mut max_w_2e = 0.0f64;
            let mut any_p = false;
            for ia in 0..na {
                for ib in 0..nb {
                    for ic in 0..nc {
                        for id in 0..nd {
                            let ao_of = [
                                sh_a.ao_offset + ia,
                                sh_b.ao_offset + ib,
                                sh_c.ao_offset + ic,
                                sh_d.ao_offset + id,
                            ];
                            let mut w_sum = 0.0f64;
                            for p in &perms {
                                let m0 = ao_of[p[0]];
                                let m1 = ao_of[p[1]];
                                let m2 = ao_of[p[2]];
                                let m3 = ao_of[p[3]];
                                let p23 = p_tot.get(m2, m3);
                                let p13 = p_tot.get(m1, m3);
                                if p23.abs() > 1e-16 || p13.abs() > 1e-16 {
                                    any_p = true;
                                }
                                let p01 = p_tot.get(m0, m1);
                                let k_term = if let Some((pa, pb)) = spin_p {
                                    c_k * (pa.get(m0, m2) * pa.get(m1, m3)
                                        + pb.get(m0, m2) * pb.get(m1, m3))
                                } else {
                                    0.5 * c_k * p_tot.get(m0, m2) * p13
                                };
                                w_sum += 0.5 * (c_j * p01 * p23 - k_term);
                            }
                            weights_2e[((ia * nb + ib) * nc + ic) * nd + id] = w_sum;
                            max_w_2e = max_w_2e.max(w_sum.abs());
                        }
                    }
                }
            }
            if !any_p && max_w_2e < 1e-18 {
                return;
            }

            let atom_a = sh_a.atom_index;
            let atom_b = sh_b.atom_index;
            let atom_c = sh_c.atom_index;
            let atom_d = sh_d.atom_index;
            let need_a = atom_a != atom_d;
            let need_b = atom_b != atom_d;
            let need_c = atom_c != atom_d;

            let max_ab = (sh_a.shell_type.angular_momentum() + sh_b.shell_type.angular_momentum())
                as usize
                + if need_a || need_b { 2 } else { 0 };
            let max_cd = (sh_c.shell_type.angular_momentum() + sh_d.shell_type.angular_momentum())
                as usize
                + if need_c { 2 } else { 0 };

            let n_abcd = na * nb * nc * nd;
            // d1_abc: 9 Cartesian first derivatives (A_x..z, B_x..z, C_x..z) per AO quartet
            let mut d1_abc = vec![0.0f64; 9 * n_abcd];

            HESS_VRR_SCRATCH.with(|cell| {
                let mut scratch = cell.borrow_mut();
                for (pa_idx, pa) in sh_a.primitives.iter().enumerate() {
                    for (pb_idx, pb) in sh_b.primitives.iter().enumerate() {
                        let pair_ab = GaussianPair::new(pa.exponent, sh_a.center, pb.exponent, sh_b.center);
                        if pair_ab.kab < 1e-16 {
                            continue;
                        }
                        for (pc_idx, pc) in sh_c.primitives.iter().enumerate() {
                            for (pd_idx, pd) in sh_d.primitives.iter().enumerate() {
                                let pair_cd =
                                    GaussianPair::new(pc.exponent, sh_c.center, pd.exponent, sh_d.center);
                                if pair_ab.kab * pair_cd.kab < 1e-18 {
                                    continue;
                                }
                                let c_abcd = pa.coeff * pb.coeff * pc.coeff * pd.coeff;
                                let rec = EriPairData::new_with_omega_scratch(
                                    &mut scratch,
                                    pair_ab,
                                    pair_cd,
                                    max_ab,
                                    max_cd,
                                    omega,
                                );

                                let alpha = pa.exponent;
                                let beta = pb.exponent;
                                let gamma_c = pc.exponent;

                                for (ia, &ca) in comps_a.iter().enumerate() {
                                    let na_norm = sh_a.primitive_norm_for(pa_idx, ca);
                                    for (ib, &cb) in comps_b.iter().enumerate() {
                                        let nab_norm = na_norm * sh_b.primitive_norm_for(pb_idx, cb);
                                        for (ic, &cc) in comps_c.iter().enumerate() {
                                            let nabc_norm = nab_norm * sh_c.primitive_norm_for(pc_idx, cc);
                                            for (id, &cd) in comps_d.iter().enumerate() {
                                                let weight = c_abcd
                                                    * nabc_norm
                                                    * sh_d.primitive_norm_for(pd_idx, cd);
                                                let q_idx = ((ia * nb + ib) * nc + ic) * nd + id;
                                                let w_h = weight * weights_2e[q_idx];

                                                let ca_i = ca.map(|v| v as i32);
                                                let cb_i = cb.map(|v| v as i32);
                                                let cc_i = cc.map(|v| v as i32);
                                                let cd_u = cd;

                                                let mut eval4 = |ia_s: [i32; 3],
                                                                 ib_s: [i32; 3],
                                                                 ic_s: [i32; 3]|
                                                 -> f64 {
                                                    if ia_s.iter().any(|&v| v < 0)
                                                        || ib_s.iter().any(|&v| v < 0)
                                                        || ic_s.iter().any(|&v| v < 0)
                                                    {
                                                        0.0
                                                    } else {
                                                        rec.hrr_bra_with_scratch(
                                                            &mut scratch,
                                                            ia_s.map(|v| v as u8),
                                                            ib_s.map(|v| v as u8),
                                                            ic_s.map(|v| v as u8),
                                                            cd_u,
                                                        )
                                                    }
                                                };

                                                // First derivs on A, B, C
                                                for axis in 0..3 {
                                                    if need_a {
                                                        let d_a = eri_d1(&ca_i, alpha, axis, |x| {
                                                            eval4(x, cb_i, cc_i)
                                                        });
                                                        d1_abc[axis * n_abcd + q_idx] += weight * d_a;
                                                    }
                                                    if need_b {
                                                        let d_b = eri_d1(&cb_i, beta, axis, |x| {
                                                            eval4(ca_i, x, cc_i)
                                                        });
                                                        d1_abc[(3 + axis) * n_abcd + q_idx] +=
                                                            weight * d_b;
                                                    }
                                                    if need_c {
                                                        let d_c = eri_d1(&cc_i, gamma_c, axis, |x| {
                                                            eval4(ca_i, cb_i, x)
                                                        });
                                                        d1_abc[(6 + axis) * n_abcd + q_idx] +=
                                                            weight * d_c;
                                                    }
                                                }

                                                // Second derivs on unique (A, B, C) blocks with D from translational invariance
                                                if w_h.abs() > 1e-18 {
                                                    let mut d2_block = [[0.0f64; 9]; 9];
                                                    // Diagonal blocks AA (0..3), BB (3..6), CC (6..9)
                                                    if need_a {
                                                        for q in 0..3 {
                                                            for p in q..3 {
                                                                let v = eri_d2_same(&ca_i, alpha, q, p, |x| {
                                                                    eval4(x, cb_i, cc_i)
                                                                });
                                                                d2_block[q][p] = v;
                                                                d2_block[p][q] = v;
                                                            }
                                                        }
                                                    }
                                                    if need_b {
                                                        for q in 0..3 {
                                                            for p in q..3 {
                                                                let v = eri_d2_same(&cb_i, beta, q, p, |x| {
                                                                    eval4(ca_i, x, cc_i)
                                                                });
                                                                d2_block[3 + q][3 + p] = v;
                                                                d2_block[3 + p][3 + q] = v;
                                                            }
                                                        }
                                                    }
                                                    if need_c {
                                                        for q in 0..3 {
                                                            for p in q..3 {
                                                                let v = eri_d2_same(&cc_i, gamma_c, q, p, |x| {
                                                                    eval4(ca_i, cb_i, x)
                                                                });
                                                                d2_block[6 + q][6 + p] = v;
                                                                d2_block[6 + p][6 + q] = v;
                                                            }
                                                        }
                                                    }
                                                    // Mixed blocks AB, AC, BC
                                                    if need_a && need_b {
                                                        for q in 0..3 {
                                                            for p in 0..3 {
                                                                let v = eri_d2_cross(
                                                                    &ca_i,
                                                                    alpha,
                                                                    q,
                                                                    &cb_i,
                                                                    beta,
                                                                    p,
                                                                    |xa, xb| eval4(xa, xb, cc_i),
                                                                );
                                                                d2_block[q][3 + p] = v;
                                                                d2_block[3 + p][q] = v;
                                                            }
                                                        }
                                                    }
                                                    if need_a && need_c {
                                                        for q in 0..3 {
                                                            for p in 0..3 {
                                                                let v = eri_d2_cross(
                                                                    &ca_i,
                                                                    alpha,
                                                                    q,
                                                                    &cc_i,
                                                                    gamma_c,
                                                                    p,
                                                                    |xa, xc| eval4(xa, cb_i, xc),
                                                                );
                                                                d2_block[q][6 + p] = v;
                                                                d2_block[6 + p][q] = v;
                                                            }
                                                        }
                                                    }
                                                    if need_b && need_c {
                                                        for q in 0..3 {
                                                            for p in 0..3 {
                                                                let v = eri_d2_cross(
                                                                    &cb_i,
                                                                    beta,
                                                                    q,
                                                                    &cc_i,
                                                                    gamma_c,
                                                                    p,
                                                                    |xb, xc| eval4(ca_i, xb, xc),
                                                                );
                                                                d2_block[3 + q][6 + p] = v;
                                                                d2_block[6 + p][3 + q] = v;
                                                            }
                                                        }
                                                    }

                                                    // Scatter all 4 center labels (A, B, C, D) via D = -(A+B+C)
                                                    let atoms = [atom_a, atom_b, atom_c];
                                                    for r_c in 0..3 {
                                                        for q in 0..3 {
                                                            let x = atoms[r_c] * 3 + q;
                                                            let dx = atom_d * 3 + q;
                                                            for c_c in 0..3 {
                                                                for p in 0..3 {
                                                                    let y = atoms[c_c] * 3 + p;
                                                                    let dy = atom_d * 3 + p;
                                                                    let val = w_h * d2_block[r_c * 3 + q][c_c * 3 + p];
                                                                    local_h[x * dim + y] += val;
                                                                    local_h[dx * dim + y] -= val;
                                                                    local_h[x * dim + dy] -= val;
                                                                    local_h[dx * dim + dy] += val;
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
                    }
                }
            });

            // Scatter G^{[x]} into the 4 center atoms' coordinates using d1_abc and perms
            let atoms4 = [atom_a, atom_b, atom_c, atom_d];
            for (c_idx, &atom) in atoms4.iter().enumerate() {
                for q in 0..3 {
                    let coord = atom * 3 + q;
                    let mut m_lock = g_locks[coord].lock().expect("g_skel lock");
                    let mut mb_lock = g_b_locks
                        .as_ref()
                        .map(|v| v[coord].lock().expect("g_skel_b lock"));
                    for ia in 0..na {
                        for ib in 0..nb {
                            for ic in 0..nc {
                                for id in 0..nd {
                                    let q_idx = ((ia * nb + ib) * nc + ic) * nd + id;
                                    let d1_val = if c_idx < 3 {
                                        d1_abc[(c_idx * 3 + q) * n_abcd + q_idx]
                                    } else {
                                        -(d1_abc[q * n_abcd + q_idx]
                                            + d1_abc[(3 + q) * n_abcd + q_idx]
                                            + d1_abc[(6 + q) * n_abcd + q_idx])
                                    };
                                    if d1_val.abs() < 1e-18 {
                                        continue;
                                    }
                                    let ao_of = [
                                        sh_a.ao_offset + ia,
                                        sh_b.ao_offset + ib,
                                        sh_c.ao_offset + ic,
                                        sh_d.ao_offset + id,
                                    ];
                                    for p in &perms {
                                        let m0 = ao_of[p[0]];
                                        let m1 = ao_of[p[1]];
                                        let m2 = ao_of[p[2]];
                                        let m3 = ao_of[p[3]];
                                        if c_j != 0.0 {
                                            let jv = c_j * d1_val * p_tot.get(m2, m3);
                                            m_lock.add_assign_at(m0, m1, jv);
                                            if let Some(ref mut mb) = mb_lock {
                                                mb.add_assign_at(m0, m1, jv);
                                            }
                                        }
                                        if c_k != 0.0 {
                                            if let Some((pa, pb)) = spin_p {
                                                m_lock.add_assign_at(
                                                    m0,
                                                    m2,
                                                    -c_k * d1_val * pa.get(m1, m3),
                                                );
                                                if let Some(ref mut mb) = mb_lock {
                                                    mb.add_assign_at(
                                                        m0,
                                                        m2,
                                                        -c_k * d1_val * pb.get(m1, m3),
                                                    );
                                                }
                                            } else {
                                                m_lock.add_assign_at(
                                                    m0,
                                                    m2,
                                                    -0.5 * c_k * d1_val * p_tot.get(m1, m3),
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if local_h.iter().any(|&v| v != 0.0) {
                let mut hl = h_lock.lock().expect("h2e lock");
                for (d, s) in hl.data.iter_mut().zip(local_h.iter()) {
                    *d += *s;
                }
            }
        },
    );

    for (dst, lk) in g_skel.iter_mut().zip(g_locks.into_iter()) {
        let m = lk.into_inner().expect("g_skel inner");
        for (d, s) in dst.data.iter_mut().zip(m.data.iter()) {
            *d += *s;
        }
    }
    if let (Some(dst_b), Some(b_locks)) = (g_skel_b, g_b_locks) {
        for (dst, lk) in dst_b.iter_mut().zip(b_locks.into_iter()) {
            let m = lk.into_inner().expect("g_skel_b inner");
            for (d, s) in dst.data.iter_mut().zip(m.data.iter()) {
                *d += *s;
            }
        }
    }
    let h_pass = h_lock.into_inner().expect("h2e inner");
    for (d, s) in h_2e.data.iter_mut().zip(h_pass.data.iter()) {
        *d += *s;
    }
}

#[inline]
fn distinct_quartet_slot_perms(si: usize, sj: usize, sk: usize, sl: usize) -> Vec<[usize; 4]> {
    let sh = [si, sj, sk, sl];
    let raw_slots = [
        [0usize, 1, 2, 3],
        [1, 0, 2, 3],
        [0, 1, 3, 2],
        [1, 0, 3, 2],
        [2, 3, 0, 1],
        [3, 2, 0, 1],
        [2, 3, 1, 0],
        [3, 2, 1, 0],
    ];
    let mut seen = Vec::with_capacity(8);
    let mut out = Vec::with_capacity(8);
    for sl_perm in raw_slots {
        let key = [sh[sl_perm[0]], sh[sl_perm[1]], sh[sl_perm[2]], sh[sl_perm[3]]];
        if !seen.contains(&key) {
            seen.push(key);
            out.push(sl_perm);
        }
    }
    out
}

#[inline]
fn eri_d1<F: FnMut([i32; 3]) -> f64>(
    c: &[i32; 3],
    exp: f64,
    axis: usize,
    mut f: F,
) -> f64 {
    let mut sum = 0.0;
    for (coef, l) in deriv1_ladder(c[axis], exp) {
        if coef != 0.0 && l >= 0 {
            let mut cc = *c;
            cc[axis] = l;
            sum += coef * f(cc);
        }
    }
    sum
}

#[inline]
fn eri_d2_same<F: FnMut([i32; 3]) -> f64>(
    c: &[i32; 3],
    exp: f64,
    q: usize,
    p: usize,
    mut f: F,
) -> f64 {
    let mut sum = 0.0;
    if q == p {
        for (coef, l) in deriv2_same_ladder(c[q], exp) {
            if coef != 0.0 && l >= 0 {
                let mut cc = *c;
                cc[q] = l;
                sum += coef * f(cc);
            }
        }
    } else {
        for (c1, l1) in deriv1_ladder(c[q], exp) {
            if c1 == 0.0 || l1 < 0 {
                continue;
            }
            for (c2, l2) in deriv1_ladder(c[p], exp) {
                if c2 == 0.0 || l2 < 0 {
                    continue;
                }
                let mut cc = *c;
                cc[q] = l1;
                cc[p] = l2;
                sum += (c1 * c2) * f(cc);
            }
        }
    }
    sum
}

#[inline]
fn eri_d2_cross<F: FnMut([i32; 3], [i32; 3]) -> f64>(
    c1: &[i32; 3],
    e1: f64,
    q: usize,
    c2: &[i32; 3],
    e2: f64,
    p: usize,
    mut f: F,
) -> f64 {
    let mut sum = 0.0;
    for (coef1, l1) in deriv1_ladder(c1[q], e1) {
        if coef1 == 0.0 || l1 < 0 {
            continue;
        }
        for (coef2, l2) in deriv1_ladder(c2[p], e2) {
            if coef2 == 0.0 || l2 < 0 {
                continue;
            }
            let mut cc1 = *c1;
            cc1[q] = l1;
            let mut cc2 = *c2;
            cc2[p] = l2;
            sum += (coef1 * coef2) * f(cc1, cc2);
        }
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::derivatives::{nuclear_repulsion_derivative_with_basis, one_electron_derivative};
    use calchem_int::DirectFockEngine;
    use calchem_model::Atom;

    fn test_water() -> Molecule {
        Molecule::new(
            vec![
                Atom::from_angstrom("O", [0.0, 0.0, 0.1173]).unwrap(),
                Atom::from_angstrom("H", [0.0, 0.7572, -0.4692]).unwrap(),
                Atom::from_angstrom("H", [0.0, -0.7572, -0.4692]).unwrap(),
            ],
            0,
            1,
        )
    }

    fn make_dens(n: usize) -> (Matrix2D, Matrix2D) {
        let mut p = Matrix2D::zeros(n, n);
        let mut w = Matrix2D::zeros(n, n);
        for i in 0..n {
            for j in 0..=i {
                let pv = if i == j {
                    0.35 + 0.02 * (i as f64)
                } else {
                    0.04 * (((i + j) % 5) as f64 - 2.0)
                };
                let wv = if i == j {
                    -0.25 - 0.01 * (i as f64)
                } else {
                    -0.02 * (((i * 3 + j) % 7) as f64 - 3.0)
                };
                p.set(i, j, pv);
                p.set(j, i, pv);
                w.set(i, j, wv);
                w.set(j, i, wv);
            }
        }
        (p, w)
    }

    fn trace_prod(a: &Matrix2D, b: &Matrix2D) -> f64 {
        a.data.iter().zip(b.data.iter()).map(|(x, y)| x * y).sum()
    }

    fn fd4(f: &dyn Fn(f64) -> f64, h: f64) -> f64 {
        (-f(2.0 * h) + 8.0 * f(h) - 8.0 * f(-h) + f(-2.0 * h)) / (12.0 * h)
    }

    #[test]
    fn one_electron_and_dipole_hessians_match_4pt_fd() {
        let mol = test_water();
        let basis = BasisSet::basis_6_31gd(&mol).unwrap();
        let (p, w) = make_dens(basis.n_ao);
        let res = one_electron_hessian_and_skeleton(&mol, &basis, &p, &w);
        let (dip_ao, dip_d) = dipole_deriv_explicit(&mol, &basis, &p);

        let h = 5e-4;
        for col in 0..9 {
            let a = col / 3;
            let q_ax = col % 3;

            let (ds_ref, dt_ref, dv_ref) = one_electron_derivative(&mol, &basis, a, q_ax);
            for i in 0..ds_ref.data.len() {
                assert!((res.ds[col].data[i] - ds_ref.data[i]).abs() < 1e-12);
                assert!((res.dh[col].data[i] - (dt_ref.data[i] + dv_ref.data[i])).abs() < 1e-12);
            }

            // Explicit dipole derivative vs 4-pt FD of Tr(P * D_q)
            for q in 0..3 {
                let d_fd = fd4(
                    &|delta| {
                        let mut m_s = mol.clone();
                        m_s.atoms[a].position_bohr[q_ax] += delta;
                        let b_s = BasisSet::basis_6_31gd(&m_s).unwrap();
                        let (d_ao, _) = dipole_deriv_explicit(&m_s, &b_s, &p);
                        trace_prod(&p, &d_ao[q])
                    },
                    h,
                );
                assert!(
                    (dip_d[col][q] - d_fd).abs() < 1e-10,
                    "dipole deriv col={col} q={q}: ana={} fd={d_fd}",
                    dip_d[col][q]
                );
            }

            // Nuclear repulsion Hessian vs 4-pt FD
            for row in 0..9 {
                let b = row / 3;
                let p_ax = row % 3;
                let nn_fd = fd4(
                    &|delta| {
                        let mut m_s = mol.clone();
                        m_s.atoms[a].position_bohr[q_ax] += delta;
                        let b_s = BasisSet::basis_6_31gd(&m_s).unwrap();
                        nuclear_repulsion_derivative_with_basis(&m_s, &b_s, b, p_ax)
                    },
                    h,
                );
                assert!((res.hess_nn.get(row, col) - nn_fd).abs() < 1e-10);
            }

            // -Tr(W S^{(xy)}) + Tr(P h^{(xy)}) vs 4-pt FD of fixed-(P,W) 1e gradient
            for row in 0..9 {
                let b = row / 3;
                let p_ax = row % 3;
                let h1e_fd = fd4(
                    &|delta| {
                        let mut m_s = mol.clone();
                        m_s.atoms[a].position_bohr[q_ax] += delta;
                        let b_s = BasisSet::basis_6_31gd(&m_s).unwrap();
                        let (ds_b, dt_b, dv_b) = one_electron_derivative(&m_s, &b_s, b, p_ax);
                        trace_prod(&p, &dt_b) + trace_prod(&p, &dv_b) - trace_prod(&w, &ds_b)
                    },
                    h,
                );
                let h1e_ana = res.hess_h.get(row, col) + res.hess_s.get(row, col);
                assert!(
                    (h1e_ana - h1e_fd).abs() < 1e-9,
                    "1e hess ({row},{col}): ana={h1e_ana} fd={h1e_fd}"
                );
            }
        }
        let _ = dip_ao;
    }

    #[test]
    fn eri_4c_skeleton_and_hessian_match_4pt_fd_standard_and_rsh() {
        let mol = test_water();
        let basis = BasisSet::basis_6_31gd(&mol).unwrap();
        let (p, _) = make_dens(basis.n_ao);

        for (c_hf, omega, lr_beta) in [(0.20, None, 0.0), (0.222036, Some(0.2), 0.777964)] {
            let (g_skel, h_2e) =
                eri_4c_skeleton_and_hessian(&mol, &basis, &p, c_hf, omega, lr_beta);

            let build_g = |m_s: &Molecule| -> Matrix2D {
                let b_s = BasisSet::basis_6_31gd(m_s).unwrap();
                let eng = DirectFockEngine::new(&b_s, 1e-13);
                let (mut g_data, _) = eng.build_rks_bounded(&b_s, &p.data, c_hf, 1e-13, 1);
                if let Some(om) = omega {
                    let k_lr = eng.build_k_with_omega(&b_s, &p.data, Some(om));
                    for idx in 0..g_data.len() {
                        g_data[idx] -= 0.5 * lr_beta * k_lr[idx];
                    }
                }
                Matrix2D {
                    rows: b_s.n_ao,
                    cols: b_s.n_ao,
                    data: g_data,
                }
            };

            let h = 5e-4;
            for col in 0..9 {
                let a = col / 3;
                let q_ax = col % 3;
                let shift = |delta: f64| -> Molecule {
                    let mut m = mol.clone();
                    m.atoms[a].position_bohr[q_ax] += delta;
                    m
                };
                let gp2 = build_g(&shift(2.0 * h));
                let gp1 = build_g(&shift(h));
                let gm1 = build_g(&shift(-h));
                let gm2 = build_g(&shift(-2.0 * h));

                let mut max_g_err = 0.0f64;
                for idx in 0..g_skel[col].data.len() {
                    let fd = (-gp2.data[idx] + 8.0 * gp1.data[idx] - 8.0 * gm1.data[idx] + gm2.data[idx])
                        / (12.0 * h);
                    max_g_err = max_g_err.max((g_skel[col].data[idx] - fd).abs());
                }
                assert!(
                    max_g_err < 1e-9,
                    "4c G_skel omega={omega:?} col={col} err={max_g_err}"
                );
            }

            let eval_g_fixed = |m_s: &Molecule, atom: usize, axis: usize| -> f64 {
                let b_s = BasisSet::basis_6_31gd(m_s).unwrap();
                let (gs, _) = eri_4c_skeleton_and_hessian(m_s, &b_s, &p, c_hf, omega, lr_beta);
                0.5 * trace_prod(&p, &gs[atom * 3 + axis])
            };
            for col in 0..9 {
                let a = col / 3;
                let q_ax = col % 3;
                for row in 0..9 {
                    let b = row / 3;
                    let p_ax = row % 3;
                    let h_fd = fd4(
                        &|delta| {
                            let mut m_s = mol.clone();
                            m_s.atoms[a].position_bohr[q_ax] += delta;
                            eval_g_fixed(&m_s, b, p_ax)
                        },
                        h,
                    );
                    assert!(
                        (h_2e.get(row, col) - h_fd).abs() < 1e-8,
                        "4c H_2e omega={omega:?} ({row},{col}): ana={} fd={h_fd}",
                        h_2e.get(row, col)
                    );
                }
            }
        }
    }
}
