//! Range-Separated Gaussian Density Fitting (`RSGDF` / `GDF`) periodic two-electron engine
//! (Sun et al., *J. Chem. Phys.* **2017**, *147*, 164119; *J. Chem. Phys.* **2020**, *153*, 134101).
//!
//! Splits the periodic Coulomb kernel into:
//! - Short-range `erfc(omega * r)/r` evaluated by exact analytical real-space 2c/3c lattice sums
//! - Long-range `erf(omega * r)/r` evaluated by exact analytical McMurchie-Davidson Gaussian
//!   Fourier transforms on a compact reciprocal-lattice `G`-vector grid
//! - Exact `G = 0` auxiliary monopole subtraction (`J_{PQ}(0) -= (pi/(vol*w^2)) Q_P Q_Q`,
//!   `J_{P,mu,nu}(k,k) -= (pi/(vol*w^2)) Q_P S_{mu,nu}(k)`)
//! - Exact `exxdiv = "ewald"` Born–von Karman Madelung correction for full-range Hartree–Fock
//!   and hybrid exchange (`KRHF`, `B3LYP`, `PBE0`), plus finite-`G=0` short-range exchange
//!   for screened hybrids (`HSE06`, `omega = 0.11 a0^-1`).

use crate::boys::boys_batch;
use crate::cosx::{hermite_tuv_idx, n_hermite_terms};
use crate::density_fitting::{AuxiliaryBasisSet, AuxiliaryShell};
use crate::pbc::ewald::compute_madelung_constant;
use crate::pbc::lattice::{build_g_vectors, build_lattice_vectors, max_atom_span_bohr};
use crate::pbc::one_electron::{
    assemble_vnuc_lr_k, aux_shell_ft_into, bloch_sum, boys_sr_batch, compute_vnuc_sr_realspace,
    shell_pair_ft_into, PbcOneElectronData,
};
use crate::primitive::GaussianPair;
use calchem_basis::BasisSet;
use calchem_model::{CalcError, KPoint, PeriodicCell};
use calchem_tensor::{c64, cmatmul, cmatmul_ab_herm, eigh_herm, CMatrix2D};
use rayon::prelude::*;
use std::collections::HashMap;
use std::f64::consts::PI;

/// Selects a well-balanced range-separation parameter `omega` (Bohr^-1) for RSGDF.
pub fn auto_rsgdf_omega(cell: &PeriodicCell) -> f64 {
    (2.1 / cell.volume_bohr3.cbrt()).clamp(0.35, 0.55)
}

/// Selects a compact auxiliary basis for periodic RSGDF (`def2-universal-jfit` for pure DFT,
/// `def2-universal-jkfit` for exact-exchange hybrids, falling back to even-tempered auto-JFit).
pub fn build_pbc_aux_basis(
    cell: &PeriodicCell,
    primary: &BasisSet,
    need_exchange: bool,
) -> AuxiliaryBasisSet {
    let mut shells = Vec::new();
    let mut ao_offset = 0usize;
    let mut all_ok = true;
    for (atom_idx, atom) in cell.molecule.atoms.iter().enumerate() {
        let loaded = if need_exchange {
            calchem_basis::load_def2_jkfit_for_element(atom.z)
        } else {
            calchem_basis::load_def2_jfit_for_element(atom.z)
        };
        let Some(raw_shells) = loaded else {
            all_ok = false;
            break;
        };
        for (st, exps, coeffs) in raw_shells {
            if st.angular_momentum() > 3 {
                continue;
            }
            let n_fn = st.n_ao();
            shells.push(AuxiliaryShell {
                atom_index: atom_idx,
                center: atom.position_bohr,
                shell_type: st,
                exponents: exps,
                coeffs,
                ao_offset,
            });
            ao_offset += n_fn;
        }
    }
    if all_ok && ao_offset > 0 {
        AuxiliaryBasisSet {
            name: if need_exchange {
                "def2-universal-jkfit".to_string()
            } else {
                "def2-universal-jfit".to_string()
            },
            shells,
            n_aux: ao_offset,
        }
    } else {
        AuxiliaryBasisSet::build_auto_jfit_with_max_l(cell.molecule_ref(), primary, 3)
    }
}

/// Evaluates the exact short-range 2-center primitive auxiliary integral
/// `(sh_p(0) | erfc(omega r)/r | sh_q(T))` using McMurchie-Davidson Hermite Coulomb integrals.
fn shell_2c_sr_block(
    sh_p: &AuxiliaryShell,
    sh_q: &AuxiliaryShell,
    t_shift: [f64; 3],
    omega: f64,
    out: &mut [f64],
) {
    let cp = sh_p.components();
    let cq = sh_q.components();
    let np = cp.len();
    let nq = cq.len();
    out[..np * nq].fill(0.0);

    let cq_pos = [
        sh_q.center[0] + t_shift[0],
        sh_q.center[1] + t_shift[1],
        sh_q.center[2] + t_shift[2],
    ];
    let dx = sh_p.center[0] - cq_pos[0];
    let dy = sh_p.center[1] - cq_pos[1];
    let dz = sh_p.center[2] - cq_pos[2];
    let pq2 = dx * dx + dy * dy + dz * dz;
    let lp_max = sh_p.shell_type.angular_momentum() as usize;
    let lq_max = sh_q.shell_type.angular_momentum() as usize;
    let max_m = lp_max + lq_max;

    let mut boys_vals = [0.0f64; 16];
    let mut r_tab = [0.0f64; 384];

    for (&ap, &kp) in sh_p.exponents.iter().zip(sh_p.coeffs.iter()) {
        let mut norms_p = [0.0f64; 15];
        for (ip, &lp) in cp.iter().enumerate() {
            norms_p[ip] = kp * calchem_basis::primitive_norm(ap, lp);
        }
        for (&aq, &kq) in sh_q.exponents.iter().zip(sh_q.coeffs.iter()) {
            let rho = ap * aq / (ap + aq);
            let theta = omega / omega.hypot(rho.sqrt());
            let sqrt_ts = theta * (rho * pq2).sqrt();
            if sqrt_ts > 6.2 {
                continue;
            }
            let pref = 2.0 * PI.powf(2.5) / (ap * aq * (ap + aq).sqrt());
            boys_sr_batch(max_m, rho * pq2, theta, &mut boys_vals[..=max_m]);
            let n_h = n_hermite_terms(max_m);
            eval_md_r_table(max_m, rho, [dx, dy, dz], &boys_vals[..=max_m], &mut r_tab[..n_h]);

            let ex = crate::pbc::one_electron::md_e_1d(lp_max, 0, ap, 0.0, 0.0);
            let fx = crate::pbc::one_electron::md_e_1d(lq_max, 0, aq, 0.0, 0.0);

            for (ip, &lp) in cp.iter().enumerate() {
                let wp = pref * norms_p[ip];
                let (px, py, pz) = (lp[0] as usize, lp[1] as usize, lp[2] as usize);
                for (iq, &lq) in cq.iter().enumerate() {
                    let wq = kq * calchem_basis::primitive_norm(aq, lq);
                    let (qx, qy, qz) = (lq[0] as usize, lq[1] as usize, lq[2] as usize);
                    let mut sum = 0.0f64;
                    for tx in 0..=px {
                        let ex_v = ex[px * 5][tx];
                        if ex_v == 0.0 {
                            continue;
                        }
                        for ux in 0..=qx {
                            let sgn_x = if ux & 1 == 1 { -1.0 } else { 1.0 };
                            let wx = ex_v * fx[qx * 5][ux] * sgn_x;
                            if wx == 0.0 {
                                continue;
                            }
                            for ty in 0..=py {
                                let ey_v = ex[py * 5][ty];
                                if ey_v == 0.0 {
                                    continue;
                                }
                                for uy in 0..=qy {
                                    let sgn_y = if uy & 1 == 1 { -1.0 } else { 1.0 };
                                    let wxy = wx * ey_v * fx[qy * 5][uy] * sgn_y;
                                    if wxy == 0.0 {
                                        continue;
                                    }
                                    for tz in 0..=pz {
                                        let ez_v = ex[pz * 5][tz];
                                        if ez_v == 0.0 {
                                            continue;
                                        }
                                        for uz in 0..=qz {
                                            let sgn_z = if uz & 1 == 1 { -1.0 } else { 1.0 };
                                            let wxyz = wxy * ez_v * fx[qz * 5][uz] * sgn_z;
                                            if wxyz == 0.0 {
                                                continue;
                                            }
                                            let idx = hermite_tuv_idx(tx + ux, ty + uy, tz + uz);
                                            sum += wxyz * r_tab[idx];
                                        }
                                    }
                                }
                            }
                        }
                    }
                    out[ip * nq + iq] += wp * wq * sum;
                }
            }
        }
    }
}

/// Evaluates McMurchie-Davidson Hermite Coulomb auxiliary integrals `R_{t,u,v}^0(rho, pq)`
/// given precomputed (full or short-range) Boys values `boys_vals[0..=max_m]`.
#[inline]
pub fn eval_md_r_table(
    max_m: usize,
    rho: f64,
    pq: [f64; 3],
    boys_vals: &[f64],
    r: &mut [f64],
) {
    let scale = -2.0 * rho;
    let mut pwr = 1.0f64;
    let mut r_base = [0.0f64; 20];
    for m in 0..=max_m {
        r_base[m] = pwr * boys_vals[m];
        pwr *= scale;
    }
    r[0] = r_base[max_m];
    let (px, py, pz) = (pq[0], pq[1], pq[2]);

    for step in 1..=max_m {
        let m = max_m - step;
        for d in (1..=step).rev() {
            for s in 0..=d {
                let t = d - s;
                for v in 0..=s {
                    let u = s - v;
                    let val = if t > 0 {
                        let mut acc = px * r[hermite_tuv_idx(t - 1, u, v)];
                        if t > 1 {
                            acc += ((t - 1) as f64) * r[hermite_tuv_idx(t - 2, u, v)];
                        }
                        acc
                    } else if u > 0 {
                        let mut acc = py * r[hermite_tuv_idx(0, u - 1, v)];
                        if u > 1 {
                            acc += ((u - 1) as f64) * r[hermite_tuv_idx(0, u - 2, v)];
                        }
                        acc
                    } else {
                        let mut acc = pz * r[hermite_tuv_idx(0, 0, v - 1)];
                        if v > 1 {
                            acc += ((v - 1) as f64) * r[hermite_tuv_idx(0, 0, v - 2)];
                        }
                        acc
                    };
                    r[hermite_tuv_idx(t, u, v)] = val;
                }
            }
        }
        r[0] = r_base[m];
    }
}

/// Evaluates the exact short-range 3-center primitive integral block
/// `(sh_p(T_p) | erfc(omega r)/r | sh_a(0) sh_b(T_b))` into row-major `(np * na * nb)`.
fn shell_3c_sr_block(
    sh_p: &AuxiliaryShell,
    tp: [f64; 3],
    sh_a: &calchem_basis::Shell,
    sh_b: &calchem_basis::Shell,
    tb: [f64; 3],
    omega: f64,
    out: &mut [f64],
) {
    let cp = sh_p.components();
    let ca = sh_a.components();
    let cb = sh_b.components();
    let np = cp.len();
    let na = ca.len();
    let nb = cb.len();
    out[..np * na * nb].fill(0.0);

    let p_ctr = [
        sh_p.center[0] + tp[0],
        sh_p.center[1] + tp[1],
        sh_p.center[2] + tp[2],
    ];
    let b_ctr = [
        sh_b.center[0] + tb[0],
        sh_b.center[1] + tb[1],
        sh_b.center[2] + tb[2],
    ];
    let lp_max = sh_p.shell_type.angular_momentum() as usize;
    let la_max = sh_a.shell_type.angular_momentum() as usize;
    let lb_max = sh_b.shell_type.angular_momentum() as usize;
    let lab_max = la_max + lb_max;
    let max_m = lp_max + lab_max;

    let mut boys_vals = [0.0f64; 20];
    let mut r_tab = [0.0f64; 384];

    for (&ap, &kp) in sh_p.exponents.iter().zip(sh_p.coeffs.iter()) {
        let ex_p = crate::pbc::one_electron::md_e_1d(lp_max, 0, ap, 0.0, 0.0);
        let mut norms_p = [0.0f64; 15];
        for (ip, &lmn_p) in cp.iter().enumerate() {
            norms_p[ip] = kp * calchem_basis::primitive_norm(ap, lmn_p);
        }
        for (pa_idx, pa) in sh_a.primitives.iter().enumerate() {
            for (pb_idx, pb) in sh_b.primitives.iter().enumerate() {
                let pair = GaussianPair::new(pa.exponent, sh_a.center, pb.exponent, b_ctr);
                if pair.kab < 1e-17 {
                    continue;
                }
                let q_ab = pair.gamma;
                let rho = ap * q_ab / (ap + q_ab);
                let theta = omega / omega.hypot(rho.sqrt());
                let dx = p_ctr[0] - pair.p[0];
                let dy = p_ctr[1] - pair.p[1];
                let dz = p_ctr[2] - pair.p[2];
                let pq2 = dx * dx + dy * dy + dz * dz;
                if theta * (rho * pq2).sqrt() > 6.2 {
                    continue;
                }
                let pref = 2.0 * PI.powf(2.5) / (ap * q_ab * (ap + q_ab).sqrt())
                    * pair.kab
                    * pa.coeff
                    * pb.coeff;
                if pref.abs() < 1e-17 {
                    continue;
                }
                boys_sr_batch(max_m, rho * pq2, theta, &mut boys_vals[..=max_m]);
                let n_h = n_hermite_terms(max_m);
                eval_md_r_table(max_m, rho, [dx, dy, dz], &boys_vals[..=max_m], &mut r_tab[..n_h]);

                let e_x = crate::pbc::one_electron::md_e_1d(la_max, lb_max, q_ab, pair.pa[0], pair.pb[0]);
                let e_y = crate::pbc::one_electron::md_e_1d(la_max, lb_max, q_ab, pair.pa[1], pair.pb[1]);
                let e_z = crate::pbc::one_electron::md_e_1d(la_max, lb_max, q_ab, pair.pa[2], pair.pb[2]);

                for (ia, &la) in ca.iter().enumerate() {
                    let norm_a = sh_a.primitive_norm_for(pa_idx, la);
                    let (ax, ay, az) = (la[0] as usize, la[1] as usize, la[2] as usize);
                    for (ib, &lb) in cb.iter().enumerate() {
                        let norm_b = sh_b.primitive_norm_for(pb_idx, lb);
                        let (bx, by, bz) = (lb[0] as usize, lb[1] as usize, lb[2] as usize);
                        let wab = pref * norm_a * norm_b;
                        let rx_row = &e_x[ax * 5 + bx];
                        let ry_row = &e_y[ay * 5 + by];
                        let rz_row = &e_z[az * 5 + bz];
                        for (ip, &lmn_p) in cp.iter().enumerate() {
                            let (px, py, pz) = (lmn_p[0] as usize, lmn_p[1] as usize, lmn_p[2] as usize);
                            let mut sum = 0.0f64;
                            for tp_x in 0..=px {
                                let ep_x = ex_p[px * 5][tp_x];
                                if ep_x == 0.0 {
                                    continue;
                                }
                                for t_x in 0..=(ax + bx) {
                                    let sgn_x = if t_x & 1 == 1 { -1.0 } else { 1.0 };
                                    let wx = ep_x * rx_row[t_x] * sgn_x;
                                    if wx == 0.0 {
                                        continue;
                                    }
                                    for tp_y in 0..=py {
                                        let ep_y = ex_p[py * 5][tp_y];
                                        if ep_y == 0.0 {
                                            continue;
                                        }
                                        for t_y in 0..=(ay + by) {
                                            let sgn_y = if t_y & 1 == 1 { -1.0 } else { 1.0 };
                                            let wxy = wx * ep_y * ry_row[t_y] * sgn_y;
                                            if wxy == 0.0 {
                                                continue;
                                            }
                                            for tp_z in 0..=pz {
                                                let ep_z = ex_p[pz * 5][tp_z];
                                                if ep_z == 0.0 {
                                                    continue;
                                                }
                                                for t_z in 0..=(az + bz) {
                                                    let sgn_z = if t_z & 1 == 1 { -1.0 } else { 1.0 };
                                                    let wxyz = wxy * ep_z * rz_row[t_z] * sgn_z;
                                                    if wxyz == 0.0 {
                                                        continue;
                                                    }
                                                    let idx = hermite_tuv_idx(
                                                        tp_x + t_x,
                                                        tp_y + t_y,
                                                        tp_z + t_z,
                                                    );
                                                    sum += wxyz * r_tab[idx];
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            out[(ip * na + ia) * nb + ib] += wab * norms_p[ip] * sum;
                        }
                    }
                }
            }
        }
    }
    let _ = boys_batch;
}

/// Evaluates the exact real-space `V_nuc^{0T}_SR + V_nuc^{LR}(k)` and stores `L_{P,mu,nu}(k1, k2)`
/// for all pairs `(k1, k2)` in the `kmesh`, plus optional short-range exchange kernel (`HSE06`).
#[derive(Debug, Clone)]
pub struct RsgdfEngine {
    pub cell: PeriodicCell,
    pub n_ao: usize,
    pub n_aux: usize,
    pub omega: f64,
    pub aux_basis: AuxiliaryBasisSet,
    pub kmesh: Vec<KPoint>,
    pub kmesh_dims: [usize; 3],
    pub ls_ao: Vec<[f64; 3]>,
    pub ls_sr: Vec<[f64; 3]>,
    pub g_vecs: Vec<[f64; 3]>,
    pub g_sq: Vec<f64>,
    pub one_e: PbcOneElectronData,
    /// `V_nuc(k)` for each k-point in `kmesh` (`n_ao x n_ao`).
    pub v_nuc_k: Vec<CMatrix2D>,
    /// `S(k)` for each k-point in `kmesh`.
    pub s_k: Vec<CMatrix2D>,
    /// `T(k)` for each k-point in `kmesh`.
    pub t_k: Vec<CMatrix2D>,
    /// Born–von Karman supercell Madelung constant `xi_sc` (for `exxdiv = "ewald"`).
    pub madelung_xi: f64,
    /// Fitted 3-center factors `L(k1, k2)` stored as flat `(n_aux x n_ao*n_ao)` per `(ik1, ik2)`.
    /// Index: `ik1 * n_k + ik2`.
    pub l_factors: Vec<CMatrix2D>,
    /// Optional auxiliary charge monopoles `Q_P = int chi_P(r) d^3r`.
    pub aux_charges: Vec<f64>,
    /// `J(q=0)^{-1/2}` metric inverse square root (`n_aux x n_aux`) for exact band-path `J(k)`.
    pub j0_inv_sqrt: CMatrix2D,
    /// Weighted auxiliary Fourier transforms `A_P(G) * w(G)` at `q = 0` (`n_aux x n_g`).
    pub aux_ft_w_0: CMatrix2D,
}

/// Canonicalizes a fractional k-vector into `[-0.5, 0.5)`.
#[inline]
fn wrap_k_frac(f: [f64; 3]) -> [f64; 3] {
    [
        (f[0] + 0.5).rem_euclid(1.0) - 0.5,
        (f[1] + 0.5).rem_euclid(1.0) - 0.5,
        (f[2] + 0.5).rem_euclid(1.0) - 0.5,
    ]
}

#[inline]
fn k_is_gamma(f: [f64; 3]) -> bool {
    let wf = wrap_k_frac(f);
    wf[0].abs() < 1e-9 && wf[1].abs() < 1e-9 && wf[2].abs() < 1e-9
}

impl RsgdfEngine {
    /// Builds the complete RSGDF engine (1e lattice sums, `V_nuc(k)`, 2c metrics `J(q)`,
    /// and fitted 3c factors `L(k1, k2)`) for `cell`, `basis`, and `kmesh`.
    pub fn build(
        cell: &PeriodicCell,
        basis: &BasisSet,
        kmesh: &[KPoint],
        kmesh_dims: [usize; 3],
        omega_override: Option<f64>,
        aux_basis_opt: Option<AuxiliaryBasisSet>,
    ) -> Result<Self, CalcError> {
        Self::build_with_exchange(cell, basis, kmesh, kmesh_dims, omega_override, aux_basis_opt, true)
    }

    /// Builds the RSGDF engine, skipping off-diagonal `(k1 != k2)` three-center tensors
    /// when `need_exchange == false` (pure DFT Coulomb-only speedup of `~N_k x`).
    pub fn build_with_exchange(
        cell: &PeriodicCell,
        basis: &BasisSet,
        kmesh: &[KPoint],
        kmesh_dims: [usize; 3],
        omega_override: Option<f64>,
        aux_basis_opt: Option<AuxiliaryBasisSet>,
        need_exchange: bool,
    ) -> Result<Self, CalcError> {
        let omega = omega_override.unwrap_or_else(|| auto_rsgdf_omega(cell));
        if !omega.is_finite() || omega <= 0.0 {
            return Err(CalcError::InvalidMolecule(format!(
                "Invalid RSGDF omega={omega}"
            )));
        }
        let aux_basis = match aux_basis_opt {
            Some(a) => a,
            None => build_pbc_aux_basis(cell, basis, need_exchange),
        };
        let n_ao = basis.n_ao;
        let n_aux = aux_basis.n_aux;
        let n_k = kmesh.len();
        let vol = cell.volume_bohr3;

        // Real-space cutoffs accounting for BOTH omega and Gaussian pair exponents:
        //   erfc(theta * sqrt(rho) * r) decays with alpha_eff = omega^2 * rho / (omega^2 + rho).
        let aux_alpha_min = aux_basis
            .shells
            .iter()
            .flat_map(|s| s.exponents.iter().copied())
            .filter(|&a| a > 0.0)
            .fold(f64::INFINITY, f64::min)
            .max(0.05);
        let prim_alpha_min = basis
            .shells
            .iter()
            .flat_map(|s| s.primitives.iter().map(|p| p.exponent))
            .filter(|&a| a > 0.0)
            .fold(f64::INFINITY, f64::min)
            .max(0.05);
        let span = max_atom_span_bohr(cell);
        let rho_2c_min = 0.5 * aux_alpha_min;
        let a_eff_2c = (omega * omega * rho_2c_min) / (omega * omega + rho_2c_min);
        let rcut_sr_2c = (5.6 / a_eff_2c.sqrt()).clamp(10.0, 32.0);
        let ls_sr_2c = build_lattice_vectors(cell, rcut_sr_2c + span);

        let gamma_ao_min = 2.0 * prim_alpha_min;
        let rho_3c_min = (aux_alpha_min * gamma_ao_min) / (aux_alpha_min + gamma_ao_min);
        let a_eff_3c = (omega * omega * rho_3c_min) / (omega * omega + rho_3c_min);
        let rcut_sr = (5.4 / a_eff_3c.sqrt() + 2.0).clamp(10.0, 26.0);
        let ls_sr = build_lattice_vectors(cell, rcut_sr + span);

        let rcut_ao = crate::pbc::lattice::estimate_rcut(basis, 1e-8);
        let ls_ao = build_lattice_vectors(cell, rcut_ao + span);
        let gcut = (2.0 * omega * 5.2).max(4.0);
        let (g_vecs, g_sq) = build_g_vectors(cell, gcut);

        // 1e real-space lattice sums S^{0T}, T^{0T}, V_nuc^{0T}_SR
        let mut one_e = PbcOneElectronData::build_st(basis, ls_ao.clone());
        let v_sr_t = compute_vnuc_sr_realspace(cell, basis, &ls_ao, &ls_sr, omega);
        one_e.v_sr_t = v_sr_t;
        one_e.omega = omega;
        let active_all = vec![true; ls_ao.len()];

        let s_k: Vec<CMatrix2D> = kmesh.iter().map(|k| one_e.overlap_k(k)).collect();
        let t_k: Vec<CMatrix2D> = kmesh.iter().map(|k| one_e.kinetic_k(k)).collect();
        let v_nuc_k: Vec<CMatrix2D> = kmesh
            .par_iter()
            .enumerate()
            .map(|(ik, k)| {
                let mut vsr = bloch_sum(&ls_ao, &one_e.v_sr_t, &active_all, n_ao, k.cart_bohr_inv);
                let vlr = assemble_vnuc_lr_k(
                    cell,
                    basis,
                    &ls_ao,
                    &one_e.active_t,
                    &g_vecs,
                    &g_sq,
                    omega,
                    k.cart_bohr_inv,
                    &s_k[ik],
                );
                for i in 0..n_ao * n_ao {
                    vsr.data[i] += vlr.data[i];
                }
                vsr.symmetrize_herm();
                vsr
            })
            .collect();

        // Auxiliary charges Q_P = int chi_P(r) d^3r (G=0 FT)
        let mut aux_charges = vec![0.0f64; n_aux];
        let mut tmp_ft = vec![c64::new(0.0, 0.0); 35];
        for sh_p in &aux_basis.shells {
            let np = sh_p.n_functions();
            aux_shell_ft_into(
                sh_p.center,
                sh_p.components(),
                &sh_p.exponents,
                &sh_p.coeffs,
                [0.0, 0.0, 0.0],
                &mut tmp_ft[..np],
            );
            for ip in 0..np {
                aux_charges[sh_p.ao_offset + ip] = tmp_ft[ip].re;
            }
        }

        // Precompute real-space 2c SR auxiliary blocks J_{PQ}^{0T}_SR using exact alpha_eff cutoff
        let j2c_sr_t: Vec<Vec<f64>> = ls_sr_2c
            .par_iter()
            .map(|&t| {
                let mut m = vec![0.0f64; n_aux * n_aux];
                let mut blk = vec![0.0f64; 400];
                for sp in &aux_basis.shells {
                    let np = sp.n_functions();
                    let ap_min = sp.exponents.iter().copied().fold(f64::INFINITY, f64::min);
                    for sq in &aux_basis.shells {
                        let aq_min = sq.exponents.iter().copied().fold(f64::INFINITY, f64::min);
                        let rho_min = ap_min * aq_min / (ap_min + aq_min);
                        let a_eff = omega * omega * rho_min / (omega * omega + rho_min);
                        let dx = sp.center[0] - sq.center[0] - t[0];
                        let dy = sp.center[1] - sq.center[1] - t[1];
                        let dz = sp.center[2] - sq.center[2] - t[2];
                        if a_eff * (dx * dx + dy * dy + dz * dz) > 36.0 {
                            continue;
                        }
                        let nq = sq.n_functions();
                        shell_2c_sr_block(sp, sq, t, omega, &mut blk[..np * nq]);
                        for ip in 0..np {
                            let p_i = sp.ao_offset + ip;
                            for iq in 0..nq {
                                let q_i = sq.ao_offset + iq;
                                m[p_i * n_aux + q_i] += blk[ip * nq + iq];
                            }
                        }
                    }
                }
                m
            })
            .collect();

        // Deduplicate unique momentum transfers q = k2 - k1 (only q=0 needed for pure DFT!)
        let mut q_list: Vec<[f64; 3]> = Vec::new();
        let mut q_map: HashMap<[i64; 3], usize> = HashMap::new();
        let mut pair_to_q = vec![0usize; n_k * n_k];
        let key_of = |f: [f64; 3]| -> [i64; 3] {
            let w = wrap_k_frac(f);
            [
                (w[0] * 1.0e8).round() as i64,
                (w[1] * 1.0e8).round() as i64,
                (w[2] * 1.0e8).round() as i64,
            ]
        };
        if !need_exchange {
            q_list.push([0.0, 0.0, 0.0]);
            q_map.insert([0, 0, 0], 0);
        } else {
            for ik1 in 0..n_k {
                for ik2 in 0..n_k {
                    let qf = wrap_k_frac([
                        kmesh[ik2].frac[0] - kmesh[ik1].frac[0],
                        kmesh[ik2].frac[1] - kmesh[ik1].frac[1],
                        kmesh[ik2].frac[2] - kmesh[ik1].frac[2],
                    ]);
                    let key = key_of(qf);
                    let qi = *q_map.entry(key).or_insert_with(|| {
                        let idx = q_list.len();
                        q_list.push(qf);
                        idx
                    });
                    pair_to_q[ik1 * n_k + ik2] = qi;
                }
            }
        }

        // For each unique q, build J(q)^{-1/2}, weighted aux FT A_w(q), and G-vectors
        let inv_4w2 = 1.0 / (4.0 * omega * omega);
        let four_pi_vol = 4.0 * PI / vol;
        let g0_pref = PI / (vol * omega * omega);
        let n_g = g_vecs.len();

        let mut j_inv_sqrt_q: Vec<CMatrix2D> = Vec::with_capacity(q_list.len());
        let mut aux_ft_w_q: Vec<CMatrix2D> = Vec::with_capacity(q_list.len());

        for &qf in &q_list {
            let q_cart = cell.k_frac_to_cart(qf);
            let is_gam = k_is_gamma(qf);
            // Build J_PQ(q) = SR + LR - G=0 monopole
            let mut j2c = CMatrix2D::zeros(n_aux, n_aux);
            for (t_idx, &t) in ls_sr_2c.iter().enumerate() {
                let ph_ang = q_cart[0] * t[0] + q_cart[1] * t[1] + q_cart[2] * t[2];
                let ph = c64::new(ph_ang.cos(), ph_ang.sin());
                let src = &j2c_sr_t[t_idx];
                for i in 0..n_aux * n_aux {
                    let v = src[i];
                    if v != 0.0 {
                        j2c.data[i].re += ph.re * v;
                        j2c.data[i].im += ph.im * v;
                    }
                }
            }
            // LR plane-wave contribution A_P(G+q) * w(G+q) * A_Q(G+q)^*
            let mut a_ft = CMatrix2D::zeros(n_aux, n_g);
            let mut a_ft_w = CMatrix2D::zeros(n_aux, n_g);
            let mut buf = vec![c64::new(0.0, 0.0); 35];
            for (ig, &g) in g_vecs.iter().enumerate() {
                let gq = [g[0] + q_cart[0], g[1] + q_cart[1], g[2] + q_cart[2]];
                let gq2 = gq[0] * gq[0] + gq[1] * gq[1] + gq[2] * gq[2];
                if gq2 < 1e-12 {
                    continue;
                }
                let w = four_pi_vol * (-gq2 * inv_4w2).exp() / gq2;
                if w < 1e-16 {
                    continue;
                }
                for sp in &aux_basis.shells {
                    let np = sp.n_functions();
                    // A_P(Q) = int chi_P(r) e^{+i Q.r} d^3r = conj(aux_shell_ft(Q))
                    aux_shell_ft_into(
                        sp.center,
                        sp.components(),
                        &sp.exponents,
                        &sp.coeffs,
                        gq,
                        &mut buf[..np],
                    );
                    for ip in 0..np {
                        let v = buf[ip].conj();
                        a_ft.set(sp.ao_offset + ip, ig, v);
                        a_ft_w.set(sp.ao_offset + ip, ig, c64::new(v.re * w, v.im * w));
                    }
                }
            }
            let j_lr = cmatmul_ab_herm(&a_ft_w, &a_ft);
            for i in 0..n_aux * n_aux {
                j2c.data[i] += j_lr.data[i];
            }
            if is_gam {
                for p in 0..n_aux {
                    let qp = aux_charges[p];
                    if qp == 0.0 {
                        continue;
                    }
                    for q in 0..n_aux {
                        let qq = aux_charges[q];
                        if qq != 0.0 {
                            j2c.data[p * n_aux + q].re -= g0_pref * qp * qq;
                        }
                    }
                }
            }
            j2c.symmetrize_herm();
            let eig = eigh_herm(&j2c)?;
            let max_ev = eig.eigenvalues.iter().copied().fold(0.0f64, f64::max);
            let cut = (1e-8 * max_ev).max(1e-10);
            let mut scaled = CMatrix2D::zeros(n_aux, n_aux);
            for k in 0..n_aux {
                let ev = eig.eigenvalues[k];
                if ev > cut {
                    let s = 1.0 / ev.sqrt();
                    for r in 0..n_aux {
                        let v = eig.eigenvectors.data[r * n_aux + k];
                        scaled.data[r * n_aux + k] = c64::new(v.re * s, v.im * s);
                    }
                }
            }
            let mut j_inv_s = cmatmul_ab_herm(&scaled, &eig.eigenvectors);
            j_inv_s.symmetrize_herm();
            j_inv_sqrt_q.push(j_inv_s);
            aux_ft_w_q.push(a_ft_w);
        }

        // Precompute real-space significant orbital shell pairs `(ia, ib, r_idx, p_mid, g_min, p_ext)`.
        struct ActivePairMeta {
            ia: usize,
            ib: usize,
            r_idx: usize,
            p_mid: [f64; 3],
            g_min: f64,
            p_ext: f64,
        }
        let mut pair_metas: Vec<ActivePairMeta> = Vec::new();
        for (r_idx, &r_vec) in ls_ao.iter().enumerate() {
            if !one_e.active_t[r_idx] {
                continue;
            }
            for (ia, sha) in basis.shells.iter().enumerate() {
                let amin = sha.primitives.iter().map(|p| p.exponent).fold(f64::INFINITY, f64::min);
                for (ib, shb) in basis.shells.iter().enumerate() {
                    let bmin = shb.primitives.iter().map(|p| p.exponent).fold(f64::INFINITY, f64::min);
                    let ab2 = (sha.center[0] - shb.center[0] - r_vec[0]).powi(2)
                        + (sha.center[1] - shb.center[1] - r_vec[1]).powi(2)
                        + (sha.center[2] - shb.center[2] - r_vec[2]).powi(2);
                    let mu = amin * bmin / (amin + bmin);
                    if mu * ab2 < 36.0 {
                        let g_min = amin + bmin;
                        pair_metas.push(ActivePairMeta {
                            ia,
                            ib,
                            r_idx,
                            p_mid: [
                                0.5 * (sha.center[0] + shb.center[0] + r_vec[0]),
                                0.5 * (sha.center[1] + shb.center[1] + r_vec[1]),
                                0.5 * (sha.center[2] + shb.center[2] + r_vec[2]),
                            ],
                            g_min,
                            p_ext: (30.0 / g_min).sqrt(),
                        });
                    }
                }
            }
        }

        let n_ao2 = n_ao * n_ao;
        let n_q = q_list.len();
        let q_carts: Vec<[f64; 3]> = q_list.iter().map(|&qf| cell.k_frac_to_cart(qf)).collect();
        let _ = rcut_sr_2c;

        // Precompute Bloch phase table `k_phases[r_idx * n_k + ik] = exp(i k_ik . R_r_idx)`.
        let mut k_phases = vec![c64::new(0.0, 0.0); ls_ao.len() * n_k];
        for (r_idx, &r_vec) in ls_ao.iter().enumerate() {
            for (ik, kp) in kmesh.iter().enumerate() {
                let kc = kp.cart_bohr_inv;
                let ang = kc[0] * r_vec[0] + kc[1] * r_vec[1] + kc[2] * r_vec[2];
                k_phases[r_idx * n_k + ik] = c64::new(ang.cos(), ang.sin());
            }
        }

        let mut l_factors: Vec<CMatrix2D> = (0..(n_k * n_k))
            .map(|_| CMatrix2D::zeros(0, 0))
            .collect();

        const G_CHUNK: usize = 256;

        if !need_exchange {
            // Memory-safe pure-DFT path (`q == 0` only):
            // 1) Parallelize SR 3-center integrals over disjoint auxiliary shells and fold directly
            //    into k-space `j3c_k[ik]` (zero `ls_ao.len()` copies, zero Rayon reduce cloning!).
            let sr_by_shell: Vec<(usize, usize, Vec<Vec<c64>>)> = aux_basis
                .shells
                .par_iter()
                .map(|sp| {
                    let np = sp.n_functions();
                    let ap_min = sp.exponents.iter().copied().fold(f64::INFINITY, f64::min);
                    let mut rows_k: Vec<Vec<c64>> = (0..n_k)
                        .map(|_| vec![c64::new(0.0, 0.0); np * n_ao2])
                        .collect();
                    let mut sr_blk = vec![0.0f64; np * 225];
                    for pm in &pair_metas {
                        let sha = &basis.shells[pm.ia];
                        let shb = &basis.shells[pm.ib];
                        let na = sha.n_functions();
                        let nb = shb.n_functions();
                        let r_vec = ls_ao[pm.r_idx];
                        let rho_min = ap_min * pm.g_min / (ap_min + pm.g_min);
                        let a_eff = (omega * omega * rho_min) / (omega * omega + rho_min);
                        let rc = (5.4 / a_eff.sqrt() + pm.p_ext).min(rcut_sr);
                        let rc2 = rc * rc;
                        let ph_row = &k_phases[pm.r_idx * n_k..(pm.r_idx + 1) * n_k];
                        for &t_vec in &ls_sr {
                            let dx = sp.center[0] + t_vec[0] - pm.p_mid[0];
                            let dy = sp.center[1] + t_vec[1] - pm.p_mid[1];
                            let dz = sp.center[2] + t_vec[2] - pm.p_mid[2];
                            if dx * dx + dy * dy + dz * dz > rc2 {
                                continue;
                            }
                            shell_3c_sr_block(
                                sp,
                                t_vec,
                                sha,
                                shb,
                                r_vec,
                                omega,
                                &mut sr_blk[..np * na * nb],
                            );
                            for ip in 0..np {
                                let row_off = ip * n_ao2;
                                for ja in 0..na {
                                    let mu = sha.ao_offset + ja;
                                    for jb in 0..nb {
                                        let nu = shb.ao_offset + jb;
                                        let v = sr_blk[(ip * na + ja) * nb + jb];
                                        if v.abs() > 1e-16 {
                                            let col_idx = row_off + mu * n_ao + nu;
                                            for ik in 0..n_k {
                                                let ph = ph_row[ik];
                                                rows_k[ik][col_idx].re += ph.re * v;
                                                rows_k[ik][col_idx].im += ph.im * v;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    (sp.ao_offset, np, rows_k)
                })
                .collect();

            // 2) Assemble `j3c_k[ik]` one k-point at a time using chunked G-space LR transforms
            //    (`G_CHUNK = 256` bounds temporary `f_mat` memory even for 36-atom Naphthalene).
            let a_w = &aux_ft_w_q[0];
            let j_inv = &j_inv_sqrt_q[0];
            for ik in 0..n_k {
                let mut j3c = CMatrix2D::zeros(n_aux, n_ao2);
                for (p_off, np, rows_k) in &sr_by_shell {
                    let dst = &mut j3c.data[p_off * n_ao2..(p_off + np) * n_ao2];
                    dst.copy_from_slice(&rows_k[ik]);
                }
                let mut g_start = 0usize;
                while g_start < n_g {
                    let g_end = (g_start + G_CHUNK).min(n_g);
                    let g_len = g_end - g_start;
                    let active_gs: Vec<(usize, [f64; 3])> = (g_start..g_end)
                        .filter_map(|ig| {
                            let g = g_vecs[ig];
                            let g2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2];
                            if g2 < 1e-12 || four_pi_vol * (-g2 * inv_4w2).exp() / g2 < 1e-16 {
                                None
                            } else {
                                Some((ig - g_start, g))
                            }
                        })
                        .collect();
                    if !active_gs.is_empty() {
                        let f_rows: Vec<(usize, Vec<c64>)> = active_gs
                            .par_iter()
                            .map(|&(lg, g)| {
                                let mut row = vec![c64::new(0.0, 0.0); n_ao2];
                                let mut ft_blk = vec![c64::new(0.0, 0.0); 225];
                                for pm in &pair_metas {
                                    let sha = &basis.shells[pm.ia];
                                    let shb = &basis.shells[pm.ib];
                                    let na = sha.n_functions();
                                    let nb = shb.n_functions();
                                    let ph = k_phases[pm.r_idx * n_k + ik];
                                    shell_pair_ft_into(
                                        sha,
                                        shb,
                                        ls_ao[pm.r_idx],
                                        g,
                                        &mut ft_blk[..na * nb],
                                    );
                                    for ja in 0..na {
                                        let mu = sha.ao_offset + ja;
                                        for jb in 0..nb {
                                            let nu = shb.ao_offset + jb;
                                            row[mu * n_ao + nu] += ph * ft_blk[ja * nb + jb];
                                        }
                                    }
                                }
                                (lg, row)
                            })
                            .collect();
                        let mut f_chunk = CMatrix2D::zeros(g_len, n_ao2);
                        for (lg, row) in f_rows {
                            f_chunk.data[lg * n_ao2..(lg + 1) * n_ao2].copy_from_slice(&row);
                        }
                        let mut a_chunk = CMatrix2D::zeros(n_aux, g_len);
                        for p in 0..n_aux {
                            a_chunk.data[p * g_len..(p + 1) * g_len]
                                .copy_from_slice(&a_w.data[p * n_g + g_start..p * n_g + g_end]);
                        }
                        let j_part = cmatmul(&a_chunk, &f_chunk);
                        for idx in 0..j3c.data.len() {
                            j3c.data[idx] += j_part.data[idx];
                        }
                    }
                    g_start = g_end;
                }
                for p in 0..n_aux {
                    let qp = aux_charges[p];
                    if qp == 0.0 {
                        continue;
                    }
                    let c_p = g0_pref * qp;
                    for mn in 0..n_ao2 {
                        let s_mn = s_k[ik].data[mn];
                        j3c.data[p * n_ao2 + mn].re -= c_p * s_mn.re;
                        j3c.data[p * n_ao2 + mn].im -= c_p * s_mn.im;
                    }
                }
                l_factors[ik * n_k + ik] = cmatmul(j_inv, &j3c);
            }
        } else {
            // Hybrid / KRHF path (`need_exchange == true`):
            // Parallelize SR 3-center integrals over disjoint auxiliary shells (zero fold/reduce clones!).
            let sr_by_shell: Vec<(usize, usize, Vec<Vec<Vec<c64>>>)> = aux_basis
                .shells
                .par_iter()
                .map(|sp| {
                    let np = sp.n_functions();
                    let ap_min = sp.exponents.iter().copied().fold(f64::INFINITY, f64::min);
                    let mut acc: Vec<Vec<Vec<c64>>> = (0..n_q)
                        .map(|_| {
                            (0..ls_ao.len())
                                .map(|_| Vec::new())
                                .collect::<Vec<_>>()
                        })
                        .collect();
                    let mut sr_blk = vec![0.0f64; np * 225];
                    let mut q_ph = vec![c64::new(0.0, 0.0); n_q];
                    for pm in &pair_metas {
                        let sha = &basis.shells[pm.ia];
                        let shb = &basis.shells[pm.ib];
                        let na = sha.n_functions();
                        let nb = shb.n_functions();
                        let r_vec = ls_ao[pm.r_idx];
                        let rho_min = ap_min * pm.g_min / (ap_min + pm.g_min);
                        let a_eff = (omega * omega * rho_min) / (omega * omega + rho_min);
                        let rc = (5.4 / a_eff.sqrt() + pm.p_ext).min(rcut_sr);
                        let rc2 = rc * rc;
                        for &t_vec in &ls_sr {
                            let dx = sp.center[0] + t_vec[0] - pm.p_mid[0];
                            let dy = sp.center[1] + t_vec[1] - pm.p_mid[1];
                            let dz = sp.center[2] + t_vec[2] - pm.p_mid[2];
                            if dx * dx + dy * dy + dz * dz > rc2 {
                                continue;
                            }
                            shell_3c_sr_block(
                                sp,
                                t_vec,
                                sha,
                                shb,
                                r_vec,
                                omega,
                                &mut sr_blk[..np * na * nb],
                            );
                            for qi in 0..n_q {
                                if acc[qi][pm.r_idx].is_empty() {
                                    acc[qi][pm.r_idx] = vec![c64::new(0.0, 0.0); np * n_ao2];
                                }
                                let qc = q_carts[qi];
                                let qt = -(qc[0] * t_vec[0] + qc[1] * t_vec[1] + qc[2] * t_vec[2]);
                                q_ph[qi] = c64::new(qt.cos(), qt.sin());
                            }
                            for ip in 0..np {
                                let row_off = ip * n_ao2;
                                for ja in 0..na {
                                    let mu = sha.ao_offset + ja;
                                    for jb in 0..nb {
                                        let nu = shb.ao_offset + jb;
                                        let v = sr_blk[(ip * na + ja) * nb + jb];
                                        if v.abs() > 1e-16 {
                                            let idx = row_off + mu * n_ao + nu;
                                            for qi in 0..n_q {
                                                let ph = q_ph[qi];
                                                acc[qi][pm.r_idx][idx].re += ph.re * v;
                                                acc[qi][pm.r_idx][idx].im += ph.im * v;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    (sp.ao_offset, np, acc)
                })
                .collect();

            let active_pairs_needed: Vec<(usize, usize)> = (0..n_k)
                .flat_map(|ik1| (0..n_k).map(move |ik2| (ik1, ik2)))
                .collect();

            let computed_l: Vec<(usize, usize, CMatrix2D)> = active_pairs_needed
                .par_iter()
                .map(|&(ik1, ik2)| {
                    let qi = pair_to_q[ik1 * n_k + ik2];
                    let q_cart = q_carts[qi];
                    let is_gam = ik1 == ik2;

                    let mut f_mat = CMatrix2D::zeros(n_g, n_ao2);
                    let mut ft_blk = vec![c64::new(0.0, 0.0); 225];
                    for pm in &pair_metas {
                        let sha = &basis.shells[pm.ia];
                        let shb = &basis.shells[pm.ib];
                        let na = sha.n_functions();
                        let nb = shb.n_functions();
                        let r_vec = ls_ao[pm.r_idx];
                        let ph = k_phases[pm.r_idx * n_k + ik2];
                        for (ig, &g) in g_vecs.iter().enumerate() {
                            let gq = [g[0] + q_cart[0], g[1] + q_cart[1], g[2] + q_cart[2]];
                            let gq2 = gq[0] * gq[0] + gq[1] * gq[1] + gq[2] * gq[2];
                            if gq2 < 1e-12 || four_pi_vol * (-gq2 * inv_4w2).exp() / gq2 < 1e-16 {
                                continue;
                            }
                            shell_pair_ft_into(sha, shb, r_vec, gq, &mut ft_blk[..na * nb]);
                            for ja in 0..na {
                                let mu = sha.ao_offset + ja;
                                for jb in 0..nb {
                                    let nu = shb.ao_offset + jb;
                                    f_mat.data[ig * n_ao2 + mu * n_ao + nu] +=
                                        ph * ft_blk[ja * nb + jb];
                                }
                            }
                        }
                    }
                    let mut j3c = cmatmul(&aux_ft_w_q[qi], &f_mat);

                    for (r_idx, _r_vec) in ls_ao.iter().enumerate() {
                        let ph_r = k_phases[r_idx * n_k + ik2];
                        for (p_off, np, acc) in &sr_by_shell {
                            let sr_r = &acc[qi][r_idx];
                            if sr_r.is_empty() {
                                continue;
                            }
                            let dst = &mut j3c.data[p_off * n_ao2..(p_off + np) * n_ao2];
                            for (d, &s) in dst.iter_mut().zip(sr_r.iter()) {
                                if s.re != 0.0 || s.im != 0.0 {
                                    *d += ph_r * s;
                                }
                            }
                        }
                    }

                    if is_gam {
                        for p in 0..n_aux {
                            let qp = aux_charges[p];
                            if qp == 0.0 {
                                continue;
                            }
                            let c_p = g0_pref * qp;
                            for mn in 0..n_ao2 {
                                let s_mn = s_k[ik1].data[mn];
                                j3c.data[p * n_ao2 + mn].re -= c_p * s_mn.re;
                                j3c.data[p * n_ao2 + mn].im -= c_p * s_mn.im;
                            }
                        }
                    }
                    (ik1, ik2, cmatmul(&j_inv_sqrt_q[qi], &j3c))
                })
                .collect();

            for (ik1, ik2, mat) in computed_l {
                l_factors[ik1 * n_k + ik2] = mat;
            }
        }

        let madelung_xi = compute_madelung_constant(cell, kmesh_dims);
        let q0_idx = q_map.get(&[0, 0, 0]).copied().unwrap_or(0);
        let j0_inv_sqrt = j_inv_sqrt_q[q0_idx].clone();
        let aux_ft_w_0 = aux_ft_w_q[q0_idx].clone();

        Ok(Self {
            cell: cell.clone(),
            n_ao,
            n_aux,
            omega,
            aux_basis,
            kmesh: kmesh.to_vec(),
            kmesh_dims,
            ls_ao,
            ls_sr,
            g_vecs,
            g_sq,
            one_e,
            v_nuc_k,
            s_k,
            t_k,
            madelung_xi,
            l_factors,
            aux_charges,
            j0_inv_sqrt,
            aux_ft_w_0,
        })
    }

    /// Evaluates the **exact** periodic Coulomb matrix `J(k_path)` at arbitrary k-points
    /// directly from the converged SCF density `p_k` by contracting the fitting coefficients
    /// `c_Q = sum_P [J(0)^{-1/2}]_{QP} v_P` first (exact even from a Gamma-only SCF!).
    pub fn build_j_k_for_path(
        &self,
        basis: &BasisSet,
        p_k: &[CMatrix2D],
        k_path: &[KPoint],
        s_path: &[CMatrix2D],
    ) -> Vec<CMatrix2D> {
        let n_k = self.kmesh.len();
        let n_ao = self.n_ao;
        let n_ao2 = n_ao * n_ao;
        let n_aux = self.n_aux;
        let n_g = self.g_vecs.len();
        let vol = self.cell.volume_bohr3;
        let omega = self.omega;
        let inv_4w2 = 1.0 / (4.0 * omega * omega);
        let four_pi_vol = 4.0 * PI / vol;
        let g0_pref = PI / (vol * omega * omega);

        // 1) Auxiliary density vector v_P and fitting coefficients c_Q = [J(0)^{-1/2} v]_Q
        let v_p: Vec<c64> = (0..n_aux)
            .into_par_iter()
            .map(|p| {
                let mut vp = c64::new(0.0, 0.0);
                for (ik, kp) in self.kmesh.iter().enumerate() {
                    let l_kk = &self.l_factors[ik * n_k + ik];
                    let pk = &p_k[ik];
                    let w = kp.weight;
                    let row = &l_kk.data[p * n_ao2..(p + 1) * n_ao2];
                    let mut acc = c64::new(0.0, 0.0);
                    for mu in 0..n_ao {
                        for nu in 0..n_ao {
                            acc += row[mu * n_ao + nu] * pk.data[nu * n_ao + mu];
                        }
                    }
                    vp.re += w * acc.re;
                    vp.im += w * acc.im;
                }
                vp
            })
            .collect();
        let c_q: Vec<c64> = (0..n_aux)
            .map(|q| {
                let row = &self.j0_inv_sqrt.data[q * n_aux..(q + 1) * n_aux];
                let mut acc = c64::new(0.0, 0.0);
                for p in 0..n_aux {
                    acc += row[p] * v_p[p];
                }
                acc
            })
            .collect();

        // 2) Reciprocal-space weights g_w[ig] = sum_Q c_Q^* * A_Q(G) * w(G) (matches +i k.R gauge!)
        let g_w: Vec<c64> = (0..n_g)
            .into_par_iter()
            .map(|ig| {
                let g2 = self.g_sq[ig];
                if g2 < 1e-12 || four_pi_vol * (-g2 * inv_4w2).exp() / g2 < 1e-16 {
                    return c64::new(0.0, 0.0);
                }
                let mut acc = c64::new(0.0, 0.0);
                for q in 0..n_aux {
                    acc += c_q[q].conj() * self.aux_ft_w_0.data[q * n_g + ig];
                }
                acc
            })
            .collect();
        let g0_coeff: c64 = (0..n_aux)
            .map(|q| c64::new(c_q[q].re * self.aux_charges[q] * g0_pref, -c_q[q].im * self.aux_charges[q] * g0_pref))
            .fold(c64::new(0.0, 0.0), |a, b| a + b);

        // 3) Real-space Coulomb matrix J^{0R} = J_SR^{0R} + J_LR^{0R} (contracted over Q and G once!)
        let aux_alpha_min = self
            .aux_basis
            .shells
            .iter()
            .flat_map(|s| s.exponents.iter().copied())
            .filter(|&a| a > 0.0)
            .fold(f64::INFINITY, f64::min)
            .max(0.05);
        let prim_alpha_min = basis
            .shells
            .iter()
            .flat_map(|s| s.primitives.iter().map(|p| p.exponent))
            .filter(|&a| a > 0.0)
            .fold(f64::INFINITY, f64::min)
            .max(0.05);
        let gamma_ao_min = 2.0 * prim_alpha_min;
        let rho_3c_min = (aux_alpha_min * gamma_ao_min) / (aux_alpha_min + gamma_ao_min);
        let a_eff_3c = (omega * omega * rho_3c_min) / (omega * omega + rho_3c_min);
        let rcut_sr = (5.4 / a_eff_3c.sqrt() + 2.0).clamp(10.0, 26.0);

        let j_r: Vec<CMatrix2D> = (0..self.ls_ao.len())
            .into_par_iter()
            .map(|r_idx| {
                if !self.one_e.active_t[r_idx] {
                    return CMatrix2D::zeros(0, 0);
                }
                let r_vec = self.ls_ao[r_idx];
                let mut mat = CMatrix2D::zeros(n_ao, n_ao);
                let mut sr_blk = vec![0.0f64; 35 * 225];
                let mut ft_blk = vec![c64::new(0.0, 0.0); 225];
                for sha in &basis.shells {
                    let na = sha.n_functions();
                    let a_min = sha.primitives.iter().map(|p| p.exponent).fold(f64::INFINITY, f64::min);
                    for shb in &basis.shells {
                        let nb = shb.n_functions();
                        let b_min = shb.primitives.iter().map(|p| p.exponent).fold(f64::INFINITY, f64::min);
                        let ab2 = (sha.center[0] - shb.center[0] - r_vec[0]).powi(2)
                            + (sha.center[1] - shb.center[1] - r_vec[1]).powi(2)
                            + (sha.center[2] - shb.center[2] - r_vec[2]).powi(2);
                        if (a_min * b_min / (a_min + b_min)) * ab2 >= 36.0 {
                            continue;
                        }
                        let g_min = a_min + b_min;
                        let p_ext = (30.0 / g_min).sqrt();
                        let p_mid = [
                            0.5 * (sha.center[0] + shb.center[0] + r_vec[0]),
                            0.5 * (sha.center[1] + shb.center[1] + r_vec[1]),
                            0.5 * (sha.center[2] + shb.center[2] + r_vec[2]),
                        ];
                        // SR contribution contracted with c_Q
                        for sp in &self.aux_basis.shells {
                            let np = sp.n_functions();
                            let ap_min = sp.exponents.iter().copied().fold(f64::INFINITY, f64::min);
                            let rho_min = ap_min * g_min / (ap_min + g_min);
                            let a_eff = (omega * omega * rho_min) / (omega * omega + rho_min);
                            let rc = (5.4 / a_eff.sqrt() + p_ext).min(rcut_sr);
                            let rc2 = rc * rc;
                            for &t_vec in &self.ls_sr {
                                let dx = sp.center[0] + t_vec[0] - p_mid[0];
                                let dy = sp.center[1] + t_vec[1] - p_mid[1];
                                let dz = sp.center[2] + t_vec[2] - p_mid[2];
                                if dx * dx + dy * dy + dz * dz > rc2 {
                                    continue;
                                }
                                shell_3c_sr_block(sp, t_vec, sha, shb, r_vec, omega, &mut sr_blk[..np * na * nb]);
                                for ip in 0..np {
                                    let cq = c_q[sp.ao_offset + ip].conj();
                                    if cq.re.abs() + cq.im.abs() < 1e-18 {
                                        continue;
                                    }
                                    for ja in 0..na {
                                        let mu = sha.ao_offset + ja;
                                        for jb in 0..nb {
                                            let nu = shb.ao_offset + jb;
                                            let v = sr_blk[(ip * na + ja) * nb + jb];
                                            if v != 0.0 {
                                                let dst = &mut mat.data[mu * n_ao + nu];
                                                dst.re += cq.re * v;
                                                dst.im += cq.im * v;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        // LR contribution contracted with g_w[ig] (matches +i k.R gauge!)
                        for (ig, &g) in self.g_vecs.iter().enumerate() {
                            let gw = g_w[ig];
                            if gw.re.abs() + gw.im.abs() < 1e-18 {
                                continue;
                            }
                            shell_pair_ft_into(sha, shb, r_vec, g, &mut ft_blk[..na * nb]);
                            for ja in 0..na {
                                let mu = sha.ao_offset + ja;
                                for jb in 0..nb {
                                    let nu = shb.ao_offset + jb;
                                    mat.data[mu * n_ao + nu] += gw * ft_blk[ja * nb + jb];
                                }
                            }
                        }
                    }
                }
                mat
            })
            .collect();

        // 4) Bloch-sum J^{0R} with exp(+i k.R) (matches S(k), T(k), V_nuc(k), V_xc(k)!)
        k_path
            .iter()
            .enumerate()
            .map(|(ik, kp)| {
                let kc = kp.cart_bohr_inv;
                let mut jk = CMatrix2D::zeros(n_ao, n_ao);
                for (r_idx, &r_vec) in self.ls_ao.iter().enumerate() {
                    if j_r[r_idx].rows == 0 {
                        continue;
                    }
                    let ang = kc[0] * r_vec[0] + kc[1] * r_vec[1] + kc[2] * r_vec[2];
                    let ph = c64::new(ang.cos(), ang.sin());
                    let src = &j_r[r_idx];
                    for idx in 0..n_ao2 {
                        jk.data[idx] += ph * src.data[idx];
                    }
                }
                for idx in 0..n_ao2 {
                    jk.data[idx] -= g0_coeff * s_path[ik].data[idx];
                }
                jk.symmetrize_herm();
                jk
            })
            .collect()
    }

    /// Computes the periodic Coulomb matrix `J(k)` for all k-points given density matrices `p_k`.
    pub fn build_j_all_k(&self, p_k: &[CMatrix2D]) -> Vec<CMatrix2D> {
        let n_k = self.kmesh.len();
        let n_ao = self.n_ao;
        let n_ao2 = n_ao * n_ao;
        let n_aux = self.n_aux;

        // Auxiliary density vector v_P = sum_k w_k * sum_{mu,nu} L_{P,mu,nu}(k,k) * P_{nu,mu}(k)
        let v_p: Vec<c64> = (0..n_aux)
            .into_par_iter()
            .map(|p| {
                let mut vp = c64::new(0.0, 0.0);
                for (ik, kp) in self.kmesh.iter().enumerate() {
                    let l_kk = &self.l_factors[ik * n_k + ik];
                    let pk = &p_k[ik];
                    let w = kp.weight;
                    let row = &l_kk.data[p * n_ao2..(p + 1) * n_ao2];
                    let mut acc = c64::new(0.0, 0.0);
                    for mu in 0..n_ao {
                        for nu in 0..n_ao {
                            acc += row[mu * n_ao + nu] * pk.data[nu * n_ao + mu];
                        }
                    }
                    vp.re += w * acc.re;
                    vp.im += w * acc.im;
                }
                vp
            })
            .collect();

        // J_{mu,nu}(k) = sum_P L_{P,mu,nu}(k,k) * v_P^* (preserves +i k.R Bloch gauge!)
        (0..n_k)
            .into_par_iter()
            .map(|ik| {
                let l_kk = &self.l_factors[ik * n_k + ik];
                let mut j_k = CMatrix2D::zeros(n_ao, n_ao);
                for p in 0..n_aux {
                    let vp = v_p[p].conj();
                    let row = &l_kk.data[p * n_ao2..(p + 1) * n_ao2];
                    for mn in 0..n_ao2 {
                        j_k.data[mn] += row[mn] * vp;
                    }
                }
                j_k.symmetrize_herm();
                j_k
            })
            .collect()
    }

    /// Computes exact periodic exchange matrices `K(k)` for closed-shell `KRHF` / hybrids
    /// with optional `exxdiv = "ewald"` Born–von Karman Madelung correction.
    pub fn build_k_all_k(
        &self,
        c_occ_k: &[CMatrix2D],
        p_k: &[CMatrix2D],
        ewald_exxdiv: bool,
    ) -> Vec<CMatrix2D> {
        let n_k = self.kmesh.len();
        let n_ao = self.n_ao;
        let n_ao2 = n_ao * n_ao;
        let n_aux = self.n_aux;

        (0..n_k)
            .into_par_iter()
            .map(|ik1| {
                let mut k_mat = CMatrix2D::zeros(n_ao, n_ao);
                for (ik2, kp2) in self.kmesh.iter().enumerate() {
                    let c_occ = &c_occ_k[ik2];
                    let n_occ = c_occ.cols;
                    if n_occ == 0 {
                        continue;
                    }
                    let l_12 = &self.l_factors[ik1 * n_k + ik2];
                    // M_{P*n_ao + mu, i} = sum_nu L_{P,mu,nu} * C_{nu,i} (zero-copy direct contraction)
                    let mut m = CMatrix2D::zeros(n_ao, n_aux * n_occ);
                    let stride = n_aux * n_occ;
                    for p in 0..n_aux {
                        let l_slice = &l_12.data[p * n_ao2..(p + 1) * n_ao2];
                        let col_off = p * n_occ;
                        for mu in 0..n_ao {
                            let l_row = &l_slice[mu * n_ao..(mu + 1) * n_ao];
                            let m_row = &mut m.data[mu * stride + col_off..mu * stride + col_off + n_occ];
                            for (nu, &l_val) in l_row.iter().enumerate() {
                                if l_val.re == 0.0 && l_val.im == 0.0 {
                                    continue;
                                }
                                let c_row = &c_occ.data[nu * n_occ..(nu + 1) * n_occ];
                                for i in 0..n_occ {
                                    m_row[i] += l_val * c_row[i];
                                }
                            }
                        }
                    }
                    let mmh = cmatmul_ab_herm(&m, &m);
                    let fac = 2.0 * kp2.weight;
                    for idx in 0..n_ao2 {
                        k_mat.data[idx].re += fac * mmh.data[idx].re;
                        k_mat.data[idx].im += fac * mmh.data[idx].im;
                    }
                }
                if ewald_exxdiv && self.madelung_xi > 0.0 {
                    let s = &self.s_k[ik1];
                    let p = &p_k[ik1];
                    let sps = cmatmul(&cmatmul(s, p), s);
                    let xi = self.madelung_xi;
                    for idx in 0..n_ao2 {
                        k_mat.data[idx].re += xi * sps.data[idx].re;
                        k_mat.data[idx].im += xi * sps.data[idx].im;
                    }
                }
                k_mat.symmetrize_herm();
                k_mat
            })
            .collect()
    }

    /// Evaluates the exact core one-electron Hamiltonian `h_core(k) = T(k) + V_nuc(k)`.
    pub fn h_core_k(&self, ik: usize) -> CMatrix2D {
        let n_ao = self.n_ao;
        let mut h = CMatrix2D::zeros(n_ao, n_ao);
        for i in 0..n_ao * n_ao {
            h.data[i] = self.t_k[ik].data[i] + self.v_nuc_k[ik].data[i];
        }
        h.symmetrize_herm();
        h
    }
}

/// Extension helper to borrow `Molecule` from `PeriodicCell`.
trait CellMolRef {
    fn molecule_ref(&self) -> &calchem_model::Molecule;
}

impl CellMolRef for PeriodicCell {
    fn molecule_ref(&self) -> &calchem_model::Molecule {
        &self.molecule
    }
}
