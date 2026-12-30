//! Periodic one-electron lattice sums (`S^{0T}`, `T^{0T}`, `V_nuc^{0T}_SR`),
//! exact cancellation-free short-range Boys function `F_m^{SR}`, and exact analytical
//! McMurchie-Davidson Gaussian Fourier transforms `<0 mu | e^{-i G.r} | T nu>`.

use crate::boys::boys_batch;
use crate::one_electron::{shell_kinetic_block, shell_overlap_block};
use crate::pbc::ewald::erfc_approx;
use crate::primitive::{nuclear_vrr, GaussianPair};
use calchem_basis::{BasisSet, Shell};
use calchem_model::{KPoint, PeriodicCell};
use calchem_tensor::{c64, CMatrix2D, Matrix2D};
use rayon::prelude::*;
use std::f64::consts::PI;

/// Exact cancellation-free short-range Boys function:
/// $$F_m^{\text{SR}}(T; \theta) = F_m(T) - \theta^{2m+1} F_m(\theta^2 T) = \int_\theta^1 u^{2m} e^{-T u^2}\,du$$
/// where $\theta = \omega / \sqrt{\omega^2 + \rho} \in [0, 1)$.
#[inline]
pub fn boys_sr_batch(max_m: usize, t: f64, theta: f64, out: &mut [f64]) {
    let t_s = theta * theta * t;
    let sqrt_t = t.sqrt();
    let sqrt_ts = theta * sqrt_t;

    // Exponentially negligible tail
    if sqrt_ts > 6.2 {
        for v in out.iter_mut().take(max_m + 1) {
            *v = 0.0;
        }
        return;
    }

    // Small/moderate t_s: direct difference is well-conditioned when erfc(sqrt_ts) > 1e-4
    if t_s < 12.0 {
        let mut f_full = [0.0f64; 20];
        let mut f_lr = [0.0f64; 20];
        boys_batch(max_m, t, &mut f_full[..=max_m]);
        boys_batch(max_m, t_s, &mut f_lr[..=max_m]);
        let theta2 = theta * theta;
        let mut th = theta;
        for m in 0..=max_m {
            out[m] = (f_full[m] - th * f_lr[m]).max(0.0);
            th *= theta2;
        }
        return;
    }

    // Large t_s (t >= t_s >= 12): exact erfc seed + stable upward recurrence (zero cancellation)
    let inv_2t = 0.5 / t;
    let f0 = 0.5 * PI.sqrt() / sqrt_t * (erfc_approx(sqrt_ts) - erfc_approx(sqrt_t));
    out[0] = f0.max(0.0);
    let e_t = (-t).exp();
    let e_ts = (-t_s).exp();
    let theta2 = theta * theta;
    let mut th_prev = theta; // theta^{2m-1} for m=1
    for m in 1..=max_m {
        let val = ((2 * m - 1) as f64 * out[m - 1] + th_prev * e_ts - e_t) * inv_2t;
        out[m] = val.max(0.0);
        th_prev *= theta2;
    }
}

/// Evaluates the 1D Hermite expansion coefficient table `E[i][j][t]` for `i <= l_a`, `j <= l_b`,
/// `t <= i + j` via McMurchie-Davidson recursion for `(x - A)^i (x - B)^j`.
#[inline]
pub fn md_e_1d(la: usize, lb: usize, p: f64, pa: f64, pb: f64) -> [[f64; 9]; 25] {
    // Index by (i * 5 + j) for i, j <= 4 (up to G shells!)
    let mut e = [[0.0f64; 9]; 25];
    let inv_2p = 0.5 / p;
    e[0][0] = 1.0;
    for i in 0..la {
        let max_t = i + 1;
        for t in 0..=max_t {
            let mut val = pa * e[i * 5][t];
            if t > 0 {
                val += inv_2p * e[i * 5][t - 1];
            }
            if t < i {
                val += ((t + 1) as f64) * e[i * 5][t + 1];
            }
            e[(i + 1) * 5][t] = val;
        }
    }
    for j in 0..lb {
        for i in 0..=la {
            let max_t = i + j + 1;
            for t in 0..=max_t {
                let mut val = pb * e[i * 5 + j][t];
                if t > 0 {
                    val += inv_2p * e[i * 5 + j][t - 1];
                }
                if t < i + j {
                    val += ((t + 1) as f64) * e[i * 5 + j][t + 1];
                }
                e[i * 5 + (j + 1)][t] = val;
            }
        }
    }
    e
}

/// Evaluates the exact 1D Gaussian Fourier integral:
/// $$I_{i,j}(k) = \int_{-\infty}^{\infty} (x - A)^i (x - B)^j e^{-\alpha(x-A)^2 - \beta(x-B)^2} e^{-i k x}\,dx$$
/// excluding the common `sqrt(pi/p) * exp(-mu AB^2 - k^2/(4p) - i k P)` factor.
#[inline]
pub fn md_ft_1d(e_tab: &[[f64; 9]; 25], i: usize, j: usize, k_val: f64) -> c64 {
    let row = &e_tab[i * 5 + j];
    let max_t = i + j;
    let mut re = 0.0f64;
    let mut im = 0.0f64;
    // (-i k)^t: t%4==0 -> +k^t, 1 -> -i k^t, 2 -> -k^t, 3 -> +i k^t
    let mut pk = 1.0f64;
    for t in 0..=max_t {
        let c = row[t] * pk;
        match t & 3 {
            0 => re += c,
            1 => im -= c,
            2 => re -= c,
            _ => im += c,
        }
        pk *= k_val;
    }
    c64::new(re, im)
}

/// Exact analytical Fourier transform of a single primitive pair product `<sh_a(0) | e^{-i q.r} | sh_b(T)>`
/// stored row-major `(na * nb)`.
pub fn shell_pair_ft_into(
    sh_a: &Shell,
    sh_b: &Shell,
    t_shift: [f64; 3],
    q_vec: [f64; 3],
    out: &mut [c64],
) {
    let comps_a = sh_a.components();
    let comps_b = sh_b.components();
    let na = comps_a.len();
    let nb = comps_b.len();
    let la_max = sh_a.shell_type.angular_momentum() as usize;
    let lb_max = sh_b.shell_type.angular_momentum() as usize;
    let center_b = [
        sh_b.center[0] + t_shift[0],
        sh_b.center[1] + t_shift[1],
        sh_b.center[2] + t_shift[2],
    ];
    let q2 = q_vec[0] * q_vec[0] + q_vec[1] * q_vec[1] + q_vec[2] * q_vec[2];
    for v in out.iter_mut().take(na * nb) {
        *v = c64::new(0.0, 0.0);
    }

    for (pa_idx, pa) in sh_a.primitives.iter().enumerate() {
        let a = pa.exponent;
        for (pb_idx, pb) in sh_b.primitives.iter().enumerate() {
            let b = pb.exponent;
            let pair = GaussianPair::new(a, sh_a.center, b, center_b);
            if pair.kab < 1e-18 {
                continue;
            }
            let p = pair.gamma;
            let g_decay = (-q2 / (4.0 * p)).exp();
            if pair.kab * g_decay < 1e-18 {
                continue;
            }
            let pref_mag = pair.kab * g_decay * (PI / p).powf(1.5) * pa.coeff * pb.coeff;
            let phase = -(q_vec[0] * pair.p[0] + q_vec[1] * pair.p[1] + q_vec[2] * pair.p[2]);
            let pref = c64::new(pref_mag * phase.cos(), pref_mag * phase.sin());

            let ex = md_e_1d(la_max, lb_max, p, pair.pa[0], pair.pb[0]);
            let ey = md_e_1d(la_max, lb_max, p, pair.pa[1], pair.pb[1]);
            let ez = md_e_1d(la_max, lb_max, p, pair.pa[2], pair.pb[2]);

            for (ia, &ca) in comps_a.iter().enumerate() {
                let norm_a = sh_a.primitive_norm_for(pa_idx, ca);
                let ax = ca[0] as usize;
                let ay = ca[1] as usize;
                let az = ca[2] as usize;
                for (ib, &cb) in comps_b.iter().enumerate() {
                    let norm_b = sh_b.primitive_norm_for(pb_idx, cb);
                    let bx = cb[0] as usize;
                    let by = cb[1] as usize;
                    let bz = cb[2] as usize;
                    let ix = md_ft_1d(&ex, ax, bx, q_vec[0]);
                    let iy = md_ft_1d(&ey, ay, by, q_vec[1]);
                    let iz = md_ft_1d(&ez, az, bz, q_vec[2]);
                    let prod = ix * iy * iz * pref;
                    let w = norm_a * norm_b;
                    out[ia * nb + ib] += c64::new(prod.re * w, prod.im * w);
                }
            }
        }
    }
}

/// Evaluates the exact analytical Fourier transform of an auxiliary Gaussian shell
/// $\int \chi_P(\mathbf{r}) e^{-i \mathbf{q}\cdot\mathbf{r}}\,d^3r$.
pub fn aux_shell_ft_into(
    center: [f64; 3],
    comps: &[[u8; 3]],
    exponents: &[f64],
    coeffs: &[f64],
    q_vec: [f64; 3],
    out: &mut [c64],
) {
    let q2 = q_vec[0] * q_vec[0] + q_vec[1] * q_vec[1] + q_vec[2] * q_vec[2];
    let phase = -(q_vec[0] * center[0] + q_vec[1] * center[1] + q_vec[2] * center[2]);
    let ph_c = c64::new(phase.cos(), phase.sin());
    for v in out.iter_mut().take(comps.len()) {
        *v = c64::new(0.0, 0.0);
    }
    for (&alpha, &coeff) in exponents.iter().zip(coeffs.iter()) {
        let g_decay = (-q2 / (4.0 * alpha)).exp();
        if g_decay < 1e-18 {
            continue;
        }
        let max_l = comps
            .iter()
            .map(|c| c[0].max(c[1]).max(c[2]) as usize)
            .max()
            .unwrap_or(0);
        let ex = md_e_1d(max_l, 0, alpha, 0.0, 0.0);
        let pref_mag = coeff * g_decay * (PI / alpha).powf(1.5);
        for (ic, &lmn) in comps.iter().enumerate() {
            let norm = calchem_basis::primitive_norm(alpha, lmn);
            let ix = md_ft_1d(&ex, lmn[0] as usize, 0, q_vec[0]);
            let iy = md_ft_1d(&ex, lmn[1] as usize, 0, q_vec[1]);
            let iz = md_ft_1d(&ex, lmn[2] as usize, 0, q_vec[2]);
            let prod = ix * iy * iz * ph_c;
            let w = pref_mag * norm;
            out[ic] += c64::new(prod.re * w, prod.im * w);
        }
    }
}

/// Real-space lattice-summed 1e AO integrals `S^{0T}`, `T^{0T}`, and `V_nuc^{0T}_SR`.
#[derive(Debug, Clone)]
pub struct PbcOneElectronData {
    pub n_ao: usize,
    pub ls: Vec<[f64; 3]>,
    pub s_t: Vec<Matrix2D>,
    pub t_t: Vec<Matrix2D>,
    /// Short-range nuclear attraction `V_nuc^{0T}_SR(omega)` plus neutralizing cell average term.
    pub v_sr_t: Vec<Matrix2D>,
    /// Range-separation parameter `omega` used for `V_nuc^{0T}_SR`.
    pub omega: f64,
    /// Real-space screened overlap cutoff flag per `T` (true if `||S^{0T}||_inf > 1e-14`).
    pub active_t: Vec<bool>,
}

impl PbcOneElectronData {
    /// Computes real-space `S^{0T}` and `T^{0T}` for all lattice vectors `ls` in parallel.
    pub fn build_st(basis: &BasisSet, ls: Vec<[f64; 3]>) -> Self {
        let n = basis.n_ao;
        let results: Vec<(Matrix2D, Matrix2D, bool)> = ls
            .par_iter()
            .map(|&t| {
                let mut s_m = Matrix2D::zeros(n, n);
                let mut t_m = Matrix2D::zeros(n, n);
                let mut any = false;
                for sh_a in &basis.shells {
                    for sh_b in &basis.shells {
                        let mut sh_b_shift = sh_b.clone();
                        sh_b_shift.center = [
                            sh_b.center[0] + t[0],
                            sh_b.center[1] + t[1],
                            sh_b.center[2] + t[2],
                        ];
                        let sb = shell_overlap_block(sh_a, &sh_b_shift);
                        let mut max_s = 0.0f64;
                        for &v in &sb.data {
                            let av = v.abs();
                            if av > max_s {
                                max_s = av;
                            }
                        }
                        if max_s < 1e-14 {
                            continue;
                        }
                        let tb = shell_kinetic_block(sh_a, &sh_b_shift);
                        any = true;
                        for ia in 0..sb.rows {
                            let mu = sh_a.ao_offset + ia;
                            for ib in 0..sb.cols {
                                let nu = sh_b.ao_offset + ib;
                                s_m.set(mu, nu, sb.get(ia, ib));
                                t_m.set(mu, nu, tb.get(ia, ib));
                            }
                        }
                    }
                }
                (s_m, t_m, any)
            })
            .collect();

        let mut s_t = Vec::with_capacity(ls.len());
        let mut t_t = Vec::with_capacity(ls.len());
        let mut active_t = Vec::with_capacity(ls.len());
        for (sm, tm, act) in results {
            s_t.push(sm);
            t_t.push(tm);
            active_t.push(act);
        }
        Self {
            n_ao: n,
            ls,
            s_t,
            t_t,
            v_sr_t: Vec::new(),
            omega: 0.0,
            active_t,
        }
    }

    /// Computes Bloch-summed Hermitian overlap matrix `S(k)` (`n_ao x n_ao`).
    pub fn overlap_k(&self, kpt: &KPoint) -> CMatrix2D {
        bloch_sum(&self.ls, &self.s_t, &self.active_t, self.n_ao, kpt.cart_bohr_inv)
    }

    /// Computes Bloch-summed Hermitian kinetic matrix `T(k)` (`n_ao x n_ao`).
    pub fn kinetic_k(&self, kpt: &KPoint) -> CMatrix2D {
        bloch_sum(&self.ls, &self.t_t, &self.active_t, self.n_ao, kpt.cart_bohr_inv)
    }
}

/// Evaluates `M(k) = sum_T exp(i k.T) M^{0T}` and enforces exact Hermiticity.
#[inline]
pub fn bloch_sum(
    ls: &[[f64; 3]],
    mats: &[Matrix2D],
    active: &[bool],
    n: usize,
    k_cart: [f64; 3],
) -> CMatrix2D {
    let mut out = CMatrix2D::zeros(n, n);
    for (idx, t) in ls.iter().enumerate() {
        if !active[idx] {
            continue;
        }
        let phase = k_cart[0] * t[0] + k_cart[1] * t[1] + k_cart[2] * t[2];
        let ph = c64::new(phase.cos(), phase.sin());
        let m = &mats[idx];
        for i in 0..n * n {
            let v = m.data[i];
            if v != 0.0 {
                out.data[i].re += ph.re * v;
                out.data[i].im += ph.im * v;
            }
        }
    }
    out.symmetrize_herm();
    out
}

/// Computes the exact periodic nuclear attraction matrix `V_nuc(k)` for a single k-point
/// using range-separated Ewald split `1/r = erfc(omega r)/r + erf(omega r)/r` with exact
/// `G = 0` compensating background removal (matching `compute_ewald_nuclear_energy`).
pub fn compute_vnuc_sr_realspace(
    cell: &PeriodicCell,
    basis: &BasisSet,
    ls_ao: &[[f64; 3]],
    ls_nuc: &[[f64; 3]],
    omega: f64,
) -> Vec<Matrix2D> {
    let n = basis.n_ao;
    let atoms = &cell.molecule.atoms;
    let r_nuc_cut = (5.4 / omega).max(6.0);
    let r_nuc_cut2 = r_nuc_cut * r_nuc_cut;

    ls_ao
        .par_iter()
        .map(|&t_ao| {
            let mut v_mat = Matrix2D::zeros(n, n);
            for sh_a in &basis.shells {
                let comps_a = sh_a.components();
                let na = comps_a.len();
                for sh_b in &basis.shells {
                    let mut sh_b_shift = sh_b.clone();
                    sh_b_shift.center = [
                        sh_b.center[0] + t_ao[0],
                        sh_b.center[1] + t_ao[1],
                        sh_b.center[2] + t_ao[2],
                    ];
                    // Quick primitive-pair distance bound
                    let alpha_min = sh_a.primitives.iter().map(|p| p.exponent).fold(f64::INFINITY, f64::min);
                    let beta_min = sh_b.primitives.iter().map(|p| p.exponent).fold(f64::INFINITY, f64::min);
                    let ab2 = (sh_a.center[0] - sh_b_shift.center[0]).powi(2)
                        + (sh_a.center[1] - sh_b_shift.center[1]).powi(2)
                        + (sh_a.center[2] - sh_b_shift.center[2]).powi(2);
                    let mu_min = (alpha_min * beta_min) / (alpha_min + beta_min);
                    if mu_min * ab2 > 38.0 {
                        continue;
                    }
                    let comps_b = sh_b.components();
                    let nb = comps_b.len();
                    let max_m = (sh_a.shell_type.angular_momentum()
                        + sh_b.shell_type.angular_momentum()) as usize;
                    let mut boys_vals = [0.0f64; 16];
                    let mut blk = Matrix2D::zeros(na, nb);

                    for (pa_idx, pa) in sh_a.primitives.iter().enumerate() {
                        let mut wa = [0.0f64; 15];
                        for (ia, &ca) in comps_a.iter().enumerate() {
                            wa[ia] = pa.coeff * sh_a.primitive_norm_for(pa_idx, ca);
                        }
                        for (pb_idx, pb) in sh_b.primitives.iter().enumerate() {
                            let pair = GaussianPair::new(
                                pa.exponent,
                                sh_a.center,
                                pb.exponent,
                                sh_b_shift.center,
                            );
                            if pair.kab < 1e-17 {
                                continue;
                            }
                            let mut wb = [0.0f64; 15];
                            for (ib, &cb) in comps_b.iter().enumerate() {
                                wb[ib] = pb.coeff * sh_b.primitive_norm_for(pb_idx, cb);
                            }
                            let theta = omega / omega.hypot(pair.gamma.sqrt());
                            // Distance cutoff around Gaussian product center P
                            let p_ext = (34.0 / pair.gamma).sqrt();
                            let rc = r_nuc_cut + p_ext;
                            let rc2 = rc * rc;
                            for atom in atoms {
                                let z_a = atom.z as f64;
                                for t_n in ls_nuc {
                                    let c = [
                                        atom.position_bohr[0] + t_n[0],
                                        atom.position_bohr[1] + t_n[1],
                                        atom.position_bohr[2] + t_n[2],
                                    ];
                                    let dx = pair.p[0] - c[0];
                                    let dy = pair.p[1] - c[1];
                                    let dz = pair.p[2] - c[2];
                                    let pc2 = dx * dx + dy * dy + dz * dz;
                                    if pc2 > rc2.max(r_nuc_cut2) {
                                        continue;
                                    }
                                    boys_sr_batch(
                                        max_m,
                                        pair.gamma * pc2,
                                        theta,
                                        &mut boys_vals[..=max_m],
                                    );
                                    if boys_vals[0] < 1e-17 && max_m == 0 {
                                        continue;
                                    }
                                    for (ia, &ca) in comps_a.iter().enumerate() {
                                        let z_wa = -z_a * wa[ia];
                                        for (ib, &cb) in comps_b.iter().enumerate() {
                                            let v = nuclear_vrr(
                                                ca,
                                                cb,
                                                0,
                                                &pair,
                                                c,
                                                &boys_vals[..=max_m],
                                            );
                                            blk.add_assign_at(ia, ib, z_wa * wb[ib] * v);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    for ia in 0..na {
                        let mu = sh_a.ao_offset + ia;
                        for ib in 0..nb {
                            let nu = sh_b.ao_offset + ib;
                            v_mat.add_assign_at(mu, nu, blk.get(ia, ib));
                        }
                    }
                }
            }
            v_mat
        })
        .collect()
}

/// Assembles the long-range Ewald nuclear attraction matrix `V_nuc^{LR}(k)` (`G != 0`)
/// plus the neutralizing `G = 0` shift `+(pi / (vol * omega^2)) * sum_A Z_A * S(k)`
/// so that the total `V_nuc(k) = V_nuc^{SR}(k) + V_nuc^{LR}(k)` has zero cell-average potential.
pub fn assemble_vnuc_lr_k(
    cell: &PeriodicCell,
    basis: &BasisSet,
    ls_ao: &[[f64; 3]],
    active_t: &[bool],
    g_vecs: &[[f64; 3]],
    g_sq: &[f64],
    omega: f64,
    k_cart: [f64; 3],
    s_k: &CMatrix2D,
) -> CMatrix2D {
    let n = basis.n_ao;
    let vol = cell.volume_bohr3;
    let inv_4w2 = 1.0 / (4.0 * omega * omega);
    let four_pi_vol = 4.0 * PI / vol;
    let sum_z: f64 = cell.molecule.atoms.iter().map(|a| a.z as f64).sum();

    // Precompute nuclear structure factors V_tilde(G) = -(4pi/vol) * exp(-G^2/(4w^2))/G^2 * sum_A Z_A e^{+i G.R_A}
    let mut v_g: Vec<([f64; 3], c64)> = Vec::with_capacity(g_vecs.len());
    for (gi, g) in g_vecs.iter().enumerate().skip(1) {
        let g2 = g_sq[gi];
        let coeff = -four_pi_vol * (-g2 * inv_4w2).exp() / g2;
        let mut s_re = 0.0f64;
        let mut s_im = 0.0f64;
        for a in &cell.molecule.atoms {
            let z = a.z as f64;
            let r = a.position_bohr;
            let ph = g[0] * r[0] + g[1] * r[1] + g[2] * r[2];
            s_re += z * ph.cos();
            s_im += z * ph.sin();
        }
        v_g.push((*g, c64::new(coeff * s_re, coeff * s_im)));
    }

    // Parallelize over G-vectors, summing Bloch-weighted pair FTs
    let mut v_lr = v_g
        .par_iter()
        .fold(
            || (CMatrix2D::zeros(n, n), vec![c64::new(0.0, 0.0); 225]),
            |(mut acc, mut blk), &(g, vg)| {
                for sh_a in &basis.shells {
                    let na = sh_a.n_functions();
                    for sh_b in &basis.shells {
                        let nb = sh_b.n_functions();
                        let alpha_min = sh_a.primitives.iter().map(|p| p.exponent).fold(f64::INFINITY, f64::min);
                        let beta_min = sh_b.primitives.iter().map(|p| p.exponent).fold(f64::INFINITY, f64::min);
                        let mu_min = (alpha_min * beta_min) / (alpha_min + beta_min);
                        for (t_idx, &t) in ls_ao.iter().enumerate() {
                            if !active_t[t_idx] {
                                continue;
                            }
                            let ab2 = (sh_a.center[0] - sh_b.center[0] - t[0]).powi(2)
                                + (sh_a.center[1] - sh_b.center[1] - t[1]).powi(2)
                                + (sh_a.center[2] - sh_b.center[2] - t[2]).powi(2);
                            if mu_min * ab2 > 36.0 {
                                continue;
                            }
                            let kdot = k_cart[0] * t[0] + k_cart[1] * t[1] + k_cart[2] * t[2];
                            let w_ph = vg * c64::new(kdot.cos(), kdot.sin());
                            shell_pair_ft_into(sh_a, sh_b, t, g, &mut blk[..na * nb]);
                            for ia in 0..na {
                                let mu = sh_a.ao_offset + ia;
                                for ib in 0..nb {
                                    let nu = sh_b.ao_offset + ib;
                                    acc.add_assign_at(mu, nu, w_ph * blk[ia * nb + ib]);
                                }
                            }
                        }
                    }
                }
                (acc, blk)
            },
        )
        .reduce(
            || (CMatrix2D::zeros(n, n), Vec::new()),
            |(mut a, _), (b, _)| {
                for i in 0..n * n {
                    a.data[i] += b.data[i];
                }
                (a, Vec::new())
            },
        )
        .0;

    // Neutralizing G=0 background shift matching V_nuc^{SR} cell average
    let g0_shift = (PI / (vol * omega * omega)) * sum_z;
    for i in 0..n * n {
        v_lr.data[i] += c64::new(g0_shift, 0.0) * s_k.data[i];
    }
    v_lr.symmetrize_herm();
    v_lr
}
