//! One-electron magnetic, electric-field, and GIAO (Gauge-Including Atomic Orbital) integrals.
//!
//! Provides exact Cartesian GTO integrals (reusing `GaussianPair`, `overlap_1d`, and `nuclear_vrr`):
//! - Electric dipole integrals $\langle \mu | r_q - O_q | \nu \rangle$
//! - Linear momentum / nabla integrals $\langle \mu | \nabla_q | \nu \rangle$ (velocity gauge)
//! - Orbital angular momentum integrals $\langle \mu | ((\mathbf{r} - \mathbf{O}) \times \nabla)_q | \nu \rangle$
//!   (powers both ECD magnetic transition dipoles and NMR paramagnetic Zeeman terms)
//! - First-order GIAO overlap magnetic derivative $S^{(B_q)}_{\mu\nu}$ (purely imaginary coefficient)
//! - Nuclear paramagnetic spin-orbit (PSO) hyperfine integrals
//!   $\langle \mu | ((\mathbf{r} - \mathbf{R}_N) \times \nabla)_q / |\mathbf{r} - \mathbf{R}_N|^3 | \nu \rangle$
//! - Nuclear diamagnetic shielding integrals for GIAO NMR.

use crate::boys::boys_batch;
use crate::eri::{eri_shell_quartet_with_omega, EriPairData};
use crate::primitive::{kinetic_primitive, nuclear_vrr, overlap_1d, GaussianPair};
use crate::screening::SchwarzScreening;
use calchem_basis::BasisSet;
use calchem_model::Molecule;
use calchem_tensor::Matrix2D;
use rayon::prelude::*;

/// 1D moment integral `<a | r_axis - o | b>` without `K_AB`.
#[inline]
fn moment_1d(a: i32, b: i32, center_a: f64, origin: f64, pa: f64, pb: f64, gamma: f64) -> f64 {
    overlap_1d(a + 1, b, pa, pb, gamma) + (center_a - origin) * overlap_1d(a, b, pa, pb, gamma)
}

/// 1D derivative integral `<a | d/dr_axis | b>` without `K_AB`.
#[inline]
fn nabla_1d(a: i32, b: i32, beta: f64, pa: f64, pb: f64, gamma: f64) -> f64 {
    (b as f64) * overlap_1d(a, b - 1, pa, pb, gamma)
        - 2.0 * beta * overlap_1d(a, b + 1, pa, pb, gamma)
}

/// Helper for computing electric-field dipole matrices `<mu | r_q - origin_q | nu>` for `q = 0, 1, 2`.
pub fn compute_dipole_ao(basis: &BasisSet, origin: [f64; 3]) -> [Matrix2D; 3] {
    let n = basis.n_ao;
    let mut mats = [
        Matrix2D::zeros(n, n),
        Matrix2D::zeros(n, n),
        Matrix2D::zeros(n, n),
    ];

    for sh_a in &basis.shells {
        let comps_a = sh_a.components();
        for sh_b in &basis.shells {
            let comps_b = sh_b.components();
            for (ia, &ca) in comps_a.iter().enumerate() {
                let mu = sh_a.ao_offset + ia;
                let a = ca.map(|v| v as i32);
                for (ib, &cb) in comps_b.iter().enumerate() {
                    let nu = sh_b.ao_offset + ib;
                    let b = cb.map(|v| v as i32);
                    let mut sum = [0.0f64; 3];
                    for (pa_idx, pa) in sh_a.primitives.iter().enumerate() {
                        let na = pa.coeff * sh_a.primitive_norm_for(pa_idx, ca);
                        for (pb_idx, pb) in sh_b.primitives.iter().enumerate() {
                            let nb = pb.coeff * sh_b.primitive_norm_for(pb_idx, cb);
                            let pair = GaussianPair::new(
                                pa.exponent,
                                sh_a.center,
                                pb.exponent,
                                sh_b.center,
                            );
                            if pair.kab < 1e-18 {
                                continue;
                            }
                            let w = na * nb * pair.kab;
                            let sx = overlap_1d(a[0], b[0], pair.pa[0], pair.pb[0], pair.gamma);
                            let sy = overlap_1d(a[1], b[1], pair.pa[1], pair.pb[1], pair.gamma);
                            let sz = overlap_1d(a[2], b[2], pair.pa[2], pair.pb[2], pair.gamma);
                            let mx = moment_1d(a[0], b[0], sh_a.center[0], origin[0], pair.pa[0], pair.pb[0], pair.gamma);
                            let my = moment_1d(a[1], b[1], sh_a.center[1], origin[1], pair.pa[1], pair.pb[1], pair.gamma);
                            let mz = moment_1d(a[2], b[2], sh_a.center[2], origin[2], pair.pa[2], pair.pb[2], pair.gamma);
                            sum[0] += w * mx * sy * sz;
                            sum[1] += w * sx * my * sz;
                            sum[2] += w * sx * sy * mz;
                        }
                    }
                    for q in 0..3 {
                        mats[q].set(mu, nu, sum[q]);
                    }
                }
            }
        }
    }
    mats
}

/// Computes velocity-gauge electric dipole (nabla) integrals `<mu | d/dr_q | nu>` for `q = 0, 1, 2`.
///
/// The resulting matrices are real antisymmetric: `M[q](mu, nu) = -M[q](nu, mu)`.
pub fn compute_nabla_ao(basis: &BasisSet) -> [Matrix2D; 3] {
    let n = basis.n_ao;
    let mut mats = [
        Matrix2D::zeros(n, n),
        Matrix2D::zeros(n, n),
        Matrix2D::zeros(n, n),
    ];

    for sh_a in &basis.shells {
        let comps_a = sh_a.components();
        for sh_b in &basis.shells {
            let comps_b = sh_b.components();
            for (ia, &ca) in comps_a.iter().enumerate() {
                let mu = sh_a.ao_offset + ia;
                let a = ca.map(|v| v as i32);
                for (ib, &cb) in comps_b.iter().enumerate() {
                    let nu = sh_b.ao_offset + ib;
                    let b = cb.map(|v| v as i32);
                    let mut sum = [0.0f64; 3];
                    for (pa_idx, pa) in sh_a.primitives.iter().enumerate() {
                        let na = pa.coeff * sh_a.primitive_norm_for(pa_idx, ca);
                        for (pb_idx, pb) in sh_b.primitives.iter().enumerate() {
                            let nb = pb.coeff * sh_b.primitive_norm_for(pb_idx, cb);
                            let pair = GaussianPair::new(
                                pa.exponent,
                                sh_a.center,
                                pb.exponent,
                                sh_b.center,
                            );
                            if pair.kab < 1e-18 {
                                continue;
                            }
                            let w = na * nb * pair.kab;
                            let sx = overlap_1d(a[0], b[0], pair.pa[0], pair.pb[0], pair.gamma);
                            let sy = overlap_1d(a[1], b[1], pair.pa[1], pair.pb[1], pair.gamma);
                            let sz = overlap_1d(a[2], b[2], pair.pa[2], pair.pb[2], pair.gamma);
                            let dx = nabla_1d(a[0], b[0], pb.exponent, pair.pa[0], pair.pb[0], pair.gamma);
                            let dy = nabla_1d(a[1], b[1], pb.exponent, pair.pa[1], pair.pb[1], pair.gamma);
                            let dz = nabla_1d(a[2], b[2], pb.exponent, pair.pa[2], pair.pb[2], pair.gamma);
                            sum[0] += w * dx * sy * sz;
                            sum[1] += w * sx * dy * sz;
                            sum[2] += w * sx * sy * dz;
                        }
                    }
                    for q in 0..3 {
                        mats[q].set(mu, nu, sum[q]);
                    }
                }
            }
        }
    }
    mats
}

/// Computes orbital angular momentum integrals `<mu | ((r - O) x nabla)_q | nu>` for `q = 0, 1, 2`.
///
/// The resulting matrices are real antisymmetric. Note that in atomic units:
/// - $\hat{\mathbf{L}} = -i (\mathbf{r} - \mathbf{O}) \times \nabla$
/// - $\hat{\mathbf{m}} = -\frac{1}{2} \hat{\mathbf{L}} = \frac{i}{2} (\mathbf{r} - \mathbf{O}) \times \nabla$.
pub fn compute_angular_momentum_ao(basis: &BasisSet, origin: [f64; 3]) -> [Matrix2D; 3] {
    let n = basis.n_ao;
    let mut mats = [
        Matrix2D::zeros(n, n),
        Matrix2D::zeros(n, n),
        Matrix2D::zeros(n, n),
    ];

    for sh_a in &basis.shells {
        let comps_a = sh_a.components();
        for sh_b in &basis.shells {
            let comps_b = sh_b.components();
            for (ia, &ca) in comps_a.iter().enumerate() {
                let mu = sh_a.ao_offset + ia;
                let a = ca.map(|v| v as i32);
                for (ib, &cb) in comps_b.iter().enumerate() {
                    let nu = sh_b.ao_offset + ib;
                    let b = cb.map(|v| v as i32);
                    let mut sum = [0.0f64; 3];
                    for (pa_idx, pa) in sh_a.primitives.iter().enumerate() {
                        let na = pa.coeff * sh_a.primitive_norm_for(pa_idx, ca);
                        for (pb_idx, pb) in sh_b.primitives.iter().enumerate() {
                            let nb = pb.coeff * sh_b.primitive_norm_for(pb_idx, cb);
                            let pair = GaussianPair::new(
                                pa.exponent,
                                sh_a.center,
                                pb.exponent,
                                sh_b.center,
                            );
                            if pair.kab < 1e-18 {
                                continue;
                            }
                            let w = na * nb * pair.kab;
                            let sx = overlap_1d(a[0], b[0], pair.pa[0], pair.pb[0], pair.gamma);
                            let sy = overlap_1d(a[1], b[1], pair.pa[1], pair.pb[1], pair.gamma);
                            let sz = overlap_1d(a[2], b[2], pair.pa[2], pair.pb[2], pair.gamma);
                            let mx = moment_1d(a[0], b[0], sh_a.center[0], origin[0], pair.pa[0], pair.pb[0], pair.gamma);
                            let my = moment_1d(a[1], b[1], sh_a.center[1], origin[1], pair.pa[1], pair.pb[1], pair.gamma);
                            let mz = moment_1d(a[2], b[2], sh_a.center[2], origin[2], pair.pa[2], pair.pb[2], pair.gamma);
                            let dx = nabla_1d(a[0], b[0], pb.exponent, pair.pa[0], pair.pb[0], pair.gamma);
                            let dy = nabla_1d(a[1], b[1], pb.exponent, pair.pa[1], pair.pb[1], pair.gamma);
                            let dz = nabla_1d(a[2], b[2], pb.exponent, pair.pa[2], pair.pb[2], pair.gamma);

                            // ((r - O) x nabla)
                            sum[0] += w * sx * (my * dz - mz * dy);
                            sum[1] += w * sy * (mz * dx - mx * dz);
                            sum[2] += w * sz * (mx * dy - my * dx);
                        }
                    }
                    for q in 0..3 {
                        mats[q].set(mu, nu, sum[q]);
                    }
                }
            }
        }
    }
    mats
}

/// Computes the imaginary part of the first-order GIAO overlap derivative with respect to
/// magnetic field $B_q$:
/// $$S^{(B_q)}_{\mu\nu} = i \cdot \frac{1}{2} \langle \mu | ((\mathbf{R}_\mu - \mathbf{R}_\nu) \times \mathbf{r})_q | \nu \rangle$$
/// Note: returned matrices are real antisymmetric (`Im[dS/dB_q]`), and satisfy gauge-invariant
/// combination with $h^{(B_q)}$ when shifting molecular coordinates by any constant vector.
pub fn compute_giao_overlap_ao(basis: &BasisSet) -> [Matrix2D; 3] {
    let n = basis.n_ao;
    let mut mats = [
        Matrix2D::zeros(n, n),
        Matrix2D::zeros(n, n),
        Matrix2D::zeros(n, n),
    ];

    for sh_a in &basis.shells {
        let comps_a = sh_a.components();
        for sh_b in &basis.shells {
            let comps_b = sh_b.components();
            let ab = [
                sh_a.center[0] - sh_b.center[0],
                sh_a.center[1] - sh_b.center[1],
                sh_a.center[2] - sh_b.center[2],
            ];
            if ab[0] == 0.0 && ab[1] == 0.0 && ab[2] == 0.0 {
                continue;
            }
            for (ia, &ca) in comps_a.iter().enumerate() {
                let mu = sh_a.ao_offset + ia;
                let a = ca.map(|v| v as i32);
                for (ib, &cb) in comps_b.iter().enumerate() {
                    let nu = sh_b.ao_offset + ib;
                    let b = cb.map(|v| v as i32);
                    let mut sum = [0.0f64; 3];
                    for (pa_idx, pa) in sh_a.primitives.iter().enumerate() {
                        let na = pa.coeff * sh_a.primitive_norm_for(pa_idx, ca);
                        for (pb_idx, pb) in sh_b.primitives.iter().enumerate() {
                            let nb = pb.coeff * sh_b.primitive_norm_for(pb_idx, cb);
                            let pair = GaussianPair::new(
                                pa.exponent,
                                sh_a.center,
                                pb.exponent,
                                sh_b.center,
                            );
                            if pair.kab < 1e-18 {
                                continue;
                            }
                            let w = 0.5 * na * nb * pair.kab;
                            let sx = overlap_1d(a[0], b[0], pair.pa[0], pair.pb[0], pair.gamma);
                            let sy = overlap_1d(a[1], b[1], pair.pa[1], pair.pb[1], pair.gamma);
                            let sz = overlap_1d(a[2], b[2], pair.pa[2], pair.pb[2], pair.gamma);
                            let rx = moment_1d(a[0], b[0], sh_a.center[0], 0.0, pair.pa[0], pair.pb[0], pair.gamma);
                            let ry = moment_1d(a[1], b[1], sh_a.center[1], 0.0, pair.pa[1], pair.pb[1], pair.gamma);
                            let rz = moment_1d(a[2], b[2], sh_a.center[2], 0.0, pair.pa[2], pair.pb[2], pair.gamma);
                            let r_int = [rx * sy * sz, sx * ry * sz, sx * sy * rz];
                            sum[0] += w * (ab[1] * r_int[2] - ab[2] * r_int[1]);
                            sum[1] += w * (ab[2] * r_int[0] - ab[0] * r_int[2]);
                            sum[2] += w * (ab[0] * r_int[1] - ab[1] * r_int[0]);
                        }
                    }
                    for q in 0..3 {
                        mats[q].set(mu, nu, sum[q]);
                    }
                }
            }
        }
    }
    mats
}

/// Computes the exact paramagnetic spin-orbit (PSO) hyperfine integral matrices for nucleus `c`:
/// $$h^{\text{PSO}}_{q,\mu\nu} = \left\langle \mu \middle| \frac{((\mathbf{r} - \mathbf{C}) \times \nabla)_q}{|\mathbf{r} - \mathbf{C}|^3} \middle| \nu \right\rangle$$
/// using exact primitive differentiation of the Coulomb operator `1/|r - C|`.
pub fn compute_giao_pso_ao(basis: &BasisSet, nucleus_bohr: [f64; 3]) -> [Matrix2D; 3] {
    let n = basis.n_ao;
    let mut mats = [
        Matrix2D::zeros(n, n),
        Matrix2D::zeros(n, n),
        Matrix2D::zeros(n, n),
    ];

    let mut boys_vals = [0.0f64; 24];

    for sh_a in &basis.shells {
        let comps_a = sh_a.components();
        let la = sh_a.shell_type.angular_momentum() as usize;
        for sh_b in &basis.shells {
            let comps_b = sh_b.components();
            let lb = sh_b.shell_type.angular_momentum() as usize;
            let max_m = la + lb + 2;
            let max_a = la + 1;
            let max_b = lb + 2;
            for (pa_idx, pa) in sh_a.primitives.iter().enumerate() {
                for (pb_idx, pb) in sh_b.primitives.iter().enumerate() {
                    let pair =
                        GaussianPair::new(pa.exponent, sh_a.center, pb.exponent, sh_b.center);
                    if pair.kab < 1e-18 {
                        continue;
                    }
                    let pc = [
                        pair.p[0] - nucleus_bohr[0],
                        pair.p[1] - nucleus_bohr[1],
                        pair.p[2] - nucleus_bohr[2],
                    ];
                    let rpc2 = pc[0] * pc[0] + pc[1] * pc[1] + pc[2] * pc[2];
                    let t_val = pair.gamma * rpc2;
                    boys_batch(max_m, t_val, &mut boys_vals[..=max_m]);
                    let mut mv = MemoVrr::new(max_a, max_b, max_m, &pair, nucleus_bohr, &boys_vals[..=max_m]);

                    for (ia, &ca) in comps_a.iter().enumerate() {
                        let mu = sh_a.ao_offset + ia;
                        let na = pa.coeff * sh_a.primitive_norm_for(pa_idx, ca);
                        for (ib, &cb) in comps_b.iter().enumerate() {
                            let nu = sh_b.ao_offset + ib;
                            let nb = pb.coeff * sh_b.primitive_norm_for(pb_idx, cb);
                            let w = na * nb;
                            let pso = mv.pso(ca, cb, pa.exponent, pb.exponent);
                            for q in 0..3 {
                                let prev = mats[q].get(mu, nu);
                                mats[q].set(mu, nu, prev + w * pso[q]);
                            }
                        }
                    }
                }
            }
        }
    }
    mats
}

struct MemoVrr<'a> {
    sa: usize,
    sb: usize,
    sm: usize,
    pair: &'a GaussianPair,
    pc: [f64; 3],
    boys: &'a [f64],
    inv_2g: f64,
    buf: Vec<f64>,
}

impl<'a> MemoVrr<'a> {
    fn new(
        max_a: usize,
        max_b: usize,
        max_m: usize,
        pair: &'a GaussianPair,
        c: [f64; 3],
        boys: &'a [f64],
    ) -> Self {
        let sa = max_a + 1;
        let sb = max_b + 1;
        let sm = max_m + 1;
        let len = sa * sa * sa * sb * sb * sb * sm;
        Self {
            sa,
            sb,
            sm,
            pair,
            pc: [pair.p[0] - c[0], pair.p[1] - c[1], pair.p[2] - c[2]],
            boys,
            inv_2g: 0.5 / pair.gamma,
            buf: vec![f64::NAN; len],
        }
    }

    #[inline]
    fn idx(&self, a: [u8; 3], b: [u8; 3], m: usize) -> usize {
        let i = (((((a[0] as usize) * self.sa + a[1] as usize) * self.sa + a[2] as usize) * self.sb
            + b[0] as usize)
            * self.sb
            + b[1] as usize)
            * self.sb
            + b[2] as usize;
        i * self.sm + m
    }

    fn vrr(&mut self, a: [u8; 3], b: [u8; 3], m: usize) -> f64 {
        let k = self.idx(a, b, m);
        let cached = self.buf[k];
        if !cached.is_nan() {
            return cached;
        }
        let val = if a == [0, 0, 0] && b == [0, 0, 0] {
            (2.0 * std::f64::consts::PI / self.pair.gamma) * self.pair.kab * self.boys[m]
        } else {
            let mut out = 0.0;
            let mut done = false;
            for axis in 0..3 {
                if a[axis] > 0 {
                    let mut a1 = a;
                    a1[axis] -= 1;
                    let mut v = self.pair.pa[axis] * self.vrr(a1, b, m)
                        - self.pc[axis] * self.vrr(a1, b, m + 1);
                    if a1[axis] > 0 {
                        let mut a2 = a1;
                        a2[axis] -= 1;
                        v += (a1[axis] as f64) * self.inv_2g
                            * (self.vrr(a2, b, m) - self.vrr(a2, b, m + 1));
                    }
                    if b[axis] > 0 {
                        let mut b1 = b;
                        b1[axis] -= 1;
                        v += (b[axis] as f64) * self.inv_2g
                            * (self.vrr(a1, b1, m) - self.vrr(a1, b1, m + 1));
                    }
                    out = v;
                    done = true;
                    break;
                }
            }
            if !done {
                for axis in 0..3 {
                    if b[axis] > 0 {
                        let mut b1 = b;
                        b1[axis] -= 1;
                        let mut v = self.pair.pb[axis] * self.vrr(a, b1, m)
                            - self.pc[axis] * self.vrr(a, b1, m + 1);
                        if b1[axis] > 0 {
                            let mut b2 = b1;
                            b2[axis] -= 1;
                            v += (b1[axis] as f64) * self.inv_2g
                                * (self.vrr(a, b2, m) - self.vrr(a, b2, m + 1));
                        }
                        out = v;
                        break;
                    }
                }
            }
            out
        };
        self.buf[k] = val;
        val
    }

    #[inline]
    fn efield(&mut self, a: [u8; 3], b: [u8; 3], alpha: f64, beta: f64, axis: usize) -> f64 {
        let mut ap = a;
        ap[axis] += 1;
        let mut bp = b;
        bp[axis] += 1;
        let mut val = 2.0 * alpha * self.vrr(ap, b, 0) + 2.0 * beta * self.vrr(a, bp, 0);
        if a[axis] > 0 {
            let mut am = a;
            am[axis] -= 1;
            val -= (a[axis] as f64) * self.vrr(am, b, 0);
        }
        if b[axis] > 0 {
            let mut bm = b;
            bm[axis] -= 1;
            val -= (b[axis] as f64) * self.vrr(a, bm, 0);
        }
        -val
    }

    fn pso(&mut self, a: [u8; 3], b: [u8; 3], alpha_e: f64, beta_e: f64) -> [f64; 3] {
        let mut ef_d = [[0.0f64; 3]; 3];
        for j in 0..3 {
            let mut bp = b;
            bp[j] += 1;
            let c_plus = -2.0 * beta_e;
            let has_m = b[j] > 0;
            let mut bm = b;
            if has_m {
                bm[j] -= 1;
            }
            let c_minus = b[j] as f64;
            for i in 0..3 {
                if i == j {
                    continue;
                }
                let mut v = c_plus * self.efield(a, bp, alpha_e, beta_e, i);
                if has_m {
                    v += c_minus * self.efield(a, bm, alpha_e, beta_e, i);
                }
                ef_d[i][j] = v;
            }
        }
        [
            ef_d[1][2] - ef_d[2][1],
            ef_d[2][0] - ef_d[0][2],
            ef_d[0][1] - ef_d[1][0],
        ]
    }
}

/// Computes the 9 components `[alpha][beta]` (row-major `alpha * 3 + beta`) of the
/// GIAO phase-derivative paramagnetic spin-orbit (PSO) integral matrix for nucleus `nucleus_bohr`:
/// $$h^{\text{PSO,phase}}_{\mu\nu,\alpha\beta} = \frac{1}{2}\left\langle\mu\middle|
/// ((\mathbf{R}_\mu - \mathbf{R}_\nu)\times\mathbf{r})_\beta
/// \frac{((\mathbf{r}-\mathbf{C})\times\nabla)_\alpha}{|\mathbf{r}-\mathbf{C}|^3}\middle|\nu\right\rangle.$$
/// Contracted with the ground-state density $P^{(0)}$, this cancels the translation-shift term
/// of $\operatorname{Tr}(P^{(B_\beta)} h^{\text{PSO}}_\alpha)$ identically to machine precision.
pub fn compute_giao_pso_phase_ao(basis: &BasisSet, nucleus_bohr: [f64; 3]) -> Vec<Matrix2D> {
    let n = basis.n_ao;
    let mut mats: Vec<Matrix2D> = (0..9).map(|_| Matrix2D::zeros(n, n)).collect();
    let mut boys_vals = [0.0f64; 28];

    // Fast path using memoized VRR table (eliminates exponential recursion on d/f shells).
    for sh_a in &basis.shells {
        let comps_a = sh_a.components();
        let la = sh_a.shell_type.angular_momentum() as usize;
        for sh_b in &basis.shells {
            let ab = [
                sh_a.center[0] - sh_b.center[0],
                sh_a.center[1] - sh_b.center[1],
                sh_a.center[2] - sh_b.center[2],
            ];
            if ab[0] == 0.0 && ab[1] == 0.0 && ab[2] == 0.0 {
                continue;
            }
            let comps_b = sh_b.components();
            let lb = sh_b.shell_type.angular_momentum() as usize;
            let max_m = la + lb + 3;
            let max_a = la + 2;
            let max_b = lb + 2;
            // Use dense memoized VRR table (eliminates exponential recursion on d/f shells).
            for (pa_idx, pa) in sh_a.primitives.iter().enumerate() {
                for (pb_idx, pb) in sh_b.primitives.iter().enumerate() {
                    let pair =
                        GaussianPair::new(pa.exponent, sh_a.center, pb.exponent, sh_b.center);
                    if pair.kab < 1e-18 {
                        continue;
                    }
                    let pc = [
                        pair.p[0] - nucleus_bohr[0],
                        pair.p[1] - nucleus_bohr[1],
                        pair.p[2] - nucleus_bohr[2],
                    ];
                    let rpc2 = pc[0] * pc[0] + pc[1] * pc[1] + pc[2] * pc[2];
                    boys_batch(max_m, pair.gamma * rpc2, &mut boys_vals[..=max_m]);
                    let bv = &boys_vals[..=max_m];

                    // Memoized VRR (uses bounded HashMap only if dense buffer would exceed 4M elems)
                    let mut dense = if (max_a + 1).pow(3) * (max_b + 1).pow(3) * (max_m + 1) <= 1_000_000 {
                        Some(MemoVrr::new(max_a, max_b, max_m, &pair, nucleus_bohr, bv))
                    } else {
                        None
                    };
                    if let Some(ref mut mv) = dense {
                        for (ia, &ca) in comps_a.iter().enumerate() {
                            let mu = sh_a.ao_offset + ia;
                            let na = pa.coeff * sh_a.primitive_norm_for(pa_idx, ca);
                            for (ib, &cb) in comps_b.iter().enumerate() {
                                let nu = sh_b.ao_offset + ib;
                                let nb = pb.coeff * sh_b.primitive_norm_for(pb_idx, cb);
                                let w = 0.5 * na * nb;

                                let p0 = mv.pso(ca, cb, pa.exponent, pb.exponent);
                                let mut r_pso = [[0.0f64; 3]; 3];
                                for k in 0..3 {
                                    let mut ap = ca;
                                    ap[k] += 1;
                                    let pk = mv.pso(ap, cb, pa.exponent, pb.exponent);
                                    for alpha in 0..3 {
                                        r_pso[k][alpha] = pk[alpha] + sh_a.center[k] * p0[alpha];
                                    }
                                }
                                for alpha in 0..3 {
                                    let c0 = ab[1] * r_pso[2][alpha] - ab[2] * r_pso[1][alpha];
                                    let c1 = ab[2] * r_pso[0][alpha] - ab[0] * r_pso[2][alpha];
                                    let c2 = ab[0] * r_pso[1][alpha] - ab[1] * r_pso[0][alpha];
                                    let idx0 = alpha * 3;
                                    let prev0 = mats[idx0].get(mu, nu);
                                    mats[idx0].set(mu, nu, prev0 + w * c0);
                                    let prev1 = mats[idx0 + 1].get(mu, nu);
                                    mats[idx0 + 1].set(mu, nu, prev1 + w * c1);
                                    let prev2 = mats[idx0 + 2].get(mu, nu);
                                    mats[idx0 + 2].set(mu, nu, prev2 + w * c2);
                                }
                            }
                        }
                    } else {
                        // Sparse HashMap memoization for very high-L pairs (f+f etc.)
                        let mut cache = std::collections::HashMap::<([u8; 3], [u8; 3], usize), f64>::with_capacity(2048);
                        fn vrr_map(
                            a: [u8; 3], b: [u8; 3], m: usize,
                            pair: &GaussianPair, pc: [f64; 3], inv_2g: f64, bv: &[f64],
                            cache: &mut std::collections::HashMap<([u8; 3], [u8; 3], usize), f64>,
                        ) -> f64 {
                            if let Some(&v) = cache.get(&(a, b, m)) {
                                return v;
                            }
                            let val = if a == [0, 0, 0] && b == [0, 0, 0] {
                                (2.0 * std::f64::consts::PI / pair.gamma) * pair.kab * bv[m]
                            } else {
                                let mut out = 0.0;
                                let mut done = false;
                                for axis in 0..3 {
                                    if a[axis] > 0 {
                                        let mut a1 = a; a1[axis] -= 1;
                                        let mut v = pair.pa[axis] * vrr_map(a1, b, m, pair, pc, inv_2g, bv, cache)
                                            - pc[axis] * vrr_map(a1, b, m + 1, pair, pc, inv_2g, bv, cache);
                                        if a1[axis] > 0 {
                                            let mut a2 = a1; a2[axis] -= 1;
                                            v += (a1[axis] as f64) * inv_2g * (vrr_map(a2, b, m, pair, pc, inv_2g, bv, cache) - vrr_map(a2, b, m + 1, pair, pc, inv_2g, bv, cache));
                                        }
                                        if b[axis] > 0 {
                                            let mut b1 = b; b1[axis] -= 1;
                                            v += (b[axis] as f64) * inv_2g * (vrr_map(a1, b1, m, pair, pc, inv_2g, bv, cache) - vrr_map(a1, b1, m + 1, pair, pc, inv_2g, bv, cache));
                                        }
                                        out = v; done = true; break;
                                    }
                                }
                                if !done {
                                    for axis in 0..3 {
                                        if b[axis] > 0 {
                                            let mut b1 = b; b1[axis] -= 1;
                                            let mut v = pair.pb[axis] * vrr_map(a, b1, m, pair, pc, inv_2g, bv, cache)
                                                - pc[axis] * vrr_map(a, b1, m + 1, pair, pc, inv_2g, bv, cache);
                                            if b1[axis] > 0 {
                                                let mut b2 = b1; b2[axis] -= 1;
                                                v += (b1[axis] as f64) * inv_2g * (vrr_map(a, b2, m, pair, pc, inv_2g, bv, cache) - vrr_map(a, b2, m + 1, pair, pc, inv_2g, bv, cache));
                                            }
                                            out = v; break;
                                        }
                                    }
                                }
                                out
                            };
                            cache.insert((a, b, m), val);
                            val
                        }
                        let inv_2g = 0.5 / pair.gamma;
                        let mut ef = |a: [u8; 3], b: [u8; 3], ae: f64, be: f64, axis: usize| -> f64 {
                            let mut ap = a; ap[axis] += 1;
                            let mut bp = b; bp[axis] += 1;
                            let mut v = 2.0 * ae * vrr_map(ap, b, 0, &pair, pc, inv_2g, bv, &mut cache)
                                + 2.0 * be * vrr_map(a, bp, 0, &pair, pc, inv_2g, bv, &mut cache);
                            if a[axis] > 0 { let mut am = a; am[axis] -= 1; v -= (a[axis] as f64) * vrr_map(am, b, 0, &pair, pc, inv_2g, bv, &mut cache); }
                            if b[axis] > 0 { let mut bm = b; bm[axis] -= 1; v -= (b[axis] as f64) * vrr_map(a, bm, 0, &pair, pc, inv_2g, bv, &mut cache); }
                            -v
                        };
                        let mut pso_m = |a: [u8; 3], b: [u8; 3]| -> [f64; 3] {
                            let mut ef_d = [[0.0f64; 3]; 3];
                            for j in 0..3 {
                                let mut bp = b; bp[j] += 1;
                                let c_plus = -2.0 * pb.exponent;
                                let has_m = b[j] > 0;
                                let mut bm = b; if has_m { bm[j] -= 1; }
                                let c_minus = b[j] as f64;
                                for i in 0..3 {
                                    if i == j { continue; }
                                    let mut v = c_plus * ef(a, bp, pa.exponent, pb.exponent, i);
                                    if has_m { v += c_minus * ef(a, bm, pa.exponent, pb.exponent, i); }
                                    ef_d[i][j] = v;
                                }
                            }
                            [ef_d[1][2] - ef_d[2][1], ef_d[2][0] - ef_d[0][2], ef_d[0][1] - ef_d[1][0]]
                        };
                        for (ia, &ca) in comps_a.iter().enumerate() {
                            let mu = sh_a.ao_offset + ia;
                            let na = pa.coeff * sh_a.primitive_norm_for(pa_idx, ca);
                            for (ib, &cb) in comps_b.iter().enumerate() {
                                let nu = sh_b.ao_offset + ib;
                                let nb = pb.coeff * sh_b.primitive_norm_for(pb_idx, cb);
                                let w = 0.5 * na * nb;
                                let p0 = pso_m(ca, cb);
                                let mut r_pso = [[0.0f64; 3]; 3];
                                for k in 0..3 {
                                    let mut ap = ca; ap[k] += 1;
                                    let pk = pso_m(ap, cb);
                                    for alpha in 0..3 { r_pso[k][alpha] = pk[alpha] + sh_a.center[k] * p0[alpha]; }
                                }
                                for alpha in 0..3 {
                                    let c0 = ab[1] * r_pso[2][alpha] - ab[2] * r_pso[1][alpha];
                                    let c1 = ab[2] * r_pso[0][alpha] - ab[0] * r_pso[2][alpha];
                                    let c2 = ab[0] * r_pso[1][alpha] - ab[1] * r_pso[0][alpha];
                                    let idx0 = alpha * 3;
                                    let prev0 = mats[idx0].get(mu, nu); mats[idx0].set(mu, nu, prev0 + w * c0);
                                    let prev1 = mats[idx0 + 1].get(mu, nu); mats[idx0 + 1].set(mu, nu, prev1 + w * c1);
                                    let prev2 = mats[idx0 + 2].get(mu, nu); mats[idx0 + 2].set(mu, nu, prev2 + w * c2);
                                }
                            }
                        }
                    }
                    let _ = &mut dense;
                }
            }
        }
    }
    mats
}

/// Computes the 9 components `[alpha][beta]` (row-major `alpha * 3 + beta`) of the
/// GIAO diamagnetic shielding integral matrix for nucleus `nucleus_bohr`:
/// $$h^{(11)}_{\mu\nu,\alpha\beta} = \left\langle \mu \middle| \frac{(\mathbf{r}-\mathbf{R}_\nu)\cdot(\mathbf{r}-\mathbf{C})\,\delta_{\alpha\beta} - (r_\alpha - R_{\nu,\alpha})(r_\beta - C_\beta)}{|\mathbf{r}-\mathbf{C}|^3} \middle| \nu \right\rangle$$
/// Note: using gauge center $\mathbf{R}_\nu$ (the ket shell center) gives the exact GIAO
/// diamagnetic contribution, which is strictly invariant under global molecular translation!
pub fn compute_giao_diamagnetic_ao(basis: &BasisSet, nucleus_bohr: [f64; 3]) -> Vec<Matrix2D> {
    let n = basis.n_ao;
    let mut mats: Vec<Matrix2D> = (0..9).map(|_| Matrix2D::zeros(n, n)).collect();
    let mut boys_vals = [0.0f64; 24];

    // Wait: remove unused helper if no longer needed (keep for dia below)
    for sh_a in &basis.shells {
        let comps_a = sh_a.components();
        let la = sh_a.shell_type.angular_momentum() as usize;
        for sh_b in &basis.shells {
            let comps_b = sh_b.components();
            let lb = sh_b.shell_type.angular_momentum() as usize;
            let max_m = la + lb + 2;
            let max_a = la + 1;
            let max_b = lb + 2;
            for (pa_idx, pa) in sh_a.primitives.iter().enumerate() {
                for (pb_idx, pb) in sh_b.primitives.iter().enumerate() {
                    let pair =
                        GaussianPair::new(pa.exponent, sh_a.center, pb.exponent, sh_b.center);
                    if pair.kab < 1e-18 {
                        continue;
                    }
                    let pc = [
                        pair.p[0] - nucleus_bohr[0],
                        pair.p[1] - nucleus_bohr[1],
                        pair.p[2] - nucleus_bohr[2],
                    ];
                    let rpc2 = pc[0] * pc[0] + pc[1] * pc[1] + pc[2] * pc[2];
                    let t_val = pair.gamma * rpc2;
                    boys_batch(max_m, t_val, &mut boys_vals[..=max_m]);
                    let mut mv = MemoVrr::new(max_a, max_b, max_m, &pair, nucleus_bohr, &boys_vals[..=max_m]);

                    for (ia, &ca) in comps_a.iter().enumerate() {
                        let mu = sh_a.ao_offset + ia;
                        let na = pa.coeff * sh_a.primitive_norm_for(pa_idx, ca);
                        for (ib, &cb) in comps_b.iter().enumerate() {
                            let nu = sh_b.ao_offset + ib;
                            let nb = pb.coeff * sh_b.primitive_norm_for(pb_idx, cb);
                            let w = na * nb;

                            let mut m_ij = [[0.0f64; 3]; 3];
                            for i in 0..3 {
                                let mut bp = cb;
                                bp[i] += 1;
                                for j in 0..3 {
                                    m_ij[i][j] = mv.efield(ca, bp, pa.exponent, pb.exponent, j);
                                }
                            }
                            let trace = m_ij[0][0] + m_ij[1][1] + m_ij[2][2];
                            for alpha in 0..3 {
                                for beta in 0..3 {
                                    let val = if alpha == beta {
                                        trace - m_ij[alpha][beta]
                                    } else {
                                        -m_ij[alpha][beta]
                                    };
                                    let idx = alpha * 3 + beta;
                                    let prev = mats[idx].get(mu, nu);
                                    mats[idx].set(mu, nu, prev + w * val);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    mats
}

/// Computes the imaginary part of the first-order GIAO core Hamiltonian derivative with respect
/// to external magnetic field $B_q$ ($q \in \{x, y, z\}$):
/// $$h^{(B_q)}_{\mu\nu} = i\,\tilde{h}^{(q)}_{\mu\nu}, \quad
/// \tilde{h}^{(q)}_{\mu\nu} = \frac{1}{2}\langle\mu|((\mathbf{R}_\mu-\mathbf{R}_\nu)\times\mathbf{r})_q(\hat{T}+\hat{V}_{\text{nuc}})|\nu\rangle
/// - \frac{1}{2}\langle\mu|((\mathbf{r}-\mathbf{R}_\nu)\times\nabla)_q|\nu\rangle.$$
///
/// The returned matrices are exact real antisymmetric: $\tilde{h}^{(q)}_{\nu\mu} = -\tilde{h}^{(q)}_{\mu\nu}$.
pub fn compute_giao_hcore_ao(basis: &BasisSet, mol: &Molecule) -> [Matrix2D; 3] {
    let n = basis.n_ao;
    let mut mats = [
        Matrix2D::zeros(n, n),
        Matrix2D::zeros(n, n),
        Matrix2D::zeros(n, n),
    ];
    let mut boys_vals = [0.0f64; 24];

    for sh_a in &basis.shells {
        let comps_a = sh_a.components();
        let la = sh_a.shell_type.angular_momentum();
        for sh_b in &basis.shells {
            let comps_b = sh_b.components();
            let lb = sh_b.shell_type.angular_momentum();
            let ab = [
                sh_a.center[0] - sh_b.center[0],
                sh_a.center[1] - sh_b.center[1],
                sh_a.center[2] - sh_b.center[2],
            ];
            let same_center = ab[0] == 0.0 && ab[1] == 0.0 && ab[2] == 0.0;
            let max_m = (la + lb + 2) as usize;

            for (ia, &ca) in comps_a.iter().enumerate() {
                let mu = sh_a.ao_offset + ia;
                let a_i32 = ca.map(|v| v as i32);
                for (ib, &cb) in comps_b.iter().enumerate() {
                    let nu = sh_b.ao_offset + ib;
                    let b_i32 = cb.map(|v| v as i32);
                    let mut sum = [0.0f64; 3];

                    for (pa_idx, pa) in sh_a.primitives.iter().enumerate() {
                        let na = pa.coeff * sh_a.primitive_norm_for(pa_idx, ca);
                        for (pb_idx, pb) in sh_b.primitives.iter().enumerate() {
                            let nb = pb.coeff * sh_b.primitive_norm_for(pb_idx, cb);
                            let pair = GaussianPair::new(
                                pa.exponent,
                                sh_a.center,
                                pb.exponent,
                                sh_b.center,
                            );
                            if pair.kab < 1e-18 {
                                continue;
                            }
                            let w = 0.5 * na * nb;

                            // 1) Angular momentum term centered at ket center R_nu:
                            //    -0.5 * <a | ((r - R_nu) x nabla)_q | b>
                            let sx = overlap_1d(a_i32[0], b_i32[0], pair.pa[0], pair.pb[0], pair.gamma);
                            let sy = overlap_1d(a_i32[1], b_i32[1], pair.pa[1], pair.pb[1], pair.gamma);
                            let sz = overlap_1d(a_i32[2], b_i32[2], pair.pa[2], pair.pb[2], pair.gamma);
                            let mx = moment_1d(a_i32[0], b_i32[0], sh_a.center[0], sh_b.center[0], pair.pa[0], pair.pb[0], pair.gamma);
                            let my = moment_1d(a_i32[1], b_i32[1], sh_a.center[1], sh_b.center[1], pair.pa[1], pair.pb[1], pair.gamma);
                            let mz = moment_1d(a_i32[2], b_i32[2], sh_a.center[2], sh_b.center[2], pair.pa[2], pair.pb[2], pair.gamma);
                            let dx = nabla_1d(a_i32[0], b_i32[0], pb.exponent, pair.pa[0], pair.pb[0], pair.gamma);
                            let dy = nabla_1d(a_i32[1], b_i32[1], pb.exponent, pair.pa[1], pair.pb[1], pair.gamma);
                            let dz = nabla_1d(a_i32[2], b_i32[2], pb.exponent, pair.pa[2], pair.pb[2], pair.gamma);
                            let wl = w * pair.kab;
                            sum[0] -= wl * sx * (my * dz - mz * dy);
                            sum[1] -= wl * sy * (mz * dx - mx * dz);
                            sum[2] -= wl * sz * (mx * dy - my * dx);

                            if same_center {
                                continue;
                            }

                            // 2) GIAO phase derivative term:
                            //    +0.5 * <a | ((R_a - R_b) x r)_q * (T + V_nuc) | b>
                            // Using r_k |a> = |a + e_k> + R_{a,k} |a>
                            let h_base_t = kinetic_primitive(a_i32, b_i32, pb.exponent, &pair);
                            let mut r_h = [0.0f64; 3];
                            for k in 0..3 {
                                let mut ap_i32 = a_i32;
                                ap_i32[k] += 1;
                                r_h[k] = kinetic_primitive(ap_i32, b_i32, pb.exponent, &pair)
                                    + sh_a.center[k] * h_base_t;
                            }

                            for atom in &mol.atoms {
                                let z_c = atom.z as f64;
                                if z_c == 0.0 {
                                    continue;
                                }
                                let c = atom.position_bohr;
                                let pc = [pair.p[0] - c[0], pair.p[1] - c[1], pair.p[2] - c[2]];
                                let t_val = pair.gamma * (pc[0] * pc[0] + pc[1] * pc[1] + pc[2] * pc[2]);
                                boys_batch(max_m, t_val, &mut boys_vals[..=max_m]);
                                let v0 = nuclear_vrr(ca, cb, 0, &pair, c, &boys_vals[..=max_m]);
                                for k in 0..3 {
                                    let mut ap = ca;
                                    ap[k] += 1;
                                    let vk = nuclear_vrr(ap, cb, 0, &pair, c, &boys_vals[..=max_m]);
                                    r_h[k] -= z_c * (vk + sh_a.center[k] * v0);
                                }
                            }

                            sum[0] += w * (ab[1] * r_h[2] - ab[2] * r_h[1]);
                            sum[1] += w * (ab[2] * r_h[0] - ab[0] * r_h[2]);
                            sum[2] += w * (ab[0] * r_h[1] - ab[1] * r_h[0]);
                        }
                    }

                    for q in 0..3 {
                        mats[q].set(mu, nu, sum[q]);
                    }
                }
            }
        }
    }

    mats
}

/// Evaluates the shell-quartet block of first-order GIAO one-side 2e vector integrals:
/// $$G^{\text{vec}}_q(\mu\nu|\lambda\sigma) = \frac{1}{2} \left( (\mathbf{R}_\mu - \mathbf{R}_\nu) \times \langle \phi_\mu \phi_\nu | \mathbf{r}_1 r_{12}^{-1} | \phi_\lambda \phi_\sigma \rangle \right)_q$$
/// for `q = 0, 1, 2`. Returns a flat `Vec<[f64; 3]>` of length `na * nb * nc * nd`.
fn giao_shell_quartet_block(
    sh_a: &calchem_basis::Shell,
    sh_b: &calchem_basis::Shell,
    sh_c: &calchem_basis::Shell,
    sh_d: &calchem_basis::Shell,
    omega: Option<f64>,
) -> Vec<[f64; 3]> {
    let comps_a = sh_a.components();
    let comps_b = sh_b.components();
    let comps_c = sh_c.components();
    let comps_d = sh_d.components();
    let na = comps_a.len();
    let nb = comps_b.len();
    let nc = comps_c.len();
    let nd = comps_d.len();
    let mut out = vec![[0.0f64; 3]; na * nb * nc * nd];

    let ab = [
        sh_a.center[0] - sh_b.center[0],
        sh_a.center[1] - sh_b.center[1],
        sh_a.center[2] - sh_b.center[2],
    ];
    if ab[0] == 0.0 && ab[1] == 0.0 && ab[2] == 0.0 {
        return out;
    }

    let max_ab = (sh_a.shell_type.angular_momentum() + sh_b.shell_type.angular_momentum() + 1) as usize;
    let max_cd = (sh_c.shell_type.angular_momentum() + sh_d.shell_type.angular_momentum()) as usize;

    let norm_a: Vec<Vec<f64>> = (0..sh_a.primitives.len())
        .map(|p| comps_a.iter().map(|&c| sh_a.primitives[p].coeff * sh_a.primitive_norm_for(p, c)).collect())
        .collect();
    let norm_b: Vec<Vec<f64>> = (0..sh_b.primitives.len())
        .map(|p| comps_b.iter().map(|&c| sh_b.primitives[p].coeff * sh_b.primitive_norm_for(p, c)).collect())
        .collect();
    let norm_c: Vec<Vec<f64>> = (0..sh_c.primitives.len())
        .map(|p| comps_c.iter().map(|&c| sh_c.primitives[p].coeff * sh_c.primitive_norm_for(p, c)).collect())
        .collect();
    let norm_d: Vec<Vec<f64>> = (0..sh_d.primitives.len())
        .map(|p| comps_d.iter().map(|&c| sh_d.primitives[p].coeff * sh_d.primitive_norm_for(p, c)).collect())
        .collect();

    for (pa_idx, pa) in sh_a.primitives.iter().enumerate() {
        for (pb_idx, pb) in sh_b.primitives.iter().enumerate() {
            let pair_ab = GaussianPair::new(pa.exponent, sh_a.center, pb.exponent, sh_b.center);
            if pair_ab.kab < 1e-18 {
                continue;
            }
            for (pc_idx, pc) in sh_c.primitives.iter().enumerate() {
                for (pd_idx, pd) in sh_d.primitives.iter().enumerate() {
                    let pair_cd = GaussianPair::new(pc.exponent, sh_c.center, pd.exponent, sh_d.center);
                    if pair_cd.kab < 1e-18 {
                        continue;
                    }
                    let mut data = EriPairData::new_with_omega(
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
                        let wa = 0.5 * norm_a[pa_idx][ia];
                        for (ib, &cb) in comps_b.iter().enumerate() {
                            let wab = wa * norm_b[pb_idx][ib];
                            for (ic, &cc) in comps_c.iter().enumerate() {
                                let wabc = wab * norm_c[pc_idx][ic];
                                for (id, &cd) in comps_d.iter().enumerate() {
                                    let w = wabc * norm_d[pd_idx][id];
                                    let e0 = data.hrr_bra(ca, cb, cc, cd);
                                    let mut m = [0.0f64; 3];
                                    for k in 0..3 {
                                        let mut cap = ca;
                                        cap[k] += 1;
                                        m[k] = data.hrr_bra(cap, cb, cc, cd) + sh_a.center[k] * e0;
                                    }
                                    let idx = ((ia * nb + ib) * nc + ic) * nd + id;
                                    out[idx][0] += w * (ab[1] * m[2] - ab[2] * m[1]);
                                    out[idx][1] += w * (ab[2] * m[0] - ab[0] * m[2]);
                                    out[idx][2] += w * (ab[0] * m[1] - ab[1] * m[0]);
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

/// Computes the exact imaginary parts of the 2e GIAO skeleton Coulomb ($\tilde{J}^{(q)}$)
/// and exact-exchange ($\tilde{K}^{(q)}$) derivative matrices for a real symmetric total
/// density matrix $P_{\lambda\sigma}$ ($P = 2 D^\alpha$ for closed-shell RHF/RKS):
/// $$J^{[B_q]}_{\mu\nu} = i\,\tilde{J}^{(q)}_{\mu\nu}, \quad
/// K^{[B_q]}_{\mu\nu} = i\,\tilde{K}^{(q)}_{\mu\nu}.$$
/// Both returned matrix triples are real antisymmetric. Pass `omega = Some(w)` for
/// long-range range-separated exchange `erf(w * r_12) / r_12`.
pub fn compute_giao_2e_jk_ao(
    basis: &BasisSet,
    p_tot: &Matrix2D,
    omega: Option<f64>,
    screen_threshold: f64,
) -> ([Matrix2D; 3], [Matrix2D; 3]) {
    let n = basis.n_ao;
    let n_shells = basis.shells.len();
    let sc = SchwarzScreening::new(basis, screen_threshold);

    // Precompute per-shell-pair max |P_tot| for density-weighted Schwarz screening.
    let mut pair_pmax = vec![0.0f64; n_shells * n_shells];
    for sa in 0..n_shells {
        let sha = &basis.shells[sa];
        for sb in sa..n_shells {
            let shb = &basis.shells[sb];
            let mut m = 0.0f64;
            for ia in 0..sha.n_functions() {
                let mu = sha.ao_offset + ia;
                let row = &p_tot.data[mu * n..(mu + 1) * n];
                for ib in 0..shb.n_functions() {
                    let v = row[shb.ao_offset + ib].abs();
                    if v > m {
                        m = v;
                    }
                }
            }
            pair_pmax[sa * n_shells + sb] = m;
            pair_pmax[sb * n_shells + sa] = m;
        }
    }
    let p_global_max = pair_pmax.iter().copied().fold(0.0f64, f64::max).max(1.0);
    let q_thresh = screen_threshold * 1e-2;

    // Collect significant ordered shell pairs (sa < sb) with distinct centers for bra.
    let mut bra_pairs: Vec<(usize, usize, f64)> = Vec::new();
    for sa in 0..n_shells {
        for sb in (sa + 1)..n_shells {
            let ca = basis.shells[sa].center;
            let cb = basis.shells[sb].center;
            if ca[0] == cb[0] && ca[1] == cb[1] && ca[2] == cb[2] {
                continue;
            }
            let b = sc.bound(sa, sb);
            if b > 0.0 {
                bra_pairs.push((sa, sb, b));
            }
        }
    }

    let b_max = sc.bounds.iter().copied().fold(0.0f64, f64::max);
    let mut ket_pairs: Vec<(usize, usize, f64)> = Vec::new();
    for sc_idx in 0..n_shells {
        for sd_idx in sc_idx..n_shells {
            let b = sc.bound(sc_idx, sd_idx);
            if b * b_max * p_global_max >= q_thresh {
                ket_pairs.push((sc_idx, sd_idx, b));
            }
        }
    }

    let (j_tilde, k_half) = bra_pairs
        .par_iter()
        .fold(
            || (vec![0.0f64; 3 * n * n], vec![0.0f64; 3 * n * n]),
            |(mut j_loc, mut kh_loc), &(sa, sb, b_ab)| {
                let sh_a = &basis.shells[sa];
                let sh_b = &basis.shells[sb];
                let na = sh_a.n_functions();
                let nb = sh_b.n_functions();
                let nn = n * n;

                for &(sc_idx, sd_idx, b_cd) in &ket_pairs {
                    let b_prod = b_ab * b_cd;
                    if b_prod * p_global_max < q_thresh {
                        continue;
                    }
                    let p_eff = pair_pmax[sc_idx * n_shells + sd_idx]
                        .max(pair_pmax[sb * n_shells + sd_idx])
                        .max(pair_pmax[sa * n_shells + sd_idx])
                        .max(pair_pmax[sb * n_shells + sc_idx])
                        .max(pair_pmax[sa * n_shells + sc_idx]);
                    if b_prod * p_eff < q_thresh {
                        continue;
                    }
                    let sh_c = &basis.shells[sc_idx];
                    let sh_d = &basis.shells[sd_idx];
                    let nc = sh_c.n_functions();
                    let nd = sh_d.n_functions();
                    let block = giao_shell_quartet_block(sh_a, sh_b, sh_c, sh_d, omega);
                    let same_cd = sc_idx == sd_idx;
                    let w_cd = if same_cd { 1.0 } else { 2.0 };

                    for ia in 0..na {
                        let mu = sh_a.ao_offset + ia;
                        for ib in 0..nb {
                            let nu = sh_b.ao_offset + ib;
                            for ic in 0..nc {
                                let lam = sh_c.ao_offset + ic;
                                for id in 0..nd {
                                    let sig = sh_d.ao_offset + id;
                                    let gv = block[((ia * nb + ib) * nc + ic) * nd + id];
                                    let p_cd = p_tot.get(lam, sig);
                                    let p_bd = p_tot.get(nu, sig);
                                    let p_ad = p_tot.get(mu, sig);
                                    let p_bc = if same_cd { 0.0 } else { p_tot.get(nu, lam) };
                                    let p_ac = if same_cd { 0.0 } else { p_tot.get(mu, lam) };
                                    let j_fac = w_cd * p_cd;

                                    for q in 0..3 {
                                        let g = gv[q];
                                        if g == 0.0 {
                                            continue;
                                        }
                                        let off = q * nn;
                                        j_loc[off + mu * n + nu] += j_fac * g;
                                        j_loc[off + nu * n + mu] -= j_fac * g;

                                        kh_loc[off + mu * n + lam] += p_bd * g;
                                        kh_loc[off + nu * n + lam] -= p_ad * g;
                                        if !same_cd {
                                            kh_loc[off + mu * n + sig] += p_bc * g;
                                            kh_loc[off + nu * n + sig] -= p_ac * g;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                (j_loc, kh_loc)
            },
        )
        .reduce(
            || (vec![0.0f64; 3 * n * n], vec![0.0f64; 3 * n * n]),
            |(mut ja, mut ka), (jb, kb)| {
                for i in 0..ja.len() {
                    ja[i] += jb[i];
                    ka[i] += kb[i];
                }
                (ja, ka)
            },
        );

    let nn = n * n;
    let mut j_mats = [
        Matrix2D::zeros(n, n),
        Matrix2D::zeros(n, n),
        Matrix2D::zeros(n, n),
    ];
    let mut k_mats = [
        Matrix2D::zeros(n, n),
        Matrix2D::zeros(n, n),
        Matrix2D::zeros(n, n),
    ];
    for q in 0..3 {
        let off = q * nn;
        for i in 0..n {
            for j in 0..n {
                j_mats[q].set(i, j, j_tilde[off + i * n + j]);
                k_mats[q].set(
                    i,
                    j,
                    k_half[off + i * n + j] - k_half[off + j * n + i],
                );
            }
        }
    }

    (j_mats, k_mats)
}

/// GPU-accelerated 2e GIAO skeleton Coulomb ($\tilde{J}^{(q)}$) and exact-exchange
/// ($\tilde{K}^{(q)}$) derivative builder with clean CPU fallback.
/// Returns `(j_mats, k_mats, gpu_kernel_invocations, gpu_fallback_invocations)`.
pub fn compute_giao_2e_jk_ao_with_gpu(
    basis: &BasisSet,
    p_tot: &Matrix2D,
    omega: Option<f64>,
    screen_threshold: f64,
    use_gpu: bool,
) -> ([Matrix2D; 3], [Matrix2D; 3], usize, usize) {
    if !use_gpu || !calchem_cuda::is_cuda_available() {
        let (j, k) = compute_giao_2e_jk_ao(basis, p_tot, omega, screen_threshold);
        return (j, k, 0, 0);
    }

    let n = basis.n_ao;
    let n_shells = basis.shells.len();
    if n == 0 || n_shells == 0 {
        let z = || [Matrix2D::zeros(n, n), Matrix2D::zeros(n, n), Matrix2D::zeros(n, n)];
        return (z(), z(), 0, 0);
    }

    let sc = SchwarzScreening::new(basis, screen_threshold);
    let mut pair_pmax = vec![0.0f64; n_shells * n_shells];
    for sa in 0..n_shells {
        let sha = &basis.shells[sa];
        for sb in sa..n_shells {
            let shb = &basis.shells[sb];
            let mut m = 0.0f64;
            for ia in 0..sha.n_functions() {
                let mu = sha.ao_offset + ia;
                let row = &p_tot.data[mu * n..(mu + 1) * n];
                for ib in 0..shb.n_functions() {
                    let v = row[shb.ao_offset + ib].abs();
                    if v > m {
                        m = v;
                    }
                }
            }
            pair_pmax[sa * n_shells + sb] = m;
            pair_pmax[sb * n_shells + sa] = m;
        }
    }
    let p_global_max = pair_pmax.iter().copied().fold(0.0f64, f64::max).max(1.0);
    let q_thresh = screen_threshold * 1e-2;
    let b_max = sc.bounds.iter().copied().fold(0.0f64, f64::max);

    let mut gpu_shells = Vec::with_capacity(n_shells);
    for shell in &basis.shells {
        let l = shell.shell_type.angular_momentum();
        if l > 3 {
            let (j, k) = compute_giao_2e_jk_ao(basis, p_tot, omega, screen_threshold);
            return (j, k, 0, 1);
        }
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

    let mut gpu_bra = Vec::new();
    let mut gpu_ket = Vec::new();
    let mut gpu_prims = Vec::new();

    let mut push_pair = |sa_idx: usize, sb_idx: usize, bound: f64, dst: &mut Vec<calchem_cuda::Grad4cShellPairGpu>| {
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
                bound,
                prim_pair_start: prim_start,
                n_prim_pairs: n_pp,
            });
        }
    };

    for sa in 0..n_shells {
        for sb in (sa + 1)..n_shells {
            let ca = basis.shells[sa].center;
            let cb = basis.shells[sb].center;
            if ca[0] == cb[0] && ca[1] == cb[1] && ca[2] == cb[2] {
                continue;
            }
            let b = sc.bound(sa, sb);
            if b > 0.0 {
                push_pair(sa, sb, b, &mut gpu_bra);
            }
        }
    }
    for sc_idx in 0..n_shells {
        for sd_idx in sc_idx..n_shells {
            let b = sc.bound(sc_idx, sd_idx);
            if b * b_max * p_global_max >= q_thresh {
                push_pair(sc_idx, sd_idx, b, &mut gpu_ket);
            }
        }
    }

    if gpu_bra.is_empty() || gpu_ket.is_empty() || gpu_prims.is_empty() {
        let z = || [Matrix2D::zeros(n, n), Matrix2D::zeros(n, n), Matrix2D::zeros(n, n)];
        return (z(), z(), 0, 0);
    }

    let nn = n * n;
    let mut j_raw = vec![0.0f64; 3 * nn];
    let mut k_half = vec![0.0f64; 3 * nn];
    if calchem_cuda::cuda_giao_2e_jk(
        &gpu_shells,
        &gpu_bra,
        &gpu_ket,
        &gpu_prims,
        &p_tot.data,
        &pair_pmax,
        n,
        omega,
        p_global_max,
        q_thresh,
        &mut j_raw,
        &mut k_half,
    ) {
        let mut j_mats = [Matrix2D::zeros(n, n), Matrix2D::zeros(n, n), Matrix2D::zeros(n, n)];
        let mut k_mats = [Matrix2D::zeros(n, n), Matrix2D::zeros(n, n), Matrix2D::zeros(n, n)];
        for q in 0..3 {
            let off = q * nn;
            for i in 0..n {
                for j in 0..n {
                    j_mats[q].set(i, j, j_raw[off + i * n + j] - j_raw[off + j * n + i]);
                    k_mats[q].set(i, j, k_half[off + i * n + j] - k_half[off + j * n + i]);
                }
            }
        }
        (j_mats, k_mats, 1, 0)
    } else {
        let (j, k) = compute_giao_2e_jk_ao(basis, p_tot, omega, screen_threshold);
        (j, k, 0, 1)
    }
}

/// Computes the exact antisymmetric exchange contraction for a real antisymmetric density
/// perturbation $P^{\text{asym}}$ ($P^{\text{asym}}_{\lambda\sigma} = -P^{\text{asym}}_{\sigma\lambda}$):
/// $$K^{\text{asym}}(P)_{\mu\nu} = \sum_{\lambda\sigma} P_{\lambda\sigma} (\mu\lambda | \sigma\nu).$$
/// The returned matrix is real antisymmetric. Pass `omega = Some(w)` for range-separated exchange.
pub fn compute_k_antisym_ao(
    basis: &BasisSet,
    p_asym: &Matrix2D,
    omega: Option<f64>,
    screen_threshold: f64,
) -> Matrix2D {
    let n = basis.n_ao;
    let n_shells = basis.shells.len();
    let sc = SchwarzScreening::new(basis, screen_threshold);

    // Precompute max |P_asym| per shell pair to enable tight screening.
    let mut pair_pmax = vec![0.0f64; n_shells * n_shells];
    for sa in 0..n_shells {
        let sha = &basis.shells[sa];
        for sb in 0..n_shells {
            let shb = &basis.shells[sb];
            let mut m = 0.0f64;
            for ia in 0..sha.n_functions() {
                let mu = sha.ao_offset + ia;
                for ib in 0..shb.n_functions() {
                    let nu = shb.ao_offset + ib;
                    m = m.max(p_asym.get(mu, nu).abs());
                }
            }
            pair_pmax[sa * n_shells + sb] = m;
        }
    }

    // Iterate over unique shell quartets (sa <= sb, sc <= sd, (sa,sb) <= (sc,sd))
    // using all 8-fold permutations of (mu, nu | lam, sig).
    let mut quartets: Vec<[usize; 4]> = Vec::new();
    let b_max = sc.bounds.iter().copied().fold(0.0f64, f64::max);
    let mut sig_pairs: Vec<(usize, usize, f64)> = Vec::new();
    for i in 0..n_shells {
        for j in i..n_shells {
            let b = sc.bound(i, j);
            if b * b_max >= screen_threshold {
                sig_pairs.push((i, j, b));
            }
        }
    }
    for p_idx in 0..sig_pairs.len() {
        let (sa, sb, b_ab) = sig_pairs[p_idx];
        for &(sc_idx, sd_idx, b_cd) in &sig_pairs[p_idx..] {
            if b_ab * b_cd < screen_threshold {
                continue;
            }
            let pmax = pair_pmax[sb * n_shells + sc_idx]
                .max(pair_pmax[sb * n_shells + sd_idx])
                .max(pair_pmax[sa * n_shells + sc_idx])
                .max(pair_pmax[sa * n_shells + sd_idx]);
            if b_ab * b_cd * pmax < screen_threshold * 1e-3 {
                continue;
            }
            quartets.push([sa, sb, sc_idx, sd_idx]);
        }
    }

    let k_flat = quartets
        .par_iter()
        .fold(
            || vec![0.0f64; n * n],
            |mut k_loc, &[sa, sb, sc_idx, sd_idx]| {
                let sh_a = &basis.shells[sa];
                let sh_b = &basis.shells[sb];
                let sh_c = &basis.shells[sc_idx];
                let sh_d = &basis.shells[sd_idx];
                let na = sh_a.n_functions();
                let nb = sh_b.n_functions();
                let nc = sh_c.n_functions();
                let nd = sh_d.n_functions();
                let block = eri_shell_quartet_with_omega(sh_a, sh_b, sh_c, sh_d, omega);

                let same_ab = sa == sb;
                let same_cd = sc_idx == sd_idx;
                let same_pair = sa == sc_idx && sb == sd_idx;

                let mut accum = |i: usize, j: usize, k: usize, l: usize, val: f64| {
                    // K(i, l) += P(j, k) * (ij|kl)
                    k_loc[i * n + l] += p_asym.get(j, k) * val;
                };

                for ia in 0..na {
                    let a = sh_a.ao_offset + ia;
                    for ib in 0..nb {
                        let b = sh_b.ao_offset + ib;
                        if same_ab && b < a {
                            continue;
                        }
                        for ic in 0..nc {
                            let c = sh_c.ao_offset + ic;
                            for id in 0..nd {
                                let d = sh_d.ao_offset + id;
                                if same_cd && d < c {
                                    continue;
                                }
                                if same_pair && (c, d) < (a, b) {
                                    continue;
                                }
                                let val = block[((ia * nb + ib) * nc + ic) * nd + id];
                                if val.abs() < 1e-16 {
                                    continue;
                                }
                                // Enumerate unique 8-fold permutations without double counting
                                let mut perms = [[0usize; 4]; 8];
                                let mut count = 0usize;
                                let candidates = [
                                    [a, b, c, d],
                                    [b, a, c, d],
                                    [a, b, d, c],
                                    [b, a, d, c],
                                    [c, d, a, b],
                                    [d, c, a, b],
                                    [c, d, b, a],
                                    [d, c, b, a],
                                ];
                                for cand in candidates {
                                    if !perms[..count].contains(&cand) {
                                        perms[count] = cand;
                                        count += 1;
                                        accum(cand[0], cand[1], cand[2], cand[3], val);
                                    }
                                }
                            }
                        }
                    }
                }
                k_loc
            },
        )
        .reduce(
            || vec![0.0f64; n * n],
            |mut a, b| {
                for i in 0..a.len() {
                    a[i] += b[i];
                }
                a
            },
        );

    Matrix2D {
        rows: n,
        cols: n,
        data: k_flat,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use calchem_model::{Atom, Molecule};

    fn water_mol() -> Molecule {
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

    #[test]
    fn test_nabla_and_angular_momentum_antisymmetric() {
        let mol = water_mol();
        let basis = BasisSet::from_name("6-31g(d,p)", &mol).unwrap();
        let nabla = compute_nabla_ao(&basis);
        let ang = compute_angular_momentum_ao(&basis, [0.0, 0.0, 0.0]);
        let s_b = compute_giao_overlap_ao(&basis);
        let n = basis.n_ao;
        for q in 0..3 {
            for i in 0..n {
                for j in 0..n {
                    assert!(
                        (nabla[q].get(i, j) + nabla[q].get(j, i)).abs() < 1e-11,
                        "nabla[{q}] not antisymmetric at ({i},{j})"
                    );
                    assert!(
                        (ang[q].get(i, j) + ang[q].get(j, i)).abs() < 1e-11,
                        "ang[{q}] not antisymmetric at ({i},{j})"
                    );
                    assert!(
                        (s_b[q].get(i, j) + s_b[q].get(j, i)).abs() < 1e-11,
                        "s_b[{q}] not antisymmetric at ({i},{j})"
                    );
                }
            }
        }
    }

    #[test]
    fn test_giao_diamagnetic_translation_invariance() {
        let mol1 = water_mol();
        let shift = [5.0 * 1.889_726_124_625_77, -3.0 * 1.889_726_124_625_77, 7.0 * 1.889_726_124_625_77];
        let mut mol2 = mol1.clone();
        for a in &mut mol2.atoms {
            for q in 0..3 {
                a.position_bohr[q] += shift[q];
            }
        }
        let b1 = BasisSet::from_name("sto-3g", &mol1).unwrap();
        let b2 = BasisSet::from_name("sto-3g", &mol2).unwrap();
        let d1 = compute_giao_diamagnetic_ao(&b1, mol1.atoms[0].position_bohr);
        let d2 = compute_giao_diamagnetic_ao(&b2, mol2.atoms[0].position_bohr);
        let n = b1.n_ao;
        let mut max_diff = 0.0f64;
        for k in 0..9 {
            for i in 0..n {
                for j in 0..n {
                    max_diff = max_diff.max((d1[k].get(i, j) - d2[k].get(i, j)).abs());
                }
            }
        }
        assert!(
            max_diff < 1e-11,
            "GIAO diamagnetic matrix changed under global translation: max_diff={max_diff:.3e}"
        );
    }

    #[test]
    fn test_giao_pso_antisymmetric_and_translation_invariant() {
        let mol1 = water_mol();
        let shift = [4.0, -2.5, 6.0];
        let mut mol2 = mol1.clone();
        for a in &mut mol2.atoms {
            for q in 0..3 {
                a.position_bohr[q] += shift[q];
            }
        }
        let b1 = BasisSet::from_name("sto-3g", &mol1).unwrap();
        let b2 = BasisSet::from_name("sto-3g", &mol2).unwrap();
        let p1 = compute_giao_pso_ao(&b1, mol1.atoms[0].position_bohr);
        let p2 = compute_giao_pso_ao(&b2, mol2.atoms[0].position_bohr);
        let n = b1.n_ao;
        let mut max_diff = 0.0f64;
        for q in 0..3 {
            for i in 0..n {
                for j in 0..n {
                    assert!(
                        (p1[q].get(i, j) + p1[q].get(j, i)).abs() < 1e-10,
                        "PSO[{q}] not antisymmetric at ({i},{j})"
                    );
                    max_diff = max_diff.max((p1[q].get(i, j) - p2[q].get(i, j)).abs());
                }
            }
        }
        assert!(
            max_diff < 1e-10,
            "PSO matrix changed under global translation: max_diff={max_diff:.3e}"
        );
    }

    #[test]
    fn test_giao_hcore_antisymmetric_and_covariant() {
        let mol1 = water_mol();
        let shift = [
            5.0 * 1.889_726_124_625_77,
            -3.0 * 1.889_726_124_625_77,
            7.0 * 1.889_726_124_625_77,
        ];
        let mut mol2 = mol1.clone();
        for a in &mut mol2.atoms {
            for q in 0..3 {
                a.position_bohr[q] += shift[q];
            }
        }
        let b1 = BasisSet::from_name("sto-3g", &mol1).unwrap();
        let b2 = BasisSet::from_name("sto-3g", &mol2).unwrap();
        let h1 = compute_giao_hcore_ao(&b1, &mol1);
        let h2 = compute_giao_hcore_ao(&b2, &mol2);
        let t = crate::one_electron::compute_kinetic(&b1);
        let v = crate::one_electron::compute_nuclear(&b1, &mol1);
        let n = b1.n_ao;
        let mut centers = vec![[0.0f64; 3]; n];
        for sh in &b1.shells {
            for i in 0..sh.n_functions() {
                centers[sh.ao_offset + i] = sh.center;
            }
        }
        let mut max_asym = 0.0f64;
        let mut max_cov = 0.0f64;
        for q in 0..3 {
            for i in 0..n {
                for j in 0..n {
                    max_asym = max_asym.max((h1[q].get(i, j) + h1[q].get(j, i)).abs());
                    let rab = [
                        centers[i][0] - centers[j][0],
                        centers[i][1] - centers[j][1],
                        centers[i][2] - centers[j][2],
                    ];
                    let cross = [
                        rab[1] * shift[2] - rab[2] * shift[1],
                        rab[2] * shift[0] - rab[0] * shift[2],
                        rab[0] * shift[1] - rab[1] * shift[0],
                    ];
                    let h0 = t.get(i, j) + v.get(i, j);
                    let expected = h1[q].get(i, j) + 0.5 * cross[q] * h0;
                    max_cov = max_cov.max((h2[q].get(i, j) - expected).abs());
                }
            }
        }
        assert!(max_asym < 1e-10, "GIAO hcore not antisymmetric: max_asym={max_asym:.3e}");
        assert!(max_cov < 1e-10, "GIAO hcore not translation covariant: max_cov={max_cov:.3e}");
    }

    #[test]
    fn test_giao_2e_jk_antisymmetric_and_k_asym() {
        let mol = water_mol();
        let basis = BasisSet::from_name("sto-3g", &mol).unwrap();
        let n = basis.n_ao;
        // Build a synthetic symmetric density and antisymmetric perturbation
        let mut p_sym = Matrix2D::zeros(n, n);
        let mut p_asym = Matrix2D::zeros(n, n);
        for i in 0..n {
            p_sym.set(i, i, 1.0);
            for j in (i + 1)..n {
                let v = 0.05 / ((i + j + 1) as f64);
                p_sym.set(i, j, v);
                p_sym.set(j, i, v);
                let a = 0.03 * ((i as f64) - (j as f64)) / ((i + j + 2) as f64);
                p_asym.set(i, j, a);
                p_asym.set(j, i, -a);
            }
        }
        let (j_b, k_b) = compute_giao_2e_jk_ao(&basis, &p_sym, None, 1e-12);
        let k_a = compute_k_antisym_ao(&basis, &p_asym, None, 1e-12);

        let mut max_j = 0.0f64;
        let mut max_k = 0.0f64;
        let mut max_ka = 0.0f64;
        for q in 0..3 {
            for i in 0..n {
                for j in 0..n {
                    max_j = max_j.max((j_b[q].get(i, j) + j_b[q].get(j, i)).abs());
                    max_k = max_k.max((k_b[q].get(i, j) + k_b[q].get(j, i)).abs());
                }
            }
        }
        for i in 0..n {
            for j in 0..n {
                max_ka = max_ka.max((k_a.get(i, j) + k_a.get(j, i)).abs());
            }
        }
        assert!(max_j < 1e-11, "GIAO J_b not antisymmetric: {max_j:.3e}");
        assert!(max_k < 1e-11, "GIAO K_b not antisymmetric: {max_k:.3e}");
        assert!(max_ka < 1e-11, "K_asym not antisymmetric: {max_ka:.3e}");
    }

    #[test]
    fn test_giao_2e_jk_gpu_cpu_parity_dp_and_tzvp() {
        let mol = water_mol();
        for &(bname, omega) in &[
            ("6-31G(d,p)", None),
            ("6-31G(d,p)", Some(0.33)),
            ("def2-TZVP", None),
        ] {
            let basis = BasisSet::from_name(bname, &mol).unwrap();
            let n = basis.n_ao;
            let mut p_sym = Matrix2D::zeros(n, n);
            for i in 0..n {
                p_sym.set(i, i, 0.8 / ((i % 5 + 1) as f64));
                for j in (i + 1)..n {
                    let v = 0.04 / ((i + j + 1) as f64);
                    p_sym.set(i, j, v);
                    p_sym.set(j, i, v);
                }
            }
            let (j_cpu, k_cpu, _, _) = compute_giao_2e_jk_ao_with_gpu(&basis, &p_sym, omega, 1e-12, false);
            let (j_gpu, k_gpu, gk, gfb) = compute_giao_2e_jk_ao_with_gpu(&basis, &p_sym, omega, 1e-12, true);
            assert_eq!(gfb, 0, "unexpected GPU fallback on {bname} (omega={omega:?})");
            if calchem_cuda::is_cuda_available() {
                assert!(gk > 0, "expected GPU kernel invocation on {bname}");
            }
            let mut max_j = 0.0f64;
            let mut max_k = 0.0f64;
            for q in 0..3 {
                for idx in 0..n * n {
                    max_j = max_j.max((j_gpu[q].data[idx] - j_cpu[q].data[idx]).abs());
                    max_k = max_k.max((k_gpu[q].data[idx] - k_cpu[q].data[idx]).abs());
                }
            }
            assert!(
                max_j < 1e-8 && max_k < 1e-8,
                "GIAO 2e GPU vs CPU mismatch on {bname} (omega={omega:?}): max_j={max_j:.3e}, max_k={max_k:.3e}"
            );
        }
    }
}
