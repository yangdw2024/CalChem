//! Semi-numerical Chain-of-Spheres Exchange (`COSX` / `RIJCOSX`) engine.
//!
//! Computes exact-exchange-like matrices $K_{\mu\nu}[P]$ via 3D spatial quadrature
//! combined with symmetric Cholesky variational overlap fitting ($R = L_S L_{\tilde{S}}^{-1}$,
//! satisfying $R \tilde{S} R^T = S$) and exact McMurchie-Davidson three-center one-electron
//! Coulomb potentials $A_{\mu\lambda}(\mathbf{r}_g)$, supporting both standard and
//! range-separated (`omega`) exchange across CPU (Rayon) and CUDA GPU backends.

use crate::{boys_batch, boys_batch_16};
use crate::one_electron::compute_overlap;
use crate::primitive::GaussianPair;
use crate::screening::shell_pair_bounds;
use calchem_basis::{BasisSet, Shell};
use calchem_cuda::{CosxGradPairGpu, CosxGradPrimGpu, CosxPrimPairGpu, CosxShellPairGpu, GpuCosxContext, GpuCosxGradTermACtx};
use calchem_tensor::{eigh_sym, gemm_nn_into, gemm_nt_into, Matrix2D};
use rayon::prelude::*;
use std::f64::consts::PI;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

const COSX_BATCH_SIZE: usize = 96;
const COSX_PAIR_SCREEN: f64 = 1e-13;
const COSX_AO_VAL_SCREEN: f64 = 1e-16;
const COSX_CHOLESKY_MIN_DIAG: f64 = 1e-14;
#[path = "cosx_hess.rs"]
pub mod cosx_hess;

/// A single COSX spatial quadrature point passed into [`CosxEngine::new`].
#[derive(Debug, Clone, Copy)]
pub struct CosxGridPoint {
    pub coords: [f64; 3],
    pub weight: f64,
    pub raw_weight: f64,
    pub host_atom: usize,
}

#[derive(Clone)]
struct CosxAoShell {
    #[allow(dead_code)]
    atom_index: usize,
    center: [f64; 3],
    ao_offset: usize,
    r2_cutoff: f64,
    r_cutoff: f64,
    prims: Vec<(f64, f64)>, // (exponent, coeff * lead_norm)
    comps: &'static [[u8; 3]],
    comp_scales: Vec<f64>,
}

impl CosxAoShell {
    fn from_shell(sh: &Shell) -> Self {
        let comps = sh.components();
        let l = sh.shell_type.angular_momentum() as f64;
        let alpha_min = sh
            .primitives
            .iter()
            .map(|p| p.exponent)
            .fold(f64::INFINITY, f64::min)
            .max(1e-12);
        let r2_cutoff = (36.0 + 4.0 * l) / alpha_min;
        let r_cutoff = r2_cutoff.sqrt();
        let prims = sh
            .primitives
            .iter()
            .map(|p| (p.exponent, p.coeff * p.norm))
            .collect();
        let lead_norm = sh.primitives.first().map(|p| p.norm).unwrap_or(1.0);
        let comp_scales = comps
            .iter()
            .map(|&c| {
                if sh.primitives.is_empty() || lead_norm == 0.0 {
                    1.0
                } else {
                    sh.primitive_norm_for(0, c) / lead_norm
                }
            })
            .collect();
        Self {
            atom_index: sh.atom_index,
            center: sh.center,
            ao_offset: sh.ao_offset,
            r2_cutoff,
            r_cutoff,
            prims,
            comps,
            comp_scales,
        }
    }

    #[inline]
    fn n_functions(&self) -> usize {
        self.comps.len()
    }
}

#[inline]
fn part1by2_u32(mut x: u32) -> u32 {
    x &= 0x0000_03ff;
    x = (x | (x << 16)) & 0x0300_00ff;
    x = (x | (x << 8)) & 0x0300_f00f;
    x = (x | (x << 4)) & 0x030c_30c3;
    x = (x | (x << 2)) & 0x0924_9249;
    x
}

#[inline]
fn morton_key_3d(coords: [f64; 3], min_c: [f64; 3], inv_span: [f64; 3]) -> u32 {
    let ix = ((coords[0] - min_c[0]) * inv_span[0]).clamp(0.0, 1023.0) as u32;
    let iy = ((coords[1] - min_c[1]) * inv_span[1]).clamp(0.0, 1023.0) as u32;
    let iz = ((coords[2] - min_c[2]) * inv_span[2]).clamp(0.0, 1023.0) as u32;
    part1by2_u32(ix) | (part1by2_u32(iy) << 1) | (part1by2_u32(iz) << 2)
}

#[inline]
fn eval_shell_at_point(sh: &CosxAoShell, r: [f64; 3], out: &mut [f64]) {
    let dx = r[0] - sh.center[0];
    let dy = r[1] - sh.center[1];
    let dz = r[2] - sh.center[2];
    let r2 = dx * dx + dy * dy + dz * dz;
    let nf = sh.n_functions();
    if r2 > sh.r2_cutoff {
        out[..nf].fill(0.0);
        return;
    }
    let mut r0 = 0.0f64;
    for &(alpha, wn) in &sh.prims {
        r0 += wn * (-alpha * r2).exp();
    }
    if r0.abs() < 1e-18 {
        out[..nf].fill(0.0);
        return;
    }
    for (ic, &c) in sh.comps.iter().enumerate() {
        let px = dx.powi(c[0] as i32);
        let py = dy.powi(c[1] as i32);
        let pz = dz.powi(c[2] as i32);
        let v = sh.comp_scales[ic] * px * py * pz * r0;
        out[ic] = if v.abs() > COSX_AO_VAL_SCREEN { v } else { 0.0 };
    }
}

#[inline]
fn eval_shell_grad_at_point(sh: &CosxAoShell, r: [f64; 3], out: &mut [[f64; 3]]) {
    let dx = r[0] - sh.center[0];
    let dy = r[1] - sh.center[1];
    let dz = r[2] - sh.center[2];
    let r2 = dx * dx + dy * dy + dz * dz;
    let nf = sh.n_functions();
    if r2 > sh.r2_cutoff {
        out[..nf].fill([0.0; 3]);
        return;
    }
    let mut r0 = 0.0f64;
    let mut r1 = 0.0f64;
    for &(alpha, wn) in &sh.prims {
        let e = wn * (-alpha * r2).exp();
        r0 += e;
        r1 += -2.0 * alpha * e;
    }
    if r0.abs() < 1e-18 && r1.abs() < 1e-18 {
        out[..nf].fill([0.0; 3]);
        return;
    }
    for (ic, &c) in sh.comps.iter().enumerate() {
        let s = sh.comp_scales[ic];
        let lx = c[0] as i32;
        let ly = c[1] as i32;
        let lz = c[2] as i32;
        let px = dx.powi(lx);
        let py = dy.powi(ly);
        let pz = dz.powi(lz);
        let dpx = if lx > 0 { (lx as f64) * dx.powi(lx - 1) } else { 0.0 };
        let dpy = if ly > 0 { (ly as f64) * dy.powi(ly - 1) } else { 0.0 };
        let dpz = if lz > 0 { (lz as f64) * dz.powi(lz - 1) } else { 0.0 };
        out[ic][0] = s * (dpx * r0 + px * dx * r1) * py * pz;
        out[ic][1] = s * px * (dpy * r0 + py * dy * r1) * pz;
        out[ic][2] = s * px * py * (dpz * r0 + pz * dz * r1);
    }
}

/// Degree-first canonical index of `(t, u, v)` for total Hermite degree `d = t + u + v`.
#[inline(always)]
pub const fn hermite_tuv_idx(t: usize, u: usize, v: usize) -> usize {
    let s = u + v;
    let d = t + s;
    (d * (d + 1) * (d + 2)) / 6 + (s * (s + 1)) / 2 + v
}

/// Number of 3D Hermite coefficients of total degree `<= l`.
#[inline(always)]
pub const fn n_hermite_terms(l: usize) -> usize {
    ((l + 1) * (l + 2) * (l + 3)) / 6
}

/// Builds 1D McMurchie-Davidson expansion coefficients $E_t^{i, j}$ for $0 \le i \le l_a$,
/// $0 \le j \le l_b$, $0 \le t \le i + j$, returning `e[(i * (lb + 1) + j) * (max_t + 1) + t]`.
pub fn hermite_1d_table(la: usize, lb: usize, pa: f64, pb: f64, gamma: f64) -> Vec<f64> {
    let max_t = la + lb;
    let stride_t = max_t + 1;
    let stride_j = lb + 1;
    let mut e = vec![0.0f64; (la + 1) * stride_j * stride_t];
    let inv_2g = 0.5 / gamma;

    e[0] = 1.0;
    for i in 0..la {
        let src_base = i * stride_j * stride_t;
        let dst_base = (i + 1) * stride_j * stride_t;
        for t in 0..=i + 1 {
            let mut val = pa * e[src_base + t];
            if t >= 1 {
                val += inv_2g * e[src_base + (t - 1)];
            }
            if t < i {
                val += ((t + 1) as f64) * e[src_base + (t + 1)];
            }
            e[dst_base + t] = val;
        }
    }

    for i in 0..=la {
        for j in 0..lb {
            let src_base = (i * stride_j + j) * stride_t;
            let dst_base = (i * stride_j + (j + 1)) * stride_t;
            for t in 0..=(i + j + 1) {
                let mut val = pb * e[src_base + t];
                if t >= 1 {
                    val += inv_2g * e[src_base + (t - 1)];
                }
                if t < i + j {
                    val += ((t + 1) as f64) * e[src_base + (t + 1)];
                }
                e[dst_base + t] = val;
            }
        }
    }
    e
}

/// Evaluates all 3D Hermite Coulomb integrals $R_{t, u, v}^{(0)}(\gamma, \mathbf{PC})$ for
/// $t + u + v \le l_{\text{sum}}$ into `r[0..n_hermite_terms(l_sum)]` without heap allocation.
#[inline]
pub fn eval_md_r0(
    l_sum: usize,
    gamma: f64,
    prefac: f64,
    pc: [f64; 3],
    omega: Option<f64>,
    r: &mut [f64],
) {
    let pc2 = pc[0] * pc[0] + pc[1] * pc[1] + pc[2] * pc[2];
    let mut boys = [0.0f64; 16];
    let (theta, g_eff) = match omega {
        Some(w) if w.abs() > 1e-12 => {
            let th = w / (w * w + gamma).sqrt();
            (th, gamma * th * th)
        }
        _ => (1.0, gamma),
    };
    boys_batch(l_sum, g_eff * pc2, &mut boys[..=l_sum]);

    let scale = -2.0 * g_eff;
    let mut pwr = prefac * theta;
    let mut r_base = [0.0f64; 16];
    for m in 0..=l_sum {
        r_base[m] = pwr * boys[m];
        pwr *= scale;
    }
    r[0] = r_base[l_sum];
    let (pcx, pcy, pcz) = (pc[0], pc[1], pc[2]);

    for step in 1..=l_sum {
        let m = l_sum - step;
        for d in (1..=step).rev() {
            let d_off = (d * (d + 1) * (d + 2)) / 6;
            for s in 0..=d {
                let t = d - s;
                let s_off = d_off + (s * (s + 1)) / 2;
                for v in 0..=s {
                    let u = s - v;
                    let val = if t > 0 {
                        let mut acc = pcx * r[hermite_tuv_idx(t - 1, u, v)];
                        if t > 1 {
                            acc += ((t - 1) as f64) * r[hermite_tuv_idx(t - 2, u, v)];
                        }
                        acc
                    } else if u > 0 {
                        let mut acc = pcy * r[hermite_tuv_idx(0, u - 1, v)];
                        if u > 1 {
                            acc += ((u - 1) as f64) * r[hermite_tuv_idx(0, u - 2, v)];
                        }
                        acc
                    } else {
                        let mut acc = pcz * r[hermite_tuv_idx(0, 0, v - 1)];
                        if v > 1 {
                            acc += ((v - 1) as f64) * r[hermite_tuv_idx(0, 0, v - 2)];
                        }
                        acc
                    };
                    r[s_off + v] = val;
                }
            }
        }
        r[0] = r_base[m];
    }
}

/// Computes exact unconditional multipole bound factor `0.5 * C_{tuv}` such that
/// `|R_{tuv}(P - r)| <= prefac / sqrt(gamma) * M_{tuv} / r^{t+u+v+1}`
/// for all `r > 0`, all `gamma > 0`, and all `omega` (`None` or `Some`).
fn hermite_r_bound_factor(t: usize, u: usize, v: usize) -> f64 {
    fn fact(n: usize) -> f64 {
        (1..=n).fold(1.0_f64, |acc, k| acc * k as f64)
    }
    fn gamma_half_plus(m: usize) -> f64 {
        let mut val = PI.sqrt();
        for k in 0..m {
            val *= k as f64 + 0.5;
        }
        val
    }
    let ft = fact(t);
    let fu = fact(u);
    let fv = fact(v);
    let mut sum = 0.0_f64;
    for bx in 0..=t / 2 {
        let ax = t - 2 * bx;
        let cx = ft / (fact(bx) * fact(ax));
        for by in 0..=u / 2 {
            let ay = u - 2 * by;
            let cy = fu / (fact(by) * fact(ay));
            for bz in 0..=v / 2 {
                let az = v - 2 * bz;
                let cz = fv / (fact(bz) * fact(az));
                let a_tot = ax + ay + az;
                let m = a_tot + bx + by + bz;
                let pow2 = (1u64 << a_tot) as f64;
                sum += cx * cy * cz * pow2 * gamma_half_plus(m);
            }
        }
    }
    0.5 * sum
}

/// Evaluates all 3D Hermite Coulomb terms `R[0..n_herm][0..16]` simultaneously across 16 points
/// from `dx, dy, dz` and pre-combined `r_base[0..=l_sum][0..16]` (`std_w * R_base_std + lr_w * R_base_lr`).
#[inline(always)]
fn md_downward_16_const<const L: usize>(
    dx: &[f64; 16],
    dy: &[f64; 16],
    dz: &[f64; 16],
    r_base: &[[f64; 16]],
    r: &mut [[f64; 16]],
) {
    r[0] = r_base[L];
    let mut step = 1usize;
    while step <= L {
        let m = L - step;
        let mut d = step;
        while d >= 1 {
            let d_off = (d * (d + 1) * (d + 2)) / 6;
            let mut s = 0usize;
            while s <= d {
                let t = d - s;
                let s_off = d_off + (s * (s + 1)) / 2;
                let mut v = 0usize;
                while v <= s {
                    let u = s - v;
                    let dst_idx = s_off + v;
                    if t > 0 {
                        let i1 = hermite_tuv_idx(t - 1, u, v);
                        if t > 1 {
                            let i2 = hermite_tuv_idx(t - 2, u, v);
                            let tf = (t - 1) as f64;
                            for c in 0..16 {
                                r[dst_idx][c] = dx[c] * r[i1][c] + tf * r[i2][c];
                            }
                        } else {
                            for c in 0..16 {
                                r[dst_idx][c] = dx[c] * r[i1][c];
                            }
                        }
                    } else if u > 0 {
                        let i1 = hermite_tuv_idx(0, u - 1, v);
                        if u > 1 {
                            let i2 = hermite_tuv_idx(0, u - 2, v);
                            let uf = (u - 1) as f64;
                            for c in 0..16 {
                                r[dst_idx][c] = dy[c] * r[i1][c] + uf * r[i2][c];
                            }
                        } else {
                            for c in 0..16 {
                                r[dst_idx][c] = dy[c] * r[i1][c];
                            }
                        }
                    } else {
                        let i1 = hermite_tuv_idx(0, 0, v - 1);
                        if v > 1 {
                            let i2 = hermite_tuv_idx(0, 0, v - 2);
                            let vf = (v - 1) as f64;
                            for c in 0..16 {
                                r[dst_idx][c] = dz[c] * r[i1][c] + vf * r[i2][c];
                            }
                        } else {
                            for c in 0..16 {
                                r[dst_idx][c] = dz[c] * r[i1][c];
                            }
                        }
                    }
                    v += 1;
                }
                s += 1;
            }
            d -= 1;
        }
        r[0] = r_base[m];
        step += 1;
    }
}

#[inline(always)]
pub(super) fn md_downward_16(
    l_sum: usize,
    dx: &[f64; 16],
    dy: &[f64; 16],
    dz: &[f64; 16],
    r_base: &[[f64; 16]],
    r: &mut [[f64; 16]],
) {
    match l_sum {
        0 => {
            r[0] = r_base[0];
        }
        1 => {
            let rb1 = &r_base[1];
            for c in 0..16 {
                r[0][c] = r_base[0][c];
                r[1][c] = dx[c] * rb1[c];
                r[2][c] = dy[c] * rb1[c];
                r[3][c] = dz[c] * rb1[c];
            }
        }
        2 => {
            let rb0 = &r_base[0];
            let rb1 = &r_base[1];
            let rb2 = &r_base[2];
            for c in 0..16 {
                let x = dx[c];
                let y = dy[c];
                let z = dz[c];
                let s0 = rb0[c];
                let s1 = rb1[c];
                let s2 = rb2[c];
                let r100 = x * s2;
                let r010 = y * s2;
                let r001 = z * s2;
                r[4][c] = x * r100 + s1;
                r[5][c] = x * r010;
                r[6][c] = x * r001;
                r[7][c] = y * r010 + s1;
                r[8][c] = y * r001;
                r[9][c] = z * r001 + s1;
                r[1][c] = x * s1;
                r[2][c] = y * s1;
                r[3][c] = z * s1;
                r[0][c] = s0;
            }
        }
        3 => {
            let rb0 = &r_base[0];
            let rb1 = &r_base[1];
            let rb2 = &r_base[2];
            let rb3 = &r_base[3];
            for c in 0..16 {
                let x = dx[c];
                let y = dy[c];
                let z = dz[c];
                let s0 = rb0[c];
                let s1 = rb1[c];
                let s2 = rb2[c];
                let s3 = rb3[c];
                let t100 = x * s3;
                let t010 = y * s3;
                let t001 = z * s3;
                let u200 = x * t100 + s2;
                let u110 = x * t010;
                let u101 = x * t001;
                let u020 = y * t010 + s2;
                let u011 = y * t001;
                let u002 = z * t001 + s2;
                let u100 = x * s2;
                let u010 = y * s2;
                let u001 = z * s2;
                r[10][c] = x * u200 + 2.0 * u100;
                r[11][c] = x * u110 + u010;
                r[12][c] = x * u101 + u001;
                r[13][c] = x * u020;
                r[14][c] = x * u011;
                r[15][c] = x * u002;
                r[16][c] = y * u020 + 2.0 * u010;
                r[17][c] = y * u011 + u001;
                r[18][c] = y * u002;
                r[19][c] = z * u002 + 2.0 * u001;
                r[4][c] = x * u100 + s1;
                r[5][c] = x * u010;
                r[6][c] = x * u001;
                r[7][c] = y * u010 + s1;
                r[8][c] = y * u001;
                r[9][c] = z * u001 + s1;
                r[1][c] = x * s1;
                r[2][c] = y * s1;
                r[3][c] = z * s1;
                r[0][c] = s0;
            }
        }
        4 => {
            let rb0 = &r_base[0];
            let rb1 = &r_base[1];
            let rb2 = &r_base[2];
            let rb3 = &r_base[3];
            let rb4 = &r_base[4];
            for c in 0..16 {
                let x = dx[c];
                let y = dy[c];
                let z = dz[c];
                let s0 = rb0[c];
                let s1 = rb1[c];
                let s2 = rb2[c];
                let s3 = rb3[c];
                let s4 = rb4[c];
                // step 1: d=1 from s4
                let a100 = x * s4;
                let a010 = y * s4;
                let a001 = z * s4;
                // step 2: d=2,1 from s3
                let b200 = x * a100 + s3;
                let b110 = x * a010;
                let b101 = x * a001;
                let b020 = y * a010 + s3;
                let b011 = y * a001;
                let b002 = z * a001 + s3;
                let b100 = x * s3;
                let b010 = y * s3;
                let b001 = z * s3;
                // step 3: d=3,2,1 from s2
                let c300 = x * b200 + 2.0 * b100;
                let c210 = x * b110 + b010;
                let c201 = x * b101 + b001;
                let c120 = x * b020;
                let c111 = x * b011;
                let c102 = x * b002;
                let c030 = y * b020 + 2.0 * b010;
                let c021 = y * b011 + b001;
                let c012 = y * b002;
                let c003 = z * b002 + 2.0 * b001;
                let c200 = x * b100 + s2;
                let c110 = x * b010;
                let c101 = x * b001;
                let c020 = y * b010 + s2;
                let c011 = y * b001;
                let c002 = z * b001 + s2;
                let c100 = x * s2;
                let c010 = y * s2;
                let c001 = z * s2;
                // step 4: d=4,3,2,1,0
                r[20][c] = x * c300 + 3.0 * c200;
                r[21][c] = x * c210 + 2.0 * c110;
                r[22][c] = x * c201 + 2.0 * c101;
                r[23][c] = x * c120 + c020;
                r[24][c] = x * c111 + c011;
                r[25][c] = x * c102 + c002;
                r[26][c] = x * c030;
                r[27][c] = x * c021;
                r[28][c] = x * c012;
                r[29][c] = x * c003;
                r[30][c] = y * c030 + 3.0 * c020;
                r[31][c] = y * c021 + 2.0 * c011;
                r[32][c] = y * c012 + c002;
                r[33][c] = y * c003;
                r[34][c] = z * c003 + 3.0 * c002;
                r[10][c] = x * c200 + 2.0 * c100;
                r[11][c] = x * c110 + c010;
                r[12][c] = x * c101 + c001;
                r[13][c] = x * c020;
                r[14][c] = x * c011;
                r[15][c] = x * c002;
                r[16][c] = y * c020 + 2.0 * c010;
                r[17][c] = y * c011 + c001;
                r[18][c] = y * c002;
                r[19][c] = z * c002 + 2.0 * c001;
                r[4][c] = x * c100 + s1;
                r[5][c] = x * c010;
                r[6][c] = x * c001;
                r[7][c] = y * c010 + s1;
                r[8][c] = y * c001;
                r[9][c] = z * c001 + s1;
                r[1][c] = x * s1;
                r[2][c] = y * s1;
                r[3][c] = z * s1;
                r[0][c] = s0;
            }
        }
        5 => md_downward_16_const::<5>(dx, dy, dz, r_base, r),
        6 => md_downward_16_const::<6>(dx, dy, dz, r_base, r),
        _ => {
            r[0] = r_base[l_sum];
            for step in 1..=l_sum {
                let m = l_sum - step;
                for d in (1..=step).rev() {
                    let d_off = (d * (d + 1) * (d + 2)) / 6;
                    for s in 0..=d {
                        let t = d - s;
                        let s_off = d_off + (s * (s + 1)) / 2;
                        for v in 0..=s {
                            let u = s - v;
                            let dst_idx = s_off + v;
                            if t > 0 {
                                let i1 = hermite_tuv_idx(t - 1, u, v);
                                if t > 1 {
                                    let i2 = hermite_tuv_idx(t - 2, u, v);
                                    let tf = (t - 1) as f64;
                                    for c in 0..16 {
                                        r[dst_idx][c] = dx[c] * r[i1][c] + tf * r[i2][c];
                                    }
                                } else {
                                    for c in 0..16 {
                                        r[dst_idx][c] = dx[c] * r[i1][c];
                                    }
                                }
                            } else if u > 0 {
                                let i1 = hermite_tuv_idx(0, u - 1, v);
                                if u > 1 {
                                    let i2 = hermite_tuv_idx(0, u - 2, v);
                                    let uf = (u - 1) as f64;
                                    for c in 0..16 {
                                        r[dst_idx][c] = dy[c] * r[i1][c] + uf * r[i2][c];
                                    }
                                } else {
                                    for c in 0..16 {
                                        r[dst_idx][c] = dy[c] * r[i1][c];
                                    }
                                }
                            } else {
                                let i1 = hermite_tuv_idx(0, 0, v - 1);
                                if v > 1 {
                                    let i2 = hermite_tuv_idx(0, 0, v - 2);
                                    let vf = (v - 1) as f64;
                                    for c in 0..16 {
                                        r[dst_idx][c] = dz[c] * r[i1][c] + vf * r[i2][c];
                                    }
                                } else {
                                    for c in 0..16 {
                                        r[dst_idx][c] = dz[c] * r[i1][c];
                                    }
                                }
                            }
                        }
                    }
                }
                r[0] = r_base[m];
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[inline]
pub(super) unsafe fn inv_sqrt_16_avx512(d2: &[f64; 16], inv_r: &mut [f64; 16]) {
    use std::arch::x86_64::*;
    let half = _mm512_set1_pd(0.5);
    let three = _mm512_set1_pd(3.0);
    let x0 = _mm512_loadu_pd(d2.as_ptr());
    let x1 = _mm512_loadu_pd(d2.as_ptr().add(8));
    let mut y0 = _mm512_rsqrt14_pd(x0);
    let mut y1 = _mm512_rsqrt14_pd(x1);
    // Two Newton-Raphson iterations lift 14-bit rsqrt14 to full ~56-bit IEEE f64 precision.
    let yy0 = _mm512_mul_pd(y0, y0);
    let yy1 = _mm512_mul_pd(y1, y1);
    y0 = _mm512_mul_pd(_mm512_mul_pd(half, y0), _mm512_fnmadd_pd(x0, yy0, three));
    y1 = _mm512_mul_pd(_mm512_mul_pd(half, y1), _mm512_fnmadd_pd(x1, yy1, three));
    let yy0b = _mm512_mul_pd(y0, y0);
    let yy1b = _mm512_mul_pd(y1, y1);
    y0 = _mm512_mul_pd(_mm512_mul_pd(half, y0), _mm512_fnmadd_pd(x0, yy0b, three));
    y1 = _mm512_mul_pd(_mm512_mul_pd(half, y1), _mm512_fnmadd_pd(x1, yy1b, three));
    _mm512_storeu_pd(inv_r.as_mut_ptr(), y0);
    _mm512_storeu_pd(inv_r.as_mut_ptr().add(8), y1);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_ss_block16_avx512(
    prim_slice: &[CosxPrimPair],
    h_coeff: &[f64],
    pts: &[[f64; 3]; 16],
    has_std: bool,
    std_weight: f64,
    lr_omega: Option<f64>,
    lr_weight: f64,
    pt_cutoff_sq: f64,
    boys_tbl: &[[f64; 24]],
    vals: &mut [f64; 16],
) {
    const SQRT_PI_HALF: f64 = 0.88622692545275801365_f64;
    let mut boys_soa = [[0.0f64; 16]; 1];
    let mut ts = [0.0f64; 16];
    let mut pc2 = [0.0f64; 16];
    let mut inv_r = [0.0f64; 16];
    *vals = [0.0f64; 16];
    for pr in prim_slice {
        let w_h = pr.prefac * h_coeff[pr.h_offset];
        let mut min_pc2 = f64::INFINITY;
        for c in 0..16 {
            let dx = pr.p[0] - pts[c][0];
            let dy = pr.p[1] - pts[c][1];
            let dz = pr.p[2] - pts[c][2];
            let d2 = dx * dx + dy * dy + dz * dz;
            pc2[c] = d2;
            if d2 < min_pc2 {
                min_pc2 = d2;
            }
        }
        if min_pc2 >= 1.0 && pr.q_sum * pr.q_sum < pt_cutoff_sq * min_pc2 {
            continue;
        }
        if has_std {
            if pr.gamma * min_pc2 > 42.0 {
                unsafe { inv_sqrt_16_avx512(&pc2, &mut inv_r) };
                let sc = std_weight * w_h * SQRT_PI_HALF / pr.gamma.sqrt();
                for c in 0..16 {
                    vals[c] += sc * inv_r[c];
                }
            } else {
                for c in 0..16 {
                    ts[c] = pr.gamma * pc2[c];
                }
                unsafe { crate::boys::boys_batch_16_avx512(0, &ts, boys_tbl, &mut boys_soa) };
                let sc = std_weight * w_h;
                for c in 0..16 {
                    vals[c] += sc * boys_soa[0][c];
                }
            }
        }
        if let Some(w) = lr_omega {
            let th = w / (w * w + pr.gamma).sqrt();
            let g_lr = pr.gamma * th * th;
            if g_lr * min_pc2 > 42.0 {
                unsafe { inv_sqrt_16_avx512(&pc2, &mut inv_r) };
                let sc = lr_weight * w_h * th * SQRT_PI_HALF / g_lr.sqrt();
                for c in 0..16 {
                    vals[c] += sc * inv_r[c];
                }
            } else {
                for c in 0..16 {
                    ts[c] = g_lr * pc2[c];
                }
                unsafe { crate::boys::boys_batch_16_avx512(0, &ts, boys_tbl, &mut boys_soa) };
                let sc = lr_weight * w_h * th;
                for c in 0..16 {
                    vals[c] += sc * boys_soa[0][c];
                }
            }
        }
    }
}

#[inline(always)]
fn accum_h_soa_16_sparse(
    nab: usize,
    nz_offs: &[u32],
    nz_idx: &[u8],
    nz_val: &[f64],
    r_soa: &[[f64; 16]],
    a_soa: &mut [[f64; 16]],
) {
    for ab in 0..nab {
        let s = unsafe { *nz_offs.get_unchecked(ab) as usize };
        let e = unsafe { *nz_offs.get_unchecked(ab + 1) as usize };
        if s == e {
            continue;
        }
        let mut acc = a_soa[ab];
        for k in s..e {
            let h = unsafe { *nz_idx.get_unchecked(k) as usize };
            let w = unsafe { *nz_val.get_unchecked(k) };
            let r_row = unsafe { r_soa.get_unchecked(h) };
            for c in 0..16 {
                acc[c] += w * r_row[c];
            }
        }
        a_soa[ab] = acc;
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn eval_md_and_accum_a_block16_const<const L: usize, const NH: usize, F, I>(
    nab: usize,
    prim_slice: &[CosxPrimPair],
    h_nz_offs: &[u32],
    h_nz_idx: &[u8],
    h_nz_val: &[f64],
    pts: &[[f64; 3]; 16],
    std_weight: f64,
    lr_weight: f64,
    omega: Option<f64>,
    pt_cutoff_sq: f64,
    a_soa: &mut [[f64; 16]],
    mut boys_fn: F,
    mut inv_sqrt_fn: I,
) where
    F: FnMut(usize, &[f64; 16], &mut [[f64; 16]]),
    I: FnMut(&[f64; 16], &mut [f64; 16]),
{
    const SQRT_PI_HALF: f64 = 0.88622692545275801365_f64;
    a_soa[..nab].fill([0.0; 16]);
    let mut r_soa = [[0.0f64; 16]; NH];
    let mut boys_soa = [[0.0f64; 16]; 8];
    let mut r_base_comb = [[0.0f64; 16]; 8];
    let mut dx = [0.0f64; 16];
    let mut dy = [0.0f64; 16];
    let mut dz = [0.0f64; 16];
    let mut pc2 = [0.0f64; 16];
    let mut ts = [0.0f64; 16];
    let mut inv_r = [0.0f64; 16];
    let mut inv_r2 = [0.0f64; 16];

    let has_std = std_weight != 0.0;
    let lr_w_opt = if lr_weight != 0.0 {
        omega.filter(|w| w.abs() > 1e-12)
    } else {
        None
    };

    // One-center pairs sorted by ascending gamma share a fixed center P: collapse all
    // far-field asymptotic primitives (`gamma * min_pc2 > 42`) into a single suffix contraction.
    let one_center_fast = has_std
        && lr_w_opt.is_none()
        && !prim_slice.is_empty()
        && prim_slice[0].far_nz_row_start != u32::MAX;
    let mut min_pc2_fixed = f64::INFINITY;
    if one_center_fast {
        let p = prim_slice[0].p;
        for c in 0..16 {
            let x = p[0] - pts[c][0];
            let y = p[1] - pts[c][1];
            let z = p[2] - pts[c][2];
            dx[c] = x;
            dy[c] = y;
            dz[c] = z;
            let d2 = x * x + y * y + z * z;
            pc2[c] = d2;
            if d2 < min_pc2_fixed {
                min_pc2_fixed = d2;
            }
        }
    }

    for pr in prim_slice {
        if one_center_fast && pr.gamma * min_pc2_fixed > 42.0 {
            inv_sqrt_fn(&pc2, &mut inv_r);
            for c in 0..16 {
                let ir = inv_r[c];
                inv_r2[c] = ir * ir;
                r_base_comb[0][c] = std_weight * ir;
            }
            for m in 1..=L {
                let factor = -((2 * m - 1) as f64);
                for c in 0..16 {
                    r_base_comb[m][c] = factor * inv_r2[c] * r_base_comb[m - 1][c];
                }
            }
            if L <= 4 {
                md_downward_16(L, &dx, &dy, &dz, &r_base_comb[..=L], &mut r_soa);
            } else {
                md_downward_16_const::<L>(&dx, &dy, &dz, &r_base_comb[..=L], &mut r_soa);
            }
            let fstart = pr.far_nz_row_start as usize;
            accum_h_soa_16_sparse(nab, &h_nz_offs[fstart..], h_nz_idx, h_nz_val, &r_soa, a_soa);
            return;
        }

        let min_pc2 = if one_center_fast {
            min_pc2_fixed
        } else {
            let mut m2 = f64::INFINITY;
            for c in 0..16 {
                let x = pr.p[0] - pts[c][0];
                let y = pr.p[1] - pts[c][1];
                let z = pr.p[2] - pts[c][2];
                dx[c] = x;
                dy[c] = y;
                dz[c] = z;
                let d2 = x * x + y * y + z * z;
                pc2[c] = d2;
                if d2 < m2 {
                    m2 = d2;
                }
            }
            m2
        };
        if min_pc2 >= 1.0 && pr.q_sum * pr.q_sum < pt_cutoff_sq * min_pc2 {
            continue;
        }
        if has_std {
            let g = pr.gamma;
            if g * min_pc2 > 42.0 {
                inv_sqrt_fn(&pc2, &mut inv_r);
                let c0 = std_weight * pr.prefac * SQRT_PI_HALF / g.sqrt();
                for c in 0..16 {
                    let ir = inv_r[c];
                    inv_r2[c] = ir * ir;
                    r_base_comb[0][c] = c0 * ir;
                }
                for m in 1..=L {
                    let factor = -((2 * m - 1) as f64);
                    for c in 0..16 {
                        r_base_comb[m][c] = factor * inv_r2[c] * r_base_comb[m - 1][c];
                    }
                }
            } else {
                for c in 0..16 {
                    ts[c] = g * pc2[c];
                }
                boys_fn(L, &ts, &mut boys_soa[..=L]);
                let scale = -2.0 * g;
                let mut pwr = std_weight * pr.prefac;
                for m in 0..=L {
                    for c in 0..16 {
                        r_base_comb[m][c] = pwr * boys_soa[m][c];
                    }
                    pwr *= scale;
                }
            }
        }
        if let Some(w) = lr_w_opt {
            let th = w / (w * w + pr.gamma).sqrt();
            let g_lr = pr.gamma * th * th;
            for c in 0..16 {
                ts[c] = g_lr * pc2[c];
            }
            boys_fn(L, &ts, &mut boys_soa[..=L]);
            let scale = -2.0 * g_lr;
            let mut pwr = lr_weight * pr.prefac * th;
            if has_std {
                for m in 0..=L {
                    for c in 0..16 {
                        r_base_comb[m][c] += pwr * boys_soa[m][c];
                    }
                    pwr *= scale;
                }
            } else {
                for m in 0..=L {
                    for c in 0..16 {
                        r_base_comb[m][c] = pwr * boys_soa[m][c];
                    }
                    pwr *= scale;
                }
            }
        }

        if L <= 4 {
            md_downward_16(L, &dx, &dy, &dz, &r_base_comb[..=L], &mut r_soa);
        } else {
            md_downward_16_const::<L>(&dx, &dy, &dz, &r_base_comb[..=L], &mut r_soa);
        }

        let nz_start = pr.nz_row_start as usize;
        accum_h_soa_16_sparse(nab, &h_nz_offs[nz_start..], h_nz_idx, h_nz_val, &r_soa, a_soa);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn eval_md_and_accum_a_block16_impl<F, I>(
    l_sum: usize,
    nab: usize,
    _n_herm: usize,
    prim_slice: &[CosxPrimPair],
    h_nz_offs: &[u32],
    h_nz_idx: &[u8],
    h_nz_val: &[f64],
    pts: &[[f64; 3]; 16],
    std_weight: f64,
    lr_weight: f64,
    omega: Option<f64>,
    pt_cutoff_sq: f64,
    a_soa: &mut [[f64; 16]],
    boys_fn: F,
    inv_sqrt_fn: I,
) where
    F: FnMut(usize, &[f64; 16], &mut [[f64; 16]]),
    I: FnMut(&[f64; 16], &mut [f64; 16]),
{
    match l_sum {
        1 => eval_md_and_accum_a_block16_const::<1, 4, _, _>(nab, prim_slice, h_nz_offs, h_nz_idx, h_nz_val, pts, std_weight, lr_weight, omega, pt_cutoff_sq, a_soa, boys_fn, inv_sqrt_fn),
        2 => eval_md_and_accum_a_block16_const::<2, 10, _, _>(nab, prim_slice, h_nz_offs, h_nz_idx, h_nz_val, pts, std_weight, lr_weight, omega, pt_cutoff_sq, a_soa, boys_fn, inv_sqrt_fn),
        3 => eval_md_and_accum_a_block16_const::<3, 20, _, _>(nab, prim_slice, h_nz_offs, h_nz_idx, h_nz_val, pts, std_weight, lr_weight, omega, pt_cutoff_sq, a_soa, boys_fn, inv_sqrt_fn),
        4 => eval_md_and_accum_a_block16_const::<4, 35, _, _>(nab, prim_slice, h_nz_offs, h_nz_idx, h_nz_val, pts, std_weight, lr_weight, omega, pt_cutoff_sq, a_soa, boys_fn, inv_sqrt_fn),
        5 => eval_md_and_accum_a_block16_const::<5, 56, _, _>(nab, prim_slice, h_nz_offs, h_nz_idx, h_nz_val, pts, std_weight, lr_weight, omega, pt_cutoff_sq, a_soa, boys_fn, inv_sqrt_fn),
        6 => eval_md_and_accum_a_block16_const::<6, 84, _, _>(nab, prim_slice, h_nz_offs, h_nz_idx, h_nz_val, pts, std_weight, lr_weight, omega, pt_cutoff_sq, a_soa, boys_fn, inv_sqrt_fn),
        _ => eval_md_and_accum_a_block16_const::<0, 1, _, _>(nab, prim_slice, h_nz_offs, h_nz_idx, h_nz_val, pts, std_weight, lr_weight, omega, pt_cutoff_sq, a_soa, boys_fn, inv_sqrt_fn),
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn eval_md_and_accum_a_block16_core(
    l_sum: usize,
    nab: usize,
    n_herm: usize,
    prim_slice: &[CosxPrimPair],
    h_nz_offs: &[u32],
    h_nz_idx: &[u8],
    h_nz_val: &[f64],
    pts: &[[f64; 3]; 16],
    std_weight: f64,
    lr_weight: f64,
    omega: Option<f64>,
    pt_cutoff_sq: f64,
    a_soa: &mut [[f64; 16]],
) {
    eval_md_and_accum_a_block16_impl(
        l_sum,
        nab,
        n_herm,
        prim_slice,
        h_nz_offs,
        h_nz_idx,
        h_nz_val,
        pts,
        std_weight,
        lr_weight,
        omega,
        pt_cutoff_sq,
        a_soa,
        |m, ts, out| boys_batch_16(m, ts, out),
        |pc2, inv| {
            for c in 0..16 {
                inv[c] = 1.0 / pc2[c].sqrt();
            }
        },
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_md_and_accum_a_block16_avx512(
    l_sum: usize,
    nab: usize,
    n_herm: usize,
    prim_slice: &[CosxPrimPair],
    h_nz_offs: &[u32],
    h_nz_idx: &[u8],
    h_nz_val: &[f64],
    pts: &[[f64; 3]; 16],
    std_weight: f64,
    lr_weight: f64,
    omega: Option<f64>,
    pt_cutoff_sq: f64,
    boys_tbl: &[[f64; 24]],
    a_soa: &mut [[f64; 16]],
) {
    eval_md_and_accum_a_block16_impl(
        l_sum,
        nab,
        n_herm,
        prim_slice,
        h_nz_offs,
        h_nz_idx,
        h_nz_val,
        pts,
        std_weight,
        lr_weight,
        omega,
        pt_cutoff_sq,
        a_soa,
        |m, ts, out| unsafe { crate::boys::boys_batch_16_avx512(m, ts, boys_tbl, out) },
        |pc2, inv| unsafe { inv_sqrt_16_avx512(pc2, inv) },
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_md_and_accum_a_block16_avx2(
    l_sum: usize,
    nab: usize,
    n_herm: usize,
    prim_slice: &[CosxPrimPair],
    h_nz_offs: &[u32],
    h_nz_idx: &[u8],
    h_nz_val: &[f64],
    pts: &[[f64; 3]; 16],
    std_weight: f64,
    lr_weight: f64,
    omega: Option<f64>,
    pt_cutoff_sq: f64,
    a_soa: &mut [[f64; 16]],
) {
    eval_md_and_accum_a_block16_impl(
        l_sum,
        nab,
        n_herm,
        prim_slice,
        h_nz_offs,
        h_nz_idx,
        h_nz_val,
        pts,
        std_weight,
        lr_weight,
        omega,
        pt_cutoff_sq,
        a_soa,
        |m, ts, out| boys_batch_16(m, ts, out),
        |pc2, inv| {
            for c in 0..16 {
                inv[c] = 1.0 / pc2[c].sqrt();
            }
        },
    );
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn accum_fg_block16_core(
    na: usize,
    nb: usize,
    off_a: usize,
    off_b: usize,
    off_diag: bool,
    full_batch: bool,
    b_len: usize,
    blk_start: usize,
    chunk: usize,
    act_g: &[usize],
    a_soa: &[[f64; 16]],
    f_spins: &[&[f64]],
    g_spins: &mut [&mut [f64]],
    spin_active: &[bool],
    fa_blk: &mut [[f64; 16]; 10],
    fb_blk: &mut [[f64; 16]; 10],
) {
    for (s, f_in) in f_spins.iter().enumerate() {
        if !spin_active[s] {
            continue;
        }
        let g_out = &mut *g_spins[s];
        if full_batch {
            if off_diag {
                for ia in 0..na {
                    let mut ga_acc = [0.0f64; 16];
                    for ib in 0..nb {
                        let a_row = &a_soa[ia * nb + ib];
                        let fb_row = &f_in[(off_b + ib) * b_len + blk_start..];
                        for c in 0..chunk {
                            ga_acc[c] += a_row[c] * fb_row[c];
                        }
                    }
                    let dst = &mut g_out[(off_a + ia) * b_len + blk_start..];
                    for c in 0..chunk {
                        dst[c] += ga_acc[c];
                    }
                }
                for ib in 0..nb {
                    let mut gb_acc = [0.0f64; 16];
                    for ia in 0..na {
                        let a_row = &a_soa[ia * nb + ib];
                        let fa_row = &f_in[(off_a + ia) * b_len + blk_start..];
                        for c in 0..chunk {
                            gb_acc[c] += a_row[c] * fa_row[c];
                        }
                    }
                    let dst = &mut g_out[(off_b + ib) * b_len + blk_start..];
                    for c in 0..chunk {
                        dst[c] += gb_acc[c];
                    }
                }
            } else {
                for ia in 0..na {
                    let mut ga_acc = [0.0f64; 16];
                    for ib in 0..nb {
                        let a_row = &a_soa[ia * nb + ib];
                        let fb_row = &f_in[(off_a + ib) * b_len + blk_start..];
                        for c in 0..chunk {
                            ga_acc[c] += a_row[c] * fb_row[c];
                        }
                    }
                    let dst = &mut g_out[(off_a + ia) * b_len + blk_start..];
                    for c in 0..chunk {
                        dst[c] += ga_acc[c];
                    }
                }
            }
            continue;
        }
        for ia in 0..na {
            let row = &f_in[(off_a + ia) * b_len..];
            for c in 0..chunk {
                fa_blk[ia][c] = row[act_g[blk_start + c]];
            }
        }
        if off_diag {
            for ib in 0..nb {
                let row = &f_in[(off_b + ib) * b_len..];
                for c in 0..chunk {
                    fb_blk[ib][c] = row[act_g[blk_start + c]];
                }
            }
            for ia in 0..na {
                let mut ga_acc = [0.0f64; 16];
                for ib in 0..nb {
                    let a_row = &a_soa[ia * nb + ib];
                    let fb_row = &fb_blk[ib];
                    for c in 0..chunk {
                        ga_acc[c] += a_row[c] * fb_row[c];
                    }
                }
                let g_row_a = &mut g_out[(off_a + ia) * b_len..(off_a + ia + 1) * b_len];
                for c in 0..chunk {
                    g_row_a[act_g[blk_start + c]] += ga_acc[c];
                }
            }
            for ib in 0..nb {
                let mut gb_acc = [0.0f64; 16];
                for ia in 0..na {
                    let a_row = &a_soa[ia * nb + ib];
                    let fa_row = &fa_blk[ia];
                    for c in 0..chunk {
                        gb_acc[c] += a_row[c] * fa_row[c];
                    }
                }
                let g_row_b = &mut g_out[(off_b + ib) * b_len..(off_b + ib + 1) * b_len];
                for c in 0..chunk {
                    g_row_b[act_g[blk_start + c]] += gb_acc[c];
                }
            }
        } else {
            for ia in 0..na {
                let mut ga_acc = [0.0f64; 16];
                for ib in 0..nb {
                    let a_row = &a_soa[ia * nb + ib];
                    let fb_row = &fa_blk[ib];
                    for c in 0..chunk {
                        ga_acc[c] += a_row[c] * fb_row[c];
                    }
                }
                let g_row_a = &mut g_out[(off_a + ia) * b_len..(off_a + ia + 1) * b_len];
                for c in 0..chunk {
                    g_row_a[act_g[blk_start + c]] += ga_acc[c];
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn accum_fg_block16_avx512(
    na: usize,
    nb: usize,
    off_a: usize,
    off_b: usize,
    off_diag: bool,
    full_batch: bool,
    b_len: usize,
    blk_start: usize,
    chunk: usize,
    act_g: &[usize],
    a_soa: &[[f64; 16]],
    f_spins: &[&[f64]],
    g_spins: &mut [&mut [f64]],
    spin_active: &[bool],
    fa_blk: &mut [[f64; 16]; 10],
    fb_blk: &mut [[f64; 16]; 10],
) {
    if full_batch && chunk == 16 {
        use std::arch::x86_64::*;
        unsafe {
            for (s, f_in) in f_spins.iter().enumerate() {
                if !spin_active[s] {
                    continue;
                }
                let g_out = &mut *g_spins[s];
                let f_base = f_in.as_ptr().add(blk_start);
                let g_base = g_out.as_mut_ptr().add(blk_start);
                if off_diag {
                    for ia in 0..na {
                        let mut ga0 = _mm512_setzero_pd();
                        let mut ga1 = _mm512_setzero_pd();
                        let a_off = ia * nb;
                        for ib in 0..nb {
                            let a_ptr = a_soa.get_unchecked(a_off + ib).as_ptr();
                            let fb_ptr = f_base.add((off_b + ib) * b_len);
                            ga0 = _mm512_fmadd_pd(_mm512_loadu_pd(a_ptr), _mm512_loadu_pd(fb_ptr), ga0);
                            ga1 = _mm512_fmadd_pd(_mm512_loadu_pd(a_ptr.add(8)), _mm512_loadu_pd(fb_ptr.add(8)), ga1);
                        }
                        let dst = g_base.add((off_a + ia) * b_len);
                        _mm512_storeu_pd(dst, _mm512_add_pd(_mm512_loadu_pd(dst), ga0));
                        _mm512_storeu_pd(dst.add(8), _mm512_add_pd(_mm512_loadu_pd(dst.add(8)), ga1));
                    }
                    for ib in 0..nb {
                        let mut gb0 = _mm512_setzero_pd();
                        let mut gb1 = _mm512_setzero_pd();
                        for ia in 0..na {
                            let a_ptr = a_soa.get_unchecked(ia * nb + ib).as_ptr();
                            let fa_ptr = f_base.add((off_a + ia) * b_len);
                            gb0 = _mm512_fmadd_pd(_mm512_loadu_pd(a_ptr), _mm512_loadu_pd(fa_ptr), gb0);
                            gb1 = _mm512_fmadd_pd(_mm512_loadu_pd(a_ptr.add(8)), _mm512_loadu_pd(fa_ptr.add(8)), gb1);
                        }
                        let dst = g_base.add((off_b + ib) * b_len);
                        _mm512_storeu_pd(dst, _mm512_add_pd(_mm512_loadu_pd(dst), gb0));
                        _mm512_storeu_pd(dst.add(8), _mm512_add_pd(_mm512_loadu_pd(dst.add(8)), gb1));
                    }
                } else {
                    for ia in 0..na {
                        let mut ga0 = _mm512_setzero_pd();
                        let mut ga1 = _mm512_setzero_pd();
                        let a_off = ia * nb;
                        for ib in 0..nb {
                            let a_ptr = a_soa.get_unchecked(a_off + ib).as_ptr();
                            let fb_ptr = f_base.add((off_a + ib) * b_len);
                            ga0 = _mm512_fmadd_pd(_mm512_loadu_pd(a_ptr), _mm512_loadu_pd(fb_ptr), ga0);
                            ga1 = _mm512_fmadd_pd(_mm512_loadu_pd(a_ptr.add(8)), _mm512_loadu_pd(fb_ptr.add(8)), ga1);
                        }
                        let dst = g_base.add((off_a + ia) * b_len);
                        _mm512_storeu_pd(dst, _mm512_add_pd(_mm512_loadu_pd(dst), ga0));
                        _mm512_storeu_pd(dst.add(8), _mm512_add_pd(_mm512_loadu_pd(dst.add(8)), ga1));
                    }
                }
            }
        }
        return;
    }
    if chunk > 4 {
        use std::arch::x86_64::*;
        let mut g_tmp = [0.0f64; 16];
        unsafe {
            for (s, f_in) in f_spins.iter().enumerate() {
                if !spin_active[s] {
                    continue;
                }
                if full_batch {
                    for ia in 0..na {
                        let row = &f_in[(off_a + ia) * b_len + blk_start..];
                        fa_blk[ia][..chunk].copy_from_slice(&row[..chunk]);
                    }
                    if off_diag {
                        for ib in 0..nb {
                            let row = &f_in[(off_b + ib) * b_len + blk_start..];
                            fb_blk[ib][..chunk].copy_from_slice(&row[..chunk]);
                        }
                    }
                } else {
                    for ia in 0..na {
                        let row = &f_in[(off_a + ia) * b_len..];
                        for c in 0..chunk {
                            fa_blk[ia][c] = *row.get_unchecked(*act_g.get_unchecked(blk_start + c));
                        }
                    }
                    if off_diag {
                        for ib in 0..nb {
                            let row = &f_in[(off_b + ib) * b_len..];
                            for c in 0..chunk {
                                fb_blk[ib][c] = *row.get_unchecked(*act_g.get_unchecked(blk_start + c));
                            }
                        }
                    }
                }
                let g_out = &mut *g_spins[s];
                let lo_only = chunk <= 8;
                if off_diag {
                    for ia in 0..na {
                        let mut ga0 = _mm512_setzero_pd();
                        let mut ga1 = _mm512_setzero_pd();
                        let a_off = ia * nb;
                        for ib in 0..nb {
                            let a_ptr = a_soa.get_unchecked(a_off + ib).as_ptr();
                            let fb_ptr = fb_blk.get_unchecked(ib).as_ptr();
                            ga0 = _mm512_fmadd_pd(_mm512_loadu_pd(a_ptr), _mm512_loadu_pd(fb_ptr), ga0);
                            if !lo_only {
                                ga1 = _mm512_fmadd_pd(_mm512_loadu_pd(a_ptr.add(8)), _mm512_loadu_pd(fb_ptr.add(8)), ga1);
                            }
                        }
                        _mm512_storeu_pd(g_tmp.as_mut_ptr(), ga0);
                        if !lo_only {
                            _mm512_storeu_pd(g_tmp.as_mut_ptr().add(8), ga1);
                        }
                        if full_batch {
                            let dst = &mut g_out[(off_a + ia) * b_len + blk_start..];
                            for c in 0..chunk {
                                dst[c] += g_tmp[c];
                            }
                        } else {
                            let g_row_a = &mut g_out[(off_a + ia) * b_len..(off_a + ia + 1) * b_len];
                            for c in 0..chunk {
                                *g_row_a.get_unchecked_mut(*act_g.get_unchecked(blk_start + c)) += g_tmp[c];
                            }
                        }
                    }
                    for ib in 0..nb {
                        let mut gb0 = _mm512_setzero_pd();
                        let mut gb1 = _mm512_setzero_pd();
                        for ia in 0..na {
                            let a_ptr = a_soa.get_unchecked(ia * nb + ib).as_ptr();
                            let fa_ptr = fa_blk.get_unchecked(ia).as_ptr();
                            gb0 = _mm512_fmadd_pd(_mm512_loadu_pd(a_ptr), _mm512_loadu_pd(fa_ptr), gb0);
                            if !lo_only {
                                gb1 = _mm512_fmadd_pd(_mm512_loadu_pd(a_ptr.add(8)), _mm512_loadu_pd(fa_ptr.add(8)), gb1);
                            }
                        }
                        _mm512_storeu_pd(g_tmp.as_mut_ptr(), gb0);
                        if !lo_only {
                            _mm512_storeu_pd(g_tmp.as_mut_ptr().add(8), gb1);
                        }
                        if full_batch {
                            let dst = &mut g_out[(off_b + ib) * b_len + blk_start..];
                            for c in 0..chunk {
                                dst[c] += g_tmp[c];
                            }
                        } else {
                            let g_row_b = &mut g_out[(off_b + ib) * b_len..(off_b + ib + 1) * b_len];
                            for c in 0..chunk {
                                *g_row_b.get_unchecked_mut(*act_g.get_unchecked(blk_start + c)) += g_tmp[c];
                            }
                        }
                    }
                } else {
                    for ia in 0..na {
                        let mut ga0 = _mm512_setzero_pd();
                        let mut ga1 = _mm512_setzero_pd();
                        let a_off = ia * nb;
                        for ib in 0..nb {
                            let a_ptr = a_soa.get_unchecked(a_off + ib).as_ptr();
                            let fb_ptr = fa_blk.get_unchecked(ib).as_ptr();
                            ga0 = _mm512_fmadd_pd(_mm512_loadu_pd(a_ptr), _mm512_loadu_pd(fb_ptr), ga0);
                            if !lo_only {
                                ga1 = _mm512_fmadd_pd(_mm512_loadu_pd(a_ptr.add(8)), _mm512_loadu_pd(fb_ptr.add(8)), ga1);
                            }
                        }
                        _mm512_storeu_pd(g_tmp.as_mut_ptr(), ga0);
                        if !lo_only {
                            _mm512_storeu_pd(g_tmp.as_mut_ptr().add(8), ga1);
                        }
                        if full_batch {
                            let dst = &mut g_out[(off_a + ia) * b_len + blk_start..];
                            for c in 0..chunk {
                                dst[c] += g_tmp[c];
                            }
                        } else {
                            let g_row_a = &mut g_out[(off_a + ia) * b_len..(off_a + ia + 1) * b_len];
                            for c in 0..chunk {
                                *g_row_a.get_unchecked_mut(*act_g.get_unchecked(blk_start + c)) += g_tmp[c];
                            }
                        }
                    }
                }
            }
        }
        return;
    }
    accum_fg_block16_core(
        na, nb, off_a, off_b, off_diag, full_batch, b_len, blk_start, chunk, act_g, a_soa, f_spins,
        g_spins, spin_active, fa_blk, fb_blk,
    );
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn term_a_accum_m_block16_impl<F>(
    l_sum_g: usize,
    nab: usize,
    n_herm_g: usize,
    pr: &CosxPrimPair,
    pts: &[[f64; 3]; 16],
    d_soa: &[[f64; 16]],
    chunk: usize,
    omega: Option<f64>,
    m_mat: &mut [f64],
    mut boys_fn: F,
) where
    F: FnMut(usize, &[f64; 16], &mut [[f64; 16]]),
{
    let mut r_soa = [[0.0f64; 16]; 120];
    let mut boys_soa = [[0.0f64; 16]; 8];
    let mut r_base = [[0.0f64; 16]; 8];
    let mut dx = [0.0f64; 16];
    let mut dy = [0.0f64; 16];
    let mut dz = [0.0f64; 16];
    let mut ts = [0.0f64; 16];

    let (theta, g_eff) = match omega {
        Some(w) if w.abs() > 1e-12 => {
            let th = w / (w * w + pr.gamma).sqrt();
            (th, pr.gamma * th * th)
        }
        _ => (1.0, pr.gamma),
    };
    for c in 0..16 {
        let x = pr.p[0] - pts[c][0];
        let y = pr.p[1] - pts[c][1];
        let z = pr.p[2] - pts[c][2];
        dx[c] = x;
        dy[c] = y;
        dz[c] = z;
        ts[c] = g_eff * (x * x + y * y + z * z);
    }
    boys_fn(l_sum_g, &ts, &mut boys_soa[..=l_sum_g]);
    let scale = -2.0 * g_eff;
    let mut pwr = pr.prefac * theta;
    for m in 0..=l_sum_g {
        for c in 0..16 {
            r_base[m][c] = pwr * boys_soa[m][c];
        }
        pwr *= scale;
    }
    md_downward_16(l_sum_g, &dx, &dy, &dz, &r_base[..=l_sum_g], &mut r_soa[..n_herm_g]);

    if chunk == 16 {
        let mut ab = 0usize;
        while ab + 4 <= nab {
            let d0 = &d_soa[ab];
            let d1 = &d_soa[ab + 1];
            let d2 = &d_soa[ab + 2];
            let d3 = &d_soa[ab + 3];
            let (m01, m23) = m_mat[(ab * n_herm_g)..((ab + 4) * n_herm_g)].split_at_mut(2 * n_herm_g);
            let (m0, m1) = m01.split_at_mut(n_herm_g);
            let (m2, m3) = m23.split_at_mut(n_herm_g);
            for h in 0..n_herm_g {
                let r_row = &r_soa[h];
                let mut s0 = 0.0f64;
                let mut s1 = 0.0f64;
                let mut s2 = 0.0f64;
                let mut s3 = 0.0f64;
                for c in 0..16 {
                    let rv = r_row[c];
                    s0 += d0[c] * rv;
                    s1 += d1[c] * rv;
                    s2 += d2[c] * rv;
                    s3 += d3[c] * rv;
                }
                m0[h] += s0;
                m1[h] += s1;
                m2[h] += s2;
                m3[h] += s3;
            }
            ab += 4;
        }
        while ab < nab {
            let d_row = &d_soa[ab];
            let m_row = &mut m_mat[ab * n_herm_g..(ab + 1) * n_herm_g];
            for h in 0..n_herm_g {
                let r_row = &r_soa[h];
                let mut sum = 0.0;
                for c in 0..16 {
                    sum += d_row[c] * r_row[c];
                }
                m_row[h] += sum;
            }
            ab += 1;
        }
    } else {
        for ab in 0..nab {
            let d_row = &d_soa[ab];
            let m_row = &mut m_mat[ab * n_herm_g..(ab + 1) * n_herm_g];
            for h in 0..n_herm_g {
                let r_row = &r_soa[h];
                let mut sum = 0.0;
                for c in 0..chunk {
                    sum += d_row[c] * r_row[c];
                }
                m_row[h] += sum;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn term_a_accum_m_block16_core(
    l_sum_g: usize,
    nab: usize,
    n_herm_g: usize,
    pr: &CosxPrimPair,
    pts: &[[f64; 3]; 16],
    d_soa: &[[f64; 16]],
    chunk: usize,
    omega: Option<f64>,
    m_mat: &mut [f64],
) {
    term_a_accum_m_block16_impl(
        l_sum_g,
        nab,
        n_herm_g,
        pr,
        pts,
        d_soa,
        chunk,
        omega,
        m_mat,
        |m, ts, out| boys_batch_16(m, ts, out),
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn term_a_accum_m_block16_avx512(
    l_sum_g: usize,
    nab: usize,
    n_herm_g: usize,
    pr: &CosxPrimPair,
    pts: &[[f64; 3]; 16],
    d_soa: &[[f64; 16]],
    chunk: usize,
    omega: Option<f64>,
    boys_tbl: &[[f64; 24]],
    m_mat: &mut [f64],
) {
    term_a_accum_m_block16_impl(
        l_sum_g,
        nab,
        n_herm_g,
        pr,
        pts,
        d_soa,
        chunk,
        omega,
        m_mat,
        |m, ts, out| unsafe { crate::boys::boys_batch_16_avx512(m, ts, boys_tbl, out) },
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn term_a_accum_m_block16_avx2(
    l_sum_g: usize,
    nab: usize,
    n_herm_g: usize,
    pr: &CosxPrimPair,
    pts: &[[f64; 3]; 16],
    d_soa: &[[f64; 16]],
    chunk: usize,
    omega: Option<f64>,
    m_mat: &mut [f64],
) {
    term_a_accum_m_block16_impl(
        l_sum_g,
        nab,
        n_herm_g,
        pr,
        pts,
        d_soa,
        chunk,
        omega,
        m_mat,
        |m, ts, out| boys_batch_16(m, ts, out),
    );
}

/// Evaluates a single shell pair's three-center one-electron Coulomb matrix
/// $A_{\mu\lambda}(\mathbf{r}) = \langle \phi_\mu | |\mathbf{r}' - \mathbf{r}|^{-1} | \phi_\lambda \rangle$
/// (row-major `na x nb`, positive sign matching `nuclear_vrr`).
pub fn eval_3c1e_shell_pair(
    sh_a: &Shell,
    sh_b: &Shell,
    point: [f64; 3],
    omega: Option<f64>,
) -> Vec<f64> {
    let comps_a = sh_a.components();
    let comps_b = sh_b.components();
    let na = comps_a.len();
    let nb = comps_b.len();
    let la = sh_a.shell_type.angular_momentum() as usize;
    let lb = sh_b.shell_type.angular_momentum() as usize;
    let l_sum = la + lb;
    let n_herm = n_hermite_terms(l_sum);
    let max_t = l_sum;
    let stride_t = max_t + 1;
    let stride_j = lb + 1;

    let mut out = vec![0.0f64; na * nb];
    let mut r_buf = vec![0.0f64; n_herm];

    for (pa_idx, pa) in sh_a.primitives.iter().enumerate() {
        let mut wa = [0.0f64; 10];
        for (ia, &ca) in comps_a.iter().enumerate() {
            wa[ia] = pa.coeff * sh_a.primitive_norm_for(pa_idx, ca);
        }
        for (pb_idx, pb) in sh_b.primitives.iter().enumerate() {
            let pair = GaussianPair::new(pa.exponent, sh_a.center, pb.exponent, sh_b.center);
            if pair.kab < 1e-18 {
                continue;
            }
            let mut wb = [0.0f64; 10];
            for (ib, &cb) in comps_b.iter().enumerate() {
                wb[ib] = pb.coeff * sh_b.primitive_norm_for(pb_idx, cb);
            }
            let ex = hermite_1d_table(la, lb, pair.pa[0], pair.pb[0], pair.gamma);
            let ey = hermite_1d_table(la, lb, pair.pa[1], pair.pb[1], pair.gamma);
            let ez = hermite_1d_table(la, lb, pair.pa[2], pair.pb[2], pair.gamma);
            let prefac = (2.0 * PI / pair.gamma) * pair.kab;
            let pc = [
                pair.p[0] - point[0],
                pair.p[1] - point[1],
                pair.p[2] - point[2],
            ];
            eval_md_r0(l_sum, pair.gamma, prefac, pc, omega, &mut r_buf);

            for (ia, &ca) in comps_a.iter().enumerate() {
                let row_x = (ca[0] as usize) * stride_j;
                let row_y = (ca[1] as usize) * stride_j;
                let row_z = (ca[2] as usize) * stride_j;
                for (ib, &cb) in comps_b.iter().enumerate() {
                    let w_ab = wa[ia] * wb[ib];
                    let ex_ab = &ex[(row_x + cb[0] as usize) * stride_t..];
                    let ey_ab = &ey[(row_y + cb[1] as usize) * stride_t..];
                    let ez_ab = &ez[(row_z + cb[2] as usize) * stride_t..];
                    let mut acc = 0.0f64;
                    for t in 0..=(ca[0] + cb[0]) as usize {
                        let ext = ex_ab[t];
                        for u in 0..=(ca[1] + cb[1]) as usize {
                            let exy = ext * ey_ab[u];
                            for v in 0..=(ca[2] + cb[2]) as usize {
                                acc += exy * ez_ab[v] * r_buf[hermite_tuv_idx(t, u, v)];
                            }
                        }
                    }
                    out[ia * nb + ib] += w_ab * acc;
                }
            }
        }
    }
    out
}

pub(crate) struct SymOverlapFitFactors {
    vals_s: Vec<f64>,
    vecs_s: Vec<f64>,
    vals_sn: Vec<f64>,
    vecs_sn: Vec<f64>,
    s_half: Vec<f64>,
    sn_inv_half: Vec<f64>,
}

/// Computes symmetric rotationally-invariant overlap-fitting matrix
/// $R = S^{1/2} \tilde{S}^{-1/2}$ satisfying $R \tilde{S} R^T = S$.
fn compute_sym_overlap_fit(
    s_exact: &[f64],
    s_num: &[f64],
    n: usize,
) -> (Vec<f64>, Option<SymOverlapFitFactors>) {
    let eye_fallback = || {
        let mut eye = vec![0.0f64; n * n];
        for i in 0..n {
            eye[i * n + i] = 1.0;
        }
        (eye, None)
    };
    if n == 0 {
        return (Vec::new(), None);
    }
    let mat_s = Matrix2D {
        rows: n,
        cols: n,
        data: s_exact.to_vec(),
    };
    let mat_sn = Matrix2D {
        rows: n,
        cols: n,
        data: s_num.to_vec(),
    };
    let (Ok((vals_s, vecs_s_mat)), Ok((vals_sn, vecs_sn_mat))) = (
        eigh_sym(&mat_s, 200, 1e-14),
        eigh_sym(&mat_sn, 200, 1e-14),
    ) else {
        return eye_fallback();
    };
    if vals_s.iter().any(|&v| !v.is_finite() || v <= COSX_CHOLESKY_MIN_DIAG)
        || vals_sn.iter().any(|&v| !v.is_finite() || v <= COSX_CHOLESKY_MIN_DIAG)
    {
        return eye_fallback();
    }

    let vecs_s = vecs_s_mat.data;
    let vecs_sn = vecs_sn_mat.data;
    let build_spectral = |vecs: &[f64], vals: &[f64], power_fn: fn(f64) -> f64| -> Vec<f64> {
        let mut v_scaled = vec![0.0f64; n * n];
        for i in 0..n {
            for k in 0..n {
                v_scaled[i * n + k] = vecs[i * n + k] * power_fn(vals[k]);
            }
        }
        let mut out = vec![0.0f64; n * n];
        gemm_nt_into(n, n, n, &v_scaled, vecs, &mut out);
        out
    };
    let s_half = build_spectral(&vecs_s, &vals_s, |v| v.sqrt());
    let sn_inv_half = build_spectral(&vecs_sn, &vals_sn, |v| 1.0 / v.sqrt());
    let mut r = vec![0.0f64; n * n];
    gemm_nn_into(n, n, n, &s_half, &sn_inv_half, &mut r);

    (
        r,
        Some(SymOverlapFitFactors {
            vals_s,
            vecs_s,
            vals_sn,
            vecs_sn,
            s_half,
            sn_inv_half,
        }),
    )
}

/// Exact Daleckii-Krein / Loewner reverse-mode adjoint for symmetric matrix function $F(A) = V f(\Lambda) V^T$.
fn loewner_matrix_func_adjoint(
    vecs: &[f64],
    vals: &[f64],
    f_bar: &[f64],
    n: usize,
    loewner: impl Fn(f64, f64) -> f64,
) -> Vec<f64> {
    let mut vecs_t = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            vecs_t[i * n + j] = vecs[j * n + i];
        }
    }
    let mut tmp = vec![0.0f64; n * n];
    gemm_nn_into(n, n, n, &vecs_t, f_bar, &mut tmp);
    let mut m = vec![0.0f64; n * n];
    gemm_nn_into(n, n, n, &tmp, vecs, &mut m);
    for i in 0..n {
        let vi = vals[i];
        for j in 0..n {
            m[i * n + j] *= loewner(vi, vals[j]);
        }
    }
    gemm_nn_into(n, n, n, vecs, &m, &mut tmp);
    let mut out = vec![0.0f64; n * n];
    gemm_nt_into(n, n, n, &tmp, vecs, &mut out);
    for i in 0..n {
        for j in 0..i {
            let v = 0.5 * (out[i * n + j] + out[j * n + i]);
            out[i * n + j] = v;
            out[j * n + i] = v;
        }
    }
    out
}

/// Exact reverse-mode cotangents $(\bar{S}, \bar{\tilde{S}})$ for $R = S^{1/2} \tilde{S}^{-1/2}$.
fn sym_overlap_fit_adjoint(
    r_bar: &[f64],
    factors: Option<&SymOverlapFitFactors>,
    n: usize,
) -> (Vec<f64>, Vec<f64>) {
    let Some(fac) = factors else {
        return (vec![0.0f64; n * n], vec![0.0f64; n * n]);
    };
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut f_s_bar = vec![0.0f64; n * n];
    gemm_nn_into(n, n, n, r_bar, &fac.sn_inv_half, &mut f_s_bar);
    let mut f_sn_bar = vec![0.0f64; n * n];
    gemm_nn_into(n, n, n, &fac.s_half, r_bar, &mut f_sn_bar);

    let s_bar = loewner_matrix_func_adjoint(&fac.vecs_s, &fac.vals_s, &f_s_bar, n, |li, lj| {
        1.0 / (li.sqrt() + lj.sqrt())
    });
    let s_num_bar = loewner_matrix_func_adjoint(&fac.vecs_sn, &fac.vals_sn, &f_sn_bar, n, |li, lj| {
        let si = li.sqrt();
        let sj = lj.sqrt();
        -1.0 / (si * sj * (si + sj))
    });
    (s_bar, s_num_bar)
}

/// Exact analytical nuclear gradient components for a COSX quadrature grid.
#[derive(Debug, Clone)]
pub struct CosxGradientTerms {
    /// Exact 3c1e + moving-grid AO derivative contributions per atom (`Eh/Bohr`).
    pub grad_atoms: Vec<[f64; 3]>,
    /// Symmetric overlap-fitting cotangent $\bar{S}$ (`n_ao x n_ao`):
    /// subtract from Pulay energy-weighted density `W` before `-Tr(W_eff * dS/dR)`.
    pub s_bar: Vec<f64>,
    /// Per-grid-point `(host_atom, coords, raw_weight, f_tot)` for `becke_weight_nuclear_gradient`.
    pub becke_terms: Vec<(usize, [f64; 3], f64, f64)>,
}

pub(crate) struct CosxSpatialBatch {
    pub(crate) cand_shell_indices: Vec<usize>,
    pub(crate) ao_indices: Vec<usize>,
    /// Row-major `m_ao x n_pts`, fitted overlap grid basis $X_{\mu g}$.
    pub(crate) x_mat: Vec<f64>,
    pub(crate) coords: Vec<[f64; 3]>,
    pub(crate) center: [f64; 3],
    pub(crate) radius: f64,
    #[allow(dead_code)]
    pub(crate) weights: Vec<f64>,
    #[allow(dead_code)]
    pub(crate) raw_weights: Vec<f64>,
    #[allow(dead_code)]
    pub(crate) host_atoms: Vec<usize>,
}

#[derive(Clone)]
pub(crate) struct CosxPrimPair {
    pub(crate) gamma: f64,
    pub(crate) p: [f64; 3],
    pub(crate) prefac: f64,
    pub(crate) h_offset: usize,
    pub(crate) nz_row_start: u32,
    pub(crate) far_nz_row_start: u32,
    pub(crate) q_sum: f64,
}

#[derive(Clone)]
pub(crate) struct CosxShellPair {
    pub(crate) shell_a: usize,
    pub(crate) shell_b: usize,
    #[allow(dead_code)]
    pub(crate) atom_a: usize,
    #[allow(dead_code)]
    pub(crate) atom_b: usize,
    pub(crate) ao_off_a: usize,
    pub(crate) ao_off_b: usize,
    pub(crate) na: usize,
    pub(crate) nb: usize,
    pub(crate) l_sum: usize,
    pub(crate) n_herm: usize,
    pub(crate) pair_bound: f64,
    pub(crate) p_center: [f64; 3],
    pub(crate) p_radius: f64,
    pub(crate) q_multipole: [f64; 7],
    pub(crate) prim_start: usize,
    pub(crate) n_prims: usize,
}

impl CosxShellPair {
    #[inline]
    pub(crate) fn effective_bound(&self, box_center: [f64; 3], box_radius: f64) -> f64 {
        let dx = self.p_center[0] - box_center[0];
        let dy = self.p_center[1] - box_center[1];
        let dz = self.p_center[2] - box_center[2];
        let d2 = dx * dx + dy * dy + dz * dz;
        let reach = self.p_radius + box_radius;
        if d2 <= reach * reach {
            return self.pair_bound;
        }
        let d_box = d2.sqrt() - reach;
        if d_box <= 1e-6 || self.l_sum > 6 {
            return self.pair_bound;
        }
        let inv_d = 1.0 / d_box;
        let mut pwr = inv_d;
        let mut mult_bound = 0.0f64;
        for k in 0..=self.l_sum {
            mult_bound += self.q_multipole[k] * pwr;
            pwr *= inv_d;
        }
        mult_bound.min(self.pair_bound)
    }
}

pub(crate) struct CosxEngineInner {
    pub(crate) n_ao: usize,
    pub(crate) n_shells: usize,
    pub(crate) shell_ao_ranges: Vec<(usize, usize)>,
    pub(crate) use_gpu: bool,
    pub(crate) batches: Vec<CosxSpatialBatch>,
    pub(crate) total_pts: usize,
    pub(crate) pairs: Vec<CosxShellPair>,
    pub(crate) prims: Vec<CosxPrimPair>,
    pub(crate) h_coeff: Vec<f64>,
    pub(crate) h_nz_offs: Vec<u32>,
    pub(crate) h_nz_idx: Vec<u8>,
    pub(crate) h_nz_val: Vec<f64>,
    pub(crate) s_exact: Vec<f64>,
    pub(crate) s_num: Vec<f64>,
    pub(crate) overlap_factors: Option<SymOverlapFitFactors>,
    pub(crate) r_fit: Vec<f64>,
    pub(crate) gpu_ctx: Option<Arc<GpuCosxContext>>,
    pub(crate) gpu_grid_resident: bool,
    pub(crate) gpu_grid_resident_df: bool,
    pub(crate) gpu_kernel_invocations: AtomicUsize,
    pub(crate) gpu_fallback_invocations: AtomicUsize,
}

/// Reusable semi-numerical COSX exchange builder (CPU + optional CUDA acceleration).
#[derive(Clone)]
pub struct CosxEngine {
    pub(crate) inner: Arc<CosxEngineInner>,
}

impl CosxEngine {
    /// Builds a [`CosxEngine`] for `basis` over `grid_pts`, precomputing spatially localized
    /// AO batches, symmetric Cholesky overlap fitting $R = L_S L_{\tilde{S}}^{-1}$,
    /// Hermite 3c1e pair tables, and optional GPU residency.
    pub fn new(basis: &BasisSet, grid_pts: &[CosxGridPoint], use_gpu: bool) -> Self {
        Self::new_internal(basis, grid_pts, use_gpu, None)
    }

    /// Builds a secondary [`CosxEngine`] on `grid_pts` (e.g. a coarse Stage-0 grid)
    /// while reusing precomputed overlap and Hermite 3c1e shell-pair tables from `self`.
    pub fn with_shared_pairs(&self, basis: &BasisSet, grid_pts: &[CosxGridPoint], use_gpu: bool) -> Self {
        Self::new_internal(basis, grid_pts, use_gpu, Some(&self.inner))
    }

    fn new_internal(
        basis: &BasisSet,
        grid_pts: &[CosxGridPoint],
        use_gpu: bool,
        shared: Option<&CosxEngineInner>,
    ) -> Self {
        let n_ao = basis.n_ao;
        let n_shells = basis.shells.len();

        let ao_shells: Vec<CosxAoShell> = basis.shells.iter().map(CosxAoShell::from_shell).collect();

        let mut g_min = [f64::INFINITY; 3];
        let mut g_max = [-f64::INFINITY; 3];
        let mut active_indices = Vec::with_capacity(grid_pts.len());
        for (idx, pt) in grid_pts.iter().enumerate() {
            if pt.weight <= 0.0 || !pt.weight.is_finite() {
                continue;
            }
            active_indices.push(idx);
            for q in 0..3 {
                if pt.coords[q] < g_min[q] {
                    g_min[q] = pt.coords[q];
                }
                if pt.coords[q] > g_max[q] {
                    g_max[q] = pt.coords[q];
                }
            }
        }
        let inv_span = std::array::from_fn(|q| {
            let span = g_max[q] - g_min[q];
            if span > 1e-12 {
                1023.0 / span
            } else {
                0.0
            }
        });
        let mut keyed: Vec<(u32, usize)> = active_indices
            .into_iter()
            .map(|idx| (morton_key_3d(grid_pts[idx].coords, g_min, inv_span), idx))
            .collect();
        keyed.sort_unstable_by_key(|&(k, idx)| (k, idx));
        let sorted_indices: Vec<usize> = keyed.into_iter().map(|(_, idx)| idx).collect();
        let raw_chunks: Vec<&[usize]> = sorted_indices.chunks(COSX_BATCH_SIZE).collect();

        let batches: Vec<CosxSpatialBatch> = raw_chunks
            .par_iter()
            .filter_map(|&pt_slice| {
                let b_len = pt_slice.len();
                if b_len == 0 {
                    return None;
                }
                let mut min_c = [f64::INFINITY; 3];
                let mut max_c = [-f64::INFINITY; 3];
                for &idx in pt_slice {
                    let c = grid_pts[idx].coords;
                    for q in 0..3 {
                        if c[q] < min_c[q] {
                            min_c[q] = c[q];
                        }
                        if c[q] > max_c[q] {
                            max_c[q] = c[q];
                        }
                    }
                }
                let center = [
                    0.5 * (min_c[0] + max_c[0]),
                    0.5 * (min_c[1] + max_c[1]),
                    0.5 * (min_c[2] + max_c[2]),
                ];
                let r_box = ((max_c[0] - center[0]).powi(2)
                    + (max_c[1] - center[1]).powi(2)
                    + (max_c[2] - center[2]).powi(2))
                .sqrt();

                let mut cand_shells = Vec::new();
                let mut cand_shell_indices = Vec::new();
                let mut ao_indices = Vec::new();
                for (sh_idx, sh) in ao_shells.iter().enumerate() {
                    let dx = sh.center[0] - center[0];
                    let dy = sh.center[1] - center[1];
                    let dz = sh.center[2] - center[2];
                    let thresh = r_box + sh.r_cutoff;
                    if dx * dx + dy * dy + dz * dz <= thresh * thresh {
                        cand_shells.push(sh);
                        cand_shell_indices.push(sh_idx);
                        for c in 0..sh.n_functions() {
                            ao_indices.push(sh.ao_offset + c);
                        }
                    }
                }
                if ao_indices.is_empty() {
                    return None;
                }
                let m = ao_indices.len();
                let mut x_mat = vec![0.0f64; m * b_len];
                let mut coords = Vec::with_capacity(b_len);
                let mut weights = Vec::with_capacity(b_len);
                let mut raw_weights = Vec::with_capacity(b_len);
                let mut host_atoms = Vec::with_capacity(b_len);
                let mut sh_vals = [0.0f64; 10];

                for (g, &idx) in pt_slice.iter().enumerate() {
                    let pt = grid_pts[idx];
                    coords.push(pt.coords);
                    weights.push(pt.weight);
                    raw_weights.push(pt.raw_weight);
                    host_atoms.push(pt.host_atom);
                    let sqrt_w = pt.weight.sqrt();
                    let mut local_a = 0usize;
                    for sh in &cand_shells {
                        let nf = sh.n_functions();
                        eval_shell_at_point(sh, pt.coords, &mut sh_vals[..nf]);
                        for ic in 0..nf {
                            x_mat[(local_a + ic) * b_len + g] = sqrt_w * sh_vals[ic];
                        }
                        local_a += nf;
                    }
                }

                let mut radius_sq = 0.0f64;
                for c in &coords {
                    let dx = c[0] - center[0];
                    let dy = c[1] - center[1];
                    let dz = c[2] - center[2];
                    radius_sq = radius_sq.max(dx * dx + dy * dy + dz * dz);
                }

                Some(CosxSpatialBatch {
                    cand_shell_indices,
                    ao_indices,
                    x_mat,
                    coords,
                    center,
                    radius: radius_sq.sqrt(),
                    weights,
                    raw_weights,
                    host_atoms,
                })
            })
            .collect();

        let total_pts: usize = batches.iter().map(|b| b.coords.len()).sum();

        let s_exact = if let Some(src) = shared {
            src.s_exact.clone()
        } else if n_ao > 0 {
            compute_overlap(basis).data
        } else {
            Vec::new()
        };

        let s_num = if n_ao > 0 && !batches.is_empty() {
            batches
                .par_iter()
                .fold(
                    || vec![0.0f64; n_ao * n_ao],
                    |mut acc, batch| {
                        let m = batch.ao_indices.len();
                        let b = batch.coords.len();
                        let mut sub = vec![0.0f64; m * m];
                        gemm_nt_into(m, m, b, &batch.x_mat, &batch.x_mat, &mut sub);
                        for (i, &mui) in batch.ao_indices.iter().enumerate() {
                            let row = mui * n_ao;
                            let srow = &sub[i * m..(i + 1) * m];
                            for (j, &muj) in batch.ao_indices.iter().enumerate() {
                                acc[row + muj] += srow[j];
                            }
                        }
                        acc
                    },
                )
                .reduce(
                    || vec![0.0f64; n_ao * n_ao],
                    |mut a, b| {
                        for (x, &y) in a.iter_mut().zip(b.iter()) {
                            *x += y;
                        }
                        a
                    },
                )
        } else {
            vec![0.0f64; n_ao * n_ao]
        };

        let (r_fit, overlap_factors) = if n_ao > 0 {
            compute_sym_overlap_fit(&s_exact, &s_num, n_ao)
        } else {
            (Vec::new(), None)
        };

        // Build precomputed significant shell pairs (a >= b) with 3D Hermite tensors
        // (or reuse them verbatim when constructing a secondary multi-grid engine).
        let (pairs, prims, h_coeff, h_nz_offs, h_nz_idx, h_nz_val) = if let Some(src) = shared {
            (
                src.pairs.clone(),
                src.prims.clone(),
                src.h_coeff.clone(),
                src.h_nz_offs.clone(),
                src.h_nz_idx.clone(),
                src.h_nz_val.clone(),
            )
        } else {
        let bounds = shell_pair_bounds(basis);
        let mut pair_specs = Vec::new();
        for a in 0..n_shells {
            for b in 0..=a {
                let schwarz = bounds[a * n_shells + b];
                if schwarz > COSX_PAIR_SCREEN {
                    // Upper bound covering tight-core 3c1e peak (scales ~alpha^1/2 vs Schwarz ~alpha^1/4)
                    pair_specs.push((a, b, schwarz * 16.0));
                }
            }
        }

        struct BuiltPairData {
            shell_a: usize,
            shell_b: usize,
            atom_a: usize,
            atom_b: usize,
            ao_off_a: usize,
            ao_off_b: usize,
            na: usize,
            nb: usize,
            l_sum: usize,
            n_herm: usize,
            pair_bound: f64,
            p_center: [f64; 3],
            p_radius: f64,
            q_multipole: [f64; 7],
            prims: Vec<(f64, [f64; 3], f64, Vec<f64>)>,
        }

        let herm_bound_table: [f64; 84] = {
            let mut tbl = [0.0f64; 84];
            for d in 0..=6usize {
                for t in 0..=d {
                    for u in 0..=(d - t) {
                        let v = d - t - u;
                        tbl[hermite_tuv_idx(t, u, v)] = hermite_r_bound_factor(t, u, v);
                    }
                }
            }
            tbl
        };
        let mut herm_degree = [0usize; 84];
        for d in 0..=6usize {
            let s = (d * (d + 1) * (d + 2)) / 6;
            let e = ((d + 1) * (d + 2) * (d + 3)) / 6;
            for item in &mut herm_degree[s..e] {
                *item = d;
            }
        }

        let mut built_pairs: Vec<BuiltPairData> = pair_specs
            .par_iter()
            .filter_map(|&(a, b, bound)| {
                let sh_a = &basis.shells[a];
                let sh_b = &basis.shells[b];
                let comps_a = sh_a.components();
                let comps_b = sh_b.components();
                let na = comps_a.len();
                let nb = comps_b.len();
                let la = sh_a.shell_type.angular_momentum() as usize;
                let lb = sh_b.shell_type.angular_momentum() as usize;
                let l_sum = la + lb;
                let n_herm = n_hermite_terms(l_sum);
                let stride_t = l_sum + 1;
                let stride_j = lb + 1;

                let mut prim_vec = Vec::new();
                for (pa_idx, pa) in sh_a.primitives.iter().enumerate() {
                    let mut wa = [0.0f64; 10];
                    for (ia, &ca) in comps_a.iter().enumerate() {
                        wa[ia] = pa.coeff * sh_a.primitive_norm_for(pa_idx, ca);
                    }
                    for (pb_idx, pb) in sh_b.primitives.iter().enumerate() {
                        let gp = GaussianPair::new(pa.exponent, sh_a.center, pb.exponent, sh_b.center);
                        if gp.kab < 1e-18 {
                            continue;
                        }
                        let mut wb = [0.0f64; 10];
                        for (ib, &cb) in comps_b.iter().enumerate() {
                            wb[ib] = pb.coeff * sh_b.primitive_norm_for(pb_idx, cb);
                        }
                        let ex = hermite_1d_table(la, lb, gp.pa[0], gp.pb[0], gp.gamma);
                        let ey = hermite_1d_table(la, lb, gp.pa[1], gp.pb[1], gp.gamma);
                        let ez = hermite_1d_table(la, lb, gp.pa[2], gp.pb[2], gp.gamma);
                        let prefac = (2.0 * PI / gp.gamma) * gp.kab;
                        let mut h_tensor = vec![0.0f64; na * nb * n_herm];

                        for (ia, &ca) in comps_a.iter().enumerate() {
                            let row_x = (ca[0] as usize) * stride_j;
                            let row_y = (ca[1] as usize) * stride_j;
                            let row_z = (ca[2] as usize) * stride_j;
                            for (ib, &cb) in comps_b.iter().enumerate() {
                                let w_ab = wa[ia] * wb[ib];
                                let ex_ab = &ex[(row_x + cb[0] as usize) * stride_t..];
                                let ey_ab = &ey[(row_y + cb[1] as usize) * stride_t..];
                                let ez_ab = &ez[(row_z + cb[2] as usize) * stride_t..];
                                let dst = &mut h_tensor[(ia * nb + ib) * n_herm..];
                                for t in 0..=(ca[0] + cb[0]) as usize {
                                    let ext = ex_ab[t];
                                    for u in 0..=(ca[1] + cb[1]) as usize {
                                        let exy = w_ab * ext * ey_ab[u];
                                        for v in 0..=(ca[2] + cb[2]) as usize {
                                            dst[hermite_tuv_idx(t, u, v)] = exy * ez_ab[v];
                                        }
                                    }
                                }
                            }
                        }
                        prim_vec.push((gp.gamma, gp.p, prefac, h_tensor));
                    }
                }
                if prim_vec.is_empty() {
                    return None;
                }
                let mut p_min = [f64::INFINITY; 3];
                let mut p_max = [-f64::INFINITY; 3];
                for &(_, p, _, _) in &prim_vec {
                    for q in 0..3 {
                        p_min[q] = p_min[q].min(p[q]);
                        p_max[q] = p_max[q].max(p[q]);
                    }
                }
                let p_center = [
                    0.5 * (p_min[0] + p_max[0]),
                    0.5 * (p_min[1] + p_max[1]),
                    0.5 * (p_min[2] + p_max[2]),
                ];
                let mut p_r2 = 0.0f64;
                for &(_, p, _, _) in &prim_vec {
                    let dx = p[0] - p_center[0];
                    let dy = p[1] - p_center[1];
                    let dz = p[2] - p_center[2];
                    p_r2 = p_r2.max(dx * dx + dy * dy + dz * dz);
                }
                let mut q_multipole = [f64::INFINITY; 7];
                if l_sum <= 6 {
                    q_multipole = [0.0f64; 7];
                    let nab = na * nb;
                    let mut ab_deg_sum = vec![0.0f64; nab * (l_sum + 1)];
                    for (gamma, _, prefac, ht) in &prim_vec {
                        let scale_g = prefac / gamma.sqrt();
                        for ab in 0..nab {
                            let h_row = &ht[ab * n_herm..(ab + 1) * n_herm];
                            let dst = &mut ab_deg_sum[ab * (l_sum + 1)..(ab + 1) * (l_sum + 1)];
                            for (h, &hv) in h_row.iter().enumerate() {
                                if hv != 0.0 {
                                    dst[herm_degree[h]] += hv.abs() * scale_g * herm_bound_table[h];
                                }
                            }
                        }
                    }
                    for k in 0..=l_sum {
                        let mut mx = 0.0f64;
                        for ab in 0..nab {
                            mx = mx.max(ab_deg_sum[ab * (l_sum + 1) + k]);
                        }
                        q_multipole[k] = mx;
                    }
                }
                let exact_ss_bound = if l_sum == 0 {
                    prim_vec
                        .iter()
                        .map(|&(_, _, prefac, ref ht)| (prefac * ht[0]).abs())
                        .sum()
                } else {
                    let g_max = prim_vec
                        .iter()
                        .map(|&(g, _, _, _)| g)
                        .fold(0.0f64, f64::max);
                    // Schwarz is ~O(alpha^{1/4}) while 3c1e peak is ~O(alpha^{1/2}); scale safely by gamma_max^{1/4}
                    let raw_schwarz = bound / 16.0;
                    raw_schwarz * (3.0 * g_max.powf(0.25)).clamp(3.0, 16.0)
                };
                Some(BuiltPairData {
                    shell_a: a,
                    shell_b: b,
                    atom_a: sh_a.atom_index,
                    atom_b: sh_b.atom_index,
                    ao_off_a: sh_a.ao_offset,
                    ao_off_b: sh_b.ao_offset,
                    na,
                    nb,
                    l_sum,
                    n_herm,
                    pair_bound: bound.min(exact_ss_bound),
                    p_center,
                    p_radius: p_r2.sqrt(),
                    q_multipole,
                    prims: prim_vec,
                })
            })
            .collect();

        built_pairs.sort_unstable_by_key(|bp| {
            let max_nf = bp.na.max(bp.nb);
            let bkt = if bp.l_sum <= 2 && max_nf <= 3 {
                0u8
            } else if bp.l_sum <= 4 && max_nf <= 6 {
                1u8
            } else {
                2u8
            };
            (bkt, bp.shell_a, bp.shell_b)
        });

        let mut pairs = Vec::with_capacity(built_pairs.len());
        let mut prims = Vec::new();
        let mut h_coeff = Vec::new();
        let mut h_nz_offs = Vec::<u32>::new();
        let mut h_nz_idx = Vec::<u8>::new();
        let mut h_nz_val = Vec::<f64>::new();
        let push_sparse_h = |ht: &[f64],
                             nab: usize,
                             n_herm: usize,
                             offs: &mut Vec<u32>,
                             idx: &mut Vec<u8>,
                             val: &mut Vec<f64>|
         -> u32 {
            let row_start = offs.len() as u32;
            for ab in 0..nab {
                offs.push(idx.len() as u32);
                let row = &ht[ab * n_herm..(ab + 1) * n_herm];
                for (h, &v) in row.iter().enumerate() {
                    if v.abs() > 1e-18 {
                        idx.push(h as u8);
                        val.push(v);
                    }
                }
            }
            offs.push(idx.len() as u32);
            row_start
        };
        const SQRT_PI_HALF_INIT: f64 = 0.88622692545275801365_f64;
        let t_pack0 = std::time::Instant::now();
        struct PackedPairLocal {
            pair: CosxShellPair,
            prims: Vec<CosxPrimPair>,
            h_coeff: Vec<f64>,
            h_nz_offs: Vec<u32>,
            h_nz_idx: Vec<u8>,
            h_nz_val: Vec<f64>,
        }
        let locals: Vec<PackedPairLocal> = built_pairs
            .into_par_iter()
            .map(|mut bp| {
                let n_prims = bp.prims.len();
                let nab = bp.na * bp.nb;
                let nab_n_herm = nab * bp.n_herm;
                let build_sparse = bp.l_sum >= 1 && bp.l_sum <= 6 && nab <= 100;
                let one_center_suffix = bp.atom_a == bp.atom_b && build_sparse && n_prims > 1;
                let mut far_nz_starts = vec![u32::MAX; n_prims];
                let mut loc_prims = Vec::with_capacity(n_prims);
                let mut loc_h = Vec::with_capacity(n_prims * nab_n_herm);
                let mut loc_offs = Vec::new();
                let mut loc_idx = Vec::new();
                let mut loc_val = Vec::new();
                if one_center_suffix {
                    bp.prims.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                    let mut suffix = vec![0.0f64; nab_n_herm];
                    let mut acc_per_prim: Vec<Vec<f64>> = vec![Vec::new(); n_prims];
                    for k in (0..n_prims).rev() {
                        let (gamma, _, prefac, ref ht) = bp.prims[k];
                        let sc = SQRT_PI_HALF_INIT * prefac / gamma.sqrt();
                        for idx in 0..nab_n_herm {
                            suffix[idx] += sc * ht[idx];
                        }
                        acc_per_prim[k] = suffix.clone();
                    }
                    for (k, suf_vec) in acc_per_prim.into_iter().enumerate() {
                        far_nz_starts[k] = push_sparse_h(
                            &suf_vec,
                            nab,
                            bp.n_herm,
                            &mut loc_offs,
                            &mut loc_idx,
                            &mut loc_val,
                        );
                    }
                }
                for (k, (gamma, p, prefac, mut ht)) in bp.prims.into_iter().enumerate() {
                    let q_sum = if bp.l_sum <= 6 {
                        let scale_g = prefac.abs() / gamma.sqrt();
                        let mut mx = 0.0f64;
                        for ab in 0..nab {
                            let h_row = &ht[ab * bp.n_herm..(ab + 1) * bp.n_herm];
                            let mut s = 0.0f64;
                            for (h, &hv) in h_row.iter().enumerate() {
                                if hv != 0.0 {
                                    s += hv.abs() * scale_g * herm_bound_table[h];
                                }
                            }
                            if s > mx {
                                mx = s;
                            }
                        }
                        mx
                    } else {
                        f64::INFINITY
                    };
                    let nz_row_start = if build_sparse {
                        push_sparse_h(
                            &ht,
                            nab,
                            bp.n_herm,
                            &mut loc_offs,
                            &mut loc_idx,
                            &mut loc_val,
                        )
                    } else {
                        u32::MAX
                    };
                    let h_offset = loc_h.len();
                    loc_h.append(&mut ht);
                    loc_prims.push(CosxPrimPair {
                        gamma,
                        p,
                        prefac,
                        h_offset,
                        nz_row_start,
                        far_nz_row_start: far_nz_starts[k],
                        q_sum,
                    });
                }
                PackedPairLocal {
                    pair: CosxShellPair {
                        shell_a: bp.shell_a,
                        shell_b: bp.shell_b,
                        atom_a: bp.atom_a,
                        atom_b: bp.atom_b,
                        ao_off_a: bp.ao_off_a,
                        ao_off_b: bp.ao_off_b,
                        na: bp.na,
                        nb: bp.nb,
                        l_sum: bp.l_sum,
                        n_herm: bp.n_herm,
                        pair_bound: bp.pair_bound,
                        p_center: bp.p_center,
                        p_radius: bp.p_radius,
                        q_multipole: bp.q_multipole,
                        prim_start: 0,
                        n_prims,
                    },
                    prims: loc_prims,
                    h_coeff: loc_h,
                    h_nz_offs: loc_offs,
                    h_nz_idx: loc_idx,
                    h_nz_val: loc_val,
                }
            })
            .collect();
        let total_prims: usize = locals.iter().map(|l| l.prims.len()).sum();
        let total_h: usize = locals.iter().map(|l| l.h_coeff.len()).sum();
        let total_offs: usize = locals.iter().map(|l| l.h_nz_offs.len()).sum();
        let total_nz: usize = locals.iter().map(|l| l.h_nz_idx.len()).sum();
        prims.reserve(total_prims);
        h_coeff.reserve(total_h);
        h_nz_offs.reserve(total_offs);
        h_nz_idx.reserve(total_nz);
        h_nz_val.reserve(total_nz);
        for mut loc in locals {
            let prim_base = prims.len();
            let h_base = h_coeff.len();
            let off_base = h_nz_offs.len() as u32;
            let nz_base = h_nz_idx.len() as u32;
            loc.pair.prim_start = prim_base;
            for pp in &mut loc.prims {
                pp.h_offset += h_base;
                if pp.nz_row_start != u32::MAX {
                    pp.nz_row_start += off_base;
                }
                if pp.far_nz_row_start != u32::MAX {
                    pp.far_nz_row_start += off_base;
                }
            }
            for o in &mut loc.h_nz_offs {
                *o += nz_base;
            }
            prims.append(&mut loc.prims);
            h_coeff.append(&mut loc.h_coeff);
            h_nz_offs.append(&mut loc.h_nz_offs);
            h_nz_idx.append(&mut loc.h_nz_idx);
            h_nz_val.append(&mut loc.h_nz_val);
            pairs.push(loc.pair);
        }
        if std::env::var_os("CALCHEM_PROFILE").is_some() {
            eprintln!(
                "[cosx_init_pack] pairs={} prims={} h_mb={:.1} pack_sec={:.3}s",
                pairs.len(),
                prims.len(),
                (h_coeff.len() * 8) as f64 / 1048576.0,
                t_pack0.elapsed().as_secs_f64()
            );
        }
        (pairs, prims, h_coeff, h_nz_offs, h_nz_idx, h_nz_val)
        };
        if std::env::var_os("CALCHEM_PROFILE").is_some() {
            let one_c_pairs = pairs.iter().filter(|p| p.atom_a == p.atom_b).count();
            let one_c_prims: usize = pairs.iter().filter(|p| p.atom_a == p.atom_b).map(|p| p.n_prims).sum();
            let ss_pairs = pairs.iter().filter(|p| p.l_sum == 0).count();
            eprintln!(
                "[cosx_init] n_ao={n_ao} n_shells={n_shells} pts={total_pts} batches={} pairs={} prims={} one_center_pairs={one_c_pairs} one_center_prims={one_c_prims} ss_pairs={ss_pairs}",
                batches.len(),
                pairs.len(),
                prims.len(),
            );
        }

        let gpu_ctx = if use_gpu && n_ao > 0 && total_pts > 0 && !pairs.is_empty() && calchem_cuda::is_cuda_available() {
            let gpu_pairs: Vec<CosxShellPairGpu> = pairs
                .iter()
                .map(|sp| CosxShellPairGpu {
                    pair_bound: sp.pair_bound,
                    p_center: sp.p_center,
                    p_radius: sp.p_radius,
                    q_multipole: sp.q_multipole,
                    ao_off_a: sp.ao_off_a as i32,
                    ao_off_b: sp.ao_off_b as i32,
                    na: sp.na as i32,
                    nb: sp.nb as i32,
                    l_sum: sp.l_sum as i32,
                    prim_start: sp.prim_start as i32,
                    n_prims: sp.n_prims as i32,
                    n_herm: sp.n_herm as i32,
                })
                .collect();
            let gpu_prims: Vec<CosxPrimPairGpu> = prims
                .iter()
                .map(|pp| CosxPrimPairGpu {
                    gamma: pp.gamma,
                    p: pp.p,
                    prefac: pp.prefac,
                    h_offset: pp.h_offset as u64,
                })
                .collect();
            GpuCosxContext::upload(&gpu_pairs, &gpu_prims, &h_coeff, n_ao).map(Arc::new)
        } else {
            None
        };

        let mut gpu_grid_resident = false;
        let mut gpu_grid_resident_df = false;
        if let Some(ref gpu) = gpu_ctx {
            let x_bytes = (n_ao as u128) * (total_pts as u128) * 4;
            if x_bytes > 0 && x_bytes <= (2560u128 << 20) {
                let want_df = x_bytes <= (256u128 << 20);
                let mut flat_coords = Vec::with_capacity(total_pts * 3);
                let mut x_f32 = vec![0.0f32; n_ao * total_pts];
                let mut x_lo_f32 = if want_df { vec![0.0f32; n_ao * total_pts] } else { Vec::new() };
                let mut pt_off = 0usize;
                for batch in &batches {
                    let b_len = batch.coords.len();
                    for c in &batch.coords {
                        flat_coords.extend_from_slice(c);
                    }
                    for (local_i, &mu) in batch.ao_indices.iter().enumerate() {
                        let src = &batch.x_mat[local_i * b_len..(local_i + 1) * b_len];
                        let dst = &mut x_f32[mu * total_pts + pt_off..mu * total_pts + pt_off + b_len];
                        if want_df {
                            let dst_lo = &mut x_lo_f32[mu * total_pts + pt_off..mu * total_pts + pt_off + b_len];
                            for ((d, d_lo), &s) in dst.iter_mut().zip(dst_lo.iter_mut()).zip(src.iter()) {
                                let hi = s as f32;
                                *d = hi;
                                *d_lo = (s - hi as f64) as f32;
                            }
                        } else {
                            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                                *d = s as f32;
                            }
                        }
                    }
                    pt_off += b_len;
                }
                gpu_grid_resident = gpu.upload_grid_x(&flat_coords, &x_f32, total_pts);
                if gpu_grid_resident && want_df {
                    gpu_grid_resident_df = gpu.upload_grid_x_lo(&x_lo_f32, total_pts);
                }
            }
        }

        let shell_ao_ranges: Vec<(usize, usize)> = ao_shells
            .iter()
            .map(|sh| (sh.ao_offset, sh.n_functions()))
            .collect();

        Self {
            inner: Arc::new(CosxEngineInner {
                n_ao,
                n_shells,
                shell_ao_ranges,
                use_gpu,
                batches,
                total_pts,
                pairs,
                prims,
                h_coeff,
                h_nz_offs,
                h_nz_idx,
                h_nz_val,
                s_exact,
                s_num,
                overlap_factors,
                r_fit,
                gpu_ctx,
                gpu_grid_resident,
                gpu_grid_resident_df,
                gpu_kernel_invocations: AtomicUsize::new(0),
                gpu_fallback_invocations: AtomicUsize::new(0),
            }),
        }
    }

    pub fn n_points(&self) -> usize {
        self.inner.total_pts
    }

    pub fn overlap_fitting_matrix(&self) -> &[f64] {
        &self.inner.r_fit
    }

    pub fn numerical_overlap(&self) -> &[f64] {
        &self.inner.s_num
    }

    pub fn exact_overlap(&self) -> &[f64] {
        &self.inner.s_exact
    }

    pub fn gpu_kernel_invocations(&self) -> usize {
        self.inner.gpu_kernel_invocations.load(Ordering::Relaxed)
    }

    pub fn gpu_fallback_invocations(&self) -> usize {
        self.inner.gpu_fallback_invocations.load(Ordering::Relaxed)
    }

    /// Computes the semi-numerical `RIJCOSX` approximation to the imaginary GIAO 2e skeleton
    /// Coulomb (`J_tilde`) and exchange (`K_tilde`) derivative matrix triples on GPU.
    /// Returns `None` if GPU COSX context is unavailable (caller falls back to exact 4c).
    pub fn build_giao_2e_jk_rijcosx(
        &self,
        basis: &BasisSet,
        p_tot: &Matrix2D,
        rij: Option<&crate::density_fitting::RiJEngine>,
        omega: Option<f64>,
        thresh: f64,
    ) -> Option<([Matrix2D; 3], [Matrix2D; 3])> {
        let gpu = self.inner.gpu_ctx.as_ref()?;
        let n = self.inner.n_ao;
        if n == 0 || self.inner.batches.is_empty() || self.inner.pairs.is_empty() {
            return None;
        }
        let mut ao_centers = vec![[0.0f64; 3]; n];
        for sh in &basis.shells {
            for ia in 0..sh.n_functions() {
                ao_centers[sh.ao_offset + ia] = sh.center;
            }
        }

        // 1) Coulomb J_tilde via exact analytic 3-center RI-J GIAO dipole (zero COSX grid error!)
        let mut j_mats = [
            Matrix2D::zeros(n, n),
            Matrix2D::zeros(n, n),
            Matrix2D::zeros(n, n),
        ];
        if omega.is_none() {
            let rij_eng = rij?;
            j_mats = rij_eng.compute_giao_j_tilde_ri(basis, p_tot)?;
        }

        // 2) Exchange K_tilde via 4-vector fused GPU 3c1e batch contraction
        //    F[0] = P * X, F[k+1] = P * (R_k * X)  (k = x, y, z)
        let v_c = 4usize;
        let nn = n * n;
        let max_pts_by_mem = ((256usize << 20) / (n.saturating_mul(16).saturating_mul(v_c) + 24).max(1))
            .clamp(256, 16384);
        let mut k_half = vec![0.0f64; 3 * nn];
        let mut flat_coords = Vec::<f64>::new();
        let mut f_chunk = Vec::<f64>::new();
        let mut g_chunk = Vec::<f64>::new();
        let mut ao_max = Vec::<f64>::new();
        let mut batch_pt_offsets = Vec::<usize>::new();

        let mut b_idx = 0usize;
        while b_idx < self.inner.batches.len() {
            let start_b = b_idx;
            let mut chunk_pts = 0usize;
            while b_idx < self.inner.batches.len() {
                let add_pts = self.inner.batches[b_idx].coords.len();
                if chunk_pts > 0 && chunk_pts + add_pts > max_pts_by_mem {
                    break;
                }
                chunk_pts += add_pts;
                b_idx += 1;
            }
            let batch_slice = &self.inner.batches[start_b..b_idx];
            let batch_f_mats: Vec<[Vec<f64>; 4]> = batch_slice
                .par_iter()
                .map_init(
                    || (Vec::<f64>::new(), Vec::<f64>::new()),
                    |(p_sub, x_r), batch| {
                        let m = batch.ao_indices.len();
                        let b_len = batch.coords.len();
                        p_sub.resize(n * m, 0.0);
                        for row in 0..n {
                            let src = &p_tot.data[row * n..(row + 1) * n];
                            let dst = &mut p_sub[row * m..(row + 1) * m];
                            for (j, &mu) in batch.ao_indices.iter().enumerate() {
                                dst[j] = src[mu];
                            }
                        }
                        let mut f0 = vec![0.0f64; n * b_len];
                        gemm_nn_into(n, b_len, m, p_sub, &batch.x_mat, &mut f0);
                        let mut fx = vec![0.0f64; n * b_len];
                        let mut fy = vec![0.0f64; n * b_len];
                        let mut fz = vec![0.0f64; n * b_len];
                        x_r.resize(m * b_len, 0.0);
                        for (axis, out_f) in [&mut fx, &mut fy, &mut fz].into_iter().enumerate() {
                            for (j, &mu) in batch.ao_indices.iter().enumerate() {
                                let rv = ao_centers[mu][axis];
                                let src = &batch.x_mat[j * b_len..(j + 1) * b_len];
                                let dst = &mut x_r[j * b_len..(j + 1) * b_len];
                                for g in 0..b_len {
                                    dst[g] = rv * src[g];
                                }
                            }
                            gemm_nn_into(n, b_len, m, p_sub, x_r, out_f);
                        }
                        [f0, fx, fy, fz]
                    },
                )
                .collect();

            let vec_elems = n * chunk_pts;
            flat_coords.clear();
            flat_coords.reserve(chunk_pts * 3);
            f_chunk.resize(v_c * vec_elems, 0.0);
            batch_pt_offsets.clear();
            batch_pt_offsets.reserve(batch_slice.len());

            let mut pt_off = 0usize;
            for (batch, f_arr) in batch_slice.iter().zip(batch_f_mats.iter()) {
                let b_len = batch.coords.len();
                batch_pt_offsets.push(pt_off);
                for c in &batch.coords {
                    flat_coords.extend_from_slice(c);
                }
                for (vi, fv) in f_arr.iter().enumerate() {
                    let v_base = vi * vec_elems;
                    for row in 0..n {
                        let dst_off = v_base + row * chunk_pts + pt_off;
                        f_chunk[dst_off..dst_off + b_len]
                            .copy_from_slice(&fv[row * b_len..(row + 1) * b_len]);
                    }
                }
                pt_off += b_len;
            }

            ao_max.resize(n, 0.0);
            ao_max.par_iter_mut().enumerate().for_each(|(row, dst)| {
                let mut mx = 0.0f64;
                for vi in 0..v_c {
                    let base = vi * vec_elems + row * chunk_pts;
                    for &val in &f_chunk[base..base + chunk_pts] {
                        let a = val.abs();
                        if a > mx {
                            mx = a;
                        }
                    }
                }
                *dst = mx;
            });

            g_chunk.resize(v_c * vec_elems, 0.0);
            let ok_gpu = gpu.contract_chunk_batch(
                &flat_coords,
                &f_chunk,
                &ao_max,
                &mut g_chunk,
                chunk_pts,
                v_c,
                omega,
                thresh,
            );
            if !ok_gpu {
                self.inner.gpu_fallback_invocations.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            self.inner.gpu_kernel_invocations.fetch_add(1, Ordering::Relaxed);

            let kh_chunk = batch_slice
                .par_iter()
                .zip(batch_pt_offsets.par_iter())
                .fold(
                    || vec![0.0f64; 3 * nn],
                    |mut kh_loc, (batch, &off)| {
                        let m = batch.ao_indices.len();
                        let b_len = batch.coords.len();
                        if m == 0 || b_len == 0 {
                            return kh_loc;
                        }
                        let mut g_b = [
                            vec![0.0f64; n * b_len],
                            vec![0.0f64; n * b_len],
                            vec![0.0f64; n * b_len],
                            vec![0.0f64; n * b_len],
                        ];
                        for vi in 0..4 {
                            let v_base = vi * vec_elems;
                            for row in 0..n {
                                let src_off = v_base + row * chunk_pts + off;
                                g_b[vi][row * b_len..(row + 1) * b_len]
                                    .copy_from_slice(&g_chunk[src_off..src_off + b_len]);
                            }
                        }
                        let mut xr = [
                            vec![0.0f64; m * b_len],
                            vec![0.0f64; m * b_len],
                            vec![0.0f64; m * b_len],
                        ];
                        for k in 0..3 {
                            for ia in 0..m {
                                let src = &batch.x_mat[ia * b_len..(ia + 1) * b_len];
                                let dst = &mut xr[k][ia * b_len..(ia + 1) * b_len];
                                for g in 0..b_len {
                                    dst[g] = src[g] * batch.coords[g][k];
                                }
                            }
                        }
                        let mut t0 = [vec![0.0f64; m * n], vec![0.0f64; m * n], vec![0.0f64; m * n]];
                        for k in 0..3 {
                            gemm_nt_into(m, n, b_len, &xr[k], &g_b[0], &mut t0[k]);
                        }
                        let mut t1_21 = vec![0.0f64; m * n];
                        let mut t1_12 = vec![0.0f64; m * n];
                        let mut t1_02 = vec![0.0f64; m * n];
                        let mut t1_20 = vec![0.0f64; m * n];
                        let mut t1_10 = vec![0.0f64; m * n];
                        let mut t1_01 = vec![0.0f64; m * n];
                        gemm_nt_into(m, n, b_len, &xr[2], &g_b[2], &mut t1_21);
                        gemm_nt_into(m, n, b_len, &xr[1], &g_b[3], &mut t1_12);
                        gemm_nt_into(m, n, b_len, &xr[0], &g_b[3], &mut t1_02);
                        gemm_nt_into(m, n, b_len, &xr[2], &g_b[1], &mut t1_20);
                        gemm_nt_into(m, n, b_len, &xr[1], &g_b[1], &mut t1_10);
                        gemm_nt_into(m, n, b_len, &xr[0], &g_b[2], &mut t1_01);

                        for ia in 0..m {
                            let mu = batch.ao_indices[ia];
                            let rm = ao_centers[mu];
                            let r_off = ia * n;
                            let d0 = mu * n;
                            let d1 = nn + mu * n;
                            let d2 = 2 * nn + mu * n;
                            for lam in 0..n {
                                let i = r_off + lam;
                                kh_loc[d0 + lam] += 0.5 * (rm[1] * t0[2][i] - rm[2] * t0[1][i] - t1_21[i] + t1_12[i]);
                                kh_loc[d1 + lam] += 0.5 * (rm[2] * t0[0][i] - rm[0] * t0[2][i] - t1_02[i] + t1_20[i]);
                                kh_loc[d2 + lam] += 0.5 * (rm[0] * t0[1][i] - rm[1] * t0[0][i] - t1_10[i] + t1_01[i]);
                            }
                        }
                        kh_loc
                    },
                )
                .reduce(
                    || vec![0.0f64; 3 * nn],
                    |mut a, b| {
                        for i in 0..a.len() {
                            a[i] += b[i];
                        }
                        a
                    },
                );
            for i in 0..k_half.len() {
                k_half[i] += kh_chunk[i];
            }
        }

        let mut k_mats = [
            Matrix2D::zeros(n, n),
            Matrix2D::zeros(n, n),
            Matrix2D::zeros(n, n),
        ];
        for q in 0..3 {
            let off = q * nn;
            for i in 0..n {
                for j in 0..n {
                    k_mats[q].set(i, j, k_half[off + i * n + j] - k_half[off + j * n + i]);
                }
            }
        }
        Some((j_mats, k_mats))
    }

    /// Shared CPU 3c1e batch contraction across `1..=K` spin/vector channels using
    /// spatial bounding-sphere screening, zero-alloc stack buffering, and 16-point SIMD MD kernels
    /// with optional fused standard + long-range (`std_weight`, `lr_weight`, `omega`) evaluation.
    #[allow(clippy::too_many_arguments)]
    fn contract_a_cpu_chunk_slices(
        &self,
        box_center: [f64; 3],
        box_radius: f64,
        coords: &[[f64; 3]],
        f_spins: &[&[f64]],
        g_spins: &mut [&mut [f64]],
        std_weight: f64,
        lr_weight: f64,
        omega: Option<f64>,
        thresh: f64,
    ) {
        let n_spins = f_spins.len();
        debug_assert_eq!(n_spins, g_spins.len());
        let b_len = coords.len();
        for g_out in g_spins.iter_mut() {
            g_out.fill(0.0);
        }
        let lr_omega = if lr_weight != 0.0 {
            omega.filter(|w| w.abs() > 1e-12)
        } else {
            None
        };
        let has_std = std_weight != 0.0;
        if b_len == 0 || self.inner.pairs.is_empty() || n_spins == 0 || (!has_std && lr_omega.is_none()) {
            return;
        }
        let w_abs_sum = std_weight.abs() + if lr_omega.is_some() { lr_weight.abs() } else { 0.0 };
        let do_prof_detail = std::env::var_os("CALCHEM_PROFILE_DETAIL").is_some();
        let t_fmax0 = if do_prof_detail { Some(std::time::Instant::now()) } else { None };
        let mut prof_pairs_eval = 0usize;
        let mut prof_prims_eval = 0usize;
        let mut prof_pts_eval = 0usize;
        let mut prof_ss_ns = 0u64;
        let mut prof_md_ns = 0u64;
        let mut prof_fg_ns = 0u64;

        // O(n_shells * b_len) per-point shell max |F| so each pair skips points in 2 loads.
        // For multi-spin batches (TD-DFT), also track per-spin shell maxima so inactive vectors skip.
        let mut sh_f_max = vec![0.0f64; self.inner.n_shells];
        let mut sh_pt_fmax = vec![0.0f64; self.inner.n_shells * b_len];
        let mut sh_f_max_spin = if n_spins > 1 {
            vec![0.0f64; n_spins * self.inner.n_shells]
        } else {
            Vec::new()
        };
        for (sh_idx, &(ao_off, nf)) in self.inner.shell_ao_ranges.iter().enumerate() {
            let pt_dst = &mut sh_pt_fmax[sh_idx * b_len..(sh_idx + 1) * b_len];
            for (s, &f_in) in f_spins.iter().enumerate() {
                let mut smx = 0.0f64;
                for ic in 0..nf {
                    let row = &f_in[(ao_off + ic) * b_len..(ao_off + ic + 1) * b_len];
                    for g in 0..b_len {
                        let av = row[g].abs();
                        if av > pt_dst[g] {
                            pt_dst[g] = av;
                        }
                        if av > smx {
                            smx = av;
                        }
                    }
                }
                if n_spins > 1 {
                    sh_f_max_spin[s * self.inner.n_shells + sh_idx] = smx;
                }
            }
            let mut mx = 0.0f64;
            for &v in pt_dst.iter() {
                if v > mx {
                    mx = v;
                }
            }
            sh_f_max[sh_idx] = mx;
        }

        let mut act_g: Vec<usize> = Vec::with_capacity(b_len);
        let mut spin_active = vec![true; n_spins];
        let mut a_soa = [[0.0f64; 16]; 100];
        let mut r_buf = [0.0f64; 220];
        let mut r_mat: Vec<f64> = Vec::new();
        let mut a_tmp: Vec<f64> = Vec::new();
        let mut a_mat: Vec<f64> = Vec::new();

        #[cfg(target_arch = "x86_64")]
        let use_avx512 = std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("fma");
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = !use_avx512 && std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
        let boys_tbl = crate::boys::boys_table_16_ref();
        let prof_fmax_ns = t_fmax0.map(|t| t.elapsed().as_nanos() as u64).unwrap_or(0);

        for sp in &self.inner.pairs {
            let chunk_fmax = sh_f_max[sp.shell_a].max(sh_f_max[sp.shell_b]);
            if w_abs_sum * sp.pair_bound * chunk_fmax < thresh {
                continue;
            }
            let eff_bound = sp.effective_bound(box_center, box_radius);
            if w_abs_sum * eff_bound * chunk_fmax < thresh {
                continue;
            }

            let off_a = sp.ao_off_a;
            let off_b = sp.ao_off_b;
            let off_diag = off_a != off_b;
            let na = sp.na;
            let nb = sp.nb;
            let n_herm = sp.n_herm;
            let prim_slice = &self.inner.prims[sp.prim_start..sp.prim_start + sp.n_prims];

            act_g.clear();
            let eff_w_bound = w_abs_sum * eff_bound;
            let pt_cutoff = thresh / eff_w_bound.max(1e-300);
            let sa_row = &sh_pt_fmax[sp.shell_a * b_len..(sp.shell_a + 1) * b_len];
            if sp.shell_a != sp.shell_b {
                let sb_row = &sh_pt_fmax[sp.shell_b * b_len..(sp.shell_b + 1) * b_len];
                for g in 0..b_len {
                    if sa_row[g] >= pt_cutoff || sb_row[g] >= pt_cutoff {
                        act_g.push(g);
                    }
                }
            } else {
                for g in 0..b_len {
                    if sa_row[g] >= pt_cutoff {
                        act_g.push(g);
                    }
                }
            }
            let n_act = act_g.len();
            if n_act == 0 {
                continue;
            }
            if n_spins > 1 {
                let mut any_spin = false;
                for s in 0..n_spins {
                    let base_s = s * self.inner.n_shells;
                    let sfmax = sh_f_max_spin[base_s + sp.shell_a].max(sh_f_max_spin[base_s + sp.shell_b]);
                    let act = eff_w_bound * sfmax >= thresh;
                    spin_active[s] = act;
                    any_spin |= act;
                }
                if !any_spin {
                    continue;
                }
            }
            let full_batch = n_act == b_len;
            let pair_pt_cutoff = if w_abs_sum * chunk_fmax > 0.0 {
                ((thresh * 0.4) / (w_abs_sum * chunk_fmax)).min(1e100)
            } else {
                0.0
            };
            let pt_cutoff_sq = pair_pt_cutoff * pair_pt_cutoff;
            if do_prof_detail {
                prof_pairs_eval += 1;
                prof_prims_eval += prim_slice.len();
                prof_pts_eval += n_act;
            }

            if sp.l_sum == 0 {
                let t_ss0 = if do_prof_detail { Some(std::time::Instant::now()) } else { None };
                let mut boys_soa = [[0.0f64; 16]; 1];
                let mut ts = [0.0f64; 16];
                let mut pts = [[0.0f64; 3]; 16];
                for blk_start in (0..n_act).step_by(16) {
                    let blk_end = (blk_start + 16).min(n_act);
                    let chunk = blk_end - blk_start;
                    if full_batch {
                        pts[..chunk].copy_from_slice(&coords[blk_start..blk_end]);
                    } else {
                        for c in 0..chunk {
                            pts[c] = coords[act_g[blk_start + c]];
                        }
                    }
                    for c in chunk..16 {
                        pts[c] = pts[0];
                    }
                    let mut vals = [0.0f64; 16];
                    #[cfg(target_arch = "x86_64")]
                    if use_avx512 {
                        unsafe {
                            eval_ss_block16_avx512(
                                prim_slice,
                                &self.inner.h_coeff,
                                &pts,
                                has_std,
                                std_weight,
                                lr_omega,
                                lr_weight,
                                pt_cutoff_sq,
                                boys_tbl,
                                &mut vals,
                            );
                        }
                    } else {
                        for pr in prim_slice {
                            let w_h = pr.prefac * self.inner.h_coeff[pr.h_offset];
                            let mut pc2 = [0.0f64; 16];
                            for c in 0..16 {
                                let dx = pr.p[0] - pts[c][0];
                                let dy = pr.p[1] - pts[c][1];
                                let dz = pr.p[2] - pts[c][2];
                                pc2[c] = dx * dx + dy * dy + dz * dz;
                            }
                            if has_std {
                                for c in 0..16 {
                                    ts[c] = pr.gamma * pc2[c];
                                }
                                boys_batch_16(0, &ts, &mut boys_soa);
                                let sc = std_weight * w_h;
                                for c in 0..16 {
                                    vals[c] += sc * boys_soa[0][c];
                                }
                            }
                            if let Some(w) = lr_omega {
                                let th = w / (w * w + pr.gamma).sqrt();
                                let g_lr = pr.gamma * th * th;
                                for c in 0..16 {
                                    ts[c] = g_lr * pc2[c];
                                }
                                boys_batch_16(0, &ts, &mut boys_soa);
                                let sc = lr_weight * w_h * th;
                                for c in 0..16 {
                                    vals[c] += sc * boys_soa[0][c];
                                }
                            }
                        }
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    for pr in prim_slice {
                        let w_h = pr.prefac * self.inner.h_coeff[pr.h_offset];
                        let mut pc2 = [0.0f64; 16];
                        for c in 0..16 {
                            let dx = pr.p[0] - pts[c][0];
                            let dy = pr.p[1] - pts[c][1];
                            let dz = pr.p[2] - pts[c][2];
                            pc2[c] = dx * dx + dy * dy + dz * dz;
                        }
                        if has_std {
                            for c in 0..16 {
                                ts[c] = pr.gamma * pc2[c];
                            }
                            boys_batch_16(0, &ts, &mut boys_soa);
                            let sc = std_weight * w_h;
                            for c in 0..16 {
                                vals[c] += sc * boys_soa[0][c];
                            }
                        }
                        if let Some(w) = lr_omega {
                            let th = w / (w * w + pr.gamma).sqrt();
                            let g_lr = pr.gamma * th * th;
                            for c in 0..16 {
                                ts[c] = g_lr * pc2[c];
                            }
                            boys_batch_16(0, &ts, &mut boys_soa);
                            let sc = lr_weight * w_h * th;
                            for c in 0..16 {
                                vals[c] += sc * boys_soa[0][c];
                            }
                        }
                    }
                    for s in 0..n_spins {
                        if !spin_active[s] {
                            continue;
                        }
                        let fa_row = &f_spins[s][off_a * b_len..];
                        if off_diag {
                            let fb_row = &f_spins[s][off_b * b_len..];
                            let g_out = &mut *g_spins[s];
                            if full_batch {
                                for c in 0..chunk {
                                    let g = blk_start + c;
                                    let a_val = vals[c];
                                    let fa0 = fa_row[g];
                                    let fb0 = fb_row[g];
                                    g_out[off_a * b_len + g] += a_val * fb0;
                                    g_out[off_b * b_len + g] += a_val * fa0;
                                }
                            } else {
                                for c in 0..chunk {
                                    let g = act_g[blk_start + c];
                                    let a_val = vals[c];
                                    let fa0 = fa_row[g];
                                    let fb0 = fb_row[g];
                                    g_out[off_a * b_len + g] += a_val * fb0;
                                    g_out[off_b * b_len + g] += a_val * fa0;
                                }
                            }
                        } else {
                            let g_out = &mut g_spins[s][off_a * b_len..];
                            if full_batch {
                                for c in 0..chunk {
                                    let g = blk_start + c;
                                    g_out[g] += vals[c] * fa_row[g];
                                }
                            } else {
                                for c in 0..chunk {
                                    let g = act_g[blk_start + c];
                                    g_out[g] += vals[c] * fa_row[g];
                                }
                            }
                        }
                    }
                }
                if let Some(t) = t_ss0 {
                    prof_ss_ns += t.elapsed().as_nanos() as u64;
                }
                continue;
            }

            let nab = na * nb;
            if sp.l_sum <= 6 && nab <= 100 {
                let mut pts = [[0.0f64; 3]; 16];
                let mut fa_blk = [[0.0f64; 16]; 10];
                let mut fb_blk = [[0.0f64; 16]; 10];
                for blk_start in (0..n_act).step_by(16) {
                    let t_md0 = if do_prof_detail { Some(std::time::Instant::now()) } else { None };
                    let blk_end = (blk_start + 16).min(n_act);
                    let chunk = blk_end - blk_start;
                    if full_batch {
                        pts[..chunk].copy_from_slice(&coords[blk_start..blk_end]);
                    } else {
                        for c in 0..chunk {
                            pts[c] = coords[act_g[blk_start + c]];
                        }
                    }
                    for c in chunk..16 {
                        pts[c] = pts[0];
                    }

                    #[cfg(target_arch = "x86_64")]
                    {
                        if use_avx512 {
                            unsafe {
                                eval_md_and_accum_a_block16_avx512(
                                    sp.l_sum,
                                    nab,
                                    n_herm,
                                    prim_slice,
                                    &self.inner.h_nz_offs,
                                    &self.inner.h_nz_idx,
                                    &self.inner.h_nz_val,
                                    &pts,
                                    std_weight,
                                    lr_weight,
                                    lr_omega,
                                    pt_cutoff_sq,
                                    boys_tbl,
                                    &mut a_soa[..nab],
                                );
                            }
                        } else if use_avx2 {
                            unsafe {
                                eval_md_and_accum_a_block16_avx2(
                                    sp.l_sum,
                                    nab,
                                    n_herm,
                                    prim_slice,
                                    &self.inner.h_nz_offs,
                                    &self.inner.h_nz_idx,
                                    &self.inner.h_nz_val,
                                    &pts,
                                    std_weight,
                                    lr_weight,
                                    lr_omega,
                                    pt_cutoff_sq,
                                    &mut a_soa[..nab],
                                );
                            }
                        } else {
                            eval_md_and_accum_a_block16_core(
                                sp.l_sum,
                                nab,
                                n_herm,
                                prim_slice,
                                &self.inner.h_nz_offs,
                                &self.inner.h_nz_idx,
                                &self.inner.h_nz_val,
                                &pts,
                                std_weight,
                                lr_weight,
                                lr_omega,
                                pt_cutoff_sq,
                                &mut a_soa[..nab],
                            );
                        }
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    {
                        eval_md_and_accum_a_block16_core(
                            sp.l_sum,
                            nab,
                            n_herm,
                            prim_slice,
                            &self.inner.h_nz_offs,
                            &self.inner.h_nz_idx,
                            &self.inner.h_nz_val,
                            &pts,
                            std_weight,
                            lr_weight,
                            lr_omega,
                            pt_cutoff_sq,
                            &mut a_soa[..nab],
                        );
                    }

                    let t_fg0 = if do_prof_detail {
                        if let Some(t) = t_md0 {
                            prof_md_ns += t.elapsed().as_nanos() as u64;
                        }
                        Some(std::time::Instant::now())
                    } else {
                        None
                    };

                    #[cfg(target_arch = "x86_64")]
                    if use_avx512 {
                        unsafe {
                            accum_fg_block16_avx512(
                                na, nb, off_a, off_b, off_diag, full_batch, b_len, blk_start, chunk,
                                &act_g, &a_soa[..nab], f_spins, g_spins, &spin_active, &mut fa_blk, &mut fb_blk,
                            );
                        }
                    } else {
                        accum_fg_block16_core(
                            na, nb, off_a, off_b, off_diag, full_batch, b_len, blk_start, chunk,
                            &act_g, &a_soa[..nab], f_spins, g_spins, &spin_active, &mut fa_blk, &mut fb_blk,
                        );
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    accum_fg_block16_core(
                        na, nb, off_a, off_b, off_diag, full_batch, b_len, blk_start, chunk,
                        &act_g, &a_soa[..nab], f_spins, g_spins, &spin_active, &mut fa_blk, &mut fb_blk,
                    );
                    if let Some(t) = t_fg0 {
                        prof_fg_ns += t.elapsed().as_nanos() as u64;
                    }
                }
                continue;
            }

            // General fallback for l_sum > 6 (g/h+ shells)
            r_mat.resize(n_herm * n_act, 0.0);
            a_tmp.resize(nab * n_act, 0.0);
            a_mat.resize(nab * n_act, 0.0);
            a_mat.fill(0.0);
            let mut r_lr_tmp = [0.0f64; 220];

            for pr in prim_slice {
                for (k, &g) in act_g.iter().enumerate() {
                    let pt_c = coords[g];
                    let pc = [
                        pr.p[0] - pt_c[0],
                        pr.p[1] - pt_c[1],
                        pr.p[2] - pt_c[2],
                    ];
                    if has_std {
                        eval_md_r0(sp.l_sum, pr.gamma, pr.prefac * std_weight, pc, None, &mut r_buf[..n_herm]);
                    } else {
                        r_buf[..n_herm].fill(0.0);
                    }
                    if let Some(w) = lr_omega {
                        eval_md_r0(sp.l_sum, pr.gamma, pr.prefac * lr_weight, pc, Some(w), &mut r_lr_tmp[..n_herm]);
                        for u in 0..n_herm {
                            r_buf[u] += r_lr_tmp[u];
                        }
                    }
                    for u in 0..n_herm {
                        r_mat[u * n_act + k] = r_buf[u];
                    }
                }
                let hc_base = &self.inner.h_coeff[pr.h_offset..pr.h_offset + nab * n_herm];
                gemm_nn_into(nab, n_act, n_herm, hc_base, &r_mat, &mut a_tmp);
                for (dst, &src) in a_mat.iter_mut().zip(a_tmp.iter()) {
                    *dst += src;
                }
            }

            for s in 0..n_spins {
                let f_in = f_spins[s];
                let g_out = &mut *g_spins[s];
                if off_diag {
                    for ia in 0..na {
                        let g_row_a = &mut g_out[(off_a + ia) * b_len..(off_a + ia + 1) * b_len];
                        for ib in 0..nb {
                            let a_row = &a_mat[(ia * nb + ib) * n_act..(ia * nb + ib + 1) * n_act];
                            let f_row_b = &f_in[(off_b + ib) * b_len..(off_b + ib + 1) * b_len];
                            for (k, &g) in act_g.iter().enumerate() {
                                g_row_a[g] += a_row[k] * f_row_b[g];
                            }
                        }
                    }
                    for ib in 0..nb {
                        let g_row_b = &mut g_out[(off_b + ib) * b_len..(off_b + ib + 1) * b_len];
                        for ia in 0..na {
                            let a_row = &a_mat[(ia * nb + ib) * n_act..(ia * nb + ib + 1) * n_act];
                            let f_row_a = &f_in[(off_a + ia) * b_len..(off_a + ia + 1) * b_len];
                            for (k, &g) in act_g.iter().enumerate() {
                                g_row_b[g] += a_row[k] * f_row_a[g];
                            }
                        }
                    }
                } else {
                    for ia in 0..na {
                        let g_row_a = &mut g_out[(off_a + ia) * b_len..(off_a + ia + 1) * b_len];
                        for ib in 0..nb {
                            let a_row = &a_mat[(ia * nb + ib) * n_act..(ia * nb + ib + 1) * n_act];
                            let f_row_b = &f_in[(off_a + ib) * b_len..(off_a + ib + 1) * b_len];
                            for (k, &g) in act_g.iter().enumerate() {
                                g_row_a[g] += a_row[k] * f_row_b[g];
                            }
                        }
                    }
                }
            }
        }
        if do_prof_detail && prof_pairs_eval > 0 {
            static PRINT_CNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            if PRINT_CNT.fetch_add(1, Ordering::Relaxed) < 8 {
                eprintln!(
                    "[cosx_chunk_detail] b_len={} n_spins={} pairs={}/{} prims={} pts_eval={} fmax={:.3}ms ss={:.3}ms md={:.3}ms fg={:.3}ms",
                    b_len,
                    n_spins,
                    prof_pairs_eval,
                    self.inner.pairs.len(),
                    prof_prims_eval,
                    prof_pts_eval,
                    prof_fmax_ns as f64 * 1e-6,
                    prof_ss_ns as f64 * 1e-6,
                    prof_md_ns as f64 * 1e-6,
                    prof_fg_ns as f64 * 1e-6,
                );
            }
        }
    }

    fn contract_a_cpu_chunk(
        &self,
        box_center: [f64; 3],
        box_radius: f64,
        coords: &[[f64; 3]],
        f_in: &[f64],
        g_out: &mut [f64],
        omega: Option<f64>,
        thresh: f64,
    ) {
        let (std_w, lr_w) = if omega.is_some() { (0.0, 1.0) } else { (1.0, 0.0) };
        self.contract_a_cpu_chunk_slices(
            box_center,
            box_radius,
            coords,
            &[f_in],
            &mut [g_out],
            std_w,
            lr_w,
            omega,
            thresh,
        );
    }

    #[allow(dead_code)]
    fn contract_a_cpu_chunk_pair(
        &self,
        box_center: [f64; 3],
        box_radius: f64,
        coords: &[[f64; 3]],
        fa_in: &[f64],
        fb_in: &[f64],
        ga_out: &mut [f64],
        gb_out: &mut [f64],
        omega: Option<f64>,
        thresh: f64,
    ) {
        let (std_w, lr_w) = if omega.is_some() { (0.0, 1.0) } else { (1.0, 0.0) };
        self.contract_a_cpu_chunk_slices(
            box_center,
            box_radius,
            coords,
            &[fa_in, fb_in],
            &mut [ga_out, gb_out],
            std_w,
            lr_w,
            omega,
            thresh,
        );
    }

    fn finalize_cosx_k(&self, k_hat: &[f64]) -> Vec<f64> {
        self.finalize_cosx_k_general(k_hat, false)
    }

    fn finalize_cosx_k_general(&self, k_hat: &[f64], is_anti: bool) -> Vec<f64> {
        let n = self.inner.n_ao;
        let mut k_bar = vec![0.0f64; n * n];
        gemm_nt_into(n, n, n, k_hat, &self.inner.r_fit, &mut k_bar);
        let mut k_out = vec![0.0f64; n * n];
        if is_anti {
            for i in 0..n {
                k_out[i * n + i] = 0.0;
                for j in 0..i {
                    let v = 0.5 * (k_bar[i * n + j] - k_bar[j * n + i]);
                    k_out[i * n + j] = v;
                    k_out[j * n + i] = -v;
                }
            }
        } else {
            for i in 0..n {
                for j in 0..=i {
                    let v = 0.5 * (k_bar[i * n + j] + k_bar[j * n + i]);
                    k_out[i * n + j] = v;
                    k_out[j * n + i] = v;
                }
            }
        }
        k_out
    }

    #[allow(clippy::too_many_arguments)]
    fn build_k_cpu_batches_multi_weighted(
        &self,
        batches: &[CosxSpatialBatch],
        m_eff_list: &[Vec<f64>],
        std_weight: f64,
        lr_weight: f64,
        omega: Option<f64>,
        thresh: f64,
    ) -> Vec<Vec<f64>> {
        let n = self.inner.n_ao;
        let n_vecs = m_eff_list.len();
        if n_vecs == 0 || n == 0 {
            return vec![vec![0.0f64; n * n]; n_vecs];
        }
        let workers = rayon::current_num_threads().max(1);
        let n_tasks = (workers * 2).min(batches.len()).max(1);
        (0..n_tasks)
            .into_par_iter()
            .map(|tid| {
                let mut accs = vec![vec![0.0f64; n * n]; n_vecs];
                let mut p_sub = Vec::<f64>::new();
                let mut f_vecs = vec![Vec::<f64>::new(); n_vecs];
                let mut g_vecs = vec![Vec::<f64>::new(); n_vecs];
                let mut k_sub = Vec::<f64>::new();
                for batch_idx in (tid..batches.len()).step_by(n_tasks) {
                    let batch = &batches[batch_idx];
                    let m = batch.ao_indices.len();
                    let b_len = batch.coords.len();
                    p_sub.resize(n * m, 0.0);
                    for v in 0..n_vecs {
                        let m_eff = &m_eff_list[v];
                        for row in 0..n {
                            let src = &m_eff[row * n..(row + 1) * n];
                            let dst = &mut p_sub[row * m..(row + 1) * m];
                            for (j, &mu) in batch.ao_indices.iter().enumerate() {
                                dst[j] = src[mu];
                            }
                        }
                        f_vecs[v].resize(n * b_len, 0.0);
                        gemm_nn_into(n, b_len, m, &p_sub, &batch.x_mat, &mut f_vecs[v]);
                        g_vecs[v].resize(n * b_len, 0.0);
                    }
                    let f_slices: Vec<&[f64]> = f_vecs.iter().map(|v| v.as_slice()).collect();
                    let mut g_slices: Vec<&mut [f64]> = g_vecs.iter_mut().map(|v| v.as_mut_slice()).collect();
                    self.contract_a_cpu_chunk_slices(
                        batch.center,
                        batch.radius,
                        &batch.coords,
                        &f_slices,
                        &mut g_slices,
                        std_weight,
                        lr_weight,
                        omega,
                        thresh,
                    );

                    k_sub.resize(n * m, 0.0);
                    for v in 0..n_vecs {
                        gemm_nt_into(n, m, b_len, &g_vecs[v], &batch.x_mat, &mut k_sub);
                        let acc = &mut accs[v];
                        for row in 0..n {
                            let dst = &mut acc[row * n..(row + 1) * n];
                            let src = &k_sub[row * m..(row + 1) * m];
                            for (j, &mu) in batch.ao_indices.iter().enumerate() {
                                dst[mu] += src[j];
                            }
                        }
                    }
                }
                accs
            })
            .reduce(
                || vec![vec![0.0f64; n * n]; n_vecs],
                |mut a0, a1| {
                    for (dst_v, src_v) in a0.iter_mut().zip(a1.iter()) {
                        for (x, &y) in dst_v.iter_mut().zip(src_v.iter()) {
                            *x += y;
                        }
                    }
                    a0
                },
            )
    }

    fn build_k_cpu_batches_multi(
        &self,
        batches: &[CosxSpatialBatch],
        m_eff_list: &[Vec<f64>],
        omega: Option<f64>,
        thresh: f64,
    ) -> Vec<Vec<f64>> {
        let (std_w, lr_w) = if omega.is_some() { (0.0, 1.0) } else { (1.0, 0.0) };
        self.build_k_cpu_batches_multi_weighted(batches, m_eff_list, std_w, lr_w, omega, thresh)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_k_cpu_batches_weighted(
        &self,
        batches: &[CosxSpatialBatch],
        p_eff_a: &[f64],
        p_eff_b: Option<&[f64]>,
        std_weight: f64,
        lr_weight: f64,
        omega: Option<f64>,
        thresh: f64,
    ) -> (Vec<f64>, Option<Vec<f64>>) {
        let n = self.inner.n_ao;
        let has_b = p_eff_b.is_some();
        let do_prof = std::env::var_os("CALCHEM_PROFILE").is_some();
        let t_all = std::time::Instant::now();
        let gf_ns = std::sync::atomic::AtomicU64::new(0);
        let ca_ns = std::sync::atomic::AtomicU64::new(0);
        let gk_ns = std::sync::atomic::AtomicU64::new(0);
        let workers = rayon::current_num_threads().max(1);
        let n_tasks = (workers * 2).min(batches.len()).max(1);
        let res = (0..n_tasks)
            .into_par_iter()
            .map(|tid| {
                let mut acc_a = vec![0.0f64; n * n];
                let mut acc_b = has_b.then(|| vec![0.0f64; n * n]);
                let mut p_sub = Vec::<f64>::new();
                let mut f_a = Vec::<f64>::new();
                let mut f_b = Vec::<f64>::new();
                let mut g_a = Vec::<f64>::new();
                let mut g_b = Vec::<f64>::new();
                let mut k_sub = Vec::<f64>::new();
                for batch_idx in (tid..batches.len()).step_by(n_tasks) {
                    let batch = &batches[batch_idx];
                    let t0 = if do_prof { Some(std::time::Instant::now()) } else { None };
                    let m = batch.ao_indices.len();
                    let b_len = batch.coords.len();
                    p_sub.resize(n * m, 0.0);
                    for row in 0..n {
                        let src = &p_eff_a[row * n..(row + 1) * n];
                        let dst = &mut p_sub[row * m..(row + 1) * m];
                        for (j, &mu) in batch.ao_indices.iter().enumerate() {
                            dst[j] = src[mu];
                        }
                    }
                    f_a.resize(n * b_len, 0.0);
                    gemm_nn_into(n, b_len, m, &p_sub, &batch.x_mat, &mut f_a);

                    if let (Some(peb), Some(ref mut ab)) = (p_eff_b, &mut acc_b) {
                        for row in 0..n {
                            let src = &peb[row * n..(row + 1) * n];
                            let dst = &mut p_sub[row * m..(row + 1) * m];
                            for (j, &mu) in batch.ao_indices.iter().enumerate() {
                                dst[j] = src[mu];
                            }
                        }
                        f_b.resize(n * b_len, 0.0);
                        gemm_nn_into(n, b_len, m, &p_sub, &batch.x_mat, &mut f_b);
                        if let Some(t) = t0 {
                            gf_ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        }
                        let t1 = if do_prof { Some(std::time::Instant::now()) } else { None };

                        g_a.resize(n * b_len, 0.0);
                        g_b.resize(n * b_len, 0.0);
                        self.contract_a_cpu_chunk_slices(
                            batch.center,
                            batch.radius,
                            &batch.coords,
                            &[&f_a, &f_b],
                            &mut [&mut g_a, &mut g_b],
                            std_weight,
                            lr_weight,
                            omega,
                            thresh,
                        );
                        if let Some(t) = t1 {
                            ca_ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        }
                        let t2 = if do_prof { Some(std::time::Instant::now()) } else { None };
                        k_sub.resize(n * m, 0.0);
                        gemm_nt_into(n, m, b_len, &g_a, &batch.x_mat, &mut k_sub);
                        for row in 0..n {
                            let dst = &mut acc_a[row * n..(row + 1) * n];
                            let src = &k_sub[row * m..(row + 1) * m];
                            for (j, &mu) in batch.ao_indices.iter().enumerate() {
                                dst[mu] += src[j];
                            }
                        }
                        gemm_nt_into(n, m, b_len, &g_b, &batch.x_mat, &mut k_sub);
                        for row in 0..n {
                            let dst = &mut ab[row * n..(row + 1) * n];
                            let src = &k_sub[row * m..(row + 1) * m];
                            for (j, &mu) in batch.ao_indices.iter().enumerate() {
                                dst[mu] += src[j];
                            }
                        }
                        if let Some(t) = t2 {
                            gk_ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        }
                    } else {
                        if let Some(t) = t0 {
                            gf_ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        }
                        let t1 = if do_prof { Some(std::time::Instant::now()) } else { None };
                        g_a.resize(n * b_len, 0.0);
                        self.contract_a_cpu_chunk_slices(
                            batch.center,
                            batch.radius,
                            &batch.coords,
                            &[&f_a],
                            &mut [&mut g_a],
                            std_weight,
                            lr_weight,
                            omega,
                            thresh,
                        );
                        if let Some(t) = t1 {
                            ca_ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        }
                        let t2 = if do_prof { Some(std::time::Instant::now()) } else { None };
                        k_sub.resize(n * m, 0.0);
                        gemm_nt_into(n, m, b_len, &g_a, &batch.x_mat, &mut k_sub);
                        for row in 0..n {
                            let dst = &mut acc_a[row * n..(row + 1) * n];
                            let src = &k_sub[row * m..(row + 1) * m];
                            for (j, &mu) in batch.ao_indices.iter().enumerate() {
                                dst[mu] += src[j];
                            }
                        }
                        if let Some(t) = t2 {
                            gk_ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        }
                    }
                }
                (acc_a, acc_b)
            })
            .reduce(
                || (vec![0.0f64; n * n], has_b.then(|| vec![0.0f64; n * n])),
                |(mut a0, mut b0), (a1, b1)| {
                    for (x, &y) in a0.iter_mut().zip(a1.iter()) {
                        *x += y;
                    }
                    if let (Some(ref mut db), Some(sb)) = (&mut b0, b1) {
                        for (x, &y) in db.iter_mut().zip(sb.iter()) {
                            *x += y;
                        }
                    }
                    (a0, b0)
                },
            );
        if do_prof {
            eprintln!(
                "[cosx_scf_iter] pts={} wall={:.3}s | cpu_sum: gf={:.3}s ca={:.3}s gk={:.3}s",
                batches.iter().map(|b| b.coords.len()).sum::<usize>(),
                t_all.elapsed().as_secs_f64(),
                gf_ns.load(Ordering::Relaxed) as f64 * 1e-9,
                ca_ns.load(Ordering::Relaxed) as f64 * 1e-9,
                gk_ns.load(Ordering::Relaxed) as f64 * 1e-9,
            );
        }
        res
    }

    fn build_k_cpu_batches(
        &self,
        batches: &[CosxSpatialBatch],
        p_eff_a: &[f64],
        p_eff_b: Option<&[f64]>,
        omega: Option<f64>,
        thresh: f64,
    ) -> (Vec<f64>, Option<Vec<f64>>) {
        let (std_w, lr_w) = if omega.is_some() { (0.0, 1.0) } else { (1.0, 0.0) };
        self.build_k_cpu_batches_weighted(batches, p_eff_a, p_eff_b, std_w, lr_w, omega, thresh)
    }

    fn build_k_pair_internal(
        &self,
        pa: &[f64],
        pb_opt: Option<&[f64]>,
        omega: Option<f64>,
        thresh: f64,
    ) -> (Vec<f64>, Option<Vec<f64>>) {
        let n = self.inner.n_ao;
        if n == 0 {
            return (Vec::new(), pb_opt.map(|_| Vec::new()));
        }
        assert_eq!(pa.len(), n * n, "Density matrix A length mismatch in CosxEngine");
        if let Some(pb) = pb_opt {
            assert_eq!(pb.len(), n * n, "Density matrix B length mismatch in CosxEngine");
        }
        if self.inner.batches.is_empty() || self.inner.pairs.is_empty() {
            return (vec![0.0f64; n * n], pb_opt.map(|_| vec![0.0f64; n * n]));
        }
        let pa_max_abs = pa.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        let pb_max_abs = pb_opt
            .map(|pb| pb.iter().map(|v| v.abs()).fold(0.0f64, f64::max))
            .unwrap_or(0.0);
        if pa_max_abs.max(pb_max_abs) < 1e-16 {
            return (vec![0.0f64; n * n], pb_opt.map(|_| vec![0.0f64; n * n]));
        }

        // Pre-loop symmetric variational overlap fitting: P_eff = P * R
        let mut p_eff_a = vec![0.0f64; n * n];
        gemm_nn_into(n, n, n, pa, &self.inner.r_fit, &mut p_eff_a);
        let p_eff_b = pb_opt.map(|pb| {
            let mut peb = vec![0.0f64; n * n];
            gemm_nn_into(n, n, n, pb, &self.inner.r_fit, &mut peb);
            peb
        });

        let gpu_ctx = self.inner.gpu_ctx.as_ref();
        if self.inner.use_gpu && gpu_ctx.is_none() {
            self.inner
                .gpu_fallback_invocations
                .fetch_add(1, Ordering::Relaxed);
        }

        let (k_hat_a, k_hat_b) = if let Some(gpu) = gpu_ctx {
            let n_spin = if p_eff_b.is_some() { 2 } else { 1 };
            let m_max = p_eff_a.iter().fold(0.0f64, |acc, &v| acc.max(v.abs())).max(p_eff_b.as_ref().map_or(0.0, |vb| vb.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()))));
            let try_gpu_res = self.inner.gpu_grid_resident
                && (self.inner.gpu_grid_resident_df || thresh >= 1e-10 || (thresh >= 5e-12 && (m_max <= 0.15 || n >= 256)))
                && std::env::var_os("CALCHEM_COSX_NO_GPU_RESIDENT").is_none();
            if try_gpu_res {
                let mut m_packed = Vec::with_capacity(n_spin * n * n);
                m_packed.extend_from_slice(&p_eff_a);
                if let Some(ref peb) = p_eff_b {
                    m_packed.extend_from_slice(peb);
                }
                let mut k_packed = vec![0.0f64; n_spin * n * n];
                if gpu.build_k_batch(&m_packed, &mut k_packed, n_spin, omega, thresh) {
                    self.inner
                        .gpu_kernel_invocations
                        .fetch_add(1, Ordering::Relaxed);
                    let ka = self.finalize_cosx_k(&k_packed[..n * n]);
                    let kb = if n_spin == 2 {
                        Some(self.finalize_cosx_k(&k_packed[n * n..]))
                    } else {
                        None
                    };
                    return (ka, kb);
                }
            }
            let chunk_budget = if n >= 1000 { 384usize << 20 } else { 128usize << 20 };
            let max_pts_by_mem = (chunk_budget / (n * 16 * n_spin + 24).max(1)).clamp(256, 16384);
            let mut k_hat_acc_a = vec![0.0f64; n * n];
            let mut k_hat_acc_b = p_eff_b.as_ref().map(|_| vec![0.0f64; n * n]);
            let mut flat_coords = Vec::<f64>::new();
            let mut f_chunk = Vec::<f64>::new();
            let mut g_chunk = Vec::<f64>::new();
            let mut ao_max = Vec::<f64>::new();
            let mut batch_pt_offsets = Vec::<usize>::new();

            let mut b_idx = 0usize;
            while b_idx < self.inner.batches.len() {
                let start_b = b_idx;
                let mut chunk_pts = 0usize;
                while b_idx < self.inner.batches.len() {
                    let add_pts = self.inner.batches[b_idx].coords.len();
                    if chunk_pts > 0 && chunk_pts + add_pts > max_pts_by_mem {
                        break;
                    }
                    chunk_pts += add_pts;
                    b_idx += 1;
                }
                let batch_slice = &self.inner.batches[start_b..b_idx];

                let batch_f_mats: Vec<(Vec<f64>, Option<Vec<f64>>)> = batch_slice
                    .par_iter()
                    .map_init(
                        || Vec::<f64>::new(),
                        |p_sub, batch| {
                            let m = batch.ao_indices.len();
                            let b_len = batch.coords.len();
                            p_sub.resize(n * m, 0.0);
                            for row in 0..n {
                                let src = &p_eff_a[row * n..(row + 1) * n];
                                let dst = &mut p_sub[row * m..(row + 1) * m];
                                for (j, &mu) in batch.ao_indices.iter().enumerate() {
                                    dst[j] = src[mu];
                                }
                            }
                            let mut f_a_b = vec![0.0f64; n * b_len];
                            gemm_nn_into(n, b_len, m, p_sub, &batch.x_mat, &mut f_a_b);

                            let f_b_b = p_eff_b.as_ref().map(|peb| {
                                for row in 0..n {
                                    let src = &peb[row * n..(row + 1) * n];
                                    let dst = &mut p_sub[row * m..(row + 1) * m];
                                    for (j, &mu) in batch.ao_indices.iter().enumerate() {
                                        dst[j] = src[mu];
                                    }
                                }
                                let mut fb = vec![0.0f64; n * b_len];
                                gemm_nn_into(n, b_len, m, p_sub, &batch.x_mat, &mut fb);
                                fb
                            });
                            (f_a_b, f_b_b)
                        },
                    )
                    .collect();

                let spin_elems = n * chunk_pts;
                flat_coords.clear();
                flat_coords.reserve(chunk_pts * 3);
                f_chunk.resize(n_spin * spin_elems, 0.0);
                batch_pt_offsets.clear();
                batch_pt_offsets.reserve(batch_slice.len());

                let mut pt_off = 0usize;
                for (batch, (f_a_b, f_b_b)) in batch_slice.iter().zip(batch_f_mats.iter()) {
                    let b_len = batch.coords.len();
                    batch_pt_offsets.push(pt_off);
                    for c in &batch.coords {
                        flat_coords.extend_from_slice(c);
                    }
                    for row in 0..n {
                        f_chunk[row * chunk_pts + pt_off..row * chunk_pts + pt_off + b_len]
                            .copy_from_slice(&f_a_b[row * b_len..(row + 1) * b_len]);
                    }
                    if let Some(fb) = f_b_b {
                        for row in 0..n {
                            let base = spin_elems + row * chunk_pts + pt_off;
                            f_chunk[base..base + b_len]
                                .copy_from_slice(&fb[row * b_len..(row + 1) * b_len]);
                        }
                    }
                    pt_off += b_len;
                }

                ao_max.resize(n, 0.0);
                if n_spin == 2 {
                    let f0 = &f_chunk[..spin_elems];
                    let f1 = &f_chunk[spin_elems..];
                    ao_max
                        .par_iter_mut()
                        .enumerate()
                        .for_each(|(row, dst)| {
                            let s0 = &f0[row * chunk_pts..(row + 1) * chunk_pts];
                            let s1 = &f1[row * chunk_pts..(row + 1) * chunk_pts];
                            let m0 = s0.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
                            let m1 = s1.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
                            *dst = m0.max(m1);
                        });
                } else {
                    ao_max
                        .par_iter_mut()
                        .enumerate()
                        .for_each(|(row, dst)| {
                            let s0 = &f_chunk[row * chunk_pts..(row + 1) * chunk_pts];
                            *dst = s0.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
                        });
                }

                g_chunk.resize(n_spin * spin_elems, 0.0);
                let ok_gpu = if n_spin == 2 {
                    gpu.contract_chunk_pair(&flat_coords, &f_chunk, &ao_max, &mut g_chunk, chunk_pts, omega, thresh)
                } else {
                    gpu.contract_chunk(&flat_coords, &f_chunk, &ao_max, &mut g_chunk, chunk_pts, omega, thresh)
                };

                if ok_gpu {
                    self.inner
                        .gpu_kernel_invocations
                        .fetch_add(1, Ordering::Relaxed);
                } else {
                    self.inner
                        .gpu_fallback_invocations
                        .fetch_add(1, Ordering::Relaxed);
                    let (chunk_a, chunk_b_opt) = self.build_k_cpu_batches(
                        batch_slice,
                        &p_eff_a,
                        p_eff_b.as_deref(),
                        omega,
                        thresh,
                    );
                    for (x, &y) in k_hat_acc_a.iter_mut().zip(chunk_a.iter()) {
                        *x += y;
                    }
                    if let (Some(ref mut ab), Some(sb)) = (&mut k_hat_acc_b, chunk_b_opt) {
                        for (x, &y) in ab.iter_mut().zip(sb.iter()) {
                            *x += y;
                        }
                    }
                    continue;
                }

                // Scatter G_chunk back to batches, compute small (n x m) K_sub in parallel,
                // and accumulate straight into k_hat_acc_* row-by-row with zero per-thread (n x n) allocations!
                let has_b = k_hat_acc_b.is_some();
                let batch_k_subs: Vec<(Vec<f64>, Option<Vec<f64>>)> = batch_slice
                    .par_iter()
                    .zip(batch_pt_offsets.par_iter())
                    .map_init(
                        || Vec::<f64>::new(),
                        |g_b, (batch, &off)| {
                            let m = batch.ao_indices.len();
                            let b_len = batch.coords.len();
                            g_b.resize(n * b_len, 0.0);
                            for row in 0..n {
                                g_b[row * b_len..(row + 1) * b_len]
                                    .copy_from_slice(&g_chunk[row * chunk_pts + off..row * chunk_pts + off + b_len]);
                            }
                            let mut ka_sub = vec![0.0f64; n * m];
                            gemm_nt_into(n, m, b_len, g_b, &batch.x_mat, &mut ka_sub);
                            let kb_sub = has_b.then(|| {
                                for row in 0..n {
                                    let base = spin_elems + row * chunk_pts + off;
                                    g_b[row * b_len..(row + 1) * b_len]
                                        .copy_from_slice(&g_chunk[base..base + b_len]);
                                }
                                let mut kb = vec![0.0f64; n * m];
                                gemm_nt_into(n, m, b_len, g_b, &batch.x_mat, &mut kb);
                                kb
                            });
                            (ka_sub, kb_sub)
                        },
                    )
                    .collect();
                k_hat_acc_a
                    .par_chunks_exact_mut(n)
                    .enumerate()
                    .for_each(|(row, dst)| {
                        for (batch, (ka_sub, _)) in batch_slice.iter().zip(batch_k_subs.iter()) {
                            let m = batch.ao_indices.len();
                            let src = &ka_sub[row * m..(row + 1) * m];
                            for (j, &mu) in batch.ao_indices.iter().enumerate() {
                                dst[mu] += src[j];
                            }
                        }
                    });
                if let Some(ref mut ab) = k_hat_acc_b {
                    ab.par_chunks_exact_mut(n)
                        .enumerate()
                        .for_each(|(row, dst)| {
                            for (batch, (_, kb_opt)) in batch_slice.iter().zip(batch_k_subs.iter()) {
                                if let Some(ref kb_sub) = kb_opt {
                                    let m = batch.ao_indices.len();
                                    let src = &kb_sub[row * m..(row + 1) * m];
                                    for (j, &mu) in batch.ao_indices.iter().enumerate() {
                                        dst[mu] += src[j];
                                    }
                                }
                            }
                        });
                }
            }
            (k_hat_acc_a, k_hat_acc_b)
        } else {
            self.build_k_cpu_batches(&self.inner.batches, &p_eff_a, p_eff_b.as_deref(), omega, thresh)
        };

        let ka = self.finalize_cosx_k(&k_hat_a);
        let kb = k_hat_b.map(|kh| self.finalize_cosx_k(&kh));
        (ka, kb)
    }

    /// Computes symmetric semi-numerical COSX exchange matrix $K[P]$ (`n_ao x n_ao`)
    /// matching Direct-4c `build_k` convention (`K_{mu nu} = sum_{lam sig} (mu lam | nu sig) P_{lam sig}`).
    pub fn build_k(&self, p: &[f64], omega: Option<f64>, thresh: f64) -> Vec<f64> {
        self.build_k_pair_internal(p, None, omega, thresh).0
    }

    /// Fused dual-spin COSX exchange contraction $(K[P_a], K[P_b])$ sharing 3c1e integrals and GPU launch overhead.
    pub fn build_k_pair(&self, pa: &[f64], pb: &[f64], omega: Option<f64>, thresh: f64) -> (Vec<f64>, Vec<f64>) {
        let (ka, kb_opt) = self.build_k_pair_internal(pa, Some(pb), omega, thresh);
        (ka, kb_opt.expect("build_k_pair must return spin-beta matrix"))
    }

    /// Fused range-separated hybrid exchange contraction `alpha * K_std[P] + beta * K_lr[P; omega]`.
    /// On CPU, shares a single `P*R`, `P_eff*X`, Boys/MD downward pass, and `G*X^T` across both terms.
    pub fn build_k_rsh(
        &self,
        p: &[f64],
        alpha: f64,
        beta: f64,
        omega: f64,
        thresh: f64,
    ) -> Vec<f64> {
        self.build_k_pair_rsh_internal(p, None, alpha, beta, omega, thresh).0
    }

    /// Fused dual-spin RSH COSX contraction `alpha * K_std + beta * K_lr` for UKS/UHF.
    pub fn build_k_pair_rsh(
        &self,
        pa: &[f64],
        pb: &[f64],
        alpha: f64,
        beta: f64,
        omega: f64,
        thresh: f64,
    ) -> (Vec<f64>, Vec<f64>) {
        let (ka, kb_opt) = self.build_k_pair_rsh_internal(pa, Some(pb), alpha, beta, omega, thresh);
        (ka, kb_opt.expect("build_k_pair_rsh must return spin-beta matrix"))
    }

    fn build_k_pair_rsh_internal(
        &self,
        pa: &[f64],
        pb_opt: Option<&[f64]>,
        alpha: f64,
        beta: f64,
        omega: f64,
        thresh: f64,
    ) -> (Vec<f64>, Option<Vec<f64>>) {
        if beta.abs() < 1e-14 || omega.abs() < 1e-12 {
            let (mut ka, mut kb) = self.build_k_pair_internal(pa, pb_opt, None, thresh);
            for v in &mut ka {
                *v *= alpha;
            }
            if let Some(ref mut b) = kb {
                for v in b.iter_mut() {
                    *v *= alpha;
                }
            }
            return (ka, kb);
        }
        if alpha.abs() < 1e-14 {
            let (mut ka, mut kb) = self.build_k_pair_internal(pa, pb_opt, Some(omega), thresh);
            for v in &mut ka {
                *v *= beta;
            }
            if let Some(ref mut b) = kb {
                for v in b.iter_mut() {
                    *v *= beta;
                }
            }
            return (ka, kb);
        }
        if let Some(ref gpu) = self.inner.gpu_ctx {
            let n = self.inner.n_ao;
            if n == 0 {
                return (Vec::new(), pb_opt.map(|_| Vec::new()));
            }
            if self.inner.batches.is_empty() || self.inner.pairs.is_empty() {
                return (vec![0.0f64; n * n], pb_opt.map(|_| vec![0.0f64; n * n]));
            }
            let pa_max_abs = pa.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
            let pb_max_abs = pb_opt
                .map(|pb| pb.iter().map(|v| v.abs()).fold(0.0f64, f64::max))
                .unwrap_or(0.0);
            if pa_max_abs.max(pb_max_abs) < 1e-16 {
                return (vec![0.0f64; n * n], pb_opt.map(|_| vec![0.0f64; n * n]));
            }
            let mut p_eff_a = vec![0.0f64; n * n];
            gemm_nn_into(n, n, n, pa, &self.inner.r_fit, &mut p_eff_a);
            let p_eff_b = pb_opt.map(|pb| {
                let mut peb = vec![0.0f64; n * n];
                gemm_nn_into(n, n, n, pb, &self.inner.r_fit, &mut peb);
                peb
            });
            let n_spin = if p_eff_b.is_some() { 2 } else { 1 };
            let m_max = p_eff_a.iter().fold(0.0f64, |acc, &v| acc.max(v.abs())).max(p_eff_b.as_ref().map_or(0.0, |vb| vb.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()))));
            let try_gpu_res = self.inner.gpu_grid_resident
                && (self.inner.gpu_grid_resident_df || thresh >= 1e-10 || m_max <= 0.15 || (thresh >= 5e-12 && n >= 256))
                && std::env::var_os("CALCHEM_COSX_NO_GPU_RESIDENT").is_none();
            if try_gpu_res {
                let mut m_packed = Vec::with_capacity(n_spin * n * n);
                m_packed.extend_from_slice(&p_eff_a);
                if let Some(ref peb) = p_eff_b {
                    m_packed.extend_from_slice(peb);
                }
                let mut k_packed = vec![0.0f64; n_spin * n * n];
                if gpu.build_k_batch_rsh(&m_packed, &mut k_packed, n_spin, omega, alpha, beta, thresh) {
                    self.inner
                        .gpu_kernel_invocations
                        .fetch_add(1, Ordering::Relaxed);
                    let ka = self.finalize_cosx_k(&k_packed[..n * n]);
                    let kb = if n_spin == 2 {
                        Some(self.finalize_cosx_k(&k_packed[n * n..]))
                    } else {
                        None
                    };
                    return (ka, kb);
                }
            }
            // Single-pass FP64/mixed chunked fused RSH on GPU (polish or non-resident fallback)
            let chunk_budget = if n >= 1000 { 384usize << 20 } else { 128usize << 20 };
            let max_pts_by_mem = (chunk_budget / (n * 16 * n_spin + 24).max(1)).clamp(256, 16384);
            let mut k_hat_acc_a = vec![0.0f64; n * n];
            let mut k_hat_acc_b = p_eff_b.as_ref().map(|_| vec![0.0f64; n * n]);
            let mut flat_coords = Vec::<f64>::new();
            let mut f_chunk = Vec::<f64>::new();
            let mut g_chunk = Vec::<f64>::new();
            let mut ao_max = Vec::<f64>::new();
            let mut batch_pt_offsets = Vec::<usize>::new();
            let mut b_idx = 0usize;
            while b_idx < self.inner.batches.len() {
                let start_b = b_idx;
                let mut chunk_pts = 0usize;
                while b_idx < self.inner.batches.len() {
                    let add_pts = self.inner.batches[b_idx].coords.len();
                    if chunk_pts > 0 && chunk_pts + add_pts > max_pts_by_mem {
                        break;
                    }
                    chunk_pts += add_pts;
                    b_idx += 1;
                }
                let batch_slice = &self.inner.batches[start_b..b_idx];
                let batch_f_mats: Vec<(Vec<f64>, Option<Vec<f64>>)> = batch_slice
                    .par_iter()
                    .map_init(
                        || Vec::<f64>::new(),
                        |p_sub, batch| {
                            let m = batch.ao_indices.len();
                            let b_len = batch.coords.len();
                            p_sub.resize(n * m, 0.0);
                            for row in 0..n {
                                let src = &p_eff_a[row * n..(row + 1) * n];
                                let dst = &mut p_sub[row * m..(row + 1) * m];
                                for (j, &mu) in batch.ao_indices.iter().enumerate() {
                                    dst[j] = src[mu];
                                }
                            }
                            let mut f_a_b = vec![0.0f64; n * b_len];
                            gemm_nn_into(n, b_len, m, p_sub, &batch.x_mat, &mut f_a_b);
                            let f_b_b = p_eff_b.as_ref().map(|peb| {
                                for row in 0..n {
                                    let src = &peb[row * n..(row + 1) * n];
                                    let dst = &mut p_sub[row * m..(row + 1) * m];
                                    for (j, &mu) in batch.ao_indices.iter().enumerate() {
                                        dst[j] = src[mu];
                                    }
                                }
                                let mut fb = vec![0.0f64; n * b_len];
                                gemm_nn_into(n, b_len, m, p_sub, &batch.x_mat, &mut fb);
                                fb
                            });
                            (f_a_b, f_b_b)
                        },
                    )
                    .collect();
                let spin_elems = n * chunk_pts;
                flat_coords.clear();
                flat_coords.reserve(chunk_pts * 3);
                f_chunk.resize(n_spin * spin_elems, 0.0);
                batch_pt_offsets.clear();
                batch_pt_offsets.reserve(batch_slice.len());
                let mut pt_off = 0usize;
                for (batch, (f_a_b, f_b_b)) in batch_slice.iter().zip(batch_f_mats.iter()) {
                    let b_len = batch.coords.len();
                    batch_pt_offsets.push(pt_off);
                    for c in &batch.coords {
                        flat_coords.extend_from_slice(c);
                    }
                    for row in 0..n {
                        f_chunk[row * chunk_pts + pt_off..row * chunk_pts + pt_off + b_len]
                            .copy_from_slice(&f_a_b[row * b_len..(row + 1) * b_len]);
                    }
                    if let Some(fb) = f_b_b {
                        for row in 0..n {
                            let base = spin_elems + row * chunk_pts + pt_off;
                            f_chunk[base..base + b_len]
                                .copy_from_slice(&fb[row * b_len..(row + 1) * b_len]);
                        }
                    }
                    pt_off += b_len;
                }
                ao_max.resize(n, 0.0);
                if n_spin == 2 {
                    let f0 = &f_chunk[..spin_elems];
                    let f1 = &f_chunk[spin_elems..];
                    ao_max.par_iter_mut().enumerate().for_each(|(row, dst)| {
                        let m0 = f0[row * chunk_pts..(row + 1) * chunk_pts].iter().map(|v| v.abs()).fold(0.0f64, f64::max);
                        let m1 = f1[row * chunk_pts..(row + 1) * chunk_pts].iter().map(|v| v.abs()).fold(0.0f64, f64::max);
                        *dst = m0.max(m1);
                    });
                } else {
                    ao_max.par_iter_mut().enumerate().for_each(|(row, dst)| {
                        *dst = f_chunk[row * chunk_pts..(row + 1) * chunk_pts].iter().map(|v| v.abs()).fold(0.0f64, f64::max);
                    });
                }
                g_chunk.resize(n_spin * spin_elems, 0.0);
                let ok_gpu = gpu.contract_chunk_rsh(
                    &flat_coords,
                    &f_chunk,
                    &ao_max,
                    &mut g_chunk,
                    chunk_pts,
                    n_spin,
                    omega,
                    alpha,
                    beta,
                    thresh,
                );
                if ok_gpu {
                    self.inner.gpu_kernel_invocations.fetch_add(1, Ordering::Relaxed);
                } else {
                    self.inner.gpu_fallback_invocations.fetch_add(1, Ordering::Relaxed);
                    let (chunk_a, chunk_b_opt) = self.build_k_cpu_batches_weighted(
                        batch_slice,
                        &p_eff_a,
                        p_eff_b.as_deref(),
                        alpha,
                        beta,
                        Some(omega),
                        thresh,
                    );
                    for (x, &y) in k_hat_acc_a.iter_mut().zip(chunk_a.iter()) {
                        *x += y;
                    }
                    if let (Some(ref mut ab), Some(sb)) = (&mut k_hat_acc_b, chunk_b_opt) {
                        for (x, &y) in ab.iter_mut().zip(sb.iter()) {
                            *x += y;
                        }
                    }
                    continue;
                }
                let has_b = k_hat_acc_b.is_some();
                let (k_sub_a, k_sub_b_opt) = batch_slice
                    .par_iter()
                    .zip(batch_pt_offsets.par_iter())
                    .fold(
                        || (vec![0.0f64; n * n], has_b.then(|| vec![0.0f64; n * n]), Vec::<f64>::new(), Vec::<f64>::new()),
                        |(mut acc_a, mut acc_b, mut g_b, mut k_sub), (batch, &off)| {
                            let m = batch.ao_indices.len();
                            let b_len = batch.coords.len();
                            g_b.resize(n * b_len, 0.0);
                            k_sub.resize(n * m, 0.0);
                            for row in 0..n {
                                g_b[row * b_len..(row + 1) * b_len]
                                    .copy_from_slice(&g_chunk[row * chunk_pts + off..row * chunk_pts + off + b_len]);
                            }
                            gemm_nt_into(n, m, b_len, &g_b, &batch.x_mat, &mut k_sub);
                            for row in 0..n {
                                let dst = &mut acc_a[row * n..(row + 1) * n];
                                let src = &k_sub[row * m..(row + 1) * m];
                                for (j, &mu) in batch.ao_indices.iter().enumerate() {
                                    dst[mu] += src[j];
                                }
                            }
                            if let Some(ref mut ab) = acc_b {
                                for row in 0..n {
                                    let base = spin_elems + row * chunk_pts + off;
                                    g_b[row * b_len..(row + 1) * b_len]
                                        .copy_from_slice(&g_chunk[base..base + b_len]);
                                }
                                gemm_nt_into(n, m, b_len, &g_b, &batch.x_mat, &mut k_sub);
                                for row in 0..n {
                                    let dst = &mut ab[row * n..(row + 1) * n];
                                    let src = &k_sub[row * m..(row + 1) * m];
                                    for (j, &mu) in batch.ao_indices.iter().enumerate() {
                                        dst[mu] += src[j];
                                    }
                                }
                            }
                            (acc_a, acc_b, g_b, k_sub)
                        },
                    )
                    .map(|(a, b, _, _)| (a, b))
                    .reduce(
                        || (vec![0.0f64; n * n], has_b.then(|| vec![0.0f64; n * n])),
                        |(mut a0, mut b0), (a1, b1)| {
                            for (x, &y) in a0.iter_mut().zip(a1.iter()) { *x += y; }
                            if let (Some(ref mut db), Some(sb)) = (&mut b0, b1) {
                                for (x, &y) in db.iter_mut().zip(sb.iter()) { *x += y; }
                            }
                            (a0, b0)
                        },
                    );
                for (x, &y) in k_hat_acc_a.iter_mut().zip(k_sub_a.iter()) { *x += y; }
                if let (Some(ref mut ab), Some(sb)) = (&mut k_hat_acc_b, k_sub_b_opt) {
                    for (x, &y) in ab.iter_mut().zip(sb.iter()) { *x += y; }
                }
            }
            let ka = self.finalize_cosx_k(&k_hat_acc_a);
            let kb = k_hat_acc_b.map(|kh| self.finalize_cosx_k(&kh));
            return (ka, kb);
        }
        let n = self.inner.n_ao;
        if n == 0 {
            return (Vec::new(), pb_opt.map(|_| Vec::new()));
        }
        assert_eq!(pa.len(), n * n, "Density matrix A length mismatch in CosxEngine");
        if let Some(pb) = pb_opt {
            assert_eq!(pb.len(), n * n, "Density matrix B length mismatch in CosxEngine");
        }
        if self.inner.batches.is_empty() || self.inner.pairs.is_empty() {
            return (vec![0.0f64; n * n], pb_opt.map(|_| vec![0.0f64; n * n]));
        }
        let pa_max_abs = pa.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
        let pb_max_abs = pb_opt
            .map(|pb| pb.iter().map(|v| v.abs()).fold(0.0f64, f64::max))
            .unwrap_or(0.0);
        if pa_max_abs.max(pb_max_abs) < 1e-16 {
            return (vec![0.0f64; n * n], pb_opt.map(|_| vec![0.0f64; n * n]));
        }

        let mut p_eff_a = vec![0.0f64; n * n];
        gemm_nn_into(n, n, n, pa, &self.inner.r_fit, &mut p_eff_a);
        let p_eff_b = pb_opt.map(|pb| {
            let mut peb = vec![0.0f64; n * n];
            gemm_nn_into(n, n, n, pb, &self.inner.r_fit, &mut peb);
            peb
        });
        let (k_hat_a, k_hat_b) = self.build_k_cpu_batches_weighted(
            &self.inner.batches,
            &p_eff_a,
            p_eff_b.as_deref(),
            alpha,
            beta,
            Some(omega),
            thresh,
        );
        let ka = self.finalize_cosx_k(&k_hat_a);
        let kb = k_hat_b.map(|kh| self.finalize_cosx_k(&kh));
        (ka, kb)
    }

    /// Batched general (symmetric and/or antisymmetric) COSX exchange contraction
    /// $K_{\mu\nu}[M_b] = \sum_{\lambda\sigma} (\mu\lambda|\nu\sigma) M_{b,\lambda\sigma}$
    /// for TD-DFT / TDA linear-response transition densities (`is_anti[b] = true` antisymmetrizes,
    /// `false` symmetrizes). Shares 3c1e Boys + Hermite evaluation across vectors on both GPU and CPU.
    pub fn build_k_batch_general(
        &self,
        mats: &[&[f64]],
        is_anti: &[bool],
        omega: Option<f64>,
        thresh: f64,
    ) -> Vec<Vec<f64>> {
        let n = self.inner.n_ao;
        let n_total = mats.len();
        assert_eq!(
            n_total,
            is_anti.len(),
            "CosxEngine::build_k_batch_general mats/is_anti length mismatch"
        );
        if n_total == 0 {
            return Vec::new();
        }
        if n == 0 || self.inner.batches.is_empty() || self.inner.pairs.is_empty() {
            return vec![vec![0.0f64; n * n]; n_total];
        }
        for &m in mats {
            assert_eq!(m.len(), n * n, "CosxEngine::build_k_batch_general matrix len mismatch");
        }

        // Identify non-zero input matrices to skip redundant work
        let mut active_indices = Vec::with_capacity(n_total);
        for (idx, &m) in mats.iter().enumerate() {
            let max_abs = m.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
            if max_abs >= 1e-16 {
                active_indices.push(idx);
            }
        }
        let mut out = vec![vec![0.0f64; n * n]; n_total];
        if active_indices.is_empty() {
            return out;
        }

        let m_eff_all: Vec<Vec<f64>> = active_indices
            .par_iter()
            .map(|&idx| {
                let mut m_eff = vec![0.0f64; n * n];
                gemm_nn_into(n, n, n, mats[idx], &self.inner.r_fit, &mut m_eff);
                m_eff
            })
            .collect();

        let gpu_ctx = self.inner.gpu_ctx.as_ref();
        if self.inner.use_gpu && gpu_ctx.is_none() {
            self.inner
                .gpu_fallback_invocations
                .fetch_add(1, Ordering::Relaxed);
        }

        let n_act = active_indices.len();
        let mut k_hats = vec![vec![0.0f64; n * n]; n_act];

        if let Some(gpu) = gpu_ctx {
            // Fast path: end-to-end GPU-resident X GEMM + 3c1e contraction (zero CPU GEMM & zero F/G PCIe copy).
            let try_gpu_resident = self.inner.gpu_grid_resident
                && thresh >= 5e-12
                && std::env::var_os("CALCHEM_COSX_FP64").is_none();
            if try_gpu_resident {
                let nn = n * n;
                let max_vecs_res = 16usize.min(n_act);
                let mut all_ok = true;
                let mut m_packed = Vec::<f64>::new();
                let mut k_packed = Vec::<f64>::new();
                for v_start in (0..n_act).step_by(max_vecs_res) {
                    let v_end = (v_start + max_vecs_res).min(n_act);
                    let v_c = v_end - v_start;
                    m_packed.resize(v_c * nn, 0.0);
                    k_packed.resize(v_c * nn, 0.0);
                    for vi in 0..v_c {
                        m_packed[vi * nn..(vi + 1) * nn].copy_from_slice(&m_eff_all[v_start + vi]);
                    }
                    if gpu.build_k_batch(&m_packed, &mut k_packed, v_c, omega, thresh) {
                        self.inner
                            .gpu_kernel_invocations
                            .fetch_add(1, Ordering::Relaxed);
                        for vi in 0..v_c {
                            k_hats[v_start + vi].copy_from_slice(&k_packed[vi * nn..(vi + 1) * nn]);
                        }
                    } else {
                        all_ok = false;
                        break;
                    }
                }
                if all_ok {
                    for (act_i, &orig_idx) in active_indices.iter().enumerate() {
                        out[orig_idx] = self.finalize_cosx_k_general(&k_hats[act_i], is_anti[orig_idx]);
                    }
                    return out;
                }
                for kh in &mut k_hats {
                    kh.fill(0.0);
                }
            }
            // Chunk vectors so host/GPU staging stays well under 128 MiB per kernel launch.
            let max_vecs_chunk = ((64usize << 20) / (n.saturating_mul(256).saturating_mul(16).max(1)))
                .clamp(1, 16)
                .min(n_act);
            let mut flat_coords = Vec::<f64>::new();
            let mut f_chunk = Vec::<f64>::new();
            let mut g_chunk = Vec::<f64>::new();
            let mut ao_max = Vec::<f64>::new();
            let mut batch_pt_offsets = Vec::<usize>::new();

            for v_start in (0..n_act).step_by(max_vecs_chunk) {
                let v_end = (v_start + max_vecs_chunk).min(n_act);
                let v_c = v_end - v_start;
                let m_eff_slice = &m_eff_all[v_start..v_end];
                let max_pts_by_mem = ((256usize << 20)
                    / (n.saturating_mul(16).saturating_mul(v_c) + 24).max(1))
                .clamp(256, 16384);

                let mut b_idx = 0usize;
                while b_idx < self.inner.batches.len() {
                    let start_b = b_idx;
                    let mut chunk_pts = 0usize;
                    while b_idx < self.inner.batches.len() {
                        let add_pts = self.inner.batches[b_idx].coords.len();
                        if chunk_pts > 0 && chunk_pts + add_pts > max_pts_by_mem {
                            break;
                        }
                        chunk_pts += add_pts;
                        b_idx += 1;
                    }
                    let batch_slice = &self.inner.batches[start_b..b_idx];

                    let batch_f_mats: Vec<Vec<Vec<f64>>> = batch_slice
                        .par_iter()
                        .map_init(
                            || Vec::<f64>::new(),
                            |p_sub, batch| {
                                let m = batch.ao_indices.len();
                                let b_len = batch.coords.len();
                                p_sub.resize(n * m, 0.0);
                                let mut f_list = Vec::with_capacity(v_c);
                                for m_eff in m_eff_slice {
                                    for row in 0..n {
                                        let src = &m_eff[row * n..(row + 1) * n];
                                        let dst = &mut p_sub[row * m..(row + 1) * m];
                                        for (j, &mu) in batch.ao_indices.iter().enumerate() {
                                            dst[j] = src[mu];
                                        }
                                    }
                                    let mut fv = vec![0.0f64; n * b_len];
                                    gemm_nn_into(n, b_len, m, p_sub, &batch.x_mat, &mut fv);
                                    f_list.push(fv);
                                }
                                f_list
                            },
                        )
                        .collect();

                    let vec_elems = n * chunk_pts;
                    flat_coords.clear();
                    flat_coords.reserve(chunk_pts * 3);
                    f_chunk.resize(v_c * vec_elems, 0.0);
                    batch_pt_offsets.clear();
                    batch_pt_offsets.reserve(batch_slice.len());

                    let mut pt_off = 0usize;
                    for (batch, f_list) in batch_slice.iter().zip(batch_f_mats.iter()) {
                        let b_len = batch.coords.len();
                        batch_pt_offsets.push(pt_off);
                        for c in &batch.coords {
                            flat_coords.extend_from_slice(c);
                        }
                        for (vi, fv) in f_list.iter().enumerate() {
                            let v_base = vi * vec_elems;
                            for row in 0..n {
                                let dst_off = v_base + row * chunk_pts + pt_off;
                                f_chunk[dst_off..dst_off + b_len]
                                    .copy_from_slice(&fv[row * b_len..(row + 1) * b_len]);
                            }
                        }
                        pt_off += b_len;
                    }

                    ao_max.resize(n, 0.0);
                    ao_max.par_iter_mut().enumerate().for_each(|(row, dst)| {
                        let mut mx = 0.0f64;
                        for vi in 0..v_c {
                            let base = vi * vec_elems + row * chunk_pts;
                            for &val in &f_chunk[base..base + chunk_pts] {
                                let a = val.abs();
                                if a > mx {
                                    mx = a;
                                }
                            }
                        }
                        *dst = mx;
                    });

                    g_chunk.resize(v_c * vec_elems, 0.0);
                    let ok_gpu = gpu.contract_chunk_batch(
                        &flat_coords,
                        &f_chunk,
                        &ao_max,
                        &mut g_chunk,
                        chunk_pts,
                        v_c,
                        omega,
                        thresh,
                    );

                    if ok_gpu {
                        self.inner
                            .gpu_kernel_invocations
                            .fetch_add(1, Ordering::Relaxed);
                        let k_sub_chunk: Vec<Vec<f64>> = batch_slice
                            .par_iter()
                            .zip(batch_pt_offsets.par_iter())
                            .fold(
                                || (vec![vec![0.0f64; n * n]; v_c], Vec::<f64>::new(), Vec::<f64>::new()),
                                |(mut accs, mut g_b, mut k_sub), (batch, &off)| {
                                    let m = batch.ao_indices.len();
                                    let b_len = batch.coords.len();
                                    g_b.resize(n * b_len, 0.0);
                                    k_sub.resize(n * m, 0.0);
                                    for vi in 0..v_c {
                                        let v_base = vi * vec_elems;
                                        for row in 0..n {
                                            let src_off = v_base + row * chunk_pts + off;
                                            g_b[row * b_len..(row + 1) * b_len]
                                                .copy_from_slice(&g_chunk[src_off..src_off + b_len]);
                                        }
                                        gemm_nt_into(n, m, b_len, &g_b, &batch.x_mat, &mut k_sub);
                                        let acc = &mut accs[vi];
                                        for row in 0..n {
                                            let dst = &mut acc[row * n..(row + 1) * n];
                                            let src = &k_sub[row * m..(row + 1) * m];
                                            for (j, &mu) in batch.ao_indices.iter().enumerate() {
                                                dst[mu] += src[j];
                                            }
                                        }
                                    }
                                    (accs, g_b, k_sub)
                                },
                            )
                            .map(|(accs, _, _)| accs)
                            .reduce(
                                || vec![vec![0.0f64; n * n]; v_c],
                                |mut a0, a1| {
                                    for (dst_v, src_v) in a0.iter_mut().zip(a1.iter()) {
                                        for (x, &y) in dst_v.iter_mut().zip(src_v.iter()) {
                                            *x += y;
                                        }
                                    }
                                    a0
                                },
                            );
                        for (vi, ks) in k_sub_chunk.into_iter().enumerate() {
                            for (x, &y) in k_hats[v_start + vi].iter_mut().zip(ks.iter()) {
                                *x += y;
                            }
                        }
                    } else {
                        self.inner
                            .gpu_fallback_invocations
                            .fetch_add(1, Ordering::Relaxed);
                        let cpu_chunk =
                            self.build_k_cpu_batches_multi(batch_slice, m_eff_slice, omega, thresh);
                        for (vi, ks) in cpu_chunk.into_iter().enumerate() {
                            for (x, &y) in k_hats[v_start + vi].iter_mut().zip(ks.iter()) {
                                *x += y;
                            }
                        }
                    }
                }
            }
        } else {
            let max_vecs_cpu = ((128usize << 20)
                / (n.saturating_mul(COSX_BATCH_SIZE).saturating_mul(16).max(1)))
            .clamp(1, 8)
            .min(n_act);
            for v_start in (0..n_act).step_by(max_vecs_cpu) {
                let v_end = (v_start + max_vecs_cpu).min(n_act);
                let cpu_chunk = self.build_k_cpu_batches_multi(
                    &self.inner.batches,
                    &m_eff_all[v_start..v_end],
                    omega,
                    thresh,
                );
                for (vi, ks) in cpu_chunk.into_iter().enumerate() {
                    k_hats[v_start + vi] = ks;
                }
            }
        }

        for (act_i, &orig_idx) in active_indices.iter().enumerate() {
            out[orig_idx] = self.finalize_cosx_k_general(&k_hats[act_i], is_anti[orig_idx]);
        }
        out
    }

    /// Fused RSH batched general exchange contraction `alpha * K_std[M_b] + beta * K_lr[M_b; omega]`.
    pub fn build_k_batch_general_rsh(
        &self,
        mats: &[&[f64]],
        is_anti: &[bool],
        alpha: f64,
        beta: f64,
        omega: f64,
        thresh: f64,
    ) -> Vec<Vec<f64>> {
        if beta.abs() < 1e-14 || omega.abs() < 1e-12 {
            let mut out = self.build_k_batch_general(mats, is_anti, None, thresh);
            for mat in &mut out {
                for v in mat.iter_mut() {
                    *v *= alpha;
                }
            }
            return out;
        }
        if alpha.abs() < 1e-14 {
            let mut out = self.build_k_batch_general(mats, is_anti, Some(omega), thresh);
            for mat in &mut out {
                for v in mat.iter_mut() {
                    *v *= beta;
                }
            }
            return out;
        }
        if self.inner.gpu_ctx.is_some() {
            let mut std_k = self.build_k_batch_general(mats, is_anti, None, thresh);
            let lr_k = self.build_k_batch_general(mats, is_anti, Some(omega), thresh);
            for (s_m, l_m) in std_k.iter_mut().zip(lr_k.iter()) {
                for (sv, &lv) in s_m.iter_mut().zip(l_m.iter()) {
                    *sv = alpha * *sv + beta * lv;
                }
            }
            return std_k;
        }

        let n = self.inner.n_ao;
        let n_total = mats.len();
        assert_eq!(n_total, is_anti.len());
        if n_total == 0 {
            return Vec::new();
        }
        if n == 0 || self.inner.batches.is_empty() || self.inner.pairs.is_empty() {
            return vec![vec![0.0f64; n * n]; n_total];
        }
        let mut active_indices = Vec::with_capacity(n_total);
        for (idx, &m) in mats.iter().enumerate() {
            assert_eq!(m.len(), n * n);
            let max_abs = m.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
            if max_abs >= 1e-16 {
                active_indices.push(idx);
            }
        }
        let mut out = vec![vec![0.0f64; n * n]; n_total];
        if active_indices.is_empty() {
            return out;
        }
        let m_eff_all: Vec<Vec<f64>> = active_indices
            .par_iter()
            .map(|&idx| {
                let mut m_eff = vec![0.0f64; n * n];
                gemm_nn_into(n, n, n, mats[idx], &self.inner.r_fit, &mut m_eff);
                m_eff
            })
            .collect();
        let n_act = active_indices.len();
        let mut k_hats = vec![vec![0.0f64; n * n]; n_act];
        let max_vecs_cpu = ((128usize << 20)
            / (n.saturating_mul(COSX_BATCH_SIZE).saturating_mul(16).max(1)))
        .clamp(1, 16)
        .min(n_act);
        for v_start in (0..n_act).step_by(max_vecs_cpu) {
            let v_end = (v_start + max_vecs_cpu).min(n_act);
            let cpu_chunk = self.build_k_cpu_batches_multi_weighted(
                &self.inner.batches,
                &m_eff_all[v_start..v_end],
                alpha,
                beta,
                Some(omega),
                thresh,
            );
            for (vi, ks) in cpu_chunk.into_iter().enumerate() {
                k_hats[v_start + vi] = ks;
            }
        }
        for (act_i, &orig_idx) in active_indices.iter().enumerate() {
            out[orig_idx] = self.finalize_cosx_k_general(&k_hats[act_i], is_anti[orig_idx]);
        }
        out
    }

    pub fn overlap_matrix(&self) -> Matrix2D {
        Matrix2D {
            rows: self.inner.n_ao,
            cols: self.inner.n_ao,
            data: self.inner.s_exact.clone(),
        }
    }

    /// Computes exact 4-term variational analytical nuclear gradient components for COSX exchange
    /// $E_K = \sum_{\text{pass}} \sum_s \eta_s^{\text{pass}} \operatorname{Tr}(P_s K^{\text{COSX}}[P_s])$.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_exchange_gradient(
        &self,
        basis: &BasisSet,
        n_atoms: usize,
        spin_densities: &[&[f64]],
        std_etas: &[f64],
        lr_etas: &[f64],
        lr_omega: Option<f64>,
        thresh: f64,
    ) -> CosxGradientTerms {
        let is_anti = vec![false; spin_densities.len()];
        self.compute_exchange_gradient_general(
            basis,
            n_atoms,
            spin_densities,
            &is_anti,
            std_etas,
            lr_etas,
            lr_omega,
            thresh,
        )
    }

    /// Computes exact 4-term variational analytical nuclear gradient components for COSX exchange
    /// supporting both symmetric (is_anti[s] == false) and antisymmetric (is_anti[s] == true)
    /// density matrices:
    /// \ = \sum_{\text{pass}} \sum_s \eta_s^{\text{pass}} \operatorname{Tr}(P_s^T K^{\text{COSX}}[P_s])\$.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_exchange_gradient_general(
        &self,
        basis: &BasisSet,
        n_atoms: usize,
        spin_densities: &[&[f64]],
        is_anti: &[bool],
        std_etas: &[f64],
        lr_etas: &[f64],
        lr_omega: Option<f64>,
        thresh: f64,
    ) -> CosxGradientTerms {
        let n = self.inner.n_ao;
        let n_spins = spin_densities.len();
        assert_eq!(is_anti.len(), n_spins);
        assert_eq!(std_etas.len(), n_spins);
        assert_eq!(lr_etas.len(), n_spins);

        let total_pts = self.inner.total_pts;
        let mut grad_atoms = vec![[0.0f64; 3]; n_atoms];
        if n == 0 || total_pts == 0 || self.inner.batches.is_empty() || self.inner.pairs.is_empty() {
            return CosxGradientTerms {
                grad_atoms,
                s_bar: vec![0.0f64; n * n],
                becke_terms: Vec::new(),
            };
        }

        // Precompute M_s = P_s * R for each spin density
        let mut m_mats = Vec::with_capacity(n_spins);
        for p in spin_densities {
            assert_eq!(p.len(), n * n);
            let mut m_s = vec![0.0f64; n * n];
            gemm_nn_into(n, n, n, p, &self.inner.r_fit, &mut m_s);
            m_mats.push(m_s);
        }

        let ao_shells: Vec<CosxAoShell> = basis.shells.iter().map(CosxAoShell::from_shell).collect();

        // Precompute shift indices t+1, u+1, v+1 for Hermite order up to l_sum <= 6 (84 terms).
        let max_shift_terms = n_hermite_terms(6);
        let mut shift_x = vec![0usize; max_shift_terms];
        let mut shift_y = vec![0usize; max_shift_terms];
        let mut shift_z = vec![0usize; max_shift_terms];
        for d in 0..=6usize {
            for s in 0..=d {
                let t = d - s;
                for v in 0..=s {
                    let u = s - v;
                    let idx = hermite_tuv_idx(t, u, v);
                    shift_x[idx] = hermite_tuv_idx(t + 1, u, v);
                    shift_y[idx] = hermite_tuv_idx(t, u + 1, v);
                    shift_z[idx] = hermite_tuv_idx(t, u, v + 1);
                }
            }
        }

        let do_profile = std::env::var_os("CALCHEM_PROFILE").is_some();
        let t_grad0 = std::time::Instant::now();
        let mut herm_bound_g = [0.0f64; 120];
        let mut herm_deg_g = [0usize; 120];
        for d in 0..=7usize {
            for t in 0..=d {
                for u in 0..=(d - t) {
                    let v = d - t - u;
                    let h = hermite_tuv_idx(t, u, v);
                    herm_bound_g[h] = hermite_r_bound_factor(t, u, v);
                    herm_deg_g[h] = d;
                }
            }
        }

        // Precompute center-A derivative Hermite tensors ONLY for 2-center pairs (atom_a != atom_b)
        // along with rigorous gradient multipole bounds q_grad[0..=l_sum+1] for Term A screening.
        struct PrimDaTable {
            hx: Vec<f64>,
            hy: Vec<f64>,
            hz: Vec<f64>,
        }
        let pair_da_and_bounds: Vec<(Option<Vec<PrimDaTable>>, [f64; 8])> = self
            .inner
            .pairs
            .par_iter()
            .map(|sp| {
                let sh_a = &basis.shells[sp.shell_a];
                let sh_b = &basis.shells[sp.shell_b];
                let comps_a = sh_a.components();
                let comps_b = sh_b.components();
                let na = comps_a.len();
                let nb = comps_b.len();
                let la = sh_a.shell_type.angular_momentum() as usize;
                let lb = sh_b.shell_type.angular_momentum() as usize;
                let n_herm = sp.n_herm;
                let n_herm_g = n_hermite_terms(sp.l_sum + 1);
                let stride_t = sp.l_sum + 2;
                let stride_j = lb + 1;

                let prim_slice = &self.inner.prims[sp.prim_start..sp.prim_start + sp.n_prims];
                let mut q_grad = if sp.l_sum < 7 {
                    [0.0f64; 8]
                } else {
                    [f64::INFINITY; 8]
                };

                if sp.l_sum < 7 {
                    let nab = na * nb;
                    let max_d = sp.l_sum + 1;
                    let mut ab_deg = vec![0.0f64; nab * (max_d + 1)];
                    for pr in prim_slice {
                        let scale_g = pr.prefac / pr.gamma.sqrt();
                        let hc_base = &self.inner.h_coeff[pr.h_offset..];
                        for ab in 0..nab {
                            let hc = &hc_base[ab * n_herm..(ab + 1) * n_herm];
                            let dst = &mut ab_deg[ab * (max_d + 1)..(ab + 1) * (max_d + 1)];
                            for h in 0..n_herm {
                                let w = hc[h].abs() * scale_g;
                                if w != 0.0 {
                                    let sx = shift_x[h];
                                    let sy = shift_y[h];
                                    let sz = shift_z[h];
                                    let bm = herm_bound_g[sx].max(herm_bound_g[sy]).max(herm_bound_g[sz]);
                                    dst[herm_deg_g[sx]] += w * bm;
                                }
                            }
                        }
                    }
                    for k in 0..=max_d {
                        let mut mx = 0.0f64;
                        for ab in 0..nab {
                            mx = mx.max(ab_deg[ab * (max_d + 1) + k]);
                        }
                        q_grad[k] += mx;
                    }
                }

                if sp.atom_a == sp.atom_b {
                    return (None, q_grad);
                }

                let mut prim_tables = Vec::with_capacity(sp.n_prims);
                let mut ab_deg_da = if sp.l_sum < 7 {
                    vec![0.0f64; na * nb * (sp.l_sum + 2)]
                } else {
                    Vec::new()
                };
                for (pa_idx, pa) in sh_a.primitives.iter().enumerate() {
                    let alpha_a = pa.exponent;
                    let two_a = 2.0 * alpha_a;
                    let mut wa = [0.0f64; 10];
                    for (ia, &ca) in comps_a.iter().enumerate() {
                        wa[ia] = pa.coeff * sh_a.primitive_norm_for(pa_idx, ca);
                    }
                    for (pb_idx, pb) in sh_b.primitives.iter().enumerate() {
                        let gp = GaussianPair::new(pa.exponent, sh_a.center, pb.exponent, sh_b.center);
                        if gp.kab < 1e-18 {
                            continue;
                        }
                        let pr_i = prim_tables.len();
                        let scale_g = prim_slice[pr_i].prefac / prim_slice[pr_i].gamma.sqrt();
                        let mut wb = [0.0f64; 10];
                        for (ib, &cb) in comps_b.iter().enumerate() {
                            wb[ib] = pb.coeff * sh_b.primitive_norm_for(pb_idx, cb);
                        }
                        let ex = hermite_1d_table(la + 1, lb, gp.pa[0], gp.pb[0], gp.gamma);
                        let ey = hermite_1d_table(la + 1, lb, gp.pa[1], gp.pb[1], gp.gamma);
                        let ez = hermite_1d_table(la + 1, lb, gp.pa[2], gp.pb[2], gp.gamma);
                        let block = na * nb * n_herm_g;
                        let mut hx = vec![0.0f64; block];
                        let mut hy = vec![0.0f64; block];
                        let mut hz = vec![0.0f64; block];

                        for (ia, &ca) in comps_a.iter().enumerate() {
                            let (ax, ay, az) = (ca[0] as usize, ca[1] as usize, ca[2] as usize);
                            for (ib, &cb) in comps_b.iter().enumerate() {
                                let (bx, by, bz) = (cb[0] as usize, cb[1] as usize, cb[2] as usize);
                                let w_ab = wa[ia] * wb[ib];
                                let dst_off = (ia * nb + ib) * n_herm_g;

                                let ex_0 = &ex[(ax * stride_j + bx) * stride_t..];
                                let ey_0 = &ey[(ay * stride_j + by) * stride_t..];
                                let ez_0 = &ez[(az * stride_j + bz) * stride_t..];
                                let ex_p = &ex[((ax + 1) * stride_j + bx) * stride_t..];
                                let ey_p = &ey[((ay + 1) * stride_j + by) * stride_t..];
                                let ez_p = &ez[((az + 1) * stride_j + bz) * stride_t..];

                                let max_tx = ax + bx + 1;
                                let max_ty = ay + by + 1;
                                let max_tz = az + bz + 1;

                                let mut dex = [0.0f64; 10];
                                let mut dey = [0.0f64; 10];
                                let mut dez = [0.0f64; 10];
                                for t in 0..=max_tx {
                                    let mut v = two_a * ex_p[t];
                                    if ax > 0 && t <= (ax - 1 + bx) {
                                        v -= (ax as f64) * ex[((ax - 1) * stride_j + bx) * stride_t + t];
                                    }
                                    dex[t] = v;
                                }
                                for u in 0..=max_ty {
                                    let mut v = two_a * ey_p[u];
                                    if ay > 0 && u <= (ay - 1 + by) {
                                        v -= (ay as f64) * ey[((ay - 1) * stride_j + by) * stride_t + u];
                                    }
                                    dey[u] = v;
                                }
                                for v_idx in 0..=max_tz {
                                    let mut val = two_a * ez_p[v_idx];
                                    if az > 0 && v_idx <= (az - 1 + bz) {
                                        val -= (az as f64) * ez[((az - 1) * stride_j + bz) * stride_t + v_idx];
                                    }
                                    dez[v_idx] = val;
                                }

                                // dx term: dex[0..=max_tx] * ey_0[0..=ay+by] * ez_0[0..=az+bz]
                                for t in 0..=max_tx {
                                    let wt = w_ab * dex[t];
                                    for u in 0..=(ay + by) {
                                        let wtu = wt * ey_0[u];
                                        for v in 0..=(az + bz) {
                                            hx[dst_off + hermite_tuv_idx(t, u, v)] = wtu * ez_0[v];
                                        }
                                    }
                                }
                                // dy term: ex_0[0..=ax+bx] * dey[0..=max_ty] * ez_0[0..=az+bz]
                                for t in 0..=(ax + bx) {
                                    let wt = w_ab * ex_0[t];
                                    for u in 0..=max_ty {
                                        let wtu = wt * dey[u];
                                        for v in 0..=(az + bz) {
                                            hy[dst_off + hermite_tuv_idx(t, u, v)] = wtu * ez_0[v];
                                        }
                                    }
                                }
                                // dz term: ex_0[0..=ax+bx] * ey_0[0..=ay+by] * dez[0..=max_tz]
                                for t in 0..=(ax + bx) {
                                    let wt = w_ab * ex_0[t];
                                    for u in 0..=(ay + by) {
                                        let wtu = wt * ey_0[u];
                                        for v in 0..=max_tz {
                                            hz[dst_off + hermite_tuv_idx(t, u, v)] = wtu * dez[v];
                                        }
                                    }
                                }

                                if sp.l_sum < 7 {
                                    let max_d = sp.l_sum + 1;
                                    let dst = &mut ab_deg_da[(ia * nb + ib) * (max_d + 1)..(ia * nb + ib + 1) * (max_d + 1)];
                                    for h in 0..n_herm_g {
                                        let m_da = hx[dst_off + h].abs().max(hy[dst_off + h].abs()).max(hz[dst_off + h].abs());
                                        if m_da != 0.0 {
                                            dst[herm_deg_g[h]] += m_da * scale_g * herm_bound_g[h];
                                        }
                                    }
                                }
                            }
                        }
                        prim_tables.push(PrimDaTable { hx, hy, hz });
                    }
                }
                if sp.l_sum < 7 {
                    let max_d = sp.l_sum + 1;
                    for k in 0..=max_d {
                        let mut mx = 0.0f64;
                        for ab in 0..(na * nb) {
                            mx = mx.max(ab_deg_da[ab * (max_d + 1) + k]);
                        }
                        q_grad[k] += mx;
                    }
                }
                debug_assert_eq!(prim_tables.len(), sp.n_prims);
                (Some(prim_tables), q_grad)
            })
            .collect();

        let dt_da = t_grad0.elapsed().as_secs_f64();
        let mut dt_fg = 0.0f64;
        let mut dt_term_a = 0.0f64;

        // Batch point offsets across all batches
        let mut batch_pt_base = Vec::with_capacity(self.inner.batches.len());
        let mut pt_cursor = 0usize;
        for batch in &self.inner.batches {
            batch_pt_base.push(pt_cursor);
            pt_cursor += batch.coords.len();
        }
        let mut becke_f_tot = vec![0.0f64; total_pts];
        let mut r_bar = vec![0.0f64; n * n];

        let mut passes: Vec<(&[f64], Option<f64>)> = Vec::with_capacity(2);
        if std_etas.iter().any(|e| e.abs() > 1e-15) {
            passes.push((std_etas, None));
        }
        if lr_omega.is_some() && lr_etas.iter().any(|e| e.abs() > 1e-15) {
            passes.push((lr_etas, lr_omega));
        }

        let gpu_ctx = self.inner.gpu_ctx.as_ref();
        if self.inner.use_gpu && gpu_ctx.is_none() && !passes.is_empty() {
            self.inner
                .gpu_fallback_invocations
                .fetch_add(1, Ordering::Relaxed);
        }

        let mut has_high_l_pairs = false;
        let gpu_term_a_ctx: Option<GpuCosxGradTermACtx> = if gpu_ctx.is_some()
            && !passes.is_empty()
            && std::env::var_os("CALCHEM_COSX_GRAD_CPU_TERM_A").is_none()
        {
            let mut g_pairs = Vec::new();
            let mut g_prims = Vec::new();
            let mut g_da_hx = Vec::new();
            let mut g_da_hy = Vec::new();
            let mut g_da_hz = Vec::new();
            for (pair_idx, sp) in self.inner.pairs.iter().enumerate() {
                if sp.l_sum > 4 {
                    has_high_l_pairs = true;
                    continue;
                }
                let (ref da_tables_ref, ref q_grad_arr) = pair_da_and_bounds[pair_idx];
                let p_start = g_prims.len() as i32;
                let prim_slice = &self.inner.prims[sp.prim_start..sp.prim_start + sp.n_prims];
                for (pr_i, pr) in prim_slice.iter().enumerate() {
                    let da_off = if let Some(ref dt) = da_tables_ref {
                        let off = g_da_hx.len() as u64;
                        let d = &dt[pr_i];
                        g_da_hx.extend_from_slice(&d.hx);
                        g_da_hy.extend_from_slice(&d.hy);
                        g_da_hz.extend_from_slice(&d.hz);
                        off
                    } else {
                        u64::MAX
                    };
                    g_prims.push(CosxGradPrimGpu {
                        gamma: pr.gamma,
                        p: pr.p,
                        prefac: pr.prefac,
                        h_offset: pr.h_offset as u64,
                        da_offset: da_off,
                    });
                }
                let mut qg8 = [0.0f64; 8];
                let copy_len = q_grad_arr.len().min(8);
                qg8[..copy_len].copy_from_slice(&q_grad_arr[..copy_len]);
                g_pairs.push(CosxGradPairGpu {
                    pair_bound: sp.pair_bound,
                    p_center: sp.p_center,
                    p_radius: sp.p_radius,
                    q_grad: qg8,
                    atom_a: sp.atom_a as i32,
                    atom_b: sp.atom_b as i32,
                    ao_off_a: sp.ao_off_a as i32,
                    ao_off_b: sp.ao_off_b as i32,
                    na: sp.na as i32,
                    nb: sp.nb as i32,
                    l_sum: sp.l_sum as i32,
                    prim_start: p_start,
                    n_prims: sp.n_prims as i32,
                    n_herm: sp.n_herm as i32,
                    n_herm_g: n_hermite_terms(sp.l_sum + 1) as i32,
                    _pad: 0,
                });
            }
            GpuCosxGradTermACtx::upload(&g_pairs, &g_prims, &self.inner.h_coeff, &g_da_hx, &g_da_hy, &g_da_hz, n)
        } else {
            has_high_l_pairs = true;
            None
        };

        let max_pts_by_mem = if gpu_ctx.is_some() {
            ((64usize << 20) / (n * 16 + 24).max(1)).clamp(256, 8192)
        } else {
            ((384usize << 20) / (n * 16 + 24).max(1)).clamp(512, 200_000)
        };
        let mut b_idx = 0usize;
        while b_idx < self.inner.batches.len() {
            let start_b = b_idx;
            let mut chunk_pts = 0usize;
            while b_idx < self.inner.batches.len() {
                let add_pts = self.inner.batches[b_idx].coords.len();
                if chunk_pts > 0 && chunk_pts + add_pts > max_pts_by_mem {
                    break;
                }
                chunk_pts += add_pts;
                b_idx += 1;
            }
            let batch_slice = &self.inner.batches[start_b..b_idx];
            let chunk_pt_base = batch_pt_base[start_b];

            let mut flat_coords: Vec<[f64; 3]> = Vec::new();
            let mut flat_host_atoms: Vec<i32> = Vec::new();
            let mut batch_local_offsets = Vec::with_capacity(batch_slice.len());
            let mut cur_off = 0usize;
            for batch in batch_slice {
                batch_local_offsets.push(cur_off);
                if gpu_ctx.is_some() {
                    flat_coords.extend_from_slice(&batch.coords);
                    flat_host_atoms.extend(batch.host_atoms.iter().map(|&a| a as i32));
                }
                cur_off += batch.coords.len();
            }

            // Pre-pack flat_coords as f64 array ONLY for GPU contract_chunk
            let flat_coords_f64: Vec<f64> = if gpu_ctx.is_some() {
                flat_coords.iter().flat_map(|c| c.iter().copied()).collect()
            } else {
                Vec::new()
            };

            let n_shells = self.inner.n_shells;
            let shell_ranges = &self.inner.shell_ao_ranges;

            for &(etas, omega) in &passes {
                // (f_b, sh_fmax, sh_pt_fmax) per batch for active spins in this chunk
                let mut f_spins: Vec<Option<Vec<(Vec<f64>, Vec<f64>, Vec<f64>)>>> =
                    Vec::with_capacity(n_spins);
                let mut f_chunks_gpu: Vec<(f64, Vec<f64>, Vec<f64>)> = Vec::with_capacity(n_spins);

                for s in 0..n_spins {
                    let t_fg0 = std::time::Instant::now();
                    let eta = etas[s];
                    if eta.abs() <= 1e-15 {
                        f_spins.push(None);
                        continue;
                    }
                    let m_s = &m_mats[s];
                    let batch_f_mats: Vec<(Vec<f64>, Vec<f64>, Vec<f64>)> = batch_slice
                        .par_iter()
                        .map(|batch| {
                            let m = batch.ao_indices.len();
                            let b_len = batch.coords.len();
                            let mut m_sub = vec![0.0f64; n * m];
                            for row in 0..n {
                                let src = &m_s[row * n..(row + 1) * n];
                                let dst = &mut m_sub[row * m..(row + 1) * m];
                                for (j, &mu) in batch.ao_indices.iter().enumerate() {
                                    dst[j] = src[mu];
                                }
                            }
                            let mut f_b = vec![0.0f64; n * b_len];
                            gemm_nn_into(n, b_len, m, &m_sub, &batch.x_mat, &mut f_b);
                            let mut sh_fmax = vec![0.0f64; n_shells];
                            let mut sh_pt_fmax = vec![0.0f64; n_shells * b_len];
                            for (sh_idx, &(ao_off, nf)) in shell_ranges.iter().enumerate() {
                                let pt_dst = &mut sh_pt_fmax[sh_idx * b_len..(sh_idx + 1) * b_len];
                                for ao in ao_off..(ao_off + nf) {
                                    let row_s = &f_b[ao * b_len..(ao + 1) * b_len];
                                    for g in 0..b_len {
                                        let av = row_s[g].abs();
                                        if av > pt_dst[g] {
                                            pt_dst[g] = av;
                                        }
                                    }
                                }
                                let mut mx = 0.0f64;
                                for &v in pt_dst.iter() {
                                    if v > mx {
                                        mx = v;
                                    }
                                }
                                sh_fmax[sh_idx] = mx;
                            }
                            (f_b, sh_fmax, sh_pt_fmax)
                        })
                        .collect();

                    // Evaluate G_b = sum_lam A(r_g) F_b per batch (GPU chunk if available, else CPU)
                    let batch_g_mats: Vec<Vec<f64>> = if let Some(gpu) = gpu_ctx {
                        let mut f_chunk = vec![0.0f64; n * chunk_pts];
                        for ((batch, (f_b, _, _)), &off) in batch_slice
                            .iter()
                            .zip(batch_f_mats.iter())
                            .zip(batch_local_offsets.iter())
                        {
                            let b_len = batch.coords.len();
                            for row in 0..n {
                                f_chunk[row * chunk_pts + off..row * chunk_pts + off + b_len]
                                    .copy_from_slice(&f_b[row * b_len..(row + 1) * b_len]);
                            }
                        }
                        let ao_max: Vec<f64> = f_chunk
                            .par_chunks(chunk_pts)
                            .map(|row_slice| row_slice.iter().map(|v| v.abs()).fold(0.0f64, f64::max))
                            .collect();
                        let mut g_chunk = vec![0.0f64; n * chunk_pts];
                        let ok_chunk_gpu = gpu.contract_chunk(&flat_coords_f64, &f_chunk, &ao_max, &mut g_chunk, chunk_pts, omega, thresh);
                        if gpu_term_a_ctx.is_some() {
                            f_chunks_gpu.push((eta, f_chunk, ao_max));
                        }
                        if ok_chunk_gpu {
                            self.inner
                                .gpu_kernel_invocations
                                .fetch_add(1, Ordering::Relaxed);
                            batch_slice
                                .par_iter()
                                .zip(batch_local_offsets.par_iter())
                                .map(|(batch, &off)| {
                                    let b_len = batch.coords.len();
                                    let mut g_b = vec![0.0f64; n * b_len];
                                    for row in 0..n {
                                        g_b[row * b_len..(row + 1) * b_len]
                                            .copy_from_slice(&g_chunk[row * chunk_pts + off..row * chunk_pts + off + b_len]);
                                    }
                                    g_b
                                })
                                .collect()
                        } else {
                            self.inner
                                .gpu_fallback_invocations
                                .fetch_add(1, Ordering::Relaxed);
                            batch_slice
                                .par_iter()
                                .zip(batch_f_mats.par_iter())
                                .map(|(batch, (f_b, _, _))| {
                                    let mut g_b = vec![0.0f64; n * batch.coords.len()];
                                    self.contract_a_cpu_chunk(
                                        batch.center,
                                        batch.radius,
                                        &batch.coords,
                                        f_b,
                                        &mut g_b,
                                        omega,
                                        thresh,
                                    );
                                    g_b
                                })
                                .collect()
                        }
                    } else {
                        batch_slice
                            .par_iter()
                            .zip(batch_f_mats.par_iter())
                            .map(|(batch, (f_b, _, _))| {
                                let mut g_b = vec![0.0f64; n * batch.coords.len()];
                                self.contract_a_cpu_chunk(
                                    batch.center,
                                    batch.radius,
                                    &batch.coords,
                                    f_b,
                                    &mut g_b,
                                    omega,
                                    thresh,
                                );
                                g_b
                            })
                            .collect()
                    };

                    // Per-batch: accumulate K_hat directly per worker (zero per-batch n*n matrix alloc),
                    // H_sub = M_sub^T * G_b, moving-grid AO grad & f_tot
                    let (k_hat_s, batch_local_grad, local_fs) = batch_slice
                        .par_iter()
                        .enumerate()
                        .zip(batch_g_mats.par_iter())
                        .fold(
                            || {
                                (
                                    vec![0.0f64; n * n],
                                    vec![[0.0f64; 3]; n_atoms],
                                    Vec::<(usize, Vec<f64>)>::new(),
                                    Vec::<f64>::new(),
                                    Vec::<f64>::new(),
                                    Vec::<f64>::new(),
                                )
                            },
                            |(mut k_hat_acc, mut local_g, mut local_fs, mut k_sub, mut m_sub_t, mut h_sub),
                             ((local_b, batch), g_b)| {
                                let m = batch.ao_indices.len();
                                let b_len = batch.coords.len();

                                k_sub.resize(n * m, 0.0);
                                gemm_nt_into(n, m, b_len, g_b, &batch.x_mat, &mut k_sub);
                                for row in 0..n {
                                    let dst = &mut k_hat_acc[row * n..(row + 1) * n];
                                    let src = &k_sub[row * m..(row + 1) * m];
                                    for (j, &mu) in batch.ao_indices.iter().enumerate() {
                                        dst[mu] += src[j];
                                    }
                                }

                                // M_sub_T is (m x n) so gemm_nn_into(m, b_len, n, &m_sub_t, g_b, &mut h_sub)
                                m_sub_t.resize(m * n, 0.0);
                                for (j, &mu) in batch.ao_indices.iter().enumerate() {
                                    let dst = &mut m_sub_t[j * n..(j + 1) * n];
                                    for row in 0..n {
                                        dst[row] = m_s[row * n + mu];
                                    }
                                }
                                h_sub.resize(m * b_len, 0.0);
                                gemm_nn_into(m, b_len, n, &m_sub_t, g_b, &mut h_sub);

                                let mut local_f = vec![0.0f64; b_len];
                                let mut dphi = [[0.0f64; 3]; 10];
                                for g in 0..b_len {
                                    let w_g = batch.weights[g];
                                    let sqrt_w = w_g.sqrt();
                                    let host = batch.host_atoms[g];
                                    let coords_g = batch.coords[g];
                                    let mut hx_sum = 0.0f64;
                                    for local_a in 0..m {
                                        hx_sum += h_sub[local_a * b_len + g] * batch.x_mat[local_a * b_len + g];
                                    }
                                    local_f[g] = (eta / w_g) * hx_sum;

                                    let mut local_a = 0usize;
                                    for &sh_idx in &batch.cand_shell_indices {
                                        let sh = &ao_shells[sh_idx];
                                        let nf = sh.n_functions();
                                        let at = sh.atom_index;
                                        if at == host {
                                            local_a += nf;
                                            continue;
                                        }
                                        eval_shell_grad_at_point(sh, coords_g, &mut dphi[..nf]);
                                        for ic in 0..nf {
                                            let vh = 2.0 * eta * sqrt_w * h_sub[(local_a + ic) * b_len + g];
                                            if vh.abs() > 1e-18 {
                                                for q in 0..3 {
                                                    let dv = vh * dphi[ic][q];
                                                    local_g[at][q] -= dv;
                                                    local_g[host][q] += dv;
                                                }
                                            }
                                        }
                                        local_a += nf;
                                    }
                                }
                                local_fs.push((local_b, local_f));
                                (k_hat_acc, local_g, local_fs, k_sub, m_sub_t, h_sub)
                            },
                        )
                        .map(|(k_hat_acc, local_g, local_fs, _, _, _)| (k_hat_acc, local_g, local_fs))
                        .reduce(
                            || (vec![0.0f64; n * n], vec![[0.0f64; 3]; n_atoms], Vec::new()),
                            |(mut ka, mut ga, mut fa), (kb, gb, mut fb)| {
                                for (x, &y) in ka.iter_mut().zip(kb.iter()) {
                                    *x += y;
                                }
                                for a in 0..n_atoms {
                                    for q in 0..3 {
                                        ga[a][q] += gb[a][q];
                                    }
                                }
                                fa.append(&mut fb);
                                (ka, ga, fa)
                            },
                        );

                    for a in 0..n_atoms {
                        for q in 0..3 {
                            grad_atoms[a][q] += batch_local_grad[a][q];
                        }
                    }
                    for (local_b, local_f) in local_fs {
                        let local_off = batch_local_offsets[local_b];
                        let dst_f = &mut becke_f_tot[chunk_pt_base + local_off..chunk_pt_base + local_off + local_f.len()];
                        for (d, &v) in dst_f.iter_mut().zip(local_f.iter()) {
                            *d += v;
                        }
                    }

                    // r_bar += (2.0 * eta) * (P_s^T * K_hat_s); for antisymmetric P_s, P_s^T = -P_s.
                    let mut p_khat = vec![0.0f64; n * n];
                    gemm_nn_into(n, n, n, spin_densities[s], &k_hat_s, &mut p_khat);
                    let two_eta = if is_anti[s] { -2.0 * eta } else { 2.0 * eta };
                    for (rb, &pk) in r_bar.iter_mut().zip(p_khat.iter()) {
                        *rb += two_eta * pk;
                    }

                    f_spins.push(Some(batch_f_mats));
                    dt_fg += t_fg0.elapsed().as_secs_f64();
                }

                let t_ta0 = std::time::Instant::now();
                let ta_screen_ns = std::sync::atomic::AtomicU64::new(0);
                let ta_kernel_ns = std::sync::atomic::AtomicU64::new(0);
                let ta_act_pts = std::sync::atomic::AtomicU64::new(0);
                let ta_blocks = std::sync::atomic::AtomicU64::new(0);
                let ta_groups = std::sync::atomic::AtomicU64::new(0);

                let mut gpu_term_a_ok = false;
                if let Some(ref gctx) = gpu_term_a_ctx {
                    if !f_chunks_gpu.is_empty() && f_chunks_gpu.len() <= 2 {
                        let ns_act = f_chunks_gpu.len();
                        let mut f_packed = Vec::with_capacity(ns_act * n * chunk_pts);
                        let mut ao_max_act = vec![0.0f64; n];
                        for (_, fc, am) in &f_chunks_gpu {
                            f_packed.extend_from_slice(fc);
                            for i in 0..n {
                                if am[i] > ao_max_act[i] {
                                    ao_max_act[i] = am[i];
                                }
                            }
                        }
                        let eta0 = f_chunks_gpu[0].0;
                        let eta1 = if ns_act > 1 { f_chunks_gpu[1].0 } else { 0.0 };
                        let mut grad_gpu_out = vec![0.0f64; n_atoms * 3];
                        if gctx.run_chunk(
                            &flat_coords_f64,
                            &flat_host_atoms,
                            &f_packed,
                            &ao_max_act,
                            eta0,
                            eta1,
                            ns_act,
                            chunk_pts,
                            n_atoms,
                            omega,
                            thresh,
                            &mut grad_gpu_out,
                        ) {
                            self.inner.gpu_kernel_invocations.fetch_add(1, Ordering::Relaxed);
                            for a in 0..n_atoms {
                                for q in 0..3 {
                                    grad_atoms[a][q] += grad_gpu_out[a * 3 + q];
                                }
                            }
                            gpu_term_a_ok = true;
                        }
                    }
                }

                // Term A: batch-screened 3c1e potential derivative (CPU fallback / l_sum > 4 only)
                let term_a_grad: Vec<[f64; 3]> = if gpu_term_a_ok && !has_high_l_pairs {
                    vec![[0.0; 3]; n_atoms]
                } else { self
                    .inner
                    .pairs
                    .par_iter()
                    .enumerate()
                    .filter(|(_, sp)| !(gpu_term_a_ok && sp.l_sum <= 4))
                    .fold(
                        || {
                            (
                                vec![[0.0f64; 3]; n_atoms],
                                vec![Vec::<[f64; 3]>::new(); n_atoms],
                                vec![Vec::<f64>::new(); n_atoms],
                                Vec::<f64>::new(),
                                Vec::<f64>::new(),
                                Vec::<f64>::new(),
                            )
                        },
                        |(
                            mut local_grad,
                            mut host_pts,
                            mut host_d_act,
                            mut d_row,
                            mut r_mat,
                            mut m_mat,
                        ),
                         (pair_idx, sp)| {
                            let same_ab = sp.atom_a == sp.atom_b;
                            let (ref da_tables_ref, ref q_grad) = pair_da_and_bounds[pair_idx];
                            let da_tables_opt = da_tables_ref.as_ref();
                            let off_a = sp.ao_off_a;
                            let off_b = sp.ao_off_b;
                            let na = sp.na;
                            let nb = sp.nb;
                            let nab = na * nb;
                            let mult_ab = if off_a != off_b { 2.0 } else { 1.0 };
                            let n_herm = sp.n_herm;
                            let n_herm_g = n_hermite_terms(sp.l_sum + 1);
                            let prim_slice = &self.inner.prims[sp.prim_start..sp.prim_start + sp.n_prims];

                            let mut r_col = [0.0f64; 120];
                            d_row.resize(nab, 0.0);
                            m_mat.resize(nab * n_herm_g, 0.0);
                            for h in 0..n_atoms {
                                host_pts[h].clear();
                                host_d_act[h].clear();
                            }

                            let t_s0 = if do_profile { Some(std::time::Instant::now()) } else { None };
                            for (local_b, batch) in batch_slice.iter().enumerate() {
                                let dx = sp.p_center[0] - batch.center[0];
                                let dy = sp.p_center[1] - batch.center[1];
                                let dz = sp.p_center[2] - batch.center[2];
                                let d2 = dx * dx + dy * dy + dz * dz;
                                let reach = sp.p_radius + batch.radius;
                                let eff_grad_box = if d2 > reach * reach && sp.l_sum < 7 {
                                    let d_box = d2.sqrt() - reach;
                                    if d_box > 1e-6 {
                                        let inv_d = 1.0 / d_box;
                                        let mut pwr = inv_d;
                                        let mut mb = 0.0f64;
                                        for k in 0..=(sp.l_sum + 1) {
                                            mb += q_grad[k] * pwr;
                                            pwr *= inv_d;
                                        }
                                        mb
                                    } else {
                                        f64::INFINITY
                                    }
                                } else {
                                    f64::INFINITY
                                };

                                let mut sum_box = 0.0f64;
                                for s in 0..n_spins {
                                    let Some(ref bf) = f_spins[s] else {
                                        continue;
                                    };
                                    let fmax = &bf[local_b].1;
                                    sum_box += etas[s].abs() * mult_ab * fmax[sp.shell_a] * fmax[sp.shell_b];
                                }
                                let thresh_ta = thresh * 0.01;
                                if sum_box == 0.0 || sum_box * eff_grad_box < thresh_ta || sum_box * sp.pair_bound < thresh_ta {
                                    continue;
                                }

                                let b_len = batch.coords.len();
                                let bound_pt = eff_grad_box.min(sp.pair_bound);
                                let pt_thresh_eff = thresh_ta / (bound_pt.max(1e-300) * mult_ab);
                                for g in 0..b_len {
                                    let h_atom = batch.host_atoms[g];
                                    if same_ab && sp.atom_a == h_atom {
                                        continue;
                                    }
                                    {
                                        let mut pt_sum = 0.0f64;
                                        for s in 0..n_spins {
                                            let Some(ref bf) = f_spins[s] else {
                                                continue;
                                            };
                                            let pt_fmax = &bf[local_b].2;
                                            pt_sum += etas[s].abs()
                                                * pt_fmax[sp.shell_a * b_len + g]
                                                * pt_fmax[sp.shell_b * b_len + g];
                                        }
                                        if pt_sum < pt_thresh_eff {
                                            continue;
                                        }
                                    }
                                    d_row.fill(0.0);
                                    for s in 0..n_spins {
                                        let Some(ref bf) = f_spins[s] else {
                                            continue;
                                        };
                                        let f_b = &bf[local_b].0;
                                        let w_s = etas[s] * mult_ab;
                                        for ia in 0..na {
                                            let fa_v = w_s * f_b[(off_a + ia) * b_len + g];
                                            if fa_v == 0.0 {
                                                continue;
                                            }
                                            for ib in 0..nb {
                                                d_row[ia * nb + ib] +=
                                                    fa_v * f_b[(off_b + ib) * b_len + g];
                                            }
                                        }
                                    }
                                    let max_d = d_row.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
                                    if sp.pair_bound * max_d >= thresh_ta && eff_grad_box * max_d >= thresh_ta {
                                        host_pts[h_atom].push(batch.coords[g]);
                                        host_d_act[h_atom].extend_from_slice(&d_row);
                                    }
                                }
                            }

                            if let Some(ts) = t_s0 {
                                ta_screen_ns.fetch_add(ts.elapsed().as_nanos() as u64, Ordering::Relaxed);
                            }
                            let t_k0 = if do_profile { Some(std::time::Instant::now()) } else { None };
                            for h_atom in 0..n_atoms {
                                let active_pts = &host_pts[h_atom];
                                let n_act = active_pts.len();
                                if n_act == 0 {
                                    continue;
                                }
                                if do_profile {
                                    ta_act_pts.fetch_add(n_act as u64, Ordering::Relaxed);
                                    ta_blocks.fetch_add(n_act.div_ceil(16) as u64, Ordering::Relaxed);
                                    ta_groups.fetch_add(1, Ordering::Relaxed);
                                }
                                let d_act = &host_d_act[h_atom];

                                if sp.l_sum < 7 {
                                    #[cfg(target_arch = "x86_64")]
                                    let use_avx512 = std::is_x86_feature_detected!("avx512f")
                                        && std::is_x86_feature_detected!("fma");
                                    #[cfg(target_arch = "x86_64")]
                                    let use_avx2 = !use_avx512
                                        && std::is_x86_feature_detected!("avx2")
                                        && std::is_x86_feature_detected!("fma");
                                    let boys_tbl = crate::boys::boys_table_16_ref();

                                    let n_blocks = n_act.div_ceil(16);
                                    let mut d_blocks = vec![[0.0f64; 16]; n_blocks * nab];
                                    let mut blk_pts: Vec<[[f64; 3]; 16]> = Vec::with_capacity(n_blocks);
                                    let mut blk_chunks: Vec<usize> = Vec::with_capacity(n_blocks);
                                    for b in 0..n_blocks {
                                        let start = b * 16;
                                        let end = (start + 16).min(n_act);
                                        let chunk = end - start;
                                        let mut pts16 = [[0.0f64; 3]; 16];
                                        for c in 0..chunk {
                                            pts16[c] = active_pts[start + c];
                                            let src = &d_act[(start + c) * nab..(start + c + 1) * nab];
                                            for ab in 0..nab {
                                                d_blocks[b * nab + ab][c] = src[ab];
                                            }
                                        }
                                        for c in chunk..16 {
                                            pts16[c] = pts16[0];
                                        }
                                        blk_pts.push(pts16);
                                        blk_chunks.push(chunk);
                                    }

                                    for (pr_i, pr) in prim_slice.iter().enumerate() {
                                        m_mat.fill(0.0);
                                        for b in 0..n_blocks {
                                            let d_slice = &d_blocks[b * nab..(b + 1) * nab];
                                            let pts16 = &blk_pts[b];
                                            let chunk = blk_chunks[b];
                                            #[cfg(target_arch = "x86_64")]
                                            {
                                                if use_avx512 {
                                                    unsafe {
                                                        term_a_accum_m_block16_avx512(
                                                            sp.l_sum + 1,
                                                            nab,
                                                            n_herm_g,
                                                            pr,
                                                            pts16,
                                                            d_slice,
                                                            chunk,
                                                            omega,
                                                            boys_tbl,
                                                            &mut m_mat,
                                                        );
                                                    }
                                                } else if use_avx2 {
                                                    unsafe {
                                                        term_a_accum_m_block16_avx2(
                                                            sp.l_sum + 1,
                                                            nab,
                                                            n_herm_g,
                                                            pr,
                                                            pts16,
                                                            d_slice,
                                                            chunk,
                                                            omega,
                                                            &mut m_mat,
                                                        );
                                                    }
                                                } else {
                                                    term_a_accum_m_block16_core(
                                                        sp.l_sum + 1,
                                                        nab,
                                                        n_herm_g,
                                                        pr,
                                                        pts16,
                                                        d_slice,
                                                        chunk,
                                                        omega,
                                                        &mut m_mat,
                                                    );
                                                }
                                            }
                                            #[cfg(not(target_arch = "x86_64"))]
                                            {
                                                term_a_accum_m_block16_core(
                                                    sp.l_sum + 1,
                                                    nab,
                                                    n_herm_g,
                                                    pr,
                                                    pts16,
                                                    d_slice,
                                                    chunk,
                                                    omega,
                                                    &mut m_mat,
                                                );
                                            }
                                        }

                                        let hc_base = &self.inner.h_coeff[pr.h_offset..];
                                        let mut gr = [0.0f64; 3];
                                        for ab in 0..nab {
                                            let hc = &hc_base[ab * n_herm..(ab + 1) * n_herm];
                                            let mr = &m_mat[ab * n_herm_g..(ab + 1) * n_herm_g];
                                            for h in 0..n_herm {
                                                let w = hc[h];
                                                gr[0] -= w * mr[shift_x[h]];
                                                gr[1] -= w * mr[shift_y[h]];
                                                gr[2] -= w * mr[shift_z[h]];
                                            }
                                        }

                                        if same_ab {
                                            for q in 0..3 {
                                                local_grad[sp.atom_a][q] -= gr[q];
                                                local_grad[h_atom][q] += gr[q];
                                            }
                                        } else if let Some(da_tables) = da_tables_opt {
                                            let da = &da_tables[pr_i];
                                            let mut ga = [0.0f64; 3];
                                            for idx in 0..(nab * n_herm_g) {
                                                let mv = m_mat[idx];
                                                ga[0] += da.hx[idx] * mv;
                                                ga[1] += da.hy[idx] * mv;
                                                ga[2] += da.hz[idx] * mv;
                                            }
                                            for q in 0..3 {
                                                let gb = -(ga[q] + gr[q]);
                                                local_grad[sp.atom_a][q] += ga[q];
                                                local_grad[sp.atom_b][q] += gb;
                                                local_grad[h_atom][q] += gr[q];
                                            }
                                        }
                                    }
                                    continue;
                                }

                                // Fallback for l_sum + 1 > 7
                                let mut d_mat = vec![0.0f64; nab * n_act];
                                for k in 0..n_act {
                                    let src = &d_act[k * nab..(k + 1) * nab];
                                    for ab in 0..nab {
                                        d_mat[ab * n_act + k] = src[ab];
                                    }
                                }
                                r_mat.resize(n_herm_g * n_act, 0.0);

                                for (pr_i, pr) in prim_slice.iter().enumerate() {
                                    for (k, &pt_c) in active_pts.iter().enumerate() {
                                        let pc = [
                                            pr.p[0] - pt_c[0],
                                            pr.p[1] - pt_c[1],
                                            pr.p[2] - pt_c[2],
                                        ];
                                        eval_md_r0(
                                            sp.l_sum + 1,
                                            pr.gamma,
                                            pr.prefac,
                                            pc,
                                            omega,
                                            &mut r_col[..n_herm_g],
                                        );
                                        for h in 0..n_herm_g {
                                            r_mat[h * n_act + k] = r_col[h];
                                        }
                                    }
                                    gemm_nt_into(nab, n_herm_g, n_act, &d_mat, &r_mat, &mut m_mat);

                                    let hc_base = &self.inner.h_coeff[pr.h_offset..];
                                    let mut gr = [0.0f64; 3];
                                    for ab in 0..nab {
                                        let hc = &hc_base[ab * n_herm..(ab + 1) * n_herm];
                                        let mr = &m_mat[ab * n_herm_g..(ab + 1) * n_herm_g];
                                        for h in 0..n_herm {
                                            let w = hc[h];
                                            gr[0] -= w * mr[shift_x[h]];
                                            gr[1] -= w * mr[shift_y[h]];
                                            gr[2] -= w * mr[shift_z[h]];
                                        }
                                    }

                                    if same_ab {
                                        for q in 0..3 {
                                            local_grad[sp.atom_a][q] -= gr[q];
                                            local_grad[h_atom][q] += gr[q];
                                        }
                                    } else if let Some(da_tables) = da_tables_opt {
                                        let da = &da_tables[pr_i];
                                        let mut ga = [0.0f64; 3];
                                        for idx in 0..(nab * n_herm_g) {
                                            let mv = m_mat[idx];
                                            ga[0] += da.hx[idx] * mv;
                                            ga[1] += da.hy[idx] * mv;
                                            ga[2] += da.hz[idx] * mv;
                                        }
                                        for q in 0..3 {
                                            let gb = -(ga[q] + gr[q]);
                                            local_grad[sp.atom_a][q] += ga[q];
                                            local_grad[sp.atom_b][q] += gb;
                                            local_grad[h_atom][q] += gr[q];
                                        }
                                    }
                                }
                            }
                            if let Some(tk) = t_k0 {
                                ta_kernel_ns.fetch_add(tk.elapsed().as_nanos() as u64, Ordering::Relaxed);
                            }
                            (local_grad, host_pts, host_d_act, d_row, r_mat, m_mat)
                        },
                    )
                    .map(|(g, _, _, _, _, _)| g)
                    .reduce(
                        || vec![[0.0; 3]; n_atoms],
                        |mut a, b| {
                            for i in 0..n_atoms {
                                for q in 0..3 {
                                    a[i][q] += b[i][q];
                                }
                            }
                            a
                        },
                    )
                };
                for a in 0..n_atoms {
                    for q in 0..3 {
                        grad_atoms[a][q] += term_a_grad[a][q];
                    }
                }
                dt_term_a += t_ta0.elapsed().as_secs_f64();
                if do_profile {
                    eprintln!(
                        "[cosx_term_a] wall={:.3}s screen_cpu={:.3}s kernel_cpu={:.3}s groups={} blocks={} act_pts={}",
                        t_ta0.elapsed().as_secs_f64(),
                        ta_screen_ns.load(Ordering::Relaxed) as f64 * 1e-9,
                        ta_kernel_ns.load(Ordering::Relaxed) as f64 * 1e-9,
                        ta_groups.load(Ordering::Relaxed),
                        ta_blocks.load(Ordering::Relaxed),
                        ta_act_pts.load(Ordering::Relaxed),
                    );
                }
            }
        }

        let t_sym0 = std::time::Instant::now();
        // Exact symmetric Loewner overlap-fitting adjoint -> (s_bar, s_num_bar)
        let (s_bar, s_num_bar) =
            sym_overlap_fit_adjoint(&r_bar, self.inner.overlap_factors.as_ref(), n);
        let dt_sym = t_sym0.elapsed().as_secs_f64();
        let t_tb0 = std::time::Instant::now();

        // Add s_num_bar contributions to moving-grid AO gradient and Becke f_tot
        if !s_num_bar.is_empty() {
            let snum_batch_res: Vec<(Vec<[f64; 3]>, Vec<f64>)> = self
                .inner
                .batches
                .par_iter()
                .map(|batch| {
                    let m = batch.ao_indices.len();
                    let b_len = batch.coords.len();
                    let mut s_sub = vec![0.0f64; m * m];
                    for (i, &mui) in batch.ao_indices.iter().enumerate() {
                        let src = &s_num_bar[mui * n..(mui + 1) * n];
                        let dst = &mut s_sub[i * m..(i + 1) * m];
                        for (j, &muj) in batch.ao_indices.iter().enumerate() {
                            dst[j] = src[muj];
                        }
                    }
                    let mut sx = vec![0.0f64; m * b_len];
                    gemm_nn_into(m, b_len, m, &s_sub, &batch.x_mat, &mut sx);

                    let mut local_f = vec![0.0f64; b_len];
                    let mut local_g = vec![[0.0f64; 3]; n_atoms];
                    let mut dphi = [[0.0f64; 3]; 10];
                    for g in 0..b_len {
                        let w_g = batch.weights[g];
                        let sqrt_w = w_g.sqrt();
                        let host = batch.host_atoms[g];
                        let coords_g = batch.coords[g];
                        let mut x_sx = 0.0f64;
                        for local_a in 0..m {
                            x_sx += sx[local_a * b_len + g] * batch.x_mat[local_a * b_len + g];
                        }
                        local_f[g] = x_sx / w_g;

                        let mut local_a = 0usize;
                        for &sh_idx in &batch.cand_shell_indices {
                            let sh = &ao_shells[sh_idx];
                            let nf = sh.n_functions();
                            let at = sh.atom_index;
                            if at == host {
                                local_a += nf;
                                continue;
                            }
                            eval_shell_grad_at_point(sh, coords_g, &mut dphi[..nf]);
                            for ic in 0..nf {
                                let vs = 2.0 * sqrt_w * sx[(local_a + ic) * b_len + g];
                                if vs.abs() > 1e-18 {
                                    for q in 0..3 {
                                        let dv = vs * dphi[ic][q];
                                        local_g[at][q] -= dv;
                                        local_g[host][q] += dv;
                                    }
                                }
                            }
                            local_a += nf;
                        }
                    }
                    (local_g, local_f)
                })
                .collect();

            for (base, (local_g, local_f)) in batch_pt_base.iter().zip(snum_batch_res.into_iter()) {
                for a in 0..n_atoms {
                    for q in 0..3 {
                        grad_atoms[a][q] += local_g[a][q];
                    }
                }
                let dst_f = &mut becke_f_tot[*base..*base + local_f.len()];
                for (d, &v) in dst_f.iter_mut().zip(local_f.iter()) {
                    *d += v;
                }
            }
        }

        let mut becke_terms = Vec::with_capacity(total_pts);
        for (base, batch) in batch_pt_base.iter().zip(self.inner.batches.iter()) {
            for g in 0..batch.coords.len() {
                let f_val = becke_f_tot[*base + g];
                if f_val.abs() > 1e-18 {
                    becke_terms.push((batch.host_atoms[g], batch.coords[g], batch.raw_weights[g], f_val));
                }
            }
        }

        if do_profile {
            eprintln!(
                "[cosx_grad_profile] da_tbl={dt_da:.3}s pass_fg={dt_fg:.3}s term_a={dt_term_a:.3}s sym={dt_sym:.3}s term_b={:.3}s",
                t_tb0.elapsed().as_secs_f64()
            );
        }

        CosxGradientTerms {
            grad_atoms,
            s_bar,
            becke_terms,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::one_electron::shell_nuclear_block_with_charges;
    use calchem_model::{Atom, Molecule};

    fn gpu_env_lock() -> std::sync::MutexGuard<'static, ()> {
        static GPU_ENV_MUTEX: std::sync::Mutex<()> = std::sync::Mutex::new(());
        GPU_ENV_MUTEX.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    fn test_cosx_3c1e_matches_nuclear_vrr() {
        let mol = Molecule::new(
            vec![
                Atom::from_angstrom("C", [0.1, -0.2, 0.3]).unwrap(),
                Atom::from_angstrom("S", [1.4, 0.5, -0.4]).unwrap(),
                Atom::from_angstrom("H", [-0.7, 0.9, 1.1]).unwrap(),
            ],
            0,
            1,
        );
        let bs = BasisSet::from_name("def2-tzvp", &mol).unwrap();
        let probe = [0.62, -0.15, 0.44];
        let mut dummy_mol = Molecule::new(vec![Atom::from_bohr("H", probe).unwrap()], 0, 1);
        dummy_mol.atoms[0].position_bohr = probe;

        let mut tested_f = false;
        let mut max_err = 0.0f64;
        for sh_a in &bs.shells {
            if sh_a.shell_type.angular_momentum() == 3 {
                tested_f = true;
            }
            for sh_b in &bs.shells {
                let md = eval_3c1e_shell_pair(sh_a, sh_b, probe, None);
                let ref_blk = shell_nuclear_block_with_charges(sh_a, sh_b, &dummy_mol, &[-1.0]);
                for (a, b) in md.iter().zip(ref_blk.data.iter()) {
                    max_err = max_err.max((a - b).abs());
                }
            }
        }
        assert!(tested_f, "def2-TZVP must include F shells");
        assert!(max_err < 1e-12, "3c1e MD vs nuclear_vrr max_err={max_err}");

        // Verify range-separated omega > 0 shrinks potential cleanly and stays positive for (s|s)
        let sh_s = &bs.shells[0];
        let v_full = eval_3c1e_shell_pair(sh_s, sh_s, probe, None)[0];
        let v_lr = eval_3c1e_shell_pair(sh_s, sh_s, probe, Some(0.33))[0];
        assert!(v_lr > 0.0 && v_lr < v_full);
    }

    #[test]
    fn test_cosx_overlap_fitting_identity_and_gpu_parity() {
        let _gpu_guard = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        struct EnvGuard(Option<std::ffi::OsString>);
        impl Drop for EnvGuard {
            fn drop(&mut self) {
                if let Some(v) = self.0.take() {
                    std::env::set_var("CALCHEM_MAX_GPU_MEM_MB", v);
                } else {
                    std::env::remove_var("CALCHEM_MAX_GPU_MEM_MB");
                }
            }
        }
        let _env = EnvGuard(std::env::var_os("CALCHEM_MAX_GPU_MEM_MB"));

        let mol = Molecule::new(
            vec![
                Atom::from_angstrom("O", [0.0, 0.0, 0.12]).unwrap(),
                Atom::from_angstrom("H", [0.0, 0.76, -0.47]).unwrap(),
                Atom::from_angstrom("H", [0.0, -0.76, -0.47]).unwrap(),
            ],
            0,
            1,
        );
        let bs = BasisSet::from_name("def2-tzvp", &mol).unwrap();
        let n = bs.n_ao;

        // Deterministic cubic quadrature sample points around H2O (21^3 = 9261 pts)
        let mut pts = Vec::new();
        let h = 0.55f64;
        let dv = h * h * h;
        for ix in -10..=10 {
            for iy in -10..=10 {
                for iz in -10..=10 {
                    pts.push(CosxGridPoint {
                        coords: [ix as f64 * h, iy as f64 * h, iz as f64 * h],
                        weight: dv,
                        raw_weight: dv,
                        host_atom: 0,
                    });
                }
            }
        }

        let cpu = CosxEngine::new(&bs, &pts, false);
        let s_exact = cpu.exact_overlap();
        let s_num = cpu.numerical_overlap();
        let r = cpu.overlap_fitting_matrix();

        // Check R * S_num * R^T == S_exact to < 1e-12
        let mut r_s = vec![0.0f64; n * n];
        gemm_nn_into(n, n, n, r, s_num, &mut r_s);
        let mut fit_s = vec![0.0f64; n * n];
        gemm_nt_into(n, n, n, &r_s, r, &mut fit_s);
        let fit_err = fit_s
            .iter()
            .zip(s_exact.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(fit_err < 1e-12, "Overlap fit R S_num R^T != S_exact: max_err={fit_err}");

        let mut p = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..=i {
                let v = 0.05 / (1.0 + ((i as f64) - (j as f64)).abs());
                p[i * n + j] = v;
                p[j * n + i] = v;
            }
        }
        let k_cpu = cpu.build_k(&p, None, 1e-12);
        let k_cpu_lr = cpu.build_k(&p, Some(0.33), 1e-12);

        if calchem_cuda::is_cuda_available() {
            let _gpu_guard = gpu_env_lock();
            let gpu = CosxEngine::new(&bs, &pts, true);
            let k_gpu = gpu.build_k(&p, None, 1e-12);
            let k_gpu_lr = gpu.build_k(&p, Some(0.33), 1e-12);
            assert!(gpu.gpu_kernel_invocations() >= 2);
            assert_eq!(gpu.gpu_fallback_invocations(), 0);
            let max_diff = k_cpu
                .iter()
                .zip(k_gpu.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            let max_diff_lr = k_cpu_lr
                .iter()
                .zip(k_gpu_lr.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            assert!(max_diff < 1e-11, "COSX GPU vs CPU max_diff={max_diff}");
            assert!(max_diff_lr < 1e-11, "COSX GPU vs CPU LR max_diff={max_diff_lr}");

            // Tight-VRAM test (1 MiB) must fall back cleanly to CPU with exact parity
            std::env::set_var("CALCHEM_MAX_GPU_MEM_MB", "1");
            let tight = CosxEngine::new(&bs, &pts, true);
            let k_tight = tight.build_k(&p, None, 1e-12);
            std::env::remove_var("CALCHEM_MAX_GPU_MEM_MB");
            assert!(tight.gpu_fallback_invocations() >= 1);
            let tight_diff = k_cpu
                .iter()
                .zip(k_tight.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            assert!(tight_diff < 1e-12, "Tight VRAM COSX fallback mismatch: {tight_diff}");
        }
    }

    #[test]
    fn test_cosx_build_k_pair_gpu_and_cpu_parity() {
        let mol = Molecule::new(
            vec![
                Atom::from_angstrom("S", [0.0, 0.0, 0.1]).unwrap(),
                Atom::from_angstrom("C", [-1.2, 0.4, -0.3]).unwrap(),
                Atom::from_angstrom("H", [1.1, -0.5, 0.2]).unwrap(),
            ],
            0,
            1,
        );
        let bs = BasisSet::from_name("def2-tzvp", &mol).unwrap();
        let n = bs.n_ao;
        let mut pts = Vec::new();
        for ix in -2..=2 {
            for iy in -2..=2 {
                for iz in -2..=2 {
                    pts.push(CosxGridPoint {
                        coords: [ix as f64 * 0.9, iy as f64 * 0.9, iz as f64 * 0.9],
                        weight: 0.729,
                        raw_weight: 0.729,
                        host_atom: 0,
                    });
                }
            }
        }
        let mut pa = vec![0.0f64; n * n];
        let mut pb = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..=i {
                let va = 0.05 / (1.0 + ((i as f64) - (j as f64)).abs());
                let vb = 0.03 / (1.0 + 0.5 * ((i as f64) - (j as f64)).abs())
                    * (1.0 + 0.2 * ((i + j) as f64).cos());
                pa[i * n + j] = va;
                pa[j * n + i] = va;
                pb[i * n + j] = vb;
                pb[j * n + i] = vb;
            }
        }
        let cpu = CosxEngine::new(&bs, &pts, false);
        let ka_ref = cpu.build_k(&pa, None, 1e-12);
        let kb_ref = cpu.build_k(&pb, None, 1e-12);
        let ka_lr_ref = cpu.build_k(&pa, Some(0.33), 1e-12);
        let kb_lr_ref = cpu.build_k(&pb, Some(0.33), 1e-12);

        let (ka_cpu, kb_cpu) = cpu.build_k_pair(&pa, &pb, None, 1e-12);
        let (ka_lr_cpu, kb_lr_cpu) = cpu.build_k_pair(&pa, &pb, Some(0.33), 1e-12);
        let cpu_diff = ka_ref
            .iter()
            .zip(ka_cpu.iter())
            .chain(kb_ref.iter().zip(kb_cpu.iter()))
            .chain(ka_lr_ref.iter().zip(ka_lr_cpu.iter()))
            .chain(kb_lr_ref.iter().zip(kb_lr_cpu.iter()))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(cpu_diff < 1e-12, "CPU build_k_pair mismatch: {cpu_diff}");

        if calchem_cuda::is_cuda_available() {
            let _gpu_guard = gpu_env_lock();
            let gpu = CosxEngine::new(&bs, &pts, true);
            let (ka_gpu, kb_gpu) = gpu.build_k_pair(&pa, &pb, None, 1e-12);
            let (ka_lr_gpu, kb_lr_gpu) = gpu.build_k_pair(&pa, &pb, Some(0.33), 1e-12);
            assert!(gpu.gpu_kernel_invocations() >= 2);
            assert_eq!(gpu.gpu_fallback_invocations(), 0);
            let gpu_diff = ka_ref
                .iter()
                .zip(ka_gpu.iter())
                .chain(kb_ref.iter().zip(kb_gpu.iter()))
                .chain(ka_lr_ref.iter().zip(ka_lr_gpu.iter()))
                .chain(kb_lr_ref.iter().zip(kb_lr_gpu.iter()))
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            assert!(gpu_diff < 1e-11, "GPU build_k_pair mismatch vs CPU: {gpu_diff}");

            std::env::set_var("CALCHEM_MAX_GPU_MEM_MB", "1");
            let tight = CosxEngine::new(&bs, &pts, true);
            let (ka_tight, kb_tight) = tight.build_k_pair(&pa, &pb, None, 1e-12);
            std::env::remove_var("CALCHEM_MAX_GPU_MEM_MB");
            assert!(tight.gpu_fallback_invocations() >= 1);
            let tight_diff = ka_ref
                .iter()
                .zip(ka_tight.iter())
                .chain(kb_ref.iter().zip(kb_tight.iter()))
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            assert!(tight_diff < 1e-12, "Tight VRAM build_k_pair fallback mismatch: {tight_diff}");
        }
    }

    #[test]
    fn test_cholesky_overlap_fit_adjoint_matches_fd() {
        let n = 5usize;
        // Build two distinct well-conditioned SPD matrices S and S_num
        let mut s = vec![0.0f64; n * n];
        let mut s_num = vec![0.0f64; n * n];
        let mut w = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..n {
                let d = (i as f64 - j as f64).abs();
                s[i * n + j] = (if i == j { 2.5 } else { 0.0 }) + 0.35 / (1.0 + d);
                s_num[i * n + j] = (if i == j { 2.1 } else { 0.0 }) + 0.30 / (1.0 + d) + 0.05 * ((i + j) as f64).sin() * 0.1;
                w[i * n + j] = 0.2 * ((i + 1) as f64) - 0.13 * ((j + 2) as f64) + 0.07 * ((i * 3 + j) as f64).cos();
            }
        }
        // Symmetrize s_num explicitly
        for i in 0..n {
            for j in 0..i {
                let v = 0.5 * (s_num[i * n + j] + s_num[j * n + i]);
                s_num[i * n + j] = v;
                s_num[j * n + i] = v;
            }
        }
        let (_r_fit, factors) = compute_sym_overlap_fit(&s, &s_num, n);
        let (s_bar, sn_bar) = sym_overlap_fit_adjoint(&w, factors.as_ref(), n);

        let eval_f = |sa: &[f64], sb: &[f64]| -> f64 {
            let (r, _) = compute_sym_overlap_fit(sa, sb, n);
            r.iter().zip(w.iter()).map(|(a, b)| a * b).sum()
        };

        let h = 1e-4;
        let mut max_err_s = 0.0f64;
        let mut max_err_sn = 0.0f64;
        for i in 0..n {
            for j in 0..=i {
                let mut sp1 = s.clone();
                let mut sm1 = s.clone();
                let mut sp2 = s.clone();
                let mut sm2 = s.clone();
                sp1[i * n + j] += h;
                sm1[i * n + j] -= h;
                sp2[i * n + j] += 2.0 * h;
                sm2[i * n + j] -= 2.0 * h;
                if i != j {
                    sp1[j * n + i] += h;
                    sm1[j * n + i] -= h;
                    sp2[j * n + i] += 2.0 * h;
                    sm2[j * n + i] -= 2.0 * h;
                }
                let fd_s = (-eval_f(&sp2, &s_num) + 8.0 * eval_f(&sp1, &s_num)
                    - 8.0 * eval_f(&sm1, &s_num)
                    + eval_f(&sm2, &s_num))
                    / (12.0 * h);
                let ana_s = if i == j { s_bar[i * n + j] } else { 2.0 * s_bar[i * n + j] };
                max_err_s = max_err_s.max((fd_s - ana_s).abs());

                let mut np1 = s_num.clone();
                let mut nm1 = s_num.clone();
                let mut np2 = s_num.clone();
                let mut nm2 = s_num.clone();
                np1[i * n + j] += h;
                nm1[i * n + j] -= h;
                np2[i * n + j] += 2.0 * h;
                nm2[i * n + j] -= 2.0 * h;
                if i != j {
                    np1[j * n + i] += h;
                    nm1[j * n + i] -= h;
                    np2[j * n + i] += 2.0 * h;
                    nm2[j * n + i] -= 2.0 * h;
                }
                let fd_sn = (-eval_f(&s, &np2) + 8.0 * eval_f(&s, &np1)
                    - 8.0 * eval_f(&s, &nm1)
                    + eval_f(&s, &nm2))
                    / (12.0 * h);
                let ana_sn = if i == j { sn_bar[i * n + j] } else { 2.0 * sn_bar[i * n + j] };
                max_err_sn = max_err_sn.max((fd_sn - ana_sn).abs());
            }
        }
        assert!(max_err_s < 1e-10, "Symmetric overlap-fit s_bar FD mismatch: {max_err_s}");
        assert!(max_err_sn < 1e-10, "Symmetric overlap-fit s_num_bar FD mismatch: {max_err_sn}");
    }

    #[test]
    fn test_cosx_3c1e_grad_matches_fd() {
        let mol = Molecule::new(
            vec![
                Atom::from_angstrom("O", [0.02, -0.04, 0.11]).unwrap(),
                Atom::from_angstrom("H", [0.09, 0.77, -0.45]).unwrap(),
                Atom::from_angstrom("H", [-0.06, -0.75, -0.48]).unwrap(),
            ],
            0,
            1,
        );
        let bs = BasisSet::from_name("def2-tzvp", &mol).unwrap();
        let n = bs.n_ao;
        let mut p = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..=i {
                let v = 0.04 / (1.0 + ((i as f64) - (j as f64)).abs());
                p[i * n + j] = v;
                p[j * n + i] = v;
            }
        }

        // Fixed cubic relative vectors anchored to atom 0 (host_atom = 0) with constant cell weight dv
        let mut rel_pts = Vec::new();
        let h_g = 0.85f64;
        let dv = h_g * h_g * h_g;
        for ix in -4..=4 {
            for iy in -4..=4 {
                for iz in -4..=4 {
                    rel_pts.push([ix as f64 * h_g, iy as f64 * h_g, iz as f64 * h_g]);
                }
            }
        }

        let build_pts = |m: &Molecule| -> Vec<CosxGridPoint> {
            let host_pos = m.atoms[0].position_bohr;
            rel_pts
                .iter()
                .map(|u| CosxGridPoint {
                    coords: [host_pos[0] + u[0], host_pos[1] + u[1], host_pos[2] + u[2]],
                    weight: dv,
                    raw_weight: dv,
                    host_atom: 0,
                })
                .collect()
        };

        let pts0 = build_pts(&mol);
        let eng0 = CosxEngine::new(&bs, &pts0, false);
        let eta_std = [-0.20];
        let eta_lr = [-0.15];
        let omega = Some(0.33);
        let terms = eng0.compute_exchange_gradient(&bs, mol.atoms.len(), &[&p], &eta_std, &eta_lr, omega, 1e-13);

        let mut ana = terms.grad_atoms.clone();
        let hs = 1e-4;
        for a in 0..mol.atoms.len() {
            for q in 0..3 {
                let mut mp1 = mol.clone();
                let mut mm1 = mol.clone();
                let mut mp2 = mol.clone();
                let mut mm2 = mol.clone();
                mp1.atoms[a].position_bohr[q] += hs;
                mm1.atoms[a].position_bohr[q] -= hs;
                mp2.atoms[a].position_bohr[q] += 2.0 * hs;
                mm2.atoms[a].position_bohr[q] -= 2.0 * hs;
                let sp1 = compute_overlap(&BasisSet::from_name("def2-tzvp", &mp1).unwrap()).data;
                let sm1 = compute_overlap(&BasisSet::from_name("def2-tzvp", &mm1).unwrap()).data;
                let sp2 = compute_overlap(&BasisSet::from_name("def2-tzvp", &mp2).unwrap()).data;
                let sm2 = compute_overlap(&BasisSet::from_name("def2-tzvp", &mm2).unwrap()).data;
                let mut tr = 0.0f64;
                for idx in 0..(n * n) {
                    let ds_ij = (-sp2[idx] + 8.0 * sp1[idx] - 8.0 * sm1[idx] + sm2[idx]) / (12.0 * hs);
                    tr += terms.s_bar[idx] * ds_ij;
                }
                ana[a][q] += tr;
            }
        }

        let eval_ek = |m: &Molecule| -> f64 {
            let bs_m = BasisSet::from_name("def2-tzvp", m).unwrap();
            let pts_m = build_pts(m);
            let eng_m = CosxEngine::new(&bs_m, &pts_m, false);
            let k_std = eng_m.build_k(&p, None, 1e-13);
            let k_lr = eng_m.build_k(&p, omega, 1e-13);
            let tr_std: f64 = p.iter().zip(k_std.iter()).map(|(a, b)| a * b).sum();
            let tr_lr: f64 = p.iter().zip(k_lr.iter()).map(|(a, b)| a * b).sum();
            eta_std[0] * tr_std + eta_lr[0] * tr_lr
        };

        let step = 1e-4;
        let mut max_err = 0.0f64;
        for a in 0..mol.atoms.len() {
            for q in 0..3 {
                let mut mp = mol.clone();
                let mut mm = mol.clone();
                mp.atoms[a].position_bohr[q] += step;
                mm.atoms[a].position_bohr[q] -= step;
                let fd = (eval_ek(&mp) - eval_ek(&mm)) / (2.0 * step);
                max_err = max_err.max((ana[a][q] - fd).abs());
            }
        }
        assert!(max_err < 1e-8, "COSX fixed-density gradient FD mismatch: max_err={max_err}");
    }

    #[test]
    fn test_cosx_batch_general_sym_anti_gpu_and_cpu_parity() {
        let mol = Molecule::new(
            vec![
                Atom::from_angstrom("O", [0.0, 0.0, 0.117]).unwrap(),
                Atom::from_angstrom("H", [0.0, 0.757, -0.469]).unwrap(),
                Atom::from_angstrom("H", [0.0, -0.757, -0.469]).unwrap(),
            ],
            0,
            1,
        );
        let bs = BasisSet::from_name("6-31g(d,p)", &mol).unwrap();
        let n = bs.n_ao;

        let mut pts = Vec::new();
        let h_g = 0.65f64;
        let dv = h_g * h_g * h_g;
        for ix in -6..=6 {
            for iy in -6..=6 {
                for iz in -6..=6 {
                    pts.push(CosxGridPoint {
                        coords: [ix as f64 * h_g, iy as f64 * h_g, iz as f64 * h_g],
                        weight: dv,
                        raw_weight: dv,
                        host_atom: 0,
                    });
                }
            }
        }

        // Build 2 symmetric + 2 antisymmetric test transition densities
        let mut s0 = vec![0.0f64; n * n];
        let mut s1 = vec![0.0f64; n * n];
        let mut a0 = vec![0.0f64; n * n];
        let mut a1 = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..=i {
                let vs0 = ((i + 1) as f64 * 0.17 + (j + 1) as f64 * 0.11).sin() * 0.25;
                let vs1 = ((i * 3 + j + 2) as f64 * 0.23).cos() * 0.19;
                s0[i * n + j] = vs0;
                s0[j * n + i] = vs0;
                s1[i * n + j] = vs1;
                s1[j * n + i] = vs1;
                if i != j {
                    let va0 = ((i as f64 - j as f64) * 0.31 + (i + j) as f64 * 0.07).sin() * 0.21;
                    let va1 = (i as f64 * 0.29 - j as f64 * 0.13).cos() * 0.15;
                    a0[i * n + j] = va0;
                    a0[j * n + i] = -va0;
                    a1[i * n + j] = va1;
                    a1[j * n + i] = -va1;
                }
            }
        }
        let mats: Vec<&[f64]> = vec![&s0, &a0, &s1, &a1];
        let is_anti = [false, true, false, true];

        let eng_cpu = CosxEngine::new(&bs, &pts, false);
        let _gpu_guard = gpu_env_lock();
        let eng_gpu = CosxEngine::new(&bs, &pts, true);

        for omega in [None, Some(0.33)] {
            let k_cpu = eng_cpu.build_k_batch_general(&mats, &is_anti, omega, 1e-13);
            let k_gpu = eng_gpu.build_k_batch_general(&mats, &is_anti, omega, 1e-13);

            // Check symmetry/antisymmetry and single-call build_k consistency for symmetric matrices
            let k_single_s0 = eng_cpu.build_k(&s0, omega, 1e-13);
            let max_single_err = k_cpu[0]
                .iter()
                .zip(k_single_s0.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            assert!(
                max_single_err < 1e-13,
                "COSX batch sym vs single build_k mismatch (omega={omega:?}): {max_single_err:.3e}"
            );

            for (v, &anti) in is_anti.iter().enumerate() {
                for i in 0..n {
                    for j in 0..n {
                        let expected = if anti {
                            -k_cpu[v][j * n + i]
                        } else {
                            k_cpu[v][j * n + i]
                        };
                        assert!(
                            (k_cpu[v][i * n + j] - expected).abs() < 1e-14,
                            "Symmetry/antisymmetry violated for vec={v}"
                        );
                    }
                }
                let max_gpu_err = k_cpu[v]
                    .iter()
                    .zip(k_gpu[v].iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f64, f64::max);
                assert!(
                    max_gpu_err < 1e-12,
                    "COSX batch GPU vs CPU mismatch (vec={v}, omega={omega:?}): {max_gpu_err:.3e}"
                );
            }

            // Verify tight VRAM fallback parity on H2O 6-31g(d,p)
            if omega.is_none() && calchem_cuda::is_cuda_available() {
                std::env::set_var("CALCHEM_MAX_GPU_MEM_MB", "1");
                let tight = CosxEngine::new(&bs, &pts, true);
                let k_tight = tight.build_k_batch_general(&mats, &is_anti, None, 1e-13);
                std::env::remove_var("CALCHEM_MAX_GPU_MEM_MB");
                assert!(tight.gpu_fallback_invocations() >= 1);
                for v in 0..mats.len() {
                    let tight_err = k_cpu[v]
                        .iter()
                        .zip(k_tight[v].iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f64, f64::max);
                    assert!(
                        tight_err < 1e-12,
                        "Tight VRAM COSX batch fallback mismatch (vec={v}): {tight_err:.3e}"
                    );
                }
            }
        }

        if calchem_cuda::is_cuda_available() {
            assert!(
                eng_gpu.gpu_kernel_invocations() >= 2 && eng_gpu.gpu_fallback_invocations() == 0,
                "Expected clean GPU COSX batch invocations: k={}, fb={}",
                eng_gpu.gpu_kernel_invocations(),
                eng_gpu.gpu_fallback_invocations()
            );
            // Also verify end-to-end GPU-resident X GEMM fast path (thresh = 1e-11)
            let k_cpu_11 = eng_cpu.build_k_batch_general(&mats, &is_anti, None, 1e-11);
            let k_res_11 = eng_gpu.build_k_batch_general(&mats, &is_anti, None, 1e-11);
            for v in 0..mats.len() {
                let err = k_cpu_11[v]
                    .iter()
                    .zip(k_res_11[v].iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f64, f64::max);
                assert!(
                    err < 1e-5,
                    "GPU-resident COSX GEMM batch mismatch (vec={v}): {err:.3e}"
                );
            }
            let k_single_cpu = eng_cpu.build_k(&s0, None, 1e-11);
            let k_single_res = eng_gpu.build_k(&s0, None, 1e-11);
            let err_s0_res = k_single_cpu
                .iter()
                .zip(k_single_res.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            assert!(
                err_s0_res < 1e-5,
                "GPU-resident COSX GEMM single build_k mismatch: {err_s0_res:.3e}"
            );
            assert_eq!(eng_gpu.gpu_fallback_invocations(), 0);
        }

        // Exact accuracy & sign verification against Direct-4c on H2/STO-3G (resolved by cubic grid)
        let h2 = Molecule::new(
            vec![
                Atom::from_angstrom("H", [0.0, 0.0, 0.0]).unwrap(),
                Atom::from_angstrom("H", [0.0, 0.0, 0.74]).unwrap(),
            ],
            0,
            1,
        );
        let bs_h2 = BasisSet::from_name("sto-3g", &h2).unwrap();
        let nh = bs_h2.n_ao;
        let mut h2_pts = Vec::new();
        let hh = 0.35f64;
        let dvh = hh * hh * hh;
        for ix in -8..=8 {
            for iy in -8..=8 {
                for iz in -8..=10 {
                    h2_pts.push(CosxGridPoint {
                        coords: [ix as f64 * hh, iy as f64 * hh, iz as f64 * hh],
                        weight: dvh,
                        raw_weight: dvh,
                        host_atom: 0,
                    });
                }
            }
        }
        let sh2 = vec![0.4, 0.15, 0.15, 0.35];
        let ah2 = vec![0.0, 0.25, -0.25, 0.0];
        let eng_h2 = CosxEngine::new(&bs_h2, &h2_pts, true);
        let k_h2 = eng_h2.build_k_batch_general(&[&sh2, &ah2], &[false, true], None, 1e-13);
        let direct_h2 = crate::DirectFockEngine::new(&bs_h2, 1e-13);
        let (_, k_ex_s, k_ex_a) = direct_h2.build_tddft_response_batch(
            &bs_h2,
            &[Matrix2D { rows: nh, cols: nh, data: sh2 }],
            &[Matrix2D { rows: nh, cols: nh, data: ah2 }],
            false,
            true,
            None,
            1e-13,
        );
        let err_s = k_h2[0]
            .iter()
            .zip(k_ex_s[0].data.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        let err_a = k_h2[1]
            .iter()
            .zip(k_ex_a[0].data.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            err_s < 5e-3 && err_a < 1e-3,
            "H2 COSX batch vs exact Direct-4c mismatch: err_s={err_s:.3e}, err_a={err_a:.3e}"
        );
    }

    #[test]
    fn test_cosx_multipole_bound_and_rsh_fusion_parity() {
        let mol = Molecule::new(
            vec![
                Atom::from_angstrom("C", [0.0, 0.0, 0.0]).unwrap(),
                Atom::from_angstrom("F", [1.35, 0.25, -0.15]).unwrap(),
                Atom::from_angstrom("H", [-0.6, 0.9, 0.4]).unwrap(),
            ],
            0,
            1,
        );
        let basis = BasisSet::from_name("6-311+g(d,p)", &mol).unwrap();
        let n = basis.n_ao;
        let mut pts = Vec::new();
        let h = 0.7f64;
        let dv = h * h * h;
        for ix in -4..=6 {
            for iy in -3..=5 {
                for iz in -3..=4 {
                    pts.push(CosxGridPoint {
                        coords: [ix as f64 * h, iy as f64 * h, iz as f64 * h],
                        weight: dv,
                        raw_weight: dv,
                        host_atom: 0,
                    });
                }
            }
        }
        let eng = CosxEngine::new(&basis, &pts, false);

        // 1) Verify unconditional multipole bound holds across all batches and both omega regimes
        for sp in &eng.inner.pairs {
            let sh_a = &basis.shells[sp.shell_a];
            let sh_b = &basis.shells[sp.shell_b];
            for batch in &eng.inner.batches {
                let bnd = sp.effective_bound(batch.center, batch.radius);
                let pt = batch.coords[0];
                for &om in &[None, Some(0.2)] {
                    let a_exact = eval_3c1e_shell_pair(sh_a, sh_b, pt, om);
                    let max_val = a_exact.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
                    assert!(
                        max_val <= bnd * (1.0 + 1e-11) + 1e-15,
                        "COSX box bound violated: pair=({},{}), l_sum={}, omega={:?}, max={:.6e} > bound={:.6e}",
                        sp.shell_a,
                        sp.shell_b,
                        sp.l_sum,
                        om,
                        max_val,
                        bnd
                    );
                }
            }
        }

        // 2) Verify fused RSH matches separate std + lr calls to < 1e-12
        let mut pa = vec![0.0f64; n * n];
        let mut pb = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..=i {
                let va = ((i * 7 + j * 3 + 1) % 13) as f64 * 0.02 - 0.1;
                let vb = ((i * 5 + j * 11 + 2) % 17) as f64 * 0.015 - 0.08;
                pa[i * n + j] = va;
                pa[j * n + i] = va;
                pb[i * n + j] = vb;
                pb[j * n + i] = vb;
            }
        }
        let mut anti = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..i {
                let v = ((i + j) % 5) as f64 * 0.03;
                anti[i * n + j] = v;
                anti[j * n + i] = -v;
            }
        }

        let alpha = 0.222036;
        let beta = 0.777964;
        let omega = 0.20;
        let thresh = 1e-11;

        let k_std = eng.build_k(&pa, None, thresh);
        let k_lr = eng.build_k(&pa, Some(omega), thresh);
        let k_rsh = eng.build_k_rsh(&pa, alpha, beta, omega, thresh);
        let err_rsh = k_rsh
            .iter()
            .zip(k_std.iter().zip(k_lr.iter()))
            .map(|(&r, (&s, &l))| (r - (alpha * s + beta * l)).abs())
            .fold(0.0f64, f64::max);
        assert!(err_rsh < 1e-12, "build_k_rsh mismatch: {err_rsh:.3e}");

        let (kb_std, kbb_std) = eng.build_k_pair(&pa, &pb, None, thresh);
        let (kb_lr, kbb_lr) = eng.build_k_pair(&pa, &pb, Some(omega), thresh);
        let (kb_rsh, kbb_rsh) = eng.build_k_pair_rsh(&pa, &pb, alpha, beta, omega, thresh);
        let err_pair_a = kb_rsh
            .iter()
            .zip(kb_std.iter().zip(kb_lr.iter()))
            .map(|(&r, (&s, &l))| (r - (alpha * s + beta * l)).abs())
            .fold(0.0f64, f64::max);
        let err_pair_b = kbb_rsh
            .iter()
            .zip(kbb_std.iter().zip(kbb_lr.iter()))
            .map(|(&r, (&s, &l))| (r - (alpha * s + beta * l)).abs())
            .fold(0.0f64, f64::max);
        assert!(
            err_pair_a < 1e-12 && err_pair_b < 1e-12,
            "build_k_pair_rsh mismatch: a={err_pair_a:.3e}, b={err_pair_b:.3e}"
        );

        let bg_std = eng.build_k_batch_general(&[&pa, &anti], &[false, true], None, thresh);
        let bg_lr = eng.build_k_batch_general(&[&pa, &anti], &[false, true], Some(omega), thresh);
        let bg_rsh = eng.build_k_batch_general_rsh(&[&pa, &anti], &[false, true], alpha, beta, omega, thresh);
        for v in 0..2 {
            let err_g = bg_rsh[v]
                .iter()
                .zip(bg_std[v].iter().zip(bg_lr[v].iter()))
                .map(|(&r, (&s, &l))| (r - (alpha * s + beta * l)).abs())
                .fold(0.0f64, f64::max);
            assert!(err_g < 1e-12, "build_k_batch_general_rsh vec={v} mismatch: {err_g:.3e}");
        }
    }
}
