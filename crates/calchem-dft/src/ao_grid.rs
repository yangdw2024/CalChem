//! Fast shell-screened evaluation of Cartesian Gaussian atomic orbitals $\phi_\mu(\mathbf{r})$,
//! gradients $\nabla\phi_\mu(\mathbf{r})$, and Hessians $\nabla\nabla\phi_\mu(\mathbf{r})$ on DFT quadrature points.

use calchem_basis::{BasisSet, Shell};

#[derive(Clone, Copy)]
pub(crate) struct PrimData {
    pub(crate) exponent: f64,
    pub(crate) weighted_norm: f64,
}

pub struct PrecomputedAoShell {
    pub atom_index: usize,
    pub center: [f64; 3],
    pub ao_offset: usize,
    pub r2_cutoff: f64,
    pub r_cutoff: f64,
    pub(crate) prims: Vec<PrimData>,
    pub(crate) comps: &'static [[u8; 3]],
    pub(crate) comp_scales: Vec<f64>,
}

impl PrecomputedAoShell {
    pub fn from_basis(basis: &BasisSet) -> Vec<Self> {
        basis.shells.iter().map(Self::from_shell).collect()
    }

    pub fn from_shell(sh: &Shell) -> Self {
        let comps = sh.components();
        let l = sh.shell_type.angular_momentum() as f64;
        let alpha_min = sh
            .primitives
            .iter()
            .map(|p| p.exponent)
            .fold(f64::INFINITY, f64::min)
            .max(1e-12);
        let r2_cutoff = (23.0 + 2.0 * l) / alpha_min;
        let r_cutoff = r2_cutoff.sqrt();

        let prims = sh
            .primitives
            .iter()
            .map(|p| PrimData {
                exponent: p.exponent,
                weighted_norm: p.coeff * p.norm,
            })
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
    pub fn n_functions(&self) -> usize {
        self.comps.len()
    }
}

#[inline]
fn pow_d0_d1_d2(x: f64, l: u8) -> (f64, f64, f64) {
    match l {
        0 => (1.0, 0.0, 0.0),
        1 => (x, 1.0, 0.0),
        2 => (x * x, 2.0 * x, 2.0),
        3 => (x * x * x, 3.0 * x * x, 6.0 * x),
        _ => {
            let lf = l as f64;
            (
                x.powi(l as i32),
                lf * x.powi(l as i32 - 1),
                lf * (lf - 1.0) * x.powi(l as i32 - 2),
            )
        }
    }
}

#[inline]
fn pow_d0_d1_d2_d3(x: f64, l: u8) -> (f64, f64, f64, f64) {
    match l {
        0 => (1.0, 0.0, 0.0, 0.0),
        1 => (x, 1.0, 0.0, 0.0),
        2 => (x * x, 2.0 * x, 2.0, 0.0),
        3 => (x * x * x, 3.0 * x * x, 6.0 * x, 6.0),
        _ => {
            let lf = l as f64;
            let li = l as i32;
            (
                x.powi(li),
                lf * x.powi(li - 1),
                lf * (lf - 1.0) * x.powi(li - 2),
                lf * (lf - 1.0) * (lf - 2.0) * x.powi(li - 3),
            )
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct AoGradVal {
    pub mu: usize,
    pub atom_index: usize,
    pub val: f64,
    pub grad: [f64; 3],
}

#[derive(Debug, Clone, Copy)]
pub struct AoHessVal {
    pub mu: usize,
    pub atom_index: usize,
    pub val: f64,
    pub grad: [f64; 3],
    /// `[xx, xy, xz, yy, yz, zz]`
    pub hess: [f64; 6],
}

impl AoHessVal {
    /// Returns `[d/dq (dphi/dx), d/dq (dphi/dy), d/dq (dphi/dz)]` for axis `q in 0..3`.
    #[inline]
    pub fn hess_row(&self, q: usize) -> [f64; 3] {
        match q {
            0 => [self.hess[0], self.hess[1], self.hess[2]],
            1 => [self.hess[1], self.hess[3], self.hess[4]],
            2 => [self.hess[2], self.hess[4], self.hess[5]],
            _ => unreachable!(),
        }
    }
}

/// Populates `out` with all non-negligible AOs `(val, grad)` at point `r`.
#[inline]
pub fn eval_aos_grad(shells: &[PrecomputedAoShell], r: [f64; 3], out: &mut Vec<AoGradVal>) {
    out.clear();
    for sh in shells {
        let dx = r[0] - sh.center[0];
        let dy = r[1] - sh.center[1];
        let dz = r[2] - sh.center[2];
        let r2 = dx * dx + dy * dy + dz * dz;
        if r2 > sh.r2_cutoff {
            continue;
        }

        let mut r0 = 0.0;
        let mut r1 = 0.0;
        for p in &sh.prims {
            let e = p.weighted_norm * (-p.exponent * r2).exp();
            r0 += e;
            r1 -= 2.0 * p.exponent * e;
        }
        if r0.abs() < 1e-18 && r1.abs() < 1e-18 {
            continue;
        }

        for (ic, &c) in sh.comps.iter().enumerate() {
            let scale = sh.comp_scales[ic];
            let (px, dpx, _) = pow_d0_d1_d2(dx, c[0]);
            let (py, dpy, _) = pow_d0_d1_d2(dy, c[1]);
            let (pz, dpz, _) = pow_d0_d1_d2(dz, c[2]);

            let m = px * py * pz;
            let dm_x = dpx * py * pz;
            let dm_y = px * dpy * pz;
            let dm_z = px * py * dpz;

            let val = scale * m * r0;
            let gx = scale * (dm_x * r0 + m * dx * r1);
            let gy = scale * (dm_y * r0 + m * dy * r1);
            let gz = scale * (dm_z * r0 + m * dz * r1);

            if val.abs() > 1e-16 || gx.abs() > 1e-16 || gy.abs() > 1e-16 || gz.abs() > 1e-16 {
                out.push(AoGradVal {
                    mu: sh.ao_offset + ic,
                    atom_index: sh.atom_index,
                    val,
                    grad: [gx, gy, gz],
                });
            }
        }
    }
}

/// Populates `out` with all non-negligible AOs `(val, grad)` at point `r` from pre-filtered shells.
#[inline]
pub fn eval_aos_grad_filtered(shells: &[&PrecomputedAoShell], r: [f64; 3], out: &mut Vec<AoGradVal>) {
    out.clear();
    for sh in shells {
        let dx = r[0] - sh.center[0];
        let dy = r[1] - sh.center[1];
        let dz = r[2] - sh.center[2];
        let r2 = dx * dx + dy * dy + dz * dz;
        if r2 > sh.r2_cutoff {
            continue;
        }

        let mut r0 = 0.0;
        let mut r1 = 0.0;
        for p in &sh.prims {
            let e = p.weighted_norm * (-p.exponent * r2).exp();
            r0 += e;
            r1 -= 2.0 * p.exponent * e;
        }
        if r0.abs() < 1e-18 && r1.abs() < 1e-18 {
            continue;
        }

        for (ic, &c) in sh.comps.iter().enumerate() {
            let scale = sh.comp_scales[ic];
            let (px, dpx, _) = pow_d0_d1_d2(dx, c[0]);
            let (py, dpy, _) = pow_d0_d1_d2(dy, c[1]);
            let (pz, dpz, _) = pow_d0_d1_d2(dz, c[2]);

            let m = px * py * pz;
            let dm_x = dpx * py * pz;
            let dm_y = px * dpy * pz;
            let dm_z = px * py * dpz;

            let val = scale * m * r0;
            let gx = scale * (dm_x * r0 + m * dx * r1);
            let gy = scale * (dm_y * r0 + m * dy * r1);
            let gz = scale * (dm_z * r0 + m * dz * r1);

            if val.abs() > 1e-16 || gx.abs() > 1e-16 || gy.abs() > 1e-16 || gz.abs() > 1e-16 {
                out.push(AoGradVal {
                    mu: sh.ao_offset + ic,
                    atom_index: sh.atom_index,
                    val,
                    grad: [gx, gy, gz],
                });
            }
        }
    }
}

/// Populates `out` with all non-negligible AOs `(val, grad, hess)` at point `r`.
#[inline]
pub fn eval_aos_hess(shells: &[PrecomputedAoShell], r: [f64; 3], out: &mut Vec<AoHessVal>) {
    out.clear();
    for sh in shells {
        let dx = r[0] - sh.center[0];
        let dy = r[1] - sh.center[1];
        let dz = r[2] - sh.center[2];
        let r2 = dx * dx + dy * dy + dz * dz;
        if r2 > sh.r2_cutoff {
            continue;
        }

        let mut r0 = 0.0;
        let mut r1 = 0.0;
        let mut r2_rad = 0.0;
        for p in &sh.prims {
            let e = p.weighted_norm * (-p.exponent * r2).exp();
            r0 += e;
            r1 -= 2.0 * p.exponent * e;
            r2_rad += 4.0 * p.exponent * p.exponent * e;
        }
        if r0.abs() < 1e-18 && r1.abs() < 1e-18 && r2_rad.abs() < 1e-18 {
            continue;
        }

        for (ic, &c) in sh.comps.iter().enumerate() {
            let scale = sh.comp_scales[ic];
            let (px, dpx, d2px) = pow_d0_d1_d2(dx, c[0]);
            let (py, dpy, d2py) = pow_d0_d1_d2(dy, c[1]);
            let (pz, dpz, d2pz) = pow_d0_d1_d2(dz, c[2]);

            let m = px * py * pz;
            let dm = [dpx * py * pz, px * dpy * pz, px * py * dpz];
            let d2m_xx = d2px * py * pz;
            let d2m_xy = dpx * dpy * pz;
            let d2m_xz = dpx * py * dpz;
            let d2m_yy = px * d2py * pz;
            let d2m_yz = px * dpy * dpz;
            let d2m_zz = px * py * d2pz;

            let val = scale * m * r0;
            let grad = [
                scale * (dm[0] * r0 + m * dx * r1),
                scale * (dm[1] * r0 + m * dy * r1),
                scale * (dm[2] * r0 + m * dz * r1),
            ];

            let h_xx = scale * (d2m_xx * r0 + (2.0 * dm[0] * dx + m) * r1 + m * dx * dx * r2_rad);
            let h_xy =
                scale * (d2m_xy * r0 + (dm[0] * dy + dm[1] * dx) * r1 + m * dx * dy * r2_rad);
            let h_xz =
                scale * (d2m_xz * r0 + (dm[0] * dz + dm[2] * dx) * r1 + m * dx * dz * r2_rad);
            let h_yy = scale * (d2m_yy * r0 + (2.0 * dm[1] * dy + m) * r1 + m * dy * dy * r2_rad);
            let h_yz =
                scale * (d2m_yz * r0 + (dm[1] * dz + dm[2] * dy) * r1 + m * dy * dz * r2_rad);
            let h_zz = scale * (d2m_zz * r0 + (2.0 * dm[2] * dz + m) * r1 + m * dz * dz * r2_rad);

            out.push(AoHessVal {
                mu: sh.ao_offset + ic,
                atom_index: sh.atom_index,
                val,
                grad,
                hess: [h_xx, h_xy, h_xz, h_yy, h_yz, h_zz],
            });
        }
    }
}

#[inline(always)]
fn fill_pow_d0_d1_16(x: &[f64; 16], l: u8, p: &mut [f64; 16], dp: &mut [f64; 16]) {
    match l {
        0 => {
            *p = [1.0; 16];
            *dp = [0.0; 16];
        }
        1 => {
            *p = *x;
            *dp = [1.0; 16];
        }
        2 => {
            for c in 0..16 {
                let xc = x[c];
                p[c] = xc * xc;
                dp[c] = 2.0 * xc;
            }
        }
        3 => {
            for c in 0..16 {
                let xc = x[c];
                let x2 = xc * xc;
                p[c] = x2 * xc;
                dp[c] = 3.0 * x2;
            }
        }
        _ => {
            let lf = l as f64;
            for c in 0..16 {
                let xc = x[c];
                let xp = xc.powi((l - 1) as i32);
                p[c] = xp * xc;
                dp[c] = lf * xp;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[inline]
unsafe fn accum_prim_exp_16_avx512(
    alpha: f64,
    wn: f64,
    prim_cut2: f64,
    r2: &[f64; 16],
    need_grad: bool,
    r0: &mut [f64; 16],
    r1: &mut [f64; 16],
) {
    use std::arch::x86_64::*;
    let valpha = _mm512_set1_pd(alpha);
    let vwn = _mm512_set1_pd(wn);
    let vtwo_a = _mm512_set1_pd(-2.0 * alpha);
    let vcut = _mm512_set1_pd(prim_cut2);
    let vmax_x = _mm512_set1_pd(48.0);
    let vinv_ln2 = _mm512_set1_pd(std::f64::consts::LOG2_E);
    let vln2_hi = _mm512_set1_pd(6.93147180369123816490e-01_f64);
    let vln2_lo = _mm512_set1_pd(1.90821469736590643151e-10_f64);
    let vc1 = _mm512_set1_pd(1.0);
    let vc2 = _mm512_set1_pd(0.5);
    let vc3 = _mm512_set1_pd(1.0 / 6.0);
    let vc4 = _mm512_set1_pd(1.0 / 24.0);
    let vc5 = _mm512_set1_pd(1.0 / 120.0);
    let vc6 = _mm512_set1_pd(1.0 / 720.0);
    let vc7 = _mm512_set1_pd(1.0 / 5040.0);
    let vc8 = _mm512_set1_pd(1.0 / 40320.0);
    let vc9 = _mm512_set1_pd(1.0 / 362880.0);
    let vc10 = _mm512_set1_pd(1.0 / 3628800.0);
    let vc11 = _mm512_set1_pd(1.0 / 39916800.0);
    let vc12 = _mm512_set1_pd(1.0 / 479001600.0);

    for half in 0..2 {
        let off = half * 8;
        let vr2 = _mm512_loadu_pd(r2.as_ptr().add(off));
        let mask = _mm512_cmp_pd_mask(vr2, vcut, _CMP_LE_OQ);
        if mask == 0 {
            continue;
        }
        let vx = _mm512_min_pd(_mm512_mul_pd(valpha, vr2), vmax_x);
        let vk = _mm512_roundscale_pd(
            _mm512_mul_pd(vx, vinv_ln2),
            _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
        );
        let r_base = _mm512_fnmadd_pd(vx, _mm512_set1_pd(1.0), _mm512_mul_pd(vk, vln2_hi));
        let vr = _mm512_fmadd_pd(vk, vln2_lo, r_base);
        let mut vp = _mm512_fmadd_pd(vc12, vr, vc11);
        vp = _mm512_fmadd_pd(vp, vr, vc10);
        vp = _mm512_fmadd_pd(vp, vr, vc9);
        vp = _mm512_fmadd_pd(vp, vr, vc8);
        vp = _mm512_fmadd_pd(vp, vr, vc7);
        vp = _mm512_fmadd_pd(vp, vr, vc6);
        vp = _mm512_fmadd_pd(vp, vr, vc5);
        vp = _mm512_fmadd_pd(vp, vr, vc4);
        vp = _mm512_fmadd_pd(vp, vr, vc3);
        vp = _mm512_fmadd_pd(vp, vr, vc2);
        vp = _mm512_fmadd_pd(vp, vr, vc1);
        vp = _mm512_fmadd_pd(vp, vr, vc1);
        let vneg_k = _mm512_sub_pd(_mm512_setzero_pd(), vk);
        let vexp = _mm512_scalef_pd(vp, vneg_k);
        let ve = _mm512_maskz_mul_pd(mask, vwn, vexp);
        let vr0_old = _mm512_loadu_pd(r0.as_ptr().add(off));
        _mm512_storeu_pd(r0.as_mut_ptr().add(off), _mm512_add_pd(vr0_old, ve));
        if need_grad {
            let vr1_old = _mm512_loadu_pd(r1.as_ptr().add(off));
            _mm512_storeu_pd(
                r1.as_mut_ptr().add(off),
                _mm512_fmadd_pd(vtwo_a, ve, vr1_old),
            );
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn accum_prim_exp_16_avx2(
    alpha: f64,
    wn: f64,
    prim_cut2: f64,
    r2: &[f64; 16],
    need_grad: bool,
    r0: &mut [f64; 16],
    r1: &mut [f64; 16],
) {
    use std::arch::x86_64::*;
    let valpha = _mm256_set1_pd(alpha);
    let vwn = _mm256_set1_pd(wn);
    let vtwo_a = _mm256_set1_pd(-2.0 * alpha);
    let vcut = _mm256_set1_pd(prim_cut2);
    let vmax_x = _mm256_set1_pd(48.0);
    let vinv_ln2 = _mm256_set1_pd(std::f64::consts::LOG2_E);
    let vln2_hi = _mm256_set1_pd(6.93147180369123816490e-01_f64);
    let vln2_lo = _mm256_set1_pd(1.90821469736590643151e-10_f64);
    let v1023 = _mm256_set1_epi64x(1023);
    let vzero = _mm256_setzero_pd();
    let vc1 = _mm256_set1_pd(1.0);
    let vc2 = _mm256_set1_pd(0.5);
    let vc3 = _mm256_set1_pd(1.0 / 6.0);
    let vc4 = _mm256_set1_pd(1.0 / 24.0);
    let vc5 = _mm256_set1_pd(1.0 / 120.0);
    let vc6 = _mm256_set1_pd(1.0 / 720.0);
    let vc7 = _mm256_set1_pd(1.0 / 5040.0);
    let vc8 = _mm256_set1_pd(1.0 / 40320.0);
    let vc9 = _mm256_set1_pd(1.0 / 362880.0);
    let vc10 = _mm256_set1_pd(1.0 / 3628800.0);
    let vc11 = _mm256_set1_pd(1.0 / 39916800.0);
    let vc12 = _mm256_set1_pd(1.0 / 479001600.0);

    for q in 0..4 {
        let off = q * 4;
        let vr2 = _mm256_loadu_pd(r2.as_ptr().add(off));
        let vmask = _mm256_cmp_pd(vr2, vcut, _CMP_LE_OQ);
        if _mm256_movemask_pd(vmask) == 0 {
            continue;
        }
        let vx = _mm256_min_pd(_mm256_mul_pd(valpha, vr2), vmax_x);
        let vk = _mm256_round_pd(
            _mm256_mul_pd(vx, vinv_ln2),
            _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
        );
        let vr = _mm256_fmadd_pd(vk, vln2_lo, _mm256_fmsub_pd(vk, vln2_hi, vx));
        let mut vp = _mm256_fmadd_pd(vc12, vr, vc11);
        vp = _mm256_fmadd_pd(vp, vr, vc10);
        vp = _mm256_fmadd_pd(vp, vr, vc9);
        vp = _mm256_fmadd_pd(vp, vr, vc8);
        vp = _mm256_fmadd_pd(vp, vr, vc7);
        vp = _mm256_fmadd_pd(vp, vr, vc6);
        vp = _mm256_fmadd_pd(vp, vr, vc5);
        vp = _mm256_fmadd_pd(vp, vr, vc4);
        vp = _mm256_fmadd_pd(vp, vr, vc3);
        vp = _mm256_fmadd_pd(vp, vr, vc2);
        vp = _mm256_fmadd_pd(vp, vr, vc1);
        vp = _mm256_fmadd_pd(vp, vr, vc1);
        let ki32 = _mm256_cvtpd_epi32(vk);
        let ki64 = _mm256_cvtepi32_epi64(ki32);
        let exp_bits = _mm256_slli_epi64(_mm256_sub_epi64(v1023, ki64), 52);
        let vpow2 = _mm256_castsi256_pd(exp_bits);
        let ve = _mm256_blendv_pd(vzero, _mm256_mul_pd(vwn, _mm256_mul_pd(vp, vpow2)), vmask);
        let vr0_old = _mm256_loadu_pd(r0.as_ptr().add(off));
        _mm256_storeu_pd(r0.as_mut_ptr().add(off), _mm256_add_pd(vr0_old, ve));
        if need_grad {
            let vr1_old = _mm256_loadu_pd(r1.as_ptr().add(off));
            _mm256_storeu_pd(
                r1.as_mut_ptr().add(off),
                _mm256_fmadd_pd(vtwo_a, ve, vr1_old),
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn eval_shells_grad_batch_impl<F>(
    shells: &[&PrecomputedAoShell],
    coords: &[[f64; 3]],
    phi: &mut [f64],
    mut dphi_x: Option<&mut [f64]>,
    mut dphi_y: Option<&mut [f64]>,
    mut dphi_z: Option<&mut [f64]>,
    mut exp_fn: F,
) where
    F: FnMut(f64, f64, f64, &[f64; 16], bool, &mut [f64; 16], &mut [f64; 16]),
{
    let g_len = coords.len();
    let m: usize = shells.iter().map(|s| s.n_functions()).sum();
    let total = m * g_len;
    phi[..total].fill(0.0);
    let need_grad = dphi_x.is_some() && dphi_y.is_some() && dphi_z.is_some();
    if let Some(ref mut dx) = dphi_x {
        dx[..total].fill(0.0);
    }
    if let Some(ref mut dy) = dphi_y {
        dy[..total].fill(0.0);
    }
    if let Some(ref mut dz) = dphi_z {
        dz[..total].fill(0.0);
    }
    if g_len == 0 || m == 0 {
        return;
    }

    let mut local_row = 0usize;
    let mut dx = [0.0f64; 16];
    let mut dy = [0.0f64; 16];
    let mut dz = [0.0f64; 16];
    let mut r2 = [0.0f64; 16];
    let mut r1 = [0.0f64; 16];
    let mut px = [0.0f64; 16];
    let mut py = [0.0f64; 16];
    let mut pz = [0.0f64; 16];
    let mut dpx = [0.0f64; 16];
    let mut dpy = [0.0f64; 16];
    let mut dpz = [0.0f64; 16];

    for sh in shells {
        let nf = sh.n_functions();
        let cutoff2 = sh.r2_cutoff;
        let cx = sh.center[0];
        let cy = sh.center[1];
        let cz = sh.center[2];

        for blk_start in (0..g_len).step_by(16) {
            let blk_end = (blk_start + 16).min(g_len);
            let chunk = blk_end - blk_start;
            let mut min_r2 = f64::INFINITY;
            if chunk == 16 {
                for c in 0..16 {
                    let pt = coords[blk_start + c];
                    let x = pt[0] - cx;
                    let y = pt[1] - cy;
                    let z = pt[2] - cz;
                    let d2 = x * x + y * y + z * z;
                    dx[c] = x;
                    dy[c] = y;
                    dz[c] = z;
                    r2[c] = d2;
                    if d2 < min_r2 {
                        min_r2 = d2;
                    }
                }
            } else {
                for c in 0..chunk {
                    let pt = coords[blk_start + c];
                    let x = pt[0] - cx;
                    let y = pt[1] - cy;
                    let z = pt[2] - cz;
                    let d2 = x * x + y * y + z * z;
                    dx[c] = x;
                    dy[c] = y;
                    dz[c] = z;
                    r2[c] = d2;
                    if d2 < min_r2 {
                        min_r2 = d2;
                    }
                }
                for c in chunk..16 {
                    dx[c] = 0.0;
                    dy[c] = 0.0;
                    dz[c] = 0.0;
                    r2[c] = 1e30;
                }
            }
            if min_r2 > cutoff2 {
                continue;
            }

            let mut r0 = [0.0; 16];
            if need_grad {
                r1 = [0.0; 16];
            }
            for p in &sh.prims {
                let alpha = p.exponent;
                let prim_cut2 = cutoff2.min(44.0 / alpha);
                if min_r2 > prim_cut2 {
                    continue;
                }
                exp_fn(alpha, p.weighted_norm, prim_cut2, &r2, need_grad, &mut r0, &mut r1);
            }

            let mut any_rad = false;
            if need_grad {
                for c in 0..chunk {
                    if r0[c].abs() >= 1e-18 || r1[c].abs() >= 1e-18 {
                        any_rad = true;
                        break;
                    }
                }
            } else {
                for c in 0..chunk {
                    if r0[c].abs() >= 1e-18 {
                        any_rad = true;
                        break;
                    }
                }
            }
            if !any_rad {
                continue;
            }

            for (ic, &comp) in sh.comps.iter().enumerate() {
                let scale = sh.comp_scales[ic];
                let row_off = (local_row + ic) * g_len + blk_start;
                fill_pow_d0_d1_16(&dx, comp[0], &mut px, &mut dpx);
                fill_pow_d0_d1_16(&dy, comp[1], &mut py, &mut dpy);
                fill_pow_d0_d1_16(&dz, comp[2], &mut pz, &mut dpz);
                if need_grad {
                    let p_dst = &mut phi[row_off..row_off + chunk];
                    let dx_dst = &mut dphi_x.as_deref_mut().unwrap()[row_off..row_off + chunk];
                    let dy_dst = &mut dphi_y.as_deref_mut().unwrap()[row_off..row_off + chunk];
                    let dz_dst = &mut dphi_z.as_deref_mut().unwrap()[row_off..row_off + chunk];
                    if chunk == 16 {
                        for c in 0..16 {
                            let mv = px[c] * py[c] * pz[c];
                            let sc_r0 = scale * r0[c];
                            let sc_r1 = scale * r1[c];
                            let m_r1 = mv * sc_r1;
                            p_dst[c] = mv * sc_r0;
                            dx_dst[c] = dpx[c] * py[c] * pz[c] * sc_r0 + dx[c] * m_r1;
                            dy_dst[c] = px[c] * dpy[c] * pz[c] * sc_r0 + dy[c] * m_r1;
                            dz_dst[c] = px[c] * py[c] * dpz[c] * sc_r0 + dz[c] * m_r1;
                        }
                    } else {
                        for c in 0..chunk {
                            let mv = px[c] * py[c] * pz[c];
                            let sc_r0 = scale * r0[c];
                            let sc_r1 = scale * r1[c];
                            let m_r1 = mv * sc_r1;
                            p_dst[c] = mv * sc_r0;
                            dx_dst[c] = dpx[c] * py[c] * pz[c] * sc_r0 + dx[c] * m_r1;
                            dy_dst[c] = px[c] * dpy[c] * pz[c] * sc_r0 + dy[c] * m_r1;
                            dz_dst[c] = px[c] * py[c] * dpz[c] * sc_r0 + dz[c] * m_r1;
                        }
                    }
                } else {
                    let p_dst = &mut phi[row_off..row_off + chunk];
                    if chunk == 16 {
                        for c in 0..16 {
                            p_dst[c] = scale * px[c] * py[c] * pz[c] * r0[c];
                        }
                    } else {
                        for c in 0..chunk {
                            p_dst[c] = scale * px[c] * py[c] * pz[c] * r0[c];
                        }
                    }
                }
            }
        }
        local_row += nf;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_shells_grad_batch_avx512(
    shells: &[&PrecomputedAoShell],
    coords: &[[f64; 3]],
    phi: &mut [f64],
    dphi_x: Option<&mut [f64]>,
    dphi_y: Option<&mut [f64]>,
    dphi_z: Option<&mut [f64]>,
) {
    eval_shells_grad_batch_impl(
        shells,
        coords,
        phi,
        dphi_x,
        dphi_y,
        dphi_z,
        |alpha, wn, prim_cut2, r2, need_grad, r0, r1| unsafe {
            accum_prim_exp_16_avx512(alpha, wn, prim_cut2, r2, need_grad, r0, r1);
        },
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_shells_grad_batch_avx2(
    shells: &[&PrecomputedAoShell],
    coords: &[[f64; 3]],
    phi: &mut [f64],
    dphi_x: Option<&mut [f64]>,
    dphi_y: Option<&mut [f64]>,
    dphi_z: Option<&mut [f64]>,
) {
    eval_shells_grad_batch_impl(
        shells,
        coords,
        phi,
        dphi_x,
        dphi_y,
        dphi_z,
        |alpha, wn, prim_cut2, r2, need_grad, r0, r1| unsafe {
            accum_prim_exp_16_avx2(alpha, wn, prim_cut2, r2, need_grad, r0, r1);
        },
    );
}

#[inline]
fn accum_prim_exp_16_scalar(
    alpha: f64,
    wn: f64,
    prim_cut2: f64,
    r2: &[f64; 16],
    need_grad: bool,
    r0: &mut [f64; 16],
    r1: &mut [f64; 16],
) {
    if need_grad {
        let two_a = -2.0 * alpha;
        for c in 0..16 {
            if r2[c] <= prim_cut2 {
                let e = wn * (-alpha * r2[c]).exp();
                r0[c] += e;
                r1[c] += two_a * e;
            }
        }
    } else {
        for c in 0..16 {
            if r2[c] <= prim_cut2 {
                r0[c] += wn * (-alpha * r2[c]).exp();
            }
        }
    }
}

/// Evaluates batched AO values `phi` (`m x g_len`, row-major) and optional gradients
/// `(dphi_x, dphi_y, dphi_z)` (`m x g_len` each) using a shell-outer, 16-point-block
/// cache-local layout with zero heap allocations and AVX-512/AVX2 SIMD exponentials.
#[allow(clippy::too_many_arguments)]
pub fn eval_shells_grad_batch_into(
    shells: &[&PrecomputedAoShell],
    coords: &[[f64; 3]],
    phi: &mut [f64],
    dphi_x: Option<&mut [f64]>,
    dphi_y: Option<&mut [f64]>,
    dphi_z: Option<&mut [f64]>,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("fma") {
            unsafe {
                eval_shells_grad_batch_avx512(shells, coords, phi, dphi_x, dphi_y, dphi_z);
            }
            return;
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            unsafe {
                eval_shells_grad_batch_avx2(shells, coords, phi, dphi_x, dphi_y, dphi_z);
            }
            return;
        }
    }
    eval_shells_grad_batch_impl(
        shells,
        coords,
        phi,
        dphi_x,
        dphi_y,
        dphi_z,
        accum_prim_exp_16_scalar,
    );
}

/// Evaluates batched AO values & gradients in packed `ao_4b` (`m x (4 * g_len)` row-major,
/// per row: `[phi | dx | dy | dz]`) alongside separate `(hxx, hxy, hxz, hyy, hyz, hzz)` (`m x g_len` each).
#[allow(clippy::too_many_arguments)]
pub fn eval_shells_hess_batch_into(
    shells: &[&PrecomputedAoShell],
    coords: &[[f64; 3]],
    ao_4b: &mut [f64],
    hxx: &mut [f64],
    hxy: &mut [f64],
    hxz: &mut [f64],
    hyy: &mut [f64],
    hyz: &mut [f64],
    hzz: &mut [f64],
) {
    let g_len = coords.len();
    let m: usize = shells.iter().map(|s| s.n_functions()).sum();
    let total = m * g_len;
    ao_4b[..m * 4 * g_len].fill(0.0);
    hxx[..total].fill(0.0);
    hxy[..total].fill(0.0);
    hxz[..total].fill(0.0);
    hyy[..total].fill(0.0);
    hyz[..total].fill(0.0);
    hzz[..total].fill(0.0);
    if g_len == 0 || m == 0 {
        return;
    }

    let stride4 = 4 * g_len;
    let mut local_row = 0usize;
    let mut dx = [0.0f64; 16];
    let mut dy = [0.0f64; 16];
    let mut dz = [0.0f64; 16];
    let mut r2 = [0.0f64; 16];
    let mut r0 = [0.0f64; 16];
    let mut r1 = [0.0f64; 16];
    let mut r2_rad = [0.0f64; 16];

    for sh in shells {
        let nf = sh.n_functions();
        let cutoff2 = sh.r2_cutoff;
        let cx = sh.center[0];
        let cy = sh.center[1];
        let cz = sh.center[2];

        for blk_start in (0..g_len).step_by(16) {
            let blk_end = (blk_start + 16).min(g_len);
            let chunk = blk_end - blk_start;
            let mut any_in_cut = false;
            for c in 0..chunk {
                let pt = coords[blk_start + c];
                let x = pt[0] - cx;
                let y = pt[1] - cy;
                let z = pt[2] - cz;
                let d2 = x * x + y * y + z * z;
                dx[c] = x;
                dy[c] = y;
                dz[c] = z;
                r2[c] = d2;
                if d2 <= cutoff2 {
                    any_in_cut = true;
                }
            }
            if !any_in_cut {
                continue;
            }

            r0[..chunk].fill(0.0);
            r1[..chunk].fill(0.0);
            r2_rad[..chunk].fill(0.0);
            for p in &sh.prims {
                let alpha = p.exponent;
                let wn = p.weighted_norm;
                let two_a = -2.0 * alpha;
                let four_a2 = 4.0 * alpha * alpha;
                for c in 0..chunk {
                    if r2[c] <= cutoff2 {
                        let e = wn * (-alpha * r2[c]).exp();
                        r0[c] += e;
                        r1[c] += two_a * e;
                        r2_rad[c] += four_a2 * e;
                    }
                }
            }

            let mut any_rad = false;
            for c in 0..chunk {
                if r0[c].abs() >= 1e-18 || r1[c].abs() >= 1e-18 || r2_rad[c].abs() >= 1e-18 {
                    any_rad = true;
                    break;
                }
            }
            if !any_rad {
                continue;
            }

            for (ic, &comp) in sh.comps.iter().enumerate() {
                let row = local_row + ic;
                let scale = sh.comp_scales[ic];
                let row4_off = row * stride4 + blk_start;
                let row1_off = row * g_len + blk_start;
                for c in 0..chunk {
                    let x = dx[c];
                    let y = dy[c];
                    let z = dz[c];
                    let rad0 = r0[c];
                    let rad1 = r1[c];
                    let rad2 = r2_rad[c];
                    let (px, dpx, d2px) = pow_d0_d1_d2(x, comp[0]);
                    let (py, dpy, d2py) = pow_d0_d1_d2(y, comp[1]);
                    let (pz, dpz, d2pz) = pow_d0_d1_d2(z, comp[2]);

                    let m_v = px * py * pz;
                    let dmx = dpx * py * pz;
                    let dmy = px * dpy * pz;
                    let dmz = px * py * dpz;

                    ao_4b[row4_off + c] = scale * m_v * rad0;
                    ao_4b[row4_off + g_len + c] = scale * (dmx * rad0 + m_v * x * rad1);
                    ao_4b[row4_off + 2 * g_len + c] = scale * (dmy * rad0 + m_v * y * rad1);
                    ao_4b[row4_off + 3 * g_len + c] = scale * (dmz * rad0 + m_v * z * rad1);

                    let idx1 = row1_off + c;
                    hxx[idx1] = scale * (d2px * py * pz * rad0 + (2.0 * dmx * x + m_v) * rad1 + m_v * x * x * rad2);
                    hxy[idx1] = scale * (dpx * dpy * pz * rad0 + (dmx * y + dmy * x) * rad1 + m_v * x * y * rad2);
                    hxz[idx1] = scale * (dpx * py * dpz * rad0 + (dmx * z + dmz * x) * rad1 + m_v * x * z * rad2);
                    hyy[idx1] = scale * (px * d2py * pz * rad0 + (2.0 * dmy * y + m_v) * rad1 + m_v * y * y * rad2);
                    hyz[idx1] = scale * (px * dpy * dpz * rad0 + (dmy * z + dmz * y) * rad1 + m_v * y * z * rad2);
                    hzz[idx1] = scale * (px * py * d2pz * rad0 + (2.0 * dmz * z + m_v) * rad1 + m_v * z * z * rad2);
                }
            }
        }
        local_row += nf;
    }
}

/// Evaluates batched AO values & gradients in packed `ao_4b` (`m x (4 * g_len)`),
/// Hessians `(hxx, hxy, hxz, hyy, hyz, hzz)` (`m x g_len` each), and optionally all 10
/// 3rd spatial derivatives `[xxx, xxy, xxz, xyy, xyz, xzz, yyy, yyz, yzz, zzz]` (`m x g_len` each).
#[allow(clippy::too_many_arguments)]
pub fn eval_shells_deriv3_batch_into(
    shells: &[&PrecomputedAoShell],
    coords: &[[f64; 3]],
    ao_4b: &mut [f64],
    hxx: &mut [f64],
    hxy: &mut [f64],
    hxz: &mut [f64],
    hyy: &mut [f64],
    hyz: &mut [f64],
    hzz: &mut [f64],
    mut d3: Option<&mut [&mut [f64]; 10]>,
) {
    let g_len = coords.len();
    let m: usize = shells.iter().map(|s| s.n_functions()).sum();
    let total = m * g_len;
    ao_4b[..m * 4 * g_len].fill(0.0);
    hxx[..total].fill(0.0);
    hxy[..total].fill(0.0);
    hxz[..total].fill(0.0);
    hyy[..total].fill(0.0);
    hyz[..total].fill(0.0);
    hzz[..total].fill(0.0);
    if let Some(ref mut arr) = d3 {
        for slot in arr.iter_mut() {
            slot[..total].fill(0.0);
        }
    }
    if g_len == 0 || m == 0 {
        return;
    }

    let need_d3 = d3.is_some();
    let stride4 = 4 * g_len;
    let mut local_row = 0usize;
    let mut dx = [0.0f64; 16];
    let mut dy = [0.0f64; 16];
    let mut dz = [0.0f64; 16];
    let mut r2 = [0.0f64; 16];
    let mut r0 = [0.0f64; 16];
    let mut r1 = [0.0f64; 16];
    let mut r2_rad = [0.0f64; 16];
    let mut r3_rad = [0.0f64; 16];

    for sh in shells {
        let nf = sh.n_functions();
        let cutoff2 = sh.r2_cutoff;
        let cx = sh.center[0];
        let cy = sh.center[1];
        let cz = sh.center[2];

        for blk_start in (0..g_len).step_by(16) {
            let blk_end = (blk_start + 16).min(g_len);
            let chunk = blk_end - blk_start;
            let mut any_in_cut = false;
            for c in 0..chunk {
                let pt = coords[blk_start + c];
                let x = pt[0] - cx;
                let y = pt[1] - cy;
                let z = pt[2] - cz;
                let d2 = x * x + y * y + z * z;
                dx[c] = x;
                dy[c] = y;
                dz[c] = z;
                r2[c] = d2;
                if d2 <= cutoff2 {
                    any_in_cut = true;
                }
            }
            if !any_in_cut {
                continue;
            }

            r0[..chunk].fill(0.0);
            r1[..chunk].fill(0.0);
            r2_rad[..chunk].fill(0.0);
            if need_d3 {
                r3_rad[..chunk].fill(0.0);
            }
            for p in &sh.prims {
                let alpha = p.exponent;
                let wn = p.weighted_norm;
                let two_a = -2.0 * alpha;
                let four_a2 = 4.0 * alpha * alpha;
                let neg_eight_a3 = -8.0 * alpha * alpha * alpha;
                for c in 0..chunk {
                    if r2[c] <= cutoff2 {
                        let e = wn * (-alpha * r2[c]).exp();
                        r0[c] += e;
                        r1[c] += two_a * e;
                        r2_rad[c] += four_a2 * e;
                        if need_d3 {
                            r3_rad[c] += neg_eight_a3 * e;
                        }
                    }
                }
            }

            let mut any_rad = false;
            for c in 0..chunk {
                if r0[c].abs() >= 1e-18
                    || r1[c].abs() >= 1e-18
                    || r2_rad[c].abs() >= 1e-18
                    || (need_d3 && r3_rad[c].abs() >= 1e-18)
                {
                    any_rad = true;
                    break;
                }
            }
            if !any_rad {
                continue;
            }

            for (ic, &comp) in sh.comps.iter().enumerate() {
                let row = local_row + ic;
                let scale = sh.comp_scales[ic];
                let row4_off = row * stride4 + blk_start;
                let row1_off = row * g_len + blk_start;
                for c in 0..chunk {
                    let x = dx[c];
                    let y = dy[c];
                    let z = dz[c];
                    let rad0 = r0[c];
                    let rad1 = r1[c];
                    let rad2 = r2_rad[c];
                    let (px, dpx, d2px, d3px) = pow_d0_d1_d2_d3(x, comp[0]);
                    let (py, dpy, d2py, d3py) = pow_d0_d1_d2_d3(y, comp[1]);
                    let (pz, dpz, d2pz, d3pz) = pow_d0_d1_d2_d3(z, comp[2]);

                    let m_v = px * py * pz;
                    let dmx = dpx * py * pz;
                    let dmy = px * dpy * pz;
                    let dmz = px * py * dpz;

                    let mxx = d2px * py * pz;
                    let mxy = dpx * dpy * pz;
                    let mxz = dpx * py * dpz;
                    let myy = px * d2py * pz;
                    let myz = px * dpy * dpz;
                    let mzz = px * py * d2pz;

                    ao_4b[row4_off + c] = scale * m_v * rad0;
                    ao_4b[row4_off + g_len + c] = scale * (dmx * rad0 + m_v * x * rad1);
                    ao_4b[row4_off + 2 * g_len + c] = scale * (dmy * rad0 + m_v * y * rad1);
                    ao_4b[row4_off + 3 * g_len + c] = scale * (dmz * rad0 + m_v * z * rad1);

                    let rx = x * rad1;
                    let ry = y * rad1;
                    let rz = z * rad1;
                    let rxx = rad1 + x * x * rad2;
                    let rxy = x * y * rad2;
                    let rxz = x * z * rad2;
                    let ryy = rad1 + y * y * rad2;
                    let ryz = y * z * rad2;
                    let rzz = rad1 + z * z * rad2;

                    let idx1 = row1_off + c;
                    hxx[idx1] = scale * (mxx * rad0 + 2.0 * dmx * rx + m_v * rxx);
                    hxy[idx1] = scale * (mxy * rad0 + dmx * ry + dmy * rx + m_v * rxy);
                    hxz[idx1] = scale * (mxz * rad0 + dmx * rz + dmz * rx + m_v * rxz);
                    hyy[idx1] = scale * (myy * rad0 + 2.0 * dmy * ry + m_v * ryy);
                    hyz[idx1] = scale * (myz * rad0 + dmy * rz + dmz * ry + m_v * ryz);
                    hzz[idx1] = scale * (mzz * rad0 + 2.0 * dmz * rz + m_v * rzz);

                    if let Some(ref mut d3_arr) = d3 {
                        let rad3 = r3_rad[c];
                        let rxxx = 3.0 * x * rad2 + x * x * x * rad3;
                        let rxxy = y * rad2 + x * x * y * rad3;
                        let rxxz = z * rad2 + x * x * z * rad3;
                        let rxyy = x * rad2 + x * y * y * rad3;
                        let rxyz = x * y * z * rad3;
                        let rxzz = x * rad2 + x * z * z * rad3;
                        let ryyy = 3.0 * y * rad2 + y * y * y * rad3;
                        let ryyz = z * rad2 + y * y * z * rad3;
                        let ryzz = y * rad2 + y * z * z * rad3;
                        let rzzz = 3.0 * z * rad2 + z * z * z * rad3;

                        let mxxx = d3px * py * pz;
                        let mxxy = d2px * dpy * pz;
                        let mxxz = d2px * py * dpz;
                        let mxyy = dpx * d2py * pz;
                        let mxyz = dpx * dpy * dpz;
                        let mxzz = dpx * py * d2pz;
                        let myyy = px * d3py * pz;
                        let myyz = px * d2py * dpz;
                        let myzz = px * dpy * d2pz;
                        let mzzz = px * py * d3pz;

                        d3_arr[0][idx1] = scale * (mxxx * rad0 + 3.0 * mxx * rx + 3.0 * dmx * rxx + m_v * rxxx);
                        d3_arr[1][idx1] = scale * (mxxy * rad0 + 2.0 * mxy * rx + mxx * ry + 2.0 * dmx * rxy + dmy * rxx + m_v * rxxy);
                        d3_arr[2][idx1] = scale * (mxxz * rad0 + 2.0 * mxz * rx + mxx * rz + 2.0 * dmx * rxz + dmz * rxx + m_v * rxxz);
                        d3_arr[3][idx1] = scale * (mxyy * rad0 + 2.0 * mxy * ry + myy * rx + 2.0 * dmy * rxy + dmx * ryy + m_v * rxyy);
                        d3_arr[4][idx1] = scale * (mxyz * rad0 + mxy * rz + mxz * ry + myz * rx + dmx * ryz + dmy * rxz + dmz * rxy + m_v * rxyz);
                        d3_arr[5][idx1] = scale * (mxzz * rad0 + 2.0 * mxz * rz + mzz * rx + 2.0 * dmz * rxz + dmx * rzz + m_v * rxzz);
                        d3_arr[6][idx1] = scale * (myyy * rad0 + 3.0 * myy * ry + 3.0 * dmy * ryy + m_v * ryyy);
                        d3_arr[7][idx1] = scale * (myyz * rad0 + 2.0 * myz * ry + myy * rz + 2.0 * dmy * ryz + dmz * ryy + m_v * ryyz);
                        d3_arr[8][idx1] = scale * (myzz * rad0 + 2.0 * myz * rz + mzz * ry + 2.0 * dmz * ryz + dmy * rzz + m_v * ryzz);
                        d3_arr[9][idx1] = scale * (mzzz * rad0 + 3.0 * mzz * rz + 3.0 * dmz * rzz + m_v * rzzz);
                    }
                }
            }
        }
        local_row += nf;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use calchem_basis::{Primitive, ShellType};
    use calchem_model::{Atom, Molecule};

    #[test]
    fn test_ao_grad_and_hessian_s_p_d_f_finite_differences() {
        let mol = Molecule::new(
            vec![
                Atom::from_angstrom("O", [0.1, -0.2, 0.05]).unwrap(),
                Atom::from_angstrom("H", [0.8, 0.5, -0.3]).unwrap(),
            ],
            0,
            1,
        );
        let mut bs = BasisSet::from_name("6-31g(d,p)", &mol).unwrap();
        // Also append a synthetic F-shell on atom 0 to verify L=3 Hessian too!
        let f_offset = bs.n_ao;
        let alpha_f = 0.85;
        let f_sh = Shell {
            atom_index: 0,
            center: mol.atoms[0].position_bohr,
            shell_type: ShellType::F,
            primitives: vec![Primitive {
                exponent: alpha_f,
                coeff: 1.0,
                raw_coeff: 1.0,
                norm: 1.0,
            }],
            ao_offset: f_offset,
        };
        bs.shells.push(f_sh);
        bs.n_ao += 10;

        let shells = PrecomputedAoShell::from_basis(&bs);
        let r0 = [0.43, -0.61, 0.29];
        let mut ana = Vec::new();
        eval_aos_hess(&shells, r0, &mut ana);

        let h = 1e-6;
        for item in &ana {
            for q in 0..3 {
                let mut rp = r0;
                rp[q] += h;
                let mut rm = r0;
                rm[q] -= h;

                let mut vp_list = Vec::new();
                let mut vm_list = Vec::new();
                eval_aos_grad(&shells, rp, &mut vp_list);
                eval_aos_grad(&shells, rm, &mut vm_list);

                let vp = vp_list.iter().find(|x| x.mu == item.mu).unwrap();
                let vm = vm_list.iter().find(|x| x.mu == item.mu).unwrap();

                let fd_grad = (vp.val - vm.val) / (2.0 * h);
                assert!(
                    (item.grad[q] - fd_grad).abs() < 1e-9,
                    "mu={} q={q}: grad {} vs fd {}",
                    item.mu,
                    item.grad[q],
                    fd_grad
                );

                let h_row = item.hess_row(q);
                for p in 0..3 {
                    let fd_hess = (vp.grad[p] - vm.grad[p]) / (2.0 * h);
                    assert!(
                        (h_row[p] - fd_hess).abs() < 1e-8,
                        "mu={} ({q},{p}): hess {} vs fd {}",
                        item.mu,
                        h_row[p],
                        fd_hess
                    );
                }
            }
        }

        // Verify all 10 3rd derivatives against central FD of eval_shells_hess_batch_into
        let sh_refs: Vec<&PrecomputedAoShell> = shells.iter().collect();
        let m: usize = sh_refs.iter().map(|s| s.n_functions()).sum();
        let mut ao_4b = vec![0.0f64; m * 4];
        let mut hxx = vec![0.0f64; m];
        let mut hxy = vec![0.0f64; m];
        let mut hxz = vec![0.0f64; m];
        let mut hyy = vec![0.0f64; m];
        let mut hyz = vec![0.0f64; m];
        let mut hzz = vec![0.0f64; m];
        let mut d3_0 = vec![0.0f64; m];
        let mut d3_1 = vec![0.0f64; m];
        let mut d3_2 = vec![0.0f64; m];
        let mut d3_3 = vec![0.0f64; m];
        let mut d3_4 = vec![0.0f64; m];
        let mut d3_5 = vec![0.0f64; m];
        let mut d3_6 = vec![0.0f64; m];
        let mut d3_7 = vec![0.0f64; m];
        let mut d3_8 = vec![0.0f64; m];
        let mut d3_9 = vec![0.0f64; m];
        let mut d3_ptrs: [&mut [f64]; 10] = [
            &mut d3_0, &mut d3_1, &mut d3_2, &mut d3_3, &mut d3_4,
            &mut d3_5, &mut d3_6, &mut d3_7, &mut d3_8, &mut d3_9,
        ];
        eval_shells_deriv3_batch_into(
            &sh_refs,
            &[r0],
            &mut ao_4b,
            &mut hxx,
            &mut hxy,
            &mut hxz,
            &mut hyy,
            &mut hyz,
            &mut hzz,
            Some(&mut d3_ptrs),
        );

        let eval_hess_at = |pt: [f64; 3]| -> [Vec<f64>; 6] {
            let mut a4 = vec![0.0f64; m * 4];
            let mut o0 = vec![0.0f64; m];
            let mut o1 = vec![0.0f64; m];
            let mut o2 = vec![0.0f64; m];
            let mut o3 = vec![0.0f64; m];
            let mut o4 = vec![0.0f64; m];
            let mut o5 = vec![0.0f64; m];
            eval_shells_hess_batch_into(&sh_refs, &[pt], &mut a4, &mut o0, &mut o1, &mut o2, &mut o3, &mut o4, &mut o5);
            [o0, o1, o2, o3, o4, o5]
        };
        let mut r_xp = r0; r_xp[0] += h;
        let mut r_xm = r0; r_xm[0] -= h;
        let mut r_yp = r0; r_yp[1] += h;
        let mut r_ym = r0; r_ym[1] -= h;
        let mut r_zp = r0; r_zp[2] += h;
        let mut r_zm = r0; r_zm[2] -= h;
        let h_xp = eval_hess_at(r_xp); let h_xm = eval_hess_at(r_xm);
        let h_yp = eval_hess_at(r_yp); let h_ym = eval_hess_at(r_ym);
        let h_zp = eval_hess_at(r_zp); let h_zm = eval_hess_at(r_zm);
        let fd = |hp: &[f64], hm: &[f64], mu: usize| (hp[mu] - hm[mu]) / (2.0 * h);
        for mu in 0..m {
            let checks = [
                (d3_0[mu], fd(&h_xp[0], &h_xm[0], mu)), // xxx = d/dx(hxx)
                (d3_1[mu], fd(&h_yp[0], &h_ym[0], mu)), // xxy = d/dy(hxx)
                (d3_2[mu], fd(&h_zp[0], &h_zm[0], mu)), // xxz = d/dz(hxx)
                (d3_3[mu], fd(&h_xp[3], &h_xm[3], mu)), // xyy = d/dx(hyy)
                (d3_4[mu], fd(&h_zp[1], &h_zm[1], mu)), // xyz = d/dz(hxy)
                (d3_5[mu], fd(&h_xp[5], &h_xm[5], mu)), // xzz = d/dx(hzz)
                (d3_6[mu], fd(&h_yp[3], &h_ym[3], mu)), // yyy = d/dy(hyy)
                (d3_7[mu], fd(&h_zp[3], &h_zm[3], mu)), // yyz = d/dz(hyy)
                (d3_8[mu], fd(&h_yp[5], &h_ym[5], mu)), // yzz = d/dy(hzz)
                (d3_9[mu], fd(&h_zp[5], &h_zm[5], mu)), // zzz = d/dz(hzz)
            ];
            for (k, &(ana_v, fd_v)) in checks.iter().enumerate() {
                assert!(
                    (ana_v - fd_v).abs() < 1e-7,
                    "mu={mu} d3[{k}]: ana={ana_v} vs fd={fd_v}"
                );
            }
        }
    }
}
