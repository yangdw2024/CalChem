//! Meta-GGA XC Functionals (`r2SCAN`, `M06-2X`, `TPSS`, `TPSSh`) and Multi-Variable
//! Forward Automatic Differentiation Jets (`Jet1<N>`, `Jet3D3`, `Jet7D2`).
//!
//! All functionals are evaluated generically over `T: AdScalar`, yielding machine-exact
//! 1st ($v_{\text{xc}}$), 2nd ($f_{\text{xc}}$), and 3rd ($g_{\text{xc}}$) functional
//! derivatives with zero heap allocation.

use std::f64::consts::PI;
use std::ops::{Add, Div, Mul, Neg, Sub};

use crate::xc::{XcFunctional, XcPointOut};
use crate::xc_ad::{
    pbe_c_closed_shell_ad, pbe_c_spin_ad, pbe_x_one_spin_ad, pw92_g_ad,
    pw92_lsda_c_polarized_one_spin_ad, pw92_lsda_c_spin_ad, spin_interp_f_ad, AdScalar, Pw92Channel,
    PW92_G0, PW92_G1, PW92_GA, RHO_CUTOFF,
};

const TAU_CUTOFF: f64 = 1e-24;
const UKS_FXC_RHO_CUTOFF: f64 = 1e-12;

// ============================================================================
// 1. Stack-Allocated Multi-Variable Jets (Jet1<N>, Jet3D3, Jet7D2)
// ============================================================================

/// Stack-allocated `N`-variable 1st-order forward AD scalar (`(N + 1) * 8` bytes).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Jet1<const N: usize> {
    pub f: f64,
    pub g: [f64; N],
}

impl<const N: usize> Default for Jet1<N> {
    #[inline(always)]
    fn default() -> Self {
        Self {
            f: 0.0,
            g: [0.0; N],
        }
    }
}

impl<const N: usize> Jet1<N> {
    #[inline(always)]
    pub const fn constant_val(f: f64) -> Self {
        Self { f, g: [0.0; N] }
    }

    #[inline(always)]
    pub const fn var(f: f64, idx: usize) -> Self {
        let mut g = [0.0; N];
        g[idx] = 1.0;
        Self { f, g }
    }
}

impl<const N: usize> Add for Jet1<N> {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        let mut g = [0.0; N];
        let mut i = 0;
        while i < N {
            g[i] = self.g[i] + rhs.g[i];
            i += 1;
        }
        Self {
            f: self.f + rhs.f,
            g,
        }
    }
}

impl<const N: usize> Sub for Jet1<N> {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        let mut g = [0.0; N];
        let mut i = 0;
        while i < N {
            g[i] = self.g[i] - rhs.g[i];
            i += 1;
        }
        Self {
            f: self.f - rhs.f,
            g,
        }
    }
}

impl<const N: usize> Neg for Jet1<N> {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        let mut g = [0.0; N];
        let mut i = 0;
        while i < N {
            g[i] = -self.g[i];
            i += 1;
        }
        Self { f: -self.f, g }
    }
}

impl<const N: usize> Mul for Jet1<N> {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        let mut g = [0.0; N];
        let mut i = 0;
        while i < N {
            g[i] = self.g[i] * rhs.f + self.f * rhs.g[i];
            i += 1;
        }
        Self {
            f: self.f * rhs.f,
            g,
        }
    }
}

#[allow(clippy::suspicious_arithmetic_impl)]
impl<const N: usize> Div for Jet1<N> {
    type Output = Self;
    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        self * rhs.recip()
    }
}

impl<const N: usize> AdScalar for Jet1<N> {
    #[inline(always)]
    fn constant(v: f64) -> Self {
        Self::constant_val(v)
    }

    #[inline(always)]
    fn val(self) -> f64 {
        self.f
    }

    #[inline(always)]
    fn scale(self, s: f64) -> Self {
        let mut g = [0.0; N];
        let mut i = 0;
        while i < N {
            g[i] = self.g[i] * s;
            i += 1;
        }
        Self {
            f: self.f * s,
            g,
        }
    }

    #[inline(always)]
    fn add_const(mut self, c: f64) -> Self {
        self.f += c;
        self
    }

    #[inline(always)]
    fn compose_unary(self, d0: f64, d1: f64, _d2: f64, _d3: f64) -> Self {
        let mut g = [0.0; N];
        let mut i = 0;
        while i < N {
            g[i] = d1 * self.g[i];
            i += 1;
        }
        Self { f: d0, g }
    }
}

/// Upper-triangular index `(i, j)` in a symmetric `3 x 3` matrix (`i <= j`).
#[inline(always)]
const fn sym3_idx(i: usize, j: usize) -> usize {
    let (a, b) = if i <= j { (i, j) } else { (j, i) };
    a * 3 - a * (a + 1) / 2 + b
}

/// Sorted 3rd-order partial triples `(i, j, k)` with `0 <= i <= j <= k < 3`.
const TRIPLES3: [(usize, usize, usize); 10] = [
    (0, 0, 0),
    (0, 0, 1),
    (0, 0, 2),
    (0, 1, 1),
    (0, 1, 2),
    (0, 2, 2),
    (1, 1, 1),
    (1, 1, 2),
    (1, 2, 2),
    (2, 2, 2),
];

/// Stack-allocated 3-variable 3rd-order jet (20 `f64`s, zero heap allocation) computing all
/// partial derivatives up to order 3 of $F(x, y, z)$ in a single forward pass.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Jet3D3 {
    pub f: f64,
    pub g: [f64; 3],
    pub h: [f64; 6],
    pub t: [f64; 10],
}

impl Jet3D3 {
    #[inline(always)]
    pub const fn constant_val(f: f64) -> Self {
        Self {
            f,
            g: [0.0; 3],
            h: [0.0; 6],
            t: [0.0; 10],
        }
    }

    #[inline(always)]
    pub const fn var(f: f64, idx: usize) -> Self {
        let mut g = [0.0; 3];
        g[idx] = 1.0;
        Self {
            f,
            g,
            h: [0.0; 6],
            t: [0.0; 10],
        }
    }
}

impl Add for Jet3D3 {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        let mut g = [0.0; 3];
        let mut h = [0.0; 6];
        let mut t = [0.0; 10];
        let mut i = 0;
        while i < 3 {
            g[i] = self.g[i] + rhs.g[i];
            i += 1;
        }
        let mut k = 0;
        while k < 6 {
            h[k] = self.h[k] + rhs.h[k];
            k += 1;
        }
        let mut m = 0;
        while m < 10 {
            t[m] = self.t[m] + rhs.t[m];
            m += 1;
        }
        Self {
            f: self.f + rhs.f,
            g,
            h,
            t,
        }
    }
}

impl Sub for Jet3D3 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        let mut g = [0.0; 3];
        let mut h = [0.0; 6];
        let mut t = [0.0; 10];
        let mut i = 0;
        while i < 3 {
            g[i] = self.g[i] - rhs.g[i];
            i += 1;
        }
        let mut k = 0;
        while k < 6 {
            h[k] = self.h[k] - rhs.h[k];
            k += 1;
        }
        let mut m = 0;
        while m < 10 {
            t[m] = self.t[m] - rhs.t[m];
            m += 1;
        }
        Self {
            f: self.f - rhs.f,
            g,
            h,
            t,
        }
    }
}

impl Neg for Jet3D3 {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        let mut g = [0.0; 3];
        let mut h = [0.0; 6];
        let mut t = [0.0; 10];
        let mut i = 0;
        while i < 3 {
            g[i] = -self.g[i];
            i += 1;
        }
        let mut k = 0;
        while k < 6 {
            h[k] = -self.h[k];
            k += 1;
        }
        let mut m = 0;
        while m < 10 {
            t[m] = -self.t[m];
            m += 1;
        }
        Self {
            f: -self.f,
            g,
            h,
            t,
        }
    }
}

impl Mul for Jet3D3 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, b: Self) -> Self {
        let a = self;
        let mut g = [0.0; 3];
        let mut h = [0.0; 6];
        let mut t = [0.0; 10];
        let mut i = 0;
        while i < 3 {
            g[i] = a.f * b.g[i] + a.g[i] * b.f;
            i += 1;
        }
        let mut k = 0;
        let mut r = 0;
        while r < 3 {
            let mut c = r;
            while c < 3 {
                h[k] = a.f * b.h[k] + a.g[r] * b.g[c] + a.g[c] * b.g[r] + a.h[k] * b.f;
                k += 1;
                c += 1;
            }
            r += 1;
        }
        let mut m = 0;
        while m < 10 {
            let (p, q, s) = TRIPLES3[m];
            let pq = sym3_idx(p, q);
            let ps = sym3_idx(p, s);
            let qs = sym3_idx(q, s);
            t[m] = a.t[m] * b.f
                + a.h[pq] * b.g[s]
                + a.h[ps] * b.g[q]
                + a.h[qs] * b.g[p]
                + a.g[p] * b.h[qs]
                + a.g[q] * b.h[ps]
                + a.g[s] * b.h[pq]
                + a.f * b.t[m];
            m += 1;
        }
        Self {
            f: a.f * b.f,
            g,
            h,
            t,
        }
    }
}

#[allow(clippy::suspicious_arithmetic_impl)]
impl Div for Jet3D3 {
    type Output = Self;
    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        self * rhs.recip()
    }
}

impl AdScalar for Jet3D3 {
    #[inline(always)]
    fn constant(v: f64) -> Self {
        Self::constant_val(v)
    }

    #[inline(always)]
    fn val(self) -> f64 {
        self.f
    }

    #[inline(always)]
    fn scale(self, s: f64) -> Self {
        let mut g = [0.0; 3];
        let mut h = [0.0; 6];
        let mut t = [0.0; 10];
        let mut i = 0;
        while i < 3 {
            g[i] = self.g[i] * s;
            i += 1;
        }
        let mut k = 0;
        while k < 6 {
            h[k] = self.h[k] * s;
            k += 1;
        }
        let mut m = 0;
        while m < 10 {
            t[m] = self.t[m] * s;
            m += 1;
        }
        Self {
            f: self.f * s,
            g,
            h,
            t,
        }
    }

    #[inline(always)]
    fn add_const(mut self, c: f64) -> Self {
        self.f += c;
        self
    }

    #[inline(always)]
    fn compose_unary(self, d0: f64, d1: f64, d2: f64, d3: f64) -> Self {
        let a = self;
        let mut g = [0.0; 3];
        let mut h = [0.0; 6];
        let mut t = [0.0; 10];
        let mut i = 0;
        while i < 3 {
            g[i] = d1 * a.g[i];
            i += 1;
        }
        let mut k = 0;
        let mut r = 0;
        while r < 3 {
            let mut c = r;
            while c < 3 {
                h[k] = d1 * a.h[k] + d2 * a.g[r] * a.g[c];
                k += 1;
                c += 1;
            }
            r += 1;
        }
        let mut m = 0;
        while m < 10 {
            let (p, q, s) = TRIPLES3[m];
            let pq = sym3_idx(p, q);
            let ps = sym3_idx(p, s);
            let qs = sym3_idx(q, s);
            t[m] = d1 * a.t[m]
                + d2 * (a.g[p] * a.h[qs] + a.g[q] * a.h[ps] + a.g[s] * a.h[pq])
                + d3 * a.g[p] * a.g[q] * a.g[s];
            m += 1;
        }
        Self { f: d0, g, h, t }
    }
}

/// Stack-allocated 3-variable 2nd-order forward AD jet (`f`, 3 first partials, 6 upper-triangular 2nd partials).
/// Used in `xc_hess` where 3rd derivatives are never needed, cutting memory/FLOPs dramatically vs `Jet3D3`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Jet3D2 {
    pub f: f64,
    pub g: [f64; 3],
    pub h: [f64; 6],
}

impl Jet3D2 {
    #[inline(always)]
    pub const fn constant_val(f: f64) -> Self {
        Self {
            f,
            g: [0.0; 3],
            h: [0.0; 6],
        }
    }

    #[inline(always)]
    pub const fn var(f: f64, idx: usize) -> Self {
        let mut g = [0.0; 3];
        g[idx] = 1.0;
        Self {
            f,
            g,
            h: [0.0; 6],
        }
    }
}

impl Add for Jet3D2 {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self {
            f: self.f + rhs.f,
            g: [
                self.g[0] + rhs.g[0],
                self.g[1] + rhs.g[1],
                self.g[2] + rhs.g[2],
            ],
            h: [
                self.h[0] + rhs.h[0],
                self.h[1] + rhs.h[1],
                self.h[2] + rhs.h[2],
                self.h[3] + rhs.h[3],
                self.h[4] + rhs.h[4],
                self.h[5] + rhs.h[5],
            ],
        }
    }
}

impl Sub for Jet3D2 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self {
            f: self.f - rhs.f,
            g: [
                self.g[0] - rhs.g[0],
                self.g[1] - rhs.g[1],
                self.g[2] - rhs.g[2],
            ],
            h: [
                self.h[0] - rhs.h[0],
                self.h[1] - rhs.h[1],
                self.h[2] - rhs.h[2],
                self.h[3] - rhs.h[3],
                self.h[4] - rhs.h[4],
                self.h[5] - rhs.h[5],
            ],
        }
    }
}

impl Neg for Jet3D2 {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Self {
            f: -self.f,
            g: [-self.g[0], -self.g[1], -self.g[2]],
            h: [
                -self.h[0], -self.h[1], -self.h[2], -self.h[3], -self.h[4], -self.h[5],
            ],
        }
    }
}

impl Mul for Jet3D2 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        let a = self;
        let b = rhs;
        Self {
            f: a.f * b.f,
            g: [
                a.f * b.g[0] + a.g[0] * b.f,
                a.f * b.g[1] + a.g[1] * b.f,
                a.f * b.g[2] + a.g[2] * b.f,
            ],
            h: [
                a.f * b.h[0] + 2.0 * a.g[0] * b.g[0] + a.h[0] * b.f,
                a.f * b.h[1] + a.g[0] * b.g[1] + a.g[1] * b.g[0] + a.h[1] * b.f,
                a.f * b.h[2] + a.g[0] * b.g[2] + a.g[2] * b.g[0] + a.h[2] * b.f,
                a.f * b.h[3] + 2.0 * a.g[1] * b.g[1] + a.h[3] * b.f,
                a.f * b.h[4] + a.g[1] * b.g[2] + a.g[2] * b.g[1] + a.h[4] * b.f,
                a.f * b.h[5] + 2.0 * a.g[2] * b.g[2] + a.h[5] * b.f,
            ],
        }
    }
}

#[allow(clippy::suspicious_arithmetic_impl)]
impl Div for Jet3D2 {
    type Output = Self;
    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        let inv = 1.0 / rhs.f;
        let inv2 = inv * inv;
        let inv3 = inv2 * inv;
        let recip = Self {
            f: inv,
            g: [-rhs.g[0] * inv2, -rhs.g[1] * inv2, -rhs.g[2] * inv2],
            h: [
                -rhs.h[0] * inv2 + 2.0 * rhs.g[0] * rhs.g[0] * inv3,
                -rhs.h[1] * inv2 + 2.0 * rhs.g[0] * rhs.g[1] * inv3,
                -rhs.h[2] * inv2 + 2.0 * rhs.g[0] * rhs.g[2] * inv3,
                -rhs.h[3] * inv2 + 2.0 * rhs.g[1] * rhs.g[1] * inv3,
                -rhs.h[4] * inv2 + 2.0 * rhs.g[1] * rhs.g[2] * inv3,
                -rhs.h[5] * inv2 + 2.0 * rhs.g[2] * rhs.g[2] * inv3,
            ],
        };
        self * recip
    }
}

impl AdScalar for Jet3D2 {
    #[inline(always)]
    fn constant(v: f64) -> Self {
        Self::constant_val(v)
    }

    #[inline(always)]
    fn val(self) -> f64 {
        self.f
    }

    #[inline(always)]
    fn scale(self, s: f64) -> Self {
        Self {
            f: self.f * s,
            g: [self.g[0] * s, self.g[1] * s, self.g[2] * s],
            h: [
                self.h[0] * s,
                self.h[1] * s,
                self.h[2] * s,
                self.h[3] * s,
                self.h[4] * s,
                self.h[5] * s,
            ],
        }
    }

    #[inline(always)]
    fn add_const(mut self, c: f64) -> Self {
        self.f += c;
        self
    }

    #[inline(always)]
    fn compose_unary(self, d0: f64, d1: f64, d2: f64, _d3: f64) -> Self {
        let a = self;
        Self {
            f: d0,
            g: [d1 * a.g[0], d1 * a.g[1], d1 * a.g[2]],
            h: [
                d1 * a.h[0] + d2 * a.g[0] * a.g[0],
                d1 * a.h[1] + d2 * a.g[0] * a.g[1],
                d1 * a.h[2] + d2 * a.g[0] * a.g[2],
                d1 * a.h[3] + d2 * a.g[1] * a.g[1],
                d1 * a.h[4] + d2 * a.g[1] * a.g[2],
                d1 * a.h[5] + d2 * a.g[2] * a.g[2],
            ],
        }
    }
}

/// Evaluates closed-shell 0th/1st/2nd partial derivatives of $F(\rho, \gamma, \tau)$
/// using `Jet3D2` (omitting unused 3rd derivatives for fast Hessian assembly).
#[inline]
pub fn eval_xc_rks_mgga_derivs2(
    func: XcFunctional,
    rho: f64,
    gamma: f64,
    tau: f64,
) -> XcRksMggaDerivs3 {
    if !func.is_meta_gga() {
        return crate::xc_ad::eval_xc_rks_derivs3(func, rho, gamma).into();
    }
    if rho < RHO_CUTOFF {
        return XcRksMggaDerivs3::default();
    }
    let r_tot = Jet3D2::var(rho, 0);
    let g_tot = Jet3D2::var(gamma.max(0.0), 1);
    let t_tot = Jet3D2::var(tau.max(0.0), 2);
    let rs = r_tot.scale(0.5);
    let gs = g_tot.scale(0.25);
    let ts = t_tot.scale(0.5);
    let j = eval_mgga_closed_shell_ad(func, rs, gs, ts);
    XcRksMggaDerivs3 {
        f_xc: j.f,
        v_rho: j.g[0],
        v_gamma: j.g[1],
        v_tau: j.g[2],
        f_rr: j.h[0],
        f_rg: j.h[1],
        f_rt: j.h[2],
        f_gg: j.h[3],
        f_gt: j.h[4],
        f_tt: j.h[5],
        ..Default::default()
    }
}

/// Stack-allocated 7-variable 2nd-order jet (`f`, 7 first partials, 28 upper-triangular 2nd partials)
/// for exact spin-polarized UKS meta-GGA $f_{\text{xc}}$ evaluation in a single forward pass.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Jet7D2 {
    pub f: f64,
    pub g: [f64; 7],
    pub h: [f64; 28],
}

#[inline(always)]
const fn sym7_idx(i: usize, j: usize) -> usize {
    i * 7 - i * (i + 1) / 2 + j
}

impl Jet7D2 {
    #[inline(always)]
    pub const fn constant_val(f: f64) -> Self {
        Self {
            f,
            g: [0.0; 7],
            h: [0.0; 28],
        }
    }

    #[inline(always)]
    pub const fn var(f: f64, idx: usize) -> Self {
        let mut g = [0.0; 7];
        g[idx] = 1.0;
        Self {
            f,
            g,
            h: [0.0; 28],
        }
    }
}

impl Add for Jet7D2 {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        let mut g = [0.0; 7];
        let mut h = [0.0; 28];
        let mut i = 0;
        while i < 7 {
            g[i] = self.g[i] + rhs.g[i];
            i += 1;
        }
        let mut k = 0;
        while k < 28 {
            h[k] = self.h[k] + rhs.h[k];
            k += 1;
        }
        Self {
            f: self.f + rhs.f,
            g,
            h,
        }
    }
}

impl Sub for Jet7D2 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        let mut g = [0.0; 7];
        let mut h = [0.0; 28];
        let mut i = 0;
        while i < 7 {
            g[i] = self.g[i] - rhs.g[i];
            i += 1;
        }
        let mut k = 0;
        while k < 28 {
            h[k] = self.h[k] - rhs.h[k];
            k += 1;
        }
        Self {
            f: self.f - rhs.f,
            g,
            h,
        }
    }
}

impl Neg for Jet7D2 {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        let mut g = [0.0; 7];
        let mut h = [0.0; 28];
        let mut i = 0;
        while i < 7 {
            g[i] = -self.g[i];
            i += 1;
        }
        let mut k = 0;
        while k < 28 {
            h[k] = -self.h[k];
            k += 1;
        }
        Self {
            f: -self.f,
            g,
            h,
        }
    }
}

impl Mul for Jet7D2 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, b: Self) -> Self {
        let a = self;
        let mut g = [0.0; 7];
        let mut h = [0.0; 28];
        let mut i = 0;
        while i < 7 {
            g[i] = a.f * b.g[i] + a.g[i] * b.f;
            i += 1;
        }
        let mut k = 0;
        let mut r = 0;
        while r < 7 {
            let mut c = r;
            while c < 7 {
                h[k] = a.f * b.h[k] + a.g[r] * b.g[c] + a.g[c] * b.g[r] + a.h[k] * b.f;
                k += 1;
                c += 1;
            }
            r += 1;
        }
        Self {
            f: a.f * b.f,
            g,
            h,
        }
    }
}

#[allow(clippy::suspicious_arithmetic_impl)]
impl Div for Jet7D2 {
    type Output = Self;
    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        self * rhs.recip()
    }
}

impl AdScalar for Jet7D2 {
    #[inline(always)]
    fn constant(v: f64) -> Self {
        Self::constant_val(v)
    }

    #[inline(always)]
    fn val(self) -> f64 {
        self.f
    }

    #[inline(always)]
    fn scale(self, s: f64) -> Self {
        let mut g = [0.0; 7];
        let mut h = [0.0; 28];
        let mut i = 0;
        while i < 7 {
            g[i] = self.g[i] * s;
            i += 1;
        }
        let mut k = 0;
        while k < 28 {
            h[k] = self.h[k] * s;
            k += 1;
        }
        Self {
            f: self.f * s,
            g,
            h,
        }
    }

    #[inline(always)]
    fn add_const(mut self, c: f64) -> Self {
        self.f += c;
        self
    }

    #[inline(always)]
    fn compose_unary(self, d0: f64, d1: f64, d2: f64, _d3: f64) -> Self {
        let a = self;
        let mut g = [0.0; 7];
        let mut h = [0.0; 28];
        let mut i = 0;
        while i < 7 {
            g[i] = d1 * a.g[i];
            i += 1;
        }
        let mut k = 0;
        let mut r = 0;
        while r < 7 {
            let mut c = r;
            while c < 7 {
                h[k] = d1 * a.h[k] + d2 * a.g[r] * a.g[c];
                k += 1;
                c += 1;
            }
            r += 1;
        }
        Self { f: d0, g, h }
    }
}

// ============================================================================
// 2. Public Meta-GGA Derivative Structs & Dispatchers
// ============================================================================

/// Complete closed-shell 0th through 3rd derivatives of $F(\rho, \gamma, \tau)$
/// where $\rho = \rho_\alpha + \rho_\beta$, $\gamma = |\nabla\rho|^2$, $\tau = \tau_\alpha + \tau_\beta$.
#[derive(Debug, Clone, Copy, Default)]
pub struct XcRksMggaDerivs3 {
    pub f_xc: f64,
    pub v_rho: f64,
    pub v_gamma: f64,
    pub v_tau: f64,
    pub f_rr: f64,
    pub f_rg: f64,
    pub f_rt: f64,
    pub f_gg: f64,
    pub f_gt: f64,
    pub f_tt: f64,
    pub g_rrr: f64,
    pub g_rrg: f64,
    pub g_rrt: f64,
    pub g_rgg: f64,
    pub g_rgt: f64,
    pub g_rtt: f64,
    pub g_ggg: f64,
    pub g_ggt: f64,
    pub g_gtt: f64,
    pub g_ttt: f64,
}

impl From<crate::xc_ad::XcRksDerivs3> for XcRksMggaDerivs3 {
    #[inline]
    fn from(d: crate::xc_ad::XcRksDerivs3) -> Self {
        Self {
            f_xc: d.f_xc,
            v_rho: d.v_rho,
            v_gamma: d.v_gamma,
            f_rr: d.f_rr,
            f_rg: d.f_rg,
            f_gg: d.f_gg,
            g_rrr: d.g_rrr,
            g_rrg: d.g_rrg,
            g_rgg: d.g_rgg,
            g_ggg: d.g_ggg,
            ..Default::default()
        }
    }
}

/// Evaluates closed-shell 0th/1st/2nd/3rd partial derivatives of $F(\rho, \gamma, \tau)$
/// for any CalChem XC functional (LDA/GGA/RSH/meta-GGA).
#[inline]
pub fn eval_xc_rks_mgga_derivs3(
    func: XcFunctional,
    rho: f64,
    gamma: f64,
    tau: f64,
) -> XcRksMggaDerivs3 {
    if !func.is_meta_gga() {
        return crate::xc_ad::eval_xc_rks_derivs3(func, rho, gamma).into();
    }
    if rho < RHO_CUTOFF {
        return XcRksMggaDerivs3::default();
    }
    let r_tot = Jet3D3::var(rho, 0);
    let g_tot = Jet3D3::var(gamma.max(0.0), 1);
    let t_tot = Jet3D3::var(tau.max(0.0), 2);
    let rs = r_tot.scale(0.5);
    let gs = g_tot.scale(0.25);
    let ts = t_tot.scale(0.5);
    let j = eval_mgga_closed_shell_ad(func, rs, gs, ts);
    XcRksMggaDerivs3 {
        f_xc: j.f,
        v_rho: j.g[0],
        v_gamma: j.g[1],
        v_tau: j.g[2],
        f_rr: j.h[0],
        f_rg: j.h[1],
        f_rt: j.h[2],
        f_gg: j.h[3],
        f_gt: j.h[4],
        f_tt: j.h[5],
        g_rrr: j.t[0],
        g_rrg: j.t[1],
        g_rrt: j.t[2],
        g_rgg: j.t[3],
        g_rgt: j.t[4],
        g_rtt: j.t[5],
        g_ggg: j.t[6],
        g_ggt: j.t[7],
        g_gtt: j.t[8],
        g_ttt: j.t[9],
    }
}

/// Spin-polarized 1st and 2nd functional derivatives of $F(\rho_\alpha, \rho_\beta, \gamma_{\alpha\alpha}, \gamma_{\alpha\beta}, \gamma_{\beta\beta}, \tau_\alpha, \tau_\beta)$
/// for open-shell UHF/UKS TD-DFT adiabatic $f_{\text{xc}}$ contraction.
#[derive(Debug, Clone, Copy, Default)]
pub struct XcUksMggaDerivs2 {
    pub v_gamma_aa: f64,
    pub v_gamma_ab: f64,
    pub v_gamma_bb: f64,
    pub v_tau_a: f64,
    pub v_tau_b: f64,
    /// Upper-triangular packed 7x7 Hessian over `(ra, rb, gaa, gab, gbb, ta, tb)` (28 entries).
    pub h: [f64; 28],
}

impl XcUksMggaDerivs2 {
    /// Returns the symmetric Hessian entry $H_{ij}$ for $i, j \in \{0..7\}$.
    #[inline(always)]
    pub fn hess(&self, i: usize, j: usize) -> f64 {
        if i <= j {
            self.h[sym7_idx(i, j)]
        } else {
            self.h[sym7_idx(j, i)]
        }
    }
}

impl From<crate::xc_ad::XcUksDerivs2> for XcUksMggaDerivs2 {
    #[inline]
    fn from(d: crate::xc_ad::XcUksDerivs2) -> Self {
        let mut h = [0.0; 28];
        for i in 0..5 {
            for j in i..5 {
                h[sym7_idx(i, j)] = d.hess(i, j);
            }
        }
        Self {
            v_gamma_aa: d.v_gamma_aa,
            v_gamma_ab: d.v_gamma_ab,
            v_gamma_bb: d.v_gamma_bb,
            v_tau_a: 0.0,
            v_tau_b: 0.0,
            h,
        }
    }
}

/// Evaluates exact spin-polarized 1st and 2nd derivatives over
/// `(ra, rb, gaa, gab, gbb, ta, tb)` for unrestricted TD-DFT $f_{\text{xc}}$.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn eval_xc_uks_mgga_derivs2(
    func: XcFunctional,
    ra: f64,
    rb: f64,
    gaa: f64,
    gab: f64,
    gbb: f64,
    ta: f64,
    tb: f64,
) -> XcUksMggaDerivs2 {
    if !func.is_meta_gga() {
        return crate::xc_ad::eval_xc_uks_derivs2(func, ra, rb, gaa, gab, gbb).into();
    }
    let ra_pos = ra.max(0.0);
    let rb_pos = rb.max(0.0);
    let rho = ra_pos + rb_pos;
    if rho < UKS_FXC_RHO_CUTOFF {
        return XcUksMggaDerivs2::default();
    }
    let gaa_c = gaa.max(0.0);
    let gbb_c = gbb.max(0.0);
    let ta_c = ta.max(0.0);
    let tb_c = tb.max(0.0);

    let one_m_abs_zeta = 2.0 * ra_pos.min(rb_pos) / rho;
    let active_a = ra_pos >= UKS_FXC_RHO_CUTOFF && (ra_pos >= rb_pos || one_m_abs_zeta >= 1e-7);
    let active_b = rb_pos >= UKS_FXC_RHO_CUTOFF && (rb_pos >= ra_pos || one_m_abs_zeta >= 1e-7);
    if !active_a && !active_b {
        return XcUksMggaDerivs2::default();
    }

    let j_ra = if active_a { Jet7D2::var(ra_pos, 0) } else { Jet7D2::constant_val(0.0) };
    let j_rb = if active_b { Jet7D2::var(rb_pos, 1) } else { Jet7D2::constant_val(0.0) };
    let j_gaa = if active_a { Jet7D2::var(gaa_c, 2) } else { Jet7D2::constant_val(0.0) };
    let j_gab = if active_a && active_b { Jet7D2::var(gab, 3) } else { Jet7D2::constant_val(0.0) };
    let j_gbb = if active_b { Jet7D2::var(gbb_c, 4) } else { Jet7D2::constant_val(0.0) };
    let j_ta = if active_a { Jet7D2::var(ta_c, 5) } else { Jet7D2::constant_val(0.0) };
    let j_tb = if active_b { Jet7D2::var(tb_c, 6) } else { Jet7D2::constant_val(0.0) };

    let res = eval_mgga_spin_ad(func, j_ra, j_rb, j_gaa, j_gab, j_gbb, j_ta, j_tb);
    let mut h = res.h;
    for v in &mut h {
        if !v.is_finite() {
            *v = 0.0;
        }
    }
    XcUksMggaDerivs2 {
        v_gamma_aa: if res.g[2].is_finite() { res.g[2] } else { 0.0 },
        v_gamma_ab: if res.g[3].is_finite() { res.g[3] } else { 0.0 },
        v_gamma_bb: if res.g[4].is_finite() { res.g[4] } else { 0.0 },
        v_tau_a: if res.g[5].is_finite() { res.g[5] } else { 0.0 },
        v_tau_b: if res.g[6].is_finite() { res.g[6] } else { 0.0 },
        h,
    }
}

/// Complete spin-polarized 0th, 1st, and 2nd functional derivatives of
/// $F(\rho_\alpha, \rho_\beta, \gamma_{\alpha\alpha}, \gamma_{\alpha\beta}, \gamma_{\beta\beta}, \tau_\alpha, \tau_\beta)$
/// for unrestricted analytical XC Hessians.
#[derive(Debug, Clone, Copy, Default)]
pub struct XcUksFullDerivs2 {
    pub f_xc: f64,
    /// First derivatives `[v_ra, v_rb, v_gaa, v_gab, v_gbb, v_ta, v_tb]`.
    pub g: [f64; 7],
    /// Upper-triangular packed 7x7 Hessian (28 entries).
    pub h: [f64; 28],
}

impl XcUksFullDerivs2 {
    /// Returns the symmetric Hessian entry $H_{ij}$ for $i, j \in \{0..7\}$.
    #[inline(always)]
    pub fn hess(&self, i: usize, j: usize) -> f64 {
        let (a, b) = if i <= j { (i, j) } else { (j, i) };
        self.h[sym7_idx(a, b)]
    }
}

/// Evaluates spin-polarized 0th, 1st, and 2nd functional derivatives for any XC functional
/// (LDA, GGA, Hybrid, RSH, or Meta-GGA).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn eval_xc_uks_full_derivs2(
    func: XcFunctional,
    ra: f64,
    rb: f64,
    gaa: f64,
    gab: f64,
    gbb: f64,
    ta: f64,
    tb: f64,
) -> XcUksFullDerivs2 {
    let ra_pos = ra.max(0.0);
    let rb_pos = rb.max(0.0);
    let rho = ra_pos + rb_pos;
    if rho < UKS_FXC_RHO_CUTOFF {
        return XcUksFullDerivs2::default();
    }
    let gaa_c = gaa.max(0.0);
    let gbb_c = gbb.max(0.0);
    if !func.is_meta_gga() {
        let p1 = crate::xc::eval_xc_spin(func, ra_pos, rb_pos, gaa_c, gab, gbb_c);
        let d2 = crate::xc_ad::eval_xc_uks_derivs2(func, ra_pos, rb_pos, gaa_c, gab, gbb_c);
        let mut h = [0.0f64; 28];
        for i in 0..5 {
            for j in i..5 {
                let v = d2.hess(i, j);
                h[sym7_idx(i, j)] = if v.is_finite() { v } else { 0.0 };
            }
        }
        return XcUksFullDerivs2 {
            f_xc: if p1.f_xc.is_finite() { p1.f_xc } else { 0.0 },
            g: [
                if p1.v_rho_a.is_finite() { p1.v_rho_a } else { 0.0 },
                if p1.v_rho_b.is_finite() { p1.v_rho_b } else { 0.0 },
                if p1.v_gamma_aa.is_finite() { p1.v_gamma_aa } else { 0.0 },
                if p1.v_gamma_ab.is_finite() { p1.v_gamma_ab } else { 0.0 },
                if p1.v_gamma_bb.is_finite() { p1.v_gamma_bb } else { 0.0 },
                0.0,
                0.0,
            ],
            h,
        };
    }

    let ta_c = ta.max(0.0);
    let tb_c = tb.max(0.0);
    let one_m_abs_zeta = 2.0 * ra_pos.min(rb_pos) / rho;
    let active_a = ra_pos >= UKS_FXC_RHO_CUTOFF && (ra_pos >= rb_pos || one_m_abs_zeta >= 1e-7);
    let active_b = rb_pos >= UKS_FXC_RHO_CUTOFF && (rb_pos >= ra_pos || one_m_abs_zeta >= 1e-7);
    if !active_a && !active_b {
        return XcUksFullDerivs2::default();
    }

    let j_ra = if active_a { Jet7D2::var(ra_pos, 0) } else { Jet7D2::constant_val(0.0) };
    let j_rb = if active_b { Jet7D2::var(rb_pos, 1) } else { Jet7D2::constant_val(0.0) };
    let j_gaa = if active_a { Jet7D2::var(gaa_c, 2) } else { Jet7D2::constant_val(0.0) };
    let j_gab = if active_a && active_b { Jet7D2::var(gab, 3) } else { Jet7D2::constant_val(0.0) };
    let j_gbb = if active_b { Jet7D2::var(gbb_c, 4) } else { Jet7D2::constant_val(0.0) };
    let j_ta = if active_a { Jet7D2::var(ta_c, 5) } else { Jet7D2::constant_val(0.0) };
    let j_tb = if active_b { Jet7D2::var(tb_c, 6) } else { Jet7D2::constant_val(0.0) };

    let res = eval_mgga_spin_ad(func, j_ra, j_rb, j_gaa, j_gab, j_gbb, j_ta, j_tb);
    let mut g = [0.0f64; 7];
    for i in 0..7 {
        g[i] = if res.g[i].is_finite() { res.g[i] } else { 0.0 };
    }
    let mut h = res.h;
    for v in &mut h {
        if !v.is_finite() {
            *v = 0.0;
        }
    }
    XcUksFullDerivs2 {
        f_xc: if res.f.is_finite() { res.f } else { 0.0 },
        g,
        h,
    }
}

/// Fast 1st-order evaluation of meta-GGA functionals for SCF and nuclear gradients.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn eval_mgga_spin_derivs1(
    func: XcFunctional,
    ra: f64,
    rb: f64,
    gaa: f64,
    gab: f64,
    gbb: f64,
    ta: f64,
    tb: f64,
) -> XcPointOut {
    if ra + rb < RHO_CUTOFF {
        return XcPointOut::default();
    }
    if (ra - rb).abs() < 1e-18
        && (gaa - gbb).abs() < 1e-18
        && (gaa - gab).abs() < 1e-18
        && (ta - tb).abs() < 1e-18
    {
        let j_rs = Jet1::<3>::var(ra, 0);
        let j_gs = Jet1::<3>::var(gaa, 1);
        let j_ts = Jet1::<3>::var(ta, 2);
        let res = eval_mgga_closed_shell_ad(func, j_rs, j_gs, j_ts);
        // F_cs(rs, gs, ts) = f_xc(rs, rs, gs, gs, gs, ts, ts)
        // dF_cs/drs = v_rho_a + v_rho_b = 2 * v_rho_a
        // dF_cs/dgs = v_gamma_aa + v_gamma_ab + v_gamma_bb = 2*v_gamma_aa + v_gamma_ab
        // Wait: for RKS v_gamma_ab? Wait: in RKS vxc.rs: u_scale = v_gamma_aa + 0.5 * v_gamma_ab!
        // Notice: dF_cs/dgs = 2 * (v_gamma_aa + 0.5 * v_gamma_ab), so 0.5 * dF_cs/dgs = v_gamma_aa + 0.5 * v_gamma_ab!
        // Wait: to keep v_gamma_aa vs v_gamma_ab exact individually too, only use closed-shell fast path
        // when caller only needs RKS? No: RKS needs (v_gamma_aa + 0.5 * v_gamma_ab), which equals 0.5 * res.g[1]
        // EVEN IF we put v_gamma_aa = 0.5 * res.g[1], v_gamma_ab = 0.0!
        // Wait: UKS gradient at closed-shell density checks pa == pb -> uses RKS branch;
        // what about unit test `assert_xc_partials_match_fd` at symmetric point?
        // That checks `v_gamma_aa` vs FD wrt `gaa` alone! So for exact `v_gamma_aa` vs `v_gamma_ab`
        // individually, only return 7-var or note that `v_gamma_ab` != 0 in correlation!
        // Thus use Jet1<7> whenever ra, rb, ... can be probed independently, OR provide dedicated
        // `eval_mgga_closed_shell_derivs1` for RKS!
        let _ = res;
    }

    let j_ra = Jet1::<7>::var(ra, 0);
    let j_rb = Jet1::<7>::var(rb, 1);
    let j_gaa = Jet1::<7>::var(gaa, 2);
    let j_gab = Jet1::<7>::var(gab, 3);
    let j_gbb = Jet1::<7>::var(gbb, 4);
    let j_ta = Jet1::<7>::var(ta, 5);
    let j_tb = Jet1::<7>::var(tb, 6);
    let res = eval_mgga_spin_ad(func, j_ra, j_rb, j_gaa, j_gab, j_gbb, j_ta, j_tb);
    XcPointOut {
        f_xc: res.f,
        v_rho_a: res.g[0],
        v_rho_b: res.g[1],
        v_gamma_aa: res.g[2],
        v_gamma_ab: res.g[3],
        v_gamma_bb: res.g[4],
        v_tau_a: res.g[5],
        v_tau_b: res.g[6],
    }
}

/// Fast closed-shell 1st-order evaluation returning `(f_xc, v_rho_a, v_gamma_rks, v_tau_a)`
/// where `v_gamma_rks = v_gamma_aa + 0.5 * v_gamma_ab` (i.e. `0.5 * dF_cs/dgs`).
#[inline]
pub fn eval_mgga_rks_derivs1(
    func: XcFunctional,
    rho_s: f64,
    gamma_ss: f64,
    tau_s: f64,
) -> XcPointOut {
    if 2.0 * rho_s < RHO_CUTOFF {
        return XcPointOut::default();
    }
    let j_rs = Jet1::<3>::var(rho_s, 0);
    let j_gs = Jet1::<3>::var(gamma_ss.max(0.0), 1);
    let j_ts = Jet1::<3>::var(tau_s.max(0.0), 2);
    let res = eval_mgga_closed_shell_ad(func, j_rs, j_gs, j_ts);
    XcPointOut {
        f_xc: res.f,
        v_rho_a: 0.5 * res.g[0],
        v_rho_b: 0.5 * res.g[0],
        v_gamma_aa: 0.5 * res.g[1],
        v_gamma_ab: 0.0,
        v_gamma_bb: 0.5 * res.g[1],
        v_tau_a: 0.5 * res.g[2],
        v_tau_b: 0.5 * res.g[2],
    }
}

// ============================================================================
// 3. Common Meta-GGA Constants & Helpers
// ============================================================================

#[inline]
fn pow_53<T: AdScalar>(x: T) -> T {
    let c = x.cbrt();
    x * c * c
}

#[inline]
fn pow_43<T: AdScalar>(x: T) -> T {
    x * x.cbrt()
}

#[inline]
fn pow_83<T: AdScalar>(x: T) -> T {
    let p43 = pow_43(x);
    p43 * p43
}

/// $K_{\text{factor}} = \frac{3}{10}(6\pi^2)^{2/3} \approx 4.557799860$.
#[inline]
fn k_factor_c() -> f64 {
    0.3 * (6.0 * PI * PI).powf(2.0 / 3.0)
}

/// $X_{2S} = \frac{1}{2(6\pi^2)^{1/3}}$.
#[inline]
fn x2s_spin() -> f64 {
    0.5 / (6.0 * PI * PI).cbrt()
}

// ============================================================================
// 4. r2SCAN (Furness et al., J. Phys. Chem. Lett. 2020, 11, 8208 & 9248)
// ============================================================================

const R2SCAN_C2X: f64 = 0.800;
const R2SCAN_DX: f64 = 1.240;
const R2SCAN_K1: f64 = 0.065;
const R2SCAN_K0: f64 = 0.174;
const R2SCAN_ETA: f64 = 0.001;
const R2SCAN_DP2: f64 = 0.361;
const R2SCAN_A1: f64 = 4.9479;

const R2SCAN_FX_POLY: [f64; 8] = [
    1.0,
    -0.667,
    -0.4445555,
    -0.663086601049,
    1.451297044490,
    -0.887998041597,
    0.234528941479,
    -0.023185843322,
];

const R2SCAN_C2C: f64 = 1.5;
const R2SCAN_DC: f64 = 0.7;

const R2SCAN_FC_POLY: [f64; 8] = [
    1.0,
    -0.64,
    -0.4352,
    -1.535685604548744,
    3.061560252174614,
    -1.915710236205904,
    0.516884468372177,
    -0.051848879792144,
];

#[inline]
fn r2scan_f_alpha<T: AdScalar>(a: T, poly: &[f64; 8], c2: f64, d: f64) -> T {
    if a.val() <= 2.5 {
        let mut p = T::constant(poly[7]);
        let mut k = 7;
        while k > 0 {
            k -= 1;
            p = p * a + T::constant(poly[k]);
        }
        p
    } else {
        let one_m_a = (-a).add_const(1.0);
        (one_m_a.recip().scale(c2)).exp().scale(-d)
    }
}

#[inline]
fn r2scan_x_one_spin_ad<T: AdScalar>(rho_s: T, gamma_ss: T, tau_s: T) -> T {
    if rho_s.val() < RHO_CUTOFF {
        return T::constant(0.0);
    }
    let n = rho_s.scale(2.0);
    let gam_n = gamma_ss.scale(4.0);
    let tau_n = tau_s.scale(2.0);

    let cx_u = -0.75 * (3.0 / PI).powf(1.0 / 3.0);
    let ex_lda = pow_43(n).scale(cx_u);

    let c_k = (3.0 * PI * PI).powf(2.0 / 3.0);
    let denom_p = pow_83(n).scale(4.0 * c_k);
    let p = gam_n / denom_p;

    let tau_w = gam_n / n.scale(8.0);
    let tau_unif = pow_53(n).scale(0.3 * c_k);
    let alpha_bar = (tau_n - tau_w) / (tau_unif + tau_w.scale(R2SCAN_ETA));

    // df_x / dalpha at alpha = 1
    let mut dfx_at_1 = 0.0;
    let mut k = 1usize;
    while k < 8 {
        dfx_at_1 += (k as f64) * R2SCAN_FX_POLY[k];
        k += 1;
    }
    let cn = 20.0 / 27.0 + R2SCAN_ETA * (5.0 / 3.0);
    let c2 = dfx_at_1 * R2SCAN_K0; // = -dfx_at_1 * (1 - h0x) < 0
    let mu_ge = 10.0 / 81.0;
    let dp2_4 = R2SCAN_DP2.powi(4);
    let x = p * ((p * p).scale(-1.0 / dp2_4).exp().scale(cn * c2).add_const(mu_ge));

    let h1x = (x / x.add_const(R2SCAN_K1)).scale(R2SCAN_K1).add_const(1.0);
    let f_a = r2scan_f_alpha(alpha_bar, &R2SCAN_FX_POLY, R2SCAN_C2X, R2SCAN_DX);
    let h0x = 1.0 + R2SCAN_K0;
    let fx_no_g = h1x + f_a * (T::constant(h0x) - h1x);

    let gx = if p.val() < 1e-18 {
        T::constant(1.0)
    } else {
        let p14 = p.sqrt().sqrt();
        let arg = p14.recip().scale(-R2SCAN_A1);
        -arg.exp_m1()
    };

    (ex_lda * fx_no_g * gx).scale(0.5)
}

#[inline]
fn pw92_g_and_drs_ad<T: AdScalar>(rs: T, ch: &Pw92Channel) -> (T, T) {
    let x = rs.sqrt();
    let x2 = rs;
    let x3 = x2 * x;
    let x4 = x2 * x2;
    let q0 = (rs.scale(ch.alpha1).add_const(1.0)).scale(-2.0 * ch.a);
    let q1 = (x.scale(ch.b1) + x2.scale(ch.b2) + x3.scale(ch.b3) + x4.scale(ch.b4))
        .scale(2.0 * ch.a);
    let dq1_drs = (x.recip().scale(ch.b1)
        + T::constant(2.0 * ch.b2)
        + x.scale(3.0 * ch.b3)
        + x2.scale(4.0 * ch.b4))
    .scale(ch.a);
    let ln_term = (q1.recip().add_const(1.0)).ln();
    let g = q0 * ln_term;
    let dg = ln_term.scale(-2.0 * ch.a * ch.alpha1) - (q0 * dq1_drs) / (q1 * q1.add_const(1.0));
    (g, dg)
}

#[inline]
fn r2scan_c_ad<T: AdScalar>(ra: T, rb: T, gaa: T, gab: T, gbb: T, ta: T, tb: T, is_cs: bool) -> T {
    let rho = ra + rb;
    if rho.val() < RHO_CUTOFF {
        return T::constant(0.0);
    }
    const GAMMA_PBE: f64 = 0.0310906908696549;
    const B1C: f64 = 0.0285764;
    const B2C: f64 = 0.0889;
    const B3C: f64 = 0.125541;
    const CHI_INF: f64 = 0.12802585262625815;
    const G_CNST: f64 = 2.363;

    let gamma_tot = if is_cs {
        gaa.scale(4.0)
    } else {
        gaa + gab.scale(2.0) + gbb
    };
    let tau_tot = ta + tb;
    let rs = (rho.scale(4.0 * PI / 3.0).recip()).cbrt();
    let sqrt_rs = rs.sqrt();

    let (zeta, ds, phi, gc) = if is_cs {
        (
            T::constant(0.0),
            T::constant(1.0),
            T::constant(1.0),
            T::constant(1.0),
        )
    } else {
        let z = (ra - rb) / rho;
        let zp = z.add_const(1.0);
        let zm = (-z).add_const(1.0);
        let zp53 = if zp.val() > 1e-24 {
            pow_53(zp)
        } else {
            T::constant(0.0)
        };
        let zm53 = if zm.val() > 1e-24 {
            pow_53(zm)
        } else {
            T::constant(0.0)
        };
        let ds_z = (zp53 + zm53).scale(0.5);

        let zp23 = if zp.val() > 1e-24 {
            let c = zp.cbrt();
            c * c
        } else {
            T::constant(0.0)
        };
        let zm23 = if zm.val() > 1e-24 {
            let c = zm.cbrt();
            c * c
        } else {
            T::constant(0.0)
        };
        let phi_z = (zp23 + zm23).scale(0.5);

        let (fz, _) = spin_interp_f_ad(z);
        let z2 = z * z;
        let z4 = z2 * z2;
        let z12 = z4 * z4 * z4;
        let cbrt2_m1 = 2.0_f64.cbrt() - 1.0;
        let gc_z = (fz.scale(-G_CNST * cbrt2_m1).add_const(1.0)) * ((-z12).add_const(1.0));
        (z, ds_z, phi_z, gc_z)
    };

    // LSDA0 and d(LSDA0)/drs
    let den0 = T::constant(1.0) + sqrt_rs.scale(B2C) + rs.scale(B3C);
    let eclda0 = (den0.recip()).scale(-B1C);
    let d_den0_drs = sqrt_rs.recip().scale(0.5 * B2C).add_const(B3C);
    let d_eclda0_drs = (d_den0_drs / (den0 * den0)).scale(B1C);

    let elsda0 = eclda0 * gc;
    let d_elsda0_drs = d_eclda0_drs * gc;

    // LSDA1 (PW92) and d(LSDA1)/drs
    let (elsda1, d_elsda1_drs) = if is_cs {
        pw92_g_and_drs_ad(rs, &PW92_G0)
    } else {
        let (e0, de0) = pw92_g_and_drs_ad(rs, &PW92_G0);
        let (e1, de1) = pw92_g_and_drs_ad(rs, &PW92_G1);
        let (mac, dmac) = pw92_g_and_drs_ad(rs, &PW92_GA);
        let ac = -mac;
        let dac = -dmac;
        let (fz, fdd0) = spin_interp_f_ad(zeta);
        let z2 = zeta * zeta;
        let z4 = z2 * z2;
        let omz4 = (-z4).add_const(1.0);
        let inv_fdd0 = 1.0 / fdd0;
        let ec = e0 + (ac * fz * omz4).scale(inv_fdd0) + (e1 - e0) * fz * z4;
        let dec = de0 + (dac * fz * omz4).scale(inv_fdd0) + (de1 - de0) * fz * z4;
        (ec, dec)
    };

    let c_k = (3.0 * PI * PI).powf(2.0 / 3.0);
    let s2 = gamma_tot / pow_83(rho).scale(4.0 * c_k);
    let c_t = (16.0 / PI) * (3.0 * PI * PI).cbrt();
    let rho73 = rho * rho * rho.cbrt();
    let phi2 = phi * phi;
    let phi3 = phi2 * phi;
    let t2 = gamma_tot / (phi2 * rho73).scale(c_t);

    let tau_w = gamma_tot / rho.scale(8.0);
    let tau_unif = pow_53(rho).scale(0.3 * c_k) * ds;
    let alpha_bar = (tau_tot - tau_w) / (tau_unif + tau_w.scale(R2SCAN_ETA));

    // ec0(rs, zeta, s2)
    let one_m_ginf = -((s2.scale(4.0 * CHI_INF)).ln_1p().scale(-0.25)).exp_m1();
    let h0 = ((eclda0.scale(-1.0 / B1C)).exp_m1() * one_m_ginf)
        .ln_1p()
        .scale(B1C);
    let ec0 = (eclda0 + h0) * gc;

    // ec1(rs, zeta, s2, t2)
    let beta_rs = (rs.scale(0.1).add_const(1.0) / rs.scale(0.1778).add_const(1.0))
        .scale(0.06672455060314922);
    let g_phi3 = phi3.scale(GAMMA_PBE);
    let pbe_e = (-elsda1 / g_phi3).exp_m1();

    let mut dfc_at_1 = 0.0;
    let mut k = 1usize;
    while k < 8 {
        dfc_at_1 += (k as f64) * R2SCAN_FC_POLY[k];
        k += 1;
    }

    let y = (beta_rs * t2) / (g_phi3 * pbe_e);
    let dp2_4 = R2SCAN_DP2.powi(4);
    let dy_pref = (rs * (d_elsda0_drs - d_elsda1_drs)).scale(20.0)
        - (elsda0 - elsda1).scale(45.0 * R2SCAN_ETA);
    let dy = (dy_pref * s2 * (s2 * s2).scale(-1.0 / dp2_4).exp())
        / (ds * g_phi3 * pbe_e).scale(27.0)
        * T::constant(dfc_at_1);

    let arg_raw = (y - dy).scale(4.0);
    let arg_safe = if arg_raw.val() < -0.999999 {
        T::constant(-0.999999)
    } else {
        arg_raw
    };
    let one_m_g = -(arg_safe.ln_1p().scale(-0.25)).exp_m1();
    let fh = g_phi3 * (pbe_e * one_m_g).ln_1p();
    let ec1 = elsda1 + fh;

    let fc = r2scan_f_alpha(alpha_bar, &R2SCAN_FC_POLY, R2SCAN_C2C, R2SCAN_DC);
    let ec = ec1 + fc * (ec0 - ec1);
    rho * ec
}

// ============================================================================
// 5. TPSS & TPSSh (Tao, Perdew, Staroverov, Scuseria 2003)
// ============================================================================

#[inline]
fn tpss_x_one_spin_ad<T: AdScalar>(rho_s: T, gamma_ss: T, tau_s: T) -> T {
    if rho_s.val() < RHO_CUTOFF {
        return T::constant(0.0);
    }
    const B: f64 = 0.40;
    const C: f64 = 1.59096;
    const E: f64 = 1.537;
    const KAPPA: f64 = 0.804;
    const MU_TPSS: f64 = 0.21951;
    const MU_GE: f64 = 10.0 / 81.0;

    let n = rho_s.scale(2.0);
    let gam_n = gamma_ss.scale(4.0);
    let tau_n = tau_s.scale(2.0);

    let cx_u = -0.75 * (3.0 / PI).powf(1.0 / 3.0);
    let ex_lda = pow_43(n).scale(cx_u);

    let c_k = (3.0 * PI * PI).powf(2.0 / 3.0);
    let denom_p = pow_83(n).scale(4.0 * c_k);
    let p = gam_n / denom_p;

    let tau_w = gam_n / n.scale(8.0);
    let tau_unif = pow_53(n).scale(0.3 * c_k);
    let t_spin = tau_s / pow_53(rho_s); // LibXC spin reduced tau_s / rho_s^(5/3), matching X2S = 1/(2*(6*pi^2)^(1/3))

    // z = tau_w / tau_n, alpha = (tau_n - tau_w) / tau_unif
    let (z, alpha, zproot) = if tau_n.val() > TAU_CUTOFF {
        let z_val = tau_w / tau_n;
        let a_val = (tau_n - tau_w) / tau_unif;
        // See LibXC tpss_x.mpl eq. (10): p * sqrt(0.5 * (9 / (1600 * X2S^4 * t_spin^2) + 1))
        let x2s = x2s_spin();
        let x2s4 = x2s.powi(4);
        let coeff = 9.0 / (1600.0 * x2s4);
        let root_factor = ((t_spin * t_spin).recip().scale(coeff).add_const(1.0)).scale(0.5).sqrt();
        (z_val, a_val, p * root_factor)
    } else {
        (T::constant(1.0), T::constant(0.0), p * ((p * p).scale(0.5).add_const(0.5 * (9.0 / 25.0)) / (p * p).add_const(1e-30)).sqrt())
    };

    let qb_sat = if alpha.val() <= 1.0 {
        let am1 = alpha.add_const(-1.0);
        am1 / ((alpha * am1).scale(B).add_const(1.0)).sqrt()
    } else {
        let w = alpha.recip();
        let one_m_w = (-w).add_const(1.0);
        one_m_w / (w * w + one_m_w.scale(B)).sqrt()
    };
    let qb = qb_sat.scale(9.0 / 20.0) + p.scale(2.0 / 3.0);

    let z2 = z * z;
    let one_p_z2 = z2.add_const(1.0);
    let sqrt_e = E.sqrt();

    let num = (T::constant(MU_GE) + (z2 / (one_p_z2 * one_p_z2)).scale(C)) * p
        + (qb * qb).scale(146.0 / 2025.0)
        - (qb * zproot).scale(73.0 / 405.0)
        + (p * p).scale(MU_GE * MU_GE / KAPPA)
        + z2.scale(2.0 * sqrt_e * MU_GE * (9.0 / 25.0))
        + (p * p * p).scale(E * MU_TPSS);

    let den_x = p.scale(sqrt_e).add_const(1.0);
    let x = num / (den_x * den_x);
    let fx = (x / x.add_const(KAPPA)).scale(KAPPA).add_const(1.0);
    (ex_lda * fx).scale(0.5)
}

#[inline]
fn tpss_c_ad<T: AdScalar>(ra: T, rb: T, gaa: T, gab: T, gbb: T, ta: T, tb: T, is_cs: bool) -> T {
    let rho = ra + rb;
    if rho.val() < RHO_CUTOFF {
        return T::constant(0.0);
    }
    const D_TPSS: f64 = 2.8;
    const C0_C: [f64; 4] = [0.53, 0.87, 0.50, 2.26];

    let gamma_tot = if is_cs {
        gaa.scale(4.0)
    } else {
        gaa + gab.scale(2.0) + gbb
    };
    let tau_tot = ta + tb;
    let tau_w = gamma_tot / rho.scale(8.0);
    let aux = if tau_tot.val() <= TAU_CUTOFF {
        T::constant(1.0)
    } else {
        let ratio = tau_w / tau_tot;
        if ratio.val() >= 1.0 {
            T::constant(1.0)
        } else {
            ratio
        }
    };
    let aux2 = aux * aux;
    let aux3 = aux2 * aux;

    if is_cs {
        let eps_tot = pbe_c_closed_shell_ad(ra, gaa) / rho;
        let eps_a = pbe_c_spin_ad(ra, T::constant(0.0), gaa, T::constant(0.0), T::constant(0.0)) / ra;
        let m_a = if eps_a.val() >= eps_tot.val() { eps_a } else { eps_tot };
        let c0 = C0_C[0];
        let rev_pkzb = eps_tot * aux2.scale(c0).add_const(1.0) - m_a * aux2.scale(1.0 + c0);
        let ec = rev_pkzb * ((rev_pkzb * aux3).scale(D_TPSS).add_const(1.0));
        return rho * ec;
    }

    let eps_tot = pbe_c_spin_ad(ra, rb, gaa, gab, gbb) / rho;
    let m0 = if ra.val() >= RHO_CUTOFF {
        let ea = pbe_c_spin_ad(ra, T::constant(0.0), gaa, T::constant(0.0), T::constant(0.0)) / ra;
        if ea.val() >= eps_tot.val() { ea } else { eps_tot }
    } else {
        eps_tot
    };
    let m1 = if rb.val() >= RHO_CUTOFF {
        let eb = pbe_c_spin_ad(T::constant(0.0), rb, T::constant(0.0), T::constant(0.0), gbb) / rb;
        if eb.val() >= eps_tot.val() { eb } else { eps_tot }
    } else {
        eps_tot
    };

    let zeta = (ra - rb) / rho;
    let z2 = zeta * zeta;
    let c0_num = ((z2.scale(C0_C[3]).add_const(C0_C[2])) * z2 + T::constant(C0_C[1])) * z2
        + T::constant(C0_C[0]);

    // xi^2 = (rb^2 * gaa - 2*ra*rb*gab + ra^2 * gbb) / ((3*pi^2)^(2/3) * rho^(14/3))
    let c_xi = (3.0 * PI * PI).powf(2.0 / 3.0);
    let grad_z2_num = rb * rb * gaa - (ra * rb * gab).scale(2.0) + ra * ra * gbb;
    let rho14_3 = pow_83(rho) * rho * rho;
    let xi2 = grad_z2_num / rho14_3.scale(c_xi);

    let zp = zeta.add_const(1.0);
    let zm = (-zeta).add_const(1.0);
    let c_z = if zp.val() <= 1e-15 || zm.val() <= 1e-15 {
        T::constant(C0_C[0] + C0_C[1] + C0_C[2] + C0_C[3])
    } else {
        let zp_m43 = pow_43(zp).recip();
        let zm_m43 = pow_43(zm).recip();
        let den = (xi2 * (zp_m43 + zm_m43).scale(0.5)).add_const(1.0);
        let den2 = den * den;
        c0_num / (den2 * den2)
    };

    let sum_spin = (ra * m0 + rb * m1) / rho;
    let rev_pkzb = eps_tot * (T::constant(1.0) + c_z * aux2) - sum_spin * (c_z.add_const(1.0)) * aux2;
    let ec = rev_pkzb * (T::constant(1.0) + rev_pkzb * aux3.scale(D_TPSS));
    rho * ec
}

// ============================================================================
// 6. M06-2X (Zhao & Truhlar, Theor. Chem. Acc. 2008, 120, 215–241)
// ============================================================================

const M062X_A: [f64; 12] = [
    4.600000e-01,
    -2.206052e-01,
    -9.431788e-02,
    2.164494e+00,
    -2.556466e+00,
    -1.422133e+01,
    1.555044e+01,
    3.598078e+01,
    -2.722754e+01,
    -3.924093e+01,
    1.522808e+01,
    1.522227e+01,
];

const M062X_DSS: [f64; 6] = [
    6.902145e-01,
    9.847204e-02,
    2.214797e-01,
    -1.968264e-03,
    -6.775479e-03,
    0.0,
];

const M062X_DAB: [f64; 6] = [
    1.166404e-01,
    -9.120847e-02,
    -6.726189e-02,
    6.720580e-05,
    8.448011e-04,
    0.0,
];

const M062X_SSS: [f64; 5] = [
    3.097855e-01,
    -5.528642e+00,
    1.347420e+01,
    -3.213623e+01,
    2.846742e+01,
];

const M062X_SOPP: [f64; 5] = [
    8.833596e-01,
    3.357972e+01,
    -7.043548e+01,
    4.978271e+01,
    -1.852891e+01,
];

/// Two-ended evaluation of $\sum_{i=0}^{11} a_i w^i$ with $w = (K_F - t)/(K_F + t)$
/// switching to $v = 1 + w = 2 K_F / (K_F + t)$ for $v < 0.2$ (density tail stability).
#[inline]
fn m06_series_w<T: AdScalar>(a: &[f64; 12], tau_ueg: T, tau_s: T) -> T {
    let denom = tau_ueg + tau_s;
    let one_plus_w = (tau_ueg / denom).scale(2.0);
    if one_plus_w.val() < 0.2 {
        // Precomputed binomial transform of M062X_A in v = 1 + w:
        // b_k = sum_{i=k}^{11} a_i * C(i, k) * (-1)^{i - k}
        let mut res = T::constant(0.0);
        let mut v_pow = T::constant(1.0);
        let mut k = 0usize;
        while k < 12 {
            let mut bk = 0.0f64;
            let mut c_ik = 1.0f64; // C(k, k)
            let mut i = k;
            while i < 12 {
                let sign = if (i - k).is_multiple_of(2) { 1.0 } else { -1.0 };
                bk += a[i] * c_ik * sign;
                i += 1;
                c_ik *= (i as f64) / ((i - k) as f64);
            }
            res = res + v_pow.scale(bk);
            v_pow = v_pow * one_plus_w;
            k += 1;
        }
        res
    } else {
        let w = (tau_ueg - tau_s) / denom;
        let mut p = T::constant(a[11]);
        let mut i = 11usize;
        while i > 0 {
            i -= 1;
            p = p * w + T::constant(a[i]);
        }
        p
    }
}

#[inline]
fn m062x_x_one_spin_ad<T: AdScalar>(rho_s: T, gamma_ss: T, tau_s: T) -> T {
    if rho_s.val() < RHO_CUTOFF {
        return T::constant(0.0);
    }
    let f_pbe = pbe_x_one_spin_ad(rho_s, gamma_ss);
    let tau_ueg = pow_53(rho_s).scale(k_factor_c());
    let f_w = m06_series_w(&M062X_A, tau_ueg, tau_s);
    f_pbe * f_w
}

#[inline]
fn gvt4_ad<T: AdScalar>(alpha: f64, d: &[f64; 6], x2: T, z: T) -> T {
    let gam = (x2 + z).scale(alpha).add_const(1.0);
    let inv = gam.recip();
    let inv2 = inv * inv;
    let inv3 = inv2 * inv;
    inv.scale(d[0])
        + (x2.scale(d[1]) + z.scale(d[2])) * inv2
        + ((x2 * x2).scale(d[3]) + (x2 * z).scale(d[4]) + (z * z).scale(d[5])) * inv3
}

#[inline]
fn poly4_u_ad<T: AdScalar>(c: &[f64; 5], u: T) -> T {
    let p = u.scale(c[4]).add_const(c[3]);
    let p = p * u + T::constant(c[2]);
    let p = p * u + T::constant(c[1]);
    p * u + T::constant(c[0])
}

#[inline]
fn m062x_c_ss_ad<T: AdScalar>(rho_s: T, gamma_ss: T, tau_s: T) -> (T, T, T, T) {
    if rho_s.val() < RHO_CUTOFF {
        return (
            T::constant(0.0),
            T::constant(0.0),
            T::constant(0.0),
            T::constant(0.0),
        );
    }
    const GCC: f64 = 0.00515088;
    const CSS: f64 = 0.06;
    let cf = 2.0 * k_factor_c();

    let e_ueg = pw92_lsda_c_polarized_one_spin_ad(rho_s);
    let r53 = pow_53(rho_s);
    let r83 = r53 * rho_s;
    let chi = gamma_ss / r83;
    let z_vs = (tau_s.scale(2.0) / r53).add_const(-cf);

    let d_factor = if tau_s.val() > TAU_CUTOFF {
        let tau_w = gamma_ss / rho_s.scale(8.0);
        (-tau_w / tau_s).add_const(1.0)
    } else {
        T::constant(0.0)
    };

    let gc_vs = gvt4_ad(GCC, &M062X_DSS, chi, z_vs);
    let u_ss = (chi.scale(CSS)) / (chi.scale(CSS).add_const(1.0));
    let w_ss = poly4_u_ad(&M062X_SSS, u_ss);

    let f_ss = d_factor * e_ueg * (gc_vs + w_ss);
    (f_ss, e_ueg, chi, z_vs)
}

#[inline]
fn m062x_c_ad<T: AdScalar>(ra: T, rb: T, gaa: T, gbb: T, ta: T, tb: T, is_cs: bool) -> T {
    let rho = ra + rb;
    if rho.val() < RHO_CUTOFF {
        return T::constant(0.0);
    }
    const GAB: f64 = 0.00304966;
    const COPP: f64 = 0.0031;

    if is_cs {
        let (f_ss, e_ueg_a, chi_a, z_a) = m062x_c_ss_ad(ra, gaa, ta);
        let rs = (rho.scale(4.0 * PI / 3.0).recip()).cbrt();
        let e_tot = rho * pw92_g_ad(rs, &PW92_G0);
        let e_perp = e_tot - e_ueg_a.scale(2.0);
        let xab = chi_a.scale(2.0);
        let zab = z_a.scale(2.0);
        let g_ab = gvt4_ad(GAB, &M062X_DAB, xab, zab);
        let u_opp = xab.scale(COPP) / xab.scale(COPP).add_const(1.0);
        let w_opp = poly4_u_ad(&M062X_SOPP, u_opp);
        return f_ss.scale(2.0) + e_perp * (g_ab + w_opp);
    }

    let (fa_ss, e_ueg_a, chi_a, z_a) = m062x_c_ss_ad(ra, gaa, ta);
    let (fb_ss, e_ueg_b, chi_b, z_b) = m062x_c_ss_ad(rb, gbb, tb);

    if ra.val() < RHO_CUTOFF || rb.val() < RHO_CUTOFF {
        return fa_ss + fb_ss;
    }

    let e_tot = pw92_lsda_c_spin_ad(ra, rb);
    let e_perp = e_tot - e_ueg_a - e_ueg_b;
    let xab = chi_a + chi_b;
    let zab = z_a + z_b;
    let g_ab = gvt4_ad(GAB, &M062X_DAB, xab, zab);
    let u_opp = xab.scale(COPP) / xab.scale(COPP).add_const(1.0);
    let w_opp = poly4_u_ad(&M062X_SOPP, u_opp);
    fa_ss + fb_ss + e_perp * (g_ab + w_opp)
}

// ============================================================================
// 7. Generic Closed-Shell & Spin-Polarized Dispatchers
// ============================================================================

#[inline]
pub(crate) fn eval_mgga_closed_shell_ad<T: AdScalar>(
    func: XcFunctional,
    rs: T,
    gs: T,
    ts: T,
) -> T {
    match func {
        XcFunctional::R2scan => {
            r2scan_x_one_spin_ad(rs, gs, ts).scale(2.0)
                + r2scan_c_ad(rs, rs, gs, gs, gs, ts, ts, true)
        }
        XcFunctional::M062x => {
            m062x_x_one_spin_ad(rs, gs, ts).scale(2.0)
                + m062x_c_ad(rs, rs, gs, gs, ts, ts, true)
        }
        XcFunctional::Tpss => {
            tpss_x_one_spin_ad(rs, gs, ts).scale(2.0) + tpss_c_ad(rs, rs, gs, gs, gs, ts, ts, true)
        }
        XcFunctional::Tpssh => {
            tpss_x_one_spin_ad(rs, gs, ts).scale(1.80) + tpss_c_ad(rs, rs, gs, gs, gs, ts, ts, true)
        }
        _ => crate::xc_ad::eval_xc_closed_shell_ad(func, rs, gs),
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_mgga_spin_ad<T: AdScalar>(
    func: XcFunctional,
    ra: T,
    rb: T,
    gaa: T,
    gab: T,
    gbb: T,
    ta: T,
    tb: T,
) -> T {
    match func {
        XcFunctional::R2scan => {
            r2scan_x_one_spin_ad(ra, gaa, ta)
                + r2scan_x_one_spin_ad(rb, gbb, tb)
                + r2scan_c_ad(ra, rb, gaa, gab, gbb, ta, tb, false)
        }
        XcFunctional::M062x => {
            m062x_x_one_spin_ad(ra, gaa, ta)
                + m062x_x_one_spin_ad(rb, gbb, tb)
                + m062x_c_ad(ra, rb, gaa, gbb, ta, tb, false)
        }
        XcFunctional::Tpss => {
            tpss_x_one_spin_ad(ra, gaa, ta)
                + tpss_x_one_spin_ad(rb, gbb, tb)
                + tpss_c_ad(ra, rb, gaa, gab, gbb, ta, tb, false)
        }
        XcFunctional::Tpssh => {
            (tpss_x_one_spin_ad(ra, gaa, ta) + tpss_x_one_spin_ad(rb, gbb, tb)).scale(0.90)
                + tpss_c_ad(ra, rb, gaa, gab, gbb, ta, tb, false)
        }
        _ => T::constant(0.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xc::eval_xc_spin_mgga;
    use crate::xc_ad::{eval_xc_spin_mgga_hd3, HyperDual3};

    const MGGA_FUNCS: [XcFunctional; 4] = [
        XcFunctional::R2scan,
        XcFunctional::M062x,
        XcFunctional::Tpss,
        XcFunctional::Tpssh,
    ];

    fn fd4(f: impl Fn(f64) -> f64, h: f64) -> f64 {
        (8.0 * (f(h) - f(-h)) - (f(2.0 * h) - f(-2.0 * h))) / (12.0 * h)
    }

    #[test]
    fn test_mgga_ad_rks_derivs3_and_hd3_vs_4pt_fd() {
        // Test valence, diffuse, high-density core, and alpha>2.5 kinetic-rich regions
        // ensuring tau > tau_w = gamma / (8*rho) at every point.
        let points = [
            (0.50, 0.36, 0.85),   // tau_w = 0.09
            (0.12, 0.04, 0.22),   // tau_w = 0.0417
            (2.80, 9.50, 12.0),   // tau_w = 0.424
            (0.015, 0.002, 0.08), // outer tail (alpha > 2.5 for r2SCAN, 1+w < 0.2 for M06-2X)
        ];

        for func in MGGA_FUNCS {
            for &(rho, gamma, tau) in &points {
                let ad = eval_xc_rks_mgga_derivs3(func, rho, gamma, tau);
                let ref_xc = eval_xc_spin_mgga(
                    func,
                    0.5 * rho,
                    0.5 * rho,
                    0.25 * gamma,
                    0.25 * gamma,
                    0.25 * gamma,
                    0.5 * tau,
                    0.5 * tau,
                );
                let ref_vg = 0.25 * (2.0 * ref_xc.v_gamma_aa + ref_xc.v_gamma_ab);
                assert!((ad.f_xc - ref_xc.f_xc).abs() < 1e-13 * (1.0 + ref_xc.f_xc.abs()));
                assert!((ad.v_rho - ref_xc.v_rho_a).abs() < 1e-12 * (1.0 + ref_xc.v_rho_a.abs()));
                assert!((ad.v_gamma - ref_vg).abs() < 1e-12 * (1.0 + ref_vg.abs()));
                assert!((ad.v_tau - ref_xc.v_tau_a).abs() < 1e-12 * (1.0 + ref_xc.v_tau_a.abs()));

                // Cross-check Jet3D3 against HyperDual3 on all 10 3rd partials
                let r_hd = |d1: f64, d2: f64, d3: f64| HyperDual3::new(0.5 * rho, 0.5 * d1, 0.5 * d2, 0.5 * d3);
                let g_hd = |d1: f64, d2: f64, d3: f64| HyperDual3::new(0.25 * gamma, 0.25 * d1, 0.25 * d2, 0.25 * d3);
                let t_hd = |d1: f64, d2: f64, d3: f64| HyperDual3::new(0.5 * tau, 0.5 * d1, 0.5 * d2, 0.5 * d3);
                let hd = |r: [f64; 3], g: [f64; 3], t: [f64; 3]| {
                    eval_xc_spin_mgga_hd3(
                        func,
                        r_hd(r[0], r[1], r[2]),
                        r_hd(r[0], r[1], r[2]),
                        g_hd(g[0], g[1], g[2]),
                        g_hd(g[0], g[1], g[2]),
                        g_hd(g[0], g[1], g[2]),
                        t_hd(t[0], t[1], t[2]),
                        t_hd(t[0], t[1], t[2]),
                    )
                    .v123
                };
                let hd_checks = [
                    ("g_rrr", ad.g_rrr, hd([1., 1., 1.], [0., 0., 0.], [0., 0., 0.])),
                    ("g_rrg", ad.g_rrg, hd([1., 1., 0.], [0., 0., 1.], [0., 0., 0.])),
                    ("g_rrt", ad.g_rrt, hd([1., 1., 0.], [0., 0., 0.], [0., 0., 1.])),
                    ("g_rgg", ad.g_rgg, hd([1., 0., 0.], [0., 1., 1.], [0., 0., 0.])),
                    ("g_rgt", ad.g_rgt, hd([1., 0., 0.], [0., 1., 0.], [0., 0., 1.])),
                    ("g_rtt", ad.g_rtt, hd([1., 0., 0.], [0., 0., 0.], [0., 1., 1.])),
                    ("g_ggg", ad.g_ggg, hd([0., 0., 0.], [1., 1., 1.], [0., 0., 0.])),
                    ("g_ggt", ad.g_ggt, hd([0., 0., 0.], [1., 1., 0.], [0., 0., 1.])),
                    ("g_gtt", ad.g_gtt, hd([0., 0., 0.], [1., 0., 0.], [0., 1., 1.])),
                    ("g_ttt", ad.g_ttt, hd([0., 0., 0.], [0., 0., 0.], [1., 1., 1.])),
                ];
                for (name, got, exp) in hd_checks {
                    assert!(
                        (got - exp).abs() < 1e-12 * (1.0 + exp.abs()),
                        "{func:?} {name}: jet3={got} hd3={exp}"
                    );
                }

                // 4-point central FD check (< 1e-10)
                let hr = 3e-4 * rho;
                let hg = 4e-4 * gamma;
                let ht = 3e-4 * tau;
                let hr3_rrr = 2.5e-4 * rho;
                let hr3 = 1.5e-4 * rho;
                let hr3_t = 3.0e-4 * rho;
                let hg3 = 6.0e-4 * gamma;
                let ht3 = 5.0e-4 * tau;

                let checks = [
                    ("v_rho", ad.v_rho, fd4(|d| eval_xc_rks_mgga_derivs3(func, rho + d, gamma, tau).f_xc, hr)),
                    ("v_gamma", ad.v_gamma, fd4(|d| eval_xc_rks_mgga_derivs3(func, rho, gamma + d, tau).f_xc, hg)),
                    ("v_tau", ad.v_tau, fd4(|d| eval_xc_rks_mgga_derivs3(func, rho, gamma, tau + d).f_xc, ht)),
                    ("f_rr", ad.f_rr, fd4(|d| eval_xc_rks_mgga_derivs3(func, rho + d, gamma, tau).v_rho, hr)),
                    ("f_rg", ad.f_rg, fd4(|d| eval_xc_rks_mgga_derivs3(func, rho + d, gamma, tau).v_gamma, hr)),
                    ("f_rt", ad.f_rt, fd4(|d| eval_xc_rks_mgga_derivs3(func, rho + d, gamma, tau).v_tau, hr)),
                    ("f_gg", ad.f_gg, fd4(|d| eval_xc_rks_mgga_derivs3(func, rho, gamma + d, tau).v_gamma, hg)),
                    ("f_gt", ad.f_gt, fd4(|d| eval_xc_rks_mgga_derivs3(func, rho, gamma + d, tau).v_tau, hg)),
                    ("f_tt", ad.f_tt, fd4(|d| eval_xc_rks_mgga_derivs3(func, rho, gamma, tau + d).v_tau, ht)),
                    ("g_rrr", ad.g_rrr, fd4(|d| eval_xc_rks_mgga_derivs3(func, rho + d, gamma, tau).f_rr, hr3_rrr)),
                    ("g_rrg", ad.g_rrg, fd4(|d| eval_xc_rks_mgga_derivs3(func, rho + d, gamma, tau).f_rg, hr3)),
                    ("g_rrt", ad.g_rrt, fd4(|d| eval_xc_rks_mgga_derivs3(func, rho, gamma, tau + d).f_rr, 2.0e-4 * tau)),
                    ("g_rgg", ad.g_rgg, fd4(|d| eval_xc_rks_mgga_derivs3(func, rho + d, gamma, tau).f_gg, hr3)),
                    ("g_rgt", ad.g_rgt, fd4(|d| eval_xc_rks_mgga_derivs3(func, rho + d, gamma, tau).f_gt, hr3_t)),
                    ("g_rtt", ad.g_rtt, fd4(|d| eval_xc_rks_mgga_derivs3(func, rho + d, gamma, tau).f_tt, hr3_t)),
                    ("g_ggg", ad.g_ggg, fd4(|d| eval_xc_rks_mgga_derivs3(func, rho, gamma + d, tau).f_gg, 3.0e-4 * gamma)),
                    ("g_ggt", ad.g_ggt, fd4(|d| eval_xc_rks_mgga_derivs3(func, rho, gamma + d, tau).f_gt, hg3)),
                    ("g_gtt", ad.g_gtt, fd4(|d| eval_xc_rks_mgga_derivs3(func, rho, gamma + d, tau).f_tt, hg3)),
                    ("g_ttt", ad.g_ttt, fd4(|d| eval_xc_rks_mgga_derivs3(func, rho, gamma, tau + d).f_tt, ht3)),
                ];
                for (name, got, expected) in checks {
                    let tol = if name.starts_with("g_") { 1e-9 } else { 1e-10 } * (1.0 + expected.abs());
                    let err = (got - expected).abs();
                    assert!(
                        err < tol,
                        "{func:?} at ({rho},{gamma},{tau}) {name}: ad={got:.15e} fd={expected:.15e} err={err:.3e}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_mgga_ad_uks_derivs2_vs_4pt_fd() {
        let ra = 0.35;
        let rb = 0.18;
        let gaa = 0.14;
        let gab = 0.05;
        let gbb = 0.04;
        let ta = 0.45;
        let tb = 0.25;
        let hs = [
            2e-4 * ra,
            2e-4 * rb,
            2e-4 * gaa,
            2e-4 * 0.1,
            2e-4 * gbb,
            2e-4 * ta,
            2e-4 * tb,
        ];
        let x0 = [ra, rb, gaa, gab, gbb, ta, tb];

        for func in MGGA_FUNCS {
            let ad = eval_xc_uks_mgga_derivs2(func, ra, rb, gaa, gab, gbb, ta, tb);
            let ref0 = eval_xc_spin_mgga(func, ra, rb, gaa, gab, gbb, ta, tb);
            assert!((ad.v_gamma_aa - ref0.v_gamma_aa).abs() < 1e-12 * (1.0 + ref0.v_gamma_aa.abs()));
            assert!((ad.v_gamma_ab - ref0.v_gamma_ab).abs() < 1e-12 * (1.0 + ref0.v_gamma_ab.abs()));
            assert!((ad.v_gamma_bb - ref0.v_gamma_bb).abs() < 1e-12 * (1.0 + ref0.v_gamma_bb.abs()));
            assert!((ad.v_tau_a - ref0.v_tau_a).abs() < 1e-12 * (1.0 + ref0.v_tau_a.abs()));
            assert!((ad.v_tau_b - ref0.v_tau_b).abs() < 1e-12 * (1.0 + ref0.v_tau_b.abs()));

            let eval_v = |x: [f64; 7]| -> [f64; 7] {
                let o = eval_xc_spin_mgga(func, x[0], x[1], x[2], x[3], x[4], x[5], x[6]);
                [
                    o.v_rho_a,
                    o.v_rho_b,
                    o.v_gamma_aa,
                    o.v_gamma_ab,
                    o.v_gamma_bb,
                    o.v_tau_a,
                    o.v_tau_b,
                ]
            };

            // Check 1st derivatives of f_xc via 4-pt FD
            let v0 = eval_v(x0);
            for j in 0..7 {
                let fd1 = fd4(
                    |d| {
                        let mut xp = x0;
                        xp[j] += d;
                        eval_xc_spin_mgga(func, xp[0], xp[1], xp[2], xp[3], xp[4], xp[5], xp[6])
                            .f_xc
                    },
                    hs[j],
                );
                let tol = 1e-10 * (1.0 + fd1.abs());
                assert!(
                    (v0[j] - fd1).abs() < tol,
                    "{func:?} UKS 1st[{j}]: got={} fd={fd1}",
                    v0[j]
                );
            }

            // Check all 28 upper-triangular 2nd derivatives via 4-pt FD
            for i in 0..7 {
                for j in i..7 {
                    let fd2 = fd4(
                        |d| {
                            let mut xp = x0;
                            xp[j] += d;
                            eval_v(xp)[i]
                        },
                        hs[j],
                    );
                    let got = ad.hess(i, j);
                    let tol = 1e-10 * (1.0 + fd2.abs());
                    assert!(
                        (got - fd2).abs() < tol,
                        "{func:?} UKS H[{i},{j}]: ad={got:.14e} fd={fd2:.14e} err={:.3e}",
                        (got - fd2).abs()
                    );
                }
            }

            // Edge cases must stay finite
            for &(a, b, aa, ab, bb, t1, t2) in &[
                (0.4, 0.0, 0.1, 0.0, 0.0, 0.3, 0.0),
                (0.0, 0.4, 0.0, 0.0, 0.1, 0.0, 0.3),
                (0.4, 1e-14, 0.1, 0.0, 0.0, 0.3, 1e-14),
                (0.3, 0.2, 0.0, 0.0, 0.0, 0.2, 0.15),
            ] {
                let edge = eval_xc_uks_mgga_derivs2(func, a, b, aa, ab, bb, t1, t2);
                assert!(edge.v_gamma_aa.is_finite() && edge.v_gamma_ab.is_finite() && edge.v_gamma_bb.is_finite());
                assert!(edge.v_tau_a.is_finite() && edge.v_tau_b.is_finite());
                assert!(edge.h.iter().all(|v| v.is_finite()), "{func:?} non-finite edge Hessian");
            }
        }
    }
}
