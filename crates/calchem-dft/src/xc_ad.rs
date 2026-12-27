//! Stack-allocated 3rd-order forward-mode automatic differentiation (`HyperDual3` and `Jet2D3`)
//! for exact 1st ($v_{\text{xc}}$), 2nd ($f_{\text{xc}}$), and 3rd ($g_{\text{xc}}$) functional
//! derivatives of all CalChem XC functionals:
//! `SVWN5`, `BLYP`, `PBE`, `B3LYP`, `B3LYP5`, `PBE0`, `CAM-B3LYP`, `wB97X`, and `wB97X-D`.
//!
//! Zero heap allocation; uses exact unary 3-jet chain rules for `sqrt`, `cbrt`, `ln`, `exp`,
//! `exp_m1`, `atan`, `asinh`, and `erf`, with smooth Taylor expansions near $\gamma = 0$
//! (B88 $s\operatorname{asinh}(s)$) and small/large CAM attenuation parameter $a$.

use std::f64::consts::PI;
use std::ops::{Add, Div, Mul, Neg, Sub};

use crate::xc::XcFunctional;

/// Density threshold below which spin XC energy density and derivatives safely vanish.
pub(crate) const RHO_CUTOFF: f64 = 1e-18;

/// Trait for stack-allocated 3rd-order jet scalars supporting all algebraic and transcendental
/// primitives required by CalChem's LDA, GGA, hybrid, and range-separated XC functionals.
pub trait AdScalar:
    Copy
    + Sized
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    fn constant(v: f64) -> Self;
    fn val(self) -> f64;
    fn scale(self, s: f64) -> Self;
    fn add_const(self, c: f64) -> Self;
    /// Exact unary composition $y = \phi(x)$ given $\phi(x_0), \phi'(x_0), \phi''(x_0), \phi'''(x_0)$.
    fn compose_unary(self, d0: f64, d1: f64, d2: f64, d3: f64) -> Self;

    #[inline(always)]
    fn sq(self) -> Self {
        self * self
    }

    #[inline(always)]
    fn recip(self) -> Self {
        let x = self.val();
        let inv = 1.0 / x;
        let inv2 = inv * inv;
        let inv3 = inv2 * inv;
        let inv4 = inv2 * inv2;
        self.compose_unary(inv, -inv2, 2.0 * inv3, -6.0 * inv4)
    }

    #[inline(always)]
    fn sqrt(self) -> Self {
        let x = self.val();
        let s = x.sqrt();
        let inv_s = 1.0 / s;
        let inv_x = 1.0 / x;
        let d1 = 0.5 * inv_s;
        let d2 = -0.5 * d1 * inv_x;
        let d3 = -1.5 * d2 * inv_x;
        self.compose_unary(s, d1, d2, d3)
    }

    #[inline(always)]
    fn cbrt(self) -> Self {
        let x = self.val();
        let c = x.cbrt();
        let inv_x = 1.0 / x;
        let d1 = (1.0 / 3.0) * c * inv_x;
        let d2 = -(2.0 / 3.0) * d1 * inv_x;
        let d3 = -(5.0 / 3.0) * d2 * inv_x;
        self.compose_unary(c, d1, d2, d3)
    }

    #[inline(always)]
    fn ln(self) -> Self {
        let x = self.val();
        let inv = 1.0 / x;
        let inv2 = inv * inv;
        self.compose_unary(x.ln(), inv, -inv2, 2.0 * inv2 * inv)
    }

    #[inline(always)]
    fn ln_1p(self) -> Self {
        let x = self.val();
        let inv = 1.0 / (1.0 + x);
        let inv2 = inv * inv;
        self.compose_unary(x.ln_1p(), inv, -inv2, 2.0 * inv2 * inv)
    }

    #[inline(always)]
    fn powf_const(self, p: f64) -> Self {
        let x = self.val();
        let d0 = x.powf(p);
        let inv_x = 1.0 / x;
        let d1 = p * d0 * inv_x;
        let d2 = (p - 1.0) * d1 * inv_x;
        let d3 = (p - 2.0) * d2 * inv_x;
        self.compose_unary(d0, d1, d2, d3)
    }

    #[inline(always)]
    fn exp(self) -> Self {
        let e = self.val().exp();
        self.compose_unary(e, e, e, e)
    }

    #[inline(always)]
    fn exp_m1(self) -> Self {
        let x = self.val();
        let e = x.exp();
        self.compose_unary(x.exp_m1(), e, e, e)
    }

    #[inline(always)]
    fn atan(self) -> Self {
        let x = self.val();
        let d = 1.0 / (1.0 + x * x);
        let d2 = d * d;
        self.compose_unary(x.atan(), d, -2.0 * x * d2, 2.0 * (3.0 * x * x - 1.0) * d2 * d)
    }

    #[inline(always)]
    fn asinh(self) -> Self {
        let x = self.val();
        let u = 1.0 + x * x;
        let s = 1.0 / u.sqrt();
        let s3 = s * s * s;
        let s5 = s3 * s * s;
        self.compose_unary(x.asinh(), s, -x * s3, (2.0 * x * x - 1.0) * s5)
    }

    #[inline(always)]
    fn erf(self) -> Self {
        let x = self.val();
        let d0 = calchem_int::erf_approx(x);
        let d1 = (2.0 / PI.sqrt()) * (-x * x).exp();
        let d2 = -2.0 * x * d1;
        let d3 = (4.0 * x * x - 2.0) * d1;
        self.compose_unary(d0, d1, d2, d3)
    }
}

/// Stack-allocated 3-direction hyper-dual number (8 `f64`s, zero heap allocation):
/// $$x = x_0 + x_1\epsilon_1 + x_2\epsilon_2 + x_3\epsilon_3
///       + x_{12}\epsilon_1\epsilon_2 + x_{13}\epsilon_1\epsilon_3 + x_{23}\epsilon_2\epsilon_3
///       + x_{123}\epsilon_1\epsilon_2\epsilon_3$$
/// with $\epsilon_i^2 = 0$, yielding exact 1st, 2nd, and 3rd directional derivatives simultaneously.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct HyperDual3 {
    pub v0: f64,
    pub v1: f64,
    pub v2: f64,
    pub v3: f64,
    pub v12: f64,
    pub v13: f64,
    pub v23: f64,
    pub v123: f64,
}

impl HyperDual3 {
    #[inline(always)]
    pub const fn new(v0: f64, v1: f64, v2: f64, v3: f64) -> Self {
        Self {
            v0,
            v1,
            v2,
            v3,
            v12: 0.0,
            v13: 0.0,
            v23: 0.0,
            v123: 0.0,
        }
    }

    #[inline(always)]
    pub const fn constant_val(v0: f64) -> Self {
        Self::new(v0, 0.0, 0.0, 0.0)
    }
}

impl Add for HyperDual3 {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self {
            v0: self.v0 + rhs.v0,
            v1: self.v1 + rhs.v1,
            v2: self.v2 + rhs.v2,
            v3: self.v3 + rhs.v3,
            v12: self.v12 + rhs.v12,
            v13: self.v13 + rhs.v13,
            v23: self.v23 + rhs.v23,
            v123: self.v123 + rhs.v123,
        }
    }
}

impl Sub for HyperDual3 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self {
            v0: self.v0 - rhs.v0,
            v1: self.v1 - rhs.v1,
            v2: self.v2 - rhs.v2,
            v3: self.v3 - rhs.v3,
            v12: self.v12 - rhs.v12,
            v13: self.v13 - rhs.v13,
            v23: self.v23 - rhs.v23,
            v123: self.v123 - rhs.v123,
        }
    }
}

impl Neg for HyperDual3 {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Self {
            v0: -self.v0,
            v1: -self.v1,
            v2: -self.v2,
            v3: -self.v3,
            v12: -self.v12,
            v13: -self.v13,
            v23: -self.v23,
            v123: -self.v123,
        }
    }
}

impl Mul for HyperDual3 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, b: Self) -> Self {
        let a = self;
        Self {
            v0: a.v0 * b.v0,
            v1: a.v0 * b.v1 + a.v1 * b.v0,
            v2: a.v0 * b.v2 + a.v2 * b.v0,
            v3: a.v0 * b.v3 + a.v3 * b.v0,
            v12: a.v0 * b.v12 + a.v1 * b.v2 + a.v2 * b.v1 + a.v12 * b.v0,
            v13: a.v0 * b.v13 + a.v1 * b.v3 + a.v3 * b.v1 + a.v13 * b.v0,
            v23: a.v0 * b.v23 + a.v2 * b.v3 + a.v3 * b.v2 + a.v23 * b.v0,
            v123: a.v0 * b.v123
                + a.v1 * b.v23
                + a.v2 * b.v13
                + a.v3 * b.v12
                + a.v12 * b.v3
                + a.v13 * b.v2
                + a.v23 * b.v1
                + a.v123 * b.v0,
        }
    }
}

#[allow(clippy::suspicious_arithmetic_impl)]
impl Div for HyperDual3 {
    type Output = Self;
    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        self * rhs.recip()
    }
}

impl AdScalar for HyperDual3 {
    #[inline(always)]
    fn constant(v: f64) -> Self {
        Self::constant_val(v)
    }

    #[inline(always)]
    fn val(self) -> f64 {
        self.v0
    }

    #[inline(always)]
    fn scale(self, s: f64) -> Self {
        Self {
            v0: self.v0 * s,
            v1: self.v1 * s,
            v2: self.v2 * s,
            v3: self.v3 * s,
            v12: self.v12 * s,
            v13: self.v13 * s,
            v23: self.v23 * s,
            v123: self.v123 * s,
        }
    }

    #[inline(always)]
    fn add_const(mut self, c: f64) -> Self {
        self.v0 += c;
        self
    }

    #[inline(always)]
    fn compose_unary(self, d0: f64, d1: f64, d2: f64, d3: f64) -> Self {
        let a = self;
        Self {
            v0: d0,
            v1: d1 * a.v1,
            v2: d1 * a.v2,
            v3: d1 * a.v3,
            v12: d1 * a.v12 + d2 * a.v1 * a.v2,
            v13: d1 * a.v13 + d2 * a.v1 * a.v3,
            v23: d1 * a.v23 + d2 * a.v2 * a.v3,
            v123: d1 * a.v123
                + d2 * (a.v1 * a.v23 + a.v2 * a.v13 + a.v3 * a.v12)
                + d3 * a.v1 * a.v2 * a.v3,
        }
    }
}

/// Stack-allocated bivariate 3-jet (10 `f64`s, zero heap allocation) computing all partial
/// derivatives up to order 3 of $F(x, y)$ in a single forward pass.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Jet2D3 {
    pub f: f64,
    pub fx: f64,
    pub fy: f64,
    pub fxx: f64,
    pub fxy: f64,
    pub fyy: f64,
    pub fxxx: f64,
    pub fxxy: f64,
    pub fxyy: f64,
    pub fyyy: f64,
}

impl Jet2D3 {
    #[inline(always)]
    pub const fn var_x(val: f64) -> Self {
        Self {
            f: val,
            fx: 1.0,
            fy: 0.0,
            fxx: 0.0,
            fxy: 0.0,
            fyy: 0.0,
            fxxx: 0.0,
            fxxy: 0.0,
            fxyy: 0.0,
            fyyy: 0.0,
        }
    }

    #[inline(always)]
    pub const fn var_y(val: f64) -> Self {
        Self {
            f: val,
            fx: 0.0,
            fy: 1.0,
            fxx: 0.0,
            fxy: 0.0,
            fyy: 0.0,
            fxxx: 0.0,
            fxxy: 0.0,
            fxyy: 0.0,
            fyyy: 0.0,
        }
    }

    #[inline(always)]
    pub const fn constant_val(val: f64) -> Self {
        Self {
            f: val,
            fx: 0.0,
            fy: 0.0,
            fxx: 0.0,
            fxy: 0.0,
            fyy: 0.0,
            fxxx: 0.0,
            fxxy: 0.0,
            fxyy: 0.0,
            fyyy: 0.0,
        }
    }
}

impl Add for Jet2D3 {
    type Output = Self;
    #[inline(always)]
    fn add(self, b: Self) -> Self {
        Self {
            f: self.f + b.f,
            fx: self.fx + b.fx,
            fy: self.fy + b.fy,
            fxx: self.fxx + b.fxx,
            fxy: self.fxy + b.fxy,
            fyy: self.fyy + b.fyy,
            fxxx: self.fxxx + b.fxxx,
            fxxy: self.fxxy + b.fxxy,
            fxyy: self.fxyy + b.fxyy,
            fyyy: self.fyyy + b.fyyy,
        }
    }
}

impl Sub for Jet2D3 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, b: Self) -> Self {
        Self {
            f: self.f - b.f,
            fx: self.fx - b.fx,
            fy: self.fy - b.fy,
            fxx: self.fxx - b.fxx,
            fxy: self.fxy - b.fxy,
            fyy: self.fyy - b.fyy,
            fxxx: self.fxxx - b.fxxx,
            fxxy: self.fxxy - b.fxxy,
            fxyy: self.fxyy - b.fxyy,
            fyyy: self.fyyy - b.fyyy,
        }
    }
}

impl Neg for Jet2D3 {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Self {
            f: -self.f,
            fx: -self.fx,
            fy: -self.fy,
            fxx: -self.fxx,
            fxy: -self.fxy,
            fyy: -self.fyy,
            fxxx: -self.fxxx,
            fxxy: -self.fxxy,
            fxyy: -self.fxyy,
            fyyy: -self.fyyy,
        }
    }
}

impl Mul for Jet2D3 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, b: Self) -> Self {
        let a = self;
        Self {
            f: a.f * b.f,
            fx: a.fx * b.f + a.f * b.fx,
            fy: a.fy * b.f + a.f * b.fy,
            fxx: a.fxx * b.f + 2.0 * a.fx * b.fx + a.f * b.fxx,
            fxy: a.fxy * b.f + a.fx * b.fy + a.fy * b.fx + a.f * b.fxy,
            fyy: a.fyy * b.f + 2.0 * a.fy * b.fy + a.f * b.fyy,
            fxxx: a.fxxx * b.f + 3.0 * a.fxx * b.fx + 3.0 * a.fx * b.fxx + a.f * b.fxxx,
            fxxy: a.fxxy * b.f
                + 2.0 * a.fxy * b.fx
                + a.fxx * b.fy
                + 2.0 * a.fx * b.fxy
                + a.fy * b.fxx
                + a.f * b.fxxy,
            fxyy: a.fxyy * b.f
                + 2.0 * a.fxy * b.fy
                + a.fyy * b.fx
                + 2.0 * a.fy * b.fxy
                + a.fx * b.fyy
                + a.f * b.fxyy,
            fyyy: a.fyyy * b.f + 3.0 * a.fyy * b.fy + 3.0 * a.fy * b.fyy + a.f * b.fyyy,
        }
    }
}

#[allow(clippy::suspicious_arithmetic_impl)]
impl Div for Jet2D3 {
    type Output = Self;
    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        self * rhs.recip()
    }
}

impl AdScalar for Jet2D3 {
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
            fx: self.fx * s,
            fy: self.fy * s,
            fxx: self.fxx * s,
            fxy: self.fxy * s,
            fyy: self.fyy * s,
            fxxx: self.fxxx * s,
            fxxy: self.fxxy * s,
            fxyy: self.fxyy * s,
            fyyy: self.fyyy * s,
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
        Self {
            f: d0,
            fx: d1 * a.fx,
            fy: d1 * a.fy,
            fxx: d1 * a.fxx + d2 * a.fx * a.fx,
            fxy: d1 * a.fxy + d2 * a.fx * a.fy,
            fyy: d1 * a.fyy + d2 * a.fy * a.fy,
            fxxx: d1 * a.fxxx + 3.0 * d2 * a.fx * a.fxx + d3 * a.fx * a.fx * a.fx,
            fxxy: d1 * a.fxxy
                + d2 * (2.0 * a.fx * a.fxy + a.fy * a.fxx)
                + d3 * a.fx * a.fx * a.fy,
            fxyy: d1 * a.fxyy
                + d2 * (2.0 * a.fy * a.fxy + a.fx * a.fyy)
                + d3 * a.fx * a.fy * a.fy,
            fyyy: d1 * a.fyyy + 3.0 * d2 * a.fy * a.fyy + d3 * a.fy * a.fy * a.fy,
        }
    }
}

/// Complete closed-shell (spin-symmetric) 0th through 3rd derivatives of the total XC energy
/// density $F(\rho, \gamma) = f_{\text{xc}}(\rho/2, \rho/2, \gamma/4, \gamma/4, \gamma/4)$
/// with respect to total density $\rho = \rho_\alpha + \rho_\beta$ and total gradient square
/// $\gamma = |\nabla\rho|^2$.
#[derive(Debug, Clone, Copy, Default)]
pub struct XcRksDerivs3 {
    pub f_xc: f64,
    pub v_rho: f64,
    pub v_gamma: f64,
    pub f_rr: f64,
    pub f_rg: f64,
    pub f_gg: f64,
    pub g_rrr: f64,
    pub g_rrg: f64,
    pub g_rgg: f64,
    pub g_ggg: f64,
}

/// Evaluates all closed-shell 0th/1st/2nd/3rd partial derivatives of $F(\rho, \gamma)$
/// in a single stack-allocated `Jet2D3` pass.
#[inline]
pub fn eval_xc_rks_derivs3(func: XcFunctional, rho: f64, gamma: f64) -> XcRksDerivs3 {
    if rho < RHO_CUTOFF {
        return XcRksDerivs3::default();
    }
    let r_tot = Jet2D3::var_x(rho);
    let g_tot = Jet2D3::var_y(gamma.max(0.0));
    let rs = r_tot.scale(0.5);
    let gs = g_tot.scale(0.25);
    let j = eval_xc_closed_shell_ad(func, rs, gs);
    XcRksDerivs3 {
        f_xc: j.f,
        v_rho: j.fx,
        v_gamma: j.fy,
        f_rr: j.fxx,
        f_rg: j.fxy,
        f_gg: j.fyy,
        g_rrr: j.fxxx,
        g_rrg: j.fxxy,
        g_rgg: j.fxyy,
        g_ggg: j.fyyy,
    }
}

/// Evaluates spin-polarized $f_{\text{xc}}$ on arbitrary 3-direction [`HyperDual3`] inputs.
#[inline]
pub fn eval_xc_spin_hd3(
    func: XcFunctional,
    ra: HyperDual3,
    rb: HyperDual3,
    gaa: HyperDual3,
    gab: HyperDual3,
    gbb: HyperDual3,
) -> HyperDual3 {
    if ra.val() + rb.val() < RHO_CUTOFF {
        return HyperDual3::default();
    }
    eval_xc_spin_ad(func, ra, rb, gaa, gab, gbb)
}

/// Evaluates spin-polarized meta-GGA $f_{\text{xc}}$ on arbitrary 3-direction [`HyperDual3`] inputs.
#[inline]
pub fn eval_xc_spin_mgga_hd3(
    func: XcFunctional,
    ra: HyperDual3,
    rb: HyperDual3,
    gaa: HyperDual3,
    gab: HyperDual3,
    gbb: HyperDual3,
    ta: HyperDual3,
    tb: HyperDual3,
) -> HyperDual3 {
    if ra.val() + rb.val() < RHO_CUTOFF {
        return HyperDual3::default();
    }
    if func.is_meta_gga() {
        crate::mgga::eval_mgga_spin_ad(func, ra, rb, gaa, gab, gbb, ta, tb)
    } else {
        eval_xc_spin_ad(func, ra, rb, gaa, gab, gbb)
    }
}

/// Stack-allocated 5-variable 2nd-order jet (`f`, 5 first partials, 15 upper-triangular 2nd partials)
/// for exact spin-polarized UKS $f_{\text{xc}}$ evaluation in a single forward pass.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Jet5D2 {
    pub f: f64,
    pub g: [f64; 5],
    pub h: [f64; 15],
}

#[inline(always)]
const fn sym5_idx(i: usize, j: usize) -> usize {
    i * 5 - i * (i + 1) / 2 + j
}

impl Jet5D2 {
    #[inline(always)]
    pub const fn constant_val(f: f64) -> Self {
        Self {
            f,
            g: [0.0; 5],
            h: [0.0; 15],
        }
    }

    #[inline(always)]
    pub const fn var(f: f64, idx: usize) -> Self {
        let mut g = [0.0; 5];
        g[idx] = 1.0;
        Self {
            f,
            g,
            h: [0.0; 15],
        }
    }
}

impl Add for Jet5D2 {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        let mut g = [0.0; 5];
        let mut h = [0.0; 15];
        let mut i = 0;
        while i < 5 {
            g[i] = self.g[i] + rhs.g[i];
            i += 1;
        }
        let mut k = 0;
        while k < 15 {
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

impl Sub for Jet5D2 {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        let mut g = [0.0; 5];
        let mut h = [0.0; 15];
        let mut i = 0;
        while i < 5 {
            g[i] = self.g[i] - rhs.g[i];
            i += 1;
        }
        let mut k = 0;
        while k < 15 {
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

impl Neg for Jet5D2 {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        let mut g = [0.0; 5];
        let mut h = [0.0; 15];
        let mut i = 0;
        while i < 5 {
            g[i] = -self.g[i];
            i += 1;
        }
        let mut k = 0;
        while k < 15 {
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

impl Mul for Jet5D2 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, b: Self) -> Self {
        let a = self;
        let mut g = [0.0; 5];
        let mut h = [0.0; 15];
        let mut i = 0;
        while i < 5 {
            g[i] = a.f * b.g[i] + a.g[i] * b.f;
            i += 1;
        }
        let mut k = 0;
        let mut r = 0;
        while r < 5 {
            let mut c = r;
            while c < 5 {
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
impl Div for Jet5D2 {
    type Output = Self;
    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        self * rhs.recip()
    }
}

impl AdScalar for Jet5D2 {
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
        let mut g = [0.0; 5];
        let mut h = [0.0; 15];
        let mut i = 0;
        while i < 5 {
            g[i] = self.g[i] * s;
            i += 1;
        }
        let mut k = 0;
        while k < 15 {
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
        let mut g = [0.0; 5];
        let mut h = [0.0; 15];
        let mut i = 0;
        while i < 5 {
            g[i] = d1 * a.g[i];
            i += 1;
        }
        let mut k = 0;
        let mut r = 0;
        while r < 5 {
            let mut c = r;
            while c < 5 {
                h[k] = d1 * a.h[k] + d2 * a.g[r] * a.g[c];
                k += 1;
                c += 1;
            }
            r += 1;
        }
        Self { f: d0, g, h }
    }
}

/// Spin-polarized 1st and 2nd functional derivatives of $F(\rho_\alpha, \rho_\beta, \gamma_{\alpha\alpha}, \gamma_{\alpha\beta}, \gamma_{\beta\beta})$
/// for open-shell UHF/UKS TD-DFT adiabatic $f_{\text{xc}}$ contraction.
#[derive(Debug, Clone, Copy, Default)]
pub struct XcUksDerivs2 {
    pub v_gamma_aa: f64,
    pub v_gamma_ab: f64,
    pub v_gamma_bb: f64,
    /// Upper-triangular packed 5x5 Hessian over `(ra, rb, gaa, gab, gbb)` (15 entries).
    pub h: [f64; 15],
}

impl XcUksDerivs2 {
    /// Returns the symmetric Hessian entry $H_{ij}$ for $i, j \in \{0..5\}$.
    #[inline(always)]
    pub fn hess(&self, i: usize, j: usize) -> f64 {
        if i <= j {
            self.h[sym5_idx(i, j)]
        } else {
            self.h[sym5_idx(j, i)]
        }
    }
}

/// Density threshold for spin-polarized $f_{\text{xc}}$ channels (prevents divergent vacuum tails).
const UKS_FXC_RHO_CUTOFF: f64 = 1e-12;

/// Evaluates exact spin-polarized 1st ($\partial F/\partial\gamma$) and 2nd ($\partial^2 F/\partial x_p\partial x_q$)
/// derivatives for unrestricted TD-DFT $f_{\text{xc}}$ in a single stack-allocated `Jet5D2` pass.
#[inline]
pub fn eval_xc_uks_derivs2(
    func: XcFunctional,
    ra: f64,
    rb: f64,
    gaa: f64,
    gab: f64,
    gbb: f64,
) -> XcUksDerivs2 {
    let ra_pos = ra.max(0.0);
    let rb_pos = rb.max(0.0);
    let rho = ra_pos + rb_pos;
    if rho < UKS_FXC_RHO_CUTOFF {
        return XcUksDerivs2::default();
    }
    let is_gga = func.is_gga();
    let gaa_c = if is_gga { gaa.max(0.0) } else { 0.0 };
    let gbb_c = if is_gga { gbb.max(0.0) } else { 0.0 };
    let gab_c = if is_gga { gab } else { 0.0 };

    // Guard extreme spin-polarization limits (|zeta| -> 1 or minority spin below cutoff)
    // where PBE (1 - |zeta|)^{-4/3} or single-spin rho^{-2/3} 2nd derivatives would otherwise diverge.
    let one_m_abs_zeta = 2.0 * ra_pos.min(rb_pos) / rho;
    let active_a = ra_pos >= UKS_FXC_RHO_CUTOFF && (ra_pos >= rb_pos || one_m_abs_zeta >= 1e-7);
    let active_b = rb_pos >= UKS_FXC_RHO_CUTOFF && (rb_pos >= ra_pos || one_m_abs_zeta >= 1e-7);
    if !active_a && !active_b {
        return XcUksDerivs2::default();
    }

    let j_ra = if active_a {
        Jet5D2::var(ra_pos, 0)
    } else {
        Jet5D2::constant_val(0.0)
    };
    let j_rb = if active_b {
        Jet5D2::var(rb_pos, 1)
    } else {
        Jet5D2::constant_val(0.0)
    };
    let j_gaa = if is_gga && active_a {
        Jet5D2::var(gaa_c, 2)
    } else {
        Jet5D2::constant_val(0.0)
    };
    let j_gab = if is_gga && active_a && active_b {
        Jet5D2::var(gab_c, 3)
    } else {
        Jet5D2::constant_val(0.0)
    };
    let j_gbb = if is_gga && active_b {
        Jet5D2::var(gbb_c, 4)
    } else {
        Jet5D2::constant_val(0.0)
    };

    let res = eval_xc_spin_ad(func, j_ra, j_rb, j_gaa, j_gab, j_gbb);
    let mut h = res.h;
    for v in &mut h {
        if !v.is_finite() {
            *v = 0.0;
        }
    }
    XcUksDerivs2 {
        v_gamma_aa: if res.g[2].is_finite() { res.g[2] } else { 0.0 },
        v_gamma_ab: if res.g[3].is_finite() { res.g[3] } else { 0.0 },
        v_gamma_bb: if res.g[4].is_finite() { res.g[4] } else { 0.0 },
        h,
    }
}

// ============================================================================
// Generic AD XC Functional Building Blocks
// ============================================================================

#[inline]
fn slater_x_one_spin_ad<T: AdScalar>(rho_s: T) -> T {
    if rho_s.val() < RHO_CUTOFF {
        return T::constant(0.0);
    }
    let cx = 0.75 * (6.0 / PI).powf(1.0 / 3.0);
    let r13 = rho_s.cbrt();
    (rho_s * r13).scale(-cx)
}

#[derive(Clone, Copy)]
struct VwnChannel {
    a: f64,
    x0: f64,
    b: f64,
    c: f64,
}

#[derive(Clone, Copy)]
struct VwnParams {
    para: VwnChannel,
    ferro: VwnChannel,
    stiff: VwnChannel,
}

const VWN5_PARAMS: VwnParams = VwnParams {
    para: VwnChannel {
        a: 0.0310907,
        x0: -0.10498,
        b: 3.72744,
        c: 12.9352,
    },
    ferro: VwnChannel {
        a: 0.01554535,
        x0: -0.32500,
        b: 7.06042,
        c: 18.0578,
    },
    stiff: VwnChannel {
        a: -0.016886863940389905,
        x0: -0.00475840,
        b: 1.13107,
        c: 13.0045,
    },
};

const VWN_RPA_PARAMS: VwnParams = VwnParams {
    para: VwnChannel {
        a: 0.0310907,
        x0: -0.409286,
        b: 13.0720,
        c: 42.7198,
    },
    ferro: VwnChannel {
        a: 0.01554535,
        x0: -0.743294,
        b: 20.1231,
        c: 101.578,
    },
    stiff: VwnChannel {
        a: -0.016886863940389905,
        x0: -0.228344,
        b: 1.06835,
        c: 11.4813,
    },
};

#[inline]
fn vwn_channel_ad<T: AdScalar>(x: T, ch: &VwnChannel) -> T {
    let x2 = x * x;
    let xx = x2 + x.scale(ch.b).add_const(ch.c);
    let xx0 = ch.x0 * ch.x0 + ch.b * ch.x0 + ch.c;
    let q = (4.0 * ch.c - ch.b * ch.b).sqrt();
    let atan_term = (T::constant(q) / (x.scale(2.0).add_const(ch.b))).atan();
    let x_m_x0 = x.add_const(-ch.x0);

    let t1 = (x2 / xx).ln();
    let t2 = atan_term.scale(2.0 * ch.b / q);
    let t3 = ((x_m_x0 * x_m_x0) / xx).ln() + atan_term.scale(2.0 * (ch.b + 2.0 * ch.x0) / q);
    (t1 + t2 - t3.scale(ch.b * ch.x0 / xx0)).scale(ch.a)
}

#[inline]
pub(crate) fn spin_interp_f_ad<T: AdScalar>(zeta: T) -> (T, f64) {
    let cbrt2_m1 = 2.0_f64.cbrt() - 1.0;
    let inv_denom = 1.0 / (2.0 * cbrt2_m1);
    let fdd0 = 4.0 / (9.0 * cbrt2_m1);
    let zp = zeta.add_const(1.0);
    let zm = (-zeta).add_const(1.0);
    let zp43 = if zp.val() > 1e-30 {
        zp * zp.cbrt()
    } else {
        T::constant(0.0)
    };
    let zm43 = if zm.val() > 1e-30 {
        zm * zm.cbrt()
    } else {
        T::constant(0.0)
    };
    let fz = (zp43 + zm43).add_const(-2.0).scale(inv_denom);
    (fz, fdd0)
}

#[inline]
fn vwn_c_closed_shell_ad<T: AdScalar>(rho_s: T, params: &VwnParams) -> T {
    let rho = rho_s.scale(2.0);
    if rho.val() < RHO_CUTOFF {
        return T::constant(0.0);
    }
    let rs = (rho.scale(4.0 * PI / 3.0).recip()).cbrt();
    let x = rs.sqrt();
    rho * vwn_channel_ad(x, &params.para)
}

#[inline]
fn vwn_c_spin_ad<T: AdScalar>(ra: T, rb: T, params: &VwnParams) -> T {
    let rho = ra + rb;
    if rho.val() < RHO_CUTOFF {
        return T::constant(0.0);
    }
    let rs = (rho.scale(4.0 * PI / 3.0).recip()).cbrt();
    let x = rs.sqrt();
    let zeta = (ra - rb) / rho;
    let ep = vwn_channel_ad(x, &params.para);
    let ef = vwn_channel_ad(x, &params.ferro);
    let ac = vwn_channel_ad(x, &params.stiff);
    let (fz, fdd0) = spin_interp_f_ad(zeta);
    let z2 = zeta * zeta;
    let z4 = z2 * z2;
    let one_m_z4 = (-z4).add_const(1.0);
    let ec = ep + (ac * fz * one_m_z4).scale(1.0 / fdd0) + (ef - ep) * fz * z4;
    rho * ec
}

/// Smooth analytic evaluation of $q(u) = \sqrt{u}\operatorname{asinh}(\sqrt{u})$ for $u = s^2 \ge 0$,
/// eliminating any $\sqrt{0}$ derivative singularity when $\gamma = 0$.
#[inline]
fn s_asinh_s_from_s2_ad<T: AdScalar>(s2: T) -> T {
    if s2.val() < 1e-5 {
        // q(u) = u - u^2/6 + 3*u^3/40 - 5*u^4/112 + 35*u^5/1152 - 63*u^6/2816
        let p = s2.scale(-63.0 / 2816.0).add_const(35.0 / 1152.0);
        let p = (p * s2).add_const(-5.0 / 112.0);
        let p = (p * s2).add_const(3.0 / 40.0);
        let p = (p * s2).add_const(-1.0 / 6.0);
        let p = (p * s2).add_const(1.0);
        p * s2
    } else {
        let s = s2.sqrt();
        s * s.asinh()
    }
}

#[inline]
fn b88_delta_one_spin_ad<T: AdScalar>(rho_s: T, gamma_ss: T) -> T {
    if rho_s.val() < RHO_CUTOFF {
        return T::constant(0.0);
    }
    const BETA: f64 = 0.0042;
    let r13 = rho_s.cbrt();
    let r43 = rho_s * r13;
    let s2 = gamma_ss / (r43 * r43);
    let q = s_asinh_s_from_s2_ad(s2);
    let denom = q.scale(6.0 * BETA).add_const(1.0);
    let g = (s2 / denom).scale(-BETA);
    r43 * g
}

#[inline]
fn lyp_c_ad<T: AdScalar>(ra: T, rb: T, gaa: T, gab: T, gbb: T) -> T {
    let rho = ra + rb;
    if rho.val() < RHO_CUTOFF {
        return T::constant(0.0);
    }
    const A: f64 = 0.04918;
    const B: f64 = 0.132;
    const C: f64 = 0.2533;
    const D: f64 = 0.349;
    const K0: f64 = 36.46239897876477_f64;

    let r13 = rho.cbrt().recip();
    let den = r13.scale(D).add_const(1.0);
    let g0 = (rho * den).recip().scale(-4.0 * A);
    let t0 = g0 * ra * rb;
    if C * r13.val() > 500.0 {
        return t0;
    }

    let rho_inv3 = (rho * rho * rho).recip();
    let omega = (r13.scale(-C)).exp() / den * (r13 * r13) * rho_inv3;
    let delta = r13.scale(C) + r13.scale(D) / den;

    let ra_83 = if ra.val() > RHO_CUTOFF {
        let rc = ra.cbrt();
        (ra * ra) * (rc * rc)
    } else {
        T::constant(0.0)
    };
    let rb_83 = if rb.val() > RHO_CUTOFF {
        let rc = rb.cbrt();
        (rb * rb) * (rc * rc)
    } else {
        T::constant(0.0)
    };
    let s_tf = (ra * rb * (ra_83 + rb_83)).scale(K0);

    let rho2 = rho * rho;
    let rab = ra * rb;
    let c_gam = rab * (delta.scale(-7.0).add_const(47.0)).scale(1.0 / 18.0) - rho2.scale(2.0 / 3.0);

    let common_e = -rab * (delta.scale(-1.0 / 18.0).add_const(2.5));
    let dm11_over_9 = (delta.add_const(-11.0)).scale(1.0 / 9.0);
    let q_aa = (ra * rab) / rho;
    let q_bb = (rab * rb) / rho;
    let e_aa = common_e - dm11_over_9 * q_aa + (rho2.scale(2.0 / 3.0) - rb * rb);
    let e_bb = common_e - dm11_over_9 * q_bb + (rho2.scale(2.0 / 3.0) - ra * ra);

    let a_aa = c_gam + e_aa;
    let a_ab = c_gam.scale(2.0);
    let a_bb = c_gam + e_bb;

    let s = s_tf + a_aa * gaa + a_ab * gab + a_bb * gbb;
    t0 - (omega * s).scale(A * B)
}

#[inline]
pub(crate) fn pbe_x_one_spin_ad<T: AdScalar>(rho_s: T, gamma_ss: T) -> T {
    if rho_s.val() < RHO_CUTOFF {
        return T::constant(0.0);
    }
    const KAPPA: f64 = 0.804;
    const MU: f64 = 0.2195149727645171;
    let rho_u = rho_s.scale(2.0);
    let gam_u = gamma_ss.scale(4.0);

    let cx_u = -0.75 * (3.0 / PI).powf(1.0 / 3.0);
    let r13 = rho_u.cbrt();
    let r43 = rho_u * r13;
    let ex_lda = r43.scale(cx_u);

    let kf = (rho_u.scale(3.0 * PI * PI)).cbrt();
    let denom_s2 = (kf * kf * rho_u * rho_u).scale(4.0);
    let s2 = gam_u / denom_s2;

    let one_p_ms = s2.scale(MU / KAPPA).add_const(1.0);
    let fx = (one_p_ms.recip().scale(-KAPPA)).add_const(1.0 + KAPPA);
    (ex_lda * fx).scale(0.5)
}

#[derive(Clone, Copy)]
pub(crate) struct Pw92Channel {
    pub(crate) a: f64,
    pub(crate) alpha1: f64,
    pub(crate) b1: f64,
    pub(crate) b2: f64,
    pub(crate) b3: f64,
    pub(crate) b4: f64,
}

pub(crate) const PW92_G0: Pw92Channel = Pw92Channel {
    a: 0.0310907,
    alpha1: 0.21370,
    b1: 7.5957,
    b2: 3.5876,
    b3: 1.6382,
    b4: 0.49294,
};

pub(crate) const PW92_G1: Pw92Channel = Pw92Channel {
    a: 0.01554535,
    alpha1: 0.20548,
    b1: 14.1189,
    b2: 6.1977,
    b3: 3.3662,
    b4: 0.62517,
};

pub(crate) const PW92_GA: Pw92Channel = Pw92Channel {
    a: 0.0168869,
    alpha1: 0.11125,
    b1: 10.357,
    b2: 3.6231,
    b3: 0.88026,
    b4: 0.49671,
};

#[inline]
pub(crate) fn pw92_g_ad<T: AdScalar>(rs: T, ch: &Pw92Channel) -> T {
    let x = rs.sqrt();
    let x2 = rs;
    let x3 = x2 * x;
    let x4 = x2 * x2;
    let q0 = (rs.scale(ch.alpha1).add_const(1.0)).scale(-2.0 * ch.a);
    let q1 = (x.scale(ch.b1) + x2.scale(ch.b2) + x3.scale(ch.b3) + x4.scale(ch.b4))
        .scale(2.0 * ch.a);
    let ln_term = (q1.recip().add_const(1.0)).ln();
    q0 * ln_term
}

#[inline]
pub(crate) fn pbe_c_closed_shell_ad<T: AdScalar>(rho_s: T, gamma_ss: T) -> T {
    let rho = rho_s.scale(2.0);
    if rho.val() < RHO_CUTOFF {
        return T::constant(0.0);
    }
    const BETA_PBE: f64 = 0.06672455060314922;
    const GAMMA_PBE: f64 = 0.0310906908696549;
    let b0 = BETA_PBE / GAMMA_PBE;

    let gamma_tot = gamma_ss.scale(4.0);
    let rs = (rho.scale(4.0 * PI / 3.0).recip()).cbrt();
    let ec_lsda = pw92_g_ad(rs, &PW92_G0);

    let c_t = (16.0 / PI) * (3.0 * PI * PI).cbrt();
    let rho73 = rho * rho * rho.cbrt();
    let t2 = gamma_tot / rho73.scale(c_t);

    let w = ec_lsda.scale(-1.0 / GAMMA_PBE);
    let a_func = if w.val() > 100.0 {
        T::constant(0.0)
    } else {
        w.exp_m1().recip().scale(b0)
    };
    let u = a_func * t2;
    let d_poly = (u + u * u).add_const(1.0);
    let q_rat = u.add_const(1.0) / d_poly;
    let z_arg = (t2 * q_rat).scale(b0).add_const(1.0);
    let h = z_arg.ln().scale(GAMMA_PBE);

    rho * (ec_lsda + h)
}

#[inline]
pub(crate) fn pbe_c_spin_ad<T: AdScalar>(ra: T, rb: T, gaa: T, gab: T, gbb: T) -> T {
    let rho = ra + rb;
    if rho.val() < RHO_CUTOFF {
        return T::constant(0.0);
    }
    const BETA_PBE: f64 = 0.06672455060314922;
    const GAMMA_PBE: f64 = 0.0310906908696549;
    let b0 = BETA_PBE / GAMMA_PBE;

    let gamma_tot = gaa + gab.scale(2.0) + gbb;
    let rs = (rho.scale(4.0 * PI / 3.0).recip()).cbrt();
    let zeta = (ra - rb) / rho;

    let e0 = pw92_g_ad(rs, &PW92_G0);
    let e1 = pw92_g_ad(rs, &PW92_G1);
    let ac = -pw92_g_ad(rs, &PW92_GA);
    let (fz, fdd0) = spin_interp_f_ad(zeta);
    let z2 = zeta * zeta;
    let z4 = z2 * z2;
    let one_m_z4 = (-z4).add_const(1.0);
    let ec_lsda = e0 + (ac * fz * one_m_z4).scale(1.0 / fdd0) + (e1 - e0) * fz * z4;

    let zp = zeta.add_const(1.0);
    let zm = (-zeta).add_const(1.0);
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
    let phi = (zp23 + zm23).scale(0.5);
    let phi2 = phi * phi;
    let phi3 = phi2 * phi;

    let c_t = (16.0 / PI) * (3.0 * PI * PI).cbrt();
    let rho73 = rho * rho * rho.cbrt();
    let t2 = gamma_tot / (phi2 * rho73).scale(c_t);

    let w = -ec_lsda / phi3.scale(GAMMA_PBE);
    let a_func = if w.val() > 100.0 {
        T::constant(0.0)
    } else {
        w.exp_m1().recip().scale(b0)
    };
    let u = a_func * t2;
    let d_poly = (u + u * u).add_const(1.0);
    let q_rat = u.add_const(1.0) / d_poly;
    let z_arg = (t2 * q_rat).scale(b0).add_const(1.0);
    let h = phi3 * z_arg.ln().scale(GAMMA_PBE);

    rho * (ec_lsda + h)
}

#[inline]
fn camb3lyp_attenuation_ad<T: AdScalar>(a: T) -> T {
    let av = a.val();
    if av < 1e-5 {
        let sqrt_pi = PI.sqrt();
        let a2 = a * a;
        let a4 = a2 * a2;
        return (a.scale(-(8.0 / 3.0) * sqrt_pi) + a2.scale(8.0) - a4.scale(32.0 / 3.0))
            .add_const(1.0);
    }
    if av >= 2.0 {
        let z = (a * a).recip();
        let coefficients = [
            1.0 / 36.0,
            -1.0 / 960.0,
            1.0 / 26880.0,
            -1.0 / 829440.0,
            1.0 / 28385280.0,
            -1.0 / 1073479680.0,
        ];
        let mut f = T::constant(0.0);
        let mut power = z;
        for c in coefficients {
            f = f + power.scale(c);
            power = power * z;
        }
        return f;
    }

    let a2 = a * a;
    let a3 = a2 * a;
    let inv_2a = a.recip().scale(0.5);
    let erf_val = inv_2a.erf();
    let exp_val = (a2.recip().scale(-0.25)).exp();
    let sqrt_pi = PI.sqrt();

    let bracket = erf_val.scale(sqrt_pi)
        + (a.scale(2.0) - a3.scale(4.0)) * exp_val
        - a.scale(3.0)
        + a3.scale(4.0);
    (a * bracket).scale(-(8.0 / 3.0)).add_const(1.0)
}

#[inline]
fn ityh_b88_x_one_spin_ad<T: AdScalar>(
    rho_s: T,
    gamma_ss: T,
    alpha: f64,
    beta: f64,
    mu: f64,
) -> T {
    if rho_s.val() < RHO_CUTOFF {
        return T::constant(0.0);
    }
    let fx_tot = slater_x_one_spin_ad(rho_s) + b88_delta_one_spin_ad(rho_s, gamma_ss);
    let r13 = rho_s.cbrt();
    let r43 = rho_s * r13;
    let k_b88 = (-fx_tot) / r43;
    let k_f = (k_b88.recip().scale(4.5 * PI)).sqrt() * r13;
    let a = k_f.recip().scale(0.5 * mu);
    let f_atten = camb3lyp_attenuation_ad(a);
    let w = f_atten.scale(beta).add_const(1.0 - (alpha + beta));
    w * fx_tot
}

#[inline]
fn camb3lyp_x_one_spin_ad<T: AdScalar>(rho_s: T, gamma_ss: T) -> T {
    ityh_b88_x_one_spin_ad(rho_s, gamma_ss, 0.19, 0.46, 0.33)
}

struct Wb97Parameters {
    omega: f64,
    exchange: [f64; 5],
    same_spin: [f64; 5],
    opposite_spin: [f64; 5],
}

const WB97X: Wb97Parameters = Wb97Parameters {
    omega: 0.30,
    exchange: [0.842294, 0.726479, 1.04760, -5.70635, 13.2794],
    same_spin: [1.0, -4.33879, 18.2308, -31.7430, 17.2901],
    opposite_spin: [1.0, 2.37031, -11.3995, 6.58405, -3.78132],
};

const WB97XD: Wb97Parameters = Wb97Parameters {
    omega: 0.20,
    exchange: [0.777964, 0.661160, 0.574541, -5.25671, 11.6386],
    same_spin: [1.0, -6.90539, 31.3343, -51.0533, 26.4423],
    opposite_spin: [1.0, 1.79413, -12.0477, 14.0847, -8.50809],
};

#[inline]
fn b97_poly_ad<T: AdScalar>(gamma_p: f64, c: &[f64; 5], x2: T) -> T {
    let gx2 = x2.scale(gamma_p);
    // Use u = 1 - 1/(1 + gx2) instead of gx2/(1 + gx2) to eliminate catastrophic cancellation
    // in 2nd and 3rd derivatives when gx2 >> 1 (outer density tails).
    let u = (-gx2.add_const(1.0).recip()).add_const(1.0);
    let p = u.scale(c[4]).add_const(c[3]);
    let p = (p * u).add_const(c[2]);
    let p = (p * u).add_const(c[1]);
    (p * u).add_const(c[0])
}

#[inline]
fn wb97_x_one_spin_ad<T: AdScalar>(rho_s: T, gamma_ss: T, params: &Wb97Parameters) -> T {
    if rho_s.val() < RHO_CUTOFF {
        return T::constant(0.0);
    }
    let f_slater = slater_x_one_spin_ad(rho_s);
    let r13 = rho_s.cbrt();
    let r43 = rho_s * r13;
    let r83 = r43 * r43;

    let k_f = (rho_s.scale(6.0 * PI * PI)).cbrt();
    let a = k_f.recip().scale(0.5 * params.omega);
    let f_atten = camb3lyp_attenuation_ad(a);
    let f_sr_lda = f_slater * f_atten;

    let x2 = gamma_ss / r83;
    let gx = b97_poly_ad(0.004, &params.exchange, x2);
    f_sr_lda * gx
}

#[inline]
pub(crate) fn pw92_lsda_c_polarized_one_spin_ad<T: AdScalar>(rho_s: T) -> T {
    if rho_s.val() < RHO_CUTOFF {
        return T::constant(0.0);
    }
    let rs = (rho_s.scale(4.0 * PI / 3.0).recip()).cbrt();
    rho_s * pw92_g_ad(rs, &PW92_G1)
}

#[inline]
pub(crate) fn pw92_lsda_c_spin_ad<T: AdScalar>(ra: T, rb: T) -> T {
    let rho = ra + rb;
    if rho.val() < RHO_CUTOFF {
        return T::constant(0.0);
    }
    let rs = (rho.scale(4.0 * PI / 3.0).recip()).cbrt();
    let zeta = (ra - rb) / rho;
    let e0 = pw92_g_ad(rs, &PW92_G0);
    let e1 = pw92_g_ad(rs, &PW92_G1);
    let ac = -pw92_g_ad(rs, &PW92_GA);
    let (fz, fdd0) = spin_interp_f_ad(zeta);
    let z2 = zeta * zeta;
    let z4 = z2 * z2;
    let one_m_z4 = (-z4).add_const(1.0);
    let ec = e0 + (ac * fz * one_m_z4).scale(1.0 / fdd0) + (e1 - e0) * fz * z4;
    rho * ec
}

#[inline]
fn wb97_xc_closed_shell_ad<T: AdScalar>(rho_s: T, gamma_ss: T, params: &Wb97Parameters) -> T {
    let fx = wb97_x_one_spin_ad(rho_s, gamma_ss, params).scale(2.0);
    let rho = rho_s.scale(2.0);
    let rs_tot = (rho.scale(4.0 * PI / 3.0).recip()).cbrt();
    let fc_tot = rho * pw92_g_ad(rs_tot, &PW92_G0);
    let fc_pa = pw92_lsda_c_polarized_one_spin_ad(rho_s);
    let fc_perp = fc_tot - fc_pa.scale(2.0);

    let r13 = rho_s.cbrt();
    let r43 = rho_s * r13;
    let x2 = gamma_ss / (r43 * r43);
    let g_ss = b97_poly_ad(0.2, &params.same_spin, x2);
    let g_ab = b97_poly_ad(0.006, &params.opposite_spin, x2);
    fx + (fc_pa * g_ss).scale(2.0) + fc_perp * g_ab
}

#[inline]
fn wb97_xc_spin_ad<T: AdScalar>(
    ra: T,
    rb: T,
    gaa: T,
    gbb: T,
    params: &Wb97Parameters,
) -> T {
    let fx = wb97_x_one_spin_ad(ra, gaa, params) + wb97_x_one_spin_ad(rb, gbb, params);
    let fc_tot = pw92_lsda_c_spin_ad(ra, rb);
    let fc_pa = pw92_lsda_c_polarized_one_spin_ad(ra);
    let fc_pb = pw92_lsda_c_polarized_one_spin_ad(rb);
    let fc_perp = fc_tot - fc_pa - fc_pb;

    let xa2 = if ra.val() >= RHO_CUTOFF {
        let r13 = ra.cbrt();
        let r43 = ra * r13;
        gaa / (r43 * r43)
    } else {
        T::constant(0.0)
    };
    let xb2 = if rb.val() >= RHO_CUTOFF {
        let r13 = rb.cbrt();
        let r43 = rb * r13;
        gbb / (r43 * r43)
    } else {
        T::constant(0.0)
    };
    let g_ssa = b97_poly_ad(0.2, &params.same_spin, xa2);
    let g_ssb = b97_poly_ad(0.2, &params.same_spin, xb2);
    let xab2 = (xa2 + xb2).scale(0.5);
    let g_ab = b97_poly_ad(0.006, &params.opposite_spin, xab2);
    fx + fc_pa * g_ssa + fc_pb * g_ssb + fc_perp * g_ab
}

#[inline]
pub(crate) fn eval_xc_closed_shell_ad<T: AdScalar>(func: XcFunctional, rs: T, gs: T) -> T {
    match func {
        XcFunctional::Svwn5 => {
            slater_x_one_spin_ad(rs).scale(2.0) + vwn_c_closed_shell_ad(rs, &VWN5_PARAMS)
        }
        XcFunctional::Blyp => {
            slater_x_one_spin_ad(rs).scale(2.0)
                + b88_delta_one_spin_ad(rs, gs).scale(2.0)
                + lyp_c_ad(rs, rs, gs, gs, gs)
        }
        XcFunctional::Pbe => {
            pbe_x_one_spin_ad(rs, gs).scale(2.0) + pbe_c_closed_shell_ad(rs, gs)
        }
        XcFunctional::B3lyp => {
            slater_x_one_spin_ad(rs).scale(1.60)
                + b88_delta_one_spin_ad(rs, gs).scale(1.44)
                + vwn_c_closed_shell_ad(rs, &VWN_RPA_PARAMS).scale(0.19)
                + lyp_c_ad(rs, rs, gs, gs, gs).scale(0.81)
        }
        XcFunctional::B3lyp5 => {
            slater_x_one_spin_ad(rs).scale(1.60)
                + b88_delta_one_spin_ad(rs, gs).scale(1.44)
                + vwn_c_closed_shell_ad(rs, &VWN5_PARAMS).scale(0.19)
                + lyp_c_ad(rs, rs, gs, gs, gs).scale(0.81)
        }
        XcFunctional::Pbe0 => {
            pbe_x_one_spin_ad(rs, gs).scale(1.50) + pbe_c_closed_shell_ad(rs, gs)
        }
        XcFunctional::CamB3lyp => {
            camb3lyp_x_one_spin_ad(rs, gs).scale(2.0)
                + vwn_c_closed_shell_ad(rs, &VWN5_PARAMS).scale(0.19)
                + lyp_c_ad(rs, rs, gs, gs, gs).scale(0.81)
        }
        XcFunctional::B2plyp => {
            (slater_x_one_spin_ad(rs) + b88_delta_one_spin_ad(rs, gs)).scale(0.94)
                + lyp_c_ad(rs, rs, gs, gs, gs).scale(0.73)
        }
        XcFunctional::Wb2plyp => {
            ityh_b88_x_one_spin_ad(rs, gs, 0.53, 0.47, 0.30).scale(2.0)
                + lyp_c_ad(rs, rs, gs, gs, gs).scale(0.73)
        }
        XcFunctional::Wb97x => wb97_xc_closed_shell_ad(rs, gs, &WB97X),
        XcFunctional::Wb97xd => wb97_xc_closed_shell_ad(rs, gs, &WB97XD),
        XcFunctional::R2scan
        | XcFunctional::M062x
        | XcFunctional::Tpss
        | XcFunctional::Tpssh => {
            crate::mgga::eval_mgga_closed_shell_ad(func, rs, gs, T::constant(0.0))
        }
    }
}

#[inline]
fn eval_xc_spin_ad<T: AdScalar>(
    func: XcFunctional,
    ra: T,
    rb: T,
    gaa: T,
    gab: T,
    gbb: T,
) -> T {
    match func {
        XcFunctional::Svwn5 => {
            slater_x_one_spin_ad(ra)
                + slater_x_one_spin_ad(rb)
                + vwn_c_spin_ad(ra, rb, &VWN5_PARAMS)
        }
        XcFunctional::Blyp => {
            slater_x_one_spin_ad(ra)
                + slater_x_one_spin_ad(rb)
                + b88_delta_one_spin_ad(ra, gaa)
                + b88_delta_one_spin_ad(rb, gbb)
                + lyp_c_ad(ra, rb, gaa, gab, gbb)
        }
        XcFunctional::Pbe => {
            pbe_x_one_spin_ad(ra, gaa)
                + pbe_x_one_spin_ad(rb, gbb)
                + pbe_c_spin_ad(ra, rb, gaa, gab, gbb)
        }
        XcFunctional::B3lyp => {
            (slater_x_one_spin_ad(ra) + slater_x_one_spin_ad(rb)).scale(0.80)
                + (b88_delta_one_spin_ad(ra, gaa) + b88_delta_one_spin_ad(rb, gbb)).scale(0.72)
                + vwn_c_spin_ad(ra, rb, &VWN_RPA_PARAMS).scale(0.19)
                + lyp_c_ad(ra, rb, gaa, gab, gbb).scale(0.81)
        }
        XcFunctional::B3lyp5 => {
            (slater_x_one_spin_ad(ra) + slater_x_one_spin_ad(rb)).scale(0.80)
                + (b88_delta_one_spin_ad(ra, gaa) + b88_delta_one_spin_ad(rb, gbb)).scale(0.72)
                + vwn_c_spin_ad(ra, rb, &VWN5_PARAMS).scale(0.19)
                + lyp_c_ad(ra, rb, gaa, gab, gbb).scale(0.81)
        }
        XcFunctional::Pbe0 => {
            (pbe_x_one_spin_ad(ra, gaa) + pbe_x_one_spin_ad(rb, gbb)).scale(0.75)
                + pbe_c_spin_ad(ra, rb, gaa, gab, gbb)
        }
        XcFunctional::CamB3lyp => {
            camb3lyp_x_one_spin_ad(ra, gaa)
                + camb3lyp_x_one_spin_ad(rb, gbb)
                + vwn_c_spin_ad(ra, rb, &VWN5_PARAMS).scale(0.19)
                + lyp_c_ad(ra, rb, gaa, gab, gbb).scale(0.81)
        }
        XcFunctional::B2plyp => {
            (slater_x_one_spin_ad(ra)
                + slater_x_one_spin_ad(rb)
                + b88_delta_one_spin_ad(ra, gaa)
                + b88_delta_one_spin_ad(rb, gbb))
            .scale(0.47)
                + lyp_c_ad(ra, rb, gaa, gab, gbb).scale(0.73)
        }
        XcFunctional::Wb2plyp => {
            ityh_b88_x_one_spin_ad(ra, gaa, 0.53, 0.47, 0.30)
                + ityh_b88_x_one_spin_ad(rb, gbb, 0.53, 0.47, 0.30)
                + lyp_c_ad(ra, rb, gaa, gab, gbb).scale(0.73)
        }
        XcFunctional::Wb97x => wb97_xc_spin_ad(ra, rb, gaa, gbb, &WB97X),
        XcFunctional::Wb97xd => wb97_xc_spin_ad(ra, rb, gaa, gbb, &WB97XD),
        XcFunctional::R2scan
        | XcFunctional::M062x
        | XcFunctional::Tpss
        | XcFunctional::Tpssh => crate::mgga::eval_mgga_spin_ad(
            func,
            ra,
            rb,
            gaa,
            gab,
            gbb,
            T::constant(0.0),
            T::constant(0.0),
        ),
    }
}

// ============================================================================
// Grid-Integrated 3rd-Order XC Kernel Matrix (g_xc) & TD-DFT XC Nuclear Gradient
// ============================================================================

use calchem_basis::BasisSet;
use calchem_model::Molecule;
use calchem_tensor::{gemm_nn_into, gemm_nt_into, Matrix2D};
use rayon::prelude::*;

use crate::ao_grid::{
    eval_shells_grad_batch_into, eval_shells_hess_batch_into, PrecomputedAoShell,
};
use crate::grid::{becke_weight_nuclear_gradient, GridPoint, MolecularGrid};

const GXC_BATCH_SIZE: usize = 128;
const GXC_RHO_CUTOFF: f64 = 1e-12;
const VXC_GRAD_RHO_CUTOFF: f64 = 1e-14;

#[inline]
fn gxc_part1by2_u32(mut x: u32) -> u32 {
    x &= 0x0000_03ff;
    x = (x | (x << 16)) & 0x0300_00ff;
    x = (x | (x << 8)) & 0x0300_f00f;
    x = (x | (x << 4)) & 0x030c_30c3;
    x = (x | (x << 2)) & 0x0924_9249;
    x
}

#[inline]
fn gxc_morton_key_3d(coords: [f64; 3], min_c: [f64; 3], inv_span: [f64; 3]) -> u32 {
    let ix = ((coords[0] - min_c[0]) * inv_span[0]).clamp(0.0, 1023.0) as u32;
    let iy = ((coords[1] - min_c[1]) * inv_span[1]).clamp(0.0, 1023.0) as u32;
    let iz = ((coords[2] - min_c[2]) * inv_span[2]).clamp(0.0, 1023.0) as u32;
    gxc_part1by2_u32(ix) | (gxc_part1by2_u32(iy) << 1) | (gxc_part1by2_u32(iz) << 2)
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

struct GxcRpTerms {
    integ_rp: f64,
    c_rho: f64,
    c_g0: f64,
    c_gr: f64,
    c_tau: f64,
    ar_c: f64,
    r_g0_fac: f64,
    dr_c: f64,
}

#[inline]
fn eval_gxc_mgga_rp_terms(
    d: &crate::mgga::XcRksMggaDerivs3,
    rr: f64,
    gam_r: f64,
    gr2: f64,
    tr: f64,
) -> GxcRpTerms {
    let integ_rp = 0.5
        * (d.f_rr * rr * rr
            + d.f_gg * gam_r * gam_r
            + d.f_tt * tr * tr
            + 2.0 * (d.f_rg * rr * gam_r + d.f_rt * rr * tr + d.f_gt * gam_r * tr)
            + 2.0 * d.v_gamma * gr2);
    let c_rho = 0.5
        * (d.g_rrr * rr * rr
            + d.g_rgg * gam_r * gam_r
            + d.g_rtt * tr * tr
            + 2.0 * (d.g_rrg * rr * gam_r + d.g_rrt * rr * tr + d.g_rgt * gam_r * tr)
            + 2.0 * d.f_rg * gr2);
    let c_g0 = d.g_rrg * rr * rr
        + d.g_ggg * gam_r * gam_r
        + d.g_gtt * tr * tr
        + 2.0 * (d.g_rgg * rr * gam_r + d.g_rgt * rr * tr + d.g_ggt * gam_r * tr)
        + 2.0 * d.f_gg * gr2;
    let c_gr = 2.0 * (d.f_rg * rr + d.f_gg * gam_r + d.f_gt * tr);
    let c_tau = 0.5
        * (d.g_rrt * rr * rr
            + d.g_ggt * gam_r * gam_r
            + d.g_ttt * tr * tr
            + 2.0 * (d.g_rgt * rr * gam_r + d.g_rtt * rr * tr + d.g_gtt * gam_r * tr)
            + 2.0 * d.f_gt * gr2);
    let ar_c = d.f_rr * rr + d.f_rg * gam_r + d.f_rt * tr;
    let r_g0_fac = 2.0 * (d.f_rg * rr + d.f_gg * gam_r + d.f_gt * tr);
    let dr_c = d.f_rt * rr + d.f_gt * gam_r + d.f_tt * tr;
    GxcRpTerms {
        integ_rp,
        c_rho,
        c_g0,
        c_gr,
        c_tau,
        ar_c,
        r_g0_fac,
        dr_c,
    }
}

/// Evaluates the closed-shell 3rd-order XC kernel contraction matrix
/// $$V^{g_{\text{xc}}}_{\mu\nu}[R^+, R^+] = \frac{\partial}{\partial P_{0,\mu\nu}} \operatorname{Tr}\big(R^+ V^{f_{\text{xc}}}[P_0; R^+]\big)$$
/// where `p0_total` is the total closed-shell ground-state density $P_0 = 2 P_0^\alpha$ and
/// `r_plus` is the symmetric AO transition density $R^+ = \frac{1}{2}(C_o(X+Y)C_v^T + \text{T})$.
///
/// The returned symmetric AO matrix contributes $+2 C_o^T V^{g_{\text{xc}}} C_v$ to the
/// Furche–Ahlrichs Z-vector right-hand side $L_{ia}$ and $+2 C_o^T V^{g_{\text{xc}}} C_o$
/// to the occupied-occupied energy-weighted density $W_{ij}$.
pub fn eval_gxc_matrix_rks(
    basis: &BasisSet,
    grid: &MolecularGrid,
    func: XcFunctional,
    p0_total: &Matrix2D,
    r_plus: &Matrix2D,
) -> Matrix2D {
    let n = basis.n_ao;
    let mut out = Matrix2D::zeros(n, n);
    if n == 0 || (grid.points.is_empty() && grid.streaming.is_none()) {
        return out;
    }
    let shells = PrecomputedAoShell::from_basis(basis);
    let is_gga = func.is_gga();
    let is_mgga = func.is_meta_gga();
    let p0_slice = &p0_total.data;
    let rp_slice = &r_plus.data;

    let process_batch = |pts: &[&GridPoint], v_loc: &mut [f64]| {
        let b = pts.len();
        if b == 0 {
            return;
        }
        let mut min_c = [f64::INFINITY; 3];
        let mut max_c = [-f64::INFINITY; 3];
        for gp in pts {
            for q in 0..3 {
                if gp.coords[q] < min_c[q] {
                    min_c[q] = gp.coords[q];
                }
                if gp.coords[q] > max_c[q] {
                    max_c[q] = gp.coords[q];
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
        let mut cand_shells: Vec<&PrecomputedAoShell> = Vec::with_capacity(shells.len());
        let mut ao_indices: Vec<usize> = Vec::with_capacity(n);
        for sh in &shells {
            let d2 = (sh.center[0] - center[0]).powi(2)
                + (sh.center[1] - center[1]).powi(2)
                + (sh.center[2] - center[2]).powi(2);
            let thresh = r_box + sh.r_cutoff;
            if d2 <= thresh * thresh {
                cand_shells.push(sh);
                for ic in 0..sh.n_functions() {
                    ao_indices.push(sh.ao_offset + ic);
                }
            }
        }
        let m = ao_indices.len();
        if m == 0 {
            return;
        }
        let coords: Vec<[f64; 3]> = pts.iter().map(|p| p.coords).collect();
        let mb = m * b;
        let mm = m * m;
        let mut phi = vec![0.0f64; mb];
        let mut dphi_x = if is_gga { vec![0.0f64; mb] } else { Vec::new() };
        let mut dphi_y = if is_gga { vec![0.0f64; mb] } else { Vec::new() };
        let mut dphi_z = if is_gga { vec![0.0f64; mb] } else { Vec::new() };
        if is_gga {
            eval_shells_grad_batch_into(
                &cand_shells,
                &coords,
                &mut phi,
                Some(&mut dphi_x),
                Some(&mut dphi_y),
                Some(&mut dphi_z),
            );
        } else {
            eval_shells_grad_batch_into(&cand_shells, &coords, &mut phi, None, None, None);
        }

        let mut p0_sub = vec![0.0f64; mm];
        let mut rp_sub = vec![0.0f64; mm];
        for (i, &mu) in ao_indices.iter().enumerate() {
            let p0_row = &p0_slice[mu * n..(mu + 1) * n];
            let rp_row = &rp_slice[mu * n..(mu + 1) * n];
            let d0 = &mut p0_sub[i * m..(i + 1) * m];
            let dr = &mut rp_sub[i * m..(i + 1) * m];
            for (j, &nu) in ao_indices.iter().enumerate() {
                d0[j] = p0_row[nu];
                dr[j] = 2.0 * rp_row[nu]; // rho_R = 2 * Tr(R+ phi phi^T)
            }
        }

        let mut t0 = vec![0.0f64; mb];
        let mut tr = vec![0.0f64; mb];
        gemm_nn_into(m, b, m, &p0_sub, &phi, &mut t0);
        gemm_nn_into(m, b, m, &rp_sub, &phi, &mut tr);

        let mut rho0 = vec![0.0f64; b];
        let mut g0x = vec![0.0f64; b];
        let mut g0y = vec![0.0f64; b];
        let mut g0z = vec![0.0f64; b];
        let mut tau0 = if is_mgga { vec![0.0f64; b] } else { Vec::new() };
        let mut rho_r = vec![0.0f64; b];
        let mut grx = vec![0.0f64; b];
        let mut gry = vec![0.0f64; b];
        let mut grz = vec![0.0f64; b];
        let mut tau_r = if is_mgga { vec![0.0f64; b] } else { Vec::new() };

        for i in 0..m {
            let off = i * b;
            let p_row = &phi[off..off + b];
            let t0_row = &t0[off..off + b];
            let tr_row = &tr[off..off + b];
            if is_gga {
                let dx_row = &dphi_x[off..off + b];
                let dy_row = &dphi_y[off..off + b];
                let dz_row = &dphi_z[off..off + b];
                for g in 0..b {
                    let s0 = t0_row[g];
                    let sr = tr_row[g];
                    rho0[g] += p_row[g] * s0;
                    rho_r[g] += p_row[g] * sr;
                    g0x[g] += 2.0 * dx_row[g] * s0;
                    g0y[g] += 2.0 * dy_row[g] * s0;
                    g0z[g] += 2.0 * dz_row[g] * s0;
                    grx[g] += 2.0 * dx_row[g] * sr;
                    gry[g] += 2.0 * dy_row[g] * sr;
                    grz[g] += 2.0 * dz_row[g] * sr;
                }
            } else {
                for g in 0..b {
                    rho0[g] += p_row[g] * t0_row[g];
                    rho_r[g] += p_row[g] * tr_row[g];
                }
            }
        }
        if is_mgga {
            let mut tx0 = vec![0.0f64; mb];
            let mut ty0 = vec![0.0f64; mb];
            let mut tz0 = vec![0.0f64; mb];
            let mut txr = vec![0.0f64; mb];
            let mut tyr = vec![0.0f64; mb];
            let mut tzr = vec![0.0f64; mb];
            gemm_nn_into(m, b, m, &p0_sub, &dphi_x, &mut tx0);
            gemm_nn_into(m, b, m, &p0_sub, &dphi_y, &mut ty0);
            gemm_nn_into(m, b, m, &p0_sub, &dphi_z, &mut tz0);
            gemm_nn_into(m, b, m, &rp_sub, &dphi_x, &mut txr);
            gemm_nn_into(m, b, m, &rp_sub, &dphi_y, &mut tyr);
            gemm_nn_into(m, b, m, &rp_sub, &dphi_z, &mut tzr);
            for i in 0..m {
                let off = i * b;
                for g in 0..b {
                    tau0[g] += 0.5
                        * (tx0[off + g] * dphi_x[off + g]
                            + ty0[off + g] * dphi_y[off + g]
                            + tz0[off + g] * dphi_z[off + g]);
                    tau_r[g] += 0.5
                        * (txr[off + g] * dphi_x[off + g]
                            + tyr[off + g] * dphi_y[off + g]
                            + tzr[off + g] * dphi_z[off + g]);
                }
            }
        }

        let mut half_w_cr = vec![0.0f64; b];
        let mut w_cx = vec![0.0f64; b];
        let mut w_cy = vec![0.0f64; b];
        let mut w_cz = vec![0.0f64; b];
        let mut quarter_w_ct = if is_mgga { vec![0.0f64; b] } else { Vec::new() };
        let mut any_active = false;
        for (g, gp) in pts.iter().enumerate() {
            let r0 = rho0[g];
            if r0 < GXC_RHO_CUTOFF || gp.weight.abs() < 1e-24 {
                continue;
            }
            any_active = true;
            let w = gp.weight;
            let rr = rho_r[g];
            if is_mgga {
                let g0 = [g0x[g], g0y[g], g0z[g]];
                let gr = [grx[g], gry[g], grz[g]];
                let gam0 = dot3(g0, g0);
                let gam_r = 2.0 * dot3(g0, gr);
                let gr2 = dot3(gr, gr);
                let d = crate::mgga::eval_xc_rks_mgga_derivs3(func, r0, gam0, tau0[g].max(0.0));
                let t = eval_gxc_mgga_rp_terms(&d, rr, gam_r, gr2, tau_r[g]);
                half_w_cr[g] = 0.5 * w * t.c_rho;
                w_cx[g] = w * (t.c_g0 * g0[0] + t.c_gr * gr[0]);
                w_cy[g] = w * (t.c_g0 * g0[1] + t.c_gr * gr[1]);
                w_cz[g] = w * (t.c_g0 * g0[2] + t.c_gr * gr[2]);
                quarter_w_ct[g] = 0.25 * w * t.c_tau;
            } else if is_gga {
                let g0 = [g0x[g], g0y[g], g0z[g]];
                let gr = [grx[g], gry[g], grz[g]];
                let gam0 = dot3(g0, g0);
                let gam_r = 2.0 * dot3(g0, gr);
                let gr2 = dot3(gr, gr);
                let d = eval_xc_rks_derivs3(func, r0, gam0);
                let c_rho = 0.5
                    * (d.g_rrr * rr * rr
                        + 2.0 * d.g_rrg * rr * gam_r
                        + d.g_rgg * gam_r * gam_r
                        + 2.0 * d.f_rg * gr2);
                let c_g0 = d.g_rrg * rr * rr
                    + 2.0 * d.g_rgg * rr * gam_r
                    + d.g_ggg * gam_r * gam_r
                    + 2.0 * d.f_gg * gr2;
                let c_gr = 2.0 * (d.f_rg * rr + d.f_gg * gam_r);
                half_w_cr[g] = 0.5 * w * c_rho;
                w_cx[g] = w * (c_g0 * g0[0] + c_gr * gr[0]);
                w_cy[g] = w * (c_g0 * g0[1] + c_gr * gr[1]);
                w_cz[g] = w * (c_g0 * g0[2] + c_gr * gr[2]);
            } else {
                let d = eval_xc_rks_derivs3(func, r0, 0.0);
                let c_rho = 0.5 * d.g_rrr * rr * rr;
                half_w_cr[g] = 0.5 * w * c_rho;
            }
        }
        if !any_active {
            return;
        }

        let mut z = vec![0.0f64; mb];
        for i in 0..m {
            let off = i * b;
            let p_row = &phi[off..off + b];
            let z_row = &mut z[off..off + b];
            if is_gga {
                let dx_row = &dphi_x[off..off + b];
                let dy_row = &dphi_y[off..off + b];
                let dz_row = &dphi_z[off..off + b];
                for g in 0..b {
                    z_row[g] = half_w_cr[g] * p_row[g]
                        + w_cx[g] * dx_row[g]
                        + w_cy[g] * dy_row[g]
                        + w_cz[g] * dz_row[g];
                }
            } else {
                for g in 0..b {
                    z_row[g] = half_w_cr[g] * p_row[g];
                }
            }
        }

        let mut v_sub = vec![0.0f64; mm];
        gemm_nt_into(m, m, b, &z, &phi, &mut v_sub);
        if is_mgga {
            let mut z_ax = vec![0.0f64; mb];
            let mut v_tau = vec![0.0f64; mm];
            for d_ax in [&dphi_x, &dphi_y, &dphi_z] {
                for i in 0..m {
                    let off = i * b;
                    for g in 0..b {
                        z_ax[off + g] = quarter_w_ct[g] * d_ax[off + g];
                    }
                }
                gemm_nt_into(m, m, b, &z_ax, d_ax, &mut v_tau);
                for k in 0..mm {
                    v_sub[k] += v_tau[k];
                }
            }
        }
        for i in 0..m {
            let mu = ao_indices[i];
            let row_out = &mut v_loc[mu * n..(mu + 1) * n];
            let vi = i * m;
            for j in 0..=i {
                let nu = ao_indices[j];
                row_out[nu] += v_sub[vi + j] + v_sub[j * m + i];
            }
        }
    };

    let nn = n * n;
    let lower = if let Some((ref mol, radial_min)) = grid.streaming {
        if grid.points.is_empty() {
            let tasks = grid.streaming_tasks();
            tasks
                .into_par_iter()
                .fold(
                    || (vec![0.0f64; nn], Vec::with_capacity(2048)),
                    |(mut v_loc, mut buf), (atom_idx, rs, re)| {
                        buf.clear();
                        MolecularGrid::generate_task_points(
                            mol,
                            grid.level,
                            radial_min,
                            atom_idx,
                            rs,
                            re,
                            &mut buf,
                        );
                        for ch in buf.chunks(GXC_BATCH_SIZE) {
                            let refs: Vec<&GridPoint> = ch.iter().collect();
                            process_batch(&refs, &mut v_loc);
                        }
                        (v_loc, buf)
                    },
                )
                .map(|(v_loc, _)| v_loc)
                .reduce(
                    || vec![0.0f64; nn],
                    |mut a, b| {
                        for (x, &y) in a.iter_mut().zip(&b) {
                            *x += y;
                        }
                        a
                    },
                )
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };

    let lower = if !lower.is_empty() {
        lower
    } else {
        let mut g_min = [f64::INFINITY; 3];
        let mut g_max = [-f64::INFINITY; 3];
        let mut active = Vec::with_capacity(grid.points.len());
        for (i, gp) in grid.points.iter().enumerate() {
            if gp.weight.abs() < 1e-24 {
                continue;
            }
            active.push(i);
            for q in 0..3 {
                if gp.coords[q] < g_min[q] {
                    g_min[q] = gp.coords[q];
                }
                if gp.coords[q] > g_max[q] {
                    g_max[q] = gp.coords[q];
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
        let mut keyed: Vec<(u32, usize)> = active
            .into_iter()
            .map(|i| (gxc_morton_key_3d(grid.points[i].coords, g_min, inv_span), i))
            .collect();
        keyed.sort_unstable_by_key(|&(k, idx)| (k, idx));
        let sorted: Vec<usize> = keyed.into_iter().map(|(_, idx)| idx).collect();
        sorted
            .par_chunks(GXC_BATCH_SIZE)
            .fold(
                || vec![0.0f64; nn],
                |mut v_loc, idxs| {
                    let refs: Vec<&GridPoint> = idxs.iter().map(|&i| &grid.points[i]).collect();
                    process_batch(&refs, &mut v_loc);
                    v_loc
                },
            )
            .reduce(
                || vec![0.0f64; nn],
                |mut a, b| {
                    for (x, &y) in a.iter_mut().zip(&b) {
                        *x += y;
                    }
                    a
                },
            )
    };

    out.data = lower;
    for i in 0..n {
        for j in (i + 1)..n {
            let v = out.data[j * n + i];
            out.data[i * n + j] = v;
        }
    }
    out
}

/// Evaluates the exact analytical nuclear gradient of the excited-state XC Lagrangian terms:
/// $$\nabla_{\mathbf{R}} \Big( E_{\text{xc}}[P_0] + \operatorname{Tr}(P^\Delta V^{\text{xc}}[P_0]) + \operatorname{Tr}(R^+ V^{f_{\text{xc}}}[P_0; R^+]) \Big)$$
/// including Becke quadrature weight derivatives, moving-grid AO 1st/2nd derivatives, and
/// $v_{\text{xc}} / f_{\text{xc}} / g_{\text{xc}}$ contributions.
///
/// When `grid_td` is `None`, all three terms are evaluated on `grid_scf` in a single BLAS-3 pass.
/// When `grid_td` is `Some(g_td)` (e.g. if TD-DFT used a coarser `FxcKernel` grid than SCF),
/// $E_{\text{xc}} + \operatorname{Tr}(P^\Delta V^{\text{xc}})$ is evaluated on `grid_scf` and
/// $\operatorname{Tr}(R^+ V^{f_{\text{xc}}})$ is evaluated on `g_td`.
#[allow(clippy::too_many_arguments)]
pub fn tddft_xc_nuclear_gradient(
    mol: &Molecule,
    basis: &BasisSet,
    grid_scf: &MolecularGrid,
    grid_td: Option<&MolecularGrid>,
    func: XcFunctional,
    p0_total: &Matrix2D,
    p_delta_total: &Matrix2D,
    r_plus: &Matrix2D,
) -> Vec<[f64; 3]> {
    let n_atoms = mol.atoms.len();
    let n = basis.n_ao;
    if n_atoms <= 1 || n == 0 {
        return vec![[0.0; 3]; n_atoms];
    }
    let shells = PrecomputedAoShell::from_basis(basis);
    if let Some(g_td) = grid_td {
        let g1 = tddft_xc_grad_pass(
            mol,
            n,
            &shells,
            grid_scf,
            func,
            p0_total,
            p_delta_total,
            r_plus,
            true,
            false,
        );
        let g2 = tddft_xc_grad_pass(
            mol,
            n,
            &shells,
            g_td,
            func,
            p0_total,
            p_delta_total,
            r_plus,
            false,
            true,
        );
        let mut tot = g1;
        for a in 0..n_atoms {
            for q in 0..3 {
                tot[a][q] += g2[a][q];
            }
        }
        tot
    } else {
        tddft_xc_grad_pass(
            mol,
            n,
            &shells,
            grid_scf,
            func,
            p0_total,
            p_delta_total,
            r_plus,
            true,
            true,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn tddft_xc_grad_pass(
    mol: &Molecule,
    n: usize,
    shells: &[PrecomputedAoShell],
    grid: &MolecularGrid,
    func: XcFunctional,
    p0_total: &Matrix2D,
    p_delta_total: &Matrix2D,
    r_plus: &Matrix2D,
    include_gs_and_delta: bool,
    include_r_plus: bool,
) -> Vec<[f64; 3]> {
    let n_atoms = mol.atoms.len();
    if grid.points.is_empty() && grid.streaming.is_none() {
        return vec![[0.0; 3]; n_atoms];
    }
    let is_gga = func.is_gga();
    let is_mgga = func.is_meta_gga();
    let p0_slice = &p0_total.data;
    let pd_slice = &p_delta_total.data;
    let rp_slice = &r_plus.data;

    let process_batch = |pts: &[&GridPoint], local_grad: &mut [[f64; 3]]| {
        let b = pts.len();
        if b == 0 {
            return;
        }
        let mut min_c = [f64::INFINITY; 3];
        let mut max_c = [-f64::INFINITY; 3];
        for gp in pts {
            for q in 0..3 {
                if gp.coords[q] < min_c[q] {
                    min_c[q] = gp.coords[q];
                }
                if gp.coords[q] > max_c[q] {
                    max_c[q] = gp.coords[q];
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
        let mut cand_shells: Vec<&PrecomputedAoShell> = Vec::with_capacity(shells.len());
        let mut ao_indices: Vec<usize> = Vec::with_capacity(n);
        let mut ao_atoms: Vec<usize> = Vec::with_capacity(n);
        for sh in shells {
            let d2 = (sh.center[0] - center[0]).powi(2)
                + (sh.center[1] - center[1]).powi(2)
                + (sh.center[2] - center[2]).powi(2);
            let thresh = r_box + sh.r_cutoff;
            if d2 <= thresh * thresh {
                cand_shells.push(sh);
                for ic in 0..sh.n_functions() {
                    ao_indices.push(sh.ao_offset + ic);
                    ao_atoms.push(sh.atom_index);
                }
            }
        }
        let m = ao_indices.len();
        if m == 0 {
            return;
        }
        let coords: Vec<[f64; 3]> = pts.iter().map(|p| p.coords).collect();
        let stride4 = 4 * b;
        let m4b = m * stride4;
        let mb = m * b;
        let mm = m * m;

        let mut ao_4b = vec![0.0f64; m4b];
        let mut hxx = vec![0.0f64; mb];
        let mut hxy = vec![0.0f64; mb];
        let mut hxz = vec![0.0f64; mb];
        let mut hyy = vec![0.0f64; mb];
        let mut hyz = vec![0.0f64; mb];
        let mut hzz = vec![0.0f64; mb];
        eval_shells_hess_batch_into(
            &cand_shells,
            &coords,
            &mut ao_4b,
            &mut hxx,
            &mut hxy,
            &mut hxz,
            &mut hyy,
            &mut hyz,
            &mut hzz,
        );

        let mut p0_sub = vec![0.0f64; mm];
        let mut pd_sub = if include_gs_and_delta {
            vec![0.0f64; mm]
        } else {
            Vec::new()
        };
        let mut r2_sub = if include_r_plus {
            vec![0.0f64; mm]
        } else {
            Vec::new()
        };
        for (i, &mu) in ao_indices.iter().enumerate() {
            let r0 = &p0_slice[mu * n..(mu + 1) * n];
            let d0 = &mut p0_sub[i * m..(i + 1) * m];
            for (j, &nu) in ao_indices.iter().enumerate() {
                d0[j] = r0[nu];
            }
            if include_gs_and_delta {
                let rd = &pd_slice[mu * n..(mu + 1) * n];
                let dd = &mut pd_sub[i * m..(i + 1) * m];
                for (j, &nu) in ao_indices.iter().enumerate() {
                    dd[j] = rd[nu];
                }
            }
            if include_r_plus {
                let rr = &rp_slice[mu * n..(mu + 1) * n];
                let dr = &mut r2_sub[i * m..(i + 1) * m];
                for (j, &nu) in ao_indices.iter().enumerate() {
                    dr[j] = 2.0 * rr[nu]; // rho_R = Tr((2 R+) phi phi^T)
                }
            }
        }

        let mut t0_4b = vec![0.0f64; m4b];
        gemm_nn_into(m, stride4, m, &p0_sub, &ao_4b, &mut t0_4b);
        let mut td_4b = if include_gs_and_delta {
            let mut buf = vec![0.0f64; m4b];
            gemm_nn_into(m, stride4, m, &pd_sub, &ao_4b, &mut buf);
            buf
        } else {
            Vec::new()
        };
        let mut tr_4b = if include_r_plus {
            let mut buf = vec![0.0f64; m4b];
            gemm_nn_into(m, stride4, m, &r2_sub, &ao_4b, &mut buf);
            buf
        } else {
            Vec::new()
        };
        let _ = (&mut td_4b, &mut tr_4b);

        let mut rho0 = [0.0f64; GXC_BATCH_SIZE];
        let mut g0x = [0.0f64; GXC_BATCH_SIZE];
        let mut g0y = [0.0f64; GXC_BATCH_SIZE];
        let mut g0z = [0.0f64; GXC_BATCH_SIZE];
        let mut tau0 = [0.0f64; GXC_BATCH_SIZE];
        let mut rhod = [0.0f64; GXC_BATCH_SIZE];
        let mut gdx = [0.0f64; GXC_BATCH_SIZE];
        let mut gdy = [0.0f64; GXC_BATCH_SIZE];
        let mut gdz = [0.0f64; GXC_BATCH_SIZE];
        let mut taud = [0.0f64; GXC_BATCH_SIZE];
        let mut rhor = [0.0f64; GXC_BATCH_SIZE];
        let mut grx = [0.0f64; GXC_BATCH_SIZE];
        let mut gry = [0.0f64; GXC_BATCH_SIZE];
        let mut grz = [0.0f64; GXC_BATCH_SIZE];
        let mut taur = [0.0f64; GXC_BATCH_SIZE];

        for r in 0..m {
            let a_off = r * stride4;
            let phi_r = &ao_4b[a_off..a_off + b];
            let gx_r = &ao_4b[a_off + b..a_off + 2 * b];
            let gy_r = &ao_4b[a_off + 2 * b..a_off + 3 * b];
            let gz_r = &ao_4b[a_off + 3 * b..a_off + 4 * b];
            let s0_r = &t0_4b[a_off..a_off + b];
            let g0x_r = &t0_4b[a_off + b..a_off + 2 * b];
            let g0y_r = &t0_4b[a_off + 2 * b..a_off + 3 * b];
            let g0z_r = &t0_4b[a_off + 3 * b..a_off + 4 * b];
            for g in 0..b {
                let s = s0_r[g];
                rho0[g] += phi_r[g] * s;
                if is_gga {
                    g0x[g] += 2.0 * gx_r[g] * s;
                    g0y[g] += 2.0 * gy_r[g] * s;
                    g0z[g] += 2.0 * gz_r[g] * s;
                }
                if is_mgga {
                    tau0[g] += 0.5 * (gx_r[g] * g0x_r[g] + gy_r[g] * g0y_r[g] + gz_r[g] * g0z_r[g]);
                }
            }
            if include_gs_and_delta {
                let sd_r = &td_4b[a_off..a_off + b];
                let gdx_r = &td_4b[a_off + b..a_off + 2 * b];
                let gdy_r = &td_4b[a_off + 2 * b..a_off + 3 * b];
                let gdz_r = &td_4b[a_off + 3 * b..a_off + 4 * b];
                for g in 0..b {
                    let s = sd_r[g];
                    rhod[g] += phi_r[g] * s;
                    if is_gga {
                        gdx[g] += 2.0 * gx_r[g] * s;
                        gdy[g] += 2.0 * gy_r[g] * s;
                        gdz[g] += 2.0 * gz_r[g] * s;
                    }
                    if is_mgga {
                        taud[g] += 0.5 * (gx_r[g] * gdx_r[g] + gy_r[g] * gdy_r[g] + gz_r[g] * gdz_r[g]);
                    }
                }
            }
            if include_r_plus {
                let sr_r = &tr_4b[a_off..a_off + b];
                let grx_r = &tr_4b[a_off + b..a_off + 2 * b];
                let gry_r = &tr_4b[a_off + 2 * b..a_off + 3 * b];
                let grz_r = &tr_4b[a_off + 3 * b..a_off + 4 * b];
                for g in 0..b {
                    let s = sr_r[g];
                    rhor[g] += phi_r[g] * s;
                    if is_gga {
                        grx[g] += 2.0 * gx_r[g] * s;
                        gry[g] += 2.0 * gy_r[g] * s;
                        grz[g] += 2.0 * gz_r[g] * s;
                    }
                    if is_mgga {
                        taur[g] += 0.5 * (gx_r[g] * grx_r[g] + gy_r[g] * gry_r[g] + gz_r[g] * grz_r[g]);
                    }
                }
            }
        }

        let mut active_pt = [false; GXC_BATCH_SIZE];
        let mut becke_integrand = [0.0f64; GXC_BATCH_SIZE];
        // Prefactor (-2.0 * w) baked into coefficients for P_0, P_Delta, and (2 R+).
        let mut w_a0 = [0.0f64; GXC_BATCH_SIZE];
        let mut w_b0x = [0.0f64; GXC_BATCH_SIZE];
        let mut w_b0y = [0.0f64; GXC_BATCH_SIZE];
        let mut w_b0z = [0.0f64; GXC_BATCH_SIZE];
        let mut w_t0 = [0.0f64; GXC_BATCH_SIZE];

        let mut w_ad = [0.0f64; GXC_BATCH_SIZE];
        let mut w_bdx = [0.0f64; GXC_BATCH_SIZE];
        let mut w_bdy = [0.0f64; GXC_BATCH_SIZE];
        let mut w_bdz = [0.0f64; GXC_BATCH_SIZE];
        let mut w_td = [0.0f64; GXC_BATCH_SIZE];

        let mut w_ar = [0.0f64; GXC_BATCH_SIZE];
        let mut w_brx = [0.0f64; GXC_BATCH_SIZE];
        let mut w_bry = [0.0f64; GXC_BATCH_SIZE];
        let mut w_brz = [0.0f64; GXC_BATCH_SIZE];
        let mut w_tr = [0.0f64; GXC_BATCH_SIZE];

        let mut any_active = false;
        let mut any_weight = false;

        for (g, gp) in pts.iter().enumerate() {
            let r0 = rho0[g];
            let do_gs = include_gs_and_delta && r0 >= VXC_GRAD_RHO_CUTOFF;
            let do_rp = include_r_plus && r0 >= GXC_RHO_CUTOFF;
            if !do_gs && !do_rp {
                continue;
            }
            any_active = true;
            active_pt[g] = true;

            let g0 = [g0x[g], g0y[g], g0z[g]];
            let gam0 = if is_gga { dot3(g0, g0) } else { 0.0 };

            let mut integ = 0.0;
            let mut a0 = 0.0;
            let mut b0 = [0.0f64; 3];
            let mut d0_c = 0.0;
            let mut ad_c = 0.0;
            let mut bd_c = [0.0f64; 3];
            let mut dd_c = 0.0;
            let mut ar_c = 0.0;
            let mut br_c = [0.0f64; 3];
            let mut dr_c = 0.0;

            if is_mgga {
                let d = crate::mgga::eval_xc_rks_mgga_derivs3(func, r0, gam0, tau0[g].max(0.0));
                if do_gs {
                    let rd = rhod[g];
                    let gd = [gdx[g], gdy[g], gdz[g]];
                    let gam_d = 2.0 * dot3(g0, gd);
                    let td_v = taud[g];
                    integ += d.f_xc + d.v_rho * rd + d.v_gamma * gam_d + d.v_tau * td_v;
                    a0 += d.v_rho + d.f_rr * rd + d.f_rg * gam_d + d.f_rt * td_v;
                    let g0_fac = 2.0 * (d.v_gamma + d.f_rg * rd + d.f_gg * gam_d + d.f_gt * td_v);
                    for q in 0..3 {
                        b0[q] += g0_fac * g0[q] + 2.0 * d.v_gamma * gd[q];
                    }
                    d0_c += d.v_tau + d.f_rt * rd + d.f_gt * gam_d + d.f_tt * td_v;
                    ad_c = d.v_rho;
                    for q in 0..3 {
                        bd_c[q] = 2.0 * d.v_gamma * g0[q];
                    }
                    dd_c = d.v_tau;
                }
                if do_rp {
                    let rr = rhor[g];
                    let gr = [grx[g], gry[g], grz[g]];
                    let gam_r = 2.0 * dot3(g0, gr);
                    let gr2 = dot3(gr, gr);
                    let t = eval_gxc_mgga_rp_terms(&d, rr, gam_r, gr2, taur[g]);
                    integ += t.integ_rp;
                    a0 += t.c_rho;
                    for q in 0..3 {
                        b0[q] += t.c_g0 * g0[q] + t.c_gr * gr[q];
                    }
                    d0_c += t.c_tau;
                    ar_c = t.ar_c;
                    for q in 0..3 {
                        br_c[q] = t.r_g0_fac * g0[q] + 2.0 * d.v_gamma * gr[q];
                    }
                    dr_c = t.dr_c;
                }
            } else {
                let d = eval_xc_rks_derivs3(func, r0, gam0);
                if do_gs {
                    let rd = rhod[g];
                    if is_gga {
                        let gd = [gdx[g], gdy[g], gdz[g]];
                        let gam_d = 2.0 * dot3(g0, gd);
                        integ += d.f_xc + d.v_rho * rd + d.v_gamma * gam_d;
                        a0 += d.v_rho + d.f_rr * rd + d.f_rg * gam_d;
                        let g0_fac = 2.0 * (d.v_gamma + d.f_rg * rd + d.f_gg * gam_d);
                        for q in 0..3 {
                            b0[q] += g0_fac * g0[q] + 2.0 * d.v_gamma * gd[q];
                        }
                        ad_c = d.v_rho;
                        for q in 0..3 {
                            bd_c[q] = 2.0 * d.v_gamma * g0[q];
                        }
                    } else {
                        integ += d.f_xc + d.v_rho * rd;
                        a0 += d.v_rho + d.f_rr * rd;
                        ad_c = d.v_rho;
                    }
                }

                if do_rp {
                    let rr = rhor[g];
                    if is_gga {
                        let gr = [grx[g], gry[g], grz[g]];
                        let gam_r = 2.0 * dot3(g0, gr);
                        let gr2 = dot3(gr, gr);
                        integ += 0.5
                            * (d.f_rr * rr * rr
                                + 2.0 * d.f_rg * rr * gam_r
                                + d.f_gg * gam_r * gam_r
                                + 2.0 * d.v_gamma * gr2);
                        let c_rho = 0.5
                            * (d.g_rrr * rr * rr
                                + 2.0 * d.g_rrg * rr * gam_r
                                + d.g_rgg * gam_r * gam_r
                                + 2.0 * d.f_rg * gr2);
                        let c_g0 = d.g_rrg * rr * rr
                            + 2.0 * d.g_rgg * rr * gam_r
                            + d.g_ggg * gam_r * gam_r
                            + 2.0 * d.f_gg * gr2;
                        let c_gr = 2.0 * (d.f_rg * rr + d.f_gg * gam_r);
                        a0 += c_rho;
                        for q in 0..3 {
                            b0[q] += c_g0 * g0[q] + c_gr * gr[q];
                        }
                        ar_c = d.f_rr * rr + d.f_rg * gam_r;
                        let r_g0_fac = 2.0 * (d.f_rg * rr + d.f_gg * gam_r);
                        for q in 0..3 {
                            br_c[q] = r_g0_fac * g0[q] + 2.0 * d.v_gamma * gr[q];
                        }
                    } else {
                        integ += 0.5 * d.f_rr * rr * rr;
                        a0 += 0.5 * d.g_rrr * rr * rr;
                        ar_c = d.f_rr * rr;
                    }
                }
            }

            becke_integrand[g] = integ;
            let w = gp.weight;
            if w.abs() > 1e-24 {
                any_weight = true;
                let c = -2.0 * w;
                w_a0[g] = c * a0;
                w_b0x[g] = c * b0[0];
                w_b0y[g] = c * b0[1];
                w_b0z[g] = c * b0[2];
                w_t0[g] = -w * d0_c;
                if do_gs {
                    w_ad[g] = c * ad_c;
                    w_bdx[g] = c * bd_c[0];
                    w_bdy[g] = c * bd_c[1];
                    w_bdz[g] = c * bd_c[2];
                    w_td[g] = -w * dd_c;
                }
                if do_rp {
                    w_ar[g] = c * ar_c;
                    w_brx[g] = c * br_c[0];
                    w_bry[g] = c * br_c[1];
                    w_brz[g] = c * br_c[2];
                    w_tr[g] = -w * dr_c;
                }
            }
        }

        if !any_active {
            return;
        }

        let mut sum_fx = [0.0f64; GXC_BATCH_SIZE];
        let mut sum_fy = [0.0f64; GXC_BATCH_SIZE];
        let mut sum_fz = [0.0f64; GXC_BATCH_SIZE];

        if any_weight {
            for r in 0..m {
                let row_atom = ao_atoms[r];
                let a_off = r * stride4;
                let h_off = r * b;
                let gx_r = &ao_4b[a_off + b..a_off + 2 * b];
                let gy_r = &ao_4b[a_off + 2 * b..a_off + 3 * b];
                let gz_r = &ao_4b[a_off + 3 * b..a_off + 4 * b];
                let hxx_r = &hxx[h_off..h_off + b];
                let hxy_r = &hxy[h_off..h_off + b];
                let hxz_r = &hxz[h_off..h_off + b];
                let hyy_r = &hyy[h_off..h_off + b];
                let hyz_r = &hyz[h_off..h_off + b];
                let hzz_r = &hzz[h_off..h_off + b];

                let s0_r = &t0_4b[a_off..a_off + b];
                let g0x_r = &t0_4b[a_off + b..a_off + 2 * b];
                let g0y_r = &t0_4b[a_off + 2 * b..a_off + 3 * b];
                let g0z_r = &t0_4b[a_off + 3 * b..a_off + 4 * b];

                let mut fx_row = 0.0f64;
                let mut fy_row = 0.0f64;
                let mut fz_row = 0.0f64;

                for g in 0..b {
                    let gx = gx_r[g];
                    let gy = gy_r[g];
                    let gz = gz_r[g];
                    let hx0 = hxx_r[g];
                    let hxy0 = hxy_r[g];
                    let hxz0 = hxz_r[g];
                    let hy0 = hyy_r[g];
                    let hyz0 = hyz_r[g];
                    let hz0 = hzz_r[g];

                    // P_0 contribution
                    let g0x_v = g0x_r[g];
                    let g0y_v = g0y_r[g];
                    let g0z_v = g0z_r[g];
                    let b0_g0 = w_b0x[g] * g0x_v + w_b0y[g] * g0y_v + w_b0z[g] * g0z_v;
                    let mut fx = (w_a0[g] * gx + w_b0x[g] * hx0 + w_b0y[g] * hxy0 + w_b0z[g] * hxz0)
                        * s0_r[g]
                        + gx * b0_g0;
                    let mut fy = (w_a0[g] * gy + w_b0x[g] * hxy0 + w_b0y[g] * hy0 + w_b0z[g] * hyz0)
                        * s0_r[g]
                        + gy * b0_g0;
                    let mut fz = (w_a0[g] * gz + w_b0x[g] * hxz0 + w_b0y[g] * hyz0 + w_b0z[g] * hz0)
                        * s0_r[g]
                        + gz * b0_g0;
                    if is_mgga {
                        let wt0 = w_t0[g];
                        fx += wt0 * (hx0 * g0x_v + hxy0 * g0y_v + hxz0 * g0z_v);
                        fy += wt0 * (hxy0 * g0x_v + hy0 * g0y_v + hyz0 * g0z_v);
                        fz += wt0 * (hxz0 * g0x_v + hyz0 * g0y_v + hz0 * g0z_v);
                    }

                    if include_gs_and_delta {
                        let sd = td_4b[a_off + g];
                        let gdx_v = td_4b[a_off + b + g];
                        let gdy_v = td_4b[a_off + 2 * b + g];
                        let gdz_v = td_4b[a_off + 3 * b + g];
                        let bd_gd = w_bdx[g] * gdx_v + w_bdy[g] * gdy_v + w_bdz[g] * gdz_v;
                        fx += (w_ad[g] * gx + w_bdx[g] * hx0 + w_bdy[g] * hxy0 + w_bdz[g] * hxz0)
                            * sd
                            + gx * bd_gd;
                        fy += (w_ad[g] * gy + w_bdx[g] * hxy0 + w_bdy[g] * hy0 + w_bdz[g] * hyz0)
                            * sd
                            + gy * bd_gd;
                        fz += (w_ad[g] * gz + w_bdx[g] * hxz0 + w_bdy[g] * hyz0 + w_bdz[g] * hz0)
                            * sd
                            + gz * bd_gd;
                        if is_mgga {
                            let wtd = w_td[g];
                            fx += wtd * (hx0 * gdx_v + hxy0 * gdy_v + hxz0 * gdz_v);
                            fy += wtd * (hxy0 * gdx_v + hy0 * gdy_v + hyz0 * gdz_v);
                            fz += wtd * (hxz0 * gdx_v + hyz0 * gdy_v + hz0 * gdz_v);
                        }
                    }

                    if include_r_plus {
                        let sr = tr_4b[a_off + g];
                        let grx_v = tr_4b[a_off + b + g];
                        let gry_v = tr_4b[a_off + 2 * b + g];
                        let grz_v = tr_4b[a_off + 3 * b + g];
                        let br_gr = w_brx[g] * grx_v + w_bry[g] * gry_v + w_brz[g] * grz_v;
                        fx += (w_ar[g] * gx + w_brx[g] * hx0 + w_bry[g] * hxy0 + w_brz[g] * hxz0)
                            * sr
                            + gx * br_gr;
                        fy += (w_ar[g] * gy + w_brx[g] * hxy0 + w_bry[g] * hy0 + w_brz[g] * hyz0)
                            * sr
                            + gy * br_gr;
                        fz += (w_ar[g] * gz + w_brx[g] * hxz0 + w_bry[g] * hyz0 + w_brz[g] * hz0)
                            * sr
                            + gz * br_gr;
                        if is_mgga {
                            let wtr = w_tr[g];
                            fx += wtr * (hx0 * grx_v + hxy0 * gry_v + hxz0 * grz_v);
                            fy += wtr * (hxy0 * grx_v + hy0 * gry_v + hyz0 * grz_v);
                            fz += wtr * (hxz0 * grx_v + hyz0 * gry_v + hz0 * grz_v);
                        }
                    }

                    fx_row += fx;
                    fy_row += fy;
                    fz_row += fz;
                    sum_fx[g] += fx;
                    sum_fy[g] += fy;
                    sum_fz[g] += fz;
                }

                local_grad[row_atom][0] += fx_row;
                local_grad[row_atom][1] += fy_row;
                local_grad[row_atom][2] += fz_row;
            }
        }

        for (g, gp) in pts.iter().enumerate() {
            if !active_pt[g] {
                continue;
            }
            let ha = gp.host_atom;
            if any_weight {
                local_grad[ha][0] -= sum_fx[g];
                local_grad[ha][1] -= sum_fy[g];
                local_grad[ha][2] -= sum_fz[g];
            }
            becke_weight_nuclear_gradient(
                mol,
                ha,
                gp.coords,
                gp.raw_weight,
                local_grad,
                becke_integrand[g],
            );
        }
    };

    if let Some((_, radial_min)) = grid.streaming {
        if grid.points.is_empty() {
            let tasks = grid.streaming_tasks();
            return tasks
                .into_par_iter()
                .fold(
                    || (vec![[0.0f64; 3]; n_atoms], Vec::with_capacity(2048)),
                    |(mut local_grad, mut buf), (atom_idx, rs, re)| {
                        buf.clear();
                        MolecularGrid::generate_task_points(
                            mol,
                            grid.level,
                            radial_min,
                            atom_idx,
                            rs,
                            re,
                            &mut buf,
                        );
                        for ch in buf.chunks(GXC_BATCH_SIZE) {
                            let refs: Vec<&GridPoint> = ch.iter().collect();
                            process_batch(&refs, &mut local_grad);
                        }
                        (local_grad, buf)
                    },
                )
                .map(|(g, _)| g)
                .reduce(
                    || vec![[0.0f64; 3]; n_atoms],
                    |mut ga, gb| {
                        for a in 0..n_atoms {
                            for q in 0..3 {
                                ga[a][q] += gb[a][q];
                            }
                        }
                        ga
                    },
                );
        }
    }

    let mut g_min = [f64::INFINITY; 3];
    let mut g_max = [-f64::INFINITY; 3];
    let mut active = Vec::with_capacity(grid.points.len());
    for (i, gp) in grid.points.iter().enumerate() {
        if gp.raw_weight.abs() < 1e-24 {
            continue;
        }
        active.push(i);
        for q in 0..3 {
            if gp.coords[q] < g_min[q] {
                g_min[q] = gp.coords[q];
            }
            if gp.coords[q] > g_max[q] {
                g_max[q] = gp.coords[q];
            }
        }
    }
    if active.is_empty() {
        return vec![[0.0; 3]; n_atoms];
    }
    let inv_span = std::array::from_fn(|q| {
        let span = g_max[q] - g_min[q];
        if span > 1e-12 {
            1023.0 / span
        } else {
            0.0
        }
    });
    let mut keyed: Vec<(u32, usize)> = active
        .into_iter()
        .map(|i| (gxc_morton_key_3d(grid.points[i].coords, g_min, inv_span), i))
        .collect();
    keyed.sort_unstable_by_key(|&(k, idx)| (k, idx));
    let sorted: Vec<usize> = keyed.into_iter().map(|(_, idx)| idx).collect();

    sorted
        .par_chunks(GXC_BATCH_SIZE)
        .fold(
            || vec![[0.0f64; 3]; n_atoms],
            |mut local_grad, idxs| {
                let refs: Vec<&GridPoint> = idxs.iter().map(|&i| &grid.points[i]).collect();
                process_batch(&refs, &mut local_grad);
                local_grad
            },
        )
        .reduce(
            || vec![[0.0f64; 3]; n_atoms],
            |mut ga, gb| {
                for a in 0..n_atoms {
                    for q in 0..3 {
                        ga[a][q] += gb[a][q];
                    }
                }
                ga
            },
        )
}

#[inline]
fn clean_finite(v: f64) -> f64 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

/// Evaluates `eval_xc_spin_mgga_hd3` along `(u0 + (e1 + e2) * du + e3 * e_var)` for 10 linear
/// spin-polarized grid fields `(ra, gax, gay, gaz, ta, rb, gbx, gby, gbz, tb)`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_spin_field_hd3(
    func: XcFunctional,
    is_gga: bool,
    is_mgga: bool,
    active_a: bool,
    active_b: bool,
    u0: &[f64; 10],
    du: &[f64; 10],
    var_idx: Option<usize>,
) -> HyperDual3 {
    let mk = |idx: usize, act: bool| -> HyperDual3 {
        if !act {
            return HyperDual3::constant_val(0.0);
        }
        let e3 = if var_idx == Some(idx) { 1.0 } else { 0.0 };
        HyperDual3::new(u0[idx], du[idx], du[idx], e3)
    };
    let ra = mk(0, active_a);
    let rb = mk(5, active_b);
    let (gaa, gab, gbb) = if is_gga {
        let gax = mk(1, active_a);
        let gay = mk(2, active_a);
        let gaz = mk(3, active_a);
        let gbx = mk(6, active_b);
        let gby = mk(7, active_b);
        let gbz = mk(8, active_b);
        (
            gax * gax + gay * gay + gaz * gaz,
            gax * gbx + gay * gby + gaz * gbz,
            gbx * gbx + gby * gby + gbz * gbz,
        )
    } else {
        (
            HyperDual3::constant_val(0.0),
            HyperDual3::constant_val(0.0),
            HyperDual3::constant_val(0.0),
        )
    };
    let (ta, tb) = if is_mgga {
        (mk(4, active_a), mk(9, active_b))
    } else {
        (HyperDual3::constant_val(0.0), HyperDual3::constant_val(0.0))
    };
    eval_xc_spin_mgga_hd3(func, ra, rb, gaa, gab, gbb, ta, tb)
}

/// Evaluates the spin-polarized 3rd-order XC kernel contraction matrix pair
/// `(V^{g_xc, alpha}, V^{g_xc, beta})` defined by:
/// $$V^{g_{\text{xc}}, \sigma}_{\mu\nu} = \frac{\partial}{\partial P^\sigma_{0,\mu\nu}}
///   \left[ \frac{1}{2} \left.\frac{d^2}{d\lambda^2}
///   E_{\text{xc}}(P_0^\alpha + \lambda \tilde{R}^\alpha,\; P_0^\beta + \lambda \tilde{R}^\beta)\right|_{\lambda=0} \right]$$
///
/// - For **closed-shell Triplet**: pass `p0_a = p0_b = 0.5 * P_0`, `r_tilde_a = +R^+`, `r_tilde_b = -R^+`;
///   then $V^{g_{\text{xc}},\text{RKS}} = \frac{1}{2}(V^{g_{\text{xc}},\alpha} + V^{g_{\text{xc}},\beta})$.
/// - For **open-shell UKS**: pass `(p0_a, p0_b)` and `(sqrt(2) * R^{+a}, sqrt(2) * R^{+b})`.
pub fn eval_gxc_matrix_spin(
    basis: &BasisSet,
    grid: &MolecularGrid,
    func: XcFunctional,
    p0_a: &Matrix2D,
    p0_b: &Matrix2D,
    r_tilde_a: &Matrix2D,
    r_tilde_b: &Matrix2D,
) -> (Matrix2D, Matrix2D) {
    let n = basis.n_ao;
    if n == 0 || (grid.points.is_empty() && grid.streaming.is_none()) {
        return (Matrix2D::zeros(n, n), Matrix2D::zeros(n, n));
    }
    let shells = PrecomputedAoShell::from_basis(basis);
    let is_gga = func.is_gga();
    let is_mgga = func.is_meta_gga();
    let p0a_s = &p0_a.data;
    let p0b_s = &p0_b.data;
    let ra_s = &r_tilde_a.data;
    let rb_s = &r_tilde_b.data;

    let process_batch = |pts: &[&GridPoint], va_loc: &mut [f64], vb_loc: &mut [f64]| {
        let b = pts.len();
        if b == 0 {
            return;
        }
        let mut min_c = [f64::INFINITY; 3];
        let mut max_c = [-f64::INFINITY; 3];
        for gp in pts {
            for q in 0..3 {
                min_c[q] = min_c[q].min(gp.coords[q]);
                max_c[q] = max_c[q].max(gp.coords[q]);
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
        let mut cand_shells: Vec<&PrecomputedAoShell> = Vec::with_capacity(shells.len());
        let mut ao_indices: Vec<usize> = Vec::with_capacity(n);
        for sh in &shells {
            let d2 = (sh.center[0] - center[0]).powi(2)
                + (sh.center[1] - center[1]).powi(2)
                + (sh.center[2] - center[2]).powi(2);
            let thresh = r_box + sh.r_cutoff;
            if d2 <= thresh * thresh {
                cand_shells.push(sh);
                for ic in 0..sh.n_functions() {
                    ao_indices.push(sh.ao_offset + ic);
                }
            }
        }
        let m = ao_indices.len();
        if m == 0 {
            return;
        }
        let coords: Vec<[f64; 3]> = pts.iter().map(|p| p.coords).collect();
        let mb = m * b;
        let mm = m * m;
        let mut phi = vec![0.0f64; mb];
        let mut dphi_x = if is_gga { vec![0.0f64; mb] } else { Vec::new() };
        let mut dphi_y = if is_gga { vec![0.0f64; mb] } else { Vec::new() };
        let mut dphi_z = if is_gga { vec![0.0f64; mb] } else { Vec::new() };
        if is_gga {
            eval_shells_grad_batch_into(
                &cand_shells,
                &coords,
                &mut phi,
                Some(&mut dphi_x),
                Some(&mut dphi_y),
                Some(&mut dphi_z),
            );
        } else {
            eval_shells_grad_batch_into(&cand_shells, &coords, &mut phi, None, None, None);
        }

        let extract_sub = |src: &[f64]| -> Vec<f64> {
            let mut sub = vec![0.0f64; mm];
            for (i, &mu) in ao_indices.iter().enumerate() {
                let row = &src[mu * n..(mu + 1) * n];
                let dst = &mut sub[i * m..(i + 1) * m];
                for (j, &nu) in ao_indices.iter().enumerate() {
                    dst[j] = row[nu];
                }
            }
            sub
        };
        let eval_fields = |sub: &[f64]| -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
            let mut t = vec![0.0f64; mb];
            gemm_nn_into(m, b, m, sub, &phi, &mut t);
            let mut rho = vec![0.0f64; b];
            let mut gx = if is_gga { vec![0.0f64; b] } else { Vec::new() };
            let mut gy = if is_gga { vec![0.0f64; b] } else { Vec::new() };
            let mut gz = if is_gga { vec![0.0f64; b] } else { Vec::new() };
            for i in 0..m {
                let off = i * b;
                let p_r = &phi[off..off + b];
                let t_r = &t[off..off + b];
                if is_gga {
                    let dx_r = &dphi_x[off..off + b];
                    let dy_r = &dphi_y[off..off + b];
                    let dz_r = &dphi_z[off..off + b];
                    for g in 0..b {
                        let s = t_r[g];
                        rho[g] += p_r[g] * s;
                        gx[g] += 2.0 * dx_r[g] * s;
                        gy[g] += 2.0 * dy_r[g] * s;
                        gz[g] += 2.0 * dz_r[g] * s;
                    }
                } else {
                    for g in 0..b {
                        rho[g] += p_r[g] * t_r[g];
                    }
                }
            }
            let mut tau = if is_mgga { vec![0.0f64; b] } else { Vec::new() };
            if is_mgga {
                let mut tx = vec![0.0f64; mb];
                let mut ty = vec![0.0f64; mb];
                let mut tz = vec![0.0f64; mb];
                gemm_nn_into(m, b, m, sub, &dphi_x, &mut tx);
                gemm_nn_into(m, b, m, sub, &dphi_y, &mut ty);
                gemm_nn_into(m, b, m, sub, &dphi_z, &mut tz);
                for i in 0..m {
                    let off = i * b;
                    for g in 0..b {
                        tau[g] += 0.5
                            * (tx[off + g] * dphi_x[off + g]
                                + ty[off + g] * dphi_y[off + g]
                                + tz[off + g] * dphi_z[off + g]);
                    }
                }
            }
            (rho, gx, gy, gz, tau)
        };

        let (ra0, g0ax, g0ay, g0az, t0a) = eval_fields(&extract_sub(p0a_s));
        let (rb0, g0bx, g0by, g0bz, t0b) = eval_fields(&extract_sub(p0b_s));
        let (rar, grax, gray, graz, tra) = eval_fields(&extract_sub(ra_s));
        let (rbr, grbx, grby, grbz, trb) = eval_fields(&extract_sub(rb_s));

        let mut h_cra = vec![0.0f64; b];
        let mut w_cax = vec![0.0f64; b];
        let mut w_cay = vec![0.0f64; b];
        let mut w_caz = vec![0.0f64; b];
        let mut q_cta = if is_mgga { vec![0.0f64; b] } else { Vec::new() };

        let mut h_crb = vec![0.0f64; b];
        let mut w_cbx = vec![0.0f64; b];
        let mut w_cby = vec![0.0f64; b];
        let mut w_cbz = vec![0.0f64; b];
        let mut q_ctb = if is_mgga { vec![0.0f64; b] } else { Vec::new() };

        let mut any_active = false;
        for (g, gp) in pts.iter().enumerate() {
            let w = gp.weight;
            if w.abs() < 1e-24 {
                continue;
            }
            let rap = ra0[g].max(0.0);
            let rbp = rb0[g].max(0.0);
            let rho = rap + rbp;
            if rho < UKS_FXC_RHO_CUTOFF {
                continue;
            }
            let one_m_z = 2.0 * rap.min(rbp) / rho;
            let act_a = rap >= UKS_FXC_RHO_CUTOFF && (rap >= rbp || one_m_z >= 1e-7);
            let act_b = rbp >= UKS_FXC_RHO_CUTOFF && (rbp >= rap || one_m_z >= 1e-7);
            if !act_a && !act_b {
                continue;
            }
            any_active = true;
            let u0 = [
                rap,
                if is_gga { g0ax[g] } else { 0.0 },
                if is_gga { g0ay[g] } else { 0.0 },
                if is_gga { g0az[g] } else { 0.0 },
                if is_mgga { t0a[g].max(0.0) } else { 0.0 },
                rbp,
                if is_gga { g0bx[g] } else { 0.0 },
                if is_gga { g0by[g] } else { 0.0 },
                if is_gga { g0bz[g] } else { 0.0 },
                if is_mgga { t0b[g].max(0.0) } else { 0.0 },
            ];
            let du = [
                rar[g],
                if is_gga { grax[g] } else { 0.0 },
                if is_gga { gray[g] } else { 0.0 },
                if is_gga { graz[g] } else { 0.0 },
                if is_mgga { tra[g] } else { 0.0 },
                rbr[g],
                if is_gga { grbx[g] } else { 0.0 },
                if is_gga { grby[g] } else { 0.0 },
                if is_gga { grbz[g] } else { 0.0 },
                if is_mgga { trb[g] } else { 0.0 },
            ];
            let g3 = |idx: usize| -> f64 {
                0.5 * clean_finite(
                    eval_spin_field_hd3(func, is_gga, is_mgga, act_a, act_b, &u0, &du, Some(idx))
                        .v123,
                )
            };
            if act_a {
                h_cra[g] = 0.5 * w * g3(0);
                if is_gga {
                    w_cax[g] = w * g3(1);
                    w_cay[g] = w * g3(2);
                    w_caz[g] = w * g3(3);
                }
                if is_mgga {
                    q_cta[g] = 0.25 * w * g3(4);
                }
            }
            if act_b {
                h_crb[g] = 0.5 * w * g3(5);
                if is_gga {
                    w_cbx[g] = w * g3(6);
                    w_cby[g] = w * g3(7);
                    w_cbz[g] = w * g3(8);
                }
                if is_mgga {
                    q_ctb[g] = 0.25 * w * g3(9);
                }
            }
        }
        if !any_active {
            return;
        }

        let accum_spin =
            |h_cr: &[f64], w_cx: &[f64], w_cy: &[f64], w_cz: &[f64], q_ct: &[f64], v_loc: &mut [f64]| {
                let mut z = vec![0.0f64; mb];
                for i in 0..m {
                    let off = i * b;
                    let p_row = &phi[off..off + b];
                    let z_row = &mut z[off..off + b];
                    if is_gga {
                        let dx_row = &dphi_x[off..off + b];
                        let dy_row = &dphi_y[off..off + b];
                        let dz_row = &dphi_z[off..off + b];
                        for g in 0..b {
                            z_row[g] = h_cr[g] * p_row[g]
                                + w_cx[g] * dx_row[g]
                                + w_cy[g] * dy_row[g]
                                + w_cz[g] * dz_row[g];
                        }
                    } else {
                        for g in 0..b {
                            z_row[g] = h_cr[g] * p_row[g];
                        }
                    }
                }
                let mut v_sub = vec![0.0f64; mm];
                gemm_nt_into(m, m, b, &z, &phi, &mut v_sub);
                if is_mgga {
                    let mut z_ax = vec![0.0f64; mb];
                    let mut v_tau = vec![0.0f64; mm];
                    for d_ax in [&dphi_x, &dphi_y, &dphi_z] {
                        for i in 0..m {
                            let off = i * b;
                            for g in 0..b {
                                z_ax[off + g] = q_ct[g] * d_ax[off + g];
                            }
                        }
                        gemm_nt_into(m, m, b, &z_ax, d_ax, &mut v_tau);
                        for k in 0..mm {
                            v_sub[k] += v_tau[k];
                        }
                    }
                }
                for i in 0..m {
                    let mu = ao_indices[i];
                    let row_out = &mut v_loc[mu * n..(mu + 1) * n];
                    let vi = i * m;
                    for j in 0..=i {
                        let nu = ao_indices[j];
                        row_out[nu] += v_sub[vi + j] + v_sub[j * m + i];
                    }
                }
            };
        accum_spin(&h_cra, &w_cax, &w_cay, &w_caz, &q_cta, va_loc);
        accum_spin(&h_crb, &w_cbx, &w_cby, &w_cbz, &q_ctb, vb_loc);
    };

    let nn = n * n;
    let (low_a, low_b) = if let Some((ref mol, radial_min)) = grid.streaming {
        if grid.points.is_empty() {
            let tasks = grid.streaming_tasks();
            tasks
                .into_par_iter()
                .fold(
                    || (vec![0.0f64; nn], vec![0.0f64; nn], Vec::with_capacity(2048)),
                    |(mut va, mut vb, mut buf), (atom_idx, rs, re)| {
                        buf.clear();
                        MolecularGrid::generate_task_points(
                            mol,
                            grid.level,
                            radial_min,
                            atom_idx,
                            rs,
                            re,
                            &mut buf,
                        );
                        for ch in buf.chunks(GXC_BATCH_SIZE) {
                            let refs: Vec<&GridPoint> = ch.iter().collect();
                            process_batch(&refs, &mut va, &mut vb);
                        }
                        (va, vb, buf)
                    },
                )
                .map(|(va, vb, _)| (va, vb))
                .reduce(
                    || (vec![0.0f64; nn], vec![0.0f64; nn]),
                    |(mut a1, mut b1), (a2, b2)| {
                        for k in 0..nn {
                            a1[k] += a2[k];
                            b1[k] += b2[k];
                        }
                        (a1, b1)
                    },
                )
        } else {
            (vec![0.0f64; nn], vec![0.0f64; nn])
        }
    } else {
        let mut g_min = [f64::INFINITY; 3];
        let mut g_max = [-f64::INFINITY; 3];
        let mut active = Vec::with_capacity(grid.points.len());
        for (i, gp) in grid.points.iter().enumerate() {
            if gp.weight.abs() < 1e-24 {
                continue;
            }
            active.push(i);
            for q in 0..3 {
                g_min[q] = g_min[q].min(gp.coords[q]);
                g_max[q] = g_max[q].max(gp.coords[q]);
            }
        }
        if active.is_empty() {
            return (Matrix2D::zeros(n, n), Matrix2D::zeros(n, n));
        }
        let inv_span = std::array::from_fn(|q| {
            let span = g_max[q] - g_min[q];
            if span > 1e-12 {
                1023.0 / span
            } else {
                0.0
            }
        });
        let mut keyed: Vec<(u32, usize)> = active
            .into_iter()
            .map(|i| (gxc_morton_key_3d(grid.points[i].coords, g_min, inv_span), i))
            .collect();
        keyed.sort_unstable_by_key(|&(k, i)| (k, i));
        let sorted: Vec<usize> = keyed.into_iter().map(|(_, i)| i).collect();
        sorted
            .par_chunks(GXC_BATCH_SIZE)
            .fold(
                || (vec![0.0f64; nn], vec![0.0f64; nn]),
                |(mut va, mut vb), idxs| {
                    let refs: Vec<&GridPoint> = idxs.iter().map(|&i| &grid.points[i]).collect();
                    process_batch(&refs, &mut va, &mut vb);
                    (va, vb)
                },
            )
            .reduce(
                || (vec![0.0f64; nn], vec![0.0f64; nn]),
                |(mut a1, mut b1), (a2, b2)| {
                    for k in 0..nn {
                        a1[k] += a2[k];
                        b1[k] += b2[k];
                    }
                    (a1, b1)
                },
            )
    };

    let mut out_a = Matrix2D::zeros(n, n);
    let mut out_b = Matrix2D::zeros(n, n);
    for i in 0..n {
        for j in 0..=i {
            let va = low_a[i * n + j];
            let vb = low_b[i * n + j];
            out_a.set(i, j, va);
            out_a.set(j, i, va);
            out_b.set(i, j, vb);
            out_b.set(j, i, vb);
        }
    }
    (out_a, out_b)
}

/// Evaluates the complete spin-polarized TD-DFT XC nuclear gradient:
///
/// $$\nabla_{\mathbf{R}} \left[ E_{\text{xc}}(P_0^\alpha, P_0^\beta)
/// + \sum_\sigma \operatorname{Tr}(P_\Delta^\sigma V^{\text{xc}}_\sigma(P_0))
/// + \frac{1}{2} \left.\frac{d^2}{d\lambda^2} E_{\text{xc}}(P_0^\alpha + \lambda \tilde{R}^\alpha,\; P_0^\beta + \lambda \tilde{R}^\beta)\right|_{\lambda=0} \right]$$
///
/// including explicit AO derivative, host-atom grid translation, and Becke weight nuclear gradients.
#[allow(clippy::too_many_arguments)]
pub fn tddft_xc_nuclear_gradient_spin(
    mol: &Molecule,
    basis: &BasisSet,
    grid_scf: &MolecularGrid,
    grid_td: Option<&MolecularGrid>,
    func: XcFunctional,
    p0_a: &Matrix2D,
    p0_b: &Matrix2D,
    p_delta_a: &Matrix2D,
    p_delta_b: &Matrix2D,
    r_tilde_a: &Matrix2D,
    r_tilde_b: &Matrix2D,
) -> Vec<[f64; 3]> {
    let n_atoms = mol.atoms.len();
    let n = basis.n_ao;
    if n_atoms <= 1 || n == 0 {
        return vec![[0.0; 3]; n_atoms];
    }
    let shells = PrecomputedAoShell::from_basis(basis);
    if let Some(g_td) = grid_td {
        let g1 = tddft_xc_grad_spin_pass(
            mol, n, &shells, grid_scf, func, p0_a, p0_b, p_delta_a, p_delta_b, r_tilde_a, r_tilde_b, true, false,
        );
        let g2 = tddft_xc_grad_spin_pass(
            mol, n, &shells, g_td, func, p0_a, p0_b, p_delta_a, p_delta_b, r_tilde_a, r_tilde_b, false, true,
        );
        let mut tot = g1;
        for a in 0..n_atoms {
            for q in 0..3 {
                tot[a][q] += g2[a][q];
            }
        }
        tot
    } else {
        tddft_xc_grad_spin_pass(
            mol, n, &shells, grid_scf, func, p0_a, p0_b, p_delta_a, p_delta_b, r_tilde_a, r_tilde_b, true, true,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn tddft_xc_grad_spin_pass(
    mol: &Molecule,
    n: usize,
    shells: &[PrecomputedAoShell],
    grid: &MolecularGrid,
    func: XcFunctional,
    p0_a: &Matrix2D,
    p0_b: &Matrix2D,
    p_delta_a: &Matrix2D,
    p_delta_b: &Matrix2D,
    r_tilde_a: &Matrix2D,
    r_tilde_b: &Matrix2D,
    include_gs_and_delta: bool,
    include_r_plus: bool,
) -> Vec<[f64; 3]> {
    let n_atoms = mol.atoms.len();
    if grid.points.is_empty() && grid.streaming.is_none() {
        return vec![[0.0; 3]; n_atoms];
    }
    let is_gga = func.is_gga();
    let is_mgga = func.is_meta_gga();

    let process_batch = |pts: &[&GridPoint], local_grad: &mut [[f64; 3]]| {
        let b = pts.len();
        if b == 0 {
            return;
        }
        let mut min_c = [f64::INFINITY; 3];
        let mut max_c = [-f64::INFINITY; 3];
        for gp in pts {
            for q in 0..3 {
                min_c[q] = min_c[q].min(gp.coords[q]);
                max_c[q] = max_c[q].max(gp.coords[q]);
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
        let mut cand_shells: Vec<&PrecomputedAoShell> = Vec::with_capacity(shells.len());
        let mut ao_indices: Vec<usize> = Vec::with_capacity(n);
        let mut ao_atoms: Vec<usize> = Vec::with_capacity(n);
        for sh in shells {
            let d2 = (sh.center[0] - center[0]).powi(2)
                + (sh.center[1] - center[1]).powi(2)
                + (sh.center[2] - center[2]).powi(2);
            let thresh = r_box + sh.r_cutoff;
            if d2 <= thresh * thresh {
                cand_shells.push(sh);
                for ic in 0..sh.n_functions() {
                    ao_indices.push(sh.ao_offset + ic);
                    ao_atoms.push(sh.atom_index);
                }
            }
        }
        let m = ao_indices.len();
        if m == 0 {
            return;
        }
        let coords: Vec<[f64; 3]> = pts.iter().map(|p| p.coords).collect();
        let stride4 = 4 * b;
        let m4b = m * stride4;
        let mb = m * b;
        let mm = m * m;

        let mut ao_4b = vec![0.0f64; m4b];
        let mut hxx = vec![0.0f64; mb];
        let mut hxy = vec![0.0f64; mb];
        let mut hxz = vec![0.0f64; mb];
        let mut hyy = vec![0.0f64; mb];
        let mut hyz = vec![0.0f64; mb];
        let mut hzz = vec![0.0f64; mb];
        eval_shells_hess_batch_into(
            &cand_shells,
            &coords,
            &mut ao_4b,
            &mut hxx,
            &mut hxy,
            &mut hxz,
            &mut hyy,
            &mut hyz,
            &mut hzz,
        );

        let build_t4b = |mat: &Matrix2D| -> Vec<f64> {
            let mut sub = vec![0.0f64; mm];
            for (i, &mu) in ao_indices.iter().enumerate() {
                let src = &mat.data[mu * n..(mu + 1) * n];
                let dst = &mut sub[i * m..(i + 1) * m];
                for (j, &nu) in ao_indices.iter().enumerate() {
                    dst[j] = src[nu];
                }
            }
            let mut t4b = vec![0.0f64; m4b];
            gemm_nn_into(m, stride4, m, &sub, &ao_4b, &mut t4b);
            t4b
        };
        let reduce_fields = |t4b: &[f64]| -> ([f64; GXC_BATCH_SIZE], [[f64; 3]; GXC_BATCH_SIZE], [f64; GXC_BATCH_SIZE]) {
            let mut rho = [0.0f64; GXC_BATCH_SIZE];
            let mut gr = [[0.0f64; 3]; GXC_BATCH_SIZE];
            let mut tau = [0.0f64; GXC_BATCH_SIZE];
            for r in 0..m {
                let a_off = r * stride4;
                let phi_r = &ao_4b[a_off..a_off + b];
                let gx_r = &ao_4b[a_off + b..a_off + 2 * b];
                let gy_r = &ao_4b[a_off + 2 * b..a_off + 3 * b];
                let gz_r = &ao_4b[a_off + 3 * b..a_off + 4 * b];
                let s_r = &t4b[a_off..a_off + b];
                let tx_r = &t4b[a_off + b..a_off + 2 * b];
                let ty_r = &t4b[a_off + 2 * b..a_off + 3 * b];
                let tz_r = &t4b[a_off + 3 * b..a_off + 4 * b];
                for g in 0..b {
                    let s = s_r[g];
                    rho[g] += phi_r[g] * s;
                    if is_gga {
                        gr[g][0] += 2.0 * gx_r[g] * s;
                        gr[g][1] += 2.0 * gy_r[g] * s;
                        gr[g][2] += 2.0 * gz_r[g] * s;
                    }
                    if is_mgga {
                        tau[g] += 0.5 * (gx_r[g] * tx_r[g] + gy_r[g] * ty_r[g] + gz_r[g] * tz_r[g]);
                    }
                }
            }
            (rho, gr, tau)
        };

        let t0a_4b = build_t4b(p0_a);
        let t0b_4b = build_t4b(p0_b);
        let (ra0, g0a, t0a) = reduce_fields(&t0a_4b);
        let (rb0, g0b, t0b) = reduce_fields(&t0b_4b);

        let (tda_4b, tdb_4b, rad, gda, tda, rbd, gdb, tdb) = if include_gs_and_delta {
            let da = build_t4b(p_delta_a);
            let db = build_t4b(p_delta_b);
            let (ra_d, ga_d, ta_d) = reduce_fields(&da);
            let (rb_d, gb_d, tb_d) = reduce_fields(&db);
            (da, db, ra_d, ga_d, ta_d, rb_d, gb_d, tb_d)
        } else {
            (
                Vec::new(),
                Vec::new(),
                [0.0; GXC_BATCH_SIZE],
                [[0.0; 3]; GXC_BATCH_SIZE],
                [0.0; GXC_BATCH_SIZE],
                [0.0; GXC_BATCH_SIZE],
                [[0.0; 3]; GXC_BATCH_SIZE],
                [0.0; GXC_BATCH_SIZE],
            )
        };
        let (tra_4b, trb_4b, rar, gra, tra, rbr, grb, trb) = if include_r_plus {
            let ra_t = build_t4b(r_tilde_a);
            let rb_t = build_t4b(r_tilde_b);
            let (ra_r, ga_r, ta_r) = reduce_fields(&ra_t);
            let (rb_r, gb_r, tb_r) = reduce_fields(&rb_t);
            (ra_t, rb_t, ra_r, ga_r, ta_r, rb_r, gb_r, tb_r)
        } else {
            (
                Vec::new(),
                Vec::new(),
                [0.0; GXC_BATCH_SIZE],
                [[0.0; 3]; GXC_BATCH_SIZE],
                [0.0; GXC_BATCH_SIZE],
                [0.0; GXC_BATCH_SIZE],
                [[0.0; 3]; GXC_BATCH_SIZE],
                [0.0; GXC_BATCH_SIZE],
            )
        };

        // 6 matrix channels: 0=P0a, 1=P0b, 2=Pda, 3=Pdb, 4=Ra, 5=Rb
        // Each channel has [w_a, w_bx, w_by, w_bz, w_t]
        let mut coeffs = [[[0.0f64; 5]; 6]; GXC_BATCH_SIZE];
        let mut active_pt = [false; GXC_BATCH_SIZE];
        let mut becke_integrand = [0.0f64; GXC_BATCH_SIZE];
        let mut any_active = false;
        let mut any_weight = false;

        for (g, gp) in pts.iter().enumerate() {
            let rap = ra0[g].max(0.0);
            let rbp = rb0[g].max(0.0);
            let rho = rap + rbp;
            let one_m_z = if rho > 0.0 {
                2.0 * rap.min(rbp) / rho
            } else {
                0.0
            };
            let act_a_fxc =
                rho >= UKS_FXC_RHO_CUTOFF && rap >= UKS_FXC_RHO_CUTOFF && (rap >= rbp || one_m_z >= 1e-7);
            let act_b_fxc =
                rho >= UKS_FXC_RHO_CUTOFF && rbp >= UKS_FXC_RHO_CUTOFF && (rbp >= rap || one_m_z >= 1e-7);
            let do_gs = include_gs_and_delta && rho >= VXC_GRAD_RHO_CUTOFF;
            let do_rp = include_r_plus && (act_a_fxc || act_b_fxc);
            if !do_gs && !do_rp {
                continue;
            }
            any_active = true;
            active_pt[g] = true;

            let u0 = [
                rap,
                if is_gga { g0a[g][0] } else { 0.0 },
                if is_gga { g0a[g][1] } else { 0.0 },
                if is_gga { g0a[g][2] } else { 0.0 },
                if is_mgga { t0a[g].max(0.0) } else { 0.0 },
                rbp,
                if is_gga { g0b[g][0] } else { 0.0 },
                if is_gga { g0b[g][1] } else { 0.0 },
                if is_gga { g0b[g][2] } else { 0.0 },
                if is_mgga { t0b[g].max(0.0) } else { 0.0 },
            ];
            let mut integ = 0.0;
            // Partials [ra, gx, gy, gz, tau] for each of the 6 channels
            let mut ch_p = [[0.0f64; 5]; 6];

            if do_gs {
                let act_a_vxc = rap >= RHO_CUTOFF || (rap > 0.0 && one_m_z >= 1e-10);
                let act_b_vxc = rbp >= RHO_CUTOFF || (rbp > 0.0 && one_m_z >= 1e-10);
                let du_zero = [0.0f64; 10];
                let f0 = clean_finite(
                    eval_spin_field_hd3(func, is_gga, is_mgga, act_a_vxc, act_b_vxc, &u0, &du_zero, None).v0,
                );
                let du_d = [
                    rad[g],
                    if is_gga { gda[g][0] } else { 0.0 },
                    if is_gga { gda[g][1] } else { 0.0 },
                    if is_gga { gda[g][2] } else { 0.0 },
                    if is_mgga { tda[g] } else { 0.0 },
                    rbd[g],
                    if is_gga { gdb[g][0] } else { 0.0 },
                    if is_gga { gdb[g][1] } else { 0.0 },
                    if is_gga { gdb[g][2] } else { 0.0 },
                    if is_mgga { tdb[g] } else { 0.0 },
                ];
                let mut df_delta = 0.0;
                for k in 0..10 {
                    let is_b = k >= 5;
                    let sub_k = k % 5;
                    if (!is_gga && (1..=3).contains(&sub_k)) || (!is_mgga && sub_k == 4) {
                        continue;
                    }
                    let act_v = if is_b { act_b_vxc } else { act_a_vxc };
                    if !act_v {
                        continue;
                    }
                    let v1 = clean_finite(
                        eval_spin_field_hd3(
                            func,
                            is_gga,
                            is_mgga,
                            act_a_vxc,
                            act_b_vxc,
                            &u0,
                            &du_zero,
                            Some(k),
                        )
                        .v3,
                    );
                    df_delta += v1 * du_d[k];
                    // P0 first derivative (from E_xc(P0)) + P_delta first derivative (from Tr(P_delta V_xc))
                    let c0 = if is_b { 1 } else { 0 };
                    let cd = if is_b { 3 } else { 2 };
                    ch_p[c0][sub_k] += v1;
                    ch_p[cd][sub_k] += v1;

                    // Second derivative from Tr(P_delta V_xc(P0)) wrt P0 (guarded by fxc spin thresholds)
                    let act_f = if is_b { act_b_fxc } else { act_a_fxc };
                    if act_f {
                        let v2 = clean_finite(
                            eval_spin_field_hd3(
                                func,
                                is_gga,
                                is_mgga,
                                act_a_fxc,
                                act_b_fxc,
                                &u0,
                                &du_d,
                                Some(k),
                            )
                            .v13,
                        );
                        ch_p[c0][sub_k] += v2;
                    }
                }
                integ += f0 + df_delta;
            }

            if do_rp {
                let du_r = [
                    rar[g],
                    if is_gga { gra[g][0] } else { 0.0 },
                    if is_gga { gra[g][1] } else { 0.0 },
                    if is_gga { gra[g][2] } else { 0.0 },
                    if is_mgga { tra[g] } else { 0.0 },
                    rbr[g],
                    if is_gga { grb[g][0] } else { 0.0 },
                    if is_gga { grb[g][1] } else { 0.0 },
                    if is_gga { grb[g][2] } else { 0.0 },
                    if is_mgga { trb[g] } else { 0.0 },
                ];
                let base_r =
                    eval_spin_field_hd3(func, is_gga, is_mgga, act_a_fxc, act_b_fxc, &u0, &du_r, None);
                integ += 0.5 * clean_finite(base_r.v12);
                for k in 0..10 {
                    let is_b = k >= 5;
                    let sub_k = k % 5;
                    if (!is_gga && (1..=3).contains(&sub_k)) || (!is_mgga && sub_k == 4) {
                        continue;
                    }
                    let act_f = if is_b { act_b_fxc } else { act_a_fxc };
                    if !act_f {
                        continue;
                    }
                    let hd = eval_spin_field_hd3(
                        func,
                        is_gga,
                        is_mgga,
                        act_a_fxc,
                        act_b_fxc,
                        &u0,
                        &du_r,
                        Some(k),
                    );
                    let c0 = if is_b { 1 } else { 0 };
                    let cr = if is_b { 5 } else { 4 };
                    ch_p[c0][sub_k] += 0.5 * clean_finite(hd.v123);
                    ch_p[cr][sub_k] += clean_finite(hd.v13);
                }
            }

            becke_integrand[g] = integ;
            let w = gp.weight;
            if w.abs() > 1e-24 {
                any_weight = true;
                let c2 = -2.0 * w;
                for ch in 0..6 {
                    coeffs[g][ch] = [
                        c2 * ch_p[ch][0],
                        c2 * ch_p[ch][1],
                        c2 * ch_p[ch][2],
                        c2 * ch_p[ch][3],
                        -w * ch_p[ch][4],
                    ];
                }
            }
        }

        if !any_active {
            return;
        }

        let mut sum_fx = [0.0f64; GXC_BATCH_SIZE];
        let mut sum_fy = [0.0f64; GXC_BATCH_SIZE];
        let mut sum_fz = [0.0f64; GXC_BATCH_SIZE];

        if any_weight {
            let active_channels: &[(usize, &[f64])] = match (include_gs_and_delta, include_r_plus) {
                (true, true) => &[
                    (0, &t0a_4b),
                    (1, &t0b_4b),
                    (2, &tda_4b),
                    (3, &tdb_4b),
                    (4, &tra_4b),
                    (5, &trb_4b),
                ],
                (true, false) => &[(0, &t0a_4b), (1, &t0b_4b), (2, &tda_4b), (3, &tdb_4b)],
                (false, true) => &[(0, &t0a_4b), (1, &t0b_4b), (4, &tra_4b), (5, &trb_4b)],
                (false, false) => &[],
            };
            for r in 0..m {
                let row_atom = ao_atoms[r];
                let a_off = r * stride4;
                let h_off = r * b;
                let gx_r = &ao_4b[a_off + b..a_off + 2 * b];
                let gy_r = &ao_4b[a_off + 2 * b..a_off + 3 * b];
                let gz_r = &ao_4b[a_off + 3 * b..a_off + 4 * b];
                let hxx_r = &hxx[h_off..h_off + b];
                let hxy_r = &hxy[h_off..h_off + b];
                let hxz_r = &hxz[h_off..h_off + b];
                let hyy_r = &hyy[h_off..h_off + b];
                let hyz_r = &hyz[h_off..h_off + b];
                let hzz_r = &hzz[h_off..h_off + b];

                let mut fx_row = 0.0f64;
                let mut fy_row = 0.0f64;
                let mut fz_row = 0.0f64;

                for &(ch_idx, t_ch) in active_channels {
                    let s_r = &t_ch[a_off..a_off + b];
                    let tx_r = &t_ch[a_off + b..a_off + 2 * b];
                    let ty_r = &t_ch[a_off + 2 * b..a_off + 3 * b];
                    let tz_r = &t_ch[a_off + 3 * b..a_off + 4 * b];
                    for g in 0..b {
                        let [wa, wbx, wby, wbz, wt] = coeffs[g][ch_idx];
                        let gx = gx_r[g];
                        let gy = gy_r[g];
                        let gz = gz_r[g];
                        let hx0 = hxx_r[g];
                        let hxy0 = hxy_r[g];
                        let hxz0 = hxz_r[g];
                        let hy0 = hyy_r[g];
                        let hyz0 = hyz_r[g];
                        let hz0 = hzz_r[g];
                        let tx_v = tx_r[g];
                        let ty_v = ty_r[g];
                        let tz_v = tz_r[g];
                        let b_dot_t = wbx * tx_v + wby * ty_v + wbz * tz_v;
                        let s_v = s_r[g];
                        let mut fx =
                            (wa * gx + wbx * hx0 + wby * hxy0 + wbz * hxz0) * s_v + gx * b_dot_t;
                        let mut fy =
                            (wa * gy + wbx * hxy0 + wby * hy0 + wbz * hyz0) * s_v + gy * b_dot_t;
                        let mut fz =
                            (wa * gz + wbx * hxz0 + wby * hyz0 + wbz * hz0) * s_v + gz * b_dot_t;
                        if is_mgga {
                            fx += wt * (hx0 * tx_v + hxy0 * ty_v + hxz0 * tz_v);
                            fy += wt * (hxy0 * tx_v + hy0 * ty_v + hyz0 * tz_v);
                            fz += wt * (hxz0 * tx_v + hyz0 * ty_v + hz0 * tz_v);
                        }
                        fx_row += fx;
                        fy_row += fy;
                        fz_row += fz;
                        sum_fx[g] += fx;
                        sum_fy[g] += fy;
                        sum_fz[g] += fz;
                    }
                }

                local_grad[row_atom][0] += fx_row;
                local_grad[row_atom][1] += fy_row;
                local_grad[row_atom][2] += fz_row;
            }
        }

        for (g, gp) in pts.iter().enumerate() {
            if !active_pt[g] {
                continue;
            }
            let ha = gp.host_atom;
            if any_weight {
                local_grad[ha][0] -= sum_fx[g];
                local_grad[ha][1] -= sum_fy[g];
                local_grad[ha][2] -= sum_fz[g];
            }
            becke_weight_nuclear_gradient(
                mol,
                ha,
                gp.coords,
                gp.raw_weight,
                local_grad,
                becke_integrand[g],
            );
        }
    };

    if let Some((_, radial_min)) = grid.streaming {
        if grid.points.is_empty() {
            let tasks = grid.streaming_tasks();
            return tasks
                .into_par_iter()
                .fold(
                    || (vec![[0.0f64; 3]; n_atoms], Vec::with_capacity(2048)),
                    |(mut local_grad, mut buf), (atom_idx, rs, re)| {
                        buf.clear();
                        MolecularGrid::generate_task_points(
                            mol,
                            grid.level,
                            radial_min,
                            atom_idx,
                            rs,
                            re,
                            &mut buf,
                        );
                        for ch in buf.chunks(GXC_BATCH_SIZE) {
                            let refs: Vec<&GridPoint> = ch.iter().collect();
                            process_batch(&refs, &mut local_grad);
                        }
                        (local_grad, buf)
                    },
                )
                .map(|(g, _)| g)
                .reduce(
                    || vec![[0.0f64; 3]; n_atoms],
                    |mut ga, gb| {
                        for a in 0..n_atoms {
                            for q in 0..3 {
                                ga[a][q] += gb[a][q];
                            }
                        }
                        ga
                    },
                );
        }
    }

    let mut g_min = [f64::INFINITY; 3];
    let mut g_max = [-f64::INFINITY; 3];
    let mut active = Vec::with_capacity(grid.points.len());
    for (i, gp) in grid.points.iter().enumerate() {
        if gp.raw_weight.abs() < 1e-24 {
            continue;
        }
        active.push(i);
        for q in 0..3 {
            g_min[q] = g_min[q].min(gp.coords[q]);
            g_max[q] = g_max[q].max(gp.coords[q]);
        }
    }
    if active.is_empty() {
        return vec![[0.0; 3]; n_atoms];
    }
    let inv_span = std::array::from_fn(|q| {
        let span = g_max[q] - g_min[q];
        if span > 1e-12 {
            1023.0 / span
        } else {
            0.0
        }
    });
    let mut keyed: Vec<(u32, usize)> = active
        .into_iter()
        .map(|i| (gxc_morton_key_3d(grid.points[i].coords, g_min, inv_span), i))
        .collect();
    keyed.sort_unstable_by_key(|&(k, i)| (k, i));
    let sorted: Vec<usize> = keyed.into_iter().map(|(_, i)| i).collect();

    sorted
        .par_chunks(GXC_BATCH_SIZE)
        .fold(
            || vec![[0.0f64; 3]; n_atoms],
            |mut local_grad, idxs| {
                let refs: Vec<&GridPoint> = idxs.iter().map(|&i| &grid.points[i]).collect();
                process_batch(&refs, &mut local_grad);
                local_grad
            },
        )
        .reduce(
            || vec![[0.0f64; 3]; n_atoms],
            |mut ga, gb| {
                for a in 0..n_atoms {
                    for q in 0..3 {
                        ga[a][q] += gb[a][q];
                    }
                }
                ga
            },
        )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xc::eval_xc_spin;

    const ALL_FUNCS: [XcFunctional; 9] = [
        XcFunctional::Svwn5,
        XcFunctional::Pbe,
        XcFunctional::Blyp,
        XcFunctional::B3lyp,
        XcFunctional::B3lyp5,
        XcFunctional::Pbe0,
        XcFunctional::CamB3lyp,
        XcFunctional::Wb97x,
        XcFunctional::Wb97xd,
    ];

    /// 4-point central finite difference $f'(x) = \frac{8[f(x+h)-f(x-h)] - [f(x+2h)-f(x-2h)]}{12h}$.
    fn fd4(f: impl Fn(f64) -> f64, h: f64) -> f64 {
        (8.0 * (f(h) - f(-h)) - (f(2.0 * h) - f(-2.0 * h))) / (12.0 * h)
    }

    #[test]
    fn test_xc_ad_all_functionals_vxc_fxc_gxc_vs_4pt_fd() {
        let test_points = [
            (0.50, 0.36),   // typical valence region
            (0.12, 0.04),   // diffuse valence region
            (2.80, 9.50),   // inner valence / bond region
            (0.015, 0.002), // outer tail (tests CAM a > 2 branch)
        ];

        for func in ALL_FUNCS {
            for &(rho, gamma) in &test_points {
                let ad = eval_xc_rks_derivs3(func, rho, gamma);
                let ref_xc = eval_xc_spin(func, 0.5 * rho, 0.5 * rho, 0.25 * gamma, 0.25 * gamma, 0.25 * gamma);

                // 0th and 1st order vs eval_xc_spin
                let ref_vg = 0.25 * (2.0 * ref_xc.v_gamma_aa + ref_xc.v_gamma_ab);
                assert!(
                    (ad.f_xc - ref_xc.f_xc).abs() < 1e-13 * (1.0 + ref_xc.f_xc.abs()),
                    "{func:?} ({rho},{gamma}) f_xc mismatch: ad={} ref={}",
                    ad.f_xc,
                    ref_xc.f_xc
                );
                assert!(
                    (ad.v_rho - ref_xc.v_rho_a).abs() < 1e-12 * (1.0 + ref_xc.v_rho_a.abs()),
                    "{func:?} ({rho},{gamma}) v_rho mismatch: ad={} ref={}",
                    ad.v_rho,
                    ref_xc.v_rho_a
                );
                assert!(
                    (ad.v_gamma - ref_vg).abs() < 1e-12 * (1.0 + ref_vg.abs()),
                    "{func:?} ({rho},{gamma}) v_gamma mismatch: ad={} ref={}",
                    ad.v_gamma,
                    ref_vg
                );

                // Verify Jet2D3 matches HyperDual3 on all 3rd partials
                let r_hd = |d1: f64, d2: f64, d3: f64| HyperDual3::new(0.5 * rho, 0.5 * d1, 0.5 * d2, 0.5 * d3);
                let g_hd = |d1: f64, d2: f64, d3: f64| HyperDual3::new(0.25 * gamma, 0.25 * d1, 0.25 * d2, 0.25 * d3);
                let hd_rrr = eval_xc_spin_hd3(func, r_hd(1., 1., 1.), r_hd(1., 1., 1.), g_hd(0., 0., 0.), g_hd(0., 0., 0.), g_hd(0., 0., 0.));
                let hd_rrg = eval_xc_spin_hd3(func, r_hd(1., 1., 0.), r_hd(1., 1., 0.), g_hd(0., 0., 1.), g_hd(0., 0., 1.), g_hd(0., 0., 1.));
                let hd_rgg = eval_xc_spin_hd3(func, r_hd(1., 0., 0.), r_hd(1., 0., 0.), g_hd(0., 1., 1.), g_hd(0., 1., 1.), g_hd(0., 1., 1.));
                let hd_ggg = eval_xc_spin_hd3(func, r_hd(0., 0., 0.), r_hd(0., 0., 0.), g_hd(1., 1., 1.), g_hd(1., 1., 1.), g_hd(1., 1., 1.));

                assert!((ad.g_rrr - hd_rrr.v123).abs() < 1e-12 * (1.0 + ad.g_rrr.abs()));
                assert!((ad.g_rrg - hd_rrg.v123).abs() < 1e-12 * (1.0 + ad.g_rrg.abs()));
                assert!((ad.g_rgg - hd_rgg.v123).abs() < 1e-12 * (1.0 + ad.g_rgg.abs()));
                assert!((ad.g_ggg - hd_ggg.v123).abs() < 1e-12 * (1.0 + ad.g_ggg.abs()));

                // 4-point central finite difference verification (< 1e-11 relative/abs error)
                // Cross-differentiating mixed partials along rho also checks Schwarz symmetry.
                let hr = 3.5e-4 * rho;
                let hg = 5e-4 * gamma;
                let hr3 = 1.5e-4 * rho;
                let hg3 = 2e-4 * gamma;

                let fd_vr = fd4(|dr| eval_xc_rks_derivs3(func, rho + dr, gamma).f_xc, hr);
                let fd_vg = fd4(|dg| eval_xc_rks_derivs3(func, rho, gamma + dg).f_xc, hg);

                let fd_frr = fd4(|dr| eval_xc_rks_derivs3(func, rho + dr, gamma).v_rho, hr);
                let fd_frg = fd4(|dr| eval_xc_rks_derivs3(func, rho + dr, gamma).v_gamma, hr);
                let fd_fgg = fd4(|dg| eval_xc_rks_derivs3(func, rho, gamma + dg).v_gamma, hg);

                let fd_grrr = fd4(|dr| eval_xc_rks_derivs3(func, rho + dr, gamma).f_rr, hr3);
                let fd_grrg = fd4(|dr| eval_xc_rks_derivs3(func, rho + dr, gamma).f_rg, hr3);
                let fd_grgg = fd4(|dr| eval_xc_rks_derivs3(func, rho + dr, gamma).f_gg, hr3);
                let fd_gggg = fd4(|dg| eval_xc_rks_derivs3(func, rho, gamma + dg).f_gg, hg3);

                let checks = [
                    ("v_rho", ad.v_rho, fd_vr),
                    ("v_gamma", ad.v_gamma, fd_vg),
                    ("f_rr", ad.f_rr, fd_frr),
                    ("f_rg", ad.f_rg, fd_frg),
                    ("f_gg", ad.f_gg, fd_fgg),
                    ("g_rrr", ad.g_rrr, fd_grrr),
                    ("g_rrg", ad.g_rrg, fd_grrg),
                    ("g_rgg", ad.g_rgg, fd_grgg),
                    ("g_ggg", ad.g_ggg, fd_gggg),
                ];
                for (name, got, expected) in checks {
                    // 4-point finite differences of 3rd derivatives can vary by ~1e-11 across platform libms (glibc/Apple/MSVC).
                    let tol = 1e-10 * (1.0 + expected.abs());
                    let err = (got - expected).abs();
                    assert!(
                        err < tol,
                        "{func:?} at (rho={rho}, gamma={gamma}) {name}: ad={got:.15e} fd={expected:.15e} err={err:.3e} tol={tol:.3e}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_xc_ad_smooth_at_zero_gradient() {
        for func in ALL_FUNCS {
            let d = eval_xc_rks_derivs3(func, 0.42, 0.0);
            assert!(d.f_xc.is_finite());
            assert!(d.v_rho.is_finite());
            assert!(d.v_gamma.is_finite());
            assert!(d.f_rr.is_finite());
            assert!(d.f_rg.is_finite());
            assert!(d.f_gg.is_finite());
            assert!(d.g_rrr.is_finite());
            assert!(d.g_rrg.is_finite());
            assert!(d.g_rgg.is_finite());
            assert!(d.g_ggg.is_finite());
        }
    }

    #[test]
    fn test_xc_ad_uks_derivs2_all_functionals_vs_4pt_fd() {
        let ra = 0.35;
        let rb = 0.18;
        let gaa = 0.14;
        let gab = 0.05;
        let gbb = 0.04;
        let hs = [2e-4 * ra, 2e-4 * rb, 2e-4 * gaa, 2e-4 * 0.1, 2e-4 * gbb];

        for func in ALL_FUNCS {
            let ad = eval_xc_uks_derivs2(func, ra, rb, gaa, gab, gbb);
            let ref0 = eval_xc_spin(func, ra, rb, gaa, gab, gbb);
            assert!((ad.v_gamma_aa - ref0.v_gamma_aa).abs() < 1e-12 * (1.0 + ref0.v_gamma_aa.abs()));
            assert!((ad.v_gamma_ab - ref0.v_gamma_ab).abs() < 1e-12 * (1.0 + ref0.v_gamma_ab.abs()));
            assert!((ad.v_gamma_bb - ref0.v_gamma_bb).abs() < 1e-12 * (1.0 + ref0.v_gamma_bb.abs()));

            let eval_v = |x: [f64; 5]| -> [f64; 5] {
                let o = eval_xc_spin(func, x[0], x[1], x[2], x[3], x[4]);
                [o.v_rho_a, o.v_rho_b, o.v_gamma_aa, o.v_gamma_ab, o.v_gamma_bb]
            };
            let x0 = [ra, rb, gaa, gab, gbb];
            for i in 0..5 {
                for j in i..5 {
                    let fd = fd4(
                        |d| {
                            let mut xp = x0;
                            xp[j] += d;
                            eval_v(xp)[i]
                        },
                        hs[j],
                    );
                    let got = ad.hess(i, j);
                    let tol = 1e-9 * (1.0 + fd.abs());
                    assert!(
                        (got - fd).abs() < tol,
                        "{func:?} UKS H[{i},{j}]: ad={got:.12e} fd={fd:.12e} err={:.3e}",
                        (got - fd).abs()
                    );
                }
            }

            // Pure-alpha, pure-beta, and zero-gradient limits must stay finite
            for &(a, b, aa, ab, bb) in &[
                (0.4, 0.0, 0.1, 0.0, 0.0),
                (0.0, 0.4, 0.0, 0.0, 0.1),
                (0.4, 1e-14, 0.1, 0.0, 0.0),
                (0.3, 0.2, 0.0, 0.0, 0.0),
            ] {
                let edge = eval_xc_uks_derivs2(func, a, b, aa, ab, bb);
                assert!(edge.v_gamma_aa.is_finite() && edge.v_gamma_ab.is_finite() && edge.v_gamma_bb.is_finite());
                assert!(edge.h.iter().all(|v| v.is_finite()), "{func:?} non-finite edge Hessian");
            }
        }
    }

    #[test]
    fn test_mgga_gxc_matrix_and_tddft_xc_nuclear_gradient_vs_4pt_fd() {
        use crate::fxc::FxcKernel;
        use crate::grid::{GridLevel, MolecularGrid};
        use crate::vxc::evaluate_vxc_rks;
        use calchem_model::Atom;

        let build_mol = |dz: f64| {
            Molecule::new(
                vec![
                    Atom::from_bohr("O", [0.0, 0.0, 0.22 + dz]).unwrap(),
                    Atom::from_bohr("H", [0.0, 1.43, -0.89]).unwrap(),
                    Atom::from_bohr("H", [0.0, -1.43, -0.89]).unwrap(),
                ],
                0,
                1,
            )
        };
        let mol = build_mol(0.0);
        let bs = BasisSet::from_name("6-31g(d)", &mol).unwrap();
        let grid = MolecularGrid::build(&mol, GridLevel::Coarse);
        let n = bs.n_ao;

        let mut p0 = Matrix2D::zeros(n, n);
        let mut pd = Matrix2D::zeros(n, n);
        let mut rp = Matrix2D::zeros(n, n);
        for i in 0..n {
            p0.set(i, i, 0.28 + 0.01 * (i as f64));
            pd.set(i, i, 0.03 * (((i + 1) as f64).sin()));
            rp.set(i, i, 0.04 * (((i + 2) as f64).cos()));
            for j in (i + 1)..n {
                let v0 = 0.015 * (((i * 7 + j * 3) as f64).sin());
                let vd = 0.008 * (((i * 5 + j * 9) as f64).cos());
                let vr = 0.012 * (((i * 11 + j * 2) as f64).sin());
                p0.set(i, j, v0);
                p0.set(j, i, v0);
                pd.set(i, j, vd);
                pd.set(j, i, vd);
                rp.set(i, j, vr);
                rp.set(j, i, vr);
            }
        }

        for func in [
            XcFunctional::R2scan,
            XcFunctional::M062x,
            XcFunctional::Tpss,
            XcFunctional::Tpssh,
        ] {
            // 1. Verify eval_gxc_matrix_rks = d/dP0 Tr(R+ * Fxc[P0; R+])
            let gxc_ana = eval_gxc_matrix_rks(&bs, &grid, func, &p0, &rp);
            assert!(gxc_ana.sym_frobenius_error() < 1e-13);

            let eval_f_scalar = |p_test: &Matrix2D| -> f64 {
                let k = FxcKernel::new(&bs, &grid, func, p_test);
                let fr = k.contract(&rp, false);
                let mut tr = 0.0;
                for idx in 0..(n * n) {
                    tr += rp.data[idx] * fr.data[idx];
                }
                tr
            };
            // Directional derivative against test matrix Z_dir
            let z_dir = &pd;
            let eps_p = 1e-5;
            let pert_p = |h: f64| -> f64 {
                let mut pt = p0.clone();
                for k in 0..(n * n) {
                    pt.data[k] += h * z_dir.data[k];
                }
                eval_f_scalar(&pt)
            };
            let fd_gxc = fd4(pert_p, eps_p);
            let mut ana_gxc = 0.0;
            for idx in 0..(n * n) {
                ana_gxc += gxc_ana.data[idx] * z_dir.data[idx];
            }
            assert!(
                (ana_gxc - fd_gxc).abs() < 1e-7 * (1.0 + fd_gxc.abs()),
                "{func:?} g_xc directional mismatch: ana={ana_gxc:.10e} fd={fd_gxc:.10e}"
            );

            // 2. Verify tddft_xc_nuclear_gradient z-component on atom 0 vs 4pt FD of fixed-P Lagrangian
            let g_ana = tddft_xc_nuclear_gradient(&mol, &bs, &grid, None, func, &p0, &pd, &rp);
            let eval_lag = |dz: f64| -> f64 {
                let m = build_mol(dz);
                let b = BasisSet::from_name("6-31g(d)", &m).unwrap();
                let gr = MolecularGrid::build(&m, GridLevel::Coarse);
                let (exc, vxc) = evaluate_vxc_rks(&b, &gr, func, &p0);
                let fk = FxcKernel::new(&b, &gr, func, &p0);
                let f_rp = fk.contract(&rp, false);
                let mut tr_d = 0.0;
                let mut tr_r = 0.0;
                for k in 0..(n * n) {
                    tr_d += pd.data[k] * vxc.data[k];
                    tr_r += rp.data[k] * f_rp.data[k];
                }
                exc + tr_d + tr_r
            };
            let fd_z = fd4(eval_lag, 1e-4);
            let err_z = (g_ana[0][2] - fd_z).abs();
            assert!(
                err_z < 1e-7,
                "{func:?} tddft_xc_nuclear_gradient z mismatch: ana={:.10e} fd={fd_z:.10e} err={err_z:.3e}",
                g_ana[0][2]
            );
        }
    }

    #[test]
    fn test_spin_gxc_and_tddft_xc_nuclear_gradient_triplet_and_uks_vs_4pt_fd() {
        use crate::fxc::{FxcKernel, UksFxcKernel};
        use crate::grid::GridLevel;
        use crate::vxc::evaluate_vxc_uks;
        use calchem_model::Atom;

        let build_mol = |dz: f64| {
            Molecule::new(
                vec![
                    Atom::from_bohr("O", [0.0, 0.0, 0.22 + dz]).unwrap(),
                    Atom::from_bohr("H", [0.0, 1.43, -0.88]).unwrap(),
                    Atom::from_bohr("H", [0.0, -1.43, -0.88]).unwrap(),
                ],
                0,
                1,
            )
        };
        let mol = build_mol(0.0);
        let bs = BasisSet::from_name("6-31g(d)", &mol).unwrap();
        let grid = MolecularGrid::build(&mol, GridLevel::Coarse);
        let n = bs.n_ao;

        let mut p0_a = Matrix2D::zeros(n, n);
        let mut p0_b = Matrix2D::zeros(n, n);
        let mut pd_a = Matrix2D::zeros(n, n);
        let mut pd_b = Matrix2D::zeros(n, n);
        let mut rt_a = Matrix2D::zeros(n, n);
        let mut rt_b = Matrix2D::zeros(n, n);
        for i in 0..n {
            p0_a.set(i, i, 0.28 / (1.0 + 0.15 * i as f64));
            p0_b.set(i, i, 0.19 / (1.0 + 0.22 * i as f64));
            for j in i..n {
                let da = 0.014 * ((i + 2 * j + 1) as f64).sin();
                let db = -0.011 * ((2 * i + j + 2) as f64).cos();
                let ra = 0.021 * ((i + j + 3) as f64).cos();
                let rb = -0.017 * ((3 * i + j + 1) as f64).sin();
                pd_a.set(i, j, da);
                pd_a.set(j, i, da);
                pd_b.set(i, j, db);
                pd_b.set(j, i, db);
                rt_a.set(i, j, ra);
                rt_a.set(j, i, ra);
                rt_b.set(i, j, rb);
                rt_b.set(j, i, rb);
                if i != j {
                    let o0a = 0.018 / (1.0 + (j - i) as f64);
                    let o0b = 0.012 / (1.0 + (j - i) as f64);
                    p0_a.set(i, j, o0a);
                    p0_a.set(j, i, o0a);
                    p0_b.set(i, j, o0b);
                    p0_b.set(j, i, o0b);
                }
            }
        }

        for func in [
            XcFunctional::Svwn5,
            XcFunctional::Pbe,
            XcFunctional::B3lyp,
            XcFunctional::Wb97xd,
            XcFunctional::M062x,
            XcFunctional::R2scan,
        ] {
            // 1. Open-shell UKS directional g_xc vs 4pt FD of 0.5 * Tr(rt * UksFxcKernel[rt])
            let (ga, gb) = eval_gxc_matrix_spin(&bs, &grid, func, &p0_a, &p0_b, &rt_a, &rt_b);
            let eval_uks_quad = |pa_t: &Matrix2D, pb_t: &Matrix2D| -> f64 {
                let uk = UksFxcKernel::new(&bs, &grid, func, pa_t, pb_t);
                let res = uk.contract_batch(&[(rt_a.clone(), rt_b.clone())]);
                let (ref fa, ref fb) = res[0];
                let mut s = 0.0;
                for k in 0..(n * n) {
                    s += 0.5 * (rt_a.data[k] * fa.data[k] + rt_b.data[k] * fb.data[k]);
                }
                s
            };
            let fd_gxc = fd4(
                |h| {
                    let mut pa_t = p0_a.clone();
                    let mut pb_t = p0_b.clone();
                    for k in 0..(n * n) {
                        pa_t.data[k] += h * pd_a.data[k];
                        pb_t.data[k] += h * pd_b.data[k];
                    }
                    eval_uks_quad(&pa_t, &pb_t)
                },
                1e-5,
            );
            let ana_gxc: f64 = (0..n * n)
                .map(|k| ga.data[k] * pd_a.data[k] + gb.data[k] * pd_b.data[k])
                .sum();
            assert!(
                (ana_gxc - fd_gxc).abs() < 1e-7 * (1.0 + fd_gxc.abs()),
                "{func:?} UKS g_xc mismatch: ana={ana_gxc:.10e} fd={fd_gxc:.10e}"
            );

            // 2. Open-shell UKS nuclear gradient z-component vs 4pt FD
            let g_uks = tddft_xc_nuclear_gradient_spin(
                &mol, &bs, &grid, None, func, &p0_a, &p0_b, &pd_a, &pd_b, &rt_a, &rt_b,
            );
            let fd_z = fd4(
                |dz| {
                    let m = build_mol(dz);
                    let b = BasisSet::from_name("6-31g(d)", &m).unwrap();
                    let gr = MolecularGrid::build(&m, GridLevel::Coarse);
                    let (exc, va, vb) = evaluate_vxc_uks(&b, &gr, func, &p0_a, &p0_b);
                    let uk = UksFxcKernel::new(&b, &gr, func, &p0_a, &p0_b);
                    let (fa, fb) = &uk.contract_batch(&[(rt_a.clone(), rt_b.clone())])[0];
                    let mut tr_d = 0.0;
                    let mut tr_r = 0.0;
                    for k in 0..(n * n) {
                        tr_d += pd_a.data[k] * va.data[k] + pd_b.data[k] * vb.data[k];
                        tr_r += 0.5 * (rt_a.data[k] * fa.data[k] + rt_b.data[k] * fb.data[k]);
                    }
                    exc + tr_d + tr_r
                },
                1e-4,
            );
            assert!(
                (g_uks[0][2] - fd_z).abs() < 1e-7,
                "{func:?} UKS tddft_xc_nuclear_gradient_spin mismatch: ana={:.10e} fd={fd_z:.10e}",
                g_uks[0][2]
            );

            // 3. Closed-shell Triplet consistency against FxcKernel(..., triplet=true)
            let mut p0_tot = Matrix2D::zeros(n, n);
            for k in 0..(n * n) {
                p0_tot.data[k] = 2.0 * p0_a.data[k];
            }
            let mut neg_rta = Matrix2D::zeros(n, n);
            for k in 0..(n * n) {
                neg_rta.data[k] = -rt_a.data[k];
            }
            let (gta, gtb) =
                eval_gxc_matrix_spin(&bs, &grid, func, &p0_a, &p0_a, &rt_a, &neg_rta);
            let fd_trip = fd4(
                |h| {
                    let mut pt = p0_tot.clone();
                    for k in 0..(n * n) {
                        pt.data[k] += h * pd_a.data[k];
                    }
                    let fk = FxcKernel::new_with_gpu_channels(&bs, &grid, func, &pt, false, true);
                    let fr = fk.contract(&rt_a, true);
                    (0..n * n).map(|k| rt_a.data[k] * fr.data[k]).sum()
                },
                1e-5,
            );
            let ana_trip: f64 = (0..n * n)
                .map(|k| 0.5 * (gta.data[k] + gtb.data[k]) * pd_a.data[k])
                .sum();
            assert!(
                (ana_trip - fd_trip).abs() < 1e-7 * (1.0 + fd_trip.abs()),
                "{func:?} Triplet g_xc mismatch: ana={ana_trip:.10e} fd={fd_trip:.10e}"
            );
        }
    }
}
