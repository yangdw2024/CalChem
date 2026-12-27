#![allow(clippy::excessive_precision)]
use std::f64::consts::PI;

/// High-precision rational Chebyshev approximation of `erf(x)` (Cody, Math. Comp. 23, 631 (1969)),
/// accurate to `< 2.5e-16` (~1 ULP in IEEE 754 `f64`) across the entire real line.
pub fn erf_approx(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();

    if ax <= 0.46875 {
        let ysq = ax * ax;
        const P: [f64; 5] = [
            3.16112374387056560e00,
            1.13864154151050156e02,
            3.77485237685302021e02,
            3.20937758913846947e03,
            1.85777706184603153e-01,
        ];
        const Q: [f64; 4] = [
            2.36012909523441209e01,
            2.44024637934444173e02,
            1.28261652607737228e03,
            2.84423683343917062e03,
        ];
        let mut xnum = P[4] * ysq;
        let mut xden = ysq;
        for i in 0..3 {
            xnum = (xnum + P[i]) * ysq;
            xden = (xden + Q[i]) * ysq;
        }
        let res = ax * (xnum + P[3]) / (xden + Q[3]);
        sign * res
    } else if ax <= 4.0 {
        const P: [f64; 9] = [
            5.64188496988670089e-01,
            8.88314979438837594e00,
            6.61191906371416295e01,
            2.98635138197400131e02,
            8.81952221241769090e02,
            1.71204761263407058e03,
            2.05107837782607147e03,
            1.23033935479799725e03,
            2.15311535474403846e-08,
        ];
        const Q: [f64; 8] = [
            1.57449261107098347e01,
            1.17693950891312499e02,
            5.37181101862009858e02,
            1.62138957456669019e03,
            3.29079923573345963e03,
            4.36261909014324716e03,
            3.43936767414372164e03,
            1.23033935480374942e03,
        ];
        let mut xnum = P[8] * ax;
        let mut xden = ax;
        for i in 0..7 {
            xnum = (xnum + P[i]) * ax;
            xden = (xden + Q[i]) * ax;
        }
        let result = (xnum + P[7]) / (xden + Q[7]);
        let ysq = (ax * 16.0).floor() / 16.0;
        let del_x = (ax - ysq) * (ax + ysq);
        let erfc_val = (-ysq * ysq).exp() * (-del_x).exp() * result;
        sign * (1.0 - erfc_val)
    } else if ax < 26.6 {
        let ysq = 1.0 / (ax * ax);
        const P: [f64; 6] = [
            3.05326634961232344e-01,
            3.60344899949804439e-01,
            1.25781726111229246e-01,
            1.60837851487422766e-02,
            6.58749161529837803e-04,
            1.63153871373020978e-02,
        ];
        const Q: [f64; 5] = [
            2.56852019228982242e00,
            1.87295284992346047e00,
            5.27905102951428412e-01,
            6.05183413124413191e-02,
            2.33520497626869185e-03,
        ];
        let mut xnum = P[5] * ysq;
        let mut xden = ysq;
        for i in 0..4 {
            xnum = (xnum + P[i]) * ysq;
            xden = (xden + Q[i]) * ysq;
        }
        let mut result = ysq * (xnum + P[4]) / (xden + Q[4]);
        result = (0.56418958354775628695 - result) / ax;
        let ysq_hi = (ax * 16.0).floor() / 16.0;
        let del_x = (ax - ysq_hi) * (ax + ysq_hi);
        let erfc_val = (-ysq_hi * ysq_hi).exp() * (-del_x).exp() * result;
        sign * (1.0 - erfc_val)
    } else {
        sign
    }
}

/// Evaluates the Boys function batch `F_0(t), F_1(t), ..., F_{max_n}(t)` into `out[0..=max_n]`:
/// `F_n(t) = \int_0^1 u^{2n} \exp(-t u^2) du`
///
/// Positive Kummer series plus downward recurrence where upward recurrence
/// would subtract comparable numbers. At large T, upward recursion is used
/// only through n <= T; higher orders are evaluated by a positive series.
/// Batch evaluation allocates no auxiliary vector.
const SQRT_PI_HALF: f64 = 0.886_226_925_452_758_f64;

#[inline]
fn boys_asymptotic_thresh(max_n: usize) -> f64 {
    50.0_f64.max(max_n as f64 * 2.0 + 42.0)
}

#[inline]
fn boys_asymptotic_scalar(max_n: usize, t: f64, out: &mut [f64]) {
    let inv_t = 1.0 / t;
    let mut val = SQRT_PI_HALF * inv_t.sqrt();
    out[0] = val;
    for m in 0..max_n {
        val *= (m as f64 + 0.5) * inv_t;
        out[m + 1] = val;
    }
}

#[inline]
pub fn boys_table_16_ref() -> &'static [[f64; 24]] {
    static TABLE: std::sync::OnceLock<Vec<[f64; 24]>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        (0..=800)
            .map(|i| {
                let mut row = [0.0; 24];
                boys_reference_batch(23, i as f64 * 0.0625, &mut row);
                row
            })
            .collect()
    })
}

/// Evaluate Boys functions F_0(t) ..= F_{max_n}(t) into `out[0..=max_n]`.
/// Uses precomputed degree-7 Taylor lookup on 1/16 step for t in [1e-14, 50.0]
/// (truncation error <= (1/32)^8 / 8! ~ 2.3e-17) and asymptotic upward
/// recurrence without exp/erf when t > max(50, 2*max_n + 42).
pub fn boys_batch(max_n: usize, t: f64, out: &mut [f64]) {
    assert!(out.len() > max_n, "boys_batch output slice too short");
    assert!(t >= 0.0, "Boys function argument t must be >= 0, got {t}");

    if t > boys_asymptotic_thresh(max_n) {
        boys_asymptotic_scalar(max_n, t, out);
        return;
    }

    if max_n <= 16 && (1e-14..=50.0).contains(&t) {
        let table = boys_table_16_ref();
        let i = (16.0 * t).round() as usize;
        let h = i as f64 * 0.0625 - t;
        let row = &table[i];
        let mut weights = [1.0; 8];
        for k in 1..8 {
            weights[k] = weights[k - 1] * h / k as f64;
        }
        for m in 0..=max_n {
            let r = &row[m..m + 8];
            let s0 = weights[0] * r[0] + weights[1] * r[1];
            let s1 = weights[2] * r[2] + weights[3] * r[3];
            let s2 = weights[4] * r[4] + weights[5] * r[5];
            let s3 = weights[6] * r[6] + weights[7] * r[7];
            out[m] = (s0 + s1) + (s2 + s3);
        }
        return;
    }
    boys_reference_batch(max_n, t, out);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[inline]
unsafe fn boys_asymptotic_16_avx512(max_n: usize, ts: &[f64; 16], out: &mut [[f64; 16]]) {
    use std::arch::x86_64::*;
    unsafe {
        let half_sqrt_pi = _mm512_set1_pd(SQRT_PI_HALF);
        let one = _mm512_set1_pd(1.0);
        let t0 = _mm512_loadu_pd(ts.as_ptr());
        let t1 = _mm512_loadu_pd(ts.as_ptr().add(8));
        let inv0 = _mm512_div_pd(one, t0);
        let inv1 = _mm512_div_pd(one, t1);
        let mut v0 = _mm512_mul_pd(half_sqrt_pi, _mm512_sqrt_pd(inv0));
        let mut v1 = _mm512_mul_pd(half_sqrt_pi, _mm512_sqrt_pd(inv1));
        _mm512_storeu_pd(out[0].as_mut_ptr(), v0);
        _mm512_storeu_pd(out[0].as_mut_ptr().add(8), v1);
        for m in 0..max_n {
            let c = _mm512_set1_pd(m as f64 + 0.5);
            v0 = _mm512_mul_pd(v0, _mm512_mul_pd(c, inv0));
            v1 = _mm512_mul_pd(v1, _mm512_mul_pd(c, inv1));
            _mm512_storeu_pd(out[m + 1].as_mut_ptr(), v0);
            _mm512_storeu_pd(out[m + 1].as_mut_ptr().add(8), v1);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[inline]
unsafe fn exp_neg_16_avx512(
    t0: std::arch::x86_64::__m512d,
    t1: std::arch::x86_64::__m512d,
) -> (std::arch::x86_64::__m512d, std::arch::x86_64::__m512d) {
    use std::arch::x86_64::*;
    let zero = _mm512_setzero_pd();
    let x0 = _mm512_sub_pd(zero, t0);
    let x1 = _mm512_sub_pd(zero, t1);
    let inv_ln2 = _mm512_set1_pd(std::f64::consts::LOG2_E);
    let ln2_hi = _mm512_set1_pd(0.6931471803691238);
    let ln2_lo = _mm512_set1_pd(1.9082149292705877e-10);
    let k0 = _mm512_roundscale_pd::<0x08>(_mm512_mul_pd(x0, inv_ln2));
    let k1 = _mm512_roundscale_pd::<0x08>(_mm512_mul_pd(x1, inv_ln2));
    let r0 = _mm512_fnmadd_pd(k0, ln2_lo, _mm512_fnmadd_pd(k0, ln2_hi, x0));
    let r1 = _mm512_fnmadd_pd(k1, ln2_lo, _mm512_fnmadd_pd(k1, ln2_hi, x1));
    let r0_2 = _mm512_mul_pd(r0, r0);
    let r1_2 = _mm512_mul_pd(r1, r1);

    let c0 = _mm512_set1_pd(1.0);
    let c1 = _mm512_set1_pd(1.0);
    let c2 = _mm512_set1_pd(0.5);
    let c3 = _mm512_set1_pd(1.0 / 6.0);
    let c4 = _mm512_set1_pd(1.0 / 24.0);
    let c5 = _mm512_set1_pd(1.0 / 120.0);
    let c6 = _mm512_set1_pd(1.0 / 720.0);
    let c7 = _mm512_set1_pd(1.0 / 5040.0);
    let c8 = _mm512_set1_pd(1.0 / 40320.0);
    let c9 = _mm512_set1_pd(1.0 / 362880.0);
    let c10 = _mm512_set1_pd(1.0 / 3628800.0);
    let c11 = _mm512_set1_pd(1.0 / 39916800.0);
    let c12 = _mm512_set1_pd(1.0 / 479001600.0);

    let mut e0 = _mm512_fmadd_pd(r0_2, c12, c10);
    let mut o0 = _mm512_fmadd_pd(r0_2, c11, c9);
    e0 = _mm512_fmadd_pd(r0_2, e0, c8);
    o0 = _mm512_fmadd_pd(r0_2, o0, c7);
    e0 = _mm512_fmadd_pd(r0_2, e0, c6);
    o0 = _mm512_fmadd_pd(r0_2, o0, c5);
    e0 = _mm512_fmadd_pd(r0_2, e0, c4);
    o0 = _mm512_fmadd_pd(r0_2, o0, c3);
    e0 = _mm512_fmadd_pd(r0_2, e0, c2);
    o0 = _mm512_fmadd_pd(r0_2, o0, c1);
    e0 = _mm512_fmadd_pd(r0_2, e0, c0);
    let p0 = _mm512_fmadd_pd(r0, o0, e0);

    let mut e1 = _mm512_fmadd_pd(r1_2, c12, c10);
    let mut o1 = _mm512_fmadd_pd(r1_2, c11, c9);
    e1 = _mm512_fmadd_pd(r1_2, e1, c8);
    o1 = _mm512_fmadd_pd(r1_2, o1, c7);
    e1 = _mm512_fmadd_pd(r1_2, e1, c6);
    o1 = _mm512_fmadd_pd(r1_2, o1, c5);
    e1 = _mm512_fmadd_pd(r1_2, e1, c4);
    o1 = _mm512_fmadd_pd(r1_2, o1, c3);
    e1 = _mm512_fmadd_pd(r1_2, e1, c2);
    o1 = _mm512_fmadd_pd(r1_2, o1, c1);
    e1 = _mm512_fmadd_pd(r1_2, e1, c0);
    let p1 = _mm512_fmadd_pd(r1, o1, e1);

    (_mm512_scalef_pd(p0, k0), _mm512_scalef_pd(p1, k1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[inline]
unsafe fn boys_table_16_avx512(
    max_n: usize,
    ts: &[f64; 16],
    table: &[[f64; 24]],
    out: &mut [[f64; 16]],
) {
    use std::arch::x86_64::*;
    unsafe {
        let fmax_dst = &mut out[max_n];
        for lane in 0..16 {
            let t = ts[lane];
            let i = (16.0 * t).round() as usize;
            let h = i as f64 * 0.0625 - t;
            let r = &table[i][max_n..max_n + 8];
            let h2 = h * h;
            let h3 = h2 * h;
            let h4 = h2 * h2;
            fmax_dst[lane] = (r[0] + h * r[1])
                + (0.5 * h2 * r[2] + (1.0 / 6.0) * h3 * r[3])
                + ((1.0 / 24.0) * h4 * r[4] + (1.0 / 120.0) * (h4 * h) * r[5])
                + ((1.0 / 720.0) * (h4 * h2) * r[6] + (1.0 / 5040.0) * (h4 * h3) * r[7]);
        }
        if max_n == 0 {
            return;
        }
        let t0 = _mm512_loadu_pd(ts.as_ptr());
        let t1 = _mm512_loadu_pd(ts.as_ptr().add(8));
        let (et0, et1) = exp_neg_16_avx512(t0, t1);
        let two_t0 = _mm512_add_pd(t0, t0);
        let two_t1 = _mm512_add_pd(t1, t1);
        let mut f0 = _mm512_loadu_pd(out[max_n].as_ptr());
        let mut f1 = _mm512_loadu_pd(out[max_n].as_ptr().add(8));
        for m in (0..max_n).rev() {
            let inv = _mm512_set1_pd(1.0 / (2 * m + 1) as f64);
            f0 = _mm512_mul_pd(_mm512_fmadd_pd(two_t0, f0, et0), inv);
            f1 = _mm512_mul_pd(_mm512_fmadd_pd(two_t1, f1, et1), inv);
            _mm512_storeu_pd(out[m].as_mut_ptr(), f0);
            _mm512_storeu_pd(out[m].as_mut_ptr().add(8), f1);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn boys_asymptotic_16_avx2(max_n: usize, ts: &[f64; 16], out: &mut [[f64; 16]]) {
    use std::arch::x86_64::*;
    unsafe {
        let half_sqrt_pi = _mm256_set1_pd(SQRT_PI_HALF);
        let one = _mm256_set1_pd(1.0);
        let mut invs = [_mm256_setzero_pd(); 4];
        let mut vals = [_mm256_setzero_pd(); 4];
        for g in 0..4 {
            let t = _mm256_loadu_pd(ts.as_ptr().add(g * 4));
            let inv = _mm256_div_pd(one, t);
            let v = _mm256_mul_pd(half_sqrt_pi, _mm256_sqrt_pd(inv));
            invs[g] = inv;
            vals[g] = v;
            _mm256_storeu_pd(out[0].as_mut_ptr().add(g * 4), v);
        }
        for m in 0..max_n {
            let c = _mm256_set1_pd(m as f64 + 0.5);
            for g in 0..4 {
                let v = _mm256_mul_pd(vals[g], _mm256_mul_pd(c, invs[g]));
                vals[g] = v;
                _mm256_storeu_pd(out[m + 1].as_mut_ptr().add(g * 4), v);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn boys_table_16_avx2(
    max_n: usize,
    ts: &[f64; 16],
    table: &[[f64; 24]],
    out: &mut [[f64; 16]],
) {
    let fmax_dst = &mut out[max_n];
    for lane in 0..16 {
        let t = ts[lane];
        let i = (16.0 * t).round() as usize;
        let h = i as f64 * 0.0625 - t;
        let r = &table[i][max_n..max_n + 8];
        let h2 = h * h;
        let h3 = h2 * h;
        let h4 = h2 * h2;
        fmax_dst[lane] = (r[0] + h * r[1])
            + (0.5 * h2 * r[2] + (1.0 / 6.0) * h3 * r[3])
            + ((1.0 / 24.0) * h4 * r[4] + (1.0 / 120.0) * (h4 * h) * r[5])
            + ((1.0 / 720.0) * (h4 * h2) * r[6] + (1.0 / 5040.0) * (h4 * h3) * r[7]);
    }
    if max_n == 0 {
        return;
    }
    let mut et = [0.0f64; 16];
    let mut f = out[max_n];
    for lane in 0..16 {
        et[lane] = (-ts[lane]).exp();
    }
    for m in (0..max_n).rev() {
        let inv = 1.0 / (2 * m + 1) as f64;
        for lane in 0..16 {
            f[lane] = (2.0 * ts[lane] * f[lane] + et[lane]) * inv;
        }
        out[m] = f;
    }
}

/// Fast direct AVX-512F+FMA evaluation of `F_0..=F_{max_n}` for 16 arguments with a pre-fetched Taylor table.
///
/// # Safety
/// Caller must guarantee `avx512f` and `fma` CPU features are enabled.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[inline]
pub unsafe fn boys_batch_16_avx512(
    max_n: usize,
    ts: &[f64; 16],
    table: &[[f64; 24]],
    out: &mut [[f64; 16]],
) {
    let asymp_thresh = boys_asymptotic_thresh(max_n);
    let mut t_min = ts[0];
    let mut t_max = ts[0];
    for &t in &ts[1..] {
        if t < t_min {
            t_min = t;
        }
        if t > t_max {
            t_max = t;
        }
    }
    if t_min > asymp_thresh {
        boys_asymptotic_16_avx512(max_n, ts, out);
        return;
    }
    if max_n <= 16 && t_min >= 0.0 {
        if t_max <= 50.0 {
            boys_table_16_avx512(max_n, ts, table, out);
            return;
        }
        // Mixed-range 16-point block: vectorize table lookup for t <= 50 and SIMD asymptotic
        // for t > asymp_thresh; for max_n >= 5, patch any intermediate lanes in (50, asymp_thresh].
        let mut ts_clamped = [0.0f64; 16];
        let mut has_mid = false;
        for lane in 0..16 {
            let t = ts[lane];
            if t > 50.0 && t <= asymp_thresh {
                has_mid = true;
            }
            ts_clamped[lane] = t.min(50.0);
        }
        boys_table_16_avx512(max_n, &ts_clamped, table, out);
        if t_max > asymp_thresh {
            let mut asymp = [[0.0f64; 16]; 17];
            boys_asymptotic_16_avx512(max_n, ts, &mut asymp[..=max_n]);
            use std::arch::x86_64::*;
            unsafe {
                let th = _mm512_set1_pd(asymp_thresh);
                let t0 = _mm512_loadu_pd(ts.as_ptr());
                let t1 = _mm512_loadu_pd(ts.as_ptr().add(8));
                let m0 = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(t0, th);
                let m1 = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(t1, th);
                for m in 0..=max_n {
                    let o0 = _mm512_loadu_pd(out[m].as_ptr());
                    let o1 = _mm512_loadu_pd(out[m].as_ptr().add(8));
                    let a0 = _mm512_loadu_pd(asymp[m].as_ptr());
                    let a1 = _mm512_loadu_pd(asymp[m].as_ptr().add(8));
                    _mm512_storeu_pd(out[m].as_mut_ptr(), _mm512_mask_mov_pd(o0, m0, a0));
                    _mm512_storeu_pd(out[m].as_mut_ptr().add(8), _mm512_mask_mov_pd(o1, m1, a1));
                }
            }
        }
        if has_mid {
            let mut tmp = [0.0_f64; 32];
            for lane in 0..16 {
                let t = ts[lane];
                if t > 50.0 && t <= asymp_thresh {
                    boys_batch(max_n, t, &mut tmp[..=max_n]);
                    for m in 0..=max_n {
                        out[m][lane] = tmp[m];
                    }
                }
            }
        }
        return;
    }
    let mut tmp = [0.0_f64; 32];
    debug_assert!(max_n < tmp.len());
    for lane in 0..16 {
        let t = ts[lane];
        if t > asymp_thresh {
            let inv_t = 1.0 / t;
            let mut val = SQRT_PI_HALF * inv_t.sqrt();
            out[0][lane] = val;
            for m in 0..max_n {
                val *= (m as f64 + 0.5) * inv_t;
                out[m + 1][lane] = val;
            }
        } else if max_n <= 16 && (0.0..=50.0).contains(&t) {
            let i = (16.0 * t).round() as usize;
            let h = i as f64 * 0.0625 - t;
            let row = &table[i][max_n..max_n + 8];
            let h2 = h * h;
            let h3 = h2 * h;
            let h4 = h2 * h2;
            let mut f = (row[0] + h * row[1])
                + (0.5 * h2 * row[2] + (1.0 / 6.0) * h3 * row[3])
                + ((1.0 / 24.0) * h4 * row[4] + (1.0 / 120.0) * (h4 * h) * row[5])
                + ((1.0 / 720.0) * (h4 * h2) * row[6] + (1.0 / 5040.0) * (h4 * h3) * row[7]);
            out[max_n][lane] = f;
            if max_n > 0 {
                let et = (-t).exp();
                let two_t = 2.0 * t;
                for m in (0..max_n).rev() {
                    f = (two_t * f + et) / (2 * m + 1) as f64;
                    out[m][lane] = f;
                }
            }
        } else {
            boys_batch(max_n, t, &mut tmp[..=max_n]);
            for m in 0..=max_n {
                out[m][lane] = tmp[m];
            }
        }
    }
}

/// Evaluate F_0..=F_{max_n} simultaneously for 16 non-negative arguments `ts` into SoA layout `out[m][0..16]`.
#[inline]
pub fn boys_batch_16(max_n: usize, ts: &[f64; 16], out: &mut [[f64; 16]]) {
    assert!(out.len() > max_n, "boys_batch_16 output slice too short");
    let asymp_thresh = boys_asymptotic_thresh(max_n);
    let mut t_min = ts[0];
    let mut t_max = ts[0];
    for &t in &ts[1..] {
        if t < t_min {
            t_min = t;
        }
        if t > t_max {
            t_max = t;
        }
    }
    if t_min > asymp_thresh {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("fma") {
                unsafe { boys_asymptotic_16_avx512(max_n, ts, out) };
                return;
            }
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                unsafe { boys_asymptotic_16_avx2(max_n, ts, out) };
                return;
            }
        }
        for lane in 0..16 {
            let inv_t = 1.0 / ts[lane];
            let mut val = SQRT_PI_HALF * inv_t.sqrt();
            out[0][lane] = val;
            for m in 0..max_n {
                val *= (m as f64 + 0.5) * inv_t;
                out[m + 1][lane] = val;
            }
        }
        return;
    }

    if max_n <= 16 && t_min >= 0.0 && t_max <= 50.0 {
        let table = boys_table_16_ref();
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("fma") {
                unsafe { boys_table_16_avx512(max_n, ts, table, out) };
                return;
            }
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                unsafe { boys_table_16_avx2(max_n, ts, table, out) };
                return;
            }
        }
        for lane in 0..16 {
            let t = ts[lane];
            let i = (16.0 * t).round() as usize;
            let h = i as f64 * 0.0625 - t;
            let row = &table[i][max_n..max_n + 8];
            let h2 = h * h;
            let h3 = h2 * h;
            let h4 = h2 * h2;
            let mut f = (row[0] + h * row[1])
                + (0.5 * h2 * row[2] + (1.0 / 6.0) * h3 * row[3])
                + ((1.0 / 24.0) * h4 * row[4] + (1.0 / 120.0) * (h4 * h) * row[5])
                + ((1.0 / 720.0) * (h4 * h2) * row[6] + (1.0 / 5040.0) * (h4 * h3) * row[7]);
            out[max_n][lane] = f;
            if max_n > 0 {
                let et = (-t).exp();
                let two_t = 2.0 * t;
                for m in (0..max_n).rev() {
                    f = (two_t * f + et) / (2 * m + 1) as f64;
                    out[m][lane] = f;
                }
            }
        }
        return;
    }

    let table = if max_n <= 16 { Some(boys_table_16_ref()) } else { None };
    let mut tmp = [0.0_f64; 32];
    debug_assert!(max_n < tmp.len());
    for lane in 0..16 {
        let t = ts[lane];
        if t > asymp_thresh {
            let inv_t = 1.0 / t;
            let mut val = SQRT_PI_HALF * inv_t.sqrt();
            out[0][lane] = val;
            for m in 0..max_n {
                val *= (m as f64 + 0.5) * inv_t;
                out[m + 1][lane] = val;
            }
        } else if let Some(tbl) = table.filter(|_| (0.0..=50.0).contains(&t)) {
            let i = (16.0 * t).round() as usize;
            let h = i as f64 * 0.0625 - t;
            let row = &tbl[i][max_n..max_n + 8];
            let h2 = h * h;
            let h3 = h2 * h;
            let h4 = h2 * h2;
            let mut f = (row[0] + h * row[1])
                + (0.5 * h2 * row[2] + (1.0 / 6.0) * h3 * row[3])
                + ((1.0 / 24.0) * h4 * row[4] + (1.0 / 120.0) * (h4 * h) * row[5])
                + ((1.0 / 720.0) * (h4 * h2) * row[6] + (1.0 / 5040.0) * (h4 * h3) * row[7]);
            out[max_n][lane] = f;
            if max_n > 0 {
                let et = (-t).exp();
                let two_t = 2.0 * t;
                for m in (0..max_n).rev() {
                    f = (two_t * f + et) / (2 * m + 1) as f64;
                    out[m][lane] = f;
                }
            }
        } else {
            boys_batch(max_n, t, &mut tmp[..=max_n]);
            for m in 0..=max_n {
                out[m][lane] = tmp[m];
            }
        }
    }
}

fn boys_reference_batch(max_n:usize,t:f64,out:&mut [f64]) {
    if t < 1e-14 {
        for (n, slot) in out.iter_mut().enumerate().take(max_n + 1) {
            let nf = n as f64;
            *slot = 1.0 / (2.0 * nf + 1.0) - t / (2.0 * nf + 3.0) + 0.5 * t * t / (2.0 * nf + 5.0);
        }
        return;
    }

    if t.is_infinite() {
        out[..=max_n].fill(0.0);
        return;
    }
    let et = (-t).exp();
    if t > max_n as f64 + 40.0 || t >= 700.0 {
        out[0] = 0.5 * (PI / t).sqrt() * erf_approx(t.sqrt());
        let last_up = max_n.min(t as usize);
        for n in 1..=last_up {
            out[n] = ((2 * n - 1) as f64 * out[n - 1] - et) * (0.5 / t);
        }
        // For n>T the Gaussian tail is not negligible, even if exp(-T) is
        // tiny. The old asymptotic-only branch produced unbounded relative error.
        for n in last_up + 1..=max_n {
            out[n] = et * kummer_scaled(n, t);
        }
        return;
    }
    out[max_n] = et * kummer_scaled(max_n, t);
    for n in (1..=max_n).rev() {
        out[n - 1] = (2.0 * t * out[n] + et) / (2 * n - 1) as f64;
    }
}

/// exp(T) F_n(T), evaluated only where T <= n+40 and T < 700,
/// or n >= T. Kahan summation avoids loss in the positive series tail.
fn kummer_scaled(n: usize, t: f64) -> f64 {
    let mut term = 1.0 / (2.0 * n as f64 + 1.0);
    let mut sum = term;
    let mut correction = 0.0;
    for k in 1..10000 {
        term *= t / (n as f64 + k as f64 + 0.5);
        let y = term - correction;
        let next = sum + y;
        correction = (next - sum) - y;
        sum = next;
        if term <= sum * 5e-17 {
            break;
        }
    }
    sum
}

/// Evaluates the single Boys function value `F_n(t)`.
pub fn boys(n: usize, t: f64) -> f64 {
    let mut buf = vec![0.0; n + 1];
    boys_batch(n, t, &mut buf);
    buf[n]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_boys_batch_16_matches_scalar() {
        let mut out16 = [[0.0_f64; 16]; 8];
        let mut ref_buf = [0.0_f64; 8];
        let cases: [[f64; 16]; 3] = [
            // All asymptotic
            [
                58.0, 62.5, 70.0, 81.25, 95.0, 110.5, 130.0, 155.0, 200.0, 250.0, 310.0, 420.0,
                550.0, 720.0, 1000.0, 5000.0,
            ],
            // All table [1e-14, 50]
            [
                1e-10, 0.01, 0.0625, 0.13, 0.5, 1.23, 2.75, 5.5, 9.1, 14.4, 21.8, 29.0, 35.6, 41.2,
                47.9, 49.99,
            ],
            // Mixed regimes
            [
                0.0, 1e-15, 1e-8, 0.1, 1.5, 10.0, 49.5, 50.0, 50.5, 53.0, 55.9, 56.1, 60.0, 100.0,
                400.0, 1e6,
            ],
        ];
        for ts in &cases {
            boys_batch_16(7, ts, &mut out16);
            for lane in 0..16 {
                boys_batch(7, ts[lane], &mut ref_buf);
                for m in 0..=7 {
                    let diff = (out16[m][lane] - ref_buf[m]).abs();
                    assert!(
                        diff <= 1e-14 * ref_buf[m].abs().max(1e-15),
                        "mismatch m={m} lane={lane} t={}: got={} ref={} diff={diff}",
                        ts[lane],
                        out16[m][lane],
                        ref_buf[m]
                    );
                }
            }
        }
    }
}
