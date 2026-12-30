//! Complex (`f64` real/imag) matrix algebra and pure-Rust 1D/3D FFT backed by `faer::c64`.

use calchem_model::CalcError;
use faer::complex_native::c64;
use std::f64::consts::PI;

/// Row-major dense complex matrix storing `faer::c64` elements (`#[repr(C)] { re: f64, im: f64 }`).
#[derive(Debug, Clone, PartialEq)]
pub struct CMatrix2D {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<c64>,
}

impl CMatrix2D {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![c64::new(0.0, 0.0); rows * cols],
        }
    }

    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m.data[i * n + i] = c64::new(1.0, 0.0);
        }
        m
    }

    pub fn from_real(m: &crate::Matrix2D) -> Self {
        Self {
            rows: m.rows,
            cols: m.cols,
            data: m.data.iter().map(|&v| c64::new(v, 0.0)).collect(),
        }
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> c64 {
        self.data[r * self.cols + c]
    }

    #[inline]
    pub fn set(&mut self, r: usize, c: usize, val: c64) {
        self.data[r * self.cols + c] = val;
    }

    #[inline]
    pub fn add_assign_at(&mut self, r: usize, c: usize, val: c64) {
        self.data[r * self.cols + c] += val;
    }

    pub fn herm_conj(&self) -> Self {
        let mut out = Self::zeros(self.cols, self.rows);
        for r in 0..self.rows {
            for c in 0..self.cols {
                out.data[c * self.rows + r] = self.data[r * self.cols + c].conj();
            }
        }
        out
    }

    pub fn transpose(&self) -> Self {
        let mut out = Self::zeros(self.cols, self.rows);
        for r in 0..self.rows {
            for c in 0..self.cols {
                out.data[c * self.rows + r] = self.data[r * self.cols + c];
            }
        }
        out
    }

    pub fn symmetrize_herm(&mut self) {
        debug_assert_eq!(self.rows, self.cols);
        let n = self.rows;
        for r in 0..n {
            let d = self.data[r * n + r].re;
            self.data[r * n + r] = c64::new(d, 0.0);
            for c in (r + 1)..n {
                let a = self.data[r * n + c];
                let b = self.data[c * n + r].conj();
                let avg = c64::new(0.5 * (a.re + b.re), 0.5 * (a.im + b.im));
                self.data[r * n + c] = avg;
                self.data[c * n + r] = avg.conj();
            }
        }
    }

    pub fn herm_frobenius_error(&self) -> f64 {
        debug_assert_eq!(self.rows, self.cols);
        let n = self.rows;
        let mut s: f64 = 0.0;
        for r in 0..n {
            let im = self.data[r * n + r].im;
            s += im * im;
            for c in (r + 1)..n {
                let diff = self.data[r * n + c] - self.data[c * n + r].conj();
                s += 2.0 * (diff.re * diff.re + diff.im * diff.im);
            }
        }
        s.sqrt()
    }

    pub fn frobenius_norm(&self) -> f64 {
        self.data
            .iter()
            .map(|v| v.re * v.re + v.im * v.im)
            .sum::<f64>()
            .sqrt()
    }

    pub fn rms_diff(&self, other: &Self) -> f64 {
        debug_assert_eq!(self.data.len(), other.data.len());
        if self.data.is_empty() {
            return 0.0;
        }
        let s: f64 = self
            .data
            .iter()
            .zip(&other.data)
            .map(|(a, b)| {
                let dr = a.re - b.re;
                let di = a.im - b.im;
                dr * dr + di * di
            })
            .sum();
        (s / (self.data.len() as f64)).sqrt()
    }

    pub fn real_part(&self) -> crate::Matrix2D {
        crate::Matrix2D {
            rows: self.rows,
            cols: self.cols,
            data: self.data.iter().map(|v| v.re).collect(),
        }
    }

    pub fn trace(&self) -> c64 {
        let n = self.rows.min(self.cols);
        let mut acc = c64::new(0.0, 0.0);
        for i in 0..n {
            acc += self.data[i * self.cols + i];
        }
        acc
    }
}

/// Complex matrix multiply `C = A * B` using `faer`.
pub fn cmatmul(a: &CMatrix2D, b: &CMatrix2D) -> CMatrix2D {
    debug_assert_eq!(a.cols, b.rows);
    let mut out = CMatrix2D::zeros(a.rows, b.cols);
    if a.rows == 0 || a.cols == 0 || b.cols == 0 {
        return out;
    }
    if a.rows.min(a.cols).min(b.cols) >= 32 {
        crate::ensure_faer_parallelism();
        let left = faer::mat::from_row_major_slice::<c64, _, _>(&a.data, a.rows, a.cols);
        let right = faer::mat::from_row_major_slice::<c64, _, _>(&b.data, b.rows, b.cols);
        let out_mat = faer::mat::from_row_major_slice_mut::<c64, _, _>(&mut out.data, a.rows, b.cols);
        faer::linalg::matmul::matmul(
            out_mat,
            left,
            right,
            None,
            c64::new(1.0, 0.0),
            faer::get_global_parallelism(),
        );
        return out;
    }
    for i in 0..a.rows {
        for k in 0..a.cols {
            let aik = a.data[i * a.cols + k];
            if aik.re == 0.0 && aik.im == 0.0 {
                continue;
            }
            for j in 0..b.cols {
                out.data[i * b.cols + j] += aik * b.data[k * b.cols + j];
            }
        }
    }
    out
}

/// Single-threaded complex matrix multiply `out = alpha * A * B + beta * out` (`faer::Parallelism::None`).
#[allow(clippy::too_many_arguments)]
pub fn cgemm_nn_into(
    m: usize,
    n: usize,
    k: usize,
    alpha: c64,
    a: &[c64],
    b: &[c64],
    beta: c64,
    out: &mut [c64],
) {
    let a_mat = faer::mat::from_row_major_slice::<c64, _, _>(a, m, k);
    let b_mat = faer::mat::from_row_major_slice::<c64, _, _>(b, k, n);
    let out_mat = faer::mat::from_row_major_slice_mut::<c64, _, _>(out, m, n);
    faer::linalg::matmul::matmul(
        out_mat,
        a_mat,
        b_mat,
        if beta.re == 0.0 && beta.im == 0.0 {
            None
        } else {
            Some(beta)
        },
        alpha,
        faer::Parallelism::None,
    );
}

/// Single-threaded complex matrix multiply `out = alpha * A * B^H + beta * out`.
#[allow(clippy::too_many_arguments)]
pub fn cgemm_nh_into(
    m: usize,
    n: usize,
    k: usize,
    alpha: c64,
    a: &[c64],
    b: &[c64],
    beta: c64,
    out: &mut [c64],
) {
    let a_mat = faer::mat::from_row_major_slice::<c64, _, _>(a, m, k);
    let b_mat = faer::mat::from_row_major_slice::<c64, _, _>(b, n, k);
    let out_mat = faer::mat::from_row_major_slice_mut::<c64, _, _>(out, m, n);
    faer::linalg::matmul::matmul(
        out_mat,
        a_mat,
        b_mat.adjoint(),
        if beta.re == 0.0 && beta.im == 0.0 {
            None
        } else {
            Some(beta)
        },
        alpha,
        faer::Parallelism::None,
    );
}

/// Complex matrix multiply `C = A * B^H`.
pub fn cmatmul_ab_herm(a: &CMatrix2D, b: &CMatrix2D) -> CMatrix2D {
    debug_assert_eq!(a.cols, b.cols);
    let mut out = CMatrix2D::zeros(a.rows, b.rows);
    if a.rows == 0 || a.cols == 0 || b.rows == 0 {
        return out;
    }
    crate::ensure_faer_parallelism();
    let left = faer::mat::from_row_major_slice::<c64, _, _>(&a.data, a.rows, a.cols);
    let right = faer::mat::from_row_major_slice::<c64, _, _>(&b.data, b.rows, b.cols);
    let out_mat = faer::mat::from_row_major_slice_mut::<c64, _, _>(&mut out.data, a.rows, b.rows);
    faer::linalg::matmul::matmul(
        out_mat,
        left,
        right.adjoint(),
        None,
        c64::new(1.0, 0.0),
        faer::get_global_parallelism(),
    );
    out
}

/// Complex matrix multiply `C = A^H * B`.
pub fn cmatmul_aherm_b(a: &CMatrix2D, b: &CMatrix2D) -> CMatrix2D {
    debug_assert_eq!(a.rows, b.rows);
    let mut out = CMatrix2D::zeros(a.cols, b.cols);
    if a.rows == 0 || a.cols == 0 || b.cols == 0 {
        return out;
    }
    crate::ensure_faer_parallelism();
    let left = faer::mat::from_row_major_slice::<c64, _, _>(&a.data, a.rows, a.cols);
    let right = faer::mat::from_row_major_slice::<c64, _, _>(&b.data, b.rows, b.cols);
    let out_mat = faer::mat::from_row_major_slice_mut::<c64, _, _>(&mut out.data, a.cols, b.cols);
    faer::linalg::matmul::matmul(
        out_mat,
        left.adjoint(),
        right,
        None,
        c64::new(1.0, 0.0),
        faer::get_global_parallelism(),
    );
    out
}

/// Result of Hermitian eigendecomposition `A V = V diag(eigenvalues)` with ascending eigenvalues.
#[derive(Debug, Clone)]
pub struct HermitianEigen {
    pub eigenvalues: Vec<f64>,
    pub eigenvectors: CMatrix2D,
}

/// Hermitian eigendecomposition using `faer::Mat<c64>::selfadjoint_eigendecomposition`.
pub fn eigh_herm(a: &CMatrix2D) -> Result<HermitianEigen, CalcError> {
    if a.rows != a.cols || a.rows == 0 {
        return Err(CalcError::LinearAlgebra(
            "eigh_herm requires a non-empty square matrix".into(),
        ));
    }
    let n = a.rows;
    let mut mat = faer::Mat::<c64>::zeros(n, n);
    for r in 0..n {
        let diag = a.data[r * n + r].re;
        if !diag.is_finite() {
            return Err(CalcError::LinearAlgebra(
                "Non-finite diagonal entry in Hermitian eigensolve".into(),
            ));
        }
        mat.write(r, r, c64::new(diag, 0.0));
        for c in (r + 1)..n {
            let lo = a.data[c * n + r];
            let hi_conj = a.data[r * n + c].conj();
            let v = c64::new(0.5 * (lo.re + hi_conj.re), 0.5 * (lo.im + hi_conj.im));
            if !v.re.is_finite() || !v.im.is_finite() {
                return Err(CalcError::LinearAlgebra(
                    "Non-finite off-diagonal entry in Hermitian eigensolve".into(),
                ));
            }
            mat.write(c, r, v);
            mat.write(r, c, v.conj());
        }
    }
    crate::ensure_faer_parallelism();
    let evd = mat.selfadjoint_eigendecomposition(faer::Side::Lower);
    let s = evd.s().column_vector();
    let u = evd.u();
    let mut eigenvalues = Vec::with_capacity(n);
    let mut eigenvectors = CMatrix2D::zeros(n, n);
    for i in 0..n {
        let ev = s.read(i).re;
        if !ev.is_finite() {
            return Err(CalcError::LinearAlgebra(
                "Hermitian eigensolve produced non-finite eigenvalue".into(),
            ));
        }
        eigenvalues.push(ev);
    }
    for r in 0..n {
        for c in 0..n {
            eigenvectors.data[r * n + c] = u.read(r, c);
        }
    }
    Ok(HermitianEigen {
        eigenvalues,
        eigenvectors,
    })
}

/// Solves `X * B = A` (returns `A * B^{-1}`) for complex matrices using `faer` partial-pivoting LU.
pub fn c_right_divide(a: &CMatrix2D, b: &CMatrix2D) -> Result<CMatrix2D, CalcError> {
    if b.rows != b.cols || a.cols != b.rows {
        return Err(CalcError::LinearAlgebra(
            "Incompatible shapes in c_right_divide".into(),
        ));
    }
    let m = a.rows;
    let n = b.rows;
    // Solve B^T * X^T = A^T
    use faer::linalg::solvers::SpSolver;
    let bt = faer::Mat::<c64>::from_fn(n, n, |r, c| b.data[c * n + r]);
    let at = faer::Mat::<c64>::from_fn(n, m, |r, c| a.data[c * n + r]);
    let lu = bt.partial_piv_lu();
    let xt = lu.solve(&at);
    let mut out = CMatrix2D::zeros(m, n);
    for r in 0..m {
        for c in 0..n {
            let v = xt.read(c, r);
            if !v.re.is_finite() || !v.im.is_finite() {
                return Err(CalcError::LinearAlgebra(
                    "Singular or ill-conditioned matrix in c_right_divide".into(),
                ));
            }
            out.data[r * n + c] = v;
        }
    }
    Ok(out)
}

/// Computes `M^{-1/2}` for a Hermitian positive-definite matrix `M`.
pub fn herm_inv_sqrt(m: &CMatrix2D) -> Result<CMatrix2D, CalcError> {
    let eig = eigh_herm(m)?;
    let n = m.rows;
    let mut scaled = CMatrix2D::zeros(n, n);
    for k in 0..n {
        let ev = eig.eigenvalues[k];
        if !ev.is_finite() || ev <= 0.0 {
            return Err(CalcError::LinearAlgebra(format!(
                "Non-positive eigenvalue ({ev:.3e}) in herm_inv_sqrt"
            )));
        }
        let inv_s = 1.0 / ev.sqrt();
        for r in 0..n {
            let v = eig.eigenvectors.data[r * n + k];
            scaled.data[r * n + k] = c64::new(v.re * inv_s, v.im * inv_s);
        }
    }
    let mut out = cmatmul_ab_herm(&scaled, &eig.eigenvectors);
    out.symmetrize_herm();
    Ok(out)
}

/// Computes `M^{-1/2}` via canonical orthogonalization, dropping eigenvalues below `thresh`.
pub fn herm_canonical_ortho(m: &CMatrix2D, thresh: f64) -> Result<(CMatrix2D, usize), CalcError> {
    let eig = eigh_herm(m)?;
    let n = m.rows;
    let keep: Vec<usize> = eig
        .eigenvalues
        .iter()
        .enumerate()
        .filter_map(|(k, &ev)| if ev >= thresh { Some(k) } else { None })
        .collect();
    if keep.is_empty() {
        return Err(CalcError::LinearAlgebra(format!(
            "All Hermitian overlap modes dropped below threshold {thresh:.3e}"
        )));
    }
    let dropped = n - keep.len();
    if dropped == 0 {
        // Symmetric Löwdin orthogonalizer
        let mut scaled = CMatrix2D::zeros(n, n);
        for k in 0..n {
            let s = 1.0 / eig.eigenvalues[k].sqrt();
            for r in 0..n {
                let v = eig.eigenvectors.data[r * n + k];
                scaled.data[r * n + k] = c64::new(v.re * s, v.im * s);
            }
        }
        let mut out = cmatmul_ab_herm(&scaled, &eig.eigenvectors);
        out.symmetrize_herm();
        Ok((out, 0))
    } else {
        let m_keep = keep.len();
        let mut x = CMatrix2D::zeros(n, m_keep);
        for (j, &k) in keep.iter().enumerate() {
            let s = 1.0 / eig.eigenvalues[k].sqrt();
            for r in 0..n {
                let v = eig.eigenvectors.data[r * n + k];
                x.data[r * m_keep + j] = c64::new(v.re * s, v.im * s);
            }
        }
        Ok((x, dropped))
    }
}

/// Computes `M^{1/2}` for a Hermitian positive-definite matrix `M`.
pub fn herm_sqrt(m: &CMatrix2D) -> Result<CMatrix2D, CalcError> {
    let eig = eigh_herm(m)?;
    let n = m.rows;
    let mut scaled = CMatrix2D::zeros(n, n);
    for k in 0..n {
        let ev = eig.eigenvalues[k].max(0.0);
        let s = ev.sqrt();
        for r in 0..n {
            let v = eig.eigenvectors.data[r * n + k];
            scaled.data[r * n + k] = c64::new(v.re * s, v.im * s);
        }
    }
    let mut out = cmatmul_ab_herm(&scaled, &eig.eigenvectors);
    out.symmetrize_herm();
    Ok(out)
}

/// In-place radix-2 Cooley-Tukey FFT (`inverse == false` uses `exp(-2πi k n / N)`).
fn fft_radix2_inplace(buf: &mut [c64], inverse: bool) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two());
    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let ang = sign * 2.0 * PI / (len as f64);
        let wlen = c64::new(ang.cos(), ang.sin());
        for start in (0..n).step_by(len) {
            let mut w = c64::new(1.0, 0.0);
            for k in 0..half {
                let u = buf[start + k];
                let v = buf[start + k + half] * w;
                buf[start + k] = u + v;
                buf[start + k + half] = u - v;
                w *= wlen;
            }
        }
        len <<= 1;
    }
    if inverse {
        let inv_n = 1.0 / (n as f64);
        for v in buf.iter_mut() {
            v.re *= inv_n;
            v.im *= inv_n;
        }
    }
}

/// In-place 1D FFT supporting arbitrary length `n` via radix-2 (power of two) or Bluestein chirp-z.
pub fn fft1d_inplace(buf: &mut [c64], inverse: bool) {
    let n = buf.len();
    if n <= 1 {
        return;
    }
    if n.is_power_of_two() {
        fft_radix2_inplace(buf, inverse);
        return;
    }
    // Bluestein's algorithm
    let m: usize = (2 * n - 1).next_power_of_two();
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut chirp = Vec::with_capacity(n);
    for k in 0..n {
        let kk = ((k * k) % (2 * n)) as f64;
        let ang = sign * PI * kk / (n as f64);
        chirp.push(c64::new(ang.cos(), ang.sin()));
    }
    let mut a = vec![c64::new(0.0, 0.0); m];
    let mut b = vec![c64::new(0.0, 0.0); m];
    for k in 0..n {
        a[k] = buf[k] * chirp[k];
        b[k] = chirp[k].conj();
    }
    for k in 1..n {
        b[m - k] = chirp[k].conj();
    }
    fft_radix2_inplace(&mut a, false);
    fft_radix2_inplace(&mut b, false);
    for i in 0..m {
        a[i] *= b[i];
    }
    fft_radix2_inplace(&mut a, true);
    let scale = if inverse { 1.0 / (n as f64) } else { 1.0 };
    for k in 0..n {
        let v = a[k] * chirp[k];
        buf[k] = c64::new(v.re * scale, v.im * scale);
    }
}

/// In-place 3D FFT on row-major `[nx, ny, nz]` complex buffer (`idx = (ix * ny + iy) * nz + iz`).
pub fn fft3d_inplace(data: &mut [c64], dims: [usize; 3], inverse: bool) {
    let [nx, ny, nz] = dims;
    debug_assert_eq!(data.len(), nx * ny * nz);
    // Transform along z (contiguous)
    for ix in 0..nx {
        for iy in 0..ny {
            let off = (ix * ny + iy) * nz;
            fft1d_inplace(&mut data[off..off + nz], inverse);
        }
    }
    // Transform along y
    let mut tmp_y = vec![c64::new(0.0, 0.0); ny];
    for ix in 0..nx {
        for iz in 0..nz {
            for iy in 0..ny {
                tmp_y[iy] = data[(ix * ny + iy) * nz + iz];
            }
            fft1d_inplace(&mut tmp_y, inverse);
            for iy in 0..ny {
                data[(ix * ny + iy) * nz + iz] = tmp_y[iy];
            }
        }
    }
    // Transform along x
    let mut tmp_x = vec![c64::new(0.0, 0.0); nx];
    for iy in 0..ny {
        for iz in 0..nz {
            for ix in 0..nx {
                tmp_x[ix] = data[(ix * ny + iy) * nz + iz];
            }
            fft1d_inplace(&mut tmp_x, inverse);
            for ix in 0..nx {
                data[(ix * ny + iy) * nz + iz] = tmp_x[ix];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_eigh_herm_and_inv_sqrt() {
        let mut a = CMatrix2D::zeros(3, 3);
        a.set(0, 0, c64::new(4.0, 0.0));
        a.set(1, 1, c64::new(5.0, 0.0));
        a.set(2, 2, c64::new(6.0, 0.0));
        a.set(0, 1, c64::new(0.3, -0.4));
        a.set(1, 0, c64::new(0.3, 0.4));
        a.set(1, 2, c64::new(-0.2, 0.5));
        a.set(2, 1, c64::new(-0.2, -0.5));
        assert!(a.herm_frobenius_error() < 1e-15);

        let eig = eigh_herm(&a).unwrap();
        let av = cmatmul(&a, &eig.eigenvectors);
        for r in 0..3 {
            for c in 0..3 {
                let d = av.get(r, c) - eig.eigenvectors.get(r, c) * c64::new(eig.eigenvalues[c], 0.0);
                assert!(d.re.hypot(d.im) < 1e-13);
            }
        }
        let inv_s = herm_inv_sqrt(&a).unwrap();
        let id = cmatmul(&cmatmul(&inv_s, &a), &inv_s);
        assert!(id.rms_diff(&CMatrix2D::identity(3)) < 1e-13);
    }

    #[test]
    fn test_fft3d_roundtrip() {
        let dims = [4, 6, 5];
        let mut buf: Vec<c64> = (0..(4 * 6 * 5))
            .map(|i| c64::new((i as f64 * 0.37).sin(), (i as f64 * 0.21).cos()))
            .collect();
        let orig = buf.clone();
        fft3d_inplace(&mut buf, dims, false);
        fft3d_inplace(&mut buf, dims, true);
        let max_err = orig
            .iter()
            .zip(&buf)
            .map(|(a, b)| (a.re - b.re).hypot(a.im - b.im))
            .fold(0.0f64, f64::max);
        assert!(max_err < 1e-13, "fft3d err={max_err}");
    }
}
