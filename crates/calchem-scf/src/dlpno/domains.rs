//! Shared data structures, PAO-space overlap algebra, local metric caches,
//! 3-center integral builders, DOI quadrature, and GPU-gated BLAS helpers for DLPNO.

use calchem_basis::spherical::shell_cart_to_sph;
use calchem_basis::{BasisSet, ShellType};
use calchem_dft::ao_grid::{eval_aos_grad, PrecomputedAoShell};
use calchem_dft::{GridLevel, MolecularGrid};
use calchem_int::density_fitting::{shell_3center_block_into, AuxiliaryBasisSet};
use calchem_model::{CalcError, Molecule};
use calchem_tensor::{
    eigh_symmetric_seq, gemm_nn_into, gemm_nt_into, gemm_tn_into, Matrix2D,
};
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};

/// Minimum FLOP-proxy (`m * n * k`) for a single unbatched `cuBLAS` DGEMM call.
/// Below this threshold (~`256×256×256`), CPU `faer` AVX2/AVX-512 beats PCIe round-trip latency.
pub(crate) const DLPNO_SINGLE_GEMM_GPU_MIN_WORK: usize = 16_000_000;

/// Maximum memory reserved for a deduplicated local metric cache (512 MiB).
pub(crate) const METRIC_CACHE_MAX_BYTES: usize = 1024 << 20;

/// Transposes row-major `(rows, cols)` into `(cols, rows)`.
#[inline]
pub(crate) fn transpose_into(rows: usize, cols: usize, src: &[f64], dst: &mut [f64]) {
    for r in 0..rows {
        let srow = &src[r * cols..(r + 1) * cols];
        for c in 0..cols {
            dst[c * rows + r] = srow[c];
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn dlpno_gemm_nn(
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    b: &[f64],
    c: &mut [f64],
    use_gpu: bool,
    gpu_k: &AtomicUsize,
    gpu_fb: &AtomicUsize,
) {
    if m == 0 || n == 0 || k == 0 {
        c.fill(0.0);
        return;
    }
    if use_gpu && m.saturating_mul(n).saturating_mul(k) >= DLPNO_SINGLE_GEMM_GPU_MIN_WORK {
        let bytes = (m * k + k * n + m * n).saturating_mul(8);
        if calchem_cuda::is_cuda_available() && bytes <= calchem_cuda::resolve_gpu_memory_limit() {
            match calchem_cuda::linalg::cublas_dgemm_row_major(
                m, n, k, 1.0, a, false, b, false, 0.0, c,
            ) {
                Ok(true) => {
                    gpu_k.fetch_add(1, Ordering::Relaxed);
                    return;
                }
                _ => {
                    gpu_fb.fetch_add(1, Ordering::Relaxed);
                }
            }
        } else {
            gpu_fb.fetch_add(1, Ordering::Relaxed);
        }
    }
    gemm_nn_into(m, n, k, a, b, c);
}

#[allow(dead_code)]
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn dlpno_gemm_nt(
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    b: &[f64],
    c: &mut [f64],
    use_gpu: bool,
    gpu_k: &AtomicUsize,
    gpu_fb: &AtomicUsize,
) {
    if m == 0 || n == 0 || k == 0 {
        c.fill(0.0);
        return;
    }
    if use_gpu && m.saturating_mul(n).saturating_mul(k) >= DLPNO_SINGLE_GEMM_GPU_MIN_WORK {
        let bytes = (m * k + n * k + m * n).saturating_mul(8);
        if calchem_cuda::is_cuda_available() && bytes <= calchem_cuda::resolve_gpu_memory_limit() {
            match calchem_cuda::linalg::cublas_dgemm_row_major(
                m, n, k, 1.0, a, false, b, true, 0.0, c,
            ) {
                Ok(true) => {
                    gpu_k.fetch_add(1, Ordering::Relaxed);
                    return;
                }
                _ => {
                    gpu_fb.fetch_add(1, Ordering::Relaxed);
                }
            }
        } else {
            gpu_fb.fetch_add(1, Ordering::Relaxed);
        }
    }
    gemm_nt_into(m, n, k, a, b, c);
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn dlpno_gemm_tn(
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    b: &[f64],
    c: &mut [f64],
    use_gpu: bool,
    gpu_k: &AtomicUsize,
    gpu_fb: &AtomicUsize,
) {
    if m == 0 || n == 0 || k == 0 {
        c.fill(0.0);
        return;
    }
    if use_gpu && m.saturating_mul(n).saturating_mul(k) >= DLPNO_SINGLE_GEMM_GPU_MIN_WORK {
        let bytes = (k * m + k * n + m * n).saturating_mul(8);
        if calchem_cuda::is_cuda_available() && bytes <= calchem_cuda::resolve_gpu_memory_limit() {
            match calchem_cuda::linalg::cublas_dgemm_row_major(
                m, n, k, 1.0, a, true, b, false, 0.0, c,
            ) {
                Ok(true) => {
                    gpu_k.fetch_add(1, Ordering::Relaxed);
                    return;
                }
                _ => {
                    gpu_fb.fetch_add(1, Ordering::Relaxed);
                }
            }
        } else {
            gpu_fb.fetch_add(1, Ordering::Relaxed);
        }
    }
    gemm_tn_into(m, n, k, a, b, c);
}

// ============================================================================
// Small linear algebra & DIIS helpers
// ============================================================================

pub(crate) struct AmpDiis {
    max_vecs: usize,
    vecs: Vec<Vec<f64>>,
    errs: Vec<Vec<f64>>,
}

impl AmpDiis {
    pub(crate) fn new(max_vecs: usize) -> Self {
        Self {
            max_vecs: max_vecs.clamp(2, 16),
            vecs: Vec::new(),
            errs: Vec::new(),
        }
    }

    pub(crate) fn update(&mut self, amp: Vec<f64>, err: Vec<f64>) -> Vec<f64> {
        let fallback = amp.clone();
        self.vecs.push(amp);
        self.errs.push(err);
        if self.vecs.len() > self.max_vecs {
            self.vecs.remove(0);
            self.errs.remove(0);
        }
        let n = self.vecs.len();
        if n < 2 {
            return fallback;
        }
        let m = n + 1;
        let mut b = vec![0.0f64; m * m];
        for i in 0..n {
            for j in i..n {
                let d: f64 = self.errs[i]
                    .iter()
                    .zip(&self.errs[j])
                    .map(|(x, y)| x * y)
                    .sum();
                b[i * m + j] = d;
                b[j * m + i] = d;
            }
            b[i * m + n] = -1.0;
            b[n * m + i] = -1.0;
        }
        let mut rhs = vec![0.0f64; m];
        rhs[n] = -1.0;
        let Some(coeffs) = solve_linear_pivoted(m, &mut b, &mut rhs) else {
            return fallback;
        };
        if coeffs.iter().any(|c| !c.is_finite() || c.abs() > 1e3) {
            return fallback;
        }
        let len = self.vecs[0].len();
        let mut out = vec![0.0f64; len];
        for (k, &ck) in coeffs[..n].iter().enumerate() {
            let vk = &self.vecs[k];
            for idx in 0..len {
                out[idx] += ck * vk[idx];
            }
        }
        out
    }
}

pub(crate) fn solve_linear_pivoted(n: usize, a: &mut [f64], b: &mut [f64]) -> Option<Vec<f64>> {
    for col in 0..n {
        let mut piv_row = col;
        let mut max_abs = a[col * n + col].abs();
        for r in (col + 1)..n {
            let v = a[r * n + col].abs();
            if v > max_abs {
                max_abs = v;
                piv_row = r;
            }
        }
        if max_abs < 1e-18 || !max_abs.is_finite() {
            return None;
        }
        if piv_row != col {
            for k in col..n {
                a.swap(col * n + k, piv_row * n + k);
            }
            b.swap(col, piv_row);
        }
        let piv = a[col * n + col];
        for r in (col + 1)..n {
            let f = a[r * n + col] / piv;
            a[r * n + col] = 0.0;
            for k in (col + 1)..n {
                a[r * n + k] -= f * a[col * n + k];
            }
            b[r] -= f * b[col];
        }
    }
    let mut x = vec![0.0f64; n];
    for r in (0..n).rev() {
        let mut s = b[r];
        for k in (r + 1)..n {
            s -= a[r * n + k] * x[k];
        }
        x[r] = s / a[r * n + r];
    }
    Some(x)
}

#[inline]
pub(crate) fn pair_key(i: usize, j: usize) -> (usize, usize) {
    if i >= j {
        (i, j)
    } else {
        (j, i)
    }
}

#[inline]
pub(crate) fn sym_idx(a: usize, b: usize) -> usize {
    if a >= b {
        a * (a + 1) / 2 + b
    } else {
        b * (b + 1) / 2 + a
    }
}

pub(crate) fn sorted_union(a: &[usize], b: &[usize]) -> Vec<usize> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => {
                out.push(a[i]);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                out.push(b[j]);
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                out.push(a[i]);
                i += 1;
                j += 1;
            }
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    out
}

pub(crate) fn sorted_union3(a: &[usize], b: &[usize], c: &[usize]) -> Vec<usize> {
    sorted_union(&sorted_union(a, b), c)
}

/// Computes symmetric matrix power `V^{-1/2}` (row-major `n_eff × n`) from an SPD matrix `v`.
pub(crate) fn metric_inv_sqrt_rect(
    v: &Matrix2D,
    eig_thresh: f64,
) -> Result<(Vec<f64>, usize), CalcError> {
    let n = v.rows;
    let eig = eigh_symmetric_seq(v)?;
    let mut kept = Vec::with_capacity(n);
    for (k, &ev) in eig.eigenvalues.iter().enumerate() {
        if ev > eig_thresh {
            kept.push((k, 1.0 / ev.sqrt()));
        }
    }
    let n_eff = kept.len();
    if n_eff == 0 {
        return Err(CalcError::LinearAlgebra(
            "DLPNO local auxiliary metric has no positive eigenvalues".into(),
        ));
    }
    let mut out = vec![0.0f64; n_eff * n];
    for (r, &(k, inv_s)) in kept.iter().enumerate() {
        for c in 0..n {
            out[r * n + c] = inv_s * eig.eigenvectors.get(c, k);
        }
    }
    Ok((out, n_eff))
}

/// Computes `V^{1/2}` (`n_sph × n_eff`) matching `build_spherical_metric_inv_sqrt`.
pub(crate) fn metric_sqrt_rect(
    v: &Matrix2D,
    eig_thresh: f64,
) -> Result<(Vec<f64>, usize), CalcError> {
    let n = v.rows;
    let eig = eigh_symmetric_seq(v)?;
    let mut kept = Vec::with_capacity(n);
    for (k, &ev) in eig.eigenvalues.iter().enumerate() {
        if ev > eig_thresh {
            kept.push((k, ev.sqrt()));
        }
    }
    let n_eff = kept.len();
    if n_eff == 0 {
        return Err(CalcError::LinearAlgebra(
            "DLPNO global auxiliary metric has no positive eigenvalues".into(),
        ));
    }
    let mut out = vec![0.0f64; n * n_eff];
    for r in 0..n {
        for (c, &(k, s)) in kept.iter().enumerate() {
            out[r * n_eff + c] = eig.eigenvectors.get(r, k) * s;
        }
    }
    Ok((out, n_eff))
}

/// Sequential `V^{-1/2}` (`n_eff × n`) using `eigh_symmetric_seq` (safe inside Rayon `par_iter`).
pub(crate) fn metric_inv_sqrt_rect_seq(
    v: &Matrix2D,
    eig_thresh: f64,
) -> Result<(Vec<f64>, usize), CalcError> {
    let n = v.rows;
    let eig = eigh_symmetric_seq(v)?;
    let mut kept = Vec::with_capacity(n);
    for (k, &ev) in eig.eigenvalues.iter().enumerate() {
        if ev > eig_thresh {
            kept.push((k, 1.0 / ev.sqrt()));
        }
    }
    let n_eff = kept.len();
    if n_eff == 0 {
        return Err(CalcError::LinearAlgebra(
            "DLPNO local auxiliary metric has no positive eigenvalues".into(),
        ));
    }
    let mut out = vec![0.0f64; n_eff * n];
    for (r, &(k, inv_s)) in kept.iter().enumerate() {
        for c in 0..n {
            out[r * n + c] = inv_s * eig.eigenvectors.get(c, k);
        }
    }
    Ok((out, n_eff))
}

/// Bounded, deduplicated cache of local auxiliary inverse-sqrt metrics `V_fit^{-1/2}`.
pub(crate) struct MetricCache {
    max_bytes: usize,
    used_bytes: AtomicUsize,
    map: RwLock<HashMap<Vec<usize>, Arc<(Vec<f64>, usize)>>>,
}

impl MetricCache {
    pub(crate) fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            used_bytes: AtomicUsize::new(0),
            map: RwLock::new(HashMap::new()),
        }
    }

    pub(crate) fn insert_precomputed(&self, fit: Vec<usize>, val: Arc<(Vec<f64>, usize)>) {
        let bytes = val.0.len().saturating_mul(8);
        self.used_bytes.fetch_add(bytes, Ordering::Relaxed);
        if let Ok(mut guard) = self.map.write() {
            guard.insert(fit, val);
        }
    }

    pub(crate) fn prepopulate(
        &self,
        unique_fits_by_freq: &[Vec<usize>],
        v_sph: &Matrix2D,
    ) -> Result<usize, CalcError> {
        let mut to_compute = Vec::new();
        let mut projected = self.used_bytes.load(Ordering::Relaxed);
        {
            let guard = self.map.read().unwrap_or_else(|e| e.into_inner());
            for fit in unique_fits_by_freq {
                if guard.contains_key(fit) {
                    continue;
                }
                let est_bytes = fit.len().saturating_mul(fit.len()).saturating_mul(8);
                if projected.saturating_add(est_bytes) > self.max_bytes && !to_compute.is_empty() {
                    break;
                }
                if projected.saturating_add(est_bytes) > self.max_bytes
                    && self.used_bytes.load(Ordering::Relaxed) > 0
                {
                    break;
                }
                projected = projected.saturating_add(est_bytes);
                to_compute.push(fit.clone());
            }
        }
        let computed: Vec<(Vec<usize>, Arc<(Vec<f64>, usize)>)> = to_compute
            .into_par_iter()
            .map(|fit| -> Result<(Vec<usize>, Arc<(Vec<f64>, usize)>), CalcError> {
                let n_qr = fit.len();
                let mut v_loc = Matrix2D::zeros(n_qr, n_qr);
                for (r, &qr) in fit.iter().enumerate() {
                    for (c, &qc) in fit.iter().enumerate() {
                        v_loc.set(r, c, v_sph.get(qr, qc));
                    }
                }
                let m = metric_inv_sqrt_rect(&v_loc, 1e-12)?;
                Ok((fit, Arc::new(m)))
            })
            .collect::<Result<Vec<_>, CalcError>>()?;
        let count = computed.len();
        let mut added_bytes = 0usize;
        {
            let mut guard = self.map.write().unwrap_or_else(|e| e.into_inner());
            for (fit, val) in computed {
                added_bytes = added_bytes.saturating_add(val.0.len().saturating_mul(8));
                guard.insert(fit, val);
            }
        }
        self.used_bytes.fetch_add(added_bytes, Ordering::Relaxed);
        Ok(count)
    }

    pub(crate) fn get_cached(&self, fit: &[usize]) -> Option<Arc<(Vec<f64>, usize)>> {
        let guard = self.map.read().unwrap_or_else(|e| e.into_inner());
        guard.get(fit).map(Arc::clone)
    }

    pub(crate) fn get_or_compute(
        &self,
        fit: &[usize],
        v_sph: &Matrix2D,
    ) -> Result<Arc<(Vec<f64>, usize)>, CalcError> {
        if let Some(hit) = self.get_cached(fit) {
            return Ok(hit);
        }
        let n_qr = fit.len();
        let mut v_loc = Matrix2D::zeros(n_qr, n_qr);
        for (r, &qr) in fit.iter().enumerate() {
            for (c, &qc) in fit.iter().enumerate() {
                v_loc.set(r, c, v_sph.get(qr, qc));
            }
        }
        Ok(Arc::new(metric_inv_sqrt_rect(&v_loc, 1e-12)?))
    }
}

/// Returns a pair's local metric `V_loc^{-1/2}` (zero-copy `Arc` hit for Strong pairs).
pub(crate) fn get_pair_v_loc(
    p: &DlpnoPair,
    v_sph: &Matrix2D,
) -> Result<Arc<(Vec<f64>, usize)>, CalcError> {
    if let Some(ref arc) = p.v_loc_metric {
        return Ok(Arc::clone(arc));
    }
    let n_qr = p.fit_ij.len();
    let mut v_loc = Matrix2D::zeros(n_qr, n_qr);
    for (r, &qr) in p.fit_ij.iter().enumerate() {
        for (c, &qc) in p.fit_ij.iter().enumerate() {
            v_loc.set(r, c, v_sph.get(qr, qc));
        }
    }
    Ok(Arc::new(metric_inv_sqrt_rect(&v_loc, 1e-12)?))
}

/// Computes `B^{(p)}_{m, col_occ, R}` of shape `(o, n_q_eff)` on the fly from shared `raw_occ_occ`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_b_oo_col_into(
    fit_ij: &[usize],
    v_loc_inv_sqrt: &[f64],
    n_q_eff: usize,
    raw_occ_occ: &[f64],
    o: usize,
    n_aux_sph: usize,
    col_occ: usize,
    raw_col: &mut Vec<f64>,
    out: &mut Vec<f64>,
) {
    let n_qr = fit_ij.len();
    raw_col.resize(o * n_qr, 0.0);
    for m in 0..o {
        let src = &raw_occ_occ[(m * o + col_occ) * n_aux_sph..(m * o + col_occ + 1) * n_aux_sph];
        let dst = &mut raw_col[m * n_qr..(m + 1) * n_qr];
        for (cq, &gq) in fit_ij.iter().enumerate() {
            dst[cq] = src[gq];
        }
    }
    out.resize(o * n_q_eff, 0.0);
    gemm_nt_into(o, n_q_eff, n_qr, raw_col, v_loc_inv_sqrt, out);
}

/// Computes `U^T * M * U` for `u: (n_in, n_out)`, `m: (n_in, n_in)`, `out: (n_out, n_out)`.
pub(crate) fn congruent_transform_scratch(
    n_in: usize,
    n_out: usize,
    u: &[f64],
    m: &[f64],
    tmp: &mut Vec<f64>,
    out: &mut [f64],
) {
    tmp.resize(n_in * n_out, 0.0);
    gemm_nn_into(n_in, n_out, n_in, m, u, &mut tmp[..n_in * n_out]);
    gemm_tn_into(n_out, n_out, n_in, u, &tmp[..n_in * n_out], out);
}

/// Applies spherical harmonic lift `T_aux^T` to a Cartesian shell block of size `(n_cart, cols)`.
pub(crate) fn cart_to_sph_shell(
    shell_type: ShellType,
    cart_blk: &[f64],
    cols: usize,
    sph_out: &mut [f64],
) {
    match shell_type {
        ShellType::S => {
            sph_out[..cols].copy_from_slice(&cart_blk[..cols]);
        }
        ShellType::P => {
            sph_out[..3 * cols].copy_from_slice(&cart_blk[..3 * cols]);
        }
        ShellType::D => {
            let (_, _, t) = shell_cart_to_sph(ShellType::D);
            for s in 0..5 {
                let dst = &mut sph_out[s * cols..(s + 1) * cols];
                dst.fill(0.0);
                for c in 0..6 {
                    let w = t[c * 5 + s];
                    if w != 0.0 {
                        let src = &cart_blk[c * cols..(c + 1) * cols];
                        for j in 0..cols {
                            dst[j] += w * src[j];
                        }
                    }
                }
            }
        }
        ShellType::F => {
            let (_, _, t) = shell_cart_to_sph(ShellType::F);
            for s in 0..7 {
                let dst = &mut sph_out[s * cols..(s + 1) * cols];
                dst.fill(0.0);
                for c in 0..10 {
                    let w = t[c * 7 + s];
                    if w != 0.0 {
                        let src = &cart_blk[c * cols..(c + 1) * cols];
                        for j in 0..cols {
                            dst[j] += w * src[j];
                        }
                    }
                }
            }
        }
        ShellType::G => {
            let (_, _, t) = shell_cart_to_sph(ShellType::G);
            for s in 0..9 {
                let dst = &mut sph_out[s * cols..(s + 1) * cols];
                dst.fill(0.0);
                for c in 0..15 {
                    let w = t[c * 9 + s];
                    if w != 0.0 {
                        let src = &cart_blk[c * cols..(c + 1) * cols];
                        for j in 0..cols {
                            dst[j] += w * src[j];
                        }
                    }
                }
            }
        }
    }
}

/// Computes `(sph_off, n_sph)` for each auxiliary shell and per-atom spherical aux indices.
pub(crate) fn build_aux_sph_layout(
    aux: &AuxiliaryBasisSet,
    n_atoms: usize,
) -> (Vec<usize>, usize, Vec<Vec<usize>>) {
    let mut shell_sph_off = Vec::with_capacity(aux.shells.len());
    let mut atom_sph = vec![Vec::new(); n_atoms];
    let mut off = 0usize;
    for sh in &aux.shells {
        let ns = sh.shell_type.n_ao_spherical();
        shell_sph_off.push(off);
        if sh.atom_index < n_atoms {
            for s in 0..ns {
                atom_sph[sh.atom_index].push(off + s);
            }
        }
        off += ns;
    }
    (shell_sph_off, off, atom_sph)
}

/// Computes raw spherical 3-center integrals `raw_occ_ao` (`n_aux_sph × o × n_ao`) directly.
pub(crate) fn compute_raw_occ_ao_direct(
    primary: &BasisSet,
    aux: &AuxiliaryBasisSet,
    c_lmo: &[f64],
    o: usize,
    shell_sph_off: &[usize],
    n_aux_sph: usize,
    pairs: &[(usize, usize)],
) -> Vec<f64> {
    let n_ao = primary.n_ao;
    let o_n = o * n_ao;
    let mut out = vec![0.0f64; n_aux_sph * o_n];

    let mut slices: Vec<&mut [f64]> = Vec::with_capacity(aux.shells.len());
    let mut rem = out.as_mut_slice();
    for sh in &aux.shells {
        let len = sh.shell_type.n_ao_spherical() * o_n;
        let (head, tail) = rem.split_at_mut(len);
        slices.push(head);
        rem = tail;
    }
    let _ = shell_sph_off;

    slices.into_par_iter().enumerate().for_each(|(p_idx, dst_sph)| {
        let p_sh = &aux.shells[p_idx];
        let np = p_sh.n_functions();
        let mut cart = vec![0.0f64; np * o_n];
        let mut blk3c = Vec::new();
        for &(si, sj) in pairs {
            let sh_i = &primary.shells[si];
            let sh_j = &primary.shells[sj];
            let ni = sh_i.n_functions();
            let nj = sh_j.n_functions();
            let oi = sh_i.ao_offset;
            let oj = sh_j.ao_offset;
            shell_3center_block_into(p_sh, sh_i, sh_j, &mut blk3c);
            let sym = si != sj;
            for p in 0..np {
                let h_p = &mut cart[p * o_n..(p + 1) * o_n];
                let b_p = &blk3c[p * ni * nj..(p + 1) * ni * nj];
                for ii in 0..ni {
                    let mu = oi + ii;
                    let c_mu = &c_lmo[mu * o..(mu + 1) * o];
                    for jj in 0..nj {
                        let val = b_p[ii * nj + jj];
                        if val.abs() < 1e-14 {
                            continue;
                        }
                        let nu = oj + jj;
                        for i_loc in 0..o {
                            h_p[i_loc * n_ao + nu] += val * c_mu[i_loc];
                        }
                    }
                }
                if sym {
                    for jj in 0..nj {
                        let nu = oj + jj;
                        let c_nu = &c_lmo[nu * o..(nu + 1) * o];
                        for ii in 0..ni {
                            let val = b_p[ii * nj + jj];
                            if val.abs() < 1e-14 {
                                continue;
                            }
                            let mu = oi + ii;
                            for i_loc in 0..o {
                                h_p[i_loc * n_ao + mu] += val * c_nu[i_loc];
                            }
                        }
                    }
                }
            }
        }
        cart_to_sph_shell(p_sh.shell_type, &cart, o_n, dst_sph);
    });

    out
}

/// Computes a chunk `[p0..p0+p_len]` of raw spherical 3-center AO integrals `(p_len, n_ao * n_ao)`.
pub(crate) fn compute_raw_p_chunk_ao_direct(
    primary: &BasisSet,
    aux: &AuxiliaryBasisSet,
    shell_sph_off: &[usize],
    p0: usize,
    p_len: usize,
    pairs: &[(usize, usize)],
    out_ao_ao: &mut [f64],
) {
    let n_ao = primary.n_ao;
    let nn = n_ao * n_ao;
    let p1 = p0 + p_len;
    out_ao_ao[..p_len * nn].fill(0.0);

    let active_aux: Vec<usize> = aux
        .shells
        .iter()
        .enumerate()
        .filter(|(idx, sh)| {
            let s0 = shell_sph_off[*idx];
            let s1 = s0 + sh.shell_type.n_ao_spherical();
            s1 > p0 && s0 < p1
        })
        .map(|(idx, _)| idx)
        .collect();

    let shell_results: Vec<(usize, usize, Vec<f64>)> = active_aux
        .into_par_iter()
        .map(|p_idx| {
            let p_sh = &aux.shells[p_idx];
            let np = p_sh.n_functions();
            let ns = p_sh.shell_type.n_ao_spherical();
            let mut cart = vec![0.0f64; np * nn];
            let mut blk3c = Vec::new();
            for &(si, sj) in pairs {
                let sh_i = &primary.shells[si];
                let sh_j = &primary.shells[sj];
                let ni = sh_i.n_functions();
                let nj = sh_j.n_functions();
                let oi = sh_i.ao_offset;
                let oj = sh_j.ao_offset;
                shell_3center_block_into(p_sh, sh_i, sh_j, &mut blk3c);
                let sym = si != sj;
                for p in 0..np {
                    let dst = &mut cart[p * nn..(p + 1) * nn];
                    let b_p = &blk3c[p * ni * nj..(p + 1) * ni * nj];
                    for ii in 0..ni {
                        let mu = oi + ii;
                        for jj in 0..nj {
                            let val = b_p[ii * nj + jj];
                            if val.abs() < 1e-14 {
                                continue;
                            }
                            let nu = oj + jj;
                            dst[mu * n_ao + nu] = val;
                            if sym {
                                dst[nu * n_ao + mu] = val;
                            }
                        }
                    }
                }
            }
            let mut sph = vec![0.0f64; ns * nn];
            cart_to_sph_shell(p_sh.shell_type, &cart, nn, &mut sph);
            (shell_sph_off[p_idx], ns, sph)
        })
        .collect();

    for (s0, ns, sph) in shell_results {
        for s_loc in 0..ns {
            let g = s0 + s_loc;
            if g >= p0 && g < p1 {
                let p_loc = g - p0;
                out_ao_ao[p_loc * nn..(p_loc + 1) * nn]
                    .copy_from_slice(&sph[s_loc * nn..(s_loc + 1) * nn]);
            }
        }
    }
}

/// Computes Differential Overlap Integrals `doi[i, p]` (`o × n_pao`) using a coarse
/// molecular quadrature grid streamed in 1024-point batches.
pub(crate) fn compute_doi_matrix(
    mol: &Molecule,
    primary: &BasisSet,
    c_lmo: &[f64],
    o: usize,
    c_pao: &[f64],
    n_pao: usize,
) -> Vec<f64> {
    let n_ao = primary.n_ao;
    let grid = MolecularGrid::build(mol, GridLevel::Coarse);
    let ao_shells = PrecomputedAoShell::from_basis(primary);
    let chunk_size = 1024usize;
    let n_chunks = grid.points.len().div_ceil(chunk_size);

    let doi_sq: Vec<f64> = (0..n_chunks)
        .into_par_iter()
        .map(|ci| {
            let g0 = ci * chunk_size;
            let g1 = (g0 + chunk_size).min(grid.points.len());
            let ng = g1 - g0;
            let mut w_i = vec![0.0f64; o * ng];
            let mut w_p = vec![0.0f64; n_pao * ng];
            let mut ao_vals = Vec::with_capacity(n_ao);
            for g_loc in 0..ng {
                let pt = &grid.points[g0 + g_loc];
                if pt.weight <= 0.0 {
                    continue;
                }
                let sw = pt.weight.sqrt();
                eval_aos_grad(&ao_shells, pt.coords, &mut ao_vals);
                for i in 0..o {
                    let mut val = 0.0f64;
                    for av in &ao_vals {
                        val += c_lmo[av.mu * o + i] * av.val;
                    }
                    w_i[i * ng + g_loc] = sw * val * val;
                }
                for p in 0..n_pao {
                    let mut val = 0.0f64;
                    for av in &ao_vals {
                        val += c_pao[av.mu * n_pao + p] * av.val;
                    }
                    w_p[p * ng + g_loc] = sw * val * val;
                }
            }
            let mut acc = vec![0.0f64; o * n_pao];
            gemm_nt_into(o, n_pao, ng, &w_i, &w_p, &mut acc);
            acc
        })
        .reduce(
            || vec![0.0f64; o * n_pao],
            |mut a, b| {
                for (x, y) in a.iter_mut().zip(b) {
                    *x += y;
                }
                a
            },
        );

    doi_sq.into_iter().map(|v| v.max(0.0).sqrt()).collect()
}

// ============================================================================
// Pair data structure & PAO-space overlap algebra (zero v-dimension work!)
// ============================================================================

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PairClass {
    Strong,
    Weak,
}

#[allow(dead_code)]
pub(crate) struct DlpnoPair {
    pub(crate) i: usize, // i >= j
    pub(crate) j: usize,
    pub(crate) class: PairClass,
    pub(crate) dom_ij: Vec<usize>,
    pub(crate) fit_ij: Vec<usize>,
    pub(crate) n_orth: usize,
    pub(crate) n_pno: usize,
    pub(crate) eps_pno: Vec<f64>,
    pub(crate) d_pao_to_pno: Vec<f64>, // (n_dom, n_pno)
    pub(crate) c_pno: Vec<f64>,        // (n_ao, n_pno)
    pub(crate) sc_pno: Vec<f64>,       // S_ao * C_pno (n_ao, n_pno)
    pub(crate) k_pno: Vec<f64>,        // (n_pno, n_pno)
    pub(crate) b_i_pno: Vec<f64>,      // (n_pno, n_q)
    pub(crate) b_j_pno: Vec<f64>,      // (n_pno, n_q)
    pub(crate) v_loc_metric: Option<Arc<(Vec<f64>, usize)>>,
    pub(crate) n_q_eff: usize,
    pub(crate) e_sc_full: f64,
    pub(crate) e_sc_pno: f64,
    pub(crate) delta_e_pno: f64,
    // Filled for Strong pairs in CCSD (empty when spilled to `BAbPnoStore` disk backing):
    pub(crate) b_ab_pno: Vec<f64>,
    pub(crate) b_ab_disk_entry: Option<(u64, usize)>,
    // Filled for component-global cross-pair CCSD:
    pub(crate) b_comp_i_pno: Vec<f64>,
    pub(crate) b_comp_j_pno: Vec<f64>,
    pub(crate) comp_id: usize,
}

#[inline]
pub(crate) fn pair_energy_from_amp(fac: f64, n_p: usize, t: &[f64], k: &[f64]) -> f64 {
    let mut e = 0.0f64;
    for a in 0..n_p {
        let ra = a * n_p;
        for b in 0..n_p {
            let tt = 2.0 * t[ra + b] - t[b * n_p + a];
            e += tt * k[ra + b];
        }
    }
    fac * e
}

/// Union-find connected components for the surviving pair graph.
pub(crate) fn connected_components(n: usize, edges: &[(usize, usize)]) -> (Vec<usize>, usize) {
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    for &(u, v) in edges {
        let ru = find(&mut parent, u);
        let rv = find(&mut parent, v);
        if ru != rv {
            if ru < rv {
                parent[rv] = ru;
            } else {
                parent[ru] = rv;
            }
        }
    }
    let mut map = HashMap::new();
    let mut comp_of = vec![0usize; n];
    let mut next_id = 0usize;
    for i in 0..n {
        let r = find(&mut parent, i);
        let id = *map.entry(r).or_insert_with(|| {
            let cur = next_id;
            next_id += 1;
            cur
        });
        comp_of[i] = id;
    }
    (comp_of, next_id)
}

/// Computes `A * B * A^T` into `out` reusing `tmp` scratch.
#[inline]
pub(crate) fn project_mat_scratch(
    n_out: usize,
    n_in: usize,
    a: &[f64],
    b: &[f64],
    tmp: &mut Vec<f64>,
    out: &mut [f64],
) {
    tmp.resize(n_out * n_in, 0.0);
    gemm_nn_into(n_out, n_in, n_in, a, b, &mut tmp[..n_out * n_in]);
    gemm_nt_into(n_out, n_out, n_in, &tmp[..n_out * n_in], a, out);
}

#[allow(dead_code)]
#[inline]
pub(crate) fn project_mat(n_out: usize, n_in: usize, a: &[f64], b: &[f64], out: &mut [f64]) {
    let mut tmp = Vec::new();
    project_mat_scratch(n_out, n_in, a, b, &mut tmp, out);
}

/// Exact PNO overlap `S^{pq} = (D^p)^T S_pao[dom_p, dom_q] D^q` computed solely in PAO space.
pub(crate) fn compute_s_pq_pao_into(
    p: &DlpnoPair,
    q: &DlpnoPair,
    s_pao: &[f64],
    n_pao: usize,
    s_sub: &mut Vec<f64>,
    tmp: &mut Vec<f64>,
    out: &mut [f64],
) {
    let dp = p.dom_ij.len();
    let dq = q.dom_ij.len();
    let np = p.n_pno;
    let nq = q.n_pno;
    if dp == 0 || dq == 0 || np == 0 || nq == 0 {
        out[..np * nq].fill(0.0);
        return;
    }
    s_sub.resize(dp * dq, 0.0);
    for (r, &pr) in p.dom_ij.iter().enumerate() {
        let srow = &s_pao[pr * n_pao..(pr + 1) * n_pao];
        let drow = &mut s_sub[r * dq..(r + 1) * dq];
        for (c, &qc) in q.dom_ij.iter().enumerate() {
            drow[c] = srow[qc];
        }
    }
    tmp.resize(dp * nq, 0.0);
    gemm_nn_into(dp, nq, dq, &s_sub[..dp * dq], &q.d_pao_to_pno, &mut tmp[..dp * nq]);
    gemm_tn_into(np, nq, dp, &p.d_pao_to_pno, &tmp[..dp * nq], &mut out[..np * nq]);
}

/// Returns PNO overlap `S^{p, q}` of shape `(n_p, n_q)`, zero-copy borrowing `s_cache`
/// when `p_idx < q_idx`, transposing when `p_idx > q_idx`, and computing in PAO space on miss.
pub(crate) fn get_s_pq_cow<'a>(
    pairs: &[DlpnoPair],
    s_cache: &'a HashMap<(usize, usize), Vec<f64>>,
    s_pao: &[f64],
    n_pao: usize,
    p_idx: usize,
    q_idx: usize,
    s_sub: &mut Vec<f64>,
    tmp: &mut Vec<f64>,
) -> Cow<'a, [f64]> {
    let np = pairs[p_idx].n_pno;
    let nq = pairs[q_idx].n_pno;
    if p_idx == q_idx {
        let mut eye = vec![0.0f64; np * np];
        for d in 0..np {
            eye[d * np + d] = 1.0;
        }
        return Cow::Owned(eye);
    }
    let (lo, hi) = if p_idx < q_idx {
        (p_idx, q_idx)
    } else {
        (q_idx, p_idx)
    };
    if let Some(cached) = s_cache.get(&(lo, hi)) {
        if p_idx < q_idx {
            Cow::Borrowed(cached.as_slice())
        } else {
            let mut tr = vec![0.0f64; np * nq];
            transpose_into(nq, np, cached, &mut tr);
            Cow::Owned(tr)
        }
    } else {
        let mut smat = vec![0.0f64; np * nq];
        compute_s_pq_pao_into(&pairs[p_idx], &pairs[q_idx], s_pao, n_pao, s_sub, tmp, &mut smat);
        Cow::Owned(smat)
    }
}

/// Fetches `S^{p, q}` into caller-owned buffer `out` (`n_p * n_q`), zero heap alloc on cache hit.
#[allow(clippy::too_many_arguments)]
pub(crate) fn get_s_pq_into(
    pairs: &[DlpnoPair],
    s_cache: &HashMap<(usize, usize), Vec<f64>>,
    s_pao: &[f64],
    n_pao: usize,
    p_idx: usize,
    q_idx: usize,
    s_sub: &mut Vec<f64>,
    tmp: &mut Vec<f64>,
    out: &mut Vec<f64>,
) {
    let np = pairs[p_idx].n_pno;
    let nq = pairs[q_idx].n_pno;
    out.resize(np * nq, 0.0);
    if p_idx == q_idx {
        out[..np * np].fill(0.0);
        for d in 0..np {
            out[d * np + d] = 1.0;
        }
        return;
    }
    let (lo, hi) = if p_idx < q_idx {
        (p_idx, q_idx)
    } else {
        (q_idx, p_idx)
    };
    if let Some(cached) = s_cache.get(&(lo, hi)) {
        if p_idx < q_idx {
            out[..np * nq].copy_from_slice(cached);
        } else {
            transpose_into(nq, np, cached, &mut out[..np * nq]);
        }
    } else {
        compute_s_pq_pao_into(
            &pairs[p_idx],
            &pairs[q_idx],
            s_pao,
            n_pao,
            s_sub,
            tmp,
            &mut out[..np * nq],
        );
    }
}

/// Writes `T^{a, b}` in pair `idx` orientation into `out` (zero heap alloc).
#[inline]
pub(crate) fn oriented_t_into(
    pairs: &[DlpnoPair],
    idx: usize,
    a: usize,
    b: usize,
    t_all: &[Vec<f64>],
    out: &mut Vec<f64>,
) {
    let np = pairs[idx].n_pno;
    let src = &t_all[idx];
    out.resize(np * np, 0.0);
    if a >= b {
        out[..np * np].copy_from_slice(src);
    } else {
        transpose_into(np, np, src, &mut out[..np * np]);
    }
}

/// Writes contravariant `Tt^{a, b} = 2 T^{a, b} - (T^{a, b})^T` oriented for `(a, b)` into `out`.
#[inline]
pub(crate) fn oriented_tt_into(
    pairs: &[DlpnoPair],
    idx: usize,
    a: usize,
    b: usize,
    t_all: &[Vec<f64>],
    out: &mut Vec<f64>,
) {
    let np = pairs[idx].n_pno;
    let src = &t_all[idx];
    out.resize(np * np, 0.0);
    if a >= b {
        for r in 0..np {
            for c in 0..np {
                out[r * np + c] = 2.0 * src[r * np + c] - src[c * np + r];
            }
        }
    } else {
        for r in 0..np {
            for c in 0..np {
                out[r * np + c] = 2.0 * src[c * np + r] - src[r * np + c];
            }
        }
    }
}

/// Returns `T^{a, b}` borrowed if `a >= b`, else transposed owned.
#[allow(dead_code)]
#[inline]
pub(crate) fn oriented_t_cow<'a>(
    pairs: &[DlpnoPair],
    idx: usize,
    a: usize,
    b: usize,
    t_all: &'a [Vec<f64>],
) -> Cow<'a, [f64]> {
    let np = pairs[idx].n_pno;
    let src = &t_all[idx];
    if a >= b {
        Cow::Borrowed(src.as_slice())
    } else {
        let mut tr = vec![0.0f64; np * np];
        transpose_into(np, np, src, &mut tr);
        Cow::Owned(tr)
    }
}

/// Legacy small wrapper keeping call sites concise when a fresh `Vec<f64>` is desired.
#[allow(dead_code)]
#[inline]
pub(crate) fn oriented_tt(
    pairs: &[DlpnoPair],
    idx: usize,
    a: usize,
    b: usize,
    t_all: &[Vec<f64>],
) -> Vec<f64> {
    let mut out = Vec::new();
    oriented_tt_into(pairs, idx, a, b, t_all, &mut out);
    out
}

/// Keeps `get_s_pq_cow` import lints happy if needed.
#[allow(dead_code)]
pub(crate) fn get_s_pq(
    pairs: &[DlpnoPair],
    s_cache: &HashMap<(usize, usize), Vec<f64>>,
    s_pao: &[f64],
    n_pao: usize,
    p_idx: usize,
    q_idx: usize,
) -> Vec<f64> {
    let mut s_sub = Vec::new();
    let mut tmp = Vec::new();
    get_s_pq_cow(pairs, s_cache, s_pao, n_pao, p_idx, q_idx, &mut s_sub, &mut tmp).into_owned()
}

/// Reusable GPU scratch arena for batched Strong-pair PPL contractions (zero alloc per pair!).
pub(crate) struct PplGpuArena {
    d_b: calchem_cuda::linalg::GpuBuf,
    d_t: calchem_cuda::linalg::GpuBuf,
    d_y: calchem_cuda::linalg::GpuBuf,
    d_out: calchem_cuda::linalg::GpuBuf,
}

impl PplGpuArena {
    pub(crate) fn new(max_b_elems: usize, max_pp_elems: usize) -> Option<Self> {
        let need_bytes = (max_b_elems
            .saturating_mul(2)
            .saturating_add(max_pp_elems.saturating_mul(2)))
        .saturating_mul(8);
        if !calchem_cuda::is_cuda_available()
            || need_bytes > calchem_cuda::resolve_gpu_memory_limit().saturating_sub(64usize << 20)
        {
            return None;
        }
        Some(Self {
            d_b: calchem_cuda::linalg::GpuBuf::alloc_f64(max_b_elems)?,
            d_t: calchem_cuda::linalg::GpuBuf::alloc_f64(max_pp_elems)?,
            d_y: calchem_cuda::linalg::GpuBuf::alloc_f64(max_b_elems)?,
            d_out: calchem_cuda::linalg::GpuBuf::alloc_f64(max_pp_elems)?,
        })
    }

    pub(crate) fn run_pair(
        &self,
        n_p: usize,
        n_q: usize,
        b_rca: &[f64],
        t2_t: &[f64],
        out: &mut [f64],
    ) -> bool {
        let pp = n_p * n_p;
        let b_len = n_q * pp;
        if b_len == 0 || b_len > self.d_b.len() || pp > self.d_t.len() {
            return false;
        }
        if !self.d_b.upload_slice(0, &b_rca[..b_len]) || !self.d_t.upload_slice(0, &t2_t[..pp]) {
            return false;
        }
        let r1 = calchem_cuda::linalg::cublas_dgemm_strided_batched_dev(
            n_p,
            n_p,
            n_p,
            1.0,
            &self.d_t,
            0,
            n_p,
            0,
            false,
            &self.d_b,
            0,
            n_p,
            pp as i64,
            false,
            0.0,
            &self.d_y,
            0,
            n_p,
            pp as i64,
            n_q,
        );
        if !matches!(r1, Ok(true)) {
            return false;
        }
        let r2 = calchem_cuda::linalg::cublas_dgemm_dev(
            n_p,
            n_p,
            n_q * n_p,
            1.0,
            &self.d_y,
            0,
            true,
            &self.d_b,
            0,
            false,
            0.0,
            &self.d_out,
            0,
        );
        if !matches!(r2, Ok(true)) {
            return false;
        }
        self.d_out.download_slice(0, &mut out[..pp])
    }
}

/// Evaluates pair-local PPL on CPU into `out` (`+=`).
pub(crate) fn eval_pair_ppl_cpu(
    n_p: usize,
    n_q: usize,
    b_rca: &[f64],
    t2_t: &[f64],
    y_rda: &mut Vec<f64>,
    tmp: &mut Vec<f64>,
    out: &mut [f64],
) {
    let pp = n_p * n_p;
    y_rda.resize(n_q * pp, 0.0);
    for r in 0..n_q {
        let br = &b_rca[r * pp..(r + 1) * pp];
        let yr = &mut y_rda[r * pp..(r + 1) * pp];
        gemm_nn_into(n_p, n_p, n_p, t2_t, br, yr);
    }
    tmp.resize(pp, 0.0);
    gemm_tn_into(n_p, n_p, n_q * n_p, &y_rda[..n_q * pp], b_rca, &mut tmp[..pp]);
    for idx in 0..pp {
        out[idx] += tmp[idx];
    }
}

/// Groups a sorted slice of indices into contiguous `(dst_off, src_start, len)` runs
/// so matrix gathers can use vectorized `copy_from_slice` instead of scalar indirect loads.
#[inline]
pub(crate) fn build_contiguous_runs(indices: &[usize]) -> Vec<(usize, usize, usize)> {
    let mut runs = Vec::new();
    let mut i = 0usize;
    while i < indices.len() {
        let start = indices[i];
        let mut len = 1usize;
        while i + len < indices.len() && indices[i + len] == start + len {
            len += 1;
        }
        runs.push((i, start, len));
        i += len;
    }
    runs
}

/// Builds `B_m_pno` (`n_pno, n_q_eff`) into caller-owned scratch buffers using contiguous `fit_runs` copy.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_b_m_pno_into(
    p: &DlpnoPair,
    fit_runs: &[(usize, usize, usize)],
    m: usize,
    v_loc: &[f64],
    raw_occ_pao: &[f64],
    n_pao: usize,
    n_aux_sph: usize,
    raw_m: &mut Vec<f64>,
    tmp: &mut Vec<f64>,
    out: &mut [f64],
) {
    let n_dom = p.dom_ij.len();
    let n_qr = p.fit_ij.len();
    let np = p.n_pno;
    raw_m.resize(n_dom * n_qr, 0.0);
    let m_base = m * n_pao;
    for (r, &pr) in p.dom_ij.iter().enumerate() {
        let src = &raw_occ_pao[(m_base + pr) * n_aux_sph..(m_base + pr + 1) * n_aux_sph];
        let dst = &mut raw_m[r * n_qr..(r + 1) * n_qr];
        for &(dst_off, src_start, len) in fit_runs {
            dst[dst_off..dst_off + len].copy_from_slice(&src[src_start..src_start + len]);
        }
    }
    tmp.resize(np * n_qr, 0.0);
    gemm_tn_into(np, n_qr, n_dom, &p.d_pao_to_pno, &raw_m[..n_dom * n_qr], &mut tmp[..np * n_qr]);
    gemm_nt_into(np, p.n_q_eff, n_qr, &tmp[..np * n_qr], v_loc, out);
}
