//! `TDDFT-ris` / `TDA-ris`: Minimal s-type auxiliary basis RI excited-state engine
//! (Zhou et al., *J. Chem. Theory Comput.* 2023, 19, 1445; GPU4PySCF 2025-2026).
//!
//! Replaces expensive 4-center / COSX two-electron response integrals `(ia|jb)`, `(ij|ab)`,
//! and `(ib|ja)` inside Davidson sigma-vector contractions with compact minimal s-type RI
//! tensors `B^A_{pq} = sum_P (P | pq) (V^{-1/2})_{PA}` where `n_aux = n_s * n_atoms` (`n_s in 1..=3`).
//! All contractions execute via GPU cuBLAS DGEMM (via `calchem_scf::mp2::matmul_*_maybe_gpu`)
//! with automatic CPU fallback and accurate `gpu_kernel_invocations` / `gpu_fallback_invocations`.

use calchem_basis::BasisSet;
use calchem_dft::XcFunctional;
use calchem_int::ris_aux::{
    build_ris_auxiliary_basis, build_ris_metric_inv_sqrt, compute_ris_3center_mo_raw, RisAuxParams,
};
use calchem_cuda::linalg::{
    cublas_sgemm_dev, cublas_sgemm_strided_batched_dev, is_gpu_linalg_available, GpuBufF32,
};
use calchem_model::{CalcError, Molecule, ScfWavefunction};
use calchem_scf::mp2::{matmul_nn_maybe_gpu, matmul_nt_maybe_gpu};
use calchem_tensor::Matrix2D;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::davidson::{solve_rpa, solve_tda, EigenMode};
use crate::{
    canonicalize_mode_phase, compute_ao_dipole_matrices, ExcitedState, OrbitalTransition,
    SpinManifold, TddftOptions, TddftResult, EV_TO_NM, HARTREE_TO_EV,
};

/// Options specific to `TDDFT-ris` / `TDA-ris`.
#[derive(Debug, Clone, Copy)]
pub struct RisOptions {
    /// Minimal s-type auxiliary basis parameters (`theta`, `n_s`, `eig_thresh`).
    pub aux_params: RisAuxParams,
    /// Enable GPU cuBLAS offload for metric transforms and Davidson contractions.
    pub use_gpu: bool,
    /// Schwarz shell-pair screening threshold for raw 3-center integrals.
    pub screen_tol: f64,
    /// Optional empirical Coulomb scaling factor (default `1.0`).
    pub j_scale: f64,
    /// Optional empirical exchange damping factor (default `1.0`).
    pub k_scale: f64,
}

impl Default for RisOptions {
    fn default() -> Self {
        Self {
            aux_params: RisAuxParams::default(),
            use_gpu: false,
            screen_tol: 1e-10,
            j_scale: 1.0,
            k_scale: 1.0,
        }
    }
}

/// Computes effective HF exchange fraction for global hybrids, range-separated hybrids,
/// pure DFT functionals (`0.0`), and Hartree-Fock (`1.0`).
fn effective_hf_exchange(xc: Option<XcFunctional>) -> f64 {
    match xc {
        None => 1.0,
        Some(func) => {
            if let Some((alpha, beta, _omega)) = func.range_separated_params() {
                (alpha + beta).clamp(0.0, 1.0)
            } else {
                func.exact_exchange_fraction().clamp(0.0, 1.0)
            }
        }
    }
}

/// Extracts a row-major `(n_ao, n_cols)` slice of `mo_coeffs` starting at MO index `col_start`.
fn extract_mo_block(mo_coeffs: &[f64], stride: usize, n_ao: usize, col_start: usize, n_cols: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; n_ao * n_cols];
    for mu in 0..n_ao {
        for c in 0..n_cols {
            out[mu * n_cols + c] = mo_coeffs[mu * stride + col_start + c];
        }
    }
    out
}

/// Transforms raw `(n_aux, n_pq)` 3-center integrals by `M = V^{-1/2}` of shape `(n_eff, n_aux)`
/// to yield `B` of shape `(n_eff, n_pq)` in row-major order.
#[allow(clippy::too_many_arguments)]
fn apply_metric_inv_sqrt(
    m_inv_sqrt: &[f64],
    n_eff: usize,
    n_aux: usize,
    raw: &[f64],
    n_pq: usize,
    use_gpu: bool,
    gpu_k: &AtomicUsize,
    gpu_fb: &AtomicUsize,
) -> Result<Vec<f64>, CalcError> {
    let mut b = vec![0.0f64; n_eff * n_pq];
    matmul_nn_maybe_gpu(
        n_eff,
        n_pq,
        n_aux,
        m_inv_sqrt,
        raw,
        &mut b,
        use_gpu,
        gpu_k,
        gpu_fb,
    )?;
    Ok(b)
}

/// VRAM-resident FP32 workspace for `TDDFT-ris` / `TDA-ris` Davidson contractions.
/// Keeps `B_ov`, `B_oo`, and `B_vv` resident on GPU in `f32` across all Davidson iterations,
/// executing `K_A` and `K_B` via `cublasSgemmStridedBatched` with zero per-`A` HtoD/DtoH
/// (avoiding the 1/64 FP64 throttle on consumer GPUs while preserving sub-meV excitation accuracy).
struct RisGpuCtx {
    n_eff: usize,
    n_occ: usize,
    n_vir: usize,
    n_ov: usize,
    a_chunk: usize,
    d_b_ov: GpuBufF32,
    d_b_oo: Option<GpuBufF32>,
    d_b_vv: Option<GpuBufF32>,
    d_v: GpuBufF32,
    d_g: GpuBufF32,
    d_out: GpuBufF32,
    d_ones: GpuBufF32,
    d_t_batch: Option<GpuBufF32>,
    d_c_batch: Option<GpuBufF32>,
    d_m_batch: Option<GpuBufF32>,
}

impl RisGpuCtx {
    fn try_new(
        b_ov: &[f64],
        b_oo: Option<&[f64]>,
        b_vv: Option<&[f64]>,
        n_eff: usize,
        n_occ: usize,
        n_vir: usize,
    ) -> Option<Self> {
        if !is_gpu_linalg_available() || n_eff == 0 || n_occ == 0 || n_vir == 0 {
            return None;
        }
        let n_ov = n_occ.checked_mul(n_vir)?;
        let has_exx = b_oo.is_some() && b_vv.is_some();
        let tensor_bytes = b_ov
            .len()
            .saturating_add(b_oo.map_or(0, |x| x.len()))
            .saturating_add(b_vv.map_or(0, |x| x.len()))
            .saturating_mul(4);
        let lim = calchem_cuda::resolve_gpu_memory_limit();
        let free = calchem_cuda::get_cuda_memory_info()
            .map(|(f, _)| f)
            .unwrap_or(lim);
        let budget = lim.min(free).saturating_sub(384usize << 20);
        if tensor_bytes.saturating_add(32usize << 20) > budget {
            return None;
        }
        let ws_rem = budget.saturating_sub(tensor_bytes).min(512usize << 20);
        let bytes_per_a = if has_exx {
            (n_ov.saturating_mul(2).saturating_add(n_occ.saturating_mul(n_occ)))
                .saturating_mul(4)
                .max(1)
        } else {
            1
        };
        let a_chunk = if has_exx {
            (ws_rem / bytes_per_a).clamp(1, n_eff)
        } else {
            1
        };

        let to_f32 = |s: &[f64]| -> Vec<f32> { s.iter().map(|&x| x as f32).collect() };
        let d_b_ov = GpuBufF32::upload_f32(&to_f32(b_ov))?;
        let (d_b_oo, d_b_vv, d_t_batch, d_c_batch, d_m_batch) = if has_exx {
            let boo = GpuBufF32::upload_f32(&to_f32(b_oo?))?;
            let bvv = GpuBufF32::upload_f32(&to_f32(b_vv?))?;
            let dt = GpuBufF32::alloc_f32(a_chunk.checked_mul(n_ov)?)?;
            let dc = GpuBufF32::alloc_f32(a_chunk.checked_mul(n_ov)?)?;
            let dm = GpuBufF32::alloc_f32(a_chunk.checked_mul(n_occ.checked_mul(n_occ)?)?)?;
            (Some(boo), Some(bvv), Some(dt), Some(dc), Some(dm))
        } else {
            (None, None, None, None, None)
        };
        let d_v = GpuBufF32::alloc_f32(n_ov)?;
        let d_g = GpuBufF32::alloc_f32(n_eff)?;
        let d_out = GpuBufF32::alloc_f32(n_ov)?;
        let ones = vec![1.0f32; a_chunk.max(1)];
        let d_ones = GpuBufF32::upload_f32(&ones)?;
        Some(Self {
            n_eff,
            n_occ,
            n_vir,
            n_ov,
            a_chunk,
            d_b_ov,
            d_b_oo,
            d_b_vv,
            d_v,
            d_g,
            d_out,
            d_ones,
            d_t_batch,
            d_c_batch,
            d_m_batch,
        })
    }

    fn contract_j(&self, v: &[f64], scale: f64, out: &mut [f64], gpu_k: &AtomicUsize) -> Result<bool, CalcError> {
        if scale.abs() < 1e-15 {
            out.fill(0.0);
            return Ok(true);
        }
        let v32: Vec<f32> = v.iter().map(|&x| x as f32).collect();
        if !self.d_v.upload_slice(0, &v32) {
            return Ok(false);
        }
        // g = B_ov (n_eff x n_ov) * v (n_ov x 1)
        if !cublas_sgemm_dev(self.n_eff, 1, self.n_ov, 1.0, &self.d_b_ov, 0, false, &self.d_v, 0, false, 0.0, &self.d_g, 0)? {
            return Ok(false);
        }
        // out = scale * B_ov^T (n_ov x n_eff) * g (n_eff x 1)
        if !cublas_sgemm_dev(1, self.n_ov, self.n_eff, scale as f32, &self.d_g, 0, false, &self.d_b_ov, 0, false, 0.0, &self.d_out, 0)? {
            return Ok(false);
        }
        gpu_k.fetch_add(2, Ordering::Relaxed);
        let mut out32 = vec![0.0f32; self.n_ov];
        if !self.d_out.download_f32(&mut out32) {
            return Ok(false);
        }
        for (d, &s) in out.iter_mut().zip(out32.iter()) {
            *d = s as f64;
        }
        Ok(true)
    }

    fn contract_ka(&self, v: &[f64], out: &mut [f64], gpu_k: &AtomicUsize) -> Result<bool, CalcError> {
        let (Some(ref boo), Some(ref bvv), Some(ref dt), Some(ref dc)) =
            (&self.d_b_oo, &self.d_b_vv, &self.d_t_batch, &self.d_c_batch)
        else {
            return Ok(false);
        };
        let v32: Vec<f32> = v.iter().map(|&x| x as f32).collect();
        if !self.d_v.upload_slice(0, &v32) || !self.d_out.zero() {
            return Ok(false);
        }
        let oo_sz = self.n_occ * self.n_occ;
        let vv_sz = self.n_vir * self.n_vir;
        let mut a0 = 0usize;
        while a0 < self.n_eff {
            let len_a = self.a_chunk.min(self.n_eff - a0);
            // T[la] = B_oo[a0+la] (o x o) * V (o x v)
            let ok1 = cublas_sgemm_strided_batched_dev(
                self.n_occ, self.n_vir, self.n_occ, 1.0,
                boo, a0 * oo_sz, self.n_occ, oo_sz as i64, false,
                &self.d_v, 0, self.n_vir, 0, false,
                0.0,
                dt, 0, self.n_vir, self.n_ov as i64,
                len_a,
            )?;
            if !ok1 { return Ok(false); }
            // C[la] = T[la] (o x v) * B_vv[a0+la]^T (v x v)
            let ok2 = cublas_sgemm_strided_batched_dev(
                self.n_occ, self.n_vir, self.n_vir, 1.0,
                dt, 0, self.n_vir, self.n_ov as i64, false,
                bvv, a0 * vv_sz, self.n_vir, vv_sz as i64, true,
                0.0,
                dc, 0, self.n_vir, self.n_ov as i64,
                len_a,
            )?;
            if !ok2 { return Ok(false); }
            // out += ones(1 x len_a) * C(len_a x n_ov)
            let ok3 = cublas_sgemm_dev(
                1, self.n_ov, len_a, 1.0,
                &self.d_ones, 0, false,
                dc, 0, false,
                1.0,
                &self.d_out, 0,
            )?;
            if !ok3 { return Ok(false); }
            gpu_k.fetch_add(3, Ordering::Relaxed);
            a0 += len_a;
        }
        let mut out32 = vec![0.0f32; self.n_ov];
        if !self.d_out.download_f32(&mut out32) {
            return Ok(false);
        }
        for (d, &s) in out.iter_mut().zip(out32.iter()) {
            *d = s as f64;
        }
        Ok(true)
    }

    fn contract_kb(&self, v: &[f64], out: &mut [f64], gpu_k: &AtomicUsize) -> Result<bool, CalcError> {
        let (Some(ref dm), Some(ref dc)) = (&self.d_m_batch, &self.d_c_batch) else {
            return Ok(false);
        };
        let v32: Vec<f32> = v.iter().map(|&x| x as f32).collect();
        if !self.d_v.upload_slice(0, &v32) || !self.d_out.zero() {
            return Ok(false);
        }
        let oo_sz = self.n_occ * self.n_occ;
        let mut a0 = 0usize;
        while a0 < self.n_eff {
            let len_a = self.a_chunk.min(self.n_eff - a0);
            // M[la] = B_ov[a0+la] (o x v) * V^T (v x o)
            let ok1 = cublas_sgemm_strided_batched_dev(
                self.n_occ, self.n_occ, self.n_vir, 1.0,
                &self.d_b_ov, a0 * self.n_ov, self.n_vir, self.n_ov as i64, false,
                &self.d_v, 0, self.n_vir, 0, true,
                0.0,
                dm, 0, self.n_occ, oo_sz as i64,
                len_a,
            )?;
            if !ok1 { return Ok(false); }
            // C[la] = M[la] (o x o) * B_ov[a0+la] (o x v)
            let ok2 = cublas_sgemm_strided_batched_dev(
                self.n_occ, self.n_vir, self.n_occ, 1.0,
                dm, 0, self.n_occ, oo_sz as i64, false,
                &self.d_b_ov, a0 * self.n_ov, self.n_vir, self.n_ov as i64, false,
                0.0,
                dc, 0, self.n_vir, self.n_ov as i64,
                len_a,
            )?;
            if !ok2 { return Ok(false); }
            // out += ones(1 x len_a) * C(len_a x n_ov)
            let ok3 = cublas_sgemm_dev(
                1, self.n_ov, len_a, 1.0,
                &self.d_ones, 0, false,
                dc, 0, false,
                1.0,
                &self.d_out, 0,
            )?;
            if !ok3 { return Ok(false); }
            gpu_k.fetch_add(3, Ordering::Relaxed);
            a0 += len_a;
        }
        let mut out32 = vec![0.0f32; self.n_ov];
        if !self.d_out.download_f32(&mut out32) {
            return Ok(false);
        }
        for (d, &s) in out.iter_mut().zip(out32.iter()) {
            *d = s as f64;
        }
        Ok(true)
    }
}

/// Computes `sigma_J[v] = B_ov^T * (B_ov * v)` for a batch of OV vectors.
/// `b_ov` has shape `(n_eff, n_ov)` and `vecs` has `b_len` vectors of length `n_ov`.
#[allow(clippy::too_many_arguments)]
fn contract_ris_j_batch(
    b_ov: &[f64],
    n_eff: usize,
    n_ov: usize,
    vecs: &[Vec<f64>],
    scale: f64,
    use_gpu: bool,
    gpu_k: &AtomicUsize,
    gpu_fb: &AtomicUsize,
) -> Result<Vec<Vec<f64>>, CalcError> {
    let b_len = vecs.len();
    if b_len == 0 || scale.abs() < 1e-15 {
        return Ok(vec![vec![0.0; n_ov]; b_len]);
    }
    // Pack V into (b_len, n_ov) row-major so G = B_ov * V^T has shape (n_eff, b_len)
    let mut v_mat = vec![0.0f64; b_len * n_ov];
    for (k, v) in vecs.iter().enumerate() {
        v_mat[k * n_ov..(k + 1) * n_ov].copy_from_slice(v);
    }
    let mut g = vec![0.0f64; n_eff * b_len];
    matmul_nt_maybe_gpu(
        n_eff, b_len, n_ov, b_ov, &v_mat, &mut g, use_gpu, gpu_k, gpu_fb,
    )?;
    // G^T is (b_len, n_eff); Sigma = G^T * B_ov has shape (b_len, n_ov)
    let mut gt = vec![0.0f64; b_len * n_eff];
    for a in 0..n_eff {
        for k in 0..b_len {
            gt[k * n_eff + a] = scale * g[a * b_len + k];
        }
    }
    let mut sig = vec![0.0f64; b_len * n_ov];
    matmul_nn_maybe_gpu(
        b_len, n_ov, n_eff, &gt, b_ov, &mut sig, use_gpu, gpu_k, gpu_fb,
    )?;
    Ok((0..b_len)
        .map(|k| sig[k * n_ov..(k + 1) * n_ov].to_vec())
        .collect())
}

/// Computes `K_A[v]_{ia} = sum_A sum_{j,b} B_oo[A,i,j] * v[j,b] * B_vv[A,a,b]`.
/// Packs all `b_len` Davidson vectors together and batches the `B_oo * V_pack` DGEMM across
/// auxiliary chunks (up to 128 MiB intermediate slab) so GPU transfers/launches drop from
/// `O(n_eff)` to `O(1)` for typical molecules.
#[allow(clippy::too_many_arguments)]
fn contract_ris_ka_batch(
    b_oo: &[f64],
    b_vv: &[f64],
    n_eff: usize,
    n_occ: usize,
    n_vir: usize,
    vecs: &[Vec<f64>],
    use_gpu: bool,
    gpu_k: &AtomicUsize,
    gpu_fb: &AtomicUsize,
) -> Result<Vec<Vec<f64>>, CalcError> {
    let b_len = vecs.len();
    if b_len == 0 {
        return Ok(Vec::new());
    }
    let n_ov = n_occ * n_vir;
    let oo_sz = n_occ * n_occ;
    let vv_sz = n_vir * n_vir;
    let mut out = vec![vec![0.0f64; n_ov]; b_len];

    // Pack all trial vectors into V_pack[i, k, b] of shape (n_occ, b_len * n_vir)
    let bv = b_len * n_vir;
    let mut v_pack = vec![0.0f64; n_occ * bv];
    for (k, v) in vecs.iter().enumerate() {
        for i in 0..n_occ {
            let src = &v[i * n_vir..(i + 1) * n_vir];
            let dst_off = i * bv + k * n_vir;
            v_pack[dst_off..dst_off + n_vir].copy_from_slice(src);
        }
    }

    const MAX_SLAB_BYTES: usize = 128usize << 20;
    let bytes_per_a = (n_occ * bv)
        .saturating_mul(std::mem::size_of::<f64>())
        .max(1);
    let a_chunk = (MAX_SLAB_BYTES / bytes_per_a).max(1).min(n_eff);

    let mut tmp_all = vec![0.0f64; a_chunk * n_occ * bv];
    let mut tmp_reord = vec![0.0f64; (b_len * n_occ) * n_vir];
    let mut contrib_reord = vec![0.0f64; (b_len * n_occ) * n_vir];

    let mut a0 = 0usize;
    while a0 < n_eff {
        let len_a = a_chunk.min(n_eff - a0);
        let boo_blk = &b_oo[a0 * oo_sz..(a0 + len_a) * oo_sz];
        let tmp_blk = &mut tmp_all[..len_a * n_occ * bv];
        // One batched DGEMM: (len_a * n_occ, n_occ) * (n_occ, b_len * n_vir)
        matmul_nn_maybe_gpu(
            len_a * n_occ,
            bv,
            n_occ,
            boo_blk,
            &v_pack,
            tmp_blk,
            use_gpu,
            gpu_k,
            gpu_fb,
        )?;
        for la in 0..len_a {
            let a = a0 + la;
            let bvv = &b_vv[a * vv_sz..(a + 1) * vv_sz];
            let tmp_pack = &tmp_blk[la * n_occ * bv..(la + 1) * n_occ * bv];
            // Reorder (n_occ, b_len, n_vir) -> (b_len * n_occ, n_vir) for a single B_vv^A multiply
            for k in 0..b_len {
                for i in 0..n_occ {
                    let src_off = i * bv + k * n_vir;
                    let dst_off = (k * n_occ + i) * n_vir;
                    tmp_reord[dst_off..dst_off + n_vir]
                        .copy_from_slice(&tmp_pack[src_off..src_off + n_vir]);
                }
            }
            matmul_nt_maybe_gpu(
                b_len * n_occ,
                n_vir,
                n_vir,
                &tmp_reord,
                bvv,
                &mut contrib_reord,
                use_gpu,
                gpu_k,
                gpu_fb,
            )?;
            for k in 0..b_len {
                let dst = &mut out[k];
                let src = &contrib_reord[k * n_ov..(k + 1) * n_ov];
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d += s;
                }
            }
        }
        a0 += len_a;
    }
    Ok(out)
}

/// Computes `K_B[v]_{ia} = sum_A sum_{j,b} B_ov[A,i,b] * v[j,b] * B_ov[A,j,a]`.
/// Packs all `b_len` Davidson vectors together and batches `B_ov * V_stack^T` directly across
/// auxiliary chunks (up to 128 MiB intermediate slab) since `B_ov` is already contiguous `(n_eff * n_occ, n_vir)`.
#[allow(clippy::too_many_arguments)]
fn contract_ris_kb_batch(
    b_ov: &[f64],
    n_eff: usize,
    n_occ: usize,
    n_vir: usize,
    vecs: &[Vec<f64>],
    use_gpu: bool,
    gpu_k: &AtomicUsize,
    gpu_fb: &AtomicUsize,
) -> Result<Vec<Vec<f64>>, CalcError> {
    let b_len = vecs.len();
    if b_len == 0 {
        return Ok(Vec::new());
    }
    let n_ov = n_occ * n_vir;
    let bo = b_len * n_occ;
    let mut out = vec![vec![0.0f64; n_ov]; b_len];

    // Stack all trial vectors into V_stack of shape (b_len * n_occ, n_vir)
    let mut v_stack = vec![0.0f64; bo * n_vir];
    for (k, v) in vecs.iter().enumerate() {
        v_stack[k * n_ov..(k + 1) * n_ov].copy_from_slice(v);
    }

    const MAX_SLAB_BYTES: usize = 128usize << 20;
    let bytes_per_a = (n_occ * bo)
        .saturating_mul(std::mem::size_of::<f64>())
        .max(1);
    let a_chunk = (MAX_SLAB_BYTES / bytes_per_a).max(1).min(n_eff);

    let mut m_all = vec![0.0f64; a_chunk * n_occ * bo];
    let mut m_reord = vec![0.0f64; bo * n_occ];
    let mut contrib = vec![0.0f64; bo * n_vir];

    let mut a0 = 0usize;
    while a0 < n_eff {
        let len_a = a_chunk.min(n_eff - a0);
        let bov_blk = &b_ov[a0 * n_ov..(a0 + len_a) * n_ov];
        let m_blk = &mut m_all[..len_a * n_occ * bo];
        // One batched DGEMM: (len_a * n_occ, n_vir) * (b_len * n_occ, n_vir)^T
        matmul_nt_maybe_gpu(
            len_a * n_occ,
            bo,
            n_vir,
            bov_blk,
            &v_stack,
            m_blk,
            use_gpu,
            gpu_k,
            gpu_fb,
        )?;
        for la in 0..len_a {
            let a = a0 + la;
            let bov = &b_ov[a * n_ov..(a + 1) * n_ov];
            let m_slice = &m_blk[la * n_occ * bo..(la + 1) * n_occ * bo];
            // Reorder (n_occ, b_len, n_occ) -> (b_len * n_occ, n_occ)
            for k in 0..b_len {
                for i in 0..n_occ {
                    let src_off = i * bo + k * n_occ;
                    let dst_off = (k * n_occ + i) * n_occ;
                    m_reord[dst_off..dst_off + n_occ]
                        .copy_from_slice(&m_slice[src_off..src_off + n_occ]);
                }
            }
            matmul_nn_maybe_gpu(
                bo,
                n_vir,
                n_occ,
                &m_reord,
                bov,
                &mut contrib,
                use_gpu,
                gpu_k,
                gpu_fb,
            )?;
            for k in 0..b_len {
                let dst = &mut out[k];
                let src = &contrib[k * n_ov..(k + 1) * n_ov];
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d += s;
                }
            }
        }
        a0 += len_a;
    }
    Ok(out)
}

/// Computes MO transition dipole integrals `mu_ov[q][i * n_vir + a]` for `q in 0..3`.
fn compute_mo_dipole_ov_from_ao(
    ao_dip: &[Matrix2D; 3],
    c_occ_t: &Matrix2D,
    c_virt: &Matrix2D,
) -> [Vec<f64>; 3] {
    [
        crate::ao_to_ov(&ao_dip[0], c_occ_t, c_virt),
        crate::ao_to_ov(&ao_dip[1], c_occ_t, c_virt),
        crate::ao_to_ov(&ao_dip[2], c_occ_t, c_virt),
    ]
}

fn build_excited_state_list(
    modes: &[EigenMode],
    ground_energy: f64,
    n_occ: usize,
    n_virt: usize,
    multiplicity: usize,
    mo_dip: &[Vec<f64>; 3],
    start_state_idx: usize,
) -> Vec<ExcitedState> {
    let prefix = if multiplicity == 1 { "S" } else { "T" };
    let mut out = Vec::with_capacity(modes.len());
    for (k, mode) in modes.iter().enumerate() {
        let omega = mode.omega;
        let omega_ev = omega * HARTREE_TO_EV;
        let wavelength_nm = if omega_ev > 1e-8 {
            EV_TO_NM / omega_ev
        } else {
            0.0
        };
        let mut dip = [0.0f64; 3];
        if multiplicity == 1 {
            let sqrt2 = std::f64::consts::SQRT_2;
            for (q, dip_q) in dip.iter_mut().enumerate() {
                let acc: f64 = mode
                    .x
                    .iter()
                    .zip(mode.y.iter())
                    .zip(mo_dip[q].iter())
                    .map(|((&x, &y), &m)| (x + y) * m)
                    .sum();
                *dip_q = sqrt2 * acc;
            }
        }
        let d2 = dip[0] * dip[0] + dip[1] * dip[1] + dip[2] * dip[2];
        let osc = if multiplicity == 1 && omega > 0.0 {
            (2.0 / 3.0) * omega * d2
        } else {
            0.0
        };

        let mut dom: Vec<OrbitalTransition> = (0..(n_occ * n_virt))
            .map(|idx| {
                let i = idx / n_virt;
                let a = idx % n_virt;
                let x = mode.x[idx];
                let y = mode.y[idx];
                OrbitalTransition {
                    spin: None,
                    occ_index: i,
                    virt_index: n_occ + a,
                    amplitude_x: x,
                    amplitude_y: y,
                    weight: x * x - y * y,
                }
            })
            .filter(|t| t.weight.abs() >= 0.02)
            .collect();
        dom.sort_by(|a, b| b.weight.abs().total_cmp(&a.weight.abs()));
        dom.truncate(8);

        out.push(ExcitedState {
            state_index: start_state_idx + k + 1,
            manifold_index: k + 1,
            label: format!("{prefix}{}", k + 1),
            multiplicity,
            s_squared: None,
            excitation_energy_hartree: omega,
            residual_norm_hartree: Some(mode.residual_norm),
            excitation_energy_ev: omega_ev,
            total_energy_hartree: ground_energy + omega,
            wavelength_nm,
            transition_dipole_au: dip,
            oscillator_strength: osc,
            velocity_transition_dipole_au: None,
            magnetic_transition_dipole_au: None,
            rotatory_strength_len_cgs: None,
            rotatory_strength_vel_cgs: None,
            dominant_transitions: dom,
            amplitude_x: mode.x.clone(),
            amplitude_y: mode.y.clone(),
        });
    }
    out
}

/// Runs closed-shell `TDDFT-ris` / `TDA-ris` starting from a converged SCF wavefunction.
pub fn run_tddft_ris_from_scf(
    mol: &Molecule,
    basis: &BasisSet,
    wfn: ScfWavefunction,
    xc: Option<XcFunctional>,
    opts: &TddftOptions,
    ris_opts: &RisOptions,
) -> Result<TddftResult, CalcError> {
    let ne = mol.nelectron()?;
    if mol.multiplicity != 1 || !ne.is_multiple_of(2) {
        return Err(CalcError::UnsupportedMethod(
            "TDDFT-ris / TDA-ris currently supports closed-shell singlet references only".into(),
        ));
    }
    if opts.n_states == 0 {
        return Err(CalcError::UnsupportedMethod(
            "TDDFT-ris requires n_states >= 1".into(),
        ));
    }

    let n_ao = basis.n_ao;
    let n_mo = wfn.mo_energies.len();
    let mo_stride = wfn.mo_row_stride().unwrap_or(n_mo);
    let n_occ = ne / 2;
    let n_vir = n_mo.saturating_sub(n_occ);
    if n_occ == 0 || n_vir == 0 {
        return Err(CalcError::LinearAlgebra(
            "TDDFT-ris requires at least one occupied and one virtual MO".into(),
        ));
    }
    let n_ov = n_occ * n_vir;
    let n_roots = opts.n_states.min(n_ov);

    let c_hf = effective_hf_exchange(xc) * ris_opts.k_scale;
    let has_exchange = c_hf.abs() > 1e-12;
    let j_scale_base = ris_opts.j_scale;

    let aux = build_ris_auxiliary_basis(mol, ris_opts.aux_params);
    let (m_inv_sqrt, n_eff) =
        build_ris_metric_inv_sqrt(&aux, ris_opts.aux_params.eig_thresh)?;

    let c_occ_raw = extract_mo_block(&wfn.mo_coefficients, mo_stride, n_ao, 0, n_occ);
    let c_vir_raw = extract_mo_block(&wfn.mo_coefficients, mo_stride, n_ao, n_occ, n_vir);

    let gpu_k = AtomicUsize::new(0);
    let gpu_fb = AtomicUsize::new(0);
    let use_gpu = ris_opts.use_gpu;

    let t_ris_prof = std::time::Instant::now();
    let raw_ov = compute_ris_3center_mo_raw(
        basis,
        &aux,
        &c_occ_raw,
        n_occ,
        &c_vir_raw,
        n_vir,
        ris_opts.screen_tol,
    );
    let b_ov = apply_metric_inv_sqrt(
        &m_inv_sqrt,
        n_eff,
        aux.n_aux,
        &raw_ov,
        n_ov,
        use_gpu,
        &gpu_k,
        &gpu_fb,
    )?;
    let t_bov = t_ris_prof.elapsed().as_secs_f64();

    let (b_oo, b_vv) = if has_exchange {
        let raw_oo = compute_ris_3center_mo_raw(
            basis,
            &aux,
            &c_occ_raw,
            n_occ,
            &c_occ_raw,
            n_occ,
            ris_opts.screen_tol,
        );
        let raw_vv = compute_ris_3center_mo_raw(
            basis,
            &aux,
            &c_vir_raw,
            n_vir,
            &c_vir_raw,
            n_vir,
            ris_opts.screen_tol,
        );
        let boo = apply_metric_inv_sqrt(
            &m_inv_sqrt,
            n_eff,
            aux.n_aux,
            &raw_oo,
            n_occ * n_occ,
            use_gpu,
            &gpu_k,
            &gpu_fb,
        )?;
        let bvv = apply_metric_inv_sqrt(
            &m_inv_sqrt,
            n_eff,
            aux.n_aux,
            &raw_vv,
            n_vir * n_vir,
            use_gpu,
            &gpu_k,
            &gpu_fb,
        )?;
        (Some(boo), Some(bvv))
    } else {
        (None, None)
    };
    if std::env::var_os("CALCHEM_PROFILE").is_some() {
        eprintln!("[ris_prof] b_ov={t_bov:.2}s b_oo_vv={:.2}s", t_ris_prof.elapsed().as_secs_f64() - t_bov);
    }

    let mut diag = vec![0.0f64; n_ov];
    for i in 0..n_occ {
        for a in 0..n_vir {
            diag[i * n_vir + a] = wfn.mo_energies[n_occ + a] - wfn.mo_energies[i];
        }
    }

    let ao_dip = compute_ao_dipole_matrices(basis);
    let c_occ_mat = Matrix2D {
        rows: n_ao,
        cols: n_occ,
        data: c_occ_raw,
    };
    let c_vir_mat = Matrix2D {
        rows: n_ao,
        cols: n_vir,
        data: c_vir_raw,
    };
    let c_occ_t = calchem_tensor::transpose(&c_occ_mat);
    let mo_dip = compute_mo_dipole_ov_from_ao(&ao_dip, &c_occ_t, &c_vir_mat);

    let mut states = Vec::new();
    let mut iters_s = 0usize;
    let mut iters_t = 0usize;

    let ris_gpu = if use_gpu {
        RisGpuCtx::try_new(&b_ov, b_oo.as_deref(), b_vv.as_deref(), n_eff, n_occ, n_vir)
    } else {
        None
    };
    if std::env::var_os("CALCHEM_PROFILE").is_some() {
        eprintln!(
            "[ris] n_occ={n_occ} n_vir={n_vir} n_eff={n_eff} has_exx={has_exchange} gpu_resident={}",
            ris_gpu.is_some()
        );
    }
    let t_dav0 = std::time::Instant::now();

    let run_manifold = |triplet: bool| -> Result<(Vec<EigenMode>, usize), CalcError> {
        if opts.tda {
            let j_fac = if triplet { 0.0 } else { 2.0 * j_scale_base };
            let (mut modes, iters) = solve_tda(
                &diag,
                n_roots,
                opts.max_iter,
                opts.conv_tol,
                opts.force_davidson,
                |vecs| {
                    let j_out = if let Some(ref g) = ris_gpu {
                        let mut res = Vec::with_capacity(vecs.len());
                        for v in vecs {
                            let mut buf = vec![0.0f64; n_ov];
                            if g.contract_j(v, j_fac, &mut buf, &gpu_k).unwrap_or(false) {
                                res.push(buf);
                            } else {
                                res = contract_ris_j_batch(&b_ov, n_eff, n_ov, vecs, j_fac, use_gpu, &gpu_k, &gpu_fb).expect("ris J contraction");
                                break;
                            }
                        }
                        res
                    } else {
                        contract_ris_j_batch(
                            &b_ov, n_eff, n_ov, vecs, j_fac, use_gpu, &gpu_k, &gpu_fb,
                        )
                        .expect("ris J contraction")
                    };
                    let k_out = if let (Some(ref boo), Some(ref bvv)) = (&b_oo, &b_vv) {
                        if let Some(ref g) = ris_gpu {
                            let mut res = Vec::with_capacity(vecs.len());
                            for v in vecs {
                                let mut buf = vec![0.0f64; n_ov];
                                if g.contract_ka(v, &mut buf, &gpu_k).unwrap_or(false) {
                                    res.push(buf);
                                } else {
                                    res = contract_ris_ka_batch(boo, bvv, n_eff, n_occ, n_vir, vecs, use_gpu, &gpu_k, &gpu_fb).expect("ris K_A contraction");
                                    break;
                                }
                            }
                            res
                        } else {
                            contract_ris_ka_batch(
                                boo, bvv, n_eff, n_occ, n_vir, vecs, use_gpu, &gpu_k, &gpu_fb,
                            )
                            .expect("ris K_A contraction")
                        }
                    } else {
                        Vec::new()
                    };
                    vecs.iter()
                        .enumerate()
                        .map(|(vi, v)| {
                            let mut s = vec![0.0f64; n_ov];
                            for idx in 0..n_ov {
                                let mut val = diag[idx] * v[idx] + j_out[vi][idx];
                                if has_exchange {
                                    val -= c_hf * k_out[vi][idx];
                                }
                                s[idx] = val;
                            }
                            s
                        })
                        .collect()
                },
            )?;
            for m in &mut modes {
                canonicalize_mode_phase(m);
            }
            Ok((modes, iters))
        } else {
            let j_fac = if triplet { 0.0 } else { 4.0 * j_scale_base };
            let (mut modes, iters) = solve_rpa(
                &diag,
                n_roots,
                opts.max_iter,
                opts.conv_tol,
                opts.force_davidson,
                |vecs| {
                    let j_out = if let Some(ref g) = ris_gpu {
                        let mut res = Vec::with_capacity(vecs.len());
                        for v in vecs {
                            let mut buf = vec![0.0f64; n_ov];
                            if g.contract_j(v, j_fac, &mut buf, &gpu_k).unwrap_or(false) {
                                res.push(buf);
                            } else {
                                res = contract_ris_j_batch(&b_ov, n_eff, n_ov, vecs, j_fac, use_gpu, &gpu_k, &gpu_fb).expect("ris J RPA contraction");
                                break;
                            }
                        }
                        res
                    } else {
                        contract_ris_j_batch(
                            &b_ov, n_eff, n_ov, vecs, j_fac, use_gpu, &gpu_k, &gpu_fb,
                        )
                        .expect("ris J RPA contraction")
                    };
                    let (ka_out, kb_out) = if let (Some(ref boo), Some(ref bvv)) = (&b_oo, &b_vv) {
                        if let Some(ref g) = ris_gpu {
                            let mut res_a = Vec::with_capacity(vecs.len());
                            let mut res_b = Vec::with_capacity(vecs.len());
                            let mut ok_all = true;
                            for v in vecs {
                                let mut ba = vec![0.0f64; n_ov];
                                let mut bb = vec![0.0f64; n_ov];
                                if !g.contract_ka(v, &mut ba, &gpu_k).unwrap_or(false)
                                    || !g.contract_kb(v, &mut bb, &gpu_k).unwrap_or(false)
                                {
                                    ok_all = false;
                                    break;
                                }
                                res_a.push(ba);
                                res_b.push(bb);
                            }
                            if ok_all {
                                (res_a, res_b)
                            } else {
                                (
                                    contract_ris_ka_batch(boo, bvv, n_eff, n_occ, n_vir, vecs, use_gpu, &gpu_k, &gpu_fb).expect("ris K_A RPA"),
                                    contract_ris_kb_batch(&b_ov, n_eff, n_occ, n_vir, vecs, use_gpu, &gpu_k, &gpu_fb).expect("ris K_B RPA"),
                                )
                            }
                        } else {
                            (
                                contract_ris_ka_batch(
                                    boo, bvv, n_eff, n_occ, n_vir, vecs, use_gpu, &gpu_k, &gpu_fb,
                                )
                                .expect("ris K_A RPA"),
                                contract_ris_kb_batch(
                                    &b_ov, n_eff, n_occ, n_vir, vecs, use_gpu, &gpu_k, &gpu_fb,
                                )
                                .expect("ris K_B RPA"),
                            )
                        }
                    } else {
                        (Vec::new(), Vec::new())
                    };
                    let mut apb = Vec::with_capacity(vecs.len());
                    let mut amb = Vec::with_capacity(vecs.len());
                    for (vi, v) in vecs.iter().enumerate() {
                        let mut p = vec![0.0f64; n_ov];
                        let mut m = vec![0.0f64; n_ov];
                        for idx in 0..n_ov {
                            let dv = diag[idx] * v[idx];
                            if has_exchange {
                                let ka = ka_out[vi][idx];
                                let kb = kb_out[vi][idx];
                                p[idx] = dv + j_out[vi][idx] - c_hf * (ka + kb);
                                m[idx] = dv - c_hf * (ka - kb);
                            } else {
                                p[idx] = dv + j_out[vi][idx];
                                m[idx] = dv;
                            }
                        }
                        apb.push(p);
                        amb.push(m);
                    }
                    (apb, amb)
                },
            )?;
            for m in &mut modes {
                canonicalize_mode_phase(m);
            }
            Ok((modes, iters))
        }
    };

    if matches!(opts.manifold, SpinManifold::Singlet | SpinManifold::Both) {
        let (modes_s, iters) = run_manifold(false)?;
        iters_s = iters;
        let built = build_excited_state_list(
            &modes_s,
            wfn.total_energy_hartree,
            n_occ,
            n_vir,
            1,
            &mo_dip,
            states.len(),
        );
        states.extend(built);
    }
    if matches!(opts.manifold, SpinManifold::Triplet | SpinManifold::Both) {
        let (modes_t, iters) = run_manifold(true)?;
        iters_t = iters;
        let built = build_excited_state_list(
            &modes_t,
            wfn.total_energy_hartree,
            n_occ,
            n_vir,
            3,
            &mo_dip,
            states.len(),
        );
        states.extend(built);
    }

    let optical_gap_ev = states
        .iter()
        .find(|s| s.multiplicity == 1)
        .map(|s| s.excitation_energy_ev);
    let lowest_triplet_ev = states
        .iter()
        .find(|s| s.multiplicity == 3)
        .map(|s| s.excitation_energy_ev);
    let delta_est_ev = match (optical_gap_ev, lowest_triplet_ev) {
        (Some(s1), Some(t1)) => Some(s1 - t1),
        _ => None,
    };

    let homo = wfn.mo_energies[n_occ - 1];
    let lumo = wfn.mo_energies[n_occ];
    if std::env::var_os("CALCHEM_PROFILE").is_some() {
        eprintln!("[ris_prof] davidson={:.2}s iters_s={iters_s} iters_t={iters_t}", t_dav0.elapsed().as_secs_f64());
    }

    Ok(TddftResult {
        ground_energy_hartree: wfn.total_energy_hartree,
        xc_functional: xc.map(|f| format!("{f:?}").to_ascii_lowercase()),
        tda: opts.tda,
        n_occ,
        n_virt: n_vir,
        homo_energy_hartree: homo,
        lumo_energy_hartree: lumo,
        ks_gap_ev: (lumo - homo) * HARTREE_TO_EV,
        optical_gap_ev,
        lowest_triplet_ev,
        delta_est_ev,
        davidson_iterations_singlet: iters_s,
        davidson_iterations_triplet: iters_t,
        states,
        scf_wavefunction: wfn,
        gpu_kernel_invocations: gpu_k.load(Ordering::Relaxed),
        gpu_fallback_invocations: gpu_fb.load(Ordering::Relaxed),
        td_cosx_grid: None,
        td_fxc_grid: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use calchem_model::{Atom, ScfOptions};
    use calchem_scf::rks;

    #[test]
    fn test_h2o_tda_and_rpa_ris_positive_finite() {
        let mol = Molecule::new(
            vec![
                Atom::from_bohr("O", [0.0, 0.0, 0.0]).expect("O"),
                Atom::from_bohr("H", [0.0, 1.4305, 1.1072]).expect("H"),
                Atom::from_bohr("H", [0.0, -1.4305, 1.1072]).expect("H"),
            ],
            0,
            1,
        );
        let basis = BasisSet::from_name("sto-3g", &mol).expect("basis");
        let wfn = rks(
            &mol,
            &basis,
            XcFunctional::B3lyp,
            calchem_dft::GridLevel::Fine,
            &ScfOptions::default(),
        )
        .expect("rks");
        let opts = TddftOptions {
            n_states: 2,
            tda: true,
            manifold: SpinManifold::Both,
            ..Default::default()
        };
        let res_tda =
            run_tddft_ris_from_scf(&mol, &basis, wfn.clone(), Some(XcFunctional::B3lyp), &opts, &RisOptions::default())
                .expect("tda-ris");
        assert_eq!(res_tda.states.len(), 4);
        assert!(res_tda.states.iter().all(|s| s.excitation_energy_ev > 0.0 && s.excitation_energy_ev.is_finite()));

        let mut opts_rpa = opts;
        opts_rpa.tda = false;
        let res_rpa =
            run_tddft_ris_from_scf(&mol, &basis, wfn, Some(XcFunctional::B3lyp), &opts_rpa, &RisOptions::default())
                .expect("tddft-ris");
        assert_eq!(res_rpa.states.len(), 4);
        assert!(res_rpa.states.iter().all(|s| s.excitation_energy_ev > 0.0 && s.excitation_energy_ev.is_finite()));
    }
}
