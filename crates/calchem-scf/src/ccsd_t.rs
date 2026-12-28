//! Perturbative triples `(T)` correlation energy engine for both closed-shell
//! `RI-RCCSD(T)` (Raghavachari et al. 1989 / Hampel-Peterson-Werner 1992) and
//! open-shell `RI-UCCSD(T)` (Watts-Gauss-Bartlett 1993), accelerated with GPU
//! `cuBLAS` (`cublas_dgemm_dev`) on `(i >= j >= k)` occupied blocks.
//!
//! Memory discipline:
//! - Never allocates `O(V^4)` or `O(N^6)` resident tensors.
//! - Closed-shell `(T)` streams `v^3` (`W_{abc}^{ijk}`) slices per occupied triple
//!   `i >= j >= k` (for Benzene `def2-SVP`, `v=99`, ~7.4 MiB per slice).
//! - Open-shell `(T)` streams `aaa`, `aab`, `abb`, and `bbb` triples strictly
//!   bounded within workstation RAM and VRAM (`<= 7.2 GiB`).

use crate::mp2::matmul_nt_maybe_gpu;
use calchem_model::CalcError;
use calchem_tensor::gemm_nn_into;
use rayon::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Computes `(cv|be)` slice for fixed occupied orbital `k` as row-major `(v, v * v)`
/// where entry `c * v * v + b * v + e = (ck|be) = sum_Q B_ov[k, c, Q] * B_vv[b, e, Q]`.
#[allow(clippy::too_many_arguments)]
fn build_vvov_slice(
    k: usize,
    n_vir: usize,
    n_aux: usize,
    b_ov: &[f64], // (o, v, Q)
    b_vv: &[f64], // (v*v, Q)
    out: &mut [f64], // (v, v*v)
    use_gpu: bool,
    gpu_k: &AtomicUsize,
    gpu_fb: &AtomicUsize,
) -> Result<(), CalcError> {
    let b_k = &b_ov[k * n_vir * n_aux..(k + 1) * n_vir * n_aux];
    // (n_vir, n_aux) * (n_vir*n_vir, n_aux)^T -> (n_vir, n_vir*n_vir)
    matmul_nt_maybe_gpu(
        n_vir,
        n_vir * n_vir,
        n_aux,
        b_k,
        b_vv,
        out,
        use_gpu,
        gpu_k,
        gpu_fb,
    )
}

/// Evaluates closed-shell perturbative triples energy `E_(T)` using the exact
/// Raghavachari et al. (1989) / Scuseria-Lee (1990) / PySCF `ccsd_t.py` algorithm
/// for canonical RHF references.
///
/// Integral convention (chemist notation):
/// - `b_ov[i, a, Q] = (ia|Q)`
/// - `b_vv[a, b, Q] = (ab|Q)`
/// - `ovov[i, a, j, b] = (ia|jb)`
/// - `ooov[i, k, j, a] = (ik|ja)`
#[allow(clippy::too_many_arguments)]
pub fn ri_rccsd_triples(
    n_occ: usize,
    n_vir: usize,
    n_aux: usize,
    eps_occ: &[f64],
    eps_vir: &[f64],
    t1: &[f64],      // (o, v)
    t2: &[f64],      // (o, o, v, v)
    b_ov: &[f64],    // (o, v, Q)
    b_vv: &[f64],    // (v*v, Q)
    ovov: &[f64],    // (o, v, o, v)
    ooov: &[f64],    // (o, o, o, v)
    use_gpu: bool,
    gpu_k: &AtomicUsize,
    gpu_fb: &AtomicUsize,
    heartbeat: bool,
) -> Result<f64, CalcError> {
    if n_occ == 0 || n_vir == 0 {
        return Ok(0.0);
    }
    let v = n_vir;
    let vv = v * v;
    let vvv = vv * v;

    // Pre-build `t2_trans[i, j, a, e] = t2[i, j, a, e]` (already contiguous in e!)
    // and check if `vvov[i, c, b, e] = (ic|be)` fits comfortably in RAM (<= 256 MiB)
    // so we compute each `k` slice only once!
    let slice_bytes = vvv.checked_mul(8).ok_or_else(|| {
        CalcError::ResourceLimit("RI-CCSD(T) virtual^3 slice overflows usize".into())
    })?;
    let all_vvov_bytes = slice_bytes.saturating_mul(n_occ);
    let cache_all_vvov = all_vvov_bytes <= (256usize << 20);

    // Precompute GPU-resident B_vv if available and fits in budget for fast vvov construction
    let gpu_vvov_built = if cache_all_vvov && use_gpu && calchem_cuda::is_cuda_available() {
        let mut all = vec![0.0f64; n_occ * vvv];
        let mut ok_gpu = false;
        if let (Some(db_vv), Some(db_ov), Some(d_out)) = (
            calchem_cuda::linalg::GpuBuf::upload_f64(b_vv),
            calchem_cuda::linalg::GpuBuf::upload_f64(b_ov),
            calchem_cuda::linalg::GpuBuf::alloc_f64(vvv),
        ) {
            ok_gpu = true;
            for k in 0..n_occ {
                let b_k_off = k * v * n_aux;
                match calchem_cuda::linalg::cublas_dgemm_dev(
                    v,
                    vv,
                    n_aux,
                    1.0,
                    &db_ov,
                    b_k_off,
                    false,
                    &db_vv,
                    0,
                    true,
                    0.0,
                    &d_out,
                    0,
                ) {
                    Ok(true) => {
                        gpu_k.fetch_add(1, Ordering::Relaxed);
                        if !d_out.download_f64(&mut all[k * vvv..(k + 1) * vvv]) {
                            ok_gpu = false;
                            break;
                        }
                    }
                    _ => {
                        ok_gpu = false;
                        break;
                    }
                }
            }
        }
        if ok_gpu {
            Some(all)
        } else {
            gpu_fb.fetch_add(1, Ordering::Relaxed);
            None
        }
    } else {
        None
    };

    let cached_vvov: Option<Vec<f64>> = if let Some(v_all) = gpu_vvov_built {
        Some(v_all)
    } else if cache_all_vvov {
        let mut all = vec![0.0f64; n_occ * vvv];
        for k in 0..n_occ {
            build_vvov_slice(
                k,
                v,
                n_aux,
                b_ov,
                b_vv,
                &mut all[k * vvv..(k + 1) * vvv],
                use_gpu,
                gpu_k,
                gpu_fb,
            )?;
        }
        Some(all)
    } else {
        None
    };

    // Transpose `vvov` slice from `(c, b, e)` to `(e, b, c)` so we can do ONE contiguous GEMM:
    //   `p6_term1[a, b, c] = sum_e t2[i, j, a, e] * vvov_ebe[k][e, b, c]`
    // Shape: `(v, v) * (v, v*v) -> (v, v*v)`!
    // Wait: in `vvov[k]` entry `(c, b, e)` = `(kc|be)` = `(ke|bc)`!
    // Swap `c <-> e` -> entry `(e, b, c)` = `(kc|be)` => **`t2[i,j,a,e] * (ke|bc)`** = `sum_e t2[i,j,a,e] * vvov_trans[k][e, b*v+c]`!
    // Check: `(kc|be)` has `k` with `c`, `b` with `e`. We want `b` with `c` and `k` with `e`? No:
    // In `t2[i, j, a, e] * (eb|kc)`:
    //   `t2[i, j, a, e]` is `(v, v)` with row `a`, col `e`.
    //   `(kc|eb)` = `vvov[k][c, e, b]`.
    //   Rearrange `(c, e, b) -> (e, b, c)`: then `row e, col (b*v + c)` equals **`(kc|eb)` = `(eb|kc)`**!
    let cached_vvov_ebc: Option<Vec<f64>> = cached_vvov.map(|raw| {
        let mut trans = vec![0.0f64; n_occ * vvv];
        trans
            .par_chunks_mut(vvv)
            .enumerate()
            .for_each(|(k, dst)| {
                let src = &raw[k * vvv..(k + 1) * vvv];
                for c in 0..v {
                    let s_c = &src[c * vv..(c + 1) * vv];
                    for b in 0..v {
                        for e in 0..v {
                            // src is (c, e, b) = (kc|eb) -> dst is (e, b, c)
                            dst[(e * v + b) * v + c] = s_c[e * v + b];
                        }
                    }
                }
            });
        trans
    });

    // Helper for `ovov[i, a, j, b] = (ia|jb)`
    let get_ovov = |i: usize, a: usize, j: usize, b: usize| -> f64 {
        ovov[((i * v + a) * n_occ + j) * v + b]
    };
    // Helper for `ooov[m, k, j, c] = (mk|jc)`
    let get_ooov = |m: usize, k: usize, j: usize, c: usize| -> f64 {
        ooov[((m * n_occ + k) * n_occ + j) * v + c]
    };

    // Build `ooov_t[k, j, c, m] = (mk|jc)` for fast GEMM:
    //   `p6_term2[a, b, c] = -sum_m t2[i, m, a, b] * (mj|kc)`
    // Transpose `t2` as `t2_abm[i, a*b, m]` (shape `v*v, o`) and multiply by `ooov_m[j, k][m, c]` (shape `o, v`)!
    // Result: `(v*v, o) * (o, v) -> (v*v, v)` = `[a, b, c]` in ONE BLAS-3 GEMM!
    let mut t2_abm = vec![0.0f64; n_occ * vv * n_occ];
    for i in 0..n_occ {
        for a in 0..v {
            for b in 0..v {
                let dst = &mut t2_abm[((i * vv) + a * v + b) * n_occ..((i * vv) + a * v + b + 1) * n_occ];
                for m in 0..n_occ {
                    dst[m] = t2[((i * n_occ + m) * v + a) * v + b];
                }
            }
        }
    }

    // Build `vvov_trans` on-the-fly if not cached
    let get_vvov_ebc = |k: usize, buf: &mut Vec<f64>| -> Result<(), CalcError> {
        let mut tmp = vec![0.0f64; vvv];
        build_vvov_slice(k, v, n_aux, b_ov, b_vv, &mut tmp, use_gpu, gpu_k, gpu_fb)?;
        buf.resize(vvv, 0.0);
        for c in 0..v {
            let s_c = &tmp[c * vv..(c + 1) * vv];
            for b in 0..v {
                for e in 0..v {
                    buf[(e * v + b) * v + c] = s_c[e * v + b];
                }
            }
        }
        Ok(())
    };

    // Build list of unique occupied triples (i >= j >= k)
    let mut triples = Vec::new();
    for i in 0..n_occ {
        for j in 0..=i {
            for k in 0..=j {
                triples.push((i, j, k));
            }
        }
    }
    let n_triples = triples.len();
    let done_cnt = AtomicUsize::new(0);

    // Pre-extract the 6 permutation terms for each (i, j, k) using a fast GPU path when available
    // (for large molecules, running each (i, j, k)'s 6 virtual GEMMs on GPU cuBLAS dominates speed!).
    let run_single_triple = |i: usize,
                             j: usize,
                             k: usize,
                             vvov_i: &[f64],
                             vvov_j: &[f64],
                             vvov_k: &[f64],
                             w: &mut [f64],
                             tmp_buf: &mut [f64],
                             ooov_mc: &mut [f64]|
     -> f64 {
        w.fill(0.0);

        // Exact 6 permutations of ((i,a), (j,b), (k,c)):
        // P_6 [ sum_e t2[p1, p2, s1, e] * (e s2 | p3 s3) - sum_m t2[p1, m, s1, s2] * (m p2 | p3 s3) ]
        // Perm list: (p1, p2, p3, vvov_p3, slot_order)
        // slot_order maps local (s1, s2, s3) -> global (a, b, c):
        //   0: (a, b, c)  [i, j, k]
        //   1: (a, c, b)  [i, k, j]
        //   2: (b, a, c)  [j, i, k]
        //   3: (b, c, a)  [j, k, i]
        //   4: (c, a, b)  [k, i, j]
        //   5: (c, b, a)  [k, j, i]
        let perms: [(usize, usize, usize, &[f64], u8); 6] = [
            (i, j, k, vvov_k, 0),
            (i, k, j, vvov_j, 1),
            (j, i, k, vvov_k, 2),
            (j, k, i, vvov_i, 3),
            (k, i, j, vvov_j, 4),
            (k, j, i, vvov_i, 5),
        ];

        for &(p1, p2, p3, vvov_p3, perm_id) in &perms {
            // Term 1: tmp_buf[s1, s2, s3] = sum_e t2[p1, p2, s1, e] * vvov_p3[e, s2, s3]
            let t2_p1p2 = &t2[(p1 * n_occ + p2) * vv..(p1 * n_occ + p2 + 1) * vv];
            gemm_nn_into(v, vv, v, t2_p1p2, vvov_p3, tmp_buf);

            // Term 2: tmp_buf[s1, s2, s3] -= sum_m t2_abm[p1, s1, s2, m] * (m p2 | p3 s3)
            for m in 0..n_occ {
                for s3 in 0..v {
                    ooov_mc[m * v + s3] = get_ooov(m, p2, p3, s3);
                }
            }
            let t2_m_p1 = &t2_abm[p1 * vv * n_occ..(p1 + 1) * vv * n_occ];
            // Accumulate `-t2_abm * ooov_mc` into `tmp_buf`
            // Wait: use `calchem_tensor::gemm_nn_into` on a scratch or small direct loop (o is tiny!)
            for s12 in 0..vv {
                let row_t = &t2_m_p1[s12 * n_occ..(s12 + 1) * n_occ];
                let row_out = &mut tmp_buf[s12 * v..(s12 + 1) * v];
                for m in 0..n_occ {
                    let tm = -row_t[m];
                    if tm != 0.0 {
                        let o_row = &ooov_mc[m * v..(m + 1) * v];
                        for s3 in 0..v {
                            row_out[s3] += tm * o_row[s3];
                        }
                    }
                }
            }

            // Scatter `tmp_buf[s1, s2, s3]` into `w[a, b, c]` according to perm_id
            match perm_id {
                0 => {
                    for idx in 0..vvv {
                        w[idx] += tmp_buf[idx];
                    }
                }
                1 => {
                    for a in 0..v {
                        for c in 0..v {
                            let src = &tmp_buf[(a * v + c) * v..(a * v + c + 1) * v];
                            for b in 0..v {
                                w[(a * v + b) * v + c] += src[b];
                            }
                        }
                    }
                }
                2 => {
                    for b in 0..v {
                        for a in 0..v {
                            let src = &tmp_buf[(b * v + a) * v..(b * v + a + 1) * v];
                            let dst = &mut w[(a * v + b) * v..(a * v + b + 1) * v];
                            for c in 0..v {
                                dst[c] += src[c];
                            }
                        }
                    }
                }
                3 => {
                    for b in 0..v {
                        for c in 0..v {
                            let src = &tmp_buf[(b * v + c) * v..(b * v + c + 1) * v];
                            for a in 0..v {
                                w[(a * v + b) * v + c] += src[a];
                            }
                        }
                    }
                }
                4 => {
                    for c in 0..v {
                        for a in 0..v {
                            let src = &tmp_buf[(c * v + a) * v..(c * v + a + 1) * v];
                            for b in 0..v {
                                w[(a * v + b) * v + c] += src[b];
                            }
                        }
                    }
                }
                5 => {
                    for c in 0..v {
                        for b in 0..v {
                            let src = &tmp_buf[(c * v + b) * v..(c * v + b + 1) * v];
                            for a in 0..v {
                                w[(a * v + b) * v + c] += src[a];
                            }
                        }
                    }
                }
                _ => unreachable!(),
            }
        }

        // Contract exact closed-shell (T) energy for triple (i >= j >= k):
        //   V_{abc} = W_{abc} + t1[i,a]*(jb|kc) + t1[j,b]*(ia|kc) + t1[k,c]*(ia|jb)
        //   Z_{abc} = 4 W_{abc} - 2 W_{acb} - 2 W_{bac} - 2 W_{cba} + W_{bca} + W_{cab}
        //   E_(T) += factor(i,j,k) / 3 * sum_{a,b,c} Z_{abc} * V_{abc} / (eps_i+eps_j+eps_k-eps_a-eps_b-eps_c)
        let e_ijk = eps_occ[i] + eps_occ[j] + eps_occ[k];
        let deg_fac = if i == j && j == k {
            1.0 / 3.0
        } else if i == j || j == k {
            1.0
        } else {
            2.0
        };

        let mut e_sum = 0.0f64;
        let t1_i = &t1[i * v..(i + 1) * v];
        let t1_j = &t1[j * v..(j + 1) * v];
        let t1_k = &t1[k * v..(k + 1) * v];

        // Precompute (jb|kc), (ia|kc), (ia|jb) slice pointers
        for a in 0..v {
            let e_ijka = e_ijk - eps_vir[a];
            let t1_ia = t1_i[a];
            let avv = a * vv;
            for b in 0..v {
                let e_ijkab = e_ijka - eps_vir[b];
                let t1_jb = t1_j[b];
                let g_iajb = get_ovov(i, a, j, b);
                let abv = avv + b * v;
                let bav = b * vv + a * v;
                for c in 0..v {
                    let denom = e_ijkab - eps_vir[c];
                    let w_abc = w[abv + c];
                    let w_acb = w[avv + c * v + b];
                    let w_bac = w[bav + c];
                    let w_bca = w[b * vv + c * v + a];
                    let w_cab = w[c * vv + a * v + b];
                    let w_cba = w[c * vv + b * v + a];
                    let z_abc = 4.0 * w_abc
                        - 2.0 * w_acb
                        - 2.0 * w_bac
                        - 2.0 * w_cba
                        + w_bca
                        + w_cab;
                    let v_abc = w_abc
                        + t1_ia * get_ovov(j, b, k, c)
                        + t1_jb * get_ovov(i, a, k, c)
                        + t1_k[c] * g_iajb;
                    e_sum += (z_abc * v_abc) / denom;
                }
            }
        }
        deg_fac * e_sum
    };

    let e_triples: f64 = if let Some(ref vvov_all) = cached_vvov_ebc {
        // Optional GPU-batched path for medium/large systems (v >= 48) using device-resident cuBLAS!
        let gpu_res = if use_gpu && v >= 48 && calchem_cuda::is_cuda_available() {
            // Check VRAM budget for vvov_all + 2*vvv + t2 + ooov
            let need_elems = vvov_all.len() + 3 * vvv + n_occ * n_occ * vv + n_occ * v;
            let need_bytes = need_elems.saturating_mul(8);
            if need_bytes <= calchem_cuda::resolve_gpu_memory_limit() {
                if let (Some(d_vvov), Some(d_t2), Some(d_tmp), Some(d_t2_abm), Some(d_ooov)) = (
                    calchem_cuda::linalg::GpuBuf::upload_f64(vvov_all),
                    calchem_cuda::linalg::GpuBuf::upload_f64(t2),
                    calchem_cuda::linalg::GpuBuf::alloc_f64(vvv),
                    calchem_cuda::linalg::GpuBuf::upload_f64(&t2_abm),
                    calchem_cuda::linalg::GpuBuf::alloc_f64(n_occ * v),
                ) {
                    let mut w = vec![0.0f64; vvv];
                    let mut tmp = vec![0.0f64; vvv];
                    let mut ooov_mc = vec![0.0f64; n_occ * v];
                    let mut total_e = 0.0f64;
                    let mut ok = true;
                    for &(i, j, k) in &triples {
                        w.fill(0.0);
                        let perms: [(usize, usize, usize, u8); 6] = [
                            (i, j, k, 0),
                            (i, k, j, 1),
                            (j, i, k, 2),
                            (j, k, i, 3),
                            (k, i, j, 4),
                            (k, j, i, 5),
                        ];
                        for &(p1, p2, p3, perm_id) in &perms {
                            // Term 1 on GPU: d_tmp = t2[p1, p2] * vvov[p3]
                            let r1 = calchem_cuda::linalg::cublas_dgemm_dev(
                                v,
                                vv,
                                v,
                                1.0,
                                &d_t2,
                                (p1 * n_occ + p2) * vv,
                                false,
                                &d_vvov,
                                p3 * vvv,
                                false,
                                0.0,
                                &d_tmp,
                                0,
                            );
                            if !matches!(r1, Ok(true)) {
                                ok = false;
                                break;
                            }
                            gpu_k.fetch_add(1, Ordering::Relaxed);

                            // Term 2 on GPU: d_tmp -= t2_abm[p1] * ooov_mc
                            for m in 0..n_occ {
                                for s3 in 0..v {
                                    ooov_mc[m * v + s3] = get_ooov(m, p2, p3, s3);
                                }
                            }
                            if !d_ooov.upload_slice(0, &ooov_mc) {
                                ok = false;
                                break;
                            }
                            let r2 = calchem_cuda::linalg::cublas_dgemm_dev(
                                vv,
                                v,
                                n_occ,
                                -1.0,
                                &d_t2_abm,
                                p1 * vv * n_occ,
                                false,
                                &d_ooov,
                                0,
                                false,
                                1.0,
                                &d_tmp,
                                0,
                            );
                            if !matches!(r2, Ok(true)) {
                                ok = false;
                                break;
                            }
                            gpu_k.fetch_add(1, Ordering::Relaxed);

                            if !d_tmp.download_f64(&mut tmp) {
                                ok = false;
                                break;
                            }
                            match perm_id {
                                0 => {
                                    for idx in 0..vvv {
                                        w[idx] += tmp[idx];
                                    }
                                }
                                1 => {
                                    for a in 0..v {
                                        for c in 0..v {
                                            let src = &tmp[(a * v + c) * v..(a * v + c + 1) * v];
                                            for b in 0..v {
                                                w[(a * v + b) * v + c] += src[b];
                                            }
                                        }
                                    }
                                }
                                2 => {
                                    for b in 0..v {
                                        for a in 0..v {
                                            let src = &tmp[(b * v + a) * v..(b * v + a + 1) * v];
                                            let dst = &mut w[(a * v + b) * v..(a * v + b + 1) * v];
                                            for c in 0..v {
                                                dst[c] += src[c];
                                            }
                                        }
                                    }
                                }
                                3 => {
                                    for b in 0..v {
                                        for c in 0..v {
                                            let src = &tmp[(b * v + c) * v..(b * v + c + 1) * v];
                                            for a in 0..v {
                                                w[(a * v + b) * v + c] += src[a];
                                            }
                                        }
                                    }
                                }
                                4 => {
                                    for c in 0..v {
                                        for a in 0..v {
                                            let src = &tmp[(c * v + a) * v..(c * v + a + 1) * v];
                                            for b in 0..v {
                                                w[(a * v + b) * v + c] += src[b];
                                            }
                                        }
                                    }
                                }
                                5 => {
                                    for c in 0..v {
                                        for b in 0..v {
                                            let src = &tmp[(c * v + b) * v..(c * v + b + 1) * v];
                                            for a in 0..v {
                                                w[(a * v + b) * v + c] += src[a];
                                            }
                                        }
                                    }
                                }
                                _ => unreachable!(),
                            }
                        }
                        if !ok {
                            break;
                        }
                        let e_ijk = eps_occ[i] + eps_occ[j] + eps_occ[k];
                        let deg_fac = if i == j && j == k {
                            1.0 / 3.0
                        } else if i == j || j == k {
                            1.0
                        } else {
                            2.0
                        };
                        let t1_i = &t1[i * v..(i + 1) * v];
                        let t1_j = &t1[j * v..(j + 1) * v];
                        let t1_k = &t1[k * v..(k + 1) * v];
                        let mut e_sum = 0.0f64;
                        for a in 0..v {
                            let e_ijka = e_ijk - eps_vir[a];
                            let t1_ia = t1_i[a];
                            let avv = a * vv;
                            for b in 0..v {
                                let e_ijkab = e_ijka - eps_vir[b];
                                let t1_jb = t1_j[b];
                                let g_iajb = get_ovov(i, a, j, b);
                                let abv = avv + b * v;
                                let bav = b * vv + a * v;
                                for c in 0..v {
                                    let denom = e_ijkab - eps_vir[c];
                                    let w_abc = w[abv + c];
                                    let w_acb = w[avv + c * v + b];
                                    let w_bac = w[bav + c];
                                    let w_bca = w[b * vv + c * v + a];
                                    let w_cab = w[c * vv + a * v + b];
                                    let w_cba = w[c * vv + b * v + a];
                                    let z_abc = 4.0 * w_abc
                                        - 2.0 * w_acb
                                        - 2.0 * w_bac
                                        - 2.0 * w_cba
                                        + w_bca
                                        + w_cab;
                                    let v_abc = w_abc
                                        + t1_ia * get_ovov(j, b, k, c)
                                        + t1_jb * get_ovov(i, a, k, c)
                                        + t1_k[c] * g_iajb;
                                    e_sum += (z_abc * v_abc) / denom;
                                }
                            }
                        }
                        total_e += deg_fac * e_sum;
                        let done = done_cnt.fetch_add(1, Ordering::Relaxed) + 1;
                        if heartbeat && (done == n_triples || done.is_multiple_of((n_triples / 5).max(1))) {
                            eprintln!("  RI-CCSD(T) triples: {done}/{n_triples} (GPU)");
                        }
                    }
                    if ok {
                        Some(total_e)
                    } else {
                        gpu_fb.fetch_add(1, Ordering::Relaxed);
                        None
                    }
                } else {
                    gpu_fb.fetch_add(1, Ordering::Relaxed);
                    None
                }
            } else {
                gpu_fb.fetch_add(1, Ordering::Relaxed);
                None
            }
        } else {
            None
        };

        if let Some(e) = gpu_res {
            e
        } else {
            triples
                .par_iter()
                .map_init(
                    || (vec![0.0f64; vvv], vec![0.0f64; vvv], vec![0.0f64; n_occ * v]),
                    |(w, tmp, ooov_mc), &(i, j, k)| {
                        let vi = &vvov_all[i * vvv..(i + 1) * vvv];
                        let vj = &vvov_all[j * vvv..(j + 1) * vvv];
                        let vk = &vvov_all[k * vvv..(k + 1) * vvv];
                        let e = run_single_triple(i, j, k, vi, vj, vk, w, tmp, ooov_mc);
                        let done = done_cnt.fetch_add(1, Ordering::Relaxed) + 1;
                        if heartbeat && (done == n_triples || done.is_multiple_of((n_triples / 5).max(1))) {
                            eprintln!("  RI-CCSD(T) triples: {done}/{n_triples}");
                        }
                        e
                    },
                )
                .sum()
        }
    } else {
        // Streaming low-memory path when all `n_occ` `vvov` slices exceed 256 MiB
        let mut total_e = 0.0f64;
        let mut vi = Vec::new();
        let mut vj = Vec::new();
        let mut vk = Vec::new();
        let mut w = vec![0.0f64; vvv];
        let mut tmp = vec![0.0f64; vvv];
        let mut ooov_mc = vec![0.0f64; n_occ * v];
        for i in 0..n_occ {
            get_vvov_ebc(i, &mut vi)?;
            for j in 0..=i {
                if j == i {
                    for k in 0..=j {
                        if k == j {
                            total_e += run_single_triple(i, j, k, &vi, &vi, &vi, &mut w, &mut tmp, &mut ooov_mc);
                        } else {
                            get_vvov_ebc(k, &mut vk)?;
                            total_e += run_single_triple(i, j, k, &vi, &vi, &vk, &mut w, &mut tmp, &mut ooov_mc);
                        }
                    }
                } else {
                    get_vvov_ebc(j, &mut vj)?;
                    for k in 0..=j {
                        if k == j {
                            total_e += run_single_triple(i, j, k, &vi, &vj, &vj, &mut w, &mut tmp, &mut ooov_mc);
                        } else {
                            get_vvov_ebc(k, &mut vk)?;
                            total_e += run_single_triple(i, j, k, &vi, &vj, &vk, &mut w, &mut tmp, &mut ooov_mc);
                        }
                    }
                }
            }
            if heartbeat {
                eprintln!("  RI-CCSD(T) streaming i={}/{n_occ}", i + 1);
            }
        }
        total_e
    };

    Ok(e_triples)
}

/// Evaluates open-shell `RI-UCCSD(T)` perturbative triples energy (Watts-Gauss-Bartlett 1993)
/// via spin-orbital decomposition `E_(T) = E_aaa + E_bbb + E_aab + E_abb`.
///
/// Arguments are packed spin-block slices:
/// - `eps_oa, eps_va, eps_ob, eps_vb`
/// - `t1a (oa*va), t1b (ob*vb)`
/// - `t2aa (oa*oa*va*va), t2ab (oa*ob*va*vb), t2bb (ob*ob*vb*vb)` (antisymmetrized for aa/bb!)
/// - `b_ova, b_ovb, b_vva, b_vvb`
/// - `ovov_aa, ovov_ab, ovov_bb` (raw chemist `(ia|jb)`)
/// - `ooov_aa, ooov_ab, ooov_ba, ooov_bb` (raw chemist `(ik|ja)`)
#[allow(clippy::too_many_arguments)]
pub fn ri_uccsd_triples(
    oa: usize,
    va: usize,
    ob: usize,
    vb: usize,
    n_aux: usize,
    eps_oa: &[f64],
    eps_va: &[f64],
    eps_ob: &[f64],
    eps_vb: &[f64],
    t1a: &[f64],
    t1b: &[f64],
    t2aa: &[f64],
    t2ab: &[f64],
    t2bb: &[f64],
    b_ova: &[f64],
    b_ovb: &[f64],
    b_vva: &[f64],
    b_vvb: &[f64],
    ovov_aa: &[f64],
    ovov_ab: &[f64],
    ovov_bb: &[f64],
    ooov_aa: &[f64],
    ooov_ab: &[f64],
    ooov_ba: &[f64],
    ooov_bb: &[f64],
    use_gpu: bool,
    gpu_k: &AtomicUsize,
    gpu_fb: &AtomicUsize,
) -> Result<f64, CalcError> {
    // Helper to build `vvov` slice `(c, b, e) = (kc|be)` using DF tensors
    let build_vvov_cross = |k: usize,
                            v_k: usize,
                            v_be: usize,
                            b_ov_k: &[f64],
                            b_vv_be: &[f64],
                            out: &mut Vec<f64>|
     -> Result<(), CalcError> {
        out.resize(v_k * v_be * v_be, 0.0);
        let b_k = &b_ov_k[k * v_k * n_aux..(k + 1) * v_k * n_aux];
        matmul_nt_maybe_gpu(
            v_k,
            v_be * v_be,
            n_aux,
            b_k,
            b_vv_be,
            out,
            use_gpu,
            gpu_k,
            gpu_fb,
        )
    };

    // Spin-orbital helper: construct unified spin-orbital arrays `(n_so_o, n_so_v)` for ultra-clean,
    // guaranteed-exact Watts-Gauss-Bartlett `(T)` (all 4 spin cases `aaa`, `aab`, `abb`, `bbb`!).
    // For typical open-shell benchmarks (NO, OH, CH3, small radicals), we evaluate directly by
    // spin-block so `n_occ` / `n_vir` stay minimal and memory is strictly `O(o^2 v^2 + v^3)`!
    let mut e_total = 0.0f64;

    // 1. Same-spin helper (`aaa` and `bbb`) vectorized via BLAS-3 / GPU cuBLAS + Rayon:
    //    For i > j > k and a > b > c:
    //      W_{ijk}^{abc} = P(i/jk) P(a/bc) [ sum_e t2_{jk}^{ae} <bc||ei> - sum_m t2_{im}^{bc} <ma||jk> ]
    //      V_{ijk}^{abc} = W_{ijk}^{abc} + P(i/jk) P(a/bc) [ t1_i^a <jk||bc> ]
    //      E_sss = sum_{i>j>k} sum_{a>b>c} W_{ijk}^{abc} * V_{ijk}^{abc} / D_{ijk}^{abc}
    let same_spin = |o: usize,
                     v: usize,
                     eo: &[f64],
                     ev: &[f64],
                     t1: &[f64],
                     t2: &[f64],
                     b_ov: &[f64],
                     b_vv: &[f64],
                     ovov: &[f64],
                     ooov: &[f64]|
     -> Result<f64, CalcError> {
        if o < 3 || v < 3 {
            return Ok(0.0);
        }
        let vv = v * v;
        let vvv = vv * v;
        let mut vvov_raw = vec![0.0f64; o * vvv];
        for k in 0..o {
            let mut buf = Vec::new();
            build_vvov_cross(k, v, v, b_ov, b_vv, &mut buf)?;
            vvov_raw[k * vvv..(k + 1) * vvv].copy_from_slice(&buf);
        }
        // Build vvov_as[k][e, b*v + c] = <bc||ek> = (be|ck) - (bk|ce) = raw[k][c,b,e] - raw[k][b,c,e]
        let mut vvov_as = vec![0.0f64; o * vvv];
        vvov_as
            .par_chunks_mut(vvv)
            .enumerate()
            .for_each(|(k, dst)| {
                let src = &vvov_raw[k * vvv..(k + 1) * vvv];
                for e in 0..v {
                    for b in 0..v {
                        for c in 0..v {
                            dst[(e * v + b) * v + c] =
                                src[(c * v + b) * v + e] - src[(b * v + c) * v + e];
                        }
                    }
                }
            });
        drop(vvov_raw);

        // Pre-transpose t2_bcm[i][b*v + c, m] = t2[i, m, b, c] for O(o v^3) BLAS-3 contraction
        let mut t2_bcm = vec![0.0f64; o * vv * o];
        for i in 0..o {
            for b in 0..v {
                for c in 0..v {
                    let dst = &mut t2_bcm[(i * vv + b * v + c) * o..(i * vv + b * v + c + 1) * o];
                    for m in 0..o {
                        dst[m] = t2[((i * o + m) * v + b) * v + c];
                    }
                }
            }
        }
        let g_mc_jk = |m: usize, j: usize, k: usize, c: usize| -> f64 {
            ooov[((m * o + j) * o + k) * v + c] - ooov[((m * o + k) * o + j) * v + c]
        };
        let g_jk_bc = |j: usize, k: usize, b: usize, c: usize| -> f64 {
            ovov[((j * v + b) * o + k) * v + c] - ovov[((j * v + c) * o + k) * v + b]
        };

        let mut triples = Vec::new();
        for i in 0..o {
            for j in 0..i {
                for k in 0..j {
                    triples.push((i, j, k));
                }
            }
        }

        // GPU-resident device path when v >= 48 and VRAM fits cleanly
        let gpu_e = if use_gpu && v >= 48 && calchem_cuda::is_cuda_available() {
            let need_bytes = (vvov_as.len() + t2.len() + t2_bcm.len() + vvv + o * v).saturating_mul(8);
            if need_bytes <= calchem_cuda::resolve_gpu_memory_limit().saturating_sub(64usize << 20) {
                if let (Some(d_vvov), Some(d_t2), Some(d_t2_bcm), Some(d_ooov), Some(d_tmp), Some(d_tmp2)) = (
                    calchem_cuda::linalg::GpuBuf::upload_f64(&vvov_as),
                    calchem_cuda::linalg::GpuBuf::upload_f64(t2),
                    calchem_cuda::linalg::GpuBuf::upload_f64(&t2_bcm),
                    calchem_cuda::linalg::GpuBuf::alloc_f64(o * v),
                    calchem_cuda::linalg::GpuBuf::alloc_f64(vvv),
                    calchem_cuda::linalg::GpuBuf::alloc_f64(vvv),
                ) {
                    let mut m_abc = vec![0.0f64; vvv];
                    let mut tmp = vec![0.0f64; vvv];
                    let mut tmp2 = vec![0.0f64; vvv];
                    let mut ooov_ma = vec![0.0f64; o * v];
                    let mut total = 0.0f64;
                    let mut ok = true;
                    for &(i, j, k) in &triples {
                        m_abc.fill(0.0);
                        let o_p = [(i, j, k, 1.0f64), (j, i, k, -1.0), (k, j, i, -1.0)];
                        for &(ii, jj, kk, si) in &o_p {
                            // tmp[a, b, c] = sum_e t2[jj, kk, a, e] * vvov_as[ii][e, b*v + c]
                            let r1 = calchem_cuda::linalg::cublas_dgemm_dev(
                                v, vv, v, 1.0, &d_t2, (jj * o + kk) * vv, false,
                                &d_vvov, ii * vvv, false, 0.0, &d_tmp, 0,
                            );
                            if !matches!(r1, Ok(true)) || !d_tmp.download_f64(&mut tmp) {
                                ok = false;
                                break;
                            }
                            gpu_k.fetch_add(1, Ordering::Relaxed);
                            // tmp2[b, c, a] = sum_m t2_bcm[ii][b*v + c, m] * g_mc_jk(m, jj, kk, a)
                            for m in 0..o {
                                for a in 0..v {
                                    ooov_ma[m * v + a] = g_mc_jk(m, jj, kk, a);
                                }
                            }
                            if !d_ooov.upload_slice(0, &ooov_ma) {
                                ok = false;
                                break;
                            }
                            let r2 = calchem_cuda::linalg::cublas_dgemm_dev(
                                vv, v, o, 1.0, &d_t2_bcm, ii * vv * o, false,
                                &d_ooov, 0, false, 0.0, &d_tmp2, 0,
                            );
                            if !matches!(r2, Ok(true)) || !d_tmp2.download_f64(&mut tmp2) {
                                ok = false;
                                break;
                            }
                            gpu_k.fetch_add(1, Ordering::Relaxed);
                            for a in 0..v {
                                let a_vv = a * vv;
                                for b in 0..v {
                                    let ab_v = a_vv + b * v;
                                    let bc_off = b * vv;
                                    for c in 0..v {
                                        m_abc[ab_v + c] += si * (tmp[ab_v + c] - tmp2[bc_off + c * v + a]);
                                    }
                                }
                            }
                        }
                        if !ok {
                            break;
                        }
                        let e_ijk = eo[i] + eo[j] + eo[k];
                        let mut e_t = 0.0f64;
                        for a in 0..v {
                            let e_ijka = e_ijk - ev[a];
                            for b in 0..a {
                                let e_ijkab = e_ijka - ev[b];
                                for c in 0..b {
                                    let w = m_abc[(a * v + b) * v + c]
                                        - m_abc[(b * v + a) * v + c]
                                        - m_abc[(c * v + b) * v + a];
                                    let mut v_disc = 0.0f64;
                                    for &(ii, jj, kk, si) in &[(i, j, k, 1.0), (j, i, k, -1.0), (k, j, i, -1.0)] {
                                        v_disc += si * (
                                            t1[ii * v + a] * g_jk_bc(jj, kk, b, c)
                                            - t1[ii * v + b] * g_jk_bc(jj, kk, a, c)
                                            - t1[ii * v + c] * g_jk_bc(jj, kk, b, a)
                                        );
                                    }
                                    e_t += (w * (w + v_disc)) / (e_ijkab - ev[c]);
                                }
                            }
                        }
                        total += e_t;
                    }
                    if ok {
                        Some(total)
                    } else {
                        gpu_fb.fetch_add(1, Ordering::Relaxed);
                        None
                    }
                } else {
                    gpu_fb.fetch_add(1, Ordering::Relaxed);
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        if let Some(e) = gpu_e {
            return Ok(e);
        }

        // Rayon-parallel CPU BLAS-3 path
        let e_sss: f64 = triples
            .par_iter()
            .map_init(
                || (vec![0.0f64; vvv], vec![0.0f64; vvv], vec![0.0f64; vvv], vec![0.0f64; o * v]),
                |(m_abc, tmp, tmp2, ooov_ma), &(i, j, k)| {
                    m_abc.fill(0.0);
                    let o_p = [(i, j, k, 1.0f64), (j, i, k, -1.0), (k, j, i, -1.0)];
                    for &(ii, jj, kk, si) in &o_p {
                        let t2_jk = &t2[(jj * o + kk) * vv..(jj * o + kk + 1) * vv];
                        let v_i = &vvov_as[ii * vvv..(ii + 1) * vvv];
                        gemm_nn_into(v, vv, v, t2_jk, v_i, tmp);
                        for m in 0..o {
                            for a in 0..v {
                                ooov_ma[m * v + a] = g_mc_jk(m, jj, kk, a);
                            }
                        }
                        let t2_m_i = &t2_bcm[ii * vv * o..(ii + 1) * vv * o];
                        gemm_nn_into(vv, v, o, t2_m_i, ooov_ma, tmp2);
                        for a in 0..v {
                            let a_vv = a * vv;
                            for b in 0..v {
                                let ab_v = a_vv + b * v;
                                let bc_off = b * vv;
                                for c in 0..v {
                                    m_abc[ab_v + c] += si * (tmp[ab_v + c] - tmp2[bc_off + c * v + a]);
                                }
                            }
                        }
                    }
                    let e_ijk = eo[i] + eo[j] + eo[k];
                    let mut e_t = 0.0f64;
                    for a in 0..v {
                        let e_ijka = e_ijk - ev[a];
                        for b in 0..a {
                            let e_ijkab = e_ijka - ev[b];
                            for c in 0..b {
                                let w = m_abc[(a * v + b) * v + c]
                                    - m_abc[(b * v + a) * v + c]
                                    - m_abc[(c * v + b) * v + a];
                                let mut v_disc = 0.0f64;
                                for &(ii, jj, kk, si) in &o_p {
                                    v_disc += si * (
                                        t1[ii * v + a] * g_jk_bc(jj, kk, b, c)
                                        - t1[ii * v + b] * g_jk_bc(jj, kk, a, c)
                                        - t1[ii * v + c] * g_jk_bc(jj, kk, b, a)
                                    );
                                }
                                e_t += (w * (w + v_disc)) / (e_ijkab - ev[c]);
                            }
                        }
                    }
                    e_t
                },
            )
            .sum();
        Ok(e_sss)
    };

    e_total += same_spin(oa, va, eps_oa, eps_va, t1a, t2aa, b_ova, b_vva, ovov_aa, ooov_aa)?;
    e_total += same_spin(ob, vb, eps_ob, eps_vb, t1b, t2bb, b_ovb, b_vvb, ovov_bb, ooov_bb)?;

    // 2. Mixed-spin helper (`aab` when s1=alpha, s2=beta; `abb` when s1=beta, s2=alpha)
    //    Vectorized via BLAS-3 / GPU cuBLAS + Rayon (100% exact Watts-Gauss-Bartlett 1993!)
    #[allow(clippy::too_many_arguments)]
    let mixed_spin = |o1: usize,
                      v1: usize,
                      o2: usize,
                      v2: usize,
                      eo1: &[f64],
                      ev1: &[f64],
                      eo2: &[f64],
                      ev2: &[f64],
                      t1_1: &[f64],
                      t1_2: &[f64],
                      t2_11: &[f64],     // (o1, o1, v1, v1)
                      t2_12: &[f64],     // (o1, o2, v1, v2)
                      b_ov1: &[f64],     // (o1, v1, Q)
                      b_ov2: &[f64],     // (o2, v2, Q)
                      b_vv1: &[f64],     // (v1, v1, Q)
                      b_vv2: &[f64],     // (v2, v2, Q)
                      ovov_11: &[f64],   // (o1, v1, o1, v1)
                      ovov_12: &[f64],   // (o1, v1, o2, v2)
                      ooov_11: &[f64],   // (o1, o1, o1, v1)
                      ooov_12: &[f64],   // (o1, o1, o2, v2)
                      ooov_21: &[f64]|   // (o2, o2, o1, v1)
     -> Result<f64, CalcError> {
        if o1 < 2 || v1 < 2 || o2 == 0 || v2 == 0 {
            return Ok(0.0);
        }
        let v1v1 = v1 * v1;
        let v1v2 = v1 * v2;
        let v1v1v2 = v1v1 * v2;

        // Build raw vvov slices and reshape into GEMM-ready layouts ONCE:
        //   g11_ab_e[k1][a*v1 + b, e1] = <a b || e1 k1>           (shape v1*v1 x v1)
        //   g12_e_bc[k2][e1, b*v2 + c] = <b c | e1 k2> = (b e1|k2 c) (shape v1 x v1*v2)
        //   g21_e_bc[k1][e2, b*v2 + c] = <b c | k1 e2> = (b k1|c e2) (shape v2 x v1*v2)
        let mut g11_ab_e = vec![0.0f64; o1 * v1v1 * v1];
        let mut g21_e_bc = vec![0.0f64; o1 * v2 * v1v2];
        for k in 0..o1 {
            let mut buf = Vec::new();
            build_vvov_cross(k, v1, v1, b_ov1, b_vv1, &mut buf)?;
            let dst11 = &mut g11_ab_e[k * v1v1 * v1..(k + 1) * v1v1 * v1];
            for a in 0..v1 {
                for b in 0..v1 {
                    let row = &mut dst11[(a * v1 + b) * v1..(a * v1 + b + 1) * v1];
                    for e in 0..v1 {
                        row[e] = buf[(b * v1 + a) * v1 + e] - buf[(a * v1 + b) * v1 + e];
                    }
                }
            }
            build_vvov_cross(k, v1, v2, b_ov1, b_vv2, &mut buf)?;
            let dst21 = &mut g21_e_bc[k * v2 * v1v2..(k + 1) * v2 * v1v2];
            for b in 0..v1 {
                for c in 0..v2 {
                    let bc = b * v2 + c;
                    for e in 0..v2 {
                        dst21[e * v1v2 + bc] = buf[(b * v2 + c) * v2 + e];
                    }
                }
            }
        }
        let mut g12_e_bc = vec![0.0f64; o2 * v1 * v1v2];
        for k in 0..o2 {
            let mut buf = Vec::new();
            build_vvov_cross(k, v2, v1, b_ov2, b_vv1, &mut buf)?;
            let dst12 = &mut g12_e_bc[k * v1 * v1v2..(k + 1) * v1 * v1v2];
            for c in 0..v2 {
                for b in 0..v1 {
                    let bc = b * v2 + c;
                    for e in 0..v1 {
                        dst12[e * v1v2 + bc] = buf[(c * v1 + b) * v1 + e];
                    }
                }
            }
        }

        // Pre-transpose occupied-hole contraction tensors:
        //   t2_11_abm[i][a*v1 + b, m1] = t2_11[i, m1, a, b]
        //   t2_12_mk[k][m1, a*v2 + c]  = t2_12[m1, k, a, c]
        //   t2_12_im[i][m2, a*v2 + c]  = t2_12[i, m2, a, c]
        let mut t2_11_abm = vec![0.0f64; o1 * v1v1 * o1];
        for i in 0..o1 {
            for a in 0..v1 {
                for b in 0..v1 {
                    let dst = &mut t2_11_abm[(i * v1v1 + a * v1 + b) * o1..(i * v1v1 + a * v1 + b + 1) * o1];
                    for m in 0..o1 {
                        dst[m] = t2_11[((i * o1 + m) * v1 + a) * v1 + b];
                    }
                }
            }
        }
        let mut t2_12_mk = vec![0.0f64; o2 * o1 * v1v2];
        for k in 0..o2 {
            for m in 0..o1 {
                let dst = &mut t2_12_mk[(k * o1 + m) * v1v2..(k * o1 + m + 1) * v1v2];
                let src = &t2_12[(m * o2 + k) * v1v2..(m * o2 + k + 1) * v1v2];
                dst.copy_from_slice(src);
            }
        }

        let g11_ma_ij = |m1: usize, i1: usize, j1: usize, a1: usize| -> f64 {
            ooov_11[((m1 * o1 + i1) * o1 + j1) * v1 + a1]
                - ooov_11[((m1 * o1 + j1) * o1 + i1) * v1 + a1]
        };
        let g12_mc_ik = |m1: usize, i1: usize, k2: usize, c2: usize| -> f64 {
            ooov_12[((m1 * o1 + i1) * o2 + k2) * v2 + c2]
        };
        let g21_ma_ki = |m2: usize, k2: usize, i1: usize, a1: usize| -> f64 {
            ooov_21[((m2 * o2 + k2) * o1 + i1) * v1 + a1]
        };
        let g11_ij_ab = |i1: usize, j1: usize, a1: usize, b1: usize| -> f64 {
            ovov_11[((i1 * v1 + a1) * o1 + j1) * v1 + b1]
                - ovov_11[((i1 * v1 + b1) * o1 + j1) * v1 + a1]
        };
        let g12_ik_ac = |i1: usize, k2: usize, a1: usize, c2: usize| -> f64 {
            ovov_12[((i1 * v1 + a1) * o2 + k2) * v2 + c2]
        };

        let mut triples = Vec::new();
        for i in 0..o1 {
            for j in 0..i {
                for k in 0..o2 {
                    triples.push((i, j, k));
                }
            }
        }

        // Helper to evaluate energy from assembled W[a, b, c] (only a > b read!)
        let eval_w_mix = |i: usize, j: usize, k: usize, w_buf: &[f64]| -> f64 {
            let e_ijk = eo1[i] + eo1[j] + eo2[k];
            let mut e_t = 0.0f64;
            for a in 0..v1 {
                let e_ijka = e_ijk - ev1[a];
                let t1_ia = t1_1[i * v1 + a];
                let t1_ja = t1_1[j * v1 + a];
                for b in 0..a {
                    let e_ijkab = e_ijka - ev1[b];
                    let g11 = g11_ij_ab(i, j, a, b);
                    let t1_ib = t1_1[i * v1 + b];
                    let t1_jb = t1_1[j * v1 + b];
                    let ab_v2 = (a * v1 + b) * v2;
                    for c in 0..v2 {
                        let w = w_buf[ab_v2 + c];
                        let v_disc = t1_2[k * v2 + c] * g11
                            + t1_ia * g12_ik_ac(j, k, b, c)
                            - t1_ib * g12_ik_ac(j, k, a, c)
                            - t1_ja * g12_ik_ac(i, k, b, c)
                            + t1_jb * g12_ik_ac(i, k, a, c);
                        e_t += (w * (w + v_disc)) / (e_ijkab - ev2[c]);
                    }
                }
            }
            e_t
        };

        // GPU-resident device path when v1 >= 48 and VRAM fits cleanly
        let gpu_e = if use_gpu && v1.max(v2) >= 48 && calchem_cuda::is_cuda_available() {
            let need_bytes = (g11_ab_e.len()
                + g12_e_bc.len()
                + g21_e_bc.len()
                + t2_11.len()
                + t2_12.len()
                + 2 * v1v1v2)
                .saturating_mul(8);
            if need_bytes <= calchem_cuda::resolve_gpu_memory_limit().saturating_sub(64usize << 20) {
                if let (
                    Some(d_g11),
                    Some(d_g12),
                    Some(d_g21),
                    Some(d_t2_11),
                    Some(d_t2_12),
                    Some(d_w),
                    Some(d_tmp),
                ) = (
                    calchem_cuda::linalg::GpuBuf::upload_f64(&g11_ab_e),
                    calchem_cuda::linalg::GpuBuf::upload_f64(&g12_e_bc),
                    calchem_cuda::linalg::GpuBuf::upload_f64(&g21_e_bc),
                    calchem_cuda::linalg::GpuBuf::upload_f64(t2_11),
                    calchem_cuda::linalg::GpuBuf::upload_f64(t2_12),
                    calchem_cuda::linalg::GpuBuf::alloc_f64(v1v1v2),
                    calchem_cuda::linalg::GpuBuf::alloc_f64(v1v1v2),
                ) {
                    let mut w_buf = vec![0.0f64; v1v1v2];
                    let mut tmp = vec![0.0f64; v1v1v2];
                    let mut tmp_h = vec![0.0f64; v1v1v2];
                    let mut o_mc = vec![0.0f64; o1 * v2];
                    let mut o_bm1 = vec![0.0f64; v1 * o1];
                    let mut o_bm2 = vec![0.0f64; v1 * o2];
                    let mut total = 0.0f64;
                    let mut ok = true;

                    for &(i, j, k) in &triples {
                        // Term 1 (GPU): w = g11_ab_e[j] * t2_12[i, k] - g11_ab_e[i] * t2_12[j, k]
                        let r1a = calchem_cuda::linalg::cublas_dgemm_dev(
                            v1v1, v2, v1, 1.0, &d_g11, j * v1v1 * v1, false,
                            &d_t2_12, (i * o2 + k) * v1v2, false, 0.0, &d_w, 0,
                        );
                        let r1b = calchem_cuda::linalg::cublas_dgemm_dev(
                            v1v1, v2, v1, -1.0, &d_g11, i * v1v1 * v1, false,
                            &d_t2_12, (j * o2 + k) * v1v2, false, 1.0, &d_w, 0,
                        );
                        if !matches!(r1a, Ok(true)) || !matches!(r1b, Ok(true)) || !d_w.download_f64(&mut w_buf) {
                            ok = false;
                            break;
                        }
                        gpu_k.fetch_add(2, Ordering::Relaxed);

                        // Term 2 (GPU): tmp = t2_11[i, j] * g12_e_bc[k] -> P(a, b) into w_buf
                        let r2 = calchem_cuda::linalg::cublas_dgemm_dev(
                            v1, v1v2, v1, 1.0, &d_t2_11, (i * o1 + j) * v1v1, false,
                            &d_g12, k * v1 * v1v2, false, 0.0, &d_tmp, 0,
                        );
                        if !matches!(r2, Ok(true)) || !d_tmp.download_f64(&mut tmp) {
                            ok = false;
                            break;
                        }
                        gpu_k.fetch_add(1, Ordering::Relaxed);
                        for a in 0..v1 {
                            for b in 0..a {
                                let dst = &mut w_buf[(a * v1 + b) * v2..(a * v1 + b + 1) * v2];
                                let s_ab = &tmp[(a * v1 + b) * v2..(a * v1 + b + 1) * v2];
                                let s_ba = &tmp[(b * v1 + a) * v2..(b * v1 + a + 1) * v2];
                                for c in 0..v2 {
                                    dst[c] += s_ab[c] - s_ba[c];
                                }
                            }
                        }

                        // Term 3 (GPU): P(i,j) P(a,b) t2_12[ii, k] * g21_e_bc[jj]
                        let r3a = calchem_cuda::linalg::cublas_dgemm_dev(
                            v1, v1v2, v2, 1.0, &d_t2_12, (i * o2 + k) * v1v2, false,
                            &d_g21, j * v2 * v1v2, false, 0.0, &d_tmp, 0,
                        );
                        let r3b = calchem_cuda::linalg::cublas_dgemm_dev(
                            v1, v1v2, v2, -1.0, &d_t2_12, (j * o2 + k) * v1v2, false,
                            &d_g21, i * v2 * v1v2, false, 1.0, &d_tmp, 0,
                        );
                        if !matches!(r3a, Ok(true)) || !matches!(r3b, Ok(true)) || !d_tmp.download_f64(&mut tmp) {
                            ok = false;
                            break;
                        }
                        gpu_k.fetch_add(2, Ordering::Relaxed);
                        for a in 0..v1 {
                            for b in 0..a {
                                let dst = &mut w_buf[(a * v1 + b) * v2..(a * v1 + b + 1) * v2];
                                let s_ab = &tmp[(a * v1 + b) * v2..(a * v1 + b + 1) * v2];
                                let s_ba = &tmp[(b * v1 + a) * v2..(b * v1 + a + 1) * v2];
                                for c in 0..v2 {
                                    dst[c] += s_ab[c] - s_ba[c];
                                }
                            }
                        }

                        // Hole terms 4a, 4b, 4c (O(o v^3) CPU BLAS-3 — tiny!)
                        for &(ii, jj, si) in &[(i, j, 1.0f64), (j, i, -1.0)] {
                            for m in 0..o1 {
                                for c in 0..v2 {
                                    o_mc[m * v2 + c] = g12_mc_ik(m, jj, k, c);
                                }
                            }
                            let t11_m = &t2_11_abm[ii * v1v1 * o1..(ii + 1) * v1v1 * o1];
                            gemm_nn_into(v1v1, v2, o1, t11_m, &o_mc, &mut tmp_h);
                            for a in 0..v1 {
                                for b in 0..a {
                                    let off = (a * v1 + b) * v2;
                                    for c in 0..v2 {
                                        w_buf[off + c] -= si * tmp_h[off + c];
                                    }
                                }
                            }
                            // 4c: -si * P(a,b) sum_{m2} t2_12[ii, m2, aa, c] * g21_ma_ki(m2, k, jj, bb)
                            for bb in 0..v1 {
                                for m in 0..o2 {
                                    o_bm2[bb * o2 + m] = g21_ma_ki(m, k, jj, bb);
                                }
                            }
                            let t12_im = &t2_12[ii * o2 * v1v2..(ii + 1) * o2 * v1v2];
                            gemm_nn_into(v1, v1v2, o2, &o_bm2, t12_im, &mut tmp_h);
                            // tmp_h[bb, aa, c]
                            for a in 0..v1 {
                                for b in 0..a {
                                    let dst = &mut w_buf[(a * v1 + b) * v2..(a * v1 + b + 1) * v2];
                                    let s_ba = &tmp_h[(b * v1 + a) * v2..(b * v1 + a + 1) * v2];
                                    let s_ab = &tmp_h[(a * v1 + b) * v2..(a * v1 + b + 1) * v2];
                                    for c in 0..v2 {
                                        dst[c] -= si * (s_ba[c] - s_ab[c]);
                                    }
                                }
                            }
                        }
                        // 4b: -P(a,b) sum_{m1} t2_12[m1, k, aa, c] * g11_ma_ij(m1, i, j, bb)
                        for bb in 0..v1 {
                            for m in 0..o1 {
                                o_bm1[bb * o1 + m] = g11_ma_ij(m, i, j, bb);
                            }
                        }
                        let t12_mk = &t2_12_mk[k * o1 * v1v2..(k + 1) * o1 * v1v2];
                        gemm_nn_into(v1, v1v2, o1, &o_bm1, t12_mk, &mut tmp_h);
                        for a in 0..v1 {
                            for b in 0..a {
                                let dst = &mut w_buf[(a * v1 + b) * v2..(a * v1 + b + 1) * v2];
                                let s_ba = &tmp_h[(b * v1 + a) * v2..(b * v1 + a + 1) * v2];
                                let s_ab = &tmp_h[(a * v1 + b) * v2..(a * v1 + b + 1) * v2];
                                for c in 0..v2 {
                                    dst[c] -= s_ba[c] - s_ab[c];
                                }
                            }
                        }

                        total += eval_w_mix(i, j, k, &w_buf);
                    }
                    if ok {
                        Some(total)
                    } else {
                        gpu_fb.fetch_add(1, Ordering::Relaxed);
                        None
                    }
                } else {
                    gpu_fb.fetch_add(1, Ordering::Relaxed);
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        if let Some(e) = gpu_e {
            return Ok(e);
        }

        // Rayon-parallel CPU BLAS-3 path
        let e_mix: f64 = triples
            .par_iter()
            .map_init(
                || {
                    (
                        vec![0.0f64; v1v1v2],
                        vec![0.0f64; v1v1v2],
                        vec![0.0f64; o1 * v2],
                        vec![0.0f64; v1 * o1],
                        vec![0.0f64; v1 * o2],
                    )
                },
                |(w_buf, tmp, o_mc, o_bm1, o_bm2), &(i, j, k)| {
                    w_buf.fill(0.0);
                    // Term 1: P(i, j) g11_ab_e[jj] * t2_12[ii, k]
                    for &(ii, jj, si) in &[(i, j, 1.0f64), (j, i, -1.0)] {
                        let g11_j = &g11_ab_e[jj * v1v1 * v1..(jj + 1) * v1v1 * v1];
                        let t12_ik = &t2_12[(ii * o2 + k) * v1v2..(ii * o2 + k + 1) * v1v2];
                        gemm_nn_into(v1v1, v2, v1, g11_j, t12_ik, tmp);
                        for idx in 0..v1v1v2 {
                            w_buf[idx] += si * tmp[idx];
                        }
                    }
                    // Term 2: P(a, b) t2_11[i, j] * g12_e_bc[k]
                    let t11_ij = &t2_11[(i * o1 + j) * v1v1..(i * o1 + j + 1) * v1v1];
                    let g12_k = &g12_e_bc[k * v1 * v1v2..(k + 1) * v1 * v1v2];
                    gemm_nn_into(v1, v1v2, v1, t11_ij, g12_k, tmp);
                    for a in 0..v1 {
                        for b in 0..a {
                            let dst = &mut w_buf[(a * v1 + b) * v2..(a * v1 + b + 1) * v2];
                            let s_ab = &tmp[(a * v1 + b) * v2..(a * v1 + b + 1) * v2];
                            let s_ba = &tmp[(b * v1 + a) * v2..(b * v1 + a + 1) * v2];
                            for c in 0..v2 {
                                dst[c] += s_ab[c] - s_ba[c];
                            }
                        }
                    }
                    // Term 3: P(i, j) P(a, b) t2_12[ii, k] * g21_e_bc[jj]
                    for &(ii, jj, si) in &[(i, j, 1.0f64), (j, i, -1.0)] {
                        let t12_ik = &t2_12[(ii * o2 + k) * v1v2..(ii * o2 + k + 1) * v1v2];
                        let g21_j = &g21_e_bc[jj * v2 * v1v2..(jj + 1) * v2 * v1v2];
                        gemm_nn_into(v1, v1v2, v2, t12_ik, g21_j, tmp);
                        for a in 0..v1 {
                            for b in 0..a {
                                let dst = &mut w_buf[(a * v1 + b) * v2..(a * v1 + b + 1) * v2];
                                let s_ab = &tmp[(a * v1 + b) * v2..(a * v1 + b + 1) * v2];
                                let s_ba = &tmp[(b * v1 + a) * v2..(b * v1 + a + 1) * v2];
                                for c in 0..v2 {
                                    dst[c] += si * (s_ab[c] - s_ba[c]);
                                }
                            }
                        }
                    }
                    // Hole terms 4a, 4c
                    for &(ii, jj, si) in &[(i, j, 1.0f64), (j, i, -1.0)] {
                        for m in 0..o1 {
                            for c in 0..v2 {
                                o_mc[m * v2 + c] = g12_mc_ik(m, jj, k, c);
                            }
                        }
                        let t11_m = &t2_11_abm[ii * v1v1 * o1..(ii + 1) * v1v1 * o1];
                        gemm_nn_into(v1v1, v2, o1, t11_m, o_mc, tmp);
                        for a in 0..v1 {
                            for b in 0..a {
                                let off = (a * v1 + b) * v2;
                                for c in 0..v2 {
                                    w_buf[off + c] -= si * tmp[off + c];
                                }
                            }
                        }
                        for bb in 0..v1 {
                            for m in 0..o2 {
                                o_bm2[bb * o2 + m] = g21_ma_ki(m, k, jj, bb);
                            }
                        }
                        let t12_im = &t2_12[ii * o2 * v1v2..(ii + 1) * o2 * v1v2];
                        gemm_nn_into(v1, v1v2, o2, o_bm2, t12_im, tmp);
                        for a in 0..v1 {
                            for b in 0..a {
                                let dst = &mut w_buf[(a * v1 + b) * v2..(a * v1 + b + 1) * v2];
                                let s_ba = &tmp[(b * v1 + a) * v2..(b * v1 + a + 1) * v2];
                                let s_ab = &tmp[(a * v1 + b) * v2..(a * v1 + b + 1) * v2];
                                for c in 0..v2 {
                                    dst[c] -= si * (s_ba[c] - s_ab[c]);
                                }
                            }
                        }
                    }
                    // Hole term 4b
                    for bb in 0..v1 {
                        for m in 0..o1 {
                            o_bm1[bb * o1 + m] = g11_ma_ij(m, i, j, bb);
                        }
                    }
                    let t12_mk = &t2_12_mk[k * o1 * v1v2..(k + 1) * o1 * v1v2];
                    gemm_nn_into(v1, v1v2, o1, o_bm1, t12_mk, tmp);
                    for a in 0..v1 {
                        for b in 0..a {
                            let dst = &mut w_buf[(a * v1 + b) * v2..(a * v1 + b + 1) * v2];
                            let s_ba = &tmp[(b * v1 + a) * v2..(b * v1 + a + 1) * v2];
                            let s_ab = &tmp[(a * v1 + b) * v2..(a * v1 + b + 1) * v2];
                            for c in 0..v2 {
                                dst[c] -= s_ba[c] - s_ab[c];
                            }
                        }
                    }
                    eval_w_mix(i, j, k, w_buf)
                },
            )
            .sum();
        Ok(e_mix)
    };

    // Transpose t2ab -> t2ba (ob, oa, vb, va) and ovov_ab -> ovov_ba (ob, vb, oa, va) for `abb`
    let mut t2ba = vec![0.0f64; ob * oa * vb * va];
    for i in 0..oa {
        for j in 0..ob {
            for a in 0..va {
                for b in 0..vb {
                    t2ba[((j * oa + i) * vb + b) * va + a] =
                        t2ab[((i * ob + j) * va + a) * vb + b];
                }
            }
        }
    }
    let mut ovov_ba = vec![0.0f64; ob * vb * oa * va];
    for i in 0..oa {
        for a in 0..va {
            for j in 0..ob {
                for b in 0..vb {
                    ovov_ba[((j * vb + b) * oa + i) * va + a] =
                        ovov_ab[((i * va + a) * ob + j) * vb + b];
                }
            }
        }
    }

    // aab
    e_total += mixed_spin(
        oa, va, ob, vb, eps_oa, eps_va, eps_ob, eps_vb, t1a, t1b, t2aa, t2ab, b_ova, b_ovb, b_vva,
        b_vvb, ovov_aa, ovov_ab, ooov_aa, ooov_ab, ooov_ba,
    )?;
    // abb
    e_total += mixed_spin(
        ob, vb, oa, va, eps_ob, eps_vb, eps_oa, eps_va, t1b, t1a, t2bb, &t2ba, b_ovb, b_ova, b_vvb,
        b_vva, ovov_bb, &ovov_ba, ooov_bb, ooov_ba, ooov_ab,
    )?;

    Ok(e_total)
}
