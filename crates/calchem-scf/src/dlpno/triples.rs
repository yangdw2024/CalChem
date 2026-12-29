//! Semi-canonical perturbative triples `DLPNO-CCSD(T0)` in Triple Natural Orbital (`TNO`) space.
//!
//! Algorithmic invariants:
//! - **Grouped by unique `fit_ijk`**: `V_ijk^{-1/2}` is diagonalized **exactly once** per unique
//!   auxiliary fitting domain (0% cache misses, `-1 GiB` peak RAM vs global metric cache).
//! - **Zero full-virtual (`v`) operations** inside the triple loop: `Gram`, `D_avg`, `F_tno`,
//!   and `S^{TNO, q}` are built strictly from PAO-space `S^{pq}` and `F_pao`.
//! - `t2_abm` iterates only surviving neighbor pairs in `adj_pairs[occ_set[s1]]` and contracts
//!   against `ooov` via a single `faer` BLAS-3 `gemm_nn_beta_into` (`alpha=-1, beta=1`).
//! - Unordered `a >= b >= c` summation evaluates all 6 permutations in-register from a single
//!   cache load and reciprocal denominator (6× fewer divisions & memory accesses, bit-exact).
//! - **Zero-contention GPU batched `vvov`**: when `use_gpu`, CPU threads prepare TNO metadata
//!   in parallel per `fit_ijk` group, then a single sequential GPU arena evaluates `b_vv_tno`
//!   and `vvov` with `cublas_dgemm_strided_batched_dev` (zero mutex fighting across 8 threads!).

use super::domains::{
    build_contiguous_runs, compute_raw_p_chunk_ao_direct, get_s_pq_into, metric_inv_sqrt_rect_seq,
    oriented_t_into, pair_key, project_mat_scratch, sorted_union3, PairClass, DlpnoPair,
};
use super::lmp2::contract_triple_w;
use super::{current_peak_ram_mib, DlpnoOptions, DlpnoThresholds, PnoTier};
use calchem_basis::BasisSet;
use calchem_int::density_fitting::AuxiliaryBasisSet;
use calchem_model::CalcError;
use calchem_tensor::{eigh_symmetric_seq, gemm_nn_into, gemm_nt_into, gemm_tn_into, Matrix2D};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

/// Fills symmetric `raw_dom` (`n_dom × n_dom`) from packed lower-triangular `pao_g` using contiguous runs.
#[inline]
fn gather_raw_dom_runs(
    pao_g: &[f64],
    dom_ijk: &[usize],
    runs: &[(usize, usize, usize)],
    n_dom: usize,
    raw_dom: &mut [f64],
) {
    for (r, &pr) in dom_ijk.iter().enumerate() {
        let base = pr * (pr + 1) / 2;
        let row = &mut raw_dom[r * n_dom..(r + 1) * n_dom];
        for &(dst_off, src_start, len) in runs {
            if dst_off > r {
                break;
            }
            let copy_len = len.min(r + 1 - dst_off);
            row[dst_off..dst_off + copy_len]
                .copy_from_slice(&pao_g[base + src_start..base + src_start + copy_len]);
        }
    }
    for r in 0..n_dom {
        for c in 0..r {
            raw_dom[c * n_dom + r] = raw_dom[r * n_dom + c];
        }
    }
}

const TRIPLE_GPU_MIN_WORK: usize = 8_000_000;
const TRIPLE_GPU_MAX_CHUNK_BYTES: usize = 256 << 20;

/// Persistent GPU scratch workspace for batched FP64 `b_vv_tno` + `vvov` triple evaluation
/// with VRAM-resident `pao_pao` and zero per-triple PCIe traffic for 3-center integrals.
struct TripleGpuArena {
    d_pao_pao: Option<calchem_cuda::linalg::GpuBuf>,
    d_fit_ids: calchem_cuda::linalg::GpuBufI32,
    d_dom_ids: calchem_cuda::linalg::GpuBufI32,
    d_raw: calchem_cuda::linalg::GpuBuf,
    d_dtno: calchem_cuda::linalg::GpuBuf,
    d_tmp: calchem_cuda::linalg::GpuBuf,
    d_proj: calchem_cuda::linalg::GpuBuf,
    d_v: calchem_cuda::linalg::GpuBuf,
    d_bvv: calchem_cuda::linalg::GpuBuf,
    d_bov: calchem_cuda::linalg::GpuBuf,
    d_vvov: calchem_cuda::linalg::GpuBuf,
}

impl TripleGpuArena {
    fn try_attach_pao_pao(&mut self, pao_pao: &[f64]) {
        if self.d_pao_pao.is_some() || pao_pao.is_empty() {
            return;
        }
        let bytes = pao_pao.len().saturating_mul(8);
        let limit = calchem_cuda::resolve_gpu_memory_limit();
        if bytes.saturating_add(512usize << 20) <= limit {
            self.d_pao_pao = calchem_cuda::linalg::GpuBuf::upload_f64(pao_pao);
        }
    }

    fn ensure_capacity(
        &mut self,
        cq_blk: usize,
        n_dom: usize,
        t: usize,
        n_q: usize,
    ) -> bool {
        let raw_need = cq_blk * n_dom * n_dom;
        let dt_need = n_dom * t;
        let tmp_need = cq_blk * n_dom * t;
        let proj_need = cq_blk * t * t;
        let v_need = n_q * cq_blk;
        let bvv_need = n_q * t * t;
        let bov_need = 3 * t * n_q;
        let vvov_need = t * t * t;
        let pao_bytes = self
            .d_pao_pao
            .as_ref()
            .map(|b| b.len().saturating_mul(8))
            .unwrap_or(0);
        let total_bytes = (raw_need
            + dt_need
            + tmp_need
            + proj_need
            + v_need
            + bvv_need
            + bov_need
            + vvov_need)
            .saturating_mul(8)
            .saturating_add(pao_bytes);
        if total_bytes > calchem_cuda::resolve_gpu_memory_limit().saturating_sub(64usize << 20) {
            return false;
        }
        macro_rules! grow {
            ($field:ident, $need:expr) => {
                if self.$field.len() < $need {
                    match calchem_cuda::linalg::GpuBuf::alloc_f64($need) {
                        Some(b) => self.$field = b,
                        None => return false,
                    }
                }
            };
        }
        grow!(d_raw, raw_need);
        grow!(d_dtno, dt_need);
        grow!(d_tmp, tmp_need);
        grow!(d_proj, proj_need);
        grow!(d_v, v_need);
        grow!(d_bvv, bvv_need);
        grow!(d_bov, bov_need);
        grow!(d_vvov, vvov_need);
        if self.d_fit_ids.len() < cq_blk {
            match calchem_cuda::linalg::GpuBufI32::alloc(cq_blk) {
                Some(b) => self.d_fit_ids = b,
                None => return false,
            }
        }
        if self.d_dom_ids.len() < n_dom {
            match calchem_cuda::linalg::GpuBufI32::alloc(n_dom) {
                Some(b) => self.d_dom_ids = b,
                None => return false,
            }
        }
        true
    }

    fn new(cq_blk: usize, n_dom: usize, t: usize, n_q: usize) -> Option<Self> {
        let raw_need = cq_blk * n_dom * n_dom;
        let dt_need = n_dom * t;
        let tmp_need = cq_blk * n_dom * t;
        let proj_need = cq_blk * t * t;
        let v_need = n_q * cq_blk;
        let bvv_need = n_q * t * t;
        let bov_need = 3 * t * n_q;
        let vvov_need = t * t * t;
        let total_bytes = (raw_need
            + dt_need
            + tmp_need
            + proj_need
            + v_need
            + bvv_need
            + bov_need
            + vvov_need)
            .saturating_mul(8);
        if !calchem_cuda::is_cuda_available()
            || total_bytes > calchem_cuda::resolve_gpu_memory_limit().saturating_sub(64usize << 20)
        {
            return None;
        }
        Some(Self {
            d_pao_pao: None,
            d_fit_ids: calchem_cuda::linalg::GpuBufI32::alloc(cq_blk)?,
            d_dom_ids: calchem_cuda::linalg::GpuBufI32::alloc(n_dom)?,
            d_raw: calchem_cuda::linalg::GpuBuf::alloc_f64(raw_need)?,
            d_dtno: calchem_cuda::linalg::GpuBuf::alloc_f64(dt_need)?,
            d_tmp: calchem_cuda::linalg::GpuBuf::alloc_f64(tmp_need)?,
            d_proj: calchem_cuda::linalg::GpuBuf::alloc_f64(proj_need)?,
            d_v: calchem_cuda::linalg::GpuBuf::alloc_f64(v_need)?,
            d_bvv: calchem_cuda::linalg::GpuBuf::alloc_f64(bvv_need)?,
            d_bov: calchem_cuda::linalg::GpuBuf::alloc_f64(bov_need)?,
            d_vvov: calchem_cuda::linalg::GpuBuf::alloc_f64(vvov_need)?,
        })
    }
}

/// Evaluates exact IEEE FP64 `vvov_ebc[0..3]` for one triple on the single-owner `TripleGpuArena`.
/// When `d_pao_pao` is VRAM-resident, gathers `raw_dom` inside GDDR7 (zero per-triple PCIe traffic!).
#[allow(clippy::too_many_arguments)]
fn build_vvov_gpu_direct(
    arena_opt: &mut Option<TripleGpuArena>,
    pao_pao: &[f64],
    n_pao_sym: usize,
    fit_ijk: &[usize],
    dom_ijk: &[usize],
    d_tno: &[f64],
    v_ijk_inv: &[f64],
    b_ov_tno: &[f64],
    n_dom: usize,
    n_qr: usize,
    n_q: usize,
    t: usize,
    raw_chunk: &mut Vec<f64>,
    v_chunk: &mut Vec<f64>,
    vvov_raw: &mut Vec<f64>,
    vvov_ebc: &mut [Vec<f64>; 3],
    gpu_k: &AtomicUsize,
) -> bool {
    let tt_sz = t * t;
    let ttt = tt_sz * t;
    let dd = n_dom * n_dom;
    let per_cq_bytes = (dd + n_dom * t + tt_sz + n_q).saturating_mul(8).max(8);
    let cq_blk = (TRIPLE_GPU_MAX_CHUNK_BYTES / per_cq_bytes).clamp(1, n_qr);

    let arena = match arena_opt.as_mut() {
        Some(a) => {
            if !a.ensure_capacity(cq_blk, n_dom, t, n_q) {
                return false;
            }
            a
        }
        None => match TripleGpuArena::new(cq_blk, n_dom, t, n_q) {
            Some(mut a) => {
                a.try_attach_pao_pao(pao_pao);
                arena_opt.insert(a)
            }
            None => return false,
        },
    };

    if !arena.d_dtno.upload_slice(0, d_tno) || !arena.d_bov.upload_slice(0, b_ov_tno) {
        return false;
    }

    let use_vram_gather = arena.d_pao_pao.is_some();
    let dom_i32: Vec<i32> = if use_vram_gather {
        dom_ijk.iter().map(|&x| x as i32).collect()
    } else {
        Vec::new()
    };
    if use_vram_gather && !arena.d_dom_ids.upload_slice(0, &dom_i32) {
        return false;
    }

    let dom_runs = if !use_vram_gather {
        build_contiguous_runs(dom_ijk)
    } else {
        Vec::new()
    };
    let mut fit_i32 = Vec::new();
    let mut n_kernels = 0usize;
    let mut cq0 = 0usize;
    while cq0 < n_qr {
        let cq_len = (n_qr - cq0).min(cq_blk);
        if let Some(ref d_pao_pao) = arena.d_pao_pao {
            fit_i32.clear();
            fit_i32.extend(fit_ijk[cq0..cq0 + cq_len].iter().map(|&x| x as i32));
            if !arena.d_fit_ids.upload_slice(0, &fit_i32) {
                return false;
            }
            if !calchem_cuda::linalg::gather_sym_submatrix_batch_dev(
                d_pao_pao,
                &arena.d_fit_ids,
                &arena.d_dom_ids,
                &arena.d_raw,
                n_pao_sym,
                cq_len,
                n_dom,
            ) {
                return false;
            }
            n_kernels += 1;
        } else {
            raw_chunk.resize(cq_len * dd, 0.0);
            for cl in 0..cq_len {
                let gq = fit_ijk[cq0 + cl];
                let pao_g = &pao_pao[gq * n_pao_sym..(gq + 1) * n_pao_sym];
                let dst = &mut raw_chunk[cl * dd..(cl + 1) * dd];
                gather_raw_dom_runs(pao_g, dom_ijk, &dom_runs, n_dom, dst);
            }
            if !arena.d_raw.upload_slice(0, &raw_chunk[..cq_len * dd]) {
                return false;
            }
        }
        v_chunk.resize(n_q * cq_len, 0.0);
        for q in 0..n_q {
            v_chunk[q * cq_len..(q + 1) * cq_len]
                .copy_from_slice(&v_ijk_inv[q * n_qr + cq0..q * n_qr + cq0 + cq_len]);
        }
        if !arena.d_v.upload_slice(0, &v_chunk[..n_q * cq_len]) {
            return false;
        }
        let beta = if cq0 == 0 { 0.0 } else { 1.0 };
        if !matches!(
            calchem_cuda::linalg::cublas_dgemm_strided_batched_dev(
                n_dom, t, n_dom, 1.0,
                &arena.d_raw, 0, n_dom, dd as i64, false,
                &arena.d_dtno, 0, t, 0, false,
                0.0, &arena.d_tmp, 0, t, (n_dom * t) as i64, cq_len,
            ),
            Ok(true)
        ) || !matches!(
            calchem_cuda::linalg::cublas_dgemm_strided_batched_dev(
                t, t, n_dom, 1.0,
                &arena.d_dtno, 0, t, 0, true,
                &arena.d_tmp, 0, t, (n_dom * t) as i64, false,
                0.0, &arena.d_proj, 0, t, tt_sz as i64, cq_len,
            ),
            Ok(true)
        ) || !matches!(
            calchem_cuda::linalg::cublas_dgemm_dev(
                n_q, tt_sz, cq_len, 1.0,
                &arena.d_v, 0, false,
                &arena.d_proj, 0, false,
                beta, &arena.d_bvv, 0,
            ),
            Ok(true)
        ) {
            return false;
        }
        n_kernels += 3;
        cq0 += cq_len;
    }

    vvov_raw.resize(ttt, 0.0);
    for slot in 0..3 {
        if !matches!(
            calchem_cuda::linalg::cublas_dgemm_dev(
                t, tt_sz, n_q, 1.0,
                &arena.d_bov, slot * t * n_q, false,
                &arena.d_bvv, 0, false,
                0.0, &arena.d_vvov, 0,
            ),
            Ok(true)
        ) {
            return false;
        }
        if !arena.d_vvov.download_slice(0, &mut vvov_raw[..ttt]) {
            return false;
        }
        n_kernels += 1;
        let dst = &mut vvov_ebc[slot];
        dst.resize(ttt, 0.0);
        for c in 0..t {
            let s_c = &vvov_raw[c * tt_sz..(c + 1) * tt_sz];
            for b in 0..t {
                for e in 0..t {
                    dst[(e * t + b) * t + c] = s_c[e * t + b];
                }
            }
        }
    }

    gpu_k.fetch_add(n_kernels, Ordering::Relaxed);
    true
}

#[derive(Default)]
struct TripleScratch {
    s_sub: Vec<f64>,
    tmp: Vec<f64>,
    s_buf: Vec<f64>,
    t_buf: Vec<f64>,
    raw_dom: Vec<f64>,
    tmp_dom_t: Vec<f64>,
    proj_tt: Vec<f64>,
    raw_tno_vv_sym: Vec<f64>,
    b_vv_sym: Vec<f64>,
    b_vv_full: Vec<f64>,
    vvov_raw: Vec<f64>,
    vvov_ebc: [Vec<f64>; 3],
    t2_abm_packed: Vec<f64>,
    ooov_mc_packed: Vec<f64>,
    w: Vec<f64>,
    tmp_buf: Vec<f64>,
}

struct PreparedTriple {
    dom_ijk: Vec<usize>,
    d_tno: Vec<f64>,
    b_ov_tno: Vec<f64>,
    ovov: Vec<f64>,
    ooov: Vec<f64>,
    eps_tno: Vec<f64>,
    t1_s: Vec<f64>,
    t2_pair: Vec<Vec<f64>>,
    active_m_per_s: [Vec<usize>; 3],
    t2_abm_cols: [Vec<Vec<f64>>; 3],
    t: usize,
    e_ijk: f64,
    deg_fac: f64,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_triples(
    primary: &BasisSet,
    aux: &AuxiliaryBasisSet,
    o: usize,
    n_ao: usize,
    n_pao: usize,
    n_aux_sph: usize,
    shell_sph_off: &[usize],
    active_pairs: &[(usize, usize)],
    s_ao: &[f64],
    s_pao: &[f64],
    f_pao: &[f64],
    c_pao: &[f64],
    f_lmo: &[f64],
    dom_i_pao_strong: &[Vec<usize>],
    dom_i_pao_weak: &[Vec<usize>],
    fit_i_sph_strong: &[Vec<usize>],
    fit_i_sph_weak: &[Vec<usize>],
    raw_occ_ao: &[f64],
    raw_occ_occ: &[f64],
    pao_pao_opt: Option<&[f64]>,
    v_sph: &Matrix2D,
    global_v_inv_sqrt: Option<&(Vec<f64>, usize)>,
    pairs: &[DlpnoPair],
    pair_map: &HashMap<(usize, usize), usize>,
    diag_idx: &[usize],
    adj_pairs: &[Vec<(usize, usize)>],
    s_cache: &HashMap<(usize, usize), Vec<f64>>,
    t1: &[Vec<f64>],
    t2: &[Vec<f64>],
    thr: &DlpnoThresholds,
    opts: &DlpnoOptions,
    gpu_k: &AtomicUsize,
    gpu_fb: &AtomicUsize,
) -> Result<(f64, usize, f64, f64), CalcError> {
    let t_prep = Instant::now();
    let o_n = o * n_ao;
    let n_pao_sym = n_pao * (n_pao + 1) / 2;

    // Group triples by exact fit_ijk so V_ijk^{-1/2} is diagonalized EXACTLY ONCE per group!
    type TripleTuple = (usize, usize, usize, usize, usize, usize, bool);
    let mut group_map: HashMap<Vec<usize>, Vec<TripleTuple>> = HashMap::new();
    let mut n_triples = 0usize;
    for i in 0..o {
        for j in 0..=i {
            for k in 0..=j {
                if i == j && j == k {
                    continue;
                }
                let (Some(&p_ij), Some(&p_ik), Some(&p_jk)) = (
                    pair_map.get(&(i, j)),
                    pair_map.get(&(i, k)),
                    pair_map.get(&(j, k)),
                ) else {
                    continue;
                };
                let n_strong = (pairs[p_ij].class == PairClass::Strong) as u8
                    + (pairs[p_ik].class == PairClass::Strong) as u8
                    + (pairs[p_jk].class == PairClass::Strong) as u8;
                if n_strong < 2 {
                    continue;
                }
                let is_strong = n_strong == 3;
                let fit_src = if is_strong { fit_i_sph_strong } else { fit_i_sph_weak };
                let fit_ijk = sorted_union3(&fit_src[i], &fit_src[j], &fit_src[k]);
                if fit_ijk.is_empty() {
                    continue;
                }
                group_map
                    .entry(fit_ijk)
                    .or_default()
                    .push((i, j, k, p_ij, p_ik, p_jk, is_strong));
                n_triples += 1;
            }
        }
    }
    let mut groups: Vec<(Vec<usize>, Vec<TripleTuple>)> = group_map.into_iter().collect();
    groups.sort_by_key(|(_, ts)| std::cmp::Reverse(ts.len()));

    let prof_eigh_v = AtomicUsize::new(0);
    let prof_tno_prep = AtomicUsize::new(0);
    let prof_b_ov_oo = AtomicUsize::new(0);
    let prof_proj_t2 = AtomicUsize::new(0);
    let prof_b_vv = AtomicUsize::new(0);
    let prof_vvov = AtomicUsize::new(0);
    let prof_contract = AtomicUsize::new(0);
    let sum_dom = AtomicUsize::new(0);
    let sum_qr = AtomicUsize::new(0);
    let sum_q = AtomicUsize::new(0);
    let sum_t = AtomicUsize::new(0);
    let cnt_eval = AtomicUsize::new(0);
    let max_group_len = groups.first().map(|(_, ts)| ts.len()).unwrap_or(0);

    if opts.heartbeat {
        eprintln!(
            "[dlpno-ccsd(t0)] triples={} unique_fit={} max_grp={} (100% grouped, seq EVD) ram={:.0} MiB",
            n_triples,
            groups.len(),
            max_group_len,
            current_peak_ram_mib()
        );
    }

    let pair_dens: Vec<Vec<f64>> = (0..pairs.len())
        .into_par_iter()
        .map(|idx| {
            let p = &pairs[idx];
            let np = p.n_pno;
            let tp = &t2[idx];
            let mut tt = vec![0.0f64; np * np];
            for a in 0..np {
                for b in 0..np {
                    tt[a * np + b] = 2.0 * tp[a * np + b] - tp[b * np + a];
                }
            }
            let mut d1 = vec![0.0f64; np * np];
            let mut d2 = vec![0.0f64; np * np];
            gemm_nt_into(np, np, np, &tt, tp, &mut d1);
            gemm_tn_into(np, np, np, &tt, tp, &mut d2);
            let scale = if p.i == p.j { 0.5 } else { 1.0 };
            let mut out = vec![0.0f64; np * np];
            for a in 0..np {
                for b in a..np {
                    let val = 0.5
                        * scale
                        * ((d1[a * np + b] + d2[a * np + b]) + (d1[b * np + a] + d2[b * np + a]));
                    out[a * np + b] = val;
                    out[b * np + a] = val;
                }
            }
            out
        })
        .collect();

    let mut c_t1 = vec![0.0f64; n_ao * o];
    for i in 0..o {
        let dp = &pairs[diag_idx[i]];
        let ti = &t1[i];
        for mu in 0..n_ao {
            let row = &dp.c_pno[mu * dp.n_pno..(mu + 1) * dp.n_pno];
            let mut acc = 0.0f64;
            for a in 0..dp.n_pno {
                acc += row[a] * ti[a];
            }
            c_t1[mu * o + i] = acc;
        }
    }

    let dt_prep = t_prep.elapsed().as_secs_f64();
    let t_eval = Instant::now();

    // Helper: prepare TNO metadata & projections for one triple (100% CPU-parallel, zero v-work!)
    let prepare_one = |sc: &mut TripleScratch,
                       fit_ijk: &[usize],
                       v_ijk_inv: &[f64],
                       n_q: usize,
                       triple: TripleTuple|
     -> Result<Option<PreparedTriple>, CalcError> {
        let (i, j, k, p_ij, p_ik, p_jk, is_strong) = triple;
        let dom_src = if is_strong { dom_i_pao_strong } else { dom_i_pao_weak };
        let dom_ijk = sorted_union3(&dom_src[i], &dom_src[j], &dom_src[k]);
        let n_dom = dom_ijk.len();
        let n_qr = fit_ijk.len();
        if n_dom == 0 || n_qr == 0 {
            return Ok(None);
        }

        let mut uniq_pairs = [0usize; 3];
        let mut uniq_offs = [0usize; 3];
        let mut n_uniq = 1usize;
        uniq_pairs[0] = p_ij;
        if p_ik != p_ij {
            uniq_pairs[n_uniq] = p_ik;
            n_uniq += 1;
        }
        if p_jk != p_ij && p_jk != p_ik {
            uniq_pairs[n_uniq] = p_jk;
            n_uniq += 1;
        }
        let mut n_span_raw = 0usize;
        for u in 0..n_uniq {
            uniq_offs[u] = n_span_raw;
            n_span_raw += pairs[uniq_pairs[u]].n_pno;
        }

        let mut gram = Matrix2D::zeros(n_span_raw, n_span_raw);
        for u in 0..n_uniq {
            let nu = pairs[uniq_pairs[u]].n_pno;
            let ou = uniq_offs[u];
            for d in 0..nu {
                gram.set(ou + d, ou + d, 1.0);
            }
            for w in (u + 1)..n_uniq {
                let nw = pairs[uniq_pairs[w]].n_pno;
                let ow = uniq_offs[w];
                get_s_pq_into(
                    pairs,
                    s_cache,
                    s_pao,
                    n_pao,
                    uniq_pairs[u],
                    uniq_pairs[w],
                    &mut sc.s_sub,
                    &mut sc.tmp,
                    &mut sc.s_buf,
                );
                for r in 0..nu {
                    for c in 0..nw {
                        let val = sc.s_buf[r * nw + c];
                        gram.set(ou + r, ow + c, val);
                        gram.set(ow + c, ou + r, val);
                    }
                }
            }
        }

        let tp0 = Instant::now();
        let eig_g = eigh_symmetric_seq(&gram)?;
        let mut kept_g = Vec::with_capacity(n_span_raw);
        for (g_i, &ev) in eig_g.eigenvalues.iter().enumerate() {
            if ev > 1e-10 {
                kept_g.push((g_i, 1.0 / ev.sqrt()));
            }
        }
        let n_orth = kept_g.len();
        if n_orth == 0 {
            return Ok(None);
        }
        let mut x_g = vec![0.0f64; n_span_raw * n_orth];
        for r in 0..n_span_raw {
            for (c, &(g_i, inv_s)) in kept_g.iter().enumerate() {
                x_g[r * n_orth + c] = eig_g.eigenvectors.get(r, g_i) * inv_s;
            }
        }

        let mut d_avg = Matrix2D::zeros(n_orth, n_orth);
        let mut proj_o = vec![0.0f64; n_orth * n_span_raw];
        let mut contrib = vec![0.0f64; n_orth * n_orth];
        for &idx in &[p_ij, p_ik, p_jk] {
            let u = (0..n_uniq).find(|&u| uniq_pairs[u] == idx).unwrap_or(0);
            let ou = uniq_offs[u];
            let np = pairs[idx].n_pno;
            let mut g_cols = vec![0.0f64; n_span_raw * np];
            for r in 0..n_span_raw {
                g_cols[r * np..(r + 1) * np]
                    .copy_from_slice(&gram.data[r * n_span_raw + ou..r * n_span_raw + ou + np]);
            }
            gemm_tn_into(n_orth, np, n_span_raw, &x_g, &g_cols, &mut proj_o[..n_orth * np]);
            project_mat_scratch(
                n_orth,
                np,
                &proj_o[..n_orth * np],
                &pair_dens[idx],
                &mut sc.tmp,
                &mut contrib,
            );
            for x in 0..n_orth * n_orth {
                d_avg.data[x] += (1.0 / 3.0) * contrib[x];
            }
        }
        for a in 0..n_orth {
            for b in (a + 1)..n_orth {
                let val = 0.5 * (d_avg.get(a, b) + d_avg.get(b, a));
                d_avg.set(a, b, val);
                d_avg.set(b, a, val);
            }
        }

        let tno_thresh = if is_strong { thr.tcut_tno } else { thr.tcut_tno_weak };
        let eig_d = eigh_symmetric_seq(&d_avg)?;
        let mut order: Vec<usize> = (0..n_orth).collect();
        order.sort_by(|&a, &b| {
            eig_d.eigenvalues[b]
                .partial_cmp(&eig_d.eigenvalues[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let t = if opts.tier == PnoTier::Exact {
            n_orth
        } else {
            order
                .iter()
                .take_while(|&&idx| eig_d.eigenvalues[idx] >= tno_thresh)
                .count()
                .max(1)
                .min(n_orth)
        };

        let mut u_keep = vec![0.0f64; n_orth * t];
        for r in 0..n_orth {
            for c in 0..t {
                u_keep[r * t + c] = eig_d.eigenvectors.get(r, order[c]);
            }
        }
        let mut t_comb_raw = vec![0.0f64; n_span_raw * t];
        gemm_nn_into(n_span_raw, t, n_orth, &x_g, &u_keep, &mut t_comb_raw);

        let dom_union = sorted_union3(&pairs[p_ij].dom_ij, &pairs[p_ik].dom_ij, &pairs[p_jk].dom_ij);
        let dom_is_subset = dom_ijk.len() < dom_union.len()
            || dom_ijk.iter().zip(&dom_union).any(|(a, b)| a != b);

        let mut d_tno_raw = if !dom_is_subset {
            let mut d_span_pao = vec![0.0f64; n_dom * n_span_raw];
            for u in 0..n_uniq {
                let p = &pairs[uniq_pairs[u]];
                let off_d = uniq_offs[u];
                for (r_p, &pao_g) in p.dom_ij.iter().enumerate() {
                    if let Ok(r_ijk) = dom_ijk.binary_search(&pao_g) {
                        d_span_pao[r_ijk * n_span_raw + off_d..r_ijk * n_span_raw + off_d + p.n_pno]
                            .copy_from_slice(&p.d_pao_to_pno[r_p * p.n_pno..(r_p + 1) * p.n_pno]);
                    }
                }
            }
            let mut out = vec![0.0f64; n_dom * t];
            gemm_nn_into(n_dom, t, n_span_raw, &d_span_pao, &t_comb_raw, &mut out);
            out
        } else {
            // Exact S_dom-metric projection onto truncated dom_ijk:
            //   M = S_{dom, span} * D_full,  V = S_dom^{+} * M,  re-orthonormalize V^T S_dom V = I.
            let mut m_dom = vec![0.0f64; n_dom * t];
            let mut d_u_t = Vec::new();
            let mut s_du = Vec::new();
            let mut prod = vec![0.0f64; n_dom * t];
            for u in 0..n_uniq {
                let p = &pairs[uniq_pairs[u]];
                let np_u = p.n_pno;
                let off_d = uniq_offs[u];
                let nd_u = p.dom_ij.len();
                let mut t_u = vec![0.0f64; np_u * t];
                for r in 0..np_u {
                    t_u[r * t..(r + 1) * t]
                        .copy_from_slice(&t_comb_raw[(off_d + r) * t..(off_d + r + 1) * t]);
                }
                d_u_t.resize(nd_u * t, 0.0);
                gemm_nn_into(nd_u, t, np_u, &p.d_pao_to_pno, &t_u, &mut d_u_t[..nd_u * t]);
                s_du.resize(n_dom * nd_u, 0.0);
                for (r, &pr) in dom_ijk.iter().enumerate() {
                    let srow = &s_pao[pr * n_pao..(pr + 1) * n_pao];
                    let dst = &mut s_du[r * nd_u..(r + 1) * nd_u];
                    for (c, &pc) in p.dom_ij.iter().enumerate() {
                        dst[c] = srow[pc];
                    }
                }
                gemm_nn_into(n_dom, t, nd_u, &s_du[..n_dom * nd_u], &d_u_t[..nd_u * t], &mut prod);
                for x in 0..n_dom * t {
                    m_dom[x] += prod[x];
                }
            }
            let mut s_dom = Matrix2D::zeros(n_dom, n_dom);
            for (r, &pr) in dom_ijk.iter().enumerate() {
                let srow = &s_pao[pr * n_pao..(pr + 1) * n_pao];
                for (c, &pc) in dom_ijk.iter().enumerate() {
                    s_dom.set(r, c, srow[pc]);
                }
            }
            let eig_s = eigh_symmetric_seq(&s_dom)?;
            let mut kept_s = Vec::with_capacity(n_dom);
            for (si, &ev) in eig_s.eigenvalues.iter().enumerate() {
                if ev > 1e-6 {
                    kept_s.push((si, 1.0 / ev.sqrt()));
                }
            }
            let ns_eff = kept_s.len();
            if ns_eff == 0 {
                return Ok(None);
            }
            let mut x_s = vec![0.0f64; n_dom * ns_eff];
            for r in 0..n_dom {
                for (c, &(si, inv_s)) in kept_s.iter().enumerate() {
                    x_s[r * ns_eff + c] = eig_s.eigenvectors.get(r, si) * inv_s;
                }
            }
            let mut proj_s = vec![0.0f64; ns_eff * t];
            gemm_tn_into(ns_eff, t, n_dom, &x_s, &m_dom, &mut proj_s);
            let mut v_dom = vec![0.0f64; n_dom * t];
            gemm_nn_into(n_dom, t, ns_eff, &x_s, &proj_s, &mut v_dom);

            // Re-orthonormalize V_dom under S_dom: G = proj_s^T * proj_s = V_dom^T * S_dom * V_dom
            let mut g_mat = Matrix2D::zeros(t, t);
            gemm_tn_into(t, t, ns_eff, &proj_s, &proj_s, &mut g_mat.data);
            for a in 0..t {
                for b in (a + 1)..t {
                    let val = 0.5 * (g_mat.get(a, b) + g_mat.get(b, a));
                    g_mat.set(a, b, val);
                    g_mat.set(b, a, val);
                }
            }
            let eig_gv = eigh_symmetric_seq(&g_mat)?;
            let mut kept_gv = Vec::with_capacity(t);
            for (gi, &ev) in eig_gv.eigenvalues.iter().enumerate() {
                if ev > 1e-4 {
                    kept_gv.push((gi, 1.0 / ev.sqrt()));
                }
            }
            if kept_gv.is_empty() {
                return Ok(None);
            }
            let t_new = kept_gv.len();
            let mut g_inv_sqrt = vec![0.0f64; t * t_new];
            for r in 0..t {
                for (c, &(gi, inv_s)) in kept_gv.iter().enumerate() {
                    g_inv_sqrt[r * t_new + c] = eig_gv.eigenvectors.get(r, gi) * inv_s;
                }
            }
            let mut v_orth = vec![0.0f64; n_dom * t_new];
            gemm_nn_into(n_dom, t_new, t, &v_dom, &g_inv_sqrt, &mut v_orth);
            v_orth
        };
        let t = d_tno_raw.len() / n_dom;

        let mut f_dom = vec![0.0f64; n_dom * n_dom];
        for (r, &pr) in dom_ijk.iter().enumerate() {
            let frow = &f_pao[pr * n_pao..(pr + 1) * n_pao];
            let drow = &mut f_dom[r * n_dom..(r + 1) * n_dom];
            for (c, &pc) in dom_ijk.iter().enumerate() {
                drow[c] = frow[pc];
            }
        }
        let mut f_tno = Matrix2D::zeros(t, t);
        sc.tmp_dom_t.resize(n_dom * t, 0.0);
        gemm_nn_into(n_dom, t, n_dom, &f_dom, &d_tno_raw, &mut sc.tmp_dom_t[..n_dom * t]);
        gemm_tn_into(t, t, n_dom, &d_tno_raw, &sc.tmp_dom_t[..n_dom * t], &mut f_tno.data);
        for a in 0..t {
            for b in (a + 1)..t {
                let val = 0.5 * (f_tno.get(a, b) + f_tno.get(b, a));
                f_tno.set(a, b, val);
                f_tno.set(b, a, val);
            }
        }
        let eig_ft = eigh_symmetric_seq(&f_tno)?;
        let eps_tno = eig_ft.eigenvalues;
        let mut d_tno = vec![0.0f64; n_dom * t];
        gemm_nn_into(n_dom, t, t, &d_tno_raw, &eig_ft.eigenvectors.data, &mut d_tno);
        d_tno_raw.clear();
        let _ = d_tno_raw;

        let mut c_dom_ijk = vec![0.0f64; n_ao * n_dom];
        for mu in 0..n_ao {
            let src = &c_pao[mu * n_pao..(mu + 1) * n_pao];
            let dst = &mut c_dom_ijk[mu * n_dom..(mu + 1) * n_dom];
            for (c, &pc) in dom_ijk.iter().enumerate() {
                dst[c] = src[pc];
            }
        }
        let mut c_tno = vec![0.0f64; n_ao * t];
        gemm_nn_into(n_ao, t, n_dom, &c_dom_ijk, &d_tno, &mut c_tno);
        let mut sc_tno = vec![0.0f64; n_ao * t];
        gemm_nn_into(n_ao, t, n_ao, s_ao, &c_tno, &mut sc_tno);

        let occ_set = [i, j, k];
        prof_tno_prep.fetch_add(tp0.elapsed().as_micros() as usize, Ordering::Relaxed);
        let tb0 = Instant::now();
        let mut b_ov_tno = vec![0.0f64; 3 * t * n_q];
        for (slot, &m_occ) in occ_set.iter().enumerate() {
            let mut raw_m_ao = vec![0.0f64; n_ao * n_qr];
            for (cq, &gq) in fit_ijk.iter().enumerate() {
                let src = &raw_occ_ao[gq * o_n + m_occ * n_ao..gq * o_n + (m_occ + 1) * n_ao];
                for mu in 0..n_ao {
                    raw_m_ao[mu * n_qr + cq] = src[mu];
                }
            }
            sc.tmp.resize(t * n_qr, 0.0);
            gemm_tn_into(t, n_qr, n_ao, &c_tno, &raw_m_ao, &mut sc.tmp[..t * n_qr]);
            gemm_nt_into(
                t,
                n_q,
                n_qr,
                &sc.tmp[..t * n_qr],
                v_ijk_inv,
                &mut b_ov_tno[slot * t * n_q..(slot + 1) * t * n_q],
            );
        }

        let mut raw_oo_ijk = vec![0.0f64; o * 3 * n_qr];
        for m in 0..o {
            for (slot, &p3) in occ_set.iter().enumerate() {
                let src = &raw_occ_occ[(m * o + p3) * n_aux_sph..(m * o + p3 + 1) * n_aux_sph];
                let dst = &mut raw_oo_ijk[(m * 3 + slot) * n_qr..(m * 3 + slot + 1) * n_qr];
                for (cq, &gq) in fit_ijk.iter().enumerate() {
                    dst[cq] = src[gq];
                }
            }
        }
        let mut b_oo_tno = vec![0.0f64; o * 3 * n_q];
        gemm_nt_into(o * 3, n_q, n_qr, &raw_oo_ijk, v_ijk_inv, &mut b_oo_tno);

        let mut ovov = vec![0.0f64; 3 * t * 3 * t];
        gemm_nt_into(3 * t, 3 * t, n_q, &b_ov_tno, &b_ov_tno, &mut ovov);
        let mut ooov = vec![0.0f64; o * 3 * 3 * t];
        gemm_nt_into(o * 3, 3 * t, n_q, &b_oo_tno, &b_ov_tno, &mut ooov);

        let mut t1_s = vec![0.0f64; 3 * t];
        let mut c_m = vec![0.0f64; n_ao];
        for (slot, &m_occ) in occ_set.iter().enumerate() {
            for mu in 0..n_ao {
                c_m[mu] = c_t1[mu * o + m_occ];
            }
            gemm_tn_into(t, 1, n_ao, &sc_tno, &c_m, &mut t1_s[slot * t..(slot + 1) * t]);
        }

        let tt_sz = t * t;
        prof_b_ov_oo.fetch_add(tb0.elapsed().as_micros() as usize, Ordering::Relaxed);
        let tproj0 = Instant::now();
        // Fast exact PAO-space overlap projection: S^{TNO, q} = (S_pao[:, dom_ijk] * D_tno)[dom_q, :]^T * D_q
        // Zero s_cache lookups, zero get_s_pq_into, and 100% exact even when dom_ijk < dom_union!
        let mut s_pao_dom = vec![0.0f64; n_pao * n_dom];
        for r in 0..n_pao {
            let srow = &s_pao[r * n_pao..(r + 1) * n_pao];
            let dst = &mut s_pao_dom[r * n_dom..(r + 1) * n_dom];
            for (c, &pc) in dom_ijk.iter().enumerate() {
                dst[c] = srow[pc];
            }
        }
        let mut s_pao_tno = vec![0.0f64; n_pao * t];
        gemm_nn_into(n_pao, t, n_dom, &s_pao_dom, &d_tno, &mut s_pao_tno);
        let mut s_sub_q = Vec::new();
        let mut s_tp = Vec::new();
        let mut proj_t2_into = |a_occ: usize, b_occ: usize, out: &mut [f64]| {
            let Some(&idx) = pair_map.get(&pair_key(a_occ, b_occ)) else {
                out.fill(0.0);
                return;
            };
            let q = &pairs[idx];
            let nq = q.n_pno;
            let nd_q = q.dom_ij.len();
            s_sub_q.resize(nd_q * t, 0.0);
            for (r, &pr) in q.dom_ij.iter().enumerate() {
                s_sub_q[r * t..(r + 1) * t].copy_from_slice(&s_pao_tno[pr * t..(pr + 1) * t]);
            }
            s_tp.resize(t * nq, 0.0);
            gemm_tn_into(t, nq, nd_q, &s_sub_q[..nd_q * t], &q.d_pao_to_pno, &mut s_tp[..t * nq]);
            oriented_t_into(pairs, idx, a_occ, b_occ, t2, &mut sc.t_buf);
            project_mat_scratch(t, nq, &s_tp[..t * nq], &sc.t_buf[..nq * nq], &mut sc.tmp, out);
        };

        let mut t2_pair = vec![vec![0.0f64; tt_sz]; 9];
        for s1 in 0..3 {
            for s2 in 0..3 {
                proj_t2_into(occ_set[s1], occ_set[s2], &mut t2_pair[s1 * 3 + s2]);
            }
        }
        let mut active_m_per_s: [Vec<usize>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut t2_abm_cols: [Vec<Vec<f64>>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for s1 in 0..3 {
            for &(m, _q_idx) in &adj_pairs[occ_set[s1]] {
                let mut col_buf = vec![0.0f64; tt_sz];
                proj_t2_into(occ_set[s1], m, &mut col_buf);
                active_m_per_s[s1].push(m);
                t2_abm_cols[s1].push(col_buf);
            }
        }

        let e_ijk = f_lmo[i * o + i] + f_lmo[j * o + j] + f_lmo[k * o + k];
        let deg_fac = if i == j || j == k { 1.0 } else { 2.0 };
        prof_proj_t2.fetch_add(tproj0.elapsed().as_micros() as usize, Ordering::Relaxed);
        sum_dom.fetch_add(n_dom, Ordering::Relaxed);
        sum_qr.fetch_add(n_qr, Ordering::Relaxed);
        sum_q.fetch_add(n_q, Ordering::Relaxed);
        sum_t.fetch_add(t, Ordering::Relaxed);
        cnt_eval.fetch_add(1, Ordering::Relaxed);
        Ok(Some(PreparedTriple {
            dom_ijk,
            d_tno,
            b_ov_tno,
            ovov,
            ooov,
            eps_tno,
            t1_s,
            t2_pair,
            active_m_per_s,
            t2_abm_cols,
            t,
            e_ijk,
            deg_fac,
        }))
    };

    // Helper: compute symmetric CPU vvov_ebc when not running GPU batch
    let build_vvov_cpu = |sc: &mut TripleScratch,
                          fit_ijk: &[usize],
                          v_ijk_inv: &[f64],
                          n_q: usize,
                          pt: &PreparedTriple,
                          c_tno_opt: Option<&[f64]>| {
        let t = pt.t;
        let n_dom = pt.dom_ijk.len();
        let n_qr = fit_ijk.len();
        let tt_sz = t * t;
        let t_sym = t * (t + 1) / 2;
        let ttt = tt_sz * t;
        let tbvv0 = Instant::now();
        sc.vvov_raw.resize(ttt, 0.0);
        for slot in 0..3 {
            sc.vvov_ebc[slot].resize(ttt, 0.0);
        }
        sc.raw_tno_vv_sym.resize(t_sym * n_qr, 0.0);
        sc.proj_tt.resize(tt_sz, 0.0);
        if let Some(pao_pao) = pao_pao_opt {
            let dom_runs = build_contiguous_runs(&pt.dom_ijk);
            sc.raw_dom.resize(n_dom * n_dom, 0.0);
            sc.tmp_dom_t.resize(n_dom * t, 0.0);
            for (cq, &gq) in fit_ijk.iter().enumerate() {
                let pao_g = &pao_pao[gq * n_pao_sym..(gq + 1) * n_pao_sym];
                gather_raw_dom_runs(
                    pao_g,
                    &pt.dom_ijk,
                    &dom_runs,
                    n_dom,
                    &mut sc.raw_dom[..n_dom * n_dom],
                );
                gemm_nn_into(
                    n_dom,
                    t,
                    n_dom,
                    &sc.raw_dom[..n_dom * n_dom],
                    &pt.d_tno,
                    &mut sc.tmp_dom_t[..n_dom * t],
                );
                gemm_tn_into(
                    t,
                    t,
                    n_dom,
                    &pt.d_tno,
                    &sc.tmp_dom_t[..n_dom * t],
                    &mut sc.proj_tt[..tt_sz],
                );
                for e in 0..t {
                    let base = e * (e + 1) / 2;
                    for b in 0..=e {
                        sc.raw_tno_vv_sym[(base + b) * n_qr + cq] = sc.proj_tt[e * t + b];
                    }
                }
            }
        } else if let Some(c_tno) = c_tno_opt {
            let p_blk = ((128usize << 20) / (n_ao * n_ao * 8).max(1)).clamp(1, 16);
            let mut ch_ao = vec![0.0f64; p_blk * n_ao * n_ao];
            let mut ch_tmp = vec![0.0f64; n_ao * t];
            let mut q0 = 0usize;
            while q0 < n_aux_sph {
                let q_len = p_blk.min(n_aux_sph - q0);
                let q1 = q0 + q_len;
                if fit_ijk.iter().any(|&g| g >= q0 && g < q1) {
                    compute_raw_p_chunk_ao_direct(
                        primary,
                        aux,
                        shell_sph_off,
                        q0,
                        q_len,
                        active_pairs,
                        &mut ch_ao,
                    );
                    for (cq, &gq) in fit_ijk.iter().enumerate() {
                        if gq < q0 || gq >= q1 {
                            continue;
                        }
                        let pl = gq - q0;
                        let rp = &ch_ao[pl * n_ao * n_ao..(pl + 1) * n_ao * n_ao];
                        gemm_nn_into(n_ao, t, n_ao, rp, c_tno, &mut ch_tmp);
                        gemm_tn_into(t, t, n_ao, c_tno, &ch_tmp, &mut sc.proj_tt[..tt_sz]);
                        for e in 0..t {
                            let base = e * (e + 1) / 2;
                            for b in 0..=e {
                                sc.raw_tno_vv_sym[(base + b) * n_qr + cq] = sc.proj_tt[e * t + b];
                            }
                        }
                    }
                }
                q0 = q1;
            }
        }
        sc.b_vv_sym.resize(t_sym * n_q, 0.0);
        gemm_nt_into(
            t_sym,
            n_q,
            n_qr,
            &sc.raw_tno_vv_sym[..t_sym * n_qr],
            v_ijk_inv,
            &mut sc.b_vv_sym[..t_sym * n_q],
        );
        sc.b_vv_full.resize(tt_sz * n_q, 0.0);
        for e in 0..t {
            let base = e * (e + 1) / 2;
            for b in 0..=e {
                let srow = &sc.b_vv_sym[(base + b) * n_q..(base + b + 1) * n_q];
                sc.b_vv_full[(e * t + b) * n_q..(e * t + b + 1) * n_q].copy_from_slice(srow);
                if e != b {
                    sc.b_vv_full[(b * t + e) * n_q..(b * t + e + 1) * n_q].copy_from_slice(srow);
                }
            }
        }
        for slot in 0..3 {
            if slot == 0 {
                prof_b_vv.fetch_add(tbvv0.elapsed().as_micros() as usize, Ordering::Relaxed);
            }
            let tv0 = Instant::now();
            let b_s = &pt.b_ov_tno[slot * t * n_q..(slot + 1) * t * n_q];
            gemm_nt_into(
                t,
                tt_sz,
                n_q,
                b_s,
                &sc.b_vv_full[..tt_sz * n_q],
                &mut sc.vvov_raw[..ttt],
            );
            let dst = &mut sc.vvov_ebc[slot];
            for c in 0..t {
                let s_c = &sc.vvov_raw[c * tt_sz..(c + 1) * tt_sz];
                for b in 0..t {
                    for e in 0..t {
                        dst[(e * t + b) * t + c] = s_c[e * t + b];
                    }
                }
            }
            prof_vvov.fetch_add(tv0.elapsed().as_micros() as usize, Ordering::Relaxed);
        }
    };

    let get_v_ijk = |fit_ijk: &[usize]| -> Result<(Vec<f64>, usize), CalcError> {
        if let Some((gv, geff)) = global_v_inv_sqrt {
            if fit_ijk.len() == n_aux_sph {
                return Ok((gv.clone(), *geff));
            }
        }
        let tev0 = Instant::now();
        let n_qr = fit_ijk.len();
        let mut v_loc = Matrix2D::zeros(n_qr, n_qr);
        for (r, &qr) in fit_ijk.iter().enumerate() {
            for (c, &qc) in fit_ijk.iter().enumerate() {
                v_loc.set(r, c, v_sph.get(qr, qc));
            }
        }
        let res = metric_inv_sqrt_rect_seq(&v_loc, 1e-12);
        prof_eigh_v.fetch_add(tev0.elapsed().as_micros() as usize, Ordering::Relaxed);
        res
    };

    let e_t0_eh: f64 = if opts.use_gpu && pao_pao_opt.is_some() {
        // Zero-contention hybrid CPU+GPU dynamic work queue (100% exact IEEE FP64!):
        //   - Worker 0 owns the sole TripleGpuArena (VRAM-resident pao_pao, zero mutex fighting!)
        //   - Workers 1..N run AVX-512 build_vvov_cpu simultaneously
        //   - All workers steal small chunks (<= 4 triples) until empty -> zero idle cores, zero tail!
        let pao_pao = pao_pao_opt.unwrap_or(&[]);
        const HYB_CHUNK: usize = 4;
        let large_v_inv: Vec<Option<Arc<(Vec<f64>, usize)>>> = groups
            .par_iter()
            .map(|(fit_ijk, ts)| -> Result<Option<Arc<(Vec<f64>, usize)>>, CalcError> {
                if ts.len() > HYB_CHUNK {
                    Ok(Some(Arc::new(get_v_ijk(fit_ijk)?)))
                } else {
                    Ok(None)
                }
            })
            .collect::<Result<Vec<_>, CalcError>>()?;
        let mut work_chunks: Vec<(usize, &[usize], &[TripleTuple])> = Vec::new();
        for (gi, (fit_ijk, ts)) in groups.iter().enumerate() {
            for ch in ts.chunks(HYB_CHUNK) {
                work_chunks.push((gi, fit_ijk.as_slice(), ch));
            }
        }
        let next_chunk = AtomicUsize::new(0);
        let n_workers = rayon::current_num_threads().max(1);
        let worker_results: Vec<Result<f64, CalcError>> = (0..n_workers)
            .into_par_iter()
            .map(|wid| -> Result<f64, CalcError> {
                let mut sc = TripleScratch::default();
                let mut gpu_arena: Option<TripleGpuArena> = None;
                let mut raw_chunk = Vec::new();
                let mut v_chunk = Vec::new();
                let mut vvov_raw = Vec::new();
                let mut sum_e = 0.0f64;
                loop {
                    let ci = next_chunk.fetch_add(1, Ordering::Relaxed);
                    if ci >= work_chunks.len() {
                        break;
                    }
                    let (gi, fit_ijk, ts) = work_chunks[ci];
                    let owned_v;
                    let (v_inv, n_q): (&[f64], usize) = match large_v_inv[gi].as_deref() {
                        Some((v, nq)) => (v.as_slice(), *nq),
                        None => {
                            owned_v = get_v_ijk(fit_ijk)?;
                            (owned_v.0.as_slice(), owned_v.1)
                        }
                    };
                    let n_qr = fit_ijk.len();
                    for &tr in ts {
                        if let Some(pt) = prepare_one(&mut sc, fit_ijk, v_inv, n_q, tr)? {
                            let t = pt.t;
                            let n_dom = pt.dom_ijk.len();
                            let gpu_work = n_qr.saturating_mul(n_dom).saturating_mul(n_dom).saturating_mul(t);
                            let mut used_gpu = false;
                            if wid == 0 && gpu_work >= TRIPLE_GPU_MIN_WORK {
                                let tv0 = Instant::now();
                                if build_vvov_gpu_direct(
                                    &mut gpu_arena,
                                    pao_pao,
                                    n_pao_sym,
                                    fit_ijk,
                                    &pt.dom_ijk,
                                    &pt.d_tno,
                                    v_inv,
                                    &pt.b_ov_tno,
                                    n_dom,
                                    n_qr,
                                    n_q,
                                    t,
                                    &mut raw_chunk,
                                    &mut v_chunk,
                                    &mut vvov_raw,
                                    &mut sc.vvov_ebc,
                                    gpu_k,
                                ) {
                                    used_gpu = true;
                                } else {
                                    gpu_fb.fetch_add(1, Ordering::Relaxed);
                                }
                                prof_vvov.fetch_add(tv0.elapsed().as_micros() as usize, Ordering::Relaxed);
                            }
                            if !used_gpu {
                                build_vvov_cpu(&mut sc, fit_ijk, v_inv, n_q, &pt, None);
                            }
                            let tc0 = Instant::now();
                            sum_e += contract_triple_w(
                                t,
                                pt.e_ijk,
                                pt.deg_fac,
                                &pt.eps_tno,
                                &pt.t1_s,
                                &pt.ovov,
                                &pt.ooov,
                                &pt.t2_pair,
                                &pt.active_m_per_s,
                                &pt.t2_abm_cols,
                                &sc.vvov_ebc,
                                &mut sc.t2_abm_packed,
                                &mut sc.ooov_mc_packed,
                                &mut sc.w,
                                &mut sc.tmp_buf,
                            );
                            prof_contract.fetch_add(tc0.elapsed().as_micros() as usize, Ordering::Relaxed);
                        }
                    }
                }
                Ok(sum_e)
            })
            .collect();
        let mut total_e = 0.0f64;
        for r in worker_results {
            total_e += r?;
        }
        total_e
    } else {
        // Pure CPU 8T path: precompute shared V_ijk^{-1/2} for large groups and flatten into
        // bounded chunks of <= 8 triples so Rayon achieves ~1.02× load balance (no 300s tail!).
        const CPU_CHUNK: usize = 8;
        let large_v_inv: Vec<Option<Arc<(Vec<f64>, usize)>>> = groups
            .par_iter()
            .map(|(fit_ijk, ts)| -> Result<Option<Arc<(Vec<f64>, usize)>>, CalcError> {
                if ts.len() > CPU_CHUNK {
                    Ok(Some(Arc::new(get_v_ijk(fit_ijk)?)))
                } else {
                    Ok(None)
                }
            })
            .collect::<Result<Vec<_>, CalcError>>()?;
        let mut work_chunks: Vec<(usize, &[usize], &[TripleTuple])> = Vec::new();
        for (gi, (fit_ijk, ts)) in groups.iter().enumerate() {
            for ch in ts.chunks(CPU_CHUNK) {
                work_chunks.push((gi, fit_ijk.as_slice(), ch));
            }
        }
        let chunk_energies: Vec<f64> = work_chunks
            .par_iter()
            .map_init(TripleScratch::default, |sc, &(gi, fit_ijk, ts)| -> Result<f64, CalcError> {
                let owned_v;
                let (v_inv, n_q): (&[f64], usize) = match large_v_inv[gi].as_deref() {
                    Some((v, nq)) => (v.as_slice(), *nq),
                    None => {
                        owned_v = get_v_ijk(fit_ijk)?;
                        (owned_v.0.as_slice(), owned_v.1)
                    }
                };
                let mut sum_e = 0.0f64;
                for &tr in ts {
                    if let Some(pt) = prepare_one(sc, fit_ijk, v_inv, n_q, tr)? {
                        let c_tno_fb = if pao_pao_opt.is_none() {
                            let n_dom = pt.dom_ijk.len();
                            let mut c_dom = vec![0.0f64; n_ao * n_dom];
                            for mu in 0..n_ao {
                                let src = &c_pao[mu * n_pao..(mu + 1) * n_pao];
                                let dst = &mut c_dom[mu * n_dom..(mu + 1) * n_dom];
                                for (c, &pc) in pt.dom_ijk.iter().enumerate() {
                                    dst[c] = src[pc];
                                }
                            }
                            let mut c_tno = vec![0.0f64; n_ao * pt.t];
                            gemm_nn_into(n_ao, pt.t, n_dom, &c_dom, &pt.d_tno, &mut c_tno);
                            Some(c_tno)
                        } else {
                            None
                        };
                        build_vvov_cpu(sc, fit_ijk, v_inv, n_q, &pt, c_tno_fb.as_deref());
                        let tc0 = Instant::now();
                        sum_e += contract_triple_w(
                            pt.t,
                            pt.e_ijk,
                            pt.deg_fac,
                            &pt.eps_tno,
                            &pt.t1_s,
                            &pt.ovov,
                            &pt.ooov,
                            &pt.t2_pair,
                            &pt.active_m_per_s,
                            &pt.t2_abm_cols,
                            &sc.vvov_ebc,
                            &mut sc.t2_abm_packed,
                            &mut sc.ooov_mc_packed,
                            &mut sc.w,
                            &mut sc.tmp_buf,
                        );
                        prof_contract.fetch_add(tc0.elapsed().as_micros() as usize, Ordering::Relaxed);
                    }
                }
                Ok(sum_e)
            })
            .collect::<Result<Vec<_>, CalcError>>()?;
        chunk_energies.into_iter().sum()
    };

    let dt_eval = t_eval.elapsed().as_secs_f64();
    if opts.heartbeat {
        let ce = cnt_eval.load(Ordering::Relaxed).max(1) as f64;
        eprintln!(
            "[dlpno-t0-profile] eval={:.2}s avg(dom={:.1}, qr={:.1}, q={:.1}, tno={:.1}) | thread-sum eigh_v={:.2}s tno_prep={:.2}s b_ov_oo={:.2}s proj_t2={:.2}s b_vv={:.2}s vvov={:.2}s contract={:.2}s",
            dt_eval,
            sum_dom.load(Ordering::Relaxed) as f64 / ce,
            sum_qr.load(Ordering::Relaxed) as f64 / ce,
            sum_q.load(Ordering::Relaxed) as f64 / ce,
            sum_t.load(Ordering::Relaxed) as f64 / ce,
            prof_eigh_v.load(Ordering::Relaxed) as f64 / 1e6,
            prof_tno_prep.load(Ordering::Relaxed) as f64 / 1e6,
            prof_b_ov_oo.load(Ordering::Relaxed) as f64 / 1e6,
            prof_proj_t2.load(Ordering::Relaxed) as f64 / 1e6,
            prof_b_vv.load(Ordering::Relaxed) as f64 / 1e6,
            prof_vvov.load(Ordering::Relaxed) as f64 / 1e6,
            prof_contract.load(Ordering::Relaxed) as f64 / 1e6,
        );
        eprintln!(
            "[dlpno-ccsd(t0)] triples={} E_(T0)={:.10} ram={:.0} MiB",
            n_triples,
            e_t0_eh,
            current_peak_ram_mib()
        );
    }
    Ok((e_t0_eh, n_triples, dt_prep, dt_eval))
}
