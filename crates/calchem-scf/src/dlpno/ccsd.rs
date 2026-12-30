//! Closed-shell `T1`-dressed `DLPNO-CCSD` solver with persistent GPU workspaces
//! for `b_ab_pno` transformation, `U_vv`/`W_t1` accumulation, and batched pair-local PPL.

use super::domains::{
    build_b_m_pno_into, build_b_oo_col_into, build_contiguous_runs, eval_pair_ppl_cpu,
    get_pair_v_loc, get_s_pq_cow, oriented_t_into, oriented_tt_into, project_mat_scratch, sym_idx,
    transpose_into, AmpDiis, DlpnoPair, PplGpuArena,
};
use super::lmp2::build_ccsd_prep;
use super::DlpnoOptions;
use calchem_basis::BasisSet;
use calchem_int::density_fitting::{AuxiliaryBasisSet, DfJkEngine};
use calchem_model::CalcError;
use calchem_tensor::{gemm_nn_beta_into, gemm_nn_into, gemm_nt_into, gemm_tn_into, Matrix2D};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

const PPL_GPU_MIN_WORK: usize = 32_768;
const PPL_BATCH_MAX: usize = 64;
const PPL_BATCH_DEFAULT_BUDGET_BYTES: usize = 384usize << 20;
const PPL_BATCH_MIN_BUDGET_BYTES: usize = 16usize << 20;

/// Optional host RAM ceiling from `CALCHEM_MAX_MEMORY_BYTES` (shared across CalChem engines).
fn resolve_dlpno_host_mem_limit_bytes() -> Option<usize> {
    std::env::var("CALCHEM_MAX_MEMORY_BYTES")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
}

/// Computes the per-batch retained workspace ceiling for the fused CCSD/PPL pass.
///
/// Honors `CALCHEM_MAX_MEMORY_BYTES` when set (allocating up to 1/4 of the budget for
/// a single batch, clamped to `[16 MiB, 384 MiB]`), and otherwise caps GPU/CPU batches
/// conservatively at `384 MiB` so large `TightPNO` dimers never buffer 64 huge `b_rca`
/// tensors simultaneously in host RAM.
fn resolve_ppl_batch_budget_bytes(host_limit: Option<usize>, use_gpu: bool) -> usize {
    let default_cap = if use_gpu {
        // Leave extra headroom for CUDA runtime + pinned host staging buffers.
        192usize << 20
    } else {
        PPL_BATCH_DEFAULT_BUDGET_BYTES
    };
    match host_limit {
        Some(limit) => (limit / 4)
            .min(default_cap)
            .max(PPL_BATCH_MIN_BUDGET_BYTES.min(limit)),
        None => default_cap,
    }
}

/// Estimates the retained host bytes for one Strong pair inside `batch_res`
/// (`res` + `b_rca` + `t2_t` + `t1_aux`).
fn estimate_pair_batch_bytes(np: usize, nqr: usize) -> usize {
    let pp = np.saturating_mul(np);
    let b_rca_elems = nqr.saturating_mul(pp);
    let aux_elems = pp.saturating_add(np.saturating_mul(3));
    let total_elems = pp
        .saturating_mul(2)
        .saturating_add(b_rca_elems)
        .saturating_add(aux_elems);
    total_elems.saturating_mul(std::mem::size_of::<f64>())
}

/// Computes the dynamic end index `[sb0..sb1)` for the next fused CCSD/PPL batch.
///
/// Always includes at least 1 pair (`sb1 >= sb0 + 1`) and never exceeds `PPL_BATCH_MAX` (64).
fn next_ppl_batch_end(
    sb0: usize,
    strong_indices: &[usize],
    pairs: &[DlpnoPair],
    budget_bytes: usize,
) -> usize {
    let n = strong_indices.len();
    let max_end = sb0.saturating_add(PPL_BATCH_MAX).min(n);
    let mut sb1 = sb0;
    let mut acc_bytes = 0usize;
    while sb1 < max_end {
        let p = &pairs[strong_indices[sb1]];
        let pair_bytes = estimate_pair_batch_bytes(p.n_pno, p.n_q_eff);
        if sb1 > sb0 && acc_bytes.saturating_add(pair_bytes) > budget_bytes {
            break;
        }
        acc_bytes = acc_bytes.saturating_add(pair_bytes);
        sb1 += 1;
    }
    sb1.max((sb0 + 1).min(n))
}

pub(crate) struct CcsdOutput {
    pub(crate) t1: Vec<Vec<f64>>,
    pub(crate) t2: Vec<Vec<f64>>,
    pub(crate) raw_pao_pao: Option<Vec<f64>>,
    pub(crate) e_strong_ccsd_eh: f64,
    pub(crate) iterations: usize,
    pub(crate) converged: bool,
    pub(crate) dt_prep: f64,
    pub(crate) dt_iters: f64,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_ccsd(
    primary: &BasisSet,
    aux: &AuxiliaryBasisSet,
    can_reuse_df: Option<&DfJkEngine>,
    o: usize,
    v: usize,
    n_atoms: usize,
    n_ao: usize,
    n_pao: usize,
    n_aux_sph: usize,
    shell_sph_off: &[usize],
    active_pairs: &[(usize, usize)],
    aux_atom_sph: &[Vec<usize>],
    fit_i_atoms: &[Vec<usize>],
    c_pao: &[f64],
    f_lmo: &[f64],
    s_pao: &[f64],
    raw_occ_ao: &[f64],
    raw_occ_pao: &[f64],
    raw_occ_occ: &[f64],
    v_sph: &Matrix2D,
    pairs: &mut [DlpnoPair],
    pair_map: &HashMap<(usize, usize), usize>,
    strong_indices: &[usize],
    strong_adj: &[Vec<(usize, usize)>],
    s_cache: &HashMap<(usize, usize), Vec<f64>>,
    u_all: &[f64],
    pno_offs: &[usize],
    _total_pno: usize,
    t2_mp2: Vec<Vec<f64>>,
    e_lmp2_strong: f64,
    opts: &DlpnoOptions,
    gpu_k: &AtomicUsize,
    gpu_fb: &AtomicUsize,
) -> Result<CcsdOutput, CalcError> {
    let t_prep = Instant::now();
    let n_pairs_strong = strong_indices.len();

    let prep = build_ccsd_prep(
        primary,
        aux,
        can_reuse_df,
        o,
        n_atoms,
        n_ao,
        n_pao,
        n_aux_sph,
        shell_sph_off,
        active_pairs,
        aux_atom_sph,
        fit_i_atoms,
        c_pao,
        raw_occ_ao,
        raw_occ_occ,
        v_sph,
        pairs,
        strong_indices,
        opts,
        gpu_k,
        gpu_fb,
    )?;
    let comp_of = prep.comp_of;
    let n_comps = prep.n_comps;
    let comps = prep.comps;
    let raw_pao_pao = prep.raw_pao_pao;
    let k_norms = prep.k_norms;
    let b_ab_store = prep.b_ab_store;

    // Persistent GPU arena for Strong-pair PPL contractions
    let (max_b_elems, max_pp_elems) = strong_indices.iter().fold((0usize, 0usize), |(mb, mp), &idx| {
        let p = &pairs[idx];
        let pp = p.n_pno * p.n_pno;
        (mb.max(p.n_q_eff * pp), mp.max(pp))
    });
    let ppl_gpu_arena = if opts.use_gpu && max_b_elems > 0 {
        PplGpuArena::new(max_b_elems, max_pp_elems)
    } else {
        None
    };

    // Compute dynamic host-RAM batch budget and pre-flight minimum single-pair memory check.
    let host_mem_limit = resolve_dlpno_host_mem_limit_bytes();
    let ppl_batch_budget_bytes = resolve_ppl_batch_budget_bytes(host_mem_limit, opts.use_gpu);
    let max_pair_batch_bytes = strong_indices.iter().fold(0usize, |acc, &idx| {
        let p = &pairs[idx];
        acc.max(estimate_pair_batch_bytes(p.n_pno, p.n_q_eff))
    });
    // Per-pair active peak inside the fused pass holds roughly b_hat_acr + b_rca + scratch (~2.5x b_rca).
    let min_single_pair_working_bytes = max_pair_batch_bytes.saturating_mul(3);
    if let Some(limit) = host_mem_limit {
        if min_single_pair_working_bytes > limit {
            return Err(CalcError::ResourceLimit(format!(
                "DLPNO-CCSD requires at least {:.1} MiB host RAM for the largest Strong pair \
                 (even at ppl_batch=1), exceeding CALCHEM_MAX_MEMORY_BYTES ({:.1} MiB). \
                 Increase --max-mem / CALCHEM_MAX_MEMORY_BYTES, switch to NormalPNO, or run on CPU.",
                min_single_pair_working_bytes as f64 / (1024.0 * 1024.0),
                limit as f64 / (1024.0 * 1024.0),
            )));
        }
    }
    if opts.heartbeat {
        eprintln!(
            "[dlpno-ccsd] dynamic ppl_batch budget={:.1} MiB (max_pair={:.1} MiB, cap={}, gpu={}, b_ab_disk={})",
            ppl_batch_budget_bytes as f64 / (1024.0 * 1024.0),
            max_pair_batch_bytes as f64 / (1024.0 * 1024.0),
            PPL_BATCH_MAX,
            opts.use_gpu,
            b_ab_store.is_disk_backed(),
        );
    }

    let dt_prep = t_prep.elapsed().as_secs_f64();
    let t_iters = Instant::now();

    // 3. Closed-shell T1-dressed DLPNO-CCSD iterations
    let diag_idx: Vec<usize> = (0..o).map(|i| pair_map[&(i, i)]).collect();
    let mut t1: Vec<Vec<f64>> = (0..o).map(|i| vec![0.0f64; pairs[diag_idx[i]].n_pno]).collect();
    let mut t2: Vec<Vec<f64>> = pairs
        .iter()
        .map(|p| t2_mp2[pair_map[&(p.i, p.j)]].clone())
        .collect();

    let mut t1_offs = Vec::with_capacity(o);
    let mut cur_off = 0usize;
    for i in 0..o {
        t1_offs.push(cur_off);
        cur_off += t1[i].len();
    }
    let mut t2_offs = Vec::with_capacity(n_pairs_strong);
    for &idx in strong_indices {
        t2_offs.push(cur_off);
        cur_off += pairs[idx].n_pno * pairs[idx].n_pno;
    }
    let total_ccsd_elems = cur_off;

    let mut strong_pos: HashMap<usize, usize> = HashMap::with_capacity(n_pairs_strong);
    for (si, &p_idx) in strong_indices.iter().enumerate() {
        strong_pos.insert(p_idx, si);
    }

    let mut ccsd_diis = AmpDiis::new(opts.diis_max_vecs);
    let mut ccsd_iters = 0usize;
    let mut ccsd_converged = false;
    let mut e_strong_ccsd_eh = 0.0f64;
    let mut e_ccsd_prev = e_lmp2_strong;

    // Build contiguous Strong-only virtual PNO matrix u_strong (total_strong_pno, v)
    let mut strong_pno_offs = vec![usize::MAX; pairs.len()];
    let mut total_strong_pno = 0usize;
    for &p_idx in strong_indices {
        strong_pno_offs[p_idx] = total_strong_pno;
        total_strong_pno += pairs[p_idx].n_pno;
    }
    let mut u_strong = vec![0.0f64; total_strong_pno * v];
    for &p_idx in strong_indices {
        let np = pairs[p_idx].n_pno;
        let src_off = pno_offs[p_idx] * v;
        let dst_off = strong_pno_offs[p_idx] * v;
        u_strong[dst_off..dst_off + np * v].copy_from_slice(&u_all[src_off..src_off + np * v]);
    }

    let ringd_thresh = match opts.tier {
        super::PnoTier::Exact => 0.0,
        super::PnoTier::Tight => 1e-12,
        super::PnoTier::Normal | super::PnoTier::Loose => 1e-10,
    };
    let hhl_thresh = match opts.tier {
        super::PnoTier::Exact => 0.0,
        super::PnoTier::Tight => 1e-13,
        super::PnoTier::Normal | super::PnoTier::Loose => 1e-11,
    };

    // Fine-grained iter-2 profiler (microseconds summed across threads)
    let prof_s_all = AtomicUsize::new(0);
    let prof_bhat = AtomicUsize::new(0);
    let prof_hhl = AtomicUsize::new(0);
    let prof_fock = AtomicUsize::new(0);
    let prof_ringab = AtomicUsize::new(0);
    let prof_ringc = AtomicUsize::new(0);
    let prof_ringd = AtomicUsize::new(0);
    let slice_s_pq = |s_p_strong: &[f64], np: usize, q_idx: usize, out: &mut Vec<f64>| {
        let q_off = strong_pno_offs[q_idx];
        let nq = pairs[q_idx].n_pno;
        out.resize(np * nq, 0.0);
        for r in 0..np {
            let base = r * total_strong_pno + q_off;
            out[r * nq..(r + 1) * nq].copy_from_slice(&s_p_strong[base..base + nq]);
        }
    };

    for iter in 1..=opts.max_iter {
        ccsd_iters = iter;
        let t_iter_start = Instant::now();
        let do_prof = opts.heartbeat && iter == 2;

        // 3.1 C_T1 and t1_proj
        let mut c_t1 = vec![0.0f64; n_ao * o];
        for i in 0..o {
            let dp = &pairs[diag_idx[i]];
            let ti = &t1[i];
            for mu in 0..n_ao {
                let mut acc = 0.0f64;
                let row = &dp.c_pno[mu * dp.n_pno..(mu + 1) * dp.n_pno];
                for a in 0..dp.n_pno {
                    acc += row[a] * ti[a];
                }
                c_t1[mu * o + i] = acc;
            }
        }
        let t1_proj_strong: Vec<Vec<f64>> = strong_indices
            .par_iter()
            .map(|&p_idx| {
                let p = &pairs[p_idx];
                let mut proj = vec![0.0f64; o * p.n_pno];
                gemm_tn_into(o, p.n_pno, n_ao, &c_t1, &p.sc_pno, &mut proj);
                proj
            })
            .collect();

        // 3.2 Component-global T1-dressed occupied-ket 3c integrals
        let mut comp_m_tk: Vec<Vec<f64>> = Vec::with_capacity(n_comps);
        let mut comp_oo_ket: Vec<Vec<f64>> = Vec::with_capacity(n_comps);
        let mut comp_v_q_t1: Vec<Vec<f64>> = Vec::with_capacity(n_comps);
        for (c_id, comp) in comps.iter().enumerate() {
            let n_qc = comp.n_q_eff;
            let mut m_tk = vec![0.0f64; o * o * n_qc];
            let mut oo_ket = comp.b_oo.clone();
            let mut vq = vec![0.0f64; n_qc];
            let mut tmp = vec![0.0f64; n_qc * o];
            for m in 0..o {
                if comp_of[m] != c_id {
                    continue;
                }
                gemm_tn_into(n_qc, o, n_ao, &comp.b_occ_ao[m], &c_t1, &mut tmp);
                for k in 0..o {
                    if comp_of[k] != c_id {
                        continue;
                    }
                    let dst = &mut m_tk[(m * o + k) * n_qc..(m * o + k + 1) * n_qc];
                    let ok_dst = &mut oo_ket[(m * o + k) * n_qc..(m * o + k + 1) * n_qc];
                    for q in 0..n_qc {
                        let val = tmp[q * o + k];
                        dst[q] = val;
                        ok_dst[q] += val;
                    }
                    if m == k {
                        for q in 0..n_qc {
                            vq[q] += 2.0 * dst[q];
                        }
                    }
                }
            }
            comp_m_tk.push(m_tk);
            comp_oo_ket.push(oo_ket);
            comp_v_q_t1.push(vq);
        }

        // 3.3 Shared intermediate Z^{(i)} (n_ao, n_qc)
        let z_occ: Vec<Vec<f64>> = (0..o)
            .into_par_iter()
            .map_init(
                || (Vec::new(), Vec::new(), Vec::new()),
                |(tt_buf, tb, contrib), i| {
                    let c_id = comp_of[i];
                    let n_qc = comps[c_id].n_q_eff;
                    let mut z_i = vec![0.0f64; n_ao * n_qc];
                    contrib.resize(n_ao * n_qc, 0.0);
                    for &(n, q_idx) in &strong_adj[i] {
                        let q = &pairs[q_idx];
                        let nq = q.n_pno;
                        oriented_tt_into(pairs, q_idx, i, n, &t2, tt_buf);
                        let b_n = if i >= n { &q.b_comp_j_pno } else { &q.b_comp_i_pno };
                        tb.resize(nq * n_qc, 0.0);
                        gemm_nn_into(nq, n_qc, nq, &tt_buf[..nq * nq], b_n, &mut tb[..nq * n_qc]);
                        gemm_nn_into(
                            n_ao,
                            n_qc,
                            nq,
                            &q.c_pno,
                            &tb[..nq * n_qc],
                            &mut contrib[..n_ao * n_qc],
                        );
                        for idx in 0..n_ao * n_qc {
                            z_i[idx] += contrib[idx];
                        }
                    }
                    z_i
                },
            )
            .collect();

        let z_raw_occ: Vec<Vec<f64>> = (0..o)
            .into_par_iter()
            .map(|i| {
                let c_id = comp_of[i];
                let comp = &comps[c_id];
                let n_qc = comp.n_q_eff;
                let n_qr = comp.fit_sph.len();
                let mut z_rc = vec![0.0f64; n_ao * n_qr];
                gemm_nt_into(n_ao, n_qr, n_qc, &z_occ[i], &comp.v_sqrt, &mut z_rc);
                let mut z_sph = vec![0.0f64; n_ao * n_aux_sph];
                for mu in 0..n_ao {
                    let src = &z_rc[mu * n_qr..(mu + 1) * n_qr];
                    let dst = &mut z_sph[mu * n_aux_sph..(mu + 1) * n_aux_sph];
                    for (cq, &gq) in comp.fit_sph.iter().enumerate() {
                        dst[gq] = src[cq];
                    }
                }
                z_sph
            })
            .collect();

        // 3.4 Dressed Fock blocks: G_t1_oo, F_mi_tilde, F_ov_hat, U_vv
        let mut g_t1_oo = vec![0.0f64; o * o];
        let mut f_mi_tilde = vec![0.0f64; o * o];
        for i in 0..o {
            for m in 0..o {
                f_mi_tilde[m * o + i] = if m == i { 0.0 } else { f_lmo[m * o + i] };
            }
        }
        for (c_id, comp) in comps.iter().enumerate() {
            let n_qc = comp.n_q_eff;
            let vq = &comp_v_q_t1[c_id];
            let m_tk = &comp_m_tk[c_id];
            for m in 0..o {
                if comp_of[m] != c_id {
                    continue;
                }
                for i in 0..o {
                    if comp_of[i] != c_id {
                        continue;
                    }
                    let bmi = &comp.b_oo[(m * o + i) * n_qc..(m * o + i + 1) * n_qc];
                    let mut coul = 0.0f64;
                    for q in 0..n_qc {
                        coul += bmi[q] * vq[q];
                    }
                    let mut exch = 0.0f64;
                    for k in 0..o {
                        if comp_of[k] != c_id {
                            continue;
                        }
                        let bmk = &m_tk[(m * o + k) * n_qc..(m * o + k + 1) * n_qc];
                        let bki = &comp.b_oo[(k * o + i) * n_qc..(k * o + i + 1) * n_qc];
                        for q in 0..n_qc {
                            exch += bmk[q] * bki[q];
                        }
                    }
                    let g_mi = coul - exch;
                    g_t1_oo[m * o + i] = g_mi;
                    f_mi_tilde[m * o + i] += g_mi;
                    let bm_ao = &comp.b_occ_ao[m];
                    let zi = &z_occ[i];
                    let mut zterm = 0.0f64;
                    for idx in 0..n_ao * n_qc {
                        zterm += bm_ao[idx] * zi[idx];
                    }
                    f_mi_tilde[m * o + i] += zterm;
                }
            }
        }

        let comp_f_ov_ao: Vec<Vec<f64>> = comps
            .iter()
            .enumerate()
            .map(|(c_id, comp)| {
                let n_qc = comp.n_q_eff;
                let vq = &comp_v_q_t1[c_id];
                let m_tk = &comp_m_tk[c_id];
                let mut f_ao = vec![0.0f64; o * n_ao];
                let active_m: Vec<usize> = (0..o).filter(|&m| comp_of[m] == c_id).collect();
                let rows: Vec<(usize, Vec<f64>)> = active_m
                    .par_iter()
                    .map_init(
                        || vec![0.0f64; n_ao],
                        |ex, &m| {
                            let mut fm = vec![0.0f64; n_ao];
                            gemm_nn_into(n_ao, 1, n_qc, &comp.b_occ_ao[m], vq, &mut fm);
                            for &k in &active_m {
                                let bmk = &m_tk[(m * o + k) * n_qc..(m * o + k + 1) * n_qc];
                                gemm_nn_into(n_ao, 1, n_qc, &comp.b_occ_ao[k], bmk, ex);
                                for nu in 0..n_ao {
                                    fm[nu] -= ex[nu];
                                }
                            }
                            (m, fm)
                        },
                    )
                    .collect();
                for (m, fm) in rows {
                    f_ao[m * n_ao..(m + 1) * n_ao].copy_from_slice(&fm);
                }
                f_ao
            })
            .collect();

        let f_ov_hat_strong: Vec<Vec<f64>> = strong_indices
            .par_iter()
            .map(|&p_idx| {
                let p = &pairs[p_idx];
                let np = p.n_pno;
                let mut fov = vec![0.0f64; o * np];
                gemm_nn_into(o, np, n_ao, &comp_f_ov_ao[p.comp_id], &p.c_pno, &mut fov);
                fov
            })
            .collect();

        for i in 0..o {
            let si = strong_pos[&diag_idx[i]];
            let fov = &f_ov_hat_strong[si];
            let np = pairs[diag_idx[i]].n_pno;
            let ti = &t1[i];
            for m in 0..o {
                let mut acc = 0.0f64;
                for e in 0..np {
                    acc += fov[m * np + e] * ti[e];
                }
                f_mi_tilde[m * o + i] += acc;
            }
        }

        // U_vv[rho, nu] = -sum_m Z^{(m)} B_m^T (persistent VRAM accumulation on GPU!)
        let mut comp_u_vv = vec![vec![0.0f64; n_ao * n_ao]; n_comps];
        for (c_id, comp) in comps.iter().enumerate() {
            let n_qc = comp.n_q_eff;
            let mut uvv = vec![0.0f64; n_ao * n_ao];
            let active_m: Vec<usize> = (0..o).filter(|&m| comp_of[m] == c_id).collect();
            let mut did_gpu = false;
            if opts.use_gpu
                && calchem_cuda::is_cuda_available()
                && !active_m.is_empty()
                && n_ao.saturating_mul(n_ao).saturating_mul(n_qc) >= 4_000_000
            {
                let need_bytes = (2 * n_ao * n_qc + n_ao * n_ao).saturating_mul(8);
                if need_bytes <= calchem_cuda::resolve_gpu_memory_limit().saturating_sub(64usize << 20)
                {
                    if let (Some(d_z), Some(d_b), Some(d_u)) = (
                        calchem_cuda::linalg::GpuBuf::alloc_f64(n_ao * n_qc),
                        calchem_cuda::linalg::GpuBuf::alloc_f64(n_ao * n_qc),
                        calchem_cuda::linalg::GpuBuf::alloc_f64(n_ao * n_ao),
                    ) {
                        let mut ok = d_u.zero();
                        for &m in &active_m {
                            if !ok
                                || !d_z.upload_slice(0, &z_occ[m])
                                || !d_b.upload_slice(0, &comp.b_occ_ao[m])
                            {
                                ok = false;
                                break;
                            }
                            if !matches!(
                                calchem_cuda::linalg::cublas_dgemm_dev(
                                    n_ao, n_ao, n_qc, -1.0, &d_z, 0, false, &d_b, 0, true, 1.0,
                                    &d_u, 0,
                                ),
                                Ok(true)
                            ) {
                                ok = false;
                                break;
                            }
                            gpu_k.fetch_add(1, Ordering::Relaxed);
                        }
                        if ok && d_u.download_f64(&mut uvv) {
                            did_gpu = true;
                        } else {
                            gpu_fb.fetch_add(1, Ordering::Relaxed);
                        }
                    } else {
                        gpu_fb.fetch_add(1, Ordering::Relaxed);
                    }
                } else {
                    gpu_fb.fetch_add(1, Ordering::Relaxed);
                }
            }
            if !did_gpu {
                uvv.fill(0.0);
                let mut tmp = vec![0.0f64; n_ao * n_ao];
                for &m in &active_m {
                    gemm_nt_into(n_ao, n_ao, n_qc, &z_occ[m], &comp.b_occ_ao[m], &mut tmp);
                    for idx in 0..n_ao * n_ao {
                        uvv[idx] -= tmp[idx];
                    }
                }
            }
            comp_u_vv[c_id] = uvv;
        }

        // 3.5 Precompute comp_w_t1 (needed by t1_next after fused t2_next pass)
        let mut comp_w_t1 = vec![vec![0.0f64; n_ao * o]; n_comps];
        for (c_id, _comp) in comps.iter().enumerate() {
            let n_qc = comps[c_id].n_q_eff;
            let oo_ket = &comp_oo_ket[c_id];
            let mut wt = vec![0.0f64; n_ao * o];
            let mut contrib = vec![0.0f64; n_ao * o];
            for m in 0..o {
                if comp_of[m] != c_id {
                    continue;
                }
                let b_m_i = &oo_ket[m * o * n_qc..(m + 1) * o * n_qc];
                gemm_nt_into(n_ao, o, n_qc, &z_occ[m], b_m_i, &mut contrib);
                for idx in 0..n_ao * o {
                    wt[idx] -= contrib[idx];
                }
            }
            comp_w_t1[c_id] = wt;
        }
        let dt_pre_t2 = t_iter_start.elapsed().as_secs_f64();

        // 3.6 Fused F_ae/G_vv/r_ovvv/g_t1_ai + T2 residual in bounded batches!
        // Reuses each pair's b_m_cache across both T1 intermediates and T2 B_hat -> cuts
        // build_b_m_pno_into calls strictly in HALF (zero extra RAM, bit-exact math!).
        struct T1AuxPair {
            g_vv: Vec<f64>,
            r_ovvv_i: Vec<f64>,
            r_ovvv_j: Vec<f64>,
            g_t1_ai: Vec<f64>,
        }
        let mut t1_aux_strong: Vec<T1AuxPair> = (0..n_pairs_strong)
            .map(|_| T1AuxPair {
                g_vv: Vec::new(),
                r_ovvv_i: Vec::new(),
                r_ovvv_j: Vec::new(),
                g_t1_ai: Vec::new(),
            })
            .collect();
        let t_i1_t2 = Instant::now();
        let mut t2_next_strong: Vec<Vec<f64>> = vec![Vec::new(); n_pairs_strong];
        let mut sb0 = 0usize;
        let mut cpu_y_rda = Vec::new();
        let mut cpu_tmp_ppl = Vec::new();
        let mut dt_ppl_acc = 0.0f64;

        while sb0 < n_pairs_strong {
            let sb1 = next_ppl_batch_end(sb0, strong_indices, pairs, ppl_batch_budget_bytes);
            let batch_res: Vec<(Vec<f64>, Vec<f64>, Vec<f64>, T1AuxPair)> = (sb0..sb1)
                .into_par_iter()
                .map_init(
                    || {
                        (
                            Vec::new(),
                            Vec::new(),
                            Vec::new(),
                            Vec::new(),
                            Vec::new(),
                            Vec::new(),
                            Vec::new(),
                            Vec::new(),
                            Vec::new(),
                        )
                    },
                    |(raw_m, tmp_m, raw_col, b_oo_i, b_oo_j, s_p_all, scratch, s_buf, t_buf), si| {
                        let p_idx = strong_indices[si];
                        let p = &pairs[p_idx];
                        let i = p.i;
                        let j = p.j;
                        let np = p.n_pno;
                        let nqr = p.n_q_eff;
                        let pp = np * np;
                        let c_id = p.comp_id;
                        let comp = &comps[c_id];
                        let n_qc = comp.n_q_eff;
                        let t1p = &t1_proj_strong[si];
                        let tp = &t2[p_idx];

                        // Compute S^{p, strong} = U_p * U_strong^T ONCE per Strong pair (O(1) slices below!)
                        let ts0 = if do_prof { Some(Instant::now()) } else { None };
                        s_p_all.resize(np * total_strong_pno, 0.0);
                        let p_off = strong_pno_offs[p_idx];
                        gemm_nt_into(
                            np,
                            total_strong_pno,
                            v,
                            &u_strong[p_off * v..(p_off + np) * v],
                            &u_strong,
                            &mut s_p_all[..np * total_strong_pno],
                        );
                        if let Some(t0) = ts0 {
                            prof_s_all.fetch_add(t0.elapsed().as_micros() as usize, Ordering::Relaxed);
                        }

                        let tb0 = if do_prof { Some(Instant::now()) } else { None };
                        let v_loc_arc = get_pair_v_loc(p, v_sph).expect("valid local metric");
                        let v_loc_p = &v_loc_arc.0;
                        build_b_oo_col_into(
                            &p.fit_ij, v_loc_p, nqr, raw_occ_occ, o, n_aux_sph, i, raw_col, b_oo_i,
                        );
                        if i == j {
                            b_oo_j.resize(b_oo_i.len(), 0.0);
                            b_oo_j.copy_from_slice(b_oo_i);
                        } else {
                            build_b_oo_col_into(
                                &p.fit_ij, v_loc_p, nqr, raw_occ_occ, o, n_aux_sph, j, raw_col,
                                b_oo_j,
                            );
                        }

                        let fit_runs = build_contiguous_runs(&p.fit_ij);
                        let t1_screen = match opts.tier {
                            super::PnoTier::Exact => 0.0,
                            super::PnoTier::Tight => 1e-11,
                            super::PnoTier::Normal | super::PnoTier::Loose => 1e-9,
                        };
                        let mut b_m_cache: HashMap<usize, Vec<f64>> = HashMap::new();
                        let mut active_m_vec: Vec<usize> = Vec::new();
                        let mut v_loc = vec![0.0f64; nqr];
                        for m in 0..o {
                            if comp_of[m] != c_id {
                                continue;
                            }
                            let tm = &t1p[m * np..(m + 1) * np];
                            if tm.iter().fold(0.0f64, |acc, &x| acc.max(x.abs())) >= t1_screen {
                                let mut bm = vec![0.0f64; np * nqr];
                                build_b_m_pno_into(
                                    p, &fit_runs, m, v_loc_p, raw_occ_pao, n_pao, n_aux_sph, raw_m,
                                    tmp_m, &mut bm,
                                );
                                for c in 0..np {
                                    let tc = 2.0 * tm[c];
                                    if tc.abs() > 1e-15 {
                                        let brow = &bm[c * nqr..(c + 1) * nqr];
                                        for r in 0..nqr {
                                            v_loc[r] += tc * brow[r];
                                        }
                                    }
                                }
                                active_m_vec.push(m);
                                b_m_cache.insert(m, bm);
                            }
                        }

                        // Expand b_ab_pno ONCE into contiguous b_ab_full[a, f, r] (reused by g_vv, w_ar, r_ovvv, b_hat_acr!)
                        // Supports zero-copy in-memory slice OR stateless positioned read from BAbPnoStore.
                        let mut b_hat_acr = vec![0.0f64; pp * nqr];
                        let b_ab_disk_buf: Vec<f64>;
                        let b_ab_slice: &[f64] = if let Some((off_b, len_b)) = p.b_ab_disk_entry {
                            let mut tmp_ab = vec![0.0f64; len_b];
                            b_ab_store
                                .read_exact_f64(off_b, &mut tmp_ab)
                                .expect("valid streamed b_ab_pno read");
                            b_ab_disk_buf = tmp_ab;
                            &b_ab_disk_buf
                        } else {
                            &p.b_ab_pno
                        };
                        for a in 0..np {
                            for c in 0..np {
                                let src = &b_ab_slice[sym_idx(a, c) * nqr..(sym_idx(a, c) + 1) * nqr];
                                let dst = &mut b_hat_acr[(a * np + c) * nqr..(a * np + c + 1) * nqr];
                                dst.copy_from_slice(src);
                            }
                        }

                        // Build g_vv, g_t1_ai, r_ovvv_i, r_ovvv_j, f_ae via BLAS-3 (zero scalar sym_idx loops!)
                        let mut g_vv = vec![0.0f64; pp];
                        gemm_nn_into(pp, 1, nqr, &b_hat_acr, &v_loc, &mut g_vv);
                        let mut g_t1_ai = Vec::new();
                        if i == j {
                            g_t1_ai.resize(np, 0.0);
                            gemm_nn_into(np, 1, nqr, &p.b_i_pno, &v_loc, &mut g_t1_ai);
                        }
                        let mut w_ar = vec![0.0f64; np * nqr];
                        let mut ex_ab = vec![0.0f64; pp];
                        for &m in &active_m_vec {
                            let bm = &b_m_cache[&m];
                            let tm = &t1p[m * np..(m + 1) * np];
                            for a in 0..np {
                                gemm_nn_into(
                                    1,
                                    nqr,
                                    np,
                                    tm,
                                    &b_hat_acr[a * np * nqr..(a + 1) * np * nqr],
                                    &mut w_ar[a * nqr..(a + 1) * nqr],
                                );
                            }
                            if i == j {
                                let bik = &b_oo_i[m * nqr..(m + 1) * nqr];
                                let mut g_dec = vec![0.0f64; np];
                                gemm_nn_into(np, 1, nqr, &w_ar, bik, &mut g_dec);
                                for a in 0..np {
                                    g_t1_ai[a] -= g_dec[a];
                                }
                            }
                            gemm_nt_into(np, np, nqr, &w_ar, bm, &mut ex_ab);
                            for idx in 0..pp {
                                g_vv[idx] -= ex_ab[idx];
                            }
                        }
                        let compute_r_ovvv = |occ_a: usize, occ_b: usize| -> Vec<f64> {
                            let mut tt_ab = Vec::new();
                            oriented_tt_into(pairs, p_idx, occ_a, occ_b, &t2, &mut tt_ab);
                            let bm_q = if occ_a >= occ_b { &p.b_j_pno } else { &p.b_i_pno };
                            let mut x_fr = vec![0.0f64; np * nqr];
                            gemm_nn_into(np, nqr, np, &tt_ab[..pp], bm_q, &mut x_fr);
                            let mut r_q = vec![0.0f64; np];
                            gemm_nn_into(np, 1, np * nqr, &b_hat_acr, &x_fr, &mut r_q);
                            for &n in &active_m_vec {
                                let bn_q = &b_m_cache[&n];
                                let tn = &t1p[n * np..(n + 1) * np];
                                let mut dot = 0.0f64;
                                for idx in 0..np * nqr {
                                    dot += bn_q[idx] * x_fr[idx];
                                }
                                for c in 0..np {
                                    r_q[c] -= tn[c] * dot;
                                }
                            }
                            r_q
                        };
                        let r_ovvv_i = compute_r_ovvv(i, j);
                        let r_ovvv_j = if i == j {
                            r_ovvv_i.clone()
                        } else {
                            compute_r_ovvv(j, i)
                        };
                        let mut f_ae = g_vv.clone();
                        let fov = &f_ov_hat_strong[si];
                        for m in 0..o {
                            let tm = &t1p[m * np..(m + 1) * np];
                            let fr = &fov[m * np..(m + 1) * np];
                            for a in 0..np {
                                let ta = tm[a];
                                if ta.abs() < 1e-15 {
                                    continue;
                                }
                                for e in 0..np {
                                    f_ae[a * np + e] -= ta * fr[e];
                                }
                            }
                        }
                        let mut u_proj = vec![0.0f64; pp];
                        let mut tmp_uc = vec![0.0f64; n_ao * np];
                        gemm_nn_into(n_ao, np, n_ao, &comp_u_vv[c_id], &p.c_pno, &mut tmp_uc);
                        gemm_tn_into(np, np, n_ao, &p.sc_pno, &tmp_uc, &mut u_proj);
                        for idx in 0..pp {
                            f_ae[idx] += u_proj[idx];
                        }
                        let t1_aux = T1AuxPair {
                            g_vv,
                            r_ovvv_i,
                            r_ovvv_j,
                            g_t1_ai,
                        };

                        // Build B_hat_acr = B_ab_full - sum_m t1p[m, a] * B_m[c, r] via ONE BLAS-3 GEMM!
                        let n_am = active_m_vec.len();
                        if n_am > 0 {
                            let mut t_mat = vec![0.0f64; np * n_am];
                            let mut bm_stack = vec![0.0f64; n_am * np * nqr];
                            for (mi, &m) in active_m_vec.iter().enumerate() {
                                let tm = &t1p[m * np..(m + 1) * np];
                                for a in 0..np {
                                    t_mat[a * n_am + mi] = tm[a];
                                }
                                bm_stack[mi * np * nqr..(mi + 1) * np * nqr]
                                    .copy_from_slice(&b_m_cache[&m]);
                            }
                            gemm_nn_beta_into(
                                np,
                                np * nqr,
                                n_am,
                                -1.0,
                                &t_mat,
                                &bm_stack,
                                1.0,
                                &mut b_hat_acr,
                            );
                        }

                        let ti = &t1p[i * np..(i + 1) * np];
                        let tj = &t1p[j * np..(j + 1) * np];
                        let mut b_i_hat = p.b_i_pno.clone();
                        let mut b_j_hat = p.b_j_pno.clone();
                        for m in 0..o {
                            let bmi = &b_oo_i[m * nqr..(m + 1) * nqr];
                            let bmj = &b_oo_j[m * nqr..(m + 1) * nqr];
                            let tm = &t1p[m * np..(m + 1) * np];
                            for a in 0..np {
                                let ta = tm[a];
                                if ta.abs() < 1e-15 {
                                    continue;
                                }
                                let bi_r = &mut b_i_hat[a * nqr..(a + 1) * nqr];
                                let bj_r = &mut b_j_hat[a * nqr..(a + 1) * nqr];
                                for r in 0..nqr {
                                    bi_r[r] -= ta * bmi[r];
                                    bj_r[r] -= ta * bmj[r];
                                }
                            }
                        }
                        for a in 0..np {
                            let a_off = a * np * nqr;
                            let bi_r = &mut b_i_hat[a * nqr..(a + 1) * nqr];
                            let bj_r = &mut b_j_hat[a * nqr..(a + 1) * nqr];
                            for c in 0..np {
                                let tic = ti[c];
                                let tjc = tj[c];
                                if tic.abs() < 1e-15 && tjc.abs() < 1e-15 {
                                    continue;
                                }
                                let brow = &b_hat_acr[a_off + c * nqr..a_off + (c + 1) * nqr];
                                for r in 0..nqr {
                                    bi_r[r] += tic * brow[r];
                                    bj_r[r] += tjc * brow[r];
                                }
                            }
                        }

                        // 6a. Bare dressed K^(T1)
                        let mut res = vec![0.0f64; pp];
                        gemm_nt_into(np, np, nqr, &b_i_hat, &b_j_hat, &mut res);

                        // Pack B_rca[R, c, a] and T2_t[d, c] directly from B_hat_acr[a, c, R]
                        let mut b_rca = vec![0.0f64; nqr * pp];
                        for a in 0..np {
                            for c in 0..np {
                                let src = &b_hat_acr[(a * np + c) * nqr..(a * np + c + 1) * nqr];
                                let col = c * np + a;
                                for r in 0..nqr {
                                    b_rca[r * pp + col] = src[r];
                                }
                            }
                        }
                        let mut t2_t = vec![0.0f64; pp];
                        transpose_into(np, np, tp, &mut t2_t);
                        if let Some(t0) = tb0 {
                            prof_bhat.fetch_add(t0.elapsed().as_micros() as usize, Ordering::Relaxed);
                        }

                        // 6c. Dressed HHL (O(1) S^{p, q} slices!)
                        let th0 = if do_prof { Some(Instant::now()) } else { None };
                        let oo_ket = &comp_oo_ket[c_id];
                        let mut w_mn = vec![0.0f64; o * o];
                        for m in 0..o {
                            if comp_of[m] != c_id {
                                continue;
                            }
                            let bmi = &oo_ket[(m * o + i) * n_qc..(m * o + i + 1) * n_qc];
                            for n in 0..o {
                                if comp_of[n] != c_id {
                                    continue;
                                }
                                let bnj = &oo_ket[(n * o + j) * n_qc..(n * o + j + 1) * n_qc];
                                let mut val = 0.0f64;
                                for q in 0..n_qc {
                                    val += bmi[q] * bnj[q];
                                }
                                w_mn[m * o + n] = val;
                            }
                        }
                        let mut t_in_q = Vec::new();
                        let mut proj = vec![0.0f64; pp];
                        let mut s_qp_tr = Vec::new();
                        let tp_norm = tp.iter().map(|x| x * x).sum::<f64>().sqrt();
                        for &q_idx in strong_indices {
                            let q = &pairs[q_idx];
                            if q.comp_id != c_id {
                                continue;
                            }
                            let m = q.i;
                            let n = q.j;
                            let nq = q.n_pno;
                            if w_mn[m * o + n].abs() + tp_norm * k_norms[q_idx] < hhl_thresh
                                && (m == n
                                    || w_mn[n * o + m].abs() + tp_norm * k_norms[q_idx]
                                        < hhl_thresh)
                            {
                                continue;
                            }
                            slice_s_pq(&s_p_all[..np * total_strong_pno], np, q_idx, s_buf);
                            s_qp_tr.resize(nq * np, 0.0);
                            transpose_into(np, nq, &s_buf[..np * nq], &mut s_qp_tr[..nq * np]);
                            t_in_q.resize(nq * nq, 0.0);
                            project_mat_scratch(nq, np, &s_qp_tr[..nq * np], tp, scratch, &mut t_in_q[..nq * nq]);
                            let mut tr_mn = 0.0f64;
                            let mut tr_nm = 0.0f64;
                            for a in 0..nq {
                                for b in 0..nq {
                                    let kv = q.k_pno[a * nq + b];
                                    tr_mn += t_in_q[a * nq + b] * kv;
                                    tr_nm += t_in_q[b * nq + a] * kv;
                                }
                            }
                            let w1 = w_mn[m * o + n] + tr_mn;
                            let w2 = if m != n { w_mn[n * o + m] + tr_nm } else { 0.0 };
                            if w1.abs() < 1e-14 && w2.abs() < 1e-14 {
                                continue;
                            }
                            project_mat_scratch(np, nq, &s_buf[..np * nq], &t2[q_idx], scratch, &mut proj);
                            if m == n {
                                for idx in 0..pp {
                                    res[idx] += w1 * proj[idx];
                                }
                            } else {
                                for a in 0..np {
                                    for b in 0..np {
                                        res[a * np + b] += w1 * proj[a * np + b] + w2 * proj[b * np + a];
                                    }
                                }
                            }
                        }
                        if let Some(t0) = th0 {
                            prof_hhl.fetch_add(t0.elapsed().as_micros() as usize, Ordering::Relaxed);
                        }

                        // 6d. Dressed external Fock (reuses fused f_ae!)
                        let tf0 = if do_prof { Some(Instant::now()) } else { None };
                        let mut tmp1 = vec![0.0f64; pp];
                        let mut tmp2 = vec![0.0f64; pp];
                        gemm_nt_into(np, np, np, tp, &f_ae, &mut tmp1);
                        gemm_nn_into(np, np, np, &f_ae, tp, &mut tmp2);
                        for idx in 0..pp {
                            res[idx] += tmp1[idx] + tmp2[idx];
                        }
                        for &(m, q_idx) in &strong_adj[j] {
                            let f_mi = f_mi_tilde[m * o + i];
                            if f_mi.abs() < 1e-14 {
                                continue;
                            }
                            let q = &pairs[q_idx];
                            slice_s_pq(&s_p_all[..np * total_strong_pno], np, q_idx, s_buf);
                            oriented_t_into(pairs, q_idx, m, j, &t2, t_buf);
                            project_mat_scratch(np, q.n_pno, &s_buf[..np * q.n_pno], &t_buf[..q.n_pno * q.n_pno], scratch, &mut tmp1);
                            for idx in 0..pp {
                                res[idx] -= f_mi * tmp1[idx];
                            }
                        }
                        for &(m, q_idx) in &strong_adj[i] {
                            let f_mj = f_mi_tilde[m * o + j];
                            if f_mj.abs() < 1e-14 {
                                continue;
                            }
                            let q = &pairs[q_idx];
                            slice_s_pq(&s_p_all[..np * total_strong_pno], np, q_idx, s_buf);
                            oriented_t_into(pairs, q_idx, i, m, &t2, t_buf);
                            project_mat_scratch(np, q.n_pno, &s_buf[..np * q.n_pno], &t_buf[..q.n_pno * q.n_pno], scratch, &mut tmp1);
                            for idx in 0..pp {
                                res[idx] -= f_mj * tmp1[idx];
                            }
                        }
                        if let Some(t0) = tf0 {
                            prof_fock.fetch_add(t0.elapsed().as_micros() as usize, Ordering::Relaxed);
                        }

                        // 6e. Ring A+B
                        let trab0 = if do_prof { Some(Instant::now()) } else { None };
                        let n_qr_p = p.fit_ij.len();
                        let mut z_ip_loc = vec![0.0f64; np * nqr];
                        let mut z_jp_loc = vec![0.0f64; np * nqr];
                        let mut z_ao_loc = vec![0.0f64; n_ao * n_qr_p];
                        let mut tmp_p = vec![0.0f64; np * n_qr_p];
                        let mut project_z_local = |occ_idx: usize, dst: &mut [f64]| {
                            let z_sph = &z_raw_occ[occ_idx];
                            for mu in 0..n_ao {
                                let srow = &z_sph[mu * n_aux_sph..(mu + 1) * n_aux_sph];
                                let drow = &mut z_ao_loc[mu * n_qr_p..(mu + 1) * n_qr_p];
                                for (cq, &gq) in p.fit_ij.iter().enumerate() {
                                    drow[cq] = srow[gq];
                                }
                            }
                            gemm_tn_into(np, n_qr_p, n_ao, &p.sc_pno, &z_ao_loc, &mut tmp_p);
                            gemm_nt_into(np, nqr, n_qr_p, &tmp_p, v_loc_p, dst);
                        };
                        project_z_local(i, &mut z_ip_loc);
                        if i == j {
                            z_jp_loc.copy_from_slice(&z_ip_loc);
                        } else {
                            project_z_local(j, &mut z_jp_loc);
                        }
                        let mut tmp3 = vec![0.0f64; pp];
                        gemm_nt_into(np, np, nqr, &z_ip_loc, &b_j_hat, &mut tmp1);
                        gemm_nt_into(np, np, nqr, &b_i_hat, &z_jp_loc, &mut tmp2);
                        gemm_nt_into(np, np, nqr, &z_ip_loc, &z_jp_loc, &mut tmp3);
                        for idx in 0..pp {
                            res[idx] += tmp1[idx] + tmp2[idx] + tmp3[idx];
                        }

                        if let Some(t0) = trab0 {
                            prof_ringab.fetch_add(t0.elapsed().as_micros() as usize, Ordering::Relaxed);
                        }
                        // Ring C (batched BLAS-3 J_pm = B_hat_acr * B_m_hat^T + O(1) S^{p,q} slice!)
                        let trc0 = if do_prof { Some(Instant::now()) } else { None };
                        let tj_active = tj.iter().fold(0.0f64, |acc, &x| acc.max(x.abs())) >= 1e-13;
                        let ti_active = ti.iter().fold(0.0f64, |acc, &x| acc.max(x.abs())) >= 1e-13;
                        let mut j_pm = vec![0.0f64; pp];
                        let n_adj_i = strong_adj[i].len();
                        if n_adj_i > 0 {
                            let mut bm_stack = vec![0.0f64; n_adj_i * nqr];
                            for (mi, &(m, _)) in strong_adj[i].iter().enumerate() {
                                let dst = &mut bm_stack[mi * nqr..(mi + 1) * nqr];
                                dst.copy_from_slice(&b_oo_j[m * nqr..(m + 1) * nqr]);
                                if tj_active {
                                    let bm_m = b_m_cache.entry(m).or_insert_with(|| {
                                        let mut bm = vec![0.0f64; np * nqr];
                                        build_b_m_pno_into(
                                            p, &fit_runs, m, v_loc_p, raw_occ_pao, n_pao, n_aux_sph, raw_m, tmp_m,
                                            &mut bm,
                                        );
                                        bm
                                    });
                                    for c in 0..np {
                                        let tc = tj[c];
                                        if tc.abs() < 1e-15 {
                                            continue;
                                        }
                                        let brow = &bm_m[c * nqr..(c + 1) * nqr];
                                        for r in 0..nqr {
                                            dst[r] += tc * brow[r];
                                        }
                                    }
                                }
                            }
                            let mut j_stack = vec![0.0f64; pp * n_adj_i];
                            gemm_nt_into(pp, n_adj_i, nqr, &b_hat_acr, &bm_stack, &mut j_stack);
                            for (mi, &(m, q_idx)) in strong_adj[i].iter().enumerate() {
                                let q = &pairs[q_idx];
                                for idx in 0..pp {
                                    j_pm[idx] = j_stack[idx * n_adj_i + mi];
                                }
                                slice_s_pq(&s_p_all[..np * total_strong_pno], np, q_idx, s_buf);
                                oriented_t_into(pairs, q_idx, i, m, &t2, t_buf);
                                project_mat_scratch(np, q.n_pno, &s_buf[..np * q.n_pno], &t_buf[..q.n_pno * q.n_pno], scratch, &mut proj);
                                gemm_nt_into(np, np, np, &proj, &j_pm, &mut tmp1);
                                gemm_nn_into(np, np, np, &j_pm, &proj, &mut tmp2);
                                for idx in 0..pp {
                                    res[idx] -= tmp1[idx] + tmp2[idx];
                                }
                            }
                        }
                        let n_adj_j = strong_adj[j].len();
                        if n_adj_j > 0 {
                            let mut bm_stack = vec![0.0f64; n_adj_j * nqr];
                            for (mi, &(m, _)) in strong_adj[j].iter().enumerate() {
                                let dst = &mut bm_stack[mi * nqr..(mi + 1) * nqr];
                                dst.copy_from_slice(&b_oo_i[m * nqr..(m + 1) * nqr]);
                                if ti_active {
                                    let bm_m = b_m_cache.entry(m).or_insert_with(|| {
                                        let mut bm = vec![0.0f64; np * nqr];
                                        build_b_m_pno_into(
                                            p, &fit_runs, m, v_loc_p, raw_occ_pao, n_pao, n_aux_sph, raw_m, tmp_m,
                                            &mut bm,
                                        );
                                        bm
                                    });
                                    for c in 0..np {
                                        let tc = ti[c];
                                        if tc.abs() < 1e-15 {
                                            continue;
                                        }
                                        let brow = &bm_m[c * nqr..(c + 1) * nqr];
                                        for r in 0..nqr {
                                            dst[r] += tc * brow[r];
                                        }
                                    }
                                }
                            }
                            let mut j_stack = vec![0.0f64; pp * n_adj_j];
                            gemm_nt_into(pp, n_adj_j, nqr, &b_hat_acr, &bm_stack, &mut j_stack);
                            for (mi, &(m, q_idx)) in strong_adj[j].iter().enumerate() {
                                let q = &pairs[q_idx];
                                for idx in 0..pp {
                                    j_pm[idx] = j_stack[idx * n_adj_j + mi];
                                }
                                slice_s_pq(&s_p_all[..np * total_strong_pno], np, q_idx, s_buf);
                                oriented_t_into(pairs, q_idx, m, j, &t2, t_buf);
                                project_mat_scratch(np, q.n_pno, &s_buf[..np * q.n_pno], &t_buf[..q.n_pno * q.n_pno], scratch, &mut proj);
                                gemm_nn_into(np, np, np, &j_pm, &proj, &mut tmp1);
                                gemm_nt_into(np, np, np, &proj, &j_pm, &mut tmp2);
                                for idx in 0..pp {
                                    res[idx] -= tmp1[idx] + tmp2[idx];
                                }
                            }
                        }

                        if let Some(t0) = trc0 {
                            prof_ringc.fetch_add(t0.elapsed().as_micros() as usize, Ordering::Relaxed);
                        }
                        // Ring D (precomputed tnj_p + k_norms screening + O(1) S^{p,q} slices!)
                        let trd0 = if do_prof { Some(Instant::now()) } else { None };
                        let mut eval_ring_d = |occ1: usize, occ2: usize| -> Vec<f64> {
                            let mut d_acc = vec![0.0f64; pp];
                            let mut lt1 = vec![0.0f64; pp];
                            let mut lt2 = vec![0.0f64; pp];
                            let mut k_mn_or = Vec::new();
                            let mut k_p_mat = vec![0.0f64; pp];

                            let adj2 = &strong_adj[occ2];
                            let tnj_list: Vec<(usize, f64, Vec<f64>)> = adj2
                                .iter()
                                .map(|&(n, nj_idx)| {
                                    let nj_q = &pairs[nj_idx];
                                    slice_s_pq(&s_p_all[..np * total_strong_pno], np, nj_idx, s_buf);
                                    oriented_t_into(pairs, nj_idx, n, occ2, &t2, t_buf);
                                    let mut tnj_p = vec![0.0f64; pp];
                                    project_mat_scratch(
                                        np,
                                        nj_q.n_pno,
                                        &s_buf[..np * nj_q.n_pno],
                                        &t_buf[..nj_q.n_pno * nj_q.n_pno],
                                        scratch,
                                        &mut tnj_p,
                                    );
                                    let tn_norm = tnj_p.iter().map(|x| x * x).sum::<f64>().sqrt();
                                    (n, tn_norm, tnj_p)
                                })
                                .collect();

                            let mut tim_p = vec![0.0f64; pp];
                            let mut ttim_p = vec![0.0f64; pp];
                            for &(m, im_idx) in &strong_adj[occ1] {
                                let im_q = &pairs[im_idx];
                                slice_s_pq(&s_p_all[..np * total_strong_pno], np, im_idx, s_buf);
                                oriented_t_into(pairs, im_idx, occ1, m, &t2, t_buf);
                                project_mat_scratch(
                                    np,
                                    im_q.n_pno,
                                    &s_buf[..np * im_q.n_pno],
                                    &t_buf[..im_q.n_pno * im_q.n_pno],
                                    scratch,
                                    &mut tim_p,
                                );
                                oriented_tt_into(pairs, im_idx, occ1, m, &t2, t_buf);
                                project_mat_scratch(
                                    np,
                                    im_q.n_pno,
                                    &s_buf[..np * im_q.n_pno],
                                    &t_buf[..im_q.n_pno * im_q.n_pno],
                                    scratch,
                                    &mut ttim_p,
                                );
                                let im_norm = tim_p
                                    .iter()
                                    .chain(ttim_p.iter())
                                    .map(|x| x * x)
                                    .sum::<f64>()
                                    .sqrt();
                                if im_norm < ringd_thresh {
                                    continue;
                                }
                                for &(n, tn_norm, ref tnj_p) in &tnj_list {
                                    let Some(&mn_idx) = pair_map.get(&super::domains::pair_key(m, n)) else {
                                        continue;
                                    };
                                    if im_norm * tn_norm * k_norms[mn_idx] < ringd_thresh {
                                        continue;
                                    }
                                    let mn_q = &pairs[mn_idx];
                                    let nmn = mn_q.n_pno;
                                    k_mn_or.resize(nmn * nmn, 0.0);
                                    if m >= n {
                                        k_mn_or[..nmn * nmn].copy_from_slice(&mn_q.k_pno);
                                    } else {
                                        transpose_into(nmn, nmn, &mn_q.k_pno, &mut k_mn_or[..nmn * nmn]);
                                    }
                                    if strong_pno_offs[mn_idx] != usize::MAX {
                                        slice_s_pq(&s_p_all[..np * total_strong_pno], np, mn_idx, s_buf);
                                    } else {
                                        s_buf.resize(np * nmn, 0.0);
                                        let m_off = pno_offs[mn_idx];
                                        gemm_nt_into(
                                            np,
                                            nmn,
                                            v,
                                            &u_all[p_off * v..(p_off + np) * v],
                                            &u_all[m_off * v..(m_off + nmn) * v],
                                            &mut s_buf[..np * nmn],
                                        );
                                    }
                                    project_mat_scratch(
                                        np,
                                        nmn,
                                        &s_buf[..np * nmn],
                                        &k_mn_or[..nmn * nmn],
                                        scratch,
                                        &mut k_p_mat,
                                    );
                                    // Term D1: -0.5 * Tt^{im} * (K^{mn})^T * T^{nj}
                                    gemm_nt_into(np, np, np, &ttim_p, &k_p_mat, &mut lt1);
                                    gemm_nn_into(np, np, np, &lt1, tnj_p, &mut lt2);
                                    for idx in 0..pp {
                                        d_acc[idx] -= 0.5 * lt2[idx];
                                    }
                                    // Term D2: +0.5 * T^{im} * (K^{mn})^T * (T^{nj})^T
                                    gemm_nt_into(np, np, np, &tim_p, &k_p_mat, &mut lt1);
                                    gemm_nt_into(np, np, np, &lt1, tnj_p, &mut lt2);
                                    for idx in 0..pp {
                                        d_acc[idx] += 0.5 * lt2[idx];
                                    }
                                    // Term D3: +0.5 * T^{nj} * K^{mn} * T^{im}
                                    gemm_nn_into(np, np, np, tnj_p, &k_p_mat, &mut lt1);
                                    gemm_nn_into(np, np, np, &lt1, &tim_p, &mut lt2);
                                    for idx in 0..pp {
                                        d_acc[idx] += 0.5 * lt2[idx];
                                    }
                                }
                            }
                            d_acc
                        };
                        let d12 = eval_ring_d(i, j);
                        if i == j {
                            for a in 0..np {
                                for b in 0..np {
                                    res[a * np + b] += d12[a * np + b] + d12[b * np + a];
                                }
                            }
                        } else {
                            let d21 = eval_ring_d(j, i);
                            for a in 0..np {
                                for b in 0..np {
                                    res[a * np + b] += d12[a * np + b] + d21[b * np + a];
                                }
                            }
                        }
                        if let Some(t0) = trd0 {
                            prof_ringd.fetch_add(t0.elapsed().as_micros() as usize, Ordering::Relaxed);
                        }
                        (res, b_rca, t2_t, t1_aux)
                    },
                )
                .collect();

            // Execute PPL batch: persistent GPU arena sequentially, OR Rayon-parallel CPU 8T!
            let tppl0 = if do_prof { Some(Instant::now()) } else { None };
            if ppl_gpu_arena.is_some() {
                let mut ppl_host = Vec::new();
                for (bi, (mut res, b_rca, t2_t, t1_aux)) in batch_res.into_iter().enumerate() {
                    let si = sb0 + bi;
                    t1_aux_strong[si] = t1_aux;
                    let p_idx = strong_indices[si];
                    let p = &pairs[p_idx];
                    let np = p.n_pno;
                    let nqr = p.n_q_eff;
                    let pp = np * np;
                    let work = nqr.saturating_mul(pp).saturating_mul(np);

                    let mut did_gpu = false;
                    if work >= PPL_GPU_MIN_WORK {
                        if let Some(ref arena) = ppl_gpu_arena {
                            ppl_host.resize(pp, 0.0);
                            if arena.run_pair(np, nqr, &b_rca, &t2_t, &mut ppl_host[..pp]) {
                                gpu_k.fetch_add(2, Ordering::Relaxed);
                                for idx in 0..pp {
                                    res[idx] += ppl_host[idx];
                                }
                                did_gpu = true;
                            } else {
                                gpu_fb.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }
                    if !did_gpu {
                        eval_pair_ppl_cpu(np, nqr, &b_rca, &t2_t, &mut cpu_y_rda, &mut cpu_tmp_ppl, &mut res);
                    }

                    let f_ij = f_lmo[p.i * o + p.i] + f_lmo[p.j * o + p.j];
                    let mut t_new = vec![0.0f64; pp];
                    for a in 0..np {
                        let da = f_ij - p.eps_pno[a];
                        for b in 0..np {
                            t_new[a * np + b] = res[a * np + b] / (da - p.eps_pno[b]);
                        }
                    }
                    if p.i == p.j {
                        for a in 0..np {
                            for b in (a + 1)..np {
                                let val = 0.5 * (t_new[a * np + b] + t_new[b * np + a]);
                                t_new[a * np + b] = val;
                                t_new[b * np + a] = val;
                            }
                        }
                    }
                    t2_next_strong[si] = t_new;
                }
            } else {
                let batch_t_new: Vec<(Vec<f64>, T1AuxPair)> = batch_res
                    .into_par_iter()
                    .enumerate()
                    .map_init(
                        || (Vec::new(), Vec::new()),
                        |(y_rda, tmp_ppl), (bi, (mut res, b_rca, t2_t, t1_aux))| {
                            let si = sb0 + bi;
                            let p_idx = strong_indices[si];
                            let p = &pairs[p_idx];
                            let np = p.n_pno;
                            let nqr = p.n_q_eff;
                            let pp = np * np;
                            let work = nqr.saturating_mul(pp).saturating_mul(np);
                            if opts.use_gpu && work >= PPL_GPU_MIN_WORK {
                                gpu_fb.fetch_add(1, Ordering::Relaxed);
                            }
                            eval_pair_ppl_cpu(np, nqr, &b_rca, &t2_t, y_rda, tmp_ppl, &mut res);
                            let f_ij = f_lmo[p.i * o + p.i] + f_lmo[p.j * o + p.j];
                            let mut t_new = vec![0.0f64; pp];
                            for a in 0..np {
                                let da = f_ij - p.eps_pno[a];
                                for b in 0..np {
                                    t_new[a * np + b] = res[a * np + b] / (da - p.eps_pno[b]);
                                }
                            }
                            if p.i == p.j {
                                for a in 0..np {
                                    for b in (a + 1)..np {
                                        let val = 0.5 * (t_new[a * np + b] + t_new[b * np + a]);
                                        t_new[a * np + b] = val;
                                        t_new[b * np + a] = val;
                                    }
                                }
                            }
                            (t_new, t1_aux)
                        },
                    )
                    .collect();
                for (bi, (t_new, t1_aux)) in batch_t_new.into_iter().enumerate() {
                    t2_next_strong[sb0 + bi] = t_new;
                    t1_aux_strong[sb0 + bi] = t1_aux;
                }
            }
            if let Some(t0) = tppl0 {
                dt_ppl_acc += t0.elapsed().as_secs_f64();
            }
            sb0 = sb1;
        }

        // 3.7 T1 residual in diagonal pair (i, i) PNO space (reuses t1_aux_strong from fused pass!)
        let t1_next: Vec<Vec<f64>> = (0..o)
            .into_par_iter()
            .map_init(
                || (Vec::new(), Vec::new()),
                |(s_sub, scratch), i| {
                    let p_idx = diag_idx[i];
                    let si = strong_pos[&p_idx];
                    let p = &pairs[p_idx];
                    let np = p.n_pno;
                    let t1p = &t1_proj_strong[si];
                    let fov_ii = &f_ov_hat_strong[si];
                    let gvv_ii = &t1_aux_strong[si].g_vv;
                    let g_t1_ai = &t1_aux_strong[si].g_t1_ai;
                    let ti = &t1[i];
                    let mut rhs = vec![0.0f64; np];

                    for a in 0..np {
                        rhs[a] += g_t1_ai[a];
                        for e in 0..np {
                            rhs[a] += gvv_ii[a * np + e] * ti[e];
                        }
                        for m in 0..o {
                            let f_mi = (if m == i { 0.0 } else { f_lmo[m * o + i] })
                                + g_t1_oo[m * o + i];
                            let mut f_ov_t = 0.0f64;
                            for e in 0..np {
                                f_ov_t += fov_ii[m * np + e] * ti[e];
                            }
                            rhs[a] -= t1p[m * np + a] * (f_mi + f_ov_t);
                        }
                    }

                    for &(m, q_idx) in &strong_adj[i] {
                        let q = &pairs[q_idx];
                        let nq = q.n_pno;
                        let q_si = strong_pos[&q_idx];
                        let s_iq = get_s_pq_cow(
                            pairs, s_cache, s_pao, n_pao, p_idx, q_idx, s_sub, scratch,
                        );
                        let mut tt_im = Vec::new();
                        oriented_tt_into(pairs, q_idx, i, m, &t2, &mut tt_im);
                        let fov_q = &f_ov_hat_strong[q_si][m * nq..(m + 1) * nq];
                        let mut tf = vec![0.0f64; nq];
                        gemm_nn_into(nq, 1, nq, &tt_im[..nq * nq], fov_q, &mut tf);
                        let mut stf = vec![0.0f64; np];
                        gemm_nn_into(np, 1, nq, s_iq.as_ref(), &tf, &mut stf);
                        for a in 0..np {
                            rhs[a] += stf[a];
                        }

                        let r_q = if i == q.i {
                            &t1_aux_strong[q_si].r_ovvv_i
                        } else {
                            &t1_aux_strong[q_si].r_ovvv_j
                        };
                        let mut s_rq = vec![0.0f64; np];
                        gemm_nn_into(np, 1, nq, s_iq.as_ref(), r_q, &mut s_rq);
                        for a in 0..np {
                            rhs[a] += s_rq[a];
                        }
                    }

                    let wt_i: Vec<f64> =
                        (0..n_ao).map(|mu| comp_w_t1[p.comp_id][mu * o + i]).collect();
                    let mut t4 = vec![0.0f64; np];
                    gemm_tn_into(np, 1, n_ao, &p.sc_pno, &wt_i, &mut t4);
                    for a in 0..np {
                        rhs[a] += t4[a];
                    }

                    let f_ii = f_lmo[i * o + i];
                    let mut t_new = vec![0.0f64; np];
                    for a in 0..np {
                        t_new[a] = rhs[a] / (f_ii - p.eps_pno[a]);
                    }
                    t_new
                },
            )
            .collect();
        if do_prof {
            eprintln!(
                "[dlpno-ccsd-profile] iter2 pre_t2={:.2}s t2_wall={:.2}s ppl_wall={:.2}s | thread-sum s_strong={:.2}s bhat={:.2}s hhl={:.2}s fock={:.2}s ringAB={:.2}s ringC={:.2}s ringD={:.2}s",
                dt_pre_t2,
                t_i1_t2.elapsed().as_secs_f64(),
                dt_ppl_acc,
                prof_s_all.load(Ordering::Relaxed) as f64 / 1e6,
                prof_bhat.load(Ordering::Relaxed) as f64 / 1e6,
                prof_hhl.load(Ordering::Relaxed) as f64 / 1e6,
                prof_fock.load(Ordering::Relaxed) as f64 / 1e6,
                prof_ringab.load(Ordering::Relaxed) as f64 / 1e6,
                prof_ringc.load(Ordering::Relaxed) as f64 / 1e6,
                prof_ringd.load(Ordering::Relaxed) as f64 / 1e6,
            );
        }

        // Residual, energy, and DIIS
        let mut max_res = 0.0f64;
        let mut pack_amp = Vec::with_capacity(total_ccsd_elems);
        let mut pack_err = Vec::with_capacity(total_ccsd_elems);
        for i in 0..o {
            for (&nv, &ov) in t1_next[i].iter().zip(&t1[i]) {
                let d = nv - ov;
                if d.abs() > max_res {
                    max_res = d.abs();
                }
                pack_amp.push(nv);
                pack_err.push(d);
            }
        }
        for (si, &p_idx) in strong_indices.iter().enumerate() {
            for (&nv, &ov) in t2_next_strong[si].iter().zip(&t2[p_idx]) {
                let d = nv - ov;
                if d.abs() > max_res {
                    max_res = d.abs();
                }
                pack_amp.push(nv);
                pack_err.push(d);
            }
        }

        let mut e_cur = 0.0f64;
        for (si, &p_idx) in strong_indices.iter().enumerate() {
            let p = &pairs[p_idx];
            let np = p.n_pno;
            let fac = if p.i == p.j { 1.0 } else { 2.0 };
            let t1p = &t1_proj_strong[si];
            let ti = &t1p[p.i * np..(p.i + 1) * np];
            let tj = &t1p[p.j * np..(p.j + 1) * np];
            let tn = &t2_next_strong[si];
            let mut ep = 0.0f64;
            for a in 0..np {
                for b in 0..np {
                    let tau_ab = tn[a * np + b] + ti[a] * tj[b];
                    let l_ab = 2.0 * p.k_pno[a * np + b] - p.k_pno[b * np + a];
                    ep += tau_ab * l_ab;
                }
            }
            e_cur += fac * ep;
        }
        let de = (e_cur - e_ccsd_prev).abs();
        e_ccsd_prev = e_cur;
        e_strong_ccsd_eh = e_cur;

        if opts.heartbeat {
            eprintln!(
                "[dlpno-ccsd] iter={:2} E_strong={:.10} dE={:.2e} max_res={:.2e}",
                iter, e_cur, de, max_res
            );
        }

        if de < opts.conv_energy && max_res < opts.conv_amp {
            t1 = t1_next;
            for (si, &p_idx) in strong_indices.iter().enumerate() {
                t2[p_idx] = std::mem::take(&mut t2_next_strong[si]);
            }
            ccsd_converged = true;
            break;
        }

        let extrap = ccsd_diis.update(pack_amp, pack_err);
        for i in 0..o {
            let off = t1_offs[i];
            let len = t1[i].len();
            t1[i].copy_from_slice(&extrap[off..off + len]);
        }
        for (si, &p_idx) in strong_indices.iter().enumerate() {
            let off = t2_offs[si];
            let len = t2[p_idx].len();
            t2[p_idx].copy_from_slice(&extrap[off..off + len]);
        }
    }

    let dt_iters = t_iters.elapsed().as_secs_f64();
    Ok(CcsdOutput {
        t1,
        t2,
        raw_pao_pao,
        e_strong_ccsd_eh,
        iterations: ccsd_iters,
        converged: ccsd_converged,
        dt_prep,
        dt_iters,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ppl_batch_budget_respects_gpu_and_host_limit() {
        assert_eq!(resolve_ppl_batch_budget_bytes(None, true), 192usize << 20);
        assert_eq!(resolve_ppl_batch_budget_bytes(None, false), 384usize << 20);
        assert_eq!(
            resolve_ppl_batch_budget_bytes(Some(512usize << 20), true),
            128usize << 20
        );
        assert_eq!(
            resolve_ppl_batch_budget_bytes(Some(8usize << 30), true),
            192usize << 20
        );
        // Tiny budget clamps down to limit without underflowing.
        assert_eq!(
            resolve_ppl_batch_budget_bytes(Some(4usize << 20), true),
            4usize << 20
        );
    }

    #[test]
    fn test_estimate_pair_batch_bytes_scales_without_overflow() {
        let small = estimate_pair_batch_bytes(10, 50);
        let large = estimate_pair_batch_bytes(150, 700);
        assert!(large > small);
        assert!(large > 100usize << 20);
        let huge = estimate_pair_batch_bytes(usize::MAX / 4, 16);
        assert_eq!(huge, usize::MAX);
    }
}
