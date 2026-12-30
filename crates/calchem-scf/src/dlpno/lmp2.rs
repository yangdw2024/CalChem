//! Pair domain construction, semi-canonical MP2 screening, PNO compression,
//! parallel PAO-space `S^{pq}` overlap cache, and iterative `DLPNO-MP2` solver.

use super::domains::{
    compute_raw_p_chunk_ao_direct, compute_s_pq_pao_into, congruent_transform_scratch,
    connected_components, get_pair_v_loc, get_s_pq_into, metric_inv_sqrt_rect, metric_sqrt_rect,
    oriented_t_into, pair_energy_from_amp, project_mat_scratch, sorted_union, AmpDiis, DlpnoPair,
    MetricCache, PairClass, METRIC_CACHE_MAX_BYTES,
};
use super::{current_peak_ram_mib, DlpnoOptions, DlpnoThresholds, PnoTier};
use calchem_basis::BasisSet;
use calchem_int::density_fitting::{AuxiliaryBasisSet, DfJkEngine};
use calchem_model::CalcError;
use calchem_tensor::{
    eigh_symmetric, eigh_symmetric_seq, gemm_nn_beta_into, gemm_nn_into, gemm_nt_into,
    gemm_tn_into, Matrix2D,
};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

const AB_BATCH: usize = 16;
const MAX_RAW_PAO_PAO_BYTES: usize = 1_600_000_000;
const B_AB_GPU_MEM_BUDGET_BYTES: usize = 1024usize << 20;
const B_AB_CPU_MEM_BUDGET_BYTES: usize = 2048usize << 20;
const RAW_AB_STREAM_GPU_BATCH_BYTES: usize = 512usize << 20;
const RAW_AB_STREAM_CPU_BATCH_BYTES: usize = 1024usize << 20;

fn dlpno_scratch_dir() -> std::path::PathBuf {
    std::env::var_os("CALCHEM_SCRATCH_DIR")
        .filter(|v| !v.is_empty())
        .map(std::path::PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
}

fn dlpno_temp_path(tag: &str) -> std::path::PathBuf {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    dlpno_scratch_dir().join(format!("calchem_{tag}_{}_{seq}.bin", std::process::id()))
}

struct TempScratchFile {
    path: std::path::PathBuf,
}

impl TempScratchFile {
    fn new(path: std::path::PathBuf) -> Self {
        Self { path }
    }
}

impl Drop for TempScratchFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Optional RAII disk-backed store for Strong-pair `b_ab_pno` tensors (`f64`, bit-exact).
///
/// When total Strong-pair `b_ab_pno` bytes exceed the host memory budget, each pair's
/// `(nps * n_q_eff)` `f64` block is streamed sequentially to a scratch file and read back
/// via stateless positioned I/O (`seek_read` / `read_exact_at`) without mutex contention.
pub(crate) struct BAbPnoStore {
    file: Option<std::fs::File>,
    _guard: Option<TempScratchFile>,
}

impl BAbPnoStore {
    pub(crate) fn none() -> Self {
        Self {
            file: None,
            _guard: None,
        }
    }

    pub(crate) fn is_disk_backed(&self) -> bool {
        self.file.is_some()
    }

    pub(crate) fn read_exact_f64(&self, offset_bytes: u64, dst: &mut [f64]) -> Result<(), CalcError> {
        let file = self.file.as_ref().ok_or_else(|| {
            CalcError::Internal("Attempted disk read on in-memory BAbPnoStore".into())
        })?;
        let n_bytes = dst
            .len()
            .checked_mul(std::mem::size_of::<f64>())
            .ok_or_else(|| CalcError::ResourceLimit("b_ab_pno read byte size overflow".into()))?;
        let bytes = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, n_bytes) };
        read_exact_at_pos(file, offset_bytes, bytes).map_err(|e| {
            CalcError::Internal(format!(
                "Failed reading streamed b_ab_pno block at offset {offset_bytes} ({n_bytes} B): {e}"
            ))
        })
    }
}

#[cfg(windows)]
fn read_exact_at_pos(file: &std::fs::File, mut offset: u64, mut buf: &mut [u8]) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        let n = file.seek_read(buf, offset)?;
        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "unexpected EOF in streamed b_ab_pno file",
            ));
        }
        offset += n as u64;
        let tmp = buf;
        buf = &mut tmp[n..];
    }
    Ok(())
}

#[cfg(unix)]
fn read_exact_at_pos(file: &std::fs::File, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(buf, offset)
}

#[cfg(not(any(windows, unix)))]
fn read_exact_at_pos(file: &std::fs::File, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
    use std::io::{Read, Seek, SeekFrom};
    let mut cloned = file.try_clone()?;
    cloned.seek(SeekFrom::Start(offset))?;
    cloned.read_exact(buf)
}

fn write_all_f64<W: std::io::Write>(writer: &mut W, src: &[f64]) -> Result<(), CalcError> {
    let n_bytes = src
        .len()
        .checked_mul(std::mem::size_of::<f64>())
        .ok_or_else(|| CalcError::ResourceLimit("DLPNO scratch write byte size overflow".into()))?;
    let bytes = unsafe { std::slice::from_raw_parts(src.as_ptr() as *const u8, n_bytes) };
    writer
        .write_all(bytes)
        .map_err(|e| CalcError::Internal(format!("Failed writing DLPNO scratch file: {e}")))
}

fn read_all_f64<R: std::io::Read>(reader: &mut R, dst: &mut [f64]) -> Result<(), CalcError> {
    let n_bytes = dst
        .len()
        .checked_mul(std::mem::size_of::<f64>())
        .ok_or_else(|| CalcError::ResourceLimit("DLPNO scratch read byte size overflow".into()))?;
    let bytes = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, n_bytes) };
    reader
        .read_exact(bytes)
        .map_err(|e| CalcError::Internal(format!("Failed reading DLPNO scratch file: {e}")))
}

fn resolve_b_ab_mem_budget_bytes(use_gpu: bool) -> usize {
    if let Ok(raw) = std::env::var("CALCHEM_DLPNO_B_AB_RAM_BYTES") {
        if let Ok(v) = raw.trim().parse::<usize>() {
            return v;
        }
    }
    let default_cap = if use_gpu {
        B_AB_GPU_MEM_BUDGET_BYTES
    } else {
        B_AB_CPU_MEM_BUDGET_BYTES
    };
    std::env::var("CALCHEM_MAX_MEMORY_BYTES")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .map(|limit| (limit / 4).min(default_cap))
        .unwrap_or(default_cap)
}

fn resolve_raw_ab_batch_budget_bytes(use_gpu: bool) -> usize {
    let default_cap = if use_gpu {
        RAW_AB_STREAM_GPU_BATCH_BYTES
    } else {
        RAW_AB_STREAM_CPU_BATCH_BYTES
    };
    std::env::var("CALCHEM_MAX_MEMORY_BYTES")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .map(|limit| (limit / 8).min(default_cap).max(64usize << 20))
        .unwrap_or(default_cap)
}

pub(crate) struct CompData {
    pub(crate) fit_sph: Vec<usize>,
    pub(crate) n_q_eff: usize,
    pub(crate) v_sqrt: Vec<f64>,
    pub(crate) b_occ_ao: Vec<Vec<f64>>,
    pub(crate) b_oo: Vec<f64>,
}

pub(crate) struct CcsdPrepData {
    pub(crate) comp_of: Vec<usize>,
    pub(crate) n_comps: usize,
    pub(crate) comps: Vec<CompData>,
    pub(crate) raw_pao_pao: Option<Vec<f64>>,
    pub(crate) k_norms: Vec<f64>,
    pub(crate) b_ab_store: BAbPnoStore,
}

pub(crate) struct Lmp2Output {
    pub(crate) pairs: Vec<DlpnoPair>,
    pub(crate) pair_map: HashMap<(usize, usize), usize>,
    pub(crate) strong_indices: Vec<usize>,
    pub(crate) weak_indices: Vec<usize>,
    pub(crate) adj_pairs: Vec<Vec<(usize, usize)>>,
    pub(crate) strong_adj: Vec<Vec<(usize, usize)>>,
    pub(crate) s_cache: HashMap<(usize, usize), Vec<f64>>,
    /// Contiguous row-major `(total_pno, v)` virtual-basis PNO vectors for `O(1)`-gather `S^{p, all}`.
    pub(crate) u_all: Vec<f64>,
    pub(crate) pno_offs: Vec<usize>,
    pub(crate) total_pno: usize,
    pub(crate) global_v_inv_sqrt: Option<(Vec<f64>, usize)>,
    pub(crate) t2_mp2: Vec<Vec<f64>>,
    pub(crate) n_pairs_total: usize,
    pub(crate) avg_pnos_per_pair: f64,
    pub(crate) max_pnos: usize,
    pub(crate) pno_compression_ratio: f64,
    pub(crate) pno_fraction_retained: f64,
    pub(crate) e_lmp2_strong: f64,
    pub(crate) e_lmp2_weak: f64,
    pub(crate) dp_strong: f64,
    pub(crate) dp_weak: f64,
    pub(crate) e_weak_mp2_eh: f64,
    pub(crate) e_lmp2_eh: f64,
    pub(crate) lmp2_iters: usize,
    pub(crate) lmp2_converged: bool,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_lmp2(
    o: usize,
    v: usize,
    n_ao: usize,
    n_pao: usize,
    n_aux_sph: usize,
    s_ao: &[f64],
    s_pao: &[f64],
    f_pao: &[f64],
    c_pao: &[f64],
    m_vir_pao: &[f64],
    f_lmo: &[f64],
    dom_i_pao: &[Vec<usize>],
    fit_i_sph: &[Vec<usize>],
    raw_occ_pao: &[f64],
    v_sph: &Matrix2D,
    thr: &DlpnoThresholds,
    opts: &DlpnoOptions,
) -> Result<Lmp2Output, CalcError> {
    let n_pairs_total = o * (o + 1) / 2;
    let mut all_ij = Vec::with_capacity(n_pairs_total);
    for i in 0..o {
        for j in 0..=i {
            all_ij.push((i, j));
        }
    }

    let global_v_inv_sqrt = if opts.tier == PnoTier::Exact {
        Some(metric_inv_sqrt_rect(v_sph, 1e-12)?)
    } else {
        None
    };

    let pair_metric_cache = MetricCache::new(METRIC_CACHE_MAX_BYTES);
    if let Some((ref gv, geff)) = global_v_inv_sqrt {
        pair_metric_cache.insert_precomputed((0..n_aux_sph).collect(), Arc::new((gv.clone(), geff)));
    }
    {
        let mut fit_freq: HashMap<Vec<usize>, usize> = HashMap::new();
        for &(i, j) in &all_ij {
            let fit_ij = if i == j {
                fit_i_sph[i].clone()
            } else {
                sorted_union(&fit_i_sph[i], &fit_i_sph[j])
            };
            if !fit_ij.is_empty() {
                *fit_freq.entry(fit_ij).or_insert(0) += 1;
            }
        }
        let mut unique_fits: Vec<(Vec<usize>, usize)> = fit_freq.into_iter().collect();
        unique_fits.sort_by_key(|a| std::cmp::Reverse(a.1));
        let ordered_fits: Vec<Vec<usize>> = unique_fits.into_iter().map(|(f, _)| f).collect();
        let n_cached = pair_metric_cache.prepopulate(&ordered_fits, v_sph)?;
        if opts.heartbeat {
            eprintln!(
                "[dlpno] pair_fit unique={} cached={} ram={:.0} MiB",
                ordered_fits.len(),
                n_cached,
                current_peak_ram_mib()
            );
        }
    }

    let pair_results: Vec<Option<DlpnoPair>> = all_ij
        .into_par_iter()
        .map(|(i, j)| -> Result<Option<DlpnoPair>, CalcError> {
            let dom_ij = if i == j {
                dom_i_pao[i].clone()
            } else {
                sorted_union(&dom_i_pao[i], &dom_i_pao[j])
            };
            let fit_ij = if i == j {
                fit_i_sph[i].clone()
            } else {
                sorted_union(&fit_i_sph[i], &fit_i_sph[j])
            };
            let n_dom = dom_ij.len();
            let n_q_raw = fit_ij.len();
            if n_dom == 0 || n_q_raw == 0 {
                return Ok(None);
            }

            let mut s_sub = Matrix2D::zeros(n_dom, n_dom);
            let mut f_sub = vec![0.0f64; n_dom * n_dom];
            for (r, &pr) in dom_ij.iter().enumerate() {
                for (c, &pc) in dom_ij.iter().enumerate() {
                    s_sub.set(r, c, s_pao[pr * n_pao + pc]);
                    f_sub[r * n_dom + c] = f_pao[pr * n_pao + pc];
                }
            }
            let eig_s = eigh_symmetric(&s_sub)?;
            let mut kept_s = Vec::with_capacity(n_dom);
            for (k, &ev) in eig_s.eigenvalues.iter().enumerate() {
                if ev > thr.lindep_pao {
                    kept_s.push((k, 1.0 / ev.sqrt()));
                }
            }
            let n_orth = kept_s.len();
            if n_orth == 0 {
                return Ok(None);
            }
            let mut x_mat = vec![0.0f64; n_dom * n_orth];
            for r in 0..n_dom {
                for (c, &(k, inv_s)) in kept_s.iter().enumerate() {
                    x_mat[r * n_orth + c] = eig_s.eigenvectors.get(r, k) * inv_s;
                }
            }
            let mut f_orth = Matrix2D::zeros(n_orth, n_orth);
            let mut scratch = Vec::new();
            congruent_transform_scratch(n_dom, n_orth, &x_mat, &f_sub, &mut scratch, &mut f_orth.data);
            let eig_f = eigh_symmetric(&f_orth)?;
            let eps_orth = eig_f.eigenvalues;
            let mut q_ij = vec![0.0f64; n_dom * n_orth];
            gemm_nn_into(n_dom, n_orth, n_orth, &x_mat, &eig_f.eigenvectors.data, &mut q_ij);

            let v_loc_arc = pair_metric_cache.get_or_compute(&fit_ij, v_sph)?;
            let v_loc_inv_sqrt = &v_loc_arc.0;
            let n_q_eff = v_loc_arc.1;

            let mut raw_i = vec![0.0f64; n_dom * n_q_raw];
            for (r, &pr) in dom_ij.iter().enumerate() {
                let src = &raw_occ_pao[(i * n_pao + pr) * n_aux_sph..(i * n_pao + pr + 1) * n_aux_sph];
                let dst = &mut raw_i[r * n_q_raw..(r + 1) * n_q_raw];
                for (c, &qc) in fit_ij.iter().enumerate() {
                    dst[c] = src[qc];
                }
            }
            let mut tmp_iq = vec![0.0f64; n_orth * n_q_raw];
            gemm_tn_into(n_orth, n_q_raw, n_dom, &q_ij, &raw_i, &mut tmp_iq);
            let mut b_i_orth = vec![0.0f64; n_orth * n_q_eff];
            gemm_nt_into(n_orth, n_q_eff, n_q_raw, &tmp_iq, v_loc_inv_sqrt, &mut b_i_orth);

            let b_j_orth = if i == j {
                b_i_orth.clone()
            } else {
                for (r, &pr) in dom_ij.iter().enumerate() {
                    let src = &raw_occ_pao[(j * n_pao + pr) * n_aux_sph..(j * n_pao + pr + 1) * n_aux_sph];
                    let dst = &mut raw_i[r * n_q_raw..(r + 1) * n_q_raw];
                    for (c, &qc) in fit_ij.iter().enumerate() {
                        dst[c] = src[qc];
                    }
                }
                gemm_tn_into(n_orth, n_q_raw, n_dom, &q_ij, &raw_i, &mut tmp_iq);
                let mut bj = vec![0.0f64; n_orth * n_q_eff];
                gemm_nt_into(n_orth, n_q_eff, n_q_raw, &tmp_iq, v_loc_inv_sqrt, &mut bj);
                bj
            };

            let mut k_ij = vec![0.0f64; n_orth * n_orth];
            gemm_nt_into(n_orth, n_orth, n_q_eff, &b_i_orth, &b_j_orth, &mut k_ij);

            let f_ij_sum = f_lmo[i * o + i] + f_lmo[j * o + j];
            let fac = if i == j { 1.0 } else { 2.0 };
            let mut t_sc = vec![0.0f64; n_orth * n_orth];
            let mut tt_sc = vec![0.0f64; n_orth * n_orth];
            for a in 0..n_orth {
                let da = f_ij_sum - eps_orth[a];
                for b in 0..n_orth {
                    t_sc[a * n_orth + b] = k_ij[a * n_orth + b] / (da - eps_orth[b]);
                }
            }
            let mut e_sc_full = 0.0f64;
            for a in 0..n_orth {
                for b in 0..n_orth {
                    let tt = 2.0 * t_sc[a * n_orth + b] - t_sc[b * n_orth + a];
                    tt_sc[a * n_orth + b] = tt;
                    e_sc_full += tt * k_ij[a * n_orth + b];
                }
            }
            e_sc_full *= fac;

            let (class, pno_thresh) = if i == j {
                (PairClass::Strong, thr.tcut_pno_singles)
            } else if opts.tier == PnoTier::Exact || e_sc_full.abs() >= thr.tcut_pairs {
                (PairClass::Strong, thr.tcut_pno)
            } else if e_sc_full.abs() >= thr.tcut_pairs_weak {
                (PairClass::Weak, thr.tcut_pno)
            } else {
                return Ok(None);
            };

            let d_scale = if i == j { 0.5 } else { 1.0 };
            let mut d1 = vec![0.0f64; n_orth * n_orth];
            let mut d2 = vec![0.0f64; n_orth * n_orth];
            gemm_nt_into(n_orth, n_orth, n_orth, &tt_sc, &t_sc, &mut d1);
            gemm_tn_into(n_orth, n_orth, n_orth, &tt_sc, &t_sc, &mut d2);
            let mut d_mat = Matrix2D::zeros(n_orth, n_orth);
            for a in 0..n_orth {
                for b in a..n_orth {
                    let val = 0.5
                        * d_scale
                        * ((d1[a * n_orth + b] + d2[a * n_orth + b])
                            + (d1[b * n_orth + a] + d2[b * n_orth + a]));
                    d_mat.set(a, b, val);
                    d_mat.set(b, a, val);
                }
            }
            let eig_d = eigh_symmetric(&d_mat)?;
            let mut order: Vec<usize> = (0..n_orth).collect();
            order.sort_by(|&a, &b| {
                eig_d.eigenvalues[b]
                    .partial_cmp(&eig_d.eigenvalues[a])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });

            let mut n_pno = if opts.tier == PnoTier::Exact {
                n_orth
            } else {
                order
                    .iter()
                    .take_while(|&&idx| eig_d.eigenvalues[idx] >= pno_thresh)
                    .count()
                    .max(1)
                    .min(n_orth)
            };

            let mut k_scratch = Vec::new();
            let mut build_pno_eval = |k_keep: usize| -> Result<
                (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, f64),
                CalcError,
            > {
                let mut u_kept = vec![0.0f64; n_orth * k_keep];
                for r in 0..n_orth {
                    for c in 0..k_keep {
                        u_kept[r * k_keep + c] = eig_d.eigenvectors.get(r, order[c]);
                    }
                }
                let mut f_pno = Matrix2D::zeros(k_keep, k_keep);
                for a in 0..k_keep {
                    for b in a..k_keep {
                        let mut acc = 0.0f64;
                        for r in 0..n_orth {
                            acc += u_kept[r * k_keep + a] * eps_orth[r] * u_kept[r * k_keep + b];
                        }
                        f_pno.set(a, b, acc);
                        f_pno.set(b, a, acc);
                    }
                }
                let eig_fp = eigh_symmetric(&f_pno)?;
                let mut u_tot = vec![0.0f64; n_orth * k_keep];
                gemm_nn_into(n_orth, k_keep, k_keep, &u_kept, &eig_fp.eigenvectors.data, &mut u_tot);

                let mut k_p = vec![0.0f64; k_keep * k_keep];
                congruent_transform_scratch(n_orth, k_keep, &u_tot, &k_ij, &mut k_scratch, &mut k_p);
                let mut e_p = 0.0f64;
                let eps_p = eig_fp.eigenvalues;
                for a in 0..k_keep {
                    let da = f_ij_sum - eps_p[a];
                    for b in 0..k_keep {
                        let t_ab = k_p[a * k_keep + b] / (da - eps_p[b]);
                        let t_ba = k_p[b * k_keep + a] / (f_ij_sum - eps_p[b] - eps_p[a]);
                        e_p += (2.0 * t_ab - t_ba) * k_p[a * k_keep + b];
                    }
                }
                e_p *= fac;

                let mut bi_p = vec![0.0f64; k_keep * n_q_eff];
                gemm_tn_into(k_keep, n_q_eff, n_orth, &u_tot, &b_i_orth, &mut bi_p);
                let mut bj_p = vec![0.0f64; k_keep * n_q_eff];
                if i == j {
                    bj_p.copy_from_slice(&bi_p);
                } else {
                    gemm_tn_into(k_keep, n_q_eff, n_orth, &u_tot, &b_j_orth, &mut bj_p);
                }
                Ok((u_tot, eps_p, k_p, bi_p, bj_p, e_p))
            };

            let (mut u_tot, mut eps_pno, mut k_pno, mut b_i_pno, mut b_j_pno, mut e_sc_pno) =
                build_pno_eval(n_pno)?;

            if opts.tier != PnoTier::Exact && class == PairClass::Strong && e_sc_full.abs() > 1e-10 {
                while n_pno < n_orth && e_sc_pno.abs() < thr.pno_energy_completeness * e_sc_full.abs() {
                    let step = ((n_orth - n_pno) / 4).clamp(4, 16);
                    n_pno = (n_pno + step).min(n_orth);
                    let res = build_pno_eval(n_pno)?;
                    u_tot = res.0;
                    eps_pno = res.1;
                    k_pno = res.2;
                    b_i_pno = res.3;
                    b_j_pno = res.4;
                    e_sc_pno = res.5;
                }
            }

            let mut d_pao_to_pno = vec![0.0f64; n_dom * n_pno];
            gemm_nn_into(n_dom, n_pno, n_orth, &q_ij, &u_tot, &mut d_pao_to_pno);

            let mut c_dom = vec![0.0f64; n_ao * n_dom];
            for mu in 0..n_ao {
                let src = &c_pao[mu * n_pao..(mu + 1) * n_pao];
                let dst = &mut c_dom[mu * n_dom..(mu + 1) * n_dom];
                for (c, &pc) in dom_ij.iter().enumerate() {
                    dst[c] = src[pc];
                }
            }
            let mut c_pno = vec![0.0f64; n_ao * n_pno];
            gemm_nn_into(n_ao, n_pno, n_dom, &c_dom, &d_pao_to_pno, &mut c_pno);

            let mut sc_pno = vec![0.0f64; n_ao * n_pno];
            gemm_nn_into(n_ao, n_pno, n_ao, s_ao, &c_pno, &mut sc_pno);

            let delta_e_pno = e_sc_full - e_sc_pno;
            let v_loc_metric = if class == PairClass::Strong {
                Some(pair_metric_cache.get_cached(&fit_ij).unwrap_or(v_loc_arc))
            } else {
                None
            };
            Ok(Some(DlpnoPair {
                i,
                j,
                class,
                dom_ij,
                fit_ij,
                n_orth,
                n_pno,
                eps_pno,
                d_pao_to_pno,
                c_pno,
                sc_pno,
                k_pno,
                b_i_pno,
                b_j_pno,
                v_loc_metric,
                n_q_eff,
                e_sc_full,
                e_sc_pno,
                delta_e_pno,
                b_ab_pno: Vec::new(),
                b_ab_disk_entry: None,
                b_comp_i_pno: Vec::new(),
                b_comp_j_pno: Vec::new(),
                comp_id: 0,
            }))
        })
        .collect::<Result<Vec<_>, CalcError>>()?;

    let pairs: Vec<DlpnoPair> = pair_results.into_iter().flatten().collect();
    let mut pair_map: HashMap<(usize, usize), usize> = HashMap::with_capacity(pairs.len());
    let mut strong_indices = Vec::new();
    let mut weak_indices = Vec::new();
    let mut sum_pnos = 0usize;
    let mut max_pnos = 0usize;
    for (idx, p) in pairs.iter().enumerate() {
        pair_map.insert((p.i, p.j), idx);
        match p.class {
            PairClass::Strong => strong_indices.push(idx),
            PairClass::Weak => weak_indices.push(idx),
        }
        sum_pnos += p.n_pno;
        if p.n_pno > max_pnos {
            max_pnos = p.n_pno;
        }
    }
    let avg_pnos_per_pair = if pairs.is_empty() {
        0.0
    } else {
        sum_pnos as f64 / pairs.len() as f64
    };
    let pno_fraction_retained = if v == 0 { 1.0 } else { avg_pnos_per_pair / v as f64 };
    let pno_compression_ratio = if avg_pnos_per_pair > 0.0 {
        v as f64 / avg_pnos_per_pair
    } else {
        1.0
    };

    let mut adj_pairs: Vec<Vec<(usize, usize)>> = vec![Vec::new(); o];
    let mut strong_adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); o];
    for (idx, p) in pairs.iter().enumerate() {
        adj_pairs[p.i].push((p.j, idx));
        if p.i != p.j {
            adj_pairs[p.j].push((p.i, idx));
        }
        if p.class == PairClass::Strong {
            strong_adj[p.i].push((p.j, idx));
            if p.i != p.j {
                strong_adj[p.j].push((p.i, idx));
            }
        }
    }

    // Build PAO-space PNO overlap cache S^{pq} in parallel for all pairs sharing an LMO
    let mut s_keys: Vec<(usize, usize)> = Vec::new();
    for occ in 0..o {
        let list = &adj_pairs[occ];
        for a_i in 0..list.len() {
            let p_idx = list[a_i].1;
            for b_i in (a_i + 1)..list.len() {
                let q_idx = list[b_i].1;
                let (lo, hi) = if p_idx < q_idx {
                    (p_idx, q_idx)
                } else {
                    (q_idx, p_idx)
                };
                s_keys.push((lo, hi));
            }
        }
    }
    s_keys.sort_unstable();
    s_keys.dedup();

    let s_cache_entries: Vec<((usize, usize), Vec<f64>)> = s_keys
        .into_par_iter()
        .map_init(
            || (Vec::new(), Vec::new()),
            |(s_sub, tmp), (lo, hi)| {
                let p = &pairs[lo];
                let q = &pairs[hi];
                let mut smat = vec![0.0f64; p.n_pno * q.n_pno];
                compute_s_pq_pao_into(p, q, s_pao, n_pao, s_sub, tmp, &mut smat);
                ((lo, hi), smat)
            },
        )
        .collect();
    let s_cache: HashMap<(usize, usize), Vec<f64>> = s_cache_entries.into_iter().collect();

    // Build contiguous row-major u_all (total_pno, v): U_p^T = d_p^T * M_vir_pao[:, dom_p]^T
    let mut pno_offs = Vec::with_capacity(pairs.len());
    let mut total_pno = 0usize;
    for p in &pairs {
        pno_offs.push(total_pno);
        total_pno += p.n_pno;
    }
    let mut u_all = vec![0.0f64; total_pno * v];
    {
        let mut slices: Vec<&mut [f64]> = Vec::with_capacity(pairs.len());
        let mut rem = u_all.as_mut_slice();
        for p in &pairs {
            let (head, tail) = rem.split_at_mut(p.n_pno * v);
            slices.push(head);
            rem = tail;
        }
        slices
            .into_par_iter()
            .zip(pairs.par_iter())
            .for_each_init(
                Vec::new,
                |m_dom_t, (dst, p)| {
                    let n_dom = p.dom_ij.len();
                    // m_dom_t: (n_dom, v) where row r is column dom_ij[r] of m_vir_pao (v, n_pao)
                    m_dom_t.resize(n_dom * v, 0.0);
                    for a in 0..v {
                        let mrow = &m_vir_pao[a * n_pao..(a + 1) * n_pao];
                        for (r, &pr) in p.dom_ij.iter().enumerate() {
                            m_dom_t[r * v + a] = mrow[pr];
                        }
                    }
                    gemm_tn_into(p.n_pno, v, n_dom, &p.d_pao_to_pno, &m_dom_t[..n_dom * v], dst);
                },
            );
    }

    // Iterative DLPNO-MP2 (all surviving pairs: Strong + Weak)
    let mut t2_mp2: Vec<Vec<f64>> = pairs
        .iter()
        .map(|p| {
            let np = p.n_pno;
            let f_ij = f_lmo[p.i * o + p.i] + f_lmo[p.j * o + p.j];
            let mut t = vec![0.0f64; np * np];
            for a in 0..np {
                let da = f_ij - p.eps_pno[a];
                for b in 0..np {
                    t[a * np + b] = p.k_pno[a * np + b] / (da - p.eps_pno[b]);
                }
            }
            t
        })
        .collect();

    let eval_lmp2_energies = |t_all: &[Vec<f64>]| -> (f64, f64, f64, f64) {
        let mut e_s = 0.0f64;
        let mut e_w = 0.0f64;
        let mut dp_s = 0.0f64;
        let mut dp_w = 0.0f64;
        for (idx, p) in pairs.iter().enumerate() {
            let fac = if p.i == p.j { 1.0 } else { 2.0 };
            let ep = pair_energy_from_amp(fac, p.n_pno, &t_all[idx], &p.k_pno);
            match p.class {
                PairClass::Strong => {
                    e_s += ep;
                    dp_s += p.delta_e_pno;
                }
                PairClass::Weak => {
                    e_w += ep;
                    dp_w += p.delta_e_pno;
                }
            }
        }
        (e_s, e_w, dp_s, dp_w)
    };

    let mut lmp2_diis = AmpDiis::new(opts.diis_max_vecs);
    let mut lmp2_iters = 0usize;
    let mut lmp2_converged = false;
    let mut e_lmp2_prev = {
        let (es, ew, dps, dpw) = eval_lmp2_energies(&t2_mp2);
        es + ew + dps + dpw
    };
    let offsets_all: Vec<usize> = {
        let mut offs = Vec::with_capacity(pairs.len());
        let mut cur = 0usize;
        for p in &pairs {
            offs.push(cur);
            cur += p.n_pno * p.n_pno;
        }
        offs
    };
    let total_all_elems: usize = pairs.iter().map(|p| p.n_pno * p.n_pno).sum();

    for iter in 1..=opts.max_iter {
        lmp2_iters = iter;
        let t2_next: Vec<Vec<f64>> = (0..pairs.len())
            .into_par_iter()
            .map_init(
                || (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()),
                |(s_sub, tmp, s_buf, t_buf, proj), p_idx| {
                    let p = &pairs[p_idx];
                    let i = p.i;
                    let j = p.j;
                    let np = p.n_pno;
                    let f_ii = f_lmo[i * o + i];
                    let f_jj = f_lmo[j * o + j];
                    let tp = &t2_mp2[p_idx];
                    let mut res = p.k_pno.clone();
                    for a in 0..np {
                        for b in 0..np {
                            res[a * np + b] += (p.eps_pno[a] + p.eps_pno[b] - f_ii - f_jj) * tp[a * np + b];
                        }
                    }
                    proj.resize(np * np, 0.0);
                    for &(k, q_idx) in &adj_pairs[j] {
                        if k == i {
                            continue;
                        }
                        let f_ik = f_lmo[i * o + k];
                        if f_ik.abs() < 1e-12 {
                            continue;
                        }
                        let q = &pairs[q_idx];
                        get_s_pq_into(&pairs, &s_cache, s_pao, n_pao, p_idx, q_idx, s_sub, tmp, s_buf);
                        oriented_t_into(&pairs, q_idx, k, j, &t2_mp2, t_buf);
                        project_mat_scratch(
                            np,
                            q.n_pno,
                            &s_buf[..np * q.n_pno],
                            &t_buf[..q.n_pno * q.n_pno],
                            tmp,
                            &mut proj[..np * np],
                        );
                        for idx in 0..np * np {
                            res[idx] -= f_ik * proj[idx];
                        }
                    }
                    for &(k, q_idx) in &adj_pairs[i] {
                        if k == j {
                            continue;
                        }
                        let f_jk = f_lmo[j * o + k];
                        if f_jk.abs() < 1e-12 {
                            continue;
                        }
                        let q = &pairs[q_idx];
                        get_s_pq_into(&pairs, &s_cache, s_pao, n_pao, p_idx, q_idx, s_sub, tmp, s_buf);
                        oriented_t_into(&pairs, q_idx, i, k, &t2_mp2, t_buf);
                        project_mat_scratch(
                            np,
                            q.n_pno,
                            &s_buf[..np * q.n_pno],
                            &t_buf[..q.n_pno * q.n_pno],
                            tmp,
                            &mut proj[..np * np],
                        );
                        for idx in 0..np * np {
                            res[idx] -= f_jk * proj[idx];
                        }
                    }
                    let mut t_new = vec![0.0f64; np * np];
                    for a in 0..np {
                        let da = f_ii + f_jj - p.eps_pno[a];
                        for b in 0..np {
                            t_new[a * np + b] = tp[a * np + b] + res[a * np + b] / (da - p.eps_pno[b]);
                        }
                    }
                    if i == j {
                        for a in 0..np {
                            for b in (a + 1)..np {
                                let v = 0.5 * (t_new[a * np + b] + t_new[b * np + a]);
                                t_new[a * np + b] = v;
                                t_new[b * np + a] = v;
                            }
                        }
                    }
                    t_new
                },
            )
            .collect();

        let mut max_res = 0.0f64;
        let mut pack_amp = Vec::with_capacity(total_all_elems);
        let mut pack_err = Vec::with_capacity(total_all_elems);
        for (idx, tn) in t2_next.iter().enumerate() {
            let to = &t2_mp2[idx];
            for (&nv, &ov) in tn.iter().zip(to) {
                let d = nv - ov;
                if d.abs() > max_res {
                    max_res = d.abs();
                }
                pack_amp.push(nv);
                pack_err.push(d);
            }
        }
        let (es, ew, dps, dpw) = eval_lmp2_energies(&t2_next);
        let e_cur = es + ew + dps + dpw;
        let de = (e_cur - e_lmp2_prev).abs();
        e_lmp2_prev = e_cur;

        if max_res < 1e-8 && de < 1e-9 {
            t2_mp2 = t2_next;
            lmp2_converged = true;
            break;
        }
        let extrap = lmp2_diis.update(pack_amp, pack_err);
        for (idx, p) in pairs.iter().enumerate() {
            let len = p.n_pno * p.n_pno;
            let off = offsets_all[idx];
            t2_mp2[idx].copy_from_slice(&extrap[off..off + len]);
        }
    }

    let (e_lmp2_strong, e_lmp2_weak, dp_strong, dp_weak) = eval_lmp2_energies(&t2_mp2);
    let e_weak_mp2_eh = e_lmp2_weak + dp_weak;
    let e_lmp2_eh = e_lmp2_strong + dp_strong + e_weak_mp2_eh;

    Ok(Lmp2Output {
        pairs,
        pair_map,
        strong_indices,
        weak_indices,
        adj_pairs,
        strong_adj,
        s_cache,
        u_all,
        pno_offs,
        total_pno,
        global_v_inv_sqrt,
        t2_mp2,
        n_pairs_total,
        avg_pnos_per_pair,
        max_pnos,
        pno_compression_ratio,
        pno_fraction_retained,
        e_lmp2_strong,
        e_lmp2_weak,
        dp_strong,
        dp_weak,
        e_weak_mp2_eh,
        e_lmp2_eh,
        lmp2_iters,
        lmp2_converged,
    })
}

/// Builds connected-component auxiliary data and streams `b_ab_pno` + optional packed `raw_pao_pao`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_ccsd_prep(
    primary: &BasisSet,
    aux: &AuxiliaryBasisSet,
    can_reuse_df: Option<&DfJkEngine>,
    o: usize,
    n_atoms: usize,
    n_ao: usize,
    n_pao: usize,
    n_aux_sph: usize,
    shell_sph_off: &[usize],
    active_pairs: &[(usize, usize)],
    aux_atom_sph: &[Vec<usize>],
    fit_i_atoms: &[Vec<usize>],
    c_pao: &[f64],
    raw_occ_ao: &[f64],
    raw_occ_occ: &[f64],
    v_sph: &Matrix2D,
    pairs: &mut [DlpnoPair],
    strong_indices: &[usize],
    opts: &DlpnoOptions,
    gpu_k: &AtomicUsize,
    gpu_fb: &AtomicUsize,
) -> Result<CcsdPrepData, CalcError> {
    let n_pairs_strong = strong_indices.len();
    let edges: Vec<(usize, usize)> = pairs.iter().map(|p| (p.i, p.j)).collect();
    let (comp_of, n_comps) = connected_components(o, &edges);

    let mut comps: Vec<CompData> = Vec::with_capacity(n_comps);
    for c_id in 0..n_comps {
        let mut atom_set = HashSet::new();
        for i in 0..o {
            if comp_of[i] == c_id {
                for &a in &fit_i_atoms[i] {
                    atom_set.insert(a);
                }
            }
        }
        let mut fit_sph = Vec::new();
        for a in 0..n_atoms {
            if atom_set.contains(&a) {
                fit_sph.extend_from_slice(&aux_atom_sph[a]);
            }
        }
        fit_sph.sort_unstable();
        fit_sph.dedup();
        let n_q_raw = fit_sph.len();
        let (v_inv_sqrt, v_sqrt, n_q_eff) = {
            let mut v_loc = Matrix2D::zeros(n_q_raw, n_q_raw);
            for (r, &qr) in fit_sph.iter().enumerate() {
                for (c, &qc) in fit_sph.iter().enumerate() {
                    v_loc.set(r, c, v_sph.get(qr, qc));
                }
            }
            let eig = eigh_symmetric_seq(&v_loc)?;
            let mut kept = Vec::with_capacity(n_q_raw);
            for (k, &ev) in eig.eigenvalues.iter().enumerate() {
                if ev > 1e-12 {
                    kept.push((k, ev.sqrt()));
                }
            }
            let n_eff = kept.len();
            if n_eff == 0 {
                return Err(CalcError::LinearAlgebra(
                    "DLPNO component auxiliary metric has no positive eigenvalues".into(),
                ));
            }
            let mut inv_s = vec![0.0f64; n_eff * n_q_raw];
            let mut pos_s = vec![0.0f64; n_q_raw * n_eff];
            for (r, &(k, s)) in kept.iter().enumerate() {
                let is = 1.0 / s;
                for c in 0..n_q_raw {
                    let ev_ck = eig.eigenvectors.get(c, k);
                    inv_s[r * n_q_raw + c] = is * ev_ck;
                    pos_s[c * n_eff + r] = s * ev_ck;
                }
            }
            (inv_s, pos_s, n_eff)
        };

        let o_n = o * n_ao;
        let mut b_occ_ao = vec![Vec::new(); o];
        for i in 0..o {
            if comp_of[i] != c_id {
                continue;
            }
            let mut raw_i_ao = vec![0.0f64; n_ao * n_q_raw];
            for (c_q, &gq) in fit_sph.iter().enumerate() {
                let src = &raw_occ_ao[gq * o_n + i * n_ao..gq * o_n + (i + 1) * n_ao];
                for mu in 0..n_ao {
                    raw_i_ao[mu * n_q_raw + c_q] = src[mu];
                }
            }
            let mut b_i = vec![0.0f64; n_ao * n_q_eff];
            gemm_nt_into(n_ao, n_q_eff, n_q_raw, &raw_i_ao, &v_inv_sqrt, &mut b_i);
            b_occ_ao[i] = b_i;
        }

        let mut b_oo = vec![0.0f64; o * o * n_q_eff];
        let mut raw_oo_sub = vec![0.0f64; o * o * n_q_raw];
        for i in 0..o {
            if comp_of[i] != c_id {
                continue;
            }
            for j in 0..o {
                if comp_of[j] != c_id {
                    continue;
                }
                let src = &raw_occ_occ[(i * o + j) * n_aux_sph..(i * o + j + 1) * n_aux_sph];
                let dst = &mut raw_oo_sub[(i * o + j) * n_q_raw..(i * o + j + 1) * n_q_raw];
                for (c_q, &gq) in fit_sph.iter().enumerate() {
                    dst[c_q] = src[gq];
                }
            }
        }
        gemm_nt_into(o * o, n_q_eff, n_q_raw, &raw_oo_sub, &v_inv_sqrt, &mut b_oo);

        comps.push(CompData {
            fit_sph,
            n_q_eff,
            v_sqrt,
            b_occ_ao,
            b_oo,
        });
    }

    for p in pairs.iter_mut() {
        let c_id = comp_of[p.i];
        p.comp_id = c_id;
        let comp = &comps[c_id];
        let n_qc = comp.n_q_eff;
        let mut bi = vec![0.0f64; p.n_pno * n_qc];
        gemm_tn_into(p.n_pno, n_qc, n_ao, &p.c_pno, &comp.b_occ_ao[p.i], &mut bi);
        let mut bj = vec![0.0f64; p.n_pno * n_qc];
        if p.i == p.j {
            bj.copy_from_slice(&bi);
        } else {
            gemm_tn_into(p.n_pno, n_qc, n_ao, &p.c_pno, &comp.b_occ_ao[p.j], &mut bj);
        }
        p.b_comp_i_pno = bi;
        p.b_comp_j_pno = bj;
    }

    let n_pao_sym = n_pao * (n_pao + 1) / 2;
    let packed_pao_bytes = n_pao_sym.saturating_mul(n_aux_sph).saturating_mul(8);
    // Keep extra host headroom when CUDA runtime + pinned staging buffers are active.
    let raw_pao_cap_bytes = {
        let default_cap = if opts.use_gpu {
            256usize << 20
        } else {
            MAX_RAW_PAO_PAO_BYTES
        };
        std::env::var("CALCHEM_MAX_MEMORY_BYTES")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&v| v > 0)
            .map(|limit| (limit / 8).min(default_cap))
            .unwrap_or(default_cap)
    };
    let cache_raw_pao_pao =
        opts.level == super::DlpnoLevel::CcsdT0 && packed_pao_bytes <= raw_pao_cap_bytes;
    let mut raw_pao_pao: Option<Vec<f64>> = if cache_raw_pao_pao {
        Some(vec![0.0f64; n_aux_sph * n_pao_sym])
    } else {
        None
    };

    let total_raw_ab_bytes: usize = strong_indices.iter().fold(0usize, |acc, &idx| {
        let p = &pairs[idx];
        let nps = p.n_pno.saturating_mul(p.n_pno.saturating_add(1)) / 2;
        acc.saturating_add(
            nps.saturating_mul(p.fit_ij.len())
                .saturating_mul(std::mem::size_of::<f64>()),
        )
    });
    let total_b_ab_bytes: usize = strong_indices.iter().fold(0usize, |acc, &idx| {
        let p = &pairs[idx];
        let nps = p.n_pno.saturating_mul(p.n_pno.saturating_add(1)) / 2;
        acc.saturating_add(
            nps.saturating_mul(p.n_q_eff)
                .saturating_mul(std::mem::size_of::<f64>()),
        )
    });
    let b_ab_mem_budget = resolve_b_ab_mem_budget_bytes(opts.use_gpu);
    let raw_ab_batch_budget = resolve_raw_ab_batch_budget_bytes(opts.use_gpu);
    let spill_b_ab = total_b_ab_bytes > b_ab_mem_budget || total_raw_ab_bytes > b_ab_mem_budget;

    if spill_b_ab && opts.heartbeat {
        eprintln!(
            "[dlpno-ccsd-prep] streaming b_ab_pno to disk (total_raw={:.1} MiB, total_b_ab={:.1} MiB, budget={:.1} MiB, batch_cap={:.1} MiB)",
            total_raw_ab_bytes as f64 / (1024.0 * 1024.0),
            total_b_ab_bytes as f64 / (1024.0 * 1024.0),
            b_ab_mem_budget as f64 / (1024.0 * 1024.0),
            raw_ab_batch_budget as f64 / (1024.0 * 1024.0),
        );
    }

    let mut raw_ab_strong: Vec<Vec<f64>> = if spill_b_ab {
        Vec::new()
    } else {
        strong_indices
            .iter()
            .map(|&idx| {
                let p = &pairs[idx];
                let nps = p.n_pno * (p.n_pno + 1) / 2;
                vec![0.0f64; nps * p.fit_ij.len()]
            })
            .collect()
    };

    // In disk-backed mode, stream the packed upper-triangular (g | p, q) PAO integrals once
    // to a temporary scratch file so AO->PAO runs strictly ONCE while host RAM stays flat.
    let raw_pao_disk_guard = if spill_b_ab && raw_pao_pao.is_none() {
        Some(TempScratchFile::new(dlpno_temp_path("raw_pao_pao")))
    } else {
        None
    };
    let mut raw_pao_disk_writer = if let Some(ref g) = raw_pao_disk_guard {
        let f = std::fs::File::create(&g.path).map_err(|e| {
            CalcError::Internal(format!(
                "Failed creating DLPNO raw_pao_pao scratch file '{}': {e}",
                g.path.display()
            ))
        })?;
        Some(std::io::BufWriter::with_capacity(8 << 20, f))
    } else {
        None
    };

    let v_half_for_df = if can_reuse_df.is_some() {
        Some(metric_sqrt_rect(v_sph, 1e-12)?)
    } else {
        None
    };

    let chunk_cap = if opts.use_gpu {
        64usize << 20
    } else {
        160usize << 20
    };
    let p_blk_max = (chunk_cap / (n_ao * n_ao * 8).max(1)).clamp(1, 32);
    let mut chunk_ao = vec![0.0f64; p_blk_max * n_ao * n_ao];
    let mut chunk_pao = vec![0.0f64; p_blk_max * n_pao * n_pao];
    let mut packed_pao_row = if raw_pao_disk_writer.is_some() {
        vec![0.0f64; n_pao_sym]
    } else {
        Vec::new()
    };

    let use_gpu_pao = opts.use_gpu
        && calchem_cuda::is_cuda_available()
        && n_ao.saturating_mul(n_pao).saturating_mul(n_ao) >= 4_000_000;
    let pao_gpu_ws = if use_gpu_pao {
        let need_bytes =
            (n_ao * n_pao + n_ao * n_ao + n_ao * n_pao + n_pao * n_pao).saturating_mul(8);
        if need_bytes <= calchem_cuda::resolve_gpu_memory_limit().saturating_sub(64usize << 20) {
            match (
                calchem_cuda::linalg::GpuBuf::upload_f64(c_pao),
                calchem_cuda::linalg::GpuBuf::alloc_f64(n_ao * n_ao),
                calchem_cuda::linalg::GpuBuf::alloc_f64(n_ao * n_pao),
                calchem_cuda::linalg::GpuBuf::alloc_f64(n_pao * n_pao),
            ) {
                (Some(dc), Some(drp), Some(dtp), Some(dpp)) => Some((dc, drp, dtp, dpp)),
                _ => {
                    gpu_fb.fetch_add(1, Ordering::Relaxed);
                    None
                }
            }
        } else {
            gpu_fb.fetch_add(1, Ordering::Relaxed);
            None
        }
    } else {
        None
    };

    let mut p0 = 0usize;
    while p0 < n_aux_sph {
        let p_len = p_blk_max.min(n_aux_sph - p0);
        let p1 = p0 + p_len;

        if let (Some(df), Some((ref vh, n_eff))) = (can_reuse_df, v_half_for_df.as_ref()) {
            if *n_eff == df.b_packed_dims().0 {
                let vh_sl = &vh[p0 * n_eff..p1 * n_eff];
                df.recover_raw_p_chunk_ao(vh_sl, p_len, &mut chunk_ao, gpu_k, gpu_fb)?;
            } else {
                compute_raw_p_chunk_ao_direct(
                    primary,
                    aux,
                    shell_sph_off,
                    p0,
                    p_len,
                    active_pairs,
                    &mut chunk_ao,
                );
            }
        } else {
            compute_raw_p_chunk_ao_direct(
                primary,
                aux,
                shell_sph_off,
                p0,
                p_len,
                active_pairs,
                &mut chunk_ao,
            );
        }

        if let Some((ref d_cpao, ref d_rp, ref d_tp, ref d_pp)) = pao_gpu_ws {
            for pl in 0..p_len {
                let rp = &chunk_ao[pl * n_ao * n_ao..(pl + 1) * n_ao * n_ao];
                let pp_out = &mut chunk_pao[pl * n_pao * n_pao..(pl + 1) * n_pao * n_pao];
                let ok = d_rp.upload_slice(0, rp)
                    && matches!(
                        calchem_cuda::linalg::cublas_dgemm_dev(
                            n_ao, n_pao, n_ao, 1.0, d_rp, 0, false, d_cpao, 0, false, 0.0, d_tp, 0,
                        ),
                        Ok(true)
                    )
                    && matches!(
                        calchem_cuda::linalg::cublas_dgemm_dev(
                            n_pao, n_pao, n_ao, 1.0, d_cpao, 0, true, d_tp, 0, false, 0.0, d_pp, 0,
                        ),
                        Ok(true)
                    )
                    && d_pp.download_slice(0, pp_out);
                if ok {
                    gpu_k.fetch_add(2, Ordering::Relaxed);
                } else {
                    gpu_fb.fetch_add(1, Ordering::Relaxed);
                    let mut tp = vec![0.0f64; n_ao * n_pao];
                    gemm_nn_into(n_ao, n_pao, n_ao, rp, c_pao, &mut tp);
                    gemm_tn_into(n_pao, n_pao, n_ao, c_pao, &tp, pp_out);
                }
            }
        } else {
            chunk_ao[..p_len * n_ao * n_ao]
                .par_chunks(n_ao * n_ao)
                .zip(chunk_pao[..p_len * n_pao * n_pao].par_chunks_mut(n_pao * n_pao))
                .for_each_init(
                    || vec![0.0f64; n_ao * n_pao],
                    |tp, (rp, pp_out)| {
                        gemm_nn_into(n_ao, n_pao, n_ao, rp, c_pao, tp);
                        gemm_tn_into(n_pao, n_pao, n_ao, c_pao, tp, pp_out);
                    },
                );
        }

        if let Some(ref mut cache) = raw_pao_pao {
            for pl in 0..p_len {
                let g = p0 + pl;
                let pp_in = &chunk_pao[pl * n_pao * n_pao..(pl + 1) * n_pao * n_pao];
                let dst_g = &mut cache[g * n_pao_sym..(g + 1) * n_pao_sym];
                for a in 0..n_pao {
                    let base = a * (a + 1) / 2;
                    dst_g[base..base + a + 1]
                        .copy_from_slice(&pp_in[a * n_pao..a * n_pao + a + 1]);
                }
            }
        } else if let Some(ref mut writer) = raw_pao_disk_writer {
            for pl in 0..p_len {
                let pp_in = &chunk_pao[pl * n_pao * n_pao..(pl + 1) * n_pao * n_pao];
                for a in 0..n_pao {
                    let base = a * (a + 1) / 2;
                    packed_pao_row[base..base + a + 1]
                        .copy_from_slice(&pp_in[a * n_pao..a * n_pao + a + 1]);
                }
                write_all_f64(writer, &packed_pao_row)?;
            }
        }

        if !spill_b_ab {
            raw_ab_strong
                .par_iter_mut()
                .enumerate()
                .for_each_init(
                    || (Vec::new(), Vec::new(), Vec::new()),
                    |(raw_dom, tmp_dom_pno, proj_pno), (si, dst_ab)| {
                        let p = &pairs[strong_indices[si]];
                        let n_qr = p.fit_ij.len();
                        let n_dom = p.dom_ij.len();
                        let np = p.n_pno;
                        raw_dom.resize(n_dom * n_dom, 0.0);
                        tmp_dom_pno.resize(n_dom * np, 0.0);
                        proj_pno.resize(np * np, 0.0);
                        for (cq, &gq) in p.fit_ij.iter().enumerate() {
                            if gq < p0 || gq >= p1 {
                                continue;
                            }
                            let pl = gq - p0;
                            let pp_in = &chunk_pao[pl * n_pao * n_pao..(pl + 1) * n_pao * n_pao];
                            for (r, &pr) in p.dom_ij.iter().enumerate() {
                                let s_row = &pp_in[pr * n_pao..(pr + 1) * n_pao];
                                for c in 0..=r {
                                    let val = s_row[p.dom_ij[c]];
                                    raw_dom[r * n_dom + c] = val;
                                    raw_dom[c * n_dom + r] = val;
                                }
                            }
                            gemm_nn_into(
                                n_dom,
                                np,
                                n_dom,
                                &raw_dom[..n_dom * n_dom],
                                &p.d_pao_to_pno,
                                &mut tmp_dom_pno[..n_dom * np],
                            );
                            gemm_tn_into(
                                np,
                                np,
                                n_dom,
                                &p.d_pao_to_pno,
                                &tmp_dom_pno[..n_dom * np],
                                &mut proj_pno[..np * np],
                            );
                            for a in 0..np {
                                let base = a * (a + 1) / 2;
                                for b in 0..=a {
                                    dst_ab[(base + b) * n_qr + cq] = proj_pno[a * np + b];
                                }
                            }
                        }
                    },
                );
        }

        p0 = p1;
    }
    let _ = pao_gpu_ws;
    drop(chunk_ao);
    drop(chunk_pao);
    drop(packed_pao_row);
    if let Some(mut w) = raw_pao_disk_writer.take() {
        use std::io::Write;
        w.flush().map_err(|e| {
            CalcError::Internal(format!("Failed flushing DLPNO raw_pao_pao scratch file: {e}"))
        })?;
    }

    let b_ab_store = if spill_b_ab {
        let b_ab_path = dlpno_temp_path("b_ab_pno");
        let b_ab_guard = TempScratchFile::new(b_ab_path.clone());
        let mut b_ab_writer = std::io::BufWriter::with_capacity(
            8 << 20,
            std::fs::File::create(&b_ab_path).map_err(|e| {
                CalcError::Internal(format!(
                    "Failed creating DLPNO b_ab_pno scratch file '{}': {e}",
                    b_ab_path.display()
                ))
            })?,
        );
        let mut cur_offset: u64 = 0;

        let mut sb0 = 0usize;
        let read_blk_len = ((64usize << 20) / (n_pao_sym * 8).max(1)).clamp(1, 64);
        let mut pao_sym_blk = vec![0.0f64; read_blk_len * n_pao_sym];

        while sb0 < n_pairs_strong {
            let mut sb1 = sb0;
            let mut acc_bytes = 0usize;
            while sb1 < n_pairs_strong {
                let p = &pairs[strong_indices[sb1]];
                let nps = p.n_pno.saturating_mul(p.n_pno.saturating_add(1)) / 2;
                let pair_bytes = nps
                    .saturating_mul(p.fit_ij.len())
                    .saturating_mul(std::mem::size_of::<f64>());
                if sb1 > sb0 && acc_bytes.saturating_add(pair_bytes) > raw_ab_batch_budget {
                    break;
                }
                acc_bytes = acc_bytes.saturating_add(pair_bytes);
                sb1 += 1;
            }
            sb1 = sb1.max((sb0 + 1).min(n_pairs_strong));

            let mut batch_raw: Vec<Vec<f64>> = (sb0..sb1)
                .map(|si| {
                    let p = &pairs[strong_indices[si]];
                    let nps = p.n_pno * (p.n_pno + 1) / 2;
                    vec![0.0f64; nps * p.fit_ij.len()]
                })
                .collect();

            if let Some(ref cache) = raw_pao_pao {
                batch_raw
                    .par_iter_mut()
                    .enumerate()
                    .for_each_init(
                        || (Vec::new(), Vec::new(), Vec::new()),
                        |(raw_dom, tmp_dom_pno, proj_pno), (bi, dst_ab)| {
                            let p = &pairs[strong_indices[sb0 + bi]];
                            let n_qr = p.fit_ij.len();
                            let n_dom = p.dom_ij.len();
                            let np = p.n_pno;
                            raw_dom.resize(n_dom * n_dom, 0.0);
                            tmp_dom_pno.resize(n_dom * np, 0.0);
                            proj_pno.resize(np * np, 0.0);
                            for (cq, &gq) in p.fit_ij.iter().enumerate() {
                                let pp_sym = &cache[gq * n_pao_sym..(gq + 1) * n_pao_sym];
                                for (r, &pr) in p.dom_ij.iter().enumerate() {
                                    for c in 0..=r {
                                        let pc = p.dom_ij[c];
                                        let (hi, lo) = if pr >= pc { (pr, pc) } else { (pc, pr) };
                                        let val = pp_sym[hi * (hi + 1) / 2 + lo];
                                        raw_dom[r * n_dom + c] = val;
                                        raw_dom[c * n_dom + r] = val;
                                    }
                                }
                                gemm_nn_into(
                                    n_dom,
                                    np,
                                    n_dom,
                                    &raw_dom[..n_dom * n_dom],
                                    &p.d_pao_to_pno,
                                    &mut tmp_dom_pno[..n_dom * np],
                                );
                                gemm_tn_into(
                                    np,
                                    np,
                                    n_dom,
                                    &p.d_pao_to_pno,
                                    &tmp_dom_pno[..n_dom * np],
                                    &mut proj_pno[..np * np],
                                );
                                for a in 0..np {
                                    let base = a * (a + 1) / 2;
                                    for b in 0..=a {
                                        dst_ab[(base + b) * n_qr + cq] = proj_pno[a * np + b];
                                    }
                                }
                            }
                        },
                    );
            } else if let Some(ref g) = raw_pao_disk_guard {
                let mut reader = std::io::BufReader::with_capacity(
                    8 << 20,
                    std::fs::File::open(&g.path).map_err(|e| {
                        CalcError::Internal(format!(
                            "Failed opening DLPNO raw_pao_pao scratch file '{}': {e}",
                            g.path.display()
                        ))
                    })?,
                );
                let mut g0 = 0usize;
                while g0 < n_aux_sph {
                    let g_len = read_blk_len.min(n_aux_sph - g0);
                    let g1 = g0 + g_len;
                    read_all_f64(&mut reader, &mut pao_sym_blk[..g_len * n_pao_sym])?;
                    let blk_ref = &pao_sym_blk[..g_len * n_pao_sym];
                    batch_raw
                        .par_iter_mut()
                        .enumerate()
                        .for_each_init(
                            || (Vec::new(), Vec::new(), Vec::new()),
                            |(raw_dom, tmp_dom_pno, proj_pno), (bi, dst_ab)| {
                                let p = &pairs[strong_indices[sb0 + bi]];
                                let n_qr = p.fit_ij.len();
                                let n_dom = p.dom_ij.len();
                                let np = p.n_pno;
                                raw_dom.resize(n_dom * n_dom, 0.0);
                                tmp_dom_pno.resize(n_dom * np, 0.0);
                                proj_pno.resize(np * np, 0.0);
                                for (cq, &gq) in p.fit_ij.iter().enumerate() {
                                    if gq < g0 || gq >= g1 {
                                        continue;
                                    }
                                    let gl = gq - g0;
                                    let pp_sym = &blk_ref[gl * n_pao_sym..(gl + 1) * n_pao_sym];
                                    for (r, &pr) in p.dom_ij.iter().enumerate() {
                                        for c in 0..=r {
                                            let pc = p.dom_ij[c];
                                            let (hi, lo) = if pr >= pc { (pr, pc) } else { (pc, pr) };
                                            let val = pp_sym[hi * (hi + 1) / 2 + lo];
                                            raw_dom[r * n_dom + c] = val;
                                            raw_dom[c * n_dom + r] = val;
                                        }
                                    }
                                    gemm_nn_into(
                                        n_dom,
                                        np,
                                        n_dom,
                                        &raw_dom[..n_dom * n_dom],
                                        &p.d_pao_to_pno,
                                        &mut tmp_dom_pno[..n_dom * np],
                                    );
                                    gemm_tn_into(
                                        np,
                                        np,
                                        n_dom,
                                        &p.d_pao_to_pno,
                                        &tmp_dom_pno[..n_dom * np],
                                        &mut proj_pno[..np * np],
                                    );
                                    for a in 0..np {
                                        let base = a * (a + 1) / 2;
                                        for b in 0..=a {
                                            dst_ab[(base + b) * n_qr + cq] = proj_pno[a * np + b];
                                        }
                                    }
                                }
                            },
                        );
                    g0 = g1;
                }
            }

            let batch_out: Vec<(usize, Vec<f64>)> = batch_raw
                .into_par_iter()
                .enumerate()
                .map(|(bi, raw_ab)| -> Result<(usize, Vec<f64>), CalcError> {
                    let si = sb0 + bi;
                    let p = &pairs[strong_indices[si]];
                    let nps = p.n_pno * (p.n_pno + 1) / 2;
                    let n_qr = p.fit_ij.len();
                    let v_arc = get_pair_v_loc(p, v_sph)?;
                    let mut b_ab = vec![0.0f64; nps * p.n_q_eff];
                    gemm_nt_into(nps, p.n_q_eff, n_qr, &raw_ab, &v_arc.0, &mut b_ab);
                    drop(raw_ab);
                    Ok((si, b_ab))
                })
                .collect::<Result<Vec<_>, CalcError>>()?;

            for (si, b_ab) in batch_out {
                let len = b_ab.len();
                write_all_f64(&mut b_ab_writer, &b_ab)?;
                let p = &mut pairs[strong_indices[si]];
                p.b_ab_pno = Vec::new();
                p.b_ab_disk_entry = Some((cur_offset, len));
                cur_offset = cur_offset.saturating_add((len * std::mem::size_of::<f64>()) as u64);
            }
            sb0 = sb1;
        }
        drop(pao_sym_blk);
        drop(raw_pao_disk_guard);
        {
            use std::io::Write;
            b_ab_writer.flush().map_err(|e| {
                CalcError::Internal(format!("Failed flushing DLPNO b_ab_pno scratch file: {e}"))
            })?;
        }
        drop(b_ab_writer);
        let ro_file = std::fs::File::open(&b_ab_path).map_err(|e| {
            CalcError::Internal(format!(
                "Failed reopening DLPNO b_ab_pno scratch file '{}': {e}",
                b_ab_path.display()
            ))
        })?;
        BAbPnoStore {
            file: Some(ro_file),
            _guard: Some(b_ab_guard),
        }
    } else {
        let mut b_start = 0usize;
        while b_start < n_pairs_strong {
            let b_end = (b_start + AB_BATCH).min(n_pairs_strong);
            let batch_raw: Vec<(usize, Vec<f64>)> = (b_start..b_end)
                .map(|si| (si, std::mem::take(&mut raw_ab_strong[si])))
                .collect();
            let batch_out: Vec<(usize, Vec<f64>)> = batch_raw
                .into_par_iter()
                .map(|(si, raw_ab)| -> Result<(usize, Vec<f64>), CalcError> {
                    let p = &pairs[strong_indices[si]];
                    let nps = p.n_pno * (p.n_pno + 1) / 2;
                    let n_qr = p.fit_ij.len();
                    let v_arc = get_pair_v_loc(p, v_sph)?;
                    let mut b_ab = vec![0.0f64; nps * p.n_q_eff];
                    gemm_nt_into(nps, p.n_q_eff, n_qr, &raw_ab, &v_arc.0, &mut b_ab);
                    drop(raw_ab);
                    Ok((si, b_ab))
                })
                .collect::<Result<Vec<_>, CalcError>>()?;
            for (si, b_ab) in batch_out {
                let p = &mut pairs[strong_indices[si]];
                p.b_ab_pno = b_ab;
                p.b_ab_disk_entry = None;
            }
            b_start = b_end;
        }
        BAbPnoStore::none()
    };

    let k_norms: Vec<f64> = pairs
        .iter()
        .map(|p| p.k_pno.iter().map(|x| x * x).sum::<f64>().sqrt())
        .collect();

    Ok(CcsdPrepData {
        comp_of,
        n_comps,
        comps,
        raw_pao_pao,
        k_norms,
        b_ab_store,
    })
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_zv(
    w0: f64,
    w1: f64,
    w2: f64,
    w3: f64,
    w4: f64,
    w5: f64,
    t0: f64,
    t1v: f64,
    t2v: f64,
    g12: f64,
    g02: f64,
    g01: f64,
) -> f64 {
    let z = 4.0 * w0 - 2.0 * w1 - 2.0 * w2 - 2.0 * w5 + w3 + w4;
    let v = w0 + t0 * g12 + t1v * g02 + t2v * g01;
    z * v
}

/// Evaluates the exact 6-permutation `W_{abc}` and `E_(T0)` contribution from precomputed `vvov_ebc`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn contract_triple_w(
    t: usize,
    e_ijk: f64,
    deg_fac: f64,
    eps_tno: &[f64],
    t1_s: &[f64],
    ovov: &[f64],
    ooov: &[f64],
    t2_pair: &[Vec<f64>],
    active_m_per_s: &[Vec<usize>; 3],
    t2_abm_cols: &[Vec<Vec<f64>>; 3],
    vvov_ebc: &[Vec<f64>; 3],
    t2_abm_packed: &mut Vec<f64>,
    ooov_mc_packed: &mut Vec<f64>,
    w: &mut Vec<f64>,
    tmp_buf: &mut Vec<f64>,
) -> f64 {
    let tt_sz = t * t;
    let ttt = tt_sz * t;
    let get_ovov = |s1: usize, a: usize, s2: usize, b: usize| -> f64 {
        ovov[(s1 * t + a) * (3 * t) + s2 * t + b]
    };
    let get_ooov = |m: usize, s1: usize, s2: usize, c: usize| -> f64 {
        ooov[(m * 3 + s1) * (3 * t) + s2 * t + c]
    };

    w.resize(ttt, 0.0);
    w[..ttt].fill(0.0);
    tmp_buf.resize(ttt, 0.0);
    let perms: [(usize, usize, usize, u8); 6] = [
        (0, 1, 2, 0),
        (0, 2, 1, 1),
        (1, 0, 2, 2),
        (1, 2, 0, 3),
        (2, 0, 1, 4),
        (2, 1, 0, 5),
    ];
    for &(s1, s2, s3, perm_id) in &perms {
        gemm_nn_into(
            t,
            tt_sz,
            t,
            &t2_pair[s1 * 3 + s2],
            &vvov_ebc[s3][..ttt],
            &mut tmp_buf[..ttt],
        );
        let nm = active_m_per_s[s1].len();
        if nm > 0 {
            t2_abm_packed.resize(tt_sz * nm, 0.0);
            ooov_mc_packed.resize(nm * t, 0.0);
            for (mi, &m) in active_m_per_s[s1].iter().enumerate() {
                let col = &t2_abm_cols[s1][mi];
                for ab in 0..tt_sz {
                    t2_abm_packed[ab * nm + mi] = col[ab];
                }
                for c in 0..t {
                    ooov_mc_packed[mi * t + c] = get_ooov(m, s2, s3, c);
                }
            }
            gemm_nn_beta_into(
                tt_sz,
                t,
                nm,
                -1.0,
                &t2_abm_packed[..tt_sz * nm],
                &ooov_mc_packed[..nm * t],
                1.0,
                &mut tmp_buf[..ttt],
            );
        }
        match perm_id {
            0 => {
                for x in 0..ttt {
                    w[x] += tmp_buf[x];
                }
            }
            1 => {
                for a in 0..t {
                    for c in 0..t {
                        let src = &tmp_buf[(a * t + c) * t..(a * t + c + 1) * t];
                        for b in 0..t {
                            w[(a * t + b) * t + c] += src[b];
                        }
                    }
                }
            }
            2 => {
                for b in 0..t {
                    for a in 0..t {
                        let src = &tmp_buf[(b * t + a) * t..(b * t + a + 1) * t];
                        let dst = &mut w[(a * t + b) * t..(a * t + b + 1) * t];
                        for c in 0..t {
                            dst[c] += src[c];
                        }
                    }
                }
            }
            3 => {
                for b in 0..t {
                    for c in 0..t {
                        let src = &tmp_buf[(b * t + c) * t..(b * t + c + 1) * t];
                        for a in 0..t {
                            w[(a * t + b) * t + c] += src[a];
                        }
                    }
                }
            }
            4 => {
                for c in 0..t {
                    for a in 0..t {
                        let src = &tmp_buf[(c * t + a) * t..(c * t + a + 1) * t];
                        for b in 0..t {
                            w[(a * t + b) * t + c] += src[b];
                        }
                    }
                }
            }
            5 => {
                for c in 0..t {
                    for b in 0..t {
                        let src = &tmp_buf[(c * t + b) * t..(c * t + b + 1) * t];
                        for a in 0..t {
                            w[(a * t + b) * t + c] += src[a];
                        }
                    }
                }
            }
            _ => unreachable!(),
        }
    }

    let mut e_sum = 0.0f64;
    for a in 0..t {
        let ea = e_ijk - eps_tno[a];
        for b in 0..=a {
            let eab = ea - eps_tno[b];
            for c in 0..=b {
                let inv_d = 1.0 / (eab - eps_tno[c]);
                let w_abc = w[(a * t + b) * t + c];
                let w_acb = w[(a * t + c) * t + b];
                let w_bac = w[(b * t + a) * t + c];
                let w_bca = w[(b * t + c) * t + a];
                let w_cab = w[(c * t + a) * t + b];
                let w_cba = w[(c * t + b) * t + a];

                let mut acc = 0.0f64;
                if a == b && b == c {
                    acc += eval_zv(
                        w_abc, w_abc, w_abc, w_abc, w_abc, w_abc,
                        t1_s[a], t1_s[t + a], t1_s[2 * t + a],
                        get_ovov(1, a, 2, a), get_ovov(0, a, 2, a), get_ovov(0, a, 1, a),
                    );
                } else if a == b {
                    acc += eval_zv(
                        w_abc, w_acb, w_abc, w_acb, w_cab, w_cab,
                        t1_s[a], t1_s[t + a], t1_s[2 * t + c],
                        get_ovov(1, a, 2, c), get_ovov(0, a, 2, c), get_ovov(0, a, 1, a),
                    );
                    acc += eval_zv(
                        w_acb, w_abc, w_cab, w_cab, w_abc, w_acb,
                        t1_s[a], t1_s[t + c], t1_s[2 * t + a],
                        get_ovov(1, c, 2, a), get_ovov(0, a, 2, a), get_ovov(0, a, 1, c),
                    );
                    acc += eval_zv(
                        w_cab, w_cab, w_acb, w_abc, w_acb, w_abc,
                        t1_s[c], t1_s[t + a], t1_s[2 * t + a],
                        get_ovov(1, a, 2, a), get_ovov(0, c, 2, a), get_ovov(0, c, 1, a),
                    );
                } else if b == c {
                    acc += eval_zv(
                        w_abc, w_abc, w_bac, w_bca, w_bac, w_bca,
                        t1_s[a], t1_s[t + b], t1_s[2 * t + b],
                        get_ovov(1, b, 2, b), get_ovov(0, a, 2, b), get_ovov(0, a, 1, b),
                    );
                    acc += eval_zv(
                        w_bac, w_bca, w_abc, w_abc, w_bca, w_bac,
                        t1_s[b], t1_s[t + a], t1_s[2 * t + b],
                        get_ovov(1, a, 2, b), get_ovov(0, b, 2, b), get_ovov(0, b, 1, a),
                    );
                    acc += eval_zv(
                        w_bca, w_bac, w_bca, w_bac, w_abc, w_abc,
                        t1_s[b], t1_s[t + b], t1_s[2 * t + a],
                        get_ovov(1, b, 2, a), get_ovov(0, b, 2, a), get_ovov(0, b, 1, b),
                    );
                } else {
                    acc += eval_zv(
                        w_abc, w_acb, w_bac, w_bca, w_cab, w_cba,
                        t1_s[a], t1_s[t + b], t1_s[2 * t + c],
                        get_ovov(1, b, 2, c), get_ovov(0, a, 2, c), get_ovov(0, a, 1, b),
                    );
                    acc += eval_zv(
                        w_acb, w_abc, w_cab, w_cba, w_bac, w_bca,
                        t1_s[a], t1_s[t + c], t1_s[2 * t + b],
                        get_ovov(1, c, 2, b), get_ovov(0, a, 2, b), get_ovov(0, a, 1, c),
                    );
                    acc += eval_zv(
                        w_bac, w_bca, w_abc, w_acb, w_cba, w_cab,
                        t1_s[b], t1_s[t + a], t1_s[2 * t + c],
                        get_ovov(1, a, 2, c), get_ovov(0, b, 2, c), get_ovov(0, b, 1, a),
                    );
                    acc += eval_zv(
                        w_bca, w_bac, w_cba, w_cab, w_abc, w_acb,
                        t1_s[b], t1_s[t + c], t1_s[2 * t + a],
                        get_ovov(1, c, 2, a), get_ovov(0, b, 2, a), get_ovov(0, b, 1, c),
                    );
                    acc += eval_zv(
                        w_cab, w_cba, w_acb, w_abc, w_bca, w_bac,
                        t1_s[c], t1_s[t + a], t1_s[2 * t + b],
                        get_ovov(1, a, 2, b), get_ovov(0, c, 2, b), get_ovov(0, c, 1, a),
                    );
                    acc += eval_zv(
                        w_cba, w_cab, w_bca, w_bac, w_acb, w_abc,
                        t1_s[c], t1_s[t + b], t1_s[2 * t + a],
                        get_ovov(1, b, 2, a), get_ovov(0, c, 2, a), get_ovov(0, c, 1, b),
                    );
                }
                e_sum += acc * inv_d;
            }
        }
    }
    deg_fac * e_sum
}
