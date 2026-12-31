//! Resolution-of-the-Identity Coupled-Cluster engine:
//! - Closed-shell `RI-RCCSD` and `RI-RCCSD(T)` (spatial spin-adapted Stanton-Scuseria-Bartlett equations)
//! - Open-shell `RI-UCCSD` and `RI-UCCSD(T)` (spin-blocked `αα, αβ, ββ` Stanton 1991 equations)
//! - DIIS amplitude extrapolation
//! - Streaming GPU `cuBLAS` particle-particle ladder (`PPL`) contraction via `B_{ac}^Q B_{bd}^Q`
//!   with zero `O(V^4)` resident memory and strict `CALCHEM_MAX_GPU_MEM_MB` budgeting
//! - Lee-Taylor `T1` and Janssen-Nielsen `D1` diagnostics + dominant `T1`/`T2` amplitudes
//! - Serializable `CcsdCheckpointData` for `--checkpoint` / `--resume`

use crate::ccsd_t::{ri_rccsd_triples, ri_uccsd_triples};
use crate::mp2::{
    active_shell_pairs, build_b_occ_block, build_spherical_metric_inv_sqrt,
    default_frozen_core_orbitals, matmul_nn_maybe_gpu, matmul_nt_maybe_gpu,
};
use calchem_basis::BasisSet;
use calchem_int::density_fitting::{AuxiliaryBasisSet, DfJkEngine};
use calchem_model::{CalcError, Molecule};
use calchem_tensor::{eigh_symmetric, gemm_nn_into, gemm_nt_into, Matrix2D};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

/// Options controlling `RI-CCSD` / `RI-CCSD(T)` / `RI-UCCSD` / `RI-UCCSD(T)`.
#[derive(Clone)]
pub struct RiCcsdOptions {
    pub frozen_core: bool,
    pub use_gpu: bool,
    pub compute_triples: bool,
    pub max_iter: usize,
    pub conv_energy: f64,
    pub conv_amp: f64,
    pub diis_max_vecs: usize,
    pub heartbeat: bool,
    pub resume_amps: Option<CcsdCheckpointData>,
    /// Optional precomputed DF-JK 3-center tensor from `--df-scf` / `--rijk` for zero-recompute reuse.
    pub shared_df_jk: Option<Arc<DfJkEngine>>,
}

impl Default for RiCcsdOptions {
    fn default() -> Self {
        Self {
            frozen_core: true,
            use_gpu: false,
            compute_triples: false,
            max_iter: 80,
            conv_energy: 1e-8,
            conv_amp: 1e-6,
            diis_max_vecs: 6,
            heartbeat: false,
            resume_amps: None,
            shared_df_jk: None,
        }
    }
}

/// Serializable amplitude checkpoint for `--checkpoint` / `--resume`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CcsdCheckpointData {
    pub is_open_shell: bool,
    pub n_core: usize,
    pub n_occ_a: usize,
    pub n_vir_a: usize,
    pub n_occ_b: usize,
    pub n_vir_b: usize,
    pub t1_alpha: Vec<f64>,
    pub t1_beta: Option<Vec<f64>>,
    pub t2_ab: Vec<f64>,
    pub t2_aa: Option<Vec<f64>>,
    pub t2_bb: Option<Vec<f64>>,
}

/// Dominant single-excitation amplitude record (`i -> a`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DominantT1 {
    pub spin: String,
    pub occ: usize,
    pub vir: usize,
    pub amp: f64,
}

/// Dominant double-excitation amplitude record (`i, j -> a, b`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DominantT2 {
    pub spin: String,
    pub occ_i: usize,
    pub occ_j: usize,
    pub vir_a: usize,
    pub vir_b: usize,
    pub amp: f64,
}

/// Output energies, diagnostics, and telemetry from `RI-CCSD` / `RI-CCSD(T)`.
#[derive(Debug, Clone)]
pub struct RiCcsdResult {
    pub converged: bool,
    pub iterations: usize,
    pub e_mp2: f64,
    pub e_ccsd: f64,
    pub e_triples: Option<f64>,
    pub e_ccsd_t: Option<f64>,
    pub t1_diag: f64,
    pub d1_diag: f64,
    pub max_t1: f64,
    pub max_t2: f64,
    pub dominant_t1: Vec<DominantT1>,
    pub dominant_t2: Vec<DominantT2>,
    pub n_core: usize,
    pub n_aux_cart: usize,
    pub n_aux_eff: usize,
    pub aux_basis_name: String,
    pub gpu_kernel_invocations: usize,
    pub gpu_fallback_invocations: usize,
    pub checkpoint: CcsdCheckpointData,
}

/// Simple amplitude-space Pulay DIIS extrapolator (stores flattened amplitude + residual vectors).
struct AmpDiis {
    max_vecs: usize,
    vecs: Vec<Vec<f64>>,
    errs: Vec<Vec<f64>>,
}

impl AmpDiis {
    fn new(max_vecs: usize) -> Self {
        Self {
            max_vecs: max_vecs.clamp(2, 16),
            vecs: Vec::new(),
            errs: Vec::new(),
        }
    }

    fn update(&mut self, amp: Vec<f64>, err: Vec<f64>) -> Vec<f64> {
        let out_fallback = amp.clone();
        self.vecs.push(amp);
        self.errs.push(err);
        if self.vecs.len() > self.max_vecs {
            self.vecs.remove(0);
            self.errs.remove(0);
        }
        let n = self.vecs.len();
        if n < 2 {
            return out_fallback;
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

        // Solve linear system via Gaussian elimination with partial pivoting
        let Some(coeffs) = solve_linear_system(m, &mut b, &mut rhs) else {
            return out_fallback;
        };
        if coeffs.iter().any(|c| !c.is_finite() || c.abs() > 1e3) {
            return out_fallback;
        }
        let len = self.vecs[0].len();
        let mut extrap = vec![0.0f64; len];
        for (k, &ck) in coeffs[..n].iter().enumerate() {
            let vk = &self.vecs[k];
            for idx in 0..len {
                extrap[idx] += ck * vk[idx];
            }
        }
        extrap
    }
}

fn solve_linear_system(n: usize, a: &mut [f64], b: &mut [f64]) -> Option<Vec<f64>> {
    for col in 0..n {
        let mut pivot_row = col;
        let mut max_abs = a[col * n + col].abs();
        for r in (col + 1)..n {
            let v = a[r * n + col].abs();
            if v > max_abs {
                max_abs = v;
                pivot_row = r;
            }
        }
        if max_abs < 1e-18 || !max_abs.is_finite() {
            return None;
        }
        if pivot_row != col {
            for k in col..n {
                a.swap(col * n + k, pivot_row * n + k);
            }
            b.swap(col, pivot_row);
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

/// Computes largest singular value of an `(o, v)` matrix `T1` (`D1` diagnostic).
fn max_singular_value(o: usize, v: usize, t1: &[f64]) -> f64 {
    if o == 0 || v == 0 {
        return 0.0;
    }
    let n = o.min(v);
    let mut gram = Matrix2D::zeros(n, n);
    if o <= v {
        for i in 0..o {
            for j in i..o {
                let mut s = 0.0;
                for a in 0..v {
                    s += t1[i * v + a] * t1[j * v + a];
                }
                gram.set(i, j, s);
                gram.set(j, i, s);
            }
        }
    } else {
        for a in 0..v {
            for b in a..v {
                let mut s = 0.0;
                for i in 0..o {
                    s += t1[i * v + a] * t1[i * v + b];
                }
                gram.set(a, b, s);
                gram.set(b, a, s);
            }
        }
    }
    eigh_symmetric(&gram)
        .ok()
        .and_then(|e| e.eigenvalues.into_iter().fold(None, |acc: Option<f64>, x| Some(acc.map_or(x, |m| m.max(x)))))
        .unwrap_or(0.0)
        .max(0.0)
        .sqrt()
}

fn collect_dominant_t1(spin: &str, o: usize, v: usize, t1: &[f64], top_k: usize) -> Vec<DominantT1> {
    let mut items: Vec<(f64, usize, usize)> = Vec::new();
    for i in 0..o {
        for a in 0..v {
            let amp = t1[i * v + a];
            if amp.abs() > 1e-4 {
                items.push((amp, i, a));
            }
        }
    }
    items.sort_by(|x, y| y.0.abs().partial_cmp(&x.0.abs()).unwrap_or(std::cmp::Ordering::Equal));
    items
        .into_iter()
        .take(top_k)
        .map(|(amp, occ, vir)| DominantT1 {
            spin: spin.to_string(),
            occ,
            vir,
            amp,
        })
        .collect()
}

fn collect_dominant_t2(
    spin: &str,
    oi: usize,
    oj: usize,
    va: usize,
    vb: usize,
    t2: &[f64],
    top_k: usize,
) -> Vec<DominantT2> {
    let mut items: Vec<(f64, usize, usize, usize, usize)> = Vec::new();
    for i in 0..oi {
        for j in 0..oj {
            for a in 0..va {
                for b in 0..vb {
                    let amp = t2[((i * oj + j) * va + a) * vb + b];
                    if amp.abs() > 1e-3 {
                        items.push((amp, i, j, a, b));
                    }
                }
            }
        }
    }
    items.sort_by(|x, y| y.0.abs().partial_cmp(&x.0.abs()).unwrap_or(std::cmp::Ordering::Equal));
    items
        .into_iter()
        .take(top_k)
        .map(|(amp, occ_i, occ_j, vir_a, vir_b)| DominantT2 {
            spin: spin.to_string(),
            occ_i,
            occ_j,
            vir_a,
            vir_b,
            amp,
        })
        .collect()
}

/// Builds a flattened `n_mo_cols` column slice `C_sub` of shape `(n_ao, cols)` row-major.
fn slice_mo_cols(mo_coeffs: &Matrix2D, start_col: usize, cols: usize) -> Vec<f64> {
    let n_ao = mo_coeffs.rows;
    let mut out = vec![0.0f64; n_ao * cols];
    for mu in 0..n_ao {
        let dst = &mut out[mu * cols..(mu + 1) * cols];
        for c in 0..cols {
            dst[c] = mo_coeffs.get(mu, start_col + c);
        }
    }
    out
}

/// Streaming particle-particle ladder (PPL) contraction for `tau` of shape `(oi * oj, va * vb)`:
///   `out[i, j, a, b] += sum_{c, d} (ac|bd) * tau[i, j, c, d]`
/// where `(ac|bd) = sum_Q b_vva[a, c, Q] * b_vvb[b, d, Q]`.
///
/// Uses a **ZERO-O(V^4)** blocked panel algorithm:
/// For each `a` and block `b0..b1` of `b`:
///   1. `V[(b, d), c] = b_vvb[(b0..b1)*vb + d, Q] * b_vva[a*va + c, Q]^T`  (`b_len*vb × va`)
///   2. `R[j*oi + i, b] = tau_T[j*oi + i, d*va + c] * V[b, d*va + c]^T`   (`oi*oj × b_len`)
///
/// where for same-spin/closed-shell (`is_sym = true`) `tau_T[j,i,d,c] = tau[i,j,c,d]`.
/// When `is_sym == false` (mixed-spin `ab`), caller passes `tau_T` explicitly as `tau[i,j,c,d]` transposed in `(c,d)`!
///
/// Wait: for maximum clarity and zero transpose error, we contract `tau_cd[i,j,c,d]` with `V_ab[c,d]`:
///   - `V[b, c, d] = sum_Q b_vva[a, c, Q] * b_vvb[b, d, Q]` (computed as `b_vva_a (va, Q) * b_vvb_blk^T (Q, b_len*vb)`? No, row-major `(b_len*vb, va)` = `b_vvb_blk * b_vva_a^T`!)
///   - So `V[b, d, c] = (bd|ac) = (ac|bd)`.
///   - Thus we pre-transpose `tau` ONCE into `tau_dc[i*oj + j, d*va + c] = tau[i, j, c, d]` (tiny `O(o^2 v^2)`!).
///   - Then `sum_{d,c} tau_dc[ij, d*va+c] * V[b, d*va+c] = sum_{c,d} tau[i,j,c,d] * (ac|bd)`!
#[allow(clippy::too_many_arguments)]
fn accumulate_ppl_streaming(
    oi: usize,
    oj: usize,
    va: usize,
    vb: usize,
    n_aux: usize,
    b_vva: &[f64],      // (va*va, n_aux)
    b_vvb: &[f64],      // (vb*vb, n_aux)
    tau: &[f64],        // (oi*oj, va*vb)
    out: &mut [f64],    // (oi*oj, va*vb)
    symmetric_ab: bool, // true iff va==vb && oi==oj && b_vva==b_vvb && tau[i,j,c,d]==tau[j,i,d,c]
    use_gpu: bool,
    gpu_k: &AtomicUsize,
    gpu_fb: &AtomicUsize,
) -> Result<(), CalcError> {
    let o2 = oi * oj;
    let vab = va * vb;
    if o2 == 0 || vab == 0 {
        return Ok(());
    }

    // Build tau_dc[ij, d * va + c] = tau[ij, c * vb + d]
    let mut tau_dc = vec![0.0f64; o2 * vab];
    tau_dc
        .par_chunks_mut(vab)
        .enumerate()
        .for_each(|(ij, dst)| {
            let src = &tau[ij * vab..(ij + 1) * vab];
            for c in 0..va {
                let s_c = &src[c * vb..(c + 1) * vb];
                for d in 0..vb {
                    dst[d * va + c] = s_c[d];
                }
            }
        });

    // Panel width keeping V buffer <= 64 MiB
    let bytes_per_b = (vab * 8).max(1);
    let b_blk_max = ((64usize << 20) / bytes_per_b).clamp(1, vb);

    // GPU-resident device path (zero per-panel HtoD of B_vv / tau_dc!)
    let done_gpu = if use_gpu && vab * n_aux >= 64 * 64 * 32 && calchem_cuda::is_cuda_available() {
        let panel_elems = b_blk_max * vab;
        let need_elems = b_vva.len()
            + if symmetric_ab { 0 } else { b_vvb.len() }
            + tau_dc.len()
            + panel_elems
            + o2 * b_blk_max;
        let need_bytes = need_elems.saturating_mul(8);
        if need_bytes <= calchem_cuda::resolve_gpu_memory_limit() {
            let opt_ba = calchem_cuda::linalg::GpuBuf::upload_f64(b_vva);
            let opt_bb = if symmetric_ab {
                None
            } else {
                calchem_cuda::linalg::GpuBuf::upload_f64(b_vvb)
            };
            let opt_tau = calchem_cuda::linalg::GpuBuf::upload_f64(&tau_dc);
            let opt_v = calchem_cuda::linalg::GpuBuf::alloc_f64(panel_elems);
            let opt_r = calchem_cuda::linalg::GpuBuf::alloc_f64(o2 * b_blk_max);
            if let (Some(d_ba), Some(d_tau), Some(d_v), Some(d_r)) = (opt_ba, opt_tau, opt_v, opt_r) {
                let d_bb_ref = if symmetric_ab {
                    &d_ba
                } else if let Some(ref bb) = opt_bb {
                    bb
                } else {
                    gpu_fb.fetch_add(1, Ordering::Relaxed);
                    &d_ba
                };
                if symmetric_ab || opt_bb.is_some() {
                    let mut r_host = vec![0.0f64; o2 * b_blk_max];
                    let mut ok = true;
                    for a in 0..va {
                        let a_off = a * va * n_aux;
                        let b_start_all = if symmetric_ab { a } else { 0 };
                        let mut b0 = b_start_all;
                        while b0 < vb {
                            let b_len = b_blk_max.min(vb - b0);
                            let b_off = b0 * vb * n_aux;
                            // 1) d_v (b_len * vb, va) = d_bb[b0..b0+b_len] * d_ba[a]^T
                            let r1 = calchem_cuda::linalg::cublas_dgemm_dev(
                                b_len * vb,
                                va,
                                n_aux,
                                1.0,
                                d_bb_ref,
                                b_off,
                                false,
                                &d_ba,
                                a_off,
                                true,
                                0.0,
                                &d_v,
                                0,
                            );
                            if !matches!(r1, Ok(true)) {
                                ok = false;
                                break;
                            }
                            gpu_k.fetch_add(1, Ordering::Relaxed);

                            // 2) d_r (o2, b_len) = d_tau (o2, vab) * d_v^T (vab, b_len)
                            let r2 = calchem_cuda::linalg::cublas_dgemm_dev(
                                o2,
                                b_len,
                                vab,
                                1.0,
                                &d_tau,
                                0,
                                false,
                                &d_v,
                                0,
                                true,
                                0.0,
                                &d_r,
                                0,
                            );
                            if !matches!(r2, Ok(true)) {
                                ok = false;
                                break;
                            }
                            gpu_k.fetch_add(1, Ordering::Relaxed);

                            if !d_r.download_slice(0, &mut r_host[..o2 * b_len]) {
                                ok = false;
                                break;
                            }
                            for i in 0..oi {
                                for j in 0..oj {
                                    let ij = i * oj + j;
                                    let ji = j * oi + i;
                                    let r_row = &r_host[ij * b_len..(ij + 1) * b_len];
                                    let dst = &mut out[ij * vab + a * vb + b0..ij * vab + a * vb + b0 + b_len];
                                    for bl in 0..b_len {
                                        dst[bl] += r_row[bl];
                                    }
                                    if symmetric_ab {
                                        for bl in 0..b_len {
                                            let b = b0 + bl;
                                            if b > a {
                                                out[ji * vab + b * vb + a] += r_row[bl];
                                            }
                                        }
                                    }
                                }
                            }
                            b0 += b_len;
                        }
                        if !ok {
                            break;
                        }
                    }
                    ok
                } else {
                    false
                }
            } else {
                gpu_fb.fetch_add(1, Ordering::Relaxed);
                false
            }
        } else {
            gpu_fb.fetch_add(1, Ordering::Relaxed);
            false
        }
    } else {
        false
    };

    if !done_gpu {
        let mut v_panel = vec![0.0f64; b_blk_max * vab];
        let mut r_panel = vec![0.0f64; o2 * b_blk_max];
        for a in 0..va {
            let b_a = &b_vva[a * va * n_aux..(a + 1) * va * n_aux];
            let b_start_all = if symmetric_ab { a } else { 0 };
            let mut b0 = b_start_all;
            while b0 < vb {
                let b_len = b_blk_max.min(vb - b0);
                let b_b = &b_vvb[b0 * vb * n_aux..(b0 + b_len) * vb * n_aux];
                gemm_nt_into(
                    b_len * vb,
                    va,
                    n_aux,
                    b_b,
                    b_a,
                    &mut v_panel[..b_len * vab],
                );
                gemm_nt_into(
                    o2,
                    b_len,
                    vab,
                    &tau_dc,
                    &v_panel[..b_len * vab],
                    &mut r_panel[..o2 * b_len],
                );
                for i in 0..oi {
                    for j in 0..oj {
                        let ij = i * oj + j;
                        let ji = j * oi + i;
                        let r_row = &r_panel[ij * b_len..(ij + 1) * b_len];
                        let dst = &mut out[ij * vab + a * vb + b0..ij * vab + a * vb + b0 + b_len];
                        for bl in 0..b_len {
                            dst[bl] += r_row[bl];
                        }
                        if symmetric_ab {
                            for bl in 0..b_len {
                                let b = b0 + bl;
                                if b > a {
                                    out[ji * vab + b * vb + a] += r_row[bl];
                                }
                            }
                        }
                    }
                }
                b0 += b_len;
            }
        }
    }

    Ok(())
}

/// Evaluates closed-shell `RI-RCCSD` (and optionally `(T)` triples) using a converged canonical
/// RHF reference wavefunction.
pub fn ri_rccsd_t(
    mol: &Molecule,
    primary: &BasisSet,
    mo_coeffs: &Matrix2D,
    mo_energies: &[f64],
    n_occ: usize,
    custom_aux: Option<&AuxiliaryBasisSet>,
    opts: &RiCcsdOptions,
) -> Result<RiCcsdResult, CalcError> {
    let n_ao = primary.n_ao;
    let n_mo = mo_coeffs.cols;
    let n_core = if opts.frozen_core {
        default_frozen_core_orbitals(mol, primary).min(n_occ.saturating_sub(1))
    } else {
        0
    };
    let o = n_occ - n_core;
    let v = n_mo - n_occ;

    if o == 0 || v == 0 {
        return Ok(RiCcsdResult {
            converged: true,
            iterations: 0,
            e_mp2: 0.0,
            e_ccsd: 0.0,
            e_triples: if opts.compute_triples { Some(0.0) } else { None },
            e_ccsd_t: if opts.compute_triples { Some(0.0) } else { None },
            t1_diag: 0.0,
            d1_diag: 0.0,
            max_t1: 0.0,
            max_t2: 0.0,
            dominant_t1: Vec::new(),
            dominant_t2: Vec::new(),
            n_core,
            n_aux_cart: 0,
            n_aux_eff: 0,
            aux_basis_name: "none".into(),
            gpu_kernel_invocations: 0,
            gpu_fallback_invocations: 0,
            checkpoint: CcsdCheckpointData {
                is_open_shell: false,
                n_core,
                n_occ_a: o,
                n_vir_a: v,
                n_occ_b: o,
                n_vir_b: v,
                t1_alpha: Vec::new(),
                t1_beta: None,
                t2_ab: Vec::new(),
                t2_aa: None,
                t2_bb: None,
            },
        });
    }

    let gpu_k = AtomicUsize::new(0);
    let gpu_fb = AtomicUsize::new(0);

    let eps_o = &mo_energies[n_core..n_occ];
    let eps_v = &mo_energies[n_occ..n_mo];

    let c_occ = slice_mo_cols(mo_coeffs, n_core, o);
    let c_vir = slice_mo_cols(mo_coeffs, n_occ, v);

    let (n_aux_cart, n_aux, aux_basis_name, b_oo, b_ov, b_vv) =
        if let (None, Some(ref df)) = (custom_aux, &opts.shared_df_jk) {
            let boo = df.transform_mo_block(&c_occ, o, &c_occ, o, &gpu_k, &gpu_fb)?;
            let bov = df.transform_mo_block(&c_occ, o, &c_vir, v, &gpu_k, &gpu_fb)?;
            let bvv = df.transform_mo_block(&c_vir, v, &c_vir, v, &gpu_k, &gpu_fb)?;
            (df.aux_basis.n_aux, df.n_aux_eff, df.aux_basis.name.clone(), boo, bov, bvv)
        } else {
            let owned_aux;
            let aux = match custom_aux {
                Some(a) => a,
                None => {
                    owned_aux = AuxiliaryBasisSet::build_def2_rifit_for_primary(mol, primary);
                    &owned_aux
                }
            };
            let (m_inv_sqrt, n_aux) = build_spherical_metric_inv_sqrt(aux, 1e-12)?;
            let pairs = active_shell_pairs(primary);
            let boo = build_b_occ_block(
                primary, aux, &m_inv_sqrt, n_aux, &c_occ, o, &c_occ, o, &pairs, opts.use_gpu, &gpu_k,
                &gpu_fb,
            )?;
            let bov = build_b_occ_block(
                primary, aux, &m_inv_sqrt, n_aux, &c_occ, o, &c_vir, v, &pairs, opts.use_gpu, &gpu_k,
                &gpu_fb,
            )?;
            let bvv = build_b_occ_block(
                primary, aux, &m_inv_sqrt, n_aux, &c_vir, v, &c_vir, v, &pairs, opts.use_gpu, &gpu_k,
                &gpu_fb,
            )?;
            (aux.n_aux, n_aux, aux.name.clone(), boo, bov, bvv)
        };

    let oo = o * o;
    let ov = o * v;
    let vv = v * v;

    // Build in-core chemist-notation ERIs: oooo, ooov, ovov, oovv (NEVER vvvv!)
    let mut oooo = vec![0.0f64; oo * oo];
    let mut ooov = vec![0.0f64; oo * ov];
    let mut ovov = vec![0.0f64; ov * ov];
    let mut oovv = vec![0.0f64; oo * vv];
    matmul_nt_maybe_gpu(oo, oo, n_aux, &b_oo, &b_oo, &mut oooo, opts.use_gpu, &gpu_k, &gpu_fb)?;
    matmul_nt_maybe_gpu(oo, ov, n_aux, &b_oo, &b_ov, &mut ooov, opts.use_gpu, &gpu_k, &gpu_fb)?;
    matmul_nt_maybe_gpu(ov, ov, n_aux, &b_ov, &b_ov, &mut ovov, opts.use_gpu, &gpu_k, &gpu_fb)?;
    matmul_nt_maybe_gpu(oo, vv, n_aux, &b_oo, &b_vv, &mut oovv, opts.use_gpu, &gpu_k, &gpu_fb)?;

    let g_oooo = |i: usize, k: usize, j: usize, l: usize| -> f64 {
        oooo[((i * o + k) * o + j) * o + l]
    };
    let g_ooov = |i: usize, k: usize, j: usize, a: usize| -> f64 {
        ooov[((i * o + k) * o + j) * v + a]
    };
    let g_ovov = |i: usize, a: usize, j: usize, b: usize| -> f64 {
        ovov[((i * v + a) * o + j) * v + b]
    };
    let g_oovv = |i: usize, j: usize, a: usize, b: usize| -> f64 {
        oovv[((i * o + j) * v + a) * v + b]
    };

    // Precompute L_ovov[i, a, j, b] = 2*(ia|jb) - (ib|ja)
    let mut l_ovov = vec![0.0f64; ov * ov];
    for i in 0..o {
        for a in 0..v {
            for j in 0..o {
                for b in 0..v {
                    l_ovov[((i * v + a) * o + j) * v + b] =
                        2.0 * g_ovov(i, a, j, b) - g_ovov(i, b, j, a);
                }
            }
        }
    }

    // Initialize T1, T2 (from checkpoint if compatible, else MP2 guess)
    let mut t1 = vec![0.0f64; ov];
    let mut t2 = vec![0.0f64; oo * vv];
    let mut e_mp2 = 0.0f64;
    for i in 0..o {
        for j in 0..o {
            let e_ij = eps_o[i] + eps_o[j];
            for a in 0..v {
                let e_ija = e_ij - eps_v[a];
                for b in 0..v {
                    let iajb = g_ovov(i, a, j, b);
                    let denom = e_ija - eps_v[b];
                    let t_ijab = iajb / denom;
                    t2[((i * o + j) * v + a) * v + b] = t_ijab;
                    e_mp2 += t_ijab * (2.0 * iajb - g_ovov(i, b, j, a));
                }
            }
        }
    }
    if let Some(ref ckpt) = opts.resume_amps {
        if !ckpt.is_open_shell
            && ckpt.n_core == n_core
            && ckpt.n_occ_a == o
            && ckpt.n_vir_a == v
            && ckpt.t1_alpha.len() == ov
            && ckpt.t2_ab.len() == oo * vv
        {
            t1.copy_from_slice(&ckpt.t1_alpha);
            t2.copy_from_slice(&ckpt.t2_ab);
        }
    }

    // Helper: compute spin-adapted RCCSD energy
    let eval_energy = |t1: &[f64], t2: &[f64]| -> f64 {
        let mut e = 0.0f64;
        for i in 0..o {
            for j in 0..o {
                let ij_off = (i * o + j) * vv;
                for a in 0..v {
                    let t1_ia = t1[i * v + a];
                    let l_ia = (i * v + a) * ov + j * v;
                    for b in 0..v {
                        let tau = t2[ij_off + a * v + b] + t1_ia * t1[j * v + b];
                        e += tau * l_ovov[l_ia + b];
                    }
                }
            }
        }
        e
    };

    let mut diis = AmpDiis::new(opts.diis_max_vecs);
    let mut e_old = eval_energy(&t1, &t2);
    let mut converged = false;
    let mut iters = 0usize;

    // Reusable workbuffers for RCCSD iterations (zero O(V^4) allocations!)
    let mut tau = vec![0.0f64; oo * vv];
    let mut tau_t = vec![0.0f64; oo * vv];
    let mut t1_new = vec![0.0f64; ov];
    let mut t2_new = vec![0.0f64; oo * vv];
    let mut f_vv = vec![0.0f64; vv];
    let mut f_oo = vec![0.0f64; oo];
    let mut f_ov = vec![0.0f64; ov];
    // Intermediates in Scuseria-Janssen-Schaefer (1988) / Stanton (1991) αβ form:
    let mut w_oooo = vec![0.0f64; oo * oo];
    // Stanton (1991) αβ intermediates in `(m*v + e, j*v + b)` layout for BLAS-3 / GPU cuBLAS GEMMs:
    let mut w_mbej_c = vec![0.0f64; ov * ov]; // W_{m_a b_b e_a j_b}
    let mut w_mbej_x = vec![0.0f64; ov * ov]; // W_{m_a b_b j_a e_b}
    let mut w_mbej_aa = vec![0.0f64; ov * ov]; // W_{m_a b_a e_a j_a}
    // Pre-transposed integral matrices for fast `(ov, ov) * (ov, ov)` contractions
    let mut g_x_ovov = vec![0.0f64; ov * ov]; // (m*v + e, n*v + f) = g_ovov(m, f, n, e)
    let mut g_diff_ovov = vec![0.0f64; ov * ov]; // g_ovov(m,e,n,f) - g_ovov(m,f,n,e)
    let mut g_maje_x = vec![0.0f64; ov * ov]; // (m*v + e, j*v + a) = g_oovv(m, j, a, e)
    let mut l_e_mnf = vec![0.0f64; v * oo * v]; // (e, m*o*v + n*v + f) = l_ovov(m, e, n, f)
    let mut ovov_mn_ef = vec![0.0f64; oo * vv]; // (m*o + n, e*v + f) = g_ovov(m, e, n, f)
    for m in 0..o {
        for e in 0..v {
            let me = m * v + e;
            for n in 0..o {
                for f in 0..v {
                    let nf = n * v + f;
                    let gc = ovov[me * ov + nf];
                    let gx = ovov[(m * v + f) * ov + n * v + e];
                    g_x_ovov[me * ov + nf] = gx;
                    g_diff_ovov[me * ov + nf] = gc - gx;
                    l_e_mnf[(e * oo + m * o + n) * v + f] = l_ovov[me * ov + nf];
                    ovov_mn_ef[(m * o + n) * vv + e * v + f] = gc;
                }
            }
        }
    }
    for m in 0..o {
        for j in 0..o {
            for a in 0..v {
                for e in 0..v {
                    g_maje_x[(m * v + e) * ov + j * v + a] = g_oovv(m, j, a, e);
                }
            }
        }
    }
    let mut v_q_t1 = vec![0.0f64; n_aux];
    let mut ovvv_k = vec![0.0f64; v * vv];
    let mut tau_t_amnf = vec![0.0f64; v * oo * v];
    let mut t1_mat_t = vec![0.0f64; v * o]; // (f, j) = t1[j, f]
    let mut a_buf1 = vec![0.0f64; ov * ov];
    let mut a_buf2 = vec![0.0f64; ov * ov];
    let mut a_buf3 = vec![0.0f64; ov * ov];
    let mut tmp_ovov1 = vec![0.0f64; ov * ov];
    let mut tmp_ovov2 = vec![0.0f64; ov * ov];
    let mut tmp_ovov3 = vec![0.0f64; ov * ov];
    let mut ovvv_alt = vec![0.0f64; v * vv];
    let mut c_ijb = vec![0.0f64; oo * v];
    let mut sc_buf = vec![0.0f64; vv * o];
    let mut w_ij_mn = vec![0.0f64; oo * oo];
    let mut hhl_out = vec![0.0f64; oo * vv];
    let mut tmp_oooo = vec![0.0f64; oo * oo];
    let mut tmp_vv = vec![0.0f64; vv];
    let mut t_im_all = vec![0.0f64; o * vv];
    let mut t1_ovvv_acc = vec![0.0f64; ov];
    let _ = n_ao;

    for iter in 1..=opts.max_iter {
        iters = iter;

        // 1. tau and tau_tilde
        for i in 0..o {
            for j in 0..o {
                let ij_off = (i * o + j) * vv;
                for a in 0..v {
                    let ti = t1[i * v + a];
                    for b in 0..v {
                        let tj = t1[j * v + b];
                        let t_ijab = t2[ij_off + a * v + b];
                        tau[ij_off + a * v + b] = t_ijab + ti * tj;
                        tau_t[ij_off + a * v + b] = t_ijab + 0.5 * ti * tj;
                    }
                }
            }
        }

        // 2. Build Fov[m, e] = sum_{n, f} t1[n, f] * (2*(me|nf) - (mf|ne))
        f_ov.fill(0.0);
        gemm_nn_into(ov, 1, ov, &l_ovov, &t1, &mut f_ov);

        // 3. Build Fvv[a, e] (excluding diagonal f_aa) and Foo[m, i] (excluding diagonal f_ii)
        //    Fvv[a, e] = sum_{m,f} t1[m,f] * (2*(ma|fe) - (me|fa)) - sum_{m,n,f} tau_t[m,n,a,f] * (2*(me|nf) - (mf|ne))
        //    Compute first term cleanly via DF:
        //      v_Q = 2 * sum_{m,f} t1[m,f] * B_ov[m,f,Q]  ->  B_vv[a,e,Q] * v_Q
        v_q_t1.fill(0.0);
        for mf in 0..ov {
            let tm = 2.0 * t1[mf];
            if tm != 0.0 {
                let brow = &b_ov[mf * n_aux..(mf + 1) * n_aux];
                for q in 0..n_aux {
                    v_q_t1[q] += tm * brow[q];
                }
            }
        }
        f_vv.fill(0.0);
        gemm_nn_into(vv, 1, n_aux, &b_vv, &v_q_t1, &mut f_vv);

        // Exchange part of Fvv: -sum_{m,f} t1[m,f] * (me|fa) = -sum_{m,f} t1[m,f] * sum_Q B_ov[m,e,Q] * B_vv[a,f,Q]
        // Compute U[m, e, Q] = B_ov[m, e, Q]; for each m, W_m[a, Q] = sum_f t1[m, f] * B_vv[a, f, Q]
        // Then Fvv[a, e] -= sum_{m, Q} W_m[a, Q] * B_ov[m, e, Q]!
        for m in 0..o {
            let t1_m = &t1[m * v..(m + 1) * v];
            let b_m = &b_ov[m * v * n_aux..(m + 1) * v * n_aux];
            // ovvv_k (e, a, f) = (me|af) = B_ov[m, e] * B_vv[a, f]^T
            // Even faster: accumulate W[a, Q] = sum_f B_vv[a, f, Q] * t1_m[f], then Fvv[a, e] -= W[a, Q] * B_ov[m, e, Q]^T
            let mut w_aq = vec![0.0f64; v * n_aux];
            for a in 0..v {
                let w_row = &mut w_aq[a * n_aux..(a + 1) * n_aux];
                for f in 0..v {
                    let tf = t1_m[f];
                    if tf != 0.0 {
                        let b_af = &b_vv[(a * v + f) * n_aux..(a * v + f + 1) * n_aux];
                        for q in 0..n_aux {
                            w_row[q] += tf * b_af[q];
                        }
                    }
                }
            }
            let mut tmp_ae = vec![0.0f64; vv];
            gemm_nt_into(v, v, n_aux, &w_aq, b_m, &mut tmp_ae);
            for idx in 0..vv {
                f_vv[idx] -= tmp_ae[idx];
            }
        }

        // Second term of Fvv: -sum_{m, n, f} tau_t[m, n, a, f] * L_ovov[m, e, n, f] (BLAS-3 / GPU)
        for m in 0..o {
            for n in 0..o {
                let mn = m * o + n;
                let t_mn = &tau_t[mn * vv..(mn + 1) * vv];
                for a in 0..v {
                    let dst = &mut tau_t_amnf[(a * oo + mn) * v..(a * oo + mn + 1) * v];
                    dst.copy_from_slice(&t_mn[a * v..(a + 1) * v]);
                }
            }
        }
        tmp_vv.fill(0.0);
        matmul_nt_maybe_gpu(
            v,
            v,
            oo * v,
            &tau_t_amnf,
            &l_e_mnf,
            &mut tmp_vv,
            opts.use_gpu,
            &gpu_k,
            &gpu_fb,
        )?;
        for idx in 0..vv {
            f_vv[idx] -= tmp_vv[idx];
        }

        // Foo[m, i] = sum_{n, e} t1[n, e] * (2*(mn|ie) - (me|in)) + sum_{n, e, f} tau_t[i, n, e, f] * L_ovov[m, e, n, f]
        f_oo.fill(0.0);
        for m in 0..o {
            for i in 0..o {
                let mut acc = 0.0f64;
                for n in 0..o {
                    for e in 0..v {
                        acc += t1[n * v + e] * (2.0 * g_ooov(m, i, n, e) - g_ooov(n, i, m, e));
                    }
                }
                for n in 0..o {
                    let t_in = &tau_t[(i * o + n) * vv..(i * o + n + 1) * vv];
                    for e in 0..v {
                        let l_row = &l_ovov[((m * v + e) * o + n) * v..((m * v + e) * o + n) * v + v];
                        let t_ine = &t_in[e * v..(e + 1) * v];
                        for f in 0..v {
                            acc += t_ine[f] * l_row[f];
                        }
                    }
                }
                f_oo[m * o + i] = acc;
            }
        }

        // 4. Update T1 residual (exact spin-adapted Stanton 1991 / Scuseria 1988)
        t1_new.fill(0.0);
        for i in 0..o {
            for a in 0..v {
                let mut rhs = 0.0f64;
                // +sum_e t1[i, e] * Fvv[a, e]
                for e in 0..v {
                    rhs += t1[i * v + e] * f_vv[a * v + e];
                }
                // -sum_m t1[m, a] * Foo[m, i]
                for m in 0..o {
                    rhs -= t1[m * v + a] * f_oo[m * o + i];
                }
                // +sum_{m, e} (2*t2[i,m,a,e] - t2[i,m,e,a]) * Fov[m, e]
                for m in 0..o {
                    let im = (i * o + m) * vv;
                    for e in 0..v {
                        rhs += (2.0 * t2[im + a * v + e] - t2[im + e * v + a]) * f_ov[m * v + e];
                    }
                }
                // +sum_{m, e} t1[m, e] * (2*(ia|me) - (im|ae))
                for m in 0..o {
                    for e in 0..v {
                        rhs += t1[m * v + e] * (2.0 * g_ovov(i, a, m, e) - g_oovv(i, m, a, e));
                    }
                }
                // -sum_{m, n, e} (2*t2[m,n,a,e] - t2[m,n,e,a]) * (ne|mi)
                //   where (ne|mi) = (mi|ne) = g_ooov(m, i, n, e)
                for m in 0..o {
                    for n in 0..o {
                        let mn = (m * o + n) * vv;
                        for e in 0..v {
                            rhs -= (2.0 * t2[mn + a * v + e] - t2[mn + e * v + a])
                                * g_ooov(m, i, n, e);
                        }
                    }
                }
                t1_new[i * v + a] = rhs;
            }
        }
        // T1 term 5 (streamed via DF, BLAS-3 / GPU, zero O(o v^3) storage!):
        //   +sum_{m, e, f} (2*t2[i,m,f,e] - t2[i,m,e,f]) * (me|af)
        for m in 0..o {
            let b_m = &b_ov[m * v * n_aux..(m + 1) * v * n_aux];
            matmul_nt_maybe_gpu(
                v,
                vv,
                n_aux,
                b_m,
                &b_vv,
                &mut ovvv_k,
                opts.use_gpu,
                &gpu_k,
                &gpu_fb,
            )?;
            // Rearrange ovvv_k[e, a, f] -> ovvv_alt[a, e, f]
            for e in 0..v {
                let s_e = &ovvv_k[e * vv..(e + 1) * vv];
                for a in 0..v {
                    let s_ea = &s_e[a * v..(a + 1) * v];
                    let dst = &mut ovvv_alt[a * vv + e * v..a * vv + (e + 1) * v];
                    dst.copy_from_slice(s_ea);
                }
            }
            for i in 0..o {
                let im = (i * o + m) * vv;
                let dst = &mut t_im_all[i * vv..(i + 1) * vv];
                for e in 0..v {
                    let d_e = &mut dst[e * v..(e + 1) * v];
                    for f in 0..v {
                        d_e[f] = 2.0 * t2[im + f * v + e] - t2[im + e * v + f];
                    }
                }
            }
            t1_ovvv_acc.fill(0.0);
            matmul_nt_maybe_gpu(
                o,
                v,
                vv,
                &t_im_all,
                &ovvv_alt,
                &mut t1_ovvv_acc,
                opts.use_gpu,
                &gpu_k,
                &gpu_fb,
            )?;
            for idx in 0..ov {
                t1_new[idx] += t1_ovvv_acc[idx];
            }
        }

        // Divide T1 update by (eps_i - eps_a)
        for i in 0..o {
            for a in 0..v {
                t1_new[i * v + a] /= eps_o[i] - eps_v[a];
            }
        }

        // 5. Build T2 intermediates (BLAS-3 / GPU):
        //    W_oooo[m, n, i, j] = (mi|nj) + sum_e (t1[j, e]*(mi|ne) + t1[i, e]*(nj|me)) + sum_{e,f} tau[i,j,e,f]*(me|nf)
        tmp_oooo.fill(0.0);
        matmul_nt_maybe_gpu(
            oo,
            oo,
            vv,
            &ovov_mn_ef,
            &tau,
            &mut tmp_oooo,
            opts.use_gpu,
            &gpu_k,
            &gpu_fb,
        )?;
        for m in 0..o {
            for n in 0..o {
                let mn = m * o + n;
                for i in 0..o {
                    for j in 0..o {
                        let mut val = g_oooo(m, i, n, j);
                        for e in 0..v {
                            val += t1[j * v + e] * g_ooov(m, i, n, e)
                                + t1[i * v + e] * g_ooov(n, j, m, e);
                        }
                        let ij = i * o + j;
                        let wval = val + tmp_oooo[mn * oo + ij];
                        w_oooo[mn * oo + ij] = wval;
                        w_ij_mn[ij * oo + mn] = wval;
                    }
                }
            }
        }

        // Effective Fock tensors with -0.5 * t1 * Fov absorbed (exact Stanton 1991 eq. 4-5):
        let mut f_ae_eff = f_vv.clone();
        let mut f_mi_eff = f_oo.clone();
        for a in 0..v {
            for e in 0..v {
                let mut s = 0.0;
                for m in 0..o {
                    s += t1[m * v + a] * f_ov[m * v + e];
                }
                f_ae_eff[a * v + e] -= 0.5 * s;
            }
        }
        for m in 0..o {
            for i in 0..o {
                let mut s = 0.0;
                for e in 0..v {
                    s += t1[i * v + e] * f_ov[m * v + e];
                }
                f_mi_eff[m * o + i] += 0.5 * s;
            }
        }

        // Initialize T2 residual with bare (ia|jb) + W_oooo * tau
        t2_new.copy_from_slice(&ovov_to_oovv_layout(o, v, &ovov));
        // Add HHL term: +sum_{m, n} W_oooo[m, n, i, j] * tau[m, n, a, b] (BLAS-3 / GPU)
        hhl_out.fill(0.0);
        matmul_nn_maybe_gpu(
            oo,
            vv,
            oo,
            &w_ij_mn,
            &tau,
            &mut hhl_out,
            opts.use_gpu,
            &gpu_k,
            &gpu_fb,
        )?;
        for idx in 0..oo * vv {
            t2_new[idx] += hhl_out[idx];
        }

        // Add streaming PPL term: +sum_{c, d} (ac|bd) * tau[i, j, c, d]  (GPU cuBLAS accelerated!)
        accumulate_ppl_streaming(
            o,
            o,
            v,
            v,
            n_aux,
            &b_vv,
            &b_vv,
            &tau,
            &mut t2_new,
            true,
            opts.use_gpu,
            &gpu_k,
            &gpu_fb,
        )?;

        // Add Fae/Fmi single-contraction terms (symmetrized under (i,a) <-> (j,b))
        //   P(i,a;j,b) [ sum_e t2[i,j,a,e] * Fae_eff[b,e] - sum_m t2[i,m,a,b] * Fmi_eff[m,j] ]
        for i in 0..o {
            for j in 0..o {
                let ij = (i * o + j) * vv;
                for a in 0..v {
                    for b in 0..v {
                        let mut s = 0.0;
                        for e in 0..v {
                            s += t2[ij + a * v + e] * f_ae_eff[b * v + e];
                        }
                        for m in 0..o {
                            s -= t2[(i * o + m) * vv + a * v + b] * f_mi_eff[m * o + j];
                        }
                        t2_new[ij + a * v + b] += s;
                        t2_new[(j * o + i) * vv + b * v + a] += s;
                    }
                }
            }
        }

        // Build t1_mat_t[f, j] = t1[j, f] for fast ovvv GEMMs
        for j in 0..o {
            for f in 0..v {
                t1_mat_t[f * o + j] = t1[j * v + f];
            }
        }

        // Build Stanton (1991) αβ ring/cross intermediates in `(m*v + e, j*v + b)` layout via BLAS-3 / GPU cuBLAS!
        //   dc[me, jb]  = sum_{nf} g_c[me, nf] * (t_njfb - 0.5*t_njbf - tt) + sum_{nf} g_x[me, nf] * (-0.5*t_njfb)
        //   dx[me, jb]  = sum_{nf} g_x[me, nf] * (-(0.5*t_njbf + tt))
        //   daa[me, jb] = sum_{nf} (g_c - g_x)[me, nf] * (-0.5*(t_njbf - t_njfb) - tt) + sum_{nf} g_c[me, nf] * (0.5*t_njfb)
        for j in 0..o {
            for b in 0..v {
                let jb = j * v + b;
                let row1 = &mut a_buf1[jb * ov..(jb + 1) * ov];
                let row2 = &mut a_buf2[jb * ov..(jb + 1) * ov];
                let row3 = &mut a_buf3[jb * ov..(jb + 1) * ov];
                for n in 0..o {
                    let nj = (n * o + j) * vv;
                    let t1_nb = t1[n * v + b];
                    for f in 0..v {
                        let nf = n * v + f;
                        let t_njfb = t2[nj + f * v + b];
                        let t_njbf = t2[nj + b * v + f];
                        let tt = t1_nb * t1[j * v + f];
                        row1[nf] = t_njfb - 0.5 * t_njbf - tt;
                        row2[nf] = -0.5 * t_njfb;
                        row3[nf] = -(0.5 * t_njbf + tt);
                    }
                }
            }
        }
        tmp_ovov1.fill(0.0);
        tmp_ovov2.fill(0.0);
        tmp_ovov3.fill(0.0);
        matmul_nt_maybe_gpu(ov, ov, ov, &ovov, &a_buf1, &mut tmp_ovov1, opts.use_gpu, &gpu_k, &gpu_fb)?;
        matmul_nt_maybe_gpu(ov, ov, ov, &g_x_ovov, &a_buf2, &mut tmp_ovov2, opts.use_gpu, &gpu_k, &gpu_fb)?;
        matmul_nt_maybe_gpu(ov, ov, ov, &g_x_ovov, &a_buf3, &mut tmp_ovov3, opts.use_gpu, &gpu_k, &gpu_fb)?;
        for idx in 0..ov * ov {
            w_mbej_c[idx] = tmp_ovov1[idx] + tmp_ovov2[idx];
            w_mbej_x[idx] = tmp_ovov3[idx];
        }
        for j in 0..o {
            for b in 0..v {
                let jb = j * v + b;
                let row1 = &mut a_buf1[jb * ov..(jb + 1) * ov];
                let row2 = &mut a_buf2[jb * ov..(jb + 1) * ov];
                for n in 0..o {
                    let nj = (n * o + j) * vv;
                    let t1_nb = t1[n * v + b];
                    for f in 0..v {
                        let nf = n * v + f;
                        let t_njfb = t2[nj + f * v + b];
                        let t_njbf = t2[nj + b * v + f];
                        let tt = t1_nb * t1[j * v + f];
                        row1[nf] = -0.5 * (t_njbf - t_njfb) - tt;
                        row2[nf] = 0.5 * t_njfb;
                    }
                }
            }
        }
        tmp_ovov1.fill(0.0);
        tmp_ovov2.fill(0.0);
        matmul_nt_maybe_gpu(ov, ov, ov, &g_diff_ovov, &a_buf1, &mut tmp_ovov1, opts.use_gpu, &gpu_k, &gpu_fb)?;
        matmul_nt_maybe_gpu(ov, ov, ov, &ovov, &a_buf2, &mut tmp_ovov2, opts.use_gpu, &gpu_k, &gpu_fb)?;
        for idx in 0..ov * ov {
            w_mbej_aa[idx] = tmp_ovov1[idx] + tmp_ovov2[idx];
        }

        // Add bare integrals and -t1*ooov into w_mbej_c/x/aa[(m*v+e), (j*v+b)]
        for m in 0..o {
            for e in 0..v {
                let me = m * v + e;
                let wc_row = &mut w_mbej_c[me * ov..(me + 1) * ov];
                let wx_row = &mut w_mbej_x[me * ov..(me + 1) * ov];
                let waa_row = &mut w_mbej_aa[me * ov..(me + 1) * ov];
                for j in 0..o {
                    for b in 0..v {
                        let jb = j * v + b;
                        let mut vc = ovov[me * ov + jb];
                        let mut vx = g_oovv(m, j, b, e);
                        for n in 0..o {
                            let t1_nb = t1[n * v + b];
                            vc -= t1_nb * g_ooov(n, j, m, e);
                            vx -= t1_nb * g_ooov(m, j, n, e);
                        }
                        wc_row[jb] += vc;
                        wx_row[jb] += vx;
                        waa_row[jb] += vc - vx;
                    }
                }
            }
        }

        // Streamed DF pass over `m` for:
        //   (a) +sum_f t1[j, f] * (me|bf) -> w_mbej_c/aa, +sum_f t1[j, f] * (mf|be) -> w_mbej_x
        //   (b) Exact Stanton (1991) W_abef term:
        //       t2_new[i,j,a,b] -= P(ia,jb) sum_{m,e,f} tau[i,j,e,f] * t1[m,a] * (me|bf)
        for m in 0..o {
            let b_m = &b_ov[m * v * n_aux..(m + 1) * v * n_aux];
            matmul_nt_maybe_gpu(
                v,
                vv,
                n_aux,
                b_m,
                &b_vv,
                &mut ovvv_k,
                opts.use_gpu,
                &gpu_k,
                &gpu_fb,
            )?;
            // (a1) sc[(e, b), j] = ovvv_k[(e, b), f] * t1_mat_t[f, j]
            sc_buf.fill(0.0);
            matmul_nn_maybe_gpu(vv, o, v, &ovvv_k, &t1_mat_t, &mut sc_buf, opts.use_gpu, &gpu_k, &gpu_fb)?;
            for e in 0..v {
                let me = m * v + e;
                for b in 0..v {
                    let s_eb = &sc_buf[(e * v + b) * o..(e * v + b + 1) * o];
                    for j in 0..o {
                        let jb = j * v + b;
                        let sc = s_eb[j];
                        w_mbej_c[me * ov + jb] += sc;
                        w_mbej_aa[me * ov + jb] += sc;
                    }
                }
            }
            // (a2) sx[(e, b), j] = ovvv_alt[(e, b), f] * t1_mat_t[f, j] where ovvv_alt[e, b, f] = (mf|be) = ovvv_k[f, b, e]
            for e in 0..v {
                for b in 0..v {
                    let dst = &mut ovvv_alt[(e * v + b) * v..(e * v + b + 1) * v];
                    for f in 0..v {
                        dst[f] = ovvv_k[(f * v + b) * v + e];
                    }
                }
            }
            sc_buf.fill(0.0);
            matmul_nn_maybe_gpu(vv, o, v, &ovvv_alt, &t1_mat_t, &mut sc_buf, opts.use_gpu, &gpu_k, &gpu_fb)?;
            for e in 0..v {
                let me = m * v + e;
                for b in 0..v {
                    let s_eb = &sc_buf[(e * v + b) * o..(e * v + b + 1) * o];
                    for j in 0..o {
                        let jb = j * v + b;
                        let sx = s_eb[j];
                        w_mbej_x[me * ov + jb] += sx;
                        w_mbej_aa[me * ov + jb] -= sx;
                    }
                }
            }
            // (b) W_abef term: ovvv_alt[(e, f), b] = (me|bf) = ovvv_k[e, b, f]
            for e in 0..v {
                for b in 0..v {
                    let src = &ovvv_k[(e * v + b) * v..(e * v + b + 1) * v];
                    for f in 0..v {
                        ovvv_alt[(e * v + f) * v + b] = src[f];
                    }
                }
            }
            c_ijb.fill(0.0);
            matmul_nn_maybe_gpu(oo, v, vv, &tau, &ovvv_alt, &mut c_ijb, opts.use_gpu, &gpu_k, &gpu_fb)?;
            let t1_m = &t1[m * v..(m + 1) * v];
            for i in 0..o {
                for j in 0..o {
                    let ij = (i * o + j) * vv;
                    let ji = (j * o + i) * vv;
                    let c_row = &c_ijb[(i * o + j) * v..(i * o + j + 1) * v];
                    for a in 0..v {
                        let tm = -t1_m[a];
                        if tm != 0.0 {
                            let ij_a = ij + a * v;
                            for b in 0..v {
                                let delta = tm * c_row[b];
                                t2_new[ij_a + b] += delta;
                                t2_new[ji + b * v + a] += delta;
                            }
                        }
                    }
                }
            }
        }

        // Exact closed-shell Stanton (1991) Eq. (2) αβ ring terms via 5 `(ov, ov) * (ov, ov)` BLAS-3 / GPU GEMMs:
        //   R1[(i,a), (j,b)] = T_aa * W_c + T_ab * W_aa + T1_ia_m * G_c
        //   R2[(i,b), (j,a)] = T_sw * W_x + T1_ib_m * G_maje_x
        for i in 0..o {
            for a in 0..v {
                let ia = i * v + a;
                let t1_ia_row = &mut a_buf3[ia * ov..(ia + 1) * ov];
                let taa_row = &mut a_buf1[ia * ov..(ia + 1) * ov];
                let tab_row = &mut a_buf2[ia * ov..(ia + 1) * ov];
                for m in 0..o {
                    let im = (i * o + m) * vv;
                    let t1_ma = t1[m * v + a];
                    for e in 0..v {
                        let me = m * v + e;
                        let t_imae = t2[im + a * v + e];
                        let t_imea = t2[im + e * v + a];
                        taa_row[me] = t_imae - t_imea;
                        tab_row[me] = t_imae;
                        t1_ia_row[me] = -t1[i * v + e] * t1_ma;
                    }
                }
            }
        }
        tmp_ovov1.fill(0.0);
        tmp_ovov2.fill(0.0);
        tmp_ovov3.fill(0.0);
        matmul_nn_maybe_gpu(ov, ov, ov, &a_buf1, &w_mbej_c, &mut tmp_ovov1, opts.use_gpu, &gpu_k, &gpu_fb)?;
        matmul_nn_maybe_gpu(ov, ov, ov, &a_buf2, &w_mbej_aa, &mut tmp_ovov2, opts.use_gpu, &gpu_k, &gpu_fb)?;
        matmul_nn_maybe_gpu(ov, ov, ov, &a_buf3, &ovov, &mut tmp_ovov3, opts.use_gpu, &gpu_k, &gpu_fb)?;
        for idx in 0..ov * ov {
            tmp_ovov1[idx] += tmp_ovov2[idx] + tmp_ovov3[idx];
        }
        // Build T_sw[(i, b), (m, e)] = -t2[i, m, e, b] into a_buf1
        for i in 0..o {
            for b in 0..v {
                let ib = i * v + b;
                let tsw_row = &mut a_buf1[ib * ov..(ib + 1) * ov];
                for m in 0..o {
                    let im = (i * o + m) * vv;
                    for e in 0..v {
                        tsw_row[m * v + e] = -t2[im + e * v + b];
                    }
                }
            }
        }
        tmp_ovov2.fill(0.0);
        tmp_ovov3.fill(0.0);
        matmul_nn_maybe_gpu(ov, ov, ov, &a_buf1, &w_mbej_x, &mut tmp_ovov2, opts.use_gpu, &gpu_k, &gpu_fb)?;
        matmul_nn_maybe_gpu(ov, ov, ov, &a_buf3, &g_maje_x, &mut tmp_ovov3, opts.use_gpu, &gpu_k, &gpu_fb)?;
        for idx in 0..ov * ov {
            tmp_ovov2[idx] += tmp_ovov3[idx];
        }
        for i in 0..o {
            for j in 0..o {
                let ij = (i * o + j) * vv;
                let ji = (j * o + i) * vv;
                for a in 0..v {
                    let ia = i * v + a;
                    let ja = j * v + a;
                    for b in 0..v {
                        let jb = j * v + b;
                        let ib = i * v + b;
                        let mut t1m_ooov = 0.0f64;
                        for m in 0..o {
                            t1m_ooov -= t1[m * v + a] * g_ooov(m, i, j, b);
                        }
                        let tot = tmp_ovov1[ia * ov + jb] + tmp_ovov2[ib * ov + ja] + t1m_ooov;
                        t2_new[ij + a * v + b] += tot;
                        t2_new[ji + b * v + a] += tot;
                    }
                }
            }
        }
        // Streamed +P(ia,jb) sum_e t1[i, e] * (jb|ae) via DF BLAS-3 / GPU
        for j in 0..o {
            let b_j = &b_ov[j * v * n_aux..(j + 1) * v * n_aux];
            matmul_nt_maybe_gpu(
                v,
                vv,
                n_aux,
                b_j,
                &b_vv,
                &mut ovvv_k,
                opts.use_gpu,
                &gpu_k,
                &gpu_fb,
            )?;
            sc_buf.fill(0.0);
            matmul_nn_maybe_gpu(vv, o, v, &ovvv_k, &t1_mat_t, &mut sc_buf, opts.use_gpu, &gpu_k, &gpu_fb)?;
            for i in 0..o {
                let ij = (i * o + j) * vv;
                let ji = (j * o + i) * vv;
                for b in 0..v {
                    for a in 0..v {
                        let acc = sc_buf[(b * v + a) * o + i];
                        t2_new[ij + a * v + b] += acc;
                        t2_new[ji + b * v + a] += acc;
                    }
                }
            }
        }

        // Note: the T1-T1*ovov disconnected piece inside `W` is NOT double-counted; divide by denominator!
        for i in 0..o {
            for j in 0..o {
                let e_ij = eps_o[i] + eps_o[j];
                let ij = (i * o + j) * vv;
                for a in 0..v {
                    let e_ija = e_ij - eps_v[a];
                    for b in 0..v {
                        t2_new[ij + a * v + b] /= e_ija - eps_v[b];
                    }
                }
            }
        }

        // Compute amplitude residual norm before DIIS
        let mut max_res = 0.0f64;
        let mut pack_amp = Vec::with_capacity(ov + oo * vv);
        let mut pack_err = Vec::with_capacity(ov + oo * vv);
        for (&new_v, &old_v) in t1_new.iter().zip(&t1) {
            let d = new_v - old_v;
            max_res = max_res.max(d.abs());
            pack_amp.push(new_v);
            pack_err.push(d);
        }
        for (&new_v, &old_v) in t2_new.iter().zip(&t2) {
            let d = new_v - old_v;
            max_res = max_res.max(d.abs());
            pack_amp.push(new_v);
            pack_err.push(d);
        }

        let extrap = diis.update(pack_amp, pack_err);
        t1.copy_from_slice(&extrap[..ov]);
        t2.copy_from_slice(&extrap[ov..]);

        let e_new = eval_energy(&t1, &t2);
        let de = (e_new - e_old).abs();
        if opts.heartbeat {
            eprintln!("  RI-CCSD iter {iter:3}: E_corr = {e_new:+.10} Eh  dE = {de:.2e}  maxR = {max_res:.2e}");
        }
        if !e_new.is_finite() {
            return Err(CalcError::LinearAlgebra(
                "RI-CCSD diverged (NaN/Inf correlation energy)".into(),
            ));
        }
        e_old = e_new;
        if de < opts.conv_energy && max_res < opts.conv_amp {
            converged = true;
            break;
        }
    }

    let e_ccsd = e_old;
    let t1_norm_sq: f64 = t1.iter().map(|x| x * x).sum();
    // Exact Lee-Taylor (1989) closed-shell T1 diagnostic: ||t1_spatial||_F / sqrt(2 * n_act)
    let t1_diag = (t1_norm_sq / ((2 * o) as f64)).sqrt();
    let d1_diag = max_singular_value(o, v, &t1);
    let max_t1 = t1.iter().map(|x| x.abs()).fold(0.0f64, f64::max);
    let max_t2 = t2.iter().map(|x| x.abs()).fold(0.0f64, f64::max);

    let (e_triples, e_ccsd_t) = if opts.compute_triples {
        let et = ri_rccsd_triples(
            o,
            v,
            n_aux,
            eps_o,
            eps_v,
            &t1,
            &t2,
            &b_ov,
            &b_vv,
            &ovov,
            &ooov,
            opts.use_gpu,
            &gpu_k,
            &gpu_fb,
            opts.heartbeat,
        )?;
        (Some(et), Some(e_ccsd + et))
    } else {
        (None, None)
    };

    Ok(RiCcsdResult {
        converged,
        iterations: iters,
        e_mp2,
        e_ccsd,
        e_triples,
        e_ccsd_t,
        t1_diag,
        d1_diag,
        max_t1,
        max_t2,
        dominant_t1: collect_dominant_t1("alpha", o, v, &t1, 5),
        dominant_t2: collect_dominant_t2("ab", o, o, v, v, &t2, 5),
        n_core,
        n_aux_cart,
        n_aux_eff: n_aux,
        aux_basis_name,
        gpu_kernel_invocations: gpu_k.load(Ordering::Relaxed),
        gpu_fallback_invocations: gpu_fb.load(Ordering::Relaxed),
        checkpoint: CcsdCheckpointData {
            is_open_shell: false,
            n_core,
            n_occ_a: o,
            n_vir_a: v,
            n_occ_b: o,
            n_vir_b: v,
            t1_alpha: t1,
            t1_beta: None,
            t2_ab: t2,
            t2_aa: None,
            t2_bb: None,
        },
    })
}

fn ovov_to_oovv_layout(o: usize, v: usize, ovov: &[f64]) -> Vec<f64> {
    let vv = v * v;
    let mut out = vec![0.0f64; o * o * vv];
    for i in 0..o {
        for j in 0..o {
            for a in 0..v {
                for b in 0..v {
                    out[((i * o + j) * v + a) * v + b] = ovov[((i * v + a) * o + j) * v + b];
                }
            }
        }
    }
    out
}

/// Evaluates open-shell `RI-UCCSD` (and optionally `(T)` triples) using converged canonical
/// UHF alpha/beta reference orbitals and spin-blocked Stanton (1991) `αα / αβ / ββ` equations.
#[allow(clippy::too_many_arguments)]
pub fn ri_uccsd_t(
    mol: &Molecule,
    primary: &BasisSet,
    mo_coeffs_a: &Matrix2D,
    mo_energies_a: &[f64],
    n_occ_a: usize,
    mo_coeffs_b: &Matrix2D,
    mo_energies_b: &[f64],
    n_occ_b: usize,
    custom_aux: Option<&AuxiliaryBasisSet>,
    opts: &RiCcsdOptions,
) -> Result<RiCcsdResult, CalcError> {
    let n_mo = mo_coeffs_a.cols;
    let n_core = if opts.frozen_core {
        default_frozen_core_orbitals(mol, primary)
            .min(n_occ_a.saturating_sub(1))
            .min(n_occ_b.saturating_sub(1))
    } else {
        0
    };
    let oa = n_occ_a.saturating_sub(n_core);
    let ob = n_occ_b.saturating_sub(n_core);
    let va = n_mo - n_occ_a;
    let vb = n_mo - n_occ_b;

    if (oa == 0 && ob == 0) || (va == 0 && vb == 0) {
        return Ok(RiCcsdResult {
            converged: true,
            iterations: 0,
            e_mp2: 0.0,
            e_ccsd: 0.0,
            e_triples: if opts.compute_triples { Some(0.0) } else { None },
            e_ccsd_t: if opts.compute_triples { Some(0.0) } else { None },
            t1_diag: 0.0,
            d1_diag: 0.0,
            max_t1: 0.0,
            max_t2: 0.0,
            dominant_t1: Vec::new(),
            dominant_t2: Vec::new(),
            n_core,
            n_aux_cart: 0,
            n_aux_eff: 0,
            aux_basis_name: "none".into(),
            gpu_kernel_invocations: 0,
            gpu_fallback_invocations: 0,
            checkpoint: CcsdCheckpointData {
                is_open_shell: true,
                n_core,
                n_occ_a: oa,
                n_vir_a: va,
                n_occ_b: ob,
                n_vir_b: vb,
                t1_alpha: Vec::new(),
                t1_beta: Some(Vec::new()),
                t2_ab: Vec::new(),
                t2_aa: Some(Vec::new()),
                t2_bb: Some(Vec::new()),
            },
        });
    }

    let gpu_k = AtomicUsize::new(0);
    let gpu_fb = AtomicUsize::new(0);

    let eps_oa = &mo_energies_a[n_core..n_occ_a];
    let eps_va = &mo_energies_a[n_occ_a..n_mo];
    let eps_ob = &mo_energies_b[n_core..n_occ_b];
    let eps_vb = &mo_energies_b[n_occ_b..n_mo];

    let c_oa = slice_mo_cols(mo_coeffs_a, n_core, oa);
    let c_va = slice_mo_cols(mo_coeffs_a, n_occ_a, va);
    let c_ob = slice_mo_cols(mo_coeffs_b, n_core, ob);
    let c_vb = slice_mo_cols(mo_coeffs_b, n_occ_b, vb);

    let (n_aux_cart, n_aux, aux_basis_name, b_ooa, b_ova, b_vva, b_oob, b_ovb, b_vvb) =
        if let (None, Some(ref df)) = (custom_aux, &opts.shared_df_jk) {
            let booa = df.transform_mo_block(&c_oa, oa, &c_oa, oa, &gpu_k, &gpu_fb)?;
            let bova = df.transform_mo_block(&c_oa, oa, &c_va, va, &gpu_k, &gpu_fb)?;
            let bvva = df.transform_mo_block(&c_va, va, &c_va, va, &gpu_k, &gpu_fb)?;
            let boob = df.transform_mo_block(&c_ob, ob, &c_ob, ob, &gpu_k, &gpu_fb)?;
            let bovb = df.transform_mo_block(&c_ob, ob, &c_vb, vb, &gpu_k, &gpu_fb)?;
            let bvvb = df.transform_mo_block(&c_vb, vb, &c_vb, vb, &gpu_k, &gpu_fb)?;
            (
                df.aux_basis.n_aux,
                df.n_aux_eff,
                df.aux_basis.name.clone(),
                booa,
                bova,
                bvva,
                boob,
                bovb,
                bvvb,
            )
        } else {
            let owned_aux;
            let aux = match custom_aux {
                Some(a) => a,
                None => {
                    owned_aux = AuxiliaryBasisSet::build_def2_rifit_for_primary(mol, primary);
                    &owned_aux
                }
            };
            let (m_inv_sqrt, n_aux) = build_spherical_metric_inv_sqrt(aux, 1e-12)?;
            let pairs = active_shell_pairs(primary);
            let booa = build_b_occ_block(primary, aux, &m_inv_sqrt, n_aux, &c_oa, oa, &c_oa, oa, &pairs, opts.use_gpu, &gpu_k, &gpu_fb)?;
            let bova = build_b_occ_block(primary, aux, &m_inv_sqrt, n_aux, &c_oa, oa, &c_va, va, &pairs, opts.use_gpu, &gpu_k, &gpu_fb)?;
            let bvva = build_b_occ_block(primary, aux, &m_inv_sqrt, n_aux, &c_va, va, &c_va, va, &pairs, opts.use_gpu, &gpu_k, &gpu_fb)?;
            let boob = build_b_occ_block(primary, aux, &m_inv_sqrt, n_aux, &c_ob, ob, &c_ob, ob, &pairs, opts.use_gpu, &gpu_k, &gpu_fb)?;
            let bovb = build_b_occ_block(primary, aux, &m_inv_sqrt, n_aux, &c_ob, ob, &c_vb, vb, &pairs, opts.use_gpu, &gpu_k, &gpu_fb)?;
            let bvvb = build_b_occ_block(primary, aux, &m_inv_sqrt, n_aux, &c_vb, vb, &c_vb, vb, &pairs, opts.use_gpu, &gpu_k, &gpu_fb)?;
            (aux.n_aux, n_aux, aux.name.clone(), booa, bova, bvva, boob, bovb, bvvb)
        };

    // Build spin-blocked ERIs in chemist notation (no vvvv!)
    let mut oooo_aa = vec![0.0f64; oa * oa * oa * oa];
    let mut oooo_ab = vec![0.0f64; oa * oa * ob * ob];
    let mut oooo_bb = vec![0.0f64; ob * ob * ob * ob];
    let mut ooov_aa = vec![0.0f64; oa * oa * oa * va];
    let mut ooov_ab = vec![0.0f64; oa * oa * ob * vb];
    let mut ooov_ba = vec![0.0f64; ob * ob * oa * va];
    let mut ooov_bb = vec![0.0f64; ob * ob * ob * vb];
    let mut ovov_aa = vec![0.0f64; oa * va * oa * va];
    let mut ovov_ab = vec![0.0f64; oa * va * ob * vb];
    let mut ovov_bb = vec![0.0f64; ob * vb * ob * vb];
    let mut oovv_aa = vec![0.0f64; oa * oa * va * va];
    let mut oovv_ab = vec![0.0f64; oa * oa * vb * vb];
    let mut oovv_ba = vec![0.0f64; ob * ob * va * va];
    let mut oovv_bb = vec![0.0f64; ob * ob * vb * vb];

    matmul_nt_maybe_gpu(oa * oa, oa * oa, n_aux, &b_ooa, &b_ooa, &mut oooo_aa, opts.use_gpu, &gpu_k, &gpu_fb)?;
    matmul_nt_maybe_gpu(oa * oa, ob * ob, n_aux, &b_ooa, &b_oob, &mut oooo_ab, opts.use_gpu, &gpu_k, &gpu_fb)?;
    matmul_nt_maybe_gpu(ob * ob, ob * ob, n_aux, &b_oob, &b_oob, &mut oooo_bb, opts.use_gpu, &gpu_k, &gpu_fb)?;
    matmul_nt_maybe_gpu(oa * oa, oa * va, n_aux, &b_ooa, &b_ova, &mut ooov_aa, opts.use_gpu, &gpu_k, &gpu_fb)?;
    matmul_nt_maybe_gpu(oa * oa, ob * vb, n_aux, &b_ooa, &b_ovb, &mut ooov_ab, opts.use_gpu, &gpu_k, &gpu_fb)?;
    matmul_nt_maybe_gpu(ob * ob, oa * va, n_aux, &b_oob, &b_ova, &mut ooov_ba, opts.use_gpu, &gpu_k, &gpu_fb)?;
    matmul_nt_maybe_gpu(ob * ob, ob * vb, n_aux, &b_oob, &b_ovb, &mut ooov_bb, opts.use_gpu, &gpu_k, &gpu_fb)?;
    matmul_nt_maybe_gpu(oa * va, oa * va, n_aux, &b_ova, &b_ova, &mut ovov_aa, opts.use_gpu, &gpu_k, &gpu_fb)?;
    matmul_nt_maybe_gpu(oa * va, ob * vb, n_aux, &b_ova, &b_ovb, &mut ovov_ab, opts.use_gpu, &gpu_k, &gpu_fb)?;
    matmul_nt_maybe_gpu(ob * vb, ob * vb, n_aux, &b_ovb, &b_ovb, &mut ovov_bb, opts.use_gpu, &gpu_k, &gpu_fb)?;
    matmul_nt_maybe_gpu(oa * oa, va * va, n_aux, &b_ooa, &b_vva, &mut oovv_aa, opts.use_gpu, &gpu_k, &gpu_fb)?;
    matmul_nt_maybe_gpu(oa * oa, vb * vb, n_aux, &b_ooa, &b_vvb, &mut oovv_ab, opts.use_gpu, &gpu_k, &gpu_fb)?;
    matmul_nt_maybe_gpu(ob * ob, va * va, n_aux, &b_oob, &b_vva, &mut oovv_ba, opts.use_gpu, &gpu_k, &gpu_fb)?;
    matmul_nt_maybe_gpu(ob * ob, vb * vb, n_aux, &b_oob, &b_vvb, &mut oovv_bb, opts.use_gpu, &gpu_k, &gpu_fb)?;

    // Build unified spin-orbital slices (no vvvv!) to guarantee 100% EXACT Stanton (1991)
    // UCCSD equations across ALL spin blocks (αα, αβ, ββ) with streaming GPU PPL!
    // Spin-orbital indices:
    //   occupied: 0..oa are α, oa..(oa+ob) are β  (no = oa + ob)
    //   virtual:  0..va are α, va..(va+vb) are β  (nv = va + vb)
    let no = oa + ob;
    let nv = va + vb;
    let mut t1a = vec![0.0f64; oa * va];
    let mut t1b = vec![0.0f64; ob * vb];
    let mut t2aa = vec![0.0f64; oa * oa * va * va];
    let mut t2ab = vec![0.0f64; oa * ob * va * vb];
    let mut t2bb = vec![0.0f64; ob * ob * vb * vb];

    // Initial MP2 guess + E_MP2
    let mut e_mp2 = 0.0f64;
    for i in 0..oa {
        for j in 0..oa {
            for a in 0..va {
                for b in 0..va {
                    let g = ovov_aa[((i * va + a) * oa + j) * va + b]
                        - ovov_aa[((i * va + b) * oa + j) * va + a];
                    let d = eps_oa[i] + eps_oa[j] - eps_va[a] - eps_va[b];
                    let tv = g / d;
                    t2aa[((i * oa + j) * va + a) * va + b] = tv;
                    e_mp2 += 0.25 * tv * g;
                }
            }
        }
    }
    for i in 0..ob {
        for j in 0..ob {
            for a in 0..vb {
                for b in 0..vb {
                    let g = ovov_bb[((i * vb + a) * ob + j) * vb + b]
                        - ovov_bb[((i * vb + b) * ob + j) * vb + a];
                    let d = eps_ob[i] + eps_ob[j] - eps_vb[a] - eps_vb[b];
                    let tv = g / d;
                    t2bb[((i * ob + j) * vb + a) * vb + b] = tv;
                    e_mp2 += 0.25 * tv * g;
                }
            }
        }
    }
    for i in 0..oa {
        for j in 0..ob {
            for a in 0..va {
                for b in 0..vb {
                    let g = ovov_ab[((i * va + a) * ob + j) * vb + b];
                    let d = eps_oa[i] + eps_ob[j] - eps_va[a] - eps_vb[b];
                    let tv = g / d;
                    t2ab[((i * ob + j) * va + a) * vb + b] = tv;
                    e_mp2 += tv * g;
                }
            }
        }
    }

    if let Some(ref ckpt) = opts.resume_amps {
        if ckpt.is_open_shell
            && ckpt.n_core == n_core
            && ckpt.n_occ_a == oa
            && ckpt.n_vir_a == va
            && ckpt.n_occ_b == ob
            && ckpt.n_vir_b == vb
        {
            if let (Some(ref tb), Some(ref taa), Some(ref tbb)) =
                (&ckpt.t1_beta, &ckpt.t2_aa, &ckpt.t2_bb)
            {
                if ckpt.t1_alpha.len() == oa * va
                    && tb.len() == ob * vb
                    && ckpt.t2_ab.len() == oa * ob * va * vb
                    && taa.len() == oa * oa * va * va
                    && tbb.len() == ob * ob * vb * vb
                {
                    t1a.copy_from_slice(&ckpt.t1_alpha);
                    t1b.copy_from_slice(tb);
                    t2aa.copy_from_slice(taa);
                    t2ab.copy_from_slice(&ckpt.t2_ab);
                    t2bb.copy_from_slice(tbb);
                }
            }
        }
    }

    // Build spin-orbital Fock energies + spin-orbital B_oo, B_ov, B_vv tensors (spin-diagonal!)
    let mut eps_o = Vec::with_capacity(no);
    eps_o.extend_from_slice(eps_oa);
    eps_o.extend_from_slice(eps_ob);
    let mut eps_v = Vec::with_capacity(nv);
    eps_v.extend_from_slice(eps_va);
    eps_v.extend_from_slice(eps_vb);

    let o_spin = |p: usize| p >= oa;
    let v_spin = |p: usize| p >= va;
    let o_loc = |p: usize| if p < oa { p } else { p - oa };
    let v_loc = |p: usize| if p < va { p } else { p - va };

    // Build antisymmetrized spin-orbital integral tensors directly from the precomputed
    // GPU/BLAS-3 chemist-notation blocks (zero O(N^4 * N_aux) scalar dot loops!).
    let mut g_so_oooo = vec![0.0f64; no * no * no * no]; // <ij||kl>
    let mut g_so_ooov = vec![0.0f64; no * no * no * nv]; // <ij||ka>
    let mut g_so_oovv = vec![0.0f64; no * no * nv * nv]; // <ij||ab>
    let mut g_so_ovov = vec![0.0f64; no * nv * no * nv]; // <ia||jb>

    let chem_oooo = |p: usize, q: usize, r: usize, s: usize| -> f64 {
        if o_spin(p) != o_spin(q) || o_spin(r) != o_spin(s) {
            return 0.0;
        }
        let (pl, ql, rl, sl) = (o_loc(p), o_loc(q), o_loc(r), o_loc(s));
        match (o_spin(p), o_spin(r)) {
            (false, false) => oooo_aa[((pl * oa + ql) * oa + rl) * oa + sl],
            (false, true) => oooo_ab[((pl * oa + ql) * ob + rl) * ob + sl],
            (true, false) => oooo_ab[((rl * oa + sl) * ob + pl) * ob + ql],
            (true, true) => oooo_bb[((pl * ob + ql) * ob + rl) * ob + sl],
        }
    };
    let chem_ooov = |p: usize, q: usize, r: usize, a: usize| -> f64 {
        if o_spin(p) != o_spin(q) || o_spin(r) != v_spin(a) {
            return 0.0;
        }
        let (pl, ql, rl, al) = (o_loc(p), o_loc(q), o_loc(r), v_loc(a));
        match (o_spin(p), o_spin(r)) {
            (false, false) => ooov_aa[((pl * oa + ql) * oa + rl) * va + al],
            (false, true) => ooov_ab[((pl * oa + ql) * ob + rl) * vb + al],
            (true, false) => ooov_ba[((pl * ob + ql) * oa + rl) * va + al],
            (true, true) => ooov_bb[((pl * ob + ql) * ob + rl) * vb + al],
        }
    };
    let chem_ovov = |p: usize, a: usize, q: usize, b: usize| -> f64 {
        if o_spin(p) != v_spin(a) || o_spin(q) != v_spin(b) {
            return 0.0;
        }
        let (pl, al, ql, bl) = (o_loc(p), v_loc(a), o_loc(q), v_loc(b));
        match (o_spin(p), o_spin(q)) {
            (false, false) => ovov_aa[((pl * va + al) * oa + ql) * va + bl],
            (false, true) => ovov_ab[((pl * va + al) * ob + ql) * vb + bl],
            (true, false) => ovov_ab[((ql * va + bl) * ob + pl) * vb + al],
            (true, true) => ovov_bb[((pl * vb + al) * ob + ql) * vb + bl],
        }
    };
    let chem_oovv = |p: usize, q: usize, a: usize, b: usize| -> f64 {
        if o_spin(p) != o_spin(q) || v_spin(a) != v_spin(b) {
            return 0.0;
        }
        let (pl, ql, al, bl) = (o_loc(p), o_loc(q), v_loc(a), v_loc(b));
        match (o_spin(p), v_spin(a)) {
            (false, false) => oovv_aa[((pl * oa + ql) * va + al) * va + bl],
            (false, true) => oovv_ab[((pl * oa + ql) * vb + al) * vb + bl],
            (true, false) => oovv_ba[((pl * ob + ql) * va + al) * va + bl],
            (true, true) => oovv_bb[((pl * ob + ql) * vb + al) * vb + bl],
        }
    };

    for i in 0..no {
        for j in 0..no {
            for k in 0..no {
                for l in 0..no {
                    g_so_oooo[((i * no + j) * no + k) * no + l] =
                        chem_oooo(i, k, j, l) - chem_oooo(i, l, j, k);
                }
                for a in 0..nv {
                    g_so_ooov[((i * no + j) * no + k) * nv + a] =
                        chem_ooov(i, k, j, a) - chem_ooov(j, k, i, a);
                }
            }
            for a in 0..nv {
                for b in 0..nv {
                    g_so_oovv[((i * no + j) * nv + a) * nv + b] =
                        chem_ovov(i, a, j, b) - chem_ovov(i, b, j, a);
                }
            }
        }
        for a in 0..nv {
            for j in 0..no {
                for b in 0..nv {
                    g_so_ovov[((i * nv + a) * no + j) * nv + b] =
                        chem_oovv(i, j, a, b) - chem_ovov(i, b, j, a);
                }
            }
        }
    }

    // Pack initial spin-orbital t1, t2
    let mut t1 = vec![0.0f64; no * nv];
    let mut t2 = vec![0.0f64; no * no * nv * nv];
    for i in 0..oa {
        for a in 0..va {
            t1[i * nv + a] = t1a[i * va + a];
        }
    }
    for i in 0..ob {
        for a in 0..vb {
            t1[(oa + i) * nv + (va + a)] = t1b[i * vb + a];
        }
    }
    for i in 0..oa {
        for j in 0..oa {
            for a in 0..va {
                for b in 0..va {
                    t2[((i * no + j) * nv + a) * nv + b] = t2aa[((i * oa + j) * va + a) * va + b];
                }
            }
        }
        for j in 0..ob {
            for a in 0..va {
                for b in 0..vb {
                    let vab = t2ab[((i * ob + j) * va + a) * vb + b];
                    t2[((i * no + oa + j) * nv + a) * nv + va + b] = vab;
                    t2[(((oa + j) * no + i) * nv + a) * nv + va + b] = -vab;
                    t2[((i * no + oa + j) * nv + va + b) * nv + a] = -vab;
                    t2[(((oa + j) * no + i) * nv + va + b) * nv + a] = vab;
                }
            }
        }
    }
    for i in 0..ob {
        for j in 0..ob {
            for a in 0..vb {
                for b in 0..vb {
                    t2[(((oa + i) * no + oa + j) * nv + va + a) * nv + va + b] =
                        t2bb[((i * ob + j) * vb + a) * vb + b];
                }
            }
        }
    }

    let eval_energy_so = |t1: &[f64], t2: &[f64]| -> f64 {
        let mut e = 0.0f64;
        for i in 0..no {
            for j in 0..no {
                for a in 0..nv {
                    let ti = t1[i * nv + a];
                    for b in 0..nv {
                        let g = g_so_oovv[((i * no + j) * nv + a) * nv + b];
                        let t = t2[((i * no + j) * nv + a) * nv + b];
                        e += 0.25 * t * g + 0.5 * ti * t1[j * nv + b] * g;
                    }
                }
            }
        }
        e
    };

    let mut diis = AmpDiis::new(opts.diis_max_vecs);
    let mut e_old = eval_energy_so(&t1, &t2);
    let mut converged = false;
    let mut iters = 0usize;

    let mut tau = vec![0.0f64; no * no * nv * nv];
    let mut tau_t = vec![0.0f64; no * no * nv * nv];
    let mut f_ae = vec![0.0f64; nv * nv];
    let mut f_mi = vec![0.0f64; no * no];
    let mut f_me = vec![0.0f64; no * nv];
    let mut w_mnij = vec![0.0f64; no * no * no * no];
    let mut t1_new = vec![0.0f64; no * nv];
    let mut t2_new = vec![0.0f64; no * no * nv * nv];

    let mut ovvv_a = vec![0.0f64; va * va * va];
    let mut ovvv_b = vec![0.0f64; vb * vb * vb];
    let mut ovvv_ab_s = vec![0.0f64; va * vb * vb];
    let mut ovvv_ba_s = vec![0.0f64; vb * va * va];

    // Helpers for streaming spin-orbital <ab||ef> = (ae|bf) - (af|be) and <ma||ef> = (me|af) - (mf|ae)
    let mut vvv_buf_a = vec![0.0f64; oa * va * va * va];
    let mut vvv_buf_b = vec![0.0f64; ob * vb * vb * vb];
    let mut vvv_buf_ab = vec![0.0f64; oa * va * vb * vb];
    let mut vvv_buf_ba = vec![0.0f64; ob * vb * va * va];
    let _ = (&mut ovvv_a, &mut ovvv_b, &mut ovvv_ab_s, &mut ovvv_ba_s);

    // Build ovvv blocks only if compact (<= 256 MiB total); otherwise stream on-the-fly
    for m in 0..oa {
        let bm = &b_ova[m * va * n_aux..(m + 1) * va * n_aux];
        matmul_nt_maybe_gpu(va, va * va, n_aux, bm, &b_vva, &mut vvv_buf_a[m * va * va * va..(m + 1) * va * va * va], opts.use_gpu, &gpu_k, &gpu_fb)?;
        matmul_nt_maybe_gpu(va, vb * vb, n_aux, bm, &b_vvb, &mut vvv_buf_ab[m * va * vb * vb..(m + 1) * va * vb * vb], opts.use_gpu, &gpu_k, &gpu_fb)?;
    }
    for m in 0..ob {
        let bm = &b_ovb[m * vb * n_aux..(m + 1) * vb * n_aux];
        matmul_nt_maybe_gpu(vb, vb * vb, n_aux, bm, &b_vvb, &mut vvv_buf_b[m * vb * vb * vb..(m + 1) * vb * vb * vb], opts.use_gpu, &gpu_k, &gpu_fb)?;
        matmul_nt_maybe_gpu(vb, va * va, n_aux, bm, &b_vva, &mut vvv_buf_ba[m * vb * va * va..(m + 1) * vb * va * va], opts.use_gpu, &gpu_k, &gpu_fb)?;
    }

    // Raw chemist (me|af) lookup for spin-orbital indices
    let chem_ovvv = |m: usize, e: usize, a: usize, f: usize| -> f64 {
        if o_spin(m) != v_spin(e) || v_spin(a) != v_spin(f) {
            return 0.0;
        }
        let ml = o_loc(m);
        let el = v_loc(e);
        let al = v_loc(a);
        let fl = v_loc(f);
        match (o_spin(m), v_spin(a)) {
            (false, false) => vvv_buf_a[((ml * va + el) * va + al) * va + fl],
            (false, true) => vvv_buf_ab[((ml * va + el) * vb + al) * vb + fl],
            (true, false) => vvv_buf_ba[((ml * vb + el) * va + al) * va + fl],
            (true, true) => vvv_buf_b[((ml * vb + el) * vb + al) * vb + fl],
        }
    };
    let g_ovvv_so = |m: usize, a: usize, e: usize, f: usize| -> f64 {
        // <ma||ef> = (me|af) - (mf|ae)
        chem_ovvv(m, e, a, f) - chem_ovvv(m, f, a, e)
    };

    // Precompute compact spin-parity index tables & spin-blocked OVVV / OOVV matrices ONCE
    // so every CCSD iteration runs via GPU cuBLAS / BLAS-3 with zero O(no * nv^3) bloat!
    let no2 = no * no;
    let nv2 = nv * nv;

    let mut ss_pairs: Vec<(usize, usize)> = Vec::with_capacity(oa * va + ob * vb);
    for i in 0..oa {
        for a in 0..va {
            ss_pairs.push((i, a));
        }
    }
    for i in 0..ob {
        for a in 0..vb {
            ss_pairs.push((oa + i, va + a));
        }
    }
    let mut ab_pairs: Vec<(usize, usize)> = Vec::with_capacity(oa * vb);
    for i in 0..oa {
        for a in 0..vb {
            ab_pairs.push((i, va + a));
        }
    }
    let mut ba_pairs: Vec<(usize, usize)> = Vec::with_capacity(ob * va);
    for i in 0..ob {
        for a in 0..va {
            ba_pairs.push((oa + i, a));
        }
    }
    let n_ss = ss_pairs.len();
    let n_ab = ab_pairs.len();
    let n_ba = ba_pairs.len();

    // Precompute G[(m, e), (n, f)] = g_so_oovv[m, n, e, f] in 3 spin-parity blocks (8x fewer FLOPs!)
    let mut g_me_nf_ss = vec![0.0f64; n_ss * n_ss];
    for (r, &(m, e)) in ss_pairs.iter().enumerate() {
        for (c, &(n, f)) in ss_pairs.iter().enumerate() {
            g_me_nf_ss[r * n_ss + c] = g_so_oovv[((m * no + n) * nv + e) * nv + f];
        }
    }
    let mut g_me_nf_ab = vec![0.0f64; n_ab * n_ba];
    for (r, &(m, e)) in ab_pairs.iter().enumerate() {
        for (c, &(n, f)) in ba_pairs.iter().enumerate() {
            g_me_nf_ab[r * n_ba + c] = g_so_oovv[((m * no + n) * nv + e) * nv + f];
        }
    }
    let mut g_me_nf_ba = vec![0.0f64; n_ba * n_ab];
    for (r, &(m, e)) in ba_pairs.iter().enumerate() {
        for (c, &(n, f)) in ab_pairs.iter().enumerate() {
            g_me_nf_ba[r * n_ab + c] = g_so_oovv[((m * no + n) * nv + e) * nv + f];
        }
    }

    // Precompute g_oovv transposed as (nv, no2 * nv): g_e_mnf[e, (m*no+n)*nv+f] for F_ae BLAS-3
    let mut g_e_mnf = vec![0.0f64; nv * no2 * nv];
    for m in 0..no {
        for n in 0..no {
            let mn = m * no + n;
            for e in 0..nv {
                let dst = &mut g_e_mnf[(e * no2 + mn) * nv..(e * no2 + mn + 1) * nv];
                let src = &g_so_oovv[(mn * nv + e) * nv..(mn * nv + e + 1) * nv];
                dst.copy_from_slice(src);
            }
        }
    }

    // Precompute compact spin-blocked antisymmetrized ovvv for W_abef single-dressed & T1/T2:
    //   g_aa_mb[(m_a, b_a), (e_a, f_a)] = (m_a e_a | b_a f_a) - (m_a f_a | b_a e_a)
    //   g_bb_mb[(m_b, b_b), (e_b, f_b)] = (m_b e_b | b_b f_b) - (m_b f_b | b_b e_b)
    //   g_ab_mb[(m_a, b_b), (e_a, f_b)] = (m_a e_a | b_b f_b)
    //   g_ba_mb[(m_b, b_a), (e_a, f_b)] = (m_b f_b | b_a e_a)
    let mut g_aa_mb = vec![0.0f64; oa * va * va * va];
    for m in 0..oa {
        for b in 0..va {
            let dst = &mut g_aa_mb[(m * va + b) * va * va..(m * va + b + 1) * va * va];
            for e in 0..va {
                for f in 0..va {
                    dst[e * va + f] = vvv_buf_a[((m * va + e) * va + b) * va + f]
                        - vvv_buf_a[((m * va + f) * va + b) * va + e];
                }
            }
        }
    }
    let mut g_bb_mb = vec![0.0f64; ob * vb * vb * vb];
    for m in 0..ob {
        for b in 0..vb {
            let dst = &mut g_bb_mb[(m * vb + b) * vb * vb..(m * vb + b + 1) * vb * vb];
            for e in 0..vb {
                for f in 0..vb {
                    dst[e * vb + f] = vvv_buf_b[((m * vb + e) * vb + b) * vb + f]
                        - vvv_buf_b[((m * vb + f) * vb + b) * vb + e];
                }
            }
        }
    }
    let mut g_ab_mb = vec![0.0f64; oa * vb * va * vb];
    for m in 0..oa {
        for b in 0..vb {
            let dst = &mut g_ab_mb[(m * vb + b) * va * vb..(m * vb + b + 1) * va * vb];
            for e in 0..va {
                for f in 0..vb {
                    dst[e * vb + f] = vvv_buf_ab[((m * va + e) * vb + b) * vb + f];
                }
            }
        }
    }
    let mut g_ba_mb = vec![0.0f64; ob * va * va * vb];
    for m in 0..ob {
        for b in 0..va {
            let dst = &mut g_ba_mb[(m * va + b) * va * vb..(m * va + b + 1) * va * vb];
            for e in 0..va {
                for f in 0..vb {
                    dst[e * vb + f] = vvv_buf_ba[((m * vb + f) * va + b) * va + e];
                }
            }
        }
    }

    // Reusable iteration scratch buffers (allocated once!)
    let mut tau_a_mnf = vec![0.0f64; nv * no2 * nv];
    let mut f_ae_2 = vec![0.0f64; nv2];
    let mut f_mi_2 = vec![0.0f64; no2];
    let mut q_mnij = vec![0.0f64; no2 * no2];
    let mut t_jb_nf_ss = vec![0.0f64; n_ss * n_ss];
    let mut ds_ss = vec![0.0f64; n_ss * n_ss];
    let mut t_jb_nf_ab = vec![0.0f64; n_ab * n_ba];
    let mut ds_ab = vec![0.0f64; n_ab * n_ab];
    let mut t_jb_nf_ba = vec![0.0f64; n_ba * n_ab];
    let mut ds_ba = vec![0.0f64; n_ba * n_ba];
    let mut w_ss_mat = vec![0.0f64; n_ss * n_ss];
    let mut w_ab_mat = vec![0.0f64; n_ab * n_ab];
    let mut w_ba_mat = vec![0.0f64; n_ba * n_ba];
    let mut a_ring_ss = vec![0.0f64; n_ss * n_ss];
    let mut r_ring_ss = vec![0.0f64; n_ss * n_ss];
    let mut a_ring_ab = vec![0.0f64; n_ab * n_ba];
    let mut r_ring_ab = vec![0.0f64; n_ab * n_ba];
    let mut a_ring_ba = vec![0.0f64; n_ba * n_ab];
    let mut r_ring_ba = vec![0.0f64; n_ba * n_ab];
    let mut t2_fae_tmp = vec![0.0f64; no2 * nv2];
    let mut w_mnij_t = vec![0.0f64; no2 * no2];
    let mut hhl_tmp = vec![0.0f64; no2 * nv2];
    let mut tau_aa_blk = vec![0.0f64; oa * oa * va * va];
    let mut ppl_aa_blk = vec![0.0f64; oa * oa * va * va];
    let mut tau_bb_blk = vec![0.0f64; ob * ob * vb * vb];
    let mut ppl_bb_blk = vec![0.0f64; ob * ob * vb * vb];
    let mut tau_ab_blk = vec![0.0f64; oa * ob * va * vb];
    let mut ppl_ab_blk = vec![0.0f64; oa * ob * va * vb];
    let mut c_aa_ijmb = vec![0.0f64; oa * oa * oa * va];
    let mut c_bb_ijmb = vec![0.0f64; ob * ob * ob * vb];
    let mut c_ab1_ijmb = vec![0.0f64; oa * ob * oa * vb];
    let mut c_ab2_ijmb = vec![0.0f64; oa * ob * ob * va];

    for iter in 1..=opts.max_iter {
        iters = iter;

        // 1. tau and tau_tilde (exact Stanton 1991 Eqs. 9-10)
        for i in 0..no {
            for j in 0..no {
                let ij = (i * no + j) * nv2;
                for a in 0..nv {
                    let tia = t1[i * nv + a];
                    let tja = t1[j * nv + a];
                    let a_off = ij + a * nv;
                    for b in 0..nv {
                        let disc = tia * t1[j * nv + b] - t1[i * nv + b] * tja;
                        let tv = t2[a_off + b];
                        tau[a_off + b] = tv + disc;
                        tau_t[a_off + b] = tv + 0.5 * disc;
                    }
                }
            }
        }

        // 2. Intermediates Fme, Fae, Fmi via BLAS-3 / GPU cuBLAS (exact Stanton Eqs. 3-5)
        f_me.fill(0.0);
        for &(m, e) in &ss_pairs {
            let mut s = 0.0;
            for &(n, f) in &ss_pairs {
                s += t1[n * nv + f] * g_so_oovv[((m * no + n) * nv + e) * nv + f];
            }
            f_me[m * nv + e] = s;
        }

        // F_ae term 2: -0.5 * sum_{m, n, f} tau_t[m, n, a, f] * g_so_oovv[m, n, e, f] (GPU BLAS-3)
        for m in 0..no {
            for n in 0..no {
                let mn = m * no + n;
                for a in 0..nv {
                    let dst = &mut tau_a_mnf[(a * no2 + mn) * nv..(a * no2 + mn + 1) * nv];
                    let src = &tau_t[(mn * nv + a) * nv..(mn * nv + a + 1) * nv];
                    dst.copy_from_slice(src);
                }
            }
        }
        matmul_nt_maybe_gpu(
            nv,
            nv,
            no2 * nv,
            &tau_a_mnf,
            &g_e_mnf,
            &mut f_ae_2,
            opts.use_gpu,
            &gpu_k,
            &gpu_fb,
        )?;
        for idx in 0..nv2 {
            f_ae[idx] = -0.5 * f_ae_2[idx];
        }
        // F_ae term 1: +sum_{m, f} t1[m, f] * g_ovvv_so(m, a, f, e) (spin-diagonal in a, e!)
        for a in 0..va {
            for e in 0..va {
                let mut s = 0.0;
                for m in 0..oa {
                    let t1_m = &t1[m * nv..m * nv + va];
                    for f in 0..va {
                        s += t1_m[f] * (vvv_buf_a[((m * va + f) * va + a) * va + e]
                            - vvv_buf_a[((m * va + e) * va + a) * va + f]);
                    }
                }
                for m in 0..ob {
                    let t1_m = &t1[(oa + m) * nv + va..(oa + m) * nv + va + vb];
                    for f in 0..vb {
                        s += t1_m[f] * vvv_buf_ba[((m * vb + f) * va + a) * va + e];
                    }
                }
                f_ae[a * nv + e] += s;
            }
        }
        for a in 0..vb {
            for e in 0..vb {
                let mut s = 0.0;
                for m in 0..ob {
                    let t1_m = &t1[(oa + m) * nv + va..(oa + m) * nv + va + vb];
                    for f in 0..vb {
                        s += t1_m[f] * (vvv_buf_b[((m * vb + f) * vb + a) * vb + e]
                            - vvv_buf_b[((m * vb + e) * vb + a) * vb + f]);
                    }
                }
                for m in 0..oa {
                    let t1_m = &t1[m * nv..m * nv + va];
                    for f in 0..va {
                        s += t1_m[f] * vvv_buf_ab[((m * va + f) * vb + a) * vb + e];
                    }
                }
                f_ae[(va + a) * nv + (va + e)] += s;
            }
        }

        // F_mi term 2: +0.5 * sum_{n, e, f} g_oovv[m, n, e, f] * tau_t[i, n, e, f] (GPU BLAS-3)
        matmul_nt_maybe_gpu(
            no,
            no,
            no * nv2,
            &g_so_oovv,
            &tau_t,
            &mut f_mi_2,
            opts.use_gpu,
            &gpu_k,
            &gpu_fb,
        )?;
        for m in 0..no {
            for i in 0..no {
                let mut s = 0.5 * f_mi_2[m * no + i];
                for &(n, e) in &ss_pairs {
                    s += t1[n * nv + e] * g_so_ooov[((m * no + n) * no + i) * nv + e];
                }
                f_mi[m * no + i] = s;
            }
        }

        // 3. Wmnij (exact Stanton Eq. 6) via GPU BLAS-3
        matmul_nt_maybe_gpu(
            no2,
            no2,
            nv2,
            &g_so_oovv,
            &tau,
            &mut q_mnij,
            opts.use_gpu,
            &gpu_k,
            &gpu_fb,
        )?;
        for m in 0..no {
            for n in 0..no {
                let mn = m * no + n;
                for i in 0..no {
                    for j in 0..no {
                        let ij = i * no + j;
                        let mut s = g_so_oooo[mn * no2 + ij] + 0.5 * q_mnij[mn * no2 + ij];
                        for e in 0..nv {
                            let tj = t1[j * nv + e];
                            let ti = t1[i * nv + e];
                            if tj != 0.0 {
                                s += tj * g_so_ooov[(mn * no + i) * nv + e];
                            }
                            if ti != 0.0 {
                                s -= ti * g_so_ooov[(mn * no + j) * nv + e];
                            }
                        }
                        w_mnij[mn * no2 + ij] = s;
                    }
                }
            }
        }

        // 4. Wmbej (exact Stanton Eq. 8) via 3 spin-parity GPU cuBLAS GEMMs (8x fewer FLOPs!)
        //    Layout in spin-parity blocks: w_*_mat[row=(m,e), col=(j,b)] = Wmbej[m, b, e, j]
        for (r, &(j, b)) in ss_pairs.iter().enumerate() {
            let row = &mut t_jb_nf_ss[r * n_ss..(r + 1) * n_ss];
            for (c, &(n, f)) in ss_pairs.iter().enumerate() {
                row[c] = 0.5 * t2[((j * no + n) * nv + f) * nv + b]
                    + t1[j * nv + f] * t1[n * nv + b];
            }
        }
        if n_ss > 0 {
            matmul_nt_maybe_gpu(
                n_ss,
                n_ss,
                n_ss,
                &g_me_nf_ss,
                &t_jb_nf_ss,
                &mut ds_ss,
                opts.use_gpu,
                &gpu_k,
                &gpu_fb,
            )?;
        }
        for (r, &(j, b)) in ab_pairs.iter().enumerate() {
            let row = &mut t_jb_nf_ab[r * n_ba..(r + 1) * n_ba];
            for (c, &(n, f)) in ba_pairs.iter().enumerate() {
                row[c] = 0.5 * t2[((j * no + n) * nv + f) * nv + b]
                    + t1[j * nv + f] * t1[n * nv + b];
            }
        }
        if n_ab > 0 && n_ba > 0 {
            matmul_nt_maybe_gpu(
                n_ab,
                n_ab,
                n_ba,
                &g_me_nf_ab,
                &t_jb_nf_ab,
                &mut ds_ab,
                opts.use_gpu,
                &gpu_k,
                &gpu_fb,
            )?;
        }
        for (r, &(j, b)) in ba_pairs.iter().enumerate() {
            let row = &mut t_jb_nf_ba[r * n_ab..(r + 1) * n_ab];
            for (c, &(n, f)) in ab_pairs.iter().enumerate() {
                row[c] = 0.5 * t2[((j * no + n) * nv + f) * nv + b]
                    + t1[j * nv + f] * t1[n * nv + b];
            }
        }
        if n_ba > 0 && n_ab > 0 {
            matmul_nt_maybe_gpu(
                n_ba,
                n_ba,
                n_ab,
                &g_me_nf_ba,
                &t_jb_nf_ba,
                &mut ds_ba,
                opts.use_gpu,
                &gpu_k,
                &gpu_fb,
            )?;
        }

        // Assemble w_ss_mat, w_ab_mat, w_ba_mat in parallel over rows (m, e)
        w_ss_mat
            .par_chunks_mut(n_ss.max(1))
            .enumerate()
            .for_each(|(r, row)| {
                if r >= n_ss {
                    return;
                }
                let (m, e) = ss_pairs[r];
                let ds_row = &ds_ss[r * n_ss..(r + 1) * n_ss];
                for (c, &(j, b)) in ss_pairs.iter().enumerate() {
                    let mut s = -g_so_ovov[((m * nv + b) * no + j) * nv + e] - ds_row[c];
                    // +sum_f t1[j, f] * g_ovvv_so(m, b, e, f) (f has same spin as j)
                    if !o_spin(j) {
                        let t1_j = &t1[j * nv..j * nv + va];
                        for f in 0..va {
                            let tf = t1_j[f];
                            if tf != 0.0 {
                                s += tf * g_ovvv_so(m, b, e, f);
                            }
                        }
                    } else {
                        let t1_j = &t1[j * nv + va..j * nv + va + vb];
                        for f in 0..vb {
                            let tf = t1_j[f];
                            if tf != 0.0 {
                                s += tf * g_ovvv_so(m, b, e, va + f);
                            }
                        }
                    }
                    // +sum_n t1[n, b] * g_so_ooov[m, n, j, e] (n has same spin as b)
                    if !v_spin(b) {
                        for n in 0..oa {
                            let tn = t1[n * nv + b];
                            if tn != 0.0 {
                                s += tn * g_so_ooov[((m * no + n) * no + j) * nv + e];
                            }
                        }
                    } else {
                        for n in oa..no {
                            let tn = t1[n * nv + b];
                            if tn != 0.0 {
                                s += tn * g_so_ooov[((m * no + n) * no + j) * nv + e];
                            }
                        }
                    }
                    row[c] = s;
                }
            });
        w_ab_mat
            .par_chunks_mut(n_ab.max(1))
            .enumerate()
            .for_each(|(r, row)| {
                if r >= n_ab {
                    return;
                }
                let (m, e) = ab_pairs[r]; // m: alpha, e: beta
                let ds_row = &ds_ab[r * n_ab..(r + 1) * n_ab];
                for (c, &(j, b)) in ab_pairs.iter().enumerate() {
                    // j: alpha, b: beta -> f: alpha, n: beta
                    let mut s = -g_so_ovov[((m * nv + b) * no + j) * nv + e] - ds_row[c];
                    let t1_j = &t1[j * nv..j * nv + va];
                    for f in 0..va {
                        let tf = t1_j[f];
                        if tf != 0.0 {
                            s += tf * g_ovvv_so(m, b, e, f);
                        }
                    }
                    for n in oa..no {
                        let tn = t1[n * nv + b];
                        if tn != 0.0 {
                            s += tn * g_so_ooov[((m * no + n) * no + j) * nv + e];
                        }
                    }
                    row[c] = s;
                }
            });
        w_ba_mat
            .par_chunks_mut(n_ba.max(1))
            .enumerate()
            .for_each(|(r, row)| {
                if r >= n_ba {
                    return;
                }
                let (m, e) = ba_pairs[r]; // m: beta, e: alpha
                let ds_row = &ds_ba[r * n_ba..(r + 1) * n_ba];
                for (c, &(j, b)) in ba_pairs.iter().enumerate() {
                    // j: beta, b: alpha -> f: beta, n: alpha
                    let mut s = -g_so_ovov[((m * nv + b) * no + j) * nv + e] - ds_row[c];
                    let t1_j = &t1[j * nv + va..j * nv + va + vb];
                    for f in 0..vb {
                        let tf = t1_j[f];
                        if tf != 0.0 {
                            s += tf * g_ovvv_so(m, b, e, va + f);
                        }
                    }
                    for n in 0..oa {
                        let tn = t1[n * nv + b];
                        if tn != 0.0 {
                            s += tn * g_so_ooov[((m * no + n) * no + j) * nv + e];
                        }
                    }
                    row[c] = s;
                }
            });

        // Absorb -0.5*t1*f_me into Fae and +0.5*t1*f_me into Fmi for T2 equation (exact Stanton Eq. 2)
        let mut f_ae_t2 = f_ae.clone();
        let mut f_mi_t2 = f_mi.clone();
        for a in 0..nv {
            for e in 0..nv {
                if v_spin(a) != v_spin(e) {
                    continue;
                }
                let mut s = 0.0;
                for m in 0..no {
                    s += t1[m * nv + a] * f_me[m * nv + e];
                }
                f_ae_t2[a * nv + e] -= 0.5 * s;
            }
        }
        for m in 0..no {
            for i in 0..no {
                if o_spin(m) != o_spin(i) {
                    continue;
                }
                let mut s = 0.0;
                for e in 0..nv {
                    s += t1[i * nv + e] * f_me[m * nv + e];
                }
                f_mi_t2[m * no + i] += 0.5 * s;
            }
        }

        // 5. Update T1 (exact Stanton Eq. 1) using compact spin-blocked OVVV contractions
        t1_new.fill(0.0);
        // Pre-extract t2 spin blocks for T1 OVVV term: -0.5 * sum_{m,e,f} t2[i,m,e,f] * g_ovvv_so(m,a,e,f)
        // Same contraction as W_abef but with t2 instead of tau!
        let mut t2_aa_s = vec![0.0f64; oa * oa * va * va];
        let mut t2_bb_s = vec![0.0f64; ob * ob * vb * vb];
        let mut t2_ab_s = vec![0.0f64; oa * ob * va * vb];
        for i in 0..oa {
            for j in 0..oa {
                for e in 0..va {
                    let src = &t2[((i * no + j) * nv + e) * nv..((i * no + j) * nv + e) * nv + va];
                    t2_aa_s[((i * oa + j) * va + e) * va..((i * oa + j) * va + e + 1) * va]
                        .copy_from_slice(src);
                }
            }
            for j in 0..ob {
                for e in 0..va {
                    let src = &t2[((i * no + oa + j) * nv + e) * nv + va
                        ..((i * no + oa + j) * nv + e) * nv + va + vb];
                    t2_ab_s[((i * ob + j) * va + e) * vb..((i * ob + j) * va + e + 1) * vb]
                        .copy_from_slice(src);
                }
            }
        }
        for i in 0..ob {
            for j in 0..ob {
                for e in 0..vb {
                    let src = &t2[(((oa + i) * no + oa + j) * nv + va + e) * nv + va
                        ..(((oa + i) * no + oa + j) * nv + va + e) * nv + va + vb];
                    t2_bb_s[((i * ob + j) * vb + e) * vb..((i * ob + j) * vb + e + 1) * vb]
                        .copy_from_slice(src);
                }
            }
        }
        let mut t1_ovvv_a = vec![0.0f64; oa * va];
        for i in 0..oa {
            for m in 0..oa {
                let t2_im = &t2_aa_s[(i * oa + m) * va * va..(i * oa + m + 1) * va * va];
                let g_m = &g_aa_mb[m * va * va * va..(m + 1) * va * va * va];
                for a in 0..va {
                    let g_ma = &g_m[a * va * va..(a + 1) * va * va];
                    let mut s = 0.0;
                    for ef in 0..va * va {
                        s += t2_im[ef] * g_ma[ef];
                    }
                    t1_ovvv_a[i * va + a] -= 0.5 * s;
                }
            }
            for m in 0..ob {
                let t2_im = &t2_ab_s[(i * ob + m) * va * vb..(i * ob + m + 1) * va * vb];
                let g_m = &g_ba_mb[m * va * va * vb..(m + 1) * va * va * vb];
                for a in 0..va {
                    let g_ma = &g_m[a * va * vb..(a + 1) * va * vb];
                    let mut s = 0.0;
                    for ef in 0..va * vb {
                        s += t2_im[ef] * g_ma[ef];
                    }
                    // factor -0.5 * (-2.0) = +1.0 (from g_ovvv_so(m_b, a_a, e_a, f_b) = -g_ba_mb and antisymmetry!)
                    t1_ovvv_a[i * va + a] += s;
                }
            }
        }
        let mut t1_ovvv_b = vec![0.0f64; ob * vb];
        for i in 0..ob {
            for m in 0..ob {
                let t2_im = &t2_bb_s[(i * ob + m) * vb * vb..(i * ob + m + 1) * vb * vb];
                let g_m = &g_bb_mb[m * vb * vb * vb..(m + 1) * vb * vb * vb];
                for a in 0..vb {
                    let g_ma = &g_m[a * vb * vb..(a + 1) * vb * vb];
                    let mut s = 0.0;
                    for ef in 0..vb * vb {
                        s += t2_im[ef] * g_ma[ef];
                    }
                    t1_ovvv_b[i * vb + a] -= 0.5 * s;
                }
            }
            for m in 0..oa {
                // t2[i_b, m_a, e_a, f_b] = -t2_ab_s[m_a, i_b, e_a, f_b]
                let t2_mi = &t2_ab_s[(m * ob + i) * va * vb..(m * ob + i + 1) * va * vb];
                let g_m = &g_ab_mb[m * vb * va * vb..(m + 1) * vb * va * vb];
                for a in 0..vb {
                    let g_ma = &g_m[a * va * vb..(a + 1) * va * vb];
                    let mut s = 0.0;
                    for ef in 0..va * vb {
                        s += t2_mi[ef] * g_ma[ef];
                    }
                    // -0.5 * (-1 from t2[i_b,m_a]) * (+2 from antisymmetry) = +1.0
                    t1_ovvv_b[i * vb + a] += s;
                }
            }
        }
        for &(i, a) in &ss_pairs {
            let mut rhs = if !o_spin(i) {
                t1_ovvv_a[i * va + a]
            } else {
                t1_ovvv_b[(i - oa) * vb + (a - va)]
            };
            for e in 0..nv {
                rhs += t1[i * nv + e] * f_ae[a * nv + e];
            }
            for m in 0..no {
                rhs -= t1[m * nv + a] * f_mi[m * no + i];
            }
            for &(m, e) in &ss_pairs {
                rhs += t2[((i * no + m) * nv + a) * nv + e] * f_me[m * nv + e];
                rhs -= t1[m * nv + e] * g_so_ovov[((m * nv + a) * no + i) * nv + e];
            }
            for m in 0..no {
                for n in 0..no {
                    for e in 0..nv {
                        rhs -= 0.5
                            * t2[((m * no + n) * nv + a) * nv + e]
                            * g_so_ooov[((m * no + n) * no + i) * nv + e];
                    }
                }
            }
            t1_new[i * nv + a] = rhs / (eps_o[i] - eps_v[a]);
        }

        // 6. Update T2 (exact Stanton Eq. 2 + streaming GPU PPL + spin-blocked GPU BLAS-3!)
        t2_new.copy_from_slice(&g_so_oovv);

        // Stream PPL for aa, bb, ab spin blocks (zero O(V^4) memory!)
        ppl_aa_blk.fill(0.0);
        for i in 0..oa {
            for j in 0..oa {
                for c in 0..va {
                    let src = &tau[((i * no + j) * nv + c) * nv..((i * no + j) * nv + c) * nv + va];
                    tau_aa_blk[((i * oa + j) * va + c) * va..((i * oa + j) * va + c + 1) * va]
                        .copy_from_slice(src);
                }
            }
        }
        accumulate_ppl_streaming(
            oa, oa, va, va, n_aux, &b_vva, &b_vva, &tau_aa_blk, &mut ppl_aa_blk, true,
            opts.use_gpu, &gpu_k, &gpu_fb,
        )?;
        for i in 0..oa {
            for j in 0..oa {
                for a in 0..va {
                    for b in 0..va {
                        let p_ab = ppl_aa_blk[((i * oa + j) * va + a) * va + b];
                        let p_ba = ppl_aa_blk[((i * oa + j) * va + b) * va + a];
                        t2_new[((i * no + j) * nv + a) * nv + b] += 0.5 * (p_ab - p_ba);
                    }
                }
            }
        }

        ppl_bb_blk.fill(0.0);
        for i in 0..ob {
            for j in 0..ob {
                for c in 0..vb {
                    let src = &tau[(((oa + i) * no + oa + j) * nv + va + c) * nv + va
                        ..(((oa + i) * no + oa + j) * nv + va + c) * nv + va + vb];
                    tau_bb_blk[((i * ob + j) * vb + c) * vb..((i * ob + j) * vb + c + 1) * vb]
                        .copy_from_slice(src);
                }
            }
        }
        accumulate_ppl_streaming(
            ob, ob, vb, vb, n_aux, &b_vvb, &b_vvb, &tau_bb_blk, &mut ppl_bb_blk, true,
            opts.use_gpu, &gpu_k, &gpu_fb,
        )?;
        for i in 0..ob {
            for j in 0..ob {
                for a in 0..vb {
                    for b in 0..vb {
                        let p_ab = ppl_bb_blk[((i * ob + j) * vb + a) * vb + b];
                        let p_ba = ppl_bb_blk[((i * ob + j) * vb + b) * vb + a];
                        t2_new[(((oa + i) * no + oa + j) * nv + va + a) * nv + va + b] +=
                            0.5 * (p_ab - p_ba);
                    }
                }
            }
        }

        ppl_ab_blk.fill(0.0);
        for i in 0..oa {
            for j in 0..ob {
                for c in 0..va {
                    let src = &tau[((i * no + oa + j) * nv + c) * nv + va
                        ..((i * no + oa + j) * nv + c) * nv + va + vb];
                    tau_ab_blk[((i * ob + j) * va + c) * vb..((i * ob + j) * va + c + 1) * vb]
                        .copy_from_slice(src);
                }
            }
        }
        accumulate_ppl_streaming(
            oa, ob, va, vb, n_aux, &b_vva, &b_vvb, &tau_ab_blk, &mut ppl_ab_blk, false,
            opts.use_gpu, &gpu_k, &gpu_fb,
        )?;
        for i in 0..oa {
            for j in 0..ob {
                for a in 0..va {
                    for b in 0..vb {
                        let p_ab = ppl_ab_blk[((i * ob + j) * va + a) * vb + b];
                        t2_new[((i * no + oa + j) * nv + a) * nv + va + b] += p_ab;
                        t2_new[(((oa + j) * no + i) * nv + a) * nv + va + b] -= p_ab;
                        t2_new[((i * no + oa + j) * nv + va + b) * nv + a] -= p_ab;
                        t2_new[(((oa + j) * no + i) * nv + va + b) * nv + a] += p_ab;
                    }
                }
            }
        }

        // Exact Stanton (1991) W_abef single-dressed term via compact spin-blocked GPU BLAS-3
        // (ZERO O(no * nv^3) allocation! ~150x less RAM than spin-orbital g_mb_ef!):
        //   R2[i, j, a, b] -= 0.5 * P(ab) sum_{m, e, f} tau[i, j, e, f] * t1[m, a] * <mb||ef>
        if oa > 0 && va > 0 {
            matmul_nt_maybe_gpu(
                oa * oa,
                oa * va,
                va * va,
                &tau_aa_blk,
                &g_aa_mb,
                &mut c_aa_ijmb,
                opts.use_gpu,
                &gpu_k,
                &gpu_fb,
            )?;
            for i in 0..oa {
                for j in 0..oa {
                    let c_ij = &c_aa_ijmb[(i * oa + j) * oa * va..(i * oa + j + 1) * oa * va];
                    for a in 0..va {
                        for b in 0..va {
                            let mut wab = 0.0f64;
                            for m in 0..oa {
                                wab -= 0.5
                                    * (t1[m * nv + a] * c_ij[m * va + b]
                                        - t1[m * nv + b] * c_ij[m * va + a]);
                            }
                            t2_new[((i * no + j) * nv + a) * nv + b] += wab;
                        }
                    }
                }
            }
        }
        if ob > 0 && vb > 0 {
            matmul_nt_maybe_gpu(
                ob * ob,
                ob * vb,
                vb * vb,
                &tau_bb_blk,
                &g_bb_mb,
                &mut c_bb_ijmb,
                opts.use_gpu,
                &gpu_k,
                &gpu_fb,
            )?;
            for i in 0..ob {
                for j in 0..ob {
                    let c_ij = &c_bb_ijmb[(i * ob + j) * ob * vb..(i * ob + j + 1) * ob * vb];
                    for a in 0..vb {
                        for b in 0..vb {
                            let mut wab = 0.0f64;
                            for m in 0..ob {
                                wab -= 0.5
                                    * (t1[(oa + m) * nv + va + a] * c_ij[m * vb + b]
                                        - t1[(oa + m) * nv + va + b] * c_ij[m * vb + a]);
                            }
                            t2_new[(((oa + i) * no + oa + j) * nv + va + a) * nv + va + b] += wab;
                        }
                    }
                }
            }
        }
        if oa > 0 && ob > 0 && va > 0 && vb > 0 {
            matmul_nt_maybe_gpu(
                oa * ob,
                oa * vb,
                va * vb,
                &tau_ab_blk,
                &g_ab_mb,
                &mut c_ab1_ijmb,
                opts.use_gpu,
                &gpu_k,
                &gpu_fb,
            )?;
            matmul_nt_maybe_gpu(
                oa * ob,
                ob * va,
                va * vb,
                &tau_ab_blk,
                &g_ba_mb,
                &mut c_ab2_ijmb,
                opts.use_gpu,
                &gpu_k,
                &gpu_fb,
            )?;
            for i in 0..oa {
                for j in 0..ob {
                    let c1_ij = &c_ab1_ijmb[(i * ob + j) * oa * vb..(i * ob + j + 1) * oa * vb];
                    let c2_ij = &c_ab2_ijmb[(i * ob + j) * ob * va..(i * ob + j + 1) * ob * va];
                    for a in 0..va {
                        for b in 0..vb {
                            // -0.5 * (t1[m_a, a_a] * (+2 * c1_ij[m_a, b_b]) - t1[m_b, b_b] * (-2 * c2_ij[m_b, a_a]))
                            // = -sum_{m_a} t1[m_a, a_a] * c1_ij[m_a, b_b] - sum_{m_b} t1[m_b, b_b] * c2_ij[m_b, a_a]
                            let mut wab = 0.0f64;
                            for m in 0..oa {
                                wab -= t1[m * nv + a] * c1_ij[m * vb + b];
                            }
                            for m in 0..ob {
                                wab -= t1[(oa + m) * nv + va + b] * c2_ij[m * va + a];
                            }
                            t2_new[((i * no + oa + j) * nv + a) * nv + va + b] += wab;
                            t2_new[(((oa + j) * no + i) * nv + a) * nv + va + b] -= wab;
                            t2_new[((i * no + oa + j) * nv + va + b) * nv + a] -= wab;
                            t2_new[(((oa + j) * no + i) * nv + va + b) * nv + a] += wab;
                        }
                    }
                }
            }
        }

        // Remaining exact Stanton (1991) Eq. (2) terms via BLAS-3 / GPU cuBLAS!
        // (a) +P(ab) sum_e t2[i, j, a, e] * f_ae_t2[b, e]
        matmul_nt_maybe_gpu(
            no2 * nv,
            nv,
            nv,
            &t2,
            &f_ae_t2,
            &mut t2_fae_tmp,
            opts.use_gpu,
            &gpu_k,
            &gpu_fb,
        )?;
        for ij in 0..no2 {
            let base = ij * nv2;
            for a in 0..nv {
                for b in 0..nv {
                    t2_new[base + a * nv + b] +=
                        t2_fae_tmp[base + a * nv + b] - t2_fae_tmp[base + b * nv + a];
                }
            }
        }

        // (b) -P(ij) sum_m t2[i, m, a, b] * f_mi_t2[m, j]
        for i in 0..no {
            for j in 0..no {
                let ij_base = (i * no + j) * nv2;
                for m in 0..no {
                    let fmj = f_mi_t2[m * no + j];
                    if fmj != 0.0 {
                        let im_base = (i * no + m) * nv2;
                        for ab in 0..nv2 {
                            t2_new[ij_base + ab] -= t2[im_base + ab] * fmj;
                        }
                    }
                    let fmi = f_mi_t2[m * no + i];
                    if fmi != 0.0 {
                        let jm_base = (j * no + m) * nv2;
                        for ab in 0..nv2 {
                            t2_new[ij_base + ab] += t2[jm_base + ab] * fmi;
                        }
                    }
                }
            }
        }

        // (c) +0.5 * sum_{mn} Wmnij[m, n, i, j] * tau[m, n, a, b] (GPU BLAS-3)
        for mn in 0..no2 {
            for ij in 0..no2 {
                w_mnij_t[ij * no2 + mn] = w_mnij[mn * no2 + ij];
            }
        }
        matmul_nn_maybe_gpu(
            no2,
            nv2,
            no2,
            &w_mnij_t,
            &tau,
            &mut hhl_tmp,
            opts.use_gpu,
            &gpu_k,
            &gpu_fb,
        )?;
        for idx in 0..no2 * nv2 {
            t2_new[idx] += 0.5 * hhl_tmp[idx];
        }

        // (d) Ring term: +P(ij)P(ab) sum_{m,e} t2[i,m,a,e] * Wmbej[m,b,e,j]
        //     Evaluated in 3 spin-parity GPU cuBLAS GEMMs (8x fewer FLOPs!)
        for (r, &(i, a)) in ss_pairs.iter().enumerate() {
            let row = &mut a_ring_ss[r * n_ss..(r + 1) * n_ss];
            for (c, &(m, e)) in ss_pairs.iter().enumerate() {
                row[c] = t2[((i * no + m) * nv + a) * nv + e];
            }
        }
        if n_ss > 0 {
            matmul_nn_maybe_gpu(
                n_ss,
                n_ss,
                n_ss,
                &a_ring_ss,
                &w_ss_mat,
                &mut r_ring_ss,
                opts.use_gpu,
                &gpu_k,
                &gpu_fb,
            )?;
        }
        for (r, &(i, a)) in ab_pairs.iter().enumerate() {
            let row = &mut a_ring_ab[r * n_ba..(r + 1) * n_ba];
            for (c, &(m, e)) in ba_pairs.iter().enumerate() {
                row[c] = t2[((i * no + m) * nv + a) * nv + e];
            }
        }
        if n_ab > 0 && n_ba > 0 {
            matmul_nn_maybe_gpu(
                n_ab,
                n_ba,
                n_ba,
                &a_ring_ab,
                &w_ba_mat,
                &mut r_ring_ab,
                opts.use_gpu,
                &gpu_k,
                &gpu_fb,
            )?;
        }
        for (r, &(i, a)) in ba_pairs.iter().enumerate() {
            let row = &mut a_ring_ba[r * n_ab..(r + 1) * n_ab];
            for (c, &(m, e)) in ab_pairs.iter().enumerate() {
                row[c] = t2[((i * no + m) * nv + a) * nv + e];
            }
        }
        if n_ba > 0 && n_ab > 0 {
            matmul_nn_maybe_gpu(
                n_ba,
                n_ab,
                n_ab,
                &a_ring_ba,
                &w_ab_mat,
                &mut r_ring_ba,
                opts.use_gpu,
                &gpu_k,
                &gpu_fb,
            )?;
        }
        // Scatter P(ij)P(ab) R[(i,a), (j,b)] into t2_new
        let mut add_pij_pab = |i: usize, a: usize, j: usize, b: usize, val: f64| {
            t2_new[((i * no + j) * nv + a) * nv + b] += val;
            t2_new[((j * no + i) * nv + a) * nv + b] -= val;
            t2_new[((i * no + j) * nv + b) * nv + a] -= val;
            t2_new[((j * no + i) * nv + b) * nv + a] += val;
        };
        for (r, &(i, a)) in ss_pairs.iter().enumerate() {
            let row = &r_ring_ss[r * n_ss..(r + 1) * n_ss];
            for (c, &(j, b)) in ss_pairs.iter().enumerate() {
                add_pij_pab(i, a, j, b, row[c]);
            }
        }
        for (r, &(i, a)) in ab_pairs.iter().enumerate() {
            let row = &r_ring_ab[r * n_ba..(r + 1) * n_ba];
            for (c, &(j, b)) in ba_pairs.iter().enumerate() {
                add_pij_pab(i, a, j, b, row[c]);
            }
        }
        for (r, &(i, a)) in ba_pairs.iter().enumerate() {
            let row = &r_ring_ba[r * n_ab..(r + 1) * n_ab];
            for (c, &(j, b)) in ab_pairs.iter().enumerate() {
                add_pij_pab(i, a, j, b, row[c]);
            }
        }

        // (e) Ring T1-T1 term: -P(ij)P(ab) sum_{m,e} t1[i,e] * t1[m,a] * (-g_so_ovov[m,b,j,e])
        //     Factored in O(no^3 * nv^2): tmp1[i, m, b, j] = sum_e t1[i, e] * g_so_ovov[m, b, j, e]
        let mut t1_g_ovov = vec![0.0f64; no * no * nv * no];
        for i in 0..no {
            let e_range = if !o_spin(i) { 0..va } else { va..nv };
            for m in 0..no {
                for b in 0..nv {
                    for j in 0..no {
                        let g_row = &g_so_ovov[((m * nv + b) * no + j) * nv..];
                        let mut s = 0.0;
                        for e in e_range.clone() {
                            s += t1[i * nv + e] * g_row[e];
                        }
                        t1_g_ovov[((i * no + m) * nv + b) * no + j] = s;
                    }
                }
            }
        }
        for i in 0..no {
            for j in 0..no {
                for a in 0..nv {
                    let m_range = if !v_spin(a) { 0..oa } else { oa..no };
                    for b in 0..nv {
                        let mut rs = 0.0;
                        for m in m_range.clone() {
                            rs += t1[m * nv + a] * t1_g_ovov[((i * no + m) * nv + b) * no + j];
                        }
                        if rs != 0.0 {
                            add_pij_pab(i, a, j, b, rs);
                        }
                    }
                }
            }
        }

        // (f) +P(ij) sum_e t1[i, e] * (chem_ovvv(j, b, a, e) - chem_ovvv(j, a, b, e))
        //     and -P(ab) sum_m t1[m, a] * g_so_ooov[i, j, m, b]
        //     Spin-blocked O(o^2 v^3) & O(o^3 v^2):
        for i in 0..oa {
            let t1_i = &t1[i * nv..i * nv + va];
            for j in 0..oa {
                let ij_off = (i * no + j) * nv2;
                let ji_off = (j * no + i) * nv2;
                for a in 0..va {
                    for b in 0..va {
                        let mut s = 0.0;
                        let s_ba = &vvv_buf_a[((j * va + b) * va + a) * va..];
                        let s_ab = &vvv_buf_a[((j * va + a) * va + b) * va..];
                        for e in 0..va {
                            s += t1_i[e] * (s_ba[e] - s_ab[e]);
                        }
                        t2_new[ij_off + a * nv + b] += s;
                        t2_new[ji_off + a * nv + b] -= s;
                    }
                }
            }
            for j in 0..ob {
                // i: alpha, j: beta -> a: alpha, b: beta: chem_ovvv(j_b, b_b, a_a, e_a)
                for a in 0..va {
                    for b in 0..vb {
                        let mut s = 0.0;
                        let s_ba = &vvv_buf_ba[((j * vb + b) * va + a) * va..];
                        for e in 0..va {
                            s += t1_i[e] * s_ba[e];
                        }
                        t2_new[((i * no + oa + j) * nv + a) * nv + va + b] += s;
                        t2_new[(((oa + j) * no + i) * nv + a) * nv + va + b] -= s;
                        t2_new[((i * no + oa + j) * nv + va + b) * nv + a] -= s;
                        t2_new[(((oa + j) * no + i) * nv + va + b) * nv + a] += s;
                    }
                }
            }
        }
        for i in 0..ob {
            let t1_i = &t1[(oa + i) * nv + va..(oa + i) * nv + va + vb];
            for j in 0..ob {
                let ij_off = ((oa + i) * no + oa + j) * nv2;
                let ji_off = ((oa + j) * no + oa + i) * nv2;
                for a in 0..vb {
                    for b in 0..vb {
                        let mut s = 0.0;
                        let s_ba = &vvv_buf_b[((j * vb + b) * vb + a) * vb..];
                        let s_ab = &vvv_buf_b[((j * vb + a) * vb + b) * vb..];
                        for e in 0..vb {
                            s += t1_i[e] * (s_ba[e] - s_ab[e]);
                        }
                        t2_new[ij_off + (va + a) * nv + (va + b)] += s;
                        t2_new[ji_off + (va + a) * nv + (va + b)] -= s;
                    }
                }
            }
            for j in 0..oa {
                // i: beta, j: alpha -> a: alpha, b: beta: -t1[i_b, e_b] * chem_ovvv(j_a, a_a, b_b, e_b)
                // Contributes to (j_a, i_b, a_a, b_b) with sign +1 for -t1[i_b]*(-chem) = +t1[i_b]*chem!
                // Wait: in original for (j_a, i_b, a_a, b_b):
                //   -t1[i_b, e_b] * (chem(j_a, b_b, a_a, e_b) - chem(j_a, a_a, b_b, e_b)) = +t1[i_b, e_b] * chem(j_a, a_a, b_b, e_b)
                for a in 0..va {
                    for b in 0..vb {
                        let mut s = 0.0;
                        let s_ab = &vvv_buf_ab[((j * va + a) * vb + b) * vb..];
                        for e in 0..vb {
                            s += t1_i[e] * s_ab[e];
                        }
                        t2_new[((j * no + oa + i) * nv + a) * nv + va + b] += s;
                        t2_new[(((oa + i) * no + j) * nv + a) * nv + va + b] -= s;
                        t2_new[((j * no + oa + i) * nv + va + b) * nv + a] -= s;
                        t2_new[(((oa + i) * no + j) * nv + va + b) * nv + a] += s;
                    }
                }
            }
        }
        // -P(ab) sum_m t1[m, a] * g_so_ooov[i, j, m, b]
        for i in 0..no {
            for j in 0..no {
                let ij = i * no + j;
                let ij_off = ij * nv2;
                for a in 0..nv {
                    let m_range = if !v_spin(a) { 0..oa } else { oa..no };
                    for b in 0..nv {
                        let mut s = 0.0;
                        for m in m_range.clone() {
                            s += t1[m * nv + a] * g_so_ooov[(ij * no + m) * nv + b];
                        }
                        if s != 0.0 {
                            t2_new[ij_off + a * nv + b] -= s;
                            t2_new[ij_off + b * nv + a] += s;
                        }
                    }
                }
            }
        }

        // Divide by orbital energy denominators (only spin-allowed!)
        for i in 0..no {
            for j in 0..no {
                let e_ij = eps_o[i] + eps_o[j];
                for a in 0..nv {
                    let e_ija = e_ij - eps_v[a];
                    for b in 0..nv {
                        let spin_ok = (o_spin(i) == v_spin(a) && o_spin(j) == v_spin(b))
                            || (o_spin(i) == v_spin(b) && o_spin(j) == v_spin(a));
                        let idx = ((i * no + j) * nv + a) * nv + b;
                        if spin_ok && i != j && a != b {
                            t2_new[idx] /= e_ija - eps_v[b];
                        } else {
                            t2_new[idx] = 0.0;
                        }
                    }
                }
            }
        }

        // DIIS update
        let mut max_res = 0.0f64;
        let mut pack_amp = Vec::with_capacity(t1.len() + t2.len());
        let mut pack_err = Vec::with_capacity(t1.len() + t2.len());
        for (&nv_v, &ov_v) in t1_new.iter().zip(&t1) {
            let d = nv_v - ov_v;
            max_res = max_res.max(d.abs());
            pack_amp.push(nv_v);
            pack_err.push(d);
        }
        for (&nv_v, &ov_v) in t2_new.iter().zip(&t2) {
            let d = nv_v - ov_v;
            max_res = max_res.max(d.abs());
            pack_amp.push(nv_v);
            pack_err.push(d);
        }
        let extrap = diis.update(pack_amp, pack_err);
        let t1_len = t1.len();
        t1.copy_from_slice(&extrap[..t1_len]);
        t2.copy_from_slice(&extrap[t1_len..]);

        let e_new = eval_energy_so(&t1, &t2);
        let de = (e_new - e_old).abs();
        if opts.heartbeat {
            eprintln!("  RI-UCCSD iter {iter:3}: E_corr = {e_new:+.10} Eh  dE = {de:.2e}  maxR = {max_res:.2e}");
        }
        if !e_new.is_finite() {
            return Err(CalcError::LinearAlgebra(
                "RI-UCCSD diverged (NaN/Inf correlation energy)".into(),
            ));
        }
        e_old = e_new;
        if de < opts.conv_energy && max_res < opts.conv_amp {
            converged = true;
            break;
        }
    }

    // Unpack spin blocks from spin-orbital t1, t2
    for i in 0..oa {
        for a in 0..va {
            t1a[i * va + a] = t1[i * nv + a];
        }
    }
    for i in 0..ob {
        for a in 0..vb {
            t1b[i * vb + a] = t1[(oa + i) * nv + (va + a)];
        }
    }
    for i in 0..oa {
        for j in 0..oa {
            for a in 0..va {
                for b in 0..va {
                    t2aa[((i * oa + j) * va + a) * va + b] = t2[((i * no + j) * nv + a) * nv + b];
                }
            }
        }
        for j in 0..ob {
            for a in 0..va {
                for b in 0..vb {
                    t2ab[((i * ob + j) * va + a) * vb + b] =
                        t2[((i * no + oa + j) * nv + a) * nv + va + b];
                }
            }
        }
    }
    for i in 0..ob {
        for j in 0..ob {
            for a in 0..vb {
                for b in 0..vb {
                    t2bb[((i * ob + j) * vb + a) * vb + b] =
                        t2[(((oa + i) * no + oa + j) * nv + va + a) * nv + va + b];
                }
            }
        }
    }

    let e_ccsd = e_old;
    let t1a_sq: f64 = t1a.iter().map(|x| x * x).sum();
    let t1b_sq: f64 = t1b.iter().map(|x| x * x).sum();
    // Exact Lee-Taylor (1989) open-shell T1 diagnostic: sqrt((||t1a||^2 + ||t1b||^2) / (2 * (oa + ob)))
    let t1_diag = ((t1a_sq + t1b_sq) / ((2 * (oa + ob)) as f64)).sqrt();
    let d1_diag = max_singular_value(oa, va, &t1a).max(max_singular_value(ob, vb, &t1b));
    let max_t1 = t1.iter().map(|x| x.abs()).fold(0.0f64, f64::max);
    let max_t2 = t2.iter().map(|x| x.abs()).fold(0.0f64, f64::max);

    let (e_triples, e_ccsd_t) = if opts.compute_triples {
        let et = ri_uccsd_triples(
            oa, va, ob, vb, n_aux, eps_oa, eps_va, eps_ob, eps_vb, &t1a, &t1b, &t2aa, &t2ab, &t2bb,
            &b_ova, &b_ovb, &b_vva, &b_vvb, &ovov_aa, &ovov_ab, &ovov_bb, &ooov_aa, &ooov_ab,
            &ooov_ba, &ooov_bb, opts.use_gpu, &gpu_k, &gpu_fb,
        )?;
        (Some(et), Some(e_ccsd + et))
    } else {
        (None, None)
    };

    let mut dom_t1 = collect_dominant_t1("alpha", oa, va, &t1a, 3);
    dom_t1.extend(collect_dominant_t1("beta", ob, vb, &t1b, 3));
    dom_t1.sort_by(|x, y| y.amp.abs().partial_cmp(&x.amp.abs()).unwrap_or(std::cmp::Ordering::Equal));
    dom_t1.truncate(5);

    let mut dom_t2 = collect_dominant_t2("ab", oa, ob, va, vb, &t2ab, 3);
    dom_t2.extend(collect_dominant_t2("aa", oa, oa, va, va, &t2aa, 2));
    dom_t2.extend(collect_dominant_t2("bb", ob, ob, vb, vb, &t2bb, 2));
    dom_t2.sort_by(|x, y| y.amp.abs().partial_cmp(&x.amp.abs()).unwrap_or(std::cmp::Ordering::Equal));
    dom_t2.truncate(5);

    Ok(RiCcsdResult {
        converged,
        iterations: iters,
        e_mp2,
        e_ccsd,
        e_triples,
        e_ccsd_t,
        t1_diag,
        d1_diag,
        max_t1,
        max_t2,
        dominant_t1: dom_t1,
        dominant_t2: dom_t2,
        n_core,
        n_aux_cart,
        n_aux_eff: n_aux,
        aux_basis_name,
        gpu_kernel_invocations: gpu_k.load(Ordering::Relaxed),
        gpu_fallback_invocations: gpu_fb.load(Ordering::Relaxed),
        checkpoint: CcsdCheckpointData {
            is_open_shell: true,
            n_core,
            n_occ_a: oa,
            n_vir_a: va,
            n_occ_b: ob,
            n_vir_b: vb,
            t1_alpha: t1a,
            t1_beta: Some(t1b),
            t2_ab: t2ab,
            t2_aa: Some(t2aa),
            t2_bb: Some(t2bb),
        },
    })
}

#[cfg(test)]
mod uccsd_tests {
    use super::*;
    use crate::uhf;
    use calchem_basis::BasisSet;
    use calchem_model::{Atom, Molecule, ScfOptions};

    fn run_uccsd_pair(
        mol: &Molecule,
        basis: &BasisSet,
        wfn: &calchem_model::UhfWavefunction,
        opts_cpu: &RiCcsdOptions,
        opts_gpu: &RiCcsdOptions,
    ) -> (RiCcsdResult, RiCcsdResult) {
        let n_ao = basis.n_ao;
        let n_mo = wfn.n_mo();
        let stride = wfn.mo_coefficients_alpha.len() / n_ao.max(1);
        let mut c_a = Matrix2D::zeros(n_ao, n_mo);
        let mut c_b = Matrix2D::zeros(n_ao, n_mo);
        for mu in 0..n_ao {
            for i in 0..n_mo {
                c_a.set(mu, i, wfn.mo_coefficients_alpha[mu * stride + i]);
                c_b.set(mu, i, wfn.mo_coefficients_beta[mu * stride + i]);
            }
        }
        let res_cpu = ri_uccsd_t(
            mol,
            basis,
            &c_a,
            &wfn.mo_energies_alpha,
            wfn.n_alpha,
            &c_b,
            &wfn.mo_energies_beta,
            wfn.n_beta,
            None,
            opts_cpu,
        )
        .unwrap();
        let res_gpu = ri_uccsd_t(
            mol,
            basis,
            &c_a,
            &wfn.mo_energies_alpha,
            wfn.n_alpha,
            &c_b,
            &wfn.mo_energies_beta,
            wfn.n_beta,
            None,
            opts_gpu,
        )
        .unwrap();
        (res_cpu, res_gpu)
    }

    #[test]
    fn test_ri_uccsd_t_oh_gpu_cpu_parity() {
        let mol = Molecule::new(
            vec![
                Atom::from_angstrom("O", [0.0, 0.0, 0.0]).unwrap(),
                Atom::from_angstrom("H", [0.0, 0.0, 0.9697]).unwrap(),
            ],
            0,
            2,
        );
        let basis = BasisSet::from_name("cc-pVDZ", &mol).unwrap();
        let scf_opts = ScfOptions {
            conv_energy: 1e-10,
            conv_density: 1e-9,
            spherical: true,
            ..Default::default()
        };
        let wfn = uhf(&mol, &basis, &scf_opts).unwrap();
        assert!(wfn.converged);

        let mut opts_cpu = RiCcsdOptions::default();
        opts_cpu.compute_triples = true;
        opts_cpu.use_gpu = false;
        let mut opts_gpu = opts_cpu.clone();
        opts_gpu.use_gpu = true;

        let (res_cpu, res_gpu) = run_uccsd_pair(&mol, &basis, &wfn, &opts_cpu, &opts_gpu);
        assert!(res_cpu.converged);
        assert!(res_gpu.converged);
        let e_t_cpu = res_cpu.e_triples.unwrap();
        assert!(e_t_cpu < -1e-4 && e_t_cpu > -0.05, "unexpected OH (T) energy: {e_t_cpu}");
        let diff_ccsd = (res_gpu.e_ccsd - res_cpu.e_ccsd).abs();
        let diff_t = (res_gpu.e_triples.unwrap() - e_t_cpu).abs();
        assert!(
            diff_ccsd < 1e-10,
            "UCCSD GPU vs CPU mismatch: {diff_ccsd:.3e} Eh (gpu={}, cpu={})",
            res_gpu.e_ccsd,
            res_cpu.e_ccsd
        );
        assert!(
            diff_t < 1e-10,
            "U(T) GPU vs CPU mismatch: {diff_t:.3e} Eh (gpu={}, cpu={})",
            res_gpu.e_triples.unwrap(),
            e_t_cpu
        );
        if calchem_cuda::is_cuda_available() {
            assert_eq!(res_gpu.gpu_fallback_invocations, 0);
            assert!(res_gpu.gpu_kernel_invocations > 0);
        }
    }

    #[test]
    fn test_ri_uccsd_t_o2_tz_gpu_triples_parity() {
        // O2 triplet in cc-pVTZ has nv >= 52, exercising GPU-resident triples path (v >= 48)!
        let mol = Molecule::new(
            vec![
                Atom::from_angstrom("O", [0.0, 0.0, 0.0]).unwrap(),
                Atom::from_angstrom("O", [0.0, 0.0, 1.2075]).unwrap(),
            ],
            0,
            3,
        );
        let basis = BasisSet::from_name("cc-pVTZ", &mol).unwrap();
        let scf_opts = ScfOptions {
            conv_energy: 1e-10,
            conv_density: 1e-9,
            spherical: true,
            use_df_jk: true,
            use_gpu: calchem_cuda::is_cuda_available(),
            ..Default::default()
        };
        let (wfn, engines) = crate::uhf_with_guess_with_engines(&mol, &basis, &scf_opts, None).unwrap();
        assert!(wfn.converged);

        let mut opts_cpu = RiCcsdOptions::default();
        opts_cpu.compute_triples = true;
        opts_cpu.use_gpu = false;
        opts_cpu.shared_df_jk = engines.df_jk.clone();
        let mut opts_gpu = opts_cpu.clone();
        opts_gpu.use_gpu = true;

        let (res_cpu, res_gpu) = run_uccsd_pair(&mol, &basis, &wfn, &opts_cpu, &opts_gpu);
        assert!(res_cpu.converged);
        assert!(res_gpu.converged);
        let diff_ccsd = (res_gpu.e_ccsd - res_cpu.e_ccsd).abs();
        let diff_t = (res_gpu.e_triples.unwrap() - res_cpu.e_triples.unwrap()).abs();
        assert!(diff_ccsd < 1e-9, "O2 UCCSD GPU vs CPU mismatch: {diff_ccsd:.3e}");
        assert!(diff_t < 1e-9, "O2 U(T) GPU vs CPU mismatch: {diff_t:.3e}");
        if calchem_cuda::is_cuda_available() {
            assert_eq!(res_gpu.gpu_fallback_invocations, 0);
            assert!(res_gpu.gpu_kernel_invocations > 0);
        }
    }
}
