//! Domain-Based Local Pair Natural Orbital (`DLPNO`) linear-scaling electron correlation engine.
//!
//! Implements the closed-shell Neese–Riplinger–Pinski DLPNO framework
//! (*J. Chem. Phys.* **2013**, *138*, 034106; *139*, 134101; *2015*, *143*, 034108):
//! - Occupied valence orbital localization via Löwdin Pipek–Mezey (default) or Foster–Boys
//! - Projected Atomic Orbitals (`PAOs`), Differential Overlap Integral (`DOI`) domains
//!   $\mathcal{D}(i)$ / $\mathcal{D}(ij)$, and local auxiliary fitting domains $\mathcal{F}(ij)$
//! - Semi-canonical MP2 pair screening into Strong, Weak, and Dropped pairs
//! - Pair Natural Orbital (`PNO`) compression with exact $\Delta E_{\text{PNO}}$ truncation correction
//! - Iterative local `DLPNO-MP2` with non-diagonal LMO Fock coupling and DIIS
//! - Closed-shell $T_1$-dressed `DLPNO-CCSD` in the Strong-pair PNO space
//! - Semi-canonical perturbative triples `DLPNO-CCSD(T0)` in Triple Natural Orbital (`TNO`) space
//!
//! Memory discipline:
//! - Strictly avoids global $O(N^4)$ or full-virtual $O(N_{\text{occ}}^2 N_{\text{vir}}^2)$ tensors
//! - Connected-component global auxiliary domains guarantee exact size consistency at separation
//! - GPU `cuBLAS` acceleration respects `CALCHEM_MAX_GPU_MEM_MB` with graceful CPU fallback

use crate::localize::{localize_occupied_orbitals, LocalizationMethod};
use crate::mp2::{active_shell_pairs, default_frozen_core_orbitals};
use calchem_basis::spherical::shell_cart_to_sph;
use calchem_basis::{BasisSet, ShellType};
use calchem_dft::ao_grid::{eval_aos_grad, PrecomputedAoShell};
use calchem_dft::{GridLevel, MolecularGrid};
use calchem_int::compute_overlap;
use calchem_int::density_fitting::{
    compute_2center_coulomb_metric, project_aux_metric_to_spherical, shell_3center_block_into,
    AuxiliaryBasisSet, DfJkEngine,
};
use calchem_model::{CalcError, Molecule};
use calchem_tensor::{eigh_symmetric, gemm_nn_into, gemm_nt_into, gemm_tn_into, Matrix2D};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};

/// DLPNO accuracy tier controlling PNO, pair, domain, and TNO truncation thresholds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PnoTier {
    Loose,
    #[default]
    Normal,
    Tight,
    /// Zero-truncation mathematical limit (all domains full, all pairs strong, all PNOs/TNOs kept).
    Exact,
}

impl PnoTier {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Loose => "loose",
            Self::Normal => "normal",
            Self::Tight => "tight",
            Self::Exact => "exact",
        }
    }

    pub fn from_name(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().replace(['_', '-'], "").as_str() {
            "loose" | "loosepno" => Ok(Self::Loose),
            "normal" | "normalpno" | "default" => Ok(Self::Normal),
            "tight" | "tightpno" => Ok(Self::Tight),
            "exact" | "full" | "zero" => Ok(Self::Exact),
            other => Err(format!(
                "Unknown --pno-tier '{other}'; expected loose, normal, tight, or exact"
            )),
        }
    }

    pub fn thresholds(self) -> DlpnoThresholds {
        match self {
            Self::Loose => DlpnoThresholds {
                tcut_pno: 1.0e-6,
                tcut_pairs: 1.0e-3,
                tcut_pairs_weak: 1.0e-6,
                tcut_do: 2.0e-2,
                tcut_mkn: 1.0e-3,
                tcut_pno_singles: 3.0e-8,
                tcut_tno: 1.0e-8,
                tcut_tno_weak: 1.0e-7,
                pno_energy_completeness: 0.990,
                lindep_pao: 1.0e-6,
            },
            Self::Normal => DlpnoThresholds {
                tcut_pno: 3.33e-7,
                tcut_pairs: 1.0e-4,
                tcut_pairs_weak: 1.0e-7,
                tcut_do: 1.0e-2,
                tcut_mkn: 1.0e-3,
                tcut_pno_singles: 1.0e-8,
                tcut_tno: 1.0e-9,
                tcut_tno_weak: 1.0e-8,
                pno_energy_completeness: 0.993,
                lindep_pao: 1.0e-6,
            },
            Self::Tight => DlpnoThresholds {
                tcut_pno: 1.0e-7,
                tcut_pairs: 1.0e-5,
                tcut_pairs_weak: 1.0e-8,
                tcut_do: 5.0e-3,
                tcut_mkn: 1.0e-4,
                tcut_pno_singles: 3.0e-9,
                tcut_tno: 1.0e-9,
                tcut_tno_weak: 1.0e-8,
                pno_energy_completeness: 0.9985,
                lindep_pao: 1.0e-6,
            },
            Self::Exact => DlpnoThresholds {
                tcut_pno: 0.0,
                tcut_pairs: 0.0,
                tcut_pairs_weak: 0.0,
                tcut_do: 0.0,
                tcut_mkn: 0.0,
                tcut_pno_singles: 0.0,
                tcut_tno: 0.0,
                tcut_tno_weak: 0.0,
                pno_energy_completeness: 1.0,
                lindep_pao: 1.0e-10,
            },
        }
    }
}

/// Numerical threshold bundle for a DLPNO tier.
#[derive(Debug, Clone, Copy)]
pub struct DlpnoThresholds {
    pub tcut_pno: f64,
    pub tcut_pairs: f64,
    pub tcut_pairs_weak: f64,
    pub tcut_do: f64,
    pub tcut_mkn: f64,
    pub tcut_pno_singles: f64,
    pub tcut_tno: f64,
    pub tcut_tno_weak: f64,
    pub pno_energy_completeness: f64,
    pub lindep_pao: f64,
}

/// Target correlation level for [`run_dlpno`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DlpnoLevel {
    Mp2,
    Ccsd,
    CcsdT0,
}

impl DlpnoLevel {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Mp2 => "dlpno_mp2",
            Self::Ccsd => "dlpno_ccsd",
            Self::CcsdT0 => "dlpno_ccsd_t0",
        }
    }
}

/// Execution options for [`run_dlpno`].
#[derive(Clone)]
pub struct DlpnoOptions {
    pub level: DlpnoLevel,
    pub tier: PnoTier,
    pub localize: LocalizationMethod,
    pub frozen_core: bool,
    pub use_gpu: bool,
    pub max_iter: usize,
    pub conv_energy: f64,
    pub conv_amp: f64,
    pub diis_max_vecs: usize,
    pub heartbeat: bool,
    pub shared_df_jk: Option<Arc<DfJkEngine>>,
    /// Internal test hook: skip orbital localization (keep canonical MOs) for exact `(T0)` parity tests.
    pub skip_localization: bool,
}

impl Default for DlpnoOptions {
    fn default() -> Self {
        Self {
            level: DlpnoLevel::CcsdT0,
            tier: PnoTier::Normal,
            localize: LocalizationMethod::PipekMezey,
            frozen_core: true,
            use_gpu: false,
            max_iter: 80,
            conv_energy: 1e-8,
            conv_amp: 1e-6,
            diis_max_vecs: 6,
            heartbeat: false,
            shared_df_jk: None,
            skip_localization: false,
        }
    }
}

/// Output energies, compression metrics, and hardware telemetry from [`run_dlpno`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DlpnoResult {
    pub converged: bool,
    pub iterations: usize,
    pub lmp2_iterations: usize,
    pub e_lmp2_eh: f64,
    pub e_strong_ccsd_eh: f64,
    pub e_weak_mp2_eh: f64,
    pub e_pno_corr_eh: f64,
    pub e_t0_eh: f64,
    pub e_corr_eh: f64,
    pub n_core: usize,
    pub n_occ_corr: usize,
    pub n_vir: usize,
    pub n_pairs_total: usize,
    pub n_pairs_strong: usize,
    pub n_pairs_weak: usize,
    pub n_triples: usize,
    pub avg_pnos_per_pair: f64,
    pub max_pnos_per_pair: usize,
    pub pno_compression_ratio: f64,
    pub pno_fraction_retained: f64,
    pub lmo_unitarity_err: f64,
    pub lmo_avg_atoms: f64,
    pub lmo_avg_spread_bohr: f64,
    pub lmo_sweeps: usize,
    pub aux_basis_name: String,
    pub n_aux_cart: usize,
    pub n_aux_sph: usize,
    pub gpu_kernel_invocations: usize,
    pub gpu_fallback_invocations: usize,
    pub peak_ram_mib: f64,
}

/// Portable peak resident memory (MiB) query for telemetry reporting.
pub fn current_peak_ram_mib() -> f64 {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct ProcessMemoryCounters {
            cb: u32,
            page_fault_count: u32,
            peak_working_set_size: usize,
            working_set_size: usize,
            quota_peak_paged_pool_usage: usize,
            quota_paged_pool_usage: usize,
            quota_peak_non_paged_pool_usage: usize,
            quota_non_paged_pool_usage: usize,
            pagefile_usage: usize,
            peak_pagefile_usage: usize,
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentProcess() -> *mut std::ffi::c_void;
            fn K32GetProcessMemoryInfo(
                process: *mut std::ffi::c_void,
                ppsmem_counters: *mut ProcessMemoryCounters,
                cb: u32,
            ) -> i32;
        }
        unsafe {
            let mut pmc = std::mem::zeroed::<ProcessMemoryCounters>();
            pmc.cb = std::mem::size_of::<ProcessMemoryCounters>() as u32;
            if K32GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb) != 0 {
                return (pmc.peak_working_set_size as f64) / (1024.0 * 1024.0);
            }
        }
        0.0
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(txt) = std::fs::read_to_string("/proc/self/status") {
            for line in txt.lines() {
                if let Some(rest) = line.strip_prefix("VmHWM:") {
                    if let Some(kb_str) = rest.split_whitespace().next() {
                        if let Ok(kb) = kb_str.parse::<f64>() {
                            return kb / 1024.0;
                        }
                    }
                }
            }
        }
        0.0
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        0.0
    }
}

// ============================================================================
// GPU-aware BLAS helpers with strict VRAM budget & single fallback accounting
// ============================================================================

#[inline]
#[allow(clippy::too_many_arguments)]
fn dlpno_gemm_nn(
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
    if use_gpu && (m.saturating_mul(n)).saturating_mul(k) >= 4096 {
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

#[inline]
#[allow(clippy::too_many_arguments)]
fn dlpno_gemm_nt(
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
    if use_gpu && (m.saturating_mul(n)).saturating_mul(k) >= 4096 {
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
fn dlpno_gemm_tn(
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
    if use_gpu && (m.saturating_mul(n)).saturating_mul(k) >= 4096 {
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

fn solve_linear_pivoted(n: usize, a: &mut [f64], b: &mut [f64]) -> Option<Vec<f64>> {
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
fn pair_key(i: usize, j: usize) -> (usize, usize) {
    if i >= j { (i, j) } else { (j, i) }
}

#[inline]
fn sym_idx(a: usize, b: usize) -> usize {
    if a >= b { a * (a + 1) / 2 + b } else { b * (b + 1) / 2 + a }
}

fn sorted_union(a: &[usize], b: &[usize]) -> Vec<usize> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => { out.push(a[i]); i += 1; }
            std::cmp::Ordering::Greater => { out.push(b[j]); j += 1; }
            std::cmp::Ordering::Equal => { out.push(a[i]); i += 1; j += 1; }
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    out
}

fn sorted_union3(a: &[usize], b: &[usize], c: &[usize]) -> Vec<usize> {
    sorted_union(&sorted_union(a, b), c)
}

/// Computes symmetric matrix power `V^{-1/2}` (row-major `n_eff × n`) from an SPD matrix `v`.
fn metric_inv_sqrt_rect(v: &Matrix2D, eig_thresh: f64) -> Result<(Vec<f64>, usize), CalcError> {
    let n = v.rows;
    let eig = eigh_symmetric(v)?;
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
fn metric_sqrt_rect(v: &Matrix2D, eig_thresh: f64) -> Result<(Vec<f64>, usize), CalcError> {
    let n = v.rows;
    let eig = eigh_symmetric(v)?;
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

/// Bounded, deduplicated cache of local auxiliary inverse-sqrt metrics `V_fit^{-1/2}`.
/// Shares a single `Arc<(Vec<f64>, usize)>` across all pairs/triples with identical `fit` index lists.
struct MetricCache {
    max_bytes: usize,
    used_bytes: AtomicUsize,
    map: RwLock<HashMap<Vec<usize>, Arc<(Vec<f64>, usize)>>>,
}

impl MetricCache {
    fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            used_bytes: AtomicUsize::new(0),
            map: RwLock::new(HashMap::new()),
        }
    }

    fn insert_precomputed(&self, fit: Vec<usize>, val: Arc<(Vec<f64>, usize)>) {
        let bytes = val.0.len().saturating_mul(8);
        self.used_bytes.fetch_add(bytes, Ordering::Relaxed);
        if let Ok(mut guard) = self.map.write() {
            guard.insert(fit, val);
        }
    }

    /// Precomputes `V_fit^{-1/2}` in parallel for the highest-frequency `fit` vectors
    /// that fit within `self.max_bytes`.
    fn prepopulate(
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
                if projected.saturating_add(est_bytes) > self.max_bytes && self.used_bytes.load(Ordering::Relaxed) > 0 {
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

    fn get_cached(&self, fit: &[usize]) -> Option<Arc<(Vec<f64>, usize)>> {
        let guard = self.map.read().unwrap_or_else(|e| e.into_inner());
        guard.get(fit).map(Arc::clone)
    }

    fn get_or_compute(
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
        let val = Arc::new(metric_inv_sqrt_rect(&v_loc, 1e-12)?);
        Ok(val)
    }
}

/// Returns a pair's local metric `V_loc^{-1/2}` (zero-copy `Arc` hit for Strong pairs, on-the-fly fallback otherwise).
fn get_pair_v_loc(p: &DlpnoPair, v_sph: &Matrix2D) -> Result<Arc<(Vec<f64>, usize)>, CalcError> {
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
/// Eliminates storing dense `(o * o * n_q_eff)` `b_oo_p` on every Strong pair (saves 5–24 GiB RAM).
fn build_b_oo_col(
    fit_ij: &[usize],
    v_loc_inv_sqrt: &[f64],
    n_q_eff: usize,
    raw_occ_occ: &[f64],
    o: usize,
    n_aux_sph: usize,
    col_occ: usize,
) -> Vec<f64> {
    let n_qr = fit_ij.len();
    let mut raw_col = vec![0.0f64; o * n_qr];
    for m in 0..o {
        let src = &raw_occ_occ[(m * o + col_occ) * n_aux_sph..(m * o + col_occ + 1) * n_aux_sph];
        let dst = &mut raw_col[m * n_qr..(m + 1) * n_qr];
        for (cq, &gq) in fit_ij.iter().enumerate() {
            dst[cq] = src[gq];
        }
    }
    let mut out = vec![0.0f64; o * n_q_eff];
    gemm_nt_into(o, n_q_eff, n_qr, &raw_col, v_loc_inv_sqrt, &mut out);
    out
}

/// Computes `X = A * B^T` for small/medium symmetric sub-transform `U^T * M * U`.
fn congruent_transform(n_in: usize, n_out: usize, u: &[f64], m: &[f64], out: &mut [f64]) {
    // u: (n_in, n_out), m: (n_in, n_in), out: (n_out, n_out)
    let mut tmp = vec![0.0f64; n_in * n_out];
    gemm_nn_into(n_in, n_out, n_in, m, u, &mut tmp);
    gemm_tn_into(n_out, n_out, n_in, u, &tmp, out);
}

/// Applies spherical harmonic lift `T_aux^T` to a Cartesian shell block of size `(n_cart, cols)`.
fn cart_to_sph_shell(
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
fn build_aux_sph_layout(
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
fn compute_raw_occ_ao_direct(
    primary: &BasisSet,
    aux: &AuxiliaryBasisSet,
    c_lmo: &[f64], // (n_ao, o) row-major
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
fn compute_raw_p_chunk_ao_direct(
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
fn compute_doi_matrix(
    mol: &Molecule,
    primary: &BasisSet,
    c_lmo: &[f64], // (n_ao, o)
    o: usize,
    c_pao: &[f64], // (n_ao, n_pao)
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
                // phi_lmo[i] = sum_{mu nonzero} C_lmo[mu, i] * ao_val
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
// Pair data structure
// ============================================================================

#[derive(Clone, Copy, PartialEq, Eq)]
enum PairClass {
    Strong,
    Weak,
}

#[allow(dead_code)]
struct DlpnoPair {
    i: usize, // i >= j
    j: usize,
    class: PairClass,
    dom_ij: Vec<usize>,       // PAO indices (sorted)
    fit_ij: Vec<usize>,       // spherical aux indices (sorted)
    n_orth: usize,            // canonical orthogonal domain virtual count
    n_pno: usize,             // retained PNO count
    eps_pno: Vec<f64>,        // (n_pno,)
    d_pao_to_pno: Vec<f64>,   // (n_dom, n_pno)
    u_vir_to_pno: Vec<f64>,   // (n_vir, n_pno)
    c_pno: Vec<f64>,          // (n_ao, n_pno)
    sc_pno: Vec<f64>,         // S_ao * C_pno (n_ao, n_pno)
    k_pno: Vec<f64>,          // (n_pno, n_pno)
    b_i_pno: Vec<f64>,        // (n_pno, n_q)
    b_j_pno: Vec<f64>,        // (n_pno, n_q)
    v_loc_metric: Option<Arc<(Vec<f64>, usize)>>, // Shared Arc<V_loc^{-1/2}, n_q_eff> for Strong pairs only
    n_q_eff: usize,
    e_sc_full: f64,
    e_sc_pno: f64,
    delta_e_pno: f64,
    // Filled for Strong pairs in CCSD:
    b_ab_pno: Vec<f64>,       // packed (n_pno*(n_pno+1)/2, n_q_eff)
    // Filled for component-global cross-pair CCSD:
    b_comp_i_pno: Vec<f64>,   // (n_pno, n_aux_comp)
    b_comp_j_pno: Vec<f64>,   // (n_pno, n_aux_comp)
    comp_id: usize,
}

#[inline]
fn pair_energy_from_amp(fac: f64, n_p: usize, t: &[f64], k: &[f64]) -> f64 {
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

/// Evaluates pair-local `T1`-dressed PPL term for a single Strong pair:
/// `out[a, b] += sum_{c, d} (a_hat c | b_hat d) * t2[c, d]`
/// using exactly **2** GPU cuBLAS calls (`strided_batched` + single `DGEMM`) when
/// `use_gpu` and `n_q * n_p^3 >= 65536`.
#[allow(clippy::too_many_arguments)]
fn eval_pair_ppl(
    n_p: usize,
    n_q: usize,
    b_hat_r_ac: &[f64], // (n_q, n_p * n_p) row-major: [R, a, c]
    t2: &[f64],         // (n_p, n_p)
    out: &mut [f64],    // (n_p, n_p)
    use_gpu: bool,
    gpu_k: &AtomicUsize,
    gpu_fb: &AtomicUsize,
) {
    let pp = n_p * n_p;
    if n_p == 0 || n_q == 0 {
        return;
    }
    // Transpose B_hat[R, a, c] -> B_rca[R, c, a] and T2[c, d] -> T2_t[d, c] once.
    // Then:
    //   1) Y[R, d, a] = sum_c T2_t[d, c] * B_rca[R, c, a]   (1 batched GEMM)
    //   2) out[a, b] += sum_{R, d} Y[R, d, a] * B_rca[R, d, b] = Y^T * B_rca  (1 GEMM!)
    let mut b_rca = vec![0.0f64; n_q * pp];
    for r in 0..n_q {
        let src = &b_hat_r_ac[r * pp..(r + 1) * pp];
        let dst = &mut b_rca[r * pp..(r + 1) * pp];
        for a in 0..n_p {
            for c in 0..n_p {
                dst[c * n_p + a] = src[a * n_p + c];
            }
        }
    }
    let mut t2_t = vec![0.0f64; pp];
    for c in 0..n_p {
        for d in 0..n_p {
            t2_t[d * n_p + c] = t2[c * n_p + d];
        }
    }

    let work = n_q.saturating_mul(pp).saturating_mul(n_p);
    if use_gpu && work >= 65_536 {
        let need_bytes = (2 * n_q * pp + 2 * pp).saturating_mul(8);
        if calchem_cuda::is_cuda_available()
            && need_bytes <= calchem_cuda::resolve_gpu_memory_limit().saturating_sub(64usize << 20)
        {
            if let (Some(d_b), Some(d_t), Some(d_y), Some(d_out)) = (
                calchem_cuda::linalg::GpuBuf::upload_f64(&b_rca),
                calchem_cuda::linalg::GpuBuf::upload_f64(&t2_t),
                calchem_cuda::linalg::GpuBuf::alloc_f64(n_q * pp),
                calchem_cuda::linalg::GpuBuf::alloc_f64(pp),
            ) {
                let r1 = calchem_cuda::linalg::cublas_dgemm_strided_batched_dev(
                    n_p, n_p, n_p, 1.0,
                    &d_t, 0, n_p, 0, false,
                    &d_b, 0, n_p, pp as i64, false,
                    0.0, &d_y, 0, n_p, pp as i64,
                    n_q,
                );
                if matches!(r1, Ok(true)) {
                    let r2 = calchem_cuda::linalg::cublas_dgemm_dev(
                        n_p, n_p, n_q * n_p, 1.0,
                        &d_y, 0, true,
                        &d_b, 0, false,
                        0.0, &d_out, 0,
                    );
                    if matches!(r2, Ok(true)) {
                        gpu_k.fetch_add(2, Ordering::Relaxed);
                        let mut ppl_host = vec![0.0f64; pp];
                        if d_out.download_f64(&mut ppl_host) {
                            for idx in 0..pp {
                                out[idx] += ppl_host[idx];
                            }
                            return;
                        }
                    }
                }
                gpu_fb.fetch_add(1, Ordering::Relaxed);
            } else {
                gpu_fb.fetch_add(1, Ordering::Relaxed);
            }
        } else {
            gpu_fb.fetch_add(1, Ordering::Relaxed);
        }
    }

    // CPU fallback / small pair fast-path (single final GEMM!)
    let mut y_rda = vec![0.0f64; n_q * pp];
    for r in 0..n_q {
        let br = &b_rca[r * pp..(r + 1) * pp];
        let yr = &mut y_rda[r * pp..(r + 1) * pp];
        gemm_nn_into(n_p, n_p, n_p, &t2_t, br, yr);
    }
    let mut tmp = vec![0.0f64; pp];
    gemm_tn_into(n_p, n_p, n_q * n_p, &y_rda, &b_rca, &mut tmp);
    for idx in 0..pp {
        out[idx] += tmp[idx];
    }
}

/// Union-find connected components for the surviving pair graph.
fn connected_components(n: usize, edges: &[(usize, usize)]) -> (Vec<usize>, usize) {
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

/// Computes `A * B * A^T` for `A: (n_out, n_in)`, `B: (n_in, n_in)`, `out: (n_out, n_out)`.
fn project_mat(n_out: usize, n_in: usize, a: &[f64], b: &[f64], out: &mut [f64]) {
    let mut tmp = vec![0.0f64; n_out * n_in];
    gemm_nn_into(n_out, n_in, n_in, a, b, &mut tmp);
    gemm_nt_into(n_out, n_out, n_in, &tmp, a, out);
}

/// Returns PNO overlap `S^{p, q} = u_p^T u_q` of shape `(n_p, n_q)`, using `s_cache` when present
/// and computing on the fly for non-adjacent pair indices (e.g., HHL / Ring D).
fn get_s_pq(
    pairs: &[DlpnoPair],
    s_cache: &HashMap<(usize, usize), Vec<f64>>,
    v: usize,
    p_idx: usize,
    q_idx: usize,
) -> Vec<f64> {
    let np = pairs[p_idx].n_pno;
    let nq = pairs[q_idx].n_pno;
    if p_idx == q_idx {
        let mut eye = vec![0.0f64; np * np];
        for d in 0..np {
            eye[d * np + d] = 1.0;
        }
        return eye;
    }
    let (lo, hi) = if p_idx < q_idx { (p_idx, q_idx) } else { (q_idx, p_idx) };
    if let Some(cached) = s_cache.get(&(lo, hi)) {
        if p_idx < q_idx {
            cached.clone()
        } else {
            let mut tr = vec![0.0f64; np * nq];
            for r in 0..nq {
                for c in 0..np {
                    tr[c * nq + r] = cached[r * np + c];
                }
            }
            tr
        }
    } else {
        let mut smat = vec![0.0f64; np * nq];
        gemm_tn_into(
            np,
            nq,
            v,
            &pairs[p_idx].u_vir_to_pno,
            &pairs[q_idx].u_vir_to_pno,
            &mut smat,
        );
        smat
    }
}

/// Fetches `T^{a, b}` in pair `idx` orientation (transposing when `a < b`).
fn oriented_t(
    pairs: &[DlpnoPair],
    idx: usize,
    a: usize,
    b: usize,
    t_all: &[Vec<f64>],
) -> Vec<f64> {
    let np = pairs[idx].n_pno;
    let src = &t_all[idx];
    if a >= b {
        src.clone()
    } else {
        let mut tr = vec![0.0f64; np * np];
        for r in 0..np {
            for c in 0..np {
                tr[c * np + r] = src[r * np + c];
            }
        }
        tr
    }
}

/// Fetches contravariant `Tt^{a, b} = 2 T^{a, b} - (T^{a, b})^T` oriented for `(a, b)`.
fn oriented_tt(
    pairs: &[DlpnoPair],
    idx: usize,
    a: usize,
    b: usize,
    t_all: &[Vec<f64>],
) -> Vec<f64> {
    let np = pairs[idx].n_pno;
    let src = &t_all[idx];
    let mut out = vec![0.0f64; np * np];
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
    out
}

/// Main closed-shell DLPNO driver supporting `DLPNO-MP2`, `DLPNO-CCSD`, and `DLPNO-CCSD(T0)`.
pub fn run_dlpno(
    mol: &Molecule,
    primary: &BasisSet,
    mo_coeffs: &Matrix2D,
    mo_energies: &[f64],
    n_occ: usize,
    custom_aux: Option<&AuxiliaryBasisSet>,
    opts: &DlpnoOptions,
) -> Result<DlpnoResult, CalcError> {
    if mol.multiplicity != 1 {
        return Err(CalcError::InvalidMolecule(format!(
            "DLPNO currently supports closed-shell singlet references only (got multiplicity = {})",
            mol.multiplicity
        )));
    }
    let n_ao = primary.n_ao;
    let n_mo = mo_coeffs.cols;
    let n_atoms = mol.atoms.len();
    let n_core = if opts.frozen_core {
        default_frozen_core_orbitals(mol, primary).min(n_occ.saturating_sub(1))
    } else {
        0
    };
    let o = n_occ - n_core;
    let v = n_mo - n_occ;
    let thr = opts.tier.thresholds();

    if o == 0 || v == 0 {
        return Ok(DlpnoResult {
            converged: true,
            iterations: 0,
            lmp2_iterations: 0,
            e_lmp2_eh: 0.0,
            e_strong_ccsd_eh: 0.0,
            e_weak_mp2_eh: 0.0,
            e_pno_corr_eh: 0.0,
            e_t0_eh: 0.0,
            e_corr_eh: 0.0,
            n_core,
            n_occ_corr: o,
            n_vir: v,
            n_pairs_total: 0,
            n_pairs_strong: 0,
            n_pairs_weak: 0,
            n_triples: 0,
            avg_pnos_per_pair: 0.0,
            max_pnos_per_pair: 0,
            pno_compression_ratio: 1.0,
            pno_fraction_retained: 1.0,
            lmo_unitarity_err: 0.0,
            lmo_avg_atoms: 0.0,
            lmo_avg_spread_bohr: 0.0,
            lmo_sweeps: 0,
            aux_basis_name: "none".into(),
            n_aux_cart: 0,
            n_aux_sph: 0,
            gpu_kernel_invocations: 0,
            gpu_fallback_invocations: 0,
            peak_ram_mib: current_peak_ram_mib(),
        });
    }

    let gpu_k = AtomicUsize::new(0);
    let gpu_fb = AtomicUsize::new(0);

    // Extract active occupied and virtual canonical MOs
    let mut c_occ_act = Matrix2D::zeros(n_ao, o);
    for mu in 0..n_ao {
        for i in 0..o {
            c_occ_act.set(mu, i, mo_coeffs.get(mu, n_core + i));
        }
    }
    let mut c_vir = Matrix2D::zeros(n_ao, v);
    for mu in 0..n_ao {
        for a in 0..v {
            c_vir.set(mu, a, mo_coeffs.get(mu, n_occ + a));
        }
    }
    let eps_occ_act = &mo_energies[n_core..n_occ];
    let eps_vir = &mo_energies[n_occ..n_mo];

    let s_ao = compute_overlap(primary);

    // 1. Occupied orbital localization (unless skip_localization for canonical (T0) test)
    let (c_lmo_mat, f_lmo_mat, lowdin_pop, lmo_unitarity_err, lmo_avg_atoms, lmo_avg_spread, lmo_sweeps) =
        if opts.skip_localization {
            let mut f = Matrix2D::zeros(o, o);
            for i in 0..o {
                f.set(i, i, eps_occ_act[i]);
            }
            let pop = vec![vec![1.0 / n_atoms as f64; n_atoms]; o];
            (c_occ_act, f, pop, 0.0, n_atoms as f64, 0.0, 0)
        } else {
            let loc = localize_occupied_orbitals(
                mol,
                primary,
                &s_ao,
                &c_occ_act,
                eps_occ_act,
                opts.localize,
            )?;
            (
                loc.c_lmo,
                loc.f_lmo,
                loc.lowdin_atom_pop,
                loc.unitarity_err_inf,
                loc.avg_atoms_per_lmo,
                loc.avg_spread_bohr,
                loc.sweeps,
            )
        };
    let c_lmo = &c_lmo_mat.data;
    let f_lmo = &f_lmo_mat.data;

    // 2. Normalized PAOs: C_pao_raw = C_vir * (C_vir^T * S_ao)
    let mut ct_s = vec![0.0f64; v * n_ao];
    dlpno_gemm_tn(v, n_ao, n_ao, &c_vir.data, &s_ao.data, &mut ct_s, opts.use_gpu, &gpu_k, &gpu_fb);

    let mut ao_atom = vec![0usize; n_ao];
    for sh in &primary.shells {
        for mu in sh.ao_offset..sh.ao_offset + sh.n_functions() {
            ao_atom[mu] = sh.atom_index;
        }
    }

    let mut kept_aos = Vec::with_capacity(n_ao);
    let mut pao_norms = Vec::with_capacity(n_ao);
    for mu in 0..n_ao {
        let mut n2 = 0.0f64;
        for a in 0..v {
            let val = ct_s[a * n_ao + mu];
            n2 += val * val;
        }
        let nrm = n2.sqrt();
        if nrm > 1e-8 {
            kept_aos.push(mu);
            pao_norms.push(nrm);
        }
    }
    let n_pao = kept_aos.len();
    let mut m_vir_pao = vec![0.0f64; v * n_pao];
    let mut pao_atom = Vec::with_capacity(n_pao);
    for (p, (&mu, &nrm)) in kept_aos.iter().zip(&pao_norms).enumerate() {
        let inv = 1.0 / nrm;
        for a in 0..v {
            m_vir_pao[a * n_pao + p] = ct_s[a * n_ao + mu] * inv;
        }
        pao_atom.push(ao_atom[mu]);
    }
    let mut atom_paos = vec![Vec::new(); n_atoms];
    for (p, &a) in pao_atom.iter().enumerate() {
        if a < n_atoms {
            atom_paos[a].push(p);
        }
    }

    let mut c_pao = vec![0.0f64; n_ao * n_pao];
    dlpno_gemm_nn(n_ao, n_pao, v, &c_vir.data, &m_vir_pao, &mut c_pao, opts.use_gpu, &gpu_k, &gpu_fb);

    // Exact S_pao = M^T M and F_pao = M^T diag(eps_vir) M
    let mut s_pao = vec![0.0f64; n_pao * n_pao];
    dlpno_gemm_tn(n_pao, n_pao, v, &m_vir_pao, &m_vir_pao, &mut s_pao, opts.use_gpu, &gpu_k, &gpu_fb);
    let mut f_m = vec![0.0f64; v * n_pao];
    for a in 0..v {
        let ea = eps_vir[a];
        let src = &m_vir_pao[a * n_pao..(a + 1) * n_pao];
        let dst = &mut f_m[a * n_pao..(a + 1) * n_pao];
        for p in 0..n_pao {
            dst[p] = ea * src[p];
        }
    }
    let mut f_pao = vec![0.0f64; n_pao * n_pao];
    dlpno_gemm_tn(n_pao, n_pao, v, &m_vir_pao, &f_m, &mut f_pao, opts.use_gpu, &gpu_k, &gpu_fb);
    drop(f_m);

    // 3. Orbital PAO domains D(i) and local fitting domains F(i)
    let mut dom_i_atoms: Vec<Vec<usize>> = Vec::with_capacity(o);
    let mut fit_i_atoms: Vec<Vec<usize>> = Vec::with_capacity(o);
    if opts.tier == PnoTier::Exact {
        let all_atoms: Vec<usize> = (0..n_atoms).collect();
        for _ in 0..o {
            dom_i_atoms.push(all_atoms.clone());
            fit_i_atoms.push(all_atoms.clone());
        }
    } else {
        let doi = compute_doi_matrix(mol, primary, c_lmo, o, &c_pao, n_pao);
        for i in 0..o {
            let doi_row = &doi[i * n_pao..(i + 1) * n_pao];
            let mut d_atoms = Vec::new();
            let mut f_atoms = Vec::new();
            let mut best_atom = 0usize;
            let mut best_pop = -1.0f64;
            for a in 0..n_atoms {
                let pop = lowdin_pop[i][a];
                if pop > best_pop {
                    best_pop = pop;
                    best_atom = a;
                }
                let mut max_doi = 0.0f64;
                for &p in &atom_paos[a] {
                    if doi_row[p] > max_doi {
                        max_doi = doi_row[p];
                    }
                }
                let in_d = max_doi >= thr.tcut_do || pop >= 0.01;
                if in_d {
                    d_atoms.push(a);
                }
                if in_d || pop >= thr.tcut_mkn {
                    f_atoms.push(a);
                }
            }
            if d_atoms.is_empty() {
                d_atoms.push(best_atom);
            }
            if f_atoms.is_empty() {
                f_atoms.push(best_atom);
            }
            dom_i_atoms.push(d_atoms);
            fit_i_atoms.push(f_atoms);
        }
    }

    // 4. Auxiliary basis & full spherical 2-center Coulomb metric
    let owned_aux;
    let (aux, can_reuse_df): (&AuxiliaryBasisSet, Option<&DfJkEngine>) =
        match (custom_aux, opts.shared_df_jk.as_deref()) {
            (Some(a), _) => (a, None),
            (None, Some(df)) if df.metric_truncated_modes == 0 => (&df.aux_basis, Some(df)),
            (None, _) => {
                owned_aux = AuxiliaryBasisSet::build_def2_rifit_for_primary(mol, primary);
                (&owned_aux, None)
            }
        };
    let n_aux_cart = aux.n_aux;
    let (shell_sph_off, n_aux_sph, aux_atom_sph) = build_aux_sph_layout(aux, n_atoms);
    let v_cart = compute_2center_coulomb_metric(aux);
    let v_sph = project_aux_metric_to_spherical(aux, &v_cart);
    drop(v_cart);
    let active_pairs = active_shell_pairs(primary);

    // Precompute sorted PAO and aux index lists per LMO
    let dom_i_pao: Vec<Vec<usize>> = dom_i_atoms
        .iter()
        .map(|atoms| {
            let mut ps = Vec::new();
            for &a in atoms {
                ps.extend_from_slice(&atom_paos[a]);
            }
            ps.sort_unstable();
            ps.dedup();
            ps
        })
        .collect();
    let fit_i_sph: Vec<Vec<usize>> = fit_i_atoms
        .iter()
        .map(|atoms| {
            let mut qs = Vec::new();
            for &a in atoms {
                qs.extend_from_slice(&aux_atom_sph[a]);
            }
            qs.sort_unstable();
            qs.dedup();
            qs
        })
        .collect();

    // 5. Raw spherical 3-center occupied-AO integrals: raw_occ_ao (n_aux_sph, o, n_ao)
    let raw_occ_ao: Vec<f64> = if let Some(df) = can_reuse_df {
        let (v_half, n_eff) = metric_sqrt_rect(&v_sph, 1e-12)?;
        if n_eff == df.b_packed_dims().0 {
            let o_n = o * n_ao;
            let mut out = vec![0.0f64; n_aux_sph * o_n];
            let p_blk_max = ((128usize << 20) / (n_ao * n_ao * 8).max(1)).clamp(1, 64);
            let mut chunk_ao = vec![0.0f64; p_blk_max * n_ao * n_ao];
            let mut p0 = 0usize;
            while p0 < n_aux_sph {
                let p_len = p_blk_max.min(n_aux_sph - p0);
                let vh = &v_half[p0 * n_eff..(p0 + p_len) * n_eff];
                df.recover_raw_p_chunk_ao(vh, p_len, &mut chunk_ao, &gpu_k, &gpu_fb)?;
                // Contract mu -> i: (p_len * n_ao, n_ao) * (n_ao, o) -> (p_len * n_ao, o)
                // wait: we need (p_len, o, n_ao) so contract on LEFT per p_loc: c_lmo^T * raw_p
                let mut tmp_io = vec![0.0f64; o * n_ao];
                for pl in 0..p_len {
                    let rp = &chunk_ao[pl * n_ao * n_ao..(pl + 1) * n_ao * n_ao];
                    gemm_tn_into(o, n_ao, n_ao, c_lmo, rp, &mut tmp_io);
                    let dst = &mut out[(p0 + pl) * o_n..(p0 + pl + 1) * o_n];
                    dst.copy_from_slice(&tmp_io);
                }
                p0 += p_len;
            }
            out
        } else {
            compute_raw_occ_ao_direct(primary, aux, c_lmo, o, &shell_sph_off, n_aux_sph, &active_pairs)
        }
    } else {
        compute_raw_occ_ao_direct(primary, aux, c_lmo, o, &shell_sph_off, n_aux_sph, &active_pairs)
    };

    // Transform raw_occ_ao -> raw_occ_pao[i * n_pao + p, P_sph] and raw_occ_occ[i * o + j, P_sph]
    let o_n = o * n_ao;
    let mut raw_occ_pao = vec![0.0f64; o * n_pao * n_aux_sph];
    let mut raw_occ_occ = vec![0.0f64; o * o * n_aux_sph];
    {
        let p_blk_max = 64usize;
        let mut p0 = 0usize;
        let mut tmp_p = vec![0.0f64; p_blk_max * o * n_pao];
        let mut tmp_o = vec![0.0f64; p_blk_max * o * o];
        while p0 < n_aux_sph {
            let p_len = p_blk_max.min(n_aux_sph - p0);
            let src = &raw_occ_ao[p0 * o_n..(p0 + p_len) * o_n];
            dlpno_gemm_nn(p_len * o, n_pao, n_ao, src, &c_pao, &mut tmp_p[..p_len * o * n_pao], opts.use_gpu, &gpu_k, &gpu_fb);
            dlpno_gemm_nn(p_len * o, o, n_ao, src, c_lmo, &mut tmp_o[..p_len * o * o], opts.use_gpu, &gpu_k, &gpu_fb);
            for pl in 0..p_len {
                let g = p0 + pl;
                let tp = &tmp_p[pl * o * n_pao..(pl + 1) * o * n_pao];
                for ip in 0..o * n_pao {
                    raw_occ_pao[ip * n_aux_sph + g] = tp[ip];
                }
                let to = &tmp_o[pl * o * o..(pl + 1) * o * o];
                for ij in 0..o * o {
                    raw_occ_occ[ij * n_aux_sph + g] = to[ij];
                }
            }
            p0 += p_len;
        }
    }

    if opts.heartbeat {
        eprintln!(
            "[dlpno] localized {} LMOs (unitarity={:.2e}, avg_atoms={:.2}, sweeps={}), n_pao={}, n_aux_sph={}, ram={:.0} MiB",
            o, lmo_unitarity_err, lmo_avg_atoms, lmo_sweeps, n_pao, n_aux_sph, current_peak_ram_mib()
        );
    }

    // 6. Pair-domain construction, SC-MP2 screening, local fitting, and PNO compression
    let n_pairs_total = o * (o + 1) / 2;
    let mut all_ij = Vec::with_capacity(n_pairs_total);
    for i in 0..o {
        for j in 0..=i {
            all_ij.push((i, j));
        }
    }

    // Build global inverse-sqrt metric once for Exact tier or single-component reuse
    let global_v_inv_sqrt = if opts.tier == PnoTier::Exact {
        Some(metric_inv_sqrt_rect(&v_sph, 1e-12)?)
    } else {
        None
    };

    // Deduplicated, memory-bounded cache of local auxiliary metrics V_fit^{-1/2}
    let pair_metric_cache = MetricCache::new(1_024 << 20);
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
        let n_cached = pair_metric_cache.prepopulate(&ordered_fits, &v_sph)?;
        if opts.heartbeat {
            eprintln!(
                "[dlpno] pair_fit unique={} cached={} ram={:.0} MiB",
                ordered_fits.len(), n_cached, current_peak_ram_mib()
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

            // Extract S_sub and F_sub for pair PAO domain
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
            congruent_transform(n_dom, n_orth, &x_mat, &f_sub, &mut f_orth.data);
            let eig_f = eigh_symmetric(&f_orth)?;
            let eps_orth = eig_f.eigenvalues;
            let mut q_ij = vec![0.0f64; n_dom * n_orth];
            gemm_nn_into(n_dom, n_orth, n_orth, &x_mat, &eig_f.eigenvectors.data, &mut q_ij);

            // Local 2-center metric V_loc^{-1/2} (zero-copy Arc hit from deduplicated cache)
            let v_loc_arc = pair_metric_cache.get_or_compute(&fit_ij, &v_sph)?;
            let v_loc_inv_sqrt = &v_loc_arc.0;
            let n_q_eff = v_loc_arc.1;

            // Gather raw_i[dom_ij, fit_ij] and raw_j[dom_ij, fit_ij]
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
                let mut raw_j = vec![0.0f64; n_dom * n_q_raw];
                for (r, &pr) in dom_ij.iter().enumerate() {
                    let src = &raw_occ_pao[(j * n_pao + pr) * n_aux_sph..(j * n_pao + pr + 1) * n_aux_sph];
                    let dst = &mut raw_j[r * n_q_raw..(r + 1) * n_q_raw];
                    for (c, &qc) in fit_ij.iter().enumerate() {
                        dst[c] = src[qc];
                    }
                }
                gemm_tn_into(n_orth, n_q_raw, n_dom, &q_ij, &raw_j, &mut tmp_iq);
                let mut bj = vec![0.0f64; n_orth * n_q_eff];
                gemm_nt_into(n_orth, n_q_eff, n_q_raw, &tmp_iq, v_loc_inv_sqrt, &mut bj);
                bj
            };

            // Full-domain exchange operator K_ij = B_i_orth * B_j_orth^T
            let mut k_ij = vec![0.0f64; n_orth * n_orth];
            gemm_nt_into(n_orth, n_orth, n_q_eff, &b_i_orth, &b_j_orth, &mut k_ij);

            // Semi-canonical amplitudes & pair energy
            let f_ij_sum = f_lmo[i * o + i] + f_lmo[j * o + j];
            let fac = if i == j { 1.0 } else { 2.0 };
            let mut t_sc = vec![0.0f64; n_orth * n_orth];
            let mut tt_sc = vec![0.0f64; n_orth * n_orth];
            for a in 0..n_orth {
                let da = f_ij_sum - eps_orth[a];
                for b in 0..n_orth {
                    let denom = da - eps_orth[b];
                    t_sc[a * n_orth + b] = k_ij[a * n_orth + b] / denom;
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

            // Classify pair
            let (class, pno_thresh) = if i == j {
                (PairClass::Strong, thr.tcut_pno_singles)
            } else if opts.tier == PnoTier::Exact || e_sc_full.abs() >= thr.tcut_pairs {
                (PairClass::Strong, thr.tcut_pno)
            } else if e_sc_full.abs() >= thr.tcut_pairs_weak {
                (PairClass::Weak, thr.tcut_pno)
            } else {
                return Ok(None);
            };

            // Build PNOs from pair density D_ij = 1/(1+delta_ij) * (Tt*T^T + Tt^T*T)
            let d_scale = if i == j { 0.5 } else { 1.0 };
            let mut d1 = vec![0.0f64; n_orth * n_orth];
            let mut d2 = vec![0.0f64; n_orth * n_orth];
            gemm_nt_into(n_orth, n_orth, n_orth, &tt_sc, &t_sc, &mut d1);
            gemm_tn_into(n_orth, n_orth, n_orth, &tt_sc, &t_sc, &mut d2);
            let mut d_mat = Matrix2D::zeros(n_orth, n_orth);
            for a in 0..n_orth {
                for b in a..n_orth {
                    let val = 0.5 * d_scale * ((d1[a * n_orth + b] + d2[a * n_orth + b]) + (d1[b * n_orth + a] + d2[b * n_orth + a]));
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
                let cnt = order
                    .iter()
                    .take_while(|&&idx| eig_d.eigenvalues[idx] >= pno_thresh)
                    .count();
                cnt.max(1).min(n_orth)
            };

            // Energy completeness safeguard for Strong pairs
            let build_pno_eval = |k_keep: usize| -> Result<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, f64), CalcError> {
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
                congruent_transform(n_orth, k_keep, &u_tot, &k_ij, &mut k_p);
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

            if opts.tier != PnoTier::Exact
                && class == PairClass::Strong
                && e_sc_full.abs() > 1e-10
            {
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

            // u_vir_to_pno = M_vir_pao[:, dom_ij] * d_pao_to_pno  (v, n_pno)
            let mut m_dom = vec![0.0f64; v * n_dom];
            for a in 0..v {
                let src = &m_vir_pao[a * n_pao..(a + 1) * n_pao];
                let dst = &mut m_dom[a * n_dom..(a + 1) * n_dom];
                for (c, &pc) in dom_ij.iter().enumerate() {
                    dst[c] = src[pc];
                }
            }
            let mut u_vir_to_pno = vec![0.0f64; v * n_pno];
            gemm_nn_into(v, n_pno, n_dom, &m_dom, &d_pao_to_pno, &mut u_vir_to_pno);

            // c_pno = c_pao[:, dom_ij] * d_pao_to_pno  (n_ao, n_pno)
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
            gemm_nn_into(n_ao, n_pno, n_ao, &s_ao.data, &c_pno, &mut sc_pno);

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
                u_vir_to_pno,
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
                b_comp_i_pno: Vec::new(),
                b_comp_j_pno: Vec::new(),
                comp_id: 0,
            }))
        })
        .collect::<Result<Vec<_>, CalcError>>()?;

    let mut pairs: Vec<DlpnoPair> = pair_results.into_iter().flatten().collect();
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
    let n_pairs_strong = strong_indices.len();
    let n_pairs_weak = weak_indices.len();
    let avg_pnos_per_pair = if pairs.is_empty() { 0.0 } else { sum_pnos as f64 / pairs.len() as f64 };
    let pno_fraction_retained = if v == 0 { 1.0 } else { avg_pnos_per_pair / v as f64 };
    let pno_compression_ratio = if avg_pnos_per_pair > 0.0 { v as f64 / avg_pnos_per_pair } else { 1.0 };

    // Build adjacency list of surviving pairs per LMO
    let mut adj_pairs: Vec<Vec<(usize, usize)>> = vec![Vec::new(); o]; // (other_occ, pair_idx)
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

    // Build PNO overlap cache S^{p, q} = u_p^T * u_q for pairs sharing at least one occupied index
    let mut s_cache: HashMap<(usize, usize), Vec<f64>> = HashMap::new();
    for occ in 0..o {
        let list = &adj_pairs[occ];
        for a_i in 0..list.len() {
            let p_idx = list[a_i].1;
            for b_i in (a_i + 1)..list.len() {
                let q_idx = list[b_i].1;
                let (lo, hi) = if p_idx < q_idx { (p_idx, q_idx) } else { (q_idx, p_idx) };
                if s_cache.contains_key(&(lo, hi)) {
                    continue;
                }
                let p = &pairs[lo];
                let q = &pairs[hi];
                let mut smat = vec![0.0f64; p.n_pno * q.n_pno];
                gemm_tn_into(p.n_pno, q.n_pno, v, &p.u_vir_to_pno, &q.u_vir_to_pno, &mut smat);
                s_cache.insert((lo, hi), smat);
            }
        }
    }

    // 7. Iterative DLPNO-MP2 (all surviving pairs: Strong + Weak)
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
            .map(|p_idx| {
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
                // Coupling -sum_{k != i} F_{ik} S^{p, kj} T^{kj} (S^{p, kj})^T
                for &(k, q_idx) in &adj_pairs[j] {
                    if k == i {
                        continue;
                    }
                    let f_ik = f_lmo[i * o + k];
                    if f_ik.abs() < 1e-12 {
                        continue;
                    }
                    let q = &pairs[q_idx];
                    let s_pq = get_s_pq(&pairs, &s_cache, v, p_idx, q_idx);
                    let t_kj = oriented_t(&pairs, q_idx, k, j, &t2_mp2);
                    let mut proj = vec![0.0f64; np * np];
                    project_mat(np, q.n_pno, &s_pq, &t_kj, &mut proj);
                    for idx in 0..np * np {
                        res[idx] -= f_ik * proj[idx];
                    }
                }
                // Coupling -sum_{k != j} F_{jk} S^{p, ik} T^{ik} (S^{p, ik})^T
                for &(k, q_idx) in &adj_pairs[i] {
                    if k == j {
                        continue;
                    }
                    let f_jk = f_lmo[j * o + k];
                    if f_jk.abs() < 1e-12 {
                        continue;
                    }
                    let q = &pairs[q_idx];
                    let s_pq = get_s_pq(&pairs, &s_cache, v, p_idx, q_idx);
                    let t_ik = oriented_t(&pairs, q_idx, i, k, &t2_mp2);
                    let mut proj = vec![0.0f64; np * np];
                    project_mat(np, q.n_pno, &s_pq, &t_ik, &mut proj);
                    for idx in 0..np * np {
                        res[idx] -= f_jk * proj[idx];
                    }
                }
                let mut t_new = vec![0.0f64; np * np];
                for a in 0..np {
                    let da = f_ii + f_jj - p.eps_pno[a];
                    for b in 0..np {
                        // denom_res = eps_a + eps_b - f_ii - f_jj = -(da - eps_b)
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
            })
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

    if opts.heartbeat {
        eprintln!(
            "[dlpno-mp2] conv={} iters={} E_LMP2={:.10} (strong={:.8}, weak={:.8}, dPNO={:.8}) pairs={}/{} avg_pno={:.1} ram={:.0} MiB",
            lmp2_converged, lmp2_iters, e_lmp2_eh, e_lmp2_strong, e_lmp2_weak, dp_strong + dp_weak,
            n_pairs_strong, n_pairs_weak, avg_pnos_per_pair, current_peak_ram_mib()
        );
    }

    if opts.level == DlpnoLevel::Mp2 {
        return Ok(DlpnoResult {
            converged: lmp2_converged,
            iterations: lmp2_iters,
            lmp2_iterations: lmp2_iters,
            e_lmp2_eh,
            e_strong_ccsd_eh: 0.0,
            e_weak_mp2_eh,
            e_pno_corr_eh: dp_strong,
            e_t0_eh: 0.0,
            e_corr_eh: e_lmp2_eh,
            n_core,
            n_occ_corr: o,
            n_vir: v,
            n_pairs_total,
            n_pairs_strong,
            n_pairs_weak,
            n_triples: 0,
            avg_pnos_per_pair,
            max_pnos_per_pair: max_pnos,
            pno_compression_ratio,
            pno_fraction_retained,
            lmo_unitarity_err,
            lmo_avg_atoms,
            lmo_avg_spread_bohr: lmo_avg_spread,
            lmo_sweeps,
            aux_basis_name: aux.name.clone(),
            n_aux_cart,
            n_aux_sph,
            gpu_kernel_invocations: gpu_k.load(Ordering::Relaxed),
            gpu_fallback_invocations: gpu_fb.load(Ordering::Relaxed),
            peak_ram_mib: current_peak_ram_mib(),
        });
    }

    // ========================================================================
    // 8. Connected-component global auxiliary domains (guarantees size consistency!)
    // ========================================================================
    let edges: Vec<(usize, usize)> = pairs.iter().map(|p| (p.i, p.j)).collect();
    let (comp_of, n_comps) = connected_components(o, &edges);

    struct CompData {
        fit_sph: Vec<usize>,
        n_q_eff: usize,
        v_sqrt: Vec<f64>,
        b_occ_ao: Vec<Vec<f64>>, // indexed by local/global occ i: (n_ao, n_q_eff)
        b_oo: Vec<f64>,          // (o * o, n_q_eff)
    }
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
            let eig = eigh_symmetric(&v_loc)?;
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
            dlpno_gemm_nt(n_ao, n_q_eff, n_q_raw, &raw_i_ao, &v_inv_sqrt, &mut b_i, opts.use_gpu, &gpu_k, &gpu_fb);
            b_occ_ao[i] = b_i;
        }

        let mut b_oo = vec![0.0f64; o * o * n_q_eff];
        let mut raw_oo_sub = vec![0.0f64; o * o * n_q_raw];
        for i in 0..o {
            if comp_of[i] != c_id { continue; }
            for j in 0..o {
                if comp_of[j] != c_id { continue; }
                let src = &raw_occ_occ[(i * o + j) * n_aux_sph..(i * o + j + 1) * n_aux_sph];
                let dst = &mut raw_oo_sub[(i * o + j) * n_q_raw..(i * o + j + 1) * n_q_raw];
                for (c_q, &gq) in fit_sph.iter().enumerate() {
                    dst[c_q] = src[gq];
                }
            }
        }
        dlpno_gemm_nt(o * o, n_q_eff, n_q_raw, &raw_oo_sub, &v_inv_sqrt, &mut b_oo, opts.use_gpu, &gpu_k, &gpu_fb);

        comps.push(CompData {
            fit_sph,
            n_q_eff,
            v_sqrt,
            b_occ_ao,
            b_oo,
        });
    }

    // Populate pair component-global B_i_pno, B_j_pno, and pair-local B_oo_p
    for p in &mut pairs {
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

    // ========================================================================
    // 9. Stream raw (P_sph | PAO, PAO) chunks -> Strong-pair B^{(p)}_{ab, R}
    //    and optional packed raw_pao_pao cache for fast (T0)
    // ========================================================================
    let n_pao_sym = n_pao * (n_pao + 1) / 2;
    let packed_pao_bytes = n_pao_sym.saturating_mul(n_aux_sph).saturating_mul(8);
    let cache_raw_pao_pao = opts.level == DlpnoLevel::CcsdT0 && packed_pao_bytes <= 1_800_000_000;
    let mut raw_pao_pao: Option<Vec<f64>> = if cache_raw_pao_pao {
        Some(vec![0.0f64; n_aux_sph * n_pao_sym])
    } else {
        None
    };

    // Allocate raw_ab accumulators for Strong pairs: (n_p*(n_p+1)/2, n_q_raw)
    let mut raw_ab_strong: Vec<Vec<f64>> = strong_indices
        .iter()
        .map(|&idx| {
            let p = &pairs[idx];
            let nps = p.n_pno * (p.n_pno + 1) / 2;
            vec![0.0f64; nps * p.fit_ij.len()]
        })
        .collect();

    let v_half_for_df = if can_reuse_df.is_some() {
        Some(metric_sqrt_rect(&v_sph, 1e-12)?)
    } else {
        None
    };

    let p_blk_max = ((160usize << 20) / (n_ao * n_ao * 8).max(1)).clamp(1, 32);
    let mut chunk_ao = vec![0.0f64; p_blk_max * n_ao * n_ao];
    let mut chunk_tmp = vec![0.0f64; p_blk_max * n_ao * n_pao];
    let mut chunk_pao = vec![0.0f64; p_blk_max * n_pao * n_pao];
    let mut p0 = 0usize;
    while p0 < n_aux_sph {
        let p_len = p_blk_max.min(n_aux_sph - p0);
        let p1 = p0 + p_len;

        if let (Some(df), Some((ref vh, n_eff))) = (can_reuse_df, v_half_for_df.as_ref()) {
            if *n_eff == df.b_packed_dims().0 {
                let vh_sl = &vh[p0 * n_eff..p1 * n_eff];
                df.recover_raw_p_chunk_ao(vh_sl, p_len, &mut chunk_ao, &gpu_k, &gpu_fb)?;
            } else {
                compute_raw_p_chunk_ao_direct(primary, aux, &shell_sph_off, p0, p_len, &active_pairs, &mut chunk_ao);
            }
        } else {
            compute_raw_p_chunk_ao_direct(primary, aux, &shell_sph_off, p0, p_len, &active_pairs, &mut chunk_ao);
        }

        // Transform AO x AO -> PAO x PAO for this P chunk (GPU cuBLAS accelerated)
        for pl in 0..p_len {
            let rp = &chunk_ao[pl * n_ao * n_ao..(pl + 1) * n_ao * n_ao];
            let tp = &mut chunk_tmp[pl * n_ao * n_pao..(pl + 1) * n_ao * n_pao];
            let pp_out = &mut chunk_pao[pl * n_pao * n_pao..(pl + 1) * n_pao * n_pao];
            dlpno_gemm_nn(n_ao, n_pao, n_ao, rp, &c_pao, tp, opts.use_gpu, &gpu_k, &gpu_fb);
            dlpno_gemm_tn(n_pao, n_pao, n_ao, &c_pao, tp, pp_out, opts.use_gpu, &gpu_k, &gpu_fb);
        }

        if let Some(ref mut cache) = raw_pao_pao {
            for pl in 0..p_len {
                let g = p0 + pl;
                let pp_in = &chunk_pao[pl * n_pao * n_pao..(pl + 1) * n_pao * n_pao];
                let dst_g = &mut cache[g * n_pao_sym..(g + 1) * n_pao_sym];
                for a in 0..n_pao {
                    let base = a * (a + 1) / 2;
                    let row_a = &pp_in[a * n_pao..a * n_pao + a + 1];
                    dst_g[base..base + a + 1].copy_from_slice(row_a);
                }
            }
        }

        // Scatter into Strong-pair raw_ab_strong accumulators
        raw_ab_strong
            .par_iter_mut()
            .enumerate()
            .for_each(|(si, dst_ab)| {
                let p = &pairs[strong_indices[si]];
                let n_qr = p.fit_ij.len();
                let n_dom = p.dom_ij.len();
                let np = p.n_pno;
                let mut raw_dom = vec![0.0f64; n_dom * n_dom];
                let mut tmp_dom_pno = vec![0.0f64; n_dom * np];
                let mut proj_pno = vec![0.0f64; np * np];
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
                    gemm_nn_into(n_dom, np, n_dom, &raw_dom, &p.d_pao_to_pno, &mut tmp_dom_pno);
                    gemm_tn_into(np, np, n_dom, &p.d_pao_to_pno, &tmp_dom_pno, &mut proj_pno);
                    for a in 0..np {
                        let base = a * (a + 1) / 2;
                        for b in 0..=a {
                            dst_ab[(base + b) * n_qr + cq] = proj_pno[a * np + b];
                        }
                    }
                }
            });

        p0 = p1;
    }
    drop(chunk_ao);
    drop(chunk_tmp);
    drop(chunk_pao);

    // Metric-transform Strong-pair raw_ab_strong -> b_ab_pno in batches (avoids 2x peak RAM!)
    const AB_BATCH: usize = 16;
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
                let v_arc = get_pair_v_loc(p, &v_sph)?;
                let mut b_ab = vec![0.0f64; nps * p.n_q_eff];
                gemm_nt_into(nps, p.n_q_eff, n_qr, &raw_ab, &v_arc.0, &mut b_ab);
                drop(raw_ab);
                Ok((si, b_ab))
            })
            .collect::<Result<Vec<_>, CalcError>>()?;
        for (si, b_ab) in batch_out {
            pairs[strong_indices[si]].b_ab_pno = b_ab;
        }
        b_start = b_end;
    }
    drop(raw_ab_strong);

    // ========================================================================
    // 10. Closed-shell T1-dressed DLPNO-CCSD in Strong-pair PNO space
    // ========================================================================
    let diag_idx: Vec<usize> = (0..o).map(|i| pair_map[&(i, i)]).collect();
    let mut t1: Vec<Vec<f64>> = (0..o).map(|i| vec![0.0f64; pairs[diag_idx[i]].n_pno]).collect();
    let mut t2: Vec<Vec<f64>> = pairs.iter().map(|p| t2_mp2[pair_map[&(p.i, p.j)]].clone()).collect();

    // Pack/unpack offsets for Strong-pair CCSD DIIS
    let mut t1_offs = Vec::with_capacity(o);
    let mut cur_off = 0usize;
    for i in 0..o {
        t1_offs.push(cur_off);
        cur_off += t1[i].len();
    }
    let mut t2_offs = Vec::with_capacity(n_pairs_strong);
    for &idx in &strong_indices {
        t2_offs.push(cur_off);
        cur_off += pairs[idx].n_pno * pairs[idx].n_pno;
    }
    let total_ccsd_elems = cur_off;

    // Pre-build Strong-pair B_m_pno[m -> p] = (C_pno)^T * raw_occ_ao[m, fit_p] * V_p^{-1/2}
    // Computed on demand per pair/m only when needed using raw_occ_pao to avoid memory bloat!
    let build_b_m_pno = |p: &DlpnoPair, m: usize, v_loc: &[f64]| -> Vec<f64> {
        let n_dom = p.dom_ij.len();
        let n_qr = p.fit_ij.len();
        let np = p.n_pno;
        let mut raw_m = vec![0.0f64; n_dom * n_qr];
        for (r, &pr) in p.dom_ij.iter().enumerate() {
            let src = &raw_occ_pao[(m * n_pao + pr) * n_aux_sph..(m * n_pao + pr + 1) * n_aux_sph];
            let dst = &mut raw_m[r * n_qr..(r + 1) * n_qr];
            for (c, &qc) in p.fit_ij.iter().enumerate() {
                dst[c] = src[qc];
            }
        }
        let mut tmp = vec![0.0f64; np * n_qr];
        gemm_tn_into(np, n_qr, n_dom, &p.d_pao_to_pno, &raw_m, &mut tmp);
        let mut out = vec![0.0f64; np * p.n_q_eff];
        gemm_nt_into(np, p.n_q_eff, n_qr, &tmp, v_loc, &mut out);
        out
    };

    let mut ccsd_diis = AmpDiis::new(opts.diis_max_vecs);
    let mut ccsd_iters = 0usize;
    let mut ccsd_converged = false;
    let mut e_strong_ccsd_eh = 0.0f64;
    let mut e_ccsd_prev = e_lmp2_strong;

    for iter in 1..=opts.max_iter {
        ccsd_iters = iter;

        // 10.1 Build C_T1 (n_ao, o) and projected t1_proj[si][m * np + a]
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
        let mut strong_pos: HashMap<usize, usize> = HashMap::with_capacity(n_pairs_strong);
        for (si, &p_idx) in strong_indices.iter().enumerate() {
            strong_pos.insert(p_idx, si);
        }

        // 10.2 Component-global T1-dressed occupied-ket 3c integrals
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

        // 10.3 Shared intermediate Z^{(i)} (n_ao, n_qc) for each LMO i
        let z_occ: Vec<Vec<f64>> = (0..o)
            .into_par_iter()
            .map(|i| {
                let c_id = comp_of[i];
                let n_qc = comps[c_id].n_q_eff;
                let mut z_i = vec![0.0f64; n_ao * n_qc];
                for &(n, q_idx) in &strong_adj[i] {
                    let q = &pairs[q_idx];
                    let nq = q.n_pno;
                    let tt_in = oriented_tt(&pairs, q_idx, i, n, &t2);
                    let b_n = if i >= n { &q.b_comp_j_pno } else { &q.b_comp_i_pno };
                    let mut tb = vec![0.0f64; nq * n_qc];
                    gemm_nn_into(nq, n_qc, nq, &tt_in, b_n, &mut tb);
                    let mut contrib = vec![0.0f64; n_ao * n_qc];
                    gemm_nn_into(n_ao, n_qc, nq, &q.c_pno, &tb, &mut contrib);
                    for idx in 0..n_ao * n_qc {
                        z_i[idx] += contrib[idx];
                    }
                }
                z_i
            })
            .collect();

        // Recover raw spherical Z_raw^{(i)} (n_ao, n_aux_sph) for exact pair-local Ring A+B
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

        // 10.4 Dressed Fock blocks: G_t1_oo, F_mi_tilde, F_ov_hat, U_vv
        let mut g_t1_oo = vec![0.0f64; o * o];
        let mut f_mi_tilde = vec![0.0f64; o * o];
        for i in 0..o {
            for m in 0..o {
                let dm = if m == i { 0.0 } else { f_lmo[m * o + i] };
                f_mi_tilde[m * o + i] = dm;
            }
        }
        for (c_id, comp) in comps.iter().enumerate() {
            let n_qc = comp.n_q_eff;
            let vq = &comp_v_q_t1[c_id];
            let m_tk = &comp_m_tk[c_id];
            for m in 0..o {
                if comp_of[m] != c_id { continue; }
                for i in 0..o {
                    if comp_of[i] != c_id { continue; }
                    let bmi = &comp.b_oo[(m * o + i) * n_qc..(m * o + i + 1) * n_qc];
                    let mut coul = 0.0f64;
                    for q in 0..n_qc {
                        coul += bmi[q] * vq[q];
                    }
                    let mut exch = 0.0f64;
                    for k in 0..o {
                        if comp_of[k] != c_id { continue; }
                        let bmk = &m_tk[(m * o + k) * n_qc..(m * o + k + 1) * n_qc];
                        let bki = &comp.b_oo[(k * o + i) * n_qc..(k * o + i + 1) * n_qc];
                        for q in 0..n_qc {
                            exch += bmk[q] * bki[q];
                        }
                    }
                    let g_mi = coul - exch;
                    g_t1_oo[m * o + i] = g_mi;
                    f_mi_tilde[m * o + i] += g_mi;

                    // +sum_{rho, Q} B_comp_occ_ao[m, rho, Q] * Z^{(i)}[rho, Q]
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

        // Precompute component-global F_ov_ao[c_id] (o, n_ao) ONCE per iteration (5000x faster!)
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
                    .map(|&m| {
                        let mut fm = vec![0.0f64; n_ao];
                        gemm_nn_into(n_ao, 1, n_qc, &comp.b_occ_ao[m], vq, &mut fm);
                        let mut ex = vec![0.0f64; n_ao];
                        for &k in &active_m {
                            let bmk = &m_tk[(m * o + k) * n_qc..(m * o + k + 1) * n_qc];
                            gemm_nn_into(n_ao, 1, n_qc, &comp.b_occ_ao[k], bmk, &mut ex);
                            for nu in 0..n_ao {
                                fm[nu] -= ex[nu];
                            }
                        }
                        (m, fm)
                    })
                    .collect();
                for (m, fm) in rows {
                    f_ao[m * n_ao..(m + 1) * n_ao].copy_from_slice(&fm);
                }
                f_ao
            })
            .collect();

        // F_ov_hat[m, e_p] for each Strong pair p: single tiny GEMM!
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

        // Add +sum_e t1[i, e] * F_ov_hat[m, e] to F_mi_tilde[m, i]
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

        // U_vv[rho, nu] = -sum_{m, Q} Z^{(m)}[rho, Q] * B_comp_occ_ao[m][nu, Q]
        let mut comp_u_vv = vec![vec![0.0f64; n_ao * n_ao]; n_comps];
        for (c_id, comp) in comps.iter().enumerate() {
            let n_qc = comp.n_q_eff;
            let mut uvv = vec![0.0f64; n_ao * n_ao];
            let mut tmp = vec![0.0f64; n_ao * n_ao];
            for m in 0..o {
                if comp_of[m] != c_id { continue; }
                dlpno_gemm_nt(n_ao, n_ao, n_qc, &z_occ[m], &comp.b_occ_ao[m], &mut tmp, opts.use_gpu, &gpu_k, &gpu_fb);
                for idx in 0..n_ao * n_ao {
                    uvv[idx] -= tmp[idx];
                }
            }
            comp_u_vv[c_id] = uvv;
        }

        // F_ae_tilde and G_t1_vv for each Strong pair
        let f_vv_strong: Vec<(Vec<f64>, Vec<f64>)> = strong_indices
            .par_iter()
            .enumerate()
            .map(|(si, &p_idx)| {
                let p = &pairs[p_idx];
                let np = p.n_pno;
                let nq = p.n_q_eff;
                let t1p = &t1_proj_strong[si];
                let v_loc_arc = get_pair_v_loc(p, &v_sph).expect("valid local metric");
                let mut g_vv = vec![0.0f64; np * np];

                // Build v_loc_t1[R] = 2 * sum_m sum_c t1_proj[m, c] * B^{(p)}_{m, c, R}
                // and cache B_m_pno for active m (comp_of[m] == p.comp_id)
                let mut v_loc = vec![0.0f64; nq];
                let mut b_m_list: Vec<(usize, Vec<f64>)> = Vec::new();
                for m in 0..o {
                    if comp_of[m] != p.comp_id { continue; }
                    let tm = &t1p[m * np..(m + 1) * np];
                    let tmax = tm.iter().fold(0.0f64, |acc, &x| acc.max(x.abs()));
                    if tmax < 1e-13 { continue; }
                    let bm = build_b_m_pno(p, m, &v_loc_arc.0);
                    for c in 0..np {
                        let tc = 2.0 * tm[c];
                        if tc.abs() > 1e-15 {
                            let brow = &bm[c * nq..(c + 1) * nq];
                            for r in 0..nq {
                                v_loc[r] += tc * brow[r];
                            }
                        }
                    }
                    b_m_list.push((m, bm));
                }

                // Coulomb: 2 * sum_R B_ab[a, b, R] * v_loc[R]
                for a in 0..np {
                    for b in 0..=a {
                        let brow = &p.b_ab_pno[sym_idx(a, b) * nq..(sym_idx(a, b) + 1) * nq];
                        let mut val = 0.0f64;
                        for r in 0..nq {
                            val += brow[r] * v_loc[r];
                        }
                        g_vv[a * np + b] = val;
                        g_vv[b * np + a] = val;
                    }
                }
                // Exchange: -sum_m sum_{f, R} (B_ab[a, f, R] * t1p[m, f]) * B_m[b, R]
                let mut w_ar = vec![0.0f64; np * nq];
                let mut ex_ab = vec![0.0f64; np * np];
                for &(m, ref bm) in &b_m_list {
                    let tm = &t1p[m * np..(m + 1) * np];
                    w_ar.fill(0.0);
                    for a in 0..np {
                        let wr = &mut w_ar[a * nq..(a + 1) * nq];
                        for f in 0..np {
                            let tf = tm[f];
                            if tf.abs() < 1e-15 { continue; }
                            let brow = &p.b_ab_pno[sym_idx(a, f) * nq..(sym_idx(a, f) + 1) * nq];
                            for r in 0..nq {
                                wr[r] += tf * brow[r];
                            }
                        }
                    }
                    gemm_nt_into(np, np, nq, &w_ar, bm, &mut ex_ab);
                    for idx in 0..np * np {
                        g_vv[idx] -= ex_ab[idx];
                    }
                }

                // F_ae_tilde = G_t1_vv - sum_m t1_proj[m, a] * F_ov_hat[m, e] + (C_p)^T U_vv C_p
                let mut f_ae = g_vv.clone();
                let fov = &f_ov_hat_strong[si];
                for m in 0..o {
                    let tm = &t1p[m * np..(m + 1) * np];
                    let fr = &fov[m * np..(m + 1) * np];
                    for a in 0..np {
                        let ta = tm[a];
                        if ta.abs() < 1e-15 { continue; }
                        for e in 0..np {
                            f_ae[a * np + e] -= ta * fr[e];
                        }
                    }
                }
                let mut u_proj = vec![0.0f64; np * np];
                let mut tmp_uc = vec![0.0f64; n_ao * np];
                gemm_nn_into(n_ao, np, n_ao, &comp_u_vv[p.comp_id], &p.c_pno, &mut tmp_uc);
                gemm_tn_into(np, np, n_ao, &p.sc_pno, &tmp_uc, &mut u_proj);
                for idx in 0..np * np {
                    f_ae[idx] += u_proj[idx];
                }
                (g_vv, f_ae)
            })
            .collect();

        // 10.5 T1 residual in diagonal pair (i, i) PNO space
        let mut comp_w_t1 = vec![vec![0.0f64; n_ao * o]; n_comps];
        for (c_id, _comp) in comps.iter().enumerate() {
            let n_qc = comps[c_id].n_q_eff;
            let oo_ket = &comp_oo_ket[c_id];
            let mut wt = vec![0.0f64; n_ao * o];
            let mut b_m_i = vec![0.0f64; o * n_qc];
            let mut contrib = vec![0.0f64; n_ao * o];
            for m in 0..o {
                if comp_of[m] != c_id { continue; }
                b_m_i.copy_from_slice(&oo_ket[m * o * n_qc..(m + 1) * o * n_qc]);
                dlpno_gemm_nt(n_ao, o, n_qc, &z_occ[m], &b_m_i, &mut contrib, opts.use_gpu, &gpu_k, &gpu_fb);
                for idx in 0..n_ao * o {
                    wt[idx] -= contrib[idx];
                }
            }
            comp_w_t1[c_id] = wt;
        }

        let t1_next: Vec<Vec<f64>> = (0..o)
            .into_par_iter()
            .map(|i| {
                let p_idx = diag_idx[i];
                let si = strong_pos[&p_idx];
                let p = &pairs[p_idx];
                let np = p.n_pno;
                let t1p = &t1_proj_strong[si];
                let fov_ii = &f_ov_hat_strong[si];
                let gvv_ii = &f_vv_strong[si].0;
                let ti = &t1[i];
                let mut rhs = vec![0.0f64; np];

                // Exact G_t1_ai[a] = sum_k [2 (i a | k t_k) - (i k | a t_k)] in diagonal pair (i, i) domain
                let nqr_ii = p.n_q_eff;
                let v_loc_ii_arc = get_pair_v_loc(p, &v_sph).expect("valid local metric");
                let b_oo_i = build_b_oo_col(&p.fit_ij, &v_loc_ii_arc.0, nqr_ii, &raw_occ_occ, o, n_aux_sph, i);
                let mut v_loc_ii = vec![0.0f64; nqr_ii];
                let mut bm_ii_list: Vec<(usize, Vec<f64>)> = Vec::new();
                for k in 0..o {
                    if comp_of[k] != p.comp_id { continue; }
                    let tk = &t1p[k * np..(k + 1) * np];
                    if tk.iter().fold(0.0f64, |acc, &x| acc.max(x.abs())) < 1e-13 { continue; }
                    let bk = build_b_m_pno(p, k, &v_loc_ii_arc.0);
                    for c in 0..np {
                        let tc = 2.0 * tk[c];
                        if tc.abs() > 1e-15 {
                            let brow = &bk[c * nqr_ii..(c + 1) * nqr_ii];
                            for r in 0..nqr_ii {
                                v_loc_ii[r] += tc * brow[r];
                            }
                        }
                    }
                    bm_ii_list.push((k, bk));
                }
                let mut g_t1_ai = vec![0.0f64; np];
                for a in 0..np {
                    let bi_row = &p.b_i_pno[a * nqr_ii..(a + 1) * nqr_ii];
                    let mut coul = 0.0f64;
                    for r in 0..nqr_ii {
                        coul += bi_row[r] * v_loc_ii[r];
                    }
                    g_t1_ai[a] = coul;
                }
                let mut w_ar_ii = vec![0.0f64; np * nqr_ii];
                for &(k, _) in &bm_ii_list {
                    let tk = &t1p[k * np..(k + 1) * np];
                    let bik = &b_oo_i[k * nqr_ii..(k + 1) * nqr_ii];
                    w_ar_ii.fill(0.0);
                    for a in 0..np {
                        let wr = &mut w_ar_ii[a * nqr_ii..(a + 1) * nqr_ii];
                        for f in 0..np {
                            let tf = tk[f];
                            if tf.abs() < 1e-15 { continue; }
                            let brow = &p.b_ab_pno[sym_idx(a, f) * nqr_ii..(sym_idx(a, f) + 1) * nqr_ii];
                            for r in 0..nqr_ii {
                                wr[r] += tf * brow[r];
                            }
                        }
                        let mut ex = 0.0f64;
                        for r in 0..nqr_ii {
                            ex += bik[r] * wr[r];
                        }
                        g_t1_ai[a] -= ex;
                    }
                }

                // Term 1: F_hat_ai (excluding diagonal F_ii / eps_a)
                for a in 0..np {
                    rhs[a] += g_t1_ai[a];
                    for e in 0..np {
                        rhs[a] += gvv_ii[a * np + e] * ti[e];
                    }
                    for m in 0..o {
                        let f_mi = (if m == i { 0.0 } else { f_lmo[m * o + i] }) + g_t1_oo[m * o + i];
                        let mut f_ov_t = 0.0f64;
                        for e in 0..np {
                            f_ov_t += fov_ii[m * np + e] * ti[e];
                        }
                        rhs[a] -= t1p[m * np + a] * (f_mi + f_ov_t);
                    }
                }

                // Term 2: +sum_{m: (i,m) strong} (S^{ii, im} Tt^{im}) F_ov_hat[im][m, :]
                for &(m, q_idx) in &strong_adj[i] {
                    let q = &pairs[q_idx];
                    let nq = q.n_pno;
                    let q_si = strong_pos[&q_idx];
                    let s_iq = get_s_pq(&pairs, &s_cache, v, p_idx, q_idx);
                    let tt_im = oriented_tt(&pairs, q_idx, i, m, &t2);
                    let fov_q = &f_ov_hat_strong[q_si][m * nq..(m + 1) * nq];
                    let mut tf = vec![0.0f64; nq];
                    gemm_nn_into(nq, 1, nq, &tt_im, fov_q, &mut tf);
                    let mut stf = vec![0.0f64; np];
                    gemm_nn_into(np, 1, nq, &s_iq, &tf, &mut stf);
                    for a in 0..np {
                        rhs[a] += stf[a];
                    }

                    // Term 3: +sum_m S^{ii, im} r_ovvv[im]
                    let nqr = q.n_q_eff;
                    let bm_q = if i >= m { &q.b_j_pno } else { &q.b_i_pno };
                    // X[f, R] = sum_e Tt^{im}[f, e] * bm_q[e, R]
                    let mut x_fr = vec![0.0f64; nq * nqr];
                    gemm_nn_into(nq, nqr, nq, &tt_im, bm_q, &mut x_fr);
                    let mut r_q = vec![0.0f64; nq];
                    // B_ab[c, f, R] * X[f, R]
                    for c in 0..nq {
                        let mut acc = 0.0f64;
                        for f in 0..nq {
                            let brow = &q.b_ab_pno[sym_idx(c, f) * nqr..(sym_idx(c, f) + 1) * nqr];
                            let xrow = &x_fr[f * nqr..(f + 1) * nqr];
                            for r in 0..nqr {
                                acc += brow[r] * xrow[r];
                            }
                        }
                        r_q[c] = acc;
                    }
                    // -sum_n t1_proj[q][n, c] * sum_{f, R} B_n[f, R] * X[f, R]
                    let t1q = &t1_proj_strong[q_si];
                    let v_loc_q = get_pair_v_loc(q, &v_sph).expect("valid local metric");
                    for n in 0..o {
                        if comp_of[n] != q.comp_id { continue; }
                        let tn = &t1q[n * nq..(n + 1) * nq];
                        let tmax = tn.iter().fold(0.0f64, |acc, &x| acc.max(x.abs()));
                        if tmax < 1e-13 { continue; }
                        let bn_q = build_b_m_pno(q, n, &v_loc_q.0);
                        let mut dot = 0.0f64;
                        for idx in 0..nq * nqr {
                            dot += bn_q[idx] * x_fr[idx];
                        }
                        for c in 0..nq {
                            r_q[c] -= tn[c] * dot;
                        }
                    }
                    let mut s_rq = vec![0.0f64; np];
                    gemm_nn_into(np, 1, nq, &s_iq, &r_q, &mut s_rq);
                    for a in 0..np {
                        rhs[a] += s_rq[a];
                    }
                }

                // Term 4: +(S C_ii)^T W_t1[:, i]
                let wt_i: Vec<f64> = (0..n_ao).map(|mu| comp_w_t1[p.comp_id][mu * o + i]).collect();
                let mut t4 = vec![0.0f64; np];
                gemm_tn_into(np, 1, n_ao, &p.sc_pno, &wt_i, &mut t4);
                for a in 0..np {
                    rhs[a] += t4[a];
                }

                // Divide by F_ii - eps_a
                let f_ii = f_lmo[i * o + i];
                let mut t_new = vec![0.0f64; np];
                for a in 0..np {
                    t_new[a] = rhs[a] / (f_ii - p.eps_pno[a]);
                }
                t_new
            })
            .collect();

        // 10.6 T2 residual for each Strong pair p = (i, j)
        let t2_next_strong: Vec<Vec<f64>> = strong_indices
            .par_iter()
            .enumerate()
            .map(|(si, &p_idx)| {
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
                let v_loc_arc = get_pair_v_loc(p, &v_sph).expect("valid local metric");
                let v_loc_p = &v_loc_arc.0;
                let b_oo_i = build_b_oo_col(&p.fit_ij, v_loc_p, nqr, &raw_occ_occ, o, n_aux_sph, i);
                let b_oo_j = if i == j {
                    b_oo_i.clone()
                } else {
                    build_b_oo_col(&p.fit_ij, v_loc_p, nqr, &raw_occ_occ, o, n_aux_sph, j)
                };

                // Active T1-dressed virtual-hole B_m_pno cache for this pair (reused in Ring C!)
                let mut b_m_cache: HashMap<usize, Vec<f64>> = HashMap::new();
                for m in 0..o {
                    if comp_of[m] != c_id { continue; }
                    let tm = &t1p[m * np..(m + 1) * np];
                    if tm.iter().fold(0.0f64, |acc, &x| acc.max(x.abs())) >= 1e-13 {
                        b_m_cache.insert(m, build_b_m_pno(p, m, v_loc_p));
                    }
                }

                // Build dressed B_hat[R, a, c] = B_ab[a, c, R] - sum_m t1p[m, a] * B_m[c, R]
                let mut b_hat = vec![0.0f64; nqr * pp];
                for a in 0..np {
                    for c in 0..np {
                        let brow = &p.b_ab_pno[sym_idx(a, c) * nqr..(sym_idx(a, c) + 1) * nqr];
                        for r in 0..nqr {
                            b_hat[r * pp + a * np + c] = brow[r];
                        }
                    }
                }
                for (&m, bm) in &b_m_cache {
                    let tm = &t1p[m * np..(m + 1) * np];
                    for a in 0..np {
                        let ta = tm[a];
                        if ta.abs() < 1e-15 { continue; }
                        for c in 0..np {
                            let brow = &bm[c * nqr..(c + 1) * nqr];
                            for r in 0..nqr {
                                b_hat[r * pp + a * np + c] -= ta * brow[r];
                            }
                        }
                    }
                }

                // Build dressed B_i_hat[a, R] = B_i[a, R] + sum_c B_hat[R, a, c] * t1p[i, c]
                // Wait: in exact dressed notation:
                //   B_i_hat[a, R] = B_i[a, R] - sum_m t1p[m, a] * B_oo[m, i, R]
                //                   + sum_c B_hat[R, a, c] * t1p[i, c]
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
                        if ta.abs() < 1e-15 { continue; }
                        for r in 0..nqr {
                            b_i_hat[a * nqr + r] -= ta * bmi[r];
                            b_j_hat[a * nqr + r] -= ta * bmj[r];
                        }
                    }
                }
                for a in 0..np {
                    for r in 0..nqr {
                        let row = &b_hat[r * pp + a * np..r * pp + (a + 1) * np];
                        let mut si_val = 0.0f64;
                        let mut sj_val = 0.0f64;
                        for c in 0..np {
                            si_val += row[c] * ti[c];
                            sj_val += row[c] * tj[c];
                        }
                        b_i_hat[a * nqr + r] += si_val;
                        b_j_hat[a * nqr + r] += sj_val;
                    }
                }

                // 6a. Dressed bare K^(T1) = B_i_hat * B_j_hat^T
                let mut res = vec![0.0f64; pp];
                gemm_nt_into(np, np, nqr, &b_i_hat, &b_j_hat, &mut res);

                // 6b. Dressed PPL: sum_{c,d} (a_hat c | b_hat d) T^{ij}_{cd} (GPU cuBLAS!)
                eval_pair_ppl(np, nqr, &b_hat, tp, &mut res, opts.use_gpu, &gpu_k, &gpu_fb);

                // 6c. Dressed HHL: sum_{m,n strong} W_mnij * (S^{p,mn} T^{mn} S^{mn,p})
                let oo_ket = &comp_oo_ket[c_id];
                let mut w_mn = vec![0.0f64; o * o];
                for m in 0..o {
                    if comp_of[m] != c_id { continue; }
                    let bmi = &oo_ket[(m * o + i) * n_qc..(m * o + i + 1) * n_qc];
                    for n in 0..o {
                        if comp_of[n] != c_id { continue; }
                        let bnj = &oo_ket[(n * o + j) * n_qc..(n * o + j + 1) * n_qc];
                        let mut val = 0.0f64;
                        for q in 0..n_qc {
                            val += bmi[q] * bnj[q];
                        }
                        w_mn[m * o + n] = val;
                    }
                }
                for &q_idx in &strong_indices {
                    let q = &pairs[q_idx];
                    if q.comp_id != c_id { continue; }
                    let m = q.i;
                    let n = q.j;
                    let nq = q.n_pno;
                    // Compute S^{q, p} ONCE per (p, q) and reuse S^{p, q} = (S^{q, p})^T below
                    let s_qp = get_s_pq(&pairs, &s_cache, v, q_idx, p_idx);
                    let mut t_in_q = vec![0.0f64; nq * nq];
                    project_mat(nq, np, &s_qp, tp, &mut t_in_q);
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
                    let mut s_pq = vec![0.0f64; np * nq];
                    for r in 0..nq {
                        for c in 0..np {
                            s_pq[c * nq + r] = s_qp[r * np + c];
                        }
                    }
                    let mut proj = vec![0.0f64; pp];
                    project_mat(np, nq, &s_pq, &t2[q_idx], &mut proj);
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

                // 6d. Dressed external Fock: T * F_ae^T + F_ae * T - sum_m F_mi_tilde * T_proj
                let f_ae = &f_vv_strong[si].1;
                let mut tmp1 = vec![0.0f64; pp];
                let mut tmp2 = vec![0.0f64; pp];
                gemm_nt_into(np, np, np, tp, f_ae, &mut tmp1);
                gemm_nn_into(np, np, np, f_ae, tp, &mut tmp2);
                for idx in 0..pp {
                    res[idx] += tmp1[idx] + tmp2[idx];
                }
                for &(m, q_idx) in &strong_adj[j] {
                    let f_mi = f_mi_tilde[m * o + i];
                    if f_mi.abs() < 1e-14 { continue; }
                    let q = &pairs[q_idx];
                    let s_pq = get_s_pq(&pairs, &s_cache, v, p_idx, q_idx);
                    let t_mj = oriented_t(&pairs, q_idx, m, j, &t2);
                    project_mat(np, q.n_pno, &s_pq, &t_mj, &mut tmp1);
                    for idx in 0..pp {
                        res[idx] -= f_mi * tmp1[idx];
                    }
                }
                for &(m, q_idx) in &strong_adj[i] {
                    let f_mj = f_mi_tilde[m * o + j];
                    if f_mj.abs() < 1e-14 { continue; }
                    let q = &pairs[q_idx];
                    let s_pq = get_s_pq(&pairs, &s_cache, v, p_idx, q_idx);
                    let t_im = oriented_t(&pairs, q_idx, i, m, &t2);
                    project_mat(np, q.n_pno, &s_pq, &t_im, &mut tmp1);
                    for idx in 0..pp {
                        res[idx] -= f_mj * tmp1[idx];
                    }
                }

                // 6e. Dressed Ring Terms (symmetrized P_(ia, jb))
                //   A+B: exact T1-dressed Coulomb linear + quadratic in pair p local fitting domain
                let n_qr_p = p.fit_ij.len();
                let mut z_ip_loc = vec![0.0f64; np * nqr];
                let mut z_jp_loc = vec![0.0f64; np * nqr];
                let project_z_local = |occ_idx: usize, dst: &mut [f64]| {
                    let z_sph = &z_raw_occ[occ_idx];
                    let mut z_ao_loc = vec![0.0f64; n_ao * n_qr_p];
                    for mu in 0..n_ao {
                        let srow = &z_sph[mu * n_aux_sph..(mu + 1) * n_aux_sph];
                        let drow = &mut z_ao_loc[mu * n_qr_p..(mu + 1) * n_qr_p];
                        for (cq, &gq) in p.fit_ij.iter().enumerate() {
                            drow[cq] = srow[gq];
                        }
                    }
                    let mut tmp_p = vec![0.0f64; np * n_qr_p];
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

                //   C: Exchange linear in pair p local fitting domain (lazy b_m_cache reuse)
                let tj_active = tj.iter().fold(0.0f64, |acc, &x| acc.max(x.abs())) >= 1e-13;
                let ti_active = ti.iter().fold(0.0f64, |acc, &x| acc.max(x.abs())) >= 1e-13;
                let mut b_m_jhat = vec![0.0f64; nqr];
                let mut b_m_ihat = vec![0.0f64; nqr];
                let mut j_pm = vec![0.0f64; pp];
                let mut t_proj = vec![0.0f64; pp];
                for &(m, q_idx) in &strong_adj[i] {
                    let q = &pairs[q_idx];
                    b_m_jhat.copy_from_slice(&b_oo_j[m * nqr..(m + 1) * nqr]);
                    if tj_active {
                        let bm_m = b_m_cache.entry(m).or_insert_with(|| build_b_m_pno(p, m, v_loc_p));
                        for c in 0..np {
                            let tc = tj[c];
                            if tc.abs() < 1e-15 { continue; }
                            let brow = &bm_m[c * nqr..(c + 1) * nqr];
                            for r in 0..nqr {
                                b_m_jhat[r] += tc * brow[r];
                            }
                        }
                    }
                    j_pm.fill(0.0);
                    for r in 0..nqr {
                        let w = b_m_jhat[r];
                        let br = &b_hat[r * pp..(r + 1) * pp];
                        for idx in 0..pp {
                            j_pm[idx] += w * br[idx];
                        }
                    }
                    let s_pq = get_s_pq(&pairs, &s_cache, v, p_idx, q_idx);
                    let t_im = oriented_t(&pairs, q_idx, i, m, &t2);
                    project_mat(np, q.n_pno, &s_pq, &t_im, &mut t_proj);
                    gemm_nt_into(np, np, np, &t_proj, &j_pm, &mut tmp1);
                    gemm_nn_into(np, np, np, &j_pm, &t_proj, &mut tmp2);
                    for idx in 0..pp {
                        res[idx] -= tmp1[idx] + tmp2[idx];
                    }
                }
                for &(m, q_idx) in &strong_adj[j] {
                    let q = &pairs[q_idx];
                    b_m_ihat.copy_from_slice(&b_oo_i[m * nqr..(m + 1) * nqr]);
                    if ti_active {
                        let bm_m = b_m_cache.entry(m).or_insert_with(|| build_b_m_pno(p, m, v_loc_p));
                        for c in 0..np {
                            let tc = ti[c];
                            if tc.abs() < 1e-15 { continue; }
                            let brow = &bm_m[c * nqr..(c + 1) * nqr];
                            for r in 0..nqr {
                                b_m_ihat[r] += tc * brow[r];
                            }
                        }
                    }
                    j_pm.fill(0.0);
                    for r in 0..nqr {
                        let w = b_m_ihat[r];
                        let br = &b_hat[r * pp..(r + 1) * pp];
                        for idx in 0..pp {
                            j_pm[idx] += w * br[idx];
                        }
                    }
                    let s_pq = get_s_pq(&pairs, &s_cache, v, p_idx, q_idx);
                    let t_mj = oriented_t(&pairs, q_idx, m, j, &t2);
                    project_mat(np, q.n_pno, &s_pq, &t_mj, &mut t_proj);
                    gemm_nn_into(np, np, np, &j_pm, &t_proj, &mut tmp1);
                    gemm_nt_into(np, np, np, &t_proj, &j_pm, &mut tmp2);
                    for idx in 0..pp {
                        res[idx] -= tmp1[idx] + tmp2[idx];
                    }
                }

                //   D: Exchange quadratic (screened on surviving (m, n), exact (i,a)<->(j,b) swap)
                let eval_ring_d = |occ1: usize, occ2: usize| -> Vec<f64> {
                    let mut d_acc = vec![0.0f64; pp];
                    let mut lt1 = vec![0.0f64; pp];
                    let mut lt2 = vec![0.0f64; pp];
                    for &(m, im_idx) in &strong_adj[occ1] {
                        let im_q = &pairs[im_idx];
                        let s_p_im = get_s_pq(&pairs, &s_cache, v, p_idx, im_idx);
                        let t_im = oriented_t(&pairs, im_idx, occ1, m, &t2);
                        let tt_im = oriented_tt(&pairs, im_idx, occ1, m, &t2);
                        let mut tim_p = vec![0.0f64; pp];
                        let mut ttim_p = vec![0.0f64; pp];
                        project_mat(np, im_q.n_pno, &s_p_im, &t_im, &mut tim_p);
                        project_mat(np, im_q.n_pno, &s_p_im, &tt_im, &mut ttim_p);
                        for &(n, nj_idx) in &strong_adj[occ2] {
                            let Some(&mn_idx) = pair_map.get(&pair_key(m, n)) else {
                                continue;
                            };
                            let mn_q = &pairs[mn_idx];
                            let nmn = mn_q.n_pno;
                            let mut k_mn_or = vec![0.0f64; nmn * nmn];
                            if m >= n {
                                k_mn_or.copy_from_slice(&mn_q.k_pno);
                            } else {
                                for r in 0..nmn {
                                    for c in 0..nmn {
                                        k_mn_or[c * nmn + r] = mn_q.k_pno[r * nmn + c];
                                    }
                                }
                            }
                            let k_norm = k_mn_or.iter().map(|x| x * x).sum::<f64>().sqrt();
                            if k_norm < 1e-10 {
                                continue;
                            }
                            let nj_q = &pairs[nj_idx];
                            let s_p_nj = get_s_pq(&pairs, &s_cache, v, p_idx, nj_idx);
                            let t_nj = oriented_t(&pairs, nj_idx, n, occ2, &t2);
                            let mut tnj_p = vec![0.0f64; pp];
                            project_mat(np, nj_q.n_pno, &s_p_nj, &t_nj, &mut tnj_p);

                            let s_p_mn = get_s_pq(&pairs, &s_cache, v, p_idx, mn_idx);
                            let mut k_p_mat = vec![0.0f64; pp];
                            project_mat(np, nmn, &s_p_mn, &k_mn_or, &mut k_p_mat);

                            // Term D1: -0.5 * Tt^{im} * (K^{mn})^T * T^{nj}
                            gemm_nt_into(np, np, np, &ttim_p, &k_p_mat, &mut lt1);
                            gemm_nn_into(np, np, np, &lt1, &tnj_p, &mut lt2);
                            for idx in 0..pp {
                                d_acc[idx] -= 0.5 * lt2[idx];
                            }
                            // Term D2: +0.5 * T^{im} * (K^{mn})^T * (T^{nj})^T
                            gemm_nt_into(np, np, np, &tim_p, &k_p_mat, &mut lt1);
                            gemm_nt_into(np, np, np, &lt1, &tnj_p, &mut lt2);
                            for idx in 0..pp {
                                d_acc[idx] += 0.5 * lt2[idx];
                            }
                            // Term D3: +0.5 * T^{nj} * K^{mn} * T^{im}
                            gemm_nn_into(np, np, np, &tnj_p, &k_p_mat, &mut lt1);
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

                // Update amplitude: t_new = res / (f_ii + f_jj - eps_a - eps_b)
                let f_ij = f_lmo[i * o + i] + f_lmo[j * o + j];
                let mut t_new = vec![0.0f64; pp];
                for a in 0..np {
                    let da = f_ij - p.eps_pno[a];
                    for b in 0..np {
                        t_new[a * np + b] = res[a * np + b] / (da - p.eps_pno[b]);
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
            })
            .collect();

        // Compute residual norm and energy
        let mut max_res = 0.0f64;
        let mut pack_amp = Vec::with_capacity(total_ccsd_elems);
        let mut pack_err = Vec::with_capacity(total_ccsd_elems);
        for i in 0..o {
            for (&nv, &ov) in t1_next[i].iter().zip(&t1[i]) {
                let d = nv - ov;
                if d.abs() > max_res { max_res = d.abs(); }
                pack_amp.push(nv);
                pack_err.push(d);
            }
        }
        for (si, &p_idx) in strong_indices.iter().enumerate() {
            for (&nv, &ov) in t2_next_strong[si].iter().zip(&t2[p_idx]) {
                let d = nv - ov;
                if d.abs() > max_res { max_res = d.abs(); }
                pack_amp.push(nv);
                pack_err.push(d);
            }
        }

        // Compute strong-pair CCSD energy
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
                t2[p_idx] = t2_next_strong[si].clone();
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

    // Free CCSD-only intermediates before entering (T0)
    for p in &mut pairs {
        p.b_ab_pno = Vec::new();
        p.b_comp_i_pno = Vec::new();
        p.b_comp_j_pno = Vec::new();
        p.v_loc_metric = None;
    }
    drop(comps);
    drop(s_cache);
    drop(t2_mp2);
    drop(pair_metric_cache);

    // ========================================================================
    // 11. Semi-canonical perturbative triples DLPNO-CCSD(T0)
    // ========================================================================
    let mut e_t0_eh = 0.0f64;
    let mut n_triples = 0usize;
    if opts.level == DlpnoLevel::CcsdT0 {
        let mut triples = Vec::new();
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
                    let is_strong_triple = n_strong == 3;
                    triples.push((i, j, k, p_ij, p_ik, p_jk, is_strong_triple));
                }
            }
        }
        n_triples = triples.len();

        // Precompute deduplicated V_ijk^{-1/2} metrics across triples (30x-50x (T0) speedup!)
        let triple_metric_cache = MetricCache::new(1_024 << 20);
        if let Some((ref gv, geff)) = global_v_inv_sqrt {
            triple_metric_cache.insert_precomputed((0..n_aux_sph).collect(), Arc::new((gv.clone(), geff)));
        }
        {
            let mut fit_freq: HashMap<Vec<usize>, usize> = HashMap::new();
            for &(i, j, k, _, _, _, _) in &triples {
                let fit_ijk = sorted_union3(&fit_i_sph[i], &fit_i_sph[j], &fit_i_sph[k]);
                if !fit_ijk.is_empty() {
                    *fit_freq.entry(fit_ijk).or_insert(0) += 1;
                }
            }
            let mut unique_fits: Vec<(Vec<usize>, usize)> = fit_freq.into_iter().collect();
            unique_fits.sort_by_key(|a| std::cmp::Reverse(a.1));
            let ordered_fits: Vec<Vec<usize>> = unique_fits.into_iter().map(|(f, _)| f).collect();
            let n_cached = triple_metric_cache.prepopulate(&ordered_fits, &v_sph)?;
            if opts.heartbeat {
                eprintln!(
                    "[dlpno-ccsd(t0)] triples={} unique_fit={} cached_fit={} ram={:.0} MiB",
                    n_triples, ordered_fits.len(), n_cached, current_peak_ram_mib()
                );
            }
        }

        // Precompute converged pair densities D^{pq} for all surviving pairs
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
                        let val = 0.5 * scale * ((d1[a * np + b] + d2[a * np + b]) + (d1[b * np + a] + d2[b * np + a]));
                        out[a * np + b] = val;
                        out[b * np + a] = val;
                    }
                }
                out
            })
            .collect();

        // Global C_T1 for projecting T1 into each triple's TNO space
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

        // Evaluate TNO triples in parallel
        let eval_triple = |i: usize,
                           j: usize,
                           k: usize,
                           p_ij: usize,
                           p_ik: usize,
                           p_jk: usize,
                           is_strong: bool,
                           pao_pao_opt: Option<&[f64]>|
         -> Result<f64, CalcError> {
            let dom_ijk = sorted_union3(&dom_i_pao[i], &dom_i_pao[j], &dom_i_pao[k]);
            let fit_ijk = sorted_union3(&fit_i_sph[i], &fit_i_sph[j], &fit_i_sph[k]);
            let n_dom = dom_ijk.len();
            let n_qr = fit_ijk.len();
            if n_dom == 0 || n_qr == 0 {
                return Ok(0.0);
            }

            // Build TNO basis directly in canonical virtual space from the 3 distinct pair densities
            // D_ijk = (1/3) (U_ij D_ij U_ij^T + U_ik D_ik U_ik^T + U_jk D_jk U_jk^T)
            // Compact via Gram orthogonalization of [U_ij, U_ik, U_jk]!
            let mut uniq_pairs = vec![p_ij];
            if p_ik != p_ij { uniq_pairs.push(p_ik); }
            if p_jk != p_ij && p_jk != p_ik { uniq_pairs.push(p_jk); }
            let n_span_raw: usize = uniq_pairs.iter().map(|&idx| pairs[idx].n_pno).sum();
            let mut w_vir = vec![0.0f64; v * n_span_raw];
            let mut col_off = 0usize;
            for &idx in &uniq_pairs {
                let p = &pairs[idx];
                for r in 0..v {
                    w_vir[r * n_span_raw + col_off..r * n_span_raw + col_off + p.n_pno]
                        .copy_from_slice(&p.u_vir_to_pno[r * p.n_pno..(r + 1) * p.n_pno]);
                }
                col_off += p.n_pno;
            }
            let mut gram = Matrix2D::zeros(n_span_raw, n_span_raw);
            gemm_tn_into(n_span_raw, n_span_raw, v, &w_vir, &w_vir, &mut gram.data);
            let eig_g = eigh_symmetric(&gram)?;
            let mut kept_g = Vec::with_capacity(n_span_raw);
            for (g_i, &ev) in eig_g.eigenvalues.iter().enumerate() {
                if ev > 1e-10 {
                    kept_g.push((g_i, 1.0 / ev.sqrt()));
                }
            }
            let n_orth = kept_g.len();
            if n_orth == 0 {
                return Ok(0.0);
            }
            let mut x_g = vec![0.0f64; n_span_raw * n_orth];
            for r in 0..n_span_raw {
                for (c, &(g_i, inv_s)) in kept_g.iter().enumerate() {
                    x_g[r * n_orth + c] = eig_g.eigenvectors.get(r, g_i) * inv_s;
                }
            }
            let mut q_vir = vec![0.0f64; v * n_orth];
            gemm_nn_into(v, n_orth, n_span_raw, &w_vir, &x_g, &mut q_vir);

            // Average pair density projected into q_vir
            let mut d_avg = Matrix2D::zeros(n_orth, n_orth);
            let mut contrib = vec![0.0f64; n_orth * n_orth];
            for &idx in &[p_ij, p_ik, p_jk] {
                let p = &pairs[idx];
                let mut proj = vec![0.0f64; n_orth * p.n_pno];
                gemm_tn_into(n_orth, p.n_pno, v, &q_vir, &p.u_vir_to_pno, &mut proj);
                project_mat(n_orth, p.n_pno, &proj, &pair_dens[idx], &mut contrib);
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
            let eig_d = eigh_symmetric(&d_avg)?;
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
            let mut u_tno_raw = vec![0.0f64; v * t];
            gemm_nn_into(v, t, n_orth, &q_vir, &u_keep, &mut u_tno_raw);

            // Canonicalize TNOs against diag(eps_vir)
            let mut f_tno = Matrix2D::zeros(t, t);
            for a in 0..t {
                for b in a..t {
                    let mut acc = 0.0f64;
                    for r in 0..v {
                        acc += u_tno_raw[r * t + a] * eps_vir[r] * u_tno_raw[r * t + b];
                    }
                    f_tno.set(a, b, acc);
                    f_tno.set(b, a, acc);
                }
            }
            let eig_ft = eigh_symmetric(&f_tno)?;
            let eps_tno = eig_ft.eigenvalues;
            let mut t_rot = vec![0.0f64; n_orth * t];
            gemm_nn_into(n_orth, t, t, &u_keep, &eig_ft.eigenvectors.data, &mut t_rot);
            let mut t_comb = vec![0.0f64; n_span_raw * t];
            gemm_nn_into(n_span_raw, t, n_orth, &x_g, &t_rot, &mut t_comb);
            let mut u_tno = vec![0.0f64; v * t];
            gemm_nn_into(v, t, n_span_raw, &w_vir, &t_comb, &mut u_tno);

            // Build d_tno (n_dom, t) directly from pair d_pao_to_pno (zero s_dom diagonalization!)
            let mut d_span_pao = vec![0.0f64; n_dom * n_span_raw];
            let mut col_off_d = 0usize;
            for &idx in &uniq_pairs {
                let p = &pairs[idx];
                for (r_p, &pao_g) in p.dom_ij.iter().enumerate() {
                    if let Ok(r_ijk) = dom_ijk.binary_search(&pao_g) {
                        d_span_pao[r_ijk * n_span_raw + col_off_d
                            ..r_ijk * n_span_raw + col_off_d + p.n_pno]
                            .copy_from_slice(&p.d_pao_to_pno[r_p * p.n_pno..(r_p + 1) * p.n_pno]);
                    }
                }
                col_off_d += p.n_pno;
            }
            let mut d_tno = vec![0.0f64; n_dom * t];
            gemm_nn_into(n_dom, t, n_span_raw, &d_span_pao, &t_comb, &mut d_tno);

            // TNO AO coefficients directly from PAO domain: c_tno = c_pao[:, dom_ijk] * d_tno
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
            gemm_nn_into(n_ao, t, n_ao, &s_ao.data, &c_tno, &mut sc_tno);

            // Local triple fitting metric V_ijk^{-1/2} (zero-copy Arc hit from deduplicated cache)
            let v_ijk_arc = triple_metric_cache.get_or_compute(&fit_ijk, &v_sph)?;
            let (ref v_ijk_inv, n_q) = *v_ijk_arc;

            // Build B_ov_tno for {i, j, k} -> (3, t, n_q) and B_oo_tno[m, p3, n_q]
            let occ_set = [i, j, k];
            let mut b_ov_tno = vec![0.0f64; 3 * t * n_q];
            for (slot, &m_occ) in occ_set.iter().enumerate() {
                let mut raw_m_ao = vec![0.0f64; n_ao * n_qr];
                for (cq, &gq) in fit_ijk.iter().enumerate() {
                    let src = &raw_occ_ao[gq * o_n + m_occ * n_ao..gq * o_n + (m_occ + 1) * n_ao];
                    for mu in 0..n_ao {
                        raw_m_ao[mu * n_qr + cq] = src[mu];
                    }
                }
                let mut tmp = vec![0.0f64; t * n_qr];
                gemm_tn_into(t, n_qr, n_ao, &c_tno, &raw_m_ao, &mut tmp);
                gemm_nt_into(
                    t,
                    n_q,
                    n_qr,
                    &tmp,
                    v_ijk_inv,
                    &mut b_ov_tno[slot * t * n_q..(slot + 1) * t * n_q],
                );
            }

            // Build B_oo_tno[m, slot, n_q] for m in 0..o, slot in 0..3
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

            // Build B_vv_tno[t, t, n_q] from contiguous raw_pao_pao cache (or direct fallback)
            let tt_sz = t * t;
            let mut b_vv_tno = vec![0.0f64; tt_sz * n_q];
            if let Some(pao_pao) = pao_pao_opt {
                let mut raw_tno_vv = vec![0.0f64; tt_sz * n_qr];
                let mut raw_dom = vec![0.0f64; n_dom * n_dom];
                let mut tmp_dom_t = vec![0.0f64; n_dom * t];
                let mut proj_tt = vec![0.0f64; tt_sz];
                for (cq, &gq) in fit_ijk.iter().enumerate() {
                    let pao_g = &pao_pao[gq * n_pao_sym..(gq + 1) * n_pao_sym];
                    for (r, &pr) in dom_ijk.iter().enumerate() {
                        let base = pr * (pr + 1) / 2;
                        for c in 0..=r {
                            let val = pao_g[base + dom_ijk[c]];
                            raw_dom[r * n_dom + c] = val;
                            raw_dom[c * n_dom + r] = val;
                        }
                    }
                    gemm_nn_into(n_dom, t, n_dom, &raw_dom, &d_tno, &mut tmp_dom_t);
                    gemm_tn_into(t, t, n_dom, &d_tno, &tmp_dom_t, &mut proj_tt);
                    for ab in 0..tt_sz {
                        raw_tno_vv[ab * n_qr + cq] = proj_tt[ab];
                    }
                }
                gemm_nt_into(tt_sz, n_q, n_qr, &raw_tno_vv, v_ijk_inv, &mut b_vv_tno);
            } else {
                // Streaming fallback when raw_pao_pao exceeds 1.8 GiB
                let p_blk = ((128usize << 20) / (n_ao * n_ao * 8).max(1)).clamp(1, 16);
                let mut ch_ao = vec![0.0f64; p_blk * n_ao * n_ao];
                let mut ch_tmp = vec![0.0f64; n_ao * t];
                let mut proj_tt = vec![0.0f64; tt_sz];
                let mut raw_tno_vv = vec![0.0f64; tt_sz * n_qr];
                let mut q0 = 0usize;
                while q0 < n_aux_sph {
                    let q_len = p_blk.min(n_aux_sph - q0);
                    let q1 = q0 + q_len;
                    let any = fit_ijk.iter().any(|&g| g >= q0 && g < q1);
                    if any {
                        compute_raw_p_chunk_ao_direct(primary, aux, &shell_sph_off, q0, q_len, &active_pairs, &mut ch_ao);
                        for (cq, &gq) in fit_ijk.iter().enumerate() {
                            if gq < q0 || gq >= q1 { continue; }
                            let pl = gq - q0;
                            let rp = &ch_ao[pl * n_ao * n_ao..(pl + 1) * n_ao * n_ao];
                            gemm_nn_into(n_ao, t, n_ao, rp, &c_tno, &mut ch_tmp);
                            gemm_tn_into(t, t, n_ao, &c_tno, &ch_tmp, &mut proj_tt);
                            for ab in 0..tt_sz {
                                raw_tno_vv[ab * n_qr + cq] = proj_tt[ab];
                            }
                        }
                    }
                    q0 = q1;
                }
                gemm_nt_into(tt_sz, n_q, n_qr, &raw_tno_vv, v_ijk_inv, &mut b_vv_tno);
            }

            // Build vvov_ebc[slot][e, b, c] = (slot c | e b) for slot in 0..3
            let ttt = tt_sz * t;
            let mut vvov_raw = vec![0.0f64; ttt];
            let mut vvov_ebc = vec![vec![0.0f64; ttt]; 3];
            for slot in 0..3 {
                let b_s = &b_ov_tno[slot * t * n_q..(slot + 1) * t * n_q];
                gemm_nt_into(t, tt_sz, n_q, b_s, &b_vv_tno, &mut vvov_raw);
                let dst = &mut vvov_ebc[slot];
                for c in 0..t {
                    let s_c = &vvov_raw[c * tt_sz..(c + 1) * tt_sz];
                    for b in 0..t {
                        for e in 0..t {
                            dst[(e * t + b) * t + c] = s_c[e * t + b];
                        }
                    }
                }
            }

            // Build ovov[s1, a, s2, b] = (s1 a | s2 b) and ooov[m, s1, s2, c] = (m s1 | s2 c)
            let mut ovov = vec![0.0f64; 3 * t * 3 * t];
            gemm_nt_into(3 * t, 3 * t, n_q, &b_ov_tno, &b_ov_tno, &mut ovov);
            let mut ooov = vec![0.0f64; o * 3 * 3 * t];
            gemm_nt_into(o * 3, 3 * t, n_q, &b_oo_tno, &b_ov_tno, &mut ooov);

            let get_ovov = |s1: usize, a: usize, s2: usize, b: usize| -> f64 {
                ovov[(s1 * t + a) * (3 * t) + s2 * t + b]
            };
            let get_ooov = |m: usize, s1: usize, s2: usize, c: usize| -> f64 {
                ooov[(m * 3 + s1) * (3 * t) + s2 * t + c]
            };

            // Project T1[i,j,k] and T2[p1, p2] into TNO space
            let mut t1_s = vec![0.0f64; 3 * t];
            for (slot, &m_occ) in occ_set.iter().enumerate() {
                let c_m: Vec<f64> = (0..n_ao).map(|mu| c_t1[mu * o + m_occ]).collect();
                gemm_tn_into(t, 1, n_ao, &sc_tno, &c_m, &mut t1_s[slot * t..(slot + 1) * t]);
            }

            let mut t2_pair = vec![vec![0.0f64; tt_sz]; 9];
            let mut t2_abm = vec![vec![0.0f64; tt_sz * o]; 3];
            let proj_t2 = |a_occ: usize, b_occ: usize| -> Vec<f64> {
                let Some(&idx) = pair_map.get(&pair_key(a_occ, b_occ)) else {
                    return vec![0.0f64; tt_sz];
                };
                let p = &pairs[idx];
                let mut s_tp = vec![0.0f64; t * p.n_pno];
                gemm_tn_into(t, p.n_pno, v, &u_tno, &p.u_vir_to_pno, &mut s_tp);
                let t_or = oriented_t(&pairs, idx, a_occ, b_occ, &t2);
                let mut out = vec![0.0f64; tt_sz];
                project_mat(t, p.n_pno, &s_tp, &t_or, &mut out);
                out
            };
            for s1 in 0..3 {
                for s2 in 0..3 {
                    t2_pair[s1 * 3 + s2] = proj_t2(occ_set[s1], occ_set[s2]);
                }
                for m in 0..o {
                    let tm = proj_t2(occ_set[s1], m);
                    for ab in 0..tt_sz {
                        t2_abm[s1][ab * o + m] = tm[ab];
                    }
                }
            }

            // Evaluate exact 6-permutation W_{abc} (identical to verified ccsd_t.rs!)
            let mut w = vec![0.0f64; ttt];
            let mut tmp_buf = vec![0.0f64; ttt];
            let mut ooov_mc = vec![0.0f64; o * t];
            let perms: [(usize, usize, usize, u8); 6] = [
                (0, 1, 2, 0),
                (0, 2, 1, 1),
                (1, 0, 2, 2),
                (1, 2, 0, 3),
                (2, 0, 1, 4),
                (2, 1, 0, 5),
            ];
            for &(s1, s2, s3, perm_id) in &perms {
                gemm_nn_into(t, tt_sz, t, &t2_pair[s1 * 3 + s2], &vvov_ebc[s3], &mut tmp_buf);
                for m in 0..o {
                    for c in 0..t {
                        ooov_mc[m * t + c] = get_ooov(m, s2, s3, c);
                    }
                }
                let t2m = &t2_abm[s1];
                for ab in 0..tt_sz {
                    let rt = &t2m[ab * o..(ab + 1) * o];
                    let ro = &mut tmp_buf[ab * t..(ab + 1) * t];
                    for m in 0..o {
                        let tm = -rt[m];
                        if tm != 0.0 {
                            let om = &ooov_mc[m * t..(m + 1) * t];
                            for c in 0..t {
                                ro[c] += tm * om[c];
                            }
                        }
                    }
                }
                match perm_id {
                    0 => {
                        for x in 0..ttt { w[x] += tmp_buf[x]; }
                    }
                    1 => {
                        for a in 0..t {
                            for c in 0..t {
                                let src = &tmp_buf[(a * t + c) * t..(a * t + c + 1) * t];
                                for b in 0..t { w[(a * t + b) * t + c] += src[b]; }
                            }
                        }
                    }
                    2 => {
                        for b in 0..t {
                            for a in 0..t {
                                let src = &tmp_buf[(b * t + a) * t..(b * t + a + 1) * t];
                                let dst = &mut w[(a * t + b) * t..(a * t + b + 1) * t];
                                for c in 0..t { dst[c] += src[c]; }
                            }
                        }
                    }
                    3 => {
                        for b in 0..t {
                            for c in 0..t {
                                let src = &tmp_buf[(b * t + c) * t..(b * t + c + 1) * t];
                                for a in 0..t { w[(a * t + b) * t + c] += src[a]; }
                            }
                        }
                    }
                    4 => {
                        for c in 0..t {
                            for a in 0..t {
                                let src = &tmp_buf[(c * t + a) * t..(c * t + a + 1) * t];
                                for b in 0..t { w[(a * t + b) * t + c] += src[b]; }
                            }
                        }
                    }
                    5 => {
                        for c in 0..t {
                            for b in 0..t {
                                let src = &tmp_buf[(c * t + b) * t..(c * t + b + 1) * t];
                                for a in 0..t { w[(a * t + b) * t + c] += src[a]; }
                            }
                        }
                    }
                    _ => unreachable!(),
                }
            }

            let e_ijk = f_lmo[i * o + i] + f_lmo[j * o + j] + f_lmo[k * o + k];
            let deg_fac = if i == j || j == k { 1.0 } else { 2.0 };
            let mut e_sum = 0.0f64;
            for a in 0..t {
                let ea = e_ijk - eps_tno[a];
                let t1a = t1_s[a];
                let att = a * tt_sz;
                for b in 0..t {
                    let eab = ea - eps_tno[b];
                    let t1b = t1_s[t + b];
                    let g_iajb = get_ovov(0, a, 1, b);
                    let abt = att + b * t;
                    let bat = b * tt_sz + a * t;
                    for c in 0..t {
                        let denom = eab - eps_tno[c];
                        let w_abc = w[abt + c];
                        let w_acb = w[att + c * t + b];
                        let w_bac = w[bat + c];
                        let w_bca = w[b * tt_sz + c * t + a];
                        let w_cab = w[c * tt_sz + a * t + b];
                        let w_cba = w[c * tt_sz + b * t + a];
                        let z_abc = 4.0 * w_abc - 2.0 * w_acb - 2.0 * w_bac - 2.0 * w_cba + w_bca + w_cab;
                        let v_abc = w_abc
                            + t1a * get_ovov(1, b, 2, c)
                            + t1b * get_ovov(0, a, 2, c)
                            + t1_s[2 * t + c] * g_iajb;
                        e_sum += (z_abc * v_abc) / denom;
                    }
                }
            }
            Ok(deg_fac * e_sum)
        };

        let pao_pao_slice = raw_pao_pao.as_deref();
        let t0_terms: Vec<f64> = triples
            .par_iter()
            .map(|&(i, j, k, p_ij, p_ik, p_jk, is_strong)| {
                eval_triple(i, j, k, p_ij, p_ik, p_jk, is_strong, pao_pao_slice)
            })
            .collect::<Result<Vec<_>, CalcError>>()?;
        e_t0_eh = t0_terms.into_iter().sum();

        if opts.heartbeat {
            eprintln!(
                "[dlpno-ccsd(t0)] triples={} E_(T0)={:.10} ram={:.0} MiB",
                n_triples, e_t0_eh, current_peak_ram_mib()
            );
        }
    }

    let e_corr_eh = e_strong_ccsd_eh + e_weak_mp2_eh + dp_strong + e_t0_eh;
    Ok(DlpnoResult {
        converged: lmp2_converged && ccsd_converged,
        iterations: ccsd_iters,
        lmp2_iterations: lmp2_iters,
        e_lmp2_eh,
        e_strong_ccsd_eh,
        e_weak_mp2_eh,
        e_pno_corr_eh: dp_strong,
        e_t0_eh,
        e_corr_eh,
        n_core,
        n_occ_corr: o,
        n_vir: v,
        n_pairs_total,
        n_pairs_strong,
        n_pairs_weak,
        n_triples,
        avg_pnos_per_pair,
        max_pnos_per_pair: max_pnos,
        pno_compression_ratio,
        pno_fraction_retained,
        lmo_unitarity_err,
        lmo_avg_atoms,
        lmo_avg_spread_bohr: lmo_avg_spread,
        lmo_sweeps,
        aux_basis_name: aux.name.clone(),
        n_aux_cart,
        n_aux_sph,
        gpu_kernel_invocations: gpu_k.load(Ordering::Relaxed),
        gpu_fallback_invocations: gpu_fb.load(Ordering::Relaxed),
        peak_ram_mib: current_peak_ram_mib(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ccsd::{ri_rccsd_t, RiCcsdOptions};
    use crate::mp2::ri_rmp2;
    use crate::rhf::rhf;
    use calchem_model::{Atom, ScfOptions};

    fn h2o() -> Molecule {
        Molecule::new(
            vec![
                Atom::from_angstrom("O", [0.0, 0.0, 0.1173]).unwrap(),
                Atom::from_angstrom("H", [0.0, 0.7572, -0.4692]).unwrap(),
                Atom::from_angstrom("H", [0.0, -0.7572, -0.4692]).unwrap(),
            ],
            0,
            1,
        )
    }

    fn ch4() -> Molecule {
        Molecule::new(
            vec![
                Atom::from_angstrom("C", [0.0, 0.0, 0.0]).unwrap(),
                Atom::from_angstrom("H", [0.629118, 0.629118, 0.629118]).unwrap(),
                Atom::from_angstrom("H", [-0.629118, -0.629118, 0.629118]).unwrap(),
                Atom::from_angstrom("H", [-0.629118, 0.629118, -0.629118]).unwrap(),
                Atom::from_angstrom("H", [0.629118, -0.629118, -0.629118]).unwrap(),
            ],
            0,
            1,
        )
    }

    fn h2o_dimer_50ang() -> Molecule {
        let m = h2o();
        let mut atoms = m.atoms.clone();
        for a in m.atoms {
            let pos = a.position_bohr;
            let shift = 50.0 * calchem_model::ANGSTROM_TO_BOHR;
            atoms.push(Atom {
                position_bohr: [pos[0] + shift, pos[1], pos[2]],
                ..a
            });
        }
        Molecule::new(atoms, 0, 1)
    }

    fn wfn_c_mat(wfn: &calchem_model::ScfWavefunction) -> (Matrix2D, usize) {
        let stride = wfn.mo_row_stride().unwrap_or(wfn.n_ao);
        let mut c = Matrix2D::zeros(wfn.n_ao, wfn.n_mo);
        for mu in 0..wfn.n_ao {
            for i in 0..wfn.n_mo {
                c.set(mu, i, wfn.mo_coefficients[mu * stride + i]);
            }
        }
        let n_occ = wfn.mo_occupations.iter().filter(|&&o| o > 0.5).count();
        (c, n_occ)
    }

    #[test]
    fn test_dlpno_mp2_exact_limit_h2o_ch4() {
        for (name, mol) in [("H2O", h2o()), ("CH4", ch4())] {
            let basis = BasisSet::from_name("def2-SVP", &mol).unwrap();
            let scf_opts = ScfOptions {
                spherical: true,
                conv_energy: 1e-12,
                conv_density: 1e-10,
                direct: Some(true),
                ..Default::default()
            };
            let wfn = rhf(&mol, &basis, &scf_opts).unwrap();
            let (c, n_occ) = wfn_c_mat(&wfn);
            let ref_mp2 = ri_rmp2(&mol, &basis, &c, &wfn.mo_energies, n_occ, true, false).unwrap();
            let opts = DlpnoOptions {
                level: DlpnoLevel::Mp2,
                tier: PnoTier::Exact,
                localize: LocalizationMethod::PipekMezey,
                frozen_core: true,
                use_gpu: false,
                ..Default::default()
            };
            let res = run_dlpno(&mol, &basis, &c, &wfn.mo_energies, n_occ, None, &opts).unwrap();
            assert!(res.converged, "{name} DLPNO-MP2 did not converge");
            let diff = (res.e_lmp2_eh - ref_mp2.e_mp2).abs();
            assert!(
                diff < 1e-8,
                "{name} DLPNO-MP2 exact limit mismatch: {:.12} vs {:.12} (diff={:.3e})",
                res.e_lmp2_eh,
                ref_mp2.e_mp2,
                diff
            );
        }
    }

    #[test]
    fn test_dlpno_ccsd_exact_limit_h2o_ch4() {
        for (name, mol) in [("H2O", h2o()), ("CH4", ch4())] {
            let basis = BasisSet::from_name("def2-SVP", &mol).unwrap();
            let scf_opts = ScfOptions {
                spherical: true,
                conv_energy: 1e-12,
                conv_density: 1e-10,
                direct: Some(true),
                ..Default::default()
            };
            let wfn = rhf(&mol, &basis, &scf_opts).unwrap();
            let (c, n_occ) = wfn_c_mat(&wfn);
            let ref_ccsd = ri_rccsd_t(
                &mol,
                &basis,
                &c,
                &wfn.mo_energies,
                n_occ,
                None,
                &RiCcsdOptions {
                    frozen_core: true,
                    conv_energy: 1e-10,
                    conv_amp: 1e-8,
                    ..Default::default()
                },
            )
            .unwrap();
            let opts = DlpnoOptions {
                level: DlpnoLevel::Ccsd,
                tier: PnoTier::Exact,
                localize: LocalizationMethod::PipekMezey,
                frozen_core: true,
                use_gpu: false,
                conv_energy: 1e-10,
                conv_amp: 1e-8,
                ..Default::default()
            };
            let res = run_dlpno(&mol, &basis, &c, &wfn.mo_energies, n_occ, None, &opts).unwrap();
            assert!(res.converged, "{name} DLPNO-CCSD did not converge");
            let diff = (res.e_corr_eh - ref_ccsd.e_ccsd).abs();
            assert!(
                diff < 1e-7,
                "{name} DLPNO-CCSD exact limit mismatch: {:.12} vs {:.12} (diff={:.3e})",
                res.e_corr_eh,
                ref_ccsd.e_ccsd,
                diff
            );
        }
    }

    #[test]
    fn test_dlpno_t0_canonical_exact_limit_h2o() {
        let mol = h2o();
        let basis = BasisSet::from_name("def2-SVP", &mol).unwrap();
        let scf_opts = ScfOptions {
            spherical: true,
            conv_energy: 1e-12,
            conv_density: 1e-10,
            direct: Some(true),
            ..Default::default()
        };
        let wfn = rhf(&mol, &basis, &scf_opts).unwrap();
        let (c, n_occ) = wfn_c_mat(&wfn);
        let ref_cc = ri_rccsd_t(
            &mol,
            &basis,
            &c,
            &wfn.mo_energies,
            n_occ,
            None,
            &RiCcsdOptions {
                frozen_core: true,
                compute_triples: true,
                conv_energy: 1e-10,
                conv_amp: 1e-8,
                ..Default::default()
            },
        )
        .unwrap();
        let opts = DlpnoOptions {
            level: DlpnoLevel::CcsdT0,
            tier: PnoTier::Exact,
            skip_localization: true,
            frozen_core: true,
            conv_energy: 1e-10,
            conv_amp: 1e-8,
            ..Default::default()
        };
        let res = run_dlpno(&mol, &basis, &c, &wfn.mo_energies, n_occ, None, &opts).unwrap();
        assert!(res.converged);
        let ref_t = ref_cc.e_triples.unwrap();
        let diff_t = (res.e_t0_eh - ref_t).abs();
        assert!(
            diff_t < 1e-8,
            "DLPNO-(T0) canonical exact limit mismatch: {:.12} vs {:.12} (diff={:.3e})",
            res.e_t0_eh,
            ref_t,
            diff_t
        );
    }

    #[test]
    fn test_dlpno_size_consistency_50ang() {
        let scf_opts = ScfOptions {
            spherical: true,
            conv_energy: 1e-11,
            conv_density: 1e-9,
            direct: Some(true),
            ..Default::default()
        };
        let mono = h2o();
        let dim = h2o_dimer_50ang();
        let b_m = BasisSet::from_name("def2-SVP", &mono).unwrap();
        let b_d = BasisSet::from_name("def2-SVP", &dim).unwrap();
        let w_m = rhf(&mono, &b_m, &scf_opts).unwrap();
        let w_d = rhf(&dim, &b_d, &scf_opts).unwrap();
        let (cm, nm) = wfn_c_mat(&w_m);
        let (cd, nd) = wfn_c_mat(&w_d);

        for level in [DlpnoLevel::Mp2, DlpnoLevel::Ccsd, DlpnoLevel::CcsdT0] {
            let opts = DlpnoOptions {
                level,
                tier: PnoTier::Normal,
                localize: LocalizationMethod::PipekMezey,
                frozen_core: true,
                conv_energy: 1e-9,
                conv_amp: 1e-7,
                ..Default::default()
            };
            let rm = run_dlpno(&mono, &b_m, &cm, &w_m.mo_energies, nm, None, &opts).unwrap();
            let rd = run_dlpno(&dim, &b_d, &cd, &w_d.mo_energies, nd, None, &opts).unwrap();
            let em = w_m.total_energy_hartree + rm.e_corr_eh;
            let ed = w_d.total_energy_hartree + rd.e_corr_eh;
            let sc_err = (ed - 2.0 * em).abs();
            assert!(
                sc_err < 1e-6,
                "DLPNO {level:?} size-consistency error at 50 A: {sc_err:.3e} Eh (dimer={ed:.10}, 2*mono={:.10})",
                2.0 * em
            );
        }
    }

    #[test]
    fn test_dlpno_gpu_cpu_parity_h2o() {
        let mol = h2o();
        let basis = BasisSet::from_name("def2-SVP", &mol).unwrap();
        let scf_opts = ScfOptions {
            spherical: true,
            conv_energy: 1e-11,
            conv_density: 1e-9,
            direct: Some(true),
            ..Default::default()
        };
        let wfn = rhf(&mol, &basis, &scf_opts).unwrap();
        let (c, n_occ) = wfn_c_mat(&wfn);
        let base = DlpnoOptions {
            level: DlpnoLevel::CcsdT0,
            tier: PnoTier::Normal,
            localize: LocalizationMethod::PipekMezey,
            frozen_core: true,
            conv_energy: 1e-10,
            conv_amp: 1e-8,
            ..Default::default()
        };
        let cpu = run_dlpno(&mol, &basis, &c, &wfn.mo_energies, n_occ, None, &base).unwrap();
        let mut gpu_opts = base;
        gpu_opts.use_gpu = true;
        let gpu = run_dlpno(&mol, &basis, &c, &wfn.mo_energies, n_occ, None, &gpu_opts).unwrap();
        assert!(cpu.converged && gpu.converged);
        let diff = (gpu.e_corr_eh - cpu.e_corr_eh).abs();
        assert!(
            diff < 1e-8,
            "DLPNO GPU vs CPU mismatch: {:.12} vs {:.12} (diff={:.3e})",
            gpu.e_corr_eh,
            cpu.e_corr_eh,
            diff
        );
        if calchem_cuda::is_cuda_available() {
            assert!(gpu.gpu_kernel_invocations > 0, "expected GPU kernel invocations > 0");
            assert_eq!(gpu.gpu_fallback_invocations, 0, "expected zero GPU fallbacks");
        }
    }
}
