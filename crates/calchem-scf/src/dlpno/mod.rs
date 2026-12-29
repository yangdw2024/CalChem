//! Domain-Based Local Pair Natural Orbital (`DLPNO`) linear-scaling electron correlation engine.
//!
//! Implements the closed-shell Neese–Riplinger–Pinski DLPNO framework
//! (*J. Chem. Phys.* **2013**, *138*, 034106; *139*, 134101; *2015*, *143*, 034108):
//! - Occupied valence orbital localization via Foster–Boys (default, matching ORCA 6.1 `AHFB`)
//!   or Löwdin Pipek–Mezey
//! - Projected Atomic Orbitals (`PAOs`), Differential Overlap Integral (`DOI`) domains
//!   $\mathcal{D}(i)$ / $\mathcal{D}(ij)$, and local auxiliary fitting domains $\mathcal{F}(ij)$
//! - Semi-canonical MP2 pair screening into Strong, Weak, and Dropped pairs
//! - Pair Natural Orbital (`PNO`) compression with exact $\Delta E_{\text{PNO}}$ truncation correction
//! - Iterative local `DLPNO-MP2` with non-diagonal LMO Fock coupling and DIIS
//! - Closed-shell $T_1$-dressed `DLPNO-CCSD` in the Strong-pair PNO space
//! - Semi-canonical perturbative triples `DLPNO-CCSD(T0)` in Triple Natural Orbital (`TNO`) space
//!
//! Memory & performance discipline:
//! - Strictly avoids global $O(N^4)$ or full-virtual $O(N_{\text{occ}}^2 N_{\text{vir}}^2)$ tensors
//! - All pair overlaps $S^{pq}$ and triple $F_{\text{TNO}}$ / $S^{\text{TNO}, q}$ run in PAO/PNO space
//!   (zero full-virtual `v`-dimension work inside the triple loop!)
//! - Connected-component global auxiliary domains guarantee exact size consistency at separation
//! - GPU acceleration uses persistent VRAM workspaces and batched `cuBLAS` strided contractions
//!   respecting `CALCHEM_MAX_GPU_MEM_MB` with graceful CPU fallback (never routing tiny matrices to GPU)

mod ccsd;
mod domains;
mod lmp2;
mod triples;

#[cfg(test)]
mod tests;

use crate::localize::{localize_occupied_orbitals, LocalizationMethod};
use crate::mp2::{active_shell_pairs, default_frozen_core_orbitals};
use calchem_basis::BasisSet;
use calchem_int::compute_overlap;
use calchem_int::density_fitting::{
    compute_2center_coulomb_metric, project_aux_metric_to_spherical, AuxiliaryBasisSet, DfJkEngine,
};
use calchem_model::{CalcError, Molecule};
use calchem_tensor::{gemm_tn_into, Matrix2D};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

use domains::{
    build_aux_sph_layout, compute_doi_matrix, compute_raw_occ_ao_direct, dlpno_gemm_nn,
    dlpno_gemm_tn, metric_sqrt_rect,
};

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
                tcut_mkn: 1.0e-2,
                tcut_do_strong: 4.0e-2,
                tcut_do_weak: 8.0e-2,
                tcut_mkn_strong: 2.0e-2,
                tcut_mkn_weak: 1.0e-1,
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
                tcut_mkn: 1.0e-2,
                tcut_do_strong: 2.0e-2,
                tcut_do_weak: 4.0e-2,
                tcut_mkn_strong: 1.0e-2,
                tcut_mkn_weak: 1.0e-1,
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
                tcut_mkn: 1.0e-3,
                tcut_do_strong: 1.0e-2,
                tcut_do_weak: 2.0e-2,
                tcut_mkn_strong: 1.0e-2,
                tcut_mkn_weak: 1.0e-1,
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
                tcut_do_strong: 0.0,
                tcut_do_weak: 0.0,
                tcut_mkn_strong: 0.0,
                tcut_mkn_weak: 0.0,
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
    pub tcut_do_strong: f64,
    pub tcut_do_weak: f64,
    pub tcut_mkn_strong: f64,
    pub tcut_mkn_weak: f64,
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
            localize: LocalizationMethod::FosterBoys,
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
    let t_total = Instant::now();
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
    let t_loc = Instant::now();
    let (
        c_lmo_mat,
        f_lmo_mat,
        lowdin_pop,
        lmo_unitarity_err,
        lmo_avg_atoms,
        lmo_avg_spread,
        lmo_sweeps,
    ) = if opts.skip_localization {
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
    let dt_loc = t_loc.elapsed().as_secs_f64();

    // 2. Normalized PAOs and DOI domains
    let t_pao = Instant::now();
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

    // Exact S_pao = M^T M and F_pao = M^T diag(eps_vir) M (used everywhere in place of global v!)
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

    let mut dom_i_atoms: Vec<Vec<usize>> = Vec::with_capacity(o);
    let mut dom_i_pao_opt: Option<Vec<Vec<usize>>> = None;
    let mut dom_i_pao_ts_opt: Option<Vec<Vec<usize>>> = None;
    let mut dom_i_pao_tw_opt: Option<Vec<Vec<usize>>> = None;
    let mut fit_i_atoms: Vec<Vec<usize>> = Vec::with_capacity(o);
    let mut fit_i_atoms_ts: Vec<Vec<usize>> = Vec::with_capacity(o);
    let mut fit_i_atoms_tw: Vec<Vec<usize>> = Vec::with_capacity(o);
    if opts.tier == PnoTier::Exact {
        let all_atoms: Vec<usize> = (0..n_atoms).collect();
        for _ in 0..o {
            dom_i_atoms.push(all_atoms.clone());
            fit_i_atoms.push(all_atoms.clone());
            fit_i_atoms_ts.push(all_atoms.clone());
            fit_i_atoms_tw.push(all_atoms.clone());
        }
    } else {
        let doi = compute_doi_matrix(mol, primary, c_lmo, o, &c_pao, n_pao);
        let mut pao_lists = Vec::with_capacity(o);
        let mut pao_ts_lists = Vec::with_capacity(o);
        let mut pao_tw_lists = Vec::with_capacity(o);
        for i in 0..o {
            let doi_row = &doi[i * n_pao..(i + 1) * n_pao];
            let mut d_atoms = Vec::new();
            let mut d_paos = Vec::new();
            let mut d_paos_ts = Vec::new();
            let mut d_paos_tw = Vec::new();
            let mut f_atoms = Vec::new();
            let mut f_atoms_ts = Vec::new();
            let mut f_atoms_tw = Vec::new();
            let mut best_atom = 0usize;
            let mut best_pop = -1.0f64;
            for a in 0..n_atoms {
                let pop = lowdin_pop[i][a];
                if pop > best_pop {
                    best_pop = pop;
                    best_atom = a;
                }
                let in_atom_pop = pop >= 0.01;
                let in_ts_pop = pop >= thr.tcut_mkn_strong;
                let in_tw_pop = pop >= thr.tcut_mkn_weak;
                let mut any_pao_in_d = false;
                for &p in &atom_paos[a] {
                    if in_atom_pop || doi_row[p] >= thr.tcut_do {
                        d_paos.push(p);
                        any_pao_in_d = true;
                    }
                    if in_ts_pop || doi_row[p] >= thr.tcut_do_strong {
                        d_paos_ts.push(p);
                    }
                    if in_tw_pop || doi_row[p] >= thr.tcut_do_weak {
                        d_paos_tw.push(p);
                    }
                }
                if any_pao_in_d {
                    d_atoms.push(a);
                }
                if pop >= thr.tcut_mkn {
                    f_atoms.push(a);
                }
                if pop >= thr.tcut_mkn_strong {
                    f_atoms_ts.push(a);
                }
                if pop >= thr.tcut_mkn_weak {
                    f_atoms_tw.push(a);
                }
            }
            if d_atoms.is_empty() {
                d_atoms.push(best_atom);
                d_paos.extend_from_slice(&atom_paos[best_atom]);
            }
            if d_paos_ts.is_empty() {
                d_paos_ts.extend_from_slice(&atom_paos[best_atom]);
            }
            if d_paos_tw.is_empty() {
                d_paos_tw.extend_from_slice(&atom_paos[best_atom]);
            }
            if f_atoms.is_empty() {
                f_atoms.push(best_atom);
            }
            if f_atoms_ts.is_empty() {
                f_atoms_ts.push(best_atom);
            }
            if f_atoms_tw.is_empty() {
                f_atoms_tw.push(best_atom);
            }
            d_paos.sort_unstable();
            d_paos.dedup();
            d_paos_ts.sort_unstable();
            d_paos_ts.dedup();
            d_paos_tw.sort_unstable();
            d_paos_tw.dedup();
            dom_i_atoms.push(d_atoms);
            pao_lists.push(d_paos);
            pao_ts_lists.push(d_paos_ts);
            pao_tw_lists.push(d_paos_tw);
            fit_i_atoms.push(f_atoms);
            fit_i_atoms_ts.push(f_atoms_ts);
            fit_i_atoms_tw.push(f_atoms_tw);
        }
        dom_i_pao_opt = Some(pao_lists);
        dom_i_pao_ts_opt = Some(pao_ts_lists);
        dom_i_pao_tw_opt = Some(pao_tw_lists);
    }
    let dt_pao = t_pao.elapsed().as_secs_f64();

    // 3. Auxiliary (/C) basis & raw spherical 3-center occupied integrals
    let t_3c = Instant::now();
    let owned_aux;
    let (aux, can_reuse_df): (&AuxiliaryBasisSet, Option<&DfJkEngine>) =
        match (custom_aux, opts.shared_df_jk.as_deref()) {
            (Some(a), _) => (a, None),
            (None, Some(df))
                if df.metric_truncated_modes == 0
                    && df.aux_basis.name.to_ascii_lowercase().contains("rifit") =>
            {
                (&df.aux_basis, Some(df))
            }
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

    let dom_i_pao: Vec<Vec<usize>> = match dom_i_pao_opt {
        Some(lists) => lists,
        None => dom_i_atoms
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
            .collect(),
    };
    let dom_i_pao_t_strong: Vec<Vec<usize>> = dom_i_pao_ts_opt.unwrap_or_else(|| dom_i_pao.clone());
    let dom_i_pao_t_weak: Vec<Vec<usize>> = dom_i_pao_tw_opt.unwrap_or_else(|| dom_i_pao.clone());
    let atoms_to_sph = |lists: &[Vec<usize>]| -> Vec<Vec<usize>> {
        lists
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
            .collect()
    };
    let fit_i_sph: Vec<Vec<usize>> = atoms_to_sph(&fit_i_atoms);
    let fit_i_sph_t_strong: Vec<Vec<usize>> = atoms_to_sph(&fit_i_atoms_ts);
    let fit_i_sph_t_weak: Vec<Vec<usize>> = atoms_to_sph(&fit_i_atoms_tw);

    let o_n = o * n_ao;
    let raw_occ_ao: Vec<f64> = if let Some(df) = can_reuse_df {
        let (v_half, n_eff) = metric_sqrt_rect(&v_sph, 1e-12)?;
        if n_eff == df.b_packed_dims().0 {
            let mut out = vec![0.0f64; n_aux_sph * o_n];
            let p_blk_max = ((128usize << 20) / (n_ao * n_ao * 8).max(1)).clamp(1, 64);
            let mut chunk_ao = vec![0.0f64; p_blk_max * n_ao * n_ao];
            let mut tmp_io = vec![0.0f64; o * n_ao];
            let mut p0 = 0usize;
            while p0 < n_aux_sph {
                let p_len = p_blk_max.min(n_aux_sph - p0);
                let vh = &v_half[p0 * n_eff..(p0 + p_len) * n_eff];
                df.recover_raw_p_chunk_ao(vh, p_len, &mut chunk_ao, &gpu_k, &gpu_fb)?;
                for pl in 0..p_len {
                    let rp = &chunk_ao[pl * n_ao * n_ao..(pl + 1) * n_ao * n_ao];
                    gemm_tn_into(o, n_ao, n_ao, c_lmo, rp, &mut tmp_io);
                    out[(p0 + pl) * o_n..(p0 + pl + 1) * o_n].copy_from_slice(&tmp_io);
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
    let dt_3c = t_3c.elapsed().as_secs_f64();

    if opts.heartbeat {
        eprintln!(
            "[dlpno] localized {} LMOs ({:?}, unitarity={:.2e}, avg_atoms={:.2}, sweeps={}), n_pao={}, n_aux_sph={}, ram={:.0} MiB",
            o, opts.localize, lmo_unitarity_err, lmo_avg_atoms, lmo_sweeps, n_pao, n_aux_sph, current_peak_ram_mib()
        );
    }

    // 4. Pair domains, PNO compression, PAO-space S^{pq}, and iterative DLPNO-MP2
    let t_lmp2 = Instant::now();
    if opts.heartbeat {
        let avg_dom = dom_i_pao.iter().map(|d| d.len()).sum::<usize>() as f64 / o as f64;
        let avg_fit = fit_i_sph.iter().map(|f| f.len()).sum::<usize>() as f64 / o as f64;
        eprintln!(
            "[dlpno] LMO domains: avg_dom_i={:.1}/{}, avg_fit_i={:.1}/{}",
            avg_dom, n_pao, avg_fit, n_aux_sph
        );
    }
    let lmp2_out = lmp2::run_lmp2(
        o,
        v,
        n_ao,
        n_pao,
        n_aux_sph,
        &s_ao.data,
        &s_pao,
        &f_pao,
        &c_pao,
        &m_vir_pao,
        f_lmo,
        &dom_i_pao,
        &fit_i_sph,
        &raw_occ_pao,
        &v_sph,
        &thr,
        opts,
    )?;
    drop(m_vir_pao);
    let dt_lmp2 = t_lmp2.elapsed().as_secs_f64();

    let n_pairs_total = lmp2_out.n_pairs_total;
    let n_pairs_strong = lmp2_out.strong_indices.len();
    let n_pairs_weak = lmp2_out.weak_indices.len();
    let avg_pnos_per_pair = lmp2_out.avg_pnos_per_pair;
    let max_pnos = lmp2_out.max_pnos;
    let pno_compression_ratio = lmp2_out.pno_compression_ratio;
    let pno_fraction_retained = lmp2_out.pno_fraction_retained;
    let e_lmp2_eh = lmp2_out.e_lmp2_eh;
    let e_weak_mp2_eh = lmp2_out.e_weak_mp2_eh;
    let dp_strong = lmp2_out.dp_strong;
    let lmp2_iters = lmp2_out.lmp2_iters;
    let lmp2_converged = lmp2_out.lmp2_converged;

    if opts.heartbeat {
        eprintln!(
            "[dlpno-mp2] conv={} iters={} E_LMP2={:.10} (strong={:.8}, weak={:.8}, dPNO={:.8}) pairs={}/{} avg_pno={:.1} ram={:.0} MiB",
            lmp2_converged,
            lmp2_iters,
            e_lmp2_eh,
            lmp2_out.e_lmp2_strong,
            lmp2_out.e_lmp2_weak,
            dp_strong + lmp2_out.dp_weak,
            n_pairs_strong,
            n_pairs_weak,
            avg_pnos_per_pair,
            current_peak_ram_mib()
        );
    }

    if opts.level == DlpnoLevel::Mp2 {
        if opts.heartbeat {
            eprintln!(
                "[dlpno-profile] loc={:.2}s pao_doi={:.2}s 3c_aux={:.2}s domains_lmp2={:.2}s total={:.2}s",
                dt_loc, dt_pao, dt_3c, dt_lmp2, t_total.elapsed().as_secs_f64()
            );
        }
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

    // 5. Connected-component aux setup, b_ab_pno transform, and T1-dressed DLPNO-CCSD
    let mut pairs = lmp2_out.pairs;
    let pair_map = lmp2_out.pair_map;
    let strong_indices = lmp2_out.strong_indices;
    let adj_pairs = lmp2_out.adj_pairs;
    let strong_adj = lmp2_out.strong_adj;
    let s_cache = lmp2_out.s_cache;
    let u_all = lmp2_out.u_all;
    let pno_offs = lmp2_out.pno_offs;
    let total_pno = lmp2_out.total_pno;
    let global_v_inv_sqrt = lmp2_out.global_v_inv_sqrt;

    let ccsd_out = ccsd::run_ccsd(
        primary,
        aux,
        can_reuse_df,
        o,
        v,
        n_atoms,
        n_ao,
        n_pao,
        n_aux_sph,
        &shell_sph_off,
        &active_pairs,
        &aux_atom_sph,
        &fit_i_atoms,
        &c_pao,
        f_lmo,
        &s_pao,
        &raw_occ_ao,
        &raw_occ_pao,
        &raw_occ_occ,
        &v_sph,
        &mut pairs,
        &pair_map,
        &strong_indices,
        &strong_adj,
        &s_cache,
        &u_all,
        &pno_offs,
        total_pno,
        lmp2_out.t2_mp2,
        lmp2_out.e_lmp2_strong,
        opts,
        &gpu_k,
        &gpu_fb,
    )?;

    // Free CCSD-only tensors before entering (T0) to reduce peak RAM by ~400-900 MiB!
    drop(u_all);
    drop(raw_occ_pao);
    for p in &mut pairs {
        p.b_ab_pno = Vec::new();
        p.b_comp_i_pno = Vec::new();
        p.b_comp_j_pno = Vec::new();
        p.v_loc_metric = None;
    }

    // 6. Semi-canonical perturbative triples DLPNO-CCSD(T0)
    let (e_t0_eh, n_triples, dt_t0_prep, dt_t0_eval) = if opts.level == DlpnoLevel::CcsdT0 {
        let diag_idx: Vec<usize> = (0..o).map(|i| pair_map[&(i, i)]).collect();
        triples::run_triples(
            primary,
            aux,
            o,
            n_ao,
            n_pao,
            n_aux_sph,
            &shell_sph_off,
            &active_pairs,
            &s_ao.data,
            &s_pao,
            &f_pao,
            &c_pao,
            f_lmo,
            &dom_i_pao_t_strong,
            &dom_i_pao_t_weak,
            &fit_i_sph_t_strong,
            &fit_i_sph_t_weak,
            &raw_occ_ao,
            &raw_occ_occ,
            ccsd_out.raw_pao_pao.as_deref(),
            &v_sph,
            global_v_inv_sqrt.as_ref(),
            &pairs,
            &pair_map,
            &diag_idx,
            &adj_pairs,
            &s_cache,
            &ccsd_out.t1,
            &ccsd_out.t2,
            &thr,
            opts,
            &gpu_k,
            &gpu_fb,
        )?
    } else {
        (0.0, 0, 0.0, 0.0)
    };

    drop(s_cache);
    drop(ccsd_out.raw_pao_pao);

    let total_sec = t_total.elapsed().as_secs_f64();
    if opts.heartbeat {
        eprintln!(
            "[dlpno-profile] loc={:.2}s pao_doi={:.2}s 3c_aux={:.2}s domains_lmp2={:.2}s ccsd_prep={:.2}s ccsd_iters={:.2}s t0_prep={:.2}s t0_eval={:.2}s total={:.2}s peak_ram={:.0} MiB",
            dt_loc,
            dt_pao,
            dt_3c,
            dt_lmp2,
            ccsd_out.dt_prep,
            ccsd_out.dt_iters,
            dt_t0_prep,
            dt_t0_eval,
            total_sec,
            current_peak_ram_mib()
        );
    }

    let e_corr_eh = ccsd_out.e_strong_ccsd_eh + e_weak_mp2_eh + dp_strong + e_t0_eh;
    Ok(DlpnoResult {
        converged: lmp2_converged && ccsd_out.converged,
        iterations: ccsd_out.iterations,
        lmp2_iterations: lmp2_iters,
        e_lmp2_eh,
        e_strong_ccsd_eh: ccsd_out.e_strong_ccsd_eh,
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
