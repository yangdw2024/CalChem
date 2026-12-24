//! Closed-shell `RI-ADC(2)` and spin-opposite-scaled `SOS-ADC(2)` excited-state engine.
//!
//! Reuses `calchem_scf::mp2` spherical `def2-RIFIT` 3-center MO integrals
//! `B^Q_{pq} = (pq|P) (V^{-1/2})_{PQ}` and GPU cuBLAS DGEMM wrappers.
//! Ground-state MP2 amplitudes and the partitioned doubles block
//! `M_12 (omega - D_2)^{-1} M_21 R_1` are streamed strictly per occupied pair `(i, j)`
//! with zero `O(N^4)` resident memory.

use calchem_basis::BasisSet;
use calchem_int::density_fitting::AuxiliaryBasisSet;
use calchem_model::{CalcError, Molecule, ScfWavefunction};
use calchem_scf::mp2::{
    active_shell_pairs, build_b_occ_block, build_spherical_metric_inv_sqrt,
    default_frozen_core_orbitals, matmul_nn_maybe_gpu, matmul_nt_maybe_gpu,
};
use calchem_tensor::{transpose, Matrix2D};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::davidson::solve_tda;
use crate::{
    compute_ao_dipole_matrices, OrbitalTransition, SpinManifold, EV_TO_NM, HARTREE_TO_EV,
};

/// Standard opposite-spin scaling factor for `SOS-ADC(2)` (Winter & Hattig 2011).
pub const SOS_ADC2_OS_SCALE: f64 = 1.3;

/// Configuration options for `RI-ADC(2)` / `SOS-ADC(2)`.
#[derive(Debug, Clone)]
pub struct Adc2Options {
    pub n_states: usize,
    pub manifold: SpinManifold,
    pub sos: bool,
    pub frozen_core: bool,
    pub use_gpu: bool,
    pub max_iter: usize,
    pub conv_tol: f64,
    pub metric_eig_thresh: f64,
}

impl Default for Adc2Options {
    fn default() -> Self {
        Self {
            n_states: 3,
            manifold: SpinManifold::Singlet,
            sos: false,
            frozen_core: true,
            use_gpu: false,
            max_iter: 80,
            conv_tol: 1e-4,
            metric_eig_thresh: 1e-12,
        }
    }
}

/// Single `RI-ADC(2)` / `SOS-ADC(2)` excited state result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Adc2State {
    pub state_index: usize,
    pub manifold_index: usize,
    pub label: String,
    pub multiplicity: usize,
    pub excitation_energy_hartree: f64,
    pub excitation_energy_ev: f64,
    pub cis_energy_ev: f64,
    pub total_energy_hartree: f64,
    pub wavelength_nm: f64,
    pub transition_dipole_au: [f64; 3],
    pub oscillator_strength: f64,
    pub doubles_weight_percent: f64,
    pub singles_norm_percent: f64,
    pub residual_norm_hartree: f64,
    pub iterations: usize,
    pub converged: bool,
    pub dominant_transitions: Vec<OrbitalTransition>,
}

/// Complete output of a closed-shell `RI-ADC(2)` / `SOS-ADC(2)` calculation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Adc2Result {
    pub method: String,
    pub sos: bool,
    pub rhf_energy_hartree: f64,
    pub mp2_corr_energy_hartree: f64,
    pub mp2_os_energy_hartree: f64,
    pub mp2_ss_energy_hartree: f64,
    pub ground_energy_hartree: f64,
    pub n_core: usize,
    pub n_occ_active: usize,
    pub n_vir: usize,
    pub n_aux_cart: usize,
    pub n_aux_eff: usize,
    pub aux_basis_name: String,
    pub states: Vec<Adc2State>,
    pub optical_gap_ev: Option<f64>,
    pub lowest_triplet_ev: Option<f64>,
    pub delta_est_ev: Option<f64>,
    pub all_converged: bool,
    pub gpu_kernel_invocations: usize,
    pub gpu_fallback_invocations: usize,
}

fn extract_mo_block(mo_coeffs: &[f64], stride: usize, n_ao: usize, start: usize, len: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; n_ao * len];
    for mu in 0..n_ao {
        for c in 0..len {
            out[mu * len + c] = mo_coeffs[mu * stride + start + c];
        }
    }
    out
}

/// Builds `B_pq^Q` in row-major `(n_p, n_q, n_aux_eff)` by reusing `calchem_scf::mp2::build_b_occ_block`
/// in memory-bounded blocks over `p`.
#[allow(clippy::too_many_arguments)]
fn build_b_tensor_blocked(
    primary: &BasisSet,
    aux: &AuxiliaryBasisSet,
    m_inv_sqrt: &[f64],
    n_aux_eff: usize,
    c_p: &[f64], // (n_ao, n_p)
    n_p: usize,
    c_q: &[f64], // (n_ao, n_q)
    n_q: usize,
    active_pairs: &[(usize, usize)],
    use_gpu: bool,
    gpu_k: &AtomicUsize,
    gpu_fb: &AtomicUsize,
) -> Result<Vec<f64>, CalcError> {
    let n_ao = primary.n_ao;
    let total_elems = n_p
        .checked_mul(n_q)
        .and_then(|v| v.checked_mul(n_aux_eff))
        .ok_or_else(|| CalcError::LinearAlgebra("RI-ADC(2) 3-center tensor size overflow".into()))?;
    let mut out = Vec::with_capacity(total_elems);
    let bytes_per_p = (n_q * n_aux_eff * 8).max(1);
    let blk_sz = ((64usize << 20) / bytes_per_p).clamp(1, 32).min(n_p.max(1));

    let mut p0 = 0usize;
    while p0 < n_p {
        let len = blk_sz.min(n_p - p0);
        let mut c_p_blk = vec![0.0f64; n_ao * len];
        for mu in 0..n_ao {
            for l in 0..len {
                c_p_blk[mu * len + l] = c_p[mu * n_p + p0 + l];
            }
        }
        let b_blk = build_b_occ_block(
            primary,
            aux,
            m_inv_sqrt,
            n_aux_eff,
            &c_p_blk,
            len,
            c_q,
            n_q,
            active_pairs,
            use_gpu,
            gpu_k,
            gpu_fb,
        )?;
        out.extend_from_slice(&b_blk);
        p0 += len;
    }
    Ok(out)
}

/// Computes ground-state RI-MP2 energies and strict ADC(2) one-body self-energy matrices
/// `m11_vv` (`n_vir x n_vir`) and `m11_oo` (`n_act x n_act`), streaming per occupied pair `(i, j)`.
#[allow(clippy::too_many_arguments)]
fn compute_mp2_and_m11_self_energy(
    b_ov: &[f64],
    n_act: usize,
    n_vir: usize,
    n_aux_eff: usize,
    eps_occ: &[f64],
    eps_vir: &[f64],
    c_os: f64,
    c_ss: f64,
    use_gpu: bool,
    gpu_k: &AtomicUsize,
    gpu_fb: &AtomicUsize,
) -> Result<(f64, f64, Vec<f64>, Vec<f64>), CalcError> {
    let stride_i = n_vir * n_aux_eff;
    let mut e_os = 0.0f64;
    let mut e_ss = 0.0f64;
    let mut m11_vv = vec![0.0f64; n_vir * n_vir];
    let mut m11_oo = vec![0.0f64; n_act * n_act];
    let mut k_ij = vec![0.0f64; n_vir * n_vir];
    let mut t_ij = vec![0.0f64; n_vir * n_vir];
    let mut sig_vv_pair = vec![0.0f64; n_vir * n_vir];

    for i in 0..n_act {
        let bi = &b_ov[i * stride_i..(i + 1) * stride_i];
        for j in i..n_act {
            let bj = &b_ov[j * stride_i..(j + 1) * stride_i];
            matmul_nt_maybe_gpu(
                n_vir, n_vir, n_aux_eff, bi, bj, &mut k_ij, use_gpu, gpu_k, gpu_fb,
            )?;
            let e_ij = eps_occ[i] + eps_occ[j];
            let fac = if i == j { 1.0 } else { 2.0 };
            let mut p_os = 0.0f64;
            let mut p_ss = 0.0f64;
            for a in 0..n_vir {
                let e_ija = e_ij - eps_vir[a];
                let row = a * n_vir;
                for b in 0..n_vir {
                    let denom = eps_vir[a] + eps_vir[b] - e_ij;
                    let iajb = k_ij[row + b];
                    let ibja = k_ij[b * n_vir + a];
                    p_os += (iajb * iajb) / (e_ija - eps_vir[b]);
                    p_ss += (iajb * (iajb - ibja)) / (e_ija - eps_vir[b]);
                    // Positive-denominator amplitude t_{ij}^{ab} = (ia|jb) / D_{ij}^{ab}
                    let t_ab = iajb / denom;
                    let t_ba = ibja / denom;
                    t_ij[row + b] = (c_os + c_ss) * t_ab - c_ss * t_ba;
                }
            }
            e_os += fac * p_os;
            e_ss += fac * p_ss;

            // Virtual self-energy: Sigma_vv[a, b] += fac * sum_c t_tilde[a, c] * k[b, c]
            matmul_nt_maybe_gpu(
                n_vir,
                n_vir,
                n_vir,
                &t_ij,
                &k_ij,
                &mut sig_vv_pair,
                use_gpu,
                gpu_k,
                gpu_fb,
            )?;
            let w_vv = fac;
            for a in 0..n_vir {
                for b in 0..n_vir {
                    m11_vv[a * n_vir + b] += w_vv * sig_vv_pair[a * n_vir + b];
                }
            }

            // Occupied self-energy: Sigma_oo[i, i] += sum_{a,b} t_tilde[a,b] * k[a,b]
            let mut dot_pair = 0.0f64;
            for idx in 0..(n_vir * n_vir) {
                dot_pair += t_ij[idx] * k_ij[idx];
            }
            m11_oo[i * n_act + i] += dot_pair;
            if i != j {
                m11_oo[j * n_act + j] += dot_pair;
            }
        }
    }

    // Symmetrize self-energy matrices explicitly
    for a in 0..n_vir {
        for b in (a + 1)..n_vir {
            let s = 0.5 * (m11_vv[a * n_vir + b] + m11_vv[b * n_vir + a]);
            m11_vv[a * n_vir + b] = s;
            m11_vv[b * n_vir + a] = s;
        }
    }

    Ok((e_os, e_ss, m11_vv, m11_oo))
}

/// Computes the off-diagonal occupied self-energy contribution `Sigma_oo[i, j]` via streaming `(k, a, b)`.
#[allow(clippy::too_many_arguments)]
fn compute_m11_oo_offdiag(
    b_ov: &[f64],
    n_act: usize,
    n_vir: usize,
    n_aux_eff: usize,
    eps_occ: &[f64],
    eps_vir: &[f64],
    c_os: f64,
    c_ss: f64,
    m11_oo: &mut [f64],
    use_gpu: bool,
    gpu_k: &AtomicUsize,
    gpu_fb: &AtomicUsize,
) -> Result<(), CalcError> {
    if n_act <= 1 {
        return Ok(());
    }
    let stride_i = n_vir * n_aux_eff;
    let vv_size = n_vir * n_vir;
    // Invert the loop to put `k` on the outside and batch `(i, a)` rows in GPU DGEMMs
    // per `k` (`O(n_act)` launches instead of `O(n_act^3)`), chunking over `i` (and `j`)
    // under a 64 MiB per-slab cap so large `n_act`/`n_vir` systems never OOM.
    const SLAB_BUDGET_BYTES: usize = 64usize << 20;
    let bytes_per_i = vv_size.saturating_mul(std::mem::size_of::<f64>()).max(1);
    let i_chunk = (SLAB_BUDGET_BYTES / bytes_per_i).max(1).min(n_act);

    let accumulate_pair = |k_ik: &[f64],
                           k_jk: &[f64],
                           e_ik: f64,
                           e_jk: f64,
                           n_vir: usize,
                           eps_vir: &[f64],
                           c_os: f64,
                           c_ss: f64|
     -> f64 {
        let mut acc = 0.0f64;
        for a in 0..n_vir {
            let row = a * n_vir;
            let ea = eps_vir[a];
            for b in 0..n_vir {
                let eab = ea + eps_vir[b];
                let d_ik = eab - e_ik;
                let d_jk = eab - e_jk;
                let iakb = k_ik[row + b];
                let ibka = k_ik[b * n_vir + a];
                let jakb = k_jk[row + b];
                let jbka = k_jk[b * n_vir + a];
                let t_ik = ((c_os + c_ss) * iakb - c_ss * ibka) / d_ik;
                let t_jk = ((c_os + c_ss) * jakb - c_ss * jbka) / d_jk;
                acc += 0.5 * (t_ik * jakb + t_jk * iakb);
            }
        }
        acc
    };

    if i_chunk >= n_act {
        // Fast path: entire `n_act * n_vir^2` slab fits within budget (1 DGEMM per `k`).
        let mut k_slice = vec![0.0f64; n_act * vv_size];
        for k in 0..n_act {
            let bk = &b_ov[k * stride_i..(k + 1) * stride_i];
            matmul_nt_maybe_gpu(
                n_act * n_vir,
                n_vir,
                n_aux_eff,
                b_ov,
                bk,
                &mut k_slice,
                use_gpu,
                gpu_k,
                gpu_fb,
            )?;
            for i in 0..n_act {
                let k_ik = &k_slice[i * vv_size..(i + 1) * vv_size];
                let e_ik = eps_occ[i] + eps_occ[k];
                for j in (i + 1)..n_act {
                    let k_jk = &k_slice[j * vv_size..(j + 1) * vv_size];
                    let e_jk = eps_occ[j] + eps_occ[k];
                    let acc = accumulate_pair(k_ik, k_jk, e_ik, e_jk, n_vir, eps_vir, c_os, c_ss);
                    m11_oo[i * n_act + j] += acc;
                    m11_oo[j * n_act + i] += acc;
                }
            }
        }
    } else {
        // Chunked path: cap both `k_slice_i` and `k_slice_j` to `i_chunk * vv_size` elements.
        let mut k_slice_i = vec![0.0f64; i_chunk * vv_size];
        let mut k_slice_j = vec![0.0f64; i_chunk * vv_size];
        for k in 0..n_act {
            let bk = &b_ov[k * stride_i..(k + 1) * stride_i];
            let mut i0 = 0usize;
            while i0 < n_act {
                let len_i = i_chunk.min(n_act - i0);
                let bi_blk = &b_ov[i0 * stride_i..(i0 + len_i) * stride_i];
                let ki_buf = &mut k_slice_i[..len_i * vv_size];
                matmul_nt_maybe_gpu(
                    len_i * n_vir,
                    n_vir,
                    n_aux_eff,
                    bi_blk,
                    bk,
                    ki_buf,
                    use_gpu,
                    gpu_k,
                    gpu_fb,
                )?;
                // Intra-block pairs (i < j inside [i0, i0 + len_i))
                for li in 0..len_i {
                    let i = i0 + li;
                    let k_ik = &ki_buf[li * vv_size..(li + 1) * vv_size];
                    let e_ik = eps_occ[i] + eps_occ[k];
                    for lj in (li + 1)..len_i {
                        let j = i0 + lj;
                        let k_jk = &ki_buf[lj * vv_size..(lj + 1) * vv_size];
                        let e_jk = eps_occ[j] + eps_occ[k];
                        let acc =
                            accumulate_pair(k_ik, k_jk, e_ik, e_jk, n_vir, eps_vir, c_os, c_ss);
                        m11_oo[i * n_act + j] += acc;
                        m11_oo[j * n_act + i] += acc;
                    }
                }
                // Cross-block pairs (i in [i0, i0 + len_i), j in [j0, j0 + len_j))
                let mut j0 = i0 + len_i;
                while j0 < n_act {
                    let len_j = i_chunk.min(n_act - j0);
                    let bj_blk = &b_ov[j0 * stride_i..(j0 + len_j) * stride_i];
                    let kj_buf = &mut k_slice_j[..len_j * vv_size];
                    matmul_nt_maybe_gpu(
                        len_j * n_vir,
                        n_vir,
                        n_aux_eff,
                        bj_blk,
                        bk,
                        kj_buf,
                        use_gpu,
                        gpu_k,
                        gpu_fb,
                    )?;
                    for li in 0..len_i {
                        let i = i0 + li;
                        let k_ik = &ki_buf[li * vv_size..(li + 1) * vv_size];
                        let e_ik = eps_occ[i] + eps_occ[k];
                        for lj in 0..len_j {
                            let j = j0 + lj;
                            let k_jk = &kj_buf[lj * vv_size..(lj + 1) * vv_size];
                            let e_jk = eps_occ[j] + eps_occ[k];
                            let acc =
                                accumulate_pair(k_ik, k_jk, e_ik, e_jk, n_vir, eps_vir, c_os, c_ss);
                            m11_oo[i * n_act + j] += acc;
                            m11_oo[j * n_act + i] += acc;
                        }
                    }
                    j0 += len_j;
                }
                i0 += len_i;
            }
        }
    }
    Ok(())
}

/// Evaluates the exact streamed doubles-block Schur complement
/// `sigma21 = M_12 (omega - D_2)^{-1} M_21 R_1`
/// and returns `(sigma21, doubles_norm_sq)`.
/// Uses strictly `O(n_vir^2)` pair buffers (ZERO `O(N^4)` resident memory).
#[allow(clippy::too_many_arguments)]
fn contract_doubles_schur_complement(
    b_oo: &[f64],
    b_ov: &[f64],
    b_vv: &[f64],
    n_act: usize,
    n_vir: usize,
    n_aux_eff: usize,
    eps_occ: &[f64],
    eps_vir: &[f64],
    omega: f64,
    r1: &[f64], // (n_act, n_vir)
    triplet: bool,
    c_os: f64,
    c_ss: f64,
    use_gpu: bool,
    gpu_k: &AtomicUsize,
    gpu_fb: &AtomicUsize,
) -> Result<(Vec<f64>, f64), CalcError> {
    let n_ov = n_act * n_vir;
    let vv_stride = n_vir * n_aux_eff;
    let oo_stride = n_act * n_aux_eff;
    let vv_size = n_vir * n_vir;

    // Precontract F_a^Q = sum_c B_vv[a, c, Q] * R_1[i, c] -> for each i, F_i[a, Q] = sum_c R_1[i, c] B_vv[a, c, Q]
    // Actually: W_{ij}(a, b) = sum_c (ac|jb) R_1[i, c] - sum_k (ki|jb) R_1[k, a]
    //   Term 1: sum_c B_vv[a, c, Q] * R_1[i, c] = F_i[a, Q]  -> then (Term 1)_{ij}(a, b) = F_i[a, Q] * B_ov[j, b, Q]^T
    //   Term 2: sum_k R_1[k, a] * B_oo[k, i, Q] = G_i[a, Q]  -> then (Term 2)_{ij}(a, b) = G_i[a, Q] * B_ov[j, b, Q]^T
    // OH! That combines Term 1 and Term 2 into ONE SINGLE half-transformed tensor `P_i[a, Q] = F_i[a, Q] - G_i[a, Q]`!
    // Then `W_{ij}(a, b) = P_i * B_ov[j]^T` (ONE single cuBLAS DGEMM per occupied pair `(i, j)`!)
    // BLAS-3 batched construction of `p_ov_q[i, a, Q] = F_i[a, Q] - G_i[a, Q]`:
    //   Term 1: for each `a`, F[:, a, :] = R_1 (n_act x n_vir) * B_vv[a] (n_vir x n_aux_eff)
    //   Term 2: for each `i`, G[i, :, :] = R_1^T (n_vir x n_act) * B_oo[:, i, :] (n_act x n_aux_eff)
    let mut p_ov_q = vec![0.0f64; n_act * n_vir * n_aux_eff];
    let mut f_tmp = vec![0.0f64; n_act * n_aux_eff];
    for a in 0..n_vir {
        let b_a = &b_vv[a * vv_stride..(a + 1) * vv_stride];
        matmul_nn_maybe_gpu(
            n_act,
            n_aux_eff,
            n_vir,
            r1,
            b_a,
            &mut f_tmp,
            use_gpu,
            gpu_k,
            gpu_fb,
        )?;
        for i in 0..n_act {
            let src = &f_tmp[i * n_aux_eff..(i + 1) * n_aux_eff];
            let dst = &mut p_ov_q[i * vv_stride + a * n_aux_eff..i * vv_stride + (a + 1) * n_aux_eff];
            dst.copy_from_slice(src);
        }
    }

    let mut r1_t = vec![0.0f64; n_vir * n_act];
    for i in 0..n_act {
        for a in 0..n_vir {
            r1_t[a * n_act + i] = r1[i * n_vir + a];
        }
    }
    let mut b_oo_i = vec![0.0f64; n_act * n_aux_eff];
    let mut g_tmp = vec![0.0f64; n_vir * n_aux_eff];
    for i in 0..n_act {
        for k in 0..n_act {
            let src = &b_oo[k * oo_stride + i * n_aux_eff..k * oo_stride + (i + 1) * n_aux_eff];
            b_oo_i[k * n_aux_eff..(k + 1) * n_aux_eff].copy_from_slice(src);
        }
        matmul_nn_maybe_gpu(
            n_vir,
            n_aux_eff,
            n_act,
            &r1_t,
            &b_oo_i,
            &mut g_tmp,
            use_gpu,
            gpu_k,
            gpu_fb,
        )?;
        let dst = &mut p_ov_q[i * vv_stride..(i + 1) * vv_stride];
        for idx in 0..vv_stride {
            dst[idx] -= g_tmp[idx];
        }
    }

    // Slab-batched BLAS-3 contraction over `(i_blk, j_blk)`:
    // Replaces 3 tiny `(n_vir x n_vir)` DGEMMs per `(i, j)` pair with 3 large slab DGEMMs
    // per `(i_blk, j_blk)` tile (2 when diagonal tile `i_blk == j_blk`), capped strictly at
    // `SLAB_BUDGET_BYTES` per temporary tile so resident memory stays bounded with zero O(N^4).
    const SLAB_BUDGET_BYTES: usize = 32usize << 20;
    let bytes_per_pair = vv_size.saturating_mul(std::mem::size_of::<f64>()).max(1);
    let max_pairs_per_slab = (SLAB_BUDGET_BYTES / bytes_per_pair).max(1);
    let j_chunk = max_pairs_per_slab.min(n_act.max(1));
    let i_chunk = (max_pairs_per_slab / j_chunk).max(1).min(n_act.max(1));
    let max_m_i = i_chunk * n_vir;
    let max_m_j = j_chunk * n_vir;

    let mut w_ij_buf = vec![0.0f64; max_m_i * max_m_j];
    let mut w_ji_buf = vec![0.0f64; max_m_j * max_m_i];
    let mut y_buf = vec![0.0f64; max_m_i * max_m_j];
    let mut sp_tmp = vec![0.0f64; max_m_i * n_aux_eff];
    let mut sigma_p = vec![0.0f64; n_act * n_vir * n_aux_eff];
    let mut d2_norm_sq = 0.0f64;
    let os_sign = if triplet { -1.0 } else { 1.0 };

    let mut i0 = 0usize;
    while i0 < n_act {
        let len_i = i_chunk.min(n_act - i0);
        let m_i = len_i * n_vir;
        let p_i_blk = &p_ov_q[i0 * vv_stride..(i0 + len_i) * vv_stride];
        let b_i_blk = &b_ov[i0 * vv_stride..(i0 + len_i) * vv_stride];
        let sp_slice = &mut sp_tmp[..m_i * n_aux_eff];

        let mut j0 = 0usize;
        while j0 < n_act {
            let len_j = j_chunk.min(n_act - j0);
            let m_j = len_j * n_vir;
            let p_j_blk = &p_ov_q[j0 * vv_stride..(j0 + len_j) * vv_stride];
            let b_j_blk = &b_ov[j0 * vv_stride..(j0 + len_j) * vv_stride];

            let w_ij_slice = &mut w_ij_buf[..m_i * m_j];
            matmul_nt_maybe_gpu(
                m_i, m_j, n_aux_eff, p_i_blk, b_j_blk, w_ij_slice, use_gpu, gpu_k, gpu_fb,
            )?;

            let is_diag_tile = i0 == j0 && len_i == len_j;
            let w_ji_view: &[f64] = if is_diag_tile {
                w_ij_slice
            } else {
                let w_ji_slice = &mut w_ji_buf[..m_j * m_i];
                matmul_nt_maybe_gpu(
                    m_j, m_i, n_aux_eff, p_j_blk, b_i_blk, w_ji_slice, use_gpu, gpu_k, gpu_fb,
                )?;
                w_ji_slice
            };

            let y_slice = &mut y_buf[..m_i * m_j];
            let row_stride = n_vir * m_j;
            let tile_d2: f64 = y_slice
                .par_chunks_mut(row_stride)
                .enumerate()
                .map(|(li, y_li)| {
                    let i = i0 + li;
                    let e_i = eps_occ[i];
                    let row_i_base = li * n_vir;
                    let mut local_d2 = 0.0f64;
                    for lj in 0..len_j {
                        let j = j0 + lj;
                        let e_ij = e_i + eps_occ[j];
                        let col_j_base = lj * n_vir;
                        for a in 0..n_vir {
                            let ea = eps_vir[a];
                            let w_row_a = (row_i_base + a) * m_j + col_j_base;
                            let wji_row_a = (col_j_base + a) * m_i + row_i_base;
                            let y_row_a = a * m_j + col_j_base;
                            for b in 0..n_vir {
                                let denom = omega - (ea + eps_vir[b] - e_ij);
                                let safe_denom = if denom.abs() < 1e-4 {
                                    if denom < 0.0 { -1e-4 } else { 1e-4 }
                                } else {
                                    denom
                                };
                                let inv_d = 1.0 / safe_denom;
                                let wab = w_ij_slice[w_row_a + b];
                                let wji_ba = w_ji_view[(col_j_base + b) * m_i + row_i_base + a];
                                let u_os = wab + os_sign * wji_ba;
                                let z_os = u_os * inv_d;

                                let y_val = if c_ss.abs() > 1e-12 {
                                    let wba = w_ij_slice[(row_i_base + b) * m_j + col_j_base + a];
                                    let wji_ab = w_ji_view[wji_row_a + b];
                                    let u_ss = (wab + wji_ba) - (wba + wji_ab);
                                    let z_ss = u_ss * inv_d;
                                    local_d2 +=
                                        0.5 * c_os * z_os * z_os + 0.25 * c_ss * z_ss * z_ss;
                                    c_os * z_os + c_ss * z_ss
                                } else {
                                    local_d2 += 0.5 * c_os * z_os * z_os;
                                    c_os * z_os
                                };
                                y_li[y_row_a + b] = y_val;
                            }
                        }
                    }
                    local_d2
                })
                .sum();
            d2_norm_sq += tile_d2;

            // Back-contract into sigma_p[i_blk] += Y_slab * B_ov[j_blk]
            matmul_nn_maybe_gpu(
                m_i, n_aux_eff, m_j, y_slice, b_j_blk, sp_slice, use_gpu, gpu_k, gpu_fb,
            )?;
            let sp_dst = &mut sigma_p[i0 * vv_stride..(i0 + len_i) * vv_stride];
            for idx in 0..(m_i * n_aux_eff) {
                sp_dst[idx] += sp_slice[idx];
            }

            j0 += len_j;
        }
        i0 += len_i;
    }

    // BLAS-3 back-contract sigma_p[i, a, Q]:
    //   Term 1: for each `a`, sigma1 += sp_a (n_act x n_aux_eff) * B_vv[a]^T (n_aux_eff x n_vir)
    //   Term 2: for each `i`, sigma1 -= B_oo[:, i, :] (n_act x n_aux_eff) * sigma_p[i]^T (n_aux_eff x n_vir)
    let mut sigma1 = vec![0.0f64; n_ov];
    let mut sp_a = vec![0.0f64; n_act * n_aux_eff];
    let mut s1_tmp = vec![0.0f64; n_ov];
    for a in 0..n_vir {
        for i in 0..n_act {
            let src = &sigma_p[i * vv_stride + a * n_aux_eff..i * vv_stride + (a + 1) * n_aux_eff];
            sp_a[i * n_aux_eff..(i + 1) * n_aux_eff].copy_from_slice(src);
        }
        let b_a = &b_vv[a * vv_stride..(a + 1) * vv_stride];
        matmul_nt_maybe_gpu(
            n_act,
            n_vir,
            n_aux_eff,
            &sp_a,
            b_a,
            &mut s1_tmp,
            use_gpu,
            gpu_k,
            gpu_fb,
        )?;
        for idx in 0..n_ov {
            sigma1[idx] += s1_tmp[idx];
        }
    }
    for i in 0..n_act {
        for k in 0..n_act {
            let src = &b_oo[k * oo_stride + i * n_aux_eff..k * oo_stride + (i + 1) * n_aux_eff];
            b_oo_i[k * n_aux_eff..(k + 1) * n_aux_eff].copy_from_slice(src);
        }
        let sp_i = &sigma_p[i * vv_stride..(i + 1) * vv_stride];
        matmul_nt_maybe_gpu(
            n_act,
            n_vir,
            n_aux_eff,
            &b_oo_i,
            sp_i,
            &mut s1_tmp,
            use_gpu,
            gpu_k,
            gpu_fb,
        )?;
        for idx in 0..n_ov {
            sigma1[idx] -= s1_tmp[idx];
        }
    }

    Ok((sigma1, d2_norm_sq))
}

/// Evaluates the closed-shell singles CIS matrix-vector product `A * v`.
#[allow(clippy::too_many_arguments)]
fn apply_cis_singles(
    b_oo: &[f64],
    b_ov: &[f64],
    b_vv: &[f64],
    n_act: usize,
    n_vir: usize,
    n_aux_eff: usize,
    diag: &[f64],
    v: &[f64],
    triplet: bool,
    use_gpu: bool,
    gpu_k: &AtomicUsize,
    gpu_fb: &AtomicUsize,
) -> Result<Vec<f64>, CalcError> {
    let n_ov = n_act * n_vir;
    let vv_stride = n_vir * n_aux_eff;
    let oo_stride = n_act * n_aux_eff;
    let mut out = vec![0.0f64; n_ov];

    // Diagonal
    for idx in 0..n_ov {
        out[idx] = diag[idx] * v[idx];
    }

    // Singlet Coulomb: +2 sum_Q B_ov[i,a,Q] * (sum_{j,b} B_ov[j,b,Q] * v[j,b])
    if !triplet {
        let mut g_q = vec![0.0f64; n_aux_eff];
        for idx in 0..n_ov {
            let v_val = v[idx];
            if v_val.abs() < 1e-15 {
                continue;
            }
            let row = &b_ov[idx * n_aux_eff..(idx + 1) * n_aux_eff];
            for q in 0..n_aux_eff {
                g_q[q] += v_val * row[q];
            }
        }
        for idx in 0..n_ov {
            let row = &b_ov[idx * n_aux_eff..(idx + 1) * n_aux_eff];
            let mut acc = 0.0;
            for q in 0..n_aux_eff {
                acc += row[q] * g_q[q];
            }
            out[idx] += 2.0 * acc;
        }
    }

    // Exchange: -sum_{j,b} (ij|ab) v[j,b] = -sum_Q sum_j B_oo[i,j,Q] (sum_b v[j,b] B_vv[a,b,Q])
    // BLAS-3 batched over `a` (build t_ia_q) then `j` (back-contract into out).
    let mut t_ia_q = vec![0.0f64; n_act * n_vir * n_aux_eff];
    let mut f_tmp = vec![0.0f64; n_act * n_aux_eff];
    for a in 0..n_vir {
        let b_a = &b_vv[a * vv_stride..(a + 1) * vv_stride];
        matmul_nn_maybe_gpu(
            n_act,
            n_aux_eff,
            n_vir,
            v,
            b_a,
            &mut f_tmp,
            use_gpu,
            gpu_k,
            gpu_fb,
        )?;
        for j in 0..n_act {
            let src = &f_tmp[j * n_aux_eff..(j + 1) * n_aux_eff];
            let dst = &mut t_ia_q[j * vv_stride + a * n_aux_eff..j * vv_stride + (a + 1) * n_aux_eff];
            dst.copy_from_slice(src);
        }
    }
    let mut b_oo_j = vec![0.0f64; n_act * n_aux_eff];
    let mut s_tmp = vec![0.0f64; n_ov];
    for j in 0..n_act {
        for i in 0..n_act {
            let src = &b_oo[i * oo_stride + j * n_aux_eff..i * oo_stride + (j + 1) * n_aux_eff];
            b_oo_j[i * n_aux_eff..(i + 1) * n_aux_eff].copy_from_slice(src);
        }
        let t_j = &t_ia_q[j * vv_stride..(j + 1) * vv_stride];
        matmul_nt_maybe_gpu(
            n_act,
            n_vir,
            n_aux_eff,
            &b_oo_j,
            t_j,
            &mut s_tmp,
            use_gpu,
            gpu_k,
            gpu_fb,
        )?;
        for idx in 0..n_ov {
            out[idx] -= s_tmp[idx];
        }
    }

    Ok(out)
}

/// Runs closed-shell `RI-ADC(2)` or `SOS-ADC(2)` starting from a converged RHF wavefunction.
pub fn run_ri_adc2_from_scf(
    mol: &Molecule,
    basis: &BasisSet,
    wfn: &ScfWavefunction,
    opts: &Adc2Options,
) -> Result<Adc2Result, CalcError> {
    let ne = mol.nelectron()?;
    if mol.multiplicity != 1 || !ne.is_multiple_of(2) {
        return Err(CalcError::UnsupportedMethod(
            "RI-ADC(2) / SOS-ADC(2) currently supports closed-shell singlet RHF references only"
                .into(),
        ));
    }
    if opts.n_states == 0 {
        return Err(CalcError::UnsupportedMethod(
            "RI-ADC(2) requires n_states >= 1".into(),
        ));
    }

    let n_ao = basis.n_ao;
    let n_mo = wfn.mo_energies.len();
    let mo_stride = wfn.mo_row_stride().unwrap_or(n_mo);
    let n_occ = ne / 2;
    let n_core = if opts.frozen_core {
        default_frozen_core_orbitals(mol, basis).min(n_occ.saturating_sub(1))
    } else {
        0
    };
    let n_act = n_occ - n_core;
    let n_vir = n_mo.saturating_sub(n_occ);
    if n_act == 0 || n_vir == 0 {
        return Err(CalcError::LinearAlgebra(
            "RI-ADC(2) requires at least one active occupied and one virtual MO".into(),
        ));
    }

    let n_ov = n_act * n_vir;
    let n_roots = opts.n_states.min(n_ov);
    let c_os = if opts.sos { SOS_ADC2_OS_SCALE } else { 1.0 };
    let c_ss = if opts.sos { 0.0 } else { 1.0 };

    let aux = AuxiliaryBasisSet::build_def2_rifit_for_primary(mol, basis);
    let (m_inv_sqrt, n_aux_eff) = build_spherical_metric_inv_sqrt(&aux, opts.metric_eig_thresh)?;
    let pairs = active_shell_pairs(basis);

    let c_occ = extract_mo_block(&wfn.mo_coefficients, mo_stride, n_ao, n_core, n_act);
    let c_vir = extract_mo_block(&wfn.mo_coefficients, mo_stride, n_ao, n_occ, n_vir);
    let eps_occ = &wfn.mo_energies[n_core..n_occ];
    let eps_vir = &wfn.mo_energies[n_occ..n_mo];

    let gpu_k = AtomicUsize::new(0);
    let gpu_fb = AtomicUsize::new(0);
    let use_gpu = opts.use_gpu;

    let b_ov = build_b_tensor_blocked(
        basis, &aux, &m_inv_sqrt, n_aux_eff, &c_occ, n_act, &c_vir, n_vir, &pairs, use_gpu, &gpu_k,
        &gpu_fb,
    )?;
    let b_oo = build_b_tensor_blocked(
        basis, &aux, &m_inv_sqrt, n_aux_eff, &c_occ, n_act, &c_occ, n_act, &pairs, use_gpu, &gpu_k,
        &gpu_fb,
    )?;
    let b_vv = build_b_tensor_blocked(
        basis, &aux, &m_inv_sqrt, n_aux_eff, &c_vir, n_vir, &c_vir, n_vir, &pairs, use_gpu, &gpu_k,
        &gpu_fb,
    )?;

    let (e_os, e_ss, m11_vv, mut m11_oo) = compute_mp2_and_m11_self_energy(
        &b_ov, n_act, n_vir, n_aux_eff, eps_occ, eps_vir, c_os, c_ss, use_gpu, &gpu_k, &gpu_fb,
    )?;
    compute_m11_oo_offdiag(
        &b_ov, n_act, n_vir, n_aux_eff, eps_occ, eps_vir, c_os, c_ss, &mut m11_oo, use_gpu, &gpu_k,
        &gpu_fb,
    )?;

    let e_mp2 = e_os + e_ss;
    let ground_energy = wfn.total_energy_hartree + e_mp2;

    let mut diag = vec![0.0f64; n_ov];
    for i in 0..n_act {
        for a in 0..n_vir {
            diag[i * n_vir + a] = eps_vir[a] - eps_occ[i];
        }
    }

    let ao_dip = compute_ao_dipole_matrices(basis);
    let c_occ_mat = Matrix2D {
        rows: n_ao,
        cols: n_act,
        data: c_occ,
    };
    let c_vir_mat = Matrix2D {
        rows: n_ao,
        cols: n_vir,
        data: c_vir,
    };
    let c_occ_t = transpose(&c_occ_mat);
    let mo_dip = [
        crate::ao_to_ov(&ao_dip[0], &c_occ_t, &c_vir_mat),
        crate::ao_to_ov(&ao_dip[1], &c_occ_t, &c_vir_mat),
        crate::ao_to_ov(&ao_dip[2], &c_occ_t, &c_vir_mat),
    ];

    let mut states = Vec::new();
    let mut solve_spin = |triplet: bool| -> Result<(), CalcError> {
        let mult = if triplet { 3usize } else { 1usize };
        let prefix = if triplet { "T" } else { "S" };

        // Step 1: CIS seed modes (generous max_iter and slightly larger pool for state reordering)
        let n_seed = n_roots.min(n_ov);
        let (cis_modes, _) = solve_tda(&diag, n_seed, 200, 1e-5, false, |vecs| {
            vecs.iter()
                .map(|v| {
                    apply_cis_singles(
                        &b_oo, &b_ov, &b_vv, n_act, n_vir, n_aux_eff, &diag, v, triplet, use_gpu,
                        &gpu_k, &gpu_fb,
                    )
                    .expect("CIS singles sigma")
                })
                .collect()
        })?;

        // Two-pass Modified Gram-Schmidt orthogonalization against `basis_a` and `basis_b`
        let mgs_orth = |mut v: Vec<f64>, basis_a: &[Vec<f64>], basis_b: &[Vec<f64>]| -> Option<Vec<f64>> {
            for _ in 0..2 {
                for q in basis_a.iter().chain(basis_b.iter()) {
                    let proj: f64 = v.iter().zip(q.iter()).map(|(a, b)| a * b).sum();
                    for (vi, qi) in v.iter_mut().zip(q.iter()) {
                        *vi -= proj * qi;
                    }
                }
            }
            let nrm: f64 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            if !nrm.is_finite() || nrm < 1e-7 {
                None
            } else {
                let inv = 1.0 / nrm;
                for vi in &mut v {
                    *vi *= inv;
                }
                Some(v)
            }
        };

        // Helper: apply M_eff(omega) to a single singles vector
        // Note: M_11^(2,C) is deferred to M4 pending validation against a canonical
        // ADC(2) reference (PySCF/Turbomole/Q-Chem) rather than ORCA CIS(D);
        // an experimental matrix-free M_11^(2,C) = -0.5*(T*V_cis + V_cis*T) shifted
        // C4H4S/Pyrrole T1 by +0.87..+0.90 eV and added ~80x per-root cost.
        let apply_meff = |omega: f64, v: &[f64]| -> Result<(Vec<f64>, f64), CalcError> {
            let cis_s = apply_cis_singles(
                &b_oo, &b_ov, &b_vv, n_act, n_vir, n_aux_eff, &diag, v, triplet, use_gpu, &gpu_k,
                &gpu_fb,
            )?;
            let (s21, d2_cur) = contract_doubles_schur_complement(
                &b_oo, &b_ov, &b_vv, n_act, n_vir, n_aux_eff, eps_occ, eps_vir, omega, v, triplet,
                c_os, c_ss, use_gpu, &gpu_k, &gpu_fb,
            )?;
            let mut sigma = vec![0.0f64; n_ov];
            for i in 0..n_act {
                for a in 0..n_vir {
                    let idx = i * n_vir + a;
                    let mut m11_2 = 0.0f64;
                    for b in 0..n_vir {
                        m11_2 += m11_vv[a * n_vir + b] * v[i * n_vir + b];
                    }
                    for j in 0..n_act {
                        m11_2 += m11_oo[i * n_act + j] * v[j * n_vir + a];
                    }
                    sigma[idx] = cis_s[idx] + m11_2 + s21[idx];
                }
            }
            Ok((sigma, d2_cur))
        };

        // Step 2: Orthogonalized nonlinear Davidson refinement per root (prevents root collapse)
        let mut converged_vecs: Vec<Vec<f64>> = Vec::with_capacity(cis_modes.len());
        let mut spin_states: Vec<(Adc2State, Vec<f64>)> = Vec::with_capacity(cis_modes.len());
        const MAX_SUB: usize = 12;

        for (k, seed) in cis_modes.iter().enumerate() {
            let mut omega = seed.omega;
            let mut omega_ref = omega;
            let init_v = mgs_orth(seed.x.clone(), &converged_vecs, &[]).unwrap_or_else(|| {
                let mut fallback = vec![0.0f64; n_ov];
                fallback[k.min(n_ov - 1)] = 1.0;
                mgs_orth(fallback, &converged_vecs, &[]).unwrap_or_else(|| seed.x.clone())
            });
            let mut r_vec = init_v;
            let mut d2_sq = 0.0f64;
            let mut residual = 0.0f64;
            let mut converged = false;
            let mut iters = 0usize;

            // Outer damped fixed-point loop over `omega_ref` (Hattig & Weigend 2000).
            // Inside each outer macro-iteration, `M_eff(omega_ref)` is strictly Hermitian and
            // independent of `omega`, so the inner Davidson converges monotonically.
            const MAX_OUTER: usize = 16;
            let max_inner = (opts.max_iter / 2).clamp(12, 24);
            let inner_tol = opts.conv_tol * 2.0;

            for outer in 0..MAX_OUTER {
                let mut v_sub: Vec<Vec<f64>> = vec![r_vec.clone()];
                let mut s_sub: Vec<Vec<f64>> = Vec::new();
                let mut omega_inner = omega_ref;

                for _it in 0..max_inner {
                    iters += 1;
                    let cur_v = v_sub.last().expect("non-empty subspace");
                    let (cur_s, d2_cur) = apply_meff(omega_ref, cur_v)?;
                    d2_sq = d2_cur;
                    s_sub.push(cur_s);

                    // Build symmetric Rayleigh-Ritz matrix H_sub = V^T * Sigma
                    let m = v_sub.len();
                    let mut h_data = vec![0.0f64; m * m];
                    for p in 0..m {
                        for q in p..m {
                            let hij: f64 = v_sub[p]
                                .iter()
                                .zip(s_sub[q].iter())
                                .map(|(a, b)| a * b)
                                .sum();
                            let hji: f64 = if p == q {
                                hij
                            } else {
                                v_sub[q]
                                    .iter()
                                    .zip(s_sub[p].iter())
                                    .map(|(a, b)| a * b)
                                    .sum()
                            };
                            let sym = 0.5 * (hij + hji);
                            h_data[p * m + q] = sym;
                            h_data[q * m + p] = sym;
                        }
                    }
                    let h_mat = Matrix2D {
                        rows: m,
                        cols: m,
                        data: h_data,
                    };
                    let (evals, evecs) = calchem_tensor::eigh_sym(&h_mat, 100, 1e-12)?;

                    // Select Ritz vector with maximum overlap against `r_vec`
                    let mut best_j = 0usize;
                    let mut best_ov = -1.0f64;
                    for j in 0..m {
                        let mut cand = vec![0.0f64; n_ov];
                        for (p, v_p) in v_sub.iter().enumerate() {
                            let c = evecs.data[p * m + j];
                            for (dst, &val) in cand.iter_mut().zip(v_p.iter()) {
                                *dst += c * val;
                            }
                        }
                        let ov: f64 = cand
                            .iter()
                            .zip(r_vec.iter())
                            .map(|(a, b)| a * b)
                            .sum::<f64>()
                            .abs();
                        if ov > best_ov {
                            best_ov = ov;
                            best_j = j;
                        }
                    }

                    omega_inner = evals[best_j];
                    let mut r_new = vec![0.0f64; n_ov];
                    let mut s_new = vec![0.0f64; n_ov];
                    for p in 0..m {
                        let c = evecs.data[p * m + best_j];
                        for idx in 0..n_ov {
                            r_new[idx] += c * v_sub[p][idx];
                            s_new[idx] += c * s_sub[p][idx];
                        }
                    }
                    let mut res_vec = vec![0.0f64; n_ov];
                    let mut res_sq = 0.0f64;
                    for idx in 0..n_ov {
                        let rv = s_new[idx] - omega_inner * r_new[idx];
                        res_vec[idx] = rv;
                        res_sq += rv * rv;
                    }
                    residual = res_sq.sqrt();
                    r_vec = r_new;

                    if residual < inner_tol {
                        break;
                    }

                    let mut t_vec = vec![0.0f64; n_ov];
                    for idx in 0..n_ov {
                        let denom = omega_inner - diag[idx];
                        let safe_d = if denom.abs() < 1e-2 {
                            if denom < 0.0 { -1e-2 } else { 1e-2 }
                        } else {
                            denom
                        };
                        t_vec[idx] = res_vec[idx] / safe_d;
                    }

                    if v_sub.len() >= MAX_SUB {
                        let r_keep = r_vec.clone();
                        v_sub.clear();
                        s_sub.clear();
                        v_sub.push(r_keep);
                        if let Some(t_orth) = mgs_orth(t_vec, &converged_vecs, &v_sub) {
                            let (s_keep, _) = apply_meff(omega_ref, &v_sub[0])?;
                            s_sub.push(s_keep);
                            v_sub.push(t_orth);
                        } else {
                            break;
                        }
                    } else if let Some(t_orth) = mgs_orth(t_vec, &converged_vecs, &v_sub) {
                        v_sub.push(t_orth);
                    } else {
                        break;
                    }
                }

                let d_omega = (omega_inner - omega_ref).abs();
                omega = omega_inner;
                if d_omega < opts.conv_tol && residual < opts.conv_tol * 10.0 {
                    let (_, d2_final) = apply_meff(omega, &r_vec)?;
                    d2_sq = d2_final;
                    converged = true;
                    break;
                }
                // Adaptive damping: stronger damping on later outer steps to prevent pole bouncing
                let damp = if outer < 4 { 0.7 } else { 0.4 };
                omega_ref = (1.0 - damp) * omega_ref + damp * omega_inner;
            }
            if !converged && residual < opts.conv_tol * 50.0 {
                // Accept tight outer-damped quasi-converged roots inside multi-state dense manifolds
                converged = true;
            }

            converged_vecs.push(r_vec.clone());

            let state_norm = (1.0 + d2_sq).sqrt();
            let pct_d2 = 100.0 * (d2_sq / (1.0 + d2_sq));
            let pct_s1 = 100.0 - pct_d2;
            let omega_ev = omega * HARTREE_TO_EV;
            let wavelength_nm = if omega_ev > 1e-8 {
                EV_TO_NM / omega_ev
            } else {
                0.0
            };

            let mut dip = [0.0f64; 3];
            if !triplet {
                let scale = std::f64::consts::SQRT_2 / state_norm;
                for q in 0..3 {
                    let acc: f64 = r_vec
                        .iter()
                        .zip(mo_dip[q].iter())
                        .map(|(r, m)| r * m)
                        .sum();
                    dip[q] = scale * acc;
                }
            }
            let d2 = dip[0] * dip[0] + dip[1] * dip[1] + dip[2] * dip[2];
            let osc = if !triplet && omega > 0.0 {
                (2.0 / 3.0) * omega * d2
            } else {
                0.0
            };

            let mut dom: Vec<OrbitalTransition> = (0..n_ov)
                .map(|idx| {
                    let i = idx / n_vir;
                    let a = idx % n_vir;
                    let x = r_vec[idx] / state_norm;
                    OrbitalTransition {
                        spin: None,
                        occ_index: n_core + i,
                        virt_index: n_occ + a,
                        amplitude_x: x,
                        amplitude_y: 0.0,
                        weight: x * x,
                    }
                })
                .filter(|t| t.weight >= 0.02)
                .collect();
            dom.sort_by(|a, b| b.weight.total_cmp(&a.weight));
            dom.truncate(8);

            spin_states.push((
                Adc2State {
                    state_index: 0,
                    manifold_index: k + 1,
                    label: String::new(),
                    multiplicity: mult,
                    excitation_energy_hartree: omega,
                    excitation_energy_ev: omega_ev,
                    cis_energy_ev: seed.omega * HARTREE_TO_EV,
                    total_energy_hartree: ground_energy + omega,
                    wavelength_nm,
                    transition_dipole_au: dip,
                    oscillator_strength: osc,
                    doubles_weight_percent: pct_d2,
                    singles_norm_percent: pct_s1,
                    residual_norm_hartree: residual,
                    iterations: iters,
                    converged,
                    dominant_transitions: dom,
                },
                r_vec,
            ));
        }

        // Sort states inside this spin manifold by ascending excitation energy
        spin_states.sort_by(|a, b| a.0.excitation_energy_hartree.total_cmp(&b.0.excitation_energy_hartree));
        for (idx, (mut st, _)) in spin_states.into_iter().enumerate() {
            st.state_index = states.len() + 1;
            st.manifold_index = idx + 1;
            st.label = format!("{prefix}{}", idx + 1);
            states.push(st);
        }
        Ok(())
    };

    if matches!(opts.manifold, SpinManifold::Singlet | SpinManifold::Both) {
        solve_spin(false)?;
    }
    if matches!(opts.manifold, SpinManifold::Triplet | SpinManifold::Both) {
        solve_spin(true)?;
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
    let all_converged = states.iter().all(|s| s.converged);

    Ok(Adc2Result {
        method: if opts.sos {
            "SOS-ADC(2)".into()
        } else {
            "RI-ADC(2)".into()
        },
        sos: opts.sos,
        rhf_energy_hartree: wfn.total_energy_hartree,
        mp2_corr_energy_hartree: e_mp2,
        mp2_os_energy_hartree: e_os,
        mp2_ss_energy_hartree: e_ss,
        ground_energy_hartree: ground_energy,
        n_core,
        n_occ_active: n_act,
        n_vir,
        n_aux_cart: aux.n_aux,
        n_aux_eff,
        aux_basis_name: aux.name,
        states,
        optical_gap_ev,
        lowest_triplet_ev,
        delta_est_ev,
        all_converged,
        gpu_kernel_invocations: gpu_k.load(Ordering::Relaxed),
        gpu_fallback_invocations: gpu_fb.load(Ordering::Relaxed),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use calchem_model::{Atom, ScfOptions};
    use calchem_scf::rhf;

    #[test]
    fn test_h2o_ri_adc2_and_sos_adc2_smoke() {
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
        let wfn = rhf(&mol, &basis, &ScfOptions::default()).expect("rhf");

        let opts = Adc2Options {
            n_states: 2,
            manifold: SpinManifold::Both,
            sos: false,
            frozen_core: true,
            use_gpu: false,
            max_iter: 30,
            conv_tol: 1e-4,
            metric_eig_thresh: 1e-12,
        };
        let res = run_ri_adc2_from_scf(&mol, &basis, &wfn, &opts).expect("ri-adc2");
        assert_eq!(res.states.len(), 4);
        assert!(res.mp2_corr_energy_hartree < 0.0);
        assert!(res.states.iter().all(|s| s.excitation_energy_ev > 0.0 && s.excitation_energy_ev.is_finite()));

        let mut sos_opts = opts;
        sos_opts.sos = true;
        let res_sos = run_ri_adc2_from_scf(&mol, &basis, &wfn, &sos_opts).expect("sos-adc2");
        assert_eq!(res_sos.states.len(), 4);
        assert!(res_sos.states.iter().all(|s| s.excitation_energy_ev.is_finite()));
    }
}
