//! Resolution-of-the-Identity MP2 (`RI-MP2`), Grimme Spin-Component-Scaled MP2 (`SCS-MP2`),
//! and double-hybrid (`B2PLYP`, `ωB2PLYP`) post-SCF correlation engine.
//!
//! Features:
//! - Closed-shell `RI-RMP2` and open-shell `RI-UMP2`
//! - Grimme `SCS-MP2` (`c_OS = 6/5`, `c_SS = 1/3`)
//! - Pure spherical harmonic (`5D/7F`) Coulomb metric projection for `def2-SVP-RIFIT` / `def2-TZVP-RIFIT`
//! - Occupied-orbital-blocked streaming `(P | μ ν) -> (P | i a) -> B^Q_{ia}` with Schwarz screening
//! - GPU cuBLAS `cublasDgemm_v2` offload for metric transformation and `(ia|jb)` contractions
//!   with automatic `CALCHEM_MAX_GPU_MEM_MB` budgeting and graceful CPU fallback

use calchem_basis::spherical::shell_cart_to_sph;
use calchem_basis::{BasisSet, ShellType};
use calchem_int::density_fitting::{
    compute_2center_coulomb_metric, project_aux_metric_to_spherical, shell_3center_block_into,
    AuxiliaryBasisSet, DfJkEngine,
};
use calchem_int::screening::shell_pair_bounds;
use calchem_model::{CalcError, Molecule};
use calchem_tensor::{gemm_nn_into, gemm_nt_into, Matrix2D};
use rayon::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Grimme SCS-MP2 opposite-spin scaling factor (`6/5`).
pub const SCS_OS_SCALE: f64 = 1.2;
/// Grimme SCS-MP2 same-spin scaling factor (`1/3`).
pub const SCS_SS_SCALE: f64 = 1.0 / 3.0;

/// Result and telemetry from an RI-MP2 / SCS-MP2 correlation energy evaluation.
#[derive(Debug, Clone)]
pub struct RiMp2Result {
    /// Total unscaled MP2 correlation energy (Eh).
    pub e_mp2: f64,
    /// Opposite-spin correlation energy (Eh). For RMP2, equals `E_OS`; for UMP2, equals `E_{αβ}`.
    pub e_os: f64,
    /// Same-spin correlation energy (Eh). For RMP2, equals `E_SS`; for UMP2, equals `E_{αα} + E_{ββ}`.
    pub e_ss: f64,
    /// Alpha-alpha correlation energy (Eh; `0.5 * E_SS` for RMP2).
    pub e_aa: f64,
    /// Beta-beta correlation energy (Eh; `0.5 * E_SS` for RMP2).
    pub e_bb: f64,
    /// Grimme SCS-MP2 correlation energy (`(6/5) E_OS + (1/3) E_SS`, Eh).
    pub e_scs_mp2: f64,
    /// Number of frozen core spatial orbitals per spin channel.
    pub n_core: usize,
    /// Number of Cartesian auxiliary basis functions.
    pub n_aux_cart: usize,
    /// Number of effective spherical auxiliary basis functions kept after spectral thresholding.
    pub n_aux_eff: usize,
    /// Auxiliary basis set name used for RI-MP2 fitting.
    pub aux_basis_name: String,
    /// Number of GPU cuBLAS GEMM invocations completed.
    pub gpu_kernel_invocations: usize,
    /// Number of GPU GEMM fallback events to CPU.
    pub gpu_fallback_invocations: usize,
}

/// Default chemical frozen-core orbital count matching ORCA 6.1.1 / Gaussian conventions,
/// automatically accounting for ECP core electrons already removed from the valence space.
pub fn default_frozen_core_orbitals(mol: &Molecule, basis: &BasisSet) -> usize {
    let mut n_core = 0usize;
    for (i, atom) in mol.atoms.iter().enumerate() {
        let z = atom.z;
        let ae_core: usize = match z {
            1..=2 => 0,
            3..=10 => 1,   // 1s
            11..=18 => 5,  // 1s2s2p
            19..=36 => 9,  // 1s2s2p3s3p
            37..=54 => 18, // [Ar]3d10 (or ECP replaces 28)
            55..=86 => 27, // [Kr]4d10
            _ => 46,
        };
        let ecp_core = (basis.core_electrons.get(i).copied().unwrap_or(0) / 2) as usize;
        n_core += ae_core.saturating_sub(ecp_core);
    }
    n_core
}

/// Builds the combined spherical-lift + inverse-sqrt Coulomb metric matrix:
/// `M = V_sph^{-1/2} * T_aux^T` of shape `(n_aux_eff, n_aux_cart)` in row-major order.
pub fn build_spherical_metric_inv_sqrt(
    aux: &AuxiliaryBasisSet,
    eig_thresh: f64,
) -> Result<(Vec<f64>, usize), CalcError> {
    let n_cart = aux.n_aux;
    let v_cart = compute_2center_coulomb_metric(aux);
    let v_sph = project_aux_metric_to_spherical(aux, &v_cart);
    let n_sph = v_sph.rows;

    let eig = calchem_tensor::eigh_symmetric(&v_sph)?;
    let evals = eig.eigenvalues;
    let evecs = eig.eigenvectors;
    let mut kept = Vec::with_capacity(n_sph);
    for (k, &ev) in evals.iter().enumerate() {
        if ev > eig_thresh {
            kept.push((k, 1.0 / ev.sqrt()));
        }
    }
    let n_eff = kept.len();
    if n_eff == 0 {
        return Err(CalcError::LinearAlgebra(
            "RI-MP2 auxiliary Coulomb metric has no positive eigenvalues".into(),
        ));
    }

    // Build V_sph^{-1/2} in (n_eff, n_sph) row-major: row r is lambda_r^{-1/2} * u_r^T
    let mut v_inv_sqrt = vec![0.0f64; n_eff * n_sph];
    for (r, &(k, inv_s)) in kept.iter().enumerate() {
        for c in 0..n_sph {
            v_inv_sqrt[r * n_sph + c] = inv_s * evecs.get(c, k);
        }
    }

    // Now apply T_aux^T on the right: M[r, cart] = sum_s V_inv_sqrt[r, s] * T_aux[cart, s]
    let (_, _, d_blk) = shell_cart_to_sph(ShellType::D);
    let (_, _, f_blk) = shell_cart_to_sph(ShellType::F);
    let (_, _, g_blk) = shell_cart_to_sph(ShellType::G);
    let mut sph_offsets = Vec::with_capacity(aux.shells.len());
    let mut off = 0usize;
    for sh in &aux.shells {
        sph_offsets.push(off);
        off += sh.shell_type.n_ao_spherical();
    }

    let mut m = vec![0.0f64; n_eff * n_cart];
    m.par_chunks_mut(n_cart)
        .enumerate()
        .for_each(|(r, m_row)| {
            let v_row = &v_inv_sqrt[r * n_sph..(r + 1) * n_sph];
            for (sh_idx, sh) in aux.shells.iter().enumerate() {
                let c_off = sh.ao_offset;
                let s_off = sph_offsets[sh_idx];
                match sh.shell_type {
                    ShellType::S => m_row[c_off] = v_row[s_off],
                    ShellType::P => {
                        m_row[c_off..c_off + 3].copy_from_slice(&v_row[s_off..s_off + 3]);
                    }
                    ShellType::D => {
                        for c in 0..6 {
                            let mut acc = 0.0;
                            for s in 0..5 {
                                acc += v_row[s_off + s] * d_blk[c * 5 + s];
                            }
                            m_row[c_off + c] = acc;
                        }
                    }
                    ShellType::F => {
                        for c in 0..10 {
                            let mut acc = 0.0;
                            for s in 0..7 {
                                acc += v_row[s_off + s] * f_blk[c * 7 + s];
                            }
                            m_row[c_off + c] = acc;
                        }
                    }
                    ShellType::G => {
                        for c in 0..15 {
                            let mut acc = 0.0;
                            for s in 0..9 {
                                acc += v_row[s_off + s] * g_blk[c * 9 + s];
                            }
                            m_row[c_off + c] = acc;
                        }
                    }
                }
            }
        });

    Ok((m, n_eff))
}

/// Dispatches row-major `C = alpha * A * B + beta * C` to cuBLAS when `use_gpu` is true
/// and problem size warrants GPU offload, falling back cleanly to CPU `gemm_nn_into`.
pub fn matmul_nn_maybe_gpu(
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    b: &[f64],
    c: &mut [f64],
    use_gpu: bool,
    gpu_k: &AtomicUsize,
    gpu_fb: &AtomicUsize,
) -> Result<(), CalcError> {
    if use_gpu && (m * n).saturating_mul(k) >= 64 * 64 * 64 {
        if calchem_cuda::is_cuda_available() {
            match calchem_cuda::linalg::cublas_dgemm_row_major(
                m, n, k, 1.0, a, false, b, false, 0.0, c,
            ) {
                Ok(true) => {
                    gpu_k.fetch_add(1, Ordering::Relaxed);
                    return Ok(());
                }
                Ok(false) | Err(_) => {
                    gpu_fb.fetch_add(1, Ordering::Relaxed);
                }
            }
        } else {
            gpu_fb.fetch_add(1, Ordering::Relaxed);
        }
    }
    gemm_nn_into(m, n, k, a, b, c);
    Ok(())
}

/// Dispatches row-major `C = A * B^T` (`m x k` times `n x k`) to cuBLAS when `use_gpu` is true,
/// falling back cleanly to CPU `gemm_nt_into`.
pub fn matmul_nt_maybe_gpu(
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    b: &[f64],
    c: &mut [f64],
    use_gpu: bool,
    gpu_k: &AtomicUsize,
    gpu_fb: &AtomicUsize,
) -> Result<(), CalcError> {
    if use_gpu && (m * n).saturating_mul(k) >= 64 * 64 * 64 {
        if calchem_cuda::is_cuda_available() {
            match calchem_cuda::linalg::cublas_dgemm_row_major(
                m, n, k, 1.0, a, false, b, true, 0.0, c,
            ) {
                Ok(true) => {
                    gpu_k.fetch_add(1, Ordering::Relaxed);
                    return Ok(());
                }
                Ok(false) | Err(_) => {
                    gpu_fb.fetch_add(1, Ordering::Relaxed);
                }
            }
        } else {
            gpu_fb.fetch_add(1, Ordering::Relaxed);
        }
    }
    gemm_nt_into(m, n, k, a, b, c);
    Ok(())
}

/// Computes the transformed 3-center MO tensor `B[i_local][a][Q]` of shape
/// `(occ_blk, n_vir, n_aux_eff)` in row-major order for a block of occupied orbitals.
#[allow(clippy::too_many_arguments)]
pub fn build_b_occ_block(
    primary: &BasisSet,
    aux: &AuxiliaryBasisSet,
    m_inv_sqrt: &[f64], // (n_aux_eff, n_aux_cart)
    n_aux_eff: usize,
    c_occ_blk: &[f64], // (n_ao, occ_blk) row-major
    occ_blk: usize,
    c_vir: &[f64], // (n_ao, n_vir) row-major
    n_vir: usize,
    active_pairs: &[(usize, usize)],
    use_gpu: bool,
    gpu_k: &AtomicUsize,
    gpu_fb: &AtomicUsize,
) -> Result<Vec<f64>, CalcError> {
    let n_ao = primary.n_ao;
    let n_aux_cart = aux.n_aux;
    let n_ia = occ_blk * n_vir;

    // Step 1: (P | i_local, a) of shape (n_aux_cart, n_ia)
    let mut ia_cart = vec![0.0f64; n_aux_cart * n_ia];
    let shell_offsets: Vec<usize> = aux.shells.iter().map(|s| s.ao_offset).collect();
    let shell_sizes: Vec<usize> = aux.shells.iter().map(|s| s.n_functions()).collect();

    // Parallelize over auxiliary shells P; each thread writes exclusively to its own slice of ia_cart
    let mut shell_slices: Vec<&mut [f64]> = Vec::with_capacity(aux.shells.len());
    let mut rem = ia_cart.as_mut_slice();
    let mut consumed = 0usize;
    for &sz in &shell_sizes {
        let len = sz * n_ia;
        let (head, tail) = rem.split_at_mut(len);
        shell_slices.push(head);
        rem = tail;
        consumed += sz;
    }
    debug_assert_eq!(consumed, n_aux_cart);

    shell_slices
        .into_par_iter()
        .enumerate()
        .for_each(|(p_idx, dst_p)| {
            let p_sh = &aux.shells[p_idx];
            let np = p_sh.n_functions();
            let mut half = vec![0.0f64; np * occ_blk * n_ao];
            let mut blk3c = Vec::new();
            let _ = shell_offsets[p_idx];

            for &(si, sj) in active_pairs {
                let sh_i = &primary.shells[si];
                let sh_j = &primary.shells[sj];
                let ni = sh_i.n_functions();
                let nj = sh_j.n_functions();
                let oi = sh_i.ao_offset;
                let oj = sh_j.ao_offset;

                shell_3center_block_into(p_sh, sh_i, sh_j, &mut blk3c);

                let sym = si != sj;
                for p in 0..np {
                    let h_p = &mut half[p * occ_blk * n_ao..(p + 1) * occ_blk * n_ao];
                    let b_p = &blk3c[p * ni * nj..(p + 1) * ni * nj];
                    for ii in 0..ni {
                        let mu = oi + ii;
                        let c_mu = &c_occ_blk[mu * occ_blk..(mu + 1) * occ_blk];
                        for jj in 0..nj {
                            let nu = oj + jj;
                            let val = b_p[ii * nj + jj];
                            if val.abs() < 1e-14 {
                                continue;
                            }
                            for i_loc in 0..occ_blk {
                                h_p[i_loc * n_ao + nu] += val * c_mu[i_loc];
                            }
                        }
                    }
                    if sym {
                        for jj in 0..nj {
                            let nu = oj + jj;
                            let c_nu = &c_occ_blk[nu * occ_blk..(nu + 1) * occ_blk];
                            for ii in 0..ni {
                                let mu = oi + ii;
                                let val = b_p[ii * nj + jj];
                                if val.abs() < 1e-14 {
                                    continue;
                                }
                                for i_loc in 0..occ_blk {
                                    h_p[i_loc * n_ao + mu] += val * c_nu[i_loc];
                                }
                            }
                        }
                    }
                }
            }

            // Half-transform nu -> a via GEMM: (np * occ_blk, n_ao) * (n_ao, n_vir) -> (np * occ_blk, n_vir)
            gemm_nn_into(np * occ_blk, n_vir, n_ao, &half, c_vir, dst_p);
        });

    // Step 2: Metric transform Q = M * ia_cart -> (n_aux_eff, n_ia)
    let mut b_q_ia = vec![0.0f64; n_aux_eff * n_ia];
    matmul_nn_maybe_gpu(
        n_aux_eff,
        n_ia,
        n_aux_cart,
        m_inv_sqrt,
        &ia_cart,
        &mut b_q_ia,
        use_gpu,
        gpu_k,
        gpu_fb,
    )?;

    // Transpose (n_aux_eff, n_ia) -> (n_ia, n_aux_eff) so each (i_loc, a) row is contiguous in Q
    let mut b_ia_q = vec![0.0f64; n_ia * n_aux_eff];
    b_ia_q
        .par_chunks_mut(n_aux_eff)
        .enumerate()
        .for_each(|(ia, dst)| {
            for q in 0..n_aux_eff {
                dst[q] = b_q_ia[q * n_ia + ia];
            }
        });

    Ok(b_ia_q)
}

pub fn active_shell_pairs(primary: &BasisSet) -> Vec<(usize, usize)> {
    let n_sh = primary.shells.len();
    let bounds = shell_pair_bounds(primary);
    let mut pairs = Vec::with_capacity(n_sh * (n_sh + 1) / 2);
    for i in 0..n_sh {
        for j in 0..=i {
            if bounds[i * n_sh + j] >= 1e-12 {
                pairs.push((i, j));
            }
        }
    }
    pairs
}

/// Evaluates closed-shell `RI-MP2` and Grimme `SCS-MP2` correlation energies.
pub fn ri_rmp2(
    mol: &Molecule,
    primary: &BasisSet,
    mo_coeffs: &Matrix2D,
    mo_energies: &[f64],
    n_occ: usize,
    frozen_core: bool,
    use_gpu: bool,
) -> Result<RiMp2Result, CalcError> {
    ri_rmp2_with_df_jk(mol, primary, mo_coeffs, mo_energies, n_occ, frozen_core, use_gpu, None)
}

/// Evaluates closed-shell `RI-MP2` and Grimme `SCS-MP2`, optionally reusing a precomputed
/// [`DfJkEngine`] decomposed 3-center tensor (`B_{Q, mu nu}`) from `--df-scf` / `--rijk`.
#[allow(clippy::too_many_arguments)]
pub fn ri_rmp2_with_df_jk(
    mol: &Molecule,
    primary: &BasisSet,
    mo_coeffs: &Matrix2D,
    mo_energies: &[f64],
    n_occ: usize,
    frozen_core: bool,
    use_gpu: bool,
    shared_df_jk: Option<&DfJkEngine>,
) -> Result<RiMp2Result, CalcError> {
    let n_ao = primary.n_ao;
    let n_mo = mo_coeffs.cols;
    let n_core = if frozen_core {
        default_frozen_core_orbitals(mol, primary).min(n_occ.saturating_sub(1))
    } else {
        0
    };
    let n_act = n_occ - n_core;
    let n_vir = n_mo - n_occ;
    if n_act == 0 || n_vir == 0 {
        return Ok(RiMp2Result {
            e_mp2: 0.0,
            e_os: 0.0,
            e_ss: 0.0,
            e_aa: 0.0,
            e_bb: 0.0,
            e_scs_mp2: 0.0,
            n_core,
            n_aux_cart: 0,
            n_aux_eff: 0,
            aux_basis_name: "none".into(),
            gpu_kernel_invocations: 0,
            gpu_fallback_invocations: 0,
        });
    }

    let mut c_vir = vec![0.0f64; n_ao * n_vir];
    for mu in 0..n_ao {
        for a in 0..n_vir {
            c_vir[mu * n_vir + a] = mo_coeffs.get(mu, n_occ + a);
        }
    }
    let eps_occ = &mo_energies[n_core..n_occ];
    let eps_vir = &mo_energies[n_occ..n_mo];

    let gpu_k = AtomicUsize::new(0);
    let gpu_fb = AtomicUsize::new(0);

    let (n_aux_cart, n_aux_eff, aux_basis_name, blocks): (
        usize,
        usize,
        String,
        Vec<(usize, usize, Vec<f64>)>,
    ) = if let Some(df) = shared_df_jk {
        let n_aux_eff = df.n_aux_eff;
        let bytes_per_occ = (n_vir * n_aux_eff * 8).max(1);
        let max_blk = ((64usize << 20) / bytes_per_occ).clamp(1, 32);
        let occ_blk_size = max_blk.min(n_act);
        let mut blks = Vec::new();
        let mut i0 = 0usize;
        while i0 < n_act {
            let len = occ_blk_size.min(n_act - i0);
            let mut c_occ_blk = vec![0.0f64; n_ao * len];
            for mu in 0..n_ao {
                for il in 0..len {
                    c_occ_blk[mu * len + il] = mo_coeffs.get(mu, n_core + i0 + il);
                }
            }
            let b_blk = df.transform_mo_block(&c_occ_blk, len, &c_vir, n_vir, &gpu_k, &gpu_fb)?;
            blks.push((i0, len, b_blk));
            i0 += len;
        }
        (df.aux_basis.n_aux, n_aux_eff, df.aux_basis.name.clone(), blks)
    } else {
        let aux = AuxiliaryBasisSet::build_def2_rifit_for_primary(mol, primary);
        let (m_inv_sqrt, n_aux_eff) = build_spherical_metric_inv_sqrt(&aux, 1e-12)?;
        let pairs = active_shell_pairs(primary);

        let bytes_per_occ = (n_vir * n_aux_eff * 8).max(1);
        let max_blk = ((64usize << 20) / bytes_per_occ).clamp(1, 32);
        let occ_blk_size = max_blk.min(n_act);

        let mut blks = Vec::new();
        let mut i0 = 0usize;
        while i0 < n_act {
            let len = occ_blk_size.min(n_act - i0);
            let mut c_occ_blk = vec![0.0f64; n_ao * len];
            for mu in 0..n_ao {
                for il in 0..len {
                    c_occ_blk[mu * len + il] = mo_coeffs.get(mu, n_core + i0 + il);
                }
            }
            let b_blk = build_b_occ_block(
                primary,
                &aux,
                &m_inv_sqrt,
                n_aux_eff,
                &c_occ_blk,
                len,
                &c_vir,
                n_vir,
                &pairs,
                use_gpu,
                &gpu_k,
                &gpu_fb,
            )?;
            blks.push((i0, len, b_blk));
            i0 += len;
        }
        (aux.n_aux, n_aux_eff, aux.name, blks)
    };

    let mut e_os = 0.0f64;
    let mut e_ss = 0.0f64;
    let mut k_mat = vec![0.0f64; n_vir * n_vir];
    let stride_i = n_vir * n_aux_eff;

    // GPU-resident `(ia|jb)` contraction path: upload all `B_ia^Q` blocks once if they fit in VRAM,
    // avoiding hundreds of per-pair `cuMemAlloc` + HtoD cycles.
    let total_b_elems = n_act * stride_i;
    let need_gpu_bytes = (total_b_elems + n_vir * n_vir).saturating_mul(8);
    let mut done_gpu_pairs = false;
    if use_gpu
        && (n_vir * n_vir).saturating_mul(n_aux_eff) >= 64 * 64 * 64
        && calchem_cuda::is_cuda_available()
        && need_gpu_bytes <= calchem_cuda::resolve_gpu_memory_limit().saturating_sub(64usize << 20)
    {
        let mut flat_b = Vec::with_capacity(total_b_elems);
        for (_, _, ref blk) in &blocks {
            flat_b.extend_from_slice(blk);
        }
        if let (Some(d_b), Some(d_k)) = (
            calchem_cuda::linalg::GpuBuf::upload_f64(&flat_b),
            calchem_cuda::linalg::GpuBuf::alloc_f64(n_vir * n_vir),
        ) {
            let mut ok = true;
            for i_abs in 0..n_act {
                for j_abs in i_abs..n_act {
                    let rc = calchem_cuda::linalg::cublas_dgemm_dev(
                        n_vir,
                        n_vir,
                        n_aux_eff,
                        1.0,
                        &d_b,
                        i_abs * stride_i,
                        false,
                        &d_b,
                        j_abs * stride_i,
                        true,
                        0.0,
                        &d_k,
                        0,
                    );
                    if !matches!(rc, Ok(true)) || !d_k.download_f64(&mut k_mat) {
                        ok = false;
                        break;
                    }
                    gpu_k.fetch_add(1, Ordering::Relaxed);
                    let e_ij = eps_occ[i_abs] + eps_occ[j_abs];
                    let fac = if i_abs == j_abs { 1.0 } else { 2.0 };
                    let mut pair_os = 0.0f64;
                    let mut pair_ss = 0.0f64;
                    for a in 0..n_vir {
                        let e_ija = e_ij - eps_vir[a];
                        let row_a = a * n_vir;
                        for b in 0..n_vir {
                            let denom = e_ija - eps_vir[b];
                            let iajb = k_mat[row_a + b];
                            let ibja = k_mat[b * n_vir + a];
                            pair_os += (iajb * iajb) / denom;
                            pair_ss += (iajb * (iajb - ibja)) / denom;
                        }
                    }
                    e_os += fac * pair_os;
                    e_ss += fac * pair_ss;
                }
                if !ok {
                    break;
                }
            }
            if ok {
                done_gpu_pairs = true;
            } else {
                e_os = 0.0;
                e_ss = 0.0;
                gpu_fb.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    if !done_gpu_pairs {
        for bi in 0..blocks.len() {
            let (i_start, i_len, ref b_i_blk) = blocks[bi];
            for bj in bi..blocks.len() {
                let (j_start, j_len, ref b_j_blk) = blocks[bj];
                for il in 0..i_len {
                    let i_abs = i_start + il;
                    let b_i = &b_i_blk[il * stride_i..(il + 1) * stride_i];
                    let jl_start = if bi == bj { il } else { 0 };
                    for jl in jl_start..j_len {
                        let j_abs = j_start + jl;
                        let b_j = &b_j_blk[jl * stride_i..(jl + 1) * stride_i];
                        matmul_nt_maybe_gpu(
                            n_vir,
                            n_vir,
                            n_aux_eff,
                            b_i,
                            b_j,
                            &mut k_mat,
                            use_gpu,
                            &gpu_k,
                            &gpu_fb,
                        )?;
                        let e_ij = eps_occ[i_abs] + eps_occ[j_abs];
                        let fac = if i_abs == j_abs { 1.0 } else { 2.0 };
                        let mut pair_os = 0.0f64;
                        let mut pair_ss = 0.0f64;
                        for a in 0..n_vir {
                            let e_ija = e_ij - eps_vir[a];
                            let row_a = a * n_vir;
                            for b in 0..n_vir {
                                let denom = e_ija - eps_vir[b];
                                let iajb = k_mat[row_a + b];
                                let ibja = k_mat[b * n_vir + a];
                                pair_os += (iajb * iajb) / denom;
                                pair_ss += (iajb * (iajb - ibja)) / denom;
                            }
                        }
                        e_os += fac * pair_os;
                        e_ss += fac * pair_ss;
                    }
                }
            }
        }
    }

    let e_mp2 = e_os + e_ss;
    let e_scs_mp2 = SCS_OS_SCALE * e_os + SCS_SS_SCALE * e_ss;

    Ok(RiMp2Result {
        e_mp2,
        e_os,
        e_ss,
        e_aa: 0.5 * e_ss,
        e_bb: 0.5 * e_ss,
        e_scs_mp2,
        n_core,
        n_aux_cart,
        n_aux_eff,
        aux_basis_name,
        gpu_kernel_invocations: gpu_k.load(Ordering::Relaxed),
        gpu_fallback_invocations: gpu_fb.load(Ordering::Relaxed),
    })
}

/// Evaluates open-shell `RI-UMP2` and Grimme `SCS-UMP2` correlation energies.
#[allow(clippy::too_many_arguments)]
pub fn ri_ump2(
    mol: &Molecule,
    primary: &BasisSet,
    mo_coeffs_a: &Matrix2D,
    mo_energies_a: &[f64],
    n_occ_a: usize,
    mo_coeffs_b: &Matrix2D,
    mo_energies_b: &[f64],
    n_occ_b: usize,
    frozen_core: bool,
    use_gpu: bool,
) -> Result<RiMp2Result, CalcError> {
    ri_ump2_with_df_jk(
        mol,
        primary,
        mo_coeffs_a,
        mo_energies_a,
        n_occ_a,
        mo_coeffs_b,
        mo_energies_b,
        n_occ_b,
        frozen_core,
        use_gpu,
        None,
    )
}

/// Evaluates open-shell `RI-UMP2` and Grimme `SCS-UMP2`, optionally reusing a precomputed
/// [`DfJkEngine`] decomposed 3-center tensor from `--df-scf` / `--rijk`.
#[allow(clippy::too_many_arguments)]
pub fn ri_ump2_with_df_jk(
    mol: &Molecule,
    primary: &BasisSet,
    mo_coeffs_a: &Matrix2D,
    mo_energies_a: &[f64],
    n_occ_a: usize,
    mo_coeffs_b: &Matrix2D,
    mo_energies_b: &[f64],
    n_occ_b: usize,
    frozen_core: bool,
    use_gpu: bool,
    shared_df_jk: Option<&DfJkEngine>,
) -> Result<RiMp2Result, CalcError> {
    let n_ao = primary.n_ao;
    let n_mo = mo_coeffs_a.cols;
    let n_core = if frozen_core {
        default_frozen_core_orbitals(mol, primary)
            .min(n_occ_a.saturating_sub(1))
            .min(n_occ_b.saturating_sub(1))
    } else {
        0
    };
    let n_act_a = n_occ_a.saturating_sub(n_core);
    let n_act_b = n_occ_b.saturating_sub(n_core);
    let n_vir_a = n_mo - n_occ_a;
    let n_vir_b = n_mo - n_occ_b;

    let gpu_k = AtomicUsize::new(0);
    let gpu_fb = AtomicUsize::new(0);

    let (n_aux_cart, n_aux_eff, aux_basis_name, b_a, b_b) = if let Some(df) = shared_df_jk {
        let build_spin_df = |coeffs: &Matrix2D, n_occ: usize, n_act: usize, n_vir: usize| -> Result<Vec<f64>, CalcError> {
            if n_act == 0 || n_vir == 0 {
                return Ok(Vec::new());
            }
            let mut c_occ = vec![0.0f64; n_ao * n_act];
            let mut c_vir = vec![0.0f64; n_ao * n_vir];
            for mu in 0..n_ao {
                for i in 0..n_act {
                    c_occ[mu * n_act + i] = coeffs.get(mu, n_core + i);
                }
                for a in 0..n_vir {
                    c_vir[mu * n_vir + a] = coeffs.get(mu, n_occ + a);
                }
            }
            df.transform_mo_block(&c_occ, n_act, &c_vir, n_vir, &gpu_k, &gpu_fb)
        };
        let ba = build_spin_df(mo_coeffs_a, n_occ_a, n_act_a, n_vir_a)?;
        let bb = build_spin_df(mo_coeffs_b, n_occ_b, n_act_b, n_vir_b)?;
        (df.aux_basis.n_aux, df.n_aux_eff, df.aux_basis.name.clone(), ba, bb)
    } else {
        let aux = AuxiliaryBasisSet::build_def2_rifit_for_primary(mol, primary);
        let (m_inv_sqrt, n_aux_eff) = build_spherical_metric_inv_sqrt(&aux, 1e-12)?;
        let pairs = active_shell_pairs(primary);

        let build_spin_b = |coeffs: &Matrix2D, n_occ: usize, n_act: usize, n_vir: usize| -> Result<Vec<f64>, CalcError> {
            if n_act == 0 || n_vir == 0 {
                return Ok(Vec::new());
            }
            let mut c_occ = vec![0.0f64; n_ao * n_act];
            let mut c_vir = vec![0.0f64; n_ao * n_vir];
            for mu in 0..n_ao {
                for i in 0..n_act {
                    c_occ[mu * n_act + i] = coeffs.get(mu, n_core + i);
                }
                for a in 0..n_vir {
                    c_vir[mu * n_vir + a] = coeffs.get(mu, n_occ + a);
                }
            }
            build_b_occ_block(
                primary,
                &aux,
                &m_inv_sqrt,
                n_aux_eff,
                &c_occ,
                n_act,
                &c_vir,
                n_vir,
                &pairs,
                use_gpu,
                &gpu_k,
                &gpu_fb,
            )
        };
        let ba = build_spin_b(mo_coeffs_a, n_occ_a, n_act_a, n_vir_a)?;
        let bb = build_spin_b(mo_coeffs_b, n_occ_b, n_act_b, n_vir_b)?;
        (aux.n_aux, n_aux_eff, aux.name, ba, bb)
    };

    let eps_oa = &mo_energies_a[n_core..n_occ_a];
    let eps_va = &mo_energies_a[n_occ_a..n_mo];
    let eps_ob = &mo_energies_b[n_core..n_occ_b];
    let eps_vb = &mo_energies_b[n_occ_b..n_mo];

    let same_spin = |b: &[f64], n_act: usize, n_vir: usize, eo: &[f64], ev: &[f64]| -> Result<f64, CalcError> {
        let mut e = 0.0f64;
        if n_act < 2 || n_vir == 0 {
            return Ok(0.0);
        }
        let stride = n_vir * n_aux_eff;
        let mut k_mat = vec![0.0f64; n_vir * n_vir];
        for i in 0..n_act {
            let bi = &b[i * stride..(i + 1) * stride];
            for j in (i + 1)..n_act {
                let bj = &b[j * stride..(j + 1) * stride];
                matmul_nt_maybe_gpu(
                    n_vir,
                    n_vir,
                    n_aux_eff,
                    bi,
                    bj,
                    &mut k_mat,
                    use_gpu,
                    &gpu_k,
                    &gpu_fb,
                )?;
                let e_ij = eo[i] + eo[j];
                let mut pair_e = 0.0f64;
                for a in 0..n_vir {
                    let e_ija = e_ij - ev[a];
                    let row_a = a * n_vir;
                    for b_idx in 0..n_vir {
                        let diff = k_mat[row_a + b_idx] - k_mat[b_idx * n_vir + a];
                        pair_e += 0.5 * (diff * diff) / (e_ija - ev[b_idx]);
                    }
                }
                e += pair_e;
            }
        }
        Ok(e)
    };

    let e_aa = same_spin(&b_a, n_act_a, n_vir_a, eps_oa, eps_va)?;
    let e_bb = same_spin(&b_b, n_act_b, n_vir_b, eps_ob, eps_vb)?;

    let mut e_ab = 0.0f64;
    if n_act_a > 0 && n_act_b > 0 && n_vir_a > 0 && n_vir_b > 0 {
        let sa = n_vir_a * n_aux_eff;
        let sb = n_vir_b * n_aux_eff;
        let mut k_mat = vec![0.0f64; n_vir_a * n_vir_b];
        for i in 0..n_act_a {
            let bi = &b_a[i * sa..(i + 1) * sa];
            for j in 0..n_act_b {
                let bj = &b_b[j * sb..(j + 1) * sb];
                matmul_nt_maybe_gpu(
                    n_vir_a,
                    n_vir_b,
                    n_aux_eff,
                    bi,
                    bj,
                    &mut k_mat,
                    use_gpu,
                    &gpu_k,
                    &gpu_fb,
                )?;
                let e_ij = eps_oa[i] + eps_ob[j];
                let mut pair_e = 0.0f64;
                for a in 0..n_vir_a {
                    let e_ija = e_ij - eps_va[a];
                    let row_a = a * n_vir_b;
                    for b_idx in 0..n_vir_b {
                        let v = k_mat[row_a + b_idx];
                        pair_e += (v * v) / (e_ija - eps_vb[b_idx]);
                    }
                }
                e_ab += pair_e;
            }
        }
    }

    let e_ss = e_aa + e_bb;
    let e_os = e_ab;
    let e_mp2 = e_os + e_ss;
    let e_scs_mp2 = SCS_OS_SCALE * e_os + SCS_SS_SCALE * e_ss;

    Ok(RiMp2Result {
        e_mp2,
        e_os,
        e_ss,
        e_aa,
        e_bb,
        e_scs_mp2,
        n_core,
        n_aux_cart,
        n_aux_eff,
        aux_basis_name,
        gpu_kernel_invocations: gpu_k.load(Ordering::Relaxed),
        gpu_fallback_invocations: gpu_fb.load(Ordering::Relaxed),
    })
}
