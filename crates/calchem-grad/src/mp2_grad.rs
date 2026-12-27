//! Closed-shell analytical nuclear gradients for `RI-MP2`, `SCS-MP2`, and
//! double-hybrid functionals (`B2PLYP`, `B2PLYP-D3BJ`, `B2PLYP-D4`, `ωB2PLYP`),
//! supporting both Frozen-Core and Full-Core correlation spaces.
//!
//! Computes:
//! 1. Unrelaxed MP2 difference density $P^{(2)}$, non-separable 3-center density $c_{ia}^P$,
//!    and 2-center auxiliary metric density $\gamma_{PQ}$;
//! 2. Orbital Lagrangian $L_{ia}$ (including $P^{(2)}$ Fock response and optional DFT $f_{\text{xc}}$);
//! 3. Single-RHS preconditioned CG Z-vector solver $A Z = -L$;
//! 4. Exact relaxed density $P_{\text{rel}} = P^{(2)} + P_Z$ and energy-weighted density $W^{(2)}$;
//! 5. 1e/2e/XC skeleton contractions + 3c/2c RI-C auxiliary basis nuclear derivative contractions.

use calchem_basis::spherical::shell_cart_to_sph;
use calchem_basis::{BasisSet, ShellType};
use calchem_dft::{
    xc_nuclear_gradient_with_gpu, FxcKernel, MolecularGrid, XcFunctional,
};
use calchem_int::density_fitting::{
    compute_2center_coulomb_metric, contract_2c_metric_gradient_matrix, contract_3c_gradient_dense,
    project_aux_metric_to_spherical, shell_3center_block_into, AuxiliaryBasisSet,
};
use calchem_int::screening::shell_pair_bounds;
use calchem_int::{DirectFockEngine, RiJEngine};
use calchem_model::{CalcError, Molecule, ScfOptions, ScfWavefunction};
use calchem_tensor::{eigh_symmetric, gemm_nn_into, gemm_nt_into, Matrix2D};
use rayon::prelude::*;

use crate::derivatives::one_electron_derivative;
use crate::{check_geometry, GradientResult};

/// Parameters specifying the MP2 / double-hybrid correlation gradient.
#[derive(Debug, Clone, Copy)]
pub struct RiMp2GradParams {
    /// Overall MP2 correlation scaling factor (`1.0` for RI-MP2/SCS-MP2, `0.27` for B2PLYP/wB2PLYP).
    pub c_pt2: f64,
    /// Opposite-spin scaling factor (`1.0` for standard MP2/DH, `6/5` for SCS-MP2).
    pub c_os: f64,
    /// Same-spin scaling factor (`1.0` for standard MP2/DH, `1/3` for SCS-MP2).
    pub c_ss: f64,
    /// Number of frozen core spatial orbitals (`0` for Full-Core).
    pub n_core: usize,
    /// Whether to use CUDA cuBLAS GEMMs when available.
    pub use_gpu: bool,
    /// Optional DFT reference functional for double-hybrids (`B2PLYP` / `ωB2PLYP`).
    pub ref_xc: Option<XcFunctional>,
}

/// Builds `M = V_sph^{-1/2} * T_aux^T` of shape `(n_eff, n_cart)` in row-major order.
fn build_spherical_metric_inv_sqrt(
    aux: &AuxiliaryBasisSet,
    eig_thresh: f64,
) -> Result<(Vec<f64>, usize), CalcError> {
    let n_cart = aux.n_aux;
    let v_cart = compute_2center_coulomb_metric(aux);
    let v_sph = project_aux_metric_to_spherical(aux, &v_cart);
    let n_sph = v_sph.rows;

    let eig = eigh_symmetric(&v_sph)?;
    let mut kept = Vec::with_capacity(n_sph);
    for (k, &ev) in eig.eigenvalues.iter().enumerate() {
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

    let mut v_inv_sqrt = vec![0.0f64; n_eff * n_sph];
    for (r, &(k, inv_s)) in kept.iter().enumerate() {
        for c in 0..n_sph {
            v_inv_sqrt[r * n_sph + c] = inv_s * eig.eigenvectors.get(c, k);
        }
    }

    let (_, _, d_blk) = shell_cart_to_sph(ShellType::D);
    let (_, _, f_blk) = shell_cart_to_sph(ShellType::F);
    let (_, _, g_blk) = shell_cart_to_sph(ShellType::G);
    let mut sph_offsets = Vec::with_capacity(aux.shells.len());
    let mut off = 0usize;
    for sh in &aux.shells {
        sph_offsets.push(off);
        off += match sh.shell_type {
            ShellType::S => 1,
            ShellType::P => 3,
            ShellType::D => 5,
            ShellType::F => 7,
            ShellType::G => 9,
        };
    }

    let mut m_mat = vec![0.0f64; n_eff * n_cart];
    for (sh_idx, sh) in aux.shells.iter().enumerate() {
        let c_off = sh.ao_offset;
        let s_off = sph_offsets[sh_idx];
        match sh.shell_type {
            ShellType::S => {
                for r in 0..n_eff {
                    m_mat[r * n_cart + c_off] = v_inv_sqrt[r * n_sph + s_off];
                }
            }
            ShellType::P => {
                for r in 0..n_eff {
                    for k in 0..3 {
                        m_mat[r * n_cart + c_off + k] = v_inv_sqrt[r * n_sph + s_off + k];
                    }
                }
            }
            ShellType::D => {
                for r in 0..n_eff {
                    for cf in 0..6 {
                        let mut sum = 0.0;
                        for sf in 0..5 {
                            sum += v_inv_sqrt[r * n_sph + s_off + sf] * d_blk[cf * 5 + sf];
                        }
                        m_mat[r * n_cart + c_off + cf] = sum;
                    }
                }
            }
            ShellType::F => {
                for r in 0..n_eff {
                    for cf in 0..10 {
                        let mut sum = 0.0;
                        for sf in 0..7 {
                            sum += v_inv_sqrt[r * n_sph + s_off + sf] * f_blk[cf * 7 + sf];
                        }
                        m_mat[r * n_cart + c_off + cf] = sum;
                    }
                }
            }
            ShellType::G => {
                for r in 0..n_eff {
                    for cf in 0..15 {
                        let mut sum = 0.0;
                        for sf in 0..9 {
                            sum += v_inv_sqrt[r * n_sph + s_off + sf] * g_blk[cf * 9 + sf];
                        }
                        m_mat[r * n_cart + c_off + cf] = sum;
                    }
                }
            }
        }
    }

    Ok((m_mat, n_eff))
}

#[inline]
fn gemm_tn(r_a: usize, c_a: usize, c_b: usize, a: &[f64], b: &[f64], out: &mut [f64]) {
    if r_a == 0 || c_a == 0 || c_b == 0 {
        out.fill(0.0);
        return;
    }
    let mut a_t = vec![0.0f64; c_a * r_a];
    for r in 0..r_a {
        let row = &a[r * c_a..(r + 1) * c_a];
        for c in 0..c_a {
            a_t[c * r_a + r] = row[c];
        }
    }
    gemm_nn_into(c_a, c_b, r_a, &a_t, b, out);
}

#[inline]
fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Evaluates the closed-shell `RI-MP2` / `SCS-MP2` / double-hybrid (`B2PLYP`, `ωB2PLYP`)
/// analytical nuclear gradient using exact Z-vector orbital relaxation.
///
/// The caller provides the converged reference SCF wavefunction `wf` (RHF for RI-MP2/SCS-MP2,
/// or RKS for B2PLYP/ωB2PLYP) and the corresponding reference gradient `ref_grad` (excluding
/// post-SCF empirical dispersion/gCP which are added by the caller).
#[allow(clippy::too_many_arguments)]
pub fn ri_mp2_gradient_closed_shell(
    mol: &Molecule,
    basis: &BasisSet,
    wf: &ScfWavefunction,
    scf_opts: &ScfOptions,
    grid: Option<&MolecularGrid>,
    ref_grad: &[[f64; 3]],
    params: RiMp2GradParams,
) -> Result<GradientResult, CalcError> {
    check_geometry(mol, basis)?;
    let n_atoms = mol.atoms.len();
    let n_ao = basis.n_ao;
    let n_mo = wf.n_mo;
    let stride = wf.mo_row_stride().ok_or_else(|| {
        CalcError::InvalidMolecule("Wavefunction MO coefficient buffer has inconsistent stride".into())
    })?;
    let (n_occ, n_beta) = basis.validate_rhf_valence(mol)?;
    if n_occ != n_beta || n_mo < n_occ {
        return Err(CalcError::UnsupportedMethod(
            "RI-MP2 analytic gradient currently requires closed-shell RHF/RKS references".into(),
        ));
    }
    let n_core = params.n_core;
    if n_core >= n_occ {
        return Err(CalcError::InvalidMolecule(format!(
            "Frozen core count ({n_core}) must be strictly less than n_occ ({n_occ})"
        )));
    }
    let n_act = n_occ - n_core;
    let n_virt = n_mo - n_occ;
    if n_virt == 0 || n_act == 0 || params.c_pt2.abs() < 1e-18 {
        return Ok(GradientResult {
            gradient: ref_grad.to_vec(),
            gpu_kernel_invocations: 0,
            gpu_fallback_invocations: 0,
        });
    }

    let mut gpu_k = 0usize;
    let mut gpu_fb = 0usize;

    let aux = AuxiliaryBasisSet::build_def2_rifit_for_primary(mol, basis);
    let n_cart = aux.n_aux;
    let (m_mat, n_eff) = build_spherical_metric_inv_sqrt(&aux, 1e-10)?;

    // Pack C (n_ao x n_mo), C_occ (n_ao x n_occ), C_virt (n_ao x n_virt).
    let mut c_full = vec![0.0f64; n_ao * n_mo];
    let mut c_occ = vec![0.0f64; n_ao * n_occ];
    let mut c_virt = vec![0.0f64; n_ao * n_virt];
    for mu in 0..n_ao {
        let src = &wf.mo_coefficients[mu * stride..mu * stride + n_mo];
        c_full[mu * n_mo..(mu + 1) * n_mo].copy_from_slice(src);
        c_occ[mu * n_occ..(mu + 1) * n_occ].copy_from_slice(&src[..n_occ]);
        c_virt[mu * n_virt..(mu + 1) * n_virt].copy_from_slice(&src[n_occ..n_mo]);
    }
    let eps = &wf.mo_energies[..n_mo];

    // 1. Build 3-center RI-C integrals in orthonormalized spherical basis:
    //    b_all[q * (n_occ * n_mo) + i * n_mo + p] = sum_P M[q, P] * (P | i p)
    let bounds = shell_pair_bounds(basis);
    let n_shells = basis.shells.len();
    let n_occ_mo = n_occ * n_mo;
    let mut b_all = vec![0.0f64; n_eff * n_occ_mo];

    // Accumulate (P | i p) in chunks of auxiliary shells to keep memory bounded.
    let mut t_p_ip = vec![0.0f64; n_cart * n_occ_mo];
    let n_aux_sh = aux.shells.len();
    let chunks: Vec<Vec<f64>> = (0..n_aux_sh)
        .into_par_iter()
        .map(|p_idx| {
            let p_sh = &aux.shells[p_idx];
            let n_p = p_sh.components().len();
            let mut ao_buf = vec![0.0f64; n_p * n_ao * n_ao];
            let mut blk = Vec::new();
            for i_idx in 0..n_shells {
                let i_sh = &basis.shells[i_idx];
                let ni = i_sh.components().len();
                for j_idx in 0..=i_idx {
                    if bounds[i_idx * n_shells + j_idx] < 1e-12 {
                        continue;
                    }
                    let j_sh = &basis.shells[j_idx];
                    let nj = j_sh.components().len();
                    shell_3center_block_into(p_sh, i_sh, j_sh, &mut blk);
                    for pf in 0..n_p {
                        let mat = &mut ao_buf[pf * n_ao * n_ao..(pf + 1) * n_ao * n_ao];
                        for ii in 0..ni {
                            let mu = i_sh.ao_offset + ii;
                            for jj in 0..nj {
                                let nu = j_sh.ao_offset + jj;
                                let v = blk[(pf * ni + ii) * nj + jj];
                                mat[mu * n_ao + nu] = v;
                                mat[nu * n_ao + mu] = v;
                            }
                        }
                    }
                }
            }
            let mut ip_buf = vec![0.0f64; n_p * n_occ_mo];
            let mut tmp = vec![0.0f64; n_ao * n_mo];
            for pf in 0..n_p {
                let mat = &ao_buf[pf * n_ao * n_ao..(pf + 1) * n_ao * n_ao];
                gemm_nn_into(n_ao, n_mo, n_ao, mat, &c_full, &mut tmp);
                let dst = &mut ip_buf[pf * n_occ_mo..(pf + 1) * n_occ_mo];
                gemm_tn(n_ao, n_occ, n_mo, &c_occ, &tmp, dst);
            }
            ip_buf
        })
        .collect();
    for (p_idx, p_sh) in aux.shells.iter().enumerate() {
        let p_off = p_sh.ao_offset;
        let len = chunks[p_idx].len();
        t_p_ip[p_off * n_occ_mo..p_off * n_occ_mo + len].copy_from_slice(&chunks[p_idx]);
    }
    drop(chunks);

    // Transform P -> Q: b_all = M (n_eff x n_cart) * t_p_ip (n_cart x n_occ_mo)
    gemm_nn_into(n_eff, n_occ_mo, n_cart, &m_mat, &t_p_ip, &mut b_all);
    drop(t_p_ip);

    // Extract b_ov of shape (n_act * n_virt, n_eff) row-major for fast GEMMs.
    let n_av = n_act * n_virt;
    let mut b_ov = vec![0.0f64; n_av * n_eff];
    for q in 0..n_eff {
        let q_off = q * n_occ_mo;
        for i in 0..n_act {
            let io = n_core + i;
            let src = &b_all[q_off + io * n_mo + n_occ..q_off + io * n_mo + n_mo];
            for a in 0..n_virt {
                b_ov[(i * n_virt + a) * n_eff + q] = src[a];
            }
        }
    }

    // 2. Build non-separable 3-center density d_{ia}^Q = 2 sum_{jb} T_{ij}^{ab} B_{jb}^Q
    //    and unrelaxed MP2 densities P^(2)_{ab}, P^(2)_{ij}.
    let mut d_ov = vec![0.0f64; n_av * n_eff];
    let mut p2_vv = vec![0.0f64; n_virt * n_virt];
    let mut p2_oo = vec![0.0f64; n_act * n_act];
    let vv = n_virt * n_virt;

    // Parallel over active occupied i to keep memory usage tiny: O(n_act * n_virt^2) per thread.
    let i_contribs: Vec<(Vec<f64>, Vec<f64>, Vec<f64>)> = (0..n_act)
        .into_par_iter()
        .map(|i| {
            let ei = eps[n_core + i];
            let mut di_ov = vec![0.0f64; n_virt * n_eff];
            let mut pvv_loc = vec![0.0f64; vv];
            let mut poo_loc = vec![0.0f64; n_act];
            let mut k_ij = vec![0.0f64; vv];
            let mut t_ij = vec![0.0f64; vv];
            let mut t_sc = vec![0.0f64; vv];
            let bi = &b_ov[i * n_virt * n_eff..(i + 1) * n_virt * n_eff];
            for j in 0..n_act {
                let ej = eps[n_core + j];
                let bj = &b_ov[j * n_virt * n_eff..(j + 1) * n_virt * n_eff];
                gemm_nt_into(n_virt, n_virt, n_eff, bi, bj, &mut k_ij);
                for a in 0..n_virt {
                    let ea = eps[n_occ + a];
                    for b in 0..n_virt {
                        let eb = eps[n_occ + b];
                        let denom = ea + eb - ei - ej;
                        t_ij[a * n_virt + b] = -k_ij[a * n_virt + b] / denom;
                    }
                }
                for a in 0..n_virt {
                    for b in 0..n_virt {
                        let tab = t_ij[a * n_virt + b];
                        let tba = t_ij[b * n_virt + a];
                        t_sc[a * n_virt + b] =
                            params.c_pt2 * (params.c_os * tab + params.c_ss * (tab - tba));
                    }
                }
                // d_{ia}^Q += 4 * sum_b T_{ij}^{ab} B_{jb}^Q = dE^(2)/dB_{ia}^Q
                for a in 0..n_virt {
                    let dst = &mut di_ov[a * n_eff..(a + 1) * n_eff];
                    for b in 0..n_virt {
                        let fac = 4.0 * t_sc[a * n_virt + b];
                        if fac != 0.0 {
                            let src = &bj[b * n_eff..(b + 1) * n_eff];
                            for q in 0..n_eff {
                                dst[q] += fac * src[q];
                            }
                        }
                    }
                }
                // P^(2)_{ac} += 2 * sum_b T_{ij}^{ab} t_{ij}^{cb}
                for a in 0..n_virt {
                    for c in 0..n_virt {
                        let mut acc = 0.0;
                        for b in 0..n_virt {
                            acc += t_sc[a * n_virt + b] * t_ij[c * n_virt + b];
                        }
                        pvv_loc[a * n_virt + c] += 2.0 * acc;
                    }
                }
                // For P^(2)_{ik} = -2 * sum_{jab} T_{ij}^{ab} t_{kj}^{ab}
                // Here we need t_{kj}^{ab} = -K_{kj}^{ab}/denom; reuse below using k_ij!
                let mut diag_ik = 0.0;
                for idx in 0..vv {
                    diag_ik += t_sc[idx] * t_ij[idx];
                }
                poo_loc[i] -= 2.0 * diag_ik;
            }
            (di_ov, pvv_loc, poo_loc)
        })
        .collect();

    for (i, (di, pvv_l, _)) in i_contribs.iter().enumerate() {
        d_ov[i * n_virt * n_eff..(i + 1) * n_virt * n_eff].copy_from_slice(di);
        for idx in 0..vv {
            p2_vv[idx] += pvv_l[idx];
        }
    }
    drop(i_contribs);

    // Off-diagonal + diagonal P^(2)_{ik} = -2 * sum_{jab} T_{ij}^{ab} t_{kj}^{ab}
    for i in 0..n_act {
        let ei = eps[n_core + i];
        let bi = &b_ov[i * n_virt * n_eff..(i + 1) * n_virt * n_eff];
        for j in 0..n_act {
            let ej = eps[n_core + j];
            let bj = &b_ov[j * n_virt * n_eff..(j + 1) * n_virt * n_eff];
            let mut k_ij = vec![0.0f64; vv];
            gemm_nt_into(n_virt, n_virt, n_eff, bi, bj, &mut k_ij);
            let mut t_ij = vec![0.0f64; vv];
            let mut t_sc = vec![0.0f64; vv];
            for a in 0..n_virt {
                for b in 0..n_virt {
                    let denom = eps[n_occ + a] + eps[n_occ + b] - ei - ej;
                    t_ij[a * n_virt + b] = -k_ij[a * n_virt + b] / denom;
                }
            }
            for a in 0..n_virt {
                for b in 0..n_virt {
                    let tab = t_ij[a * n_virt + b];
                    let tba = t_ij[b * n_virt + a];
                    t_sc[a * n_virt + b] =
                        params.c_pt2 * (params.c_os * tab + params.c_ss * (tab - tba));
                }
            }
            for k in 0..n_act {
                let ek = eps[n_core + k];
                let bk = &b_ov[k * n_virt * n_eff..(k + 1) * n_virt * n_eff];
                let mut k_kj = vec![0.0f64; vv];
                gemm_nt_into(n_virt, n_virt, n_eff, bk, bj, &mut k_kj);
                let mut acc = 0.0;
                for a in 0..n_virt {
                    for b in 0..n_virt {
                        let denom = eps[n_occ + a] + eps[n_occ + b] - ek - ej;
                        let tkj = -k_kj[a * n_virt + b] / denom;
                        acc += t_sc[a * n_virt + b] * tkj;
                    }
                }
                p2_oo[i * n_act + k] -= 2.0 * acc;
            }
        }
    }

    // 3. Intermediate contractions I^{(I)}_{p, i} and I^{(II)}_{p, a}:
    //    I^{(I)}_{p, i} = sum_{a, Q} d_{ia}^Q B_{pa}^Q  (for p = 0..n_mo, i = 0..n_act)
    //    I^{(II)}_{p, a} = sum_{i, Q} d_{ia}^Q B_{ip}^Q (for p = 0..n_mo, a = 0..n_virt)
    // Note: B_{ip}^Q is in b_all[q * n_occ_mo + i * n_mo + p].
    let mut i1 = vec![0.0f64; n_mo * n_act];
    let mut i2 = vec![0.0f64; n_mo * n_virt];
    for q in 0..n_eff {
        let q_off = q * n_occ_mo;
        for i in 0..n_act {
            let io = n_core + i;
            for a in 0..n_virt {
                let d_qia = d_ov[(i * n_virt + a) * n_eff + q];
                if d_qia == 0.0 {
                    continue;
                }
                // I^{(II)}_{p, a} += d_{ia}^Q * B_{i, p}^Q
                let row_ip = &b_all[q_off + io * n_mo..q_off + (io + 1) * n_mo];
                for p in 0..n_mo {
                    i2[p * n_virt + a] += d_qia * row_ip[p];
                }
            }
        }
    }
    // I^{(I)}_{p, i} = sum_{a, Q} d_{ia}^Q B_{pa}^Q:
    // Use AO->MO symmetry: B_{pa}^Q = B_{ap}^Q. For p = occ (0..n_occ), use b_all directly;
    // for p = virt (n_occ..n_mo), compute B_{vv} from ao? Wait: we only need I^{(I)}_{p, i} for:
    //   - p in 0..n_core (frozen core P^(2)_{ci})
    //   - p in n_occ..n_mo (Lagrangian L_{ia} = I^{(I)}_{a,i} - I^{(II)}_{i,a} and W^(2)_{ab}).
    // Compute B_{pa}^Q for p = n_occ..n_mo on the fly per aux shell? Better: build B_{p,a}^Q once
    // if small, OR compute I^{(I)}_{a, i} = sum_{j,b,Q} 2 T_{ij}^{ab} B_{jb}^Q? No, B_{ab}^Q is (vv).
    // Build full B_{vv} (n_eff, n_virt * n_virt) only when needed? Here we already have c_p_mn!
    // Even cleaner: compute full B_{Q, mu, nu} -> contract directly for I^{(I)}!
    let mut b_q_vv = vec![0.0f64; n_eff * n_virt * n_virt];
    let mut t_p_vv = vec![0.0f64; n_cart * n_virt * n_virt];
    let vv_chunks: Vec<Vec<f64>> = (0..n_aux_sh)
        .into_par_iter()
        .map(|p_idx| {
            let p_sh = &aux.shells[p_idx];
            let n_p = p_sh.components().len();
            let mut ao_buf = vec![0.0f64; n_p * n_ao * n_ao];
            let mut blk = Vec::new();
            for i_idx in 0..n_shells {
                let i_sh = &basis.shells[i_idx];
                let ni = i_sh.components().len();
                for j_idx in 0..=i_idx {
                    if bounds[i_idx * n_shells + j_idx] < 1e-12 {
                        continue;
                    }
                    let j_sh = &basis.shells[j_idx];
                    let nj = j_sh.components().len();
                    shell_3center_block_into(p_sh, i_sh, j_sh, &mut blk);
                    for pf in 0..n_p {
                        let mat = &mut ao_buf[pf * n_ao * n_ao..(pf + 1) * n_ao * n_ao];
                        for ii in 0..ni {
                            let mu = i_sh.ao_offset + ii;
                            for jj in 0..nj {
                                let nu = j_sh.ao_offset + jj;
                                let v = blk[(pf * ni + ii) * nj + jj];
                                mat[mu * n_ao + nu] = v;
                                mat[nu * n_ao + mu] = v;
                            }
                        }
                    }
                }
            }
            let mut vv_buf = vec![0.0f64; n_p * vv];
            let mut tmp = vec![0.0f64; n_ao * n_virt];
            for pf in 0..n_p {
                let mat = &ao_buf[pf * n_ao * n_ao..(pf + 1) * n_ao * n_ao];
                gemm_nn_into(n_ao, n_virt, n_ao, mat, &c_virt, &mut tmp);
                let dst = &mut vv_buf[pf * vv..(pf + 1) * vv];
                gemm_tn(n_ao, n_virt, n_virt, &c_virt, &tmp, dst);
            }
            vv_buf
        })
        .collect();
    for (p_idx, p_sh) in aux.shells.iter().enumerate() {
        let p_off = p_sh.ao_offset;
        let len = vv_chunks[p_idx].len();
        t_p_vv[p_off * vv..p_off * vv + len].copy_from_slice(&vv_chunks[p_idx]);
    }
    drop(vv_chunks);
    gemm_nn_into(n_eff, vv, n_cart, &m_mat, &t_p_vv, &mut b_q_vv);
    drop(t_p_vv);

    for q in 0..n_eff {
        let q_ov = q * n_occ_mo;
        let q_vv = q * vv;
        for i in 0..n_act {
            for a in 0..n_virt {
                let d_qia = d_ov[(i * n_virt + a) * n_eff + q];
                if d_qia == 0.0 {
                    continue;
                }
                // Occupied p in 0..n_occ: B_{p, a}^Q
                for p in 0..n_occ {
                    i1[p * n_act + i] += d_qia * b_all[q_ov + p * n_mo + n_occ + a];
                }
                // Virtual p in n_occ..n_mo: B_{p-n_occ, a}^Q
                for pv in 0..n_virt {
                    i1[(n_occ + pv) * n_act + i] += d_qia * b_q_vv[q_vv + pv * n_virt + a];
                }
            }
        }
    }
    drop(b_q_vv);

    // 4. Assemble unrelaxed P^(2) in full MO basis (n_mo x n_mo) and transform to AO.
    let mut p2_mo = vec![0.0f64; n_mo * n_mo];
    for i in 0..n_act {
        for j in 0..n_act {
            p2_mo[(n_core + i) * n_mo + (n_core + j)] = p2_oo[i * n_act + j];
        }
    }
    for a in 0..n_virt {
        for b in 0..n_virt {
            p2_mo[(n_occ + a) * n_mo + (n_occ + b)] = p2_vv[a * n_virt + b];
        }
    }
    // Frozen-core / active-occupied relaxation block:
    // P^(2)_{c, i} = P^(2)_{i, c} = 0.5 * I^{(I)}_{c, i} / (eps[i] - eps[c])
    for c in 0..n_core {
        for i in 0..n_act {
            let io = n_core + i;
            let val = 0.5 * i1[c * n_act + i] / (eps[io] - eps[c]);
            p2_mo[c * n_mo + io] = val;
            p2_mo[io * n_mo + c] = val;
        }
    }

    let mut p2_ao_tmp = vec![0.0f64; n_ao * n_mo];
    let mut p2_ao = vec![0.0f64; n_ao * n_ao];
    gemm_nn_into(n_ao, n_mo, n_mo, &c_full, &p2_mo, &mut p2_ao_tmp);
    gemm_nt_into(n_ao, n_ao, n_mo, &p2_ao_tmp, &c_full, &mut p2_ao);
    for r in 0..n_ao {
        for c in (r + 1)..n_ao {
            let s = 0.5 * (p2_ao[r * n_ao + c] + p2_ao[c * n_ao + r]);
            p2_ao[r * n_ao + c] = s;
            p2_ao[c * n_ao + r] = s;
        }
    }
    let p2_mat = Matrix2D {
        rows: n_ao,
        cols: n_ao,
        data: p2_ao.clone(),
    };
    let p_ref = Matrix2D {
        rows: n_ao,
        cols: n_ao,
        data: wf.density_alpha.clone(),
    };

    // 5. Build reference response operator H[M] = J[M] - 0.5 c_HF K[M] - 0.5 lr_beta K_LR[M] + 0.5 Fxc[M].
    let (c_hf, omega, lr_beta) = match params.ref_xc {
        None => (1.0, None, 0.0),
        Some(func) => {
            if let Some((a, b, w)) = func.range_separated_params() {
                (a, Some(w), b)
            } else {
                (func.exact_exchange_fraction(), None, 0.0)
            }
        }
    };
    let tight_thresh = scf_opts.conv_density.clamp(1e-12, 1e-10);
    let df_engine = DirectFockEngine::new_with_gpu(basis, tight_thresh, params.use_gpu);
    let rij_opt = if scf_opts.density_fitting {
        Some(RiJEngine::with_basis(mol, basis, params.use_gpu, scf_opts.jfit_basis)?)
    } else {
        None
    };
    let fxc_opt = match (params.ref_xc, grid) {
        (Some(func), Some(g)) => Some(FxcKernel::new_with_gpu_channels(
            basis, g, func, &p_ref, params.use_gpu, false,
        )),
        _ => None,
    };

    let apply_h = |m_list: &[Matrix2D]| -> Vec<Matrix2D> {
        let b_len = m_list.len();
        let nn = n_ao * n_ao;
        let mut out: Vec<Matrix2D> = (0..b_len).map(|_| Matrix2D::zeros(n_ao, n_ao)).collect();
        if let Some(ref rij) = rij_opt {
            let j_list = rij.build_coulomb_batch(basis, m_list);
            for b in 0..b_len {
                for idx in 0..nn {
                    out[b].data[idx] += j_list[b].data[idx];
                }
            }
        } else {
            let (j_list, _, _) = df_engine.build_tddft_response_batch(
                basis, m_list, &[], true, false, None, tight_thresh,
            );
            for b in 0..b_len {
                for idx in 0..nn {
                    out[b].data[idx] += j_list[b].data[idx];
                }
            }
        }
        if c_hf.abs() >= 1e-15 {
            let (_, k_std, _) = df_engine.build_tddft_response_batch(
                basis, m_list, &[], false, true, None, tight_thresh,
            );
            let s = -0.5 * c_hf;
            for b in 0..b_len {
                for idx in 0..nn {
                    out[b].data[idx] += s * k_std[b].data[idx];
                }
            }
        }
        if let Some(om) = omega {
            if lr_beta.abs() >= 1e-15 {
                let (_, k_lr, _) = df_engine.build_tddft_response_batch(
                    basis, m_list, &[], false, true, Some(om), tight_thresh,
                );
                let s = -0.5 * lr_beta;
                for b in 0..b_len {
                    for idx in 0..nn {
                        out[b].data[idx] += s * k_lr[b].data[idx];
                    }
                }
            }
        }
        if let Some(ref fxc) = fxc_opt {
            let vxc_list = fxc.contract_batch(m_list, false);
            for b in 0..b_len {
                for idx in 0..nn {
                    out[b].data[idx] += 0.5 * vxc_list[b].data[idx];
                }
            }
        }
        out
    };

    // 6. Build orbital Lagrangian L_{ia} (shape n_occ * n_virt) and solve Z-vector: A Z = -L.
    let hp2 = apply_h(&[p2_mat])[0].data.clone();
    let mut hp2_cv = vec![0.0f64; n_ao * n_virt];
    let mut hp2_ov = vec![0.0f64; n_occ * n_virt];
    gemm_nn_into(n_ao, n_virt, n_ao, &hp2, &c_virt, &mut hp2_cv);
    gemm_tn(n_ao, n_occ, n_virt, &c_occ, &hp2_cv, &mut hp2_ov);

    let n_ov = n_occ * n_virt;
    let mut l_vec = vec![0.0f64; n_ov];
    for i in 0..n_occ {
        for a in 0..n_virt {
            let mut val = -0.5 * i2[i * n_virt + a] + 2.0 * hp2_ov[i * n_virt + a];
            if i >= n_core {
                val += 0.5 * i1[(n_occ + a) * n_act + (i - n_core)];
            }
            l_vec[i * n_virt + a] = val;
        }
    }

    // Solve (eps_a - eps_i) Z_{ia} + 4 (C_o^T H[sym(C_o Z C_v^T)] C_v)_{ia} = -L_{ia} via PCG.
    let mut delta_eps = vec![0.0f64; n_ov];
    let mut inv_diag = vec![0.0f64; n_ov];
    for i in 0..n_occ {
        for a in 0..n_virt {
            let de = eps[n_occ + a] - eps[i];
            delta_eps[i * n_virt + a] = de;
            inv_diag[i * n_virt + a] = if de.abs() < 1e-8 { 0.0 } else { 1.0 / de };
        }
    }

    let apply_a = |v: &[f64]| -> Vec<f64> {
        let mut co_v = vec![0.0f64; n_ao * n_virt];
        let mut asym = vec![0.0f64; n_ao * n_ao];
        gemm_nn_into(n_ao, n_virt, n_occ, &c_occ, v, &mut co_v);
        gemm_nt_into(n_ao, n_ao, n_virt, &co_v, &c_virt, &mut asym);
        for r in 0..n_ao {
            for c in (r + 1)..n_ao {
                let s = 0.5 * (asym[r * n_ao + c] + asym[c * n_ao + r]);
                asym[r * n_ao + c] = s;
                asym[c * n_ao + r] = s;
            }
        }
        let h_m = apply_h(&[Matrix2D {
            rows: n_ao,
            cols: n_ao,
            data: asym,
        }]);
        let mut hcv = vec![0.0f64; n_ao * n_virt];
        let mut ov = vec![0.0f64; n_ov];
        gemm_nn_into(n_ao, n_virt, n_ao, &h_m[0].data, &c_virt, &mut hcv);
        gemm_tn(n_ao, n_occ, n_virt, &c_occ, &hcv, &mut ov);
        (0..n_ov)
            .map(|idx| delta_eps[idx] * v[idx] + 4.0 * ov[idx])
            .collect()
    };

    let mut z_vec = vec![0.0f64; n_ov];
    let mut r_vec: Vec<f64> = l_vec.iter().map(|&v| -v).collect();
    let mut pz_vec: Vec<f64> = r_vec.iter().zip(&inv_diag).map(|(&r, &d)| r * d).collect();
    let mut p_vec = pz_vec.clone();
    let mut rz_old = dot_slice(&r_vec, &pz_vec);
    let mut max_r = r_vec.iter().fold(0.0f64, |m, &v| m.max(v.abs()));
    let tol = 1e-8;
    for _iter in 1..=120 {
        if max_r <= tol {
            break;
        }
        let ap = apply_a(&p_vec);
        let p_ap = dot_slice(&p_vec, &ap);
        if !p_ap.is_finite() || p_ap.abs() < 1e-30 {
            break;
        }
        let alpha = rz_old / p_ap;
        for idx in 0..n_ov {
            z_vec[idx] += alpha * p_vec[idx];
            r_vec[idx] -= alpha * ap[idx];
            pz_vec[idx] = inv_diag[idx] * r_vec[idx];
        }
        max_r = r_vec.iter().fold(0.0f64, |m, &v| m.max(v.abs()));
        let rz_new = dot_slice(&r_vec, &pz_vec);
        let beta = if rz_old.abs() > 1e-30 {
            rz_new / rz_old
        } else {
            0.0
        };
        rz_old = rz_new;
        for idx in 0..n_ov {
            p_vec[idx] = pz_vec[idx] + beta * p_vec[idx];
        }
    }

    // 7. Build relaxed density P_rel = P^(2) + (C_o Z C_v^T + C_v Z^T C_o^T)
    //    and energy-weighted density W^(2) in MO -> AO.
    let mut p_rel_mo = p2_mo.clone();
    for i in 0..n_occ {
        for a in 0..n_virt {
            let zv = z_vec[i * n_virt + a];
            p_rel_mo[i * n_mo + n_occ + a] += zv;
            p_rel_mo[(n_occ + a) * n_mo + i] += zv;
        }
    }
    let mut pr_tmp = vec![0.0f64; n_ao * n_mo];
    let mut p_rel_ao = vec![0.0f64; n_ao * n_ao];
    gemm_nn_into(n_ao, n_mo, n_mo, &c_full, &p_rel_mo, &mut pr_tmp);
    gemm_nt_into(n_ao, n_ao, n_mo, &pr_tmp, &c_full, &mut p_rel_ao);
    for r in 0..n_ao {
        for c in (r + 1)..n_ao {
            let s = 0.5 * (p_rel_ao[r * n_ao + c] + p_rel_ao[c * n_ao + r]);
            p_rel_ao[r * n_ao + c] = s;
            p_rel_ao[c * n_ao + r] = s;
        }
    }
    let p_rel_mat = Matrix2D {
        rows: n_ao,
        cols: n_ao,
        data: p_rel_ao.clone(),
    };

    let h_prel = apply_h(std::slice::from_ref(&p_rel_mat))[0].data.clone();
    let mut hp_co = vec![0.0f64; n_ao * n_occ];
    let mut hp_oo = vec![0.0f64; n_occ * n_occ];
    let mut hp_ov = vec![0.0f64; n_occ * n_virt];
    gemm_nn_into(n_ao, n_occ, n_ao, &h_prel, &c_occ, &mut hp_co);
    gemm_tn(n_ao, n_occ, n_occ, &c_occ, &hp_co, &mut hp_oo);
    gemm_tn(n_ao, n_virt, n_occ, &c_virt, &hp_co, &mut hp_ov); // hp_ov[a * n_occ + i] = H[P_rel]_{a, i}

    let mut w2_mo = vec![0.0f64; n_mo * n_mo];
    // occ-occ block: W2_{ij} = 0.5*(eps_i+eps_j)*P2_{ij} + 2*H[P_rel]_{ij} + 0.25*(I1_{ij} + I1_{ji})
    for i in 0..n_occ {
        for j in 0..n_occ {
            let mut val = 0.5 * (eps[i] + eps[j]) * p2_mo[i * n_mo + j] + 2.0 * hp_oo[i * n_occ + j];
            if j >= n_core {
                val += 0.25 * i1[i * n_act + (j - n_core)];
            }
            if i >= n_core {
                val += 0.25 * i1[j * n_act + (i - n_core)];
            }
            w2_mo[i * n_mo + j] = val;
        }
    }
    // virt-virt block: W2_{ab} = 0.5*(eps_a+eps_b)*P2_{ab} + 0.25*(I2_{ab} + I2_{ba})
    for a in 0..n_virt {
        for b in 0..n_virt {
            let ma = n_occ + a;
            let mb = n_occ + b;
            w2_mo[ma * n_mo + mb] = 0.5 * (eps[ma] + eps[mb]) * p2_mo[ma * n_mo + mb]
                + 0.25 * (i2[ma * n_virt + b] + i2[mb * n_virt + a]);
        }
    }
    // occ-virt & virt-occ block: W2_{ia} = W2_{ai} = 0.5*(eps_i+eps_a)*P_rel_{ia} + H[P_rel]_{ia} + 0.25*(I2_{ia} + I1_{ai})
    for i in 0..n_occ {
        for a in 0..n_virt {
            let ma = n_occ + a;
            let mut val = 0.5 * (eps[i] + eps[ma]) * p_rel_mo[i * n_mo + ma]
                + hp_ov[a * n_occ + i]
                + 0.25 * i2[i * n_virt + a];
            if i >= n_core {
                val += 0.25 * i1[ma * n_act + (i - n_core)];
            }
            w2_mo[i * n_mo + ma] = val;
            w2_mo[ma * n_mo + i] = val;
        }
    }
    let mut w2_tmp = vec![0.0f64; n_ao * n_mo];
    let mut w2_ao = vec![0.0f64; n_ao * n_ao];
    gemm_nn_into(n_ao, n_mo, n_mo, &c_full, &w2_mo, &mut w2_tmp);
    gemm_nt_into(n_ao, n_ao, n_mo, &w2_tmp, &c_full, &mut w2_ao);
    for r in 0..n_ao {
        for c in (r + 1)..n_ao {
            let s = 0.5 * (w2_ao[r * n_ao + c] + w2_ao[c * n_ao + r]);
            w2_ao[r * n_ao + c] = s;
            w2_ao[c * n_ao + r] = s;
        }
    }
    let w2_mat = Matrix2D {
        rows: n_ao,
        cols: n_ao,
        data: w2_ao,
    };

    // 8. Assemble skeleton nuclear gradient contributions:
    //    g_total = g_ref + g_1e(P_rel, W2) + g_2e_cross(P_rel, P_ref) + g_xc(P_rel) + g_3c(c) + g_2c(gamma)
    let mut grad = ref_grad.to_vec();

    // Overlap Pulay term: -Tr(W2 S^x) (the Tr(P_rel h^x) term is included in scf_gradient_core FD below)
    let mut g_w2 = vec![[0.0f64; 3]; n_atoms];
    for atom_idx in 0..n_atoms {
        for axis in 0..3 {
            let (ds, _dt, _dv) = one_electron_derivative(mol, basis, atom_idx, axis);
            let mut sum = 0.0;
            for idx in 0..(n_ao * n_ao) {
                sum -= w2_mat.data[idx] * ds.data[idx];
            }
            g_w2[atom_idx][axis] = sum;
            grad[atom_idx][axis] += sum;
        }
    }

    // 1e h^x + 2e cross term: d/dP [Tr(P h^x) + E_2e^x(P)] · P_rel via exact central FD of scf_gradient_core.
    let mut p_plus = p_ref.clone();
    let mut p_minus = p_ref.clone();
    let eps_p = 1e-4;
    for idx in 0..(n_ao * n_ao) {
        p_plus.data[idx] += eps_p * p_rel_ao[idx];
        p_minus.data[idx] -= eps_p * p_rel_ao[idx];
    }
    let mut half_plus = p_plus.clone();
    let mut half_minus = p_minus.clone();
    for v in &mut half_plus.data {
        *v *= 0.5;
    }
    for v in &mut half_minus.data {
        *v *= 0.5;
    }
    let zero_w = Matrix2D::zeros(n_ao, n_ao);
    let range_sep = params.ref_xc.and_then(|f| f.range_separated_params());
    let exx_frac = params.ref_xc.map_or(1.0, |f| f.exact_exchange_fraction());
    let (g_2e_p, k_p, fb_p) = crate::scf_gradient_core(
        mol,
        basis,
        &p_plus,
        &half_plus,
        &half_plus,
        &zero_w,
        true,
        exx_frac,
        range_sep,
        wf.density_fitting,
        wf.diagnostics.jfit_basis,
        wf.use_cosx,
        wf.cosx_grid,
        params.use_gpu,
        None,
        None,
    )?;
    let (g_2e_m, k_m, fb_m) = crate::scf_gradient_core(
        mol,
        basis,
        &p_minus,
        &half_minus,
        &half_minus,
        &zero_w,
        true,
        exx_frac,
        range_sep,
        wf.density_fitting,
        wf.diagnostics.jfit_basis,
        wf.use_cosx,
        wf.cosx_grid,
        params.use_gpu,
        None,
        None,
    )?;
    gpu_k += k_p + k_m;
    gpu_fb += fb_p + fb_m;
    for a in 0..n_atoms {
        for q in 0..3 {
            grad[a][q] += (g_2e_p[a][q] - g_2e_m[a][q]) / (2.0 * eps_p);
        }
    }

    // DFT XC response gradient term for double-hybrids: d/dR [Tr(P_rel Vxc[P_ref])] at fixed P_ref
    if let (Some(func), Some(g)) = (params.ref_xc, grid) {
        let (gx_p, gk1, gfb1) =
            xc_nuclear_gradient_with_gpu(mol, basis, g, func, &half_plus, &half_plus, params.use_gpu);
        let (gx_m, gk2, gfb2) =
            xc_nuclear_gradient_with_gpu(mol, basis, g, func, &half_minus, &half_minus, params.use_gpu);
        gpu_k += gk1 + gk2;
        gpu_fb += gfb1 + gfb2;
        for a in 0..n_atoms {
            for q in 0..3 {
                grad[a][q] += (gx_p[a][q] - gx_m[a][q]) / (2.0 * eps_p);
            }
        }
    }

    // 9. RI-C 2-center & 3-center auxiliary basis nuclear derivative contractions:
    //    g_eff[P, Q] = sum_{ia} d_ov[ia, P] * b_ov[ia, Q]   (n_eff x n_eff)
    //    gamma_pq[mu, nu] = (M^T g_eff M)[mu, nu]           (n_cart x n_cart)
    let mut g_eff = vec![0.0f64; n_eff * n_eff];
    gemm_tn(n_av, n_eff, n_eff, &d_ov, &b_ov, &mut g_eff);
    let mut mg_tmp = vec![0.0f64; n_cart * n_eff];
    let mut gamma_pq = vec![0.0f64; n_cart * n_cart];
    gemm_tn(n_eff, n_cart, n_eff, &m_mat, &g_eff, &mut mg_tmp);
    gemm_nn_into(n_cart, n_cart, n_eff, &mg_tmp, &m_mat, &mut gamma_pq);
    drop(g_eff);
    drop(mg_tmp);
    let g_2c = contract_2c_metric_gradient_matrix(&aux, n_atoms, &gamma_pq);
    drop(gamma_pq);
    for a in 0..n_atoms {
        for q in 0..3 {
            grad[a][q] += g_2c[a][q];
        }
    }

    //    c_p_ia[P, ia] = (M^T d_ov^T)[P, ia] = sum_Q M[Q, P] * d_ov[ia, Q]
    //    c_p_mn[P, mu, nu] = sum_{ia} c_p_ia[P, ia] * C_{mu, i} * C_{nu, a}
    let mut d_ov_q = vec![0.0f64; n_eff * n_av];
    for ia in 0..n_av {
        for q in 0..n_eff {
            d_ov_q[q * n_av + ia] = d_ov[ia * n_eff + q];
        }
    }
    let mut c_p_ia = vec![0.0f64; n_cart * n_av];
    gemm_tn(n_eff, n_cart, n_av, &m_mat, &d_ov_q, &mut c_p_ia);
    drop(d_ov_q);
    drop(d_ov);
    drop(b_ov);

    let c_occ_act = {
        let mut out = vec![0.0f64; n_ao * n_act];
        for mu in 0..n_ao {
            out[mu * n_act..(mu + 1) * n_act]
                .copy_from_slice(&c_occ[mu * n_occ + n_core..mu * n_occ + n_occ]);
        }
        out
    };
    let mut c_p_mn = vec![0.0f64; n_cart * n_ao * n_ao];
    let nn = n_ao * n_ao;
    let c_p_slices: Vec<Vec<f64>> = (0..n_cart)
        .into_par_iter()
        .map(|p| {
            let mat = &c_p_ia[p * n_av..(p + 1) * n_av]; // (n_act x n_virt)
            let mut tmp = vec![0.0f64; n_ao * n_virt];
            let mut out = vec![0.0f64; nn];
            gemm_nn_into(n_ao, n_virt, n_act, &c_occ_act, mat, &mut tmp);
            gemm_nt_into(n_ao, n_ao, n_virt, &tmp, &c_virt, &mut out);
            out
        })
        .collect();
    for (p, s) in c_p_slices.into_iter().enumerate() {
        c_p_mn[p * nn..(p + 1) * nn].copy_from_slice(&s);
    }
    drop(c_p_ia);

    let g_3c = contract_3c_gradient_dense(basis, &aux, n_atoms, &c_p_mn, 1e-12);
    drop(c_p_mn);
    for a in 0..n_atoms {
        for q in 0..3 {
            grad[a][q] += g_3c[a][q];
        }
    }

    let (dfk, dffb) = df_engine.gpu_telemetry();
    gpu_k += dfk;
    gpu_fb += dffb;
    if let Some(ref fxc) = fxc_opt {
        gpu_k += fxc.gpu_kernel_invocations();
        gpu_fb += fxc.gpu_fallback_invocations();
    }

    Ok(GradientResult {
        gradient: grad,
        gpu_kernel_invocations: gpu_k,
        gpu_fallback_invocations: gpu_fb,
    })
}

