//! Analytical COSX Semi-Numerical Exchange Skeleton Derivatives $K_{\text{COSX}}^{[x]}[P]$
//! and Explicit Second Nuclear Derivatives $E_{K,\text{COSX}}^{(xy)}[P]$.
//!
//! Covers:
//! - Exact 1st & 2nd derivatives of symmetric overlap fitting $R = S^{1/2} S_{\text{num}}^{-1/2}$
//!   via coupled Sylvester/Loewner identities (`O(3N)` eigen-solves + ONE `O((3N)^2)` BLAS3 dot).
//! - Moving-grid & moving-AO terms (`X_g = w_g^{1/2} \phi_g` 1st & 2nd derivs).
//! - Batched GPU/CPU 3c1e contraction $A_g F^{(x)}$ (`contract_chunk_batch`, 0 GPU fallback).
//! - 3-center 1e Hermite 1st & 2nd nuclear derivatives $A_g^{(x)}, A_g^{(xy)}$ with range separation `omega`.

use std::sync::atomic::Ordering;
use std::sync::Mutex;

use calchem_basis::BasisSet;
use calchem_cuda::{CosxHessPairGpu, CosxHessPrimGpu, GpuCosxHessTerm3cCtx};
use calchem_model::Molecule;
use calchem_tensor::{gemm_nn_into, gemm_nn_into_f32, gemm_nt_into, gemm_nt_into_f32, Matrix2D};
use rayon::prelude::*;

use super::{
    eval_shell_at_point, eval_shell_grad_at_point, hermite_1d_table, hermite_tuv_idx,
    n_hermite_terms, sym_overlap_fit_adjoint, CosxAoShell, CosxEngine, CosxSpatialBatch,
    SymOverlapFitFactors, COSX_AO_VAL_SCREEN,
};
use crate::primitive::{overlap_primitive, GaussianPair};

/// Caller-supplied compact nuclear 1st and 2nd derivatives of a single COSX quadrature weight $w_g$.
#[derive(Debug, Clone, Default)]
pub struct CosxWeightDeriv {
    pub weight: f64,
    pub active_atoms: Vec<usize>,
    pub atom_to_compact: Vec<usize>,
    pub grad_active: Vec<[f64; 3]>,
    pub hess_active: Vec<f64>,
}

#[inline(always)]
fn deriv1_ladder(l: usize, alpha: f64) -> [(f64, isize); 2] {
    let li = l as isize;
    [(2.0 * alpha, li + 1), (-(li as f64), li - 1)]
}

#[inline(always)]
fn deriv2_same_ladder(l: usize, alpha: f64) -> [(f64, isize); 3] {
    let li = l as isize;
    [
        (4.0 * alpha * alpha, li + 2),
        (-2.0 * alpha * ((2 * li + 1) as f64), li),
        ((li * (li - 1)) as f64, li - 2),
    ]
}

#[inline(always)]
const fn sym3x3_idx(q: usize, p: usize) -> usize {
    let (a, b) = if q <= p { (q, p) } else { (p, q) };
    match (a, b) {
        (0, 0) => 0,
        (0, 1) => 1,
        (0, 2) => 2,
        (1, 1) => 3,
        (1, 2) => 4,
        _ => 5,
    }
}

fn symmetrize_matrix(m: &mut Matrix2D) {
    let n = m.rows;
    for i in 0..n {
        for j in (i + 1)..n {
            let v = 0.5 * (m.data[i * n + j] + m.data[j * n + i]);
            m.data[i * n + j] = v;
            m.data[j * n + i] = v;
        }
    }
}

/// Evaluates AO values, first spatial derivatives (`3 * nf`), and second spatial derivatives (`6 * nf`: `xx, xy, xz, yy, yz, zz`)
/// for a single `CosxAoShell` at `r`.
fn eval_shell_val_grad_hess_at_point(
    sh: &CosxAoShell,
    r: [f64; 3],
    vals: &mut [f64],
    grads: &mut [[f64; 3]],
    hess: &mut [[f64; 6]],
) {
    let dx = r[0] - sh.center[0];
    let dy = r[1] - sh.center[1];
    let dz = r[2] - sh.center[2];
    let r2 = dx * dx + dy * dy + dz * dz;
    let nf = sh.n_functions();
    if r2 > sh.r2_cutoff {
        vals[..nf].fill(0.0);
        grads[..nf].fill([0.0; 3]);
        hess[..nf].fill([0.0; 6]);
        return;
    }
    let mut r0 = 0.0f64;
    let mut r1 = 0.0f64;
    let mut r2_rad = 0.0f64;
    for &(alpha, wn) in &sh.prims {
        let e = wn * (-alpha * r2).exp();
        let m2a = -2.0 * alpha;
        r0 += e;
        r1 += m2a * e;
        r2_rad += m2a * m2a * e;
    }
    for (ic, &c) in sh.comps.iter().enumerate() {
        let s = sh.comp_scales[ic];
        let lx = c[0] as i32;
        let ly = c[1] as i32;
        let lz = c[2] as i32;
        let px = dx.powi(lx);
        let py = dy.powi(ly);
        let pz = dz.powi(lz);
        let dpx = if lx > 0 { (lx as f64) * dx.powi(lx - 1) } else { 0.0 };
        let dpy = if ly > 0 { (ly as f64) * dy.powi(ly - 1) } else { 0.0 };
        let dpz = if lz > 0 { (lz as f64) * dz.powi(lz - 1) } else { 0.0 };
        let d2px = if lx > 1 {
            (lx * (lx - 1)) as f64 * dx.powi(lx - 2)
        } else {
            0.0
        };
        let d2py = if ly > 1 {
            (ly * (ly - 1)) as f64 * dy.powi(ly - 2)
        } else {
            0.0
        };
        let d2pz = if lz > 1 {
            (lz * (lz - 1)) as f64 * dz.powi(lz - 2)
        } else {
            0.0
        };

        let m_v = px * py * pz;
        let dmx = dpx * py * pz;
        let dmy = px * dpy * pz;
        let dmz = px * py * dpz;

        let vv = s * m_v * r0;
        vals[ic] = if vv.abs() > COSX_AO_VAL_SCREEN { vv } else { 0.0 };
        grads[ic][0] = s * (dpx * r0 + px * dx * r1) * py * pz;
        grads[ic][1] = s * px * (dpy * r0 + py * dy * r1) * pz;
        grads[ic][2] = s * px * py * (dpz * r0 + pz * dz * r1);

        hess[ic][0] = s * (d2px * py * pz * r0 + (2.0 * dmx * dx + m_v) * r1 + m_v * dx * dx * r2_rad);
        hess[ic][1] = s * (dpx * dpy * pz * r0 + (dmx * dy + dmy * dx) * r1 + m_v * dx * dy * r2_rad);
        hess[ic][2] = s * (dpx * py * dpz * r0 + (dmx * dz + dmz * dx) * r1 + m_v * dx * dz * r2_rad);
        hess[ic][3] = s * (px * d2py * pz * r0 + (2.0 * dmy * dy + m_v) * r1 + m_v * dy * dy * r2_rad);
        hess[ic][4] = s * (px * dpy * dpz * r0 + (dmy * dz + dmz * dy) * r1 + m_v * dy * dz * r2_rad);
        hess[ic][5] = s * (px * py * d2pz * r0 + (2.0 * dmz * dz + m_v) * r1 + m_v * dz * dz * r2_rad);
    }
}

/// Evaluates $\operatorname{Tr}(S^{(xy)} W)$ for a single symmetric matrix $W \in \mathbb{R}^{n_{\text{ao}} \times n_{\text{ao}}}$.
fn trace_overlap_hessian(basis: &BasisSet, w_mat: &[f64], n_atoms: usize) -> Matrix2D {
    let dim = 3 * n_atoms;
    let n = basis.n_ao;
    let shells = &basis.shells;
    let pairs: Vec<(usize, usize)> = (0..shells.len())
        .flat_map(|i| (i..shells.len()).map(move |j| (i, j)))
        .filter(|&(i, j)| shells[i].atom_index != shells[j].atom_index)
        .collect();

    let h_flat = pairs
        .into_par_iter()
        .fold(
            || vec![0.0f64; dim * dim],
            |mut local_h, (si, sj)| {
                let sh_a = &shells[si];
                let sh_b = &shells[sj];
                let atom_a = sh_a.atom_index;
                let atom_b = sh_b.atom_index;
                let comps_a = sh_a.components();
                let comps_b = sh_b.components();
                let sym_fac = if si == sj { 1.0 } else { 2.0 };

                for (pa_idx, pa) in sh_a.primitives.iter().enumerate() {
                    for (pb_idx, pb) in sh_b.primitives.iter().enumerate() {
                        let pair =
                            GaussianPair::new(pa.exponent, sh_a.center, pb.exponent, sh_b.center);
                        if pair.kab < 1e-18 {
                            continue;
                        }
                        let c_ab = pa.coeff * pb.coeff;
                        let alpha = pa.exponent;
                        for (ia, &ca) in comps_a.iter().enumerate() {
                            let mu = sh_a.ao_offset + ia;
                            let na_norm = sh_a.primitive_norm_for(pa_idx, ca);
                            for (ib, &cb) in comps_b.iter().enumerate() {
                                let nu = sh_b.ao_offset + ib;
                                let w = sym_fac
                                    * w_mat[mu * n + nu]
                                    * c_ab
                                    * na_norm
                                    * sh_b.primitive_norm_for(pb_idx, cb);
                                if w.abs() < 1e-18 {
                                    continue;
                                }
                                let cb_i = cb.map(|v| v as i32);
                                for q in 0..3 {
                                    for p in q..3 {
                                        let d2s = if q == p {
                                            let mut s = 0.0;
                                            for (c, l) in
                                                deriv2_same_ladder(ca[q] as usize, alpha)
                                            {
                                                if c != 0.0 && l >= 0 {
                                                    let mut ca_i = ca.map(|v| v as i32);
                                                    ca_i[q] = l as i32;
                                                    s += c * overlap_primitive(ca_i, cb_i, &pair);
                                                }
                                            }
                                            s
                                        } else {
                                            let mut s = 0.0;
                                            for (c1, l1) in deriv1_ladder(ca[q] as usize, alpha) {
                                                if c1 == 0.0 || l1 < 0 {
                                                    continue;
                                                }
                                                for (c2, l2) in deriv1_ladder(ca[p] as usize, alpha)
                                                {
                                                    if c2 == 0.0 || l2 < 0 {
                                                        continue;
                                                    }
                                                    let mut ca_i = ca.map(|v| v as i32);
                                                    ca_i[q] = l1 as i32;
                                                    ca_i[p] = l2 as i32;
                                                    s += c1 * c2 * overlap_primitive(ca_i, cb_i, &pair);
                                                }
                                            }
                                            s
                                        };
                                        let v = w * d2s;
                                        let aq = atom_a * 3 + q;
                                        let ap = atom_a * 3 + p;
                                        let bq = atom_b * 3 + q;
                                        let bp = atom_b * 3 + p;
                                        local_h[aq * dim + ap] += v;
                                        local_h[bq * dim + bp] += v;
                                        local_h[aq * dim + bp] -= v;
                                        local_h[bq * dim + ap] -= v;
                                        if q != p {
                                            local_h[ap * dim + aq] += v;
                                            local_h[bp * dim + bq] += v;
                                            local_h[ap * dim + bq] -= v;
                                            local_h[bp * dim + aq] -= v;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                local_h
            },
        )
        .reduce(
            || vec![0.0f64; dim * dim],
            |mut a, b| {
                for (d, s) in a.iter_mut().zip(b.iter()) {
                    *d += *s;
                }
                a
            },
        );

    let mut m = Matrix2D {
        rows: dim,
        cols: dim,
        data: h_flat,
    };
    symmetrize_matrix(&mut m);
    m
}

/// Solves Sylvester equation $A X + X A = M$ given eigendecomposition $A = V \operatorname{diag}(\sqrt{\lambda}) V^T$.
fn solve_sqrt_sylvester(vecs: &[f64], sqrt_vals: &[f64], m: &[f64], n: usize) -> Vec<f64> {
    let mut vecs_t = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            vecs_t[i * n + j] = vecs[j * n + i];
        }
    }
    let mut tmp = vec![0.0f64; n * n];
    gemm_nn_into(n, n, n, &vecs_t, m, &mut tmp);
    let mut hat = vec![0.0f64; n * n];
    gemm_nn_into(n, n, n, &tmp, vecs, &mut hat);
    for i in 0..n {
        let si = sqrt_vals[i];
        for j in 0..n {
            hat[i * n + j] /= si + sqrt_vals[j];
        }
    }
    gemm_nn_into(n, n, n, vecs, &hat, &mut tmp);
    let mut out = vec![0.0f64; n * n];
    gemm_nt_into(n, n, n, &tmp, vecs, &mut out);
    for i in 0..n {
        for j in 0..i {
            let v = 0.5 * (out[i * n + j] + out[j * n + i]);
            out[i * n + j] = v;
            out[j * n + i] = v;
        }
    }
    out
}

/// First derivatives of $R = S^{1/2} \tilde{S}^{-1/2}$ plus `y_derivs` for 2nd-order Sylvester terms.
struct RDerivFactors {
    r_derivs: Vec<Vec<f64>>,
    y_derivs: Vec<Vec<f64>>,
}

fn compute_r_first_derivs(
    factors_opt: Option<&SymOverlapFitFactors>,
    ds: &[Matrix2D],
    ds_num: &[Vec<f64>],
    n: usize,
) -> Option<RDerivFactors> {
    let f = factors_opt?;
    let dim = ds.len();
    let sqrt_s: Vec<f64> = f.vals_s.iter().map(|v| v.sqrt()).collect();
    let sqrt_sn: Vec<f64> = f.vals_sn.iter().map(|v| v.sqrt()).collect();

    let (y_derivs, r_derivs): (Vec<_>, Vec<_>) = (0..dim)
        .into_par_iter()
        .map(|coord| {
            let ax = solve_sqrt_sylvester(&f.vecs_s, &sqrt_s, &ds[coord].data, n);
            let yx = solve_sqrt_sylvester(&f.vecs_sn, &sqrt_sn, &ds_num[coord], n);
            let mut tmp = vec![0.0f64; n * n];
            gemm_nn_into(n, n, n, &f.sn_inv_half, &yx, &mut tmp);
            let mut bx = vec![0.0f64; n * n];
            gemm_nn_into(n, n, n, &tmp, &f.sn_inv_half, &mut bx);
            for v in &mut bx {
                *v = -*v;
            }
            // R^(x) = A^(x) B + A B^(x)
            let mut rx1 = vec![0.0f64; n * n];
            let mut rx2 = vec![0.0f64; n * n];
            gemm_nn_into(n, n, n, &ax, &f.sn_inv_half, &mut rx1);
            gemm_nn_into(n, n, n, &f.s_half, &bx, &mut rx2);
            for (d, s) in rx1.iter_mut().zip(rx2.iter()) {
                *d += *s;
            }
            (yx, rx1)
        })
        .collect::<Vec<_>>()
        .into_iter()
        .unzip();

    Some(RDerivFactors { r_derivs, y_derivs })
}

/// Evaluates the bilinear 2nd-order Sylvester contribution to $\partial_{xy}^2 \operatorname{Tr}(R^T \bar{R})$
/// in two sequential memory-bounded passes so intermediate `dim * n * n` slabs do not overlap.
fn eval_r_bilinear_second_deriv(
    rf: &RDerivFactors,
    factors: &SymOverlapFitFactors,
    ds: &[Matrix2D],
    r_bar: &[f64],
    s_bar: &[f64],
    s_num_bar: &[f64],
    n: usize,
) -> Matrix2D {
    let dim = rf.r_derivs.len();
    let nn = n * n;

    // 1. Precompute B * A^T * r_bar * B (note B and A are symmetric)
    let mut t1 = vec![0.0f64; nn];
    let mut t2 = vec![0.0f64; nn];
    let mut b_a_rbar_b = vec![0.0f64; nn];
    gemm_nn_into(n, n, n, &factors.s_half, r_bar, &mut t1);
    gemm_nn_into(n, n, n, &factors.sn_inv_half, &t1, &mut t2);
    gemm_nn_into(n, n, n, &t2, &factors.sn_inv_half, &mut b_a_rbar_b);

    let mut r_bar_t = vec![0.0f64; nn];
    for i in 0..n {
        for j in 0..n {
            r_bar_t[i * n + j] = r_bar[j * n + i];
        }
    }

    let mut ab_mat = vec![0.0f64; dim * dim];
    let mut aa_mat = vec![0.0f64; dim * dim];
    {
        let sqrt_s: Vec<f64> = factors.vals_s.iter().map(|v| v.sqrt()).collect();
        let mut a_flat = vec![0.0f64; dim * nn];
        let mut b_flat = vec![0.0f64; dim * nn];
        let mut ax_sbar = vec![0.0f64; dim * nn];
        let mut rbar_t_ax = vec![0.0f64; dim * nn];
        a_flat
            .par_chunks_exact_mut(nn)
            .zip(b_flat.par_chunks_exact_mut(nn))
            .zip(ax_sbar.par_chunks_exact_mut(nn))
            .zip(rbar_t_ax.par_chunks_exact_mut(nn))
            .enumerate()
            .for_each(|(coord, (((ax_out, bx_out), as_out), ra_out))| {
                let ax = solve_sqrt_sylvester(&factors.vecs_s, &sqrt_s, &ds[coord].data, n);
                ax_out.copy_from_slice(&ax);
                let mut tmp = vec![0.0f64; nn];
                gemm_nn_into(n, n, n, &factors.sn_inv_half, &rf.y_derivs[coord], &mut tmp);
                gemm_nn_into(n, n, n, &tmp, &factors.sn_inv_half, bx_out);
                for v in bx_out.iter_mut() {
                    *v = -*v;
                }
                gemm_nn_into(n, n, n, &ax, s_bar, as_out);
                gemm_nn_into(n, n, n, &r_bar_t, &ax, ra_out);
            });
        gemm_nt_into(dim, dim, nn, &rbar_t_ax, &b_flat, &mut ab_mat);
        gemm_nt_into(dim, dim, nn, &a_flat, &ax_sbar, &mut aa_mat);
    }

    let mut yy_mat = vec![0.0f64; dim * dim];
    let mut yby_mat = vec![0.0f64; dim * dim];
    {
        let mut y_flat = vec![0.0f64; dim * nn];
        let mut yx_snbar = vec![0.0f64; dim * nn];
        let mut yx_mid = vec![0.0f64; dim * nn];
        y_flat
            .par_chunks_exact_mut(nn)
            .zip(yx_snbar.par_chunks_exact_mut(nn))
            .zip(yx_mid.par_chunks_exact_mut(nn))
            .enumerate()
            .for_each(|(coord, ((y_out, ysn_out), ymid_out))| {
                let yx = &rf.y_derivs[coord];
                y_out.copy_from_slice(yx);
                gemm_nn_into(n, n, n, yx, s_num_bar, ysn_out);
                let mut tmp = vec![0.0f64; nn];
                gemm_nn_into(n, n, n, yx, &b_a_rbar_b, &mut tmp);
                gemm_nn_into(n, n, n, &factors.sn_inv_half, &tmp, ymid_out);
            });
        gemm_nt_into(dim, dim, nn, &y_flat, &yx_snbar, &mut yy_mat);
        gemm_nt_into(dim, dim, nn, &y_flat, &yx_mid, &mut yby_mat);
    }

    let mut out = Matrix2D::zeros(dim, dim);
    for x in 0..dim {
        for y in x..dim {
            let v_ab = ab_mat[x * dim + y] + ab_mat[y * dim + x];
            let v_aa = aa_mat[x * dim + y] + aa_mat[y * dim + x];
            let v_yy = yy_mat[x * dim + y] + yy_mat[y * dim + x];
            let v_yby = yby_mat[x * dim + y] + yby_mat[y * dim + x];
            let val = v_ab - v_aa - v_yy + v_yby;
            out.set(x, y, val);
            out.set(y, x, val);
        }
    }
    out
}

/// Sparse non-zero Hermite tables for a single 2-center primitive pair (`da`, `daa`).
struct CosxPrimNz {
    da_nz: [Vec<Vec<(u16, f64)>>; 3],
    daa_nz: [Vec<Vec<(u16, f64)>>; 6],
}

/// Precomputed Hermite 1st & 2nd derivative tables for a 2-center shell pair (`atom_a != atom_b`) in COSX.
struct CosxPairDaDaa {
    prims: Vec<([Vec<f64>; 3], [Vec<f64>; 6])>,
    prims_nz: Vec<CosxPrimNz>,
}

fn add_shifted_cosx_h(
    ex: &[f64],
    ey: &[f64],
    ez: &[f64],
    la_tab: usize,
    lb_tab: usize,
    ca: [isize; 3],
    cb: [isize; 3],
    scale: f64,
    out: &mut [f64],
) {
    if scale == 0.0 || ca.iter().any(|&v| v < 0) || cb.iter().any(|&v| v < 0) {
        return;
    }
    let ax = ca[0] as usize;
    let ay = ca[1] as usize;
    let az = ca[2] as usize;
    let bx = cb[0] as usize;
    let by = cb[1] as usize;
    let bz = cb[2] as usize;
    let stride_j = lb_tab + 1;
    let stride_t = la_tab + lb_tab + 1;
    let ex_row = &ex[(ax * stride_j + bx) * stride_t..];
    let ey_row = &ey[(ay * stride_j + by) * stride_t..];
    let ez_row = &ez[(az * stride_j + bz) * stride_t..];
    for tx in 0..=(ax + bx) {
        let vx = scale * ex_row[tx];
        for ty in 0..=(ay + by) {
            let vxy = vx * ey_row[ty];
            for tz in 0..=(az + bz) {
                out[hermite_tuv_idx(tx, ty, tz)] += vxy * ez_row[tz];
            }
        }
    }
}

impl CosxEngine {
    /// Evaluates closed-shell COSX exchange skeleton Fock derivatives
    /// $K_{\text{eff}}^{[x]}[P] = c_{\text{hf}} K_{\text{std}}^{[x]}[P] + \beta_{\text{LR}} K_{\text{lr}}^{[x]}[P]$
    /// (`3N` symmetric `n_ao x n_ao` matrices) and explicit 2nd nuclear derivatives
    /// $\frac{1}{2} \left.\frac{\partial^2 \operatorname{Tr}(P K_{\text{eff}}[P])}{\partial R_x \partial R_y}\right|_{P}$
    /// (`3N x 3N` symmetric Hessian) reusing SCF-built `CosxEngine` grids & GPU residency.
    ///
    /// Notice caller multiplies `k_skel` by `-0.5` for RKS exchange and `hess_k` by `-0.5`!
    #[allow(clippy::too_many_arguments)]
    pub fn compute_exchange_skeleton_and_hessian<F>(
        &self,
        mol: &Molecule,
        basis: &BasisSet,
        p_tot: &Matrix2D,
        ds: &[Matrix2D],
        c_hf: f64,
        omega: Option<f64>,
        lr_beta: f64,
        thresh: f64,
        eval_w_deriv: F,
    ) -> (Vec<Matrix2D>, Matrix2D)
    where
        F: Fn(usize, [f64; 3], f64) -> CosxWeightDeriv + Sync,
    {
        let n_atoms = mol.atoms.len();
        let dim = 3 * n_atoms;
        let n = self.inner.n_ao;
        if n_atoms <= 1
            || n == 0
            || self.inner.batches.is_empty()
            || self.inner.pairs.is_empty()
            || (c_hf.abs() < 1e-15 && (omega.is_none() || lr_beta.abs() < 1e-15))
        {
            return (
                (0..dim).map(|_| Matrix2D::zeros(n, n)).collect(),
                Matrix2D::zeros(dim, dim),
            );
        }

        let ao_shells: Vec<CosxAoShell> =
            basis.shells.iter().map(CosxAoShell::from_shell).collect();
        let p_sl = &p_tot.data;
        let n_batches = self.inner.batches.len();

        let profile = std::env::var_os("CALCHEM_PROFILE").is_some();
        let n_pts_total: usize = self.inner.batches.iter().map(|b| b.coords.len()).sum();
        let cache_w_derivs =
            n_pts_total.saturating_mul(n_atoms).saturating_mul(n_atoms) <= 120_000_000;
        let t_c0 = std::time::Instant::now();
        // 1. Precompute grid-point Becke weight derivatives when compact (small/medium systems),
        //    or stream per-batch/per-chunk on very large systems to avoid multi-GB commit spikes.
        let batch_w_derivs: Vec<Vec<CosxWeightDeriv>> = if cache_w_derivs {
            self.inner
                .batches
                .par_iter()
                .map(|batch| {
                    batch
                        .coords
                        .iter()
                        .enumerate()
                        .map(|(g, &c)| eval_w_deriv(batch.host_atoms[g], c, batch.raw_weights[g]))
                        .collect()
                })
                .collect()
        } else {
            Vec::new()
        };
        if profile {
            eprintln!(
                "[cosx_hess_stage] becke={:.3}s cached={}",
                t_c0.elapsed().as_secs_f64(),
                cache_w_derivs
            );
        }
        let t_ds0 = std::time::Instant::now();

        // Build S_num^{(x)} (`3N` vectors of length n*n) and R^{(x)} in one scope so ds_num frees before pair_da_daa.
        let t_rf0 = std::time::Instant::now();
        let rf = {
            let ds_num: Vec<Vec<f64>> = {
            let ds_locks: Vec<Mutex<Vec<f64>>> = (0..dim)
                .map(|_| Mutex::new(vec![0.0f64; n * n]))
                .collect();
            self.inner
                .batches
                .par_iter()
                .enumerate()
                .for_each(|(b_idx_num, batch)| {
                    let local_wds: Vec<CosxWeightDeriv>;
                    let wds: &[CosxWeightDeriv] = if cache_w_derivs {
                        &batch_w_derivs[b_idx_num]
                    } else {
                        local_wds = batch
                            .coords
                            .iter()
                            .enumerate()
                            .map(|(g, &c)| {
                                eval_w_deriv(batch.host_atoms[g], c, batch.raw_weights[g])
                            })
                            .collect();
                        &local_wds
                    };
                    let m = batch.ao_indices.len();
                    let b_len = batch.coords.len();
                    let mut phi = vec![0.0f64; m * b_len];
                    let mut gphi = vec![[0.0f64; 3]; m * b_len];
                    eval_batch_ao_vals_grads(&ao_shells, batch, &mut phi, &mut gphi);

                    let mut act_coords = Vec::new();
                    let mut c_seen = vec![false; dim];
                    for &sh_idx in &batch.cand_shell_indices {
                        let at = ao_shells[sh_idx].atom_index;
                        for q in 0..3 {
                            if !c_seen[at * 3 + q] {
                                c_seen[at * 3 + q] = true;
                                act_coords.push(at * 3 + q);
                            }
                        }
                    }
                    for g in 0..b_len {
                        let ha = batch.host_atoms[g];
                        for q in 0..3 {
                            if !c_seen[ha * 3 + q] {
                                c_seen[ha * 3 + q] = true;
                                act_coords.push(ha * 3 + q);
                            }
                        }
                        for &at in &wds[g].active_atoms {
                            for q in 0..3 {
                                if !c_seen[at * 3 + q] {
                                    c_seen[at * 3 + q] = true;
                                    act_coords.push(at * 3 + q);
                                }
                            }
                        }
                    }

                    // Build S_num^{(x)} subblock (m x m) per active coordinate in batch
                    let mut s_sub = vec![0.0f64; m * m];
                    let mut dx_mat = vec![0.0f64; m * b_len];
                    let mut phi_t = vec![0.0f64; b_len * m];
                    for r in 0..m {
                        for g in 0..b_len {
                            phi_t[g * m + r] = phi[r * b_len + g];
                        }
                    }

                    for &coord in &act_coords {
                        let a_tgt = coord / 3;
                        let q_tgt = coord % 3;
                        dx_mat.fill(0.0);
                        // S_num^{(x)} = sum_g ( w^(x) phi phi^T + w (phi^(x) phi^T + phi phi^(x)T) )
                        for g in 0..b_len {
                            let w_g = batch.weights[g];
                            let host = batch.host_atoms[g];
                            let wd = &wds[g];
                            let w_x = wd
                                .atom_to_compact
                                .get(a_tgt)
                                .and_then(|&ca| {
                                    if ca == usize::MAX {
                                        None
                                    } else {
                                        Some(wd.grad_active[ca][q_tgt])
                                    }
                                })
                                .unwrap_or(0.0);

                            let mut local_a = 0usize;
                            for &sh_idx in &batch.cand_shell_indices {
                                let sh = &ao_shells[sh_idx];
                                let nf = sh.n_functions();
                                let at = sh.atom_index;
                                for ic in 0..nf {
                                    let r = local_a + ic;
                                    let mut coeff = 0.5 * w_x * phi[r * b_len + g];
                                    if at != host {
                                        if at == a_tgt {
                                            coeff -= w_g * gphi[r * b_len + g][q_tgt];
                                        } else if host == a_tgt {
                                            coeff += w_g * gphi[r * b_len + g][q_tgt];
                                        }
                                    }
                                    dx_mat[r * b_len + g] = coeff;
                                }
                                local_a += nf;
                            }
                        }
                        gemm_nn_into(m, m, b_len, &dx_mat, &phi_t, &mut s_sub);
                        let mut lk = ds_locks[coord].lock().expect("ds_num lock");
                        for r in 0..m {
                            let mu = batch.ao_indices[r];
                            for c in 0..m {
                                let nu = batch.ao_indices[c];
                                let v = s_sub[r * m + c] + s_sub[c * m + r];
                                lk[mu * n + nu] += v;
                            }
                        }
                    }
                });
            ds_locks
                .into_iter()
                .map(|l| l.into_inner().expect("ds_num inner"))
                .collect()
        };

            // 2. Compute R^{(x)} from S^{(x)} and S_num^{(x)}.
            if profile {
                eprintln!("[cosx_hess_stage] ds_num={:.3}s", t_ds0.elapsed().as_secs_f64());
            }
            compute_r_first_derivs(self.inner.overlap_factors.as_ref(), ds, &ds_num, n)
        };
        let r_zero_vec = vec![0.0f64; n * n];
        let mut p_eff = vec![0.0f64; n * n];
        gemm_nn_into(n, n, n, p_sl, &self.inner.r_fit, &mut p_eff);

        let p_r_derivs: Vec<Vec<f64>> = match &rf {
            Some(rf_ref) => rf_ref
                .r_derivs
                .par_iter()
                .map(|rx| {
                    let mut pr = vec![0.0f64; n * n];
                    gemm_nn_into(n, n, n, p_sl, rx, &mut pr);
                    pr
                })
                .collect(),
            None => (0..dim).map(|_| r_zero_vec.clone()).collect(),
        };

        // Passes list for RSH (std + lr)
        let mut passes: Vec<(f64, Option<f64>)> = Vec::new();
        if c_hf.abs() > 1e-15 {
            passes.push((c_hf, None));
        }
        if let Some(om) = omega {
            if lr_beta.abs() > 1e-15 {
                passes.push((lr_beta, Some(om)));
            }
        }

        let mut k_bar_accum: Vec<f64> = Vec::new(); // Deferred until after first pass to save dim*n*n peak RAM
        let mut hess_k = vec![0.0f64; dim * dim];
        let mut r_bar_total = vec![0.0f64; n * n];
        let mut k_hat_0_total = vec![0.0f64; n * n];

        // Defer F_0 / F_max materialization until after GPU 3c upload check (saves ~1.1 GB on 60+ atom GPU runs).
        let gpu_ctx = self.inner.gpu_ctx.as_ref();
        if self.inner.use_gpu && gpu_ctx.is_none() {
            self.inner
                .gpu_fallback_invocations
                .fetch_add(1, Ordering::Relaxed);
        }

        // Precompute 2-center Term A derivative Hermite tables ONCE across passes
        if profile {
            eprintln!("[cosx_hess_stage] r_derivs_p0={:.3}s", t_rf0.elapsed().as_secs_f64());
        }
        let t_da0 = std::time::Instant::now();
        let mut pair_da_daa = self.build_pair_da_daa(basis);
        let pair_hc0_nz: Vec<Vec<Vec<(u16, f64)>>> = self
            .inner
            .pairs
            .par_iter()
            .map(|sp| {
                let nab = sp.na * sp.nb;
                let n_herm_0 = sp.n_herm;
                let prim_slice = &self.inner.prims[sp.prim_start..sp.prim_start + sp.n_prims];
                let mut out_pr = Vec::with_capacity(prim_slice.len() * nab);
                for pr in prim_slice {
                    let hc0 = &self.inner.h_coeff[pr.h_offset..pr.h_offset + nab * n_herm_0];
                    for ab in 0..nab {
                        let row = &hc0[ab * n_herm_0..(ab + 1) * n_herm_0];
                        let mut nz = Vec::with_capacity(n_herm_0);
                        for (h, &v) in row.iter().enumerate() {
                            if v != 0.0 {
                                nz.push((h as u16, v));
                            }
                        }
                        out_pr.push(nz);
                    }
                }
                out_pr
            })
            .collect();
        #[cfg(target_arch = "x86_64")]
        let (has_avx512, has_avx2) = (
            std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("fma"),
            std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"),
        );
        #[cfg(not(target_arch = "x86_64"))]
        let (has_avx512, has_avx2) = (false, false);
        if profile {
            eprintln!("[cosx_hess_stage] pair_da_daa={:.3}s", t_da0.elapsed().as_secs_f64());
        }

        let gpu_hess_opt: Option<(GpuCosxHessTerm3cCtx, Vec<usize>)> = if gpu_ctx.is_some() {
            let mut da_cap = 0usize;
            let mut daa_cap = 0usize;
            for (pair_idx, _sp) in self.inner.pairs.iter().enumerate() {
                if let Some(ref tbl) = pair_da_daa[pair_idx] {
                    for (da, daa) in &tbl.prims {
                        da_cap += da[0].len() + da[1].len() + da[2].len();
                        for qp in 0..6 {
                            daa_cap += daa[qp].len();
                        }
                    }
                }
            }
            let mut gpu_pairs = Vec::with_capacity(self.inner.pairs.len());
            let mut gpu_prims = Vec::with_capacity(self.inner.prims.len());
            let mut da_flat = Vec::<f64>::with_capacity(da_cap);
            let mut daa_flat = Vec::<f64>::with_capacity(daa_cap);
            let mut high_l_pairs = Vec::<usize>::new();

            for (pair_idx, sp) in self.inner.pairs.iter().enumerate() {
                let n_herm_d1 = n_hermite_terms(sp.l_sum + 1);
                let n_herm_d2 = n_hermite_terms(sp.l_sum + 2);
                if sp.l_sum > 4 || sp.na > 6 || sp.nb > 6 || sp.n_herm > 35 || n_herm_d1 > 56 || n_herm_d2 > 84 {
                    high_l_pairs.push(pair_idx);
                }
                let p_start = gpu_prims.len() as i32;
                let prim_slice = &self.inner.prims[sp.prim_start..sp.prim_start + sp.n_prims];
                let da_daa_opt = pair_da_daa[pair_idx].as_ref();
                for (pr_i, pr) in prim_slice.iter().enumerate() {
                    let (da_off, daa_off) = if let Some(tbl) = da_daa_opt {
                        let d1_o = da_flat.len() as u64;
                        let d2_o = daa_flat.len() as u64;
                        let (ref da, ref daa) = tbl.prims[pr_i];
                        for q in 0..3 {
                            da_flat.extend_from_slice(&da[q]);
                        }
                        for qp in 0..6 {
                            daa_flat.extend_from_slice(&daa[qp]);
                        }
                        (d1_o, d2_o)
                    } else {
                        (u64::MAX, u64::MAX)
                    };
                    gpu_prims.push(CosxHessPrimGpu {
                        gamma: pr.gamma,
                        p: pr.p,
                        prefac: pr.prefac,
                        h_offset: pr.h_offset as u64,
                        da_offset: da_off,
                        daa_offset: daa_off,
                    });
                }
                gpu_pairs.push(CosxHessPairGpu {
                    pair_bound: sp.pair_bound,
                    p_center: sp.p_center,
                    p_radius: sp.p_radius,
                    q_multipole: sp.q_multipole,
                    atom_a: sp.atom_a as i32,
                    atom_b: sp.atom_b as i32,
                    ao_off_a: sp.ao_off_a as i32,
                    ao_off_b: sp.ao_off_b as i32,
                    na: sp.na as i32,
                    nb: sp.nb as i32,
                    l_sum: sp.l_sum as i32,
                    prim_start: p_start,
                    n_prims: sp.n_prims as i32,
                    n_herm: sp.n_herm as i32,
                    n_herm_d1: n_herm_d1 as i32,
                    n_herm_d2: n_herm_d2 as i32,
                });
            }

            if let Some(ctx) = GpuCosxHessTerm3cCtx::upload_with_mode(
                &gpu_pairs,
                &gpu_prims,
                &self.inner.h_coeff,
                &da_flat,
                &daa_flat,
                n,
                thresh < 5e-12,
            ) {
                Some((ctx, high_l_pairs))
            } else {
                if profile {
                    eprintln!("[cosx_hess_stage] gpu_3c_upload_failed");
                }
                self.inner
                    .gpu_fallback_invocations
                    .fetch_add(1, Ordering::Relaxed);
                None
            }
        } else {
            None
        };

        if profile && gpu_hess_opt.is_some() {
            eprintln!("[cosx_hess_stage] gpu_3c_upload={:.3}s", t_da0.elapsed().as_secs_f64());
        }
        if gpu_hess_opt
            .as_ref()
            .is_some_and(|(_, high_l)| high_l.is_empty())
        {
            pair_da_daa = Vec::new();
            pair_da_daa.shrink_to_fit();
        }
        let need_cpu_3c_table = gpu_hess_opt
            .as_ref()
            .is_none_or(|(_, high_l)| !high_l.is_empty());
        let f_0_all: Vec<Vec<f64>> = if need_cpu_3c_table {
            self.inner
                .batches
                .iter()
                .map(|batch| eval_batch_f_mat(n, batch, &p_eff))
                .collect()
        } else {
            Vec::new()
        };

        for &(eta, pass_omega) in &passes {
            let mut t_3a_sum = 0.0f64;
            let mut t_fx_sum = 0.0f64;
            let mut t_3b_sum = 0.0f64;
            let mut t_3c_sum = 0.0f64;
            let mut chunk_idx = 0usize;
            let mut k_hat_0_pass = vec![0.0f64; n * n];
            let f_max_batches = if need_cpu_3c_table {
                let mut out = Vec::with_capacity(n_batches);
                for (bi, batch) in self.inner.batches.iter().enumerate() {
                    let b_len = batch.coords.len();
                    let mut f_sub = vec![0.0f64; self.inner.n_shells * b_len];
                    let mut f_max = vec![0.0f64; self.inner.n_shells];
                    fill_shell_f_bounds(
                        &self.inner.shell_ao_ranges,
                        &f_0_all[bi],
                        b_len,
                        &mut f_max,
                        &mut f_sub,
                    );
                    out.push((f_max, f_sub));
                }
                out
            } else {
                Vec::new()
            };

            // Stream point chunks cleanly bounded in RAM/VRAM (~288 MiB f32 on medium, ~144 MiB on 60+ atoms).
            let max_pts_chunk = if gpu_hess_opt.is_some() {
                if dim * n > 80_000 {
                    ((144usize << 20) / (dim * n * 4).max(1)).clamp(256, 16384)
                } else {
                    ((288usize << 20) / (dim * n * 4).max(1)).clamp(256, 16384)
                }
            } else {
                ((16usize << 20) / n.max(1)).clamp(512, 8192)
            };
            let batch_x_f32_all: Vec<Vec<f32>> = if thresh >= 1e-12 {
                self.inner
                    .batches
                    .iter()
                    .map(|b| b.x_mat.iter().map(|&v| v as f32).collect())
                    .collect()
            } else {
                Vec::new()
            };
            let mut g_3b_buf: Vec<f32> = Vec::new();
            let n_workers_3a = rayon::current_num_threads().max(1);
            let kh3a_worker_bytes = n_workers_3a
                .saturating_mul(dim)
                .saturating_mul(n * n)
                .saturating_mul(std::mem::size_of::<f64>());
            let use_shared_khat3a = kh3a_worker_bytes > 384 * 1024 * 1024;
            let mut kh0_workers = vec![vec![0.0f64; n * n]; n_workers_3a];
            let mut kh3a_workers: Vec<Vec<f64>> = (0..n_workers_3a)
                .map(|_| {
                    if use_shared_khat3a {
                        Vec::new()
                    } else {
                        vec![0.0f64; dim * n * n]
                    }
                })
                .collect();
            let k_hat_3a_locks: Vec<Mutex<Vec<f64>>> = if use_shared_khat3a {
                (0..dim).map(|_| Mutex::new(vec![0.0f64; n * n])).collect()
            } else {
                Vec::new()
            };
            let mut hess3a_workers = vec![vec![0.0f64; dim * dim]; n_workers_3a];
            let mut sc_workers: Vec<Term3aScratch> =
                (0..n_workers_3a).map(|_| Term3aScratch::new(n, dim)).collect();
            let mut k_hat_pass = vec![0.0f64; dim * n * n];
            let mut k_hat_3a_pass = if use_shared_khat3a {
                Vec::new()
            } else {
                vec![0.0f64; dim * n * n]
            };
            let mut ga_flat_all_buf: Vec<f64> = Vec::new();
            let mut ga_f32_buf: Vec<f32> = Vec::new();
            let mut f0_flat_buf: Vec<f64> = Vec::new();
            let mut f0_f32_buf: Vec<f32> = Vec::new();
            let mut ha2_blk = vec![0.0f64; dim * dim];
            let mut t_3c_khat_sum = 0.0f64;
            let mut t_3c_dot_sum = 0.0f64;
            if profile {
                PROF_3C_MD_NS.store(0, std::sync::atomic::Ordering::Relaxed);
                PROF_3C_CONTR_NS.store(0, std::sync::atomic::Ordering::Relaxed);
                PROF_3C_SCATTER_NS.store(0, std::sync::atomic::Ordering::Relaxed);
                PROF_3C_CHUNKS.store(0, std::sync::atomic::Ordering::Relaxed);
            }
            let mut b_idx = 0usize;
            while b_idx < n_batches {
                let start_b = b_idx;
                let mut chunk_pts = 0usize;
                while b_idx < n_batches {
                    let add = self.inner.batches[b_idx].coords.len();
                    if chunk_pts > 0 && chunk_pts + add > max_pts_chunk {
                        break;
                    }
                    chunk_pts += add;
                    b_idx += 1;
                }
                let batch_slice = &self.inner.batches[start_b..b_idx];
                let chunk_w_derivs: Vec<Vec<CosxWeightDeriv>> = if cache_w_derivs {
                    Vec::new()
                } else {
                    batch_slice
                        .par_iter()
                        .map(|batch| {
                            batch
                                .coords
                                .iter()
                                .enumerate()
                                .map(|(g, &c)| {
                                    eval_w_deriv(batch.host_atoms[g], c, batch.raw_weights[g])
                                })
                                .collect()
                        })
                        .collect()
                };
                let wd_slice: &[Vec<CosxWeightDeriv>] = if cache_w_derivs {
                    &batch_w_derivs[start_b..b_idx]
                } else {
                    &chunk_w_derivs
                };
                let chunk_f0: Vec<Vec<f64>> = if need_cpu_3c_table {
                    Vec::new()
                } else {
                    batch_slice
                        .iter()
                        .map(|batch| eval_batch_f_mat(n, batch, &p_eff))
                        .collect()
                };
                let f0_slice: &[Vec<f64>] = if need_cpu_3c_table {
                    &f_0_all[start_b..b_idx]
                } else {
                    &chunk_f0
                };
                let fmax_slice = if need_cpu_3c_table {
                    &f_max_batches[start_b..b_idx]
                } else {
                    &[][..]
                };

                let mut batch_pt_offsets = Vec::with_capacity(batch_slice.len());
                let mut flat_coords = Vec::with_capacity(chunk_pts * 3);
                let mut cur_off = 0usize;
                for batch in batch_slice {
                    batch_pt_offsets.push(cur_off);
                    cur_off += batch.coords.len();
                    for c in &batch.coords {
                        flat_coords.extend_from_slice(c);
                    }
                }

                // Pack F_0 flat ONCE per point chunk (reused by both 3a and 3c GPU/CPU paths)
                let t_chk0 = std::time::Instant::now();
                let f0_len = n * chunk_pts;
                if f0_flat_buf.len() < f0_len {
                    f0_flat_buf.resize(f0_len, 0.0);
                }
                let f0_flat = &mut f0_flat_buf[..f0_len];
                for (lb, (batch, &off)) in batch_slice.iter().zip(batch_pt_offsets.iter()).enumerate() {
                    let b_len = batch.coords.len();
                    let f0_b = &f0_slice[lb];
                    for row in 0..n {
                        f0_flat[row * chunk_pts + off..row * chunk_pts + off + b_len]
                            .copy_from_slice(&f0_b[row * b_len..(row + 1) * b_len]);
                    }
                }

                // 3a. G_0 = A_g F_0 on this chunk + fixed-worker Term 3a accumulation (zero per-chunk 39MB reallocs)
                let use_f32_3a = thresh >= 1e-12;
                let (g0_f32_opt, g0_f64_opt): (Option<Vec<f32>>, Option<Vec<f64>>) =
                    if gpu_ctx.is_some() && use_f32_3a {
                        f0_f32_buf.resize(f0_len, 0.0);
                        for (d, &s) in f0_f32_buf.iter_mut().zip(f0_flat.iter()) {
                            *d = s as f32;
                        }
                        let g0_f32 = self.eval_a_chunk_flat_f32(
                            batch_slice,
                            &batch_pt_offsets,
                            &flat_coords,
                            chunk_pts,
                            &f0_f32_buf,
                            1,
                            pass_omega,
                            thresh,
                        );
                        (Some(g0_f32), None)
                    } else {
                        let g0_f64 = self.eval_a_chunk_flat(
                            batch_slice,
                            &batch_pt_offsets,
                            &flat_coords,
                            chunk_pts,
                            f0_flat,
                            1,
                            pass_omega,
                            thresh,
                        );
                        (None, Some(g0_f64))
                    };

                let bpw = batch_slice.len().div_ceil(n_workers_3a).max(1);
                let active_workers = batch_slice.len().div_ceil(bpw).min(n_workers_3a);
                let k_hat_3a_locks_ref = &k_hat_3a_locks;
                let gphi_parts: Vec<Vec<(usize, Vec<[f64; 3]>)>> = kh0_workers[..active_workers]
                    .par_iter_mut()
                    .zip(kh3a_workers[..active_workers].par_iter_mut())
                    .zip(hess3a_workers[..active_workers].par_iter_mut())
                    .zip(sc_workers[..active_workers].par_iter_mut())
                    .enumerate()
                    .map(|(wid, (((loc_kh0, loc_kh3a), loc_hess), sc))| {
                        let bs = wid * bpw;
                        let be = (bs + bpw).min(batch_slice.len());
                        let mut loc_gphi = Vec::with_capacity(be - bs);
                        let mut khat3a_target = if use_shared_khat3a {
                            Khat3aTarget::Locked(k_hat_3a_locks_ref)
                        } else {
                            Khat3aTarget::Local(loc_kh3a)
                        };
                        for bi in bs..be {
                            let batch = &batch_slice[bi];
                            let wds = &wd_slice[bi];
                            let off = batch_pt_offsets[bi];
                            let m = batch.ao_indices.len();
                            let b_len = batch.coords.len();
                            sc.ensure(n, dim, m, b_len);
                            if let Some(ref g0_f32) = g0_f32_opt {
                                for row in 0..n {
                                    sc.g_b_f32[row * b_len..(row + 1) * b_len]
                                        .copy_from_slice(&g0_f32[row * chunk_pts + off..row * chunk_pts + off + b_len]);
                                }
                                let bx_f32 = &mut sc.bx_f32[..m * b_len];
                                for (d, &s) in bx_f32.iter_mut().zip(batch.x_mat.iter()) {
                                    *d = s as f32;
                                }
                                gemm_nt_into_f32(
                                    n,
                                    m,
                                    b_len,
                                    &sc.g_b_f32[..n * b_len],
                                    bx_f32,
                                    &mut sc.k_sub0_f32[..n * m],
                                );
                                for row in 0..n {
                                    for (j, &mu) in batch.ao_indices.iter().enumerate() {
                                        loc_kh0[row * n + mu] += eta * (sc.k_sub0_f32[row * m + j] as f64);
                                    }
                                }
                            } else {
                                let g0_pts = g0_f64_opt.as_ref().expect("g0_f64");
                                let g_b = &mut sc.g_b[..n * b_len];
                                for row in 0..n {
                                    g_b[row * b_len..(row + 1) * b_len]
                                        .copy_from_slice(&g0_pts[row * chunk_pts + off..row * chunk_pts + off + b_len]);
                                }
                                if use_f32_3a {
                                    for (d, &s) in sc.g_b_f32[..n * b_len].iter_mut().zip(g_b.iter()) {
                                        *d = s as f32;
                                    }
                                    let bx_f32 = &mut sc.bx_f32[..m * b_len];
                                    for (d, &s) in bx_f32.iter_mut().zip(batch.x_mat.iter()) {
                                        *d = s as f32;
                                    }
                                    gemm_nt_into_f32(
                                        n,
                                        m,
                                        b_len,
                                        &sc.g_b_f32[..n * b_len],
                                        bx_f32,
                                        &mut sc.k_sub0_f32[..n * m],
                                    );
                                    for row in 0..n {
                                        for (j, &mu) in batch.ao_indices.iter().enumerate() {
                                            loc_kh0[row * n + mu] += eta * (sc.k_sub0_f32[row * m + j] as f64);
                                        }
                                    }
                                } else {
                                    gemm_nt_into(n, m, b_len, g_b, &batch.x_mat, &mut sc.k_sub0[..n * m]);
                                    for row in 0..n {
                                        for (j, &mu) in batch.ao_indices.iter().enumerate() {
                                            loc_kh0[row * n + mu] += eta * sc.k_sub0[row * m + j];
                                        }
                                    }
                                }
                            }

                            let mut gphi = vec![[0.0f64; 3]; m * b_len];
                            eval_batch_ao_vals_grads_hess(
                                &ao_shells,
                                batch,
                                &mut sc.phi[..m * b_len],
                                &mut gphi,
                                &mut sc.hphi[..m * b_len],
                            );

                            for r in 0..n {
                                for (j, &mu) in batch.ao_indices.iter().enumerate() {
                                    sc.p_eff_sub_t[j * n + r] = p_eff[r * n + mu];
                                }
                            }
                            if use_f32_3a {
                                for (d, &s) in sc.peff_f32[..m * n].iter_mut().zip(sc.p_eff_sub_t[..m * n].iter()) {
                                    *d = s as f32;
                                }
                                gemm_nn_into_f32(
                                    m,
                                    b_len,
                                    n,
                                    &sc.peff_f32[..m * n],
                                    &sc.g_b_f32[..n * b_len],
                                    &mut sc.h_g_f32[..m * b_len],
                                );
                                for (d, &s) in sc.h_g[..m * b_len].iter_mut().zip(sc.h_g_f32[..m * b_len].iter()) {
                                    *d = s as f64;
                                }
                            } else {
                                gemm_nn_into(
                                    m,
                                    b_len,
                                    n,
                                    &sc.p_eff_sub_t[..m * n],
                                    &sc.g_b[..n * b_len],
                                    &mut sc.h_g[..m * b_len],
                                );
                            }

                            accumulate_batch_g0_x_derivs_into(
                                n,
                                dim,
                                eta,
                                batch,
                                wds,
                                &ao_shells,
                                use_f32_3a,
                                sc,
                                &gphi,
                                &mut khat3a_target,
                                loc_hess,
                            );
                            loc_gphi.push((bi, gphi));
                        }
                        loc_gphi
                    })
                    .collect();

                let mut batch_gphi_cache: Vec<Vec<[f64; 3]>> = vec![Vec::new(); batch_slice.len()];
                for part in gphi_parts {
                    for (bi, gphi) in part {
                        batch_gphi_cache[bi] = gphi;
                    }
                }

                // Precompute F^{(x)} directly in f32 on GPU (skipping f64 fx_slices_flat), or f64 on CPU/tight.
                t_3a_sum += t_chk0.elapsed().as_secs_f64();
                let t_fx0 = std::time::Instant::now();
                let v_chunk_sz = 16usize;
                let n_pts_f = n * chunk_pts;
                let use_f32_3b = thresh >= 1e-12;
                let direct_fx_f32 = use_f32_3b && gpu_ctx.is_some();
                let mut fx_slices_flat: Vec<(usize, usize, Vec<f64>)> = Vec::new();
                let mut fx_f32_3b: Vec<(usize, usize, Vec<f32>)> = Vec::new();
                if direct_fx_f32 {
                    for x_start in (0..dim).step_by(v_chunk_sz) {
                        let x_end = (x_start + v_chunk_sz).min(dim);
                        let fx_flat_f32 = build_fx_flat_f32_slice(
                            n,
                            batch_slice,
                            &batch_pt_offsets,
                            chunk_pts,
                            wd_slice,
                            &ao_shells,
                            &p_eff,
                            &p_r_derivs,
                            f0_slice,
                            &batch_gphi_cache,
                            x_start..x_end,
                        );
                        fx_f32_3b.push((x_start, x_end, fx_flat_f32));
                    }
                } else {
                    for x_start in (0..dim).step_by(v_chunk_sz) {
                        let x_end = (x_start + v_chunk_sz).min(dim);
                        let x_c = x_end - x_start;
                        let fx_batches = build_fx_batches_slice(
                            n,
                            batch_slice,
                            wd_slice,
                            &ao_shells,
                            &p_eff,
                            &p_r_derivs,
                            f0_slice,
                            &batch_gphi_cache,
                            x_start..x_end,
                        );
                        let mut fx_flat = vec![0.0f64; x_c * n_pts_f];
                        fx_flat
                            .par_chunks_exact_mut(n_pts_f)
                            .enumerate()
                            .for_each(|(xi, dst)| {
                                for (bi, &off) in batch_pt_offsets.iter().enumerate() {
                                    let b_len = batch_slice[bi].coords.len();
                                    let src_b = &fx_batches[xi][bi];
                                    for row in 0..n {
                                        dst[row * chunk_pts + off..row * chunk_pts + off + b_len]
                                            .copy_from_slice(&src_b[row * b_len..(row + 1) * b_len]);
                                    }
                                }
                            });
                        fx_slices_flat.push((x_start, x_end, fx_flat));
                    }
                    if use_f32_3b {
                        fx_f32_3b = fx_slices_flat
                            .par_iter()
                            .map(|&(xs, xe, ref fx_f64)| (xs, xe, fx_f64.iter().map(|&v| v as f32).collect()))
                            .collect();
                    }
                }

                // 3b. Evaluate G^{(y)} = A_g F^{(y)} from already-built fx_f32_3b/fx_slices_flat
                t_fx_sum += t_fx0.elapsed().as_secs_f64();
                let t_3b0 = std::time::Instant::now();
                let thresh_3b = if gpu_ctx.is_some() && thresh >= 1e-12 {
                    thresh.max(5e-12)
                } else {
                    thresh
                };
                let batch_x_f32_3b = if use_f32_3b {
                    &batch_x_f32_all[start_b..b_idx]
                } else {
                    &[][..]
                };
                if use_f32_3b {
                    for &(y_start, y_end, ref fy_f32) in &fx_f32_3b {
                        let y_c = y_end - y_start;
                        let gy_f32: &[f32] = if gpu_ctx.is_some() {
                            self.eval_a_chunk_flat_f32_into(
                                batch_slice,
                                &batch_pt_offsets,
                                &flat_coords,
                                chunk_pts,
                                fy_f32,
                                y_c,
                                pass_omega,
                                thresh_3b,
                                &mut g_3b_buf,
                            );
                            &g_3b_buf[..y_c * n_pts_f]
                        } else {
                            let fy_f64 = &fx_slices_flat
                                .iter()
                                .find(|&&(xs, _, _)| xs == y_start)
                                .expect("fx slice")
                                .2;
                            let gy_flat = self.eval_a_chunk_flat(
                                batch_slice,
                                &batch_pt_offsets,
                                &flat_coords,
                                chunk_pts,
                                fy_f64,
                                y_c,
                                pass_omega,
                                thresh_3b,
                            );
                            g_3b_buf.resize(gy_flat.len(), 0.0);
                            g_3b_buf
                                .par_iter_mut()
                                .zip(gy_flat.par_iter())
                                .for_each(|(d, &s)| *d = s as f32);
                            &g_3b_buf[..y_c * n_pts_f]
                        };
                        accum_khat_batches_f32(
                            n,
                            chunk_pts,
                            n_pts_f,
                            batch_slice,
                            &batch_pt_offsets,
                            batch_x_f32_3b,
                            gy_f32,
                            y_start,
                            y_c,
                            &mut k_hat_pass,
                        );

                        // A(r_g) is symmetric -> F^{(x)T} A F^{(y)} == F^{(y)T} A F^{(x)}; evaluate upper blocks x_start >= y_start only.
                        let dot_3b: Vec<(usize, usize, Vec<f32>)> = fx_f32_3b
                            .par_iter()
                            .filter(|&&(x_start, _, _)| x_start >= y_start)
                            .map(|&(x_start, x_end, ref fx_flat)| {
                                let x_c = x_end - x_start;
                                let mut dot_xy = vec![0.0f32; x_c * y_c];
                                gemm_nt_into_f32(x_c, y_c, n_pts_f, fx_flat, gy_f32, &mut dot_xy);
                                (x_start, x_c, dot_xy)
                            })
                            .collect();
                        for (x_start, x_c, dot_xy) in dot_3b {
                            let off_diag = x_start > y_start;
                            for xi in 0..x_c {
                                let cx = x_start + xi;
                                for yi in 0..y_c {
                                    let cy = y_start + yi;
                                    let val = eta * (dot_xy[xi * y_c + yi] as f64);
                                    hess_k[cx * dim + cy] += val;
                                    if off_diag {
                                        hess_k[cy * dim + cx] += val;
                                    }
                                }
                            }
                        }
                    }
                } else {
                    for &(y_start, y_end, ref fy_flat) in &fx_slices_flat {
                        let y_c = y_end - y_start;
                        let gy_flat = self.eval_a_chunk_flat(
                            batch_slice,
                            &batch_pt_offsets,
                            &flat_coords,
                            chunk_pts,
                            fy_flat,
                            y_c,
                            pass_omega,
                            thresh_3b,
                        );
                        // Accumulate K_hat[F^{(y)}] into k_hat_pass[y] in parallel across y_c (defer R_fit^T GEMM until end of pass).
                        let k_sub_vecs: Vec<Vec<f64>> = (0..y_c)
                            .into_par_iter()
                            .map(|yi| {
                                let gy_pts = &gy_flat[yi * n_pts_f..(yi + 1) * n_pts_f];
                                let mut kh_y = vec![0.0f64; n * n];
                                let mut g_b = Vec::new();
                                let mut k_sub = Vec::new();
                                for (batch, &off) in batch_slice.iter().zip(batch_pt_offsets.iter()) {
                                    let m = batch.ao_indices.len();
                                    let b_len = batch.coords.len();
                                    g_b.resize(n * b_len, 0.0);
                                    for row in 0..n {
                                        g_b[row * b_len..(row + 1) * b_len].copy_from_slice(
                                            &gy_pts[row * chunk_pts + off..row * chunk_pts + off + b_len],
                                        );
                                    }
                                    k_sub.resize(n * m, 0.0);
                                    gemm_nt_into(n, m, b_len, &g_b, &batch.x_mat, &mut k_sub);
                                    for row in 0..n {
                                        for (j, &mu) in batch.ao_indices.iter().enumerate() {
                                            kh_y[row * n + mu] += k_sub[row * m + j];
                                        }
                                    }
                                }
                                kh_y
                            })
                            .collect();
                        for (yi, kh_y) in k_sub_vecs.into_iter().enumerate() {
                            let coord_y = y_start + yi;
                            let dst_khat = &mut k_hat_pass[coord_y * n * n..(coord_y + 1) * n * n];
                            for (d, &s) in dst_khat.iter_mut().zip(kh_y.iter()) {
                                *d += s;
                            }
                        }

                        // Contract cached fx_slices_flat against gy_flat in parallel across slices
                        let dot_3b: Vec<(usize, usize, Vec<f64>)> = fx_slices_flat
                            .par_iter()
                            .map(|&(x_start, x_end, ref fx_flat)| {
                                let x_c = x_end - x_start;
                                let mut dot_xy = vec![0.0f64; x_c * y_c];
                                gemm_nt_into(x_c, y_c, n_pts_f, fx_flat, &gy_flat, &mut dot_xy);
                                (x_start, x_c, dot_xy)
                            })
                            .collect();
                        for (x_start, x_c, dot_xy) in dot_3b {
                            for xi in 0..x_c {
                                let cx = x_start + xi;
                                for yi in 0..y_c {
                                    let cy = y_start + yi;
                                    hess_k[cx * dim + cy] += eta * dot_xy[xi * y_c + yi];
                                }
                            }
                        }
                    }
                }

                // 3c. Term A 3c1e integrals A_g^{(x)} & A_g^{(xy)}:
                t_3b_sum += t_3b0.elapsed().as_secs_f64();
                if profile && chunk_idx == 0 {
                    eprintln!("[cosx_hess_stage] chunk0: 3a={t_3a_sum:.3}s fx={t_fx_sum:.3}s 3b={t_3b_sum:.3}s (entering 3c)");
                }
                let t_3c0 = std::time::Instant::now();
                if gpu_hess_opt.is_none() {
                    let max_b_len = batch_slice
                        .iter()
                        .map(|b| b.coords.len())
                        .max()
                        .unwrap_or(1)
                        .max(1);
                    let k_hat_locks: Vec<Mutex<Vec<f64>>> =
                        (0..dim).map(|_| Mutex::new(vec![0.0f64; n * n])).collect();
                    let n_workers_3c = rayon::current_num_threads().max(1);
                    let next_lb = std::sync::atomic::AtomicUsize::new(0);
                    let khat_ns = std::sync::atomic::AtomicU64::new(0);
                    let dot_ns = std::sync::atomic::AtomicU64::new(0);

                    let worker_accs: Vec<(Vec<f64>, Vec<f64>)> = (0..n_workers_3c)
                        .into_par_iter()
                        .map(|_| {
                            let mut r_buf_16 = vec![[0.0f64; 16]; 560];
                            let mut blk_d1_16 = vec![[0.0f64; 16]; 6 * 100];
                            let mut blk_d2_16 = vec![[0.0f64; 16]; 21 * 100];
                            let mut local_ha2 = vec![0.0f64; dim * dim];
                            let mut local_hess_k = vec![0.0f64; dim * dim];
                            let mut batch_ga = vec![0.0f64; dim * n * max_b_len];
                            let mut touched_flag = vec![false; dim];
                            let mut touched_list = Vec::<usize>::with_capacity(dim);
                            let mut surv_g = Vec::<(usize, bool)>::with_capacity(128);
                            let mut ga_touched_f32 = Vec::<f32>::new();
                            let mut fx_b_f32 = Vec::<f32>::new();
                            let mut k_sub_f32 = Vec::<f32>::new();
                            let mut dot_xy_f32 = Vec::<f32>::new();
                            let mut ga_touched_f64 = Vec::<f64>::new();
                            let mut fx_b_f64 = Vec::<f64>::new();
                            let mut k_sub_f64 = Vec::<f64>::new();
                            let mut dot_xy_f64 = Vec::<f64>::new();

                            loop {
                                let lb = next_lb.fetch_add(1, Ordering::Relaxed);
                                if lb >= batch_slice.len() {
                                    break;
                                }
                                let batch = &batch_slice[lb];
                                let b_len = batch.coords.len();
                                let m = batch.ao_indices.len();
                                if b_len == 0 {
                                    continue;
                                }
                                let off = batch_pt_offsets[lb];
                                let f0_b = &f0_slice[lb];
                                let (fmax_sh, fpt_sh) = &fmax_slice[lb];
                                let n_b_len = n * b_len;
                                touched_list.clear();

                                for (pair_idx, sp) in self.inner.pairs.iter().enumerate() {
                                    let eff_b = sp.effective_bound(batch.center, batch.radius);
                                    let fb_max = fmax_sh[sp.shell_a].max(fmax_sh[sp.shell_b]);
                                    if eff_b * fb_max < thresh * 0.05 {
                                        continue;
                                    }
                                    let off_a = sp.ao_off_a;
                                    let off_b = sp.ao_off_b;
                                    let na = sp.na;
                                    let nb = sp.nb;
                                    let nab = na * nb;
                                    let off_diag = off_a != off_b;
                                    let mult_ab = if off_diag { 2.0 } else { 1.0 };
                                    let same_ab = sp.atom_a == sp.atom_b;
                                    let prim_slice =
                                        &self.inner.prims[sp.prim_start..sp.prim_start + sp.n_prims];
                                    let da_daa_opt = pair_da_daa[pair_idx].as_ref();

                                    let l_d2 = sp.l_sum + 2;
                                    let n_herm_0 = sp.n_herm;
                                    let n_herm_d1 = n_hermite_terms(sp.l_sum + 1);
                                    let n_herm_d2 = n_hermite_terms(l_d2);
                                    if r_buf_16.len() < n_herm_d2 {
                                        r_buf_16.resize(n_herm_d2, [0.0f64; 16]);
                                    }
                                    if blk_d1_16.len() < 6 * nab {
                                        blk_d1_16.resize(6 * nab, [0.0f64; 16]);
                                    }
                                    if blk_d2_16.len() < 21 * nab {
                                        blk_d2_16.resize(21 * nab, [0.0f64; 16]);
                                    }

                                    let fpt_a = &fpt_sh[sp.shell_a * b_len..(sp.shell_a + 1) * b_len];
                                    let fpt_b = &fpt_sh[sp.shell_b * b_len..(sp.shell_b + 1) * b_len];
                                    let mut ga_target = GaScatter::BatchDirect {
                                        batch_ga: &mut batch_ga,
                                        touched_flag: &mut touched_flag,
                                        touched_list: &mut touched_list,
                                        n_b_len,
                                        off_a,
                                        off_b,
                                        b_len,
                                    };
                                    eval_3c_chunk_16(
                                        has_avx512,
                                        has_avx2,
                                        &pair_hc0_nz[pair_idx],
                                        sp,
                                        prim_slice,
                                        da_daa_opt,
                                        off_a,
                                        off_b,
                                        na,
                                        nb,
                                        nab,
                                        off_diag,
                                        mult_ab,
                                        same_ab,
                                        l_d2,
                                        n_herm_0,
                                        n_herm_d1,
                                        n_herm_d2,
                                        pass_omega,
                                        thresh,
                                        eta,
                                        dim,
                                        batch,
                                        f0_b,
                                        fpt_a,
                                        fpt_b,
                                        &mut r_buf_16,
                                        &mut blk_d1_16,
                                        &mut blk_d2_16,
                                        &mut local_ha2,
                                        &mut surv_g,
                                        &mut ga_target,
                                    );
                                }

                                let n_touched = touched_list.len();
                                if n_touched == 0 {
                                    continue;
                                }
                                if use_f32_3b {
                                    let t_kh0 = if profile { Some(std::time::Instant::now()) } else { None };
                                    ga_touched_f32.resize(n_touched * n_b_len, 0.0);
                                    for (ti, &y) in touched_list.iter().enumerate() {
                                        let src = &batch_ga[y * n_b_len..(y + 1) * n_b_len];
                                        let dst = &mut ga_touched_f32[ti * n_b_len..(ti + 1) * n_b_len];
                                        for (d, &s) in dst.iter_mut().zip(src.iter()) {
                                            *d = s as f32;
                                        }
                                    }
                                    if m > 0 {
                                        k_sub_f32.resize(n_touched * n * m, 0.0);
                                        gemm_nt_into_f32(
                                            n_touched * n,
                                            m,
                                            b_len,
                                            &ga_touched_f32,
                                            &batch_x_f32_3b[lb],
                                            &mut k_sub_f32,
                                        );
                                        for (ti, &y) in touched_list.iter().enumerate() {
                                            let sub_y = &k_sub_f32[ti * n * m..(ti + 1) * n * m];
                                            let mut lk = k_hat_locks[y].lock().expect("khat lock");
                                            for row in 0..n {
                                                let dst_r = &mut lk[row * n..(row + 1) * n];
                                                let src_r = &sub_y[row * m..(row + 1) * m];
                                                for (j, &mu) in batch.ao_indices.iter().enumerate() {
                                                    dst_r[mu] += src_r[j] as f64;
                                                }
                                            }
                                        }
                                    }
                                    if let Some(t0) = t_kh0 {
                                        khat_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                                    }
                                    let t_dt0 = if profile { Some(std::time::Instant::now()) } else { None };
                                    for &(x_start, x_end, ref fx_f32) in &fx_f32_3b {
                                        let x_c = x_end - x_start;
                                        fx_b_f32.resize(x_c * n_b_len, 0.0);
                                        for xi in 0..x_c {
                                            let fx_pts = &fx_f32[xi * n_pts_f..];
                                            let dst_x = &mut fx_b_f32[xi * n_b_len..(xi + 1) * n_b_len];
                                            for row in 0..n {
                                                dst_x[row * b_len..(row + 1) * b_len]
                                                    .copy_from_slice(&fx_pts[row * chunk_pts + off..row * chunk_pts + off + b_len]);
                                            }
                                        }
                                        dot_xy_f32.resize(x_c * n_touched, 0.0);
                                        gemm_nt_into_f32(
                                            x_c,
                                            n_touched,
                                            n_b_len,
                                            &fx_b_f32,
                                            &ga_touched_f32,
                                            &mut dot_xy_f32,
                                        );
                                        for xi in 0..x_c {
                                            let cx = x_start + xi;
                                            for (ti, &cy) in touched_list.iter().enumerate() {
                                                let v = eta * (dot_xy_f32[xi * n_touched + ti] as f64);
                                                local_hess_k[cx * dim + cy] += v;
                                                local_hess_k[cy * dim + cx] += v;
                                            }
                                        }
                                    }
                                    if let Some(t0) = t_dt0 {
                                        dot_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                                    }
                                } else {
                                    let t_kh0 = if profile { Some(std::time::Instant::now()) } else { None };
                                    ga_touched_f64.resize(n_touched * n_b_len, 0.0);
                                    for (ti, &y) in touched_list.iter().enumerate() {
                                        ga_touched_f64[ti * n_b_len..(ti + 1) * n_b_len]
                                            .copy_from_slice(&batch_ga[y * n_b_len..(y + 1) * n_b_len]);
                                    }
                                    if m > 0 {
                                        k_sub_f64.resize(n_touched * n * m, 0.0);
                                        gemm_nt_into(
                                            n_touched * n,
                                            m,
                                            b_len,
                                            &ga_touched_f64,
                                            &batch.x_mat,
                                            &mut k_sub_f64,
                                        );
                                        for (ti, &y) in touched_list.iter().enumerate() {
                                            let sub_y = &k_sub_f64[ti * n * m..(ti + 1) * n * m];
                                            let mut lk = k_hat_locks[y].lock().expect("khat lock");
                                            for row in 0..n {
                                                let dst_r = &mut lk[row * n..(row + 1) * n];
                                                let src_r = &sub_y[row * m..(row + 1) * m];
                                                for (j, &mu) in batch.ao_indices.iter().enumerate() {
                                                    dst_r[mu] += src_r[j];
                                                }
                                            }
                                        }
                                    }
                                    if let Some(t0) = t_kh0 {
                                        khat_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                                    }
                                    let t_dt0 = if profile { Some(std::time::Instant::now()) } else { None };
                                    for &(x_start, x_end, ref fx_f64) in &fx_slices_flat {
                                        let x_c = x_end - x_start;
                                        fx_b_f64.resize(x_c * n_b_len, 0.0);
                                        for xi in 0..x_c {
                                            let fx_pts = &fx_f64[xi * n_pts_f..];
                                            let dst_x = &mut fx_b_f64[xi * n_b_len..(xi + 1) * n_b_len];
                                            for row in 0..n {
                                                dst_x[row * b_len..(row + 1) * b_len]
                                                    .copy_from_slice(&fx_pts[row * chunk_pts + off..row * chunk_pts + off + b_len]);
                                            }
                                        }
                                        dot_xy_f64.resize(x_c * n_touched, 0.0);
                                        gemm_nt_into(
                                            x_c,
                                            n_touched,
                                            n_b_len,
                                            &fx_b_f64,
                                            &ga_touched_f64,
                                            &mut dot_xy_f64,
                                        );
                                        for xi in 0..x_c {
                                            let cx = x_start + xi;
                                            for (ti, &cy) in touched_list.iter().enumerate() {
                                                let v = eta * dot_xy_f64[xi * n_touched + ti];
                                                local_hess_k[cx * dim + cy] += v;
                                                local_hess_k[cy * dim + cx] += v;
                                            }
                                        }
                                    }
                                    if let Some(t0) = t_dt0 {
                                        dot_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                                    }
                                }
                                for &y in touched_list.iter() {
                                    touched_flag[y] = false;
                                }
                                touched_list.clear();
                            }
                            (local_ha2, local_hess_k)
                        })
                        .collect();

                    for (l_ha2, l_hk) in worker_accs {
                        for (d, &s) in hess_k.iter_mut().zip(l_ha2.iter()) {
                            *d += s;
                        }
                        for (d, &s) in hess_k.iter_mut().zip(l_hk.iter()) {
                            *d += s;
                        }
                    }
                    for (coord_y, lk) in k_hat_locks.into_iter().enumerate() {
                        let kh_y = lk.into_inner().expect("khat inner");
                        let dst = &mut k_hat_pass[coord_y * n * n..(coord_y + 1) * n * n];
                        for (d, &s) in dst.iter_mut().zip(kh_y.iter()) {
                            *d += s;
                        }
                    }
                    t_3c_khat_sum += (khat_ns.load(Ordering::Relaxed) as f64) * 1e-9 / (n_workers_3c as f64);
                    t_3c_dot_sum += (dot_ns.load(Ordering::Relaxed) as f64) * 1e-9 / (n_workers_3c as f64);
                } else {
                let ga_len = dim * n_pts_f;
                let use_f32_ga = gpu_hess_opt.is_some() && thresh >= 5e-12;
                if use_f32_ga {
                    if ga_f32_buf.len() < ga_len {
                        ga_f32_buf.resize(ga_len, 0.0);
                    }
                    ga_f32_buf[..ga_len].fill(0.0);
                } else {
                    if ga_flat_all_buf.len() < ga_len {
                        ga_flat_all_buf.resize(ga_len, 0.0);
                    }
                    ga_flat_all_buf[..ga_len].fill(0.0);
                }
                ha2_blk.fill(0.0);

                let mut cpu_pair_indices: Option<Vec<usize>> = None;
                let mut fmax_fallback: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
                let mut ran_gpu_3c = false;
                let mut ran_gpu_f32ga = false;
                if let Some((ref gpu_hess, ref high_l_pairs)) = gpu_hess_opt {
                    let f0_flat = &f0_flat_buf[..n * chunk_pts];
                    let mut flat_hatoms = Vec::with_capacity(chunk_pts);
                    for batch in batch_slice {
                        for &ha in &batch.host_atoms {
                            flat_hatoms.push(ha as i32);
                        }
                    }
                    let mut f0_max = vec![0.0f64; n];
                    for row in 0..n {
                        let mut mx = 0.0f64;
                        for &v in &f0_flat[row * chunk_pts..(row + 1) * chunk_pts] {
                            mx = mx.max(v.abs());
                        }
                        f0_max[row] = mx;
                    }
                    let gpu_ok = if use_f32_ga {
                        let ok = gpu_hess.run_chunk_f32ga(
                            &flat_coords,
                            &flat_hatoms,
                            f0_flat,
                            &f0_max,
                            eta,
                            chunk_pts,
                            n_atoms,
                            pass_omega,
                            thresh,
                            &mut ga_f32_buf[..ga_len],
                            &mut ha2_blk,
                        );
                        if ok {
                            ran_gpu_f32ga = true;
                        }
                        ok
                    } else {
                        if ga_flat_all_buf.len() < ga_len {
                            ga_flat_all_buf.resize(ga_len, 0.0);
                        }
                        gpu_hess.run_chunk(
                            &flat_coords,
                            &flat_hatoms,
                            f0_flat,
                            &f0_max,
                            eta,
                            chunk_pts,
                            n_atoms,
                            pass_omega,
                            thresh,
                            &mut ga_flat_all_buf[..ga_len],
                            &mut ha2_blk,
                        )
                    };
                    if gpu_ok {
                        self.inner
                            .gpu_kernel_invocations
                            .fetch_add(1, Ordering::Relaxed);
                        ran_gpu_3c = true;
                        if !high_l_pairs.is_empty() {
                            cpu_pair_indices = Some(high_l_pairs.clone());
                        }
                    } else {
                        self.inner
                            .gpu_fallback_invocations
                            .fetch_add(1, Ordering::Relaxed);
                        if pair_da_daa.len() != self.inner.pairs.len() {
                            pair_da_daa = self.build_pair_da_daa(basis);
                        }
                        if fmax_slice.is_empty() {
                            fmax_fallback = batch_slice
                                .iter()
                                .enumerate()
                                .map(|(bi, batch)| {
                                    let b_len = batch.coords.len();
                                    let mut f_sub = vec![0.0f64; self.inner.n_shells * b_len];
                                    let mut f_max = vec![0.0f64; self.inner.n_shells];
                                    fill_shell_f_bounds(
                                        &self.inner.shell_ao_ranges,
                                        &f0_slice[bi],
                                        b_len,
                                        &mut f_max,
                                        &mut f_sub,
                                    );
                                    (f_max, f_sub)
                                })
                                .collect();
                        }
                        if use_f32_ga {
                            if ga_flat_all_buf.len() < ga_len {
                                ga_flat_all_buf.resize(ga_len, 0.0);
                            }
                            ga_flat_all_buf[..ga_len].fill(0.0);
                        } else {
                            ga_flat_all_buf[..ga_len].fill(0.0);
                        }
                        ha2_blk.fill(0.0);
                        cpu_pair_indices = Some((0..self.inner.pairs.len()).collect());
                    }
                } else {
                    cpu_pair_indices = Some((0..self.inner.pairs.len()).collect());
                }

                if let Some(pair_list) = cpu_pair_indices {
                    let ga_locks: Vec<Mutex<Vec<f64>>> = (0..dim)
                        .map(|_| Mutex::new(vec![0.0f64; n * chunk_pts]))
                        .collect();
                    let ha2_lock = Mutex::new(vec![0.0f64; dim * dim]);

                    pair_list
                        .par_iter()
                        .for_each_init(
                            || {
                                (
                                    vec![[0.0f64; 16]; 560],
                                    vec![[0.0f64; 16]; 6 * 100],
                                    vec![[0.0f64; 16]; 21 * 100],
                                    vec![0.0f64; dim * dim],
                                    vec![usize::MAX; dim],
                                    Vec::<usize>::with_capacity(24),
                                    Vec::<f64>::new(),
                                    Vec::<(usize, bool)>::with_capacity(128),
                                )
                            },
                            |(r_buf_16, blk_d1_16, blk_d2_16, local_ha2, coord_to_slot, slot_coords, local_ga, surv_g),
                             &pair_idx| {
                                let sp = &self.inner.pairs[pair_idx];
                            let off_a = sp.ao_off_a;
                            let off_b = sp.ao_off_b;
                            let na = sp.na;
                            let nb = sp.nb;
                            let nab = na * nb;
                            let off_diag = off_a != off_b;
                            let mult_ab = if off_diag { 2.0 } else { 1.0 };
                            let same_ab = sp.atom_a == sp.atom_b;
                            let prim_slice =
                                &self.inner.prims[sp.prim_start..sp.prim_start + sp.n_prims];
                            let da_daa_opt = pair_da_daa[pair_idx].as_ref();

                            let l_d2 = sp.l_sum + 2;
                            let n_herm_0 = sp.n_herm;
                            let n_herm_d1 = n_hermite_terms(sp.l_sum + 1);
                            let n_herm_d2 = n_hermite_terms(l_d2);
                            if r_buf_16.len() < n_herm_d2 {
                                r_buf_16.resize(n_herm_d2, [0.0f64; 16]);
                            }
                            if blk_d1_16.len() < 6 * nab {
                                blk_d1_16.resize(6 * nab, [0.0f64; 16]);
                            }
                            if blk_d2_16.len() < 21 * nab {
                                blk_d2_16.resize(21 * nab, [0.0f64; 16]);
                            }
                            local_ha2.fill(0.0);
                            slot_coords.clear();
                            let stride_g = chunk_pts;
                            let blk_a_sz = na * stride_g;
                            let blk_b_sz = if off_diag { nb * stride_g } else { 0 };
                            let coord_blk_sz = blk_a_sz + blk_b_sz;
                            local_ga.clear();

                            for (lb, ((batch, &off), (fmax_sh, fpt_sh))) in batch_slice
                                .iter()
                                .zip(batch_pt_offsets.iter())
                                .zip(if !fmax_fallback.is_empty() { &fmax_fallback[..] } else { fmax_slice }.iter())
                                .enumerate()
                            {
                                let eff_b = sp.effective_bound(batch.center, batch.radius);
                                let fb_max = fmax_sh[sp.shell_a].max(fmax_sh[sp.shell_b]);
                                if eff_b * fb_max < thresh * 0.05 {
                                    continue;
                                }
                                let b_len = batch.coords.len();
                                let f0_b = &f0_slice[lb];
                                let fpt_a = &fpt_sh[sp.shell_a * b_len..(sp.shell_a + 1) * b_len];
                                let fpt_b = &fpt_sh[sp.shell_b * b_len..(sp.shell_b + 1) * b_len];
                                let mut ga_target = GaScatter::PairSlot {
                                    coord_to_slot,
                                    slot_coords,
                                    local_ga,
                                    stride_g,
                                    blk_a_sz,
                                    coord_blk_sz,
                                    off,
                                };

                                eval_3c_chunk_16(
                                    has_avx512,
                                    has_avx2,
                                    &pair_hc0_nz[pair_idx],
                                    sp,
                                    prim_slice,
                                    da_daa_opt,
                                    off_a,
                                    off_b,
                                    na,
                                    nb,
                                    nab,
                                    off_diag,
                                    mult_ab,
                                    same_ab,
                                    l_d2,
                                    n_herm_0,
                                    n_herm_d1,
                                    n_herm_d2,
                                    pass_omega,
                                    thresh,
                                    eta,
                                    dim,
                                    batch,
                                    f0_b,
                                    fpt_a,
                                    fpt_b,
                                    r_buf_16,
                                    blk_d1_16,
                                    blk_d2_16,
                                    local_ha2,
                                    surv_g,
                                    &mut ga_target,
                                );
                            }

                            for (slot, &coord) in slot_coords.iter().enumerate() {
                                coord_to_slot[coord] = usize::MAX;
                                let mut lk = ga_locks[coord].lock().expect("ga lock");
                                let src = &local_ga[slot * coord_blk_sz..(slot + 1) * coord_blk_sz];
                                for ia in 0..na {
                                    let dst_row =
                                        &mut lk[(off_a + ia) * stride_g..(off_a + ia + 1) * stride_g];
                                    let src_row = &src[ia * stride_g..(ia + 1) * stride_g];
                                    for g in 0..stride_g {
                                        dst_row[g] += src_row[g];
                                    }
                                }
                                if off_diag {
                                    for ib in 0..nb {
                                        let dst_row =
                                            &mut lk[(off_b + ib) * stride_g..(off_b + ib + 1) * stride_g];
                                        let src_row =
                                            &src[blk_a_sz + ib * stride_g..blk_a_sz + (ib + 1) * stride_g];
                                        for g in 0..stride_g {
                                            dst_row[g] += src_row[g];
                                        }
                                    }
                                }
                            }

                            if local_ha2.iter().any(|&v| v != 0.0) {
                                let mut hl = ha2_lock.lock().expect("ha2 lock");
                                for (d, s) in hl.iter_mut().zip(local_ha2.iter()) {
                                    *d += *s;
                                }
                            }
                        },
                    );

                let cpu_ha2 = ha2_lock.into_inner().expect("ha2 inner");
                for (d, s) in ha2_blk.iter_mut().zip(cpu_ha2.iter()) {
                    *d += *s;
                }
                for (coord_y, lk) in ga_locks.into_iter().enumerate() {
                    let ga_y = lk.into_inner().expect("ga inner");
                    if ran_gpu_f32ga {
                        let dst = &mut ga_f32_buf[coord_y * n_pts_f..(coord_y + 1) * n_pts_f];
                        for (d, s) in dst.iter_mut().zip(ga_y.iter()) {
                            *d += *s as f32;
                        }
                    } else if ran_gpu_3c {
                        let dst = &mut ga_flat_all_buf[coord_y * n_pts_f..(coord_y + 1) * n_pts_f];
                        for (d, s) in dst.iter_mut().zip(ga_y.iter()) {
                            *d += *s;
                        }
                    } else {
                        ga_flat_all_buf[coord_y * n_pts_f..(coord_y + 1) * n_pts_f]
                            .copy_from_slice(&ga_y);
                    }
                }
                } // end if let Some(pair_list)

                for (d, s) in hess_k.iter_mut().zip(ha2_blk.iter()) {
                    *d += *s;
                }

                // Contract ga into k_hat_pass and (fx_slices_flat)^T G_A^{(y)}
                let t_3c_khat0 = std::time::Instant::now();
                if ran_gpu_f32ga {
                    let ga_f32_all = &ga_f32_buf[..ga_len];
                    accum_khat_batches_f32(
                        n,
                        chunk_pts,
                        n_pts_f,
                        batch_slice,
                        &batch_pt_offsets,
                        &batch_x_f32_3b,
                        ga_f32_all,
                        0,
                        dim,
                        &mut k_hat_pass,
                    );
                    t_3c_khat_sum += t_3c_khat0.elapsed().as_secs_f64();

                    let t_3c_dot0 = std::time::Instant::now();
                    let mut dot_pairs: Vec<(usize, usize, usize, usize, &[f32])> = Vec::new();
                    for y_start in (0..dim).step_by(v_chunk_sz) {
                        let y_end = (y_start + v_chunk_sz).min(dim);
                        for &(x_start, x_end, ref fx_f32) in &fx_f32_3b {
                            dot_pairs.push((x_start, x_end, y_start, y_end, fx_f32.as_slice()));
                        }
                    }
                    let dot_results: Vec<(usize, usize, usize, usize, Vec<f32>)> = dot_pairs
                        .into_par_iter()
                        .map(|(x_start, x_end, y_start, y_end, fx_f32)| {
                            let x_c = x_end - x_start;
                            let y_c = y_end - y_start;
                            let ga_flat = &ga_f32_all[y_start * n_pts_f..y_end * n_pts_f];
                            let mut dot_xy = vec![0.0f32; x_c * y_c];
                            gemm_nt_into_f32(x_c, y_c, n_pts_f, fx_f32, ga_flat, &mut dot_xy);
                            (x_start, x_c, y_start, y_c, dot_xy)
                        })
                        .collect();
                    for (x_start, x_c, y_start, y_c, dot_xy) in dot_results {
                        for xi in 0..x_c {
                            let cx = x_start + xi;
                            for yi in 0..y_c {
                                let cy = y_start + yi;
                                let v = eta * dot_xy[xi * y_c + yi] as f64;
                                hess_k[cx * dim + cy] += v;
                                hess_k[cy * dim + cx] += v;
                            }
                        }
                    }
                    t_3c_dot_sum += t_3c_dot0.elapsed().as_secs_f64();
                } else if use_f32_3b {
                let ga_f32_all: Vec<f32> = ga_flat_all_buf[..ga_len].par_iter().map(|&v| v as f32).collect();
                let k_hat_ga_vecs: Vec<Vec<f64>> = (0..dim)
                    .into_par_iter()
                    .map(|coord_y| {
                        let ga_pts = &ga_f32_all[coord_y * n_pts_f..(coord_y + 1) * n_pts_f];
                        let mut k_hat_y = vec![0.0f64; n * n];
                        let mut g_b = Vec::<f32>::new();
                        let mut k_sub = Vec::<f32>::new();
                        for (bi, (batch, &off)) in batch_slice.iter().zip(batch_pt_offsets.iter()).enumerate() {
                            let m = batch.ao_indices.len();
                            let b_len = batch.coords.len();
                            g_b.resize(n * b_len, 0.0);
                            for row in 0..n {
                                g_b[row * b_len..(row + 1) * b_len]
                                    .copy_from_slice(&ga_pts[row * chunk_pts + off..row * chunk_pts + off + b_len]);
                            }
                            k_sub.resize(n * m, 0.0);
                            gemm_nt_into_f32(n, m, b_len, &g_b, &batch_x_f32_3b[bi], &mut k_sub);
                            for row in 0..n {
                                for (j, &mu) in batch.ao_indices.iter().enumerate() {
                                    k_hat_y[row * n + mu] += k_sub[row * m + j] as f64;
                                }
                            }
                        }
                        k_hat_y
                    })
                    .collect();
                for (coord_y, k_hat_y) in k_hat_ga_vecs.into_iter().enumerate() {
                    let dst = &mut k_hat_pass[coord_y * n * n..(coord_y + 1) * n * n];
                    for (d, &s) in dst.iter_mut().zip(k_hat_y.iter()) {
                        *d += s;
                    }
                }
                t_3c_khat_sum += t_3c_khat0.elapsed().as_secs_f64();

                let t_3c_dot0 = std::time::Instant::now();
                let mut dot_pairs: Vec<(usize, usize, usize, usize, &[f32])> = Vec::new();
                for y_start in (0..dim).step_by(v_chunk_sz) {
                    let y_end = (y_start + v_chunk_sz).min(dim);
                    for &(x_start, x_end, ref fx_f32) in &fx_f32_3b {
                        dot_pairs.push((x_start, x_end, y_start, y_end, fx_f32.as_slice()));
                    }
                }
                let dot_results: Vec<(usize, usize, usize, usize, Vec<f32>)> = dot_pairs
                    .into_par_iter()
                    .map(|(x_start, x_end, y_start, y_end, fx_f32)| {
                        let x_c = x_end - x_start;
                        let y_c = y_end - y_start;
                        let ga_flat = &ga_f32_all[y_start * n_pts_f..y_end * n_pts_f];
                        let mut dot_xy = vec![0.0f32; x_c * y_c];
                        gemm_nt_into_f32(x_c, y_c, n_pts_f, fx_f32, ga_flat, &mut dot_xy);
                        (x_start, x_c, y_start, y_c, dot_xy)
                    })
                    .collect();
                for (x_start, x_c, y_start, y_c, dot_xy) in dot_results {
                    for xi in 0..x_c {
                        let cx = x_start + xi;
                        for yi in 0..y_c {
                            let cy = y_start + yi;
                            let v = eta * dot_xy[xi * y_c + yi] as f64;
                            hess_k[cx * dim + cy] += v;
                            hess_k[cy * dim + cx] += v;
                        }
                    }
                }
                t_3c_dot_sum += t_3c_dot0.elapsed().as_secs_f64();
                } else {
                let ga_flat_all = &ga_flat_all_buf[..ga_len];
                let k_hat_ga_vecs: Vec<Vec<f64>> = (0..dim)
                    .into_par_iter()
                    .map(|coord_y| {
                        let ga_pts = &ga_flat_all[coord_y * n_pts_f..(coord_y + 1) * n_pts_f];
                        let mut k_hat_y = vec![0.0f64; n * n];
                        let mut g_b = Vec::new();
                        let mut k_sub = Vec::new();
                        for (batch, &off) in batch_slice.iter().zip(batch_pt_offsets.iter()) {
                            let m = batch.ao_indices.len();
                            let b_len = batch.coords.len();
                            g_b.resize(n * b_len, 0.0);
                            for row in 0..n {
                                g_b[row * b_len..(row + 1) * b_len]
                                    .copy_from_slice(&ga_pts[row * chunk_pts + off..row * chunk_pts + off + b_len]);
                            }
                            k_sub.resize(n * m, 0.0);
                            gemm_nt_into(n, m, b_len, &g_b, &batch.x_mat, &mut k_sub);
                            for row in 0..n {
                                for (j, &mu) in batch.ao_indices.iter().enumerate() {
                                    k_hat_y[row * n + mu] += k_sub[row * m + j];
                                }
                            }
                        }
                        k_hat_y
                    })
                    .collect();
                for (coord_y, k_hat_y) in k_hat_ga_vecs.into_iter().enumerate() {
                    let dst = &mut k_hat_pass[coord_y * n * n..(coord_y + 1) * n * n];
                    for (d, &s) in dst.iter_mut().zip(k_hat_y.iter()) {
                        *d += s;
                    }
                }
                t_3c_khat_sum += t_3c_khat0.elapsed().as_secs_f64();

                let t_3c_dot0 = std::time::Instant::now();
                let mut dot_pairs: Vec<(usize, usize, usize, usize, &[f64])> = Vec::new();
                for y_start in (0..dim).step_by(v_chunk_sz) {
                    let y_end = (y_start + v_chunk_sz).min(dim);
                    let ga_flat = &ga_flat_all[y_start * n_pts_f..y_end * n_pts_f];
                    for &(x_start, x_end, ref fx_flat) in &fx_slices_flat {
                        dot_pairs.push((x_start, x_end, y_start, y_end, fx_flat.as_slice()));
                        let _ = ga_flat;
                    }
                }
                let dot_results: Vec<(usize, usize, usize, usize, Vec<f64>)> = dot_pairs
                    .into_par_iter()
                    .map(|(x_start, x_end, y_start, y_end, fx_flat)| {
                        let x_c = x_end - x_start;
                        let y_c = y_end - y_start;
                        let ga_flat = &ga_flat_all[y_start * n_pts_f..y_end * n_pts_f];
                        let mut dot_xy = vec![0.0f64; x_c * y_c];
                        gemm_nt_into(x_c, y_c, n_pts_f, fx_flat, ga_flat, &mut dot_xy);
                        (x_start, x_c, y_start, y_c, dot_xy)
                    })
                    .collect();
                for (x_start, x_c, y_start, y_c, dot_xy) in dot_results {
                    for xi in 0..x_c {
                        let cx = x_start + xi;
                        for yi in 0..y_c {
                            let cy = y_start + yi;
                            let v = eta * dot_xy[xi * y_c + yi];
                            hess_k[cx * dim + cy] += v;
                            hess_k[cy * dim + cx] += v;
                        }
                    }
                }
                t_3c_dot_sum += t_3c_dot0.elapsed().as_secs_f64();
                }
                }
                t_3c_sum += t_3c0.elapsed().as_secs_f64();
                if profile && chunk_idx == 0 {
                    eprintln!("[cosx_hess_stage] chunk0_done: 3c_cum={t_3c_sum:.3}s (khat={t_3c_khat_sum:.3}s dot={t_3c_dot_sum:.3}s)");
                }
                chunk_idx += 1;
            }
            if profile {
                let md_s = PROF_3C_MD_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9;
                let contr_s =
                    PROF_3C_CONTR_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9;
                let scat_s =
                    PROF_3C_SCATTER_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9;
                let n_chk = PROF_3C_CHUNKS.load(std::sync::atomic::Ordering::Relaxed);
                eprintln!("[cosx_hess_stage] pass_done: 3a={t_3a_sum:.3}s fx={t_fx_sum:.3}s 3b={t_3b_sum:.3}s 3c={t_3c_sum:.3}s (3c_khat={t_3c_khat_sum:.3}s 3c_dot={t_3c_dot_sum:.3}s) [3c_detail cpu_thread_sum: chunks={n_chk} md={md_s:.3}s contr={contr_s:.3}s scatter={scat_s:.3}s]");
            }

            for wid in 0..n_workers_3a {
                for (d, &s) in k_hat_0_pass.iter_mut().zip(kh0_workers[wid].iter()) {
                    *d += s;
                }
                for (d, &s) in hess_k.iter_mut().zip(hess3a_workers[wid].iter()) {
                    *d += s;
                }
            }
            drop(kh0_workers);
            drop(hess3a_workers);
            drop(sc_workers);

            // Contract accumulated Term 3a K_hat against P_r^{(y)} ONCE per pass via BLAS3 GEMM,
            // and merge Term 3a K_hat into k_hat_pass.
            let mut cross_xy = vec![0.0f64; dim * dim];
            if use_shared_khat3a {
                let kh_list: Vec<Vec<f64>> = k_hat_3a_locks
                    .into_iter()
                    .map(|lk| lk.into_inner().expect("khat_3a inner"))
                    .collect();
                let y_chunk = 32usize;
                let mut p_r_chunk = Vec::<f64>::new();
                for y0 in (0..dim).step_by(y_chunk) {
                    let y1 = (y0 + y_chunk).min(dim);
                    let yc = y1 - y0;
                    p_r_chunk.resize(yc * n * n, 0.0);
                    for (yi, y) in (y0..y1).enumerate() {
                        p_r_chunk[yi * n * n..(yi + 1) * n * n].copy_from_slice(&p_r_derivs[y]);
                    }
                    cross_xy
                        .par_chunks_exact_mut(dim)
                        .zip(kh_list.par_iter())
                        .for_each(|(c_row, kh_x)| {
                            gemm_nt_into(1, yc, n * n, kh_x, &p_r_chunk, &mut c_row[y0..y1]);
                        });
                }
                k_hat_pass
                    .par_chunks_exact_mut(n * n)
                    .zip(kh_list.into_par_iter())
                    .for_each(|(dst, kh_x)| {
                        for (d, s) in dst.iter_mut().zip(kh_x.into_iter()) {
                            *d += s;
                        }
                    });
            } else {
                for hw in &kh3a_workers {
                    for (d, &s) in k_hat_3a_pass.iter_mut().zip(hw.iter()) {
                        *d += s;
                    }
                }
                drop(kh3a_workers);
                let mut p_r_flat = vec![0.0f64; dim * n * n];
                for y in 0..dim {
                    p_r_flat[y * n * n..(y + 1) * n * n].copy_from_slice(&p_r_derivs[y]);
                }
                gemm_nt_into(dim, dim, n * n, &k_hat_3a_pass, &p_r_flat, &mut cross_xy);
                for (d, &s) in k_hat_pass.iter_mut().zip(k_hat_3a_pass.iter()) {
                    *d += s;
                }
            }
            for x in 0..dim {
                for y in 0..dim {
                    let v = eta * cross_xy[x * dim + y];
                    hess_k[x * dim + y] += v;
                    hess_k[y * dim + x] += v;
                }
            }

            // Apply R_fit^T ONCE per coordinate IN-PLACE over k_hat_pass and combine K_hat_0 * (R^{(x)})^T.
            k_hat_pass
                .par_chunks_exact_mut(n * n)
                .enumerate()
                .for_each(|(coord, kh)| {
                    let mut kb = vec![0.0f64; n * n];
                    gemm_nt_into(n, n, n, kh, &self.inner.r_fit, &mut kb);
                    for v in &mut kb {
                        *v *= eta;
                    }
                    if let Some(ref rf_ref) = rf {
                        let mut kr_t = vec![0.0f64; n * n];
                        gemm_nt_into(n, n, n, &k_hat_0_pass, &rf_ref.r_derivs[coord], &mut kr_t);
                        for (d, &s) in kb.iter_mut().zip(kr_t.iter()) {
                            *d += s;
                        }
                    }
                    kh.copy_from_slice(&kb);
                });
            if k_bar_accum.is_empty() {
                k_bar_accum = k_hat_pass;
            } else {
                for (d, s) in k_bar_accum.iter_mut().zip(k_hat_pass.into_iter()) {
                    *d += s;
                }
            }
            for (d, &s) in k_hat_0_total.iter_mut().zip(k_hat_0_pass.iter()) {
                *d += s;
            }
        }

        drop(f_0_all);
        drop(p_r_derivs);
        drop(pair_da_daa);
        drop(gpu_hess_opt);

        // 4. R^{(xy)} overlap-fit 2nd-order contribution via Tr((R^{(xy)})^T * r_bar_total):
        // Recall sum_g G_0^T (P R^{(xy)} X_g) = Tr((R^{(xy)})^T P K_hat_0_total).
        gemm_nn_into(n, n, n, p_sl, &k_hat_0_total, &mut r_bar_total);
        if let (Some(ref factors), Some(ref rf_ref)) = (&self.inner.overlap_factors, &rf) {
            let (s_bar, s_num_bar) = sym_overlap_fit_adjoint(&r_bar_total, Some(factors), n);
            let h_s_exact = trace_overlap_hessian(basis, &s_bar, n_atoms);

            // Tr(S_num^{(xy)} s_num_bar) over batches
            let h_snum_2nd: Vec<f64> = self
                .inner
                .batches
                .par_iter()
                .enumerate()
                .fold(
                    || vec![0.0f64; dim * dim],
                    |mut local_h, (b_idx_snum, batch)| {
                        let local_wds: Vec<CosxWeightDeriv>;
                        let wds: &[CosxWeightDeriv] = if cache_w_derivs {
                            &batch_w_derivs[b_idx_snum]
                        } else {
                            local_wds = batch
                                .coords
                                .iter()
                                .enumerate()
                                .map(|(g, &c)| {
                                    eval_w_deriv(batch.host_atoms[g], c, batch.raw_weights[g])
                                })
                                .collect();
                            &local_wds
                        };
                        let m = batch.ao_indices.len();
                        let b_len = batch.coords.len();
                        let mut s_sub = vec![0.0f64; m * m];
                        for (i, &mui) in batch.ao_indices.iter().enumerate() {
                            for (j, &muj) in batch.ao_indices.iter().enumerate() {
                                s_sub[i * m + j] = s_num_bar[mui * n + muj];
                            }
                        }
                        let mut phi = vec![0.0f64; m * b_len];
                        let mut gphi = vec![[0.0f64; 3]; m * b_len];
                        let mut hphi = vec![[0.0f64; 6]; m * b_len];
                        eval_batch_ao_vals_grads_hess(&ao_shells, batch, &mut phi, &mut gphi, &mut hphi);

                        let mut s_phi = vec![0.0f64; m * b_len];
                        gemm_nn_into(m, b_len, m, &s_sub, &phi, &mut s_phi);

                        let mut grad_ps = vec![0.0f64; dim];
                        let mut active_ao_atoms = Vec::with_capacity(n_atoms);
                        let mut atom_flag = vec![false; n_atoms];
                        let mut h_cross_nh = vec![0.0f64; dim * dim];
                        let mut s_dphi = vec![0.0f64; m];
                        let mut row_atoms = Vec::with_capacity(m);
                        for &sh_idx in &batch.cand_shell_indices {
                            let sh = &ao_shells[sh_idx];
                            let nf = sh.n_functions();
                            let at = sh.atom_index;
                            for _ in 0..nf {
                                row_atoms.push(at);
                            }
                        }

                        for g in 0..b_len {
                            let w_g = batch.weights[g];
                            let host = batch.host_atoms[g];
                            let wd = &wds[g];
                            let mut phi_s_phi = 0.0;
                            for r in 0..m {
                                phi_s_phi += phi[r * b_len + g] * s_phi[r * b_len + g];
                            }

                            // 1st derivs of phi^T s_num_bar phi -> 2 * (phi^(x))^T s_phi
                            grad_ps.fill(0.0);
                            active_ao_atoms.clear();
                            let mut local_a = 0usize;
                            for &sh_idx in &batch.cand_shell_indices {
                                let sh = &ao_shells[sh_idx];
                                let nf = sh.n_functions();
                                let at = sh.atom_index;
                                if at != host && !atom_flag[at] {
                                    atom_flag[at] = true;
                                    active_ao_atoms.push(at);
                                }
                                for ic in 0..nf {
                                    let r = local_a + ic;
                                    let sr = s_phi[r * b_len + g];
                                    if at != host {
                                        for q in 0..3 {
                                            let dv = -2.0 * gphi[r * b_len + g][q] * sr;
                                            grad_ps[at * 3 + q] += dv;
                                            grad_ps[host * 3 + q] -= dv;
                                        }
                                        // Same-atom 2nd deriv of phi_r contracted with s_phi[r]:
                                        for q in 0..3 {
                                            for p in q..3 {
                                                let hv = 2.0 * w_g * hphi[r * b_len + g][sym3x3_idx(q, p)] * sr;
                                                let aq = at * 3 + q;
                                                let ap = at * 3 + p;
                                                let hq = host * 3 + q;
                                                let hp = host * 3 + p;
                                                local_h[aq * dim + ap] += hv;
                                                local_h[hq * dim + hp] += hv;
                                                local_h[aq * dim + hp] -= hv;
                                                local_h[hq * dim + ap] -= hv;
                                                if q != p {
                                                    local_h[ap * dim + aq] += hv;
                                                    local_h[hp * dim + hq] += hv;
                                                    local_h[ap * dim + hq] -= hv;
                                                    local_h[hp * dim + aq] -= hv;
                                                }
                                            }
                                        }
                                    }
                                }
                                local_a += nf;
                            }

                            // Cross AO term 2 w_g (phi^(x))^T s_sub phi^(y) for non-host pairs, then host translation
                            for &a in &active_ao_atoms {
                                for q in 0..3 {
                                    s_dphi.fill(0.0);
                                    for r in 0..m {
                                        if row_atoms[r] != a {
                                            continue;
                                        }
                                        let grq = -gphi[r * b_len + g][q];
                                        for c in 0..m {
                                            s_dphi[c] += grq * s_sub[r * m + c];
                                        }
                                    }
                                    for c in 0..m {
                                        let sh_c = row_atoms[c];
                                        if sh_c == host {
                                            continue;
                                        }
                                        let wsc = 2.0 * w_g * s_dphi[c];
                                        for p in 0..3 {
                                            let gcp = -gphi[c * b_len + g][p];
                                            h_cross_nh[(a * 3 + q) * dim + (sh_c * 3 + p)] += wsc * gcp;
                                        }
                                    }
                                }
                            }
                            for &a in &active_ao_atoms {
                                atom_flag[a] = false;
                                for q in 0..3 {
                                    for &ab in &active_ao_atoms {
                                        for p in 0..3 {
                                            let idx = (a * 3 + q) * dim + (ab * 3 + p);
                                            let v = h_cross_nh[idx];
                                            h_cross_nh[idx] = 0.0;
                                            let aq = a * 3 + q;
                                            let bp = ab * 3 + p;
                                            let hq = host * 3 + q;
                                            let hp = host * 3 + p;
                                            local_h[aq * dim + bp] += v;
                                            local_h[hq * dim + bp] -= v;
                                            local_h[aq * dim + hp] -= v;
                                            local_h[hq * dim + hp] += v;
                                        }
                                    }
                                }
                            }

                            // Weight terms: w^(xy) phi_s_phi + w^(x) grad_ps[y] + w^(y) grad_ps[x]
                            let k_w = wd.active_atoms.len();
                            let d_w = 3 * k_w;
                            for ca in 0..k_w {
                                let a = wd.active_atoms[ca];
                                for q in 0..3 {
                                    let x = a * 3 + q;
                                    let wx = wd.grad_active[ca][q];
                                    for y in 0..dim {
                                        local_h[x * dim + y] += wx * grad_ps[y];
                                        local_h[y * dim + x] += wx * grad_ps[y];
                                    }
                                    for cb in ca..k_w {
                                        let ab = wd.active_atoms[cb];
                                        for p in 0..3 {
                                            if ca == cb && p < q {
                                                continue;
                                            }
                                            let y = ab * 3 + p;
                                            let wxy = wd.hess_active[(ca * 3 + q) * d_w + (cb * 3 + p)]
                                                * phi_s_phi;
                                            local_h[x * dim + y] += wxy;
                                            if x != y {
                                                local_h[y * dim + x] += wxy;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        local_h
                    },
                )
                .reduce(
                    || vec![0.0f64; dim * dim],
                    |mut a, b| {
                        for (d, s) in a.iter_mut().zip(b.iter()) {
                            *d += *s;
                        }
                        a
                    },
                );

            drop(batch_w_derivs);
            let h_bilin = eval_r_bilinear_second_deriv(
                rf_ref,
                factors,
                ds,
                &r_bar_total,
                &s_bar,
                &s_num_bar,
                n,
            );
            for idx in 0..(dim * dim) {
                hess_k[idx] += h_s_exact.data[idx] + h_bilin.data[idx] + h_snum_2nd[idx];
            }
        } else {
            drop(batch_w_derivs);
        }

        drop(rf);
        // Symmetrize K_skel and H_k (freeing k_bar_accum immediately via k_skel construction)
        if k_bar_accum.is_empty() {
            k_bar_accum.resize(dim * n * n, 0.0);
        }
        let k_skel: Vec<Matrix2D> = (0..dim)
            .map(|x| {
                let mut m = Matrix2D {
                    rows: n,
                    cols: n,
                    data: k_bar_accum[x * n * n..(x + 1) * n * n].to_vec(),
                };
                symmetrize_matrix(&mut m);
                m
            })
            .collect();
        drop(k_bar_accum);
        let mut h_out = Matrix2D {
            rows: dim,
            cols: dim,
            data: hess_k,
        };
        symmetrize_matrix(&mut h_out);
        (k_skel, h_out)
    }

    fn build_pair_da_daa(&self, basis: &BasisSet) -> Vec<Option<CosxPairDaDaa>> {
        self.inner
            .pairs
            .par_iter()
            .map(|sp| {
                if sp.atom_a == sp.atom_b {
                    return None;
                }
                let sh_a = &basis.shells[sp.shell_a];
                let sh_b = &basis.shells[sp.shell_b];
                let comps_a = sh_a.components();
                let comps_b = sh_b.components();
                let na = comps_a.len();
                let nb = comps_b.len();
                let nab = na * nb;
                let la = sh_a.shell_type.angular_momentum() as usize;
                let lb = sh_b.shell_type.angular_momentum() as usize;
                let la_tab = la + 2;
                let n_herm_d1 = n_hermite_terms(sp.l_sum + 1);
                let n_herm_d2 = n_hermite_terms(sp.l_sum + 2);

                let mut prims_out = Vec::new();
                let mut prims_nz_out = Vec::new();
                for (ia_p, pa) in sh_a.primitives.iter().enumerate() {
                    for (ib_p, pb) in sh_b.primitives.iter().enumerate() {
                        let gp = GaussianPair::new(pa.exponent, sh_a.center, pb.exponent, sh_b.center);
                        if gp.kab < 1e-18 {
                            continue;
                        }
                        let alpha = pa.exponent;
                        let ex = hermite_1d_table(la_tab, lb, gp.pa[0], gp.pb[0], gp.gamma);
                        let ey = hermite_1d_table(la_tab, lb, gp.pa[1], gp.pb[1], gp.gamma);
                        let ez = hermite_1d_table(la_tab, lb, gp.pa[2], gp.pb[2], gp.gamma);

                        let mut da: [Vec<f64>; 3] =
                            std::array::from_fn(|_| vec![0.0f64; nab * n_herm_d1]);
                        let mut daa: [Vec<f64>; 6] =
                            std::array::from_fn(|_| vec![0.0f64; nab * n_herm_d2]);

                        for (ia, &ca) in comps_a.iter().enumerate() {
                            let wa = pa.coeff * sh_a.primitive_norm_for(ia_p, ca);
                            let ca_s = ca.map(|v| v as isize);
                            for (ib, &cb) in comps_b.iter().enumerate() {
                                let w = wa * pb.coeff * sh_b.primitive_norm_for(ib_p, cb);
                                let cb_s = cb.map(|v| v as isize);
                                let ab = ia * nb + ib;

                                for q in 0..3 {
                                    for (c, l) in deriv1_ladder(ca[q] as usize, alpha) {
                                        let mut cmod = ca_s;
                                        cmod[q] = l;
                                        add_shifted_cosx_h(
                                            &ex,
                                            &ey,
                                            &ez,
                                            la_tab,
                                            lb,
                                            cmod,
                                            cb_s,
                                            w * c,
                                            &mut da[q][ab * n_herm_d1..(ab + 1) * n_herm_d1],
                                        );
                                    }
                                    for p in q..3 {
                                        let s_idx = sym3x3_idx(q, p);
                                        if q == p {
                                            for (c, l) in deriv2_same_ladder(ca[q] as usize, alpha) {
                                                let mut cmod = ca_s;
                                                cmod[q] = l;
                                                add_shifted_cosx_h(
                                                    &ex,
                                                    &ey,
                                                    &ez,
                                                    la_tab,
                                                    lb,
                                                    cmod,
                                                    cb_s,
                                                    w * c,
                                                    &mut daa[s_idx]
                                                        [ab * n_herm_d2..(ab + 1) * n_herm_d2],
                                                );
                                            }
                                        } else {
                                            for (c1, l1) in deriv1_ladder(ca[q] as usize, alpha) {
                                                for (c2, l2) in deriv1_ladder(ca[p] as usize, alpha)
                                                {
                                                    let mut cmod = ca_s;
                                                    cmod[q] = l1;
                                                    cmod[p] = l2;
                                                    add_shifted_cosx_h(
                                                        &ex,
                                                        &ey,
                                                        &ez,
                                                        la_tab,
                                                        lb,
                                                        cmod,
                                                        cb_s,
                                                        w * c1 * c2,
                                                        &mut daa[s_idx]
                                                            [ab * n_herm_d2..(ab + 1) * n_herm_d2],
                                                    );
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        let da_nz: [Vec<Vec<(u16, f64)>>; 3] = std::array::from_fn(|q| {
                            (0..nab)
                                .map(|ab| {
                                    da[q][ab * n_herm_d1..(ab + 1) * n_herm_d1]
                                        .iter()
                                        .enumerate()
                                        .filter_map(|(h, &v)| if v != 0.0 { Some((h as u16, v)) } else { None })
                                        .collect()
                                })
                                .collect()
                        });
                        let daa_nz: [Vec<Vec<(u16, f64)>>; 6] = std::array::from_fn(|qp| {
                            (0..nab)
                                .map(|ab| {
                                    daa[qp][ab * n_herm_d2..(ab + 1) * n_herm_d2]
                                        .iter()
                                        .enumerate()
                                        .filter_map(|(h, &v)| if v != 0.0 { Some((h as u16, v)) } else { None })
                                        .collect()
                                })
                                .collect()
                        });
                        prims_out.push((da, daa));
                        prims_nz_out.push(CosxPrimNz { da_nz, daa_nz });
                    }
                }
                Some(CosxPairDaDaa {
                    prims: prims_out,
                    prims_nz: prims_nz_out,
                })
            })
            .collect()
    }

    /// Flat-buffer variant of `eval_a_chunk_batch` avoiding host repacking on GPU and redundant allocations on CPU.
    #[allow(clippy::too_many_arguments)]
    fn eval_a_chunk_flat(
        &self,
        batch_slice: &[CosxSpatialBatch],
        batch_pt_offsets: &[usize],
        flat_coords: &[f64],
        chunk_pts: usize,
        f_chunk: &[f64],
        v_c: usize,
        omega: Option<f64>,
        thresh: f64,
    ) -> Vec<f64> {
        let n = self.inner.n_ao;
        let vec_elems = n * chunk_pts;
        if let Some(ref gpu) = self.inner.gpu_ctx {
            let mut ao_max = vec![0.0f64; n];
            ao_max.par_iter_mut().enumerate().for_each(|(row, dst)| {
                let mut mx = 0.0f64;
                for vi in 0..v_c {
                    let sl = &f_chunk[vi * vec_elems + row * chunk_pts
                        ..vi * vec_elems + (row + 1) * chunk_pts];
                    for &v in sl {
                        let av = v.abs();
                        if av > mx {
                            mx = av;
                        }
                    }
                }
                *dst = mx;
            });
            let mut g_chunk = vec![0.0f64; v_c * vec_elems];
            if gpu.contract_chunk_batch(
                flat_coords,
                f_chunk,
                &ao_max,
                &mut g_chunk,
                chunk_pts,
                v_c,
                omega,
                thresh,
            ) {
                self.inner
                    .gpu_kernel_invocations
                    .fetch_add(1, Ordering::Relaxed);
                return g_chunk;
            }
            self.inner
                .gpu_fallback_invocations
                .fetch_add(1, Ordering::Relaxed);
        }

        // CPU fallback directly unpacking per-batch slices from flat `f_chunk`
        let mut out_vecs = vec![0.0f64; v_c * vec_elems];
        let g_batches: Vec<Vec<Vec<f64>>> = batch_slice
            .par_iter()
            .zip(batch_pt_offsets.par_iter())
            .map(|(batch, &off)| {
                let b_len = batch.coords.len();
                let mut f_b_vecs = vec![vec![0.0f64; n * b_len]; v_c];
                for vi in 0..v_c {
                    let src_v = &f_chunk[vi * vec_elems..(vi + 1) * vec_elems];
                    let dst_b = &mut f_b_vecs[vi];
                    for row in 0..n {
                        dst_b[row * b_len..(row + 1) * b_len]
                            .copy_from_slice(&src_v[row * chunk_pts + off..row * chunk_pts + off + b_len]);
                    }
                }
                let f_slices: Vec<&[f64]> = f_b_vecs.iter().map(|v| v.as_slice()).collect();
                let mut g_b = vec![vec![0.0f64; n * b_len]; v_c];
                let mut g_slices: Vec<&mut [f64]> =
                    g_b.iter_mut().map(|v| v.as_mut_slice()).collect();
                let (std_w, lr_w) = if omega.is_some() {
                    (0.0, 1.0)
                } else {
                    (1.0, 0.0)
                };
                self.contract_a_cpu_chunk_slices(
                    batch.center,
                    batch.radius,
                    &batch.coords,
                    &f_slices,
                    &mut g_slices,
                    std_w,
                    lr_w,
                    omega,
                    thresh,
                );
                g_b
            })
            .collect();

        for (bi, g_b) in g_batches.iter().enumerate() {
            let b_len = batch_slice[bi].coords.len();
            let off = batch_pt_offsets[bi];
            for vi in 0..v_c {
                let dst_v = &mut out_vecs[vi * vec_elems..(vi + 1) * vec_elems];
                for row in 0..n {
                    dst_v[row * chunk_pts + off..row * chunk_pts + off + b_len]
                        .copy_from_slice(&g_b[vi][row * b_len..(row + 1) * b_len]);
                }
            }
        }
        out_vecs
    }

    /// Pure-FP32 I/O variant of `eval_a_chunk_flat` halving PCIe transfers and skipping GPU f32<->f64 casts.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    fn eval_a_chunk_flat_f32_into(
        &self,
        batch_slice: &[CosxSpatialBatch],
        batch_pt_offsets: &[usize],
        flat_coords: &[f64],
        chunk_pts: usize,
        f_chunk_f32: &[f32],
        v_c: usize,
        omega: Option<f64>,
        thresh: f64,
        g_chunk_f32: &mut Vec<f32>,
    ) {
        let n = self.inner.n_ao;
        let vec_elems = n * chunk_pts;
        let need = v_c * vec_elems;
        if let Some(ref gpu) = self.inner.gpu_ctx {
            let mut ao_max = vec![0.0f64; n];
            ao_max.par_iter_mut().enumerate().for_each(|(row, dst)| {
                let mut mx = 0.0f32;
                for vi in 0..v_c {
                    let sl = &f_chunk_f32[vi * vec_elems + row * chunk_pts
                        ..vi * vec_elems + (row + 1) * chunk_pts];
                    for &v in sl {
                        let av = v.abs();
                        if av > mx {
                            mx = av;
                        }
                    }
                }
                *dst = mx as f64;
            });
            g_chunk_f32.resize(need, 0.0);
            if gpu.contract_chunk_batch_f32_io(
                flat_coords,
                f_chunk_f32,
                &ao_max,
                &mut g_chunk_f32[..need],
                chunk_pts,
                v_c,
                omega,
                thresh,
            ) {
                self.inner
                    .gpu_kernel_invocations
                    .fetch_add(1, Ordering::Relaxed);
                return;
            }
            self.inner
                .gpu_fallback_invocations
                .fetch_add(1, Ordering::Relaxed);
        }

        let f_chunk_f64: Vec<f64> = f_chunk_f32.par_iter().map(|&v| v as f64).collect();
        let g_chunk_f64 = self.eval_a_chunk_flat(
            batch_slice,
            batch_pt_offsets,
            flat_coords,
            chunk_pts,
            &f_chunk_f64,
            v_c,
            omega,
            thresh,
        );
        g_chunk_f32.resize(need, 0.0);
        g_chunk_f32[..need]
            .par_iter_mut()
            .zip(g_chunk_f64.par_iter())
            .for_each(|(d, &s)| *d = s as f32);
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_a_chunk_flat_f32(
        &self,
        batch_slice: &[CosxSpatialBatch],
        batch_pt_offsets: &[usize],
        flat_coords: &[f64],
        chunk_pts: usize,
        f_chunk_f32: &[f32],
        v_c: usize,
        omega: Option<f64>,
        thresh: f64,
    ) -> Vec<f32> {
        let mut g_chunk_f32 = Vec::new();
        self.eval_a_chunk_flat_f32_into(
            batch_slice,
            batch_pt_offsets,
            flat_coords,
            chunk_pts,
            f_chunk_f32,
            v_c,
            omega,
            thresh,
            &mut g_chunk_f32,
        );
        g_chunk_f32
    }
}

#[allow(clippy::too_many_arguments)]
fn accum_khat_batches_f32(
    n: usize,
    chunk_pts: usize,
    n_pts_f: usize,
    batch_slice: &[CosxSpatialBatch],
    batch_pt_offsets: &[usize],
    batch_x_f32: &[Vec<f32>],
    g_f32: &[f32],
    y_start: usize,
    y_c: usize,
    k_hat_pass: &mut [f64],
) {
    k_hat_pass[y_start * n * n..(y_start + y_c) * n * n]
        .par_chunks_exact_mut(n * n)
        .enumerate()
        .for_each_init(
            || (Vec::<f32>::new(), Vec::<f32>::new()),
            |(g_b, k_sub), (yi, dst)| {
                let g_pts = &g_f32[yi * n_pts_f..];
                for (bi, (batch, &off)) in
                    batch_slice.iter().zip(batch_pt_offsets.iter()).enumerate()
                {
                    let m = batch.ao_indices.len();
                    let b_len = batch.coords.len();
                    if m == 0 || b_len == 0 {
                        continue;
                    }
                    g_b.resize(n * b_len, 0.0);
                    for row in 0..n {
                        g_b[row * b_len..(row + 1) * b_len]
                            .copy_from_slice(&g_pts[row * chunk_pts + off..row * chunk_pts + off + b_len]);
                    }
                    k_sub.resize(n * m, 0.0);
                    gemm_nt_into_f32(n, m, b_len, g_b, &batch_x_f32[bi], k_sub);
                    for row in 0..n {
                        let dst_r = &mut dst[row * n..(row + 1) * n];
                        let src_r = &k_sub[row * m..(row + 1) * m];
                        for (j, &mu) in batch.ao_indices.iter().enumerate() {
                            dst_r[mu] += src_r[j] as f64;
                        }
                    }
                }
            },
        );
}

enum GaScatter<'a> {
    PairSlot {
        coord_to_slot: &'a mut [usize],
        slot_coords: &'a mut Vec<usize>,
        local_ga: &'a mut Vec<f64>,
        stride_g: usize,
        blk_a_sz: usize,
        coord_blk_sz: usize,
        off: usize,
    },
    BatchDirect {
        batch_ga: &'a mut [f64],
        touched_flag: &'a mut [bool],
        touched_list: &'a mut Vec<usize>,
        n_b_len: usize,
        off_a: usize,
        off_b: usize,
        b_len: usize,
    },
}

impl<'a> GaScatter<'a> {
    #[inline(always)]
    fn coord_offsets(&mut self, coord: usize, g: usize) -> (usize, usize, usize) {
        match self {
            GaScatter::PairSlot {
                coord_to_slot,
                slot_coords,
                local_ga,
                stride_g,
                blk_a_sz,
                coord_blk_sz,
                off,
            } => {
                let s = coord_to_slot[coord];
                let slot = if s != usize::MAX {
                    s
                } else {
                    let ns = slot_coords.len();
                    coord_to_slot[coord] = ns;
                    slot_coords.push(coord);
                    local_ga.resize((ns + 1) * *coord_blk_sz, 0.0);
                    ns
                };
                let base_a = slot * *coord_blk_sz + *off + g;
                (base_a, base_a + *blk_a_sz, *stride_g)
            }
            GaScatter::BatchDirect {
                batch_ga,
                touched_flag,
                touched_list,
                n_b_len,
                off_a,
                off_b,
                b_len,
            } => {
                if !touched_flag[coord] {
                    touched_flag[coord] = true;
                    touched_list.push(coord);
                    batch_ga[coord * *n_b_len..(coord + 1) * *n_b_len].fill(0.0);
                }
                let base = coord * *n_b_len + g;
                (base + *off_a * *b_len, base + *off_b * *b_len, *b_len)
            }
        }
    }

    #[inline(always)]
    fn buf_mut(&mut self) -> &mut [f64] {
        match self {
            GaScatter::PairSlot { local_ga, .. } => local_ga.as_mut_slice(),
            GaScatter::BatchDirect { batch_ga, .. } => batch_ga,
        }
    }
}

static PROF_3C_MD_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PROF_3C_CONTR_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PROF_3C_SCATTER_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PROF_3C_CHUNKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PROF_3C_ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

#[inline(always)]
fn eval_3c_chunk_16_impl<F, I>(
    hc0_nz: &[Vec<(u16, f64)>],
    sp: &super::CosxShellPair,
    prim_slice: &[super::CosxPrimPair],
    da_daa_opt: Option<&CosxPairDaDaa>,
    off_a: usize,
    off_b: usize,
    na: usize,
    nb: usize,
    nab: usize,
    off_diag: bool,
    mult_ab: f64,
    same_ab: bool,
    l_d2: usize,
    _n_herm_0: usize,
    n_herm_d1: usize,
    n_herm_d2: usize,
    pass_omega: Option<f64>,
    thresh: f64,
    eta: f64,
    dim: usize,
    batch: &CosxSpatialBatch,
    f0_b: &[f64],
    fpt_a: &[f64],
    fpt_b: &[f64],
    r_buf_16: &mut [[f64; 16]],
    blk_d1_16: &mut [[f64; 16]],
    blk_d2_16: &mut [[f64; 16]],
    local_ha2: &mut [f64],
    surv_g: &mut Vec<(usize, bool)>,
    ga_scatter: &mut GaScatter<'_>,
    mut boys_fn: F,
    mut inv_sqrt_fn: I,
) where
    F: FnMut(usize, &[f64; 16], &mut [[f64; 16]]),
    I: FnMut(&[f64; 16], &mut [f64; 16]),
{
    const SQRT_PI_HALF: f64 = 0.88622692545275801365_f64;
    let b_len = batch.coords.len();
    surv_g.clear();
    for g in 0..b_len {
        let h_atom = batch.host_atoms[g];
        if same_ab && sp.atom_a == h_atom {
            continue;
        }
        let fpt_max = fpt_a[g].max(fpt_b[g]);
        if fpt_max == 0.0 {
            continue;
        }
        let pt = batch.coords[g];
        let eff_pt = sp.effective_bound(pt, 0.0);
        if eff_pt * fpt_max < thresh * 0.05 {
            continue;
        }
        let mut max_fa_pt = 0.0f64;
        let mut max_fb_pt = 0.0f64;
        for ia in 0..na {
            max_fa_pt = max_fa_pt.max(f0_b[(off_a + ia) * b_len + g].abs());
        }
        for ib in 0..nb {
            max_fb_pt = max_fb_pt.max(f0_b[(off_b + ib) * b_len + g].abs());
        }
        let need_d2 = 0.5 * mult_ab * max_fa_pt * max_fb_pt * eff_pt >= thresh * 0.05;
        surv_g.push((g, need_d2));
    }
    if surv_g.is_empty() {
        return;
    }

    let s1_tbl = &*HERMITE_SHIFT1_TABLE;
    let s2_tbl = &*HERMITE_SHIFT2_TABLE;
    let omega_val = pass_omega.filter(|w| w.abs() > 1e-12);
    let do_prof_3c = *PROF_3C_ENABLED.get_or_init(|| std::env::var_os("CALCHEM_PROFILE").is_some());
    let mut md_ns_acc = 0u64;
    let mut contr_ns_acc = 0u64;
    let mut scat_ns_acc = 0u64;
    let mut chk_acc = 0u64;
    for chunk in surv_g.chunks(16) {
        let cnt = chunk.len();
        chk_acc += 1;
        let mut chunk_need_d2 = false;
        for &(_, nd2) in chunk {
            if nd2 {
                chunk_need_d2 = true;
                break;
            }
        }
        blk_d1_16[..6 * nab].fill([0.0f64; 16]);
        if chunk_need_d2 {
            blk_d2_16[..21 * nab].fill([0.0f64; 16]);
        }
        let md_l = if chunk_need_d2 { l_d2 } else { sp.l_sum + 1 };
        let md_n = if chunk_need_d2 { n_herm_d2 } else { n_herm_d1 };

        let mut pcx16 = [0.0f64; 16];
        let mut pcy16 = [0.0f64; 16];
        let mut pcz16 = [0.0f64; 16];
        let mut pc2_16 = [0.0f64; 16];
        let mut ts = [0.0f64; 16];
        let mut inv_r = [0.0f64; 16];
        let mut inv_r2 = [0.0f64; 16];
        let mut boys = [[0.0f64; 16]; 16];
        let mut r_base = [[0.0f64; 16]; 16];

        for (pr_i, pr) in prim_slice.iter().enumerate() {
            let t_p0 = if do_prof_3c {
                Some(std::time::Instant::now())
            } else {
                None
            };
            let mut min_pc2 = f64::INFINITY;
            for lane in 0..cnt {
                let pt = batch.coords[chunk[lane].0];
                let x = pr.p[0] - pt[0];
                let y = pr.p[1] - pt[1];
                let z = pr.p[2] - pt[2];
                let d2 = x * x + y * y + z * z;
                pcx16[lane] = x;
                pcy16[lane] = y;
                pcz16[lane] = z;
                pc2_16[lane] = d2;
                if d2 < min_pc2 {
                    min_pc2 = d2;
                }
            }
            for lane in cnt..16 {
                pcx16[lane] = pcx16[0];
                pcy16[lane] = pcy16[0];
                pcz16[lane] = pcz16[0];
                pc2_16[lane] = pc2_16[0];
            }

            let (theta, g_eff) = match omega_val {
                Some(w) => {
                    let th = w / (w * w + pr.gamma).sqrt();
                    (th, pr.gamma * th * th)
                }
                None => (1.0, pr.gamma),
            };
            if g_eff * min_pc2 > 42.0 {
                inv_sqrt_fn(&pc2_16, &mut inv_r);
                let c0 = pr.prefac * theta * SQRT_PI_HALF / g_eff.sqrt();
                for lane in 0..16 {
                    let ir = inv_r[lane];
                    inv_r2[lane] = ir * ir;
                    r_base[0][lane] = c0 * ir;
                }
                for m in 1..=md_l {
                    let factor = -((2 * m - 1) as f64);
                    for lane in 0..16 {
                        r_base[m][lane] = factor * inv_r2[lane] * r_base[m - 1][lane];
                    }
                }
            } else {
                for lane in 0..16 {
                    ts[lane] = g_eff * pc2_16[lane];
                }
                boys_fn(md_l, &ts, &mut boys[..=md_l]);
                let scale = -2.0 * g_eff;
                let mut pwr = pr.prefac * theta;
                for m in 0..=md_l {
                    for lane in 0..16 {
                        r_base[m][lane] = pwr * boys[m][lane];
                    }
                    pwr *= scale;
                }
            }
            super::md_downward_16(
                md_l,
                &pcx16,
                &pcy16,
                &pcz16,
                &r_base[..=md_l],
                &mut r_buf_16[..md_n],
            );
            let t_p1 = if let Some(t0) = t_p0 {
                let now = std::time::Instant::now();
                md_ns_acc += now.duration_since(t0).as_nanos() as u64;
                Some(now)
            } else {
                None
            };

            let pr_nz_base = pr_i * nab;
            let prim_nz = da_daa_opt.map(|t| &t.prims_nz[pr_i]);
            for ia in 0..na {
                let row_a = &f0_b[(off_a + ia) * b_len..];
                for ib in 0..nb {
                    let row_b = &f0_b[(off_b + ib) * b_len..];
                    let mut any_f = false;
                    let mut do_d2_ab = [false; 16];
                    let mut any_d2_ab = false;
                    for lane in 0..cnt {
                        let g = chunk[lane].0;
                        let fa_v = row_a[g];
                        let fb_v = row_b[g];
                        if fa_v != 0.0 || fb_v != 0.0 {
                            any_f = true;
                        }
                        if chunk[lane].1 && (0.5 * mult_ab * fa_v * fb_v).abs() >= 1e-17 {
                            do_d2_ab[lane] = true;
                            any_d2_ab = true;
                        }
                    }
                    if !any_f {
                        continue;
                    }
                    let ab = ia * nb + ib;
                    let h_nz = &hc0_nz[pr_nz_base + ab];
                    let mut dhx = [0.0f64; 16];
                    let mut dhy = [0.0f64; 16];
                    let mut dhz = [0.0f64; 16];
                    if chunk_need_d2 {
                        let mut d2_0 = [0.0f64; 16];
                        let mut d2_1 = [0.0f64; 16];
                        let mut d2_2 = [0.0f64; 16];
                        let mut d2_3 = [0.0f64; 16];
                        let mut d2_4 = [0.0f64; 16];
                        let mut d2_5 = [0.0f64; 16];
                        for &(h_u16, w) in h_nz {
                            let h = h_u16 as usize;
                            let [sx, sy, sz] = s1_tbl[h];
                            let s2 = s2_tbl[h];
                            let rx = &r_buf_16[sx];
                            let ry = &r_buf_16[sy];
                            let rz = &r_buf_16[sz];
                            let r20 = &r_buf_16[s2[0]];
                            let r21 = &r_buf_16[s2[1]];
                            let r22 = &r_buf_16[s2[2]];
                            let r23 = &r_buf_16[s2[3]];
                            let r24 = &r_buf_16[s2[4]];
                            let r25 = &r_buf_16[s2[5]];
                            for lane in 0..16 {
                                dhx[lane] -= w * rx[lane];
                                dhy[lane] -= w * ry[lane];
                                dhz[lane] -= w * rz[lane];
                                d2_0[lane] += w * r20[lane];
                                d2_1[lane] += w * r21[lane];
                                d2_2[lane] += w * r22[lane];
                                d2_3[lane] += w * r23[lane];
                                d2_4[lane] += w * r24[lane];
                                d2_5[lane] += w * r25[lane];
                            }
                        }
                        for lane in 0..cnt {
                            if chunk[lane].1 {
                                blk_d2_16[15 * nab + ab][lane] += d2_0[lane];
                                blk_d2_16[16 * nab + ab][lane] += d2_1[lane];
                                blk_d2_16[17 * nab + ab][lane] += d2_2[lane];
                                blk_d2_16[18 * nab + ab][lane] += d2_3[lane];
                                blk_d2_16[19 * nab + ab][lane] += d2_4[lane];
                                blk_d2_16[20 * nab + ab][lane] += d2_5[lane];
                            }
                        }
                    } else {
                        for &(h_u16, w) in h_nz {
                            let [sx, sy, sz] = s1_tbl[h_u16 as usize];
                            let rx = &r_buf_16[sx];
                            let ry = &r_buf_16[sy];
                            let rz = &r_buf_16[sz];
                            for lane in 0..16 {
                                dhx[lane] -= w * rx[lane];
                                dhy[lane] -= w * ry[lane];
                                dhz[lane] -= w * rz[lane];
                            }
                        }
                    }
                    for lane in 0..cnt {
                        blk_d1_16[3 * nab + ab][lane] += dhx[lane];
                        blk_d1_16[4 * nab + ab][lane] += dhy[lane];
                        blk_d1_16[5 * nab + ab][lane] += dhz[lane];
                    }

                    if !same_ab {
                        if let Some(pnz) = prim_nz {
                            for q in 0..3 {
                                let row_da_nz = &pnz.da_nz[q][ab];
                                let mut va = [0.0f64; 16];
                                if any_d2_ab {
                                    let mut ahx = [0.0f64; 16];
                                    let mut ahy = [0.0f64; 16];
                                    let mut ahz = [0.0f64; 16];
                                    for &(h_u16, wh) in row_da_nz {
                                        let h = h_u16 as usize;
                                        let [sx, sy, sz] = s1_tbl[h];
                                        let rh = &r_buf_16[h];
                                        let rx = &r_buf_16[sx];
                                        let ry = &r_buf_16[sy];
                                        let rz = &r_buf_16[sz];
                                        for lane in 0..16 {
                                            va[lane] += wh * rh[lane];
                                            ahx[lane] -= wh * rx[lane];
                                            ahy[lane] -= wh * ry[lane];
                                            ahz[lane] -= wh * rz[lane];
                                        }
                                    }
                                    for lane in 0..cnt {
                                        if do_d2_ab[lane] {
                                            blk_d2_16[(6 + q * 3) * nab + ab][lane] += ahx[lane];
                                            blk_d2_16[(6 + q * 3 + 1) * nab + ab][lane] += ahy[lane];
                                            blk_d2_16[(6 + q * 3 + 2) * nab + ab][lane] += ahz[lane];
                                        }
                                    }
                                } else {
                                    for &(h_u16, wh) in row_da_nz {
                                        let rh = &r_buf_16[h_u16 as usize];
                                        for lane in 0..16 {
                                            va[lane] += wh * rh[lane];
                                        }
                                    }
                                }
                                for lane in 0..cnt {
                                    blk_d1_16[q * nab + ab][lane] += va[lane];
                                }
                            }
                            if any_d2_ab {
                                for qp in 0..6 {
                                    let row_daa_nz = &pnz.daa_nz[qp][ab];
                                    let mut vaa = [0.0f64; 16];
                                    for &(h_u16, wd2) in row_daa_nz {
                                        let rh = &r_buf_16[h_u16 as usize];
                                        for lane in 0..16 {
                                            vaa[lane] += wd2 * rh[lane];
                                        }
                                    }
                                    for lane in 0..cnt {
                                        if do_d2_ab[lane] {
                                            blk_d2_16[qp * nab + ab][lane] += vaa[lane];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if let Some(t1) = t_p1 {
                contr_ns_acc += t1.elapsed().as_nanos() as u64;
            }
        }

        let t_s0 = if do_prof_3c {
            Some(std::time::Instant::now())
        } else {
            None
        };
        for lane in 0..cnt {
            let (g, need_d2) = chunk[lane];
            let h_atom = batch.host_atoms[g];
            if same_ab {
                for q in 0..3 {
                    let (ca_a, ca_b, step_g) = ga_scatter.coord_offsets(sp.atom_a * 3 + q, g);
                    let (ch_a, ch_b, _) = ga_scatter.coord_offsets(h_atom * 3 + q, g);
                    let buf = ga_scatter.buf_mut();
                    for ia in 0..na {
                        let fa = f0_b[(off_a + ia) * b_len + g];
                        let ia_step = ia * step_g;
                        for ib in 0..nb {
                            let ab = ia * nb + ib;
                            let fb = f0_b[(off_b + ib) * b_len + g];
                            let dh_q = blk_d1_16[(3 + q) * nab + ab][lane];
                            let da_q = -dh_q;
                            buf[ca_a + ia_step] += da_q * fb;
                            buf[ch_a + ia_step] += dh_q * fb;
                            if off_diag {
                                let ib_step = ib * step_g;
                                buf[ca_b + ib_step] += da_q * fa;
                                buf[ch_b + ib_step] += dh_q * fa;
                            }
                        }
                    }
                }
                if need_d2 {
                    let mut sum_hh = [0.0f64; 6];
                    for ia in 0..na {
                        let fa = f0_b[(off_a + ia) * b_len + g];
                        for ib in 0..nb {
                            let ab = ia * nb + ib;
                            let fb = f0_b[(off_b + ib) * b_len + g];
                            let w_hh = 0.5 * mult_ab * fa * fb;
                            if w_hh.abs() < 1e-18 {
                                continue;
                            }
                            let w = eta * w_hh;
                            for k in 0..6 {
                                sum_hh[k] += w * blk_d2_16[(15 + k) * nab + ab][lane];
                            }
                        }
                    }
                    for q in 0..3 {
                        for p in q..3 {
                            let val = sum_hh[sym3x3_idx(q, p)];
                            let aq = sp.atom_a * 3 + q;
                            let ap = sp.atom_a * 3 + p;
                            let hq = h_atom * 3 + q;
                            let hp = h_atom * 3 + p;
                            local_ha2[aq * dim + ap] += val;
                            local_ha2[hq * dim + hp] += val;
                            local_ha2[aq * dim + hp] -= val;
                            local_ha2[hq * dim + ap] -= val;
                            if q != p {
                                local_ha2[ap * dim + aq] += val;
                                local_ha2[hp * dim + hq] += val;
                                local_ha2[ap * dim + hq] -= val;
                                local_ha2[hp * dim + aq] -= val;
                            }
                        }
                    }
                }
            } else {
                for q in 0..3 {
                    let (ca_a, ca_b, step_g) = ga_scatter.coord_offsets(sp.atom_a * 3 + q, g);
                    let (cb_a, cb_b, _) = ga_scatter.coord_offsets(sp.atom_b * 3 + q, g);
                    let (ch_a, ch_b, _) = ga_scatter.coord_offsets(h_atom * 3 + q, g);
                    let buf = ga_scatter.buf_mut();
                    for ia in 0..na {
                        let fa = f0_b[(off_a + ia) * b_len + g];
                        let ia_step = ia * step_g;
                        for ib in 0..nb {
                            let ab = ia * nb + ib;
                            let fb = f0_b[(off_b + ib) * b_len + g];
                            let da_q = blk_d1_16[q * nab + ab][lane];
                            let dh_q = blk_d1_16[(3 + q) * nab + ab][lane];
                            let db_q = -(da_q + dh_q);
                            buf[ca_a + ia_step] += da_q * fb;
                            buf[cb_a + ia_step] += db_q * fb;
                            buf[ch_a + ia_step] += dh_q * fb;
                            if off_diag {
                                let ib_step = ib * step_g;
                                buf[ca_b + ib_step] += da_q * fa;
                                buf[cb_b + ib_step] += db_q * fa;
                                buf[ch_b + ib_step] += dh_q * fa;
                            }
                        }
                    }
                }
                if need_d2 {
                    let mut sum_d2 = [0.0f64; 21];
                    for ia in 0..na {
                        let fa = f0_b[(off_a + ia) * b_len + g];
                        for ib in 0..nb {
                            let ab = ia * nb + ib;
                            let fb = f0_b[(off_b + ib) * b_len + g];
                            let w_e = 0.5 * mult_ab * fa * fb;
                            if w_e.abs() < 1e-18 {
                                continue;
                            }
                            let w = eta * w_e;
                            for k in 0..21 {
                                sum_d2[k] += w * blk_d2_16[k * nab + ab][lane];
                            }
                        }
                    }
                    for q in 0..3 {
                        for p in 0..3 {
                            let d_aa = sum_d2[sym3x3_idx(q, p)];
                            let d_hh = sum_d2[15 + sym3x3_idx(q, p)];
                            let d_ah = sum_d2[6 + q * 3 + p];
                            let d_ha = sum_d2[6 + p * 3 + q];
                            let d_ab = -(d_aa + d_ah);
                            let d_ba = -(d_aa + d_ha);
                            let d_bh = -(d_ah + d_hh);
                            let d_hb = -(d_ha + d_hh);
                            let d_bb = -(d_ba + d_bh);

                            let aq = sp.atom_a * 3 + q;
                            let bq = sp.atom_b * 3 + q;
                            let hq = h_atom * 3 + q;
                            let ap = sp.atom_a * 3 + p;
                            let bp = sp.atom_b * 3 + p;
                            let hp = h_atom * 3 + p;

                            local_ha2[aq * dim + ap] += d_aa;
                            local_ha2[aq * dim + bp] += d_ab;
                            local_ha2[aq * dim + hp] += d_ah;
                            local_ha2[bq * dim + ap] += d_ba;
                            local_ha2[bq * dim + bp] += d_bb;
                            local_ha2[bq * dim + hp] += d_bh;
                            local_ha2[hq * dim + ap] += d_ha;
                            local_ha2[hq * dim + bp] += d_hb;
                            local_ha2[hq * dim + hp] += d_hh;
                        }
                    }
                }
            }
        }
        if let Some(ts0) = t_s0 {
            scat_ns_acc += ts0.elapsed().as_nanos() as u64;
        }
    }
    if do_prof_3c {
        PROF_3C_MD_NS.fetch_add(md_ns_acc, std::sync::atomic::Ordering::Relaxed);
        PROF_3C_CONTR_NS.fetch_add(contr_ns_acc, std::sync::atomic::Ordering::Relaxed);
        PROF_3C_SCATTER_NS.fetch_add(scat_ns_acc, std::sync::atomic::Ordering::Relaxed);
        PROF_3C_CHUNKS.fetch_add(chk_acc, std::sync::atomic::Ordering::Relaxed);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_3c_chunk_16_avx512(
    hc0_nz: &[Vec<(u16, f64)>],
    sp: &super::CosxShellPair,
    prim_slice: &[super::CosxPrimPair],
    da_daa_opt: Option<&CosxPairDaDaa>,
    off_a: usize,
    off_b: usize,
    na: usize,
    nb: usize,
    nab: usize,
    off_diag: bool,
    mult_ab: f64,
    same_ab: bool,
    l_d2: usize,
    n_herm_0: usize,
    n_herm_d1: usize,
    n_herm_d2: usize,
    pass_omega: Option<f64>,
    thresh: f64,
    eta: f64,
    dim: usize,
    batch: &CosxSpatialBatch,
    f0_b: &[f64],
    fpt_a: &[f64],
    fpt_b: &[f64],
    r_buf_16: &mut [[f64; 16]],
    blk_d1_16: &mut [[f64; 16]],
    blk_d2_16: &mut [[f64; 16]],
    local_ha2: &mut [f64],
    surv_g: &mut Vec<(usize, bool)>,
    ga_scatter: &mut GaScatter<'_>,
) {
    let boys_tbl = crate::boys::boys_table_16_ref();
    eval_3c_chunk_16_impl(
        hc0_nz, sp, prim_slice, da_daa_opt, off_a, off_b, na, nb, nab, off_diag, mult_ab, same_ab,
        l_d2, n_herm_0, n_herm_d1, n_herm_d2, pass_omega, thresh, eta, dim, batch, f0_b,
        fpt_a, fpt_b, r_buf_16, blk_d1_16, blk_d2_16, local_ha2, surv_g, ga_scatter,
        |m, ts, out| unsafe { crate::boys::boys_batch_16_avx512(m, ts, boys_tbl, out) },
        |pc2, inv| unsafe { super::inv_sqrt_16_avx512(pc2, inv) },
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_3c_chunk_16_avx2(
    hc0_nz: &[Vec<(u16, f64)>],
    sp: &super::CosxShellPair,
    prim_slice: &[super::CosxPrimPair],
    da_daa_opt: Option<&CosxPairDaDaa>,
    off_a: usize,
    off_b: usize,
    na: usize,
    nb: usize,
    nab: usize,
    off_diag: bool,
    mult_ab: f64,
    same_ab: bool,
    l_d2: usize,
    n_herm_0: usize,
    n_herm_d1: usize,
    n_herm_d2: usize,
    pass_omega: Option<f64>,
    thresh: f64,
    eta: f64,
    dim: usize,
    batch: &CosxSpatialBatch,
    f0_b: &[f64],
    fpt_a: &[f64],
    fpt_b: &[f64],
    r_buf_16: &mut [[f64; 16]],
    blk_d1_16: &mut [[f64; 16]],
    blk_d2_16: &mut [[f64; 16]],
    local_ha2: &mut [f64],
    surv_g: &mut Vec<(usize, bool)>,
    ga_scatter: &mut GaScatter<'_>,
) {
    eval_3c_chunk_16_impl(
        hc0_nz, sp, prim_slice, da_daa_opt, off_a, off_b, na, nb, nab, off_diag, mult_ab, same_ab,
        l_d2, n_herm_0, n_herm_d1, n_herm_d2, pass_omega, thresh, eta, dim, batch, f0_b,
        fpt_a, fpt_b, r_buf_16, blk_d1_16, blk_d2_16, local_ha2, surv_g, ga_scatter,
        |m, ts, out| crate::boys::boys_batch_16(m, ts, out),
        |pc2, inv| {
            for c in 0..16 {
                inv[c] = 1.0 / pc2[c].sqrt();
            }
        },
    );
}

#[allow(clippy::too_many_arguments)]
fn eval_3c_chunk_16(
    has_avx512: bool,
    has_avx2: bool,
    hc0_nz: &[Vec<(u16, f64)>],
    sp: &super::CosxShellPair,
    prim_slice: &[super::CosxPrimPair],
    da_daa_opt: Option<&CosxPairDaDaa>,
    off_a: usize,
    off_b: usize,
    na: usize,
    nb: usize,
    nab: usize,
    off_diag: bool,
    mult_ab: f64,
    same_ab: bool,
    l_d2: usize,
    n_herm_0: usize,
    n_herm_d1: usize,
    n_herm_d2: usize,
    pass_omega: Option<f64>,
    thresh: f64,
    eta: f64,
    dim: usize,
    batch: &CosxSpatialBatch,
    f0_b: &[f64],
    fpt_a: &[f64],
    fpt_b: &[f64],
    r_buf_16: &mut [[f64; 16]],
    blk_d1_16: &mut [[f64; 16]],
    blk_d2_16: &mut [[f64; 16]],
    local_ha2: &mut [f64],
    surv_g: &mut Vec<(usize, bool)>,
    ga_scatter: &mut GaScatter<'_>,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512 {
            unsafe {
                eval_3c_chunk_16_avx512(
                    hc0_nz, sp, prim_slice, da_daa_opt, off_a, off_b, na, nb, nab, off_diag,
                    mult_ab, same_ab, l_d2, n_herm_0, n_herm_d1, n_herm_d2, pass_omega, thresh,
                    eta, dim, batch, f0_b, fpt_a, fpt_b, r_buf_16, blk_d1_16, blk_d2_16,
                    local_ha2, surv_g, ga_scatter,
                );
            }
            return;
        }
        if has_avx2 {
            unsafe {
                eval_3c_chunk_16_avx2(
                    hc0_nz, sp, prim_slice, da_daa_opt, off_a, off_b, na, nb, nab, off_diag,
                    mult_ab, same_ab, l_d2, n_herm_0, n_herm_d1, n_herm_d2, pass_omega, thresh,
                    eta, dim, batch, f0_b, fpt_a, fpt_b, r_buf_16, blk_d1_16, blk_d2_16,
                    local_ha2, surv_g, ga_scatter,
                );
            }
            return;
        }
    }
    let _ = (has_avx512, has_avx2);
    eval_3c_chunk_16_impl(
        hc0_nz, sp, prim_slice, da_daa_opt, off_a, off_b, na, nb, nab, off_diag, mult_ab, same_ab,
        l_d2, n_herm_0, n_herm_d1, n_herm_d2, pass_omega, thresh, eta, dim, batch, f0_b,
        fpt_a, fpt_b, r_buf_16, blk_d1_16, blk_d2_16, local_ha2, surv_g, ga_scatter,
        |m, ts, out| crate::boys::boys_batch_16(m, ts, out),
        |pc2, inv| {
            for c in 0..16 {
                inv[c] = 1.0 / pc2[c].sqrt();
            }
        },
    );
}

fn eval_batch_f_mat(n: usize, batch: &CosxSpatialBatch, mat: &[f64]) -> Vec<f64> {
    let m = batch.ao_indices.len();
    let b_len = batch.coords.len();
    let mut sub = vec![0.0f64; n * m];
    for row in 0..n {
        for (j, &mu) in batch.ao_indices.iter().enumerate() {
            sub[row * m + j] = mat[row * n + mu];
        }
    }
    let mut out = vec![0.0f64; n * b_len];
    gemm_nn_into(n, b_len, m, &sub, &batch.x_mat, &mut out);
    out
}

fn fill_shell_f_bounds(
    shell_ranges: &[(usize, usize)],
    f_b: &[f64],
    b_len: usize,
    sh_fmax: &mut [f64],
    sh_pt_fmax: &mut [f64],
) {
    for (sh_idx, &(ao_off, nf)) in shell_ranges.iter().enumerate() {
        let pt_dst = &mut sh_pt_fmax[sh_idx * b_len..(sh_idx + 1) * b_len];
        pt_dst.fill(0.0);
        for ao in ao_off..(ao_off + nf) {
            let row = &f_b[ao * b_len..(ao + 1) * b_len];
            for g in 0..b_len {
                let av = row[g].abs();
                if av > pt_dst[g] {
                    pt_dst[g] = av;
                }
            }
        }
        sh_fmax[sh_idx] = pt_dst.iter().copied().fold(0.0f64, f64::max);
    }
}

fn eval_batch_ao_vals_grads(
    ao_shells: &[CosxAoShell],
    batch: &CosxSpatialBatch,
    vals: &mut [f64],
    grads: &mut [[f64; 3]],
) {
    let b_len = batch.coords.len();
    let mut v_buf = [0.0f64; 10];
    let mut g_buf = [[0.0f64; 3]; 10];
    for (g, &c) in batch.coords.iter().enumerate() {
        let mut local_a = 0usize;
        for &sh_idx in &batch.cand_shell_indices {
            let sh = &ao_shells[sh_idx];
            let nf = sh.n_functions();
            eval_shell_at_point(sh, c, &mut v_buf[..nf]);
            eval_shell_grad_at_point(sh, c, &mut g_buf[..nf]);
            for ic in 0..nf {
                let idx = (local_a + ic) * b_len + g;
                vals[idx] = v_buf[ic];
                grads[idx] = g_buf[ic];
            }
            local_a += nf;
        }
    }
}

fn eval_batch_ao_vals_grads_hess(
    ao_shells: &[CosxAoShell],
    batch: &CosxSpatialBatch,
    vals: &mut [f64],
    grads: &mut [[f64; 3]],
    hess: &mut [[f64; 6]],
) {
    let b_len = batch.coords.len();
    let mut v_buf = [0.0f64; 10];
    let mut g_buf = [[0.0f64; 3]; 10];
    let mut h_buf = [[0.0f64; 6]; 10];
    for (g, &c) in batch.coords.iter().enumerate() {
        let mut local_a = 0usize;
        for &sh_idx in &batch.cand_shell_indices {
            let sh = &ao_shells[sh_idx];
            let nf = sh.n_functions();
            eval_shell_val_grad_hess_at_point(sh, c, &mut v_buf[..nf], &mut g_buf[..nf], &mut h_buf[..nf]);
            for ic in 0..nf {
                let idx = (local_a + ic) * b_len + g;
                vals[idx] = v_buf[ic];
                grads[idx] = g_buf[ic];
                hess[idx] = h_buf[ic];
            }
            local_a += nf;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_fx_flat_f32_slice(
    n: usize,
    batch_slice: &[CosxSpatialBatch],
    batch_pt_offsets: &[usize],
    chunk_pts: usize,
    wd_slice: &[Vec<CosxWeightDeriv>],
    ao_shells: &[CosxAoShell],
    p_eff: &[f64],
    p_r_derivs: &[Vec<f64>],
    f0_slice: &[Vec<f64>],
    gphi_slice: &[Vec<[f64; 3]>],
    range: std::ops::Range<usize>,
) -> Vec<f32> {
    let coords: Vec<usize> = range.collect();
    let c_len = coords.len();
    let n_atoms = p_r_derivs.len() / 3;
    let n_pts_f = n * chunk_pts;
    let per_batch: Vec<Vec<f32>> = batch_slice
        .par_iter()
        .zip(wd_slice.par_iter())
        .zip(f0_slice.par_iter())
        .zip(gphi_slice.par_iter())
        .map(|(((batch, wds), f0_b), gphi)| {
            let m = batch.ao_indices.len();
            let b_len = batch.coords.len();

            let mut p_eff_sub = vec![0.0f32; n * m];
            for row in 0..n {
                for (j, &mu) in batch.ao_indices.iter().enumerate() {
                    p_eff_sub[row * m + j] = p_eff[row * n + mu] as f32;
                }
            }
            let x_f32: Vec<f32> = batch.x_mat.iter().map(|&v| v as f32).collect();

            let mut row_atoms = Vec::with_capacity(m);
            let mut has_atom = vec![false; n_atoms];
            for &sh_idx in &batch.cand_shell_indices {
                let sh = &ao_shells[sh_idx];
                let nf = sh.n_functions();
                let at = sh.atom_index;
                if at < n_atoms {
                    has_atom[at] = true;
                }
                for _ in 0..nf {
                    row_atoms.push(at);
                }
            }
            for &ha in &batch.host_atoms {
                if ha < n_atoms {
                    has_atom[ha] = true;
                }
            }

            let mut sub = vec![0.0f32; n * m];
            let mut dx_ao = vec![0.0f32; m * b_len];
            let mut fb_ao = vec![0.0f32; n * b_len];
            let mut out_b = vec![0.0f32; c_len * n * b_len];

            for (xi, &coord) in coords.iter().enumerate() {
                let a_tgt = coord / 3;
                let q_tgt = coord % 3;
                let prd = &p_r_derivs[coord];
                for row in 0..n {
                    for (j, &mu) in batch.ao_indices.iter().enumerate() {
                        sub[row * m + j] = prd[row * n + mu] as f32;
                    }
                }
                let fb = &mut out_b[xi * n * b_len..(xi + 1) * n * b_len];
                gemm_nn_into_f32(n, b_len, m, &sub, &x_f32, fb);

                let atom_touches = a_tgt < n_atoms && has_atom[a_tgt];
                dx_ao.fill(0.0);
                let mut any_dx = false;
                for g in 0..b_len {
                    let w_g = batch.weights[g];
                    let w_x = wds[g]
                        .atom_to_compact
                        .get(a_tgt)
                        .and_then(|&ca| {
                            if ca == usize::MAX {
                                None
                            } else {
                                Some(wds[g].grad_active[ca][q_tgt])
                            }
                        })
                        .unwrap_or(0.0);
                    if w_x != 0.0 && w_g > 1e-24 {
                        let w_fac = (0.5 * w_x / w_g) as f32;
                        for row in 0..n {
                            fb[row * b_len + g] += w_fac * (f0_b[row * b_len + g] as f32);
                        }
                    }

                    if atom_touches {
                        let sqrt_w = w_g.sqrt();
                        let host = batch.host_atoms[g];
                        if host == a_tgt {
                            for (r, &at) in row_atoms.iter().enumerate() {
                                if at != host {
                                    any_dx = true;
                                    dx_ao[r * b_len + g] = (sqrt_w * gphi[r * b_len + g][q_tgt]) as f32;
                                }
                            }
                        } else {
                            for (r, &at) in row_atoms.iter().enumerate() {
                                if at == a_tgt {
                                    any_dx = true;
                                    dx_ao[r * b_len + g] = (-sqrt_w * gphi[r * b_len + g][q_tgt]) as f32;
                                }
                            }
                        }
                    }
                }
                if any_dx {
                    gemm_nn_into_f32(n, b_len, m, &p_eff_sub, &dx_ao, &mut fb_ao);
                    for (d, &s) in fb.iter_mut().zip(fb_ao.iter()) {
                        *d += s;
                    }
                }
            }
            out_b
        })
        .collect();

    let mut fx_flat = vec![0.0f32; c_len * n_pts_f];
    fx_flat
        .par_chunks_exact_mut(n_pts_f)
        .enumerate()
        .for_each(|(xi, dst)| {
            for (bi, &off) in batch_pt_offsets.iter().enumerate() {
                let b_len = batch_slice[bi].coords.len();
                let src_b = &per_batch[bi][xi * n * b_len..(xi + 1) * n * b_len];
                for row in 0..n {
                    dst[row * chunk_pts + off..row * chunk_pts + off + b_len]
                        .copy_from_slice(&src_b[row * b_len..(row + 1) * b_len]);
                }
            }
        });
    fx_flat
}

#[allow(clippy::too_many_arguments)]
fn build_fx_batches_slice(
    n: usize,
    batch_slice: &[CosxSpatialBatch],
    wd_slice: &[Vec<CosxWeightDeriv>],
    ao_shells: &[CosxAoShell],
    p_eff: &[f64],
    p_r_derivs: &[Vec<f64>],
    f0_slice: &[Vec<f64>],
    gphi_slice: &[Vec<[f64; 3]>],
    range: std::ops::Range<usize>,
) -> Vec<Vec<Vec<f64>>> {
    let coords: Vec<usize> = range.collect();
    let c_len = coords.len();
    let n_atoms = p_r_derivs.len() / 3;
    let mut out = vec![Vec::with_capacity(batch_slice.len()); c_len];
    let per_batch: Vec<Vec<Vec<f64>>> = batch_slice
        .par_iter()
        .zip(wd_slice.par_iter())
        .zip(f0_slice.par_iter())
        .zip(gphi_slice.par_iter())
        .map(|(((batch, wds), f0_b), gphi)| {
            let m = batch.ao_indices.len();
            let b_len = batch.coords.len();

            let mut p_eff_sub = vec![0.0f64; n * m];
            for row in 0..n {
                for (j, &mu) in batch.ao_indices.iter().enumerate() {
                    p_eff_sub[row * m + j] = p_eff[row * n + mu];
                }
            }

            let mut row_atoms = Vec::with_capacity(m);
            let mut has_atom = vec![false; n_atoms];
            for &sh_idx in &batch.cand_shell_indices {
                let sh = &ao_shells[sh_idx];
                let nf = sh.n_functions();
                let at = sh.atom_index;
                if at < n_atoms {
                    has_atom[at] = true;
                }
                for _ in 0..nf {
                    row_atoms.push(at);
                }
            }
            for &ha in &batch.host_atoms {
                if ha < n_atoms {
                    has_atom[ha] = true;
                }
            }

            let mut sub = vec![0.0f64; n * m];
            let mut dx_ao = vec![0.0f64; m * b_len];
            let mut fb_ao = vec![0.0f64; n * b_len];
            let mut res = Vec::with_capacity(c_len);

            for &coord in &coords {
                let a_tgt = coord / 3;
                let q_tgt = coord % 3;
                let prd = &p_r_derivs[coord];
                for row in 0..n {
                    for (j, &mu) in batch.ao_indices.iter().enumerate() {
                        sub[row * m + j] = prd[row * n + mu];
                    }
                }
                let mut fb = vec![0.0f64; n * b_len];
                gemm_nn_into(n, b_len, m, &sub, &batch.x_mat, &mut fb);

                let atom_touches = a_tgt < n_atoms && has_atom[a_tgt];
                dx_ao.fill(0.0);
                let mut any_dx = false;
                for g in 0..b_len {
                    let w_g = batch.weights[g];
                    let w_x = wds[g]
                        .atom_to_compact
                        .get(a_tgt)
                        .and_then(|&ca| {
                            if ca == usize::MAX {
                                None
                            } else {
                                Some(wds[g].grad_active[ca][q_tgt])
                            }
                        })
                        .unwrap_or(0.0);
                    if w_x != 0.0 && w_g > 1e-24 {
                        let w_fac = 0.5 * w_x / w_g;
                        for row in 0..n {
                            fb[row * b_len + g] += w_fac * f0_b[row * b_len + g];
                        }
                    }

                    if atom_touches {
                        let sqrt_w = w_g.sqrt();
                        let host = batch.host_atoms[g];
                        if host == a_tgt {
                            for (r, &at) in row_atoms.iter().enumerate() {
                                if at != host {
                                    any_dx = true;
                                    dx_ao[r * b_len + g] = sqrt_w * gphi[r * b_len + g][q_tgt];
                                }
                            }
                        } else {
                            for (r, &at) in row_atoms.iter().enumerate() {
                                if at == a_tgt {
                                    any_dx = true;
                                    dx_ao[r * b_len + g] = -sqrt_w * gphi[r * b_len + g][q_tgt];
                                }
                            }
                        }
                    }
                }
                if any_dx {
                    gemm_nn_into(n, b_len, m, &p_eff_sub, &dx_ao, &mut fb_ao);
                    for (d, s) in fb.iter_mut().zip(fb_ao.iter()) {
                        *d += *s;
                    }
                }
                res.push(fb);
            }
            res
        })
        .collect();

    for b_vecs in per_batch {
        for (xi, fb) in b_vecs.into_iter().enumerate() {
            out[xi].push(fb);
        }
    }
    out
}

struct Term3aScratch {
    g_b: Vec<f64>,
    g_b_f32: Vec<f32>,
    bx_f32: Vec<f32>,
    k_sub0: Vec<f64>,
    k_sub0_f32: Vec<f32>,
    phi: Vec<f64>,
    hphi: Vec<[f64; 6]>,
    p_eff_sub_t: Vec<f64>,
    peff_f32: Vec<f32>,
    h_g: Vec<f64>,
    h_g_f32: Vec<f32>,
    row_atoms: Vec<usize>,
    active_atoms: Vec<bool>,
    act_coords: Vec<usize>,
    x_x_all: Vec<f64>,
    x_x_f32: Vec<f32>,
    ks: Vec<f64>,
    ks_f32: Vec<f32>,
    h_phi_1: Vec<f64>,
}

impl Term3aScratch {
    fn new(_n: usize, dim: usize) -> Self {
        Self {
            g_b: Vec::new(),
            g_b_f32: Vec::new(),
            bx_f32: Vec::new(),
            k_sub0: Vec::new(),
            k_sub0_f32: Vec::new(),
            phi: Vec::new(),
            hphi: Vec::new(),
            p_eff_sub_t: Vec::new(),
            peff_f32: Vec::new(),
            h_g: Vec::new(),
            h_g_f32: Vec::new(),
            row_atoms: Vec::new(),
            active_atoms: vec![false; dim / 3 + 1],
            act_coords: Vec::with_capacity(dim),
            x_x_all: Vec::new(),
            x_x_f32: Vec::new(),
            ks: Vec::new(),
            ks_f32: Vec::new(),
            h_phi_1: vec![0.0; dim],
        }
    }

    fn ensure(&mut self, n: usize, _dim: usize, m: usize, b_len: usize) {
        let nb = n * b_len;
        let mb = m * b_len;
        let nm = n * m;
        if self.g_b.len() < nb {
            self.g_b.resize(nb, 0.0);
            self.g_b_f32.resize(nb, 0.0);
        }
        if self.bx_f32.len() < mb {
            self.bx_f32.resize(mb, 0.0);
        }
        if self.k_sub0.len() < nm {
            self.k_sub0.resize(nm, 0.0);
            self.k_sub0_f32.resize(nm, 0.0);
        }
        if self.phi.len() < mb {
            self.phi.resize(mb, 0.0);
            self.hphi.resize(mb, [0.0; 6]);
            self.h_g.resize(mb, 0.0);
            self.h_g_f32.resize(mb, 0.0);
        }
        if self.p_eff_sub_t.len() < nm {
            self.p_eff_sub_t.resize(nm, 0.0);
            self.peff_f32.resize(nm, 0.0);
        }
    }
}

enum Khat3aTarget<'a> {
    Local(&'a mut [f64]),
    Locked(&'a [Mutex<Vec<f64>>]),
}

#[inline]
fn scatter_khat3a_rows<T: Copy, F: Fn(T) -> f64>(
    target: &mut Khat3aTarget<'_>,
    act_coords: &[usize],
    ao_indices: &[usize],
    n: usize,
    m: usize,
    src: &[T],
    to_f64: F,
) {
    let dm_act = act_coords.len() * m;
    for (ci, &coord) in act_coords.iter().enumerate() {
        let c_off = ci * m;
        let add_rows = |dst: &mut [f64]| {
            for row in 0..n {
                let src_r = &src[row * dm_act + c_off..row * dm_act + c_off + m];
                let dst_r = &mut dst[row * n..(row + 1) * n];
                for (j, &mu) in ao_indices.iter().enumerate() {
                    dst_r[mu] += to_f64(src_r[j]);
                }
            }
        };
        match target {
            Khat3aTarget::Local(buf) => add_rows(&mut buf[coord * n * n..(coord + 1) * n * n]),
            Khat3aTarget::Locked(locks) => {
                let mut guard = locks[coord].lock().expect("khat_3a lock");
                add_rows(&mut guard);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn accumulate_batch_g0_x_derivs_into(
    n: usize,
    dim: usize,
    eta: f64,
    batch: &CosxSpatialBatch,
    wds: &[CosxWeightDeriv],
    ao_shells: &[CosxAoShell],
    use_f32: bool,
    sc: &mut Term3aScratch,
    gphi: &[[f64; 3]],
    local_khat_3a: &mut Khat3aTarget<'_>,
    hess_k: &mut [f64],
) {
    let m = batch.ao_indices.len();
    let b_len = batch.coords.len();
    let mb = m * b_len;
    let n_atoms = dim / 3;

    sc.row_atoms.clear();
    sc.active_atoms[..n_atoms].fill(false);
    for &sh_idx in &batch.cand_shell_indices {
        let sh = &ao_shells[sh_idx];
        let at = sh.atom_index;
        if at < n_atoms {
            sc.active_atoms[at] = true;
        }
        for _ in 0..sh.n_functions() {
            sc.row_atoms.push(at);
        }
    }
    for &ha in &batch.host_atoms {
        if ha < n_atoms {
            sc.active_atoms[ha] = true;
        }
    }
    for wd in wds {
        for (ca, &wa) in wd.active_atoms.iter().enumerate() {
            if wa < n_atoms && !sc.active_atoms[wa] {
                let g = wd.grad_active[ca];
                if g[0].abs() > 1e-15 || g[1].abs() > 1e-15 || g[2].abs() > 1e-15 {
                    sc.active_atoms[wa] = true;
                }
            }
        }
    }
    sc.act_coords.clear();
    for at in 0..n_atoms {
        if sc.active_atoms[at] {
            sc.act_coords.push(at * 3);
            sc.act_coords.push(at * 3 + 1);
            sc.act_coords.push(at * 3 + 2);
        }
    }

    let n_act = sc.act_coords.len();
    if n_act > 0 && mb > 0 {
        if use_f32 {
            let need_x = n_act * mb;
            if sc.x_x_f32.len() < need_x {
                sc.x_x_f32.resize(need_x, 0.0);
            }
            for (ci, &coord) in sc.act_coords.iter().enumerate() {
                let a_tgt = coord / 3;
                let q_tgt = coord % 3;
                let x_x = &mut sc.x_x_f32[ci * mb..(ci + 1) * mb];
                for g in 0..b_len {
                    let w_g = batch.weights[g];
                    let sqrt_w = w_g.sqrt();
                    let host = batch.host_atoms[g];
                    let w_x = wds[g]
                        .atom_to_compact
                        .get(a_tgt)
                        .and_then(|&ca| {
                            if ca == usize::MAX {
                                None
                            } else {
                                Some(wds[g].grad_active[ca][q_tgt])
                            }
                        })
                        .unwrap_or(0.0);
                    let w_fac = if w_g > 1e-24 { 0.5 * w_x / w_g } else { 0.0 };
                    for r in 0..m {
                        let mut val = w_fac * batch.x_mat[r * b_len + g];
                        let at = sc.row_atoms[r];
                        if at != host {
                            if at == a_tgt {
                                val -= sqrt_w * gphi[r * b_len + g][q_tgt];
                            } else if host == a_tgt {
                                val += sqrt_w * gphi[r * b_len + g][q_tgt];
                            }
                        }
                        x_x[r * b_len + g] = val as f32;
                    }
                }
            }
            let need_ks = n * n_act * m;
            if sc.ks_f32.len() < need_ks {
                sc.ks_f32.resize(need_ks, 0.0);
            }
            gemm_nt_into_f32(
                n,
                n_act * m,
                b_len,
                &sc.g_b_f32[..n * b_len],
                &sc.x_x_f32[..need_x],
                &mut sc.ks_f32[..need_ks],
            );
            scatter_khat3a_rows(
                local_khat_3a,
                &sc.act_coords,
                &batch.ao_indices,
                n,
                m,
                &sc.ks_f32[..need_ks],
                |v| v as f64,
            );
        } else {
            let need_x = n_act * mb;
            if sc.x_x_all.len() < need_x {
                sc.x_x_all.resize(need_x, 0.0);
            }
            for (ci, &coord) in sc.act_coords.iter().enumerate() {
                let a_tgt = coord / 3;
                let q_tgt = coord % 3;
                let x_x = &mut sc.x_x_all[ci * mb..(ci + 1) * mb];
                for g in 0..b_len {
                    let w_g = batch.weights[g];
                    let sqrt_w = w_g.sqrt();
                    let host = batch.host_atoms[g];
                    let w_x = wds[g]
                        .atom_to_compact
                        .get(a_tgt)
                        .and_then(|&ca| {
                            if ca == usize::MAX {
                                None
                            } else {
                                Some(wds[g].grad_active[ca][q_tgt])
                            }
                        })
                        .unwrap_or(0.0);
                    let w_fac = if w_g > 1e-24 { 0.5 * w_x / w_g } else { 0.0 };
                    for r in 0..m {
                        let mut val = w_fac * batch.x_mat[r * b_len + g];
                        let at = sc.row_atoms[r];
                        if at != host {
                            if at == a_tgt {
                                val -= sqrt_w * gphi[r * b_len + g][q_tgt];
                            } else if host == a_tgt {
                                val += sqrt_w * gphi[r * b_len + g][q_tgt];
                            }
                        }
                        x_x[r * b_len + g] = val;
                    }
                }
            }
            let need_ks = n * n_act * m;
            if sc.ks.len() < need_ks {
                sc.ks.resize(need_ks, 0.0);
            }
            gemm_nt_into(
                n,
                n_act * m,
                b_len,
                &sc.g_b[..n * b_len],
                &sc.x_x_all[..need_x],
                &mut sc.ks[..need_ks],
            );
            scatter_khat3a_rows(
                local_khat_3a,
                &sc.act_coords,
                &batch.ao_indices,
                n,
                m,
                &sc.ks[..need_ks],
                |v| v,
            );
        }
    }

    let phi = &sc.phi[..mb];
    let h_g = &sc.h_g[..mb];
    let hphi = &sc.hphi[..mb];
    for g in 0..b_len {
        let w_g = batch.weights[g];
        if w_g <= 1e-24 {
            continue;
        }
        let sqrt_w = w_g.sqrt();
        let inv_2w = 0.5 / w_g;
        let host = batch.host_atoms[g];
        let wd = &wds[g];

        let mut h_phi = 0.0f64;
        sc.h_phi_1.fill(0.0);
        for r in 0..m {
            let hr = h_g[r * b_len + g];
            h_phi += hr * phi[r * b_len + g];
            let at = sc.row_atoms[r];
            if at != host {
                for q in 0..3 {
                    let dv = -gphi[r * b_len + g][q] * hr;
                    sc.h_phi_1[at * 3 + q] += dv;
                    sc.h_phi_1[host * 3 + q] -= dv;

                    for p in q..3 {
                        let hv = eta * sqrt_w * hr * hphi[r * b_len + g][sym3x3_idx(q, p)];
                        let aq = at * 3 + q;
                        let ap = at * 3 + p;
                        let hq = host * 3 + q;
                        let hp = host * 3 + p;
                        hess_k[aq * dim + ap] += hv;
                        hess_k[hq * dim + hp] += hv;
                        hess_k[aq * dim + hp] -= hv;
                        hess_k[hq * dim + ap] -= hv;
                        if q != p {
                            hess_k[ap * dim + aq] += hv;
                            hess_k[hp * dim + hq] += hv;
                            hess_k[ap * dim + hq] -= hv;
                            hess_k[hp * dim + aq] -= hv;
                        }
                    }
                }
            }
        }

        let k_w = wd.active_atoms.len();
        let d_w = 3 * k_w;
        for ca in 0..k_w {
            let a = wd.active_atoms[ca];
            for q in 0..3 {
                let x = a * 3 + q;
                let wx = wd.grad_active[ca][q];
                let s1_x = wx * sqrt_w * inv_2w;
                for y in 0..dim {
                    let term = eta * s1_x * sc.h_phi_1[y];
                    hess_k[x * dim + y] += term;
                    hess_k[y * dim + x] += term;
                }
                for cb in ca..k_w {
                    let ab = wd.active_atoms[cb];
                    for p in 0..3 {
                        if ca == cb && p < q {
                            continue;
                        }
                        let y = ab * 3 + p;
                        let wy = wd.grad_active[cb][p];
                        let wxy = wd.hess_active[(ca * 3 + q) * d_w + (cb * 3 + p)];
                        let s2_xy = sqrt_w * (wxy * inv_2w - wx * wy * inv_2w * inv_2w);
                        let val = eta * s2_xy * h_phi;
                        hess_k[x * dim + y] += val;
                        if x != y {
                            hess_k[y * dim + x] += val;
                        }
                    }
                }
            }
        }
    }
}

/// Precomputed `(t+1, u+1, v+1)` shift indices up to $l = 10$ (`286` terms).
static HERMITE_SHIFT1_TABLE: std::sync::LazyLock<Vec<[usize; 3]>> = std::sync::LazyLock::new(|| {
    (0..286)
        .map(|h| {
            let [t, u, v] = hermite_tuv_inv(h);
            [
                hermite_tuv_idx(t + 1, u, v),
                hermite_tuv_idx(t, u + 1, v),
                hermite_tuv_idx(t, u, v + 1),
            ]
        })
        .collect()
});

/// Precomputed 2nd-order Hermite shift indices `[xx, xy, xz, yy, yz, zz]` up to $l = 9$ (`220` terms).
static HERMITE_SHIFT2_TABLE: std::sync::LazyLock<Vec<[usize; 6]>> = std::sync::LazyLock::new(|| {
    (0..220)
        .map(|h| {
            let [t, u, v] = hermite_tuv_inv(h);
            [
                hermite_tuv_idx(t + 2, u, v),
                hermite_tuv_idx(t + 1, u + 1, v),
                hermite_tuv_idx(t + 1, u, v + 1),
                hermite_tuv_idx(t, u + 2, v),
                hermite_tuv_idx(t, u + 1, v + 1),
                hermite_tuv_idx(t, u, v + 2),
            ]
        })
        .collect()
});

/// Decodes `hermite_tuv_idx(t, u, v)` into `[t, u, v]`.
#[inline]
fn hermite_tuv_inv(idx: usize) -> [usize; 3] {
    let mut d = 0usize;
    loop {
        let off = (d * (d + 1) * (d + 2)) / 6;
        let next = ((d + 1) * (d + 2) * (d + 3)) / 6;
        if idx < next {
            let rem = idx - off;
            let mut s = 0usize;
            loop {
                let s_off = (s * (s + 1)) / 2;
                let s_next = ((s + 1) * (s + 2)) / 2;
                if rem < s_next {
                    let v = rem - s_off;
                    let u = s - v;
                    let t = d - s;
                    return [t, u, v];
                }
                s += 1;
            }
        }
        d += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::one_electron::compute_overlap;
    use calchem_model::Atom;

    fn test_h2_or_water() -> Molecule {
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

    fn make_dens(n: usize) -> Matrix2D {
        let mut p = Matrix2D::zeros(n, n);
        for i in 0..n {
            for j in 0..=i {
                let v = if i == j {
                    0.38 + 0.02 * (i as f64)
                } else {
                    0.04 * (((i * 3 + j * 7) % 9) as f64 - 4.0)
                };
                p.set(i, j, v);
                p.set(j, i, v);
            }
        }
        p
    }

    fn simple_fixed_grid(mol: &Molecule) -> Vec<crate::CosxGridPoint> {
        // Generate simple atom-centered quadrature shells with exact SSF-like smooth pair weight
        // evaluated identically in FD using a pure helper inside this test.
        let mut pts = Vec::new();
        let dirs = [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [0.577350269, 0.577350269, 0.577350269],
            [-0.577350269, 0.577350269, 0.577350269],
            [0.577350269, -0.577350269, 0.577350269],
            [0.577350269, 0.577350269, -0.577350269],
            [-0.577350269, -0.577350269, 0.577350269],
            [-0.577350269, 0.577350269, -0.577350269],
            [0.577350269, -0.577350269, -0.577350269],
            [-0.577350269, -0.577350269, -0.577350269],
        ];
        let radii = [0.6_f64, 1.4, 2.8];
        let raw_w = [0.4_f64, 1.2, 2.5];
        for (h_idx, atom) in mol.atoms.iter().enumerate() {
            for (&rad, &rw) in radii.iter().zip(raw_w.iter()) {
                for dir in &dirs {
                    let coords = [
                        atom.position_bohr[0] + rad * dir[0],
                        atom.position_bohr[1] + rad * dir[1],
                        atom.position_bohr[2] + rad * dir[2],
                    ];
                    // Pure smooth Gaussian partition weight for grid-agnostic test: w_H(r) = sum_? No, constant weight = raw_w
                    // -> check COSX with constant weight AND smooth host-co-moving weight!
                    pts.push(crate::CosxGridPoint {
                        coords,
                        weight: rw,
                        raw_weight: rw,
                        host_atom: h_idx,
                    });
                }
            }
        }
        pts
    }

    fn smooth_host_weight_and_deriv(
        mol: &Molecule,
        host: usize,
        r: [f64; 3],
        raw_w: f64,
    ) -> CosxWeightDeriv {
        // Test smooth analytic weight w = raw_w * (1 / n_atoms) * exp(-0.1 * sum_{a != host} |r - R_a|^2)
        //Wait: to keep S_num constant under rigid translation, it depends only on |r - R_a|^2!
        let n_atoms = mol.atoms.len();
        let mut s2 = 0.0;
        let mut diff_sum = [0.0; 3];
        for (a, atom) in mol.atoms.iter().enumerate() {
            if a == host {
                continue;
            }
            for q in 0..3 {
                let d = r[q] - atom.position_bohr[q];
                s2 += d * d;
                diff_sum[q] += d;
            }
        }
        let c = 0.05;
        let w = raw_w * (-c * s2).exp();
        let mut grad_active = vec![[0.0; 3]; n_atoms];
        for a in 0..n_atoms {
            if a == host {
                continue;
            }
            for q in 0..3 {
                let d = r[q] - mol.atoms[a].position_bohr[q];
                // r - R_a moves as -dR_a and +dR_host
                let da = 2.0 * c * d * w;
                grad_active[a][q] += da;
                grad_active[host][q] -= da;
            }
        }
        let dim = 3 * n_atoms;
        let mut hess_active = vec![0.0; dim * dim];
        // Analytic 2nd deriv of w = raw_w * exp(-c * sum_{a!=host} |r - R_a|^2) with r = R_host + u:
        for a in 0..n_atoms {
            if a == host {
                continue;
            }
            for b in 0..n_atoms {
                if b == host {
                    continue;
                }
                for q in 0..3 {
                    let da = r[q] - mol.atoms[a].position_bohr[q];
                    for p in 0..3 {
                        let db = r[p] - mol.atoms[b].position_bohr[p];
                        let mut val = 4.0 * c * c * da * db * w;
                        if a == b && q == p {
                            val -= 2.0 * c * w;
                        }
                        let aq = a * 3 + q;
                        let bp = b * 3 + p;
                        let hq = host * 3 + q;
                        let hp = host * 3 + p;
                        hess_active[aq * dim + bp] += val;
                        hess_active[hq * dim + bp] -= val;
                        hess_active[aq * dim + hp] -= val;
                        hess_active[hq * dim + hp] += val;
                    }
                }
            }
        }
        CosxWeightDeriv {
            weight: w,
            active_atoms: (0..n_atoms).collect(),
            atom_to_compact: (0..n_atoms).collect(),
            grad_active,
            hess_active,
        }
    }

    fn overlap_first_derivs(mol: &Molecule, basis: &BasisSet) -> Vec<Matrix2D> {
        let dim = 3 * mol.atoms.len();
        let n = basis.n_ao;
        let mut ds = vec![Matrix2D::zeros(n, n); dim];
        let h = 1e-4;
        for col in 0..dim {
            let a = col / 3;
            let q = col % 3;
            let mut mp = mol.clone();
            mp.atoms[a].position_bohr[q] += h;
            let mut mm = mol.clone();
            mm.atoms[a].position_bohr[q] -= h;
            let sp = compute_overlap(&BasisSet::from_name("6-31G(d)", &mp).unwrap());
            let sm = compute_overlap(&BasisSet::from_name("6-31G(d)", &mm).unwrap());
            for i in 0..(n * n) {
                ds[col].data[i] = (sp.data[i] - sm.data[i]) / (2.0 * h);
            }
        }
        ds
    }

    #[test]
    fn cosx_skeleton_and_hessian_match_4pt_fd_cpu_and_gpu() {
        let mol = test_h2_or_water();
        let basis = BasisSet::from_name("6-31G(d)", &mol).unwrap();
        let p = make_dens(basis.n_ao);
        let ds = overlap_first_derivs(&mol, &basis);

        let build_pts = |m_s: &Molecule| -> Vec<crate::CosxGridPoint> {
            simple_fixed_grid(m_s)
                .into_iter()
                .map(|mut pt| {
                    let wd = smooth_host_weight_and_deriv(m_s, pt.host_atom, pt.coords, pt.raw_weight);
                    pt.weight = wd.weight;
                    pt
                })
                .collect()
        };

        for (c_hf, omega, lr_beta) in [(1.0, None, 0.0), (0.222, Some(0.2), 0.778)] {
            let pts = build_pts(&mol);
            let eng = CosxEngine::new(&basis, &pts, false);
            let (k_skel, h_k) = eng.compute_exchange_skeleton_and_hessian(
                &mol,
                &basis,
                &p,
                &ds,
                c_hf,
                omega,
                lr_beta,
                1e-13,
                |host, coords, raw_w| smooth_host_weight_and_deriv(&mol, host, coords, raw_w),
            );

            let eval_k = |m_s: &Molecule| -> Matrix2D {
                let b_s = BasisSet::from_name("6-31G(d)", m_s).unwrap();
                let p_s = build_pts(m_s);
                let e_s = CosxEngine::new(&b_s, &p_s, false);
                let kd = if let Some(om) = omega {
                    e_s.build_k_rsh(&p.data, c_hf, lr_beta, om, 1e-13)
                } else {
                    let mut v = e_s.build_k(&p.data, None, 1e-13);
                    for x in &mut v {
                        *x *= c_hf;
                    }
                    v
                };
                Matrix2D {
                    rows: b_s.n_ao,
                    cols: b_s.n_ao,
                    data: kd,
                }
            };

            let h = 5e-4;
            for col in 0..9 {
                let a = col / 3;
                let q = col % 3;
                let shift = |delta: f64| -> Molecule {
                    let mut m = mol.clone();
                    m.atoms[a].position_bohr[q] += delta;
                    m
                };
                let kp2 = eval_k(&shift(2.0 * h));
                let kp1 = eval_k(&shift(h));
                let km1 = eval_k(&shift(-h));
                let km2 = eval_k(&shift(-2.0 * h));
                let mut max_err = 0.0f64;
                for i in 0..k_skel[col].data.len() {
                    let fd = (-kp2.data[i] + 8.0 * kp1.data[i] - 8.0 * km1.data[i] + km2.data[i])
                        / (12.0 * h);
                    max_err = max_err.max((k_skel[col].data[i] - fd).abs());
                }
                assert!(
                    max_err < 1e-8,
                    "COSX K_skel omega={omega:?} col={col} err={max_err}"
                );
            }

            // Verify 2nd deriv H_k against 4-pt FD of fixed-P 1st derivative of 0.5*Tr(P K)
            let eval_dk = |m_s: &Molecule, row: usize| -> f64 {
                let b_s = BasisSet::from_name("6-31G(d)", m_s).unwrap();
                let p_s = build_pts(m_s);
                let e_s = CosxEngine::new(&b_s, &p_s, false);
                let ds_s = overlap_first_derivs(m_s, &b_s);
                let (ks, _) = e_s.compute_exchange_skeleton_and_hessian(
                    m_s,
                    &b_s,
                    &p,
                    &ds_s,
                    c_hf,
                    omega,
                    lr_beta,
                    1e-13,
                    |host, coords, raw_w| smooth_host_weight_and_deriv(m_s, host, coords, raw_w),
                );
                0.5 * p.data.iter().zip(ks[row].data.iter()).map(|(x, y)| x * y).sum::<f64>()
            };

            for col in 0..9 {
                let a = col / 3;
                let q = col % 3;
                for row in 0..9 {
                    let fd_h = (-eval_dk(&{ let mut m = mol.clone(); m.atoms[a].position_bohr[q] += 2.0 * h; m }, row)
                        + 8.0 * eval_dk(&{ let mut m = mol.clone(); m.atoms[a].position_bohr[q] += h; m }, row)
                        - 8.0 * eval_dk(&{ let mut m = mol.clone(); m.atoms[a].position_bohr[q] -= h; m }, row)
                        + eval_dk(&{ let mut m = mol.clone(); m.atoms[a].position_bohr[q] -= 2.0 * h; m }, row))
                        / (12.0 * h);
                    assert!(
                        (h_k.get(row, col) - fd_h).abs() < 1e-8,
                        "COSX H_k omega={omega:?} ({row},{col}): ana={} fd={fd_h}",
                        h_k.get(row, col)
                    );
                }
            }

            if calchem_cuda::is_cuda_available() {
                let eng_g = CosxEngine::new(&basis, &pts, true);
                let fb_before = eng_g.inner.gpu_fallback_invocations.load(Ordering::Relaxed);
                let (kg, hg) = eng_g.compute_exchange_skeleton_and_hessian(
                    &mol,
                    &basis,
                    &p,
                    &ds,
                    c_hf,
                    omega,
                    lr_beta,
                    1e-13,
                    |host, coords, raw_w| smooth_host_weight_and_deriv(&mol, host, coords, raw_w),
                );
                let fb_after = eng_g.inner.gpu_fallback_invocations.load(Ordering::Relaxed);
                assert_eq!(fb_after - fb_before, 0, "COSX GPU skeleton must have 0 fallbacks");
                for col in 0..9 {
                    for i in 0..kg[col].data.len() {
                        assert!((kg[col].data[i] - k_skel[col].data[i]).abs() < 1e-8);
                    }
                }
                for i in 0..81 {
                    assert!((hg.data[i] - h_k.data[i]).abs() < 1e-8);
                }
            }
        }
    }
}
