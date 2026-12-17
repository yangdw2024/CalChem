//! Spin-polarized (UKS) analytical Kohn-Sham XC skeleton Fock derivatives
//! $V_{\text{xc},\sigma}^{[x]}[P_\alpha, P_\beta]$ and explicit second nuclear derivatives
//! $E_{\text{xc}}^{(xy)}[P_\alpha, P_\beta]$ at fixed spin densities $(P_\alpha, P_\beta)$.
//!
//! Supports LDA, GGA, Hybrid, Range-Separated Hybrid, and Meta-GGA (`r2SCAN`, `M06-2X`, `TPSSh`)
//! functionals via `eval_xc_uks_full_derivs2`, 3rd-order AO derivatives
//! (`eval_shells_deriv3_batch_into`), and sparse SSF Becke quadrature weight 1st/2nd derivatives
//! (`becke_weight_first_and_second_derivs_into`).

use std::sync::Mutex;

use calchem_basis::BasisSet;
use calchem_model::Molecule;
use calchem_tensor::{gemm_nn_into, Matrix2D};
use rayon::prelude::*;

use crate::ao_grid::{eval_shells_deriv3_batch_into, PrecomputedAoShell};
use crate::grid::{
    becke_weight_first_and_second_derivs_into, BeckeDerivScratch, BeckeWeightDerivs, GridPoint,
    MolecularGrid,
};
use crate::mgga::eval_xc_uks_full_derivs2;
use crate::xc::XcFunctional;
use crate::xc_ad::RHO_CUTOFF;

const BATCH_SIZE: usize = 128;

#[inline(always)]
const fn d2_idx(q: usize, p: usize) -> usize {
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

#[inline(always)]
const fn d3_idx(q: usize, p: usize, k: usize) -> usize {
    let (mut a, mut b, mut c) = (q, p, k);
    if a > b {
        std::mem::swap(&mut a, &mut b);
    }
    if b > c {
        std::mem::swap(&mut b, &mut c);
    }
    if a > b {
        std::mem::swap(&mut a, &mut b);
    }
    match (a, b, c) {
        (0, 0, 0) => 0,
        (0, 0, 1) => 1,
        (0, 0, 2) => 2,
        (0, 1, 1) => 3,
        (0, 1, 2) => 4,
        (0, 2, 2) => 5,
        (1, 1, 1) => 6,
        (1, 1, 2) => 7,
        (1, 2, 2) => 8,
        _ => 9,
    }
}

/// Evaluates spin-polarized XC skeleton Fock derivatives $(V_{\text{xc},\alpha}^{[x]}, V_{\text{xc},\beta}^{[x]})$
/// and explicit second nuclear derivatives $E_{\text{xc}}^{(xy)}[P_\alpha, P_\beta]$.
#[allow(clippy::type_complexity)]
pub fn xc_skeleton_fock_and_hessian_uks(
    mol: &Molecule,
    basis: &BasisSet,
    grid: &MolecularGrid,
    func: XcFunctional,
    p_alpha: &Matrix2D,
    p_beta: &Matrix2D,
) -> (Vec<Matrix2D>, Vec<Matrix2D>, Matrix2D) {
    let n_atoms = mol.atoms.len();
    let dim = 3 * n_atoms;
    let n = basis.n_ao;
    if n_atoms == 0 || n == 0 || (grid.points.is_empty() && grid.streaming.is_none()) {
        return (
            (0..dim).map(|_| Matrix2D::zeros(n, n)).collect(),
            (0..dim).map(|_| Matrix2D::zeros(n, n)).collect(),
            Matrix2D::zeros(dim, dim),
        );
    }

    let shells = PrecomputedAoShell::from_basis(basis);
    let va_locks: Vec<Mutex<Matrix2D>> =
        (0..dim).map(|_| Mutex::new(Matrix2D::zeros(n, n))).collect();
    let vb_locks: Vec<Mutex<Matrix2D>> =
        (0..dim).map(|_| Mutex::new(Matrix2D::zeros(n, n))).collect();
    let h_lock = Mutex::new(Matrix2D::zeros(dim, dim));
    let is_mgga = func.is_meta_gga();

    let flush_batch = |va_local: &mut [f64],
                       vb_local: &mut [f64],
                       ao_indices: &[usize],
                       act_coords: &[usize],
                       local_h: &mut [f64]| {
        let m = ao_indices.len();
        let mm = m * m;
        for (slot, &coord) in act_coords.iter().enumerate() {
            let src_a = &va_local[slot * mm..(slot + 1) * mm];
            if src_a.iter().any(|&v| v != 0.0) {
                let mut mat = va_locks[coord].lock().expect("va_skel lock");
                let dst = &mut mat.data;
                for r in 0..m {
                    let mu = ao_indices[r];
                    let row_off = mu * n;
                    let s_off = r * m;
                    for c in 0..m {
                        let nu = ao_indices[c];
                        let v = src_a[s_off + c];
                        if v != 0.0 {
                            dst[row_off + nu] += v;
                        }
                    }
                }
            }
            let src_b = &vb_local[slot * mm..(slot + 1) * mm];
            if src_b.iter().any(|&v| v != 0.0) {
                let mut mat = vb_locks[coord].lock().expect("vb_skel lock");
                let dst = &mut mat.data;
                for r in 0..m {
                    let mu = ao_indices[r];
                    let row_off = mu * n;
                    let s_off = r * m;
                    for c in 0..m {
                        let nu = ao_indices[c];
                        let v = src_b[s_off + c];
                        if v != 0.0 {
                            dst[row_off + nu] += v;
                        }
                    }
                }
            }
        }
        if local_h.iter().any(|&v| v != 0.0) {
            let mut hg = h_lock.lock().expect("h_uks lock");
            for (d, &s) in hg.data.iter_mut().zip(local_h.iter()) {
                *d += s;
            }
            local_h.fill(0.0);
        }
    };

    let run_host_batch = |host: usize, pts: &[GridPoint]| {
        if pts.is_empty() {
            return;
        }
        let b = pts.len();
        let mut coords = Vec::with_capacity(b);
        let mut raw_w = Vec::with_capacity(b);
        for gp in pts {
            coords.push(gp.coords);
            raw_w.push(gp.raw_weight);
        }

        // Gather candidate shells touching this batch.
        let mut cx = 0.0;
        let mut cy = 0.0;
        let mut cz = 0.0;
        for c in &coords {
            cx += c[0];
            cy += c[1];
            cz += c[2];
        }
        let inv_b = 1.0 / (b as f64);
        let center = [cx * inv_b, cy * inv_b, cz * inv_b];
        let mut b_rad2 = 0.0f64;
        for c in &coords {
            let dx = c[0] - center[0];
            let dy = c[1] - center[1];
            let dz = c[2] - center[2];
            b_rad2 = b_rad2.max(dx * dx + dy * dy + dz * dz);
        }
        let b_rad = b_rad2.sqrt();

        let mut cand_shells: Vec<&PrecomputedAoShell> = Vec::with_capacity(shells.len());
        let mut ao_indices = Vec::new();
        let mut ao_atoms = Vec::new();
        for sh in &shells {
            let dx = sh.center[0] - center[0];
            let dy = sh.center[1] - center[1];
            let dz = sh.center[2] - center[2];
            let r_cut = sh.r_cutoff + b_rad;
            if dx * dx + dy * dy + dz * dz <= r_cut * r_cut {
                cand_shells.push(sh);
                let n_fn = sh.n_functions();
                for k in 0..n_fn {
                    ao_indices.push(sh.ao_offset + k);
                    ao_atoms.push(sh.atom_index);
                }
            }
        }
        let m = ao_indices.len();
        if m == 0 {
            return;
        }
        let mb = m * b;
        let mm = m * m;

        // Evaluate AO values, 1st, 2nd, and 3rd derivatives.
        let mut ao_4b = vec![0.0f64; 4 * mb];
        let mut h2 = [
            vec![0.0f64; mb],
            vec![0.0f64; mb],
            vec![0.0f64; mb],
            vec![0.0f64; mb],
            vec![0.0f64; mb],
            vec![0.0f64; mb],
        ];
        let mut d3_bufs = [
            vec![0.0f64; mb],
            vec![0.0f64; mb],
            vec![0.0f64; mb],
            vec![0.0f64; mb],
            vec![0.0f64; mb],
            vec![0.0f64; mb],
            vec![0.0f64; mb],
            vec![0.0f64; mb],
            vec![0.0f64; mb],
            vec![0.0f64; mb],
        ];
        {
            let (d0, r) = d3_bufs.split_at_mut(1);
            let (d1, r) = r.split_at_mut(1);
            let (d2, r) = r.split_at_mut(1);
            let (d3b, r) = r.split_at_mut(1);
            let (d4, r) = r.split_at_mut(1);
            let (d5, r) = r.split_at_mut(1);
            let (d6, r) = r.split_at_mut(1);
            let (d7, r) = r.split_at_mut(1);
            let (d8, d9) = r.split_at_mut(1);
            let mut d3_refs: [&mut [f64]; 10] = [
                &mut d0[0], &mut d1[0], &mut d2[0], &mut d3b[0], &mut d4[0],
                &mut d5[0], &mut d6[0], &mut d7[0], &mut d8[0], &mut d9[0],
            ];
            let (h0, hr) = h2.split_at_mut(1);
            let (h1, hr) = hr.split_at_mut(1);
            let (h2b, hr) = hr.split_at_mut(1);
            let (h3, hr) = hr.split_at_mut(1);
            let (h4, h5) = hr.split_at_mut(1);
            eval_shells_deriv3_batch_into(
                &cand_shells,
                &coords,
                &mut ao_4b,
                &mut h0[0],
                &mut h1[0],
                &mut h2b[0],
                &mut h3[0],
                &mut h4[0],
                &mut h5[0],
                Some(&mut d3_refs),
            );
        }

        let mut phi = vec![0.0f64; mb];
        let mut dphi_x = vec![0.0f64; mb];
        let mut dphi_y = vec![0.0f64; mb];
        let mut dphi_z = vec![0.0f64; mb];
        let stride4 = 4 * b;
        for r in 0..m {
            let src = r * stride4;
            let dst = r * b;
            phi[dst..dst + b].copy_from_slice(&ao_4b[src..src + b]);
            dphi_x[dst..dst + b].copy_from_slice(&ao_4b[src + b..src + 2 * b]);
            dphi_y[dst..dst + b].copy_from_slice(&ao_4b[src + 2 * b..src + 3 * b]);
            dphi_z[dst..dst + b].copy_from_slice(&ao_4b[src + 3 * b..src + 4 * b]);
        }
        let phi = &phi[..];
        let dphi: [&[f64]; 3] = [&dphi_x[..], &dphi_y[..], &dphi_z[..]];

        // Extract sub-densities P_alpha, P_beta.
        let mut pa_sub = vec![0.0f64; mm];
        let mut pb_sub = vec![0.0f64; mm];
        for (r, &mu) in ao_indices.iter().enumerate() {
            let row_a = &p_alpha.data[mu * n..(mu + 1) * n];
            let row_b = &p_beta.data[mu * n..(mu + 1) * n];
            let da = &mut pa_sub[r * m..(r + 1) * m];
            let db = &mut pb_sub[r * m..(r + 1) * m];
            for (c, &nu) in ao_indices.iter().enumerate() {
                da[c] = row_a[nu];
                db[c] = row_b[nu];
            }
        }

        // Compute F_sigma = P_sigma * phi, G_sigma,k = P_sigma * d_k phi, H_sigma,qp = P_sigma * h_qp phi.
        let mut p_phi_a = vec![0.0f64; mb];
        let mut p_phi_b = vec![0.0f64; mb];
        gemm_nn_into(m, b, m, &pa_sub, phi, &mut p_phi_a);
        gemm_nn_into(m, b, m, &pb_sub, phi, &mut p_phi_b);

        let mut p_dphi_a = [vec![0.0f64; mb], vec![0.0f64; mb], vec![0.0f64; mb]];
        let mut p_dphi_b = [vec![0.0f64; mb], vec![0.0f64; mb], vec![0.0f64; mb]];
        for k in 0..3 {
            gemm_nn_into(m, b, m, &pa_sub, dphi[k], &mut p_dphi_a[k]);
            gemm_nn_into(m, b, m, &pb_sub, dphi[k], &mut p_dphi_b[k]);
        }

        // Compute grid spin densities, gradients, and kinetic energy densities.
        let mut rho_a = vec![0.0f64; b];
        let mut rho_b = vec![0.0f64; b];
        let mut ga = [[0.0f64; 3]; BATCH_SIZE];
        let mut gb = [[0.0f64; 3]; BATCH_SIZE];
        let mut tau_a = vec![0.0f64; b];
        let mut tau_b = vec![0.0f64; b];
        let mut g_a_vec = if b > BATCH_SIZE {
            vec![[0.0f64; 3]; b]
        } else {
            Vec::new()
        };
        let mut g_b_vec = if b > BATCH_SIZE {
            vec![[0.0f64; 3]; b]
        } else {
            Vec::new()
        };
        let (ga_s, gb_s): (&mut [[f64; 3]], &mut [[f64; 3]]) = if b <= BATCH_SIZE {
            (&mut ga[..b], &mut gb[..b])
        } else {
            (&mut g_a_vec, &mut g_b_vec)
        };

        for r in 0..m {
            let off = r * b;
            for g in 0..b {
                let p = phi[off + g];
                let pa = p_phi_a[off + g];
                let pb = p_phi_b[off + g];
                rho_a[g] += p * pa;
                rho_b[g] += p * pb;
                for k in 0..3 {
                    let dk = dphi[k][off + g];
                    ga_s[g][k] += 2.0 * dk * pa;
                    gb_s[g][k] += 2.0 * dk * pb;
                    if is_mgga {
                        tau_a[g] += 0.5 * dk * p_dphi_a[k][off + g];
                        tau_b[g] += 0.5 * dk * p_dphi_b[k][off + g];
                    }
                }
            }
        }

        // Identify non-host AO atoms in this batch.
        let mut atom_seen = vec![false; n_atoms];
        let mut nonhost_ao_atoms = Vec::new();
        for &a in &ao_atoms {
            if a != host && !atom_seen[a] {
                atom_seen[a] = true;
                nonhost_ao_atoms.push(a);
            }
        }

        let mut becke_scratch = BeckeDerivScratch::default();
        let mut becke_derivs = BeckeWeightDerivs::default();

        // Undifferentiated effective weights for Part B & explicit AO 2nd derivs.
        let mut w_ra = vec![0.0f64; b];
        let mut w_rb = vec![0.0f64; b];
        let mut w_ga = [vec![0.0f64; b], vec![0.0f64; b], vec![0.0f64; b]];
        let mut w_gb = [vec![0.0f64; b], vec![0.0f64; b], vec![0.0f64; b]];
        let mut w_ta = vec![0.0f64; b];
        let mut w_tb = vec![0.0f64; b];

        let mut coord_to_slot = vec![usize::MAX; dim];
        let mut act_coords: Vec<usize> = Vec::new();
        let mut va_local: Vec<f64> = Vec::new();
        let mut vb_local: Vec<f64> = Vec::new();
        let mut local_h = vec![0.0f64; dim * dim];

        // Per-point active coordinate staging buffers.
        let mut pt_coords: Vec<usize> = Vec::new();
        let mut xi1: Vec<[f64; 7]> = Vec::new();
        let mut g1a: Vec<[f64; 3]> = Vec::new();
        let mut g1b: Vec<[f64; 3]> = Vec::new();
        let mut w1: Vec<f64> = Vec::new();

        // Per-batch Part A weight buffers indexed by (slot * b + g).
        let mut c_wra: Vec<f64> = Vec::new();
        let mut c_wrb: Vec<f64> = Vec::new();
        let mut c_wga: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut c_wgb: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut c_wta: Vec<f64> = Vec::new();
        let mut c_wtb: Vec<f64> = Vec::new();

        let ensure_slot = |coord: usize,
                           coord_to_slot: &mut [usize],
                           act_coords: &mut Vec<usize>,
                           c_wra: &mut Vec<f64>,
                           c_wrb: &mut Vec<f64>,
                           c_wga: &mut [Vec<f64>; 3],
                           c_wgb: &mut [Vec<f64>; 3],
                           c_wta: &mut Vec<f64>,
                           c_wtb: &mut Vec<f64>|
         -> usize {
            let s = coord_to_slot[coord];
            if s != usize::MAX {
                return s;
            }
            let ns = act_coords.len();
            coord_to_slot[coord] = ns;
            act_coords.push(coord);
            c_wra.resize((ns + 1) * b, 0.0);
            c_wrb.resize((ns + 1) * b, 0.0);
            for k in 0..3 {
                c_wga[k].resize((ns + 1) * b, 0.0);
                c_wgb[k].resize((ns + 1) * b, 0.0);
            }
            c_wta.resize((ns + 1) * b, 0.0);
            c_wtb.resize((ns + 1) * b, 0.0);
            ns
        };

        for g in 0..b {
            let ra = rho_a[g].max(0.0);
            let rb = rho_b[g].max(0.0);
            if ra + rb < RHO_CUTOFF {
                continue;
            }
            let gva = ga_s[g];
            let gvb = gb_s[g];
            let gaa = gva[0] * gva[0] + gva[1] * gva[1] + gva[2] * gva[2];
            let gbb = gvb[0] * gvb[0] + gvb[1] * gvb[1] + gvb[2] * gvb[2];
            let gab = gva[0] * gvb[0] + gva[1] * gvb[1] + gva[2] * gvb[2];
            let ta = if is_mgga { tau_a[g].max(0.0) } else { 0.0 };
            let tb = if is_mgga { tau_b[g].max(0.0) } else { 0.0 };

            let xc = eval_xc_uks_full_derivs2(func, ra, rb, gaa, gab, gbb, ta, tb);
            becke_weight_first_and_second_derivs_into(
                mol,
                host,
                coords[g],
                raw_w[g],
                &mut becke_scratch,
                &mut becke_derivs,
            );
            let w_g = becke_derivs.weight;

            let v_ra = xc.g[0];
            let v_rb = xc.g[1];
            let v_gaa = xc.g[2];
            let v_gab = xc.g[3];
            let v_gbb = xc.g[4];
            let v_ta = xc.g[5];
            let v_tb = xc.g[6];

            w_ra[g] = w_g * v_ra;
            w_rb[g] = w_g * v_rb;
            for k in 0..3 {
                w_ga[k][g] = w_g * (2.0 * v_gaa * gva[k] + v_gab * gvb[k]);
                w_gb[k][g] = w_g * (2.0 * v_gbb * gvb[k] + v_gab * gva[k]);
            }
            if is_mgga {
                w_ta[g] = 0.5 * w_g * v_ta;
                w_tb[g] = 0.5 * w_g * v_tb;
            }

            // Collect active coordinates at point g.
            pt_coords.clear();
            xi1.clear();
            g1a.clear();
            g1b.clear();
            w1.clear();

            for &a in &nonhost_ao_atoms {
                for q in 0..3 {
                    let x = a * 3 + q;
                    pt_coords.push(x);
                    xi1.push([0.0; 7]);
                    g1a.push([0.0; 3]);
                    g1b.push([0.0; 3]);
                    w1.push(0.0);
                }
            }
            if !nonhost_ao_atoms.is_empty() || !becke_derivs.active_atoms.is_empty() {
                for q in 0..3 {
                    let x = host * 3 + q;
                    pt_coords.push(x);
                    xi1.push([0.0; 7]);
                    g1a.push([0.0; 3]);
                    g1b.push([0.0; 3]);
                    w1.push(0.0);
                }
            }
            let n_ao_act = nonhost_ao_atoms.len();
            let host_base = if !nonhost_ao_atoms.is_empty() || !becke_derivs.active_atoms.is_empty() {
                Some(n_ao_act * 3)
            } else {
                None
            };

            let find_or_push = |coord: usize,
                                pt_coords: &mut Vec<usize>,
                                xi1: &mut Vec<[f64; 7]>,
                                g1a: &mut Vec<[f64; 3]>,
                                g1b: &mut Vec<[f64; 3]>,
                                w1: &mut Vec<f64>|
             -> usize {
                if let Some(pos) = pt_coords.iter().position(|&c| c == coord) {
                    pos
                } else {
                    let pos = pt_coords.len();
                    pt_coords.push(coord);
                    xi1.push([0.0; 7]);
                    g1a.push([0.0; 3]);
                    g1b.push([0.0; 3]);
                    w1.push(0.0);
                    pos
                }
            };

            // Accumulate AO density first derivatives rho_sigma^x, grad_rho_sigma^x, tau_sigma^x.
            for r in 0..m {
                let a = ao_atoms[r];
                if a == host {
                    continue;
                }
                let local_a = nonhost_ao_atoms.iter().position(|&aa| aa == a).unwrap();
                let off = r * b + g;
                let pa = p_phi_a[off];
                let pb = p_phi_b[off];
                let ph = phi[off];
                for q in 0..3 {
                    let idx_p = local_a * 3 + q;
                    let dq_phi = dphi[q][off];
                    let dr_a = -2.0 * dq_phi * pa;
                    let dr_b = -2.0 * dq_phi * pb;
                    xi1[idx_p][0] += dr_a;
                    xi1[idx_p][1] += dr_b;
                    if let Some(hb) = host_base {
                        xi1[hb + q][0] -= dr_a;
                        xi1[hb + q][1] -= dr_b;
                    }
                    for k in 0..3 {
                        let d2_kq = h2[d2_idx(q, k)][off];
                        let dg_a = -2.0 * (d2_kq * pa + dq_phi * p_dphi_a[k][off]);
                        let dg_b = -2.0 * (d2_kq * pb + dq_phi * p_dphi_b[k][off]);
                        g1a[idx_p][k] += dg_a;
                        g1b[idx_p][k] += dg_b;
                        if let Some(hb) = host_base {
                            g1a[hb + q][k] -= dg_a;
                            g1b[hb + q][k] -= dg_b;
                        }
                        if is_mgga {
                            let dt_a = -d2_kq * p_dphi_a[k][off];
                            let dt_b = -d2_kq * p_dphi_b[k][off];
                            xi1[idx_p][5] += dt_a;
                            xi1[idx_p][6] += dt_b;
                            if let Some(hb) = host_base {
                                xi1[hb + q][5] -= dt_a;
                                xi1[hb + q][6] -= dt_b;
                            }
                        }
                    }
                    let _ = ph;
                }
            }

            // Fill Becke weight first derivatives (sparse).
            for (ci, &atom) in becke_derivs.active_atoms.iter().enumerate() {
                for q in 0..3 {
                    let x = atom * 3 + q;
                    let pos = find_or_push(x, &mut pt_coords, &mut xi1, &mut g1a, &mut g1b, &mut w1);
                    w1[pos] += becke_derivs.grad_active[ci][q];
                }
            }

            // Fill gamma first derivatives from grad_rho first derivatives.
            let n_pt = pt_coords.len();
            for p in 0..n_pt {
                let da = g1a[p];
                let db = g1b[p];
                xi1[p][2] = 2.0 * (gva[0] * da[0] + gva[1] * da[1] + gva[2] * da[2]);
                xi1[p][3] = (gva[0] * db[0] + gva[1] * db[1] + gva[2] * db[2])
                    + (gvb[0] * da[0] + gvb[1] * da[1] + gvb[2] * da[2]);
                xi1[p][4] = 2.0 * (gvb[0] * db[0] + gvb[1] * db[1] + gvb[2] * db[2]);
            }

            // Explicit weight 2nd derivative: w^(xy) * f_xc.
            let n_ba = becke_derivs.active_atoms.len();
            let dim_act_w = 3 * n_ba;
            for i in 0..n_ba {
                let ai = becke_derivs.active_atoms[i];
                for j in i..n_ba {
                    let aj = becke_derivs.active_atoms[j];
                    for q in 0..3 {
                        let x = ai * 3 + q;
                        let cx_w = i * 3 + q;
                        for p in 0..3 {
                            let y = aj * 3 + p;
                            let cy_w = j * 3 + p;
                            let val = becke_derivs.hess_active[cx_w * dim_act_w + cy_w] * xc.f_xc;
                            local_h[x * dim + y] += val;
                            if i != j {
                                local_h[y * dim + x] += val;
                            }
                        }
                    }
                }
            }

            // Explicit weight x density + density x density kernel terms, and Part A weight staging.
            for pi in 0..n_pt {
                let x = pt_coords[pi];
                let w_x = w1[pi];
                let x1 = xi1[pi];
                let ga1 = g1a[pi];
                let gb1 = g1b[pi];

                // H * xi1[pi]
                let mut hx = [0.0f64; 7];
                for r in 0..7 {
                    let mut acc = 0.0;
                    for c in 0..7 {
                        acc += xc.hess(r, c) * x1[c];
                    }
                    hx[r] = acc;
                }

                // Stage Part A derivative weights for skeleton Fock matrices.
                let slot = ensure_slot(
                    x,
                    &mut coord_to_slot,
                    &mut act_coords,
                    &mut c_wra,
                    &mut c_wrb,
                    &mut c_wga,
                    &mut c_wgb,
                    &mut c_wta,
                    &mut c_wtb,
                );
                let sg = slot * b + g;
                c_wra[sg] = w_x * v_ra + w_g * hx[0];
                c_wrb[sg] = w_x * v_rb + w_g * hx[1];
                let s_gaa = w_x * v_gaa + w_g * hx[2];
                let s_gab = w_x * v_gab + w_g * hx[3];
                let s_gbb = w_x * v_gbb + w_g * hx[4];
                for k in 0..3 {
                    c_wga[k][sg] = 2.0 * s_gaa * gva[k]
                        + s_gab * gvb[k]
                        + w_g * (2.0 * v_gaa * ga1[k] + v_gab * gb1[k]);
                    c_wgb[k][sg] = 2.0 * s_gbb * gvb[k]
                        + s_gab * gva[k]
                        + w_g * (2.0 * v_gbb * gb1[k] + v_gab * ga1[k]);
                }
                if is_mgga {
                    c_wta[sg] = 0.5 * (w_x * v_ta + w_g * hx[5]);
                    c_wtb[sg] = 0.5 * (w_x * v_tb + w_g * hx[6]);
                }

                // v . xi1[pi]
                let mut vx = 0.0;
                for r in 0..7 {
                    vx += xc.g[r] * x1[r];
                }

                for pj in pi..n_pt {
                    let y = pt_coords[pj];
                    let w_y = w1[pj];
                    let y1 = xi1[pj];
                    let ga2 = g1a[pj];
                    let gb2 = g1b[pj];

                    let mut vy = 0.0;
                    let mut xhy = 0.0;
                    for r in 0..7 {
                        vy += xc.g[r] * y1[r];
                        xhy += hx[r] * y1[r];
                    }
                    let d_aa = ga1[0] * ga2[0] + ga1[1] * ga2[1] + ga1[2] * ga2[2];
                    let d_bb = gb1[0] * gb2[0] + gb1[1] * gb2[1] + gb1[2] * gb2[2];
                    let d_ab = (ga1[0] * gb2[0] + ga1[1] * gb2[1] + ga1[2] * gb2[2])
                        + (gb1[0] * ga2[0] + gb1[1] * ga2[1] + gb1[2] * ga2[2]);
                    let val = w_x * vy
                        + w_y * vx
                        + w_g * (xhy + 2.0 * v_gaa * d_aa + 2.0 * v_gbb * d_bb + v_gab * d_ab);
                    local_h[x * dim + y] += val;
                    if pi != pj {
                        local_h[y * dim + x] += val;
                    }
                }
            }
        }

        let n_act = act_coords.len();
        if n_act == 0 {
            return;
        }
        va_local.resize(n_act * mm, 0.0);
        vb_local.resize(n_act * mm, 0.0);

        // Contract Part A into va_local and vb_local.
        for slot in 0..n_act {
            let base = slot * b;
            let dst_a = &mut va_local[slot * mm..(slot + 1) * mm];
            let dst_b = &mut vb_local[slot * mm..(slot + 1) * mm];
            for r in 0..m {
                let roff = r * b;
                for c in 0..=r {
                    let coff = c * b;
                    let mut acc_a = 0.0;
                    let mut acc_b = 0.0;
                    for g in 0..b {
                        let sg = base + g;
                        let p_rc = phi[roff + g] * phi[coff + g];
                        acc_a += c_wra[sg] * p_rc;
                        acc_b += c_wrb[sg] * p_rc;
                        for k in 0..3 {
                            let gp = dphi[k][roff + g] * phi[coff + g]
                                + phi[roff + g] * dphi[k][coff + g];
                            acc_a += c_wga[k][sg] * gp;
                            acc_b += c_wgb[k][sg] * gp;
                            if is_mgga {
                                let tt = dphi[k][roff + g] * dphi[k][coff + g];
                                acc_a += c_wta[sg] * tt;
                                acc_b += c_wtb[sg] * tt;
                            }
                        }
                    }
                    dst_a[r * m + c] += acc_a;
                    dst_b[r * m + c] += acc_b;
                    if r != c {
                        dst_a[c * m + r] += acc_a;
                        dst_b[c * m + r] += acc_b;
                    }
                }
            }
        }

        // Contract Part B (one basis function differentiated) with translational invariance on host.
        if !nonhost_ao_atoms.is_empty() {
            let host_slots = [
                coord_to_slot[host * 3],
                coord_to_slot[host * 3 + 1],
                coord_to_slot[host * 3 + 2],
            ];
            for r in 0..m {
                let a = ao_atoms[r];
                if a == host {
                    continue;
                }
                let roff = r * b;
                for q in 0..3 {
                    let slot = coord_to_slot[a * 3 + q];
                    let hslot = host_slots[q];
                    for c in 0..m {
                        let coff = c * b;
                        let mut acc_a = 0.0;
                        let mut acc_b = 0.0;
                        for g in 0..b {
                            let dq_r = dphi[q][roff + g];
                            let p_c = phi[coff + g];
                            let p_rc = dq_r * p_c;
                            acc_a -= w_ra[g] * p_rc;
                            acc_b -= w_rb[g] * p_rc;
                            for k in 0..3 {
                                let d2_r = h2[d2_idx(q, k)][roff + g];
                                let dk_c = dphi[k][coff + g];
                                let gp = d2_r * p_c + dq_r * dk_c;
                                acc_a -= w_ga[k][g] * gp;
                                acc_b -= w_gb[k][g] * gp;
                                if is_mgga {
                                    let tt = d2_r * dk_c;
                                    acc_a -= w_ta[g] * tt;
                                    acc_b -= w_tb[g] * tt;
                                }
                            }
                        }
                        if slot != usize::MAX {
                            va_local[slot * mm + r * m + c] += acc_a;
                            va_local[slot * mm + c * m + r] += acc_a;
                            vb_local[slot * mm + r * m + c] += acc_b;
                            vb_local[slot * mm + c * m + r] += acc_b;
                        }
                        if hslot != usize::MAX {
                            va_local[hslot * mm + r * m + c] -= acc_a;
                            va_local[hslot * mm + c * m + r] -= acc_a;
                            vb_local[hslot * mm + r * m + c] -= acc_b;
                            vb_local[hslot * mm + c * m + r] -= acc_b;
                        }
                    }
                }
            }
        }

        // Explicit AO 2nd-derivative Hessian terms (same-atom & cross-atom) with translational invariance.
        let mut h_nonhost = vec![0.0f64; dim * dim];
        // Same-atom: 2 * P_{rc} * (d^2 phi_r / dR_q dR_p) tested against phi_c, etc.
        for r in 0..m {
            let a = ao_atoms[r];
            if a == host {
                continue;
            }
            let roff = r * b;
            for q in 0..3 {
                let x = a * 3 + q;
                for p in q..3 {
                    let y = a * 3 + p;
                    let d2_qp = &h2[d2_idx(q, p)];
                    let mut val = 0.0;
                    for g in 0..b {
                        let pa_g = p_phi_a[roff + g];
                        let pb_g = p_phi_b[roff + g];
                        let v2 = d2_qp[roff + g];
                        val += 2.0 * (w_ra[g] * pa_g + w_rb[g] * pb_g) * v2;
                        for k in 0..3 {
                            let d3_qpk = d3_bufs[d3_idx(q, p, k)][roff + g];
                            val += 2.0 * (w_ga[k][g] * pa_g + w_gb[k][g] * pb_g) * d3_qpk;
                            val += 2.0
                                * (w_ga[k][g] * p_dphi_a[k][roff + g]
                                    + w_gb[k][g] * p_dphi_b[k][roff + g])
                                * v2;
                            if is_mgga {
                                val += 2.0
                                    * (w_ta[g] * p_dphi_a[k][roff + g]
                                        + w_tb[g] * p_dphi_b[k][roff + g])
                                    * d3_qpk;
                            }
                        }
                    }
                    h_nonhost[x * dim + y] += val;
                    if q != p {
                        h_nonhost[y * dim + x] += val;
                    }
                }
            }
        }

        // Cross-atom: 2 * P_{rc} * (d_q phi_r) * (d_p phi_c) etc.
        for r in 0..m {
            let a = ao_atoms[r];
            if a == host {
                continue;
            }
            let roff = r * b;
            for c in 0..m {
                let ab = ao_atoms[c];
                if ab == host {
                    continue;
                }
                let two_pa = 2.0 * pa_sub[r * m + c];
                let two_pb = 2.0 * pb_sub[r * m + c];
                if two_pa == 0.0 && two_pb == 0.0 {
                    continue;
                }
                let coff = c * b;
                for q in 0..3 {
                    let x = a * 3 + q;
                    for p in 0..3 {
                        let y = ab * 3 + p;
                        let mut acc_a = 0.0;
                        let mut acc_b = 0.0;
                        for g in 0..b {
                            let dq_r = dphi[q][roff + g];
                            let dp_c = dphi[p][coff + g];
                            let pp = dq_r * dp_c;
                            acc_a += w_ra[g] * pp;
                            acc_b += w_rb[g] * pp;
                            for k in 0..3 {
                                let d2_rqk = h2[d2_idx(q, k)][roff + g];
                                let d2_cpk = h2[d2_idx(p, k)][coff + g];
                                let gp = d2_rqk * dp_c + dq_r * d2_cpk;
                                acc_a += w_ga[k][g] * gp;
                                acc_b += w_gb[k][g] * gp;
                                if is_mgga {
                                    let tt = d2_rqk * d2_cpk;
                                    acc_a += w_ta[g] * tt;
                                    acc_b += w_tb[g] * tt;
                                }
                            }
                        }
                        h_nonhost[x * dim + y] += two_pa * acc_a + two_pb * acc_b;
                    }
                }
            }
        }

        // Reconstruct host row/column via translational invariance.
        for a in 0..n_atoms {
            if a == host {
                continue;
            }
            for q in 0..3 {
                let x = a * 3 + q;
                let hx = host * 3 + q;
                for ab in 0..n_atoms {
                    if ab == host {
                        continue;
                    }
                    for p in 0..3 {
                        let y = ab * 3 + p;
                        let hy = host * 3 + p;
                        let val = h_nonhost[x * dim + y];
                        local_h[x * dim + y] += val;
                        local_h[hx * dim + y] -= val;
                        local_h[x * dim + hy] -= val;
                        local_h[hx * dim + hy] += val;
                    }
                }
            }
        }

        flush_batch(&mut va_local, &mut vb_local, &ao_indices, &act_coords, &mut local_h);
    };

    if let Some((_, radial_min)) = grid.streaming {
        if grid.points.is_empty() {
            let tasks = grid.streaming_tasks();
            tasks.into_par_iter().for_each(|(atom_idx, rad_start, rad_end)| {
                let mut pts = Vec::with_capacity(1024);
                MolecularGrid::generate_task_points(
                    mol,
                    grid.level,
                    radial_min,
                    atom_idx,
                    rad_start,
                    rad_end,
                    &mut pts,
                );
                let filt: Vec<GridPoint> = pts
                    .into_iter()
                    .filter(|gp| gp.raw_weight.abs() >= 1e-24)
                    .collect();
                for sub in filt.chunks(BATCH_SIZE) {
                    run_host_batch(atom_idx, sub);
                }
            });
        } else {
            let mut by_host: Vec<Vec<usize>> = vec![Vec::new(); n_atoms];
            for (idx, gp) in grid.points.iter().enumerate() {
                if gp.raw_weight.abs() >= 1e-24 && gp.host_atom < n_atoms {
                    by_host[gp.host_atom].push(idx);
                }
            }
            let batches: Vec<(usize, Vec<GridPoint>)> = by_host
                .into_iter()
                .enumerate()
                .flat_map(|(host, idxs)| {
                    idxs.chunks(BATCH_SIZE)
                        .map(|ch| {
                            let pts: Vec<GridPoint> =
                                ch.iter().map(|&i| grid.points[i]).collect();
                            (host, pts)
                        })
                        .collect::<Vec<_>>()
                })
                .collect();
            batches.into_par_iter().for_each(|(host, pts)| {
                run_host_batch(host, &pts);
            });
        }
    } else {
        let mut by_host: Vec<Vec<usize>> = vec![Vec::new(); n_atoms];
        for (idx, gp) in grid.points.iter().enumerate() {
            if gp.raw_weight.abs() >= 1e-24 && gp.host_atom < n_atoms {
                by_host[gp.host_atom].push(idx);
            }
        }
        let batches: Vec<(usize, Vec<GridPoint>)> = by_host
            .into_iter()
            .enumerate()
            .flat_map(|(host, idxs)| {
                idxs.chunks(BATCH_SIZE)
                    .map(|ch| {
                        let pts: Vec<GridPoint> = ch.iter().map(|&i| grid.points[i]).collect();
                        (host, pts)
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        batches.into_par_iter().for_each(|(host, pts)| {
            run_host_batch(host, &pts);
        });
    }

    let mut va_out: Vec<Matrix2D> = va_locks
        .into_iter()
        .map(|lk| {
            let mut m = lk.into_inner().expect("va inner");
            for r in 0..n {
                for c in (r + 1)..n {
                    let s = 0.5 * (m.get(r, c) + m.get(c, r));
                    m.set(r, c, s);
                    m.set(c, r, s);
                }
            }
            m
        })
        .collect();
    let mut vb_out: Vec<Matrix2D> = vb_locks
        .into_iter()
        .map(|lk| {
            let mut m = lk.into_inner().expect("vb inner");
            for r in 0..n {
                for c in (r + 1)..n {
                    let s = 0.5 * (m.get(r, c) + m.get(c, r));
                    m.set(r, c, s);
                    m.set(c, r, s);
                }
            }
            m
        })
        .collect();
    let mut hess = h_lock.into_inner().expect("h inner");
    for x in 0..dim {
        for y in (x + 1)..dim {
            let s = 0.5 * (hess.get(x, y) + hess.get(y, x));
            hess.set(x, y, s);
            hess.set(y, x, s);
        }
    }
    let _ = (&mut va_out, &mut vb_out);
    (va_out, vb_out, hess)
}
