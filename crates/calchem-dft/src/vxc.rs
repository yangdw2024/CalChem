//! Parallel Kohn-Sham Exchange-Correlation Matrix Assembly ($E_{\text{xc}}, V^{\text{xc}}$)
//! and Exact Analytical XC Nuclear Gradients $\left.\frac{\partial E_{\text{xc}}}{\partial \mathbf{R}_A}\right|_{P^\alpha, P^\beta}$.
//!
//! Includes all three exact Pople-Johnson-Gill (1992/1993) DFT nuclear gradient contributions:
//! 1. Orbital center derivative via AO gradients $\nabla\phi_\mu$ and Hessians $\nabla\nabla\phi_\mu$.
//! 2. Host-atom quadrature point co-moving translation invariance ($\mathbf{r}_g = \mathbf{R}_{H(g)} + \mathbf{u}_g$).
//! 3. Analytical Becke fuzzy-Voronoi quadrature weight derivatives $\frac{d w_g}{d \mathbf{R}_A}$.

use calchem_basis::BasisSet;
use calchem_model::Molecule;
use calchem_tensor::Matrix2D;
use rayon::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use crate::ao_grid::{
    eval_aos_grad, eval_aos_grad_filtered, eval_shells_grad_batch_into,
    eval_shells_hess_batch_into, AoGradVal, PrecomputedAoShell,
};
use crate::grid::{becke_weight_nuclear_gradient, GridPoint, MolecularGrid};
use crate::mgga::{eval_mgga_rks_derivs1, eval_mgga_spin_derivs1};
use crate::xc::{eval_xc_spin, XcFunctional};

const GRID_CHUNK_SIZE: usize = 256;
const DENSITY_SCREEN: f64 = 1e-18;

fn bounded_worker_count(n: usize, channels: usize) -> usize {
    let bytes = n
        .saturating_mul(n)
        .saturating_mul(8)
        .saturating_mul(channels)
        .max(1);
    let max_mem = std::env::var("CALCHEM_MAX_MEMORY_BYTES")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&m| m > 0);
    let direct_cap = std::env::var("CALCHEM_MAX_DIRECT_BYTES")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(4 * 1024 * 1024 * 1024);
    let budget = match max_mem {
        Some(m) => direct_cap.min(m / 2),
        None => direct_cap,
    };
    rayon::current_num_threads().min((budget / bytes).max(1))
}

fn bounded_grid_chunk_size(points: usize, n: usize, channels: usize) -> usize {
    let workers = bounded_worker_count(n, channels);
    points.div_ceil(workers).max(GRID_CHUNK_SIZE)
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub struct RksWorkspace<'a> {
    pub active: Vec<AoGradVal>,
    pub local_indices: Vec<usize>,
    pub vals: Vec<f64>,
    pub phi_p: Vec<f64>,
    pub z_vec: Vec<f64>,
    pub sx_vec: Vec<f64>,
    pub sy_vec: Vec<f64>,
    pub sz_vec: Vec<f64>,
    pub candidate_shells: Vec<&'a PrecomputedAoShell>,
    pub ao_indices: Vec<usize>,
    pub ao_to_local: Vec<usize>,
    pub p_sub: Vec<f64>,
    pub v_sub: Vec<f64>,
}

impl<'a> RksWorkspace<'a> {
    pub fn new(n: usize, n_shells: usize) -> Self {
        let init_m = n.min(256);
        Self {
            active: Vec::with_capacity(n),
            local_indices: Vec::with_capacity(n),
            vals: Vec::with_capacity(n),
            phi_p: Vec::with_capacity(n),
            z_vec: Vec::with_capacity(n),
            sx_vec: Vec::with_capacity(n),
            sy_vec: Vec::with_capacity(n),
            sz_vec: Vec::with_capacity(n),
            candidate_shells: Vec::with_capacity(n_shells),
            ao_indices: Vec::with_capacity(n),
            ao_to_local: vec![usize::MAX; n],
            p_sub: vec![0.0f64; init_m * init_m],
            v_sub: vec![0.0f64; init_m * init_m],
        }
    }

    #[inline]
    pub fn ensure_capacity(&mut self, m: usize) {
        let needed = m * m;
        if self.p_sub.len() < needed {
            self.p_sub.resize(needed, 0.0);
            self.v_sub.resize(needed, 0.0);
        }
    }
}

const BATCH_SIZE: usize = 128;

#[allow(clippy::too_many_arguments)]
fn accumulate_rks_points_with<'a, F>(
    chunk: &[GridPoint],
    n: usize,
    shells: &'a [PrecomputedAoShell],
    p_slice: &[f64],
    compute_tau: bool,
    mut eval_fn: F,
    e_loc: &mut f64,
    e_comp: &mut f64,
    v_loc: &mut [f64],
    ws: &mut RksWorkspace<'a>,
) where
    F: FnMut(f64, f64, f64) -> crate::xc::XcPointOut,
{
    for sub_chunk in chunk.chunks(BATCH_SIZE) {
        let mut min_c = [f64::INFINITY; 3];
        let mut max_c = [-f64::INFINITY; 3];
        let mut has_points = false;

        for gp in sub_chunk {
            if gp.weight.abs() < 1e-24 {
                continue;
            }
            has_points = true;
            for q in 0..3 {
                if gp.coords[q] < min_c[q] { min_c[q] = gp.coords[q]; }
                if gp.coords[q] > max_c[q] { max_c[q] = gp.coords[q]; }
            }
        }

        if !has_points {
            continue;
        }

        let center = [
            0.5 * (min_c[0] + max_c[0]),
            0.5 * (min_c[1] + max_c[1]),
            0.5 * (min_c[2] + max_c[2]),
        ];
        let r_box = {
            let dx = max_c[0] - center[0];
            let dy = max_c[1] - center[1];
            let dz = max_c[2] - center[2];
            (dx * dx + dy * dy + dz * dz).sqrt()
        };

        ws.candidate_shells.clear();
        ws.ao_indices.clear();

        for sh in shells {
            let dx = sh.center[0] - center[0];
            let dy = sh.center[1] - center[1];
            let dz = sh.center[2] - center[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            let thresh = r_box + sh.r_cutoff;
            if d2 <= thresh * thresh {
                ws.candidate_shells.push(sh);
                for c in 0..sh.n_functions() {
                    ws.ao_indices.push(sh.ao_offset + c);
                }
            }
        }

        let m = ws.ao_indices.len();
        if m == 0 {
            continue;
        }

        ws.ensure_capacity(m);

        for (local_i, &mu) in ws.ao_indices.iter().enumerate() {
            ws.ao_to_local[mu] = local_i;
        }

        for i in 0..m {
            let mu = ws.ao_indices[i];
            let row_p = &p_slice[mu * n..(mu + 1) * n];
            let sub_p_row = &mut ws.p_sub[i * m..(i + 1) * m];
            for j in 0..m {
                let nu = ws.ao_indices[j];
                sub_p_row[j] = row_p[nu];
            }
        }

        ws.v_sub[..m * m].fill(0.0);

        for gp in sub_chunk {
            let w = gp.weight;
            if w.abs() < 1e-24 {
                continue;
            }
            eval_aos_grad_filtered(&ws.candidate_shells, gp.coords, &mut ws.active);
            if ws.active.is_empty() {
                continue;
            }

            ws.local_indices.clear();
            ws.vals.clear();
            for a in ws.active.iter() {
                ws.local_indices.push(ws.ao_to_local[a.mu]);
                ws.vals.push(a.val);
            }

            ws.phi_p.clear();
            let mut rho_t = 0.0;
            let mut grad_rho_t = [0.0f64; 3];
            let mut tau_t = 0.0;

            if compute_tau {
                ws.sx_vec.clear();
                ws.sy_vec.clear();
                ws.sz_vec.clear();
                for (k_i, a_i) in ws.active.iter().enumerate() {
                    let li = ws.local_indices[k_i];
                    let sub_p_row = &ws.p_sub[li * m..(li + 1) * m];
                    let mut s = 0.0;
                    let mut sx = 0.0;
                    let mut sy = 0.0;
                    let mut sz = 0.0;
                    for (&lj, a_j) in ws.local_indices.iter().zip(ws.active.iter()) {
                        let p = sub_p_row[lj];
                        s += p * a_j.val;
                        sx += p * a_j.grad[0];
                        sy += p * a_j.grad[1];
                        sz += p * a_j.grad[2];
                    }
                    ws.phi_p.push(s);
                    ws.sx_vec.push(sx);
                    ws.sy_vec.push(sy);
                    ws.sz_vec.push(sz);
                    rho_t += a_i.val * s;
                    grad_rho_t[0] += 2.0 * a_i.grad[0] * s;
                    grad_rho_t[1] += 2.0 * a_i.grad[1] * s;
                    grad_rho_t[2] += 2.0 * a_i.grad[2] * s;
                    tau_t += 0.5 * (a_i.grad[0] * sx + a_i.grad[1] * sy + a_i.grad[2] * sz);
                }
            } else {
                for (k_i, a_i) in ws.active.iter().enumerate() {
                    let li = ws.local_indices[k_i];
                    let sub_p_row = &ws.p_sub[li * m..(li + 1) * m];
                    let mut s = 0.0;
                    for (&lj, &v) in ws.local_indices.iter().zip(ws.vals.iter()) {
                        s += sub_p_row[lj] * v;
                    }
                    ws.phi_p.push(s);
                    rho_t += a_i.val * s;
                    grad_rho_t[0] += 2.0 * a_i.grad[0] * s;
                    grad_rho_t[1] += 2.0 * a_i.grad[1] * s;
                    grad_rho_t[2] += 2.0 * a_i.grad[2] * s;
                }
            }

            if rho_t < DENSITY_SCREEN {
                continue;
            }

            let rho_s = 0.5 * rho_t;
            let g_ss = 0.25 * dot3(grad_rho_t, grad_rho_t);
            let tau_s = 0.5 * tau_t.max(0.0);
            let out = eval_fn(rho_s, g_ss, tau_s);

            let term = w * out.f_xc - *e_comp;
            let next = *e_loc + term;
            *e_comp = (next - *e_loc) - term;
            *e_loc = next;

            // Closed-shell spin symmetry: U_alpha = (v_gamma_aa + 0.5 * v_gamma_ab) * grad_rho_t
            let u_scale = out.v_gamma_aa + 0.5 * out.v_gamma_ab;
            let u_vec = [
                u_scale * grad_rho_t[0],
                u_scale * grad_rho_t[1],
                u_scale * grad_rho_t[2],
            ];

            ws.z_vec.clear();
            let half_wv = 0.5 * w * out.v_rho_a;
            for a_i in ws.active.iter() {
                let z_i = half_wv * a_i.val + w * dot3(u_vec, a_i.grad);
                ws.z_vec.push(z_i);
            }

            let pt_m = ws.active.len();
            if compute_tau && out.v_tau_a.abs() > 0.0 {
                let half_w_vtau = 0.5 * w * out.v_tau_a;
                for i in 0..pt_m {
                    let li = ws.local_indices[i];
                    let phi_i = ws.vals[i];
                    let z_i = ws.z_vec[i];
                    let grad_i = ws.active[i].grad;
                    let sub_v_row = &mut ws.v_sub[li * m..(li + 1) * m];
                    for j in 0..=i {
                        let lj = ws.local_indices[j];
                        sub_v_row[lj] += z_i * ws.vals[j]
                            + phi_i * ws.z_vec[j]
                            + half_w_vtau * dot3(grad_i, ws.active[j].grad);
                    }
                }
            } else {
                for i in 0..pt_m {
                    let li = ws.local_indices[i];
                    let phi_i = ws.vals[i];
                    let z_i = ws.z_vec[i];
                    let sub_v_row = &mut ws.v_sub[li * m..(li + 1) * m];
                    for j in 0..=i {
                        let lj = ws.local_indices[j];
                        sub_v_row[lj] += z_i * ws.vals[j] + phi_i * ws.z_vec[j];
                    }
                }
            }
        }

        // Scatter V_sub into thread-local v_loc (lower triangle)
        for i in 0..m {
            let mu = ws.ao_indices[i];
            let row_out = &mut v_loc[mu * n..(mu + 1) * n];
            let sub_v_row = &ws.v_sub[i * m..(i + 1) * m];
            for j in 0..=i {
                let nu = ws.ao_indices[j];
                row_out[nu] += sub_v_row[j];
            }
        }

        // Reset ao_to_local for next batch
        for &mu in &ws.ao_indices {
            ws.ao_to_local[mu] = usize::MAX;
        }
    }
}

/// Evaluates closed-shell Kohn-Sham $(E_{\text{xc}}, V^{\text{xc}})$ from spin-summed total density
/// $P^t = 2 P^\alpha$ (`n_ao x n_ao`). Supports both prebuilt and zero-residency streaming grids.
pub fn evaluate_vxc_rks(
    basis: &BasisSet,
    grid: &MolecularGrid,
    func: XcFunctional,
    density_total: &Matrix2D,
) -> (f64, Matrix2D) {
    let n = basis.n_ao;
    if n == 0 || (grid.points.is_empty() && grid.streaming.is_none()) {
        return (0.0, Matrix2D::zeros(n, n));
    }

    let shells = PrecomputedAoShell::from_basis(basis);
    let p_slice = &density_total.data;

    let (e_xc, v_upper) = if let Some((ref mol, radial_min)) =
        grid.streaming.as_ref().filter(|_| grid.points.is_empty())
    {
        let tasks = grid.streaming_tasks();
        if tasks.is_empty() {
            return (0.0, Matrix2D::zeros(n, n));
        }
        let workers = bounded_worker_count(n, 1);
        let task_chunk_len = tasks.len().div_ceil(workers).max(1);
        tasks
            .par_chunks(task_chunk_len)
            .map(|task_slice| {
                let mut e_loc = 0.0f64;
                let mut e_comp = 0.0f64;
                let mut v_loc = vec![0.0f64; n * n];
                let mut ws = RksWorkspace::new(n, shells.len());
                let mut batch_pts: Vec<GridPoint> = Vec::with_capacity(2048);

                for &(atom_idx, rad_start, rad_end) in task_slice {
                    batch_pts.clear();
                    MolecularGrid::generate_task_points(
                        mol,
                        grid.level,
                        *radial_min,
                        atom_idx,
                        rad_start,
                        rad_end,
                        &mut batch_pts,
                    );
                    let is_mgga = func.is_meta_gga();
                    accumulate_rks_points_with(
                        &batch_pts,
                        n,
                        &shells,
                        p_slice,
                        is_mgga,
                        |rs, gss, ts| {
                            if is_mgga {
                                eval_mgga_rks_derivs1(func, rs, gss, ts)
                            } else {
                                eval_xc_spin(func, rs, rs, gss, gss, gss)
                            }
                        },
                        &mut e_loc,
                        &mut e_comp,
                        &mut v_loc,
                        &mut ws,
                    );
                }
                (e_loc, v_loc)
            })
            .collect::<Vec<_>>()
            .into_iter()
            .reduce(|(ea, mut va), (eb, vb)| {
                for (dst, src) in va.iter_mut().zip(vb.iter()) {
                    *dst += *src;
                }
                (ea + eb, va)
            })
            .expect("nonempty streaming tasks")
    } else {
        grid.points
            .par_chunks(bounded_grid_chunk_size(grid.points.len(), n, 1))
            .map(|chunk| {
                let mut e_loc = 0.0f64;
                let mut e_comp = 0.0f64;
                let mut v_loc = vec![0.0f64; n * n];
                let mut ws = RksWorkspace::new(n, shells.len());

                let is_mgga = func.is_meta_gga();
                accumulate_rks_points_with(
                    chunk,
                    n,
                    &shells,
                    p_slice,
                    is_mgga,
                    |rs, gss, ts| {
                        if is_mgga {
                            eval_mgga_rks_derivs1(func, rs, gss, ts)
                        } else {
                            eval_xc_spin(func, rs, rs, gss, gss, gss)
                        }
                    },
                    &mut e_loc,
                    &mut e_comp,
                    &mut v_loc,
                    &mut ws,
                );
                (e_loc, v_loc)
            })
            .collect::<Vec<_>>()
            .into_iter()
            .reduce(|(ea, mut va), (eb, vb)| {
                for (dst, src) in va.iter_mut().zip(vb.iter()) {
                    *dst += *src;
                }
                (ea + eb, va)
            })
            .expect("nonempty grid")
    };

    let mut v_mat = Matrix2D {rows:n,cols:n,data:v_upper};
    for i in 0..n {
        for j in 0..i { v_mat.data[j*n+i] = v_mat.data[i*n+j]; }
    }
    (e_xc, v_mat)
}

struct CachedAoBatch {
    ao_indices: Vec<usize>,
    weights: Vec<f64>,
    /// Row-major `(m, b)` where `m = ao_indices.len()`, `b = weights.len()`.
    phi: Vec<f64>,
    dphi_x: Vec<f64>,
    dphi_y: Vec<f64>,
    dphi_z: Vec<f64>,
}

struct StreamingAoBatch {
    cand_shell_indices: Vec<usize>,
    ao_indices: Vec<usize>,
    coords: Vec<[f64; 3]>,
    weights: Vec<f64>,
}

struct StreamAoBufs {
    phi: Vec<f64>,
    dphi_x: Vec<f64>,
    dphi_y: Vec<f64>,
    dphi_z: Vec<f64>,
}

struct RksVxcBatchScratch {
    p_sub: Vec<f64>,
    t_buf: Vec<f64>,
    tx_buf: Vec<f64>,
    ty_buf: Vec<f64>,
    tz_buf: Vec<f64>,
    z_buf: Vec<f64>,
    zx_buf: Vec<f64>,
    zy_buf: Vec<f64>,
    zz_buf: Vec<f64>,
    v_sub: Vec<f64>,
    v_tau_sub: Vec<f64>,
    v_tmp_sub: Vec<f64>,
    rho: [f64; BATCH_SIZE],
    gx: [f64; BATCH_SIZE],
    gy: [f64; BATCH_SIZE],
    gz: [f64; BATCH_SIZE],
    tau: [f64; BATCH_SIZE],
    w_vrho: [f64; BATCH_SIZE],
    wu_x: [f64; BATCH_SIZE],
    wu_y: [f64; BATCH_SIZE],
    wu_z: [f64; BATCH_SIZE],
    w_vtau: [f64; BATCH_SIZE],
}

impl RksVxcBatchScratch {
    fn new() -> Self {
        Self {
            p_sub: Vec::new(),
            t_buf: Vec::new(),
            tx_buf: Vec::new(),
            ty_buf: Vec::new(),
            tz_buf: Vec::new(),
            z_buf: Vec::new(),
            zx_buf: Vec::new(),
            zy_buf: Vec::new(),
            zz_buf: Vec::new(),
            v_sub: Vec::new(),
            v_tau_sub: Vec::new(),
            v_tmp_sub: Vec::new(),
            rho: [0.0; BATCH_SIZE],
            gx: [0.0; BATCH_SIZE],
            gy: [0.0; BATCH_SIZE],
            gz: [0.0; BATCH_SIZE],
            tau: [0.0; BATCH_SIZE],
            w_vrho: [0.0; BATCH_SIZE],
            wu_x: [0.0; BATCH_SIZE],
            wu_y: [0.0; BATCH_SIZE],
            wu_z: [0.0; BATCH_SIZE],
            w_vtau: [0.0; BATCH_SIZE],
        }
    }
}

#[inline(always)]
fn vxc_rho_grad_rows_core(
    m: usize,
    b: usize,
    t_buf: &[f64],
    phi: &[f64],
    dphi_x: &[f64],
    dphi_y: &[f64],
    dphi_z: &[f64],
    rho: &mut [f64],
    gx: &mut [f64],
    gy: &mut [f64],
    gz: &mut [f64],
) {
    rho[..b].fill(0.0);
    gx[..b].fill(0.0);
    gy[..b].fill(0.0);
    gz[..b].fill(0.0);
    for i in 0..m {
        let off = i * b;
        let t_row = &t_buf[off..off + b];
        let p_row = &phi[off..off + b];
        let dx_row = &dphi_x[off..off + b];
        let dy_row = &dphi_y[off..off + b];
        let dz_row = &dphi_z[off..off + b];
        for g in 0..b {
            let tg = t_row[g];
            rho[g] += p_row[g] * tg;
            gx[g] += dx_row[g] * tg;
            gy[g] += dy_row[g] * tg;
            gz[g] += dz_row[g] * tg;
        }
    }
}

#[inline(always)]
fn vxc_assemble_z_rows_core(
    m: usize,
    b: usize,
    w_vrho: &[f64],
    wu_x: &[f64],
    wu_y: &[f64],
    wu_z: &[f64],
    phi: &[f64],
    dphi_x: &[f64],
    dphi_y: &[f64],
    dphi_z: &[f64],
    z_buf: &mut [f64],
) {
    for i in 0..m {
        let off = i * b;
        let z_row = &mut z_buf[off..off + b];
        let p_row = &phi[off..off + b];
        let dx_row = &dphi_x[off..off + b];
        let dy_row = &dphi_y[off..off + b];
        let dz_row = &dphi_z[off..off + b];
        for g in 0..b {
            z_row[g] = w_vrho[g] * p_row[g]
                + wu_x[g] * dx_row[g]
                + wu_y[g] * dy_row[g]
                + wu_z[g] * dz_row[g];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn vxc_rho_grad_rows_avx512(
    m: usize,
    b: usize,
    t_buf: &[f64],
    phi: &[f64],
    dphi_x: &[f64],
    dphi_y: &[f64],
    dphi_z: &[f64],
    rho: &mut [f64],
    gx: &mut [f64],
    gy: &mut [f64],
    gz: &mut [f64],
) {
    vxc_rho_grad_rows_core(m, b, t_buf, phi, dphi_x, dphi_y, dphi_z, rho, gx, gy, gz);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn vxc_rho_grad_rows_avx2(
    m: usize,
    b: usize,
    t_buf: &[f64],
    phi: &[f64],
    dphi_x: &[f64],
    dphi_y: &[f64],
    dphi_z: &[f64],
    rho: &mut [f64],
    gx: &mut [f64],
    gy: &mut [f64],
    gz: &mut [f64],
) {
    vxc_rho_grad_rows_core(m, b, t_buf, phi, dphi_x, dphi_y, dphi_z, rho, gx, gy, gz);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn vxc_assemble_z_rows_avx512(
    m: usize,
    b: usize,
    w_vrho: &[f64],
    wu_x: &[f64],
    wu_y: &[f64],
    wu_z: &[f64],
    phi: &[f64],
    dphi_x: &[f64],
    dphi_y: &[f64],
    dphi_z: &[f64],
    z_buf: &mut [f64],
) {
    vxc_assemble_z_rows_core(m, b, w_vrho, wu_x, wu_y, wu_z, phi, dphi_x, dphi_y, dphi_z, z_buf);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn vxc_assemble_z_rows_avx2(
    m: usize,
    b: usize,
    w_vrho: &[f64],
    wu_x: &[f64],
    wu_y: &[f64],
    wu_z: &[f64],
    phi: &[f64],
    dphi_x: &[f64],
    dphi_y: &[f64],
    dphi_z: &[f64],
    z_buf: &mut [f64],
) {
    vxc_assemble_z_rows_core(m, b, w_vrho, wu_x, wu_y, wu_z, phi, dphi_x, dphi_y, dphi_z, z_buf);
}

#[allow(clippy::too_many_arguments)]
fn eval_vxc_batch_blas3(
    n: usize,
    func: XcFunctional,
    p_slice: &[f64],
    ao_indices: &[usize],
    weights: &[f64],
    phi: &[f64],
    dphi_x: &[f64],
    dphi_y: &[f64],
    dphi_z: &[f64],
    use_avx512: bool,
    use_avx2: bool,
    ws: &mut RksVxcBatchScratch,
    e_loc: &mut f64,
    e_comp: &mut f64,
    v_loc: &mut [f64],
) {
    let m = ao_indices.len();
    let b = weights.len();
    if m == 0 || b == 0 {
        return;
    }
    let is_mgga = func.is_meta_gga();
    let mm = m * m;
    let mb = m * b;
    if ws.p_sub.len() < mm {
        ws.p_sub.resize(mm, 0.0);
        ws.v_sub.resize(mm, 0.0);
    }
    if ws.t_buf.len() < mb {
        ws.t_buf.resize(mb, 0.0);
        ws.z_buf.resize(mb, 0.0);
    }
    if is_mgga {
        if ws.tx_buf.len() < mb {
            ws.tx_buf.resize(mb, 0.0);
            ws.ty_buf.resize(mb, 0.0);
            ws.tz_buf.resize(mb, 0.0);
            ws.zx_buf.resize(mb, 0.0);
            ws.zy_buf.resize(mb, 0.0);
            ws.zz_buf.resize(mb, 0.0);
        }
        if ws.v_tau_sub.len() < mm {
            ws.v_tau_sub.resize(mm, 0.0);
            ws.v_tmp_sub.resize(mm, 0.0);
        }
    }

    for i in 0..m {
        let mu = ao_indices[i];
        let row_p = &p_slice[mu * n..(mu + 1) * n];
        let dst = &mut ws.p_sub[i * m..(i + 1) * m];
        for j in 0..m {
            dst[j] = row_p[ao_indices[j]];
        }
    }

    calchem_tensor::gemm_nn_into(m, b, m, &ws.p_sub[..mm], &phi[..mb], &mut ws.t_buf[..mb]);
    if is_mgga {
        calchem_tensor::gemm_nn_into(m, b, m, &ws.p_sub[..mm], &dphi_x[..mb], &mut ws.tx_buf[..mb]);
        calchem_tensor::gemm_nn_into(m, b, m, &ws.p_sub[..mm], &dphi_y[..mb], &mut ws.ty_buf[..mb]);
        calchem_tensor::gemm_nn_into(m, b, m, &ws.p_sub[..mm], &dphi_z[..mb], &mut ws.tz_buf[..mb]);
        ws.tau[..b].fill(0.0);
        for i in 0..m {
            let off = i * b;
            let dx_row = &dphi_x[off..off + b];
            let dy_row = &dphi_y[off..off + b];
            let dz_row = &dphi_z[off..off + b];
            let tx_row = &ws.tx_buf[off..off + b];
            let ty_row = &ws.ty_buf[off..off + b];
            let tz_row = &ws.tz_buf[off..off + b];
            for g in 0..b {
                ws.tau[g] += 0.5
                    * (dx_row[g] * tx_row[g] + dy_row[g] * ty_row[g] + dz_row[g] * tz_row[g]);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        if use_avx512 {
            unsafe {
                vxc_rho_grad_rows_avx512(
                    m,
                    b,
                    &ws.t_buf[..mb],
                    &phi[..mb],
                    &dphi_x[..mb],
                    &dphi_y[..mb],
                    &dphi_z[..mb],
                    &mut ws.rho,
                    &mut ws.gx,
                    &mut ws.gy,
                    &mut ws.gz,
                );
            }
        } else if use_avx2 {
            unsafe {
                vxc_rho_grad_rows_avx2(
                    m,
                    b,
                    &ws.t_buf[..mb],
                    &phi[..mb],
                    &dphi_x[..mb],
                    &dphi_y[..mb],
                    &dphi_z[..mb],
                    &mut ws.rho,
                    &mut ws.gx,
                    &mut ws.gy,
                    &mut ws.gz,
                );
            }
        } else {
            vxc_rho_grad_rows_core(
                m,
                b,
                &ws.t_buf[..mb],
                &phi[..mb],
                &dphi_x[..mb],
                &dphi_y[..mb],
                &dphi_z[..mb],
                &mut ws.rho,
                &mut ws.gx,
                &mut ws.gy,
                &mut ws.gz,
            );
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (use_avx512, use_avx2);
        vxc_rho_grad_rows_core(
            m,
            b,
            &ws.t_buf[..mb],
            &phi[..mb],
            &dphi_x[..mb],
            &dphi_y[..mb],
            &dphi_z[..mb],
            &mut ws.rho,
            &mut ws.gx,
            &mut ws.gy,
            &mut ws.gz,
        );
    }

    let mut any_active = false;
    for g in 0..b {
        let rt = ws.rho[g];
        if rt < DENSITY_SCREEN {
            ws.w_vrho[g] = 0.0;
            ws.wu_x[g] = 0.0;
            ws.wu_y[g] = 0.0;
            ws.wu_z[g] = 0.0;
            ws.w_vtau[g] = 0.0;
            continue;
        }
        any_active = true;
        let w = weights[g];
        let grad_x = 2.0 * ws.gx[g];
        let grad_y = 2.0 * ws.gy[g];
        let grad_z = 2.0 * ws.gz[g];
        let rho_s = 0.5 * rt;
        let g_ss = 0.25 * (grad_x * grad_x + grad_y * grad_y + grad_z * grad_z);
        let out = if is_mgga {
            eval_mgga_rks_derivs1(func, rho_s, g_ss, 0.5 * ws.tau[g].max(0.0))
        } else {
            eval_xc_spin(func, rho_s, rho_s, g_ss, g_ss, g_ss)
        };

        let term = w * out.f_xc - *e_comp;
        let next = *e_loc + term;
        *e_comp = (next - *e_loc) - term;
        *e_loc = next;

        ws.w_vrho[g] = 0.5 * w * out.v_rho_a;
        let wu_scale = w * (out.v_gamma_aa + 0.5 * out.v_gamma_ab);
        ws.wu_x[g] = wu_scale * grad_x;
        ws.wu_y[g] = wu_scale * grad_y;
        ws.wu_z[g] = wu_scale * grad_z;
        ws.w_vtau[g] = if is_mgga { 0.5 * w * out.v_tau_a } else { 0.0 };
    }
    if !any_active {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if use_avx512 {
            unsafe {
                vxc_assemble_z_rows_avx512(
                    m,
                    b,
                    &ws.w_vrho,
                    &ws.wu_x,
                    &ws.wu_y,
                    &ws.wu_z,
                    &phi[..mb],
                    &dphi_x[..mb],
                    &dphi_y[..mb],
                    &dphi_z[..mb],
                    &mut ws.z_buf[..mb],
                );
            }
        } else if use_avx2 {
            unsafe {
                vxc_assemble_z_rows_avx2(
                    m,
                    b,
                    &ws.w_vrho,
                    &ws.wu_x,
                    &ws.wu_y,
                    &ws.wu_z,
                    &phi[..mb],
                    &dphi_x[..mb],
                    &dphi_y[..mb],
                    &dphi_z[..mb],
                    &mut ws.z_buf[..mb],
                );
            }
        } else {
            vxc_assemble_z_rows_core(
                m,
                b,
                &ws.w_vrho,
                &ws.wu_x,
                &ws.wu_y,
                &ws.wu_z,
                &phi[..mb],
                &dphi_x[..mb],
                &dphi_y[..mb],
                &dphi_z[..mb],
                &mut ws.z_buf[..mb],
            );
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        vxc_assemble_z_rows_core(
            m,
            b,
            &ws.w_vrho,
            &ws.wu_x,
            &ws.wu_y,
            &ws.wu_z,
            &phi[..mb],
            &dphi_x[..mb],
            &dphi_y[..mb],
            &dphi_z[..mb],
            &mut ws.z_buf[..mb],
        );
    }

    calchem_tensor::gemm_nt_into(m, m, b, &ws.z_buf[..mb], &phi[..mb], &mut ws.v_sub[..mm]);

    if is_mgga {
        for i in 0..m {
            let off = i * b;
            let dx_row = &dphi_x[off..off + b];
            let dy_row = &dphi_y[off..off + b];
            let dz_row = &dphi_z[off..off + b];
            let zx_row = &mut ws.zx_buf[off..off + b];
            let zy_row = &mut ws.zy_buf[off..off + b];
            let zz_row = &mut ws.zz_buf[off..off + b];
            for g in 0..b {
                let c = ws.w_vtau[g];
                zx_row[g] = c * dx_row[g];
                zy_row[g] = c * dy_row[g];
                zz_row[g] = c * dz_row[g];
            }
        }
        calchem_tensor::gemm_nt_into(m, m, b, &ws.zx_buf[..mb], &dphi_x[..mb], &mut ws.v_tau_sub[..mm]);
        calchem_tensor::gemm_nt_into(m, m, b, &ws.zy_buf[..mb], &dphi_y[..mb], &mut ws.v_tmp_sub[..mm]);
        for idx in 0..mm {
            ws.v_tau_sub[idx] += ws.v_tmp_sub[idx];
        }
        calchem_tensor::gemm_nt_into(m, m, b, &ws.zz_buf[..mb], &dphi_z[..mb], &mut ws.v_tmp_sub[..mm]);
        for idx in 0..mm {
            ws.v_tau_sub[idx] += ws.v_tmp_sub[idx];
        }
        for i in 0..m {
            let mu = ao_indices[i];
            let row_out = &mut v_loc[mu * n..(mu + 1) * n];
            let vi_off = i * m;
            for j in 0..=i {
                let nu = ao_indices[j];
                row_out[nu] += ws.v_sub[vi_off + j] + ws.v_sub[j * m + i] + ws.v_tau_sub[vi_off + j];
            }
        }
    } else {
        for i in 0..m {
            let mu = ao_indices[i];
            let row_out = &mut v_loc[mu * n..(mu + 1) * n];
            let vi_off = i * m;
            for j in 0..=i {
                let nu = ao_indices[j];
                row_out[nu] += ws.v_sub[vi_off + j] + ws.v_sub[j * m + i];
            }
        }
    }
}

struct GpuVxcState {
    grid: calchem_cuda::GpuVxcGrid,
    weights: Vec<f64>,
    weights_resident: bool,
    rho_grad: Mutex<Vec<f64>>,
    wv: Mutex<Vec<f64>>,
}

/// High-performance GPU + BLAS-3 (`faer` GEMM) RKS exchange-correlation integration engine
/// with adaptive prefix-cache + thread-local zero-alloc streaming across SCF iterations.
pub struct RksVxcEngine {
    n_ao: usize,
    use_gpu: bool,
    gpu: Option<GpuVxcState>,
    shells: Vec<PrecomputedAoShell>,
    cached_batches: Vec<CachedAoBatch>,
    streaming_batches: Vec<StreamingAoBatch>,
    pub gpu_kernel_invocations: AtomicUsize,
    pub gpu_fallback_invocations: AtomicUsize,
}

#[inline]
fn part1by2_u32(mut x: u32) -> u32 {
    x &= 0x0000_03ff;
    x = (x | (x << 16)) & 0x0300_00ff;
    x = (x | (x << 8)) & 0x0300_f00f;
    x = (x | (x << 4)) & 0x030c_30c3;
    x = (x | (x << 2)) & 0x0924_9249;
    x
}

#[inline]
fn morton_key_3d(coords: [f64; 3], min_c: [f64; 3], inv_span: [f64; 3]) -> u32 {
    let ix = ((coords[0] - min_c[0]) * inv_span[0]).clamp(0.0, 1023.0) as u32;
    let iy = ((coords[1] - min_c[1]) * inv_span[1]).clamp(0.0, 1023.0) as u32;
    let iz = ((coords[2] - min_c[2]) * inv_span[2]).clamp(0.0, 1023.0) as u32;
    part1by2_u32(ix) | (part1by2_u32(iy) << 1) | (part1by2_u32(iz) << 2)
}

impl RksVxcEngine {
    /// Builds a CPU BLAS-3 RKS $V_{\text{xc}}$ engine for a fixed geometry/basis/grid.
    pub fn new(basis: &BasisSet, grid: &MolecularGrid) -> Self {
        Self::new_with_gpu(basis, grid, false)
    }

    pub fn telemetry(&self) -> (usize, usize) {
        (
            self.gpu_kernel_invocations.load(Ordering::Relaxed),
            self.gpu_fallback_invocations.load(Ordering::Relaxed),
        )
    }

    /// Builds an RKS $V_{\text{xc}}$ engine, optionally uploading compact spatial-screened
    /// grid & basis metadata (~10–20 MB) to CUDA VRAM for on-the-fly FP64 GPU evaluation.
    pub fn new_with_gpu(basis: &BasisSet, grid: &MolecularGrid, use_gpu: bool) -> Self {
        let n_ao = basis.n_ao;
        let streamed_pts: Vec<crate::grid::GridPoint> = if n_ao > 0
            && use_gpu
            && grid.is_streaming()
            && calchem_cuda::is_cuda_available()
        {
            if let Some((ref mol, radial_min)) = grid.streaming {
                let tasks = grid.streaming_tasks();
                tasks
                    .par_iter()
                    .flat_map(|&(atom_idx, rs, re)| {
                        let mut buf = Vec::new();
                        MolecularGrid::generate_task_points(mol, grid.level, radial_min, atom_idx, rs, re, &mut buf);
                        buf
                    })
                    .collect()
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };
        let pts_slice: &[crate::grid::GridPoint] = if !streamed_pts.is_empty() {
            &streamed_pts
        } else {
            &grid.points
        };
        if n_ao == 0 || pts_slice.is_empty() {
            return Self {
                n_ao,
                use_gpu,
                gpu: None,
                shells: Vec::new(),
                cached_batches: Vec::new(),
                streaming_batches: Vec::new(),
                gpu_kernel_invocations: AtomicUsize::new(0),
                gpu_fallback_invocations: AtomicUsize::new(0),
            };
        }

        let shells = PrecomputedAoShell::from_basis(basis);

        let mut g_min = [f64::INFINITY; 3];
        let mut g_max = [-f64::INFINITY; 3];
        let mut active_indices = Vec::with_capacity(pts_slice.len());
        for (orig_g, gp) in pts_slice.iter().enumerate() {
            if gp.weight.abs() < 1e-24 {
                continue;
            }
            active_indices.push(orig_g);
            for q in 0..3 {
                if gp.coords[q] < g_min[q] {
                    g_min[q] = gp.coords[q];
                }
                if gp.coords[q] > g_max[q] {
                    g_max[q] = gp.coords[q];
                }
            }
        }
        let inv_span = std::array::from_fn(|q| {
            let span = g_max[q] - g_min[q];
            if span > 1e-12 {
                1023.0 / span
            } else {
                0.0
            }
        });
        let mut keyed: Vec<(u32, usize)> = active_indices
            .into_iter()
            .map(|orig_g| (morton_key_3d(pts_slice[orig_g].coords, g_min, inv_span), orig_g))
            .collect();
        keyed.sort_unstable_by_key(|&(k, idx)| (k, idx));
        let sorted_indices: Vec<usize> = keyed.into_iter().map(|(_, idx)| idx).collect();
        let raw_chunks: Vec<&[usize]> = sorted_indices.chunks(BATCH_SIZE).collect();

        // First pass: screen shells per spatially localized Morton batch.
        let batch_meta: Vec<(Vec<usize>, &[usize])> = raw_chunks
            .par_iter()
            .map(|&pt_idxs| {
                let mut min_c = [f64::INFINITY; 3];
                let mut max_c = [-f64::INFINITY; 3];
                for &orig_g in pt_idxs {
                    let gp = &pts_slice[orig_g];
                    for q in 0..3 {
                        if gp.coords[q] < min_c[q] {
                            min_c[q] = gp.coords[q];
                        }
                        if gp.coords[q] > max_c[q] {
                            max_c[q] = gp.coords[q];
                        }
                    }
                }
                if pt_idxs.is_empty() {
                    return (Vec::new(), pt_idxs);
                }
                let mut cand_shell_idxs = Vec::new();
                for (si, sh) in shells.iter().enumerate() {
                    let dx = if sh.center[0] < min_c[0] {
                        min_c[0] - sh.center[0]
                    } else if sh.center[0] > max_c[0] {
                        sh.center[0] - max_c[0]
                    } else {
                        0.0
                    };
                    let dy = if sh.center[1] < min_c[1] {
                        min_c[1] - sh.center[1]
                    } else if sh.center[1] > max_c[1] {
                        sh.center[1] - max_c[1]
                    } else {
                        0.0
                    };
                    let dz = if sh.center[2] < min_c[2] {
                        min_c[2] - sh.center[2]
                    } else if sh.center[2] > max_c[2] {
                        sh.center[2] - max_c[2]
                    } else {
                        0.0
                    };
                    if dx * dx + dy * dy + dz * dz <= sh.r2_cutoff {
                        let c_sh = sh.center;
                        let cut2 = sh.r2_cutoff;
                        if pt_idxs.iter().any(|&orig_g| {
                            let pt = pts_slice[orig_g].coords;
                            let px = pt[0] - c_sh[0];
                            let py = pt[1] - c_sh[1];
                            let pz = pt[2] - c_sh[2];
                            px * px + py * py + pz * pz <= cut2
                        }) {
                            cand_shell_idxs.push(si);
                        }
                    }
                }
                (cand_shell_idxs, pt_idxs)
            })
            .collect();

        // Try GPU on-the-fly FP64 Vxc path first when GPU is enabled (< 25 MB VRAM, zero 2 GB RAM cache!)
        let init_gpu_fallback = 0usize;
        if use_gpu {
            if calchem_cuda::is_cuda_available() {
                let mut gpu_shells = Vec::with_capacity(shells.len());
                let mut gpu_prims = Vec::new();
                let mut gpu_comps = Vec::new();
                for sh in &shells {
                    let prim_start = gpu_prims.len() as i32;
                    for pr in &sh.prims {
                        gpu_prims.push(calchem_cuda::AoPrimGpu {
                            exponent: pr.exponent,
                            weighted_norm: pr.weighted_norm,
                        });
                    }
                    let comp_start = gpu_comps.len() as i32;
                    for (ic, &c) in sh.comps.iter().enumerate() {
                        gpu_comps.push(calchem_cuda::AoCompGpu {
                            scale: sh.comp_scales[ic],
                            lx: c[0] as i32,
                            ly: c[1] as i32,
                            lz: c[2] as i32,
                            _pad: 0,
                        });
                    }
                    gpu_shells.push(calchem_cuda::AoShellGpu {
                        center: sh.center,
                        r2_cutoff: sh.r2_cutoff,
                        ao_offset: sh.ao_offset as i32,
                        n_funcs: sh.comps.len() as i32,
                        prim_start,
                        n_prims: sh.prims.len() as i32,
                        comp_start,
                        atom_index: sh.atom_index as i32,
                    });
                }

                let mut gpu_pts = Vec::with_capacity(sorted_indices.len());
                let mut weights = Vec::with_capacity(sorted_indices.len());
                let mut cand_offsets = Vec::with_capacity(batch_meta.len() + 1);
                let mut cand_shells_flat = Vec::new();
                cand_offsets.push(0i32);
                let mut batch_id = 0i32;

                for (cand_sh, pt_idxs) in &batch_meta {
                    if pt_idxs.is_empty() || cand_sh.is_empty() {
                        continue;
                    }
                    for &si in cand_sh {
                        cand_shells_flat.push(si as i32);
                    }
                    cand_offsets.push(cand_shells_flat.len() as i32);
                    for &orig_g in *pt_idxs {
                        let gp = &pts_slice[orig_g];
                        gpu_pts.push(calchem_cuda::GridPtGpu {
                            x: gp.coords[0],
                            y: gp.coords[1],
                            z: gp.coords[2],
                            batch_id,
                            host_atom: gp.host_atom as i32,
                        });
                        weights.push(gp.weight);
                    }
                    batch_id += 1;
                }

                if !gpu_pts.is_empty() && !cand_shells_flat.is_empty() {
                    if let Some(gpu_grid) = calchem_cuda::GpuVxcGrid::upload(
                        &gpu_shells,
                        &gpu_prims,
                        &gpu_comps,
                        &gpu_pts,
                        &cand_offsets,
                        &cand_shells_flat,
                        n_ao,
                    ) {
                        if std::env::var_os("CALCHEM_PROFILE").is_some() {
                            eprintln!(
                                "[vxc_gpu] uploaded pts={} batches={} cand_entries={}",
                                gpu_pts.len(),
                                batch_id,
                                cand_shells_flat.len()
                            );
                        }
                        let weights_resident = gpu_grid.upload_weights(&weights);
                        let n_pts = weights.len();
                        return Self {
                            n_ao,
                            use_gpu,
                            gpu: Some(GpuVxcState {
                                grid: gpu_grid,
                                weights,
                                weights_resident,
                                rho_grad: Mutex::new(if weights_resident { Vec::new() } else { vec![0.0f64; n_pts * 4] }),
                                wv: Mutex::new(if weights_resident { Vec::new() } else { vec![0.0f64; n_pts * 4] }),
                            }),
                            shells: Vec::new(),
                            cached_batches: Vec::new(),
                            streaming_batches: Vec::new(),
                            gpu_kernel_invocations: AtomicUsize::new(0),
                            gpu_fallback_invocations: AtomicUsize::new(0),
                        };
                    }
                }
            }
        }

        let max_mem = std::env::var("CALCHEM_MAX_MEMORY_BYTES")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&m| m > 0);
        let default_cap = 5632usize << 20;
        let mem_cap = match max_mem {
            Some(m) => default_cap.min(m / 2),
            None => default_cap,
        };
        let max_bytes: usize = std::env::var("CALCHEM_MAX_AO_GRID_BYTES")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|v| match max_mem {
                Some(m) => v.min(m),
                None => v,
            })
            .unwrap_or(mem_cap);

        let limit_bytes = max_bytes as u128;
        let mut total_bytes: u128 = 0;
        let mut used_bytes: u128 = 0;
        let mut cached_meta_idxs = Vec::with_capacity(batch_meta.len());
        let mut streaming_meta_idxs = Vec::new();
        for (bi, (cand_shells, pt_idxs)) in batch_meta.iter().enumerate() {
            if pt_idxs.is_empty() || cand_shells.is_empty() {
                continue;
            }
            let m: usize = cand_shells.iter().map(|&si| shells[si].n_functions()).sum();
            let b = pt_idxs.len();
            let b_bytes = (m as u128) * (b as u128) * 4 * 8;
            total_bytes += b_bytes;
            if used_bytes + b_bytes <= limit_bytes {
                used_bytes += b_bytes;
                cached_meta_idxs.push(bi);
            } else {
                streaming_meta_idxs.push(bi);
            }
        }
        if std::env::var_os("CALCHEM_PROFILE").is_some() {
            eprintln!(
                "[vxc_cache] cached_batches={} streaming_batches={} cached_bytes={} total_bytes={} limit={}",
                cached_meta_idxs.len(),
                streaming_meta_idxs.len(),
                used_bytes,
                total_bytes,
                max_bytes
            );
        }

        let cached_batches: Vec<CachedAoBatch> = cached_meta_idxs
            .par_iter()
            .map(|&bi| {
                let (ref cand_shell_idxs, pt_idxs) = batch_meta[bi];
                let b = pt_idxs.len();
                let cand_shells: Vec<&PrecomputedAoShell> =
                    cand_shell_idxs.iter().map(|&si| &shells[si]).collect();
                let mut ao_indices = Vec::new();
                for sh in &cand_shells {
                    for c in 0..sh.n_functions() {
                        ao_indices.push(sh.ao_offset + c);
                    }
                }
                let m = ao_indices.len();
                let mut coords = Vec::with_capacity(b);
                let mut weights = Vec::with_capacity(b);
                for &orig_g in pt_idxs {
                    let gp = &pts_slice[orig_g];
                    coords.push(gp.coords);
                    weights.push(gp.weight);
                }
                let mut phi = vec![0.0f64; m * b];
                let mut dphi_x = vec![0.0f64; m * b];
                let mut dphi_y = vec![0.0f64; m * b];
                let mut dphi_z = vec![0.0f64; m * b];
                eval_shells_grad_batch_into(
                    &cand_shells,
                    &coords,
                    &mut phi,
                    Some(&mut dphi_x),
                    Some(&mut dphi_y),
                    Some(&mut dphi_z),
                );
                CachedAoBatch {
                    ao_indices,
                    weights,
                    phi,
                    dphi_x,
                    dphi_y,
                    dphi_z,
                }
            })
            .collect();

        let streaming_batches: Vec<StreamingAoBatch> = streaming_meta_idxs
            .par_iter()
            .map(|&bi| {
                let (ref cand_shell_idxs, pt_idxs) = batch_meta[bi];
                let b = pt_idxs.len();
                let mut ao_indices = Vec::new();
                for &si in cand_shell_idxs {
                    let sh = &shells[si];
                    for c in 0..sh.n_functions() {
                        ao_indices.push(sh.ao_offset + c);
                    }
                }
                let mut coords = Vec::with_capacity(b);
                let mut weights = Vec::with_capacity(b);
                for &orig_g in pt_idxs {
                    let gp = &pts_slice[orig_g];
                    coords.push(gp.coords);
                    weights.push(gp.weight);
                }
                StreamingAoBatch {
                    cand_shell_indices: cand_shell_idxs.clone(),
                    ao_indices,
                    coords,
                    weights,
                }
            })
            .collect();

        Self {
            n_ao,
            use_gpu,
            gpu: None,
            shells,
            cached_batches,
            streaming_batches,
            gpu_kernel_invocations: AtomicUsize::new(0),
            gpu_fallback_invocations: AtomicUsize::new(init_gpu_fallback),
        }
    }

    /// Evaluates closed-shell $(E_{\text{xc}}, V^{\text{xc}})$ in full FP64 precision.
    pub fn evaluate(
        &self,
        basis: &BasisSet,
        grid: &MolecularGrid,
        func: XcFunctional,
        density_total: &Matrix2D,
    ) -> (f64, Matrix2D) {
        self.evaluate_with_precision(basis, grid, func, density_total, true)
    }

    /// Evaluates closed-shell $(E_{\text{xc}}, V^{\text{xc}})$ using GPU-resident fused kernels
    /// (`use_fp64 = false` for early/mid SCF FP32-compute/FP64-accumulate, `true` for polish/final).
    pub fn evaluate_with_precision(
        &self,
        basis: &BasisSet,
        grid: &MolecularGrid,
        func: XcFunctional,
        density_total: &Matrix2D,
        use_fp64: bool,
    ) -> (f64, Matrix2D) {
        let n = self.n_ao;
        let is_mgga = func.is_meta_gga();
        let skip_gpu_xc = func.is_double_hybrid();
        if let Some(ref gpu_state) = self.gpu {
            if gpu_state.weights_resident && !skip_gpu_xc {
                let mut v_lower = vec![0.0f64; n * n];
                if let Some(e_xc) = gpu_state.grid.eval_rks_vxc(
                    &density_total.data,
                    func.gpu_func_id(),
                    func.is_gga(),
                    use_fp64,
                    &mut v_lower,
                ) {
                    self.gpu_kernel_invocations.fetch_add(1, Ordering::Relaxed);
                    let mut v_mat = Matrix2D {
                        rows: n,
                        cols: n,
                        data: v_lower,
                    };
                    for i in 0..n {
                        for j in 0..i {
                            v_mat.data[j * n + i] = v_mat.data[i * n + j];
                        }
                    }
                    return (e_xc, v_mat);
                }
            }
            let mut rho_grad = gpu_state.rho_grad.lock().unwrap();
            let mut wv = gpu_state.wv.lock().unwrap();
            let req_len = gpu_state.weights.len() * 4;
            if rho_grad.len() != req_len {
                rho_grad.resize(req_len, 0.0);
            }
            if wv.len() != req_len {
                wv.resize(req_len, 0.0);
            }
            let n_pts = gpu_state.weights.len();
            let mut tau_vec = if is_mgga { vec![0.0f64; n_pts] } else { Vec::new() };
            let rho_ok = if is_mgga {
                gpu_state.grid.eval_rho_grad_tau(&density_total.data, &mut rho_grad, &mut tau_vec)
            } else {
                gpu_state.grid.eval_rho_grad(&density_total.data, &mut rho_grad)
            };
            if rho_ok {
                self.gpu_kernel_invocations.fetch_add(1, Ordering::Relaxed);
                wv.fill(0.0);
                let mut wv_tau = if is_mgga { vec![0.0f64; n_pts] } else { Vec::new() };
                let workers = rayon::current_num_threads().max(1);
                let pt_chunk = n_pts.div_ceil(workers).max(1024);
                let e_xc: f64 = if is_mgga {
                    wv.par_chunks_mut(pt_chunk * 4)
                        .zip(wv_tau.par_chunks_mut(pt_chunk))
                        .zip(rho_grad.par_chunks(pt_chunk * 4))
                        .zip(tau_vec.par_chunks(pt_chunk))
                        .zip(gpu_state.weights.par_chunks(pt_chunk))
                        .map(|((((wv_ch, wt_ch), rg_ch), tau_ch), w_ch)| {
                            let mut e_loc = 0.0f64;
                            let mut e_comp = 0.0f64;
                            for g in 0..w_ch.len() {
                                let o = g * 4;
                                let rt = rg_ch[o];
                                if rt < DENSITY_SCREEN {
                                    continue;
                                }
                                let w = w_ch[g];
                                let grad_x = rg_ch[o + 1];
                                let grad_y = rg_ch[o + 2];
                                let grad_z = rg_ch[o + 3];
                                let rho_s = 0.5 * rt;
                                let g_ss =
                                    0.25 * (grad_x * grad_x + grad_y * grad_y + grad_z * grad_z);
                                let out = eval_mgga_rks_derivs1(
                                    func,
                                    rho_s,
                                    g_ss,
                                    0.5 * tau_ch[g].max(0.0),
                                );
                                let term = w * out.f_xc - e_comp;
                                let next = e_loc + term;
                                e_comp = (next - e_loc) - term;
                                e_loc = next;

                                wv_ch[o] = 0.5 * w * out.v_rho_a;
                                let wu_scale = w * (out.v_gamma_aa + 0.5 * out.v_gamma_ab);
                                wv_ch[o + 1] = wu_scale * grad_x;
                                wv_ch[o + 2] = wu_scale * grad_y;
                                wv_ch[o + 3] = wu_scale * grad_z;
                                wt_ch[g] = 0.5 * w * out.v_tau_a;
                            }
                            e_loc
                        })
                        .sum()
                } else {
                    wv.par_chunks_mut(pt_chunk * 4)
                        .zip(rho_grad.par_chunks(pt_chunk * 4))
                        .zip(gpu_state.weights.par_chunks(pt_chunk))
                        .map(|((wv_ch, rg_ch), w_ch)| {
                            let mut e_loc = 0.0f64;
                            let mut e_comp = 0.0f64;
                            for g in 0..w_ch.len() {
                                let o = g * 4;
                                let rt = rg_ch[o];
                                if rt < DENSITY_SCREEN {
                                    continue;
                                }
                                let w = w_ch[g];
                                let grad_x = rg_ch[o + 1];
                                let grad_y = rg_ch[o + 2];
                                let grad_z = rg_ch[o + 3];
                                let rho_s = 0.5 * rt;
                                let g_ss =
                                    0.25 * (grad_x * grad_x + grad_y * grad_y + grad_z * grad_z);
                                let out = eval_xc_spin(func, rho_s, rho_s, g_ss, g_ss, g_ss);

                                let term = w * out.f_xc - e_comp;
                                let next = e_loc + term;
                                e_comp = (next - e_loc) - term;
                                e_loc = next;

                                wv_ch[o] = 0.5 * w * out.v_rho_a;
                                let wu_scale = w * (out.v_gamma_aa + 0.5 * out.v_gamma_ab);
                                wv_ch[o + 1] = wu_scale * grad_x;
                                wv_ch[o + 2] = wu_scale * grad_y;
                                wv_ch[o + 3] = wu_scale * grad_z;
                            }
                            e_loc
                        })
                        .sum()
                };

                let mut v_lower = vec![0.0f64; n * n];
                let acc_ok = if is_mgga {
                    gpu_state.grid.accumulate_vxc_tau(&wv, &wv_tau, &mut v_lower)
                } else {
                    gpu_state.grid.accumulate_vxc(&wv, &mut v_lower)
                };
                if acc_ok {
                    self.gpu_kernel_invocations.fetch_add(1, Ordering::Relaxed);
                    let mut v_mat = Matrix2D {
                        rows: n,
                        cols: n,
                        data: v_lower,
                    };
                    for i in 0..n {
                        for j in 0..i {
                            v_mat.data[j * n + i] = v_mat.data[i * n + j];
                        }
                    }
                    return (e_xc, v_mat);
                } else {
                    self.gpu_fallback_invocations.fetch_add(1, Ordering::Relaxed);
                }
            } else {
                self.gpu_fallback_invocations.fetch_add(1, Ordering::Relaxed);
            }
        } else if self.use_gpu && n > 0 && (!grid.points.is_empty() || grid.streaming.is_some()) {
            self.gpu_fallback_invocations.fetch_add(1, Ordering::Relaxed);
        }

        let n = self.n_ao;
        if n == 0 {
            return (0.0, Matrix2D::zeros(n, n));
        }
        let n_cached = self.cached_batches.len();
        let n_total = n_cached + self.streaming_batches.len();
        if n_total == 0 {
            return evaluate_vxc_rks(basis, grid, func, density_total);
        }

        let p_slice = &density_total.data;
        #[cfg(target_arch = "x86_64")]
        let use_avx512 =
            std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("fma");
        #[cfg(target_arch = "x86_64")]
        let use_avx2 =
            !use_avx512 && std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let (use_avx512, use_avx2) = (false, false);

        let workers = rayon::current_num_threads().max(1);
        let n_tasks = (workers * 2).min(n_total).max(1);
        let (e_xc, v_lower) = (0..n_tasks)
            .into_par_iter()
            .map(|tid| {
                let mut e_loc = 0.0f64;
                let mut e_comp = 0.0f64;
                let mut v_loc = vec![0.0f64; n * n];
                let mut ws = RksVxcBatchScratch::new();
                let mut ao_bufs = StreamAoBufs {
                    phi: Vec::new(),
                    dphi_x: Vec::new(),
                    dphi_y: Vec::new(),
                    dphi_z: Vec::new(),
                };
                let mut cand_shells = Vec::<&PrecomputedAoShell>::new();
                for batch_idx in (tid..n_total).step_by(n_tasks) {
                    if batch_idx < n_cached {
                        let batch = &self.cached_batches[batch_idx];
                        eval_vxc_batch_blas3(
                            n,
                            func,
                            p_slice,
                            &batch.ao_indices,
                            &batch.weights,
                            &batch.phi,
                            &batch.dphi_x,
                            &batch.dphi_y,
                            &batch.dphi_z,
                            use_avx512,
                            use_avx2,
                            &mut ws,
                            &mut e_loc,
                            &mut e_comp,
                            &mut v_loc,
                        );
                    } else {
                        let sb = &self.streaming_batches[batch_idx - n_cached];
                        let m = sb.ao_indices.len();
                        let b = sb.weights.len();
                        if m > 0 && b > 0 {
                            cand_shells.clear();
                            for &si in &sb.cand_shell_indices {
                                cand_shells.push(&self.shells[si]);
                            }
                            let mb = m * b;
                            if ao_bufs.phi.len() < mb {
                                ao_bufs.phi.resize(mb, 0.0);
                                ao_bufs.dphi_x.resize(mb, 0.0);
                                ao_bufs.dphi_y.resize(mb, 0.0);
                                ao_bufs.dphi_z.resize(mb, 0.0);
                            }
                            eval_shells_grad_batch_into(
                                &cand_shells,
                                &sb.coords,
                                &mut ao_bufs.phi[..mb],
                                Some(&mut ao_bufs.dphi_x[..mb]),
                                Some(&mut ao_bufs.dphi_y[..mb]),
                                Some(&mut ao_bufs.dphi_z[..mb]),
                            );
                            eval_vxc_batch_blas3(
                                n,
                                func,
                                p_slice,
                                &sb.ao_indices,
                                &sb.weights,
                                &ao_bufs.phi[..mb],
                                &ao_bufs.dphi_x[..mb],
                                &ao_bufs.dphi_y[..mb],
                                &ao_bufs.dphi_z[..mb],
                                use_avx512,
                                use_avx2,
                                &mut ws,
                                &mut e_loc,
                                &mut e_comp,
                                &mut v_loc,
                            );
                        }
                    }
                }
                (e_loc, v_loc)
            })
            .reduce(
                || (0.0f64, vec![0.0f64; n * n]),
                |(ea, mut va), (eb, vb)| {
                    for (dst, src) in va.iter_mut().zip(vb.iter()) {
                        *dst += *src;
                    }
                    (ea + eb, va)
                },
            );

        let mut v_mat = Matrix2D {
            rows: n,
            cols: n,
            data: v_lower,
        };
        for i in 0..n {
            for j in 0..i {
                v_mat.data[j * n + i] = v_mat.data[i * n + j];
            }
        }
        (e_xc, v_mat)
    }
}

/// Evaluates RKS `(e_x_unscaled, e_c, e_xc_total, v_xc)` for a custom `PbeAbParams` variant.
#[doc(hidden)]
pub fn evaluate_vxc_rks_pbe_ab(
    basis: &BasisSet,
    grid: &MolecularGrid,
    params: crate::xc::PbeAbParams,
    x_scale: f64,
    density_total: &Matrix2D,
) -> (f64, f64, f64, Matrix2D) {
    let n = basis.n_ao;
    let shells = PrecomputedAoShell::from_basis(basis);
    let p_slice = &density_total.data;
    let tasks = grid.streaming_tasks();
    let (mol, radial_min) = grid
        .streaming
        .as_ref()
        .expect("evaluate_vxc_rks_pbe_ab requires streaming grid");

    let (e_x, e_c, e_xc, v_upper) = tasks
        .par_iter()
        .map(|&(atom_idx, rad_start, rad_end)| {
            let mut ex_loc = 0.0f64;
            let mut ec_loc = 0.0f64;
            let mut e_loc = 0.0f64;
            let mut e_comp = 0.0f64;
            let mut v_loc = vec![0.0f64; n * n];
            let mut ws = RksWorkspace::new(n, shells.len());
            let mut batch_pts: Vec<GridPoint> = Vec::with_capacity(2048);

            batch_pts.clear();
            MolecularGrid::generate_task_points(
                mol,
                grid.level,
                *radial_min,
                atom_idx,
                rad_start,
                rad_end,
                &mut batch_pts,
            );
            accumulate_rks_points_with(
                &batch_pts,
                n,
                &shells,
                p_slice,
                false,
                |rs, gss, _| {
                    let (ex, ec, out) = crate::xc::eval_pbe_ab(params, rs, rs, gss, gss, gss, x_scale);
                    ex_loc += out.f_xc * 0.0; // avoid unused warning
                    let _ = (ex, ec);
                    out
                },
                &mut e_loc,
                &mut e_comp,
                &mut v_loc,
                &mut ws,
            );
            // Separate X and C energies on the same batch_pts
            for gp in &batch_pts {
                let w = gp.weight;
                if w.abs() < 1e-24 {
                    continue;
                }
                eval_aos_grad(&shells, gp.coords, &mut ws.active);
                if ws.active.is_empty() {
                    continue;
                }
                let mut rho_t = 0.0;
                let mut grad_rho_t = [0.0f64; 3];
                for a_i in ws.active.iter() {
                    let row = &p_slice[a_i.mu * n..(a_i.mu + 1) * n];
                    let mut s = 0.0;
                    for a_j in ws.active.iter() {
                        s += row[a_j.mu] * a_j.val;
                    }
                    rho_t += a_i.val * s;
                    grad_rho_t[0] += 2.0 * a_i.grad[0] * s;
                    grad_rho_t[1] += 2.0 * a_i.grad[1] * s;
                    grad_rho_t[2] += 2.0 * a_i.grad[2] * s;
                }
                if rho_t < DENSITY_SCREEN {
                    continue;
                }
                let rs = 0.5 * rho_t;
                let gss = 0.25 * dot3(grad_rho_t, grad_rho_t);
                let (ex, ec, _) = crate::xc::eval_pbe_ab(params, rs, rs, gss, gss, gss, x_scale);
                ex_loc += w * ex;
                ec_loc += w * ec;
            }
            (ex_loc, ec_loc, e_loc, v_loc)
        })
        .reduce(
            || (0.0, 0.0, 0.0, vec![0.0f64; n * n]),
            |(xa, ca, ea, mut va), (xb, cb, eb, vb)| {
                for (d, s) in va.iter_mut().zip(vb.iter()) {
                    *d += *s;
                }
                (xa + xb, ca + cb, ea + eb, va)
            },
        );

    let mut v_mat = Matrix2D {rows:n,cols:n,data:v_upper};
    for i in 0..n {
        for j in 0..i { v_mat.data[j*n+i] = v_mat.data[i*n+j]; }
    }
    (e_x, e_c, e_xc, v_mat)
}

pub struct UksWorkspace<'a> {
    pub active: Vec<AoGradVal>,
    pub local_indices: Vec<usize>,
    pub vals: Vec<f64>,
    pub za_vec: Vec<f64>,
    pub zb_vec: Vec<f64>,
    pub sax_vec: Vec<f64>,
    pub say_vec: Vec<f64>,
    pub saz_vec: Vec<f64>,
    pub sbx_vec: Vec<f64>,
    pub sby_vec: Vec<f64>,
    pub sbz_vec: Vec<f64>,
    pub candidate_shells: Vec<&'a PrecomputedAoShell>,
    pub ao_indices: Vec<usize>,
    pub ao_to_local: Vec<usize>,
    pub pa_sub: Vec<f64>,
    pub pb_sub: Vec<f64>,
    pub va_sub: Vec<f64>,
    pub vb_sub: Vec<f64>,
}

impl<'a> UksWorkspace<'a> {
    pub fn new(n: usize, n_shells: usize) -> Self {
        let init_m = n.min(256);
        Self {
            active: Vec::with_capacity(n),
            local_indices: Vec::with_capacity(n),
            vals: Vec::with_capacity(n),
            za_vec: Vec::with_capacity(n),
            zb_vec: Vec::with_capacity(n),
            sax_vec: Vec::with_capacity(n),
            say_vec: Vec::with_capacity(n),
            saz_vec: Vec::with_capacity(n),
            sbx_vec: Vec::with_capacity(n),
            sby_vec: Vec::with_capacity(n),
            sbz_vec: Vec::with_capacity(n),
            candidate_shells: Vec::with_capacity(n_shells),
            ao_indices: Vec::with_capacity(n),
            ao_to_local: vec![usize::MAX; n],
            pa_sub: vec![0.0f64; init_m * init_m],
            pb_sub: vec![0.0f64; init_m * init_m],
            va_sub: vec![0.0f64; init_m * init_m],
            vb_sub: vec![0.0f64; init_m * init_m],
        }
    }

    #[inline]
    pub fn ensure_capacity(&mut self, m: usize) {
        let needed = m * m;
        if self.pa_sub.len() < needed {
            self.pa_sub.resize(needed, 0.0);
            self.pb_sub.resize(needed, 0.0);
            self.va_sub.resize(needed, 0.0);
            self.vb_sub.resize(needed, 0.0);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn accumulate_uks_points<'a>(
    chunk: &[GridPoint],
    n: usize,
    shells: &'a [PrecomputedAoShell],
    pa_slice: &[f64],
    pb_slice: &[f64],
    func: XcFunctional,
    e_loc: &mut f64,
    e_comp: &mut f64,
    va_loc: &mut [f64],
    vb_loc: &mut [f64],
    ws: &mut UksWorkspace<'a>,
) {
    for sub_chunk in chunk.chunks(BATCH_SIZE) {
        let mut min_c = [f64::INFINITY; 3];
        let mut max_c = [-f64::INFINITY; 3];
        let mut has_points = false;

        for gp in sub_chunk {
            if gp.weight.abs() < 1e-24 {
                continue;
            }
            has_points = true;
            for q in 0..3 {
                if gp.coords[q] < min_c[q] { min_c[q] = gp.coords[q]; }
                if gp.coords[q] > max_c[q] { max_c[q] = gp.coords[q]; }
            }
        }

        if !has_points {
            continue;
        }

        let center = [
            0.5 * (min_c[0] + max_c[0]),
            0.5 * (min_c[1] + max_c[1]),
            0.5 * (min_c[2] + max_c[2]),
        ];
        let r_box = {
            let dx = max_c[0] - center[0];
            let dy = max_c[1] - center[1];
            let dz = max_c[2] - center[2];
            (dx * dx + dy * dy + dz * dz).sqrt()
        };

        ws.candidate_shells.clear();
        ws.ao_indices.clear();

        for sh in shells {
            let dx = sh.center[0] - center[0];
            let dy = sh.center[1] - center[1];
            let dz = sh.center[2] - center[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            let thresh = r_box + sh.r_cutoff;
            if d2 <= thresh * thresh {
                ws.candidate_shells.push(sh);
                for c in 0..sh.n_functions() {
                    ws.ao_indices.push(sh.ao_offset + c);
                }
            }
        }

        let m = ws.ao_indices.len();
        if m == 0 {
            continue;
        }

        ws.ensure_capacity(m);

        for (local_i, &mu) in ws.ao_indices.iter().enumerate() {
            ws.ao_to_local[mu] = local_i;
        }

        for i in 0..m {
            let mu = ws.ao_indices[i];
            let row_pa = &pa_slice[mu * n..(mu + 1) * n];
            let row_pb = &pb_slice[mu * n..(mu + 1) * n];
            let sub_pa_row = &mut ws.pa_sub[i * m..(i + 1) * m];
            let sub_pb_row = &mut ws.pb_sub[i * m..(i + 1) * m];
            for j in 0..m {
                let nu = ws.ao_indices[j];
                sub_pa_row[j] = row_pa[nu];
                sub_pb_row[j] = row_pb[nu];
            }
        }

        ws.va_sub[..m * m].fill(0.0);
        ws.vb_sub[..m * m].fill(0.0);

        let is_mgga = func.is_meta_gga();
        for gp in sub_chunk {
            let w = gp.weight;
            if w.abs() < 1e-24 {
                continue;
            }

            eval_aos_grad_filtered(&ws.candidate_shells, gp.coords, &mut ws.active);
            if ws.active.is_empty() {
                continue;
            }

            ws.local_indices.clear();
            ws.vals.clear();
            for a in ws.active.iter() {
                ws.local_indices.push(ws.ao_to_local[a.mu]);
                ws.vals.push(a.val);
            }

            let mut rho_a = 0.0;
            let mut rho_b = 0.0;
            let mut grad_a = [0.0f64; 3];
            let mut grad_b = [0.0f64; 3];
            let mut tau_a = 0.0;
            let mut tau_b = 0.0;

            if is_mgga {
                ws.sax_vec.clear();
                ws.say_vec.clear();
                ws.saz_vec.clear();
                ws.sbx_vec.clear();
                ws.sby_vec.clear();
                ws.sbz_vec.clear();
                for (k_i, a_i) in ws.active.iter().enumerate() {
                    let li = ws.local_indices[k_i];
                    let sub_pa_row = &ws.pa_sub[li * m..(li + 1) * m];
                    let sub_pb_row = &ws.pb_sub[li * m..(li + 1) * m];
                    let mut sa = 0.0;
                    let mut sb = 0.0;
                    let (mut sax, mut say, mut saz) = (0.0, 0.0, 0.0);
                    let (mut sbx, mut sby, mut sbz) = (0.0, 0.0, 0.0);
                    for (&lj, a_j) in ws.local_indices.iter().zip(ws.active.iter()) {
                        let pa_ij = sub_pa_row[lj];
                        let pb_ij = sub_pb_row[lj];
                        sa += pa_ij * a_j.val;
                        sb += pb_ij * a_j.val;
                        sax += pa_ij * a_j.grad[0];
                        say += pa_ij * a_j.grad[1];
                        saz += pa_ij * a_j.grad[2];
                        sbx += pb_ij * a_j.grad[0];
                        sby += pb_ij * a_j.grad[1];
                        sbz += pb_ij * a_j.grad[2];
                    }
                    ws.sax_vec.push(sax);
                    ws.say_vec.push(say);
                    ws.saz_vec.push(saz);
                    ws.sbx_vec.push(sbx);
                    ws.sby_vec.push(sby);
                    ws.sbz_vec.push(sbz);
                    rho_a += a_i.val * sa;
                    rho_b += a_i.val * sb;
                    for q in 0..3 {
                        grad_a[q] += 2.0 * a_i.grad[q] * sa;
                        grad_b[q] += 2.0 * a_i.grad[q] * sb;
                    }
                    tau_a += 0.5 * (a_i.grad[0] * sax + a_i.grad[1] * say + a_i.grad[2] * saz);
                    tau_b += 0.5 * (a_i.grad[0] * sbx + a_i.grad[1] * sby + a_i.grad[2] * sbz);
                }
            } else {
                for (k_i, a_i) in ws.active.iter().enumerate() {
                    let li = ws.local_indices[k_i];
                    let sub_pa_row = &ws.pa_sub[li * m..(li + 1) * m];
                    let sub_pb_row = &ws.pb_sub[li * m..(li + 1) * m];
                    let mut sa = 0.0;
                    let mut sb = 0.0;
                    for (&lj, &v) in ws.local_indices.iter().zip(ws.vals.iter()) {
                        sa += sub_pa_row[lj] * v;
                        sb += sub_pb_row[lj] * v;
                    }
                    rho_a += a_i.val * sa;
                    rho_b += a_i.val * sb;
                    for q in 0..3 {
                        grad_a[q] += 2.0 * a_i.grad[q] * sa;
                        grad_b[q] += 2.0 * a_i.grad[q] * sb;
                    }
                }
            }

            let ra = rho_a.max(0.0);
            let rb = rho_b.max(0.0);
            if ra + rb < DENSITY_SCREEN {
                continue;
            }

            let gaa = dot3(grad_a, grad_a);
            let gab = dot3(grad_a, grad_b);
            let gbb = dot3(grad_b, grad_b);
            let out = if is_mgga {
                eval_mgga_spin_derivs1(func, ra, rb, gaa, gab, gbb, tau_a.max(0.0), tau_b.max(0.0))
            } else {
                eval_xc_spin(func, ra, rb, gaa, gab, gbb)
            };

            let term = w * out.f_xc - *e_comp;
            let next = *e_loc + term;
            *e_comp = (next - *e_loc) - term;
            *e_loc = next;

            let ua = [
                2.0 * out.v_gamma_aa * grad_a[0] + out.v_gamma_ab * grad_b[0],
                2.0 * out.v_gamma_aa * grad_a[1] + out.v_gamma_ab * grad_b[1],
                2.0 * out.v_gamma_aa * grad_a[2] + out.v_gamma_ab * grad_b[2],
            ];
            let ub = [
                2.0 * out.v_gamma_bb * grad_b[0] + out.v_gamma_ab * grad_a[0],
                2.0 * out.v_gamma_bb * grad_b[1] + out.v_gamma_ab * grad_a[1],
                2.0 * out.v_gamma_bb * grad_b[2] + out.v_gamma_ab * grad_a[2],
            ];

            ws.za_vec.clear();
            ws.zb_vec.clear();
            let half_wva = 0.5 * w * out.v_rho_a;
            let half_wvb = 0.5 * w * out.v_rho_b;
            for a_i in ws.active.iter() {
                ws.za_vec.push(half_wva * a_i.val + w * dot3(ua, a_i.grad));
                ws.zb_vec.push(half_wvb * a_i.val + w * dot3(ub, a_i.grad));
            }

            let pt_m = ws.active.len();
            if is_mgga && (out.v_tau_a.abs() > 0.0 || out.v_tau_b.abs() > 0.0) {
                let half_w_ta = 0.5 * w * out.v_tau_a;
                let half_w_tb = 0.5 * w * out.v_tau_b;
                for i in 0..pt_m {
                    let li = ws.local_indices[i];
                    let phi_i = ws.vals[i];
                    let za_i = ws.za_vec[i];
                    let zb_i = ws.zb_vec[i];
                    let grad_i = ws.active[i].grad;
                    let sub_va_row = &mut ws.va_sub[li * m..(li + 1) * m];
                    let sub_vb_row = &mut ws.vb_sub[li * m..(li + 1) * m];
                    for j in 0..=i {
                        let lj = ws.local_indices[j];
                        let phi_j = ws.vals[j];
                        let gg = dot3(grad_i, ws.active[j].grad);
                        sub_va_row[lj] += za_i * phi_j + phi_i * ws.za_vec[j] + half_w_ta * gg;
                        sub_vb_row[lj] += zb_i * phi_j + phi_i * ws.zb_vec[j] + half_w_tb * gg;
                    }
                }
            } else {
                for i in 0..pt_m {
                    let li = ws.local_indices[i];
                    let phi_i = ws.vals[i];
                    let za_i = ws.za_vec[i];
                    let zb_i = ws.zb_vec[i];
                    let sub_va_row = &mut ws.va_sub[li * m..(li + 1) * m];
                    let sub_vb_row = &mut ws.vb_sub[li * m..(li + 1) * m];
                    for j in 0..=i {
                        let lj = ws.local_indices[j];
                        let phi_j = ws.vals[j];
                        sub_va_row[lj] += za_i * phi_j + phi_i * ws.za_vec[j];
                        sub_vb_row[lj] += zb_i * phi_j + phi_i * ws.zb_vec[j];
                    }
                }
            }
        }

        // Scatter V_sub into thread-local va_loc and vb_loc
        for i in 0..m {
            let mu = ws.ao_indices[i];
            let sub_va_row = &ws.va_sub[i * m..(i + 1) * m];
            let sub_vb_row = &ws.vb_sub[i * m..(i + 1) * m];
            let mu_offset = mu * n;
            for j in 0..=i {
                let nu = ws.ao_indices[j];
                let va_val = sub_va_row[j];
                let vb_val = sub_vb_row[j];
                va_loc[mu_offset + nu] += va_val;
                vb_loc[mu_offset + nu] += vb_val;
                if i != j {
                    va_loc[nu * n + mu] += va_val;
                    vb_loc[nu * n + mu] += vb_val;
                }
            }
        }

        // Reset ao_to_local for next batch
        for &mu in &ws.ao_indices {
            ws.ao_to_local[mu] = usize::MAX;
        }
    }
}

/// Evaluates spin-polarized open-shell Kohn-Sham $(E_{\text{xc}}, V^{\text{xc},\alpha}, V^{\text{xc},\beta})$
/// from per-spin densities $P^\alpha, P^\beta$ (`n_ao x n_ao`). Supports both prebuilt and streaming grids.
pub fn evaluate_vxc_uks(
    basis: &BasisSet,
    grid: &MolecularGrid,
    func: XcFunctional,
    pa: &Matrix2D,
    pb: &Matrix2D,
) -> (f64, Matrix2D, Matrix2D) {
    let n = basis.n_ao;
    if n == 0 || (grid.points.is_empty() && grid.streaming.is_none()) {
        return (0.0, Matrix2D::zeros(n, n), Matrix2D::zeros(n, n));
    }

    let shells = PrecomputedAoShell::from_basis(basis);
    let pa_slice = &pa.data;
    let pb_slice = &pb.data;

    let (e_xc, va_data, vb_data) = if let Some((ref mol, radial_min)) =
        grid.streaming.as_ref().filter(|_| grid.points.is_empty())
    {
        let tasks = grid.streaming_tasks();
        if tasks.is_empty() {
            return (0.0, Matrix2D::zeros(n, n), Matrix2D::zeros(n, n));
        }
        let workers = bounded_worker_count(n, 2);
        let task_chunk_len = tasks.len().div_ceil(workers).max(1);
        tasks
            .par_chunks(task_chunk_len)
            .map(|task_slice| {
                let mut e_loc = 0.0f64;
                let mut e_comp = 0.0f64;
                let mut va_loc = vec![0.0f64; n * n];
                let mut vb_loc = vec![0.0f64; n * n];
                let mut ws = UksWorkspace::new(n, shells.len());
                let mut batch_pts: Vec<GridPoint> = Vec::with_capacity(2048);

                for &(atom_idx, rad_start, rad_end) in task_slice {
                    batch_pts.clear();
                    MolecularGrid::generate_task_points(
                        mol,
                        grid.level,
                        *radial_min,
                        atom_idx,
                        rad_start,
                        rad_end,
                        &mut batch_pts,
                    );
                    accumulate_uks_points(
                        &batch_pts,
                        n,
                        &shells,
                        pa_slice,
                        pb_slice,
                        func,
                        &mut e_loc,
                        &mut e_comp,
                        &mut va_loc,
                        &mut vb_loc,
                        &mut ws,
                    );
                }
                (e_loc, va_loc, vb_loc)
            })
            .collect::<Vec<_>>()
            .into_iter()
            .reduce(|(ea, mut va1, mut vb1), (eb, va2, vb2)| {
                for (d, s) in va1.iter_mut().zip(va2.iter()) {
                    *d += *s;
                }
                for (d, s) in vb1.iter_mut().zip(vb2.iter()) {
                    *d += *s;
                }
                (ea + eb, va1, vb1)
            })
            .expect("nonempty streaming tasks")
    } else {
        grid.points
            .par_chunks(bounded_grid_chunk_size(grid.points.len(), n, 2))
            .map(|chunk| {
                let mut e_loc = 0.0f64;
                let mut e_comp = 0.0f64;
                let mut va_loc = vec![0.0f64; n * n];
                let mut vb_loc = vec![0.0f64; n * n];
                let mut ws = UksWorkspace::new(n, shells.len());

                accumulate_uks_points(
                    chunk,
                    n,
                    &shells,
                    pa_slice,
                    pb_slice,
                    func,
                    &mut e_loc,
                    &mut e_comp,
                    &mut va_loc,
                    &mut vb_loc,
                    &mut ws,
                );
                (e_loc, va_loc, vb_loc)
            })
            .collect::<Vec<_>>()
            .into_iter()
            .reduce(|(ea, mut va1, mut vb1), (eb, va2, vb2)| {
                for (d, s) in va1.iter_mut().zip(va2.iter()) {
                    *d += *s;
                }
                for (d, s) in vb1.iter_mut().zip(vb2.iter()) {
                    *d += *s;
                }
                (ea + eb, va1, vb1)
            })
            .expect("nonempty grid")
    };

    let mut va = Matrix2D::zeros(n, n);
    let mut vb = Matrix2D::zeros(n, n);
    va.data = va_data;
    vb.data = vb_data;
    (e_xc, va, vb)
}

/// GPU-accelerated open-shell UKS exchange-correlation integration engine with telemetry.
pub struct UksVxcEngine {
    n_ao: usize,
    use_gpu: bool,
    gpu: Option<GpuVxcState>,
    rg_b: Mutex<Vec<f64>>,
    wv_b: Mutex<Vec<f64>>,
    pub gpu_kernel_invocations: AtomicUsize,
    pub gpu_fallback_invocations: AtomicUsize,
}

impl UksVxcEngine {
    pub fn new(basis: &BasisSet, grid: &MolecularGrid) -> Self {
        Self::new_with_gpu(basis, grid, false)
    }

    pub fn telemetry(&self) -> (usize, usize) {
        (
            self.gpu_kernel_invocations.load(Ordering::Relaxed),
            self.gpu_fallback_invocations.load(Ordering::Relaxed),
        )
    }

    pub fn new_with_gpu(basis: &BasisSet, grid: &MolecularGrid, use_gpu: bool) -> Self {
        let n_ao = basis.n_ao;
        if !use_gpu || n_ao == 0 || grid.points.is_empty() || grid.streaming.is_some() {
            return Self {
                n_ao,
                use_gpu,
                gpu: None,
                rg_b: Mutex::new(Vec::new()),
                wv_b: Mutex::new(Vec::new()),
                gpu_kernel_invocations: AtomicUsize::new(0),
                gpu_fallback_invocations: AtomicUsize::new(0),
            };
        }
        if calchem_cuda::is_cuda_available() {
            let shells = PrecomputedAoShell::from_basis(basis);
            let raw_chunks: Vec<&[GridPoint]> = grid.points.chunks(BATCH_SIZE).collect();
            let batch_meta: Vec<(Vec<usize>, Vec<usize>)> = raw_chunks
                .par_iter()
                .map(|sub_chunk| {
                    let mut min_c = [f64::INFINITY; 3];
                    let mut max_c = [-f64::INFINITY; 3];
                    let mut pt_idxs = Vec::with_capacity(sub_chunk.len());
                    for (local_g, gp) in sub_chunk.iter().enumerate() {
                        if gp.weight.abs() < 1e-24 {
                            continue;
                        }
                        pt_idxs.push(local_g);
                        for q in 0..3 {
                            if gp.coords[q] < min_c[q] {
                                min_c[q] = gp.coords[q];
                            }
                            if gp.coords[q] > max_c[q] {
                                max_c[q] = gp.coords[q];
                            }
                        }
                    }
                    if pt_idxs.is_empty() {
                        return (Vec::new(), pt_idxs);
                    }
                    let center = [
                        0.5 * (min_c[0] + max_c[0]),
                        0.5 * (min_c[1] + max_c[1]),
                        0.5 * (min_c[2] + max_c[2]),
                    ];
                    let r_box = {
                        let dx = max_c[0] - center[0];
                        let dy = max_c[1] - center[1];
                        let dz = max_c[2] - center[2];
                        (dx * dx + dy * dy + dz * dz).sqrt()
                    };
                    let mut cand_shell_idxs = Vec::new();
                    for (si, sh) in shells.iter().enumerate() {
                        let dx = sh.center[0] - center[0];
                        let dy = sh.center[1] - center[1];
                        let dz = sh.center[2] - center[2];
                        let d2 = dx * dx + dy * dy + dz * dz;
                        let thresh = r_box + sh.r_cutoff;
                        if d2 <= thresh * thresh {
                            cand_shell_idxs.push(si);
                        }
                    }
                    (cand_shell_idxs, pt_idxs)
                })
                .collect();

            let mut gpu_shells = Vec::with_capacity(shells.len());
            let mut gpu_prims = Vec::new();
            let mut gpu_comps = Vec::new();
            for sh in &shells {
                let prim_start = gpu_prims.len() as i32;
                for pr in &sh.prims {
                    gpu_prims.push(calchem_cuda::AoPrimGpu {
                        exponent: pr.exponent,
                        weighted_norm: pr.weighted_norm,
                    });
                }
                let comp_start = gpu_comps.len() as i32;
                for (ic, &c) in sh.comps.iter().enumerate() {
                    gpu_comps.push(calchem_cuda::AoCompGpu {
                        scale: sh.comp_scales[ic],
                        lx: c[0] as i32,
                        ly: c[1] as i32,
                        lz: c[2] as i32,
                        _pad: 0,
                    });
                }
                gpu_shells.push(calchem_cuda::AoShellGpu {
                    center: sh.center,
                    r2_cutoff: sh.r2_cutoff,
                    ao_offset: sh.ao_offset as i32,
                    n_funcs: sh.comps.len() as i32,
                    prim_start,
                    n_prims: sh.prims.len() as i32,
                    comp_start,
                    atom_index: sh.atom_index as i32,
                });
            }

            let mut gpu_pts = Vec::with_capacity(grid.points.len());
            let mut weights = Vec::with_capacity(grid.points.len());
            let mut cand_offsets = Vec::with_capacity(batch_meta.len() + 1);
            let mut cand_shells_flat = Vec::new();
            cand_offsets.push(0i32);
            let mut batch_id = 0i32;

            for (sub_chunk, (cand_sh, pt_idxs)) in raw_chunks.iter().zip(batch_meta.iter()) {
                if pt_idxs.is_empty() || cand_sh.is_empty() {
                    continue;
                }
                for &si in cand_sh {
                    cand_shells_flat.push(si as i32);
                }
                cand_offsets.push(cand_shells_flat.len() as i32);
                for &lg in pt_idxs {
                    let gp = &sub_chunk[lg];
                    gpu_pts.push(calchem_cuda::GridPtGpu {
                        x: gp.coords[0],
                        y: gp.coords[1],
                        z: gp.coords[2],
                        batch_id,
                        host_atom: gp.host_atom as i32,
                    });
                    weights.push(gp.weight);
                }
                batch_id += 1;
            }

            if !gpu_pts.is_empty() && !cand_shells_flat.is_empty() {
                if let Some(gpu_grid) = calchem_cuda::GpuVxcGrid::upload(
                    &gpu_shells,
                    &gpu_prims,
                    &gpu_comps,
                    &gpu_pts,
                    &cand_offsets,
                    &cand_shells_flat,
                    n_ao,
                ) {
                    let n_pts = weights.len();
                    return Self {
                        n_ao,
                        use_gpu,
                        gpu: Some(GpuVxcState {
                            grid: gpu_grid,
                            weights,
                            weights_resident: false,
                            rho_grad: Mutex::new(vec![0.0f64; n_pts * 4]),
                            wv: Mutex::new(vec![0.0f64; n_pts * 4]),
                        }),
                        rg_b: Mutex::new(vec![0.0f64; n_pts * 4]),
                        wv_b: Mutex::new(vec![0.0f64; n_pts * 4]),
                        gpu_kernel_invocations: AtomicUsize::new(0),
                        gpu_fallback_invocations: AtomicUsize::new(0),
                    };
                }
            }
        }

        Self {
            n_ao,
            use_gpu,
            gpu: None,
            rg_b: Mutex::new(Vec::new()),
            wv_b: Mutex::new(Vec::new()),
            gpu_kernel_invocations: AtomicUsize::new(0),
            gpu_fallback_invocations: AtomicUsize::new(0),
        }
    }

    pub fn evaluate(
        &self,
        basis: &BasisSet,
        grid: &MolecularGrid,
        func: XcFunctional,
        pa: &Matrix2D,
        pb: &Matrix2D,
    ) -> (f64, Matrix2D, Matrix2D) {
        let n = self.n_ao;
        let is_mgga = func.is_meta_gga();
        if let Some(ref gpu_state) = self.gpu {
            let mut rg_a = gpu_state.rho_grad.lock().unwrap();
            let mut rg_b = self.rg_b.lock().unwrap();
            let mut wv_a = gpu_state.wv.lock().unwrap();
            let mut wv_b = self.wv_b.lock().unwrap();
            let n_pts = gpu_state.weights.len();
            let mut tau_a = if is_mgga { vec![0.0f64; n_pts] } else { Vec::new() };
            let mut tau_b = if is_mgga { vec![0.0f64; n_pts] } else { Vec::new() };
            let rho_ok = if is_mgga {
                gpu_state.grid.eval_rho_grad_tau(&pa.data, &mut rg_a, &mut tau_a)
                    && gpu_state.grid.eval_rho_grad_tau(&pb.data, &mut rg_b, &mut tau_b)
            } else {
                gpu_state.grid.eval_rho_grad(&pa.data, &mut rg_a)
                    && gpu_state.grid.eval_rho_grad(&pb.data, &mut rg_b)
            };
            if rho_ok {
                self.gpu_kernel_invocations.fetch_add(2, Ordering::Relaxed);
                wv_a.fill(0.0);
                wv_b.fill(0.0);
                let mut wvt_a = if is_mgga { vec![0.0f64; n_pts] } else { Vec::new() };
                let mut wvt_b = if is_mgga { vec![0.0f64; n_pts] } else { Vec::new() };
                let workers = rayon::current_num_threads().max(1);
                let pt_chunk = n_pts.div_ceil(workers).max(1024);
                let e_xc: f64 = if is_mgga {
                    wv_a.par_chunks_mut(pt_chunk * 4)
                        .zip(wv_b.par_chunks_mut(pt_chunk * 4))
                        .zip(wvt_a.par_chunks_mut(pt_chunk))
                        .zip(wvt_b.par_chunks_mut(pt_chunk))
                        .zip(rg_a.par_chunks(pt_chunk * 4))
                        .zip(rg_b.par_chunks(pt_chunk * 4))
                        .zip(tau_a.par_chunks(pt_chunk))
                        .zip(tau_b.par_chunks(pt_chunk))
                        .zip(gpu_state.weights.par_chunks(pt_chunk))
                        .map(|((((((((wa_ch, wb_ch), wta_ch), wtb_ch), ra_ch), rb_ch), ta_ch), tb_ch), w_ch)| {
                            let mut e_loc = 0.0f64;
                            let mut e_comp = 0.0f64;
                            for g in 0..w_ch.len() {
                                let o = g * 4;
                                let ra = ra_ch[o].max(0.0);
                                let rb = rb_ch[o].max(0.0);
                                if ra + rb < DENSITY_SCREEN {
                                    continue;
                                }
                                let w = w_ch[g];
                                let gax = ra_ch[o + 1];
                                let gay = ra_ch[o + 2];
                                let gaz = ra_ch[o + 3];
                                let gbx = rb_ch[o + 1];
                                let gby = rb_ch[o + 2];
                                let gbz = rb_ch[o + 3];
                                let gaa = gax * gax + gay * gay + gaz * gaz;
                                let gab = gax * gbx + gay * gby + gaz * gbz;
                                let gbb = gbx * gbx + gby * gby + gbz * gbz;
                                let out = eval_mgga_spin_derivs1(
                                    func,
                                    ra,
                                    rb,
                                    gaa,
                                    gab,
                                    gbb,
                                    ta_ch[g].max(0.0),
                                    tb_ch[g].max(0.0),
                                );

                                let term = w * out.f_xc - e_comp;
                                let next = e_loc + term;
                                e_comp = (next - e_loc) - term;
                                e_loc = next;

                                wa_ch[o] = 0.5 * w * out.v_rho_a;
                                wb_ch[o] = 0.5 * w * out.v_rho_b;
                                wa_ch[o + 1] = w * (2.0 * out.v_gamma_aa * gax + out.v_gamma_ab * gbx);
                                wa_ch[o + 2] = w * (2.0 * out.v_gamma_aa * gay + out.v_gamma_ab * gby);
                                wa_ch[o + 3] = w * (2.0 * out.v_gamma_aa * gaz + out.v_gamma_ab * gbz);
                                wb_ch[o + 1] = w * (2.0 * out.v_gamma_bb * gbx + out.v_gamma_ab * gax);
                                wb_ch[o + 2] = w * (2.0 * out.v_gamma_bb * gby + out.v_gamma_ab * gay);
                                wb_ch[o + 3] = w * (2.0 * out.v_gamma_bb * gbz + out.v_gamma_ab * gaz);
                                wta_ch[g] = 0.5 * w * out.v_tau_a;
                                wtb_ch[g] = 0.5 * w * out.v_tau_b;
                            }
                            e_loc
                        })
                        .sum()
                } else {
                    wv_a.par_chunks_mut(pt_chunk * 4)
                        .zip(wv_b.par_chunks_mut(pt_chunk * 4))
                        .zip(rg_a.par_chunks(pt_chunk * 4))
                        .zip(rg_b.par_chunks(pt_chunk * 4))
                        .zip(gpu_state.weights.par_chunks(pt_chunk))
                        .map(|((((wa_ch, wb_ch), ra_ch), rb_ch), w_ch)| {
                            let mut e_loc = 0.0f64;
                            let mut e_comp = 0.0f64;
                            for g in 0..w_ch.len() {
                                let o = g * 4;
                                let ra = ra_ch[o].max(0.0);
                                let rb = rb_ch[o].max(0.0);
                                if ra + rb < DENSITY_SCREEN {
                                    continue;
                                }
                                let w = w_ch[g];
                                let gax = ra_ch[o + 1];
                                let gay = ra_ch[o + 2];
                                let gaz = ra_ch[o + 3];
                                let gbx = rb_ch[o + 1];
                                let gby = rb_ch[o + 2];
                                let gbz = rb_ch[o + 3];
                                let gaa = gax * gax + gay * gay + gaz * gaz;
                                let gab = gax * gbx + gay * gby + gaz * gbz;
                                let gbb = gbx * gbx + gby * gby + gbz * gbz;
                                let out = eval_xc_spin(func, ra, rb, gaa, gab, gbb);

                                let term = w * out.f_xc - e_comp;
                                let next = e_loc + term;
                                e_comp = (next - e_loc) - term;
                                e_loc = next;

                                wa_ch[o] = 0.5 * w * out.v_rho_a;
                                wb_ch[o] = 0.5 * w * out.v_rho_b;
                                wa_ch[o + 1] = w * (2.0 * out.v_gamma_aa * gax + out.v_gamma_ab * gbx);
                                wa_ch[o + 2] = w * (2.0 * out.v_gamma_aa * gay + out.v_gamma_ab * gby);
                                wa_ch[o + 3] = w * (2.0 * out.v_gamma_aa * gaz + out.v_gamma_ab * gbz);
                                wb_ch[o + 1] = w * (2.0 * out.v_gamma_bb * gbx + out.v_gamma_ab * gax);
                                wb_ch[o + 2] = w * (2.0 * out.v_gamma_bb * gby + out.v_gamma_ab * gay);
                                wb_ch[o + 3] = w * (2.0 * out.v_gamma_bb * gbz + out.v_gamma_ab * gaz);
                            }
                            e_loc
                        })
                        .sum()
                };

                let mut va_lower = vec![0.0f64; n * n];
                let mut vb_lower = vec![0.0f64; n * n];
                let acc_ok = if is_mgga {
                    gpu_state.grid.accumulate_vxc_tau(&wv_a, &wvt_a, &mut va_lower)
                        && gpu_state.grid.accumulate_vxc_tau(&wv_b, &wvt_b, &mut vb_lower)
                } else {
                    gpu_state.grid.accumulate_vxc(&wv_a, &mut va_lower)
                        && gpu_state.grid.accumulate_vxc(&wv_b, &mut vb_lower)
                };
                if acc_ok {
                    self.gpu_kernel_invocations.fetch_add(2, Ordering::Relaxed);
                    let mut va = Matrix2D {
                        rows: n,
                        cols: n,
                        data: va_lower,
                    };
                    let mut vb = Matrix2D {
                        rows: n,
                        cols: n,
                        data: vb_lower,
                    };
                    for i in 0..n {
                        for j in 0..i {
                            va.data[j * n + i] = va.data[i * n + j];
                            vb.data[j * n + i] = vb.data[i * n + j];
                        }
                    }
                    return (e_xc, va, vb);
                } else {
                    self.gpu_fallback_invocations.fetch_add(1, Ordering::Relaxed);
                }
            } else {
                self.gpu_fallback_invocations.fetch_add(1, Ordering::Relaxed);
            }
        } else if self.use_gpu && n > 0 && (!grid.points.is_empty() || grid.streaming.is_some()) {
            self.gpu_fallback_invocations.fetch_add(1, Ordering::Relaxed);
        }

        evaluate_vxc_uks(basis, grid, func, pa, pb)
    }
}

#[allow(clippy::too_many_arguments)]
/// Evaluates the exact analytical nuclear gradient $\left.\frac{\partial E_{\text{xc}}}{\partial \mathbf{R}_A}\right|_{P^\alpha, P^\beta}$
/// in Eh/Bohr for both closed-shell (`pa = pb = 0.5 * P_total`) and open-shell (`pa, pb`) Kohn-Sham DFT.
pub fn xc_nuclear_gradient(
    mol: &Molecule,
    basis: &BasisSet,
    grid: &MolecularGrid,
    func: XcFunctional,
    pa: &Matrix2D,
    pb: &Matrix2D,
) -> Vec<[f64; 3]> {
    xc_nuclear_gradient_with_gpu(mol, basis, grid, func, pa, pb, false).0
}

struct XcGradBatchWs {
    coords: Vec<[f64; 3]>,
    raw_weights: Vec<f64>,
    weights: Vec<f64>,
    host_atoms: Vec<usize>,
    ao_indices: Vec<usize>,
    ao_atoms: Vec<usize>,
    ao_4b: Vec<f64>,
    hxx: Vec<f64>,
    hxy: Vec<f64>,
    hxz: Vec<f64>,
    hyy: Vec<f64>,
    hyz: Vec<f64>,
    hzz: Vec<f64>,
    pa_sub: Vec<f64>,
    pb_sub: Vec<f64>,
    ta_4b: Vec<f64>,
    tb_4b: Vec<f64>,
}

impl XcGradBatchWs {
    fn with_capacity(max_pts: usize) -> Self {
        Self {
            coords: Vec::with_capacity(max_pts),
            raw_weights: Vec::with_capacity(max_pts),
            weights: Vec::with_capacity(max_pts),
            host_atoms: Vec::with_capacity(max_pts),
            ao_indices: Vec::new(),
            ao_atoms: Vec::new(),
            ao_4b: Vec::new(),
            hxx: Vec::new(),
            hxy: Vec::new(),
            hxz: Vec::new(),
            hyy: Vec::new(),
            hyz: Vec::new(),
            hzz: Vec::new(),
            pa_sub: Vec::new(),
            pb_sub: Vec::new(),
            ta_4b: Vec::new(),
            tb_4b: Vec::new(),
        }
    }

    fn clear_points(&mut self) {
        self.coords.clear();
        self.raw_weights.clear();
        self.weights.clear();
        self.host_atoms.clear();
    }

    fn push_point(&mut self, gp: &GridPoint) {
        if gp.raw_weight.abs() >= 1e-24 {
            self.coords.push(gp.coords);
            self.raw_weights.push(gp.raw_weight);
            self.weights.push(gp.weight);
            self.host_atoms.push(gp.host_atom);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn accumulate_xc_grad_batch_blas3<'a>(
    mol: &Molecule,
    n: usize,
    shells: &'a [PrecomputedAoShell],
    pa_slice: &[f64],
    pb_slice: &[f64],
    is_closed_shell: bool,
    func: XcFunctional,
    local_grad: &mut [[f64; 3]],
    ws: &mut XcGradBatchWs,
    cand_shells: &mut Vec<&'a PrecomputedAoShell>,
) {
    let b = ws.coords.len();
    if b == 0 {
        return;
    }
    debug_assert!(b <= BATCH_SIZE);

    let mut min_c = [f64::INFINITY; 3];
    let mut max_c = [-f64::INFINITY; 3];
    for c in &ws.coords[..b] {
        for q in 0..3 {
            if c[q] < min_c[q] {
                min_c[q] = c[q];
            }
            if c[q] > max_c[q] {
                max_c[q] = c[q];
            }
        }
    }
    let center = [
        0.5 * (min_c[0] + max_c[0]),
        0.5 * (min_c[1] + max_c[1]),
        0.5 * (min_c[2] + max_c[2]),
    ];
    let r_box = {
        let dx = max_c[0] - center[0];
        let dy = max_c[1] - center[1];
        let dz = max_c[2] - center[2];
        (dx * dx + dy * dy + dz * dz).sqrt()
    };

    cand_shells.clear();
    ws.ao_indices.clear();
    ws.ao_atoms.clear();
    for sh in shells {
        let dx = sh.center[0] - center[0];
        let dy = sh.center[1] - center[1];
        let dz = sh.center[2] - center[2];
        let d2 = dx * dx + dy * dy + dz * dz;
        let thresh = r_box + sh.r_cutoff;
        if d2 <= thresh * thresh {
            cand_shells.push(sh);
            let nf = sh.n_functions();
            for ic in 0..nf {
                ws.ao_indices.push(sh.ao_offset + ic);
                ws.ao_atoms.push(sh.atom_index);
            }
        }
    }
    let m = ws.ao_indices.len();
    if m == 0 {
        return;
    }

    let mb = m * b;
    let stride4 = 4 * b;
    let m4b = m * stride4;
    let mm = m * m;
    if ws.ao_4b.len() < m4b {
        ws.ao_4b.resize(m4b, 0.0);
        ws.ta_4b.resize(m4b, 0.0);
    }
    if ws.hxx.len() < mb {
        ws.hxx.resize(mb, 0.0);
        ws.hxy.resize(mb, 0.0);
        ws.hxz.resize(mb, 0.0);
        ws.hyy.resize(mb, 0.0);
        ws.hyz.resize(mb, 0.0);
        ws.hzz.resize(mb, 0.0);
    }
    if ws.pa_sub.len() < mm {
        ws.pa_sub.resize(mm, 0.0);
    }
    if !is_closed_shell {
        if ws.pb_sub.len() < mm {
            ws.pb_sub.resize(mm, 0.0);
        }
        if ws.tb_4b.len() < m4b {
            ws.tb_4b.resize(m4b, 0.0);
        }
    }

    eval_shells_hess_batch_into(
        cand_shells,
        &ws.coords[..b],
        &mut ws.ao_4b[..m4b],
        &mut ws.hxx[..mb],
        &mut ws.hxy[..mb],
        &mut ws.hxz[..mb],
        &mut ws.hyy[..mb],
        &mut ws.hyz[..mb],
        &mut ws.hzz[..mb],
    );

    if is_closed_shell {
        for (r, &mu) in ws.ao_indices.iter().enumerate() {
            let p_row = &pa_slice[mu * n..(mu + 1) * n];
            let dst_row = &mut ws.pa_sub[r * m..(r + 1) * m];
            for (c, &nu) in ws.ao_indices.iter().enumerate() {
                dst_row[c] = p_row[nu];
            }
        }
        calchem_tensor::gemm_nn_into(m, stride4, m, &ws.pa_sub[..mm], &ws.ao_4b[..m4b], &mut ws.ta_4b[..m4b]);
    } else {
        for (r, &mu) in ws.ao_indices.iter().enumerate() {
            let pa_row = &pa_slice[mu * n..(mu + 1) * n];
            let pb_row = &pb_slice[mu * n..(mu + 1) * n];
            let da_row = &mut ws.pa_sub[r * m..(r + 1) * m];
            let db_row = &mut ws.pb_sub[r * m..(r + 1) * m];
            for (c, &nu) in ws.ao_indices.iter().enumerate() {
                da_row[c] = pa_row[nu];
                db_row[c] = pb_row[nu];
            }
        }
        calchem_tensor::gemm_nn_into(m, stride4, m, &ws.pa_sub[..mm], &ws.ao_4b[..m4b], &mut ws.ta_4b[..m4b]);
        calchem_tensor::gemm_nn_into(m, stride4, m, &ws.pb_sub[..mm], &ws.ao_4b[..m4b], &mut ws.tb_4b[..m4b]);
    }

    let mut rho_a = [0.0f64; BATCH_SIZE];
    let mut gax = [0.0f64; BATCH_SIZE];
    let mut gay = [0.0f64; BATCH_SIZE];
    let mut gaz = [0.0f64; BATCH_SIZE];
    for r in 0..m {
        let a_off = r * stride4;
        let phi_r = &ws.ao_4b[a_off..a_off + b];
        let gx_r = &ws.ao_4b[a_off + b..a_off + 2 * b];
        let gy_r = &ws.ao_4b[a_off + 2 * b..a_off + 3 * b];
        let gz_r = &ws.ao_4b[a_off + 3 * b..a_off + 4 * b];
        let sa_r = &ws.ta_4b[a_off..a_off + b];
        for g in 0..b {
            let s = sa_r[g];
            rho_a[g] += phi_r[g] * s;
            gax[g] += 2.0 * gx_r[g] * s;
            gay[g] += 2.0 * gy_r[g] * s;
            gaz[g] += 2.0 * gz_r[g] * s;
        }
    }

    let (mut rho_b, mut gbx, mut gby, mut gbz) = if is_closed_shell {
        (rho_a, gax, gay, gaz)
    } else {
        ([0.0f64; BATCH_SIZE], [0.0f64; BATCH_SIZE], [0.0f64; BATCH_SIZE], [0.0f64; BATCH_SIZE])
    };
    if !is_closed_shell {
        for r in 0..m {
            let a_off = r * stride4;
            let phi_r = &ws.ao_4b[a_off..a_off + b];
            let gx_r = &ws.ao_4b[a_off + b..a_off + 2 * b];
            let gy_r = &ws.ao_4b[a_off + 2 * b..a_off + 3 * b];
            let gz_r = &ws.ao_4b[a_off + 3 * b..a_off + 4 * b];
            let sb_r = &ws.tb_4b[a_off..a_off + b];
            for g in 0..b {
                let s = sb_r[g];
                rho_b[g] += phi_r[g] * s;
                gbx[g] += 2.0 * gx_r[g] * s;
                gby[g] += 2.0 * gy_r[g] * s;
                gbz[g] += 2.0 * gz_r[g] * s;
            }
        }
    }

    let is_mgga = func.is_meta_gga();
    let mut tau_a = [0.0f64; BATCH_SIZE];
    let mut tau_b = [0.0f64; BATCH_SIZE];
    if is_mgga {
        for r in 0..m {
            let a_off = r * stride4;
            let gx_r = &ws.ao_4b[a_off + b..a_off + 2 * b];
            let gy_r = &ws.ao_4b[a_off + 2 * b..a_off + 3 * b];
            let gz_r = &ws.ao_4b[a_off + 3 * b..a_off + 4 * b];
            let gpax_r = &ws.ta_4b[a_off + b..a_off + 2 * b];
            let gpay_r = &ws.ta_4b[a_off + 2 * b..a_off + 3 * b];
            let gpaz_r = &ws.ta_4b[a_off + 3 * b..a_off + 4 * b];
            for g in 0..b {
                tau_a[g] += 0.5 * (gx_r[g] * gpax_r[g] + gy_r[g] * gpay_r[g] + gz_r[g] * gpaz_r[g]);
            }
        }
        if is_closed_shell {
            tau_b = tau_a;
        } else {
            for r in 0..m {
                let a_off = r * stride4;
                let gx_r = &ws.ao_4b[a_off + b..a_off + 2 * b];
                let gy_r = &ws.ao_4b[a_off + 2 * b..a_off + 3 * b];
                let gz_r = &ws.ao_4b[a_off + 3 * b..a_off + 4 * b];
                let gpbx_r = &ws.tb_4b[a_off + b..a_off + 2 * b];
                let gpby_r = &ws.tb_4b[a_off + 2 * b..a_off + 3 * b];
                let gpbz_r = &ws.tb_4b[a_off + 3 * b..a_off + 4 * b];
                for g in 0..b {
                    tau_b[g] +=
                        0.5 * (gx_r[g] * gpbx_r[g] + gy_r[g] * gpby_r[g] + gz_r[g] * gpbz_r[g]);
                }
            }
        }
    }

    let mut active_pt = [false; BATCH_SIZE];
    let mut f_xc_pts = [0.0f64; BATCH_SIZE];
    let mut w_vra = [0.0f64; BATCH_SIZE];
    let mut w_uax = [0.0f64; BATCH_SIZE];
    let mut w_uay = [0.0f64; BATCH_SIZE];
    let mut w_uaz = [0.0f64; BATCH_SIZE];
    let mut w_vtau_a = [0.0f64; BATCH_SIZE];
    let mut w_vrb = [0.0f64; BATCH_SIZE];
    let mut w_ubx = [0.0f64; BATCH_SIZE];
    let mut w_uby = [0.0f64; BATCH_SIZE];
    let mut w_ubz = [0.0f64; BATCH_SIZE];
    let mut w_vtau_b = [0.0f64; BATCH_SIZE];

    let mut any_weight = false;
    let mut any_active = false;
    for g in 0..b {
        let ra = rho_a[g].max(0.0);
        let rb = rho_b[g].max(0.0);
        if ra + rb < DENSITY_SCREEN {
            continue;
        }
        any_active = true;
        active_pt[g] = true;
        let gaa = gax[g] * gax[g] + gay[g] * gay[g] + gaz[g] * gaz[g];
        let gab = gax[g] * gbx[g] + gay[g] * gby[g] + gaz[g] * gbz[g];
        let gbb = gbx[g] * gbx[g] + gby[g] * gby[g] + gbz[g] * gbz[g];
        let out = if is_mgga {
            if is_closed_shell {
                eval_mgga_rks_derivs1(func, ra, gaa, tau_a[g].max(0.0))
            } else {
                eval_mgga_spin_derivs1(
                    func,
                    ra,
                    rb,
                    gaa,
                    gab,
                    gbb,
                    tau_a[g].max(0.0),
                    tau_b[g].max(0.0),
                )
            }
        } else {
            eval_xc_spin(func, ra, rb, gaa, gab, gbb)
        };
        f_xc_pts[g] = out.f_xc;

        let w = ws.weights[g];
        if w.abs() > 1e-24 {
            any_weight = true;
            if is_closed_shell {
                let c = -4.0 * w;
                let ua_fac = 2.0 * out.v_gamma_aa + out.v_gamma_ab;
                w_vra[g] = c * out.v_rho_a;
                w_uax[g] = c * ua_fac * gax[g];
                w_uay[g] = c * ua_fac * gay[g];
                w_uaz[g] = c * ua_fac * gaz[g];
                w_vtau_a[g] = if is_mgga { -2.0 * w * out.v_tau_a } else { 0.0 };
            } else {
                let c = -2.0 * w;
                let ua_x = 2.0 * out.v_gamma_aa * gax[g] + out.v_gamma_ab * gbx[g];
                let ua_y = 2.0 * out.v_gamma_aa * gay[g] + out.v_gamma_ab * gby[g];
                let ua_z = 2.0 * out.v_gamma_aa * gaz[g] + out.v_gamma_ab * gbz[g];
                let ub_x = 2.0 * out.v_gamma_bb * gbx[g] + out.v_gamma_ab * gax[g];
                let ub_y = 2.0 * out.v_gamma_bb * gby[g] + out.v_gamma_ab * gay[g];
                let ub_z = 2.0 * out.v_gamma_bb * gbz[g] + out.v_gamma_ab * gaz[g];
                w_vra[g] = c * out.v_rho_a;
                w_uax[g] = c * ua_x;
                w_uay[g] = c * ua_y;
                w_uaz[g] = c * ua_z;
                w_vtau_a[g] = if is_mgga { -w * out.v_tau_a } else { 0.0 };
                w_vrb[g] = c * out.v_rho_b;
                w_ubx[g] = c * ub_x;
                w_uby[g] = c * ub_y;
                w_ubz[g] = c * ub_z;
                w_vtau_b[g] = if is_mgga { -w * out.v_tau_b } else { 0.0 };
            }
        }
    }

    if !any_active {
        return;
    }

    let mut sum_fx = [0.0f64; BATCH_SIZE];
    let mut sum_fy = [0.0f64; BATCH_SIZE];
    let mut sum_fz = [0.0f64; BATCH_SIZE];

    if any_weight {
        for r in 0..m {
            let row_atom = ws.ao_atoms[r];
            let a_off = r * stride4;
            let h_off = r * b;
            let gx_r = &ws.ao_4b[a_off + b..a_off + 2 * b];
            let gy_r = &ws.ao_4b[a_off + 2 * b..a_off + 3 * b];
            let gz_r = &ws.ao_4b[a_off + 3 * b..a_off + 4 * b];
            let hxx_r = &ws.hxx[h_off..h_off + b];
            let hxy_r = &ws.hxy[h_off..h_off + b];
            let hxz_r = &ws.hxz[h_off..h_off + b];
            let hyy_r = &ws.hyy[h_off..h_off + b];
            let hyz_r = &ws.hyz[h_off..h_off + b];
            let hzz_r = &ws.hzz[h_off..h_off + b];
            let sa_r = &ws.ta_4b[a_off..a_off + b];
            let gpax_r = &ws.ta_4b[a_off + b..a_off + 2 * b];
            let gpay_r = &ws.ta_4b[a_off + 2 * b..a_off + 3 * b];
            let gpaz_r = &ws.ta_4b[a_off + 3 * b..a_off + 4 * b];

            let mut fx_row = 0.0f64;
            let mut fy_row = 0.0f64;
            let mut fz_row = 0.0f64;

            if is_closed_shell {
                for g in 0..b {
                    let gx = gx_r[g];
                    let gy = gy_r[g];
                    let gz = gz_r[g];
                    let hxx = hxx_r[g];
                    let hxy = hxy_r[g];
                    let hxz = hxz_r[g];
                    let hyy = hyy_r[g];
                    let hyz = hyz_r[g];
                    let hzz = hzz_r[g];
                    let sa = sa_r[g];
                    let vr = w_vra[g];
                    let ux = w_uax[g];
                    let uy = w_uay[g];
                    let uz = w_uaz[g];
                    let gpax = gpax_r[g];
                    let gpay = gpay_r[g];
                    let gpaz = gpaz_r[g];
                    let u_gpa = ux * gpax + uy * gpay + uz * gpaz;
                    let vta = w_vtau_a[g];
                    let fx = (vr * gx + ux * hxx + uy * hxy + uz * hxz) * sa
                        + gx * u_gpa
                        + vta * (hxx * gpax + hxy * gpay + hxz * gpaz);
                    let fy = (vr * gy + ux * hxy + uy * hyy + uz * hyz) * sa
                        + gy * u_gpa
                        + vta * (hxy * gpax + hyy * gpay + hyz * gpaz);
                    let fz = (vr * gz + ux * hxz + uy * hyz + uz * hzz) * sa
                        + gz * u_gpa
                        + vta * (hxz * gpax + hyz * gpay + hzz * gpaz);
                    fx_row += fx;
                    fy_row += fy;
                    fz_row += fz;
                    sum_fx[g] += fx;
                    sum_fy[g] += fy;
                    sum_fz[g] += fz;
                }
            } else {
                let sb_r = &ws.tb_4b[a_off..a_off + b];
                let gpbx_r = &ws.tb_4b[a_off + b..a_off + 2 * b];
                let gpby_r = &ws.tb_4b[a_off + 2 * b..a_off + 3 * b];
                let gpbz_r = &ws.tb_4b[a_off + 3 * b..a_off + 4 * b];
                for g in 0..b {
                    let gx = gx_r[g];
                    let gy = gy_r[g];
                    let gz = gz_r[g];
                    let hxx = hxx_r[g];
                    let hxy = hxy_r[g];
                    let hxz = hxz_r[g];
                    let hyy = hyy_r[g];
                    let hyz = hyz_r[g];
                    let hzz = hzz_r[g];
                    let sa = sa_r[g];
                    let sb = sb_r[g];
                    let vra = w_vra[g];
                    let uax = w_uax[g];
                    let uay = w_uay[g];
                    let uaz = w_uaz[g];
                    let vrb = w_vrb[g];
                    let ubx = w_ubx[g];
                    let uby = w_uby[g];
                    let ubz = w_ubz[g];
                    let gpax = gpax_r[g];
                    let gpay = gpay_r[g];
                    let gpaz = gpaz_r[g];
                    let gpbx = gpbx_r[g];
                    let gpby = gpby_r[g];
                    let gpbz = gpbz_r[g];
                    let ua_gpa = uax * gpax + uay * gpay + uaz * gpaz;
                    let ub_gpb = ubx * gpbx + uby * gpby + ubz * gpbz;
                    let vta = w_vtau_a[g];
                    let vtb = w_vtau_b[g];
                    let fx = (vra * gx + uax * hxx + uay * hxy + uaz * hxz) * sa
                        + gx * ua_gpa
                        + (vrb * gx + ubx * hxx + uby * hxy + ubz * hxz) * sb
                        + gx * ub_gpb
                        + vta * (hxx * gpax + hxy * gpay + hxz * gpaz)
                        + vtb * (hxx * gpbx + hxy * gpby + hxz * gpbz);
                    let fy = (vra * gy + uax * hxy + uay * hyy + uaz * hyz) * sa
                        + gy * ua_gpa
                        + (vrb * gy + ubx * hxy + uby * hyy + ubz * hyz) * sb
                        + gy * ub_gpb
                        + vta * (hxy * gpax + hyy * gpay + hyz * gpaz)
                        + vtb * (hxy * gpbx + hyy * gpby + hyz * gpbz);
                    let fz = (vra * gz + uax * hxz + uay * hyz + uaz * hzz) * sa
                        + gz * ua_gpa
                        + (vrb * gz + ubx * hxz + uby * hyz + ubz * hzz) * sb
                        + gz * ub_gpb
                        + vta * (hxz * gpax + hyz * gpay + hzz * gpaz)
                        + vtb * (hxz * gpbx + hyz * gpby + hzz * gpbz);
                    fx_row += fx;
                    fy_row += fy;
                    fz_row += fz;
                    sum_fx[g] += fx;
                    sum_fy[g] += fy;
                    sum_fz[g] += fz;
                }
            }

            local_grad[row_atom][0] += fx_row;
            local_grad[row_atom][1] += fy_row;
            local_grad[row_atom][2] += fz_row;
        }
    }

    for g in 0..b {
        if !active_pt[g] {
            continue;
        }
        let ha = ws.host_atoms[g];
        if any_weight {
            local_grad[ha][0] -= sum_fx[g];
            local_grad[ha][1] -= sum_fy[g];
            local_grad[ha][2] -= sum_fz[g];
        }
        becke_weight_nuclear_gradient(
            mol,
            ha,
            ws.coords[g],
            ws.raw_weights[g],
            local_grad,
            f_xc_pts[g],
        );
    }
}

fn xc_nuclear_gradient_cpu(
    mol: &Molecule,
    basis: &BasisSet,
    grid: &MolecularGrid,
    func: XcFunctional,
    pa: &Matrix2D,
    pb: &Matrix2D,
) -> Vec<[f64; 3]> {
    let n_atoms = mol.atoms.len();
    let n = basis.n_ao;
    if n_atoms <= 1 || n == 0 || (grid.points.is_empty() && grid.streaming.is_none()) {
        return vec![[0.0; 3]; n_atoms];
    }

    let shells = PrecomputedAoShell::from_basis(basis);
    let pa_slice = &pa.data;
    let pb_slice = &pb.data;
    let is_closed_shell = pa_slice == pb_slice;

    if let Some((_, radial_min)) = grid.streaming {
        if grid.points.is_empty() {
            let tasks = grid.streaming_tasks();
            return tasks
                .into_par_iter()
                .fold(
                    || {
                        (
                            vec![[0.0f64; 3]; n_atoms],
                            Vec::with_capacity(2048),
                            XcGradBatchWs::with_capacity(BATCH_SIZE),
                            Vec::with_capacity(shells.len()),
                        )
                    },
                    |(mut local_grad, mut batch_pts, mut ws, mut cand_shells),
                     (atom_idx, rad_start, rad_end)| {
                        batch_pts.clear();
                        MolecularGrid::generate_task_points(
                            mol,
                            grid.level,
                            radial_min,
                            atom_idx,
                            rad_start,
                            rad_end,
                            &mut batch_pts,
                        );
                        for sub in batch_pts.chunks(BATCH_SIZE) {
                            ws.clear_points();
                            for gp in sub {
                                ws.push_point(gp);
                            }
                            accumulate_xc_grad_batch_blas3(
                                mol,
                                n,
                                &shells,
                                pa_slice,
                                pb_slice,
                                is_closed_shell,
                                func,
                                &mut local_grad,
                                &mut ws,
                                &mut cand_shells,
                            );
                        }
                        (local_grad, batch_pts, ws, cand_shells)
                    },
                )
                .map(|(local_grad, _, _, _)| local_grad)
                .reduce(
                    || vec![[0.0f64; 3]; n_atoms],
                    |mut ga, gb| {
                        for i in 0..n_atoms {
                            for q in 0..3 {
                                ga[i][q] += gb[i][q];
                            }
                        }
                        ga
                    },
                );
        }
    }

    let mut g_min = [f64::INFINITY; 3];
    let mut g_max = [-f64::INFINITY; 3];
    let mut active_indices = Vec::with_capacity(grid.points.len());
    for (orig_g, gp) in grid.points.iter().enumerate() {
        if gp.raw_weight.abs() < 1e-24 {
            continue;
        }
        active_indices.push(orig_g);
        for q in 0..3 {
            if gp.coords[q] < g_min[q] {
                g_min[q] = gp.coords[q];
            }
            if gp.coords[q] > g_max[q] {
                g_max[q] = gp.coords[q];
            }
        }
    }
    if active_indices.is_empty() {
        return vec![[0.0; 3]; n_atoms];
    }
    let inv_span = std::array::from_fn(|q| {
        let span = g_max[q] - g_min[q];
        if span > 1e-12 {
            1023.0 / span
        } else {
            0.0
        }
    });
    let mut keyed: Vec<(u32, usize)> = active_indices
        .into_iter()
        .map(|orig_g| (morton_key_3d(grid.points[orig_g].coords, g_min, inv_span), orig_g))
        .collect();
    keyed.sort_unstable_by_key(|&(k, idx)| (k, idx));
    let sorted_indices: Vec<usize> = keyed.into_iter().map(|(_, idx)| idx).collect();

    sorted_indices
        .par_chunks(BATCH_SIZE)
        .fold(
            || {
                (
                    vec![[0.0f64; 3]; n_atoms],
                    XcGradBatchWs::with_capacity(BATCH_SIZE),
                    Vec::with_capacity(shells.len()),
                )
            },
            |(mut local_grad, mut ws, mut cand_shells), pt_idxs| {
                ws.clear_points();
                for &idx in pt_idxs {
                    ws.push_point(&grid.points[idx]);
                }
                accumulate_xc_grad_batch_blas3(
                    mol,
                    n,
                    &shells,
                    pa_slice,
                    pb_slice,
                    is_closed_shell,
                    func,
                    &mut local_grad,
                    &mut ws,
                    &mut cand_shells,
                );
                (local_grad, ws, cand_shells)
            },
        )
        .map(|(local_grad, _, _)| local_grad)
        .reduce(
            || vec![[0.0f64; 3]; n_atoms],
            |mut ga, gb| {
                for i in 0..n_atoms {
                    for q in 0..3 {
                        ga[i][q] += gb[i][q];
                    }
                }
                ga
            },
        )
}

/// Evaluates the exact analytical XC nuclear gradient with optional CUDA GPU acceleration,
/// returning `(grad, gpu_kernel_invocations, gpu_fallback_invocations)`.
pub fn xc_nuclear_gradient_with_gpu(
    mol: &Molecule,
    basis: &BasisSet,
    grid: &MolecularGrid,
    func: XcFunctional,
    pa: &Matrix2D,
    pb: &Matrix2D,
    use_gpu: bool,
) -> (Vec<[f64; 3]>, usize, usize) {
    let n_atoms = mol.atoms.len();
    let n = basis.n_ao;
    if n_atoms <= 1 || n == 0 || (grid.points.is_empty() && grid.streaming.is_none()) {
        return (vec![[0.0; 3]; n_atoms], 0, 0);
    }
    if !use_gpu {
        return (xc_nuclear_gradient_cpu(mol, basis, grid, func, pa, pb), 0, 0);
    }
    if grid.streaming.is_some() || grid.points.is_empty() || !calchem_cuda::is_cuda_available() {
        return (xc_nuclear_gradient_cpu(mol, basis, grid, func, pa, pb), 0, 1);
    }

    let shells = PrecomputedAoShell::from_basis(basis);
    let raw_chunks: Vec<&[GridPoint]> = grid.points.chunks(BATCH_SIZE).collect();
    let batch_meta: Vec<(Vec<usize>, Vec<usize>)> = raw_chunks
        .par_iter()
        .map(|sub_chunk| {
            let mut min_c = [f64::INFINITY; 3];
            let mut max_c = [-f64::INFINITY; 3];
            let mut pt_idxs = Vec::with_capacity(sub_chunk.len());
            for (local_g, gp) in sub_chunk.iter().enumerate() {
                if gp.raw_weight.abs() < 1e-24 {
                    continue;
                }
                pt_idxs.push(local_g);
                for q in 0..3 {
                    if gp.coords[q] < min_c[q] {
                        min_c[q] = gp.coords[q];
                    }
                    if gp.coords[q] > max_c[q] {
                        max_c[q] = gp.coords[q];
                    }
                }
            }
            if pt_idxs.is_empty() {
                return (Vec::new(), pt_idxs);
            }
            let center = [
                0.5 * (min_c[0] + max_c[0]),
                0.5 * (min_c[1] + max_c[1]),
                0.5 * (min_c[2] + max_c[2]),
            ];
            let r_box = {
                let dx = max_c[0] - center[0];
                let dy = max_c[1] - center[1];
                let dz = max_c[2] - center[2];
                (dx * dx + dy * dy + dz * dz).sqrt()
            };
            let mut cand_shell_idxs = Vec::new();
            for (si, sh) in shells.iter().enumerate() {
                let dx = sh.center[0] - center[0];
                let dy = sh.center[1] - center[1];
                let dz = sh.center[2] - center[2];
                let d2 = dx * dx + dy * dy + dz * dz;
                let thresh = r_box + sh.r_cutoff;
                if d2 <= thresh * thresh {
                    cand_shell_idxs.push(si);
                }
            }
            (cand_shell_idxs, pt_idxs)
        })
        .collect();

    let mut gpu_shells = Vec::with_capacity(shells.len());
    let mut gpu_prims = Vec::new();
    let mut gpu_comps = Vec::new();
    for sh in &shells {
        let prim_start = gpu_prims.len() as i32;
        for pr in &sh.prims {
            gpu_prims.push(calchem_cuda::AoPrimGpu {
                exponent: pr.exponent,
                weighted_norm: pr.weighted_norm,
            });
        }
        let comp_start = gpu_comps.len() as i32;
        for (ic, &c) in sh.comps.iter().enumerate() {
            gpu_comps.push(calchem_cuda::AoCompGpu {
                scale: sh.comp_scales[ic],
                lx: c[0] as i32,
                ly: c[1] as i32,
                lz: c[2] as i32,
                _pad: 0,
            });
        }
        gpu_shells.push(calchem_cuda::AoShellGpu {
            center: sh.center,
            r2_cutoff: sh.r2_cutoff,
            ao_offset: sh.ao_offset as i32,
            n_funcs: sh.comps.len() as i32,
            prim_start,
            n_prims: sh.prims.len() as i32,
            comp_start,
            atom_index: sh.atom_index as i32,
        });
    }

    let mut gpu_pts = Vec::with_capacity(grid.points.len());
    let mut active_pts: Vec<&GridPoint> = Vec::with_capacity(grid.points.len());
    let mut cand_offsets = Vec::with_capacity(batch_meta.len() + 1);
    let mut cand_shells_flat = Vec::new();
    cand_offsets.push(0i32);
    let mut batch_id = 0i32;

    for (sub_chunk, (cand_sh, pt_idxs)) in raw_chunks.iter().zip(batch_meta.iter()) {
        if pt_idxs.is_empty() || cand_sh.is_empty() {
            continue;
        }
        for &si in cand_sh {
            cand_shells_flat.push(si as i32);
        }
        cand_offsets.push(cand_shells_flat.len() as i32);
        for &lg in pt_idxs {
            let gp = &sub_chunk[lg];
            gpu_pts.push(calchem_cuda::GridPtGpu {
                x: gp.coords[0],
                y: gp.coords[1],
                z: gp.coords[2],
                batch_id,
                host_atom: gp.host_atom as i32,
            });
            active_pts.push(gp);
        }
        batch_id += 1;
    }

    if gpu_pts.is_empty() || cand_shells_flat.is_empty() {
        return (vec![[0.0; 3]; n_atoms], 0, 0);
    }

    let Some(gpu_grid) = calchem_cuda::GpuVxcGrid::upload(
        &gpu_shells,
        &gpu_prims,
        &gpu_comps,
        &gpu_pts,
        &cand_offsets,
        &cand_shells_flat,
        n,
    ) else {
        return (xc_nuclear_gradient_cpu(mol, basis, grid, func, pa, pb), 0, 1);
    };

    let is_mgga = func.is_meta_gga();
    let n_pts = active_pts.len();
    let is_rks = pa.data == pb.data;
    let mut rg_a = vec![0.0f64; n_pts * 4];
    let mut tau_a = if is_mgga { vec![0.0f64; n_pts] } else { Vec::new() };
    let ok_a = if is_mgga {
        gpu_grid.eval_rho_grad_tau(&pa.data, &mut rg_a, &mut tau_a)
    } else {
        gpu_grid.eval_rho_grad(&pa.data, &mut rg_a)
    };
    if !ok_a {
        return (xc_nuclear_gradient_cpu(mol, basis, grid, func, pa, pb), 0, 1);
    }
    let mut gpu_k = 1usize;
    let (rg_b_vec, tau_b_vec) = if is_rks {
        (Vec::new(), Vec::new())
    } else {
        let mut rg_b = vec![0.0f64; n_pts * 4];
        let mut tau_b = if is_mgga { vec![0.0f64; n_pts] } else { Vec::new() };
        let ok_b = if is_mgga {
            gpu_grid.eval_rho_grad_tau(&pb.data, &mut rg_b, &mut tau_b)
        } else {
            gpu_grid.eval_rho_grad(&pb.data, &mut rg_b)
        };
        if !ok_b {
            return (xc_nuclear_gradient_cpu(mol, basis, grid, func, pa, pb), 0, 1);
        }
        gpu_k += 1;
        (rg_b, tau_b)
    };

    let wxc_stride = if is_mgga { 10 } else { 8 };
    let mut wxc = vec![0.0f64; n_pts * wxc_stride];
    let workers = rayon::current_num_threads().max(1);
    let pt_chunk = n_pts.div_ceil(workers).max(1024);

    let grad_becke = if is_mgga {
        if is_rks {
            wxc.par_chunks_mut(pt_chunk * 10)
                .zip(rg_a.par_chunks(pt_chunk * 4))
                .zip(tau_a.par_chunks(pt_chunk))
                .zip(active_pts.par_chunks(pt_chunk))
                .map(|(((wxc_ch, ra_ch), ta_ch), pts_ch)| {
                    let mut local_grad = vec![[0.0f64; 3]; n_atoms];
                    for g in 0..pts_ch.len() {
                        let o = g * 4;
                        let ra = ra_ch[o].max(0.0);
                        if 2.0 * ra < DENSITY_SCREEN {
                            continue;
                        }
                        let ga = [ra_ch[o + 1], ra_ch[o + 2], ra_ch[o + 3]];
                        let gaa = dot3(ga, ga);
                        let out = eval_mgga_rks_derivs1(func, ra, gaa, ta_ch[g].max(0.0));
                        let gp = pts_ch[g];
                        let w = gp.weight;
                        if w.abs() > 1e-24 {
                            let u_fac = 2.0 * out.v_gamma_aa + out.v_gamma_ab;
                            let wo = g * 10;
                            wxc_ch[wo] = w * out.v_rho_a;
                            wxc_ch[wo + 1] = w * u_fac * ga[0];
                            wxc_ch[wo + 2] = w * u_fac * ga[1];
                            wxc_ch[wo + 3] = w * u_fac * ga[2];
                            wxc_ch[wo + 4] = 0.5 * w * out.v_tau_a;
                            wxc_ch[wo + 5] = w * out.v_rho_a;
                            wxc_ch[wo + 6] = wxc_ch[wo + 1];
                            wxc_ch[wo + 7] = wxc_ch[wo + 2];
                            wxc_ch[wo + 8] = wxc_ch[wo + 3];
                            wxc_ch[wo + 9] = wxc_ch[wo + 4];
                        }
                        becke_weight_nuclear_gradient(
                            mol,
                            gp.host_atom,
                            gp.coords,
                            gp.raw_weight,
                            &mut local_grad,
                            out.f_xc,
                        );
                    }
                    local_grad
                })
                .reduce(
                    || vec![[0.0f64; 3]; n_atoms],
                    |mut ga, gb| {
                        for i in 0..n_atoms {
                            for q in 0..3 {
                                ga[i][q] += gb[i][q];
                            }
                        }
                        ga
                    },
                )
        } else {
            wxc.par_chunks_mut(pt_chunk * 10)
                .zip(rg_a.par_chunks(pt_chunk * 4))
                .zip(rg_b_vec.par_chunks(pt_chunk * 4))
                .zip(tau_a.par_chunks(pt_chunk))
                .zip(tau_b_vec.par_chunks(pt_chunk))
                .zip(active_pts.par_chunks(pt_chunk))
                .map(|(((((wxc_ch, ra_ch), rb_ch), ta_ch), tb_ch), pts_ch)| {
                    let mut local_grad = vec![[0.0f64; 3]; n_atoms];
                    for g in 0..pts_ch.len() {
                        let o = g * 4;
                        let ra = ra_ch[o].max(0.0);
                        let rb = rb_ch[o].max(0.0);
                        if ra + rb < DENSITY_SCREEN {
                            continue;
                        }
                        let ga = [ra_ch[o + 1], ra_ch[o + 2], ra_ch[o + 3]];
                        let gb = [rb_ch[o + 1], rb_ch[o + 2], rb_ch[o + 3]];
                        let gaa = dot3(ga, ga);
                        let gab = dot3(ga, gb);
                        let gbb = dot3(gb, gb);
                        let out = eval_mgga_spin_derivs1(
                            func,
                            ra,
                            rb,
                            gaa,
                            gab,
                            gbb,
                            ta_ch[g].max(0.0),
                            tb_ch[g].max(0.0),
                        );
                        let gp = pts_ch[g];
                        let w = gp.weight;
                        if w.abs() > 1e-24 {
                            let ua0 = 2.0 * out.v_gamma_aa * ga[0] + out.v_gamma_ab * gb[0];
                            let ua1 = 2.0 * out.v_gamma_aa * ga[1] + out.v_gamma_ab * gb[1];
                            let ua2 = 2.0 * out.v_gamma_aa * ga[2] + out.v_gamma_ab * gb[2];
                            let ub0 = 2.0 * out.v_gamma_bb * gb[0] + out.v_gamma_ab * ga[0];
                            let ub1 = 2.0 * out.v_gamma_bb * gb[1] + out.v_gamma_ab * ga[1];
                            let ub2 = 2.0 * out.v_gamma_bb * gb[2] + out.v_gamma_ab * ga[2];
                            let wo = g * 10;
                            wxc_ch[wo] = w * out.v_rho_a;
                            wxc_ch[wo + 1] = w * ua0;
                            wxc_ch[wo + 2] = w * ua1;
                            wxc_ch[wo + 3] = w * ua2;
                            wxc_ch[wo + 4] = 0.5 * w * out.v_tau_a;
                            wxc_ch[wo + 5] = w * out.v_rho_b;
                            wxc_ch[wo + 6] = w * ub0;
                            wxc_ch[wo + 7] = w * ub1;
                            wxc_ch[wo + 8] = w * ub2;
                            wxc_ch[wo + 9] = 0.5 * w * out.v_tau_b;
                        }
                        becke_weight_nuclear_gradient(
                            mol,
                            gp.host_atom,
                            gp.coords,
                            gp.raw_weight,
                            &mut local_grad,
                            out.f_xc,
                        );
                    }
                    local_grad
                })
                .reduce(
                    || vec![[0.0f64; 3]; n_atoms],
                    |mut ga, gb| {
                        for i in 0..n_atoms {
                            for q in 0..3 {
                                ga[i][q] += gb[i][q];
                            }
                        }
                        ga
                    },
                )
        }
    } else if is_rks {
        wxc.par_chunks_mut(pt_chunk * 8)
            .zip(rg_a.par_chunks(pt_chunk * 4))
            .zip(active_pts.par_chunks(pt_chunk))
            .map(|((wxc_ch, ra_ch), pts_ch)| {
                let mut local_grad = vec![[0.0f64; 3]; n_atoms];
                for g in 0..pts_ch.len() {
                    let o = g * 4;
                    let ra = ra_ch[o].max(0.0);
                    if 2.0 * ra < DENSITY_SCREEN {
                        continue;
                    }
                    let ga = [ra_ch[o + 1], ra_ch[o + 2], ra_ch[o + 3]];
                    let gaa = dot3(ga, ga);
                    let out = eval_xc_spin(func, ra, ra, gaa, gaa, gaa);
                    let gp = pts_ch[g];
                    let w = gp.weight;
                    if w.abs() > 1e-24 {
                        let ua0 = 2.0 * out.v_gamma_aa * ga[0] + out.v_gamma_ab * ga[0];
                        let ua1 = 2.0 * out.v_gamma_aa * ga[1] + out.v_gamma_ab * ga[1];
                        let ua2 = 2.0 * out.v_gamma_aa * ga[2] + out.v_gamma_ab * ga[2];
                        let ub0 = 2.0 * out.v_gamma_bb * ga[0] + out.v_gamma_ab * ga[0];
                        let ub1 = 2.0 * out.v_gamma_bb * ga[1] + out.v_gamma_ab * ga[1];
                        let ub2 = 2.0 * out.v_gamma_bb * ga[2] + out.v_gamma_ab * ga[2];
                        let wo = g * 8;
                        wxc_ch[wo] = w * out.v_rho_a;
                        wxc_ch[wo + 1] = w * ua0;
                        wxc_ch[wo + 2] = w * ua1;
                        wxc_ch[wo + 3] = w * ua2;
                        wxc_ch[wo + 4] = w * out.v_rho_b;
                        wxc_ch[wo + 5] = w * ub0;
                        wxc_ch[wo + 6] = w * ub1;
                        wxc_ch[wo + 7] = w * ub2;
                    }
                    becke_weight_nuclear_gradient(
                        mol,
                        gp.host_atom,
                        gp.coords,
                        gp.raw_weight,
                        &mut local_grad,
                        out.f_xc,
                    );
                }
                local_grad
            })
            .reduce(
                || vec![[0.0f64; 3]; n_atoms],
                |mut ga, gb| {
                    for i in 0..n_atoms {
                        for q in 0..3 {
                            ga[i][q] += gb[i][q];
                        }
                    }
                    ga
                },
            )
    } else {
        wxc.par_chunks_mut(pt_chunk * 8)
            .zip(rg_a.par_chunks(pt_chunk * 4))
            .zip(rg_b_vec.par_chunks(pt_chunk * 4))
            .zip(active_pts.par_chunks(pt_chunk))
            .map(|(((wxc_ch, ra_ch), rb_ch), pts_ch)| {
                let mut local_grad = vec![[0.0f64; 3]; n_atoms];
                for g in 0..pts_ch.len() {
                    let o = g * 4;
                    let ra = ra_ch[o].max(0.0);
                    let rb = rb_ch[o].max(0.0);
                    if ra + rb < DENSITY_SCREEN {
                        continue;
                    }
                    let ga = [ra_ch[o + 1], ra_ch[o + 2], ra_ch[o + 3]];
                    let gb = [rb_ch[o + 1], rb_ch[o + 2], rb_ch[o + 3]];
                    let gaa = dot3(ga, ga);
                    let gab = dot3(ga, gb);
                    let gbb = dot3(gb, gb);
                    let out = eval_xc_spin(func, ra, rb, gaa, gab, gbb);
                    let gp = pts_ch[g];
                    let w = gp.weight;
                    if w.abs() > 1e-24 {
                        let ua0 = 2.0 * out.v_gamma_aa * ga[0] + out.v_gamma_ab * gb[0];
                        let ua1 = 2.0 * out.v_gamma_aa * ga[1] + out.v_gamma_ab * gb[1];
                        let ua2 = 2.0 * out.v_gamma_aa * ga[2] + out.v_gamma_ab * gb[2];
                        let ub0 = 2.0 * out.v_gamma_bb * gb[0] + out.v_gamma_ab * ga[0];
                        let ub1 = 2.0 * out.v_gamma_bb * gb[1] + out.v_gamma_ab * ga[1];
                        let ub2 = 2.0 * out.v_gamma_bb * gb[2] + out.v_gamma_ab * ga[2];
                        let wo = g * 8;
                        wxc_ch[wo] = w * out.v_rho_a;
                        wxc_ch[wo + 1] = w * ua0;
                        wxc_ch[wo + 2] = w * ua1;
                        wxc_ch[wo + 3] = w * ua2;
                        wxc_ch[wo + 4] = w * out.v_rho_b;
                        wxc_ch[wo + 5] = w * ub0;
                        wxc_ch[wo + 6] = w * ub1;
                        wxc_ch[wo + 7] = w * ub2;
                    }
                    becke_weight_nuclear_gradient(
                        mol,
                        gp.host_atom,
                        gp.coords,
                        gp.raw_weight,
                        &mut local_grad,
                        out.f_xc,
                    );
                }
                local_grad
            })
            .reduce(
                || vec![[0.0f64; 3]; n_atoms],
                |mut ga, gb| {
                    for i in 0..n_atoms {
                        for q in 0..3 {
                            ga[i][q] += gb[i][q];
                        }
                    }
                    ga
                },
            )
    };

    let mut grad_ao_flat = vec![0.0f64; n_atoms * 3];
    let force_ok = if is_mgga {
        gpu_grid.eval_grad_force_mgga(&pa.data, &pb.data, is_rks, &wxc, &mut grad_ao_flat)
    } else {
        gpu_grid.eval_grad_force(&pa.data, &pb.data, is_rks, &wxc, &mut grad_ao_flat)
    };
    if !force_ok {
        return (xc_nuclear_gradient_cpu(mol, basis, grid, func, pa, pb), 0, 1);
    }
    gpu_k += 1;

    let mut grad = grad_becke;
    for a in 0..n_atoms {
        for q in 0..3 {
            grad[a][q] += grad_ao_flat[a * 3 + q];
        }
    }
    (grad, gpu_k, 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::GridLevel;
    use calchem_basis::BasisSet;
    use calchem_model::{Atom, Molecule};

    use crate::GPU_ENV_LOCK as GPU_TEST_LOCK;

    fn distorted_water(atoms_override: Option<Vec<[f64; 3]>>) -> Molecule {
        let coords = atoms_override.unwrap_or_else(|| {
            vec![
                [0.02, -0.04, 0.11],
                [0.81, 0.59, -0.37],
                [-0.74, 0.63, -0.42],
            ]
        });
        Molecule::new(
            vec![
                Atom::from_angstrom("O", coords[0]).unwrap(),
                Atom::from_angstrom("H", coords[1]).unwrap(),
                Atom::from_angstrom("H", coords[2]).unwrap(),
            ],
            0,
            1,
        )
    }

    fn make_positive_density(n: usize, seed_shift: usize) -> Matrix2D {
        // Construct strictly positive-definite P = A * A^T + 0.05 * I so density > 0 everywhere
        // even under off-diagonal finite-difference perturbations.
        let mut a = Matrix2D::zeros(n, 4);
        for mu in 0..n {
            for k in 0..4 {
                let x = ((mu * 7 + k * 13 + seed_shift * 5 + 3) as f64 * 0.37).sin();
                a.set(mu, k, 0.22 * x);
            }
        }
        let mut p = Matrix2D::zeros(n, n);
        for mu in 0..n {
            for nu in 0..n {
                let mut s = if mu == nu { 0.05 } else { 0.0 };
                for k in 0..4 {
                    s += a.get(mu, k) * a.get(nu, k);
                }
                p.set(mu, nu, s);
            }
        }
        p
    }

    #[test]
    fn test_vxc_rks_and_uks_matrix_matches_exact_density_derivative() {
        let mol = distorted_water(None);
        let basis = BasisSet::from_name("6-31g(d)", &mol).expect("6-31g(d)");
        let grid = MolecularGrid::build(&mol, GridLevel::Coarse);
        let n = basis.n_ao;

        let p_tot = make_positive_density(n, 1);
        let eps = 5e-6;

        for func in [
            XcFunctional::Svwn5,
            XcFunctional::Pbe,
            XcFunctional::B3lyp,
            XcFunctional::R2scan,
            XcFunctional::M062x,
            XcFunctional::Tpss,
            XcFunctional::Tpssh,
        ] {
            let (_exc, vxc) = evaluate_vxc_rks(&basis, &grid, func, &p_tot);

            // Check symmetry and exact partial derivative wrt P^t on representative (mu, nu) pairs
            for &(mu, nu) in &[(0, 0), (0, 3), (2, 7), (5, 11), (8, 14), (12, 12)] {
                assert!(
                    (vxc.get(mu, nu) - vxc.get(nu, mu)).abs() < 1e-14,
                    "V_xc not symmetric at ({mu},{nu})"
                );
                let mut p_p = p_tot.clone();
                let mut p_m = p_tot.clone();
                let mut p_p2 = p_tot.clone();
                let mut p_m2 = p_tot.clone();
                if mu == nu {
                    p_p.set(mu, mu, p_tot.get(mu, mu) + eps);
                    p_m.set(mu, mu, p_tot.get(mu, mu) - eps);
                    p_p2.set(mu, mu, p_tot.get(mu, mu) + 2.0 * eps);
                    p_m2.set(mu, mu, p_tot.get(mu, mu) - 2.0 * eps);
                    let (ep, _) = evaluate_vxc_rks(&basis, &grid, func, &p_p);
                    let (em, _) = evaluate_vxc_rks(&basis, &grid, func, &p_m);
                    let (ep2, _) = evaluate_vxc_rks(&basis, &grid, func, &p_p2);
                    let (em2, _) = evaluate_vxc_rks(&basis, &grid, func, &p_m2);
                    let fd = (8.0 * (ep - em) - (ep2 - em2)) / (12.0 * eps);
                    assert!(
                        (vxc.get(mu, mu) - fd).abs() < 1e-9,
                        "{func:?} RKS diag ({mu},{mu}): ana={} fd={fd}",
                        vxc.get(mu, mu)
                    );
                } else {
                    p_p.set(mu, nu, p_tot.get(mu, nu) + eps);
                    p_p.set(nu, mu, p_tot.get(nu, mu) + eps);
                    p_m.set(mu, nu, p_tot.get(mu, nu) - eps);
                    p_m.set(nu, mu, p_tot.get(nu, mu) - eps);
                    p_p2.set(mu, nu, p_tot.get(mu, nu) + 2.0 * eps);
                    p_p2.set(nu, mu, p_tot.get(nu, mu) + 2.0 * eps);
                    p_m2.set(mu, nu, p_tot.get(mu, nu) - 2.0 * eps);
                    p_m2.set(nu, mu, p_tot.get(nu, mu) - 2.0 * eps);
                    let (ep, _) = evaluate_vxc_rks(&basis, &grid, func, &p_p);
                    let (em, _) = evaluate_vxc_rks(&basis, &grid, func, &p_m);
                    let (ep2, _) = evaluate_vxc_rks(&basis, &grid, func, &p_p2);
                    let (em2, _) = evaluate_vxc_rks(&basis, &grid, func, &p_m2);
                    // Perturbing both (mu,nu) and (nu,mu) by +eps changes E_xc by 2 * V_xc[mu,nu] * eps!
                    let fd = (8.0 * (ep - em) - (ep2 - em2)) / (24.0 * eps);
                    assert!(
                        (vxc.get(mu, nu) - fd).abs() < 1e-9,
                        "{func:?} RKS off-diag ({mu},{nu}): ana={} fd={fd}",
                        vxc.get(mu, nu)
                    );
                }
            }

            // Also verify closed-shell UKS (pa = pb = 0.5 * p_tot) matches RKS identically!
            let mut half_p = p_tot.clone();
            for v in &mut half_p.data {
                *v *= 0.5;
            }
            let (exc_u, va, vb) = evaluate_vxc_uks(&basis, &grid, func, &half_p, &half_p);
            let (exc_r, vr) = evaluate_vxc_rks(&basis, &grid, func, &p_tot);
            assert!((exc_u - exc_r).abs() < 1e-13);
            for idx in 0..n * n {
                assert!((va.data[idx] - vr.data[idx]).abs() < 1e-13);
                assert!((vb.data[idx] - vr.data[idx]).abs() < 1e-13);
            }
        }

        // Open-shell UKS asymmetric spin check (`pa != pb`)
        let pa = make_positive_density(n, 2);
        let pb = make_positive_density(n, 5);
        for func in [
            XcFunctional::Blyp,
            XcFunctional::B3lyp,
            XcFunctional::Pbe0,
            XcFunctional::R2scan,
            XcFunctional::M062x,
            XcFunctional::Tpss,
            XcFunctional::Tpssh,
        ] {
            let (_, va, vb) = evaluate_vxc_uks(&basis, &grid, func, &pa, &pb);
            for &(mu, nu) in &[(1, 1), (1, 6), (4, 10), (9, 15)] {
                let mut pa_p = pa.clone();
                let mut pa_m = pa.clone();
                let mut pa_p2 = pa.clone();
                let mut pa_m2 = pa.clone();
                let mut pb_p = pb.clone();
                let mut pb_m = pb.clone();
                let mut pb_p2 = pb.clone();
                let mut pb_m2 = pb.clone();
                let denom = if mu == nu {
                    pa_p.set(mu, mu, pa.get(mu, mu) + eps);
                    pa_m.set(mu, mu, pa.get(mu, mu) - eps);
                    pa_p2.set(mu, mu, pa.get(mu, mu) + 2.0 * eps);
                    pa_m2.set(mu, mu, pa.get(mu, mu) - 2.0 * eps);
                    pb_p.set(mu, mu, pb.get(mu, mu) + eps);
                    pb_m.set(mu, mu, pb.get(mu, mu) - eps);
                    pb_p2.set(mu, mu, pb.get(mu, mu) + 2.0 * eps);
                    pb_m2.set(mu, mu, pb.get(mu, mu) - 2.0 * eps);
                    12.0 * eps
                } else {
                    pa_p.set(mu, nu, pa.get(mu, nu) + eps);
                    pa_p.set(nu, mu, pa.get(nu, mu) + eps);
                    pa_m.set(mu, nu, pa.get(mu, nu) - eps);
                    pa_m.set(nu, mu, pa.get(nu, mu) - eps);
                    pa_p2.set(mu, nu, pa.get(mu, nu) + 2.0 * eps);
                    pa_p2.set(nu, mu, pa.get(nu, mu) + 2.0 * eps);
                    pa_m2.set(mu, nu, pa.get(mu, nu) - 2.0 * eps);
                    pa_m2.set(nu, mu, pa.get(nu, mu) - 2.0 * eps);
                    pb_p.set(mu, nu, pb.get(mu, nu) + eps);
                    pb_p.set(nu, mu, pb.get(nu, mu) + eps);
                    pb_m.set(mu, nu, pb.get(mu, nu) - eps);
                    pb_m.set(nu, mu, pb.get(nu, mu) - eps);
                    pb_p2.set(mu, nu, pb.get(mu, nu) + 2.0 * eps);
                    pb_p2.set(nu, mu, pb.get(nu, mu) + 2.0 * eps);
                    pb_m2.set(mu, nu, pb.get(mu, nu) - 2.0 * eps);
                    pb_m2.set(nu, mu, pb.get(nu, mu) - 2.0 * eps);
                    24.0 * eps
                };
                let (epa, _, _) = evaluate_vxc_uks(&basis, &grid, func, &pa_p, &pb);
                let (ema, _, _) = evaluate_vxc_uks(&basis, &grid, func, &pa_m, &pb);
                let (ep2a, _, _) = evaluate_vxc_uks(&basis, &grid, func, &pa_p2, &pb);
                let (em2a, _, _) = evaluate_vxc_uks(&basis, &grid, func, &pa_m2, &pb);
                let fda = (8.0 * (epa - ema) - (ep2a - em2a)) / denom;
                assert!(
                    (va.get(mu, nu) - fda).abs() < 1e-9,
                    "{func:?} UKS alpha ({mu},{nu}): ana={} fd={fda}",
                    va.get(mu, nu)
                );

                let (epb, _, _) = evaluate_vxc_uks(&basis, &grid, func, &pa, &pb_p);
                let (emb, _, _) = evaluate_vxc_uks(&basis, &grid, func, &pa, &pb_m);
                let (ep2b, _, _) = evaluate_vxc_uks(&basis, &grid, func, &pa, &pb_p2);
                let (em2b, _, _) = evaluate_vxc_uks(&basis, &grid, func, &pa, &pb_m2);
                let fdb = (8.0 * (epb - emb) - (ep2b - em2b)) / denom;
                assert!(
                    (vb.get(mu, nu) - fdb).abs() < 1e-9,
                    "{func:?} UKS beta ({mu},{nu}): ana={} fd={fdb}",
                    vb.get(mu, nu)
                );
            }
        }
    }

    #[test]
    fn test_xc_nuclear_gradient_matches_exact_finite_differences_with_moving_grid_and_basis() {
        let mol = distorted_water(None);
        let basis = BasisSet::from_name("6-31g(d)", &mol).expect("6-31g(d)");
        let grid = MolecularGrid::build(&mol, GridLevel::Coarse);
        let n = basis.n_ao;

        let pa = make_positive_density(n, 3);
        let pb = make_positive_density(n, 8);
        let h_bohr = 1e-5;

        for func in [
            XcFunctional::Svwn5,
            XcFunctional::Pbe,
            XcFunctional::B3lyp,
            XcFunctional::R2scan,
            XcFunctional::M062x,
            XcFunctional::Tpss,
            XcFunctional::Tpssh,
        ] {
            let ana = xc_nuclear_gradient(&mol, &basis, &grid, func, &pa, &pb);

            // Translational invariance check: sum_A dE_xc/dR_A == 0!
            for q in 0..3 {
                let sum_q: f64 = ana.iter().map(|g| g[q]).sum();
                assert!(
                    sum_q.abs() < 1e-12,
                    "{func:?} translational invariance violated on axis {q}: sum={sum_q:.3e}"
                );
            }

            // Compare every nuclear coordinate against central FD of E_xc(R +- h) at fixed (pa, pb)!
            for atom_idx in 0..mol.atoms.len() {
                for q in 0..3 {
                    let mut mol_p = mol.clone();
                    let mut mol_m = mol.clone();
                    mol_p.atoms[atom_idx].position_bohr[q] += h_bohr;
                    mol_m.atoms[atom_idx].position_bohr[q] -= h_bohr;

                    let basis_p = BasisSet::from_name("6-31g(d)", &mol_p).unwrap();
                    let basis_m = BasisSet::from_name("6-31g(d)", &mol_m).unwrap();
                    let grid_p = MolecularGrid::build(&mol_p, GridLevel::Coarse);
                    let grid_m = MolecularGrid::build(&mol_m, GridLevel::Coarse);

                    let (ep, _, _) = evaluate_vxc_uks(&basis_p, &grid_p, func, &pa, &pb);
                    let (em, _, _) = evaluate_vxc_uks(&basis_m, &grid_m, func, &pa, &pb);
                    let fd = (ep - em) / (2.0 * h_bohr);

                    let diff = (ana[atom_idx][q] - fd).abs();
                    assert!(
                        diff < 1e-8,
                        "{func:?} atom {atom_idx} axis {q}: ana={:.10e} fd={:.10e} diff={diff:.3e}",
                        ana[atom_idx][q],
                        fd
                    );
                }
            }
        }
    }

    #[test]
    fn test_streaming_grid_matches_materialized_vxc_and_gradient_with_zero_residency() {
        let mol = distorted_water(None);
        let basis = BasisSet::from_name("6-31g(d)", &mol).expect("6-31g(d)");
        let grid_mat = MolecularGrid::build_for_basis(&mol, &basis, GridLevel::Medium);
        let grid_stream = MolecularGrid::build_streaming_for_basis(&mol, &basis, GridLevel::Medium);

        assert!(!grid_mat.points.is_empty());
        assert!(
            grid_stream.points.is_empty() && grid_stream.is_streaming(),
            "Streaming grid must retain zero full-grid Vec<GridPoint> residency"
        );

        let n = basis.n_ao;
        let p_tot = make_positive_density(n, 1);
        let pa = make_positive_density(n, 3);
        let pb = make_positive_density(n, 8);

        for func in [
            XcFunctional::Svwn5,
            XcFunctional::Blyp,
            XcFunctional::Pbe,
            XcFunctional::B3lyp,
            XcFunctional::B3lyp5,
            XcFunctional::Pbe0,
            XcFunctional::CamB3lyp,
            XcFunctional::Wb97x,
            XcFunctional::Wb97xd,
            XcFunctional::R2scan,
            XcFunctional::M062x,
            XcFunctional::Tpss,
            XcFunctional::Tpssh,
        ] {
            let (e_m, v_m) = evaluate_vxc_rks(&basis, &grid_mat, func, &p_tot);
            let (e_s, v_s) = evaluate_vxc_rks(&basis, &grid_stream, func, &p_tot);
            assert!(
                (e_m - e_s).abs() < 1e-13,
                "{func:?} RKS streaming E_xc mismatch: {e_m} vs {e_s}"
            );
            for idx in 0..n * n {
                assert!(
                    (v_m.data[idx] - v_s.data[idx]).abs() < 1e-13,
                    "{func:?} RKS streaming V_xc mismatch at {idx}"
                );
            }

            let (eu_m, va_m, vb_m) = evaluate_vxc_uks(&basis, &grid_mat, func, &pa, &pb);
            let (eu_s, va_s, vb_s) = evaluate_vxc_uks(&basis, &grid_stream, func, &pa, &pb);
            assert!((eu_m - eu_s).abs() < 1e-13);
            for idx in 0..n * n {
                assert!((va_m.data[idx] - va_s.data[idx]).abs() < 1e-13);
                assert!((vb_m.data[idx] - vb_s.data[idx]).abs() < 1e-13);
            }

            let g_m = xc_nuclear_gradient(&mol, &basis, &grid_mat, func, &pa, &pb);
            let g_s = xc_nuclear_gradient(&mol, &basis, &grid_stream, func, &pa, &pb);
            for a in 0..mol.atoms.len() {
                for q in 0..3 {
                    assert!(
                        (g_m[a][q] - g_s[a][q]).abs() < 1e-13,
                        "{func:?} streaming XC grad mismatch at ({a},{q})"
                    );
                }
            }
        }
    }

    #[test]
    fn test_gpu_vxc_matches_cpu_to_machine_precision() {
        let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if !calchem_cuda::is_cuda_available() {
            return;
        }
        let mol = distorted_water(None);
        let basis = BasisSet::from_name("6-31g(d)", &mol).unwrap();
        let grid = MolecularGrid::build_for_basis(&mol, &basis, GridLevel::Coarse);
        let n = basis.n_ao;
        let p_tot = make_positive_density(n, 7);

        let gpu_eng = RksVxcEngine::new_with_gpu(&basis, &grid, true);
        assert!(gpu_eng.gpu.is_some(), "GPU Vxc engine should initialize on CUDA device");
        let cpu_eng = RksVxcEngine::new_with_gpu(&basis, &grid, false);

        for func in [
            XcFunctional::Svwn5,
            XcFunctional::Blyp,
            XcFunctional::Pbe,
            XcFunctional::B3lyp,
            XcFunctional::B3lyp5,
            XcFunctional::Pbe0,
            XcFunctional::CamB3lyp,
            XcFunctional::Wb97x,
            XcFunctional::Wb97xd,
            XcFunctional::R2scan,
            XcFunctional::M062x,
            XcFunctional::Tpss,
            XcFunctional::Tpssh,
        ] {
            let (e_ref, v_ref) = evaluate_vxc_rks(&basis, &grid, func, &p_tot);
            let (e_cpu, v_cpu) = cpu_eng.evaluate(&basis, &grid, func, &p_tot);
            let (e_gpu, v_gpu) = gpu_eng.evaluate(&basis, &grid, func, &p_tot);

            assert!(
                (e_gpu - e_ref).abs() < 1e-12,
                "{func:?} GPU E_xc mismatch: gpu={e_gpu:.15} ref={e_ref:.15}"
            );
            assert!(
                (e_cpu - e_ref).abs() < 1e-12,
                "{func:?} CPU BLAS-3 E_xc mismatch: cpu={e_cpu:.15} ref={e_ref:.15}"
            );
            let mut max_gpu_err = 0.0f64;
            let mut max_cpu_err = 0.0f64;
            for idx in 0..n * n {
                max_gpu_err = max_gpu_err.max((v_gpu.data[idx] - v_ref.data[idx]).abs());
                max_cpu_err = max_cpu_err.max((v_cpu.data[idx] - v_ref.data[idx]).abs());
            }
            assert!(
                max_gpu_err < 1e-11,
                "{func:?} GPU V_xc max abs error {max_gpu_err:.3e} >= 1e-11"
            );
            assert!(
                max_cpu_err < 1e-12,
                "{func:?} CPU BLAS-3 V_xc max abs error {max_cpu_err:.3e} >= 1e-12"
            );
        }
        let (k, fb) = gpu_eng.telemetry();
        assert!(k >= 9 && fb == 0, "Expected GPU Vxc telemetry k>=9 fb==0, got k={k} fb={fb}");
    }

    #[test]
    fn test_gpu_uks_vxc_matches_cpu_to_machine_precision() {
        let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if !calchem_cuda::is_cuda_available() {
            return;
        }
        let mol = distorted_water(None);
        let basis = BasisSet::from_name("6-31g(d)", &mol).unwrap();
        let grid = MolecularGrid::build_for_basis(&mol, &basis, GridLevel::Coarse);
        let n = basis.n_ao;
        let pa = make_positive_density(n, 7);
        let pb = make_positive_density(n, 13);

        let gpu_eng = UksVxcEngine::new_with_gpu(&basis, &grid, true);
        assert!(gpu_eng.gpu.is_some(), "GPU UKS Vxc engine should initialize on CUDA device");

        for func in [
            XcFunctional::Svwn5,
            XcFunctional::Pbe,
            XcFunctional::B3lyp,
            XcFunctional::CamB3lyp,
            XcFunctional::R2scan,
            XcFunctional::M062x,
            XcFunctional::Tpss,
            XcFunctional::Tpssh,
        ] {
            let (e_ref, va_ref, vb_ref) = evaluate_vxc_uks(&basis, &grid, func, &pa, &pb);
            let (e_gpu, va_gpu, vb_gpu) = gpu_eng.evaluate(&basis, &grid, func, &pa, &pb);
            assert!(
                (e_gpu - e_ref).abs() < 1e-12,
                "{func:?} GPU UKS E_xc mismatch: gpu={e_gpu:.15} ref={e_ref:.15}"
            );
            let mut max_err = 0.0f64;
            for idx in 0..n * n {
                max_err = max_err
                    .max((va_gpu.data[idx] - va_ref.data[idx]).abs())
                    .max((vb_gpu.data[idx] - vb_ref.data[idx]).abs());
            }
            assert!(max_err < 1e-11, "{func:?} GPU UKS V_xc max abs err {max_err:.3e} >= 1e-11");
        }
        let (k, fb) = gpu_eng.telemetry();
        assert!(k >= 16 && fb == 0, "Expected UKS GPU Vxc telemetry k>=16 fb==0, got k={k} fb={fb}");
    }

    #[test]
    fn test_gpu_xc_nuclear_gradient_matches_cpu_and_disable_gpu() {
        let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mol = distorted_water(None);
        let basis = BasisSet::from_name("6-31g(d)", &mol).unwrap();
        let grid = MolecularGrid::build_for_basis(&mol, &basis, GridLevel::Coarse);
        let n = basis.n_ao;
        let pa = make_positive_density(n, 3);
        let pb = make_positive_density(n, 9);

        if calchem_cuda::is_cuda_available() {
            for func in [
                XcFunctional::Svwn5,
                XcFunctional::Pbe,
                XcFunctional::B3lyp,
                XcFunctional::R2scan,
                XcFunctional::M062x,
                XcFunctional::Tpss,
                XcFunctional::Tpssh,
            ] {
                let g_cpu_rks = xc_nuclear_gradient(&mol, &basis, &grid, func, &pa, &pa);
                let (g_gpu_rks, kr, fbr) =
                    xc_nuclear_gradient_with_gpu(&mol, &basis, &grid, func, &pa, &pa, true);
                assert!(kr == 2 && fbr == 0, "{func:?} RKS XC grad telemetry ({kr}, {fbr})");
                let mut max_r = 0.0f64;
                for (a, b) in g_cpu_rks.iter().zip(&g_gpu_rks) {
                    for q in 0..3 {
                        max_r = max_r.max((a[q] - b[q]).abs());
                    }
                }
                assert!(max_r < 1e-10, "{func:?} RKS GPU XC grad max_err={max_r:.3e}");

                let g_cpu_uks = xc_nuclear_gradient(&mol, &basis, &grid, func, &pa, &pb);
                let (g_gpu_uks, ku, fbu) =
                    xc_nuclear_gradient_with_gpu(&mol, &basis, &grid, func, &pa, &pb, true);
                assert!(ku == 3 && fbu == 0, "{func:?} UKS XC grad telemetry ({ku}, {fbu})");
                let mut max_u = 0.0f64;
                for (a, b) in g_cpu_uks.iter().zip(&g_gpu_uks) {
                    for q in 0..3 {
                        max_u = max_u.max((a[q] - b[q]).abs());
                    }
                }
                assert!(max_u < 1e-10, "{func:?} UKS GPU XC grad max_err={max_u:.3e}");
            }
        }

        struct ResetDisable(Option<std::ffi::OsString>);
        impl Drop for ResetDisable {
            fn drop(&mut self) {
                if let Some(ref v) = self.0 {
                    std::env::set_var("CALCHEM_DISABLE_GPU", v);
                } else {
                    std::env::remove_var("CALCHEM_DISABLE_GPU");
                }
            }
        }
        let _reset = ResetDisable(std::env::var_os("CALCHEM_DISABLE_GPU"));
        std::env::set_var("CALCHEM_DISABLE_GPU", "1");
        let (g_dis, kd, fbd) =
            xc_nuclear_gradient_with_gpu(&mol, &basis, &grid, XcFunctional::B3lyp, &pa, &pa, true);
        let g_cpu = xc_nuclear_gradient(&mol, &basis, &grid, XcFunctional::B3lyp, &pa, &pa);
        assert_eq!((kd, fbd), (0, 1));
        let max_d = g_dis.iter().zip(&g_cpu).flat_map(|(a, b)| (0..3).map(move |q| (a[q] - b[q]).abs())).fold(0.0f64, f64::max);
        assert!(max_d < 1e-14);
    }

    #[test]
    fn test_vxc_hybrid_streaming_with_materialized_points_and_zero_weight_gpu_no_panic() {
        let mol = distorted_water(None);
        let basis = BasisSet::from_name("sto-3g", &mol).unwrap();
        let mut grid = MolecularGrid::build(&mol, GridLevel::Coarse);
        grid.streaming = Some((mol.clone(), 0));
        let n = basis.n_ao;
        let pa = make_positive_density(n, 1);
        let pb = make_positive_density(n, 2);
        let mut p_tot = Matrix2D::zeros(n, n);
        for i in 0..n * n {
            p_tot.data[i] = pa.data[i] + pb.data[i];
        }

        let (er, vr) = evaluate_vxc_rks(&basis, &grid, XcFunctional::B3lyp, &p_tot);
        let (eu, va, vb) = evaluate_vxc_uks(&basis, &grid, XcFunctional::B3lyp, &pa, &pb);
        assert!(er.is_finite() && eu.is_finite());
        assert!(vr.sym_frobenius_error() < 1e-13);
        assert!(va.sym_frobenius_error() < 1e-13 && vb.sym_frobenius_error() < 1e-13);

        let zero_w_grid = MolecularGrid {
            points: vec![GridPoint {
                coords: [0.0, 0.0, 0.0],
                weight: 0.0,
                raw_weight: 0.0,
                host_atom: 0,
            }],
            level: GridLevel::Coarse,
            streaming: None,
        };
        let rks_eng = RksVxcEngine::new_with_gpu(&basis, &zero_w_grid, true);
        let (e0, v0) = rks_eng.evaluate(&basis, &zero_w_grid, XcFunctional::B3lyp, &p_tot);
        assert_eq!(e0, 0.0);
        assert!(v0.data.iter().all(|&x| x == 0.0));
        let uks_eng = UksVxcEngine::new_with_gpu(&basis, &zero_w_grid, true);
        let (eu0, va0, vb0) =
            uks_eng.evaluate(&basis, &zero_w_grid, XcFunctional::B3lyp, &pa, &pb);
        assert_eq!(eu0, 0.0);
        assert!(va0.data.iter().all(|&x| x == 0.0) && vb0.data.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn test_vxc_engine_disable_gpu_fallback_telemetry_not_double_counted() {
        let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mol = distorted_water(None);
        let basis = BasisSet::from_name("sto-3g", &mol).unwrap();
        let grid = MolecularGrid::build(&mol, GridLevel::Coarse);
        let n = basis.n_ao;
        let p_tot = make_positive_density(n, 4);
        let pa = make_positive_density(n, 5);
        let pb = make_positive_density(n, 6);

        let prev = std::env::var_os("CALCHEM_DISABLE_GPU");
        std::env::set_var("CALCHEM_DISABLE_GPU", "1");

        let rks_eng = RksVxcEngine::new_with_gpu(&basis, &grid, true);
        let _ = rks_eng.evaluate(&basis, &grid, XcFunctional::Pbe, &p_tot);
        let (rk, rfb) = rks_eng.telemetry();
        assert_eq!(rk, 0);
        assert_eq!(rfb, 1, "Single RKS evaluate with GPU disabled should record 1 fallback, got {rfb}");

        let uks_eng = UksVxcEngine::new_with_gpu(&basis, &grid, true);
        let _ = uks_eng.evaluate(&basis, &grid, XcFunctional::Pbe, &pa, &pb);
        let (uk, ufb) = uks_eng.telemetry();
        assert_eq!(uk, 0);
        assert_eq!(ufb, 1, "Single UKS evaluate with GPU disabled should record 1 fallback, got {ufb}");

        if let Some(v) = prev {
            std::env::set_var("CALCHEM_DISABLE_GPU", v);
        } else {
            std::env::remove_var("CALCHEM_DISABLE_GPU");
        }
    }

    #[test]
    fn test_gpu_vxc_multi_tile_and_tight_vram_fallback_parity() {
        let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if !calchem_cuda::is_cuda_available() {
            return;
        }
        struct MemEnvGuard(Option<std::ffi::OsString>);
        impl Drop for MemEnvGuard {
            fn drop(&mut self) {
                if let Some(v) = self.0.take() {
                    std::env::set_var("CALCHEM_MAX_GPU_MEM_MB", v);
                } else {
                    std::env::remove_var("CALCHEM_MAX_GPU_MEM_MB");
                }
            }
        }
        let _mem_guard = MemEnvGuard(std::env::var_os("CALCHEM_MAX_GPU_MEM_MB"));

        // Molecule with n_ao > 32 to exercise multiple 16x16 batch tiles in vxc_accum_batch_syr2k_kernel
        let mol = Molecule::new(
            vec![
                Atom::from_bohr("C", [0.0, 0.0, 0.0]).unwrap(),
                Atom::from_bohr("O", [0.0, 0.0, 2.3]).unwrap(),
                Atom::from_bohr("H", [1.7, 0.0, -0.9]).unwrap(),
                Atom::from_bohr("H", [-1.7, 0.0, -0.9]).unwrap(),
            ],
            0,
            1,
        );
        let basis = BasisSet::from_name("6-311g(d,p)", &mol).unwrap();
        assert!(basis.n_ao > 32);
        let grid = MolecularGrid::build_for_basis(&mol, &basis, GridLevel::Coarse);
        let p_tot = make_positive_density(basis.n_ao, 11);
        let (e_ref, v_ref) = evaluate_vxc_rks(&basis, &grid, XcFunctional::B3lyp, &p_tot);

        let gpu_eng = RksVxcEngine::new_with_gpu(&basis, &grid, true);
        assert!(gpu_eng.gpu.is_some());
        let (e_gpu, v_gpu) = gpu_eng.evaluate(&basis, &grid, XcFunctional::B3lyp, &p_tot);
        assert!((e_gpu - e_ref).abs() < 1e-12);
        let max_err = v_gpu
            .data
            .iter()
            .zip(&v_ref.data)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(max_err < 1e-11, "Multi-tile GPU Vxc error {max_err:.3e}");

        // Tight-VRAM stress check (1 MB cap): must still produce exact parity without CUDA OOM/UB
        std::env::set_var("CALCHEM_MAX_GPU_MEM_MB", "1");
        let tight_eng = RksVxcEngine::new_with_gpu(&basis, &grid, true);
        let (e_tight, v_tight) = tight_eng.evaluate(&basis, &grid, XcFunctional::B3lyp, &p_tot);
        assert!((e_tight - e_ref).abs() < 1e-12);
        let tight_err = v_tight
            .data
            .iter()
            .zip(&v_ref.data)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(tight_err < 1e-11, "Tight-VRAM GPU Vxc error {tight_err:.3e}");
    }

    #[test]
    fn test_vxc_prefix_cache_and_streaming_blas3_parity() {
        let _guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mol = distorted_water(None);
        let basis = BasisSet::from_name("6-311+g(d,p)", &mol).unwrap();
        let grid = MolecularGrid::build_for_basis(&mol, &basis, GridLevel::Fine);
        let p_tot = make_positive_density(basis.n_ao, 5);
        let (e_ref, v_ref) = evaluate_vxc_rks(&basis, &grid, XcFunctional::B3lyp, &p_tot);

        let (e_ref_mgga, v_ref_mgga) = evaluate_vxc_rks(&basis, &grid, XcFunctional::R2scan, &p_tot);

        let prev_cap = std::env::var("CALCHEM_MAX_AO_GRID_BYTES").ok();
        // 1) Pure streaming BLAS-3 (cap = 0)
        std::env::set_var("CALCHEM_MAX_AO_GRID_BYTES", "0");
        let stream_eng = RksVxcEngine::new_with_gpu(&basis, &grid, false);
        assert!(stream_eng.cached_batches.is_empty());
        assert!(!stream_eng.streaming_batches.is_empty());
        let (e_stream, v_stream) = stream_eng.evaluate(&basis, &grid, XcFunctional::B3lyp, &p_tot);
        let (e_stream_mgga, v_stream_mgga) =
            stream_eng.evaluate(&basis, &grid, XcFunctional::R2scan, &p_tot);

        // 2) Mixed prefix-cache + streaming BLAS-3 (cap = 256 KiB)
        std::env::set_var("CALCHEM_MAX_AO_GRID_BYTES", "262144");
        let mixed_eng = RksVxcEngine::new_with_gpu(&basis, &grid, false);
        assert!(!mixed_eng.cached_batches.is_empty());
        assert!(!mixed_eng.streaming_batches.is_empty());
        let (e_mixed, v_mixed) = mixed_eng.evaluate(&basis, &grid, XcFunctional::B3lyp, &p_tot);
        let (e_mixed_mgga, v_mixed_mgga) =
            mixed_eng.evaluate(&basis, &grid, XcFunctional::R2scan, &p_tot);

        if let Some(prev) = prev_cap {
            std::env::set_var("CALCHEM_MAX_AO_GRID_BYTES", prev);
        } else {
            std::env::remove_var("CALCHEM_MAX_AO_GRID_BYTES");
        }

        assert!((e_stream - e_ref).abs() < 1e-12);
        assert!((e_mixed - e_ref).abs() < 1e-12);
        assert!((e_stream_mgga - e_ref_mgga).abs() < 1e-12);
        assert!((e_mixed_mgga - e_ref_mgga).abs() < 1e-12);
        let err_stream_mgga = v_stream_mgga
            .data
            .iter()
            .zip(&v_ref_mgga.data)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        let err_mixed_mgga = v_mixed_mgga
            .data
            .iter()
            .zip(&v_ref_mgga.data)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(err_stream_mgga < 1e-12, "pure streaming meta-GGA Vxc err={err_stream_mgga:.3e}");
        assert!(err_mixed_mgga < 1e-12, "mixed cache+streaming meta-GGA Vxc err={err_mixed_mgga:.3e}");
        let err_stream = v_stream
            .data
            .iter()
            .zip(&v_ref.data)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        let err_mixed = v_mixed
            .data
            .iter()
            .zip(&v_ref.data)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(err_stream < 1e-12, "pure streaming Vxc err={err_stream:.3e}");
        assert!(err_mixed < 1e-12, "mixed cache+streaming Vxc err={err_mixed:.3e}");
    }
}
