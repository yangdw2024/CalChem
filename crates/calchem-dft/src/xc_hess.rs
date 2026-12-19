//! Exact Closed-Shell Kohn-Sham XC Skeleton Fock Derivatives $V_{\text{xc}}^{[x]}[P]$
//! and Explicit Second Nuclear Derivatives $E_{\text{xc}}^{(xy)}[P]$ at Fixed Density Matrix $P$.
//!
//! Supports LDA, GGA, Hybrid, Range-Separated Hybrid, and Meta-GGA (`r2SCAN`, `M06-2X`, `TPSSh`)
//! functionals via exact 3rd-order functional AD (`XcRksMggaDerivs3`), 3rd-order AO derivatives
//! (`eval_shells_deriv3_batch_into`), and sparse SSF Becke quadrature weight 1st/2nd derivatives
//! (`becke_weight_first_and_second_derivs_into`).

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;

use calchem_basis::BasisSet;
use calchem_cuda::{XcHessMetaGpu, XcHessTileGpu};
use calchem_model::Molecule;
use calchem_tensor::{gemm_nn_into, gemm_nn_into_f32, gemm_nt_into, Matrix2D};
use rayon::prelude::*;

use crate::ao_grid::{eval_shells_deriv3_batch_into, PrecomputedAoShell};
use crate::grid::{
    becke_weight_first_and_second_derivs_into, BeckeDerivScratch, BeckeWeightDerivs, GridPoint,
    MolecularGrid,
};
use crate::mgga::eval_xc_rks_mgga_derivs2;
use crate::xc::XcFunctional;
use crate::xc_ad::RHO_CUTOFF;

const BATCH_SIZE: usize = 128;
const GPU_STAGING_BUDGET_BYTES: usize = 16 * 1024 * 1024;
const GPU_STAGING_BUDGET_BATCHED_BYTES: usize = 64 * 1024 * 1024;
const GPU_VOUT_MAX_BYTES: usize = 128 * 1024 * 1024;

/// Upper-triangular Hessian index for Cartesian axis pair `(q, p)` in `[hxx, hxy, hxz, hyy, hyz, hzz]`.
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

/// Canonical 3rd-derivative index for `(q, p, k)` in
/// `[xxx, xxy, xxz, xyy, xyz, xzz, yyy, yyz, yzz, zzz]`.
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

/// Packed Morton index for sorting spatial grid points within a host atom.
#[inline]
fn morton_key_3d(coords: [f64; 3], g_min: [f64; 3], inv_span: [f64; 3]) -> u32 {
    let quant = |v: f64, lo: f64, ispan: f64| -> u32 {
        (((v - lo) * ispan).clamp(0.0, 1.0) * 1023.0 + 0.5) as u32
    };
    let mut x = quant(coords[0], g_min[0], inv_span[0]);
    let mut y = quant(coords[1], g_min[1], inv_span[1]);
    let mut z = quant(coords[2], g_min[2], inv_span[2]);
    let split = |mut v: u32| -> u32 {
        v &= 0x3FF;
        v = (v | (v << 16)) & 0x0300_00FF;
        v = (v | (v << 8)) & 0x0300_F00F;
        v = (v | (v << 4)) & 0x030C_30C3;
        v = (v | (v << 2)) & 0x0924_9249;
        v
    };
    x = split(x);
    y = split(y);
    z = split(z);
    x | (y << 1) | (z << 2)
}

/// Thread-local workspace for batched XC 1st/2nd nuclear derivative assembly.
struct XcHessBatchWs {
    coords: Vec<[f64; 3]>,
    raw_weights: Vec<f64>,
    ao_indices: Vec<usize>,
    ao_atoms: Vec<usize>,
    ao_4b: Vec<f64>,
    ta_4b: Vec<f64>,
    h2: [Vec<f64>; 6],
    d3: [Vec<f64>; 10],
    p_sub: Vec<f64>,
    becke_scratch: BeckeDerivScratch,
    becke_derivs: BeckeWeightDerivs,
    // Batch active coordinate buffers (indexed 0..3*n_atoms)
    coord_active: Vec<bool>,
    act_coords: Vec<usize>,
    c_rho: Vec<f64>,
    c_gx: Vec<f64>,
    c_gy: Vec<f64>,
    c_gz: Vec<f64>,
    c_tau: Vec<f64>,
    // Work matrices for BLAS3 contraction
    ao_left: Vec<f64>,
    ao_right_t: Vec<f64>,
    ao_mat: Vec<f64>,
    cross_left: Vec<f64>,
    cross_right_t: Vec<f64>,
    cross_mat: Vec<f64>,
    wf_left: Vec<f64>,
    wf_mat: Vec<f64>,
    tau_left: Vec<f64>,
    tau_right_t: Vec<f64>,
    t3_mat: Vec<f64>,
    phi_t: Vec<f64>,
    phi_t_f32: Vec<f32>,
    wf_left_f32: Vec<f32>,
    wf_mat_f32: Vec<f32>,
    tau_left_f32: Vec<f32>,
    tau_right_t_f32: Vec<f32>,
    tau_mat_f32: Vec<f32>,
    ao_left_f32: Vec<f32>,
    ao_right_t_f32: Vec<f32>,
    ao_mat_f32: Vec<f32>,
    // Per-point dense scratch over active batch coordinates
    rho_1: Vec<f64>,
    g_1: Vec<[f64; 3]>,
    gam_1: Vec<f64>,
    tau_1: Vec<f64>,
    w_1: Vec<f64>,
    f_1: Vec<f64>,
    atom_flag: Vec<bool>,
    nonhost_ao_atoms: Vec<usize>,
    h_nonhost: Vec<f64>,
    fn_u_batch: Vec<f64>,
    fn_v_batch: Vec<f64>,
    fn_a_cmp: Vec<f64>,
    fn_b_cmp: Vec<f64>,
    fn_h_cmp: Vec<f64>,
    part_a_coords: Vec<usize>,
}

impl XcHessBatchWs {
    fn new(n_atoms: usize) -> Self {
        let dim = 3 * n_atoms;
        Self {
            coords: Vec::with_capacity(BATCH_SIZE),
            raw_weights: Vec::with_capacity(BATCH_SIZE),
            ao_indices: Vec::with_capacity(256),
            ao_atoms: Vec::with_capacity(256),
            ao_4b: Vec::new(),
            ta_4b: Vec::new(),
            h2: std::array::from_fn(|_| Vec::new()),
            d3: std::array::from_fn(|_| Vec::new()),
            p_sub: Vec::new(),
            becke_scratch: BeckeDerivScratch::default(),
            becke_derivs: BeckeWeightDerivs::default(),
            coord_active: vec![false; dim],
            act_coords: Vec::with_capacity(dim),
            c_rho: Vec::new(),
            c_gx: Vec::new(),
            c_gy: Vec::new(),
            c_gz: Vec::new(),
            c_tau: Vec::new(),
            ao_left: Vec::new(),
            ao_right_t: Vec::new(),
            ao_mat: Vec::new(),
            cross_left: Vec::new(),
            cross_right_t: Vec::new(),
            cross_mat: Vec::new(),
            wf_left: Vec::new(),
            wf_mat: Vec::new(),
            tau_left: Vec::new(),
            tau_right_t: Vec::new(),
            t3_mat: Vec::new(),
            phi_t: Vec::new(),
            phi_t_f32: Vec::new(),
            wf_left_f32: Vec::new(),
            wf_mat_f32: Vec::new(),
            tau_left_f32: Vec::new(),
            tau_right_t_f32: Vec::new(),
            tau_mat_f32: Vec::new(),
            ao_left_f32: Vec::new(),
            ao_right_t_f32: Vec::new(),
            ao_mat_f32: Vec::new(),
            rho_1: vec![0.0; dim],
            g_1: vec![[0.0; 3]; dim],
            gam_1: vec![0.0; dim],
            tau_1: vec![0.0; dim],
            w_1: vec![0.0; dim],
            f_1: vec![0.0; dim],
            atom_flag: vec![false; n_atoms],
            nonhost_ao_atoms: Vec::with_capacity(n_atoms),
            h_nonhost: vec![0.0; dim * dim],
            fn_u_batch: Vec::new(),
            fn_v_batch: Vec::new(),
            fn_a_cmp: Vec::new(),
            fn_b_cmp: Vec::new(),
            fn_h_cmp: Vec::new(),
            part_a_coords: Vec::with_capacity(dim),
        }
    }

    #[inline]
    fn clear_points(&mut self) {
        self.coords.clear();
        self.raw_weights.clear();
    }

    #[inline]
    fn push_point(&mut self, gp: &GridPoint) {
        self.coords.push(gp.coords);
        self.raw_weights.push(gp.raw_weight);
    }
}

/// Evaluates closed-shell RKS XC skeleton Fock derivatives $V_{\text{xc}}^{[x]}[P]$
/// (`3N` symmetric `n_ao x n_ao` matrices) and explicit 2nd nuclear derivatives
/// $E_{\text{xc}}^{(xy)}[P]$ (`3N x 3N` symmetric Hessian) at fixed total density matrix $P = 2 P^\alpha$.
///
/// Memory footprint is bounded by ONE shared `3N` array of `n_ao x n_ao` matrices wrapped in
/// per-coordinate mutexes, avoiding per-thread duplication on large molecules.
struct XcHessTimers {
    enabled: bool,
    deriv3_ns: AtomicU64,
    becke_ns: AtomicU64,
    part_a_ns: AtomicU64,
    part_bc_ns: AtomicU64,
    flush_ns: AtomicU64,
}

impl XcHessTimers {
    fn new() -> Self {
        Self {
            enabled: std::env::var_os("CALCHEM_PROFILE").is_some(),
            deriv3_ns: AtomicU64::new(0),
            becke_ns: AtomicU64::new(0),
            part_a_ns: AtomicU64::new(0),
            part_bc_ns: AtomicU64::new(0),
            flush_ns: AtomicU64::new(0),
        }
    }
    fn print(&self) {
        if self.enabled {
            eprintln!(
                "[xc_hess_stage] deriv3={:.3}s becke_fn={:.3}s part_a={:.3}s part_bc={:.3}s flush={:.3}s",
                self.deriv3_ns.load(Ordering::Relaxed) as f64 * 1e-9,
                self.becke_ns.load(Ordering::Relaxed) as f64 * 1e-9,
                self.part_a_ns.load(Ordering::Relaxed) as f64 * 1e-9,
                self.part_bc_ns.load(Ordering::Relaxed) as f64 * 1e-9,
                self.flush_ns.load(Ordering::Relaxed) as f64 * 1e-9,
            );
        }
    }
}

pub fn xc_skeleton_fock_and_hessian(
    mol: &Molecule,
    basis: &BasisSet,
    grid: &MolecularGrid,
    func: XcFunctional,
    p_tot: &Matrix2D,
) -> (Vec<Matrix2D>, Matrix2D) {
    let (v_skel, hess, _, _) =
        xc_skeleton_fock_and_hessian_with_gpu(mol, basis, grid, func, p_tot, false);
    (v_skel, hess)
}

#[allow(clippy::type_complexity)]
pub fn xc_skeleton_fock_and_hessian_with_gpu(
    mol: &Molecule,
    basis: &BasisSet,
    grid: &MolecularGrid,
    func: XcFunctional,
    p_tot: &Matrix2D,
    use_gpu: bool,
) -> (Vec<Matrix2D>, Matrix2D, usize, usize) {
    let dim = 3 * mol.atoms.len();
    let n = basis.n_ao;
    let mut v_skel: Vec<Matrix2D> = (0..dim).map(|_| Matrix2D::zeros(n, n)).collect();
    let (h, gk, fb) = xc_skeleton_fock_and_hessian_accum_with_gpu(
        mol, basis, grid, func, p_tot, &mut v_skel, use_gpu,
    );
    (v_skel, h, gk, fb)
}

/// Accumulate XC skeleton Fock derivatives directly into `f_skel_out` in-place
/// (avoiding a second `3 * N_atoms * N_ao^2` host allocation for large systems).
#[allow(clippy::type_complexity)]
pub fn xc_skeleton_fock_and_hessian_accum_with_gpu(
    mol: &Molecule,
    basis: &BasisSet,
    grid: &MolecularGrid,
    func: XcFunctional,
    p_tot: &Matrix2D,
    f_skel_out: &mut [Matrix2D],
    use_gpu: bool,
) -> (Matrix2D, usize, usize) {
    let timers = XcHessTimers::new();
    let n_atoms = mol.atoms.len();
    let dim = 3 * n_atoms;
    let n = basis.n_ao;
    debug_assert_eq!(f_skel_out.len(), dim);
    if n_atoms == 0 || n == 0 || (grid.points.is_empty() && grid.streaming.is_none()) {
        return (Matrix2D::zeros(dim, dim), 0, 0);
    }

    let shells = PrecomputedAoShell::from_basis(basis);
    let p_slice = &p_tot.data;
    let v_skel_locks: Vec<Mutex<Matrix2D>> = f_skel_out
        .iter_mut()
        .map(|m| Mutex::new(std::mem::replace(m, Matrix2D::zeros(0, 0))))
        .collect();
    let hess_lock = Mutex::new(Matrix2D::zeros(dim, dim));

    let flush_to_shared = |local_v: &mut Vec<(usize, Vec<f64>)>,
                           ao_indices: &[usize],
                           local_h: &mut [f64]| {
        let tf = if timers.enabled { Some(std::time::Instant::now()) } else { None };
        let m = ao_indices.len();
        for (coord, sub_mat) in local_v.drain(..) {
            if let Ok(mut mat) = v_skel_locks[coord].lock() {
                let d = &mut mat.data;
                for r in 0..m {
                    let mu = ao_indices[r];
                    let row_off = mu * n;
                    let src_off = r * m;
                    for c in 0..m {
                        let nu = ao_indices[c];
                        d[row_off + nu] += sub_mat[src_off + c];
                    }
                }
            }
        }
        let mut h_nonzero = false;
        for &v in local_h.iter() {
            if v != 0.0 {
                h_nonzero = true;
                break;
            }
        }
        if h_nonzero {
            if let Ok(mut h_global) = hess_lock.lock() {
                for (dst, src) in h_global.data.iter_mut().zip(local_h.iter()) {
                    *dst += *src;
                }
            }
            local_h.fill(0.0);
        }
        if let Some(t) = tf {
            timers.flush_ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    };

    if let Some((_, radial_min)) = grid.streaming {
        if grid.points.is_empty() {
            let tasks = grid.streaming_tasks();
            tasks.into_par_iter().for_each_init(
                || {
                    (
                        Vec::with_capacity(2048),
                        XcHessBatchWs::new(n_atoms),
                        Vec::with_capacity(shells.len()),
                        Vec::new(),
                        vec![0.0f64; dim * dim],
                    )
                },
                |(batch_pts, ws, cand_shells, local_v, local_h),
                 (atom_idx, rad_start, rad_end)| {
                    batch_pts.clear();
                    MolecularGrid::generate_task_points(
                        mol,
                        grid.level,
                        radial_min,
                        atom_idx,
                        rad_start,
                        rad_end,
                        batch_pts,
                    );
                    for sub in batch_pts.chunks(BATCH_SIZE) {
                        ws.clear_points();
                        for gp in sub {
                            if gp.raw_weight.abs() >= 1e-24 {
                                ws.push_point(gp);
                            }
                        }
                        if ws.coords.is_empty() {
                            continue;
                        }
                        process_host_batch(
                            mol,
                            n,
                            atom_idx,
                            &shells,
                            p_slice,
                            func,
                            ws,
                            cand_shells,
                            local_v,
                            None,
                            None,
                            Some(&v_skel_locks),
                            local_h,
                            &timers,
                            false,
                        );
                        flush_to_shared(local_v, &ws.ao_indices, local_h);
                    }
                },
            );
            timers.print();
            let (vs, h) = finalize_shared(v_skel_locks, hess_lock);
            for (dst, src) in f_skel_out.iter_mut().zip(vs) {
                *dst = src;
            }
            return (h, 0, 0);
        }
    }

    // Explicit stored grid path: sort by (host_atom, morton_key) and split into constant-host batches.
    let mut g_min = [f64::INFINITY; 3];
    let mut g_max = [-f64::INFINITY; 3];
    let mut active_indices = Vec::with_capacity(grid.points.len());
    for (orig_g, gp) in grid.points.iter().enumerate() {
        if gp.raw_weight.abs() < 1e-24 {
            continue;
        }
        active_indices.push(orig_g);
        for q in 0..3 {
            g_min[q] = g_min[q].min(gp.coords[q]);
            g_max[q] = g_max[q].max(gp.coords[q]);
        }
    }
    if active_indices.is_empty() {
        let (vs, h) = finalize_shared(v_skel_locks, hess_lock);
        for (dst, src) in f_skel_out.iter_mut().zip(vs) {
            *dst = src;
        }
        return (h, 0, 0);
    }
    let active_len = active_indices.len();
    let use_f32_gemm = active_len >= 40_000;
    let inv_span = [
        1.0 / (g_max[0] - g_min[0]).max(1e-12),
        1.0 / (g_max[1] - g_min[1]).max(1e-12),
        1.0 / (g_max[2] - g_min[2]).max(1e-12),
    ];
    let mut keyed: Vec<(usize, u32, usize)> = active_indices
        .into_iter()
        .map(|idx| {
            let gp = &grid.points[idx];
            (gp.host_atom, morton_key_3d(gp.coords, g_min, inv_span), idx)
        })
        .collect();
    keyed.sort_unstable();

    let mut host_batches: Vec<(usize, usize, usize)> = Vec::new();
    let mut start = 0usize;
    while start < keyed.len() {
        let host = keyed[start].0;
        let mut end = start + 1;
        while end < keyed.len() && keyed[end].0 == host && (end - start) < BATCH_SIZE {
            end += 1;
        }
        host_batches.push((host, start, end));
        start = end;
    }

    let nn = n * n;
    let use_chunk_v = dim.saturating_mul(nn).saturating_mul(std::mem::size_of::<f64>()) <= 192 * 1024 * 1024;
    let one_mat_f32_bytes = nn.saturating_mul(std::mem::size_of::<f32>()).max(1);
    let gpu_coord_batch = (GPU_VOUT_MAX_BYTES / one_mat_f32_bytes).clamp(1, 32).min(dim.max(1));
    let full_gpu_vout_bytes = dim.saturating_mul(one_mat_f32_bytes);
    let use_batched_gpu = full_gpu_vout_bytes > GPU_VOUT_MAX_BYTES;
    let effective_batch_dim = if use_batched_gpu { gpu_coord_batch } else { dim };
    let gpu_vout_bytes = effective_batch_dim.saturating_mul(one_mat_f32_bytes);
    let use_gpu_part_a =
        use_gpu && use_f32_gemm && gpu_vout_bytes <= GPU_VOUT_MAX_BYTES && calchem_cuda::is_cuda_available();
    let gpu_kernels = AtomicUsize::new(0);
    let gpu_fallbacks = AtomicUsize::new(0);
    if use_chunk_v || use_gpu_part_a {
        let n_chunks = if use_gpu_part_a {
            if use_batched_gpu {
                4usize.max(active_len.div_ceil(65536))
            } else {
                8usize.max(active_len.div_ceil(32768))
            }
        } else {
            16usize
        };
        let macro_sz = host_batches.len().div_ceil(n_chunks).max(1);
        let chunks: Vec<&[(usize, usize, usize)]> = host_batches.chunks(macro_sz).collect();
        let use_local_gpu_vout =
            use_gpu_part_a && !use_batched_gpu && full_gpu_vout_bytes <= GPU_VOUT_MAX_BYTES;
        let staging_budget_bytes = if use_local_gpu_vout {
            GPU_STAGING_BUDGET_BYTES
        } else {
            GPU_STAGING_BUDGET_BATCHED_BYTES
        };
        let v_out_gpu_lock: Option<Mutex<Vec<f32>>> = if use_gpu_part_a && !use_local_gpu_vout {
            Some(Mutex::new(vec![0.0f32; effective_batch_dim * nn]))
        } else {
            None
        };
        let run_chunks = || chunks.into_par_iter().for_each(|batch_chunk| {
            let mut ws = XcHessBatchWs::new(n_atoms);
            let mut cand_shells = Vec::with_capacity(shells.len());
            let mut local_v = Vec::new();
            let mut chunk_v = if use_chunk_v {
                Some(vec![0.0f64; dim * nn])
            } else {
                None
            };
            let mut gpu_st = if use_gpu_part_a {
                Some(XcHessGpuStaging::default())
            } else {
                None
            };
            let mut local_h = vec![0.0f64; dim * dim];
            let is_mgga = func.is_meta_gga();
            let mut local_v_out = if use_local_gpu_vout {
                vec![0.0f32; effective_batch_dim * nn]
            } else {
                Vec::new()
            };
            let flush_gpu_st = |st: &mut XcHessGpuStaging, local_v_out: &mut [f32]| {
                if st.metas.is_empty() {
                    return;
                }
                let run_batched = |buf: &mut [f32]| -> Option<usize> {
                    let mut cs = 0usize;
                    while cs < dim {
                        let cur_b = effective_batch_dim.min(dim - cs);
                        let slice_len = cur_b * nn;
                        let out_slice = &mut buf[..slice_len];
                        let ok = calchem_cuda::cuda_xc_hess_part_a_f32(
                            &st.metas,
                            &st.tiles,
                            &st.ao_mu,
                            &st.phi,
                            &st.gx,
                            &st.gy,
                            &st.gz,
                            &st.cw_coords,
                            &st.cw_hw,
                            &st.cw_wx,
                            &st.cw_wy,
                            &st.cw_wz,
                            if is_mgga { Some(&st.cw_tau) } else { None },
                            out_slice,
                            cs,
                            cur_b,
                            n,
                        );
                        if !ok {
                            return Some(cs);
                        }
                        gpu_kernels.fetch_add(1, Ordering::Relaxed);
                        for off in 0..cur_b {
                            let coord = cs + off;
                            let src = &out_slice[off * nn..(off + 1) * nn];
                            if !src.iter().any(|&v| v != 0.0) {
                                continue;
                            }
                            if let Ok(mut mat) = v_skel_locks[coord].lock() {
                                let dst = &mut mat.data;
                                for i in 0..n {
                                    let row_off = i * n;
                                    dst[row_off + i] += src[row_off + i] as f64;
                                    for j in 0..i {
                                        let v = src[row_off + j] as f64;
                                        if v != 0.0 {
                                            dst[row_off + j] += v;
                                            dst[j * n + i] += v;
                                        }
                                    }
                                }
                            }
                        }
                        cs += cur_b;
                    }
                    None
                };
                let failed_coord_start = if use_local_gpu_vout {
                    run_batched(local_v_out)
                } else if let Some(ref v_lk) = v_out_gpu_lock {
                    let mut v_out = v_lk.lock().expect("v_out gpu lock");
                    run_batched(&mut v_out)
                } else {
                    Some(0)
                };
                if let Some(fail_cs) = failed_coord_start {
                    gpu_fallbacks.fetch_add(1, Ordering::Relaxed);
                    accum_part_a_cpu_from_staging(st, is_mgga, n, fail_cs, &v_skel_locks);
                }
                if use_local_gpu_vout {
                    st.clear();
                } else {
                    st.clear_and_shrink();
                }
            };
            for &(host, s_idx, e_idx) in batch_chunk {
                ws.clear_points();
                for &(_, _, pt_idx) in &keyed[s_idx..e_idx] {
                    ws.push_point(&grid.points[pt_idx]);
                }
                process_host_batch(
                    mol,
                    n,
                    host,
                    &shells,
                    p_slice,
                    func,
                    &mut ws,
                    &mut cand_shells,
                    &mut local_v,
                    chunk_v.as_deref_mut(),
                    gpu_st.as_mut(),
                    Some(&v_skel_locks),
                    &mut local_h,
                    &timers,
                    use_f32_gemm,
                );
                if chunk_v.is_none() && (!local_v.is_empty() || local_h.iter().any(|&v| v != 0.0)) {
                    flush_to_shared(&mut local_v, &ws.ao_indices, &mut local_h);
                }
                if let Some(ref mut st) = gpu_st {
                    if st.byte_len() >= staging_budget_bytes {
                        let tf = if timers.enabled { Some(std::time::Instant::now()) } else { None };
                        flush_gpu_st(st, &mut local_v_out);
                        if let Some(t) = tf {
                            timers.flush_ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        }
                    }
                }
            }
            let tf = if timers.enabled { Some(std::time::Instant::now()) } else { None };
            if let Some(ref cv) = chunk_v {
                for coord in 0..dim {
                    let src = &cv[coord * nn..(coord + 1) * nn];
                    if !src.iter().any(|&v| v != 0.0) {
                        continue;
                    }
                    if let Ok(mut mat) = v_skel_locks[coord].lock() {
                        let dst = &mut mat.data;
                        for i in 0..n {
                            let row_off = i * n;
                            for j in 0..n {
                                dst[row_off + j] += src[row_off + j] + src[j * n + i];
                            }
                        }
                    }
                }
                if local_h.iter().any(|&v| v != 0.0) {
                    if let Ok(mut hg) = hess_lock.lock() {
                        for (d, &s) in hg.data.iter_mut().zip(local_h.iter()) {
                            *d += s;
                        }
                    }
                }
            }
            if let Some(ref mut st) = gpu_st {
                flush_gpu_st(st, &mut local_v_out);
                st.clear_and_shrink();
            }
            drop(gpu_st);
            drop(local_v_out);
            if let Some(t) = tf {
                timers.flush_ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        });
        if !use_local_gpu_vout && use_gpu_part_a {
            if let Ok(pool) = rayon::ThreadPoolBuilder::new().num_threads(2).build() {
                pool.install(run_chunks);
            } else {
                run_chunks();
            }
        } else {
            run_chunks();
        }
    } else {
        host_batches.into_par_iter().for_each_init(
            || {
                (
                    XcHessBatchWs::new(n_atoms),
                    Vec::with_capacity(shells.len()),
                    Vec::new(),
                    vec![0.0f64; dim * dim],
                )
            },
            |(ws, cand_shells, local_v, local_h), (host, s_idx, e_idx)| {
                ws.clear_points();
                for &(_, _, pt_idx) in &keyed[s_idx..e_idx] {
                    ws.push_point(&grid.points[pt_idx]);
                }
                process_host_batch(
                    mol,
                    n,
                    host,
                    &shells,
                    p_slice,
                    func,
                    ws,
                    cand_shells,
                    local_v,
                    None,
                    None,
                    Some(&v_skel_locks),
                    local_h,
                    &timers,
                    use_f32_gemm,
                );
                flush_to_shared(local_v, &ws.ao_indices, local_h);
            },
        );
    }

    timers.print();
    if timers.enabled {
        eprintln!(
            "[xc_hess_mode] n={n} dim={dim} active={active_len} use_chunk_v={use_chunk_v} use_gpu_part_a={use_gpu_part_a} use_batched={use_batched_gpu} eff_batch={effective_batch_dim} gpu_kernels={} gpu_fallbacks={}",
            gpu_kernels.load(Ordering::Relaxed),
            gpu_fallbacks.load(Ordering::Relaxed),
        );
    }
    let (vs, h) = finalize_shared(v_skel_locks, hess_lock);
    for (dst, src) in f_skel_out.iter_mut().zip(vs) {
        *dst = src;
    }
    (
        h,
        gpu_kernels.load(Ordering::Relaxed),
        gpu_fallbacks.load(Ordering::Relaxed),
    )
}

#[derive(Default)]
struct XcHessGpuStaging {
    metas: Vec<XcHessMetaGpu>,
    tiles: Vec<XcHessTileGpu>,
    ao_mu: Vec<i32>,
    phi: Vec<f32>,
    gx: Vec<f32>,
    gy: Vec<f32>,
    gz: Vec<f32>,
    cw_coords: Vec<i32>,
    cw_hw: Vec<f32>,
    cw_wx: Vec<f32>,
    cw_wy: Vec<f32>,
    cw_wz: Vec<f32>,
    cw_tau: Vec<f32>,
}

impl XcHessGpuStaging {
    #[inline]
    fn byte_len(&self) -> usize {
        self.metas.len() * std::mem::size_of::<XcHessMetaGpu>()
            + self.tiles.len() * std::mem::size_of::<XcHessTileGpu>()
            + (self.ao_mu.len() + self.cw_coords.len()) * std::mem::size_of::<i32>()
            + (self.phi.len()
                + self.gx.len()
                + self.gy.len()
                + self.gz.len()
                + self.cw_hw.len()
                + self.cw_wx.len()
                + self.cw_wy.len()
                + self.cw_wz.len()
                + self.cw_tau.len())
                * std::mem::size_of::<f32>()
    }

    #[inline]
    fn clear(&mut self) {
        self.metas.clear();
        self.tiles.clear();
        self.ao_mu.clear();
        self.phi.clear();
        self.gx.clear();
        self.gy.clear();
        self.gz.clear();
        self.cw_coords.clear();
        self.cw_hw.clear();
        self.cw_wx.clear();
        self.cw_wy.clear();
        self.cw_wz.clear();
        self.cw_tau.clear();
    }
    #[inline]
    fn clear_and_shrink(&mut self) {
        self.clear();
        self.metas.shrink_to_fit();
        self.tiles.shrink_to_fit();
        self.ao_mu.shrink_to_fit();
        self.phi.shrink_to_fit();
        self.gx.shrink_to_fit();
        self.gy.shrink_to_fit();
        self.gz.shrink_to_fit();
        self.cw_coords.shrink_to_fit();
        self.cw_hw.shrink_to_fit();
        self.cw_wx.shrink_to_fit();
        self.cw_wy.shrink_to_fit();
        self.cw_wz.shrink_to_fit();
        self.cw_tau.shrink_to_fit();
    }
}

fn accum_part_a_cpu_from_staging(
    st: &XcHessGpuStaging,
    is_mgga: bool,
    n: usize,
    coord_start: usize,
    v_skel_locks: &[Mutex<Matrix2D>],
) {
    let mut phi_t = Vec::<f32>::new();
    let mut z_left = Vec::<f32>::new();
    let mut wf_mat = Vec::<f32>::new();
    for meta in &st.metas {
        let m = meta.m_ao as usize;
        let b = meta.pt_count as usize;
        let mat_off = meta.mat_offset as usize;
        let cw_off = meta.cw_offset as usize;
        let ao_off = meta.ao_offset as usize;
        let coord_off = meta.coord_offset as usize;
        let n_act = meta.n_act as usize;
        if m == 0 || b == 0 || n_act == 0 {
            continue;
        }
        phi_t.resize(b * m, 0.0);
        for r in 0..m {
            let p_row = &st.phi[mat_off + r * b..mat_off + (r + 1) * b];
            for g in 0..b {
                phi_t[g * m + r] = p_row[g];
            }
        }
        z_left.resize(m * b, 0.0);
        wf_mat.resize(m * m, 0.0);
        let aos = &st.ao_mu[ao_off..ao_off + m];
        for ci in 0..n_act {
            let coord = st.cw_coords[coord_off + ci] as usize;
            if coord < coord_start {
                continue;
            }
            let cwb = cw_off + ci * b;
            let hw = &st.cw_hw[cwb..cwb + b];
            let wx = &st.cw_wx[cwb..cwb + b];
            let wy = &st.cw_wy[cwb..cwb + b];
            let wz = &st.cw_wz[cwb..cwb + b];
            for r in 0..m {
                let row_o = mat_off + r * b;
                let dst = &mut z_left[r * b..(r + 1) * b];
                for g in 0..b {
                    dst[g] = hw[g] * st.phi[row_o + g]
                        + wx[g] * st.gx[row_o + g]
                        + wy[g] * st.gy[row_o + g]
                        + wz[g] * st.gz[row_o + g];
                }
            }
            gemm_nn_into_f32(m, m, b, &z_left, &phi_t, &mut wf_mat);
            if is_mgga {
                let ct = &st.cw_tau[cwb..cwb + b];
                for r in 0..m {
                    let ro = mat_off + r * b;
                    for c in 0..m {
                        let co = mat_off + c * b;
                        let mut ts = 0.0f32;
                        for g in 0..b {
                            ts += ct[g]
                                * (st.gx[ro + g] * st.gx[co + g]
                                    + st.gy[ro + g] * st.gy[co + g]
                                    + st.gz[ro + g] * st.gz[co + g]);
                        }
                        wf_mat[r * m + c] += 0.5 * ts;
                    }
                }
            }
            if let Ok(mut mat) = v_skel_locks[coord].lock() {
                for r in 0..m {
                    let mu = aos[r] as usize;
                    for c in 0..m {
                        let nu = aos[c] as usize;
                        mat.data[mu * n + nu] +=
                            (wf_mat[r * m + c] + wf_mat[c * m + r]) as f64;
                    }
                }
            }
        }
    }
}

fn finalize_shared(
    v_skel_locks: Vec<Mutex<Matrix2D>>,
    hess_lock: Mutex<Matrix2D>,
) -> (Vec<Matrix2D>, Matrix2D) {
    let v_skel: Vec<Matrix2D> = v_skel_locks
        .into_iter()
        .map(|lk| {
            let mut m = lk.into_inner().expect("v_skel lock poisoned");
            let n = m.rows;
            for i in 0..n {
                for j in (i + 1)..n {
                    let avg = 0.5 * (m.data[i * n + j] + m.data[j * n + i]);
                    m.data[i * n + j] = avg;
                    m.data[j * n + i] = avg;
                }
            }
            m
        })
        .collect();
    let mut hess = hess_lock.into_inner().expect("hess lock poisoned");
    let dim = hess.rows;
    for i in 0..dim {
        for j in (i + 1)..dim {
            let avg = 0.5 * (hess.data[i * dim + j] + hess.data[j * dim + i]);
            hess.data[i * dim + j] = avg;
            hess.data[j * dim + i] = avg;
        }
    }
    (v_skel, hess)
}

#[allow(clippy::too_many_arguments)]
fn process_host_batch<'a>(
    mol: &Molecule,
    n: usize,
    host: usize,
    shells: &'a [PrecomputedAoShell],
    p_slice: &[f64],
    func: XcFunctional,
    ws: &mut XcHessBatchWs,
    cand_shells: &mut Vec<&'a PrecomputedAoShell>,
    local_v: &mut Vec<(usize, Vec<f64>)>,
    mut chunk_v: Option<&mut [f64]>,
    mut gpu_part_a: Option<&mut XcHessGpuStaging>,
    v_skel_locks: Option<&[Mutex<Matrix2D>]>,
    local_h: &mut [f64],
    timers: &XcHessTimers,
    use_f32_gemm: bool,
) {
    let n_atoms = mol.atoms.len();
    let dim = 3 * n_atoms;
    let b = ws.coords.len();
    if b == 0 {
        return;
    }

    let mut min_c = [f64::INFINITY; 3];
    let mut max_c = [-f64::INFINITY; 3];
    for c in &ws.coords[..b] {
        for q in 0..3 {
            min_c[q] = min_c[q].min(c[q]);
            max_c[q] = max_c[q].max(c[q]);
        }
    }
    let center = [
        0.5 * (min_c[0] + max_c[0]),
        0.5 * (min_c[1] + max_c[1]),
        0.5 * (min_c[2] + max_c[2]),
    ];
    let r_box = ((max_c[0] - center[0]).powi(2)
        + (max_c[1] - center[1]).powi(2)
        + (max_c[2] - center[2]).powi(2))
    .sqrt();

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

    let stride4 = 4 * b;
    let mb = m * b;
    let m4b = m * stride4;
    let mm = m * m;
    if ws.ao_4b.len() < m4b {
        ws.ao_4b.resize(m4b, 0.0);
        ws.ta_4b.resize(m4b, 0.0);
    }
    for buf in &mut ws.h2 {
        if buf.len() < mb {
            buf.resize(mb, 0.0);
        }
    }
    for buf in &mut ws.d3 {
        if buf.len() < mb {
            buf.resize(mb, 0.0);
        }
    }
    if ws.p_sub.len() < mm {
        ws.p_sub.resize(mm, 0.0);
    }

    {
        let (d0, r) = ws.d3.split_at_mut(1);
        let (d1, r) = r.split_at_mut(1);
        let (d2, r) = r.split_at_mut(1);
        let (d3_b, r) = r.split_at_mut(1);
        let (d4, r) = r.split_at_mut(1);
        let (d5, r) = r.split_at_mut(1);
        let (d6, r) = r.split_at_mut(1);
        let (d7, r) = r.split_at_mut(1);
        let (d8, d9) = r.split_at_mut(1);
        let mut d3_refs: [&mut [f64]; 10] = [
            &mut d0[0][..mb],
            &mut d1[0][..mb],
            &mut d2[0][..mb],
            &mut d3_b[0][..mb],
            &mut d4[0][..mb],
            &mut d5[0][..mb],
            &mut d6[0][..mb],
            &mut d7[0][..mb],
            &mut d8[0][..mb],
            &mut d9[0][..mb],
        ];
        let (h0, hr) = ws.h2.split_at_mut(1);
        let (h1, hr) = hr.split_at_mut(1);
        let (h2_b, hr) = hr.split_at_mut(1);
        let (h3, hr) = hr.split_at_mut(1);
        let (h4, h5) = hr.split_at_mut(1);
        let td = if timers.enabled { Some(std::time::Instant::now()) } else { None };
        eval_shells_deriv3_batch_into(
            cand_shells,
            &ws.coords[..b],
            &mut ws.ao_4b[..m4b],
            &mut h0[0][..mb],
            &mut h1[0][..mb],
            &mut h2_b[0][..mb],
            &mut h3[0][..mb],
            &mut h4[0][..mb],
            &mut h5[0][..mb],
            Some(&mut d3_refs),
        );
        if let Some(t) = td {
            timers.deriv3_ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
    }

    for (r, &mu) in ws.ao_indices.iter().enumerate() {
        let p_row = &p_slice[mu * n..(mu + 1) * n];
        let dst_row = &mut ws.p_sub[r * m..(r + 1) * m];
        for (c, &nu) in ws.ao_indices.iter().enumerate() {
            dst_row[c] = p_row[nu];
        }
    }
    gemm_nn_into(
        m,
        stride4,
        m,
        &ws.p_sub[..mm],
        &ws.ao_4b[..m4b],
        &mut ws.ta_4b[..m4b],
    );

    let mut rho = [0.0f64; BATCH_SIZE];
    let mut gx = [0.0f64; BATCH_SIZE];
    let mut gy = [0.0f64; BATCH_SIZE];
    let mut gz = [0.0f64; BATCH_SIZE];
    for r in 0..m {
        let off = r * stride4;
        let phi_r = &ws.ao_4b[off..off + b];
        let dpx_r = &ws.ao_4b[off + b..off + 2 * b];
        let dpy_r = &ws.ao_4b[off + 2 * b..off + 3 * b];
        let dpz_r = &ws.ao_4b[off + 3 * b..off + 4 * b];
        let s_r = &ws.ta_4b[off..off + b];
        for g in 0..b {
            let s = s_r[g];
            rho[g] += phi_r[g] * s;
            gx[g] += 2.0 * dpx_r[g] * s;
            gy[g] += 2.0 * dpy_r[g] * s;
            gz[g] += 2.0 * dpz_r[g] * s;
        }
    }

    let is_mgga = func.is_meta_gga();
    let mut tau = [0.0f64; BATCH_SIZE];
    if is_mgga {
        for r in 0..m {
            let off = r * stride4;
            let dpx_r = &ws.ao_4b[off + b..off + 2 * b];
            let dpy_r = &ws.ao_4b[off + 2 * b..off + 3 * b];
            let dpz_r = &ws.ao_4b[off + 3 * b..off + 4 * b];
            let tpx_r = &ws.ta_4b[off + b..off + 2 * b];
            let tpy_r = &ws.ta_4b[off + 2 * b..off + 3 * b];
            let tpz_r = &ws.ta_4b[off + 3 * b..off + 4 * b];
            for g in 0..b {
                tau[g] += 0.5 * (dpx_r[g] * tpx_r[g] + dpy_r[g] * tpy_r[g] + dpz_r[g] * tpz_r[g]);
            }
        }
    }

    let mut any_active = false;
    for g in 0..b {
        if rho[g] >= RHO_CUTOFF {
            any_active = true;
            break;
        }
    }
    if !any_active {
        return;
    }

    ws.atom_flag.fill(false);
    ws.nonhost_ao_atoms.clear();
    for &a in &ws.ao_atoms {
        if a != host && !ws.atom_flag[a] {
            ws.atom_flag[a] = true;
            ws.nonhost_ao_atoms.push(a);
        }
    }

    ws.coord_active.fill(false);
    ws.act_coords.clear();
    let c_len = dim * b;
    if ws.c_rho.len() < c_len {
        ws.c_rho.resize(c_len, 0.0);
        ws.c_gx.resize(c_len, 0.0);
        ws.c_gy.resize(c_len, 0.0);
        ws.c_gz.resize(c_len, 0.0);
        ws.c_tau.resize(c_len, 0.0);
    }
    ws.c_rho[..c_len].fill(0.0);
    ws.c_gx[..c_len].fill(0.0);
    ws.c_gy[..c_len].fill(0.0);
    ws.c_gz[..c_len].fill(0.0);
    ws.c_tau[..c_len].fill(0.0);

    let mut w_rho = [0.0f64; BATCH_SIZE];
    let mut w_gx = [0.0f64; BATCH_SIZE];
    let mut w_gy = [0.0f64; BATCH_SIZE];
    let mut w_gz = [0.0f64; BATCH_SIZE];
    let mut w_tau = [0.0f64; BATCH_SIZE];
    let k8 = 8 * b;
    if ws.fn_u_batch.len() < dim * k8 {
        ws.fn_u_batch.resize(dim * k8, 0.0);
        ws.fn_v_batch.resize(dim * k8, 0.0);
    }
    ws.fn_u_batch[..dim * k8].fill(0.0);
    ws.fn_v_batch[..dim * k8].fill(0.0);
    let mut pt_act_coords: Vec<usize> = Vec::with_capacity(dim);

    let tb = if timers.enabled { Some(std::time::Instant::now()) } else { None };
    for g in 0..b {
        let r_tot = rho[g];
        if r_tot < RHO_CUTOFF {
            continue;
        }
        let g_vec = [gx[g], gy[g], gz[g]];
        let gam = g_vec[0] * g_vec[0] + g_vec[1] * g_vec[1] + g_vec[2] * g_vec[2];
        let t_tot = tau[g].max(0.0);
        let xc = eval_xc_rks_mgga_derivs2(func, r_tot, gam, t_tot);

        becke_weight_first_and_second_derivs_into(
            mol,
            host,
            ws.coords[g],
            ws.raw_weights[g],
            &mut ws.becke_scratch,
            &mut ws.becke_derivs,
        );
        let w_g = ws.becke_derivs.weight;

        w_rho[g] = w_g * xc.v_rho;
        let two_wg_vg = 2.0 * w_g * xc.v_gamma;
        w_gx[g] = two_wg_vg * g_vec[0];
        w_gy[g] = two_wg_vg * g_vec[1];
        w_gz[g] = two_wg_vg * g_vec[2];
        w_tau[g] = if is_mgga { 0.5 * w_g * xc.v_tau } else { 0.0 };

        // 1. Collect active coordinates at point g: non-host AO atoms, host atom, and Becke boundary atoms.
        pt_act_coords.clear();
        ws.rho_1.fill(0.0);
        ws.g_1.fill([0.0; 3]);
        ws.tau_1.fill(0.0);
        ws.w_1.fill(0.0);

        for &a in &ws.nonhost_ao_atoms {
            for q in 0..3 {
                let x = a * 3 + q;
                pt_act_coords.push(x);
                if !ws.coord_active[x] {
                    ws.coord_active[x] = true;
                    ws.act_coords.push(x);
                }
            }
        }
        if !ws.nonhost_ao_atoms.is_empty() || !ws.becke_derivs.active_atoms.is_empty() {
            for q in 0..3 {
                let x = host * 3 + q;
                pt_act_coords.push(x);
                if !ws.coord_active[x] {
                    ws.coord_active[x] = true;
                    ws.act_coords.push(x);
                }
            }
        }
        for &a in &ws.becke_derivs.active_atoms {
            let ca = ws.becke_derivs.atom_to_compact[a];
            for q in 0..3 {
                let x = a * 3 + q;
                ws.w_1[x] = ws.becke_derivs.grad_active[ca][q];
                if !ws.coord_active[x] {
                    ws.coord_active[x] = true;
                    ws.act_coords.push(x);
                    pt_act_coords.push(x);
                } else if a != host && !ws.atom_flag[a] {
                    pt_act_coords.push(x);
                }
            }
        }

        // First derivatives of (rho, g_vec, tau) w.r.t. non-host AO coordinates (fixing r_g & P).
        for r in 0..m {
            let a = ws.ao_atoms[r];
            if a == host {
                continue;
            }
            let off4 = r * stride4;
            let s = ws.ta_4b[off4 + g];
            let dphi = [
                ws.ao_4b[off4 + b + g],
                ws.ao_4b[off4 + 2 * b + g],
                ws.ao_4b[off4 + 3 * b + g],
            ];
            let tp = [
                ws.ta_4b[off4 + b + g],
                ws.ta_4b[off4 + 2 * b + g],
                ws.ta_4b[off4 + 3 * b + g],
            ];
            for q in 0..3 {
                let drho_r = -2.0 * s * dphi[q];
                let mut dg_r = [0.0f64; 3];
                let mut dtau_r = 0.0f64;
                for k in 0..3 {
                    let h_qk = ws.h2[d2_idx(q, k)][r * b + g];
                    dg_r[k] = -2.0 * (s * h_qk + tp[k] * dphi[q]);
                    if is_mgga {
                        dtau_r -= h_qk * tp[k];
                    }
                }
                let x_a = a * 3 + q;
                let x_h = host * 3 + q;
                ws.rho_1[x_a] += drho_r;
                ws.rho_1[x_h] -= drho_r;
                for k in 0..3 {
                    ws.g_1[x_a][k] += dg_r[k];
                    ws.g_1[x_h][k] -= dg_r[k];
                }
                ws.tau_1[x_a] += dtau_r;
                ws.tau_1[x_h] -= dtau_r;
            }
        }

        // Accumulate point g functional response vectors into batched GEMM slabs (only over active coords at point g).
        let k_act_w = ws.becke_derivs.active_atoms.len();
        let dim_act_w = 3 * k_act_w;
        let two_wg_vg = 2.0 * w_g * xc.v_gamma;
        for &x in &pt_act_coords {
            let gam_x = 2.0
                * (g_vec[0] * ws.g_1[x][0] + g_vec[1] * ws.g_1[x][1] + g_vec[2] * ws.g_1[x][2]);
            ws.gam_1[x] = gam_x;
            let r_x = ws.rho_1[x];
            let t_x = ws.tau_1[x];
            let wx = ws.w_1[x];
            let fx = xc.v_rho * r_x + xc.v_gamma * gam_x + xc.v_tau * t_x;
            ws.f_1[x] = fx;

            let vr_x = xc.f_rr * r_x + xc.f_rg * gam_x + xc.f_rt * t_x;
            let vg_x = xc.f_rg * r_x + xc.f_gg * gam_x + xc.f_gt * t_x;
            let vt_x = xc.f_rt * r_x + xc.f_gt * gam_x + xc.f_tt * t_x;

            let off_xg = x * b + g;
            ws.c_rho[off_xg] = wx * xc.v_rho + w_g * vr_x;
            ws.c_gx[off_xg] =
                wx * (2.0 * xc.v_gamma * g_vec[0]) + w_g * (2.0 * vg_x * g_vec[0] + 2.0 * xc.v_gamma * ws.g_1[x][0]);
            ws.c_gy[off_xg] =
                wx * (2.0 * xc.v_gamma * g_vec[1]) + w_g * (2.0 * vg_x * g_vec[1] + 2.0 * xc.v_gamma * ws.g_1[x][1]);
            ws.c_gz[off_xg] =
                wx * (2.0 * xc.v_gamma * g_vec[2]) + w_g * (2.0 * vg_x * g_vec[2] + 2.0 * xc.v_gamma * ws.g_1[x][2]);
            if is_mgga {
                ws.c_tau[off_xg] = 0.5 * (wx * xc.v_tau + w_g * vt_x);
            }

            let row_u = &mut ws.fn_u_batch[x * k8..(x + 1) * k8];
            row_u[g] = wx;
            row_u[b + g] = fx;
            row_u[2 * b + g] = ws.g_1[x][0];
            row_u[3 * b + g] = ws.g_1[x][1];
            row_u[4 * b + g] = ws.g_1[x][2];
            row_u[5 * b + g] = r_x;
            row_u[6 * b + g] = gam_x;
            row_u[7 * b + g] = t_x;

            let row_v = &mut ws.fn_v_batch[x * k8..(x + 1) * k8];
            row_v[g] = fx;
            row_v[b + g] = wx;
            row_v[2 * b + g] = two_wg_vg * ws.g_1[x][0];
            row_v[3 * b + g] = two_wg_vg * ws.g_1[x][1];
            row_v[4 * b + g] = two_wg_vg * ws.g_1[x][2];
            row_v[5 * b + g] = w_g * vr_x;
            row_v[6 * b + g] = w_g * vg_x;
            row_v[7 * b + g] = w_g * vt_x;
        }

        // Accumulate pure weight 2nd derivative: w^(xy) f_xc
        for ca in 0..k_act_w {
            let a = ws.becke_derivs.active_atoms[ca];
            for cb in ca..k_act_w {
                let ab = ws.becke_derivs.active_atoms[cb];
                for q1 in 0..3 {
                    let x = a * 3 + q1;
                    let cx_w = ca * 3 + q1;
                    let q2_start = if ca == cb { q1 } else { 0 };
                    for q2 in q2_start..3 {
                        let y = ab * 3 + q2;
                        let cy_w = cb * 3 + q2;
                        let h_w = ws.becke_derivs.hess_active[cx_w * dim_act_w + cy_w] * xc.f_xc;
                        if h_w != 0.0 {
                            local_h[x * dim + y] += h_w;
                            if x != y {
                                local_h[y * dim + x] += h_w;
                            }
                        }
                    }
                }
            }
        }
    }

    // Now contract the batch-level quadrature matrices using BLAS3 gemm!
    if let Some(t) = tb {
        timers.becke_ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    let ta = if timers.enabled { Some(std::time::Instant::now()) } else { None };
    let k_act = ws.act_coords.len();
    if k_act == 0 {
        return;
    }

    if ws.fn_a_cmp.len() < k_act * k8 {
        ws.fn_a_cmp.resize(k_act * k8, 0.0);
        ws.fn_b_cmp.resize(k_act * k8, 0.0);
    }
    if ws.fn_h_cmp.len() < k_act * k_act {
        ws.fn_h_cmp.resize(k_act * k_act, 0.0);
    }
    for (ci, &x) in ws.act_coords.iter().enumerate() {
        ws.fn_a_cmp[ci * k8..(ci + 1) * k8].copy_from_slice(&ws.fn_u_batch[x * k8..(x + 1) * k8]);
        ws.fn_b_cmp[ci * k8..(ci + 1) * k8].copy_from_slice(&ws.fn_v_batch[x * k8..(x + 1) * k8]);
    }
    gemm_nt_into(
        k_act,
        k_act,
        k8,
        &ws.fn_a_cmp[..k_act * k8],
        &ws.fn_b_cmp[..k_act * k8],
        &mut ws.fn_h_cmp[..k_act * k_act],
    );
    for (ci, &x) in ws.act_coords.iter().enumerate() {
        for (cj, &y) in ws.act_coords.iter().enumerate() {
            let v = ws.fn_h_cmp[ci * k_act + cj];
            if v != 0.0 {
                local_h[x * dim + y] += v;
            }
        }
    }

    // --- Part A: Weight/functional-derivative part of V_xc^{[x]} ---
    ws.part_a_coords.clear();
    for &x in &ws.act_coords {
        let cr = &ws.c_rho[x * b..(x + 1) * b];
        let cgx = &ws.c_gx[x * b..(x + 1) * b];
        let cgy = &ws.c_gy[x * b..(x + 1) * b];
        let cgz = &ws.c_gz[x * b..(x + 1) * b];
        let ct = &ws.c_tau[x * b..(x + 1) * b];
        let mut max_c = 0.0f64;
        for g in 0..b {
            let v = cr[g].abs() + cgx[g].abs() + cgy[g].abs() + cgz[g].abs() + if is_mgga { ct[g].abs() } else { 0.0 };
            if v > max_c {
                max_c = v;
            }
        }
        if max_c >= 1e-12 {
            ws.part_a_coords.push(x);
        }
    }
    let kp_act = ws.part_a_coords.len();
    let km = kp_act * m;
    if km > 0 {
        if let Some(st) = gpu_part_a.as_deref_mut() {
            let cb = st.metas.len() as i32;
            let ao_offset = st.ao_mu.len() as i32;
            let mat_offset = st.phi.len() as u64;
            let coord_offset = st.cw_coords.len() as i32;
            let cw_offset = st.cw_hw.len() as u64;
            st.metas.push(XcHessMetaGpu {
                pt_count: b as i32,
                m_ao: m as i32,
                ao_offset,
                n_act: kp_act as i32,
                coord_offset,
                _pad: 0,
                mat_offset,
                cw_offset,
            });
            for i0 in (0..m).step_by(16) {
                for j0 in (0..=i0).step_by(16) {
                    st.tiles.push(XcHessTileGpu {
                        cb,
                        i0: i0 as i32,
                        j0: j0 as i32,
                    });
                }
            }
            st.ao_mu.extend(ws.ao_indices.iter().map(|&mu| mu as i32));
            st.phi.reserve(m * b);
            st.gx.reserve(m * b);
            st.gy.reserve(m * b);
            st.gz.reserve(m * b);
            for r in 0..m {
                let off4 = r * stride4;
                st.phi.extend(ws.ao_4b[off4..off4 + b].iter().map(|&v| v as f32));
                st.gx.extend(ws.ao_4b[off4 + b..off4 + 2 * b].iter().map(|&v| v as f32));
                st.gy.extend(ws.ao_4b[off4 + 2 * b..off4 + 3 * b].iter().map(|&v| v as f32));
                st.gz.extend(ws.ao_4b[off4 + 3 * b..off4 + 4 * b].iter().map(|&v| v as f32));
            }
            for &x in &ws.part_a_coords {
                st.cw_coords.push(x as i32);
                let x_b = x * b;
                st.cw_hw.extend(ws.c_rho[x_b..x_b + b].iter().map(|&v| (0.5 * v) as f32));
                st.cw_wx.extend(ws.c_gx[x_b..x_b + b].iter().map(|&v| v as f32));
                st.cw_wy.extend(ws.c_gy[x_b..x_b + b].iter().map(|&v| v as f32));
                st.cw_wz.extend(ws.c_gz[x_b..x_b + b].iter().map(|&v| v as f32));
                if is_mgga {
                    st.cw_tau.extend(ws.c_tau[x_b..x_b + b].iter().map(|&v| v as f32));
                }
            }
        } else {
            if ws.phi_t.len() < b * m {
                ws.phi_t.resize(b * m, 0.0);
            }
            for c in 0..m {
                let phi_c = &ws.ao_4b[c * stride4..c * stride4 + b];
                for g in 0..b {
                    ws.phi_t[g * m + c] = phi_c[g];
                }
            }
    let nn = n * n;
    if use_f32_gemm {
        const COORD_BLK: usize = 16;
        let blk_coords = kp_act.min(COORD_BLK);
        let blk_km = blk_coords * m;
        if ws.phi_t_f32.len() < b * m {
            ws.phi_t_f32.resize(b * m, 0.0);
        }
        for (dst, &src) in ws.phi_t_f32[..b * m].iter_mut().zip(ws.phi_t[..b * m].iter()) {
            *dst = src as f32;
        }
        if ws.wf_left_f32.len() < blk_km * b {
            ws.wf_left_f32.resize(blk_km * b, 0.0);
        }
        if ws.wf_mat_f32.len() < blk_km * m {
            ws.wf_mat_f32.resize(blk_km * m, 0.0);
        }
        let b3 = 3 * b;
        if is_mgga {
            if ws.tau_right_t_f32.len() < b3 * m {
                ws.tau_right_t_f32.resize(b3 * m, 0.0);
            }
            for c in 0..m {
                let off4 = c * stride4;
                let dpx_c = &ws.ao_4b[off4 + b..off4 + 2 * b];
                let dpy_c = &ws.ao_4b[off4 + 2 * b..off4 + 3 * b];
                let dpz_c = &ws.ao_4b[off4 + 3 * b..off4 + 4 * b];
                for g in 0..b {
                    ws.tau_right_t_f32[g * m + c] = dpx_c[g] as f32;
                    ws.tau_right_t_f32[(b + g) * m + c] = dpy_c[g] as f32;
                    ws.tau_right_t_f32[(2 * b + g) * m + c] = dpz_c[g] as f32;
                }
            }
            if ws.tau_left_f32.len() < blk_km * b3 {
                ws.tau_left_f32.resize(blk_km * b3, 0.0);
            }
            if ws.tau_mat_f32.len() < blk_km * m {
                ws.tau_mat_f32.resize(blk_km * m, 0.0);
            }
        }
        for coord_chunk in ws.part_a_coords.chunks(COORD_BLK) {
            let ck = coord_chunk.len();
            let ckm = ck * m;
            for (ci, &x) in coord_chunk.iter().enumerate() {
                let x_b = x * b;
                let cr = &ws.c_rho[x_b..x_b + b];
                let cgx = &ws.c_gx[x_b..x_b + b];
                let cgy = &ws.c_gy[x_b..x_b + b];
                let cgz = &ws.c_gz[x_b..x_b + b];
                let ci_base = ci * m;
                for r in 0..m {
                    let off4 = r * stride4;
                    let phi_r = &ws.ao_4b[off4..off4 + b];
                    let dpx_r = &ws.ao_4b[off4 + b..off4 + 2 * b];
                    let dpy_r = &ws.ao_4b[off4 + 2 * b..off4 + 3 * b];
                    let dpz_r = &ws.ao_4b[off4 + 3 * b..off4 + 4 * b];
                    let dst = &mut ws.wf_left_f32[(ci_base + r) * b..(ci_base + r + 1) * b];
                    for g in 0..b {
                        dst[g] = (0.5 * cr[g] * phi_r[g]
                            + cgx[g] * dpx_r[g]
                            + cgy[g] * dpy_r[g]
                            + cgz[g] * dpz_r[g]) as f32;
                    }
                }
            }
            gemm_nn_into_f32(
                ckm,
                m,
                b,
                &ws.wf_left_f32[..ckm * b],
                &ws.phi_t_f32[..b * m],
                &mut ws.wf_mat_f32[..ckm * m],
            );
            if is_mgga {
                for (ci, &x) in coord_chunk.iter().enumerate() {
                    let ct = &ws.c_tau[x * b..(x + 1) * b];
                    for r in 0..m {
                        let off4 = r * stride4;
                        let dpx_r = &ws.ao_4b[off4 + b..off4 + 2 * b];
                        let dpy_r = &ws.ao_4b[off4 + 2 * b..off4 + 3 * b];
                        let dpz_r = &ws.ao_4b[off4 + 3 * b..off4 + 4 * b];
                        let dst = &mut ws.tau_left_f32[(ci * m + r) * b3..(ci * m + r + 1) * b3];
                        for g in 0..b {
                            let ctv = ct[g] as f32;
                            dst[g] = ctv * (dpx_r[g] as f32);
                            dst[b + g] = ctv * (dpy_r[g] as f32);
                            dst[2 * b + g] = ctv * (dpz_r[g] as f32);
                        }
                    }
                }
                gemm_nn_into_f32(
                    ckm,
                    m,
                    b3,
                    &ws.tau_left_f32[..ckm * b3],
                    &ws.tau_right_t_f32[..b3 * m],
                    &mut ws.tau_mat_f32[..ckm * m],
                );
                for (ci, &coord) in coord_chunk.iter().enumerate() {
                    let base = ci * mm;
                    if let Some(ref mut cv) = chunk_v {
                        let mat = &mut cv[coord * nn..(coord + 1) * nn];
                        for r in 0..m {
                            let mu = ws.ao_indices[r];
                            let row_off = mu * n;
                            let src_w = &ws.wf_mat_f32[base + r * m..base + (r + 1) * m];
                            let src_t = &ws.tau_mat_f32[base + r * m..base + (r + 1) * m];
                            for c in 0..m {
                                let nu = ws.ao_indices[c];
                                mat[row_off + nu] += (src_w[c] as f64) + 0.5 * (src_t[c] as f64);
                            }
                        }
                    } else if let Some(locks) = v_skel_locks {
                        if let Ok(mut mat) = locks[coord].lock() {
                            let d = &mut mat.data;
                            for r in 0..m {
                                let mu = ws.ao_indices[r];
                                let row_off = mu * n;
                                let src_w = &ws.wf_mat_f32[base + r * m..base + (r + 1) * m];
                                let src_t = &ws.tau_mat_f32[base + r * m..base + (r + 1) * m];
                                for c in 0..m {
                                    let nu = ws.ao_indices[c];
                                    let val = (src_w[c] as f64) + 0.5 * (src_t[c] as f64);
                                    d[row_off + nu] += val;
                                    d[nu * n + mu] += val;
                                }
                            }
                        }
                    } else {
                        let mut sub = vec![0.0f64; mm];
                        for r in 0..m {
                            for c in 0..m {
                                sub[r * m + c] = (ws.wf_mat_f32[base + r * m + c] as f64)
                                    + (ws.wf_mat_f32[base + c * m + r] as f64)
                                    + (ws.tau_mat_f32[base + r * m + c] as f64);
                            }
                        }
                        local_v.push((coord, sub));
                    }
                }
            } else {
                for (ci, &coord) in coord_chunk.iter().enumerate() {
                    let base = ci * mm;
                    if let Some(ref mut cv) = chunk_v {
                        let mat = &mut cv[coord * nn..(coord + 1) * nn];
                        for r in 0..m {
                            let mu = ws.ao_indices[r];
                            let row_off = mu * n;
                            let src_w = &ws.wf_mat_f32[base + r * m..base + (r + 1) * m];
                            for c in 0..m {
                                let nu = ws.ao_indices[c];
                                mat[row_off + nu] += src_w[c] as f64;
                            }
                        }
                    } else if let Some(locks) = v_skel_locks {
                        if let Ok(mut mat) = locks[coord].lock() {
                            let d = &mut mat.data;
                            for r in 0..m {
                                let mu = ws.ao_indices[r];
                                let row_off = mu * n;
                                let src_w = &ws.wf_mat_f32[base + r * m..base + (r + 1) * m];
                                for c in 0..m {
                                    let nu = ws.ao_indices[c];
                                    let val = src_w[c] as f64;
                                    d[row_off + nu] += val;
                                    d[nu * n + mu] += val;
                                }
                            }
                        }
                    } else {
                        let mut sub = vec![0.0f64; mm];
                        for r in 0..m {
                            for c in 0..m {
                                sub[r * m + c] = (ws.wf_mat_f32[base + r * m + c] as f64)
                                    + (ws.wf_mat_f32[base + c * m + r] as f64);
                            }
                        }
                        local_v.push((coord, sub));
                    }
                }
            }
        }
    } else {
    if ws.wf_left.len() < km * b {
        ws.wf_left.resize(km * b, 0.0);
    }
    if ws.wf_mat.len() < km * m {
        ws.wf_mat.resize(km * m, 0.0);
    }
    for (ci, &x) in ws.part_a_coords.iter().enumerate() {
        let x_b = x * b;
        let cr = &ws.c_rho[x_b..x_b + b];
        let cgx = &ws.c_gx[x_b..x_b + b];
        let cgy = &ws.c_gy[x_b..x_b + b];
        let cgz = &ws.c_gz[x_b..x_b + b];
        let ci_base = ci * m;
        for r in 0..m {
            let off4 = r * stride4;
            let phi_r = &ws.ao_4b[off4..off4 + b];
            let dpx_r = &ws.ao_4b[off4 + b..off4 + 2 * b];
            let dpy_r = &ws.ao_4b[off4 + 2 * b..off4 + 3 * b];
            let dpz_r = &ws.ao_4b[off4 + 3 * b..off4 + 4 * b];
            let dst = &mut ws.wf_left[(ci_base + r) * b..(ci_base + r + 1) * b];
            for g in 0..b {
                dst[g] = 0.5 * cr[g] * phi_r[g]
                    + cgx[g] * dpx_r[g]
                    + cgy[g] * dpy_r[g]
                    + cgz[g] * dpz_r[g];
            }
        }
    }
    gemm_nn_into(
        km,
        m,
        b,
        &ws.wf_left[..km * b],
        &ws.phi_t[..b * m],
        &mut ws.wf_mat[..km * m],
    );

    if is_mgga {
        let b3 = 3 * b;
        if ws.tau_left.len() < km * b3 {
            ws.tau_left.resize(km * b3, 0.0);
        }
        if ws.tau_right_t.len() < b3 * m {
            ws.tau_right_t.resize(b3 * m, 0.0);
        }
        for c in 0..m {
            let off4 = c * stride4;
            let dpx_c = &ws.ao_4b[off4 + b..off4 + 2 * b];
            let dpy_c = &ws.ao_4b[off4 + 2 * b..off4 + 3 * b];
            let dpz_c = &ws.ao_4b[off4 + 3 * b..off4 + 4 * b];
            for g in 0..b {
                ws.tau_right_t[g * m + c] = dpx_c[g];
                ws.tau_right_t[(b + g) * m + c] = dpy_c[g];
                ws.tau_right_t[(2 * b + g) * m + c] = dpz_c[g];
            }
        }
        for (ci, &x) in ws.part_a_coords.iter().enumerate() {
            let ct = &ws.c_tau[x * b..(x + 1) * b];
            for r in 0..m {
                let off4 = r * stride4;
                let dpx_r = &ws.ao_4b[off4 + b..off4 + 2 * b];
                let dpy_r = &ws.ao_4b[off4 + 2 * b..off4 + 3 * b];
                let dpz_r = &ws.ao_4b[off4 + 3 * b..off4 + 4 * b];
                let dst = &mut ws.tau_left[(ci * m + r) * b3..(ci * m + r + 1) * b3];
                for g in 0..b {
                    let ctv = ct[g];
                    dst[g] = ctv * dpx_r[g];
                    dst[b + g] = ctv * dpy_r[g];
                    dst[2 * b + g] = ctv * dpz_r[g];
                }
            }
        }
        let mut tau_mat = vec![0.0f64; km * m];
        gemm_nn_into(
            km,
            m,
            b3,
            &ws.tau_left[..km * b3],
            &ws.tau_right_t[..b3 * m],
            &mut tau_mat,
        );
        for (ci, &coord) in ws.part_a_coords.iter().enumerate() {
            let base = ci * mm;
            if let Some(ref mut cv) = chunk_v {
                let mat = &mut cv[coord * nn..(coord + 1) * nn];
                for r in 0..m {
                    let mu = ws.ao_indices[r];
                    let row_off = mu * n;
                    let src_w = &ws.wf_mat[base + r * m..base + (r + 1) * m];
                    let src_t = &tau_mat[base + r * m..base + (r + 1) * m];
                    for c in 0..m {
                        let nu = ws.ao_indices[c];
                        mat[row_off + nu] += src_w[c] + 0.5 * src_t[c];
                    }
                }
            } else if let Some(locks) = v_skel_locks {
                if let Ok(mut mat) = locks[coord].lock() {
                    let d = &mut mat.data;
                    for r in 0..m {
                        let mu = ws.ao_indices[r];
                        let row_off = mu * n;
                        let src_w = &ws.wf_mat[base + r * m..base + (r + 1) * m];
                        let src_t = &tau_mat[base + r * m..base + (r + 1) * m];
                        for c in 0..m {
                            let nu = ws.ao_indices[c];
                            let val = src_w[c] + 0.5 * src_t[c];
                            d[row_off + nu] += val;
                            d[nu * n + mu] += val;
                        }
                    }
                }
            } else {
                let mut sub = vec![0.0f64; mm];
                for r in 0..m {
                    for c in 0..m {
                        sub[r * m + c] =
                            ws.wf_mat[base + r * m + c] + ws.wf_mat[base + c * m + r] + tau_mat[base + r * m + c];
                    }
                }
                local_v.push((coord, sub));
            }
        }
    } else {
        for (ci, &coord) in ws.part_a_coords.iter().enumerate() {
            let base = ci * mm;
            if let Some(ref mut cv) = chunk_v {
                let mat = &mut cv[coord * nn..(coord + 1) * nn];
                for r in 0..m {
                    let mu = ws.ao_indices[r];
                    let row_off = mu * n;
                    let src_w = &ws.wf_mat[base + r * m..base + (r + 1) * m];
                    for c in 0..m {
                        let nu = ws.ao_indices[c];
                        mat[row_off + nu] += src_w[c];
                    }
                }
            } else if let Some(locks) = v_skel_locks {
                if let Ok(mut mat) = locks[coord].lock() {
                    let d = &mut mat.data;
                    for r in 0..m {
                        let mu = ws.ao_indices[r];
                        let row_off = mu * n;
                        let src_w = &ws.wf_mat[base + r * m..base + (r + 1) * m];
                        for c in 0..m {
                            let nu = ws.ao_indices[c];
                            let val = src_w[c];
                            d[row_off + nu] += val;
                            d[nu * n + mu] += val;
                        }
                    }
                }
            } else {
                let mut sub = vec![0.0f64; mm];
                for r in 0..m {
                    for c in 0..m {
                        sub[r * m + c] = ws.wf_mat[base + r * m + c] + ws.wf_mat[base + c * m + r];
                    }
                }
                local_v.push((coord, sub));
            }
        }
    }
    }
    }
    }

    // --- Part B: Pure AO-derivative contribution to V_xc^{[x]} and E_xc^{(xy)} ---
    if let Some(t) = ta {
        timers.part_a_ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    if ws.nonhost_ao_atoms.is_empty() {
        return;
    }
    let tbc = if timers.enabled { Some(std::time::Instant::now()) } else { None };

    // Build A[(r, q), c] via (3m x 4b) * (4b x m) = 3m x m
    let m3 = 3 * m;
    if use_f32_gemm {
        if ws.ao_left_f32.len() < m3 * stride4 {
            ws.ao_left_f32.resize(m3 * stride4, 0.0);
        }
        if ws.ao_right_t_f32.len() < stride4 * m {
            ws.ao_right_t_f32.resize(stride4 * m, 0.0);
        }
        if ws.ao_mat_f32.len() < m3 * m {
            ws.ao_mat_f32.resize(m3 * m, 0.0);
        }
        if ws.ao_mat.len() < m3 * m {
            ws.ao_mat.resize(m3 * m, 0.0);
        }
        for c in 0..m {
            let src = &ws.ao_4b[c * stride4..(c + 1) * stride4];
            for k4 in 0..stride4 {
                ws.ao_right_t_f32[k4 * m + c] = src[k4] as f32;
            }
        }
        for r in 0..m {
            let off4 = r * stride4;
            let dphi = [
                &ws.ao_4b[off4 + b..off4 + 2 * b],
                &ws.ao_4b[off4 + 2 * b..off4 + 3 * b],
                &ws.ao_4b[off4 + 3 * b..off4 + 4 * b],
            ];
            for q in 0..3 {
                let dst = &mut ws.ao_left_f32[(r * 3 + q) * stride4..(r * 3 + q + 1) * stride4];
                let hqx = &ws.h2[d2_idx(q, 0)][r * b..(r + 1) * b];
                let hqy = &ws.h2[d2_idx(q, 1)][r * b..(r + 1) * b];
                let hqz = &ws.h2[d2_idx(q, 2)][r * b..(r + 1) * b];
                let dq = dphi[q];
                for g in 0..b {
                    dst[g] = -(w_rho[g] * dq[g] + w_gx[g] * hqx[g] + w_gy[g] * hqy[g] + w_gz[g] * hqz[g]) as f32;
                    dst[b + g] = -(w_gx[g] * dq[g] + w_tau[g] * hqx[g]) as f32;
                    dst[2 * b + g] = -(w_gy[g] * dq[g] + w_tau[g] * hqy[g]) as f32;
                    dst[3 * b + g] = -(w_gz[g] * dq[g] + w_tau[g] * hqz[g]) as f32;
                }
            }
        }
        gemm_nn_into_f32(
            m3,
            m,
            stride4,
            &ws.ao_left_f32[..m3 * stride4],
            &ws.ao_right_t_f32[..stride4 * m],
            &mut ws.ao_mat_f32[..m3 * m],
        );
        for (dst, &src) in ws.ao_mat[..m3 * m].iter_mut().zip(ws.ao_mat_f32[..m3 * m].iter()) {
            *dst = src as f64;
        }
    } else {
        if ws.ao_left.len() < m3 * stride4 {
            ws.ao_left.resize(m3 * stride4, 0.0);
        }
        if ws.ao_right_t.len() < stride4 * m {
            ws.ao_right_t.resize(stride4 * m, 0.0);
        }
        if ws.ao_mat.len() < m3 * m {
            ws.ao_mat.resize(m3 * m, 0.0);
        }
        for c in 0..m {
            let src = &ws.ao_4b[c * stride4..(c + 1) * stride4];
            for k4 in 0..stride4 {
                ws.ao_right_t[k4 * m + c] = src[k4];
            }
        }
        for r in 0..m {
            let off4 = r * stride4;
            let dphi = [
                &ws.ao_4b[off4 + b..off4 + 2 * b],
                &ws.ao_4b[off4 + 2 * b..off4 + 3 * b],
                &ws.ao_4b[off4 + 3 * b..off4 + 4 * b],
            ];
            for q in 0..3 {
                let dst = &mut ws.ao_left[(r * 3 + q) * stride4..(r * 3 + q + 1) * stride4];
                let hqx = &ws.h2[d2_idx(q, 0)][r * b..(r + 1) * b];
                let hqy = &ws.h2[d2_idx(q, 1)][r * b..(r + 1) * b];
                let hqz = &ws.h2[d2_idx(q, 2)][r * b..(r + 1) * b];
                let dq = dphi[q];
                for g in 0..b {
                    dst[g] = -(w_rho[g] * dq[g] + w_gx[g] * hqx[g] + w_gy[g] * hqy[g] + w_gz[g] * hqz[g]);
                    dst[b + g] = -(w_gx[g] * dq[g] + w_tau[g] * hqx[g]);
                    dst[2 * b + g] = -(w_gy[g] * dq[g] + w_tau[g] * hqy[g]);
                    dst[3 * b + g] = -(w_gz[g] * dq[g] + w_tau[g] * hqz[g]);
                }
            }
        }
        gemm_nn_into(
            m3,
            m,
            stride4,
            &ws.ao_left[..m3 * stride4],
            &ws.ao_right_t[..stride4 * m],
            &mut ws.ao_mat[..m3 * m],
        );
    }

    // Scatter A[(r, q), c] into non-host atoms and subtract onto host atom
    let nn = n * n;
    for &a in &ws.nonhost_ao_atoms {
        for q in 0..3 {
            if let Some(ref mut cv) = chunk_v {
                let a_coord = a * 3 + q;
                let h_coord = host * 3 + q;
                let (mat_a_off, mat_h_off) = (a_coord * nn, h_coord * nn);
                for r in 0..m {
                    if ws.ao_atoms[r] != a {
                        continue;
                    }
                    let mu = ws.ao_indices[r];
                    let row_off = mu * n;
                    let row = &ws.ao_mat[(r * 3 + q) * m..(r * 3 + q + 1) * m];
                    for c in 0..m {
                        let nu = ws.ao_indices[c];
                        let val = row[c];
                        let idx1 = row_off + nu;
                        cv[mat_a_off + idx1] += val;
                        cv[mat_h_off + idx1] -= val;
                    }
                }
            } else if let Some(locks) = v_skel_locks {
                let a_coord = a * 3 + q;
                let h_coord = host * 3 + q;
                let mut any_nz = false;
                for r in 0..m {
                    if ws.ao_atoms[r] == a {
                        any_nz = true;
                        break;
                    }
                }
                if any_nz {
                    if let Ok(mut mat_a) = locks[a_coord].lock() {
                        let d = &mut mat_a.data;
                        for r in 0..m {
                            if ws.ao_atoms[r] != a {
                                continue;
                            }
                            let mu = ws.ao_indices[r];
                            let row_off = mu * n;
                            let row = &ws.ao_mat[(r * 3 + q) * m..(r * 3 + q + 1) * m];
                            for c in 0..m {
                                let nu = ws.ao_indices[c];
                                let val = row[c];
                                d[row_off + nu] += val;
                                d[nu * n + mu] += val;
                            }
                        }
                    }
                    if let Ok(mut mat_h) = locks[h_coord].lock() {
                        let d = &mut mat_h.data;
                        for r in 0..m {
                            if ws.ao_atoms[r] != a {
                                continue;
                            }
                            let mu = ws.ao_indices[r];
                            let row_off = mu * n;
                            let row = &ws.ao_mat[(r * 3 + q) * m..(r * 3 + q + 1) * m];
                            for c in 0..m {
                                let nu = ws.ao_indices[c];
                                let val = row[c];
                                d[row_off + nu] -= val;
                                d[nu * n + mu] -= val;
                            }
                        }
                    }
                }
            } else {
                let mut sub_a = vec![0.0f64; mm];
                let mut any_nz = false;
                for r in 0..m {
                    if ws.ao_atoms[r] != a {
                        continue;
                    }
                    any_nz = true;
                    let row = &ws.ao_mat[(r * 3 + q) * m..(r * 3 + q + 1) * m];
                    for c in 0..m {
                        let val = row[c];
                        sub_a[r * m + c] += val;
                        sub_a[c * m + r] += val;
                    }
                }
                if any_nz {
                    if let Some(pos) = local_v.iter().position(|(k, _)| *k == a * 3 + q) {
                        for (dst, src) in local_v[pos].1.iter_mut().zip(sub_a.iter()) {
                            *dst += *src;
                        }
                    } else {
                        local_v.push((a * 3 + q, sub_a.clone()));
                    }
                    let h_coord = host * 3 + q;
                    if let Some(pos_h) = local_v.iter().position(|(k, _)| *k == h_coord) {
                        for (dst, src) in local_v[pos_h].1.iter_mut().zip(sub_a.iter()) {
                            *dst -= *src;
                        }
                    } else {
                        let neg: Vec<f64> = sub_a.iter().map(|v| -v).collect();
                        local_v.push((h_coord, neg));
                    }
                }
            }
        }
    }

    // --- Part C: Pure AO 2nd-derivative contribution to E_xc^{(xy)} ---
    ws.h_nonhost[..dim * dim].fill(0.0);

    // C1: Same-atom 2nd derivative of single orbital phi_r (O(m * b))
    for r in 0..m {
        let a = ws.ao_atoms[r];
        if a == host {
            continue;
        }
        let off4 = r * stride4;
        let sr = &ws.ta_4b[off4..off4 + b];
        let tpx = &ws.ta_4b[off4 + b..off4 + 2 * b];
        let tpy = &ws.ta_4b[off4 + 2 * b..off4 + 3 * b];
        let tpz = &ws.ta_4b[off4 + 3 * b..off4 + 4 * b];
        for q in 0..3 {
            let x = a * 3 + q;
            for p in q..3 {
                let y = a * 3 + p;
                let hqp = &ws.h2[d2_idx(q, p)][r * b..(r + 1) * b];
                let d3_qpx = &ws.d3[d3_idx(q, p, 0)][r * b..(r + 1) * b];
                let d3_qpy = &ws.d3[d3_idx(q, p, 1)][r * b..(r + 1) * b];
                let d3_qpz = &ws.d3[d3_idx(q, p, 2)][r * b..(r + 1) * b];
                let mut sum_qp = 0.0f64;
                for g in 0..b {
                    let s = sr[g];
                    let w_grad_d3 = w_gx[g] * d3_qpx[g] + w_gy[g] * d3_qpy[g] + w_gz[g] * d3_qpz[g];
                    let w_grad_h2 = w_gx[g] * tpx[g] + w_gy[g] * tpy[g] + w_gz[g] * tpz[g];
                    let mut term = (w_rho[g] * hqp[g] + w_grad_d3) * s + hqp[g] * w_grad_h2;
                    if is_mgga {
                        term += w_tau[g] * (d3_qpx[g] * tpx[g] + d3_qpy[g] * tpy[g] + d3_qpz[g] * tpz[g]);
                    }
                    sum_qp += 2.0 * term;
                }
                ws.h_nonhost[x * dim + y] += sum_qp;
                if x != y {
                    ws.h_nonhost[y * dim + x] += sum_qp;
                }
            }
        }
    }

    // C2: Cross-AO term M_cross[(r, q), (c, p)] via (3m x b)*(b x 3m) + optional (3m x 3b)*(3b x 3m)
    if use_f32_gemm {
        if ws.ao_left_f32.len() < m3 * b {
            ws.ao_left_f32.resize(m3 * b, 0.0);
        }
        if ws.ao_right_t_f32.len() < b * m3 {
            ws.ao_right_t_f32.resize(b * m3, 0.0);
        }
        if ws.wf_mat_f32.len() < m3 * m3 {
            ws.wf_mat_f32.resize(m3 * m3, 0.0);
        }
        if ws.cross_mat.len() < m3 * m3 {
            ws.cross_mat.resize(m3 * m3, 0.0);
        }
        for r in 0..m {
            let off4 = r * stride4;
            let dphi = [
                &ws.ao_4b[off4 + b..off4 + 2 * b],
                &ws.ao_4b[off4 + 2 * b..off4 + 3 * b],
                &ws.ao_4b[off4 + 3 * b..off4 + 4 * b],
            ];
            for q in 0..3 {
                let row_idx = r * 3 + q;
                let dq = dphi[q];
                let hqx = &ws.h2[d2_idx(q, 0)][r * b..(r + 1) * b];
                let hqy = &ws.h2[d2_idx(q, 1)][r * b..(r + 1) * b];
                let hqz = &ws.h2[d2_idx(q, 2)][r * b..(r + 1) * b];
                let dst_l = &mut ws.ao_left_f32[row_idx * b..(row_idx + 1) * b];
                for g in 0..b {
                    dst_l[g] = (0.5 * w_rho[g] * dq[g] + w_gx[g] * hqx[g] + w_gy[g] * hqy[g] + w_gz[g] * hqz[g]) as f32;
                    ws.ao_right_t_f32[g * m3 + row_idx] = dq[g] as f32;
                }
            }
        }
        gemm_nn_into_f32(
            m3,
            m3,
            b,
            &ws.ao_left_f32[..m3 * b],
            &ws.ao_right_t_f32[..b * m3],
            &mut ws.wf_mat_f32[..m3 * m3],
        );
        for i in 0..m3 {
            for j in i..m3 {
                let s = (ws.wf_mat_f32[i * m3 + j] + ws.wf_mat_f32[j * m3 + i]) as f64;
                ws.cross_mat[i * m3 + j] = s;
                ws.cross_mat[j * m3 + i] = s;
            }
        }
        if is_mgga {
            let b3 = 3 * b;
            if ws.tau_left_f32.len() < m3 * b3 {
                ws.tau_left_f32.resize(m3 * b3, 0.0);
            }
            if ws.tau_right_t_f32.len() < b3 * m3 {
                ws.tau_right_t_f32.resize(b3 * m3, 0.0);
            }
            for r in 0..m {
                for q in 0..3 {
                    let row_idx = r * 3 + q;
                    let hqx = &ws.h2[d2_idx(q, 0)][r * b..(r + 1) * b];
                    let hqy = &ws.h2[d2_idx(q, 1)][r * b..(r + 1) * b];
                    let hqz = &ws.h2[d2_idx(q, 2)][r * b..(r + 1) * b];
                    let dst = &mut ws.tau_left_f32[row_idx * b3..(row_idx + 1) * b3];
                    for g in 0..b {
                        let wt = w_tau[g];
                        dst[g] = (wt * hqx[g]) as f32;
                        dst[b + g] = (wt * hqy[g]) as f32;
                        dst[2 * b + g] = (wt * hqz[g]) as f32;
                        ws.tau_right_t_f32[g * m3 + row_idx] = hqx[g] as f32;
                        ws.tau_right_t_f32[(b + g) * m3 + row_idx] = hqy[g] as f32;
                        ws.tau_right_t_f32[(2 * b + g) * m3 + row_idx] = hqz[g] as f32;
                    }
                }
            }
            if ws.tau_mat_f32.len() < m3 * m3 {
                ws.tau_mat_f32.resize(m3 * m3, 0.0);
            }
            gemm_nn_into_f32(
                m3,
                m3,
                b3,
                &ws.tau_left_f32[..m3 * b3],
                &ws.tau_right_t_f32[..b3 * m3],
                &mut ws.tau_mat_f32[..m3 * m3],
            );
            for (dst, &src) in ws.cross_mat[..m3 * m3]
                .iter_mut()
                .zip(ws.tau_mat_f32[..m3 * m3].iter())
            {
                *dst += src as f64;
            }
        }
    } else {
        if ws.cross_left.len() < m3 * b {
            ws.cross_left.resize(m3 * b, 0.0);
            ws.cross_right_t.resize(b * m3, 0.0);
        }
        if ws.cross_mat.len() < m3 * m3 {
            ws.cross_mat.resize(m3 * m3, 0.0);
        }
        for r in 0..m {
            let off4 = r * stride4;
            let dphi = [
                &ws.ao_4b[off4 + b..off4 + 2 * b],
                &ws.ao_4b[off4 + 2 * b..off4 + 3 * b],
                &ws.ao_4b[off4 + 3 * b..off4 + 4 * b],
            ];
            for q in 0..3 {
                let row_idx = r * 3 + q;
                let dq = dphi[q];
                let hqx = &ws.h2[d2_idx(q, 0)][r * b..(r + 1) * b];
                let hqy = &ws.h2[d2_idx(q, 1)][r * b..(r + 1) * b];
                let hqz = &ws.h2[d2_idx(q, 2)][r * b..(r + 1) * b];
                let dst_l = &mut ws.cross_left[row_idx * b..(row_idx + 1) * b];
                for g in 0..b {
                    dst_l[g] = 0.5 * w_rho[g] * dq[g] + w_gx[g] * hqx[g] + w_gy[g] * hqy[g] + w_gz[g] * hqz[g];
                    ws.cross_right_t[g * m3 + row_idx] = dq[g];
                }
            }
        }
        gemm_nn_into(
            m3,
            m3,
            b,
            &ws.cross_left[..m3 * b],
            &ws.cross_right_t[..b * m3],
            &mut ws.cross_mat[..m3 * m3],
        );
        // Symmetrize cross_mat in place to get T1 + T2
        for i in 0..m3 {
            for j in i..m3 {
                let s = ws.cross_mat[i * m3 + j] + ws.cross_mat[j * m3 + i];
                ws.cross_mat[i * m3 + j] = s;
                ws.cross_mat[j * m3 + i] = s;
            }
        }
        if is_mgga {
            let b3 = 3 * b;
            if ws.tau_left.len() < m3 * b3 {
                ws.tau_left.resize(m3 * b3, 0.0);
            }
            if ws.tau_right_t.len() < b3 * m3 {
                ws.tau_right_t.resize(b3 * m3, 0.0);
            }
            for r in 0..m {
                for q in 0..3 {
                    let row_idx = r * 3 + q;
                    let hqx = &ws.h2[d2_idx(q, 0)][r * b..(r + 1) * b];
                    let hqy = &ws.h2[d2_idx(q, 1)][r * b..(r + 1) * b];
                    let hqz = &ws.h2[d2_idx(q, 2)][r * b..(r + 1) * b];
                    let dst = &mut ws.tau_left[row_idx * b3..(row_idx + 1) * b3];
                    for g in 0..b {
                        let wt = w_tau[g];
                        dst[g] = wt * hqx[g];
                        dst[b + g] = wt * hqy[g];
                        dst[2 * b + g] = wt * hqz[g];
                        ws.tau_right_t[g * m3 + row_idx] = hqx[g];
                        ws.tau_right_t[(b + g) * m3 + row_idx] = hqy[g];
                        ws.tau_right_t[(2 * b + g) * m3 + row_idx] = hqz[g];
                    }
                }
            }
            if ws.t3_mat.len() < m3 * m3 {
                ws.t3_mat.resize(m3 * m3, 0.0);
            }
            gemm_nn_into(
                m3,
                m3,
                b3,
                &ws.tau_left[..m3 * b3],
                &ws.tau_right_t[..b3 * m3],
                &mut ws.t3_mat[..m3 * m3],
            );
            for (dst, src) in ws.cross_mat[..m3 * m3]
                .iter_mut()
                .zip(ws.t3_mat[..m3 * m3].iter())
            {
                *dst += *src;
            }
        }
    }

    for r in 0..m {
        let a = ws.ao_atoms[r];
        if a == host {
            continue;
        }
        for c in 0..m {
            let ab = ws.ao_atoms[c];
            if ab == host {
                continue;
            }
            let two_p = 2.0 * ws.p_sub[r * m + c];
            if two_p == 0.0 {
                continue;
            }
            for q in 0..3 {
                let x = a * 3 + q;
                let row_off = (r * 3 + q) * m3 + c * 3;
                for p in 0..3 {
                    let y = ab * 3 + p;
                    ws.h_nonhost[x * dim + y] += two_p * ws.cross_mat[row_off + p];
                }
            }
        }
    }

    // Reconstruct host row/column of h_nonhost via translational invariance and accumulate into local_h
    for a in 0..n_atoms {
        if a == host {
            continue;
        }
        for q in 0..3 {
            let x = a * 3 + q;
            for ab in 0..n_atoms {
                if ab == host {
                    continue;
                }
                for p in 0..3 {
                    let y = ab * 3 + p;
                    let val = ws.h_nonhost[x * dim + y];
                    local_h[x * dim + y] += val;
                    let hx = host * 3 + q;
                    let hy = host * 3 + p;
                    local_h[hx * dim + y] -= val;
                    local_h[x * dim + hy] -= val;
                    local_h[hx * dim + hy] += val;
                }
            }
        }
    }
    if let Some(t) = tbc {
        timers.part_bc_ns.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use calchem_basis::BasisSet;
    use calchem_model::Atom;

    use crate::grid::GridLevel;
    use crate::vxc::{evaluate_vxc_rks, xc_nuclear_gradient};

    fn test_water() -> Molecule {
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

    fn make_non_trivial_density(n_ao: usize) -> Matrix2D {
        let mut p = Matrix2D::zeros(n_ao, n_ao);
        for i in 0..n_ao {
            for j in 0..=i {
                let val = if i == j {
                    0.45 + 0.03 * ((i % 5) as f64)
                } else {
                    0.07 * (((i * 7 + j * 3) % 11) as f64 - 5.0) / 5.0
                };
                p.set(i, j, val);
                p.set(j, i, val);
            }
        }
        p
    }

    #[test]
    fn xc_skeleton_and_hessian_match_4pt_fd_across_rungs() {
        let mol = test_water();
        let basis = BasisSet::basis_6_31gd(&mol).unwrap();
        let p_tot = make_non_trivial_density(basis.n_ao);
        let mut p_half = p_tot.clone();
        for x in &mut p_half.data {
            *x *= 0.5;
        }

        let funcs = [
            XcFunctional::Svwn5,
            XcFunctional::Pbe,
            XcFunctional::B3lyp,
            XcFunctional::Wb97xd,
            XcFunctional::R2scan,
        ];

        let h = 5e-4;
        for func in funcs {
            let grid = MolecularGrid::build(&mol, GridLevel::Medium);
            let (v_skel, h_xc) = xc_skeleton_fock_and_hessian(&mol, &basis, &grid, func, &p_tot);

            // Translational invariance of V_xc^{[x]} and E_xc^{(xy)}
            let n = basis.n_ao;
            for q in 0..3 {
                let mut max_sum_v = 0.0f64;
                for i in 0..n {
                    for j in 0..n {
                        let s: f64 = (0..mol.atoms.len())
                            .map(|a| v_skel[a * 3 + q].get(i, j))
                            .sum();
                        max_sum_v = max_sum_v.max(s.abs());
                    }
                }
                assert!(max_sum_v < 1e-12, "{func:?} q={q} V_xc trans inv = {max_sum_v}");
            }

            // Compare V_xc^{[x]} and E_xc^{(xy)} against 4-pt central FD of evaluate_vxc_rks & xc_nuclear_gradient
            let dim = 3 * mol.atoms.len();
            for col in 0..dim {
                let atom = col / 3;
                let axis = col % 3;
                let eval_v_and_g = |delta: f64| -> (Matrix2D, Vec<[f64; 3]>) {
                    let mut m_s = mol.clone();
                    m_s.atoms[atom].position_bohr[axis] += delta;
                    let b_s = BasisSet::basis_6_31gd(&m_s).unwrap();
                    let g_s = MolecularGrid::build(&m_s, GridLevel::Medium);
                    let (_e_xc, v_xc) = evaluate_vxc_rks(&b_s, &g_s, func, &p_tot);
                    let grad = xc_nuclear_gradient(&m_s, &b_s, &g_s, func, &p_half, &p_half);
                    (v_xc, grad)
                };

                let (vp2, gp2) = eval_v_and_g(2.0 * h);
                let (vp1, gp1) = eval_v_and_g(h);
                let (vm1, gm1) = eval_v_and_g(-h);
                let (vm2, gm2) = eval_v_and_g(-2.0 * h);

                let mut max_v_err = 0.0f64;
                for idx in 0..(n * n) {
                    let fd = (-vp2.data[idx] + 8.0 * vp1.data[idx] - 8.0 * vm1.data[idx] + vm2.data[idx])
                        / (12.0 * h);
                    max_v_err = max_v_err.max((v_skel[col].data[idx] - fd).abs());
                }
                assert!(
                    max_v_err < 5e-9,
                    "{func:?} col={col} max|V_xc^[x] - FD| = {max_v_err}"
                );

                for row in 0..dim {
                    let rb = row / 3;
                    let rq = row % 3;
                    let fd_h = (-gp2[rb][rq] + 8.0 * gp1[rb][rq] - 8.0 * gm1[rb][rq] + gm2[rb][rq])
                        / (12.0 * h);
                    let err_h = (h_xc.get(row, col) - fd_h).abs();
                    assert!(
                        err_h < 5e-8,
                        "{func:?} ({row},{col}) H_xc ana={} vs fd={fd_h} (err={err_h})",
                        h_xc.get(row, col)
                    );
                }
            }
        }
    }
}
