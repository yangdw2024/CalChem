//! Adiabatic Kohn-Sham Exchange-Correlation Kernel ($f_{\text{xc}}$) for TD-DFT / TDA Linear Response.
//!
//! Precomputes spin-adapted Singlet ($\Delta P^\alpha = +\Delta P^\beta = M$) and Triplet
//! ($\Delta P^\alpha = -\Delta P^\beta = M$) local second-derivative invariants on a [`MolecularGrid`]
//! around a closed-shell ground state $P_0^t = 2 P_0^\alpha$, enabling ultra-fast Rayon-parallel
//! matrix-vector contractions $\delta V^{\text{xc}}[M]$ inside Davidson iterations with zero
//! transcendental function evaluations per trial vector.

use calchem_basis::BasisSet;
use calchem_tensor::{gemm_nn_into, gemm_nt_into, Matrix2D};
use rayon::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::ao_grid::{eval_aos_grad, eval_shells_grad_batch_into, AoGradVal, PrecomputedAoShell};
use crate::grid::{GridPoint, MolecularGrid};
use crate::xc::{eval_xc_spin, XcFunctional};

const FXC_CHUNK_SIZE: usize = 256;
const FXC_GEMM_BATCH: usize = 128;
/// Ground-state total density screening cutoff (avoids divergent $\rho^{-2/3}$ / $\rho^{-8/3}$ vacuum tails).
const FXC_RHO_CUTOFF: f64 = 1e-12;
const GAMMA_ANISO_CUTOFF: f64 = 1e-28;

#[inline]
fn fxc_part1by2_u32(mut x: u32) -> u32 {
    x &= 0x0000_03ff;
    x = (x | (x << 16)) & 0x0300_00ff;
    x = (x | (x << 8)) & 0x0300_f00f;
    x = (x | (x << 4)) & 0x030c_30c3;
    x = (x | (x << 2)) & 0x0924_9249;
    x
}

#[inline]
fn fxc_morton_key_3d(coords: [f64; 3], min_c: [f64; 3], inv_span: [f64; 3]) -> u32 {
    let ix = ((coords[0] - min_c[0]) * inv_span[0]).clamp(0.0, 1023.0) as u32;
    let iy = ((coords[1] - min_c[1]) * inv_span[1]).clamp(0.0, 1023.0) as u32;
    let iz = ((coords[2] - min_c[2]) * inv_span[2]).clamp(0.0, 1023.0) as u32;
    fxc_part1by2_u32(ix) | (fxc_part1by2_u32(iy) << 1) | (fxc_part1by2_u32(iz) << 2)
}

fn fxc_budget_bytes() -> usize {
    std::env::var("CALCHEM_MAX_FXC_BYTES")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&m| m > 0)
        .unwrap_or_else(|| {
            let default_cap = 1024usize << 20;
            if let Some(max_mem) = std::env::var("CALCHEM_MAX_MEMORY_BYTES")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|&m| m > 0)
            {
                default_cap.min((max_mem / 4).max(1))
            } else {
                default_cap
            }
        })
}

fn fxc_workers_and_b_chunk(
    n: usize,
    b_total: usize,
    budget_bytes: usize,
) -> (usize, usize) {
    if n == 0 || b_total == 0 {
        return (1, b_total.max(1));
    }
    let per_vec_worker = 3usize
        .saturating_mul(n)
        .saturating_mul(n)
        .saturating_add(2usize.saturating_mul(n).saturating_mul(FXC_GEMM_BATCH))
        .saturating_mul(8)
        .max(1);
    let max_threads = rayon::current_num_threads().max(1);
    let workers = max_threads.min((budget_bytes / per_vec_worker).max(1));
    let b_chunk = (budget_bytes / (workers.saturating_mul(per_vec_worker).max(1)))
        .max(1)
        .min(b_total);
    (workers, b_chunk)
}

struct FxcBatchWorkspace<'a> {
    candidate_shells: Vec<&'a PrecomputedAoShell>,
    ao_indices: Vec<usize>,
    coords: Vec<[f64; 3]>,
    phi: Vec<f64>,
    dphi_x: Vec<f64>,
    dphi_y: Vec<f64>,
    dphi_z: Vec<f64>,
    m_sub_all: Vec<f64>,
    t_all: Vec<f64>,
    z_all: Vec<f64>,
    v_sub_all: Vec<f64>,
    eta: [f64; FXC_GEMM_BATCH],
    gx: [f64; FXC_GEMM_BATCH],
    gy: [f64; FXC_GEMM_BATCH],
    gz: [f64; FXC_GEMM_BATCH],
    half_wdv: [f64; FXC_GEMM_BATCH],
    wu_x: [f64; FXC_GEMM_BATCH],
    wu_y: [f64; FXC_GEMM_BATCH],
    wu_z: [f64; FXC_GEMM_BATCH],
}

impl<'a> FxcBatchWorkspace<'a> {
    fn new(n_ao: usize, n_shells: usize) -> Self {
        Self {
            candidate_shells: Vec::with_capacity(n_shells),
            ao_indices: Vec::with_capacity(n_ao),
            coords: Vec::with_capacity(FXC_GEMM_BATCH),
            phi: Vec::new(),
            dphi_x: Vec::new(),
            dphi_y: Vec::new(),
            dphi_z: Vec::new(),
            m_sub_all: Vec::new(),
            t_all: Vec::new(),
            z_all: Vec::new(),
            v_sub_all: Vec::new(),
            eta: [0.0; FXC_GEMM_BATCH],
            gx: [0.0; FXC_GEMM_BATCH],
            gy: [0.0; FXC_GEMM_BATCH],
            gz: [0.0; FXC_GEMM_BATCH],
            half_wdv: [0.0; FXC_GEMM_BATCH],
            wu_x: [0.0; FXC_GEMM_BATCH],
            wu_y: [0.0; FXC_GEMM_BATCH],
            wu_z: [0.0; FXC_GEMM_BATCH],
        }
    }

    fn prepare_ao(&mut self, m: usize, g_len: usize, is_gga: bool) {
        let mg = m * g_len;
        if self.phi.len() < mg {
            self.phi.resize(mg, 0.0);
        }
        if is_gga && self.dphi_x.len() < mg {
            self.dphi_x.resize(mg, 0.0);
            self.dphi_y.resize(mg, 0.0);
            self.dphi_z.resize(mg, 0.0);
        }
    }

    #[inline(always)]
    fn contract_ao_batch(
        m_sub_all: &mut Vec<f64>,
        t_all: &mut Vec<f64>,
        z_all: &mut Vec<f64>,
        v_sub_all: &mut Vec<f64>,
        eta: &mut [f64; FXC_GEMM_BATCH],
        gx: &mut [f64; FXC_GEMM_BATCH],
        gy: &mut [f64; FXC_GEMM_BATCH],
        gz: &mut [f64; FXC_GEMM_BATCH],
        half_wdv: &mut [f64; FXC_GEMM_BATCH],
        wu_x: &mut [f64; FXC_GEMM_BATCH],
        wu_y: &mut [f64; FXC_GEMM_BATCH],
        wu_z: &mut [f64; FXC_GEMM_BATCH],
        ao_indices: &[usize],
        phi: &[f64],
        dphi_x: &[f64],
        dphi_y: &[f64],
        dphi_z: &[f64],
        pts: &[ActiveFxcPoint],
        b_slice: &[Matrix2D],
        n: usize,
        is_gga: bool,
        triplet: bool,
        use_avx512: bool,
        v_loc: &mut [f64],
    ) {
        let m = ao_indices.len();
        let g_len = pts.len();
        let b_c = b_slice.len();
        if m == 0 || g_len == 0 || b_c == 0 {
            return;
        }
        let mm = m * m;
        let mg = m * g_len;
        let b_mm = b_c * mm;
        if m_sub_all.len() < b_mm {
            m_sub_all.resize(b_mm, 0.0);
            v_sub_all.resize(b_mm, 0.0);
        }
        let b_mg = b_c * mg;
        if t_all.len() < b_mg {
            t_all.resize(b_mg, 0.0);
            z_all.resize(b_mg, 0.0);
        }
        for (b, m_mat) in b_slice.iter().enumerate() {
            let m_slice = &m_mat.data;
            let dst_base = b * mm;
            for i in 0..m {
                let mu = ao_indices[i];
                let src_row = &m_slice[mu * n..(mu + 1) * n];
                let dst_row = &mut m_sub_all[dst_base + i * m..dst_base + (i + 1) * m];
                for j in 0..m {
                    dst_row[j] = src_row[ao_indices[j]];
                }
            }
        }
        gemm_nn_into(b_c * m, g_len, m, &m_sub_all[..b_mm], phi, &mut t_all[..b_mg]);
        #[cfg(target_arch = "x86_64")]
        if use_avx512 {
            unsafe {
                eval_fxc_z_batch_avx512(
                    b_c, m, g_len, mg, is_gga, triplet, phi, dphi_x, dphi_y, dphi_z, pts,
                    &t_all[..b_mg], &mut z_all[..b_mg], eta, gx, gy, gz, half_wdv, wu_x, wu_y, wu_z,
                );
            }
        } else {
            eval_fxc_z_batch_core(
                b_c, m, g_len, mg, is_gga, triplet, phi, dphi_x, dphi_y, dphi_z, pts,
                &t_all[..b_mg], &mut z_all[..b_mg], eta, gx, gy, gz, half_wdv, wu_x, wu_y, wu_z,
            );
        }
        #[cfg(not(target_arch = "x86_64"))]
        eval_fxc_z_batch_core(
            b_c, m, g_len, mg, is_gga, triplet, phi, dphi_x, dphi_y, dphi_z, pts,
            &t_all[..b_mg], &mut z_all[..b_mg], eta, gx, gy, gz, half_wdv, wu_x, wu_y, wu_z,
        );
        gemm_nt_into(b_c * m, m, g_len, &z_all[..b_mg], phi, &mut v_sub_all[..b_mm]);
        let nn = n * n;
        for b in 0..b_c {
            let v_sub = &v_sub_all[b * mm..(b + 1) * mm];
            let v_mat = &mut v_loc[b * nn..(b + 1) * nn];
            for i in 0..m {
                let mu = ao_indices[i];
                let row_out = &mut v_mat[mu * n..(mu + 1) * n];
                let row_v = &v_sub[i * m..(i + 1) * m];
                for j in 0..=i {
                    let nu = ao_indices[j];
                    row_out[nu] += row_v[j] + v_sub[j * m + i];
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn eval_fxc_z_batch_core(
    b_c: usize,
    m: usize,
    g_len: usize,
    mg: usize,
    is_gga: bool,
    triplet: bool,
    phi: &[f64],
    dphi_x: &[f64],
    dphi_y: &[f64],
    dphi_z: &[f64],
    pts: &[ActiveFxcPoint],
    t_all: &[f64],
    z_all: &mut [f64],
    eta: &mut [f64; FXC_GEMM_BATCH],
    gx: &mut [f64; FXC_GEMM_BATCH],
    gy: &mut [f64; FXC_GEMM_BATCH],
    gz: &mut [f64; FXC_GEMM_BATCH],
    half_wdv: &mut [f64; FXC_GEMM_BATCH],
    wu_x: &mut [f64; FXC_GEMM_BATCH],
    wu_y: &mut [f64; FXC_GEMM_BATCH],
    wu_z: &mut [f64; FXC_GEMM_BATCH],
) {
    for b in 0..b_c {
        let t_b = &t_all[b * mg..(b + 1) * mg];
        let z_b = &mut z_all[b * mg..(b + 1) * mg];
        eta[..g_len].fill(0.0);
        if is_gga {
            gx[..g_len].fill(0.0);
            gy[..g_len].fill(0.0);
            gz[..g_len].fill(0.0);
            for i in 0..m {
                let row_off = i * g_len;
                let phi_row = &phi[row_off..row_off + g_len];
                let dpx_row = &dphi_x[row_off..row_off + g_len];
                let dpy_row = &dphi_y[row_off..row_off + g_len];
                let dpz_row = &dphi_z[row_off..row_off + g_len];
                let t_row = &t_b[row_off..row_off + g_len];
                for g in 0..g_len {
                    let s = t_row[g];
                    eta[g] += phi_row[g] * s;
                    gx[g] += 2.0 * dpx_row[g] * s;
                    gy[g] += 2.0 * dpy_row[g] * s;
                    gz[g] += 2.0 * dpz_row[g] * s;
                }
            }
            for (g, pt) in pts.iter().enumerate() {
                let k = if triplet { &pt.triplet } else { &pt.singlet };
                let w = pt.weight;
                let eta_g = eta[g];
                let xi = [gx[g], gy[g], gz[g]];
                let sigma = dot3(pt.g_s, xi);
                let dv_rho = k.k_rr * eta_g + k.k_rg * sigma;
                let g_coeff = k.k_rg * eta_g + k.k_gg * sigma;
                half_wdv[g] = 0.5 * w * dv_rho;
                wu_x[g] = w * (k.u_iso * xi[0] + g_coeff * pt.g_s[0]);
                wu_y[g] = w * (k.u_iso * xi[1] + g_coeff * pt.g_s[1]);
                wu_z[g] = w * (k.u_iso * xi[2] + g_coeff * pt.g_s[2]);
            }
            for i in 0..m {
                let row_off = i * g_len;
                let phi_row = &phi[row_off..row_off + g_len];
                let dpx_row = &dphi_x[row_off..row_off + g_len];
                let dpy_row = &dphi_y[row_off..row_off + g_len];
                let dpz_row = &dphi_z[row_off..row_off + g_len];
                let z_row = &mut z_b[row_off..row_off + g_len];
                for g in 0..g_len {
                    z_row[g] = half_wdv[g] * phi_row[g]
                        + wu_x[g] * dpx_row[g]
                        + wu_y[g] * dpy_row[g]
                        + wu_z[g] * dpz_row[g];
                }
            }
        } else {
            for i in 0..m {
                let row_off = i * g_len;
                let phi_row = &phi[row_off..row_off + g_len];
                let t_row = &t_b[row_off..row_off + g_len];
                for g in 0..g_len {
                    eta[g] += phi_row[g] * t_row[g];
                }
            }
            for (g, pt) in pts.iter().enumerate() {
                let k = if triplet { &pt.triplet } else { &pt.singlet };
                half_wdv[g] = 0.5 * pt.weight * k.k_rr * eta[g];
            }
            for i in 0..m {
                let row_off = i * g_len;
                let phi_row = &phi[row_off..row_off + g_len];
                let z_row = &mut z_b[row_off..row_off + g_len];
                for g in 0..g_len {
                    z_row[g] = half_wdv[g] * phi_row[g];
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_fxc_z_batch_avx512(
    b_c: usize,
    m: usize,
    g_len: usize,
    mg: usize,
    is_gga: bool,
    triplet: bool,
    phi: &[f64],
    dphi_x: &[f64],
    dphi_y: &[f64],
    dphi_z: &[f64],
    pts: &[ActiveFxcPoint],
    t_all: &[f64],
    z_all: &mut [f64],
    eta: &mut [f64; FXC_GEMM_BATCH],
    gx: &mut [f64; FXC_GEMM_BATCH],
    gy: &mut [f64; FXC_GEMM_BATCH],
    gz: &mut [f64; FXC_GEMM_BATCH],
    half_wdv: &mut [f64; FXC_GEMM_BATCH],
    wu_x: &mut [f64; FXC_GEMM_BATCH],
    wu_y: &mut [f64; FXC_GEMM_BATCH],
    wu_z: &mut [f64; FXC_GEMM_BATCH],
) {
    use std::arch::x86_64::*;
    unsafe {
        let two = _mm512_set1_pd(2.0);
        for b in 0..b_c {
            let t_b = &t_all[b * mg..(b + 1) * mg];
            let z_b = &mut z_all[b * mg..(b + 1) * mg];
            eta[..g_len].fill(0.0);
            if is_gga {
                gx[..g_len].fill(0.0);
                gy[..g_len].fill(0.0);
                gz[..g_len].fill(0.0);
                for i in 0..m {
                    let row_off = i * g_len;
                    let phi_ptr = phi.as_ptr().add(row_off);
                    let dx_ptr = dphi_x.as_ptr().add(row_off);
                    let dy_ptr = dphi_y.as_ptr().add(row_off);
                    let dz_ptr = dphi_z.as_ptr().add(row_off);
                    let t_ptr = t_b.as_ptr().add(row_off);
                    let mut g = 0usize;
                    while g + 8 <= g_len {
                        let s = _mm512_loadu_pd(t_ptr.add(g));
                        let ts = _mm512_mul_pd(two, s);
                        let e_v = _mm512_fmadd_pd(_mm512_loadu_pd(phi_ptr.add(g)), s, _mm512_loadu_pd(eta.as_ptr().add(g)));
                        let x_v = _mm512_fmadd_pd(_mm512_loadu_pd(dx_ptr.add(g)), ts, _mm512_loadu_pd(gx.as_ptr().add(g)));
                        let y_v = _mm512_fmadd_pd(_mm512_loadu_pd(dy_ptr.add(g)), ts, _mm512_loadu_pd(gy.as_ptr().add(g)));
                        let z_v = _mm512_fmadd_pd(_mm512_loadu_pd(dz_ptr.add(g)), ts, _mm512_loadu_pd(gz.as_ptr().add(g)));
                        _mm512_storeu_pd(eta.as_mut_ptr().add(g), e_v);
                        _mm512_storeu_pd(gx.as_mut_ptr().add(g), x_v);
                        _mm512_storeu_pd(gy.as_mut_ptr().add(g), y_v);
                        _mm512_storeu_pd(gz.as_mut_ptr().add(g), z_v);
                        g += 8;
                    }
                    while g < g_len {
                        let s = *t_ptr.add(g);
                        eta[g] += *phi_ptr.add(g) * s;
                        gx[g] += 2.0 * *dx_ptr.add(g) * s;
                        gy[g] += 2.0 * *dy_ptr.add(g) * s;
                        gz[g] += 2.0 * *dz_ptr.add(g) * s;
                        g += 1;
                    }
                }
                for (g, pt) in pts.iter().enumerate() {
                    let k = if triplet { &pt.triplet } else { &pt.singlet };
                    let w = pt.weight;
                    let eta_g = eta[g];
                    let xi = [gx[g], gy[g], gz[g]];
                    let sigma = dot3(pt.g_s, xi);
                    let dv_rho = k.k_rr * eta_g + k.k_rg * sigma;
                    let g_coeff = k.k_rg * eta_g + k.k_gg * sigma;
                    half_wdv[g] = 0.5 * w * dv_rho;
                    wu_x[g] = w * (k.u_iso * xi[0] + g_coeff * pt.g_s[0]);
                    wu_y[g] = w * (k.u_iso * xi[1] + g_coeff * pt.g_s[1]);
                    wu_z[g] = w * (k.u_iso * xi[2] + g_coeff * pt.g_s[2]);
                }
                for i in 0..m {
                    let row_off = i * g_len;
                    let phi_ptr = phi.as_ptr().add(row_off);
                    let dx_ptr = dphi_x.as_ptr().add(row_off);
                    let dy_ptr = dphi_y.as_ptr().add(row_off);
                    let dz_ptr = dphi_z.as_ptr().add(row_off);
                    let z_ptr = z_b.as_mut_ptr().add(row_off);
                    let mut g = 0usize;
                    while g + 8 <= g_len {
                        let mut acc = _mm512_mul_pd(_mm512_loadu_pd(half_wdv.as_ptr().add(g)), _mm512_loadu_pd(phi_ptr.add(g)));
                        acc = _mm512_fmadd_pd(_mm512_loadu_pd(wu_x.as_ptr().add(g)), _mm512_loadu_pd(dx_ptr.add(g)), acc);
                        acc = _mm512_fmadd_pd(_mm512_loadu_pd(wu_y.as_ptr().add(g)), _mm512_loadu_pd(dy_ptr.add(g)), acc);
                        acc = _mm512_fmadd_pd(_mm512_loadu_pd(wu_z.as_ptr().add(g)), _mm512_loadu_pd(dz_ptr.add(g)), acc);
                        _mm512_storeu_pd(z_ptr.add(g), acc);
                        g += 8;
                    }
                    while g < g_len {
                        *z_ptr.add(g) = half_wdv[g] * *phi_ptr.add(g)
                            + wu_x[g] * *dx_ptr.add(g)
                            + wu_y[g] * *dy_ptr.add(g)
                            + wu_z[g] * *dz_ptr.add(g);
                        g += 1;
                    }
                }
            } else {
                for i in 0..m {
                    let row_off = i * g_len;
                    let phi_ptr = phi.as_ptr().add(row_off);
                    let t_ptr = t_b.as_ptr().add(row_off);
                    let mut g = 0usize;
                    while g + 8 <= g_len {
                        let e_v = _mm512_fmadd_pd(_mm512_loadu_pd(phi_ptr.add(g)), _mm512_loadu_pd(t_ptr.add(g)), _mm512_loadu_pd(eta.as_ptr().add(g)));
                        _mm512_storeu_pd(eta.as_mut_ptr().add(g), e_v);
                        g += 8;
                    }
                    while g < g_len {
                        eta[g] += *phi_ptr.add(g) * *t_ptr.add(g);
                        g += 1;
                    }
                }
                for (g, pt) in pts.iter().enumerate() {
                    let k = if triplet { &pt.triplet } else { &pt.singlet };
                    half_wdv[g] = 0.5 * pt.weight * k.k_rr * eta[g];
                }
                for i in 0..m {
                    let row_off = i * g_len;
                    let phi_ptr = phi.as_ptr().add(row_off);
                    let z_ptr = z_b.as_mut_ptr().add(row_off);
                    let mut g = 0usize;
                    while g + 8 <= g_len {
                        let v = _mm512_mul_pd(_mm512_loadu_pd(half_wdv.as_ptr().add(g)), _mm512_loadu_pd(phi_ptr.add(g)));
                        _mm512_storeu_pd(z_ptr.add(g), v);
                        g += 8;
                    }
                    while g < g_len {
                        *z_ptr.add(g) = half_wdv[g] * *phi_ptr.add(g);
                        g += 1;
                    }
                }
            }
        }
    }
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Precomputed local XC kernel invariants for either Singlet or Triplet channel at a grid point.
#[derive(Debug, Clone, Copy, Default)]
struct SpinChannelKernel {
    k_rr: f64,
    k_rg: f64,
    k_gg: f64,
    u_iso: f64,
}

#[derive(Debug, Clone, Copy)]
struct ActiveFxcPoint {
    coords: [f64; 3],
    weight: f64,
    g_s: [f64; 3],
    singlet: SpinChannelKernel,
    triplet: SpinChannelKernel,
}

#[inline]
fn compute_fxc_point_kernels(
    func: XcFunctional,
    is_gga: bool,
    need_triplet: bool,
    rho_t: f64,
    grad_rho_t: [f64; 3],
) -> ([f64; 3], SpinChannelKernel, SpinChannelKernel) {
    let rho_s = 0.5 * rho_t;
    let g_s = [
        0.5 * grad_rho_t[0],
        0.5 * grad_rho_t[1],
        0.5 * grad_rho_t[2],
    ];
    let gamma_s = dot3(g_s, g_s);
    let out0 = eval_xc_spin(func, rho_s, rho_s, gamma_s, gamma_s, gamma_s);

    // Relative density step guarantees rho_s +/- 2*hr > 0 everywhere.
    let hr = 1e-5 * rho_s;

    // --- Singlet kernel (spin-symmetric perturbation) ---
    let eval_s = |r: f64, g: f64| -> (f64, f64) {
        let o = eval_xc_spin(func, r, r, g, g, g);
        (o.v_rho_a, 2.0 * o.v_gamma_aa + o.v_gamma_ab)
    };
    let (vr_m2, ug_m2) = eval_s(rho_s - 2.0 * hr, gamma_s);
    let (vr_m1, ug_m1) = eval_s(rho_s - hr, gamma_s);
    let (vr_p1, ug_p1) = eval_s(rho_s + hr, gamma_s);
    let (vr_p2, ug_p2) = eval_s(rho_s + 2.0 * hr, gamma_s);
    let inv_12hr = 1.0 / (12.0 * hr);

    let k_rr_s = (vr_m2 - 8.0 * vr_m1 + 8.0 * vr_p1 - vr_p2) * inv_12hr;
    let (k_rg_s, k_gg_s, u_iso_s) = if is_gga {
        let k_rg = (ug_m2 - 8.0 * ug_m1 + 8.0 * ug_p1 - ug_p2) * inv_12hr;
        let u_iso = 2.0 * out0.v_gamma_aa + out0.v_gamma_ab;
        let k_gg = if gamma_s > GAMMA_ANISO_CUTOFF {
            let hg = 1e-5 * gamma_s;
            let (_, u_gm2) = eval_s(rho_s, gamma_s - 2.0 * hg);
            let (_, u_gm1) = eval_s(rho_s, gamma_s - hg);
            let (_, u_gp1) = eval_s(rho_s, gamma_s + hg);
            let (_, u_gp2) = eval_s(rho_s, gamma_s + 2.0 * hg);
            2.0 * (u_gm2 - 8.0 * u_gm1 + 8.0 * u_gp1 - u_gp2) / (12.0 * hg)
        } else {
            0.0
        };
        (k_rg, k_gg, u_iso)
    } else {
        (0.0, 0.0, 0.0)
    };

    // --- Triplet kernel (spin-antisymmetric perturbation; odd symmetry halves evaluations!) ---
    let (k_rr_t, k_rg_t, k_gg_t, u_iso_t) = if need_triplet {
        let eval_t = |tau: f64, zeta: f64| -> (f64, f64) {
            let o = eval_xc_spin(
                func,
                rho_s + tau,
                rho_s - tau,
                gamma_s + zeta,
                gamma_s,
                gamma_s - zeta,
            );
            (0.5 * (o.v_rho_a - o.v_rho_b), o.v_gamma_aa - o.v_gamma_bb)
        };
        let (vt_1, ut_1) = eval_t(hr, 0.0);
        let (vt_2, ut_2) = eval_t(2.0 * hr, 0.0);
        let inv_6hr = 1.0 / (6.0 * hr);

        let k_rr_t = (8.0 * vt_1 - vt_2) * inv_6hr;
        let (k_rg_t, k_gg_t, u_iso_t) = if is_gga {
            let k_rg = (8.0 * ut_1 - ut_2) * inv_6hr;
            let u_iso = 2.0 * out0.v_gamma_aa - out0.v_gamma_ab;
            let k_gg = if gamma_s > GAMMA_ANISO_CUTOFF {
                let hg = 1e-5 * gamma_s;
                let (_, u_z1) = eval_t(0.0, hg);
                let (_, u_z2) = eval_t(0.0, 2.0 * hg);
                2.0 * (8.0 * u_z1 - u_z2) / (6.0 * hg)
            } else {
                0.0
            };
            (k_rg, k_gg, u_iso)
        } else {
            (0.0, 0.0, 0.0)
        };
        (k_rr_t, k_rg_t, k_gg_t, u_iso_t)
    } else {
        (0.0, 0.0, 0.0, 0.0)
    };

    (
        g_s,
        SpinChannelKernel {
            k_rr: k_rr_s,
            k_rg: k_rg_s,
            k_gg: k_gg_s,
            u_iso: u_iso_s,
        },
        SpinChannelKernel {
            k_rr: k_rr_t,
            k_rg: k_rg_t,
            k_gg: k_gg_t,
            u_iso: u_iso_t,
        },
    )
}

fn fxc_cache_budget_bytes() -> usize {
    if let Some(v) = std::env::var("CALCHEM_MAX_FXC_CACHE_BYTES")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
    {
        return v;
    }
    let default_cap = 2800usize << 20;
    if let Some(max_mem) = std::env::var("CALCHEM_MAX_MEMORY_BYTES")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&m| m > 0)
    {
        default_cap.min(max_mem / 5)
    } else {
        default_cap
    }
}

struct CachedFxcBatch {
    ao_indices: Vec<usize>,
    phi: Vec<f64>,
    dphi_x: Vec<f64>,
    dphi_y: Vec<f64>,
    dphi_z: Vec<f64>,
    pts: Vec<ActiveFxcPoint>,
}

/// Precomputed adiabatic $f_{\text{xc}}$ operator on a molecular grid (CPU + optional CUDA GPU residency).
pub struct FxcKernel {
    func: XcFunctional,
    n_ao: usize,
    use_gpu: bool,
    shells: Vec<PrecomputedAoShell>,
    cached_batches: Vec<CachedFxcBatch>,
    points: Vec<ActiveFxcPoint>,
    gpu_grid: Option<calchem_cuda::GpuVxcGrid>,
    gpu_kernel_invocations: AtomicUsize,
    gpu_fallback_invocations: AtomicUsize,
}

impl FxcKernel {
    /// Precomputes both Singlet and Triplet adiabatic XC kernels around closed-shell `density_total` ($P^t = 2 P^\alpha$).
    pub fn new(
        basis: &BasisSet,
        grid: &MolecularGrid,
        func: XcFunctional,
        density_total: &Matrix2D,
    ) -> Self {
        Self::new_with_gpu(basis, grid, func, density_total, false)
    }

    /// Precomputes both Singlet and Triplet adiabatic XC kernels with optional GPU-resident `GpuVxcGrid` acceleration.
    pub fn new_with_gpu(
        basis: &BasisSet,
        grid: &MolecularGrid,
        func: XcFunctional,
        density_total: &Matrix2D,
        use_gpu: bool,
    ) -> Self {
        Self::new_with_gpu_channels(basis, grid, func, density_total, use_gpu, true)
    }

    /// Precomputes adiabatic XC kernels with optional Triplet finite-difference evaluation (`need_triplet`).
    pub fn new_with_gpu_channels(
        basis: &BasisSet,
        grid: &MolecularGrid,
        func: XcFunctional,
        density_total: &Matrix2D,
        use_gpu: bool,
        need_triplet: bool,
    ) -> Self {
        let n = basis.n_ao;
        let shells = PrecomputedAoShell::from_basis(basis);
        let p_slice = &density_total.data;
        let is_gga = func.is_gga();

        // Morton-sort non-negligible quadrature points once so both GPU and CPU benefit from
        // cache-local shell screening and contiguous BLAS-3 GEMM initialization/contraction.
        let mut g_min = [f64::INFINITY; 3];
        let mut g_max = [-f64::INFINITY; 3];
        let mut active_indices = Vec::with_capacity(grid.points.len());
        if !grid.points.is_empty() && n > 0 {
            for (orig_g, gp) in grid.points.iter().enumerate() {
                if gp.weight.abs() < 1e-22 {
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
        }
        let batch_meta: Vec<(Vec<usize>, Vec<usize>)> = if !active_indices.is_empty() {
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
                .map(|orig_g| (fxc_morton_key_3d(grid.points[orig_g].coords, g_min, inv_span), orig_g))
                .collect();
            keyed.sort_unstable_by_key(|&(k, idx)| (k, idx));
            let sorted_indices: Vec<usize> = keyed.into_iter().map(|(_, idx)| idx).collect();
            sorted_indices
                .chunks(FXC_GEMM_BATCH)
                .collect::<Vec<&[usize]>>()
                .par_iter()
                .map(|&pt_idxs| {
                    let mut min_c = [f64::INFINITY; 3];
                    let mut max_c = [-f64::INFINITY; 3];
                    for &orig_g in pt_idxs {
                        let gp = &grid.points[orig_g];
                        for q in 0..3 {
                            if gp.coords[q] < min_c[q] {
                                min_c[q] = gp.coords[q];
                            }
                            if gp.coords[q] > max_c[q] {
                                max_c[q] = gp.coords[q];
                            }
                        }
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
                                let pt = grid.points[orig_g].coords;
                                let px = pt[0] - c_sh[0];
                                let py = pt[1] - c_sh[1];
                                let pz = pt[2] - c_sh[2];
                                px * px + py * py + pz * pz <= cut2
                            }) {
                                cand_shell_idxs.push(si);
                            }
                        }
                    }
                    (cand_shell_idxs, pt_idxs.to_vec())
                })
                .collect()
        } else {
            Vec::new()
        };

        // Fast GPU initialization path: upload Morton-sorted grid ONCE, compute ground-state rho/grad on GPU,
        // compute local f_xc invariants in parallel on CPU, and upload [n_pts * 7] singlet/triplet invariants.
        if use_gpu && !batch_meta.is_empty() && calchem_cuda::is_cuda_available() {
            if !batch_meta.is_empty() {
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

                let total_sorted: usize = batch_meta.iter().map(|(_, p)| p.len()).sum();
                let mut gpu_pts = Vec::with_capacity(total_sorted);
                let mut ordered_orig = Vec::with_capacity(total_sorted);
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
                    for &orig_g in pt_idxs {
                        let gp = &grid.points[orig_g];
                        gpu_pts.push(calchem_cuda::GridPtGpu {
                            x: gp.coords[0],
                            y: gp.coords[1],
                            z: gp.coords[2],
                            batch_id,
                            host_atom: gp.host_atom as i32,
                        });
                        ordered_orig.push(orig_g);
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
                        n,
                    ) {
                        let n_pts = ordered_orig.len();
                        let mut rho_grad = vec![0.0f64; n_pts * 4];
                        if gpu_grid.eval_rho_grad(p_slice, &mut rho_grad) {
                            let mut fxc_s_inv = vec![0.0f64; n_pts * 7];
                            let mut fxc_t_inv = vec![0.0f64; n_pts * 7];
                            let workers = rayon::current_num_threads().max(1);
                            let pt_chunk = n_pts.div_ceil(workers).max(1024);

                            let active_chunks: Vec<Vec<ActiveFxcPoint>> = fxc_s_inv
                                .par_chunks_mut(pt_chunk * 7)
                                .zip(fxc_t_inv.par_chunks_mut(pt_chunk * 7))
                                .zip(rho_grad.par_chunks(pt_chunk * 4))
                                .zip(ordered_orig.par_chunks(pt_chunk))
                                .map(|(((s_ch, t_ch), rg_ch), idx_ch)| {
                                    let mut loc_pts = Vec::with_capacity(idx_ch.len());
                                    for (g, &orig_g) in idx_ch.iter().enumerate() {
                                        let o4 = g * 4;
                                        let rho_t = rg_ch[o4];
                                        if rho_t < FXC_RHO_CUTOFF {
                                            continue;
                                        }
                                        let gp = &grid.points[orig_g];
                                        let w = gp.weight;
                                        let grad_rho_t = [rg_ch[o4 + 1], rg_ch[o4 + 2], rg_ch[o4 + 3]];
                                        let (g_s, singlet, triplet) =
                                            compute_fxc_point_kernels(func, is_gga, need_triplet, rho_t, grad_rho_t);
                                        let o7 = g * 7;
                                        s_ch[o7] = w * singlet.k_rr;
                                        s_ch[o7 + 1] = w * singlet.k_rg;
                                        s_ch[o7 + 2] = w * singlet.k_gg;
                                        s_ch[o7 + 3] = w * singlet.u_iso;
                                        s_ch[o7 + 4] = g_s[0];
                                        s_ch[o7 + 5] = g_s[1];
                                        s_ch[o7 + 6] = g_s[2];

                                        t_ch[o7] = w * triplet.k_rr;
                                        t_ch[o7 + 1] = w * triplet.k_rg;
                                        t_ch[o7 + 2] = w * triplet.k_gg;
                                        t_ch[o7 + 3] = w * triplet.u_iso;
                                        t_ch[o7 + 4] = g_s[0];
                                        t_ch[o7 + 5] = g_s[1];
                                        t_ch[o7 + 6] = g_s[2];

                                        loc_pts.push(ActiveFxcPoint {
                                            coords: gp.coords,
                                            weight: w,
                                            g_s,
                                            singlet,
                                            triplet,
                                        });
                                    }
                                    loc_pts
                                })
                                .collect();

                            let total_act: usize = active_chunks.iter().map(Vec::len).sum();
                            let mut points = Vec::with_capacity(total_act);
                            for mut ch in active_chunks {
                                points.append(&mut ch);
                            }

                            if gpu_grid.upload_fxc(&fxc_s_inv, &fxc_t_inv) {
                                return Self {
                                    func,
                                    n_ao: n,
                                    use_gpu,
                                    shells,
                                    cached_batches: Vec::new(),
                                    points,
                                    gpu_grid: Some(gpu_grid),
                                    gpu_kernel_invocations: AtomicUsize::new(1),
                                    gpu_fallback_invocations: AtomicUsize::new(0),
                                };
                            } else {
                                // Upload of f_xc invariants hit VRAM cap: keep already-computed CPU points!
                                return Self {
                                    func,
                                    n_ao: n,
                                    use_gpu,
                                    shells,
                                    cached_batches: Vec::new(),
                                    points,
                                    gpu_grid: None,
                                    gpu_kernel_invocations: AtomicUsize::new(1),
                                    gpu_fallback_invocations: AtomicUsize::new(1),
                                };
                            }
                        }
                    }
                }
            }
        }

        let eval_chunk = |chunk: &[GridPoint],
                          active: &mut Vec<AoGradVal>,
                          out_pts: &mut Vec<ActiveFxcPoint>| {
            for gp in chunk {
                let w = gp.weight;
                if w.abs() < 1e-22 {
                    continue;
                }
                eval_aos_grad(&shells, gp.coords, active);
                if active.is_empty() {
                    continue;
                }

                let mut rho_t = 0.0;
                let mut grad_rho_t = [0.0f64; 3];
                for a_i in active.iter() {
                    let row = &p_slice[a_i.mu * n..(a_i.mu + 1) * n];
                    let mut s = 0.0;
                    for a_j in active.iter() {
                        s += row[a_j.mu] * a_j.val;
                    }
                    rho_t += a_i.val * s;
                    grad_rho_t[0] += 2.0 * a_i.grad[0] * s;
                    grad_rho_t[1] += 2.0 * a_i.grad[1] * s;
                    grad_rho_t[2] += 2.0 * a_i.grad[2] * s;
                }

                if rho_t < FXC_RHO_CUTOFF {
                    continue;
                }

                let (g_s, singlet, triplet) =
                    compute_fxc_point_kernels(func, is_gga, need_triplet, rho_t, grad_rho_t);

                out_pts.push(ActiveFxcPoint {
                    coords: gp.coords,
                    weight: w,
                    g_s,
                    singlet,
                    triplet,
                });
            }
        };

        let mut cached_batches = Vec::new();
        let points: Vec<ActiveFxcPoint> = if !batch_meta.is_empty() {
            let cache_budget = fxc_cache_budget_bytes();
            let raw_batches: Vec<Option<CachedFxcBatch>> = batch_meta
                .par_iter()
                .map(|(cand_shell_idxs, pt_idxs)| {
                    if pt_idxs.is_empty() || cand_shell_idxs.is_empty() {
                        return None;
                    }
                    let cand_shells: Vec<&PrecomputedAoShell> =
                        cand_shell_idxs.iter().map(|&si| &shells[si]).collect();
                    let mut ao_indices = Vec::new();
                    for sh in &cand_shells {
                        for c in 0..sh.n_functions() {
                            ao_indices.push(sh.ao_offset + c);
                        }
                    }
                    let m = ao_indices.len();
                    let g_len = pt_idxs.len();
                    let coords: Vec<[f64; 3]> =
                        pt_idxs.iter().map(|&ig| grid.points[ig].coords).collect();
                    let mut phi = vec![0.0f64; m * g_len];
                    let mut dphi_x = if is_gga { vec![0.0f64; m * g_len] } else { Vec::new() };
                    let mut dphi_y = if is_gga { vec![0.0f64; m * g_len] } else { Vec::new() };
                    let mut dphi_z = if is_gga { vec![0.0f64; m * g_len] } else { Vec::new() };
                    if is_gga {
                        eval_shells_grad_batch_into(
                            &cand_shells,
                            &coords,
                            &mut phi,
                            Some(&mut dphi_x),
                            Some(&mut dphi_y),
                            Some(&mut dphi_z),
                        );
                    } else {
                        eval_shells_grad_batch_into(&cand_shells, &coords, &mut phi, None, None, None);
                    }
                    let mut p_sub = vec![0.0f64; m * m];
                    for i in 0..m {
                        let mu = ao_indices[i];
                        let src_row = &p_slice[mu * n..(mu + 1) * n];
                        let dst_row = &mut p_sub[i * m..(i + 1) * m];
                        for j in 0..m {
                            dst_row[j] = src_row[ao_indices[j]];
                        }
                    }
                    let mut t_buf = vec![0.0f64; m * g_len];
                    gemm_nn_into(m, g_len, m, &p_sub, &phi, &mut t_buf);

                    let mut rho_vec = vec![0.0f64; g_len];
                    let mut gx_vec = if is_gga { vec![0.0f64; g_len] } else { Vec::new() };
                    let mut gy_vec = if is_gga { vec![0.0f64; g_len] } else { Vec::new() };
                    let mut gz_vec = if is_gga { vec![0.0f64; g_len] } else { Vec::new() };
                    for i in 0..m {
                        let off = i * g_len;
                        let p_row = &phi[off..off + g_len];
                        let t_row = &t_buf[off..off + g_len];
                        if is_gga {
                            let dx_row = &dphi_x[off..off + g_len];
                            let dy_row = &dphi_y[off..off + g_len];
                            let dz_row = &dphi_z[off..off + g_len];
                            for g in 0..g_len {
                                let tg = t_row[g];
                                rho_vec[g] += p_row[g] * tg;
                                gx_vec[g] += 2.0 * dx_row[g] * tg;
                                gy_vec[g] += 2.0 * dy_row[g] * tg;
                                gz_vec[g] += 2.0 * dz_row[g] * tg;
                            }
                        } else {
                            for g in 0..g_len {
                                rho_vec[g] += p_row[g] * t_row[g];
                            }
                        }
                    }
                    let mut active_g = Vec::with_capacity(g_len);
                    let mut out_pts = Vec::with_capacity(g_len);
                    for (g, &orig_g) in pt_idxs.iter().enumerate() {
                        let rho_t = rho_vec[g];
                        if rho_t < FXC_RHO_CUTOFF {
                            continue;
                        }
                        let gp = &grid.points[orig_g];
                        let grad_rho_t = if is_gga {
                            [gx_vec[g], gy_vec[g], gz_vec[g]]
                        } else {
                            [0.0; 3]
                        };
                        let (g_s, singlet, triplet) =
                            compute_fxc_point_kernels(func, is_gga, need_triplet, rho_t, grad_rho_t);
                        active_g.push(g);
                        out_pts.push(ActiveFxcPoint {
                            coords: gp.coords,
                            weight: gp.weight,
                            g_s,
                            singlet,
                            triplet,
                        });
                    }
                    let g_act = active_g.len();
                    if g_act == 0 {
                        return None;
                    }
                    if g_act == g_len {
                        Some(CachedFxcBatch {
                            ao_indices,
                            phi,
                            dphi_x,
                            dphi_y,
                            dphi_z,
                            pts: out_pts,
                        })
                    } else {
                        let mut c_phi = Vec::with_capacity(m * g_act);
                        let mut c_dx = if is_gga { Vec::with_capacity(m * g_act) } else { Vec::new() };
                        let mut c_dy = if is_gga { Vec::with_capacity(m * g_act) } else { Vec::new() };
                        let mut c_dz = if is_gga { Vec::with_capacity(m * g_act) } else { Vec::new() };
                        for i in 0..m {
                            let off = i * g_len;
                            for &g in &active_g {
                                c_phi.push(phi[off + g]);
                            }
                            if is_gga {
                                for &g in &active_g {
                                    c_dx.push(dphi_x[off + g]);
                                    c_dy.push(dphi_y[off + g]);
                                    c_dz.push(dphi_z[off + g]);
                                }
                            }
                        }
                        Some(CachedFxcBatch {
                            ao_indices,
                            phi: c_phi,
                            dphi_x: c_dx,
                            dphi_y: c_dy,
                            dphi_z: c_dz,
                            pts: out_pts,
                        })
                    }
                })
                .collect();

            let mut used_bytes = 0usize;
            let mut stream_pts = Vec::new();
            for b in raw_batches.into_iter().flatten() {
                let batch_bytes = (b.phi.len() + b.dphi_x.len() + b.dphi_y.len() + b.dphi_z.len())
                    * std::mem::size_of::<f64>();
                if used_bytes + batch_bytes <= cache_budget {
                    used_bytes += batch_bytes;
                    cached_batches.push(b);
                } else {
                    stream_pts.extend(b.pts);
                }
            }
            stream_pts
        } else if let Some((ref mol, radial_min)) = grid.streaming {
            let tasks = grid.streaming_tasks();
            tasks
                .par_iter()
                .flat_map_iter(|&(atom_idx, rad_start, rad_end)| {
                    let mut active: Vec<AoGradVal> = Vec::with_capacity(n);
                    let mut batch_pts: Vec<GridPoint> = Vec::with_capacity(2048);
                    MolecularGrid::generate_task_points(
                        mol,
                        grid.level,
                        radial_min,
                        atom_idx,
                        rad_start,
                        rad_end,
                        &mut batch_pts,
                    );
                    let mut out_pts: Vec<ActiveFxcPoint> = Vec::with_capacity(batch_pts.len());
                    eval_chunk(&batch_pts, &mut active, &mut out_pts);
                    out_pts
                })
                .collect()
        } else {
            Vec::new()
        };

        Self {
            func,
            n_ao: n,
            use_gpu,
            shells,
            cached_batches,
            points,
            gpu_grid: None,
            gpu_kernel_invocations: AtomicUsize::new(0),
            gpu_fallback_invocations: AtomicUsize::new(0),
        }
    }

    #[inline]
    pub fn functional(&self) -> XcFunctional {
        self.func
    }

    pub fn gpu_kernel_invocations(&self) -> usize {
        self.gpu_kernel_invocations.load(Ordering::Relaxed)
    }

    pub fn gpu_fallback_invocations(&self) -> usize {
        self.gpu_fallback_invocations.load(Ordering::Relaxed)
    }

    /// Contracts the precomputed Singlet (`triplet = false`) or Triplet (`triplet = true`)
    /// adiabatic XC kernel with a batch of symmetric spatial transition density matrices
    /// `d_sym_list` (`n_ao x n_ao`), evaluating AOs once per grid point per memory-bounded batch.
    pub fn contract_batch(&self, d_sym_list: &[Matrix2D], triplet: bool) -> Vec<Matrix2D> {
        self.contract_batch_with_budget(d_sym_list, triplet, fxc_budget_bytes())
    }

    pub(crate) fn contract_batch_with_budget(
        &self,
        d_sym_list: &[Matrix2D],
        triplet: bool,
        budget_bytes: usize,
    ) -> Vec<Matrix2D> {
        if d_sym_list.is_empty() {
            return Vec::new();
        }
        let n = self.n_ao;
        let nn = n * n;
        for m in d_sym_list {
            assert_eq!(m.rows, n, "FxcKernel::contract_batch row mismatch");
            assert_eq!(m.cols, n, "FxcKernel::contract_batch col mismatch");
            assert_eq!(m.data.len(), nn, "FxcKernel::contract_batch data len mismatch");
        }
        if n == 0 || (self.cached_batches.is_empty() && self.points.is_empty()) {
            return vec![Matrix2D::zeros(n, n); d_sym_list.len()];
        }

        let is_gga = self.func.is_gga();
        if let Some(ref gpu) = self.gpu_grid {
            let max_vecs_gpu = ((32usize << 20) / (nn.saturating_mul(16).max(1)))
                .clamp(1, 16)
                .min(d_sym_list.len());
            let mut results = Vec::with_capacity(d_sym_list.len());
            let mut d_packed = Vec::<f64>::new();
            let mut v_packed = Vec::<f64>::new();
            for b_slice in d_sym_list.chunks(max_vecs_gpu) {
                let b_c = b_slice.len();
                let tot = b_c * nn;
                d_packed.resize(tot, 0.0);
                for (b, m) in b_slice.iter().enumerate() {
                    d_packed[b * nn..(b + 1) * nn].copy_from_slice(&m.data);
                }
                v_packed.resize(tot, 0.0);
                if gpu.contract_fxc_batch(b_c, &d_packed, triplet, is_gga, &mut v_packed) {
                    self.gpu_kernel_invocations.fetch_add(1, Ordering::Relaxed);
                    for b in 0..b_c {
                        let mut mat = Matrix2D::zeros(n, n);
                        mat.data.copy_from_slice(&v_packed[b * nn..(b + 1) * nn]);
                        for i in 0..n {
                            for j in 0..i {
                                mat.data[j * n + i] = mat.data[i * n + j];
                            }
                        }
                        results.push(mat);
                    }
                } else {
                    self.gpu_fallback_invocations.fetch_add(1, Ordering::Relaxed);
                    let mut cpu_chunk = self.contract_batch_cpu(b_slice, triplet, budget_bytes);
                    results.append(&mut cpu_chunk);
                }
            }
            return results;
        } else if self.use_gpu {
            self.gpu_fallback_invocations.fetch_add(1, Ordering::Relaxed);
        }

        self.contract_batch_cpu(d_sym_list, triplet, budget_bytes)
    }

    fn contract_batch_cpu(
        &self,
        d_sym_list: &[Matrix2D],
        triplet: bool,
        budget_bytes: usize,
    ) -> Vec<Matrix2D> {
        let n = self.n_ao;
        let nn = n * n;
        let is_gga = self.func.is_gga();
        let (workers, b_chunk) = fxc_workers_and_b_chunk(n, d_sym_list.len(), budget_bytes);
        let chunk_len = self.points.len().div_ceil(workers).max(FXC_CHUNK_SIZE);
        #[cfg(target_arch = "x86_64")]
        let use_avx512 = std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx512 = false;
        let mut results = Vec::with_capacity(d_sym_list.len());

        for b_slice in d_sym_list.chunks(b_chunk) {
            let b_c = b_slice.len();
            let mut v_all = vec![0.0f64; b_c * nn];

            if !self.cached_batches.is_empty() {
                let c_workers = workers.max(1);
                let c_chunk = self.cached_batches.len().div_ceil(c_workers).max(1);
                let v_cached = self
                    .cached_batches
                    .par_chunks(c_chunk)
                    .map(|batches| {
                        let mut v_loc = vec![0.0f64; b_c * nn];
                        let mut ws = FxcBatchWorkspace::new(n, self.shells.len());
                        for cb in batches {
                            FxcBatchWorkspace::contract_ao_batch(
                                &mut ws.m_sub_all,
                                &mut ws.t_all,
                                &mut ws.z_all,
                                &mut ws.v_sub_all,
                                &mut ws.eta,
                                &mut ws.gx,
                                &mut ws.gy,
                                &mut ws.gz,
                                &mut ws.half_wdv,
                                &mut ws.wu_x,
                                &mut ws.wu_y,
                                &mut ws.wu_z,
                                &cb.ao_indices,
                                &cb.phi,
                                &cb.dphi_x,
                                &cb.dphi_y,
                                &cb.dphi_z,
                                &cb.pts,
                                b_slice,
                                n,
                                is_gga,
                                triplet,
                                use_avx512,
                                &mut v_loc,
                            );
                        }
                        v_loc
                    })
                    .reduce(
                        || vec![0.0f64; b_c * nn],
                        |mut a, b| {
                            for (dst, src) in a.iter_mut().zip(b.iter()) {
                                *dst += *src;
                            }
                            a
                        },
                    );
                for (dst, src) in v_all.iter_mut().zip(v_cached.iter()) {
                    *dst += *src;
                }
            }

            if !self.points.is_empty() {
                let v_stream = self
                    .points
                    .par_chunks(chunk_len)
                    .map(|pt_chunk| {
                    let mut v_loc = vec![0.0f64; b_c * nn];
                    let mut ws = FxcBatchWorkspace::new(n, self.shells.len());

                    for sub_chunk in pt_chunk.chunks(FXC_GEMM_BATCH) {
                        let g_len = sub_chunk.len();
                        if g_len == 0 {
                            continue;
                        }

                        let mut min_c = [f64::INFINITY; 3];
                        let mut max_c = [-f64::INFINITY; 3];
                        for pt in sub_chunk {
                            for q in 0..3 {
                                if pt.coords[q] < min_c[q] {
                                    min_c[q] = pt.coords[q];
                                }
                                if pt.coords[q] > max_c[q] {
                                    max_c[q] = pt.coords[q];
                                }
                            }
                        }

                        ws.candidate_shells.clear();
                        ws.ao_indices.clear();
                        for sh in &self.shells {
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
                                if sub_chunk.iter().any(|pt| {
                                    let px = pt.coords[0] - c_sh[0];
                                    let py = pt.coords[1] - c_sh[1];
                                    let pz = pt.coords[2] - c_sh[2];
                                    px * px + py * py + pz * pz <= cut2
                                }) {
                                    ws.candidate_shells.push(sh);
                                    for c in 0..sh.n_functions() {
                                        ws.ao_indices.push(sh.ao_offset + c);
                                    }
                                }
                            }
                        }

                        let m = ws.ao_indices.len();
                        if m == 0 {
                            continue;
                        }
                        debug_assert!(
                            ws.ao_indices.windows(2).all(|w| w[0] < w[1]),
                            "ao_indices must be strictly ascending"
                        );

                        let mg = m * g_len;
                        ws.prepare_ao(m, g_len, is_gga);
                        ws.coords.clear();
                        for pt in sub_chunk {
                            ws.coords.push(pt.coords);
                        }
                        if is_gga {
                            eval_shells_grad_batch_into(
                                &ws.candidate_shells,
                                &ws.coords,
                                &mut ws.phi[..mg],
                                Some(&mut ws.dphi_x[..mg]),
                                Some(&mut ws.dphi_y[..mg]),
                                Some(&mut ws.dphi_z[..mg]),
                            );
                        } else {
                            eval_shells_grad_batch_into(
                                &ws.candidate_shells,
                                &ws.coords,
                                &mut ws.phi[..mg],
                                None,
                                None,
                                None,
                            );
                        }
                        let empty_d: &[f64] = &[];
                        FxcBatchWorkspace::contract_ao_batch(
                            &mut ws.m_sub_all,
                            &mut ws.t_all,
                            &mut ws.z_all,
                            &mut ws.v_sub_all,
                            &mut ws.eta,
                            &mut ws.gx,
                            &mut ws.gy,
                            &mut ws.gz,
                            &mut ws.half_wdv,
                            &mut ws.wu_x,
                            &mut ws.wu_y,
                            &mut ws.wu_z,
                            &ws.ao_indices,
                            &ws.phi[..mg],
                            if is_gga { &ws.dphi_x[..mg] } else { empty_d },
                            if is_gga { &ws.dphi_y[..mg] } else { empty_d },
                            if is_gga { &ws.dphi_z[..mg] } else { empty_d },
                            sub_chunk,
                            b_slice,
                            n,
                            is_gga,
                            triplet,
                            use_avx512,
                            &mut v_loc,
                        );
                    }

                    v_loc
                })
                .collect::<Vec<_>>()
                .into_iter()
                .reduce(|mut a, b| {
                    for (dst, src) in a.iter_mut().zip(b.iter()) {
                        *dst += *src;
                    }
                    a
                })
                .unwrap_or_else(|| vec![0.0f64; b_c * nn]);
                for (dst, src) in v_all.iter_mut().zip(v_stream.iter()) {
                    *dst += *src;
                }
            }

            for b in 0..b_c {
                let mut mat = Matrix2D::zeros(n, n);
                mat.data.copy_from_slice(&v_all[b * nn..(b + 1) * nn]);
                for i in 0..n {
                    for j in 0..i {
                        let v = mat.data[i * n + j];
                        mat.data[j * n + i] = v;
                    }
                }
                results.push(mat);
            }
        }

        results
    }

    /// Contracts the precomputed Singlet (`triplet = false`) or Triplet (`triplet = true`)
    /// adiabatic XC kernel with a symmetric spatial transition density matrix $M$ (`n_ao x n_ao`),
    /// returning $\delta V^{\text{xc},\alpha}[P_0^\alpha + M, P_0^\beta \pm M]$.
    pub fn contract(&self, m_sym: &Matrix2D, triplet: bool) -> Matrix2D {
        self.contract_batch(std::slice::from_ref(m_sym), triplet)
            .pop()
            .expect("single matrix")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grid::{GridLevel, MolecularGrid};
    use crate::vxc::evaluate_vxc_uks;
    use calchem_model::{Atom, Molecule};

    #[test]
    fn test_fxc_singlet_and_triplet_match_uks_vxc_finite_differences_all_functionals() {
        let mol = Molecule::new(
            vec![
                Atom::from_angstrom("O", [0.0, 0.0, 0.1173]).unwrap(),
                Atom::from_angstrom("H", [0.0, 0.7572, -0.4692]).unwrap(),
                Atom::from_angstrom("H", [0.0, -0.7572, -0.4692]).unwrap(),
            ],
            0,
            1,
        );
        let bs = BasisSet::from_name("6-31g(d)", &mol).unwrap();
        let grid = MolecularGrid::build(&mol, GridLevel::Coarse);
        let n = bs.n_ao;

        // Strictly positive-definite closed-shell total density P_0 = 2 P_alpha > 0
        let mut p0_tot = Matrix2D::zeros(n, n);
        for i in 0..n {
            p0_tot.set(i, i, 0.25 + 0.01 * (i as f64));
            for j in (i + 1)..n {
                let v = 0.015 * (((i * 7 + j * 3) as f64).sin());
                p0_tot.set(i, j, v);
                p0_tot.set(j, i, v);
            }
        }
        // Symmetric transition density perturbation M
        let mut m_sym = Matrix2D::zeros(n, n);
        for i in 0..n {
            for j in i..n {
                let v = 0.02 * (((i * 5 + j * 11 + 1) as f64).cos());
                m_sym.set(i, j, v);
                m_sym.set(j, i, v);
            }
        }

        let eps = 1e-5;
        let build_perturbed = |c_a: f64, c_b: f64| -> (Matrix2D, Matrix2D) {
            let mut pa = Matrix2D::zeros(n, n);
            let mut pb = Matrix2D::zeros(n, n);
            for k in 0..(n * n) {
                pa.data[k] = 0.5 * p0_tot.data[k] + c_a * m_sym.data[k];
                pb.data[k] = 0.5 * p0_tot.data[k] + c_b * m_sym.data[k];
            }
            (pa, pb)
        };

        for func in [
            XcFunctional::Svwn5,
            XcFunctional::Blyp,
            XcFunctional::Pbe,
            XcFunctional::B3lyp,
            XcFunctional::B3lyp5,
            XcFunctional::Pbe0,
        ] {
            let kernel = FxcKernel::new(&bs, &grid, func, &p0_tot);

            for (triplet, sign_b) in [(false, 1.0), (true, -1.0)] {
                let dv_ana = kernel.contract(&m_sym, triplet);
                assert!(
                    dv_ana.sym_frobenius_error() < 1e-13,
                    "Fxc matrix must be symmetric"
                );

                // 4-point central FD of evaluate_vxc_uks
                let (pa_m2, pb_m2) = build_perturbed(-2.0 * eps, -2.0 * sign_b * eps);
                let (pa_m1, pb_m1) = build_perturbed(-eps, -sign_b * eps);
                let (pa_p1, pb_p1) = build_perturbed(eps, sign_b * eps);
                let (pa_p2, pb_p2) = build_perturbed(2.0 * eps, 2.0 * sign_b * eps);

                let (_, va_m2, _) = evaluate_vxc_uks(&bs, &grid, func, &pa_m2, &pb_m2);
                let (_, va_m1, _) = evaluate_vxc_uks(&bs, &grid, func, &pa_m1, &pb_m1);
                let (_, va_p1, _) = evaluate_vxc_uks(&bs, &grid, func, &pa_p1, &pb_p1);
                let (_, va_p2, _) = evaluate_vxc_uks(&bs, &grid, func, &pa_p2, &pb_p2);

                let mut max_err = 0.0f64;
                for k in 0..(n * n) {
                    let fd = (va_m2.data[k] - 8.0 * va_m1.data[k] + 8.0 * va_p1.data[k]
                        - va_p2.data[k])
                        / (12.0 * eps);
                    max_err = max_err.max((dv_ana.data[k] - fd).abs());
                }
                assert!(
                    max_err < 1e-8,
                    "Fxc {func:?} (triplet={triplet}) max error vs UKS Vxc FD = {max_err:.3e}"
                );
            }
        }
    }

    fn contract_pointwise_ref(kernel: &FxcKernel, m_sym: &Matrix2D, triplet: bool) -> Matrix2D {
        let n = kernel.n_ao;
        if n == 0 || (kernel.cached_batches.is_empty() && kernel.points.is_empty()) {
            return Matrix2D::zeros(n, n);
        }
        let is_gga = kernel.func.is_gga();
        let m_slice = &m_sym.data;
        let mut v_loc = vec![0.0f64; n * n];
        let mut active: Vec<AoGradVal> = Vec::with_capacity(n);
        let mut z_vec: Vec<f64> = Vec::with_capacity(n);

        for pt in kernel.cached_batches.iter().flat_map(|cb| cb.pts.iter()).chain(kernel.points.iter()) {
            eval_aos_grad(&kernel.shells, pt.coords, &mut active);
            if active.is_empty() {
                continue;
            }
            let mut eta = 0.0;
            let mut xi = [0.0f64; 3];
            for a_i in &active {
                let row = &m_slice[a_i.mu * n..(a_i.mu + 1) * n];
                let mut s = 0.0;
                for a_j in &active {
                    s += row[a_j.mu] * a_j.val;
                }
                eta += a_i.val * s;
                if is_gga {
                    xi[0] += 2.0 * a_i.grad[0] * s;
                    xi[1] += 2.0 * a_i.grad[1] * s;
                    xi[2] += 2.0 * a_i.grad[2] * s;
                }
            }
            let k = if triplet { &pt.triplet } else { &pt.singlet };
            let w = pt.weight;
            z_vec.clear();
            if is_gga {
                let sigma = dot3(pt.g_s, xi);
                let dv_rho = k.k_rr * eta + k.k_rg * sigma;
                let g_coeff = k.k_rg * eta + k.k_gg * sigma;
                let du = [
                    k.u_iso * xi[0] + g_coeff * pt.g_s[0],
                    k.u_iso * xi[1] + g_coeff * pt.g_s[1],
                    k.u_iso * xi[2] + g_coeff * pt.g_s[2],
                ];
                let half_wdv = 0.5 * w * dv_rho;
                for a_i in &active {
                    z_vec.push(half_wdv * a_i.val + w * dot3(du, a_i.grad));
                }
            } else {
                let half_wdv = 0.5 * w * (k.k_rr * eta);
                for a_i in &active {
                    z_vec.push(half_wdv * a_i.val);
                }
            }
            let m_len = active.len();
            for i in 0..m_len {
                let mu = active[i].mu;
                let phi_i = active[i].val;
                let z_i = z_vec[i];
                let row_out = &mut v_loc[mu * n..(mu + 1) * n];
                for j in 0..m_len {
                    let nu = active[j].mu;
                    row_out[nu] += z_i * active[j].val + phi_i * z_vec[j];
                }
            }
        }

        let mut out = Matrix2D::zeros(n, n);
        out.data = v_loc;
        out
    }

    fn build_water_fxc_inputs() -> (Molecule, BasisSet, MolecularGrid, Matrix2D, Vec<Matrix2D>) {
        let mol = Molecule::new(
            vec![
                Atom::from_angstrom("O", [0.0, 0.0, 0.1173]).unwrap(),
                Atom::from_angstrom("H", [0.0, 0.7572, -0.4692]).unwrap(),
                Atom::from_angstrom("H", [0.0, -0.7572, -0.4692]).unwrap(),
            ],
            0,
            1,
        );
        let bs = BasisSet::from_name("6-31g(d)", &mol).unwrap();
        let grid = MolecularGrid::build(&mol, GridLevel::Coarse);
        let n = bs.n_ao;

        let mut p0_tot = Matrix2D::zeros(n, n);
        for i in 0..n {
            p0_tot.set(i, i, 0.25 + 0.01 * (i as f64));
            for j in (i + 1)..n {
                let v = 0.015 * (((i * 7 + j * 3) as f64).sin());
                p0_tot.set(i, j, v);
                p0_tot.set(j, i, v);
            }
        }

        let mut d_list = Vec::with_capacity(5);
        for b in 0..5 {
            let mut m_sym = Matrix2D::zeros(n, n);
            for i in 0..n {
                for j in i..n {
                    let v = 0.02 * (((i * (5 + b) + j * (11 + 2 * b) + b + 1) as f64).cos());
                    m_sym.set(i, j, v);
                    m_sym.set(j, i, v);
                }
            }
            d_list.push(m_sym);
        }
        (mol, bs, grid, p0_tot, d_list)
    }

    #[test]
    fn test_fxc_contract_batch_matches_pointwise_reference_and_fd() {
        let (_mol, bs, grid, p0_tot, d_list) = build_water_fxc_inputs();
        let n = bs.n_ao;
        let eps = 1e-5;

        for func in [
            XcFunctional::Svwn5,
            XcFunctional::Pbe,
            XcFunctional::B3lyp,
            XcFunctional::CamB3lyp,
        ] {
            let kernel = FxcKernel::new(&bs, &grid, func, &p0_tot);
            for (triplet, sign_b) in [(false, 1.0), (true, -1.0)] {
                let batch = kernel.contract_batch(&d_list, triplet);
                assert_eq!(batch.len(), d_list.len());

                let single = kernel.contract_batch(&d_list[..1], triplet);
                let via_contract = kernel.contract(&d_list[0], triplet);
                for k in 0..(n * n) {
                    assert!((batch[0].data[k] - single[0].data[k]).abs() <= 1e-13);
                    assert!((batch[0].data[k] - via_contract.data[k]).abs() <= 1e-13);
                }

                for (b, m_sym) in d_list.iter().enumerate() {
                    assert!(
                        batch[b].sym_frobenius_error() < 1e-13,
                        "Fxc contract_batch output not symmetric for {func:?} b={b}"
                    );
                    let ref_mat = contract_pointwise_ref(&kernel, m_sym, triplet);
                    let max_err = batch[b]
                        .data
                        .iter()
                        .zip(&ref_mat.data)
                        .map(|(a, c)| (a - c).abs())
                        .fold(0.0f64, f64::max);
                    assert!(
                        max_err <= 1e-13,
                        "Fxc contract_batch vs pointwise ref error {max_err:.3e} for {func:?} triplet={triplet} b={b}"
                    );
                }

                // Cross-check batch[0] against 4-point central FD of UKS Vxc
                let m0 = &d_list[0];
                let build_perturbed = |c_a: f64, c_b: f64| -> (Matrix2D, Matrix2D) {
                    let mut pa = Matrix2D::zeros(n, n);
                    let mut pb = Matrix2D::zeros(n, n);
                    for k in 0..(n * n) {
                        pa.data[k] = 0.5 * p0_tot.data[k] + c_a * m0.data[k];
                        pb.data[k] = 0.5 * p0_tot.data[k] + c_b * m0.data[k];
                    }
                    (pa, pb)
                };
                let (pa_m2, pb_m2) = build_perturbed(-2.0 * eps, -2.0 * sign_b * eps);
                let (pa_m1, pb_m1) = build_perturbed(-eps, -sign_b * eps);
                let (pa_p1, pb_p1) = build_perturbed(eps, sign_b * eps);
                let (pa_p2, pb_p2) = build_perturbed(2.0 * eps, 2.0 * sign_b * eps);
                let (_, va_m2, _) = evaluate_vxc_uks(&bs, &grid, func, &pa_m2, &pb_m2);
                let (_, va_m1, _) = evaluate_vxc_uks(&bs, &grid, func, &pa_m1, &pb_m1);
                let (_, va_p1, _) = evaluate_vxc_uks(&bs, &grid, func, &pa_p1, &pb_p1);
                let (_, va_p2, _) = evaluate_vxc_uks(&bs, &grid, func, &pa_p2, &pb_p2);
                let mut fd_err = 0.0f64;
                for k in 0..(n * n) {
                    let fd = (va_m2.data[k] - 8.0 * va_m1.data[k] + 8.0 * va_p1.data[k]
                        - va_p2.data[k])
                        / (12.0 * eps);
                    fd_err = fd_err.max((batch[0].data[k] - fd).abs());
                }
                assert!(
                    fd_err < 1e-8,
                    "Fxc contract_batch FD mismatch {fd_err:.3e} for {func:?} triplet={triplet}"
                );
            }
        }
    }

    #[test]
    fn test_fxc_contract_batch_edge_cases_and_b_chunking() {
        let (_mol, bs, grid, p0_tot, d_list) = build_water_fxc_inputs();
        let n = bs.n_ao;

        let kernel = FxcKernel::new(&bs, &grid, XcFunctional::B3lyp, &p0_tot);
        assert!(kernel.contract_batch(&[], false).is_empty());

        let empty_grid = MolecularGrid {
            points: Vec::new(),
            level: GridLevel::Coarse,
            streaming: None,
        };
        let empty_kernel = FxcKernel::new(&bs, &empty_grid, XcFunctional::B3lyp, &p0_tot);
        let zero_outs = empty_kernel.contract_batch(&d_list, false);
        assert_eq!(zero_outs.len(), d_list.len());
        for mat in &zero_outs {
            assert_eq!(mat.rows, n);
            assert_eq!(mat.cols, n);
            assert!(mat.data.iter().all(|&v| v == 0.0));
        }

        // Forced multi-pass B-chunking across LDA (Svwn5) and GGA (B3lyp)
        for func in [XcFunctional::Svwn5, XcFunctional::B3lyp] {
            let k = FxcKernel::new(&bs, &grid, func, &p0_tot);
            for triplet in [false, true] {
                let unchunked = k.contract_batch(&d_list, triplet);
                let chunked = k.contract_batch_with_budget(&d_list, triplet, 32 * 1024);
                assert_eq!(chunked.len(), unchunked.len());
                for (u, c) in unchunked.iter().zip(&chunked) {
                    let max_err = u
                        .data
                        .iter()
                        .zip(&c.data)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f64, f64::max);
                    assert!(
                        max_err <= 1e-13,
                        "Forced B-chunking mismatch {max_err:.3e} for {func:?} triplet={triplet}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_fxc_contract_batch_wb97xd_and_zero_collinear_trial_vectors() {
        let (_mol, bs, grid, p0_tot, d_list) = build_water_fxc_inputs();
        let n = bs.n_ao;
        let kernel = FxcKernel::new(&bs, &grid, XcFunctional::Wb97xd, &p0_tot);

        let zero_m = Matrix2D::zeros(n, n);
        let mut scaled_m = d_list[0].clone();
        for v in &mut scaled_m.data {
            *v *= 2.5;
        }
        let batch = vec![zero_m, d_list[0].clone(), scaled_m];
        for triplet in [false, true] {
            let out = kernel.contract_batch(&batch, triplet);
            assert_eq!(out.len(), 3);
            assert!(out[0].data.iter().all(|&v| v == 0.0));
            let ref_mat = contract_pointwise_ref(&kernel, &d_list[0], triplet);
            for idx in 0..(n * n) {
                assert!((out[1].data[idx] - ref_mat.data[idx]).abs() < 1e-13);
                assert!((out[2].data[idx] - 2.5 * out[1].data[idx]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn test_fxc_gpu_contract_batch_parity_and_tight_vram_fallback() {
        let _guard = crate::GPU_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (_mol, bs, grid, p0_tot, d_list) = build_water_fxc_inputs();
        for func in [
            XcFunctional::Svwn5,
            XcFunctional::Pbe,
            XcFunctional::B3lyp,
            XcFunctional::CamB3lyp,
        ] {
            let k_cpu = FxcKernel::new_with_gpu(&bs, &grid, func, &p0_tot, false);
            let k_gpu = FxcKernel::new_with_gpu(&bs, &grid, func, &p0_tot, true);
            for triplet in [false, true] {
                let cpu_out = k_cpu.contract_batch(&d_list, triplet);
                let gpu_out = k_gpu.contract_batch(&d_list, triplet);
                assert_eq!(cpu_out.len(), gpu_out.len());
                for (b, (c, g)) in cpu_out.iter().zip(gpu_out.iter()).enumerate() {
                    let max_err = c
                        .data
                        .iter()
                        .zip(g.data.iter())
                        .map(|(a, x)| (a - x).abs())
                        .fold(0.0f64, f64::max);
                    assert!(
                        max_err < 1e-5,
                        "GPU FxcKernel (FP32-compute) mismatch for {func:?} triplet={triplet} vec={b}: max_err={max_err:.3e}"
                    );
                }
            }
            if calchem_cuda::is_cuda_available() {
                assert!(
                    k_gpu.gpu_kernel_invocations() >= 3 && k_gpu.gpu_fallback_invocations() == 0,
                    "Expected clean GPU Fxc invocations for {func:?}: k={}, fb={}",
                    k_gpu.gpu_kernel_invocations(),
                    k_gpu.gpu_fallback_invocations()
                );
            }
        }
        // Also verify exact FP64 override (CALCHEM_FXC_FP64=1) matches CPU to < 1e-11
        if calchem_cuda::is_cuda_available() {
            std::env::set_var("CALCHEM_FXC_FP64", "1");
            let k_cpu64 = FxcKernel::new_with_gpu(&bs, &grid, XcFunctional::B3lyp, &p0_tot, false);
            let k_gpu64 = FxcKernel::new_with_gpu(&bs, &grid, XcFunctional::B3lyp, &p0_tot, true);
            let cpu_o = k_cpu64.contract_batch(&d_list, false);
            let gpu_o = k_gpu64.contract_batch(&d_list, false);
            std::env::remove_var("CALCHEM_FXC_FP64");
            for (b, (c, g)) in cpu_o.iter().zip(gpu_o.iter()).enumerate() {
                let max_err = c
                    .data
                    .iter()
                    .zip(g.data.iter())
                    .map(|(a, x)| (a - x).abs())
                    .fold(0.0f64, f64::max);
                assert!(
                    max_err < 1e-11,
                    "GPU FxcKernel (FP64 override) mismatch vec={b}: max_err={max_err:.3e}"
                );
            }
        }

        if calchem_cuda::is_cuda_available() {
            std::env::set_var("CALCHEM_MAX_GPU_MEM_MB", "1");
            let k_tight = FxcKernel::new_with_gpu(&bs, &grid, XcFunctional::B3lyp, &p0_tot, true);
            let tight_out = k_tight.contract_batch(&d_list, false);
            std::env::remove_var("CALCHEM_MAX_GPU_MEM_MB");
            let k_ref = FxcKernel::new(&bs, &grid, XcFunctional::B3lyp, &p0_tot);
            let ref_out = k_ref.contract_batch(&d_list, false);
            assert!(
                k_tight.gpu_fallback_invocations() >= 1,
                "Expected tight-VRAM fallback in FxcKernel"
            );
            for (b, (r, t)) in ref_out.iter().zip(tight_out.iter()).enumerate() {
                let max_err = r
                    .data
                    .iter()
                    .zip(t.data.iter())
                    .map(|(a, x)| (a - x).abs())
                    .fold(0.0f64, f64::max);
                assert!(
                    max_err < 1e-12,
                    "Tight-VRAM FxcKernel fallback mismatch vec={b}: max_err={max_err:.3e}"
                );
            }
        }
    }
}
