//! Periodic real-space Becke-grid DFT exchange-correlation (`V_xc(k)`) evaluation
//! supporting LDA (`SVWN5`), GGA (`BLYP`, `PBE`), hybrids (`B3LYP`, `B3LYP5`, `PBE0`),
//! and meta-GGA (`r2SCAN`, `TPSS`, `TPSSh`, `M06-2X`).

use calchem_basis::BasisSet;
use calchem_dft::{eval_pbc_ao_at_point, eval_xc_spin_mgga, GridPoint, XcFunctional};
use calchem_model::KPoint;
use calchem_tensor::{c64, CMatrix2D};
use rayon::prelude::*;

/// Cached pointwise XC potential densities from the converged SCF cycle, enabling fast
/// non-self-consistent band-structure `V_xc(k)` evaluation at arbitrary k-points.
#[derive(Debug, Clone)]
pub struct PbcGridDensityCache {
    pub v_rho: Vec<f64>,
    pub g_vec: Vec<[f64; 3]>,
    pub v_tau: Vec<f64>,
    pub e_xc: f64,
    pub n_elec_integrated: f64,
}

/// Evaluates periodic closed-shell `E_xc`, `V_xc(k)` for every k-point in `kmesh`,
/// and the integrated unit-cell electron count `int rho(r) d^3r`.
pub fn eval_pbc_vxc_rks(
    basis: &BasisSet,
    ls_ao: &[[f64; 3]],
    kmesh: &[KPoint],
    grid: &[GridPoint],
    p_k: &[CMatrix2D],
    xc: XcFunctional,
    return_cache: bool,
) -> (f64, Vec<CMatrix2D>, f64, Option<PbcGridDensityCache>) {
    let n_ao = basis.n_ao;
    let n_k = kmesh.len();
    let k_carts: Vec<[f64; 3]> = kmesh.iter().map(|k| k.cart_bohr_inv).collect();
    let need_grad = xc.is_gga();
    let need_tau = xc.is_meta_gga();

    // Pre-split into chunks for clean parallel reduction & optional cache retention
    let chunk_size = 512usize.max(grid.len() / (rayon::current_num_threads().max(1) * 4) + 1);
    let chunks: Vec<(usize, &[GridPoint])> = grid
        .chunks(chunk_size)
        .enumerate()
        .collect();

    let parts: Vec<(f64, f64, Vec<CMatrix2D>, Vec<(usize, f64, [f64; 3], f64)>)> = chunks
        .into_par_iter()
        .map(|(c_idx, pts)| {
            let mut e_xc = 0.0f64;
            let mut ne_int = 0.0f64;
            let mut v_mats: Vec<CMatrix2D> = (0..n_k).map(|_| CMatrix2D::zeros(n_ao, n_ao)).collect();
            let mut cache_rows = if return_cache {
                Vec::with_capacity(pts.len())
            } else {
                Vec::new()
            };

            let mut ao_k = vec![c64::new(0.0, 0.0); n_k * n_ao];
            let mut gao_k: [Vec<c64>; 3] = if need_grad {
                [
                    vec![c64::new(0.0, 0.0); n_k * n_ao],
                    vec![c64::new(0.0, 0.0); n_k * n_ao],
                    vec![c64::new(0.0, 0.0); n_k * n_ao],
                ]
            } else {
                [Vec::new(), Vec::new(), Vec::new()]
            };
            let mut ph_buf = vec![c64::new(0.0, 0.0); n_k];
            let mut p_ao = vec![c64::new(0.0, 0.0); n_ao];
            let mut gp_ao = [
                vec![c64::new(0.0, 0.0); n_ao],
                vec![c64::new(0.0, 0.0); n_ao],
                vec![c64::new(0.0, 0.0); n_ao],
            ];

            let base_idx = c_idx * chunk_size;
            for (local_i, gp) in pts.iter().enumerate() {
                eval_pbc_ao_at_point(
                    basis,
                    ls_ao,
                    &k_carts,
                    gp.coords,
                    need_grad,
                    &mut ao_k,
                    &mut gao_k,
                    &mut ph_buf,
                );
                let mut rho = 0.0f64;
                let mut grad = [0.0f64; 3];
                let mut tau = 0.0f64;

                for ik in 0..n_k {
                    let wk = kmesh[ik].weight;
                    let pk = &p_k[ik];
                    let ao = &ao_k[ik * n_ao..(ik + 1) * n_ao];
                    // p_ao[mu] = sum_nu P_{mu,nu}(k) * conj(ao[nu])
                    for mu in 0..n_ao {
                        let row = &pk.data[mu * n_ao..(mu + 1) * n_ao];
                        let mut acc = c64::new(0.0, 0.0);
                        for nu in 0..n_ao {
                            acc += row[nu] * ao[nu].conj();
                        }
                        p_ao[mu] = acc;
                    }
                    let mut rk = 0.0f64;
                    for mu in 0..n_ao {
                        let prod = ao[mu] * p_ao[mu];
                        rk += prod.re;
                    }
                    rho += wk * rk;
                    if need_grad {
                        let gx = &gao_k[0][ik * n_ao..(ik + 1) * n_ao];
                        let gy = &gao_k[1][ik * n_ao..(ik + 1) * n_ao];
                        let gz = &gao_k[2][ik * n_ao..(ik + 1) * n_ao];
                        let mut g_k = [0.0f64; 3];
                        for mu in 0..n_ao {
                            let pm = p_ao[mu];
                            g_k[0] += (gx[mu] * pm).re;
                            g_k[1] += (gy[mu] * pm).re;
                            g_k[2] += (gz[mu] * pm).re;
                        }
                        grad[0] += 2.0 * wk * g_k[0];
                        grad[1] += 2.0 * wk * g_k[1];
                        grad[2] += 2.0 * wk * g_k[2];
                        if need_tau {
                            let mut tk = 0.0f64;
                            for q in 0..3 {
                                let gq = &gao_k[q][ik * n_ao..(ik + 1) * n_ao];
                                for mu in 0..n_ao {
                                    let row = &pk.data[mu * n_ao..(mu + 1) * n_ao];
                                    let mut acc = c64::new(0.0, 0.0);
                                    for nu in 0..n_ao {
                                        acc += row[nu] * gq[nu].conj();
                                    }
                                    gp_ao[q][mu] = acc;
                                    tk += (gq[mu] * acc).re;
                                }
                            }
                            tau += 0.5 * wk * tk;
                        }
                    }
                }

                let w = gp.weight;
                if rho < 1e-18 {
                    if return_cache {
                        cache_rows.push((base_idx + local_i, 0.0, [0.0; 3], 0.0));
                    }
                    continue;
                }
                ne_int += w * rho;

                let rs = 0.5 * rho;
                let gs = 0.25 * (grad[0] * grad[0] + grad[1] * grad[1] + grad[2] * grad[2]);
                let ts = 0.5 * tau;
                let out = eval_xc_spin_mgga(xc, rs, rs, gs, gs, gs, ts, ts);
                e_xc += w * out.f_xc;

                let v_rho = w * out.v_rho_a;
                let v_gam_tot = w * (2.0 * out.v_gamma_aa + out.v_gamma_ab) * 0.5;
                let gv = [
                    v_gam_tot * grad[0],
                    v_gam_tot * grad[1],
                    v_gam_tot * grad[2],
                ];
                let v_tau = if need_tau { 0.5 * w * out.v_tau_a } else { 0.0 };

                if return_cache {
                    cache_rows.push((base_idx + local_i, v_rho, gv, v_tau));
                }

                for ik in 0..n_k {
                    let ao = &ao_k[ik * n_ao..(ik + 1) * n_ao];
                    let vm = &mut v_mats[ik];
                    if !need_grad {
                        for mu in 0..n_ao {
                            let a_mu = ao[mu].conj() * c64::new(v_rho, 0.0);
                            if a_mu.re.abs() + a_mu.im.abs() < 1e-18 {
                                continue;
                            }
                            for nu in mu..n_ao {
                                vm.data[mu * n_ao + nu] += a_mu * ao[nu];
                            }
                        }
                    } else {
                        let gx = &gao_k[0][ik * n_ao..(ik + 1) * n_ao];
                        let gy = &gao_k[1][ik * n_ao..(ik + 1) * n_ao];
                        let gz = &gao_k[2][ik * n_ao..(ik + 1) * n_ao];
                        for mu in 0..n_ao {
                            let am = ao[mu].conj();
                            let d_mu = c64::new(
                                gx[mu].re * gv[0] + gy[mu].re * gv[1] + gz[mu].re * gv[2],
                                -(gx[mu].im * gv[0] + gy[mu].im * gv[1] + gz[mu].im * gv[2]),
                            );
                            let base_mu = am * c64::new(v_rho, 0.0) + d_mu;
                            for nu in mu..n_ao {
                                let an = ao[nu];
                                let d_nu = c64::new(
                                    gx[nu].re * gv[0] + gy[nu].re * gv[1] + gz[nu].re * gv[2],
                                    gx[nu].im * gv[0] + gy[nu].im * gv[1] + gz[nu].im * gv[2],
                                );
                                let mut contrib = base_mu * an + am * d_nu;
                                if need_tau {
                                    let dot_g = gx[mu].conj() * gx[nu]
                                        + gy[mu].conj() * gy[nu]
                                        + gz[mu].conj() * gz[nu];
                                    contrib += c64::new(v_tau, 0.0) * dot_g;
                                }
                                vm.data[mu * n_ao + nu] += contrib;
                            }
                        }
                    }
                }
            }
            (e_xc, ne_int, v_mats, cache_rows)
        })
        .collect();

    let mut e_xc_tot = 0.0f64;
    let mut ne_tot = 0.0f64;
    let mut v_tot: Vec<CMatrix2D> = (0..n_k).map(|_| CMatrix2D::zeros(n_ao, n_ao)).collect();
    let mut cache_opt = if return_cache {
        Some(PbcGridDensityCache {
            v_rho: vec![0.0; grid.len()],
            g_vec: vec![[0.0; 3]; grid.len()],
            v_tau: vec![0.0; grid.len()],
            e_xc: 0.0,
            n_elec_integrated: 0.0,
        })
    } else {
        None
    };

    for (e, ne, vm, rows) in parts {
        e_xc_tot += e;
        ne_tot += ne;
        for ik in 0..n_k {
            for idx in 0..n_ao * n_ao {
                v_tot[ik].data[idx] += vm[ik].data[idx];
            }
        }
        if let Some(ref mut c) = cache_opt {
            for (gi, vr, gv, vt) in rows {
                c.v_rho[gi] = vr;
                c.g_vec[gi] = gv;
                c.v_tau[gi] = vt;
            }
        }
    }
    // Mirror strictly upper triangle into lower triangle for exact Hermiticity
    for vm in &mut v_tot {
        for mu in 0..n_ao {
            vm.data[mu * n_ao + mu].im = 0.0;
            for nu in (mu + 1)..n_ao {
                let u = vm.data[mu * n_ao + nu];
                vm.data[nu * n_ao + mu] = u.conj();
            }
        }
    }
    if let Some(ref mut c) = cache_opt {
        c.e_xc = e_xc_tot;
        c.n_elec_integrated = ne_tot;
    }
    (e_xc_tot, v_tot, ne_tot, cache_opt)
}

/// Evaluates `V_xc(k)` on arbitrary band-structure path k-points using the converged
/// pointwise XC potential cache from the SCF cycle.
pub fn eval_pbc_vxc_from_cache(
    basis: &BasisSet,
    ls_ao: &[[f64; 3]],
    k_path: &[KPoint],
    grid: &[GridPoint],
    cache: &PbcGridDensityCache,
    need_grad: bool,
    need_tau: bool,
) -> Vec<CMatrix2D> {
    let n_ao = basis.n_ao;
    let n_k = k_path.len();
    let k_carts: Vec<[f64; 3]> = k_path.iter().map(|k| k.cart_bohr_inv).collect();
    let chunk_size = 512usize.max(grid.len() / (rayon::current_num_threads().max(1) * 4) + 1);
    let parts: Vec<Vec<CMatrix2D>> = grid
        .chunks(chunk_size)
        .enumerate()
        .collect::<Vec<_>>()
        .into_par_iter()
        .map(|(c_idx, pts)| {
            let mut v_mats: Vec<CMatrix2D> = (0..n_k).map(|_| CMatrix2D::zeros(n_ao, n_ao)).collect();
            let mut ao_k = vec![c64::new(0.0, 0.0); n_k * n_ao];
            let mut gao_k: [Vec<c64>; 3] = if need_grad {
                [
                    vec![c64::new(0.0, 0.0); n_k * n_ao],
                    vec![c64::new(0.0, 0.0); n_k * n_ao],
                    vec![c64::new(0.0, 0.0); n_k * n_ao],
                ]
            } else {
                [Vec::new(), Vec::new(), Vec::new()]
            };
            let mut ph_buf = vec![c64::new(0.0, 0.0); n_k];
            let base = c_idx * chunk_size;
            for (li, gp) in pts.iter().enumerate() {
                let gi = base + li;
                let v_rho = cache.v_rho[gi];
                let gv = cache.g_vec[gi];
                let v_tau = cache.v_tau[gi];
                if v_rho == 0.0 && gv[0] == 0.0 && gv[1] == 0.0 && gv[2] == 0.0 && v_tau == 0.0 {
                    continue;
                }
                eval_pbc_ao_at_point(
                    basis,
                    ls_ao,
                    &k_carts,
                    gp.coords,
                    need_grad,
                    &mut ao_k,
                    &mut gao_k,
                    &mut ph_buf,
                );
                for ik in 0..n_k {
                    let ao = &ao_k[ik * n_ao..(ik + 1) * n_ao];
                    let vm = &mut v_mats[ik];
                    if !need_grad {
                        for mu in 0..n_ao {
                            let a_mu = ao[mu].conj() * c64::new(v_rho, 0.0);
                            for nu in mu..n_ao {
                                vm.data[mu * n_ao + nu] += a_mu * ao[nu];
                            }
                        }
                    } else {
                        let gx = &gao_k[0][ik * n_ao..(ik + 1) * n_ao];
                        let gy = &gao_k[1][ik * n_ao..(ik + 1) * n_ao];
                        let gz = &gao_k[2][ik * n_ao..(ik + 1) * n_ao];
                        for mu in 0..n_ao {
                            let am = ao[mu].conj();
                            let d_mu = c64::new(
                                gx[mu].re * gv[0] + gy[mu].re * gv[1] + gz[mu].re * gv[2],
                                -(gx[mu].im * gv[0] + gy[mu].im * gv[1] + gz[mu].im * gv[2]),
                            );
                            let base_mu = am * c64::new(v_rho, 0.0) + d_mu;
                            for nu in mu..n_ao {
                                let an = ao[nu];
                                let d_nu = c64::new(
                                    gx[nu].re * gv[0] + gy[nu].re * gv[1] + gz[nu].re * gv[2],
                                    gx[nu].im * gv[0] + gy[nu].im * gv[1] + gz[nu].im * gv[2],
                                );
                                let mut contrib = base_mu * an + am * d_nu;
                                if need_tau {
                                    let dot_g = gx[mu].conj() * gx[nu]
                                        + gy[mu].conj() * gy[nu]
                                        + gz[mu].conj() * gz[nu];
                                    contrib += c64::new(v_tau, 0.0) * dot_g;
                                }
                                vm.data[mu * n_ao + nu] += contrib;
                            }
                        }
                    }
                }
            }
            v_mats
        })
        .collect();

    let mut v_tot: Vec<CMatrix2D> = (0..n_k).map(|_| CMatrix2D::zeros(n_ao, n_ao)).collect();
    for vm_part in parts {
        for ik in 0..n_k {
            for idx in 0..n_ao * n_ao {
                v_tot[ik].data[idx] += vm_part[ik].data[idx];
            }
        }
    }
    for vm in &mut v_tot {
        for mu in 0..n_ao {
            vm.data[mu * n_ao + mu].im = 0.0;
            for nu in (mu + 1)..n_ao {
                let u = vm.data[mu * n_ao + nu];
                vm.data[nu * n_ao + mu] = u.conj();
            }
        }
    }
    v_tot
}
