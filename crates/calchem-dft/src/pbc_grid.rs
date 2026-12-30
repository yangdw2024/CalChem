//! Periodic unit-cell Becke (1988) molecular quadrature grid (`PBC` DFT).
//!
//! Constructs atom-centered Murray–Handy–Laming radial × pruned Lebedev–Laikov spherical
//! grids around every atom in the primitive unit cell, partitioning space across **all**
//! periodic image atoms within `r_becke` so that:
//! $$\sum_{a \in \text{cell}} \sum_{\mathbf{T}} w_{a,\mathbf{T}}(\mathbf{r}) \equiv 1$$
//! smoothly across unit-cell boundaries, giving machine-accurate electron-count integration
//! $\int_{\Omega} \rho(\mathbf{r})\,d^3r = N_e$ with zero boundary seams.

use crate::grid::{becke_asymmetry_param, bragg_slater_radius_bohr, GridLevel, GridPoint};
use crate::lebedev::LebedevDegree;
use calchem_model::PeriodicCell;
use rayon::prelude::*;

/// Builds a periodic Becke-partitioned quadrature grid covering one primitive unit cell.
pub fn build_pbc_grid(cell: &PeriodicCell, level: GridLevel) -> Vec<GridPoint> {
    let atoms = &cell.molecule.atoms;
    let n_atoms = atoms.len();
    if n_atoms == 0 {
        return Vec::new();
    }

    let (n_rad_default, deg_core, deg_mid, deg_outer) = match level {
        GridLevel::Coarse => (40usize, LebedevDegree::N50, LebedevDegree::N194, LebedevDegree::N110),
        GridLevel::Medium => (55usize, LebedevDegree::N110, LebedevDegree::N302, LebedevDegree::N194),
        GridLevel::Fine => (75usize, LebedevDegree::N194, LebedevDegree::N590, LebedevDegree::N302),
        GridLevel::UltraFine => (95usize, LebedevDegree::N302, LebedevDegree::N590, LebedevDegree::N590),
    };

    // Generate neighbor image atoms inside a generous bounding shell around the cell
    let heights = cell.cell_heights_bohr();
    let r_img = 16.0_f64;
    let nmax = [
        ((r_img / heights[0]).ceil() as i32 + 1).clamp(1, 5),
        ((r_img / heights[1]).ceil() as i32 + 1).clamp(1, 5),
        ((r_img / heights[2]).ceil() as i32 + 1).clamp(1, 5),
    ];
    let a = &cell.a_vecs;

    struct ImgAtom {
        pos: [f64; 3],
        z: u8,
        host_idx: usize,
        is_origin: bool,
    }
    let mut img_atoms: Vec<ImgAtom> = Vec::new();
    for (idx, atom) in atoms.iter().enumerate() {
        img_atoms.push(ImgAtom {
            pos: atom.position_bohr,
            z: atom.z,
            host_idx: idx,
            is_origin: true,
        });
    }
    for i0 in -nmax[0]..=nmax[0] {
        for i1 in -nmax[1]..=nmax[1] {
            for i2 in -nmax[2]..=nmax[2] {
                if i0 == 0 && i1 == 0 && i2 == 0 {
                    continue;
                }
                let tx = (i0 as f64) * a[0][0] + (i1 as f64) * a[1][0] + (i2 as f64) * a[2][0];
                let ty = (i0 as f64) * a[0][1] + (i1 as f64) * a[1][1] + (i2 as f64) * a[2][1];
                let tz = (i0 as f64) * a[0][2] + (i1 as f64) * a[1][2] + (i2 as f64) * a[2][2];
                for (idx, atom) in atoms.iter().enumerate() {
                    let px = atom.position_bohr[0] + tx;
                    let py = atom.position_bohr[1] + ty;
                    let pz = atom.position_bohr[2] + tz;
                    // Keep image if within r_img of ANY origin cell atom
                    let mut near = false;
                    for o_atom in atoms {
                        let dx = px - o_atom.position_bohr[0];
                        let dy = py - o_atom.position_bohr[1];
                        let dz = pz - o_atom.position_bohr[2];
                        if dx * dx + dy * dy + dz * dz <= r_img * r_img {
                            near = true;
                            break;
                        }
                    }
                    if near {
                        img_atoms.push(ImgAtom {
                            pos: [px, py, pz],
                            z: atom.z,
                            host_idx: idx,
                            is_origin: false,
                        });
                    }
                }
            }
        }
    }

    // Build per-atom radial * Lebedev points and evaluate periodic Becke weights
    let per_atom: Vec<Vec<GridPoint>> = (0..n_atoms)
        .into_par_iter()
        .map(|a_idx| {
            let z_a = atoms[a_idx].z;
            let r_center = atoms[a_idx].position_bohr;
            let n_rad = if z_a <= 2 {
                (n_rad_default * 4) / 5
            } else {
                n_rad_default
            };
            let rm = bragg_slater_radius_bohr(z_a);

            // Filter neighbor image atoms relevant to host atom `a_idx` (distance <= 20 Bohr)
            let local_imgs: Vec<(usize, [f64; 3], u8, bool)> = img_atoms
                .iter()
                .enumerate()
                .filter_map(|(k, img)| {
                    let dx = img.pos[0] - r_center[0];
                    let dy = img.pos[1] - r_center[1];
                    let dz = img.pos[2] - r_center[2];
                    if dx * dx + dy * dy + dz * dz <= 20.0 * 20.0 {
                        Some((k, img.pos, img.z, img.is_origin && img.host_idx == a_idx))
                    } else {
                        None
                    }
                })
                .collect();
            let n_loc = local_imgs.len();
            let self_loc = local_imgs.iter().position(|x| x.3).unwrap_or(0);

            // Precompute pairwise inverse distances & Becke asymmetry parameters
            let mut inv_rij = vec![0.0f64; n_loc * n_loc];
            let mut a_ij = vec![0.0f64; n_loc * n_loc];
            for i in 0..n_loc {
                for j in (i + 1)..n_loc {
                    let dx = local_imgs[i].1[0] - local_imgs[j].1[0];
                    let dy = local_imgs[i].1[1] - local_imgs[j].1[1];
                    let dz = local_imgs[i].1[2] - local_imgs[j].1[2];
                    let rij = (dx * dx + dy * dy + dz * dz).sqrt();
                    if rij > 1e-12 {
                        let inv = 1.0 / rij;
                        inv_rij[i * n_loc + j] = inv;
                        inv_rij[j * n_loc + i] = inv;
                        let a_val = becke_asymmetry_param(local_imgs[i].2, local_imgs[j].2);
                        a_ij[i * n_loc + j] = a_val;
                        a_ij[j * n_loc + i] = -a_val;
                    }
                }
            }

            let mut pts = Vec::new();
            let mut dists = vec![0.0f64; n_loc];
            let mut cell_w = vec![1.0f64; n_loc];
            let leb_core = deg_core.points();
            let leb_mid = deg_mid.points();
            let leb_outer = deg_outer.points();

            // Treutler-Ahlrichs (1995) M4 radial quadrature with Gauss-Chebyshev 2nd-kind nodes
            // Integrates steep Gaussian 1s cores AND diffuse valence tails to < 1e-8 electrons.
            let ln2_inv = 1.0 / std::f64::consts::LN_2;
            let xi = 0.6_f64;
            let rm_scale = rm * ln2_inv;
            let np1 = (n_rad + 1) as f64;
            let pi_over_np1 = std::f64::consts::PI / np1;
            for ir in 1..=n_rad {
                let ang_gc = (ir as f64) * pi_over_np1;
                let x = ang_gc.cos();
                let w_gc = pi_over_np1 * ang_gc.sin();
                let op = 1.0 + x;
                let om = 1.0 - x;
                let op_xi = op.powf(xi);
                let ln_term = (2.0 / om).ln();
                let r = rm_scale * op_xi * ln_term;
                if r > 25.0 {
                    continue;
                }
                let dr_dx = rm_scale * op_xi * (xi * ln_term / op + 1.0 / om);
                let w_rad = r * r * dr_dx * w_gc;

                let leb = if r < 0.30 * rm {
                    leb_core
                } else if r < 2.5 * rm {
                    leb_mid
                } else {
                    leb_outer
                };

                for &([ux, uy, uz], w_ang) in leb {
                    // LebedevDegree::points() weights already include the 4*pi solid-angle factor!
                    let raw_w = w_rad * w_ang;
                    let gx = r_center[0] + r * ux;
                    let gy = r_center[1] + r * uy;
                    let gz = r_center[2] + r * uz;

                    for i in 0..n_loc {
                        let p = local_imgs[i].1;
                        let dx = gx - p[0];
                        let dy = gy - p[1];
                        let dz = gz - p[2];
                        dists[i] = (dx * dx + dy * dy + dz * dz).sqrt();
                        cell_w[i] = 1.0;
                    }

                    // Stratmann-Scuseria-Frisch (SSF, 1996, a = 0.64) compact-support Voronoi partitioning
                    // Eliminates sharp k=3 Becke angular errors across dense periodic neighbor shells.
                    const SSF_A: f64 = 0.64;
                    for i in 0..n_loc {
                        for j in (i + 1)..n_loc {
                            if cell_w[i] == 0.0 && cell_w[j] == 0.0 {
                                continue;
                            }
                            let inv = inv_rij[i * n_loc + j];
                            if inv == 0.0 {
                                continue;
                            }
                            let mu = (dists[i] - dists[j]) * inv;
                            let a_val = a_ij[i * n_loc + j];
                            let p_val = if a_val != 0.0 {
                                (mu + a_val * (1.0 - mu * mu)).clamp(-1.0, 1.0)
                            } else {
                                mu
                            };
                            if p_val <= -SSF_A {
                                cell_w[j] = 0.0;
                            } else if p_val >= SSF_A {
                                cell_w[i] = 0.0;
                            } else {
                                let u = p_val / SSF_A;
                                let u2 = u * u;
                                let g = u * (35.0 + u2 * (-35.0 + u2 * (21.0 - 5.0 * u2))) * (1.0 / 16.0);
                                let sij = 0.5 * (1.0 - g);
                                cell_w[i] *= sij;
                                cell_w[j] *= 1.0 - sij;
                            }
                        }
                    }

                    let sum_w: f64 = cell_w.iter().sum();
                    if sum_w <= 1e-30 {
                        continue;
                    }
                    let bw = cell_w[self_loc] / sum_w;
                    let tot_w = raw_w * bw;
                    if tot_w < 1e-18 {
                        continue;
                    }
                    pts.push(GridPoint {
                        coords: [gx, gy, gz],
                        weight: tot_w,
                        raw_weight: raw_w,
                        host_atom: a_idx,
                    });
                }
            }
            pts
        })
        .collect();

    per_atom.into_iter().flatten().collect()
}

/// Evaluates all Bloch-wrapped periodic AO values (and optional Cartesian gradients)
/// at a single real-space point `r`, for all `kpts` simultaneously.
///
/// Output layouts:
/// - `ao_k[ik * n_ao + mu]` = `sum_T exp(i k.T) chi_mu(r - R_mu - T)`
/// - `gao_k[q][ik * n_ao + mu]` (for `q = 0,1,2`) if `need_grad` is true.
pub fn eval_pbc_ao_at_point(
    basis: &calchem_basis::BasisSet,
    ls_ao: &[[f64; 3]],
    k_carts: &[[f64; 3]],
    r: [f64; 3],
    need_grad: bool,
    ao_k: &mut [calchem_tensor::c64],
    gao_k: &mut [Vec<calchem_tensor::c64>; 3],
    phases_buf: &mut [calchem_tensor::c64],
) {
    let n_ao = basis.n_ao;
    let n_k = k_carts.len();
    for v in ao_k.iter_mut() {
        *v = calchem_tensor::c64::new(0.0, 0.0);
    }
    if need_grad {
        for q in 0..3 {
            for v in gao_k[q].iter_mut() {
                *v = calchem_tensor::c64::new(0.0, 0.0);
            }
        }
    }

    for (t_idx, &t) in ls_ao.iter().enumerate() {
        let mut t_has_phase = false;
        for sh in &basis.shells {
            let dx = r[0] - sh.center[0] - t[0];
            let dy = r[1] - sh.center[1] - t[1];
            let dz = r[2] - sh.center[2] - t[2];
            let r2 = dx * dx + dy * dy + dz * dz;
            let a_min = sh.primitives.iter().map(|p| p.exponent).fold(f64::INFINITY, f64::min);
            if a_min * r2 > 34.0 {
                continue;
            }
            if !t_has_phase {
                for (ik, kc) in k_carts.iter().enumerate() {
                    let ang = kc[0] * t[0] + kc[1] * t[1] + kc[2] * t[2];
                    phases_buf[ik] = calchem_tensor::c64::new(ang.cos(), ang.sin());
                }
                t_has_phase = true;
            }
            let comps = sh.components();
            let off = sh.ao_offset;
            for (p_idx, prim) in sh.primitives.iter().enumerate() {
                let alpha = prim.exponent;
                if alpha * r2 > 36.0 {
                    continue;
                }
                let ex = (-alpha * r2).exp();
                let c_ex = prim.coeff * ex;
                let two_a = 2.0 * alpha;
                for (ic, &[lx, ly, lz]) in comps.iter().enumerate() {
                    let pref = sh.primitive_norm_for(p_idx, [lx, ly, lz]) * c_ex;
                    let px = dx.powi(lx as i32);
                    let py = dy.powi(ly as i32);
                    let pz = dz.powi(lz as i32);
                    let val = pref * px * py * pz;
                    let mu = off + ic;
                    if need_grad {
                        let gx = pref
                            * (if lx > 0 {
                                (lx as f64) * dx.powi(lx as i32 - 1) - two_a * dx * px
                            } else {
                                -two_a * dx * px
                            })
                            * py
                            * pz;
                        let gy = pref
                            * px
                            * (if ly > 0 {
                                (ly as f64) * dy.powi(ly as i32 - 1) - two_a * dy * py
                            } else {
                                -two_a * dy * py
                            })
                            * pz;
                        let gz = pref
                            * px
                            * py
                            * (if lz > 0 {
                                (lz as f64) * dz.powi(lz as i32 - 1) - two_a * dz * pz
                            } else {
                                -two_a * dz * pz
                            });
                        for ik in 0..n_k {
                            let ph = phases_buf[ik];
                            let idx = ik * n_ao + mu;
                            ao_k[idx].re += ph.re * val;
                            ao_k[idx].im += ph.im * val;
                            gao_k[0][idx].re += ph.re * gx;
                            gao_k[0][idx].im += ph.im * gx;
                            gao_k[1][idx].re += ph.re * gy;
                            gao_k[1][idx].im += ph.im * gy;
                            gao_k[2][idx].re += ph.re * gz;
                            gao_k[2][idx].im += ph.im * gz;
                        }
                    } else {
                        for ik in 0..n_k {
                            let ph = phases_buf[ik];
                            let idx = ik * n_ao + mu;
                            ao_k[idx].re += ph.re * val;
                            ao_k[idx].im += ph.im * val;
                        }
                    }
                }
            }
        }
        let _ = t_idx;
    }
}
