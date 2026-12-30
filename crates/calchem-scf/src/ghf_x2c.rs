//! Complex two-component generalized Hartree-Fock / Kohn-Sham (`GHF` / `GKS`) solver
//! coupled to exact all-electron `2C-X2C` / `2C-X2C-1e` / `amfX2C` / `SNSO` Hamiltonians.
//!
//! Features:
//! - Full `2 n_ao x 2 n_ao` complex spinor Fock matrix in `[aa, ab; ba, bb]` block order
//! - Complex Pulay DIIS acceleration (`F P S - S P F` commutator)
//! - Exact 4c (stored / direct) and `RI-J` Coulomb (`--rij`, `--gpu` compatible)
//! - Locally collinear non-collinear `GKS` XC engine (`SVWN5`, `PBE`, `B3LYP`, `B3LYP5`, `PBE0`)
//! - Kramers degeneracy audit, spin-expectation `<Sx, Sy, Sz>`, and spin-orbit splitting extraction
//! - Explicit ECP rejection via `calchem_int::compute_x2c2c_hcore`

use calchem_basis::BasisSet;
use calchem_dft::{eval_xc_spin, GridLevel, MolecularGrid, XcFunctional};
use calchem_int::{
    compute_overlap, compute_sparse_eri, compute_x2c2c_hcore, DirectFockEngine,
    RiJEngine, SparseSymmetricEri, SPEED_OF_LIGHT_AU,
};
use calchem_model::{CalcError, Molecule, ScfDiagnostics, ScfOptions, SocScreeningMode};
use calchem_tensor::{
    c64, cmatmul, cmatmul_ab_herm, cmatmul_aherm_b, eigh_herm, herm_canonical_ortho, CMatrix2D,
    Matrix2D,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

const HARTREE_TO_EV: f64 = 27.211_386_245_988;
const EV_TO_CM1: f64 = 8_065.543_937;

/// Complete output of a converged (or diagnostic) two-component `GHF` / `GKS` SCF calculation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GhfX2cResult {
    pub converged: bool,
    pub iterations: usize,
    pub total_energy_hartree: f64,
    pub electronic_energy_hartree: f64,
    pub nuclear_repulsion_hartree: f64,
    pub n_ao: usize,
    pub n_spinor: usize,
    pub n_electrons: usize,
    pub method_label: String,
    pub soc_screen: SocScreeningMode,
    pub c_light_au: f64,
    pub w_so_antisym_error: f64,
    pub soc_2e_correction_norm: f64,
    pub used_nr_limit_solver: bool,
    /// Spinor orbital energies (Hartree), ascending.
    pub spinor_energies_hartree: Vec<f64>,
    /// Expectation values `<S_x>, <S_y>, <S_z>`.
    pub spin_expectation: [f64; 3],
    /// Maximum pairwise Kramers splitting `|e_{2k+1} - e_{2k}|` (eV) over occupied orbitals
    /// (meaningful for closed-shell even-electron systems).
    pub max_kramers_splitting_ev: Option<f64>,
    /// HOMO-area spin-orbit splitting (e.g. `e_{n_e-1} - e_{n_e-3}` for `HI`/`I2` `pi_{3/2}-pi_{1/2}`,
    /// or `e_{n_e-1} - e_{n_e-2}` when open-shell / split).
    pub homo_soc_splitting_ev: Option<f64>,
    pub homo_soc_splitting_cm1: Option<f64>,
    pub homo_hartree: Option<f64>,
    pub lumo_hartree: Option<f64>,
    pub diagnostics: ScfDiagnostics,
}

/// Complex Pulay DIIS queue operating on flattened `c64` Fock and commutator error vectors.
struct ComplexDiis {
    max_vecs: usize,
    focks: VecDeque<Vec<c64>>,
    errors: VecDeque<Vec<c64>>,
}

impl ComplexDiis {
    fn new(max_vecs: usize) -> Self {
        Self {
            max_vecs: max_vecs.max(2),
            focks: VecDeque::new(),
            errors: VecDeque::new(),
        }
    }

    fn push_and_extrapolate(&mut self, fock: &[c64], err: &[c64]) -> Option<Vec<c64>> {
        if self.focks.len() >= self.max_vecs {
            self.focks.pop_front();
            self.errors.pop_front();
        }
        self.focks.push_back(fock.to_vec());
        self.errors.push_back(err.to_vec());
        let m = self.focks.len();
        if m < 2 {
            return None;
        }
        // Build Hermitian Pulay B-matrix (m+1) x (m+1): B_{ij} = Re(<e_i | e_j>)
        let dim = m + 1;
        let mut b = vec![0.0f64; dim * dim];
        for i in 0..m {
            for j in i..m {
                let mut dot = 0.0f64;
                for (a, c) in self.errors[i].iter().zip(self.errors[j].iter()) {
                    dot += a.re * c.re + a.im * c.im;
                }
                b[i * dim + j] = dot;
                b[j * dim + i] = dot;
            }
            b[i * dim + m] = -1.0;
            b[m * dim + i] = -1.0;
        }
        let mut rhs = vec![0.0f64; dim];
        rhs[m] = -1.0;
        let coeffs = solve_real_linear(&b, &rhs, dim)?;
        if !coeffs[..m].iter().all(|v| v.is_finite()) {
            return None;
        }
        let mut out = vec![c64::new(0.0, 0.0); fock.len()];
        for (k, &ck) in coeffs[..m].iter().enumerate() {
            for (dst, &src) in out.iter_mut().zip(self.focks[k].iter()) {
                dst.re += ck * src.re;
                dst.im += ck * src.im;
            }
        }
        Some(out)
    }
}

/// Gaussian elimination with partial pivoting for small real DIIS `B c = rhs`.
fn solve_real_linear(a_in: &[f64], b_in: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut a = a_in.to_vec();
    let mut b = b_in.to_vec();
    for col in 0..n {
        let mut pivot = col;
        let mut max_v = a[col * n + col].abs();
        for row in (col + 1)..n {
            let v = a[row * n + col].abs();
            if v > max_v {
                max_v = v;
                pivot = row;
            }
        }
        if !max_v.is_finite() || max_v < 1e-18 {
            return None;
        }
        if pivot != col {
            for j in col..n {
                a.swap(col * n + j, pivot * n + j);
            }
            b.swap(col, pivot);
        }
        let diag = a[col * n + col];
        for row in (col + 1)..n {
            let factor = a[row * n + col] / diag;
            a[row * n + col] = 0.0;
            for j in (col + 1)..n {
                a[row * n + j] -= factor * a[col * n + j];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = vec![0.0f64; n];
    for i in (0..n).rev() {
        let mut s = b[i];
        for j in (i + 1)..n {
            s -= a[i * n + j] * x[j];
        }
        x[i] = s / a[i * n + i];
    }
    Some(x)
}

/// Evaluates AO values and Cartesian gradients on a single grid point `r`.
#[inline]
fn eval_basis_at_point(
    basis: &BasisSet,
    r: [f64; 3],
    phi: &mut [f64],
    dphi: &mut [[f64; 3]],
    need_grad: bool,
) {
    let n = basis.n_ao;
    phi[..n].fill(0.0);
    if need_grad {
        for g in &mut dphi[..n] {
            *g = [0.0; 3];
        }
    }
    for sh in &basis.shells {
        let dx = r[0] - sh.center[0];
        let dy = r[1] - sh.center[1];
        let dz = r[2] - sh.center[2];
        let r2 = dx * dx + dy * dy + dz * dz;
        let comps = sh.components();
        let off = sh.ao_offset;
        for (p_idx, prim) in sh.primitives.iter().enumerate() {
            let alpha = prim.exponent;
            let ex = (-alpha * r2).exp();
            if ex < 1e-18 {
                continue;
            }
            let c_ex = prim.coeff * ex;
            for (ic, &[lx, ly, lz]) in comps.iter().enumerate() {
                let norm = sh.primitive_norm_for(p_idx, [lx, ly, lz]);
                let pref = norm * c_ex;
                let px = dx.powi(lx as i32);
                let py = dy.powi(ly as i32);
                let pz = dz.powi(lz as i32);
                phi[off + ic] += pref * px * py * pz;
                if need_grad {
                    let two_a = 2.0 * alpha;
                    let gx = if lx > 0 {
                        (lx as f64) * dx.powi(lx as i32 - 1) - two_a * dx * px
                    } else {
                        -two_a * dx * px
                    };
                    let gy = if ly > 0 {
                        (ly as f64) * dy.powi(ly as i32 - 1) - two_a * dy * py
                    } else {
                        -two_a * dy * py
                    };
                    let gz = if lz > 0 {
                        (lz as f64) * dz.powi(lz as i32 - 1) - two_a * dz * pz
                    } else {
                        -two_a * dz * pz
                    };
                    dphi[off + ic][0] += pref * gx * py * pz;
                    dphi[off + ic][1] += pref * px * gy * pz;
                    dphi[off + ic][2] += pref * px * py * gz;
                }
            }
        }
    }
}

/// Evaluates locally collinear non-collinear GKS XC energy and `2n x 2n` complex Hermitian
/// potential matrix `V_xc` in spin-blocked order `[aa, ab; ba, bb]`.
fn eval_noncollinear_vxc(
    basis: &BasisSet,
    grid: &MolecularGrid,
    p_2c: &CMatrix2D,
    xc: XcFunctional,
) -> (f64, CMatrix2D) {
    let n = basis.n_ao;
    let need_grad = !matches!(xc, XcFunctional::Svwn5);
    // Split P_2c into real symmetric/antisymmetric blocks for fast evaluation
    let mut p_tot_r = vec![0.0f64; n * n];
    let mut p_mz_r = vec![0.0f64; n * n];
    let mut p_ab_r = vec![0.0f64; n * n];
    let mut p_ab_i = vec![0.0f64; n * n];
    for r in 0..n {
        for c in 0..n {
            let paa = p_2c.get(r, c);
            let pbb = p_2c.get(n + r, n + c);
            let pab = p_2c.get(r, n + c);
            let pba = p_2c.get(n + r, c);
            // Symmetrize for real-valued AO contractions
            let aa_sym = 0.5 * (paa.re + p_2c.get(c, r).re);
            let bb_sym = 0.5 * (pbb.re + p_2c.get(n + c, n + r).re);
            p_tot_r[r * n + c] = aa_sym + bb_sym;
            p_mz_r[r * n + c] = aa_sym - bb_sym;
            // m_x = Re(P_ab + P_ba) sym, m_y = Im(P_ba - P_ab) sym
            p_ab_r[r * n + c] = 0.5 * (pab.re + pba.re);
            p_ab_i[r * n + c] = 0.5 * (pba.im - pab.im);
        }
    }

    let acc = grid
        .points
        .par_iter()
        .fold(
            || {
                (
                    0.0f64,
                    vec![0.0f64; n * n],
                    vec![0.0f64; n * n],
                    vec![0.0f64; n * n],
                    vec![0.0f64; n * n],
                    vec![0.0f64; n],
                    vec![[0.0f64; 3]; n],
                    vec![0.0f64; n],
                    vec![[0.0f64; 3]; n],
                )
            },
            |mut st, gp| {
                let (ref mut e_xc, ref mut vp, ref mut vz, ref mut vx, ref mut vy, ref mut phi, ref mut dphi, ref mut tmp, ref mut gtmp) = st;
                eval_basis_at_point(basis, gp.coords, phi, dphi, need_grad);
                let w = gp.weight;

                // rho, mz, mx, my and optional gradients
                let mut rho = 0.0f64;
                let mut mz = 0.0f64;
                let mut mx = 0.0f64;
                let mut my = 0.0f64;
                let mut grho = [0.0f64; 3];
                let mut gmz = [0.0f64; 3];
                let mut gmx = [0.0f64; 3];
                let mut gmy = [0.0f64; 3];

                let mut contract = |mat: &[f64], val: &mut f64, grad: &mut [f64; 3]| {
                    let mut v_acc = 0.0f64;
                    let mut g_acc = [0.0f64; 3];
                    for i in 0..n {
                        let pi = phi[i];
                        let row = &mat[i * n..(i + 1) * n];
                        let mut s = 0.0f64;
                        for j in 0..n {
                            s += row[j] * phi[j];
                        }
                        tmp[i] = s;
                        v_acc += pi * s;
                        if need_grad {
                            g_acc[0] += dphi[i][0] * s;
                            g_acc[1] += dphi[i][1] * s;
                            g_acc[2] += dphi[i][2] * s;
                        }
                    }
                    *val = v_acc;
                    if need_grad {
                        *grad = [2.0 * g_acc[0], 2.0 * g_acc[1], 2.0 * g_acc[2]];
                    }
                };
                contract(&p_tot_r, &mut rho, &mut grho);
                if rho < 1e-18 {
                    return st;
                }
                contract(&p_mz_r, &mut mz, &mut gmz);
                contract(&p_ab_r, &mut mx, &mut gmx);
                contract(&p_ab_i, &mut my, &mut gmy);

                let m_norm = (mx * mx + my * my + mz * mz).sqrt();
                let (nx, ny, nz) = if m_norm > 1e-16 {
                    (mx / m_norm, my / m_norm, mz / m_norm)
                } else {
                    (0.0, 0.0, 1.0)
                };
                let ra = (0.5 * (rho + m_norm)).max(0.0);
                let rb = (0.5 * (rho - m_norm)).max(0.0);
                let (gra, grb) = if need_grad {
                    let gm_proj = [
                        nx * gmx[0] + ny * gmy[0] + nz * gmz[0],
                        nx * gmx[1] + ny * gmy[1] + nz * gmz[1],
                        nx * gmx[2] + ny * gmy[2] + nz * gmz[2],
                    ];
                    (
                        [
                            0.5 * (grho[0] + gm_proj[0]),
                            0.5 * (grho[1] + gm_proj[1]),
                            0.5 * (grho[2] + gm_proj[2]),
                        ],
                        [
                            0.5 * (grho[0] - gm_proj[0]),
                            0.5 * (grho[1] - gm_proj[1]),
                            0.5 * (grho[2] - gm_proj[2]),
                        ],
                    )
                } else {
                    ([0.0; 3], [0.0; 3])
                };
                let gaa = gra[0] * gra[0] + gra[1] * gra[1] + gra[2] * gra[2];
                let gab = gra[0] * grb[0] + gra[1] * grb[1] + gra[2] * grb[2];
                let gbb = grb[0] * grb[0] + grb[1] * grb[1] + grb[2] * grb[2];

                let out = eval_xc_spin(xc, ra, rb, gaa, gab, gbb);
                *e_xc += w * out.f_xc;

                let v_plus = 0.5 * w * (out.v_rho_a + out.v_rho_b);
                let v_minus = 0.5 * w * (out.v_rho_a - out.v_rho_b);
                let bx = v_minus * nx;
                let by = v_minus * ny;
                let bz = v_minus * nz;

                if !need_grad {
                    for i in 0..n {
                        let pi = phi[i];
                        if pi.abs() < 1e-16 {
                            continue;
                        }
                        for j in 0..=i {
                            let pipj = pi * phi[j];
                            let idx = i * n + j;
                            vp[idx] += v_plus * pipj;
                            vz[idx] += bz * pipj;
                            vx[idx] += bx * pipj;
                            vy[idx] += by * pipj;
                        }
                    }
                } else {
                    let g_rho_a = [
                        2.0 * out.v_gamma_aa * gra[0] + out.v_gamma_ab * grb[0],
                        2.0 * out.v_gamma_aa * gra[1] + out.v_gamma_ab * grb[1],
                        2.0 * out.v_gamma_aa * gra[2] + out.v_gamma_ab * grb[2],
                    ];
                    let g_rho_b = [
                        2.0 * out.v_gamma_bb * grb[0] + out.v_gamma_ab * gra[0],
                        2.0 * out.v_gamma_bb * grb[1] + out.v_gamma_ab * gra[1],
                        2.0 * out.v_gamma_bb * grb[2] + out.v_gamma_ab * gra[2],
                    ];
                    let gp_vec = [
                        0.5 * w * (g_rho_a[0] + g_rho_b[0]),
                        0.5 * w * (g_rho_a[1] + g_rho_b[1]),
                        0.5 * w * (g_rho_a[2] + g_rho_b[2]),
                    ];
                    let gm_vec = [
                        0.5 * w * (g_rho_a[0] - g_rho_b[0]),
                        0.5 * w * (g_rho_a[1] - g_rho_b[1]),
                        0.5 * w * (g_rho_a[2] - g_rho_b[2]),
                    ];
                    let gbx = [gm_vec[0] * nx, gm_vec[1] * nx, gm_vec[2] * nx];
                    let gby = [gm_vec[0] * ny, gm_vec[1] * ny, gm_vec[2] * ny];
                    let gbz = [gm_vec[0] * nz, gm_vec[1] * nz, gm_vec[2] * nz];
                    gtmp[..n].copy_from_slice(&dphi[..n]);
                    for i in 0..n {
                        let pi = phi[i];
                        let gi = gtmp[i];
                        let d_p_i = gi[0] * gp_vec[0] + gi[1] * gp_vec[1] + gi[2] * gp_vec[2];
                        let d_x_i = gi[0] * gbx[0] + gi[1] * gbx[1] + gi[2] * gbx[2];
                        let d_y_i = gi[0] * gby[0] + gi[1] * gby[1] + gi[2] * gby[2];
                        let d_z_i = gi[0] * gbz[0] + gi[1] * gbz[1] + gi[2] * gbz[2];
                        for j in 0..=i {
                            let pj = phi[j];
                            let gj = gtmp[j];
                            let pipj = pi * pj;
                            let idx = i * n + j;
                            vp[idx] += v_plus * pipj
                                + d_p_i * pj
                                + pi * (gj[0] * gp_vec[0] + gj[1] * gp_vec[1] + gj[2] * gp_vec[2]);
                            vx[idx] += bx * pipj
                                + d_x_i * pj
                                + pi * (gj[0] * gbx[0] + gj[1] * gbx[1] + gj[2] * gbx[2]);
                            vy[idx] += by * pipj
                                + d_y_i * pj
                                + pi * (gj[0] * gby[0] + gj[1] * gby[1] + gj[2] * gby[2]);
                            vz[idx] += bz * pipj
                                + d_z_i * pj
                                + pi * (gj[0] * gbz[0] + gj[1] * gbz[1] + gj[2] * gbz[2]);
                        }
                    }
                }
                st
            },
        )
        .reduce(
            || {
                (
                    0.0f64,
                    vec![0.0f64; n * n],
                    vec![0.0f64; n * n],
                    vec![0.0f64; n * n],
                    vec![0.0f64; n * n],
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                )
            },
            |mut a, b| {
                a.0 += b.0;
                for i in 0..n * n {
                    a.1[i] += b.1[i];
                    a.2[i] += b.2[i];
                    a.3[i] += b.3[i];
                    a.4[i] += b.4[i];
                }
                a
            },
        );

    let (e_xc, vp, vz, vx, vy, _, _, _, _) = acc;
    let mut v_2c = CMatrix2D::zeros(2 * n, 2 * n);
    for i in 0..n {
        for j in 0..=i {
            let idx = i * n + j;
            let p_val = vp[idx];
            let z_val = vz[idx];
            let x_val = vx[idx];
            let y_val = vy[idx];
            // aa = V+ + Vz, bb = V+ - Vz, ab = Vx - i Vy, ba = Vx + i Vy
            v_2c.set(i, j, c64::new(p_val + z_val, 0.0));
            v_2c.set(j, i, c64::new(p_val + z_val, 0.0));
            v_2c.set(n + i, n + j, c64::new(p_val - z_val, 0.0));
            v_2c.set(n + j, n + i, c64::new(p_val - z_val, 0.0));
            v_2c.set(i, n + j, c64::new(x_val, -y_val));
            v_2c.set(j, n + i, c64::new(x_val, -y_val));
            v_2c.set(n + i, j, c64::new(x_val, y_val));
            v_2c.set(n + j, i, c64::new(x_val, y_val));
        }
    }
    v_2c.symmetrize_herm();
    (e_xc, v_2c)
}

/// Evaluates `G_2c = J[P_tot] * I_2 - exx * K[P_2c]` using either stored ERIs, DirectFockEngine,
/// or RI-J Coulomb + Direct exchange (with GPU telemetry counters).
fn build_g_2c(
    basis: &BasisSet,
    p_2c: &CMatrix2D,
    exx: f64,
    sparse_eri: Option<&SparseSymmetricEri>,
    direct: Option<&DirectFockEngine>,
    rij: Option<&RiJEngine>,
) -> CMatrix2D {
    let n = basis.n_ao;
    let mut p_tot = Matrix2D::zeros(n, n);
    let mut paa_r = vec![0.0f64; n * n];
    let mut paa_i = vec![0.0f64; n * n];
    let mut pbb_r = vec![0.0f64; n * n];
    let mut pbb_i = vec![0.0f64; n * n];
    let mut pab_r = vec![0.0f64; n * n];
    let mut pab_i = vec![0.0f64; n * n];
    for r in 0..n {
        for c in 0..n {
            let aa = p_2c.get(r, c);
            let bb = p_2c.get(n + r, n + c);
            let ab = p_2c.get(r, n + c);
            p_tot.set(r, c, 0.5 * (aa.re + bb.re + p_2c.get(c, r).re + p_2c.get(n + c, n + r).re));
            paa_r[r * n + c] = aa.re;
            paa_i[r * n + c] = aa.im;
            pbb_r[r * n + c] = bb.re;
            pbb_i[r * n + c] = bb.im;
            pab_r[r * n + c] = ab.re;
            pab_i[r * n + c] = ab.im;
        }
    }

    // Real symmetric Coulomb J[P_tot]
    let j_mat = if let Some(r_eng) = rij {
        r_eng.build_coulomb(basis, &p_tot)
    } else if let Some(d_eng) = direct {
        Matrix2D {
            rows: n,
            cols: n,
            data: d_eng.build_rks(basis, &p_tot.data, 0.0, 1e-11),
        }
    } else if let Some(sp) = sparse_eri {
        Matrix2D {
            rows: n,
            cols: n,
            data: sp.contract_rks(&p_tot.data, 0.0),
        }
    } else {
        Matrix2D::zeros(n, n)
    };

    let mut g_2c = CMatrix2D::zeros(2 * n, 2 * n);
    for r in 0..n {
        for c in 0..n {
            let jv = c64::new(j_mat.get(r, c), 0.0);
            g_2c.set(r, c, jv);
            g_2c.set(n + r, n + c, jv);
        }
    }

    if exx.abs() > 1e-15 {
        let k_gen = |x: &[f64]| -> Vec<f64> {
            if let Some(sp) = sparse_eri {
                sp.contract_k_gen(x)
            } else if let Some(d_eng) = direct {
                d_eng.build_k_general_with_omega(basis, x, None, 1e-11)
            } else {
                vec![0.0; n * n]
            }
        };
        let k_aa_r = k_gen(&paa_r);
        let k_aa_i = k_gen(&paa_i);
        let k_bb_r = k_gen(&pbb_r);
        let k_bb_i = k_gen(&pbb_i);
        let k_ab_r = k_gen(&pab_r);
        let k_ab_i = k_gen(&pab_i);
        for r in 0..n {
            for c in 0..n {
                let idx = r * n + c;
                g_2c.add_assign_at(r, c, c64::new(-exx * k_aa_r[idx], -exx * k_aa_i[idx]));
                g_2c.add_assign_at(n + r, n + c, c64::new(-exx * k_bb_r[idx], -exx * k_bb_i[idx]));
                let kab = c64::new(-exx * k_ab_r[idx], -exx * k_ab_i[idx]);
                g_2c.set(r, n + c, kab);
                g_2c.set(n + c, r, kab.conj());
            }
        }
    }
    g_2c.symmetrize_herm();
    g_2c
}

/// Solves complex two-component `GHF` or `GKS` with exact `2C-X2C` / `amfX2C` / `SNSO`.
pub fn run_ghf_x2c(
    mol: &Molecule,
    basis: &BasisSet,
    xc: Option<XcFunctional>,
    opts: &ScfOptions,
    grid_level: GridLevel,
    soc_screen: SocScreeningMode,
    c_light: f64,
) -> Result<GhfX2cResult, CalcError> {
    let ne = mol.nelectron()?;
    if mol.atoms.is_empty() || basis.n_ao == 0 {
        return Err(CalcError::InvalidMolecule(
            "Empty molecule or basis in 2C-X2C solver".into(),
        ));
    }
    if let Some(f) = xc {
        if f.is_range_separated() || f.is_double_hybrid() || f.is_meta_gga() {
            return Err(CalcError::UnsupportedMethod(format!(
                "2C-X2C GKS currently supports LDA/GGA/global-hybrid functionals (SVWN5, BLYP, PBE, B3LYP, B3LYP5, PBE0), not '{}'",
                f.canonical_name()
            )));
        }
    }

    let n = basis.n_ao;
    let x2c_res = compute_x2c2c_hcore(basis, mol, c_light, opts.spherical, soc_screen)?;
    let h_2c = x2c_res.h_core_2c;

    // Spin-blocked overlap S_2c = S ⊗ I_2
    let s_ao = compute_overlap(basis);
    let mut s_2c = CMatrix2D::zeros(2 * n, 2 * n);
    for r in 0..n {
        for c in 0..n {
            let v = c64::new(s_ao.get(r, c), 0.0);
            s_2c.set(r, c, v);
            s_2c.set(n + r, n + c, v);
        }
    }
    let (x_2c, dropped) = if opts.spherical && basis.n_ao_spherical() < n {
        let (ns, t_data) = calchem_basis::spherical::basis_cart_to_sph(basis);
        let mut t_2c = CMatrix2D::zeros(2 * n, 2 * ns);
        for r in 0..n {
            for c in 0..ns {
                let v = c64::new(t_data[r * ns + c], 0.0);
                t_2c.set(r, c, v);
                t_2c.set(n + r, ns + c, v);
            }
        }
        let s_sph = cmatmul_aherm_b(&t_2c, &cmatmul(&s_2c, &t_2c));
        let (x_sph, d) = herm_canonical_ortho(&s_sph, opts.lindep_thresh.max(1e-10))?;
        (cmatmul(&t_2c, &x_sph), d)
    } else {
        herm_canonical_ortho(&s_2c, opts.lindep_thresh.max(1e-10))?
    };
    let n_spinor = x_2c.cols;
    if ne > n_spinor {
        return Err(CalcError::InvalidMolecule(format!(
            "Electron count ({ne}) exceeds spinor basis dimension ({n_spinor})"
        )));
    }

    let exx = xc.map_or(1.0, |f| f.exact_exchange_fraction());
    let use_direct = opts.direct.unwrap_or(n > 64 || opts.use_gpu || opts.density_fitting);
    let mut gpu_k = 0usize;
    let mut gpu_fb = 0usize;

    let rij = if opts.density_fitting {
        Some(RiJEngine::with_basis(mol, basis, opts.use_gpu, opts.jfit_basis)?)
    } else {
        None
    };
    let sparse_eri = if !use_direct && rij.is_none() {
        Some(compute_sparse_eri(basis))
    } else {
        None
    };
    let direct = if use_direct || (rij.is_some() && exx.abs() > 1e-15) {
        Some(DirectFockEngine::new_with_gpu(basis, 1e-11, opts.use_gpu))
    } else {
        None
    };
    let dft_grid = xc.map(|_| MolecularGrid::build(mol, grid_level));

    // Core Hamiltonian guess with tiny time-reversal-breaking seed only for odd-electron open shells
    let mut h_guess = h_2c.clone();
    if ne % 2 == 1 {
        let eps = 1e-4;
        for i in 0..n {
            h_guess.add_assign_at(i, i, c64::new(-eps, 0.0));
            h_guess.add_assign_at(n + i, n + i, c64::new(eps, 0.0));
        }
    }
    let mut f_orth = cmatmul_aherm_b(&x_2c, &cmatmul(&h_guess, &x_2c));
    f_orth.symmetrize_herm();
    let eig0 = eigh_herm(&f_orth)?;
    let mut c_mat = cmatmul(&x_2c, &eig0.eigenvectors);
    let mut p_2c = build_spinor_density(&c_mat, ne);
    let mut spinor_energies = eig0.eigenvalues;

    let e_nuc = mol.nuclear_repulsion_energy();
    let mut prev_e = 0.0f64;
    let mut diis = ComplexDiis::new(opts.diis_max_vecs);
    let mut energy_history = Vec::new();
    let mut rms_d_history = Vec::new();
    let mut diis_err_history = Vec::new();
    let mut converged = false;
    let mut final_e_elec = 0.0f64;
    let mut iters = 0usize;

    for iter in 1..=opts.max_iter {
        iters = iter;
        let g_2c = build_g_2c(
            basis,
            &p_2c,
            exx,
            sparse_eri.as_ref(),
            direct.as_ref(),
            rij.as_ref(),
        );
        let (e_xc, v_xc_opt) = if let (Some(f), Some(ref grid)) = (xc, &dft_grid) {
            let (ex, vx) = eval_noncollinear_vxc(basis, grid, &p_2c, f);
            (ex, Some(vx))
        } else {
            (0.0, None)
        };

        let mut f_2c = h_2c.clone();
        for i in 0..f_2c.data.len() {
            f_2c.data[i] += g_2c.data[i];
        }
        if let Some(ref vx) = v_xc_opt {
            for i in 0..f_2c.data.len() {
                f_2c.data[i] += vx.data[i];
            }
        }
        f_2c.symmetrize_herm();

        // Electronic energy: Tr(P h) + 0.5 Tr(P G) + E_xc
        let e_one: f64 = p_2c
            .data
            .iter()
            .zip(&h_2c.data)
            .map(|(p, h)| p.re * h.re + p.im * h.im)
            .sum();
        let e_two: f64 = 0.5
            * p_2c
                .data
                .iter()
                .zip(&g_2c.data)
                .map(|(p, g)| p.re * g.re + p.im * g.im)
                .sum::<f64>();
        let e_elec = e_one + e_two + e_xc;
        let e_tot = e_elec + e_nuc;
        final_e_elec = e_elec;

        // Pulay commutator X^H (F P S - S P F) X
        let fp = cmatmul(&f_2c, &p_2c);
        let fps = cmatmul(&fp, &s_2c);
        let sp = cmatmul(&s_2c, &p_2c);
        let spf = cmatmul(&sp, &f_2c);
        let mut comm = CMatrix2D::zeros(2 * n, 2 * n);
        for i in 0..comm.data.len() {
            comm.data[i] = fps.data[i] - spf.data[i];
        }
        let comm_o = cmatmul_aherm_b(&x_2c, &cmatmul(&comm, &x_2c));
        let err_norm = comm_o.frobenius_norm();

        let f_eff = if opts.use_diis {
            match diis.push_and_extrapolate(&f_2c.data, &comm_o.data) {
                Some(extrap) => {
                    let mut m = CMatrix2D {
                        rows: 2 * n,
                        cols: 2 * n,
                        data: extrap,
                    };
                    m.symmetrize_herm();
                    m
                }
                None => f_2c,
            }
        } else {
            f_2c
        };

        let mut f_o = cmatmul_aherm_b(&x_2c, &cmatmul(&f_eff, &x_2c));
        f_o.symmetrize_herm();
        let eig = eigh_herm(&f_o)?;
        spinor_energies = eig.eigenvalues;
        c_mat = cmatmul(&x_2c, &eig.eigenvectors);
        let p_new = build_spinor_density(&c_mat, ne);
        let rms_d = p_new.rms_diff(&p_2c);
        let d_e = (e_tot - prev_e).abs();

        energy_history.push(e_tot);
        rms_d_history.push(rms_d);
        diis_err_history.push(err_norm);

        let mix = if opts.damping > 0.0 && iter < 8 {
            opts.damping
        } else {
            0.0
        };
        if mix > 0.0 {
            for i in 0..p_2c.data.len() {
                p_2c.data[i] =
                    c64::new(mix, 0.0) * p_2c.data[i] + c64::new(1.0 - mix, 0.0) * p_new.data[i];
            }
        } else {
            p_2c = p_new;
        }

        if iter > 1 && d_e < opts.conv_energy && rms_d < opts.conv_density {
            converged = true;
            break;
        }
        prev_e = e_tot;
    }

    if let Some(ref d_eng) = direct {
        let (k, fb) = d_eng.gpu_telemetry();
        gpu_k += k;
        gpu_fb += fb;
    }
    if let Some(ref r_eng) = rij {
        gpu_k += r_eng.gpu_kernel_invocations.load(std::sync::atomic::Ordering::Relaxed);
        gpu_fb += r_eng.gpu_fallback_invocations.load(std::sync::atomic::Ordering::Relaxed);
    }

    // Compute <Sx, Sy, Sz> = 0.5 * Tr(P * sigma * S)
    let ps = cmatmul(&p_2c, &s_2c);
    let mut sx = 0.0f64;
    let mut sy = 0.0f64;
    let mut sz = 0.0f64;
    for i in 0..n {
        let aa = ps.get(i, i);
        let bb = ps.get(n + i, n + i);
        let ab = ps.get(i, n + i);
        let ba = ps.get(n + i, i);
        sz += 0.5 * (aa.re - bb.re);
        sx += 0.5 * (ab.re + ba.re);
        sy += 0.5 * (ba.im - ab.im);
    }

    let max_kramers_splitting_ev = if ne % 2 == 0 {
        let mut max_sp = 0.0f64;
        for k in (0..ne).step_by(2) {
            let sp = (spinor_energies[k + 1] - spinor_energies[k]).abs() * HARTREE_TO_EV;
            if sp > max_sp {
                max_sp = sp;
            }
        }
        Some(max_sp)
    } else {
        None
    };

    // Valence SOC splitting (Kramers doublet gap for closed-shell pi^4, or SOMO gap for open-shell)
    let homo_soc_splitting_ev = if ne % 2 == 0 && ne >= 4 {
        Some((spinor_energies[ne - 1] - spinor_energies[ne - 3]).abs() * HARTREE_TO_EV)
    } else if ne >= 2 {
        Some((spinor_energies[ne - 1] - spinor_energies[ne - 2]).abs() * HARTREE_TO_EV)
    } else {
        None
    };
    let homo_soc_splitting_cm1 = homo_soc_splitting_ev.map(|e| e * EV_TO_CM1);

    let method_label = match xc {
        None => format!("2C-X2C-GHF ({})", soc_screen.as_str()),
        Some(f) => format!("2C-X2C-GKS/{} ({})", f.canonical_name().to_uppercase(), soc_screen.as_str()),
    };

    Ok(GhfX2cResult {
        converged,
        iterations: iters,
        total_energy_hartree: final_e_elec + e_nuc,
        electronic_energy_hartree: final_e_elec,
        nuclear_repulsion_hartree: e_nuc,
        n_ao: n,
        n_spinor,
        n_electrons: ne,
        method_label,
        soc_screen,
        c_light_au: c_light,
        w_so_antisym_error: x2c_res.w_so_antisym_error,
        soc_2e_correction_norm: x2c_res.soc_2e_correction_norm,
        used_nr_limit_solver: x2c_res.used_nr_limit_solver,
        spinor_energies_hartree: spinor_energies.clone(),
        spin_expectation: [sx, sy, sz],
        max_kramers_splitting_ev,
        homo_soc_splitting_ev,
        homo_soc_splitting_cm1,
        homo_hartree: spinor_energies.get(ne - 1).copied(),
        lumo_hartree: spinor_energies.get(ne).copied(),
        diagnostics: ScfDiagnostics {
            iterations: iters,
            energy_history,
            rms_density_history: rms_d_history,
            diis_error_history: diis_err_history,
            gpu_kernel_invocations: gpu_k,
            gpu_fallback_invocations: gpu_fb,
            diis_disk_backed: false,
            rij_metric_truncated_modes: 0,
            jfit_basis: opts.jfit_basis,
            lindep_dropped_modes: dropped,
        },
    })
}

fn build_spinor_density(c_mat: &CMatrix2D, ne: usize) -> CMatrix2D {
    let n2 = c_mat.rows;
    let mut c_occ = CMatrix2D::zeros(n2, ne);
    for r in 0..n2 {
        for j in 0..ne {
            c_occ.set(r, j, c_mat.get(r, j));
        }
    }
    let mut p = cmatmul_ab_herm(&c_occ, &c_occ);
    p.symmetrize_herm();
    p
}

/// Default speed of light accessor re-exported for CLI convenience.
pub fn default_speed_of_light_au() -> f64 {
    SPEED_OF_LIGHT_AU
}

#[cfg(test)]
mod tests {
    use super::*;
    use calchem_model::Atom;

    #[test]
    fn test_ghf_2cx2c_nr_limit_matches_rhf() {
        let mol = Molecule::new(
            vec![
                Atom::from_angstrom("H", [0.0, 0.0, 0.0]).unwrap(),
                Atom::from_angstrom("F", [0.0, 0.0, 0.917]).unwrap(),
            ],
            0,
            1,
        );
        let basis = BasisSet::from_name("sto-3g", &mol).unwrap();
        let opts = ScfOptions {
            conv_energy: 1e-12,
            conv_density: 1e-11,
            max_iter: 80,
            ..Default::default()
        };
        let rhf_res = crate::rhf(&mol, &basis, &opts).unwrap();
        let ghf_res = run_ghf_x2c(
            &mol,
            &basis,
            None,
            &opts,
            GridLevel::Medium,
            SocScreeningMode::None,
            1.0e6,
        )
        .unwrap();
        assert!(ghf_res.converged);
        let de = (ghf_res.total_energy_hartree - rhf_res.total_energy_hartree).abs();
        assert!(de < 2e-9, "GHF NR limit (c=1e6) vs RHF dE = {de:.3e}");
        assert!(ghf_res.max_kramers_splitting_ev.unwrap() < 1e-8);

        let ghf_res_1e7 = run_ghf_x2c(
            &mol,
            &basis,
            None,
            &opts,
            GridLevel::Medium,
            SocScreeningMode::None,
            1.0e7,
        )
        .unwrap();
        assert!(ghf_res_1e7.converged);
        let de7 = (ghf_res_1e7.total_energy_hartree - rhf_res.total_energy_hartree).abs();
        assert!(de7 < 1e-10, "GHF NR limit (c=1e7) vs RHF dE = {de7:.3e}");
    }
}
