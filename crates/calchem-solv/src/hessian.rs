//! Analytical Continuum Solvation Skeleton Derivatives $V_{\text{RF}}^{[x]}[P]$
//! and Explicit Second Nuclear Derivatives $E_{\text{PCM}}^{(xy)}[P] + \Delta G_{\text{CDS}}^{(xy)}$
//! for SwiG C-PCM, COSMO, IEF-PCM, and SMD.

use std::f64::consts::PI;
use std::sync::Mutex;

use calchem_basis::BasisSet;
use calchem_int::boys::boys_batch;
use calchem_int::cosx::{eval_md_r0, hermite_1d_table, hermite_tuv_idx, n_hermite_terms};
use calchem_int::primitive::GaussianPair;
use calchem_model::{CalcError, Molecule, BOHR_TO_ANGSTROM};
use calchem_tensor::Matrix2D;
use faer::prelude::SpSolver;
use faer::Mat;
use rayon::prelude::*;

use crate::cavity::{swig_switch_and_deriv, MolecularCavity, SWIG_HALF_WIDTH_BOHR};
use crate::matrix::gaussian_coulomb_and_grad2;
use crate::scrf::{ReactionFieldSolver, SolvationOptions, HARTREE_TO_KCAL_MOL};
use crate::smd::compute_smd_cds_energy_and_gradient;
use crate::solvent::SolventModel;
use crate::tddft::{LrPcmKernel, SolvationResponseMode};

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

/// Evaluates SwiG switching function `f(r)`, `f'(r)`, and `f''(r)`.
#[inline]
fn swig_val_d1_d2(r: f64, r_j: f64, delta: f64) -> (f64, f64, f64) {
    let r_lo = r_j - delta;
    let r_hi = r_j + delta;
    if r <= r_lo {
        (0.0, 0.0, 0.0)
    } else if r >= r_hi {
        (1.0, 0.0, 0.0)
    } else {
        let inv_w = 1.0 / (2.0 * delta);
        let x = (r - r_lo) * inv_w;
        let x2 = x * x;
        let x3 = x2 * x;
        let f = x3 * (10.0 - 15.0 * x + 6.0 * x2);
        let omx = 1.0 - x;
        let df_dr = 30.0 * x2 * omx * omx * inv_w;
        let d2f_dr2 = 60.0 * x * omx * (1.0 - 2.0 * x) * inv_w * inv_w;
        (f, df_dr, d2f_dr2)
    }
}

/// Extends `gaussian_coulomb_and_grad2` to 3rd radial factor `k_ij = +(16/sqrt(pi)) z^7 F_3(z^2 r^2)`.
#[inline]
fn gaussian_coulomb_and_grad3(zeta_ij: f64, r2: f64) -> (f64, f64, f64, f64) {
    let inv_sqrt_pi = std::f64::consts::FRAC_2_SQRT_PI * 0.5;
    let z2 = zeta_ij * zeta_ij;
    let z4 = z2 * z2;
    let t = z2 * r2;
    let mut f = [0.0f64; 4];
    boys_batch(3, t, &mut f);
    let s_ij = 2.0 * inv_sqrt_pi * zeta_ij * f[0];
    let g_ij = 4.0 * inv_sqrt_pi * zeta_ij * z2 * f[1];
    let h_ij = -8.0 * inv_sqrt_pi * zeta_ij * z4 * f[2];
    let k_ij = 16.0 * inv_sqrt_pi * zeta_ij * z4 * z2 * f[3];
    (s_ij, g_ij, h_ij, k_ij)
}

#[allow(clippy::too_many_arguments)]
fn add_shifted_hermite_3d(
    ex: &[f64],
    ey: &[f64],
    ez: &[f64],
    la_tab: usize,
    lb_tab: usize,
    ia: [isize; 3],
    ib: [isize; 3],
    scale: f64,
    out: &mut [f64],
) {
    if scale == 0.0 || ia.iter().any(|&v| v < 0) || ib.iter().any(|&v| v < 0) {
        return;
    }
    let ax = ia[0] as usize;
    let ay = ia[1] as usize;
    let az = ia[2] as usize;
    let bx = ib[0] as usize;
    let by = ib[1] as usize;
    let bz = ib[2] as usize;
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

/// Output of analytical continuum solvation 1st/2nd nuclear derivative computation.
pub struct PcmHessianResult {
    /// Reaction-field Fock skeleton derivatives $V_{\text{RF}}^{[x]}[P]$ (`3N` symmetric `n_ao x n_ao` matrices).
    pub v_rf_skel: Vec<Matrix2D>,
    /// Explicit solvation 2nd nuclear derivatives $E_{\text{PCM}}^{(xy)}[P] + \Delta G_{\text{CDS}}^{(xy)}$ (`3N x 3N` symmetric).
    pub hess_solv: Matrix2D,
    /// Equilibrium linear-response PCM kernel ready for CPKS $V_{\text{RF}}^{\text{eq}}[D_{\text{sym}}]$.
    pub lr_kernel: LrPcmKernel,
}

/// Computes $V_{\text{RF}}^{[x]}[P]$, explicit 2nd derivatives $E_{\text{solv}}^{(xy)}[P]$, and builds
/// the equilibrium `LrPcmKernel` for CPKS response on the same cavity surface.
pub fn compute_pcm_skeleton_and_hessian(
    mol: &Molecule,
    basis: &BasisSet,
    density: &Matrix2D,
    opts: &SolvationOptions,
) -> Result<PcmHessianResult, CalcError> {
    opts.model.validate_native()?;
    if opts.model == SolventModel::Onsager || opts.renormalize_charge {
        return Err(CalcError::UnsupportedMethod(
            "Analytical PCM Hessian requires boundary-element SwiG solvation with renormalize_charge=false".into(),
        ));
    }

    let n_ao = basis.n_ao;
    let n_atoms = mol.atoms.len();
    let dim = 3 * n_atoms;
    if density.rows != n_ao || density.cols != n_ao || density.data.len() != n_ao * n_ao {
        return Err(CalcError::InvalidMolecule("Invalid PCM density dimensions".into()));
    }

    let rf = ReactionFieldSolver::build(mol, basis, opts)?;
    let (_, _, q_charges) = rf.reaction_field(density)?;
    let (cavity, potential_engine, boundary_matrix, f_eps_scale) = match &rf {
        ReactionFieldSolver::Boundary {
            cavity,
            potential_engine,
            boundary_matrix,
            f_eps_scale,
            ..
        } => (cavity.clone(), potential_engine.clone(), boundary_matrix.clone(), *f_eps_scale),
        ReactionFieldSolver::Onsager { .. } => {
            return Err(CalcError::UnsupportedMethod(
                "Analytical PCM Hessian does not support Onsager dipole model".into(),
            ));
        }
    };

    let (lr_kernel, _) = rf.into_lr_pcm_kernel(opts, SolvationResponseMode::Equilibrium)?;

    if (opts.solvent.epsilon - 1.0).abs() < 1e-12 || n_atoms <= 1 {
        return Ok(PcmHessianResult {
            v_rf_skel: (0..dim).map(|_| Matrix2D::zeros(n_ao, n_ao)).collect(),
            hess_solv: Matrix2D::zeros(dim, dim),
            lr_kernel,
        });
    }

    let n_tess = cavity.n_tesserae();
    let tesserae = &cavity.tesserae;
    let v_solute = potential_engine.compute_solute_potential(density);

    // 1. Nuclear-tessera 1st & 2nd derivatives (all atoms):
    // V_k^{nuc} = sum_B Z_eff(B) / |s_k - R_B|, contributing +q^T V^{nuc}
    let mut dv_sol = vec![vec![0.0f64; n_tess]; dim];
    let mut hess_solv = Matrix2D::zeros(dim, dim);
    let nuclei: Vec<([f64; 3], f64)> = mol
        .atoms
        .iter()
        .enumerate()
        .map(|(i, a)| (a.position_bohr, basis.effective_nuclear_charge(mol, i)))
        .collect();

    for (k, t) in tesserae.iter().enumerate() {
        let ak = t.atom_index;
        let s = t.position_bohr;
        let qk = q_charges[k];
        for (b, &(r_b, z_b)) in nuclei.iter().enumerate() {
            if b == ak || z_b == 0.0 {
                continue;
            }
            let d = [s[0] - r_b[0], s[1] - r_b[1], s[2] - r_b[2]];
            let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            if r2 < 1e-20 {
                continue;
            }
            let r = r2.sqrt();
            let r3 = r2 * r;
            let r5 = r3 * r2;
            let z_r3 = z_b / r3;
            let z_r5 = z_b / r5;

            for q in 0..3 {
                // d(1/|s-R_b|)/dR_b = +d_q / r^3 ; d/dR_ak = -d_q / r^3
                let dv_b = z_r3 * d[q];
                dv_sol[b * 3 + q][k] += dv_b;
                dv_sol[ak * 3 + q][k] -= dv_b;

                for p in q..3 {
                    let delta = if q == p { 1.0 } else { 0.0 };
                    let h_bb = qk * z_r5 * (3.0 * d[q] * d[p] - r2 * delta);
                    let bq = b * 3 + q;
                    let bp = b * 3 + p;
                    let aq = ak * 3 + q;
                    let ap = ak * 3 + p;
                    hess_solv.add_assign_at(bq, bp, h_bb);
                    hess_solv.add_assign_at(aq, ap, h_bb);
                    hess_solv.add_assign_at(bq, ap, -h_bb);
                    hess_solv.add_assign_at(aq, bp, -h_bb);
                    if q != p {
                        hess_solv.add_assign_at(bp, bq, h_bb);
                        hess_solv.add_assign_at(ap, aq, h_bb);
                        hess_solv.add_assign_at(bp, aq, -h_bb);
                        hess_solv.add_assign_at(ap, bq, -h_bb);
                    }
                }
            }
        }
    }

    // 2. Electronic-tessera 1st & 2nd derivatives via fast McMurchie-Davidson Hermite tables:
    // V_k^{el} = sum_{mu,nu} P_{mu,nu} <mu | 1/|r - s_k| | nu>, entering V_k = V_k^{nuc} - V_k^{el}
    // and (V_RF)_{mu,nu} = -sum_k q_k <mu | 1/|r - s_k| | nu>.
    let p_data = &density.data;
    let shells = &basis.shells;
    let shell_pairs: Vec<(usize, usize)> = (0..shells.len())
        .flat_map(|i| (i..shells.len()).map(move |j| (i, j)))
        .collect();

    let vrf_el_locks: Vec<Mutex<Matrix2D>> = (0..dim)
        .map(|_| Mutex::new(Matrix2D::zeros(n_ao, n_ao)))
        .collect();

    let (dv_el, h_el) = shell_pairs
        .into_par_iter()
        .fold(
            || (vec![vec![0.0f64; n_tess]; dim], vec![0.0f64; dim * dim]),
            |(mut local_dvel, mut local_hel), (ia_sh, ib_sh)| {
                let sh_a = &shells[ia_sh];
                let sh_b = &shells[ib_sh];
                let atom_a = sh_a.atom_index;
                let atom_b = sh_b.atom_index;
                let comps_a = sh_a.components();
                let comps_b = sh_b.components();
                let na = comps_a.len();
                let nb = comps_b.len();
                let nab = na * nb;
                let li = sh_a.shell_type.angular_momentum() as usize;
                let lj = sh_b.shell_type.angular_momentum() as usize;
                let l_d1 = li + lj + 1;
                let l_d2 = li + lj + 2;
                let n_herm_0 = n_hermite_terms(li + lj);
                let n_herm_d1 = n_hermite_terms(l_d1);
                let n_herm_d2 = n_hermite_terms(l_d2);
                let sym = if ia_sh == ib_sh { 1.0 } else { 2.0 };
                let same_sh = ia_sh == ib_sh;

                let mut p_blk = vec![0.0f64; nab];
                for ia in 0..na {
                    let mu = sh_a.ao_offset + ia;
                    for ib in 0..nb {
                        let nu = sh_b.ao_offset + ib;
                        p_blk[ia * nb + ib] = sym * p_data[mu * n_ao + nu];
                    }
                }

                // Contract density against d1/d2 Hermite tables directly per primitive pair for speed,
                // AND store Hermite contraction for q-weighted V_RF^{[x]} AO scatter!
                struct PrimPcmData {
                    gamma: f64,
                    p_center: [f64; 3],
                    prefac: f64,
                    h0: Vec<f64>,
                    da: [Vec<f64>; 3],
                    db: [Vec<f64>; 3],
                    // Density-contracted Hermite coefficients for fast V^{el} derivatives:
                    p_da: [Vec<f64>; 3],
                    p_db: [Vec<f64>; 3],
                    p_daa: [Vec<f64>; 6],
                    p_dab: [Vec<f64>; 9],
                    p_dbb: [Vec<f64>; 6],
                }

                let mut prims = Vec::new();
                for (pa_idx, pa) in sh_a.primitives.iter().enumerate() {
                    for (pb_idx, pb) in sh_b.primitives.iter().enumerate() {
                        let g_pair =
                            GaussianPair::new(pa.exponent, sh_a.center, pb.exponent, sh_b.center);
                        if g_pair.kab < 1e-14 {
                            continue;
                        }
                        let alpha = pa.exponent;
                        let beta = pb.exponent;
                        let la_tab = li + 2;
                        let lb_tab = lj + 2;
                        let ex = hermite_1d_table(la_tab, lb_tab, g_pair.pa[0], g_pair.pb[0], g_pair.gamma);
                        let ey = hermite_1d_table(la_tab, lb_tab, g_pair.pa[1], g_pair.pb[1], g_pair.gamma);
                        let ez = hermite_1d_table(la_tab, lb_tab, g_pair.pa[2], g_pair.pb[2], g_pair.gamma);

                        let mut h0 = vec![0.0f64; nab * n_herm_0];
                        let mut da: [Vec<f64>; 3] =
                            std::array::from_fn(|_| vec![0.0f64; nab * n_herm_d1]);
                        let mut db: [Vec<f64>; 3] =
                            std::array::from_fn(|_| vec![0.0f64; nab * n_herm_d1]);
                        let mut p_da: [Vec<f64>; 3] =
                            std::array::from_fn(|_| vec![0.0f64; n_herm_d1]);
                        let mut p_db: [Vec<f64>; 3] =
                            std::array::from_fn(|_| vec![0.0f64; n_herm_d1]);
                        let mut p_daa: [Vec<f64>; 6] =
                            std::array::from_fn(|_| vec![0.0f64; n_herm_d2]);
                        let mut p_dab: [Vec<f64>; 9] =
                            std::array::from_fn(|_| vec![0.0f64; n_herm_d2]);
                        let mut p_dbb: [Vec<f64>; 6] =
                            std::array::from_fn(|_| vec![0.0f64; n_herm_d2]);

                        for (ia, &ca) in comps_a.iter().enumerate() {
                            let wi = pa.coeff * sh_a.primitive_norm_for(pa_idx, ca);
                            let ca_s = ca.map(|v| v as isize);
                            for (ib, &cb) in comps_b.iter().enumerate() {
                                let w = wi * pb.coeff * sh_b.primitive_norm_for(pb_idx, cb);
                                let cb_s = cb.map(|v| v as isize);
                                let ab = ia * nb + ib;
                                let pw = w * p_blk[ab];

                                add_shifted_hermite_3d(
                                    &ex,
                                    &ey,
                                    &ez,
                                    la_tab,
                                    lb_tab,
                                    ca_s,
                                    cb_s,
                                    w,
                                    &mut h0[ab * n_herm_0..(ab + 1) * n_herm_0],
                                );

                                for q in 0..3 {
                                    for (c, l) in deriv1_ladder(ca[q] as usize, alpha) {
                                        let mut cm = ca_s;
                                        cm[q] = l;
                                        add_shifted_hermite_3d(
                                            &ex,
                                            &ey,
                                            &ez,
                                            la_tab,
                                            lb_tab,
                                            cm,
                                            cb_s,
                                            w * c,
                                            &mut da[q][ab * n_herm_d1..(ab + 1) * n_herm_d1],
                                        );
                                        if pw.abs() > 1e-18 {
                                            add_shifted_hermite_3d(
                                                &ex,
                                                &ey,
                                                &ez,
                                                la_tab,
                                                lb_tab,
                                                cm,
                                                cb_s,
                                                pw * c,
                                                &mut p_da[q],
                                            );
                                        }
                                    }
                                    for (c, l) in deriv1_ladder(cb[q] as usize, beta) {
                                        let mut cm = cb_s;
                                        cm[q] = l;
                                        add_shifted_hermite_3d(
                                            &ex,
                                            &ey,
                                            &ez,
                                            la_tab,
                                            lb_tab,
                                            ca_s,
                                            cm,
                                            w * c,
                                            &mut db[q][ab * n_herm_d1..(ab + 1) * n_herm_d1],
                                        );
                                        if pw.abs() > 1e-18 {
                                            add_shifted_hermite_3d(
                                                &ex,
                                                &ey,
                                                &ez,
                                                la_tab,
                                                lb_tab,
                                                ca_s,
                                                cm,
                                                pw * c,
                                                &mut p_db[q],
                                            );
                                        }
                                    }
                                }

                                if pw.abs() > 1e-18 {
                                    for q in 0..3 {
                                        for p in q..3 {
                                            let s_idx = sym3x3_idx(q, p);
                                            if q == p {
                                                for (c, l) in
                                                    deriv2_same_ladder(ca[q] as usize, alpha)
                                                {
                                                    let mut cm = ca_s;
                                                    cm[q] = l;
                                                    add_shifted_hermite_3d(
                                                        &ex,
                                                        &ey,
                                                        &ez,
                                                        la_tab,
                                                        lb_tab,
                                                        cm,
                                                        cb_s,
                                                        pw * c,
                                                        &mut p_daa[s_idx],
                                                    );
                                                }
                                                for (c, l) in
                                                    deriv2_same_ladder(cb[q] as usize, beta)
                                                {
                                                    let mut cm = cb_s;
                                                    cm[q] = l;
                                                    add_shifted_hermite_3d(
                                                        &ex,
                                                        &ey,
                                                        &ez,
                                                        la_tab,
                                                        lb_tab,
                                                        ca_s,
                                                        cm,
                                                        pw * c,
                                                        &mut p_dbb[s_idx],
                                                    );
                                                }
                                            } else {
                                                for (c1, l1) in
                                                    deriv1_ladder(ca[q] as usize, alpha)
                                                {
                                                    for (c2, l2) in
                                                        deriv1_ladder(ca[p] as usize, alpha)
                                                    {
                                                        let mut cm = ca_s;
                                                        cm[q] = l1;
                                                        cm[p] = l2;
                                                        add_shifted_hermite_3d(
                                                            &ex,
                                                            &ey,
                                                            &ez,
                                                            la_tab,
                                                            lb_tab,
                                                            cm,
                                                            cb_s,
                                                            pw * c1 * c2,
                                                            &mut p_daa[s_idx],
                                                        );
                                                    }
                                                }
                                                for (c1, l1) in
                                                    deriv1_ladder(cb[q] as usize, beta)
                                                {
                                                    for (c2, l2) in
                                                        deriv1_ladder(cb[p] as usize, beta)
                                                    {
                                                        let mut cm = cb_s;
                                                        cm[q] = l1;
                                                        cm[p] = l2;
                                                        add_shifted_hermite_3d(
                                                            &ex,
                                                            &ey,
                                                            &ez,
                                                            la_tab,
                                                            lb_tab,
                                                            ca_s,
                                                            cm,
                                                            pw * c1 * c2,
                                                            &mut p_dbb[s_idx],
                                                        );
                                                    }
                                                }
                                            }
                                        }
                                        for p in 0..3 {
                                            for (c1, l1) in deriv1_ladder(ca[q] as usize, alpha) {
                                                for (c2, l2) in deriv1_ladder(cb[p] as usize, beta)
                                                {
                                                    let mut cm_a = ca_s;
                                                    cm_a[q] = l1;
                                                    let mut cm_b = cb_s;
                                                    cm_b[p] = l2;
                                                    add_shifted_hermite_3d(
                                                        &ex,
                                                        &ey,
                                                        &ez,
                                                        la_tab,
                                                        lb_tab,
                                                        cm_a,
                                                        cm_b,
                                                        pw * c1 * c2,
                                                        &mut p_dab[q * 3 + p],
                                                    );
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        prims.push(PrimPcmData {
                            gamma: g_pair.gamma,
                            p_center: g_pair.p,
                            prefac: (2.0 * PI / g_pair.gamma) * g_pair.kab,
                            h0,
                            da,
                            db,
                            p_da,
                            p_db,
                            p_daa,
                            p_dab,
                            p_dbb,
                        });
                    }
                }

                let mut local_vrf = vec![0.0f64; dim * nab];
                let mut touched = vec![false; dim];
                for q in 0..3 {
                    touched[atom_a * 3 + q] = true;
                    touched[atom_b * 3 + q] = true;
                }
                for ak in 0..n_atoms {
                    if tesserae.iter().any(|t| t.atom_index == ak) {
                        for q in 0..3 {
                            touched[ak * 3 + q] = true;
                        }
                    }
                }

                let mut r_buf = vec![0.0f64; n_herm_d2];
                for pr in &prims {
                    // Track q-weighted R_tuv accumulated per host atom ak (for (V_RF^{[x]})_{ab} = -sum_k q_k I_{k,ab}^{(x)})!
                    let mut r_q_a = vec![0.0f64; n_herm_d1]; // all tesserae: sum_k q_k R_tuv(s_k)
                    let mut q_grad_k = vec![0.0f64; n_atoms * 3 * n_herm_0]; // sum_{k on ak} q_k d/ds_{k,q} R_tuv(s_k)

                    for (k, t) in tesserae.iter().enumerate() {
                        let ak = t.atom_index;
                        let s_k = t.position_bohr;
                        let qk = q_charges[k];
                        let pc = [
                            pr.p_center[0] - s_k[0],
                            pr.p_center[1] - s_k[1],
                            pr.p_center[2] - s_k[2],
                        ];
                        eval_md_r0(l_d2, pr.gamma, pr.prefac, pc, None, &mut r_buf);

                        // 1a. d(V_k^{el}) / dR
                        if !(atom_a == atom_b && atom_a == ak) {
                            for q in 0..3 {
                                let mut va = 0.0;
                                let mut vb = 0.0;
                                for h in 0..n_herm_d1 {
                                    let rh = r_buf[h];
                                    va += pr.p_da[q][h] * rh;
                                    vb += pr.p_db[q][h] * rh;
                                }
                                let vk = -(va + vb);
                                local_dvel[atom_a * 3 + q][k] += va;
                                local_dvel[atom_b * 3 + q][k] += vb;
                                local_dvel[ak * 3 + q][k] += vk;
                            }
                        }

                        // 1b. Accumulate r_q_a & q_grad_k for AO reaction-field skeleton V_RF^{[x]}
                        if qk.abs() >= 1e-18 {
                            for h in 0..n_herm_d1 {
                                r_q_a[h] += qk * r_buf[h];
                            }
                            for h in 0..n_herm_0 {
                                let [tu, tv, tw] = hermite_tuv_inv(h);
                                let gx = -qk * r_buf[hermite_tuv_idx(tu + 1, tv, tw)];
                                let gy = -qk * r_buf[hermite_tuv_idx(tu, tv + 1, tw)];
                                let gz = -qk * r_buf[hermite_tuv_idx(tu, tv, tw + 1)];
                                let base = ak * 3 * n_herm_0;
                                q_grad_k[base + h] += gx;
                                q_grad_k[base + n_herm_0 + h] += gy;
                                q_grad_k[base + 2 * n_herm_0 + h] += gz;
                            }

                            // 1c. E_el^{(xy)} = -q_k * d2/dxdy (P . I_k) (exact 3-center translational invariance)
                            if !(atom_a == atom_b && atom_a == ak) {
                                let mut d_aa = [[0.0f64; 3]; 3];
                                let mut d_ab = [[0.0f64; 3]; 3];
                                let mut d_bb = [[0.0f64; 3]; 3];
                                for q in 0..3 {
                                    for p in 0..3 {
                                        if p >= q {
                                            let s_idx = sym3x3_idx(q, p);
                                            let mut vaa = 0.0;
                                            let mut vbb = 0.0;
                                            for h in 0..n_herm_d2 {
                                                let rh = r_buf[h];
                                                vaa += pr.p_daa[s_idx][h] * rh;
                                                vbb += pr.p_dbb[s_idx][h] * rh;
                                            }
                                            d_aa[q][p] = vaa;
                                            d_aa[p][q] = vaa;
                                            d_bb[q][p] = vbb;
                                            d_bb[p][q] = vbb;
                                        }
                                        let mut vab = 0.0;
                                        for h in 0..n_herm_d2 {
                                            vab += pr.p_dab[q * 3 + p][h] * r_buf[h];
                                        }
                                        d_ab[q][p] = vab;
                                    }
                                }
                                let wq = -qk;
                                for q in 0..3 {
                                    for p in 0..3 {
                                        let v_aa = wq * d_aa[q][p];
                                        let v_ab = wq * d_ab[q][p];
                                        let v_ba = wq * d_ab[p][q];
                                        let v_bb = wq * d_bb[q][p];
                                        let v_ak = -(v_aa + v_ab);
                                        let v_bk = -(v_ba + v_bb);
                                        let v_kk = v_aa + v_ab + v_ba + v_bb;

                                        let aq = atom_a * 3 + q;
                                        let ap = atom_a * 3 + p;
                                        let bq = atom_b * 3 + q;
                                        let bp = atom_b * 3 + p;
                                        let kq = ak * 3 + q;
                                        let kp = ak * 3 + p;

                                        local_hel[aq * dim + ap] += v_aa;
                                        local_hel[bq * dim + bp] += v_bb;
                                        local_hel[kq * dim + kp] += v_kk;

                                        local_hel[aq * dim + bp] += v_ab;
                                        local_hel[bp * dim + aq] += v_ab;

                                        local_hel[aq * dim + kp] += v_ak;
                                        local_hel[kp * dim + aq] += v_ak;

                                        local_hel[bq * dim + kp] += v_bk;
                                        local_hel[kp * dim + bq] += v_bk;
                                    }
                                }
                            }
                        }
                    }

                    // Contract r_q_a and q_grad_k into local_vrf (-sum_k q_k I_{k}^{(x)})
                    for ab in 0..nab {
                        for q in 0..3 {
                            let mut va = 0.0;
                            let mut vb = 0.0;
                            let ra = &pr.da[q][ab * n_herm_d1..(ab + 1) * n_herm_d1];
                            let rb = &pr.db[q][ab * n_herm_d1..(ab + 1) * n_herm_d1];
                            for h in 0..n_herm_d1 {
                                let rh = r_q_a[h];
                                va += ra[h] * rh;
                                vb += rb[h] * rh;
                            }
                            local_vrf[(atom_a * 3 + q) * nab + ab] -= va;
                            local_vrf[(atom_b * 3 + q) * nab + ab] -= vb;
                        }
                        let h0_row = &pr.h0[ab * n_herm_0..(ab + 1) * n_herm_0];
                        for ak in 0..n_atoms {
                            for q in 0..3 {
                                let qg = &q_grad_k[(ak * 3 + q) * n_herm_0..(ak * 3 + q + 1) * n_herm_0];
                                let mut vk = 0.0;
                                for h in 0..n_herm_0 {
                                    vk += h0_row[h] * qg[h];
                                }
                                local_vrf[(ak * 3 + q) * nab + ab] -= vk;
                            }
                        }
                    }
                }

                // Scatter local_vrf into vrf_el_locks
                for coord in 0..dim {
                    if !touched[coord] {
                        continue;
                    }
                    let blk = &local_vrf[coord * nab..(coord + 1) * nab];
                    let mut lk = vrf_el_locks[coord].lock().expect("vrf lock");
                    for ia in 0..na {
                        let mu = sh_a.ao_offset + ia;
                        for ib in 0..nb {
                            let nu = sh_b.ao_offset + ib;
                            let val = blk[ia * nb + ib];
                            lk.data[mu * n_ao + nu] += val;
                            if !same_sh {
                                lk.data[nu * n_ao + mu] += val;
                            }
                        }
                    }
                }

                (local_dvel, local_hel)
            },
        )
        .reduce(
            || (vec![vec![0.0f64; n_tess]; dim], vec![0.0f64; dim * dim]),
            |(mut av, mut ah), (bv, bh)| {
                for x in 0..dim {
                    for k in 0..n_tess {
                        av[x][k] += bv[x][k];
                    }
                }
                for i in 0..(dim * dim) {
                    ah[i] += bh[i];
                }
                (av, ah)
            },
        );

    // Combine total V^{(x)} = V_nuc^{(x)} - V_el^{(x)} and add h_el into hess_solv
    for x in 0..dim {
        for k in 0..n_tess {
            dv_sol[x][k] -= dv_el[x][k];
        }
    }
    for i in 0..(dim * dim) {
        hess_solv.data[i] += h_el[i];
    }

    // 3. Boundary operator 1st and 2nd derivatives at fixed V:
    // Computes q_bnd^{(x)} = -(Q_eff^{(x)} V) and adds exact 2nd-order boundary term + cross terms
    let q_bnd_derivs = compute_boundary_derivs_and_hessian(
        mol,
        &cavity,
        &boundary_matrix,
        opts.model,
        opts.solvent.epsilon,
        f_eps_scale,
        &v_solute,
        &q_charges,
        &dv_sol,
        &mut hess_solv,
    )?;

    // 4. Total tessera charge derivatives q^{(x)} = q_bnd^{(x)} - Q_eff V^{(x)}
    // Assemble V_RF^{[x]} = -sum_k q_k^{(x)} I_k - sum_k q_k I_k^{(x)}
    let q_pot_derivs: Vec<Vec<f64>> = dv_sol
        .par_iter()
        .map(|dv| {
            boundary_matrix
                .solve_surface_charges_with_gauss(dv, f_eps_scale, f_eps_scale, None)
                .expect("PCM boundary dimension mismatch")
        })
        .collect();

    let q_total_derivs: Vec<Vec<f64>> = q_bnd_derivs
        .into_iter()
        .zip(q_pot_derivs.into_iter())
        .map(|(mut qb, qp)| {
            for (d, s) in qb.iter_mut().zip(qp.iter()) {
                *d += s;
            }
            qb
        })
        .collect();

    let vrf_charge_mats = potential_engine.build_reaction_field_batch(&q_total_derivs);
    let mut v_rf_skel: Vec<Matrix2D> = vrf_el_locks
        .into_iter()
        .zip(vrf_charge_mats.into_iter())
        .map(|(lk, vc)| {
            let mut m = lk.into_inner().expect("vrf inner");
            for (d, s) in m.data.iter_mut().zip(vc.data.iter()) {
                *d += *s;
            }
            for i in 0..n_ao {
                for j in (i + 1)..n_ao {
                    let v = 0.5 * (m.data[i * n_ao + j] + m.data[j * n_ao + i]);
                    m.data[i * n_ao + j] = v;
                    m.data[j * n_ao + i] = v;
                }
            }
            m
        })
        .collect();
    let _ = &mut v_rf_skel;

    // 5. Non-electrostatic CDS 2nd derivatives
    if opts.model == SolventModel::Smd {
        let h_cds = 1e-5;
        let inv_2h = 0.5 / h_cds;
        let mut m_s = mol.clone();
        for a in 0..n_atoms {
            for q in 0..3 {
                let col = a * 3 + q;
                let orig = m_s.atoms[a].position_bohr[q];
                m_s.atoms[a].position_bohr[q] = orig + h_cds;
                let (_, _, gp) = compute_smd_cds_energy_and_gradient(&m_s, &opts.solvent);
                m_s.atoms[a].position_bohr[q] = orig - h_cds;
                let (_, _, gm) = compute_smd_cds_energy_and_gradient(&m_s, &opts.solvent);
                m_s.atoms[a].position_bohr[q] = orig;
                for b in 0..n_atoms {
                    for p in 0..3 {
                        hess_solv.add_assign_at(b * 3 + p, col, (gp[b][p] - gm[b][p]) * inv_2h);
                    }
                }
            }
        }
    } else if opts.include_cds {
        // E_cds = factor * sum_k a_k^(0) F_k
        let factor = (opts.solvent.surface_tension_kcal_mol_angstrom2() / HARTREE_TO_KCAL_MOL)
            * (BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM);
        for k in 0..n_tess {
            let sw = compute_tessera_swig_derivs(mol, &cavity, k);
            let a0_fac = factor * tesserae[k].unswitched_area_bohr2.max(tesserae[k].area_bohr2);
            // F_k^(xy) = F_k * ((ln F_k)^(xy) + (ln F_k)^(x) (ln F_k)^(y))
            for &ax in &sw.active_atoms {
                let cx = sw.atom_to_compact[ax];
                for q in 0..3 {
                    let x = ax * 3 + q;
                    let lx = sw.d1_log[cx][q];
                    for &ay in &sw.active_atoms {
                        let cy = sw.atom_to_compact[ay];
                        for p in 0..3 {
                            let y = ay * 3 + p;
                            let ly = sw.d1_log[cy][p];
                            let lxy = sw.d2_log[(cx * 3 + q) * (3 * sw.active_atoms.len()) + (cy * 3 + p)];
                            let f2 = sw.f_val * (lxy + lx * ly);
                            hess_solv.add_assign_at(x, y, a0_fac * f2);
                        }
                    }
                }
            }
        }
    }

    for i in 0..dim {
        for j in (i + 1)..dim {
            let v = 0.5 * (hess_solv.get(i, j) + hess_solv.get(j, i));
            hess_solv.set(i, j, v);
            hess_solv.set(j, i, v);
        }
    }

    Ok(PcmHessianResult {
        v_rf_skel,
        hess_solv,
        lr_kernel,
    })
}

struct TesseraSwigDerivs {
    f_val: f64,
    active_atoms: Vec<usize>,
    atom_to_compact: Vec<usize>,
    /// `(ln F_k)^{(x)}` for compact atoms.
    d1_log: Vec<[f64; 3]>,
    /// `(ln F_k)^{(xy)}` row-major `(3*k) x (3*k)`.
    d2_log: Vec<f64>,
}

fn compute_tessera_swig_derivs(mol: &Molecule, cavity: &MolecularCavity, tess_idx: usize) -> TesseraSwigDerivs {
    let n_atoms = mol.atoms.len();
    let t = &cavity.tesserae[tess_idx];
    let i = t.atom_index;
    let s = t.position_bohr;
    let mut atom_flag = vec![false; n_atoms];
    let mut pairs = Vec::new();
    let mut f_val = 1.0f64;

    for (j, atom_j) in mol.atoms.iter().enumerate() {
        if i == j {
            continue;
        }
        let c_j = atom_j.position_bohr;
        let r_j = cavity.radii_bohr[j];
        let dx = s[0] - c_j[0];
        let dy = s[1] - c_j[1];
        let dz = s[2] - c_j[2];
        let dist = (dx * dx + dy * dy + dz * dz).sqrt();
        let (f_ij, df, d2f) = swig_val_d1_d2(dist, r_j, SWIG_HALF_WIDTH_BOHR);
        f_val *= f_ij;
        if (df.abs() > 1e-18 || d2f.abs() > 1e-18) && f_ij > 1e-15 && dist > 1e-12 {
            atom_flag[i] = true;
            atom_flag[j] = true;
            pairs.push((j, [dx, dy, dz], dist, f_ij, df, d2f));
        }
    }

    let mut active_atoms = Vec::new();
    let mut atom_to_compact = vec![usize::MAX; n_atoms];
    for a in 0..n_atoms {
        if atom_flag[a] {
            atom_to_compact[a] = active_atoms.len();
            active_atoms.push(a);
        }
    }
    let k_act = active_atoms.len();
    let dim_act = 3 * k_act;
    let mut d1_log = vec![[0.0f64; 3]; k_act];
    let mut d2_log = vec![0.0f64; dim_act * dim_act];

    for (j, d, r, f_ij, df, d2f) in pairs {
        let ci = atom_to_compact[i];
        let cj = atom_to_compact[j];
        let a = df / (f_ij * r);
        let b_fac = (d2f / f_ij - (df / f_ij).powi(2) - a) / (r * r);
        for q in 0..3 {
            let gq = a * d[q];
            d1_log[ci][q] += gq;
            d1_log[cj][q] -= gq;
            for p in 0..3 {
                let delta = if q == p { 1.0 } else { 0.0 };
                let hqp = b_fac * d[q] * d[p] + a * delta;
                let iq = ci * 3 + q;
                let ip = ci * 3 + p;
                let jq = cj * 3 + q;
                let jp = cj * 3 + p;
                d2_log[iq * dim_act + ip] += hqp;
                d2_log[jq * dim_act + jp] += hqp;
                d2_log[iq * dim_act + jp] -= hqp;
                d2_log[jq * dim_act + ip] -= hqp;
            }
        }
    }

    let _ = swig_switch_and_deriv;
    TesseraSwigDerivs {
        f_val,
        active_atoms,
        atom_to_compact,
        d1_log,
        d2_log,
    }
}

/// Evaluates `q_bnd^{(x)} = -(Q_eff^{(x)} V)` and accumulates both the boundary 2nd derivative
/// `0.5 * V^T (-Q_eff^{(xy)} V)` AND the potential-boundary cross term `(dv^T q_bnd + q_bnd^T dv) - dv^T Q_eff dv`
/// onto `hess_solv`.
#[allow(clippy::too_many_arguments)]
fn compute_boundary_derivs_and_hessian(
    mol: &Molecule,
    cavity: &MolecularCavity,
    boundary_matrix: &crate::matrix::BoundaryMatrix,
    model: SolventModel,
    epsilon: f64,
    f_eps_scale: f64,
    v_solute: &[f64],
    q_charges: &[f64],
    dv_sol: &[Vec<f64>],
    hess_solv: &mut Matrix2D,
) -> Result<Vec<Vec<f64>>, CalcError> {
    let n_atoms = mol.atoms.len();
    let dim = 3 * n_atoms;
    let n = cavity.n_tesserae();
    let tesserae = &cavity.tesserae;
    let klamt_prefactor = 1.07 * (4.0 * PI).sqrt();
    let sqrt_pi_over_2 = (0.5 * PI).sqrt();

    let mut zetas = vec![0.0f64; n];
    let mut s_diag = vec![0.0f64; n];
    let mut areas = vec![0.0f64; n];
    let mut a0_vec = vec![0.0f64; n];
    let mut f_vec = vec![0.0f64; n];
    for i in 0..n {
        let a0 = if tesserae[i].unswitched_area_bohr2 > 0.0 {
            tesserae[i].unswitched_area_bohr2
        } else {
            tesserae[i].area_bohr2.max(1e-12)
        };
        let f = if tesserae[i].switching_factor > 0.0 {
            tesserae[i].switching_factor
        } else {
            1.0
        };
        let s0_diag = klamt_prefactor / a0.sqrt();
        a0_vec[i] = a0;
        f_vec[i] = f;
        areas[i] = a0 * f;
        s_diag[i] = s0_diag / f;
        zetas[i] = sqrt_pi_over_2 * s0_diag;
    }

    let swig_derivs: Vec<TesseraSwigDerivs> = (0..n)
        .into_par_iter()
        .map(|k| compute_tessera_swig_derivs(mol, cavity, k))
        .collect();

    // First add -dv_sol[x]^T Q_eff dv_sol[y] term common to ALL boundary models:
    let q_pot: Vec<Vec<f64>> = dv_sol
        .par_iter()
        .map(|dv| {
            boundary_matrix
                .solve_surface_charges_with_gauss(dv, f_eps_scale, f_eps_scale, None)
                .expect("PCM dim mismatch")
        })
        .collect();
    for x in 0..dim {
        for y in x..dim {
            let dot: f64 = dv_sol[x].iter().zip(q_pot[y].iter()).map(|(a, b)| a * b).sum();
            hess_solv.add_assign_at(x, y, dot); // Note: q_pot = -Q_eff * dv => dv^T q_pot = -dv^T Q_eff dv!
            if x != y {
                hess_solv.add_assign_at(y, x, dot);
            }
        }
    }

    match model {
        SolventModel::Cpcm | SolventModel::Cosmo => {
            // S q = -f V => q_bnd^{(x)} = -S^{-1} (S^{(x)} q)
            // E_b(fixed V) -> 0.5/f q^T S^{(xy)} q - 1/f q_bnd^{(x) T} S q_bnd^{(y)}
            let mut sq_derivs = vec![vec![0.0f64; n]; dim]; // S^{(x)} q
            let mut s_full = vec![0.0f64; n * n];
            let mut hess_s = vec![0.0f64; dim * dim];
            let inv_2f = 0.5 / f_eps_scale;

            for i in 0..n {
                s_full[i * n + i] = s_diag[i];
                let qi = q_charges[i];
                let sw = &swig_derivs[i];
                let k_w = sw.active_atoms.len();
                let d_w = 3 * k_w;
                // Diagonal S_{ii} = s0 / F_i
                for ca in 0..k_w {
                    let a = sw.active_atoms[ca];
                    for q in 0..3 {
                        let x = a * 3 + q;
                        let lx = sw.d1_log[ca][q];
                        sq_derivs[x][i] += -s_diag[i] * lx * qi;
                        for cb in ca..k_w {
                            let ab = sw.active_atoms[cb];
                            for p in 0..3 {
                                if ca == cb && p < q {
                                    continue;
                                }
                                let y = ab * 3 + p;
                                let ly = sw.d1_log[cb][p];
                                let lxy = sw.d2_log[(ca * 3 + q) * d_w + (cb * 3 + p)];
                                // (1/F_i)^{(xy)} = (1/F_i) * (-lxy + lx * ly)
                                let d2s_ii = s_diag[i] * (-lxy + lx * ly);
                                let val = inv_2f * qi * qi * d2s_ii;
                                hess_s[x * dim + y] += val;
                                if x != y {
                                    hess_s[y * dim + x] += val;
                                }
                            }
                        }
                    }
                }

                let ai = tesserae[i].atom_index;
                let si = tesserae[i].position_bohr;
                let zi = zetas[i];
                for j in (i + 1)..n {
                    let s_j = tesserae[j].position_bohr;
                    let d = [si[0] - s_j[0], si[1] - s_j[1], si[2] - s_j[2]];
                    let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                    let zj = zetas[j];
                    let zeta_ij = (zi * zj) / (zi * zi + zj * zj).sqrt();
                    let (s_ij, g_ij, h_ij) = gaussian_coulomb_and_grad2(zeta_ij, r2);
                    s_full[i * n + j] = s_ij;
                    s_full[j * n + i] = s_ij;

                    let aj = tesserae[j].atom_index;
                    if ai == aj {
                        continue;
                    }
                    let qj = q_charges[j];
                    let pair_q = 2.0 * inv_2f * qi * qj;
                    for q in 0..3 {
                        let ds_q = -g_ij * d[q];
                        sq_derivs[ai * 3 + q][i] += ds_q * qj;
                        sq_derivs[aj * 3 + q][i] -= ds_q * qj;
                        sq_derivs[ai * 3 + q][j] += ds_q * qi;
                        sq_derivs[aj * 3 + q][j] -= ds_q * qi;

                        for p in q..3 {
                            let delta = if q == p { 1.0 } else { 0.0 };
                            let d2s = -h_ij * d[q] * d[p] - g_ij * delta;
                            let val = pair_q * d2s;
                            let aq = ai * 3 + q;
                            let ap = ai * 3 + p;
                            let bq = aj * 3 + q;
                            let bp = aj * 3 + p;
                            hess_s[aq * dim + ap] += val;
                            hess_s[bq * dim + bp] += val;
                            hess_s[aq * dim + bp] -= val;
                            hess_s[bq * dim + ap] -= val;
                            if q != p {
                                hess_s[ap * dim + aq] += val;
                                hess_s[bp * dim + bq] += val;
                                hess_s[ap * dim + bq] -= val;
                                hess_s[bp * dim + aq] -= val;
                            }
                        }
                    }
                }
            }

            // q_bnd^{(x)} = -S^{-1} sq_derivs[x]  (using a_inv = S^{-1}, scale 1.0!)
            let q_bnd: Vec<Vec<f64>> = sq_derivs
                .par_iter()
                .map(|sq| {
                    boundary_matrix
                        .solve_surface_charges_with_gauss(sq, 1.0, 1.0, None)
                        .expect("PCM dim")
                })
                .collect();

            // Accumulate hess_s + (1/f) q_bnd^{(x) T} sq_derivs[y] + (dv^T q_bnd + q_bnd^T dv)
            // Note: S q_bnd = -sq_derivs => -1/f q_bnd^{(x) T} S q_bnd^{(y)} = +1/f q_bnd^{(x) T} sq_derivs[y]
            for x in 0..dim {
                for y in x..dim {
                    let resp: f64 = q_bnd[x]
                        .iter()
                        .zip(sq_derivs[y].iter())
                        .map(|(a, b)| a * b)
                        .sum();
                    let cv1: f64 = dv_sol[x].iter().zip(q_bnd[y].iter()).map(|(a, b)| a * b).sum();
                    let cv2: f64 = q_bnd[x].iter().zip(dv_sol[y].iter()).map(|(a, b)| a * b).sum();
                    let tot = hess_s[x * dim + y] + resp / f_eps_scale + cv1 + cv2;
                    hess_solv.add_assign_at(x, y, tot);
                    if x != y {
                        hess_solv.add_assign_at(y, x, tot);
                    }
                }
            }
            Ok(q_bnd)
        }

        SolventModel::IefPcm | SolventModel::Smd => {
            let f_eps = (epsilon - 1.0) / (epsilon + 1.0);
            let inv_2pi = 1.0 / (2.0 * PI);
            let c_ief = f_eps * inv_2pi;

            let mut s_mat = vec![0.0f64; n * n];
            let mut d_mat = vec![0.0f64; n * n];
            for i in 0..n {
                let r_i = tesserae[i].radius_bohr.max(1e-6);
                s_mat[i * n + i] = s_diag[i];
                d_mat[i * n + i] = -s_diag[i] / (2.0 * r_i);
            }
            for i in 0..n {
                let s_i = tesserae[i].position_bohr;
                let zi = zetas[i];
                for j in 0..n {
                    if i == j {
                        continue;
                    }
                    let s_j = tesserae[j].position_bohr;
                    let n_j = tesserae[j].normal;
                    let dx = s_i[0] - s_j[0];
                    let dy = s_i[1] - s_j[1];
                    let dz = s_i[2] - s_j[2];
                    let r2 = dx * dx + dy * dy + dz * dz;
                    let zj = zetas[j];
                    let zeta_ij = (zi * zj) / (zi * zi + zj * zj).sqrt();
                    let (s_ij, g_ij, _, _) = gaussian_coulomb_and_grad3(zeta_ij, r2);
                    s_mat[i * n + j] = s_ij;
                    d_mat[i * n + j] = (dx * n_j[0] + dy * n_j[1] + dz * n_j[2]) * g_ij;
                }
            }

            let da_mat = Mat::<f64>::from_fn(n, n, |i, j| d_mat[i * n + j] * areas[j]);
            let s_faer = Mat::<f64>::from_fn(n, n, |i, j| s_mat[i * n + j]);
            let das = &da_mat * &s_faer;
            let k_faer = Mat::<f64>::from_fn(n, n, |i, j| s_faer.read(i, j) - c_ief * das.read(i, j));
            let r_faer = Mat::<f64>::from_fn(n, n, |i, j| {
                let eye = if i == j { 1.0 } else { 0.0 };
                -f_eps * (eye - inv_2pi * da_mat.read(i, j))
            });

            let v_col = Mat::<f64>::from_fn(n, 1, |i, _| v_solute[i]);
            let rv_col = &r_faer * &v_col;
            let lu_k = k_faer.partial_piv_lu();
            let lu_kt = k_faer.transpose().to_owned().partial_piv_lu();
            let qr_col = lu_k.solve(&rv_col);
            let ql_col = lu_kt.solve(&v_col);

            let q_r: Vec<f64> = (0..n).map(|i| qr_col.read(i, 0)).collect();
            let q_l: Vec<f64> = (0..n).map(|i| ql_col.read(i, 0)).collect();

            // u = V + S q_r, w = q_l - c_ief * (DA)^T q_l
            let mut u_vec = vec![0.0f64; n];
            let mut w_vec = vec![0.0f64; n];
            for i in 0..n {
                let mut sum_s = v_solute[i];
                for j in 0..n {
                    sum_s += s_mat[i * n + j] * q_r[j];
                }
                u_vec[i] = sum_s;
            }
            for j in 0..n {
                let mut sum_d = 0.0;
                for i in 0..n {
                    sum_d += da_mat.read(i, j) * q_l[i];
                }
                w_vec[j] = q_l[j] - c_ief * sum_d;
            }

            // Compute:
            // a_x = S^{(x)} q_r,  c_x = S^{(x)} w
            // b_x = (DA)^{(x)} u, d_x = (DA)^{(x) T} q_l
            // plus explicit 2nd derivs: -0.5 w^T S^{(xy)} q_r + 0.5 c_ief q_l^T (DA)^{(xy)} u
            let mut a_vecs = vec![vec![0.0f64; n]; dim];
            let mut b_vecs = vec![vec![0.0f64; n]; dim];
            let mut c_vecs = vec![vec![0.0f64; n]; dim];
            let mut d_vecs = vec![vec![0.0f64; n]; dim];
            let mut hess_explicit = vec![0.0f64; dim * dim];

            // 1. S diagonal (i == j) and off-diagonal (i < j):
            for i in 0..n {
                let qri = q_r[i];
                let wi = w_vec[i];
                let sw = &swig_derivs[i];
                let k_w = sw.active_atoms.len();
                let d_w = 3 * k_w;
                for ca in 0..k_w {
                    let a = sw.active_atoms[ca];
                    for q in 0..3 {
                        let x = a * 3 + q;
                        let ds_ii = -s_diag[i] * sw.d1_log[ca][q];
                        a_vecs[x][i] += ds_ii * qri;
                        c_vecs[x][i] += ds_ii * wi;
                        for cb in ca..k_w {
                            let ab = sw.active_atoms[cb];
                            for p in 0..3 {
                                if ca == cb && p < q {
                                    continue;
                                }
                                let y = ab * 3 + p;
                                let d2s_ii = s_diag[i]
                                    * (-sw.d2_log[(ca * 3 + q) * d_w + (cb * 3 + p)]
                                        + sw.d1_log[ca][q] * sw.d1_log[cb][p]);
                                let val = -0.5 * wi * qri * d2s_ii;
                                hess_explicit[x * dim + y] += val;
                                if x != y {
                                    hess_explicit[y * dim + x] += val;
                                }
                            }
                        }
                    }
                }

                let ai = tesserae[i].atom_index;
                let s_i = tesserae[i].position_bohr;
                let zi = zetas[i];
                for j in (i + 1)..n {
                    let aj = tesserae[j].atom_index;
                    if ai == aj {
                        continue;
                    }
                    let s_j = tesserae[j].position_bohr;
                    let dx = s_i[0] - s_j[0];
                    let dy = s_i[1] - s_j[1];
                    let dz = s_i[2] - s_j[2];
                    let r2 = dx * dx + dy * dy + dz * dz;
                    let zj = zetas[j];
                    let zeta_ij = (zi * zj) / (zi * zi + zj * zj).sqrt();
                    let (_, g_ij, h_ij) = gaussian_coulomb_and_grad2(zeta_ij, r2);
                    let d = [dx, dy, dz];
                    let qrj = q_r[j];
                    let wj = w_vec[j];
                    let pair_w = -0.5 * (wi * qrj + wj * qri);

                    for q in 0..3 {
                        let ds_q = -g_ij * d[q];
                        a_vecs[ai * 3 + q][i] += ds_q * qrj;
                        a_vecs[aj * 3 + q][i] -= ds_q * qrj;
                        a_vecs[ai * 3 + q][j] += ds_q * qri;
                        a_vecs[aj * 3 + q][j] -= ds_q * qri;

                        c_vecs[ai * 3 + q][i] += ds_q * wj;
                        c_vecs[aj * 3 + q][i] -= ds_q * wj;
                        c_vecs[ai * 3 + q][j] += ds_q * wi;
                        c_vecs[aj * 3 + q][j] -= ds_q * wi;

                        for p in q..3 {
                            let delta = if q == p { 1.0 } else { 0.0 };
                            let d2s = -h_ij * d[q] * d[p] - g_ij * delta;
                            let val = pair_w * d2s;
                            let aq = ai * 3 + q;
                            let ap = ai * 3 + p;
                            let bq = aj * 3 + q;
                            let bp = aj * 3 + p;
                            hess_explicit[aq * dim + ap] += val;
                            hess_explicit[bq * dim + bp] += val;
                            hess_explicit[aq * dim + bp] -= val;
                            hess_explicit[bq * dim + ap] -= val;
                            if q != p {
                                hess_explicit[ap * dim + aq] += val;
                                hess_explicit[bp * dim + bq] += val;
                                hess_explicit[ap * dim + bq] -= val;
                                hess_explicit[bp * dim + aq] -= val;
                            }
                        }
                    }
                }
            }

            // 2. (DA)_{ij} = D_{ij} a_j for i != j (diagonal (DA)_{ii} is constant!)
            let c_half = 0.5 * c_ief;
            for j in 0..n {
                let aj = tesserae[j].atom_index;
                let s_j = tesserae[j].position_bohr;
                let n_j = tesserae[j].normal;
                let a_j = areas[j];
                let u_j = u_vec[j];
                let zj = zetas[j];
                let sw_j = &swig_derivs[j];
                let k_wj = sw_j.active_atoms.len();
                let d_wj = 3 * k_wj;

                for i in 0..n {
                    if i == j {
                        continue;
                    }
                    let qli = q_l[i];
                    let ai = tesserae[i].atom_index;
                    let dij = d_mat[i * n + j];

                    // Part A: derivative of area a_j only: dij * a_j * (ln F_j)'
                    let fac_a = qli * dij * a_j;
                    for ca in 0..k_wj {
                        let ax = sw_j.active_atoms[ca];
                        for q in 0..3 {
                            let x = ax * 3 + q;
                            let lx = sw_j.d1_log[ca][q];
                            b_vecs[x][i] += dij * a_j * lx * u_j;
                            d_vecs[x][j] += fac_a * lx;
                            for cb in ca..k_wj {
                                let ay = sw_j.active_atoms[cb];
                                for p in 0..3 {
                                    if ca == cb && p < q {
                                        continue;
                                    }
                                    let y = ay * 3 + p;
                                    let ly = sw_j.d1_log[cb][p];
                                    let lxy = sw_j.d2_log[(ca * 3 + q) * d_wj + (cb * 3 + p)];
                                    let val = c_half * qli * u_j * dij * a_j * (lxy + lx * ly);
                                    hess_explicit[x * dim + y] += val;
                                    if x != y {
                                        hess_explicit[y * dim + x] += val;
                                    }
                                }
                            }
                        }
                    }

                    if ai == aj {
                        continue;
                    }

                    // Part B: derivative of D_{ij} + cross D_{ij}' * a_j'
                    let s_i = tesserae[i].position_bohr;
                    let d = [s_i[0] - s_j[0], s_i[1] - s_j[1], s_i[2] - s_j[2]];
                    let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                    let zi = zetas[i];
                    let zeta_ij = (zi * zj) / (zi * zi + zj * zj).sqrt();
                    let (_, g_ij, h_ij, k_ij) = gaussian_coulomb_and_grad3(zeta_ij, r2);
                    let dot_n = d[0] * n_j[0] + d[1] * n_j[1] + d[2] * n_j[2];

                    let mut dd_q = [0.0f64; 3];
                    for q in 0..3 {
                        dd_q[q] = g_ij * n_j[q] + dot_n * h_ij * d[q];
                        let da_q = dd_q[q] * a_j;
                        b_vecs[ai * 3 + q][i] += da_q * u_j;
                        b_vecs[aj * 3 + q][i] -= da_q * u_j;
                        d_vecs[ai * 3 + q][j] += qli * da_q;
                        d_vecs[aj * 3 + q][j] -= qli * da_q;

                        for p in q..3 {
                            let delta = if q == p { 1.0 } else { 0.0 };
                            let d2d = h_ij * (n_j[q] * d[p] + d[q] * n_j[p] + dot_n * delta)
                                + k_ij * dot_n * d[q] * d[p];
                            let val = c_half * qli * u_j * a_j * d2d;
                            let aq = ai * 3 + q;
                            let ap = ai * 3 + p;
                            let bq = aj * 3 + q;
                            let bp = aj * 3 + p;
                            hess_explicit[aq * dim + ap] += val;
                            hess_explicit[bq * dim + bp] += val;
                            hess_explicit[aq * dim + bp] -= val;
                            hess_explicit[bq * dim + ap] -= val;
                            if q != p {
                                hess_explicit[ap * dim + aq] += val;
                                hess_explicit[bp * dim + bq] += val;
                                hess_explicit[ap * dim + bq] -= val;
                                hess_explicit[bp * dim + aq] -= val;
                            }
                        }
                    }

                    // Cross term: 0.5 * c_ief * q_l[i] * u_j * a_j * (D_ij^{(x)} * (ln F_j)^{(y)} + (x <-> y))
                    for ca in 0..k_wj {
                        let ax = sw_j.active_atoms[ca];
                        for p in 0..3 {
                            let y = ax * 3 + p;
                            let ly = sw_j.d1_log[ca][p];
                            for q in 0..3 {
                                let term = c_half * qli * u_j * a_j * dd_q[q] * ly;
                                let aq = ai * 3 + q;
                                let bq = aj * 3 + q;
                                hess_explicit[aq * dim + y] += term;
                                hess_explicit[y * dim + aq] += term;
                                hess_explicit[bq * dim + y] -= term;
                                hess_explicit[y * dim + bq] -= term;
                            }
                        }
                    }
                }
            }

            // 3. Linear solves:
            // rhs_r[x] = -a_x + c_ief * (b_x + DA * a_x)
            // qr_deriv[x] = K^{-1} rhs_r[x]
            // rhs_l[x] = -(c_x - c_ief * S * d_x)
            // ql_deriv[x] = K^{-T} rhs_l[x]
            // (M^T V)^{(x)} = c_ief * d_x + R^T ql_deriv[x]
            // q_bnd[x] = 0.5 * (qr_deriv[x] + (M^T V)^{(x)})
            let r_t_faer = r_faer.transpose().to_owned();
            let mut rhs_r_mat = Mat::<f64>::zeros(n, dim);
            let mut rhs_l_mat = Mat::<f64>::zeros(n, dim);

            let a_mat = Mat::<f64>::from_fn(n, dim, |i, x| a_vecs[x][i]);
            let d_mat_vecs = Mat::<f64>::from_fn(n, dim, |i, x| d_vecs[x][i]);
            let da_a = &da_mat * &a_mat;
            let s_d = &s_faer * &d_mat_vecs;

            for x in 0..dim {
                for i in 0..n {
                    rhs_r_mat.write(i, x, -a_vecs[x][i] + c_ief * (b_vecs[x][i] + da_a.read(i, x)));
                    rhs_l_mat.write(i, x, -(c_vecs[x][i] - c_ief * s_d.read(i, x)));
                }
            }

            let qr_deriv_mat = lu_k.solve(&rhs_r_mat);
            let ql_deriv_mat = lu_kt.solve(&rhs_l_mat);
            let rt_ql = &r_t_faer * &ql_deriv_mat;

            let mut q_bnd = vec![vec![0.0f64; n]; dim];
            for x in 0..dim {
                for i in 0..n {
                    let q_mtv = c_ief * d_vecs[x][i] + rt_ql.read(i, x);
                    q_bnd[x][i] = 0.5 * (qr_deriv_mat.read(i, x) + q_mtv);
                }
            }

            // 4. Add remaining quadratic boundary terms & dv-boundary cross terms to hess_solv:
            // E_b(fixed V)^{(xy)} = hess_explicit[x,y] + 0.5*(c_ief * (d_x^T a_y + d_y^T a_x)
            //                      + ql_deriv[x]^T rhs_r[y] + ql_deriv[y]^T rhs_r[x])
            for x in 0..dim {
                for y in x..dim {
                    let mut da_xy = 0.0;
                    let mut ql_kr = 0.0;
                    for i in 0..n {
                        da_xy += d_vecs[x][i] * a_vecs[y][i] + d_vecs[y][i] * a_vecs[x][i];
                        ql_kr += ql_deriv_mat.read(i, x) * rhs_r_mat.read(i, y)
                            + ql_deriv_mat.read(i, y) * rhs_r_mat.read(i, x);
                    }
                    let e_bnd = hess_explicit[x * dim + y] + 0.5 * (c_ief * da_xy + ql_kr);
                    let cv1: f64 = dv_sol[x].iter().zip(q_bnd[y].iter()).map(|(a, b)| a * b).sum();
                    let cv2: f64 = q_bnd[x].iter().zip(dv_sol[y].iter()).map(|(a, b)| a * b).sum();
                    let tot = e_bnd + cv1 + cv2;
                    hess_solv.add_assign_at(x, y, tot);
                    if x != y {
                        hess_solv.add_assign_at(y, x, tot);
                    }
                }
            }

            Ok(q_bnd)
        }

        _ => Err(CalcError::UnsupportedMethod(
            "Analytical PCM Hessian only supports C-PCM, COSMO, IEF-PCM, and SMD".into(),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gradient::{compute_pcm_gradient_analytic, pcm_energy_for_density};
    use crate::solvent::Solvent;
    use calchem_model::Atom;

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

    fn make_dens(n: usize) -> Matrix2D {
        let mut p = Matrix2D::zeros(n, n);
        for i in 0..n {
            for j in 0..=i {
                let v = if i == j {
                    0.34 + 0.02 * (i as f64)
                } else {
                    0.03 * (((i * 5 + j * 3) % 7) as f64 - 3.0)
                };
                p.set(i, j, v);
                p.set(j, i, v);
            }
        }
        p
    }

    #[test]
    fn pcm_and_smd_skeleton_and_hessian_match_4pt_fd() {
        let mol = test_water();
        let basis = BasisSet::from_name("6-31G(d)", &mol).unwrap();
        let p = make_dens(basis.n_ao);

        let models = [
            (SolventModel::Cpcm, Solvent::water()),
            (SolventModel::IefPcm, Solvent::water()),
            (SolventModel::Smd, Solvent::chloroform()),
        ];

        let h = 5e-4;
        for (model, solvent) in models {
            let opts = SolvationOptions {
                solvent,
                model,
                ..Default::default()
            };
            let res = compute_pcm_skeleton_and_hessian(&mol, &basis, &p, &opts).unwrap();

            let eval_vrf_and_g = |m_s: &Molecule| -> (Matrix2D, Vec<[f64; 3]>) {
                let b_s = BasisSet::from_name("6-31G(d)", m_s).unwrap();
                let rf_s = ReactionFieldSolver::build(m_s, &b_s, &opts).unwrap();
                let (_, vrf, _) = rf_s.reaction_field(&p).unwrap();
                let g = compute_pcm_gradient_analytic(m_s, &b_s, &p, &opts).unwrap();
                (vrf, g)
            };

            let _ = pcm_energy_for_density;
            for col in 0..9 {
                let a = col / 3;
                let q = col % 3;
                let shift = |delta: f64| -> Molecule {
                    let mut m = mol.clone();
                    m.atoms[a].position_bohr[q] += delta;
                    m
                };
                let (vp2, gp2) = eval_vrf_and_g(&shift(2.0 * h));
                let (vp1, gp1) = eval_vrf_and_g(&shift(h));
                let (vm1, gm1) = eval_vrf_and_g(&shift(-h));
                let (vm2, gm2) = eval_vrf_and_g(&shift(-2.0 * h));

                let mut max_v_err = 0.0f64;
                for i in 0..res.v_rf_skel[col].data.len() {
                    let fd = (-vp2.data[i] + 8.0 * vp1.data[i] - 8.0 * vm1.data[i] + vm2.data[i])
                        / (12.0 * h);
                    max_v_err = max_v_err.max((res.v_rf_skel[col].data[i] - fd).abs());
                }
                assert!(max_v_err < 1e-8, "{model:?} V_rf^[x] col={col} err={max_v_err}");

                for row in 0..9 {
                    let b = row / 3;
                    let p_ax = row % 3;
                    let fd_h = (-gp2[b][p_ax] + 8.0 * gp1[b][p_ax] - 8.0 * gm1[b][p_ax] + gm2[b][p_ax])
                        / (12.0 * h);
                    assert!(
                        (res.hess_solv.get(row, col) - fd_h).abs() < 5e-8,
                        "{model:?} H_solv ({row},{col}): ana={} fd={fd_h}",
                        res.hess_solv.get(row, col)
                    );
                }
            }
        }
    }
}
