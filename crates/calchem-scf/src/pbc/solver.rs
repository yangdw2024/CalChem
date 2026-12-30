//! Complex Hermitian `KRHF` / `KRKS` periodic SCF solver with unified Fermi level,
//! Gaussian / Fermi–Dirac smearing, complex DIIS, RSGDF Coulomb & exchange,
//! optional `--gpu` cuBLAS offload, and post-SCF band-structure / DOS export.

use crate::pbc::band_dos::{compute_band_structure, compute_dos};
use crate::pbc::vxc::eval_pbc_vxc_rks;
use crate::pbc::{PbcKpointData, PbcOptions, PbcResult, SmearingMode};
use calchem_basis::BasisSet;
use calchem_dft::build_pbc_grid;
use calchem_int::pbc::ewald::compute_ewald_nuclear_energy;
use calchem_int::pbc::rsgdf::RsgdfEngine;
use calchem_model::{CalcError, PeriodicCell, ScfDiagnostics};
use calchem_tensor::{
    c64, cmatmul, cmatmul_ab_herm, cmatmul_aherm_b, eigh_herm, herm_canonical_ortho, CMatrix2D,
};
use std::collections::VecDeque;

const HARTREE_TO_EV: f64 = 27.211_386_245_988;

/// Performs complex matrix multiplication `C = A * B`, offloading to cuBLAS `cublasDgemm_v2`
/// via 4 real matrix multiplies when `use_gpu` is true and CUDA is available.
/// Returns `(result, gpu_kernels_used, gpu_fallbacks_used)`.
pub fn pbc_gpu_cmatmul(a: &CMatrix2D, b: &CMatrix2D, use_gpu: bool) -> (CMatrix2D, usize, usize) {
    if !use_gpu || !calchem_cuda::is_cuda_available() {
        return (cmatmul(a, b), 0, 0);
    }
    let m = a.rows;
    let k = a.cols;
    let n = b.cols;
    let ar: Vec<f64> = a.data.iter().map(|v| v.re).collect();
    let ai: Vec<f64> = a.data.iter().map(|v| v.im).collect();
    let br: Vec<f64> = b.data.iter().map(|v| v.re).collect();
    let bi: Vec<f64> = b.data.iter().map(|v| v.im).collect();
    let mut cr = vec![0.0f64; m * n];
    let mut ci = vec![0.0f64; m * n];

    let r1 = calchem_cuda::linalg::cublas_dgemm_row_major(m, n, k, 1.0, &ar, false, &br, false, 0.0, &mut cr);
    let r2 = calchem_cuda::linalg::cublas_dgemm_row_major(m, n, k, -1.0, &ai, false, &bi, false, 1.0, &mut cr);
    let r3 = calchem_cuda::linalg::cublas_dgemm_row_major(m, n, k, 1.0, &ar, false, &bi, false, 0.0, &mut ci);
    let r4 = calchem_cuda::linalg::cublas_dgemm_row_major(m, n, k, 1.0, &ai, false, &br, false, 1.0, &mut ci);
    match (r1, r2, r3, r4) {
        (Ok(true), Ok(true), Ok(true), Ok(true)) => {
            let data = cr
                .into_iter()
                .zip(ci)
                .map(|(re, im)| c64::new(re, im))
                .collect();
            (CMatrix2D { rows: m, cols: n, data }, 4, 0)
        }
        _ => (cmatmul(a, b), 0, 1),
    }
}

/// Multi-k-point complex Pulay DIIS queue flattening all k-point Fock & commutator matrices.
struct KPointDiis {
    max_vecs: usize,
    focks: VecDeque<Vec<CMatrix2D>>,
    errors: VecDeque<Vec<c64>>,
}

impl KPointDiis {
    fn new(max_vecs: usize) -> Self {
        Self {
            max_vecs: max_vecs.max(2),
            focks: VecDeque::new(),
            errors: VecDeque::new(),
        }
    }

    fn push_and_extrapolate(
        &mut self,
        focks: &[CMatrix2D],
        errors: &[CMatrix2D],
    ) -> Option<Vec<CMatrix2D>> {
        if self.focks.len() >= self.max_vecs {
            self.focks.pop_front();
            self.errors.pop_front();
        }
        let flat_err: Vec<c64> = errors.iter().flat_map(|m| m.data.iter().copied()).collect();
        self.focks.push_back(focks.to_vec());
        self.errors.push_back(flat_err);
        let m = self.focks.len();
        if m < 2 {
            return None;
        }
        let dim = m + 1;
        let mut b = vec![0.0f64; dim * dim];
        for i in 0..m {
            for j in i..m {
                let dot: f64 = self.errors[i]
                    .iter()
                    .zip(&self.errors[j])
                    .map(|(a, c)| a.re * c.re + a.im * c.im)
                    .sum();
                b[i * dim + j] = dot;
                b[j * dim + i] = dot;
            }
            b[i * dim + m] = -1.0;
            b[m * dim + i] = -1.0;
        }
        let mut rhs = vec![0.0f64; dim];
        rhs[m] = -1.0;
        let coeffs = solve_small_linear(&b, &rhs, dim)?;
        if !coeffs[..m].iter().all(|v| v.is_finite()) {
            return None;
        }
        let n_k = focks.len();
        let mut out: Vec<CMatrix2D> = (0..n_k)
            .map(|ik| CMatrix2D::zeros(focks[ik].rows, focks[ik].cols))
            .collect();
        for (v_idx, &ck) in coeffs[..m].iter().enumerate() {
            for ik in 0..n_k {
                for (dst, &src) in out[ik].data.iter_mut().zip(&self.focks[v_idx][ik].data) {
                    dst.re += ck * src.re;
                    dst.im += ck * src.im;
                }
            }
        }
        for f in &mut out {
            f.symmetrize_herm();
        }
        Some(out)
    }
}

fn solve_small_linear(a_in: &[f64], b_in: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut a = a_in.to_vec();
    let mut b = b_in.to_vec();
    for col in 0..n {
        let mut piv = col;
        let mut mx = a[col * n + col].abs();
        for r in (col + 1)..n {
            let v = a[r * n + col].abs();
            if v > mx {
                mx = v;
                piv = r;
            }
        }
        if !mx.is_finite() || mx < 1e-18 {
            return None;
        }
        if piv != col {
            for j in col..n {
                a.swap(col * n + j, piv * n + j);
            }
            b.swap(col, piv);
        }
        let diag = a[col * n + col];
        for r in (col + 1)..n {
            let fac = a[r * n + col] / diag;
            a[r * n + col] = 0.0;
            for j in (col + 1)..n {
                a[r * n + j] -= fac * a[col * n + j];
            }
            b[r] -= fac * b[col];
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

/// Computes occupations `occ[ik][im] in [0, 2]` and unified Fermi energy (Hartree)
/// across all k-points via bisection for smearing or exact Aufbau filling for insulators.
fn find_fermi_and_occupations(
    energies: &[Vec<f64>],
    weights: &[f64],
    n_elec: usize,
    mode: SmearingMode,
    smearing_ev: f64,
) -> (f64, Vec<Vec<f64>>) {
    let target = n_elec as f64;
    if mode == SmearingMode::None || smearing_ev <= 0.0 {
        // Global Aufbau filling sorted across all (k, band) pairs weighted by 2 * w_k
        let mut occs: Vec<Vec<f64>> = energies.iter().map(|e| vec![0.0; e.len()]).collect();
        let mut states: Vec<(f64, usize, usize)> = Vec::new();
        for (ik, evs) in energies.iter().enumerate() {
            for (im, &e) in evs.iter().enumerate() {
                states.push((e, ik, im));
            }
        }
        states.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut rem = target;
        let mut vbm = f64::NEG_INFINITY;
        let mut cbm = f64::INFINITY;
        for (e, ik, im) in states {
            let cap = 2.0 * weights[ik];
            if rem <= 1e-12 {
                if e < cbm {
                    cbm = e;
                }
            } else if rem >= cap - 1e-12 {
                occs[ik][im] = 2.0;
                rem -= cap;
                if e > vbm {
                    vbm = e;
                }
            } else {
                occs[ik][im] = 2.0 * (rem / cap);
                rem = 0.0;
                if e > vbm {
                    vbm = e;
                }
            }
        }
        let fermi = if cbm.is_finite() && vbm.is_finite() {
            0.5 * (vbm + cbm)
        } else {
            vbm
        };
        return (fermi, occs);
    }

    let sigma = smearing_ev / HARTREE_TO_EV;
    let mut lo = energies
        .iter()
        .flat_map(|v| v.iter().copied())
        .fold(f64::INFINITY, f64::min)
        - 10.0 * sigma;
    let mut hi = energies
        .iter()
        .flat_map(|v| v.iter().copied())
        .fold(f64::NEG_INFINITY, f64::max)
        + 10.0 * sigma;

    let occ_fn = |e: f64, mu: f64| -> f64 {
        let x = (e - mu) / sigma;
        match mode {
            SmearingMode::Gaussian => 1.0 - calchem_int::erf_approx(x),
            SmearingMode::FermiDirac => {
                if x > 40.0 {
                    0.0
                } else if x < -40.0 {
                    2.0
                } else {
                    2.0 / (1.0 + x.exp())
                }
            }
            SmearingMode::None => 0.0,
        }
    };

    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let mut ne_mid = 0.0f64;
        for (ik, evs) in energies.iter().enumerate() {
            let wk = weights[ik];
            for &e in evs {
                ne_mid += wk * occ_fn(e, mid);
            }
        }
        if ne_mid < target {
            lo = mid;
        } else {
            hi = mid;
        }
        if (hi - lo).abs() < 1e-12 {
            break;
        }
    }
    let mu = 0.5 * (lo + hi);
    let occs = energies
        .iter()
        .map(|evs| evs.iter().map(|&e| occ_fn(e, mu)).collect())
        .collect();
    (mu, occs)
}

/// Constructs density matrix `P(k) = C(k) diag(occ(k)) C(k)^H` and occupied C matrix.
fn build_density_k(c_k: &CMatrix2D, occ_k: &[f64]) -> (CMatrix2D, CMatrix2D) {
    let n_ao = c_k.rows;
    let occ_indices: Vec<usize> = occ_k
        .iter()
        .enumerate()
        .filter_map(|(i, &o)| if o > 1e-12 { Some(i) } else { None })
        .collect();
    let n_occ = occ_indices.len();
    let mut c_scaled = CMatrix2D::zeros(n_ao, n_occ);
    let mut c_occ = CMatrix2D::zeros(n_ao, n_occ);
    for (col, &im) in occ_indices.iter().enumerate() {
        let s = occ_k[im].sqrt();
        for mu in 0..n_ao {
            let v = c_k.get(mu, im);
            c_occ.set(mu, col, v);
            c_scaled.set(mu, col, c64::new(v.re * s, v.im * s));
        }
    }
    let mut p_k = cmatmul_ab_herm(&c_scaled, &c_scaled);
    p_k.symmetrize_herm();
    (p_k, c_occ)
}

/// Executes a periodic `KRHF` or `KRKS` SCF calculation using `RSGDF`, optional `--gpu`
/// cuBLAS acceleration, and optional post-SCF band structure and DOS/PDOS.
pub fn run_pbc_scf(
    cell: &PeriodicCell,
    basis: &BasisSet,
    opts: &PbcOptions,
) -> Result<PbcResult, CalcError> {
    if !basis.ecp_potentials.is_empty() {
        return Err(CalcError::UnsupportedMethod(
            "Native PBC RSGDF requires all-electron Gaussian bases (no ECPs yet)".into(),
        ));
    }
    let ne = cell.molecule.nelectron()?;
    if ne % 2 != 0 && opts.smearing_mode == SmearingMode::None {
        return Err(CalcError::UnsupportedMethod(
            "Odd-electron periodic cell requires --smearing gaussian or fermi-dirac for closed-shell KRKS/KRHF".into(),
        ));
    }
    if let Some(f) = opts.xc {
        if f.is_range_separated() || f.is_double_hybrid() {
            return Err(CalcError::UnsupportedMethod(format!(
                "PBC KRKS does not yet support functional '{}'; use SVWN5, BLYP, PBE, r2SCAN, B3LYP, B3LYP5, or PBE0",
                f.canonical_name()
            )));
        }
    }

    let kmesh_full = cell.make_kmesh(opts.kmesh, opts.gamma_centered, false)?;
    let n_k_full = kmesh_full.kpoints.len();
    let n_k = n_k_full;
    let kmesh = &kmesh_full.kpoints;
    let weights: Vec<f64> = kmesh.iter().map(|k| k.weight).collect();
    let n_ao = basis.n_ao;
    let n_ao2 = n_ao * n_ao;

    let exx = opts.xc.map_or(1.0, |f| f.exact_exchange_fraction());
    let need_exchange = exx.abs() > 1e-15;
    let rsgdf = RsgdfEngine::build_with_exchange(
        cell,
        basis,
        kmesh,
        opts.kmesh,
        opts.rsgdf_omega,
        None,
        need_exchange,
    )?;
    let e_ewald = compute_ewald_nuclear_energy(cell);

    // Build canonical orthogonalizers X(k) at every k-point (supporting spherical 5D/7F)
    let mut x_k: Vec<CMatrix2D> = Vec::with_capacity(n_k);
    let mut total_dropped = 0usize;
    let sph_t = if opts.spherical && basis.n_ao_spherical() < n_ao {
        let (ns, t_data) = calchem_basis::spherical::basis_cart_to_sph(basis);
        let mut t = CMatrix2D::zeros(n_ao, ns);
        for r in 0..n_ao {
            for c in 0..ns {
                t.set(r, c, c64::new(t_data[r * ns + c], 0.0));
            }
        }
        Some(t)
    } else {
        None
    };
    for ik in 0..n_k {
        let (xk, d) = if let Some(ref t) = sph_t {
            let s_sph = cmatmul_aherm_b(t, &cmatmul(&rsgdf.s_k[ik], t));
            let (xs, d) = herm_canonical_ortho(&s_sph, opts.lindep_thresh.max(1e-10))?;
            (cmatmul(t, &xs), d)
        } else {
            herm_canonical_ortho(&rsgdf.s_k[ik], opts.lindep_thresh.max(1e-10))?
        };
        total_dropped += d;
        x_k.push(xk);
    }

    // Build core Hamiltonians h(k) = T(k) + V_nuc(k)
    let h_k: Vec<CMatrix2D> = (0..n_k).map(|ik| rsgdf.h_core_k(ik)).collect();

    // Build periodic Becke quadrature grid if DFT
    let pbc_grid = opts.xc.map(|_| build_pbc_grid(cell, opts.grid_level));

    // GPU telemetry counters
    let mut gpu_k = 0usize;
    let mut gpu_fb = 0usize;

    // Initial guess from core Hamiltonian h(k)
    let mut c_k: Vec<CMatrix2D> = Vec::with_capacity(n_k);
    let mut energies_k: Vec<Vec<f64>> = Vec::with_capacity(n_k);
    for ik in 0..n_k {
        let (xh, k0, f0) = pbc_gpu_cmatmul(&x_k[ik].herm_conj(), &h_k[ik], opts.use_gpu);
        gpu_k += k0;
        gpu_fb += f0;
        let (mut f_o, k1, f1) = pbc_gpu_cmatmul(&xh, &x_k[ik], opts.use_gpu);
        gpu_k += k1;
        gpu_fb += f1;
        f_o.symmetrize_herm();
        let eig = eigh_herm(&f_o)?;
        energies_k.push(eig.eigenvalues);
        let (c, k2, f2) = pbc_gpu_cmatmul(&x_k[ik], &eig.eigenvectors, opts.use_gpu);
        gpu_k += k2;
        gpu_fb += f2;
        c_k.push(c);
    }
    let (mut fermi_eh, mut occs_k) =
        find_fermi_and_occupations(&energies_k, &weights, ne, opts.smearing_mode, opts.smearing_ev);
    let mut p_k: Vec<CMatrix2D> = Vec::with_capacity(n_k);
    let mut c_occ_k: Vec<CMatrix2D> = Vec::with_capacity(n_k);
    for ik in 0..n_k {
        let (pk, co) = build_density_k(&c_k[ik], &occs_k[ik]);
        p_k.push(pk);
        c_occ_k.push(co);
    }

    let mut diis = KPointDiis::new(opts.diis_max_vecs);
    let mut prev_e = 0.0f64;
    let mut energy_history = Vec::new();
    let mut rms_d_history = Vec::new();
    let mut diis_err_history = Vec::new();
    let mut converged = false;
    let mut final_e_elec = 0.0f64;
    let mut final_ne_int: Option<f64> = None;
    let mut iters = 0usize;

    for iter in 1..=opts.max_iter {
        iters = iter;
        let j_k = rsgdf.build_j_all_k(&p_k);
        let k_opt = if exx.abs() > 1e-15 {
            Some(rsgdf.build_k_all_k(&c_occ_k, &p_k, opts.ewald_exxdiv))
        } else {
            None
        };
        let (e_xc, vxc_opt, ne_int_opt) = if let (Some(xc), Some(ref grid)) = (opts.xc, &pbc_grid) {
            let (ex, vx, ni, _) = eval_pbc_vxc_rks(basis, &rsgdf.ls_ao, kmesh, grid, &p_k, xc, false);
            (ex, Some(vx), Some(ni))
        } else {
            (0.0, None, None)
        };
        final_ne_int = ne_int_opt;

        // Assemble F(k) and compute total electronic energy
        let mut f_k_all: Vec<CMatrix2D> = Vec::with_capacity(n_k);
        let mut e_one = 0.0f64;
        let mut e_j = 0.0f64;
        let mut e_exx = 0.0f64;
        for ik in 0..n_k {
            let wk = weights[ik];
            let pk = &p_k[ik];
            let hk = &h_k[ik];
            let jk = &j_k[ik];
            let mut fk = CMatrix2D::zeros(n_ao, n_ao);
            for i in 0..n_ao2 {
                fk.data[i] = hk.data[i] + jk.data[i];
                e_one += wk * (pk.data[i].re * hk.data[i].re + pk.data[i].im * hk.data[i].im);
                e_j += 0.5 * wk * (pk.data[i].re * jk.data[i].re + pk.data[i].im * jk.data[i].im);
            }
            if let Some(ref vx) = vxc_opt {
                for i in 0..n_ao2 {
                    fk.data[i] += vx[ik].data[i];
                }
            }
            if let Some(ref kk_all) = k_opt {
                let kk = &kk_all[ik];
                let half_c = -0.5 * exx;
                let e_fac = -0.25 * exx * wk;
                for i in 0..n_ao2 {
                    fk.data[i].re += half_c * kk.data[i].re;
                    fk.data[i].im += half_c * kk.data[i].im;
                    e_exx += e_fac * (pk.data[i].re * kk.data[i].re + pk.data[i].im * kk.data[i].im);
                }
            }
            fk.symmetrize_herm();
            f_k_all.push(fk);
        }

        let e_elec = e_one + e_j + e_exx + e_xc;
        let e_tot = e_elec + e_ewald;
        final_e_elec = e_elec;

        // Pulay commutator errors across all k-points
        let mut errs: Vec<CMatrix2D> = Vec::with_capacity(n_k);
        let mut err_sq = 0.0f64;
        for ik in 0..n_k {
            let s = &rsgdf.s_k[ik];
            let p = &p_k[ik];
            let f = &f_k_all[ik];
            let (fp, k0, f0) = pbc_gpu_cmatmul(f, p, opts.use_gpu);
            let (fps, k1, f1) = pbc_gpu_cmatmul(&fp, s, opts.use_gpu);
            let (sp, k2, f2) = pbc_gpu_cmatmul(s, p, opts.use_gpu);
            let (spf, k3, f3) = pbc_gpu_cmatmul(&sp, f, opts.use_gpu);
            gpu_k += k0 + k1 + k2 + k3;
            gpu_fb += f0 + f1 + f2 + f3;
            let mut comm = CMatrix2D::zeros(n_ao, n_ao);
            for i in 0..n_ao2 {
                comm.data[i] = fps.data[i] - spf.data[i];
            }
            let e_o = cmatmul_aherm_b(&x_k[ik], &cmatmul(&comm, &x_k[ik]));
            err_sq += e_o.data.iter().map(|v| v.re * v.re + v.im * v.im).sum::<f64>();
            errs.push(e_o);
        }
        let err_norm = err_sq.sqrt();

        let f_eff = diis
            .push_and_extrapolate(&f_k_all, &errs)
            .unwrap_or(f_k_all);

        let mut new_energies = Vec::with_capacity(n_k);
        let mut new_c = Vec::with_capacity(n_k);
        for ik in 0..n_k {
            let (mut f_o, k0, f0) = pbc_gpu_cmatmul(
                &cmatmul_aherm_b(&x_k[ik], &f_eff[ik]),
                &x_k[ik],
                opts.use_gpu,
            );
            gpu_k += k0;
            gpu_fb += f0;
            f_o.symmetrize_herm();
            let eig = eigh_herm(&f_o)?;
            new_energies.push(eig.eigenvalues);
            let (ck, k1, f1) = pbc_gpu_cmatmul(&x_k[ik], &eig.eigenvectors, opts.use_gpu);
            gpu_k += k1;
            gpu_fb += f1;
            new_c.push(ck);
        }
        let (new_fermi, new_occs) =
            find_fermi_and_occupations(&new_energies, &weights, ne, opts.smearing_mode, opts.smearing_ev);
        fermi_eh = new_fermi;
        energies_k = new_energies;
        occs_k = new_occs;
        c_k = new_c;

        let mut rms_d_sq = 0.0f64;
        let mut p_next = Vec::with_capacity(n_k);
        let mut co_next = Vec::with_capacity(n_k);
        for ik in 0..n_k {
            let (pn, co) = build_density_k(&c_k[ik], &occs_k[ik]);
            let d = pn.rms_diff(&p_k[ik]);
            rms_d_sq += d * d;
            p_next.push(pn);
            co_next.push(co);
        }
        let rms_d = (rms_d_sq / (n_k as f64)).sqrt();
        let d_e = (e_tot - prev_e).abs();

        energy_history.push(e_tot);
        rms_d_history.push(rms_d);
        diis_err_history.push(err_norm);

        let mix = if opts.damping > 0.0 && iter < 10 {
            opts.damping
        } else if opts.damping == 0.0 && err_norm > 3.0 && iter < 15 {
            0.35
        } else {
            0.0
        };
        if mix > 0.0 {
            for ik in 0..n_k {
                for i in 0..n_ao2 {
                    p_k[ik].data[i] = c64::new(mix, 0.0) * p_k[ik].data[i]
                        + c64::new(1.0 - mix, 0.0) * p_next[ik].data[i];
                }
            }
            c_occ_k = co_next;
        } else {
            p_k = p_next;
            c_occ_k = co_next;
        }

        if iter > 1 && d_e < opts.conv_energy && rms_d < opts.conv_density {
            converged = true;
            break;
        }
        prev_e = e_tot;
    }

    let kpoint_data: Vec<PbcKpointData> = (0..n_k)
        .map(|ik| PbcKpointData {
            frac: kmesh[ik].frac,
            weight: weights[ik],
            energies_hartree: energies_k[ik].clone(),
            occupations: occs_k[ik].clone(),
        })
        .collect();

    // Compute VBM/CBM & gaps from SCF mesh
    let n_occ_int = ne / 2;
    let mut vbm_ev = f64::NEG_INFINITY;
    let mut cbm_ev = f64::INFINITY;
    let mut direct_gap_ev = f64::INFINITY;
    for evs in &energies_k {
        if n_occ_int > 0 && n_occ_int <= evs.len() {
            let v = evs[n_occ_int - 1] * HARTREE_TO_EV;
            if v > vbm_ev {
                vbm_ev = v;
            }
            if n_occ_int < evs.len() {
                let c = evs[n_occ_int] * HARTREE_TO_EV;
                if c < cbm_ev {
                    cbm_ev = c;
                }
                if c - v < direct_gap_ev {
                    direct_gap_ev = c - v;
                }
            }
        }
    }
    let fermi_ev = fermi_eh * HARTREE_TO_EV;

    // Optional band structure interpolation using converged XC potential cache
    let band_structure = if let Some(ref bp_spec) = opts.band_path {
        let vxc_cache = if let (Some(xc), Some(ref grid)) = (opts.xc, &pbc_grid) {
            let (_, _, _, cache) =
                eval_pbc_vxc_rks(basis, &rsgdf.ls_ao, kmesh, grid, &p_k, xc, true);
            cache
        } else {
            None
        };
        let empty_grid: Vec<calchem_dft::GridPoint> = Vec::new();
        let grid_ref = pbc_grid.as_deref().unwrap_or(&empty_grid);
        Some(compute_band_structure(
            cell,
            basis,
            &rsgdf,
            &p_k,
            &c_occ_k,
            vxc_cache.as_ref(),
            grid_ref,
            opts.xc,
            bp_spec,
            opts.band_npts,
            n_occ_int,
            fermi_ev,
            opts.lindep_thresh,
        )?)
    } else {
        None
    };

    let dos = if opts.compute_dos {
        Some(compute_dos(
            cell,
            basis,
            &kpoint_data,
            &c_k,
            &rsgdf.s_k,
            fermi_ev,
            opts.dos_sigma_ev,
            opts.dos_npts,
        ))
    } else {
        None
    };

    let e_tot = final_e_elec + e_ewald;
    let n_atoms = cell.molecule.atoms.len();
    let method_label = match opts.xc {
        None => "PBC-KRHF (RSGDF)".to_string(),
        Some(f) => format!("PBC-KRKS/{} (RSGDF)", f.canonical_name().to_uppercase()),
    };

    Ok(PbcResult {
        converged,
        iterations: iters,
        total_energy_hartree: e_tot,
        energy_per_atom_hartree: e_tot / (n_atoms as f64),
        electronic_energy_hartree: final_e_elec,
        ewald_nuclear_hartree: e_ewald,
        madelung_xi: rsgdf.madelung_xi,
        nelectron: ne,
        n_electrons_integrated: final_ne_int,
        fermi_energy_hartree: fermi_eh,
        fermi_energy_ev: fermi_ev,
        vbm_ev: band_structure
            .as_ref()
            .map(|b| b.vbm_ev)
            .or_else(|| if vbm_ev.is_finite() { Some(vbm_ev) } else { None }),
        cbm_ev: band_structure
            .as_ref()
            .map(|b| b.cbm_ev)
            .or_else(|| if cbm_ev.is_finite() { Some(cbm_ev) } else { None }),
        direct_gap_ev: band_structure
            .as_ref()
            .map(|b| b.direct_gap_ev)
            .or_else(|| if direct_gap_ev.is_finite() { Some(direct_gap_ev) } else { None }),
        indirect_gap_ev: band_structure
            .as_ref()
            .map(|b| b.indirect_gap_ev)
            .or_else(|| {
                if cbm_ev.is_finite() && vbm_ev.is_finite() {
                    Some(cbm_ev - vbm_ev)
                } else {
                    None
                }
            }),
        n_ao,
        n_aux: rsgdf.n_aux,
        kmesh: opts.kmesh,
        n_kpts_full: n_k_full,
        n_kpts_irred: n_k,
        method_label,
        rsgdf_omega: rsgdf.omega,
        ewald_exxdiv: opts.ewald_exxdiv,
        kpoint_data,
        band_structure,
        dos,
        diagnostics: ScfDiagnostics {
            iterations: iters,
            energy_history,
            rms_density_history: rms_d_history,
            diis_error_history: diis_err_history,
            gpu_kernel_invocations: gpu_k,
            gpu_fallback_invocations: gpu_fb,
            diis_disk_backed: false,
            rij_metric_truncated_modes: 0,
            jfit_basis: calchem_model::JFitBasis::Auto,
            lindep_dropped_modes: total_dropped,
        },
    })
}
