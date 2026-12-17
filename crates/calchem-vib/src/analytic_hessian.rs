//! Analytical Cartesian Hessian $H_{xy}$ and Atomic Polar Tensor (APT) driver
//! for closed-shell RHF / RKS in gas phase and boundary-element continuum solvation.

use std::cell::RefCell;
use std::sync::atomic::Ordering;

use calchem_basis::BasisSet;
use calchem_dft::grid::{
    becke_weight_first_and_second_derivs_into, BeckeDerivScratch, BeckeWeightDerivs,
};
use calchem_dft::{
    wb97xd_chg_d2_hessian, xc_skeleton_fock_and_hessian_uks, xc_skeleton_fock_and_hessian_with_gpu,
    EmpiricalCorrection, MolecularGrid, XcFunctional,
};
use calchem_grad::{
    dipole_deriv_explicit, energy_weighted_density, energy_weighted_density_with_occupations,
    eri_4c_skeleton_and_hessian, eri_4c_skeleton_and_hessian_uhf, one_electron_hessian_and_skeleton,
};
use calchem_int::cosx::cosx_hess::CosxWeightDeriv;
use calchem_model::{CalcError, Molecule, ScfSummary};
use calchem_scf::{
    rhf_with_guess_with_engines, rks_with_grid_and_guess_with_engines, uhf_with_guess_with_engines,
    uks_with_grid_and_guess_with_engines,
};
use calchem_solv::{
    compute_pcm_skeleton_and_hessian, run_scrf_solvated_only_with_grid_and_engines,
    run_scrf_unrestricted_solvated_only_with_grid_and_engines, SolventModel,
};
use calchem_tensor::Matrix2D;

use crate::cpks::{
    dot_slice, gemm_nn, gemm_tn, solve_closed_shell_cpks, solve_unrestricted_cpks, CpksInput,
    UksCpksInput,
};
use crate::hessian::{FreqOptions, VibMethod};

/// Validates whether analytical CPKS Hessian is supported for `(mol, method, opts)`.
pub(crate) fn ensure_analytic_supported(
    mol: &Molecule,
    method: VibMethod,
    opts: &FreqOptions,
) -> Result<(), CalcError> {
    match method {
        VibMethod::Rhf | VibMethod::Rks(_) => {
            let ne = mol.nelectron()?;
            if mol.multiplicity != 1 || ne % 2 != 0 {
                return Err(CalcError::UnsupportedMethod(
                    "Restricted analytical CPKS Hessian requires closed-shell singlet multiplicity=1 and even electron count".into(),
                ));
            }
        }
        VibMethod::Uhf | VibMethod::Uks(_) => {
            let _ = mol.nelectron()?;
        }
    }
    if let Some(ref solv) = opts.solvation {
        solv.model.validate_native()?;
        if solv.model == SolventModel::Onsager || solv.renormalize_charge {
            return Err(CalcError::UnsupportedMethod(
                "Analytical PCM Hessian requires boundary-element SwiG solvation with renormalize_charge=false".into(),
            ));
        }
    }
    Ok(())
}

/// Evaluates full analytical Cartesian Hessian (RHF/RKS/UHF/UKS), APT, equilibrium SCF summary,
/// empirical dispersion/gCP energy, CPKS iteration count, and GPU telemetry.
pub(crate) fn compute_analytic_hessian_with_telemetry(
    mol: &Molecule,
    basis_name: &str,
    method: VibMethod,
    opts: &FreqOptions,
    correction_model: Option<&EmpiricalCorrection>,
) -> Result<(Matrix2D, Matrix2D, ScfSummary, f64, usize, usize, usize), CalcError> {
    ensure_analytic_supported(mol, method, opts)?;
    if matches!(method, VibMethod::Uhf | VibMethod::Uks(_)) {
        return compute_unrestricted_analytic_hessian_with_telemetry(
            mol,
            basis_name,
            method,
            opts,
            correction_model,
        );
    }

    let basis = BasisSet::from_name(basis_name, mol)?;
    let xc_opt = method.xc_functional();
    let grid_opt = match xc_opt {
        Some(_) => Some(MolecularGrid::build_for_basis(mol, &basis, opts.grid_level)),
        None => None,
    };

    // Analytical second derivatives demand tight equilibrium wavefunction & gradient-free residual convergence.
    let mut tight_scf = opts.scf_options.clone();
    tight_scf.conv_energy = tight_scf.conv_energy.min(1e-11);
    tight_scf.conv_density = tight_scf.conv_density.min(1e-10);
    if tight_scf.max_iter >= 10 && tight_scf.max_iter <= 100 {
        tight_scf.max_iter = 150;
    }

    let profile = std::env::var_os("CALCHEM_PROFILE").is_some();
    let t_total0 = std::time::Instant::now();
    let (wf, engines, solv_energy_opt) = if let Some(ref solv_opts) = opts.solvation {
        let (solv_res, engines) = run_scrf_solvated_only_with_grid_and_engines(
            mol,
            &basis,
            &tight_scf,
            solv_opts,
            xc_opt,
            grid_opt.as_ref(),
        )?;
        let total_e = solv_res.solvated_energy;
        (solv_res.wavefunction, engines, Some(total_e))
    } else {
        match xc_opt {
            None => {
                let (wf, engines) = rhf_with_guess_with_engines(mol, &basis, &tight_scf, None)?;
                (wf, engines, None)
            }
            Some(func) => {
                let g = grid_opt.as_ref().expect("grid built for RKS");
                let (wf, engines) =
                    rks_with_grid_and_guess_with_engines(mol, &basis, func, g, &tight_scf, None)?;
                (wf, engines, None)
            }
        }
    };

    let engine_telemetry = |eng: &calchem_scf::ScfReusableEngines| -> (usize, usize) {
        let mut k = 0usize;
        let mut fb = 0usize;
        if let Some(ref r) = eng.rij {
            k += r.gpu_kernel_invocations.load(Ordering::Relaxed);
            fb += r.gpu_fallback_invocations.load(Ordering::Relaxed);
        }
        if let Some(ref c) = eng.cosx {
            k += c.gpu_kernel_invocations();
            fb += c.gpu_fallback_invocations();
        }
        if let Some(ref c) = eng.cosx_coarse {
            k += c.gpu_kernel_invocations();
            fb += c.gpu_fallback_invocations();
        }
        (k, fb)
    };
    let (eng_k_before, eng_fb_before) = engine_telemetry(&engines);

    let mut summary = ScfSummary::from(&wf);
    if let Some(solv_e) = solv_energy_opt {
        summary.total_energy_hartree = solv_e;
    }

    let n_ao = basis.n_ao;
    let n_atoms = mol.atoms.len();
    let dim = 3 * n_atoms;
    let p_tot = Matrix2D {
        rows: n_ao,
        cols: n_ao,
        data: wf.density_alpha.clone(),
    };
    let (n_occ, _) = basis.validate_rhf_valence(mol)?;
    let w_tot = energy_weighted_density_with_occupations(
        &wf.mo_coefficients,
        &wf.mo_energies,
        &wf.mo_occupations,
        n_ao,
        n_occ,
        2.0,
    );

    let t_scf = t_total0.elapsed().as_secs_f64();
    if profile {
        eprintln!("[hess_stage] scf={t_scf:.3}s");
    }
    let t1 = std::time::Instant::now();
    // 1. One-electron & nuclear-repulsion skeleton + explicit 2nd derivatives.
    let one_e = one_electron_hessian_and_skeleton(mol, &basis, &p_tot, &w_tot);
    let mut hess = Matrix2D::zeros(dim, dim);
    for i in 0..hess.data.len() {
        hess.data[i] = one_e.hess_h.data[i] + one_e.hess_s.data[i] + one_e.hess_nn.data[i];
    }
    let ds = one_e.ds;
    let mut f_skel = one_e.dh;
    let t_1e = t1.elapsed().as_secs_f64();
    if profile {
        eprintln!("[hess_stage] 1e={t_1e:.3}s");
    }
    let t2 = std::time::Instant::now();

    // 2. Two-electron Coulomb + Exchange skeleton & explicit 2nd derivatives (Exact-4c or RI-J / RIJCOSX).
    let (c_hf, omega, lr_beta) = match xc_opt {
        None => (1.0, None, 0.0),
        Some(func) => {
            if let Some((a, b, w)) = func.range_separated_params() {
                (a, Some(w), b)
            } else {
                (func.exact_exchange_fraction(), None, 0.0)
            }
        }
    };
    let need_exx = c_hf.abs() >= 1e-15 || (omega.is_some() && lr_beta.abs() >= 1e-15);
    let tight_base = calchem_scf::fock_builder::resolve_tight_base(tight_scf.conv_density);
    let cosx_thresh = (tight_base / c_hf.abs().max(lr_beta.abs()).max(0.05)).max(5e-12);

    if tight_scf.density_fitting {
        let t_rij0 = std::time::Instant::now();
        let rij = engines.rij.as_ref().ok_or_else(|| {
            CalcError::UnsupportedMethod("RI-J Hessian requires initialized RiJEngine".into())
        })?;
        let (j_skel, h_j) = rij.compute_coulomb_skeleton_and_hessian(mol, &basis, &p_tot)?;
        if profile {
            eprintln!("[hess_stage] 2e_rij={:.3}s", t_rij0.elapsed().as_secs_f64());
        }
        for x in 0..dim {
            for idx in 0..(n_ao * n_ao) {
                f_skel[x].data[idx] += j_skel[x].data[idx];
            }
        }
        for i in 0..hess.data.len() {
            hess.data[i] += h_j.data[i];
        }
        drop(j_skel);
        drop(h_j);

        if need_exx {
            if tight_scf.use_cosx {
                let cosx = engines.cosx.as_ref().ok_or_else(|| {
                    CalcError::UnsupportedMethod(
                        "COSX Hessian requires initialized target CosxEngine".into(),
                    )
                })?;
                thread_local! {
                    static COSX_BECKE_TLS: RefCell<(BeckeDerivScratch, BeckeWeightDerivs)> =
                        RefCell::new((BeckeDerivScratch::default(), BeckeWeightDerivs::default()));
                }
                let t_cosx0 = std::time::Instant::now();
                let (k_skel, h_k) = cosx.compute_exchange_skeleton_and_hessian(
                    mol,
                    &basis,
                    &p_tot,
                    &ds,
                    c_hf,
                    omega,
                    lr_beta,
                    cosx_thresh,
                    |host, coords, raw_w| {
                        COSX_BECKE_TLS.with(|cell| {
                            let mut slot = cell.borrow_mut();
                            let (ref mut scratch, ref mut out) = *slot;
                            becke_weight_first_and_second_derivs_into(
                                mol, host, coords, raw_w, scratch, out,
                            );
                            CosxWeightDeriv {
                                weight: out.weight,
                                active_atoms: out.active_atoms.clone(),
                                atom_to_compact: out.atom_to_compact.clone(),
                                grad_active: out.grad_active.clone(),
                                hess_active: out.hess_active.clone(),
                            }
                        })
                    },
                );
                if profile {
                    eprintln!("[hess_stage] 2e_cosx={:.3}s", t_cosx0.elapsed().as_secs_f64());
                }
                // compute_exchange_skeleton_and_hessian returns (K_eff^{[x]}, +0.5 * d2/dxdy Tr(P K_eff)).
                // Multiply both by -0.5 for closed-shell RHF/RKS exchange Fock and energy.
                for x in 0..dim {
                    for idx in 0..(n_ao * n_ao) {
                        f_skel[x].data[idx] -= 0.5 * k_skel[x].data[idx];
                    }
                }
                for i in 0..hess.data.len() {
                    hess.data[i] -= 0.5 * h_k.data[i];
                }
                drop(k_skel);
                drop(h_k);
            } else {
                // RI-J Coulomb + Exact-4c Exchange: subtract J(4c) contribution or call eri_4c only for K?
                // Calling eri_4c with zero Coulomb isn't separate, so for RI-J + Exact-4c (rare) compute
                // Exact-4c Exchange-only by taking Exact(J+K) - Exact(J), avoiding any double counting.
                let (jk_skel, h_jk) =
                    eri_4c_skeleton_and_hessian(mol, &basis, &p_tot, c_hf, omega, lr_beta);
                let (j4_skel, h_j4) = eri_4c_skeleton_and_hessian(mol, &basis, &p_tot, 0.0, None, 0.0);
                for x in 0..dim {
                    for idx in 0..(n_ao * n_ao) {
                        f_skel[x].data[idx] += jk_skel[x].data[idx] - j4_skel[x].data[idx];
                    }
                }
                for i in 0..hess.data.len() {
                    hess.data[i] += h_jk.data[i] - h_j4.data[i];
                }
                drop(jk_skel);
                drop(h_jk);
                drop(j4_skel);
                drop(h_j4);
            }
        }
    } else {
        let (jk_skel, h_jk) =
            eri_4c_skeleton_and_hessian(mol, &basis, &p_tot, c_hf, omega, lr_beta);
        for x in 0..dim {
            for idx in 0..(n_ao * n_ao) {
                f_skel[x].data[idx] += jk_skel[x].data[idx];
            }
        }
        for i in 0..hess.data.len() {
            hess.data[i] += h_jk.data[i];
        }
        drop(jk_skel);
        drop(h_jk);
    }

    let t_2e = t2.elapsed().as_secs_f64();
    if profile {
        eprintln!("[hess_stage] 2e={t_2e:.3}s");
    }
    let t3 = std::time::Instant::now();
    // 3. DFT XC skeleton Fock & explicit 2nd derivatives (LDA / GGA / RSH / Meta-GGA + Becke weights).
    let mut xc_gpu_kernels = 0usize;
    let mut xc_gpu_fallbacks = 0usize;
    if let (Some(func), Some(ref g)) = (xc_opt, grid_opt.as_ref()) {
        let (vxc_skel, h_xc, xck, xcfb) = xc_skeleton_fock_and_hessian_with_gpu(
            mol,
            &basis,
            g,
            func,
            &p_tot,
            tight_scf.use_gpu,
        );
        xc_gpu_kernels += xck;
        xc_gpu_fallbacks += xcfb;
        for x in 0..dim {
            for idx in 0..(n_ao * n_ao) {
                f_skel[x].data[idx] += vxc_skel[x].data[idx];
            }
        }
        for i in 0..hess.data.len() {
            hess.data[i] += h_xc.data[i];
        }
        drop(vxc_skel);
        drop(h_xc);
    }

    let t_xc = t3.elapsed().as_secs_f64();
    if profile {
        eprintln!("[hess_stage] xc={t_xc:.3}s");
    }
    let t4 = std::time::Instant::now();
    // 4. Built-in wB97X-D CHG-D2 + optional empirical D3/D4/gCP nuclear Hessians (pure nuclear, zero orbital terms).
    let mut correction_energy = 0.0f64;
    if xc_opt == Some(XcFunctional::Wb97xd) {
        let (e_chg, _) = calchem_dft::wb97xd_chg_d2_energy_and_gradient(&mol.atoms)?;
        correction_energy += e_chg;
        let h_wb = wb97xd_chg_d2_hessian(&mol.atoms)?;
        for i in 0..hess.data.len() {
            hess.data[i] += h_wb.data[i];
        }
    }
    if let Some(corr) = correction_model {
        correction_energy += corr.energy(&mol.atoms, mol.charge as f64)?;
        let h_corr = corr.hessian(&mol.atoms, mol.charge as f64)?;
        for i in 0..hess.data.len() {
            hess.data[i] += h_corr.data[i];
        }
    }

    // 5. Continuum Solvation (C-PCM / COSMO / IEF-PCM / SMD + CDS) skeleton V_RF^{[x]} + explicit 2nd derivs.
    let pcm_res = if let Some(ref solv_opts) = opts.solvation {
        let res = compute_pcm_skeleton_and_hessian(mol, &basis, &p_tot, solv_opts)?;
        for x in 0..dim {
            for idx in 0..(n_ao * n_ao) {
                f_skel[x].data[idx] += res.v_rf_skel[x].data[idx];
            }
        }
        for i in 0..hess.data.len() {
            hess.data[i] += res.hess_solv.data[i];
        }
        Some(res)
    } else {
        None
    };

    let t_pcm = t4.elapsed().as_secs_f64();
    if profile {
        eprintln!("[hess_stage] pcm_disp={t_pcm:.3}s");
    }
    let t5 = std::time::Instant::now();
    // 6. Solve batched CPKS A U^{(x)} = -Q^{(x)} & combine overlap + CPKS contributions.
    let cpks = solve_closed_shell_cpks(CpksInput {
        mol,
        basis: &basis,
        wf: &wf,
        scf_opts: &tight_scf,
        xc: xc_opt,
        grid: grid_opt.as_ref(),
        engines: &engines,
        lr_kernel: pcm_res.as_ref().map(|r| &r.lr_kernel),
        ds,
        f_skel,
        tol: 1.2e-6,
        max_iter: 120,
    })?;

    for i in 0..hess.data.len() {
        hess.data[i] += cpks.hess_cpks_and_overlap.data[i];
    }
    let t_cpks = t5.elapsed().as_secs_f64();
    if profile {
        eprintln!("[hess_stage] cpks={t_cpks:.3}s iters={}", cpks.iterations);
    }
    let t6 = std::time::Instant::now();
    // Enforce exact mathematical symmetry of Hessian H_{xy} = H_{yx}.
    for x in 0..dim {
        for y in (x + 1)..dim {
            let sym = 0.5 * (hess.get(x, y) + hess.get(y, x));
            hess.set(x, y, sym);
            hess.set(y, x, sym);
        }
    }

    // 7. Analytical Atomic Polar Tensor (APT): d mu_q / d R_x.
    // mu_q = sum_A Z_eff(A) R_{A,q} - Tr(P D^{(q)})
    // APT_{qx} = Z_eff(A_x)*delta_{q,axis_x} - Tr(P D^{(q;x)}) + 2*Tr(S_oo^{(x)} D_oo^{(q)}) - 4*sum_{ia} D_{ia}^{(q)} U_{ia}^{(x)}
    let (dip_ao, tr_pd_deriv) = dipole_deriv_explicit(mol, &basis, &p_tot);
    let mut apt = Matrix2D::zeros(3, dim);
    for q in 0..3 {
        let d_oo_q = if cpks.n_occ > 0 {
            let dc = gemm_nn(n_ao, cpks.n_occ, n_ao, &dip_ao[q].data, &cpks.c_occ);
            gemm_tn(n_ao, cpks.n_occ, cpks.n_occ, &cpks.c_occ, &dc)
        } else {
            Vec::new()
        };
        let d_ov_q = if cpks.n_occ > 0 && cpks.n_virt > 0 {
            let dcv = gemm_nn(n_ao, cpks.n_virt, n_ao, &dip_ao[q].data, &cpks.c_virt);
            gemm_tn(n_ao, cpks.n_occ, cpks.n_virt, &cpks.c_occ, &dcv)
        } else {
            Vec::new()
        };

        for atom_idx in 0..n_atoms {
            let z_eff = basis.effective_nuclear_charge(mol, atom_idx);
            for axis in 0..3 {
                let x = atom_idx * 3 + axis;
                let nuc = if axis == q { z_eff } else { 0.0 };
                let ovl = if cpks.n_occ > 0 {
                    2.0 * dot_slice(&cpks.s_oo[x], &d_oo_q)
                } else {
                    0.0
                };
                let resp = if !d_ov_q.is_empty() && !cpks.u_vecs[x].is_empty() {
                    -4.0 * dot_slice(&d_ov_q, &cpks.u_vecs[x])
                } else {
                    0.0
                };
                let val = nuc - tr_pd_deriv[x][q] + ovl + resp;
                apt.set(q, x, val);
            }
        }
    }

    let (eng_k_after, eng_fb_after) = engine_telemetry(&engines);
    let total_gpu_kernels = summary.diagnostics.gpu_kernel_invocations
        + eng_k_after.saturating_sub(eng_k_before)
        + xc_gpu_kernels
        + cpks.gpu_kernel_invocations;
    let total_gpu_fallbacks = summary.diagnostics.gpu_fallback_invocations
        + eng_fb_after.saturating_sub(eng_fb_before)
        + xc_gpu_fallbacks
        + cpks.gpu_fallback_invocations;

    if profile {
        eprintln!(
            "[hess_profile] scf={t_scf:.3}s 1e={t_1e:.3}s 2e={t_2e:.3}s xc={t_xc:.3}s pcm_disp={t_pcm:.3}s cpks={t_cpks:.3}s apt={:.3}s cpks_iters={}",
            t6.elapsed().as_secs_f64(),
            cpks.iterations
        );
    }

    Ok((
        hess,
        apt,
        summary,
        correction_energy,
        cpks.iterations,
        total_gpu_kernels,
        total_gpu_fallbacks,
    ))
}

/// Evaluates full open-shell (UHF/UKS) analytical Cartesian Hessian, APT, equilibrium SCF summary,
/// empirical dispersion/gCP energy, CPKS iteration count, and GPU telemetry.
fn compute_unrestricted_analytic_hessian_with_telemetry(
    mol: &Molecule,
    basis_name: &str,
    method: VibMethod,
    opts: &FreqOptions,
    correction_model: Option<&EmpiricalCorrection>,
) -> Result<(Matrix2D, Matrix2D, ScfSummary, f64, usize, usize, usize), CalcError> {
    let basis = BasisSet::from_name(basis_name, mol)?;
    let xc_opt = method.xc_functional();
    let grid_opt = xc_opt.map(|_| MolecularGrid::build_for_basis(mol, &basis, opts.grid_level));

    let mut tight_scf = opts.scf_options.clone();
    tight_scf.conv_energy = tight_scf.conv_energy.min(1e-11);
    tight_scf.conv_density = tight_scf.conv_density.min(1e-10);
    if tight_scf.max_iter >= 10 && tight_scf.max_iter <= 100 {
        tight_scf.max_iter = 150;
    }

    let (wf, engines, solv_energy_opt) = if let Some(ref solv_opts) = opts.solvation {
        let (solv_res, wf, engines) = run_scrf_unrestricted_solvated_only_with_grid_and_engines(
            mol,
            &basis,
            &tight_scf,
            solv_opts,
            xc_opt,
            grid_opt.as_ref(),
        )?;
        let total_e = solv_res.solvated_energy;
        (wf, engines, Some(total_e))
    } else {
        match xc_opt {
            None => {
                let (wf, engines) = uhf_with_guess_with_engines(mol, &basis, &tight_scf, None)?;
                (wf, engines, None)
            }
            Some(func) => {
                let g = grid_opt.as_ref().expect("grid built for UKS");
                let (wf, engines) =
                    uks_with_grid_and_guess_with_engines(mol, &basis, func, g, &tight_scf, None)?;
                (wf, engines, None)
            }
        }
    };

    let engine_telemetry = |eng: &calchem_scf::ScfReusableEngines| -> (usize, usize) {
        let mut k = 0usize;
        let mut fb = 0usize;
        if let Some(ref r) = eng.rij {
            k += r.gpu_kernel_invocations.load(Ordering::Relaxed);
            fb += r.gpu_fallback_invocations.load(Ordering::Relaxed);
        }
        if let Some(ref c) = eng.cosx {
            k += c.gpu_kernel_invocations();
            fb += c.gpu_fallback_invocations();
        }
        if let Some(ref c) = eng.cosx_coarse {
            k += c.gpu_kernel_invocations();
            fb += c.gpu_fallback_invocations();
        }
        (k, fb)
    };
    let (eng_k_before, eng_fb_before) = engine_telemetry(&engines);

    let mut summary = ScfSummary::from(&wf);
    if let Some(solv_e) = solv_energy_opt {
        summary.total_energy_hartree = solv_e;
    }

    let n_ao = basis.n_ao;
    let n_atoms = mol.atoms.len();
    let dim = 3 * n_atoms;
    let p_alpha = Matrix2D {
        rows: n_ao,
        cols: n_ao,
        data: wf.density_alpha.clone(),
    };
    let p_beta = Matrix2D {
        rows: n_ao,
        cols: n_ao,
        data: wf.density_beta.clone(),
    };
    let p_tot = Matrix2D {
        rows: n_ao,
        cols: n_ao,
        data: wf.total_density(),
    };
    let stride = wf.mo_row_stride().ok_or_else(|| {
        CalcError::InvalidMolecule("UHF/UKS wavefunction MO buffer has inconsistent stride".into())
    })?;
    let pack_w = |coeffs: &[f64], energies: &[f64], n_occ: usize| -> Matrix2D {
        if n_occ == 0 {
            return Matrix2D::zeros(n_ao, n_ao);
        }
        if stride == n_ao {
            energy_weighted_density(coeffs, energies, n_ao, n_occ, 1.0)
        } else {
            let mut full = vec![0.0f64; n_ao * n_ao];
            for mu in 0..n_ao {
                full[mu * n_ao..mu * n_ao + n_occ]
                    .copy_from_slice(&coeffs[mu * stride..mu * stride + n_occ]);
            }
            energy_weighted_density(&full, energies, n_ao, n_occ, 1.0)
        }
    };
    let w_a = pack_w(&wf.mo_coefficients_alpha, &wf.mo_energies_alpha, wf.n_alpha);
    let w_b = pack_w(&wf.mo_coefficients_beta, &wf.mo_energies_beta, wf.n_beta);
    let mut w_tot = Matrix2D::zeros(n_ao, n_ao);
    for i in 0..(n_ao * n_ao) {
        w_tot.data[i] = w_a.data[i] + w_b.data[i];
    }

    // 1. One-electron & nuclear-repulsion skeleton + explicit 2nd derivatives.
    let one_e = one_electron_hessian_and_skeleton(mol, &basis, &p_tot, &w_tot);
    let mut hess = Matrix2D::zeros(dim, dim);
    for i in 0..hess.data.len() {
        hess.data[i] = one_e.hess_h.data[i] + one_e.hess_s.data[i] + one_e.hess_nn.data[i];
    }
    let ds = one_e.ds;
    let mut fa_skel = one_e.dh.clone();
    let mut fb_skel = one_e.dh;

    // 2. Two-electron Coulomb + spin-resolved Exchange skeleton & explicit 2nd derivatives.
    let (c_hf, omega, lr_beta) = match xc_opt {
        None => (1.0, None, 0.0),
        Some(func) => {
            if let Some((a, b, w)) = func.range_separated_params() {
                (a, Some(w), b)
            } else {
                (func.exact_exchange_fraction(), None, 0.0)
            }
        }
    };
    let need_exx = c_hf.abs() >= 1e-15 || (omega.is_some() && lr_beta.abs() >= 1e-15);
    let tight_base = calchem_scf::fock_builder::resolve_tight_base(tight_scf.conv_density);
    let cosx_thresh = (tight_base / c_hf.abs().max(lr_beta.abs()).max(0.05)).max(5e-12);

    if tight_scf.density_fitting {
        let rij = engines.rij.as_ref().ok_or_else(|| {
            CalcError::UnsupportedMethod("RI-J Hessian requires initialized RiJEngine".into())
        })?;
        let (j_skel, h_j) = rij.compute_coulomb_skeleton_and_hessian(mol, &basis, &p_tot)?;
        for x in 0..dim {
            for idx in 0..(n_ao * n_ao) {
                let v = j_skel[x].data[idx];
                fa_skel[x].data[idx] += v;
                fb_skel[x].data[idx] += v;
            }
        }
        for i in 0..hess.data.len() {
            hess.data[i] += h_j.data[i];
        }

        if need_exx {
            if tight_scf.use_cosx {
                let cosx = engines.cosx.as_ref().ok_or_else(|| {
                    CalcError::UnsupportedMethod(
                        "Open-shell COSX Hessian requires initialized target CosxEngine".into(),
                    )
                })?;
                thread_local! {
                    static UKS_COSX_BECKE_TLS: RefCell<(BeckeDerivScratch, BeckeWeightDerivs)> =
                        RefCell::new((BeckeDerivScratch::default(), BeckeWeightDerivs::default()));
                }
                let weight_fn = |host: usize, coords: [f64; 3], raw_w: f64| -> CosxWeightDeriv {
                    UKS_COSX_BECKE_TLS.with(|cell| {
                        let mut slot = cell.borrow_mut();
                        let (ref mut scratch, ref mut out) = *slot;
                        becke_weight_first_and_second_derivs_into(
                            mol, host, coords, raw_w, scratch, out,
                        );
                        CosxWeightDeriv {
                            weight: out.weight,
                            active_atoms: out.active_atoms.clone(),
                            atom_to_compact: out.atom_to_compact.clone(),
                            grad_active: out.grad_active.clone(),
                            hess_active: out.hess_active.clone(),
                        }
                    })
                };
                // For UHF/UKS, E_K = -0.5 * sum_sigma Tr(P_sigma K_eff[P_sigma]), F_K,sigma = -K_eff[P_sigma].
                // compute_exchange_skeleton_and_hessian returns (K_eff^[x][P], +0.5 * d2 Tr(P K_eff[P])).
                let (ka_skel, h_ka) = cosx.compute_exchange_skeleton_and_hessian(
                    mol, &basis, &p_alpha, &ds, c_hf, omega, lr_beta, cosx_thresh, weight_fn,
                );
                let (kb_skel, h_kb) = cosx.compute_exchange_skeleton_and_hessian(
                    mol, &basis, &p_beta, &ds, c_hf, omega, lr_beta, cosx_thresh, weight_fn,
                );
                for x in 0..dim {
                    for idx in 0..(n_ao * n_ao) {
                        fa_skel[x].data[idx] -= ka_skel[x].data[idx];
                        fb_skel[x].data[idx] -= kb_skel[x].data[idx];
                    }
                }
                for i in 0..hess.data.len() {
                    hess.data[i] -= h_ka.data[i] + h_kb.data[i];
                }
            } else {
                let (jka_skel, jkb_skel, h_jk) = eri_4c_skeleton_and_hessian_uhf(
                    mol, &basis, &p_alpha, &p_beta, c_hf, omega, lr_beta,
                );
                let (j4_skel, h_j4) =
                    eri_4c_skeleton_and_hessian(mol, &basis, &p_tot, 0.0, None, 0.0);
                for x in 0..dim {
                    for idx in 0..(n_ao * n_ao) {
                        fa_skel[x].data[idx] += jka_skel[x].data[idx] - j4_skel[x].data[idx];
                        fb_skel[x].data[idx] += jkb_skel[x].data[idx] - j4_skel[x].data[idx];
                    }
                }
                for i in 0..hess.data.len() {
                    hess.data[i] += h_jk.data[i] - h_j4.data[i];
                }
            }
        }
    } else {
        let (jka_skel, jkb_skel, h_jk) = eri_4c_skeleton_and_hessian_uhf(
            mol, &basis, &p_alpha, &p_beta, c_hf, omega, lr_beta,
        );
        for x in 0..dim {
            for idx in 0..(n_ao * n_ao) {
                fa_skel[x].data[idx] += jka_skel[x].data[idx];
                fb_skel[x].data[idx] += jkb_skel[x].data[idx];
            }
        }
        for i in 0..hess.data.len() {
            hess.data[i] += h_jk.data[i];
        }
    }

    // 3. Spin-polarized DFT XC skeleton Fock & explicit 2nd derivatives.
    if let (Some(func), Some(ref g)) = (xc_opt, grid_opt.as_ref()) {
        let (va_xc, vb_xc, h_xc) =
            xc_skeleton_fock_and_hessian_uks(mol, &basis, g, func, &p_alpha, &p_beta);
        for x in 0..dim {
            for idx in 0..(n_ao * n_ao) {
                fa_skel[x].data[idx] += va_xc[x].data[idx];
                fb_skel[x].data[idx] += vb_xc[x].data[idx];
            }
        }
        for i in 0..hess.data.len() {
            hess.data[i] += h_xc.data[i];
        }
    }

    // 4. Built-in wB97X-D CHG-D2 + optional empirical D3/D4/gCP nuclear Hessians.
    let mut correction_energy = 0.0f64;
    if xc_opt == Some(XcFunctional::Wb97xd) {
        let (e_chg, _) = calchem_dft::wb97xd_chg_d2_energy_and_gradient(&mol.atoms)?;
        correction_energy += e_chg;
        let h_wb = wb97xd_chg_d2_hessian(&mol.atoms)?;
        for i in 0..hess.data.len() {
            hess.data[i] += h_wb.data[i];
        }
    }
    if let Some(corr) = correction_model {
        correction_energy += corr.energy(&mol.atoms, mol.charge as f64)?;
        let h_corr = corr.hessian(&mol.atoms, mol.charge as f64)?;
        for i in 0..hess.data.len() {
            hess.data[i] += h_corr.data[i];
        }
    }

    // 5. Continuum Solvation (C-PCM / COSMO / IEF-PCM / SMD + CDS).
    let pcm_res = if let Some(ref solv_opts) = opts.solvation {
        let res = compute_pcm_skeleton_and_hessian(mol, &basis, &p_tot, solv_opts)?;
        for x in 0..dim {
            for idx in 0..(n_ao * n_ao) {
                let v = res.v_rf_skel[x].data[idx];
                fa_skel[x].data[idx] += v;
                fb_skel[x].data[idx] += v;
            }
        }
        for i in 0..hess.data.len() {
            hess.data[i] += res.hess_solv.data[i];
        }
        Some(res)
    } else {
        None
    };

    // 6. Solve open-shell batched CPKS in joint (alpha-ov + beta-ov) space.
    let cpks = solve_unrestricted_cpks(UksCpksInput {
        mol,
        basis: &basis,
        wf: &wf,
        scf_opts: &tight_scf,
        xc: xc_opt,
        grid: grid_opt.as_ref(),
        engines: &engines,
        lr_kernel: pcm_res.as_ref().map(|r| &r.lr_kernel),
        ds,
        fa_skel,
        fb_skel,
        tol: 1.2e-6,
        max_iter: 120,
    })?;

    for i in 0..hess.data.len() {
        hess.data[i] += cpks.hess_cpks_and_overlap.data[i];
    }

    for x in 0..dim {
        for y in (x + 1)..dim {
            let sym = 0.5 * (hess.get(x, y) + hess.get(y, x));
            hess.set(x, y, sym);
            hess.set(y, x, sym);
        }
    }

    // 7. Analytical APT for open-shell:
    // APT_{qx} = Z_eff(A_x) delta_{q,axis_x} - Tr(P_tot D^{(q;x)})
    //          + sum_sigma [Tr(S_{oo,sigma}^x D_{oo,sigma}^q) - 2 dot(D_{ov,sigma}^q, U_sigma^x)]
    let (dip_ao, tr_pd_deriv) = dipole_deriv_explicit(mol, &basis, &p_tot);
    let mut apt = Matrix2D::zeros(3, dim);
    for q in 0..3 {
        let proj_oo_q = |c_occ: &[f64], n_occ: usize| -> Vec<f64> {
            if n_occ == 0 {
                return Vec::new();
            }
            let dc = gemm_nn(n_ao, n_occ, n_ao, &dip_ao[q].data, c_occ);
            gemm_tn(n_ao, n_occ, n_occ, c_occ, &dc)
        };
        let proj_ov_q = |c_occ: &[f64], c_virt: &[f64], n_occ: usize, n_virt: usize| -> Vec<f64> {
            if n_occ == 0 || n_virt == 0 {
                return Vec::new();
            }
            let dcv = gemm_nn(n_ao, n_virt, n_ao, &dip_ao[q].data, c_virt);
            gemm_tn(n_ao, n_occ, n_virt, c_occ, &dcv)
        };
        let doo_a = proj_oo_q(&cpks.c_occ_a, cpks.n_alpha);
        let doo_b = proj_oo_q(&cpks.c_occ_b, cpks.n_beta);
        let dov_a = proj_ov_q(&cpks.c_occ_a, &cpks.c_virt_a, cpks.n_alpha, cpks.n_virt_alpha);
        let dov_b = proj_ov_q(&cpks.c_occ_b, &cpks.c_virt_b, cpks.n_beta, cpks.n_virt_beta);

        for atom_idx in 0..n_atoms {
            let z_eff = basis.effective_nuclear_charge(mol, atom_idx);
            for axis in 0..3 {
                let x = atom_idx * 3 + axis;
                let nuc = if axis == q { z_eff } else { 0.0 };
                let mut ovl = 0.0;
                if cpks.n_alpha > 0 {
                    ovl += dot_slice(&cpks.s_oo_a[x], &doo_a);
                }
                if cpks.n_beta > 0 {
                    ovl += dot_slice(&cpks.s_oo_b[x], &doo_b);
                }
                let mut resp = 0.0;
                if !dov_a.is_empty() && !cpks.ua_vecs[x].is_empty() {
                    resp -= 2.0 * dot_slice(&dov_a, &cpks.ua_vecs[x]);
                }
                if !dov_b.is_empty() && !cpks.ub_vecs[x].is_empty() {
                    resp -= 2.0 * dot_slice(&dov_b, &cpks.ub_vecs[x]);
                }
                apt.set(q, x, nuc - tr_pd_deriv[x][q] + ovl + resp);
            }
        }
    }

    let (eng_k_after, eng_fb_after) = engine_telemetry(&engines);
    let total_gpu_kernels = summary.diagnostics.gpu_kernel_invocations
        + eng_k_after.saturating_sub(eng_k_before)
        + cpks.gpu_kernel_invocations;
    let total_gpu_fallbacks = summary.diagnostics.gpu_fallback_invocations
        + eng_fb_after.saturating_sub(eng_fb_before)
        + cpks.gpu_fallback_invocations;

    Ok((
        hess,
        apt,
        summary,
        correction_energy,
        cpks.iterations,
        total_gpu_kernels,
        total_gpu_fallbacks,
    ))
}
