//! Open-shell UHF/UKS Electron Paramagnetic Resonance (EPR) driver:
//! - Hyperfine coupling tensors $A$ (Fermi contact + exact traceless 1e spin-dipolar EFG).
//! - Electronic $g$-tensor: relativistic mass correction $\Delta g^{\text{RMC}}$, 1e diamagnetic
//!   gauge correction $\Delta g^{\text{GC}}$, and paramagnetic orbital-Zeeman / spin-orbit coupling
//!   $\Delta g^{\text{OZ/SOC}}$ via decoupled open-shell ($\alpha$/$\beta$) antisymmetric CPKS
//!   coupled to exact Breit-Pauli `SOMF(1X)` integrals.
//!
//! Reference:
//! - F. Neese, *J. Chem. Phys.* **2001**, *115*, 11080.
//! - F. Neese, *J. Chem. Phys.* **2005**, *122*, 034107.

use calchem_basis::BasisSet;
use calchem_dft::{GridLevel, MolecularGrid};
use calchem_int::{
    compute_angular_momentum_ao, compute_k_antisym_ao, compute_somf_spin_orbit_ao_with_gpu,
    CosxEngine, DirectFockEngine,
};
use calchem_model::{CalcError, Molecule, ScfOptions, ScfSummary, UhfWavefunction};
use calchem_prop::epr::{
    build_g_tensor_result, center_of_nuclear_charge, compute_delta_g_gc_1e_ppm,
    compute_delta_g_rmc_ppm, compute_hyperfine_couplings, EprResult,
};
use calchem_scf::{
    uhf_with_guess_with_engines, uks_with_grid_and_guess_with_engines, ScfReusableEngines,
};
use calchem_tensor::Matrix2D;

use crate::cpks::gemm_nn;
use crate::hessian::VibMethod;

/// Output of a complete EPR $g$-tensor and hyperfine $A$-tensor calculation.
#[derive(Debug, Clone)]
pub struct EprOutput {
    pub epr: EprResult,
    pub scf_summary: ScfSummary,
    pub gpu_kernel_invocations: usize,
    pub gpu_fallback_invocations: usize,
}

#[inline]
fn mat_transpose(rows: usize, cols: usize, a: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0f64; rows * cols];
    for i in 0..rows {
        for j in 0..cols {
            out[j * rows + i] = a[i * cols + j];
        }
    }
    out
}

/// Evaluates `C_l^T * M * C_r` where `C_l` is `(n_ao, nl)`, `M` is `(n_ao, n_ao)`, `C_r` is `(n_ao, nr)`.
#[inline]
fn project_mo(
    n_ao: usize,
    nl: usize,
    nr: usize,
    c_l_t: &[f64],
    m: &[f64],
    c_r: &[f64],
) -> Vec<f64> {
    let m_cr = gemm_nn(n_ao, nr, n_ao, m, c_r);
    gemm_nn(nl, nr, n_ao, c_l_t, &m_cr)
}

/// Solves the 3-RHS purely-imaginary antisymmetric magnetic CPKS equation for a single spin
/// channel `sigma` (`alpha` or `beta`):
///
/// $$( \varepsilon_a - \varepsilon_i ) U^{(B_p)}_{ai} - c_X \left( C_{\text{virt}}^T K_{\text{antisym}}[\Delta P_p] C_{\text{occ}} \right)_{ai} = -L^{\text{real}}_{p, ai}$$
///
/// where $\Delta P_p = C_{\text{virt}} U_p C_{\text{occ}}^T - C_{\text{occ}} U_p^T C_{\text{virt}}^T$
/// is real antisymmetric. Note that for pure functionals ($c_X = 0$), the equation is closed-form
/// in a single uncoupled pass. For hybrids/UHF ($c_X > 0$), uses preconditioned fixed-point / DIIS
/// iteration matching `nmr.rs`.
#[allow(clippy::too_many_arguments)]
fn solve_spin_magnetic_cpks(
    n_ao: usize,
    n_occ: usize,
    n_virt: usize,
    c_occ: &[f64],
    c_virt: &[f64],
    e_occ: &[f64],
    e_virt: &[f64],
    l_ao: &[Matrix2D; 3],
    cx: f64,
    basis: &BasisSet,
    cosx_gpu: Option<&CosxEngine>,
    direct_gpu: Option<&DirectFockEngine>,
    tol: f64,
    max_iter: usize,
) -> Result<([Vec<f64>; 3], usize, f64), CalcError> {
    let n_ov = n_occ * n_virt;
    if n_ov == 0 {
        return Ok(([Vec::new(), Vec::new(), Vec::new()], 0, 0.0));
    }

    let c_occ_t = mat_transpose(n_ao, n_occ, c_occ);
    let c_virt_t = mat_transpose(n_ao, n_virt, c_virt);

    let mut rhs: [Vec<f64>; 3] = [vec![0.0; n_ov], vec![0.0; n_ov], vec![0.0; n_ov]];
    let mut denom = vec![0.0f64; n_ov];
    for a in 0..n_virt {
        for i in 0..n_occ {
            denom[a * n_occ + i] = e_virt[a] - e_occ[i];
        }
    }
    for p in 0..3 {
        let l_ai = project_mo(n_ao, n_virt, n_occ, &c_virt_t, &l_ao[p].data, c_occ);
        for idx in 0..n_ov {
            rhs[p][idx] = -l_ai[idx];
        }
    }

    // Initial uncoupled solution: U_{ai} = rhs_{ai} / (e_a - e_i)
    let mut u_vecs: [Vec<f64>; 3] = [vec![0.0; n_ov], vec![0.0; n_ov], vec![0.0; n_ov]];
    for p in 0..3 {
        for idx in 0..n_ov {
            let d = denom[idx];
            if d.abs() > 1e-10 {
                u_vecs[p][idx] = rhs[p][idx] / d;
            }
        }
    }

    if cx.abs() < 1e-15 {
        return Ok((u_vecs, 1, 0.0));
    }

    // Coupled-perturbed iterations with simple damped DIIS acceleration
    let max_diis = 6usize;
    let mut hist_u: Vec<Vec<f64>> = Vec::with_capacity(max_diis);
    let mut hist_r: Vec<Vec<f64>> = Vec::with_capacity(max_diis);
    let mut last_res = 0.0f64;
    let mut iters = 0usize;

    for iter in 1..=max_iter {
        iters = iter;
        let mut max_r = 0.0f64;
        let mut next_u: [Vec<f64>; 3] = [vec![0.0; n_ov], vec![0.0; n_ov], vec![0.0; n_ov]];
        let mut res_all = Vec::with_capacity(3 * n_ov);

        // Build antisymmetric AO density perturbations Delta P_p for p = 0,1,2
        let mut dp_mats = [
            Matrix2D::zeros(n_ao, n_ao),
            Matrix2D::zeros(n_ao, n_ao),
            Matrix2D::zeros(n_ao, n_ao),
        ];
        for p in 0..3 {
            let u_t = mat_transpose(n_virt, n_occ, &u_vecs[p]);
            let cv_u = gemm_nn(n_ao, n_occ, n_virt, c_virt, &u_vecs[p]);
            let term1 = gemm_nn(n_ao, n_ao, n_occ, &cv_u, &c_occ_t);
            let co_ut = gemm_nn(n_ao, n_virt, n_occ, c_occ, &u_t);
            let term2 = gemm_nn(n_ao, n_ao, n_virt, &co_ut, &c_virt_t);
            for k in 0..n_ao * n_ao {
                dp_mats[p].data[k] = term1[k] - term2[k];
            }
        }

        // Evaluate antisymmetric exact exchange K_antisym[Delta P_p] in ONE GPU batch!
        let k_mats: Vec<Matrix2D> = if let Some(cosx) = cosx_gpu {
            let p_refs: Vec<&[f64]> = dp_mats.iter().map(|p| p.data.as_slice()).collect();
            let anti_flags = [true; 3];
            cosx.build_k_batch_general(&p_refs, &anti_flags, None, 1e-10)
                .into_iter()
                .map(|data| Matrix2D { rows: n_ao, cols: n_ao, data })
                .collect()
        } else if let Some(df) = direct_gpu {
            let (_, _, ka) = df.build_tddft_response_batch(
                basis,
                &[],
                &dp_mats,
                false,
                true,
                None,
                1e-11,
            );
            ka
        } else {
            vec![
                compute_k_antisym_ao(basis, &dp_mats[0], None, 1e-11),
                compute_k_antisym_ao(basis, &dp_mats[1], None, 1e-11),
                compute_k_antisym_ao(basis, &dp_mats[2], None, 1e-11),
            ]
        };

        for p in 0..3 {
            let k_ai = project_mo(n_ao, n_virt, n_occ, &c_virt_t, &k_mats[p].data, c_occ);
            for idx in 0..n_ov {
                let target = rhs[p][idx] + cx * k_ai[idx];
                let d = denom[idx];
                let r_val = target - d * u_vecs[p][idx];
                let step = if d.abs() > 1e-10 { r_val / d } else { 0.0 };
                let u_new = u_vecs[p][idx] + step;
                next_u[p][idx] = u_new;
                res_all.push(step);
                if step.abs() > max_r {
                    max_r = step.abs();
                }
            }
        }

        last_res = max_r;
        if max_r < tol {
            u_vecs = next_u;
            break;
        }

        let mut flat_u = Vec::with_capacity(3 * n_ov);
        for u in &next_u {
            flat_u.extend_from_slice(u);
        }
        hist_u.push(flat_u);
        hist_r.push(res_all);
        if hist_u.len() > max_diis {
            hist_u.remove(0);
            hist_r.remove(0);
        }

        if hist_u.len() >= 2 {
            let m = hist_u.len();
            let mut b = Matrix2D::zeros(m + 1, m + 1);
            for a in 0..m {
                for c in a..m {
                    let dot: f64 = hist_r[a].iter().zip(&hist_r[c]).map(|(x, y)| x * y).sum();
                    b.set(a, c, dot);
                    b.set(c, a, dot);
                }
                b.set(a, m, -1.0);
                b.set(m, a, -1.0);
            }
            let mut rhs_b = vec![0.0f64; m + 1];
            rhs_b[m] = -1.0;
            if let Ok(coeffs) = calchem_tensor::solve_linear_system(&b, &rhs_b) {
                for p in 0..3 {
                    let off = p * n_ov;
                    for idx in 0..n_ov {
                        let mut acc = 0.0;
                        for j in 0..m {
                            acc += coeffs[j] * hist_u[j][off + idx];
                        }
                        u_vecs[p][idx] = acc;
                    }
                }
            } else {
                u_vecs = next_u;
            }
        } else {
            u_vecs = next_u;
        }
    }

    Ok((u_vecs, iters, last_res))
}

/// Computes EPR $g$-tensor and hyperfine coupling tensors $A$ from an already-converged
/// unrestricted wavefunction `wfn`.
#[allow(clippy::too_many_arguments)]
pub fn compute_epr_from_wfn(
    mol: &Molecule,
    basis: &BasisSet,
    wfn: &UhfWavefunction,
    method: VibMethod,
    engines: &ScfReusableEngines,
    tol: f64,
    max_iter: usize,
) -> Result<EprOutput, CalcError> {
    let use_gpu = wfn.diagnostics.gpu_kernel_invocations > 0 || engines.cosx.is_some();
    compute_epr_from_wfn_with_gpu(mol, basis, wfn, method, engines, use_gpu, tol, max_iter)
}

/// Computes EPR $g$-tensor and hyperfine coupling tensors $A$ with explicit GPU acceleration control.
#[allow(clippy::too_many_arguments)]
pub fn compute_epr_from_wfn_with_gpu(
    mol: &Molecule,
    basis: &BasisSet,
    wfn: &UhfWavefunction,
    method: VibMethod,
    engines: &ScfReusableEngines,
    use_gpu: bool,
    tol: f64,
    max_iter: usize,
) -> Result<EprOutput, CalcError> {
    if mol.multiplicity < 2 {
        return Err(CalcError::UnsupportedMethod(format!(
            "--task epr requires an open-shell system (multiplicity >= 2); got multiplicity = {}",
            mol.multiplicity
        )));
    }
    let spin_s = 0.5 * ((mol.multiplicity - 1) as f64);
    let n_ao = basis.n_ao;
    let n_mo = wfn.n_mo();
    let Some(stride) = wfn.mo_row_stride() else {
        return Err(CalcError::InvalidMolecule(
            "Inconsistent MO coefficient dimensions in UhfWavefunction for EPR".into(),
        ));
    };

    let p_spin = Matrix2D {
        rows: n_ao,
        cols: n_ao,
        data: wfn
            .density_alpha
            .iter()
            .zip(&wfn.density_beta)
            .map(|(a, b)| a - b)
            .collect(),
    };
    let p_tot = Matrix2D {
        rows: n_ao,
        cols: n_ao,
        data: wfn.total_density(),
    };

    // 1. Hyperfine coupling tensors A (FC + SD) in MHz & Gauss
    let hyperfine_couplings = compute_hyperfine_couplings(mol, basis, &p_spin, spin_s)?;

    // 2. Relativistic mass correction & diamagnetic gauge correction (1e)
    let gauge_origin = center_of_nuclear_charge(mol);
    let rmc_ppm = compute_delta_g_rmc_ppm(basis, &p_spin, spin_s);
    let gc_ppm = compute_delta_g_gc_1e_ppm(mol, basis, &p_spin, spin_s, gauge_origin);

    // 3. Exact Breit-Pauli SOMF(1X) spin-orbit mean-field operator & orbital angular momentum
    let (f_somf, somf_k, somf_fb) = compute_somf_spin_orbit_ao_with_gpu(mol, basis, &p_tot, use_gpu);
    let l_ao = compute_angular_momentum_ao(basis, gauge_origin);

    let cx = match method {
        VibMethod::Uhf | VibMethod::Rhf => 1.0,
        VibMethod::Uks(xc) | VibMethod::Rks(xc) => xc.exact_exchange_fraction(),
    };

    let mut oz_soc_ppm = [[0.0f64; 3]; 3];
    let mut cpks_iters = 0usize;
    let mut cpks_max_res = 0.0f64;

    let cosx_gpu = if use_gpu { engines.cosx.as_deref() } else { None };
    let direct_gpu = if cx.abs() >= 1e-15 && use_gpu && cosx_gpu.is_none() {
        Some(DirectFockEngine::new_with_gpu(basis, 1e-11, true))
    } else {
        None
    };

    for (eta_sigma, n_occ, c_full, e_full) in [
        (1.0_f64, wfn.n_alpha, &wfn.mo_coefficients_alpha, &wfn.mo_energies_alpha),
        (-1.0_f64, wfn.n_beta, &wfn.mo_coefficients_beta, &wfn.mo_energies_beta),
    ] {
        let n_virt = n_mo.saturating_sub(n_occ);
        if n_occ == 0 || n_virt == 0 {
            continue;
        }
        let mut c_occ = vec![0.0f64; n_ao * n_occ];
        let mut c_virt = vec![0.0f64; n_ao * n_virt];
        for mu in 0..n_ao {
            let row = &c_full[mu * stride..mu * stride + n_mo];
            for i in 0..n_occ {
                c_occ[mu * n_occ + i] = row[i];
            }
            for a in 0..n_virt {
                c_virt[mu * n_virt + a] = row[n_occ + a];
            }
        }
        let c_occ_t = mat_transpose(n_ao, n_occ, &c_occ);
        let e_occ = &e_full[..n_occ];
        let e_virt = &e_full[n_occ..n_mo];

        let (u_vecs, iters, res) = solve_spin_magnetic_cpks(
            n_ao,
            n_occ,
            n_virt,
            &c_occ,
            &c_virt,
            e_occ,
            e_virt,
            &l_ao,
            cx,
            basis,
            cosx_gpu,
            direct_gpu.as_ref(),
            tol,
            max_iter,
        )?;
        cpks_iters = cpks_iters.max(iters);
        cpks_max_res = cpks_max_res.max(res);

        // Project SOMF operator F_q into (occ, virt) block: f_ia (n_occ x n_virt)
        let mut f_ia = Vec::with_capacity(3);
        for q in 0..3 {
            f_ia.push(project_mo(n_ao, n_occ, n_virt, &c_occ_t, &f_somf[q].data, &c_virt));
        }

        // Delta g^{OZ/SOC}_{pq} = -(eta_sigma / S) * sum_{i,a} U^{(B_p)}_{ai} * F^{SOMF}_{q, ia}
        let pref = -(eta_sigma / spin_s) * 1.0e6;
        for p in 0..3 {
            for q in 0..3 {
                let mut dot = 0.0f64;
                for i in 0..n_occ {
                    for a in 0..n_virt {
                        dot += u_vecs[p][a * n_occ + i] * f_ia[q][i * n_virt + a];
                    }
                }
                oz_soc_ppm[p][q] += pref * dot;
            }
        }
    }

    let g_tensor = build_g_tensor_result(gauge_origin, rmc_ppm, gc_ppm, oz_soc_ppm);
    let (df_k, df_fb) = direct_gpu.as_ref().map_or((0, 0), |df| df.gpu_telemetry());
    let gpu_kernels = wfn.diagnostics.gpu_kernel_invocations + somf_k + df_k;
    let gpu_fallbacks = wfn.diagnostics.gpu_fallback_invocations + somf_fb + df_fb;

    let method_name = match method {
        VibMethod::Uhf | VibMethod::Rhf => "UHF".to_string(),
        VibMethod::Uks(xc) | VibMethod::Rks(xc) => format!("UKS/{:?}", xc),
    };

    Ok(EprOutput {
        epr: EprResult {
            method: method_name,
            basis: basis.name.clone(),
            multiplicity: mol.multiplicity,
            spin_s,
            s_squared: wfn.s_squared,
            g_tensor,
            hyperfine_couplings,
            cpks_iterations: cpks_iters,
            cpks_max_residual_inf: cpks_max_res,
            gpu_kernel_invocations: gpu_kernels,
            gpu_fallback_invocations: gpu_fallbacks,
        },
        scf_summary: ScfSummary::from(wfn),
        gpu_kernel_invocations: gpu_kernels,
        gpu_fallback_invocations: gpu_fallbacks,
    })
}

/// Runs an open-shell UHF/UKS SCF calculation followed by EPR $g$-tensor and hyperfine
/// $A$-tensor evaluation. Rejects closed-shell (`multiplicity == 1`) before SCF.
pub fn compute_epr(
    mol: &Molecule,
    basis: &BasisSet,
    method: VibMethod,
    scf_opts: &ScfOptions,
    grid_level: GridLevel,
) -> Result<EprOutput, CalcError> {
    if mol.multiplicity < 2 {
        return Err(CalcError::UnsupportedMethod(format!(
            "--task epr requires an open-shell system (multiplicity >= 2); got multiplicity = {}",
            mol.multiplicity
        )));
    }
    let mut tight = scf_opts.clone();
    tight.conv_energy = tight.conv_energy.min(1e-10);
    tight.conv_density = tight.conv_density.min(1e-9);
    if tight.max_iter < 150 {
        tight.max_iter = 150;
    }

    let (wfn, engines) = match method {
        VibMethod::Uhf | VibMethod::Rhf => {
            uhf_with_guess_with_engines(mol, basis, &tight, None)?
        }
        VibMethod::Uks(xc) | VibMethod::Rks(xc) => {
            let grid = MolecularGrid::build_for_basis(mol, basis, grid_level);
            uks_with_grid_and_guess_with_engines(mol, basis, xc, &grid, &tight, None)?
        }
    };
    if !wfn.converged {
        return Err(CalcError::NotConverged {
            iterations: wfn.iterations,
            delta_e: 0.0,
            rms_d: 0.0,
        });
    }
    compute_epr_from_wfn_with_gpu(mol, basis, &wfn, method, &engines, scf_opts.use_gpu, 1e-8, 60)
}

#[cfg(test)]
mod tests {
    use super::*;
    use calchem_dft::XcFunctional;
    use calchem_model::Atom;

    fn rotate_mol(mol: &Molecule, r: [[f64; 3]; 3]) -> Molecule {
        let atoms = mol
            .atoms
            .iter()
            .map(|a| {
                let p = a.position_bohr;
                let pr = [
                    r[0][0] * p[0] + r[0][1] * p[1] + r[0][2] * p[2],
                    r[1][0] * p[0] + r[1][1] * p[1] + r[1][2] * p[2],
                    r[2][0] * p[0] + r[2][1] * p[1] + r[2][2] * p[2],
                ];
                Atom::from_bohr(&a.symbol, pr).unwrap()
            })
            .collect();
        Molecule::new(atoms, mol.charge, mol.multiplicity)
    }

    fn rot_mat(a: f64, b: f64, g: f64) -> [[f64; 3]; 3] {
        let (sa, ca) = a.sin_cos();
        let (sb, cb) = b.sin_cos();
        let (sg, cg) = g.sin_cos();
        [
            [ca * cb * cg - sa * sg, -ca * cb * sg - sa * cg, ca * sb],
            [sa * cb * cg + ca * sg, -sa * cb * sg + ca * cg, sa * sb],
            [-sb * cg, sb * sg, cb],
        ]
    }

    #[test]
    fn test_epr_rejects_closed_shell_before_scf() {
        let h2o = Molecule::new(
            vec![
                Atom::from_angstrom("O", [0.0, 0.0, 0.0]).unwrap(),
                Atom::from_angstrom("H", [0.0, 0.757, -0.586]).unwrap(),
                Atom::from_angstrom("H", [0.0, -0.757, -0.586]).unwrap(),
            ],
            0,
            1,
        );
        let bs = BasisSet::from_name("sto-3g", &h2o).unwrap();
        let res = compute_epr(&h2o, &bs, VibMethod::Uks(XcFunctional::B3lyp), &ScfOptions::default(), GridLevel::Fine);
        assert!(res.is_err());
    }

    #[test]
    fn test_epr_rotational_invariance_ch3_radical() {
        let ch3 = Molecule::new(
            vec![
                Atom::from_angstrom("C", [0.0, 0.0, 0.0]).unwrap(),
                Atom::from_angstrom("H", [1.079, 0.0, 0.0]).unwrap(),
                Atom::from_angstrom("H", [-0.5395, 0.93444, 0.0]).unwrap(),
                Atom::from_angstrom("H", [-0.5395, -0.93444, 0.0]).unwrap(),
            ],
            0,
            2,
        );
        let mut opts = ScfOptions::default();
        opts.spherical = true;
        let bs1 = BasisSet::from_name("def2-svp", &ch3).unwrap();
        let r1 = compute_epr(&ch3, &bs1, VibMethod::Uks(XcFunctional::Pbe), &opts, GridLevel::Fine).unwrap();

        let ch3_rot = rotate_mol(&ch3, rot_mat(0.61, 1.07, -0.83));
        let bs2 = BasisSet::from_name("def2-svp", &ch3_rot).unwrap();
        let r2 = compute_epr(&ch3_rot, &bs2, VibMethod::Uks(XcFunctional::Pbe), &opts, GridLevel::Fine).unwrap();

        for k in 0..3 {
            let dg_err = (r1.epr.g_tensor.delta_g_principal_ppm[k] - r2.epr.g_tensor.delta_g_principal_ppm[k]).abs();
            assert!(
                dg_err < 1.0e-1,
                "EPR delta_g principal[{k}] rotational diff = {dg_err:.3e} ppm"
            );
        }
        for (a1, a2) in r1.epr.hyperfine_couplings.iter().zip(&r2.epr.hyperfine_couplings) {
            for k in 0..3 {
                let da = (a1.principal_mhz[k] - a2.principal_mhz[k]).abs();
                assert!(da < 1.0e-2, "EPR A principal rotational diff = {da:.3e} MHz on {}", a1.symbol);
            }
        }
    }
}
