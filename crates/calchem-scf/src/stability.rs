//! Open-shell UHF and UKS internal wavefunction stability analysis
//! (Seeger & Pople, *J. Chem. Phys.* **66**, 3045, 1977).
//!
//! Evaluates the lowest eigenvalue of the real orbital-rotation Hessian `(A + B)` in the
//! `(alpha_ov, beta_ov)` space. A negative eigenvalue (`lambda_min < -1e-5 Eh`) certifies an
//! internal UHF/UKS instability (a lower-energy broken-symmetry solution exists along the
//! returned rotation eigenvector).

use crate::fock_builder::UksFockBuilder;
use calchem_basis::BasisSet;
use calchem_dft::{GridLevel, MolecularGrid, UksVxcEngine, XcFunctional};
use calchem_model::{CalcError, Molecule, ScfOptions, UhfWavefunction};
use calchem_tensor::{eigh_sym, Matrix2D};

/// Result of a UHF/UKS internal stability check.
#[derive(Debug, Clone)]
pub struct StabilityResult {
    /// `true` when the lowest `(A + B)` eigenvalue is `> -1e-5` Hartree.
    pub is_stable: bool,
    /// Lowest eigenvalue of the real orbital-rotation Hessian `(A + B)` (Hartree).
    pub lowest_eigenvalue: f64,
    /// Number of orbital-rotation parameters `n_alpha * n_virt_a + n_beta * n_virt_b`.
    pub n_rotations: usize,
    /// Number of Davidson iterations used (`1` when solved via dense `eigh_sym`).
    pub iterations: usize,
    /// Whether the eigensolver converged within tolerance.
    pub converged: bool,
    /// Normalized lowest eigenvector `[alpha_ov..., beta_ov...]` (can be used to perturb orbitals).
    pub lowest_eigenvector: Vec<f64>,
}

struct SpinLayout {
    n_ao: usize,
    n_alpha: usize,
    n_beta: usize,
    n_va: usize,
    n_vb: usize,
    n_ova: usize,
    n_ov: usize,
}

impl SpinLayout {
    fn from_wf(wf: &UhfWavefunction) -> Result<Self, CalcError> {
        let n_ao = wf.n_ao;
        let n_mo = wf.mo_energies_alpha.len();
        if n_mo == 0 || wf.mo_energies_beta.len() != n_mo {
            return Err(CalcError::InvalidMolecule(
                "Invalid UHF/UKS wavefunction MO dimensions for stability analysis".into(),
            ));
        }
        let n_alpha = wf.n_alpha;
        let n_beta = wf.n_beta;
        let n_va = n_mo.saturating_sub(n_alpha);
        let n_vb = n_mo.saturating_sub(n_beta);
        let n_ova = n_alpha * n_va;
        let n_ov = n_ova + n_beta * n_vb;
        Ok(Self {
            n_ao,
            n_alpha,
            n_beta,
            n_va,
            n_vb,
            n_ova,
            n_ov,
        })
    }

    fn diagonal(&self, wf: &UhfWavefunction) -> Vec<f64> {
        let mut diag = Vec::with_capacity(self.n_ov);
        for i in 0..self.n_alpha {
            for a in 0..self.n_va {
                diag.push(wf.mo_energies_alpha[self.n_alpha + a] - wf.mo_energies_alpha[i]);
            }
        }
        for i in 0..self.n_beta {
            for a in 0..self.n_vb {
                diag.push(wf.mo_energies_beta[self.n_beta + a] - wf.mo_energies_beta[i]);
            }
        }
        diag
    }

    /// Builds symmetric first-order AO transition densities `dP^sigma = C_v x C_o^T + C_o x^T C_v^T`.
    fn build_trial_densities(&self, wf: &UhfWavefunction, x: &[f64]) -> (Matrix2D, Matrix2D) {
        let n = self.n_ao;
        let mut dpa = Matrix2D::zeros(n, n);
        let mut dpb = Matrix2D::zeros(n, n);

        // Alpha block
        for i in 0..self.n_alpha {
            for a in 0..self.n_va {
                let x_ia = x[i * self.n_va + a];
                if x_ia.abs() < 1e-16 {
                    continue;
                }
                let col_a = self.n_alpha + a;
                for mu in 0..n {
                    let c_mu_a = wf.mo_coefficients_alpha[mu * n + col_a];
                    let c_mu_i = wf.mo_coefficients_alpha[mu * n + i];
                    for nu in 0..=mu {
                        let val = x_ia
                            * (c_mu_a * wf.mo_coefficients_alpha[nu * n + i]
                                + c_mu_i * wf.mo_coefficients_alpha[nu * n + col_a]);
                        dpa.data[mu * n + nu] += val;
                        if mu != nu {
                            dpa.data[nu * n + mu] += val;
                        }
                    }
                }
            }
        }

        // Beta block
        for i in 0..self.n_beta {
            for a in 0..self.n_vb {
                let x_ia = x[self.n_ova + i * self.n_vb + a];
                if x_ia.abs() < 1e-16 {
                    continue;
                }
                let col_a = self.n_beta + a;
                for mu in 0..n {
                    let c_mu_a = wf.mo_coefficients_beta[mu * n + col_a];
                    let c_mu_i = wf.mo_coefficients_beta[mu * n + i];
                    for nu in 0..=mu {
                        let val = x_ia
                            * (c_mu_a * wf.mo_coefficients_beta[nu * n + i]
                                + c_mu_i * wf.mo_coefficients_beta[nu * n + col_a]);
                        dpb.data[mu * n + nu] += val;
                        if mu != nu {
                            dpb.data[nu * n + mu] += val;
                        }
                    }
                }
            }
        }
        (dpa, dpb)
    }

    /// Projects AO response matrices `(dGa, dGb)` into MO `(alpha_ov, beta_ov)` and adds orbital-energy diagonal.
    fn project_response(
        &self,
        wf: &UhfWavefunction,
        x: &[f64],
        dga: &Matrix2D,
        dgb: &Matrix2D,
    ) -> Vec<f64> {
        let n = self.n_ao;
        let mut y = vec![0.0; self.n_ov];

        // Alpha: y_{ia} = (eps_a - eps_i) x_{ia} + (C_a^T dGa C_i)_{ai}
        // Compute tmp[mu, i] = sum_nu dGa[mu, nu] C_alpha[nu, i]
        let mut tmp_a = vec![0.0; n * self.n_alpha];
        for mu in 0..n {
            for nu in 0..n {
                let g = dga.data[mu * n + nu];
                if g == 0.0 {
                    continue;
                }
                for i in 0..self.n_alpha {
                    tmp_a[mu * self.n_alpha + i] += g * wf.mo_coefficients_alpha[nu * n + i];
                }
            }
        }
        for i in 0..self.n_alpha {
            for a in 0..self.n_va {
                let col_a = self.n_alpha + a;
                let idx = i * self.n_va + a;
                let mut sum =
                    (wf.mo_energies_alpha[col_a] - wf.mo_energies_alpha[i]) * x[idx];
                for mu in 0..n {
                    sum += wf.mo_coefficients_alpha[mu * n + col_a] * tmp_a[mu * self.n_alpha + i];
                }
                y[idx] = sum;
            }
        }

        // Beta
        let mut tmp_b = vec![0.0; n * self.n_beta];
        for mu in 0..n {
            for nu in 0..n {
                let g = dgb.data[mu * n + nu];
                if g == 0.0 {
                    continue;
                }
                for i in 0..self.n_beta {
                    tmp_b[mu * self.n_beta + i] += g * wf.mo_coefficients_beta[nu * n + i];
                }
            }
        }
        for i in 0..self.n_beta {
            for a in 0..self.n_vb {
                let col_a = self.n_beta + a;
                let idx = self.n_ova + i * self.n_vb + a;
                let mut sum = (wf.mo_energies_beta[col_a] - wf.mo_energies_beta[i]) * x[idx];
                for mu in 0..n {
                    sum += wf.mo_coefficients_beta[mu * n + col_a] * tmp_b[mu * self.n_beta + i];
                }
                y[idx] = sum;
            }
        }
        y
    }
}

fn solve_lowest_eigenpair<F>(
    n_ov: usize,
    diag: &[f64],
    mut sigma_fn: F,
) -> Result<(f64, Vec<f64>, usize, bool), CalcError>
where
    F: FnMut(&[f64]) -> Vec<f64>,
{
    if n_ov == 0 {
        return Ok((f64::INFINITY, Vec::new(), 0, true));
    }

    // Small orbital-rotation space: construct full (A + B) exactly and diagonalize.
    if n_ov <= 64 {
        let mut h = Matrix2D::zeros(n_ov, n_ov);
        let mut e_vec = vec![0.0; n_ov];
        for col in 0..n_ov {
            e_vec[col] = 1.0;
            let s = sigma_fn(&e_vec);
            e_vec[col] = 0.0;
            for row in 0..n_ov {
                h.set(row, col, s[row]);
            }
        }
        // Symmetrize tiny numerical asymmetry
        for i in 0..n_ov {
            for j in (i + 1)..n_ov {
                let avg = 0.5 * (h.get(i, j) + h.get(j, i));
                h.set(i, j, avg);
                h.set(j, i, avg);
            }
        }
        let (evals, evecs) = eigh_sym(&h, 200, 1e-12)?;
        let mut v0 = Vec::with_capacity(n_ov);
        for i in 0..n_ov {
            v0.push(evecs.get(i, 0));
        }
        return Ok((evals[0], v0, 1, true));
    }

    // Davidson solver for larger systems
    let mut order: Vec<usize> = (0..n_ov).collect();
    order.sort_by(|&a, &b| diag[a].total_cmp(&diag[b]));
    let n_init = 4usize.min(n_ov);
    let mut basis_vecs: Vec<Vec<f64>> = Vec::with_capacity(48);
    let mut sigma_vecs: Vec<Vec<f64>> = Vec::with_capacity(48);

    for &idx in order.iter().take(n_init) {
        let mut b = vec![0.0; n_ov];
        b[idx] = 1.0;
        let s = sigma_fn(&b);
        basis_vecs.push(b);
        sigma_vecs.push(s);
    }

    let max_iter = 40usize;
    let tol = 1e-6;
    let mut best_eval = f64::INFINITY;
    let mut best_evec = vec![0.0; n_ov];

    for iter in 1..=max_iter {
        let m = basis_vecs.len();
        let mut h_sub = Matrix2D::zeros(m, m);
        for i in 0..m {
            for j in 0..=i {
                let val: f64 = basis_vecs[i]
                    .iter()
                    .zip(&sigma_vecs[j])
                    .map(|(a, b)| a * b)
                    .sum();
                h_sub.set(i, j, val);
                h_sub.set(j, i, val);
            }
        }
        let (evals, evecs) = eigh_sym(&h_sub, 200, 1e-12)?;
        best_eval = evals[0];

        best_evec.fill(0.0);
        let mut ax = vec![0.0; n_ov];
        for k in 0..m {
            let ck = evecs.get(k, 0);
            for i in 0..n_ov {
                best_evec[i] += ck * basis_vecs[k][i];
                ax[i] += ck * sigma_vecs[k][i];
            }
        }

        let mut res = vec![0.0; n_ov];
        let mut res_norm2 = 0.0;
        for i in 0..n_ov {
            res[i] = ax[i] - best_eval * best_evec[i];
            res_norm2 += res[i] * res[i];
        }
        if res_norm2.sqrt() < tol {
            return Ok((best_eval, best_evec, iter, true));
        }

        // Preconditioned correction vector
        let mut t = vec![0.0; n_ov];
        for i in 0..n_ov {
            let denom = diag[i] - best_eval;
            let safe_d = if denom.abs() < 0.05 {
                if denom >= 0.0 { 0.05 } else { -0.05 }
            } else {
                denom
            };
            t[i] = -res[i] / safe_d;
        }
        // Modified Gram-Schmidt against existing basis
        for b in &basis_vecs {
            let dot: f64 = t.iter().zip(b).map(|(a, c)| a * c).sum();
            for i in 0..n_ov {
                t[i] -= dot * b[i];
            }
        }
        let t_norm = t.iter().map(|v| v * v).sum::<f64>().sqrt();
        if t_norm < 1e-12 {
            return Ok((best_eval, best_evec, iter, true));
        }
        for v in &mut t {
            *v /= t_norm;
        }
        if basis_vecs.len() >= 48 {
            // Collapse subspace to current best Ritz vector
            let s_best = sigma_fn(&best_evec);
            basis_vecs.clear();
            sigma_vecs.clear();
            basis_vecs.push(best_evec.clone());
            sigma_vecs.push(s_best);
        }
        let s_new = sigma_fn(&t);
        basis_vecs.push(t);
        sigma_vecs.push(s_new);
    }

    Ok((best_eval, best_evec, max_iter, false))
}

/// Checks UHF internal wavefunction stability by finding the lowest eigenvalue of `(A + B)`.
pub fn check_uhf_internal_stability(
    mol: &Molecule,
    basis: &BasisSet,
    wf: &UhfWavefunction,
    opts: &ScfOptions,
) -> Result<StabilityResult, CalcError> {
    let layout = SpinLayout::from_wf(wf)?;
    if layout.n_ov == 0 {
        return Ok(StabilityResult {
            is_stable: true,
            lowest_eigenvalue: f64::INFINITY,
            n_rotations: 0,
            iterations: 0,
            converged: true,
            lowest_eigenvector: Vec::new(),
        });
    }
    let use_direct = crate::should_use_direct(basis, opts);
    let builder = UksFockBuilder::with_jfit_basis(
        mol,
        basis,
        use_direct,
        opts.density_fitting,
        opts.use_gpu,
        None,
        opts.jfit_basis,
    )?;
    let diag = layout.diagonal(wf);
    let (eval, evec, iters, converged) = solve_lowest_eigenpair(layout.n_ov, &diag, |x| {
        let (dpa, dpb) = layout.build_trial_densities(wf, x);
        let (dga, dgb) = builder.build_2e_with_thresh(basis, &dpa, &dpb, 1.0, None, 1e-12);
        layout.project_response(wf, x, &dga, &dgb)
    })?;

    Ok(StabilityResult {
        is_stable: eval > -1e-5,
        lowest_eigenvalue: eval,
        n_rotations: layout.n_ov,
        iterations: iters,
        converged,
        lowest_eigenvector: evec,
    })
}

/// Checks UKS internal wavefunction stability by finding the lowest eigenvalue of `(A + B)`,
/// including exact Coulomb/EXX response and central-difference spin-DFT XC kernel response.
pub fn check_uks_internal_stability(
    mol: &Molecule,
    basis: &BasisSet,
    xc: XcFunctional,
    grid_level: GridLevel,
    wf: &UhfWavefunction,
    opts: &ScfOptions,
) -> Result<StabilityResult, CalcError> {
    xc.validate_native()?;
    let layout = SpinLayout::from_wf(wf)?;
    if layout.n_ov == 0 {
        return Ok(StabilityResult {
            is_stable: true,
            lowest_eigenvalue: f64::INFINITY,
            n_rotations: 0,
            iterations: 0,
            converged: true,
            lowest_eigenvector: Vec::new(),
        });
    }
    let grid = MolecularGrid::build_for_basis(mol, basis, grid_level);
    let vxc_engine = UksVxcEngine::new_with_gpu(basis, &grid, opts.use_gpu);
    let use_direct = crate::should_use_direct(basis, opts);
    let builder = UksFockBuilder::with_jfit_basis(
        mol,
        basis,
        use_direct,
        opts.density_fitting,
        opts.use_gpu,
        xc.range_separated_params(),
        opts.jfit_basis,
    )?;

    let n = layout.n_ao;
    let pa0 = Matrix2D {
        rows: n,
        cols: n,
        data: wf.density_alpha.clone(),
    };
    let pb0 = Matrix2D {
        rows: n,
        cols: n,
        data: wf.density_beta.clone(),
    };
    let cx = xc.exact_exchange_fraction();
    let rsh = xc.range_separated_params();
    let diag = layout.diagonal(wf);
    let h = 1e-6;

    let (eval, evec, iters, converged) = solve_lowest_eigenpair(layout.n_ov, &diag, |x| {
        let (dpa, dpb) = layout.build_trial_densities(wf, x);
        let (mut dga, mut dgb) = builder.build_2e_with_thresh(basis, &dpa, &dpb, cx, rsh, 1e-12);

        // Directional XC kernel response: dV_xc[dP] = (V_xc[P + h*dP] - V_xc[P - h*dP]) / (2h)
        let mut pa_p = Matrix2D::zeros(n, n);
        let mut pb_p = Matrix2D::zeros(n, n);
        let mut pa_m = Matrix2D::zeros(n, n);
        let mut pb_m = Matrix2D::zeros(n, n);
        for k in 0..n * n {
            pa_p.data[k] = pa0.data[k] + h * dpa.data[k];
            pb_p.data[k] = pb0.data[k] + h * dpb.data[k];
            pa_m.data[k] = pa0.data[k] - h * dpa.data[k];
            pb_m.data[k] = pb0.data[k] - h * dpb.data[k];
        }
        let (_, va_p, vb_p) = vxc_engine.evaluate(basis, &grid, xc, &pa_p, &pb_p);
        let (_, va_m, vb_m) = vxc_engine.evaluate(basis, &grid, xc, &pa_m, &pb_m);
        let inv_2h = 0.5 / h;
        for k in 0..n * n {
            dga.data[k] += (va_p.data[k] - va_m.data[k]) * inv_2h;
            dgb.data[k] += (vb_p.data[k] - vb_m.data[k]) * inv_2h;
        }
        layout.project_response(wf, x, &dga, &dgb)
    })?;

    Ok(StabilityResult {
        is_stable: eval > -1e-5,
        lowest_eigenvalue: eval,
        n_rotations: layout.n_ov,
        iterations: iters,
        converged,
        lowest_eigenvector: evec,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{rhf, uhf, uks};
    use calchem_model::Atom;

    #[test]
    fn test_uhf_detects_stretched_h2_instability_and_o2_triplet_stability() {
        // 1. Stretched H2 at R = 3.5 Bohr (well past Coulson-Fischer point):
        //    The spin-restricted RHF solution embedded as UHF (pa == pb) MUST be internally unstable.
        let h2 = Molecule::new(
            vec![
                Atom::from_bohr("H", [0.0, 0.0, 0.0]).unwrap(),
                Atom::from_bohr("H", [0.0, 0.0, 3.5]).unwrap(),
            ],
            0,
            1,
        );
        let bs_h2 = BasisSet::from_name("6-31g", &h2).unwrap();
        let mut opts = ScfOptions::default();
        opts.use_gpu = false;
        opts.conv_energy = 1e-10;
        opts.conv_density = 1e-9;

        let rhf_wf = rhf(&h2, &bs_h2, &opts).unwrap();
        let n = bs_h2.n_ao;
        let half_p: Vec<f64> = rhf_wf.density_alpha.iter().map(|&v| 0.5 * v).collect();
        let rhf_as_uhf = UhfWavefunction {
            density_fitting: false,
            use_cosx: false,
            cosx_grid: Default::default(),
            relativistic: rhf_wf.relativistic,
            spherical: rhf_wf.spherical,
            converged: true,
            iterations: rhf_wf.iterations,
            total_energy_hartree: rhf_wf.total_energy_hartree,
            electronic_energy_hartree: rhf_wf.electronic_energy_hartree,
            nuclear_repulsion_hartree: rhf_wf.nuclear_repulsion_hartree,
            n_ao: n,
            n_alpha: 1,
            n_beta: 1,
            mo_energies_alpha: rhf_wf.mo_energies.clone(),
            mo_energies_beta: rhf_wf.mo_energies.clone(),
            mo_coefficients_alpha: rhf_wf.mo_coefficients.clone(),
            mo_coefficients_beta: rhf_wf.mo_coefficients.clone(),
            density_alpha: half_p.clone(),
            density_beta: half_p,
            s_squared: 0.0,
            overlap_matrix: rhf_wf.overlap_matrix.clone(),
            diagnostics: rhf_wf.diagnostics.clone(),
        };

        let stab_h2 = check_uhf_internal_stability(&h2, &bs_h2, &rhf_as_uhf, &opts).unwrap();
        eprintln!(
            "Stretched H2 (R=3.5 Bohr, RHF-in-UHF): stable={} lambda_min={:.6} Eh",
            stab_h2.is_stable, stab_h2.lowest_eigenvalue
        );
        assert!(stab_h2.converged);
        assert!(
            !stab_h2.is_stable && stab_h2.lowest_eigenvalue < -0.05,
            "Expected strong UHF internal instability on stretched H2, got lambda_min={:.6}",
            stab_h2.lowest_eigenvalue
        );

        // 2. Triplet O2 UHF/STO-3G at 1.21 A has a known internal instability;
        //    Gaussian 16 (`uhf/sto-3g stable`) gives Eigenvalue = -0.0326779 Eh.
        let o2 = Molecule::new(
            vec![
                Atom::from_angstrom("O", [0.0, 0.0, 0.0]).unwrap(),
                Atom::from_angstrom("O", [0.0, 0.0, 1.21]).unwrap(),
            ],
            0,
            3,
        );
        let bs_o2 = BasisSet::from_name("sto-3g", &o2).unwrap();
        let o2_uhf = uhf(&o2, &bs_o2, &opts).unwrap();
        let stab_o2_uhf = check_uhf_internal_stability(&o2, &bs_o2, &o2_uhf, &opts).unwrap();
        eprintln!(
            "Triplet O2 UHF/STO-3G: stable={} lambda_min={:.7} Eh (G16=-0.0326779)",
            stab_o2_uhf.is_stable, stab_o2_uhf.lowest_eigenvalue
        );
        assert!(stab_o2_uhf.converged);
        assert!(!stab_o2_uhf.is_stable);
        assert!(
            (stab_o2_uhf.lowest_eigenvalue - (-0.0326779)).abs() < 1e-5,
            "Triplet O2 UHF/STO-3G stability eigenvalue {:.7} != G16 (-0.0326779)",
            stab_o2_uhf.lowest_eigenvalue
        );

        // 3. Triplet O2 UKS B3LYP/STO-3G is internally stable
        let o2_uks = uks(&o2, &bs_o2, XcFunctional::B3lyp, GridLevel::Coarse, &opts).unwrap();
        let stab_o2_uks = check_uks_internal_stability(
            &o2,
            &bs_o2,
            XcFunctional::B3lyp,
            GridLevel::Coarse,
            &o2_uks,
            &opts,
        )
        .unwrap();
        eprintln!(
            "Triplet O2 UKS B3LYP/STO-3G: stable={} lambda_min={:.6} Eh",
            stab_o2_uks.is_stable, stab_o2_uks.lowest_eigenvalue
        );
        assert!(stab_o2_uks.converged);
        assert!(
            stab_o2_uks.is_stable && stab_o2_uks.lowest_eigenvalue > 0.0,
            "Triplet O2 UKS B3LYP/STO-3G should be stable, got lambda_min={:.6}",
            stab_o2_uks.lowest_eigenvalue
        );

        // 4. Planar methyl radical CH3* (doublet) UHF/STO-3G is internally stable
        let ch3 = Molecule::new(
            vec![
                Atom::from_angstrom("C", [0.0, 0.0, 0.0]).unwrap(),
                Atom::from_angstrom("H", [1.079, 0.0, 0.0]).unwrap(),
                Atom::from_angstrom("H", [-0.5395, 0.9344, 0.0]).unwrap(),
                Atom::from_angstrom("H", [-0.5395, -0.9344, 0.0]).unwrap(),
            ],
            0,
            2,
        );
        let bs_ch3 = BasisSet::from_name("sto-3g", &ch3).unwrap();
        let ch3_uhf = uhf(&ch3, &bs_ch3, &opts).unwrap();
        let stab_ch3 = check_uhf_internal_stability(&ch3, &bs_ch3, &ch3_uhf, &opts).unwrap();
        eprintln!(
            "Methyl radical CH3* UHF/STO-3G: stable={} lambda_min={:.6} Eh",
            stab_ch3.is_stable, stab_ch3.lowest_eigenvalue
        );
        assert!(stab_ch3.converged && stab_ch3.is_stable && stab_ch3.lowest_eigenvalue > 0.0);
    }
}
