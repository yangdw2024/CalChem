//! Multiwfn 3.8 Function 18 direct ecosystem & native excited-state analysis:
//! - Natural Transition Orbitals (NTO) SVD and `.fchk` exporter (`--write-nto-fchk`)
//! - Gaussian 16 `IOp(9/40=5)` TD-DFT configuration log exporter (`--write-g16-log`)
//! - Native Rust Multiwfn-grid-aligned Hole-Electron quantitative descriptors
//!   ($S_r, D, H, H_{\text{CT}}, t$, Guido's $\Delta r$, centroids, spreads, and NTO eigenvalues)

use std::fmt::Write as _;
use std::path::Path;

use calchem_basis::spherical::shell_cart_to_sph;
use calchem_basis::{BasisSet, ShellType};
use calchem_model::{
    CalcError, Molecule, ScfWavefunction, UhfWavefunction, BOHR_TO_ANGSTROM,
};
use calchem_tddft::{compute_ao_dipole_matrices, ExcitedState, TddftResult, UksTddftResult};
use calchem_tensor::{eigh_sym, matmul, transpose, Matrix2D};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::fchk::{write_fchk_atomic, FchkMetadata, FchkWavefunction};
use crate::{cartesian_monomial, GridSpec, PrecomputedShell};

/// Multiwfn 3.8 Function `18 -> 1` default cross-term configuration coefficient cutoff (`cfgcrossthres = 0.01`).
const MULTIWFN_CROSS_COEFF_THRESH: f64 = 0.01;
/// Gaussian `IOp(9/40=5)` configuration expansion print cutoff (`|c| >= 1e-5`).
const G16_LOG_COEFF_THRESH: f64 = 1e-5;

/// Quantitative Hole-Electron & Natural Transition Orbital (NTO) descriptor record for an excited state,
/// matching Lu & Chen (*Carbon* **2020**, *158*, 257; Multiwfn 3.8 Function `18 -> 1`, `4`, `6`)
/// and Guido et al. (*J. Chem. Theory Comput.* **2013**, *9*, 3118).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HoleElectronDescriptor {
    pub state_index: usize,
    pub manifold_index: usize,
    pub label: String,
    pub multiplicity: usize,
    /// Spatial integral $\int \rho^{\text{hole}}(\mathbf{r})\,d\mathbf{r}$ ($\approx 1$).
    pub hole_integral: f64,
    /// Spatial integral $\int \rho^{\text{ele}}(\mathbf{r})\,d\mathbf{r}$ ($\approx 1$).
    pub electron_integral: f64,
    /// Hole-electron overlap index $S_r = \int \sqrt{\rho^{\text{hole}}(\mathbf{r})\rho^{\text{ele}}(\mathbf{r})}\,d\mathbf{r}$ (a.u., $\in [0, 1]$).
    pub sr_index: f64,
    /// Hole centroid $\mathbf{R}_{\text{hole}}$ in Angstrom (`[X, Y, Z]`).
    pub hole_centroid_angstrom: [f64; 3],
    /// Electron centroid $\mathbf{R}_{\text{ele}}$ in Angstrom (`[X, Y, Z]`).
    pub electron_centroid_angstrom: [f64; 3],
    /// Component centroid separations `[|X_e - X_h|, |Y_e - Y_h|, |Z_e - Z_h|]` in Angstrom.
    pub d_components_angstrom: [f64; 3],
    /// Hole-electron centroid distance $D = |\mathbf{R}_{\text{ele}} - \mathbf{R}_{\text{hole}}|$ in Angstrom.
    pub d_angstrom: f64,
    /// RMS spatial spread $\boldsymbol{\sigma}_{\text{hole}}$ (`[X, Y, Z]`) in Angstrom.
    pub hole_rmsd_angstrom: [f64; 3],
    /// Norm $\|\boldsymbol{\sigma}_{\text{hole}}\|_2$ in Angstrom.
    pub hole_rmsd_norm_angstrom: f64,
    /// RMS spatial spread $\boldsymbol{\sigma}_{\text{ele}}$ (`[X, Y, Z]`) in Angstrom.
    pub electron_rmsd_angstrom: [f64; 3],
    /// Norm $\|\boldsymbol{\sigma}_{\text{ele}}\|_2$ in Angstrom.
    pub electron_rmsd_norm_angstrom: f64,
    /// Average spatial spread components $H_q = \frac{1}{2}(\sigma_{\text{ele},q} + \sigma_{\text{hole},q})$ in Angstrom.
    pub h_components_angstrom: [f64; 3],
    /// Average spread projected along CT direction $H_{\text{CT}} = \mathbf{H} \cdot \mathbf{u}_{\text{CT}}$ in Angstrom.
    pub h_ct_angstrom: f64,
    /// Overall average spatial extent $H = \frac{1}{2}(\|\boldsymbol{\sigma}_{\text{ele}}\|_2 + \|\boldsymbol{\sigma}_{\text{hole}}\|_2)$ in Angstrom.
    pub h_angstrom: f64,
    /// Separation degree index $t = D - H_{\text{CT}}$ in Angstrom ($t > 0$ indicates clear CT separation).
    pub t_angstrom: f64,
    /// Guido charge-transfer length index $\Delta r$ in Bohr.
    pub delta_r_bohr: f64,
    /// Guido charge-transfer length index $\Delta r$ in Angstrom.
    pub delta_r_angstrom: f64,
    /// Dominant NTO pair eigenvalues $\lambda_k \ge 10^{-4}$ ordered descending.
    pub nto_eigenvalues: Vec<f64>,
    /// Sum of all NTO eigenvalues $\sum_k \lambda_k$.
    pub nto_eigenvalue_sum: f64,
}

fn write_text_atomic(path: &Path, content: &str) -> Result<(), CalcError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| {
                CalcError::Internal(format!(
                    "Failed to create parent directory for '{}': {e}",
                    path.display()
                ))
            })?;
        }
    }
    let tmp = path.with_file_name(format!(
        "{}.{}.tmp",
        path.file_name().unwrap_or_default().to_string_lossy(),
        std::process::id()
    ));
    std::fs::write(&tmp, content).map_err(|e| {
        CalcError::Internal(format!("Failed to write temp file '{}': {e}", tmp.display()))
    })?;
    std::fs::rename(&tmp, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        CalcError::Internal(format!(
            "Failed to atomically move file to '{}': {e}",
            path.display()
        ))
    })?;
    Ok(())
}

/// Completes a partial set of orthonormal vectors in $\mathbb{R}^n$ to a full $n \times n$
/// orthonormal column basis via 2-pass Modified Gram-Schmidt.
fn complete_orthonormal_columns(mut cols: Vec<Vec<f64>>, n: usize) -> Vec<Vec<f64>> {
    for cand_idx in 0..n {
        if cols.len() >= n {
            break;
        }
        let mut v = vec![0.0_f64; n];
        v[cand_idx] = 1.0;
        for _pass in 0..2 {
            for prev in &cols {
                let dot: f64 = v.iter().zip(prev).map(|(&a, &b)| a * b).sum();
                for (vi, &pi) in v.iter_mut().zip(prev) {
                    *vi -= dot * pi;
                }
            }
        }
        let norm = v.iter().map(|&x| x * x).sum::<f64>().sqrt();
        if norm > 1e-8 {
            let inv = 1.0 / norm;
            for vi in &mut v {
                *vi *= inv;
            }
            cols.push(v);
        }
    }
    cols
}

/// Computes the full SVD $T = U \Sigma V^T$ of an $n_{\text{occ}} \times n_{\text{virt}}$ transition matrix,
/// returning `(u_cols_desc, v_cols_desc, eigenvalues_desc)` where `eigenvalues_desc[k] = sigma_k^2`.
fn svd_transition_matrix(
    t_mat: &Matrix2D,
) -> Result<(Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<f64>), CalcError> {
    let n_occ = t_mat.rows;
    let n_virt = t_mat.cols;
    let r = n_occ.min(n_virt);
    if n_occ == 0 || n_virt == 0 {
        let u = complete_orthonormal_columns(Vec::new(), n_occ);
        let v = complete_orthonormal_columns(Vec::new(), n_virt);
        return Ok((u, v, Vec::new()));
    }

    if n_occ <= n_virt {
        let g_h = matmul(t_mat, &transpose(t_mat));
        let (evals, evecs) = eigh_sym(&g_h, 200, 1e-14)?;
        let mut order: Vec<usize> = (0..n_occ).collect();
        order.sort_by(|&a, &b| {
            evals[b]
                .partial_cmp(&evals[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut u_cols = Vec::with_capacity(n_occ);
        let mut v_cols: Vec<Vec<f64>> = Vec::with_capacity(n_virt);
        let mut lambdas = Vec::with_capacity(r);
        let tt = transpose(t_mat);

        for &idx in &order {
            let lam = evals[idx].max(0.0);
            lambdas.push(lam);
            let mut u = vec![0.0_f64; n_occ];
            for i in 0..n_occ {
                u[i] = evecs.get(i, idx);
            }
            let sigma = lam.sqrt();
            if sigma > 1e-11 {
                let mut v = vec![0.0_f64; n_virt];
                for a in 0..n_virt {
                    let mut s = 0.0;
                    for i in 0..n_occ {
                        s += tt.get(a, i) * u[i];
                    }
                    v[a] = s / sigma;
                }
                for _pass in 0..2 {
                    for prev in &v_cols {
                        let dot: f64 = v.iter().zip(prev).map(|(&x, &y)| x * y).sum();
                        for (va, &pa) in v.iter_mut().zip(prev) {
                            *va -= dot * pa;
                        }
                    }
                }
                let vnorm = v.iter().map(|&x| x * x).sum::<f64>().sqrt();
                if vnorm > 1e-10 {
                    for va in &mut v {
                        *va /= vnorm;
                    }
                    v_cols.push(v);
                }
            }
            u_cols.push(u);
        }
        let v_full = complete_orthonormal_columns(v_cols, n_virt);
        Ok((u_cols, v_full, lambdas))
    } else {
        let g_p = matmul(&transpose(t_mat), t_mat);
        let (evals, evecs) = eigh_sym(&g_p, 200, 1e-14)?;
        let mut order: Vec<usize> = (0..n_virt).collect();
        order.sort_by(|&a, &b| {
            evals[b]
                .partial_cmp(&evals[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut v_cols = Vec::with_capacity(n_virt);
        let mut u_cols: Vec<Vec<f64>> = Vec::with_capacity(n_occ);
        let mut lambdas = Vec::with_capacity(r);

        for &idx in &order {
            let lam = evals[idx].max(0.0);
            lambdas.push(lam);
            let mut v = vec![0.0_f64; n_virt];
            for a in 0..n_virt {
                v[a] = evecs.get(a, idx);
            }
            let sigma = lam.sqrt();
            if sigma > 1e-11 {
                let mut u = vec![0.0_f64; n_occ];
                for i in 0..n_occ {
                    let mut s = 0.0;
                    for a in 0..n_virt {
                        s += t_mat.get(i, a) * v[a];
                    }
                    u[i] = s / sigma;
                }
                for _pass in 0..2 {
                    for prev in &u_cols {
                        let dot: f64 = u.iter().zip(prev).map(|(&x, &y)| x * y).sum();
                        for (ui, &pi) in u.iter_mut().zip(prev) {
                            *ui -= dot * pi;
                        }
                    }
                }
                let unorm = u.iter().map(|&x| x * x).sum::<f64>().sqrt();
                if unorm > 1e-10 {
                    for ui in &mut u {
                        *ui /= unorm;
                    }
                    u_cols.push(u);
                }
            }
            v_cols.push(v);
        }
        let u_full = complete_orthonormal_columns(u_cols, n_occ);
        Ok((u_full, v_cols, lambdas))
    }
}

/// Transforms canonical MO block `(n_ao x n_mo)` into NTO MOs ordered in Gaussian `Pop=SaveNTO`
/// / Multiwfn `18 -> 6` convention (`HOMO = n_occ - 1` has $\lambda_1$, `LUMO = n_occ` has $\lambda_1$).
fn assemble_nto_orbitals(
    mo_coeffs: &[f64],
    stride: usize,
    n_ao: usize,
    n_mo: usize,
    n_occ: usize,
    n_virt: usize,
    x_amps: &[f64],
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), CalcError> {
    if n_occ + n_virt != n_mo || x_amps.len() != n_occ * n_virt {
        return Err(CalcError::InvalidMolecule(format!(
            "Inconsistent NTO dimensions: n_occ={n_occ}, n_virt={n_virt}, n_mo={n_mo}, len(X)={}",
            x_amps.len()
        )));
    }
    let mut t_mat = Matrix2D::zeros(n_occ, n_virt);
    t_mat.data.copy_from_slice(x_amps);
    let (u_cols, v_cols, lambdas) = svd_transition_matrix(&t_mat)?;

    let mut nto_coeffs = vec![0.0_f64; n_ao * n_mo];
    let mut nto_energies = vec![0.0_f64; n_mo];

    // Hole NTOs: k = 0 (dominant) placed at col = n_occ - 1, k = 1 at n_occ - 2, ...
    for (k, u_k) in u_cols.iter().enumerate() {
        let dst_col = n_occ - 1 - k;
        if k < lambdas.len() {
            nto_energies[dst_col] = lambdas[k];
        }
        for mu in 0..n_ao {
            let row = &mo_coeffs[mu * stride..mu * stride + n_occ];
            let mut s = 0.0;
            for i in 0..n_occ {
                s += row[i] * u_k[i];
            }
            nto_coeffs[mu * n_mo + dst_col] = s;
        }
    }

    // Particle NTOs: k = 0 (dominant) placed at col = n_occ, k = 1 at n_occ + 1, ...
    for (k, v_k) in v_cols.iter().enumerate() {
        let dst_col = n_occ + k;
        if k < lambdas.len() {
            nto_energies[dst_col] = lambdas[k];
        }
        for mu in 0..n_ao {
            let row = &mo_coeffs[mu * stride + n_occ..mu * stride + n_mo];
            let mut s = 0.0;
            for a in 0..n_virt {
                s += row[a] * v_k[a];
            }
            nto_coeffs[mu * n_mo + dst_col] = s;
        }
    }

    Ok((nto_coeffs, nto_energies, lambdas))
}

/// Builds a restricted `ScfWavefunction` carrying Natural Transition Orbitals (NTOs) and NTO eigenvalues
/// in `mo_energies` (matching Gaussian `Pop=SaveNTO` and Multiwfn 3.8 Function `18 -> 6`).
pub fn build_nto_wavefunction_restricted(
    td_res: &TddftResult,
    state: &ExcitedState,
) -> Result<(ScfWavefunction, Vec<f64>), CalcError> {
    let wfn = &td_res.scf_wavefunction;
    let stride = wfn.mo_row_stride().ok_or_else(|| {
        CalcError::InvalidMolecule("Inconsistent MO stride in TddftResult for NTO export".into())
    })?;
    let (nto_coeffs, nto_energies, lambdas) = assemble_nto_orbitals(
        &wfn.mo_coefficients,
        stride,
        wfn.n_ao,
        wfn.n_mo,
        td_res.n_occ,
        td_res.n_virt,
        &state.amplitude_x,
    )?;
    let mut nto_wfn = wfn.clone();
    nto_wfn.total_energy_hartree = state.total_energy_hartree;
    nto_wfn.mo_coefficients = nto_coeffs;
    nto_wfn.mo_energies = nto_energies;
    Ok((nto_wfn, lambdas))
}

/// Builds an unrestricted `UhfWavefunction` carrying alpha and beta Natural Transition Orbitals (NTOs).
pub fn build_nto_wavefunction_unrestricted(
    td_res: &UksTddftResult,
    state: &ExcitedState,
) -> Result<(UhfWavefunction, Vec<f64>, Vec<f64>), CalcError> {
    let wfn = &td_res.scf_wavefunction;
    let n_ao = wfn.n_ao;
    let n_mo = wfn.mo_energies_alpha.len();
    let stride = if wfn.mo_coefficients_alpha.len() == n_ao * n_ao {
        n_ao
    } else if wfn.mo_coefficients_alpha.len() == n_ao * n_mo {
        n_mo
    } else {
        return Err(CalcError::InvalidMolecule(
            "Inconsistent UHF MO coefficient dimensions for NTO export".into(),
        ));
    };
    let n_ov_a = td_res.n_occ_alpha * td_res.n_virt_alpha;
    let n_ov_b = td_res.n_occ_beta * td_res.n_virt_beta;
    if state.amplitude_x.len() != n_ov_a + n_ov_b {
        return Err(CalcError::InvalidMolecule(format!(
            "State {} amplitude length {} != n_ov_a + n_ov_b ({})",
            state.label,
            state.amplitude_x.len(),
            n_ov_a + n_ov_b
        )));
    }
    let (ca, ea, lam_a) = assemble_nto_orbitals(
        &wfn.mo_coefficients_alpha,
        stride,
        n_ao,
        n_mo,
        td_res.n_occ_alpha,
        td_res.n_virt_alpha,
        &state.amplitude_x[..n_ov_a],
    )?;
    let (cb, eb, lam_b) = assemble_nto_orbitals(
        &wfn.mo_coefficients_beta,
        stride,
        n_ao,
        n_mo,
        td_res.n_occ_beta,
        td_res.n_virt_beta,
        &state.amplitude_x[n_ov_a..],
    )?;
    let mut nto_wfn = wfn.clone();
    nto_wfn.total_energy_hartree = state.total_energy_hartree;
    nto_wfn.mo_coefficients_alpha = ca;
    nto_wfn.mo_coefficients_beta = cb;
    nto_wfn.mo_energies_alpha = ea;
    nto_wfn.mo_energies_beta = eb;
    Ok((nto_wfn, lam_a, lam_b))
}

/// Atomically writes a closed-shell NTO `.fchk` file for `state`.
pub fn write_nto_fchk_atomic(
    path: &Path,
    mol: &Molecule,
    basis: &BasisSet,
    td_res: &TddftResult,
    state: &ExcitedState,
    meta: &FchkMetadata,
) -> Result<Vec<f64>, CalcError> {
    let (nto_wfn, lambdas) = build_nto_wavefunction_restricted(td_res, state)?;
    let mut nto_meta = meta.clone();
    nto_meta.title = format!("{} | NTO {}", meta.title, state.label);
    nto_meta.total_energy_hartree = Some(state.total_energy_hartree);
    write_fchk_atomic(
        path,
        mol,
        basis,
        FchkWavefunction::Restricted(&nto_wfn),
        &nto_meta,
    )?;
    Ok(lambdas)
}

/// Atomically writes an open-shell unrestricted NTO `.fchk` file for `state`.
pub fn write_uks_nto_fchk_atomic(
    path: &Path,
    mol: &Molecule,
    basis: &BasisSet,
    td_res: &UksTddftResult,
    state: &ExcitedState,
    meta: &FchkMetadata,
) -> Result<(Vec<f64>, Vec<f64>), CalcError> {
    let (nto_wfn, lam_a, lam_b) = build_nto_wavefunction_unrestricted(td_res, state)?;
    let mut nto_meta = meta.clone();
    nto_meta.title = format!("{} | NTO {}", meta.title, state.label);
    nto_meta.total_energy_hartree = Some(state.total_energy_hartree);
    write_fchk_atomic(
        path,
        mol,
        basis,
        FchkWavefunction::Unrestricted(&nto_wfn),
        &nto_meta,
    )?;
    Ok((lam_a, lam_b))
}

fn count_basis_functions_for_g16(basis: &BasisSet, spherical: bool) -> (usize, usize, usize) {
    let n_cart = basis.n_ao;
    let n_prim: usize = basis.shells.iter().map(|s| s.primitives.len()).sum();
    if !spherical {
        return (n_cart, n_prim, n_cart);
    }
    let mut n_sph = 0usize;
    for sh in &basis.shells {
        n_sph += match sh.shell_type {
            ShellType::S | ShellType::P => sh.n_functions(),
            ShellType::D | ShellType::F | ShellType::G => shell_cart_to_sph(sh.shell_type).1,
        };
    }
    (n_sph, n_prim, n_cart)
}

fn write_g16_header(
    out: &mut String,
    mol: &Molecule,
    basis: &BasisSet,
    spherical: bool,
    n_alpha: usize,
    n_beta: usize,
    scf_energy: f64,
    method_label: &str,
) {
    let (n_bf, n_prim, n_cart) = count_basis_functions_for_g16(basis, spherical);
    let _ = writeln!(out, " Entering Gaussian System, Link 0=g16");
    let _ = writeln!(out, " #P {method_label}/{} TD IOp(9/40=5)", basis.name);
    let _ = writeln!(out, " ");
    let _ = writeln!(out, "                          Standard orientation:                         ");
    let _ = writeln!(
        out,
        " ---------------------------------------------------------------------"
    );
    let _ = writeln!(
        out,
        " Center     Atomic      Atomic             Coordinates (Angstroms)"
    );
    let _ = writeln!(
        out,
        " Number     Number       Type             X           Y           Z"
    );
    let _ = writeln!(
        out,
        " ---------------------------------------------------------------------"
    );
    for (idx, atom) in mol.atoms.iter().enumerate() {
        let _ = writeln!(
            out,
            " {:6} {:10} {:11}    {:12.6} {:11.6} {:11.6}",
            idx + 1,
            atom.z,
            0,
            atom.position_bohr[0] * BOHR_TO_ANGSTROM,
            atom.position_bohr[1] * BOHR_TO_ANGSTROM,
            atom.position_bohr[2] * BOHR_TO_ANGSTROM,
        );
    }
    let _ = writeln!(
        out,
        " ---------------------------------------------------------------------"
    );
    let _ = writeln!(
        out,
        " {:5} basis functions, {:5} primitive gaussians, {:5} cartesian basis functions",
        n_bf, n_prim, n_cart
    );
    let _ = writeln!(
        out,
        " {:5} alpha electrons {:8} beta electrons",
        n_alpha, n_beta
    );
    let _ = writeln!(
        out,
        " SCF Done:  E({method_label}) = {:16.9}     A.U. after   12 cycles",
        scf_energy
    );
    let _ = writeln!(out, " ");
    let _ = writeln!(out, " Excitation energies and oscillator strengths:");
    let _ = writeln!(out, " ");
}

/// Formats a closed-shell `TddftResult` into a Gaussian 16 TD-DFT `.log` string (`IOp(9/40=5)`,
/// `|coeff| >= 1e-5`) directly readable by Multiwfn 3.8 Function 18.
pub fn format_g16_tddft_log(
    mol: &Molecule,
    basis: &BasisSet,
    td_res: &TddftResult,
    spherical: bool,
) -> Result<String, CalcError> {
    let (n_alpha, n_beta) = basis.validate_rhf_valence(mol)?;
    let n_occ = td_res.n_occ;
    let n_virt = td_res.n_virt;
    let n_ov = n_occ * n_virt;
    let method_label = match td_res.xc_functional.as_deref() {
        Some(xc) => format!("R{}", xc.to_ascii_uppercase()),
        None => "RHF".to_string(),
    };

    let mut out = String::with_capacity(4096 + td_res.states.len() * 1024);
    write_g16_header(
        &mut out,
        mol,
        basis,
        spherical,
        n_alpha,
        n_beta,
        td_res.ground_energy_hartree,
        &method_label,
    );

    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
    for (st_idx, st) in td_res.states.iter().enumerate() {
        if st.amplitude_x.len() != n_ov {
            return Err(CalcError::InvalidMolecule(format!(
                "State {} missing full amplitude_x ({} != {n_ov})",
                st.label,
                st.amplitude_x.len()
            )));
        }
        let (mult_str, s2) = if st.multiplicity == 3 {
            ("Triplet-A", 2.000_f64)
        } else {
            ("Singlet-A", 0.000_f64)
        };
        let _ = writeln!(
            out,
            " Excited State {:3}:      {:<13} {:9.4} eV {:8.2} nm  f={:6.4}  <S**2>={:.3}",
            st_idx + 1,
            mult_str,
            st.excitation_energy_ev,
            st.wavelength_nm,
            st.oscillator_strength,
            s2
        );
        for i in 0..n_occ {
            for a in 0..n_virt {
                let ia = i * n_virt + a;
                let c_exc = st.amplitude_x[ia] * inv_sqrt2;
                if c_exc.abs() >= G16_LOG_COEFF_THRESH {
                    let occ_1 = i + 1;
                    let virt_1 = n_occ + a + 1;
                    if virt_1 < 1000 {
                        let _ = writeln!(out, " {:7} ->{:3}        {:9.5}", occ_1, virt_1, c_exc);
                    } else {
                        let _ = writeln!(out, " {:7} -> {:<4}      {:9.5}", occ_1, virt_1, c_exc);
                    }
                }
                if !td_res.tda && st.amplitude_y.len() == n_ov {
                    let c_deexc = st.amplitude_y[ia] * inv_sqrt2;
                    if c_deexc.abs() >= G16_LOG_COEFF_THRESH {
                        let occ_1 = i + 1;
                        let virt_1 = n_occ + a + 1;
                        if virt_1 < 1000 {
                            let _ =
                                writeln!(out, " {:7} <-{:3}        {:9.5}", occ_1, virt_1, c_deexc);
                        } else {
                            let _ = writeln!(
                                out,
                                " {:7} <- {:<4}      {:9.5}",
                                occ_1, virt_1, c_deexc
                            );
                        }
                    }
                }
            }
        }
        let _ = writeln!(
            out,
            " This state for optimization and/or second-order correction."
        );
        let _ = writeln!(out, " ");
    }
    let _ = writeln!(out, " Normal termination of Gaussian 16");
    Ok(out)
}

/// Formats an open-shell unrestricted `UksTddftResult` into a Gaussian 16 TD-DFT `.log` string.
pub fn format_g16_uks_tddft_log(
    mol: &Molecule,
    basis: &BasisSet,
    td_res: &UksTddftResult,
    spherical: bool,
) -> Result<String, CalcError> {
    let n_occ_a = td_res.n_occ_alpha;
    let n_virt_a = td_res.n_virt_alpha;
    let n_occ_b = td_res.n_occ_beta;
    let n_virt_b = td_res.n_virt_beta;
    let n_ov_a = n_occ_a * n_virt_a;
    let n_ov_b = n_occ_b * n_virt_b;
    let method_label = match td_res.xc_functional.as_deref() {
        Some(xc) => format!("U{}", xc.to_ascii_uppercase()),
        None => "UHF".to_string(),
    };

    let mut out = String::with_capacity(4096 + td_res.states.len() * 1024);
    write_g16_header(
        &mut out,
        mol,
        basis,
        spherical,
        n_occ_a,
        n_occ_b,
        td_res.ground_energy_hartree,
        &method_label,
    );

    for (st_idx, st) in td_res.states.iter().enumerate() {
        if st.amplitude_x.len() != n_ov_a + n_ov_b {
            return Err(CalcError::InvalidMolecule(format!(
                "UKS state {} missing full amplitude_x ({} != {})",
                st.label,
                st.amplitude_x.len(),
                n_ov_a + n_ov_b
            )));
        }
        let s2 = st.s_squared.unwrap_or(td_res.ground_s_squared);
        let mult_str = match st.multiplicity {
            2 => "Doublet-A".to_string(),
            3 => "Triplet-A".to_string(),
            4 => "Quartet-A".to_string(),
            m => format!("{m}-plet-A"),
        };
        let _ = writeln!(
            out,
            " Excited State {:3}:      {:<13} {:9.4} eV {:8.2} nm  f={:6.4}  <S**2>={:.3}",
            st_idx + 1,
            mult_str,
            st.excitation_energy_ev,
            st.wavelength_nm,
            st.oscillator_strength,
            s2
        );
        // Alpha transitions
        for i in 0..n_occ_a {
            for a in 0..n_virt_a {
                let ia = i * n_virt_a + a;
                let c_exc = st.amplitude_x[ia];
                if c_exc.abs() >= G16_LOG_COEFF_THRESH {
                    let _ = writeln!(
                        out,
                        " {:6}A ->{:3}A       {:9.5}",
                        i + 1,
                        n_occ_a + a + 1,
                        c_exc
                    );
                }
                if !td_res.tda && st.amplitude_y.len() == n_ov_a + n_ov_b {
                    let c_deexc = st.amplitude_y[ia];
                    if c_deexc.abs() >= G16_LOG_COEFF_THRESH {
                        let _ = writeln!(
                            out,
                            " {:6}A <-{:3}A       {:9.5}",
                            i + 1,
                            n_occ_a + a + 1,
                            c_deexc
                        );
                    }
                }
            }
        }
        // Beta transitions
        for i in 0..n_occ_b {
            for a in 0..n_virt_b {
                let ia = n_ov_a + i * n_virt_b + a;
                let c_exc = st.amplitude_x[ia];
                if c_exc.abs() >= G16_LOG_COEFF_THRESH {
                    let _ = writeln!(
                        out,
                        " {:6}B ->{:3}B       {:9.5}",
                        i + 1,
                        n_occ_b + a + 1,
                        c_exc
                    );
                }
                if !td_res.tda && st.amplitude_y.len() == n_ov_a + n_ov_b {
                    let c_deexc = st.amplitude_y[ia];
                    if c_deexc.abs() >= G16_LOG_COEFF_THRESH {
                        let _ = writeln!(
                            out,
                            " {:6}B <-{:3}B       {:9.5}",
                            i + 1,
                            n_occ_b + a + 1,
                            c_deexc
                        );
                    }
                }
            }
        }
        let _ = writeln!(out, " ");
    }
    let _ = writeln!(out, " Normal termination of Gaussian 16");
    Ok(out)
}

/// Atomically writes a closed-shell Gaussian 16 TD-DFT `.log` file for Multiwfn 3.8 Function 18.
pub fn write_g16_tddft_log_atomic(
    path: &Path,
    mol: &Molecule,
    basis: &BasisSet,
    td_res: &TddftResult,
    spherical: bool,
) -> Result<(), CalcError> {
    let text = format_g16_tddft_log(mol, basis, td_res, spherical)?;
    write_text_atomic(path, &text)
}

/// Atomically writes an open-shell Gaussian 16 TD-DFT `.log` file for Multiwfn 3.8 Function 18.
pub fn write_g16_uks_tddft_log_atomic(
    path: &Path,
    mol: &Molecule,
    basis: &BasisSet,
    td_res: &UksTddftResult,
    spherical: bool,
) -> Result<(), CalcError> {
    let text = format_g16_uks_tddft_log(mol, basis, td_res, spherical)?;
    write_text_atomic(path, &text)
}

/// Constructs Multiwfn 3.8's exact Medium-quality 3D grid (`aug3D = 6.0 Bohr`, `ntot = 512000`,
/// `spacing = (Lx * Ly * Lz / 512000)^(1/3)`, `n_q = round(L_q / spacing) + 1`).
fn multiwfn_medium_grid(mol: &Molecule) -> Result<GridSpec, CalcError> {
    if mol.atoms.is_empty() {
        return Err(CalcError::InvalidMolecule(
            "Cannot build Multiwfn hole-electron grid for empty molecule".into(),
        ));
    }
    let aug = 6.0_f64;
    let mut min_c = [f64::INFINITY; 3];
    let mut max_c = [f64::NEG_INFINITY; 3];
    for atom in &mol.atoms {
        for q in 0..3 {
            min_c[q] = min_c[q].min(atom.position_bohr[q]);
            max_c[q] = max_c[q].max(atom.position_bohr[q]);
        }
    }
    let lengths = [
        (max_c[0] - min_c[0]) + 2.0 * aug,
        (max_c[1] - min_c[1]) + 2.0 * aug,
        (max_c[2] - min_c[2]) + 2.0 * aug,
    ];
    let vol = lengths[0] * lengths[1] * lengths[2];
    let spacing = (vol / 512_000.0_f64).cbrt();
    let origin_bohr = [min_c[0] - aug, min_c[1] - aug, min_c[2] - aug];
    let counts = [
        ((lengths[0] / spacing).round() as usize).max(2) + 1,
        ((lengths[1] / spacing).round() as usize).max(2) + 1,
        ((lengths[2] / spacing).round() as usize).max(2) + 1,
    ];
    Ok(GridSpec {
        origin_bohr,
        spacing_bohr: [spacing; 3],
        counts,
    })
}

/// Decomposes hole and electron MO quadratic forms into active AO-basis natural modes `(weight, ao_coeffs)`
/// (`|weight| > 1e-10`), including exact Multiwfn off-diagonal cross terms (`|c_g16| >= 0.01`).
fn build_active_natural_modes_spin_channel(
    mo_coeffs: &[f64],
    stride: usize,
    n_ao: usize,
    n_occ: usize,
    n_virt: usize,
    x_amps: &[f64],
    y_amps: Option<&[f64]>,
    g16_coeff_scale: f64,
) -> Result<(Vec<(f64, Vec<f64>)>, Vec<(f64, Vec<f64>)>), CalcError> {
    if n_occ == 0 || n_virt == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let cross_amp_cut = MULTIWFN_CROSS_COEFF_THRESH / g16_coeff_scale;

    // 1. Hole MO density D_hole (n_occ x n_occ) and Electron MO density D_ele (n_virt x n_virt)
    let mut d_hole = Matrix2D::zeros(n_occ, n_occ);
    let mut d_ele = Matrix2D::zeros(n_virt, n_virt);

    // Exact diagonal local weights
    for i in 0..n_occ {
        for a in 0..n_virt {
            let ia = i * n_virt + a;
            let x = x_amps[ia];
            let y = y_amps.map_or(0.0, |ys| ys[ia]);
            let w = x * x - y * y;
            d_hole.set(i, i, d_hole.get(i, i) + w);
            d_ele.set(a, a, d_ele.get(a, a) + w);
        }
    }

    // Filtered amplitudes for off-diagonal cross terms (i != j and a != b)
    let x_filt: Vec<f64> = x_amps
        .iter()
        .map(|&v| if v.abs() >= cross_amp_cut { v } else { 0.0 })
        .collect();
    let y_filt: Vec<f64> = match y_amps {
        Some(ys) => ys
            .iter()
            .map(|&v| if v.abs() >= cross_amp_cut { v } else { 0.0 })
            .collect(),
        None => vec![0.0; n_occ * n_virt],
    };

    for i in 0..n_occ {
        for j in (i + 1)..n_occ {
            let mut s = 0.0;
            for a in 0..n_virt {
                s += x_filt[i * n_virt + a] * x_filt[j * n_virt + a]
                    - y_filt[i * n_virt + a] * y_filt[j * n_virt + a];
            }
            d_hole.set(i, j, s);
            d_hole.set(j, i, s);
        }
    }
    for a in 0..n_virt {
        for b in (a + 1)..n_virt {
            let mut s = 0.0;
            for i in 0..n_occ {
                s += x_filt[i * n_virt + a] * x_filt[i * n_virt + b]
                    - y_filt[i * n_virt + a] * y_filt[i * n_virt + b];
            }
            d_ele.set(a, b, s);
            d_ele.set(b, a, s);
        }
    }

    let (h_vals, h_vecs) = eigh_sym(&d_hole, 200, 1e-14)?;
    let (e_vals, e_vecs) = eigh_sym(&d_ele, 200, 1e-14)?;

    let mut hole_modes = Vec::new();
    for (k, &lam) in h_vals.iter().enumerate() {
        if lam.abs() > 1e-10 {
            let mut ao_vec = vec![0.0_f64; n_ao];
            for mu in 0..n_ao {
                let row = &mo_coeffs[mu * stride..mu * stride + n_occ];
                let mut s = 0.0;
                for i in 0..n_occ {
                    s += row[i] * h_vecs.get(i, k);
                }
                ao_vec[mu] = s;
            }
            hole_modes.push((lam, ao_vec));
        }
    }

    let mut ele_modes = Vec::new();
    for (k, &lam) in e_vals.iter().enumerate() {
        if lam.abs() > 1e-10 {
            let mut ao_vec = vec![0.0_f64; n_ao];
            for mu in 0..n_ao {
                let row = &mo_coeffs[mu * stride + n_occ..mu * stride + n_occ + n_virt];
                let mut s = 0.0;
                for a in 0..n_virt {
                    s += row[a] * e_vecs.get(a, k);
                }
                ao_vec[mu] = s;
            }
            ele_modes.push((lam, ao_vec));
        }
    }

    Ok((hole_modes, ele_modes))
}

#[derive(Default, Clone, Copy)]
struct GridAccum {
    int_h: f64,
    int_e: f64,
    int_sr: f64,
    m1_h: [f64; 3],
    m2_h: [f64; 3],
    m1_e: [f64; 3],
    m2_e: [f64; 3],
}

impl GridAccum {
    fn merge(mut self, rhs: Self) -> Self {
        self.int_h += rhs.int_h;
        self.int_e += rhs.int_e;
        self.int_sr += rhs.int_sr;
        for q in 0..3 {
            self.m1_h[q] += rhs.m1_h[q];
            self.m2_h[q] += rhs.m2_h[q];
            self.m1_e[q] += rhs.m1_e[q];
            self.m2_e[q] += rhs.m2_e[q];
        }
        self
    }
}

fn integrate_hole_electron_modes(
    mol: &Molecule,
    basis: &BasisSet,
    grid: &GridSpec,
    hole_modes: &[(f64, Vec<f64>)],
    ele_modes: &[(f64, Vec<f64>)],
) -> GridAccum {
    let shells: Vec<PrecomputedShell> = basis
        .shells
        .iter()
        .map(PrecomputedShell::from_shell)
        .collect();
    let [nx, ny, nz] = grid.counts;
    let [ox, oy, oz] = grid.origin_bohr;
    let [sx, sy, sz] = grid.spacing_bohr;
    let dv = sx * sy * sz;

    // Shift moments around molecular geometric center to avoid floating-point variance cancellation
    let inv_n = 1.0 / (mol.atoms.len() as f64);
    let mut ref_c = [0.0_f64; 3];
    for a in &mol.atoms {
        ref_c[0] += a.position_bohr[0] * inv_n;
        ref_c[1] += a.position_bohr[1] * inv_n;
        ref_c[2] += a.position_bohr[2] * inv_n;
    }

    let n_ao = basis.n_ao;
    let n_h = hole_modes.len();
    let n_e = ele_modes.len();
    // Transpose mode coefficients to AO-major `[mu * n_modes + m]` for cache-friendly inner loop
    let mut h_ao_major = vec![0.0_f64; n_ao * n_h];
    let mut h_weights = Vec::with_capacity(n_h);
    for (m, (w, vec_m)) in hole_modes.iter().enumerate() {
        h_weights.push(*w);
        for mu in 0..n_ao {
            h_ao_major[mu * n_h + m] = vec_m[mu];
        }
    }
    let mut e_ao_major = vec![0.0_f64; n_ao * n_e];
    let mut e_weights = Vec::with_capacity(n_e);
    for (m, (w, vec_m)) in ele_modes.iter().enumerate() {
        e_weights.push(*w);
        for mu in 0..n_ao {
            e_ao_major[mu * n_e + m] = vec_m[mu];
        }
    }

    let mut acc = (0..nz)
        .into_par_iter()
        .map(|iz| {
            let z = oz + (iz as f64) * sz;
            let dz_ref = z - ref_c[2];
            let mut loc = GridAccum::default();
            let mut phi_h = vec![0.0_f64; n_h];
            let mut phi_e = vec![0.0_f64; n_e];

            for iy in 0..ny {
                let y = oy + (iy as f64) * sy;
                let dy_ref = y - ref_c[1];

                for ix in 0..nx {
                    let x = ox + (ix as f64) * sx;
                    phi_h.fill(0.0);
                    phi_e.fill(0.0);
                    let mut any_shell = false;

                    for sh in &shells {
                        let dx = x - sh.center[0];
                        let dy = y - sh.center[1];
                        let dz = z - sh.center[2];
                        let r2 = dx * dx + dy * dy + dz * dz;
                        if r2 >= sh.r2_cutoff {
                            continue;
                        }
                        let radial = sh.eval_radial(r2);
                        if radial.abs() < 1e-18 {
                            continue;
                        }
                        any_shell = true;
                        for (ic, &comp) in sh.comps.iter().enumerate() {
                            let chi = radial * sh.comp_scales[ic] * cartesian_monomial(dx, dy, dz, comp);
                            if chi.abs() < 1e-18 {
                                continue;
                            }
                            let mu = sh.ao_offset + ic;
                            let h_row = &h_ao_major[mu * n_h..(mu + 1) * n_h];
                            for m in 0..n_h {
                                phi_h[m] += h_row[m] * chi;
                            }
                            let e_row = &e_ao_major[mu * n_e..(mu + 1) * n_e];
                            for m in 0..n_e {
                                phi_e[m] += e_row[m] * chi;
                            }
                        }
                    }

                    if !any_shell {
                        continue;
                    }

                    let mut rho_h = 0.0_f64;
                    for m in 0..n_h {
                        rho_h += h_weights[m] * phi_h[m] * phi_h[m];
                    }
                    let mut rho_e = 0.0_f64;
                    for m in 0..n_e {
                        rho_e += e_weights[m] * phi_e[m] * phi_e[m];
                    }

                    let dx_ref = x - ref_c[0];
                    let d_ref = [dx_ref, dy_ref, dz_ref];

                    loc.int_h += rho_h;
                    loc.int_e += rho_e;
                    if rho_h > 0.0 && rho_e > 0.0 {
                        loc.int_sr += (rho_h * rho_e).sqrt();
                    }
                    for q in 0..3 {
                        let dq = d_ref[q];
                        let dq2 = dq * dq;
                        loc.m1_h[q] += dq * rho_h;
                        loc.m2_h[q] += dq2 * rho_h;
                        loc.m1_e[q] += dq * rho_e;
                        loc.m2_e[q] += dq2 * rho_e;
                    }
                }
            }
            loc
        })
        .reduce(GridAccum::default, GridAccum::merge);

    acc.int_h *= dv;
    acc.int_e *= dv;
    acc.int_sr *= dv;
    for q in 0..3 {
        acc.m1_h[q] *= dv;
        acc.m2_h[q] *= dv;
        acc.m1_e[q] *= dv;
        acc.m2_e[q] *= dv;
    }
    // Store unshifted first/second moments via ref_c in finalize helper:
    // Actually keep centered moments and return ref_c via finalize!
    acc
}

fn finalize_descriptor(
    mol: &Molecule,
    state: &ExcitedState,
    acc: GridAccum,
    delta_r_bohr: f64,
    mut all_nto_lambdas: Vec<f64>,
) -> HoleElectronDescriptor {
    let inv_n = 1.0 / (mol.atoms.len() as f64);
    let mut ref_c = [0.0_f64; 3];
    for a in &mol.atoms {
        ref_c[0] += a.position_bohr[0] * inv_n;
        ref_c[1] += a.position_bohr[1] * inv_n;
        ref_c[2] += a.position_bohr[2] * inv_n;
    }

    let norm_h = if acc.int_h.abs() > 1e-14 { acc.int_h } else { 1.0 };
    let norm_e = if acc.int_e.abs() > 1e-14 { acc.int_e } else { 1.0 };

    let mut r_h_ang = [0.0_f64; 3];
    let mut r_e_ang = [0.0_f64; 3];
    let mut sig_h_ang = [0.0_f64; 3];
    let mut sig_e_ang = [0.0_f64; 3];
    let mut d_comp_ang = [0.0_f64; 3];
    let mut h_comp_ang = [0.0_f64; 3];

    for q in 0..3 {
        let mu1_h = acc.m1_h[q] / norm_h;
        let mu2_h = acc.m2_h[q] / norm_h;
        let mu1_e = acc.m1_e[q] / norm_e;
        let mu2_e = acc.m2_e[q] / norm_e;

        let rh_bohr = ref_c[q] + mu1_h;
        let re_bohr = ref_c[q] + mu1_e;
        r_h_ang[q] = rh_bohr * BOHR_TO_ANGSTROM;
        r_e_ang[q] = re_bohr * BOHR_TO_ANGSTROM;
        d_comp_ang[q] = (r_e_ang[q] - r_h_ang[q]).abs();

        sig_h_ang[q] = (mu2_h - mu1_h * mu1_h).max(0.0).sqrt() * BOHR_TO_ANGSTROM;
        sig_e_ang[q] = (mu2_e - mu1_e * mu1_e).max(0.0).sqrt() * BOHR_TO_ANGSTROM;
        h_comp_ang[q] = 0.5 * (sig_h_ang[q] + sig_e_ang[q]);
    }

    let d_angstrom = (d_comp_ang[0] * d_comp_ang[0]
        + d_comp_ang[1] * d_comp_ang[1]
        + d_comp_ang[2] * d_comp_ang[2])
        .sqrt();
    let hole_rmsd_norm_angstrom =
        (sig_h_ang[0] * sig_h_ang[0] + sig_h_ang[1] * sig_h_ang[1] + sig_h_ang[2] * sig_h_ang[2])
            .sqrt();
    let electron_rmsd_norm_angstrom =
        (sig_e_ang[0] * sig_e_ang[0] + sig_e_ang[1] * sig_e_ang[1] + sig_e_ang[2] * sig_e_ang[2])
            .sqrt();
    let h_angstrom = 0.5 * (hole_rmsd_norm_angstrom + electron_rmsd_norm_angstrom);
    let h_ct_angstrom = if d_angstrom > 1e-12 {
        (d_comp_ang[0] * h_comp_ang[0]
            + d_comp_ang[1] * h_comp_ang[1]
            + d_comp_ang[2] * h_comp_ang[2])
            / d_angstrom
    } else {
        0.0
    };
    let t_angstrom = d_angstrom - h_ct_angstrom;

    all_nto_lambdas.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    let nto_sum: f64 = all_nto_lambdas.iter().sum();
    let nto_top: Vec<f64> = all_nto_lambdas
        .into_iter()
        .filter(|&v| v >= 1e-4)
        .take(10)
        .collect();

    HoleElectronDescriptor {
        state_index: state.state_index,
        manifold_index: state.manifold_index,
        label: state.label.clone(),
        multiplicity: state.multiplicity,
        hole_integral: acc.int_h,
        electron_integral: acc.int_e,
        sr_index: acc.int_sr,
        hole_centroid_angstrom: r_h_ang,
        electron_centroid_angstrom: r_e_ang,
        d_components_angstrom: d_comp_ang,
        d_angstrom,
        hole_rmsd_angstrom: sig_h_ang,
        hole_rmsd_norm_angstrom,
        electron_rmsd_angstrom: sig_e_ang,
        electron_rmsd_norm_angstrom,
        h_components_angstrom: h_comp_ang,
        h_ct_angstrom,
        h_angstrom,
        t_angstrom,
        delta_r_bohr,
        delta_r_angstrom: delta_r_bohr * BOHR_TO_ANGSTROM,
        nto_eigenvalues: nto_top,
        nto_eigenvalue_sum: nto_sum,
    }
}

fn compute_guido_delta_r_channel(
    ao_dipoles: &[Matrix2D; 3],
    mo_coeffs: &[f64],
    stride: usize,
    n_ao: usize,
    n_occ: usize,
    n_virt: usize,
    x_amps: &[f64],
    y_amps: Option<&[f64]>,
) -> (f64, f64) {
    let n_mo = n_occ + n_virt;
    // Diagonal MO centroids <p | r_q | p> for p = 0..n_mo
    let mut mo_pos = vec![[0.0_f64; 3]; n_mo];
    for q in 0..3 {
        let d_ao = &ao_dipoles[q];
        for p in 0..n_mo {
            let mut sum = 0.0;
            for mu in 0..n_ao {
                let c_mu = mo_coeffs[mu * stride + p];
                if c_mu.abs() < 1e-16 {
                    continue;
                }
                let mut row_s = 0.0;
                for nu in 0..n_ao {
                    row_s += d_ao.get(mu, nu) * mo_coeffs[nu * stride + p];
                }
                sum += c_mu * row_s;
            }
            mo_pos[p][q] = sum;
        }
    }

    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for i in 0..n_occ {
        let ri = mo_pos[i];
        for a in 0..n_virt {
            let ra = mo_pos[n_occ + a];
            let ia = i * n_virt + a;
            let k_ia = x_amps[ia] + y_amps.map_or(0.0, |ys| ys[ia]);
            let w = k_ia * k_ia;
            if w > 1e-18 {
                let dx = ra[0] - ri[0];
                let dy = ra[1] - ri[1];
                let dz = ra[2] - ri[2];
                num += w * (dx * dx + dy * dy + dz * dz).sqrt();
                den += w;
            }
        }
    }
    (num, den)
}

/// Evaluates native Rust Multiwfn-compatible Hole-Electron & NTO quantitative descriptors
/// for a closed-shell excited state `state`.
pub fn compute_hole_electron_analysis(
    mol: &Molecule,
    basis: &BasisSet,
    td_res: &TddftResult,
    state: &ExcitedState,
) -> Result<HoleElectronDescriptor, CalcError> {
    let wfn = &td_res.scf_wavefunction;
    let n_ao = basis.n_ao;
    let n_occ = td_res.n_occ;
    let n_virt = td_res.n_virt;
    let stride = wfn.mo_row_stride().ok_or_else(|| {
        CalcError::InvalidMolecule("Inconsistent MO stride in compute_hole_electron_analysis".into())
    })?;
    if state.amplitude_x.len() != n_occ * n_virt {
        return Err(CalcError::InvalidMolecule(format!(
            "State {} missing full OV amplitudes for Hole-Electron analysis",
            state.label
        )));
    }
    let y_opt = if !td_res.tda && state.amplitude_y.len() == n_occ * n_virt {
        Some(state.amplitude_y.as_slice())
    } else {
        None
    };

    let grid = multiwfn_medium_grid(mol)?;
    let (hole_modes, ele_modes) = build_active_natural_modes_spin_channel(
        &wfn.mo_coefficients,
        stride,
        n_ao,
        n_occ,
        n_virt,
        &state.amplitude_x,
        y_opt,
        std::f64::consts::FRAC_1_SQRT_2,
    )?;
    let acc = integrate_hole_electron_modes(mol, basis, &grid, &hole_modes, &ele_modes);

    let ao_dip = compute_ao_dipole_matrices(basis);
    let (num, den) = compute_guido_delta_r_channel(
        &ao_dip,
        &wfn.mo_coefficients,
        stride,
        n_ao,
        n_occ,
        n_virt,
        &state.amplitude_x,
        y_opt,
    );
    let delta_r_bohr = if den > 1e-16 { num / den } else { 0.0 };

    let mut t_mat = Matrix2D::zeros(n_occ, n_virt);
    t_mat.data.copy_from_slice(&state.amplitude_x);
    let (_, _, lambdas) = svd_transition_matrix(&t_mat)?;

    Ok(finalize_descriptor(mol, state, acc, delta_r_bohr, lambdas))
}

/// Evaluates native Rust Multiwfn-compatible Hole-Electron & NTO quantitative descriptors
/// for an open-shell unrestricted excited state `state`.
pub fn compute_uks_hole_electron_analysis(
    mol: &Molecule,
    basis: &BasisSet,
    td_res: &UksTddftResult,
    state: &ExcitedState,
) -> Result<HoleElectronDescriptor, CalcError> {
    let wfn = &td_res.scf_wavefunction;
    let n_ao = basis.n_ao;
    let n_mo = wfn.mo_energies_alpha.len();
    let stride = if wfn.mo_coefficients_alpha.len() == n_ao * n_ao {
        n_ao
    } else if wfn.mo_coefficients_alpha.len() == n_ao * n_mo {
        n_mo
    } else {
        return Err(CalcError::InvalidMolecule(
            "Inconsistent UHF MO stride in compute_uks_hole_electron_analysis".into(),
        ));
    };
    let n_ov_a = td_res.n_occ_alpha * td_res.n_virt_alpha;
    let n_ov_b = td_res.n_occ_beta * td_res.n_virt_beta;
    if state.amplitude_x.len() != n_ov_a + n_ov_b {
        return Err(CalcError::InvalidMolecule(format!(
            "UKS state {} missing full OV amplitudes",
            state.label
        )));
    }
    let ya_opt = if !td_res.tda && state.amplitude_y.len() == n_ov_a + n_ov_b {
        Some(&state.amplitude_y[..n_ov_a])
    } else {
        None
    };
    let yb_opt = if !td_res.tda && state.amplitude_y.len() == n_ov_a + n_ov_b {
        Some(&state.amplitude_y[n_ov_a..])
    } else {
        None
    };

    let (mut h_modes, mut e_modes) = build_active_natural_modes_spin_channel(
        &wfn.mo_coefficients_alpha,
        stride,
        n_ao,
        td_res.n_occ_alpha,
        td_res.n_virt_alpha,
        &state.amplitude_x[..n_ov_a],
        ya_opt,
        1.0,
    )?;
    let (hb_modes, eb_modes) = build_active_natural_modes_spin_channel(
        &wfn.mo_coefficients_beta,
        stride,
        n_ao,
        td_res.n_occ_beta,
        td_res.n_virt_beta,
        &state.amplitude_x[n_ov_a..],
        yb_opt,
        1.0,
    )?;
    h_modes.extend(hb_modes);
    e_modes.extend(eb_modes);

    let grid = multiwfn_medium_grid(mol)?;
    let acc = integrate_hole_electron_modes(mol, basis, &grid, &h_modes, &e_modes);

    let ao_dip = compute_ao_dipole_matrices(basis);
    let (num_a, den_a) = compute_guido_delta_r_channel(
        &ao_dip,
        &wfn.mo_coefficients_alpha,
        stride,
        n_ao,
        td_res.n_occ_alpha,
        td_res.n_virt_alpha,
        &state.amplitude_x[..n_ov_a],
        ya_opt,
    );
    let (num_b, den_b) = compute_guido_delta_r_channel(
        &ao_dip,
        &wfn.mo_coefficients_beta,
        stride,
        n_ao,
        td_res.n_occ_beta,
        td_res.n_virt_beta,
        &state.amplitude_x[n_ov_a..],
        yb_opt,
    );
    let delta_r_bohr = if den_a + den_b > 1e-16 {
        (num_a + num_b) / (den_a + den_b)
    } else {
        0.0
    };

    let mut ta = Matrix2D::zeros(td_res.n_occ_alpha, td_res.n_virt_alpha);
    ta.data.copy_from_slice(&state.amplitude_x[..n_ov_a]);
    let (_, _, mut lam_all) = svd_transition_matrix(&ta)?;
    if n_ov_b > 0 {
        let mut tb = Matrix2D::zeros(td_res.n_occ_beta, td_res.n_virt_beta);
        tb.data.copy_from_slice(&state.amplitude_x[n_ov_a..]);
        let (_, _, lam_b) = svd_transition_matrix(&tb)?;
        lam_all.extend(lam_b);
    }

    Ok(finalize_descriptor(mol, state, acc, delta_r_bohr, lam_all))
}

#[cfg(test)]
mod tests {
    use super::*;
    use calchem_dft::{GridLevel, XcFunctional};
    use calchem_model::{Atom, ScfOptions};
    use calchem_tddft::{run_tddft, SpinManifold, TddftOptions};

    #[test]
    fn test_nto_fchk_g16_log_and_hole_electron_parity() {
        let ch2o = Molecule::new(
            vec![
                Atom::from_angstrom("C", [0.000000, 0.000000, -0.529000]).unwrap(),
                Atom::from_angstrom("O", [0.000000, 0.000000, 0.677000]).unwrap(),
                Atom::from_angstrom("H", [0.000000, 0.935000, -1.109000]).unwrap(),
                Atom::from_angstrom("H", [0.000000, -0.935000, -1.109000]).unwrap(),
            ],
            0,
            1,
        );
        let basis = BasisSet::from_name("6-31g(d,p)", &ch2o).unwrap();
        let mut scf_opts = ScfOptions::default();
        scf_opts.spherical = false;
        scf_opts.conv_energy = 1e-11;
        scf_opts.conv_density = 1e-10;
        let td_opts = TddftOptions {
            n_states: 3,
            tda: false,
            manifold: SpinManifold::Singlet,
            grid_level: GridLevel::Fine,
            max_iter: 100,
            conv_tol: 1e-8,
            force_davidson: false,
            scf_options: scf_opts,
        };
        let td_res = run_tddft(&ch2o, &basis, Some(XcFunctional::B3lyp), &td_opts).unwrap();
        let s1 = &td_res.states[0];

        // 1. Native Hole-Electron descriptor
        let he = compute_hole_electron_analysis(&ch2o, &basis, &td_res, s1).unwrap();
        assert!((he.hole_integral - 1.0).abs() < 2e-3);
        assert!((he.electron_integral - 1.0).abs() < 2e-3);
        assert!(he.sr_index > 0.45 && he.sr_index < 0.60);

        // 2. Write .fchk (with Total CI Density), NTO .fchk, and G16 .log
        let tmp_dir = std::env::temp_dir().join(format!("calchem_m4_mwfn_{}", std::process::id()));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let fchk_path = tmp_dir.join("ch2o_td.fchk");
        let nto_path = tmp_dir.join("ch2o_nto.fchk");
        let log_path = tmp_dir.join("ch2o_td.log");

        let meta = FchkMetadata {
            title: "CH2O TD-B3LYP".into(),
            job_type: "TD".into(),
            method_label: "RB3LYP".into(),
            basis_name: "6-31G(d,p)".into(),
            spherical: false,
            total_energy_hartree: Some(s1.total_energy_hartree),
            ci_total_density_cart: Some(td_res.scf_wavefunction.density_alpha.clone()),
            ci_spin_density_cart: None,
        };
        write_fchk_atomic(
            &fchk_path,
            &ch2o,
            &basis,
            FchkWavefunction::Restricted(&td_res.scf_wavefunction),
            &meta,
        )
        .unwrap();
        let lambdas = write_nto_fchk_atomic(&nto_path, &ch2o, &basis, &td_res, s1, &meta).unwrap();
        write_g16_tddft_log_atomic(&log_path, &ch2o, &basis, &td_res, false).unwrap();

        let fchk_txt = std::fs::read_to_string(&fchk_path).unwrap();
        assert!(fchk_txt.contains("Total CI Density"));
        let nto_txt = std::fs::read_to_string(&nto_path).unwrap();
        assert!(nto_txt.contains("Alpha Orbital Energies"));
        assert!(lambdas[0] > 0.99);

        // 3. Optional live Multiwfn 3.8 Function 18 -> 1 & 18 -> 6 cross-check when MULTIWFN_BIN is set
        if let Ok(mwfn_bin) = std::env::var("MULTIWFN_BIN") {
            if Path::new(&mwfn_bin).exists() {
                use std::io::Write;
                use std::process::{Command, Stdio};
                let mut child = Command::new(&mwfn_bin)
                    .arg(&fchk_path)
                    .arg("-silent")
                    .current_dir(&tmp_dir)
                    .stdin(Stdio::piped())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped())
                    .spawn()
                    .unwrap();
                let stdin_payload = format!(
                    "18\n1\n{}\n1\n1\n2\n0\n0\n0\nq\n",
                    log_path.display()
                );
                child
                    .stdin
                    .as_mut()
                    .unwrap()
                    .write_all(stdin_payload.as_bytes())
                    .unwrap();
                let output = child.wait_with_output().unwrap();
                let stdout = String::from_utf8_lossy(&output.stdout);
                assert!(
                    output.status.success(),
                    "Multiwfn 18->1 exited non-zero: {stdout}"
                );

                let parse_after = |needle: &str| -> f64 {
                    let line = stdout
                        .lines()
                        .find(|l| l.contains(needle))
                        .unwrap_or_else(|| panic!("Missing '{needle}' in Multiwfn output"));
                    let after = line.split(needle).nth(1).unwrap();
                    after
                        .split_whitespace()
                        .next()
                        .unwrap()
                        .parse::<f64>()
                        .unwrap()
                };
                let mwfn_sr = parse_after("Sr index (integral of Sr function):");
                let mwfn_d = parse_after("D index:");
                let mwfn_h = parse_after("H index:");
                eprintln!(
                    "[Multiwfn Parity] Sr: CalChem={:.5} Multiwfn={:.5} | D: CalChem={:.4} Multiwfn={:.4} | H: CalChem={:.4} Multiwfn={:.4}",
                    he.sr_index, mwfn_sr, he.d_angstrom, mwfn_d, he.h_angstrom, mwfn_h
                );
                // Multiwfn prints Sr to 5 decimals and D/H to 3 decimals (0.001 A rounding)
                assert!((he.sr_index - mwfn_sr).abs() < 1e-4, "Sr mismatch vs Multiwfn");
                assert!((he.d_angstrom - mwfn_d).abs() < 6e-4, "D mismatch vs Multiwfn (3-dec print)");
                assert!((he.h_angstrom - mwfn_h).abs() < 6e-4, "H mismatch vs Multiwfn (3-dec print)");
            }
        }

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}
