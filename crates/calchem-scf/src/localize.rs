//! Occupied orbital localization for local linear-scaling correlation methods (`DLPNO`).
//!
//! Supports:
//! - **Pipek–Mezey** (default): maximizes $\sum_i \sum_A (Q^A_{ii})^2$ using Löwdin
//!   orthogonalized atomic populations $S^{1/2}\Pi_A S^{1/2}$ to avoid Mulliken breakdown
//!   on diffuse basis sets.
//! - **Foster–Boys**: maximizes $\sum_i |\langle i | \mathbf{r} | i \rangle|^2$ using exact
//!   one-electron dipole integrals.
//!
//! Both methods use Jacobi $2 \times 2$ rotation sweeps converging the maximum rotation
//! angle below `1e-10` and strictly verifying orthogonality $\|U^T U - I\|_\infty < 10^{-12}$.

use calchem_basis::BasisSet;
use calchem_int::compute_dipole_ao;
use calchem_model::{CalcError, Molecule};
use calchem_tensor::{eigh_symmetric, gemm_nn_into, gemm_tn_into, Matrix2D};
use serde::{Deserialize, Serialize};

/// Occupied orbital localization scheme.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LocalizationMethod {
    /// Pipek–Mezey with Löwdin orthogonalized atomic populations (default).
    #[default]
    PipekMezey,
    /// Foster–Boys dipole-variance minimization.
    FosterBoys,
}

impl LocalizationMethod {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::PipekMezey => "pm",
            Self::FosterBoys => "boys",
        }
    }

    pub fn from_name(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "pm" | "pipek-mezey" | "pipekmezey" | "lowdin-pm" => Ok(Self::PipekMezey),
            "boys" | "foster-boys" | "fosterboys" | "fb" => Ok(Self::FosterBoys),
            other => Err(format!(
                "Unknown --localize method '{other}'; expected pm or boys"
            )),
        }
    }
}

/// Output and diagnostic metrics from occupied orbital localization.
#[derive(Debug, Clone)]
pub struct LocalizationResult {
    pub method: LocalizationMethod,
    /// Localized occupied MO coefficients (`n_ao × n_occ_corr`).
    pub c_lmo: Matrix2D,
    /// Orthogonal rotation matrix (`n_occ_corr × n_occ_corr`), `C_lmo = C_occ_act * U`.
    pub u_rot: Matrix2D,
    /// Non-diagonal LMO Fock matrix (`n_occ_corr × n_occ_corr`), `U^T diag(eps_occ_act) U`.
    pub f_lmo: Matrix2D,
    /// Diagonal Löwdin atomic populations `lowdin_atom_pop[i][atom]`.
    pub lowdin_atom_pop: Vec<Vec<f64>>,
    /// Mean inverse participation ratio `1 / sum_A (Q^A_{ii})^2` across LMOs.
    pub avg_atoms_per_lmo: f64,
    /// Mean Löwdin-weighted RMS spatial radius (Bohr) across LMOs.
    pub avg_spread_bohr: f64,
    /// Maximum entrywise orthogonality error `||U^T U - I||_inf`.
    pub unitarity_err_inf: f64,
    /// Number of Jacobi sweeps executed.
    pub sweeps: usize,
    /// Whether max Jacobi rotation angle fell below `1e-10`.
    pub converged: bool,
}

/// Computes `S^{1/2}` (`n_ao × n_ao`) from the symmetric AO overlap matrix `s_ao`,
/// clamping tiny negative numerical eigenvalues to `0.0`.
pub fn compute_overlap_sqrt(s_ao: &Matrix2D) -> Result<Matrix2D, CalcError> {
    let n = s_ao.rows;
    let eig = eigh_symmetric(s_ao)?;
    let mut u_scaled = vec![0.0f64; n * n];
    for r in 0..n {
        for k in 0..n {
            let ev = eig.eigenvalues[k].max(0.0).sqrt();
            u_scaled[r * n + k] = eig.eigenvectors.get(r, k) * ev;
        }
    }
    let mut s_half = Matrix2D::zeros(n, n);
    gemm_nt_into_local(n, n, n, &u_scaled, &eig.eigenvectors.data, &mut s_half.data);
    // Symmetrize to machine precision
    for i in 0..n {
        for j in (i + 1)..n {
            let v = 0.5 * (s_half.get(i, j) + s_half.get(j, i));
            s_half.set(i, j, v);
            s_half.set(j, i, v);
        }
    }
    Ok(s_half)
}

#[inline]
fn gemm_nt_into_local(m: usize, n: usize, k: usize, a: &[f64], b: &[f64], out: &mut [f64]) {
    calchem_tensor::gemm_nt_into(m, n, k, a, b, out);
}

/// Computes Löwdin atomic populations `Q^A_{ii}` and locality diagnostics from `X = S^{1/2} C`.
fn lowdin_diagnostics(
    mol: &Molecule,
    atom_aos: &[Vec<usize>],
    x_mat: &Matrix2D,
) -> (Vec<Vec<f64>>, f64, f64) {
    let n_o = x_mat.cols;
    let n_atoms = mol.atoms.len();
    let mut pops = vec![vec![0.0f64; n_atoms]; n_o];
    if n_o == 0 || n_atoms == 0 {
        return (pops, 0.0, 0.0);
    }

    let mut sum_ipr = 0.0f64;
    let mut sum_spread = 0.0f64;
    for i in 0..n_o {
        let mut norm_q = 0.0f64;
        let mut q2_sum = 0.0f64;
        let mut r_avg = [0.0f64; 3];
        for (a, aos) in atom_aos.iter().enumerate() {
            let mut q = 0.0f64;
            for &mu in aos {
                let val = x_mat.get(mu, i);
                q += val * val;
            }
            pops[i][a] = q;
            norm_q += q;
            q2_sum += q * q;
            let pos = mol.atoms[a].position_bohr;
            r_avg[0] += q * pos[0];
            r_avg[1] += q * pos[1];
            r_avg[2] += q * pos[2];
        }
        let ipr = if q2_sum > 1e-18 { 1.0 / q2_sum } else { n_atoms as f64 };
        sum_ipr += ipr;
        let inv_n = if norm_q > 1e-14 { 1.0 / norm_q } else { 1.0 };
        r_avg[0] *= inv_n;
        r_avg[1] *= inv_n;
        r_avg[2] *= inv_n;
        let mut var = 0.0f64;
        for (a, atom) in mol.atoms.iter().enumerate() {
            let q = pops[i][a].max(0.0) * inv_n;
            let dx = atom.position_bohr[0] - r_avg[0];
            let dy = atom.position_bohr[1] - r_avg[1];
            let dz = atom.position_bohr[2] - r_avg[2];
            var += q * (dx * dx + dy * dy + dz * dz);
        }
        sum_spread += var.max(0.0).sqrt();
    }
    (pops, sum_ipr / n_o as f64, sum_spread / n_o as f64)
}

/// Checks `||U^T U - I||_inf`.
fn unitarity_error_inf(u: &Matrix2D) -> f64 {
    let n = u.rows;
    debug_assert_eq!(n, u.cols);
    let mut max_err = 0.0f64;
    for i in 0..n {
        for j in i..n {
            let mut dot = 0.0f64;
            for k in 0..n {
                dot += u.get(k, i) * u.get(k, j);
            }
            let target = if i == j { 1.0 } else { 0.0 };
            max_err = max_err.max((dot - target).abs());
        }
    }
    max_err
}

/// Builds the Fock matrix in the localized MO basis: `F_lmo = U^T diag(eps) U`.
fn build_f_lmo(u: &Matrix2D, eps: &[f64]) -> Matrix2D {
    let n = u.rows;
    let mut f = Matrix2D::zeros(n, n);
    for i in 0..n {
        for j in i..n {
            let mut acc = 0.0f64;
            for k in 0..n {
                acc += u.get(k, i) * eps[k] * u.get(k, j);
            }
            f.set(i, j, acc);
            f.set(j, i, acc);
        }
    }
    f
}

/// Localizes active valence occupied orbitals (`c_occ_act`, shape `n_ao × n_o`)
/// using Jacobi $2 \times 2$ sweeps for Pipek–Mezey (Löwdin) or Foster–Boys.
pub fn localize_occupied_orbitals(
    mol: &Molecule,
    basis: &BasisSet,
    s_ao: &Matrix2D,
    c_occ_act: &Matrix2D,
    eps_occ_act: &[f64],
    method: LocalizationMethod,
) -> Result<LocalizationResult, CalcError> {
    let n_ao = basis.n_ao;
    let n_o = c_occ_act.cols;
    let n_atoms = mol.atoms.len();
    if c_occ_act.rows != n_ao || eps_occ_act.len() != n_o {
        return Err(CalcError::LinearAlgebra(
            "localize_occupied_orbitals: dimension mismatch".into(),
        ));
    }

    // Per-atom AO lists
    let mut atom_aos = vec![Vec::new(); n_atoms];
    for sh in &basis.shells {
        if sh.atom_index < n_atoms {
            for mu in sh.ao_offset..sh.ao_offset + sh.n_functions() {
                atom_aos[sh.atom_index].push(mu);
            }
        }
    }

    // S^{1/2} and X_can = S^{1/2} C_occ_act
    let s_half = compute_overlap_sqrt(s_ao)?;
    let mut x_can = Matrix2D::zeros(n_ao, n_o);
    if n_o > 0 {
        gemm_nn_into(n_ao, n_o, n_ao, &s_half.data, &c_occ_act.data, &mut x_can.data);
    }

    if n_o <= 1 {
        let u_rot = Matrix2D::identity(n_o);
        let f_lmo = build_f_lmo(&u_rot, eps_occ_act);
        let (lowdin_atom_pop, avg_atoms_per_lmo, avg_spread_bohr) =
            lowdin_diagnostics(mol, &atom_aos, &x_can);
        return Ok(LocalizationResult {
            method,
            c_lmo: c_occ_act.clone(),
            u_rot,
            f_lmo,
            lowdin_atom_pop,
            avg_atoms_per_lmo,
            avg_spread_bohr,
            unitarity_err_inf: 0.0,
            sweeps: 0,
            converged: true,
        });
    }

    // Build symmetric operator matrices M^k in the active occupied MO basis
    let mut ops: Vec<Vec<f64>> = match method {
        LocalizationMethod::PipekMezey => {
            let mut list = Vec::with_capacity(n_atoms);
            for aos in &atom_aos {
                if aos.is_empty() {
                    continue;
                }
                let mut m = vec![0.0f64; n_o * n_o];
                for i in 0..n_o {
                    for j in i..n_o {
                        let mut acc = 0.0f64;
                        for &mu in aos {
                            acc += x_can.get(mu, i) * x_can.get(mu, j);
                        }
                        m[i * n_o + j] = acc;
                        m[j * n_o + i] = acc;
                    }
                }
                list.push(m);
            }
            list
        }
        LocalizationMethod::FosterBoys => {
            let dip_ao = compute_dipole_ao(basis, [0.0, 0.0, 0.0]);
            let mut list = Vec::with_capacity(3);
            let mut tmp = vec![0.0f64; n_ao * n_o];
            for d_mat in &dip_ao {
                gemm_nn_into(n_ao, n_o, n_ao, &d_mat.data, &c_occ_act.data, &mut tmp);
                let mut m = vec![0.0f64; n_o * n_o];
                gemm_tn_into(n_o, n_o, n_ao, &c_occ_act.data, &tmp, &mut m);
                // Symmetrize
                for i in 0..n_o {
                    for j in (i + 1)..n_o {
                        let v = 0.5 * (m[i * n_o + j] + m[j * n_o + i]);
                        m[i * n_o + j] = v;
                        m[j * n_o + i] = v;
                    }
                }
                list.push(m);
            }
            list
        }
    };

    // Unified Jacobi 2x2 maximization of sum_i sum_k (M^k_{ii})^2
    let mut u_rot = Matrix2D::identity(n_o);
    let max_sweeps = 500usize;
    let tol_angle = 1e-10_f64;
    let mut sweeps = 0usize;
    let mut converged = false;

    for sweep in 1..=max_sweeps {
        sweeps = sweep;
        let mut max_angle = 0.0f64;
        for i in 0..n_o {
            for j in (i + 1)..n_o {
                let mut a_ij = 0.0f64;
                let mut b_ij = 0.0f64;
                for m in &ops {
                    let mii = m[i * n_o + i];
                    let mjj = m[j * n_o + j];
                    let mij = m[i * n_o + j];
                    let diff = mii - mjj;
                    a_ij += mij * mij - 0.25 * diff * diff;
                    b_ij += mij * diff;
                }
                let r = (a_ij * a_ij + b_ij * b_ij).sqrt();
                if r < 1e-16 {
                    continue;
                }
                let gamma = 0.25 * b_ij.atan2(-a_ij);
                if gamma.abs() > max_angle {
                    max_angle = gamma.abs();
                }
                if gamma.abs() <= 1e-15 {
                    continue;
                }
                let (s, c) = gamma.sin_cos();

                // Rotate columns (i, j) of U: U[:, i]' = c*U[:, i] + s*U[:, j], U[:, j]' = -s*U[:, i] + c*U[:, j]
                for row in 0..n_o {
                    let ui = u_rot.get(row, i);
                    let uj = u_rot.get(row, j);
                    u_rot.set(row, i, c * ui + s * uj);
                    u_rot.set(row, j, -s * ui + c * uj);
                }

                // Congruent update M' = R^T M R for each operator matrix
                for m in &mut ops {
                    // First update columns (i, j)
                    for row in 0..n_o {
                        let mi = m[row * n_o + i];
                        let mj = m[row * n_o + j];
                        m[row * n_o + i] = c * mi + s * mj;
                        m[row * n_o + j] = -s * mi + c * mj;
                    }
                    // Then update rows (i, j)
                    for col in 0..n_o {
                        let mi = m[i * n_o + col];
                        let mj = m[j * n_o + col];
                        m[i * n_o + col] = c * mi + s * mj;
                        m[j * n_o + col] = -s * mi + c * mj;
                    }
                    // Preserve exact symmetry on diagonal/off-diagonal pair
                    let m_ij = 0.5 * (m[i * n_o + j] + m[j * n_o + i]);
                    m[i * n_o + j] = m_ij;
                    m[j * n_o + i] = m_ij;
                }
            }
        }
        if max_angle < tol_angle {
            converged = true;
            break;
        }
    }

    // Deterministic column sign convention (largest-magnitude entry positive)
    for col in 0..n_o {
        let mut best_row = 0usize;
        let mut best_abs = -1.0f64;
        for row in 0..n_o {
            let av = u_rot.get(row, col).abs();
            if av > best_abs {
                best_abs = av;
                best_row = row;
            }
        }
        if u_rot.get(best_row, col) < 0.0 {
            for row in 0..n_o {
                let v = u_rot.get(row, col);
                u_rot.set(row, col, -v);
            }
        }
    }

    let unitarity_err_inf = unitarity_error_inf(&u_rot);
    if unitarity_err_inf >= 1e-12 {
        return Err(CalcError::LinearAlgebra(format!(
            "Orbital localization orthogonality violated: ||U^T U - I||_inf = {unitarity_err_inf:.3e} >= 1e-12"
        )));
    }

    let mut c_lmo = Matrix2D::zeros(n_ao, n_o);
    gemm_nn_into(n_ao, n_o, n_o, &c_occ_act.data, &u_rot.data, &mut c_lmo.data);
    let f_lmo = build_f_lmo(&u_rot, eps_occ_act);

    let mut x_lmo = Matrix2D::zeros(n_ao, n_o);
    gemm_nn_into(n_ao, n_o, n_o, &x_can.data, &u_rot.data, &mut x_lmo.data);
    let (lowdin_atom_pop, avg_atoms_per_lmo, avg_spread_bohr) =
        lowdin_diagnostics(mol, &atom_aos, &x_lmo);

    Ok(LocalizationResult {
        method,
        c_lmo,
        u_rot,
        f_lmo,
        lowdin_atom_pop,
        avg_atoms_per_lmo,
        avg_spread_bohr,
        unitarity_err_inf,
        sweeps,
        converged,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mp2::default_frozen_core_orbitals;
    use crate::rhf::rhf;
    use calchem_int::compute_overlap;
    use calchem_model::{Atom, ScfOptions};

    fn water_mol() -> Molecule {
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

    fn ethane_mol() -> Molecule {
        Molecule::new(
            vec![
                Atom::from_angstrom("C", [-0.768, 0.0, 0.0]).unwrap(),
                Atom::from_angstrom("C", [0.768, 0.0, 0.0]).unwrap(),
                Atom::from_angstrom("H", [-1.164, 1.022, 0.0]).unwrap(),
                Atom::from_angstrom("H", [-1.164, -0.511, 0.885]).unwrap(),
                Atom::from_angstrom("H", [-1.164, -0.511, -0.885]).unwrap(),
                Atom::from_angstrom("H", [1.164, -1.022, 0.0]).unwrap(),
                Atom::from_angstrom("H", [1.164, 0.511, 0.885]).unwrap(),
                Atom::from_angstrom("H", [1.164, 0.511, -0.885]).unwrap(),
            ],
            0,
            1,
        )
    }

    fn extract_occ_act(
        wfn: &calchem_model::ScfWavefunction,
        n_core: usize,
        n_occ: usize,
    ) -> Matrix2D {
        let stride = wfn.mo_row_stride().unwrap_or(wfn.n_ao);
        let n_o = n_occ - n_core;
        let mut c = Matrix2D::zeros(wfn.n_ao, n_o);
        for mu in 0..wfn.n_ao {
            for i in 0..n_o {
                c.set(mu, i, wfn.mo_coefficients[mu * stride + n_core + i]);
            }
        }
        c
    }

    fn boys_functional(basis: &BasisSet, c: &Matrix2D) -> f64 {
        let dip = compute_dipole_ao(basis, [0.0, 0.0, 0.0]);
        let n_ao = basis.n_ao;
        let n_o = c.cols;
        let mut tmp = vec![0.0f64; n_ao * n_o];
        let mut m = vec![0.0f64; n_o * n_o];
        let mut total = 0.0f64;
        for d in &dip {
            gemm_nn_into(n_ao, n_o, n_ao, &d.data, &c.data, &mut tmp);
            gemm_tn_into(n_o, n_o, n_ao, &c.data, &tmp, &mut m);
            for i in 0..n_o {
                let mii = m[i * n_o + i];
                total += mii * mii;
            }
        }
        total
    }

    #[test]
    fn test_localize_pm_and_boys_h2o_and_c2h6() {
        for (name, mol) in [("H2O", water_mol()), ("C2H6", ethane_mol())] {
            let basis = BasisSet::from_name("def2-SVP", &mol).unwrap();
            let scf_opts = ScfOptions {
                spherical: true,
                conv_energy: 1e-11,
                conv_density: 1e-9,
                direct: Some(true),
                ..Default::default()
            };
            let wfn = rhf(&mol, &basis, &scf_opts).unwrap();
            let n_occ = wfn.mo_occupations.iter().filter(|&&o| o > 0.5).count();
            let n_core = default_frozen_core_orbitals(&mol, &basis);
            let c_occ = extract_occ_act(&wfn, n_core, n_occ);
            let eps_occ = &wfn.mo_energies[n_core..n_occ];
            let s_ao = compute_overlap(&basis);

            let s_half = compute_overlap_sqrt(&s_ao).unwrap();
            let mut x_can = Matrix2D::zeros(basis.n_ao, n_occ - n_core);
            gemm_nn_into(basis.n_ao, n_occ - n_core, basis.n_ao, &s_half.data, &c_occ.data, &mut x_can.data);
            let mut atom_aos = vec![Vec::new(); mol.atoms.len()];
            for sh in &basis.shells {
                for mu in sh.ao_offset..sh.ao_offset + sh.n_functions() {
                    atom_aos[sh.atom_index].push(mu);
                }
            }
            let (_, can_atoms, _) = lowdin_diagnostics(&mol, &atom_aos, &x_can);
            let can_boys = boys_functional(&basis, &c_occ);
            let tr_eps: f64 = eps_occ.iter().sum();

            for method in [LocalizationMethod::PipekMezey, LocalizationMethod::FosterBoys] {
                let res = localize_occupied_orbitals(&mol, &basis, &s_ao, &c_occ, eps_occ, method).unwrap();
                assert!(res.converged, "{name} {method:?} did not converge");
                assert!(
                    res.unitarity_err_inf < 1e-12,
                    "{name} {method:?} unitarity error {:.3e}",
                    res.unitarity_err_inf
                );
                let tr_f: f64 = (0..res.f_lmo.rows).map(|i| res.f_lmo.get(i, i)).sum();
                assert!(
                    (tr_f - tr_eps).abs() < 1e-11,
                    "{name} {method:?} trace mismatch: {tr_f} vs {tr_eps}"
                );
                assert!(
                    res.avg_atoms_per_lmo < can_atoms + 1e-6,
                    "{name} {method:?} did not localize: {:.3} vs {:.3}",
                    res.avg_atoms_per_lmo,
                    can_atoms
                );
                if method == LocalizationMethod::FosterBoys {
                    let loc_boys = boys_functional(&basis, &res.c_lmo);
                    assert!(
                        loc_boys >= can_boys - 1e-9,
                        "{name} Boys functional decreased: {loc_boys} < {can_boys}"
                    );
                }
            }
        }
    }
}
