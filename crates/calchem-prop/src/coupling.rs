//! Donor–Acceptor Dimer Marcus Electronic Coupling ($V_{DA}$) via Fragment Orbital Projection
//! (Valeev, Coropceanu, da Silva Filho, Salman & Brédas, *J. Am. Chem. Soc.* **2006**, *128*, 9882;
//! Baumeier, Kirkpatrick & Andrienko, *Phys. Chem. Chem. Phys.* **2010**, *12*, 11103).
//!
//! Projects converged monomer localized orbitals $|\phi_A\rangle, |\phi_B\rangle$ onto the converged
//! dimer Kohn-Sham / Hartree-Fock Hamiltonian $\hat{F}_{\text{dimer}}$ and overlap $\hat{S}_{\text{dimer}}$,
//! then applies symmetric Löwdin orthogonalization $\mathbf{H}^{\text{eff}} = \mathbf{S}^{-1/2} \mathbf{J} \mathbf{S}^{-1/2}$
//! to extract hole-transfer (`HOMO_A <-> HOMO_B`), electron-transfer (`LUMO_A <-> LUMO_B`), and
//! frontier-window transfer integrals $V_{DA}$ with optional Boys–Bernardi Counterpoise ghost-atom basis.

use calchem_basis::BasisSet;
use calchem_dft::{GridLevel, XcFunctional};
use calchem_model::{CalcError, Molecule, ScfOptions, ScfWavefunction};
use calchem_scf::{rhf, rks};
use calchem_tddft::HARTREE_TO_EV;
use calchem_tensor::{eigh_sym, matmul, transpose, Matrix2D};
use serde::{Deserialize, Serialize};

const HARTREE_TO_KCAL_MOL: f64 = 627.5094740631;

/// Configuration options for a dimer Marcus electronic coupling ($V_{DA}$) calculation.
#[derive(Debug, Clone)]
pub struct CouplingOptions {
    /// Number of leading atoms in `mol` belonging to Fragment A (`1..mol.atoms.len()`);
    /// the remaining `mol.atoms.len() - frag_split` atoms belong to Fragment B.
    pub frag_split: usize,
    /// Net integer charge of Fragment A (default `0`).
    pub charge_a: i32,
    /// Net integer charge of Fragment B (default `0`; `charge_a + charge_b` must equal `mol.charge`).
    pub charge_b: i32,
    /// Basis set name (e.g. `"6-31g(d)"`, `"def2-svp"`).
    pub basis_name: String,
    /// `None` for RHF, `Some(func)` for RKS.
    pub xc: Option<XcFunctional>,
    /// DFT molecular integration grid level.
    pub grid_level: GridLevel,
    /// Underlying SCF solver options (`density_fitting`, `use_cosx`, `use_gpu`, `spherical`, etc.).
    pub scf_options: ScfOptions,
    /// When `true`, solves Fragment A and Fragment B in the full dimer basis using Boys–Bernardi
    /// Counterpoise ghost-atom basis functions (`Z_eff = 0` on partner fragment nuclei).
    pub counterpoise: bool,
}

/// Effective 2-state Marcus transfer integral and site energies for a specific fragment MO pair.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CouplingChannel {
    pub channel: String,
    pub frag_a_mo_index: usize,
    pub frag_b_mo_index: usize,
    pub frag_a_orbital_label: String,
    pub frag_b_orbital_label: String,
    /// Inter-fragment orbital overlap $S_{AB} = \langle \phi_A | \hat{S}_{\text{dimer}} | \phi_B \rangle$.
    pub overlap_sab: f64,
    /// Unorthogonalized Fock coupling $J_{AB} = \langle \phi_A | \hat{F}_{\text{dimer}} | \phi_B \rangle$ (eV).
    pub raw_fock_jab_ev: f64,
    /// Effective orthogonalized site energy $e_A^{\text{eff}} = H^{\text{eff}}_{AA}$ (eV).
    pub site_energy_a_ev: f64,
    /// Effective orthogonalized site energy $e_B^{\text{eff}} = H^{\text{eff}}_{BB}$ (eV).
    pub site_energy_b_ev: f64,
    /// Signed effective electronic coupling $V_{DA} = H^{\text{eff}}_{AB}$ (Hartree).
    pub v_da_hartree: f64,
    /// Signed effective electronic coupling $V_{DA}$ (eV).
    pub v_da_ev: f64,
    /// Signed effective electronic coupling $V_{DA}$ (meV).
    pub v_da_mev: f64,
    /// Magnitude $|V_{DA}|$ (meV) entering Marcus rate $k_{\text{ET}} = \frac{2\pi}{\hbar}|V_{DA}|^2 \text{FCWD}$.
    pub abs_v_da_mev: f64,
}

/// Complete output of a Donor–Acceptor dimer Marcus electronic coupling ($V_{DA}$) calculation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DimerCouplingResult {
    pub n_atoms_a: usize,
    pub n_atoms_b: usize,
    pub counterpoise: bool,
    pub dimer_energy_hartree: f64,
    pub frag_a_energy_hartree: f64,
    pub frag_b_energy_hartree: f64,
    pub interaction_energy_kcal_mol: f64,
    /// Primary hole-transport coupling (`HOMO_A <-> HOMO_B`).
    pub hole_coupling: CouplingChannel,
    /// Primary electron-transport coupling (`LUMO_A <-> LUMO_B`).
    pub electron_coupling: CouplingChannel,
    /// Extended frontier window (`HOMO-1..=LUMO+1`) couplings for near-degenerate/D-A analysis.
    pub frontier_channels: Vec<CouplingChannel>,
    pub gpu_kernel_invocations: usize,
    pub gpu_fallback_invocations: usize,
}

fn run_closed_shell_scf(
    mol: &Molecule,
    basis: &BasisSet,
    xc: Option<XcFunctional>,
    grid_level: GridLevel,
    scf_opts: &ScfOptions,
) -> Result<ScfWavefunction, CalcError> {
    match xc {
        None => rhf(mol, basis, scf_opts),
        Some(func) => rks(mol, basis, func, grid_level, scf_opts),
    }
}

fn orbital_label(mo_idx: usize, homo_idx: usize) -> String {
    if mo_idx == homo_idx {
        "HOMO".to_string()
    } else if mo_idx < homo_idx {
        format!("HOMO-{}", homo_idx - mo_idx)
    } else if mo_idx == homo_idx + 1 {
        "LUMO".to_string()
    } else {
        format!("LUMO+{}", mo_idx - (homo_idx + 1))
    }
}

fn inner_product_ao(v_left: &[f64], mat: &[f64], v_right: &[f64], n_ao: usize) -> f64 {
    let mut sum = 0.0_f64;
    for mu in 0..n_ao {
        let vl = v_left[mu];
        if vl.abs() < 1e-18 {
            continue;
        }
        let row = &mat[mu * n_ao..(mu + 1) * n_ao];
        let mut rs = 0.0_f64;
        for nu in 0..n_ao {
            rs += row[nu] * v_right[nu];
        }
        sum += vl * rs;
    }
    sum
}

/// Evaluates the exact $2 \times 2$ symmetric Löwdin orthogonalized Hamiltonian
/// $\mathbf{H}^{\text{eff}} = \mathbf{S}_{2\times 2}^{-1/2} \mathbf{J}_{2\times 2} \mathbf{S}_{2\times 2}^{-1/2}$
/// for fragment orbitals `phi_a` and `phi_b` embedded in the dimer AO space.
fn eval_pair_channel(
    channel_name: &str,
    idx_a: usize,
    homo_a: usize,
    phi_a: &[f64],
    idx_b: usize,
    homo_b: usize,
    phi_b: &[f64],
    s_dimer: &[f64],
    f_dimer: &[f64],
    n_ao_dimer: usize,
) -> Result<CouplingChannel, CalcError> {
    let saa = inner_product_ao(phi_a, s_dimer, phi_a, n_ao_dimer);
    let sbb = inner_product_ao(phi_b, s_dimer, phi_b, n_ao_dimer);
    let sab_raw = inner_product_ao(phi_a, s_dimer, phi_b, n_ao_dimer);

    let jaa_raw = inner_product_ao(phi_a, f_dimer, phi_a, n_ao_dimer);
    let jbb_raw = inner_product_ao(phi_b, f_dimer, phi_b, n_ao_dimer);
    let jab_raw = inner_product_ao(phi_a, f_dimer, phi_b, n_ao_dimer);

    if saa <= 1e-12 || sbb <= 1e-12 {
        return Err(CalcError::LinearAlgebra(
            "Fragment orbital self-overlap vanished in dimer AO space".into(),
        ));
    }

    // Normalize fragment states explicitly so S_11 = S_22 = 1 to machine precision
    let na = 1.0 / saa.sqrt();
    let nb = 1.0 / sbb.sqrt();
    let sab = sab_raw * na * nb;
    if sab.abs() >= 0.999_999 {
        return Err(CalcError::LinearAlgebra(format!(
            "Fragment orbitals are nearly linearly dependent (|S_AB| = {:.6})",
            sab.abs()
        )));
    }

    let mut s2 = Matrix2D::zeros(2, 2);
    s2.set(0, 0, 1.0);
    s2.set(0, 1, sab);
    s2.set(1, 0, sab);
    s2.set(1, 1, 1.0);

    let mut j2 = Matrix2D::zeros(2, 2);
    j2.set(0, 0, jaa_raw * na * na);
    j2.set(0, 1, jab_raw * na * nb);
    j2.set(1, 0, jab_raw * na * nb);
    j2.set(1, 1, jbb_raw * nb * nb);

    let (evals, evecs) = eigh_sym(&s2, 50, 1e-15)?;
    let mut d_inv_sqrt = Matrix2D::zeros(2, 2);
    d_inv_sqrt.set(0, 0, 1.0 / evals[0].max(1e-14).sqrt());
    d_inv_sqrt.set(1, 1, 1.0 / evals[1].max(1e-14).sqrt());
    let s_inv_sqrt = matmul(&matmul(&evecs, &d_inv_sqrt), &transpose(&evecs));
    let h_eff = matmul(&matmul(&s_inv_sqrt, &j2), &s_inv_sqrt);

    let v_da_hartree = h_eff.get(0, 1);
    let v_da_ev = v_da_hartree * HARTREE_TO_EV;
    let v_da_mev = v_da_ev * 1000.0;

    Ok(CouplingChannel {
        channel: channel_name.to_string(),
        frag_a_mo_index: idx_a,
        frag_b_mo_index: idx_b,
        frag_a_orbital_label: orbital_label(idx_a, homo_a),
        frag_b_orbital_label: orbital_label(idx_b, homo_b),
        overlap_sab: sab,
        raw_fock_jab_ev: j2.get(0, 1) * HARTREE_TO_EV,
        site_energy_a_ev: h_eff.get(0, 0) * HARTREE_TO_EV,
        site_energy_b_ev: h_eff.get(1, 1) * HARTREE_TO_EV,
        v_da_hartree,
        v_da_ev,
        v_da_mev,
        abs_v_da_mev: v_da_mev.abs(),
    })
}

/// Computes Donor–Acceptor dimer Marcus electronic couplings ($V_{DA}$) for hole and electron transport
/// via Fragment Orbital Projection + symmetric Löwdin orthogonalization.
pub fn compute_dimer_electronic_coupling(
    mol: &Molecule,
    opts: &CouplingOptions,
) -> Result<DimerCouplingResult, CalcError> {
    let n_atoms = mol.atoms.len();
    if opts.frag_split == 0 || opts.frag_split >= n_atoms {
        return Err(CalcError::InvalidMolecule(format!(
            "frag_split ({}) must satisfy 1 <= frag_split < n_atoms ({n_atoms})",
            opts.frag_split
        )));
    }
    if opts.charge_a + opts.charge_b != mol.charge {
        return Err(CalcError::InvalidMolecule(format!(
            "Fragment charges ({} + {}) must sum to dimer charge ({})",
            opts.charge_a, opts.charge_b, mol.charge
        )));
    }
    if mol.multiplicity != 1 {
        return Err(CalcError::UnsupportedMethod(
            "Closed-shell dimer Marcus electronic coupling requires singlet dimer (multiplicity = 1)"
                .into(),
        ));
    }

    let basis_dimer = BasisSet::from_name(&opts.basis_name, mol)?;
    let n_ao_dimer = basis_dimer.n_ao;
    let wfn_dimer =
        run_closed_shell_scf(mol, &basis_dimer, opts.xc, opts.grid_level, &opts.scf_options)?;

    let mut total_gpu_k = wfn_dimer.diagnostics.gpu_kernel_invocations;
    let mut total_gpu_fb = wfn_dimer.diagnostics.gpu_fallback_invocations;

    // Solve Fragment A and Fragment B (either isolated monomer basis or Counterpoise full dimer ghost basis)
    let (n_occ_a, n_mo_a, mo_a_in_dimer, e_frag_a, n_occ_b, n_mo_b, mo_b_in_dimer, e_frag_b) =
        if opts.counterpoise {
            let mol_cp_a = Molecule::new(mol.atoms.clone(), opts.charge_a, 1);
            let mut cp_basis_a = basis_dimer.clone();
            for idx in opts.frag_split..n_atoms {
                cp_basis_a.core_electrons[idx] = mol.atoms[idx].z;
            }
            cp_basis_a
                .ecp_potentials
                .retain(|ecp| ecp.atom_index < opts.frag_split);
            let (na_a, _) = cp_basis_a.validate_rhf_valence(&mol_cp_a)?;
            let wfn_a = run_closed_shell_scf(
                &mol_cp_a,
                &cp_basis_a,
                opts.xc,
                opts.grid_level,
                &opts.scf_options,
            )?;
            total_gpu_k += wfn_a.diagnostics.gpu_kernel_invocations;
            total_gpu_fb += wfn_a.diagnostics.gpu_fallback_invocations;

            let mol_cp_b = Molecule::new(mol.atoms.clone(), opts.charge_b, 1);
            let mut cp_basis_b = basis_dimer.clone();
            for idx in 0..opts.frag_split {
                cp_basis_b.core_electrons[idx] = mol.atoms[idx].z;
            }
            cp_basis_b
                .ecp_potentials
                .retain(|ecp| ecp.atom_index >= opts.frag_split);
            let (na_b, _) = cp_basis_b.validate_rhf_valence(&mol_cp_b)?;
            let wfn_b = run_closed_shell_scf(
                &mol_cp_b,
                &cp_basis_b,
                opts.xc,
                opts.grid_level,
                &opts.scf_options,
            )?;
            total_gpu_k += wfn_b.diagnostics.gpu_kernel_invocations;
            total_gpu_fb += wfn_b.diagnostics.gpu_fallback_invocations;

            let stride_a = wfn_a.mo_row_stride().ok_or_else(|| {
                CalcError::InvalidMolecule("Invalid Fragment A MO dimensions".into())
            })?;
            let stride_b = wfn_b.mo_row_stride().ok_or_else(|| {
                CalcError::InvalidMolecule("Invalid Fragment B MO dimensions".into())
            })?;

            let mut cols_a = vec![vec![0.0_f64; n_ao_dimer]; wfn_a.n_mo];
            for mu in 0..n_ao_dimer {
                for p in 0..wfn_a.n_mo {
                    cols_a[p][mu] = wfn_a.mo_coefficients[mu * stride_a + p];
                }
            }
            let mut cols_b = vec![vec![0.0_f64; n_ao_dimer]; wfn_b.n_mo];
            for mu in 0..n_ao_dimer {
                for q in 0..wfn_b.n_mo {
                    cols_b[q][mu] = wfn_b.mo_coefficients[mu * stride_b + q];
                }
            }

            (
                na_a,
                wfn_a.n_mo,
                cols_a,
                wfn_a.total_energy_hartree,
                na_b,
                wfn_b.n_mo,
                cols_b,
                wfn_b.total_energy_hartree,
            )
        } else {
            let mol_a = Molecule::new(mol.atoms[..opts.frag_split].to_vec(), opts.charge_a, 1);
            let mol_b = Molecule::new(mol.atoms[opts.frag_split..].to_vec(), opts.charge_b, 1);
            let basis_a = BasisSet::from_name(&opts.basis_name, &mol_a)?;
            let basis_b = BasisSet::from_name(&opts.basis_name, &mol_b)?;
            if basis_a.n_ao + basis_b.n_ao != n_ao_dimer {
                return Err(CalcError::Internal(format!(
                    "Monomer AO counts ({} + {}) do not sum to dimer n_ao ({n_ao_dimer})",
                    basis_a.n_ao, basis_b.n_ao
                )));
            }
            let (na_a, _) = basis_a.validate_rhf_valence(&mol_a)?;
            let (na_b, _) = basis_b.validate_rhf_valence(&mol_b)?;

            let wfn_a = run_closed_shell_scf(
                &mol_a,
                &basis_a,
                opts.xc,
                opts.grid_level,
                &opts.scf_options,
            )?;
            total_gpu_k += wfn_a.diagnostics.gpu_kernel_invocations;
            total_gpu_fb += wfn_a.diagnostics.gpu_fallback_invocations;

            let wfn_b = run_closed_shell_scf(
                &mol_b,
                &basis_b,
                opts.xc,
                opts.grid_level,
                &opts.scf_options,
            )?;
            total_gpu_k += wfn_b.diagnostics.gpu_kernel_invocations;
            total_gpu_fb += wfn_b.diagnostics.gpu_fallback_invocations;

            let stride_a = wfn_a.mo_row_stride().ok_or_else(|| {
                CalcError::InvalidMolecule("Invalid Fragment A MO dimensions".into())
            })?;
            let stride_b = wfn_b.mo_row_stride().ok_or_else(|| {
                CalcError::InvalidMolecule("Invalid Fragment B MO dimensions".into())
            })?;

            let mut cols_a = vec![vec![0.0_f64; n_ao_dimer]; wfn_a.n_mo];
            for mu in 0..basis_a.n_ao {
                for p in 0..wfn_a.n_mo {
                    cols_a[p][mu] = wfn_a.mo_coefficients[mu * stride_a + p];
                }
            }
            let offset_b = basis_a.n_ao;
            let mut cols_b = vec![vec![0.0_f64; n_ao_dimer]; wfn_b.n_mo];
            for nu in 0..basis_b.n_ao {
                for q in 0..wfn_b.n_mo {
                    cols_b[q][offset_b + nu] = wfn_b.mo_coefficients[nu * stride_b + q];
                }
            }

            (
                na_a,
                wfn_a.n_mo,
                cols_a,
                wfn_a.total_energy_hartree,
                na_b,
                wfn_b.n_mo,
                cols_b,
                wfn_b.total_energy_hartree,
            )
        };

    if n_occ_a >= n_mo_a || n_occ_b >= n_mo_b {
        return Err(CalcError::UnsupportedBasis(
            "Fragments must each have at least one virtual orbital (LUMO) for Marcus coupling"
                .into(),
        ));
    }

    let homo_a = n_occ_a - 1;
    let lumo_a = n_occ_a;
    let homo_b = n_occ_b - 1;
    let lumo_b = n_occ_b;

    let hole_coupling = eval_pair_channel(
        "hole_transfer_homo",
        homo_a,
        homo_a,
        &mo_a_in_dimer[homo_a],
        homo_b,
        homo_b,
        &mo_b_in_dimer[homo_b],
        &wfn_dimer.overlap_matrix,
        &wfn_dimer.fock_alpha,
        n_ao_dimer,
    )?;

    let electron_coupling = eval_pair_channel(
        "electron_transfer_lumo",
        lumo_a,
        homo_a,
        &mo_a_in_dimer[lumo_a],
        lumo_b,
        homo_b,
        &mo_b_in_dimer[lumo_b],
        &wfn_dimer.overlap_matrix,
        &wfn_dimer.fock_alpha,
        n_ao_dimer,
    )?;

    // Build frontier window [HOMO-1..=LUMO+1] x [HOMO-1..=LUMO+1]
    let start_a = homo_a.saturating_sub(1);
    let end_a = (lumo_a + 1).min(n_mo_a - 1);
    let start_b = homo_b.saturating_sub(1);
    let end_b = (lumo_b + 1).min(n_mo_b - 1);
    let mut frontier_channels = Vec::new();
    for ia in start_a..=end_a {
        for ib in start_b..=end_b {
            let lbl = format!(
                "{}(A) <-> {}(B)",
                orbital_label(ia, homo_a),
                orbital_label(ib, homo_b)
            );
            frontier_channels.push(eval_pair_channel(
                &lbl,
                ia,
                homo_a,
                &mo_a_in_dimer[ia],
                ib,
                homo_b,
                &mo_b_in_dimer[ib],
                &wfn_dimer.overlap_matrix,
                &wfn_dimer.fock_alpha,
                n_ao_dimer,
            )?);
        }
    }

    let interaction_energy_kcal_mol =
        (wfn_dimer.total_energy_hartree - (e_frag_a + e_frag_b)) * HARTREE_TO_KCAL_MOL;

    Ok(DimerCouplingResult {
        n_atoms_a: opts.frag_split,
        n_atoms_b: n_atoms - opts.frag_split,
        counterpoise: opts.counterpoise,
        dimer_energy_hartree: wfn_dimer.total_energy_hartree,
        frag_a_energy_hartree: e_frag_a,
        frag_b_energy_hartree: e_frag_b,
        interaction_energy_kcal_mol,
        hole_coupling,
        electron_coupling,
        frontier_channels,
        gpu_kernel_invocations: total_gpu_k,
        gpu_fallback_invocations: total_gpu_fb,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use calchem_model::Atom;

    fn build_ethylene_dimer(dz_ang: f64, twist_deg: f64) -> Molecule {
        let mono = [
            ("C", [0.000000, 0.669500, 0.000000]),
            ("C", [0.000000, -0.669500, 0.000000]),
            ("H", [0.928900, 1.232100, 0.000000]),
            ("H", [-0.928900, 1.232100, 0.000000]),
            ("H", [0.928900, -1.232100, 0.000000]),
            ("H", [-0.928900, -1.232100, 0.000000]),
        ];
        let theta = twist_deg.to_radians();
        let (ct, st) = (theta.cos(), theta.sin());
        let mut atoms = Vec::with_capacity(12);
        for (sym, p) in &mono {
            atoms.push(Atom::from_angstrom(sym, *p).unwrap());
        }
        for (sym, p) in &mono {
            let rx = p[0] * ct - p[1] * st;
            let ry = p[0] * st + p[1] * ct;
            atoms.push(Atom::from_angstrom(sym, [rx, ry, p[2] + dz_ang]).unwrap());
        }
        Molecule::new(atoms, 0, 1)
    }

    #[test]
    fn test_ethylene_dimer_marcus_coupling_physics_and_counterpoise() {
        let mut scf_opts = ScfOptions::default();
        scf_opts.conv_energy = 1e-10;
        scf_opts.conv_density = 1e-9;

        // 1. Cofacial ethylene pi-stack at 3.5 A vs 4.0 A (B3LYP/6-31G(d))
        let d35 = build_ethylene_dimer(3.5, 0.0);
        let opts35 = CouplingOptions {
            frag_split: 6,
            charge_a: 0,
            charge_b: 0,
            basis_name: "6-31g(d)".into(),
            xc: Some(XcFunctional::B3lyp),
            grid_level: GridLevel::Fine,
            scf_options: scf_opts.clone(),
            counterpoise: false,
        };
        let res35 = compute_dimer_electronic_coupling(&d35, &opts35).unwrap();

        let d40 = build_ethylene_dimer(4.0, 0.0);
        let res40 = compute_dimer_electronic_coupling(&d40, &opts35).unwrap();

        eprintln!(
            "[Ethylene V_DA] 3.5A: |V_hole|={:.2} meV, |V_elec|={:.2} meV | 4.0A: |V_hole|={:.2} meV, |V_elec|={:.2} meV",
            res35.hole_coupling.abs_v_da_mev,
            res35.electron_coupling.abs_v_da_mev,
            res40.hole_coupling.abs_v_da_mev,
            res40.electron_coupling.abs_v_da_mev
        );
        // Classic Valeev et al. (JACS 2006, 128, 9882) ethylene cofacial stack at 3.5 A (~500 meV) & 4.0 A (~215 meV)
        assert!(res35.hole_coupling.abs_v_da_mev > 400.0 && res35.hole_coupling.abs_v_da_mev < 600.0);
        assert!(res40.hole_coupling.abs_v_da_mev > 150.0 && res40.hole_coupling.abs_v_da_mev < 300.0);
        assert!(res35.hole_coupling.abs_v_da_mev > res40.hole_coupling.abs_v_da_mev);
        assert!((res35.hole_coupling.site_energy_a_ev - res35.hole_coupling.site_energy_b_ev).abs() < 1e-5);

        // 2. 90-degree twisted cofacial stack: pi* LUMO orbitals lie along orthogonal axes (Y vs X)
        //    so |V_elec (LUMO_A <-> LUMO_B)| == 0 by symmetry; and at 0-deg HOMO_A <-> LUMO_B == 0 by symmetry.
        let d35_90 = build_ethylene_dimer(3.5, 90.0);
        let res_twist = compute_dimer_electronic_coupling(&d35_90, &opts35).unwrap();
        assert!(
            res_twist.electron_coupling.abs_v_da_mev < 1e-2,
            "90-deg twisted pi*-stack LUMO coupling must vanish by symmetry, got {:.6} meV",
            res_twist.electron_coupling.abs_v_da_mev
        );
        let homo_lumo_0 = res35
            .frontier_channels
            .iter()
            .find(|c| c.channel == "HOMO(A) <-> LUMO(B)")
            .unwrap();
        assert!(
            homo_lumo_0.abs_v_da_mev < 1e-2,
            "0-deg eclipsed HOMO(A) <-> LUMO(B) coupling must vanish by symmetry, got {:.6} meV",
            homo_lumo_0.abs_v_da_mev
        );

        // 3. Boys-Bernardi Counterpoise ghost-atom basis
        let mut opts40_cp = opts35.clone();
        opts40_cp.counterpoise = true;
        let res40_cp = compute_dimer_electronic_coupling(&d40, &opts40_cp).unwrap();
        eprintln!(
            "[Ethylene 4.0A CP] |V_hole| no-CP={:.2} meV vs CP={:.2} meV | dE_int no-CP={:.3} vs CP={:.3} kcal/mol",
            res40.hole_coupling.abs_v_da_mev,
            res40_cp.hole_coupling.abs_v_da_mev,
            res40.interaction_energy_kcal_mol,
            res40_cp.interaction_energy_kcal_mol
        );
        assert!(res40_cp.hole_coupling.abs_v_da_mev > 150.0 && res40_cp.hole_coupling.abs_v_da_mev < 300.0);
        // Counterpoise removes attractive BSSE so E_int(CP) > E_int(no-CP)
        assert!(res40_cp.interaction_energy_kcal_mol > res40.interaction_energy_kcal_mol);
    }
}
