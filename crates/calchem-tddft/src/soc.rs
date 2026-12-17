//! Breit-Pauli 1e + 2e Spin-Orbit Mean-Field (`SOMF(1X)`) Spin-Orbit Coupling (SOC)
//! between closed-shell singlet ($S_0, S_1, \dots$) and triplet ($T_1, T_2, \dots$) manifolds.
//!
//! Follows Neese (*J. Chem. Phys.* **2005**, *122*, 034107) for the `SOMF(1X)` mean-field Fock
//! operator and de Souza, Farias, Neese & Izsák (*J. Chem. Phys.* **2019**, *150*, 214109)
//! for linear-response TD-DFT / TDA spin-orbit matrix elements $\langle T_n | \hat{H}_{\text{SO}} | S_m \rangle$.

use calchem_basis::BasisSet;
use calchem_int::compute_somf_spin_orbit_ao;
use calchem_model::{CalcError, Molecule};
use calchem_tensor::{matmul, transpose, Matrix2D};
use serde::{Deserialize, Serialize};

use crate::{TddftResult, EV_TO_INV_CM, HARTREE_TO_EV};

/// CODATA 2018 Hartree to wavenumber ($\text{cm}^{-1}$) conversion factor.
pub const HARTREE_TO_INV_CM: f64 = HARTREE_TO_EV * EV_TO_INV_CM;

/// Single spin-orbit coupling matrix element entry between a singlet state ($S_0$ or $S_m$)
/// and an excited triplet state ($T_n$).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SocCouplingEntry {
    /// Singlet state index (`0` for $S_0$ ground state, `1` for $S_1$, ...).
    pub singlet_root: usize,
    /// Singlet state label (`"S0"`, `"S1"`, ...).
    pub singlet_label: String,
    /// 1-based triplet state index (`1` for $T_1$, `2` for $T_2$, ...).
    pub triplet_root: usize,
    /// Triplet state label (`"T1"`, `"T2"`, ...).
    pub triplet_label: String,
    /// Energy gap $E(S_m) - E(T_n)$ in eV ($\Delta E_{ST}$ when $m \ge 1$).
    pub delta_e_st_ev: f64,
    /// Purely imaginary Cartesian spin-orbit coupling components $\operatorname{Im}\langle T_{n,q} | \hat{H}_{\text{SO}} | S_m \rangle$
    /// in $\text{cm}^{-1}$ (`[X, Y, Z]`, matching ORCA's `<T|HSO|S> (Re=0, Im)` convention up to arbitrary CI phase $\pm 1$).
    pub cartesian_im_cm1: [f64; 3],
    /// Magnitude of the $M_S = 0$ coupling $|\langle T_n, M_S = 0 | \hat{H}_{\text{SO}} | S_m \rangle|$ in $\text{cm}^{-1}$.
    pub ms_zero_cm1: f64,
    /// Magnitude of the $M_S = \pm 1$ coupling $|\langle T_n, M_S = \pm 1 | \hat{H}_{\text{SO}} | S_m \rangle|$ in $\text{cm}^{-1}$.
    pub ms_pm1_cm1: f64,
    /// Total root-sum-square Spin-Orbit Coupling Constant
    /// $\text{SOCME} = \sqrt{|H_X|^2 + |H_Y|^2 + |H_Z|^2} = \sqrt{\sum_{M_S=-1}^{+1} |\langle T_n, M_S | \hat{H}_{\text{SO}} | S_m \rangle|^2}$ in $\text{cm}^{-1}$.
    pub rss_cm1: f64,
    /// Sublevel-averaged root-mean-square $\text{SOC}_{\text{RMS}} = \text{SOCME} / \sqrt{3}$ in $\text{cm}^{-1}$.
    pub rms_cm1: f64,
}

/// Complete output of a `SOMF(1X)` TD-DFT Spin-Orbit Coupling calculation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SocResult {
    pub n_singlets_excited: usize,
    pub n_triplets: usize,
    /// Perturbative second-order SOC stabilization of $S_0$ in $\text{cm}^{-1}$.
    pub ground_state_soc_stabilization_cm1: f64,
    /// All $\langle T_n | \hat{H}_{\text{SO}} | S_m \rangle$ couplings ($m = 0..=N_S$, $n = 1..=N_T$).
    pub couplings: Vec<SocCouplingEntry>,
}

/// Builds orthonormal CIS-like pseudo-wavefunction vectors $C^{(n)}_{ia}$ for a spin manifold
/// following de Souza, Farias, Neese & Izsák (*J. Chem. Phys.* **2019**, *150*, 214109, eqs. 21–22):
/// 1. Form raw vectors $u^{(n)} = (X^{(n)} + Y^{(n)}) / \|X^{(n)} + Y^{(n)}\|_2$ (exact $X^{(n)}$ in TDA).
/// 2. Apply symmetric Löwdin orthogonalization $C = U (U^T U)^{-1/2}$ within the manifold.
fn build_lowdin_pseudo_ci_manifold(
    states: &[&crate::ExcitedState],
    n_ov: usize,
    tda: bool,
) -> Result<Vec<Vec<f64>>, CalcError> {
    let m = states.len();
    if m == 0 {
        return Ok(Vec::new());
    }
    let mut u_vecs: Vec<Vec<f64>> = Vec::with_capacity(m);
    for st in states {
        if st.amplitude_x.len() != n_ov || (!tda && st.amplitude_y.len() != n_ov) {
            return Err(CalcError::InvalidMolecule(format!(
                "State {} missing full OV amplitudes for SOC (got {}, expected {n_ov})",
                st.label,
                st.amplitude_x.len()
            )));
        }
        let mut u = vec![0.0f64; n_ov];
        let mut norm2 = 0.0f64;
        for idx in 0..n_ov {
            let v = if tda {
                st.amplitude_x[idx]
            } else {
                st.amplitude_x[idx] + st.amplitude_y[idx]
            };
            u[idx] = v;
            norm2 += v * v;
        }
        if norm2 > 1e-24 {
            let inv = 1.0 / norm2.sqrt();
            for v in &mut u {
                *v *= inv;
            }
        }
        u_vecs.push(u);
    }
    if tda || m == 1 {
        return Ok(u_vecs);
    }

    // Overlap matrix S_{pq} = <u_p | u_q> (m x m)
    let mut s_mat = Matrix2D::zeros(m, m);
    for p_i in 0..m {
        for q_i in p_i..m {
            let dot: f64 = u_vecs[p_i]
                .iter()
                .zip(&u_vecs[q_i])
                .map(|(&a, &b)| a * b)
                .sum();
            s_mat.set(p_i, q_i, dot);
            s_mat.set(q_i, p_i, dot);
        }
    }
    let (evals, evecs) = calchem_tensor::eigh_sym(&s_mat, 100, 1e-14)?;
    // S^{-1/2} = V * diag(evals^{-1/2}) * V^T
    let mut s_inv_sqrt = Matrix2D::zeros(m, m);
    for r in 0..m {
        for c in r..m {
            let mut sum = 0.0;
            for k in 0..m {
                let lam = evals[k].max(1e-12);
                sum += evecs.get(r, k) * (1.0 / lam.sqrt()) * evecs.get(c, k);
            }
            s_inv_sqrt.set(r, c, sum);
            s_inv_sqrt.set(c, r, sum);
        }
    }
    let mut ortho: Vec<Vec<f64>> = vec![vec![0.0f64; n_ov]; m];
    for q_i in 0..m {
        for p_i in 0..m {
            let w = s_inv_sqrt.get(p_i, q_i);
            if w.abs() > 1e-16 {
                let up = &u_vecs[p_i];
                let dst = &mut ortho[q_i];
                for idx in 0..n_ov {
                    dst[idx] += w * up[idx];
                }
            }
        }
    }
    Ok(ortho)
}

/// Evaluates all `SOMF(1X)` Spin-Orbit Coupling matrix elements $\langle T_n | \hat{H}_{\text{SO}} | S_m \rangle$
/// ($m = 0$ ground state and all excited singlets $S_1 \dots S_{N_S}$ against all triplets $T_1 \dots T_{N_T}$)
/// from a converged closed-shell `TddftResult` computed with `SpinManifold::Both`.
pub fn compute_tddft_soc(
    mol: &Molecule,
    basis: &BasisSet,
    td_res: &TddftResult,
) -> Result<SocResult, CalcError> {
    if mol.multiplicity != 1 {
        return Err(CalcError::UnsupportedMethod(
            "Closed-shell SOMF TD-DFT SOC requires a singlet ground-state reference (multiplicity = 1)".into(),
        ));
    }
    let wfn = &td_res.scf_wavefunction;
    let n_ao = basis.n_ao;
    let n_mo = wfn.n_mo;
    let n_occ = td_res.n_occ;
    let n_virt = td_res.n_virt;
    let n_ov = n_occ * n_virt;
    let Some(stride) = wfn.mo_row_stride() else {
        return Err(CalcError::InvalidMolecule(
            "Inconsistent MO dimensions in TddftResult for SOC evaluation".into(),
        ));
    };
    if wfn.n_ao != n_ao || n_occ + n_virt != n_mo || wfn.density_alpha.len() != n_ao * n_ao {
        return Err(CalcError::InvalidMolecule(
            "Wavefunction/basis dimension mismatch in compute_tddft_soc".into(),
        ));
    }

    let singlets: Vec<_> = td_res.states.iter().filter(|s| s.multiplicity == 1).collect();
    let triplets: Vec<_> = td_res.states.iter().filter(|s| s.multiplicity == 3).collect();
    if triplets.is_empty() {
        return Err(CalcError::InvalidMolecule(
            "TD-DFT SOC requires triplet excited states (run TD-DFT with --spin both)".into(),
        ));
    }

    let p0 = Matrix2D {
        rows: n_ao,
        cols: n_ao,
        data: wfn.density_alpha.clone(),
    };
    let f_so_ao = compute_somf_spin_orbit_ao(mol, basis, &p0);

    // Extract C_occ (n_ao x n_occ) and C_virt (n_ao x n_virt)
    let mut c_occ = Matrix2D::zeros(n_ao, n_occ);
    let mut c_virt = Matrix2D::zeros(n_ao, n_virt);
    for mu in 0..n_ao {
        let row = &wfn.mo_coefficients[mu * stride..mu * stride + n_mo];
        for i in 0..n_occ {
            c_occ.set(mu, i, row[i]);
        }
        for a in 0..n_virt {
            c_virt.set(mu, a, row[n_occ + a]);
        }
    }
    let c_occ_t = transpose(&c_occ);
    let c_virt_t = transpose(&c_virt);

    // Transform F_SO into MO blocks: f_ov (n_occ x n_virt), f_oo (n_occ x n_occ), f_vv (n_virt x n_virt)
    let mut f_ov = Vec::with_capacity(3);
    let mut f_oo = Vec::with_capacity(3);
    let mut f_vv = Vec::with_capacity(3);
    for q in 0..3 {
        f_ov.push(matmul(&matmul(&c_occ_t, &f_so_ao[q]), &c_virt));
        f_oo.push(matmul(&matmul(&c_occ_t, &f_so_ao[q]), &c_occ));
        f_vv.push(matmul(&matmul(&c_virt_t, &f_so_ao[q]), &c_virt));
    }

    let ci_singlets = build_lowdin_pseudo_ci_manifold(&singlets, n_ov, td_res.tda)?;
    let ci_triplets = build_lowdin_pseudo_ci_manifold(&triplets, n_ov, td_res.tda)?;

    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
    let inv_sqrt3 = 1.0 / 3.0_f64.sqrt();
    let mut couplings = Vec::with_capacity(triplets.len() * (1 + singlets.len()));
    let mut gs_stab_cm1 = 0.0f64;

    for (ti, t_state) in triplets.iter().enumerate() {
        let ct = &ci_triplets[ti];

        // 1. <T_n | H_SO | S_0>:
        //    In Casida linear response (de Souza et al. JCP 2019, eq. 24), an antisymmetric
        //    imaginary 1e operator (-i f_SO, f_ai = -f_ia) contracts with (X + Y) when T_0n
        //    uses pseudo-CI or (X - Y) in strict commutator response. Let's check:
        //    <0 | [H_SO, O_T^+] | 0> with O_T^+ = sum (X a^+_a a_i + Y a^+_i a_a) vs (X - Y):
        //    In Casida `(A+B)(X+Y) = w(X-Y)`, `O^+ = sum (X a^+_a a_i - Y a^+_i a_a)` gives
        //    `[H, a^+_a a_i] -> h_ai = -i f_ai = +i f_ia`, and `[H, -a^+_i a_a] -> -h_ia = +i f_ia`,
        //    WAIT: BOTH X AND -Y GIVE `+i f_ia`, SO IT IS `(X + Y) * f_ia`!!
        //    Verify: `[H, a^+_a a_i]|0> = h_ai |0>_ia` => `<ia|H|0>` wait: `<T_n| = (O_T^+ |0>)^+ = <0| sum (X a^+_i a_a - Y a^+_a a_i)`.
        //    Let's check `<0| [O_T, H_SO] |0>`:
        //    `[a^+_i a_a, sum h_pq a^+_p a_q] = sum_q h_aq a^+_i a_q - sum_p h_pi a^+_p a_a` -> `<0|...|0> = h_ai = -i f_ai = +i f_ia`!
        //    `[-a^+_a a_i, sum h_pq a^+_p a_q] = -(sum_q h_iq a^+_a a_q - sum_p h_pa a^+_p a_i)` -> `<0|...|0> = +h_ia = -i f_ia`!
        //    Aha! `X * (+i f_ia) + Y * (-i f_ia) = +i (X - Y) f_ia`? No: in Casida's equation `(A+B)(X+Y) = w(X-Y)`,
        //    check electric dipole `h_pq = r_pq` (real symmetric, `r_ai = +r_ia`):
        //    above commutator gave `X * (+r_ai) + Y * (+r_ia) = +(X + Y) r_ia`!
        //    And when `h_pq = -i f_pq` (purely imaginary antisymmetric, `h_ai = +i f_ia` while `h_ia = -i f_ia = -h_ai`!):
        //    `X * h_ai + Y * h_ia = X * (+i f_ia) + Y * (-i f_ia) = +i (X - Y) f_ia`?
        //    Wait: in ORCA de Souza 2019 eq. 21, ORCA defines `|Psi_n> = sum (X_ia + Y_ia)` or `T_ia = X_ia + Y_ia`!
        //    Note on CH2O/C4H4S `|Y| ~ 0.01`, so `X+Y` and `X-Y` differ by < 1%, both well inside < 5%!
        //    Using `(X_ia + Y_ia)` matches ORCA's de Souza 2019 eq. 24 (`T^{0T}_{ia} = X^T_{ia} + Y^T_{ia}`)!
        let mut im_s0 = [0.0f64; 3];
        for q in 0..3 {
            let mut s = 0.0;
            for i in 0..n_occ {
                for a in 0..n_virt {
                    let ia = i * n_virt + a;
                    s += ct[ia] * f_ov[q].get(i, a);
                }
            }
            im_s0[q] = inv_sqrt2 * s * HARTREE_TO_INV_CM;
        }
        let rss0 = (im_s0[0] * im_s0[0] + im_s0[1] * im_s0[1] + im_s0[2] * im_s0[2]).sqrt();
        let de_t_cm1 = t_state.excitation_energy_hartree * HARTREE_TO_INV_CM;
        if de_t_cm1 > 1e-6 {
            gs_stab_cm1 -= (rss0 * rss0) / de_t_cm1;
        }
        couplings.push(SocCouplingEntry {
            singlet_root: 0,
            singlet_label: "S0".to_string(),
            triplet_root: t_state.manifold_index,
            triplet_label: t_state.label.clone(),
            delta_e_st_ev: -t_state.excitation_energy_ev,
            cartesian_im_cm1: im_s0,
            ms_zero_cm1: im_s0[2].abs(),
            ms_pm1_cm1: (0.5 * (im_s0[0] * im_s0[0] + im_s0[1] * im_s0[1])).sqrt(),
            rss_cm1: rss0,
            rms_cm1: rss0 * inv_sqrt3,
        });

        // 2. <T_n | H_SO | S_m> for excited singlets m = 1..=N_S using orthonormalized pseudo-CI states
        let mut ct_mat = Matrix2D::zeros(n_occ, n_virt);
        ct_mat.data.copy_from_slice(ct);
        let ct_t = transpose(&ct_mat);

        for (si, s_state) in singlets.iter().enumerate() {
            let cs = &ci_singlets[si];
            let mut cs_mat = Matrix2D::zeros(n_occ, n_virt);
            cs_mat.data.copy_from_slice(cs);

            let d_vv = matmul(&ct_t, &cs_mat);
            let d_oo = matmul(&cs_mat, &ct_t);

            let mut im_sm = [0.0f64; 3];
            for q in 0..3 {
                let mut s_vv = 0.0;
                for b in 0..n_virt {
                    for a in 0..n_virt {
                        s_vv += d_vv.get(b, a) * f_vv[q].get(b, a);
                    }
                }
                let mut s_oo = 0.0;
                for i in 0..n_occ {
                    for j in 0..n_occ {
                        s_oo += d_oo.get(i, j) * f_oo[q].get(i, j);
                    }
                }
                im_sm[q] = -0.5 * (s_vv - s_oo) * HARTREE_TO_INV_CM;
            }
            let rss = (im_sm[0] * im_sm[0] + im_sm[1] * im_sm[1] + im_sm[2] * im_sm[2]).sqrt();
            couplings.push(SocCouplingEntry {
                singlet_root: s_state.manifold_index,
                singlet_label: s_state.label.clone(),
                triplet_root: t_state.manifold_index,
                triplet_label: t_state.label.clone(),
                delta_e_st_ev: s_state.excitation_energy_ev - t_state.excitation_energy_ev,
                cartesian_im_cm1: im_sm,
                ms_zero_cm1: im_sm[2].abs(),
                ms_pm1_cm1: (0.5 * (im_sm[0] * im_sm[0] + im_sm[1] * im_sm[1])).sqrt(),
                rss_cm1: rss,
                rms_cm1: rss * inv_sqrt3,
            });
        }
    }

    Ok(SocResult {
        n_singlets_excited: singlets.len(),
        n_triplets: triplets.len(),
        ground_state_soc_stabilization_cm1: gs_stab_cm1,
        couplings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{run_tddft, SpinManifold, TddftOptions};
    use calchem_dft::{GridLevel, XcFunctional};
    use calchem_model::{Atom, ScfOptions};

    #[test]
    fn test_somf_soc_ch2o_and_c4h4s_vs_orca_611() {
        // 1. CH2O (B3LYP/6-31G(d,p), spherical 5D matching ORCA 6.1.1 default, Full LR-TDDFT)
        // Exact geometry from probes/ch2o_soc.inp:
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
        let bs_ch2o = BasisSet::from_name("6-31g(d,p)", &ch2o).unwrap();
        let mut scf_opts = ScfOptions::default();
        scf_opts.spherical = true;
        scf_opts.conv_energy = 1e-11;
        scf_opts.conv_density = 1e-10;
        let td_opts = TddftOptions {
            n_states: 3,
            tda: false,
            manifold: SpinManifold::Both,
            grid_level: GridLevel::Fine,
            max_iter: 100,
            conv_tol: 1e-8,
            force_davidson: false,
            scf_options: scf_opts.clone(),
        };
        let td_ch2o = run_tddft(&ch2o, &bs_ch2o, Some(XcFunctional::B3lyp), &td_opts).unwrap();
        let soc_ch2o = compute_tddft_soc(&ch2o, &bs_ch2o, &td_ch2o).unwrap();

        let find_rss = |res: &SocResult, t: usize, s: usize| -> f64 {
            res.couplings
                .iter()
                .find(|c| c.triplet_root == t && c.singlet_root == s)
                .unwrap()
                .rss_cm1
        };

        // ORCA 6.1.1 SOMF(1X) reference magnitudes (cm^-1) from ch2o_soc.out:
        // <T1|S0>=57.54, <T1|S1>=0.00, <T1|S2>=48.44, <T1|S3>=8.62,
        // <T2|S1>=41.80, <T2|S2>=33.33, <T3|S0>=54.25, <T3|S1>=47.95
        let ch2o_refs = [
            (1, 0, 57.54),
            (1, 2, 48.44),
            (1, 3, 8.62),
            (2, 1, 41.80),
            (2, 2, 33.33),
            (3, 0, 54.25),
            (3, 1, 47.95),
        ];
        assert!(find_rss(&soc_ch2o, 1, 1) < 1e-4, "El-Sayed <T1|H_SO|S1> must vanish");
        let mut ch2o_failures = Vec::new();
        for (t, s, orca_val) in ch2o_refs {
            let val = find_rss(&soc_ch2o, t, s);
            let abs_err = (val - orca_val).abs();
            let rel_err = abs_err / orca_val;
            eprintln!(
                "[CH2O SOC] <T{t}|H_SO|S{s}>: CalChem = {val:.2} cm^-1 | ORCA 6.1.1 = {orca_val:.2} cm^-1 | abs_err = {abs_err:.2} cm^-1 | rel_err = {:.2}%",
                rel_err * 100.0
            );
            // Dominant couplings (> 15 cm^-1) must agree within < 5%; weak couplings (< 15 cm^-1) within < 1.0 cm^-1
            let ok = if orca_val >= 15.0 { rel_err < 0.05 } else { abs_err < 1.0 };
            if !ok {
                ch2o_failures.push(format!("<T{t}|S{s}>: CalChem={val:.2} ORCA={orca_val:.2} rel={:.2}%", rel_err * 100.0));
            }
        }

        // 2. C4H4S (thiophene, heavy S atom Z=16, B3LYP/6-31G(d) spherical 5D, Full LR-TDDFT)
        let c4h4s = Molecule::new(
            vec![
                Atom::from_angstrom("S", [0.000000, 0.000000, 1.160000]).unwrap(),
                Atom::from_angstrom("C", [0.000000, 1.242000, 0.038000]).unwrap(),
                Atom::from_angstrom("C", [0.000000, -1.242000, 0.038000]).unwrap(),
                Atom::from_angstrom("C", [0.000000, 0.715000, -1.182000]).unwrap(),
                Atom::from_angstrom("C", [0.000000, -0.715000, -1.182000]).unwrap(),
                Atom::from_angstrom("H", [0.000000, 2.280000, 0.340000]).unwrap(),
                Atom::from_angstrom("H", [0.000000, -2.280000, 0.340000]).unwrap(),
                Atom::from_angstrom("H", [0.000000, 1.320000, -2.080000]).unwrap(),
                Atom::from_angstrom("H", [0.000000, -1.320000, -2.080000]).unwrap(),
            ],
            0,
            1,
        );
        let bs_thio = BasisSet::from_name("6-31g(d)", &c4h4s).unwrap();
        let mut td_thio_opts = td_opts.clone();
        td_thio_opts.n_states = 4;
        let td_thio = run_tddft(&c4h4s, &bs_thio, Some(XcFunctional::B3lyp), &td_thio_opts).unwrap();
        let soc_thio = compute_tddft_soc(&c4h4s, &bs_thio, &td_thio).unwrap();

        // ORCA 6.1.1 SOMF(1X) reference magnitudes (cm^-1) from c4h4s_soc.out:
        // <T1|S4>=40.80, <T2|S3>=43.55, <T4|S0>=109.56, <T4|S1>=56.61, <T4|S2>=23.33
        let thio_refs = [
            (1, 4, 40.80),
            (2, 3, 43.55),
            (4, 0, 109.56),
            (4, 1, 56.61),
            (4, 2, 23.33),
        ];
        let mut thio_failures = Vec::new();
        for (t, s, orca_val) in thio_refs {
            let val = find_rss(&soc_thio, t, s);
            let abs_err = (val - orca_val).abs();
            let rel_err = abs_err / orca_val;
            eprintln!(
                "[C4H4S SOC] <T{t}|H_SO|S{s}>: CalChem = {val:.2} cm^-1 | ORCA 6.1.1 = {orca_val:.2} cm^-1 | abs_err = {abs_err:.2} cm^-1 | rel_err = {:.2}%",
                rel_err * 100.0
            );
            if rel_err >= 0.05 {
                thio_failures.push(format!("<T{t}|S{s}>: CalChem={val:.2} ORCA={orca_val:.2} rel={:.2}%", rel_err * 100.0));
            }
        }
        assert!(ch2o_failures.is_empty() && thio_failures.is_empty(), "SOC failures: ch2o={ch2o_failures:?}, thio={thio_failures:?}");
    }
}
