//! Density Fitting (Resolution-of-the-Identity, RI-J) Coulomb Engine.
//!
//! Replaces four-center two-electron Coulomb integral evaluation:
//!     J_μν = ∑_{λσ} (μν|λσ) P_λσ
//! with three-center and two-center contractions:
//!     v_P = ∑_{μν} (P|μν) P_μν
//!     x_P = ∑_Q (P|Q)^{-1} v_Q
//!     J_μν = ∑_P (P|μν) x_P
//!
//! Reduces computational scaling from O(N_ao^4) to O(N_aux * N_ao^2) with
//! zero four-center ERI memory footprint.

use crate::boys::{boys_batch, boys_batch_16};
use crate::cosx::{hermite_1d_table, hermite_tuv_idx, n_hermite_terms};
use crate::primitive::GaussianPair;
use crate::screening::shell_pair_bounds;
use calchem_basis::spherical::shell_cart_to_sph;
use calchem_basis::{
    load_aug_cc_pvdz_rifit_for_element, load_cc_pvdz_rifit_for_element,
    load_cc_pvtz_rifit_for_element, load_def2_jfit_for_element, load_def2_jkfit_for_element,
    load_def2_mtzvpp_jfit_for_element,
    load_def2_svp_rifit_for_element, load_def2_tzvp_rifit_for_element, primitive_norm, BasisSet,
    ExternalBasisData, Shell, ShellType,
};
use calchem_model::{CalcError, Molecule};
use calchem_tensor::{gemm_nn_into, gemm_nt_into, Matrix2D, SpdFactor};
use rayon::prelude::*;
use std::f64::consts::PI;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

/// Auxiliary Gaussian basis shell used for density fitting.
#[derive(Debug, Clone)]
pub struct AuxiliaryShell {
    pub atom_index: usize,
    pub center: [f64; 3],
    pub shell_type: ShellType,
    pub exponents: Vec<f64>,
    pub coeffs: Vec<f64>,
    pub ao_offset: usize,
}

impl AuxiliaryShell {
    pub fn n_functions(&self) -> usize {
        self.shell_type.n_ao()
    }

    pub fn components(&self) -> &'static [[u8; 3]] {
        self.shell_type.components()
    }
}

/// Auxiliary basis set container for RI-J density fitting.
#[derive(Debug, Clone)]
pub struct AuxiliaryBasisSet {
    pub name: String,
    pub shells: Vec<AuxiliaryShell>,
    pub n_aux: usize,
}

impl AuxiliaryBasisSet {
    /// Constructs an uncontracted even-tempered RI-J auxiliary basis set
    /// optimized for Coulomb expansion from the primary orbital basis set.
    ///
    /// For each atom, spans the exponent range of orbital shell pairs
    /// [alpha_min, 2 * alpha_max] with geometric ratio 2.0.
    /// Angular coverage uses the explicit valence/steep heuristics below;
    /// it is not a complete product basis and has no universal fitting error bound.
    pub fn build_auto_jfit(mol: &Molecule, primary: &BasisSet) -> Self {
        let aux_max_l_cap: u8 = std::env::var("CALCHEM_AUTO_AUX_MAX_L")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(3);
        Self::build_auto_jfit_with_max_l(mol, primary, aux_max_l_cap)
    }

    /// Constructs an uncontracted per-angular-momentum even-tempered RI-J auxiliary basis
    /// (AutoAux-style) with an explicit maximum auxiliary angular momentum cap (`aux_max_l_cap`,
    /// e.g. `3` for up to Cartesian F-shells, `2` for S/P/D-only GPU ERI3C kernels).
    pub fn build_auto_jfit_with_max_l(mol: &Molecule, primary: &BasisSet, aux_max_l_cap: u8) -> Self {
        let mut shells = Vec::new();
        let mut ao_offset = 0;

        let mut push_ladder = |atom_idx: usize,
                               center: [f64; 3],
                               st: ShellType,
                               lo: f64,
                               hi: f64,
                               ratio: f64| {
            if !(lo.is_finite() && hi.is_finite() && lo > 0.0 && hi >= lo && ratio > 1.05) {
                return;
            }
            let mut cur = lo;
            while cur <= hi * 1.0001 {
                shells.push(AuxiliaryShell {
                    atom_index: atom_idx,
                    center,
                    shell_type: st,
                    exponents: vec![cur],
                    coeffs: vec![1.0],
                    ao_offset,
                });
                ao_offset += st.n_ao();
                cur *= ratio;
            }
        };

        let primary_max_l: u8 = primary
            .shells
            .iter()
            .map(|s| s.shell_type.angular_momentum())
            .max()
            .unwrap_or(0);

        for (atom_idx, _atom) in mol.atoms.iter().enumerate() {
            let atom_shells: Vec<&Shell> = primary
                .shells
                .iter()
                .filter(|s| s.atom_index == atom_idx)
                .collect();
            if atom_shells.is_empty() {
                continue;
            }

            let center = atom_shells[0].center;
            let mut min_exp = f64::INFINITY;
            let mut max_exp = 0.0_f64;
            let mut max_l: u8 = 0;
            let mut l_min = [f64::INFINITY; 4];
            let mut l_max = [0.0_f64; 4];

            for s in &atom_shells {
                let l = s.shell_type.angular_momentum();
                if l > max_l {
                    max_l = l;
                }
                let l_idx = (l as usize).min(3);
                for p in &s.primitives {
                    if p.exponent < min_exp {
                        min_exp = p.exponent;
                    }
                    if p.exponent > max_exp {
                        max_exp = p.exponent;
                    }
                    if p.exponent < l_min[l_idx] {
                        l_min[l_idx] = p.exponent;
                    }
                    if p.exponent > l_max[l_idx] {
                        l_max[l_idx] = p.exponent;
                    }
                }
            }

            if !min_exp.is_finite() || min_exp <= 0.0 {
                min_exp = 0.1;
            }
            if max_exp <= min_exp {
                max_exp = min_exp * 5.0;
            }

            // Compact stride for >30-atom globally unpolarized S/P molecules keeps N_aux bounded for GPU ERI3C.
            let compact_large = mol.atoms.len() > 30 && primary_max_l <= 1;
            let has_diffuse = min_exp < 0.12;

            // L = 0 (S): spans full orbital-product exponent range [1.55*min_exp, 2.0*max_exp].
            let s_lo = min_exp * 1.55;
            let s_hi = max_exp * 2.0;
            let ratio_s = if compact_large {
                2.45_f64.max((s_hi / s_lo).powf(1.0 / 9.0))
            } else {
                1.85_f64
            };
            push_ladder(atom_idx, center, ShellType::S, s_lo, s_hi, ratio_s);

            // L = 1 (P): fits s*p and p*d products (plus compact valence P on pure-S atoms like H).
            // For diffuse primary bases (min_exp < 0.12), follow Stoychev-Auer-Neese (2017) product-space
            // lower bounds instead of clamping at 0.35 so diffuse s*p products (~0.07-0.12) are accurately fitted.
            if aux_max_l_cap >= 1 {
                if max_l == 0 {
                    let p_lo = if has_diffuse {
                        (min_exp * 1.80).max(0.05)
                    } else {
                        (min_exp * 1.80).max(0.35)
                    };
                    let p_hi = (max_exp * 1.50).min(15.0).max(p_lo);
                    let ratio_p = if compact_large { 2.80 } else { 2.45 };
                    push_ladder(atom_idx, center, ShellType::P, p_lo, p_hi, ratio_p);
                } else {
                    let p_min_prim = l_min[1].min(min_exp);
                    let p_lo = if has_diffuse {
                        (p_min_prim * 1.75).max(0.04)
                    } else {
                        (p_min_prim * 1.85).max(0.35)
                    };
                    let p_hi_raw = (l_max[1] * 2.2).max(l_max[1] + l_max[0].min(60.0));
                    let p_hi = if compact_large {
                        p_hi_raw.min(45.0)
                    } else {
                        p_hi_raw.min(120.0)
                    }
                    .max(p_lo);
                    let ratio_p = if compact_large {
                        2.80
                    } else if has_diffuse {
                        2.30
                    } else {
                        2.15
                    };
                    push_ladder(atom_idx, center, ShellType::P, p_lo, p_hi, ratio_p);
                }
            }

            // L = 2 (spherical 5D via T_aux projection in RiJEngine): fits p*p and s*d products.
            // Pure spherical projection removes Cartesian r^2 S-trace linear dependence completely,
            // allowing diffuse product exponents (down to ~0.06) without rank truncation.
            if max_l >= 1 && aux_max_l_cap >= 2 && l_min[1].is_finite() {
                let d_lo = if has_diffuse {
                    let pp_lo = l_min[1] * 1.80;
                    let sd_lo = if l_min[2].is_finite() {
                        (l_min[0].min(min_exp) + l_min[2]) * 0.90
                    } else {
                        f64::INFINITY
                    };
                    pp_lo.min(sd_lo).max(0.055)
                } else {
                    (l_min[1] * 1.90).max(0.42)
                };
                let d_hi_raw = if l_max[2] > 0.0 {
                    (l_max[1] * 2.0).max(l_max[2] * 2.5)
                } else {
                    l_max[1] * 2.0
                };
                let d_hi = if compact_large {
                    d_hi_raw.min(12.0)
                } else {
                    d_hi_raw.min(80.0)
                }
                .max(d_lo);
                let ratio_d = if compact_large {
                    2.90
                } else if has_diffuse {
                    2.48
                } else {
                    2.50
                };
                push_ladder(atom_idx, center, ShellType::D, d_lo, d_hi, ratio_d);
            }

            // L = 3 (spherical 7F via T_aux projection in RiJEngine): fits p*d polarization products.
            // Unpolarized S/P bases (max_l <= 1) automatically stay at L_aux <= 2 for GPU ERI3C.
            if max_l >= 2 && aux_max_l_cap >= 3 && l_min[2].is_finite() {
                let p_min_eff = if l_min[1].is_finite() { l_min[1] } else { min_exp };
                let p_max_eff = if l_max[1] > 0.0 { l_max[1].min(12.0) } else { 4.0 };
                let f_lo = if has_diffuse {
                    ((p_min_eff + l_min[2]) * 0.90).max(0.12)
                } else {
                    (p_min_eff + l_min[2]).max(if compact_large { 0.75 } else { 0.65 })
                };
                let f_hi = ((p_max_eff + l_max[2]) * 1.20).max(f_lo * 2.50);
                let ratio_f = if compact_large {
                    2.60
                } else if has_diffuse {
                    2.45
                } else {
                    2.20
                };
                push_ladder(atom_idx, center, ShellType::F, f_lo, f_hi, ratio_f);
            }
        }

        Self {
            name: format!("{}-auto-jfit", primary.name),
            shells,
            n_aux: ao_offset,
        }
    }

    fn build_from_loader(
        mol: &Molecule,
        primary: &BasisSet,
        tag: &str,
        loader: fn(u8) -> Option<Vec<(ShellType, Vec<f64>, Vec<f64>)>>,
    ) -> Self {
        let mut shells = Vec::new();
        let mut ao_offset = 0;
        let mut used_fallback = false;

        for (atom_idx, atom) in mol.atoms.iter().enumerate() {
            if let Some(atom_jfit) = loader(atom.z) {
                for (st, exps, coeffs) in atom_jfit {
                    shells.push(AuxiliaryShell {
                        atom_index: atom_idx,
                        center: atom.position_bohr,
                        shell_type: st,
                        exponents: exps,
                        coeffs,
                        ao_offset,
                    });
                    ao_offset += st.n_ao();
                }
            } else {
                used_fallback = true;
                let single_mol = Molecule::new(vec![atom.clone()], 0, 1);
                let atom_shells: Vec<Shell> = primary
                    .shells
                    .iter()
                    .filter(|s| s.atom_index == atom_idx)
                    .cloned()
                    .map(|mut s| {
                        s.atom_index = 0;
                        s
                    })
                    .collect();
                if !atom_shells.is_empty() {
                    let sub_bs = BasisSet {
                        name: primary.name.clone(),
                        shells: atom_shells,
                        n_ao: 0,
                        core_electrons: Vec::new(),
                        ecp_potentials: Vec::new(),
                    };
                    let fb = Self::build_auto_jfit(&single_mol, &sub_bs);
                    for mut sh in fb.shells {
                        sh.atom_index = atom_idx;
                        sh.ao_offset = ao_offset;
                        ao_offset += sh.n_functions();
                        shells.push(sh);
                    }
                }
            }
        }

        let name = if used_fallback {
            format!("{}-{tag}-hybrid", primary.name)
        } else {
            format!("{}-{tag}", primary.name)
        };
        Self {
            name,
            shells,
            n_aux: ao_offset,
        }
    }

    /// Constructs the contracted MolSSI BSE `def2-universal-jfit` (Weigend 2006) auxiliary
    /// basis set up to F-shells (`l <= 3`), falling back to `auto-jfit` for unsupported elements.
    pub fn build_def2_jfit(mol: &Molecule, primary: &BasisSet) -> Self {
        Self::build_from_loader(mol, primary, "def2-jfit", load_def2_jfit_for_element)
    }

    /// Constructs Grimme's `def2-mTZVPP/J` auxiliary basis set (using `def2-universal-jfit`
    /// for elements beyond Ar/Fe, falling back to `auto-jfit` if still missing).
    pub fn build_def2_mtzvpp_jfit(mol: &Molecule, primary: &BasisSet) -> Self {
        Self::build_from_loader(mol, primary, "def2-mtzvpp-j", load_def2_mtzvpp_jfit_for_element)
    }

    /// Constructs the contracted MolSSI BSE `def2-universal-jkfit` (`def2/JK`, Weigend 2008)
    /// auxiliary basis set up to G-shells (`l <= 4`), falling back to `auto-jfit` if missing.
    pub fn build_def2_jkfit(mol: &Molecule, primary: &BasisSet) -> Self {
        Self::build_from_loader(mol, primary, "def2-jkfit", load_def2_jkfit_for_element)
    }

    /// Auto-selects the DF-SCF / RI-JK auxiliary basis matching `primary.name`
    /// (defaulting to `def2-universal-jkfit`, keeping `/JK` separated from `/C`).
    pub fn build_jkfit_for_primary(mol: &Molecule, primary: &BasisSet) -> Self {
        Self::build_def2_jkfit(mol, primary)
    }

    /// Constructs the contracted MolSSI BSE `def2-SVP-RIFIT` (`def2-SVP/C`) auxiliary basis set
    /// up to F-shells (`l <= 3`), falling back to `auto-jfit` for unsupported elements.
    pub fn build_def2_svp_rifit(mol: &Molecule, primary: &BasisSet) -> Self {
        Self::build_from_loader(mol, primary, "def2-svp-rifit", load_def2_svp_rifit_for_element)
    }

    /// Constructs the contracted MolSSI BSE `def2-TZVP-RIFIT` (`def2-TZVP/C`) auxiliary basis set
    /// up to G-shells (`l <= 4`), falling back to `def2-svp-rifit` / `auto-jfit` if missing.
    pub fn build_def2_tzvp_rifit(mol: &Molecule, primary: &BasisSet) -> Self {
        Self::build_from_loader(mol, primary, "def2-tzvp-rifit", load_def2_tzvp_rifit_for_element)
    }

    /// Auto-selects the RI-MP2 / RI-CCSD correlation fitting auxiliary basis matching `primary.name`.
    pub fn build_def2_rifit_for_primary(mol: &Molecule, primary: &BasisSet) -> Self {
        let nm = primary.name.to_ascii_lowercase();
        if nm.contains("aug-cc-pvdz") || nm.contains("augccpvdz") {
            Self::build_from_loader(
                mol,
                primary,
                "aug-cc-pvdz-rifit",
                load_aug_cc_pvdz_rifit_for_element,
            )
        } else if nm.contains("cc-pvtz") || nm.contains("ccpvtz") {
            Self::build_from_loader(
                mol,
                primary,
                "cc-pvtz-rifit",
                load_cc_pvtz_rifit_for_element,
            )
        } else if nm.contains("cc-pvdz") || nm.contains("ccpvdz") {
            Self::build_from_loader(
                mol,
                primary,
                "cc-pvdz-rifit",
                load_cc_pvdz_rifit_for_element,
            )
        } else if nm.contains("tz") || nm.contains("mtzvpp") {
            Self::build_def2_tzvp_rifit(mol, primary)
        } else {
            Self::build_def2_svp_rifit(mol, primary)
        }
    }

    /// Constructs an auxiliary basis set from an external `.gbs` or MolSSI BSE `.json` file.
    /// Fails cleanly before SCF if any molecule element is missing from the file.
    pub fn from_external_file(path: &std::path::Path, mol: &Molecule) -> Result<Self, CalcError> {
        let data = ExternalBasisData::from_file(path)?;
        let mut shells = Vec::new();
        let mut ao_offset = 0usize;
        for (atom_idx, atom) in mol.atoms.iter().enumerate() {
            let elem_shells = data
                .aux_shells_for_element(atom.z)?
                .ok_or_else(|| {
                    CalcError::UnsupportedBasis(format!(
                        "Element '{}' not found in external auxiliary basis '{}'",
                        atom.symbol, data.name
                    ))
                })?;
            for (st, exps, coeffs) in elem_shells {
                shells.push(AuxiliaryShell {
                    atom_index: atom_idx,
                    center: atom.position_bohr,
                    shell_type: st,
                    exponents: exps,
                    coeffs,
                    ao_offset,
                });
                ao_offset += st.n_ao();
            }
        }
        Ok(Self {
            name: data.name,
            shells,
            n_aux: ao_offset,
        })
    }
}

// ---------------------------------------------------------------------------
// 2-Center Coulomb Metric: (P | Q)
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct Eri2CenterData {
    p: f64,
    q: f64,
    zeta: f64,
    rho: f64,
    wp: [f64; 3],
    wq: [f64; 3],
    prefactor: f64,
    boys: Vec<f64>,
    max_p: usize,
    max_q: usize,
    max_m: usize,
    vrr_cache: Vec<f64>,
}

impl Eri2CenterData {
    fn new(
        gamma_p: f64,
        r_p: [f64; 3],
        gamma_q: f64,
        r_q: [f64; 3],
        max_p: usize,
        max_q: usize,
    ) -> Self {
        let p = gamma_p;
        let q = gamma_q;
        let zeta = p + q;
        let rho = p * q / zeta;
        let w = [
            (p * r_p[0] + q * r_q[0]) / zeta,
            (p * r_p[1] + q * r_q[1]) / zeta,
            (p * r_p[2] + q * r_q[2]) / zeta,
        ];
        let wp = [w[0] - r_p[0], w[1] - r_p[1], w[2] - r_p[2]];
        let wq = [w[0] - r_q[0], w[1] - r_q[1], w[2] - r_q[2]];
        let pq2 = (r_p[0] - r_q[0]).powi(2) + (r_p[1] - r_q[1]).powi(2) + (r_p[2] - r_q[2]).powi(2);
        let max_m = max_p + max_q;
        let mut boys = vec![0.0; max_m + 1];
        boys_batch(max_m, rho * pq2, &mut boys);
        let prefactor = 2.0 * PI.powf(2.5) / (p * q * zeta.sqrt());

        let dp = max_p + 1;
        let dq = max_q + 1;
        let dm = max_m + 1;
        let cache_len = if max_m == 0 {
            0
        } else {
            dp * dp * dp * dq * dq * dq * dm
        };

        Self {
            p,
            q,
            zeta,
            rho,
            wp,
            wq,
            prefactor,
            boys,
            max_p,
            max_q,
            max_m,
            vrr_cache: vec![f64::NAN; cache_len],
        }
    }

    #[inline]
    fn vrr_index(&self, p: [u8; 3], q: [u8; 3], m: usize) -> usize {
        let dp = self.max_p + 1;
        let dq = self.max_q + 1;
        let dm = self.max_m + 1;
        let ip = ((p[0] as usize) * dp + (p[1] as usize)) * dp + (p[2] as usize);
        let iq = ((q[0] as usize) * dq + (q[1] as usize)) * dq + (q[2] as usize);
        (ip * (dq * dq * dq) + iq) * dm + m
    }

    fn vrr(&mut self, p: [u8; 3], q: [u8; 3], m: usize) -> f64 {
        if p == [0, 0, 0] && q == [0, 0, 0] {
            return self.prefactor * self.boys[m];
        }

        let idx = self.vrr_index(p, q, m);
        let cached = self.vrr_cache[idx];
        if !cached.is_nan() {
            return cached;
        }

        let p_exp = self.p;
        let q_exp = self.q;
        let zeta = self.zeta;
        let rho = self.rho;
        let wp = self.wp;
        let wq = self.wq;

        for axis in 0..3 {
            if p[axis] > 0 {
                let mut p1 = p;
                p1[axis] -= 1;
                let v_m1 = self.vrr(p1, q, m + 1);
                let mut val = wp[axis] * v_m1;

                if p1[axis] > 0 {
                    let mut p2 = p1;
                    p2[axis] -= 1;
                    let v2_m = self.vrr(p2, q, m);
                    let v2_m1 = self.vrr(p2, q, m + 1);
                    val += (p1[axis] as f64) / (2.0 * p_exp) * (v2_m - (rho / p_exp) * v2_m1);
                }

                if q[axis] > 0 {
                    let mut q1 = q;
                    q1[axis] -= 1;
                    let vq_m1 = self.vrr(p1, q1, m + 1);
                    val += (q[axis] as f64) / (2.0 * zeta) * vq_m1;
                }

                self.vrr_cache[idx] = val;
                return val;
            }
        }

        for axis in 0..3 {
            if q[axis] > 0 {
                let mut q1 = q;
                q1[axis] -= 1;
                let v_m1 = self.vrr(p, q1, m + 1);
                let mut val = wq[axis] * v_m1;

                if q1[axis] > 0 {
                    let mut q2 = q1;
                    q2[axis] -= 1;
                    let v2_m = self.vrr(p, q2, m);
                    let v2_m1 = self.vrr(p, q2, m + 1);
                    val += (q1[axis] as f64) / (2.0 * q_exp) * (v2_m - (rho / q_exp) * v2_m1);
                }

                self.vrr_cache[idx] = val;
                return val;
            }
        }

        unreachable!()
    }
}

pub fn eri_2center_primitive(
    p_lmn: [u8; 3],
    q_lmn: [u8; 3],
    gamma_p: f64,
    r_p: [f64; 3],
    gamma_q: f64,
    r_q: [f64; 3],
) -> f64 {
    let max_p = (p_lmn[0] + p_lmn[1] + p_lmn[2]) as usize;
    let max_q = (q_lmn[0] + q_lmn[1] + q_lmn[2]) as usize;
    let mut data = Eri2CenterData::new(gamma_p, r_p, gamma_q, r_q, max_p, max_q);
    data.vrr(p_lmn, q_lmn, 0)
}

/// Evaluates the 2-center Coulomb metric block (P | Q) between two auxiliary shells.
pub fn shell_2center_block(p_shell: &AuxiliaryShell, q_shell: &AuxiliaryShell) -> Matrix2D {
    let np = p_shell.n_functions();
    let nq = q_shell.n_functions();
    let mut block = Matrix2D::zeros(np, nq);
    let p_comps = p_shell.components();
    let q_comps = q_shell.components();

    for (pp,&alpha) in p_shell.exponents.iter().enumerate() {
        for (qq,&beta) in q_shell.exponents.iter().enumerate() {
            let mut data = Eri2CenterData::new(alpha,p_shell.center,beta,q_shell.center,
                p_shell.shell_type.angular_momentum() as usize,q_shell.shell_type.angular_momentum() as usize);
            for (i,&a) in p_comps.iter().enumerate() {
                let ca = p_shell.coeffs[pp]*primitive_norm(alpha,a);
                for (j,&b) in q_comps.iter().enumerate() {
                    let cb = q_shell.coeffs[qq]*primitive_norm(beta,b);
                    block.add_assign_at(i,j,ca*cb*data.vrr(a,b,0));
                }
            }
        }
    }
    block
}

/// Computes the full 2-center Coulomb metric matrix V_PQ = (P | Q).
pub fn compute_2center_coulomb_metric(aux_basis: &AuxiliaryBasisSet) -> Matrix2D {
    let n_aux = aux_basis.n_aux;
    let n_shells = aux_basis.shells.len();

    let shell_pairs: Vec<(usize, usize)> = (0..n_shells)
        .flat_map(|p| (0..=p).map(move |q| (p, q)))
        .collect();

    let blocks: Vec<((usize, usize), Matrix2D)> = shell_pairs
        .into_par_iter()
        .map(|(p, q)| {
            let blk = shell_2center_block(&aux_basis.shells[p], &aux_basis.shells[q]);
            ((p, q), blk)
        })
        .collect();

    let mut v = Matrix2D::zeros(n_aux, n_aux);
    for ((p, q), blk) in blocks {
        let p_off = aux_basis.shells[p].ao_offset;
        let q_off = aux_basis.shells[q].ao_offset;
        let np = aux_basis.shells[p].n_functions();
        let nq = aux_basis.shells[q].n_functions();

        for i in 0..np {
            for j in 0..nq {
                let val = blk.get(i, j);
                v.set(p_off + i, q_off + j, val);
                v.set(q_off + j, p_off + i, val);
            }
        }
    }
    v
}

/// Inverts the symmetric positive-definite 2-center metric matrix V = (P | Q)
/// using spectral thresholding to handle near-linear dependencies cleanly.
pub fn invert_coulomb_metric(v: &Matrix2D) -> Result<Matrix2D, CalcError> {
    let (v_inv, _) = invert_coulomb_metric_with_rank_info(v)?;
    Ok(v_inv)
}

/// Inverts the 2-center Coulomb metric matrix V = (P | Q) and also returns the number
/// of truncated near-zero eigenmodes (`0` when V is full rank).
pub fn invert_coulomb_metric_with_rank_info(v: &Matrix2D) -> Result<(Matrix2D, usize), CalcError> {
    calchem_tensor::invert_spd_with_rank_info(v, 1e-12)
}

// ---------------------------------------------------------------------------
// 3-Center Coulomb Integrals: (P | μ ν)
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct Eri3CenterData<'a> {
    p: f64,
    q: f64,
    zeta: f64,
    rho: f64,
    qc: [f64; 3],
    cd: [f64; 3],
    wp: [f64; 3],
    wq: [f64; 3],
    prefactor: f64,
    boys: [f64; 16],
    max_p: usize,
    max_ab: usize,
    max_m: usize,
    vrr_cache: &'a mut Vec<f64>,
}

/// Precomputed primitive pair for primary orbital shells `(i, j)` reused across all auxiliary shells `P`.
#[derive(Debug, Clone)]
struct PrecomputedPrimPair3C {
    q: f64,
    p_center: [f64; 3],
    qc: [f64; 3],
    qd: [f64; 3],
    cd: [f64; 3],
    two_pi25_kab_over_q: f64,
    ci_norm: [f64; 15],
    cj_norm: [f64; 15],
}

fn precompute_prim_pairs_3c(i_shell: &Shell, j_shell: &Shell) -> Vec<PrecomputedPrimPair3C> {
    let i_comps = i_shell.components();
    let j_comps = j_shell.components();
    let ni = i_comps.len();
    let nj = j_comps.len();
    let mut pairs = Vec::with_capacity(i_shell.primitives.len() * j_shell.primitives.len());
    let two_pi25 = 2.0 * PI.powf(2.5);

    for (i_prim, prim_i) in i_shell.primitives.iter().enumerate() {
        let mut ci_norm = [0.0f64; 15];
        for (ii, &i_lmn) in i_comps.iter().enumerate() {
            ci_norm[ii] = prim_i.coeff * i_shell.primitive_norm_for(i_prim, i_lmn);
        }
        for (j_prim, prim_j) in j_shell.primitives.iter().enumerate() {
            let pair_cd = GaussianPair::new(
                prim_i.exponent,
                i_shell.center,
                prim_j.exponent,
                j_shell.center,
            );
            if pair_cd.kab < 1e-18 {
                continue;
            }
            let mut cj_norm = [0.0f64; 15];
            for (jj, &j_lmn) in j_comps.iter().enumerate() {
                cj_norm[jj] = prim_j.coeff * j_shell.primitive_norm_for(j_prim, j_lmn);
            }
            let qd = [
                pair_cd.pa[0] + pair_cd.ab[0],
                pair_cd.pa[1] + pair_cd.ab[1],
                pair_cd.pa[2] + pair_cd.ab[2],
            ];
            let _ = (ni, nj);
            pairs.push(PrecomputedPrimPair3C {
                q: pair_cd.gamma,
                p_center: pair_cd.p,
                qc: pair_cd.pa,
                qd,
                cd: pair_cd.ab,
                two_pi25_kab_over_q: two_pi25 * pair_cd.kab / pair_cd.gamma,
                ci_norm,
                cj_norm,
            });
        }
    }
    pairs
}

impl<'a> Eri3CenterData<'a> {
    #[allow(clippy::too_many_arguments)]
    fn init_from_pair(
        gamma_p: f64,
        r_p: [f64; 3],
        pp: &PrecomputedPrimPair3C,
        max_p: usize,
        max_ab: usize,
        vrr_cache: &'a mut Vec<f64>,
    ) -> Self {
        let p = gamma_p;
        let q = pp.q;
        let zeta = p + q;
        let inv_zeta = 1.0 / zeta;
        let rho = p * q * inv_zeta;
        let w = [
            (p * r_p[0] + q * pp.p_center[0]) * inv_zeta,
            (p * r_p[1] + q * pp.p_center[1]) * inv_zeta,
            (p * r_p[2] + q * pp.p_center[2]) * inv_zeta,
        ];
        let wp = [w[0] - r_p[0], w[1] - r_p[1], w[2] - r_p[2]];
        let wq = [
            w[0] - pp.p_center[0],
            w[1] - pp.p_center[1],
            w[2] - pp.p_center[2],
        ];
        let dx = r_p[0] - pp.p_center[0];
        let dy = r_p[1] - pp.p_center[1];
        let dz = r_p[2] - pp.p_center[2];
        let pq2 = dx * dx + dy * dy + dz * dz;
        let max_m = max_p + max_ab;
        let mut boys = [0.0f64; 16];
        boys_batch(max_m, rho * pq2, &mut boys[..=max_m]);
        let prefactor = pp.two_pi25_kab_over_q / (p * zeta.sqrt());

        let dp = max_p + 1;
        let dab = max_ab + 1;
        let dm = max_m + 1;
        let cache_len = if max_m == 0 {
            0
        } else {
            dp * dp * dp * dab * dab * dab * dm
        };
        if vrr_cache.len() < cache_len {
            vrr_cache.resize(cache_len, f64::NAN);
        }
        vrr_cache[..cache_len].fill(f64::NAN);

        Self {
            p,
            q,
            zeta,
            rho,
            qc: pp.qc,
            cd: pp.cd,
            wp,
            wq,
            prefactor,
            boys,
            max_p,
            max_ab,
            max_m,
            vrr_cache,
        }
    }

    #[inline]
    fn vrr_index(&self, p: [u8; 3], c: [u8; 3], m: usize) -> usize {
        let dp = self.max_p + 1;
        let dc = self.max_ab + 1;
        let dm = self.max_m + 1;
        let ip = ((p[0] as usize) * dp + (p[1] as usize)) * dp + (p[2] as usize);
        let ic = ((c[0] as usize) * dc + (c[1] as usize)) * dc + (c[2] as usize);
        (ip * (dc * dc * dc) + ic) * dm + m
    }

    fn vrr(&mut self, p: [u8; 3], c: [u8; 3], m: usize) -> f64 {
        if p == [0, 0, 0] && c == [0, 0, 0] {
            return self.prefactor * self.boys[m];
        }

        let idx = self.vrr_index(p, c, m);
        let cached = self.vrr_cache[idx];
        if !cached.is_nan() {
            return cached;
        }

        let p_exp = self.p;
        let q_exp = self.q;
        let zeta = self.zeta;
        let rho = self.rho;
        let wp = self.wp;
        let qc = self.qc;
        let wq = self.wq;

        for axis in 0..3 {
            if p[axis] > 0 {
                let mut p1 = p;
                p1[axis] -= 1;
                let v_m1 = self.vrr(p1, c, m + 1);
                let mut val = wp[axis] * v_m1;

                if p1[axis] > 0 {
                    let mut p2 = p1;
                    p2[axis] -= 1;
                    let v2_m = self.vrr(p2, c, m);
                    let v2_m1 = self.vrr(p2, c, m + 1);
                    val += (p1[axis] as f64) / (2.0 * p_exp) * (v2_m - (rho / p_exp) * v2_m1);
                }

                if c[axis] > 0 {
                    let mut c1 = c;
                    c1[axis] -= 1;
                    let vc_m1 = self.vrr(p1, c1, m + 1);
                    val += (c[axis] as f64) / (2.0 * zeta) * vc_m1;
                }

                self.vrr_cache[idx] = val;
                return val;
            }
        }

        for axis in 0..3 {
            if c[axis] > 0 {
                let mut c1 = c;
                c1[axis] -= 1;
                let v_m = self.vrr(p, c1, m);
                let v_m1 = self.vrr(p, c1, m + 1);
                let mut val = qc[axis] * v_m + wq[axis] * v_m1;

                if c1[axis] > 0 {
                    let mut c2 = c1;
                    c2[axis] -= 1;
                    let v2_m = self.vrr(p, c2, m);
                    let v2_m1 = self.vrr(p, c2, m + 1);
                    val += (c1[axis] as f64) / (2.0 * q_exp) * (v2_m - (rho / q_exp) * v2_m1);
                }

                if p[axis] > 0 {
                    let mut p1 = p;
                    p1[axis] -= 1;
                    let vp_m1 = self.vrr(p1, c1, m + 1);
                    val += (p[axis] as f64) / (2.0 * zeta) * vp_m1;
                }

                self.vrr_cache[idx] = val;
                return val;
            }
        }

        unreachable!()
    }

    fn hrr_ket(&mut self, p: [u8; 3], c: [u8; 3], d: [u8; 3]) -> f64 {
        for axis in 0..3 {
            if d[axis] > 0 {
                let mut d1 = d;
                d1[axis] -= 1;
                let mut c_plus = c;
                c_plus[axis] += 1;
                let cd_axis = self.cd[axis];
                let t1 = self.hrr_ket(p, c_plus, d1);
                let t2 = self.hrr_ket(p, c, d1);
                return t1 + cd_axis * t2;
            }
        }
        self.vrr(p, c, 0)
    }
}

pub fn eri_3center_primitive(
    p_lmn: [u8; 3],
    a_lmn: [u8; 3],
    b_lmn: [u8; 3],
    gamma_p: f64,
    r_p: [f64; 3],
    alpha: f64,
    r_a: [f64; 3],
    beta: f64,
    r_b: [f64; 3],
) -> f64 {
    let max_p = (p_lmn[0] + p_lmn[1] + p_lmn[2]) as usize;
    let max_ab = (a_lmn[0] + a_lmn[1] + a_lmn[2] + b_lmn[0] + b_lmn[1] + b_lmn[2]) as usize;
    let pair_cd = GaussianPair::new(alpha, r_a, beta, r_b);
    let qd = [
        pair_cd.pa[0] + pair_cd.ab[0],
        pair_cd.pa[1] + pair_cd.ab[1],
        pair_cd.pa[2] + pair_cd.ab[2],
    ];
    let pp = PrecomputedPrimPair3C {
        q: pair_cd.gamma,
        p_center: pair_cd.p,
        qc: pair_cd.pa,
        qd,
        cd: pair_cd.ab,
        two_pi25_kab_over_q: 2.0 * PI.powf(2.5) * pair_cd.kab / pair_cd.gamma,
        ci_norm: [1.0; 15],
        cj_norm: [1.0; 15],
    };
    let mut vrr_cache = Vec::new();
    let mut data = Eri3CenterData::init_from_pair(gamma_p, r_p, &pp, max_p, max_ab, &mut vrr_cache);
    data.hrr_ket(p_lmn, a_lmn, b_lmn)
}

/// Evaluates a 3-center contracted shell block `(P | i j)` using precomputed `(i, j)` primitive
/// pairs and a reusable thread-local `vrr_cache`, with zero heap allocations and closed-form
/// fast paths for S/P angular momenta.
fn shell_3center_block_precomputed(
    p_shell: &AuxiliaryShell,
    i_shell: &Shell,
    j_shell: &Shell,
    prim_pairs: &[PrecomputedPrimPair3C],
    out: &mut Vec<f64>,
    vrr_cache: &mut Vec<f64>,
) {
    let np = p_shell.n_functions();
    let ni = i_shell.n_functions();
    let nj = j_shell.n_functions();
    out.resize(np * ni * nj, 0.0);
    out.fill(0.0);
    if prim_pairs.is_empty() {
        return;
    }

    let p_comps = p_shell.components();
    let i_comps = i_shell.components();
    let j_comps = j_shell.components();
    let lp = p_shell.shell_type.angular_momentum() as usize;
    let li = i_shell.shell_type.angular_momentum() as usize;
    let lj = j_shell.shell_type.angular_momentum() as usize;
    let max_ab = li + lj;
    let r_p = p_shell.center;

    for (p_prim, &gamma_p) in p_shell.exponents.iter().enumerate() {
        let p_c_base = p_shell.coeffs[p_prim];
        let mut cp_norms = [0.0f64; 15];
        for (p_idx, &p_lmn) in p_comps.iter().enumerate() {
            cp_norms[p_idx] = p_c_base * primitive_norm(gamma_p, p_lmn);
        }

        // Fast closed-form paths for lp <= 1, li <= 1, lj <= 1 (covers all S/P combinations!)
        if lp <= 1 && li <= 1 && lj <= 1 {
            let max_m = lp + li + lj;
            let mut boys = [0.0f64; 4];
            for pp in prim_pairs {
                let p = gamma_p;
                let q = pp.q;
                let zeta = p + q;
                let inv_zeta = 1.0 / zeta;
                let rho = p * q * inv_zeta;
                let dx = r_p[0] - pp.p_center[0];
                let dy = r_p[1] - pp.p_center[1];
                let dz = r_p[2] - pp.p_center[2];
                let pq2 = dx * dx + dy * dy + dz * dz;
                boys_batch(max_m, rho * pq2, &mut boys[..=max_m]);
                let pref = pp.two_pi25_kab_over_q / (p * zeta.sqrt());

                let t0 = pref * boys[0];
                let t1 = if max_m >= 1 { pref * boys[1] } else { 0.0 };
                let t2 = if max_m >= 2 { pref * boys[2] } else { 0.0 };
                let t3 = if max_m >= 3 { pref * boys[3] } else { 0.0 };

                match (lp, li, lj) {
                    (0, 0, 0) => {
                        out[0] += cp_norms[0] * pp.ci_norm[0] * pp.cj_norm[0] * t0;
                    }
                    (0, 1, 0) => {
                        let wx = (p * r_p[0] + q * pp.p_center[0]) * inv_zeta;
                        let wy = (p * r_p[1] + q * pp.p_center[1]) * inv_zeta;
                        let wz = (p * r_p[2] + q * pp.p_center[2]) * inv_zeta;
                        let wq = [wx - pp.p_center[0], wy - pp.p_center[1], wz - pp.p_center[2]];
                        let scale = cp_norms[0] * pp.cj_norm[0];
                        for a in 0..3 {
                            out[a] += scale * pp.ci_norm[a] * (pp.qc[a] * t0 + wq[a] * t1);
                        }
                    }
                    (0, 0, 1) => {
                        let wx = (p * r_p[0] + q * pp.p_center[0]) * inv_zeta;
                        let wy = (p * r_p[1] + q * pp.p_center[1]) * inv_zeta;
                        let wz = (p * r_p[2] + q * pp.p_center[2]) * inv_zeta;
                        let wq = [wx - pp.p_center[0], wy - pp.p_center[1], wz - pp.p_center[2]];
                        let scale = cp_norms[0] * pp.ci_norm[0];
                        for b in 0..3 {
                            out[b] += scale * pp.cj_norm[b] * (pp.qd[b] * t0 + wq[b] * t1);
                        }
                    }
                    (1, 0, 0) => {
                        let wx = (p * r_p[0] + q * pp.p_center[0]) * inv_zeta;
                        let wy = (p * r_p[1] + q * pp.p_center[1]) * inv_zeta;
                        let wz = (p * r_p[2] + q * pp.p_center[2]) * inv_zeta;
                        let wp = [wx - r_p[0], wy - r_p[1], wz - r_p[2]];
                        let scale = pp.ci_norm[0] * pp.cj_norm[0];
                        for k in 0..3 {
                            out[k] += cp_norms[k] * scale * (wp[k] * t1);
                        }
                    }
                    (1, 1, 0) => {
                        let wx = (p * r_p[0] + q * pp.p_center[0]) * inv_zeta;
                        let wy = (p * r_p[1] + q * pp.p_center[1]) * inv_zeta;
                        let wz = (p * r_p[2] + q * pp.p_center[2]) * inv_zeta;
                        let wp = [wx - r_p[0], wy - r_p[1], wz - r_p[2]];
                        let wq = [wx - pp.p_center[0], wy - pp.p_center[1], wz - pp.p_center[2]];
                        let half_iz = 0.5 * inv_zeta * t1;
                        let i1 = [
                            pp.qc[0] * t1 + wq[0] * t2,
                            pp.qc[1] * t1 + wq[1] * t2,
                            pp.qc[2] * t1 + wq[2] * t2,
                        ];
                        let cj0 = pp.cj_norm[0];
                        for k in 0..3 {
                            let cpk = cp_norms[k] * cj0;
                            let wpk = wp[k];
                            for a in 0..3 {
                                let mut v = wpk * i1[a];
                                if a == k {
                                    v += half_iz;
                                }
                                out[k * 3 + a] += cpk * pp.ci_norm[a] * v;
                            }
                        }
                    }
                    (1, 0, 1) => {
                        let wx = (p * r_p[0] + q * pp.p_center[0]) * inv_zeta;
                        let wy = (p * r_p[1] + q * pp.p_center[1]) * inv_zeta;
                        let wz = (p * r_p[2] + q * pp.p_center[2]) * inv_zeta;
                        let wp = [wx - r_p[0], wy - r_p[1], wz - r_p[2]];
                        let wq = [wx - pp.p_center[0], wy - pp.p_center[1], wz - pp.p_center[2]];
                        let half_iz = 0.5 * inv_zeta * t1;
                        let j1 = [
                            pp.qd[0] * t1 + wq[0] * t2,
                            pp.qd[1] * t1 + wq[1] * t2,
                            pp.qd[2] * t1 + wq[2] * t2,
                        ];
                        let ci0 = pp.ci_norm[0];
                        for k in 0..3 {
                            let cpk = cp_norms[k] * ci0;
                            let wpk = wp[k];
                            for b in 0..3 {
                                let mut v = wpk * j1[b];
                                if b == k {
                                    v += half_iz;
                                }
                                out[k * 3 + b] += cpk * pp.cj_norm[b] * v;
                            }
                        }
                    }
                    (0, 1, 1) => {
                        let wx = (p * r_p[0] + q * pp.p_center[0]) * inv_zeta;
                        let wy = (p * r_p[1] + q * pp.p_center[1]) * inv_zeta;
                        let wz = (p * r_p[2] + q * pp.p_center[2]) * inv_zeta;
                        let wq = [wx - pp.p_center[0], wy - pp.p_center[1], wz - pp.p_center[2]];
                        let diag_term = (t0 - (rho / q) * t1) / (2.0 * q);
                        let b0 = [
                            pp.qd[0] * t0 + wq[0] * t1,
                            pp.qd[1] * t0 + wq[1] * t1,
                            pp.qd[2] * t0 + wq[2] * t1,
                        ];
                        let b1 = [
                            pp.qd[0] * t1 + wq[0] * t2,
                            pp.qd[1] * t1 + wq[1] * t2,
                            pp.qd[2] * t1 + wq[2] * t2,
                        ];
                        let cp0 = cp_norms[0];
                        for a in 0..3 {
                            let cpa = cp0 * pp.ci_norm[a];
                            for b in 0..3 {
                                let mut v = pp.qc[a] * b0[b] + wq[a] * b1[b];
                                if a == b {
                                    v += diag_term;
                                }
                                out[a * 3 + b] += cpa * pp.cj_norm[b] * v;
                            }
                        }
                    }
                    (1, 1, 1) => {
                        let wx = (p * r_p[0] + q * pp.p_center[0]) * inv_zeta;
                        let wy = (p * r_p[1] + q * pp.p_center[1]) * inv_zeta;
                        let wz = (p * r_p[2] + q * pp.p_center[2]) * inv_zeta;
                        let wp = [wx - r_p[0], wy - r_p[1], wz - r_p[2]];
                        let wq = [wx - pp.p_center[0], wy - pp.p_center[1], wz - pp.p_center[2]];
                        let half_iz = 0.5 * inv_zeta;
                        let diag1 = (t1 - (rho / q) * t2) / (2.0 * q);
                        let i1 = [
                            pp.qc[0] * t1 + wq[0] * t2,
                            pp.qc[1] * t1 + wq[1] * t2,
                            pp.qc[2] * t1 + wq[2] * t2,
                        ];
                        let j1 = [
                            pp.qd[0] * t1 + wq[0] * t2,
                            pp.qd[1] * t1 + wq[1] * t2,
                            pp.qd[2] * t1 + wq[2] * t2,
                        ];
                        let j2 = [
                            pp.qd[0] * t2 + wq[0] * t3,
                            pp.qd[1] * t2 + wq[1] * t3,
                            pp.qd[2] * t2 + wq[2] * t3,
                        ];
                        let mut ab1 = [[0.0f64; 3]; 3];
                        for a in 0..3 {
                            for b in 0..3 {
                                let mut v = pp.qc[a] * j1[b] + wq[a] * j2[b];
                                if a == b {
                                    v += diag1;
                                }
                                ab1[a][b] = v;
                            }
                        }
                        for k in 0..3 {
                            let cpk = cp_norms[k];
                            let wpk = wp[k];
                            for a in 0..3 {
                                let cpka = cpk * pp.ci_norm[a];
                                let a_eq_k = a == k;
                                let i1_a = i1[a];
                                for b in 0..3 {
                                    let mut v = wpk * ab1[a][b];
                                    if a_eq_k {
                                        v += half_iz * j1[b];
                                    }
                                    if b == k {
                                        v += half_iz * i1_a;
                                    }
                                    out[(k * 3 + a) * 3 + b] += cpka * pp.cj_norm[b] * v;
                                }
                            }
                        }
                    }
                    _ => unreachable!(),
                }
            }
            continue;
        }

        // General zero-allocation Obara-Saika VRR/HRR for D/F/G shells
        for pp in prim_pairs {
            let mut data = Eri3CenterData::init_from_pair(
                gamma_p, r_p, pp, lp, max_ab, vrr_cache,
            );
            for (p_idx, &p_lmn) in p_comps.iter().enumerate() {
                let cp = cp_norms[p_idx];
                for (i_idx, &i_lmn) in i_comps.iter().enumerate() {
                    let cpi = cp * pp.ci_norm[i_idx];
                    for (j_idx, &j_lmn) in j_comps.iter().enumerate() {
                        let val = data.hrr_ket(p_lmn, i_lmn, j_lmn);
                        out[(p_idx * ni + i_idx) * nj + j_idx] += cpi * pp.cj_norm[j_idx] * val;
                    }
                }
            }
        }
    }
}

/// Evaluates a 3-center contracted shell block: (P | i j) where P is an auxiliary shell
/// and (i, j) are orbital shells, writing into `out` (resized to `np * ni * nj`) in `[P][i][j]` order.
pub fn shell_3center_block_into(
    p_shell: &AuxiliaryShell,
    i_shell: &Shell,
    j_shell: &Shell,
    out: &mut Vec<f64>,
) {
    let prim_pairs = precompute_prim_pairs_3c(i_shell, j_shell);
    let mut vrr_cache = Vec::new();
    shell_3center_block_precomputed(p_shell, i_shell, j_shell, &prim_pairs, out, &mut vrr_cache);
}

/// Evaluates a 3-center contracted shell block: (P | i j) where P is an auxiliary shell
/// and (i, j) are orbital shells. Returns a 3D block flattened as [P][i][j].
pub fn shell_3center_block(p_shell: &AuxiliaryShell, i_shell: &Shell, j_shell: &Shell) -> Vec<f64> {
    let mut out = Vec::new();
    shell_3center_block_into(p_shell, i_shell, j_shell, &mut out);
    out
}

/// Projects a Cartesian 2-center Coulomb metric $V_{\text{cart}}$ (`n_aux x n_aux`)
/// into the pure spherical harmonic (`5D/7F`) auxiliary subspace: $V_{\text{sph}} = T_{\text{aux}}^T V_{\text{cart}} T_{\text{aux}}$.
pub fn project_aux_metric_to_spherical(aux: &AuxiliaryBasisSet, v_cart: &Matrix2D) -> Matrix2D {
    let n_cart = aux.n_aux;
    let mut sph_offsets = Vec::with_capacity(aux.shells.len());
    let mut n_sph = 0usize;
    for sh in &aux.shells {
        sph_offsets.push(n_sph);
        n_sph += sh.shell_type.n_ao_spherical();
    }
    let (_, _, d_blk) = shell_cart_to_sph(ShellType::D);
    let (_, _, f_blk) = shell_cart_to_sph(ShellType::F);
    let (_, _, g_blk) = shell_cart_to_sph(ShellType::G);

    // Step 1: tmp (n_cart x n_sph) = V_cart * T_aux (block-diagonal right multiplication)
    let mut tmp = vec![0.0f64; n_cart * n_sph];
    tmp.par_chunks_mut(n_sph)
        .enumerate()
        .for_each(|(r, tmp_row)| {
            let v_row = &v_cart.data[r * n_cart..(r + 1) * n_cart];
            for (sh_idx, sh) in aux.shells.iter().enumerate() {
                let c_off = sh.ao_offset;
                let s_off = sph_offsets[sh_idx];
                match sh.shell_type {
                    ShellType::S => tmp_row[s_off] = v_row[c_off],
                    ShellType::P => {
                        tmp_row[s_off..s_off + 3].copy_from_slice(&v_row[c_off..c_off + 3]);
                    }
                    ShellType::D => {
                        for s in 0..5 {
                            let mut acc = 0.0;
                            for c in 0..6 {
                                acc += v_row[c_off + c] * d_blk[c * 5 + s];
                            }
                            tmp_row[s_off + s] = acc;
                        }
                    }
                    ShellType::F => {
                        for s in 0..7 {
                            let mut acc = 0.0;
                            for c in 0..10 {
                                acc += v_row[c_off + c] * f_blk[c * 7 + s];
                            }
                            tmp_row[s_off + s] = acc;
                        }
                    }
                    ShellType::G => {
                        for s in 0..9 {
                            let mut acc = 0.0;
                            for c in 0..15 {
                                acc += v_row[c_off + c] * g_blk[c * 9 + s];
                            }
                            tmp_row[s_off + s] = acc;
                        }
                    }
                }
            }
        });

    // Step 2: V_sph (n_sph x n_sph) = T_aux^T * tmp (block-diagonal left multiplication)
    let mut v_sph = Matrix2D::zeros(n_sph, n_sph);
    for (sh_idx, sh) in aux.shells.iter().enumerate() {
        let c_off = sh.ao_offset;
        let s_off = sph_offsets[sh_idx];
        match sh.shell_type {
            ShellType::S => {
                v_sph.data[s_off * n_sph..(s_off + 1) * n_sph]
                    .copy_from_slice(&tmp[c_off * n_sph..(c_off + 1) * n_sph]);
            }
            ShellType::P => {
                v_sph.data[s_off * n_sph..(s_off + 3) * n_sph]
                    .copy_from_slice(&tmp[c_off * n_sph..(c_off + 3) * n_sph]);
            }
            ShellType::D => {
                for s in 0..5 {
                    let dst = &mut v_sph.data[(s_off + s) * n_sph..(s_off + s + 1) * n_sph];
                    for c in 0..6 {
                        let w = d_blk[c * 5 + s];
                        if w != 0.0 {
                            let src = &tmp[(c_off + c) * n_sph..(c_off + c + 1) * n_sph];
                            for col in 0..n_sph {
                                dst[col] += w * src[col];
                            }
                        }
                    }
                }
            }
            ShellType::F => {
                for s in 0..7 {
                    let dst = &mut v_sph.data[(s_off + s) * n_sph..(s_off + s + 1) * n_sph];
                    for c in 0..10 {
                        let w = f_blk[c * 7 + s];
                        if w != 0.0 {
                            let src = &tmp[(c_off + c) * n_sph..(c_off + c + 1) * n_sph];
                            for col in 0..n_sph {
                                dst[col] += w * src[col];
                            }
                        }
                    }
                }
            }
            ShellType::G => {
                for s in 0..9 {
                    let dst = &mut v_sph.data[(s_off + s) * n_sph..(s_off + s + 1) * n_sph];
                    for c in 0..15 {
                        let w = g_blk[c * 9 + s];
                        if w != 0.0 {
                            let src = &tmp[(c_off + c) * n_sph..(c_off + c + 1) * n_sph];
                            for col in 0..n_sph {
                                dst[col] += w * src[col];
                            }
                        }
                    }
                }
            }
        }
    }
    // Enforce exact symmetry against floating-point rounding
    for i in 0..n_sph {
        for j in 0..i {
            let avg = 0.5 * (v_sph.data[i * n_sph + j] + v_sph.data[j * n_sph + i]);
            v_sph.data[i * n_sph + j] = avg;
            v_sph.data[j * n_sph + i] = avg;
        }
    }
    v_sph
}

/// Projects a Cartesian auxiliary vector `v_cart` into spherical auxiliary space: `v_sph = T_aux^T v_cart`.
fn project_cart_to_sph_vec(aux: &AuxiliaryBasisSet, v_cart: &[f64]) -> Vec<f64> {
    let (_, _, d_blk) = shell_cart_to_sph(ShellType::D);
    let (_, _, f_blk) = shell_cart_to_sph(ShellType::F);
    let (_, _, g_blk) = shell_cart_to_sph(ShellType::G);
    let n_sph: usize = aux.shells.iter().map(|s| s.shell_type.n_ao_spherical()).sum();
    let mut v_sph = vec![0.0f64; n_sph];
    let mut s_off = 0usize;
    for sh in &aux.shells {
        let c_off = sh.ao_offset;
        match sh.shell_type {
            ShellType::S => {
                v_sph[s_off] = v_cart[c_off];
                s_off += 1;
            }
            ShellType::P => {
                v_sph[s_off..s_off + 3].copy_from_slice(&v_cart[c_off..c_off + 3]);
                s_off += 3;
            }
            ShellType::D => {
                for s in 0..5 {
                    let mut acc = 0.0;
                    for c in 0..6 {
                        acc += d_blk[c * 5 + s] * v_cart[c_off + c];
                    }
                    v_sph[s_off + s] = acc;
                }
                s_off += 5;
            }
            ShellType::F => {
                for s in 0..7 {
                    let mut acc = 0.0;
                    for c in 0..10 {
                        acc += f_blk[c * 7 + s] * v_cart[c_off + c];
                    }
                    v_sph[s_off + s] = acc;
                }
                s_off += 7;
            }
            ShellType::G => {
                for s in 0..9 {
                    let mut acc = 0.0;
                    for c in 0..15 {
                        acc += g_blk[c * 9 + s] * v_cart[c_off + c];
                    }
                    v_sph[s_off + s] = acc;
                }
                s_off += 9;
            }
        }
    }
    v_sph
}

/// Lifts a spherical auxiliary solution vector `x_sph` back to Cartesian contraction weights: `x_cart = T_aux x_sph`.
fn lift_sph_to_cart_vec(aux: &AuxiliaryBasisSet, x_sph: &[f64]) -> Vec<f64> {
    let (_, _, d_blk) = shell_cart_to_sph(ShellType::D);
    let (_, _, f_blk) = shell_cart_to_sph(ShellType::F);
    let (_, _, g_blk) = shell_cart_to_sph(ShellType::G);
    let mut x_cart = vec![0.0f64; aux.n_aux];
    let mut s_off = 0usize;
    for sh in &aux.shells {
        let c_off = sh.ao_offset;
        match sh.shell_type {
            ShellType::S => {
                x_cart[c_off] = x_sph[s_off];
                s_off += 1;
            }
            ShellType::P => {
                x_cart[c_off..c_off + 3].copy_from_slice(&x_sph[s_off..s_off + 3]);
                s_off += 3;
            }
            ShellType::D => {
                for c in 0..6 {
                    let mut acc = 0.0;
                    for s in 0..5 {
                        acc += d_blk[c * 5 + s] * x_sph[s_off + s];
                    }
                    x_cart[c_off + c] = acc;
                }
                s_off += 5;
            }
            ShellType::F => {
                for c in 0..10 {
                    let mut acc = 0.0;
                    for s in 0..7 {
                        acc += f_blk[c * 7 + s] * x_sph[s_off + s];
                    }
                    x_cart[c_off + c] = acc;
                }
                s_off += 7;
            }
            ShellType::G => {
                for c in 0..15 {
                    let mut acc = 0.0;
                    for s in 0..9 {
                        acc += g_blk[c * 9 + s] * x_sph[s_off + s];
                    }
                    x_cart[c_off + c] = acc;
                }
                s_off += 9;
            }
        }
    }
    x_cart
}

// ---------------------------------------------------------------------------
// RI-J Coulomb Matrix Builder
// ---------------------------------------------------------------------------

struct GpuRijStreamState {
    streamer: calchem_cuda::GpuRijStreamer,
    chunks: Vec<(usize, usize, usize, usize)>,
}

/// RI-J Coulomb Engine managing auxiliary basis, metric inversion, and
/// fast O(N^3) Coulomb matrix accumulation with optional 3-center tensor caching
/// and Schwarz screening.
pub struct RiJEngine {
    pub use_gpu: bool,
    pub aux_basis: AuxiliaryBasisSet,
    pub spherical_aux: bool,
    pub metric_factor: SpdFactor,
    pub metric_truncated_modes: usize,
    pub cached_b: Option<Vec<f64>>,
    packed_b: Option<calchem_cuda::ResidentRijTensor>,
    gpu_streamer: Option<GpuRijStreamState>,
    // One entry per independent AO product, indexing the full density and its transpose.
    packed_pairs: Vec<(usize, usize)>,
    direct_cache: OnceLock<Option<DirectRijCache>>,
    pub n_ao: usize,
    pub aux_diag_bounds: Vec<f64>,
    pub gpu_kernel_invocations: AtomicUsize,
    pub gpu_fallback_invocations: AtomicUsize,
}

struct PrecomputedGradPrimPair3C {
    alpha: f64,
    beta: f64,
}

struct PrecomputedPrimaryPairMeta3C {
    i_idx: usize,
    j_idx: usize,
    ni: usize,
    nj: usize,
    q_ij: f64,
    d_max: f64,
    /// `ni * nj`, already scaled by `deg` (`1.0` if `i == j`, `2.0` otherwise).
    d_block_deg: Vec<f64>,
    prim_pairs: Vec<PrecomputedPrimPair3C>,
    grad_prim_pairs: Vec<PrecomputedGradPrimPair3C>,
}

fn precompute_primary_pair_metas_3c(
    primary: &BasisSet,
    primary_bounds: &[f64],
    density: &Matrix2D,
    need_grad_prims: bool,
) -> Vec<PrecomputedPrimaryPairMeta3C> {
    let n_primary_shells = primary.shells.len();
    let max_q = primary_bounds.iter().copied().fold(0.0f64, f64::max);
    let pair_indices: Vec<(usize, usize)> = (0..n_primary_shells)
        .flat_map(|i| (0..=i).map(move |j| (i, j)))
        .filter(|&(i, j)| primary_bounds[i * n_primary_shells + j] * max_q >= 1e-18 || primary_bounds[i * n_primary_shells + j] >= 1e-13)
        .collect();
    let two_pi25 = 2.0 * PI.powf(2.5);

    pair_indices
        .into_par_iter()
        .filter_map(|(i_idx, j_idx)| {
            let q_ij = primary_bounds[i_idx * n_primary_shells + j_idx];
            if q_ij < 1e-13 {
                return None;
            }
            let i_shell = &primary.shells[i_idx];
            let j_shell = &primary.shells[j_idx];
            let i_comps = i_shell.components();
            let j_comps = j_shell.components();
            let ni = i_comps.len();
            let nj = j_comps.len();
            let i_off = i_shell.ao_offset;
            let j_off = j_shell.ao_offset;
            let deg = if i_idx == j_idx { 1.0 } else { 2.0 };

            let mut d_block_deg = vec![0.0f64; ni * nj];
            let mut d_max = 0.0f64;
            for mu in 0..ni {
                for nu in 0..nj {
                    let v = deg * density.get(i_off + mu, j_off + nu);
                    d_block_deg[mu * nj + nu] = v;
                    d_max = d_max.max(v.abs());
                }
            }

            let mut prim_pairs = Vec::with_capacity(i_shell.primitives.len() * j_shell.primitives.len());
            let mut grad_prim_pairs = if need_grad_prims {
                Vec::with_capacity(i_shell.primitives.len() * j_shell.primitives.len())
            } else {
                Vec::new()
            };

            for (i_prim, prim_i) in i_shell.primitives.iter().enumerate() {
                let mut ci_norm = [0.0f64; 15];
                for (ii, &i_lmn) in i_comps.iter().enumerate() {
                    ci_norm[ii] = prim_i.coeff * i_shell.primitive_norm_for(i_prim, i_lmn);
                }
                for (j_prim, prim_j) in j_shell.primitives.iter().enumerate() {
                    let pair_cd = GaussianPair::new(
                        prim_i.exponent,
                        i_shell.center,
                        prim_j.exponent,
                        j_shell.center,
                    );
                    if pair_cd.kab < 1e-18 {
                        continue;
                    }
                    let mut cj_norm = [0.0f64; 15];
                    for (jj, &j_lmn) in j_comps.iter().enumerate() {
                        cj_norm[jj] = prim_j.coeff * j_shell.primitive_norm_for(j_prim, j_lmn);
                    }
                    let qd = [
                        pair_cd.pa[0] + pair_cd.ab[0],
                        pair_cd.pa[1] + pair_cd.ab[1],
                        pair_cd.pa[2] + pair_cd.ab[2],
                    ];
                    let pp = PrecomputedPrimPair3C {
                        q: pair_cd.gamma,
                        p_center: pair_cd.p,
                        qc: pair_cd.pa,
                        qd,
                        cd: pair_cd.ab,
                        two_pi25_kab_over_q: two_pi25 * pair_cd.kab / pair_cd.gamma,
                        ci_norm,
                        cj_norm,
                    };
                    if need_grad_prims {
                        grad_prim_pairs.push(PrecomputedGradPrimPair3C {
                            alpha: prim_i.exponent,
                            beta: prim_j.exponent,
                        });
                    }
                    prim_pairs.push(pp);
                }
            }
            if prim_pairs.is_empty() {
                return None;
            }
            Some(PrecomputedPrimaryPairMeta3C {
                i_idx,
                j_idx,
                ni,
                nj,
                q_ij,
                d_max,
                d_block_deg,
                prim_pairs,
                grad_prim_pairs,
            })
        })
        .collect()
}

struct DirectAuxPrimHermite {
    shell_idx: usize,
    bound: f64,
    gamma_p: f64,
    r_p: [f64; 3],
    h_offset: usize,
}

struct DirectAuxShellMeta {
    lp: usize,
    n_herm_p: usize,
    ao_offset: usize,
    np: usize,
    bound: f64,
    prim_start: usize,
    n_prims: usize,
}

struct DirectPrimPairHermite {
    q: f64,
    p_center: [f64; 3],
    two_pi25_kab_over_q: f64,
    h_offset: usize,
}

struct DirectPrimaryPairMeta {
    i_idx: usize,
    j_idx: usize,
    ni: usize,
    nj: usize,
    q_ij: f64,
    l_ij: usize,
    n_herm_ij: usize,
    prim_start: usize,
    n_prims: usize,
}

struct DirectRijCache {
    max_lp: usize,
    max_lij: usize,
    max_aux_bound: f64,
    max_q_ij: f64,
    aux_shells: Vec<DirectAuxShellMeta>,
    aux_prims: Vec<DirectAuxPrimHermite>,
    aux_prims_by_lp: Vec<Vec<usize>>,
    aux_h: Vec<f64>,
    pairs: Vec<DirectPrimaryPairMeta>,
    pairs_by_lij: Vec<Vec<usize>>,
    pair_prims: Vec<DirectPrimPairHermite>,
    pair_h: Vec<f64>,
    /// `tuv_add_maps[lp * 7 + lij]` maps `hp * n_herm_ij + hij` to `tet_idx(tp+ti, up+ui, vp+vi)`.
    tuv_add_maps: Vec<Vec<u16>>,
}

#[inline(always)]
fn md_downward_gen_16_impl<F>(
    l_max: usize,
    dx: &[f64; 16],
    dy: &[f64; 16],
    dz: &[f64; 16],
    ts: &[f64; 16],
    pref: &[f64; 16],
    scale: &[f64; 16],
    r: &mut [[f64; 16]],
    mut boys_fn: F,
) where
    F: FnMut(usize, &[f64; 16], &mut [[f64; 16]]),
{
    let mut boys_soa = [[0.0f64; 16]; 14];
    let mut r_base = [[0.0f64; 16]; 14];
    boys_fn(l_max, ts, &mut boys_soa[..=l_max]);
    let mut pwr = *pref;
    for m in 0..=l_max {
        for c in 0..16 {
            r_base[m][c] = pwr[c] * boys_soa[m][c];
            pwr[c] *= scale[c];
        }
    }
    r[0] = r_base[l_max];
    for step in 1..=l_max {
        for d in (1..=step).rev() {
            let base_d = (d * (d + 1) * (d + 2)) / 6;
            let base_d1 = ((d - 1) * d * (d + 1)) / 6;
            let base_d2 = if d >= 2 {
                ((d - 2) * (d - 1) * d) / 6
            } else {
                0
            };

            let mut k = 0usize;
            for s in 0..d {
                let t_val = d - s;
                let has_t2 = t_val >= 2;
                let c2 = (t_val.saturating_sub(1)) as f64;
                for _v in 0..=s {
                    let dst = base_d + k;
                    let src1 = base_d1 + k;
                    if has_t2 {
                        let src2 = base_d2 + k;
                        for c in 0..16 {
                            r[dst][c] = dx[c] * r[src1][c] + c2 * r[src2][c];
                        }
                    } else {
                        for c in 0..16 {
                            r[dst][c] = dx[c] * r[src1][c];
                        }
                    }
                    k += 1;
                }
            }

            let row_d = base_d + (d * (d + 1)) / 2;
            let row_d1 = base_d1 + ((d - 1) * d) / 2;
            let row_d2 = if d >= 2 {
                base_d2 + ((d - 2) * (d - 1)) / 2
            } else {
                0
            };
            for v in 0..d {
                let u_val = d - v;
                let dst = row_d + v;
                let src1 = row_d1 + v;
                if u_val >= 2 {
                    let src2 = row_d2 + v;
                    let c2 = (u_val - 1) as f64;
                    for c in 0..16 {
                        r[dst][c] = dy[c] * r[src1][c] + c2 * r[src2][c];
                    }
                } else {
                    for c in 0..16 {
                        r[dst][c] = dy[c] * r[src1][c];
                    }
                }
            }

            let dst_z = row_d + d;
            let src1_z = row_d1 + (d - 1);
            if d >= 2 {
                let src2_z = row_d2 + (d - 2);
                let c2 = (d - 1) as f64;
                for c in 0..16 {
                    r[dst_z][c] = dz[c] * r[src1_z][c] + c2 * r[src2_z][c];
                }
            } else {
                for c in 0..16 {
                    r[dst_z][c] = dz[c] * r[src1_z][c];
                }
            }
        }
        r[0] = r_base[l_max - step];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_rij_pass1_batch16_avx512(
    l_tot: usize,
    n_herm_p: usize,
    n_herm_ij: usize,
    chunk: usize,
    dx: &[f64; 16],
    dy: &[f64; 16],
    dz: &[f64; 16],
    ts: &[f64; 16],
    pref: &[f64; 16],
    scale: &[f64; 16],
    d_batch: &[[f64; 16]],
    tuv_map: &[u16],
    boys_tbl: &[[f64; 24]],
    r_soa: &mut [[f64; 16]],
    v_herm: &mut [f64],
) {
    md_downward_gen_16_impl(
        l_tot,
        dx,
        dy,
        dz,
        ts,
        pref,
        scale,
        r_soa,
        |m, ts_in, out| unsafe { crate::boys::boys_batch_16_avx512(m, ts_in, boys_tbl, out) },
    );
    for hp in 0..n_herm_p {
        let map_row = &tuv_map[hp * n_herm_ij..(hp + 1) * n_herm_ij];
        let mut s16 = [0.0f64; 16];
        for hij in 0..n_herm_ij {
            let idx = map_row[hij] as usize;
            let r_row = &r_soa[idx];
            let d_row = &d_batch[hij];
            for c in 0..16 {
                s16[c] += d_row[c] * r_row[c];
            }
        }
        let mut sum_hp = 0.0f64;
        for c in 0..chunk {
            sum_hp += s16[c];
        }
        v_herm[hp] += sum_hp;
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_rij_pass1_batch16_core(
    l_tot: usize,
    n_herm_p: usize,
    n_herm_ij: usize,
    chunk: usize,
    dx: &[f64; 16],
    dy: &[f64; 16],
    dz: &[f64; 16],
    ts: &[f64; 16],
    pref: &[f64; 16],
    scale: &[f64; 16],
    d_batch: &[[f64; 16]],
    tuv_map: &[u16],
    r_soa: &mut [[f64; 16]],
    v_herm: &mut [f64],
) {
    md_downward_gen_16_impl(l_tot, dx, dy, dz, ts, pref, scale, r_soa, boys_batch_16);
    for hp in 0..n_herm_p {
        let map_row = &tuv_map[hp * n_herm_ij..(hp + 1) * n_herm_ij];
        let mut s16 = [0.0f64; 16];
        for hij in 0..n_herm_ij {
            let idx = map_row[hij] as usize;
            let r_row = &r_soa[idx];
            let d_row = &d_batch[hij];
            for c in 0..chunk {
                s16[c] += d_row[c] * r_row[c];
            }
        }
        let mut sum_hp = 0.0f64;
        for c in 0..chunk {
            sum_hp += s16[c];
        }
        v_herm[hp] += sum_hp;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_rij_pass2_batch16_avx512(
    l_tot: usize,
    n_herm_p: usize,
    n_herm_ij: usize,
    chunk: usize,
    dx: &[f64; 16],
    dy: &[f64; 16],
    dz: &[f64; 16],
    ts: &[f64; 16],
    pref: &[f64; 16],
    scale: &[f64; 16],
    x_batch: &[[f64; 16]],
    tuv_map: &[u16],
    boys_tbl: &[[f64; 24]],
    r_soa: &mut [[f64; 16]],
    j_herm: &mut [f64],
) {
    md_downward_gen_16_impl(
        l_tot,
        dx,
        dy,
        dz,
        ts,
        pref,
        scale,
        r_soa,
        |m, ts_in, out| unsafe { crate::boys::boys_batch_16_avx512(m, ts_in, boys_tbl, out) },
    );
    for hij in 0..n_herm_ij {
        let mut s16 = [0.0f64; 16];
        for hp in 0..n_herm_p {
            let idx = tuv_map[hp * n_herm_ij + hij] as usize;
            let r_row = &r_soa[idx];
            let x_row = &x_batch[hp];
            for c in 0..16 {
                s16[c] += x_row[c] * r_row[c];
            }
        }
        let mut sum_ij = 0.0f64;
        for c in 0..chunk {
            sum_ij += s16[c];
        }
        j_herm[hij] += sum_ij;
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_rij_pass2_batch16_core(
    l_tot: usize,
    n_herm_p: usize,
    n_herm_ij: usize,
    chunk: usize,
    dx: &[f64; 16],
    dy: &[f64; 16],
    dz: &[f64; 16],
    ts: &[f64; 16],
    pref: &[f64; 16],
    scale: &[f64; 16],
    x_batch: &[[f64; 16]],
    tuv_map: &[u16],
    r_soa: &mut [[f64; 16]],
    j_herm: &mut [f64],
) {
    md_downward_gen_16_impl(l_tot, dx, dy, dz, ts, pref, scale, r_soa, boys_batch_16);
    for hij in 0..n_herm_ij {
        let mut s16 = [0.0f64; 16];
        for hp in 0..n_herm_p {
            let idx = tuv_map[hp * n_herm_ij + hij] as usize;
            let r_row = &r_soa[idx];
            let x_row = &x_batch[hp];
            for c in 0..chunk {
                s16[c] += x_row[c] * r_row[c];
            }
        }
        let mut sum_ij = 0.0f64;
        for c in 0..chunk {
            sum_ij += s16[c];
        }
        j_herm[hij] += sum_ij;
    }
}

impl DirectRijCache {
    fn try_build(
        aux_basis: &AuxiliaryBasisSet,
        aux_diag_bounds: &[f64],
        primary: &BasisSet,
    ) -> Option<Self> {
        let max_lp = aux_basis
            .shells
            .iter()
            .map(|s| s.shell_type.angular_momentum() as usize)
            .max()
            .unwrap_or(0);
        let max_l_prim = primary
            .shells
            .iter()
            .map(|s| s.shell_type.angular_momentum() as usize)
            .max()
            .unwrap_or(0);
        let max_lij = 2 * max_l_prim;
        if max_lp > 6 || max_lij > 6 {
            return None;
        }

        let mut aux_shells = Vec::with_capacity(aux_basis.shells.len());
        let mut aux_prims = Vec::new();
        let mut aux_prims_by_lp = vec![Vec::new(); max_lp + 1];
        let mut aux_h = Vec::new();
        let mut max_aux_bound = 0.0f64;

        for (p_idx, p_shell) in aux_basis.shells.iter().enumerate() {
            let lp = p_shell.shell_type.angular_momentum() as usize;
            let n_herm_p = n_hermite_terms(lp);
            let comps_p = p_shell.components();
            let np = comps_p.len();
            let bound = aux_diag_bounds[p_idx];
            max_aux_bound = max_aux_bound.max(bound);
            let prim_start = aux_prims.len();

            for (pp_i, &gamma_p) in p_shell.exponents.iter().enumerate() {
                let c_base = p_shell.coeffs[pp_i];
                let ep = hermite_1d_table(lp, 0, 0.0, 0.0, gamma_p);
                let stride_t = lp + 1;
                let h_offset = aux_h.len();
                aux_h.resize(h_offset + np * n_herm_p, 0.0);
                let dst_slice = &mut aux_h[h_offset..h_offset + np * n_herm_p];
                for (pf, &lmn_p) in comps_p.iter().enumerate() {
                    let cp_norm = c_base * primitive_norm(gamma_p, lmn_p);
                    let row_x = (lmn_p[0] as usize) * stride_t;
                    let row_y = (lmn_p[1] as usize) * stride_t;
                    let row_z = (lmn_p[2] as usize) * stride_t;
                    let dst = &mut dst_slice[pf * n_herm_p..(pf + 1) * n_herm_p];
                    for tx in 0..=(lmn_p[0] as usize) {
                        let ex = cp_norm * ep[row_x + tx];
                        for ty in 0..=(lmn_p[1] as usize) {
                            let exy = ex * ep[row_y + ty];
                            for tz in 0..=(lmn_p[2] as usize) {
                                let sign = if ((tx + ty + tz) & 1) == 1 { -1.0 } else { 1.0 };
                                dst[hermite_tuv_idx(tx, ty, tz)] = sign * exy * ep[row_z + tz];
                            }
                        }
                    }
                }
                let ap_idx = aux_prims.len();
                aux_prims.push(DirectAuxPrimHermite {
                    shell_idx: p_idx,
                    bound,
                    gamma_p,
                    r_p: p_shell.center,
                    h_offset,
                });
                aux_prims_by_lp[lp].push(ap_idx);
            }
            aux_shells.push(DirectAuxShellMeta {
                lp,
                n_herm_p,
                ao_offset: p_shell.ao_offset,
                np,
                bound,
                prim_start,
                n_prims: aux_prims.len() - prim_start,
            });
        }

        let primary_bounds = shell_pair_bounds(primary);
        let n_primary_shells = primary.shells.len();
        let two_pi25 = 2.0 * PI.powf(2.5);
        let pair_indices: Vec<(usize, usize)> = (0..n_primary_shells)
            .flat_map(|i| (0..=i).map(move |j| (i, j)))
            .filter(|&(i, j)| {
                let q = primary_bounds[i * n_primary_shells + j];
                q >= 1e-13 && max_aux_bound * q >= 1e-12
            })
            .collect();

        struct BuiltPairTmp {
            i_idx: usize,
            j_idx: usize,
            ni: usize,
            nj: usize,
            q_ij: f64,
            l_ij: usize,
            n_herm_ij: usize,
            prims: Vec<(f64, [f64; 3], f64, Vec<f64>)>,
        }

        let built: Vec<BuiltPairTmp> = pair_indices
            .into_par_iter()
            .filter_map(|(i_idx, j_idx)| {
                let q_ij = primary_bounds[i_idx * n_primary_shells + j_idx];
                let sh_a = &primary.shells[i_idx];
                let sh_b = &primary.shells[j_idx];
                let la = sh_a.shell_type.angular_momentum() as usize;
                let lb = sh_b.shell_type.angular_momentum() as usize;
                let l_ij = la + lb;
                let n_herm_ij = n_hermite_terms(l_ij);
                let comps_a = sh_a.components();
                let comps_b = sh_b.components();
                let na = comps_a.len();
                let nb = comps_b.len();
                let stride_t = l_ij + 1;
                let stride_j = lb + 1;

                let mut prims = Vec::with_capacity(sh_a.primitives.len() * sh_b.primitives.len());
                for (ia_p, pa) in sh_a.primitives.iter().enumerate() {
                    let mut wa = [0.0f64; 10];
                    for (ii, &ca) in comps_a.iter().enumerate() {
                        wa[ii] = pa.coeff * sh_a.primitive_norm_for(ia_p, ca);
                    }
                    for (ib_p, pb) in sh_b.primitives.iter().enumerate() {
                        let pair_cd = GaussianPair::new(pa.exponent, sh_a.center, pb.exponent, sh_b.center);
                        if pair_cd.kab < 1e-18 {
                            continue;
                        }
                        let mut wb = [0.0f64; 10];
                        for (jj, &cb) in comps_b.iter().enumerate() {
                            wb[jj] = pb.coeff * sh_b.primitive_norm_for(ib_p, cb);
                        }
                        let ex = hermite_1d_table(la, lb, pair_cd.pa[0], pair_cd.pb[0], pair_cd.gamma);
                        let ey = hermite_1d_table(la, lb, pair_cd.pa[1], pair_cd.pb[1], pair_cd.gamma);
                        let ez = hermite_1d_table(la, lb, pair_cd.pa[2], pair_cd.pb[2], pair_cd.gamma);
                        let mut ht = vec![0.0f64; na * nb * n_herm_ij];
                        for (ii, &ca) in comps_a.iter().enumerate() {
                            let rx = (ca[0] as usize) * stride_j;
                            let ry = (ca[1] as usize) * stride_j;
                            let rz = (ca[2] as usize) * stride_j;
                            for (jj, &cb) in comps_b.iter().enumerate() {
                                let wab = wa[ii] * wb[jj];
                                let ex_ab = &ex[(rx + cb[0] as usize) * stride_t..];
                                let ey_ab = &ey[(ry + cb[1] as usize) * stride_t..];
                                let ez_ab = &ez[(rz + cb[2] as usize) * stride_t..];
                                let dst = &mut ht[(ii * nb + jj) * n_herm_ij..];
                                for t in 0..=(ca[0] + cb[0]) as usize {
                                    let ext = wab * ex_ab[t];
                                    for u in 0..=(ca[1] + cb[1]) as usize {
                                        let exy = ext * ey_ab[u];
                                        for v in 0..=(ca[2] + cb[2]) as usize {
                                            dst[hermite_tuv_idx(t, u, v)] = exy * ez_ab[v];
                                        }
                                    }
                                }
                            }
                        }
                        prims.push((
                            pair_cd.gamma,
                            pair_cd.p,
                            two_pi25 * pair_cd.kab / pair_cd.gamma,
                            ht,
                        ));
                    }
                }
                if prims.is_empty() {
                    return None;
                }
                Some(BuiltPairTmp {
                    i_idx,
                    j_idx,
                    ni: na,
                    nj: nb,
                    q_ij,
                    l_ij,
                    n_herm_ij,
                    prims,
                })
            })
            .collect();

        let mut pairs = Vec::with_capacity(built.len());
        let mut pairs_by_lij = vec![Vec::new(); max_lij + 1];
        let mut pair_prims = Vec::new();
        let mut pair_h = Vec::new();
        let mut max_q_ij = 0.0f64;

        for bp in built {
            let p_idx_meta = pairs.len();
            max_q_ij = max_q_ij.max(bp.q_ij);
            let prim_start = pair_prims.len();
            let n_prims = bp.prims.len();
            for (q, p_center, two_pi25_kab_over_q, mut ht) in bp.prims {
                let h_offset = pair_h.len();
                pair_h.append(&mut ht);
                pair_prims.push(DirectPrimPairHermite {
                    q,
                    p_center,
                    two_pi25_kab_over_q,
                    h_offset,
                });
            }
            pairs_by_lij[bp.l_ij].push(p_idx_meta);
            pairs.push(DirectPrimaryPairMeta {
                i_idx: bp.i_idx,
                j_idx: bp.j_idx,
                ni: bp.ni,
                nj: bp.nj,
                q_ij: bp.q_ij,
                l_ij: bp.l_ij,
                n_herm_ij: bp.n_herm_ij,
                prim_start,
                n_prims,
            });
        }

        let max_deg = max_lp.max(max_lij);
        let n_herm_deg = n_hermite_terms(max_deg);
        let mut tuv_list = vec![[0usize; 3]; n_herm_deg];
        for d in 0..=max_deg {
            for t in (0..=d).rev() {
                for u in (0..=(d - t)).rev() {
                    let v = d - t - u;
                    tuv_list[hermite_tuv_idx(t, u, v)] = [t, u, v];
                }
            }
        }
        let mut tuv_add_maps = vec![Vec::new(); 49];
        for lp in 0..=max_lp {
            let nh_p = n_hermite_terms(lp);
            for lij in 0..=max_lij {
                let nh_ij = n_hermite_terms(lij);
                let mut m = Vec::with_capacity(nh_p * nh_ij);
                for hp in 0..nh_p {
                    let [tp, up, vp] = tuv_list[hp];
                    for hij in 0..nh_ij {
                        let [ti, ui, vi] = tuv_list[hij];
                        m.push(hermite_tuv_idx(tp + ti, up + ui, vp + vi) as u16);
                    }
                }
                tuv_add_maps[lp * 7 + lij] = m;
            }
        }

        Some(Self {
            max_lp,
            max_lij,
            max_aux_bound,
            max_q_ij,
            aux_shells,
            aux_prims,
            aux_prims_by_lp,
            aux_h,
            pairs,
            pairs_by_lij,
            pair_prims,
            pair_h,
            tuv_add_maps,
        })
    }

    fn compute_coulomb(&self, engine: &RiJEngine, primary: &BasisSet, density: &Matrix2D) -> Matrix2D {
        let n_ao = primary.n_ao;
        let p_data = &density.data;

        // 0. Pre-contract density blocks into Hermite vectors per active primary pair.
        struct ActivePairInfo {
            meta_idx: usize,
            d_max: f64,
            q_ij: f64,
            prim_d_offset: usize,
        }
        let bucket_results: Vec<(Vec<ActivePairInfo>, Vec<f64>)> = self
            .pairs_by_lij
            .iter()
            .enumerate()
            .map(|(l_ij, idxs)| {
                let n_herm_ij = n_hermite_terms(l_ij);
                let mut active = Vec::new();
                let mut d_herm_flat = Vec::new();
                for &meta_idx in idxs {
                    let pm = &self.pairs[meta_idx];
                    let i_off = primary.shells[pm.i_idx].ao_offset;
                    let j_off = primary.shells[pm.j_idx].ao_offset;
                    let deg = if pm.i_idx == pm.j_idx { 1.0 } else { 2.0 };
                    let nij = pm.ni * pm.nj;
                    let mut d_blk = [0.0f64; 100];
                    let mut d_max = 0.0f64;
                    for mu in 0..pm.ni {
                        let row = &p_data[(i_off + mu) * n_ao + j_off..];
                        for nu in 0..pm.nj {
                            let val = deg * row[nu];
                            d_blk[mu * pm.nj + nu] = val;
                            d_max = d_max.max(val.abs());
                        }
                    }
                    if self.max_aux_bound * pm.q_ij * d_max < 1e-14 {
                        continue;
                    }
                    let prim_d_offset = d_herm_flat.len();
                    let out_len = pm.n_prims * n_herm_ij;
                    d_herm_flat.resize(prim_d_offset + out_len, 0.0);
                    for pi in 0..pm.n_prims {
                        let pr = &self.pair_prims[pm.prim_start + pi];
                        let h_mat = &self.pair_h[pr.h_offset..pr.h_offset + nij * n_herm_ij];
                        let dst = &mut d_herm_flat
                            [prim_d_offset + pi * n_herm_ij..prim_d_offset + (pi + 1) * n_herm_ij];
                        for ab in 0..nij {
                            let dv = d_blk[ab];
                            if dv == 0.0 {
                                continue;
                            }
                            let h_row = &h_mat[ab * n_herm_ij..(ab + 1) * n_herm_ij];
                            for h in 0..n_herm_ij {
                                dst[h] += dv * h_row[h];
                            }
                        }
                    }
                    active.push(ActivePairInfo {
                        meta_idx,
                        d_max,
                        q_ij: pm.q_ij,
                        prim_d_offset,
                    });
                }
                (active, d_herm_flat)
            })
            .collect();

        #[cfg(target_arch = "x86_64")]
        let use_avx512 =
            std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("fma");
        #[cfg(target_arch = "x86_64")]
        let boys_tbl = crate::boys::boys_table_16_ref();

        // 1. Pass 1: v_P = sum_{ij} (P|ij) D_ij (parallel over auxiliary shells)
        let v_vec: Vec<f64> = self
            .aux_shells
            .par_iter()
            .map_init(
                || vec![[0.0f64; 16]; n_hermite_terms(self.max_lp + self.max_lij)],
                |r_soa, ash| {
                    let mut v_local = vec![0.0f64; ash.np];
                    if ash.bound * self.max_q_ij < 1e-12 {
                        return v_local;
                    }
                    let mut v_herm = [0.0f64; 84];
                    let mut d_batch = [[0.0f64; 16]; 84];
                    let mut dx = [0.0f64; 16];
                    let mut dy = [0.0f64; 16];
                    let mut dz = [0.0f64; 16];
                    let mut ts = [0.0f64; 16];
                    let mut pref = [0.0f64; 16];
                    let mut scale = [0.0f64; 16];

                    for ap_i in ash.prim_start..ash.prim_start + ash.n_prims {
                        let ap = &self.aux_prims[ap_i];
                        v_herm[..ash.n_herm_p].fill(0.0);
                        let p_exp = ap.gamma_p;
                        let rp = ap.r_p;

                        for (l_ij, (active_list, d_herm_flat)) in bucket_results.iter().enumerate() {
                            if active_list.is_empty() {
                                continue;
                            }
                            let n_herm_ij = n_hermite_terms(l_ij);
                            let l_tot = ash.lp + l_ij;
                            let tuv_map = &self.tuv_add_maps[ash.lp * 7 + l_ij];

                            let mut count = 0usize;
                            for act in active_list {
                                if ash.bound * act.q_ij < 1e-12 || ash.bound * act.q_ij * act.d_max < 1e-14 {
                                    continue;
                                }
                                let pm = &self.pairs[act.meta_idx];
                                for pi in 0..pm.n_prims {
                                    let pr = &self.pair_prims[pm.prim_start + pi];
                                    let q_exp = pr.q;
                                    let zeta = p_exp + q_exp;
                                    let rho = p_exp * q_exp / zeta;
                                    let ddx = pr.p_center[0] - rp[0];
                                    let ddy = pr.p_center[1] - rp[1];
                                    let ddz = pr.p_center[2] - rp[2];
                                    dx[count] = ddx;
                                    dy[count] = ddy;
                                    dz[count] = ddz;
                                    ts[count] = rho * (ddx * ddx + ddy * ddy + ddz * ddz);
                                    pref[count] = pr.two_pi25_kab_over_q / (p_exp * zeta.sqrt());
                                    scale[count] = -2.0 * rho;
                                    let d_slice = &d_herm_flat
                                        [act.prim_d_offset + pi * n_herm_ij..act.prim_d_offset + (pi + 1) * n_herm_ij];
                                    for h in 0..n_herm_ij {
                                        d_batch[h][count] = d_slice[h];
                                    }
                                    count += 1;
                                    if count == 16 {
                                        #[cfg(target_arch = "x86_64")]
                                        if use_avx512 {
                                            unsafe {
                                                eval_rij_pass1_batch16_avx512(
                                                    l_tot,
                                                    ash.n_herm_p,
                                                    n_herm_ij,
                                                    16,
                                                    &dx,
                                                    &dy,
                                                    &dz,
                                                    &ts,
                                                    &pref,
                                                    &scale,
                                                    &d_batch[..n_herm_ij],
                                                    tuv_map,
                                                    boys_tbl,
                                                    r_soa,
                                                    &mut v_herm[..ash.n_herm_p],
                                                );
                                            }
                                        } else {
                                            eval_rij_pass1_batch16_core(
                                                l_tot,
                                                ash.n_herm_p,
                                                n_herm_ij,
                                                16,
                                                &dx,
                                                &dy,
                                                &dz,
                                                &ts,
                                                &pref,
                                                &scale,
                                                &d_batch[..n_herm_ij],
                                                tuv_map,
                                                r_soa,
                                                &mut v_herm[..ash.n_herm_p],
                                            );
                                        }
                                        #[cfg(not(target_arch = "x86_64"))]
                                        eval_rij_pass1_batch16_core(
                                            l_tot,
                                            ash.n_herm_p,
                                            n_herm_ij,
                                            16,
                                            &dx,
                                            &dy,
                                            &dz,
                                            &ts,
                                            &pref,
                                            &scale,
                                            &d_batch[..n_herm_ij],
                                            tuv_map,
                                            r_soa,
                                            &mut v_herm[..ash.n_herm_p],
                                        );
                                        count = 0;
                                    }
                                }
                            }
                            if count > 0 {
                                for pad in count..16 {
                                    dx[pad] = dx[0];
                                    dy[pad] = dy[0];
                                    dz[pad] = dz[0];
                                    ts[pad] = ts[0];
                                    pref[pad] = 0.0;
                                    scale[pad] = scale[0];
                                    for h in 0..n_herm_ij {
                                        d_batch[h][pad] = 0.0;
                                    }
                                }
                                #[cfg(target_arch = "x86_64")]
                                if use_avx512 {
                                    unsafe {
                                        eval_rij_pass1_batch16_avx512(
                                            l_tot,
                                            ash.n_herm_p,
                                            n_herm_ij,
                                            count,
                                            &dx,
                                            &dy,
                                            &dz,
                                            &ts,
                                            &pref,
                                            &scale,
                                            &d_batch[..n_herm_ij],
                                            tuv_map,
                                            boys_tbl,
                                            r_soa,
                                            &mut v_herm[..ash.n_herm_p],
                                        );
                                    }
                                } else {
                                    eval_rij_pass1_batch16_core(
                                        l_tot,
                                        ash.n_herm_p,
                                        n_herm_ij,
                                        count,
                                        &dx,
                                        &dy,
                                        &dz,
                                        &ts,
                                        &pref,
                                        &scale,
                                        &d_batch[..n_herm_ij],
                                        tuv_map,
                                        r_soa,
                                        &mut v_herm[..ash.n_herm_p],
                                    );
                                }
                                #[cfg(not(target_arch = "x86_64"))]
                                eval_rij_pass1_batch16_core(
                                    l_tot,
                                    ash.n_herm_p,
                                    n_herm_ij,
                                    count,
                                    &dx,
                                    &dy,
                                    &dz,
                                    &ts,
                                    &pref,
                                    &scale,
                                    &d_batch[..n_herm_ij],
                                    tuv_map,
                                    r_soa,
                                    &mut v_herm[..ash.n_herm_p],
                                );
                            }
                        }

                        let hp_mat = &self.aux_h[ap.h_offset..ap.h_offset + ash.np * ash.n_herm_p];
                        for pf in 0..ash.np {
                            let row = &hp_mat[pf * ash.n_herm_p..(pf + 1) * ash.n_herm_p];
                            let mut s = 0.0f64;
                            for hp in 0..ash.n_herm_p {
                                s += row[hp] * v_herm[hp];
                            }
                            v_local[pf] += s;
                        }
                    }
                    v_local
                },
            )
            .flatten()
            .collect();

        // 2. Solve metric V x = v
        let x_vec = engine.solve_metric_cart(&v_vec);
        let aux_xp_max: Vec<f64> = self
            .aux_shells
            .iter()
            .map(|ash| {
                x_vec[ash.ao_offset..ash.ao_offset + ash.np]
                    .iter()
                    .map(|v| v.abs())
                    .fold(0.0f64, f64::max)
            })
            .collect();

        // Pre-contract x_vec into Hermite weights per active aux primitive, bucketed by l_p.
        let aux_buckets: Vec<(Vec<(f64, f64, [f64; 3], usize)>, Vec<f64>)> = self
            .aux_prims_by_lp
            .iter()
            .enumerate()
            .map(|(lp, ap_indices)| {
                let n_herm_p = n_hermite_terms(lp);
                let mut active = Vec::new();
                let mut x_herm_flat = Vec::new();
                for &ap_idx in ap_indices {
                    let ap = &self.aux_prims[ap_idx];
                    let x_max = aux_xp_max[ap.shell_idx];
                    if ap.bound * self.max_q_ij < 1e-12 || ap.bound * self.max_q_ij * x_max < 1e-14 {
                        continue;
                    }
                    let ash = &self.aux_shells[ap.shell_idx];
                    let off_h = x_herm_flat.len();
                    x_herm_flat.resize(off_h + n_herm_p, 0.0);
                    let hp_mat = &self.aux_h[ap.h_offset..ap.h_offset + ash.np * n_herm_p];
                    let dst = &mut x_herm_flat[off_h..off_h + n_herm_p];
                    let mut max_xh = 0.0f64;
                    for pf in 0..ash.np {
                        let xp = x_vec[ash.ao_offset + pf];
                        if xp.abs() < 1e-15 {
                            continue;
                        }
                        let row = &hp_mat[pf * n_herm_p..(pf + 1) * n_herm_p];
                        for hp in 0..n_herm_p {
                            dst[hp] += xp * row[hp];
                        }
                    }
                    for &v in dst.iter() {
                        max_xh = max_xh.max(v.abs());
                    }
                    if max_xh > 0.0 {
                        active.push((ap.bound * x_max, ap.gamma_p, ap.r_p, off_h));
                    } else {
                        x_herm_flat.truncate(off_h);
                    }
                }
                (active, x_herm_flat)
            })
            .collect();

        // 3. Pass 2: J_ij = sum_P (P|ij) x_P (parallel over primary shell pairs)
        let pair_contributions: Vec<((usize, usize), Vec<f64>)> = self
            .pairs
            .par_iter()
            .map_init(
                || vec![[0.0f64; 16]; n_hermite_terms(self.max_lp + self.max_lij)],
                |r_soa, pm| {
                    let nij = pm.ni * pm.nj;
                    let mut j_blk = vec![0.0f64; nij];
                    let n_herm_ij = pm.n_herm_ij;
                    let mut j_herm = [0.0f64; 84];
                    let mut x_batch = [[0.0f64; 16]; 84];
                    let mut dx = [0.0f64; 16];
                    let mut dy = [0.0f64; 16];
                    let mut dz = [0.0f64; 16];
                    let mut ts = [0.0f64; 16];
                    let mut pref = [0.0f64; 16];
                    let mut scale = [0.0f64; 16];

                    for pi in 0..pm.n_prims {
                        let pr = &self.pair_prims[pm.prim_start + pi];
                        let q_exp = pr.q;
                        let p_c = pr.p_center;
                        j_herm[..n_herm_ij].fill(0.0);

                        for (lp, (active_aux, x_herm_flat)) in aux_buckets.iter().enumerate() {
                            if active_aux.is_empty() {
                                continue;
                            }
                            let n_herm_p = n_hermite_terms(lp);
                            let l_tot = lp + pm.l_ij;
                            let tuv_map = &self.tuv_add_maps[lp * 7 + pm.l_ij];

                            let mut count = 0usize;
                            for &(bx_bound, p_exp, rp, off_h) in active_aux {
                                if bx_bound * pm.q_ij < 1e-14 {
                                    continue;
                                }
                                let zeta = p_exp + q_exp;
                                let rho = p_exp * q_exp / zeta;
                                let ddx = p_c[0] - rp[0];
                                let ddy = p_c[1] - rp[1];
                                let ddz = p_c[2] - rp[2];
                                dx[count] = ddx;
                                dy[count] = ddy;
                                dz[count] = ddz;
                                ts[count] = rho * (ddx * ddx + ddy * ddy + ddz * ddz);
                                pref[count] = pr.two_pi25_kab_over_q / (p_exp * zeta.sqrt());
                                scale[count] = -2.0 * rho;
                                let x_slice = &x_herm_flat[off_h..off_h + n_herm_p];
                                for hp in 0..n_herm_p {
                                    x_batch[hp][count] = x_slice[hp];
                                }
                                count += 1;
                                if count == 16 {
                                    #[cfg(target_arch = "x86_64")]
                                    if use_avx512 {
                                        unsafe {
                                            eval_rij_pass2_batch16_avx512(
                                                l_tot,
                                                n_herm_p,
                                                n_herm_ij,
                                                16,
                                                &dx,
                                                &dy,
                                                &dz,
                                                &ts,
                                                &pref,
                                                &scale,
                                                &x_batch[..n_herm_p],
                                                tuv_map,
                                                boys_tbl,
                                                r_soa,
                                                &mut j_herm[..n_herm_ij],
                                            );
                                        }
                                    } else {
                                        eval_rij_pass2_batch16_core(
                                            l_tot,
                                            n_herm_p,
                                            n_herm_ij,
                                            16,
                                            &dx,
                                            &dy,
                                            &dz,
                                            &ts,
                                            &pref,
                                            &scale,
                                            &x_batch[..n_herm_p],
                                            tuv_map,
                                            r_soa,
                                            &mut j_herm[..n_herm_ij],
                                        );
                                    }
                                    #[cfg(not(target_arch = "x86_64"))]
                                    eval_rij_pass2_batch16_core(
                                        l_tot,
                                        n_herm_p,
                                        n_herm_ij,
                                        16,
                                        &dx,
                                        &dy,
                                        &dz,
                                        &ts,
                                        &pref,
                                        &scale,
                                        &x_batch[..n_herm_p],
                                        tuv_map,
                                        r_soa,
                                        &mut j_herm[..n_herm_ij],
                                    );
                                    count = 0;
                                }
                            }
                            if count > 0 {
                                for pad in count..16 {
                                    dx[pad] = dx[0];
                                    dy[pad] = dy[0];
                                    dz[pad] = dz[0];
                                    ts[pad] = ts[0];
                                    pref[pad] = 0.0;
                                    scale[pad] = scale[0];
                                    for hp in 0..n_herm_p {
                                        x_batch[hp][pad] = 0.0;
                                    }
                                }
                                #[cfg(target_arch = "x86_64")]
                                if use_avx512 {
                                    unsafe {
                                        eval_rij_pass2_batch16_avx512(
                                            l_tot,
                                            n_herm_p,
                                            n_herm_ij,
                                            count,
                                            &dx,
                                            &dy,
                                            &dz,
                                            &ts,
                                            &pref,
                                            &scale,
                                            &x_batch[..n_herm_p],
                                            tuv_map,
                                            boys_tbl,
                                            r_soa,
                                            &mut j_herm[..n_herm_ij],
                                        );
                                    }
                                } else {
                                    eval_rij_pass2_batch16_core(
                                        l_tot,
                                        n_herm_p,
                                        n_herm_ij,
                                        count,
                                        &dx,
                                        &dy,
                                        &dz,
                                        &ts,
                                        &pref,
                                        &scale,
                                        &x_batch[..n_herm_p],
                                        tuv_map,
                                        r_soa,
                                        &mut j_herm[..n_herm_ij],
                                    );
                                }
                                #[cfg(not(target_arch = "x86_64"))]
                                eval_rij_pass2_batch16_core(
                                    l_tot,
                                    n_herm_p,
                                    n_herm_ij,
                                    count,
                                    &dx,
                                    &dy,
                                    &dz,
                                    &ts,
                                    &pref,
                                    &scale,
                                    &x_batch[..n_herm_p],
                                    tuv_map,
                                    r_soa,
                                    &mut j_herm[..n_herm_ij],
                                );
                            }
                        }

                        let h_mat = &self.pair_h[pr.h_offset..pr.h_offset + nij * n_herm_ij];
                        for ab in 0..nij {
                            let h_row = &h_mat[ab * n_herm_ij..(ab + 1) * n_herm_ij];
                            let mut s = 0.0f64;
                            for h in 0..n_herm_ij {
                                s += h_row[h] * j_herm[h];
                            }
                            j_blk[ab] += s;
                        }
                    }
                    ((pm.i_idx, pm.j_idx), j_blk)
                },
            )
            .collect();

        let mut j_mat = Matrix2D::zeros(n_ao, n_ao);
        for ((i_idx, j_idx), blk) in pair_contributions {
            let i_off = primary.shells[i_idx].ao_offset;
            let j_off = primary.shells[j_idx].ao_offset;
            let ni = primary.shells[i_idx].n_functions();
            let nj = primary.shells[j_idx].n_functions();
            for mu in 0..ni {
                for nu in 0..nj {
                    let val = blk[mu * nj + nu];
                    j_mat.set(i_off + mu, j_off + nu, val);
                    j_mat.set(j_off + nu, i_off + mu, val);
                }
            }
        }
        j_mat
    }
}

fn compute_v_vec_on_the_fly(
    aux_basis: &AuxiliaryBasisSet,
    aux_diag_bounds: &[f64],
    primary: &BasisSet,
    pair_metas: &[PrecomputedPrimaryPairMeta3C],
) -> Vec<f64> {
    aux_basis
        .shells
        .par_iter()
        .enumerate()
        .map_init(
            || (Vec::<f64>::new(), Vec::<f64>::new()),
            |(blk_buf, vrr_cache), (p_idx, p_shell)| {
                let p_b = aux_diag_bounds[p_idx];
                let np = p_shell.n_functions();
                let mut v_local = vec![0.0; np];
                for meta in pair_metas {
                    if p_b * meta.q_ij < 1e-12 || p_b * meta.q_ij * meta.d_max < 1e-14 {
                        continue;
                    }
                    let i_shell = &primary.shells[meta.i_idx];
                    let j_shell = &primary.shells[meta.j_idx];
                    shell_3center_block_precomputed(
                        p_shell,
                        i_shell,
                        j_shell,
                        &meta.prim_pairs,
                        blk_buf,
                        vrr_cache,
                    );
                    let nij = meta.ni * meta.nj;
                    for p_fn in 0..np {
                        let b_slice = &blk_buf[p_fn * nij..(p_fn + 1) * nij];
                        let mut sum = 0.0;
                        for (iv, &dv) in b_slice.iter().zip(meta.d_block_deg.iter()) {
                            sum += iv * dv;
                        }
                        v_local[p_fn] += sum;
                    }
                }
                v_local
            },
        )
        .flatten()
        .collect()
}

#[inline(always)]
fn tet_idx(t: usize, u: usize, v: usize) -> usize {
    let l = t + u + v;
    let s = u + v;
    l * (l + 1) * (l + 2) / 6 + s * (s + 1) / 2 + v
}

#[inline(always)]
fn tet_count(max_l: usize) -> usize {
    let n = max_l + 1;
    n * (n + 1) * (n + 2) / 6
}

#[inline]
fn accumulate_ket_hrr_expansion(
    a: [u8; 3],
    b: [u8; 3],
    cd: [f64; 3],
    weight: f64,
    out: &mut [f64],
) {
    let bx = b[0] as usize;
    let by = b[1] as usize;
    let bz = b[2] as usize;
    let ax = a[0] as usize;
    let ay = a[1] as usize;
    let az = a[2] as usize;
    let mut cx_buf = [0.0f64; 8];
    let mut cy_buf = [0.0f64; 8];
    let mut cz_buf = [0.0f64; 8];
    let fill_1d = |n: usize, ab: f64, buf: &mut [f64; 8]| {
        let mut pwr = [1.0f64; 8];
        for p in 1..=n {
            pwr[p] = pwr[p - 1] * ab;
        }
        let mut binom = 1.0f64;
        for k in 0..=n {
            if k > 0 {
                binom = binom * ((n - k + 1) as f64) / (k as f64);
            }
            buf[k] = binom * pwr[n - k];
        }
    };
    fill_1d(bx, cd[0], &mut cx_buf);
    fill_1d(by, cd[1], &mut cy_buf);
    fill_1d(bz, cd[2], &mut cz_buf);
    for kx in 0..=bx {
        let wx = weight * cx_buf[kx];
        for ky in 0..=by {
            let wxy = wx * cy_buf[ky];
            for kz in 0..=bz {
                out[tet_idx(ax + kx, ay + ky, az + kz)] += wxy * cz_buf[kz];
            }
        }
    }
}

struct ContractedKetPair3C {
    n_e0: usize,
    n_e1: usize,
    w0_e: Vec<f64>,
    wa_e: [Vec<f64>; 3],
    wb_e: [Vec<f64>; 3],
}

#[allow(clippy::too_many_arguments)]
fn precontract_ket_pair_3c(
    i_comps: &[[u8; 3]],
    j_comps: &[[u8; 3]],
    nj: usize,
    d_block_deg: &[f64],
    gp_meta: &PrecomputedGradPrimPair3C,
    pp_norm: &PrecomputedPrimPair3C,
    li: usize,
    lj: usize,
    need_deriv: bool,
) -> ContractedKetPair3C {
    let n_e0 = tet_count(li + lj);
    let n_e1 = tet_count(li + lj + 1);
    let mut w0_e = vec![0.0f64; n_e0];
    let mut wa_e = [Vec::new(), Vec::new(), Vec::new()];
    let mut wb_e = [Vec::new(), Vec::new(), Vec::new()];
    if need_deriv {
        for axis in 0..3 {
            wa_e[axis].resize(n_e1, 0.0);
            wb_e[axis].resize(n_e1, 0.0);
        }
    }
    let cd = pp_norm.cd;
    let two_alpha = 2.0 * gp_meta.alpha;
    let two_beta = 2.0 * gp_meta.beta;

    for (mu, &i_lmn) in i_comps.iter().enumerate() {
        let ci = pp_norm.ci_norm[mu];
        if ci == 0.0 {
            continue;
        }
        let d_row = &d_block_deg[mu * nj..(mu + 1) * nj];
        for (nu, &j_lmn) in j_comps.iter().enumerate() {
            let w = ci * d_row[nu] * pp_norm.cj_norm[nu];
            if w.abs() < 1e-18 {
                continue;
            }
            accumulate_ket_hrr_expansion(i_lmn, j_lmn, cd, w, &mut w0_e);
            if need_deriv {
                for axis in 0..3 {
                    let mut i_plus = i_lmn;
                    i_plus[axis] += 1;
                    accumulate_ket_hrr_expansion(i_plus, j_lmn, cd, two_alpha * w, &mut wa_e[axis]);
                    if i_lmn[axis] > 0 {
                        let mut i_minus = i_lmn;
                        i_minus[axis] -= 1;
                        accumulate_ket_hrr_expansion(
                            i_minus,
                            j_lmn,
                            cd,
                            -(i_lmn[axis] as f64) * w,
                            &mut wa_e[axis],
                        );
                    }

                    let mut j_plus = j_lmn;
                    j_plus[axis] += 1;
                    accumulate_ket_hrr_expansion(i_lmn, j_plus, cd, two_beta * w, &mut wb_e[axis]);
                    if j_lmn[axis] > 0 {
                        let mut j_minus = j_lmn;
                        j_minus[axis] -= 1;
                        accumulate_ket_hrr_expansion(
                            i_lmn,
                            j_minus,
                            cd,
                            -(j_lmn[axis] as f64) * w,
                            &mut wb_e[axis],
                        );
                    }
                }
            }
        }
    }
    ContractedKetPair3C {
        n_e0,
        n_e1,
        w0_e,
        wa_e,
        wb_e,
    }
}

#[derive(Default)]
struct Grad3cOsWs {
    v0: Vec<f64>,
    vp: Vec<f64>,
    xcp_e: Vec<f64>,
    p_w0: Vec<f64>,
}

/// Evaluates all bottom-up 3-center VRR integrals needed for one `(p_shell, pp)` primitive pair
/// and accumulates nuclear gradients directly using pre-contracted ket-HRR density tables.
#[allow(clippy::too_many_arguments)]
fn contract_grad_3c_prim_os(
    gamma_p: f64,
    r_p: [f64; 3],
    p_comps: &[[u8; 3]],
    lp: usize,
    xcp_arr: &[f64; 15],
    pp: &PrecomputedPrimPair3C,
    ket: &ContractedKetPair3C,
    max_ab_need: usize,
    atom_p: usize,
    atom_i: usize,
    atom_j: usize,
    ws: &mut Grad3cOsWs,
    local_grad: &mut [[f64; 3]],
) {
    let max_p = lp + 1;
    let max_m = max_p + max_ab_need;
    let n_c = tet_count(max_ab_need);
    let n_p = tet_count(max_p);

    let p = gamma_p;
    let q = pp.q;
    let zeta = p + q;
    let inv_zeta = 1.0 / zeta;
    let rho = p * q * inv_zeta;
    let w = [
        (p * r_p[0] + q * pp.p_center[0]) * inv_zeta,
        (p * r_p[1] + q * pp.p_center[1]) * inv_zeta,
        (p * r_p[2] + q * pp.p_center[2]) * inv_zeta,
    ];
    let wp = [w[0] - r_p[0], w[1] - r_p[1], w[2] - r_p[2]];
    let wq = [w[0] - pp.p_center[0], w[1] - pp.p_center[1], w[2] - pp.p_center[2]];
    let dx = r_p[0] - pp.p_center[0];
    let dy = r_p[1] - pp.p_center[1];
    let dz = r_p[2] - pp.p_center[2];
    let pq2 = dx * dx + dy * dy + dz * dz;
    let mut boys = [0.0f64; 24];
    debug_assert!(max_m < boys.len());
    boys_batch(max_m, rho * pq2, &mut boys[..=max_m]);
    let prefactor = pp.two_pi25_kab_over_q / (p * zeta.sqrt());

    let dm0 = max_m + 1;
    let dmp = max_p;
    let v0_len = n_c * dm0;
    let vp_len = n_p * n_c * dmp;
    if ws.v0.len() < v0_len {
        ws.v0.resize(v0_len, 0.0);
    }
    if ws.vp.len() < vp_len {
        ws.vp.resize(vp_len, 0.0);
    }

    for m in 0..=max_m {
        ws.v0[m] = prefactor * boys[m];
    }
    let inv_2q = 0.5 / q;
    let rho_over_q = rho / q;
    for lc in 1..=max_ab_need {
        let m_top = max_m - lc;
        for cx in (0..=lc).rev() {
            let rem = lc - cx;
            for cy in (0..=rem).rev() {
                let cz = rem - cy;
                let c = [cx, cy, cz];
                let idx_c = tet_idx(cx, cy, cz);
                let axis = if cx > 0 { 0 } else if cy > 0 { 1 } else { 2 };
                let mut c1 = c;
                c1[axis] -= 1;
                let off_c = idx_c * dm0;
                let off_c1 = tet_idx(c1[0], c1[1], c1[2]) * dm0;
                let qc_a = pp.qc[axis];
                let wq_a = wq[axis];
                if c1[axis] > 0 {
                    let mut c2 = c1;
                    c2[axis] -= 1;
                    let off_c2 = tet_idx(c2[0], c2[1], c2[2]) * dm0;
                    let fac = (c1[axis] as f64) * inv_2q;
                    for m in 0..=m_top {
                        ws.v0[off_c + m] = qc_a * ws.v0[off_c1 + m]
                            + wq_a * ws.v0[off_c1 + m + 1]
                            + fac * (ws.v0[off_c2 + m] - rho_over_q * ws.v0[off_c2 + m + 1]);
                    }
                } else {
                    for m in 0..=m_top {
                        ws.v0[off_c + m] = qc_a * ws.v0[off_c1 + m] + wq_a * ws.v0[off_c1 + m + 1];
                    }
                }
            }
        }
    }

    let inv_2p = 0.5 / p;
    let rho_over_p = rho / p;
    let inv_2z = 0.5 * inv_zeta;
    for lp_cur in 1..=max_p {
        let m_top = max_p - lp_cur;
        for px in (0..=lp_cur).rev() {
            let rem = lp_cur - px;
            for py in (0..=rem).rev() {
                let pz = rem - py;
                let p_tuv = [px, py, pz];
                let idx_p = tet_idx(px, py, pz);
                let axis = if px > 0 { 0 } else if py > 0 { 1 } else { 2 };
                let mut p1 = p_tuv;
                p1[axis] -= 1;
                let idx_p1 = tet_idx(p1[0], p1[1], p1[2]);
                let wp_a = wp[axis];

                let has_p2 = p1[axis] > 0;
                let (idx_p2, p2_fac) = if has_p2 {
                    let mut p2 = p1;
                    p2[axis] -= 1;
                    (tet_idx(p2[0], p2[1], p2[2]), (p1[axis] as f64) * inv_2p)
                } else {
                    (0, 0.0)
                };

                for lc in 0..=max_ab_need {
                    for cx in (0..=lc).rev() {
                        let rem_c = lc - cx;
                        for cy in (0..=rem_c).rev() {
                            let cz = rem_c - cy;
                            let idx_c = tet_idx(cx, cy, cz);
                            let dst_off = (idx_p * n_c + idx_c) * dmp;
                            let (vp_prev, vp_tail) = ws.vp.split_at_mut(dst_off);
                            let dst = &mut vp_tail[..=m_top];

                            let (src1_slice, src1_base) = if lp_cur == 1 {
                                (&ws.v0[..], idx_c * dm0)
                            } else {
                                (&*vp_prev, (idx_p1 * n_c + idx_c) * dmp)
                            };

                            for m in 0..=m_top {
                                dst[m] = wp_a * src1_slice[src1_base + m + 1];
                            }

                            if has_p2 {
                                let (src2_slice, src2_base) = if lp_cur == 2 {
                                    (&ws.v0[..], idx_c * dm0)
                                } else {
                                    (&*vp_prev, (idx_p2 * n_c + idx_c) * dmp)
                                };
                                for m in 0..=m_top {
                                    dst[m] += p2_fac
                                        * (src2_slice[src2_base + m]
                                            - rho_over_p * src2_slice[src2_base + m + 1]);
                                }
                            }

                            let c_ax = [cx, cy, cz][axis];
                            if c_ax > 0 {
                                let mut c1 = [cx, cy, cz];
                                c1[axis] -= 1;
                                let idx_c1 = tet_idx(c1[0], c1[1], c1[2]);
                                let c_fac = (c_ax as f64) * inv_2z;
                                let (c1_slice, c1_base) = if lp_cur == 1 {
                                    (&ws.v0[..], idx_c1 * dm0)
                                } else {
                                    (&*vp_prev, (idx_p1 * n_c + idx_c1) * dmp)
                                };
                                for m in 0..=m_top {
                                    dst[m] += c_fac * c1_slice[c1_base + m + 1];
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let need_dp = atom_i == atom_j || (atom_p != atom_i && atom_p != atom_j);
    if need_dp {
        let n_e0 = ket.n_e0;
        let w0_e = &ket.w0_e;
        let q_start = tet_count(lp);
        let q_end = tet_count(lp + 1);
        if ws.p_w0.len() < q_end {
            ws.p_w0.resize(q_end, 0.0);
        }
        for idx_q in q_start..q_end {
            let mut sum = 0.0;
            let q_base = idx_q * n_c;
            for c in 0..n_e0 {
                sum += w0_e[c] * ws.vp[(q_base + c) * dmp];
            }
            ws.p_w0[idx_q] = sum;
        }
        if lp >= 1 {
            let m_start = if lp == 1 { 0 } else { tet_count(lp - 2) };
            let m_end = tet_count(lp - 1);
            for idx_q in m_start..m_end {
                let mut sum = 0.0;
                if lp == 1 {
                    for c in 0..n_e0 {
                        sum += w0_e[c] * ws.v0[c * dm0];
                    }
                } else {
                    let q_base = idx_q * n_c;
                    for c in 0..n_e0 {
                        sum += w0_e[c] * ws.vp[(q_base + c) * dmp];
                    }
                }
                ws.p_w0[idx_q] = sum;
            }
        }

        let mut dp = [0.0f64; 3];
        let two_gp = 2.0 * p;
        for (p_fn, &p_lmn) in p_comps.iter().enumerate() {
            let xcp = xcp_arr[p_fn];
            if xcp.abs() < 1e-18 {
                continue;
            }
            for axis in 0..3 {
                let mut p_plus = [p_lmn[0] as usize, p_lmn[1] as usize, p_lmn[2] as usize];
                p_plus[axis] += 1;
                let mut gval = two_gp * ws.p_w0[tet_idx(p_plus[0], p_plus[1], p_plus[2])];
                if p_lmn[axis] > 0 {
                    let mut p_minus = [p_lmn[0] as usize, p_lmn[1] as usize, p_lmn[2] as usize];
                    p_minus[axis] -= 1;
                    gval -= (p_lmn[axis] as f64) * ws.p_w0[tet_idx(p_minus[0], p_minus[1], p_minus[2])];
                }
                dp[axis] += xcp * gval;
            }
        }

        if atom_i == atom_j {
            for axis in 0..3 {
                local_grad[atom_p][axis] += dp[axis];
                local_grad[atom_i][axis] -= dp[axis];
            }
            return;
        }

        if ws.xcp_e.len() < ket.n_e1 {
            ws.xcp_e.resize(ket.n_e1, 0.0);
        }
        ws.xcp_e[..ket.n_e1].fill(0.0);
        for (p_fn, &p_lmn) in p_comps.iter().enumerate() {
            let xcp = xcp_arr[p_fn];
            if xcp.abs() < 1e-18 {
                continue;
            }
            if lp == 0 {
                for c in 0..ket.n_e1 {
                    ws.xcp_e[c] += xcp * ws.v0[c * dm0];
                }
            } else {
                let idx_p = tet_idx(p_lmn[0] as usize, p_lmn[1] as usize, p_lmn[2] as usize);
                let p_base = idx_p * n_c;
                for c in 0..ket.n_e1 {
                    ws.xcp_e[c] += xcp * ws.vp[(p_base + c) * dmp];
                }
            }
        }

        for axis in 0..3 {
            let mut di = 0.0;
            let wa = &ket.wa_e[axis];
            for c in 0..ket.n_e1 {
                di += ws.xcp_e[c] * wa[c];
            }
            let dj = -(dp[axis] + di);
            local_grad[atom_p][axis] += dp[axis];
            local_grad[atom_i][axis] += di;
            local_grad[atom_j][axis] += dj;
        }
        return;
    }

    if ws.xcp_e.len() < ket.n_e1 {
        ws.xcp_e.resize(ket.n_e1, 0.0);
    }
    ws.xcp_e[..ket.n_e1].fill(0.0);
    for (p_fn, &p_lmn) in p_comps.iter().enumerate() {
        let xcp = xcp_arr[p_fn];
        if xcp.abs() < 1e-18 {
            continue;
        }
        if lp == 0 {
            for c in 0..ket.n_e1 {
                ws.xcp_e[c] += xcp * ws.v0[c * dm0];
            }
        } else {
            let idx_p = tet_idx(p_lmn[0] as usize, p_lmn[1] as usize, p_lmn[2] as usize);
            let p_base = idx_p * n_c;
            for c in 0..ket.n_e1 {
                ws.xcp_e[c] += xcp * ws.vp[(p_base + c) * dmp];
            }
        }
    }

    if atom_p == atom_i {
        for axis in 0..3 {
            let mut dj = 0.0;
            let wb = &ket.wb_e[axis];
            for c in 0..ket.n_e1 {
                dj += ws.xcp_e[c] * wb[c];
            }
            local_grad[atom_j][axis] += dj;
            local_grad[atom_p][axis] -= dj;
        }
    } else {
        for axis in 0..3 {
            let mut di = 0.0;
            let wa = &ket.wa_e[axis];
            for c in 0..ket.n_e1 {
                di += ws.xcp_e[c] * wa[c];
            }
            local_grad[atom_i][axis] += di;
            local_grad[atom_p][axis] -= di;
        }
    }
}

impl RiJEngine {
    /// Builds the RI-J engine for a given molecule and primary basis (CPU builder).
    pub fn new(mol: &Molecule, primary: &BasisSet) -> Result<Self, CalcError> {
        Self::new_with_gpu(mol, primary, false)
    }

    /// Builds the RI-J engine, optionally accelerating 3-center integral evaluation
    /// and contractions directly on the CUDA GPU.
    pub fn new_with_gpu(
        mol: &Molecule,
        primary: &BasisSet,
        use_gpu: bool,
    ) -> Result<Self, CalcError> {
        Self::with_basis(mol, primary, use_gpu, calchem_model::JFitBasis::Auto)
    }

    pub fn with_basis(mol: &Molecule, primary: &BasisSet, use_gpu: bool, choice: calchem_model::JFitBasis) -> Result<Self,CalcError> {
        let cache_limit = std::env::var("CALCHEM_MAX_DF_BYTES")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(4usize << 30);
        Self::build(mol, primary, cache_limit, use_gpu, choice, true)
    }

    /// Lightweight RI-J engine constructor for standalone gradient calls: skips building
    /// or caching the full 3-center `B` tensor in host/GPU memory while keeping full metric
    /// factorization and GPU 3c gradient support.
    pub fn with_basis_for_gradient(mol: &Molecule, primary: &BasisSet, use_gpu: bool, choice: calchem_model::JFitBasis) -> Result<Self, CalcError> {
        Self::build(mol, primary, 0, use_gpu, choice, false)
    }

    #[allow(dead_code)]
    fn with_cache_limit(mol: &Molecule, primary: &BasisSet, cache_limit: usize) -> Result<Self, CalcError> {
        Self::with_cache_limit_gpu(mol, primary, cache_limit, false)
    }

    fn with_cache_limit_gpu(
        mol: &Molecule,
        primary: &BasisSet,
        cache_limit: usize,
        use_gpu: bool,
    ) -> Result<Self, CalcError> {
        Self::build(mol, primary, cache_limit, use_gpu, calchem_model::JFitBasis::Auto, true)
    }

    fn build(mol: &Molecule, primary: &BasisSet, cache_limit: usize, use_gpu: bool, choice: calchem_model::JFitBasis, build_3c_cache: bool) -> Result<Self, CalcError> {
        let aux_basis = match choice {
            calchem_model::JFitBasis::Auto => AuxiliaryBasisSet::build_auto_jfit(mol, primary),
            calchem_model::JFitBasis::Def2UpToF => {
                let aux = AuxiliaryBasisSet::build_def2_jfit(mol, primary);
                if aux.name.ends_with("-hybrid") {
                    return Err(CalcError::UnsupportedBasis("Requested def2-jfit-f has missing elements".into()));
                }
                aux
            }
            calchem_model::JFitBasis::Def2MtzvppJ => {
                AuxiliaryBasisSet::build_def2_mtzvpp_jfit(mol, primary)
            }
        };
        let budget = std::env::var("CALCHEM_MAX_MEMORY_BYTES")
            .ok()
            .and_then(|v| v.parse::<u128>().ok())
            .unwrap_or(8 * 1024 * 1024 * 1024);
        // Dense metric Cholesky working estimate in N_aux^2 f64s (v_solve + norm_row + L).
        let metric_bytes = 3 * (aux_basis.n_aux as u128).pow(2) * 8;
        if metric_bytes > budget {
            return Err(CalcError::ResourceLimit(format!(
                "RI-J metric workspace estimate {metric_bytes} bytes exceeds budget {budget}"
            )));
        }
        let profile = std::env::var_os("CALCHEM_PROFILE").is_some();
        let t_m0 = std::time::Instant::now();
        let v = compute_2center_coulomb_metric(&aux_basis);
        let d_m2c = t_m0.elapsed();
        let aux_diag_bounds: Vec<f64> = aux_basis
            .shells
            .iter()
            .map(|p_sh| {
                let mut max_d = 0.0f64;
                for p_fn in 0..p_sh.n_functions() {
                    let p = p_sh.ao_offset + p_fn;
                    let v_diag = v.get(p, p).max(0.0);
                    if v_diag > max_d {
                        max_d = v_diag;
                    }
                }
                max_d.sqrt()
            })
            .collect();
        let spherical_aux = matches!(
            choice,
            calchem_model::JFitBasis::Auto | calchem_model::JFitBasis::Def2MtzvppJ
        ) && aux_basis
            .shells
            .iter()
            .any(|s| s.shell_type.angular_momentum() >= 2);
        let t_f0 = std::time::Instant::now();
        let v_for_solve = if spherical_aux {
            let vs = project_aux_metric_to_spherical(&aux_basis, &v);
            drop(v);
            vs
        } else {
            v
        };
        let metric_factor = SpdFactor::for_solve(&v_for_solve, 1e-12)?;
        drop(v_for_solve);
        let d_mfac = t_f0.elapsed();
        let metric_truncated_modes = metric_factor.n_truncated;

        let n_ao = primary.n_ao;
        let n_aux = aux_basis.n_aux;
        let n_ao_sq = n_ao * n_ao;
        let req_bytes = n_aux
            .checked_mul(n_ao_sq)
            .and_then(|v| v.checked_mul(8))
            .ok_or_else(|| CalcError::UnsupportedBasis("RI-J tensor dimensions overflow".into()))?;

        let max_df_bytes = cache_limit.min(budget.saturating_sub(metric_bytes).min(usize::MAX as u128) as usize);

        if !build_3c_cache {
            return Ok(Self {
                use_gpu,
                aux_basis,
                spherical_aux,
                metric_factor,
                metric_truncated_modes,
                cached_b: None,
                packed_b: None,
                gpu_streamer: None,
                packed_pairs: Vec::new(),
                direct_cache: OnceLock::new(),
                n_ao,
                aux_diag_bounds,
                gpu_kernel_invocations: AtomicUsize::new(0),
                gpu_fallback_invocations: AtomicUsize::new(0),
            });
        }

        let has_unsupported_gpu_l = aux_basis
            .shells
            .iter()
            .any(|s| s.shell_type.angular_momentum() > 4)
            || primary
                .shells
                .iter()
                .any(|s| s.shell_type.angular_momentum() > 3);
        let cuda_avail = calchem_cuda::is_cuda_available();

        let primary_bounds = shell_pair_bounds(primary);
        let n_primary_shells = primary.shells.len();
        let mut packed_pairs = Vec::new();
        let mut shell_offsets = vec![usize::MAX; n_primary_shells*n_primary_shells];
        let packed = (use_gpu && cuda_avail && !has_unsupported_gpu_l)
            || req_bytes > max_df_bytes.min(256 << 20);
        let max_bound = aux_diag_bounds.iter().copied().fold(0.0_f64, f64::max);
        let mut sig_ij_list: Vec<(usize, usize, f64, usize, Vec<PrecomputedPrimPair3C>)> = Vec::new();
        for (i,a) in primary.shells.iter().enumerate() {
            for (j,b) in primary.shells[..=i].iter().enumerate() {
                let ij = i*n_primary_shells+j;
                let q_ij = primary_bounds[ij];
                if max_bound * q_ij < 1e-12 { continue; }
                let pps = precompute_prim_pairs_3c(a, b);
                if pps.is_empty() { continue; }
                let offset = if packed {
                    let off = packed_pairs.len();
                    shell_offsets[ij] = off;
                    for mu in 0..a.n_functions() {
                        let last = if i==j { mu+1 } else { b.n_functions() };
                        for nu in 0..last {
                            let (u,v)=(a.ao_offset+mu,b.ao_offset+nu);
                            packed_pairs.push((u*n_ao+v,v*n_ao+u));
                        }
                    }
                    off
                } else {
                    0
                };
                sig_ij_list.push((i, j, q_ij, offset, pps));
            }
        }
        let width = if packed { packed_pairs.len() } else { n_ao_sq };
        let bytes = n_aux as u128 * width as u128 * 8;
        if profile {
            eprintln!(
                "[rij] n_aux={n_aux} width={width} dense_width={n_ao_sq} bytes={bytes} limit={max_df_bytes} sig_ij={} metric_2c={:.3}s metric_fac={:.3}s",
                sig_ij_list.len(),
                d_m2c.as_secs_f64(),
                d_mfac.as_secs_f64()
            );
        }
        let t_3c0 = std::time::Instant::now();
        let gpu_eligible = use_gpu
            && packed
            && width > 0
            && cuda_avail
            && !has_unsupported_gpu_l;

        let mut gpu_packed_b: Option<calchem_cuda::ResidentRijTensor> = None;
        let mut gpu_streamer: Option<GpuRijStreamState> = None;
        if gpu_eligible {
            let mut gpu_aux_shells = Vec::with_capacity(aux_basis.shells.len());
            let mut gpu_aux_prims = Vec::new();
            for (p_idx, p_shell) in aux_basis.shells.iter().enumerate() {
                let prim_start = gpu_aux_prims.len() as i32;
                let p_comps = p_shell.components();
                for (pp_i, &gamma_p) in p_shell.exponents.iter().enumerate() {
                    let c_base = p_shell.coeffs[pp_i];
                    let mut cp_norm = [0.0f64; 15];
                    for (pf, &lmn) in p_comps.iter().enumerate() {
                        cp_norm[pf] = c_base * primitive_norm(gamma_p, lmn);
                    }
                    gpu_aux_prims.push(calchem_cuda::AuxPrimGpu { gamma_p, cp_norm });
                }
                gpu_aux_shells.push(calchem_cuda::AuxShellGpu {
                    center: p_shell.center,
                    bound: aux_diag_bounds[p_idx],
                    lp: p_shell.shell_type.angular_momentum() as i32,
                    ao_offset: p_shell.ao_offset as i32,
                    prim_start,
                    n_prims: p_shell.exponents.len() as i32,
                });
            }

            let mut gpu_shell_pairs = Vec::with_capacity(sig_ij_list.len());
            let mut gpu_prim_pairs = Vec::new();
            for &(i_idx, j_idx, q_ij, shell_off, ref pps) in &sig_ij_list {
                let prim_start = gpu_prim_pairs.len() as i32;
                let ni = primary.shells[i_idx].n_functions();
                let nj = primary.shells[j_idx].n_functions();
                for pp in pps {
                    let mut ci_norm = [0.0f64; 10];
                    ci_norm[..ni].copy_from_slice(&pp.ci_norm[..ni]);
                    let mut cj_norm = [0.0f64; 10];
                    cj_norm[..nj].copy_from_slice(&pp.cj_norm[..nj]);
                    gpu_prim_pairs.push(calchem_cuda::PrimPair3CGpu {
                        q: pp.q,
                        p_center: pp.p_center,
                        qc: pp.qc,
                        qd: pp.qd,
                        two_pi25_kab_over_q: pp.two_pi25_kab_over_q,
                        ci_norm,
                        cj_norm,
                    });
                }
                gpu_shell_pairs.push(calchem_cuda::ShellPair3CGpu {
                    q_ij,
                    li: primary.shells[i_idx].shell_type.angular_momentum() as i32,
                    lj: primary.shells[j_idx].shell_type.angular_momentum() as i32,
                    same_shell: if i_idx == j_idx { 1 } else { 0 },
                    col_offset: shell_off as i32,
                    prim_start,
                    n_prims: pps.len() as i32,
                });
            }

            let gpu_limit = calchem_cuda::resolve_gpu_memory_limit();
            let vram_res_cap = (gpu_limit.saturating_sub(512usize << 20))
                .max(256usize << 20)
                .min(gpu_limit);
            let resident_cap = (max_df_bytes as u128).min(vram_res_cap as u128);
            if bytes <= resident_cap || (bytes / 2) <= resident_cap {
                gpu_packed_b = calchem_cuda::ResidentRijTensor::build_eri3c_gpu_resident(
                    &gpu_aux_shells,
                    &gpu_aux_prims,
                    &gpu_shell_pairs,
                    &gpu_prim_pairs,
                    n_aux,
                    width,
                );
            }
            if gpu_packed_b.is_none() {
                gpu_shell_pairs.sort_unstable_by_key(|sp| (sp.li + sp.lj, sp.li, sp.lj, sp.n_prims));
                let n_aux_sh = aux_basis.shells.len();
                let target_chunks = 1usize;
                let sh_per_chunk = n_aux_sh.div_ceil(target_chunks).max(1);
                let mut chunks = Vec::new();
                let mut sh_start = 0usize;
                let mut ao_start = 0usize;
                let mut cur_sh = 0usize;
                let mut cur_aux = 0usize;
                for sh in &aux_basis.shells {
                    let nf = sh.n_functions();
                    if cur_sh >= sh_per_chunk {
                        chunks.push((sh_start, cur_sh, ao_start, cur_aux));
                        sh_start += cur_sh;
                        ao_start += cur_aux;
                        cur_sh = 0;
                        cur_aux = 0;
                    }
                    cur_sh += 1;
                    cur_aux += nf;
                }
                if cur_sh > 0 {
                    chunks.push((sh_start, cur_sh, ao_start, cur_aux));
                }
                let max_chunk_n_aux = chunks.iter().map(|c| c.3).max().unwrap_or(0);
                if max_chunk_n_aux > 0 {
                    if let Some(streamer) = calchem_cuda::GpuRijStreamer::upload(
                        &gpu_aux_shells,
                        &gpu_aux_prims,
                        &gpu_shell_pairs,
                        &gpu_prim_pairs,
                        max_chunk_n_aux,
                        width,
                    ) {
                        if profile {
                            eprintln!(
                                "[rij] gpu_streamer chunks={} max_chunk_n_aux={} width={}",
                                chunks.len(),
                                max_chunk_n_aux,
                                width
                            );
                        }
                        gpu_streamer = Some(GpuRijStreamState { streamer, chunks });
                    }
                }
            }
        }

        let (cached_b, packed_b, initial_gpu_kernels, initial_gpu_fallbacks) =
            if let Some(tensor) = gpu_packed_b {
                if profile {
                    eprintln!("[rij] eri_3c_build_gpu={:.3}s", t_3c0.elapsed().as_secs_f64());
                }
                (None, Some(tensor), 1usize, 0usize)
            } else if gpu_streamer.is_some() {
                (None, None, 0usize, 0usize)
            } else {
                let cache = if width > 0 && bytes <= max_df_bytes as u128 {
                    let mut b_flat = vec![0.0; n_aux * width];
                    let mut remainder = b_flat.as_mut_slice();
                    let mut slices = Vec::with_capacity(aux_basis.shells.len());
                    for shell in &aux_basis.shells {
                        let (rows, rest) = remainder.split_at_mut(shell.n_functions() * width);
                        slices.push(rows);
                        remainder = rest;
                    }
                    aux_basis
                        .shells
                        .par_iter()
                        .zip(slices.into_par_iter())
                        .enumerate()
                        .for_each_init(
                            || (Vec::<f64>::new(), Vec::<f64>::new()),
                            |(blk, vrr_cache), (p_idx, (p_shell, shell_rows))| {
                                let np = p_shell.n_functions();
                                let p_b = aux_diag_bounds[p_idx];

                                for &(i_idx, j_idx, q_ij, shell_off, ref pps) in &sig_ij_list {
                                    if p_b * q_ij < 1e-12 {
                                        continue;
                                    }
                                    let i_shell = &primary.shells[i_idx];
                                    let j_shell = &primary.shells[j_idx];
                                    let i_off = i_shell.ao_offset;
                                    let j_off = j_shell.ao_offset;
                                    let ni = i_shell.n_functions();
                                    let nj = j_shell.n_functions();

                                    shell_3center_block_precomputed(
                                        p_shell, i_shell, j_shell, pps, blk, vrr_cache,
                                    );
                                    if packed {
                                        for p_fn in 0..np {
                                            let base = p_fn * width + shell_off;
                                            let p_blk = p_fn * ni * nj;
                                            if i_idx == j_idx {
                                                let mut pos = 0;
                                                for mu in 0..ni {
                                                    for nu in 0..=mu {
                                                        shell_rows[base + pos] = blk[p_blk + mu * nj + nu];
                                                        pos += 1;
                                                    }
                                                }
                                            } else {
                                                let len = ni * nj;
                                                shell_rows[base..base + len]
                                                    .copy_from_slice(&blk[p_blk..p_blk + len]);
                                            }
                                        }
                                    } else {
                                        for p_fn in 0..np {
                                            let p_row_offset = p_fn * width;
                                            let p_blk = p_fn * ni * nj;
                                            for mu in 0..ni {
                                                let r_mu = i_off + mu;
                                                for nu in 0..nj {
                                                    let c_nu = j_off + nu;
                                                    let val = blk[p_blk + mu * nj + nu];
                                                    shell_rows[p_row_offset + r_mu * n_ao + c_nu] = val;
                                                    shell_rows[p_row_offset + c_nu * n_ao + r_mu] = val;
                                                }
                                            }
                                        }
                                    }
                                }
                            },
                        );

                    Some(b_flat)
                } else {
                    None
                };
                if profile {
                    eprintln!("[rij] eri_3c_build_cpu={:.3}s", t_3c0.elapsed().as_secs_f64());
                }
                let fallback_inc = if use_gpu
                    && width > 0
                    && (has_unsupported_gpu_l
                        || gpu_eligible
                        || (packed && !cuda_avail))
                {
                    1usize
                } else {
                    0usize
                };
                if packed {
                    (
                        None,
                        cache.map(calchem_cuda::ResidentRijTensor::new),
                        0usize,
                        fallback_inc,
                    )
                } else {
                    (cache, None, 0usize, fallback_inc)
                }
            };
        Ok(Self {
            use_gpu,
            aux_basis,
            spherical_aux,
            metric_factor,
            metric_truncated_modes,
            cached_b, packed_b, gpu_streamer, packed_pairs,
            direct_cache: OnceLock::new(),
            n_ao,
            aux_diag_bounds,
            gpu_kernel_invocations: AtomicUsize::new(initial_gpu_kernels),
            gpu_fallback_invocations: AtomicUsize::new(initial_gpu_fallbacks),
        })
    }

    /// Builds the RI-J engine using a caller-supplied custom auxiliary basis set.
    pub fn with_auxiliary_basis(
        primary: &BasisSet,
        aux_basis: AuxiliaryBasisSet,
    ) -> Result<Self, CalcError> {
        let v = compute_2center_coulomb_metric(&aux_basis);
        let metric_factor = SpdFactor::for_solve(&v, 1e-12)?;
        let metric_truncated_modes = metric_factor.n_truncated;
        let n_ao = primary.n_ao;
        let aux_diag_bounds: Vec<f64> = aux_basis
            .shells
            .iter()
            .map(|p_sh| {
                let mut max_d = 0.0f64;
                for p_fn in 0..p_sh.n_functions() {
                    let p = p_sh.ao_offset + p_fn;
                    let v_diag = v.get(p, p).max(0.0);
                    if v_diag > max_d {
                        max_d = v_diag;
                    }
                }
                max_d.sqrt()
            })
            .collect();

        Ok(Self {
            use_gpu: false,
            aux_basis,
            spherical_aux: false,
            metric_factor,
            metric_truncated_modes,
            cached_b: None, packed_b: None, gpu_streamer: None, packed_pairs: Vec::new(),
            direct_cache: OnceLock::new(),
            n_ao,
            aux_diag_bounds,
            gpu_kernel_invocations: AtomicUsize::new(0),
            gpu_fallback_invocations: AtomicUsize::new(0),
        })
    }

    #[inline]
    pub fn has_cached_tensor(&self) -> bool {
        self.cached_b.is_some() || self.packed_b.is_some()
    }

    #[inline]
    pub fn aux_basis(&self) -> &AuxiliaryBasisSet {
        &self.aux_basis
    }

    /// Computes the exact analytic 3-center RI-J GIAO skeleton Coulomb derivative triple
    /// `J_tilde[q]_{mu, nu} = 0.5 * sum_P x_P * ((R_mu - R_nu) x <mu nu | r_1 r_{12}^{-1} | P>)_q`
    /// where `x_P` are the RI-J fitted density coefficients. Zero quadrature error, `O(N_aux * N_pair)`.
    pub fn compute_giao_j_tilde_ri(&self, primary: &BasisSet, p_tot: &Matrix2D) -> Option<[Matrix2D; 3]> {
        let x_cart = self.fit_density_coeffs(primary, p_tot)?;
        let n = primary.n_ao;
        let nn = n * n;
        let n_sh = primary.shells.len();
        let aux = &self.aux_basis;

        // Pre-filter significant auxiliary shells
        let active_aux: Vec<(usize, f64)> = aux
            .shells
            .iter()
            .enumerate()
            .filter_map(|(p_idx, sh)| {
                let nf = sh.n_functions();
                let mut mx = 0.0f64;
                for f in 0..nf {
                    mx = mx.max(x_cart[sh.ao_offset + f].abs());
                }
                if mx > 1e-14 {
                    Some((p_idx, mx))
                } else {
                    None
                }
            })
            .collect();

        // Collect unique significant orbital shell pairs (si < sj) on distinct centers
        let pair_bounds = crate::screening::shell_pair_bounds(primary);
        let mut pairs = Vec::new();
        for si in 0..n_sh {
            let ca = primary.shells[si].center;
            for sj in (si + 1)..n_sh {
                let cb = primary.shells[sj].center;
                if ca[0] == cb[0] && ca[1] == cb[1] && ca[2] == cb[2] {
                    continue;
                }
                if pair_bounds[si * n_sh + sj] < 1e-12 {
                    continue;
                }
                pairs.push((si, sj));
            }
        }

        let j_flat = pairs
            .par_iter()
            .fold(
                || (vec![0.0f64; 3 * nn], Vec::<f64>::new()),
                |(mut j_loc, mut vrr_cache), &(si, sj)| {
                    let sh_i = &primary.shells[si];
                    let sh_j = &primary.shells[sj];
                    let ab = [
                        sh_i.center[0] - sh_j.center[0],
                        sh_i.center[1] - sh_j.center[1],
                        sh_i.center[2] - sh_j.center[2],
                    ];
                    let prim_pairs = precompute_prim_pairs_3c(sh_i, sh_j);
                    if prim_pairs.is_empty() {
                        return (j_loc, vrr_cache);
                    }
                    let i_comps = sh_i.components();
                    let j_comps = sh_j.components();
                    let ni = i_comps.len();
                    let nj = j_comps.len();
                    let max_ab = (sh_i.shell_type.angular_momentum()
                        + sh_j.shell_type.angular_momentum()
                        + 1) as usize;
                    let mut m_buf = vec![[0.0f64; 3]; ni * nj];
                    m_buf.fill([0.0; 3]);

                    for &(p_idx, xp_max) in &active_aux {
                        let p_sh = &aux.shells[p_idx];
                        let p_comps = p_sh.components();
                        let lp = p_sh.shell_type.angular_momentum() as usize;
                        let p_off = p_sh.ao_offset;
                        if xp_max * self.aux_diag_bounds[p_idx] < 1e-16 {
                            continue;
                        }
                        for (p_prim, &gamma_p) in p_sh.exponents.iter().enumerate() {
                            let c_raw = p_sh.coeffs[p_prim];
                            let mut xcp = [0.0f64; 15];
                            let mut any_nz = false;
                            for (pf, &p_lmn) in p_comps.iter().enumerate() {
                                let w = x_cart[p_off + pf] * c_raw * primitive_norm(gamma_p, p_lmn);
                                xcp[pf] = w;
                                if w.abs() > 1e-16 {
                                    any_nz = true;
                                }
                            }
                            if !any_nz {
                                continue;
                            }
                            for pp in &prim_pairs {
                                let mut data = Eri3CenterData::init_from_pair(
                                    gamma_p,
                                    p_sh.center,
                                    pp,
                                    lp,
                                    max_ab,
                                    &mut vrr_cache,
                                );
                                for (pf, &p_lmn) in p_comps.iter().enumerate() {
                                    let wp = xcp[pf];
                                    if wp.abs() <= 1e-16 {
                                        continue;
                                    }
                                    for (ii, &i_lmn) in i_comps.iter().enumerate() {
                                        let wpi = wp * pp.ci_norm[ii];
                                        for (jj, &j_lmn) in j_comps.iter().enumerate() {
                                            let w = wpi * pp.cj_norm[jj];
                                            let e0 = data.hrr_ket(p_lmn, i_lmn, j_lmn);
                                            let dst = &mut m_buf[ii * nj + jj];
                                            for k in 0..3 {
                                                let mut ip = i_lmn;
                                                ip[k] += 1;
                                                dst[k] += w * (data.hrr_ket(p_lmn, ip, j_lmn) + sh_i.center[k] * e0);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    for ii in 0..ni {
                        let mu = sh_i.ao_offset + ii;
                        for jj in 0..nj {
                            let nu = sh_j.ao_offset + jj;
                            let m = m_buf[ii * nj + jj];
                            let c0 = 0.5 * (ab[1] * m[2] - ab[2] * m[1]);
                            let c1 = 0.5 * (ab[2] * m[0] - ab[0] * m[2]);
                            let c2 = 0.5 * (ab[0] * m[1] - ab[1] * m[0]);
                            j_loc[mu * n + nu] += c0;
                            j_loc[nu * n + mu] -= c0;
                            j_loc[nn + mu * n + nu] += c1;
                            j_loc[nn + nu * n + mu] -= c1;
                            j_loc[2 * nn + mu * n + nu] += c2;
                            j_loc[2 * nn + nu * n + mu] -= c2;
                        }
                    }
                    (j_loc, vrr_cache)
                },
            )
            .map(|(jl, _)| jl)
            .reduce(
                || vec![0.0f64; 3 * nn],
                |mut a, b| {
                    for i in 0..a.len() {
                        a[i] += b[i];
                    }
                    a
                },
            );

        let mut j_mats = [
            Matrix2D::zeros(n, n),
            Matrix2D::zeros(n, n),
            Matrix2D::zeros(n, n),
        ];
        for q in 0..3 {
            j_mats[q].data.copy_from_slice(&j_flat[q * nn..(q + 1) * nn]);
        }
        Some(j_mats)
    }

    /// Computes fitted Cartesian auxiliary density coefficients `x_cart` (length `n_aux`)
    /// solving `V * x = (P | mu nu) * density` using the cached RI-J tensor / GPU streamer.
    pub fn fit_density_coeffs(&self, primary: &BasisSet, density: &Matrix2D) -> Option<Vec<f64>> {
        if primary.n_ao != self.n_ao || density.data.len() != self.n_ao * self.n_ao {
            return None;
        }
        let n_aux = self.aux_basis.n_aux;
        if let Some(ref packed_tensor) = self.packed_b {
            let compact = self.pack_density(density);
            let width = compact.len();
            let gpu_ready = self.use_gpu && calchem_cuda::is_cuda_available();
            let mut v_vec = vec![0.0; n_aux];
            let mut ok = false;
            if gpu_ready {
                ok = packed_tensor.view().contract_v(&compact, &mut v_vec, n_aux, width);
                if ok {
                    self.gpu_kernel_invocations.fetch_add(1, Ordering::Relaxed);
                } else {
                    self.gpu_fallback_invocations.fetch_add(1, Ordering::Relaxed);
                }
            }
            if !ok && !packed_tensor.is_device_only() {
                gemm_nt_into(1, n_aux, width, &compact, packed_tensor.as_slice(), &mut v_vec);
                ok = true;
            }
            if ok {
                return Some(self.solve_metric_cart(&v_vec));
            }
        } else if let Some(ref stream_state) = self.gpu_streamer {
            let compact = self.pack_density(density);
            let mut v_vec = vec![0.0; n_aux];
            let mut ok = stream_state.streamer.pass1_begin(&compact);
            if ok {
                for &(sh_start, sh_len, ao_start, chunk_n_aux) in &stream_state.chunks {
                    if stream_state.streamer.pass1_v_resident(
                        sh_start,
                        sh_len,
                        ao_start,
                        &mut v_vec[ao_start..ao_start + chunk_n_aux],
                    ) {
                        self.gpu_kernel_invocations.fetch_add(1, Ordering::Relaxed);
                    } else {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                return Some(self.solve_metric_cart(&v_vec));
            }
        } else if let Some(b_tensor) = self.cached_b.as_deref() {
            let width = density.data.len();
            let mut v_vec = vec![0.0; n_aux];
            gemm_nt_into(1, n_aux, width, &density.data, b_tensor, &mut v_vec);
            return Some(self.solve_metric_cart(&v_vec));
        }
        None
    }

    /// Returns the 2-center Coulomb metric matrix in the active auxiliary representation
    /// (pure spherical `5D/7F` when `spherical_aux` is active, else full Cartesian).
    pub fn effective_metric(&self) -> Matrix2D {
        let v_cart = compute_2center_coulomb_metric(&self.aux_basis);
        if self.spherical_aux {
            project_aux_metric_to_spherical(&self.aux_basis, &v_cart)
        } else {
            v_cart
        }
    }

    /// Solves the RI-J Coulomb metric equation in either pure spherical (`5D/7F`)
    /// or full Cartesian auxiliary space, returning Cartesian contraction weights `x_cart`.
    pub fn solve_metric_cart(&self, v_cart: &[f64]) -> Vec<f64> {
        if self.spherical_aux {
            let v_sph = project_cart_to_sph_vec(&self.aux_basis, v_cart);
            let x_sph = self.metric_factor.solve(&v_sph);
            lift_sph_to_cart_vec(&self.aux_basis, &x_sph)
        } else {
            self.metric_factor.solve(v_cart)
        }
    }

    /// Evaluates fitted Coulomb matrices for a batch of symmetric AO densities (e.g., TD-DFT response).
    pub fn build_coulomb_batch(&self, primary: &BasisSet, densities: &[Matrix2D]) -> Vec<Matrix2D> {
        let k_vecs = densities.len();
        if k_vecs == 0 {
            return Vec::new();
        }
        let n_ao = primary.n_ao;
        let n_aux = self.aux_basis.n_aux;
        if let Some(ref packed_tensor) = self.packed_b {
            let gpu_ready = self.use_gpu && calchem_cuda::is_cuda_available();
            if gpu_ready || !packed_tensor.is_device_only() {
                let width = self.packed_pairs.len();
                let mut d_batch = vec![0.0f64; k_vecs * width];
                d_batch.par_chunks_exact_mut(width).enumerate().for_each(|(vi, row_dst)| {
                    let d = &densities[vi];
                    for (k, &(uv, vu)) in self.packed_pairs.iter().enumerate() {
                        row_dst[k] = if uv == vu {
                            d.data[uv]
                        } else {
                            d.data[uv] + d.data[vu]
                        };
                    }
                });
                let mut v_batch = vec![0.0f64; k_vecs * n_aux];
                let mut used_gpu_batch = false;
                if gpu_ready {
                    used_gpu_batch = packed_tensor.view().contract_v_batch(
                        &d_batch,
                        &mut v_batch,
                        k_vecs,
                        n_aux,
                        width,
                    );
                    if used_gpu_batch {
                        self.gpu_kernel_invocations.fetch_add(1, Ordering::Relaxed);
                    }
                }
                if !used_gpu_batch && !packed_tensor.is_device_only() {
                    let b_tensor = packed_tensor.as_slice();
                    gemm_nt_into(k_vecs, n_aux, width, &d_batch, b_tensor, &mut v_batch);
                    used_gpu_batch = !gpu_ready;
                }
                let ok_v = (gpu_ready && used_gpu_batch) || (!gpu_ready && !packed_tensor.is_device_only());
                if ok_v {
                    let mut x_batch = vec![0.0f64; k_vecs * n_aux];
                    x_batch.par_chunks_exact_mut(n_aux).enumerate().for_each(|(vi, dst)| {
                        let x = self.solve_metric_cart(&v_batch[vi * n_aux..(vi + 1) * n_aux]);
                        dst.copy_from_slice(&x);
                    });
                    let mut j_batch = vec![0.0f64; k_vecs * width];
                    let mut ok_j = false;
                    if gpu_ready {
                        ok_j = packed_tensor.view().contract_coulomb_batch(
                            &x_batch,
                            &mut j_batch,
                            k_vecs,
                            n_aux,
                            width,
                        );
                        if ok_j {
                            self.gpu_kernel_invocations.fetch_add(1, Ordering::Relaxed);
                        }
                    } else if !packed_tensor.is_device_only() {
                        let b_tensor = packed_tensor.as_slice();
                        gemm_nn_into(k_vecs, width, n_aux, &x_batch, b_tensor, &mut j_batch);
                        ok_j = true;
                    }
                    if ok_j {
                        return j_batch
                            .par_chunks_exact(width)
                            .map(|j_data| {
                                let mut j = Matrix2D::zeros(n_ao, n_ao);
                                for (&(uv, vu), &value) in self.packed_pairs.iter().zip(j_data) {
                                    j.data[uv] = value;
                                    j.data[vu] = value;
                                }
                                j
                            })
                            .collect();
                    }
                }
            }
        }
        densities
            .iter()
            .map(|d| self.build_coulomb(primary, d))
            .collect()
    }

    fn pack_density(&self, density: &Matrix2D) -> Vec<f64> {
        self.packed_pairs.iter().map(|&(uv,vu)| if uv==vu {
            density.data[uv]
        } else { density.data[uv]+density.data[vu] }).collect()
    }

    /// Evaluates the fitted Coulomb matrix J_μν = ∑_P (P|μν) x_P
    /// using either precomputed cached tensor or screened parallel accumulation.
    pub fn build_coulomb(&self, primary: &BasisSet, density: &Matrix2D) -> Matrix2D {
        assert_eq!(
            primary.n_ao, self.n_ao,
            "RI-J orbital basis dimension mismatch"
        );
        assert_eq!(
            (density.rows, density.cols, density.data.len()),
            (self.n_ao, self.n_ao, self.n_ao * self.n_ao),
            "RI-J density dimension mismatch"
        );
        let n_ao = primary.n_ao;
        let n_aux = self.aux_basis.n_aux;

        if let Some(ref packed_tensor) = self.packed_b {
            let compact = self.pack_density(density);
            let width = compact.len();
            let gpu_ready = self.use_gpu && calchem_cuda::is_cuda_available();
            let mut v_vec = vec![0.0; n_aux];
            let mut used_gpu_v = false;
            let mut fallback_recorded = false;
            if gpu_ready {
                used_gpu_v = packed_tensor.view().contract_v(&compact, &mut v_vec, n_aux, width);
                if used_gpu_v {
                    self.gpu_kernel_invocations.fetch_add(1, Ordering::Relaxed);
                } else {
                    self.gpu_fallback_invocations.fetch_add(1, Ordering::Relaxed);
                    fallback_recorded = true;
                }
            } else if self.use_gpu && packed_tensor.is_device_only() {
                self.gpu_fallback_invocations.fetch_add(1, Ordering::Relaxed);
                fallback_recorded = true;
            }
            if !used_gpu_v && !packed_tensor.is_device_only() {
                let b_tensor = packed_tensor.as_slice();
                gemm_nt_into(1, n_aux, width, &compact, b_tensor, &mut v_vec);
                used_gpu_v = true; // host slice valid
            }
            if used_gpu_v {
                let x_vec = self.solve_metric_cart(&v_vec);
                let mut j_data = vec![0.0; width];
                let mut used_gpu_j = false;
                if self.use_gpu {
                    if gpu_ready {
                        used_gpu_j = packed_tensor.view().contract_coulomb(&x_vec, &mut j_data, n_aux, width);
                    }
                    if used_gpu_j {
                        self.gpu_kernel_invocations.fetch_add(1, Ordering::Relaxed);
                    } else if !fallback_recorded {
                        self.gpu_fallback_invocations.fetch_add(1, Ordering::Relaxed);
                        fallback_recorded = true;
                    }
                }
                if !used_gpu_j && !packed_tensor.is_device_only() {
                    let b_tensor = packed_tensor.as_slice();
                    gemm_nn_into(1, width, n_aux, &x_vec, b_tensor, &mut j_data);
                    used_gpu_j = true;
                }
                if used_gpu_j {
                    let mut j = Matrix2D::zeros(n_ao, n_ao);
                    for (&(uv, vu), value) in self.packed_pairs.iter().zip(j_data) {
                        j.data[uv] = value;
                        j.data[vu] = value;
                    }
                    return j;
                }
            }
            if self.use_gpu && !fallback_recorded {
                self.gpu_fallback_invocations.fetch_add(1, Ordering::Relaxed);
            }
        } else if let Some(ref stream_state) = self.gpu_streamer {
            let compact = self.pack_density(density);
            let width = compact.len();
            let mut v_vec = vec![0.0; n_aux];
            let mut ok = stream_state.streamer.pass1_begin(&compact);
            if ok {
                for &(sh_start, sh_len, ao_start, chunk_n_aux) in &stream_state.chunks {
                    if stream_state.streamer.pass1_v_resident(
                        sh_start,
                        sh_len,
                        ao_start,
                        &mut v_vec[ao_start..ao_start + chunk_n_aux],
                    ) {
                        self.gpu_kernel_invocations.fetch_add(1, Ordering::Relaxed);
                    } else {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                let x_vec = self.solve_metric_cart(&v_vec);
                let mut j_data = vec![0.0; width];
                if stream_state.streamer.pass2_begin() {
                    for &(sh_start, sh_len, ao_start, chunk_n_aux) in &stream_state.chunks {
                        if stream_state.streamer.pass2_accum(
                            &x_vec[ao_start..ao_start + chunk_n_aux],
                            sh_start,
                            sh_len,
                            ao_start,
                        ) {
                            self.gpu_kernel_invocations.fetch_add(1, Ordering::Relaxed);
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if ok && stream_state.streamer.pass2_finish(&mut j_data) {
                        let mut j = Matrix2D::zeros(n_ao, n_ao);
                        for (&(uv, vu), value) in self.packed_pairs.iter().zip(j_data) {
                            j.data[uv] = value;
                            j.data[vu] = value;
                        }
                        return j;
                    }
                }
            }
            if self.use_gpu {
                self.gpu_fallback_invocations.fetch_add(1, Ordering::Relaxed);
            }
        } else if let Some(b_tensor) = self.cached_b.as_deref() {
            let density_data = density.data.as_slice();
            let width = density_data.len();
            let gpu_tensor = calchem_cuda::RijTensorView::from(b_tensor);
            let gpu_ready = self.use_gpu && calchem_cuda::is_cuda_available();

            let mut v_vec = vec![0.0; n_aux];
            let mut used_gpu_v = false;
            let mut fallback_recorded = false;
            if gpu_ready {
                used_gpu_v = gpu_tensor.contract_v(density_data, &mut v_vec, n_aux, width);
                if used_gpu_v {
                    self.gpu_kernel_invocations.fetch_add(1, Ordering::Relaxed);
                } else {
                    self.gpu_fallback_invocations.fetch_add(1, Ordering::Relaxed);
                    fallback_recorded = true;
                }
            }
            if !used_gpu_v {
                v_vec = (0..n_aux)
                    .into_par_iter()
                    .map(|p| {
                        let b_slice = &b_tensor[p * width..(p + 1) * width];
                        let mut sum = 0.0;
                        for k in 0..width {
                            sum += b_slice[k] * density_data[k];
                        }
                        sum
                    })
                    .collect();
            }

            let x_vec = self.solve_metric_cart(&v_vec);
            let mut j_data = vec![0.0; width];
            let mut used_gpu = false;
            if self.use_gpu {
                if gpu_ready {
                    used_gpu = gpu_tensor.contract_coulomb(&x_vec, &mut j_data, n_aux, width);
                }
                if used_gpu {
                    self.gpu_kernel_invocations.fetch_add(1, Ordering::Relaxed);
                } else if !fallback_recorded {
                    self.gpu_fallback_invocations.fetch_add(1, Ordering::Relaxed);
                }
            }

            if !used_gpu {
                let chunk_size = 512;
                j_data
                    .par_chunks_mut(chunk_size)
                    .enumerate()
                    .for_each(|(c_idx, chunk)| {
                        let base = c_idx * chunk_size;
                        for (k, val) in chunk.iter_mut().enumerate() {
                            let idx = base + k;
                            let mut sum = 0.0;
                            for p in 0..n_aux {
                                sum += x_vec[p] * b_tensor[p * width + idx];
                            }
                            *val = sum;
                        }
                    });
            }

            return Matrix2D {
                rows: n_ao,
                cols: n_ao,
                data: j_data,
            };
        } else if self.use_gpu {
            self.gpu_fallback_invocations.fetch_add(1, Ordering::Relaxed);
        }

        // Fast Hermite McMurchie-Davidson J-Engine for uncached large molecules (when L <= 6)
        if let Some(d_cache) = self
            .direct_cache
            .get_or_init(|| DirectRijCache::try_build(&self.aux_basis, &self.aux_diag_bounds, primary))
        {
            return d_cache.compute_coulomb(self, primary, density);
        }

        // Screened parallel on-the-fly fallback for high-L bases (L > 6)
        let primary_bounds = shell_pair_bounds(primary);
        let pair_metas = precompute_primary_pair_metas_3c(primary, &primary_bounds, density, false);

        // 1. Pass 1: compute v_P = ∑_{μν} (P|μν) P_μν
        let v_vec = compute_v_vec_on_the_fly(&self.aux_basis, &self.aux_diag_bounds, primary, &pair_metas);

        // 2. Solve V x = v via Cholesky factor (or pseudoinverse fallback)
        let x_vec = self.solve_metric_cart(&v_vec);
        let aux_xp_max: Vec<f64> = self
            .aux_basis
            .shells
            .iter()
            .map(|p_sh| {
                x_vec[p_sh.ao_offset..p_sh.ao_offset + p_sh.n_functions()]
                    .iter()
                    .map(|v| v.abs())
                    .fold(0.0f64, f64::max)
            })
            .collect();

        // 3. Pass 2: accumulate J_μν = ∑_P (P|μν) x_P reusing precomputed primary pairs & VRR scratch
        let pair_contributions: Vec<((usize, usize), Vec<f64>)> = pair_metas
            .par_iter()
            .map_init(
                || (Vec::<f64>::new(), Vec::<f64>::new()),
                |(blk_buf, vrr_cache), meta| {
                    let i_shell = &primary.shells[meta.i_idx];
                    let j_shell = &primary.shells[meta.j_idx];
                    let nij = meta.ni * meta.nj;
                    let mut j_blk = vec![0.0; nij];

                    for (p_idx, p_shell) in self.aux_basis.shells.iter().enumerate() {
                        let p_b = self.aux_diag_bounds[p_idx];
                        if p_b * meta.q_ij < 1e-12 || p_b * meta.q_ij * aux_xp_max[p_idx] < 1e-14 {
                            continue;
                        }
                        let p_off = p_shell.ao_offset;
                        let np = p_shell.n_functions();
                        shell_3center_block_precomputed(
                            p_shell,
                            i_shell,
                            j_shell,
                            &meta.prim_pairs,
                            blk_buf,
                            vrr_cache,
                        );
                        for p_fn in 0..np {
                            let xp = x_vec[p_off + p_fn];
                            if xp.abs() < 1e-15 {
                                continue;
                            }
                            let b_slice = &blk_buf[p_fn * nij..(p_fn + 1) * nij];
                            for (dst, &iv) in j_blk.iter_mut().zip(b_slice.iter()) {
                                *dst += xp * iv;
                            }
                        }
                    }
                    ((meta.i_idx, meta.j_idx), j_blk)
                },
            )
            .collect();

        let mut j_mat = Matrix2D::zeros(n_ao, n_ao);
        for ((i_idx, j_idx), blk) in pair_contributions {
            let i_off = primary.shells[i_idx].ao_offset;
            let j_off = primary.shells[j_idx].ao_offset;
            let ni = primary.shells[i_idx].n_functions();
            let nj = primary.shells[j_idx].n_functions();

            for mu in 0..ni {
                for nu in 0..nj {
                    let val = blk[mu * nj + nu];
                    j_mat.set(i_off + mu, j_off + nu, val);
                    j_mat.set(j_off + nu, i_off + mu, val);
                }
            }
        }

        j_mat
    }

    /// Computes the exact analytical nuclear gradient of the RI-J Coulomb energy:
    ///
    /// `dE_J^{RI}/dR_{A,q} = sum_{P,mu,nu} x_P P_{mu,nu} d(P|mu nu)/dR_{A,q} - 1/2 sum_{P,Q} x_P x_Q d(P|Q)/dR_{A,q}`
    ///
    /// where `x_P = sum_Q (P|Q)^{-1} sum_{mu,nu} (Q|mu nu) P_{mu,nu}`.
    ///
    /// Explicitly rejects rank-truncated pseudoinverse metrics (`metric_truncated_modes > 0`),
    /// where the full-rank inverse derivative identity `d(V^{-1}) = -V^{-1} (dV) V^{-1}` does not hold.
    pub fn compute_coulomb_gradient(
        &self,
        n_atoms: usize,
        primary: &BasisSet,
        density: &Matrix2D,
    ) -> Result<Vec<[f64; 3]>, CalcError> {
        Ok(self.compute_coulomb_gradient_with_telemetry(n_atoms, primary, density)?.0)
    }

    /// Evaluates the RI-J Coulomb nuclear gradient and returns `(grad, gpu_kernels, gpu_fallbacks)`.
    pub fn compute_coulomb_gradient_with_telemetry(
        &self,
        n_atoms: usize,
        primary: &BasisSet,
        density: &Matrix2D,
    ) -> Result<(Vec<[f64; 3]>, usize, usize), CalcError> {
        self.compute_coulomb_gradients_multi_with_telemetry(n_atoms, primary, &[(density, 1.0)])
    }

    /// Evaluates a linear combination `sum_t scale_t * grad_J(P_t)` of RI-J Coulomb nuclear
    /// gradients in a single batched pass, sharing primary shell-pair bounds, GPU metadata,
    /// and 2-center metric derivatives across all density matrices.
    pub fn compute_coulomb_gradients_multi_with_telemetry(
        &self,
        n_atoms: usize,
        primary: &BasisSet,
        terms: &[(&Matrix2D, f64)],
    ) -> Result<(Vec<[f64; 3]>, usize, usize), CalcError> {
        if self.metric_truncated_modes > 0 {
            return Err(CalcError::LinearAlgebra(format!(
                "Analytical RI-J nuclear gradient is undefined when Coulomb metric inversion truncated {} near-singular eigenmode(s); full-rank metric required",
                self.metric_truncated_modes
            )));
        }
        assert_eq!(
            primary.n_ao, self.n_ao,
            "RI-J orbital basis dimension mismatch"
        );
        if terms.is_empty() {
            return Ok((vec![[0.0; 3]; n_atoms], 0, 0));
        }
        for &(density, _) in terms {
            assert_eq!(
                (density.rows, density.cols, density.data.len()),
                (self.n_ao, self.n_ao, self.n_ao * self.n_ao),
                "RI-J density dimension mismatch"
            );
        }
        let n_ao = primary.n_ao;
        let n_aux = self.aux_basis.n_aux;
        let n_ao_sq = n_ao * n_ao;
        let n_primary_shells = primary.shells.len();
        let primary_bounds = shell_pair_bounds(primary);

        let mut gpu_k = 0usize;
        let mut gpu_fb = 0usize;
        let mut fallback_recorded = false;
        let max_aux_bound = self.aux_diag_bounds.iter().copied().fold(0.0_f64, f64::max);
        let has_grad3c_work = !self.aux_basis.shells.is_empty()
            && (0..n_primary_shells).any(|i_idx| {
                (0..=i_idx).any(|j_idx| max_aux_bound * primary_bounds[i_idx * n_primary_shells + j_idx] >= 1e-12)
            });
        let has_unsupported_gpu_l = self
            .aux_basis
            .shells
            .iter()
            .any(|s| s.shell_type.angular_momentum() > 3)
            || primary
                .shells
                .iter()
                .any(|s| s.shell_type.angular_momentum() > 2);
        let cuda_avail = calchem_cuda::is_cuda_available();

        // Build Grad3c GPU metadata lazily if GPU is active and angular momenta are supported.
        struct Grad3cGpuMeta {
            aux_shells: Vec<calchem_cuda::Grad3cAuxShellGpu>,
            aux_prims: Vec<calchem_cuda::Grad3cAuxPrimGpu>,
            shell_pairs: Vec<calchem_cuda::Grad3cShellPairGpu>,
            prim_pairs: Vec<calchem_cuda::Grad3cPrimPairGpu>,
        }
        let grad3c_meta: Option<Grad3cGpuMeta> = if self.use_gpu && cuda_avail && !has_unsupported_gpu_l && n_atoms > 1 {
            let max_bound = self.aux_diag_bounds.iter().copied().fold(0.0_f64, f64::max);
            let mut aux_shells = Vec::with_capacity(self.aux_basis.shells.len());
            let mut aux_prims = Vec::new();
            for (p_idx, p_shell) in self.aux_basis.shells.iter().enumerate() {
                let prim_start = aux_prims.len() as i32;
                let lp = p_shell.shell_type.angular_momentum();
                let p_comps = p_shell.components();
                let lead_norm_1 = primitive_norm(1.0, [lp, 0, 0]);
                let mut comp_scales = [0.0f64; 10];
                for (pf, &lmn) in p_comps.iter().enumerate() {
                    comp_scales[pf] = primitive_norm(1.0, lmn) / lead_norm_1;
                }
                for (pp_i, &gamma_p) in p_shell.exponents.iter().enumerate() {
                    let cp_lead = p_shell.coeffs[pp_i] * primitive_norm(gamma_p, [lp, 0, 0]);
                    aux_prims.push(calchem_cuda::Grad3cAuxPrimGpu { gamma_p, cp_lead });
                }
                aux_shells.push(calchem_cuda::Grad3cAuxShellGpu {
                    center: p_shell.center,
                    bound: self.aux_diag_bounds[p_idx],
                    comp_scales,
                    lp: lp as i32,
                    ao_offset: p_shell.ao_offset as i32,
                    prim_start,
                    n_prims: p_shell.exponents.len() as i32,
                    atom_index: p_shell.atom_index as i32,
                    _pad: 0,
                });
            }

            let two_pi25 = 2.0 * PI.powf(2.5);
            let mut shell_pairs = Vec::new();
            let mut prim_pairs = Vec::new();
            for i_idx in 0..n_primary_shells {
                let i_shell = &primary.shells[i_idx];
                let li = i_shell.shell_type.angular_momentum();
                let mut comp_scales_i = [0.0f64; 6];
                if let Some(p0) = i_shell.primitives.first() {
                    if p0.norm > 0.0 {
                        for (ii, &c) in i_shell.components().iter().enumerate() {
                            comp_scales_i[ii] = i_shell.primitive_norm_for(0, c) / p0.norm;
                        }
                    }
                }
                for j_idx in 0..=i_idx {
                    let q_ij = primary_bounds[i_idx * n_primary_shells + j_idx];
                    if max_bound * q_ij < 1e-12 {
                        continue;
                    }
                    let j_shell = &primary.shells[j_idx];
                    let lj = j_shell.shell_type.angular_momentum();
                    let mut comp_scales_j = [0.0f64; 6];
                    if let Some(p0) = j_shell.primitives.first() {
                        if p0.norm > 0.0 {
                            for (jj, &c) in j_shell.components().iter().enumerate() {
                                comp_scales_j[jj] = j_shell.primitive_norm_for(0, c) / p0.norm;
                            }
                        }
                    }
                    let prim_start = prim_pairs.len() as i32;
                    for prim_i in &i_shell.primitives {
                        let wi = prim_i.coeff * prim_i.norm;
                        for prim_j in &j_shell.primitives {
                            let pair_cd = GaussianPair::new(
                                prim_i.exponent,
                                i_shell.center,
                                prim_j.exponent,
                                j_shell.center,
                            );
                            if pair_cd.kab < 1e-18 {
                                continue;
                            }
                            let wj = prim_j.coeff * prim_j.norm;
                            prim_pairs.push(calchem_cuda::Grad3cPrimPairGpu {
                                q: pair_cd.gamma,
                                alpha: prim_i.exponent,
                                beta: prim_j.exponent,
                                two_pi25_kab_w_over_q: two_pi25 * pair_cd.kab * wi * wj / pair_cd.gamma,
                                p_center: pair_cd.p,
                                qc: pair_cd.pa,
                            });
                        }
                    }
                    let n_prims = prim_pairs.len() as i32 - prim_start;
                    if n_prims > 0 {
                        shell_pairs.push(calchem_cuda::Grad3cShellPairGpu {
                            q_ij,
                            ab_vec: [
                                i_shell.center[0] - j_shell.center[0],
                                i_shell.center[1] - j_shell.center[1],
                                i_shell.center[2] - j_shell.center[2],
                            ],
                            comp_scales_i,
                            comp_scales_j,
                            li: li as i32,
                            lj: lj as i32,
                            same_shell: if i_idx == j_idx { 1 } else { 0 },
                            atom_i: i_shell.atom_index as i32,
                            atom_j: j_shell.atom_index as i32,
                            ao_off_i: i_shell.ao_offset as i32,
                            ao_off_j: j_shell.ao_offset as i32,
                            prim_start,
                            n_prims,
                            _pad: 0,
                        });
                    }
                }
            }
            if !aux_shells.is_empty() && !aux_prims.is_empty() && !shell_pairs.is_empty() && !prim_pairs.is_empty() {
                Some(Grad3cGpuMeta {
                    aux_shells,
                    aux_prims,
                    shell_pairs,
                    prim_pairs,
                })
            } else {
                None
            }
        } else {
            None
        };

        let mut x_vecs: Vec<Vec<f64>> = Vec::with_capacity(terms.len());
        let mut grad_3c_total = vec![[0.0f64; 3]; n_atoms];
        let need_grad_cpu_pairs = grad3c_meta.is_none();

        for &(density, scale) in terms {
            // 1. Compute v_P = sum_{mu,nu} (P|mu nu) P_{mu,nu}
            let mut gpu_v_opt: Option<Vec<f64>> = None;
            if let Some(packed) = &self.packed_b {
                let d = self.pack_density(density);
                if packed.is_device_only() {
                    if self.use_gpu && cuda_avail {
                        let mut v_gpu = vec![0.0; n_aux];
                        if packed.view().contract_v(&d, &mut v_gpu, n_aux, d.len()) {
                            gpu_k += 1;
                            gpu_v_opt = Some(v_gpu);
                        } else {
                            gpu_fb += 1;
                            fallback_recorded = true;
                        }
                    } else if self.use_gpu {
                        gpu_fb += 1;
                        fallback_recorded = true;
                    }
                } else {
                    if self.use_gpu && cuda_avail {
                        let mut v_gpu = vec![0.0; n_aux];
                        if packed.view().contract_v(&d, &mut v_gpu, n_aux, d.len()) {
                            gpu_k += 1;
                            gpu_v_opt = Some(v_gpu);
                        } else {
                            gpu_fb += 1;
                            fallback_recorded = true;
                        }
                    } else if self.use_gpu {
                        gpu_fb += 1;
                        fallback_recorded = true;
                    }
                    if gpu_v_opt.is_none() {
                        gpu_v_opt = Some(
                            packed
                                .as_slice()
                                .par_chunks_exact(d.len())
                                .map(|b| b.iter().zip(&d).map(|(x, y)| x * y).sum())
                                .collect(),
                        );
                    }
                }
            } else if let Some(ref stream_state) = self.gpu_streamer {
                if self.use_gpu && cuda_avail {
                    let d = self.pack_density(density);
                    let mut v_gpu = vec![0.0; n_aux];
                    let mut ok = stream_state.streamer.pass1_begin(&d);
                    let mut chunk_k = 0usize;
                    if ok {
                        for &(sh_start, sh_len, ao_start, chunk_n_aux) in &stream_state.chunks {
                            if !stream_state.streamer.pass1_v_resident(
                                sh_start,
                                sh_len,
                                ao_start,
                                &mut v_gpu[ao_start..ao_start + chunk_n_aux],
                            ) {
                                ok = false;
                                break;
                            }
                            chunk_k += 1;
                        }
                    }
                    if ok {
                        gpu_k += chunk_k;
                        gpu_v_opt = Some(v_gpu);
                    } else {
                        gpu_fb += 1;
                        fallback_recorded = true;
                    }
                } else if self.use_gpu {
                    gpu_fb += 1;
                    fallback_recorded = true;
                }
            } else if let Some(ref meta) = grad3c_meta {
                let mut v_gpu = vec![0.0; n_aux];
                if calchem_cuda::cuda_rij_grad_v(
                    &meta.aux_shells,
                    &meta.aux_prims,
                    &meta.shell_pairs,
                    &meta.prim_pairs,
                    &density.data,
                    &mut v_gpu,
                    n_ao,
                ) {
                    gpu_k += 1;
                    gpu_v_opt = Some(v_gpu);
                } else {
                    gpu_fb += 1;
                    fallback_recorded = true;
                }
            } else if self.use_gpu && n_atoms > 1 && has_grad3c_work {
                gpu_fb += 1;
                fallback_recorded = true;
            }
            let mut cpu_pair_metas = if (gpu_v_opt.is_none() && self.cached_b.is_none()) || need_grad_cpu_pairs {
                Some(precompute_primary_pair_metas_3c(
                    primary,
                    &primary_bounds,
                    density,
                    need_grad_cpu_pairs,
                ))
            } else {
                None
            };

            let v_vec: Vec<f64> = if let Some(v_gpu) = gpu_v_opt {
                v_gpu
            } else if let Some(ref b_tensor) = self.cached_b {
                (0..n_aux)
                    .into_par_iter()
                    .map(|p| {
                        let b_slice = &b_tensor[p * n_ao_sq..(p + 1) * n_ao_sq];
                        let mut sum = 0.0;
                        for k in 0..n_ao_sq {
                            sum += b_slice[k] * density.data[k];
                        }
                        sum
                    })
                    .collect()
            } else {
                compute_v_vec_on_the_fly(
                    &self.aux_basis,
                    &self.aux_diag_bounds,
                    primary,
                    cpu_pair_metas.as_deref().unwrap(),
                )
            };

            // 2. Solve V x = v via Cholesky factor (or pseudoinverse fallback)
            let x_vec = self.solve_metric_cart(&v_vec);

            // 3. 3-center derivative contribution: sum_{P,mu,nu} x_P P_{mu,nu} d(P|mu nu)/dR
            let mut grad_3c_opt: Option<Vec<[f64; 3]>> = None;
            if let Some(ref meta) = grad3c_meta {
                let mut grad_flat = vec![0.0f64; n_atoms * 3];
                if calchem_cuda::cuda_rij_grad_3c(
                    &meta.aux_shells,
                    &meta.aux_prims,
                    &meta.shell_pairs,
                    &meta.prim_pairs,
                    &x_vec,
                    &density.data,
                    &mut grad_flat,
                    n_ao,
                ) {
                    gpu_k += 1;
                    grad_3c_opt = Some(grad_flat.as_chunks::<3>().0.to_vec());
                } else if !fallback_recorded {
                    gpu_fb += 1;
                }
            } else if self.use_gpu && n_atoms > 1 && has_grad3c_work && !fallback_recorded {
                gpu_fb += 1;
            }

            let grad_3c = if let Some(g) = grad_3c_opt {
                g
            } else {
                let pair_metas = cpu_pair_metas.get_or_insert_with(|| {
                    precompute_primary_pair_metas_3c(primary, &primary_bounds, density, true)
                });
                let aux_xp_max: Vec<f64> = self
                    .aux_basis
                    .shells
                    .iter()
                    .map(|p_sh| {
                        x_vec[p_sh.ao_offset..p_sh.ao_offset + p_sh.n_functions()]
                            .iter()
                            .map(|v| v.abs())
                            .fold(0.0f64, f64::max)
                    })
                    .collect();

                struct PrecontractedMeta3C {
                    i_idx: usize,
                    j_idx: usize,
                    atom_i: usize,
                    atom_j: usize,
                    q_ij: f64,
                    d_max: f64,
                    li_plus_lj: usize,
                    prims: Vec<(PrecomputedPrimPair3C, ContractedKetPair3C)>,
                }

                let contracted_metas: Vec<PrecontractedMeta3C> = pair_metas
                    .par_iter()
                    .filter(|meta| meta.d_max > 0.0 && max_aux_bound * meta.q_ij >= 1e-12)
                    .map(|meta| {
                        let i_shell = &primary.shells[meta.i_idx];
                        let j_shell = &primary.shells[meta.j_idx];
                        let atom_i = i_shell.atom_index;
                        let atom_j = j_shell.atom_index;
                        let li = i_shell.shell_type.angular_momentum() as usize;
                        let lj = j_shell.shell_type.angular_momentum() as usize;
                        let need_deriv = atom_i != atom_j;
                        let i_comps = i_shell.components();
                        let j_comps = j_shell.components();
                        let prims = meta
                            .grad_prim_pairs
                            .iter()
                            .zip(meta.prim_pairs.iter())
                            .map(|(gp_meta, pp_norm)| {
                                let ket = precontract_ket_pair_3c(
                                    i_comps,
                                    j_comps,
                                    meta.nj,
                                    &meta.d_block_deg,
                                    gp_meta,
                                    pp_norm,
                                    li,
                                    lj,
                                    need_deriv,
                                );
                                (pp_norm.clone(), ket)
                            })
                            .collect();
                        PrecontractedMeta3C {
                            i_idx: meta.i_idx,
                            j_idx: meta.j_idx,
                            atom_i,
                            atom_j,
                            q_ij: meta.q_ij,
                            d_max: meta.d_max,
                            li_plus_lj: li + lj,
                            prims,
                        }
                    })
                    .collect();

                self.aux_basis
                    .shells
                    .par_iter()
                    .enumerate()
                    .fold(
                        || (vec![[0.0; 3]; n_atoms], Grad3cOsWs::default()),
                        |(mut local_grad, mut os_ws), (p_idx, p_shell)| {
                            let p_b = self.aux_diag_bounds[p_idx];
                            let xp_max = aux_xp_max[p_idx];
                            if xp_max < 1e-18 {
                                return (local_grad, os_ws);
                            }
                            let p_off = p_shell.ao_offset;
                            let p_comps = p_shell.components();
                            let lp = p_shell.shell_type.angular_momentum() as usize;
                            let atom_p = p_shell.atom_index;

                            // Precompute normalized x_P * c_P per primitive once per aux shell.
                            let mut p_prim_xcp: Vec<[f64; 15]> = Vec::with_capacity(p_shell.exponents.len());
                            for (p_prim, &gamma_p) in p_shell.exponents.iter().enumerate() {
                                let cp_raw = p_shell.coeffs[p_prim];
                                let mut arr = [0.0f64; 15];
                                for (p_fn, &p_lmn) in p_comps.iter().enumerate() {
                                    arr[p_fn] = x_vec[p_off + p_fn] * cp_raw * primitive_norm(gamma_p, p_lmn);
                                }
                                p_prim_xcp.push(arr);
                            }

                            for meta in &contracted_metas {
                                if p_b * meta.q_ij < 1e-12 || p_b * meta.q_ij * xp_max * meta.d_max < 1e-14 {
                                    continue;
                                }
                                let _ = (meta.i_idx, meta.j_idx);
                                let atom_i = meta.atom_i;
                                let atom_j = meta.atom_j;
                                if atom_p == atom_i && atom_i == atom_j {
                                    continue;
                                }
                                let max_ab_need = if atom_i == atom_j {
                                    meta.li_plus_lj
                                } else {
                                    meta.li_plus_lj + 1
                                };

                                for (pp_norm, ket) in &meta.prims {
                                    for (p_prim, &gamma_p) in p_shell.exponents.iter().enumerate() {
                                        contract_grad_3c_prim_os(
                                            gamma_p,
                                            p_shell.center,
                                            p_comps,
                                            lp,
                                            &p_prim_xcp[p_prim],
                                            pp_norm,
                                            ket,
                                            max_ab_need,
                                            atom_p,
                                            atom_i,
                                            atom_j,
                                            &mut os_ws,
                                            &mut local_grad,
                                        );
                                    }
                                }
                            }
                            (local_grad, os_ws)
                        },
                    )
                    .map(|(g, _)| g)
                    .reduce(
                        || vec![[0.0; 3]; n_atoms],
                        |mut a, b| {
                            for idx in 0..n_atoms {
                                for axis in 0..3 {
                                    a[idx][axis] += b[idx][axis];
                                }
                            }
                            a
                        },
                    )
            };
            for a in 0..n_atoms {
                for axis in 0..3 {
                    grad_3c_total[a][axis] += scale * grad_3c[a][axis];
                }
            }
            x_vecs.push(x_vec);
        }
        let grad_3c = grad_3c_total;

        // 4. 2-center metric derivative contribution: -1/2 sum_{P,Q} x_P x_Q d(P|Q)/dR (parallelized on CPU)
        let n_aux_shells = self.aux_basis.shells.len();
        let grad_2c = (0..n_aux_shells)
            .into_par_iter()
            .fold(
                || vec![[0.0; 3]; n_atoms],
                |mut local_grad, p_idx| {
                    let p_shell = &self.aux_basis.shells[p_idx];
                    let p_off = p_shell.ao_offset;
                    let p_comps = p_shell.components();
                    let max_p = p_shell.shell_type.angular_momentum() as usize + 1;

                    for q_idx in 0..p_idx {
                        let q_shell = &self.aux_basis.shells[q_idx];
                        if p_shell.atom_index == q_shell.atom_index {
                            continue;
                        }
                        let q_off = q_shell.ao_offset;
                        let q_comps = q_shell.components();
                        let max_q = q_shell.shell_type.angular_momentum() as usize + 1;

                        for (p_prim, &gamma_p) in p_shell.exponents.iter().enumerate() {
                            let cp_raw = p_shell.coeffs[p_prim];
                            for (q_prim, &gamma_q) in q_shell.exponents.iter().enumerate() {
                                let cq_raw = q_shell.coeffs[q_prim];
                                let mut data = Eri2CenterData::new(
                                    gamma_p,
                                    p_shell.center,
                                    gamma_q,
                                    q_shell.center,
                                    max_p,
                                    max_q,
                                );

                                for (p_fn, &p_lmn) in p_comps.iter().enumerate() {
                                    let any_xp = x_vecs.iter().any(|xv| xv[p_off + p_fn].abs() >= 1e-18);
                                    if !any_xp {
                                        continue;
                                    }
                                    let cp = cp_raw * primitive_norm(gamma_p, p_lmn);
                                    for (q_fn, &q_lmn) in q_comps.iter().enumerate() {
                                        let cq = cq_raw * primitive_norm(gamma_q, q_lmn);
                                        // Factor of 2 for off-diagonal (P,Q) and (Q,P) cancels the 1/2 in -1/2 x_P x_Q dV_{PQ}.
                                        let mut xx = 0.0;
                                        for (ti, &(_, scale)) in terms.iter().enumerate() {
                                            xx += scale * x_vecs[ti][p_off + p_fn] * x_vecs[ti][q_off + q_fn];
                                        }
                                        let w_2c = -xx * cp * cq;
                                        if w_2c.abs() < 1e-18 {
                                            continue;
                                        }

                                        for axis in 0..3 {
                                            let mut p_plus = p_lmn;
                                            p_plus[axis] += 1;
                                            let mut dp = 2.0 * gamma_p * data.vrr(p_plus, q_lmn, 0);
                                            if p_lmn[axis] > 0 {
                                                let mut p_minus = p_lmn;
                                                p_minus[axis] -= 1;
                                                dp -= (p_lmn[axis] as f64) * data.vrr(p_minus, q_lmn, 0);
                                            }

                                            let mut q_plus = q_lmn;
                                            q_plus[axis] += 1;
                                            let mut dq = 2.0 * gamma_q * data.vrr(p_lmn, q_plus, 0);
                                            if q_lmn[axis] > 0 {
                                                let mut q_minus = q_lmn;
                                                q_minus[axis] -= 1;
                                                dq -= (q_lmn[axis] as f64) * data.vrr(p_lmn, q_minus, 0);
                                            }

                                            local_grad[p_shell.atom_index][axis] += w_2c * dp;
                                            local_grad[q_shell.atom_index][axis] += w_2c * dq;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    local_grad
                },
            )
            .reduce(
                || vec![[0.0; 3]; n_atoms],
                |mut a, b| {
                    for idx in 0..n_atoms {
                        for axis in 0..3 {
                            a[idx][axis] += b[idx][axis];
                        }
                    }
                    a
                },
            );

        let mut grad = grad_3c;
        for idx in 0..n_atoms {
            for axis in 0..3 {
                grad[idx][axis] += grad_2c[idx][axis];
            }
        }

        self.gpu_kernel_invocations.fetch_add(gpu_k, Ordering::Relaxed);
        self.gpu_fallback_invocations.fetch_add(gpu_fb, Ordering::Relaxed);
        Ok((grad, gpu_k, gpu_fb))
    }
}

/// Contracts a general symmetric Cartesian auxiliary matrix `gamma_pq` (shape `n_aux * n_aux`)
/// against 2-center Coulomb metric nuclear derivatives:
/// `G_A[axis] = -0.5 * sum_{P,Q} gamma_pq[P * n_aux + Q] * d(P|Q)/dR_{A,axis}`.
pub fn contract_2c_metric_gradient_matrix(
    aux: &AuxiliaryBasisSet,
    n_atoms: usize,
    gamma_pq: &[f64],
) -> Vec<[f64; 3]> {
    let n_aux = aux.n_aux;
    assert_eq!(gamma_pq.len(), n_aux * n_aux);
    let n_shells = aux.shells.len();
    (0..n_shells)
        .into_par_iter()
        .fold(
            || vec![[0.0f64; 3]; n_atoms],
            |mut local_grad, p_idx| {
                let p_shell = &aux.shells[p_idx];
                let p_off = p_shell.ao_offset;
                let p_comps = p_shell.components();
                let max_p = p_shell.shell_type.angular_momentum() as usize + 1;
                for q_idx in 0..p_idx {
                    let q_shell = &aux.shells[q_idx];
                    if p_shell.atom_index == q_shell.atom_index {
                        continue;
                    }
                    let q_off = q_shell.ao_offset;
                    let q_comps = q_shell.components();
                    let max_q = q_shell.shell_type.angular_momentum() as usize + 1;
                    // Quick block screen
                    let mut max_g = 0.0f64;
                    for p_fn in 0..p_comps.len() {
                        let row = (p_off + p_fn) * n_aux + q_off;
                        for q_fn in 0..q_comps.len() {
                            let v = gamma_pq[row + q_fn].abs();
                            if v > max_g {
                                max_g = v;
                            }
                        }
                    }
                    if max_g < 1e-18 {
                        continue;
                    }
                    for (p_prim, &gamma_p) in p_shell.exponents.iter().enumerate() {
                        let cp_raw = p_shell.coeffs[p_prim];
                        for (q_prim, &gamma_q) in q_shell.exponents.iter().enumerate() {
                            let cq_raw = q_shell.coeffs[q_prim];
                            let mut data = Eri2CenterData::new(
                                gamma_p,
                                p_shell.center,
                                gamma_q,
                                q_shell.center,
                                max_p,
                                max_q,
                            );
                            for (p_fn, &p_lmn) in p_comps.iter().enumerate() {
                                let cp = cp_raw * primitive_norm(gamma_p, p_lmn);
                                let row = (p_off + p_fn) * n_aux + q_off;
                                for (q_fn, &q_lmn) in q_comps.iter().enumerate() {
                                    // Off-diagonal (P,Q) + (Q,P) cancels the 0.5 factor in -0.5 * gamma * dV.
                                    let g_val = 0.5
                                        * (gamma_pq[row + q_fn]
                                            + gamma_pq[(q_off + q_fn) * n_aux + p_off + p_fn]);
                                    let w_2c = -g_val * cp * cq_raw * primitive_norm(gamma_q, q_lmn);
                                    if w_2c.abs() < 1e-18 {
                                        continue;
                                    }
                                    for axis in 0..3 {
                                        let mut p_plus = p_lmn;
                                        p_plus[axis] += 1;
                                        let mut dp = 2.0 * gamma_p * data.vrr(p_plus, q_lmn, 0);
                                        if p_lmn[axis] > 0 {
                                            let mut p_minus = p_lmn;
                                            p_minus[axis] -= 1;
                                            dp -= (p_lmn[axis] as f64) * data.vrr(p_minus, q_lmn, 0);
                                        }
                                        // Translational invariance: d/dQ = -d/dP
                                        local_grad[p_shell.atom_index][axis] += w_2c * dp;
                                        local_grad[q_shell.atom_index][axis] -= w_2c * dp;
                                    }
                                }
                            }
                        }
                    }
                }
                local_grad
            },
        )
        .reduce(
            || vec![[0.0f64; 3]; n_atoms],
            |mut a, b| {
                for i in 0..n_atoms {
                    a[i][0] += b[i][0];
                    a[i][1] += b[i][1];
                    a[i][2] += b[i][2];
                }
                a
            },
        )
}

/// Contracts a Cartesian 3-center density tensor `c_p_mn[P * n_ao^2 + mu * n_ao + nu]`
/// (for non-separable RI-MP2 / double-hybrid gradients) against 3-center Coulomb derivatives:
/// `G_A[axis] = sum_{P,mu,nu} c_p_mn[P,mu,nu] * d(P|mu nu)/dR_{A,axis}`.
pub fn contract_3c_gradient_dense(
    primary: &BasisSet,
    aux: &AuxiliaryBasisSet,
    n_atoms: usize,
    c_p_mn: &[f64],
    screen_thresh: f64,
) -> Vec<[f64; 3]> {
    let n_ao = primary.n_ao;
    let n_aux = aux.n_aux;
    let nn = n_ao * n_ao;
    assert_eq!(c_p_mn.len(), n_aux * nn);
    let n_shells = primary.shells.len();
    let pairs: Vec<(usize, usize)> = (0..n_shells)
        .flat_map(|i| (0..=i).map(move |j| (i, j)))
        .collect();
    pairs
        .into_par_iter()
        .fold(
            || (vec![[0.0f64; 3]; n_atoms], Vec::<f64>::new()),
            |(mut local_grad, mut vrr_cache), (i_idx, j_idx)| {
                let i_sh = &primary.shells[i_idx];
                let j_sh = &primary.shells[j_idx];
                let i_off = i_sh.ao_offset;
                let j_off = j_sh.ao_offset;
                let i_comps = i_sh.components();
                let j_comps = j_sh.components();
                let max_ab_need = i_sh.shell_type.angular_momentum() as usize
                    + j_sh.shell_type.angular_momentum() as usize
                    + 1;
                let mut active_p: Vec<(usize, f64)> = Vec::new();
                for (p_idx, p_sh) in aux.shells.iter().enumerate() {
                    if p_sh.atom_index == i_sh.atom_index && p_sh.atom_index == j_sh.atom_index {
                        continue;
                    }
                    let p_off = p_sh.ao_offset;
                    let n_p = p_sh.components().len();
                    let mut max_c = 0.0f64;
                    for pf in 0..n_p {
                        let base = (p_off + pf) * nn;
                        for ii in 0..i_comps.len() {
                            for jj in 0..j_comps.len() {
                                let w = if i_idx == j_idx {
                                    c_p_mn[base + (i_off + ii) * n_ao + j_off + jj].abs()
                                } else {
                                    (c_p_mn[base + (i_off + ii) * n_ao + j_off + jj]
                                        + c_p_mn[base + (j_off + jj) * n_ao + i_off + ii])
                                        .abs()
                                };
                                if w > max_c {
                                    max_c = w;
                                }
                            }
                        }
                    }
                    if max_c >= screen_thresh {
                        active_p.push((p_idx, max_c));
                    }
                }
                if active_p.is_empty() {
                    return (local_grad, vrr_cache);
                }
                let two_pi25 = 2.0 * PI.powf(2.5);
                for pi in i_sh.primitives.iter() {
                    let alpha = pi.exponent;
                    let ci_raw = pi.coeff;
                    for pj in j_sh.primitives.iter() {
                        let beta = pj.exponent;
                        let cj_raw = pj.coeff;
                        let pair_cd = GaussianPair::new(alpha, i_sh.center, beta, j_sh.center);
                        let qd = [
                            pair_cd.pa[0] + pair_cd.ab[0],
                            pair_cd.pa[1] + pair_cd.ab[1],
                            pair_cd.pa[2] + pair_cd.ab[2],
                        ];
                        let pp = PrecomputedPrimPair3C {
                            q: pair_cd.gamma,
                            p_center: pair_cd.p,
                            qc: pair_cd.pa,
                            qd,
                            cd: pair_cd.ab,
                            two_pi25_kab_over_q: two_pi25 * pair_cd.kab / pair_cd.gamma,
                            ci_norm: [1.0; 15],
                            cj_norm: [1.0; 15],
                        };
                        for &(p_idx, _) in &active_p {
                            let p_sh = &aux.shells[p_idx];
                            let p_off = p_sh.ao_offset;
                            let p_comps = p_sh.components();
                            let max_p_need = p_sh.shell_type.angular_momentum() as usize + 1;
                            for (pp_i, &gamma_p) in p_sh.exponents.iter().enumerate() {
                                let cp_raw = p_sh.coeffs[pp_i];
                                let mut data = Eri3CenterData::init_from_pair(
                                    gamma_p,
                                    p_sh.center,
                                    &pp,
                                    max_p_need,
                                    max_ab_need,
                                    &mut vrr_cache,
                                );
                                for (pf, &p_lmn) in p_comps.iter().enumerate() {
                                    let cp = cp_raw * primitive_norm(gamma_p, p_lmn);
                                    let base = (p_off + pf) * nn;
                                    for (ii, &i_lmn) in i_comps.iter().enumerate() {
                                        let ci = ci_raw * primitive_norm(alpha, i_lmn);
                                        for (jj, &j_lmn) in j_comps.iter().enumerate() {
                                            let w_raw = if i_idx == j_idx {
                                                c_p_mn[base + (i_off + ii) * n_ao + j_off + jj]
                                            } else {
                                                c_p_mn[base + (i_off + ii) * n_ao + j_off + jj]
                                                    + c_p_mn[base + (j_off + jj) * n_ao + i_off + ii]
                                            };
                                            let w = w_raw * cp * ci * cj_raw * primitive_norm(beta, j_lmn);
                                            if w.abs() < screen_thresh {
                                                continue;
                                            }
                                            for axis in 0..3 {
                                                let mut dp = 0.0;
                                                if p_sh.atom_index != i_sh.atom_index
                                                    || p_sh.atom_index != j_sh.atom_index
                                                {
                                                    let mut p_plus = p_lmn;
                                                    p_plus[axis] += 1;
                                                    dp = 2.0 * gamma_p * data.hrr_ket(p_plus, i_lmn, j_lmn);
                                                    if p_lmn[axis] > 0 {
                                                        let mut p_minus = p_lmn;
                                                        p_minus[axis] -= 1;
                                                        dp -= (p_lmn[axis] as f64)
                                                            * data.hrr_ket(p_minus, i_lmn, j_lmn);
                                                    }
                                                }
                                                let mut di = 0.0;
                                                if i_sh.atom_index != p_sh.atom_index
                                                    || i_sh.atom_index != j_sh.atom_index
                                                {
                                                    let mut i_plus = i_lmn;
                                                    i_plus[axis] += 1;
                                                    di = 2.0 * alpha * data.hrr_ket(p_lmn, i_plus, j_lmn);
                                                    if i_lmn[axis] > 0 {
                                                        let mut i_minus = i_lmn;
                                                        i_minus[axis] -= 1;
                                                        di -= (i_lmn[axis] as f64)
                                                            * data.hrr_ket(p_lmn, i_minus, j_lmn);
                                                    }
                                                }
                                                let dj = -(dp + di);
                                                local_grad[p_sh.atom_index][axis] += w * dp;
                                                local_grad[i_sh.atom_index][axis] += w * di;
                                                local_grad[j_sh.atom_index][axis] += w * dj;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                (local_grad, vrr_cache)
            },
        )
        .map(|(g, _)| g)
        .reduce(
            || vec![[0.0f64; 3]; n_atoms],
            |mut a, b| {
                for i in 0..n_atoms {
                    a[i][0] += b[i][0];
                    a[i][1] += b[i][1];
                    a[i][2] += b[i][2];
                }
                a
            },
        )
}

#[path = "rij_hess.rs"]
pub mod rij_hess;

/// Builds the combined spherical-lift + inverse-sqrt Coulomb metric matrix
/// `M = V_sph^{-1/2} * T_aux^T` of shape `(n_aux_eff, n_aux_cart)` in row-major order.
pub fn build_spherical_metric_inv_sqrt(
    aux: &AuxiliaryBasisSet,
    eig_thresh: f64,
) -> Result<(Vec<f64>, usize), CalcError> {
    let n_cart = aux.n_aux;
    let v_cart = compute_2center_coulomb_metric(aux);
    let v_sph = project_aux_metric_to_spherical(aux, &v_cart);
    let n_sph = v_sph.rows;

    let eig = calchem_tensor::eigh_symmetric(&v_sph)?;
    let evals = eig.eigenvalues;
    let evecs = eig.eigenvectors;
    let mut kept = Vec::with_capacity(n_sph);
    for (k, &ev) in evals.iter().enumerate() {
        if ev > eig_thresh {
            kept.push((k, 1.0 / ev.sqrt()));
        }
    }
    let n_eff = kept.len();
    if n_eff == 0 {
        return Err(CalcError::LinearAlgebra(
            "DF auxiliary Coulomb metric has no positive eigenvalues".into(),
        ));
    }

    let mut v_inv_sqrt = vec![0.0f64; n_eff * n_sph];
    for (r, &(k, inv_s)) in kept.iter().enumerate() {
        for c in 0..n_sph {
            v_inv_sqrt[r * n_sph + c] = inv_s * evecs.get(c, k);
        }
    }

    let (_, _, d_blk) = shell_cart_to_sph(ShellType::D);
    let (_, _, f_blk) = shell_cart_to_sph(ShellType::F);
    let (_, _, g_blk) = shell_cart_to_sph(ShellType::G);
    let mut sph_offsets = Vec::with_capacity(aux.shells.len());
    let mut off = 0usize;
    for sh in &aux.shells {
        sph_offsets.push(off);
        off += sh.shell_type.n_ao_spherical();
    }

    let mut m = vec![0.0f64; n_eff * n_cart];
    m.par_chunks_mut(n_cart)
        .enumerate()
        .for_each(|(r, m_row)| {
            let v_row = &v_inv_sqrt[r * n_sph..(r + 1) * n_sph];
            for (sh_idx, sh) in aux.shells.iter().enumerate() {
                let c_off = sh.ao_offset;
                let s_off = sph_offsets[sh_idx];
                match sh.shell_type {
                    ShellType::S => m_row[c_off] = v_row[s_off],
                    ShellType::P => {
                        m_row[c_off..c_off + 3].copy_from_slice(&v_row[s_off..s_off + 3]);
                    }
                    ShellType::D => {
                        for c in 0..6 {
                            let mut acc = 0.0;
                            for s in 0..5 {
                                acc += v_row[s_off + s] * d_blk[c * 5 + s];
                            }
                            m_row[c_off + c] = acc;
                        }
                    }
                    ShellType::F => {
                        for c in 0..10 {
                            let mut acc = 0.0;
                            for s in 0..7 {
                                acc += v_row[s_off + s] * f_blk[c * 7 + s];
                            }
                            m_row[c_off + c] = acc;
                        }
                    }
                    ShellType::G => {
                        for c in 0..15 {
                            let mut acc = 0.0;
                            for s in 0..9 {
                                acc += v_row[s_off + s] * g_blk[c * 9 + s];
                            }
                            m_row[c_off + c] = acc;
                        }
                    }
                }
            }
        });

    Ok((m, n_eff))
}

/// Fused Density-Fitted Coulomb & Exact Exchange (`DF-RHF` / `RI-JK`) engine.
///
/// Precomputes the decomposed 3-center Cholesky/symmetric-sqrt tensor
/// `B_{Q, c} = sum_P (V_sph^{-1/2} T_aux^T)_{Q, P} (P | mu nu)` in packed symmetric AO-pair form
/// using GPU 3-center ERI kernels (`L <= 3` primary, `L <= 4` auxiliary) and `cuBLAS` / CPU BLAS-3,
/// then evaluates both `J[P]` (`O(N^2 N_aux)`) and `K[C_occ]` (`O(N_occ N^2 N_aux)`) via
/// VRAM-budgeted `Q`-chunked BLAS-3 contractions (`<= 7.2 GiB`) and exposes the same decomposed
/// `B` tensor for zero-recomputation reuse in post-SCF `RI-MP2` and `RI-CCSD(T)`.
pub struct DfJkEngine {
    pub aux_basis: AuxiliaryBasisSet,
    pub n_ao: usize,
    pub n_aux_eff: usize,
    pub width: usize,
    pub use_gpu: bool,
    pub metric_truncated_modes: usize,
    packed_pairs: Vec<(usize, usize)>,
    /// Row-major `(n_aux_eff, width)` decomposed 3-center tensor `B_{Q, c}`.
    b_packed: Vec<f64>,
    /// Optional GPU-resident unpacked `(n_aux_eff, n_ao * n_ao)` tensor `B_{Q, mu nu}`
    /// cached once in VRAM when it fits cleanly within the VRAM budget, eliminating
    /// repeated per-SCF-iteration CPU unpacking and PCIe HtoD transfers.
    d_b_full: Option<calchem_cuda::linalg::GpuBuf>,
    pub gpu_kernel_invocations: AtomicUsize,
    pub gpu_fallback_invocations: AtomicUsize,
}

impl DfJkEngine {
    /// Builds a `DfJkEngine` using the `/JK` auxiliary basis matched to `primary`
    /// (`def2-universal-jkfit`, Weigend 2008), keeping `/JK` strictly separate from `/C`.
    pub fn new(
        mol: &Molecule,
        primary: &BasisSet,
        use_gpu: bool,
    ) -> Result<Self, CalcError> {
        let aux = AuxiliaryBasisSet::build_jkfit_for_primary(mol, primary);
        Self::with_auxiliary_basis(primary, aux, use_gpu)
    }

    /// Builds a `DfJkEngine` with an optional `--jk-aux-basis` override name or external file path.
    pub fn new_with_jk_aux(
        mol: &Molecule,
        primary: &BasisSet,
        jk_aux_override: Option<&str>,
        use_gpu: bool,
    ) -> Result<Self, CalcError> {
        let aux = match jk_aux_override.map(str::trim).filter(|s| !s.is_empty()) {
            None => AuxiliaryBasisSet::build_jkfit_for_primary(mol, primary),
            Some(spec) => {
                let norm = spec.to_ascii_lowercase().replace(['/', '_'], "-");
                match norm.as_str() {
                    "def2-universal-jkfit" | "def2-jkfit" | "def2-jk" | "jkfit" | "auto" => {
                        AuxiliaryBasisSet::build_def2_jkfit(mol, primary)
                    }
                    "def2-svp-rifit" | "def2-svp-c" => {
                        AuxiliaryBasisSet::build_def2_svp_rifit(mol, primary)
                    }
                    "def2-tzvp-rifit" | "def2-tzvp-c" => {
                        AuxiliaryBasisSet::build_def2_tzvp_rifit(mol, primary)
                    }
                    "rifit" => AuxiliaryBasisSet::build_def2_rifit_for_primary(mol, primary),
                    _ => {
                        let p = std::path::Path::new(spec);
                        if p.exists() {
                            AuxiliaryBasisSet::from_external_file(p, mol)?
                        } else {
                            return Err(CalcError::UnsupportedBasis(format!(
                                "Unknown --jk-aux-basis '{spec}'; expected def2-universal-jkfit (def2/JK), def2-svp-rifit, def2-tzvp-rifit, or a valid basis file path"
                            )));
                        }
                    }
                }
            }
        };
        Self::with_auxiliary_basis(primary, aux, use_gpu)
    }

    /// Builds a `DfJkEngine` with an explicit auxiliary basis set.
    pub fn with_auxiliary_basis(
        primary: &BasisSet,
        aux_basis: AuxiliaryBasisSet,
        use_gpu: bool,
    ) -> Result<Self, CalcError> {
        let n_ao = primary.n_ao;
        let n_aux_cart = aux_basis.n_aux;
        let n_aux_sph = aux_basis
            .shells
            .iter()
            .map(|s| s.shell_type.n_ao_spherical())
            .sum::<usize>();
        let (m_inv_sqrt, n_aux_eff) = build_spherical_metric_inv_sqrt(&aux_basis, 1e-12)?;
        let metric_truncated_modes = n_aux_sph.saturating_sub(n_aux_eff);

        let v_cart = compute_2center_coulomb_metric(&aux_basis);
        let aux_diag_bounds: Vec<f64> = aux_basis
            .shells
            .iter()
            .map(|p_sh| {
                let mut max_d = 0.0f64;
                for p_fn in 0..p_sh.n_functions() {
                    let p = p_sh.ao_offset + p_fn;
                    let vd = v_cart.get(p, p).max(0.0);
                    if vd > max_d {
                        max_d = vd;
                    }
                }
                max_d.sqrt()
            })
            .collect();
        drop(v_cart);

        let primary_bounds = shell_pair_bounds(primary);
        let n_primary_shells = primary.shells.len();
        let max_bound = aux_diag_bounds.iter().copied().fold(0.0_f64, f64::max);
        let mut packed_pairs = Vec::new();
        let mut sig_ij_list: Vec<(usize, usize, f64, usize, Vec<PrecomputedPrimPair3C>)> = Vec::new();
        for (i, a) in primary.shells.iter().enumerate() {
            for (j, b) in primary.shells[..=i].iter().enumerate() {
                let ij = i * n_primary_shells + j;
                let q_ij = primary_bounds[ij];
                if max_bound * q_ij < 1e-12 {
                    continue;
                }
                let pps = precompute_prim_pairs_3c(a, b);
                if pps.is_empty() {
                    continue;
                }
                let off = packed_pairs.len();
                for mu in 0..a.n_functions() {
                    let last = if i == j { mu + 1 } else { b.n_functions() };
                    for nu in 0..last {
                        let (u, v) = (a.ao_offset + mu, b.ao_offset + nu);
                        packed_pairs.push((u * n_ao + v, v * n_ao + u));
                    }
                }
                sig_ij_list.push((i, j, q_ij, off, pps));
            }
        }
        let width = packed_pairs.len();
        let gpu_k = AtomicUsize::new(0);
        let gpu_fb = AtomicUsize::new(0);

        if width == 0 {
            return Ok(Self {
                aux_basis,
                n_ao,
                n_aux_eff,
                width: 0,
                use_gpu,
                metric_truncated_modes,
                packed_pairs,
                b_packed: Vec::new(),
                d_b_full: None,
                gpu_kernel_invocations: gpu_k,
                gpu_fallback_invocations: gpu_fb,
            });
        }

        let max_aux_l = aux_basis
            .shells
            .iter()
            .map(|s| s.shell_type.angular_momentum())
            .max()
            .unwrap_or(0);
        let max_prim_l = primary
            .shells
            .iter()
            .map(|s| s.shell_type.angular_momentum())
            .max()
            .unwrap_or(0);
        let cuda_avail = calchem_cuda::is_cuda_available();

        // Step 1: Build raw (P | c) tensor of shape (n_aux_cart, width) on GPU if eligible, else CPU.
        let e_raw: Vec<f64> = if use_gpu && cuda_avail && max_aux_l <= 4 && max_prim_l <= 3 {
            let mut gpu_aux_shells = Vec::with_capacity(aux_basis.shells.len());
            let mut gpu_aux_prims = Vec::new();
            for (p_idx, p_shell) in aux_basis.shells.iter().enumerate() {
                let prim_start = gpu_aux_prims.len() as i32;
                let p_comps = p_shell.components();
                for (pp_i, &gamma_p) in p_shell.exponents.iter().enumerate() {
                    let c_base = p_shell.coeffs[pp_i];
                    let mut cp_norm = [0.0f64; 15];
                    for (pf, &lmn) in p_comps.iter().enumerate() {
                        cp_norm[pf] = c_base * primitive_norm(gamma_p, lmn);
                    }
                    gpu_aux_prims.push(calchem_cuda::AuxPrimGpu { gamma_p, cp_norm });
                }
                gpu_aux_shells.push(calchem_cuda::AuxShellGpu {
                    center: p_shell.center,
                    bound: aux_diag_bounds[p_idx],
                    lp: p_shell.shell_type.angular_momentum() as i32,
                    ao_offset: p_shell.ao_offset as i32,
                    prim_start,
                    n_prims: p_shell.exponents.len() as i32,
                });
            }
            let mut gpu_shell_pairs = Vec::with_capacity(sig_ij_list.len());
            let mut gpu_prim_pairs = Vec::new();
            for &(i_idx, j_idx, q_ij, shell_off, ref pps) in &sig_ij_list {
                let prim_start = gpu_prim_pairs.len() as i32;
                let ni = primary.shells[i_idx].n_functions();
                let nj = primary.shells[j_idx].n_functions();
                for pp in pps {
                    let mut ci_norm = [0.0f64; 10];
                    ci_norm[..ni].copy_from_slice(&pp.ci_norm[..ni]);
                    let mut cj_norm = [0.0f64; 10];
                    cj_norm[..nj].copy_from_slice(&pp.cj_norm[..nj]);
                    gpu_prim_pairs.push(calchem_cuda::PrimPair3CGpu {
                        q: pp.q,
                        p_center: pp.p_center,
                        qc: pp.qc,
                        qd: pp.qd,
                        two_pi25_kab_over_q: pp.two_pi25_kab_over_q,
                        ci_norm,
                        cj_norm,
                    });
                }
                gpu_shell_pairs.push(calchem_cuda::ShellPair3CGpu {
                    q_ij,
                    li: primary.shells[i_idx].shell_type.angular_momentum() as i32,
                    lj: primary.shells[j_idx].shell_type.angular_momentum() as i32,
                    same_shell: if i_idx == j_idx { 1 } else { 0 },
                    col_offset: shell_off as i32,
                    prim_start,
                    n_prims: pps.len() as i32,
                });
            }

            if let Some(gpu_tensor) = calchem_cuda::ResidentRijTensor::build_eri3c_gpu(
                &gpu_aux_shells,
                &gpu_aux_prims,
                &gpu_shell_pairs,
                &gpu_prim_pairs,
                n_aux_cart,
                width,
            ) {
                gpu_k.fetch_add(1, Ordering::Relaxed);
                let host_copy = gpu_tensor.as_slice().to_vec();
                drop(gpu_tensor); // Immediately release raw E VRAM before metric contraction!
                host_copy
            } else {
                gpu_fb.fetch_add(1, Ordering::Relaxed);
                Self::build_e_raw_cpu(primary, &aux_basis, &aux_diag_bounds, &sig_ij_list, width)
            }
        } else {
            if use_gpu {
                gpu_fb.fetch_add(1, Ordering::Relaxed);
            }
            Self::build_e_raw_cpu(primary, &aux_basis, &aux_diag_bounds, &sig_ij_list, width)
        };

        // Step 2: Contract B_{Q, c} = M_{Q, P} * E_{P, c} in VRAM-bounded column chunks.
        let mut b_packed = vec![0.0f64; n_aux_eff * width];
        let mut did_gpu_metric = false;
        if use_gpu && cuda_avail && (n_aux_eff * width).saturating_mul(n_aux_cart) >= 64 * 64 * 64 {
            let gpu_limit = calchem_cuda::resolve_gpu_memory_limit();
            let m_bytes = m_inv_sqrt.len().saturating_mul(8);
            let avail_for_blk = gpu_limit
                .saturating_sub(m_bytes.saturating_add(128usize << 20))
                .min(768usize << 20);
            let per_col_bytes = (n_aux_cart + n_aux_eff).saturating_mul(8).max(8);
            let col_blk = (avail_for_blk / per_col_bytes).min(width).min(32_768);
            if col_blk >= 64 && gpu_limit >= m_bytes.saturating_add(per_col_bytes.saturating_mul(col_blk)) {
                if let (Some(d_m), Some(d_e), Some(d_b)) = (
                    calchem_cuda::linalg::GpuBuf::upload_f64(&m_inv_sqrt),
                    calchem_cuda::linalg::GpuBuf::alloc_f64(n_aux_cart * col_blk),
                    calchem_cuda::linalg::GpuBuf::alloc_f64(n_aux_eff * col_blk),
                ) {
                    let mut e_blk = vec![0.0f64; n_aux_cart * col_blk];
                    let mut b_blk = vec![0.0f64; n_aux_eff * col_blk];
                    let mut ok = true;
                    let mut c0 = 0usize;
                    while c0 < width {
                        let c_len = (width - c0).min(col_blk);
                        e_blk[..n_aux_cart * c_len]
                            .par_chunks_mut(c_len)
                            .enumerate()
                            .for_each(|(p, dst)| {
                                dst.copy_from_slice(&e_raw[p * width + c0..p * width + c0 + c_len]);
                            });
                        if !d_e.upload_slice(0, &e_blk[..n_aux_cart * c_len]) {
                            ok = false;
                            break;
                        }
                        match calchem_cuda::linalg::cublas_dgemm_dev(
                            n_aux_eff,
                            c_len,
                            n_aux_cart,
                            1.0,
                            &d_m,
                            0,
                            false,
                            &d_e,
                            0,
                            false,
                            0.0,
                            &d_b,
                            0,
                        ) {
                            Ok(true) => {
                                gpu_k.fetch_add(1, Ordering::Relaxed);
                                if !d_b.download_slice(0, &mut b_blk[..n_aux_eff * c_len]) {
                                    ok = false;
                                    break;
                                }
                                b_packed
                                    .par_chunks_mut(width)
                                    .enumerate()
                                    .for_each(|(q, dst_row)| {
                                        dst_row[c0..c0 + c_len]
                                            .copy_from_slice(&b_blk[q * c_len..(q + 1) * c_len]);
                                    });
                            }
                            _ => {
                                ok = false;
                                break;
                            }
                        }
                        c0 += c_len;
                    }
                    if ok {
                        did_gpu_metric = true;
                    } else {
                        gpu_fb.fetch_add(1, Ordering::Relaxed);
                    }
                } else {
                    gpu_fb.fetch_add(1, Ordering::Relaxed);
                }
            } else if gpu_limit < m_bytes.saturating_add(per_col_bytes.saturating_mul(64)) {
                gpu_fb.fetch_add(1, Ordering::Relaxed);
            }
        }
        if !did_gpu_metric {
            calchem_tensor::gemm_nn_into(
                n_aux_eff,
                width,
                n_aux_cart,
                &m_inv_sqrt,
                &e_raw,
                &mut b_packed,
            );
        }
        drop(e_raw);

        // Step 3: Cache unpacked B_{Q, mu nu} in GPU VRAM once if it fits with generous headroom
        // (<= 65% of GPU memory budget and <= 4.3 GiB), avoiding repeated HtoD every SCF iteration!
        let mut d_b_full = None;
        if use_gpu && cuda_avail && n_ao >= 32 {
            let nn = n_ao.saturating_mul(n_ao);
            if let Some(total_elems) = n_aux_eff.checked_mul(nn) {
                let b_bytes = total_elems.saturating_mul(8);
                let gpu_limit = calchem_cuda::resolve_gpu_memory_limit();
                let max_res = gpu_limit
                    .saturating_sub(1024usize << 20)
                    .min(5600usize << 20);
                if b_bytes <= max_res && b_bytes > 0 {
                    if let Some(buf) = calchem_cuda::linalg::GpuBuf::alloc_f64(total_elems) {
                        let q_blk = 64usize.min(n_aux_eff).max(1);
                        let mut chunk = vec![0.0f64; q_blk * nn];
                        let mut ok = true;
                        let mut q0 = 0usize;
                        while q0 < n_aux_eff {
                            let q_len = (n_aux_eff - q0).min(q_blk);
                            chunk[..q_len * nn]
                                .par_chunks_mut(nn)
                                .enumerate()
                                .for_each(|(q_loc, mat)| {
                                    mat.fill(0.0);
                                    let row = &b_packed[(q0 + q_loc) * width..(q0 + q_loc + 1) * width];
                                    for (c, &(uv, vu)) in packed_pairs.iter().enumerate() {
                                        let v = row[c];
                                        mat[uv] = v;
                                        mat[vu] = v;
                                    }
                                });
                            if !buf.upload_slice(q0 * nn, &chunk[..q_len * nn]) {
                                ok = false;
                                break;
                            }
                            q0 += q_len;
                        }
                        if ok {
                            d_b_full = Some(buf);
                        }
                    }
                }
            }
        }

        Ok(Self {
            aux_basis,
            n_ao,
            n_aux_eff,
            width,
            use_gpu,
            metric_truncated_modes,
            packed_pairs,
            b_packed,
            d_b_full,
            gpu_kernel_invocations: gpu_k,
            gpu_fallback_invocations: gpu_fb,
        })
    }

    fn build_e_raw_cpu(
        primary: &BasisSet,
        aux_basis: &AuxiliaryBasisSet,
        aux_diag_bounds: &[f64],
        sig_ij_list: &[(usize, usize, f64, usize, Vec<PrecomputedPrimPair3C>)],
        width: usize,
    ) -> Vec<f64> {
        let n_aux_cart = aux_basis.n_aux;
        let mut e_raw = vec![0.0f64; n_aux_cart * width];
        let mut remainder = e_raw.as_mut_slice();
        let mut slices = Vec::with_capacity(aux_basis.shells.len());
        for shell in &aux_basis.shells {
            let (rows, rest) = remainder.split_at_mut(shell.n_functions() * width);
            slices.push(rows);
            remainder = rest;
        }
        aux_basis
            .shells
            .par_iter()
            .zip(slices.into_par_iter())
            .enumerate()
            .for_each_init(
                || (Vec::<f64>::new(), Vec::<f64>::new()),
                |(blk, vrr_cache), (p_idx, (p_shell, shell_rows))| {
                    let np = p_shell.n_functions();
                    let p_b = aux_diag_bounds[p_idx];
                    for &(i_idx, j_idx, q_ij, shell_off, ref pps) in sig_ij_list {
                        if p_b * q_ij < 1e-12 {
                            continue;
                        }
                        let i_shell = &primary.shells[i_idx];
                        let j_shell = &primary.shells[j_idx];
                        let ni = i_shell.n_functions();
                        let nj = j_shell.n_functions();
                        shell_3center_block_precomputed(
                            p_shell, i_shell, j_shell, pps, blk, vrr_cache,
                        );
                        for p_fn in 0..np {
                            let base = p_fn * width + shell_off;
                            let p_blk = p_fn * ni * nj;
                            if i_idx == j_idx {
                                let mut pos = 0;
                                for mu in 0..ni {
                                    for nu in 0..=mu {
                                        shell_rows[base + pos] = blk[p_blk + mu * nj + nu];
                                        pos += 1;
                                    }
                                }
                            } else {
                                let len = ni * nj;
                                shell_rows[base..base + len]
                                    .copy_from_slice(&blk[p_blk..p_blk + len]);
                            }
                        }
                    }
                },
            );
        e_raw
    }

    #[inline]
    fn unpack_b_chunk(&self, q0: usize, q_len: usize, dst: &mut [f64]) {
        let nn = self.n_ao * self.n_ao;
        let width = self.width;
        let pairs = &self.packed_pairs;
        let b_packed = &self.b_packed;
        dst[..q_len * nn]
            .par_chunks_mut(nn)
            .enumerate()
            .for_each(|(q_loc, mat)| {
                mat.fill(0.0);
                let row = &b_packed[(q0 + q_loc) * width..(q0 + q_loc + 1) * width];
                for (c, &(uv, vu)) in pairs.iter().enumerate() {
                    let v = row[c];
                    mat[uv] = v;
                    mat[vu] = v;
                }
            });
    }

    /// Evaluates the DF Coulomb matrix `J[P] = sum_Q B^Q * (B^Q · P)` in `O(N^2 N_aux)`.
    pub fn build_j(&self, p: &Matrix2D) -> Matrix2D {
        let n = self.n_ao;
        let mut j_mat = Matrix2D::zeros(n, n);
        if self.width == 0 || self.n_aux_eff == 0 {
            return j_mat;
        }
        // Fast GPU-resident path: J = B^T * (B * vec(P)) in 2 cuBLAS calls (zero CPU scan!)
        if let Some(ref d_b_full) = self.d_b_full {
            let nn = n * n;
            if let (Some(d_p), Some(d_v), Some(d_j)) = (
                calchem_cuda::linalg::GpuBuf::upload_f64(&p.data),
                calchem_cuda::linalg::GpuBuf::alloc_f64(self.n_aux_eff),
                calchem_cuda::linalg::GpuBuf::alloc_f64(nn),
            ) {
                let r1 = calchem_cuda::linalg::cublas_dgemm_dev(
                    self.n_aux_eff, 1, nn, 1.0, d_b_full, 0, false, &d_p, 0, false, 0.0, &d_v, 0,
                );
                let r2 = if matches!(r1, Ok(true)) {
                    calchem_cuda::linalg::cublas_dgemm_dev(
                        1, nn, self.n_aux_eff, 1.0, &d_v, 0, false, d_b_full, 0, false, 0.0, &d_j, 0,
                    )
                } else {
                    Ok(false)
                };
                if matches!(r2, Ok(true)) && d_j.download_f64(&mut j_mat.data) {
                    self.gpu_kernel_invocations.fetch_add(2, Ordering::Relaxed);
                    return j_mat;
                }
            }
        }
        let width = self.width;
        let p_packed: Vec<f64> = self
            .packed_pairs
            .iter()
            .map(|&(uv, vu)| {
                if uv == vu {
                    p.data[uv]
                } else {
                    2.0 * p.data[uv]
                }
            })
            .collect();

        // v_q = sum_c B[q, c] * p_packed[c]
        let v_q: Vec<f64> = (0..self.n_aux_eff)
            .into_par_iter()
            .map(|q| {
                let row = &self.b_packed[q * width..(q + 1) * width];
                let mut s = 0.0f64;
                for c in 0..width {
                    s += row[c] * p_packed[c];
                }
                s
            })
            .collect();

        // j_packed[c] = sum_q v_q[q] * B[q, c]
        let chunk_cols = 4096usize;
        let mut j_packed = vec![0.0f64; width];
        j_packed
            .par_chunks_mut(chunk_cols)
            .enumerate()
            .for_each(|(blk_idx, j_chunk)| {
                let c0 = blk_idx * chunk_cols;
                let c_len = j_chunk.len();
                for q in 0..self.n_aux_eff {
                    let vq = v_q[q];
                    if vq == 0.0 {
                        continue;
                    }
                    let b_slice = &self.b_packed[q * width + c0..q * width + c0 + c_len];
                    for c in 0..c_len {
                        j_chunk[c] += vq * b_slice[c];
                    }
                }
            });

        for (c, &(uv, vu)) in self.packed_pairs.iter().enumerate() {
            let val = j_packed[c];
            j_mat.data[uv] = val;
            j_mat.data[vu] = val;
        }
        j_mat
    }

    /// Accumulates `K += sign * sum_Q (B^Q * F) (B^Q * F)^T` for factor matrix `F` of shape
    /// `(n_ao, n_f)` (row-major) using VRAM-bounded `Q`-chunked GPU `cuBLAS` (or CPU BLAS-3).
    fn accum_k_from_factor(
        &self,
        f_mat: &[f64],
        n_f: usize,
        sign: f64,
        k_out: &mut [f64],
    ) {
        let n = self.n_ao;
        let nn = n * n;
        if n_f == 0 || self.n_aux_eff == 0 || self.width == 0 {
            return;
        }

        let gpu_avail = self.use_gpu && calchem_cuda::is_cuda_available();
        if gpu_avail && (n * n).saturating_mul(n_f) >= 32 * 32 * 8 {
            // Ultra-fast GPU-resident path: zero CPU unpacking and zero PCIe HtoD!
            if let Some(ref d_b_full) = self.d_b_full {
                let gpu_limit = calchem_cuda::resolve_gpu_memory_limit();
                let res_bytes = self.n_aux_eff.saturating_mul(nn).saturating_mul(8);
                let fixed_bytes = (n * n_f + nn).saturating_mul(8);
                let per_q_bytes = (2 * n * n_f).saturating_mul(8).max(8);
                let avail_q = gpu_limit
                    .saturating_sub(res_bytes.saturating_add(fixed_bytes).saturating_add(128usize << 20))
                    .min(512usize << 20);
                let q_blk = (avail_q / per_q_bytes).min(self.n_aux_eff).min(256);
                if q_blk >= 1 {
                    if let (Some(d_f), Some(d_x), Some(d_y), Some(d_k)) = (
                        calchem_cuda::linalg::GpuBuf::upload_f64(f_mat),
                        calchem_cuda::linalg::GpuBuf::alloc_f64(q_blk * n * n_f),
                        calchem_cuda::linalg::GpuBuf::alloc_f64(q_blk * n * n_f),
                        calchem_cuda::linalg::GpuBuf::alloc_f64(nn),
                    ) {
                        if d_k.zero() {
                            let mut ok = true;
                            let mut q0 = 0usize;
                            while q0 < self.n_aux_eff {
                                let q_len = (self.n_aux_eff - q0).min(q_blk);
                                let r1 = calchem_cuda::linalg::cublas_dgemm_dev(
                                    q_len * n, n_f, n, 1.0, d_b_full, q0 * nn, false,
                                    &d_f, 0, false, 0.0, &d_x, 0,
                                );
                                if !matches!(r1, Ok(true))
                                    || !calchem_cuda::linalg::transpose_qnf_to_nqf_dev(&d_x, &d_y, q_len, n, n_f)
                                {
                                    ok = false;
                                    break;
                                }
                                let r2 = calchem_cuda::linalg::cublas_dgemm_dev(
                                    n, n, q_len * n_f, sign, &d_y, 0, false,
                                    &d_y, 0, true, 1.0, &d_k, 0,
                                );
                                if !matches!(r2, Ok(true)) {
                                    ok = false;
                                    break;
                                }
                                self.gpu_kernel_invocations.fetch_add(3, Ordering::Relaxed);
                                q0 += q_len;
                            }
                            if ok {
                                let mut k_gpu = vec![0.0f64; nn];
                                if d_k.download_f64(&mut k_gpu) {
                                    for idx in 0..nn {
                                        k_out[idx] += k_gpu[idx];
                                    }
                                    return;
                                }
                            }
                        }
                    }
                }
            }

            let gpu_limit = calchem_cuda::resolve_gpu_memory_limit();
            let fixed_bytes = (n * n_f + nn).saturating_mul(8);
            let per_q_bytes = (nn + 2 * n * n_f).saturating_mul(8).max(8);
            let avail_q = gpu_limit
                .saturating_sub(fixed_bytes.saturating_add(128usize << 20))
                .min(1024usize << 20);
            let q_blk = (avail_q / per_q_bytes).min(self.n_aux_eff).min(128);
            if q_blk >= 1
                && gpu_limit >= fixed_bytes.saturating_add(per_q_bytes.saturating_mul(q_blk))
            {
                if let (Some(d_b), Some(d_f), Some(d_x), Some(d_y), Some(d_k)) = (
                    calchem_cuda::linalg::GpuBuf::alloc_f64(q_blk * nn),
                    calchem_cuda::linalg::GpuBuf::upload_f64(f_mat),
                    calchem_cuda::linalg::GpuBuf::alloc_f64(q_blk * n * n_f),
                    calchem_cuda::linalg::GpuBuf::alloc_f64(q_blk * n * n_f),
                    calchem_cuda::linalg::GpuBuf::alloc_f64(nn),
                ) {
                    if d_k.zero() {
                        let mut b_chunk = vec![0.0f64; q_blk * nn];
                        let mut ok = true;
                        let mut q0 = 0usize;
                        while q0 < self.n_aux_eff {
                            let q_len = (self.n_aux_eff - q0).min(q_blk);
                            self.unpack_b_chunk(q0, q_len, &mut b_chunk);
                            if !d_b.upload_slice(0, &b_chunk[..q_len * nn]) {
                                ok = false;
                                break;
                            }
                            // 1) X[q_len * n, n_f] = B[q_len * n, n] * F[n, n_f]
                            let r1 = calchem_cuda::linalg::cublas_dgemm_dev(
                                q_len * n,
                                n_f,
                                n,
                                1.0,
                                &d_b,
                                0,
                                false,
                                &d_f,
                                0,
                                false,
                                0.0,
                                &d_x,
                                0,
                            );
                            if !matches!(r1, Ok(true)) {
                                ok = false;
                                break;
                            }
                            // 2) Transpose X(q_len, n, n_f) -> Y(n, q_len, n_f) in 1 GPU kernel
                            // 3) K[n, n] += sign * Y[n, q_len * n_f] * Y^T[q_len * n_f, n] in 1 GEMM!
                            if !calchem_cuda::linalg::transpose_qnf_to_nqf_dev(&d_x, &d_y, q_len, n, n_f) {
                                ok = false;
                                break;
                            }
                            let r2 = calchem_cuda::linalg::cublas_dgemm_dev(
                                n,
                                n,
                                q_len * n_f,
                                sign,
                                &d_y,
                                0,
                                false,
                                &d_y,
                                0,
                                true,
                                1.0,
                                &d_k,
                                0,
                            );
                            if !matches!(r2, Ok(true)) {
                                ok = false;
                                break;
                            }
                            self.gpu_kernel_invocations.fetch_add(3, Ordering::Relaxed);
                            q0 += q_len;
                        }
                        if ok {
                            let mut k_gpu = vec![0.0f64; nn];
                            if d_k.download_f64(&mut k_gpu) {
                                for idx in 0..nn {
                                    k_out[idx] += k_gpu[idx];
                                }
                                return;
                            }
                        }
                    }
                    self.gpu_fallback_invocations.fetch_add(1, Ordering::Relaxed);
                } else {
                    self.gpu_fallback_invocations.fetch_add(1, Ordering::Relaxed);
                }
            } else if gpu_limit < fixed_bytes.saturating_add(per_q_bytes) {
                self.gpu_fallback_invocations.fetch_add(1, Ordering::Relaxed);
            }
        } else if self.use_gpu && !calchem_cuda::is_cuda_available() {
            self.gpu_fallback_invocations.fetch_add(1, Ordering::Relaxed);
        }

        // CPU BLAS-3 Q-chunked fallback
        let q_blk = 32usize.min(self.n_aux_eff).max(1);
        let mut b_chunk = vec![0.0f64; q_blk * nn];
        let mut x_chunk = vec![0.0f64; q_blk * n * n_f];
        let mut k_q = vec![0.0f64; nn];
        let mut q0 = 0usize;
        while q0 < self.n_aux_eff {
            let q_len = (self.n_aux_eff - q0).min(q_blk);
            self.unpack_b_chunk(q0, q_len, &mut b_chunk);
            calchem_tensor::gemm_nn_into(
                q_len * n,
                n_f,
                n,
                &b_chunk[..q_len * nn],
                f_mat,
                &mut x_chunk[..q_len * n * n_f],
            );
            for q_loc in 0..q_len {
                let x_q = &x_chunk[q_loc * n * n_f..(q_loc + 1) * n * n_f];
                calchem_tensor::gemm_nt_into(n, n, n_f, x_q, x_q, &mut k_q);
                for idx in 0..nn {
                    k_out[idx] += sign * k_q[idx];
                }
            }
            q0 += q_len;
        }
    }

    /// Evaluates exact DF exchange `K[P]` from an arbitrary symmetric AO density matrix `P`
    /// by spectral factorization `P = F_+ F_+^T - F_- F_-^T` (`rank <= ~2 * N_occ`),
    /// achieving `O(N_occ N^2 N_aux)` scaling for RHF, UHF, SAD, and damped densities alike.
    pub fn build_k_from_density(&self, p: &Matrix2D) -> Matrix2D {
        let n = self.n_ao;
        let mut k_out = vec![0.0f64; n * n];
        if self.width == 0 || self.n_aux_eff == 0 {
            return Matrix2D { rows: n, cols: n, data: k_out };
        }
        if let Ok(eig) = calchem_tensor::eigh_symmetric(p) {
            let mut pos_modes = Vec::new();
            let mut neg_modes = Vec::new();
            for (k, &lam) in eig.eigenvalues.iter().enumerate() {
                if lam > 1e-12 {
                    pos_modes.push((k, lam.sqrt()));
                } else if lam < -1e-12 {
                    neg_modes.push((k, (-lam).sqrt()));
                }
            }
            if !pos_modes.is_empty() {
                let n_pos = pos_modes.len();
                let mut f_pos = vec![0.0f64; n * n_pos];
                for (c, &(k, s)) in pos_modes.iter().enumerate() {
                    for mu in 0..n {
                        f_pos[mu * n_pos + c] = eig.eigenvectors.get(mu, k) * s;
                    }
                }
                self.accum_k_from_factor(&f_pos, n_pos, 1.0, &mut k_out);
            }
            if !neg_modes.is_empty() {
                let n_neg = neg_modes.len();
                let mut f_neg = vec![0.0f64; n * n_neg];
                for (c, &(k, s)) in neg_modes.iter().enumerate() {
                    for mu in 0..n {
                        f_neg[mu * n_neg + c] = eig.eigenvectors.get(mu, k) * s;
                    }
                }
                self.accum_k_from_factor(&f_neg, n_neg, -1.0, &mut k_out);
            }
        } else {
            // Ultra-rare eigendecomposition failure fallback: direct O(N^3 N_aux) per Q
            let nn = n * n;
            let q_blk = 16usize.min(self.n_aux_eff).max(1);
            let mut b_chunk = vec![0.0f64; q_blk * nn];
            let mut bp = vec![0.0f64; nn];
            let mut k_q = vec![0.0f64; nn];
            let mut q0 = 0usize;
            while q0 < self.n_aux_eff {
                let q_len = (self.n_aux_eff - q0).min(q_blk);
                self.unpack_b_chunk(q0, q_len, &mut b_chunk);
                for q_loc in 0..q_len {
                    let b_q = &b_chunk[q_loc * nn..(q_loc + 1) * nn];
                    calchem_tensor::gemm_nn_into(n, n, n, b_q, &p.data, &mut bp);
                    calchem_tensor::gemm_nt_into(n, n, n, &bp, b_q, &mut k_q);
                    for idx in 0..nn {
                        k_out[idx] += k_q[idx];
                    }
                }
                q0 += q_len;
            }
        }
        // Symmetrize numerically
        for i in 0..n {
            for j in (i + 1)..n {
                let avg = 0.5 * (k_out[i * n + j] + k_out[j * n + i]);
                k_out[i * n + j] = avg;
                k_out[j * n + i] = avg;
            }
        }
        Matrix2D { rows: n, cols: n, data: k_out }
    }

    /// Evaluates `K[occ_scale * C_occ * C_occ^T]` directly from occupied MO coefficients
    /// `c_occ` (row-major `(n_ao, n_occ)`), avoiding any eigendecomposition.
    pub fn build_k_from_c_occ(&self, c_occ: &[f64], n_occ: usize, occ_scale: f64) -> Matrix2D {
        let n = self.n_ao;
        let mut k_out = vec![0.0f64; n * n];
        if n_occ == 0 || occ_scale == 0.0 {
            return Matrix2D { rows: n, cols: n, data: k_out };
        }
        self.accum_k_from_factor(c_occ, n_occ, occ_scale, &mut k_out);
        for i in 0..n {
            for j in (i + 1)..n {
                let avg = 0.5 * (k_out[i * n + j] + k_out[j * n + i]);
                k_out[i * n + j] = avg;
                k_out[j * n + i] = avg;
            }
        }
        Matrix2D { rows: n, cols: n, data: k_out }
    }

    /// Returns `(n_aux_eff, width)` dimensions of the packed decomposed 3-center tensor `b_packed`.
    pub fn b_packed_dims(&self) -> (usize, usize) {
        (self.n_aux_eff, self.width)
    }

    /// Recovers a chunk of raw spherical 3-center AO integrals `(P_sph | mu nu)` of shape
    /// `(p_len, n_ao * n_ao)` from the already-computed `b_packed = V_sph^{-1/2} (P_sph | mu nu)`
    /// by multiplying on the left by `v_half_chunk` (`(p_len, n_aux_eff)`), avoiding 3-center
    /// integral recomputation in DLPNO.
    pub fn recover_raw_p_chunk_ao(
        &self,
        v_half_chunk: &[f64],
        p_len: usize,
        out_ao_ao: &mut [f64],
        gpu_k: &AtomicUsize,
        gpu_fb: &AtomicUsize,
    ) -> Result<(), CalcError> {
        let n = self.n_ao;
        let nn = n * n;
        let n_aux = self.n_aux_eff;
        let width = self.width;
        if p_len == 0 {
            return Ok(());
        }
        if v_half_chunk.len() != p_len * n_aux {
            return Err(CalcError::LinearAlgebra(
                "recover_raw_p_chunk_ao: v_half_chunk length mismatch".into(),
            ));
        }
        if out_ao_ao.len() < p_len * nn {
            return Err(CalcError::LinearAlgebra(
                "recover_raw_p_chunk_ao: out_ao_ao buffer too small".into(),
            ));
        }
        out_ao_ao[..p_len * nn].fill(0.0);
        if n_aux == 0 || width == 0 {
            return Ok(());
        }

        let mut raw_packed = vec![0.0f64; p_len * width];
        let mut done_gpu = false;
        if self.use_gpu
            && p_len.saturating_mul(width).saturating_mul(n_aux) >= 64 * 64 * 64
        {
            if calchem_cuda::is_cuda_available() {
                match calchem_cuda::linalg::cublas_dgemm_row_major(
                    p_len,
                    width,
                    n_aux,
                    1.0,
                    v_half_chunk,
                    false,
                    &self.b_packed,
                    false,
                    0.0,
                    &mut raw_packed,
                ) {
                    Ok(true) => {
                        gpu_k.fetch_add(1, Ordering::Relaxed);
                        done_gpu = true;
                    }
                    Ok(false) | Err(_) => {
                        gpu_fb.fetch_add(1, Ordering::Relaxed);
                    }
                }
            } else {
                gpu_fb.fetch_add(1, Ordering::Relaxed);
            }
        }
        if !done_gpu {
            gemm_nn_into(p_len, width, n_aux, v_half_chunk, &self.b_packed, &mut raw_packed);
        }

        let pairs = &self.packed_pairs;
        out_ao_ao[..p_len * nn]
            .par_chunks_mut(nn)
            .enumerate()
            .for_each(|(p_loc, dst)| {
                let src = &raw_packed[p_loc * width..(p_loc + 1) * width];
                for (c, &(uv, vu)) in pairs.iter().enumerate() {
                    let val = src[c];
                    dst[uv] = val;
                    dst[vu] = val;
                }
            });

        Ok(())
    }

    /// Transforms the already-decomposed 3-center tensor `B_{Q, mu nu}` into MO space
    /// `B[i_left, a_right, Q]` of shape `(n_left, n_right, n_aux_eff)` (row-major),
    /// eliminating all 3-center integral recomputation in `RI-MP2` and `RI-CCSD(T)`!
    pub fn transform_mo_block(
        &self,
        c_left: &[f64],  // (n_ao, n_left) row-major
        n_left: usize,
        c_right: &[f64], // (n_ao, n_right) row-major
        n_right: usize,
        gpu_k: &AtomicUsize,
        gpu_fb: &AtomicUsize,
    ) -> Result<Vec<f64>, CalcError> {
        let n = self.n_ao;
        let nn = n * n;
        let n_aux = self.n_aux_eff;
        let mut out = vec![0.0f64; n_left * n_right * n_aux];
        if n_left == 0 || n_right == 0 || n_aux == 0 || self.width == 0 {
            return Ok(out);
        }

        let gpu_avail = self.use_gpu && calchem_cuda::is_cuda_available();
        let mut done_gpu = false;
        if gpu_avail && (n * n_left).saturating_mul(n_right) >= 32 * 32 * 16 {
            if let Some(ref d_b_full) = self.d_b_full {
                let gpu_limit = calchem_cuda::resolve_gpu_memory_limit();
                let res_bytes = n_aux.saturating_mul(nn).saturating_mul(8);
                let fixed_bytes = (n * n_left + n * n_right).saturating_mul(8);
                let per_q_bytes = (n * n_left + n_left * n_right).saturating_mul(8).max(8);
                let avail_q = gpu_limit
                    .saturating_sub(res_bytes.saturating_add(fixed_bytes).saturating_add(128usize << 20))
                    .min(512usize << 20);
                let q_blk = (avail_q / per_q_bytes).min(n_aux).min(128);
                if q_blk >= 1 {
                    if let (Some(d_cl), Some(d_cr), Some(d_x), Some(d_y)) = (
                        calchem_cuda::linalg::GpuBuf::upload_f64(c_left),
                        calchem_cuda::linalg::GpuBuf::upload_f64(c_right),
                        calchem_cuda::linalg::GpuBuf::alloc_f64(q_blk * n * n_left),
                        calchem_cuda::linalg::GpuBuf::alloc_f64(q_blk * n_left * n_right),
                    ) {
                        let mut y_chunk = vec![0.0f64; q_blk * n_left * n_right];
                        let mut ok = true;
                        let mut q0 = 0usize;
                        while q0 < n_aux {
                            let q_len = (n_aux - q0).min(q_blk);
                            let r1 = calchem_cuda::linalg::cublas_dgemm_dev(
                                q_len * n, n_left, n, 1.0, d_b_full, q0 * nn, false,
                                &d_cl, 0, false, 0.0, &d_x, 0,
                            );
                            if !matches!(r1, Ok(true)) {
                                ok = false;
                                break;
                            }
                            let r2 = calchem_cuda::linalg::cublas_dgemm_strided_batched_dev(
                                n_left, n_right, n, 1.0, &d_x, 0, n_left, (n * n_left) as i64, true,
                                &d_cr, 0, n_right, 0, false, 0.0, &d_y, 0, n_right, (n_left * n_right) as i64,
                                q_len,
                            );
                            if !matches!(r2, Ok(true)) || !d_y.download_slice(0, &mut y_chunk[..q_len * n_left * n_right]) {
                                ok = false;
                                break;
                            }
                            gpu_k.fetch_add(2, Ordering::Relaxed);
                            for q_loc in 0..q_len {
                                let q = q0 + q_loc;
                                let y_q = &y_chunk[q_loc * n_left * n_right..(q_loc + 1) * n_left * n_right];
                                for ia in 0..n_left * n_right {
                                    out[ia * n_aux + q] = y_q[ia];
                                }
                            }
                            q0 += q_len;
                        }
                        if ok {
                            done_gpu = true;
                        }
                    }
                }
            }
        }
        if !done_gpu && gpu_avail && (n * n_left).saturating_mul(n_right) >= 32 * 32 * 16 {
            let gpu_limit = calchem_cuda::resolve_gpu_memory_limit();
            let fixed_bytes = (n * n_left + n * n_right).saturating_mul(8);
            let per_q_bytes = (nn + 2 * n * n_left + n_left * n_right).saturating_mul(8).max(8);
            let avail_q = gpu_limit
                .saturating_sub(fixed_bytes.saturating_add(128usize << 20))
                .min(512usize << 20);
            let q_blk = (avail_q / per_q_bytes).min(n_aux).min(64);
            if q_blk >= 1
                && gpu_limit >= fixed_bytes.saturating_add(per_q_bytes.saturating_mul(q_blk))
            {
                if let (Some(d_b), Some(d_cl), Some(d_cr), Some(d_x), Some(d_y)) = (
                    calchem_cuda::linalg::GpuBuf::alloc_f64(q_blk * nn),
                    calchem_cuda::linalg::GpuBuf::upload_f64(c_left),
                    calchem_cuda::linalg::GpuBuf::upload_f64(c_right),
                    calchem_cuda::linalg::GpuBuf::alloc_f64(q_blk * n * n_left),
                    calchem_cuda::linalg::GpuBuf::alloc_f64(q_blk * n_left * n_right),
                ) {
                    let mut b_chunk = vec![0.0f64; q_blk * nn];
                    let mut y_chunk = vec![0.0f64; q_blk * n_left * n_right];
                    let mut ok = true;
                    let mut q0 = 0usize;
                    while q0 < n_aux {
                        let q_len = (n_aux - q0).min(q_blk);
                        self.unpack_b_chunk(q0, q_len, &mut b_chunk);
                        if !d_b.upload_slice(0, &b_chunk[..q_len * nn]) {
                            ok = false;
                            break;
                        }
                        // X[q_len * n, n_left] = B[q_len * n, n] * C_left[n, n_left]
                        let r1 = calchem_cuda::linalg::cublas_dgemm_dev(
                            q_len * n,
                            n_left,
                            n,
                            1.0,
                            &d_b,
                            0,
                            false,
                            &d_cl,
                            0,
                            false,
                            0.0,
                            &d_x,
                            0,
                        );
                        if !matches!(r1, Ok(true)) {
                            ok = false;
                            break;
                        }
                        gpu_k.fetch_add(1, Ordering::Relaxed);
                        // Batched Y_q[n_left, n_right] = X_q^T[n_left, n] * C_right[n, n_right] in 1 cuBLAS call!
                        let r2 = calchem_cuda::linalg::cublas_dgemm_strided_batched_dev(
                            n_left,
                            n_right,
                            n,
                            1.0,
                            &d_x,
                            0,
                            n_left,
                            (n * n_left) as i64,
                            true,
                            &d_cr,
                            0,
                            n_right,
                            0,
                            false,
                            0.0,
                            &d_y,
                            0,
                            n_right,
                            (n_left * n_right) as i64,
                            q_len,
                        );
                        if !matches!(r2, Ok(true)) {
                            ok = false;
                            break;
                        }
                        gpu_k.fetch_add(1, Ordering::Relaxed);
                        if !d_y.download_slice(0, &mut y_chunk[..q_len * n_left * n_right]) {
                            ok = false;
                            break;
                        }
                        for q_loc in 0..q_len {
                            let q = q0 + q_loc;
                            let y_q = &y_chunk[q_loc * n_left * n_right..(q_loc + 1) * n_left * n_right];
                            for ia in 0..n_left * n_right {
                                out[ia * n_aux + q] = y_q[ia];
                            }
                        }
                        q0 += q_len;
                    }
                    if ok {
                        done_gpu = true;
                    } else {
                        gpu_fb.fetch_add(1, Ordering::Relaxed);
                    }
                } else {
                    gpu_fb.fetch_add(1, Ordering::Relaxed);
                }
            } else if gpu_limit < fixed_bytes.saturating_add(per_q_bytes) {
                gpu_fb.fetch_add(1, Ordering::Relaxed);
            }
        } else if self.use_gpu && !calchem_cuda::is_cuda_available() {
            gpu_fb.fetch_add(1, Ordering::Relaxed);
        }

        if !done_gpu {
            let q_blk = 32usize.min(n_aux).max(1);
            let mut b_chunk = vec![0.0f64; q_blk * nn];
            let mut x_chunk = vec![0.0f64; q_blk * n * n_left];
            let mut x_t = vec![0.0f64; n_left * n];
            let mut y_q = vec![0.0f64; n_left * n_right];
            let mut q0 = 0usize;
            while q0 < n_aux {
                let q_len = (n_aux - q0).min(q_blk);
                self.unpack_b_chunk(q0, q_len, &mut b_chunk);
                calchem_tensor::gemm_nn_into(
                    q_len * n,
                    n_left,
                    n,
                    &b_chunk[..q_len * nn],
                    c_left,
                    &mut x_chunk[..q_len * n * n_left],
                );
                for q_loc in 0..q_len {
                    let x_q = &x_chunk[q_loc * n * n_left..(q_loc + 1) * n * n_left];
                    for mu in 0..n {
                        for i in 0..n_left {
                            x_t[i * n + mu] = x_q[mu * n_left + i];
                        }
                    }
                    calchem_tensor::gemm_nn_into(n_left, n_right, n, &x_t, c_right, &mut y_q);
                    let q = q0 + q_loc;
                    for ia in 0..n_left * n_right {
                        out[ia * n_aux + q] = y_q[ia];
                    }
                }
                q0 += q_len;
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use calchem_model::Atom;
    use calchem_tensor::eigh_sym;

    #[test]
    fn packed_coulomb_matches_dense_for_mixed_shells() {
        let mol = Molecule::new(vec![
            Atom::from_bohr("O",[0.0;3]).unwrap(),
            Atom::from_bohr("H",[1.4,0.1,0.0]).unwrap(),
            Atom::from_bohr("H",[0.0,1.4,0.1]).unwrap(),
        ],0,1);
        let basis = BasisSet::from_name("6-31g(d)",&mol).unwrap();
        let n = basis.n_ao;
        let dense = RiJEngine::with_cache_limit(&mol,&basis,usize::MAX).unwrap();
        let mut packed = RiJEngine::with_cache_limit(&mol,&basis,dense.aux_basis.n_aux*n*(n+1)*4).unwrap();
        assert!(packed.packed_b.is_some());
        let mut density=Matrix2D::identity(n);
        density.set(0,2,0.12);
        density.set(2,0,-0.02);
        let expected=dense.build_coulomb(&basis,&density);
        for gpu in [false,true] {
            packed.use_gpu=gpu;
            let actual=packed.build_coulomb(&basis,&density);
            let error=actual.data.iter().zip(&expected.data).fold(0.0_f64,|a,(x,y)| a.max((x-y).abs()));
            assert!(error<1e-9,"packed J error {error}");
        }
    }

    #[test]
    fn test_2center_metric_positivity_and_symmetry() {
        let mol = Molecule::new(
            vec![
                Atom::from_bohr("H", [0.0, 0.0, 0.0]).unwrap(),
                Atom::from_bohr("H", [0.0, 0.0, 1.4]).unwrap(),
            ],
            0,
            1,
        );
        let bs = BasisSet::from_name("sto-3g", &mol).unwrap();
        let aux = AuxiliaryBasisSet::build_auto_jfit(&mol, &bs);
        assert!(aux.n_aux > 0);

        let v = compute_2center_coulomb_metric(&aux);
        assert_eq!(v.rows, aux.n_aux);
        assert_eq!(v.cols, aux.n_aux);

        // Check symmetry V_PQ == V_QP
        for i in 0..v.rows {
            for j in 0..v.cols {
                assert!((v.get(i, j) - v.get(j, i)).abs() < 1e-12);
            }
        }

        // Check positive-definiteness: all eigenvalues > 0
        let (evals, _) = eigh_sym(&v, 200, 1e-14).unwrap();
        for &ev in &evals {
            assert!(ev > 1e-12, "Metric eigenvalue must be positive: {ev}");
        }
    }

    #[test]
    fn test_ri_j_coulomb_matrix_matches_exact_four_center_on_water() {
        let mol = Molecule::new(
            vec![
                Atom::from_bohr("O", [0.0, 0.0, 0.0]).unwrap(),
                Atom::from_bohr("H", [0.0, 1.432, 0.0]).unwrap(),
                Atom::from_bohr("H", [1.112, -0.716, 0.0]).unwrap(),
            ],
            0,
            1,
        );
        let bs = BasisSet::from_name("sto-3g", &mol).unwrap();
        let n_ao = bs.n_ao;

        // Arbitrary symmetric positive test density matrix
        let mut d = Matrix2D::zeros(n_ao, n_ao);
        for i in 0..n_ao {
            d.set(i, i, 1.5 / (i + 1) as f64);
            for j in 0..i {
                let v = 0.1 / ((i + j + 1) as f64);
                d.set(i, j, v);
                d.set(j, i, v);
            }
        }

        // Build RI-J Coulomb
        let rij = RiJEngine::new(&mol, &bs).unwrap();
        let j_ri = rij.build_coulomb(&bs, &d);

        // Build Exact 4-center Coulomb
        let direct_eng = crate::direct_fock::DirectFockEngine::new(&bs, 0.0);
        let j_exact_vec = direct_eng.build_rks(&bs, &d.data, 0.0, 0.0);

        // RI Coulomb should approximate exact Coulomb within density fitting accuracy (< 1e-3 a.u. for minimal STO-3G)
        let mut max_diff = 0.0;
        for i in 0..n_ao {
            for j in 0..n_ao {
                let diff = (j_ri.get(i, j) - j_exact_vec[i * n_ao + j]).abs();
                if diff > max_diff {
                    max_diff = diff;
                }
            }
        }

        assert!(
            max_diff < 5e-3,
            "RI-J Coulomb max diff vs exact 4-center should be < 5e-3, got {max_diff:.3e}"
        );
    }

    #[test]
    fn test_gpu_eri3c_matches_cpu_to_machine_precision() {
        let _gpu_guard = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if !calchem_cuda::is_cuda_available() {
            return;
        }
        let mol = Molecule::new(
            vec![
                Atom::from_bohr("S", [0.0, 0.0, 0.0]).unwrap(),
                Atom::from_bohr("C", [3.2, 0.1, -0.2]).unwrap(),
                Atom::from_bohr("F", [5.6, 0.4, 0.3]).unwrap(),
                Atom::from_bohr("H", [3.1, -1.9, 0.5]).unwrap(),
            ],
            0,
            1,
        );
        let bs = BasisSet::from_name("sto-3g", &mol).unwrap();
        // Force packed path via small cache_limit that still fits this molecule
        let cpu = RiJEngine::with_cache_limit_gpu(&mol, &bs, 4usize << 30, false).unwrap();
        // Build packed CPU vs GPU explicitly by calling GPU kernel on the same packed layout
        let aux_basis = &cpu.aux_basis;
        let n_aux = aux_basis.n_aux;
        let n_ao = bs.n_ao;
        let primary_bounds = shell_pair_bounds(&bs);
        let n_sh = bs.shells.len();
        let max_b = cpu.aux_diag_bounds.iter().copied().fold(0.0_f64, f64::max);

        let mut sig_ij = Vec::new();
        let mut col_off = 0usize;
        for (i, a) in bs.shells.iter().enumerate() {
            for (j, b) in bs.shells[..=i].iter().enumerate() {
                let q_ij = primary_bounds[i * n_sh + j];
                if max_b * q_ij < 1e-12 { continue; }
                let pps = precompute_prim_pairs_3c(a, b);
                if pps.is_empty() { continue; }
                let n_cols = if i == j {
                    a.n_functions() * (a.n_functions() + 1) / 2
                } else {
                    a.n_functions() * b.n_functions()
                };
                sig_ij.push((i, j, q_ij, col_off, pps));
                col_off += n_cols;
            }
        }
        let width = col_off;

        // CPU reference packed tensor
        let mut cpu_b = vec![0.0f64; n_aux * width];
        let mut blk = Vec::new();
        let mut vrr = Vec::new();
        for (p_idx, p_sh) in aux_basis.shells.iter().enumerate() {
            let np = p_sh.n_functions();
            let pb = cpu.aux_diag_bounds[p_idx];
            for &(i, j, q_ij, off, ref pps) in &sig_ij {
                if pb * q_ij < 1e-12 { continue; }
                let (a, b) = (&bs.shells[i], &bs.shells[j]);
                let (ni, nj) = (a.n_functions(), b.n_functions());
                shell_3center_block_precomputed(p_sh, a, b, pps, &mut blk, &mut vrr);
                for pf in 0..np {
                    let row = (p_sh.ao_offset + pf) * width + off;
                    let p_blk = pf * ni * nj;
                    if i == j {
                        let mut pos = 0;
                        for mu in 0..ni {
                            for nu in 0..=mu {
                                cpu_b[row + pos] = blk[p_blk + mu * nj + nu];
                                pos += 1;
                            }
                        }
                    } else {
                        cpu_b[row..row + ni * nj].copy_from_slice(&blk[p_blk..p_blk + ni * nj]);
                    }
                }
            }
        }

        // GPU packed tensor
        let mut gpu_aux_sh = Vec::new();
        let mut gpu_aux_pr = Vec::new();
        for (p_idx, p_sh) in aux_basis.shells.iter().enumerate() {
            let prim_start = gpu_aux_pr.len() as i32;
            let comps = p_sh.components();
            for (pp_i, &gp) in p_sh.exponents.iter().enumerate() {
                let c_base = p_sh.coeffs[pp_i];
                let mut cp_norm = [0.0f64; 15];
                for (pf, &lmn) in comps.iter().enumerate() {
                    cp_norm[pf] = c_base * primitive_norm(gp, lmn);
                }
                gpu_aux_pr.push(calchem_cuda::AuxPrimGpu { gamma_p: gp, cp_norm });
            }
            gpu_aux_sh.push(calchem_cuda::AuxShellGpu {
                center: p_sh.center,
                bound: cpu.aux_diag_bounds[p_idx],
                lp: p_sh.shell_type.angular_momentum() as i32,
                ao_offset: p_sh.ao_offset as i32,
                prim_start,
                n_prims: p_sh.exponents.len() as i32,
            });
        }
        let mut gpu_sp = Vec::new();
        let mut gpu_pp = Vec::new();
        for &(i, j, q_ij, off, ref pps) in &sig_ij {
            let prim_start = gpu_pp.len() as i32;
            let ni = bs.shells[i].n_functions();
            let nj = bs.shells[j].n_functions();
            for pp in pps {
                let mut ci_norm = [0.0f64; 10];
                ci_norm[..ni].copy_from_slice(&pp.ci_norm[..ni]);
                let mut cj_norm = [0.0f64; 10];
                cj_norm[..nj].copy_from_slice(&pp.cj_norm[..nj]);
                gpu_pp.push(calchem_cuda::PrimPair3CGpu {
                    q: pp.q,
                    p_center: pp.p_center,
                    qc: pp.qc,
                    qd: pp.qd,
                    two_pi25_kab_over_q: pp.two_pi25_kab_over_q,
                    ci_norm,
                    cj_norm,
                });
            }
            gpu_sp.push(calchem_cuda::ShellPair3CGpu {
                q_ij,
                li: bs.shells[i].shell_type.angular_momentum() as i32,
                lj: bs.shells[j].shell_type.angular_momentum() as i32,
                same_shell: if i == j { 1 } else { 0 },
                col_offset: off as i32,
                prim_start,
                n_prims: pps.len() as i32,
            });
        }

        let gpu_tensor = calchem_cuda::ResidentRijTensor::build_eri3c_gpu(
            &gpu_aux_sh, &gpu_aux_pr, &gpu_sp, &gpu_pp, n_aux, width,
        ).expect("GPU 3-center ERI builder should succeed on CUDA device");
        let gpu_b = gpu_tensor.as_slice();
        let _ = n_ao;

        let mut max_err = 0.0f64;
        let mut worst = (0usize, 0usize, 0.0f64, 0.0f64);
        for p in 0..n_aux {
            for c in 0..width {
                let idx = p * width + c;
                let err = (gpu_b[idx] - cpu_b[idx]).abs();
                if err > max_err {
                    max_err = err;
                    worst = (p, c, gpu_b[idx], cpu_b[idx]);
                }
            }
        }
        assert!(
            max_err < 1e-12,
            "GPU vs CPU 3-center ERI mismatch: max_err={max_err:.3e} at (p={}, c={}) gpu={:.12e} cpu={:.12e}",
            worst.0, worst.1, worst.2, worst.3
        );
    }

    #[test]
    fn test_gpu_eri3c_d_orbitals_matches_cpu_to_machine_precision() {
        let _gpu_guard = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if !calchem_cuda::is_cuda_available() {
            return;
        }
        let mol = Molecule::new(
            vec![
                Atom::from_bohr("S", [0.0, 0.0, 0.0]).unwrap(),
                Atom::from_bohr("C", [3.2, 0.1, -0.2]).unwrap(),
                Atom::from_bohr("F", [5.6, 0.4, 0.3]).unwrap(),
                Atom::from_bohr("H", [3.1, -1.9, 0.5]).unwrap(),
            ],
            0,
            1,
        );
        let bs = BasisSet::from_name("6-31g(d)", &mol).unwrap();
        // Verify primary basis contains D-shells
        assert!(bs.shells.iter().any(|s| s.shell_type.angular_momentum() == 2));

        let aux_l2 = AuxiliaryBasisSet::build_auto_jfit_with_max_l(&mol, &bs, 2);
        let cpu = RiJEngine::with_auxiliary_basis(&bs, aux_l2).unwrap();
        let aux_basis = &cpu.aux_basis;
        let n_aux = aux_basis.n_aux;
        let n_ao = bs.n_ao;
        let primary_bounds = shell_pair_bounds(&bs);
        let n_sh = bs.shells.len();
        let max_b = cpu.aux_diag_bounds.iter().copied().fold(0.0_f64, f64::max);

        let mut sig_ij = Vec::new();
        let mut col_off = 0usize;
        for (i, a) in bs.shells.iter().enumerate() {
            for (j, b) in bs.shells[..=i].iter().enumerate() {
                let q_ij = primary_bounds[i * n_sh + j];
                if max_b * q_ij < 1e-12 { continue; }
                let pps = precompute_prim_pairs_3c(a, b);
                if pps.is_empty() { continue; }
                let n_cols = if i == j {
                    a.n_functions() * (a.n_functions() + 1) / 2
                } else {
                    a.n_functions() * b.n_functions()
                };
                sig_ij.push((i, j, q_ij, col_off, pps));
                col_off += n_cols;
            }
        }
        let width = col_off;

        // CPU reference packed tensor
        let mut cpu_b = vec![0.0f64; n_aux * width];
        let mut blk = Vec::new();
        let mut vrr = Vec::new();
        for (p_idx, p_sh) in aux_basis.shells.iter().enumerate() {
            let np = p_sh.n_functions();
            let pb = cpu.aux_diag_bounds[p_idx];
            for &(i, j, q_ij, off, ref pps) in &sig_ij {
                if pb * q_ij < 1e-12 { continue; }
                let (a, b) = (&bs.shells[i], &bs.shells[j]);
                let (ni, nj) = (a.n_functions(), b.n_functions());
                shell_3center_block_precomputed(p_sh, a, b, pps, &mut blk, &mut vrr);
                for pf in 0..np {
                    let row = (p_sh.ao_offset + pf) * width + off;
                    let p_blk = pf * ni * nj;
                    if i == j {
                        let mut pos = 0;
                        for mu in 0..ni {
                            for nu in 0..=mu {
                                cpu_b[row + pos] = blk[p_blk + mu * nj + nu];
                                pos += 1;
                            }
                        }
                    } else {
                        cpu_b[row..row + ni * nj].copy_from_slice(&blk[p_blk..p_blk + ni * nj]);
                    }
                }
            }
        }

        // GPU packed tensor
        let mut gpu_aux_sh = Vec::new();
        let mut gpu_aux_pr = Vec::new();
        for (p_idx, p_sh) in aux_basis.shells.iter().enumerate() {
            let prim_start = gpu_aux_pr.len() as i32;
            let comps = p_sh.components();
            for (pp_i, &gp) in p_sh.exponents.iter().enumerate() {
                let c_base = p_sh.coeffs[pp_i];
                let mut cp_norm = [0.0f64; 15];
                for (pf, &lmn) in comps.iter().enumerate() {
                    cp_norm[pf] = c_base * primitive_norm(gp, lmn);
                }
                gpu_aux_pr.push(calchem_cuda::AuxPrimGpu { gamma_p: gp, cp_norm });
            }
            gpu_aux_sh.push(calchem_cuda::AuxShellGpu {
                center: p_sh.center,
                bound: cpu.aux_diag_bounds[p_idx],
                lp: p_sh.shell_type.angular_momentum() as i32,
                ao_offset: p_sh.ao_offset as i32,
                prim_start,
                n_prims: p_sh.exponents.len() as i32,
            });
        }
        let mut gpu_sp = Vec::new();
        let mut gpu_pp = Vec::new();
        for &(i, j, q_ij, off, ref pps) in &sig_ij {
            let prim_start = gpu_pp.len() as i32;
            let ni = bs.shells[i].n_functions();
            let nj = bs.shells[j].n_functions();
            for pp in pps {
                let mut ci_norm = [0.0f64; 10];
                ci_norm[..ni].copy_from_slice(&pp.ci_norm[..ni]);
                let mut cj_norm = [0.0f64; 10];
                cj_norm[..nj].copy_from_slice(&pp.cj_norm[..nj]);
                gpu_pp.push(calchem_cuda::PrimPair3CGpu {
                    q: pp.q,
                    p_center: pp.p_center,
                    qc: pp.qc,
                    qd: pp.qd,
                    two_pi25_kab_over_q: pp.two_pi25_kab_over_q,
                    ci_norm,
                    cj_norm,
                });
            }
            gpu_sp.push(calchem_cuda::ShellPair3CGpu {
                q_ij,
                li: bs.shells[i].shell_type.angular_momentum() as i32,
                lj: bs.shells[j].shell_type.angular_momentum() as i32,
                same_shell: if i == j { 1 } else { 0 },
                col_offset: off as i32,
                prim_start,
                n_prims: pps.len() as i32,
            });
        }

        let gpu_tensor = calchem_cuda::ResidentRijTensor::build_eri3c_gpu(
            &gpu_aux_sh, &gpu_aux_pr, &gpu_sp, &gpu_pp, n_aux, width,
        ).expect("GPU 3-center ERI builder should succeed for D orbitals on CUDA device");
        let gpu_b = gpu_tensor.as_slice();
        let _ = n_ao;

        let mut max_err = 0.0f64;
        let mut worst = (0usize, 0usize, 0.0f64, 0.0f64);
        for p in 0..n_aux {
            for c in 0..width {
                let idx = p * width + c;
                let err = (gpu_b[idx] - cpu_b[idx]).abs();
                if err > max_err {
                    max_err = err;
                    worst = (p, c, gpu_b[idx], cpu_b[idx]);
                }
            }
        }
        println!("[test_gpu_eri3c_d_orbitals] width={width} n_aux={n_aux} max_err={max_err:.3e}");
        assert!(
            max_err < 1e-11,
            "GPU vs CPU 3-center ERI mismatch for D orbitals: max_err={max_err:.3e} at (p={}, c={}) gpu={:.12e} cpu={:.12e}",
            worst.0, worst.1, worst.2, worst.3
        );
    }

    #[test]
    fn test_gpu_eri3c_f_shell_aux_matches_cpu_to_machine_precision() {
        let _gpu_guard = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if !calchem_cuda::is_cuda_available() {
            return;
        }
        let mol = Molecule::new(
            vec![
                Atom::from_bohr("S", [0.0, 0.0, 0.0]).unwrap(),
                Atom::from_bohr("C", [3.2, 0.1, -0.2]).unwrap(),
                Atom::from_bohr("F", [5.6, 0.4, 0.3]).unwrap(),
                Atom::from_bohr("H", [3.1, -1.9, 0.5]).unwrap(),
            ],
            0,
            1,
        );
        let bs = BasisSet::from_name("6-31g(d)", &mol).unwrap();
        for choice in [
            calchem_model::JFitBasis::Auto,
            calchem_model::JFitBasis::Def2UpToF,
        ] {
            let cpu = RiJEngine::with_basis(&mol, &bs, false, choice).unwrap();
            let aux_basis = &cpu.aux_basis;
            assert!(
                aux_basis.shells.iter().any(|s| s.shell_type.angular_momentum() == 3),
                "Expected aux F-shell (L=3) under {choice:?}"
            );
            let n_aux = aux_basis.n_aux;
            let primary_bounds = shell_pair_bounds(&bs);
            let n_sh = bs.shells.len();
            let max_b = cpu.aux_diag_bounds.iter().copied().fold(0.0_f64, f64::max);

            let mut sig_ij = Vec::new();
            let mut col_off = 0usize;
            for (i, a) in bs.shells.iter().enumerate() {
                for (j, b) in bs.shells[..=i].iter().enumerate() {
                    let q_ij = primary_bounds[i * n_sh + j];
                    if max_b * q_ij < 1e-12 { continue; }
                    let pps = precompute_prim_pairs_3c(a, b);
                    if pps.is_empty() { continue; }
                    let n_cols = if i == j {
                        a.n_functions() * (a.n_functions() + 1) / 2
                    } else {
                        a.n_functions() * b.n_functions()
                    };
                    sig_ij.push((i, j, q_ij, col_off, pps));
                    col_off += n_cols;
                }
            }
            let width = col_off;
            let mut cpu_b = vec![0.0f64; n_aux * width];
            let mut blk = Vec::new();
            let mut vrr = Vec::new();
            for (p_idx, p_sh) in aux_basis.shells.iter().enumerate() {
                let np = p_sh.n_functions();
                let pb = cpu.aux_diag_bounds[p_idx];
                for &(i, j, q_ij, off, ref pps) in &sig_ij {
                    if pb * q_ij < 1e-12 { continue; }
                    let (a, b) = (&bs.shells[i], &bs.shells[j]);
                    let (ni, nj) = (a.n_functions(), b.n_functions());
                    shell_3center_block_precomputed(p_sh, a, b, pps, &mut blk, &mut vrr);
                    for pf in 0..np {
                        let row = (p_sh.ao_offset + pf) * width + off;
                        let p_blk = pf * ni * nj;
                        if i == j {
                            let mut pos = 0;
                            for mu in 0..ni {
                                for nu in 0..=mu {
                                    cpu_b[row + pos] = blk[p_blk + mu * nj + nu];
                                    pos += 1;
                                }
                            }
                        } else {
                            cpu_b[row..row + ni * nj].copy_from_slice(&blk[p_blk..p_blk + ni * nj]);
                        }
                    }
                }
            }

            let mut gpu_aux_sh = Vec::new();
            let mut gpu_aux_pr = Vec::new();
            for (p_idx, p_sh) in aux_basis.shells.iter().enumerate() {
                let prim_start = gpu_aux_pr.len() as i32;
                let comps = p_sh.components();
                for (pp_i, &gp) in p_sh.exponents.iter().enumerate() {
                    let c_base = p_sh.coeffs[pp_i];
                    let mut cp_norm = [0.0f64; 15];
                    for (pf, &lmn) in comps.iter().enumerate() {
                        cp_norm[pf] = c_base * primitive_norm(gp, lmn);
                    }
                    gpu_aux_pr.push(calchem_cuda::AuxPrimGpu { gamma_p: gp, cp_norm });
                }
                gpu_aux_sh.push(calchem_cuda::AuxShellGpu {
                    center: p_sh.center,
                    bound: cpu.aux_diag_bounds[p_idx],
                    lp: p_sh.shell_type.angular_momentum() as i32,
                    ao_offset: p_sh.ao_offset as i32,
                    prim_start,
                    n_prims: p_sh.exponents.len() as i32,
                });
            }
            let mut gpu_sp = Vec::new();
            let mut gpu_pp = Vec::new();
            for &(i, j, q_ij, off, ref pps) in &sig_ij {
                let prim_start = gpu_pp.len() as i32;
                let ni = bs.shells[i].n_functions();
                let nj = bs.shells[j].n_functions();
                for pp in pps {
                    let mut ci_norm = [0.0f64; 10];
                    ci_norm[..ni].copy_from_slice(&pp.ci_norm[..ni]);
                    let mut cj_norm = [0.0f64; 10];
                    cj_norm[..nj].copy_from_slice(&pp.cj_norm[..nj]);
                    gpu_pp.push(calchem_cuda::PrimPair3CGpu {
                        q: pp.q,
                        p_center: pp.p_center,
                        qc: pp.qc,
                        qd: pp.qd,
                        two_pi25_kab_over_q: pp.two_pi25_kab_over_q,
                        ci_norm,
                        cj_norm,
                    });
                }
                gpu_sp.push(calchem_cuda::ShellPair3CGpu {
                    q_ij,
                    li: bs.shells[i].shell_type.angular_momentum() as i32,
                    lj: bs.shells[j].shell_type.angular_momentum() as i32,
                    same_shell: if i == j { 1 } else { 0 },
                    col_offset: off as i32,
                    prim_start,
                    n_prims: pps.len() as i32,
                });
            }
            let gpu_tensor = calchem_cuda::ResidentRijTensor::build_eri3c_gpu(
                &gpu_aux_sh, &gpu_aux_pr, &gpu_sp, &gpu_pp, n_aux, width,
            ).expect("GPU F-shell 3c ERI builder should succeed");
            let gpu_b = gpu_tensor.as_slice();
            let mut max_err = 0.0f64;
            for idx in 0..n_aux * width {
                max_err = max_err.max((gpu_b[idx] - cpu_b[idx]).abs());
            }
            assert!(
                max_err < 1e-11,
                "GPU vs CPU F-shell ({choice:?}) 3c ERI max_err={max_err:.3e} >= 1e-11"
            );
        }
    }

    #[test]
    fn test_gpu_rij_chunked_streaming_matches_dense_cpu() {
        let _gpu_guard = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if !calchem_cuda::is_cuda_available() {
            return;
        }
        let mol = Molecule::new(
            vec![
                Atom::from_bohr("S", [0.0, 0.0, 0.0]).unwrap(),
                Atom::from_bohr("C", [3.2, 0.1, -0.2]).unwrap(),
                Atom::from_bohr("F", [5.6, 0.4, 0.3]).unwrap(),
                Atom::from_bohr("H", [3.1, -1.9, 0.5]).unwrap(),
            ],
            0,
            1,
        );
        let bs = BasisSet::from_name("6-31g(d)", &mol).unwrap();
        let cpu = RiJEngine::with_cache_limit_gpu(&mol, &bs, 4usize << 30, false).unwrap();
        // Force aux-chunked GPU streaming by capping resident cache below full B size (1 MiB)
        let gpu_stream = RiJEngine::with_cache_limit_gpu(&mol, &bs, 1usize << 20, true).unwrap();
        assert!(gpu_stream.gpu_streamer.is_some(), "Expected GpuRijStreamer to activate");

        let n = bs.n_ao;
        let mut p = Matrix2D::zeros(n, n);
        for i in 0..n {
            for j in 0..=i {
                let v = 0.05 / (1.0 + ((i as f64 - j as f64).abs()));
                p.set(i, j, v);
                p.set(j, i, v);
            }
        }
        let j_cpu = cpu.build_coulomb(&bs, &p);
        let j_gpu = gpu_stream.build_coulomb(&bs, &p);
        let mut max_err = 0.0f64;
        for idx in 0..n * n {
            max_err = max_err.max((j_cpu.data[idx] - j_gpu.data[idx]).abs());
        }
        // Mixed-precision FP32/FP64 streaming (FP32 for est < 2e-2, FP64 for est >= 2e-2)
        // targets ~1e-7 J-matrix element parity while keeping SCF energy converged to ~1e-8 Eh/atom.
        assert!(max_err < 1e-7, "Chunked GPU RI-J max_err={max_err:.3e} >= 1e-7");
        let k = gpu_stream.gpu_kernel_invocations.load(Ordering::Relaxed);
        let fb = gpu_stream.gpu_fallback_invocations.load(Ordering::Relaxed);
        assert!(k > 0 && fb == 0, "Expected GPU streaming telemetry k>0 fb==0, got k={k} fb={fb}");
    }

    #[test]
    fn test_gpu_eri3c_primary_f_and_aux_g_matches_cpu() {
        let _gpu_guard = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if !calchem_cuda::is_cuda_available() {
            return;
        }
        let mol = Molecule::new(
            vec![
                Atom::from_bohr("C", [0.0, 0.0, 0.0]).unwrap(),
                Atom::from_bohr("O", [2.15, 0.1, -0.05]).unwrap(),
                Atom::from_bohr("H", [-1.1, 1.6, 0.2]).unwrap(),
            ],
            0,
            1,
        );
        // Case 1: def2-TZVP (primary L=3 f-shell, aux L=3 f-shell) resident & streaming
        let bs_tz = BasisSet::from_name("def2-tzvp", &mol).unwrap();
        assert!(bs_tz.shells.iter().any(|s| s.shell_type.angular_momentum() == 3));
        let cpu_tz = RiJEngine::with_basis(&mol, &bs_tz, false, calchem_model::JFitBasis::Def2UpToF).unwrap();
        let gpu_tz = RiJEngine::with_basis(&mol, &bs_tz, true, calchem_model::JFitBasis::Def2UpToF).unwrap();
        let gpu_tz_stream = RiJEngine::with_cache_limit_gpu(&mol, &bs_tz, 1usize << 20, true).unwrap();
        let n = bs_tz.n_ao;
        let mut p = Matrix2D::zeros(n, n);
        for i in 0..n {
            for j in 0..=i {
                let v = 0.03 / (1.0 + (i as f64 - j as f64).abs());
                p.set(i, j, v);
                p.set(j, i, v);
            }
        }
        let j_cpu = cpu_tz.build_coulomb(&bs_tz, &p);
        let j_gpu = gpu_tz.build_coulomb(&bs_tz, &p);
        let max_err_res = j_cpu.data.iter().zip(j_gpu.data.iter())
            .map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(max_err_res < 1e-11, "def2-TZVP resident GPU J max_err={max_err_res:.3e}");
        assert_eq!(gpu_tz.gpu_fallback_invocations.load(Ordering::Relaxed), 0);
        assert!(gpu_tz.gpu_kernel_invocations.load(Ordering::Relaxed) > 0);

        let cpu_auto = RiJEngine::with_cache_limit_gpu(&mol, &bs_tz, 4usize << 30, false).unwrap();
        let j_auto_cpu = cpu_auto.build_coulomb(&bs_tz, &p);
        let j_stream = gpu_tz_stream.build_coulomb(&bs_tz, &p);
        let max_err_str = j_auto_cpu.data.iter().zip(j_stream.data.iter())
            .map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(max_err_str < 5e-7, "def2-TZVP streaming GPU J max_err={max_err_str:.3e}");
        assert_eq!(gpu_tz_stream.gpu_fallback_invocations.load(Ordering::Relaxed), 0);
        assert!(gpu_tz_stream.gpu_kernel_invocations.load(Ordering::Relaxed) > 0);

        // Case 2: cc-pVTZ (primary L=3) + cc-pVTZ-rifit (aux L=4 g-shell!) raw 3c ERI exact parity
        let bs_cc = BasisSet::from_name("cc-pvtz", &mol).unwrap();
        let aux_ri = AuxiliaryBasisSet::build_def2_rifit_for_primary(&mol, &bs_cc);
        assert!(aux_ri.shells.iter().any(|s| s.shell_type.angular_momentum() == 4));
        let cpu_ri = RiJEngine::with_auxiliary_basis(&bs_cc, aux_ri.clone()).unwrap();
        let n_aux = aux_ri.n_aux;
        let primary_bounds = shell_pair_bounds(&bs_cc);
        let n_sh = bs_cc.shells.len();
        let max_b = cpu_ri.aux_diag_bounds.iter().copied().fold(0.0_f64, f64::max);
        let mut sig_ij = Vec::new();
        let mut col_off = 0usize;
        for (i, a) in bs_cc.shells.iter().enumerate() {
            for (j, b) in bs_cc.shells[..=i].iter().enumerate() {
                let q_ij = primary_bounds[i * n_sh + j];
                if max_b * q_ij < 1e-12 { continue; }
                let pps = precompute_prim_pairs_3c(a, b);
                if pps.is_empty() { continue; }
                let n_cols = if i == j { a.n_functions() * (a.n_functions() + 1) / 2 } else { a.n_functions() * b.n_functions() };
                sig_ij.push((i, j, q_ij, col_off, pps));
                col_off += n_cols;
            }
        }
        let width = col_off;
        let mut cpu_b = vec![0.0f64; n_aux * width];
        let mut blk = Vec::new();
        let mut vrr = Vec::new();
        for (p_idx, p_sh) in aux_ri.shells.iter().enumerate() {
            let np = p_sh.n_functions();
            let pb = cpu_ri.aux_diag_bounds[p_idx];
            for &(i, j, q_ij, off, ref pps) in &sig_ij {
                if pb * q_ij < 1e-12 { continue; }
                let (a, b) = (&bs_cc.shells[i], &bs_cc.shells[j]);
                let (ni, nj) = (a.n_functions(), b.n_functions());
                shell_3center_block_precomputed(p_sh, a, b, pps, &mut blk, &mut vrr);
                for pf in 0..np {
                    let row = (p_sh.ao_offset + pf) * width + off;
                    let p_blk = pf * ni * nj;
                    if i == j {
                        let mut pos = 0;
                        for mu in 0..ni {
                            for nu in 0..=mu {
                                cpu_b[row + pos] = blk[p_blk + mu * nj + nu];
                                pos += 1;
                            }
                        }
                    } else {
                        cpu_b[row..row + ni * nj].copy_from_slice(&blk[p_blk..p_blk + ni * nj]);
                    }
                }
            }
        }
        let mut gpu_aux_sh = Vec::new();
        let mut gpu_aux_pr = Vec::new();
        for (p_idx, p_sh) in aux_ri.shells.iter().enumerate() {
            let prim_start = gpu_aux_pr.len() as i32;
            let comps = p_sh.components();
            for (pp_i, &gp) in p_sh.exponents.iter().enumerate() {
                let c_base = p_sh.coeffs[pp_i];
                let mut cp_norm = [0.0f64; 15];
                for (pf, &lmn) in comps.iter().enumerate() {
                    cp_norm[pf] = c_base * primitive_norm(gp, lmn);
                }
                gpu_aux_pr.push(calchem_cuda::AuxPrimGpu { gamma_p: gp, cp_norm });
            }
            gpu_aux_sh.push(calchem_cuda::AuxShellGpu {
                center: p_sh.center,
                bound: cpu_ri.aux_diag_bounds[p_idx],
                lp: p_sh.shell_type.angular_momentum() as i32,
                ao_offset: p_sh.ao_offset as i32,
                prim_start,
                n_prims: p_sh.exponents.len() as i32,
            });
        }
        let mut gpu_sp = Vec::new();
        let mut gpu_pp = Vec::new();
        for &(i, j, q_ij, off, ref pps) in &sig_ij {
            let prim_start = gpu_pp.len() as i32;
            let ni = bs_cc.shells[i].n_functions();
            let nj = bs_cc.shells[j].n_functions();
            for pp in pps {
                let mut ci_norm = [0.0f64; 10];
                ci_norm[..ni].copy_from_slice(&pp.ci_norm[..ni]);
                let mut cj_norm = [0.0f64; 10];
                cj_norm[..nj].copy_from_slice(&pp.cj_norm[..nj]);
                gpu_pp.push(calchem_cuda::PrimPair3CGpu {
                    q: pp.q,
                    p_center: pp.p_center,
                    qc: pp.qc,
                    qd: pp.qd,
                    two_pi25_kab_over_q: pp.two_pi25_kab_over_q,
                    ci_norm,
                    cj_norm,
                });
            }
            gpu_sp.push(calchem_cuda::ShellPair3CGpu {
                q_ij,
                li: bs_cc.shells[i].shell_type.angular_momentum() as i32,
                lj: bs_cc.shells[j].shell_type.angular_momentum() as i32,
                same_shell: if i == j { 1 } else { 0 },
                col_offset: off as i32,
                prim_start,
                n_prims: pps.len() as i32,
            });
        }
        let gpu_tensor = calchem_cuda::ResidentRijTensor::build_eri3c_gpu(
            &gpu_aux_sh, &gpu_aux_pr, &gpu_sp, &gpu_pp, n_aux, width,
        ).expect("GPU 3c ERI builder should succeed for primary F + aux G");
        let gpu_b = gpu_tensor.as_slice();
        let max_err_fg = gpu_b.iter().zip(cpu_b.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(max_err_fg < 1e-11, "cc-pVTZ primary F + aux G GPU 3c ERI max_err={max_err_fg:.3e}");
    }

    #[test]
    fn test_gpu_rij_coulomb_gradient_parity_and_disable_gpu_telemetry() {
        let _gpu_guard = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mol = Molecule::new(
            vec![
                Atom::from_bohr("S", [0.0, 0.0, 0.0]).unwrap(),
                Atom::from_bohr("C", [3.2, 0.1, -0.2]).unwrap(),
                Atom::from_bohr("F", [5.6, 0.4, 0.3]).unwrap(),
                Atom::from_bohr("H", [3.1, -1.9, 0.5]).unwrap(),
            ],
            0,
            1,
        );
        let bs = BasisSet::from_name("6-31g(d)", &mol).unwrap();
        let n = bs.n_ao;
        let mut p = Matrix2D::zeros(n, n);
        for i in 0..n {
            for j in 0..=i {
                let v = 0.03 / (1.0 + (i as f64 - j as f64).abs());
                p.set(i, j, v);
                p.set(j, i, v);
            }
        }

        if calchem_cuda::is_cuda_available() {
            for choice in [
                calchem_model::JFitBasis::Auto,
                calchem_model::JFitBasis::Def2UpToF,
            ] {
                let cpu = RiJEngine::with_basis_for_gradient(&mol, &bs, false, choice).unwrap();
                let (g_cpu, kc, fbc) = cpu.compute_coulomb_gradient_with_telemetry(mol.atoms.len(), &bs, &p).unwrap();
                assert_eq!((kc, fbc), (0, 0));

                let gpu = RiJEngine::with_basis_for_gradient(&mol, &bs, true, choice).unwrap();
                let (g_gpu, kg, fbg) = gpu.compute_coulomb_gradient_with_telemetry(mol.atoms.len(), &bs, &p).unwrap();
                assert!(kg > 0 && fbg == 0, "{choice:?}: expected k>0 fb==0, got ({kg}, {fbg})");

                // Translational invariance check
                let mut sum_g = [0.0f64; 3];
                let mut max_diff = 0.0f64;
                for (ga, gb) in g_cpu.iter().zip(&g_gpu) {
                    for q in 0..3 {
                        sum_g[q] += gb[q];
                        max_diff = max_diff.max((ga[q] - gb[q]).abs());
                    }
                }
                let trans_err = sum_g.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
                assert!(max_diff < 1e-10, "{choice:?}: GPU vs CPU RI-J grad max_diff={max_diff:.3e}");
                assert!(trans_err < 1e-11, "{choice:?}: GPU RI-J grad translational sum={trans_err:.3e}");
            }
        }

        // Disabled GPU telemetry check
        struct ResetDisable(Option<std::ffi::OsString>);
        impl Drop for ResetDisable {
            fn drop(&mut self) {
                if let Some(ref v) = self.0 {
                    std::env::set_var("CALCHEM_DISABLE_GPU", v);
                } else {
                    std::env::remove_var("CALCHEM_DISABLE_GPU");
                }
            }
        }
        let _reset = ResetDisable(std::env::var_os("CALCHEM_DISABLE_GPU"));
        std::env::set_var("CALCHEM_DISABLE_GPU", "1");
        let dis = RiJEngine::with_basis_for_gradient(&mol, &bs, true, calchem_model::JFitBasis::Auto).unwrap();
        let (_, kd, fbd) = dis.compute_coulomb_gradient_with_telemetry(mol.atoms.len(), &bs, &p).unwrap();
        assert_eq!(kd, 0);
        assert!(fbd > 0, "Expected fallback > 0 under CALCHEM_DISABLE_GPU=1");
    }

    struct DfEnvGuard {
        saved: Vec<(&'static str, Option<String>)>,
    }
    impl DfEnvGuard {
        fn new(keys: &[&'static str]) -> Self {
            Self {
                saved: keys.iter().map(|&k| (k, std::env::var(k).ok())).collect(),
            }
        }
    }
    impl Drop for DfEnvGuard {
        fn drop(&mut self) {
            for (k, v) in &self.saved {
                match v {
                    Some(val) => std::env::set_var(k, val),
                    None => std::env::remove_var(k),
                }
            }
        }
    }

    #[test]
    fn test_gpu_rij_primary_fshell_and_fallback_telemetry_no_double_count() {
        let _gpu_guard = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _env = DfEnvGuard::new(&["CALCHEM_DISABLE_GPU", "CALCHEM_MAX_GPU_MEM_MB"]);

        let mol = Molecule::new(
            vec![
                Atom::from_bohr("Fe", [0.0, 0.0, 0.0]).unwrap(),
                Atom::from_bohr("H", [0.0, 0.0, 3.0]).unwrap(),
            ],
            0,
            1,
        );
        let bs = BasisSet::from_name("6-31g(d)", &mol).unwrap();
        assert!(bs.shells.iter().any(|s| s.shell_type.angular_momentum() == 3));

        let n = bs.n_ao;
        let mut p = Matrix2D::zeros(n, n);
        for i in 0..n {
            for j in 0..=i {
                let v = 0.02 / (1.0 + (i as f64 - j as f64).abs());
                p.set(i, j, v);
                p.set(j, i, v);
            }
        }

        let cpu = RiJEngine::new_with_gpu(&mol, &bs, false).unwrap();
        let gpu_f = RiJEngine::new_with_gpu(&mol, &bs, true).unwrap();

        let j_cpu = cpu.build_coulomb(&bs, &p);
        let j_gpu = gpu_f.build_coulomb(&bs, &p);
        let max_j_err = j_cpu
            .data
            .iter()
            .zip(&j_gpu.data)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(max_j_err < 1e-11, "Primary F-shell RI-J J mismatch: {max_j_err:.3e}");

        let (g_cpu, kc, fbc) = cpu.compute_coulomb_gradient_with_telemetry(2, &bs, &p).unwrap();
        assert_eq!((kc, fbc), (0, 0));
        let (g_gpu, kg, fbg) = gpu_f.compute_coulomb_gradient_with_telemetry(2, &bs, &p).unwrap();
        let max_g_err = g_cpu
            .iter()
            .zip(&g_gpu)
            .flat_map(|(a, b)| (0..3).map(move |q| (a[q] - b[q]).abs()))
            .fold(0.0f64, f64::max);
        assert!(max_g_err < 1e-11, "Primary F-shell RI-J grad mismatch: {max_g_err:.3e}");
        if calchem_cuda::is_cuda_available() {
            assert!(kg >= 1, "Expected GPU kernel execution for primary F-shell RI-J aux solve, got kg={kg}");
        } else {
            assert_eq!(kg, 0);
        }
        assert_eq!(fbg, 1, "Expected exactly 1 fallback (no double count), got {fbg}");

        if calchem_cuda::is_cuda_available() {
            let h2o = Molecule::new(
                vec![
                    Atom::from_bohr("O", [0.0, 0.0, 0.0]).unwrap(),
                    Atom::from_bohr("H", [0.0, 1.432, 0.0]).unwrap(),
                    Atom::from_bohr("H", [1.112, -0.716, 0.0]).unwrap(),
                ],
                0,
                1,
            );
            let bs_w = BasisSet::from_name("6-31g(d)", &h2o).unwrap();
            let nw = bs_w.n_ao;
            let pw = Matrix2D::identity(nw);
            let rij_dev = RiJEngine::new_with_gpu(&h2o, &bs_w, true).unwrap();
            std::env::set_var("CALCHEM_DISABLE_GPU", "1");
            let fb_before = rij_dev.gpu_fallback_invocations.load(Ordering::Relaxed);
            let j_fb = rij_dev.build_coulomb(&bs_w, &pw);
            let fb_after = rij_dev.gpu_fallback_invocations.load(Ordering::Relaxed);
            assert_eq!(fb_after - fb_before, 1, "Device-only build_coulomb fallback must count once");
            let j_ref = RiJEngine::new_with_gpu(&h2o, &bs_w, false).unwrap().build_coulomb(&bs_w, &pw);
            let err = j_fb.data.iter().zip(&j_ref.data).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
            assert!(err < 1e-11);
        }
    }

    #[test]
    fn test_rij_tight_vram_streaming_fallback_def2_missing_element_and_auto_aux_cap() {
        let _gpu_guard = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _env = DfEnvGuard::new(&["CALCHEM_MAX_GPU_MEM_MB", "CALCHEM_AUTO_AUX_MAX_L"]);

        let he = Molecule::new(vec![Atom::from_bohr("He", [0.0, 0.0, 0.0]).unwrap()], 0, 1);
        let bs_he = BasisSet::from_name("6-31g(d)", &he).unwrap();
        let err = RiJEngine::with_basis(&he, &bs_he, false, calchem_model::JFitBasis::Def2UpToF)
            .err()
            .expect("He must fail Def2UpToF");
        assert!(matches!(err, CalcError::UnsupportedBasis(_)));

        std::env::set_var("CALCHEM_AUTO_AUX_MAX_L", "2");
        let h2o = Molecule::new(
            vec![
                Atom::from_bohr("O", [0.0, 0.0, 0.0]).unwrap(),
                Atom::from_bohr("H", [0.0, 1.432, 0.0]).unwrap(),
                Atom::from_bohr("H", [1.112, -0.716, 0.0]).unwrap(),
            ],
            0,
            1,
        );
        let bs_w = BasisSet::from_name("6-31g(d)", &h2o).unwrap();
        let aux_d = AuxiliaryBasisSet::build_auto_jfit(&h2o, &bs_w);
        assert!(aux_d.shells.iter().all(|s| s.shell_type.angular_momentum() <= 2));
        std::env::remove_var("CALCHEM_AUTO_AUX_MAX_L");

        if calchem_cuda::is_cuda_available() {
            std::env::set_var("CALCHEM_MAX_GPU_MEM_MB", "0");
            let oom = RiJEngine::with_cache_limit_gpu(&h2o, &bs_w, 0, true).unwrap();
            assert!(!oom.has_cached_tensor());
            let pw = Matrix2D::identity(bs_w.n_ao);
            let j_oom = oom.build_coulomb(&bs_w, &pw);
            let j_cpu = RiJEngine::new(&h2o, &bs_w).unwrap().build_coulomb(&bs_w, &pw);
            let err = j_oom.data.iter().zip(&j_cpu.data).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
            assert!(err < 1e-11, "OOM on-the-fly fallback mismatch: {err:.3e}");
            assert!(oom.gpu_fallback_invocations.load(Ordering::Relaxed) >= 1);
        }
    }

    #[test]
    fn test_diffuse_spherical_auto_jfit_accuracy_and_gradient_parity() {
        let _gpu_guard = crate::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let h2o = Molecule::new(
            vec![
                Atom::from_bohr("O", [0.0, 0.0, 0.1173]).unwrap(),
                Atom::from_bohr("H", [0.0, 1.4309, -0.8867]).unwrap(),
                Atom::from_bohr("H", [0.0, -1.4309, -0.8867]).unwrap(),
            ],
            0,
            1,
        );
        for basis_name in ["6-31+g(d,p)", "6-311+g(d,p)", "def2-svpd"] {
            let bs = BasisSet::from_name(basis_name, &h2o).unwrap();
            let rij = RiJEngine::new(&h2o, &bs).unwrap();
            assert!(rij.spherical_aux, "{basis_name} must use spherical aux projection");
            assert_eq!(
                rij.metric_truncated_modes, 0,
                "{basis_name} spherical AutoAux metric must be full-rank (trunc == 0)"
            );

            // Physical smooth density from overlap inverse proxy: P = 0.05 * I + localized off-diag
            let n = bs.n_ao;
            let mut p = Matrix2D::zeros(n, n);
            for i in 0..n {
                p.set(i, i, 0.08);
                if i + 1 < n {
                    p.set(i, i + 1, 0.015);
                    p.set(i + 1, i, 0.015);
                }
            }
            let j_ri = rij.build_coulomb(&bs, &p);
            let direct = crate::direct_fock::DirectFockEngine::new(&bs, 1e-13);
            let j_ex = direct.build_rks(&bs, &p.data, 0.0, 1e-13);
            let mut ej_ri = 0.0;
            let mut ej_ex = 0.0;
            for k in 0..n * n {
                ej_ri += 0.5 * p.data[k] * j_ri.data[k];
                ej_ex += 0.5 * p.data[k] * j_ex[k];
            }
            let diff_kcal = (ej_ri - ej_ex).abs() * 627.509474;
            assert!(
                diff_kcal < 0.05,
                "{basis_name} diffuse AutoAux Coulomb error too large: {diff_kcal:.5} kcal/mol"
            );

            // Batch API matches single call identically
            let j_batch = rij.build_coulomb_batch(&bs, &[p.clone(), p.clone()]);
            assert_eq!(j_batch.len(), 2);
            let batch_err = j_batch[1]
                .data
                .iter()
                .zip(&j_ri.data)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            assert!(batch_err < 1e-14);
        }

        // Verify spherical aux analytical Coulomb gradient vs central finite differences on 6-31+G(d,p)
        let bs = BasisSet::from_name("6-31+g(d,p)", &h2o).unwrap();
        let n = bs.n_ao;
        let mut p = Matrix2D::zeros(n, n);
        for i in 0..n {
            p.set(i, i, 0.10);
            if i + 1 < n {
                p.set(i, i + 1, 0.02);
                p.set(i + 1, i, 0.02);
            }
        }
        let rij = RiJEngine::new(&h2o, &bs).unwrap();
        let g_ana = rij.compute_coulomb_gradient(h2o.atoms.len(), &bs, &p).unwrap();
        let h = 1e-5;
        let eval_ej = |mol_d: &Molecule| -> f64 {
            let bs_d = BasisSet::from_name("6-31+g(d,p)", mol_d).unwrap();
            let rij_d = RiJEngine::new(mol_d, &bs_d).unwrap();
            let j_d = rij_d.build_coulomb(&bs_d, &p);
            0.5 * p.data.iter().zip(&j_d.data).map(|(a, b)| a * b).sum::<f64>()
        };
        let mut max_g_err = 0.0f64;
        for a in 0..h2o.atoms.len() {
            for q in 0..3 {
                let mut mp = h2o.clone();
                let mut mm = h2o.clone();
                mp.atoms[a].position_bohr[q] += h;
                mm.atoms[a].position_bohr[q] -= h;
                let g_fd = (eval_ej(&mp) - eval_ej(&mm)) / (2.0 * h);
                max_g_err = max_g_err.max((g_ana[a][q] - g_fd).abs());
            }
        }
        assert!(
            max_g_err < 1e-6,
            "Spherical AutoAux diffuse RI-J analytical gradient vs FD mismatch: {max_g_err:.3e}"
        );
    }

    #[test]
    fn test_hermite_rij_direct_matches_cached_coulomb() {
        let mol = Molecule::new(
            vec![
                Atom::from_bohr("O", [0.0, 0.0, 0.1173]).unwrap(),
                Atom::from_bohr("H", [0.0, 1.4309, -0.8867]).unwrap(),
                Atom::from_bohr("H", [0.0, -1.4309, -0.8867]).unwrap(),
            ],
            0,
            1,
        );
        for basis_name in ["6-31g(d,p)", "6-311+g(d,p)", "def2-tzvp"] {
            let bs = BasisSet::from_name(basis_name, &mol).unwrap();
            let n = bs.n_ao;
            let mut p = Matrix2D::zeros(n, n);
            for i in 0..n {
                p.set(i, i, 0.12 + 0.01 * ((i % 3) as f64));
                if i + 2 < n {
                    p.set(i, i + 2, 0.03);
                    p.set(i + 2, i, 0.03);
                }
            }
            let cached_rij = RiJEngine::new(&mol, &bs).unwrap();
            assert!(cached_rij.has_cached_tensor());
            let j_ref = cached_rij.build_coulomb(&bs, &p);
            let j_batch = cached_rij.build_coulomb_batch(&bs, &[p.clone(), p.clone()]);
            let batch_err = j_batch[1]
                .data
                .iter()
                .zip(j_ref.data.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            assert!(
                batch_err < 1e-12,
                "{basis_name} batch vs single max_err={batch_err:.3e}"
            );

            let mut uncached_rij = RiJEngine::new(&mol, &bs).unwrap();
            uncached_rij.cached_b = None;
            uncached_rij.packed_b = None;
            uncached_rij.gpu_streamer = None;
            assert!(!uncached_rij.has_cached_tensor());
            let j_direct = uncached_rij.build_coulomb(&bs, &p);

            let max_err = j_ref
                .data
                .iter()
                .zip(j_direct.data.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            assert!(
                max_err < 1e-11,
                "{basis_name} Hermite RI-J direct vs cached max_err={max_err:.3e}"
            );
        }
    }
}
