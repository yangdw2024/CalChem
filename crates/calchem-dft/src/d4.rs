//! Grimme DFT-D4 empirical dispersion model (`BJ-EEQ-ATM`) with EEQ2019 charges
//! and full analytical nuclear gradients (including implicit charge response `dq/dR`).
//!
//! Reference implementation & parameters: `crates/calchem-dft/data/d4/NOTICE.md`.

#[allow(dead_code)]
#[path = "d4_data.rs"]
mod data;

use crate::d3::covalent_radius_bohr;
use calchem_int::erf_approx;
use calchem_model::{Atom, CalcError};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

const D4_ALPHAIW_BYTES: &[u8] = include_bytes!("../data/d4/d4_alphaiw.bin");
const D4_SECAIW_BYTES: &[u8] = include_bytes!("../data/d4/d4_secaiw.bin");

const GA_DEFAULT: f64 = 3.0;
const GC_DEFAULT: f64 = 2.0;
const WF_DEFAULT: f64 = 6.0;
const KCN_D4: f64 = 7.5;
const KCN_EEQ: f64 = 7.5;
const EEQ_CN_MAX: f64 = 8.0;
const EEQ_REG: f64 = 1.0e-14;

const CN_EEQ_CUTOFF_BOHR: f64 = 25.0;
const CN_D4_CUTOFF_BOHR: f64 = 30.0;
const DISP2_CUTOFF_BOHR: f64 = 60.0;
const DISP3_CUTOFF_BOHR: f64 = 40.0;

// Electronegativity weighting parameters for DFT-D4 CN (mctc_ncoord_erf_dftd4.f90).
const D4_K4: f64 = 4.10451;
const D4_K5: f64 = 19.08857;
const D4_K6: f64 = 2.0 * 11.28174 * 11.28174;

const CP_FREQ: [f64; 23] = [
    0.000001, 0.050000, 0.100000, 0.200000, 0.300000, 0.400000, 0.500000, 0.600000,
    0.700000, 0.800000, 0.900000, 1.000000, 1.200000, 1.400000, 1.600000, 1.800000,
    2.000000, 2.500000, 3.000000, 4.000000, 5.000000, 7.500000, 10.000000,
];

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct D4Damping {
    pub s6: f64,
    pub s8: f64,
    pub s9: f64,
    pub a1: f64,
    pub a2: f64,
    pub alp: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct D4Model {
    pub damping: D4Damping,
    pub ga: f64,
    pub gc: f64,
    pub functional_name: String,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct D4Breakdown {
    pub total_energy: f64,
    pub two_body_energy: f64,
    pub three_body_atm_energy: f64,
}

impl D4Model {
    pub fn from_scheme(scheme: &str, functional: &str) -> Result<Self, CalcError> {
        let s = scheme.trim().to_ascii_lowercase().replace(['-', '_', '(', ')'], "");
        match s.as_str() {
            "d4" | "dftd4" | "bjeeqatm" | "d4bj" => Self::from_functional(functional),
            _ => Err(CalcError::UnsupportedMethod(format!(
                "Unknown D4 dispersion scheme '{scheme}'"
            ))),
        }
    }

    pub fn from_functional(functional: &str) -> Result<Self, CalcError> {
        let f = functional.trim().to_ascii_lowercase();
        let norm = f.replace(['-', '_'], "");
        let damping = match norm.as_str() {
            "r2scan3c" => D4Damping {
                s6: 1.0,
                s8: 0.0,
                s9: 2.0,
                a1: 0.42,
                a2: 5.65,
                alp: 16.0,
            },
            "r2scan" => D4Damping {
                s6: 1.0,
                s8: 0.60187490,
                s9: 1.0,
                a1: 0.51559235,
                a2: 5.77342911,
                alp: 16.0,
            },
            "rscan" => D4Damping {
                s6: 1.0,
                s8: 0.87728975,
                s9: 1.0,
                a1: 0.49116966,
                a2: 5.75859346,
                alp: 16.0,
            },
            "tpss" => D4Damping {
                s6: 1.0,
                s8: 1.76596355,
                s9: 1.0,
                a1: 0.42822303,
                a2: 4.54257102,
                alp: 16.0,
            },
            "tpssh" => D4Damping {
                s6: 1.0,
                s8: 1.85897750,
                s9: 1.0,
                a1: 0.44286966,
                a2: 4.60230534,
                alp: 16.0,
            },
            "pbe" => D4Damping {
                s6: 1.0,
                s8: 0.95948085,
                s9: 1.0,
                a1: 0.38574991,
                a2: 4.80688534,
                alp: 16.0,
            },
            "pbe0" | "pbe1pbe" => D4Damping {
                s6: 1.0,
                s8: 1.20065498,
                s9: 1.0,
                a1: 0.40085597,
                a2: 5.02928789,
                alp: 16.0,
            },
            "b3lyp" | "b3lyp5" => D4Damping {
                s6: 1.0,
                s8: 2.02929367,
                s9: 1.0,
                a1: 0.40868035,
                a2: 4.53807137,
                alp: 16.0,
            },
            "blyp" => D4Damping {
                s6: 1.0,
                s8: 2.34076671,
                s9: 1.0,
                a1: 0.44488865,
                a2: 4.09330090,
                alp: 16.0,
            },
            "b2plyp" => D4Damping {
                s6: 0.64,
                s8: 0.9147,
                s9: 1.0,
                a1: 0.3065,
                a2: 5.0570,
                alp: 16.0,
            },
            "bp" | "bp86" => D4Damping {
                s6: 1.0,
                s8: 3.35497927,
                s9: 1.0,
                a1: 0.43645861,
                a2: 4.92406854,
                alp: 16.0,
            },
            "camb3lyp" => D4Damping {
                s6: 1.0,
                s8: 1.66041301,
                s9: 1.0,
                a1: 0.40267156,
                a2: 5.17432195,
                alp: 16.0,
            },
            "wb97x" => D4Damping {
                s6: 1.0,
                s8: 0.5093,
                s9: 1.0,
                a1: 0.0662,
                a2: 5.4487,
                alp: 16.0,
            },
            "m06" => D4Damping {
                s6: 1.0,
                s8: 0.16366729,
                s9: 1.0,
                a1: 0.53456413,
                a2: 6.06192174,
                alp: 16.0,
            },
            "m06l" => D4Damping {
                s6: 1.0,
                s8: 0.59493760,
                s9: 1.0,
                a1: 0.71422359,
                a2: 6.35314182,
                alp: 16.0,
            },
            "hf" => D4Damping {
                s6: 1.0,
                s8: 1.61679827,
                s9: 1.0,
                a1: 0.44959224,
                a2: 3.35743605,
                alp: 16.0,
            },
            _ => {
                return Err(CalcError::UnsupportedMethod(format!(
                    "Unsupported DFT-D4 parameters for functional '{functional}'"
                )));
            }
        };
        let (ga, gc) = if norm == "r2scan3c" {
            // r2SCAN-3c uses modified D4 charge scaling parameters (s9=2.0, ga=2.0, gc=1.0).
            (2.0, 1.0)
        } else {
            (GA_DEFAULT, GC_DEFAULT)
        };
        Ok(Self {
            damping,
            ga,
            gc,
            functional_name: f,
        })
    }

    pub fn energy(&self, atoms: &[Atom], charge: f64) -> Result<f64, CalcError> {
        let (bd, _) = self.energy_breakdown_and_gradient(atoms, charge, false)?;
        Ok(bd.total_energy)
    }

    pub fn energy_and_gradient(
        &self,
        atoms: &[Atom],
        charge: f64,
        compute_gradient: bool,
    ) -> Result<(f64, Vec<[f64; 3]>), CalcError> {
        let (bd, g) = self.energy_breakdown_and_gradient(atoms, charge, compute_gradient)?;
        Ok((bd.total_energy, g))
    }

    pub fn add_gradient(
        &self,
        atoms: &[Atom],
        charge: f64,
        gradient: &mut [[f64; 3]],
    ) -> Result<f64, CalcError> {
        if atoms.len() != gradient.len() {
            return Err(CalcError::Internal("D4 gradient dimension mismatch".into()));
        }
        let (e, g) = self.energy_and_gradient(atoms, charge, true)?;
        for (dst, src) in gradient.iter_mut().zip(g) {
            dst[0] += src[0];
            dst[1] += src[1];
            dst[2] += src[2];
        }
        Ok(e)
    }

    pub fn energy_breakdown_and_gradient(
        &self,
        atoms: &[Atom],
        charge: f64,
        compute_gradient: bool,
    ) -> Result<(D4Breakdown, Vec<[f64; 3]>), CalcError> {
        let n = atoms.len();
        if n == 0 {
            return Err(CalcError::InvalidMolecule(
                "DFT-D4 requires at least one atom".into(),
            ));
        }
        for atom in atoms {
            if atom.z == 0 || (atom.z as usize) > 103 {
                return Err(CalcError::UnsupportedMethod(format!(
                    "DFT-D4 EEQ2019 supports Z = 1..=103, got Z={}",
                    atom.z
                )));
            }
        }
        let mut grad = vec![[0.0; 3]; n];
        if n == 1 {
            return Ok((D4Breakdown::default(), grad));
        }

        // Verify all pairwise distances are non-coincident.
        for i in 0..n {
            for j in 0..i {
                let (_, r) = displacement(atoms, i, j);
                if !r.is_finite() || r < 1e-8 {
                    return Err(CalcError::InvalidMolecule(
                        "DFT-D4 coincident atoms or non-finite distance".into(),
                    ));
                }
            }
        }

        // 1. D4 EN-weighted coordination numbers (cutoff 30 Bohr).
        let cn_d4 = compute_d4_cn(atoms);

        // 2. EEQ2019 charges A * q_ext = xvec (and retained LU factors if gradient requested).
        let cn_eeq = compute_eeq_cn(atoms);
        let eeq_sol = solve_eeq2019(atoms, &cn_eeq.cn, charge)?;

        // 3. Atomic reference polarizabilities and Casimir-Polder C6 matrices.
        // Precompute alpha_ref[atom][ref][23] by unique atomic number could be cached; per-atom here
        // uses unique species map for speed on large molecules.
        let (species_of_atom, unique_zs) = build_species_map(atoms);
        let n_sp = unique_zs.len();
        let ref_alphas: Vec<Vec<[f64; 23]>> = unique_zs
            .iter()
            .map(|&z| build_ref_alphas(z, self.ga, self.gc))
            .collect();
        let ref_c6 = build_species_ref_c6(&unique_zs, &ref_alphas);

        // 4. Two-body BJ dispersion using EEQ charges q.
        let mut gw = vec![[0.0; 7]; n];
        let mut gwdcn = vec![[0.0; 7]; n];
        let mut gwdq = vec![[0.0; 7]; n];
        weight_references(
            atoms,
            &cn_d4,
            &eeq_sol.q,
            self.ga,
            self.gc,
            &mut gw,
            if compute_gradient {
                Some(&mut gwdcn)
            } else {
                None
            },
            if compute_gradient {
                Some(&mut gwdq)
            } else {
                None
            },
        );
        let (c6, dc6dcn, dc6dq) = assemble_atomic_c6(
            atoms,
            &species_of_atom,
            n_sp,
            &ref_c6,
            &gw,
            compute_gradient.then_some(&gwdcn),
            compute_gradient.then_some(&gwdq),
        );

        let r4r2: Vec<f64> = unique_zs.iter().map(|&z| r4r2_val(z)).collect();
        let mut dedcn = vec![0.0; n];
        let mut dedq = vec![0.0; n];
        let e2 = eval_two_body_bj(
            atoms,
            &species_of_atom,
            &r4r2,
            &self.damping,
            &c6,
            dc6dcn.as_deref(),
            dc6dq.as_deref(),
            compute_gradient.then_some(&mut dedcn),
            compute_gradient.then_some(&mut dedq),
            compute_gradient.then_some(&mut grad),
        );

        // Adjoint EEQ gradient contribution from dE2/dq * dq/dR.
        if compute_gradient {
            add_eeq_adjoint_gradient(atoms, &cn_eeq, &eeq_sol, &dedq, &mut grad)?;
        }

        // 5. Three-body ATM dispersion at fixed q = 0 (only when |s9| > 0 and n >= 3).
        let mut e3 = 0.0;
        if self.damping.s9.abs() > f64::EPSILON && n >= 3 {
            let zero_q = vec![0.0; n];
            weight_references(
                atoms,
                &cn_d4,
                &zero_q,
                self.ga,
                self.gc,
                &mut gw,
                compute_gradient.then_some(&mut gwdcn),
                None,
            );
            let (c6_0, dc6dcn_0, _) = assemble_atomic_c6(
                atoms,
                &species_of_atom,
                n_sp,
                &ref_c6,
                &gw,
                compute_gradient.then_some(&gwdcn),
                None,
            );
            e3 = eval_three_body_atm(
                atoms,
                &species_of_atom,
                &r4r2,
                &self.damping,
                &c6_0,
                dc6dcn_0.as_deref(),
                compute_gradient.then_some(&mut dedcn),
                compute_gradient.then_some(&mut grad),
            );
        }

        // 6. Contract dE/dCN_d4 * d(CN_d4)/dR into Cartesian gradient.
        if compute_gradient {
            add_d4_cn_gradient(atoms, &dedcn, &mut grad);
        }

        let total = e2 + e3;
        if !total.is_finite() || grad.iter().flatten().any(|x| !x.is_finite()) {
            return Err(CalcError::InvalidMolecule(
                "DFT-D4 result exceeds floating-point range".into(),
            ));
        }

        Ok((
            D4Breakdown {
                total_energy: total,
                two_body_energy: e2,
                three_body_atm_energy: e3,
            },
            grad,
        ))
    }
}

fn displacement(atoms: &[Atom], i: usize, j: usize) -> ([f64; 3], f64) {
    let v = [
        atoms[i].position_bohr[0] - atoms[j].position_bohr[0],
        atoms[i].position_bohr[1] - atoms[j].position_bohr[1],
        atoms[i].position_bohr[2] - atoms[j].position_bohr[2],
    ];
    let r = v[0].hypot(v[1]).hypot(v[2]);
    (v, r)
}

fn build_species_map(atoms: &[Atom]) -> (Vec<usize>, Vec<u8>) {
    let mut unique = Vec::new();
    let mut map = Vec::with_capacity(atoms.len());
    for a in atoms {
        if let Some(pos) = unique.iter().position(|&z| z == a.z) {
            map.push(pos);
        } else {
            map.push(unique.len());
            unique.push(a.z);
        }
    }
    (map, unique)
}

fn r4r2_val(z: u8) -> f64 {
    let idx = z as usize - 1;
    (0.5 * data::R4_OVER_R2_D4[idx] * (z as f64).sqrt()).sqrt()
}

fn zeta(a: f64, c: f64, qref: f64, qmod: f64) -> f64 {
    if qmod < 0.0 {
        a.exp()
    } else {
        (a * (1.0 - (c * (1.0 - qref / qmod)).exp())).exp()
    }
}

fn dzeta(a: f64, c: f64, qref: f64, qmod: f64) -> f64 {
    if qmod < 0.0 {
        0.0
    } else {
        let e = (c * (1.0 - qref / qmod)).exp();
        let z = (a * (1.0 - e)).exp();
        -a * c * e * z * qref / (qmod * qmod)
    }
}

fn read_alphaiw(z: u8, ir: usize) -> [f64; 23] {
    let base = (((z as usize - 1) * 7 + ir) * 23) * 8;
    let mut out = [0.0; 23];
    for k in 0..23 {
        let off = base + k * 8;
        out[k] = f64::from_le_bytes(D4_ALPHAIW_BYTES[off..off + 8].try_into().unwrap());
    }
    out
}

fn read_secaiw(is_1based: usize) -> [f64; 23] {
    let base = ((is_1based - 1) * 23) * 8;
    let mut out = [0.0; 23];
    for k in 0..23 {
        let off = base + k * 8;
        out[k] = f64::from_le_bytes(D4_SECAIW_BYTES[off..off + 8].try_into().unwrap());
    }
    out
}

fn build_ref_alphas(z: u8, ga: f64, gc: f64) -> Vec<[f64; 23]> {
    let zi = z as usize - 1;
    let nref = data::REFN[zi] as usize;
    let mut out = vec![[0.0; 23]; nref];
    for ir in 0..nref {
        let is = data::REFSYS[zi][ir] as usize;
        if is == 0 {
            continue;
        }
        let sec_iz = data::ZEFF_D4[is - 1];
        let sec_eta = data::CHEMICAL_HARDNESS[is - 1] * gc;
        let qmod_sec = data::CLSH[zi][ir] + sec_iz;
        let zscale = data::SSCALE[is - 1] * zeta(ga, sec_eta, sec_iz, qmod_sec);
        let raw_aiw = read_alphaiw(z, ir);
        let sec_aiw = read_secaiw(is);
        let ascale = data::ASCALE[zi][ir];
        let hcount = data::HCOUNT[zi][ir];
        for w in 0..23 {
            out[ir][w] = (ascale * (raw_aiw[w] - hcount * zscale * sec_aiw[w])).max(0.0);
        }
    }
    out
}

fn trapzd(pol: &[f64; 23]) -> f64 {
    let mut acc = 0.0;
    acc += pol[0] * 0.5 * (CP_FREQ[1] - CP_FREQ[0]);
    for k in 1..22 {
        acc += pol[k] * 0.5 * (CP_FREQ[k + 1] - CP_FREQ[k - 1]);
    }
    acc += pol[22] * 0.5 * (CP_FREQ[22] - CP_FREQ[21]);
    acc
}

fn build_species_ref_c6(unique_zs: &[u8], ref_alphas: &[Vec<[f64; 23]>]) -> Vec<f64> {
    let n_sp = unique_zs.len();
    let stride = n_sp * 49;
    let mut c6 = vec![0.0; n_sp * n_sp * 49];
    let thopi = 3.0 / PI;
    for sp_i in 0..n_sp {
        let nri = ref_alphas[sp_i].len();
        for sp_j in 0..=sp_i {
            let nrj = ref_alphas[sp_j].len();
            for ir in 0..nri {
                for jr in 0..nrj {
                    let mut prod = [0.0; 23];
                    for w in 0..23 {
                        prod[w] = ref_alphas[sp_i][ir][w] * ref_alphas[sp_j][jr][w];
                    }
                    let val = thopi * trapzd(&prod);
                    c6[sp_i * stride + sp_j * 49 + ir * 7 + jr] = val;
                    c6[sp_j * stride + sp_i * 49 + jr * 7 + ir] = val;
                }
            }
        }
    }
    c6
}

fn d4_en_factor(za: u8, zb: u8) -> f64 {
    let ena = data::PAULING_EN[za as usize - 1];
    let enb = data::PAULING_EN[zb as usize - 1];
    let diff = (ena - enb).abs() + D4_K5;
    D4_K4 * (-(diff * diff) / D4_K6).exp()
}

fn compute_d4_cn(atoms: &[Atom]) -> Vec<f64> {
    let n = atoms.len();
    let mut cn = vec![0.0; n];
    for i in 0..n {
        let zi = atoms[i].z;
        let rci = covalent_radius_bohr(zi);
        for j in 0..i {
            let zj = atoms[j].z;
            let (_v, r) = displacement(atoms, i, j);
            if r > CN_D4_CUTOFF_BOHR {
                continue;
            }
            let rc = rci + covalent_radius_bohr(zj);
            let den = d4_en_factor(zi, zj);
            let count = den * 0.5 * (1.0 + erf_approx(-KCN_D4 * (r - rc) / rc));
            cn[i] += count;
            cn[j] += count;
        }
    }
    cn
}

fn add_d4_cn_gradient(atoms: &[Atom], dedcn: &[f64], grad: &mut [[f64; 3]]) {
    let n = atoms.len();
    let inv_sqrt_pi = 1.0 / PI.sqrt();
    for i in 0..n {
        let zi = atoms[i].z;
        let rci = covalent_radius_bohr(zi);
        for j in 0..i {
            let zj = atoms[j].z;
            let (vec, r) = displacement(atoms, i, j);
            if r > CN_D4_CUTOFF_BOHR {
                continue;
            }
            let rc = rci + covalent_radius_bohr(zj);
            let alpha = KCN_D4 / rc;
            let arg = alpha * (r - rc);
            let den = d4_en_factor(zi, zj);
            let dcount_dr = -den * inv_sqrt_pi * alpha * (-arg * arg).exp();
            let factor = (dedcn[i] + dedcn[j]) * dcount_dr / r;
            for q in 0..3 {
                let f = factor * vec[q];
                grad[i][q] += f;
                grad[j][q] -= f;
            }
        }
    }
}

struct EeqCnData {
    cn0: Vec<f64>,
    cn: Vec<f64>,
}

fn log_cn_cut(cn0: f64, cnmax: f64) -> f64 {
    let ln1p_max = if cnmax > 35.0 {
        cnmax + (-cnmax).exp().ln_1p()
    } else {
        cnmax.exp().ln_1p()
    };
    let d = cnmax - cn0;
    let ln1p_d = if d > 35.0 {
        d + (-d).exp().ln_1p()
    } else {
        d.exp().ln_1p()
    };
    ln1p_max - ln1p_d
}

fn dlog_cn_cut(cn0: f64, cnmax: f64) -> f64 {
    // exp(cnmax) / (exp(cnmax) + exp(cn0)) = 1 / (1 + exp(cn0 - cnmax))
    1.0 / (1.0 + (cn0 - cnmax).exp())
}

fn compute_eeq_cn(atoms: &[Atom]) -> EeqCnData {
    let n = atoms.len();
    let mut cn0 = vec![0.0; n];
    for i in 0..n {
        let rci = covalent_radius_bohr(atoms[i].z);
        for j in 0..i {
            let (_v, r) = displacement(atoms, i, j);
            if r > CN_EEQ_CUTOFF_BOHR {
                continue;
            }
            let rc = rci + covalent_radius_bohr(atoms[j].z);
            let count = 0.5 * (1.0 + erf_approx(-KCN_EEQ * (r - rc) / rc));
            cn0[i] += count;
            cn0[j] += count;
        }
    }
    let cn = cn0.iter().map(|&c| log_cn_cut(c, EEQ_CN_MAX)).collect();
    EeqCnData { cn0, cn }
}

struct EeqSolution {
    q: Vec<f64>,
    a_mat: Vec<f64>,
}

fn solve_linear_system(n: usize, mat_in: &[f64], rhs: &[f64]) -> Result<Vec<f64>, CalcError> {
    let mut a = mat_in.to_vec();
    let mut b = rhs.to_vec();
    for k in 0..n {
        let mut piv_row = k;
        let mut piv_val = a[k * n + k].abs();
        for r in (k + 1)..n {
            let v = a[r * n + k].abs();
            if v > piv_val {
                piv_val = v;
                piv_row = r;
            }
        }
        if !piv_val.is_finite() || piv_val < 1e-14 {
            return Err(CalcError::Internal(
                "Singular EEQ2019 Coulomb matrix".into(),
            ));
        }
        if piv_row != k {
            for c in k..n {
                a.swap(k * n + c, piv_row * n + c);
            }
            b.swap(k, piv_row);
        }
        let inv_diag = 1.0 / a[k * n + k];
        for r in (k + 1)..n {
            let factor = a[r * n + k] * inv_diag;
            if factor == 0.0 {
                continue;
            }
            for c in (k + 1)..n {
                let akc = a[k * n + c];
                a[r * n + c] -= factor * akc;
            }
            b[r] -= factor * b[k];
        }
    }
    let mut x = vec![0.0; n];
    for r in (0..n).rev() {
        let mut s = b[r];
        for c in (r + 1)..n {
            s -= a[r * n + c] * x[c];
        }
        x[r] = s / a[r * n + r];
    }
    Ok(x)
}

fn solve_eeq2019(atoms: &[Atom], cn_eeq: &[f64], total_charge: f64) -> Result<EeqSolution, CalcError> {
    let n = atoms.len();
    let dim = n + 1;
    let mut a_mat = vec![0.0; dim * dim];
    let mut xvec = vec![0.0; dim];
    let sqrt_2_pi = (2.0 / PI).sqrt();

    for i in 0..n {
        let zi = atoms[i].z as usize - 1;
        let c = cn_eeq[i];
        xvec[i] = -data::EEQ_CHI[zi] + data::EEQ_KCNCHI[zi] * c / (c + EEQ_REG).sqrt();
        a_mat[i * dim + i] = data::EEQ_ETA[zi] + sqrt_2_pi / data::EEQ_RAD[zi];
        for j in 0..i {
            let zj = atoms[j].z as usize - 1;
            let (_v, r) = displacement(atoms, i, j);
            let ri = data::EEQ_RAD[zi];
            let rj = data::EEQ_RAD[zj];
            let gam = 1.0 / (ri * ri + rj * rj).sqrt();
            let val = erf_approx(gam * r) / r;
            a_mat[i * dim + j] = val;
            a_mat[j * dim + i] = val;
        }
        a_mat[i * dim + n] = 1.0;
        a_mat[n * dim + i] = 1.0;
    }
    xvec[n] = total_charge;

    let sol = solve_linear_system(dim, &a_mat, &xvec)?;
    Ok(EeqSolution {
        q: sol[..n].to_vec(),
        a_mat,
    })
}

fn add_eeq_adjoint_gradient(
    atoms: &[Atom],
    cn_eeq: &EeqCnData,
    eeq_sol: &EeqSolution,
    dedq: &[f64],
    grad: &mut [[f64; 3]],
) -> Result<(), CalcError> {
    let n = atoms.len();
    let dim = n + 1;
    let mut rhs = vec![0.0; dim];
    rhs[..n].copy_from_slice(dedq);
    // Symmetric matrix A: A * lambda = [dE/dq, 0].
    let lambda = solve_linear_system(dim, &eeq_sol.a_mat, &rhs)?;

    let mut dedcn0 = vec![0.0; n];
    for i in 0..n {
        let zi = atoms[i].z as usize - 1;
        let c = cn_eeq.cn[i];
        let dxdcn = data::EEQ_KCNCHI[zi] * (0.5 * c + EEQ_REG) / (c + EEQ_REG).powf(1.5);
        let dcn_dcn0 = dlog_cn_cut(cn_eeq.cn0[i], EEQ_CN_MAX);
        dedcn0[i] = lambda[i] * dxdcn * dcn_dcn0;
    }

    let inv_sqrt_pi = 1.0 / PI.sqrt();
    let two_inv_sqrt_pi = 2.0 / PI.sqrt();
    for i in 0..n {
        let zi = atoms[i].z as usize - 1;
        let rci = covalent_radius_bohr(atoms[i].z);
        let ri = data::EEQ_RAD[zi];
        for j in 0..i {
            let zj = atoms[j].z as usize - 1;
            let rj = data::EEQ_RAD[zj];
            let (vec, r) = displacement(atoms, i, j);
            let r2 = r * r;

            // Explicit CN dependence of xvec.
            if r <= CN_EEQ_CUTOFF_BOHR {
                let rc = rci + covalent_radius_bohr(atoms[j].z);
                let alpha = KCN_EEQ / rc;
                let arg = alpha * (r - rc);
                let dcount_dr = -inv_sqrt_pi * alpha * (-arg * arg).exp();
                let fac = (dedcn0[i] + dedcn0[j]) * dcount_dr / r;
                for axis in 0..3 {
                    let f = fac * vec[axis];
                    grad[i][axis] += f;
                    grad[j][axis] -= f;
                }
            }

            // Coulomb matrix derivative: -lambda^T (dA/dR) q.
            let gam = 1.0 / (ri * ri + rj * rj).sqrt();
            let gr = gam * r;
            let dtmp = (two_inv_sqrt_pi * gam * (-gr * gr).exp() - erf_approx(gr) / r) / r2;
            let weight = -(lambda[i] * eeq_sol.q[j] + lambda[j] * eeq_sol.q[i]) * dtmp;
            for axis in 0..3 {
                let f = weight * vec[axis];
                grad[i][axis] += f;
                grad[j][axis] -= f;
            }
        }
    }
    Ok(())
}

fn get_cn_weights(z: u8, cn: f64, gwk: &mut [f64; 7], mut dgwk: Option<&mut [f64; 7]>) {
    let zi = z as usize - 1;
    let nref = data::REFN[zi] as usize;
    *gwk = [0.0; 7];
    if let Some(d) = dgwk.as_deref_mut() {
        *d = [0.0; 7];
    }
    if nref == 0 {
        return;
    }

    let mut has_term = false;
    let mut max_arg = 0.0;
    let mut da_max = 0.0;
    for ir in 0..nref {
        let dcn = data::REFCOVCN[zi][ir] - cn;
        let dcn2 = dcn * dcn;
        let n_igw = data::NGW[zi][ir] as usize;
        for igw in 1..=n_igw {
            let wf = (igw as f64) * WF_DEFAULT;
            let arg = -wf * dcn2;
            if !has_term || arg > max_arg {
                has_term = true;
                max_arg = arg;
                da_max = 2.0 * wf * dcn;
            }
        }
    }
    if !has_term {
        return;
    }

    let mut norm = 0.0;
    let mut dnorm = 0.0;
    let need_grad = dgwk.is_some();
    let mut dg_raw = [0.0; 7];

    for ir in 0..nref {
        let dcn = data::REFCOVCN[zi][ir] - cn;
        let dcn2 = dcn * dcn;
        let n_igw = data::NGW[zi][ir] as usize;
        let mut expw = 0.0;
        let mut expd = 0.0;
        for igw in 1..=n_igw {
            let wf = (igw as f64) * WF_DEFAULT;
            let arg = -wf * dcn2;
            let gw = (arg - max_arg).exp();
            expw += gw;
            if need_grad {
                let da = 2.0 * wf * dcn - da_max;
                expd += da * gw;
            }
        }
        gwk[ir] = expw;
        dg_raw[ir] = expd;
        norm += expw;
        dnorm += expd;
    }

    let inv_norm = 1.0 / norm;
    for ir in 0..nref {
        gwk[ir] *= inv_norm;
    }
    if let Some(d) = dgwk {
        for ir in 0..nref {
            d[ir] = inv_norm * (dg_raw[ir] - gwk[ir] * dnorm);
        }
    }
}

fn weight_references(
    atoms: &[Atom],
    cn_d4: &[f64],
    q: &[f64],
    ga: f64,
    gc: f64,
    gw: &mut [[f64; 7]],
    mut gwdcn: Option<&mut [[f64; 7]]>,
    mut gwdq: Option<&mut [[f64; 7]]>,
) {
    for i in 0..atoms.len() {
        let z = atoms[i].z;
        let zi = z as usize - 1;
        let nref = data::REFN[zi] as usize;
        let zeff = data::ZEFF_D4[zi];
        let gi = data::CHEMICAL_HARDNESS[zi] * gc;

        let mut dcn_i = [0.0; 7];
        get_cn_weights(
            z,
            cn_d4[i],
            &mut gw[i],
            if gwdcn.is_some() { Some(&mut dcn_i) } else { None },
        );

        let qmod = q[i] + zeff;
        for ir in 0..nref {
            let gwk = gw[i][ir];
            let qref = data::CLSQ[zi][ir] + zeff;
            let zscale = zeta(ga, gi, qref, qmod);
            gw[i][ir] = gwk * zscale;
            if let Some(ref mut gdcn) = gwdcn {
                gdcn[i][ir] = dcn_i[ir] * zscale;
            }
            if let Some(ref mut gdq) = gwdq {
                gdq[i][ir] = gwk * dzeta(ga, gi, qref, qmod);
            }
        }
    }
}

fn assemble_atomic_c6(
    atoms: &[Atom],
    species: &[usize],
    n_sp: usize,
    ref_c6: &[f64],
    gw: &[[f64; 7]],
    gwdcn: Option<&[[f64; 7]]>,
    gwdq: Option<&[[f64; 7]]>,
) -> (Vec<f64>, Option<Vec<f64>>, Option<Vec<f64>>) {
    let n = atoms.len();
    let stride = n_sp * 49;
    let mut c6 = vec![0.0; n * n];
    let need_dcn = gwdcn.is_some();
    let need_dq = gwdq.is_some();
    let mut dc6dcn = need_dcn.then(|| vec![0.0; n * n]);
    let mut dc6dq = need_dq.then(|| vec![0.0; n * n]);

    for i in 0..n {
        let spi = species[i];
        let nri = data::REFN[atoms[i].z as usize - 1] as usize;
        for j in 0..=i {
            let spj = species[j];
            let nrj = data::REFN[atoms[j].z as usize - 1] as usize;
            let blk = &ref_c6[spi * stride + spj * 49..];

            let mut v = 0.0;
            let mut dcni = 0.0;
            let mut dcnj = 0.0;
            let mut dqi = 0.0;
            let mut dqj = 0.0;

            for ir in 0..nri {
                let gi = gw[i][ir];
                let dci = gwdcn.map_or(0.0, |g| g[i][ir]);
                let dqi_w = gwdq.map_or(0.0, |g| g[i][ir]);
                for jr in 0..nrj {
                    let rc6 = blk[ir * 7 + jr];
                    let gj = gw[j][jr];
                    v += gi * gj * rc6;
                    if need_dcn {
                        let dcj = gwdcn.unwrap()[j][jr];
                        dcni += dci * gj * rc6;
                        dcnj += gi * dcj * rc6;
                    }
                    if need_dq {
                        let dqj_w = gwdq.unwrap()[j][jr];
                        dqi += dqi_w * gj * rc6;
                        dqj += gi * dqj_w * rc6;
                    }
                }
            }

            c6[i * n + j] = v;
            c6[j * n + i] = v;
            if let Some(ref mut arr) = dc6dcn {
                arr[i * n + j] = dcni;
                arr[j * n + i] = dcnj;
            }
            if let Some(ref mut arr) = dc6dq {
                arr[i * n + j] = dqi;
                arr[j * n + i] = dqj;
            }
        }
    }

    (c6, dc6dcn, dc6dq)
}

#[allow(clippy::too_many_arguments)]
fn eval_two_body_bj(
    atoms: &[Atom],
    species: &[usize],
    r4r2: &[f64],
    d: &D4Damping,
    c6: &[f64],
    dc6dcn: Option<&[f64]>,
    dc6dq: Option<&[f64]>,
    mut dedcn: Option<&mut [f64]>,
    mut dedq: Option<&mut [f64]>,
    mut grad: Option<&mut [[f64; 3]]>,
) -> f64 {
    if d.s6.abs() < f64::EPSILON && d.s8.abs() < f64::EPSILON {
        return 0.0;
    }
    let n = atoms.len();
    let mut e2 = 0.0;
    for i in 0..n {
        let r4i = r4r2[species[i]];
        for j in 0..i {
            let (vec, r) = displacement(atoms, i, j);
            if r > DISP2_CUTOFF_BOHR {
                continue;
            }
            let r2 = r * r;
            let r4j = r4r2[species[j]];
            let rrij = 3.0 * r4i * r4j;
            let r0ij = d.a1 * rrij.sqrt() + d.a2;

            let r2_3 = r2 * r2 * r2;
            let r2_4 = r2_3 * r2;
            let t6 = 1.0 / (r2_3 + r0ij.powi(6));
            let t8 = 1.0 / (r2_4 + r0ij.powi(8));

            let edisp = d.s6 * t6 + d.s8 * rrij * t8;
            let c6ij = c6[i * n + j];
            e2 -= c6ij * edisp;

            if let (Some(dcn_mat), Some(dcn_out)) = (dc6dcn, dedcn.as_deref_mut()) {
                dcn_out[i] -= dcn_mat[i * n + j] * edisp;
                dcn_out[j] -= dcn_mat[j * n + i] * edisp;
            }
            if let (Some(dq_mat), Some(dq_out)) = (dc6dq, dedq.as_deref_mut()) {
                dq_out[i] -= dq_mat[i * n + j] * edisp;
                dq_out[j] -= dq_mat[j * n + i] * edisp;
            }
            if let Some(g) = grad.as_deref_mut() {
                let d6 = -6.0 * r2 * r2 * t6 * t6;
                let d8 = -8.0 * r2_3 * t8 * t8;
                let gdisp = d.s6 * d6 + d.s8 * rrij * d8;
                let factor = -c6ij * gdisp;
                for q in 0..3 {
                    let f = factor * vec[q];
                    g[i][q] += f;
                    g[j][q] -= f;
                }
            }
        }
    }
    e2
}

#[allow(clippy::too_many_arguments)]
fn eval_three_body_atm(
    atoms: &[Atom],
    species: &[usize],
    r4r2: &[f64],
    d: &D4Damping,
    c6: &[f64],
    dc6dcn: Option<&[f64]>,
    mut dedcn: Option<&mut [f64]>,
    mut grad: Option<&mut [[f64; 3]]>,
) -> f64 {
    let n = atoms.len();
    let cutoff2 = DISP3_CUTOFF_BOHR * DISP3_CUTOFF_BOHR;
    let alp3 = d.alp / 3.0;
    let mut e3 = 0.0;

    for i in 0..n {
        let r4i = r4r2[species[i]];
        for j in 0..i {
            let r4j = r4r2[species[j]];
            let vij = [
                atoms[j].position_bohr[0] - atoms[i].position_bohr[0],
                atoms[j].position_bohr[1] - atoms[i].position_bohr[1],
                atoms[j].position_bohr[2] - atoms[i].position_bohr[2],
            ];
            let r2ij = vij[0] * vij[0] + vij[1] * vij[1] + vij[2] * vij[2];
            if r2ij > cutoff2 {
                continue;
            }
            let c6ij = c6[i * n + j];
            let r0ij = d.a1 * (3.0 * r4i * r4j).sqrt() + d.a2;

            for k in 0..j {
                let r4k = r4r2[species[k]];
                let vik = [
                    atoms[k].position_bohr[0] - atoms[i].position_bohr[0],
                    atoms[k].position_bohr[1] - atoms[i].position_bohr[1],
                    atoms[k].position_bohr[2] - atoms[i].position_bohr[2],
                ];
                let r2ik = vik[0] * vik[0] + vik[1] * vik[1] + vik[2] * vik[2];
                if r2ik > cutoff2 {
                    continue;
                }
                let vjk = [vik[0] - vij[0], vik[1] - vij[1], vik[2] - vij[2]];
                let r2jk = vjk[0] * vjk[0] + vjk[1] * vjk[1] + vjk[2] * vjk[2];
                if r2jk > cutoff2 {
                    continue;
                }

                let c6ik = c6[i * n + k];
                let c6jk = c6[j * n + k];
                let c9 = -d.s9 * (c6ij * c6ik * c6jk).abs().sqrt();

                let r0ik = d.a1 * (3.0 * r4i * r4k).sqrt() + d.a2;
                let r0jk = d.a1 * (3.0 * r4j * r4k).sqrt() + d.a2;
                let r0 = r0ij * r0ik * r0jk;

                let r2 = r2ij * r2ik * r2jk;
                let r1 = r2.sqrt();
                let r3 = r2 * r1;
                let r5 = r3 * r2;

                let ratio_alp3 = (r0 / r1).powf(alp3);
                let fdmp = 1.0 / (1.0 + 6.0 * ratio_alp3);
                let ang = 0.375
                    * (r2ij + r2jk - r2ik)
                    * (r2ij - r2jk + r2ik)
                    * (-r2ij + r2jk + r2ik)
                    / r5
                    + 1.0 / r3;

                let de = c9 * ang * fdmp;
                e3 -= de;

                if let (Some(dcn_mat), Some(dcn_out)) = (dc6dcn, dedcn.as_deref_mut()) {
                    if c6ij > 0.0 && c6ik > 0.0 && c6jk > 0.0 {
                        dcn_out[i] -= de * 0.5 * (dcn_mat[i * n + j] / c6ij + dcn_mat[i * n + k] / c6ik);
                        dcn_out[j] -= de * 0.5 * (dcn_mat[j * n + i] / c6ij + dcn_mat[j * n + k] / c6jk);
                        dcn_out[k] -= de * 0.5 * (dcn_mat[k * n + i] / c6ik + dcn_mat[k * n + j] / c6jk);
                    }
                }

                if let Some(g) = grad.as_deref_mut() {
                    let dfdmp = -2.0 * d.alp * ratio_alp3 * fdmp * fdmp;

                    let dang_ij = -0.375
                        * (r2ij.powi(3)
                            + r2ij * r2ij * (r2jk + r2ik)
                            + r2ij * (3.0 * r2jk * r2jk + 2.0 * r2jk * r2ik + 3.0 * r2ik * r2ik)
                            - 5.0 * (r2jk - r2ik).powi(2) * (r2jk + r2ik))
                        / r5;
                    let s_ij = c9 * (-dang_ij * fdmp + ang * dfdmp) / r2ij;

                    let dang_ik = -0.375
                        * (r2ik.powi(3)
                            + r2ik * r2ik * (r2jk + r2ij)
                            + r2ik * (3.0 * r2jk * r2jk + 2.0 * r2jk * r2ij + 3.0 * r2ij * r2ij)
                            - 5.0 * (r2jk - r2ij).powi(2) * (r2jk + r2ij))
                        / r5;
                    let s_ik = c9 * (-dang_ik * fdmp + ang * dfdmp) / r2ik;

                    let dang_jk = -0.375
                        * (r2jk.powi(3)
                            + r2jk * r2jk * (r2ik + r2ij)
                            + r2jk * (3.0 * r2ik * r2ik + 2.0 * r2ik * r2ij + 3.0 * r2ij * r2ij)
                            - 5.0 * (r2ik - r2ij).powi(2) * (r2ik + r2ij))
                        / r5;
                    let s_jk = c9 * (-dang_jk * fdmp + ang * dfdmp) / r2jk;

                    for q in 0..3 {
                        let dgij = s_ij * vij[q];
                        let dgik = s_ik * vik[q];
                        let dgjk = s_jk * vjk[q];
                        g[i][q] -= dgij + dgik;
                        g[j][q] += dgij - dgjk;
                        g[k][q] += dgik + dgjk;
                    }
                }
            }
        }
    }
    e3
}

#[cfg(test)]
mod tests {
    use super::*;

    fn h2o_orca() -> Vec<Atom> {
        vec![
            Atom::from_angstrom("O", [0.0, 0.0, 0.117790]).unwrap(),
            Atom::from_angstrom("H", [0.0, 0.755453, -0.471161]).unwrap(),
            Atom::from_angstrom("H", [0.0, -0.755453, -0.471161]).unwrap(),
        ]
    }

    fn c4h4s() -> Vec<Atom> {
        vec![
            Atom::from_angstrom("S", [0.0, 0.0, 1.19]).unwrap(),
            Atom::from_angstrom("C", [1.24, 0.0, 0.04]).unwrap(),
            Atom::from_angstrom("C", [-1.24, 0.0, 0.04]).unwrap(),
            Atom::from_angstrom("C", [0.71, 0.0, -1.24]).unwrap(),
            Atom::from_angstrom("C", [-0.71, 0.0, -1.24]).unwrap(),
            Atom::from_angstrom("H", [2.27, 0.0, 0.38]).unwrap(),
            Atom::from_angstrom("H", [-2.27, 0.0, 0.38]).unwrap(),
            Atom::from_angstrom("H", [1.31, 0.0, -2.14]).unwrap(),
            Atom::from_angstrom("H", [-1.31, 0.0, -2.14]).unwrap(),
        ]
    }

    #[test]
    fn test_d4_h2o_matches_orca_and_4pt_fd_gradients() {
        let d4_3c = D4Model::from_functional("r2scan-3c").unwrap();
        let d4_r2 = D4Model::from_functional("r2scan").unwrap();
        let h2o = h2o_orca();
        let cn_d4 = compute_d4_cn(&h2o);
        let cn_eeq = compute_eeq_cn(&h2o);
        let eeq = solve_eeq2019(&h2o, &cn_eeq.cn, 0.0).unwrap();
        let (bd_r2, _) = d4_r2.energy_breakdown_and_gradient(&h2o, 0.0, false).unwrap();
        let (bd, _) = d4_3c.energy_breakdown_and_gradient(&h2o, 0.0, false).unwrap();
        println!("H2O cn_d4 = {:?}, cn_eeq = {:?}, q_eeq = {:?}", cn_d4, cn_eeq.cn, eeq.q);
        println!(
            "H2O r2SCAN D4 total = {:.12} Eh (2B={:.12}, ATM={:.12}, ORCA ref=-0.000046769)",
            bd_r2.total_energy, bd_r2.two_body_energy, bd_r2.three_body_atm_energy
        );
        println!(
            "H2O r2SCAN-3c D4 total = {:.12} Eh (2B={:.12}, ATM={:.12}, ORCA ref=-0.000085762)",
            bd.total_energy, bd.two_body_energy, bd.three_body_atm_energy
        );
        assert!(
            (bd_r2.total_energy - (-0.000046769)).abs() < 1e-8,
            "H2O r2SCAN D4 mismatch vs ORCA: {:.12}",
            bd_r2.total_energy
        );
        assert!(
            (bd.total_energy - (-0.000085762)).abs() < 1e-8,
            "H2O r2SCAN-3c D4 mismatch vs ORCA: {:.12}",
            bd.total_energy
        );

        let d4_tpss = D4Model::from_functional("tpss").unwrap();

        let h = 1e-4;
        for (label, model, mol, q) in [
            ("H2O r2SCAN-3c q=0", &d4_3c, h2o.clone(), 0.0),
            ("H2O r2SCAN q=0", &d4_r2, h2o.clone(), 0.0),
            ("H2O TPSS q=+1", &d4_tpss, h2o, 1.0),
            ("C4H4S r2SCAN q=0", &d4_r2, c4h4s(), 0.0),
            ("C4H4S r2SCAN-3c q=-1", &d4_3c, c4h4s(), -1.0),
        ] {
            let (_e0, g_ana) = model.energy_and_gradient(&mol, q, true).unwrap();
            let mut max_err = 0.0_f64;
            for i in 0..mol.len() {
                for axis in 0..3 {
                    let eval_e = |delta: f64| -> f64 {
                        let mut m = mol.clone();
                        m[i].position_bohr[axis] += delta;
                        model.energy(&m, q).unwrap()
                    };
                    let fd4 = (eval_e(-2.0 * h) - 8.0 * eval_e(-h) + 8.0 * eval_e(h) - eval_e(2.0 * h))
                        / (12.0 * h);
                    max_err = max_err.max((g_ana[i][axis] - fd4).abs());
                }
            }
            println!("[FD4-D4] {label:<24} max|g_ana - g_fd4| = {max_err:.3e} Eh/Bohr");
            assert!(
                max_err < 1e-9,
                "D4 4pt FD mismatch for {label}: {max_err:.3e}"
            );
        }
    }
}
