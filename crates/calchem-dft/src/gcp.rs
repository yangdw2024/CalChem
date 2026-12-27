//! Grimme geometric Counterpoise (gCP) correction and analytical nuclear gradients.
//!
//! Currently implements the `r2SCAN-3c` (`def2-mTZVPP`) parametrization following:
//! - E. Grimme, S. Ehlert et al., *J. Chem. Phys.* **2021**, 154, 064103 (r2SCAN-3c)
//! - H. Kruse, S. Grimme, *J. Chem. Phys.* **2012**, 136, 154101 (gCP)
//!
//! Data attribution and upstream table hashes: `crates/calchem-dft/data/d4/NOTICE.md`.

use crate::d3::vdw_pair_bohr;
use calchem_model::{Atom, CalcError};
use serde::{Deserialize, Serialize};

const GCP_CUTOFF_BOHR: f64 = 60.0;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum GcpMethod {
    R2scan3c,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GcpModel {
    pub method: GcpMethod,
    pub sigma: f64,
    pub alpha: f64,
    pub beta: f64,
    pub eta: f64,
    pub eta_spec: f64,
    pub dmp_scal: f64,
    pub dmp_exp: f64,
}

impl Default for GcpModel {
    fn default() -> Self {
        Self::r2scan3c()
    }
}

impl GcpModel {
    /// Exact gCP parametrization for `r2SCAN-3c` (`def2-mTZVPP`).
    pub const fn r2scan3c() -> Self {
        Self {
            method: GcpMethod::R2scan3c,
            sigma: 1.0000,
            alpha: 0.9410,
            beta: 1.4636,
            eta: 1.3150,
            eta_spec: 1.15,
            dmp_scal: 4.0,
            dmp_exp: 6.0,
        }
    }

    pub fn from_method(name: &str) -> Result<Self, CalcError> {
        let norm = name
            .trim()
            .to_ascii_lowercase()
            .replace(['-', '_'], "");
        match norm.as_str() {
            "r2scan3c" => Ok(Self::r2scan3c()),
            _ => Err(CalcError::UnsupportedMethod(format!(
                "Unsupported gCP method '{name}'"
            ))),
        }
    }

    pub fn energy(&self, atoms: &[Atom]) -> Result<f64, CalcError> {
        let (e, _) = self.energy_and_gradient(atoms, false)?;
        Ok(e)
    }

    pub fn add_gradient(&self, atoms: &[Atom], gradient: &mut [[f64; 3]]) -> Result<f64, CalcError> {
        if atoms.len() != gradient.len() {
            return Err(CalcError::Internal("gCP gradient dimension mismatch".into()));
        }
        let (e, g) = self.energy_and_gradient(atoms, true)?;
        for (dst, src) in gradient.iter_mut().zip(g) {
            dst[0] += src[0];
            dst[1] += src[1];
            dst[2] += src[2];
        }
        Ok(e)
    }

    pub fn energy_and_gradient(
        &self,
        atoms: &[Atom],
        compute_gradient: bool,
    ) -> Result<(f64, Vec<[f64; 3]>), CalcError> {
        let n = atoms.len();
        let mut zeff = Vec::with_capacity(n);
        let mut slater = Vec::with_capacity(n);
        let mut emiss = Vec::with_capacity(n);
        let mut inv_sqrt_xv = Vec::with_capacity(n);

        for atom in atoms {
            if atom.z == 0 || atom.z > 86 {
                return Err(CalcError::UnsupportedMethod(format!(
                    "r2SCAN-3c gCP supports Z = 1..=86, got Z={}",
                    atom.z
                )));
            }
            let z = effective_atomic_number(atom.z);
            let idx = (z as usize) - 1;
            let mut s = self.eta * slater_exp_base(z);
            if z > 10 {
                s *= self.eta_spec;
            }
            let xv = def2_mtzvpp_xv(z);
            let inv_sxv = if xv >= 0.5 { 1.0 / xv.sqrt() } else { 0.0 };
            zeff.push(z);
            slater.push(s);
            emiss.push(EMISS_HF_DEF2_MTZVPP[idx]);
            inv_sqrt_xv.push(inv_sxv);
        }

        let mut energy = 0.0;
        let mut grad = vec![[0.0; 3]; n];

        for i in 0..n {
            let zi = zeff[i];
            for j in 0..i {
                let zj = zeff[j];
                let emij = (emiss[i] * inv_sqrt_xv[j] + emiss[j] * inv_sqrt_xv[i]) * self.sigma;
                if emij == 0.0 {
                    continue;
                }
                let vec = [
                    atoms[i].position_bohr[0] - atoms[j].position_bohr[0],
                    atoms[i].position_bohr[1] - atoms[j].position_bohr[1],
                    atoms[i].position_bohr[2] - atoms[j].position_bohr[2],
                ];
                let r = vec[0].hypot(vec[1]).hypot(vec[2]);
                if r < 1e-8 {
                    return Err(CalcError::InvalidMolecule(
                        "gCP coincident atoms or near-zero distance".into(),
                    ));
                }
                if r > GCP_CUTOFF_BOHR {
                    continue;
                }

                let (s0, s1) = slater_s_overlap(r, zi, zj, slater[i], slater[j]);
                if s0 <= 0.0 {
                    continue;
                }
                let rbeta = r.powf(self.beta);
                let expv = (-self.alpha * rbeta).exp();
                if expv == 0.0 {
                    continue;
                }
                let sqrt_s0 = s0.sqrt();
                let ovl0 = 1.0 / sqrt_s0;
                let bsse = expv * ovl0;

                let r0 = vdw_pair_bohr(zi, zj);
                let rscal = r / r0;
                let rscalexp = self.dmp_scal * rscal.powf(self.dmp_exp);
                let denom = 1.0 + rscalexp;
                let dampval = rscalexp / denom;

                energy += emij * bsse * dampval;

                if compute_gradient {
                    let ovl1 = -0.5 * s1 / (s0 * sqrt_s0);
                    let expv1 = -(self.alpha * self.beta * rbeta / r) * expv;
                    let bsse1 = expv1 * ovl0 + expv * ovl1;
                    let damp1 = (self.dmp_exp * rscalexp / r) / (denom * denom);
                    let de_dr = emij * (bsse1 * dampval + bsse * damp1);
                    let scale = de_dr / r;
                    for q in 0..3 {
                        let f = scale * vec[q];
                        grad[i][q] += f;
                        grad[j][q] -= f;
                    }
                }
            }
        }

        if !energy.is_finite() || grad.iter().flatten().any(|x| !x.is_finite()) {
            return Err(CalcError::InvalidMolecule(
                "gCP result exceeds floating-point range".into(),
            ));
        }

        Ok((energy, grad))
    }
}

fn effective_atomic_number(z: u8) -> u8 {
    match z {
        37..=54 => z - 18,
        55..=57 => z - 36,
        58..=71 | 90..=94 => 21,
        72..=89 => z - 50,
        _ => z,
    }
}

fn def2_mtzvpp_xv(zeff: u8) -> f64 {
    match zeff {
        6 => 3.0,
        7 | 8 => 0.5,
        _ => 1.0,
    }
}

fn slater_shell(zeff: u8) -> usize {
    match zeff {
        1..=2 => 1,
        3..=10 => 2,
        _ => 3,
    }
}

fn slater_exp_base(zeff: u8) -> f64 {
    let idx = (zeff as usize) - 1;
    match zeff {
        1..=2 => SLATER_S[idx],
        3..=20 => 0.5 * (SLATER_S[idx] + SLATER_P[idx]),
        21..=30 => (SLATER_S[idx] + 2.0 * SLATER_D[idx]) / 3.0,
        _ => SLATER_S[idx],
    }
}

/// Exact s-type Slater overlap integral `S(R)` and first radial derivative `dS/dR`
/// matching `s-dftd3::dsovl`.
fn slater_s_overlap(r: f64, zeff_a: u8, zeff_b: u8, xza: f64, xzb: f64) -> (f64, f64) {
    let sa = slater_shell(zeff_a);
    let sb = slater_shell(zeff_b);
    let mut za = xza;
    let mut zb = xzb;
    let lsame = (za - zb).abs() < 0.1;

    let (m, nterm, wt, pa, qb, cnorm) = match sa * sb {
        1 => (
            3usize,
            2usize,
            [1.0, -1.0, 0.0, 0.0, 0.0, 0.0],
            [2usize, 0, 0, 0, 0, 0],
            [0usize, 2, 0, 0, 0, 0],
            0.25 * (za * zb).powi(3).sqrt(),
        ),
        2 => {
            if sa >= sb {
                std::mem::swap(&mut za, &mut zb);
            }
            (
                4,
                4,
                [1.0, -1.0, 1.0, -1.0, 0.0, 0.0],
                [3, 0, 2, 1, 0, 0],
                [0, 3, 1, 2, 0, 0],
                (1.0 / 3.0_f64).sqrt() * (za.powi(3) * zb.powi(5)).sqrt() * 0.125,
            )
        }
        3 => {
            if sa >= sb {
                std::mem::swap(&mut za, &mut zb);
            }
            (
                5,
                4,
                [1.0, -1.0, 2.0, -2.0, 0.0, 0.0],
                [4, 0, 3, 1, 0, 0],
                [0, 4, 1, 3, 0, 0],
                (za.powi(3) * zb.powi(7) / 7.5).sqrt() * 0.0625 / 3.0_f64.sqrt(),
            )
        }
        4 => (
            5,
            3,
            [1.0, 1.0, -2.0, 0.0, 0.0, 0.0],
            [4, 0, 2, 0, 0, 0],
            [0, 4, 2, 0, 0, 0],
            (za * zb).powi(5).sqrt() * 0.0625 / 3.0,
        ),
        6 => {
            if sa >= sb {
                std::mem::swap(&mut za, &mut zb);
            }
            (
                6,
                6,
                [1.0, 1.0, -2.0, -2.0, 1.0, 1.0],
                [5, 4, 3, 2, 1, 0],
                [0, 1, 2, 3, 4, 5],
                (za.powi(5) * zb.powi(7) / 7.5).sqrt() * 0.03125 / 3.0,
            )
        }
        9 => (
            7,
            4,
            [1.0, -3.0, 3.0, -1.0, 0.0, 0.0],
            [6, 4, 2, 0, 0, 0],
            [0, 2, 4, 6, 0, 0],
            (za * zb).powi(7).sqrt() / 1440.0,
        ),
        other => unreachable!("invalid Slater shell product {other}"),
    };

    let ha = 0.5 * (za + zb);
    let hb = 0.5 * (zb - za);
    let ax = ha * r;
    let bx = hb * r;

    let av = aaux_all(ax);
    let bv = if lsame {
        bint_all(bx)
    } else {
        baux_all(bx)
    };

    let mut f0 = 0.0;
    let mut f1 = 0.0;
    for t in 0..nterm {
        let ip = pa[t];
        let iq = qb[t];
        let w = wt[t];
        f0 += w * av[ip] * bv[iq];
        f1 -= w * (ha * av[ip + 1] * bv[iq] + hb * av[ip] * bv[iq + 1]);
    }

    let r_mm1 = r.powi((m - 1) as i32);
    let r_m = r_mm1 * r;
    let s0 = cnorm * r_m * f0;
    let s1 = cnorm * ((m as f64) * r_mm1 * f0 + r_m * f1);
    (s0, s1)
}

fn aaux_all(x: f64) -> [f64; 9] {
    let mut a = [0.0; 9];
    let ex = (-x).exp();
    let rx = 1.0 / x;
    a[0] = ex * rx;
    for k in 1..9 {
        a[k] = ((k as f64) * a[k - 1] + ex) * rx;
    }
    a
}

fn baux_all(x: f64) -> [f64; 9] {
    let mut b = [0.0; 9];
    let ep = x.exp();
    let em = (-x).exp();
    let rx = 1.0 / x;
    for k in 0..9 {
        let mut term = rx;
        let mut sgn = if k % 2 == 0 { 1.0 } else { -1.0 };
        let mut sp = sgn * term;
        let mut sm = term;
        for j in 1..=k {
            term *= ((k - j + 1) as f64) * rx;
            sgn = -sgn;
            sp += sgn * term;
            sm += term;
        }
        b[k] = ep * sp - em * sm;
    }
    b
}

fn bint_all(x: f64) -> [f64; 9] {
    let mut b = [0.0; 9];
    if x.abs() < 1e-6 {
        for k in (0..9).step_by(2) {
            b[k] = 2.0 / ((k as f64) + 1.0);
        }
        return b;
    }
    const NTERM: usize = 12;
    let mut pw = [0.0; NTERM + 1];
    pw[0] = 1.0;
    for i in 1..=NTERM {
        pw[i] = pw[i - 1] * (-x) / (i as f64);
    }
    for k in 0..9 {
        let mut acc = 0.0;
        for i in ((k % 2)..=NTERM).step_by(2) {
            acc += pw[i] / ((k + i + 1) as f64);
        }
        b[k] = 2.0 * acc;
    }
    b
}

const EMISS_HF_DEF2_MTZVPP: [f64; 36] = [
    0.027000, 0.000000,
    0.000000, 0.000000, 0.200000, 0.020000, 0.180000, 0.080000, 0.070000, 0.065000,
    0.000000, 0.000000, 0.000000, 0.200000, 0.600000, 0.600000, 0.600000, 0.300000,
    0.000000, 0.000000,
    0.300000, 0.300000, 0.300000, 0.300000, 0.300000, 0.300000, 0.300000, 0.300000, 0.300000, 0.300000,
    0.300000, 0.300000, 0.300000, 0.300000, 0.300000, 0.000000,
];

const SLATER_S: [f64; 36] = [
    1.2000, 1.6469, 0.6534, 1.0365, 1.3990, 1.7210, 2.0348, 2.2399, 2.5644, 2.8812,
    0.8675, 1.1935, 1.5143, 1.7580, 1.9860, 2.1362, 2.3617, 2.5796, 0.9362, 1.2112,
    1.2870, 1.3416, 1.3570, 1.3804, 1.4761, 1.5465, 1.5650, 1.5532, 1.5781, 1.7778,
    2.0675, 2.2702, 2.4546, 2.5680, 2.7523, 2.9299,
];

const SLATER_P: [f64; 36] = [
    0.0000, 0.0000, 0.5305, 0.8994, 1.2685, 1.6105, 1.9398, 2.0477, 2.4022, 2.7421,
    0.6148, 0.8809, 1.1660, 1.4337, 1.6755, 1.7721, 2.0176, 2.2501, 0.6914, 0.9329,
    0.9828, 1.0104, 0.9947, 0.9784, 1.0641, 1.1114, 1.1001, 1.0594, 1.0527, 1.2448,
    1.5073, 1.7680, 1.9819, 2.0548, 2.2652, 2.4617,
];

const SLATER_D: [f64; 36] = [
    0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000,
    0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000,
    2.4341, 2.6439, 2.7809, 2.9775, 3.2208, 3.4537, 3.6023, 3.7017, 3.8962, 2.0477,
    2.4022, 2.7421, 0.6148, 0.8809, 1.1660, 1.4337,
];

#[cfg(test)]
mod tests {
    use super::*;

    fn h2o_bohr() -> Vec<Atom> {
        // Exact geometry from orca_h2o_r2scan3c.inp (gCP = +0.001802230 Eh)
        vec![
            Atom::from_angstrom("O", [0.0, 0.0, 0.117790]).unwrap(),
            Atom::from_angstrom("H", [0.0, 0.755453, -0.471161]).unwrap(),
            Atom::from_angstrom("H", [0.0, -0.755453, -0.471161]).unwrap(),
        ]
    }

    fn c4h4s_bohr() -> Vec<Atom> {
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
    fn test_gcp_h2o_matches_orca_and_4pt_fd_gradients() {
        let gcp = GcpModel::r2scan3c();
        let h2o = h2o_bohr();
        let e_h2o = gcp.energy(&h2o).unwrap();
        println!("H2O gCP energy = {e_h2o:.12} Eh (ORCA ref = 0.001802230)");
        assert!(
            (e_h2o - 0.001802230).abs() < 1e-8,
            "H2O gCP mismatch vs ORCA: {e_h2o:.12}"
        );

        let h = 1e-4;
        for (name, mol) in [("H2O", h2o), ("C4H4S", c4h4s_bohr())] {
            let (_e0, g_ana) = gcp.energy_and_gradient(&mol, true).unwrap();
            let mut max_err = 0.0_f64;
            for i in 0..mol.len() {
                for q in 0..3 {
                    let eval_e = |delta: f64| -> f64 {
                        let mut m = mol.clone();
                        m[i].position_bohr[q] += delta;
                        gcp.energy(&m).unwrap()
                    };
                    let fd4 = (eval_e(-2.0 * h) - 8.0 * eval_e(-h) + 8.0 * eval_e(h) - eval_e(2.0 * h))
                        / (12.0 * h);
                    max_err = max_err.max((g_ana[i][q] - fd4).abs());
                }
            }
            println!("[FD4-gCP] {name} max|g_ana - g_fd4| = {max_err:.3e} Eh/Bohr");
            assert!(
                max_err < 1e-10,
                "gCP 4pt FD mismatch for {name}: {max_err:.3e}"
            );
        }
    }
}
