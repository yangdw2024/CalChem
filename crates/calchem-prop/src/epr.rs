//! Open-shell EPR magnetic resonance property calculators:
//! - Hyperfine coupling tensors $A^{(N)} = A_{\text{iso}}^{(N)} I_3 + A_{\text{SD}}^{(N)}$
//!   in both **MHz** and **Gauss** (Fermi contact + exact traceless 1e spin-dipolar EFG operator).
//! - Electronic $g$-tensor $g = g_e I_3 + \Delta g^{\text{RMC}} + \Delta g^{\text{GC}} + \Delta g^{\text{OZ/SOC}}$
//!   with $\Delta g$ decomposed in **ppm**.
//!
//! Uses CODATA 2018 fundamental physical constants and standard magnetic isotope $g_N$ factors.

use calchem_basis::BasisSet;
use calchem_int::boys::boys_batch;
use calchem_int::one_electron::compute_kinetic;
use calchem_int::primitive::{nuclear_vrr, GaussianPair};
use calchem_model::{CalcError, Molecule};
use calchem_tensor::Matrix2D;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// CODATA 2018 free-electron $g$-factor $g_e$.
pub const G_ELECTRON: f64 = 2.002_319_304_362_56;
/// CODATA 2018 fine-structure constant $\alpha = 1 / 137.035999084$.
pub const ALPHA_FS: f64 = 1.0 / 137.035_999_084;
/// CODATA 2018 $\alpha^2$ in atomic units.
pub const ALPHA_FS_SQ: f64 = ALPHA_FS * ALPHA_FS;

// CODATA 2018 SI constants for exact hyperfine unit conversion:
const MU_B_J_T: f64 = 9.274_010_078_3e-24;
const MU_N_J_T: f64 = 5.050_783_746_1e-27;
const H_PLANCK_J_S: f64 = 6.626_070_15e-34;
const A0_BOHR_M: f64 = 5.291_772_109_03e-11;
/// Conversion factor `1e-7 * mu_B * mu_N / (h * a0^3 * 1e6)` in MHz per (g_e * g_N * bohr^-3).
pub const HF_PREFACTOR_MHZ: f64 =
    1.0e-7 * MU_B_J_T * MU_N_J_T / (H_PLANCK_J_S * A0_BOHR_M * A0_BOHR_M * A0_BOHR_M * 1.0e6);
/// Conversion factor from MHz to Gauss: `1 G = (g_e * mu_B * 1e-4 T) / (h * 1e6 Hz)` MHz.
pub const MHZ_PER_GAUSS: f64 = G_ELECTRON * MU_B_J_T * 1.0e-4 / (H_PLANCK_J_S * 1.0e6);

/// Standard magnetic isotope nuclear spin and $g_N = \mu_N^{\text{iso}} / (\mu_N I)$ metadata.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct MagneticIsotope {
    pub symbol: &'static str,
    pub mass_number: u16,
    pub label: &'static str,
    /// Nuclear spin quantum number $I$.
    pub spin_i: f64,
    /// Nuclear $g$-factor $g_N$ (dimensionless, $\mu = g_N \mu_N I$).
    pub g_n: f64,
}

/// Returns the default most-abundant / standard EPR magnetic isotope for element `symbol`.
/// Values match IUPAC / ORCA 6.1.1 / NMR tables (sign included).
pub fn default_magnetic_isotope(symbol: &str) -> Option<MagneticIsotope> {
    match symbol.trim().to_ascii_lowercase().as_str() {
        "h" => Some(MagneticIsotope { symbol: "H", mass_number: 1, label: "1H", spin_i: 0.5, g_n: 5.585_694_689_3 }),
        "d" => Some(MagneticIsotope { symbol: "H", mass_number: 2, label: "2H", spin_i: 1.0, g_n: 0.857_438_233_8 }),
        "li" => Some(MagneticIsotope { symbol: "Li", mass_number: 7, label: "7Li", spin_i: 1.5, g_n: 2.170_951 }),
        "b" => Some(MagneticIsotope { symbol: "B", mass_number: 11, label: "11B", spin_i: 1.5, g_n: 1.792_433 }),
        "c" => Some(MagneticIsotope { symbol: "C", mass_number: 13, label: "13C", spin_i: 0.5, g_n: 1.404_823_6 }),
        "n" => Some(MagneticIsotope { symbol: "N", mass_number: 14, label: "14N", spin_i: 1.0, g_n: 0.403_761_00 }),
        "o" => Some(MagneticIsotope { symbol: "O", mass_number: 17, label: "17O", spin_i: 2.5, g_n: -0.757_516 }),
        "f" => Some(MagneticIsotope { symbol: "F", mass_number: 19, label: "19F", spin_i: 0.5, g_n: 5.257_736 }),
        "na" => Some(MagneticIsotope { symbol: "Na", mass_number: 23, label: "23Na", spin_i: 1.5, g_n: 1.478_436 }),
        "al" => Some(MagneticIsotope { symbol: "Al", mass_number: 27, label: "27Al", spin_i: 2.5, g_n: 1.456_601 }),
        "si" => Some(MagneticIsotope { symbol: "Si", mass_number: 29, label: "29Si", spin_i: 0.5, g_n: -1.110_58 }),
        "p" => Some(MagneticIsotope { symbol: "P", mass_number: 31, label: "31P", spin_i: 0.5, g_n: 2.263_20 }),
        "s" => Some(MagneticIsotope { symbol: "S", mass_number: 33, label: "33S", spin_i: 1.5, g_n: 0.429_214 }),
        "cl" => Some(MagneticIsotope { symbol: "Cl", mass_number: 35, label: "35Cl", spin_i: 1.5, g_n: 0.547_916 }),
        "v" => Some(MagneticIsotope { symbol: "V", mass_number: 51, label: "51V", spin_i: 3.5, g_n: 1.471_14 }),
        "mn" => Some(MagneticIsotope { symbol: "Mn", mass_number: 55, label: "55Mn", spin_i: 2.5, g_n: 1.381_9 }),
        "fe" => Some(MagneticIsotope { symbol: "Fe", mass_number: 57, label: "57Fe", spin_i: 0.5, g_n: 0.181_246 }),
        "co" => Some(MagneticIsotope { symbol: "Co", mass_number: 59, label: "59Co", spin_i: 3.5, g_n: 1.322_0 }),
        "cu" => Some(MagneticIsotope { symbol: "Cu", mass_number: 63, label: "63Cu", spin_i: 1.5, g_n: 1.484_0 }),
        "br" => Some(MagneticIsotope { symbol: "Br", mass_number: 79, label: "79Br", spin_i: 1.5, g_n: 1.404_266 }),
        "i" => Some(MagneticIsotope { symbol: "I", mass_number: 127, label: "127I", spin_i: 2.5, g_n: 1.125_308 }),
        _ => None,
    }
}

/// Looks up a magnetic isotope by explicit label (e.g. `"2H"`, `"15N"`, `"13C"`, `"127I"`).
pub fn magnetic_isotope_by_label(label: &str) -> Option<MagneticIsotope> {
    match label.trim().to_ascii_lowercase().as_str() {
        "1h" | "h" => default_magnetic_isotope("H"),
        "2h" | "d" => default_magnetic_isotope("D"),
        "13c" | "c" => default_magnetic_isotope("C"),
        "14n" | "n" => default_magnetic_isotope("N"),
        "15n" => Some(MagneticIsotope { symbol: "N", mass_number: 15, label: "15N", spin_i: 0.5, g_n: -0.566_378_4 }),
        "17o" | "o" => default_magnetic_isotope("O"),
        "19f" | "f" => default_magnetic_isotope("F"),
        "29si" | "si" => default_magnetic_isotope("Si"),
        "31p" | "p" => default_magnetic_isotope("P"),
        "33s" | "s" => default_magnetic_isotope("S"),
        "35cl" | "cl" => default_magnetic_isotope("Cl"),
        "79br" | "br" => default_magnetic_isotope("Br"),
        "127i" | "i" => default_magnetic_isotope("I"),
        _ => None,
    }
}

/// Per-nucleus hyperfine coupling tensor $A = A_{\text{iso}} I_3 + A_{\text{SD}}$.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HyperfineCoupling {
    pub atom_index: usize,
    pub symbol: String,
    pub isotope: String,
    pub spin_i: f64,
    pub g_n: f64,
    /// Unpaired spin density at nucleus $\rho^{\alpha-\beta}(\mathbf{R}_N)$ in $a_0^{-3}$.
    pub spin_density_at_nucleus: f64,
    /// Isotropic Fermi contact coupling $A_{\text{iso}}$ in MHz.
    pub a_iso_mhz: f64,
    /// Isotropic Fermi contact coupling $A_{\text{iso}}$ in Gauss.
    pub a_iso_gauss: f64,
    /// Total $3\times 3$ hyperfine tensor $A$ in MHz.
    pub tensor_mhz: [[f64; 3]; 3],
    /// Traceless dipolar tensor $A_{\text{SD}}$ in MHz.
    pub dipolar_tensor_mhz: [[f64; 3]; 3],
    /// Principal values of total $A$ tensor in MHz (sorted ascending by value).
    pub principal_mhz: [f64; 3],
    /// Principal values of total $A$ tensor in Gauss.
    pub principal_gauss: [f64; 3],
    /// Principal values of traceless dipolar tensor $T_{1,2,3}$ in MHz.
    pub dipolar_principal_mhz: [f64; 3],
    /// Principal values of traceless dipolar tensor $T_{1,2,3}$ in Gauss.
    pub dipolar_principal_gauss: [f64; 3],
}

/// Electronic $g$-tensor with exact relativistic breakdown in ppm.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GTensorResult {
    pub gauge_origin_bohr: [f64; 3],
    /// Full $3\times 3$ $g$-tensor ($g_e I_3 + \Delta g$).
    pub g_tensor: [[f64; 3]; 3],
    /// Principal values of symmetrized $g$-tensor (sorted ascending).
    pub g_principal: [f64; 3],
    /// Isotropic $g$-value $\frac{1}{3}\operatorname{Tr}(g)$.
    pub g_iso: f64,
    /// Total $\Delta g = g - g_e I_3$ in ppm.
    pub delta_g_ppm: [[f64; 3]; 3],
    /// Principal values of symmetrized $\Delta g$ in ppm.
    pub delta_g_principal_ppm: [f64; 3],
    /// Isotropic $\Delta g_{\text{iso}}$ in ppm.
    pub delta_g_iso_ppm: f64,
    /// Relativistic mass correction $\Delta g^{\text{RMC}}$ (isotropic) in ppm.
    pub rmc_ppm: f64,
    /// Diamagnetic gauge correction $\Delta g^{\text{GC}}$ $3\times 3$ tensor in ppm.
    pub gc_ppm: [[f64; 3]; 3],
    /// Isotropic $\Delta g^{\text{GC}}_{\text{iso}}$ in ppm.
    pub gc_iso_ppm: f64,
    /// Paramagnetic orbital-Zeeman / spin-orbit coupling $\Delta g^{\text{OZ/SOC}}$ $3\times 3$ tensor in ppm.
    pub oz_soc_ppm: [[f64; 3]; 3],
    /// Isotropic $\Delta g^{\text{OZ/SOC}}_{\text{iso}}$ in ppm.
    pub oz_soc_iso_ppm: f64,
}

/// Complete EPR magnetic resonance calculation output.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EprResult {
    pub method: String,
    pub basis: String,
    pub multiplicity: usize,
    pub spin_s: f64,
    pub s_squared: f64,
    pub g_tensor: GTensorResult,
    pub hyperfine_couplings: Vec<HyperfineCoupling>,
    pub cpks_iterations: usize,
    pub cpks_max_residual_inf: f64,
    pub gpu_kernel_invocations: usize,
    pub gpu_fallback_invocations: usize,
}

/// Computes symmetric eigenvalues (ascending) of a real symmetric 3x3 matrix via Jacobi rotations.
pub fn sym_eigh_3x3(mut a: [[f64; 3]; 3]) -> [f64; 3] {
    for _ in 0..32 {
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            let apq = a[p][q];
            if apq.abs() < 1e-16 {
                continue;
            }
            let app = a[p][p];
            let aqq = a[q][q];
            let tau = (aqq - app) / (2.0 * apq);
            let t = if tau >= 0.0 {
                1.0 / (tau + (1.0 + tau * tau).sqrt())
            } else {
                -1.0 / (-tau + (1.0 + tau * tau).sqrt())
            };
            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = t * c;
            for k in 0..3 {
                let akp = a[k][p];
                let akq = a[k][q];
                a[k][p] = c * akp - s * akq;
                a[k][q] = s * akp + c * akq;
            }
            for k in 0..3 {
                let apk = a[p][k];
                let aqk = a[q][k];
                a[p][k] = c * apk - s * aqk;
                a[q][k] = s * apk + c * aqk;
            }
        }
    }
    let mut vals = [a[0][0], a[1][1], a[2][2]];
    vals.sort_by(|x, y| x.total_cmp(y));
    vals
}

/// Returns the center of nuclear charge in Bohr (standard gauge origin for EPR `g`-tensors).
pub fn center_of_nuclear_charge(mol: &Molecule) -> [f64; 3] {
    let mut sum_z = 0.0f64;
    let mut com = [0.0f64; 3];
    for atom in &mol.atoms {
        let z = atom.z as f64;
        sum_z += z;
        for k in 0..3 {
            com[k] += z * atom.position_bohr[k];
        }
    }
    if sum_z > 0.0 {
        for v in &mut com {
            *v /= sum_z;
        }
    }
    com
}

/// Evaluates all contracted Cartesian AO basis functions at point `r_bohr`.
pub fn eval_ao_at_point(basis: &BasisSet, r_bohr: [f64; 3]) -> Vec<f64> {
    let mut vals = vec![0.0f64; basis.n_ao];
    for sh in &basis.shells {
        let dx = r_bohr[0] - sh.center[0];
        let dy = r_bohr[1] - sh.center[1];
        let dz = r_bohr[2] - sh.center[2];
        let r2 = dx * dx + dy * dy + dz * dz;
        let comps = sh.components();
        for (ia, &ca) in comps.iter().enumerate() {
            let ang = dx.powi(ca[0] as i32) * dy.powi(ca[1] as i32) * dz.powi(ca[2] as i32);
            if ang == 0.0 {
                continue;
            }
            let mut rad = 0.0f64;
            for (p_idx, p) in sh.primitives.iter().enumerate() {
                let norm = sh.primitive_norm_for(p_idx, ca);
                let ex = (-p.exponent * r2).exp();
                rad += p.coeff * norm * ex;
            }
            vals[sh.ao_offset + ia] = ang * rad;
        }
    }
    vals
}

/// Computes `+<chi_a | (r_axis - C_axis) / |r - C|^3 | chi_b>` via integration by parts:
/// `+<d_axis a | 1/r_C | b> + <a | 1/r_C | d_axis b> = -<chi_a chi_b | d/dr_axis (1/r_C)>`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn prim_v_deriv1_c(
    ca: [u8; 3],
    cb: [u8; 3],
    alpha: f64,
    beta: f64,
    axis: usize,
    pair: &GaussianPair,
    c: [f64; 3],
    boys_vals: &[f64],
) -> f64 {
    let mut sum = 0.0;
    let mut ap = ca;
    ap[axis] += 1;
    sum -= 2.0 * alpha * nuclear_vrr(ap, cb, 0, pair, c, boys_vals);
    if ca[axis] > 0 {
        let mut am = ca;
        am[axis] -= 1;
        sum += (ca[axis] as f64) * nuclear_vrr(am, cb, 0, pair, c, boys_vals);
    }
    let mut bp = cb;
    bp[axis] += 1;
    sum -= 2.0 * beta * nuclear_vrr(ca, bp, 0, pair, c, boys_vals);
    if cb[axis] > 0 {
        let mut bm = cb;
        bm[axis] -= 1;
        sum += (cb[axis] as f64) * nuclear_vrr(ca, bm, 0, pair, c, boys_vals);
    }
    sum
}

/// Evaluates `d^2 / (dC_p dC_q) <chi_a | 1/|r - C| | chi_b>` via exact translational invariance:
/// `D_p D_q I` where `D_p = -(d/dA_p + d/dB_p)` acts as `2*alpha*a^+ - a*a^-` on bra and
/// `2*beta*b^+ - b*b^-` on ket.
#[inline]
#[allow(clippy::too_many_arguments)]
fn prim_v_deriv2_c(
    ca: [u8; 3],
    cb: [u8; 3],
    alpha: f64,
    beta: f64,
    p: usize,
    q: usize,
    pair: &GaussianPair,
    c: [f64; 3],
    boys_vals: &[f64],
) -> f64 {
    let mut sum = 0.0;
    // Expand D_p on (ca, cb):
    let mut ap = ca;
    ap[p] += 1;
    sum += 2.0 * alpha * prim_v_deriv1_c(ap, cb, alpha, beta, q, pair, c, boys_vals);
    if ca[p] > 0 {
        let mut am = ca;
        am[p] -= 1;
        sum -= (ca[p] as f64) * prim_v_deriv1_c(am, cb, alpha, beta, q, pair, c, boys_vals);
    }
    let mut bp = cb;
    bp[p] += 1;
    sum += 2.0 * beta * prim_v_deriv1_c(ca, bp, alpha, beta, q, pair, c, boys_vals);
    let mut bm = cb;
    if cb[p] > 0 {
        bm[p] -= 1;
        sum -= (cb[p] as f64) * prim_v_deriv1_c(ca, bm, alpha, beta, q, pair, c, boys_vals);
    }
    -sum
}

/// Computes the exact 6 unique components `[xx, xy, xz, yy, yz, zz]` of the traceless
/// spin-dipolar integral matrix $\langle \mu | (3 r_{N,p} r_{N,q} - r_N^2 \delta_{pq}) / r_N^5 | \nu \rangle$
/// contracted directly with the spin density matrix `p_spin` (`n_ao x n_ao`).
pub fn contract_spin_dipolar_at_nucleus(
    basis: &BasisSet,
    p_spin: &Matrix2D,
    nuc_bohr: [f64; 3],
) -> [[f64; 3]; 3] {
    let n = basis.n_ao;
    let phi_n = eval_ao_at_point(basis, nuc_bohr);
    let n_shells = basis.shells.len();
    let pairs: Vec<(usize, usize)> = (0..n_shells)
        .flat_map(|i| (i..n_shells).map(move |j| (i, j)))
        .collect();

    let comp_pairs = [(0usize, 0usize), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];

    let totals = pairs
        .par_iter()
        .fold(
            || [0.0f64; 6],
            |mut acc, &(i, j)| {
                let sh_a = &basis.shells[i];
                let sh_b = &basis.shells[j];
                let comps_a = sh_a.components();
                let comps_b = sh_b.components();
                let mult = if i == j { 1.0 } else { 2.0 };
                let max_m = (sh_a.shell_type.angular_momentum()
                    + sh_b.shell_type.angular_momentum()
                    + 2) as usize;
                let mut boys_vals = [0.0f64; 20];

                // Pre-check if spin density block is nonzero
                let mut p_max = 0.0f64;
                for ia in 0..comps_a.len() {
                    for ib in 0..comps_b.len() {
                        p_max = p_max.max(p_spin.get(sh_a.ao_offset + ia, sh_b.ao_offset + ib).abs());
                    }
                }
                if p_max < 1e-16 {
                    return acc;
                }

                for (pa_idx, pa) in sh_a.primitives.iter().enumerate() {
                    let mut wa = [0.0f64; 15];
                    for (ia, &ca) in comps_a.iter().enumerate() {
                        wa[ia] = pa.coeff * sh_a.primitive_norm_for(pa_idx, ca);
                    }
                    for (pb_idx, pb) in sh_b.primitives.iter().enumerate() {
                        let pair =
                            GaussianPair::new(pa.exponent, sh_a.center, pb.exponent, sh_b.center);
                        if pair.kab < 1e-18 {
                            continue;
                        }
                        let mut wb = [0.0f64; 15];
                        for (ib, &cb) in comps_b.iter().enumerate() {
                            wb[ib] = pb.coeff * sh_b.primitive_norm_for(pb_idx, cb);
                        }
                        let dx = pair.p[0] - nuc_bohr[0];
                        let dy = pair.p[1] - nuc_bohr[1];
                        let dz = pair.p[2] - nuc_bohr[2];
                        let pc2 = dx * dx + dy * dy + dz * dz;
                        boys_batch(max_m, pair.gamma * pc2, &mut boys_vals[..=max_m]);

                        for (ia, &ca) in comps_a.iter().enumerate() {
                            let mu = sh_a.ao_offset + ia;
                            for (ib, &cb) in comps_b.iter().enumerate() {
                                let nu = sh_b.ao_offset + ib;
                                let p_w = mult * p_spin.get(mu, nu) * wa[ia] * wb[ib];
                                if p_w.abs() < 1e-18 {
                                    continue;
                                }
                                for (k, &(p, q)) in comp_pairs.iter().enumerate() {
                                    let v2 = prim_v_deriv2_c(
                                        ca,
                                        cb,
                                        pa.exponent,
                                        pb.exponent,
                                        p,
                                        q,
                                        &pair,
                                        nuc_bohr,
                                        &boys_vals[..=max_m],
                                    );
                                    acc[k] += p_w * v2;
                                }
                            }
                        }
                    }
                }
                acc
            },
        )
        .reduce(
            || [0.0f64; 6],
            |mut a, b| {
                for k in 0..6 {
                    a[k] += b[k];
                }
                a
            },
        );

    // Add contact delta term +(4*pi/3) * delta_pq * rho_spin(R_N) to remove trace of EFG
    let mut rho_n = 0.0f64;
    for mu in 0..n {
        let pm = phi_n[mu];
        if pm == 0.0 {
            continue;
        }
        for nu in 0..n {
            rho_n += p_spin.get(mu, nu) * pm * phi_n[nu];
        }
    }
    let delta_corr = (4.0 * std::f64::consts::PI / 3.0) * rho_n;
    let xx = totals[0] + delta_corr;
    let xy = totals[1];
    let xz = totals[2];
    let yy = totals[3] + delta_corr;
    let yz = totals[4];
    let zz = totals[5] + delta_corr;
    // Project residual floating-point trace strictly to 0
    let tr3 = (xx + yy + zz) / 3.0;
    [
        [xx - tr3, xy, xz],
        [xy, yy - tr3, yz],
        [xz, yz, zz - tr3],
    ]
}

/// Computes the exact hyperfine coupling tensors for all magnetic nuclei in `mol`
/// from the converged spin density matrix `p_spin = P^alpha - P^beta` (`n_ao x n_ao`).
pub fn compute_hyperfine_couplings(
    mol: &Molecule,
    basis: &BasisSet,
    p_spin: &Matrix2D,
    spin_s: f64,
) -> Result<Vec<HyperfineCoupling>, CalcError> {
    if !spin_s.is_finite() || spin_s <= 0.0 {
        return Err(CalcError::UnsupportedMethod(
            "EPR hyperfine coupling requires an open-shell state with S > 0 (multiplicity >= 2)"
                .into(),
        ));
    }
    let n = basis.n_ao;
    let mut results = Vec::new();
    let fc_factor_base = (4.0 * std::f64::consts::PI / 3.0) * G_ELECTRON * HF_PREFACTOR_MHZ / spin_s;
    let sd_factor_base = 0.5 * G_ELECTRON * HF_PREFACTOR_MHZ / spin_s;

    for (idx, atom) in mol.atoms.iter().enumerate() {
        let Some(iso) = default_magnetic_isotope(&atom.symbol) else {
            continue;
        };
        let phi_n = eval_ao_at_point(basis, atom.position_bohr);
        let mut rho_spin = 0.0f64;
        for mu in 0..n {
            let pm = phi_n[mu];
            if pm == 0.0 {
                continue;
            }
            for nu in 0..n {
                rho_spin += p_spin.get(mu, nu) * pm * phi_n[nu];
            }
        }
        let a_iso_mhz = fc_factor_base * iso.g_n * rho_spin;
        let a_iso_gauss = a_iso_mhz / MHZ_PER_GAUSS;

        let sd_raw = contract_spin_dipolar_at_nucleus(basis, p_spin, atom.position_bohr);
        let sd_scale = sd_factor_base * iso.g_n;
        let mut dip_mhz = [[0.0f64; 3]; 3];
        let mut tot_mhz = [[0.0f64; 3]; 3];
        for r in 0..3 {
            for c in 0..3 {
                dip_mhz[r][c] = sd_scale * sd_raw[r][c];
                tot_mhz[r][c] = dip_mhz[r][c] + if r == c { a_iso_mhz } else { 0.0 };
            }
        }
        let dip_princ = sym_eigh_3x3(dip_mhz);
        let tot_princ = sym_eigh_3x3(tot_mhz);

        results.push(HyperfineCoupling {
            atom_index: idx,
            symbol: atom.symbol.clone(),
            isotope: iso.label.to_string(),
            spin_i: iso.spin_i,
            g_n: iso.g_n,
            spin_density_at_nucleus: rho_spin,
            a_iso_mhz,
            a_iso_gauss,
            tensor_mhz: tot_mhz,
            dipolar_tensor_mhz: dip_mhz,
            principal_mhz: tot_princ,
            principal_gauss: tot_princ.map(|v| v / MHZ_PER_GAUSS),
            dipolar_principal_mhz: dip_princ,
            dipolar_principal_gauss: dip_princ.map(|v| v / MHZ_PER_GAUSS),
        });
    }
    Ok(results)
}

/// Computes the isotropic relativistic mass correction $\Delta g^{\text{RMC}}$ in ppm:
/// $$\Delta g^{\text{RMC}} = -\frac{g_e \alpha^2}{2 S} \operatorname{Tr}(P^{\alpha-\beta} T) \times 10^6.$$
pub fn compute_delta_g_rmc_ppm(basis: &BasisSet, p_spin: &Matrix2D, spin_s: f64) -> f64 {
    let t_mat = compute_kinetic(basis);
    let n = basis.n_ao;
    let mut tr = 0.0f64;
    for i in 0..n * n {
        tr += p_spin.data[i] * t_mat.data[i];
    }
    -G_ELECTRON * (0.5 * ALPHA_FS_SQ / spin_s) * tr * 1.0e6
}

/// Computes the 1-electron diamagnetic gauge correction tensor $\Delta g^{\text{GC}(1e)}$ in ppm
/// relative to `gauge_origin_bohr`:
/// $$\Delta g^{\text{GC}}_{pq} = \frac{\alpha^2}{4 S} \sum_A Z_{A,\text{eff}} \sum_{\mu\nu} P^{\alpha-\beta}_{\mu\nu}
/// \left\langle \mu \left| \frac{(\mathbf{r}-\mathbf{R}_G)\cdot(\mathbf{r}-\mathbf{R}_A)\delta_{pq} - (r_p - R_{G,p})(r_q - R_{A,q})}{|\mathbf{r}-\mathbf{R}_A|^3} \right| \nu \right\rangle \times 10^6.$$
pub fn compute_delta_g_gc_1e_ppm(
    mol: &Molecule,
    basis: &BasisSet,
    p_spin: &Matrix2D,
    spin_s: f64,
    gauge_origin_bohr: [f64; 3],
) -> [[f64; 3]; 3] {
    let charges: Vec<f64> = (0..mol.atoms.len())
        .map(|i| basis.effective_nuclear_charge(mol, i))
        .collect();
    let n_shells = basis.shells.len();
    let pairs: Vec<(usize, usize)> = (0..n_shells)
        .flat_map(|i| (i..n_shells).map(move |j| (i, j)))
        .collect();

    let gc_raw = pairs
        .par_iter()
        .fold(
            || [[0.0f64; 3]; 3],
            |mut acc, &(i, j)| {
                let sh_a = &basis.shells[i];
                let sh_b = &basis.shells[j];
                let comps_a = sh_a.components();
                let comps_b = sh_b.components();
                let mult = if i == j { 1.0 } else { 2.0 };
                let max_m = (sh_a.shell_type.angular_momentum()
                    + sh_b.shell_type.angular_momentum()
                    + 2) as usize;
                let mut boys_vals = [0.0f64; 20];

                let mut p_max = 0.0f64;
                for ia in 0..comps_a.len() {
                    for ib in 0..comps_b.len() {
                        p_max = p_max.max(p_spin.get(sh_a.ao_offset + ia, sh_b.ao_offset + ib).abs());
                    }
                }
                if p_max < 1e-16 {
                    return acc;
                }

                // Shift vector B - R_G so (r_k - R_{G,k}) = (r_k - B_k) + (B_k - R_{G,k})
                let b_minus_g = [
                    sh_b.center[0] - gauge_origin_bohr[0],
                    sh_b.center[1] - gauge_origin_bohr[1],
                    sh_b.center[2] - gauge_origin_bohr[2],
                ];

                for (pa_idx, pa) in sh_a.primitives.iter().enumerate() {
                    let mut wa = [0.0f64; 15];
                    for (ia, &ca) in comps_a.iter().enumerate() {
                        wa[ia] = pa.coeff * sh_a.primitive_norm_for(pa_idx, ca);
                    }
                    for (pb_idx, pb) in sh_b.primitives.iter().enumerate() {
                        let pair =
                            GaussianPair::new(pa.exponent, sh_a.center, pb.exponent, sh_b.center);
                        if pair.kab < 1e-18 {
                            continue;
                        }
                        let mut wb = [0.0f64; 15];
                        for (ib, &cb) in comps_b.iter().enumerate() {
                            wb[ib] = pb.coeff * sh_b.primitive_norm_for(pb_idx, cb);
                        }
                        for (atom, &z_a) in mol.atoms.iter().zip(charges.iter()) {
                            if z_a == 0.0 {
                                continue;
                            }
                            let c = atom.position_bohr;
                            let pc = [pair.p[0] - c[0], pair.p[1] - c[1], pair.p[2] - c[2]];
                            let pc2 = pc[0] * pc[0] + pc[1] * pc[1] + pc[2] * pc[2];
                            boys_batch(max_m, pair.gamma * pc2, &mut boys_vals[..=max_m]);

                            for (ia, &ca) in comps_a.iter().enumerate() {
                                let mu = sh_a.ao_offset + ia;
                                for (ib, &cb) in comps_b.iter().enumerate() {
                                    let nu = sh_b.ao_offset + ib;
                                    let p_w = mult * z_a * p_spin.get(mu, nu) * wa[ia] * wb[ib];
                                    if p_w.abs() < 1e-18 {
                                        continue;
                                    }
                                    // M[p][q] = <mu | (r_p - R_G_p) * (r_q - R_A_q) / |r - R_A|^3 | nu>
                                    // Note: d/dR_A_q (1/r_A) = +(r_q - R_A_q) / r_A^3
                                    let mut m_pq = [[0.0f64; 3]; 3];
                                    for p in 0..3 {
                                        let mut bp = cb;
                                        bp[p] += 1;
                                        for q in 0..3 {
                                            let e0 = prim_v_deriv1_c(
                                                ca,
                                                cb,
                                                pa.exponent,
                                                pb.exponent,
                                                q,
                                                &pair,
                                                c,
                                                &boys_vals[..=max_m],
                                            );
                                            let e1 = prim_v_deriv1_c(
                                                ca,
                                                bp,
                                                pa.exponent,
                                                pb.exponent,
                                                q,
                                                &pair,
                                                c,
                                                &boys_vals[..=max_m],
                                            );
                                            m_pq[p][q] = e1 + b_minus_g[p] * e0;
                                        }
                                    }
                                    let trace = m_pq[0][0] + m_pq[1][1] + m_pq[2][2];
                                    for p in 0..3 {
                                        for q in 0..3 {
                                            let val = if p == q {
                                                trace - m_pq[p][q]
                                            } else {
                                                -m_pq[p][q]
                                            };
                                            acc[p][q] += p_w * val;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                acc
            },
        )
        .reduce(
            || [[0.0f64; 3]; 3],
            |mut a, b| {
                for r in 0..3 {
                    for c in 0..3 {
                        a[r][c] += b[r][c];
                    }
                }
                a
            },
        );

    let pref = (ALPHA_FS_SQ / (4.0 * spin_s)) * 1.0e6;
    let mut out = [[0.0f64; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = pref * gc_raw[r][c];
        }
    }
    out
}

/// Assembles `GTensorResult` from the three decomposed contributions (all in ppm).
pub fn build_g_tensor_result(
    gauge_origin_bohr: [f64; 3],
    rmc_ppm: f64,
    gc_ppm: [[f64; 3]; 3],
    oz_soc_ppm: [[f64; 3]; 3],
) -> GTensorResult {
    let mut delta_g_ppm = [[0.0f64; 3]; 3];
    let mut sym_dg = [[0.0f64; 3]; 3];
    let mut g_tensor = [[0.0f64; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            let d = gc_ppm[r][c] + oz_soc_ppm[r][c] + if r == c { rmc_ppm } else { 0.0 };
            delta_g_ppm[r][c] = d;
            g_tensor[r][c] = d * 1.0e-6 + if r == c { G_ELECTRON } else { 0.0 };
        }
    }
    for r in 0..3 {
        for c in 0..3 {
            sym_dg[r][c] = 0.5 * (delta_g_ppm[r][c] + delta_g_ppm[c][r]);
        }
    }
    let delta_g_principal_ppm = sym_eigh_3x3(sym_dg);
    let g_principal = delta_g_principal_ppm.map(|d| G_ELECTRON + d * 1.0e-6);
    let gc_iso_ppm = (gc_ppm[0][0] + gc_ppm[1][1] + gc_ppm[2][2]) / 3.0;
    let oz_soc_iso_ppm = (oz_soc_ppm[0][0] + oz_soc_ppm[1][1] + oz_soc_ppm[2][2]) / 3.0;
    let delta_g_iso_ppm = rmc_ppm + gc_iso_ppm + oz_soc_iso_ppm;
    let g_iso = G_ELECTRON + delta_g_iso_ppm * 1.0e-6;

    GTensorResult {
        gauge_origin_bohr,
        g_tensor,
        g_principal,
        g_iso,
        delta_g_ppm,
        delta_g_principal_ppm,
        delta_g_iso_ppm,
        rmc_ppm,
        gc_ppm,
        gc_iso_ppm,
        oz_soc_ppm,
        oz_soc_iso_ppm,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use calchem_model::Atom;

    #[test]
    fn test_h_atom_exact_fermi_contact_and_rmc_gc() {
        // Construct an accurate uncontracted 1s-like basis for H atom (exact 1s energy -0.5 Eh)
        let h_mol = Molecule::new(vec![Atom::from_bohr("H", [0.0, 0.0, 0.0]).unwrap()], 0, 2);
        let bs = BasisSet::from_name("cc-pvtz", &h_mol).unwrap();
        let mut opts = calchem_model::ScfOptions::default();
        opts.conv_energy = 1e-11;
        opts.conv_density = 1e-10;
        let wfn = calchem_scf::uhf(&h_mol, &bs, &opts).unwrap();
        let p_spin = Matrix2D {
            rows: bs.n_ao,
            cols: bs.n_ao,
            data: wfn
                .density_alpha
                .iter()
                .zip(&wfn.density_beta)
                .map(|(a, b)| a - b)
                .collect(),
        };
        let hf = compute_hyperfine_couplings(&h_mol, &bs, &p_spin, 0.5).unwrap();
        assert_eq!(hf.len(), 1);
        // cc-pVTZ slightly underestimates cusp rho(0), typically ~1300-1430 MHz (exact 1420.4 MHz)
        assert!(
            hf[0].a_iso_mhz > 1200.0 && hf[0].a_iso_mhz < 1500.0,
            "H atom A_iso = {} MHz out of physical range",
            hf[0].a_iso_mhz
        );
        // By spherical symmetry, dipolar tensor must vanish identically
        let max_dip = hf[0]
            .dipolar_principal_mhz
            .iter()
            .map(|v| v.abs())
            .fold(0.0f64, f64::max);
        assert!(max_dip < 1e-6, "H 1s dipolar tensor non-zero: {max_dip}");

        // Check RMC + GC sum against exact Dirac 1s shift: -2/3 * alpha^2 = -35.50 ppm
        let rmc = compute_delta_g_rmc_ppm(&bs, &p_spin, 0.5);
        let gc = compute_delta_g_gc_1e_ppm(&h_mol, &bs, &p_spin, 0.5, [0.0, 0.0, 0.0]);
        let sum_iso = rmc + (gc[0][0] + gc[1][1] + gc[2][2]) / 3.0;
        assert!(
            (rmc - (-53.31)).abs() < 2.0,
            "H 1s RMC = {rmc:.2} ppm (expected ~ -53.31)"
        );
        assert!(
            (sum_iso - (-35.50)).abs() < 2.0,
            "H 1s RMC+GC = {sum_iso:.2} ppm (expected ~ -35.50)"
        );
    }

    #[test]
    fn test_spin_dipolar_pz_exact_analytical() {
        // Normalized single Gaussian p_z primitive with alpha = 1.0:
        // <p_z | (3z^2 - r^2)/r^5 | p_z> = (4/5) * <r^-3>
        // For p_z = N * z * exp(-a*r^2), N^2 = 4*a * (2a/pi)^(3/2).
        // <r^-3> = N^2 * (4*pi/3) * int_0^inf r^1 * exp(-2a*r^2) dr = N^2 * (4*pi/3) * 1/(4a) = (4*pi/3)*(2a/pi)^(3/2)
        // Exact analytical value = (4/5) * (4*pi/3) * (2*alpha/pi)^(3/2)
        let alpha = 1.0_f64;
        let h_mol = Molecule::new(vec![Atom::from_bohr("C", [0.0, 0.0, 0.0]).unwrap()], 0, 1);
        let bs = BasisSet {
            name: "test-p".into(),
            shells: vec![calchem_basis::Shell {
                atom_index: 0,
                center: [0.0, 0.0, 0.0],
                shell_type: calchem_basis::ShellType::P,
                primitives: vec![calchem_basis::Primitive {
                    exponent: alpha,
                    coeff: 1.0,
                    raw_coeff: 1.0,
                    norm: calchem_basis::primitive_norm(alpha, [1, 0, 0]),
                }],
                ao_offset: 0,
            }],
            n_ao: 3,
            core_electrons: vec![0],
            ecp_potentials: Vec::new(),
        };
        let mut p_spin = Matrix2D::zeros(3, 3);
        p_spin.set(2, 2, 1.0); // pure p_z
        let sd = contract_spin_dipolar_at_nucleus(&bs, &p_spin, [0.0, 0.0, 0.0]);
        let exact_r_m3 = (4.0 * std::f64::consts::PI / 3.0) * (2.0 * alpha / std::f64::consts::PI).powf(1.5);
        let exact_zz = 0.8 * exact_r_m3;
        let exact_xx = -0.4 * exact_r_m3;
        assert!((sd[2][2] - exact_zz).abs() < 1e-11, "sd_zz={} vs exact={}", sd[2][2], exact_zz);
        assert!((sd[0][0] - exact_xx).abs() < 1e-11, "sd_xx={} vs exact={}", sd[0][0], exact_xx);
        assert!((sd[1][1] - exact_xx).abs() < 1e-11, "sd_yy={} vs exact={}", sd[1][1], exact_xx);
        assert!(sd[0][1].abs() < 1e-13 && sd[0][2].abs() < 1e-13 && sd[1][2].abs() < 1e-13);
        let _ = h_mol;
    }
}
