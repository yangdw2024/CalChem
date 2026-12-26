//! Production-grade Gaussian v3 formatted checkpoint (`.fchk`) exporter.
//!
//! Supports:
//! - `RHF` / `RKS` (`ScfWavefunction`) and `UHF` / `UKS` (`UhfWavefunction`)
//! - Cartesian `6D/10F` (Gaussian component ordering permutation)
//! - Pure spherical harmonic `5D/7F` (`Shell types = -2 / -3` with exact closed-form
//!   block-diagonal inverse projection $C_{\text{sph}} = (T^T T)^{-1} T^T C_{\text{cart}}$)
//! - Canonical orthogonalization rank reduction (`Number of independent functions` $n_{\text{mo}} < n_{\text{bf}}$)
//! - Effective Core Potentials (`Nuclear charges` $= Z_{\text{eff}}$ and valence electron counts)
//! - `Total SCF Density` and (for unrestricted) `Spin SCF Density` lower-triangle blocks
//! - Atomic write-to-temp-and-rename delivery (`write_fchk_atomic`)

use std::fmt::Write as _;
use std::path::Path;

use calchem_basis::spherical::shell_cart_to_sph;
use calchem_basis::{BasisSet, ShellType};
use calchem_model::{CalcError, Molecule, ScfWavefunction, UhfWavefunction};

use crate::{compute_dipole, AU_TO_DEBYE};

/// Metadata header fields for Gaussian v3 `.fchk` export.
#[derive(Debug, Clone)]
pub struct FchkMetadata {
    /// Line 1 title (truncated to 72 ASCII characters if longer).
    pub title: String,
    /// Job type token on line 2 (e.g. `"SP"`, `"Force"`, `"FOpt"`, `"TD"`).
    pub job_type: String,
    /// Method token on line 2 (e.g. `"RB3LYP"`, `"UB3LYP"`, `"RHF"`, `"UHF"`).
    pub method_label: String,
    /// Basis set display name on line 2 (e.g. `"6-31G(d,p)"`, `"def2-TZVP"`).
    pub basis_name: String,
    /// Whether the wavefunction was solved in the pure spherical `5D/7F` subspace.
    pub spherical: bool,
    /// Optional total energy override (Hartree), e.g., when dispersion or solvation is added.
    pub total_energy_hartree: Option<f64>,
    /// Optional relaxed excited-state total density (`P_0 + P_Delta`, Cartesian `n_ao x n_ao`)
    /// written as `Total CI Density` and used for `Dipole Moment` (matching G16 `Density=Current`).
    pub ci_total_density_cart: Option<Vec<f64>>,
    /// Optional relaxed excited-state spin density (`P_alpha - P_beta`, Cartesian `n_ao x n_ao`)
    /// written as `Spin CI Density` for open-shell excited states.
    pub ci_spin_density_cart: Option<Vec<f64>>,
}

impl Default for FchkMetadata {
    fn default() -> Self {
        Self {
            title: "CalChem Wavefunction".to_string(),
            job_type: "SP".to_string(),
            method_label: "RHF".to_string(),
            basis_name: "STO-3G".to_string(),
            spherical: false,
            total_energy_hartree: None,
            ci_total_density_cart: None,
            ci_spin_density_cart: None,
        }
    }
}

/// Borrowed reference to a converged restricted or unrestricted SCF wavefunction.
pub enum FchkWavefunction<'a> {
    Restricted(&'a ScfWavefunction),
    Unrestricted(&'a UhfWavefunction),
}

/// Gaussian Cartesian component permutation from CalChem lexicographic order.
///
/// Maps `gaussian_idx -> calchem_idx`:
/// - `S`: `[0]`
/// - `P`: `[x, y, z]` -> `[0, 1, 2]`
/// - `D (6D)`: `[xx, yy, zz, xy, xz, yz]` from `[xx, xy, xz, yy, yz, zz]` -> `[0, 3, 5, 1, 2, 4]`
/// - `F (10F)`: `[xxx, yyy, zzz, xyy, xxy, xxz, xzz, yzz, yyz, xyz]`
///   from `[xxx, xxy, xxz, xyy, xyz, xzz, yyy, yyz, yzz, zzz]`
///   -> `[0, 6, 9, 3, 1, 2, 5, 8, 7, 4]`
fn gaussian_cartesian_perm(st: ShellType) -> &'static [usize] {
    match st {
        ShellType::S => &[0],
        ShellType::P => &[0, 1, 2],
        ShellType::D => &[0, 3, 5, 1, 2, 4],
        ShellType::F => &[0, 6, 9, 3, 1, 2, 5, 8, 7, 4],
        // Gaussian G (15G): [zzzz, yzzz, yyzz, yyyz, yyyy, xzzz, xyzz, xyyz, xyyy, xxzz, xxyz, xxyy, xxxz, xxxy, xxxx]
        ShellType::G => &[14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
    }
}

/// Computes the exact Moore-Penrose left inverse $P = (T^T T)^{-1} T^T$ (`n_sph x n_cart`, row-major)
/// for a single shell's Cartesian-to-spherical transformation matrix $T$ (`n_cart x n_sph`).
///
/// Since $C_{\text{cart}} = T C_{\text{sph}}$ and $T$ has full column rank,
/// $C_{\text{sph}} = P C_{\text{cart}}$ recovers the exact spherical MO coefficients to machine precision.
pub(crate) fn shell_cart_to_sph_pinv(st: ShellType) -> (usize, usize, Vec<f64>) {
    let (nc, ns, t) = shell_cart_to_sph(st);
    // Form Gram matrix G = T^T * T (ns x ns)
    let mut g = vec![0.0_f64; ns * ns];
    for p in 0..ns {
        for q in 0..ns {
            let mut sum = 0.0;
            for r in 0..nc {
                sum += t[r * ns + p] * t[r * ns + q];
            }
            g[p * ns + q] = sum;
        }
    }

    // Invert small ns x ns (ns <= 7) symmetric positive-definite Gram matrix via Gauss-Jordan
    let mut aug = vec![0.0_f64; ns * (2 * ns)];
    for i in 0..ns {
        for j in 0..ns {
            aug[i * 2 * ns + j] = g[i * ns + j];
        }
        aug[i * 2 * ns + ns + i] = 1.0;
    }
    for col in 0..ns {
        let mut pivot_row = col;
        let mut max_val = aug[col * 2 * ns + col].abs();
        for r in (col + 1)..ns {
            let v = aug[r * 2 * ns + col].abs();
            if v > max_val {
                max_val = v;
                pivot_row = r;
            }
        }
        if pivot_row != col {
            for c in 0..(2 * ns) {
                aug.swap(col * 2 * ns + c, pivot_row * 2 * ns + c);
            }
        }
        let diag = aug[col * 2 * ns + col];
        for c in 0..(2 * ns) {
            aug[col * 2 * ns + c] /= diag;
        }
        for r in 0..ns {
            if r == col {
                continue;
            }
            let fac = aug[r * 2 * ns + col];
            if fac != 0.0 {
                for c in 0..(2 * ns) {
                    aug[r * 2 * ns + c] -= fac * aug[col * 2 * ns + c];
                }
            }
        }
    }

    // P = G^{-1} * T^T (ns x nc)
    let mut pinv = vec![0.0_f64; ns * nc];
    for i in 0..ns {
        for r in 0..nc {
            let mut sum = 0.0;
            for k in 0..ns {
                let g_inv_ik = aug[i * 2 * ns + ns + k];
                sum += g_inv_ik * t[r * ns + k];
            }
            pinv[i * nc + r] = sum;
        }
    }
    (ns, nc, pinv)
}

struct ShellTransform {
    cart_off: usize,
    out_off: usize,
    n_cart: usize,
    n_out: usize,
    /// `n_out x n_cart` row-major linear map from CalChem Cartesian AOs to `.fchk` AOs.
    /// For Cartesian mode this is a permutation matrix; for spherical mode it is `(T^T T)^{-1} T^T`.
    mat: Vec<f64>,
}

fn build_shell_transforms(basis: &BasisSet, spherical: bool) -> (usize, Vec<ShellTransform>) {
    let mut out_off = 0usize;
    let mut blocks = Vec::with_capacity(basis.shells.len());
    for sh in &basis.shells {
        if spherical {
            let (ns, nc, pinv) = shell_cart_to_sph_pinv(sh.shell_type);
            blocks.push(ShellTransform {
                cart_off: sh.ao_offset,
                out_off,
                n_cart: nc,
                n_out: ns,
                mat: pinv,
            });
            out_off += ns;
        } else {
            let perm = gaussian_cartesian_perm(sh.shell_type);
            let nc = perm.len();
            let mut mat = vec![0.0_f64; nc * nc];
            for (g_idx, &c_idx) in perm.iter().enumerate() {
                mat[g_idx * nc + c_idx] = 1.0;
            }
            blocks.push(ShellTransform {
                cart_off: sh.ao_offset,
                out_off,
                n_cart: nc,
                n_out: nc,
                mat,
            });
            out_off += nc;
        }
    }
    (out_off, blocks)
}

/// Transforms `C_cart` (`n_cart x n_mo`, row-major with row stride `stride`) into
/// Gaussian `.fchk` AO-basis MO coefficients stored in **column-major** (MO-major) order:
/// `out[i * n_bf + mu] = C_out[mu, i]` for `i in 0..n_mo`, `mu in 0..n_bf`.
fn transform_mo_coefficients(
    c_cart: &[f64],
    stride: usize,
    n_mo: usize,
    n_bf: usize,
    blocks: &[ShellTransform],
) -> Vec<f64> {
    let mut out = vec![0.0_f64; n_bf * n_mo];
    for blk in blocks {
        for i in 0..n_mo {
            let mo_base = i * n_bf + blk.out_off;
            for s in 0..blk.n_out {
                let row_base = s * blk.n_cart;
                let mut sum = 0.0;
                for r in 0..blk.n_cart {
                    let w = blk.mat[row_base + r];
                    if w != 0.0 {
                        sum += w * c_cart[(blk.cart_off + r) * stride + i];
                    }
                }
                out[mo_base + s] = sum;
            }
        }
    }
    out
}

/// Transforms symmetric AO density matrix `P_cart` (`n_cart x n_cart`, row-major) into
/// `P_out = M * P_cart * M^T` and packs its lower triangle (`mu = 0..n_bf`, `nu = 0..=mu`).
fn transform_density_lower_triangle(
    p_cart: &[f64],
    n_cart: usize,
    n_bf: usize,
    blocks: &[ShellTransform],
) -> Vec<f64> {
    // Step 1: tmp = M * P_cart (n_bf x n_cart)
    let mut tmp = vec![0.0_f64; n_bf * n_cart];
    for blk in blocks {
        for s in 0..blk.n_out {
            let dst_row = (blk.out_off + s) * n_cart;
            let m_row = s * blk.n_cart;
            for r in 0..blk.n_cart {
                let w = blk.mat[m_row + r];
                if w != 0.0 {
                    let src_row = (blk.cart_off + r) * n_cart;
                    for col in 0..n_cart {
                        tmp[dst_row + col] += w * p_cart[src_row + col];
                    }
                }
            }
        }
    }

    // Step 2: P_out = tmp * M^T (n_bf x n_bf), storing only lower triangle (mu >= nu)
    let mut lt = Vec::with_capacity(n_bf * (n_bf + 1) / 2);
    for blk_a in blocks {
        for sa in 0..blk_a.n_out {
            let mu = blk_a.out_off + sa;
            let tmp_row = mu * n_cart;
            for blk_b in blocks {
                if blk_b.out_off > mu {
                    break;
                }
                for sb in 0..blk_b.n_out {
                    let nu = blk_b.out_off + sb;
                    if nu > mu {
                        break;
                    }
                    let mb_row = sb * blk_b.n_cart;
                    let mut sum = 0.0;
                    for rb in 0..blk_b.n_cart {
                        let w = blk_b.mat[mb_row + rb];
                        if w != 0.0 {
                            sum += tmp[tmp_row + blk_b.cart_off + rb] * w;
                        }
                    }
                    lt.push(sum);
                }
            }
        }
    }
    lt
}

/// Formats a floating-point value in exact Fortran `1PE{width}.{prec}` style with 2-digit exponent.
fn format_fchk_float(val: f64, width: usize, prec: usize) -> String {
    let clean = if !val.is_finite() || val.abs() < 1e-99 {
        0.0
    } else {
        val
    };
    let s = format!("{clean:.*E}", prec);
    // Rust emits e.g. "1.23456789E0" or "-1.23456789E-1" or "1.23456789E12"
    let (mantissa, exp_part) = s.split_once('E').unwrap_or((&s, "0"));
    let exp_val: i32 = exp_part.parse().unwrap_or(0);
    let sign = if exp_val < 0 { '-' } else { '+' };
    let exp_abs = exp_val.abs();
    let formatted = format!("{mantissa}E{sign}{exp_abs:02}");
    format!("{formatted:>width$}")
}

fn write_scalar_i(out: &mut String, label: &str, val: i64) {
    let _ = writeln!(out, "{label:<43}I{val:>17}");
}

fn write_scalar_r(out: &mut String, label: &str, val: f64) {
    let formatted = format_fchk_float(val, 22, 15);
    let _ = writeln!(out, "{label:<43}R     {formatted}");
}

fn write_array_i(out: &mut String, label: &str, vals: &[i64]) {
    let _ = writeln!(out, "{label:<43}I   N={:>12}", vals.len());
    for chunk in vals.chunks(6) {
        for &v in chunk {
            let _ = write!(out, "{v:>12}");
        }
        out.push('\n');
    }
}

fn write_array_r(out: &mut String, label: &str, vals: &[f64]) {
    let _ = writeln!(out, "{label:<43}R   N={:>12}", vals.len());
    for chunk in vals.chunks(5) {
        for &v in chunk {
            out.push_str(&format_fchk_float(v, 16, 8));
        }
        out.push('\n');
    }
}

/// Formats a converged CalChem wavefunction as a Gaussian v3 `.fchk` string.
pub fn format_fchk(
    mol: &Molecule,
    basis: &BasisSet,
    wfn: FchkWavefunction<'_>,
    meta: &FchkMetadata,
) -> Result<String, CalcError> {
    if mol.atoms.is_empty() {
        return Err(CalcError::InvalidMolecule(
            "Cannot export .fchk for an empty molecule".into(),
        ));
    }
    let n_cart = basis.n_ao;
    let (n_bf, blocks) = build_shell_transforms(basis, meta.spherical);

    let (
        n_alpha,
        n_beta,
        n_mo,
        scf_energy,
        alpha_evals,
        beta_evals,
        alpha_mo_fchk,
        beta_mo_fchk,
        total_dens_cart,
        spin_dens_cart,
    ) = match wfn {
        FchkWavefunction::Restricted(rwfn) => {
            if rwfn.n_ao != n_cart {
                return Err(CalcError::InvalidMolecule(format!(
                    "Wavefunction n_ao ({}) does not match basis n_ao ({n_cart})",
                    rwfn.n_ao
                )));
            }
            let stride = rwfn.mo_row_stride().ok_or_else(|| {
                CalcError::InvalidMolecule("Inconsistent restricted MO coefficient dimensions".into())
            })?;
            let n_mo = rwfn.n_mo;
            if n_mo > n_bf {
                return Err(CalcError::InvalidMolecule(format!(
                    "Wavefunction n_mo ({n_mo}) exceeds basis n_bf ({n_bf}); check spherical flag"
                )));
            }
            let (na, nb) = basis.validate_rhf_valence(mol)?;
            let alpha_mo = transform_mo_coefficients(&rwfn.mo_coefficients, stride, n_mo, n_bf, &blocks);
            (
                na,
                nb,
                n_mo,
                rwfn.total_energy_hartree,
                rwfn.mo_energies[..n_mo].to_vec(),
                None,
                alpha_mo,
                None,
                rwfn.density_alpha.clone(),
                None,
            )
        }
        FchkWavefunction::Unrestricted(uwfn) => {
            if uwfn.n_ao != n_cart {
                return Err(CalcError::InvalidMolecule(format!(
                    "UHF wavefunction n_ao ({}) does not match basis n_ao ({n_cart})",
                    uwfn.n_ao
                )));
            }
            let n_mo = uwfn.mo_energies_alpha.len();
            if n_mo == 0 || n_mo > n_bf || uwfn.mo_energies_beta.len() != n_mo {
                return Err(CalcError::InvalidMolecule(format!(
                    "Inconsistent UHF MO counts (n_mo_a={}, n_mo_b={}, n_bf={n_bf})",
                    uwfn.mo_energies_alpha.len(),
                    uwfn.mo_energies_beta.len()
                )));
            }
            let stride = if uwfn.mo_coefficients_alpha.len() == n_cart * n_cart {
                n_cart
            } else if uwfn.mo_coefficients_alpha.len() == n_cart * n_mo {
                n_mo
            } else {
                return Err(CalcError::InvalidMolecule(
                    "Inconsistent UHF MO coefficient dimensions".into(),
                ));
            };
            let alpha_mo =
                transform_mo_coefficients(&uwfn.mo_coefficients_alpha, stride, n_mo, n_bf, &blocks);
            let beta_mo =
                transform_mo_coefficients(&uwfn.mo_coefficients_beta, stride, n_mo, n_bf, &blocks);
            let total_d = uwfn.total_density();
            let spin_d: Vec<f64> = uwfn
                .density_alpha
                .iter()
                .zip(uwfn.density_beta.iter())
                .map(|(a, b)| a - b)
                .collect();
            (
                uwfn.n_alpha,
                uwfn.n_beta,
                n_mo,
                uwfn.total_energy_hartree,
                uwfn.mo_energies_alpha[..n_mo].to_vec(),
                Some(uwfn.mo_energies_beta[..n_mo].to_vec()),
                alpha_mo,
                Some(beta_mo),
                total_d,
                Some(spin_d),
            )
        }
    };

    let total_energy = meta.total_energy_hartree.unwrap_or(scf_energy);
    let n_atoms = mol.atoms.len();
    let n_elec = n_alpha + n_beta;

    let mut out = String::with_capacity(8192 + n_bf * n_mo * 17);

    // Line 1: Title (max 72 chars)
    let title_clean: String = meta
        .title
        .chars()
        .filter(|&c| c != '\r' && c != '\n')
        .take(72)
        .collect();
    let _ = writeln!(out, "{title_clean}");

    // Line 2: JobType (10) + Method (30) + Basis (30)
    let _ = writeln!(
        out,
        "{:<10}{:<30}{:<30}",
        meta.job_type.chars().take(10).collect::<String>(),
        meta.method_label.chars().take(30).collect::<String>(),
        meta.basis_name.chars().take(30).collect::<String>()
    );

    // Molecular metadata
    write_scalar_i(&mut out, "Number of atoms", n_atoms as i64);
    write_scalar_i(&mut out, "Charge", mol.charge as i64);
    write_scalar_i(&mut out, "Multiplicity", mol.multiplicity as i64);
    write_scalar_i(&mut out, "Number of electrons", n_elec as i64);
    write_scalar_i(&mut out, "Number of alpha electrons", n_alpha as i64);
    write_scalar_i(&mut out, "Number of beta electrons", n_beta as i64);
    write_scalar_i(&mut out, "Number of basis functions", n_bf as i64);
    write_scalar_i(&mut out, "Number of independent functions", n_mo as i64);

    let atomic_nums: Vec<i64> = mol.atoms.iter().map(|a| a.z as i64).collect();
    write_array_i(&mut out, "Atomic numbers", &atomic_nums);

    let nuc_charges: Vec<f64> = (0..n_atoms)
        .map(|i| basis.effective_nuclear_charge(mol, i))
        .collect();
    write_array_r(&mut out, "Nuclear charges", &nuc_charges);

    let mut coords = Vec::with_capacity(3 * n_atoms);
    for a in &mol.atoms {
        coords.extend_from_slice(&a.position_bohr);
    }
    write_array_r(&mut out, "Current cartesian coordinates", &coords);

    // Basis set shell specification
    let n_shells = basis.shells.len();
    let n_prims: usize = basis.shells.iter().map(|s| s.primitives.len()).sum();
    let max_l = basis
        .shells
        .iter()
        .map(|s| s.shell_type.angular_momentum() as i64)
        .max()
        .unwrap_or(0);
    let max_deg = basis
        .shells
        .iter()
        .map(|s| s.primitives.len() as i64)
        .max()
        .unwrap_or(0);
    let pure_cart_flag: i64 = if meta.spherical { 0 } else { 1 };

    write_scalar_i(&mut out, "Number of contracted shells", n_shells as i64);
    write_scalar_i(&mut out, "Number of primitive shells", n_prims as i64);
    write_scalar_i(&mut out, "Pure/Cartesian d shells", pure_cart_flag);
    write_scalar_i(&mut out, "Pure/Cartesian f shells", pure_cart_flag);
    write_scalar_i(&mut out, "Highest angular momentum", max_l);
    write_scalar_i(&mut out, "Largest degree of contraction", max_deg);

    let shell_types: Vec<i64> = basis
        .shells
        .iter()
        .map(|sh| match sh.shell_type {
            ShellType::S => 0,
            ShellType::P => 1,
            ShellType::D => {
                if meta.spherical {
                    -2
                } else {
                    2
                }
            }
            ShellType::F => {
                if meta.spherical {
                    -3
                } else {
                    3
                }
            }
            ShellType::G => {
                if meta.spherical {
                    -4
                } else {
                    4
                }
            }
        })
        .collect();
    write_array_i(&mut out, "Shell types", &shell_types);

    let prims_per_shell: Vec<i64> = basis
        .shells
        .iter()
        .map(|sh| sh.primitives.len() as i64)
        .collect();
    write_array_i(&mut out, "Number of primitives per shell", &prims_per_shell);

    let shell_to_atom: Vec<i64> = basis
        .shells
        .iter()
        .map(|sh| (sh.atom_index + 1) as i64)
        .collect();
    write_array_i(&mut out, "Shell to atom map", &shell_to_atom);

    let mut prim_exps = Vec::with_capacity(n_prims);
    let mut prim_coeffs = Vec::with_capacity(n_prims);
    let mut shell_coords = Vec::with_capacity(3 * n_shells);
    for sh in &basis.shells {
        shell_coords.extend_from_slice(&sh.center);
        for p in &sh.primitives {
            prim_exps.push(p.exponent);
            prim_coeffs.push(p.coeff);
        }
    }
    write_array_r(&mut out, "Primitive exponents", &prim_exps);
    write_array_r(&mut out, "Contraction coefficients", &prim_coeffs);
    write_array_r(&mut out, "Coordinates of each shell", &shell_coords);

    // Energies
    write_scalar_r(&mut out, "SCF Energy", scf_energy);
    write_scalar_r(&mut out, "Total Energy", total_energy);

    // Orbitals
    write_array_r(&mut out, "Alpha Orbital Energies", &alpha_evals);
    if let Some(ref b_evals) = beta_evals {
        write_array_r(&mut out, "Beta Orbital Energies", b_evals);
    }
    write_array_r(&mut out, "Alpha MO coefficients", &alpha_mo_fchk);
    if let Some(ref b_mo) = beta_mo_fchk {
        write_array_r(&mut out, "Beta MO coefficients", b_mo);
    }

    // Densities (lower triangle)
    let total_lt = transform_density_lower_triangle(&total_dens_cart, n_cart, n_bf, &blocks);
    write_array_r(&mut out, "Total SCF Density", &total_lt);
    if let Some(ref spin_d) = spin_dens_cart {
        let spin_lt = transform_density_lower_triangle(spin_d, n_cart, n_bf, &blocks);
        write_array_r(&mut out, "Spin SCF Density", &spin_lt);
    }
    if let Some(ref ci_tot) = meta.ci_total_density_cart {
        if ci_tot.len() != n_cart * n_cart {
            return Err(CalcError::InvalidMolecule(format!(
                "ci_total_density_cart length ({}) does not match n_cart^2 ({})",
                ci_tot.len(),
                n_cart * n_cart
            )));
        }
        let ci_lt = transform_density_lower_triangle(ci_tot, n_cart, n_bf, &blocks);
        write_array_r(&mut out, "Total CI Density", &ci_lt);
    }
    if let Some(ref ci_spin) = meta.ci_spin_density_cart {
        if ci_spin.len() != n_cart * n_cart {
            return Err(CalcError::InvalidMolecule(format!(
                "ci_spin_density_cart length ({}) does not match n_cart^2 ({})",
                ci_spin.len(),
                n_cart * n_cart
            )));
        }
        let ci_spin_lt = transform_density_lower_triangle(ci_spin, n_cart, n_bf, &blocks);
        write_array_r(&mut out, "Spin CI Density", &ci_spin_lt);
    }

    // Electric dipole moment (a.u.): uses relaxed Total CI Density when exported (matching G16 Density=Current)
    let active_dens = meta
        .ci_total_density_cart
        .as_deref()
        .unwrap_or(&total_dens_cart);
    let (dip_debye, _) = compute_dipole(mol, basis, active_dens);
    let dip_au = [
        dip_debye[0] / AU_TO_DEBYE,
        dip_debye[1] / AU_TO_DEBYE,
        dip_debye[2] / AU_TO_DEBYE,
    ];
    write_array_r(&mut out, "Dipole Moment", &dip_au);

    Ok(out)
}

/// Atomically writes a Gaussian v3 `.fchk` file via sibling temp file + rename.
pub fn write_fchk_atomic(
    path: &Path,
    mol: &Molecule,
    basis: &BasisSet,
    wfn: FchkWavefunction<'_>,
    meta: &FchkMetadata,
) -> Result<(), CalcError> {
    let content = format_fchk(mol, basis, wfn, meta)?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| {
                CalcError::Internal(format!(
                    "Failed to create parent directory for .fchk '{}': {e}",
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
        CalcError::Internal(format!(
            "Failed to write temporary .fchk '{}': {e}",
            tmp.display()
        ))
    })?;
    std::fs::rename(&tmp, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        CalcError::Internal(format!(
            "Failed to atomically move .fchk to '{}': {e}",
            path.display()
        ))
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use calchem_model::{Atom, ScfOptions};
    use calchem_scf::{rhf, uhf};

    #[test]
    fn test_shell_cart_to_sph_pinv_is_exact_left_inverse() {
        for st in [ShellType::S, ShellType::P, ShellType::D, ShellType::F] {
            let (nc, ns, t) = shell_cart_to_sph(st);
            let (ns2, nc2, pinv) = shell_cart_to_sph_pinv(st);
            assert_eq!((ns, nc), (ns2, nc2));
            for i in 0..ns {
                for j in 0..ns {
                    let mut sum = 0.0;
                    for r in 0..nc {
                        sum += pinv[i * nc + r] * t[r * ns + j];
                    }
                    let expected = if i == j { 1.0 } else { 0.0 };
                    assert!(
                        (sum - expected).abs() < 1e-14,
                        "{st:?}: (pinv * T)[{i},{j}] = {sum:.16} != {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_fchk_h2o_rhf_cartesian_6d_and_spherical_5d() {
        let h2o = Molecule::new(
            vec![
                Atom::from_angstrom("O", [0.0, 0.0, 0.1173]).unwrap(),
                Atom::from_angstrom("H", [0.0, 0.7572, -0.4692]).unwrap(),
                Atom::from_angstrom("H", [0.0, -0.7572, -0.4692]).unwrap(),
            ],
            0,
            1,
        );
        let basis = BasisSet::from_name("6-31g(d,p)", &h2o).unwrap();

        // Cartesian 6D
        let opts_cart = ScfOptions {
            spherical: false,
            ..Default::default()
        };
        let wfn_cart = rhf(&h2o, &basis, &opts_cart).unwrap();
        let meta_cart = FchkMetadata {
            title: "H2O RHF 6D".into(),
            job_type: "SP".into(),
            method_label: "RHF".into(),
            basis_name: "6-31G(d,p)".into(),
            spherical: false,
            total_energy_hartree: None,
            ..Default::default()
        };
        let text_cart =
            format_fchk(&h2o, &basis, FchkWavefunction::Restricted(&wfn_cart), &meta_cart).unwrap();
        assert!(text_cart.contains("Number of basis functions                  I               25"));
        assert!(text_cart.contains("Number of independent functions            I               25"));
        assert!(text_cart.contains("Pure/Cartesian d shells                    I                1"));
        assert!(text_cart.contains("Total SCF Density                          R   N=         325"));
        assert!(text_cart.contains("Alpha MO coefficients                      R   N=         625"));

        // Spherical 5D
        let opts_sph = ScfOptions {
            spherical: true,
            ..Default::default()
        };
        let wfn_sph = rhf(&h2o, &basis, &opts_sph).unwrap();
        let meta_sph = FchkMetadata {
            title: "H2O RHF 5D".into(),
            job_type: "SP".into(),
            method_label: "RHF".into(),
            basis_name: "6-31G(d,p)".into(),
            spherical: true,
            total_energy_hartree: None,
            ..Default::default()
        };
        let text_sph =
            format_fchk(&h2o, &basis, FchkWavefunction::Restricted(&wfn_sph), &meta_sph).unwrap();
        assert!(text_sph.contains("Number of basis functions                  I               24"));
        assert!(text_sph.contains("Number of independent functions            I               24"));
        assert!(text_sph.contains("Pure/Cartesian d shells                    I                0"));
        assert!(text_sph.contains("Total SCF Density                          R   N=         300"));
        assert!(text_sph.contains("Alpha MO coefficients                      R   N=         576"));
    }

    #[test]
    fn test_fchk_uhf_open_shell_emits_beta_and_spin_density() {
        let oh = Molecule::new(
            vec![
                Atom::from_angstrom("O", [0.0, 0.0, 0.0]).unwrap(),
                Atom::from_angstrom("H", [0.0, 0.0, 0.97]).unwrap(),
            ],
            0,
            2,
        );
        let basis = BasisSet::from_name("sto-3g", &oh).unwrap();
        let wfn = uhf(&oh, &basis, &ScfOptions::default()).unwrap();
        let meta = FchkMetadata {
            title: "OH UHF".into(),
            job_type: "SP".into(),
            method_label: "UHF".into(),
            basis_name: "STO-3G".into(),
            spherical: false,
            total_energy_hartree: None,
            ..Default::default()
        };
        let text = format_fchk(&oh, &basis, FchkWavefunction::Unrestricted(&wfn), &meta).unwrap();
        assert!(text.contains("Number of alpha electrons                  I                5"));
        assert!(text.contains("Number of beta electrons                   I                4"));
        assert!(text.contains("Beta Orbital Energies"));
        assert!(text.contains("Beta MO coefficients"));
        assert!(text.contains("Spin SCF Density"));
    }

    #[test]
    fn test_fchk_ecp_uses_effective_nuclear_charges_and_valence_electrons() {
        let hbr = Molecule::new(
            vec![
                Atom::from_angstrom("Br", [0.0, 0.0, 0.0]).unwrap(),
                Atom::from_angstrom("H", [0.0, 0.0, 1.414]).unwrap(),
            ],
            0,
            1,
        );
        let basis = BasisSet::from_name("lanl2dz", &hbr).unwrap();
        let wfn = rhf(&hbr, &basis, &ScfOptions::default()).unwrap();
        let meta = FchkMetadata {
            title: "HBr LANL2DZ".into(),
            job_type: "SP".into(),
            method_label: "RHF".into(),
            basis_name: "LANL2DZ".into(),
            spherical: false,
            total_energy_hartree: None,
            ..Default::default()
        };
        let text = format_fchk(&hbr, &basis, FchkWavefunction::Restricted(&wfn), &meta).unwrap();
        // Br (Z=35) has 28 core electrons in LANL2DZ -> Z_eff = 7.0, H -> 1.0, valence e = 8
        assert!(text.contains("Number of electrons                        I                8"));
        assert!(text.contains("  7.00000000E+00  1.00000000E+00"));
    }

    #[test]
    fn test_write_fchk_atomic_roundtrip() {
        let h2 = Molecule::new(
            vec![
                Atom::from_bohr("H", [0.0, 0.0, 0.0]).unwrap(),
                Atom::from_bohr("H", [0.0, 0.0, 1.4]).unwrap(),
            ],
            0,
            1,
        );
        let basis = BasisSet::from_name("sto-3g", &h2).unwrap();
        let wfn = rhf(&h2, &basis, &ScfOptions::default()).unwrap();
        let meta = FchkMetadata::default();
        let tmp_path = std::env::temp_dir().join(format!(
            "calchem_fchk_test_{}.fchk",
            std::process::id()
        ));
        write_fchk_atomic(&tmp_path, &h2, &basis, FchkWavefunction::Restricted(&wfn), &meta)
            .unwrap();
        let content = std::fs::read_to_string(&tmp_path).unwrap();
        let _ = std::fs::remove_file(&tmp_path);
        assert!(content.contains("Total SCF Density"));
        assert!(content.contains("Dipole Moment"));
    }
}
