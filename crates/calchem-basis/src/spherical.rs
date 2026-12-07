//! Exact Schlegel-Frisch (1995) Cartesian-to-real-solid-harmonic (`6D -> 5D`, `10F -> 7F`)
//! AO basis transformation matrices.
//!
//! Each column of the transformation matrix `C` (`n_cart x n_sph`) gives a normalized real
//! solid harmonic orbital expressed in the **normalized Cartesian Gaussian** basis ordering
//! defined by `ShellType::components()`:
//! - `D`: `[xx, xy, xz, yy, yz, zz]` -> `[d0, d+1, d-1, d+2, d-2]`
//! - `F`: `[xxx, xxy, xxz, xyy, xyz, xzz, yyy, yyz, yzz, zzz]` -> `[f0, f+1, f-1, f+2, f-2, f+3, f-3]`
//!
//! Orthonormality `C^T S_cart C = I_sph` holds identically to machine precision (`< 1e-14`)
//! for any Gaussian exponent or contraction.

use crate::{BasisSet, ShellType};

/// Returns the `(n_cart, n_sph, data_row_major)` transformation matrix for a single shell type.
pub fn shell_cart_to_sph(st: ShellType) -> (usize, usize, Vec<f64>) {
    match st {
        ShellType::S => (1, 1, vec![1.0]),
        ShellType::P => (
            3,
            3,
            vec![
                1.0, 0.0, 0.0, // x
                0.0, 1.0, 0.0, // y
                0.0, 0.0, 1.0, // z
            ],
        ),
        ShellType::D => {
            // Rows: [xx, xy, xz, yy, yz, zz]
            // Cols: [d0 (z2), d+1 (xz), d-1 (yz), d+2 (x2-y2), d-2 (xy)]
            let s3_2 = 3.0_f64.sqrt() * 0.5;
            let data = vec![
                -0.5, 0.0, 0.0, s3_2, 0.0, // xx
                0.0, 0.0, 0.0, 0.0, 1.0, // xy
                0.0, 1.0, 0.0, 0.0, 0.0, // xz
                -0.5, 0.0, 0.0, -s3_2, 0.0, // yy
                0.0, 0.0, 1.0, 0.0, 0.0, // yz
                1.0, 0.0, 0.0, 0.0, 0.0, // zz
            ];
            (6, 5, data)
        }
        ShellType::F => {
            // Rows: [xxx, xxy, xxz, xyy, xyz, xzz, yyy, yyz, yzz, zzz]
            // Cols: [f0, f+1, f-1, f+2, f-2, f+3, f-3]
            let c_f0_xxz = -1.5 / 5.0_f64.sqrt(); // -3 / (2*sqrt(5))
            let c_f1_xzz = (6.0_f64 / 5.0).sqrt();
            let c_f1_xxx = -(3.0_f64 / 8.0).sqrt();
            let c_f1_xyy = -(3.0_f64 / 40.0).sqrt();
            let c_f2_xxz = 3.0_f64.sqrt() * 0.5;
            let c_f3_xxx = (5.0_f64 / 8.0).sqrt();
            let c_f3_xyy = -3.0 / 8.0_f64.sqrt();

            let mut m = vec![0.0_f64; 10 * 7];
            let set = |m: &mut [f64], r: usize, c: usize, v: f64| m[r * 7 + c] = v;

            // Col 0: f0 ~ 2 z^3 - 3 x^2 z - 3 y^2 z
            set(&mut m, 9, 0, 1.0); // zzz
            set(&mut m, 2, 0, c_f0_xxz); // xxz
            set(&mut m, 7, 0, c_f0_xxz); // yyz

            // Col 1: f+1 ~ 4 x z^2 - x^3 - x y^2
            set(&mut m, 5, 1, c_f1_xzz); // xzz
            set(&mut m, 0, 1, c_f1_xxx); // xxx
            set(&mut m, 3, 1, c_f1_xyy); // xyy

            // Col 2: f-1 ~ 4 y z^2 - y^3 - x^2 y
            set(&mut m, 8, 2, c_f1_xzz); // yzz
            set(&mut m, 6, 2, c_f1_xxx); // yyy
            set(&mut m, 1, 2, c_f1_xyy); // xxy

            // Col 3: f+2 ~ (x^2 - y^2) z
            set(&mut m, 2, 3, c_f2_xxz); // xxz
            set(&mut m, 7, 3, -c_f2_xxz); // yyz

            // Col 4: f-2 ~ x y z
            set(&mut m, 4, 4, 1.0); // xyz

            // Col 5: f+3 ~ x^3 - 3 x y^2
            set(&mut m, 0, 5, c_f3_xxx); // xxx
            set(&mut m, 3, 5, c_f3_xyy); // xyy

            // Col 6: f-3 ~ 3 x^2 y - y^3
            set(&mut m, 1, 6, -c_f3_xyy); // +3/sqrt(8) xxy
            set(&mut m, 6, 6, -c_f3_xxx); // -sqrt(5/8) yyy

            (10, 7, m)
        }
    }
}

/// Builds the full block-diagonal Cartesian-to-spherical matrix `T` (`n_cart x n_sph`, row-major)
/// for all shells in `basis`. Returns `(n_sph, t_data)`.
pub fn basis_cart_to_sph(basis: &BasisSet) -> (usize, Vec<f64>) {
    let n_cart = basis.n_ao;
    let n_sph = basis.n_ao_spherical();
    let mut t = vec![0.0_f64; n_cart * n_sph];
    let mut sph_off = 0usize;
    for sh in &basis.shells {
        let (nc, ns, blk) = shell_cart_to_sph(sh.shell_type);
        let cart_off = sh.ao_offset;
        for r in 0..nc {
            for c in 0..ns {
                t[(cart_off + r) * n_sph + (sph_off + c)] = blk[r * ns + c];
            }
        }
        sph_off += ns;
    }
    (n_sph, t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::normalization::{double_factorial_odd, primitive_norm};

    /// Exact normalized Cartesian same-center overlap `<a|b>` for same exponent `alpha`.
    fn cart_same_center_overlap(a: [u8; 3], b: [u8; 3]) -> f64 {
        let alpha = 1.0_f64;
        let na = primitive_norm(alpha, a);
        let nb = primitive_norm(alpha, b);
        let mut prod = 1.0;
        for q in 0..3 {
            let s = a[q] + b[q];
            if s % 2 != 0 {
                return 0.0;
            }
            let k = (s / 2) as usize;
            let df = if s == 0 {
                1.0
            } else {
                double_factorial_odd((s - 1) as i32) as f64
            };
            let int1d = (std::f64::consts::PI / (2.0 * alpha)).sqrt()
                * df
                / (4.0 * alpha).powi(k as i32);
            prod *= int1d;
        }
        na * nb * prod
    }

    #[test]
    fn test_spherical_transform_is_exact_orthonormal_for_d_and_f() {
        for st in [ShellType::S, ShellType::P, ShellType::D, ShellType::F] {
            let comps = st.components();
            let (nc, ns, c_mat) = shell_cart_to_sph(st);
            assert_eq!(nc, comps.len());

            // Build exact normalized Cartesian self-overlap S_cart (nc x nc)
            let mut s_cart = vec![0.0; nc * nc];
            for i in 0..nc {
                for j in 0..nc {
                    s_cart[i * nc + j] = cart_same_center_overlap(comps[i], comps[j]);
                }
            }

            // Verify C^T * S_cart * C == I_ns to < 1e-14
            for p in 0..ns {
                for q in 0..ns {
                    let mut val = 0.0;
                    for i in 0..nc {
                        for j in 0..nc {
                            val += c_mat[i * ns + p] * s_cart[i * nc + j] * c_mat[j * ns + q];
                        }
                    }
                    let expected = if p == q { 1.0 } else { 0.0 };
                    assert!(
                        (val - expected).abs() < 1e-14,
                        "{st:?}: (C^T S C)[{p},{q}] = {val:.16} != {expected}"
                    );
                }
            }
        }
    }
}
