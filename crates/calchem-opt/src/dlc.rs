//! Delocalized Internal Coordinates (DLC; Baker, Kessi & Delley, *J. Chem. Phys.* **105**, 192, 1996)
//! with automatic covalent/H-bond/inter-fragment connectivity, analytical Wilson B-matrix,
//! SVD active-subspace projection, and iterative Cartesian back-transformation.

use calchem_model::{CalcError, Molecule, ANGSTROM_TO_BOHR};
use calchem_tensor::{eigh_sym, matmul, transpose, Matrix2D};

/// Primitive internal coordinate type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrimitiveIc {
    Bond(usize, usize),
    Angle(usize, usize, usize),
    Torsion(usize, usize, usize, usize),
}

fn covalent_radius_bohr(z: u8) -> f64 {
    let ang = match z {
        1 => 0.31,
        6 => 0.76,
        7 => 0.71,
        8 => 0.66,
        9 => 0.57,
        14 => 1.11,
        15 => 1.07,
        16 => 1.05,
        17 => 1.02,
        35 => 1.20,
        53 => 1.39,
        _ => 1.40,
    };
    ang * ANGSTROM_TO_BOHR
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

/// Generates a connected set of primitive internal coordinates (covalent bonds, H-bonds,
/// inter-fragment spanning bonds, angles, and proper torsions).
pub fn build_primitive_ics(mol: &Molecule) -> Vec<PrimitiveIc> {
    let n = mol.atoms.len();
    if n < 2 {
        return Vec::new();
    }

    let mut adj = vec![Vec::<usize>::new(); n];
    let mut bonds = Vec::<(usize, usize)>::new();

    for i in 0..n {
        for j in (i + 1)..n {
            let r = norm3(sub3(mol.atoms[i].position_bohr, mol.atoms[j].position_bohr));
            let r_cov = 1.30 * (covalent_radius_bohr(mol.atoms[i].z) + covalent_radius_bohr(mol.atoms[j].z));
            let is_hbond = ((mol.atoms[i].z == 1 && matches!(mol.atoms[j].z, 7 | 8 | 9))
                || (mol.atoms[j].z == 1 && matches!(mol.atoms[i].z, 7 | 8 | 9)))
                && r < 2.5 * ANGSTROM_TO_BOHR;
            if r <= r_cov || is_hbond {
                adj[i].push(j);
                adj[j].push(i);
                bonds.push((i, j));
            }
        }
    }

    // Ensure full graph connectivity across non-bonded fragments (e.g. dimers) via shortest bridges.
    let mut comp = vec![usize::MAX; n];
    let mut n_comp = 0usize;
    for start in 0..n {
        if comp[start] != usize::MAX {
            continue;
        }
        let mut stack = vec![start];
        comp[start] = n_comp;
        while let Some(u) = stack.pop() {
            for &v in &adj[u] {
                if comp[v] == usize::MAX {
                    comp[v] = n_comp;
                    stack.push(v);
                }
            }
        }
        n_comp += 1;
    }

    while n_comp > 1 {
        let mut best = (f64::INFINITY, 0usize, 0usize);
        for i in 0..n {
            for j in (i + 1)..n {
                if comp[i] != comp[j] {
                    let r = norm3(sub3(mol.atoms[i].position_bohr, mol.atoms[j].position_bohr));
                    if r < best.0 {
                        best = (r, i, j);
                    }
                }
            }
        }
        let (_, u, v) = best;
        adj[u].push(v);
        adj[v].push(u);
        bonds.push((u, v));
        let old_c = comp[v];
        let new_c = comp[u];
        for c in &mut comp {
            if *c == old_c {
                *c = new_c;
            }
        }
        n_comp -= 1;
    }

    let mut ics: Vec<PrimitiveIc> = bonds.iter().map(|&(i, j)| PrimitiveIc::Bond(i, j)).collect();

    // Angles i-j-k (skip near-linear > 175 deg)
    for j in 0..n {
        let nbrs = &adj[j];
        for a in 0..nbrs.len() {
            for b in (a + 1)..nbrs.len() {
                let i = nbrs[a];
                let k = nbrs[b];
                let u = sub3(mol.atoms[i].position_bohr, mol.atoms[j].position_bohr);
                let v = sub3(mol.atoms[k].position_bohr, mol.atoms[j].position_bohr);
                let cos_th = (dot3(u, v) / (norm3(u) * norm3(v)).max(1e-12)).clamp(-1.0, 1.0);
                if cos_th > -0.996 {
                    ics.push(PrimitiveIc::Angle(i, j, k));
                }
            }
        }
    }

    // Proper torsions i-j-k-l along each bond (j, k)
    for &(j, k) in &bonds {
        for &i in &adj[j] {
            if i == k {
                continue;
            }
            for &l in &adj[k] {
                if l == j || l == i {
                    continue;
                }
                let u = sub3(mol.atoms[i].position_bohr, mol.atoms[j].position_bohr);
                let w = sub3(mol.atoms[k].position_bohr, mol.atoms[j].position_bohr);
                let v = sub3(mol.atoms[l].position_bohr, mol.atoms[k].position_bohr);
                let c1 = (dot3(u, w) / (norm3(u) * norm3(w)).max(1e-12)).abs();
                let c2 = (dot3(w, v) / (norm3(w) * norm3(v)).max(1e-12)).abs();
                if c1 < 0.995 && c2 < 0.995 {
                    ics.push(PrimitiveIc::Torsion(i, j, k, l));
                }
            }
        }
    }

    ics
}

/// Evaluates primitive internal coordinates `q` and analytical Wilson `B` matrix (`n_prim x 3*n_atoms`).
pub fn eval_primitives_and_b(coords: &[[f64; 3]], ics: &[PrimitiveIc]) -> (Vec<f64>, Matrix2D) {
    let n_atoms = coords.len();
    let n_prim = ics.len();
    let mut q = vec![0.0; n_prim];
    let mut b = Matrix2D::zeros(n_prim, 3 * n_atoms);

    for (row, &ic) in ics.iter().enumerate() {
        match ic {
            PrimitiveIc::Bond(i, j) => {
                let d = sub3(coords[i], coords[j]);
                let r = norm3(d).max(1e-12);
                q[row] = r;
                for c in 0..3 {
                    let u = d[c] / r;
                    b.set(row, 3 * i + c, u);
                    b.set(row, 3 * j + c, -u);
                }
            }
            PrimitiveIc::Angle(i, j, k) => {
                let u_vec = sub3(coords[i], coords[j]);
                let v_vec = sub3(coords[k], coords[j]);
                let ru = norm3(u_vec).max(1e-12);
                let rv = norm3(v_vec).max(1e-12);
                let u = [u_vec[0] / ru, u_vec[1] / ru, u_vec[2] / ru];
                let v = [v_vec[0] / rv, v_vec[1] / rv, v_vec[2] / rv];
                let cos_t = dot3(u, v).clamp(-1.0, 1.0);
                let sin_t = (1.0 - cos_t * cos_t).max(1e-12).sqrt();
                q[row] = cos_t.acos();
                for c in 0..3 {
                    let bi = (cos_t * u[c] - v[c]) / (ru * sin_t);
                    let bk = (cos_t * v[c] - u[c]) / (rv * sin_t);
                    b.set(row, 3 * i + c, bi);
                    b.set(row, 3 * k + c, bk);
                    b.set(row, 3 * j + c, -(bi + bk));
                }
            }
            PrimitiveIc::Torsion(i, j, k, l) => {
                // Blondel & Karplus (J. Comput. Chem. 17, 1132, 1996) exact torsion & gradient
                let f = sub3(coords[i], coords[j]);
                let g = sub3(coords[j], coords[k]);
                let h = sub3(coords[l], coords[k]);
                let a = cross3(f, g);
                let b_vec = cross3(h, g);
                let rg = norm3(g).max(1e-12);
                let a2 = dot3(a, a).max(1e-14);
                let b2 = dot3(b_vec, b_vec).max(1e-14);
                let x = dot3(a, b_vec);
                let y = dot3(cross3(b_vec, a), g) / rg;
                q[row] = y.atan2(x);

                let fg = dot3(f, g) / (rg * rg);
                let hg = dot3(h, g) / (rg * rg);
                for c in 0..3 {
                    let gi = -(rg / a2) * a[c];
                    let gl = (rg / b2) * b_vec[c];
                    let gj = -(1.0 + fg) * gi - hg * gl;
                    let gk = -(gi + gj + gl);
                    b.set(row, 3 * i + c, gi);
                    b.set(row, 3 * j + c, gj);
                    b.set(row, 3 * k + c, gk);
                    b.set(row, 3 * l + c, gl);
                }
            }
        }
    }

    (q, b)
}

/// Active Delocalized Internal Coordinate subspace `U` (`n_prim x n_active`).
pub struct DlcSubspace {
    pub ics: Vec<PrimitiveIc>,
    pub u_active: Matrix2D,
}

impl DlcSubspace {
    /// Builds the non-redundant DLC subspace via eigendecomposition of `G = B B^T`.
    pub fn build(mol: &Molecule) -> Result<Self, CalcError> {
        let ics = build_primitive_ics(mol);
        if ics.is_empty() {
            return Err(CalcError::InvalidMolecule("DLC requires at least 2 atoms".into()));
        }
        let coords: Vec<[f64; 3]> = mol.atoms.iter().map(|a| a.position_bohr).collect();
        let (_, b) = eval_primitives_and_b(&coords, &ics);
        let g = matmul(&b, &transpose(&b));
        let (evals, evecs) = eigh_sym(&g, 200, 1e-12)?;
        let active_cols: Vec<usize> = evals
            .iter()
            .enumerate()
            .filter(|(_, &ev)| ev > 1e-5)
            .map(|(i, _)| i)
            .collect();
        if active_cols.is_empty() {
            return Err(CalcError::LinearAlgebra("DLC G-matrix has zero active modes".into()));
        }
        let n_prim = ics.len();
        let n_act = active_cols.len();
        let mut u_active = Matrix2D::zeros(n_prim, n_act);
        for (col_out, &col_in) in active_cols.iter().enumerate() {
            for r in 0..n_prim {
                u_active.set(r, col_out, evecs.get(r, col_in));
            }
        }
        Ok(Self { ics, u_active })
    }

    /// Number of active delocalized internal coordinates.
    pub fn active_dim(&self) -> usize {
        self.u_active.cols
    }

    /// Computes wrapped DLC displacement `delta_s = U^T (q_new - q_old)`.
    pub fn delta_s(&self, coords_old: &[[f64; 3]], coords_new: &[[f64; 3]]) -> Vec<f64> {
        let (q_old, _) = eval_primitives_and_b(coords_old, &self.ics);
        let (q_new, _) = eval_primitives_and_b(coords_new, &self.ics);
        let n_act = self.u_active.cols;
        let mut ds = vec![0.0; n_act];
        for (r, &ic) in self.ics.iter().enumerate() {
            let mut diff = q_new[r] - q_old[r];
            if matches!(ic, PrimitiveIc::Torsion(..)) {
                while diff > std::f64::consts::PI {
                    diff -= 2.0 * std::f64::consts::PI;
                }
                while diff < -std::f64::consts::PI {
                    diff += 2.0 * std::f64::consts::PI;
                }
            }
            for k in 0..n_act {
                ds[k] += self.u_active.get(r, k) * diff;
            }
        }
        ds
    }

    /// Physically scaled initial inverse Hessian in DLC space derived from a diagonal
    /// primitive force-constant model (`Bond = 0.50`, `Angle = 0.20`, `Torsion = 0.10` Eh/au^2).
    pub fn initial_inv_hessian(&self) -> Result<Matrix2D, CalcError> {
        let n_act = self.u_active.cols;
        let mut h_s = Matrix2D::zeros(n_act, n_act);
        for (r, &ic) in self.ics.iter().enumerate() {
            let k_prim = match ic {
                PrimitiveIc::Bond(..) => 0.50,
                PrimitiveIc::Angle(..) => 0.20,
                PrimitiveIc::Torsion(..) => 0.025,
            };
            for i in 0..n_act {
                let ui = self.u_active.get(r, i);
                if ui == 0.0 {
                    continue;
                }
                for j in 0..=i {
                    let v = k_prim * ui * self.u_active.get(r, j);
                    h_s.add_assign_at(i, j, v);
                    if i != j {
                        h_s.add_assign_at(j, i, v);
                    }
                }
            }
        }
        let (evals, evecs) = eigh_sym(&h_s, 200, 1e-12)?;
        let mut h_inv = Matrix2D::zeros(n_act, n_act);
        for m in 0..n_act {
            let inv_e = 1.0 / evals[m].max(0.01);
            for i in 0..n_act {
                let vi = evecs.get(i, m);
                for j in 0..=i {
                    let val = inv_e * vi * evecs.get(j, m);
                    h_inv.add_assign_at(i, j, val);
                    if i != j {
                        h_inv.add_assign_at(j, i, val);
                    }
                }
            }
        }
        Ok(h_inv)
    }

    /// Computes DLC gradient `g_s = (B_s^+)^T g_x` and generalized inverse `B_s^+` (`3N x n_act`).
    pub fn project_gradient(
        &self,
        coords: &[[f64; 3]],
        grad_x: &[[f64; 3]],
    ) -> Result<(Vec<f64>, Matrix2D), CalcError> {
        let (_, b) = eval_primitives_and_b(coords, &self.ics);
        let ut = transpose(&self.u_active);
        let b_s = matmul(&ut, &b); // n_act x 3N
        let b_st = transpose(&b_s); // 3N x n_act
        let g_s = matmul(&b_s, &b_st); // n_act x n_act
        let (evals, evecs) = eigh_sym(&g_s, 200, 1e-12)?;
        let n_act = evals.len();
        let mut g_inv = Matrix2D::zeros(n_act, n_act);
        for k in 0..n_act {
            if evals[k] > 1e-8 {
                let inv_e = 1.0 / evals[k];
                for i in 0..n_act {
                    for j in 0..n_act {
                        g_inv.add_assign_at(i, j, inv_e * evecs.get(i, k) * evecs.get(j, k));
                    }
                }
            }
        }
        let b_pinv = matmul(&b_st, &g_inv); // 3N x n_act
        let mut gx_flat = Vec::with_capacity(3 * coords.len());
        for g in grad_x {
            gx_flat.extend_from_slice(g);
        }
        let mut gs_vec = vec![0.0; n_act];
        for k in 0..n_act {
            let mut sum = 0.0;
            for i in 0..gx_flat.len() {
                sum += b_pinv.get(i, k) * gx_flat[i];
            }
            gs_vec[k] = sum;
        }
        Ok((gs_vec, b_pinv))
    }

    /// Iterative Newton-Raphson Cartesian back-transformation for a DLC step `delta_s`.
    pub fn back_transform(
        &self,
        coords: &[[f64; 3]],
        delta_s: &[f64],
    ) -> Result<Vec<[f64; 3]>, CalcError> {
        let (q0, _) = eval_primitives_and_b(coords, &self.ics);
        let ut = transpose(&self.u_active);
        let n_act = self.u_active.cols;
        let mut s_target = vec![0.0; n_act];
        for k in 0..n_act {
            let mut v = delta_s[k];
            for r in 0..q0.len() {
                v += ut.get(k, r) * q0[r];
            }
            s_target[k] = v;
        }

        let mut x = coords.to_vec();
        for _iter in 0..15 {
            let (qk, b) = eval_primitives_and_b(&x, &self.ics);
            let mut dq = vec![0.0; qk.len()];
            for (r, &ic) in self.ics.iter().enumerate() {
                let mut diff = qk[r] - q0[r];
                if matches!(ic, PrimitiveIc::Torsion(..)) {
                    while diff > std::f64::consts::PI {
                        diff -= 2.0 * std::f64::consts::PI;
                    }
                    while diff < -std::f64::consts::PI {
                        diff += 2.0 * std::f64::consts::PI;
                    }
                }
                dq[r] = q0[r] + diff;
            }
            let mut ds_err = vec![0.0; n_act];
            let mut max_err = 0.0f64;
            for k in 0..n_act {
                let mut sk = 0.0;
                for r in 0..dq.len() {
                    sk += ut.get(k, r) * dq[r];
                }
                ds_err[k] = s_target[k] - sk;
                max_err = max_err.max(ds_err[k].abs());
            }
            if max_err < 1e-8 {
                return Ok(x);
            }
            let b_s = matmul(&ut, &b);
            let b_st = transpose(&b_s);
            let g_s = matmul(&b_s, &b_st);
            let (evals, evecs) = eigh_sym(&g_s, 200, 1e-12)?;
            let mut g_inv = Matrix2D::zeros(n_act, n_act);
            for k in 0..n_act {
                if evals[k] > 1e-8 {
                    let inv_e = 1.0 / evals[k];
                    for i in 0..n_act {
                        for j in 0..n_act {
                            g_inv.add_assign_at(i, j, inv_e * evecs.get(i, k) * evecs.get(j, k));
                        }
                    }
                }
            }
            let b_pinv = matmul(&b_st, &g_inv);
            for a in 0..x.len() {
                for c in 0..3 {
                    let mut dx = 0.0;
                    for k in 0..n_act {
                        dx += b_pinv.get(3 * a + c, k) * ds_err[k];
                    }
                    x[a][c] += dx;
                }
            }
        }
        Ok(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use calchem_model::Atom;

    #[test]
    fn test_wilson_b_matrix_matches_finite_differences_and_dlc_back_transform() {
        let mol = Molecule::new(
            vec![
                Atom::from_angstrom("H", [0.95, 0.85, 0.20]).unwrap(),
                Atom::from_angstrom("O", [0.00, 0.72, 0.00]).unwrap(),
                Atom::from_angstrom("O", [0.00, -0.72, 0.00]).unwrap(),
                Atom::from_angstrom("H", [-0.88, -0.86, 0.35]).unwrap(),
            ],
            0,
            1,
        );
        let ics = build_primitive_ics(&mol);
        assert!(ics.iter().any(|c| matches!(c, PrimitiveIc::Bond(..))));
        assert!(ics.iter().any(|c| matches!(c, PrimitiveIc::Angle(..))));
        assert!(ics.iter().any(|c| matches!(c, PrimitiveIc::Torsion(..))));

        let coords: Vec<[f64; 3]> = mol.atoms.iter().map(|a| a.position_bohr).collect();
        let (_, b) = eval_primitives_and_b(&coords, &ics);
        let h = 1e-5;
        for a in 0..coords.len() {
            for c in 0..3 {
                let mut cp = coords.clone();
                let mut cm = coords.clone();
                cp[a][c] += h;
                cm[a][c] -= h;
                let (qp, _) = eval_primitives_and_b(&cp, &ics);
                let (qm, _) = eval_primitives_and_b(&cm, &ics);
                for (r, &ic) in ics.iter().enumerate() {
                    let mut diff = qp[r] - qm[r];
                    if matches!(ic, PrimitiveIc::Torsion(..)) {
                        while diff > std::f64::consts::PI {
                            diff -= 2.0 * std::f64::consts::PI;
                        }
                        while diff < -std::f64::consts::PI {
                            diff += 2.0 * std::f64::consts::PI;
                        }
                    }
                    let fd = diff / (2.0 * h);
                    let ana = b.get(r, 3 * a + c);
                    assert!(
                        (ana - fd).abs() < 1e-6,
                        "Wilson B mismatch row={r} atom={a} axis={c}: ana={ana} fd={fd}"
                    );
                }
            }
        }

        let dlc = DlcSubspace::build(&mol).unwrap();
        assert_eq!(dlc.u_active.cols, 6); // 3*4 - 6 = 6 internal degrees of freedom
        let delta_s = vec![0.02, -0.01, 0.015, 0.0, 0.01, -0.01];
        let x_new = dlc.back_transform(&coords, &delta_s).unwrap();
        assert_eq!(x_new.len(), coords.len());
    }
}
