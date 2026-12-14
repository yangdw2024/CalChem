//! Exact quantum-mechanical solute potential and reaction field operator evaluation.

use calchem_basis::BasisSet;
use calchem_int::boys::boys_batch;
use calchem_int::primitive::{nuclear_vrr, GaussianPair};
use calchem_model::{CalcError, Molecule};
use calchem_tensor::Matrix2D;
use rayon::prelude::*;

use crate::cavity::MolecularCavity;
use crate::matrix::BoundaryMatrix;

/// Precomputed primitive pair entry for fast cavity potential construction.
struct ScreenedPrimPair {
    pair: GaussianPair,
    sh_max_m: usize,
    same_shell: bool,
    comps: Vec<([u8; 3], [u8; 3], usize, usize, f64)>,
}

/// Precomputed cavity potential operator engine.
///
/// Stores nuclear potentials $V_k^{\text{nuc}}$ and the 3-index one-electron potential
/// tensor $V_{k, \mu\nu} = \langle \mu | \frac{1}{\|\mathbf{r} - \mathbf{s}_k\|} | \nu \rangle$.
#[derive(Debug, Clone)]
pub struct CavityPotentialEngine {
    pub n_tesserae: usize,
    pub n_ao: usize,
    /// Nuclear electrostatic potential at each tessera (Hartree / e).
    pub v_nuc: Vec<f64>,
    /// Flattened 3-index tensor of size `n_tesserae * n_ao * n_ao`:
    /// `v_tessera_ao[k * n_ao * n_ao + mu * n_ao + nu]`.
    pub v_tessera_ao: Vec<f64>,
}

impl CavityPotentialEngine {
    /// Builds the potential engine for a given molecule, basis set, and cavity.
    pub fn build(
        mol: &Molecule,
        basis: &BasisSet,
        cavity: &MolecularCavity,
    ) -> Result<Self, CalcError> {
        let n_tesserae = cavity.n_tesserae();
        let n_ao = basis.n_ao;

        if n_tesserae == 0 {
            return Err(CalcError::InvalidMolecule("Empty cavity tesserae".into()));
        }

        // 1. Nuclear potential at each tessera: V_k^nuc = sum_A Z_eff(A) / |s_k - R_A|
        let nuclei: Vec<([f64; 3], f64)> = mol
            .atoms
            .iter()
            .enumerate()
            .map(|(i, a)| (a.position_bohr, basis.effective_nuclear_charge(mol, i)))
            .collect();

        let v_nuc: Vec<f64> = cavity
            .tesserae
            .iter()
            .map(|t| {
                let s = t.position_bohr;
                let mut v = 0.0;
                for &(r_a, z_a) in &nuclei {
                    let d = ((s[0] - r_a[0]).powi(2)
                        + (s[1] - r_a[1]).powi(2)
                        + (s[2] - r_a[2]).powi(2))
                    .sqrt()
                    .max(1e-10);
                    v += z_a / d;
                }
                v
            })
            .collect();

        // 2. Precompute maximum angular momentum and screened primitive pairs once
        let max_l = basis
            .shells
            .iter()
            .map(|sh| sh.shell_type.angular_momentum() as usize)
            .max()
            .unwrap_or(0);
        let max_m = 2 * max_l;

        let mut screened_pairs: Vec<ScreenedPrimPair> = Vec::new();
        for (ia_sh, sh_a) in basis.shells.iter().enumerate() {
            let comps_a = sh_a.components();
            let l_a = sh_a.shell_type.angular_momentum() as usize;

            for sh_b in basis.shells.iter().skip(ia_sh) {
                let comps_b = sh_b.components();
                let l_b = sh_b.shell_type.angular_momentum() as usize;
                let sh_max_m = l_a + l_b;
                let same_shell = std::ptr::eq(sh_a, sh_b);

                for (pa_idx, pa) in sh_a.primitives.iter().enumerate() {
                    for (pb_idx, pb) in sh_b.primitives.iter().enumerate() {
                        let pair = GaussianPair::new(
                            pa.exponent,
                            sh_a.center,
                            pb.exponent,
                            sh_b.center,
                        );
                        if pair.kab < 1e-14 {
                            continue;
                        }
                        let mut comps = Vec::with_capacity(comps_a.len() * comps_b.len());
                        for (ia, &ca) in comps_a.iter().enumerate() {
                            let mu = sh_a.ao_offset + ia;
                            let norm_a = sh_a.primitive_norm_for(pa_idx, ca);
                            for (ib, &cb) in comps_b.iter().enumerate() {
                                let nu = sh_b.ao_offset + ib;
                                let norm_b = sh_b.primitive_norm_for(pb_idx, cb);
                                let weight = pa.coeff * pb.coeff * norm_a * norm_b;
                                if (weight * pair.kab).abs() >= 1e-15 {
                                    comps.push((ca, cb, mu, nu, weight));
                                }
                            }
                        }
                        if !comps.is_empty() {
                            screened_pairs.push(ScreenedPrimPair {
                                pair,
                                sh_max_m,
                                same_shell,
                                comps,
                            });
                        }
                    }
                }
            }
        }

        // 3. Evaluate one-electron potential integrals V_{k, mu nu} in parallel across tesserae
        let n2 = n_ao * n_ao;
        let mut v_tessera_ao = vec![0.0f64; n_tesserae * n2];
        v_tessera_ao
            .par_chunks_exact_mut(n2)
            .enumerate()
            .for_each(|(k, blk)| {
                let s_k = cavity.tesserae[k].position_bohr;
                let mut boys_buf = vec![0.0f64; max_m + 1];

                for sp in &screened_pairs {
                    let dx = sp.pair.p[0] - s_k[0];
                    let dy = sp.pair.p[1] - s_k[1];
                    let dz = sp.pair.p[2] - s_k[2];
                    let pc2 = dx * dx + dy * dy + dz * dz;

                    boys_batch(sp.sh_max_m, sp.pair.gamma * pc2, &mut boys_buf);

                    for &(ca, cb, mu, nu, weight) in &sp.comps {
                        let val = nuclear_vrr(ca, cb, 0, &sp.pair, s_k, &boys_buf);
                        let term = weight * val;
                        blk[mu * n_ao + nu] += term;
                        if !sp.same_shell {
                            blk[nu * n_ao + mu] += term;
                        }
                    }
                }
            });

        Ok(Self {
            n_tesserae,
            n_ao,
            v_nuc,
            v_tessera_ao,
        })
    }

    /// Evaluates the electronic potential $V_k^{\text{el}}[P] = \sum_{\mu\nu} P_{\mu\nu} V_{k, \mu\nu}$
    /// at all tesserae from the total density matrix `p`.
    pub fn compute_electronic_potential(&self, p: &Matrix2D) -> Vec<f64> {
        let n_ao = self.n_ao;
        let n_tess = self.n_tesserae;
        let n2 = n_ao * n_ao;
        let mut v_el = vec![0.0f64; n_tess];
        let v_mat = faer::mat::from_row_major_slice::<f64, _, _>(&self.v_tessera_ao, n_tess, n2);
        let p_mat = faer::mat::from_row_major_slice::<f64, _, _>(&p.data, 1, n2);
        let out_mat = faer::mat::from_row_major_slice_mut::<f64, _, _>(&mut v_el, 1, n_tess);
        let par = if n_tess >= 32 {
            faer::Parallelism::Rayon(0)
        } else {
            faer::Parallelism::None
        };
        faer::linalg::matmul::matmul(out_mat, p_mat, v_mat.transpose(), None, 1.0, par);
        v_el
    }

    /// Evaluates total solute electrostatic potential $V_k^{\text{solute}} = V_k^{\text{nuc}} - V_k^{\text{el}}[P]$.
    pub fn compute_solute_potential(&self, p: &Matrix2D) -> Vec<f64> {
        let v_el = self.compute_electronic_potential(p);
        self.v_nuc
            .iter()
            .zip(v_el.iter())
            .map(|(&vn, &ve)| vn - ve)
            .collect()
    }

    /// Builds the reaction field Fock matrix $V^{\text{RF}}_{\mu\nu} = -\sum_k q_k V_{k, \mu\nu}$.
    pub fn compute_reaction_field_matrix(&self, q: &[f64]) -> Matrix2D {
        let n_ao = self.n_ao;
        let n_tess = self.n_tesserae;
        let n2 = n_ao * n_ao;
        let mut v_rf_data = vec![0.0f64; n2];
        let v_mat = faer::mat::from_row_major_slice::<f64, _, _>(&self.v_tessera_ao, n_tess, n2);
        let q_mat = faer::mat::from_row_major_slice::<f64, _, _>(&q[..n_tess], 1, n_tess);
        let out_mat = faer::mat::from_row_major_slice_mut::<f64, _, _>(&mut v_rf_data, 1, n2);
        let par = if n_tess >= 32 {
            faer::Parallelism::Rayon(0)
        } else {
            faer::Parallelism::None
        };
        faer::linalg::matmul::matmul(out_mat, q_mat, v_mat, None, -1.0, par);

        Matrix2D {
            rows: n_ao,
            cols: n_ao,
            data: v_rf_data,
        }
    }

    /// Evaluates batched linear-response reaction-field matrices $V^{\text{RF}}[D_{\text{sym}}]$
    /// for traceless symmetric transition densities (`solute_net_charge = None`).
    pub fn contract_lr_response_batch(
        &self,
        response_boundary: &BoundaryMatrix,
        matrix_scale: f64,
        d_sym_list: &[Matrix2D],
    ) -> Vec<Matrix2D> {
        if d_sym_list.is_empty() {
            return Vec::new();
        }
        let n_ao = self.n_ao;
        let n_tess = self.n_tesserae;
        let n2 = n_ao * n_ao;
        let n_vecs = d_sym_list.len();

        for d_sym in d_sym_list {
            assert_eq!(d_sym.rows, n_ao, "LR-PCM transition density rows mismatch");
            assert_eq!(d_sym.cols, n_ao, "LR-PCM transition density cols mismatch");
        }
        if matrix_scale.abs() < 1e-18 {
            return (0..n_vecs).map(|_| Matrix2D::zeros(n_ao, n_ao)).collect();
        }

        let mut d_pack = Vec::with_capacity(n_vecs * n2);
        for d_sym in d_sym_list {
            d_pack.extend_from_slice(&d_sym.data);
        }

        let par = if n_tess >= 32 {
            faer::Parallelism::Rayon(0)
        } else {
            faer::Parallelism::None
        };
        let v_mat = faer::mat::from_row_major_slice::<f64, _, _>(&self.v_tessera_ao, n_tess, n2);

        // Pass 1: delta_V(B x n_tess) = -1.0 * D(B x n2) * V(n_tess x n2)^T
        let mut dv_pack = vec![0.0f64; n_vecs * n_tess];
        {
            let d_mat = faer::mat::from_row_major_slice::<f64, _, _>(&d_pack, n_vecs, n2);
            let dv_mat =
                faer::mat::from_row_major_slice_mut::<f64, _, _>(&mut dv_pack, n_vecs, n_tess);
            faer::linalg::matmul::matmul(dv_mat, d_mat, v_mat.transpose(), None, -1.0, par);
        }

        // Solve boundary equations for each vector in parallel
        let q_rows: Vec<Vec<f64>> = (0..n_vecs)
            .into_par_iter()
            .map(|v_idx| {
                let dv = &dv_pack[v_idx * n_tess..(v_idx + 1) * n_tess];
                response_boundary
                    .solve_surface_charges_with_gauss(dv, matrix_scale, matrix_scale, None)
                    .expect("LR-PCM boundary dimensions must match cavity tesserae")
            })
            .collect();
        let mut q_pack = Vec::with_capacity(n_vecs * n_tess);
        for row in &q_rows {
            q_pack.extend_from_slice(row);
        }

        // Pass 2: V_rf(B x n2) = -1.0 * Q(B x n_tess) * V(n_tess x n2)
        let mut out_pack = vec![0.0f64; n_vecs * n2];
        {
            let q_mat = faer::mat::from_row_major_slice::<f64, _, _>(&q_pack, n_vecs, n_tess);
            let out_mat =
                faer::mat::from_row_major_slice_mut::<f64, _, _>(&mut out_pack, n_vecs, n2);
            faer::linalg::matmul::matmul(out_mat, q_mat, v_mat, None, -1.0, par);
        }

        (0..n_vecs)
            .map(|v_idx| Matrix2D {
                rows: n_ao,
                cols: n_ao,
                data: out_pack[v_idx * n2..(v_idx + 1) * n2].to_vec(),
            })
            .collect()
    }
}
