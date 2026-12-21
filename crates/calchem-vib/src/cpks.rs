//! Closed-shell (RHF / RKS) Batched Preconditioned Conjugate Gradient (PCG)
//! CPKS / CPHF solver for analytical second nuclear derivatives and Atomic Polar Tensors.
//!
//! Directly reuses SCF 2-electron engines (`RiJEngine`, `CosxEngine`, `DirectFockEngine`),
//! adiabatic XC response (`FxcKernel`, including meta-GGA tau), and equilibrium
//! solvation reaction-field response (`LrPcmKernel`).

use std::sync::Arc;

use calchem_basis::BasisSet;
use calchem_dft::{FxcKernel, GridLevel, MolecularGrid, UksFxcKernel, XcFunctional};
use calchem_int::{CosxEngine, DirectFockEngine, RiJEngine};
use calchem_model::{CalcError, Molecule, ScfOptions, ScfWavefunction, UhfWavefunction};
use calchem_scf::ScfReusableEngines;
use calchem_solv::LrPcmKernel;
use calchem_tensor::Matrix2D;
use rayon::prelude::*;

/// Inputs for solving the closed-shell CPKS linear system $A U^{(x)} = -Q^{(x)}$ across all $3N$ coordinates.
pub(crate) struct CpksInput<'a> {
    pub mol: &'a Molecule,
    pub basis: &'a BasisSet,
    pub wf: &'a ScfWavefunction,
    pub scf_opts: &'a ScfOptions,
    pub xc: Option<XcFunctional>,
    pub grid: Option<&'a MolecularGrid>,
    pub engines: &'a ScfReusableEngines,
    pub lr_kernel: Option<&'a LrPcmKernel>,
    pub ds: Vec<Matrix2D>,
    pub f_skel: Vec<Matrix2D>,
    pub tol: f64,
    pub max_iter: usize,
}

/// Converged CPKS orbital response vectors and overlap/CPKS contributions to the Hessian.
pub(crate) struct CpksResult {
    pub n_occ: usize,
    pub n_virt: usize,
    pub c_occ: Vec<f64>,
    pub c_virt: Vec<f64>,
    pub u_vecs: Vec<Vec<f64>>,
    pub s_oo: Vec<Vec<f64>>,
    pub hess_cpks_and_overlap: Matrix2D,
    pub iterations: usize,
    #[allow(dead_code)]
    pub max_residual_inf: f64,
    pub gpu_kernel_invocations: usize,
    pub gpu_fallback_invocations: usize,
}

#[inline]
pub(crate) fn gemm_nn(r: usize, c: usize, k: usize, a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0f64; r * c];
    if r == 0 || c == 0 || k == 0 {
        return out;
    }
    let left = faer::mat::from_row_major_slice::<f64, usize, usize>(a, r, k);
    let right = faer::mat::from_row_major_slice::<f64, usize, usize>(b, k, c);
    let out_mat = faer::mat::from_row_major_slice_mut::<f64, usize, usize>(&mut out, r, c);
    faer::linalg::matmul::matmul(out_mat, left, right, None, 1.0, faer::Parallelism::None);
    out
}

#[inline]
pub(crate) fn gemm_tn(r_a: usize, c_a: usize, c_b: usize, a: &[f64], b: &[f64]) -> Vec<f64> {
    // Computes A^T (c_a x r_a) * B (r_a x c_b) -> (c_a x c_b)
    let mut out = vec![0.0f64; c_a * c_b];
    if r_a == 0 || c_a == 0 || c_b == 0 {
        return out;
    }
    let left = faer::mat::from_row_major_slice::<f64, usize, usize>(a, r_a, c_a);
    let right = faer::mat::from_row_major_slice::<f64, usize, usize>(b, r_a, c_b);
    let out_mat = faer::mat::from_row_major_slice_mut::<f64, usize, usize>(&mut out, c_a, c_b);
    faer::linalg::matmul::matmul(
        out_mat,
        left.transpose(),
        right,
        None,
        1.0,
        faer::Parallelism::None,
    );
    out
}

#[inline]
pub(crate) fn gemm_nt(r_a: usize, c_a: usize, r_b: usize, a: &[f64], b: &[f64]) -> Vec<f64> {
    // Computes A (r_a x c_a) * B^T (c_a x r_b) -> (r_a x r_b)
    let mut out = vec![0.0f64; r_a * r_b];
    if r_a == 0 || c_a == 0 || r_b == 0 {
        return out;
    }
    let left = faer::mat::from_row_major_slice::<f64, usize, usize>(a, r_a, c_a);
    let right = faer::mat::from_row_major_slice::<f64, usize, usize>(b, r_b, c_a);
    let out_mat = faer::mat::from_row_major_slice_mut::<f64, usize, usize>(&mut out, r_a, r_b);
    faer::linalg::matmul::matmul(
        out_mat,
        left,
        right.transpose(),
        None,
        1.0,
        faer::Parallelism::None,
    );
    out
}

#[inline]
pub(crate) fn dot_slice(a: &[f64], b: &[f64]) -> f64 {
    let mut acc0 = 0.0f64;
    let mut acc1 = 0.0f64;
    let mut acc2 = 0.0f64;
    let mut acc3 = 0.0f64;
    let n = a.len();
    let mut i = 0usize;
    while i + 4 <= n {
        acc0 += a[i] * b[i];
        acc1 += a[i + 1] * b[i + 1];
        acc2 += a[i + 2] * b[i + 2];
        acc3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    let mut sum = (acc0 + acc1) + (acc2 + acc3);
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

/// Evaluates $H^+[M] = J[M] - \frac{1}{2} c_{\text{HF}} K[M] - \frac{1}{2} \beta_{\text{LR}} K_{\text{LR}}[M] + \frac{1}{2} \operatorname{Fxc}[M] + V_{\text{RF}}^{\text{eq}}[M]$.
struct HessResponseOp<'a> {
    basis: &'a BasisSet,
    use_df: bool,
    use_cosx: bool,
    c_hf: f64,
    omega: Option<f64>,
    lr_beta: f64,
    tight_thresh: f64,
    direct_k_thresh: f64,
    rij: Option<Arc<RiJEngine>>,
    cosx: Option<Arc<CosxEngine>>,
    direct_fock: Option<DirectFockEngine>,
    fxc: Option<FxcKernel>,
    lr_kernel: Option<&'a LrPcmKernel>,
}

impl<'a> HessResponseOp<'a> {
    #[allow(clippy::too_many_arguments)]
    fn build(
        mol: &Molecule,
        basis: &'a BasisSet,
        p_tot: &Matrix2D,
        scf_opts: &ScfOptions,
        xc: Option<XcFunctional>,
        grid: Option<&MolecularGrid>,
        engines: &ScfReusableEngines,
        lr_kernel: Option<&'a LrPcmKernel>,
    ) -> Result<Self, CalcError> {
        let (c_hf, omega, lr_beta) = match xc {
            None => (1.0, None, 0.0),
            Some(func) => {
                if let Some((alpha, beta, w)) = func.range_separated_params() {
                    (alpha, Some(w), beta)
                } else {
                    (func.exact_exchange_fraction(), None, 0.0)
                }
            }
        };
        let need_exx = c_hf.abs() >= 1e-15 || (omega.is_some() && lr_beta.abs() >= 1e-15);
        let tight_thresh = calchem_scf::fock_builder::resolve_tight_base(scf_opts.conv_density);
        let k_scale = c_hf.abs().max(lr_beta.abs()).max(0.05);
        // Match explicit COSX Hessian precision (5e-10 for B3LYP) and activate GPU-resident FP32 fast path.
        let direct_k_thresh = (tight_thresh / k_scale).max(5e-10);

        let rij = if scf_opts.density_fitting {
            if let Some(ref existing) = engines.rij {
                Some(Arc::clone(existing))
            } else {
                Some(Arc::new(RiJEngine::with_basis(
                    mol,
                    basis,
                    scf_opts.use_gpu,
                    scf_opts.jfit_basis,
                )?))
            }
        } else {
            None
        };

        let cosx = if need_exx && scf_opts.use_cosx {
            if let Some(ref existing) = engines.cosx {
                Some(Arc::clone(existing))
            } else {
                return Err(CalcError::UnsupportedMethod(
                    "COSX Hessian requested without initialized target CosxEngine".into(),
                ));
            }
        } else {
            None
        };

        let direct_fock = if !scf_opts.density_fitting || (need_exx && !scf_opts.use_cosx) {
            Some(DirectFockEngine::new_with_gpu(
                basis,
                tight_thresh.min(direct_k_thresh),
                scf_opts.use_gpu,
            ))
        } else {
            None
        };

        let fxc = match xc {
            Some(func) => {
                let g = grid.ok_or_else(|| {
                    CalcError::InvalidMolecule("DFT CPKS requires initialized MolecularGrid".into())
                })?;
                Some(FxcKernel::new_with_gpu_channels(
                    basis,
                    g,
                    func,
                    p_tot,
                    scf_opts.use_gpu,
                    false,
                ))
            }
            None => None,
        };

        Ok(Self {
            basis,
            use_df: scf_opts.density_fitting,
            use_cosx: scf_opts.use_cosx,
            c_hf,
            omega,
            lr_beta,
            tight_thresh,
            direct_k_thresh,
            rij,
            cosx,
            direct_fock,
            fxc,
            lr_kernel,
        })
    }

    fn apply_batch(&self, d_sym_list: &[Matrix2D]) -> Vec<Matrix2D> {
        let profile = std::env::var_os("CALCHEM_PROFILE").is_some();
        let b_len = d_sym_list.len();
        let n = self.basis.n_ao;
        let nn = n * n;
        if b_len == 0 {
            return Vec::new();
        }
        let mut out: Vec<Matrix2D> = (0..b_len).map(|_| Matrix2D::zeros(n, n)).collect();
        let need_exx =
            self.c_hf.abs() >= 1e-15 || (self.omega.is_some() && self.lr_beta.abs() >= 1e-15);

        let mut dt_rij = 0.0f64;
        let mut dt_cosx = 0.0f64;
        let mut dt_fxc = 0.0f64;
        if self.use_df {
            if let Some(ref rij) = self.rij {
                let t0 = std::time::Instant::now();
                let j_list = rij.build_coulomb_batch(self.basis, d_sym_list);
                dt_rij = t0.elapsed().as_secs_f64();
                for b in 0..b_len {
                    for idx in 0..nn {
                        out[b].data[idx] += j_list[b].data[idx];
                    }
                }
            }
            if need_exx {
                if self.use_cosx {
                    if let Some(ref cosx) = self.cosx {
                        let t0 = std::time::Instant::now();
                        let refs: Vec<&[f64]> =
                            d_sym_list.iter().map(|m| m.data.as_slice()).collect();
                        let is_anti = vec![false; b_len];
                        let k_list = cosx.build_k_batch_general_rsh(
                            &refs,
                            &is_anti,
                            self.c_hf,
                            self.lr_beta,
                            self.omega.unwrap_or(0.0),
                            self.direct_k_thresh,
                        );
                        dt_cosx = t0.elapsed().as_secs_f64();
                        for b in 0..b_len {
                            for idx in 0..nn {
                                out[b].data[idx] -= 0.5 * k_list[b][idx];
                            }
                        }
                    }
                } else if let Some(ref df) = self.direct_fock {
                    self.accum_exact_exchange(df, d_sym_list, &mut out);
                }
            }
        } else if let Some(ref df) = self.direct_fock {
            let need_std_k = self.c_hf.abs() >= 1e-15;
            let (j_list, k_std, _) = df.build_tddft_response_batch(
                self.basis,
                d_sym_list,
                &[],
                true,
                need_std_k,
                None,
                self.tight_thresh.min(self.direct_k_thresh),
            );
            for b in 0..b_len {
                for idx in 0..nn {
                    out[b].data[idx] += j_list[b].data[idx];
                }
                if need_std_k {
                    let s = -0.5 * self.c_hf;
                    for idx in 0..nn {
                        out[b].data[idx] += s * k_std[b].data[idx];
                    }
                }
            }
            if let Some(om) = self.omega {
                if self.lr_beta.abs() >= 1e-15 {
                    let (_, k_lr, _) = df.build_tddft_response_batch(
                        self.basis,
                        d_sym_list,
                        &[],
                        false,
                        true,
                        Some(om),
                        self.tight_thresh / self.lr_beta.abs().max(0.05),
                    );
                    let s = -0.5 * self.lr_beta;
                    for b in 0..b_len {
                        for idx in 0..nn {
                            out[b].data[idx] += s * k_lr[b].data[idx];
                        }
                    }
                }
            }
        }

        if let Some(ref fxc) = self.fxc {
            let t0 = std::time::Instant::now();
            let vxc_list = fxc.contract_batch(d_sym_list, false);
            dt_fxc = t0.elapsed().as_secs_f64();
            for b in 0..b_len {
                for idx in 0..nn {
                    out[b].data[idx] += 0.5 * vxc_list[b].data[idx];
                }
            }
        }
        if profile {
            eprintln!("[cpks_op] vecs={b_len} rij={dt_rij:.3}s cosx={dt_cosx:.3}s fxc={dt_fxc:.3}s");
        }

        if let Some(lr) = self.lr_kernel {
            let vpcm_list = lr.contract_batch(d_sym_list);
            for b in 0..b_len {
                for idx in 0..nn {
                    out[b].data[idx] += vpcm_list[b].data[idx];
                }
            }
        }

        out
    }

    fn accum_exact_exchange(
        &self,
        df: &DirectFockEngine,
        d_sym_list: &[Matrix2D],
        out: &mut [Matrix2D],
    ) {
        let b_len = d_sym_list.len();
        let nn = self.basis.n_ao * self.basis.n_ao;
        if self.c_hf.abs() >= 1e-15 {
            let (_, k_std, _) = df.build_tddft_response_batch(
                self.basis,
                d_sym_list,
                &[],
                false,
                true,
                None,
                self.tight_thresh / self.c_hf.abs().max(0.05),
            );
            let s = -0.5 * self.c_hf;
            for b in 0..b_len {
                for idx in 0..nn {
                    out[b].data[idx] += s * k_std[b].data[idx];
                }
            }
        }
        if let Some(om) = self.omega {
            if self.lr_beta.abs() >= 1e-15 {
                let (_, k_lr, _) = df.build_tddft_response_batch(
                    self.basis,
                    d_sym_list,
                    &[],
                    false,
                    true,
                    Some(om),
                    self.tight_thresh / self.lr_beta.abs().max(0.05),
                );
                let s = -0.5 * self.lr_beta;
                for b in 0..b_len {
                    for idx in 0..nn {
                        out[b].data[idx] += s * k_lr[b].data[idx];
                    }
                }
            }
        }
    }

    fn non_engine_telemetry(&self) -> (usize, usize) {
        let mut k = 0usize;
        let mut fb = 0usize;
        if let Some(ref df) = self.direct_fock {
            let (dk, dfb) = df.gpu_telemetry();
            k += dk;
            fb += dfb;
        }
        if let Some(ref fxc) = self.fxc {
            k += fxc.gpu_kernel_invocations();
            fb += fxc.gpu_fallback_invocations();
        }
        (k, fb)
    }
}

/// Solves all $3N$ closed-shell CPKS linear systems and evaluates the overlap/response Hessian block.
pub(crate) fn solve_closed_shell_cpks(input: CpksInput<'_>) -> Result<CpksResult, CalcError> {
    let wf = input.wf;
    let mol = input.mol;
    let basis = input.basis;
    let n_atoms = mol.atoms.len();
    let dim = 3 * n_atoms;
    let n_ao = basis.n_ao;
    let n_mo = wf.n_mo;
    let stride = wf.mo_row_stride().ok_or_else(|| {
        CalcError::InvalidMolecule("Wavefunction MO coefficient buffer has inconsistent stride".into())
    })?;

    let (n_occ, n_beta) = basis.validate_rhf_valence(mol)?;
    if n_occ != n_beta || n_mo < n_occ {
        return Err(CalcError::UnsupportedMethod(
            "Closed-shell CPKS requires balanced valence orbitals and n_mo >= n_occ".into(),
        ));
    }
    let n_virt = n_mo - n_occ;
    if input.ds.len() != dim || input.f_skel.len() != dim {
        return Err(CalcError::InvalidMolecule(format!(
            "CPKS derivative slice dimension mismatch: expected {dim}, got ds={}, f_skel={}",
            input.ds.len(),
            input.f_skel.len()
        )));
    }

    let mut c_occ = vec![0.0f64; n_ao * n_occ];
    let mut c_virt = vec![0.0f64; n_ao * n_virt];
    for mu in 0..n_ao {
        let src_row = &wf.mo_coefficients[mu * stride..(mu + 1) * stride];
        c_occ[mu * n_occ..(mu + 1) * n_occ].copy_from_slice(&src_row[..n_occ]);
        if n_virt > 0 {
            c_virt[mu * n_virt..(mu + 1) * n_virt].copy_from_slice(&src_row[n_occ..n_occ + n_virt]);
        }
    }
    let eps_occ = &wf.mo_energies[..n_occ];
    let eps_virt = &wf.mo_energies[n_occ..n_mo];

    let p_tot = Matrix2D {
        rows: n_ao,
        cols: n_ao,
        data: wf.density_alpha.clone(),
    };

    // Project S^{(x)} and F^{[x]} into MO blocks (oo, ov) in parallel.
    let s_oo: Vec<Vec<f64>> = input
        .ds
        .par_iter()
        .map(|s| {
            let sc = gemm_nn(n_ao, n_occ, n_ao, &s.data, &c_occ);
            gemm_tn(n_ao, n_occ, n_occ, &c_occ, &sc)
        })
        .collect();

    let f_oo: Vec<Vec<f64>> = input
        .f_skel
        .par_iter()
        .map(|f| {
            let fc = gemm_nn(n_ao, n_occ, n_ao, &f.data, &c_occ);
            gemm_tn(n_ao, n_occ, n_occ, &c_occ, &fc)
        })
        .collect();

    let mut q_rhs: Vec<Vec<f64>> = if n_occ > 0 && n_virt > 0 {
        (0..dim)
            .into_par_iter()
            .map(|x| {
                let s_cv = gemm_nn(n_ao, n_virt, n_ao, &input.ds[x].data, &c_virt);
                let s_ov = gemm_tn(n_ao, n_occ, n_virt, &c_occ, &s_cv);
                let f_cv = gemm_nn(n_ao, n_virt, n_ao, &input.f_skel[x].data, &c_virt);
                let mut q = gemm_tn(n_ao, n_occ, n_virt, &c_occ, &f_cv);
                for i in 0..n_occ {
                    let ei = eps_occ[i];
                    let off = i * n_virt;
                    for a in 0..n_virt {
                        q[off + a] -= ei * s_ov[off + a];
                    }
                }
                q
            })
            .collect()
    } else {
        vec![Vec::new(); dim]
    };

    // Drop large AO skeleton matrices before response kernel setup + batched PCG.
    drop(input.ds);
    drop(input.f_skel);

    let op = HessResponseOp::build(
        mol,
        basis,
        &p_tot,
        input.scf_opts,
        input.xc,
        input.grid,
        input.engines,
        input.lr_kernel,
    )?;

    // Choose AO matrix chunk size keeping peak AO workspace bounded while batching <=500 AO molecules in 1 pass.
    let bytes_per_mat = (n_ao * n_ao * 8).max(8);
    let chunk_size = if n_ao <= 500 {
        (168 * 1024 * 1024 / bytes_per_mat).clamp(4, 112)
    } else {
        (96 * 1024 * 1024 / bytes_per_mat).clamp(4, 48)
    };

    // Evaluate H^+[P_ovl^{(x)}] where P_ovl^{(x)} = -2 C_o S_oo^{(x)} C_o^T in chunks.
    let mut hp_ovl_oo: Vec<Vec<f64>> = vec![vec![0.0f64; n_occ * n_occ]; dim];
    if n_occ > 0 && dim > 0 {
        for start in (0..dim).step_by(chunk_size) {
            let end = (start + chunk_size).min(dim);
            let p_ovl_chunk: Vec<Matrix2D> = (start..end)
                .into_par_iter()
                .map(|x| {
                    let mut tmp = gemm_nn(n_ao, n_occ, n_occ, &c_occ, &s_oo[x]);
                    for v in &mut tmp {
                        *v *= -2.0;
                    }
                    let mut mat = gemm_nt(n_ao, n_occ, n_ao, &tmp, &c_occ);
                    for r in 0..n_ao {
                        for c in (r + 1)..n_ao {
                            let sym = 0.5 * (mat[r * n_ao + c] + mat[c * n_ao + r]);
                            mat[r * n_ao + c] = sym;
                            mat[c * n_ao + r] = sym;
                        }
                    }
                    Matrix2D {
                        rows: n_ao,
                        cols: n_ao,
                        data: mat,
                    }
                })
                .collect();

            let hp_chunk = op.apply_batch(&p_ovl_chunk);

            let oo_chunk: Vec<Vec<f64>> = hp_chunk
                .par_iter()
                .map(|hp| {
                    let hpc = gemm_nn(n_ao, n_occ, n_ao, &hp.data, &c_occ);
                    gemm_tn(n_ao, n_occ, n_occ, &c_occ, &hpc)
                })
                .collect();
            for (loc, x) in (start..end).enumerate() {
                hp_ovl_oo[x] = oo_chunk[loc].clone();
            }

            if n_virt > 0 {
                let ov_chunk: Vec<Vec<f64>> = hp_chunk
                    .par_iter()
                    .map(|hp| {
                        let hpcv = gemm_nn(n_ao, n_virt, n_ao, &hp.data, &c_virt);
                        gemm_tn(n_ao, n_occ, n_virt, &c_occ, &hpcv)
                    })
                    .collect();
                for (loc, x) in (start..end).enumerate() {
                    let qx = &mut q_rhs[x];
                    for (dst, &src) in qx.iter_mut().zip(ov_chunk[loc].iter()) {
                        *dst += src;
                    }
                }
            }
        }
    }

    // Assemble overlap-only Hessian terms (symmetric in x, y).
    let mut hess_cpks_and_overlap = Matrix2D::zeros(dim, dim);
    for x in 0..dim {
        for y in x..dim {
            let tr_sy_fx = dot_slice(&s_oo[y], &f_oo[x]);
            let tr_sx_fy = dot_slice(&s_oo[x], &f_oo[y]);
            let tr_sx_hpovly = dot_slice(&s_oo[x], &hp_ovl_oo[y]);
            let tr_sy_hpovlx = dot_slice(&s_oo[y], &hp_ovl_oo[x]);
            let mut eps_sum = 0.0f64;
            for i in 0..n_occ {
                let ei = eps_occ[i];
                let off = i * n_occ;
                for j in 0..n_occ {
                    let sij_x = s_oo[x][off + j];
                    let sij_y = s_oo[y][off + j];
                    eps_sum += (ei + eps_occ[j]) * sij_x * sij_y;
                }
            }
            let val = -2.0 * tr_sy_fx - 2.0 * tr_sx_fy - (tr_sx_hpovly + tr_sy_hpovlx)
                + 2.0 * eps_sum;
            hess_cpks_and_overlap.set(x, y, val);
            hess_cpks_and_overlap.set(y, x, val);
        }
    }
    drop(f_oo);
    drop(hp_ovl_oo);

    // Solve batched CPKS A U^{(x)} = -Q^{(x)} via preconditioned CG with per-column active tracking.
    let n_ov = n_occ * n_virt;
    let mut u_vecs: Vec<Vec<f64>> = vec![vec![0.0f64; n_ov]; dim];
    let mut iters_used = 0usize;
    let mut final_max_r_inf = 0.0f64;

    if n_ov > 0 && dim > 0 {
        let mut delta_eps = vec![0.0f64; n_ov];
        let mut inv_diag = vec![0.0f64; n_ov];
        for i in 0..n_occ {
            let ei = eps_occ[i];
            let off = i * n_virt;
            for a in 0..n_virt {
                let de = eps_virt[a] - ei;
                delta_eps[off + a] = de;
                inv_diag[off + a] = if de.abs() < 1e-8 { 0.0 } else { 1.0 / de };
            }
        }

        let inf_norm = |v: &[f64]| -> f64 { v.iter().fold(0.0f64, |m, &x| m.max(x.abs())) };

        let apply_ov = |resp_op: &HessResponseOp<'_>,
                        cols: &[usize],
                        vecs: &[Vec<f64>]|
         -> Vec<Vec<f64>> {
            let mut out = Vec::with_capacity(cols.len());
            for act_chunk in cols.chunks(chunk_size) {
                let d_sym_chunk: Vec<Matrix2D> = act_chunk
                    .par_iter()
                    .map(|&col| {
                        let co_u = gemm_nn(n_ao, n_virt, n_occ, &c_occ, &vecs[col]);
                        let mut asym = gemm_nt(n_ao, n_virt, n_ao, &co_u, &c_virt);
                        for mu in 0..n_ao {
                            for nu in (mu + 1)..n_ao {
                                let s = 0.5 * (asym[mu * n_ao + nu] + asym[nu * n_ao + mu]);
                                asym[mu * n_ao + nu] = s;
                                asym[nu * n_ao + mu] = s;
                            }
                        }
                        Matrix2D {
                            rows: n_ao,
                            cols: n_ao,
                            data: asym,
                        }
                    })
                    .collect();

                let hp_chunk = resp_op.apply_batch(&d_sym_chunk);

                let mut ap_chunk: Vec<Vec<f64>> = act_chunk
                    .par_iter()
                    .zip(&hp_chunk)
                    .map(|(&col, hp)| {
                        let hp_cv = gemm_nn(n_ao, n_virt, n_ao, &hp.data, &c_virt);
                        let ov = gemm_tn(n_ao, n_occ, n_virt, &c_occ, &hp_cv);
                        let v = &vecs[col];
                        (0..n_ov)
                            .map(|idx| delta_eps[idx] * v[idx] + 4.0 * ov[idx])
                            .collect()
                    })
                    .collect();
                out.append(&mut ap_chunk);
            }
            out
        };

        let run_pcg_phase = |resp_op: &HessResponseOp<'_>,
                             u_vecs: &mut [Vec<f64>],
                             r_vecs: &mut [Vec<f64>],
                             tol: f64,
                             max_iter: usize,
                             allow_plateau_stop: bool,
                             label: &str|
         -> (usize, Vec<f64>) {
            let mut z_vecs: Vec<Vec<f64>> = r_vecs
                .par_iter()
                .map(|r| r.iter().zip(&inv_diag).map(|(&rv, &id)| rv * id).collect())
                .collect();
            let mut p_vecs = z_vecs.clone();
            let mut rz_old: Vec<f64> = r_vecs
                .par_iter()
                .zip(&z_vecs)
                .map(|(r, z)| dot_slice(r, z))
                .collect();
            let mut r_inf: Vec<f64> = r_vecs.par_iter().map(|r| inf_norm(r)).collect();
            let mut best_r_inf = r_inf.clone();
            let mut best_u = u_vecs.to_vec();
            let mut plateau = vec![0usize; dim];
            let mut active: Vec<usize> = (0..dim).filter(|&x| r_inf[x] > tol).collect();
            let plateau_tol = tol.max(if input.scf_opts.use_gpu { 1e-7 } else { 1e-8 });
            let profile = std::env::var_os("CALCHEM_PROFILE").is_some();
            let mut phase_iters = 0usize;

            for iter in 1..=max_iter {
                let t_it0 = std::time::Instant::now();
                if active.is_empty() {
                    break;
                }
                phase_iters = iter;
                let ap_all = apply_ov(resp_op, &active, &p_vecs);

                for (&col, ap) in active.iter().zip(&ap_all) {
                    let p_ap = dot_slice(&p_vecs[col], ap);
                    if !p_ap.is_finite() || p_ap.abs() < 1e-30 {
                        plateau[col] = 999;
                        continue;
                    }
                    let alpha = rz_old[col] / p_ap;
                    if !alpha.is_finite() {
                        plateau[col] = 999;
                        continue;
                    }
                    for idx in 0..n_ov {
                        u_vecs[col][idx] += alpha * p_vecs[col][idx];
                        r_vecs[col][idx] -= alpha * ap[idx];
                        z_vecs[col][idx] = inv_diag[idx] * r_vecs[col][idx];
                    }
                    let cur_inf = inf_norm(&r_vecs[col]);
                    r_inf[col] = cur_inf;
                    if cur_inf < best_r_inf[col] * (1.0 - 1e-4) {
                        best_r_inf[col] = cur_inf;
                        best_u[col].copy_from_slice(&u_vecs[col]);
                        plateau[col] = 0;
                    } else if cur_inf < best_r_inf[col] {
                        best_r_inf[col] = cur_inf;
                        best_u[col].copy_from_slice(&u_vecs[col]);
                        plateau[col] += 1;
                    } else {
                        plateau[col] += 1;
                    }
                    let rz_new = dot_slice(&r_vecs[col], &z_vecs[col]);
                    let beta = if rz_old[col].abs() > 1e-30 {
                        rz_new / rz_old[col]
                    } else {
                        0.0
                    };
                    rz_old[col] = rz_new;
                    for idx in 0..n_ov {
                        p_vecs[col][idx] = z_vecs[col][idx] + beta * p_vecs[col][idx];
                    }
                }

                let mut next_active = Vec::with_capacity(active.len());
                for &col in &active {
                    if r_inf[col] <= tol {
                        continue;
                    }
                    if allow_plateau_stop
                        && input.scf_opts.use_gpu
                        && ((best_r_inf[col] <= 1e-8 && plateau[col] >= 2)
                            || (best_r_inf[col] <= plateau_tol && plateau[col] >= 4))
                    {
                        u_vecs[col].copy_from_slice(&best_u[col]);
                        r_inf[col] = best_r_inf[col];
                        continue;
                    }
                    if allow_plateau_stop && plateau[col] >= 999 && best_r_inf[col] <= 1e-7 {
                        u_vecs[col].copy_from_slice(&best_u[col]);
                        r_inf[col] = best_r_inf[col];
                        continue;
                    }
                    next_active.push(col);
                }
                active = next_active;
                if profile {
                    let mx = r_inf.iter().copied().fold(0.0f64, f64::max);
                    eprintln!(
                        "[{label}] iter={iter} wall={:.3}s next_active={} max_r={mx:.3e}",
                        t_it0.elapsed().as_secs_f64(),
                        active.len()
                    );
                }
            }
            (phase_iters, r_inf)
        };

        let profile = std::env::var_os("CALCHEM_PROFILE").is_some();
        let mut r_vecs: Vec<Vec<f64>> = q_rhs
            .iter()
            .map(|q| q.iter().map(|&v| -v).collect())
            .collect();

        // Optional Stage-1 coarse-grid warm-start for medium/large systems (converged on exact target op in Stage-2).
        let use_coarse_pre = dim * n_ov >= 150_000
            && input.tol < 1e-4
            && (input.engines.cosx_coarse.is_some()
                || input.grid.is_some_and(|g| g.level != GridLevel::Coarse));
        let mut extra_kernels = 0usize;
        let mut extra_fallbacks = 0usize;
        if use_coarse_pre {
            let t_pre0 = std::time::Instant::now();
            let coarse_grid = input
                .grid
                .map(|_| MolecularGrid::build_for_basis(mol, basis, GridLevel::Coarse));
            let coarse_engines = ScfReusableEngines {
                cosx: input
                    .engines
                    .cosx_coarse
                    .clone()
                    .or_else(|| input.engines.cosx.clone()),
                cosx_coarse: None,
                rij: input.engines.rij.clone(),
            };
            let mut op_coarse = HessResponseOp::build(
                mol,
                basis,
                &p_tot,
                input.scf_opts,
                input.xc,
                coarse_grid.as_ref(),
                &coarse_engines,
                input.lr_kernel,
            )?;
            op_coarse.direct_k_thresh = (op_coarse.direct_k_thresh * 4.0).max(5e-9);
            let pre_tol = (input.tol * 2.0).max(5e-6).min(1e-4);
            let (pre_iters, _) = run_pcg_phase(
                &op_coarse,
                &mut u_vecs,
                &mut r_vecs,
                pre_tol,
                14,
                false,
                "cpks_coarse",
            );
            iters_used += pre_iters;

            // Recompute exact target-grid residual r = -Q - A_fine U_0 before defect-correction / Stage-2 polish.
            let all_cols: Vec<usize> = (0..dim).collect();
            let au0 = apply_ov(&op, &all_cols, &u_vecs);
            for x in 0..dim {
                for idx in 0..n_ov {
                    r_vecs[x][idx] = -q_rhs[x][idx] - au0[x][idx];
                }
            }

            // Single coarse-grid defect-correction step: A_fine(u + d) = A_fine u + A_fine d, solving A_coarse d ~ r.
            for _dc_step in 0..1 {
                let mut cur_r_inf = vec![0.0f64; dim];
                for x in 0..dim {
                    cur_r_inf[x] = r_vecs[x].iter().fold(0.0f64, |m, &v| m.max(v.abs()));
                }
                let dc_active: Vec<usize> = (0..dim).filter(|&x| cur_r_inf[x] > input.tol).collect();
                if dc_active.is_empty() {
                    break;
                }
                let max_cur_r = cur_r_inf.iter().copied().fold(0.0f64, f64::max);
                let dc_tol = (0.05 * max_cur_r).max(input.tol * 0.25);
                let mut d_vecs = vec![vec![0.0f64; n_ov]; dim];
                let mut r_dc = vec![vec![0.0f64; n_ov]; dim];
                for &x in &dc_active {
                    r_dc[x].copy_from_slice(&r_vecs[x]);
                }
                let (dc_iters, _) = run_pcg_phase(
                    &op_coarse,
                    &mut d_vecs,
                    &mut r_dc,
                    dc_tol,
                    6,
                    false,
                    "cpks_dc",
                );
                iters_used += dc_iters;
                let ad = apply_ov(&op, &dc_active, &d_vecs);
                let mut new_max_r = 0.0f64;
                for (idx, &x) in dc_active.iter().enumerate() {
                    let mut col_max = 0.0f64;
                    for k in 0..n_ov {
                        let rn = r_vecs[x][k] - ad[idx][k];
                        col_max = col_max.max(rn.abs());
                    }
                    new_max_r = new_max_r.max(col_max);
                }
                if new_max_r < max_cur_r * 0.7 {
                    for (idx, &x) in dc_active.iter().enumerate() {
                        for k in 0..n_ov {
                            u_vecs[x][k] += d_vecs[x][k];
                            r_vecs[x][k] -= ad[idx][k];
                        }
                    }
                } else {
                    break;
                }
            }

            let (ck, cfb) = op_coarse.non_engine_telemetry();
            extra_kernels += ck;
            extra_fallbacks += cfb;
            drop(op_coarse);
            drop(coarse_grid);
            if profile {
                eprintln!(
                    "[cpks_pre] coarse_iters={pre_iters} wall={:.3}s",
                    t_pre0.elapsed().as_secs_f64()
                );
            }
        }

        let (fine_iters, r_inf) = run_pcg_phase(
            &op,
            &mut u_vecs,
            &mut r_vecs,
            input.tol,
            input.max_iter,
            true,
            "cpks_iter",
        );
        iters_used += fine_iters;

        final_max_r_inf = r_inf.iter().copied().fold(0.0f64, f64::max);
        let hard_fail_tol = input.tol.max(1e-6);
        if !final_max_r_inf.is_finite() || final_max_r_inf > hard_fail_tol {
            return Err(CalcError::NotConverged {
                iterations: iters_used,
                delta_e: final_max_r_inf,
                rms_d: final_max_r_inf,
            });
        }

        // Accumulate +4 * sum_{ia} Q_{ia}^{(x)} U_{ia}^{(y)} and symmetrize.
        for x in 0..dim {
            for y in x..dim {
                let c_xy = 4.0 * dot_slice(&q_rhs[x], &u_vecs[y]);
                let c_yx = 4.0 * dot_slice(&q_rhs[y], &u_vecs[x]);
                let avg = 0.5 * (c_xy + c_yx);
                let prev = hess_cpks_and_overlap.get(x, y);
                hess_cpks_and_overlap.set(x, y, prev + avg);
                hess_cpks_and_overlap.set(y, x, prev + avg);
            }
        }
        let (ok, ofb) = op.non_engine_telemetry();
        let (gpu_kernel_invocations, gpu_fallback_invocations) = (ok + extra_kernels, ofb + extra_fallbacks);

        return Ok(CpksResult {
            n_occ,
            n_virt,
            c_occ,
            c_virt,
            u_vecs,
            s_oo,
            hess_cpks_and_overlap,
            iterations: iters_used,
            max_residual_inf: final_max_r_inf,
            gpu_kernel_invocations,
            gpu_fallback_invocations,
        });
    }

    let (gpu_kernel_invocations, gpu_fallback_invocations) = op.non_engine_telemetry();

    Ok(CpksResult {
        n_occ,
        n_virt,
        c_occ,
        c_virt,
        u_vecs,
        s_oo,
        hess_cpks_and_overlap,
        iterations: iters_used,
        max_residual_inf: final_max_r_inf,
        gpu_kernel_invocations,
        gpu_fallback_invocations,
    })
}

/// Inputs for solving the open-shell (UHF/UKS) CPKS linear system in joint $(\alpha\text{-}ov \oplus \beta\text{-}ov)$ space.
pub(crate) struct UksCpksInput<'a> {
    pub mol: &'a Molecule,
    pub basis: &'a BasisSet,
    pub wf: &'a UhfWavefunction,
    pub scf_opts: &'a ScfOptions,
    pub xc: Option<XcFunctional>,
    pub grid: Option<&'a MolecularGrid>,
    pub engines: &'a ScfReusableEngines,
    pub lr_kernel: Option<&'a LrPcmKernel>,
    pub ds: Vec<Matrix2D>,
    pub fa_skel: Vec<Matrix2D>,
    pub fb_skel: Vec<Matrix2D>,
    pub tol: f64,
    pub max_iter: usize,
}

/// Converged open-shell CPKS orbital response vectors and overlap/CPKS contributions to the Hessian.
pub(crate) struct UksCpksResult {
    pub n_alpha: usize,
    pub n_beta: usize,
    pub n_virt_alpha: usize,
    pub n_virt_beta: usize,
    pub c_occ_a: Vec<f64>,
    pub c_virt_a: Vec<f64>,
    pub c_occ_b: Vec<f64>,
    pub c_virt_b: Vec<f64>,
    pub ua_vecs: Vec<Vec<f64>>,
    pub ub_vecs: Vec<Vec<f64>>,
    pub s_oo_a: Vec<Vec<f64>>,
    pub s_oo_b: Vec<Vec<f64>>,
    pub hess_cpks_and_overlap: Matrix2D,
    pub iterations: usize,
    #[allow(dead_code)]
    pub max_residual_inf: f64,
    pub gpu_kernel_invocations: usize,
    pub gpu_fallback_invocations: usize,
}

/// Spin-resolved linear response operator:
/// $H_\sigma[\delta P_\alpha, \delta P_\beta] = J[\delta P_\alpha + \delta P_\beta]
/// - c_{\text{HF}} K[\delta P_\sigma] - \beta_{\text{LR}} K_{\text{LR}}[\delta P_\sigma]
/// + V_{\text{xc},\sigma}[\delta P_\alpha, \delta P_\beta] + V_{\text{RF}}^{\text{eq}}[\delta P_\alpha + \delta P_\beta]$.
struct UksHessResponseOp<'a> {
    basis: &'a BasisSet,
    use_df: bool,
    use_cosx: bool,
    c_hf: f64,
    omega: Option<f64>,
    lr_beta: f64,
    tight_thresh: f64,
    direct_k_thresh: f64,
    rij: Option<Arc<RiJEngine>>,
    cosx: Option<Arc<CosxEngine>>,
    direct_fock: Option<DirectFockEngine>,
    fxc: Option<UksFxcKernel>,
    lr_kernel: Option<&'a LrPcmKernel>,
}

impl<'a> UksHessResponseOp<'a> {
    #[allow(clippy::too_many_arguments)]
    fn build(
        mol: &Molecule,
        basis: &'a BasisSet,
        p_alpha: &Matrix2D,
        p_beta: &Matrix2D,
        scf_opts: &ScfOptions,
        xc: Option<XcFunctional>,
        grid: Option<&MolecularGrid>,
        engines: &ScfReusableEngines,
        lr_kernel: Option<&'a LrPcmKernel>,
    ) -> Result<Self, CalcError> {
        let (c_hf, omega, lr_beta) = match xc {
            None => (1.0, None, 0.0),
            Some(func) => {
                if let Some((alpha, beta, w)) = func.range_separated_params() {
                    (alpha, Some(w), beta)
                } else {
                    (func.exact_exchange_fraction(), None, 0.0)
                }
            }
        };
        let need_exx = c_hf.abs() >= 1e-15 || (omega.is_some() && lr_beta.abs() >= 1e-15);
        let tight_thresh = calchem_scf::fock_builder::resolve_tight_base(scf_opts.conv_density);
        let k_scale = c_hf.abs().max(lr_beta.abs()).max(0.05);
        let direct_k_thresh = (tight_thresh / k_scale).max(5e-10);

        let rij = if scf_opts.density_fitting {
            if let Some(ref existing) = engines.rij {
                Some(Arc::clone(existing))
            } else {
                Some(Arc::new(RiJEngine::with_basis(
                    mol,
                    basis,
                    scf_opts.use_gpu,
                    scf_opts.jfit_basis,
                )?))
            }
        } else {
            None
        };

        let cosx = if need_exx && scf_opts.use_cosx {
            if let Some(ref existing) = engines.cosx {
                Some(Arc::clone(existing))
            } else {
                return Err(CalcError::UnsupportedMethod(
                    "Open-shell COSX Hessian requested without initialized target CosxEngine".into(),
                ));
            }
        } else {
            None
        };

        let direct_fock = if !scf_opts.density_fitting || (need_exx && !scf_opts.use_cosx) {
            Some(DirectFockEngine::new_with_gpu(
                basis,
                tight_thresh.min(direct_k_thresh),
                scf_opts.use_gpu,
            ))
        } else {
            None
        };

        let fxc = match xc {
            Some(func) => {
                let g = grid.ok_or_else(|| {
                    CalcError::InvalidMolecule("UKS CPKS requires initialized MolecularGrid".into())
                })?;
                Some(UksFxcKernel::new_with_gpu(
                    basis,
                    g,
                    func,
                    p_alpha,
                    p_beta,
                    scf_opts.use_gpu,
                ))
            }
            None => None,
        };

        Ok(Self {
            basis,
            use_df: scf_opts.density_fitting,
            use_cosx: scf_opts.use_cosx,
            c_hf,
            omega,
            lr_beta,
            tight_thresh,
            direct_k_thresh,
            rij,
            cosx,
            direct_fock,
            fxc,
            lr_kernel,
        })
    }

    fn apply_batch(&self, da_list: &[Matrix2D], db_list: &[Matrix2D]) -> (Vec<Matrix2D>, Vec<Matrix2D>) {
        let b_len = da_list.len();
        let n = self.basis.n_ao;
        let nn = n * n;
        if b_len == 0 {
            return (Vec::new(), Vec::new());
        }
        let mut out_a: Vec<Matrix2D> = (0..b_len).map(|_| Matrix2D::zeros(n, n)).collect();
        let mut out_b: Vec<Matrix2D> = (0..b_len).map(|_| Matrix2D::zeros(n, n)).collect();
        let d_tot_list: Vec<Matrix2D> = (0..b_len)
            .map(|b| {
                let mut data = vec![0.0f64; nn];
                for i in 0..nn {
                    data[i] = da_list[b].data[i] + db_list[b].data[i];
                }
                Matrix2D {
                    rows: n,
                    cols: n,
                    data,
                }
            })
            .collect();

        let need_exx =
            self.c_hf.abs() >= 1e-15 || (self.omega.is_some() && self.lr_beta.abs() >= 1e-15);

        if self.use_df {
            if let Some(ref rij) = self.rij {
                let j_list = rij.build_coulomb_batch(self.basis, &d_tot_list);
                for b in 0..b_len {
                    for idx in 0..nn {
                        let jv = j_list[b].data[idx];
                        out_a[b].data[idx] += jv;
                        out_b[b].data[idx] += jv;
                    }
                }
            }
            if need_exx {
                if self.use_cosx {
                    if let Some(ref cosx) = self.cosx {
                        let mut refs: Vec<&[f64]> = Vec::with_capacity(2 * b_len);
                        for m in da_list {
                            refs.push(m.data.as_slice());
                        }
                        for m in db_list {
                            refs.push(m.data.as_slice());
                        }
                        let is_anti = vec![false; 2 * b_len];
                        let k_list = cosx.build_k_batch_general_rsh(
                            &refs,
                            &is_anti,
                            self.c_hf,
                            self.lr_beta,
                            self.omega.unwrap_or(0.0),
                            self.direct_k_thresh,
                        );
                        for b in 0..b_len {
                            for idx in 0..nn {
                                out_a[b].data[idx] -= k_list[b][idx];
                                out_b[b].data[idx] -= k_list[b_len + b][idx];
                            }
                        }
                    }
                } else if let Some(ref df) = self.direct_fock {
                    self.accum_exact_exchange_spin(df, da_list, db_list, &mut out_a, &mut out_b);
                }
            }
        } else if let Some(ref df) = self.direct_fock {
            let (j_list, _, _) = df.build_tddft_response_batch(
                self.basis,
                &d_tot_list,
                &[],
                true,
                false,
                None,
                self.tight_thresh.min(self.direct_k_thresh),
            );
            for b in 0..b_len {
                for idx in 0..nn {
                    let jv = j_list[b].data[idx];
                    out_a[b].data[idx] += jv;
                    out_b[b].data[idx] += jv;
                }
            }
            if need_exx {
                self.accum_exact_exchange_spin(df, da_list, db_list, &mut out_a, &mut out_b);
            }
        }

        if let Some(ref fxc) = self.fxc {
            let pairs: Vec<(Matrix2D, Matrix2D)> = da_list
                .iter()
                .cloned()
                .zip(db_list.iter().cloned())
                .collect();
            let vxc_list = fxc.contract_batch(&pairs);
            for b in 0..b_len {
                for idx in 0..nn {
                    out_a[b].data[idx] += vxc_list[b].0.data[idx];
                    out_b[b].data[idx] += vxc_list[b].1.data[idx];
                }
            }
        }

        if let Some(lr) = self.lr_kernel {
            let vpcm_list = lr.contract_batch(&d_tot_list);
            for b in 0..b_len {
                for idx in 0..nn {
                    let v = vpcm_list[b].data[idx];
                    out_a[b].data[idx] += v;
                    out_b[b].data[idx] += v;
                }
            }
        }

        (out_a, out_b)
    }

    fn accum_exact_exchange_spin(
        &self,
        df: &DirectFockEngine,
        da_list: &[Matrix2D],
        db_list: &[Matrix2D],
        out_a: &mut [Matrix2D],
        out_b: &mut [Matrix2D],
    ) {
        let b_len = da_list.len();
        let nn = self.basis.n_ao * self.basis.n_ao;
        let mut combined: Vec<Matrix2D> = Vec::with_capacity(2 * b_len);
        combined.extend(da_list.iter().cloned());
        combined.extend(db_list.iter().cloned());
        if self.c_hf.abs() >= 1e-15 {
            let (_, k_std, _) = df.build_tddft_response_batch(
                self.basis,
                &combined,
                &[],
                false,
                true,
                None,
                self.tight_thresh / self.c_hf.abs().max(0.05),
            );
            let s = -self.c_hf;
            for b in 0..b_len {
                for idx in 0..nn {
                    out_a[b].data[idx] += s * k_std[b].data[idx];
                    out_b[b].data[idx] += s * k_std[b_len + b].data[idx];
                }
            }
        }
        if let Some(om) = self.omega {
            if self.lr_beta.abs() >= 1e-15 {
                let (_, k_lr, _) = df.build_tddft_response_batch(
                    self.basis,
                    &combined,
                    &[],
                    false,
                    true,
                    Some(om),
                    self.tight_thresh / self.lr_beta.abs().max(0.05),
                );
                let s = -self.lr_beta;
                for b in 0..b_len {
                    for idx in 0..nn {
                        out_a[b].data[idx] += s * k_lr[b].data[idx];
                        out_b[b].data[idx] += s * k_lr[b_len + b].data[idx];
                    }
                }
            }
        }
    }

    fn non_engine_telemetry(&self) -> (usize, usize) {
        let mut k = 0usize;
        let mut fb = 0usize;
        if let Some(ref df) = self.direct_fock {
            let (dk, dfb) = df.gpu_telemetry();
            k += dk;
            fb += dfb;
        }
        if let Some(ref fxc) = self.fxc {
            k += fxc.gpu_kernel_invocations();
            fb += fxc.gpu_fallback_invocations();
        }
        (k, fb)
    }
}

/// Solves all $3N$ open-shell (UHF/UKS) CPKS linear systems in joint $(\alpha\text{-}ov \oplus \beta\text{-}ov)$ space.
pub(crate) fn solve_unrestricted_cpks(input: UksCpksInput<'_>) -> Result<UksCpksResult, CalcError> {
    let wf = input.wf;
    let mol = input.mol;
    let basis = input.basis;
    let n_atoms = mol.atoms.len();
    let dim = 3 * n_atoms;
    let n_ao = basis.n_ao;
    let n_mo = wf.n_mo();
    let stride = wf.mo_row_stride().ok_or_else(|| {
        CalcError::InvalidMolecule("UHF/UKS wavefunction MO buffer has inconsistent stride".into())
    })?;

    let n_alpha = wf.n_alpha;
    let n_beta = wf.n_beta;
    if n_mo < n_alpha || n_mo < n_beta {
        return Err(CalcError::UnsupportedMethod(
            "Open-shell CPKS requires n_mo >= max(n_alpha, n_beta)".into(),
        ));
    }
    let n_virt_a = n_mo - n_alpha;
    let n_virt_b = n_mo - n_beta;
    if input.ds.len() != dim || input.fa_skel.len() != dim || input.fb_skel.len() != dim {
        return Err(CalcError::InvalidMolecule(format!(
            "UKS CPKS derivative slice mismatch: expected {dim}, got ds={}, fa={}, fb={}",
            input.ds.len(),
            input.fa_skel.len(),
            input.fb_skel.len()
        )));
    }

    let extract_mo = |coeffs: &[f64], n_occ: usize, n_virt: usize| -> (Vec<f64>, Vec<f64>) {
        let mut c_occ = vec![0.0f64; n_ao * n_occ];
        let mut c_virt = vec![0.0f64; n_ao * n_virt];
        for mu in 0..n_ao {
            let src = &coeffs[mu * stride..(mu + 1) * stride];
            if n_occ > 0 {
                c_occ[mu * n_occ..(mu + 1) * n_occ].copy_from_slice(&src[..n_occ]);
            }
            if n_virt > 0 {
                c_virt[mu * n_virt..(mu + 1) * n_virt]
                    .copy_from_slice(&src[n_occ..n_occ + n_virt]);
            }
        }
        (c_occ, c_virt)
    };
    let (c_occ_a, c_virt_a) = extract_mo(&wf.mo_coefficients_alpha, n_alpha, n_virt_a);
    let (c_occ_b, c_virt_b) = extract_mo(&wf.mo_coefficients_beta, n_beta, n_virt_b);
    let eps_occ_a = &wf.mo_energies_alpha[..n_alpha];
    let eps_virt_a = &wf.mo_energies_alpha[n_alpha..n_mo];
    let eps_occ_b = &wf.mo_energies_beta[..n_beta];
    let eps_virt_b = &wf.mo_energies_beta[n_beta..n_mo];

    let p_alpha = Matrix2D {
        rows: n_ao,
        cols: n_ao,
        data: wf.density_alpha.clone(),
    };
    let p_beta = Matrix2D {
        rows: n_ao,
        cols: n_ao,
        data: wf.density_beta.clone(),
    };

    let proj_oo = |mats: &[Matrix2D], c_occ: &[f64], n_occ: usize| -> Vec<Vec<f64>> {
        if n_occ == 0 {
            return vec![Vec::new(); mats.len()];
        }
        mats.par_iter()
            .map(|m| {
                let mc = gemm_nn(n_ao, n_occ, n_ao, &m.data, c_occ);
                gemm_tn(n_ao, n_occ, n_occ, c_occ, &mc)
            })
            .collect()
    };
    let s_oo_a = proj_oo(&input.ds, &c_occ_a, n_alpha);
    let s_oo_b = proj_oo(&input.ds, &c_occ_b, n_beta);
    let f_oo_a = proj_oo(&input.fa_skel, &c_occ_a, n_alpha);
    let f_oo_b = proj_oo(&input.fb_skel, &c_occ_b, n_beta);

    let proj_q = |ds: &[Matrix2D],
                  f_skel: &[Matrix2D],
                  c_occ: &[f64],
                  c_virt: &[f64],
                  eps_occ: &[f64],
                  n_occ: usize,
                  n_virt: usize|
     -> Vec<Vec<f64>> {
        if n_occ == 0 || n_virt == 0 {
            return vec![Vec::new(); dim];
        }
        (0..dim)
            .into_par_iter()
            .map(|x| {
                let s_cv = gemm_nn(n_ao, n_virt, n_ao, &ds[x].data, c_virt);
                let s_ov = gemm_tn(n_ao, n_occ, n_virt, c_occ, &s_cv);
                let f_cv = gemm_nn(n_ao, n_virt, n_ao, &f_skel[x].data, c_virt);
                let mut q = gemm_tn(n_ao, n_occ, n_virt, c_occ, &f_cv);
                for i in 0..n_occ {
                    let ei = eps_occ[i];
                    let off = i * n_virt;
                    for a in 0..n_virt {
                        q[off + a] -= ei * s_ov[off + a];
                    }
                }
                q
            })
            .collect()
    };
    let mut qa_rhs = proj_q(&input.ds, &input.fa_skel, &c_occ_a, &c_virt_a, eps_occ_a, n_alpha, n_virt_a);
    let mut qb_rhs = proj_q(&input.ds, &input.fb_skel, &c_occ_b, &c_virt_b, eps_occ_b, n_beta, n_virt_b);

    drop(input.ds);
    drop(input.fa_skel);
    drop(input.fb_skel);

    let op = UksHessResponseOp::build(
        mol,
        basis,
        &p_alpha,
        &p_beta,
        input.scf_opts,
        input.xc,
        input.grid,
        input.engines,
        input.lr_kernel,
    )?;

    let bytes_per_mat = (2 * n_ao * n_ao * 8).max(8);
    let chunk_size = if n_ao <= 500 {
        (168 * 1024 * 1024 / bytes_per_mat).clamp(2, 56)
    } else {
        (96 * 1024 * 1024 / bytes_per_mat).clamp(2, 24)
    };

    // Evaluate H_sigma[P_ovl,alpha^(x), P_ovl,beta^(x)] where P_ovl,sigma^(x) = -C_{o,sigma} S_{oo,sigma}^(x) C_{o,sigma}^T.
    let mut hp_ovl_oo_a: Vec<Vec<f64>> = vec![vec![0.0f64; n_alpha * n_alpha]; dim];
    let mut hp_ovl_oo_b: Vec<Vec<f64>> = vec![vec![0.0f64; n_beta * n_beta]; dim];
    if (n_alpha > 0 || n_beta > 0) && dim > 0 {
        let make_p_ovl = |c_occ: &[f64], s_oo: &[f64], n_occ: usize| -> Matrix2D {
            if n_occ == 0 {
                return Matrix2D::zeros(n_ao, n_ao);
            }
            let mut tmp = gemm_nn(n_ao, n_occ, n_occ, c_occ, s_oo);
            for v in &mut tmp {
                *v *= -1.0;
            }
            let mut mat = gemm_nt(n_ao, n_occ, n_ao, &tmp, c_occ);
            for r in 0..n_ao {
                for c in (r + 1)..n_ao {
                    let sym = 0.5 * (mat[r * n_ao + c] + mat[c * n_ao + r]);
                    mat[r * n_ao + c] = sym;
                    mat[c * n_ao + r] = sym;
                }
            }
            Matrix2D {
                rows: n_ao,
                cols: n_ao,
                data: mat,
            }
        };
        for start in (0..dim).step_by(chunk_size) {
            let end = (start + chunk_size).min(dim);
            let pa_chunk: Vec<Matrix2D> = (start..end)
                .into_par_iter()
                .map(|x| make_p_ovl(&c_occ_a, &s_oo_a[x], n_alpha))
                .collect();
            let pb_chunk: Vec<Matrix2D> = (start..end)
                .into_par_iter()
                .map(|x| make_p_ovl(&c_occ_b, &s_oo_b[x], n_beta))
                .collect();
            let (ha_chunk, hb_chunk) = op.apply_batch(&pa_chunk, &pb_chunk);

            if n_alpha > 0 {
                let oo_a = proj_oo(&ha_chunk, &c_occ_a, n_alpha);
                for (loc, x) in (start..end).enumerate() {
                    hp_ovl_oo_a[x] = oo_a[loc].clone();
                }
                if n_virt_a > 0 {
                    let ov_a: Vec<Vec<f64>> = ha_chunk
                        .par_iter()
                        .map(|hp| {
                            let hpcv = gemm_nn(n_ao, n_virt_a, n_ao, &hp.data, &c_virt_a);
                            gemm_tn(n_ao, n_alpha, n_virt_a, &c_occ_a, &hpcv)
                        })
                        .collect();
                    for (loc, x) in (start..end).enumerate() {
                        for (dst, &src) in qa_rhs[x].iter_mut().zip(ov_a[loc].iter()) {
                            *dst += src;
                        }
                    }
                }
            }
            if n_beta > 0 {
                let oo_b = proj_oo(&hb_chunk, &c_occ_b, n_beta);
                for (loc, x) in (start..end).enumerate() {
                    hp_ovl_oo_b[x] = oo_b[loc].clone();
                }
                if n_virt_b > 0 {
                    let ov_b: Vec<Vec<f64>> = hb_chunk
                        .par_iter()
                        .map(|hp| {
                            let hpcv = gemm_nn(n_ao, n_virt_b, n_ao, &hp.data, &c_virt_b);
                            gemm_tn(n_ao, n_beta, n_virt_b, &c_occ_b, &hpcv)
                        })
                        .collect();
                    for (loc, x) in (start..end).enumerate() {
                        for (dst, &src) in qb_rhs[x].iter_mut().zip(ov_b[loc].iter()) {
                            *dst += src;
                        }
                    }
                }
            }
        }
    }

    // Overlap-only Hessian block summed over alpha + beta spins.
    let mut hess_cpks_and_overlap = Matrix2D::zeros(dim, dim);
    let spin_ovl_hess = |x: usize,
                         y: usize,
                         s_oo: &[Vec<f64>],
                         f_oo: &[Vec<f64>],
                         hp_oo: &[Vec<f64>],
                         eps_occ: &[f64],
                         n_occ: usize|
     -> f64 {
        if n_occ == 0 {
            return 0.0;
        }
        let tr_sy_fx = dot_slice(&s_oo[y], &f_oo[x]);
        let tr_sx_fy = dot_slice(&s_oo[x], &f_oo[y]);
        let tr_sx_hpovly = dot_slice(&s_oo[x], &hp_oo[y]);
        let tr_sy_hpovlx = dot_slice(&s_oo[y], &hp_oo[x]);
        let mut eps_sum = 0.0f64;
        for i in 0..n_occ {
            let ei = eps_occ[i];
            let off = i * n_occ;
            for j in 0..n_occ {
                eps_sum += (ei + eps_occ[j]) * s_oo[x][off + j] * s_oo[y][off + j];
            }
        }
        -tr_sy_fx - tr_sx_fy - 0.5 * (tr_sx_hpovly + tr_sy_hpovlx) + eps_sum
    };
    for x in 0..dim {
        for y in x..dim {
            let val = spin_ovl_hess(x, y, &s_oo_a, &f_oo_a, &hp_ovl_oo_a, eps_occ_a, n_alpha)
                + spin_ovl_hess(x, y, &s_oo_b, &f_oo_b, &hp_ovl_oo_b, eps_occ_b, n_beta);
            hess_cpks_and_overlap.set(x, y, val);
            hess_cpks_and_overlap.set(y, x, val);
        }
    }
    drop(f_oo_a);
    drop(f_oo_b);
    drop(hp_ovl_oo_a);
    drop(hp_ovl_oo_b);

    let n_ov_a = n_alpha * n_virt_a;
    let n_ov_b = n_beta * n_virt_b;
    let n_tot = n_ov_a + n_ov_b;

    let mut q_joint: Vec<Vec<f64>> = vec![vec![0.0f64; n_tot]; dim];
    for x in 0..dim {
        if n_ov_a > 0 {
            q_joint[x][..n_ov_a].copy_from_slice(&qa_rhs[x]);
        }
        if n_ov_b > 0 {
            q_joint[x][n_ov_a..n_tot].copy_from_slice(&qb_rhs[x]);
        }
    }
    let mut u_vecs: Vec<Vec<f64>> = vec![vec![0.0f64; n_tot]; dim];
    let mut iters_used = 0usize;
    let mut final_max_r_inf = 0.0f64;

    if n_tot > 0 && dim > 0 {
        let mut delta_eps = vec![0.0f64; n_tot];
        let mut inv_diag = vec![0.0f64; n_tot];
        for i in 0..n_alpha {
            let ei = eps_occ_a[i];
            let off = i * n_virt_a;
            for a in 0..n_virt_a {
                let de = eps_virt_a[a] - ei;
                delta_eps[off + a] = de;
                inv_diag[off + a] = if de.abs() < 1e-8 { 0.0 } else { 1.0 / de };
            }
        }
        for i in 0..n_beta {
            let ei = eps_occ_b[i];
            let off = n_ov_a + i * n_virt_b;
            for a in 0..n_virt_b {
                let de = eps_virt_b[a] - ei;
                delta_eps[off + a] = de;
                inv_diag[off + a] = if de.abs() < 1e-8 { 0.0 } else { 1.0 / de };
            }
        }

        let inf_norm = |v: &[f64]| -> f64 { v.iter().fold(0.0f64, |m, &x| m.max(x.abs())) };
        let build_d_sym = |u_slice: &[f64], c_occ: &[f64], c_virt: &[f64], n_occ: usize, n_virt: usize| -> Matrix2D {
            if n_occ == 0 || n_virt == 0 {
                return Matrix2D::zeros(n_ao, n_ao);
            }
            let co_u = gemm_nn(n_ao, n_virt, n_occ, c_occ, u_slice);
            let mut asym = gemm_nt(n_ao, n_virt, n_ao, &co_u, c_virt);
            for mu in 0..n_ao {
                for nu in (mu + 1)..n_ao {
                    let s = 0.5 * (asym[mu * n_ao + nu] + asym[nu * n_ao + mu]);
                    asym[mu * n_ao + nu] = s;
                    asym[nu * n_ao + mu] = s;
                }
            }
            Matrix2D {
                rows: n_ao,
                cols: n_ao,
                data: asym,
            }
        };

        let apply_ov = |resp_op: &UksHessResponseOp<'_>, cols: &[usize], vecs: &[Vec<f64>]| -> Vec<Vec<f64>> {
            let mut out = Vec::with_capacity(cols.len());
            for act_chunk in cols.chunks(chunk_size) {
                let da_chunk: Vec<Matrix2D> = act_chunk
                    .par_iter()
                    .map(|&col| build_d_sym(&vecs[col][..n_ov_a], &c_occ_a, &c_virt_a, n_alpha, n_virt_a))
                    .collect();
                let db_chunk: Vec<Matrix2D> = act_chunk
                    .par_iter()
                    .map(|&col| build_d_sym(&vecs[col][n_ov_a..n_tot], &c_occ_b, &c_virt_b, n_beta, n_virt_b))
                    .collect();
                let (ha_chunk, hb_chunk) = resp_op.apply_batch(&da_chunk, &db_chunk);
                let mut ap_chunk: Vec<Vec<f64>> = act_chunk
                    .par_iter()
                    .zip(ha_chunk.par_iter().zip(hb_chunk.par_iter()))
                    .map(|(&col, (ha, hb))| {
                        let v = &vecs[col];
                        let mut ap = vec![0.0f64; n_tot];
                        if n_ov_a > 0 {
                            let hcv = gemm_nn(n_ao, n_virt_a, n_ao, &ha.data, &c_virt_a);
                            let ov = gemm_tn(n_ao, n_alpha, n_virt_a, &c_occ_a, &hcv);
                            for idx in 0..n_ov_a {
                                ap[idx] = delta_eps[idx] * v[idx] + 2.0 * ov[idx];
                            }
                        }
                        if n_ov_b > 0 {
                            let hcv = gemm_nn(n_ao, n_virt_b, n_ao, &hb.data, &c_virt_b);
                            let ov = gemm_tn(n_ao, n_beta, n_virt_b, &c_occ_b, &hcv);
                            for idx in 0..n_ov_b {
                                let g = n_ov_a + idx;
                                ap[g] = delta_eps[g] * v[g] + 2.0 * ov[idx];
                            }
                        }
                        ap
                    })
                    .collect();
                out.append(&mut ap_chunk);
            }
            out
        };

        let mut r_vecs: Vec<Vec<f64>> = q_joint
            .iter()
            .map(|q| q.iter().map(|&v| -v).collect())
            .collect();
        let mut z_vecs: Vec<Vec<f64>> = r_vecs
            .par_iter()
            .map(|r| r.iter().zip(&inv_diag).map(|(&rv, &id)| rv * id).collect())
            .collect();
        let mut p_vecs = z_vecs.clone();
        let mut rz_old: Vec<f64> = r_vecs
            .par_iter()
            .zip(&z_vecs)
            .map(|(r, z)| dot_slice(r, z))
            .collect();
        let mut r_inf: Vec<f64> = r_vecs.par_iter().map(|r| inf_norm(r)).collect();
        let mut best_r_inf = r_inf.clone();
        let mut best_u = u_vecs.clone();
        let mut plateau = vec![0usize; dim];
        let mut active: Vec<usize> = (0..dim).filter(|&x| r_inf[x] > input.tol).collect();
        let plateau_tol = input.tol.max(if input.scf_opts.use_gpu { 1e-7 } else { 1e-8 });

        for iter in 1..=input.max_iter {
            if active.is_empty() {
                break;
            }
            iters_used = iter;
            let ap_all = apply_ov(&op, &active, &p_vecs);
            for (&col, ap) in active.iter().zip(&ap_all) {
                let p_ap = dot_slice(&p_vecs[col], ap);
                if !p_ap.is_finite() || p_ap.abs() < 1e-30 {
                    plateau[col] = 999;
                    continue;
                }
                let alpha = rz_old[col] / p_ap;
                if !alpha.is_finite() {
                    plateau[col] = 999;
                    continue;
                }
                for idx in 0..n_tot {
                    u_vecs[col][idx] += alpha * p_vecs[col][idx];
                    r_vecs[col][idx] -= alpha * ap[idx];
                    z_vecs[col][idx] = inv_diag[idx] * r_vecs[col][idx];
                }
                let cur_inf = inf_norm(&r_vecs[col]);
                r_inf[col] = cur_inf;
                if cur_inf < best_r_inf[col] * (1.0 - 1e-4) {
                    best_r_inf[col] = cur_inf;
                    best_u[col].copy_from_slice(&u_vecs[col]);
                    plateau[col] = 0;
                } else if cur_inf < best_r_inf[col] {
                    best_r_inf[col] = cur_inf;
                    best_u[col].copy_from_slice(&u_vecs[col]);
                    plateau[col] += 1;
                } else {
                    plateau[col] += 1;
                }
                let rz_new = dot_slice(&r_vecs[col], &z_vecs[col]);
                let beta = if rz_old[col].abs() > 1e-30 {
                    rz_new / rz_old[col]
                } else {
                    0.0
                };
                rz_old[col] = rz_new;
                for idx in 0..n_tot {
                    p_vecs[col][idx] = z_vecs[col][idx] + beta * p_vecs[col][idx];
                }
            }
            let mut next_active = Vec::with_capacity(active.len());
            for &col in &active {
                if r_inf[col] <= input.tol {
                    continue;
                }
                if input.scf_opts.use_gpu
                    && ((best_r_inf[col] <= 1e-8 && plateau[col] >= 2)
                        || (best_r_inf[col] <= plateau_tol && plateau[col] >= 4))
                {
                    u_vecs[col].copy_from_slice(&best_u[col]);
                    r_inf[col] = best_r_inf[col];
                    continue;
                }
                if plateau[col] >= 999 && best_r_inf[col] <= 1e-7 {
                    u_vecs[col].copy_from_slice(&best_u[col]);
                    r_inf[col] = best_r_inf[col];
                    continue;
                }
                next_active.push(col);
            }
            active = next_active;
        }

        final_max_r_inf = r_inf.iter().copied().fold(0.0f64, f64::max);
        let hard_fail_tol = input.tol.max(1e-6);
        if !final_max_r_inf.is_finite() || final_max_r_inf > hard_fail_tol {
            return Err(CalcError::NotConverged {
                iterations: iters_used,
                delta_e: final_max_r_inf,
                rms_d: final_max_r_inf,
            });
        }

        // Accumulate +2 * sum_sigma dot(Q_sigma^{(x)}, U_sigma^{(y)}) and symmetrize.
        for x in 0..dim {
            for y in x..dim {
                let c_xy = 2.0 * dot_slice(&q_joint[x], &u_vecs[y]);
                let c_yx = 2.0 * dot_slice(&q_joint[y], &u_vecs[x]);
                let avg = 0.5 * (c_xy + c_yx);
                let prev = hess_cpks_and_overlap.get(x, y);
                hess_cpks_and_overlap.set(x, y, prev + avg);
                hess_cpks_and_overlap.set(y, x, prev + avg);
            }
        }
    }

    let ua_vecs: Vec<Vec<f64>> = u_vecs.iter().map(|u| u[..n_ov_a].to_vec()).collect();
    let ub_vecs: Vec<Vec<f64>> = u_vecs.iter().map(|u| u[n_ov_a..n_tot].to_vec()).collect();
    let (gpu_kernel_invocations, gpu_fallback_invocations) = op.non_engine_telemetry();

    Ok(UksCpksResult {
        n_alpha,
        n_beta,
        n_virt_alpha: n_virt_a,
        n_virt_beta: n_virt_b,
        c_occ_a,
        c_virt_a,
        c_occ_b,
        c_virt_b,
        ua_vecs,
        ub_vecs,
        s_oo_a,
        s_oo_b,
        hess_cpks_and_overlap,
        iterations: iters_used,
        max_residual_inf: final_max_r_inf,
        gpu_kernel_invocations,
        gpu_fallback_invocations,
    })
}

/// Output of solving a general closed-shell CPKS linear system with zero overlap derivative ($S^{(p)} = 0$),
/// such as static electric dipole polarizability ($p \in \{E_x, E_y, E_z\}$).
pub(crate) struct CpksNoOverlapResult {
    /// Converged response vectors $U^{(p)}_{ia}$ (row-major `n_occ x n_virt`).
    pub u_vecs: Vec<Vec<f64>>,
    /// Projected skeleton RHS vectors $Q^{(p)}_{ia} = (C_o^T F^{[p]} C_v)_{ia}$.
    pub q_rhs: Vec<Vec<f64>>,
    /// Symmetric response matrix $\chi_{pq} = -4 \sum_{ia} Q^{(p)}_{ia} U^{(q)}_{ia}$ (positive on diagonal for $F^{[p]} = r_p$).
    pub response_tensor: Vec<Vec<f64>>,
    pub iterations: usize,
    pub max_residual_inf: f64,
    pub gpu_kernel_invocations: usize,
    pub gpu_fallback_invocations: usize,
}

/// Solves $A U^{(p)} = -Q^{(p)}$ for an arbitrary small batch of symmetric real AO perturbations
/// $F^{[p]}$ with $S^{(p)} = 0$ (reusing the SCF 2e/XC/PCM `HessResponseOp` and GPU fast paths).
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_closed_shell_cpks_no_overlap(
    mol: &Molecule,
    basis: &BasisSet,
    wf: &ScfWavefunction,
    scf_opts: &ScfOptions,
    xc: Option<XcFunctional>,
    grid: Option<&MolecularGrid>,
    engines: &ScfReusableEngines,
    lr_kernel: Option<&LrPcmKernel>,
    f_skel: &[Matrix2D],
    tol: f64,
    max_iter: usize,
) -> Result<CpksNoOverlapResult, CalcError> {
    solve_closed_shell_cpks_no_overlap_with_seed(
        mol, basis, wf, scf_opts, xc, grid, engines, lr_kernel, f_skel, tol, max_iter, None, None,
    )
}

/// Variant of `solve_closed_shell_cpks_no_overlap` supporting warm-start `seed_u` and
/// optional periodic checkpoint callback `on_iter(iter, max_residual_inf, u_vecs)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_closed_shell_cpks_no_overlap_with_seed(
    mol: &Molecule,
    basis: &BasisSet,
    wf: &ScfWavefunction,
    scf_opts: &ScfOptions,
    xc: Option<XcFunctional>,
    grid: Option<&MolecularGrid>,
    engines: &ScfReusableEngines,
    lr_kernel: Option<&LrPcmKernel>,
    f_skel: &[Matrix2D],
    tol: f64,
    max_iter: usize,
    seed_u: Option<&[Vec<f64>]>,
    mut on_iter: Option<&mut dyn FnMut(usize, f64, &[Vec<f64>])>,
) -> Result<CpksNoOverlapResult, CalcError> {
    let dim = f_skel.len();
    let n_ao = basis.n_ao;
    let n_mo = wf.n_mo;
    let stride = wf.mo_row_stride().ok_or_else(|| {
        CalcError::InvalidMolecule("Wavefunction MO coefficient buffer has inconsistent stride".into())
    })?;
    let (n_occ, n_beta) = basis.validate_rhf_valence(mol)?;
    if n_occ != n_beta || n_mo < n_occ {
        return Err(CalcError::UnsupportedMethod(
            "Closed-shell CPKS requires balanced valence orbitals and n_mo >= n_occ".into(),
        ));
    }
    let n_virt = n_mo - n_occ;
    let n_ov = n_occ * n_virt;

    let mut c_occ = vec![0.0f64; n_ao * n_occ];
    let mut c_virt = vec![0.0f64; n_ao * n_virt];
    for mu in 0..n_ao {
        let src_row = &wf.mo_coefficients[mu * stride..(mu + 1) * stride];
        c_occ[mu * n_occ..(mu + 1) * n_occ].copy_from_slice(&src_row[..n_occ]);
        if n_virt > 0 {
            c_virt[mu * n_virt..(mu + 1) * n_virt].copy_from_slice(&src_row[n_occ..n_occ + n_virt]);
        }
    }
    let eps_occ = &wf.mo_energies[..n_occ];
    let eps_virt = &wf.mo_energies[n_occ..n_mo];

    let q_rhs: Vec<Vec<f64>> = if n_ov > 0 {
        f_skel
            .par_iter()
            .map(|f| {
                let f_cv = gemm_nn(n_ao, n_virt, n_ao, &f.data, &c_virt);
                gemm_tn(n_ao, n_occ, n_virt, &c_occ, &f_cv)
            })
            .collect()
    } else {
        vec![Vec::new(); dim]
    };

    let p_tot = Matrix2D {
        rows: n_ao,
        cols: n_ao,
        data: wf.density_alpha.clone(),
    };

    let op = HessResponseOp::build(
        mol, basis, &p_tot, scf_opts, xc, grid, engines, lr_kernel,
    )?;

    let mut u_vecs: Vec<Vec<f64>> = if let Some(seed) = seed_u {
        if seed.len() == dim && seed.iter().all(|v| v.len() == n_ov) {
            seed.to_vec()
        } else {
            vec![vec![0.0f64; n_ov]; dim]
        }
    } else {
        vec![vec![0.0f64; n_ov]; dim]
    };
    let has_nonzero_seed = seed_u
        .is_some_and(|s| s.len() == dim && s.iter().all(|v| v.len() == n_ov))
        && u_vecs.iter().any(|v| v.iter().any(|&x| x != 0.0));
    let mut iters_used = 0usize;
    let mut final_max_r_inf = 0.0f64;

    if n_ov > 0 && dim > 0 {
        let mut delta_eps = vec![0.0f64; n_ov];
        let mut inv_diag = vec![0.0f64; n_ov];
        for i in 0..n_occ {
            let ei = eps_occ[i];
            let off = i * n_virt;
            for a in 0..n_virt {
                let de = eps_virt[a] - ei;
                delta_eps[off + a] = de;
                inv_diag[off + a] = if de.abs() < 1e-8 { 0.0 } else { 1.0 / de };
            }
        }
        let inf_norm = |v: &[f64]| -> f64 { v.iter().fold(0.0f64, |m, &x| m.max(x.abs())) };

        let mut r_vecs: Vec<Vec<f64>> = if has_nonzero_seed {
            let d_sym_seed: Vec<Matrix2D> = u_vecs
                .par_iter()
                .map(|u| {
                    let co_u = gemm_nn(n_ao, n_virt, n_occ, &c_occ, u);
                    let mut asym = gemm_nt(n_ao, n_virt, n_ao, &co_u, &c_virt);
                    for mu in 0..n_ao {
                        for nu in (mu + 1)..n_ao {
                            let s = 0.5 * (asym[mu * n_ao + nu] + asym[nu * n_ao + mu]);
                            asym[mu * n_ao + nu] = s;
                            asym[nu * n_ao + mu] = s;
                        }
                    }
                    Matrix2D { rows: n_ao, cols: n_ao, data: asym }
                })
                .collect();
            let hp_seed = op.apply_batch(&d_sym_seed);
            (0..dim)
                .into_par_iter()
                .map(|col| {
                    let hp_cv = gemm_nn(n_ao, n_virt, n_ao, &hp_seed[col].data, &c_virt);
                    let ov = gemm_tn(n_ao, n_occ, n_virt, &c_occ, &hp_cv);
                    (0..n_ov)
                        .map(|idx| -q_rhs[col][idx] - (delta_eps[idx] * u_vecs[col][idx] + 4.0 * ov[idx]))
                        .collect()
                })
                .collect()
        } else {
            q_rhs
                .iter()
                .map(|q| q.iter().map(|&v| -v).collect())
                .collect()
        };
        let mut z_vecs: Vec<Vec<f64>> = r_vecs
            .par_iter()
            .map(|r| r.iter().zip(&inv_diag).map(|(&rv, &id)| rv * id).collect())
            .collect();
        let mut p_vecs = z_vecs.clone();
        let mut rz_old: Vec<f64> = r_vecs
            .par_iter()
            .zip(&z_vecs)
            .map(|(r, z)| dot_slice(r, z))
            .collect();
        let mut r_inf: Vec<f64> = r_vecs.par_iter().map(|r| inf_norm(r)).collect();
        let mut active: Vec<usize> = (0..dim).filter(|&x| r_inf[x] > tol).collect();

        for iter in 1..=max_iter {
            if active.is_empty() {
                break;
            }
            iters_used = iter;
            let d_sym_chunk: Vec<Matrix2D> = active
                .par_iter()
                .map(|&col| {
                    let co_u = gemm_nn(n_ao, n_virt, n_occ, &c_occ, &p_vecs[col]);
                    let mut asym = gemm_nt(n_ao, n_virt, n_ao, &co_u, &c_virt);
                    for mu in 0..n_ao {
                        for nu in (mu + 1)..n_ao {
                            let s = 0.5 * (asym[mu * n_ao + nu] + asym[nu * n_ao + mu]);
                            asym[mu * n_ao + nu] = s;
                            asym[nu * n_ao + mu] = s;
                        }
                    }
                    Matrix2D {
                        rows: n_ao,
                        cols: n_ao,
                        data: asym,
                    }
                })
                .collect();

            let hp_chunk = op.apply_batch(&d_sym_chunk);
            let ap_all: Vec<Vec<f64>> = active
                .par_iter()
                .zip(&hp_chunk)
                .map(|(&col, hp)| {
                    let hp_cv = gemm_nn(n_ao, n_virt, n_ao, &hp.data, &c_virt);
                    let ov = gemm_tn(n_ao, n_occ, n_virt, &c_occ, &hp_cv);
                    let v = &p_vecs[col];
                    (0..n_ov)
                        .map(|idx| delta_eps[idx] * v[idx] + 4.0 * ov[idx])
                        .collect()
                })
                .collect();

            let mut next_active = Vec::with_capacity(active.len());
            for (&col, ap) in active.iter().zip(&ap_all) {
                let p_ap = dot_slice(&p_vecs[col], ap);
                if !p_ap.is_finite() || p_ap.abs() < 1e-30 {
                    continue;
                }
                let alpha = rz_old[col] / p_ap;
                if !alpha.is_finite() {
                    continue;
                }
                for idx in 0..n_ov {
                    u_vecs[col][idx] += alpha * p_vecs[col][idx];
                    r_vecs[col][idx] -= alpha * ap[idx];
                    z_vecs[col][idx] = inv_diag[idx] * r_vecs[col][idx];
                }
                let cur_inf = inf_norm(&r_vecs[col]);
                r_inf[col] = cur_inf;
                let rz_new = dot_slice(&r_vecs[col], &z_vecs[col]);
                let beta = if rz_old[col].abs() > 1e-30 {
                    rz_new / rz_old[col]
                } else {
                    0.0
                };
                rz_old[col] = rz_new;
                for idx in 0..n_ov {
                    p_vecs[col][idx] = z_vecs[col][idx] + beta * p_vecs[col][idx];
                }
                if cur_inf > tol {
                    next_active.push(col);
                }
            }
            active = next_active;
            if let Some(ref mut cb) = on_iter {
                if iter % 5 == 0 || active.is_empty() {
                    let cur_max = r_inf.iter().copied().fold(0.0f64, f64::max);
                    cb(iter, cur_max, &u_vecs);
                }
            }
        }
        final_max_r_inf = r_inf.iter().copied().fold(0.0f64, f64::max);
        if iters_used == 0 {
            if let Some(ref mut cb) = on_iter {
                cb(0, final_max_r_inf, &u_vecs);
            }
        }
        let hard_fail_tol = tol.max(1e-6);
        if !final_max_r_inf.is_finite() || final_max_r_inf > hard_fail_tol {
            return Err(CalcError::NotConverged {
                iterations: iters_used,
                delta_e: final_max_r_inf,
                rms_d: final_max_r_inf,
            });
        }
    }

    let mut response_tensor = vec![vec![0.0f64; dim]; dim];
    for p in 0..dim {
        for q in p..dim {
            let val_pq = -4.0 * dot_slice(&q_rhs[p], &u_vecs[q]);
            let val_qp = -4.0 * dot_slice(&q_rhs[q], &u_vecs[p]);
            let avg = 0.5 * (val_pq + val_qp);
            response_tensor[p][q] = avg;
            response_tensor[q][p] = avg;
        }
    }

    let (gpu_kernel_invocations, gpu_fallback_invocations) = op.non_engine_telemetry();
    Ok(CpksNoOverlapResult {
        u_vecs,
        q_rhs,
        response_tensor,
        iterations: iters_used,
        max_residual_inf: final_max_r_inf,
        gpu_kernel_invocations,
        gpu_fallback_invocations,
    })
}

