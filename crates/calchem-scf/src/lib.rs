pub mod casscf;
pub mod ccsd;
pub mod ccsd_t;
pub mod diis;
pub mod dlpno;
pub mod fci;
pub mod fock_builder;
pub mod ghf_x2c;
pub mod guess;
pub mod localize;
pub mod mp2;
pub mod nevpt2;
pub mod pbc;
pub mod rhf;
pub mod rks;
pub mod stability;
pub mod uhf;
pub mod uks;

pub use casscf::{
    build_rot_pairs, run_casscf, run_casscf_with_options, run_casscf_with_relativistic,
    CasscfOptions, CasscfResult, CasscfStateSummary, MacroIntegrals, MoIntEngine,
};
pub use ccsd::{
    ri_rccsd_t, ri_uccsd_t, CcsdCheckpointData, DominantT1, DominantT2, RiCcsdOptions, RiCcsdResult,
};
pub use diis::DiisState;
pub use dlpno::{
    current_peak_ram_mib, run_dlpno, DlpnoLevel, DlpnoOptions, DlpnoResult, DlpnoThresholds,
    PnoTier,
};
pub use fci::{compute_rdm1, compute_rdm12, compute_rdm3, natural_orbitals, validate_cas_spin, FciRoot, FciSolver, FciSpace};
pub use fock_builder::{
    CosxStageEngines, RksFockAccumulator, RksFockBuilder, UksFockAccumulator, UksFockBuilder,
};
pub use ghf_x2c::{default_speed_of_light_au, run_ghf_x2c, GhfX2cResult};
pub use guess::{sad_atomic_density_blocks, sad_guess, sad_guess_uhf, InitialGuess};
pub use localize::{
    compute_overlap_sqrt, localize_occupied_orbitals, LocalizationMethod, LocalizationResult,
};
pub use mp2::{
    default_frozen_core_orbitals, ri_rmp2, ri_rmp2_with_df_jk, ri_ump2, ri_ump2_with_df_jk,
    RiMp2Result,
};
pub use nevpt2::{run_sc_nevpt2, Nevpt2Result, Nevpt2StateResult, Nevpt2Subspaces};
pub use pbc::{
    compute_band_structure, compute_dos, eval_pbc_vxc_rks, pbc_gpu_cmatmul, run_pbc_scf,
    BandLabelOut, BandStructureResult, DosResult, PbcKpointData, PbcOptions, PbcResult,
    SmearingMode,
};
pub use rhf::{rhf, rhf_with_guess, rhf_with_guess_and_charges_with_engines, rhf_with_guess_with_engines};
pub use rks::{
    rks, rks_with_grid, rks_with_grid_and_guess, rks_with_grid_and_guess_and_charges_with_engines,
    rks_with_grid_and_guess_with_engines,
};
pub use stability::{check_uhf_internal_stability, check_uks_internal_stability, StabilityResult};
pub use uhf::{uhf, uhf_s_squared, uhf_with_guess, uhf_with_guess_and_charges_with_engines, uhf_with_guess_with_engines};
pub use uks::{
    uks, uks_with_grid, uks_with_grid_and_guess, uks_with_grid_and_guess_and_charges_with_engines,
    uks_with_grid_and_guess_with_engines,
};

/// Builds the contracted Cartesian one-electron core Hamiltonian `h_core` (`n_ao x n_ao`),
/// transparently handling non-relativistic `T + V + V_ECP (+ V_MM)` and exact all-electron
/// scalar relativistic `SFX2C-1e` (`opts.relativistic == RelativisticMode::Sfx2c1e`), validating
/// ECP incompatibility before SCF.
pub fn build_hcore(
    mol: &calchem_model::Molecule,
    basis: &calchem_basis::BasisSet,
    opts: &calchem_model::ScfOptions,
    point_charges: &[calchem_model::PointCharge],
) -> Result<calchem_tensor::Matrix2D, calchem_model::CalcError> {
    let n = basis.n_ao;
    let mut h_core = match opts.relativistic {
        calchem_model::RelativisticMode::None => {
            let t = calchem_int::compute_kinetic(basis);
            let v = calchem_int::compute_nuclear(basis, mol);
            let v_ecp = calchem_int::compute_ecp(basis);
            let mut h = calchem_tensor::Matrix2D::zeros(n, n);
            for i in 0..n * n {
                h.data[i] = t.data[i] + v.data[i] + v_ecp.data[i];
            }
            h
        }
        calchem_model::RelativisticMode::Sfx2c1e => {
            calchem_int::compute_sfx2c1e_hcore_full(
                basis,
                mol,
                calchem_int::SPEED_OF_LIGHT_AU,
                opts.spherical,
            )?
        }
        calchem_model::RelativisticMode::X2c2c | calchem_model::RelativisticMode::X2c2c1e => {
            return Err(calchem_model::CalcError::UnsupportedMethod(
                "Two-component spin-orbit X2C (x2c-2c / x2c-2c-1e) requires the complex GHF/GKS solver".into(),
            ));
        }
    };
    if !point_charges.is_empty() {
        let v_mm = calchem_int::compute_point_charge_potential(basis, point_charges);
        for i in 0..n * n {
            h_core.data[i] += v_mm.data[i];
        }
    }
    Ok(h_core)
}

/// Determines whether Direct SCF (on-the-fly contraction) should be used.
pub fn should_use_direct(
    basis: &calchem_basis::BasisSet,
    opts: &calchem_model::ScfOptions,
) -> bool {
    match opts.direct {
        Some(d) => d,
        None => {
            let budget = std::env::var("CALCHEM_MAX_ERI_BYTES").ok()
                .and_then(|v| v.parse::<u128>().ok()).unwrap_or(4 << 30);
            opts.density_fitting
                || opts.use_cosx
                || opts.use_df_jk
                || (opts.use_gpu && calchem_int::is_cuda_available())
                || stored_eri_estimate(basis).max((basis.n_ao as u128).pow(4) * 8) > budget
        }
    }
}

/// Conservative admission bound for Direct SCF (O(N_AO^2) working memory).
pub fn validate_direct_resources_and_options(
    basis: &calchem_basis::BasisSet,
    opts: &calchem_model::ScfOptions,
) -> Result<(), calchem_model::CalcError> {
    validate_direct_resources_for_method(basis, opts, false)
}

/// Detailed admission bound for Direct SCF taking method type (open-shell vs closed-shell),
/// state matrices, DIIS history vectors, and parallel accumulator scratch into account.
pub fn validate_direct_resources_for_method(
    basis: &calchem_basis::BasisSet,
    opts: &calchem_model::ScfOptions,
    is_open_shell: bool,
) -> Result<(), calchem_model::CalcError> {
    use calchem_model::CalcError;
    if opts.max_iter == 0
        || !opts.conv_energy.is_finite()
        || opts.conv_energy <= 0.0
        || !opts.conv_density.is_finite()
        || opts.conv_density <= 0.0
        || !opts.damping.is_finite()
        || !(0.0..1.0).contains(&opts.damping)
        || opts.diis_max_vecs > 64
    {
        return Err(CalcError::InvalidMolecule(
            "Invalid SCF iteration/tolerance/damping/DIIS options".into(),
        ));
    }
    let n = basis.n_ao as u128;
    if n > 65535 {
        return Err(CalcError::UnsupportedBasis(
            "AO count exceeds supported limit (65535)".into(),
        ));
    }

    // Includes orthogonalization/eigensolver copies, commutators, final polishing
    // and incremental-build state. This is an admission estimate, not an allocator quota.
    let state_matrices = if is_open_shell { 56u128 } else { 36u128 };
    let diis_max_vecs = opts.diis_max_vecs.max(6) as u128;
    let diis_ram_bytes = 2u128 * diis_max_vecs * n * n * 8 * (if is_open_shell { 2 } else { 1 });
    let max_diis_ram: u128 = std::env::var("CALCHEM_MAX_DIIS_RAM_BYTES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(64 * 1024 * 1024);
    let diis_disk_spilled = opts.diis_disk || diis_ram_bytes > max_diis_ram;
    let diis_matrices = if diis_disk_spilled {
        // DiskDiisStore keeps only current push/extrapolate scratch matrices in RAM
        if is_open_shell { 8u128 } else { 4u128 }
    } else {
        diis_max_vecs * (if is_open_shell { 8 } else { 4 })
    };
    let threads = rayon::current_num_threads().max(1) as u128;
    let worker_channels = if is_open_shell { 2u128 } else { 1u128 };
    let accumulator_matrices = threads * worker_channels;

    let total_matrices = state_matrices + diis_matrices + accumulator_matrices;
    let shells = basis.shells.len() as u128;
    let estimated_bytes = total_matrices * n * n * 8 + shells * shells * 128;

    let budget_bytes: u128 = match std::env::var("CALCHEM_MAX_MEMORY_BYTES") {
        Ok(v) => v.parse::<u128>().ok().filter(|v| *v > 0).ok_or_else(|| {
            CalcError::InvalidMolecule("CALCHEM_MAX_MEMORY_BYTES must be a positive integer".into())
        })?,
        Err(_) => 8 * 1024 * 1024 * 1024, // 8 GiB safe default for single-node workstation
    };

    if estimated_bytes > budget_bytes {
        return Err(CalcError::ResourceLimit(format!(
                "Direct-SCF estimated memory requirement ({:.2} MB) exceeds budget ({:.2} MB). \
                 Reduce RAYON_NUM_THREADS / DIIS or system size; no total-process memory lock is implemented for N_AO={n}.",
                estimated_bytes as f64 / (1024.0 * 1024.0),
                budget_bytes as f64 / (1024.0 * 1024.0),
        )));
    }
    Ok(())
}

fn stored_eri_estimate(basis: &calchem_basis::BasisSet) -> u128 {
    let n = basis.n_ao as u128;
    let pair = n * (n + 1) / 2;
    let shells = basis.shells.len() as u128;
    let sp = shells * (shells + 1) / 2;
    if n <= 64 {
        n.pow(4) * 16
    } else {
        pair * (pair + 1) / 2 * 16 + sp * (sp + 1) / 2 * 32
    }
}

/// Conservative admission bound before stored ERIs are allocated. This is not a
/// runtime allocator quota; callers may choose a larger explicit E/D-host budget.
pub fn validate_resources_and_options(
    basis: &calchem_basis::BasisSet,
    opts: &calchem_model::ScfOptions,
) -> Result<(), calchem_model::CalcError> {
    use calchem_model::CalcError;
    if should_use_direct(basis, opts) {
        return validate_direct_resources_and_options(basis, opts);
    }
    if opts.max_iter == 0
        || !opts.conv_energy.is_finite()
        || opts.conv_energy <= 0.0
        || !opts.conv_density.is_finite()
        || opts.conv_density <= 0.0
        || !opts.damping.is_finite()
        || !(0.0..1.0).contains(&opts.damping)
        || opts.diis_max_vecs > 64
    {
        return Err(CalcError::InvalidMolecule(
            "Invalid SCF iteration/tolerance/damping/DIIS options".into(),
        ));
    }
    let n = basis.n_ao as u128;
    if n > 65535 {
        return Err(CalcError::UnsupportedBasis(
            "AO indices exceed the stored ERI index range".into(),
        ));
    }
    let estimated = stored_eri_estimate(basis);
    let budget = match std::env::var("CALCHEM_MAX_ERI_BYTES") {
        Ok(v) => v.parse::<u128>().ok().filter(|v| *v > 0).ok_or_else(|| {
            CalcError::InvalidMolecule("CALCHEM_MAX_ERI_BYTES must be a positive integer".into())
        })?,
        Err(_) => 4 * 1024 * 1024 * 1024,
    };
    if estimated > budget {
        return Err(CalcError::ResourceLimit(format!(
            "Stored-ERI conservative memory estimate {estimated} bytes exceeds budget {budget}; reduce basis/system or request Direct SCF explicitly."
        )));
    }
    Ok(())
}

/// UHF/UKS stored builders retain a full Tensor4D, unlike the sparse RKS builder.
/// Never admit that path using the smaller symmetry-packed memory estimate alone.
pub fn validate_open_shell_stored_resources(
    basis: &calchem_basis::BasisSet,
    opts: &calchem_model::ScfOptions,
) -> Result<(), calchem_model::CalcError> {
    validate_resources_and_options(basis, opts)?;
    if opts.density_fitting { return Ok(()); }
    let estimated = (basis.n_ao as u128).pow(4) * 8;
    let budget = std::env::var("CALCHEM_MAX_ERI_BYTES").ok()
        .and_then(|v| v.parse::<u128>().ok()).unwrap_or(4 * 1024 * 1024 * 1024);
    if estimated > budget {
        return Err(calchem_model::CalcError::ResourceLimit(format!(
            "Open-shell dense stored-ERI memory estimate {estimated} bytes exceeds budget {budget}; request Direct SCF"
        )));
    }
    Ok(())
}

/// Builds the AO orthogonalizer `(X, X^T, dropped_modes)` where `X` has shape `(n_cart, n_mo)`:
/// - Cartesian (`spherical == false` or no D/F shells): symmetric `X = S^{-1/2}` (`n_cart x n_cart`)
///   when full-rank, or canonical `X = U_keep * Lambda_keep^{-1/2}` (`n_cart x n_mo`) when overlap
///   eigenvalues fall in `(1e-12, lindep_thresh)`.
/// - Spherical (`spherical == true` with D/F shells): `X = T * X_sph` (`n_cart x n_mo`),
///   restricting all MOs and densities strictly to the pure `5D/7F` spherical harmonic subspace.
///
/// Minimum AO dimension at which SCF linear algebra (`S^{-1/2}`, `X^T F X`, eigensolve,
/// `P = occ * C_occ C_occ^T`, and `FPS - SPF`) offloads to cuBLAS/cuSOLVER.
pub const GPU_LINALG_MIN_AO: usize = 512;

/// Telemetry counters for GPU linear algebra calls and graceful CPU fallbacks.
#[derive(Debug, Clone, Copy, Default)]
pub struct GpuLinalgCounters {
    pub kernels: usize,
    pub fallbacks: usize,
}

/// Matrix multiplication `A * B` with cuBLAS `cublasDgemm_v2` offload when `use_gpu` is true
/// and any matrix dimension is `>= GPU_LINALG_MIN_AO`, falling back to CPU `matmul` cleanly.
pub fn gpu_matmul(
    a: &calchem_tensor::Matrix2D,
    b: &calchem_tensor::Matrix2D,
    use_gpu: bool,
    counters: &mut GpuLinalgCounters,
) -> calchem_tensor::Matrix2D {
    if use_gpu
        && a.cols == b.rows
        && (a.rows >= GPU_LINALG_MIN_AO
            || a.cols >= GPU_LINALG_MIN_AO
            || b.cols >= GPU_LINALG_MIN_AO)
    {
        let mut c = vec![0.0f64; a.rows * b.cols];
        match calchem_cuda::linalg::cublas_dgemm_row_major(
            a.rows,
            b.cols,
            a.cols,
            1.0,
            &a.data,
            false,
            &b.data,
            false,
            0.0,
            &mut c,
        ) {
            Ok(true) => {
                counters.kernels += 1;
                return calchem_tensor::Matrix2D {
                    rows: a.rows,
                    cols: b.cols,
                    data: c,
                };
            }
            Ok(false) | Err(_) => {
                counters.fallbacks += 1;
            }
        }
    }
    calchem_tensor::matmul(a, b)
}

/// Symmetric eigensolve with cuSOLVER `cusolverDnDsyevd` offload when `use_gpu` is true
/// and `a.rows >= GPU_LINALG_MIN_AO`, falling back to CPU `eigh_sym` cleanly.
pub fn gpu_eigh_sym(
    a: &calchem_tensor::Matrix2D,
    use_gpu: bool,
    counters: &mut GpuLinalgCounters,
) -> Result<(Vec<f64>, calchem_tensor::Matrix2D), calchem_model::CalcError> {
    if use_gpu && a.rows == a.cols && a.rows >= GPU_LINALG_MIN_AO {
        match calchem_cuda::linalg::cusolver_dsyevd(a.rows, &a.data) {
            Ok(Some((evals, evecs_row))) => {
                counters.kernels += 1;
                return Ok((
                    evals,
                    calchem_tensor::Matrix2D {
                        rows: a.rows,
                        cols: a.rows,
                        data: evecs_row,
                    },
                ));
            }
            Ok(None) | Err(_) => {
                counters.fallbacks += 1;
            }
        }
    }
    calchem_tensor::eigh_sym(a, 100, 1e-14)
}

/// Occupied density matrix `P = occ_factor * C_occ * C_occ^T` with cuBLAS offload
/// when `use_gpu` is true and `c.rows >= GPU_LINALG_MIN_AO`.
pub fn gpu_occ_density_matrix(
    c: &calchem_tensor::Matrix2D,
    n_occ: usize,
    occ_factor: f64,
    use_gpu: bool,
    counters: &mut GpuLinalgCounters,
) -> calchem_tensor::Matrix2D {
    if use_gpu && c.rows >= GPU_LINALG_MIN_AO && n_occ > 0 && n_occ <= c.cols {
        let mut c_occ = vec![0.0f64; c.rows * n_occ];
        for mu in 0..c.rows {
            let src_row = &c.data[mu * c.cols..mu * c.cols + n_occ];
            c_occ[mu * n_occ..(mu + 1) * n_occ].copy_from_slice(src_row);
        }
        let mut p_data = vec![0.0f64; c.rows * c.rows];
        match calchem_cuda::linalg::cublas_dgemm_row_major(
            c.rows,
            c.rows,
            n_occ,
            occ_factor,
            &c_occ,
            false,
            &c_occ,
            true,
            0.0,
            &mut p_data,
        ) {
            Ok(true) => {
                counters.kernels += 1;
                return calchem_tensor::Matrix2D {
                    rows: c.rows,
                    cols: c.rows,
                    data: p_data,
                };
            }
            Ok(false) | Err(_) => {
                counters.fallbacks += 1;
            }
        }
    }
    calchem_tensor::occ_density_matrix(c, n_occ, occ_factor)
}

/// Diagonalizes a Fock matrix in the orthogonalized basis `X` (with optional level shift)
/// using GPU cuBLAS/cuSOLVER when `use_gpu` is true and `x.rows >= GPU_LINALG_MIN_AO`.
pub fn diagonalize_fock_with_shift_gpu(
    fock: &calchem_tensor::Matrix2D,
    x: &calchem_tensor::Matrix2D,
    xt: &calchem_tensor::Matrix2D,
    n_occ: usize,
    cp_prev: Option<&calchem_tensor::Matrix2D>,
    level_shift: f64,
    occ_factor: f64,
    use_gpu: bool,
    counters: &mut GpuLinalgCounters,
) -> Result<(Vec<f64>, calchem_tensor::Matrix2D, calchem_tensor::Matrix2D, calchem_tensor::Matrix2D), calchem_model::CalcError> {
    let xt_f = gpu_matmul(xt, fock, use_gpu, counters);
    let mut fp = gpu_matmul(&xt_f, x, use_gpu, counters);
    let n_mo = fp.rows;
    if level_shift > 0.0 {
        if let Some(cp_old) = cp_prev {
            if cp_old.rows == n_mo && cp_old.cols == n_mo {
                let p_shift = gpu_occ_density_matrix(cp_old, n_occ, level_shift, use_gpu, counters);
                for i in 0..n_mo {
                    fp.data[i * n_mo + i] += level_shift;
                }
                for (dst, &s) in fp.data.iter_mut().zip(p_shift.data.iter()) {
                    *dst -= s;
                }
            }
        }
    }
    let (eps, cp) = gpu_eigh_sym(&fp, use_gpu, counters)?;
    let c = gpu_matmul(x, &cp, use_gpu, counters);
    let p = gpu_occ_density_matrix(&c, n_occ, occ_factor, use_gpu, counters);
    Ok((eps, c, p, cp))
}

pub fn build_orthogonalizer(
    basis: &calchem_basis::BasisSet,
    s: &calchem_tensor::Matrix2D,
    spherical: bool,
    lindep_thresh: f64,
) -> Result<(calchem_tensor::Matrix2D, calchem_tensor::Matrix2D, usize), calchem_model::CalcError> {
    let mut counters = GpuLinalgCounters::default();
    build_orthogonalizer_with_gpu(basis, s, spherical, lindep_thresh, false, &mut counters)
}

/// GPU-capable variant of [`build_orthogonalizer`] that offloads `eigh_sym` and `matmul`
/// to cuSOLVER/cuBLAS when `use_gpu` is true and dimension `>= GPU_LINALG_MIN_AO`.
pub fn build_orthogonalizer_with_gpu(
    basis: &calchem_basis::BasisSet,
    s: &calchem_tensor::Matrix2D,
    spherical: bool,
    lindep_thresh: f64,
    use_gpu: bool,
    counters: &mut GpuLinalgCounters,
) -> Result<(calchem_tensor::Matrix2D, calchem_tensor::Matrix2D, usize), calchem_model::CalcError> {
    use calchem_model::CalcError;
    use calchem_tensor::{transpose, Matrix2D};

    if !lindep_thresh.is_finite() || lindep_thresh < 0.0 {
        return Err(CalcError::InvalidMolecule(format!(
            "ScfOptions.lindep_thresh must be finite and >= 0, got {lindep_thresh}"
        )));
    }
    let eff_thresh = lindep_thresh.max(1e-12);

    fn orthogonalize_subspace(
        s_sub: &Matrix2D,
        label: &str,
        eff_thresh: f64,
        use_gpu: bool,
        counters: &mut GpuLinalgCounters,
    ) -> Result<(Matrix2D, usize), CalcError> {
        let dim = s_sub.rows;
        let (s_vals, s_vecs) = gpu_eigh_sym(s_sub, use_gpu, counters)?;
        let mut keep: Vec<(usize, f64)> = Vec::with_capacity(dim);
        for (i, &val) in s_vals.iter().enumerate() {
            if !val.is_finite() || val <= 1e-12 {
                return Err(CalcError::LinearAlgebra(format!(
                    "{label} overlap matrix is singular or too ill-conditioned (eigenvalue {val:.3e})"
                )));
            }
            if val >= eff_thresh {
                keep.push((i, val));
            }
        }
        let dropped = dim - keep.len();
        if keep.is_empty() {
            return Err(CalcError::LinearAlgebra(format!(
                "{label} overlap matrix has zero modes >= lindep_thresh ({eff_thresh:.3e})"
            )));
        }
        if dropped == 0 {
            let mut s_inv_sqrt = Matrix2D::zeros(dim, dim);
            for &(i, val) in &keep {
                s_inv_sqrt.set(i, i, 1.0 / val.sqrt());
            }
            let tmp = gpu_matmul(&s_vecs, &s_inv_sqrt, use_gpu, counters);
            let s_vecs_t = transpose(&s_vecs);
            let x_sym = gpu_matmul(&tmp, &s_vecs_t, use_gpu, counters);
            Ok((x_sym, 0))
        } else {
            let n_keep = keep.len();
            let mut x_can = Matrix2D::zeros(dim, n_keep);
            for (col_out, &(orig_idx, val)) in keep.iter().enumerate() {
                let scale = 1.0 / val.sqrt();
                for row in 0..dim {
                    x_can.set(row, col_out, s_vecs.get(row, orig_idx) * scale);
                }
            }
            Ok((x_can, dropped))
        }
    }

    let n_cart = basis.n_ao;
    let n_sph = basis.n_ao_spherical();
    if spherical && n_sph < n_cart {
        let (ns, t_data) = calchem_basis::spherical::basis_cart_to_sph(basis);
        let t_mat = Matrix2D {
            rows: n_cart,
            cols: ns,
            data: t_data,
        };
        let t_t = transpose(&t_mat);
        let t_t_s = gpu_matmul(&t_t, s, use_gpu, counters);
        let s_sph = gpu_matmul(&t_t_s, &t_mat, use_gpu, counters);
        let (x_sph, dropped) = orthogonalize_subspace(&s_sph, "Spherical", eff_thresh, use_gpu, counters)?;
        let x = gpu_matmul(&t_mat, &x_sph, use_gpu, counters);
        let xt = transpose(&x);
        return Ok((x, xt, dropped));
    }

    let (x, dropped) = orthogonalize_subspace(s, "Cartesian", eff_thresh, use_gpu, counters)?;
    let xt = transpose(&x);
    Ok((x, xt, dropped))
}

/// Pads an `(n_cart x n_mo)` MO coefficient matrix to row-major `(n_cart x n_cart)` by
/// appending zero columns for `n_mo..n_cart` so downstream Cartesian-stride consumers
/// (`mu * n_ao + m` for `m < n_occ`) remain 100% compatible in `5D/7F` spherical mode
/// or canonical orthogonalization with `n_mo < n_ao`.
pub fn pad_mo_to_cart(c: &calchem_tensor::Matrix2D, n_cart: usize) -> Vec<f64> {
    if c.rows == n_cart && c.cols == n_cart {
        return c.data.clone();
    }
    let mut out = vec![0.0; n_cart * n_cart];
    let cols = c.cols.min(n_cart);
    for mu in 0..n_cart {
        for m in 0..cols {
            out[mu * n_cart + m] = c.get(mu, m);
        }
    }
    out
}

/// Computes the SCF Pulay commutator:
/// - Full-rank Cartesian (`x.cols == f.rows`): `F P S - S P F` (`n x n`).
/// - Reduced subspace (`x.cols < f.rows`, e.g. spherical `5D/7F` or canonical orthogonalization):
///   `X^T (F P S - S P F) X` (`n_mo x n_mo`), which vanishes identically at the stationary point.
pub fn scf_commutator(
    f: &calchem_tensor::Matrix2D,
    p: &calchem_tensor::Matrix2D,
    s: &calchem_tensor::Matrix2D,
    x: &calchem_tensor::Matrix2D,
    xt: &calchem_tensor::Matrix2D,
) -> calchem_tensor::Matrix2D {
    let mut counters = GpuLinalgCounters::default();
    scf_commutator_with_gpu(f, p, s, x, xt, false, &mut counters)
}

/// GPU-capable variant of [`scf_commutator`] that offloads `FPS - SPF` (and `X^T E X`)
/// to cuBLAS when `use_gpu` is true and `f.rows >= GPU_LINALG_MIN_AO`.
pub fn scf_commutator_with_gpu(
    f: &calchem_tensor::Matrix2D,
    p: &calchem_tensor::Matrix2D,
    s: &calchem_tensor::Matrix2D,
    x: &calchem_tensor::Matrix2D,
    xt: &calchem_tensor::Matrix2D,
    use_gpu: bool,
    counters: &mut GpuLinalgCounters,
) -> calchem_tensor::Matrix2D {
    use calchem_tensor::Matrix2D;
    let fp = gpu_matmul(f, p, use_gpu, counters);
    let fps = gpu_matmul(&fp, s, use_gpu, counters);
    let sp = gpu_matmul(s, p, use_gpu, counters);
    let spf = gpu_matmul(&sp, f, use_gpu, counters);
    let mut e = Matrix2D::zeros(f.rows, f.cols);
    for i in 0..e.data.len() {
        e.data[i] = fps.data[i] - spf.data[i];
    }
    if x.cols < f.rows {
        let xt_e = gpu_matmul(xt, &e, use_gpu, counters);
        gpu_matmul(&xt_e, x, use_gpu, counters)
    } else {
        e
    }
}

pub fn build_cosx_stages_if_needed(
    mol: &calchem_model::Molecule,
    basis: &calchem_basis::BasisSet,
    opts: &calchem_model::ScfOptions,
    need_exx: bool,
) -> Result<Option<fock_builder::CosxStageEngines>, calchem_model::CalcError> {
    use calchem_model::CosxGridLevel;
    use std::sync::Arc;
    if !opts.use_cosx {
        return Ok(None);
    }
    if !opts.density_fitting && opts.direct == Some(false) {
        return Err(calchem_model::CalcError::UnsupportedMethod(
            "COSX exchange cannot be combined with stored-ERI mode; use --rij --cosx or --direct --cosx".into(),
        ));
    }
    if !need_exx {
        return Ok(None);
    }
    let build_pts = |level: CosxGridLevel| -> Vec<calchem_int::CosxGridPoint> {
        let grid = calchem_dft::MolecularGrid::build_cosx(mol, basis, level);
        grid.points
            .iter()
            .map(|gp| calchem_int::CosxGridPoint {
                coords: gp.coords,
                weight: gp.weight,
                raw_weight: gp.raw_weight,
                host_atom: gp.host_atom,
            })
            .collect()
    };
    let target_pts = build_pts(opts.cosx_grid);
    let target = Arc::new(calchem_int::CosxEngine::new(basis, &target_pts, opts.use_gpu));
    let coarse = if opts.cosx_grid != CosxGridLevel::Coarse
        && std::env::var_os("CALCHEM_NO_MULTIGRID").is_none()
    {
        let coarse_pts = build_pts(CosxGridLevel::Coarse);
        Some(Arc::new(target.with_shared_pairs(basis, &coarse_pts, opts.use_gpu)))
    } else {
        None
    };
    Ok(Some(fock_builder::CosxStageEngines { target, coarse }))
}

/// Reusable 2e engines constructed during SCF so downstream post-SCF tasks
/// (analytical gradients, geometry optimizations, TD-DFT) avoid rebuilding grids and RI-J metrics.
#[derive(Clone, Default)]
pub struct ScfReusableEngines {
    pub cosx: Option<std::sync::Arc<calchem_int::CosxEngine>>,
    pub cosx_coarse: Option<std::sync::Arc<calchem_int::CosxEngine>>,
    pub rij: Option<std::sync::Arc<calchem_int::RiJEngine>>,
    pub df_jk: Option<std::sync::Arc<calchem_int::DfJkEngine>>,
}

#[cfg(test)]
mod gpu_linalg_tests {
    use super::*;
    use calchem_tensor::{transpose, Matrix2D};
    use std::sync::Mutex;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    fn make_spd_mat(n: usize, seed: u64) -> Matrix2D {
        let mut s = seed;
        let mut data = vec![0.0f64; n * n];
        for i in 0..n {
            for j in i..n {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let val = ((s >> 33) as f64) / ((1u64 << 31) as f64) - 1.0;
                let entry = if i == j { (n as f64) * 0.5 + val.abs() + 2.0 } else { 0.02 * val };
                data[i * n + j] = entry;
                data[j * n + i] = entry;
            }
        }
        Matrix2D { rows: n, cols: n, data }
    }

    #[test]
    fn test_scf_gpu_linalg_512_subspace_parity_and_1mb_fallback() {
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if !calchem_cuda::is_cuda_available() {
            return;
        }
        let n_ao = 512usize;
        let n_mo = 500usize;
        let n_occ = 40usize;
        let f = make_spd_mat(n_ao, 11);
        let s = make_spd_mat(n_ao, 29);
        let mut x = Matrix2D::zeros(n_ao, n_mo);
        for i in 0..n_mo {
            x.set(i, i, 1.0);
        }
        let xt = transpose(&x);

        let mut cpu_cnt = GpuLinalgCounters::default();
        let (eps_cpu, _c_cpu, p_cpu, _) = diagonalize_fock_with_shift_gpu(
            &f, &x, &xt, n_occ, None, 0.0, 2.0, false, &mut cpu_cnt,
        ).unwrap();
        let comm_cpu = scf_commutator_with_gpu(&f, &p_cpu, &s, &x, &xt, false, &mut cpu_cnt);

        let mut gpu_cnt = GpuLinalgCounters::default();
        let (eps_gpu, _c_gpu, p_gpu, _) = diagonalize_fock_with_shift_gpu(
            &f, &x, &xt, n_occ, None, 0.0, 2.0, true, &mut gpu_cnt,
        ).unwrap();
        let comm_gpu = scf_commutator_with_gpu(&f, &p_gpu, &s, &x, &xt, true, &mut gpu_cnt);

        assert!(gpu_cnt.kernels >= 6, "expected GPU linalg kernels >= 6, got {}", gpu_cnt.kernels);
        assert_eq!(gpu_cnt.fallbacks, 0);
        let max_eps_err = eps_cpu.iter().zip(&eps_gpu).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(max_eps_err < 1e-11, "512 subspace eigenvalue parity err = {max_eps_err}");
        let max_comm_err = comm_cpu.data.iter().zip(&comm_gpu.data).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(max_comm_err < 1e-9, "512 commutator parity err = {max_comm_err}");

        let prev = std::env::var_os("CALCHEM_MAX_GPU_MEM_MB");
        std::env::set_var("CALCHEM_MAX_GPU_MEM_MB", "1");
        let mut fb_cnt = GpuLinalgCounters::default();
        let (eps_fb, _, p_fb, _) = diagonalize_fock_with_shift_gpu(
            &f, &x, &xt, n_occ, None, 0.0, 2.0, true, &mut fb_cnt,
        ).unwrap();
        let comm_fb = scf_commutator_with_gpu(&f, &p_fb, &s, &x, &xt, true, &mut fb_cnt);
        match prev {
            Some(v) => std::env::set_var("CALCHEM_MAX_GPU_MEM_MB", v),
            None => std::env::remove_var("CALCHEM_MAX_GPU_MEM_MB"),
        }
        assert!(fb_cnt.fallbacks > 0, "expected graceful CPU fallback under 1 MiB cap");
        assert_eq!(fb_cnt.kernels, 0);
        let fb_eps_err = eps_cpu.iter().zip(&eps_fb).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(fb_eps_err < 1e-13);
        let fb_comm_err = comm_cpu.data.iter().zip(&comm_fb.data).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(fb_comm_err < 1e-12);
    }
}

