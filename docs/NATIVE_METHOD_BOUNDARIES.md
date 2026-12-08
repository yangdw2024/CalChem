# Native Scientific Method Boundaries — `v0.4.0`

This document records the exact verified scope, approximations, defaults, and known limitations of the native pure Rust (+ optional multi-architecture CUDA FP64) CalChem engine in `v0.4.0` (`calchem_cli.exe` SHA256 `DD9CC601E4BB5899FC1C24259845BA72F1F0C336D9F4A93344E3CF884E030291`).

---

## 1. Architecture & Packaging

- CalChem is a 14-crate pure Rust workspace (`calchem-cli` native executable, all crates aligned at `0.4.0`) with optional FP64 CUDA acceleration (`calchem-cuda`) and a strict fail-fast zero-Python Node.js CLI wrapper (`@yangdw2024/calchem@0.4.0` in `npm/`).
- CalChem ships strictly as a native binary (`calchem_cli`) with no Python extension bindings or PyPI distribution; `scripts/verify_calchem_job.py` and external benchmark/diagnostic drivers invoke `calchem_cli` directly via subprocess.

---

## 2. Electronic Structure Methods, Basis Sets, & Open-Shell Stability

- **Supported SCF references**: Gas-phase and SCRF `RHF`, `UHF`, `RKS`, `UKS`, with atomic-block SAD initial guess (`guess.rs`) and drift-bounded incremental ΔP Fock construction (`fock_builder.rs`, `scrf.rs`).
- **Supported DFT functionals (`XcFunctional`)**: `SVWN5`, `BLYP`, `PBE`, `B3LYP`, `B3LYP5`, `PBE0`, `CAM-B3LYP`, `wB97X`, `wB97X-D` (using native exact and erf/erfc range-separated ERIs in `calchem-int`).
- **Open-shell stability & caveats**:
  - `calchem-scf` provides native UHF and UKS internal wavefunction stability analysis (`check_uhf_internal_stability`, `check_uks_internal_stability`, Seeger-Pople `(A + B)` lowest eigenvalue via exact dense `eigh_sym` or Davidson solver; verified to 7 digits against Gaussian 16 `uhf/sto-3g stable` on triplet `O2`: `-0.0326779 Eh` vs G16 `-0.0326779 Eh`, and detects Coulson-Fischer instability on stretched `H2`).
  - Unrestricted calculations report `<S^2>` without spin projection.
  - **Open-shell `UB3LYP` local correlation formula**: CalChem implements `B3LYP` with Vosko-Wilk-Nusair Formula V (`VWN_RPA`, Stephens canonical form), whereas Gaussian 16 defaults to VWN Formula III (`VWN3`). Closed-shell `RB3LYP` cancels identically, while open-shell `UB3LYP` absolute gas-phase energies differ from Gaussian 16 by **~0.14 kcal/mol** (`-0.1365 kcal/mol` measured on `CH3· / 6-31G(d)`).
- **Embedded basis sets (MolSSI BSE)**: `sto-3g`, `6-31g`, `6-31g(d)`, `6-31g(d,p)`, `6-311g(d,p)`, `def2-svp`, `def2-tzvp`, `lanl2dz`, and `lanl2dzdp`.
- **Cartesian `6D/10F` vs Spherical `5D/7F`**:
  - Default is Cartesian `6D/10F` (`--cartesian` / `ScfOptions::spherical = false`).
  - Exact Schlegel-Frisch `5D/7F` pure spherical harmonic AO projection (`--spherical` / `ScfOptions::spherical = true`, `X = T S_sph^{-1/2}`) is supported across `RHF`, `UHF`, `RKS`, `UKS`, and analytical gradients, verified against Gaussian 16 (`5d 7f`) to `<= 3e-11 Eh` on `H2O` (`def2-SVP`, `def2-TZVP` with F-shells, and `6-311G(d,p)`).

---

## 3. DFT Numerical Quadrature & Dispersion

- **DFT grids**: Stratmann-Scuseria-Frisch (`SSF`, `a = 0.64`) compact-support partitioning with pruned `(99, 590)` SG-3-style `UltraFine` grids (`Coarse`, `Medium`, `Fine`, `UltraFine`), automatic `Fine` expansion for diffuse/small-exponent shells, and streaming fallback (`MolecularGrid::should_stream`) controlled by `CALCHEM_MAX_MEMORY_BYTES`.
- **CLI default safety**: CLI `--grid` defaults to `fine` (upgraded from `coarse` in `v0.3.1+`); explicit warnings are printed on `stderr` when `--grid coarse` or `sto-3g --rij` is requested.
- **Dispersion**:
  - `--disp d3bj` and `D3Model` implement **two-body Grimme D3(BJ)/D3(0)** with analytical nuclear gradients across `energy`, `grad`, `opt`, and `freq` (ATM three-body dispersion is excluded).
  - `wB97X-D` includes built-in Chai-Head-Gordon D2 dispersion (`wb97xd_chg_d2_energy_and_gradient`) consistently in both SCF total energy and gradients; combining `wB97X-D` with `--disp` is explicitly rejected.

---

## 4. RI-J Density Fitting (`--rij`)

- **Auxiliary basis choices**:
  - `--aux-basis auto-jfit` (default): per-angular-momentum AutoAux construction with 2-center Coulomb Cholesky/SPD factorization (`trunc == 0` full rank verified).
  - `--aux-basis def2-jfit-f`: embedded MolSSI BSE `def2-universal-jfit` up to Cartesian F-shells (`L <= 3`).
- **Verified accuracy vs known outliers**:
  - On polarized `6-31G(d)` / `6-31G(d,p)` hybrids (`B3LYP`, `wB97X-D`), `auto-jfit` matches G16 / Exact 4c energies within `< 0.1 kcal/mol`.
  - **Known RI-J precision outliers**:
    - `C4H4S PBE-D3BJ/6-31G(d) auto-jfit`: `-0.1307 kcal/mol` vs G16.
    - `Caffeine PBE-D3BJ/6-31G(d,p) auto-jfit`: `-0.1842 kcal/mol` vs G16.
    - `pm6_l8bo_60 PBE-D3BJ/6-31G(d) Coarse auto-jfit`: `-2.1029 kcal/mol` vs G16 `UltraFine Exact4c`.
    - `Caffeine def2-jfit-f`: `-0.3586 kcal/mol` vs G16.
    - Minimal `STO-3G` (`IC2F / STO-3G`): `-4.0847 kcal/mol` (`auto-jfit`) vs Exact 4c. Use `--direct` without `--rij` when minimal-basis or pure-GGA sub-0.1 kcal/mol accuracy is required.

---

## 5. CUDA GPU Acceleration Scope (`--gpu`)

- `calchem-cuda` builds a **multi-architecture CUDA FP64 fatbin** (`sm_80 / sm_86 / sm_89 / sm_90 / sm_120` + PTX JIT fallback, overridable via `CALCHEM_CUDA_ARCHS`) without hardcoded machine paths.
- Accelerates: RI-J 3c integrals/contractions up to `L <= 3` (F-shells), Direct-K & range-separated exchange, batched AO-Direct TD-DFT contractions, 3c/4c/XC analytical nuclear gradients, and DFT `V_xc` grid quadrature.
- **Telemetry & Parity**: GPU and Pure CPU Direct4c runs agree within `|E_cpu - E_gpu| <= 1.80e-12 Eh` and `max|g_cpu - g_gpu| <= 4.66e-10 Eh/Bohr` on Caffeine `B3LYP-D3BJ/6-31G(d,p)` `UltraFine`.

---

## 6. TD-DFT Excited States

- Native `calchem-tddft` supports closed-shell `RHF` / `RKS` (`B3LYP`, `PBE0`, `CAM-B3LYP`, `wB97X-D`) in both TDA and Full-LR (RPA) for `singlet`, `triplet`, or `both`, on CPU and CUDA GPU (`--gpu`).
- Matches G16 `S1..S5` within `0.000233 eV` on Caffeine, `0.000085 eV` on `IC2F`, and `<= 0.0004 eV` on `C2H3F` (`B3LYP/6-31G(d)` Full-LR against G16 `td(nstates=10)`, resolving the earlier `nstates=3` root-missing discrepancy).
- **Solution-phase LR-PCM / SMD TD-DFT (`calchem-solv::run_scrf_tddft`, `--task tddft --solv <cpcm|iefpcm|pcm|smd> --solvent <name> [--solv-eq]`)**:
  - Implements closed-shell linear-response continuum solvation for `C-PCM`, `COSMO`, `IEF-PCM`, `SMD`, and `Onsager` atop the converged ground-state SCRF wavefunction.
  - Defaults to **non-equilibrium** optical dielectric response ($\varepsilon_{\text{resp}} = \varepsilon_\infty = n^2$, matching G16 `td scrf=...`); passing `--solv-eq` (or `SolvationResponseMode::Equilibrium`) uses full static $\varepsilon_{\text{resp}} = \varepsilon_0$ (matching G16 `td(...,eqsolv)`). Dynamic reaction-field coupling enters singlet TDA (`+2 V_RF_resp[D_sym]`) and singlet RPA $(A+B)$ (`+4 V_RF_resp[D_sym]`) without charge renormalization (`solute_net_charge = None`), and vanishes identically on spin-flipped triplet manifolds.
  - **Measured parity vs same-machine Gaussian 16 8T (`td scrf=(iefpcm/smd)`)**:
    - `H2O` (`B3LYP/6-31+G(d,p)`, `UltraFine`, `nstates=5`, Water): `SMD non-eq` `S1 = 8.5668 vs 8.5583 eV` (`+0.0085 eV`, `f = 0.1149 vs 0.1143`); `IEF-PCM non-eq` `+0.0583 eV` (`8.3719 vs 8.3136 eV`); `IEF-PCM eq` `+0.0404 eV` (`8.2233 vs 8.1829 eV`).
    - `CH3CN` (`B3LYP/6-31+G(d,p)`, `UltraFine`, `nstates=5`): Water `SMD non-eq` `S1 = 7.9419 vs 7.9401 eV` (`+0.0018 eV`, bright state `r4` `+0.0035 eV`, `df = +0.0003`); Acetonitrile `SMD non-eq` `7.9401 vs 7.9384 eV` (`+0.0017 eV`, `r4` `+0.0036 eV`); Water/Acetonitrile `IEF-PCM non-eq` `+0.0129 / +0.0127 eV`.
    - `C4H4S` (`B3LYP/6-31+G(d,p)`, `UltraFine`, `nstates=5` vs G16 `nstates=10`): Chloroform `SMD non-eq` `S1 = 5.6464 vs 5.6579 eV` (`-0.0115 eV`, `f = 0.1522 vs 0.1493`); Water `SMD non-eq` `5.6713 vs 5.6818 eV` (`-0.0105 eV`, `f = 0.1422 vs 0.1399`); Chloroform `IEF-PCM non-eq / eq` `-0.0130 / -0.0228 eV`; Water `IEF-PCM non-eq / eq` `-0.0108 / -0.0330 eV`.
    - `1_DNTT` (`36 atoms`, `B3LYP/6-31G(d,p)`, `Fine`, `nstates=3` vs G16 `nstates=5`, `--direct --gpu 8T`, Chloroform): `SMD non-eq` `S1 = 3.0236 vs 3.0225 eV` (`+0.0011 eV`, `f = 0.3549 vs 0.3550`, `df = -0.0001`, solvatochromic red shift `-0.0215 vs -0.0227 eV`, `173.75 s` vs G16 `146.47 s`, `fb = 0`); `IEF-PCM non-eq` `3.0250 vs 3.0236 eV` (`+0.0014 eV`, `f = 0.3398 vs 0.3299`, `174.16 s` vs G16 `150.06 s`, `fb = 0`).
  - Note: `SMD` shares exact intrinsic Coulomb cavity radii with G16 (`S1` error `<= 0.0115 eV` across all systems), whereas `IEF-PCM` differs slightly from G16 due to `Bondi (alpha = 1.20)` vs G16 default `UFF (alpha = 1.10)` cavity radii (`<= 0.058 eV` on polar `H2O`, `<= 0.0014 eV` on `1_DNTT`). Note also that state-specific (cLR / VEM) excited-state solvation is not implemented; LR-PCM is linear-response only.
- RI-J references, unrestricted (`UHF`/`UKS`) references, and excited-state nuclear gradients remain cleanly rejected before execution.

---

## 7. Continuum Solvation (SCRF) & Analytical Gradients

- **Models**: `C-PCM`, `COSMO`, `IEF-PCM` (smooth $C^2$ SwiG / York-Karplus spherical-Gaussian regularized cavity), `SMD` (`IEF-PCM` on `SmdIntrinsic` radii + parameterized Minnesota SMD-CDS), and `Onsager`.
- **Analytical Solvation Gradients**:
  - `calchem_solv::compute_pcm_gradient_analytic` implements exact analytical nuclear gradients for `C-PCM`, `COSMO`, `IEF-PCM`, and `SMD` (nuclear-tessera, electronic-tessera via translational invariance, SwiG boundary operator / IEF-PCM adjoint derivative, and exact analytical SMD-CDS SASA + `COT(i,j)` derivatives), verified to `<= 5.6e-11 Eh/Bohr` (fixed density) and `<= 9.4e-9 Eh/Bohr` (full relaxed SCRF surface) against central finite differences.
  - CLI `--solv <cpcm|iefpcm|pcm|smd>` supports `--task energy`, `--task grad`, `--task opt`, and closed-shell `--task tddft` (with optional `--solv-eq` for static $\varepsilon_0$ response). Solvated `--task freq` remains cleanly rejected until a solvent Hessian is implemented.
- **Defaults & known edge cases**: `C-PCM`, `IEF-PCM`, and `COSMO` default to `Bondi (alpha = 1.20)`, `include_cds = false`, `renormalize_charge = false` (whereas G16 defaults to `UFF alpha = 1.10`). Known edge case: `ethanol` in `DMSO` under `SMD` yields `dG_CDS = -0.030` vs G16 `+0.140 kcal/mol`.

---

## 8. Gradients, DLC Geometry Optimization, & Harmonic Frequencies

- **Gradients**: Analytical nuclear gradients (`calchem-grad`) support RHF/UHF/RKS/UKS, ECPs, RI-J, range-separated exchange, two-body D3/wB97X-D dispersion, and SCRF PCM/SMD on CPU and GPU.
  - With SSF + pruned `(99, 590)` `UltraFine`, Caffeine (`2.84e-5 Eh/Bohr`) and IC2F (`4.10e-5 Eh/Bohr`) gradients match G16 `UltraFine` well below `5e-5 Eh/Bohr` (`dE <= 0.0006 kcal/mol`).
  - **Honest CPU vs GPU performance boundary**: On Caffeine `B3LYP-D3BJ/6-31G(d,p)` `Direct4c UltraFine` gradient, GPU (`RTX 5060 Ti`) runs in **`43.33 s`** (`gpu_k=60, fb=0`, comparable to G16 8T CPU `40.2 s`), while Pure CPU 8T (`Ryzen 7 9700X`) improved from `261.90 s` (`v0.3.0` Fine) to **`212.13 s`** (`v0.4.0` UltraFine, zero-alloc ERI VRR & Becke weight grad) — still **~5.3× slower** than G16 8T CPU because scalar Obara-Saika primitive loops do not yet use contracted HGP/MD SIMD or COSX/RI-K.
- **Optimization & Frequencies**:
  - Native `calchem-opt` defaults to **Delocalized Internal Coordinates (`DLC`, Baker et al. 1996)** with automatic covalent/H-bond/inter-fragment connectivity, analytical Blondel-Karplus Wilson B-matrix, physically scaled initial inverse Hessian, rigid translation/rotation projection, and automatic Cartesian BFGS fallback (reduces distorted 9-atom ethanol RHF/STO-3G optimization from `60` Cartesian steps to **`13` DLC steps**, a **4.6×** reduction).
  - `calchem-vib` computes numerical harmonic Hessians with rigid projection, `--freq-jobs N`, and displacement checkpoints (`n_imag = 0` verified on minima).

---

## 9. Memory & Resource Admission Bounds

- Direct SCF and streaming DFT grid admission bounds are controlled via `CALCHEM_MAX_MEMORY_BYTES` (default 8 GiB) and `CALCHEM_MAX_ERI_BYTES` (default 4 GiB), and CUDA VRAM caps via `CALCHEM_MAX_GPU_MEM_MB`.
