# Native Scientific Method Boundaries — `v0.6.0`

This document records the exact verified scope, approximations, defaults, and known limitations of the native pure Rust (+ optional multi-architecture CUDA) CalChem engine in `v0.6.0` (`calchem_cli.exe`, `50,289,152` bytes, SHA256 `41E3C401C75F871E8F34A1F9F235FD23B0CC952B45665D71BA75B92860200A22`, `NewerThanExeCount = 0`).

---

## 1. Architecture & Packaging

- CalChem is a 14-crate pure Rust workspace (`calchem-cli` native executable, all 14 crates + `Cargo.lock` + `CITATION.cff` aligned at `0.6.0`) with optional multi-architecture CUDA acceleration (`calchem-cuda`: `sm_80;sm_86;sm_89;sm_90;sm_120` + PTX fallback) and a strict fail-fast zero-Python Node.js CLI wrapper (`@yangdw2024/calchem@0.6.0` in `npm/`).
- CalChem ships strictly as a native binary (`calchem_cli`) with no Python extension bindings or PyPI distribution (`calchem-py` retired in `v0.2.3`).

---

## 2. Electronic Structure Methods, Basis Sets, & Open-Shell Stability

- **Supported SCF references**: Gas-phase and SCRF `RHF`, `UHF`, `RKS`, `UKS`, with atomic-block SAD initial guess, drift-bounded incremental $\Delta P$ Fock construction, and disk-spilled DIIS (`DiskDiisStore`).
- **Supported DFT functionals (`XcFunctional`)**: `SVWN5`, `BLYP`, `PBE`, `B3LYP`, `B3LYP5`, `PBE0`, `CAM-B3LYP`, `wB97X`, `wB97X-D` (with exact stack-allocated forward-mode AD up to 3rd order `g_xc` for closed-shell and exact 2nd order `f_xc` for spin-polarized open-shell in `calchem-dft::xc_ad`).
- **Open-shell stability & `VWN_RPA` vs `VWN3` boundary**:
  - `calchem-scf` provides native UHF/UKS internal stability analysis (`check_uhf_internal_stability`, `check_uks_internal_stability`). Unrestricted calculations report $\langle S^2 \rangle$ without spin projection.
  - `B3LYP` implements Vosko–Wilk–Nusair Formula V (`VWN_RPA`, Stephens canonical form), whereas Gaussian 16 defaults to VWN Formula III (`VWN3`). Closed-shell `RB3LYP` cancels identically; open-shell `UB3LYP` differs from Gaussian 16 by `~0.14 kcal/mol` on small radicals (`CH3·`) and `0.004–0.020 eV` on open-shell TD-DFT excitations (whereas `UHF`, `UPBE`, and `UωB97X-D` agree with G16 within `0.00035–0.0064 eV`).
- **Embedded basis sets & `n_mo < n_ao` invariance**:
  - Embedded MolSSI BSE sets: `sto-3g`, `6-31g`, `6-31g(d)`, `6-31g(d,p)`, `6-31+g(d,p)`, `6-311g(d,p)`, `6-311+g(d,p)`, `def2-svp`, `def2-svpd`, `def2-tzvp`, `lanl2dz`, and `lanl2dzdp`.
  - Default is Cartesian `6D/10F` (`--cartesian`). Exact Schlegel–Frisch `5D/7F` projection (`--spherical`) combined with Canonical Orthogonalization (`--lindep`, default `1e-6`) is supported across `RHF`, `UHF`, `RKS`, `UKS`, analytical gradients, closed-shell & open-shell TD-DFT, SCRF, `.fchk` export, and disk DIIS (`mo_row_stride()` enforces `n_mo <= n_subspace <= n_ao` everywhere).
  - **Diffuse-safe spherical AutoAux RI-J (`v0.6.0-M1`)**: Spherical AutoAux eliminates the `v0.5.0` `~31 mEh` diffuse fitting error (`C4H4S 6-31+G(d,p)/6-311+G(d,p)/def2-SVPD` `|\Delta E| <= 0.064 kcal/mol`, `0` truncated metric modes). Minimal `STO-3G` (`-4.08 kcal/mol` on `IC2F`) and `def2-jfit-f` on Caffeine (`-0.36 kcal/mol`) remain known auxiliary fitting outliers — use `--direct` without `--rij` on minimal bases.

---

## 3. Semi-Numerical Exchange (`RIJCOSX`, `--rijcosx` / `--rij --cosx`)

- `--rijcosx` (shorthand for `--rij --cosx`, explicit opt-in, default off) accelerates hybrid and range-separated exchange across SCF, ground-state analytical gradients, SCRF/LR-PCM/SMD, closed-shell & open-shell TD-DFT, and closed-shell `S1` excited-state analytical gradients, on both CPU (AVX-512 / BLAS-3) and CUDA GPU (64×64 GPU-resident GEMM).
- TD-DFT response defaults to `CosxGridLevel::Coarse` (overridable via `CALCHEM_TD_STRICT_COSX_GRID=1`), matching Exact 4c excitation energies within `< 0.005 eV` on `1_DNTT` and `1_DNTT+`.
- `--cosx` cannot be combined with `--stored` or `--task freq` (cleanly rejected before SCF).

---

## 4. DFT Quadrature, Dispersion, & CUDA GPU Scope

- **DFT grids**: Stratmann–Scuseria–Frisch (`SSF`, `a = 0.64`) with pruned `(99, 590)` `UltraFine` grids, automatic `Fine` expansion for diffuse shells, and streaming fallback controlled by `CALCHEM_MAX_MEMORY_BYTES` (default 8 GiB).
- **Dispersion**: Two-body Grimme D3(BJ)/D3(0) (`--disp d3bj|d3zero`) is applied consistently across `energy`, `grad`, `opt`, and `freq` (ATM three-body dispersion excluded). `wB97X-D` includes Chai–Head-Gordon D2 consistently in SCF and gradients; combining `wB97X-D` with `--disp` is rejected.
- **CUDA GPU acceleration (`--gpu`)**: Multi-architecture fatbin (`sm_80/86/89/90/120` + PTX) covers Direct-4c Fock (`L <= 3` F-shells), auto-FP32/FP64 RI-J 3c streaming, GPU-resident `RIJCOSX` Fock & gradients, GPU-resident $V_{\text{xc}}$ & $F_{\text{xc}}$ kernels (FP32-compute/FP64-accumulate default + `CALCHEM_FXC_FP64=1` override), batched TD-DFT contractions, and 3c/4c/XC analytical gradients.
- **Sanitizer & VRAM-cap verification**: `compute-sanitizer --tool memcheck` and `--tool initcheck` report `0 errors` on the frozen `v0.6.0` binary; `CALCHEM_MAX_GPU_MEM_MB=1` triggers clean CPU fallback with `2.23e-7 eV` excitation parity on `CH3·`.

---

## 5. TD-DFT Excited States (Closed-Shell & Open-Shell)

- **Closed-shell `RHF` / `RKS` TD-DFT (`calchem-tddft`)**: Supports TDA and Full-LR (RPA) for `singlet`, `triplet`, or `both` in gas phase and LR-PCM/SMD solution (non-equilibrium $\varepsilon_\infty = n^2$ by default; `--solv-eq` for static $\varepsilon_0$), across Exact-4c, Direct-4c, and `RIJCOSX` on CPU and GPU.
- **Open-shell `UHF` / `UKS` TD-DFT (`v0.6.0-M5`, `calchem-tddft::uks`)**:
  - Solves TDA (`CIS`/`TDA`) and Full-LR (`TDHF`/`TD-DFT`) in the joint $(\alpha\text{-ov} \oplus \beta\text{-ov})$ spin-orbital space with exact spin-polarized `xc_ad` 2nd-order $f_{\text{xc}}^{\alpha\alpha}/f_{\text{xc}}^{\alpha\beta}/f_{\text{xc}}^{\beta\beta}$ (`UksFxcKernel` CPU/GPU), spin-resolved exchange (`Exact-4c`, `Direct-4c`, and `RIJCOSX`), and gas/LR-PCM/SMD solvation.
  - Reports spin-resolved dominant transitions (`"alpha"` / `"beta"`), oscillator strengths $f$, and Casida/Ipatov excited-state spin expectation values $\langle S^2 \rangle$.
  - Explicit `--spin singlet|triplet|both` is cleanly rejected for `uhf`/`uks` (unrestricted TD-DFT solves the full $\Delta M_S = 0$ spin-orbital manifold automatically).
  - Verified against same-host G16 `8T` across `CH3·`, `NO`, `O2`, `C4H4S+` (`<= 0.0026 eV` on `UHF`/`UPBE`/`UωB97X-D` `CH3·`/`O2`; `<= 0.0064 eV` on `C4H4S+ UωB97X-D` vs G16 `stable=opt`; `<= 0.020 eV` on `UB3LYP` due to `VWN_RPA` vs `VWN3`) and 36-atom OPV radical cation `1_DNTT+` (`SMD(CHCl3)`, polaron `D1 = 0.8474 vs 0.8464 eV`, `f = 0.2625 vs 0.2630`, `max|Δω| = 0.00414 eV`, `gpu_fb = 0`, `103.9 s` GPU / `191.9 s` CPU vs `324.0 s` G16 `8T`).
- **Unsupported TD-DFT regimes (cleanly rejected)**: State-specific (`cLR`/`VEM`) solvated TD-DFT; spin-flip TD-DFT ($\Delta M_S = \pm 1$).

---

## 6. Excited-State Analytical Gradients & `S1`/Root Optimization (`v0.6.0-M4`)

- **Scope**: Furche–Ahlrichs (2002) analytical nuclear gradients + preconditioned Z-vector solver + exact 3rd-order `xc_ad` $g_{\text{xc}}$ + quadratic LR-PCM/SMD nuclear gradient for **closed-shell singlet (`RHF`/`RKS`)** TDA and Full LR-TDDFT (`--task grad --root <N>` and `--task opt --root <N>`), supporting gas phase and equilibrium (`--solv`, default for `--root`) or non-equilibrium (`--solv-neq`) continuum solvation across `Direct-4c` and `RIJCOSX` on CPU and GPU.
- **Verified parity**:
  - 4-point central finite-difference parity `< 1e-6 Eh/Bohr` across gas-phase and solvated `Direct-4c` and `RIJCOSX`.
  - Matches G16 `S1` analytical forces to `8.73e-6 Eh/Bohr` (`CH2O` gas), `4.85e-5 Eh/Bohr` (`C4H4S` gas), and `5.81e-5 Eh/Bohr` (`C4H4S SMD(CHCl3)`), and matches `S1`-optimized geometries to `0.00013–0.00121 Å` (`CH2O` gas/water, `C4H4S SMD(CHCl3)`).
  - Verified on 36-atom `1_DNTT` (`SMD(CHCl3)`, `RIJCOSX --gpu`): converges in `6` DLC steps (`max_g = 8.66e-5 Eh/Bohr`, `fb = 0`), yielding Stokes shift `0.327 eV` (`49.7 nm`, neq-neq) / `0.387 eV` (`60.2 nm`, abs-neq/em-eq).
- **Explicit Boundaries**:
  1. **SwiG vs GePol SMD cavity force difference**: On polar `CH2O SMD(water)`, CalChem's smooth SwiG surface differs from G16's GePol tessellation by `max|Δg| = 4.91e-4 Eh/Bohr` at fixed geometry (while matching CalChem's own 4-pt central FD to `< 1e-6 Eh/Bohr` and matching G16 `S1`-optimized bonds to `0.00036 Å` and emission energy to `0.0081 eV`).
  2. **`.fchk` written at `S1`-optimized geometry**: Passing `--write-fchk` with `--task opt --root <N>` exports the **ground-state Kohn-Sham density and canonical orbitals evaluated at the `S1`-optimized geometry** (`S0 @ S1_min`), NOT the relaxed excited-state density matrix ($P_0 + P_\Delta$).
  3. **Deferred to future releases**: Open-shell (`UHF`/`UKS`) excited-state analytical gradients/optimization, closed-shell triplet (`--spin triplet`) excited-state gradients, and automatic excited-state root-tracking (overlap-based state following across conical intersections or near-degenerate crossings, such as the gas-phase `C4H4S` `S1` ring-puckering basin split) are cleanly rejected or absent in `v0.6.0`.

---

## 7. Continuum Solvation, Liquid-Phase Frequencies, & `.fchk` Export (`v0.6.0-M3`)

- **Tensor-free cavity & radii defaults**: `C-PCM`, `IEF-PCM`, and `COSMO` default to `UFF (alpha = 1.10)` (`--cav-radii uff|bondi|smd`), aligning `IEF-PCM` `H2O S1` within `+0.0038 eV` of G16 (down from `+0.058 eV` under `Bondi`). `SMD` requires intrinsic SMD radii (`--cav-radii smd`).
- **Liquid-phase harmonic frequencies**: Closed-shell `RHF`/`RKS` `--task freq --solv <cpcm|iefpcm|pcm|smd>` is supported via analytical solvated gradients + central numerical Hessian (`H2O` `SMD(water)`: `n_imag = 0`, `MAE = 2.42 cm^-1` vs G16). Open-shell (`UHF`/`UKS`) liquid-phase `--task freq` remains cleanly rejected.
- **Gaussian v3 `.fchk` export (`--write-fchk`)**: Supported for `energy`, `grad`, `opt`, and `tddft` (both `6D/10F` and `5D/7F`, including `n_mo < n_ao` canonical orthogonalization, plus unrestricted `UHF`/`UKS`). Verified against G16 `.fchk` inside Multiwfn 3.8 (`H2O`, `C4H4S def2-TZVP`, `1_DNTT 6-311+G(d,p) n_mo=604/616`: `|ΔHOMO| <= 9.9e-6 eV`, `|ΔADCH| <= 4e-6 e`, `|ΔESP| <= 9e-5 kcal/mol`, `|ΔMPP| = 0.000000 Å`). Not supported on `--task freq`.

---

## 8. Memory & Resource Admission Bounds

- Direct SCF and streaming DFT grid admission bounds are controlled via `CALCHEM_MAX_MEMORY_BYTES` (default 8 GiB), `CALCHEM_MAX_ERI_BYTES` (default 4 GiB), `CALCHEM_MAX_FXC_BYTES`, and CUDA VRAM caps via `CALCHEM_MAX_GPU_MEM_MB`.
