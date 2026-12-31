# Changelog

All notable changes to **CalChem** are documented in this file.

## [v0.10.2] - 2026-12-31

- **Single-`cicc` Multi-Arch CUDA Fatbin Build & Cloud Runner OOM Fix**: Collapsed 5 separate `compute_*` LLVM frontend passes in `crates/calchem-cuda/build.rs` into one `-gencode=arch=compute_80,code=[sm_80,sm_86,sm_89,sm_90,sm_120,compute_80]` plus `--threads 1` (4.2× faster, all 5 native SM cubins + PTX preserved, zero `__CUDA_ARCH__` divergence); set `ubuntu-24.04` Release build to `--jobs 1` with `12 GiB` swapfile and added Windows pagefile headroom step in `.github/workflows/release.yml`. (Advances from unpublished tag `v0.10.1` per immutable-tag policy.)

## [v0.10.1] - 2026-12-31

- **Release & CI Packaging Fixes**: Committed missing `docs/TUTORIAL.md` and `examples/` required by `release.yml` archive packaging; guarded headless `RI-UCCSD(T)` GPU fallback assertions on `calchem_cuda::is_cuda_available()`; serialized `CALCHEM_SCRATCH_DIR` cleanup in `test_dlpno_disk_streamed_b_ab_parity_and_cleanup`; switched `windows-2022` Release CUDA build to `--jobs 1` to avoid `nvcc/cicc` OOM. (Advances from unpublished tag `v0.10.0` per immutable-tag policy.)

## [v0.10.0] - 2026-12-30

> **Release scope**: Closes all 4 pre-release P0 blockers (`DLPNO-CCSD(T0)` `TightPNO --gpu` host OOM, `2C-X2C snso` heavy-element diagnostics & verification, redline R3/R2 cleanup, and full-chain `0.10.0` version/documentation sync). `PBC`, `2C-X2C`, and `SA-CASSCF MECI` are explicitly marked **Experimental / Preview**. `v1.0.0` is reserved for M5–M7 stability, performance parity, monolith decomposition, and SemVer API freeze.

- **[P0-1] Dynamic Memory-Budgeted `DLPNO-CCSD(T0)` PPL Batching & Disk-Streamed `b_ab_pno` (`crates/calchem-scf/src/dlpno/{domains.rs,lmp2.rs,ccsd.rs}`)**: Replaced hardcoded `let ppl_batch = 64usize;` with dynamic batching (`192 MiB` GPU / `384 MiB` CPU, respecting `CALCHEM_MAX_MEMORY_BYTES`) plus pre-iteration `CalcError::ResourceLimit` check. Added RAII disk-backed `BAbPnoStore` (`CALCHEM_SCRATCH_DIR` / `TEMP`, bit-exact `f64` positioned I/O) and bounded `<= 512 MiB` `raw_ab_strong` streaming, eliminating the `+8.60 GiB` `build_ccsd_prep` commit spike and OOM crash on 16 GB RAM hosts (`s66_benzene_dimer_pd` `PM` `18.85 → 11.06 GiB`, peak `WS` `5.14 GiB`, all 17 CCSD iters converged bit-exact; `s66_pyridine_dimer` peak `WS` `5.75 GiB`, all 20 CCSD iters converged bit-exact; `(T0)` exceeded a `4,200 s` cap due to `raw_pao_pao` recomputation — tracked for `M6`).
- **[P0-2] `2C-X2C snso` Positive-Definiteness & Conditioning Guard (`crates/calchem-int/src/x2c_2c.rs`)**: Added pre-`herm_inv_sqrt` diagonal positive-definiteness and condition-number diagnostics with actionable scientific error messages, and verified post-decoupling SNSO convergence on `AuH`, `TlH`, `HI`, and `I2` (`dzp-dkh`).
- **[P0-3] Redlines Hygiene Cleanup**: Removed 6 legacy tracked audit backup/rollback/runtime/artifact directories (`_core.pdb`, `source_snapshot.zip` ×2, `calchem_qc-0.2.0.tar.gz`), updated `.gitignore`, and replaced all hardcoded local drive paths (`R2-LOCAL-PATH = 0`).
- **[P0-4] Full-Chain `0.10.0` Sync & Honest Method Boundaries**: Synchronized all 14 workspace crates, `Cargo.toml`, `Cargo.lock`, `npm/`, `pypi/`, `CITATION.cff`, `docs/index.html`, `docs/manual.html`, and added `docs/INTERNATIONAL_BENCHMARKS_V0100.md` documenting verified M1–M4 metrics and honest Experimental/Preview limits.
- **Included M1–M4 Milestones**:
  - **M1**: `DF-RHF/RI-MP2`, GPU `UCCSD(T)`, GPU `GIAO NMR`, `EPR`, `L=3` 3c kernel, and `opv.qc_couplings.v1` pipeline.
  - **M2**: `SFX2C-1e` analytic gradient, `CASSCF`/`SA-CASSCF` CP-MCSCF Z-vector gradient, and `MECP` optimizer.
  - **M3/M3b**: Native closed-shell `DLPNO-MP2/CCSD/CCSD(T0)` with Foster–Boys/Pipek–Mezey localization, separated `/JK` and `/C` domains, `def2-TZVP/C` g-shells, and GPU acceleration.
  - **M4 (Experimental / Preview)**: Native Gaussian `PBC` (`RSGDF`/bands/DOS) and `2C-X2C`/`amfX2C` (`GHF`/`GKS`).

## [v0.9.0] - 2026-12-26

- **Single-Binary Dynamic CUDA & Cross-Platform Fix (M1/M5)**: Eliminated hard `libcudart`/`libcublas`/`libcusolver` runtime imports via dynamic driver loading (`DUMPBIN_BAD_IMPORTS = 0` on Windows `33.6 MB` binary, zero CUDA shared-lib hard deps via `ldd` on WSL2 Linux `35 MB` binary). Fixed missing `#include <cstring>` in `cuda_kernels.cu` caught by Linux GCC/CUDA 12.4 verification, verified RTX 5060 Ti PTX JIT (`gk=20, fb=0`) and 3-tier adaptive CPU fallback (`2.0e-13 Eh` parity).
- **Release Engineering**: All 14 crates, `Cargo.toml`, `Cargo.lock`, `npm/`, `pypi/`, and `CITATION.cff` aligned at `0.9.0`. Frozen Windows Release binary SHA256 `F17F6DE8A295B1683A1D4360A0E38ADE06529A76FDD24A83C07F1C6A87DF40B2` (`33,623,040` bytes, `DUMPBIN_BAD_IMPORTS = 0`); `cargo clippy --workspace --all-targets -- -D warnings` (`0 warnings, 0 errors`); `366 passed, 0 failed, 1 ignored` across `79` release suites; `12/12` `compute-sanitizer` (`memcheck`+`initcheck`) `0 errors`; clean-room E2E `24/24 PASS (0 P0–P3)`.
- **External Basis Sets, `g`-Shell (`L=4`), Transition-Metal ECP & GPU `RI-CCSD(T)` (M2)**: Added Gaussian `.gbs` and MolSSI BSE `.json` parser (`--basis-file`, `--aux-basis-file`), embedded `cc-pVDZ`, `cc-pVTZ`, `aug-cc-pVDZ` (and `-rifit`), spherical `g`-shell (`L=4`) integrals, expanded `def2-ECP`, and GPU-accelerated `RI-CCSD`/`RI-CCSD(T)` (`--method ccsd|ccsd(t)|uccsd|uccsd(t)`).
- **Multireference Engine — String-Based `FCI`, `CASSCF`/`SA-CASSCF` & `SC-NEVPT2` (M3)**: Added determinant-string `FCI`, state-specific and equal-weight state-averaged `CASSCF` (`--cas-electrons`, `--cas-orbitals`, `--sa-states`, `--cas-active-indices`), and multi-state `SC-NEVPT2` (`--method nevpt2`) matching ORCA `6.1.1` to `2.0e-7–4.0e-6 Eh` on `ethene`/`water` (`water (6,5)` `1.30s` GPU vs ORCA `31.99s`).
- **Relativity, EPR, Crystal Embedding & Conformers (M4)**: Added all-electron scalar relativistic `SFX2C-1e` (`--rel x2c`, `CH3Br/def2-SVP` matches PySCF `2.15.1` to `1.88e-7 Eh`), EPR `g`-tensor & hyperfine `A` tensor (`--task epr`, `C4H4S+` `gRMC -193.50` vs ORCA `-193.4 ppm`), CIF molecular crystal embedding (`--task crystal-embed --cif`), and conformer ensemble search (`--task conformers`).
- **Five-Engine International Standard Benchmark Suite (M5)**: Added portable, zero-hardcoded-path `benchmarks/international_suite/` (`GMTKN55` 10 reactions, `S66/S22` 8 dimers, `QUESTDB` 6 molecules, and same-host 8T cross-comparison vs `PySCF 2.15.1`, `ORCA 6.1.1`, `Gaussian 16`, and `REST 2026.1.1`) documented honestly in `docs/INTERNATIONAL_BENCHMARKS_V090.md`.

## [v0.8.0] - 2026-12-24

- **Analytic Hessians, Meta-GGA GPU xc_hess & Correlation Gradients (M1)**: Open-shell UKS/UHF analytic Hessian, streaming GPU meta-GGA xc_hess (PM6-L8BO r2SCAN-3c fine 1657.39 s, zero OOM, 20x single-batch fxc speedup), and RI-MP2/double-hybrid analytic nuclear gradients.
- **Magnetic/Optical Response & Vibronic Spectra (M2)**: GIAO NMR (CPU 2e), ECD/ORD, static polarizability/Raman (explicit CPU fallback when --rij --cosx omitted), and TVCF vibronic spectra/rates.
- **Excited States & Checkpointing (M3/M3b)**: GPU RI-ADC(2)/SOS-ADC(2) (PNA kernel launches 515,268 -> 3,838, post_scf 313.90 s -> 158.61 s), TDDFT-ris/TDA-ris (D18 TDA-ris 297.50 s, fb=0), SCF/CPKS/TDDFT checkpoint/resume, and Colab GPU benchmark script.
- **Reaction Paths, Multiscale QM/MM & BO-AIMD (M4)**: CI-NEB/NEB-TS, relaxed PES scan, electrostatic-embedding QM/MM, and BO-AIMD (compute-sanitizer 0 errors).
- **Standard Interop & 465-Atom Scaling (M5)**: MolSSI QCSchema JSON CLI (--qcschema), zero-dependency Python bridges (tools/calchem-ase/, tools/gmx_to_qmmm.py), 465-atom (3,907 AO) bounded streaming GPU runs (def2-jfit-f, 3.50/4.00 GiB VRAM, zero OOM), and unified v0.8.0 multi-arch fatbin (SHA256 D89FCA9713C15C038C7FFE9E12342EE6C9553B94A86F132A19B1B1836C4D5A2A).
- **Release Engineering**: All 14 crates, Cargo.toml, Cargo.lock, npm/, pypi/, and CITATION.cff aligned at 0.8.0; calchem-tddft ordered before calchem-prop for crates.io; 342 passed, 0 failed, 1 ignored across 79 release suites.

## [v0.7.0] - 2026-12-17

- **RI-MP2 / SCS-MP2, Double-Hybrids & Heavy-Element def2-ECP**: Frozen-core/full-core RI-MP2/SCS-MP2 (1_DNTT 15.55x GPU speedup), B2PLYP/wB2PLYP, and Se/Br/I/Sn/Ir/Pt def2-ECP verified against ORCA 6.1.1.
- **Excited-State Tooling**: T1/D1 excited gradients, root-tracking, SOMF SOC, Multiwfn NTO/hole-electron exports, cLR-PCM, Marcus V_DA, and cuBLAS/cuSOLVER 250-300 atom scaling.

## [v0.6.0] - 2026-12-14

- **Open-shell `UHF`/`UKS` TDA & Full LR-TDDFT (`M5`)**: Joint $(\alpha\text{-ov} \oplus \beta\text{-ov})$ Davidson solver with exact 2nd-order spin-polarized `xc_ad` $f_{\text{xc}}$ (`UksFxcKernel` CPU/GPU), Exact-4c / `RIJCOSX`, gas & LR-PCM/SMD solvation, spin-resolved transitions, and Casida/Ipatov $\langle S^2 \rangle$ diagnostics (`1_DNTT+` polaron $D_1 = 0.8474$ vs G16 $0.8464$ eV, `103.9 s` GPU / `191.9 s` CPU vs `324.0 s` G16 8T).
- **Furche–Ahlrichs Closed-Shell TD-DFT Analytical Nuclear Gradients & `S1`/Root Optimization (`M4`)**: Stack-allocated 3-jet forward AD (`xc_ad`), preconditioned Z-vector solver, quadratic LR-PCM/SMD nuclear gradients, and `--task grad|opt --root <N>` DLC excited-state optimization (`1_DNTT` SMD Stokes shift verified).
- **Gaussian v3 `.fchk` Export, Tensor-Free `UFF` PCM Radii, & Liquid-Phase Frequencies (`M3`)**: `--write-fchk` verified in Multiwfn 3.8 (`|\Delta\text{HOMO}| \le 9.9\times 10^{-6}` eV, `|\Delta\text{ESP}| \le 9\times 10^{-5}` kcal/mol), `UFF (alpha=1.10)` default PCM radii, and closed-shell `--task freq --solv`.
- **CPU & Multi-Arch CUDA GPU Scaling (`M1`–`M2d`)**: Diffuse-safe spherical AutoAux RI-J, GPU-resident `V_xc`/`F_xc` & 64×64 `RIJCOSX` GEMM, auto-FP32/FP64 RI-J 3c streaming, and 183-atom `D18` `B3LYP/6-31G(d) Fine` SCF (`327.4 s` GPU / `489.3 s` CPU).
- **Multi-Platform Automated Distribution**: Synchronized GitHub Releases, crates.io (14 crates), npm (`@yangdw2024/calchem`), PyPI (`calchem-qc` CLI wrapper), Gitee, and GitLab CI/release pipelines.

## [v0.5.0]

- Initial / latest documented release of **CalChem**: Unified quantum chemistry workstation: native Rust engine + Gaussian/ORCA/PySCF adapters
- Deployed interactive project portal at https://yangdw2024.github.io/CalChem/
- Standardized CI verification, redlines audit compliance, and OSS governance files.
