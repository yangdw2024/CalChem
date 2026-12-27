# Changelog

All notable changes to **CalChem** are documented in this file.

## [v0.9.0] - 2026-12-26

- **Single-Binary Dynamic CUDA & Cross-Platform Fix (M1/M5)**: Eliminated hard `libcudart`/`libcublas`/`libcusolver` runtime imports via dynamic driver loading (`DUMPBIN_BAD_IMPORTS = 0` on Windows `33.6 MB` binary, zero CUDA shared-lib hard deps via `ldd` on WSL2 Linux `35 MB` binary). Fixed missing `#include <cstring>` in `cuda_kernels.cu` caught by Linux GCC/CUDA 12.4 verification, verified RTX 5060 Ti PTX JIT (`gk=20, fb=0`) and 3-tier adaptive CPU fallback (`2.0e-13 Eh` parity).
- **Release Engineering**: All 14 crates, `Cargo.toml`, `Cargo.lock`, `npm/`, `pypi/`, and `CITATION.cff` aligned at `0.9.0`. Frozen Windows Release binary SHA256 `145727702A4387C54B39BAB21203F582D2288A6434981873FA9DAEB2F3ABD7EC` (`33,624,064` bytes, `NewerThanExeCount = 0`); `366 passed, 0 failed, 1 ignored` across `79` release suites; `12/12` `compute-sanitizer` (`memcheck`+`initcheck`) `0 errors`; clean-room E2E `24/24 PASS (0 P0–P3)`.
- **External Basis Sets, `g`-Shell (`L=4`), Transition-Metal ECP & GPU `RI-CCSD(T)` (M2)**: Added Gaussian `.gbs` and MolSSI BSE `.json` parser (`--basis-file`, `--aux-basis-file`), embedded `cc-pVDZ`, `cc-pVTZ`, `aug-cc-pVDZ` (and `-rifit`), spherical `g`-shell (`L=4`) integrals, expanded `def2-ECP`, and GPU-accelerated `RI-CCSD`/`RI-CCSD(T)` (`--method ccsd|ccsd(t)|uccsd|uccsd(t)`).
- **Multireference Engine — String-Based `FCI`, `CASSCF`/`SA-CASSCF` & `SC-NEVPT2` (M3)**: Added determinant-string `FCI`, state-specific and equal-weight state-averaged `CASSCF` (`--cas-electrons`, `--cas-orbitals`, `--sa-states`, `--cas-active-indices`), and multi-state `SC-NEVPT2` (`--method nevpt2`) matching ORCA `6.1.1` to `2.0e-7–4.0e-6 Eh` on `ethene`/`water` (`water (6,5)` `1.30s` GPU vs ORCA `31.99s`).
- **Relativity, EPR, Crystal Embedding & Conformers (M4)**: Added all-electron scalar relativistic `SFX2C-1e` (`--rel x2c`, `CH3Br/def2-SVP` matches PySCF `2.15.1` to `1.88e-7 Eh`), EPR `g`-tensor & hyperfine `A` tensor (`--task epr`, `C4H4S+` `gRMC -193.50` vs ORCA `-193.4 ppm`), CIF molecular crystal embedding (`--task crystal-embed --cif`), and conformer ensemble search (`--task conformers`).
- **Five-Engine International Standard Benchmark Suite (M5)**: Added portable, zero-hardcoded-path `benchmarks/international_suite/` (`GMTKN55` 10 reactions, `S66/S22` 8 dimers, `QUESTDB` 6 molecules, and same-host 8T cross-comparison vs `PySCF 2.15.1`, `ORCA 6.1.1`, `Gaussian 16`, and `REST 2026.1.1`) documented honestly in `docs/INTERNATIONAL_BENCHMARKS_V090.md`.
- **Release Engineering**: All 14 crates, `Cargo.toml`, `Cargo.lock`, `npm/`, `pypi/`, and `CITATION.cff` aligned at `0.9.0`. Frozen Windows Release binary SHA256 `445FCFF7698E2BD863D00B35E9E4140E45DFB44FBFAE3703A5C710FA9B2D3A55` (`33,624,576` bytes, `NewerThanExeCount = 0`).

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
