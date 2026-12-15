# Changelog

All notable changes to **CalChem** are documented in this file.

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
