# Native Scientific Method Boundaries — `v0.7.0`

This document records the exact verified scope, approximations, defaults, and known limitations of the native pure Rust (+ optional multi-architecture CUDA) CalChem engine in `v0.7.0`.

---

## 1. Architecture & Packaging

- CalChem is a 14-crate pure Rust workspace (`calchem-cli` native executable, all 14 crates + root `Cargo.toml` + `Cargo.lock` + `CITATION.cff` aligned at `0.7.0`) with optional multi-architecture CUDA acceleration (`calchem-cuda`: `sm_80;sm_86;sm_89;sm_90;sm_120` + PTX fallback) and a strict fail-fast zero-Python Node.js CLI wrapper (`@yangdw2024/calchem@0.7.0` in `npm/`).
- CalChem ships strictly as a native binary (`calchem_cli`) with no Python extension bindings or PyPI distribution.
- Frozen `v0.7.0` Windows Release binary: `target/release/calchem_cli.exe` (`54,931,456` bytes, SHA256 `07730AC27799F95BE14AB98E1FCB342374504873DDE22761B21F3FD9AE655B98`, `NewerThanExeCount = 0`).

---

## 2. Electronic Structure Methods, Correlation, Basis Sets & Heavy Elements

- **Supported SCF references**: Gas-phase and SCRF `RHF`, `UHF`, `RKS`, `UKS`, with atomic-block SAD initial guess, drift-bounded incremental $\Delta P$ Fock construction, and disk-spilled DIIS (`DiskDiisStore`).
- **Supported DFT functionals (`XcFunctional`)**: `SVWN5`, `BLYP`, `PBE`, `B3LYP`, `B3LYP5`, `PBE0`, `CAM-B3LYP`, `wB97X`, `wB97X-D`, `r2SCAN`, `M06-2X`, `TPSS`, `TPSSh`, and double-hybrids **`B2PLYP`** (`53% EXX + 47% B88 + 73% LYP + 27% PT2`, supports `--disp d3bj|d4`) and **`wB2PLYP`** (`α=0.53, β=0.47, ω=0.30, 27% PT2`).
- **RI-MP2 / SCS-MP2 (`v0.7.0-M5`)**:
  - Closed-shell (`--method rmp2`) and open-shell (`--method ump2`) `RI-MP2` and Grimme `SCS-MP2` (`--scs-mp2`, $c_{\text{OS}}=6/5, c_{\text{SS}}=1/3$) using spherical `5D/7F` metric projection (`def2-SVP-RIFIT` / `def2-TZVP-RIFIT`), Frozen-Core by default (`--full-core` optional), and occupied-blocked streaming with cuBLAS GPU GEMM + clean CPU fallback.
  - Analytical gradients, geometry optimization, harmonic frequencies, TD-DFT, and continuum solvation for MP2 and double-hybrid DFT are **cleanly rejected before SCF** (`exit 1`).
  - Verified against same-host ORCA 6.1.1 `8T`: `H2O`, `CH3CN`, `C4H4S`, `CH3·` (`UMP2`), `Benzene` monomer/dimer match to **`<= 2e-7 Eh`**, with `Benzene dimer` π-π interaction energy `-4.3839` vs `-4.3840 kcal/mol` (`Δ = +0.0001 kcal/mol`). Under matched `NORI` (exact 4-center Coulomb), `H2O B2PLYP-D3BJ` matches to `+0.01511 kcal/mol`, `H2O wB2PLYP` to `+0.01284 kcal/mol`, and `CH3CN B2PLYP-D3BJ` to `+0.01318 kcal/mol`. (When ORCA enables `def2/J` RI-J by default, the `def2/J` fitting error adds `~0.06–0.35 kcal/mol` relative to exact 4-center Coulomb.)
- **Heavy-element `def2-ECP` & basis sets (`v0.7.0-M5`)**:
  - Embedded MolSSI BSE sets: `sto-3g`, `6-31g`, `6-31g(d)`, `6-31g(d,p)`, `6-31+g(d,p)`, `6-311g(d,p)`, `6-311+g(d,p)`, `def2-svp`, `def2-svpd`, `def2-tzvp`, `lanl2dz`, `lanl2dzdp`, `def2-universal-jfit`, `def2-svp-rifit`, `def2-tzvp-rifit`.
  - `Se`, `Br`, `I`, `Sn`, `Ir`, `Pt` (`def2-ECP` for `I`, `Sn`, `Ir`, `Pt`) added to `def2-svp`, `def2-svpd`, `def2-tzvp`, and `def2-universal-jfit`.
  - Verified against ORCA 6.1.1 `NORI` `8T` (`B3LYP5/def2-SVP`): `CH3Br` (`ΔE = -0.00051 kcal/mol`, `max|Δg| = 4.56e-5 Eh/Bohr`), `CH3I` (`ΔE = +0.00016 kcal/mol`, `max|Δg| = 5.21e-5 Eh/Bohr`), `C4H4Se` (`ΔE = +0.00014 kcal/mol`, `max|Δg| = 2.74e-5 Eh/Bohr`), and `[Pt(NH3)2Cl2]` (`ΔE = -0.00166 kcal/mol`, `max|Δg| = 8.17e-5 Eh/Bohr`).
- **Open-shell `VWN_RPA` vs `VWN3` / `VWN5` boundary**:
  - `B3LYP` uses canonical Gaussian `VWN_RPA`; `B3LYP5` uses `VWN5` (matching ORCA 6.1.1's `B3LYP`). Closed-shell `RB3LYP` cancels identically vs Gaussian 16; open-shell `UB3LYP` differs from G16 by `~0.14 kcal/mol` on small radicals (`CH3·`) and `0.004–0.020 eV` on open-shell TD-DFT excitations.

---

## 3. Excited States, SOC, `cLR-PCM`, Multiwfn NTO/Hole-Electron & Charge Transfer (`M4`–`M5`)

- **Closed-shell & open-shell TD-DFT**: Supports TDA and Full-LR (RPA) for `singlet`/`triplet`/`both` (`RHF`/`RKS`) and joint $(\alpha \oplus \beta)$ spin-orbital manifold (`UHF`/`UKS`), plus excited-state analytical gradients/DLC optimization (`S1`, `T1`, `D1`), overlap-based root-tracking (`--root-track`), SOMF spin-orbit coupling (`--soc`), Marcus electronic coupling (`--task coupling --frag-split <N> --cp`), and Multiwfn-compatible NTO `.fchk` + `.log` + hole-electron analysis (`--write-nto-fchk`, `--write-g16-log`, `--hole-electron`).
- **State-specific `cLR-PCM` (`--solv-clr` / `--clr`) verified boundaries**:
  - **`CH2O S3` high-lying diffuse state**: `+0.0293 eV` deviation vs Gaussian 16 `CorrectedLR` (known sensitivity to diffuse-tail cavity/density discretization).
  - **`p-nitroaniline (PNA) S1`** (`B3LYP/6-31G(d)`, PCM Water): G16 `CorrectedLR = 3.7100 eV` (`LR = 3.6798 eV`, `f = 0.4127`) vs CalChem `cLR = 3.7435 eV` (`gs_field = 3.7720 eV`), **`+0.0335 eV`** (due to SwiG vs GePol cavity/reaction-field discretization on strongly charge-transfer states).
- **`CH2O S1` Multiwfn 3.8 (`18->1`) parity**: Multiwfn `Sr = 0.50438 a.u.`, `D = 0.381 Å`, `H = 1.179 Å`, `t = -0.464 Å` vs CalChem `Sr = 0.50682`, `D = 0.3767 Å`, `H = 1.1836 Å`, `t = -0.4716 Å`.
- **Heavy-atom `CH3I` SOMF `SOC` (`B3LYP5/def2-SVP`, `nstates=3`)**: Cleanly completes end-to-end (`S0-T1 RSS = 14.6173 cm^-1`, `S1-T1 = 0.0135 cm^-1`, `S2-T1 = 19.5374 cm^-1`).

---

## 4. DFT Quadrature, Dispersion, `RIJCOSX` & CUDA GPU Scope

- **DFT grids**: Stratmann–Scuseria–Frisch (`SSF`, `a = 0.64`) with pruned `(99, 590)` `UltraFine` grids and automatic `Fine` expansion for diffuse shells.
- **Dispersion**: Two-body Grimme `D3(BJ)` / `D3(0)` (`--disp d3bj|d3zero`) and `D4` (`--disp d4`).
- **CUDA GPU acceleration (`--gpu`)**: Multi-architecture fatbin (`sm_80/86/89/90/120` + PTX) covers Direct-4c Fock (`L <= 3` F-shells), auto-FP32/FP64 RI-J 3c streaming, GPU-resident `RIJCOSX`, GPU cuBLAS/cuSOLVER linalg, GPU `Vxc`/`Fxc`, fused `S1`/excited-state gradients, and `RI-MP2` cuBLAS GEMM contractions (36-atom `1_DNTT` `RI-MP2/def2-SVP --gpu`: `25.56 s`, `1,599` kernels, `0` fallbacks).
- **Memory & VRAM admission bounds**: `CALCHEM_MAX_MEMORY_BYTES` (default 8 GiB), `CALCHEM_MAX_ERI_BYTES` (default 4 GiB), `CALCHEM_MAX_FXC_BYTES`, and `CALCHEM_MAX_GPU_MEM_MB`.
