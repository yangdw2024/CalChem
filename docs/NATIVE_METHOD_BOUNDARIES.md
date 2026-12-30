# Native Scientific Method Boundaries — `v0.10.0`

This document records the exact verified scope, approximations, defaults, and known limitations of the native pure Rust (+ single-binary dynamic CUDA) CalChem engine in `v0.10.0`.

> For `v0.10.0` M1–M4 highlights, strict CPU 8T vs GPU 8T tables, and Experimental/Preview boundaries, see [`docs/INTERNATIONAL_BENCHMARKS_V0100.md`](INTERNATIONAL_BENCHMARKS_V0100.md). For prior `v0.9.0` five-engine tables (`GMTKN55`, `S66/S22`, `QUESTDB`), see [`docs/INTERNATIONAL_BENCHMARKS_V090.md`](INTERNATIONAL_BENCHMARKS_V090.md).

---

## 0. `v0.10.0` Experimental / Preview Boundaries (Honest Disclosure)

- **`DLPNO-CCSD(T0)` (`v0.10.0` P0-1 disk-streamed `b_ab_pno`)**: Dynamic memory-budgeted PPL batching (`192 MiB` GPU / `384 MiB` CPU ceiling, honoring `CALCHEM_MAX_MEMORY_BYTES`) plus RAII disk-backed `BAbPnoStore` (`CALCHEM_SCRATCH_DIR` / `TEMP`, bit-exact `f64` positioned reads) eliminates the `+8.60 GiB` `build_ccsd_prep` commit spike and OOM crash on 16 GB RAM hosts (`s66_benzene_dimer_pd_gpu_AB` `build_ccsd_prep` `PM` drops from `18,848.6 MiB` → `11,060.0 MiB`, peak `WS` `5,135.8 MiB`, all 17 CCSD iters converge bit-exact to CPU 8T `-1.9273745114 Eh`; `s66_pyridine_dimer_gpu_AB` peak `WS` `5,753.6 MiB`, all 20 CCSD iters converge bit-exact to `-1.9864946099 Eh`). **Known `v0.10.0` performance caveat**: with `raw_pao_pao` cache disabled on GPU (`256 MiB` cap), `(T0)` recomputation + disk streaming made both `TightPNO --gpu` dimers exceed a `4,200 s` wall-clock cap (tracked for `M6` optimization). Pure CPU 8T outperforms ORCA on medium systems; GPU speedup is currently `1.10×–1.21×` on 24–36 atoms, and `TightPNO` retains `~-0.30 kcal/mol` residual on π-π dimers.
- **`PBC` (`RSGDF` / Bands / DOS) — Experimental / Preview**: Supports periodic single-point energies, band structures, and DOS for insulators/molecular crystals. **No periodic analytic gradients, stress tensor, or `HSE06` yet.** Pure CPU 8T is currently `1.5×–10.5×` slower than PySCF 8T; `--gpu` is primarily beneficial on multi-k-point molecular crystals (e.g., naphthalene `2×2×1` `2.83×`).
- **`2C-X2C` / `amfX2C` (`GHF` / `GKS`) — Experimental / Preview**: `1e` scalar/spin-orbit matches PySCF and runs `~4.7×` faster; post-decoupling `SNSO` converges cleanly on `HI`, `I2`, `AuH`, and `TlH` (`dzp-dkh`) with pre-`herm_inv_sqrt` positive-definiteness/conditioning guards. `amfX2C` 2e atomic mean-field screening is currently slow (`HI` ~`126 s`) and heavy-element PBE grids show `mEh`-level residuals.
- **`SA-CASSCF MECI` / `MECP` / `SFX2C-1e` UKS Gradient**: Hetero-spin small-molecule MECP is verified; same-spin `SA-CASSCF` conical intersections lack analytic NACV, and `MECP` lacks `--root-track` (dense-state crossings may oscillate). `SFX2C-1e` UKS analytic gradients retain a `~6e-5 Eh/Bohr` residual (`ch2br_uks`).

---

## 1. Architecture & Packaging

- CalChem is a 14-crate pure Rust workspace (`calchem-cli` native executable, all 14 crates + root `Cargo.toml` + `Cargo.lock` + `npm/package.json` + `pypi/pyproject.toml` + `pypi/calchem_qc/__init__.py` + `CITATION.cff` aligned at `0.10.0`) with **single-binary dynamic CUDA loading** (`sm_80;sm_86;sm_89;sm_90;sm_120` + PTX fallback; **zero** hard `libcudart`/`libcublas`/`libcusolver` runtime imports on Windows and Linux) and zero-dependency CLI wrappers (`@yangdw2024/calchem@0.10.0` in `npm/`, `calchem-qc==0.10.0` in `pypi/`).
- Standard **MolSSI `QCSchema` JSON CLI mode** (`--qcschema <input.json>`): accepts `qcschema_input` v1 (`energy | gradient | hessian`) and emits `qcschema_output` v1 with `provenance.creator = "CalChem"`, paired with zero-dependency Python bridges in `tools/calchem-ase/` (ASE `CalChemCalculator`) and `tools/gmx_to_qmmm.py`.
- Frozen `v0.9.0` Windows Release binary: `target/release/calchem_cli.exe` (`33,623,040` bytes, SHA256 `F17F6DE8A295B1683A1D4360A0E38ADE06529A76FDD24A83C07F1C6A87DF40B2`, `DUMPBIN_BAD_IMPORTS = 0`, `NewerThanExeCount = 0`). WSL2 Linux dynamic CUDA12 binary: `35 MB`, SHA256 `0e7b8297942ef664cfe65d4403181fdf06047c32a91c89c8c8c759a3dd4e2cc4`, zero hard CUDA `.so` deps (`ldd`), `gk=20, fb=0`.

### `v0.9.0` New Verified Capabilities & Honest Boundaries (`M1`–`M5`)

- **Dynamic CUDA 3-Tier Adaptive Loading (`M1`)**: Automatically selects CUDA driver + kernels (`CALCHEM_REQUIRE_CUDA=1` enforces `fb=0`), driver-only `nvcuda.dll`/`libcuda.so.1` without Toolkit DLLs, or graceful CPU fallback when no GPU is visible.
- **External Basis Sets, `g`-Shell (`L=4`), & `RI-CCSD(T)` (`M2`)**: Supports `--basis-file` / `--aux-basis-file` (`.gbs` & MolSSI BSE `.json`), embedded `cc-pVDZ`/`cc-pVTZ`/`aug-cc-pVDZ` (`-rifit`), spherical `g`-shell integrals, and `--method ccsd|ccsd(t)|uccsd|uccsd(t)`.
  - *Honest boundary*: Closed-shell `RCCSD(T)/cc-pVTZ --gpu` completes `CH3CN`/`Propyne`/`Allene` in `22–39 s` and `C4H4S` in `339 s` (`fb=0`, where ORCA/PySCF timed out at `360 s`); open-shell `UCCSD(T)/cc-pVTZ` remains substantially slower (`TS_H_N2O` timed out at `240 s` vs PySCF `117 s`). Analytic gradients/Hessians and solvation for `CCSD(T)` are cleanly rejected pre-SCF.
- **Multireference `FCI` / `CASSCF` / `SA-CASSCF` / `SC-NEVPT2` (`M3`)**: Determinant-string `FCI`, state-specific & equal-weight `SA-CASSCF`, and multi-state `SC-NEVPT2` (`--method casscf|nevpt2`). Verified to `2.0e-7–4.0e-6 Eh` against ORCA `6.1.1` on `ethene (2,2)` and `water (6,5)`.
  - *Honest boundary*: Implicit solvation (`--solv`) and analytic nuclear gradients are not yet supported for `CASSCF`/`SC-NEVPT2` and are rejected pre-SCF.
- **`SFX2C-1e`, `EPR`, `CIF` Crystal Embedding & Conformers (`M4`)**:
  - `--rel x2c` (`SFX2C-1e`): matches PySCF `2.15.1` `.sfx2c1e()` to **`1.88e-7 Eh`** on `CH3Br/def2-SVP`. Single-point and property tasks only; analytic `SFX2C-1e` nuclear gradients are cleanly rejected pre-SCF. All-electron iodine (`I`, `Z=53`) requires supplying an all-electron basis via `--basis-file` (`cc-pVDZ` omits `I`).
  - `--task epr`: computes `g`-tensor (`gRMC`, `gGC`, `OZ-SOC`) and hyperfine `A` tensors. On `C4H4S+` `UB3LYP/def2-SVP`, `gRMC = -193.50 ppm` vs ORCA `-193.4 ppm` and `g_iso = 2.008899` vs `2.008525` (`107.2 s` GPU vs ORCA `30.1 s` — honest speed gap).
  - `--task crystal-embed --cif <file.cif>` & `--task conformers`: verified end-to-end.
- **Magnetic Response (`GIAO NMR`) & `RI-MP2` `DF-RHF` Gaps**: `Caffeine GIAO NMR` runs at `169.1 s` GPU (`gk=31, fb=0`) vs G16 `36.5 s` / ORCA `59.0 s` / PySCF `113.4 s` (2e GIAO integrals remain CPU-heavy). On `S66/S22` `cc-pVTZ`, `--direct` `RHF + RI-MP2` is slower than `PySCF`'s fused `DF-RHF + MP2`. Periodic boundary conditions (PBC solids) and two-component spin-orbit `X2C` are out of scope.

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
- **Memory & VRAM admission bounds**: `CALCHEM_MAX_MEMORY_BYTES` (default 8 GiB), `CALCHEM_MAX_ERI_BYTES` (default 4 GiB), `CALCHEM_MAX_FXC_BYTES`, `CALCHEM_MAX_DIIS_RAM_BYTES` (default 64 MB, automatic `DiskDiisStore` spill), and `CALCHEM_MAX_GPU_MEM_MB`.

---

## 5. `v0.8.0` Verified Highlights & Honest Deferred Boundaries (`M1`–`M5`)

- **Excited States (`RI-ADC(2)` / `SOS-ADC(2)`, `TDDFT-ris` / `TDA-ris`)**:
  - Added `RI-ADC(2)` / `SOS-ADC(2)` (rayon-parallelized doubles scaling/norm in `adc2.rs`) and `TDDFT-ris` / `TDA-ris` with SCF/CPKS/TDDFT checkpoint/resume and overlap-based root tracking.
  - **`M_11^(2,C)` term deferred**: reverted pending canonical external `RI-ADC(2)` reference (local `ORCA 6.1.1` lacks canonical `RI-ADC(2)` and local Python lacks `pyscf`).
  - Verified M3/M4 GPU baselines: `PNA` `RI-ADC(2)` `160.38 s` (`scf=1.76 s`, `post_scf=158.61 s`, `gk=3838`, `fb=0`); `D18` `TDA-ris` `297.50 s` (`scf=132.54 s`, `post_scf=164.96 s`, `gk=3240`, `fb=0`).
  - Honest compute limits: `1_DNTT` `RI-ADC(2)` hits 300 s timeout; `D18` `LR-ris` hits 360 s timeout at `6.5–6.7 GiB` VRAM; `polar --gpu` gracefully falls back to CPU when `--rij --cosx` are omitted; GIAO 2e integrals remain CPU-only.
- **465-Atom Consumer GPU Scaling (`opv_ptq10_d18_465.xyz`, `3,907 AO`, `1,856 shells`, `SHA256=07211A99...3F3B`)**:
  - Built on Ryzen 7 9700X (16 GB RAM) + RTX 5060 Ti 8 GB (`sm_120`).
  - `auto-jfit` requires a `20.43 GB` (`20,433,936,984` bytes) RI-J metric workspace and is cleanly rejected before SCF under the 8 GB budget.
  - Switching to `--aux-basis def2-jfit-f` passes admission and runs with bounded streaming memory and **zero OOM**:
    - `PBE/6-31G(d) Fine --rij --aux-basis def2-jfit-f --gpu`: `peak_vram = 3,580 MiB (3.50 GiB)`, `peak_ram = 3,979.8 MB (3.89 GiB)` (`TIMEOUT` at `600 s` wall cap — compute-bound, not memory-bound).
    - `B3LYP/6-31G(d) Fine --rijcosx --aux-basis def2-jfit-f --gpu`: `peak_vram = 4,094 MiB (4.00 GiB)`, `peak_ram = 5,919.8 MB (5.78 GiB)` (`TIMEOUT` at `900 s` wall cap — compute-bound, not memory-bound).
- **QCSchema CLI & Ecosystem Bridges (`M5a`)**:
  - `--qcschema <input.json>` (`crates/calchem-cli/src/qcschema.rs`) validates `schema_name == "qcschema_input"` and `schema_version == 1`, supports `energy | gradient | hessian`, and emits `qcschema_output` v1 (`provenance.creator = "CalChem"`).
  - Zero-dependency pure-Python bridges: `tools/calchem-ase/` (`CalChemCalculator` with stdlib fallback) and `tools/gmx_to_qmmm.py` (neutral-group cutoff & Link-Atom annotation for `--point-charges`).
