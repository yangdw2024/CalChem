<div align="center">

# ⚛️ CalChem (`v0.10.0`)

**Memory-Safe Pure-Rust + Dynamic-CUDA Quantum Chemistry Engine — Zero-Config Install, One-Flag Presets, and Turnkey WaveCraft / Multiwfn Interoperability**

[![CI](https://github.com/yangdw2024/CalChem/actions/workflows/ci.yml/badge.svg)](https://github.com/yangdw2024/CalChem/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/yangdw2024/CalChem?color=0ea5e9&label=Release)](https://github.com/yangdw2024/CalChem/releases)
[![PyPI](https://img.shields.io/pypi/v/calchem-qc?color=2563eb&label=PyPI%20calchem-qc)](https://pypi.org/project/calchem-qc/)
[![npm](https://img.shields.io/npm/v/@yangdw2024/calchem?color=dc2626&label=npm%20%40yangdw2024%2Fcalchem)](https://www.npmjs.com/package/@yangdw2024/calchem)
[![Crates.io](https://img.shields.io/crates/v/calchem-cli?color=d97706&label=crates.io)](https://crates.io/crates/calchem-cli)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24931948.svg)](https://doi.org/10.5281/zenodo.24931948)
[![License](https://img.shields.io/badge/License-Apache_2.0-10b981.svg)](./LICENSE)

[**English Manual**](./README.md) · [**简体中文说明书**](./README_ZH.md) · [**Interactive Online Manual & Command Builder**](https://yangdw2024.github.io/CalChem/manual.html) · [**Hands-On Tutorial (中文)**](./docs/TUTORIAL.md) · [**Turnkey Examples (`examples/`)**](./examples/README.md) · [**Web Portal**](https://yangdw2024.github.io/CalChem/)

</div>

---

## 1. What Is CalChem?

**CalChem** is an Apache-2.0 licensed, zero-Fortran/C++ electronic structure workstation written natively in **Rust** (14 modular workspace crates) with **runtime-resolved NVIDIA CUDA** acceleration.

Unlike legacy quantum chemistry packages that require multi-gigabyte runtime environments, rigid route-card syntax, or external format converters:
- **Single-Binary CPU + Dynamic CUDA Portability**: Windows and Linux binaries embed GPU fatbins and resolve `nvcuda.dll` / `libcuda.so.1` dynamically at runtime — zero `libcudart`/`libcublas` linker errors on CPU-only laptops, and instant GPU acceleration (`--gpu`) on NVIDIA workstations.
- **Zero-File Onboarding & One-Flag Presets**: Verify your machine in `<30 ms` with `calchem doctor`, run a built-in water calculation with `calchem demo`, and launch production calculations directly on `.xyz` files using `--preset standard`.
- **Direct WaveCraft / Multiwfn / MolNova Figure Export**: Export Gaussian v3 `.fchk` wavefunctions (`--write-fchk`), Natural Transition Orbitals (`--write-nto-fchk`), Gaussian-compatible TD-DFT spectra (`--write-g16-log`), and optimized `.xyz` structures (`--write-xyz`) in a single command.

---

## 2. 30-Second Quick Start (4 Zero-Friction Channels)

### Option A: Python `pip` (Recommended — auto-downloads & SHA-256 verifies binary)

```bash
pip install -U calchem-qc

# 1. Probe CPU threads, NVIDIA CUDA VRAM & run a <30 ms live H2O self-test
calchem doctor

# 2. Run a built-in Water (H2O) DFT calculation with zero input files!
calchem demo
```

### Option B: Node.js `npx` (Zero global install)

```bash
npx @yangdw2024/calchem doctor
npx @yangdw2024/calchem demo
```

### Option C: Portable Prebuilt Archives (GitHub Releases — No Python/Node/Rust needed)

Download the archive for your OS from [**GitHub Releases**](https://github.com/yangdw2024/CalChem/releases):
- **Windows x64**: `calchem_cli-windows-x86_64.zip` (Universal CPU + Dynamic CUDA)
- **Linux x64**: `calchem_cli-linux-x86_64.tar.gz` (Universal CPU + Dynamic CUDA)
- **macOS Apple Silicon**: `calchem_cli-macos-arm64-cpu.tar.gz`

Extract and run `examples/run_quickstart.bat` (Windows) or `bash examples/run_quickstart.sh` (Linux/macOS), or run directly:

```bash
./calchem_cli doctor
./calchem_cli examples/01_water.xyz --preset standard
```

### Option D: Build / Install from Source (`cargo`)

```bash
cargo install --git https://github.com/yangdw2024/CalChem calchem-cli
```

> **Mainland China / Proxy Mirror Tip**: If first-run GitHub Release auto-download in `pip`/`npx` is slow, set `CALCHEM_RELEASE_BASE_URL="https://ghfast.top/https://github.com/yangdw2024/CalChem/releases/download"` (or point `CALCHEM_BIN` to an extracted `calchem_cli` binary).

---

## 3. Five One-Flag Scientific Presets (`--preset` / `-p`)

Generate 5 ready-to-run sample `.xyz` molecules anywhere with `calchem init-examples ./examples`, then pick a preset (`calchem presets`):

| Preset | Expanded Method, Basis, Grid & Integral Engine | Recommended Use Cases | Example |
| --- | --- | --- | --- |
| `fast` | `r2SCAN-3c` (`def2-mTZVPP` + `def2-mTZVPP/J` RI-J + built-in D4 + gCP, 5D spherical) | Rapid 3D pre-optimization, conformer ensembles, quick screening | `calchem mol.xyz -p fast --task opt --write-xyz preopt.xyz` |
| **`standard`** ⭐ | `B3LYP-D3(BJ) / def2-SVP` + `RIJCOSX` + 5D spherical + `fine` grid | **Daily workhorse**: geometry opt, IR/Raman freq, TD-DFT, NMR, EPR, charges | `calchem mol.xyz -p standard --task opt --write-xyz opt.xyz` |
| `accurate` | `B3LYP-D3(BJ) / def2-TZVP` + `RIJCOSX` + 5D spherical + `ultrafine` grid | Publication single-point energies, reaction barriers, UV-Vis spectra, OPV $\lambda$ | `calchem opt.xyz -p accurate` |
| **`multiwfn`** 🎨 | `B3LYP-D3(BJ) / 6-31G(d,p)` + **6D Cartesian** + Exact 4-center Direct SCF | **1:1 Gaussian 16 / WaveCraft / Multiwfn parity** for HOMO/LUMO, ESP & IGMH | `calchem mol.xyz -p multiwfn --write-fchk mol.fchk` |
| `gold` | `RI-CCSD(T) / cc-pVTZ` + `DF-SCF` + 5D spherical (frozen-core) | Coupled-cluster benchmark single-point energetics | `calchem opt.xyz -p gold` |

- **Override any parameter cleanly**: Explicit flags always win (e.g. `calchem mol.xyz -p standard --xc wb97x-d --gpu`).
- **Automatic open-shell promotion**: Passing `--mult 2` (doublet radical) or `--mult 3` (triplet) without `--method` automatically promotes `RKS -> UKS` and `RI-RCCSD(T) -> RI-UCCSD(T)`.

---

## 4. 12-Task Copy-Paste Cookbook

```bash
# 0. Unpack 5 sample molecules (water, formaldehyde, CH3 radical, thiophene, water dimer)
calchem init-examples ./examples

# 1. Single-point energy + HOMO/LUMO gap (eV) + Gaussian v3 .fchk export
calchem examples/01_water.xyz --preset multiwfn --write-fchk water.fchk

# 2. Geometry optimization + save optimized Cartesian .xyz
calchem examples/04_thiophene.xyz --task opt --preset standard --write-xyz thiophene_opt.xyz

# 3. Analytic CPKS Hessian vibrational frequencies, IR (+ optional --raman) & Gibbs G(298.15 K)
calchem thiophene_opt.xyz --task freq --preset standard

# 4. TD-DFT UV-Vis excited states + Hole-Electron indices + NTO .fchk + Gaussian 16 .log
calchem examples/02_formaldehyde.xyz --task tddft --preset standard --nstates 5 \
  --hole-electron --write-nto-fchk h2co_s1_nto.fchk --write-g16-log h2co_td.log

# 5. Implicit continuum solvation (IEF-PCM / C-PCM / SMD + state-specific cLR-PCM)
calchem thiophene_opt.xyz --preset standard --solv smd --solvent chloroform

# 6. Open-shell radical EPR g-tensor & hyperfine A-tensors (auto-promotes to UKS)
calchem examples/03_ch3_radical.xyz --mult 2 --task epr --preset standard

# 7. GIAO NMR magnetic shieldings & static dipole polarizability
calchem thiophene_opt.xyz --task nmr --preset accurate
calchem thiophene_opt.xyz --task polar --preset accurate

# 8. Two-stage RESP, CM5 & Hirshfeld atomic charges (MD force-field parameterization)
calchem thiophene_opt.xyz --task charges --preset standard

# 9. OPV Marcus reorganization energies (lambda_h/lambda_e) & dimer transfer integrals |V_DA|
calchem examples/05_water_dimer.xyz --task coupling --frag-split 3 --cp --preset standard
calchem examples/04_thiophene.xyz --task opv-params --preset standard --opv-out thiophene_opv.json

# 10. Transition-state P-RFO search, CI-NEB/NEB-TS reaction paths & relaxed PES scans
calchem ts_guess.xyz --task ts --preset standard --write-xyz ts_opt.xyz
calchem reactant.xyz --product product.xyz --task neb-ts --nimages 7 --preset standard --traj-out neb.xyz
calchem examples/01_water.xyz --task scan --scan-coord bond:0,1:0.90:1.30:5 --preset fast --traj-out scan.xyz

# 11. Boltzmann conformer search & Born-Oppenheimer AIMD (NVE / CSVVR NVT)
calchem molecule.xyz --task conformers --preset fast --conformers-xyz conformers.xyz
calchem examples/01_water.xyz --task aimd --preset fast --md-ensemble nvt --md-temp 300 --md-steps 100 --traj-out md.xyz

# 12. Correlated wavefunctions (RI-SCS-MP2, RI-CCSD(T), SA-CASSCF/SC-NEVPT2, SFX2C-1e, Crystal QM/MM)
calchem examples/01_water.xyz --preset gold
calchem examples/02_formaldehyde.xyz --method nevpt2 --cas-electrons 4 --cas-orbitals 4 --sa-states 2 --basis cc-pvdz --spherical --rij
```

---

## 5. Publication Figure Workflow: CalChem → WaveCraft / Multiwfn / MolNova

| Target Publication Figure | CalChem Export Flag | Downstream Tool |
| --- | --- | --- |
| **HOMO / LUMO Isosurfaces** | `--preset multiwfn --write-fchk mol.fchk` | Open `mol.fchk` in **[WaveCraft](https://github.com/yangdw2024/WaveCraft)** (instant WebGPU preview) or `Multiwfn` (`0` / `200-3`) |
| **Electrostatic Potential (ESP) Surface** | `--preset multiwfn --write-fchk mol.fchk` | Run 1-click ESP surface analysis in **WaveCraft** (`Multiwfn` Function `12`) |
| **Noncovalent Interactions (RDG / IGMH)** | `--preset multiwfn --write-fchk dimer.fchk` | Load `dimer.fchk` in **WaveCraft** / `Multiwfn` (Function `20`) |
| **Natural Transition Orbitals (NTO)** | `--task tddft --root 1 --write-nto-fchk s1_nto.fchk` | Inspect NTO hole/particle pairs directly in **WaveCraft** / `Multiwfn` |
| **Broadened UV-Vis Spectrum** | `--task tddft --nstates 10 --write-g16-log td.log` | Load Gaussian-compatible `td.log` in **WaveCraft** or `Multiwfn` (`11 -> 3`) |
| **600 DPI 3D Structures & Trajectories** | `--write-xyz opt.xyz` / `--traj-out path.xyz` | Render in **[MolNova](https://github.com/yangdw2024/MolNova)** |

---

## 6. Architecture, Verification & Method Boundaries

### 14-Crate Workspace Architecture
`calchem-model` · `calchem-tensor` · `calchem-basis` · `calchem-cuda` · `calchem-int` (OS/HGP/Rys ERIs, 3-center RI-J/DF-JK, semi-numerical `COSX` + analytical derivatives) · `calchem-dft` (automatic-differentiated LDA/GGA/meta-GGA/hybrids, `r2SCAN-3c`, DFT-D3(BJ)/D4) · `calchem-scf` (`RHF/UHF`, `RKS/UKS`, `RI-MP2/SCS-MP2`, `RI-CCSD(T)`, `CASSCF/SA-CASSCF/SC-NEVPT2`, `SFX2C-1e`) · `calchem-tddft` (`TDA/LR TD-DFT`, `TDDFT-RIS`, `RI-ADC(2)/SOS-ADC(2)`, `SOMF(1X) SOC`) · `calchem-solv` (`IEF-PCM`, `C-PCM`, `SMD`, `cLR-PCM`, `MOL-CRYSTAL-QMMM`) · `calchem-grad` · `calchem-vib` (analytic CPKS Hessian, IR/Raman, `GIAO NMR`, `EPR`) · `calchem-opt` (DLC L-BFGS, P-RFO TS, `CI-NEB/NEB-TS`, PES scan, `AIMD`, conformers) · `calchem-prop` (`RESP/CM5/Hirshfeld`, `V_DA`, Duschinsky vibronic, `.fchk`/`.log`) · `calchem-cli` (CLI & MolSSI `QCSchema` driver).

### Cross-Engine Verification (`v0.10.0`)
Validated against **Gaussian 16**, **ORCA 6.1**, **PySCF**, and **Psi4** ([`docs/INTERNATIONAL_BENCHMARKS_V0100.md`](./docs/INTERNATIONAL_BENCHMARKS_V0100.md); prior five-engine baseline in [`docs/INTERNATIONAL_BENCHMARKS_V090.md`](./docs/INTERNATIONAL_BENCHMARKS_V090.md)):
- **SCF & M1 Core Benchmarks**: $< 0.01\text{–}0.03\ \text{kcal mol}^{-1}$ parity across RHF, B3LYP, PBE0, r2SCAN, wB97X-D, and `r2SCAN-3c`; verified M1 `DF-RHF/RI-MP2`, `UCCSD(T)`, `GIAO NMR`, `EPR`, `L=3`, and `opv.qc_couplings.v1`.
- **Analytical Derivatives**: $< 2\times 10^{-5}\ E_{\text{h}}\ \text{Bohr}^{-1}$ vs. central finite-difference gradients; $< 0.2\ \text{cm}^{-1}$ analytic CPKS vs. numerical vibrational frequencies.
- **Explicit Method Boundaries & Experimental/Preview Features** ([`docs/NATIVE_METHOD_BOUNDARIES.md`](./docs/NATIVE_METHOD_BOUNDARIES.md)): `PBC` (`RSGDF`/bands/DOS), `2C-X2C`/`amfX2C`, and `SA-CASSCF MECI` are **Experimental / Preview** in `v0.10.0` (e.g. `PBC` CPU 8T is currently `1.5×–10.5×` slower than PySCF with no periodic gradients/`HSE06`; `amfX2C` `L=3` is slow; `MECP` lacks `--root-track` and same-spin NACV; `DLPNO TightPNO` has `~0.30 kcal/mol` π-π residual; `SFX2C-1e` UKS gradient has `6e-5 Eh/Bohr` residual). Unsupported derivative combinations fail fast rather than silently dropping terms.

---

## 7. Ecosystem & Name Disambiguation

- **Linked Scientific Computing Suite**: Pairs natively with **[WaveCraft](https://github.com/yangdw2024/WaveCraft)** (Multiwfn GUI & WebGPU orbital workbench), **[MolNova](https://github.com/yangdw2024/MolNova)** (600 DPI 3D renderer), **[MolForge](https://github.com/yangdw2024/MolForge)** (2D/3D structure builder), and **[DynaMol](https://github.com/yangdw2024/DynaMol)** (GPU MD & OPV KMC transport engine).
- **Registry Disambiguation**: This engine is published on GitHub at `yangdw2024/CalChem`, on PyPI as **`calchem-qc`** (`pip install calchem-qc`), on npm as **`@yangdw2024/calchem`**, and on crates.io as **`calchem-cli`**. It is unrelated to older stoichiometry/calculator scripts sharing similar names.

---

## 8. Citation & License

Licensed under the **[Apache License 2.0](./LICENSE)** (embedded Grimme DFT-D3 C6 reference data under `crates/calchem-dft/data/d3/` includes corresponding source per [`NOTICE.md`](./crates/calchem-dft/data/d3/NOTICE.md)).

```bibtex
@software{yang2026calchem,
  author    = {Yang, Dawei},
  title     = {CalChem: Native Rust and CUDA Quantum Chemistry Engine},
  version   = {0.10.0},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24931948},
  url       = {https://doi.org/10.5281/zenodo.24931948}
}
```
