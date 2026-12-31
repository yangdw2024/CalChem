<div align="center">

<img src="./docs/assets/icon-256.png" width="84" height="84" alt="CalChem 3D Quantum Chemistry Icon" />

# CalChem

**A `25.6 MB` pure-Rust + dynamic-CUDA quantum chemistry engine — zero Fortran/C++/Python runtime, 22/22 capabilities, ready in 30 seconds.**

[![CI](https://github.com/yangdw2024/CalChem/actions/workflows/ci.yml/badge.svg)](https://github.com/yangdw2024/CalChem/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/yangdw2024/CalChem?color=0ea5e9&label=Release)](https://github.com/yangdw2024/CalChem/releases)
[![PyPI](https://img.shields.io/pypi/v/calchem-qc?color=2563eb&label=PyPI)](https://pypi.org/project/calchem-qc/)
[![npm](https://img.shields.io/npm/v/@yangdw2024/calchem?color=dc2626&label=npm)](https://www.npmjs.com/package/@yangdw2024/calchem)
[![Crates.io](https://img.shields.io/crates/v/calchem-cli?color=d97706&label=crates.io)](https://crates.io/crates/calchem-cli)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24931948.svg)](https://doi.org/10.5281/zenodo.24931948)
[![License](https://img.shields.io/badge/License-Apache_2.0-10b981.svg)](./LICENSE)

<p>
  <a href="https://yangdw2024.github.io/CalChem/">Website</a> ·
  <a href="https://yangdw2024.github.io/CalChem/manual.html">Interactive Manual</a> ·
  <a href="./docs/TUTORIAL.md">中文教程</a> ·
  <a href="./docs/INTERNATIONAL_BENCHMARKS_V090.md">5-Engine Benchmarks</a> ·
  <a href="./docs/NATIVE_METHOD_BOUNDARIES.md">Method Boundaries</a> ·
  <a href="./paper/paper.md">JOSS Draft</a>
</p>

<p><strong>English</strong> · <a href="./README_ZH.md">简体中文</a></p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./docs/assets/hero-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="./docs/assets/hero-light.svg" />
  <img src="./docs/assets/hero-light.svg" width="900" alt="CalChem Single-Binary Architecture: One Pure-Rust and Dynamic-CUDA Core to Four Entrypoints and Ecosystem Handoff" />
</picture>

</div>

> **Scientific honesty notice (`v0.10.2`)**: `PBC` (`RSGDF` / bands / DOS), `2C-X2C` / `amfX2C`, and `SA-CASSCF MECI` are **Experimental / Preview** in `v0.10.x`. Exit code `0` means the process completed cleanly — it does not substitute for basis-set convergence checks, imaginary-frequency verification, or method-boundary review. See [`docs/NATIVE_METHOD_BOUNDARIES.md`](./docs/NATIVE_METHOD_BOUNDARIES.md) and [`docs/INTERNATIONAL_BENCHMARKS_V0100.md`](./docs/INTERNATIONAL_BENCHMARKS_V0100.md).

---

## Install in 30 Seconds

### Python (`pip`) · Node.js (`npx`) · Source (`cargo`)

```bash
# Recommended: auto-downloads & SHA-256 verifies the prebuilt binary
pip install -U calchem-qc

# Zero-install instant run via Node.js
npx @yangdw2024/calchem doctor

# Build from source (Rust)
cargo install --git https://github.com/yangdw2024/CalChem calchem-cli
```

> **Ask your AI Agent to install it for you**:
> ```text
> Install CalChem (pip install -U calchem-qc), run `calchem doctor` to verify CPU threads and optional NVIDIA CUDA VRAM, then run `calchem demo` and report the total energy, HOMO-LUMO gap, and wall time.
> ```

### Direct GitHub Release Binaries (`v0.10.2`)

| Platform | Archive | Size | Architecture & GPU |
| --- | --- | ---: | --- |
| **Windows x64** | [`calchem_cli-windows-x86_64.zip`](https://github.com/yangdw2024/CalChem/releases/latest/download/calchem_cli-windows-x86_64.zip) | **25.69 MB** | Universal CPU + Dynamic CUDA (`nvcuda.dll`) |
| **Linux x64** | [`calchem_cli-linux-x86_64.tar.gz`](https://github.com/yangdw2024/CalChem/releases/latest/download/calchem_cli-linux-x86_64.tar.gz) | **25.35 MB** | Universal CPU + Dynamic CUDA (`libcuda.so.1`) |
| **macOS arm64** | [`calchem_cli-macos-arm64-cpu.tar.gz`](https://github.com/yangdw2024/CalChem/releases/latest/download/calchem_cli-macos-arm64-cpu.tar.gz) | **6.72 MB** | Apple Silicon CPU (`NEON`) |
| **Checksums** | [`SHA256SUMS.txt`](https://github.com/yangdw2024/CalChem/releases/latest/download/SHA256SUMS.txt) | — | Release SHA-256 verification manifest |

> **Mainland China mirror tip**: Set `CALCHEM_RELEASE_BASE_URL="https://ghfast.top/https://github.com/yangdw2024/CalChem/releases/download"` before running `calchem doctor` if GitHub downloads are slow, or point `CALCHEM_BIN` to an extracted binary.

### First 3 Commands

```bash
calchem doctor                                   # Probe CPU, CUDA VRAM & run <30 ms live H2O check
calchem demo                                     # Zero-input built-in Water (H2O) DFT calculation
calchem mol.xyz --preset standard --write-fchk mol.fchk   # B3LYP-D3(BJ)/def2-SVP + RIJCOSX + .fchk
```

---

## Verified Five-Engine Benchmarks

All measurements were executed **strictly serially** on the same host (**AMD Ryzen 7 9700X, 8 compute threads, 16 GB RAM + NVIDIA RTX 5060 Ti 8 GiB, `sm_120`**) from on-disk logs documented in [`docs/INTERNATIONAL_BENCHMARKS_V090.md`](./docs/INTERNATIONAL_BENCHMARKS_V090.md) and [`docs/INTERNATIONAL_BENCHMARKS_V0100.md`](./docs/INTERNATIONAL_BENCHMARKS_V0100.md). Pure CPU (`8T`) results are strictly separated from single-GPU (`8T + RTX 5060 Ti`) results.

<p align="center">
  <img src="./docs/assets/bench_same_cond_cpu_and_gpu.svg" width="900" alt="CalChem Verified Same-Host CPU 8T and Single-GPU 8T Wall-Time Benchmarks" />
</p>

<p align="center">
  <img src="./docs/assets/bench_accuracy_matrix.svg" width="900" alt="CalChem Five-Engine Accuracy Matrix on GMTKN55 and S66/S22" />
</p>

### Key Verified Highlights & Honest Gaps

| Domain | Verified Result (on-disk logs) | Source |
| --- | --- | --- |
| **GMTKN55 Reaction Parity** | `B3LYP-D3BJ/def2-TZVP` closed-shell MAE **`0.0011`** vs PySCF / **`0.0014 kcal mol⁻¹`** vs Gaussian 16; `RI-MP2/cc-pVTZ` MAE **`0.0015`** vs ORCA | [`V090`](docs/INTERNATIONAL_BENCHMARKS_V090.md) |
| **Pure CPU 8T Speed** | `Caffeine` (24 at) `B3LYP-D3BJ` Grad **`15.89 s`** (G16 `30.43 s`, ORCA `45.63 s`); `1_DNTT` SP **`43.21 s`** (REST `128.15 s`); `CH₃Br SFX2C-1e` **`1.22 s`** (ORCA `19.18 s`) | [`V090`](docs/INTERNATIONAL_BENCHMARKS_V090.md) |
| **Single-GPU (`8T + 8 GiB`, `fb=0`)** | `Caffeine` Grad **`6.55 s`** (`4.6×` G16 / `7.0×` ORCA); `1_DNTT` Grad **`17.76 s`** (`2.3×` G16); `Thiophene TD-B3LYP` **`17.15 s`**; `Water (6e,5o) NEVPT2` **`1.30 s`** (`24.6×` ORCA) | [`V090`](docs/INTERNATIONAL_BENCHMARKS_V090.md) |
| **M1 `v0.10.x` Upgrades (CPU 8T)** | `Caffeine GIAO NMR` **`169.1 s → 27.5 s`** (`Fine`, `0.0005 ppm` vs PySCF); `C₄H₄S⁺ EPR` **`107.2 s → 5.9 s`**; `TS_H_N2O UCCSD(T)` **`>240 s → 55.97 s`**; `DF-RHF/RI-MP2` benzene dimer **`24.17 s`** | [`V0100`](docs/INTERNATIONAL_BENCHMARKS_V0100.md) |
| **Disclosed Gaps / Preview** | `PBC` CPU 8T is `1.5×–10.5×` slower than PySCF (no periodic grad/`HSE06`); `amfX2C` `HI` takes `126.2 s`; `DLPNO TightPNO` π–π residual `~-0.30 kcal/mol`; `MECP` lacks `--root-track` / same-spin NACV; `SFX2C-1e` UKS grad residual `~6e-5 Eh/Bohr` | [`V0100`](docs/INTERNATIONAL_BENCHMARKS_V0100.md) |

---

## Capability Overview & Method Status

| Capability | Status | Key Flags / Notes |
| --- | :---: | --- |
| **RHF / UHF / RKS / UKS + Meta-GGA + `r2SCAN-3c`** | `Production` | `--preset fast\|standard\|accurate\|multiwfn`, `D3BJ`/`D4`, `RI-J`/`RIJCOSX` |
| **Analytic Gradients, CPKS Hessian, IR/Raman** | `Production` | `--task opt\|freq\|ts\|neb-ts\|scan\|aimd\|conformers`, `--raman` |
| **Excited States: `TD-DFT`, `RI-ADC(2)`, `SOC`** | `Production` | `--task tddft --nstates N --hole-electron --write-nto-fchk --write-g16-log` |
| **Post-HF: `RI-MP2`, `SCS-MP2`, `RI-CCSD(T)`** | `Production` | `--preset gold`, `g`-shell (`L=4`), dynamic CUDA & disk-streamed memory guard |
| **Multireference: `FCI` / `CASSCF` / `SA-CASSCF` / `SC-NEVPT2`** | `Production` | `--method nevpt2 --cas-electrons N --cas-orbitals M --sa-states K` |
| **Continuum Solvation: `IEF-PCM`, `C-PCM`, `SMD`, `cLR-PCM`** | `Production` | `--solv smd --solvent chloroform`, `--solv-clr` |
| **Spectroscopy: `GIAO NMR`, `EPR g/A`, `SFX2C-1e`** | `Production` | `--task nmr\|epr`, `--rel sfx2c-1e` (UKS grad retains `~6e-5 Eh/Bohr` residual) |
| **OPV Workflow: `RESP/CM5`, Marcus `λ`, `|V_DA|`, `QCSchema`** | `Production` | `--task charges\|coupling\|opv-params`, `--qcschema` |
| **Periodic Solids `PBC` (`RSGDF` / Bands / DOS)** | `Preview` | Insulator / molecular crystal SP, bands & DOS only |
| **Two-Component `2C-X2C` / `amfX2C` SOC** | `Preview` | `1e`/`snso` fast with PD guard; `amf` 2e screening slow |
| **Conical Intersections `SA-CASSCF MECI` / `MECP`** | `Preview` | Hetero-spin MECP verified; no `--root-track` / same-spin NACV |

---

## Five One-Flag Presets (`--preset` / `-p`)

| Preset | Expanded Theory, Basis & Integral Engine | Best For |
| --- | --- | --- |
| `fast` | `r2SCAN-3c` (`def2-mTZVPP` + `RI-J` + `D4` + `gCP`, 5D) | Rapid pre-opt, conformers, screening |
| **`standard`** | `B3LYP-D3(BJ) / def2-SVP` + `RIJCOSX` + 5D + `fine` | Daily opt, freq, TD-DFT, NMR, EPR, charges |
| `accurate` | `B3LYP-D3(BJ) / def2-TZVP` + `RIJCOSX` + 5D + `ultrafine` | Publication SP, barriers, UV-Vis, OPV $\lambda$ |
| **`multiwfn`** | `B3LYP-D3(BJ) / 6-31G(d,p)` + **6D Cartesian** + Exact Direct SCF | 1:1 Gaussian 16 / WaveCraft / Multiwfn parity |
| `gold` | `RI-CCSD(T) / cc-pVTZ` + `DF-SCF` + 5D (frozen-core) | Benchmark single-point energetics |

Explicit flags always override presets (e.g. `calchem mol.xyz -p standard --xc wb97x-d --gpu`). Passing `--mult 2` or `--mult 3` automatically promotes restricted methods to `UKS` / `RI-UCCSD(T)`. For the 12-task copy-paste cookbook and interactive command builder, open the [**Interactive Manual**](https://yangdw2024.github.io/CalChem/manual.html) or [**`docs/TUTORIAL.md`**](./docs/TUTORIAL.md).

---

## OPV 8-Repo Scientific Ecosystem

CalChem is the pure-Rust quantum chemistry core inside the connected organic photovoltaics (OPV/OSC) open-source ecosystem:

- **[MolForge](https://github.com/yangdw2024/MolForge)** — 2D/3D structure preparation & job orchestration frontend (`.xyz` / `.gjf`)
- **CalChem** (this repo) — Native electronic structure solver exporting `.fchk`, NTO `.fchk`, TD `.log`, `QCSchema`, and `opv.qc_couplings.v1`
- **[WaveCraft](https://github.com/yangdw2024/WaveCraft)** & **Multiwfn** — Real-time WebGPU orbital previews, ESP surfaces, RDG/IGMH & UV-Vis spectra
- **[MolNova](https://github.com/yangdw2024/MolNova)** — Native GPU 600 DPI 3D molecular & crystal rendering
- **[DynaMol](https://github.com/yangdw2024/DynaMol)** — GPU molecular dynamics & OPV kinetic Monte Carlo (KMC) transport engine

**Disambiguation**: Published on GitHub as `yangdw2024/CalChem`, on PyPI as **`calchem-qc`**, on npm as **`@yangdw2024/calchem`**, and on crates.io as **`calchem-cli`**. Unrelated to older stoichiometry scripts sharing similar names.

---

## Citation & License

Licensed under **[Apache-2.0](./LICENSE)** (embedded Grimme DFT-D3 C6 data under `crates/calchem-dft/data/d3/` includes corresponding source per [`NOTICE.md`](./crates/calchem-dft/data/d3/NOTICE.md)). See [`CITATION.cff`](./CITATION.cff) for machine-readable metadata.

```bibtex
@software{yang2026calchem,
  author    = {Yang, Dewu},
  title     = {CalChem: Native Rust and CUDA Quantum Chemistry Engine},
  version   = {0.10.2},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24931948},
  url       = {https://doi.org/10.5281/zenodo.24931948}
}
```
