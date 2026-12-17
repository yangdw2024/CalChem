# @yangdw2024/calchem

> Cross-platform Node.js CLI wrapper for **CalChem**, a pure Rust (+ optional CUDA) quantum chemistry engine (`calchem_cli`).

[![npm version](https://img.shields.io/npm/v/@yangdw2024/calchem.svg)](https://www.npmjs.com/package/@yangdw2024/calchem)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)

## Overview

`@yangdw2024/calchem` locates and invokes the native `calchem_cli` binary (`calchem_cli.exe` on Windows) with zero Python dependency.

Binary lookup order:
1. `process.env.CALCHEM_BIN` (strict fail-fast: if set to a non-existent or non-runnable path, lookup fails immediately without falling back)
2. `./bin/calchem_cli[.exe]`, `../build_target/release/calchem_cli[.exe]`, `../target/release/calchem_cli[.exe]`
3. `calchem_cli[.exe]` on `PATH`

## Prerequisites

Build the native CLI binary from the repository root (or provide `CALCHEM_BIN`):

```bash
cargo build --release -p calchem-cli
```

## Quick Start

```bash
# Show CLI help
npx @yangdw2024/calchem --help

# Run a single-point calculation with structured JSON output
npx @yangdw2024/calchem molecule.xyz --task energy --method rks --xc b3lyp --basis "6-31g(d,p)" --grid fine --disp d3bj --json --out result.json
```

### Node.js API Usage

```javascript
import { findBinary, isInstalled, runCalChem } from '@yangdw2024/calchem';

console.log('Binary path:', findBinary(), 'installed:', isInstalled());

const child = runCalChem([
  'water.xyz',
  '--task', 'energy',
  '--method', 'rks',
  '--xc', 'b3lyp',
  '--basis', '6-31g(d,p)',
  '--json',
]);
child.on('exit', (code) => {
  console.log('Process exited with code:', code);
});
```

## Implemented Native Capabilities & Boundaries (`v0.7.0`)

- **SCF, Correlation & Basis Sets**: RHF, UHF, RKS, UKS (`SVWN5`, `BLYP`, `PBE`, `B3LYP`, `B3LYP5`, `PBE0`, `CAM-B3LYP`, `wB97X`, `wB97X-D`, `r2SCAN`, `M06-2X`, `TPSS`, `TPSSh`, `B2PLYP`, `wB2PLYP`), **RI-MP2 / SCS-MP2** (`--method rmp2|ump2`, `--scs-mp2`, `--full-core`, occupied-blocked streaming with cuBLAS GPU GEMM), heavy-element **`def2-ECP`** (`Se`, `Br`, `I`, `Sn`, `Ir`, `Pt`), Stored/Direct/RI-J (`auto-jfit` diffuse-safe spherical AutoAux / `def2-jfit-f`), **RIJCOSX** (`--rijcosx` / `--rij --cosx`) semi-numerical exchange across SCF, gradients, SCRF/LR-PCM/SMD, and TD-DFT, atomic-block SAD guess, incremental ΔP Fock, disk-backed DIIS, Cartesian `6D/10F` + spherical `5D/7F` (`--spherical`), and canonical orthogonalization (`--lindep`) with diffuse bases (`6-31+G(d,p)`, `6-311+G(d,p)`, `def2-SVPD`, `def2-TZVP`).
- **GPU**: Optional multi-architecture CUDA acceleration (`--gpu`, `sm_80/86/89/90/120` + PTX fallback) covers Direct-4c Fock up to `L <= 3` F-shells (`def2-TZVP`), auto-FP32/FP64 RI-J 3c streaming, hybrid exact exchange (`Direct-K`), GPU-resident `RIJCOSX` Fock & gradients, GPU-resident DFT $V_{\text{xc}}$ & $F_{\text{xc}}$ kernels, batched TD-DFT response contractions, and analytical nuclear gradients.
- **Excited States, Solvation, Frequencies & Wavefunction Export**:
  - Closed-shell (`RHF`/`RKS`) **and open-shell (`UHF`/`UKS`)** TDA and Full LR-TDDFT (`--task tddft`) in gas phase and solution (`--solv <cpcm|iefpcm|pcm|smd> [--solv-eq]`) with spin-resolved transitions and $\langle S^2 \rangle$ diagnostics.
  - Closed-shell singlet **TD-DFT analytical nuclear gradients & `S1`/root geometry optimization** (`--task grad|opt --root <N> [--solv-neq]`, Furche–Ahlrichs Z-vector + exact 3-jet AD $g_{\text{xc}}$ + LR-PCM/SMD quadratic response).
  - Ground-state gas & liquid-phase (`C-PCM`/`IEF-PCM`/`SMD`) analytical gradients, `DLC` geometry optimization, closed-shell liquid-phase harmonic frequencies (`--task freq --solv ...`), and Gaussian v3 `.fchk` export (`--write-fchk`, Multiwfn/VMD-verified).

See the root [README.md](../README.md) and [docs/NATIVE_METHOD_BOUNDARIES.md](../docs/NATIVE_METHOD_BOUNDARIES.md) for verified benchmark accuracy, slow/failing test cases, and method boundaries.

## Links

- **GitHub Repository**: [https://github.com/yangdw2024/CalChem](https://github.com/yangdw2024/CalChem)
- **License**: MIT
