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

## Implemented Native Capabilities & Boundaries (`v0.5.0`)

- **SCF & Basis Sets**: RHF, UHF, RKS, UKS (`SVWN5`, `BLYP`, `PBE`, `B3LYP`, `B3LYP5`, `PBE0`, `CAM-B3LYP`, `wB97X`, `wB97X-D`), Stored/Direct/RI-J (`auto-jfit` / `def2-jfit-f`), optional **RIJCOSX** (`--rij --cosx`) semi-numerical exchange with exact analytical gradients, atomic-block SAD guess, incremental ΔP Fock, disk-backed DIIS, Cartesian `6D/10F` + spherical `5D/7F` (`--spherical`), and canonical orthogonalization (`--lindep`) with diffuse bases (`6-31+G(d,p)`, `6-311+G(d,p)`, `def2-SVPD`, `def2-TZVP`).
- **GPU**: Optional FP64 CUDA acceleration (`--gpu`, multi-arch `sm_80/86/89/90/120` + PTX fallback) covers Direct-4c Fock up to `L <= 3` F-shells (`def2-TZVP`), RI-J 3c integrals/contractions, hybrid exact exchange (`Direct-K`), COSX Fock & gradients, batched TD-DFT response contractions, analytical nuclear gradients, and DFT XC grid quadrature.
- **Properties, Excited States & Solvation**: Gas-phase and solvated (`C-PCM`, `IEF-PCM`, `COSMO`, `SMD`) analytic nuclear gradients, Delocalized Internal Coordinates (`DLC`) geometry optimization (`--task opt`), numerical harmonic frequencies (`--task freq`), gas-phase and closed-shell solution-phase **LR-PCM / SMD TD-DFT** (`--task tddft --solv ... [--solv-eq]` supporting non-equilibrium $\varepsilon_\infty = n^2$ and equilibrium $\varepsilon_0$ response).

See the root [README.md](../README.md) and [docs/NATIVE_METHOD_BOUNDARIES.md](../docs/NATIVE_METHOD_BOUNDARIES.md) for verified benchmark accuracy, slow/failing test cases, and method boundaries.

## Links

- **GitHub Repository**: [https://github.com/yangdw2024/CalChem](https://github.com/yangdw2024/CalChem)
- **License**: MIT
