# calchem-qc

Lightweight, zero-dependency Python CLI wrapper for **CalChem** (`calchem_cli`), a pure Rust (+ optional multi-architecture CUDA) quantum chemistry engine.

## Installation

```bash
pip install calchem-qc
```

Download the native `calchem_cli` binary for your platform from [GitHub Releases](https://github.com/yangdw2024/CalChem/releases) (or build via `cargo install calchem-cli`) and place it on `PATH` or point `CALCHEM_BIN` to it.

## Quick Start (`v0.9.0`)

```bash
calchem-qc --wrapper-version   # calchem-qc 0.9.0
calchem-qc --version           # calchem_cli 0.9.0
calchem-qc molecule.xyz --task energy --method rks --xc b3lyp --basis "6-31g(d,p)" --grid fine --json --out result.json
calchem-qc molecule.xyz --task energy --method "ccsd(t)" --basis cc-pvtz --spherical --gpu --json
calchem-qc molecule.xyz --task energy --method nevpt2 --cas-electrons 4 --cas-orbitals 4 --sa-states 2 --basis def2-svp --spherical --gpu --json
```

```python
from calchem_qc import find_binary, run_calchem

print("Binary:", find_binary())
proc = run_calchem(["--version"], capture_output=True, text=True)
print(proc.stdout.strip())
```
