# CalChem v0.9.0 International Standard Benchmark Suite

Portable, zero-hardcoded-path reproducibility harness comparing **CalChem v0.9.0** (Pure CPU 8T & RTX CUDA `--gpu` 8T) against **PySCF 2.15.1**, **ORCA 6.1.1**, **Gaussian 16**, and **REST 2026.1.1** under strict same-condition 8-thread serial execution.

## Datasets Included

1. **`GMTKN55` Representative Subset** (`geometries/gmtkn55/`, 10 reactions):
   - Thermochemistry (`G2RC/W4-11`): `H2 + F2 -> 2HF`, `CO + H2O -> CO2 + H2`, `CH4 + 2O2 -> CO2 + 2H2O`, `N2 + 3H2 -> 2NH3`
   - Reaction Barriers (`BH76`): `H + N2O -> TS -> OH + N2`, `H + HCl -> TS -> H2 + Cl`, `OH + CH4 -> TS -> H2O + CH3`
   - Isomerizations (`ISO34/BH76`): `HCN -> HNC`, `CH3CN -> CH3NC`, `Propyne -> Allene`
   - Methods: `B3LYP-D3BJ/def2-TZVP`, `r2SCAN-3c`, `RI-MP2/cc-pVTZ` (`g`-shell `L=4`), `RI-CCSD(T)/cc-pVTZ`
2. **`S66`/`S22` Non-Covalent Interaction Subset** (`geometries/s66/`, 8 dimers across 4 interaction classes, extracted verbatim from Psi4 `S66.py` / `S22.py` with CCSD(T)/CBS references):
   - Hydrogen bond: `S66-1` Water dimer, `S66-5` Methanol dimer, `S22-4` Formamide dimer
   - Dispersion: `S22-8` Methane dimer, `S22-9` Ethene dimer
   - π–π stacking: `S66-24` Benzene dimer (PD), `S66-25` Pyridine dimer (PD)
   - Mixed (OH···π): `S66-54` Benzene–Water
   - Policy: **BSSE-uncorrected** `E(AB) - E(A) - E(B)` evaluated identically across engines; BSSE offset relative to CBS is disclosed explicitly.
3. **`QUESTDB` Vertical Excitation Subset** (`geometries/questdb/`, 6 molecules, 16 singlet/triplet states):
   - `water`, `formaldehyde`, `ethene`, `acrolein`, `pyrrole`, `thiophene`
   - Methods: `TD-B3LYP/def2-TZVP`, `RI-ADC(2)/def2-SVP`, `SA-CASSCF + SC-NEVPT2/def2-SVP`
4. **Five-Engine Cross-Comparison** (`geometries/five_engine/`):
   - Organic/OPV DFT SP/Grad/Opt/Freq: `Caffeine` (24 atoms) & `1_DNTT` (36 atoms)
   - High-order correlation: `C4H4S` / `Benzene` `RI-CCSD(T)/cc-pVDZ` & `cc-pVTZ`
   - Multireference: `CH2O` `SA-CASSCF + SC-NEVPT2`
   - Scalar relativity (`SFX2C-1e`): `CH3Br` & `HI`
   - Magnetic resonance: `Caffeine` `GIAO NMR` & `C4H4S+` `EPR`

## Environment Variables (Zero Hardcoded Paths)

| Variable | Purpose | Default |
|---|---|---|
| `CALCHEM_BIN` | Path to `calchem_cli` binary | Auto-detect `target/release` or `PATH` |
| `PYSCF_RUNNER` | Path to PySCF runner script (or python with `pyscf`) | `python3` / `python` |
| `ORCA_BIN` | Path to `orca` executable | Auto-detect `PATH` |
| `G16_BIN` | Path to `g16` executable | Auto-detect `PATH` |
| `REST_CMD` | Command prefix to launch `rest` (e.g., `rest` or WSL wrapper) | Auto-detect `PATH` |
| `GAUSS_SCRDIR` | Gaussian 16 scratch directory | `<out-dir>/g16_scr` |
| `REST_BASIS_DIR` | Path to REST `basis-set-pool` directory | Auto-detect from REST env |

## Usage

```bash
python benchmarks/international_suite/run_international_suite.py \
  --suite all \
  --engines calchem_cpu,calchem_gpu,pyscf,orca,g16,rest \
  --threads 8 \
  --out-dir ./bench_runs
```

Every run writes raw per-engine logs, machine-readable `summary.json`, and CSV tables (`gmtkn55_summary.csv`, `s66_summary.csv`, `questdb_summary.csv`, `five_engine_summary.csv`) recording geometry SHA256, binary SHA256, wall time, total energy, and GPU telemetry (`gpu_kernel_invocations`, `gpu_fallback_invocations`).
