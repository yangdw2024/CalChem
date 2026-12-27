# CalChem Public Reproducible Reference Suite (`v0.9.0`)

For the full **five-engine international standard benchmark report** (`GMTKN55` 10 reactions, `S66/S22` 8 dimers, `QUESTDB` 6 molecules, and same-host 8T cross-comparison against `PySCF 2.15.1`, `ORCA 6.1.1`, `Gaussian 16`, and `REST 2026.1.1`), see:

- **[`docs/INTERNATIONAL_BENCHMARKS_V090.md`](../../docs/INTERNATIONAL_BENCHMARKS_V090.md)**
- **[`benchmarks/international_suite/`](../international_suite/README.md)** (`suite_manifest.json` + `run_international_suite.py`)

---

## `v0.9.0` Verified Snapshot (Ryzen 7 9700X 8T + RTX 5060 Ti 8 GiB, benchmark SHA256 `445FCFF7...3A55`; frozen `#include <cstring>` release SHA256 `14572770...D7EC`)

| Benchmark Subset | Key Result vs Reference Engines (8T vs 8T) |
|---|---|
| `GMTKN55` `B3LYP-D3BJ/def2-TZVP` (closed-shell, `n=6`) | **`MAE = 0.0011 kcal/mol`** vs PySCF `2.15.1` (`0.0014` vs G16) |
| `GMTKN55` `RI-MP2/cc-pVTZ` (`g`-shell, `--gpu`, `n=10`) | **`MAE = 0.0015 kcal/mol`** vs ORCA `6.1.1` (`0.0157` vs PySCF) |
| `GMTKN55` `RI-CCSD(T)/cc-pVTZ` (`g`-shell, `--gpu`, `fb=0`) | **`MAE = 0.0111 kcal/mol`** vs PySCF (`n=8`), **`0.0066`** vs ORCA (`n=3`) |
| `S66/S22` `r2SCAN-3c` (`n=8`, vs CBS, BSSE-uncorrected) | **`MAE = 0.1991 kcal/mol`** (ORCA `0.2018`, cross-MAE **`0.0068`**) |
| `S66/S22` `RI-MP2` / `SCS-MP2/cc-pVTZ` (`--gpu`, `fb=0`) | **`MAE = 0.0002 / 0.0003 kcal/mol`** vs ORCA `6.1.1` |
| `QUESTDB` `TD-B3LYP/def2-TZVP` (6 mols, `S1/T1`, `fb=0`) | **`<= 0.001 eV` vs G16** on all 6 `S1`; faster than both ORCA & G16 |
| `QUESTDB` `SA2-CASSCF + SC-NEVPT2/def2-SVP` (`fb=0`) | `ethene`: **`6.5e-7 / 2.0e-7 Eh`** vs ORCA; `water (6,5)`: **`1.30s` vs `31.99s`** |
| `Caffeine` (24 at) `B3LYP-D3BJ/6-31G(d,p)` Grad | CPU **`15.89 s`**, GPU **`6.55 s` (`fb=0`)** vs G16 `30.43 s`, ORCA `45.63 s`, PySCF `85.16 s` |
| `Caffeine` / `1_DNTT` `B3LYP/def2-SVP` vs `REST 2026.1.1` | CPU **`15.96 / 43.21 s`**, GPU **`3.08 / 6.23 s`** vs REST `39.52 / 128.15 s` |
| `CH3Br` `SFX2C-1e` `RHF/def2-SVP` | **`1.88e-7 Eh` vs PySCF `2.15.1`** (`1.22s` vs `2.29s` vs ORCA `19.18s`) |
| `Caffeine` `GIAO NMR` / `C4H4S+` `EPR` (Honest Gaps) | NMR `169.08s` (G16 `36.46s`); EPR `107.18s` (ORCA `30.14s`, `gRMC -193.50 vs -193.4 ppm`) |

---

## Historical `v0.4.0` Reference Suite Table (Preserved for Traceability)

All benchmark runs follow strict equal-condition reporting (same geometry SHA256, explicit `6D/10F` vs `5D/7F` basis convention, `conv_e=1e-10`, `conv_d=1e-8`, separated Pure CPU 8T vs `GPU + 8T CPU` with `gpu_fallback_invocations == 0`).

| Molecule (Atoms) | Method / Basis | Grid | Reference (G16 8T) | CalChem (`v0.4.0`) | ΔE (kcal/mol) | max\|Δg\| (Eh/Bohr) | max\|Δω\| (eV) | Wall Time (Mode) | Status |
|---|---|---|---|---|---|---|---|---|---|
| H2O (`3`) | `RHF / def2-SVP` (`5D/7F`) SP | N/A | `-75.9609839871` | `-75.9609839871` | `0.0000` (`1.96e-11 Eh`) | N/A | N/A | `< 0.05 s` (CPU 8T) | **PASS** |
| H2O (`3`) | `RHF / def2-TZVP` (`5D/7F`, F-shell) SP | N/A | `-76.0590047606` | `-76.0590047606` | `0.0000` (`2.25e-11 Eh`) | N/A | N/A | `< 0.15 s` (CPU 8T) | **PASS** |
| H2O (`3`) | `RHF / 6-311G(d,p)` (`5D/7F`) SP | N/A | `-76.0464087449` | `-76.0464087449` | `0.0000` (`2.97e-11 Eh`) | N/A | N/A | `< 0.08 s` (CPU 8T) | **PASS** |
| H2O (`3`) | `B3LYP / 6-31G(d)` `Direct4c` SP | `Fine` | `-76.20621377` | `-76.20621457` | `-0.0005` | `4.25e-6` | `0.0006` | `0.05 s` (CPU 8T) | **PASS** |
| CH3CN (`6`) | `B3LYP / 6-31G(d)` `RI-J(Auto)` SP | `Fine` | `-132.75481908` | `-132.75487071` | `-0.0324` | `2.30e-5` | N/A | `0.24 s` (CPU 8T) | **PASS** |
| C2H3F (`6`) | `B3LYP / 6-31G(d)` `Direct4c` LR-TDDFT (3s) | `Fine` | `S1=8.0405, S2=8.7879, S3=8.8371` (`nstates=10`) | `S1=8.0401, S2=8.7879, S3=8.8372` | `+0.0014` | `8.48e-5` | **`0.0004`** | `0.73 s` (CPU 8T) | **PASS** |
| C4H4S (`9`) | `B3LYP / 6-31G(d)` `Direct4c` SP / TDDFT | `Fine` | `-553.00198461` | `-553.00197855` | `+0.0038` | `2.12e-5` | `0.0006` | `0.99 s` (CPU 8T) | **PASS** |
| Caffeine (`24`) | `B3LYP-D3BJ / 6-31G(d,p)` `Direct4c` **Grad** | **`UltraFine` (SSF)** | `-680.43106685` (`40.2 s` CPU 8T) | `-680.43106760` | **`-0.0005`** | **`2.84e-5`** | `0.0002` | **`43.33 s` (GPU, `fb=0`)** / **`212.13 s` (Pure CPU 8T)** | **PASS (`< 5e-5`; CPU 5.3x slower than G16)** |
| IC2F (`22`) | `B3LYP-D3BJ / 6-31G(d,p)` `Direct4c` **Grad** | **`UltraFine` (SSF)** | `-882.17944305` (`43.9 s` CPU 8T) | `-882.17944209` | **`+0.0006`** | **`4.10e-5`** | `0.0001` | **`67.08 s` (GPU, `fb=0`)** | **PASS (`< 5e-5`)** |
| IC2F (`22`) | `wB97X-D / 6-31G(d,p)` `RI-J(Auto)` SP | `Fine` | `-881.83326691` (`55.9 s` CPU 8T) | `-881.83332524` | `-0.0366` | N/A | N/A | `61.50 s` (GPU, `fb=0`) | **PASS** |
| Caffeine (`24`) | `PBE-D3BJ / 6-31G(d,p)` `RI-J(Auto)` SP | `Fine` (SSF) | `-679.63198313` | `-679.63227668` | **`-0.1842`** | N/A | N/A | `6.95 s` (GPU, `fb=0`) | **KNOWN OUTLIER (`>0.1`, use `--direct`)** |

## How to Reproduce

```bash
# Build native release CLI (CPU or multi-arch CUDA fatbin if nvcc is in PATH)
cargo build --release -p calchem-cli --jobs 2

# Run portable reference suite (set CALCHEM_BIN if not in PATH)
python benchmarks/reference_suite/run_reference_suite.py --threads 8 --out-dir ./bench_out

# Run 5-engine international benchmark suite
python benchmarks/international_suite/run_international_suite.py --suite all --threads 8 --out-dir ./intl_out
```
