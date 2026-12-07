# CalChem Public Reproducible Reference Suite (`v0.3.1`)

All benchmark runs follow strict equal-condition reporting (same geometry SHA256, Cartesian `6D/10F`, `conv_e=1e-10`, `conv_d=1e-8`, separated Pure CPU 8T vs `GPU + 8T CPU` with `gpu_fallback_invocations == 0`).

## Verified Results (`v0.3.1`, SSF + Pruned `(99,590)` UltraFine, Multi-Arch CUDA Fatbin)

| Molecule (Atoms) | Method / Basis | Grid | Reference (G16 8T) | CalChem | 螖E (kcal/mol) | max\|螖g\| (Eh/Bohr) | max\|螖蠅\| (eV) | Wall Time (Mode) | Status |
|---|---|---|---|---|---|---|---|---|---|
| H鈧侽 (`3`) | `B3LYP / 6-31G(d)` `Direct4c` SP | `Fine` | `-76.20621377` | `-76.20621457` | `-0.0005` | `4.25e-6` | `0.0006` | `0.05 s` (CPU 8T) | **PASS** |
| CH鈧僀N (`6`) | `B3LYP / 6-31G(d)` `RI-J(Auto)` SP | `Fine` | `-132.75481908` | `-132.75487071` | `-0.0324` | `2.30e-5` | N/A | `0.24 s` (CPU 8T) | **PASS** |
| C鈧侶鈧僃 (`6`) | `B3LYP / 6-31G(d)` `Direct4c` LR-TDDFT (3s) | `Fine` | `S1=8.0405, S2=8.7879, S3=8.8371` (`nstates=10`) | `S1=8.0401, S2=8.7879, S3=8.8372` | `+0.0014` | `8.48e-5` | **`0.0004`** | `0.73 s` (CPU 8T) | **PASS** |
| C鈧凥鈧凷 (`9`) | `B3LYP / 6-31G(d)` `Direct4c` SP / TDDFT | `Fine` | `-553.00198461` | `-553.00197855` | `+0.0038` | `2.12e-5` | `0.0006` | `0.99 s` (CPU 8T) | **PASS** |
| Caffeine (`24`) | `B3LYP-D3BJ / 6-31G(d,p)` `Direct4c` SP | `Fine` | `-680.43106685` | `-680.43105426` | `+0.0079` | N/A | `0.0002` | `30.60 s` (CPU 8T) / `14.02 s` (GPU) | **PASS** |
| Caffeine (`24`) | `B3LYP-D3BJ / 6-31G(d,p)` `Direct4c` **Grad** | **`UltraFine` (SSF)** | `-680.43106685` (`40.2 s` CPU 8T) | `-680.43106685` | **`+0.0000`** | **`2.84e-5`** | N/A | **`42.76 s` (GPU, `fb=0`)** | **PASS (`< 5e-5`)** |
| IC2F (`22`) | `B3LYP-D3BJ / 6-31G(d,p)` `Direct4c` **Grad** | **`UltraFine` (SSF)** | `-882.17944305` (`43.9 s` CPU 8T) | `-882.17944209` | **`+0.0006`** | **`4.10e-5`** | `0.0001` | **`67.08 s` (GPU, `fb=0`)** | **PASS (`< 5e-5`)** |
| IC2F (`22`) | `wB97X-D / 6-31G(d,p)` `RI-J(Auto)` SP | `Fine` | `-881.83326691` (`55.9 s` CPU 8T) | `-881.83332524` | `-0.0366` | N/A | N/A | `61.50 s` (GPU, `fb=0`) | **PASS** |
| Caffeine (`24`) | `PBE-D3BJ / 6-31G(d,p)` `RI-J(Auto)` SP | `Fine` (SSF) | `-679.63198313` | `-679.63227668` | **`-0.1842`** | N/A | N/A | `6.95 s` (GPU, `fb=0`) | **KNOWN OUTLIER (`>0.1`, use `--direct`)** |

## How to Reproduce

```bash
# Build native release CLI (CPU or multi-arch CUDA fatbin if nvcc is in PATH)
cargo build --release -p calchem-cli --jobs 4

# Run portable reference suite (set CALCHEM_BIN if not in PATH)
python benchmarks/reference_suite/run_reference_suite.py --threads 4 --out-dir ./bench_out
```
