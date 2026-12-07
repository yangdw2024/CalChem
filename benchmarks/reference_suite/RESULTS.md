# CalChem Public Reproducible Reference Suite (`v0.4.0`)

All benchmark runs follow strict equal-condition reporting (same geometry SHA256, explicit `6D/10F` vs `5D/7F` basis convention, `conv_e=1e-10`, `conv_d=1e-8`, separated Pure CPU 8T vs `GPU + 8T CPU` with `gpu_fallback_invocations == 0`).

## Verified Results (`v0.4.0`, SSF + Pruned `(99,590)` UltraFine, Multi-Arch CUDA Fatbin, `5D/7F`, Analytic PCM/SMD Grad, DLC)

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

## New `v0.4.0` Feature Verifications

- **DLC Geometry Optimization (`calchem-opt`)**: Distorted 9-atom ethanol (`RHF/STO-3G`) converges in **`13` DLC steps** vs `60` Cartesian steps (**4.6× fewer steps**, identical energy to `1.1e-7 Eh`).
- **Analytic PCM/SMD Nuclear Gradients (`calchem-solv`, `calchem-opt`, `calchem-cli`)**:
  - Fixed-density analytic vs central FD (`CH3OH`, `h=1e-5` Bohr): `C-PCM` `8.92e-12`, `COSMO` `7.67e-12`, `IEF-PCM` `5.86e-12`, `SMD Water` `2.79e-11`, `SMD DMSO` `3.64e-11 Eh/Bohr`.
  - Full relaxed SCRF analytic vs reconverged FD (`H2O`, `h=1e-4` Bohr): `IEF-PCM/Water` `1.43e-9`, `SMD/Water` `9.36e-9`, `SMD/DMSO` `1.60e-9 Eh/Bohr`.
  - CLI `H2O RHF/STO-3G --solv smd --solvent water --task opt`: converged in `4` DLC steps (`max_g = 6.41e-7 Eh/Bohr`).
- **Open-Shell SCF Stability (`calchem-scf`)**: Triplet `O2 UHF/STO-3G` lowest `(A + B)` eigenvalue = **`-0.0326779 Eh`**, matching Gaussian 16 `uhf/sto-3g stable` (`-0.0326779 Eh`) to all 7 digits.

## How to Reproduce

```bash
# Build native release CLI (CPU or multi-arch CUDA fatbin if nvcc is in PATH)
cargo build --release -p calchem-cli --jobs 4

# Run portable reference suite (set CALCHEM_BIN if not in PATH)
python benchmarks/reference_suite/run_reference_suite.py --threads 4 --out-dir ./bench_out
```
