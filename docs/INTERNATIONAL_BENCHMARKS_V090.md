# CalChem v0.9.0 International Standard Benchmarks (Five-Engine Evaluation)

> **Reproducibility**: Run the portable, zero-hardcoded-path harness in [`benchmarks/international_suite/`](../benchmarks/international_suite/README.md) (`suite_manifest.json` + `run_international_suite.py`). All runs executed **strictly serially** on the same host at matched **8-thread** parity (`RAYON_NUM_THREADS=8, OMP_NUM_THREADS=1` for CalChem; `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=8` for PySCF/REST; `%pal nprocs 8` for ORCA; `%NProcShared=8` for Gaussian 16).

## 0. Experimental Protocol (Same-Condition Eight Elements)

- **Host Hardware**: AMD Ryzen 7 9700X (8 active compute threads, 16 GB RAM) + NVIDIA GeForce RTX 5060 Ti 8 GiB (`sm_120`, Driver `591.86`).
- **Engines Evaluated**:
  1. **CalChem `v0.9.0` (CPU 8T & GPU 8T)** — benchmarks executed on `calchem_cli.exe` (`33,624,576` bytes, SHA256 `445FCFF7698E2BD863D00B35E9E4140E45DFB44FBFAE3703A5C710FA9B2D3A55`, `DUMPBIN_BAD_IMPORTS = 0`); final frozen release binary rebuilt after `#include <cstring>` Linux GCC/CUDA 12.4 parity and zero-warning `clippy -- -D warnings` cleanup (`33,623,040` bytes, SHA256 `F17F6DE8A295B1683A1D4360A0E38ADE06529A76FDD24A83C07F1C6A87DF40B2`, `NewerThanExeCount = 0`, verified `2.0e-13 Eh` cross-OS parity against WSL2 Linux `0e7b8297...2cc4`).
  2. **PySCF `2.15.1`** (`pyscf-dispersion 1.7.0`, `pyscf-properties 0.1.0`, `geometric 1.1.1`) — `xc='b3lypg'` matches Gaussian 16 / CalChem `b3lyp` (`VWN3/RPA`), `mol.cart=False` (`5D/7F/9G`).
  3. **ORCA `6.1.1`** (`NORI` for Exact-4c DFT comparisons, `RIJCOSX` for RIJCOSX comparisons, `def2/J`, `cc-pVTZ/C`). Note: ORCA `! B3LYP` uses `VWN5` (matches CalChem `--xc b3lyp5`), producing an expected absolute energy offset relative to `VWN3/RPA`.
  4. **Gaussian `16`** (`5D 7F Int(Grid=Fine) SCF(Tight,NoVarAcc)`).
  5. **REST `2026.1.1`** (WSL2 Linux, `OMP_NUM_THREADS=RAYON_NUM_THREADS=OPENBLAS_NUM_THREADS=8`, `def2-SVP` spheric with `def2-universal-jkfit`).
- **Basis & Grid**: Spherical harmonics (`5D/7F/9G`, `--spherical`) across `def2-*`, `cc-pV*Z`, and `6-31G(d,p)` cross-engine runs; DFT `Fine` grid (`grids.level=3` / `DefGrid2`).
- **GPU Telemetry Gate**: `gpu_kernel_invocations` (`gk`) and `gpu_fallback_invocations` (`fb`) are reported explicitly on every GPU entry. Non-zero fallbacks (`fb=1` observed on `S66 B3LYP-D3BJ/def2-TZVP`) are disclosed explicitly.

---

## 1. `GMTKN55` Representative Subset (10 Reactions across `G2RC/W4-11`, `BH76`, `ISO34`)

All reaction energies and barriers in **kcal/mol** evaluated on identical frozen geometries (`benchmarks/international_suite/geometries/gmtkn55/`).

### 1.1 Cross-Engine Reaction Energy Agreement (MAE / Max `|Δ|`, kcal/mol)

| Method / Basis | Comparison Pair | `n` | **MAE (kcal/mol)** | **Max `|Δ|` (kcal/mol)** | Notes |
|---|---|---:|---:|---:|---|
| `B3LYP-D3BJ/def2-TZVP` (closed-shell) | CalChem CPU vs PySCF `2.15.1` | 6 | **`0.0011`** | **`0.0020`** | Exact-4c `VWN3/RPA` parity |
| `B3LYP-D3BJ/def2-TZVP` (closed-shell) | CalChem CPU vs Gaussian `16` | 6 | **`0.0014`** | **`0.0030`** | Exact-4c `VWN3/RPA` parity |
| `B3LYP-D3BJ/def2-TZVP` (all 10) | CalChem CPU vs PySCF `2.15.1` | 10 | `0.0706` | `0.4550` | Max is `G2RC-3` (2× open-shell `O2` `VWN_RPA` vs `VWN3`) |
| `B3LYP-D3BJ/def2-TZVP` (all 10) | CalChem CPU vs Gaussian `16` | 10 | `0.0694` | `0.4437` | Max is `G2RC-3` (2× `O2` `-0.228 kcal/mol` each) |
| `r2SCAN-3c` (closed-shell) | CalChem CPU vs ORCA `6.1.1` | 6 | **`0.0285`** | **`0.0494`** | Built-in `D4` + `gCP` + `def2-mTZVPP` |
| `r2SCAN-3c` (all 10) | CalChem CPU vs ORCA `6.1.1` | 10 | `0.1677` | `0.9956` | Open-shell `G2RC-3` spin-density grid diff |
| `RI-MP2/cc-pVTZ` (`g`-shell `L=4`) | CalChem GPU vs ORCA `6.1.1` | 10 | **`0.0015`** | **`0.0039`** | Frozen-core, exact HF + `RI-MP2` |
| `RI-MP2/cc-pVTZ` (`g`-shell `L=4`) | CalChem GPU vs PySCF `2.15.1` | 10 | **`0.0157`** | **`0.0532`** | Exact vs `cc-pVTZ-ri` DF difference |
| `RI-CCSD(T)/cc-pVTZ` (`g`-shell, `--gpu`) | CalChem GPU vs PySCF `2.15.1` | 8 | **`0.0111`** | **`0.0301`** | RI vs canonical `CCSD(T)`, `fb=0` |
| `RI-CCSD(T)/cc-pVTZ` (`g`-shell, `--gpu`) | CalChem GPU vs ORCA `6.1.1` | 3 | **`0.0066`** | **`0.0081`** | ORCA timed out (`240s`) on 4 larger species |

### 1.2 Per-Reaction Results (kcal/mol)

| ID | Reaction | Ref (lit., est.) | CC `B3LYP-D3BJ` | G16 `B3LYP-D3BJ` | PySCF `B3LYP-D3BJ` | CC `r2SCAN-3c` | ORCA `r2SCAN-3c` | CC GPU `RI-MP2` | ORCA `RI-MP2` | CC GPU `RI-CCSD(T)` | PySCF `CCSD(T)` | ORCA `CCSD(T)` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `G2RC-1` | `H2 + F2 -> 2 HF` | -132.5 | -126.5794 | -126.5764 | -126.5774 | -128.7526 | -128.7032 | -138.3023 | -138.2996 | -130.6701 | -130.6934 | FAIL (`H2` rc) |
| `G2RC-2` | `CO + H2O -> CO2 + H2` | -6.5 | -15.4574 | -15.4596 | -15.4594 | -16.8673 | -16.8760 | -11.6810 | -11.6823 | -7.3737 | -7.3692 | FAIL (`H2` rc) |
| `G2RC-3` | `CH4 + 2 O2 -> CO2 + 2 H2O` | -194.0 | -174.4535 | -174.8972 | -174.9085 | -175.1078 | -174.1122 | -197.0365 | -197.0365 | -185.3200 | -185.3279 | -185.3274 |
| `G2RC-4` | `N2 + 3 H2 -> 2 NH3` | -39.0 | -37.9523 | -37.9513 | -37.9521 | -43.0340 | -43.0091 | -34.3752 | -34.3787 | -34.7792 | -34.8093 | FAIL (`H2` rc) |
| `BH76-1` | `H + N2O -> TS_H_N2O` | 18.1 | 24.7628 | 24.8436 | 24.8433 | 26.6471 | 26.4641 | 52.3554 | 52.3515 | TO (240s) | 35.6615 | TO (240s) |
| `BH76-2` | `H + HCl -> TS_H_HCl` | 5.5 | 0.7668 | 0.8737 | 0.8730 | -0.2391 | -0.3368 | 7.6956 | 7.6956 | 5.7963 | 5.8040 | 5.8044 |
| `BH76-3` | `OH + CH4 -> TS_OH_CH4` | 6.7 | 4.5341 | 4.4805 | 4.4761 | 3.2823 | 3.5120 | 11.5690 | 11.5694 | N/A | N/A | N/A |
| `ISO34-1` | `HCN -> HNC` | 15.1 | 14.1296 | 14.1293 | 14.1295 | 14.9019 | 14.9378 | 17.7942 | 17.7931 | 14.9197 | 14.9238 | 14.9240 |
| `ISO34-2` | `CH3CN -> CH3NC` | 23.8 | 23.3455 | 23.3448 | 23.3451 | 26.9319 | 26.9738 | 26.9562 | 26.9544 | 24.2438 | 24.2483 | TO (240s) |
| `ISO34-3` | `Propyne -> Allene` | 1.6 | -2.1266 | -2.1281 | -2.1283 | -3.3263 | -3.3162 | 4.5588 | 4.5590 | 1.1166 | 1.1096 | TO (240s) |

*Honest `RI-CCSD(T)/cc-pVTZ --gpu` wall-time highlights & gaps (`fb=0` on all 23 converged runs)*:
- **Closed-shell GPU wins**: `CH3CN` **`22.07 s`** (PySCF `23.55 s`, ORCA `>240 s`), `CH3NC` **`24.64 s`** (ORCA `155.71 s`), `Propyne` **`38.23 s`** (PySCF `125.49 s`, ORCA `>240 s`), `Allene` **`39.10 s`** (PySCF `91.65 s`, ORCA `>240 s`), `CO2` **`8.10 s`** (ORCA `12.64 s`).
- **Open-shell `UCCSD(T)` wall-time gaps**: `O2` (`199.04 s`), `CH3` (`87.97 s`), `TS_H_HCl` (`106.58 s`), and **`TS_H_N2O` (`TIMEOUT > 240 s`** vs PySCF `117.14 s`). Closed-shell `RCCSD(T)` GPU kernels are markedly more mature than open-shell `UCCSD(T)`.
- **TS geometry note**: `BH76-1/2/3` used frozen initial guesses rather than re-optimized saddle points, which accounts for the absolute barrier offset vs classical literature `V_f` while keeping cross-engine parity exact.

---

## 2. `S66` / `S22` Non-Covalent Interaction Subset (8 Dimers, 4 Classes)

Exact geometries and `CCSD(T)/CBS` references extracted verbatim from Psi4 `S66.py` (`S66-1`, `S66-5`, `S66-24`, `S66-25`, `S66-54`) and `S22.py` (`S22-4`, `S22-8`, `S22-9`). Policy: **BSSE-uncorrected** `E(AB) - E(A) - E(B)` evaluated identically across engines.

### 2.1 MAE / RMSE vs `CCSD(T)/CBS` & Cross-Engine Parity (kcal/mol)

| Method / Basis | Engine | MAE vs CBS | RMSE vs CBS | Cross-Engine MAE vs CalChem |
|---|---|---:|---:|---:|
| `r2SCAN-3c` | **CalChem CPU 8T** | **`0.1991`** | **`0.2978`** | — |
| `r2SCAN-3c` | ORCA `6.1.1` 8T | **`0.2018`** | **`0.2980`** | **`0.0068`** (`max = 0.0176`) |
| `SCS-MP2/cc-pVTZ` | **CalChem GPU 8T** (`fb=0`) | **`0.4874`** | **`0.5086`** | — |
| `SCS-MP2/cc-pVTZ` | ORCA `6.1.1` 8T | **`0.4873`** | **`0.5085`** | **`0.0003`** (`max = 0.0010`) |
| `SCS-MP2/cc-pVTZ` | PySCF `2.15.1` 8T | **`0.4818`** | **`0.5038`** | **`0.0108`** (`max = 0.0264`) |
| `B3LYP-D3BJ/def2-TZVP` | **CalChem GPU 8T** (`fb=1`*) | `0.6906` | `0.8239` | — |
| `B3LYP-D3BJ/def2-TZVP` | ORCA `6.1.1` 8T | `0.6550` | `0.7831` | `0.0410` (`max = 0.0812`) |
| `B3LYP-D3BJ/def2-TZVP` | PySCF `2.15.1` 8T | `0.7022` | `0.8314` | `0.0160` (`max = 0.0530`) |
| `RI-MP2/cc-pVTZ` | **CalChem GPU 8T** (`fb=0`) | `1.0917` | `1.3260` | — |
| `RI-MP2/cc-pVTZ` | ORCA `6.1.1` 8T | `1.0918` | `1.3260` | **`0.0002`** (`max = 0.0003`) |
| `RI-MP2/cc-pVTZ` | PySCF `2.15.1` 8T | `1.0823` | `1.3160` | **`0.0108`** (`max = 0.0266`) |

*\*Disclosed fallback: `S66 B3LYP-D3BJ/def2-TZVP` `--rijcosx --gpu` recorded `gpu_fallback_invocations = 1` per run (single fallback during setup/kernel dispatch); `RI-MP2`/`SCS-MP2` recorded `fb = 0` on every run.*

### 2.2 Selected Dimer Timings (Benzene dimer PD `24` at / Pyridine dimer `22` at, 8T)

- **`B3LYP-D3BJ/def2-TZVP` (`RIJCOSX`)**: CalChem GPU **`18.31 s` / `17.80 s`** vs ORCA `RIJCOSX` `27.59 s` / `23.54 s` vs PySCF exact-4c `199.97 s` / `198.58 s` (**1.51× / 1.32× faster than ORCA**).
- **`r2SCAN-3c`**: CalChem CPU **`6.48 s` / `6.23 s`** vs ORCA `6.31 s` / `6.73 s` (parity).
- **`RI-MP2/cc-pVTZ` (`g`-shell, `--direct` HF on CalChem/ORCA vs `DF-RHF` on PySCF)**: PySCF `18.09 s` / `18.02 s`, ORCA `130.67 s` / `120.29 s`, CalChem GPU `303.47 s` / `311.06 s` (honest gap: CalChem's `--direct` exact-4c HF + RI-MP2 lacks fused `DF-RHF` density-fitted Fock in `rmp2` mode here, making it 2.3–2.6× slower than ORCA and ~17× slower than PySCF `DF-RHF + MP2`).

---

## 3. `QUESTDB` Vertical Excitation Subset (6 Molecules, Singlet & Triplet)

### 3.1 `TD-B3LYP/def2-TZVP` (Full-LR, 4 Singlet + 4 Triplet, `fb = 0` on All 6 GPU Runs)

| Molecule | Lowest `S1` (eV): CC / ORCA / G16 | Lowest `T1` (eV): CC / ORCA / G16 | Wall Time (s): **CC GPU** / ORCA / G16 |
|---|---|---|---|
| `water` | `7.502` / `7.487` / `7.503` | `6.927` / `6.913` / `6.931` | **`1.22`** / `32.22` / `5.45` |
| `formaldehyde` | **`3.978`** / `3.976` / **`3.978`** | `3.234` / `3.232` / `3.239` | **`1.20`** / `2.93` / `7.67` |
| `ethene` | `7.664` / `8.067`* / `7.665` | `4.002` / `4.007` / `4.022` | **`1.58`** / `2.77` / `8.74` |
| `acrolein` | **`3.588`** / `3.587` / **`3.588`** | `3.009` / `3.009` / `3.013` | **`7.62`** / `13.67` / `44.38` |
| `pyrrole` | **`5.490`** / `5.475` / **`5.490`** | `4.060` / `4.064` / `4.073` | **`16.53`** / `25.54` / `44.75` |
| `thiophene` | `5.749` / `5.748` / `5.750` | `3.572` / `3.575` / `3.585` | **`17.15`** / `28.27` / `42.55` |

*\*Note: CalChem matches Gaussian 16 to **`<= 0.001 eV` on all 6 singlet `S1` states** (`0.000 eV` on formaldehyde, acrolein, pyrrole). ORCA `! B3LYP` `VWN5` slightly shifts ethene's close-lying singlet roots. PySCF `TD-B3LYP/def2-TZVP` batch timed out at `600s` (not printed).*

### 3.2 `RI-ADC(2)/def2-SVP --gpu` (`fb = 0` on All 6 Runs)

| Molecule | `S1`–`S4` (eV) | Wall Time (s) | GPU Kernels (`gk`) / Fallbacks (`fb`) |
|---|---|---:|---|
| `water` | `8.224, 10.401, 10.815, 13.030` | `4.50` | `1,031 / 0` |
| `formaldehyde` | `4.033, 8.253, 9.414, 9.871` | **`0.45`** | `1,218 / 0` |
| `ethene` | `8.823, 9.023, 9.474, 9.923` | **`0.41`** | `901 / 0` |
| `acrolein` | `3.586, 7.182, 7.216, 8.338` | **`0.79`** | `8,566 / 0` |
| `pyrrole` | `6.491, 7.000, 7.043, 7.885` | **`0.79`** | `1,462 / 0` |
| `thiophene` | `5.769, 6.490, 7.866, 7.938` | **`0.81`** | `1,623 / 0` |

### 3.3 `SA2-CASSCF + SC-NEVPT2/def2-SVP` (`fb = 0` on All 3 GPU Runs)

| Molecule & Active Space | CalChem GPU `S0 / S1` (Eh) | ORCA `6.1.1` `S0 / S1` (Eh) | `ΔE` (`S0 / S1`, Eh) | Wall (s): **CC GPU** / ORCA |
|---|---|---|---|---|
| `water` `(6e, 5o)` SA2 | `-76.15424739 / -75.84872548` | `-76.15424338 / -75.84865102` | `4.0e-6 / 7.4e-5` | **`1.30`** / `31.99` (**24.6× faster**) |
| `ethene` `(2e, 2o)` SA2 | `-78.25527084 / -77.93860285` | `-78.25527019 / -77.93860265` | **`6.5e-7 / 2.0e-7`** | `3.45` / `1.27` |
| `formaldehyde` `(4e, 4o)` SA2 | `-114.08912523 / -113.93217417` (`Δ=4.271 eV`) | `rc=126` (CASSCF not converged) | PySCF CASCI: `-114.094158 / -113.955698` (`Δ=3.768 eV`, `3.33s`) | **`7.24`** / `N/A` |

---

## 4. Five-Engine Full-Dimension Same-Host Cross-Comparison (8T vs 8T)

| Workload (Frozen Geometry) | **CalChem CPU 8T** | **CalChem GPU 8T** (`fb`) | **PySCF `2.15.1` 8T** | **ORCA `6.1.1` 8T** | **Gaussian `16` 8T** | **REST `2026.1.1` 8T** | Accuracy / Notes |
|---|---|---|---|---|---|---|---|
| `Caffeine` (24 at) `B3LYP-D3BJ/6-31G(d,p)` SP | **`7.92 s`** (`RIJCOSX`) | **`2.30 s`** (`fb=0`) | `55.50 s` (Exact-4c) | — | — | — | `E = -680.417995` vs G16 `-680.417799` |
| `Caffeine` (24 at) `B3LYP-D3BJ/6-31G(d,p)` Grad | **`15.89 s`** (`RIJCOSX`) | **`6.55 s`** (`fb=0`) | `85.16 s` (Exact-4c) | `45.63 s` (`RIJCOSX`) | `30.43 s` (Exact-4c) | `N/A` | CC CPU **1.9× faster than G16**, GPU **4.6× G16 / 7.0× ORCA** |
| `Caffeine` (24 at) `B3LYP/def2-SVP` SP | **`15.96 s`** (`RIJCOSX`) | **`3.08 s`** (`fb=0`) | — | — | — | `39.52 s` (`RI-JK`) | CC CPU **2.48× REST**, GPU **12.8× REST** |
| `1_DNTT` (36 at) `B3LYP/6-31G(d,p)` Grad | `56.68 s` (`RIJCOSX`) | **`17.76 s`** (`fb=0`) | `89.38 s` (`DF-RKS`) | `66.27 s` (`RIJCOSX`) | `41.53 s` (Exact-4c) | `N/A` | CC GPU **2.34× G16 / 3.73× ORCA** |
| `1_DNTT` (36 at) `B3LYP/def2-SVP` SP | **`43.21 s`** (`RIJCOSX`) | **`6.23 s`** (`fb=0`) | — | — | — | `128.15 s` (`RI-JK`) | CC CPU **2.97× REST**, GPU **20.6× REST** |
| `C4H4S` (9 at) `RI-CCSD(T)/cc-pVDZ` | — | `16.54 s` (`fb=0`) | **`9.76 s`** | `43.93 s` | `N/A` | `N/A` | `-552.046109` vs ORCA `-552.045305` (RI vs Exact) |
| `Benzene` (12 at) `RI-CCSD(T)/cc-pVDZ` | — | `30.27 s` (`fb=0`) | **`23.94 s`** | `76.94 s` | `N/A` | `N/A` | `-231.581627` vs ORCA `-231.581075` |
| `C4H4S` (9 at) `RI-CCSD(T)/cc-pVTZ` (`g`-shell) | — | **`339.36 s`** (`fb=0`) | **TO (`>360 s`)** | **TO (`>360 s`)** | `N/A` | `N/A` | **Only CalChem GPU finished** (`-552.261964 Eh`) |
| `CH3Br` (5 at) `SFX2C-1e` `RHF/def2-SVP` | **`1.22 s`** | — | `2.29 s` | `19.18 s` | `N/A` (DKH2) | `N/A` | **`1.88e-7 Eh` vs PySCF**, `3.04e-6 Eh` vs ORCA |
| `Caffeine` (24 at) `GIAO NMR` `B3LYP/6-31G(d,p)` | — | `169.08 s` (`gk=31, fb=0`) | `113.36 s` | `59.02 s` | **`36.46 s`** | `N/A` | **Honest gap**: 4.6× slower than G16 (2e GIAO on CPU) |
| `C4H4S+` (9 at) `EPR` `UB3LYP/def2-SVP` | — | `107.18 s` (`gk=110, fb=0`) | `N/A` | **`30.14 s`** | `N/A` | `N/A` | `gRMC`: `-193.50` vs `-193.4 ppm`; `g_iso`: `2.008899` vs `2.008525` |

*Additional disclosed failures/boundaries*:
- `Caffeine Opt` capped at `--opt-max-cycles 25` cleanly saved its partial checkpoint (`E=-680.423257 Eh`, `max_force=5.31e-4 Eh/Bohr`) and exited non-zero as requested by the iteration limit.
- `HI` `SFX2C-1e` with `cc-pVDZ` failed cleanly pre-SCF across all 3 engines because `cc-pVDZ` omits iodine (`Z=53`); all-electron iodine `X2C` requires `--basis-file` (`x2c-SVPall` / `ANO-RCC`).

---

## 5. 22-Feature Five-Engine Capability Matrix

| # | Capability | **CalChem `v0.9.0`** | **PySCF `2.15.1`** | **ORCA `6.1.1`** | **Gaussian `16`** | **REST `2026.1.1`** |
|---:|---|:---:|:---:|:---:|:---:|:---:|
| 1 | RHF / UHF / RKS / UKS + Meta-GGA | Yes | Yes | Yes | Yes | Yes |
| 2 | `RI-J` / `RIJCOSX` Hybrid Exchange | Yes (CPU/GPU) | DF / SGX | Yes | RI-J (pure) | RI-JK |
| 3 | `r2SCAN-3c` Composite Method | Yes (native) | Plugin/manual | Yes | No | No |
| 4 | Empirical Dispersion (`D3BJ` / `D4`) | Yes (`D3BJ`/`D4`) | Via ext. pkg | Yes | `D3BJ` | `D3` |
| 5 | External `.gbs` / MolSSI BSE `.json` | Yes | Yes | Yes | `Gen` | File path |
| 6 | Spherical `g`-shell (`L=4`, `cc-pVTZ`) | Yes | Yes | Yes | Yes | Yes |
| 7 | Heavy-Element `def2-ECP` | Yes | Yes | Yes | Yes | Limited |
| 8 | `RI-MP2` / `SCS-MP2` (GPU) | Yes (GPU) | CPU (GPU4PySCF ext) | CPU | No (`MP2` only) | CPU |
| 9 | Double-Hybrids (`B2PLYP` / `wB2PLYP`) | Yes | Manual | Yes | `B2PLYP` | Yes |
| 10 | `RI-CCSD(T)` (`L=4`, GPU) | Yes (GPU) | CPU (canonical) | CPU | `CCSD(T)` | Partial |
| 11 | String `FCI` / `CASSCF` / `SA-CASSCF` | Yes | Yes | Yes | `CAS` | No (`N/A`) |
| 12 | `SC-NEVPT2` (Multi-state, GPU) | Yes (GPU) | Yes (CASCI) | Yes | No | No (`N/A`) |
| 13 | Full-LR `TD-DFT` (Closed + Open Shell) | Yes (CPU/GPU) | Yes | Yes | Yes | No (`N/A`) |
| 14 | `RI-ADC(2)` / `SOS-ADC(2)` (GPU) | Yes (GPU) | No (EOM-CC) | No (`STEOM`/`ADC2` ext) | No | No (`N/A`) |
| 15 | `SFX2C-1e` All-Electron Scalar Relativity | Yes (SP/prop) | Yes (+grad) | Yes (+grad) | `DKH2`/`X2C` | No (`N/A`) |
| 16 | `GIAO NMR` Chemical Shielding | Yes (CPU 2e) | Yes | Yes | Yes | No (`N/A`) |
| 17 | `EPR` `g`-Tensor & Hyperfine `A` | Yes (GPU CPKS) | Testing (`prop`) | Yes | Partial | No (`N/A`) |
| 18 | Analytic Nuclear Gradients & Hessians | Yes (DFT/MP2) | Yes (wider) | Yes (wider) | Yes (widest) | DFT grad |
| 19 | `CI-NEB` / `NEB-TS` / `BO-AIMD` | Yes | Via geomeTRIC/ASE | Yes | `IRC`/`BOMD` | No |
| 20 | `CIF` Crystal Embedding / `QM/MM` | Yes | Manual | Yes (`QM/MM`) | `ONIOM` | No |
| 21 | Native Zero-C-Dep Single-Binary Dynamic CUDA | **Yes (Win+Linux)** | No (`Python+C`) | No (closed bin) | No (closed bin) | No (`libcint`/`libxc`) |
| 22 | Periodic Boundary Conditions (PBC Solids) | **No** | Yes | No | Yes (`PBC`) | No |

---

## 6. Objective Strengths, Gaps & Positioning

**Where CalChem `v0.9.0` demonstrably leads on this host**:
- **Architecture & Distribution**: Pure Rust zero-C-dependency single binary (`33.6 MB` Windows, dynamic `nvcuda.dll`/`libcuda.so.1` loading, **0 hard CUDA DLL/so imports**), zero runtime Python/libcint/libxc dependency — decisively outperforming `REST 2026.1.1` in both capability breadth (22 vs ~8) and SCF speed (`2.5–3.0×` pure CPU, **`12.8–20.6×` GPU**).
- **Consumer 8 GB GPU `RIJCOSX` / `TD-DFT` / `RI-ADC(2)` / `RI-CCSD(T)` / `SC-NEVPT2`**: Single-binary RTX 5060 Ti acceleration beats `ORCA 6.1.1`, `Gaussian 16`, and `PySCF 2.15.1` on `Caffeine`/`1_DNTT` `RIJCOSX` gradients, all 6 `QUESTDB` `TD-B3LYP/def2-TZVP` excitations, `water (6,5) SC-NEVPT2` (`24.6×` faster than ORCA), and closed-shell `RI-CCSD(T)/cc-pVTZ` (`C4H4S` converged where ORCA & PySCF timed out at `360 s`).
- **Contract-First Ecosystem**: Built-in `--qcschema`, UTF-8 BOM/multi-frame `.xyz`, strict fail-fast validation, native `ASE` + `GROMACS-to-QM/MM` bridges, and Multiwfn-verified `.fchk`/NTO exports for OPV workflows.

**Where incumbent giants (`PySCF`, `ORCA`, `Gaussian 16`) remain stronger today**:
- **Magnetic Response & Open-Shell Correlation Speed**: `Caffeine GIAO NMR` (`169.1 s` GPU vs G16 `36.5 s` / ORCA `59.0 s`), `C4H4S+ EPR` (`107.2 s` GPU vs ORCA `30.1 s`), and open-shell `UCCSD(T)/cc-pVTZ` (`TS_H_N2O` timeout > `240 s` vs PySCF `117.1 s`).
- **Density-Fitted `RHF` before `RI-MP2`**: `PySCF` `DF-RHF + MP2` runs ~`17×` faster than CalChem `--direct` `RHF + RI-MP2` on `Benzene`/`Pyridine` dimers at `cc-pVTZ`.
- **Analytic Derivative Breadth & PBC**: `SFX2C-1e`, `CCSD(T)`, `CASSCF/NEVPT2`, and `TD-DFT` triplet/open-shell analytic nuclear gradients are not yet implemented; periodic solids (PBC) and spin-orbit two-component `X2C` are out of scope.
