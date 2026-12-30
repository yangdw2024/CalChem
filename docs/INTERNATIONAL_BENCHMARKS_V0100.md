# CalChem `v0.10.0` Verified Benchmarks & Honest Boundaries (`M1`–`M4`)

> **Date**: 2026-12-30  
> **Hardware**: AMD Ryzen 7 9700X (8 compute threads capped: `RAYON_NUM_THREADS=8`, `OMP_NUM_THREADS=1`, 16 GB host RAM) + NVIDIA RTX 5060 Ti 8 GiB VRAM (`sm_120`).  
> **Important comparison rule**: Pure CPU (`8T`) results are separated from `8T + GPU` results. Never mix GPU timings against competitor CPU timings.

---

## 1. M1 Verified Core Benchmarks (Same-Host Reference Parity)

| Benchmark | Method / Basis | CalChem Mode | Verified Result | Notes |
| --- | --- | --- | --- | --- |
| `benzene_dimer_pd` | `DF-RHF / RI-MP2` | `8T` | `24.17 s`, `ΔE_int = -0.0022 kcal/mol` | Matches reference engine |
| `TS_H_N2O` | `UCCSD(T)` | `8T` | `55.97 s` | Prior v0.9.0 timed out at 240 s |
| `Caffeine` NMR | `GIAO NMR` (`6-31G(d,p)`) | `8T` | `27.52 s` (Fine) / `34.57 s` (UF), `0.0005 ppm` vs PySCF | Prior v0.9.0 was 169.1 s |
| `C4H4S` EPR | `EPR g-tensor` | `8T` | `5.86 s` | Prior v0.9.0 was 107.2 s |
| `L=3` 3c kernel | `TZVP` DF/RI | `8T + GPU` | `fb = 0` | Dynamic CUDA kernel path |
| `opv-params` | `opv.qc_couplings.v1` | `8T` | Schema verified | Direct DynaMol handoff |

---

## 2. M4 `2C-X2C` Spin-Orbit Coupling (Experimental / Preview, `dzp-dkh`, `8T` CPU)

Source logs: `$BENCHMARK_ROOT/v100_m4/gate2_x2c/*.json`.

| System | Mode | Converged | Total Energy (`Eh`) | HOMO SOC Split (`cm⁻¹`) | 2e Corr Norm | Wall (`s`) |
| --- | --- | --- | --- | --- | --- | --- |
| `HI_dzp_1e` | `1e` | `true` | `-7107.370045` | `5396.05` | `0.000` | `1.67` |
| `HI_dzp_snso` | `snso` | `true` | `-7107.322851` | `5208.76` | `0.572` | `1.85` |
| `HI_dzp_amf` | `amf` | `true` | `-7107.308999` | `5060.98` | `0.915` | `126.22` |
| `I2_dzp_1e` | `1e` | `true` | `-14213.591014` | `4662.30` | `0.000` | `3.49` |
| `I2_dzp_snso` | `snso` | `true` | `-14213.496534` | `4540.57` | `0.809` | `3.52` |
| `AuH_dzp_1e` | `1e` | `true` | `-18969.755968` | `14572.61` | `0.000` | `2.72` |
| `AuH_dzp_snso` | `snso` | `true` | `-18969.741037` | `14831.18` | `2.054` | `2.90` |
| `TlH_dzp_1e` | `1e` | `true` | `-20217.534441` | `46713.06` | `0.000` | `2.89` |
| `TlH_dzp_snso` | `snso` | `true` | `-20217.037917` | `46716.86` | `2.559` | `2.86` |

- `1e` SOC matches PySCF and runs `~4.7×` faster.
- Post-decoupling `SNSO` removes the previous 6th-row `Non-positive eigenvalue` crash on `AuH` and `TlH`; `v0.10.0` additionally adds pre-`herm_inv_sqrt` positive-definiteness and conditioning guards.
- Known gap: `amfX2C` 2e atomic mean-field screening is slow (`HI` `126.22 s`); heavy-element PBE grids show `mEh`-level residuals.

---

## 3. Experimental / Preview Boundaries (`v0.10.0` Honest Disclosure)

- **`PBC` (`RSGDF` / Bands / DOS)**: Insulator/molecular crystal single points, bands, and DOS only (no periodic gradients, stress, or `HSE06`). Pure CPU 8T is currently `1.5×–10.5×` slower than PySCF 8T. `--gpu` helps on larger multi-k molecular crystals (e.g., naphthalene `2×2×1` `2.83×`).
- **`DLPNO-CCSD(T0)`**: Dynamic memory-budgeted PPL batching (`P0-1`) eliminates the `TightPNO --gpu` host OOM on `s66_benzene_dimer_pd` and `s66_pyridine_dimer`. Pure CPU 8T outperforms ORCA; GPU speedup on 24–36 atom systems is modest (`1.10×–1.21×`). `TightPNO` retains `~-0.30 kcal/mol` residual on π-π dimers.
- **`MECP` / `SA-CASSCF`**: Hetero-spin small-molecule MECP is verified; same-spin conical intersections lack analytic NACV, and `MECP` lacks `--root-track` for dense crossings. `SFX2C-1e` UKS analytic gradients retain `~6e-5 Eh/Bohr` residual (`ch2br_uks`).

---

## 4. `v0.10.0` Frozen Binary Re-Verification (`147262FA...`)

- **Frozen binary**: `target/release/calchem_cli.exe` (`39,787,520` bytes)
- **SHA256**: `147262FA408DCF5C7E32F0390E8DA3D3E6052A5906BD84CEBB9EC1FE52DBED68`
- **Version / Drift / Imports**: `calchem_cli 0.10.0`, `NewerThanExeCount = 0`, `DUMPBIN_BAD_IMPORTS = 0`
- **Lint & Tests**: `clippy` CUDA & `no_cuda` `-D warnings` = `0 errors, 0 warnings`; Release workspace tests = `80 suites, 398 passed, 0 failed, 1 ignored` (`profile_60atom_pm6_l8bo_cluster_stages`).
- **P0-2 `2C-X2C snso` (4/4 PASS)**: `AuH` (`-18969.741037`, `14831.18 cm⁻¹`, `6.00 s`), `TlH` (`-20217.037917`, `46716.86 cm⁻¹`, `3.39 s`), `HI` (`-7107.322851`, `5208.76 cm⁻¹`, `1.94 s`), `I2` (`-14213.496534`, `4540.57 cm⁻¹`, `4.07 s`).
- **P0-1 `DLPNO-CCSD(T0) TightPNO --spherical --df-scf --gpu` (PARTIAL / HONEST LIMIT)**:
  - Dynamic `ppl_batch` budget (`192 MiB` GPU / `384 MiB` CPU) + `raw_pao_pao` GPU cap (`256 MiB`) + pre-iteration `CalcError::ResourceLimit` guard implemented and unit-tested.
  - On this 16 GB RAM host, `s66_benzene_dimer_pd_gpu_AB` still hits host commit exhaustion (`rc=3221226505`): `diag_pm.py` measured `PM = 7.47 GiB` after CUDA/DF-SCF init (`t=4.4 s`), `10.25 GiB` at end of `dlpno-mp2` (`t=37.8 s`), and **`18.85 GiB`** (`+8.60 GiB` in 2.8 s) inside `build_ccsd_prep` (`raw_ab_strong`/`b_ab_pno` holding all 422 Strong pairs in `f64`). Full resolution requires disk-backed/streamed `b_ab_pno` (tracked for `M5/M6`).
- **M1 Smoke (5/5 PASS, `fb=0`)**: `df_rhf_ri_mp2_bz_dimer` (`3.26 s`, `gk=740`), `giao_nmr_thiophene` (`2.06 s`, `gk=11`), `epr_ch3_rad` (`0.50 s`, `gk=73`), `l3_tzvp_water` (`0.46 s`, `gk=68`), `opv_params_h2o_dimer` (`2.51 s`).
- **`compute-sanitizer`**: `memcheck` & `initcheck` `0 errors` on `dlpno_h2o_gpu` and `x2c_HI_gpu`; `pbc_diamond` timed out at `300 s` under sanitizer instrumentation.
- **Clean-room E2E (CJK + spaces path)**: `15/15 PASS` (incl. `Multiwfn 3.8` `.fchk` load & 3-tier CUDA fallback).
