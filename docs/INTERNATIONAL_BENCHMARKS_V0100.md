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

## 4. `v0.10.0` Frozen Binary Re-Verification (`7E282535...`)

- **Frozen binary**: `target/release/calchem_cli.exe` (`39,849,472` bytes)
- **SHA256**: `7E282535574F4D1B10A3A6679D4751560C879EF74A44A2931C7E79B315C675FA`
- **Version / Drift / Imports**: `calchem_cli 0.10.0`, `NewerThanExeCount = 0`, `DUMPBIN_BAD_IMPORTS = 0`
- **Lint & Tests**: `clippy -p calchem-scf -p calchem-cli --all-targets -- -D warnings` = `0 errors, 0 warnings`; `cargo test --release -p calchem-scf` = `16 suites, 69 passed, 0 failed, 1 ignored` (incl. `test_dlpno_disk_streamed_b_ab_parity_and_cleanup` `< 1e-12 Eh` parity & RAII cleanup); prior full workspace Release test = `80 suites, 398 passed, 0 failed, 1 ignored`.
- **P0-1 `DLPNO-CCSD(T0) TightPNO --spherical --df-scf --gpu` (OOM ELIMINATED; `(T0)` wall > 4200 s)**:
  - `s66_benzene_dimer_pd_gpu_AB`: `build_ccsd_prep` `PM` dropped `18,848.6 MiB` → `11,060.0 MiB` (`-7.79 GiB`), peak `WS = 5,135.8 MiB` (`-4.80 GiB` vs CPU `9,932 MiB`), peak `PM = 14,653.3 MiB`. All 17 CCSD iterations converged cleanly with zero OOM (`E_strong = -1.9273745114 Eh`, `dE = 7.13e-9`, bit-exact vs CPU 8T). Hit `4,200 s` script timeout inside `(T0)` (`rc = -9`, `scratch_leftovers = []`).
  - `s66_pyridine_dimer_gpu_AB`: peak `WS = 5,753.6 MiB` (`-4.17 GiB` vs CPU `9,928 MiB`), peak `PM = 14,415.4 MiB`. All 20 CCSD iterations converged cleanly with zero OOM (`E_strong = -1.9864946099 Eh`, `dE = 4.53e-9`, bit-exact vs CPU 8T). Hit `4,200 s` script timeout inside `(T0)` (`rc = -9`, `scratch_leftovers = []`).
- **Quick Regression on `7E282535...` (3/3 PASS)**: `AuH_dzp_snso` (`2.88 s`, `rc=0`, `-18969.741037 Eh`), `TlH_dzp_snso` (`3.14 s`, `rc=0`, `-20217.037917 Eh`), `df_rhf_ri_mp2_bz_dimer` (`3.31 s`, `rc=0`, `gk=740, fb=0`, `-462.679176 Eh`).
- **Prior `147262FA...` Full Gates**: M1 smoke `5/5 PASS (fb=0)`; P0-2 `2C-X2C snso` `4/4 PASS`; `compute-sanitizer` `memcheck`/`initcheck` `0 errors` on `dlpno_h2o_gpu` and `x2c_HI_gpu` (`pbc_diamond` timed out at `300 s`); Clean-room E2E (CJK + spaces path) `15/15 PASS`.
