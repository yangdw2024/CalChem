# CalChem

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24931948.svg)](https://doi.org/10.5281/zenodo.24931948)
[![Release](https://img.shields.io/github/v/release/yangdw2024/CalChem?style=flat-square&color=2563eb&label=Release)](https://github.com/yangdw2024/CalChem/releases) [![CI](https://img.shields.io/github/actions/workflow/status/yangdw2024/CalChem/ci.yml?branch=master&style=flat-square&logo=githubactions&logoColor=white&label=CI)](https://github.com/yangdw2024/CalChem/actions/workflows/ci.yml) [![Website](https://img.shields.io/badge/Website-Live_Portal-2563eb?style=flat-square&logo=githubpages&logoColor=white)](https://yangdw2024.github.io/CalChem/) [![License](https://img.shields.io/github/license/yangdw2024/CalChem?style=flat-square)](LICENSE) [![Platform](https://img.shields.io/badge/platform-Windows_%7C_macOS_%7C_Linux-475569?style=flat-square)](https://yangdw2024.github.io/CalChem/)

Pure Rust (+ optional CUDA) quantum chemistry CLI engine for molecular SCF, gradients, geometry optimization, harmonic frequencies, TD-DFT, and continuum solvation.

![CalChem Pure-Rust B3LYP/6-31G(d) H2O SCF Live Demo (78.5 ms)](docs/media/demo.gif)

> **Current Release (`v0.5.0`)**: Native pure Rust (+ optional multi-architecture CUDA `sm_80/86/89/90/120` + PTX fallback) `calchem_cli` engine paired with a strict fail-fast zero-Python Node.js CLI wrapper (`@yangdw2024/calchem@0.5.0` in `npm/`).
> - Frozen `v0.5.0` Windows Release binary (`target/release/calchem_cli.exe`, `27,257,344` bytes): SHA256 `A826B3493ACBE2C7CA9380D3F9013FA770B1721ADEC577E9FEE7FB1B7DC8BBAE`
> - All 14 `crates/*/Cargo.toml` manifests and `npm/package.json` are aligned cleanly at `0.5.0`.

---

## Architecture

CalChem is organized as a 14-crate Cargo workspace:

| Crate | Responsibility |
|---|---|
| `calchem-model` | Molecule, atom, SCF options, diagnostics, error types |
| `calchem-basis` | Embedded MolSSI BSE basis sets (`sto-3g`, `6-31g`, `6-31g(d)`, `6-31g(d,p)`, `6-31+g(d,p)`, `6-311g(d,p)`, `6-311+g(d,p)`, `def2-svp`, `def2-svpd`, `def2-tzvp`, `lanl2dz`, `lanl2dzdp`, `def2-universal-jfit`) & Schlegel-Frisch `5D/7F` projection |
| `calchem-tensor` | Dense matrices, symmetric/canonical orthogonalizers, Loewner metric, eigensolvers, tensor primitives |
| `calchem-int` | Obara-Saika & F-shell Direct-4c ERIs, range-separated ERIs, Schwarz screening, RI-J (`auto-jfit` / `def2-jfit-f`), COSX semi-numerical grids & overlap fit, batched TD-DFT contractions |
| `calchem-dft` | Stratmann-Scuseria-Frisch `SSF` Lebedev/Euler-Maclaurin grids, spin-polarized XC (`SVWN5`, `BLYP`, `PBE`, `B3LYP`, `B3LYP5`, `PBE0`, `CAM-B3LYP`, `wB97X`, `wB97X-D`), batched $F_{\text{xc}}$, two-body D3(BJ)/D3(0) dispersion |
| `calchem-scf` | RHF, UHF, RKS, UKS drivers, canonical orthogonalization (`--lindep`), Seeger-Pople stability, SAD guess, drift-bounded incremental ΔP Fock, DIIS (with disk spill) |
| `calchem-grad` | Gas-phase analytical nuclear gradients (RHF/UHF/RKS/UKS + ECP/RI-J/RIJCOSX/range-separated/D3 + GPU offloading) |
| `calchem-vib` | Numerical harmonic Hessian, vibrational frequencies, rigid-rotor harmonic thermochemistry, displacement checkpoints |
| `calchem-opt` | Delocalized Internal Coordinates (`DLC`) BFGS + Cartesian fallback, wavefunction/guess reuse, atomic checkpoints & `--resume` |
| `calchem-prop` | Population/multipole/MO grid property analysis |
| `calchem-solv` | SCRF (`C-PCM`, `COSMO`, `IEF-PCM`, `SMD`, `Onsager`), exact analytical solvation gradients, and closed-shell LR-PCM / SMD TD-DFT (non-eq $\varepsilon_\infty=n^2$ & eq $\varepsilon_0$) |
| `calchem-tddft` | Batched AO-Direct and stored-ERI TDA / Full-LR (RPA) Davidson excited-state solver + external singlet response kernel hook |
| `calchem-cuda` | Optional multi-arch FP64 CUDA kernels (`cuda_kernels.cu`, `direct_fock.cu`) for Direct-4c through `L <= 3` F-shells, RI-J 3c, `RIJCOSX`, TD-DFT batching, analytical gradients, and DFT $V_{\text{xc}}$ grids |
| `calchem-cli` | Native `calchem_cli` binary (`.xyz` / `.gjf` input, structured atomic JSON output, `--gpu` telemetry) |

---

## Build & Test

Workspace resource discipline caps active threads at `<= 8` (`RAYON_NUM_THREADS=4`, `OMP_NUM_THREADS=1`):

```powershell
$env:RAYON_NUM_THREADS = "8"
$env:OMP_NUM_THREADS = "1"

# Full Rust workspace test suite (serial execution recommended with GPU tests)
cargo test --workspace --no-fail-fast -- --test-threads=1

# Static lints across all workspace targets
cargo clippy --workspace --all-targets

# Python contract verification tests
python -m unittest discover -s scripts -p "test_*.py" -v

# Build release native CLI binary (multi-arch CUDA fatbin)
cargo build --release -p calchem-cli
```

On `v0.5.0`:
- `cargo test --workspace --no-fail-fast -- --test-threads=1` (with `cosx_gradient` additionally verified in `--release`): **260 passed, 0 failed, 1 ignored** across **78** test targets (`profile_60atom_pm6_l8bo_cluster_stages` is explicitly `#[ignore]`).
- `cargo clippy --workspace --all-targets`: **exit 0** (`0` errors).
- `scripts/test_verify_calchem_job.py`: **2 passed, 0 failed**.

---

## CLI Usage

```bash
# Exact-4c Direct RKS B3LYP-D3(BJ)/6-31G(d,p) single-point on Fine grid (8 CPU threads)
calchem_cli caffeine.xyz --task energy --threads 8 --method rks --xc b3lyp --basis "6-31g(d,p)" --grid fine --direct --disp d3bj --json --out result.json

# RI-J single-point with optional CUDA GPU acceleration (--gpu)
calchem_cli caffeine.xyz --task energy --threads 8 --method rks --xc b3lyp --basis "6-31g(d,p)" --grid fine --direct --rij --aux-basis auto-jfit --disp d3bj --gpu --json --out result.json

# Full-LR singlet TD-DFT (batched AO-Direct exact Coulomb)
calchem_cli caffeine.xyz --task tddft --threads 8 --method rks --xc b3lyp --basis "6-31g(d,p)" --grid fine --direct --disp d3bj --td-mode lr --spin singlet --nstates 5 --json --out tddft.json

# Solution-phase LR-PCM / SMD TD-DFT (non-equilibrium optical dielectric n^2 by default; add --solv-eq for eps_0)
calchem_cli mol.xyz --task tddft --threads 8 --method rks --xc b3lyp --basis "6-31g(d,p)" --grid fine --direct --gpu --solv smd --solvent chloroform --td-mode lr --spin singlet --nstates 3 --json --out solv_td.json

# RIJCOSX semi-numerical exchange with analytical gradient (--cosx with --rij)
calchem_cli mol.xyz --task grad --threads 8 --method rks --xc b3lyp --basis "6-31g(d,p)" --grid ultrafine --rij --cosx --disp d3bj --json --out grad_cosx.json

# Diffuse basis with 5D/7F spherical projection and canonical orthogonalization
calchem_cli mol.xyz --task energy --threads 8 --method rks --xc b3lyp --basis "6-311+g(d,p)" --spherical --lindep 1e-6 --grid ultrafine --direct --gpu --json --out diffuse.json

# Geometry optimization (Delocalized Internal Coordinates by default) with checkpoint & resume
calchem_cli mol.xyz --task opt --threads 4 --method rks --xc b3lyp --basis "6-31g(d)" --grid fine --checkpoint opt.ckpt.json --json --out opt.json
```

---

## Verified `v0.5.0` Milestone Highlights vs Same-Machine Gaussian 16 (`8T` CPU)

Hardware: AMD Ryzen 7 9700X (`8` threads) + RTX 5060 Ti 8 GiB (`--gpu`, `gpu_fallback_invocations = 0` on every GPU run).

| Milestone & System | Basis / Method / Integral | **CalChem `v0.5.0` Wall & Accuracy** | G16 `8T` CPU Ref | Status |
|---|---|---|---|---|
| **M1 · F-shell GPU**: `Naphthalene` (`18` at) | `def2-TZVP (5D/7F)` / `B3LYP` / `Direct4c` | **`43.42 s`** (`120.8×` vs `v0.4.0` `5,243.9 s`), `ΔE = -0.0009 kcal/mol` (`k=57, fb=0`) | `27.50 s` (`1.58×` slower) | **PASS** |
| **M1 · F-shell GPU**: `Caffeine` (`24` at, `564` sph) | `def2-TZVP (5D/7F)` / `B3LYP` / `Direct4c` | **`124.65 s`** (`ΔE = -0.0007 kcal/mol`, `k=66, fb=0`) | `213.70 s` (`1.71×` faster) | **PASS** |
| **M1 · GPU**: `1_DNTT` (`36` at, `428` sph) | `def2-SVP (5D/7F)` / `B3LYP` / `Direct4c` | **`23.49 s`** (`ΔE = +0.0038 kcal/mol`, `k=63, fb=0`) | `46.00 s` (`1.96×` faster) | **PASS** |
| **M2 · `RIJCOSX` GPU**: `1_DNTT` 4-pt $\lambda_+$ (`428` AO) | `6-31G(d,p)` / `B3LYP` / `RIJCOSX` | **`142.96 s`** (`2.17×` vs `v0.4.0` `310.56 s`), `λ+ = 0.1304 eV` (`max\|ΔE\| = 0.097 kcal/mol`, `fb=0`) | — | **PASS** |
| **M2 · `RIJCOSX` GPU**: `2_DATT` 4-pt $\lambda_+$ (`568` AO) | `6-31G(d,p)` / `B3LYP` / `RIJCOSX` | **`283.14 s`** (`3.65×` vs `v0.4.0` `1,033.45 s`), `λ+ = 0.0859 eV` (`max\|ΔE\| = 0.082 kcal/mol`, `fb=0`) | — | **PASS** |
| **M2 · `RIJCOSX` CPU 8T**: `Caffeine` Grad (`260` AO) | `6-31G(d,p)` / `B3LYP-D3BJ` / `RIJCOSX` | **`115.77 s`** (`1.83×` vs `v0.4.0` `212.13 s`), `max\|Δg\| = 1.08e-4`, `rms = 3.90e-5` | `40.2 s` (**`2.88×` slower**) | **PASS (slow)** |
| **M3 · Diffuse Table 1 Right**: `1_DNTT` (`604/616` sph) | `6-311+G(d,p) (5D)` / `B3LYP` / `Direct4c` | `HOMO/LUMO/Δε/λ+ = -5.4779 / -2.1715 / 3.3064 / 0.1291 eV` (`1383.25 s`, `fb=0`) | `-5.4779 / -2.1715 / 3.3065 / 0.1290` (`926.18 s`) | **PASS (`<= 0.0015 eV` vs Paper)** |
| **M3 · Diffuse Table 1 Right**: `2_DATT` (`796/816` sph) | `6-311+G(d,p) (5D)` / `B3LYP` / `Direct4c` | `HOMO/LUMO/Δε/λ+ = -5.1865 / -2.5743 / 2.6122 / 0.0852 eV` (`2832.79 s`, `fb=0`) | `-5.1865 / -2.5742 / 2.6123 / 0.0852` (`2068.52 s`) | **PASS (`<= 0.0001 eV` vs G16)** |
| **M4 · LR-PCM `SMD` TD-DFT**: `1_DNTT` (`CHCl3`, non-eq) | `6-31G(d,p)` / `B3LYP Fine` / `Direct4c` | `S1 = 3.0236 eV` (`f = 0.3549`, shift `-0.0215 eV`, `173.75 s`, `fb=0`) | `3.0225 eV` (`f = 0.3550`, `+0.0011 eV`, `146.47 s`) | **PASS** |

---

## Verified Benchmarks & Reference Comparisons (Legacy `v0.3.0` Suite Summary)

All Phase 3 final runs were executed on the frozen `C9F553BB...` binary (`NewerThanExeCount = 0`) and archived in the external Phase 3 benchmark archive (`phase3_m6/final_benchmarks/`). Pure CPU 8-thread (`AMD Ryzen 7 9700X`, `CALCHEM_DISABLE_GPU=1`) and **`含 GPU`** (`RTX 5060 Ti 8 GiB + 8T CPU`, `gpu_fallback_invocations = 0`) runs are separated strictly per `AGENTS.md` §2. Basis sets use Cartesian `6D/10F`, convergence thresholds `1e-10 / 1e-8`, and `Fine` grid unless noted (`Coarse` for 60/183-atom cases); G16 references run on the same host with 8 CPU threads unless noted.

### Pure CPU 8T Results (vs `v0.2.3` CPU 8T & G16 CPU 8T)

| System & Task | Basis (AO) / Method / Integral | Wall (Iters) & Speedup | Total Energy (Eh) & Accuracy vs G16 | Status |
|---|---|---|---|---|
| Caffeine (`24` at, `4967e90eb680`) SP | `6-31g(d,p)` (260) / `B3LYP-D3BJ` (20% EXX) / `Direct4c` | `31.15 s` (`18`); **`8.16x` v0.2.3** (`254.16 s`), **`1.01x` G16** (`31.5 s`) | `-680.43105426`; `dE = +0.0079 kcal/mol` | **PASS** |
| Caffeine (`24` at, `4967e90eb680`) SP | `6-31g(d,p)` (260) / `B3LYP-D3BJ` (20% EXX) / `RI-J(Auto)` | `26.77 s` (`18`); **`3.54x` v0.2.3** (`94.76 s`), **`1.18x` G16** (`31.5 s`) | `-680.43120380`; `dE = -0.0859 kcal/mol` | **PASS** |
| Caffeine (`24` at, `1acd5f86ae36`) LR-TDDFT 5s | `6-31g(d,p)` (260) / `B3LYP-D3BJ` (20% EXX) / `Direct4c` | `174.53 s` (`18`); **`29.33x` v0.2.3** (`5119.84 s`), **`1.10x` G16** (`192.2 s`) | `-680.43626091`; `dE = +0.0095 kcal/mol`, `max\|Δω\| = 0.000233 eV` | **PASS** |
| IC2F (`22` at, `22ae99e999de`) SP | `6-31g(d,p)` (290) / `B3LYP-D3BJ` (20% EXX) / `Direct4c` | `57.16 s` (`19`); `0.77x` G16 force (`43.9 s`, slower) | `-882.17945675`; `dE = -0.0086 kcal/mol` | **PASS** |
| IC2F (`22` at, `22ae99e999de`) SP | `6-31g(d,p)` (290) / `B3LYP-D3BJ` (20% EXX) / `RI-J(Auto)` | `45.51 s` (`19`); **`4.14x` v0.2.3** (`188.53 s`), `0.96x` G16 force | `-882.17954007`; `dE = -0.0608 kcal/mol` | **PASS** |
| IC2F (`22` at, `22ae99e999de`) LR-TDDFT 5s | `6-31g(d,p)` (290) / `B3LYP-D3BJ` (20% EXX) / `Direct4c` | `287.82 s` (`19`); `0.61x` G16 (`176.0 s`, slower) | `-882.17945675`; `dE = -0.0086`, `max\|Δω\| = 0.000085 eV` | **PASS** |
| IC2F (`22` at, `22ae99e999de`) SP | `6-31g(d,p)` (290) / `wB97X-D` (22.2% EXX) / `RI-J(Auto)` | `251.50 s` (`21`); `1.61x` v0.2.3 (`403.85 s`), `0.22x` G16 (`55.9 s`, slower) | `-881.83332524`; `dE = -0.0366 kcal/mol` | **PASS** |
| `pm6_l8bo_60` (`60` at) / `D18` (`183` at) SP | `6-31g(d)` (734) / `sto-3g` (575), `Coarse`, `RI-J(Auto)` | `2011.78 s` (`pm6` B3LYP); `26.31 s` / `48.87 s` (`D18` PBE/B3LYP) | `-3469.71809382` / `-6760.89305855` / `-6766.71666945` | **PASS (conv only; no G16 ref)** |
| Caffeine Direct4c Grad (`24` at) | `6-31g(d,p)` (260) / `B3LYP-D3BJ` / `Direct4c` | `261.90 s` (`0.15x` G16 `40.2 s`; **speedup VOID**) | `max\|Δg\| = 1.553e-4 > 1e-4 Eh/Bohr` (`Fine` vs G16 `UltraFine`) | **FAIL (Grad Gate)** |
| IC2F Direct4c Grad (`22` at) | `6-31g(d,p)` (290) / `B3LYP-D3BJ` / `Direct4c` | `403.77 s` (`0.11x` G16 `43.9 s`; **speedup VOID**) | `max\|Δg\| = 2.191e-4 > 1e-4 Eh/Bohr` (`Fine` vs G16 `UltraFine`) | **FAIL (Grad Gate)** |

### `含 GPU` Results (RTX 5060 Ti 8 GiB + 8T CPU, `fb=0` everywhere)

| System & Task | Basis (AO) / Method / Integral | Wall (Iters, GPU kernels) & Speedup | Total Energy (Eh) & Parity | Status |
|---|---|---|---|---|
| Caffeine SP (`含 GPU`) | `6-31g(d,p)` (260) / `B3LYP-D3BJ` / `Direct4c` | `14.02 s` (`18`, `k=57, fb=0`); **`2.18x` CPU**, **`18.13x` v0.2.3** | `-680.43105426`; `dE = +0.0079 kcal/mol` vs G16 | **PASS** |
| Caffeine SP (`含 GPU`) | `6-31g(d,p)` (260) / `B3LYP-D3BJ` / `RI-J(Auto)` | `13.45 s` (`18`, `k=96, fb=0`); **`1.98x` CPU**, **`7.05x` v0.2.3** | `-680.43120380`; `dE = -0.0859 kcal/mol` vs G16 | **PASS** |
| Caffeine LR-TDDFT 5s (`含 GPU`) | `6-31g(d,p)` (260) / `B3LYP-D3BJ` / `Direct4c` | `96.43 s` (`18`, `k=69, fb=0`); **`1.81x` CPU**, **`53.09x` v0.2.3** (G16 8T CPU `192.2 s`) | `-680.43626091`; `dE = +0.0095`, `max\|Δω\| = 0.000233 eV` | **PASS** |
| IC2F SP (`含 GPU`) | `6-31g(d,p)` (290) / `B3LYP-D3BJ` / `Direct4c` | `16.14 s` (`19`, `k=60, fb=0`); **`3.54x` CPU** | `-882.17945675`; `dE = -0.0086`, `\|E_cpu-E_gpu\|=1.39e-11 Eh` | **PASS** |
| IC2F SP (`含 GPU`) | `6-31g(d,p)` (290) / `B3LYP-D3BJ` / `RI-J(Auto)` | `15.61 s` (`19`, `k=101, fb=0`); **`2.91x` CPU**, **`12.08x` v0.2.3** | `-882.17954007`; `dE = -0.0608 kcal/mol` vs G16 | **PASS** |
| IC2F LR-TDDFT 5s (`含 GPU`) | `6-31g(d,p)` (290) / `B3LYP-D3BJ` / `Direct4c` | `105.50 s` (`19`, `k=72, fb=0`); **`2.72x` CPU** (G16 8T CPU `176.0 s`) | `-882.17945675`; `dE = -0.0086`, `max\|Δω\| = 0.000085 eV` | **PASS** |
| IC2F `wB97X-D` SP (`含 GPU`) | `6-31g(d,p)` (290) / `wB97X-D` / `RI-J(Auto)` | `61.50 s` (`21`, `k=133, fb=0`); **`4.06x` CPU** (still slower than G16 8T CPU `55.9 s`) | `-881.83332524`; `dE = -0.0366 kcal/mol` vs G16 | **PASS** |
| `pm6_l8bo_60` (`60` at) / `D18` (`183` at) (`含 GPU`) | `6-31g(d)` (734) / `sto-3g` (575), `Coarse`, `RI-J(Auto)` | `pm6` B3LYP `292.75 s` (`k=575, fb=0`, **`6.87x` CPU**); `D18`: `15.67 s` (`1.65x`), `22.22 s` (`2.20x`) | `\|E_cpu-E_gpu\| <= 6.7e-11 Eh` (`pm6` B3LYP) | **PASS (conv only; no G16 ref)** |
| Caffeine Direct4c Grad (`含 GPU`) | `6-31g(d,p)` (260) / `B3LYP-D3BJ` / `Direct4c` | `48.52 s` (`5.40x` CPU, slower than G16 8T CPU `40.2 s`; **speedup VOID**) | `max\|g_cpu-g_gpu\|=4.82e-10`; **`max\|Δg\| = 1.553e-4 > 1e-4`** | **FAIL (Grad Gate)** |
| IC2F Direct4c Grad (`含 GPU`) | `6-31g(d,p)` (290) / `B3LYP-D3BJ` / `Direct4c` | `62.08 s` (`6.50x` CPU, slower than G16 8T CPU `43.9 s`; **speedup VOID**) | `max\|g_cpu-g_gpu\|=5.11e-10`; **`max\|Δg\| = 2.191e-4 > 1e-4`** | **FAIL (Grad Gate)** |

### End-to-End Suite Totals (`C9F553BB...`, `exit_code == 0`, `timed_out == 0`, `skipped == 0`)
- **Pure CPU 8T (`92` cases)**: **`83 passed`**, `2 known_precision_outlier`, **`7 failed`** (`0` timed out).
- **`含 GPU + 8T` (`74` cases)**: **`65 passed`**, `2 known_precision_outlier`, **`7 failed`** (`0` timed out, **`gpu_fallback_invocations = 0` on all 74 cases**).
- **Solvation (`v0.3.0` + `v0.2.3` 23-case sweep)**: `T1_F5` / `T2_F5` E2E cases pass on `C9F553BB...` (`|ΔΔG_solv| <= 0.064 kcal/mol` on checked cases, matching the `v0.2.3` 23-case sweep).

---

## Known Method Boundaries & Failing / Slow Items

1. **7 E2E Precision Failures (identical in CPU and GPU suites vs G16)**:
   - `T1_F2_06_c4h4s_pbe_d3`: `PBE-D3BJ/6-31G(d) RI-J(Auto)` energy diff `-0.1307 kcal/mol` (`> 0.1`).
   - `T4_W1c_caffeine_pbe_aj`: `PBE-D3BJ/6-31G(d,p) RI-J(Auto)` energy diff `-0.1820 kcal/mol` (`> 0.1`).
   - `T4_W5a_pm6_60_pbe_aj_sp`: 60-atom `PBE-D3BJ/6-31G(d) RI-J(Auto)` (`Coarse` vs G16 `UltraFine Exact4c`) energy diff `-2.1029 kcal/mol` (`> 0.1`), and Pure CPU `790.17 s` is slower than G16 `468.2 s`.
   - `T1_F3_04_c2h3f_lr_s`: `C2H3F` Full-LR TD-DFT (`nstates=3`) diverges in low-lying state ordering (`max|Δω| = 0.74776 eV`, `max|Δf| = 0.32131`) vs G16.
   - `T4_W2a_caffeine_b3lyp_aj_grad`, `T4_W2b_caffeine_def2jfit_grad`, `T4_W4a_ic2f_b3lyp_aj_grad`: `B3LYP-D3BJ/6-31G(d,p)` `Fine`-grid gradients differ by `1.389e-4–2.222e-4 Eh/Bohr` vs G16 default `UltraFine` (`def2-jfit-f` also has `-0.3586 kcal/mol` energy error on Caffeine).
2. **2 Known Precision Outliers**: `T2_F1_fshell_def2` (`C4H4S/6-31G(d)` `def2-jfit-f` `-0.1249 kcal/mol`) and `T2_F1_ic2f_sto3g_rij` (`IC2F/STO-3G` `auto-jfit` `-4.0847 kcal/mol` vs Exact 4c).
3. **Analytic Gradient Grid Offset & Speed**: Direct4c analytical gradients on `Fine` grid also differ from G16 `UltraFine` by `1.553e-4` (Caffeine) and `2.191e-4 Eh/Bohr` (IC2F), and remain slower than G16 8T in both Pure CPU (`261.90 s` / `403.77 s`) and `含 GPU` (`48.52 s` / `62.08 s` vs G16 `40.2 s` / `43.9 s`), even though GPU internal parity matches CPU (`<= 5.11e-10 Eh/Bohr`).
4. **Slow Polarized Pure CPU Cases**: `IC2F wB97X-D` (`251.50 s` CPU / `61.50 s` `含 GPU` vs G16 `55.9 s`), `IC2F LR-TDDFT` (`287.82 s` CPU vs G16 `176.0 s`), `IC2F Direct4c SP` (`57.16 s` CPU vs G16 `43.9 s`), and `C4H4S Direct4c Grad` (`9.49 s` CPU vs G16 `5.7 s`) remain slower than G16 8T.
5. **Open-shell `UB3LYP` local correlation (`VWN_RPA` vs `VWN3`)**: `B3LYP` uses VWN Formula V (`VWN_RPA`) rather than G16's VWN3, introducing `~0.14 kcal/mol` gas-phase offset on `CH3·/6-31G(d)` (cancels in relative $\Delta G_{\text{solv}}$ and 4-point $\lambda_+$).
6. **PCM cavity radii & solvation boundaries**: `C-PCM`, `IEF-PCM`, and `COSMO` default to `Bondi (alpha = 1.20)` pure electrostatics without charge renormalization rather than G16 `UFF (alpha = 1.10)` (introducing up to `0.058 eV` `IEF-PCM` `S1` cavity offset on `H2O`, while `SMD` uses matching `SmdIntrinsic` radii and agrees within `0.0011–0.0115 eV`). State-specific (cLR/VEM) solvated TD-DFT, unrestricted solvated TD-DFT, solvated `freq`, excited-state nuclear gradients, and `--cosx` inside SCRF/TD-DFT/Freq are not supported and cleanly rejected.
7. **Known diffuse/large-system limits**: `RI-J (auto-jfit)` shows ~31 mEh fitting error on diffuse `6-311+G(d,p)` (`1_DNTT`) — use Exact 4c (`--direct`) on diffuse basis sets. Exact 4c `B3LYP/6-311+G(d,p)` on 48-atom `2_DATT` (`2832.79 s` GPU vs `2068.52 s` G16 8T) and Pure CPU 8T gradients (`Caffeine` `115.77 s` `RIJCOSX` vs `40.2 s` G16 8T) remain slower than G16 8T.

See [docs/NATIVE_METHOD_BOUNDARIES.md](docs/NATIVE_METHOD_BOUNDARIES.md) and [docs/ROADMAP_AND_ISSUES.md](docs/ROADMAP_AND_ISSUES.md) for detailed technical boundaries and issue tracking.

## License

MIT / Apache-2.0 — see repository [LICENSE](LICENSE).

---

## Governance & Resources

- **Interactive Website**: [https://yangdw2024.github.io/CalChem/](https://yangdw2024.github.io/CalChem/)
- **Trust & Policies**: [Security Policy](SECURITY.md) · [Contributing](CONTRIBUTING.md) · [Code of Conduct](CODE_OF_CONDUCT.md) · [Changelog](CHANGELOG.md)
