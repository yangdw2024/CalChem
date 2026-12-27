<div align="center">

# CalChem

**Native Pure Rust + Multi-Architecture CUDA Quantum Chemistry Engine**

[![CI](https://github.com/yangdw2024/CalChem/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/yangdw2024/CalChem/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/calchem-qc.svg)](https://pypi.org/project/calchem-qc/)
[![npm](https://img.shields.io/npm/v/@yangdw2024/calchem.svg)](https://www.npmjs.com/package/@yangdw2024/calchem)
[![License](https://img.shields.io/github/license/yangdw2024/CalChem?style=flat-square)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24931948.svg)](https://doi.org/10.5281/zenodo.24931948)
[![Release](https://img.shields.io/github/v/release/yangdw2024/CalChem?style=flat-square&color=2563eb&label=Release)](https://github.com/yangdw2024/CalChem/releases)
[![Website](https://img.shields.io/badge/Website-Live_Portal-2563eb?style=flat-square&logo=githubpages&logoColor=white)](https://yangdw2024.github.io/CalChem/)
[![Platform](https://img.shields.io/badge/platform-Windows_%7C_macOS_%7C_Linux-475569?style=flat-square)](https://yangdw2024.github.io/CalChem/)

[International Benchmarks (v0.9.0)](docs/INTERNATIONAL_BENCHMARKS_V090.md) | [Method Boundaries](docs/NATIVE_METHOD_BOUNDARIES.md) | [Roadmap & Issues](docs/ROADMAP_AND_ISSUES.md) | [Changelog](CHANGELOG.md) | [ASE Bridge](tools/calchem-ase/README.md)

</div>

---

Pure Rust (+ optional single-binary dynamic CUDA `sm_80/86/89/90/120` + PTX fallback, zero hard CUDA DLL/so imports) quantum chemistry CLI engine for molecular SCF, `r2SCAN-3c`, `RI-MP2`/`SCS-MP2`, double-hybrids, `RI-CCSD(T)` (`g`-shell `L=4`), `FCI`/`CASSCF`/`SA-CASSCF`/`SC-NEVPT2`, `SFX2C-1e` scalar relativity, analytical gradients & Hessians, `DLC` optimization, `CI-NEB`/`NEB-TS`, `CIF` crystal embedding / `QM/MM`, conformers, `BO-AIMD`, spectra (`GIAO NMR`, `EPR g/A`, `ECD/ORD`, `Raman`, `TVCF`), closed/open-shell TD-DFT, `RI-ADC(2)`/`TDDFT-ris`, `QCSchema` JSON interop, and Gaussian v3 `.fchk` export.

![CalChem Pure-Rust B3LYP/6-31G(d) H2O SCF Live Demo (78.5 ms)](docs/media/demo.gif)

> **Current Release (`v0.9.0`)**: Single-binary dynamic CUDA (`DUMPBIN_BAD_IMPORTS = 0`, zero hard `libcudart`/`libcublas`/`libcusolver` deps) `calchem_cli` engine paired with `@yangdw2024/calchem@0.9.0` (`npm/`) and `calchem-qc==0.9.0` (`pypi/`).
> - Frozen `v0.9.0` Windows Release binary (`target/release/calchem_cli.exe`, `33,623,040` bytes): SHA256 `F17F6DE8A295B1683A1D4360A0E38ADE06529A76FDD24A83C07F1C6A87DF40B2` (`DUMPBIN_BAD_IMPORTS = 0`, `NewerThanExeCount = 0`).
> - WSL2 Ubuntu Linux single-binary dynamic CUDA12 (`35 MB`, SHA256 `0e7b8297942ef664cfe65d4403181fdf06047c32a91c89c8c8c759a3dd4e2cc4`): zero hard CUDA `.so` deps (`ldd`), `CALCHEM_REQUIRE_CUDA=1` live RTX 5060 Ti PTX JIT `gk=20, fb=0`.
> - All 14 `crates/*/Cargo.toml` manifests, root `Cargo.toml`, `Cargo.lock`, `npm/package.json`, `pypi/pyproject.toml`, `pypi/calchem_qc/__init__.py`, `CITATION.cff`, and `calchem_cli --version` are aligned at `0.9.0`.
> - Benchmarked across **five engines** (`CalChem v0.9.0 CPU/GPU`, `PySCF 2.15.1`, `ORCA 6.1.1`, `Gaussian 16`, `REST 2026.1.1`) on `GMTKN55`, `S66/S22`, and `QUESTDB`: see [docs/INTERNATIONAL_BENCHMARKS_V090.md](docs/INTERNATIONAL_BENCHMARKS_V090.md).

---

## Architecture

CalChem is organized as a 14-crate Cargo workspace:

| Crate | Responsibility |
|---|---|
| `calchem-model` | Molecule, atom, SCF/UHF wavefunctions (`mo_row_stride` supporting `n_mo < n_ao`), options, diagnostics, error types |
| `calchem-basis` | Embedded MolSSI BSE basis sets (`sto-3g`, `6-31g`, `6-31g(d)`, `6-31g(d,p)`, `6-31+g(d,p)`, `6-311g(d,p)`, `6-311+g(d,p)`, `def2-svp`, `def2-svpd`, `def2-tzvp`, `lanl2dz`, `lanl2dzdp`, `def2-universal-jfit`, `def2-svp-rifit`, `def2-tzvp-rifit`), heavy-element `def2-ECP` (`Se`, `Br`, `I`, `Sn`, `Ir`, `Pt`), & Schlegel-Frisch `5D/7F` projection |
| `calchem-tensor` | Dense matrices, symmetric/canonical orthogonalizers, Loewner metric, eigensolvers, tensor primitives |
| `calchem-int` | Obara-Saika & F-shell Direct-4c ERIs, range-separated ERIs, Schwarz screening, diffuse-safe spherical AutoAux RI-J (`auto-jfit` / `def2-jfit-f`), COSX semi-numerical grids & overlap fit (symmetric + antisymmetric), batched TD-DFT contractions |
| `calchem-dft` | Stratmann-Scuseria-Frisch `SSF` Lebedev/Euler-Maclaurin grids, spin-polarized XC (`SVWN5`, `BLYP`, `PBE`, `B3LYP`, `B3LYP5`, `PBE0`, `CAM-B3LYP`, `wB97X`, `wB97X-D`, `r2SCAN`, `M06-2X`, `TPSS`, `TPSSh`, `B2PLYP`, `wB2PLYP`), stack-allocated forward AD (`xc_ad`), CPU/GPU `FxcKernel` & `UksFxcKernel`, D3(BJ)/D3(0)/D4 dispersion |
| `calchem-scf` | RHF, UHF, RKS, UKS drivers, **RI-MP2 / SCS-MP2** (`RMP2`/`UMP2`, Frozen-Core default + `--full-core`, cuBLAS GPU GEMM), canonical orthogonalization (`--lindep`), Seeger-Pople stability, SAD guess, drift-bounded incremental $\Delta P$ Fock, DIIS (with disk spill) |
| `calchem-grad` | Gas & solvated ground-state analytical gradients (`RHF`/`UHF`/`RKS`/`UKS` + ECP/RI-J/RIJCOSX/RSH/D3 + GPU) and Furche–Ahlrichs closed-shell singlet TD-DFT / TDA analytical excited-state nuclear gradients (`--root`) |
| `calchem-vib` | Numerical harmonic Hessian, gas-phase and closed-shell liquid-phase (`--solv`) vibrational frequencies, thermochemistry, displacement checkpoints |
| `calchem-opt` | Delocalized Internal Coordinates (`DLC`) BFGS + Cartesian fallback for ground-state and closed-shell singlet excited-state (`--root`) geometry optimization, wavefunction reuse, atomic checkpoints & `--resume` |
| `calchem-prop` | Population/multipole/MO grid analysis and Gaussian v3 formatted checkpoint export (`--write-fchk`, Multiwfn 3.8 & VMD verified) |
| `calchem-solv` | Tensor-free SCRF (`C-PCM`, `COSMO`, `IEF-PCM`, `SMD`, `Onsager`) with `UFF` (`alpha=1.10`) / `Bondi` / `SMD` cavity radii, analytical ground-state and quadratic LR-PCM nuclear gradients, closed-shell & open-shell LR-PCM / SMD TD-DFT |
| `calchem-tddft` | Batched AO-Direct, RIJCOSX, and stored-ERI TDA & Full-LR (RPA) Davidson excited-state solvers for closed-shell (`RHF`/`RKS`, Singlet/Triplet/Both) and open-shell (`UHF`/`UKS`, joint $\alpha \oplus \beta$ space + $\langle S^2 \rangle$) |
| `calchem-cuda` | Optional multi-arch CUDA kernels (`sm_80/86/89/90/120` + PTX) for Direct-4c through `L <= 3` F-shells, auto-FP32/FP64 RI-J 3c streaming, GPU-resident `RIJCOSX` 64×64 GEMM & RSH, GPU-resident $V_{\text{xc}}$ & $F_{\text{xc}}$, TD-DFT batching, and analytical gradients |
| `calchem-cli` | Native `calchem_cli` binary (`.xyz` / `.gjf` input, structured atomic JSON output, `--rijcosx`, `--write-fchk`, `--root`, `--gpu` telemetry) |

---

## Build & Test

Workspace resource discipline caps active threads at `<= 8` (`RAYON_NUM_THREADS=8`, `OMP_NUM_THREADS=1`) and Cargo compiler jobs at `--jobs 2` on Windows:

```powershell
$env:RAYON_NUM_THREADS = "8"
$env:OMP_NUM_THREADS = "1"

# Full release workspace test suite (serial execution recommended with GPU tests)
cargo test --release --workspace --no-fail-fast --jobs 2 -- --test-threads=1

# Static lints across all workspace targets
cargo clippy --workspace --all-targets --jobs 2 -- -D warnings

# Python contract verification tests
python -m unittest discover -s scripts -p "test_*.py" -v

# Build frozen multi-architecture CUDA Release binary (unset CALCHEM_CUDA_ARCHS)
Remove-Item Env:CALCHEM_CUDA_ARCHS -ErrorAction SilentlyContinue
cargo build --release --jobs 2 -p calchem-cli
```

Verified on frozen `v0.6.0` (`41E3C401C75F871E8F34A1F9F235FD23B0CC952B45665D71BA75B92860200A22`):
- `cargo test --release --workspace --no-fail-fast --jobs 2 -- --test-threads=1`: **285 passed, 0 failed, 1 ignored** across **79** test targets (`profile_60atom_pm6_l8bo_cluster_stages` is explicitly `#[ignore]`).
- `cargo clippy --workspace --all-targets --jobs 2`: **exit 0** (`0` errors).
- `compute-sanitizer --tool memcheck` & `--tool initcheck` (`--port 55100 --target-processes application-only` on `CH3·` UKS LR-TDDFT `RIJCOSX --gpu`): **0 errors** on both tools.
- `CALCHEM_MAX_GPU_MEM_MB=1` tight-VRAM fallback on `CH3·` UKS LR-TDDFT: **exit 0**, `status = "converged"`, `gpu_fallback_invocations = 83`, excitation energy parity **`2.23e-7 eV`** vs GPU run.
- `scripts/test_verify_calchem_job.py`: **2 passed, 0 failed**.
- `repo_redlines_audit.py`: **`ERRORS = 0`** (`27` pre-existing historical audit archive warnings).
- `npm pkg fix` & `npm pack --dry-run`: **`@yangdw2024/calchem@0.6.0`**, 6 files (`7.5 kB` tarball; zero test dirs, binaries, or secrets).

---

## CLI Usage

```bash
# 1. Fast hybrid RIJCOSX single-point + Gaussian v3 .fchk export for Multiwfn/VMD
calchem_cli mol.xyz --task energy --threads 8 --method rks --xc b3lyp --basis "6-311+g(d,p)" --spherical --lindep 1e-6 --grid ultrafine --rijcosx --gpu --write-fchk mol.fchk --json --out sp.json

# 2. Closed-shell solution-phase LR-PCM / SMD TD-DFT (non-eq n^2 by default; add --solv-eq for eps_0)
calchem_cli mol.xyz --task tddft --threads 8 --method rks --xc b3lyp --basis "6-31g(d,p)" --grid fine --rijcosx --gpu --solv smd --solvent chloroform --td-mode lr --spin singlet --nstates 5 --json --out td.json

# 3. Open-shell radical cation (UHF/UKS) TDA or Full LR-TDDFT in gas phase or SMD solution
calchem_cli 1_DNTT_cat.xyz --task tddft --threads 8 --method uks --xc b3lyp --basis "6-31g(d,p)" --grid fine --charge 1 --mult 2 --solv smd --solvent chloroform --rijcosx --gpu --td-mode lr --nstates 5 --json --out uks_td.json

# 4. Closed-shell singlet S1 excited-state optimization (DLC + Furche-Ahlrichs analytic gradient)
calchem_cli mol.xyz --task opt --root 1 --threads 8 --method rks --xc b3lyp --basis "6-31g(d,p)" --grid fine --rijcosx --gpu --solv smd --solvent chloroform --nstates 4 --write-fchk s1_opt.fchk --checkpoint s1.ckpt.json --json --out s1_opt.json

# 5. Liquid-phase harmonic vibrational frequencies & thermochemistry
calchem_cli mol.xyz --task freq --threads 8 --method rks --xc b3lyp --basis "6-31g(d,p)" --grid fine --solv smd --solvent water --json --out freq_smd.json
```

---

## Verified `v0.6.0` Benchmarks (Same-Condition 8-Element Summary)

Hardware: AMD Ryzen 7 9700X (`8` threads, `RAYON_NUM_THREADS=8`, `OMP_NUM_THREADS=1`) + NVIDIA RTX 5060 Ti 8 GiB (`--gpu`, `gpu_fallback_invocations = 0` on every GPU entry). Pure CPU `8T` and `含 GPU` (`8T + GPU`) wall times are listed in separate columns alongside same-machine Gaussian 16 `8T` CPU references. All `6-31G(d)` / `6-31G(d,p)` entries use Cartesian `6D/10F` (`--cartesian` matching G16 `6d 7f`); `6-311+G(d,p)` and `def2-*` use spherical `5D/7F` (`--spherical`).

### 1. Core SCF, Gradient, TD-DFT & Large-System Performance (`CPU 8T` vs `G16 8T` vs `8T + GPU`)

| System (`n_at`, geom SHA prefix) & Task | Basis (`n_ao`) / Method (`EXX%`) / Grid / Integral | **CalChem Pure CPU `8T`** | **Same-Host G16 `8T` CPU** | **CalChem `8T + GPU`** (`fb=0`) | Accuracy vs G16 / Notes |
|---|---|---|---|---|---|
| `IC2F` (`22`, `06f6d8f42f37`) SP | `6-31G(d,p)` (`290`) / `wB97X-D` (RSH) / `Fine` / `RIJCOSX` | **`24.78 s`** (`2.26×` G16) | `55.90 s` (`Exact4c`) | **`6.60 s`** (`k=125`, `8.47×` G16) | `E = -881.83337336 Eh` (`ΔE = -0.067 kcal/mol`) |
| `Caffeine` (`24`, `66db774848b5`) Grad | `6-31G(d,p)` (`260`) / `B3LYP-D3BJ` (20%) / `UltraFine` (`Fine` GPU) / `RIJCOSX` | **`23.12 s`** (`1.74×` G16, `UltraFine`) | `40.20 s` (`Exact4c UltraFine`) | **`7.58 s`** (`Fine`, `k=101`) | `max\|Δg\| <= 1.08e-4`, `rms = 3.90e-5 Eh/Bohr` |
| `1_DNTT` (`36`, `0cafee982953`) SP | `6-311+G(d,p)` (`640` cart / `604` sph) / `B3LYP` (20%) / `UltraFine` / `RIJCOSX` | **`96.95 s`** | `~231.5 s` (`Exact4c` 1/4 of 4-pt) | **`22.89 s`** (`k=101`) | `E = -1642.23763868 Eh` (`\|E_cpu-E_gpu\| < 1e-8 Eh`) |
| `1_DNTT` (`36`, `0cafee982953`) `SMD(CHCl3)` LR-TDDFT `3s` | `6-31G(d,p)` (`428`) / `B3LYP` (20%) / `Fine` / `RIJCOSX` | **`97.06 s`** (`1.51×` G16) | `146.47 s` (`Exact4c`, `nstates=5`) | **`22.32 s`** (`k=312`, `6.56×` G16) | `S1 = 3.0238 vs 3.0225 eV` (`+0.0013 eV`, `f=0.355`) |
| **`1_DNTT+`** (`36`, `a09943ceb113`, `+1, mult=2`) `SMD(CHCl3)` **UKS LR-TDDFT `5s`** | `6-31G(d,p)` (`428`) / `UB3LYP` (20%) / `Fine` / `RIJCOSX` | **`191.89 s`** (`1.69×` G16) | `324.01 s` (`Exact4c`, `nstates=10`) | **`103.91 s`** (`k=988`, `3.12×` G16) | Polaron `D1 = 0.8474 vs 0.8464 eV` (`f=0.2625 vs 0.2630`, `max\|Δω\| = 0.00414 eV`, `<S^2> = 0.765 vs 0.759`) |
| `PM6-L8BO` (`60`, `5c468caf044a`) SP | `6-31G(d)` (`734`) / `PBE` (`0% EXX`) / `Fine` / `RI-J(Auto)` | **`52.18 s`** (`8.97×` G16) | `468.20 s` (`Exact4c UltraFine`) | **`12.02 s`** (`k=76`, `38.95×` G16) | `E = -3466.77043813 Eh` (pure GGA RI-J) |
| `PM6-L8BO` (`60`, `5c468caf044a`) SP | `6-31G(d)` (`734`) / `B3LYP` (20%) / `Fine` / `RIJCOSX` | **`127.11 s`** | — | **`38.89 s`** (`k=129`) | `E = -3469.71746519 Eh` (`\|E_cpu-E_gpu\| = 1.7e-5 Eh`) |
| **`D18`** (`183`, `019c5e64de8e`) SP | `6-31G(d)` (`1,559`) / `PBE` (`0% EXX`) / `Fine` / `RI-J(Auto)` | **`221.89 s`** | — (no G16 ref) | **`171.29 s`** (`k=2626`) | `E = -6839.68231320 Eh` (converged 183-atom OPV donor) |
| **`D18`** (`183`, `019c5e64de8e`) SP | `6-31G(d)` (`1,559`) / `B3LYP` (20%) / `Fine` / `RIJCOSX` | **`489.34 s`** | — (no G16 ref) | **`327.42 s`** (`k=2390`) | `E = -6845.54428476 Eh` (`\|E_cpu-E_gpu\| < 1e-8 Eh`) |

### 2. Gaussian v3 `.fchk` Multiwfn 3.8 Parity & Liquid-Phase `SMD` Frequencies (`M3`)

| System & Verification | CalChem Output | G16 Reference | Max Difference | Status |
|---|---|---|---|---|
| `H2O` (`B3LYP/6-31G(d,p) 6D/10F`) `.fchk` -> Multiwfn 3.8 | `N_e = 10.00005`, `HOMO = -7.952994 eV`, `V_s = [-39.2126, +41.7435]` | `N_e = 10.00005`, `HOMO = -7.952994 eV`, `V_s = [-39.2126, +41.7435]` | `\|ΔHOMO\| = 4.4e-7 eV`, `\|ΔADCH\| = 0.0`, `\|ΔESP\| = 1e-5 kcal/mol` | **PASS** |
| `C4H4S` (`B3LYP/def2-TZVP 5D/7F`) `.fchk` -> Multiwfn 3.8 | `N_e = 43.99997`, `185` sph bf, `V_s = [-14.4732, +19.9150]` | `N_e = 43.99997`, `185` sph bf, `V_s = [-14.4731, +19.9149]` | `\|ΔHOMO\| = 3.3e-6 eV`, `\|ΔADCH\| = 1e-6 e`, `\|ΔESP\| = 7e-5 kcal/mol` | **PASS** |
| `1_DNTT` (`B3LYP/6-311+G(d,p) 5D/7F`, `n_mo=604 < n_bf=616`) `.fchk` -> Multiwfn 3.8 | `N_e = 175.99869`, `HOMO = -5.477895 eV`, `MPP = 0.000001 Å` | `N_e = 175.99869`, `HOMO = -5.477905 eV`, `MPP = 0.000001 Å` | `\|ΔHOMO\| = 9.9e-6 eV`, `\|ΔADCH\| = 4e-6 e`, `\|ΔESP\| = 9e-5 kcal/mol`, `\|ΔMPP\| = 0.0` | **PASS** |
| `H2O` `IEF-PCM(UFF alpha=1.10)` `S1` TD-DFT | `S1 = 8.5455 eV` | `S1 = 8.5417 eV` | `+0.0038 eV` (down from `0.058 eV` with Bondi radii) | **PASS** |
| `H2O` `SMD(water)` `Opt + Freq` (`6-31G(d,p)`) | `n_imag = 0` (`1641.7, 3787.5, 3873.6 cm^-1`) | `1635.9, 3786.9, 3872.8 cm^-1` | `MAE = 2.42 cm^-1`, `max = 5.81 cm^-1` | **PASS** |

### 3. Closed-Shell `S1` Analytical Gradients & Excited-State Optimization (`M4`)

| System & Regime | Force Parity vs G16 (`Eh/Bohr`) | `S1`-Optimized Geometry & Emission vs G16 | Status |
|---|---|---|---|
| `CH2O` gas (`B3LYP/6-31G(d,p)`) | `max\|Δg\| = 8.73e-6`, `rms = 5.12e-6` (`1.02 s` vs G16 `7.36 s`) | `max_bond_err = 0.00013 Å`, `ω_em = 2.9491 vs 2.9454 eV` (`+0.0037 eV`, `12` steps, `13.41 s` vs `40.40 s`) | **PASS** |
| `CH2O` `SMD(water)` (`B3LYP/6-31G(d,p)`) | `max\|Δg\| = 4.91e-4` (SwiG vs G16 GePol cavity surface; `< 1e-6` vs CalChem 4-pt FD) | `max_bond_err = 0.00036 Å`, `ω_em = 3.0705 vs 3.0786 eV` (`-0.0081 eV`, `13` steps, `21.04 s` vs `53.52 s`) | **PASS (opt) / Boundary (force)** |
| `C4H4S` `SMD(CHCl3)` (`B3LYP/6-31G(d,p)`) | `max\|Δg\| = 5.81e-5`, `rms = 2.90e-5` (`40.17 s` vs G16 `88.77 s`) | `max_bond_err = 0.00121 Å`, `ω_em = 4.8074 vs 4.8096 eV` (`-0.0022 eV`, `6` steps, `271.05 s` vs `331.59 s`) | **PASS** |
| `C4H4S` gas (`B3LYP/6-31G(d,p)`) | `max\|Δg\| = 4.85e-5`, `rms = 1.22e-5` | Converged to deeper ring-distorted `S1` basin (`-552.8184` vs G16 `-552.7963 Eh`, no root-tracking) | **PASS (force) / Basin split (opt)** |
| **`1_DNTT`** (`36` at, `428` AO) `SMD(CHCl3)` `S1` Opt (`RIJCOSX --gpu`) | `max_g = 8.66e-5`, `rms_g = 2.04e-5 Eh/Bohr` (`6` DLC steps, `1854 s`, `fb=0`) | Abs `3.0230 eV` (`410.1 nm`, `f=0.352`) -> Em `2.6960 eV` (`459.9 nm`, `f=0.482`); **Stokes shift `0.327 eV` (`49.7 nm`, neq-neq) / `0.387 eV` (`60.2 nm`, abs-neq/em-eq)**; `RMSD(S0->S1) = 0.0291 Å` | **PASS** |

### 4. Open-Shell `UHF`/`UKS` TD-DFT Parity vs Same-Host G16 `8T` (`M5a`, `6-31G(d,p) Fine Direct4c`)

| System (`charge, mult`) | Method / Mode / Phase | Max `\|Δω\|` (5 states) | Max `\|Δf\|` | `<S^2>` Parity | Wall (CC `8T` vs G16 `8T`) |
|---|---|---|---|---|---|
| `CH3·` (`0, 2`) | `UHF` CIS / TDHF (gas) | **`0.00057 / 0.00197 eV`** | `0.00001 / 0.00003` | `0.0003 / 0.0061` | `0.04–0.06 s` vs `2.60–3.02 s` |
| `CH3·` (`0, 2`) | `UPBE` TDA / LR (gas) & LR `SMD(CHCl3)` | **`0.00081 / 0.00130 / 0.00227 eV`** | `<= 0.00002` | `0.0004–0.0032` | `0.23–0.26 s` vs `2.81–4.15 s` |
| `CH3·` (`0, 2`) | `UωB97X-D` TDA / LR (gas) | **`0.00251 / 0.00256 eV`** | `<= 0.00003` | `0.0003 / 0.0035` | `0.40–0.48 s` vs `2.99–3.08 s` |
| `CH3·` (`0, 2`) | `UB3LYP` TDA / LR (gas) & LR `SMD(CHCl3)` | `0.00692 / 0.00689 / 0.00899 eV` (`VWN_RPA` vs `VWN3`) | `<= 0.00004` | `0.0004–0.0032` | `0.23–0.29 s` vs `2.92–4.17 s` |
| `NO` (`0, 2`) | `UPBE` / `UB3LYP` LR (gas) | **`0.00499`** / `0.02020 eV` (`VWN3` on quartet-mixed root) | `0.00006` | `<= 0.0098` | `0.21–0.22 s` vs `2.74–2.83 s` |
| `O2` (`0, 3`) | `UPBE` / `UωB97X-D` LR (gas) | **`0.00046 / 0.00035 eV`** | `0.00000` | `0.0013 / 0.0019` | `0.13–0.45 s` vs `3.59–3.96 s` |
| `C4H4S+` (`+1, 2`) | `UPBE` / `UB3LYP` / `UωB97X-D` LR (gas) | **`0.00052` / `0.00585` / `0.00641 eV`** (vs G16 `stable=opt`) | `<= 0.00019` | `0.011–0.024` | `4.34–42.74 s` vs `15.04–16.95 s` |
| `C4H4S+` (`+1, 2`) | `UB3LYP` LR `SMD(CHCl3)` | `0.00733 eV` (states 5/6 `0.007 eV` apart cross due to `VWN3`) | `0.00028` (matched) | `0.0015` (matched) | `7.80 s` vs `21.14 s` |

### 5. `v0.7.0` Wavefunction Correlation (`RI-MP2`/`SCS-MP2`), Double-Hybrids & Heavy-Element `def2-ECP` vs ORCA 6.1.1 `8T` (`M5`)

| System (`n_at`) & Method (`def2-SVP`, `5D/7F`) | CalChem `v0.7.0` (`Eh`) | Same-Host ORCA 6.1.1 `8T` (`Eh`) | `ΔE` (`kcal/mol`) / Force Parity | Wall (`CalChem`) |
|---|---|---|---|---|
| `H2O` (`3`) `RI-MP2` | `-76.16203821` | `-76.16203819` | `-0.00001` (`-2e-8 Eh`) | `0.02 s` |
| `CH3CN` (`6`) `RI-MP2` | `-132.24851000` | `-132.24850991` | `-0.00006` | `0.23 s` |
| `C4H4S` (`9`) `RI-MP2` | `-551.72436330` | `-551.72436323` | `-0.00004` | `1.02 s` |
| `CH3·` (`4`) `UMP2` | `-39.65879684` | `-39.65879686` | `+0.00001` | `0.03 s` |
| `Benzene dimer` (`24`) `RI-MP2` π-π `E_int` | `-4.3839 kcal/mol` | `-4.3840 kcal/mol` | **`+0.0001 kcal/mol`** | `41.53 s` |
| `1_DNTT` (`36`) `RI-MP2 --gpu` vs CPU `8T` | `-1637.395409859548` | CPU `-1637.395409859414` | **`1.34e-10 Eh`** (`1599` kernels, `fb=0`) | **`25.56 s` GPU** (`15.55×` vs `397.60 s` CPU) |
| `H2O` (`3`) `B2PLYP-D3BJ` (`NORI`) | `-76.28940859` | `-76.28943266` | `+0.01511` | `0.04 s` |
| `H2O` (`3`) `wB2PLYP` (`NORI`) | `-76.22227184` | `-76.22229231` | `+0.01284` | `0.05 s` |
| `CH3CN` (`6`) `B2PLYP-D3BJ` (`NORI`) | `-132.51759290` | `-132.51761391` | `+0.01318` | `0.33 s` |
| `CH3Br` (`5`) `B3LYP5` (`NORI`) | `-2613.57892123` | `-2613.57892042` | `-0.00051` / `max\|Δg\| = 4.56e-5` | `2.62 s` |
| `CH3I` (`5`, `def2-ECP`) `B3LYP5` (`NORI`) | `-337.54665706` | `-337.54665732` | `+0.00016` / `max\|Δg\| = 5.21e-5` | `3.76 s` |
| `C4H4Se` (`9`) `B3LYP5` (`NORI`) | `-2555.74969793` | `-2555.74969815` | `+0.00014` / `max\|Δg\| = 2.74e-5` | `19.04 s` |
| `[Pt(NH3)2Cl2]` (`11`, `Pt def2-ECP`) `B3LYP5` (`NORI`) | `-1152.40327713` | `-1152.40327450` | `-0.00166` / `max\|Δg\| = 8.17e-5` | `27.69 s` |

---

## Known Method Boundaries & Limitations

1. **SwiG vs GePol `SMD` Excited-State Force Difference**: CalChem uses a smooth $C^2$ SwiG (York–Karplus) cavity surface rather than Gaussian 16's GePol tessellation. Analytical `S1` gradients match CalChem's own 4-point central finite differences to `< 1e-6 Eh/Bohr`, while fixed-geometry forces on polar `CH2O SMD(water)` differ from G16 by `4.91e-4 Eh/Bohr` (yet converge to `0.00036 Å` bond parity and `0.0081 eV` emission parity).
2. **`--write-fchk` on `S1`-Optimized Geometries (`--task opt --root <N>`)**: Exports the converged **ground-state Kohn-Sham density and orbitals at the `S1`-optimized geometry** (`S0 @ S1_min`), not the relaxed excited-state density matrix ($P_0 + P_\Delta$).
3. **Excited-State Gradient & Frequency Exclusions (Cleanly Rejected Pre-SCF)**:
   - Open-shell (`UHF`/`UKS`) and closed-shell triplet (`--spin triplet`) excited-state analytical gradients / optimizations (`--root`) are not yet implemented and fail fast with a non-zero exit code.
   - Automatic excited-state root-tracking (state overlap following across conical intersections or near-degenerate crossings, e.g., gas-phase `C4H4S` ring-puckering basin split) is left for a future release.
   - Open-shell liquid-phase `--task freq --solv` and state-specific (`cLR`/`VEM`) solvated TD-DFT are cleanly rejected.
4. **Open-Shell `UB3LYP` Local Correlation (`VWN_RPA` vs G16 `VWN3`)**: `B3LYP` uses VWN Formula V (`VWN_RPA`), producing a known `~0.14 kcal/mol` absolute energy offset on open-shell radicals and `0.004–0.020 eV` TD-DFT shift vs G16's `VWN3` (whereas `UHF`, `UPBE`, and `UωB97X-D` agree within `0.00035–0.0064 eV`).
5. **RI-J & Slow Pure-CPU Cases**: Minimal `STO-3G` (`auto-jfit` `-4.08 kcal/mol` on `IC2F`) and `def2-jfit-f` on Caffeine (`-0.36 kcal/mol`) exhibit auxiliary fitting error; Exact 4c `B3LYP/6-311+G(d,p)` on 48-atom `2_DATT` (`2832.8 s` GPU vs G16 `2068.5 s`) and Pure CPU `UωB97X-D Direct4c` TD-DFT on `C4H4S+` (`42.74 s` vs G16 `16.95 s`) remain slower than G16 `8T`.

See [docs/NATIVE_METHOD_BOUNDARIES.md](docs/NATIVE_METHOD_BOUNDARIES.md) and [docs/ROADMAP_AND_ISSUES.md](docs/ROADMAP_AND_ISSUES.md) for complete technical boundaries and issue tracking.

## License

Apache-2.0 — see repository [LICENSE](LICENSE).

---

## Governance & Resources

- **Interactive Website**: [https://yangdw2024.github.io/CalChem/](https://yangdw2024.github.io/CalChem/)
- **Trust & Policies**: [Security Policy](SECURITY.md) · [Contributing](CONTRIBUTING.md) · [Code of Conduct](CODE_OF_CONDUCT.md) · [Changelog](CHANGELOG.md)
