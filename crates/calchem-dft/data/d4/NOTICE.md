# DFT-D4, EEQ2019, and gCP Reference Data Attribution

- **DFT-D4** (`reference.inc`, `reference.f90`, `data/*.f90`, `assets/parameters.toml`):
  Retrieved 2026-12-14 from https://github.com/dftd4/dftd4 (LGPL-3.0-or-later; `COPYING` and `COPYING.LESSER` included).
  `d4_alphaiw.bin` and `d4_secaiw.bin` are lossless IEEE-754 little-endian `f64` tables extracted from `reference.inc`.
- **EEQ2019** (`multicharge/param/eeq2019.f90` & `mctc-lib/ncoord`):
  Retrieved 2026-12-14 from https://github.com/grimme-lab/multicharge and https://github.com/grimme-lab/mctc-lib (Apache-2.0; `LICENSE-APACHE-2.0.txt` included).
- **gCP** (`s-dftd3/gcp/param.f90`, `data/vdwrad.f90`):
  Retrieved 2026-12-14 from https://github.com/dftd3/simple-dftd3 (LGPL-3.0-or-later).

All source file SHA-256 digests are recorded in `source_sha256.json`.
No external upstream C/Fortran library is linked or called at runtime; CalChem executes pure Rust evaluators.
