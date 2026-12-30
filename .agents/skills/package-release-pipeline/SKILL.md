---
name: package-release-pipeline
description: >-
  Standardized end-to-end workflow to verify, freeze, tag, and publish CalChem
  (pure Rust + optional multi-arch CUDA native CLI, 14 workspace crates, npm CLI
  wrapper, and lightweight PyPI CLI wrapper) across all 6 platforms (GitHub
  Releases, crates.io, npm, PyPI, Gitee, GitLab) with automated GitHub Actions
  and GitLab CI green verification. Use whenever releasing, publishing,
  deploying, or packaging CalChem.
---

# CalChem 6-Platform Automated Release Pipeline

This skill defines the standardized, zero-drift workflow for releasing **CalChem** across all 6 distribution platforms (**GitHub Releases**, **crates.io**, **npm**, **PyPI**, **Gitee**, **GitLab**) via `.github/workflows/release.yml` and `.gitlab-ci.yml`.

> **Distribution Architecture**:
> - **GitHub Releases**: Cross-platform CPU archives (`windows-x86_64`, `linux-x86_64`, `macos-arm64`) built automatically by CI + locally frozen multi-arch CUDA Windows archive (`sm_80/86/89/90/120` + PTX) uploaded via `gh release upload`.
> - **crates.io**: All 14 workspace crates published in topological order (`calchem-model` → `calchem-cli`).
> - **npm**: Zero-Python Node.js CLI wrapper (`@yangdw2024/calchem` in `npm/`).
> - **PyPI**: Lightweight zero-dependency Python CLI wrapper (`calchem-qc` in `pypi/`).
> - **Gitee & GitLab**: Automated idempotent mirrors of `master` + `v<ver>` tags (with `.gitlab-ci.yml` native CI on GitLab).

---

## 1. Quick Decision Matrix

| Target Channel | Artifacts | Automation / Tools | Auth / Secret Handling |
|---|---|---|---|
| **GitHub** | Clean commit, tag `v<ver>`, CPU archives + local multi-arch CUDA `.zip` + `SHA256SUMS*.txt`, Pages | `.github/workflows/release.yml`, `gh release upload`, `gh run watch` | Built-in `GITHUB_TOKEN` + local `gh auth` |
| **crates.io** | 14 workspace crates in topological order | `release.yml` (`publish-crates`, `--locked --no-verify`, auto 429 retry) | GitHub Secret `CRATES_IO_TOKEN` |
| **npm** | `@yangdw2024/calchem` (`npm/`) | `release.yml` (`publish-npm`, `npm pkg fix` + `npm pack --dry-run`) | GitHub Secret `NPM_TOKEN` (or ephemeral local `--userconfig`) |
| **PyPI** | `calchem-qc` (`pypi/`) | `release.yml` (`publish-pypi`, `python -m build` + `twine upload --skip-existing`) | GitHub Secret `PYPI_API_TOKEN` |
| **Gitee** | `master` + `v<ver>` mirror (`dream-y_2_0/CalChem`) | `release.yml` (`mirror-git-platforms`, idempotent `ls-remote` tag check) | GitHub Secret `GITEE_TOKEN` |
| **GitLab** | `master` + `v<ver>` mirror (`yangdw2024/CalChem`) + `.gitlab-ci.yml` | `release.yml` (`mirror-git-platforms`) + GitLab CI | GitHub Secret `GITLAB_TOKEN` |

---

## 2. Pre-Release Integrity Gate (Mandatory Before Tagging)

All checks below must pass **sequentially** (never run concurrent Cargo builds/tests) with `RAYON_NUM_THREADS=8`, `OMP_NUM_THREADS=1`, `--jobs 2`:

1. **Multi-Arch Release Binary & Zero Drift**:
   - Clear `CALCHEM_CUDA_ARCHS` before final Release build so `calchem-cuda` compiles full fatbin (`sm_80/86/89/90/120` + PTX).
   - Confirm no file under `crates/` has `LastWriteTimeUtc` newer than `target/release/calchem_cli.exe` (`NewerThanExeCount == 0`).
   - Record exact SHA256 of `calchem_cli.exe` in `README.md` and freeze `crates/` until release tagging finishes.
2. **Test, Lint, CUDA & Redlines Gates**:
   - `cargo clippy --workspace --all-targets --jobs 2` (`0` errors).
   - `cargo test --release --workspace --jobs 2 -- --test-threads=1` (explicitly report passed/failed/`#[ignore]`).
   - `compute-sanitizer --tool memcheck/initcheck --port 55100 --target-processes application-only` (`0` errors) + `CALCHEM_MAX_GPU_MEM_MB=1` fallback test.
   - `python -m unittest discover -s scripts -p "test_*.py" -v` and `python "$OSS_REDLINES_AUDIT" .` (`ERRORS=0`).
   - `cd npm && npm pkg fix && npm pack --dry-run` (zero `dist/test/`, zero platform binaries).
3. **Version Parity Check**:
   - Align identical `X.Y.Z` across all 14 `crates/*/Cargo.toml` (including inter-crate dep versions), `Cargo.lock`, `npm/package.json`, `npm/README.md`, `pypi/pyproject.toml`, `pypi/calchem_qc/__init__.py`, `CITATION.cff`, `CHANGELOG.md`, and `README.md`.

---

## 3. One-Click 6-Platform Automated Release

### Step 3.1: Tag & Push (Triggers All 6 Platforms)
```bash
git tag -a v<ver> -m "Release CalChem v<ver>"
git push origin master
git push origin v<ver>
```
This automatically triggers `.github/workflows/release.yml`, which runs:
- `build-release` + `publish-github-release` (Windows/Linux/macOS CPU archives + `SHA256SUMS.txt`)
- `publish-crates` (14 crates in topological order; skips `already exists`; sleeps `630s` and retries up to 4× on HTTP `429` new-crate burst limits)
- `publish-npm` (`npm pkg fix` + `npm pack --dry-run` + `npm publish --access public`, skips `previously published`)
- `publish-pypi` (`python -m build` + `twine check` + `twine upload --skip-existing`)
- `mirror-git-platforms` (idempotent push of `master` and `v<ver>` to Gitee & GitLab without `--force-with-lease` on ad-hoc URLs)

### Step 3.2: Upload Local Multi-Arch CUDA Windows Asset
Stage the frozen CUDA archive on `D:\` (never inside `E:\`), generate `SHA256SUMS-cuda.txt`, and attach to the GitHub Release:
```powershell
gh release upload v<ver> "$BENCHMARK_ROOT\calchem_cli-v<ver>-windows-x86_64-cuda.zip" "$BENCHMARK_ROOT\SHA256SUMS-cuda.txt" --clobber
```

### Step 3.3: Safe Idempotent Retry (`workflow_dispatch`)
To re-sync mirrors or retry registry publishes without rebuilding binaries:
```bash
gh workflow run release.yml --ref master -f tag=v<ver> -f skip_build=true
```

---

## 4. Credential Hygiene & Local Fallback

- **Primary**: Keep `NPM_TOKEN`, `PYPI_API_TOKEN`, `CRATES_IO_TOKEN`, `GITEE_TOKEN`, and `GITLAB_TOKEN` strictly in GitHub Actions Encrypted Secrets (`gh secret set <NAME>` via stdin).
- **Never** embed tokens in `.git/config`, repo files, scripts, or persistent `~/.npmrc`. If a local fallback `npm publish` is ever needed, use an ephemeral `--userconfig` destroyed in a `finally` block and verify `npm whoami` exits non-zero afterward.
- **PowerShell 5.1 `stderr` Trap**: Native CLIs like `calchem_cli.exe --help` may write to `stderr` even on exit `0`; wrap checks cleanly and inspect `$LASTEXITCODE`.

---

## 5. Post-Release All-CI-Green Verification Checklist

- [ ] **GitHub CI**: `CI` workflow **100% green** on `master` across `windows-latest`, `ubuntu-latest`, `macos-latest`, and `Verifier & npm Wrapper Contracts`.
- [ ] **GitHub Release & Pages**: `Release` and `Deploy GitHub Pages` green; `gh release view v<ver>` lists CPU archives + multi-arch CUDA `.zip` + checksums.
- [ ] **crates.io**: All 14 `calchem-*` crates live at `<ver>` (`0 pending`).
- [ ] **npm**: `npm view @yangdw2024/calchem version` == `<ver>` and `npx --yes @yangdw2024/calchem@<ver> --version` exits `0`.
- [ ] **PyPI**: `https://pypi.org/pypi/calchem-qc/json` reports `<ver>`.
- [ ] **Gitee & GitLab**: `git ls-remote` confirms `master` and `v<ver>` match GitHub; GitLab CI pipeline (`.gitlab-ci.yml`) is **100% green**.
- [ ] **Secret Hygiene**: `git remote -v` clean (no embedded tokens) and `repo_redlines_audit.py` reports `ERRORS=0`.
