"""Zero-config Python launcher and auto-downloader for the native `calchem_cli` engine."""

from __future__ import annotations

import hashlib
import os
import platform
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Sequence

__version__ = "0.10.1"

DEFAULT_RELEASE_BASE = "https://github.com/yangdw2024/CalChem/releases/download"


class CalChemBinaryNotFoundError(FileNotFoundError):
    """Raised when `CALCHEM_BIN` is invalid or `calchem_cli` cannot be located or downloaded."""


def _exe_name() -> str:
    return "calchem_cli.exe" if os.name == "nt" else "calchem_cli"


def _resolve_platform_asset() -> str:
    sys_name = sys.platform
    machine = platform.machine().lower()
    if os.name == "nt" or sys_name.startswith("win"):
        if machine in ("amd64", "x86_64", "arm64", "aarch64"):
            return "calchem_cli-windows-x86_64.zip"
    elif sys_name == "darwin":
        if machine in ("arm64", "aarch64", "x86_64"):
            return "calchem_cli-macos-arm64-cpu.tar.gz"
    elif sys_name.startswith("linux"):
        if machine in ("x86_64", "amd64"):
            return "calchem_cli-linux-x86_64.tar.gz"
    raise CalChemBinaryNotFoundError(
        f"Prebuilt CalChem binary is not available for platform '{sys_name}/{machine}'. "
        "Build from source with: cargo install --git https://github.com/yangdw2024/CalChem calchem-cli"
    )


def _cache_dir(version: str = __version__) -> Path:
    override = os.environ.get("CALCHEM_CACHE_DIR", "").strip()
    if override:
        return Path(override) / f"v{version}"
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
        return base / "CalChem" / "bin" / f"v{version}"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "CalChem" / "bin" / f"v{version}"
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(xdg) if xdg else (Path.home() / ".cache")
    return base / "calchem" / "bin" / f"v{version}"


def _parse_expected_sha256(sums_text: str, asset_name: str) -> str:
    for raw_line in sums_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) >= 2:
            digest = parts[0].strip().lower()
            fname = parts[-1].lstrip("*").strip()
            if Path(fname).name == asset_name and len(digest) == 64:
                return digest
    raise CalChemBinaryNotFoundError(
        f"Asset '{asset_name}' was not found in release SHA256SUMS.txt."
    )


def _download_bytes(url: str, dest: Path | None = None, timeout: int = 120) -> bytes:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": f"calchem-qc/{__version__} (Python)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if dest is None:
                return resp.read()
            hasher = hashlib.sha256()
            with dest.open("wb") as fh:
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    fh.write(chunk)
                    hasher.update(chunk)
            return hasher.hexdigest().encode("ascii")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise CalChemBinaryNotFoundError(
            f"Failed to download '{url}': {exc}\n"
            "Tip (Mainland China / proxy): set HTTPS_PROXY or "
            "CALCHEM_RELEASE_BASE_URL=https://ghfast.top/https://github.com/yangdw2024/CalChem/releases/download"
        ) from exc


def _safe_extract_archive(archive_path: Path, extract_dir: Path) -> Path:
    exe = _exe_name()
    root_resolved = extract_dir.resolve()
    if archive_path.name.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            for member in zf.infolist():
                target = (extract_dir / member.filename).resolve()
                if root_resolved != target and root_resolved not in target.parents:
                    raise CalChemBinaryNotFoundError(
                        f"Unsafe zip path traversal entry rejected: {member.filename}"
                    )
            zf.extractall(extract_dir)
    else:
        with tarfile.open(archive_path, "r:gz") as tf:
            for member in tf.getmembers():
                if member.issym() or member.islnk():
                    raise CalChemBinaryNotFoundError(
                        f"Symlink/hardlink in release archive rejected: {member.name}"
                    )
                target = (extract_dir / member.name).resolve()
                if root_resolved != target and root_resolved not in target.parents:
                    raise CalChemBinaryNotFoundError(
                        f"Unsafe tar path traversal entry rejected: {member.name}"
                    )
            try:
                tf.extractall(extract_dir, filter="data")
            except TypeError:
                tf.extractall(extract_dir)

    direct = extract_dir / exe
    if direct.is_file():
        return direct
    for candidate in extract_dir.rglob(exe):
        if candidate.is_file():
            return candidate
    raise CalChemBinaryNotFoundError(
        f"Extracted '{archive_path.name}', but '{exe}' was not found inside the archive."
    )


def ensure_downloaded_binary(version: str = __version__) -> str:
    """Download, SHA-256 verify, and cache the OS-matched GitHub Release `calchem_cli` binary."""
    exe = _exe_name()
    cdir = _cache_dir(version)
    cached_bin = cdir / exe
    if cached_bin.is_file():
        return str(cached_bin)

    asset = _resolve_platform_asset()
    base_url = os.environ.get("CALCHEM_RELEASE_BASE_URL", DEFAULT_RELEASE_BASE).rstrip("/")
    tag_url = f"{base_url}/v{version}"
    sums_url = f"{tag_url}/SHA256SUMS.txt"
    asset_url = f"{tag_url}/{asset}"

    print(
        f"[calchem] First-time setup: downloading prebuilt {asset} (v{version})...",
        file=sys.stderr,
    )
    sums_text = _download_bytes(sums_url, timeout=30).decode("utf-8", errors="replace")
    expected_sha = _parse_expected_sha256(sums_text, asset)

    cdir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="calchem_dl_", dir=str(cdir.parent)) as tmp_str:
        tmp_dir = Path(tmp_str)
        archive_file = tmp_dir / asset
        actual_sha = _download_bytes(asset_url, dest=archive_file, timeout=300).decode("ascii")
        if actual_sha.lower() != expected_sha.lower():
            raise CalChemBinaryNotFoundError(
                f"SHA-256 checksum mismatch for '{asset}': expected {expected_sha}, got {actual_sha}"
            )
        unpack_dir = tmp_dir / "unpacked"
        unpack_dir.mkdir(parents=True, exist_ok=True)
        extracted_bin = _safe_extract_archive(archive_file, unpack_dir)

        if os.name != "nt":
            extracted_bin.chmod(
                extracted_bin.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
            )
        staged = cdir / f"{exe}.{os.getpid()}.tmp"
        shutil.copy2(extracted_bin, staged)
        if os.name != "nt":
            staged.chmod(staged.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        os.replace(staged, cached_bin)

    if sys.platform == "darwin":
        subprocess.run(
            ["xattr", "-cr", str(cached_bin)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    print(f"[calchem] Verified SHA-256 and cached engine at {cached_bin}", file=sys.stderr)
    return str(cached_bin)


def find_binary(*, auto_download: bool | None = None) -> str:
    """Locate `calchem_cli` with strict fail-fast `CALCHEM_BIN` semantics and automatic release caching."""
    env_bin = os.environ.get("CALCHEM_BIN")
    if env_bin is not None and env_bin.strip() != "":
        cand = Path(env_bin.strip())
        if cand.is_file():
            return str(cand)
        raise CalChemBinaryNotFoundError(
            f"CALCHEM_BIN is set to '{env_bin}', which does not exist or is not a file."
        )

    exe_name = _exe_name()
    found = shutil.which(exe_name) or shutil.which("calchem_cli")
    if found:
        return found

    cached = _cache_dir(__version__) / exe_name
    if cached.is_file():
        return str(cached)

    if auto_download is None:
        no_dl = os.environ.get("CALCHEM_NO_AUTO_DOWNLOAD", "").strip().lower()
        auto_download = no_dl not in ("1", "true", "yes")

    if auto_download:
        return ensure_downloaded_binary(__version__)

    raise CalChemBinaryNotFoundError(
        f"Could not locate '{exe_name}' on PATH or cache (auto-download disabled). "
        "Set CALCHEM_BIN or download from https://github.com/yangdw2024/CalChem/releases."
    )


def run_calchem(args: Sequence[str], **kwargs) -> subprocess.CompletedProcess:
    """Invoke the native `calchem_cli` binary with `args`."""
    binary = find_binary()
    return subprocess.run([binary, *args], **kwargs)
