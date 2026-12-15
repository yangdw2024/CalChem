"""Lightweight Python wrapper locating and invoking the native `calchem_cli` binary."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Sequence

__version__ = "0.6.0"


class CalChemBinaryNotFoundError(FileNotFoundError):
    """Raised when `CALCHEM_BIN` is invalid or `calchem_cli` cannot be located."""


def find_binary() -> str:
    """Locate the native `calchem_cli` executable with strict fail-fast `CALCHEM_BIN` semantics."""
    env_bin = os.environ.get("CALCHEM_BIN")
    if env_bin is not None and env_bin.strip() != "":
        cand = Path(env_bin.strip())
        if cand.is_file():
            return str(cand)
        raise CalChemBinaryNotFoundError(
            f"CALCHEM_BIN is set to '{env_bin}', which does not exist or is not a file."
        )

    exe_name = "calchem_cli.exe" if os.name == "nt" else "calchem_cli"
    found = shutil.which(exe_name) or shutil.which("calchem_cli")
    if found:
        return found

    raise CalChemBinaryNotFoundError(
        f"Could not locate '{exe_name}' on PATH. Set CALCHEM_BIN or download a native binary "
        "from https://github.com/yangdw2024/CalChem/releases."
    )


def run_calchem(args: Sequence[str], **kwargs) -> subprocess.CompletedProcess:
    """Invoke the native `calchem_cli` binary with `args`."""
    binary = find_binary()
    return subprocess.run([binary, *args], **kwargs)
