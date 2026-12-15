"""CLI entrypoint forwarding arguments directly to native `calchem_cli`."""

from __future__ import annotations

import subprocess
import sys

from . import CalChemBinaryNotFoundError, __version__, find_binary


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args in (["--wrapper-version"],):
        print(f"calchem-qc {__version__}")
        return 0
    try:
        binary = find_binary()
    except CalChemBinaryNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    proc = subprocess.run([binary, *args])
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
