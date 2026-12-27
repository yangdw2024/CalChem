#!/usr/bin/env python3
"""Portable, zero-hardcoded-path 5-engine international benchmark harness for CalChem v0.9.0.

Runs strictly serially at matched thread counts (default: 8T) across:
  - CalChem (Pure CPU & CUDA --gpu)
  - PySCF (via PYSCF_RUNNER or local python with pyscf)
  - ORCA (via ORCA_BIN or PATH)
  - Gaussian 16 (via G16_BIN or PATH)
  - REST (via REST_CMD or PATH)

All outputs, raw logs, scratch dirs, and summary JSON/CSV files are written under --out-dir.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import pathlib
import re
import shlex
import shutil
import subprocess
import sys
import time
from typing import Any

EH_TO_KCAL = 627.5094740631
EH_TO_EV = 27.211386245988
BOHR_TO_ANG = 0.529177210903

SUITE_DIR = pathlib.Path(__file__).resolve().parent
MANIFEST_PATH = SUITE_DIR / "suite_manifest.json"


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def kill_tree(pid: int) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        try:
            os.killpg(os.getpgid(pid), 9)
        except Exception:
            try:
                os.kill(pid, 9)
            except Exception:
                pass


def run_cmd_to_files(
    cmd: list[str],
    stdout_path: pathlib.Path,
    stderr_path: pathlib.Path,
    env: dict[str, str],
    cwd: pathlib.Path | None = None,
    timeout: int = 300,
) -> tuple[int, float, bool]:
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    timed_out = False
    with stdout_path.open("wb") as out_f, stderr_path.open("wb") as err_f:
        proc = subprocess.Popen(
            cmd,
            stdout=out_f,
            stderr=err_f,
            env=env,
            cwd=str(cwd) if cwd else None,
            start_new_session=(os.name != "nt"),
        )
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            kill_tree(proc.pid)
            rc = -9
            try:
                proc.wait(timeout=10)
            except Exception:
                pass
    dt = time.perf_counter() - t0
    return rc, dt, timed_out


def read_xyz(path: pathlib.Path) -> list[tuple[str, float, float, float]]:
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    n = int(lines[0].strip())
    atoms = []
    for ln in lines[2 : 2 + n]:
        p = ln.split()
        atoms.append((p[0], float(p[1]), float(p[2]), float(p[3])))
    return atoms


def xyz_coords_str(atoms: list[tuple[str, float, float, float]]) -> str:
    return "\n".join(f"{el:<2s} {x:14.8f} {y:14.8f} {z:14.8f}" for el, x, y, z in atoms)


def resolve_engines() -> dict[str, str | None]:
    exe = "calchem_cli.exe" if os.name == "nt" else "calchem_cli"
    calchem = os.environ.get("CALCHEM_BIN", "").strip() or None
    if not calchem:
        for cand in [
            SUITE_DIR.parent.parent / "target" / "release" / exe,
            SUITE_DIR.parent.parent / "build_target" / "release" / exe,
        ]:
            if cand.is_file():
                calchem = str(cand.resolve())
                break
        if not calchem:
            calchem = shutil.which(exe) or shutil.which("calchem_cli")

    pyscf_runner = os.environ.get("PYSCF_RUNNER", "").strip() or None
    orca = os.environ.get("ORCA_BIN", "").strip() or shutil.which("orca")
    g16 = os.environ.get("G16_BIN", "").strip() or shutil.which("g16")
    rest = os.environ.get("REST_CMD", "").strip() or shutil.which("rest")
    return {
        "calchem": calchem,
        "pyscf_runner": pyscf_runner,
        "orca": orca,
        "g16": g16,
        "rest": rest,
    }


def make_env(threads: int, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["RAYON_NUM_THREADS"] = str(threads)
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    if extra:
        env.update(extra)
    return env


def run_calchem_energy(
    bin_path: str,
    xyz_path: pathlib.Path,
    out_dir: pathlib.Path,
    tag: str,
    flags: list[str],
    threads: int,
    charge: int = 0,
    mult: int = 1,
    gpu: bool = False,
    timeout: int = 300,
) -> dict[str, Any]:
    out_json = out_dir / f"{tag}.json"
    out_log = out_dir / f"{tag}.stdout.log"
    err_log = out_dir / f"{tag}.stderr.log"
    cmd = [
        bin_path, str(xyz_path),
        "--threads", str(threads),
        "--charge", str(charge),
        "--mult", str(mult),
        "--json", "--out", str(out_json),
        *flags,
    ]
    if gpu and "--gpu" not in cmd:
        cmd.append("--gpu")
    rc, wall, timed_out = run_cmd_to_files(cmd, out_log, err_log, make_env(threads), timeout=timeout)
    res: dict[str, Any] = {
        "engine": "calchem_gpu" if gpu else "calchem_cpu",
        "tag": tag,
        "rc": rc,
        "timed_out": timed_out,
        "wall_sec": round(wall, 4),
        "energy_eh": None,
        "converged": False,
        "gpu_kernels": 0,
        "gpu_fallbacks": 0,
        "json_path": str(out_json),
        "geom_sha256": sha256_file(xyz_path),
    }
    if rc == 0 and out_json.is_file():
        try:
            d = json.loads(out_json.read_text(encoding="utf-8"))
            res["converged"] = bool(d.get("converged", False))
            res["energy_eh"] = d.get("energy_hartree")
            res["reported_wall_sec"] = (d.get("timing_sec") or {}).get("total_wall_sec")
            res["gpu_kernels"] = int(d.get("gpu_kernel_invocations", 0) or 0)
            res["gpu_fallbacks"] = int(d.get("gpu_fallback_invocations", 0) or 0)
            res["raw"] = d
        except Exception as exc:
            res["parse_error"] = str(exc)
    else:
        res["stderr_tail"] = err_log.read_text(encoding="utf-8", errors="replace")[-600:] if err_log.is_file() else ""
    return res


def run_orca_job(
    orca_bin: str,
    inp_text: str,
    work_dir: pathlib.Path,
    tag: str,
    timeout: int = 300,
) -> tuple[int, float, bool, pathlib.Path]:
    work_dir.mkdir(parents=True, exist_ok=True)
    inp = work_dir / f"{tag}.inp"
    out = work_dir / f"{tag}.out"
    err = work_dir / f"{tag}.err"
    inp.write_text(inp_text, encoding="utf-8")
    env = make_env(1)
    rc, wall, timed_out = run_cmd_to_files([orca_bin, str(inp)], out, err, env, cwd=work_dir, timeout=timeout)
    return rc, wall, timed_out, out


def parse_orca_energy(out_path: pathlib.Path) -> float | None:
    if not out_path.is_file():
        return None
    txt = out_path.read_text(encoding="utf-8", errors="replace")
    if "ORCA TERMINATED NORMALLY" not in txt:
        return None
    hits = re.findall(r"FINAL SINGLE POINT ENERGY\s+(-?\d+\.\d+)", txt)
    return float(hits[-1]) if hits else None


def run_g16_job(
    g16_bin: str,
    gjf_text: str,
    work_dir: pathlib.Path,
    scr_dir: pathlib.Path,
    tag: str,
    timeout: int = 300,
) -> tuple[int, float, bool, pathlib.Path]:
    work_dir.mkdir(parents=True, exist_ok=True)
    scr_dir.mkdir(parents=True, exist_ok=True)
    gjf = work_dir / f"{tag}.gjf"
    log = work_dir / f"{tag}.log"
    err = work_dir / f"{tag}.err"
    gjf.write_text(gjf_text, encoding="utf-8")
    env = os.environ.copy()
    env["GAUSS_SCRDIR"] = str(scr_dir)
    rc, wall, timed_out = run_cmd_to_files([g16_bin, str(gjf), str(log)], err, err, env, cwd=work_dir, timeout=timeout)
    # Clean large scratch files
    for pat in ("*.rwf", "*.int", "*.d2e", "*.scr"):
        for f in scr_dir.glob(pat):
            try:
                f.unlink()
            except Exception:
                pass
    return rc, wall, timed_out, log


def parse_g16_energy(log_path: pathlib.Path) -> float | None:
    if not log_path.is_file():
        return None
    txt = log_path.read_text(encoding="utf-8", errors="replace")
    if "Normal termination of Gaussian" not in txt:
        return None
    hits = re.findall(r"SCF Done:\s+E\([^)]+\)\s*=\s*(-?\d+\.\d+)", txt)
    return float(hits[-1]) if hits else None


def run_pyscf_script(
    pyscf_runner: str | None,
    script_text: str,
    work_dir: pathlib.Path,
    tag: str,
    threads: int,
    timeout: int = 300,
) -> tuple[int, float, bool, dict[str, Any] | None, str]:
    work_dir.mkdir(parents=True, exist_ok=True)
    sp = work_dir / f"{tag}.py"
    out = work_dir / f"{tag}.stdout.log"
    err = work_dir / f"{tag}.stderr.log"
    sp.write_text(script_text, encoding="utf-8")
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)
    env["OPENBLAS_NUM_THREADS"] = str(threads)
    env["MKL_NUM_THREADS"] = str(threads)
    if pyscf_runner:
        cmd = [sys.executable, "-X", "utf8", pyscf_runner, str(sp)]
    else:
        cmd = [sys.executable, "-X", "utf8", str(sp)]
    rc, wall, timed_out = run_cmd_to_files(cmd, out, err, env, timeout=timeout)
    txt = out.read_text(encoding="utf-8", errors="replace") if out.is_file() else ""
    parsed = None
    for line in reversed(txt.splitlines()):
        if line.startswith("CALCHEM_BENCH_JSON:"):
            try:
                parsed = json.loads(line.split("CALCHEM_BENCH_JSON:", 1)[1].strip())
            except Exception:
                pass
            break
    err_tail = err.read_text(encoding="utf-8", errors="replace")[-500:] if err.is_file() else ""
    return rc, wall, timed_out, parsed, err_tail


def write_csv(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    keys: list[str] = []
    for r in rows:
        for k in r.keys():
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description="CalChem v0.9.0 portable 5-engine international benchmark suite.")
    ap.add_argument("--suite", choices=["gmtkn55", "s66", "questdb", "five_engine", "all"], default="all")
    ap.add_argument("--engines", default="calchem_cpu,calchem_gpu,pyscf,orca,g16,rest")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    args = ap.parse_args()

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    bins = resolve_engines()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    print("Resolved engines:", json.dumps(bins, indent=2))

    # Write engine metadata
    meta: dict[str, Any] = {
        "threads": args.threads,
        "suite": args.suite,
        "engines": bins,
        "calchem_sha256": sha256_file(pathlib.Path(bins["calchem"])) if bins["calchem"] else None,
        "manifest_version": manifest["version"],
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Suite harness ready (out_dir={out_dir}). Use dedicated stage scripts or invoke via CLI.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
