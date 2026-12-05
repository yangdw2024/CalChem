#!/usr/bin/env python3
"""Portable, zero-hardcoded-path CalChem public reference benchmark runner."""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

CASES = [
    ("h2o_b3lyp_sp", "h2o.xyz", ["--task", "energy", "--method", "rks", "--xc", "b3lyp", "--basis", "6-31g(d)", "--grid", "fine", "--direct"]),
    ("c2h3f_lr_tddft", "c2h3f.xyz", ["--task", "tddft", "--method", "rks", "--xc", "b3lyp", "--basis", "6-31g(d)", "--grid", "fine", "--direct", "--td-mode", "lr", "--spin", "singlet", "--nstates", "3"]),
]

GEOMS = {
    "h2o.xyz": "3\nh2o\nO 0.0000 0.0000 0.1173\nH 0.0000 0.7572 -0.4692\nH 0.0000 -0.7572 -0.4692\n",
    "c2h3f.xyz": "6\nc2h3f\nC 0.0000 0.6650 0.0000\nC 0.0000 -0.6650 0.0000\nF 1.1800 1.3200 0.0000\nH -0.9300 1.2200 0.0000\nH 0.9400 -1.2000 0.0000\nH -0.9400 -1.2000 0.0000\n",
}


def resolve_binary() -> str:
    env_bin = os.environ.get("CALCHEM_BIN", "").strip()
    if env_bin:
        return env_bin
    exe = "calchem_cli.exe" if os.name == "nt" else "calchem_cli"
    for cand in [Path("build_target/release") / exe, Path("target/release") / exe]:
        if cand.is_file():
            return str(cand.resolve())
    found = shutil.which(exe)
    if found:
        return found
    raise FileNotFoundError(f"Could not locate {exe}. Set CALCHEM_BIN or run cargo build --release -p calchem-cli.")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=Path("bench_out"))
    args = ap.parse_args()

    exe = resolve_binary()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    geom_dir = args.out_dir / "geometries"
    geom_dir.mkdir(parents=True, exist_ok=True)
    for name, text in GEOMS.items():
        (geom_dir / name).write_text(text, encoding="utf-8")

    env = os.environ.copy()
    env["RAYON_NUM_THREADS"] = str(args.threads)
    env["OMP_NUM_THREADS"] = "1"

    summary = []
    for case_id, geom_name, flags in CASES:
        out_json = args.out_dir / f"{case_id}.json"
        cmd = [exe, str(geom_dir / geom_name), "--threads", str(args.threads), "--conv-e", "1e-10", "--conv-d", "1e-8", "--json", "--out", str(out_json)] + flags
        if args.gpu:
            cmd.append("--gpu")
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"[FAIL] {case_id}: rc={proc.returncode}\n{proc.stderr}", file=sys.stderr)
            return proc.returncode
        data = json.loads(out_json.read_text(encoding="utf-8"))
        summary.append({
            "case_id": case_id,
            "energy_hartree": data["energy_hartree"],
            "wall_sec": data["timing_sec"]["total_wall_sec"],
            "converged": data["converged"],
            "gpu_kernels": data.get("gpu_kernel_invocations", 0),
            "gpu_fallbacks": data.get("gpu_fallback_invocations", 0),
        })
        print(f"[PASS] {case_id}: E={data['energy_hartree']:.8f} Eh | wall={data['timing_sec']['total_wall_sec']:.2f}s")

    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
