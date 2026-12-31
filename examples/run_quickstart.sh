#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

BIN=""
if [[ -n "${CALCHEM_BIN:-}" && -x "${CALCHEM_BIN}" ]]; then
  BIN="${CALCHEM_BIN}"
elif [[ -x "../calchem_cli" ]]; then
  BIN="../calchem_cli"
elif [[ -x "./calchem_cli" ]]; then
  BIN="./calchem_cli"
elif [[ -x "../build_target/release/calchem_cli" ]]; then
  BIN="../build_target/release/calchem_cli"
elif [[ -x "../target/release/calchem_cli" ]]; then
  BIN="../target/release/calchem_cli"
elif command -v calchem >/dev/null 2>&1; then
  BIN="calchem"
elif command -v calchem_cli >/dev/null 2>&1; then
  BIN="calchem_cli"
else
  echo "[ERROR] Could not find calchem or calchem_cli. Run: pip install -U calchem-qc" >&2
  exit 1
fi

mkdir -p outputs

echo "=== [1/4] Environment Doctor & Live H2O Self-Test ==="
"$BIN" doctor

echo "=== [2/4] Water Single-Point + WaveCraft/Multiwfn .fchk Export ==="
"$BIN" 01_water.xyz --preset multiwfn --write-fchk outputs/01_water.fchk

echo "=== [3/4] Formaldehyde TD-DFT UV-Vis + NTO .fchk + Gaussian .log ==="
"$BIN" 02_formaldehyde.xyz --task tddft --preset standard --nstates 3 --hole-electron \
  --write-nto-fchk outputs/02_h2co_s1_nto.fchk --write-g16-log outputs/02_h2co_td.log

echo "=== [4/4] Open-Shell CH3 Radical EPR g-Tensor & Hyperfine A-Tensors ==="
"$BIN" 03_ch3_radical.xyz --mult 2 --task epr --preset standard

echo "[DONE] All 4 quickstart tasks succeeded! Outputs written to examples/outputs/."
