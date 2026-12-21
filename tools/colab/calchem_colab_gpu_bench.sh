#!/usr/bin/env bash
set -euo pipefail

# CalChem Google Colab One-Click GPU Benchmark Runner (with persistent Drive checkpoints)
# Guardrails: pure Rust + native CUDA, no version bump, OMP_NUM_THREADS=1.

DRIVE_ROOT="${CALCHEM_DRIVE_ROOT:-/content/drive/MyDrive/calchem_bench}"
RUN_TAG="${CALCHEM_RUN_TAG:-$(date -u +%Y%m%d_%H%M%S)}"
OUT_DIR="${DRIVE_ROOT}/runs/${RUN_TAG}"
CKPT_DIR="${DRIVE_ROOT}/checkpoints"
BASIS="${CALCHEM_BASIS:-6-31g(d,p)}"
XC="${CALCHEM_XC:-b3lyp}"
EXTRA_MOLECULE="${1:-}"

mkdir -p "${OUT_DIR}" "${CKPT_DIR}"

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found. Select a GPU runtime in Google Colab." >&2
  exit 1
fi

GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1 | xargs)"
GPU_VRAM_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n1 | xargs)"
CPU_CORES="$(nproc || echo 4)"

case "${GPU_NAME}" in
  *H100*) CUDA_ARCH="sm_90" ;;
  *L4*)   CUDA_ARCH="sm_89" ;;
  *A100*) CUDA_ARCH="sm_80" ;;
  *T4*)   CUDA_ARCH="sm_75" ;;
  *V100*) CUDA_ARCH="sm_70" ;;
  *)
    CAP="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '.[:space:]')"
    CUDA_ARCH="sm_${CAP:-80}"
    ;;
esac

export CALCHEM_CUDA_ARCHS="${CUDA_ARCH}"
export OMP_NUM_THREADS=1
export RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-$(( CPU_CORES > 8 ? 8 : CPU_CORES ))}"

echo "=== CalChem Colab GPU Benchmark ==="
echo "GPU         : ${GPU_NAME} (${GPU_VRAM_MB} MB) -> CALCHEM_CUDA_ARCHS=${CALCHEM_CUDA_ARCHS}"
echo "Threads     : OMP_NUM_THREADS=${OMP_NUM_THREADS}, RAYON_NUM_THREADS=${RAYON_NUM_THREADS}"
echo "Method/Basis: rks/${XC}/${BASIS}"
echo "Checkpoints : ${CKPT_DIR}"
echo "Output Dir  : ${OUT_DIR}"

# Build release binary once (keep --jobs 2 to avoid OOM on Colab hosts)
if [[ ! -x "target/release/calchem_cli" ]]; then
  echo "[1/3] Building calchem_cli (--release --jobs 2, ${CALCHEM_CUDA_ARCHS})..."
  cargo build --release -p calchem-cli --jobs 2
else
  echo "[1/3] Reusing existing target/release/calchem_cli"
fi
BIN="./target/release/calchem_cli"

CSV_LOG="${OUT_DIR}/summary.csv"
if [[ ! -f "${CSV_LOG}" ]]; then
  echo "name,task,basis,n_atoms,n_ao,wall_sec,energy_hartree,gpu_kernels,gpu_fallbacks,vram_mb,status" > "${CSV_LOG}"
fi

# Create H2O smoke geometry if missing
SMOKE_XYZ="${OUT_DIR}/h2o_smoke.xyz"
cat > "${SMOKE_XYZ}" << 'EOF'
3
H2O smoke test
O  0.000000  0.000000  0.117300
H  0.000000  0.757200 -0.469200
H  0.000000 -0.757200 -0.469200
EOF

run_bench() {
  local name="$1"
  local geom="$2"
  local task="$3"
  local extra_flags="${4:-}"
  local mol_ckpt="${CKPT_DIR}/${name}_${task}_${XC}"
  local json_out="${OUT_DIR}/${name}_${task}.json"
  local resume_flag=""

  if [[ -f "${mol_ckpt}/scf.checkpoint.json" ]]; then
    echo " -> Resuming ${name} (${task}) from ${mol_ckpt}"
    resume_flag="--resume ${mol_ckpt}"
  else
    echo " -> Running ${name} (${task}) with checkpoint dir ${mol_ckpt}"
  fi

  local t0 t1 wall
  t0="$(date +%s.%N)"
  set +e
  # shellcheck disable=SC2086
  "${BIN}" "${geom}" --task "${task}" --method rks --xc "${XC}" --basis "${BASIS}" \
    --gpu --checkpoint "${mol_ckpt}" ${resume_flag} ${extra_flags} --json > "${json_out}"
  local rc=$?
  set -e
  t1="$(date +%s.%N)"
  wall="$(python3 -c "print(f'{float(${t1}) - float(${t0}):.3f}')")"

  if [[ ${rc} -ne 0 ]]; then
    echo "WARN: ${name} (${task}) exited with code ${rc} after ${wall}s (partial checkpoint retained)"
    echo "${name},${task},${BASIS},0,0,${wall},0,0,0,${GPU_VRAM_MB},failed_${rc}" >> "${CSV_LOG}"
    return 0
  fi

  python3 - "${name}" "${task}" "${BASIS}" "${wall}" "${GPU_VRAM_MB}" "${json_out}" "${CSV_LOG}" << 'PY'
import json, sys
name, task, basis, wall, vram, jpath, cpath = sys.argv[1:]
d = json.load(open(jpath, "r", encoding="utf-8"))
row = [
    name,
    task,
    basis,
    str(d.get("n_atoms", 0)),
    str(d.get("n_ao", 0)),
    wall,
    f"{d.get('energy_hartree', 0.0):.12f}",
    str(d.get("gpu_kernel_invocations", 0)),
    str(d.get("gpu_fallback_invocations", 0)),
    vram,
    d.get("status", "unknown"),
]
with open(cpath, "a", encoding="utf-8") as f:
    f.write(",".join(row) + "\n")
print(f"    OK | E={row[6]} Ha | wall={wall}s | n_ao={row[4]} | gpu_k={row[7]} | gpu_fb={row[8]}")
PY
}

echo "[2/3] Running H2O smoke test (energy + polar + resume check)..."
run_bench "h2o_smoke" "${SMOKE_XYZ}" "energy"
run_bench "h2o_smoke" "${SMOKE_XYZ}" "polar"

echo "[3/3] Running staged large-molecule benchmarks..."
if [[ -n "${EXTRA_MOLECULE}" ]]; then
  if [[ -f "${EXTRA_MOLECULE}" ]]; then
    STEM="$(basename "${EXTRA_MOLECULE%.*}")"
    run_bench "${STEM}" "${EXTRA_MOLECULE}" "energy" "--rij --cosx"
    run_bench "${STEM}" "${EXTRA_MOLECULE}" "polar" "--rij --cosx"
  else
    echo "ERROR: Supplied molecule file not found: ${EXTRA_MOLECULE}" >&2
    exit 1
  fi
else
  for candidate in \
    "examples/caffeine.xyz" \
    "examples/1_dntt.xyz" \
    "examples/pm6_l8bo.xyz" \
    "${DRIVE_ROOT}/inputs/caffeine.xyz" \
    "${DRIVE_ROOT}/inputs/1_dntt.xyz" \
    "${DRIVE_ROOT}/inputs/pm6_l8bo.xyz"; do
    if [[ -f "${candidate}" ]]; then
      STEM="$(basename "${candidate%.*}")"
      run_bench "${STEM}" "${candidate}" "energy" "--rij --cosx"
    fi
  done
fi

echo "=== Summary (${CSV_LOG}) ==="
cat "${CSV_LOG}"
