# CalChem Google Colab GPU Benchmark & Resume

Run `tools/colab/calchem_colab_gpu_bench.sh` in a Google Colab GPU runtime (T4, L4, A100, or H100) with Google Drive mounted so SCF/CPKS/TDDFT checkpoints survive disconnects.

## Quick Start (Colab Cell)

```python
from google.colab import drive
drive.mount('/content/drive')
```

```bash
chmod +x tools/colab/calchem_colab_gpu_bench.sh

# Auto-detect GPU arch (T4=sm_75, L4=sm_89, A100=sm_80, H100=sm_90), build & benchmark:
bash tools/colab/calchem_colab_gpu_bench.sh

# Or run a specific large molecule (.xyz / .gjf) with persistent Drive checkpoints:
CALCHEM_BASIS="def2-svp" CALCHEM_XC="b3lyp" \
  bash tools/colab/calchem_colab_gpu_bench.sh /content/drive/MyDrive/calchem_bench/inputs/1_dntt.xyz
```

If Colab disconnects mid-run, re-run the exact same command: the script automatically detects `scf.checkpoint.json` (and `cpks_*.checkpoint.json`) under `/content/drive/MyDrive/calchem_bench/checkpoints/` and passes `--resume`.

## Outputs
- `/content/drive/MyDrive/calchem_bench/runs/<timestamp>/summary.csv`: `wall_sec`, `energy_hartree`, `gpu_kernel_invocations`, `gpu_fallback_invocations`, `vram_mb`, `status`
- `/content/drive/MyDrive/calchem_bench/checkpoints/<mol>_<task>_<xc>/`: atomic checkpoints (`scf.checkpoint.json`, `cpks_polar.checkpoint.json`, `cpks_nmr.checkpoint.json`, `tddft.checkpoint.json`)
