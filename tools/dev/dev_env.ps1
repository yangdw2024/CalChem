# CalChem development environment (dot-source this file):  . .\tools\dev\dev_env.ps1
# Redirects every cache / temp / output path to E: (inside build_target\, already git-ignored)
# and pins the D: toolchains. Nothing is written to C:.
$script:CalChemRepo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$rt = Join-Path $script:CalChemRepo 'build_target\runtime'

$env:CALCHEM_PYTHON = if ($env:CALCHEM_PYTHON) { $env:CALCHEM_PYTHON } else { (Get-Command python -ErrorAction SilentlyContinue).Source }
$env:CALCHEM_CARGO  = if ($env:CALCHEM_CARGO)  { $env:CALCHEM_CARGO }  else { (Get-Command cargo -ErrorAction SilentlyContinue).Source }
$env:CALCHEM_RUFF   = if ($env:CALCHEM_RUFF)   { $env:CALCHEM_RUFF }   else { (Get-Command ruff -ErrorAction SilentlyContinue).Source }

if (-not $env:CARGO_HOME)  { $env:CARGO_HOME  = Join-Path $rt 'cargo' }
if (-not $env:RUSTUP_HOME) { $env:RUSTUP_HOME = Join-Path $rt 'rustup' }
$env:RUSTUP_NO_UPDATE_CHECK = '1'
$env:CARGO_TARGET_DIR = Join-Path $script:CalChemRepo 'build_target'
$env:RAYON_NUM_THREADS = '4'

$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONNOUSERSITE = '1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'

$env:TEMP = Join-Path $rt 'temp'
$env:TMP = $env:TEMP
$env:CALCHEM_DATA = Join-Path $rt 'data'
$env:CALCHEM_RUN_DIR = Join-Path $rt 'external'
$env:CALCHEM_CONFIG = Join-Path $rt 'config.json'
$env:NUMBA_CACHE_DIR = Join-Path $rt 'numba'
$env:MPLCONFIGDIR = Join-Path $rt 'matplotlib'
$env:XDG_CACHE_HOME = Join-Path $rt 'cache'
$env:CUPY_CACHE_DIR = Join-Path $rt 'cupy'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'

New-Item -ItemType Directory -Force -Path $env:TEMP, $env:CALCHEM_DATA, $env:CALCHEM_RUN_DIR, `
    $env:NUMBA_CACHE_DIR, $env:MPLCONFIGDIR, $env:XDG_CACHE_HOME, $env:CUPY_CACHE_DIR | Out-Null
