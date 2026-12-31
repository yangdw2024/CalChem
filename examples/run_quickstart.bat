@echo off
setlocal
cd /d "%~dp0"

set "BIN="
if defined CALCHEM_BIN if exist "%CALCHEM_BIN%" set "BIN=%CALCHEM_BIN%"
if "%BIN%"=="" if exist "..\calchem_cli.exe" set "BIN=..\calchem_cli.exe"
if "%BIN%"=="" if exist "calchem_cli.exe" set "BIN=.\calchem_cli.exe"
if "%BIN%"=="" if exist "..\build_target\release\calchem_cli.exe" set "BIN=..\build_target\release\calchem_cli.exe"
if "%BIN%"=="" if exist "..\target\release\calchem_cli.exe" set "BIN=..\target\release\calchem_cli.exe"
if "%BIN%"=="" (
    where calchem >nul 2>nul && set "BIN=calchem"
)
if "%BIN%"=="" (
    where calchem_cli >nul 2>nul && set "BIN=calchem_cli"
)
if "%BIN%"=="" (
    echo [ERROR] Could not find calchem_cli.exe or calchem on PATH.
    echo Run: pip install -U calchem-qc   OR   place calchem_cli.exe next to examples\
    pause
    exit /b 1
)

if not exist "outputs" mkdir "outputs"

echo ======================================================================
echo [1/4] Environment Doctor ^& Live H2O Self-Test
echo ======================================================================
"%BIN%" doctor || exit /b 1

echo.
echo ======================================================================
echo [2/4] Water Single-Point + Export Gaussian .fchk for WaveCraft/Multiwfn
echo ======================================================================
"%BIN%" 01_water.xyz --preset multiwfn --write-fchk outputs\01_water.fchk || exit /b 1

echo.
echo ======================================================================
echo [3/4] Formaldehyde TD-DFT UV-Vis + NTO .fchk + Gaussian .log
echo ======================================================================
"%BIN%" 02_formaldehyde.xyz --task tddft --preset standard --nstates 3 --hole-electron --write-nto-fchk outputs\02_h2co_s1_nto.fchk --write-g16-log outputs\02_h2co_td.log || exit /b 1

echo.
echo ======================================================================
echo [4/4] Open-Shell CH3 Radical EPR g-Tensor ^& Hyperfine A-Tensors
echo ======================================================================
"%BIN%" 03_ch3_radical.xyz --mult 2 --task epr --preset standard || exit /b 1

echo.
echo [DONE] All 4 quickstart tasks succeeded! Check examples\outputs\ for .fchk and .log files.
