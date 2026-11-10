@echo off
setlocal
cd /d "%~dp0"
set "PATH=C:\winlibs\mingw64\bin;%PATH%"
set "OMP_DYNAMIC=FALSE"
set "OMP_NUM_THREADS=6"
echo [RUN] Benchmark with 6 OpenMP threads
SaymTheon.exe --ctx 256 --max-tokens 128 --benchmark --prompt "Explain edge AI in one short sentence."
echo.
echo [TIP] Repeat with OMP_NUM_THREADS=12 to compare SMT performance.
pause
endlocal
