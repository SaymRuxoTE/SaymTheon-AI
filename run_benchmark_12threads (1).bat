@echo off
setlocal
cd /d "%~dp0"
set "PATH=C:\winlibs\mingw64\bin;%PATH%"
set "OMP_DYNAMIC=FALSE"
set "OMP_NUM_THREADS=12"
echo [RUN] Benchmark with 12 OpenMP threads
SaymTheon.exe --ctx 256 --max-tokens 128 --benchmark --prompt "Explain edge AI in one short sentence."
pause
endlocal
