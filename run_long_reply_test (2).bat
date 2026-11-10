@echo off
setlocal
cd /d "%~dp0"
set "PATH=C:\winlibs\mingw64\bin;%PATH%"
set "OMP_DYNAMIC=FALSE"
set "OMP_NUM_THREADS=6"
SaymTheon.exe --ctx 256 --max-tokens 128 --prompt "What does an inference engine do? Answer in one sentence."
pause
endlocal
