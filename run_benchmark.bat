@echo off
cd /d "%~dp0"
echo [BENCH] 256 context / 128 token ceiling
SaymTheon.exe --ctx 256 --max-tokens 128 --benchmark --prompt "Explain edge AI in one short sentence."
echo.
pause
