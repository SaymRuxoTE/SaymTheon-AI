@echo off
cd /d "%~dp0"
echo [TEST] 256 context / maximum 128 new tokens
SaymTheon.exe --ctx 256 --max-tokens 128 --prompt "What does an inference engine do? Answer in one sentence."
echo.
pause
