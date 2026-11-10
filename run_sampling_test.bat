@echo off
cd /d "%~dp0"

echo [RUN] SAYMTHEON sampling test (Q3_K high-mask fix + sampler tuning)
echo [SAMPLER-TEST] temperature=0.7 top_k=40 top_p=0.90 repeat_penalty=1.25
echo.

SaymTheon.exe --temperature 0.7 --top-k 40 --top-p 0.90 --repeat-penalty 1.25

echo.
echo [RUN] Program kapandi. Exit code: %errorlevel%
pause
