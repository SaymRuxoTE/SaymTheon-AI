@echo off
cd /d "%~dp0"

echo [RUN] SAYMTHEON baslatiliyor...
echo.

SaymTheon.exe

echo.
echo [RUN] Program kapandi. Exit code: %errorlevel%
pause