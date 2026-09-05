@echo off
setlocal
cd /d "%~dp0"
echo [BUILD] SaymTheon modular build

if not exist "src\main.cpp" (
  echo [ERROR] src\main.cpp not found.
  exit /b 1
)
if not exist "src\kernels\compute_backend.cpp" (
  echo [ERROR] src\kernels\compute_backend.cpp not found.
  exit /b 1
)

where g++ >nul 2>nul
if errorlevel 1 (
  echo [ERROR] g++ not found in PATH.
  exit /b 1
)

g++ -std=c++20 -O3 -DNDEBUG -mavx2 -mfma -march=native ^
  src\main.cpp src\kernels\compute_backend.cpp ^
  -o SaymTheon.exe

if errorlevel 1 (
  echo [BUILD] FAILED
  exit /b 1
)

echo [BUILD] OK - SaymTheon.exe
endlocal
