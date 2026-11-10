@echo off
setlocal
cd /d "%~dp0"

set "GXX=C:\winlibs\mingw64\bin\g++.exe"

echo [BUILD] SaymTheon modular build
echo.

if not exist "%GXX%" (
    echo [ERROR] g++.exe bulunamadi:
    echo %GXX%
    goto :failed
)

if not exist "src\main.cpp" (
    echo [ERROR] src\main.cpp not found.
    goto :failed
)

if not exist "src\kernels\compute_backend.cpp" (
    echo [ERROR] compute_backend.cpp not found.
    goto :failed
)

echo [BUILD] Compiling...
"%GXX%" -std=c++20 -O3 -DNDEBUG -mavx2 -mfma -march=native -fopenmp ^
    src\main.cpp src\kernels\compute_backend.cpp ^
    -o SaymTheon.exe

if errorlevel 1 goto :failed

echo.
echo [BUILD] OK - SaymTheon.exe
goto :end

:failed
echo.
echo [BUILD] FAILED

:end
echo.
pause
endlocal