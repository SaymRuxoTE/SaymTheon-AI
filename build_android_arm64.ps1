param(
    [string]$NdkRoot = "$PSScriptRoot\work\android-ndk\android-ndk-r30",
    [int]$Api = 29,
    [string]$Output = "$PSScriptRoot\work\SaymTheon-android-arm64"
)

$ErrorActionPreference = 'Stop'
$compiler = Join-Path $NdkRoot "toolchains\llvm\prebuilt\windows-x86_64\bin\aarch64-linux-android$Api-clang++.cmd"
if (-not (Test-Path -LiteralPath $compiler)) {
    throw "Android NDK compiler not found: $compiler"
}

& $compiler -std=c++20 -O3 -DNDEBUG '-march=armv8.2-a+dotprod+i8mm' '-mtune=cortex-a720' `
    -fopenmp -static-openmp -static-libstdc++ -ffp-contract=fast `
    -fno-math-errno -fno-trapping-math -funroll-loops `
    "$PSScriptRoot\src\main.cpp" "$PSScriptRoot\src\kernels\compute_backend.cpp" `
    -o $Output
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[BUILD] Android ARM64 binary: $Output"
