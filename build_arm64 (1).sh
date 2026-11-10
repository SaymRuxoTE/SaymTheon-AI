#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# Cross-compile on x86 with aarch64-linux-gnu-g++, or use CXX=g++ on an ARM64 Linux host.
CXX_BIN="${CXX:-aarch64-linux-gnu-g++}"
if ! command -v "$CXX_BIN" >/dev/null 2>&1; then
    echo "[ERROR] Compiler not found: $CXX_BIN" >&2
    echo "Install an AArch64 GNU toolchain, or on ARM64 Linux run: CXX=g++ ./build_arm64.sh" >&2
    exit 1
fi

mkdir -p bin
OUT="${OUTPUT:-bin/SaymTheon-arm64}"
TARGET_CPU="${TARGET_CPU:-generic}"
echo "[BUILD] Compiler: $CXX_BIN"
echo "[BUILD] Target: ARM64 / NEON + OpenMP (mcpu=$TARGET_CPU)"
# LTO and fixed FP contraction are safe release optimizations for this
# inference-only binary.  TARGET_CPU=cortex-a76 (or the deployed core) can
# produce a tighter schedule than generic without changing the source.
"$CXX_BIN" -std=c++20 -O3 -DNDEBUG -mcpu="$TARGET_CPU" -fopenmp -flto \
    -ffp-contract=fast -fno-math-errno -fno-trapping-math -funroll-loops \
    src/main.cpp src/kernels/compute_backend.cpp \
    -o "$OUT"
echo "[BUILD] OK: $OUT"
echo "[NOTE] Run this binary on an ARM64 Linux system with compatible libgomp installed."
