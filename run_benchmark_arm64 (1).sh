#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
BIN="${BIN:-bin/SaymTheon-arm64}"
MODEL="${MODEL:-model.gguf}"
if [[ ! -x "$BIN" ]]; then
    echo "[ERROR] Binary not found/executable: $BIN" >&2
    echo "Run ./build_arm64.sh first, or set BIN=/path/to/binary." >&2
    exit 1
fi
if [[ ! -f "$MODEL" ]]; then
    echo "[ERROR] Model not found: $MODEL" >&2
    echo "Set MODEL=/path/to/model.gguf and run again." >&2
    exit 1
fi
export OMP_DYNAMIC=FALSE
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
CPU_AFFINITY="${CPU_AFFINITY:-}"
echo "[RUN] ARM64 benchmark; OMP_NUM_THREADS=$OMP_NUM_THREADS CPU_AFFINITY=${CPU_AFFINITY:-none}"

cmd=("$BIN" "$MODEL" --ctx 256 --threads "$OMP_NUM_THREADS" --max-tokens 128 --benchmark
     --prompt "Explain edge AI in one short sentence.")
if [[ -n "$CPU_AFFINITY" ]]; then
    command -v taskset >/dev/null 2>&1 || { echo "[ERROR] taskset is required for CPU_AFFINITY." >&2; exit 1; }
    exec taskset -c "$CPU_AFFINITY" "${cmd[@]}"
fi
exec "${cmd[@]}"
