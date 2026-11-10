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
exec "$BIN" "$MODEL" --ctx 256 --max-tokens 128 --prompt "What does an inference engine do? Answer in one sentence."
