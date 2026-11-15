#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "Usage: $0 MODEL_DIR MODEL_NAME CALIBRATION_PROMPTS.txt" >&2
  exit 2
fi

MODEL_DIR=$1
MODEL_NAME=$2
CALIBRATION_PROMPTS=$3
LLAMA_SRC="tools/llama.cpp-src"
LLAMA_BIN="$(brew --prefix llama.cpp)/bin"
OUT_DIR="artifacts/gguf/${MODEL_NAME}"
F16_DIR="artifacts/gguf/f16"
IMATRIX_DIR="artifacts/gguf/calibration"
CALIBRATION_CHUNKS="${CALIBRATION_CHUNKS:-16}"
F16="${F16_DIR}/${MODEL_NAME}-f16.gguf"
IMATRIX="${IMATRIX_DIR}/${MODEL_NAME}-imatrix.gguf"

mkdir -p "$OUT_DIR" "$F16_DIR" "$IMATRIX_DIR"

./.venv/bin/python "$LLAMA_SRC/convert_hf_to_gguf.py" "$MODEL_DIR" \
  --outfile "$F16" --outtype f16 --use-temp-file

"$LLAMA_BIN/llama-imatrix" -m "$F16" -f "$CALIBRATION_PROMPTS" \
  --output-file "$IMATRIX" --no-ppl --parse-special --ctx-size 2048 \
  --chunks "$CALIBRATION_CHUNKS" --device none --n-gpu-layers 0

"$LLAMA_BIN/llama-quantize" --imatrix "$IMATRIX" "$F16" \
  "${OUT_DIR}/${MODEL_NAME}-Q4_K_M.gguf" Q4_K_M
"$LLAMA_BIN/llama-quantize" --imatrix "$IMATRIX" "$F16" \
  "${OUT_DIR}/${MODEL_NAME}-Q2_K.gguf" Q2_K

printf 'Created F16, Q4_K_M, and Q2_K variants under %s\n' "$OUT_DIR"
