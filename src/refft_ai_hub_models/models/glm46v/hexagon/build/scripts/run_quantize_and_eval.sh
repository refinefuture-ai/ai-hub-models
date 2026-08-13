#!/usr/bin/env bash
# End-to-end W4DA16: quantize (weight-only safetensors) → eval (dynamic FP16 act).
#
#   DEVICE=cuda models/glm46v/scripts/run_quantize_and_eval.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
"${SCRIPT_DIR}/quantize_glm46v_w4da16.sh"

if [[ "${PRINT_PLAN:-0}" == "1" ]]; then
  echo "[glm46v-w4da16] plan-only; skip eval"
  exit 0
fi

"${SCRIPT_DIR}/eval_glm46v_w4da16.sh"
