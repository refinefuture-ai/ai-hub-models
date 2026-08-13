#!/usr/bin/env bash
# End-to-end: quantize SmolVLM2 → evaluate → print report path.
#
#   DEVICE=cuda models/smolvlm/scripts/run_quantize_and_eval.sh
#   WEIGHT_ONLY=1 DEVICE=cpu PRINT_PLAN=0 models/smolvlm/scripts/run_quantize_and_eval.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=quantize_smolvlm_pcq.sh
# Quantize first (honours WEIGHT_ONLY / PRINT_PLAN / DEVICE).
"${SCRIPT_DIR}/quantize_smolvlm_pcq.sh"

if [[ "${PRINT_PLAN:-0}" == "1" ]]; then
  echo "[smolvlm] plan-only; skip eval"
  exit 0
fi

# shellcheck source=eval_smolvlm_pcq.sh
"${SCRIPT_DIR}/eval_smolvlm_pcq.sh"
