#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HUB_PKG_ROOT="$(cd "${SCRIPT_DIR}/../../../../.." && pwd)"
# shellcheck source=../../../../../quantization/env.sh
source "${HUB_PKG_ROOT}/quantization/env.sh"
_activate_quant_conda

MODEL_DIR="${MODEL_DIR:-/workspace/research/projects/refinefuture-ai/models/LiquidAI/LFM2.5-2.6B}"
TMP_ROOT="${TMP_ROOT:-/workspace/research/tmp}"
QUANT_DIR="${QUANT_DIR:-${TMP_ROOT}/LFM2.5-2.6B.refft_aimet_pcq_w4w8_dynamic}"
DEVICE="${DEVICE:-cuda}"
CALIB="${CALIBRATION_FILE:-${REFFT_QUANTIZATION_ROOT}/data/calibration/wikitext2_valid_prompts_64.txt}"

echo "[lfm2_5_2_6b-eval] ${QUANT_DIR}"
cd "${REFFT_QUANTIZATION_ROOT}"
python "${REFFT_QUANTIZE_EVAL_PY}" \
  --fp_model_dir "${MODEL_DIR}" \
  --quant_dir "${QUANT_DIR}" \
  --calibration_file "${CALIB}" \
  --device "${DEVICE}" \
  --dtype bfloat16 \
  --output_json "${QUANT_DIR}/eval_report.json"
