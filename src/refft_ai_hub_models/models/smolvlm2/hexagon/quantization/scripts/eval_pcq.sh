#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HUB_PKG_ROOT="$(cd "${SCRIPT_DIR}/../../../../.." && pwd)"
# shellcheck source=../../../../../quantization/env.sh
source "${HUB_PKG_ROOT}/quantization/env.sh"
_activate_quant_conda

FP_MODEL_DIR="${FP_MODEL_DIR:-/workspace/research/projects/refinefuture-ai/models/HuggingFaceTB/SmolVLM2-500M-Video-Instruct}"
QUANT_DIR="${QUANT_DIR:-/workspace/research/tmp/SmolVLM2-500M-Video-Instruct.refft_aimet_pcq_w4w8}"
CALIB="${CALIBRATION_FILE:-${REFFT_QUANTIZATION_ROOT}/data/calibration/wikitext2_valid_prompts_64.txt}"
DEVICE="${DEVICE:-cuda}"
DTYPE="${DTYPE:-float16}"
OUTPUT_JSON="${OUTPUT_JSON:-${QUANT_DIR}/eval_report.json}"

python "${REFFT_QUANTIZE_EVAL_PY}" \
  --fp_model_dir "${FP_MODEL_DIR}" \
  --quant_dir "${QUANT_DIR}" \
  --calibration_file "${CALIB}" \
  --max_samples "${MAX_SAMPLES:-16}" \
  --max_length "${MAX_LENGTH:-256}" \
  --device "${DEVICE}" \
  --dtype "${DTYPE}" \
  --output_json "${OUTPUT_JSON}"
