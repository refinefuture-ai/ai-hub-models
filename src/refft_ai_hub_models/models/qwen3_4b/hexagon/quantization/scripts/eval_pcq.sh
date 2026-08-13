#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HUB_PKG_ROOT="$(cd "${SCRIPT_DIR}/../../../../.." && pwd)"
# shellcheck source=../../../../../quantization/env.sh
source "${HUB_PKG_ROOT}/quantization/env.sh"
_activate_quant_conda

MODELS_ROOT="${MODELS_ROOT:-/workspace/research/projects/refinefuture-ai/models/Qwen}"
TMP_ROOT="${TMP_ROOT:-/workspace/research/tmp}"
DEVICE="${DEVICE:-cuda}"
MODELS="${MODELS:-Qwen3-4B,Qwen3-4B-Instruct-2507}"
CALIB="${CALIBRATION_FILE:-${REFFT_QUANTIZATION_ROOT}/data/calibration/wikitext2_valid_prompts_64.txt}"

IFS=',' read -ra MODEL_ARR <<< "${MODELS}"
for model_name in "${MODEL_ARR[@]}"; do
  model_name="$(echo "${model_name}" | xargs)"
  quant_dir="${TMP_ROOT}/${model_name}.refft_aimet_pcq_w4w8_dynamic"
  echo "[qwen3-4b-eval] ${model_name}"
  python "${REFFT_QUANTIZE_EVAL_PY}" \
    --fp_model_dir "${MODELS_ROOT}/${model_name}" \
    --quant_dir "${quant_dir}" \
    --calibration_file "${CALIB}" \
    --device "${DEVICE}" \
    --dtype bfloat16 \
    --output_json "${quant_dir}/eval_report.json"
done
