#!/usr/bin/env bash
# Quantize SmolVLM2 with AIMET-style W4/W8 + PCQ (weight-only by default).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
QUANT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
HUB_PKG_ROOT="$(cd "${SCRIPT_DIR}/../../../../.." && pwd)"
# shellcheck source=../../../../../quantization/env.sh
source "${HUB_PKG_ROOT}/quantization/env.sh"
_activate_quant_conda

MODEL_DIR="${MODEL_DIR:-/workspace/research/projects/refinefuture-ai/models/HuggingFaceTB/SmolVLM2-500M-Video-Instruct}"
OUTPUT_DIR="${OUTPUT_DIR:-/workspace/research/tmp/SmolVLM2-500M-Video-Instruct.refft_aimet_pcq_w4w8}"
WEIGHT_ONLY="${WEIGHT_ONLY:-1}"
if [[ "${WEIGHT_ONLY}" == "1" ]]; then
  RECIPE="${RECIPE:-${QUANT_DIR}/recipes/aimet_pcq_w4w8_smolvlm_weight_only.json}"
else
  RECIPE="${RECIPE:-${QUANT_DIR}/recipes/aimet_pcq_w4w8_smolvlm.json}"
fi
DEVICE="${DEVICE:-cuda}"
PRINT_PLAN="${PRINT_PLAN:-0}"

if [[ ! -d "${MODEL_DIR}" ]]; then
  echo "[smolvlm-quant] missing MODEL_DIR=${MODEL_DIR}" >&2
  exit 1
fi

ARGS=(--model_dir "${MODEL_DIR}" --recipe "${RECIPE}" --device "${DEVICE}")
if [[ "${PRINT_PLAN}" == "1" ]]; then
  ARGS+=(--print_plan)
else
  mkdir -p "${OUTPUT_DIR}"
  ARGS+=(--output_dir "${OUTPUT_DIR}" --no_activation_calibration)
fi

echo "[smolvlm-quant] tool=${REFFT_QUANTIZATION_ROOT}"
python "${REFFT_QUANTIZE_PY}" "${ARGS[@]}"
if [[ "${PRINT_PLAN}" != "1" ]]; then
  cp -f "${RECIPE}" "${OUTPUT_DIR}/refft_recipe_used.json"
fi
