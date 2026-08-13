#!/usr/bin/env bash
# Quantize Qwen3-0.6B (AIMET PCQ, W4-primary, weight-only).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
QUANT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
HUB_PKG_ROOT="$(cd "${SCRIPT_DIR}/../../../../.." && pwd)"
# shellcheck source=../../../../../quantization/env.sh
source "${HUB_PKG_ROOT}/quantization/env.sh"
_activate_quant_conda

MODEL_DIR="${MODEL_DIR:-/workspace/research/projects/refinefuture-ai/models/Qwen/Qwen3-0.6B}"
TMP_ROOT="${TMP_ROOT:-/workspace/research/tmp}"
OUTPUT_DIR="${OUTPUT_DIR:-${TMP_ROOT}/Qwen3-0.6B.refft_aimet_pcq_w4w8_dynamic}"
RECIPE="${RECIPE:-${QUANT_DIR}/recipes/aimet_genailab_qwen3_0_6b_dynamic_pcq_w4w8.json}"
DEVICE="${DEVICE:-cuda}"
PRINT_PLAN="${PRINT_PLAN:-0}"

if [[ ! -d "${MODEL_DIR}" ]]; then
  echo "[qwen3-0.6b-quant] missing MODEL_DIR=${MODEL_DIR}" >&2
  exit 1
fi

ARGS=(
  --model_dir "${MODEL_DIR}"
  --recipe "${RECIPE}"
  --device "${DEVICE}"
  --no_activation_calibration
)
if [[ "${PRINT_PLAN}" == "1" ]]; then
  ARGS+=(--print_plan)
else
  mkdir -p "${OUTPUT_DIR}"
  ARGS+=(--output_dir "${OUTPUT_DIR}")
fi

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-2}"
export TOKENIZERS_PARALLELISM=false

echo "[qwen3-0.6b-quant] ${REFFT_QUANTIZE_PY} ${ARGS[*]}"
cd "${REFFT_QUANTIZATION_ROOT}"
python "${REFFT_QUANTIZE_PY}" "${ARGS[@]}"

if [[ "${PRINT_PLAN}" != "1" && -d "${OUTPUT_DIR}" ]]; then
  cp -f "${RECIPE}" "${OUTPUT_DIR}/refft_recipe_used.json"
fi
