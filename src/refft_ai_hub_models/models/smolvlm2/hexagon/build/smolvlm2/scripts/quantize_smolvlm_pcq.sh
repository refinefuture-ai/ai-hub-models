#!/usr/bin/env bash
# Quantize SmolVLM2 with refft-quantize AIMET-style W4/W8 + PCQ.
#
# Usage:
#   # dry-run plan only
#   PRINT_PLAN=1 models/smolvlm/scripts/quantize_smolvlm_pcq.sh
#
#   # full export (prefers conda env `torch`)
#   DEVICE=cuda models/smolvlm/scripts/quantize_smolvlm_pcq.sh
#
#   # weight-only fast path
#   WEIGHT_ONLY=1 DEVICE=cpu models/smolvlm/scripts/quantize_smolvlm_pcq.sh
#
# Outputs under $OUTPUT_DIR (default /workspace/research/tmp/SmolVLM2-500M-Video-Instruct.refft_aimet_pcq_w4w8):
#   model.safetensors
#   refft_quantization_metadata.json
#   refft_recipe_used.json
#   quant_plan.json
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SMOL_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
# Walk up from this script until tools/quantization/refft-quantize is found.
REPO_ROOT="$(cd "${SCRIPT_DIR}" && while [[ ! -f tools/quantization/refft-quantize/refft_quantize.py && "$(pwd)" != / ]]; do cd ..; done; pwd)"

TOOL_DIR="${REPO_ROOT}/tools/quantization/refft-quantize"
MODEL_DIR="${MODEL_DIR:-/workspace/research/projects/reft-ai/models/HuggingFaceTB/SmolVLM2-500M-Video-Instruct}"
TMP_ROOT="${TMP_ROOT:-/workspace/research/tmp}"
# Weight-only is the default: no activation quant / no act calibration.
WEIGHT_ONLY="${WEIGHT_ONLY:-1}"
RECIPE="${RECIPE:-${SMOL_DIR}/recipes/aimet_pcq_w4w8_smolvlm_weight_only.json}"
OUTPUT_DIR="${OUTPUT_DIR:-${TMP_ROOT}/SmolVLM2-500M-Video-Instruct.refft_aimet_pcq_w4w8}"
DEVICE="${DEVICE:-cuda}"
PRINT_PLAN="${PRINT_PLAN:-0}"
QUANT_CONDA_ENV="${QUANT_CONDA_ENV:-torch}"
NAME_FILTER="${NAME_FILTER:-}"
MAX_TENSORS="${MAX_TENSORS:-0}"


if [[ -f /workspace/research/ssd/anaconda3/etc/profile.d/conda.sh ]]; then
  # shellcheck source=/dev/null
  source /workspace/research/ssd/anaconda3/etc/profile.d/conda.sh
  conda activate "${QUANT_CONDA_ENV}" || true
elif [[ -f "${HOME}/anaconda3/etc/profile.d/conda.sh" ]]; then
  # shellcheck source=/dev/null
  source "${HOME}/anaconda3/etc/profile.d/conda.sh"
  conda activate "${QUANT_CONDA_ENV}" || true
fi

if [[ ! -d "${MODEL_DIR}" ]]; then
  echo "[smolvlm-quantize] missing MODEL_DIR=${MODEL_DIR}" >&2
  exit 1
fi
if [[ ! -f "${RECIPE}" ]]; then
  echo "[smolvlm-quantize] missing RECIPE=${RECIPE}" >&2
  exit 1
fi
if [[ ! -f "${TOOL_DIR}/refft_quantize.py" ]]; then
  echo "[smolvlm-quantize] refft_quantize.py not found under ${TOOL_DIR}" >&2
  exit 1
fi

cd "${REPO_ROOT}"
mkdir -p "${OUTPUT_DIR}"

ARGS=(
  --model_dir "${MODEL_DIR}"
  --recipe "${RECIPE}"
  --device "${DEVICE}"
  --plan_out "${OUTPUT_DIR}/quant_plan.json"
)
if [[ -n "${NAME_FILTER}" ]]; then
  ARGS+=(--name_filter "${NAME_FILTER}")
fi
if [[ "${MAX_TENSORS}" != "0" ]]; then
  ARGS+=(--max_tensors "${MAX_TENSORS}")
fi

if [[ "${PRINT_PLAN}" == "1" ]]; then
  echo "[smolvlm-quantize] PRINT_PLAN only → ${OUTPUT_DIR}/quant_plan.json"
  python "${TOOL_DIR}/refft_quantize.py" "${ARGS[@]}" --print_plan
  exit 0
fi

echo "[smolvlm-quantize] model=${MODEL_DIR}"
echo "[smolvlm-quantize] recipe=${RECIPE}"
echo "[smolvlm-quantize] output=${OUTPUT_DIR} device=${DEVICE}"
echo "[smolvlm-quantize] mode=weight-only (no activation quant/calib)"
python "${TOOL_DIR}/refft_quantize.py" \
  "${ARGS[@]}" \
  --output_dir "${OUTPUT_DIR}" \
  --no_activation_calibration

cp -f "${RECIPE}" "${OUTPUT_DIR}/refft_recipe_used.json"
# Keep a copy of model-side recipes for the product dir.
mkdir -p "${OUTPUT_DIR}/smolvlm_recipes"
cp -a "${SMOL_DIR}/recipes/." "${OUTPUT_DIR}/smolvlm_recipes/"

echo "[smolvlm-quantize] done → ${OUTPUT_DIR}"
ls -la "${OUTPUT_DIR}" | head -20
