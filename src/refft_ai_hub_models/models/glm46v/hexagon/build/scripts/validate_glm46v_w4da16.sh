#!/usr/bin/env bash
# Validate GLM-4.6V-Flash-W4DA16 (weight integrity + generate).
#
# Weights: $QUANT_DIR/model.safetensors
# Activations / compute: dynamic FP16 (DTYPE=float16)
#
# Usage:
#   models/glm46v/scripts/validate_glm46v_w4da16.sh
#   DEVICE=cuda CHECK_WEIGHTS=1 COMPARE_FP=1 models/glm46v/scripts/validate_glm46v_w4da16.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}" && while [[ ! -d refft/native/hexagon/python/models/glm46v && "$(pwd)" != / ]]; do cd ..; done; pwd)"
PY_ROOT="${REPO_ROOT}/refft/native/hexagon/python"

MODEL_DIR="${MODEL_DIR:-/workspace/research/projects/reft-ai/models/ZhipuAI/GLM-4.6V-Flash}"
TMP_ROOT="${TMP_ROOT:-/workspace/research/tmp}"
PRODUCT_NAME="${PRODUCT_NAME:-GLM-4.6V-Flash-W4DA16}"
QUANT_DIR="${QUANT_DIR:-${TMP_ROOT}/${PRODUCT_NAME}}"
DEVICE="${DEVICE:-cuda}"
# W4DA16 contract: dynamic activation FP16
DTYPE="${DTYPE:-float16}"
PROMPT="${PROMPT:-Hello, who are you?}"
NEW_TOKENS="${NEW_TOKENS:-32}"
CHECK_WEIGHTS="${CHECK_WEIGHTS:-1}"
COMPARE_FP="${COMPARE_FP:-0}"
QUANT_CONDA_ENV="${QUANT_CONDA_ENV:-torch}"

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
  echo "[glm46v-w4da16-validate] missing MODEL_DIR=${MODEL_DIR}" >&2
  exit 1
fi
if [[ ! -d "${QUANT_DIR}" ]]; then
  echo "[glm46v-w4da16-validate] missing QUANT_DIR=${QUANT_DIR}" >&2
  exit 1
fi
if [[ ! -f "${QUANT_DIR}/model.safetensors" ]]; then
  echo "[glm46v-w4da16-validate] missing ${QUANT_DIR}/model.safetensors" >&2
  exit 1
fi
if [[ ! -f "${QUANT_DIR}/refft_quantization_metadata.json" ]]; then
  echo "[glm46v-w4da16-validate] missing ${QUANT_DIR}/refft_quantization_metadata.json" >&2
  exit 1
fi

cd "${REPO_ROOT}"
export PYTHONPATH="${PY_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

ARGS=(
  --fp_repo "${MODEL_DIR}"
  --quant_dir "${QUANT_DIR}"
  --prompt "${PROMPT}"
  --new_tokens "${NEW_TOKENS}"
  --device "${DEVICE}"
  --dtype "${DTYPE}"
)
if [[ "${CHECK_WEIGHTS}" == "1" ]]; then
  ARGS+=(--check_weights)
fi
if [[ "${COMPARE_FP}" == "1" ]]; then
  ARGS+=(--compare_fp)
fi

echo "[glm46v-w4da16-validate] FP=${MODEL_DIR}"
echo "[glm46v-w4da16-validate] Q =${QUANT_DIR} (W4DA16 safetensors)"
echo "[glm46v-w4da16-validate] dtype=${DTYPE} activation=dynamic"
echo "[glm46v-w4da16-validate] check_weights=${CHECK_WEIGHTS} compare_fp=${COMPARE_FP}"

python -m glm46v.torch_cli "${ARGS[@]}"

echo "[glm46v-w4da16-validate] done → ${QUANT_DIR}/torch_cli_report.json"
