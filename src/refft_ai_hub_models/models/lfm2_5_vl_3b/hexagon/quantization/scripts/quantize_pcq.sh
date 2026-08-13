#!/usr/bin/env bash
# Quantize LiquidAI LFM2.5-VL-3B (AIMET PCQ, W4-primary).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
QUANT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
HUB_PKG_ROOT="$(cd "${SCRIPT_DIR}/../../../../.." && pwd)"
# shellcheck source=../../../../../quantization/env.sh
source "${HUB_PKG_ROOT}/quantization/env.sh"
_activate_quant_conda

HF_DIR="${HF_DIR:-/workspace/research/projects/refinefuture-ai/models/LiquidAI/LFM2.5-VL-3B}"
TMP_ROOT="${TMP_ROOT:-/workspace/research/tmp}"
# Quantizer loads Lfm2ForCausalLM. Remap model.language_model.* → model.* first.
MODEL_DIR="${MODEL_DIR:-${TMP_ROOT}/LFM2.5-VL-3B.lm_remapped}"
OUTPUT_DIR="${OUTPUT_DIR:-${TMP_ROOT}/LFM2.5-VL-3B.refft_aimet_pcq_w4w8_dynamic}"
RECIPE="${RECIPE:-${QUANT_DIR}/recipes/aimet_genailab_lfm2_5_vl_3b_dynamic_pcq_w4w8.json}"
DEVICE="${DEVICE:-cpu}"
PRINT_PLAN="${PRINT_PLAN:-0}"

if [[ ! -f "${MODEL_DIR}/model.safetensors" ]]; then
  echo "[lfm2_5_vl_3b-quant] remap VL language_model → ${MODEL_DIR}"
  python "${SCRIPT_DIR}/extract_language_model.py" --src "${HF_DIR}" --dst "${MODEL_DIR}"
fi
if [[ ! -d "${MODEL_DIR}" ]]; then
  echo "[lfm2_5_vl_3b-quant] missing MODEL_DIR=${MODEL_DIR}" >&2
  exit 1
fi

ARGS=(
  --model_dir "${MODEL_DIR}"
  --recipe "${RECIPE}"
  --device "${DEVICE}"
)
if [[ "${PRINT_PLAN}" == "1" ]]; then
  ARGS+=(--print_plan)
else
  mkdir -p "${OUTPUT_DIR}"
  ARGS+=(--output_dir "${OUTPUT_DIR}")
  # Never e2e-kl: it reloads the full FP model on CPU and can OOM the host.
fi

# Cap host threads. Do not set ulimit -v: CUDA VAS is huge and dies with ENOMEM.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-2}"
export TOKENIZERS_PARALLELISM=false

echo "[lfm2_5_vl_3b-quant] tool=${REFFT_QUANTIZATION_ROOT}"
echo "[lfm2_5_vl_3b-quant] ${REFFT_QUANTIZE_PY} ${ARGS[*]}"
# Recipe calibration paths are relative to the tool root.
cd "${REFFT_QUANTIZATION_ROOT}"
python "${REFFT_QUANTIZE_PY}" "${ARGS[@]}"

if [[ "${PRINT_PLAN}" != "1" && -d "${OUTPUT_DIR}" ]]; then
  cp -f "${RECIPE}" "${OUTPUT_DIR}/refft_recipe_used.json"
fi
