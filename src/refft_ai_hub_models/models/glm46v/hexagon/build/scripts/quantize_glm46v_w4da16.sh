#!/usr/bin/env bash
# Quantize GLM-4.6V-Flash → W4DA16 product (weight-only PCQ, dynamic act FP16).
#
# Product naming (fixed convention):
#   ${TMP_ROOT}/GLM-4.6V-Flash-W4DA16/
#     model.safetensors                 # packed W4/W8 + dense weights
#     refft_quantization_metadata.json  # explicit PCQ encodings
#     refft_recipe_used.json
#     quant_plan.json
#     product.json                      # W4DA16 contract stamp
#
# Weight-only only: no activation quant / no act calibration.
# Eval and inference consumers must use dynamic FP16 activations (DTYPE=float16).
#
# Usage:
#   PRINT_PLAN=1 models/glm46v/scripts/quantize_glm46v_w4da16.sh
#   DEVICE=cuda models/glm46v/scripts/quantize_glm46v_w4da16.sh
#   DEVICE=cuda tasks/tools/quantization/quantize-glm46v-w4da16.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GLM_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}" && while [[ ! -f tools/quantization/refft-quantize/refft_quantize.py && "$(pwd)" != / ]]; do cd ..; done; pwd)"

TOOL_DIR="${REPO_ROOT}/tools/quantization/refft-quantize"
MODEL_DIR="${MODEL_DIR:-/workspace/research/projects/reft-ai/models/ZhipuAI/GLM-4.6V-Flash}"
TMP_ROOT="${TMP_ROOT:-/workspace/research/tmp}"
PRODUCT_NAME="${PRODUCT_NAME:-GLM-4.6V-Flash-W4DA16}"
OUTPUT_DIR="${OUTPUT_DIR:-${TMP_ROOT}/${PRODUCT_NAME}}"
RECIPE="${RECIPE:-${GLM_DIR}/recipes/w4da16_pcq_glm46v.json}"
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
  echo "[glm46v-w4da16] missing MODEL_DIR=${MODEL_DIR}" >&2
  exit 1
fi
if [[ ! -f "${RECIPE}" ]]; then
  echo "[glm46v-w4da16] missing RECIPE=${RECIPE}" >&2
  exit 1
fi
if [[ ! -f "${TOOL_DIR}/refft_quantize.py" ]]; then
  echo "[glm46v-w4da16] refft_quantize.py not found under ${TOOL_DIR}" >&2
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
  echo "[glm46v-w4da16] PRINT_PLAN only → ${OUTPUT_DIR}/quant_plan.json"
  python "${TOOL_DIR}/refft_quantize.py" "${ARGS[@]}" --print_plan
  exit 0
fi

echo "[glm46v-w4da16] model=${MODEL_DIR}"
echo "[glm46v-w4da16] recipe=${RECIPE}"
echo "[glm46v-w4da16] product=${PRODUCT_NAME}"
echo "[glm46v-w4da16] output=${OUTPUT_DIR} device=${DEVICE}"
echo "[glm46v-w4da16] encoding=W4/W8+PCQ only; policy=Unsloth DQ2.0 e2e-KL (match original)"
echo "[glm46v-w4da16] GPU time-share: forward on GPU; pack on CPU while model resident;"
echo "[glm46v-w4da16]   stage-1a teacher → 1b CPU-pack baseline → 2 layer trials → unload → 3 pack"
echo "[glm46v-w4da16] runtime activation=dynamic FP16 (no act quant export)"
# Unbuffered so stage/kl-rank progress appears under nohup.
export PYTHONUNBUFFERED=1
# Reduce fragmentation across multi-stage GPU residency.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
python "${TOOL_DIR}/refft_quantize.py" \
  "${ARGS[@]}" \
  --output_dir "${OUTPUT_DIR}" \
  --no_activation_calibration \
  --sensitivity_promote \
  --sensitivity_metric kl \
  --dtype float16

cp -f "${RECIPE}" "${OUTPUT_DIR}/refft_recipe_used.json"
mkdir -p "${OUTPUT_DIR}/glm46v_recipes"
cp -a "${GLM_DIR}/recipes/." "${OUTPUT_DIR}/glm46v_recipes/"

# Explicit product contract stamp (eval/infer must honour dynamic FP16 act).
python - <<PY
import json
from pathlib import Path
from datetime import datetime, timezone

out = Path("${OUTPUT_DIR}")
st = out / "model.safetensors"
meta = out / "refft_quantization_metadata.json"
product = {
    "product_name": "${PRODUCT_NAME}",
    "scheme": "W4DA16",
    "description": "W4/W8 PCQ weights + dynamic activation FP16 (no act quant)",
    "weight_storage": "safetensors",
    "weight_file": "model.safetensors",
    "weight_quant": "aimet_pcq_w4w8",
    "activation": {
        "mode": "dynamic",
        "dtype": "float16",
        "quantized": False,
    },
    "fp_model_dir": "${MODEL_DIR}",
    "recipe": "w4da16_pcq_glm46v.json",
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "files": {
        "model.safetensors": st.is_file(),
        "refft_quantization_metadata.json": meta.is_file(),
        "quant_plan.json": (out / "quant_plan.json").is_file(),
    },
}
(out / "product.json").write_text(json.dumps(product, indent=2, sort_keys=True) + "\n")
print("[glm46v-w4da16] wrote", out / "product.json")
if not st.is_file():
    raise SystemExit("missing model.safetensors after quantize")
if not meta.is_file():
    raise SystemExit("missing refft_quantization_metadata.json after quantize")
PY

echo "[glm46v-w4da16] done → ${OUTPUT_DIR}"
ls -la "${OUTPUT_DIR}" | head -20
