#!/usr/bin/env bash
# Evaluate GLM-4.6V-Flash-W4DA16 vs FP teacher (dynamic activation FP16).
#
# Weights: $QUANT_DIR/model.safetensors (W4/W8 PCQ)
# Activations: dynamic FP16 — no act quant / no A16 hooks
#
# Usage:
#   models/glm46v/scripts/eval_glm46v_w4da16.sh
#   QUANT_DIR=... DEVICE=cuda MAX_SAMPLES=16 models/glm46v/scripts/eval_glm46v_w4da16.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GLM_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}" && while [[ ! -f tools/quantization/refft-quantize/refft_quantize_eval.py && "$(pwd)" != / ]]; do cd ..; done; pwd)"

MODEL_DIR="${MODEL_DIR:-/workspace/research/projects/reft-ai/models/ZhipuAI/GLM-4.6V-Flash}"
TMP_ROOT="${TMP_ROOT:-/workspace/research/tmp}"
PRODUCT_NAME="${PRODUCT_NAME:-GLM-4.6V-Flash-W4DA16}"
QUANT_DIR="${QUANT_DIR:-${TMP_ROOT}/${PRODUCT_NAME}}"
DEVICE="${DEVICE:-cuda}"
# W4DA16 contract: dynamic activation FP16
DTYPE="${DTYPE:-float16}"
MAX_SAMPLES="${MAX_SAMPLES:-16}"
MAX_LENGTH="${MAX_LENGTH:-256}"
CALIB="${CALIBRATION_FILE:-${REPO_ROOT}/data/calibration/wikitext2_valid_prompts_64.txt}"
OUTPUT_JSON="${OUTPUT_JSON:-${QUANT_DIR}/eval_report.json}"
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
  echo "[glm46v-w4da16-eval] missing MODEL_DIR=${MODEL_DIR}" >&2
  exit 1
fi
if [[ ! -d "${QUANT_DIR}" ]]; then
  echo "[glm46v-w4da16-eval] missing QUANT_DIR=${QUANT_DIR} (run quantize_glm46v_w4da16.sh first)" >&2
  exit 1
fi
if [[ ! -f "${QUANT_DIR}/model.safetensors" ]]; then
  echo "[glm46v-w4da16-eval] missing ${QUANT_DIR}/model.safetensors" >&2
  exit 1
fi
if [[ ! -f "${QUANT_DIR}/refft_quantization_metadata.json" ]]; then
  echo "[glm46v-w4da16-eval] missing ${QUANT_DIR}/refft_quantization_metadata.json" >&2
  exit 1
fi

cd "${REPO_ROOT}"
echo "[glm46v-w4da16-eval] FP=${MODEL_DIR}"
echo "[glm46v-w4da16-eval] Q =${QUANT_DIR} (W4DA16 safetensors)"
echo "[glm46v-w4da16-eval] dtype=${DTYPE} activation=dynamic (no act quant)"
echo "[glm46v-w4da16-eval] report → ${OUTPUT_JSON}"

python "${GLM_DIR}/scripts/eval_glm46v_w4da16.py" \
  --fp_model_dir "${MODEL_DIR}" \
  --quant_dir "${QUANT_DIR}" \
  --calibration_file "${CALIB}" \
  --max_samples "${MAX_SAMPLES}" \
  --max_length "${MAX_LENGTH}" \
  --device "${DEVICE}" \
  --dtype "${DTYPE}" \
  --output_json "${OUTPUT_JSON}"

echo "[glm46v-w4da16-eval] done → ${OUTPUT_JSON}"
python - <<PY
import json, sys
from pathlib import Path
p = Path("${OUTPUT_JSON}")
if not p.exists():
    sys.exit(0)
r = json.loads(p.read_text())
fp, q, d = r.get("fp", {}), r.get("quant", {}), r.get("distance", {})
cfg = r.get("config", {})
print(
    f"[glm46v-w4da16-eval] summary: scheme={cfg.get('scheme')} "
    f"act={cfg.get('activation')} "
    f"fp_ppl={fp.get('ppl')} quant_ppl={q.get('ppl')} "
    f"delta_ppl={r.get('delta_ppl')} ppl_ratio={r.get('ppl_ratio')} "
    f"kl_fp_to_q={d.get('kl_fp_to_q')} top1_agree={d.get('top1_agree')}"
)
PY
