#!/usr/bin/env bash
# Evaluate a refft-quantize SmolVLM W4/W8+PCQ export vs FP teacher.
#
# Metrics (written to $QUANT_DIR/eval_report.json):
#   fp/quant loss + ppl (next-token NLL on calibration text)
#   KL(fp||q), KL(q||fp), JS, top1_agree
#   apply_counts (how many W4/W8/dense params replaced)
#
# Usage:
#   models/smolvlm/scripts/eval_smolvlm_pcq.sh
#   QUANT_DIR=... DEVICE=cuda MAX_SAMPLES=16 models/smolvlm/scripts/eval_smolvlm_pcq.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SMOL_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}" && while [[ ! -f tools/quantization/refft-quantize/refft_quantize_eval.py && "$(pwd)" != / ]]; do cd ..; done; pwd)"
TOOL_DIR="${REPO_ROOT}/tools/quantization/refft-quantize"

MODEL_DIR="${MODEL_DIR:-/workspace/research/projects/reft-ai/models/HuggingFaceTB/SmolVLM2-500M-Video-Instruct}"
TMP_ROOT="${TMP_ROOT:-/workspace/research/tmp}"
QUANT_DIR="${QUANT_DIR:-${TMP_ROOT}/SmolVLM2-500M-Video-Instruct.refft_aimet_pcq_w4w8}"
DEVICE="${DEVICE:-cuda}"
DTYPE="${DTYPE:-bfloat16}"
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
  echo "[smolvlm-eval] missing MODEL_DIR=${MODEL_DIR}" >&2
  exit 1
fi
if [[ ! -d "${QUANT_DIR}" ]]; then
  echo "[smolvlm-eval] missing QUANT_DIR=${QUANT_DIR} (run quantize_smolvlm_pcq.sh first)" >&2
  exit 1
fi
if [[ ! -f "${QUANT_DIR}/refft_quantization_metadata.json" ]]; then
  echo "[smolvlm-eval] missing ${QUANT_DIR}/refft_quantization_metadata.json" >&2
  exit 1
fi

cd "${REPO_ROOT}"
echo "[smolvlm-eval] FP=${MODEL_DIR}"
echo "[smolvlm-eval] Q =${QUANT_DIR}"
echo "[smolvlm-eval] report → ${OUTPUT_JSON}"

# Prefer SmolVLM-aware eval (Vision2Seq / text_model logits); fall back to stock eval.
EVAL_PY="${SMOL_DIR}/scripts/eval_smolvlm_pcq.py"
if [[ -f "${EVAL_PY}" ]]; then
  python "${EVAL_PY}" \
    --fp_model_dir "${MODEL_DIR}" \
    --quant_dir "${QUANT_DIR}" \
    --calibration_file "${CALIB}" \
    --max_samples "${MAX_SAMPLES}" \
    --max_length "${MAX_LENGTH}" \
    --device "${DEVICE}" \
    --dtype "${DTYPE}" \
    --output_json "${OUTPUT_JSON}"
else
  python "${TOOL_DIR}/refft_quantize_eval.py" \
    --fp_model_dir "${MODEL_DIR}" \
    --quant_dir "${QUANT_DIR}" \
    --calibration_file "${CALIB}" \
    --max_samples "${MAX_SAMPLES}" \
    --max_length "${MAX_LENGTH}" \
    --device "${DEVICE}" \
    --dtype "${DTYPE}" \
    --output_json "${OUTPUT_JSON}"
fi

echo "[smolvlm-eval] done → ${OUTPUT_JSON}"
# Print a one-line summary if jq/python available.
python - <<PY
import json, sys
from pathlib import Path
p = Path("${OUTPUT_JSON}")
if not p.exists():
    sys.exit(0)
r = json.loads(p.read_text())
fp, q, d = r.get("fp", {}), r.get("quant", {}), r.get("distance", {})
print(
    f"[smolvlm-eval] summary: "
    f"fp_ppl={fp.get('ppl')} quant_ppl={q.get('ppl')} "
    f"delta_ppl={r.get('delta_ppl')} ppl_ratio={r.get('ppl_ratio')} "
    f"kl_fp_to_q={d.get('kl_fp_to_q')} top1_agree={d.get('top1_agree')}"
)
PY
