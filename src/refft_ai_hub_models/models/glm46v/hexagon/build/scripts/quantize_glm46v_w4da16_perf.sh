#!/usr/bin/env bash
# Quantize GLM-4.6V-Flash → W4DA16-PERF (almost-all W4, size ≤5 GiB target).
#
# Differs from quantize_glm46v_w4da16.sh (quality-first e2e-KL promote):
#   * recipe: max_w8_fraction=0, no sensitivity promote, no W8 protect roles
#   * no --sensitivity_promote CLI flag
#   * optional post-strip of vision tensors if package still > MAX_BYTES
#
# Product:
#   ${TMP_ROOT}/GLM-4.6V-Flash-W4DA16-PERF/
#
# Usage:
#   PRINT_PLAN=1 bash models/glm46v/scripts/quantize_glm46v_w4da16_perf.sh
#   DEVICE=cuda bash models/glm46v/scripts/quantize_glm46v_w4da16_perf.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GLM_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}" && while [[ ! -f tools/quantization/refft-quantize/refft_quantize.py && "$(pwd)" != / ]]; do cd ..; done; pwd)"

TOOL_DIR="${REPO_ROOT}/tools/quantization/refft-quantize"
MODEL_DIR="${MODEL_DIR:-/workspace/research/projects/reft-ai/models/ZhipuAI/GLM-4.6V-Flash}"
TMP_ROOT="${TMP_ROOT:-/workspace/research/tmp}"
PRODUCT_NAME="${PRODUCT_NAME:-GLM-4.6V-Flash-W4DA16-PERF}"
OUTPUT_DIR="${OUTPUT_DIR:-${TMP_ROOT}/${PRODUCT_NAME}}"
RECIPE="${RECIPE:-${GLM_DIR}/recipes/w4da16_pcq_glm46v_perf.json}"
DEVICE="${DEVICE:-cuda}"
PRINT_PLAN="${PRINT_PLAN:-0}"
QUANT_CONDA_ENV="${QUANT_CONDA_ENV:-torch}"
# 5 GiB hard cap on model.safetensors after optional vision strip.
MAX_BYTES="${MAX_BYTES:-$((5 * 1024 * 1024 * 1024))}"
# Default strip vision for text/VISA budget when embed+lm stay W8.
STRIP_VISION_IF_OVER="${STRIP_VISION_IF_OVER:-1}"
FORCE_STRIP_VISION="${FORCE_STRIP_VISION:-1}"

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
  echo "[glm46v-w4da16-perf] missing MODEL_DIR=${MODEL_DIR}" >&2
  exit 1
fi
if [[ ! -f "${RECIPE}" ]]; then
  echo "[glm46v-w4da16-perf] missing RECIPE=${RECIPE}" >&2
  exit 1
fi
if [[ ! -f "${TOOL_DIR}/refft_quantize.py" ]]; then
  echo "[glm46v-w4da16-perf] refft_quantize.py not found under ${TOOL_DIR}" >&2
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

if [[ "${PRINT_PLAN}" == "1" ]]; then
  echo "[glm46v-w4da16-perf] PRINT_PLAN only → ${OUTPUT_DIR}/quant_plan.json"
  python "${TOOL_DIR}/refft_quantize.py" "${ARGS[@]}" --print_plan
  exit 0
fi

echo "[glm46v-w4da16-perf] model=${MODEL_DIR}"
echo "[glm46v-w4da16-perf] recipe=${RECIPE}"
echo "[glm46v-w4da16-perf] product=${PRODUCT_NAME}"
echo "[glm46v-w4da16-perf] output=${OUTPUT_DIR} device=${DEVICE}"
echo "[glm46v-w4da16-perf] policy=almost-all W4 (no KL promote, max_w8=0)"
echo "[glm46v-w4da16-perf] max_bytes=${MAX_BYTES} strip_vision_if_over=${STRIP_VISION_IF_OVER}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

python "${TOOL_DIR}/refft_quantize.py" \
  "${ARGS[@]}" \
  --output_dir "${OUTPUT_DIR}" \
  --no_activation_calibration \
  --dtype float16

# Stamp product contract (override quality-first product.json if tool wrote one).
python - <<PY
import json, time
from pathlib import Path
from collections import Counter
out = Path("${OUTPUT_DIR}")
meta_path = out / "refft_quantization_metadata.json"
meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
enc = meta.get("param_encodings") or {}
counts = Counter()
for e in enc.values():
    if isinstance(e, list):
        e = e[0] if e else {}
    counts[str(e.get("quant_dtype") or e.get("dtype") or "unknown")] += 1
product = {
    "product_name": "${PRODUCT_NAME}",
    "scheme": "W4DA16-PERF",
    "created_utc": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime()),
    "description": "Almost-all W4 PCQ; size-first; no e2e-KL W8 promote",
    "activation": {"dtype": "float16", "mode": "dynamic", "quantized": False},
    "dynamic_policy": {
        "enabled": True,
        "max_w8_fraction": 0.0,
        "sensitivity_promote_enabled": False,
        "goal": "size_le_5GiB_and_w4_linear_perf",
    },
    "encodings_by_dtype": dict(counts),
    "max_bytes": int("${MAX_BYTES}"),
}
(out / "product.json").write_text(json.dumps(product, indent=2) + "\n")
(out / "refft_recipe_used.json").write_text(Path("${RECIPE}").read_text())
print("[glm46v-w4da16-perf] product.json encodings:", dict(counts))
PY

ST_PATH="${OUTPUT_DIR}/model.safetensors"
if [[ ! -f "${ST_PATH}" ]]; then
  echo "[glm46v-w4da16-perf] missing ${ST_PATH}" >&2
  exit 1
fi
BYTES=$(stat -c%s "${ST_PATH}")
echo "[glm46v-w4da16-perf] model.safetensors bytes=${BYTES} ($((BYTES / 1024 / 1024)) MiB)"

if [[ "${FORCE_STRIP_VISION}" == "1" || ( "${STRIP_VISION_IF_OVER}" == "1" && "${BYTES}" -gt "${MAX_BYTES}" ) ]]; then
  echo "[glm46v-w4da16-perf] strip vision tensors (text/VISA path; force=${FORCE_STRIP_VISION})"
  OUTPUT_DIR="${OUTPUT_DIR}" python - <<'PY'
import json
import os
from pathlib import Path
from safetensors.torch import load_file, save_file

out = Path(os.environ["OUTPUT_DIR"])
st_path = out / "model.safetensors"
meta_path = out / "refft_quantization_metadata.json"
tensors = load_file(str(st_path), device="cpu")
keep = {k: v for k, v in tensors.items()
        if "visual" not in k and "vision" not in k}
dropped = sorted(set(tensors) - set(keep))
print(f"[strip] dropped {len(dropped)} vision keys; keep {len(keep)}")
bak = out / "model.full_with_vision.safetensors"
if not bak.exists():
    st_path.rename(bak)
    src = bak
else:
    src = st_path
# reload from backup if we renamed
if src is bak:
    tensors = load_file(str(bak), device="cpu")
    keep = {k: v for k, v in tensors.items()
            if "visual" not in k and "vision" not in k}
save_file(keep, str(st_path))
if meta_path.is_file():
    meta = json.loads(meta_path.read_text())
    enc = meta.get("param_encodings") or {}
    meta["param_encodings"] = {
        k: v for k, v in enc.items()
        if "visual" not in k and "vision" not in k
    }
    meta.setdefault("notes", [])
    if isinstance(meta["notes"], list):
        meta["notes"].append(
            "vision tensors stripped post-quant for ≤5GiB text/VISA package")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
prod = out / "product.json"
if prod.is_file():
    p = json.loads(prod.read_text())
    p["vision_stripped"] = True
    p["dropped_vision_keys"] = len(dropped)
    p["model_safetensors_bytes"] = st_path.stat().st_size
    prod.write_text(json.dumps(p, indent=2) + "\n")
print("[strip] done", st_path.stat().st_size)
PY
  BYTES=$(stat -c%s "${ST_PATH}")
  echo "[glm46v-w4da16-perf] after strip bytes=${BYTES} ($((BYTES / 1024 / 1024)) MiB)"
fi

if [[ "${BYTES}" -gt "${MAX_BYTES}" ]]; then
  echo "[glm46v-w4da16-perf] ERROR still over MAX_BYTES=${MAX_BYTES} (got ${BYTES})" >&2
  exit 2
fi

echo "[glm46v-w4da16-perf] OK product=${OUTPUT_DIR} size_ok≤${MAX_BYTES}"
ls -lah "${OUTPUT_DIR}/model.safetensors" "${OUTPUT_DIR}/product.json"
