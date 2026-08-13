#!/usr/bin/env bash
# Quantize Qwen3-4B and/or Qwen3-4B-Instruct-2507 (AIMET PCQ).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
QUANT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
HUB_PKG_ROOT="$(cd "${SCRIPT_DIR}/../../../../.." && pwd)"
# shellcheck source=../../../../../quantization/env.sh
source "${HUB_PKG_ROOT}/quantization/env.sh"
_activate_quant_conda

MODELS_ROOT="${MODELS_ROOT:-/workspace/research/projects/refinefuture-ai/models/Qwen}"
TMP_ROOT="${TMP_ROOT:-/workspace/research/tmp}"
DEVICE="${DEVICE:-cuda}"
MODELS="${MODELS:-Qwen3-4B,Qwen3-4B-Instruct-2507}"

IFS=',' read -ra MODEL_ARR <<< "${MODELS}"
for model_name in "${MODEL_ARR[@]}"; do
  model_name="$(echo "${model_name}" | xargs)"
  case "${model_name}" in
    Qwen3-4B)
      recipe="${QUANT_DIR}/recipes/aimet_genailab_qwen3_4b_dynamic_pcq_w4w8.json"
      ;;
    Qwen3-4B-Instruct-2507)
      recipe="${QUANT_DIR}/recipes/aimet_genailab_qwen3_4b_instruct_2507_dynamic_pcq_w4w8.json"
      ;;
    *)
      echo "unknown model: ${model_name}" >&2
      exit 1
      ;;
  esac
  model_dir="${MODELS_ROOT}/${model_name}"
  output_dir="${TMP_ROOT}/${model_name}.refft_aimet_pcq_w4w8_dynamic"
  if [[ ! -d "${model_dir}" ]]; then
    echo "missing model dir: ${model_dir}" >&2
    exit 1
  fi
  echo "[qwen3-4b-quant] ${model_name} -> ${output_dir}"
  mkdir -p "${output_dir}"
  python "${REFFT_QUANTIZE_PY}" \
    --model_dir "${model_dir}" \
    --output_dir "${output_dir}" \
    --recipe "${recipe}" \
    --device "${DEVICE}" \
    --sensitivity_promote \
    --sensitivity_metric e2e_kl
  cp -f "${recipe}" "${output_dir}/refft_recipe_used.json"
done
