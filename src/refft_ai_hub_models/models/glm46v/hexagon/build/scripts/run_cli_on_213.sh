#!/usr/bin/env bash
# Run GLM-4.6V VISA CLI against root@10.10.0.213 only.
#
# NEVER targets 10.10.0.151. Password for scp/ssh side helpers: oelinux123.
#
# Usage (from repo root, conda torch recommended for tokenizer):
#   refft/native/hexagon/python/models/glm46v/scripts/run_cli_on_213.sh
#   LAYERS=4 NEW_TOKENS=8 refft/native/hexagon/python/models/glm46v/scripts/run_cli_on_213.sh
set -euo pipefail

# ---- hard-coded device (do not read HOST from env if it is 151) ----
DEVICE_IP="10.10.0.213"
DEVICE_PORT="${DEVICE_PORT:-5599}"
REMOTE="root@${DEVICE_IP}"
export REFFT_REMOTE_HOST="${REMOTE}"
export REFFT_SSH_PASSWORD="${REFFT_SSH_PASSWORD:-oelinux123}"
export REFFT_GLM46V_HOST="${DEVICE_IP}"
export REFFT_GLM46V_PORT="${DEVICE_PORT}"

# Refuse accidental 151
if [[ "${HOST:-}" == "10.10.0.151" ]] || [[ "${VISA_HOST:-}" == "10.10.0.151" ]]; then
  echo "[glm46v] REFUSED: HOST/VISA_HOST is 151 — this script only uses ${DEVICE_IP}" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}" && while [[ ! -d refft/native/hexagon/python && "$(pwd)" != / ]]; do cd ..; done; pwd)"
PY_ROOT="${REPO_ROOT}/refft/native/hexagon/python"

QUANT_DIR="${QUANT_DIR:-/workspace/research/tmp/GLM-4.6V-Flash-W4DA16-PERF}"
# Tokenizer lives next to quant weights when the full HF repo is unmounted.
FP_REPO="${FP_REPO:-}"
if [[ -z "${FP_REPO}" ]]; then
  if [[ -f "${QUANT_DIR}/tokenizer.json" ]]; then
    FP_REPO="${QUANT_DIR}"
  else
    FP_REPO="/workspace/research/projects/reft-ai/models/ZhipuAI/GLM-4.6V-Flash"
  fi
fi
LAYERS="${LAYERS:-40}"
NEW_TOKENS="${NEW_TOKENS:-16}"
PROMPT="${PROMPT:-Who are you?}"
LINEAR="${LINEAR:-hmx}"
# Optional: comma token ids (skip tokenizer). Matches chat template for
# "Who are you?" when HF repo is unavailable.
PROMPT_IDS="${PROMPT_IDS:-}"
# Production path (qwen3): dual-interleaved WH + DeepK dual-ACC for
# prefill AND decode. Opt-out REFFT_VISA_LINEAR_DEEPK=0 → strip MMA A/B.
export REFFT_VISA_LINEAR_DEEPK="${REFFT_VISA_LINEAR_DEEPK:-1}"
# GLM partial RoPE (rd=64 = head_dim * 0.5). Required for coherent text;
# rd=0 (full half-split) runs but produces non-human garbage.
export REFFT_GLM_ROTARY_DIM="${REFFT_GLM_ROTARY_DIM:-64}"
# Prefill SDPA: fused_fp16 is the correctness path on IQ-9075 (GQA 32/2 hd=128).
# Default flash_hmx is faster but corrupts decode into "and 1?" loops; keep FA
# as an explicit A/B via REFFT_SDPA_PATH=flash_hmx after FA is fixed.
export REFFT_SDPA_PATH="${REFFT_SDPA_PATH:-fused_fp16}"
# lm_head: f32×i8 (default). U8 act quant flips GLM L2 first_token 70725→98509.
export REFFT_LMHEAD_F32="${REFFT_LMHEAD_F32:-1}"
# Weight ring (PagedPipeline): map 2 pages (≤1 GiB each); never pin-all.
# Note: HTP RegisterPagedProgram treats any window in 1..N-1 as the same
# 2-page token-prefetch roll (not a true K-page window).
export REFFT_GLM46V_RESIDENT_WINDOW="${REFFT_GLM46V_RESIDENT_WINDOW:-2}"
# Page fill (MiB). Production: 768 dual-map stable on IQ-9075.
# Cache key includes _p{mib}.
export REFFT_GLM46V_PAGE_LIMIT_MIB="${REFFT_GLM46V_PAGE_LIMIT_MIB:-768}"
export REFFT_GLM46V_PAGE_SOFT_MIN_MIB="${REFFT_GLM46V_PAGE_SOFT_MIN_MIB:-700}"
# Host lm_head is forbidden — tokens always from DSP lm_head.
# Hard-coded device only (see DEVICE_IP above): 10.10.0.213 + v73 skel.
#
# Production path (L40, prioritize correct text):
#   REFFT_VISA_LINEAR_DEEPK=1 REFFT_GLM_ROTARY_DIM=64 REFFT_SDPA_PATH=fused_fp16
#   REFFT_GLM46V_PAGE_LIMIT_MIB=768 REFFT_GLM46V_PAGE_SOFT_MIN_MIB=700
#   REFFT_GLM46V_RESIDENT_WINDOW=2
#   visa: REFFT_HEXAGON_RPC_CONTROL_LATENCY_US=1000
#         REFFT_HEXAGON_MAX_PERFORMANCE_MODE=1
#         dual-page TokenPrefetch (no pin-all / no trailing pin)

if [[ ! -d "${QUANT_DIR}" ]] || [[ ! -f "${QUANT_DIR}/model.safetensors" ]]; then
  echo "[glm46v] missing QUANT_DIR=${QUANT_DIR}" >&2
  exit 1
fi

# Optional: ensure remote bin parent exists on 213 only
if command -v sshpass >/dev/null 2>&1; then
  sshpass -p "${REFFT_SSH_PASSWORD}" ssh -o StrictHostKeyChecking=accept-new \
    -o ConnectTimeout=8 "${REMOTE}" \
    'mkdir -p /tmp/refft_hexagon_ops_iq9075/visa/glm46v_bins' || true
fi

# Prefer conda torch for transformers tokenizer
if [[ -f /home/wxthon/anaconda3/etc/profile.d/conda.sh ]]; then
  # shellcheck source=/dev/null
  source /home/wxthon/anaconda3/etc/profile.d/conda.sh
  conda activate "${QUANT_CONDA_ENV:-torch}" || true
fi

export PYTHONPATH="${PY_ROOT}/src:${PY_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
export REFFT_LINEAR="${LINEAR}"

cd "${REPO_ROOT}"
echo "[glm46v] device=${DEVICE_IP}:${DEVICE_PORT} (NOT 151)"
echo "[glm46v] quant=${QUANT_DIR} layers=${LAYERS}"

IDS_ARGS=()
if [[ -n "${PROMPT_IDS}" ]]; then
  IDS_ARGS=(--ids "${PROMPT_IDS}")
fi

exec python -m glm46v.cli \
  --host "${DEVICE_IP}" \
  --port "${DEVICE_PORT}" \
  --fp_repo "${FP_REPO}" \
  --quant_dir "${QUANT_DIR}" \
  --layers "${LAYERS}" \
  --new_tokens "${NEW_TOKENS}" \
  --prompt "${PROMPT}" \
  --linear "${LINEAR}" \
  ${FORCE_REPACK:+--force_repack} \
  "${IDS_ARGS[@]}"
