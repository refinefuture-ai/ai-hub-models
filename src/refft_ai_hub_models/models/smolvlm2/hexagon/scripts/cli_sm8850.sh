#!/usr/bin/env bash
# =============================================================================
#  SmolVLM2-500M-Video-Instruct — on-device `refft-hexagon cli --model <RFTB>` (SM8850 / adb)
#
#  Usage:
#      scripts/cli_sm8850.sh
#      scripts/cli_sm8850.sh --prompt "Who are you?" --max-new-tokens 12
#      scripts/cli_sm8850.sh --token-ids 1,2,3 --max-new-tokens 1
#      scripts/cli_sm8850.sh --ignore-eos --prompt "Who are you?" --max-new-tokens 12
# =============================================================================
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env_sm8850.sh
source "${SCRIPTS_DIR}/env_sm8850.sh"

LOG_FILE=""
EXTRA=()
PRINT_METRICS=0
TOKEN_IDS=""
IGNORE_EOS=0
IMAGE=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    -p|--prompt)          PROMPT="$2"; shift 2 ;;
    -n|--max-new-tokens)  MAX_NEW_TOKENS="$2"; shift 2 ;;
    --token-ids|--token_ids) TOKEN_IDS="$2"; shift 2 ;;
    --ignore-eos|--ignore_eos) IGNORE_EOS=1; shift ;;
    -i|--image)           IMAGE="$2"; shift 2 ;;
    --serial)             ANDROID_SERIAL="$2"; shift 2 ;;
    --log)                LOG_FILE="$2"; shift 2 ;;
    --print-perf-metrics) PRINT_METRICS=1; shift ;;
    --)                   shift; EXTRA+=("$@"); break ;;
    -h|--help)            sed -n '2,14p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac
done

require_runtime
require_model
stop_our_hexagon

# Native serving tokenizes --prompt as-is. SmolVLM2 chat wrap unless
# the caller already supplied one, or is passing raw --token-ids.
if [[ -z "${TOKEN_IDS}" && "${PROMPT}" != *"<|im_start|>"* ]]; then
  PROMPT="<|im_start|>User: ${PROMPT}<end_of_utterance>"$'\n'"Assistant:"
fi

# This refft-hexagon build has no --ignore_eos flag. --token_ids is the
# product path that sets sampling_params.ignore_eos = true.
if [[ "${IGNORE_EOS}" -eq 1 && -z "${TOKEN_IDS}" ]]; then
  ensure_venv
  TOK="${TOKENIZER_DIR:-${QUANT_DIR}}"
  TOK_FLAGS=(--tokenizer "${TOK}" --prompt "${PROMPT}")
  [[ "${PROMPT}" == *"<|im_start|>"* ]] && TOK_FLAGS+=(--raw)
  TOKEN_IDS="$("${PYTHON_BIN}" "${SCRIPTS_DIR}/make_token_ids.py" "${TOK_FLAGS[@]}")"
  TOKEN_IDS="${TOKEN_IDS%%$'\n'*}"
  info "ignore_eos via --token_ids n=$(awk -F, '{print NF}' <<<"${TOKEN_IDS}")"
fi

METRICS=""
if [[ "${PRINT_METRICS}" -eq 1 ]]; then
  METRICS="--print_perf_metrics"
fi

if [[ -n "${TOKEN_IDS}" ]]; then
  PROMPT_ARG="--token_ids ${TOKEN_IDS}"
  SHOWN="token_ids n=$(awk -F, '{print NF}' <<<"${TOKEN_IDS}")"
else
  PROMPT_ARG="--prompt $(printf '%q' "${PROMPT}")"
  SHOWN="prompt=${PROMPT}"
fi

IMAGE_ARG=""
if [[ -n "${IMAGE}" ]]; then
  [[ "${IMAGE}" == /* ]] || IMAGE="${DEVICE_ASSET_DIR}/${IMAGE}"
  IMAGE_ARG="--image ${IMAGE}"
  SHOWN="${SHOWN}  image=${IMAGE}"
fi

CMD="$(device_product_prefix) ${DEVICE_ROOT}/bin/refft-hexagon cli \
  --model ${DEVICE_MODEL} \
  ${PROMPT_ARG} \
  ${IMAGE_ARG} \
  --max_new_tokens ${MAX_NEW_TOKENS} \
  --warmup false \
  ${METRICS} \
  ${EXTRA[*]+${EXTRA[*]}}"

log "refft-hexagon cli --model ${DEVICE_MODEL}"
info "${SHOWN}  new=${MAX_NEW_TOKENS}"

if [[ -n "${LOG_FILE}" ]]; then
  mkdir -p "$(dirname "${LOG_FILE}")"
  dev_shell "${CMD}" 2>&1 | tee "${LOG_FILE}"
else
  dev_shell "${CMD}" 2>&1
fi
