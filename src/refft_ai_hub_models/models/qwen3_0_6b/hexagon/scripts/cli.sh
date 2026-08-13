#!/usr/bin/env bash
# =============================================================================
#  Qwen3-0.6B — on-device `refft-hexagon cli --model <RFTB>`
#
#  Usage:
#      scripts/cli.sh
#      scripts/cli.sh --prompt "Who are you?" --max-new-tokens 12
#      scripts/cli.sh --token-ids 1,2,3 --max-new-tokens 1
#      scripts/cli.sh --ignore-eos --prompt "Who are you?" --max-new-tokens 12
# =============================================================================
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "${SCRIPTS_DIR}/env.sh"

LOG_FILE=""
EXTRA=()
PRINT_METRICS=0
TOKEN_IDS=""
IGNORE_EOS=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    -p|--prompt)          PROMPT="$2"; shift 2 ;;
    -n|--max-new-tokens)  MAX_NEW_TOKENS="$2"; shift 2 ;;
    --token-ids|--token_ids) TOKEN_IDS="$2"; shift 2 ;;
    --ignore-eos|--ignore_eos) IGNORE_EOS=1; shift ;;
    --host|--ssh-host)    SSH_HOST="$2"; shift 2 ;;
    --log)                LOG_FILE="$2"; shift 2 ;;
    --print-perf-metrics) PRINT_METRICS=1; shift ;;
    -w|--world-size|--world_size) WORLD_SIZE="$2"; shift 2 ;;
    --)                   shift; EXTRA+=("$@"); break ;;
    -h|--help)            sed -n '2,14p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac
done

WORLD_SIZE="${WORLD_SIZE:-1}"
apply_world_paths "${WORLD_SIZE}"

require_runtime
require_model
stop_our_hexagon
prep_dual_htp "${WORLD_SIZE}"

# This refft-hexagon build has no --ignore_eos flag. --token_ids is the
# product path that sets sampling_params.ignore_eos = true.
if [[ "${IGNORE_EOS}" -eq 1 && -z "${TOKEN_IDS}" ]]; then
  ensure_venv
  TOKEN_IDS="$("${PYTHON_BIN}" "${SCRIPTS_DIR}/make_token_ids.py" \
    --tokenizer "${QUANT_DIR}" --prompt "${PROMPT}")"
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

CMD="$(device_product_prefix "${WORLD_SIZE}") ${DEVICE_ROOT}/bin/refft-hexagon cli \
  --model ${DEVICE_MODEL} \
  --world_size ${WORLD_SIZE} \
  ${PROMPT_ARG} \
  --max_new_tokens ${MAX_NEW_TOKENS} \
  --warmup false \
  ${METRICS} \
  ${EXTRA[*]+${EXTRA[*]}}"

log "refft-hexagon cli --model ${DEVICE_MODEL}  world=${WORLD_SIZE}"
info "${SHOWN}  new=${MAX_NEW_TOKENS}"

if [[ -n "${LOG_FILE}" ]]; then
  mkdir -p "$(dirname "${LOG_FILE}")"
  dev_shell "${CMD}" 2>&1 | tee "${LOG_FILE}"
else
  dev_shell "${CMD}" 2>&1
fi
