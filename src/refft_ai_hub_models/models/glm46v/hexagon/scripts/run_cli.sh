#!/usr/bin/env bash
# =============================================================================
#  GLM-4.6V-Flash -- single prompt via refft-hexagon on device
#
#  Usage:
#      scripts/run_cli.sh --prompt "Who are you?"
#      scripts/run_cli.sh --token-ids 151331,151333,151336,198,15179,525,498,30,151337,198
#      scripts/run_cli.sh --prompt "..." --max-new-tokens 16 --log /tmp/run.log
# =============================================================================
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "${SCRIPTS_DIR}/env.sh"

PROMPT="Who are you?"
TOKEN_IDS=""
LOG_FILE=""
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    -p|--prompt)          PROMPT="$2"; shift 2 ;;
    -t|--token-ids)       TOKEN_IDS="$2"; shift 2 ;;
    -n|--max-new-tokens)  MAX_NEW_TOKENS="$2"; shift 2 ;;
    -s|--serial)          ANDROID_SERIAL="$2"; shift 2 ;;
    --ssh-host)           SSH_HOST="$2"; shift 2 ;;
    --log)                LOG_FILE="$2"; shift 2 ;;
    --warmup)             WARMUP="$2"; shift 2 ;;
    --)                   shift; EXTRA_ARGS+=("$@"); break ;;
    -h|--help)            sed -n '2,12p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac
done

require_device

dev_shell "test -f ${DEVICE_MODEL_DIR}/serving_manifest.json \
  || test -f ${DEVICE_MODEL_DIR}/metadata.json" \
  || die "bundle missing: ${DEVICE_MODEL_DIR}"

BIN="$(device_bin)"
if [[ -n "${TOKEN_IDS}" ]]; then
  # Current refft-hexagon flag is --token_ids (not --prompt_token_ids).
  PROMPT_ARG="--token_ids ${TOKEN_IDS}"
else
  PROMPT_ARG="--prompt $(printf '%q' "${PROMPT}")"
fi

# shellcheck disable=SC2086
CMD="$(device_env_prefix) ${BIN} cli \
  --model ${DEVICE_MODEL_DIR} \
  --backend ${BACKEND} \
  ${PROMPT_ARG} \
  --max_new_tokens ${MAX_NEW_TOKENS} \
  --warmup ${WARMUP} \
  --print_perf_metrics \
  ${EXTRA_ARGS[*]+${EXTRA_ARGS[*]}}"

if [[ -n "${LOG_FILE}" ]]; then
  mkdir -p "$(dirname "${LOG_FILE}")"
  dev_shell "${CMD}" 2>&1 | tee "${LOG_FILE}"
else
  dev_shell "${CMD}" 2>&1
fi
