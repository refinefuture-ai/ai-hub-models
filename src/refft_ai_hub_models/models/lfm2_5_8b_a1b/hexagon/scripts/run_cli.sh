#!/usr/bin/env bash
# =============================================================================
#  LFM2.5-8B-A1B -- single prompt via refft-hexagon on device
#
#  Usage:
#      scripts/run_cli.sh --prompt "Who are you?"
#      WORLD_SIZE=2 scripts/run_cli.sh --prompt "Who are you?" --max-new-tokens 32
#      scripts/run_cli.sh --world-size 2 --prompt "..."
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
    -w|--world-size)      WORLD_SIZE="$2"; shift 2 ;;
    --ssh-host)           SSH_HOST="$2"; shift 2 ;;
    --model)              DEVICE_MODEL_DIR="$2"; shift 2 ;;
    --log)                LOG_FILE="$2"; shift 2 ;;
    --)                   shift; EXTRA_ARGS+=("$@"); break ;;
    -h|--help)            sed -n '2,12p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac
done

require_device
prepare_device_for_product "${WORLD_SIZE}"
dev_shell "test -f ${DEVICE_MODEL_DIR}/serving_manifest.json \
  || test -f ${DEVICE_MODEL_DIR}/metadata.json" \
  || die "bundle missing: ${DEVICE_MODEL_DIR}"
dev_shell "test -x ${DEVICE_ROOT}/refft-hexagon" \
  || die "missing product binary ${DEVICE_ROOT}/refft-hexagon (run install.sh --push-runtime)"

if [[ -n "${TOKEN_IDS}" ]]; then
  PROMPT_ARG="--token_ids ${TOKEN_IDS}"
else
  PROMPT_ARG="--prompt $(printf '%q' "${PROMPT}")"
fi

# Product CLI (must match run_lfm25_on_151.sh):
#   refft-hexagon cli --model <w4.refft> --world_size {1|2} \
#     --prompt ... --max_new_tokens N --device_id 0 --print_perf_metrics
# shellcheck disable=SC2086
CMD="$(device_env_prefix "${WORLD_SIZE}") ${REFFT_HEXAGON_BIN} cli \
  --model ${DEVICE_MODEL_DIR} \
  --world_size ${WORLD_SIZE} \
  ${PROMPT_ARG} \
  --max_new_tokens ${MAX_NEW_TOKENS} \
  --device_id ${RUNNER_DEVICE_ID} \
  --print_perf_metrics \
  ${EXTRA_ARGS[*]+${EXTRA_ARGS[*]}}"

log "refft-hexagon world=${WORLD_SIZE} model=${DEVICE_MODEL_DIR}"
info "env: ARCH=${REFFT_HEXAGON_ARCH_VERSION} MODULE=${REFFT_HEXAGON_MODULE_PATH} PHYSICAL_HTP=${WORLD_SIZE} MAX_PERF=${REFFT_HEXAGON_MAX_PERFORMANCE_MODE}"
if [[ -n "${LOG_FILE}" ]]; then
  mkdir -p "$(dirname "${LOG_FILE}")"
  dev_shell "${CMD}" 2>&1 | tee "${LOG_FILE}"
else
  dev_shell "${CMD}" 2>&1
fi
