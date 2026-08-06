#!/usr/bin/env bash
# =============================================================================
#  Qwen3-4B -- single prompt via refft-hexagon (serving RFTB only)
#
#  Usage:
#      scripts/run_cli.sh --prompt "Who are you?"
#      TARGET_PLATFORM=android ANDROID_SERIAL=... scripts/run_cli.sh --prompt hi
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
    --target)             TARGET_PLATFORM="$2"; shift 2 ;;
    --log)                LOG_FILE="$2"; shift 2 ;;
    --warmup)             WARMUP="$2"; shift 2 ;;
    --)                   shift; EXTRA_ARGS+=("$@"); break ;;
    -h|--help)            sed -n '2,12p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac
done

# Re-bind paths if --target changed platform.
if [[ "${TARGET_PLATFORM}" == "android" ]]; then
  HEXAGON_VERSION="${HEXAGON_VERSION:-v81}"
  SKEL_BASENAME="${SKEL_BASENAME:-librefft_hexagon_skel_v81.so}"
  REFFT_HEXAGON_MODULE_PATH="${REFFT_HEXAGON_MODULE_PATH:-/${SKEL_BASENAME}}"
  REFFT_HEXAGON_ARCH_VERSION="${REFFT_HEXAGON_ARCH_VERSION:-81}"
  DEVICE_PREFIX="${DEVICE_PREFIX:-/data/local/tmp}"
  DEVICE_ROOT="${DEVICE_ROOT:-${DEVICE_PREFIX}/refft-hexagon}"
  DEVICE_MODEL_DIR="${DEVICE_MODEL_DIR:-${DEVICE_PREFIX}/${MODEL_PKG}}"
  EXTRA_ADSP_PATHS="${EXTRA_ADSP_PATHS:-}"
  PKG_ROOT="${PKG_ROOT:-}"
  if [[ "${TARGET_PLATFORM}" == "android" ]]; then
    input_key() { true; }
  fi
fi

require_device
free_cdsp_clients
if [[ "${TARGET_PLATFORM}" == "android" ]]; then
  dev_shell "input keyevent KEYCODE_WAKEUP; svc power stayon true; settings put system screen_off_timeout 1800000" || true
fi

dev_shell "test -f ${DEVICE_MODEL_DIR}/serving_manifest.json \
  || test -f ${DEVICE_MODEL_DIR}/metadata.json \
  || test -f ${DEVICE_MODEL_DIR}" \
  || die "bundle missing: ${DEVICE_MODEL_DIR}"

BIN="$(device_bin)"
if [[ -n "${TOKEN_IDS}" ]]; then
  PROMPT_ARG="--token_ids ${TOKEN_IDS}"
else
  PROMPT_ARG="--prompt $(printf '%q' "${PROMPT}")"
fi

# shellcheck disable=SC2086
CMD="$(device_env_prefix) && mkdir -p ${DEVICE_ROOT}/logs && ${BIN} cli \
  --model ${DEVICE_MODEL_DIR} \
  --backend ${BACKEND} \
  ${PROMPT_ARG} \
  --max_new_tokens ${MAX_NEW_TOKENS} \
  --warmup ${WARMUP} \
  --device_id ${RUNNER_DEVICE_ID} \
  --logs_dir ${DEVICE_ROOT}/logs \
  --print_perf_metrics \
  ${EXTRA_ARGS[*]+${EXTRA_ARGS[*]}}"

if [[ -n "${LOG_FILE}" ]]; then
  mkdir -p "$(dirname "${LOG_FILE}")"
  dev_shell "${CMD}" 2>&1 | tee "${LOG_FILE}"
else
  dev_shell "${CMD}" 2>&1
fi
