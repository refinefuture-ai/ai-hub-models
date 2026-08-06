#!/usr/bin/env bash
# =============================================================================
#  SmolVLM2 on refft-hexagon -- single prompt runner
#
#  Thin wrapper around `refft-hexagon cli` on the device. Every flag it passes
#  is the refft production default (see scripts/env.sh); nothing is overridden
#  and no REFFT_* knob is exported, so what you measure here is the shipped
#  optimal schedule.
#
#  Usage:
#      scripts/run_cli.sh --prompt "Hello, who are you?"
#      scripts/run_cli.sh --prompt "describe the image" \
#                         --image vision_test_512.ppm --max-new-tokens 32
#      scripts/run_cli.sh --prompt "..." --log /tmp/run.log
#
#  --image takes either a device-relative name (resolved under the asset dir
#  installed by install.sh) or an absolute on-device path. Multiple tiles are
#  comma-separated.
# =============================================================================
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "${SCRIPTS_DIR}/env.sh"

PROMPT="Hello, who are you?"
TOKEN_IDS=""
IMAGE=""
LOG_FILE=""
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    -p|--prompt)          PROMPT="$2"; shift 2 ;;
    -t|--token-ids)       TOKEN_IDS="$2"; shift 2 ;;
    -i|--image)           IMAGE="$2"; shift 2 ;;
    -n|--max-new-tokens)  MAX_NEW_TOKENS="$2"; shift 2 ;;
    -s|--serial)          ANDROID_SERIAL="$2"; shift 2 ;;
    --log)                LOG_FILE="$2"; shift 2 ;;
    --warmup)             WARMUP="$2"; shift 2 ;;
    --)                   shift; EXTRA_ARGS+=("$@"); break ;;
    -h|--help)            sed -n '2,20p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac
done

require_device

# Phone measurements need the panel on (HTP clocks / thermal rail).
if [[ "${TARGET_PLATFORM}" == "android" ]]; then
  dev_shell "input keyevent KEYCODE_WAKEUP; svc power stayon true; settings put system screen_off_timeout 1800000" || true
fi

dev_shell "[ -f ${DEVICE_ROOT}/bin/refft-hexagon ]" \
  || die "runtime missing on device; run scripts/install.sh"
dev_shell "[ -f ${DEVICE_MODEL_DIR}/serving_manifest.json ]" \
  || die "serving bundle missing on device; run scripts/install.sh"

# Resolve the image argument to absolute on-device paths.
IMAGE_ARG=""
if [[ -n "${IMAGE}" ]]; then
  resolved=""
  IFS=',' read -r -a tiles <<< "${IMAGE}"
  for tile in "${tiles[@]}"; do
    tile="${tile#"${tile%%[![:space:]]*}"}"
    tile="${tile%"${tile##*[![:space:]]}"}"
    [[ -z "${tile}" ]] && continue
    [[ "${tile}" == /* ]] || tile="${DEVICE_ASSET_DIR}/${tile}"
    dev_shell "[ -f ${tile} ]" || die "image not on device: ${tile}"
    resolved="${resolved:+${resolved},}${tile}"
  done
  IMAGE_ARG="--image ${resolved}"
fi

# --prompt_token_ids bypasses the tokenizer and the chat template, so the
# prefill length is exactly the number of ids given. printf %q keeps a free-text
# prompt intact through the device shell.
if [[ -n "${TOKEN_IDS}" ]]; then
  # Device packages expose --prompt_token_ids (bypass tokenizer + chat template).
  PROMPT_ARG="--prompt_token_ids ${TOKEN_IDS}"
else
  PROMPT_ARG="--prompt $(printf '%q' "${PROMPT}")"
fi

# shellcheck disable=SC2086
CMD="$(device_env_prefix) ./bin/refft-hexagon cli \
  --model ${DEVICE_MODEL_DIR} \
  --backend ${BACKEND} \
  --sampler ${SAMPLER} \
  ${PROMPT_ARG} \
  --max_new_tokens ${MAX_NEW_TOKENS} \
  --warmup ${WARMUP} \
  --runner_device_id ${RUNNER_DEVICE_ID} \
  --print_perf_metrics \
  ${IMAGE_ARG} ${EXTRA_ARGS[*]+${EXTRA_ARGS[*]}}"

if [[ -n "${LOG_FILE}" ]]; then
  mkdir -p "$(dirname "${LOG_FILE}")"
  dev_shell "${CMD}" 2>&1 | tee "${LOG_FILE}"
else
  dev_shell "${CMD}" 2>&1
fi
