#!/usr/bin/env bash
# =============================================================================
#  Qwen3-4B on refft-hexagon -- performance sweep → hexagon/perf.yaml
#
#  Usage:
#      # v73 IQ-9075 (default)
#      scripts/run_perf.sh --iters 2 --warmup-iters 1
#
#      # v81 Android
#      TARGET_PLATFORM=android ANDROID_SERIAL=3B161V01BN200000 \
#        scripts/run_perf.sh --iters 2 --warmup-iters 1
# =============================================================================
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "${SCRIPTS_DIR}/env.sh"

PY_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --ssh-host)      SSH_HOST="$2"; shift 2 ;;
    --target)        TARGET_PLATFORM="$2"; shift 2 ;;
    -s|--serial)     ANDROID_SERIAL="$2"; shift 2 ;;
    --iters)         BENCH_ITERS="$2"; shift 2 ;;
    --warmup-iters)  BENCH_WARMUP_ITERS="$2"; shift 2 ;;
    --only)          PY_ARGS+=(--only "$2"); shift 2 ;;
    --device-label)  PY_ARGS+=(--device-label "$2"); shift 2 ;;
    --perf-yaml)     PY_ARGS+=(--perf-yaml "$2"); shift 2 ;;
    --rebuild)       PY_ARGS+=(--rebuild); shift ;;
    -h|--help)       sed -n '2,16p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac
done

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
fi

require_device
free_cdsp_clients
if [[ "${TARGET_PLATFORM}" == "android" ]]; then
  log "Forcing display on for phone KPIs"
  dev_shell "input keyevent KEYCODE_WAKEUP; svc power stayon true; settings put system screen_off_timeout 1800000" || true
fi

dev_shell "test -x ${DEVICE_ROOT}/refft-hexagon || test -x ${DEVICE_ROOT}/bin/refft-hexagon" \
  || die "runtime missing on device: ${DEVICE_ROOT}"
dev_shell "test -f ${DEVICE_MODEL_DIR}/serving_manifest.json \
  || test -f ${DEVICE_MODEL_DIR}/metadata.json \
  || test -f ${DEVICE_MODEL_DIR}" \
  || die "serving bundle missing: ${DEVICE_MODEL_DIR}"

log "Benchmarking Qwen3 (${BENCH_WARMUP_ITERS} warmup + ${BENCH_ITERS} iters)"
info "platform=${TARGET_PLATFORM} arch=${HEXAGON_VERSION}"
info "host=${SSH_HOST:-adb} model=${DEVICE_MODEL_DIR}"

export_android_serial
export SSH_HOST SSH_PASSWORD REFFT_SSH_PASSWORD
export DEVICE_ROOT DEVICE_MODEL_DIR DEVICE_ASSET_DIR
export TARGET_PLATFORM EXTRA_ADSP_PATHS HEXAGON_VERSION
export REFFT_TAG REFFT_ASSET MODEL_PKG HF_REPO_ID
export PROMPTS_DIR REPORT_DIR BENCH_ITERS BENCH_WARMUP_ITERS
export SAMPLER WARMUP RUNNER_DEVICE_ID
export REFFT_HEXAGON_MODULE_PATH REFFT_HEXAGON_ARCH_VERSION
export REFFT_HEXAGON_BIN PKG_ROOT
export ANDROID_SERIAL

exec "${PYTHON_BIN}" "${SCRIPTS_DIR}/bench_qwen3.py" \
  --target "${TARGET_PLATFORM}" \
  ${SSH_HOST:+--ssh-host "${SSH_HOST}"} \
  --device-root "${DEVICE_ROOT}" \
  --device-model-dir "${DEVICE_MODEL_DIR}" \
  --hexagon-version "${HEXAGON_VERSION}" \
  --iters "${BENCH_ITERS}" \
  --warmup-iters "${BENCH_WARMUP_ITERS}" \
  ${PY_ARGS[@]+"${PY_ARGS[@]}"}
