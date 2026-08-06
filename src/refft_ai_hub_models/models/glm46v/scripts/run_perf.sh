#!/usr/bin/env bash
# =============================================================================
#  GLM-4.6V-Flash -- performance sweep → regenerates perf.yaml
#
#  Uses on-device weights (no download). Default: root@10.10.0.213 + p768 bundle.
#
#  Usage:
#      scripts/run_perf.sh
#      scripts/run_perf.sh --iters 3 --warmup-iters 1
#      scripts/run_perf.sh --only chat_short,gold_who_are_you
#      SSH_HOST=root@10.10.0.213 scripts/run_perf.sh
# =============================================================================
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "${SCRIPTS_DIR}/env.sh"

PY_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --ssh-host)      SSH_HOST="$2"; shift 2 ;;
    --iters)         BENCH_ITERS="$2"; shift 2 ;;
    --warmup-iters)  BENCH_WARMUP_ITERS="$2"; shift 2 ;;
    --only)          PY_ARGS+=(--only "$2"); shift 2 ;;
    --device-label)  PY_ARGS+=(--device-label "$2"); shift 2 ;;
    --perf-yaml)     PY_ARGS+=(--perf-yaml "$2"); shift 2 ;;
    --rebuild)       PY_ARGS+=(--rebuild); shift ;;
    -h|--help)       sed -n '2,14p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac
done

require_device
dev_shell "test -f ${DEVICE_MODEL_DIR}/metadata.json \
  || test -f ${DEVICE_MODEL_DIR}/serving_manifest.json" \
  || die "bundle missing on device: ${DEVICE_MODEL_DIR}"

log "Benchmarking GLM-4.6V-Flash (${BENCH_WARMUP_ITERS} warmup + ${BENCH_ITERS} iters)"
info "host=${SSH_HOST} model=${DEVICE_MODEL_DIR}"
info "MODULE_PATH=${REFFT_HEXAGON_MODULE_PATH}"

export SSH_HOST SSH_PASSWORD REFFT_SSH_PASSWORD
export DEVICE_ROOT DEVICE_MODEL_DIR DEVICE_ASSET_DIR
export TARGET_PLATFORM EXTRA_ADSP_PATHS HEXAGON_VERSION
export REFFT_TAG REFFT_ASSET MODEL_PKG HF_REPO_ID MODEL_DIR_NAME
export PROMPTS_DIR REPORT_DIR BENCH_ITERS BENCH_WARMUP_ITERS
export SAMPLER WARMUP RUNNER_DEVICE_ID
export REFFT_HEXAGON_MODULE_PATH REFFT_HEXAGON_ARCH_VERSION
export REFFT_HEXAGON_MAX_PERFORMANCE_MODE REFFT_HEXAGON_RPC_CONTROL_LATENCY_US
export REFFT_HEXAGON_BIN
export REFFT_SSH_PASSWORD="${SSH_PASSWORD}"

exec "${PYTHON_BIN}" "${SCRIPTS_DIR}/bench_glm46v.py" \
  --target "${TARGET_PLATFORM}" \
  --ssh-host "${SSH_HOST}" \
  --device-root "${DEVICE_ROOT}" \
  --device-model-dir "${DEVICE_MODEL_DIR}" \
  --hexagon-version "${HEXAGON_VERSION}" \
  --iters "${BENCH_ITERS}" \
  --warmup-iters "${BENCH_WARMUP_ITERS}" \
  ${PY_ARGS[@]+"${PY_ARGS[@]}"}
