#!/usr/bin/env bash
# =============================================================================
#  LFM2.5-8B-A1B -- performance sweep → regenerates perf.yaml
#
#  MUST use refft-hexagon against LFM2.5-8B-A1B-w4.refft.
#  Sweeps device_world in WORLD_SIZES (default 1,2) and every prompt that
#  exercises the large programs shipped in the pack (decode + dual prefill C).
#
#  Usage:
#      scripts/run_perf.sh
#      WORLD_SIZES=2 scripts/run_perf.sh --iters 2
#      scripts/run_perf.sh --only chat_short_c16 --world-sizes 1,2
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
    --world-sizes)   WORLD_SIZES="$2"; shift 2 ;;
    --model)         DEVICE_MODEL_DIR="$2"; shift 2 ;;
    --device-label)  PY_ARGS+=(--device-label "$2"); shift 2 ;;
    --perf-yaml)     PY_ARGS+=(--perf-yaml "$2"); shift 2 ;;
    -h|--help)       sed -n '2,16p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac
done

require_device
# Kill visa_server + set CPU performance before any product run.
prepare_device_for_product "2"
dev_shell "test -f ${DEVICE_MODEL_DIR}/metadata.json" \
  || die "bundle missing on device: ${DEVICE_MODEL_DIR}"
dev_shell "test -x ${DEVICE_ROOT}/refft-hexagon" \
  || die "missing ${DEVICE_ROOT}/refft-hexagon"

log "Benchmark LFM2.5-8B-A1B via refft-hexagon only"
info "host=${SSH_HOST} model=${DEVICE_MODEL_DIR}"
info "worlds=${WORLD_SIZES} iters=${BENCH_ITERS} warmup=${BENCH_WARMUP_ITERS}"
info "params: MODULE=${REFFT_HEXAGON_MODULE_PATH} ARCH=${REFFT_HEXAGON_ARCH_VERSION} MAX_PERF=${REFFT_HEXAGON_MAX_PERFORMANCE_MODE}"

export SSH_HOST SSH_PASSWORD REFFT_SSH_PASSWORD
export DEVICE_ROOT DEVICE_MODEL_DIR PKG_LIB_DIR EXTRA_ADSP_PATHS
export HEXAGON_VERSION REFFT_HEXAGON_BIN REFFT_HEXAGON_MODULE_PATH
export REFFT_HEXAGON_ARCH_VERSION REFFT_HEXAGON_MAX_PERFORMANCE_MODE
export PROMPTS_DIR REPORT_DIR BENCH_ITERS BENCH_WARMUP_ITERS
export WORLD_SIZES RUNNER_DEVICE_ID SAMPLER WARMUP

exec "${PYTHON_BIN}" "${SCRIPTS_DIR}/bench_lfm25.py" \
  --ssh-host "${SSH_HOST}" \
  --device-root "${DEVICE_ROOT}" \
  --device-model-dir "${DEVICE_MODEL_DIR}" \
  --world-sizes "${WORLD_SIZES}" \
  --iters "${BENCH_ITERS}" \
  --warmup-iters "${BENCH_WARMUP_ITERS}" \
  ${PY_ARGS[@]+"${PY_ARGS[@]}"}
