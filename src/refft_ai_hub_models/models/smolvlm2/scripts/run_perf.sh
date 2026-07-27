#!/usr/bin/env bash
# =============================================================================
#  SmolVLM2 on refft-hexagon -- performance sweep
#
#  Runs every prompt in prompts/ on the device, several iterations each, and
#  regenerates perf.yaml from what was actually measured.
#
#  Defaults are the refft production configuration: no REFFT_* knob is exported,
#  the sampler is greedy, and the CLI's own warmup is off because the SmolVLM2
#  serving path pins all programs and weight pages at LoadBundle. The harness
#  instead discards BENCH_WARMUP_ITERS iterations per prompt. That configuration
#  is frozen into perf.yaml under `configuration:`.
#
#  Usage:
#      scripts/run_perf.sh
#      scripts/run_perf.sh --iters 5 --warmup-iters 2
#      scripts/run_perf.sh --only chat_short,vision_describe
#      scripts/run_perf.sh --skip-vision --serial <adb-serial>
# =============================================================================
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "${SCRIPTS_DIR}/env.sh"

PY_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    -s|--serial)     ANDROID_SERIAL="$2"; shift 2 ;;
    --target)        die "set TARGET_PLATFORM=linux in the environment instead" ;;
    --iters)         BENCH_ITERS="$2"; shift 2 ;;
    --warmup-iters)  BENCH_WARMUP_ITERS="$2"; shift 2 ;;
    --only)          PY_ARGS+=(--only "$2"); shift 2 ;;
    --skip-vision)   PY_ARGS+=(--skip-vision); shift ;;
    --device-label)  PY_ARGS+=(--device-label "$2"); shift 2 ;;
    --perf-yaml)     PY_ARGS+=(--perf-yaml "$2"); shift 2 ;;
    -h|--help)       sed -n '2,19p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac
done

require_device

dev_shell "[ -f ${DEVICE_ROOT}/bin/refft-hexagon ]" \
  || die "runtime missing on device; run scripts/install.sh"
dev_shell "[ -f ${DEVICE_MODEL_DIR}/serving_manifest.json ]" \
  || die "serving bundle missing on device; run scripts/install.sh"

log "Benchmarking SmolVLM2 (${BENCH_WARMUP_ITERS} warmup + ${BENCH_ITERS} recorded per prompt)"

export_android_serial
export ADB DEVICE_ROOT DEVICE_MODEL_DIR DEVICE_ASSET_DIR
export TARGET_PLATFORM SSH_HOST EXTRA_ADSP_PATHS
export HEXAGON_VERSION REFFT_TAG REFFT_ASSET MODEL_PKG HF_REPO_ID
export PROMPTS_DIR REPORT_DIR BENCH_ITERS BENCH_WARMUP_ITERS
export SAMPLER WARMUP RUNNER_DEVICE_ID

exec "${PYTHON_BIN}" "${SCRIPTS_DIR}/bench_smolvlm2.py" ${PY_ARGS[@]+"${PY_ARGS[@]}"}
