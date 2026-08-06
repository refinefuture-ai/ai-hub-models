#!/usr/bin/env bash
# =============================================================================
#  SmolVLM2 on refft-hexagon -- functional test suite
#
#  Runs every prompt once through the production launch path and asserts bundle
#  geometry, prefill program selection, the prefill numeric sentinel, the
#  multi-chunk ladder, the DSP vision path, and the throughput gates.
#
#  Usage:
#      scripts/run_tests.sh
#      scripts/run_tests.sh --skip-vision --serial <adb-serial>
#
#  Exit code 0 only if every check passes. Report: reports/test_report.json
# =============================================================================
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "${SCRIPTS_DIR}/env.sh"

PY_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    -s|--serial)   ANDROID_SERIAL="$2"; shift 2 ;;
    --skip-vision) PY_ARGS+=(--skip-vision); shift ;;
    -h|--help)     sed -n '2,15p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac
done

require_device

dev_shell "[ -f ${DEVICE_ROOT}/bin/refft-hexagon ] || [ -x ${DEVICE_ROOT}/refft-hexagon ]" \
  || die "runtime missing on device; run scripts/install.sh"
dev_shell "[ -f ${DEVICE_MODEL_DIR}/serving_manifest.json ] || [ -f ${DEVICE_MODEL_DIR} ]" \
  || die "serving bundle missing on device: ${DEVICE_MODEL_DIR}"
log "Testing SmolVLM2 on $(device_model) / $(device_soc)"

export_android_serial
export ADB DEVICE_ROOT DEVICE_MODEL_DIR DEVICE_ASSET_DIR
export TARGET_PLATFORM SSH_HOST EXTRA_ADSP_PATHS
export PROMPTS_DIR REPORT_DIR SAMPLER WARMUP RUNNER_DEVICE_ID

exec "${PYTHON_BIN}" "${SCRIPTS_DIR}/test_smolvlm2.py" ${PY_ARGS[@]+"${PY_ARGS[@]}"}
