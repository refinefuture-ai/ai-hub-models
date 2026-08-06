#!/usr/bin/env bash
# =============================================================================
#  Qwen3-4B on refft-hexagon -- verify / optional push (no weight download default)
#
#  Usage:
#      # v73 default: ubuntu@10.10.0.151 refft_qwen3_smoke
#      scripts/install.sh
#
#      # Android v81
#      TARGET_PLATFORM=android ANDROID_SERIAL=... scripts/install.sh
#
#      # push host refft-hexagon + skel only
#      HOST_BIN=.../refft-hexagon HOST_SKEL=.../librefft_hexagon_v73.so \
#        scripts/install.sh --push-runtime
# =============================================================================
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "${SCRIPTS_DIR}/env.sh"

PUSH_RUNTIME=0
FORCE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --target)        TARGET_PLATFORM="$2"; shift 2 ;;
    --ssh-host)      SSH_HOST="$2"; shift 2 ;;
    --push-runtime)  PUSH_RUNTIME=1; shift ;;
    --force)         FORCE=1; shift ;;
    -s|--serial)     ANDROID_SERIAL="$2"; shift 2 ;;
    -h|--help)       sed -n '2,20p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac
done

# Re-apply platform defaults after --target may change TARGET_PLATFORM.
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
else
  HEXAGON_VERSION="${HEXAGON_VERSION:-v73}"
  SKEL_BASENAME="${SKEL_BASENAME:-librefft_hexagon_v73.so}"
  REFFT_HEXAGON_MODULE_PATH="${REFFT_HEXAGON_MODULE_PATH:-/${SKEL_BASENAME}}"
  REFFT_HEXAGON_ARCH_VERSION="${REFFT_HEXAGON_ARCH_VERSION:-73}"
fi

bundle_ok() {
  # Directory serving bundle or single-file RFTB.
  dev_shell "test -f ${DEVICE_MODEL_DIR}/serving_manifest.json \
    || test -f ${DEVICE_MODEL_DIR}/metadata.json \
    || test -f ${DEVICE_MODEL_DIR}"
}

verify_device_layout() {
  require_device
  log "Verify device layout (${TARGET_PLATFORM} ${HEXAGON_VERSION})"
  if dev_shell "test -x ${DEVICE_ROOT}/refft-hexagon"; then
    info "binary: ${DEVICE_ROOT}/refft-hexagon"
  elif dev_shell "test -x ${DEVICE_ROOT}/bin/refft-hexagon"; then
    info "binary: ${DEVICE_ROOT}/bin/refft-hexagon"
  else
    die "refft-hexagon not found under ${DEVICE_ROOT}"
  fi
  bundle_ok || die "bundle missing: ${DEVICE_MODEL_DIR} (file RFTB or serving dir)"
  info "bundle: ${DEVICE_MODEL_DIR}"
  if dev_shell "test -f ${DEVICE_ROOT}/lib/${SKEL_BASENAME} || test -f /${SKEL_BASENAME}"; then
    info "skel: ${SKEL_BASENAME}"
  else
    warn "skel ${SKEL_BASENAME} not found under ${DEVICE_ROOT}/lib or /"
  fi
  free_cdsp_clients
  log "Smoke: refft-hexagon version"
  dev_shell "$(device_env_prefix) $(device_bin) version" || true
}

push_runtime_from_host() {
  require_device
  local host_bin="${HOST_BIN:-}"
  [[ -n "${host_bin}" && -x "${host_bin}" ]] || die "set HOST_BIN= to refft-hexagon"
  log "Push runtime ${host_bin} → ${DEVICE_ROOT}"
  dev_mkdir "${DEVICE_ROOT}/lib" "${DEVICE_ROOT}/logs"
  if [[ "${TARGET_PLATFORM}" == "android" ]]; then
    dev_mkdir "${DEVICE_ROOT}/bin"
    dev_push "${host_bin}" "${DEVICE_ROOT}/bin/refft-hexagon"
    dev_shell "chmod 755 ${DEVICE_ROOT}/bin/refft-hexagon"
  else
    dev_push "${host_bin}" "${DEVICE_ROOT}/refft-hexagon"
    dev_shell "chmod 755 ${DEVICE_ROOT}/refft-hexagon"
  fi
  if [[ -n "${HOST_SKEL:-}" && -f "${HOST_SKEL}" ]]; then
    log "Push skel ${HOST_SKEL}"
    dev_push "${HOST_SKEL}" "${DEVICE_ROOT}/lib/${SKEL_BASENAME}"
    dev_shell "chmod 755 ${DEVICE_ROOT}/lib/${SKEL_BASENAME}"
  fi
}

main() {
  log "qwen3 install platform=${TARGET_PLATFORM} arch=${HEXAGON_VERSION}"
  info "DEVICE_ROOT=${DEVICE_ROOT}"
  info "DEVICE_MODEL_DIR=${DEVICE_MODEL_DIR}"
  if [[ "${PUSH_RUNTIME}" -eq 1 ]]; then
    push_runtime_from_host
  fi
  verify_device_layout
  log "Install check complete"
  info "cli:  scripts/run_cli.sh --prompt 'Who are you?'"
  info "perf: scripts/run_perf.sh"
}

main "$@"
