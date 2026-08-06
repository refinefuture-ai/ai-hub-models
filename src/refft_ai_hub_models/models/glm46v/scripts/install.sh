#!/usr/bin/env bash
# =============================================================================
#  GLM-4.6V-Flash on refft-hexagon -- install (prefer on-device assets)
#
#  By default this does **not** download from HF/GitHub (weights are large and
#  already staged on IQ-9075). It only verifies paths and optionally pushes a
#  host-built binary / rope skel.
#
#  Usage:
#      # 213 (default): verify /var/refft_glm46v + p768 bundle
#      scripts/install.sh
#
#      # push host refft-hexagon + rope skel, still no weight download
#      HOST_BIN=.../refft-hexagon HOST_SKEL=.../rope_safe_reint.so \
#        SKIP_MODEL_PUSH=1 scripts/install.sh --push-runtime
#
#      # optional: download single-file RFTB (slow; avoid unless needed)
#      SKIP_DOWNLOAD=0 scripts/install.sh --download-model
# =============================================================================
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "${SCRIPTS_DIR}/env.sh"

PUSH_RUNTIME=0
DOWNLOAD_MODEL=0
FORCE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --target)        TARGET_PLATFORM="$2"; shift 2 ;;
    --ssh-host)      SSH_HOST="$2"; shift 2 ;;
    --push-runtime)  PUSH_RUNTIME=1; shift ;;
    --download-model) DOWNLOAD_MODEL=1; SKIP_DOWNLOAD=0; shift ;;
    --force)         FORCE=1; shift ;;
    -s|--serial)     ANDROID_SERIAL="$2"; shift 2 ;;
    -h|--help)       sed -n '2,28p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac
done

verify_device_layout() {
  require_device
  log "Verify device layout on ${SSH_HOST:-android} (${TARGET_PLATFORM})"
  local bin
  if dev_shell "test -x ${DEVICE_ROOT}/refft-hexagon"; then
    bin="${DEVICE_ROOT}/refft-hexagon"
  elif dev_shell "test -x ${DEVICE_ROOT}/bin/refft-hexagon"; then
    bin="${DEVICE_ROOT}/bin/refft-hexagon"
  else
    die "refft-hexagon not found under ${DEVICE_ROOT}; set DEVICE_ROOT or --push-runtime"
  fi
  info "binary: ${bin}"

  dev_shell "test -f ${DEVICE_MODEL_DIR}/serving_manifest.json \
    || test -f ${DEVICE_MODEL_DIR}/metadata.json" \
    || die "bundle missing at ${DEVICE_MODEL_DIR} (set DEVICE_MODEL_DIR)"
  info "bundle: ${DEVICE_MODEL_DIR}"

  # Prefer rope skel for correct first_token=151350
  if dev_shell "test -f /${SKEL_BASENAME} || test -f ${DEVICE_ROOT}/lib/${SKEL_BASENAME}"; then
    info "skel: ${SKEL_BASENAME} present"
  else
    warn "skel ${SKEL_BASENAME} not found at / or ${DEVICE_ROOT}/lib — install rope_safe_reint"
  fi

  log "Smoke: refft-hexagon version"
  dev_shell "$(device_env_prefix) $(device_bin) version" || true
}

push_runtime_from_host() {
  require_device
  local host_bin="${HOST_BIN:-}"
  if [[ -z "${host_bin}" ]]; then
    for cand in \
      /workspace/research/agents/feature-add-glm-4.6v-flash/bazel-bin/refft/cmd/hexagon/refft-hexagon \
      "${RUNTIME_DIR}/bin/refft-hexagon"; do
      [[ -x "${cand}" ]] && host_bin="${cand}" && break
    done
  fi
  [[ -n "${host_bin}" && -x "${host_bin}" ]] \
    || die "set HOST_BIN= to refft-hexagon binary for --push-runtime"
  log "Push runtime ${host_bin} → ${DEVICE_ROOT}"
  dev_mkdir "${DEVICE_ROOT}/lib"
  dev_push "${host_bin}" "${DEVICE_ROOT}/refft-hexagon"
  dev_shell "chmod 755 ${DEVICE_ROOT}/refft-hexagon"
  if [[ -f "${HOST_SKEL}" ]]; then
    log "Push rope skel ${HOST_SKEL} → /${SKEL_BASENAME}"
    dev_push "${HOST_SKEL}" "/tmp/${SKEL_BASENAME}.stage"
    dev_shell "install -m 755 /tmp/${SKEL_BASENAME}.stage /${SKEL_BASENAME} \
      && install -m 755 /tmp/${SKEL_BASENAME}.stage ${DEVICE_ROOT}/lib/${SKEL_BASENAME} \
      && rm -f /tmp/${SKEL_BASENAME}.stage"
  else
    warn "HOST_SKEL missing: ${HOST_SKEL}"
  fi
}

download_rftb_optional() {
  # Single-file RFTB from HF — only when explicitly requested.
  log "OPTIONAL download ${HF_REPO_ID}/${MODEL_PKG} (large)"
  have curl || die "curl required for download"
  mkdir -p "${DOWNLOAD_DIR}"
  local dest="${DOWNLOAD_DIR}/${MODEL_PKG}"
  local url="https://huggingface.co/${HF_REPO_ID}/resolve/${HF_REVISION}/${MODEL_PKG}"
  if [[ -s "${dest}" && "${FORCE}" -eq 0 ]]; then
    info "cached: ${dest}"
  else
    curl -fL --retry 3 --progress-bar -o "${dest}.part" "${url}"
    mv "${dest}.part" "${dest}"
  fi
  info "downloaded: ${dest} ($(du -h "${dest}" | awk '{print $1}'))"
  info "push manually: scp ${dest} ${SSH_HOST}:${DEVICE_PREFIX}/"
}

main() {
  log "glm46v install (SKIP_DOWNLOAD=${SKIP_DOWNLOAD} platform=${TARGET_PLATFORM})"
  info "SSH_HOST=${SSH_HOST} DEVICE_ROOT=${DEVICE_ROOT}"
  info "DEVICE_MODEL_DIR=${DEVICE_MODEL_DIR}"
  if [[ "${PUSH_RUNTIME}" -eq 1 || "${SKIP_RUNTIME_PUSH}" -eq 0 && -n "${HOST_BIN:-}" ]]; then
    push_runtime_from_host
  fi
  if [[ "${DOWNLOAD_MODEL}" -eq 1 || "${SKIP_DOWNLOAD}" -eq 0 ]]; then
    download_rftb_optional
  else
    info "skip weight download (use on-device ${DEVICE_MODEL_DIR})"
  fi
  verify_device_layout
  log "Install check complete"
  info "cli:  scripts/run_cli.sh --prompt 'Who are you?'"
  info "perf: scripts/run_perf.sh"
}

main "$@"
