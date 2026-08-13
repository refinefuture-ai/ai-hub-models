#!/usr/bin/env bash
# =============================================================================
#  LFM2.5-VL-3B on refft-hexagon — install
#
#  One-shot bring-up of the hardware package:
#
#    1. uv venv under this hardware package (hexagon/.venv)
#    2. editable-install this package + the pinned refft Python wheel
#    3. download refft-hexagon android-aarch64-v81
#    4. push bin + skel to the board
#
#  Does not start the VM. Product path is export.sh then cli/serve/perf.
#  `scripts/debug_sm8850.sh vm start` is the debug-only VISA server.
#
#  Usage:
#      scripts/install_sm8850.sh
#      scripts/install_sm8850.sh --gh-run 31700766343
#      scripts/install_sm8850.sh --serial <adb-serial>
#      scripts/install_sm8850.sh --skip-python
#      scripts/install_sm8850.sh --skip-runtime
#      scripts/install_sm8850.sh --force
# =============================================================================
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env_sm8850.sh
source "${SCRIPTS_DIR}/env_sm8850.sh"

SKIP_PYTHON=0
SKIP_RUNTIME=0
FORCE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gh-run)       REFFT_GH_RUN="$2"; shift 2 ;;
    --serial)       ANDROID_SERIAL="$2"; shift 2 ;;
    --skip-python)  SKIP_PYTHON=1; shift ;;
    --skip-runtime) SKIP_RUNTIME=1; shift ;;
    --no-serve)     shift ;;  # kept for compatibility; install never starts serve/vm
    --force)        FORCE=1; shift ;;
    -h|--help)      sed -n '2,26p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac
done

# ------------------------------------------------------------------ 1. uv --
install_python() {
  require_uv
  if [[ ! -x "${VENV_DIR}/bin/python" || "${FORCE}" -eq 1 ]]; then
    log "uv venv ${VENV_DIR} (python ${UV_PYTHON})"
    rm -rf "${VENV_DIR}"
    "${UV_BIN}" venv "${VENV_DIR}" --python "${UV_PYTHON}" --seed
  else
    info "venv exists: ${VENV_DIR}"
  fi
  PYTHON_BIN="${VENV_DIR}/bin/python"

  local wheel
  wheel="$(find_wheel)"
  log "install ${HARDWARE_ROOT} + refft from ${wheel}"
  "${UV_BIN}" pip install --python "${PYTHON_BIN}" --reinstall-package refft \
    -e "${HARDWARE_ROOT}" "${wheel}"
  "${PYTHON_BIN}" - <<'PY'
from importlib.metadata import version
import refft, refft.visa, refft.client, lfm2_5_vl_3b
print(f"refft {version('refft')}  {refft.__file__}")
print(f"lfm2_5_vl_3b {lfm2_5_vl_3b.__file__}")
PY
}

find_wheel() {
  local cached="${DOWNLOAD_DIR}/${REFFT_WHEEL_NAME}"
  if [[ -f "${cached}" && "${FORCE}" -eq 0 ]]; then
    printf '%s\n' "${cached}"
    return
  fi
  download_artifact "${REFFT_WHEEL_NAME}"
  local found
  found="$(find "${DOWNLOAD_DIR}" -name "${REFFT_WHEEL_NAME}" -type f | head -n 1)"
  [[ -n "${found}" ]] || die "wheel not in ${DOWNLOAD_DIR} after download"
  if [[ "${found}" != "${cached}" ]]; then
    cp -f "${found}" "${cached}"
  fi
  printf '%s\n' "${cached}"
}

download_artifact() {
  local name="$1"
  have gh || die "gh is required to download Actions artifacts"
  log "gh run download ${REFFT_GH_RUN} / ${name}"
  (
    cd "${DOWNLOAD_DIR}"
    if [[ "${FORCE}" -eq 1 ]]; then
      rm -rf "${name}"
    fi
    if [[ -e "${name}" && "${FORCE}" -eq 0 ]]; then
      exit 0
    fi
    gh run download "${REFFT_GH_RUN}" --repo "${REFFT_REPO}" -n "${name}"
  )
}

# ---------------------------------------------------------- 2. hexagon pkg --
extract_hexagon_pkg() {
  local tar_path dest
  dest="${WORK_DIR}/runtime-android-${HEXAGON_VERSION}"
  tar_path="$(find_hexagon_tar)"
  if [[ -x "${dest}/bin/refft-hexagon" && "${FORCE}" -eq 0 ]]; then
    info "cached runtime: ${dest}"
    printf '%s\n' "${dest}"
    return
  fi
  log "extract ${tar_path} -> ${dest}"
  rm -rf "${dest}"
  mkdir -p "${dest}"
  tar -xJf "${tar_path}" -C "${dest}" --strip-components=1
  [[ -x "${dest}/bin/refft-hexagon" ]] || die "asset has no bin/refft-hexagon"
  if [[ ! -f "${dest}/lib/${HEXAGON_SO_NAME}" ]]; then
    # Some android packs ship skel + host .so under slightly different names.
    local found
    found="$(find "${dest}/lib" -maxdepth 1 -name 'librefft_hexagon*.so' | head -n 1 || true)"
    [[ -n "${found}" ]] || die "asset has no librefft_hexagon*.so under lib/"
    HEXAGON_SO_NAME="$(basename "${found}")"
  fi
  printf '%s\n' "${dest}"
}

find_hexagon_tar() {
  local cached="${DOWNLOAD_DIR}/${REFFT_HEXAGON_ASSET}"
  if [[ -f "${cached}" && "${FORCE}" -eq 0 ]]; then
    printf '%s\n' "${cached}"
    return
  fi
  download_artifact "${REFFT_HEXAGON_ASSET}"
  local found
  found="$(find "${DOWNLOAD_DIR}" -name "${REFFT_HEXAGON_ASSET}" -type f | head -n 1)"
  [[ -n "${found}" ]] || die "hexagon tarball not in ${DOWNLOAD_DIR} after download"
  if [[ "${found}" != "${cached}" ]]; then
    cp -f "${found}" "${cached}"
  fi
  printf '%s\n' "${cached}"
}

# --------------------------------------------------------------- 3. push --
push_runtime() {
  local runtime_dir="$1"
  require_device
  log "push runtime -> ${DEVICE_ROOT} (sm8850 adb)"
  dev_mkdir "${DEVICE_ROOT}/bin" "${DEVICE_ROOT}/lib" "${DEVICE_ROOT}/logs"
  # Never overwrite a running binary (ETXTBSY). Stage then replace.
  dev_push "${runtime_dir}/bin/refft-hexagon" "${DEVICE_ROOT}/bin/refft-hexagon.new"
  dev_push "${runtime_dir}/lib/${HEXAGON_SO_NAME}" \
    "${DEVICE_ROOT}/lib/${HEXAGON_SO_NAME}.new"
  local skel_src="${runtime_dir}/lib/${SKEL_BASENAME}"
  if [[ ! -f "${skel_src}" ]]; then
    skel_src="${runtime_dir}/lib/${HEXAGON_SO_NAME}"
  fi
  dev_push "${skel_src}" "${DEVICE_ROOT}/lib/${SKEL_BASENAME}.new"
  if [[ -f "${runtime_dir}/lib/libc++_shared.so" ]]; then
    dev_push "${runtime_dir}/lib/libc++_shared.so" \
      "${DEVICE_ROOT}/lib/libc++_shared.so"
  fi
  dev_shell "mv -f ${DEVICE_ROOT}/bin/refft-hexagon.new ${DEVICE_ROOT}/bin/refft-hexagon && mv -f ${DEVICE_ROOT}/lib/${HEXAGON_SO_NAME}.new ${DEVICE_ROOT}/lib/${HEXAGON_SO_NAME} && mv -f ${DEVICE_ROOT}/lib/${SKEL_BASENAME}.new ${DEVICE_ROOT}/lib/${SKEL_BASENAME} && chmod 755 ${DEVICE_ROOT}/bin/refft-hexagon ${DEVICE_ROOT}/lib/${HEXAGON_SO_NAME} ${DEVICE_ROOT}/lib/${SKEL_BASENAME}"
}

smoke() {
  log "smoke"
  info "soc=$(dev_shell getprop ro.soc.model 2>/dev/null | tr -d '\r')"
  info "model=$(dev_shell getprop ro.product.model 2>/dev/null | tr -d '\r')"
  PYTHON_BIN="${VENV_DIR}/bin/python"
  "${PYTHON_BIN}" -c "from importlib.metadata import version; import lfm2_5_vl_3b; print('refft', version('refft')); print('lfm2_5_vl_3b', lfm2_5_vl_3b.__file__)"
}

main() {
  log "lfm2_5_vl_3b hexagon install  run=${REFFT_GH_RUN}  ver=${REFFT_VERSION}"
  info "venv=${VENV_DIR}"
  info "board=sm8850  arch=${HEXAGON_VERSION}  stage=${DEVICE_ROOT}"
  if [[ "${SKIP_PYTHON}" -eq 0 ]]; then
    install_python
  else
    ensure_venv
  fi
  if [[ "${SKIP_RUNTIME}" -eq 0 ]]; then
    local runtime_dir
    runtime_dir="$(extract_hexagon_pkg)"
    push_runtime "${runtime_dir}"
  fi
  smoke
  log "install complete"
  info "export:  scripts/export_sm8850.sh --push"
  info "cli:     scripts/cli_sm8850.sh --prompt 'Who are you?'"
  info "perf:    scripts/perf_sm8850.sh"
  info "serve:   scripts/serve_sm8850.sh start"
  info "debug:   scripts/debug_sm8850.sh vm start"
}

main "$@"
