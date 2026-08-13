#!/usr/bin/env bash
# =============================================================================
#  Qwen3-4B on refft-hexagon -- install
#
#  Local uv env + the ubuntu-aarch64 runtime on the IQ-9075 board:
#
#    1. uv venv under this hardware package (hexagon/.venv)
#    2. install the pinned refft Python wheel from the GitHub Actions run
#    3. download refft-hexagon ubuntu-aarch64-v73
#    4. push bin + skel to the board and start `refft-hexagon vm`
#
#  Usage:
#      scripts/install.sh
#      scripts/install.sh --gh-run 31664968368
#      scripts/install.sh --skip-python
#      scripts/install.sh --skip-runtime
#      scripts/install.sh --force
# =============================================================================
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "${SCRIPTS_DIR}/env.sh"

SKIP_PYTHON=0
SKIP_RUNTIME=0
FORCE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gh-run)       REFFT_GH_RUN="$2"; shift 2 ;;
    --ssh-host)     SSH_HOST="$2"; shift 2 ;;
    --skip-python)  SKIP_PYTHON=1; shift ;;
    --skip-runtime) SKIP_RUNTIME=1; shift ;;
    --force)        FORCE=1; shift ;;
    -h|--help)      sed -n '2,22p' "${BASH_SOURCE[0]}"; exit 0 ;;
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
  log "install refft from ${wheel}"
  "${UV_BIN}" pip install --python "${PYTHON_BIN}" --reinstall-package refft \
    "${wheel}" "numpy>=1.21" "tokenizers>=0.13"
  "${PYTHON_BIN}" - <<'PY'
from importlib.metadata import version
import refft, refft.visa, refft.client
print(f"refft {version('refft')}  {refft.__file__}")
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
  dest="${WORK_DIR}/runtime-linux-${HEXAGON_VERSION}"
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
  [[ -f "${dest}/lib/librefft_hexagon_v73.so" ]] \
    || die "asset has no lib/librefft_hexagon_v73.so"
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

# ------------------------------------------------------- 3. push + start vm --
push_and_start_vm() {
  local runtime_dir="$1"
  require_device
  log "push runtime -> ${SSH_HOST}:${DEVICE_ROOT}"
  dev_mkdir "${DEVICE_ROOT}/bin" "${DEVICE_ROOT}/lib" "${DEVICE_ROOT}/logs"
  # Never scp onto a running binary (ETXTBSY). Stage then replace.
  dev_push "${runtime_dir}/bin/refft-hexagon" "${DEVICE_ROOT}/bin/refft-hexagon.new"
  dev_push "${runtime_dir}/lib/librefft_hexagon_v73.so" \
    "${DEVICE_ROOT}/lib/librefft_hexagon_v73.so.new"
  dev_shell "mv -f ${DEVICE_ROOT}/bin/refft-hexagon.new ${DEVICE_ROOT}/bin/refft-hexagon && mv -f ${DEVICE_ROOT}/lib/librefft_hexagon_v73.so.new ${DEVICE_ROOT}/lib/librefft_hexagon_v73.so"

  log "install skel ${SKEL_BASENAME} and start refft-hexagon vm :${VM_PORT}"
  # Unique basename + install under / and the ADSP dirs. FastRPC cannot load
  # a skel from /tmp; MODULE_PATH=/basename is the working IQ-9075 pattern.
  dev_shell "bash -s" <<EOS
set -euo pipefail
STAGE='${DEVICE_ROOT}'
SKEL='${SKEL_BASENAME}'
PKG_LIB='${PKG_LIB_DIR}'
chmod 755 "\${STAGE}/bin/refft-hexagon" "\${STAGE}/lib/librefft_hexagon_v73.so"
cp -f "\${STAGE}/lib/librefft_hexagon_v73.so" "\${STAGE}/lib/\${SKEL}"
cp -f "\${STAGE}/lib/librefft_hexagon_v73.so" "\${STAGE}/lib/librefft_hexagon_skel_v73.so"
for dest in \
  /\${SKEL} \
  /librefft_hexagon_skel_v73.so \
  /usr/lib/rfsa/adsp/\${SKEL} \
  /usr/lib/dsp/cdsp/\${SKEL} \
  /usr/lib/dsp/cdsp1/\${SKEL} \
  /usr/lib/rfsa/adsp/librefft_hexagon_skel_v73.so \
  /usr/lib/dsp/cdsp/librefft_hexagon_skel_v73.so
do
  ddir=\$(dirname "\$dest")
  if [[ "\$dest" == /\${SKEL} || "\$dest" == /librefft_hexagon_skel_v73.so || -d "\$ddir" ]]; then
    sudo -n install -m 755 "\${STAGE}/lib/librefft_hexagon_v73.so" "\$dest" || true
  fi
done
sudo -n chmod 666 /dev/fastrpc-cdsp /dev/fastrpc-cdsp-secure \
  /dev/fastrpc-cdsp1 /dev/fastrpc-cdsp1-secure 2>/dev/null || true
# Restart only our VM; leave cdsprpcd and any product cli alone.
for p in \$(ps -eo pid=,args= | awk '/refft-hexagon[ ]vm/ && !/awk/ {print \$1}'); do
  echo "[prep] stop refft-hexagon vm pid=\$p"
  kill "\$p" 2>/dev/null || sudo -n kill "\$p" 2>/dev/null || true
done
sleep 1
for p in \$(ps -eo pid=,args= | awk '/refft-hexagon[ ]vm/ && !/awk/ {print \$1}'); do
  kill -9 "\$p" 2>/dev/null || sudo -n kill -9 "\$p" 2>/dev/null || true
done
: > "\${STAGE}/logs/vm.log"
cd "\${STAGE}"
nohup env \\
  LD_LIBRARY_PATH="\${STAGE}/lib:\${PKG_LIB}:\${LD_LIBRARY_PATH:-}" \\
  ADSP_LIBRARY_PATH="/:\${STAGE}/lib:/usr/lib/rfsa/adsp:/usr/lib/dsp/cdsp:/usr/lib/dsp/cdsp1" \\
  DSP_LIBRARY_PATH="\${STAGE}/lib:/usr/lib/dsp/cdsp:/usr/lib/rfsa/adsp" \\
  CDSP_LIBRARY_PATH="\${STAGE}/lib:/usr/lib/dsp/cdsp:/usr/lib/rfsa/adsp" \\
  REFFT_HEXAGON_ARCH_VERSION=73 \\
  REFFT_HEXAGON_MODULE_PATH=/\${SKEL} \\
  REFFT_HEXAGON_TEST_DEVICE_ID=0 \\
  "\${STAGE}/bin/refft-hexagon" vm --runtime=htp ${VM_PORT} \\
  >"\${STAGE}/logs/vm.log" 2>&1 < /dev/null &
echo "started pid=\$!"
sleep 2
ps -eo pid=,args= | awk '/refft-hexagon[ ]vm/ && !/awk/'
ss -lntp 2>/dev/null | grep ${VM_PORT} || true
head -20 "\${STAGE}/logs/vm.log"
EOS
}

smoke() {
  log "smoke"
  info "soc=$(dev_shell 'cat /sys/devices/soc0/machine 2>/dev/null || echo unknown' | tr -d '\r')"
  info "host=$(dev_shell hostname | tr -d '\r')"
  PYTHON_BIN="${VENV_DIR}/bin/python"
  require_vm
  info "vm listening on ${VM_HOST}:${VM_PORT}"
  "${PYTHON_BIN}" -c "from importlib.metadata import version; print('refft', version('refft'))"
}

main() {
  log "qwen3_4b hexagon install  run=${REFFT_GH_RUN}  ver=${REFFT_VERSION}"
  info "venv=${VENV_DIR}"
  info "ssh=${SSH_HOST}  vm=${VM_HOST}:${VM_PORT}  stage=${DEVICE_ROOT}"
  if [[ "${SKIP_PYTHON}" -eq 0 ]]; then
    install_python
  else
    ensure_venv
  fi
  if [[ "${SKIP_RUNTIME}" -eq 0 ]]; then
    local runtime_dir
    runtime_dir="$(extract_hexagon_pkg)"
    push_and_start_vm "${runtime_dir}"
  fi
  smoke
  log "install complete"
  info "run a prompt:  scripts/run_cli.sh --prompt 'Who are you?'"
  info "run a sweep:   scripts/run_perf.sh"
}

main "$@"
