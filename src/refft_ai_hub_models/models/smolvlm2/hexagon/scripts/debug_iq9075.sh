#!/usr/bin/env bash
# =============================================================================
#  SmolVLM2-500M-Video-Instruct debug — IQ-9075 (ssh, Hexagon v73)
#
#      scripts/debug_iq9075.sh vm start|stop|restart|status|logs
#      scripts/debug_iq9075.sh cli --prompt "Who are you?"
#      scripts/debug_iq9075.sh prefill --only rmsnorm,rope
# =============================================================================
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HARDWARE_ROOT="$(cd "${SCRIPTS_DIR}/.." && pwd)"

# Shared host/python/model only. Do not use env.sh device helpers (those are adb).
UV_BIN="${UV_BIN:-$(command -v uv || true)}"
UV_PYTHON="${UV_PYTHON:-3.10}"
VENV_DIR="${VENV_DIR:-${HARDWARE_ROOT}/.venv}"
PYTHON_BIN="${PYTHON_BIN:-${VENV_DIR}/bin/python}"
QUANT_DIR="${QUANT_DIR:-/workspace/research/tmp/SmolVLM2-500M-Video-Instruct.refft_aimet_pcq_w4w8_dynamic}"
LAYERS="${LAYERS:-32}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-16}"
PROMPT="${PROMPT:-Who are you?}"

SSH_HOST="${SSH_HOST:-ubuntu@10.10.0.151}"
SSH_BIN="${SSH_BIN:-ssh}"
SSH_OPTS="${SSH_OPTS:--o StrictHostKeyChecking=accept-new -o ConnectTimeout=15}"
SSH_PASSWORD="${SSH_PASSWORD:-${REFFT_SSH_PASSWORD:-}}"

HEXAGON_SO_NAME=librefft_hexagon_v73.so
SKEL_BASENAME=librefft_hexagon_v73_qwen.so
ARCH_VERSION=73
PKG_LIB_DIR="${PKG_LIB_DIR:-/workspace/refinefuture-ai/pkg-root/usr/lib/aarch64-linux-gnu}"
EXTRA_ADSP_PATHS="${EXTRA_ADSP_PATHS:-/usr/lib/rfsa/adsp:/usr/lib/dsp/cdsp:/usr/lib/dsp/cdsp1}"
DEVICE_ROOT=/tmp/refft_hexagon_smolvlm2
DEVICE_VM_PORT=5604
VM_PORT=5604
VM_HOST=10.10.0.151

log()  { printf '\033[1;36m==>\033[0m %s\n' "$*" >&2; }
info() { printf '    %s\n' "$*" >&2; }
die()  { printf '\033[1;31merror:\033[0m %s\n' "$*" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }

ssh_cmd() {
  if have sshpass && [[ -n "${SSH_PASSWORD}" ]]; then
    # shellcheck disable=SC2086
    sshpass -p "${SSH_PASSWORD}" ${SSH_BIN} ${SSH_OPTS} "${SSH_HOST}" "$@"
  else
    # shellcheck disable=SC2086
    ${SSH_BIN} -o BatchMode=yes ${SSH_OPTS} "${SSH_HOST}" "$@"
  fi
}

require_device() {
  [[ -n "${SSH_HOST}" ]] || die "needs SSH_HOST=user@host"
  ssh_cmd true >/dev/null 2>&1 || die "cannot ssh to ${SSH_HOST}"
}

require_runtime() {
  require_device
  ssh_cmd "test -x ${DEVICE_ROOT}/bin/refft-hexagon" \
    || die "runtime missing on ${SSH_HOST}:${DEVICE_ROOT}"
}

ensure_venv() {
  [[ -n "${UV_BIN}" && -x "${UV_BIN}" ]] || die "uv not found; install uv or set UV_BIN"
  if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    die "venv missing at ${VENV_DIR}; run scripts/install_iq9075.sh"
  fi
  PYTHON_BIN="${VENV_DIR}/bin/python"
}

require_vm() {
  "${PYTHON_BIN:-python3}" - <<PY
import socket, sys
try:
    s = socket.create_connection(("${VM_HOST}", int("${VM_PORT}")), 5)
    s.close()
except OSError as e:
    print(f"refft-hexagon vm not reachable at ${VM_HOST}:${VM_PORT}: {e}", file=sys.stderr)
    sys.exit(2)
PY
}

stop_our_hexagon() {
  require_device
  ssh_cmd "bash -s" <<EOS
set +e
STAGE='${DEVICE_ROOT}'
ps -eo pid=,args= | awk -v s="\$STAGE" '
  /refft-hexagon/ && !/awk/ && (\$0 ~ s || \$0 ~ /refft-hexagon[ ]vm/) {print \$1}
' | while read -r p; do
  echo "[debug] stop refft-hexagon pid=\$p"
  kill "\$p" 2>/dev/null || sudo -n kill "\$p" 2>/dev/null
done
sleep 1
ps -eo pid=,args= | awk -v s="\$STAGE" '
  /refft-hexagon/ && !/awk/ && (\$0 ~ s || \$0 ~ /refft-hexagon[ ]vm/) {print \$1}
' | while read -r p; do
  kill -9 "\$p" 2>/dev/null || sudo -n kill -9 "\$p" 2>/dev/null
done
true
EOS
}

SUB="${1:-}"
shift || true

vm_stop() {
  require_device
  log "stop refft-hexagon vm on iq9075 ${SSH_HOST}"
  ssh_cmd "bash -s" <<'EOS'
set +e
for p in $(ps -eo pid=,args= | awk '/refft-hexagon[ ]vm/ && !/awk/ {print $1}'); do
  echo "[debug] stop vm pid=$p"
  kill "$p" 2>/dev/null || sudo -n kill "$p" 2>/dev/null || true
done
sleep 1
for p in $(ps -eo pid=,args= | awk '/refft-hexagon[ ]vm/ && !/awk/ {print $1}'); do
  kill -9 "$p" 2>/dev/null || sudo -n kill -9 "$p" 2>/dev/null || true
done
true
EOS
}

vm_start() {
  require_runtime
  stop_our_hexagon
  log "start refft-hexagon vm on iq9075  ${VM_HOST}:${VM_PORT}"
  ssh_cmd "bash -s" <<EOS
set -euo pipefail
STAGE='${DEVICE_ROOT}'
SKEL='${SKEL_BASENAME}'
SO='${HEXAGON_SO_NAME}'
PKG_LIB='${PKG_LIB_DIR}'
PORT='${DEVICE_VM_PORT}'
[[ -x "\${STAGE}/bin/refft-hexagon" ]] || exit 2
chmod 755 "\${STAGE}/bin/refft-hexagon" "\${STAGE}/lib/\${SO}"
cp -f "\${STAGE}/lib/\${SO}" "\${STAGE}/lib/\${SKEL}"
for dest in /\${SKEL} /usr/lib/rfsa/adsp/\${SKEL} /usr/lib/dsp/cdsp/\${SKEL}; do
  ddir=\$(dirname "\$dest")
  if [[ "\$dest" == /\${SKEL} || -d "\$ddir" ]]; then
    sudo -n install -m 755 "\${STAGE}/lib/\${SO}" "\$dest" || true
  fi
done
mkdir -p "\${STAGE}/logs"
: > "\${STAGE}/logs/vm.log"
cd "\${STAGE}"
nohup env \\
  LD_LIBRARY_PATH="\${STAGE}/lib:\${PKG_LIB}:\${LD_LIBRARY_PATH:-}" \\
  ADSP_LIBRARY_PATH="/:\${STAGE}/lib:${EXTRA_ADSP_PATHS}" \\
  DSP_LIBRARY_PATH="\${STAGE}/lib:${EXTRA_ADSP_PATHS}" \\
  REFFT_HEXAGON_ARCH_VERSION=${ARCH_VERSION} \\
  REFFT_HEXAGON_MODULE_PATH=/\${SKEL} \\
  REFFT_HEXAGON_TEST_DEVICE_ID=0 \\
  REFFT_VISA_KEEP_PREFILL_MAPS=1 \\
  "\${STAGE}/bin/refft-hexagon" vm --runtime=htp \${PORT} \\
  >"\${STAGE}/logs/vm.log" 2>&1 < /dev/null &
echo "started pid=\$!"
sleep 2
ps -eo pid=,args= | awk '/refft-hexagon[ ]vm/ && !/awk/'
ss -lntp 2>/dev/null | grep \${PORT} || true
head -20 "\${STAGE}/logs/vm.log"
EOS
}

debug_cli() {
  ensure_venv
  require_vm
  [[ -d "${QUANT_DIR}" ]] || die "weight repo missing: ${QUANT_DIR}"
  [[ -f "${QUANT_DIR}/model.safetensors" ]] || die "model.safetensors missing under ${QUANT_DIR}"
  local extra=() prompt="${PROMPT}" new="${MAX_NEW_TOKENS}"
  while [[ $# -gt 0 ]]; do
    case "$1" in
      -p|--prompt)         prompt="$2"; shift 2 ;;
      -n|--max-new-tokens) new="$2"; shift 2 ;;
      *) extra+=("$1"); shift ;;
    esac
  done
  export PYTHONPATH="${HARDWARE_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
  export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
  export TOKENIZERS_PARALLELISM=false
  log "iq9075  python -m smolvlm2.cli → ${VM_HOST}:${VM_PORT}"
  info "repo=${QUANT_DIR}  layers=${LAYERS}  (safetensors, not RFTB)"
  exec "${PYTHON_BIN}" -m smolvlm2.cli \
    --host "${VM_HOST}" --port "${VM_PORT}" \
    --repo "${QUANT_DIR}" --layers "${LAYERS}" \
    --new_tokens "${new}" --prompt "${prompt}" \
    "${extra[@]}"
}

case "${SUB}" in
  vm)
    action="${1:-status}"; shift || true
    case "${action}" in
      start)   vm_start ;;
      stop)    vm_stop ;;
      restart) vm_stop; vm_start ;;
      status)
        require_device
        ssh_cmd "ps -eo pid=,args= | awk '/refft-hexagon[ ]vm/ && !/awk/'; ss -lntp 2>/dev/null | grep ${DEVICE_VM_PORT} || true"
        ;;
      logs)
        require_device
        ssh_cmd "tail -n 80 ${DEVICE_ROOT}/logs/vm.log"
        ;;
      *) die "usage: scripts/debug_iq9075.sh vm {start|stop|restart|status|logs}" ;;
    esac
    ;;
  cli)     debug_cli "$@" ;;
  prefill)
    ensure_venv
    require_vm
    exec "${PYTHON_BIN}" "${SCRIPTS_DIR}/prefill_ops.py" \
      --host "${VM_HOST}" --port "${VM_PORT}" "$@"
    ;;
  -h|--help|"") sed -n '2,11p' "${BASH_SOURCE[0]}" ;;
  *) die "usage: scripts/debug_iq9075.sh {vm|cli|prefill} ..." ;;
esac
