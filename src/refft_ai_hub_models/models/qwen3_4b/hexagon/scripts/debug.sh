#!/usr/bin/env bash
# =============================================================================
#  Qwen3-4B — VISA debug path (`refft-hexagon vm` + host Python client)
#
#  Product cli / serve / perf do **not** use this. DSP is exclusive: starting
#  the VM stops our product serve, and vice versa.
#
#  Usage:
#      scripts/debug.sh vm start|stop|restart|status|logs
#      scripts/debug.sh cli --prompt "Who are you?"
#      scripts/debug.sh prefill --only rmsnorm,rope
# =============================================================================
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "${SCRIPTS_DIR}/env.sh"

SUB="${1:-}"
shift || true

vm_stop() {
  require_device
  log "stop refft-hexagon vm on ${SSH_HOST}"
  dev_shell "bash -s" <<'EOS'
set -euo pipefail
for p in $(ps -eo pid=,args= | awk '/refft-hexagon[ ]vm/ && !/awk/ {print $1}'); do
  echo "[debug] stop vm pid=$p"
  kill "$p" 2>/dev/null || sudo -n kill "$p" 2>/dev/null || true
done
sleep 1
for p in $(ps -eo pid=,args= | awk '/refft-hexagon[ ]vm/ && !/awk/ {print $1}'); do
  kill -9 "$p" 2>/dev/null || sudo -n kill -9 "$p" 2>/dev/null || true
done
EOS
}

vm_start() {
  require_runtime
  # Product serve holds the same DSP.
  stop_our_hexagon
  log "start refft-hexagon vm :${VM_PORT} (debug only)"
  dev_shell "bash -s" <<EOS
set -euo pipefail
STAGE='${DEVICE_ROOT}'
SKEL='${SKEL_BASENAME}'
PKG_LIB='${PKG_LIB_DIR}'
PORT='${VM_PORT}'
[[ -x "\${STAGE}/bin/refft-hexagon" ]] || exit 2
chmod 755 "\${STAGE}/bin/refft-hexagon" "\${STAGE}/lib/librefft_hexagon_v73.so"
if [[ "\${STAGE}/lib/librefft_hexagon_v73.so" != "\${STAGE}/lib/\${SKEL}" ]]; then
  cp -f "\${STAGE}/lib/librefft_hexagon_v73.so" "\${STAGE}/lib/\${SKEL}"
fi
for dest in /\${SKEL} /usr/lib/rfsa/adsp/\${SKEL} /usr/lib/dsp/cdsp/\${SKEL}; do
  ddir=\$(dirname "\$dest")
  if [[ "\$dest" == /\${SKEL} || -d "\$ddir" ]]; then
    sudo -n install -m 755 "\${STAGE}/lib/librefft_hexagon_v73.so" "\$dest" || true
  fi
done
mkdir -p "\${STAGE}/logs"
: > "\${STAGE}/logs/vm.log"
cd "\${STAGE}"
nohup env \\
  LD_LIBRARY_PATH="\${STAGE}/lib:\${PKG_LIB}:\${LD_LIBRARY_PATH:-}" \\
  ADSP_LIBRARY_PATH="/:\${STAGE}/lib:/usr/lib/rfsa/adsp:/usr/lib/dsp/cdsp:/usr/lib/dsp/cdsp1" \\
  DSP_LIBRARY_PATH="\${STAGE}/lib:/usr/lib/dsp/cdsp:/usr/lib/rfsa/adsp" \\
  REFFT_HEXAGON_ARCH_VERSION=73 \\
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
  local extra=() prompt="${PROMPT}" new="${MAX_NEW_TOKENS}"
  while [[ $# -gt 0 ]]; do
    case "$1" in
      -p|--prompt)         prompt="$2"; shift 2 ;;
      -n|--max-new-tokens) new="$2"; shift 2 ;;
      *) extra+=("$1"); shift ;;
    esac
  done
  export PYTHONPATH="${HARDWARE_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
  log "debug python -m qwen3_4b.cli → ${VM_HOST}:${VM_PORT}"
  exec "${PYTHON_BIN}" -m qwen3_4b.cli \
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
        dev_shell "ps -eo pid=,args= | awk '/refft-hexagon[ ]vm/ && !/awk/'; ss -lntp 2>/dev/null | grep ${VM_PORT} || true"
        ;;
      logs)    require_device; dev_shell "tail -n 80 ${DEVICE_ROOT}/logs/vm.log" ;;
      *) die "usage: scripts/debug.sh vm {start|stop|restart|status|logs}" ;;
    esac
    ;;
  cli)     debug_cli "$@" ;;
  prefill) exec "${SCRIPTS_DIR}/prefill.sh" "$@" ;;
  -h|--help|"") sed -n '2,16p' "${BASH_SOURCE[0]}" ;;
  *) die "usage: scripts/debug.sh {vm|cli|prefill} ..." ;;
esac
