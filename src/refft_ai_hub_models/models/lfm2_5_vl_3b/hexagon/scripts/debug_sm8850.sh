#!/usr/bin/env bash
# =============================================================================
#  LFM2.5-VL-3B debug — SM8850 (adb, Hexagon v81)
#
#      scripts/debug_sm8850.sh vm start|stop|restart|status|logs
#      scripts/debug_sm8850.sh cli --prompt "Who are you?"
#      scripts/debug_sm8850.sh prefill --only rmsnorm,rope
# =============================================================================
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env_sm8850.sh
source "${SCRIPTS_DIR}/env_sm8850.sh"

SUB="${1:-}"
shift || true

vm_stop() {
  require_device
  log "stop refft-hexagon vm on sm8850"
  dev_shell "sh -c 'for p in \$(ps -A 2>/dev/null | grep refft-hexagon | grep vm | grep -v grep | awk \"{print \\\$2}\"); do kill \$p 2>/dev/null; done; true'"
  adb_cmd forward --remove "tcp:${VM_PORT}" >/dev/null 2>&1 || true
}

vm_start() {
  require_runtime
  stop_our_hexagon
  log "start refft-hexagon vm on sm8850  device:${DEVICE_VM_PORT}  host:${VM_HOST}:${VM_PORT}"
  dev_shell "mkdir -p ${DEVICE_ROOT}/logs"
  local starter="${WORK_DIR}/start_vm_sm8850.sh"
  cat > "${starter}" <<EOS
#!/system/bin/sh
cd ${DEVICE_ROOT} || exit 2
cp -f lib/${HEXAGON_SO_NAME} lib/${SKEL_BASENAME}
chmod 755 bin/refft-hexagon lib/${HEXAGON_SO_NAME} lib/${SKEL_BASENAME}
: > logs/vm.log
export LD_LIBRARY_PATH=${DEVICE_ROOT}/lib
export ADSP_LIBRARY_PATH=/:${DEVICE_ROOT}/lib
export DSP_LIBRARY_PATH=${DEVICE_ROOT}/lib
export REFFT_HEXAGON_ARCH_VERSION=${ARCH_VERSION}
export REFFT_HEXAGON_MODULE_PATH=/${SKEL_BASENAME}
export REFFT_HEXAGON_TEST_DEVICE_ID=0
export REFFT_VISA_KEEP_PREFILL_MAPS=1
${DEVICE_ROOT}/bin/refft-hexagon vm --runtime=htp ${DEVICE_VM_PORT} >>logs/vm.log 2>&1
EOS
  dev_push "${starter}" "${DEVICE_ROOT}/start_vm.sh"
  adb_cmd shell "chmod 755 ${DEVICE_ROOT}/start_vm.sh"
  timeout 8 "${ADB}" ${ANDROID_SERIAL:+-s "${ANDROID_SERIAL}"} shell "sh -c 'nohup ${DEVICE_ROOT}/start_vm.sh >/dev/null 2>&1 & echo started'" || true
  log "adb forward tcp:${VM_PORT} → device :${DEVICE_VM_PORT}"
  adb_cmd forward --remove "tcp:${VM_PORT}" >/dev/null 2>&1 || true
  adb_cmd forward "tcp:${VM_PORT}" "tcp:${DEVICE_VM_PORT}"
  dev_shell "sh -c 'ps -A | grep refft-hexagon | grep -v grep || true'"
  dev_shell "sh -c 'tail -n 20 ${DEVICE_ROOT}/logs/vm.log || true'"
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
      --image)             extra+=("--image" "$2"); shift 2 ;;
      --fp-repo|--fp_repo) extra+=("--fp_repo" "$2"); shift 2 ;;
      *) extra+=("$1"); shift ;;
    esac
  done
  export PYTHONPATH="${HARDWARE_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
  export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
  export TOKENIZERS_PARALLELISM=false
  log "sm8850  python -m lfm2_5_vl_3b.cli → ${VM_HOST}:${VM_PORT}"
  info "repo=${QUANT_DIR}  layers=${LAYERS}  (safetensors, not RFTB)"
  exec "${PYTHON_BIN}" -m lfm2_5_vl_3b.cli \
    --host "${VM_HOST}" --port "${VM_PORT}" \
    --repo "${QUANT_DIR}" --fp_repo "${FP_REPO}" --layers "${LAYERS}" \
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
        dev_shell "sh -c 'ps -A | grep refft-hexagon | grep -v grep || true'"
        ;;
      logs)
        require_device
        dev_shell "tail -n 80 ${DEVICE_ROOT}/logs/vm.log"
        ;;
      *) die "usage: scripts/debug_sm8850.sh vm {start|stop|restart|status|logs}" ;;
    esac
    ;;
  cli)     debug_cli "$@" ;;
  prefill) exec "${SCRIPTS_DIR}/prefill.sh" "$@" ;;
  -h|--help|"") sed -n '2,11p' "${BASH_SOURCE[0]}" ;;
  *) die "usage: scripts/debug_sm8850.sh {vm|cli|prefill} ..." ;;
esac
