#!/usr/bin/env bash
# =============================================================================
#  SmolVLM2-500M-Video-Instruct — on-device `refft-hexagon serve --model <RFTB>` (SM8850 / adb)
#
#  Usage:
#      scripts/serve_sm8850.sh start
#      scripts/serve_sm8850.sh stop
#      scripts/serve_sm8850.sh restart
#      scripts/serve_sm8850.sh status
#      scripts/serve_sm8850.sh logs
# =============================================================================
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env_sm8850.sh
source "${SCRIPTS_DIR}/env_sm8850.sh"

CMD="${1:-status}"
shift || true

while [[ $# -gt 0 ]]; do
  case "$1" in
    --serial) ANDROID_SERIAL="$2"; shift 2 ;;
    --port)   SERVE_PORT="$2"; shift 2 ;;
    -h|--help)  sed -n '2,14p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac
done

stop_serve() {
  stop_our_hexagon
}

start_serve() {
  require_runtime
  require_model
  stop_our_hexagon
  log "start refft-hexagon serve --model ${DEVICE_MODEL} :${SERVE_PORT}"
  dev_shell "mkdir -p ${DEVICE_ROOT}/logs"
  local starter="${WORK_DIR}/start_serve_sm8850.sh"
  cat > "${starter}" <<EOS
#!/system/bin/sh
cd ${DEVICE_ROOT} || exit 2
cp -f lib/${HEXAGON_SO_NAME} lib/${SKEL_BASENAME}
chmod 755 bin/refft-hexagon lib/${HEXAGON_SO_NAME} lib/${SKEL_BASENAME}
: > logs/serve.log
export LD_LIBRARY_PATH=${DEVICE_ROOT}/lib
export ADSP_LIBRARY_PATH=/:${DEVICE_ROOT}/lib
export DSP_LIBRARY_PATH=${DEVICE_ROOT}/lib
export REFFT_HEXAGON_ARCH_VERSION=${ARCH_VERSION}
export REFFT_HEXAGON_MODULE_PATH=/${SKEL_BASENAME}
export REFFT_HEXAGON_TEST_DEVICE_ID=0
${DEVICE_ROOT}/bin/refft-hexagon serve --model ${DEVICE_MODEL} --port ${SERVE_PORT} >>logs/serve.log 2>&1
EOS
  dev_push "${starter}" "${DEVICE_ROOT}/start_serve.sh"
  adb_cmd shell "chmod 755 ${DEVICE_ROOT}/start_serve.sh"
  timeout 8 adb_cmd shell "sh -c 'nohup ${DEVICE_ROOT}/start_serve.sh >/dev/null 2>&1 & echo started'" || true
  dev_shell "sh -c 'ps -A | grep refft-hexagon | grep -v grep || true'"
  dev_shell "sh -c 'tail -n 20 ${DEVICE_ROOT}/logs/serve.log || true'"
}

status_serve() {
  require_device
  log "serve status sm8850 :${SERVE_PORT}  model=${DEVICE_MODEL}"
  dev_shell "sh -c 'ps -A | grep refft-hexagon | grep -v grep || true'"
}

logs_serve() {
  require_device
  dev_shell "tail -n 80 ${DEVICE_ROOT}/logs/serve.log"
}

case "${CMD}" in
  start)   start_serve ;;
  stop)    stop_serve ;;
  restart) stop_serve; start_serve ;;
  status)  status_serve ;;
  logs)    logs_serve ;;
  -h|--help) sed -n '2,14p' "${BASH_SOURCE[0]}" ;;
  *) die "usage: scripts/serve_sm8850.sh {start|stop|restart|status|logs}" ;;
esac
