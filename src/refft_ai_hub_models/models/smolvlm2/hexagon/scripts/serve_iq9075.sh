#!/usr/bin/env bash
# =============================================================================
#  SmolVLM2-500M-Video-Instruct — on-device `refft-hexagon serve --model <RFTB>` (IQ-9075 / ssh)
#
#  Usage:
#      scripts/serve_iq9075.sh start
#      scripts/serve_iq9075.sh stop
#      scripts/serve_iq9075.sh restart
#      scripts/serve_iq9075.sh status
#      scripts/serve_iq9075.sh logs
# =============================================================================
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env_iq9075.sh
source "${SCRIPTS_DIR}/env_iq9075.sh"

CMD="${1:-status}"
shift || true

while [[ $# -gt 0 ]]; do
  case "$1" in
    --ssh-host) SSH_HOST="$2"; shift 2 ;;
    --port)     SERVE_PORT="$2"; shift 2 ;;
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
  dev_shell "bash -s" <<EOS
set -euo pipefail
STAGE='${DEVICE_ROOT}'
MODEL='${DEVICE_MODEL}'
PORT='${SERVE_PORT}'
PKG_LIB='${PKG_LIB_DIR}'
SKEL='${SKEL_BASENAME}'
mkdir -p "\${STAGE}/logs"
: > "\${STAGE}/logs/serve.log"
cd "\${STAGE}"
nohup env \\
  LD_LIBRARY_PATH="\${STAGE}/lib:\${PKG_LIB}:\${LD_LIBRARY_PATH:-}" \\
  ADSP_LIBRARY_PATH="/:\${STAGE}/lib:/usr/lib/rfsa/adsp:/usr/lib/dsp/cdsp:/usr/lib/dsp/cdsp1" \\
  DSP_LIBRARY_PATH="\${STAGE}/lib:/usr/lib/dsp/cdsp:/usr/lib/rfsa/adsp" \\
  REFFT_HEXAGON_ARCH_VERSION=73 \\
  REFFT_HEXAGON_MODULE_PATH=/\${SKEL} \\
  REFFT_HEXAGON_TEST_DEVICE_ID=0 \\
  REFFT_HEXAGON_PHYSICAL_HTP_COUNT=1 \\
  REFFT_HEXAGON_DEVICE_WORLD=1 \\
  "\${STAGE}/bin/refft-hexagon" serve --model "\${MODEL}" --port \${PORT} \\
  >"\${STAGE}/logs/serve.log" 2>&1 < /dev/null &
echo "started pid=\$!"
sleep 2
ps -eo pid=,args= | awk '/refft-hexagon[ ]serve/ && !/awk/'
ss -lntp 2>/dev/null | grep \${PORT} || true
head -20 "\${STAGE}/logs/serve.log"
EOS
}

status_serve() {
  require_device
  log "serve status ${SSH_HOST} :${SERVE_PORT}  model=${DEVICE_MODEL}"
  dev_shell "ps -eo pid=,args= | awk '/refft-hexagon[ ]serve/ && !/awk/'; ss -lntp 2>/dev/null | grep ${SERVE_PORT} || true"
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
  *) die "usage: scripts/serve_iq9075.sh {start|stop|restart|status|logs}" ;;
esac
