#!/usr/bin/env bash
# =============================================================================
#  Qwen3-1.7B — on-device `refft-hexagon serve --model <RFTB>`
#
#  Usage:
#      scripts/serve.sh start
#      scripts/serve.sh stop
#      scripts/serve.sh restart
#      scripts/serve.sh status
#      scripts/serve.sh logs
# =============================================================================
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "${SCRIPTS_DIR}/env.sh"

CMD="${1:-status}"
shift || true

while [[ $# -gt 0 ]]; do
  case "$1" in
    --ssh-host) SSH_HOST="$2"; shift 2 ;;
    --port)     SERVE_PORT="$2"; shift 2 ;;
    -w|--world-size|--world_size) WORLD_SIZE="$2"; shift 2 ;;
    -h|--help)  sed -n '2,14p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac
done

stop_serve() {
  stop_our_hexagon
}

apply_world_paths "${WORLD_SIZE:-1}"

start_serve() {
  require_runtime
  require_model
  stop_our_hexagon
  prep_dual_htp "${WORLD_SIZE}"
  log "start refft-hexagon serve --model ${DEVICE_MODEL} world=${WORLD_SIZE} :${SERVE_PORT}"
  dev_shell "bash -s" <<EOS
set -euo pipefail
STAGE='${DEVICE_ROOT}'
MODEL='${DEVICE_MODEL}'
PORT='${SERVE_PORT}'
PKG_LIB='${PKG_LIB_DIR}'
SKEL='${SKEL_BASENAME}'
WORLD='${WORLD_SIZE}'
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
  REFFT_HEXAGON_PHYSICAL_HTP_COUNT=\${WORLD} \\
  REFFT_HEXAGON_DEVICE_WORLD=\${WORLD} \\
  "\${STAGE}/bin/refft-hexagon" serve --model "\${MODEL}" --world_size \${WORLD} --port \${PORT} \\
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
  *) die "usage: scripts/serve.sh {start|stop|restart|status|logs}" ;;
esac
