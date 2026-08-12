#!/usr/bin/env bash
# =============================================================================
#  LFM2.5-8B-A1B -- check device pack + optional push of product binary
#
#  Weights are assumed already on the board (export_lfm25_serving_bundle).
#
#  Usage:
#      scripts/install.sh
#      HOST_PRODUCT_DIR=/path/to/out/refft_hexagon_ubuntu_arm64 \
#        scripts/install.sh --push-runtime
# =============================================================================
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "${SCRIPTS_DIR}/env.sh"

PUSH_RUNTIME=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --push-runtime) PUSH_RUNTIME=1; shift ;;
    --ssh-host)     SSH_HOST="$2"; shift 2 ;;
    --model)        DEVICE_MODEL_DIR="$2"; shift 2 ;;
    -h|--help)      sed -n '2,14p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac
done

require_device
prepare_device_for_product "2"

log "check serving pack ${DEVICE_MODEL_DIR}"
dev_shell "test -f ${DEVICE_MODEL_DIR}/serving_manifest.json \
  && test -f ${DEVICE_MODEL_DIR}/metadata.json" \
  || die "missing pack ${DEVICE_MODEL_DIR} (export via tasks/refft-hexagon/serving/export_lfm25_serving_bundle.sh)"

# Program inventory (large programs under test).
dev_shell "python3 - <<'PY'
import json
from pathlib import Path
root = Path('${DEVICE_MODEL_DIR}')
m = json.load(open(root / 'metadata.json'))
print('package', m.get('model'), 'profiles', list(m.get('device_world_profiles', {})))
for w, prof in m.get('device_world_profiles', {}).items():
    ids = [p.get('id') for p in prof.get('programs', [])]
    print(f'  world{w} programs: {ids}')
PY"

if [[ "${PUSH_RUNTIME}" == "1" ]]; then
  [[ -n "${HOST_PRODUCT_DIR}" ]] || die "HOST_PRODUCT_DIR required for --push-runtime"
  [[ -x "${HOST_PRODUCT_DIR}/refft-hexagon" ]] || die "missing ${HOST_PRODUCT_DIR}/refft-hexagon"
  log "push product runtime → ${SSH_HOST}:${DEVICE_ROOT}"
  dev_shell "mkdir -p ${DEVICE_ROOT}"
  scp_cmd -q \
    "${HOST_PRODUCT_DIR}/refft-hexagon" \
    "${HOST_PRODUCT_DIR}/librefft_hexagon_v73.so" \
    "${SSH_HOST}:${DEVICE_ROOT}/"
  dev_shell "bash -s" <<EOS
set -euo pipefail
chmod +x '${DEVICE_ROOT}/refft-hexagon'
so='${DEVICE_ROOT}/librefft_hexagon_v73.so'
for d in /usr/lib/rfsa/adsp /usr/lib/dsp/cdsp /usr/lib/dsp/cdsp1; do
  sudo -n install -m 0755 "\$so" "\$d/librefft_hexagon_v73.so" 2>/dev/null || true
done
sudo -n chmod 666 /dev/fastrpc-cdsp /dev/fastrpc-cdsp-secure \
  /dev/fastrpc-cdsp1 /dev/fastrpc-cdsp1-secure 2>/dev/null || true
if [[ -x /tmp/set_max_performance.sh ]]; then
  sudo -n bash /tmp/set_max_performance.sh >/dev/null 2>&1 || true
fi
# dual cdsprpcd best-effort
if [[ -x /usr/sbin/cdsprpcd ]]; then
  pgrep -x cdsprpcd >/dev/null 2>&1 || sudo -n /usr/sbin/cdsprpcd >/dev/null 2>&1 &
  sudo -n /usr/sbin/cdsprpcd rootpd cdsp1 >/dev/null 2>&1 &
fi
'${DEVICE_ROOT}/refft-hexagon' version || true
EOS
fi

log "install check OK"
info "model=${DEVICE_MODEL_DIR}"
info "runtime=${DEVICE_ROOT}/refft-hexagon"
