#!/usr/bin/env bash
# =============================================================================
#  qwen3_4b / hexagon — shared environment
#
#  Product path (cli / serve / perf):
#    on-device `refft-hexagon {cli|serve} --model <single-file .refft>`
#  Debug path (debug.sh only):
#    host `python -m qwen3_4b.cli` against `refft-hexagon vm`
#
#  Never export REFFT_* model knobs from these scripts.
# =============================================================================
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HARDWARE_ROOT="$(cd "${SCRIPTS_DIR}/.." && pwd)"
MODEL_ROOT="$(cd "${SCRIPTS_DIR}/../.." && pwd)"
PKG_DIR="${HARDWARE_ROOT}/qwen3_4b"

# ------------------------------------------------------------------ python --
UV_BIN="${UV_BIN:-$(command -v uv || true)}"
UV_PYTHON="${UV_PYTHON:-3.10}"
VENV_DIR="${VENV_DIR:-${HARDWARE_ROOT}/.venv}"
PYTHON_BIN="${PYTHON_BIN:-${VENV_DIR}/bin/python}"

# ---------------------------------------------------------- refft artifacts --
REFFT_REPO="${REFFT_REPO:-refinefuture-ai/refft}"
REFFT_GH_RUN="${REFFT_GH_RUN:-31679317150}"
REFFT_VERSION="${REFFT_VERSION:-0.6.5.dev682+g9833e0505}"
REFFT_WHEEL_NAME="${REFFT_WHEEL_NAME:-refft-${REFFT_VERSION}-py3-none-any.whl}"
REFFT_HEXAGON_ASSET="${REFFT_HEXAGON_ASSET:-refft-hexagon-${REFFT_VERSION}-ubuntu-aarch64-v73.tar.xz}"

# -------------------------------------------------------------------- model --
QUANT_DIR="${QUANT_DIR:-/workspace/research/tmp/qwen3_4b_instruct_2507_w4a16_pcq_safetensors}"
LAYERS="${LAYERS:-36}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-16}"
PROMPT="${PROMPT:-Who are you?}"
PREFILL_CS="${PREFILL_CS:-16,32,64,128}"
KV_TOKENS="${KV_TOKENS:-1024}"
PACKAGE_NAME_1="${PACKAGE_NAME_1:-Qwen3-4B-Instruct-2507-w4.refft}"
PACKAGE_NAME_2="${PACKAGE_NAME_2:-Qwen3-4B-Instruct-2507-w4-2htp.refft}"
PACKAGE_NAME="${PACKAGE_NAME:-${PACKAGE_NAME_1}}"

# -------------------------------------------------------------- device ssh --
TARGET_PLATFORM="${TARGET_PLATFORM:-linux}"
SSH_HOST="${SSH_HOST:-ubuntu@10.10.0.151}"
SSH_BIN="${SSH_BIN:-ssh}"
SSH_OPTS="${SSH_OPTS:--o StrictHostKeyChecking=accept-new -o ConnectTimeout=15}"
SSH_PASSWORD="${SSH_PASSWORD:-${REFFT_SSH_PASSWORD:-}}"

DEVICE_ROOT="${DEVICE_ROOT:-/tmp/refft_hexagon_qwen3_4b}"
HEXAGON_VERSION="${HEXAGON_VERSION:-v73}"
# Same basename as the refft-hexagon ubuntu-aarch64-v73 tarball
# (lib/librefft_hexagon_v73.so). Not a model-specific skel.
SKEL_BASENAME="${SKEL_BASENAME:-librefft_hexagon_v73.so}"
PKG_LIB_DIR="${PKG_LIB_DIR:-/workspace/refinefuture-ai/pkg-root/usr/lib/aarch64-linux-gnu}"
SERVE_PORT="${SERVE_PORT:-8080}"
WORLD_SIZE="${WORLD_SIZE:-1}"
# Debug-only VISA VM.
VM_PORT="${VM_PORT:-5599}"
VM_HOST="${VM_HOST:-10.10.0.151}"

# Cached WH-I4 pages (host or pulled from the board).
DEVICE_PAGES_DIR="${DEVICE_PAGES_DIR:-/tmp/refft_hexagon_ops_iq9075/visa/qwen3_bins/v6_L36_H2560_hd128_kv8_qwen3_4b_instruct_2507_w4a16_pcq_safetensors_t1782627194_wh_dual}"

# ---------------------------------------------------------------- host dirs --
WORK_DIR="${WORK_DIR:-${HARDWARE_ROOT}/.work}"
DOWNLOAD_DIR="${DOWNLOAD_DIR:-${WORK_DIR}/downloads}"
REPORT_DIR="${REPORT_DIR:-${HARDWARE_ROOT}/reports}"
PAGES_DIR="${PAGES_DIR:-${WORK_DIR}/pages}"
BUNDLE_DIR="${BUNDLE_DIR:-${WORK_DIR}/.bundle_${PACKAGE_NAME%.refft}}"
RFTB_LOCAL="${RFTB_LOCAL:-${WORK_DIR}/${PACKAGE_NAME}}"
DEVICE_MODEL="${DEVICE_MODEL:-${DEVICE_ROOT}/${PACKAGE_NAME}}"

# Point PACKAGE_NAME / RFTB / DEVICE_MODEL at the 1× or 2× file.
# 1× and 2× are separate RFTBs (do not mix). 1× has no collectives.
apply_world_paths() {
  local world="${1:-${WORLD_SIZE:-1}}"
  WORLD_SIZE="${world}"
  if [[ -z "${PACKAGE_NAME_SET:-}" ]]; then
    if [[ "${world}" == "2" ]]; then
      PACKAGE_NAME="${PACKAGE_NAME_2}"
    else
      PACKAGE_NAME="${PACKAGE_NAME_1}"
    fi
  fi
  BUNDLE_DIR="${WORK_DIR}/.bundle_${PACKAGE_NAME%.refft}"
  RFTB_LOCAL="${WORK_DIR}/${PACKAGE_NAME}"
  DEVICE_MODEL="${DEVICE_ROOT}/${PACKAGE_NAME}"
}

# ---------------------------------------------------------------- utilities --
log()  { printf '\033[1;36m==>\033[0m %s\n' "$*" >&2; }
info() { printf '    %s\n' "$*" >&2; }
warn() { printf '\033[1;33mwarning:\033[0m %s\n' "$*" >&2; }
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

scp_cmd() {
  if have sshpass && [[ -n "${SSH_PASSWORD}" ]]; then
    # shellcheck disable=SC2086
    sshpass -p "${SSH_PASSWORD}" scp ${SSH_OPTS} "$@"
  else
    # shellcheck disable=SC2086
    scp -o BatchMode=yes ${SSH_OPTS} "$@"
  fi
}

dev_shell() {
  [[ -n "${SSH_HOST}" ]] || die "needs SSH_HOST=user@host"
  ssh_cmd "$@"
}

dev_push() {
  local local_path="$1" remote_path="$2"
  scp_cmd -q "${local_path}" "${SSH_HOST}:${remote_path}"
}

dev_mkdir() {
  dev_shell "mkdir -p $*"
}

require_device() {
  [[ -n "${SSH_HOST}" ]] || die "needs SSH_HOST=user@host"
  dev_shell true >/dev/null 2>&1 || die "cannot ssh to ${SSH_HOST}"
}

require_uv() {
  [[ -n "${UV_BIN}" && -x "${UV_BIN}" ]] || die "uv not found; install uv or set UV_BIN"
}

ensure_venv() {
  require_uv
  if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    die "venv missing at ${VENV_DIR}; run scripts/install.sh"
  fi
  PYTHON_BIN="${VENV_DIR}/bin/python"
}

require_runtime() {
  require_device
  dev_shell "test -x ${DEVICE_ROOT}/bin/refft-hexagon" \
    || die "runtime missing on ${SSH_HOST}:${DEVICE_ROOT}; run scripts/install.sh"
}

require_model() {
  require_device
  dev_shell "test -f ${DEVICE_MODEL} && test \$(stat -c%s ${DEVICE_MODEL} 2>/dev/null || echo 0) -gt 1000000" \
    || die "RFTB missing on device: ${DEVICE_MODEL} (run scripts/export.sh --push)"
}

# Library / FastRPC env for on-device `refft-hexagon cli|serve`. No model knobs.
device_product_prefix() {
  local world="${1:-${WORLD_SIZE:-1}}"
  printf 'cd %s && LD_LIBRARY_PATH=%s/lib:%s:${LD_LIBRARY_PATH:-} ADSP_LIBRARY_PATH=/:%s/lib:/usr/lib/rfsa/adsp:/usr/lib/dsp/cdsp:/usr/lib/dsp/cdsp1 DSP_LIBRARY_PATH=%s/lib:/usr/lib/dsp/cdsp:/usr/lib/rfsa/adsp REFFT_HEXAGON_MODULE_PATH=/%s REFFT_HEXAGON_ARCH_VERSION=73 REFFT_HEXAGON_TEST_DEVICE_ID=0 REFFT_HEXAGON_PHYSICAL_HTP_COUNT=%s REFFT_HEXAGON_DEVICE_WORLD=%s' \
    "${DEVICE_ROOT}" \
    "${DEVICE_ROOT}" "${PKG_LIB_DIR}" \
    "${DEVICE_ROOT}" \
    "${DEVICE_ROOT}" \
    "${SKEL_BASENAME}" \
    "${world}" "${world}"
}

prep_dual_htp() {
  local world="${1:-1}"
  [[ "${world}" == "2" ]] || return 0
  require_device
  log "prep cdsp1 for 2×HTP"
  dev_shell "bash -s" <<'EOS'
set +e
sudo -n chmod 666 /dev/fastrpc-cdsp /dev/fastrpc-cdsp-secure \
  /dev/fastrpc-cdsp1 /dev/fastrpc-cdsp1-secure 2>/dev/null
if [[ -x /usr/sbin/cdsprpcd ]]; then
  pgrep -x cdsprpcd >/dev/null 2>&1 || sudo -n /usr/sbin/cdsprpcd >/dev/null 2>&1 &
  sudo -n /usr/sbin/cdsprpcd rootpd cdsp1 >/dev/null 2>&1 &
  sleep 1
fi
true
EOS
}

# Stop only this package's refft-hexagon (DEVICE_ROOT binary, or our vm).
stop_our_hexagon() {
  require_device
  dev_shell "bash -s" <<EOS
set +e
STAGE='${DEVICE_ROOT}'
ps -eo pid=,args= | awk -v s="\$STAGE" '
  /refft-hexagon/ && !/awk/ && (\$0 ~ s || \$0 ~ /refft-hexagon[ ]vm/) {print \$1}
' | while read -r p; do
  echo "[env] stop refft-hexagon pid=\$p"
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

mkdir -p "${WORK_DIR}" "${DOWNLOAD_DIR}" "${REPORT_DIR}/logs" "${REPORT_DIR}/runs"
