#!/usr/bin/env bash
# =============================================================================
#  refft-ai-hub-models / qwen3_4b -- shared environment
#
#  Python VISA path: local `python -m qwen3_4b.cli` talks to
#  `refft-hexagon vm` on the IQ-9075 board (ubuntu@10.10.0.151:5599).
#  Sourced by install.sh, run_cli.sh and run_perf.sh.
# =============================================================================
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HARDWARE_ROOT="$(cd "${SCRIPTS_DIR}/.." && pwd)"
MODEL_ROOT="$(cd "${SCRIPTS_DIR}/../.." && pwd)"
BUILD_DIR="${HARDWARE_ROOT}/build"

# ------------------------------------------------------------------ python --
# Independent uv env lives next to this hardware package, never the repo root.
UV_BIN="${UV_BIN:-$(command -v uv || true)}"
UV_PYTHON="${UV_PYTHON:-3.10}"
VENV_DIR="${VENV_DIR:-${HARDWARE_ROOT}/.venv}"
PYTHON_BIN="${PYTHON_BIN:-${VENV_DIR}/bin/python}"

# ---------------------------------------------------------- refft artifacts --
# Pinned to the Actions run that produced the wheel + ubuntu-aarch64 package.
REFFT_REPO="${REFFT_REPO:-refinefuture-ai/refft}"
REFFT_GH_RUN="${REFFT_GH_RUN:-31664968368}"
REFFT_VERSION="${REFFT_VERSION:-0.6.5.dev672+gbc3f6c0ac}"
REFFT_WHEEL_NAME="${REFFT_WHEEL_NAME:-refft-${REFFT_VERSION}-py3-none-any.whl}"
REFFT_HEXAGON_ASSET="${REFFT_HEXAGON_ASSET:-refft-hexagon-${REFFT_VERSION}-ubuntu-aarch64-v73.tar.xz}"

# -------------------------------------------------------------------- model --
QUANT_DIR="${QUANT_DIR:-/workspace/research/tmp/qwen3_4b_instruct_2507_w4a16_pcq_safetensors}"
LAYERS="${LAYERS:-36}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-16}"
PROMPT="${PROMPT:-Who are you?}"

# -------------------------------------------------------------- device ssh --
TARGET_PLATFORM="${TARGET_PLATFORM:-linux}"
SSH_HOST="${SSH_HOST:-ubuntu@10.10.0.151}"
SSH_BIN="${SSH_BIN:-ssh}"
SSH_OPTS="${SSH_OPTS:--o StrictHostKeyChecking=accept-new -o ConnectTimeout=15}"
SSH_PASSWORD="${SSH_PASSWORD:-${REFFT_SSH_PASSWORD:-}}"

# On-device runtime (refft-hexagon vm). Unique skel basename so FastRPC does
# not reuse a cached v73 image from /tmp or an older product install.
DEVICE_ROOT="${DEVICE_ROOT:-/tmp/refft_hexagon_qwen3_4b}"
HEXAGON_VERSION="${HEXAGON_VERSION:-v73}"
SKEL_BASENAME="${SKEL_BASENAME:-librefft_hexagon_v73_qwen.so}"
PKG_LIB_DIR="${PKG_LIB_DIR:-/workspace/refinefuture-ai/pkg-root/usr/lib/aarch64-linux-gnu}"
VM_PORT="${VM_PORT:-5599}"
VM_HOST="${VM_HOST:-10.10.0.151}"

# ---------------------------------------------------------------- host dirs --
WORK_DIR="${WORK_DIR:-${HARDWARE_ROOT}/.work}"
DOWNLOAD_DIR="${DOWNLOAD_DIR:-${WORK_DIR}/downloads}"
REPORT_DIR="${REPORT_DIR:-${HARDWARE_ROOT}/reports}"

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

require_vm() {
  "${PYTHON_BIN}" - <<PY
import socket, sys
try:
    s = socket.create_connection(("${VM_HOST}", int("${VM_PORT}")), 5)
    s.close()
except OSError as e:
    print(f"refft-hexagon vm not reachable at ${VM_HOST}:${VM_PORT}: {e}", file=sys.stderr)
    sys.exit(2)
PY
}

# Remote env for `refft-hexagon vm`. MODULE_PATH is a leading-slash basename
# so FastRPC loads from ADSP_LIBRARY_PATH (/ + /usr/lib/rfsa/adsp + cdsp),
# not from a /tmp host path the DSP cannot map.
device_vm_env_prefix() {
  printf 'cd %s && LD_LIBRARY_PATH=%s/lib:%s ADSP_LIBRARY_PATH=/:%s/lib:/usr/lib/rfsa/adsp:/usr/lib/dsp/cdsp:/usr/lib/dsp/cdsp1 DSP_LIBRARY_PATH=%s/lib:/usr/lib/dsp/cdsp:/usr/lib/rfsa/adsp REFFT_HEXAGON_MODULE_PATH=/%s REFFT_HEXAGON_ARCH_VERSION=73 REFFT_HEXAGON_TEST_DEVICE_ID=0' \
    "${DEVICE_ROOT}" \
    "${DEVICE_ROOT}" "${PKG_LIB_DIR}" \
    "${DEVICE_ROOT}" \
    "${DEVICE_ROOT}" \
    "${SKEL_BASENAME}"
}

mkdir -p "${WORK_DIR}" "${DOWNLOAD_DIR}" "${REPORT_DIR}/logs"
