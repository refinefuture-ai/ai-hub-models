#!/usr/bin/env bash
# =============================================================================
#  lfm2_5_vl_3b / hexagon — SM8850 (adb, Hexagon v81)
#  Board-pure. IQ-9075 lives in env_iq9075.sh.
#
#  Product path (cli / serve / perf):
#    on-device `refft-hexagon {cli|serve} --model <single-file .refft>`
#  Debug path (debug_sm8850.sh only):
#    host `python -m lfm2_5_vl_3b.cli` against `refft-hexagon vm`
#
#  Never export REFFT_* model knobs from these scripts.
# =============================================================================
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HARDWARE_ROOT="$(cd "${SCRIPTS_DIR}/.." && pwd)"
MODEL_ROOT="$(cd "${SCRIPTS_DIR}/../.." && pwd)"
PKG_DIR="${HARDWARE_ROOT}/lfm2_5_vl_3b"

# ------------------------------------------------------------------ python --
UV_BIN="${UV_BIN:-$(command -v uv || true)}"
UV_PYTHON="${UV_PYTHON:-3.10}"
VENV_DIR="${VENV_DIR:-${HARDWARE_ROOT}/.venv}"
PYTHON_BIN="${PYTHON_BIN:-${VENV_DIR}/bin/python}"

# ---------------------------------------------------------- refft artifacts --
REFFT_REPO="${REFFT_REPO:-refinefuture-ai/refft}"
REFFT_GH_RUN="${REFFT_GH_RUN:-31700766343}"
REFFT_VERSION="${REFFT_VERSION:-0.6.5.dev691+gdf361427b}"
REFFT_WHEEL_NAME="${REFFT_WHEEL_NAME:-refft-${REFFT_VERSION}-py3-none-any.whl}"
HEXAGON_VERSION="${HEXAGON_VERSION:-v81}"
REFFT_HEXAGON_ASSET="${REFFT_HEXAGON_ASSET:-refft-hexagon-${REFFT_VERSION}-android-aarch64-${HEXAGON_VERSION}.tar.xz}"
SKEL_BASENAME="${SKEL_BASENAME:-librefft_hexagon_skel_v81.so}"
HEXAGON_SO_NAME="${HEXAGON_SO_NAME:-librefft_hexagon_v81.so}"
ARCH_VERSION="${ARCH_VERSION:-81}"

# -------------------------------------------------------------------- model --
QUANT_DIR="${QUANT_DIR:-/workspace/research/tmp/LFM2.5-VL-3B.refft_aimet_pcq_w4w8_dynamic}"
# Original VL checkpoint (vision tower + projector). QUANT_DIR is LM-only.
FP_REPO="${FP_REPO:-/workspace/research/projects/refinefuture-ai/models/LiquidAI/LFM2.5-VL-3B}"
LAYERS="${LAYERS:-30}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-16}"
PROMPT="${PROMPT:-Who are you?}"
PREFILL_CS="${PREFILL_CS:-16,32,64,128}"
KV_TOKENS="${KV_TOKENS:-1024}"
PACKAGE_NAME="${PACKAGE_NAME:-LFM2.5-VL-3B-w4.refft}"

# -------------------------------------------------------------- SM8850 adb --
ADB="${ADB:-$(command -v adb || true)}"
ANDROID_SERIAL="${ANDROID_SERIAL:-}"
DEVICE_ROOT="${DEVICE_ROOT:-/data/local/tmp/refft_hexagon_lfm2_5_vl_3b}"
DEVICE_PAGES_DIR="${DEVICE_PAGES_DIR:-${DEVICE_ROOT}/pages}"
DEVICE_VM_PORT="${DEVICE_VM_PORT:-5603}"
VM_PORT="${VM_PORT:-5613}"
VM_HOST="${VM_HOST:-127.0.0.1}"
SERVE_PORT="${SERVE_PORT:-8083}"

# ---------------------------------------------------------------- host dirs --
WORK_DIR="${WORK_DIR:-${HARDWARE_ROOT}/.work}"
DOWNLOAD_DIR="${DOWNLOAD_DIR:-${WORK_DIR}/downloads}"
REPORT_DIR="${REPORT_DIR:-${HARDWARE_ROOT}/reports}"
PAGES_DIR="${PAGES_DIR:-${WORK_DIR}/pages}"
BUNDLE_DIR="${BUNDLE_DIR:-${WORK_DIR}/.bundle_${PACKAGE_NAME%.refft}}"
RFTB_LOCAL="${RFTB_LOCAL:-${WORK_DIR}/${PACKAGE_NAME}}"
# Product file is still ${PACKAGE_NAME}. refft#26: android-v81 dev691
# stages tokenizer_config.json as empty from an RFTB, so cli/perf default
# to the directory bundle until that runtime is fixed.
DEVICE_BUNDLE="${DEVICE_BUNDLE:-${DEVICE_ROOT}/bundle}"
DEVICE_MODEL="${DEVICE_MODEL:-${DEVICE_BUNDLE}}"

# ---------------------------------------------------------------- utilities --
log()  { printf '\033[1;36m==>\033[0m %s\n' "$*" >&2; }
info() { printf '    %s\n' "$*" >&2; }
warn() { printf '\033[1;33mwarning:\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31merror:\033[0m %s\n' "$*" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }

adb_cmd() {
  [[ -n "${ADB}" ]] || die "adb not found; install platform-tools or set ADB"
  if [[ -n "${ANDROID_SERIAL}" ]]; then
    "${ADB}" -s "${ANDROID_SERIAL}" "$@"
  else
    "${ADB}" "$@"
  fi
}

dev_shell() {
  adb_cmd shell "$@"
}

dev_push() {
  local local_path="$1" remote_path="$2"
  adb_cmd push "${local_path}" "${remote_path}" >/dev/null
}

dev_pull() {
  local remote_path="$1" local_path="$2"
  adb_cmd pull "${remote_path}" "${local_path}" >/dev/null
}

dev_mkdir() {
  dev_shell "mkdir -p $*"
}

require_device() {
  local n
  n="$(adb_cmd devices | sed '1d' | grep -cw device || true)"
  [[ "${n}" -ge 1 ]] || die "no adb device in 'device' state"
  if [[ -z "${ANDROID_SERIAL}" && "${n}" -gt 1 ]]; then
    die "multiple adb devices; set ANDROID_SERIAL=<serial>"
  fi
}

require_uv() {
  [[ -n "${UV_BIN}" && -x "${UV_BIN}" ]] || die "uv not found; install uv or set UV_BIN"
}

ensure_venv() {
  require_uv
  if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
    die "venv missing at ${VENV_DIR}; run scripts/install_sm8850.sh"
  fi
  PYTHON_BIN="${VENV_DIR}/bin/python"
}

require_runtime() {
  require_device
  dev_shell "test -x ${DEVICE_ROOT}/bin/refft-hexagon" \
    || die "runtime missing on device:${DEVICE_ROOT}; run scripts/install_sm8850.sh"
}

require_model() {
  require_device
  # Single-file RFTB, or a directory bundle (dev691 stages tokenizer_config.json
  # as empty from an RFTB — refinefuture-ai/refft#26).
  if dev_shell "test -d ${DEVICE_MODEL} && test -f ${DEVICE_MODEL}/serving_manifest.json"; then
    return 0
  fi
  dev_shell "test -f ${DEVICE_MODEL} && test \$(stat -c%s ${DEVICE_MODEL} 2>/dev/null || echo 0) -gt 1000000" \
    || die "RFTB/bundle missing on device: ${DEVICE_MODEL} (run scripts/export_sm8850.sh --push)"
}

# Library / FastRPC env for on-device `refft-hexagon cli|serve`. No model knobs.
device_product_prefix() {
  printf 'cd %s && LD_LIBRARY_PATH=%s/lib ADSP_LIBRARY_PATH=/:%s/lib DSP_LIBRARY_PATH=%s/lib REFFT_HEXAGON_MODULE_PATH=/%s REFFT_HEXAGON_ARCH_VERSION=%s REFFT_HEXAGON_TEST_DEVICE_ID=0' \
    "${DEVICE_ROOT}" \
    "${DEVICE_ROOT}" \
    "${DEVICE_ROOT}" \
    "${DEVICE_ROOT}" \
    "${SKEL_BASENAME}" \
    "${ARCH_VERSION}"
}

# Stop only this package's refft-hexagon (DEVICE_ROOT binary, or our vm).
stop_our_hexagon() {
  require_device
  dev_shell "sh -c 'for p in \$(ps -A 2>/dev/null | grep refft-hexagon | grep -v grep | awk \"{print \\\$2}\"); do kill \$p 2>/dev/null; done; true'"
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
