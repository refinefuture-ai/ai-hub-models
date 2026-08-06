#!/usr/bin/env bash
# =============================================================================
#  refft-ai-hub-models / qwen3 -- shared environment
#
#  Sourced by install.sh, run_cli.sh, run_perf.sh, run_tests.sh.
#  Pure **refft-hexagon** serving path only (no qwen3_*_cli).
#  Default board: Dragonwing IQ-9075 @ ubuntu@10.10.0.151 (v73).
# =============================================================================
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Layout: <model>/<hardware>/scripts → HARDWARE_ROOT=..  MODEL_ROOT=../..
HARDWARE_ROOT="$(cd "${SCRIPTS_DIR}/.." && pwd)"
MODEL_ROOT="$(cd "${SCRIPTS_DIR}/../.." && pwd)"
PACKAGE_ROOT="${HARDWARE_ROOT}"

# ------------------------------------------------------------------ release --
REFFT_REPO="${REFFT_REPO:-refinefuture-ai/refft.cpp}"
REFFT_TAG="${REFFT_TAG:-local-host-build}"
REFFT_RELEASE_URL="https://github.com/${REFFT_REPO}/releases/download/${REFFT_TAG}"

# Qwen3 serving RFTB is validated on IQ-9075 (linux/v73). Android is secondary.
TARGET_PLATFORM="${TARGET_PLATFORM:-linux}"
if [[ "${TARGET_PLATFORM}" == "linux" ]]; then
  HEXAGON_VERSION="${HEXAGON_VERSION:-v73}"
else
  HEXAGON_VERSION="${HEXAGON_VERSION:-v81}"
fi

case "${TARGET_PLATFORM}" in
  android) REFFT_ASSET="${REFFT_ASSET:-refft-hexagon_android-aarch64-${HEXAGON_VERSION}.tar.xz}" ;;
  linux)   REFFT_ASSET="${REFFT_ASSET:-host-built-refft-hexagon}" ;;
  windows) REFFT_ASSET="${REFFT_ASSET:-refft-hexagon_windows-arm64-${HEXAGON_VERSION}.zip}" ;;
  *) echo "[env] unsupported TARGET_PLATFORM: ${TARGET_PLATFORM}" >&2; exit 2 ;;
esac

# -------------------------------------------------------------------- model --
HF_REPO_ID="${HF_REPO_ID:-refinefuture-ai/Qwen3-4B-Instruct-2507-REFFT}"
HF_REVISION="${HF_REVISION:-main}"
MODEL_PKG="${MODEL_PKG:-Qwen3-4B-Instruct-2507.refft}"

# ---------------------------------------------------------------- host dirs --
WORK_DIR="${WORK_DIR:-${HARDWARE_ROOT}/.work}"
DOWNLOAD_DIR="${DOWNLOAD_DIR:-${WORK_DIR}/downloads}"
RUNTIME_DIR="${RUNTIME_DIR:-${WORK_DIR}/runtime-${TARGET_PLATFORM}-${HEXAGON_VERSION}}"
BUNDLE_DIR="${BUNDLE_DIR:-${WORK_DIR}/${MODEL_PKG}}"
REPORT_DIR="${REPORT_DIR:-${HARDWARE_ROOT}/reports}"
PROMPTS_DIR="${PROMPTS_DIR:-${MODEL_ROOT}/prompts}"

# -------------------------------------------------------------- device dirs --
ADB="${ADB:-$(command -v adb || true)}"
ANDROID_SERIAL="${ANDROID_SERIAL:-}"
SSH_HOST="${SSH_HOST:-ubuntu@10.10.0.151}"
SSH_BIN="${SSH_BIN:-ssh}"
SSH_OPTS="${SSH_OPTS:--o StrictHostKeyChecking=accept-new -o ConnectTimeout=15}"
SSH_PASSWORD="${SSH_PASSWORD:-${REFFT_SSH_PASSWORD:-oelinux123}}"

# FastRPC client libs on IQ-9075 Ubuntu images.
PKG_ROOT="${PKG_ROOT:-/workspace/refinefuture-ai/pkg-root/usr/lib/aarch64-linux-gnu}"
SKEL_BASENAME="${SKEL_BASENAME:-librefft_hexagon_v73.so}"
REFFT_HEXAGON_MODULE_PATH="${REFFT_HEXAGON_MODULE_PATH:-/${SKEL_BASENAME}}"
REFFT_HEXAGON_ARCH_VERSION="${REFFT_HEXAGON_ARCH_VERSION:-${HEXAGON_VERSION#v}}"
REFFT_HEXAGON_BIN="${REFFT_HEXAGON_BIN:-./refft-hexagon}"

if [[ "${TARGET_PLATFORM}" == "android" ]]; then
  DEVICE_PREFIX="${DEVICE_PREFIX:-/data/local/tmp}"
  EXTRA_ADSP_PATHS="${EXTRA_ADSP_PATHS:-}"
  DEVICE_ROOT="${DEVICE_ROOT:-${DEVICE_PREFIX}/refft-qwen3}"
  DEVICE_MODEL_DIR="${DEVICE_MODEL_DIR:-${DEVICE_PREFIX}/${MODEL_PKG}}"
else
  # Layout used by tasks/refft-hexagon/ubuntu-arm64-v73/run_qwen3_on_151.sh
  DEVICE_PREFIX="${DEVICE_PREFIX:-/home/ubuntu/refft_qwen3_smoke}"
  EXTRA_ADSP_PATHS="${EXTRA_ADSP_PATHS:-/usr/lib/rfsa/adsp:/usr/lib/dsp/cdsp}"
  DEVICE_ROOT="${DEVICE_ROOT:-${DEVICE_PREFIX}}"
  DEVICE_MODEL_DIR="${DEVICE_MODEL_DIR:-${DEVICE_PREFIX}/${MODEL_PKG}}"
fi

# ---------------------------------------------------------------- run knobs --
SKIP_DOWNLOAD="${SKIP_DOWNLOAD:-1}"
BACKEND="${BACKEND:-hexagon}"
RUNNER_DEVICE_ID="${RUNNER_DEVICE_ID:-0}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-32}"
WARMUP="${WARMUP:-false}"
SAMPLER="${SAMPLER:-greedy}"
BENCH_ITERS="${BENCH_ITERS:-3}"
BENCH_WARMUP_ITERS="${BENCH_WARMUP_ITERS:-1}"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || command -v python)}"

# ---------------------------------------------------------------- utilities --
log()  { printf '\033[1;36m==>\033[0m %s\n' "$*"; }
info() { printf '    %s\n' "$*"; }
warn() { printf '\033[1;33mwarning:\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31merror:\033[0m %s\n' "$*" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }

adb_cmd() {
  [[ -n "${ADB}" ]] || die "adb not found; install platform-tools or set ADB="
  if [[ -n "${ANDROID_SERIAL}" ]]; then
    "${ADB}" -s "${ANDROID_SERIAL}" "$@"
  else
    "${ADB}" "$@"
  fi
}

dev_shell() {
  if [[ "${TARGET_PLATFORM}" == "android" ]]; then
    adb_cmd shell "$@"
  else
    [[ -n "${SSH_HOST}" ]] || die "TARGET_PLATFORM=${TARGET_PLATFORM} needs SSH_HOST=user@host"
    # shellcheck disable=SC2086
    if have sshpass && [[ -n "${SSH_PASSWORD}" ]]; then
      sshpass -p "${SSH_PASSWORD}" ${SSH_BIN} ${SSH_OPTS} "${SSH_HOST}" "$@"
    else
      ${SSH_BIN} -o BatchMode=yes ${SSH_OPTS} "${SSH_HOST}" "$@"
    fi
  fi
}

dev_push() {
  local local_path="$1" remote_path="$2"
  if [[ "${TARGET_PLATFORM}" == "android" ]]; then
    adb_cmd push "${local_path}" "${remote_path}" >/dev/null
  else
    # shellcheck disable=SC2086
    if have sshpass && [[ -n "${SSH_PASSWORD}" ]]; then
      sshpass -p "${SSH_PASSWORD}" scp ${SSH_OPTS} -q "${local_path}" "${SSH_HOST}:${remote_path}"
    else
      scp -o BatchMode=yes ${SSH_OPTS} -q "${local_path}" "${SSH_HOST}:${remote_path}"
    fi
  fi
}

dev_mkdir() {
  dev_shell "mkdir -p $*"
}

export_android_serial() {
  if [[ -n "${ANDROID_SERIAL}" ]]; then
    export ANDROID_SERIAL
  else
    unset ANDROID_SERIAL || true
    ANDROID_SERIAL=""
  fi
}

require_device() {
  if [[ "${TARGET_PLATFORM}" != "android" ]]; then
    [[ -n "${SSH_HOST}" ]] || die "TARGET_PLATFORM=${TARGET_PLATFORM} needs SSH_HOST=user@host"
    dev_shell true >/dev/null 2>&1 || die "cannot ssh to ${SSH_HOST}"
    return
  fi
  local n
  n="$(adb_cmd devices | sed '1d' | grep -cw device || true)"
  [[ "${n}" -ge 1 ]] || die "no adb device in 'device' state"
  if [[ -z "${ANDROID_SERIAL}" && "${n}" -gt 1 ]]; then
    die "multiple adb devices; set ANDROID_SERIAL="
  fi
}

device_bin() {
  # Prefer flat install layout used on 151 smoke dir.
  if dev_shell "test -x ${DEVICE_ROOT}/refft-hexagon" >/dev/null 2>&1; then
    printf '%s' "./refft-hexagon"
  elif dev_shell "test -x ${DEVICE_ROOT}/bin/refft-hexagon" >/dev/null 2>&1; then
    printf '%s' "./bin/refft-hexagon"
  else
    printf '%s' "${REFFT_HEXAGON_BIN}"
  fi
}

device_env_prefix() {
  # Export env vars (not assignment-only) so they survive `&&` chains on device.
  local adsp="/:${DEVICE_ROOT}/lib:${DEVICE_ROOT}"
  [[ -n "${EXTRA_ADSP_PATHS}" ]] && adsp="${adsp}:${EXTRA_ADSP_PATHS}"
  local ld="${DEVICE_ROOT}/lib:${DEVICE_ROOT}"
  [[ -n "${PKG_ROOT}" ]] && ld="${PKG_ROOT}:${ld}"
  printf 'cd %s && export LD_LIBRARY_PATH=%s ADSP_LIBRARY_PATH=%s DSP_LIBRARY_PATH=%s REFFT_HEXAGON_MODULE_PATH=%s REFFT_HEXAGON_ARCH_VERSION=%s' \
    "${DEVICE_ROOT}" "${ld}" "${adsp}" "${adsp}" \
    "${REFFT_HEXAGON_MODULE_PATH}" "${REFFT_HEXAGON_ARCH_VERSION}"
}

device_soc() {
  if [[ "${TARGET_PLATFORM}" == "android" ]]; then
    dev_shell getprop ro.soc.model 2>/dev/null | tr -d '\r'
  else
    dev_shell 'cat /sys/devices/soc0/machine 2>/dev/null || echo unknown' | tr -d '\r'
  fi
}

free_cdsp_clients() {
  # Exact basenames only (avoid pgrep -f matching the remote shell wrapper).
  if [[ "${TARGET_PLATFORM}" == "android" ]]; then
    dev_shell "killall -9 refft-hexagon visa_server 2>/dev/null; true" || true
  else
    dev_shell "sudo -n killall -9 refft-hexagon visa_server 2>/dev/null; killall -9 refft-hexagon visa_server 2>/dev/null; true" || true
  fi
}

mkdir -p "${WORK_DIR}" "${DOWNLOAD_DIR}" "${REPORT_DIR}"
