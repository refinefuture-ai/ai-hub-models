#!/usr/bin/env bash
# =============================================================================
#  refft-ai-hub-models / glm46v -- shared environment
#
#  Sourced by install.sh, run_cli.sh, run_perf.sh, run_tests.sh.
#  Defaults assume **on-device weights already exist** (no HF download).
#  Primary board: Dragonwing IQ-9075 @ 10.10.0.213 (v73, root/oelinux123).
# =============================================================================
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Layout: <model>/<hardware>/scripts → HARDWARE_ROOT=..  MODEL_ROOT=../..
HARDWARE_ROOT="$(cd "${SCRIPTS_DIR}/.." && pwd)"
MODEL_ROOT="$(cd "${SCRIPTS_DIR}/../.." && pwd)"
PACKAGE_ROOT="${HARDWARE_ROOT}"

# ------------------------------------------------------------------ release --
REFFT_REPO="${REFFT_REPO:-refinefuture-ai/refft.cpp}"
REFFT_TAG="${REFFT_TAG:-v2026.07.26.00}"
REFFT_RELEASE_URL="https://github.com/${REFFT_REPO}/releases/download/${REFFT_TAG}"

# GLM text is validated on IQ-9075 (linux/v73). Android is secondary.
TARGET_PLATFORM="${TARGET_PLATFORM:-linux}"
if [[ "${TARGET_PLATFORM}" == "linux" ]]; then
  HEXAGON_VERSION="${HEXAGON_VERSION:-v73}"
else
  HEXAGON_VERSION="${HEXAGON_VERSION:-v81}"
fi

case "${TARGET_PLATFORM}" in
  android) REFFT_ASSET="${REFFT_ASSET:-refft-hexagon_android-aarch64-${HEXAGON_VERSION}.tar.xz}" ;;
  linux)   REFFT_ASSET="${REFFT_ASSET:-refft-hexagon_ubuntu-arm64-${HEXAGON_VERSION}.tar.xz}" ;;
  windows) REFFT_ASSET="${REFFT_ASSET:-refft-hexagon_windows-arm64-${HEXAGON_VERSION}.zip}" ;;
  *) echo "[env] unsupported TARGET_PLATFORM: ${TARGET_PLATFORM}" >&2; exit 2 ;;
esac

# -------------------------------------------------------------------- model --
# Hub is documentation + optional fallback. Prefer device-local bundle.
HF_REPO_ID="${HF_REPO_ID:-refinefuture-ai/GLM-4.6V-Flash-REFFT}"
HF_REVISION="${HF_REVISION:-main}"
MODEL_PKG="${MODEL_PKG:-GLM-4.6V-Flash-W4.refft}"
# Directory serving bundle used in correctness gate (on 213):
#   /var/refft_glm46v/GLM-4.6V-Flash-W4DA16-PERF-p768.refft
MODEL_DIR_NAME="${MODEL_DIR_NAME:-GLM-4.6V-Flash-W4DA16-PERF-p768.refft}"

# ---------------------------------------------------------------- host dirs --
WORK_DIR="${WORK_DIR:-${HARDWARE_ROOT}/.work}"
DOWNLOAD_DIR="${DOWNLOAD_DIR:-${WORK_DIR}/downloads}"
RUNTIME_DIR="${RUNTIME_DIR:-${WORK_DIR}/runtime-${TARGET_PLATFORM}-${HEXAGON_VERSION}}"
BUNDLE_DIR="${BUNDLE_DIR:-${WORK_DIR}/${MODEL_DIR_NAME}}"
REPORT_DIR="${REPORT_DIR:-${HARDWARE_ROOT}/reports}"
PROMPTS_DIR="${PROMPTS_DIR:-${MODEL_ROOT}/prompts}"

# -------------------------------------------------------------- device dirs --
ADB="${ADB:-$(command -v adb || true)}"
ANDROID_SERIAL="${ANDROID_SERIAL:-}"
# 213 is the GLM correctness board; 151 is optional / smol-focused.
SSH_HOST="${SSH_HOST:-root@10.10.0.213}"
SSH_BIN="${SSH_BIN:-ssh}"
# Do not set BatchMode when using sshpass passwords (BatchMode disables password auth).
SSH_OPTS="${SSH_OPTS:--o StrictHostKeyChecking=accept-new -o ConnectTimeout=15}"
# Password helper for non-key hosts (optional).
SSH_PASSWORD="${SSH_PASSWORD:-${REFFT_SSH_PASSWORD:-oelinux123}}"
if [[ "${TARGET_PLATFORM}" == "android" ]]; then
  DEVICE_PREFIX="${DEVICE_PREFIX:-/data/local/tmp}"
  EXTRA_ADSP_PATHS="${EXTRA_ADSP_PATHS:-}"
  DEVICE_ROOT="${DEVICE_ROOT:-${DEVICE_PREFIX}/refft-hexagon}"
  DEVICE_MODEL_DIR="${DEVICE_MODEL_DIR:-${DEVICE_PREFIX}/${MODEL_DIR_NAME}}"
else
  # IQ-9075 layout after manual / task install (no download required).
  DEVICE_PREFIX="${DEVICE_PREFIX:-/var/refft_glm46v}"
  EXTRA_ADSP_PATHS="${EXTRA_ADSP_PATHS:-/usr/lib/rfsa/adsp:/usr/lib/dsp/cdsp:/}"
  DEVICE_ROOT="${DEVICE_ROOT:-${DEVICE_PREFIX}}"
  DEVICE_MODEL_DIR="${DEVICE_MODEL_DIR:-${DEVICE_PREFIX}/${MODEL_DIR_NAME}}"
fi

# Rope-correct HTP skel basename (FastRPC caches by name).
# soft_pair runs but first_token=151361 (wrong); rope_safe_reint → 151350.
SKEL_BASENAME="${SKEL_BASENAME:-librefft_hexagon_v73_rope.so}"
# Host path used only when install pushes a skel; device already has rope so.
HOST_SKEL="${HOST_SKEL:-/workspace/research/tmp/glm46v_skel/librefft_hexagon_v73_rope_safe_reint.so}"

# ---------------------------------------------------------------- run knobs --
# Production-correct GLM path (not the first_token=220 speed A/B path).
BACKEND="${BACKEND:-hexagon}"
RUNNER_DEVICE_ID="${RUNNER_DEVICE_ID:-0}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-16}"
WARMUP="${WARMUP:-false}"
SAMPLER="${SAMPLER:-greedy}"
# Explicit REFFT knobs required for correct partial RoPE + power mode on 213.
export REFFT_HEXAGON_ARCH_VERSION="${REFFT_HEXAGON_ARCH_VERSION:-73}"
export REFFT_HEXAGON_MAX_PERFORMANCE_MODE="${REFFT_HEXAGON_MAX_PERFORMANCE_MODE:-1}"
export REFFT_HEXAGON_RPC_CONTROL_LATENCY_US="${REFFT_HEXAGON_RPC_CONTROL_LATENCY_US:-1000}"
# MODULE_PATH points at device-installed rope skel (absolute FastRPC-friendly path).
REFFT_HEXAGON_MODULE_PATH="${REFFT_HEXAGON_MODULE_PATH:-/${SKEL_BASENAME}}"

BENCH_ITERS="${BENCH_ITERS:-3}"
BENCH_WARMUP_ITERS="${BENCH_WARMUP_ITERS:-1}"

# install: never download by default (weights already on board).
SKIP_DOWNLOAD="${SKIP_DOWNLOAD:-1}"
SKIP_RUNTIME_PUSH="${SKIP_RUNTIME_PUSH:-0}"
SKIP_MODEL_PUSH="${SKIP_MODEL_PUSH:-1}"

PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || command -v python)}"

# ---------------------------------------------------------------- utilities --
log()  { printf '\033[1;36m==>\033[0m %s\n' "$*"; }
info() { printf '    %s\n' "$*"; }
warn() { printf '\033[1;33mwarning:\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31merror:\033[0m %s\n' "$*" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }

ssh_cmd() {
  local host="${SSH_HOST}"
  if have sshpass && [[ -n "${SSH_PASSWORD}" ]]; then
    sshpass -p "${SSH_PASSWORD}" ${SSH_BIN} ${SSH_OPTS} "${host}" "$@"
  else
    # shellcheck disable=SC2086
    ${SSH_BIN} ${SSH_OPTS} "${host}" "$@"
  fi
}

scp_cmd() {
  if have sshpass && [[ -n "${SSH_PASSWORD}" ]]; then
    sshpass -p "${SSH_PASSWORD}" scp ${SSH_OPTS} "$@"
  else
    # shellcheck disable=SC2086
    scp ${SSH_OPTS} "$@"
  fi
}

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
    [[ -n "${SSH_HOST}" ]] || die "TARGET_PLATFORM=linux needs SSH_HOST=user@host"
    ssh_cmd "$@"
  fi
}

dev_push() {
  local local_path="$1" remote_path="$2"
  if [[ "${TARGET_PLATFORM}" == "android" ]]; then
    adb_cmd push "${local_path}" "${remote_path}" >/dev/null
  else
    scp_cmd -q "${local_path}" "${SSH_HOST}:${remote_path}"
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
    [[ -n "${SSH_HOST}" ]] || die "TARGET_PLATFORM=linux needs SSH_HOST=user@host"
    dev_shell true >/dev/null 2>&1 || die "cannot ssh to ${SSH_HOST}"
    return
  fi
  local n
  n="$(adb_cmd devices | sed '1d' | grep -cw device || true)"
  [[ "${n}" -ge 1 ]] || die "no adb device in 'device' state"
  if [[ -z "${ANDROID_SERIAL}" && "${n}" -gt 1 ]]; then
    die "multiple adb devices; set ANDROID_SERIAL=<serial>"
  fi
}

# Production launch env for refft-hexagon on device.
device_env_prefix() {
  local adsp="${DEVICE_ROOT}/lib"
  [[ -n "${EXTRA_ADSP_PATHS}" ]] && adsp="${adsp}:${EXTRA_ADSP_PATHS}"
  # Binary may live at DEVICE_ROOT/refft-hexagon (213 layout) or DEVICE_ROOT/bin/
  printf 'cd %s && LD_LIBRARY_PATH=%s/lib:%s ADSP_LIBRARY_PATH=%s DSP_LIBRARY_PATH=%s REFFT_HEXAGON_MODULE_PATH=%s REFFT_HEXAGON_ARCH_VERSION=%s REFFT_HEXAGON_MAX_PERFORMANCE_MODE=%s REFFT_HEXAGON_RPC_CONTROL_LATENCY_US=%s' \
    "${DEVICE_ROOT}" "${DEVICE_ROOT}" "${DEVICE_ROOT}" "${adsp}" "${adsp}" \
    "${REFFT_HEXAGON_MODULE_PATH}" \
    "${REFFT_HEXAGON_ARCH_VERSION}" \
    "${REFFT_HEXAGON_MAX_PERFORMANCE_MODE}" \
    "${REFFT_HEXAGON_RPC_CONTROL_LATENCY_US}"
}

device_bin() {
  # Prefer flat layout used on 213 (/var/refft_glm46v/refft-hexagon).
  if dev_shell "test -x ${DEVICE_ROOT}/refft-hexagon" 2>/dev/null; then
    printf './refft-hexagon'
  else
    printf './bin/refft-hexagon'
  fi
}

device_soc() {
  if [[ "${TARGET_PLATFORM}" == "android" ]]; then
    dev_shell getprop ro.soc.model 2>/dev/null | tr -d '\r'
  else
    dev_shell 'cat /sys/devices/soc0/machine 2>/dev/null || echo QCS9075' | tr -d '\r'
  fi
}

device_model() {
  if [[ "${TARGET_PLATFORM}" == "android" ]]; then
    dev_shell getprop ro.product.model 2>/dev/null | tr -d '\r'
  else
    dev_shell 'hostname' 2>/dev/null | tr -d '\r'
  fi
}

mkdir -p "${WORK_DIR}" "${DOWNLOAD_DIR}" "${REPORT_DIR}"
