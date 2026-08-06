#!/usr/bin/env bash
# =============================================================================
#  refft-ai-hub-models / smolvlm2 -- shared environment
#
#  Sourced by install.sh, run_cli.sh, run_perf.sh and run_tests.sh.
#  Defines the pinned refft.cpp release, the model package, the host work dirs
#  and the on-device layout. Everything is overridable from the environment.
# =============================================================================
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Layout: <model>/<hardware>/scripts → HARDWARE_ROOT=..  MODEL_ROOT=../..
HARDWARE_ROOT="$(cd "${SCRIPTS_DIR}/.." && pwd)"
MODEL_ROOT="$(cd "${SCRIPTS_DIR}/../.." && pwd)"
PACKAGE_ROOT="${HARDWARE_ROOT}"

# ------------------------------------------------------------------ release --
# refft.cpp runtime release. Tag format vYYYY.MM.DD.NN.
REFFT_REPO="${REFFT_REPO:-refinefuture-ai/refft.cpp}"
REFFT_TAG="${REFFT_TAG:-v2026.07.26.00}"
REFFT_RELEASE_URL="https://github.com/${REFFT_REPO}/releases/download/${REFFT_TAG}"

# Target platform. android = phone over adb, linux = arm64 board over ssh.
TARGET_PLATFORM="${TARGET_PLATFORM:-android}"

# Hexagon arch variant, defaulted per target because the v2026.07.26.00 release
# ships Android/Windows as v81 and arm64 Linux as v73.
#   v81 = Snapdragon 8 Elite Gen 5 (SM8850) and newer HTP
#   v73 = QCS9075 / Dragonwing IQ-9075 and the SA8775P family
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
# Hexagon serving bundle (format refft.hexagon.serving.v1) published on the Hub.
HF_REPO_ID="${HF_REPO_ID:-refinefuture-ai/SmolVLM2-500M-Video-Instruct-REFFT}"
HF_REVISION="${HF_REVISION:-main}"
MODEL_VARIANT="${MODEL_VARIANT:-w4}"
MODEL_PKG="${MODEL_PKG:-SmolVLM2-500M-Video-Instruct-${MODEL_VARIANT}.refft}"

# ---------------------------------------------------------------- host dirs --
WORK_DIR="${WORK_DIR:-${HARDWARE_ROOT}/.work}"
DOWNLOAD_DIR="${DOWNLOAD_DIR:-${WORK_DIR}/downloads}"
# One extracted runtime per target so installing a second board does not clobber
# the first one's binary.
RUNTIME_DIR="${RUNTIME_DIR:-${WORK_DIR}/runtime-${TARGET_PLATFORM}-${HEXAGON_VERSION}}"
BUNDLE_DIR="${BUNDLE_DIR:-${WORK_DIR}/${MODEL_PKG}}"  # downloaded serving bundle
REPORT_DIR="${REPORT_DIR:-${HARDWARE_ROOT}/reports}"
PROMPTS_DIR="${PROMPTS_DIR:-${MODEL_ROOT}/prompts}"
SAMPLES_DIR="${SAMPLES_DIR:-${MODEL_ROOT}/samples}"

# -------------------------------------------------------------- device dirs --
# Android targets are reached over adb; arm64 Linux boards (Dragonwing IQ-9075
# and friends) over ssh. TARGET_PLATFORM selects which, and the device paths
# default accordingly.
ADB="${ADB:-$(command -v adb || true)}"
ANDROID_SERIAL="${ANDROID_SERIAL:-}"
SSH_HOST="${SSH_HOST:-}"
SSH_BIN="${SSH_BIN:-ssh}"
# Avoid BatchMode when using password auth via sshpass.
SSH_OPTS="${SSH_OPTS:--o StrictHostKeyChecking=accept-new -o ConnectTimeout=15}"
SSH_PASSWORD="${SSH_PASSWORD:-${REFFT_SSH_PASSWORD:-}}"
if [[ "${TARGET_PLATFORM}" == "android" ]]; then
  DEVICE_PREFIX="${DEVICE_PREFIX:-/data/local/tmp}"
  EXTRA_ADSP_PATHS="${EXTRA_ADSP_PATHS:-}"
else
  # IQ-9075 / lab boards often already have the bundle under refinefuture-ai.
  DEVICE_PREFIX="${DEVICE_PREFIX:-/workspace/refinefuture-ai}"
  # On Linux the FastRPC skels ship in system directories, not next to the binary.
  EXTRA_ADSP_PATHS="${EXTRA_ADSP_PATHS:-/usr/lib/rfsa/adsp:/usr/lib/dsp/cdsp}"
  SSH_HOST="${SSH_HOST:-ubuntu@10.10.0.151}"
fi

DEVICE_ROOT="${DEVICE_ROOT:-${DEVICE_PREFIX}/refft-hexagon}"
# Prefer directory layout already on device (no download). Single-file RFTB also works.
DEVICE_MODEL_DIR="${DEVICE_MODEL_DIR:-${DEVICE_PREFIX}/${MODEL_PKG}}"
DEVICE_ASSET_DIR="${DEVICE_ASSET_DIR:-${DEVICE_PREFIX}/refft-smolvlm2-assets}"
# When 1, install.sh skips HF/GitHub downloads and only verifies/pushes if asked.
SKIP_DOWNLOAD="${SKIP_DOWNLOAD:-1}"
# ---------------------------------------------------------------- run knobs --
# These defaults ARE the refft production configuration:
#
#   * No REFFT_* override is exported anywhere in these scripts. refft's rule
#     (refft PRODUCTION_DEFAULTS.md) is that the in-code defaults are the
#     device-calibrated optimum and every REFFT_* knob is A/B-only. Exporting
#     none of them is therefore the optimal schedule: HMX dual-buffer WH-I4 MMA
#     linear, flash_hmx prefill SDPA, fused_fp16+dequant_u8 decode SDPA, DSP
#     lm_head + argmax, and max-performance power mode (on unless disabled).
#   * --sampler is left at the binary default (greedy), so runs are
#     deterministic and comparable across devices.
#   * --warmup false: the SmolVLM serving path pins all decode/prefill programs
#     and weight pages at LoadBundle, so the binary's internal warmup adds a
#     hidden C=256 generation without improving steady state. The bench harness
#     runs its own discarded warmup iteration instead (BENCH_WARMUP_ITERS).
BACKEND="${BACKEND:-hexagon}"
RUNNER_DEVICE_ID="${RUNNER_DEVICE_ID:-0}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-32}"
WARMUP="${WARMUP:-false}"
SAMPLER="${SAMPLER:-greedy}"

# Bench repetition policy.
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
  [[ -n "${ADB}" ]] || die "adb not found; install platform-tools or set ADB=/path/to/adb"
  if [[ -n "${ANDROID_SERIAL}" ]]; then
    "${ADB}" -s "${ANDROID_SERIAL}" "$@"
  else
    "${ADB}" "$@"
  fi
}

# ---------------------------------------------------- transport abstraction --
# dev_shell <command>       run a shell command on the device
# dev_push  <local> <remote>  copy one file to the device
# dev_mkdir <remote dir...>   create directories on the device
#
# Both transports take the same arguments, so the install and run scripts are
# written once and work for adb and ssh alike.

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

# adb reads ANDROID_SERIAL from the environment and fails with "device '' not
# found" when it is set but empty, so only export it when a serial was chosen.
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
  [[ "${n}" -ge 1 ]] || die "no adb device in 'device' state (adb devices)"
  if [[ -z "${ANDROID_SERIAL}" && "${n}" -gt 1 ]]; then
    die "multiple adb devices attached; set ANDROID_SERIAL=<serial>"
  fi
}

# Environment prefix for every on-device refft-hexagon invocation. The HTP skel
# is resolved through ADSP_LIBRARY_PATH, the host .so through LD_LIBRARY_PATH.
device_env_prefix() {
  local adsp="${DEVICE_ROOT}/lib"
  [[ -n "${EXTRA_ADSP_PATHS}" ]] && adsp="${adsp}:${EXTRA_ADSP_PATHS}"
  printf 'cd %s && LD_LIBRARY_PATH=%s/lib ADSP_LIBRARY_PATH=%s' \
    "${DEVICE_ROOT}" "${DEVICE_ROOT}" "${adsp}"
}

# Human-readable identity of the device under test; used as the perf.yaml key.
device_soc() {
  if [[ "${TARGET_PLATFORM}" == "android" ]]; then
    dev_shell getprop ro.soc.model 2>/dev/null | tr -d '\r'
  else
    dev_shell 'cat /sys/devices/soc0/machine 2>/dev/null || echo unknown' | tr -d '\r'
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
