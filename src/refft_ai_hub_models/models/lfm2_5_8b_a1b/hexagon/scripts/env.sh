#!/usr/bin/env bash
# =============================================================================
#  refft-ai-hub-models / lfm2_5_8b_a1b -- shared environment
#
#  Product path only: refft-hexagon cli --model LFM2.5-8B-A1B-w4.refft
#  Primary board: IQ-9075 @ 10.10.0.151 (v73, ubuntu).
# =============================================================================
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HARDWARE_ROOT="$(cd "${SCRIPTS_DIR}/.." && pwd)"
MODEL_ROOT="$(cd "${SCRIPTS_DIR}/../.." && pwd)"

# ------------------------------------------------------------------ product --
# Serving pack ships programs under world{1,2}/programs/.
MODEL_DIR_NAME="${MODEL_DIR_NAME:-LFM2.5-8B-A1B-w4.refft}"
# On 151 the verified pack lives under /tmp (export_lfm25_serving_bundle output).
DEVICE_MODEL_DIR="${DEVICE_MODEL_DIR:-/tmp/${MODEL_DIR_NAME}}"
# Product binary + skel (from tasks/refft-hexagon/ubuntu-arm64-v73/run_lfm25_on_151.sh).
DEVICE_ROOT="${DEVICE_ROOT:-/tmp/refft_lfm25_product}"
REFFT_HEXAGON_BIN="${REFFT_HEXAGON_BIN:-./refft-hexagon}"
SKEL_BASENAME="${SKEL_BASENAME:-librefft_hexagon_v73.so}"

TARGET_PLATFORM="${TARGET_PLATFORM:-linux}"
HEXAGON_VERSION="${HEXAGON_VERSION:-v73}"
BACKEND="${BACKEND:-hexagon}"

# -------------------------------------------------------------- device ssh --
SSH_HOST="${SSH_HOST:-ubuntu@10.10.0.151}"
SSH_BIN="${SSH_BIN:-ssh}"
SSH_OPTS="${SSH_OPTS:--o StrictHostKeyChecking=accept-new -o ConnectTimeout=20}"
SSH_PASSWORD="${SSH_PASSWORD:-${REFFT_SSH_PASSWORD:-}}"
PKG_LIB_DIR="${PKG_LIB_DIR:-/workspace/refinefuture-ai/pkg-root/usr/lib/aarch64-linux-gnu}"
EXTRA_ADSP_PATHS="${EXTRA_ADSP_PATHS:-/usr/lib/rfsa/adsp:/usr/lib/dsp/cdsp:/usr/lib/dsp/cdsp1:/}"

# Single HTP = 1, dual HTP = 2. Bench sweeps both when WORLD_SIZES is "1,2".
WORLD_SIZE="${WORLD_SIZE:-1}"
WORLD_SIZES="${WORLD_SIZES:-1,2}"

# ---------------------------------------------------------------- run knobs --
RUNNER_DEVICE_ID="${RUNNER_DEVICE_ID:-0}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-32}"
SAMPLER="${SAMPLER:-greedy}"
WARMUP="${WARMUP:-false}"
export REFFT_HEXAGON_ARCH_VERSION="${REFFT_HEXAGON_ARCH_VERSION:-73}"
export REFFT_HEXAGON_MAX_PERFORMANCE_MODE="${REFFT_HEXAGON_MAX_PERFORMANCE_MODE:-1}"
export REFFT_HEXAGON_MODULE_PATH="${REFFT_HEXAGON_MODULE_PATH:-/${SKEL_BASENAME}}"

BENCH_ITERS="${BENCH_ITERS:-2}"
BENCH_WARMUP_ITERS="${BENCH_WARMUP_ITERS:-1}"
# Optional: host path to product bin for install --push-runtime
HOST_PRODUCT_DIR="${HOST_PRODUCT_DIR:-}"

# ---------------------------------------------------------------- host dirs --
WORK_DIR="${WORK_DIR:-${HARDWARE_ROOT}/.work}"
REPORT_DIR="${REPORT_DIR:-${HARDWARE_ROOT}/reports}"
PROMPTS_DIR="${PROMPTS_DIR:-${MODEL_ROOT}/prompts}"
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

dev_shell() {
  [[ -n "${SSH_HOST}" ]] || die "needs SSH_HOST=user@host"
  ssh_cmd "$@"
}

require_device() {
  [[ -n "${SSH_HOST}" ]] || die "needs SSH_HOST=user@host"
  dev_shell true >/dev/null 2>&1 || die "cannot ssh to ${SSH_HOST}"
}

# Kill visa_server (holds CDSP) and stale product CLI before refft-hexagon.
# Aligns with multi_htp/push_151: visa must not share the DSP with product path.
device_kill_interfering() {
  dev_shell "bash -s" <<'EOS'
set -euo pipefail
if pgrep -x visa_server >/dev/null 2>&1; then
  echo "[prep] kill visa_server: $(pgrep -x visa_server | tr '\n' ' ')"
  pkill -x visa_server 2>/dev/null || true
  sleep 1
  pkill -9 -x visa_server 2>/dev/null || true
fi
# Only product-path refft-hexagon under DEVICE_ROOT-like dirs; avoid broad kill.
if pgrep -x refft-hexagon >/dev/null 2>&1; then
  echo "[prep] kill refft-hexagon: $(pgrep -x refft-hexagon | tr '\n' ' ')"
  pkill -x refft-hexagon 2>/dev/null || true
  sleep 1
  pkill -9 -x refft-hexagon 2>/dev/null || true
fi
# Confirm gone
pgrep -x visa_server >/dev/null 2>&1 && echo "[prep] WARN: visa_server still alive" >&2 || true
EOS
}

# Production clocks: performance governor + min_freq=max_freq @ 2.36GHz.
# Must run with sudo -n (same as tasks/.../set_max_performance.sh).
device_set_max_performance() {
  dev_shell "bash -s" <<'EOS'
set -euo pipefail
for s in \
  /tmp/set_max_performance.sh \
  /tmp/refft_hexagon_ops_iq9075/visa_server/set_max_performance.sh; do
  if [[ -x "$s" ]]; then
    echo "[prep] max_perf via $s"
    sudo -n bash "$s" 2>&1 | tail -20 || bash "$s" 2>&1 | tail -20 || true
    break
  fi
done
# Report governors (expect performance + min==max).
gov="$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo '?')"
cur="$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq 2>/dev/null || echo '?')"
mn="$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq 2>/dev/null || echo '?')"
mx="$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq 2>/dev/null || echo '?')"
echo "[prep] cpu0 governor=${gov} cur=${cur} min=${mn} max=${mx}"
EOS
}

# fastrpc nodes + dual cdsprpcd + skel install (product MODULE_PATH=/basename).
device_prep_fastrpc() {
  local world="${1:-${WORLD_SIZE}}"
  dev_shell "bash -s" <<EOS
set -euo pipefail
ROOT='${DEVICE_ROOT}'
SO="\${ROOT}/librefft_hexagon_v73.so"
if [[ -f "\${SO}" ]]; then
  for d in /usr/lib/rfsa/adsp /usr/lib/dsp/cdsp /usr/lib/dsp/cdsp1; do
    sudo -n install -m 0755 "\${SO}" "\$d/librefft_hexagon_v73.so" 2>/dev/null || true
  done
fi
sudo -n chmod 666 /dev/fastrpc-cdsp /dev/fastrpc-cdsp-secure \
  /dev/fastrpc-cdsp1 /dev/fastrpc-cdsp1-secure 2>/dev/null || true
# Dual needs both CDSP domains (cdsp + cdsp1).
if [[ -x /usr/sbin/cdsprpcd ]]; then
  pgrep -x cdsprpcd >/dev/null 2>&1 || sudo -n /usr/sbin/cdsprpcd >/dev/null 2>&1 &
  if [[ '${world}' == '2' ]] || [[ '${WORLD_SIZES:-}' == *2* ]]; then
    sudo -n /usr/sbin/cdsprpcd rootpd cdsp1 >/dev/null 2>&1 &
  fi
  sleep 1 || true
fi
EOS
}

# Full pre-flight before any product run (kill visa → max_perf → fastrpc).
prepare_device_for_product() {
  local world="${1:-${WORLD_SIZE}}"
  log "prepare device (kill visa_server, max_perf, fastrpc) world=${world}"
  device_kill_interfering
  device_set_max_performance
  device_prep_fastrpc "${world}"
}

# Env prefix for refft-hexagon on device.
# Mirrors tasks/refft-hexagon/ubuntu-arm64-v73/run_lfm25_on_151.sh exactly:
#   LD_LIBRARY_PATH, DSP/ADSP paths, ARCH=73, MODULE_PATH=/skel,
#   PHYSICAL_HTP_COUNT=world, DEVICE_WORLD=world, MAX_PERFORMANCE_MODE=1
# CLI also requires: --model --world_size --print_perf_metrics
device_env_prefix() {
  local world="${1:-${WORLD_SIZE}}"
  # Historical ADSP order: /usr/lib/rfsa/adsp first, then DSP_LIBRARY_PATH.
  local dsp="${DEVICE_ROOT}:/usr/lib/dsp/cdsp:/usr/lib/dsp/cdsp1:/usr/lib/rfsa/adsp"
  local adsp="/usr/lib/rfsa/adsp:${dsp}"
  printf 'cd %s && LD_LIBRARY_PATH=%s:%s:%s DSP_LIBRARY_PATH=%s ADSP_LIBRARY_PATH=%s REFFT_HEXAGON_MODULE_PATH=%s REFFT_HEXAGON_ARCH_VERSION=%s REFFT_HEXAGON_MAX_PERFORMANCE_MODE=%s REFFT_HEXAGON_PHYSICAL_HTP_COUNT=%s REFFT_HEXAGON_DEVICE_WORLD=%s' \
    "${DEVICE_ROOT}" \
    "${DEVICE_ROOT}" "${PKG_LIB_DIR}" "\${LD_LIBRARY_PATH:-}" \
    "${dsp}" "${adsp}" \
    "${REFFT_HEXAGON_MODULE_PATH}" \
    "${REFFT_HEXAGON_ARCH_VERSION}" \
    "${REFFT_HEXAGON_MAX_PERFORMANCE_MODE}" \
    "${world}" "${world}"
}

mkdir -p "${WORK_DIR}" "${REPORT_DIR}"
