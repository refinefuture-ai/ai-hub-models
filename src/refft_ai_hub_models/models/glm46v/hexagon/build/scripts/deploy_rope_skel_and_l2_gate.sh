#!/usr/bin/env bash
# Deploy interleaved-RoPE skel to 10.10.0.213 and gate L2 first_token==70725.
#
# Prerequisites:
#   - Device reachable: root@10.10.0.213 (password oelinux123)
#   - Skel built: /workspace/research/tmp/glm46v_skel/librefft_hexagon_skel_v73_rope_interleaved_*.so
#   - visa_server tree at /tmp/refft_hexagon_ops_iq9075/visa_server on device
#
# Usage (from repo root):
#   bash refft/native/hexagon/python/models/glm46v/scripts/deploy_rope_skel_and_l2_gate.sh
#   SKEL=/path/to/librefft_hexagon_v73.so bash .../deploy_rope_skel_and_l2_gate.sh
#
# Does NOT hard-kill cdsprpcd (that wedges FastRPC). Only restarts visa_server.
set -euo pipefail

DEVICE_IP="${DEVICE_IP:-10.10.0.213}"
REMOTE="root@${DEVICE_IP}"
export REFFT_SSH_PASSWORD="${REFFT_SSH_PASSWORD:-oelinux123}"
export REFFT_REMOTE_HOST="${REMOTE}"
STAGE="${STAGE:-/tmp/refft_hexagon_ops_iq9075/visa_server}"
SKEL_DIR="${SKEL_DIR:-/workspace/research/tmp/glm46v_skel}"
# Prefer newest staged skel unless SKEL is set explicitly.
if [[ -z "${SKEL:-}" ]]; then
  SKEL="$(ls -t "${SKEL_DIR}"/librefft_hexagon_skel_v73_rope_interleaved_*.so 2>/dev/null | head -1 || true)"
fi
if [[ -z "${SKEL}" || ! -f "${SKEL}" ]]; then
  echo "[deploy] missing SKEL under ${SKEL_DIR}" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}" && while [[ ! -d refft/native/hexagon/python && "$(pwd)" != / ]]; do cd ..; done; pwd)"

echo "[deploy] device=${DEVICE_IP} skel=$(basename "${SKEL}") md5=$(md5sum "${SKEL}" | awk '{print $1}')"

# ---- push skel ----
sshpass -p "${REFFT_SSH_PASSWORD}" scp -o StrictHostKeyChecking=accept-new \
  -o ConnectTimeout=10 "${SKEL}" "${REMOTE}:/tmp/librefft_hexagon_v73_deploy.so"

sshpass -p "${REFFT_SSH_PASSWORD}" ssh -o StrictHostKeyChecking=accept-new \
  -o ConnectTimeout=10 "${REMOTE}" bash -s <<REMOTE
set -euo pipefail
STAGE="${STAGE}"
mkdir -p "\${STAGE}"
cp -f /tmp/librefft_hexagon_v73_deploy.so "\${STAGE}/librefft_hexagon_v73.so"
cp -f /tmp/librefft_hexagon_v73_deploy.so "\${STAGE}/librefft_hexagon_skel_v73.so"
chmod 755 "\${STAGE}/librefft_hexagon_v73.so" "\${STAGE}/librefft_hexagon_skel_v73.so"
md5sum "\${STAGE}/librefft"*.so
# Soft restart visa only (do NOT kill cdsprpcd)
pkill -9 -x visa_server 2>/dev/null || true
sleep 1
cd "\${STAGE}"
: > "\${STAGE}/server.log"
nohup env \\
  LD_LIBRARY_PATH="\${STAGE}:/usr/lib" \\
  DSP_LIBRARY_PATH="\${STAGE}:/usr/share/qcom/sa8775p/Qualcomm/IQ9075-EVK/dsp/cdsp:/usr/lib/dsp/cdsp:/usr/lib/rfsa/adsp" \\
  ADSP_LIBRARY_PATH="\${STAGE}:/usr/share/qcom/sa8775p/Qualcomm/IQ9075-EVK/dsp/cdsp:/usr/lib/rfsa/adsp:/usr/lib/dsp/cdsp" \\
  REFFT_HEXAGON_ARCH_VERSION=73 \\
  REFFT_HEXAGON_MODULE_PATH=/librefft_hexagon_v73.so \\
  REFFT_HEXAGON_TEST_DEVICE_ID=0 \\
  ./visa_server --runtime=htp 5599 > "\${STAGE}/server.log" 2>&1 < /dev/null &
sleep 2
pgrep -af visa_server || { echo "[deploy] visa_server failed"; cat "\${STAGE}/server.log"; exit 1; }
head -5 "\${STAGE}/server.log"
REMOTE

# ---- L2 gate ----
export REFFT_VISA_LINEAR_DEEPK="${REFFT_VISA_LINEAR_DEEPK:-0}"
export LAYERS=2
export NEW_TOKENS=4
export PROMPT="${PROMPT:-Who are you?}"
export QUANT_DIR="${QUANT_DIR:-/workspace/research/tmp/GLM-4.6V-Flash-W4DA16-PERF}"

echo "[deploy] L2 gate (expect first_token=70725)…"
LOG=/tmp/glm46v_l2_rope_gate.log
set +e
bash "${REPO_ROOT}/refft/native/hexagon/python/models/glm46v/scripts/run_cli_on_213.sh" \
  2>&1 | tee "${LOG}"
rc=${PIPESTATUS[0]}
set -e

# Parse first_token
ft="$(grep -oE 'first_token=[0-9]+' "${LOG}" | tail -1 | cut -d= -f2 || true)"
echo "[deploy] first_token=${ft:-?} rc=${rc}"
if [[ "${ft}" == "70725" ]]; then
  echo "[deploy] GATE PASS: L2 first_token=70725 (HF-aligned interleaved RoPE)"
  exit 0
fi
echo "[deploy] GATE FAIL: want first_token=70725 got ${ft:-none}" >&2
echo "[deploy] tail:" >&2
tail -20 "${LOG}" >&2
exit 2
