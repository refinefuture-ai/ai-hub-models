#!/usr/bin/env bash
# Hard-coded: only 10.10.0.213 + Hexagon v73 skel SO.
# Usage: bash .../start_visa_213_v73.sh [path-to-v73.so]
set -euo pipefail
DEVICE_IP="10.10.0.213"
REMOTE="root@${DEVICE_IP}"
PASS="${REFFT_SSH_PASSWORD:-oelinux123}"
STAGE="/tmp/refft_hexagon_ops_iq9075/visa_server"
# Explicit SO basenames (v73 only — never v81)
# Basename must change when RoPE/HTP body changes — FastRPC caches by name
# (old librefft_hexagon_v73.so silently kept Llama half-split → first_token=16645).
LIB_SO="${REFFT_HEXAGON_LIB_SO:-librefft_hexagon_v73_glm.so}"
SKEL_SO="${REFFT_HEXAGON_SKEL_SO:-librefft_hexagon_skel_v73_glm.so}"
# rope_safe_reint: correct interleaved partial RoPE (first_token=151350).
# force_execrope/postmerge: AEE op=64 on paged pipeline; soft_pair: runs but 151361.
HOST_SKEL="${1:-/workspace/research/tmp/glm46v_skel/librefft_hexagon_v73_rope_safe_reint.so}"

if [[ "${DEVICE_IP}" != "10.10.0.213" ]]; then
  echo "REFUSED: DEVICE_IP must be 10.10.0.213" >&2; exit 2
fi
echo "[start] DEVICE_IP=${DEVICE_IP}"
echo "[start] HOST_SKEL=${HOST_SKEL}"
if [[ -f "${HOST_SKEL}" ]]; then
  echo "[start] skel md5=$(md5sum "${HOST_SKEL}" | awk '{print $1}')"
  sshpass -p "${PASS}" scp -o StrictHostKeyChecking=no -o ConnectTimeout=10 \
    "${HOST_SKEL}" "${REMOTE}:/tmp/librefft_hexagon_v73_deploy.so"
else
  echo "[start] HOST_SKEL missing; will use on-device system v73 if present"
fi

sshpass -p "${PASS}" ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10 "${REMOTE}" bash -s <<REMOTE
set -euo pipefail
STAGE="${STAGE}"
LIB_SO="${LIB_SO}"
SKEL_SO="${SKEL_SO}"
mkdir -p "\${STAGE}"
# visa binary from device aarch64 bazel cache
VISA=""
for c in \
  /var/roothome/.cache/bazel/_bazel_root/*/execroot/_main/bazel-out/aarch64-opt/bin/refft/native/hexagon/visa_server \
  \${STAGE}/visa_server; do
  if [[ -x "\$c" ]]; then VISA="\$c"; break; fi
done
if [[ -z "\${VISA}" ]]; then echo "no visa_server"; exit 1; fi
cp -f "\${VISA}" "\${STAGE}/visa_server"
chmod 755 "\${STAGE}/visa_server"
# SO: prefer host-pushed, else system path
if [[ -f /tmp/librefft_hexagon_v73_deploy.so ]]; then
  SRC=/tmp/librefft_hexagon_v73_deploy.so
elif [[ -f /usr/lib/rfsa/adsp/\${SKEL_SO} ]]; then
  SRC=/usr/lib/rfsa/adsp/\${SKEL_SO}
else
  echo "no v73 so source"; exit 1
fi
cp -f "\${SRC}" "\${STAGE}/\${LIB_SO}"
cp -f "\${SRC}" "\${STAGE}/\${SKEL_SO}"
chmod 755 "\${STAGE}/\${LIB_SO}" "\${STAGE}/\${SKEL_SO}"
rm -f "\${STAGE}/librefft_hexagon_skel_v81.so" "\${STAGE}/librefft_hexagon_v81.so" || true
pkill -9 -x visa_server 2>/dev/null || true
sleep 1
cd "\${STAGE}"
: > "\${STAGE}/server.log"
# Production visa env for GLM L40 ~8.8 warm TPS (with client p768 dual-map):
#   RPC latency 1000us + max performance mode (client generate also re-applies).
nohup env \\
  LD_LIBRARY_PATH="\${STAGE}:/usr/lib" \\
  DSP_LIBRARY_PATH="\${STAGE}:/usr/share/qcom/sa8775p/Qualcomm/IQ9075-EVK/dsp/cdsp:/usr/lib/dsp/cdsp:/usr/lib/rfsa/adsp" \\
  ADSP_LIBRARY_PATH="\${STAGE}:/usr/share/qcom/sa8775p/Qualcomm/IQ9075-EVK/dsp/cdsp:/usr/lib/rfsa/adsp:/usr/lib/dsp/cdsp" \\
  REFFT_HEXAGON_ARCH_VERSION=73 \\
  REFFT_HEXAGON_MODULE_PATH=/\${LIB_SO} \\
  REFFT_HEXAGON_TEST_DEVICE_ID=0 \\
  ./visa_server --runtime=htp 5599 > "\${STAGE}/server.log" 2>&1 < /dev/null &
sleep 2
echo "pid=\$(pgrep -x visa_server)"
md5sum "\${STAGE}/\${LIB_SO}" "\${STAGE}/\${SKEL_SO}"
tr '\0' '\n' < /proc/\$(pgrep -x visa_server)/environ | grep REFFT
head -3 "\${STAGE}/server.log"
REMOTE
echo "[start] done DEVICE_IP=${DEVICE_IP} MODULE=/${LIB_SO} ARCH=73"
