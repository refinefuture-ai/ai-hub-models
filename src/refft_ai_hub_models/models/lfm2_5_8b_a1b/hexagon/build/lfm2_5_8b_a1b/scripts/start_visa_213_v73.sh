#!/usr/bin/env bash
# Install / restart visa_server + v73 skel on IQ-9075 @ 10.10.0.213.
# Pattern mirrors models/glm46v/scripts/start_visa_213_v73.sh:
#   unique SO basename, STAGE dir on ADSP path, system libcdsprpc.
#
# Usage:
#   bash refft/native/hexagon/python/models/lfm25/scripts/start_visa_213_v73.sh \
#     [path-to-v73.so]
set -euo pipefail
DEVICE_IP="${DEVICE_IP:-10.10.0.213}"
REMOTE="root@${DEVICE_IP}"
PASS="${REFFT_SSH_PASSWORD:-oelinux123}"
STAGE="${REMOTE_STAGE:-/tmp/refft_hexagon_ops_iq9075/lfm25_visa}"
# Unique basenames so FastRPC does not reuse a cached wrong skel.
LIB_SO="${REFFT_HEXAGON_LIB_SO:-librefft_hexagon_v73_lfm.so}"
SKEL_SO="${REFFT_HEXAGON_SKEL_SO:-librefft_hexagon_skel_v73_lfm.so}"
HOST_SKEL="${1:-}"

ssh_cmd() {
  if command -v sshpass >/dev/null 2>&1; then
    sshpass -p "${PASS}" ssh -o StrictHostKeyChecking=no -o ConnectTimeout=15 "$@"
  else
    # expect fallback
    expect <<EOF
set timeout 30
spawn ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null "$@"
expect {
  -re "(?i)password:" { send "${PASS}\r"; exp_continue }
  eof
}
EOF
  fi
}

scp_cmd() {
  if command -v sshpass >/dev/null 2>&1; then
    sshpass -p "${PASS}" scp -o StrictHostKeyChecking=no -o ConnectTimeout=15 "$@"
  else
    expect <<EOF
set timeout 60
spawn scp -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null "$@"
expect {
  -re "(?i)password:" { send "${PASS}\r"; exp_continue }
  eof
}
EOF
  fi
}

echo "[start] DEVICE_IP=${DEVICE_IP} STAGE=${STAGE}"
if [[ -n "${HOST_SKEL}" && -f "${HOST_SKEL}" ]]; then
  echo "[start] push HOST_SKEL=${HOST_SKEL} md5=$(md5sum "${HOST_SKEL}" | awk '{print $1}')"
  scp_cmd "${HOST_SKEL}" "${REMOTE}:/tmp/librefft_hexagon_v73_deploy.so"
fi

ssh_cmd "${REMOTE}" bash -s <<REMOTE
set -euo pipefail
STAGE="${STAGE}"
LIB_SO="${LIB_SO}"
SKEL_SO="${SKEL_SO}"
mkdir -p "\${STAGE}/logs"
# Prefer ops-stage skel (DeepK dual-ACC + silu_mul_fp16).
SRC=""
for c in \
  /tmp/librefft_hexagon_v73_deploy.so \
  /var/refft_smolvlm2/lib/librefft_hexagon_v73.so \
  /data/lfm_visa/ops_librefft_hexagon_v73.so \
  /data/lfm_visa/librefft_hexagon_v73.so \
  /librefft_hexagon_v73.so; do
  if [[ -f "\$c" ]]; then SRC="\$c"; break; fi
done
if [[ -z "\${SRC}" ]]; then echo "no v73 skel source"; exit 1; fi
echo "[start] SRC=\${SRC} size=\$(stat -c%s \${SRC})"

# visa_server
VISA=""
for c in \
  /data/lfm_visa/visa_server \
  /var/roothome/.cache/bazel/_bazel_root/*/execroot/_main/bazel-out/aarch64-opt/bin/refft/native/hexagon/visa_server \
  \${STAGE}/visa_server; do
  if [[ -x "\$c" ]]; then VISA="\$c"; break; fi
done
if [[ -z "\${VISA}" ]]; then echo "no visa_server"; exit 1; fi
cp -f "\${VISA}" "\${STAGE}/visa_server"
chmod 755 "\${STAGE}/visa_server"
cp -f "\${SRC}" "\${STAGE}/\${LIB_SO}"
cp -f "\${SRC}" "\${STAGE}/\${SKEL_SO}"
# Also at / so MODULE_PATH=/basename resolves
cp -f "\${SRC}" "/\${LIB_SO}"
chmod 755 "\${STAGE}/\${LIB_SO}" "\${STAGE}/\${SKEL_SO}" "/\${LIB_SO}"

# Kill only visa_server by exact name (never pkill -f self-match).
killall -9 visa_server 2>/dev/null || true
sleep 1

# Ensure cdsprpcd is up (system one).
if ! pgrep -x cdsprpcd >/dev/null 2>&1; then
  nohup /usr/sbin/cdsprpcd >/var/log/refft/cdsprpcd.log 2>&1 &
  nohup /usr/sbin/cdsprpcd rootpd cdsp1 >/var/log/refft/cdsp1rpcd.log 2>&1 &
  sleep 1
fi
chmod a+rw /dev/fastrpc-cdsp /dev/fastrpc-cdsp1 /dev/dma_heap/system 2>/dev/null || true

cd "\${STAGE}"
: > "\${STAGE}/logs/server.log"
# System libcdsprpc first (matches kernel). STAGE first on ADSP path so
# FastRPC loads our unique basename, not a vendor IQ9075-EVK copy.
nohup env \\
  LD_LIBRARY_PATH="\${STAGE}:/usr/lib" \\
  DSP_LIBRARY_PATH="\${STAGE}:/usr/lib/dsp/cdsp:/usr/lib/rfsa/adsp" \\
  ADSP_LIBRARY_PATH="\${STAGE}:/usr/lib/rfsa/adsp:/usr/lib/dsp/cdsp" \\
  CDSP_LIBRARY_PATH="\${STAGE}:/usr/lib/dsp/cdsp:/usr/lib/rfsa/adsp" \\
  REFFT_HEXAGON_ARCH_VERSION=73 \\
  REFFT_HEXAGON_MODULE_PATH=/\${LIB_SO} \\
  REFFT_HEXAGON_TEST_DEVICE_ID=0 \\
  ./visa_server --runtime=htp 5599 >"\${STAGE}/logs/server.log" 2>&1 < /dev/null &
sleep 2
echo "pid=\$(pgrep -x visa_server || true)"
md5sum "\${STAGE}/\${LIB_SO}" "/\${LIB_SO}"
head -5 "\${STAGE}/logs/server.log"
REMOTE
echo "[start] done DEVICE_IP=${DEVICE_IP} MODULE=/${LIB_SO} ARCH=73 STAGE=${STAGE}"
