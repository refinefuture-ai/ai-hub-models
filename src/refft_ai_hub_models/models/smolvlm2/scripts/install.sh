#!/usr/bin/env bash
# =============================================================================
#  SmolVLM2 on refft-hexagon -- install
#
#  Brings a clean Hexagon v81 device to a runnable state, from nothing:
#
#    1. download the pinned refft.cpp runtime release asset from GitHub
#    2. verify its sha256 against the pinned digest
#    3. download the SmolVLM2 Hexagon serving bundle from the Hugging Face Hub
#    4. push runtime + bundle to the device and install the HTP skel alias
#    5. push the test image used by the vision prompts
#    6. smoke-run `refft-hexagon version` on the device
#
#  Usage:
#      scripts/install.sh [--tag vYYYY.MM.DD.NN] [--hexagon-version v81]
#                         [--serial <adb-serial>] [--skip-model] [--force]
#      scripts/install.sh --target linux --ssh-host ubuntu@10.0.0.5
#
#  --target android (default) installs over adb and uses the v81 package;
#  --target linux installs over ssh onto an arm64 board and uses the v73 package.
#
#  Env: see scripts/env.sh (REFFT_TAG, HEXAGON_VERSION, HF_REPO_ID, ...)
# =============================================================================
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "${SCRIPTS_DIR}/env.sh"

SKIP_MODEL=0
SKIP_RUNTIME=0
FORCE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    -t|--tag)             REFFT_TAG="$2"; shift 2 ;;
    -v|--hexagon-version) HEXAGON_VERSION="$2"; shift 2 ;;
    -s|--serial)          ANDROID_SERIAL="$2"; shift 2 ;;
    --target)             TARGET_PLATFORM="$2"; shift 2 ;;
    --ssh-host)           SSH_HOST="$2"; shift 2 ;;
    --skip-model)         SKIP_MODEL=1; shift ;;
    --skip-runtime)       SKIP_RUNTIME=1; shift ;;
    --force)              FORCE=1; shift ;;
    -h|--help)            sed -n '2,20p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac
done

# Re-derive anything that depends on the parsed options.
REFFT_RELEASE_URL="https://github.com/${REFFT_REPO}/releases/download/${REFFT_TAG}"
case "${TARGET_PLATFORM}" in
  android) REFFT_ASSET="refft-hexagon_android-aarch64-${HEXAGON_VERSION}.tar.xz" ;;
  linux)   REFFT_ASSET="refft-hexagon_ubuntu-arm64-${HEXAGON_VERSION}.tar.xz" ;;
  *) die "unsupported --target: ${TARGET_PLATFORM} (android|linux)" ;;
esac
# Device paths follow the target, unless the caller pinned them explicitly.
if [[ "${TARGET_PLATFORM}" != "android" ]]; then
  DEVICE_PREFIX="${DEVICE_PREFIX:-/workspace/refinefuture-ai}"
  DEVICE_ROOT="${DEVICE_ROOT_OVERRIDE:-${DEVICE_PREFIX}/refft-hexagon}"
  DEVICE_MODEL_DIR="${DEVICE_MODEL_DIR_OVERRIDE:-${DEVICE_PREFIX}/${MODEL_PKG}}"
  DEVICE_ASSET_DIR="${DEVICE_ASSET_DIR_OVERRIDE:-${DEVICE_PREFIX}/refft-smolvlm2-assets}"
  EXTRA_ADSP_PATHS="${EXTRA_ADSP_PATHS:-/usr/lib/rfsa/adsp:/usr/lib/dsp/cdsp}"
fi
RUNTIME_DIR="${WORK_DIR}/runtime-${TARGET_PLATFORM}-${HEXAGON_VERSION}"

# sha256 of the pinned release assets. Keeps a clean install reproducible and
# catches a silently re-uploaded asset. Unknown tag -> digest check is skipped.
declare -A ASSET_SHA256=(
  ["v2026.07.26.00/refft-hexagon_android-aarch64-v81.tar.xz"]="0ccb918abdc68b7357429c49baa8013fa65ff2746277d20c0cbf67056f0cf575"
  ["v2026.07.26.00/refft-hexagon_ubuntu-arm64-v73.tar.xz"]="24ac3eab89fd50a84df40ad196aac5a9cefdc5ec88c9f56e36065b6fefe610bf"
  ["v2026.07.26.00/refft-hexagon_windows-arm64-v81.zip"]="8de830238e23abbeb9d3a95af0770d146b36ef90de97a67f5fe090fa0ef24bec"
)

# --------------------------------------------------------------- 1. runtime --
download_runtime() {
  local url="${REFFT_RELEASE_URL}/${REFFT_ASSET}"
  local dest="${DOWNLOAD_DIR}/${REFFT_ASSET}"

  if [[ -f "${dest}" && "${FORCE}" -eq 0 ]]; then
    info "cached: ${dest}"
  else
    log "Downloading ${REFFT_TAG} / ${REFFT_ASSET}"
    have curl || die "curl is required"
    curl -fL --retry 3 --progress-bar -o "${dest}.part" "${url}" \
      || die "download failed: ${url}"
    mv "${dest}.part" "${dest}"
  fi

  local want="${ASSET_SHA256["${REFFT_TAG}/${REFFT_ASSET}"]:-}"
  if [[ -n "${want}" ]]; then
    local got
    got="$(sha256sum "${dest}" | cut -d' ' -f1)"
    [[ "${got}" == "${want}" ]] || die "sha256 mismatch for ${REFFT_ASSET}: got ${got} want ${want}"
    info "sha256 ok: ${got}"
  else
    warn "no pinned sha256 for ${REFFT_TAG}/${REFFT_ASSET}; skipping digest check"
  fi

  log "Extracting to ${RUNTIME_DIR}"
  rm -rf "${RUNTIME_DIR}"
  mkdir -p "${RUNTIME_DIR}"
  tar -xJf "${dest}" -C "${RUNTIME_DIR}" --strip-components=1
  # The Linux package links against the system libstdc++ and ships no libc++.
  [[ -x "${RUNTIME_DIR}/bin/refft-hexagon" ]] || chmod +x "${RUNTIME_DIR}/bin/refft-hexagon"
  [[ -f "${RUNTIME_DIR}/lib/librefft_hexagon_${HEXAGON_VERSION}.so" ]] \
    || die "asset has no lib/librefft_hexagon_${HEXAGON_VERSION}.so"
  info "runtime: ${RUNTIME_DIR}"
}

push_runtime() {
  require_device
  log "Pushing runtime to ${DEVICE_ROOT} (${TARGET_PLATFORM})"
  dev_mkdir "${DEVICE_ROOT}/bin" "${DEVICE_ROOT}/lib"
  dev_push "${RUNTIME_DIR}/bin/refft-hexagon" "${DEVICE_ROOT}/bin/refft-hexagon"
  dev_shell "chmod 755 ${DEVICE_ROOT}/bin/refft-hexagon"
  local so
  for so in "${RUNTIME_DIR}"/lib/*.so; do
    dev_push "${so}" "${DEVICE_ROOT}/lib/$(basename "${so}")"
  done
  # FastRPC resolves the DSP image by its skel name; ship it under both names so
  # ADSP_LIBRARY_PATH lookup succeeds regardless of which one the stub requests.
  dev_shell "cp -f ${DEVICE_ROOT}/lib/librefft_hexagon_${HEXAGON_VERSION}.so \
                   ${DEVICE_ROOT}/lib/librefft_hexagon_skel_${HEXAGON_VERSION}.so"
  info "device runtime: ${DEVICE_ROOT}"
}

# ----------------------------------------------------------------- 2. model --
BUNDLE_FILES=(
  serving_manifest.json
  metadata.json
  tokenizer.json
  tokenizer_config.json
  chat_template.json
  embed_f16.bin
  norms_f16.bin
  page_0.bin
  vision_meta_f16.bin
  vision_page_0.bin
  vision_host_patch_w_f32.bin
  vision_host_patch_b_f32.bin
  vision_host_pos_f32.bin
  vision_host_conn_w_f32.bin
  programs/decode.bin
  programs/prefill_C14_base0_lm1.bin
  programs/prefill_C64_base0_lm1.bin
  programs/prefill_C78_base0_lm1.bin
  programs/prefill_C96_base0_lm1.bin
  programs/prefill_C128_base0_lm1.bin
  programs/prefill_C128_rtbase_lm0.bin
  programs/prefill_C128_rtbase_lm1.bin
  programs/prefill_C192_base0_lm1.bin
  programs/prefill_C256_base0_lm1.bin
  programs/vision_encoder.bin
  programs/vision_connector.bin
)

download_bundle() {
  log "Downloading serving bundle ${HF_REPO_ID} / ${MODEL_PKG}"
  mkdir -p "${BUNDLE_DIR}/programs"
  local rel url dest
  for rel in "${BUNDLE_FILES[@]}"; do
    dest="${BUNDLE_DIR}/${rel}"
    if [[ -s "${dest}" && "${FORCE}" -eq 0 ]]; then
      continue
    fi
    url="https://huggingface.co/${HF_REPO_ID}/resolve/${HF_REVISION}/${MODEL_PKG}/${rel}"
    info "get ${rel}"
    curl -fL --retry 3 --progress-bar -o "${dest}.part" "${url}" \
      || die "download failed: ${url}"
    mv "${dest}.part" "${dest}"
  done
  [[ -s "${BUNDLE_DIR}/serving_manifest.json" ]] || die "bundle missing serving_manifest.json"
  info "bundle: ${BUNDLE_DIR}"
}

push_bundle() {
  require_device
  log "Pushing bundle to ${DEVICE_MODEL_DIR}"
  dev_mkdir "${DEVICE_MODEL_DIR}/programs"
  local rel
  for rel in "${BUNDLE_FILES[@]}"; do
    dev_push "${BUNDLE_DIR}/${rel}" "${DEVICE_MODEL_DIR}/${rel}"
  done
  info "device bundle: ${DEVICE_MODEL_DIR}"
}

# ------------------------------------------------------------- 3. test data --
push_assets() {
  require_device
  local ppm="${WORK_DIR}/vision_test_512.ppm"
  if [[ ! -s "${ppm}" || "${FORCE}" -eq 1 ]]; then
    log "Generating vision test image"
    "${PYTHON_BIN}" "${SCRIPTS_DIR}/make_test_image.py" --out "${ppm}"
  fi
  dev_mkdir "${DEVICE_ASSET_DIR}"
  dev_push "${ppm}" "${DEVICE_ASSET_DIR}/vision_test_512.ppm"
  info "device image: ${DEVICE_ASSET_DIR}/vision_test_512.ppm"
}

# ------------------------------------------------------------------- 4. smoke --
smoke() {
  require_device
  log "Device smoke test"
  info "soc=$(device_soc) model=$(device_model)"
  dev_shell "$(device_env_prefix) ./bin/refft-hexagon version"
}

main() {
  log "refft.cpp ${REFFT_TAG} / ${HEXAGON_VERSION} -> SmolVLM2 (${MODEL_PKG})"
  info "SKIP_DOWNLOAD=${SKIP_DOWNLOAD:-0} TARGET=${TARGET_PLATFORM} SSH_HOST=${SSH_HOST:-}"
  if [[ "${SKIP_DOWNLOAD:-0}" == "1" ]]; then
    log "Skip downloads; verify on-device assets at ${DEVICE_MODEL_DIR}"
    require_device
    if [[ "${SKIP_RUNTIME}" -eq 0 ]]; then
      if [[ -d "${RUNTIME_DIR}/bin" ]]; then
        push_runtime
      else
        warn "no local RUNTIME_DIR=${RUNTIME_DIR}; keep device runtime as-is"
      fi
    fi
    if [[ "${SKIP_MODEL}" -eq 0 ]]; then
      dev_shell "[ -f ${DEVICE_MODEL_DIR}/serving_manifest.json ] || [ -f ${DEVICE_MODEL_DIR}/metadata.json ]" \
        || die "bundle missing on device: ${DEVICE_MODEL_DIR} (set DEVICE_MODEL_DIR or SKIP_DOWNLOAD=0)"
      info "device bundle: ${DEVICE_MODEL_DIR}"
    fi
  else
    if [[ "${SKIP_RUNTIME}" -eq 0 ]]; then
      download_runtime
      push_runtime
    fi
    if [[ "${SKIP_MODEL}" -eq 0 ]]; then
      download_bundle
      push_bundle
    fi
  fi
  if [[ "${TARGET_PLATFORM}" == "android" ]] || [[ "${SKIP_DOWNLOAD:-0}" != "1" ]]; then
    push_assets || warn "asset push skipped"
  fi
  smoke
  log "Installation complete"
  info "run a prompt:   scripts/run_cli.sh --prompt 'Hello, who are you?'"
  info "run the tests:  scripts/run_tests.sh"
  info "run the bench:  scripts/run_perf.sh   # regenerates perf.yaml"
}

main "$@"
