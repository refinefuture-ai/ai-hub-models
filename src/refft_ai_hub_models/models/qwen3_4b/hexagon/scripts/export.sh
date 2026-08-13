#!/usr/bin/env bash
# =============================================================================
#  Qwen3-4B — export a single-file RFTB (weights + programs)
#
#  Writes one RFTB per HTP count (never mixed):
#    --worlds 1  .work/Qwen3-4B-Instruct-2507-w4.refft
#                (full WH-I4, no device collective ops)
#    --worlds 2  .work/Qwen3-4B-Instruct-2507-w4-2htp.refft
#                (rank-sharded WH-I4 + 2 all-reduces/layer)
#
#  Usage:
#      scripts/export.sh
#      scripts/export.sh --push
#      scripts/export.sh --reuse-pages /path/to/page_bins
#      scripts/export.sh --worlds 1
#      scripts/export.sh --worlds 2 --push
#      scripts/export.sh --prefill-Cs 16,32,64,128 --kv-tokens 1024
# =============================================================================
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "${SCRIPTS_DIR}/env.sh"

PUSH=0
REUSE_PAGES="${REUSE_PAGES:-}"
WORLDS="${WORLDS:-1}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --push)           PUSH=1; shift ;;
    --reuse-pages)    REUSE_PAGES="$2"; shift 2 ;;
    --quant-dir)      QUANT_DIR="$2"; shift 2 ;;
    --worlds)         WORLDS="$2"; shift 2 ;;
    --prefill-Cs)     PREFILL_CS="$2"; shift 2 ;;
    --kv-tokens)      KV_TOKENS="$2"; shift 2 ;;
    --layers)         LAYERS="$2"; shift 2 ;;
    --package-name)   PACKAGE_NAME="$2"; PACKAGE_NAME_SET=1; RFTB_LOCAL="${WORK_DIR}/${PACKAGE_NAME}"; DEVICE_MODEL="${DEVICE_ROOT}/${PACKAGE_NAME}"; shift 2 ;;
    --out)            RFTB_LOCAL="$2"; RFTB_OUT_SET=1; shift 2 ;;
    -h|--help)        sed -n '2,20p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac
done

ensure_venv
[[ -d "${QUANT_DIR}" ]] || die "weight repo missing: ${QUANT_DIR}"
[[ -f "${QUANT_DIR}/model.safetensors" ]] || die "model.safetensors missing under ${QUANT_DIR}"

case "${WORLDS}" in
  1|2) ;;
  *) die "export 1× and 2× separately: --worlds 1 or --worlds 2 (not '${WORLDS}')" ;;
esac
SAVED_OUT="${RFTB_LOCAL}"
apply_world_paths "${WORLDS}"
if [[ -n "${RFTB_OUT_SET:-}" ]]; then
  RFTB_LOCAL="${SAVED_OUT}"
fi

prepare_pages() {
  if [[ -n "${REUSE_PAGES}" ]]; then
    [[ -f "${REUSE_PAGES}/page_0.bin" ]] || die "no page_0.bin under ${REUSE_PAGES}"
    printf '%s\n' "${REUSE_PAGES}"
    return
  fi
  if [[ -f "${PAGES_DIR}/page_0.bin" && -f "${PAGES_DIR}/metadata.json" ]]; then
    info "reuse host pages ${PAGES_DIR}"
    printf '%s\n' "${PAGES_DIR}"
    return
  fi
  require_device
  if dev_shell "test -f ${DEVICE_PAGES_DIR}/page_0.bin && test -f ${DEVICE_PAGES_DIR}/metadata.json"; then
    log "pull cached pages ${SSH_HOST}:${DEVICE_PAGES_DIR} → ${PAGES_DIR}"
    mkdir -p "${PAGES_DIR}"
    scp_cmd -q "${SSH_HOST}:${DEVICE_PAGES_DIR}/metadata.json" "${PAGES_DIR}/metadata.json"
    local i
    for i in 0 1 2 3; do
      if dev_shell "test -f ${DEVICE_PAGES_DIR}/page_${i}.bin"; then
        log "  page_${i}.bin"
        scp_cmd "${SSH_HOST}:${DEVICE_PAGES_DIR}/page_${i}.bin" "${PAGES_DIR}/page_${i}.bin"
      fi
    done
    [[ -f "${PAGES_DIR}/page_0.bin" ]] || die "failed to pull page_0.bin"
    printf '%s\n' "${PAGES_DIR}"
    return
  fi
  info "no cached pages; export will pack WH-I4 from ${QUANT_DIR}"
  printf '\n'
}

pages=""
if [[ "${WORLDS}" == "1" ]]; then
  pages="$(prepare_pages)"
else
  info "2×HTP packs its own rank shards from ${QUANT_DIR} (1× pages are not reused)"
fi

export PYTHONPATH="${HARDWARE_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
CMD=(
  "${PYTHON_BIN}" -m qwen3_4b.export.export_serving_refft
  --quant_dir "${QUANT_DIR}"
  --out_root "${WORK_DIR}"
  --package_name "${PACKAGE_NAME}"
  --rftb_out "${RFTB_LOCAL}"
  --layers "${LAYERS}"
  --prefill_Cs "${PREFILL_CS}"
  --kv_tokens "${KV_TOKENS}"
  --weight_layout wh_dual
  --worlds "${WORLDS}"
)
if [[ -n "${pages}" ]]; then
  CMD+=(--reuse_pages_dir "${pages}")
fi

log "export RFTB  layers=${LAYERS}  C=${PREFILL_CS}  kv=${KV_TOKENS}  worlds=${WORLDS}"
info "out=${RFTB_LOCAL}"
"${CMD[@]}"
[[ -f "${RFTB_LOCAL}" ]] || die "RFTB not written: ${RFTB_LOCAL}"
info "rftb $(du -h "${RFTB_LOCAL}" | awk '{print $1}')  $(file -b "${RFTB_LOCAL}" | tr -d '\n')"

if [[ "${PUSH}" -eq 1 ]]; then
  require_runtime
  log "push ${RFTB_LOCAL} → ${SSH_HOST}:${DEVICE_MODEL}"
  dev_mkdir "${DEVICE_ROOT}"
  dev_push "${RFTB_LOCAL}" "${DEVICE_MODEL}.new"
  dev_shell "mv -f ${DEVICE_MODEL}.new ${DEVICE_MODEL} && ls -lh ${DEVICE_MODEL}"
fi

log "export complete"
info "cli:   scripts/cli.sh --prompt 'Who are you?'"
info "perf:  scripts/perf.sh"
info "serve: scripts/serve.sh start"
