#!/usr/bin/env bash
# =============================================================================
#  SmolVLM2-500M-Video-Instruct — export a single-file RFTB and push to IQ-9075
#
#  Writes <hexagon>/.work/SmolVLM2-500M-Video-Instruct-w4.refft (magic RFTB). Same file as
#  SM8850; this script only changes how it is pushed (ssh / v73).
#
#  Usage:
#      scripts/export_iq9075.sh
#      scripts/export_iq9075.sh --push
#      scripts/export_iq9075.sh --reuse-pages /path/to/page_bins
# =============================================================================
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env_iq9075.sh
source "${SCRIPTS_DIR}/env_iq9075.sh"

PUSH=0
REUSE_PAGES="${REUSE_PAGES:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --push)           PUSH=1; shift ;;
    --reuse-pages)    REUSE_PAGES="$2"; shift 2 ;;
    --quant-dir)      QUANT_DIR="$2"; shift 2 ;;
    --prefill-Cs)     PREFILL_CS="$2"; shift 2 ;;
    --kv-tokens)      KV_TOKENS="$2"; shift 2 ;;
    --layers)         LAYERS="$2"; shift 2 ;;
    --package-name)   PACKAGE_NAME="$2"; RFTB_LOCAL="${WORK_DIR}/${PACKAGE_NAME}"; DEVICE_MODEL="${DEVICE_ROOT}/${PACKAGE_NAME}"; shift 2 ;;
    --out)            RFTB_LOCAL="$2"; shift 2 ;;
    -h|--help)        sed -n '2,16p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac
done

ensure_venv
[[ -d "${QUANT_DIR}" ]] || die "weight repo missing: ${QUANT_DIR}"
[[ -f "${QUANT_DIR}/model.safetensors" ]] || die "model.safetensors missing under ${QUANT_DIR}"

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
  info "no cached pages; export will pack WH-I4 from ${QUANT_DIR}"
  printf '\n'
}

if [[ -f "${RFTB_LOCAL}" ]]; then
  info "reuse existing RFTB ${RFTB_LOCAL}"
else
  pages="$(prepare_pages)"
  export PYTHONPATH="${HARDWARE_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
  CMD=(
    "${PYTHON_BIN}" -m smolvlm2.export.export_serving_refft
    --quant_dir "${QUANT_DIR}"
    --out_root "${WORK_DIR}"
    --package_name "${PACKAGE_NAME}"
    --rftb_out "${RFTB_LOCAL}"
    --layers "${LAYERS}"
    --prefill_Cs "${PREFILL_CS}"
    --kv_tokens "${KV_TOKENS}"
    --weight_layout wh_dual
  )
  if [[ -n "${pages}" ]]; then
    CMD+=(--reuse_pages_dir "${pages}")
  fi
  log "export RFTB  layers=${LAYERS}  C=${PREFILL_CS}  kv=${KV_TOKENS}"
  info "out=${RFTB_LOCAL}"
  "${CMD[@]}"
fi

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
info "cli:   scripts/cli_iq9075.sh --prompt 'Who are you?'"
info "perf:  scripts/perf_iq9075.sh"
info "serve: scripts/serve_iq9075.sh start"
