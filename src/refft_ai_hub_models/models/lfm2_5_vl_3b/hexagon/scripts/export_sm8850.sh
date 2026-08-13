#!/usr/bin/env bash
# =============================================================================
#  LFM2.5-VL-3B — export a single-file RFTB (weights + programs)
#
#  Writes <hexagon>/.work/LFM2.5-VL-3B-w4.refft (magic RFTB):
#    page_*.bin + programs/{decode,prefill_C*}.bin + embed/norms + tokenizer
#
#  Usage:
#      scripts/export_sm8850.sh
#      scripts/export_sm8850.sh --push
#      scripts/export_sm8850.sh --reuse-pages /path/to/page_bins
#      scripts/export_sm8850.sh --prefill-Cs 16,32,64,128 --kv-tokens 1024
# =============================================================================
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env_sm8850.sh
source "${SCRIPTS_DIR}/env_sm8850.sh"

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
  require_device
  if dev_shell "test -f ${DEVICE_PAGES_DIR}/page_0.bin && test -f ${DEVICE_PAGES_DIR}/metadata.json"; then
    log "pull cached pages device:${DEVICE_PAGES_DIR} → ${PAGES_DIR}"
    mkdir -p "${PAGES_DIR}"
    dev_pull "${DEVICE_PAGES_DIR}/metadata.json" "${PAGES_DIR}/metadata.json"
    local i
    for i in 0 1 2 3; do
      if dev_shell "test -f ${DEVICE_PAGES_DIR}/page_${i}.bin"; then
        log "  page_${i}.bin"
        dev_pull "${DEVICE_PAGES_DIR}/page_${i}.bin" "${PAGES_DIR}/page_${i}.bin"
      fi
    done
    [[ -f "${PAGES_DIR}/page_0.bin" ]] || die "failed to pull page_0.bin"
    printf '%s\n' "${PAGES_DIR}"
    return
  fi
  info "no cached pages; export will pack WH-I4 from ${QUANT_DIR}"
  printf '\n'
}

pages="$(prepare_pages)"

export PYTHONPATH="${HARDWARE_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
CMD=(
  "${PYTHON_BIN}" -m lfm2_5_vl_3b.export.export_serving_refft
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
[[ -f "${RFTB_LOCAL}" ]] || die "RFTB not written: ${RFTB_LOCAL}"
info "rftb $(du -h "${RFTB_LOCAL}" | awk '{print $1}')  $(file -b "${RFTB_LOCAL}" | tr -d '\n')"

if [[ "${PUSH}" -eq 1 ]]; then
  require_runtime
  log "push ${RFTB_LOCAL} → device:${DEVICE_ROOT}/${PACKAGE_NAME}"
  dev_mkdir "${DEVICE_ROOT}"
  dev_push "${RFTB_LOCAL}" "${DEVICE_ROOT}/${PACKAGE_NAME}.new"
  dev_shell "mv -f ${DEVICE_ROOT}/${PACKAGE_NAME}.new ${DEVICE_ROOT}/${PACKAGE_NAME} && ls -lh ${DEVICE_ROOT}/${PACKAGE_NAME}"
  # refft#26: product cli cannot open the RFTB tokenizer. Also push the
  # directory staging so DEVICE_MODEL=${DEVICE_BUNDLE} works.
  if [[ -d "${WORK_DIR}/.staging_${PACKAGE_NAME}" ]]; then
    log "push directory bundle → device:${DEVICE_BUNDLE} (refft#26 workaround)"
    dev_mkdir "${DEVICE_BUNDLE}/programs"
    staging="${WORK_DIR}/.staging_${PACKAGE_NAME}"
    for f in serving_manifest.json metadata.json tokenizer.json tokenizer_config.json \
             chat_template.jinja embed_f16.bin norms_f16.bin page_0.bin page_1.bin page_2.bin; do
      [[ -f "${staging}/${f}" ]] || continue
      dev_push "${staging}/${f}" "${DEVICE_BUNDLE}/${f}"
    done
    for f in decode.bin prefill_C16_base0_lm1.bin prefill_C32_base0_lm1.bin \
             prefill_C64_base0_lm1.bin prefill_C128_base0_lm1.bin; do
      [[ -f "${staging}/programs/${f}" ]] || continue
      dev_push "${staging}/programs/${f}" "${DEVICE_BUNDLE}/programs/${f}"
    done
  fi
fi

log "export complete"
info "cli:   scripts/cli_sm8850.sh --prompt 'Who are you?'"
info "perf:  scripts/perf_sm8850.sh"
info "serve: scripts/serve_sm8850.sh start"
