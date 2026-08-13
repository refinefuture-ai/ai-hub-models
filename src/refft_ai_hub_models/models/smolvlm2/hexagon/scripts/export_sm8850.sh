#!/usr/bin/env bash
# =============================================================================
#  SmolVLM2-500M-Video-Instruct — export a single-file RFTB (weights + programs)
#
#  Writes <hexagon>/.work/SmolVLM2-500M-Video-Instruct-w4.refft (magic RFTB):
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

if [[ -f "${RFTB_LOCAL}" ]]; then
  info "reuse existing RFTB ${RFTB_LOCAL}"
else
  [[ -d "${QUANT_DIR}" ]] || die "weight repo missing: ${QUANT_DIR} (or place ${RFTB_LOCAL})"
  export PYTHONPATH="${HARDWARE_ROOT}/build${PYTHONPATH:+:${PYTHONPATH}}"
  log "export RFTB via smolvlm2.scripts.export_serving_refft"
  "${PYTHON_BIN}" -m smolvlm2.scripts.export_serving_refft \
    --quant_dir "${QUANT_DIR}" \
    --out_root "${WORK_DIR}" \
    --package_name "${PACKAGE_NAME}" \
    --rftb_out "${RFTB_LOCAL}"
fi
[[ -f "${RFTB_LOCAL}" ]] || die "RFTB not written: ${RFTB_LOCAL}"
info "rftb $(du -h "${RFTB_LOCAL}" | awk '{print $1}')  $(file -b "${RFTB_LOCAL}" | tr -d '\n')"

if [[ "${PUSH}" -eq 1 ]]; then
  require_runtime
  log "push ${RFTB_LOCAL} → device:${DEVICE_MODEL}"
  dev_mkdir "${DEVICE_ROOT}"
  dev_push "${RFTB_LOCAL}" "${DEVICE_MODEL}.new"
  dev_shell "mv -f ${DEVICE_MODEL}.new ${DEVICE_MODEL} && ls -lh ${DEVICE_MODEL}"
fi

log "export complete"
info "cli:   scripts/cli_sm8850.sh --prompt 'Who are you?'"
info "perf:  scripts/perf_sm8850.sh"
info "serve: scripts/serve_sm8850.sh start"
