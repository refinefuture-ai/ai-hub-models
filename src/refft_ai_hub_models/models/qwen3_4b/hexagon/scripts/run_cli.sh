#!/usr/bin/env bash
# =============================================================================
#  Qwen3-4B -- local Python CLI against refft-hexagon vm on the board
#
#  Host builds the VISA programs; the board only runs `refft-hexagon vm`.
#  No REFFT_* model knobs are exported (device-calibrated defaults).
#
#  Usage:
#      scripts/run_cli.sh
#      scripts/run_cli.sh --prompt "Who are you?" --max-new-tokens 16
#      scripts/run_cli.sh --log reports/logs/who.log
#      scripts/run_cli.sh -- --prefill_only
# =============================================================================
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "${SCRIPTS_DIR}/env.sh"

LOG_FILE=""
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    -p|--prompt)          PROMPT="$2"; shift 2 ;;
    -n|--max-new-tokens)  MAX_NEW_TOKENS="$2"; shift 2 ;;
    --repo|--quant-dir)   QUANT_DIR="$2"; shift 2 ;;
    --layers)             LAYERS="$2"; shift 2 ;;
    --host)               VM_HOST="$2"; shift 2 ;;
    --port)               VM_PORT="$2"; shift 2 ;;
    --log)                LOG_FILE="$2"; shift 2 ;;
    --prefill-only)       EXTRA_ARGS+=(--prefill_only); shift ;;
    --)                   shift; EXTRA_ARGS+=("$@"); break ;;
    -h|--help)            sed -n '2,16p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac
done

ensure_venv
require_device
require_vm

[[ -d "${QUANT_DIR}" ]] || die "weight repo missing: ${QUANT_DIR}"
[[ -f "${QUANT_DIR}/model.safetensors" ]] || die "model.safetensors missing under ${QUANT_DIR}"

export PYTHONPATH="${BUILD_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
CMD=(
  "${PYTHON_BIN}" -m qwen3_4b.cli
  --host "${VM_HOST}"
  --port "${VM_PORT}"
  --repo "${QUANT_DIR}"
  --layers "${LAYERS}"
  --new_tokens "${MAX_NEW_TOKENS}"
  --prompt "${PROMPT}"
)
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  CMD+=("${EXTRA_ARGS[@]}")
fi

log "qwen3_4b.cli  ${VM_HOST}:${VM_PORT}  layers=${LAYERS}  new=${MAX_NEW_TOKENS}"
info "python=${PYTHON_BIN}"
info "repo=${QUANT_DIR}"

if [[ -n "${LOG_FILE}" ]]; then
  mkdir -p "$(dirname "${LOG_FILE}")"
  "${CMD[@]}" 2>&1 | tee "${LOG_FILE}"
else
  "${CMD[@]}"
fi
