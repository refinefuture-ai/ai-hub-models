#!/usr/bin/env bash
# =============================================================================
#  Qwen3-4B -- measured run against refft-hexagon vm
#
#  Default: golden chat prompt ("Who are you?") through the local Python CLI.
#  Optional --benches runs the op microbenches on the same VM.
#
#  Usage:
#      scripts/run_perf.sh
#      scripts/run_perf.sh --prompt "Who are you?" --max-new-tokens 16
#      scripts/run_perf.sh --benches
# =============================================================================
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "${SCRIPTS_DIR}/env.sh"

RUN_BENCHES=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    -p|--prompt)          PROMPT="$2"; shift 2 ;;
    -n|--max-new-tokens)  MAX_NEW_TOKENS="$2"; shift 2 ;;
    --repo|--quant-dir)   QUANT_DIR="$2"; shift 2 ;;
    --benches)            RUN_BENCHES=1; shift ;;
    --host)               VM_HOST="$2"; shift 2 ;;
    --port)               VM_PORT="$2"; shift 2 ;;
    -h|--help)            sed -n '2,16p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac
done

ensure_venv
require_device
require_vm

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="${REPORT_DIR}/logs/cli_${STAMP}.log"

log "CLI sweep -> ${LOG}"
"${SCRIPTS_DIR}/run_cli.sh" \
  --prompt "${PROMPT}" \
  --max-new-tokens "${MAX_NEW_TOKENS}" \
  --repo "${QUANT_DIR}" \
  --host "${VM_HOST}" \
  --port "${VM_PORT}" \
  --log "${LOG}"

if [[ "${RUN_BENCHES}" -eq 1 ]]; then
  BLOG="${REPORT_DIR}/logs/benches_${STAMP}.log"
  log "op benches -> ${BLOG}"
  export PYTHONPATH="${BUILD_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
  (
    cd "${BUILD_DIR}/qwen3_4b/benches"
    HOST="${VM_HOST}" PORT="${VM_PORT}" ./run_all.sh --device
  ) 2>&1 | tee "${BLOG}"
fi

log "done"
info "cli log: ${LOG}"
