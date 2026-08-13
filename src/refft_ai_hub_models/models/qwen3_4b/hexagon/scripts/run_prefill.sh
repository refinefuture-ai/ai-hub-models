#!/usr/bin/env bash
# =============================================================================
#  Qwen3-4B -- prefill operators via refft.hexagon.ops on refft-hexagon vm
#
#  Usage:
#      scripts/run_prefill.sh
#      scripts/run_prefill.sh --only rmsnorm,rope --m 12
#      scripts/run_prefill.sh --smoke
# =============================================================================
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "${SCRIPTS_DIR}/env.sh"

ensure_venv
require_device
require_vm

log "prefill ops via refft.hexagon.ops  ${VM_HOST}:${VM_PORT}"
exec "${PYTHON_BIN}" "${SCRIPTS_DIR}/run_prefill_ops.py" \
  --host "${VM_HOST}" \
  --port "${VM_PORT}" \
  "$@"
