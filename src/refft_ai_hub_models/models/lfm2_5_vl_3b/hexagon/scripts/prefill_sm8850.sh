#!/usr/bin/env bash
# =============================================================================
#  LFM2.5-VL-3B — prefill operators via refft.hexagon.ops on refft-hexagon vm
#
#  Usage:
#      scripts/prefill_sm8850.sh
#      scripts/prefill_sm8850.sh --only rmsnorm,rope --m 12
#      scripts/prefill_sm8850.sh --smoke
# =============================================================================
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env_sm8850.sh
source "${SCRIPTS_DIR}/env_sm8850.sh"

ensure_venv
require_device
require_vm

log "prefill ops via refft.hexagon.ops  ${VM_HOST}:${VM_PORT}"
exec "${PYTHON_BIN}" "${SCRIPTS_DIR}/prefill_ops.py" \
  --host "${VM_HOST}" \
  --port "${VM_PORT}" \
  "$@"
