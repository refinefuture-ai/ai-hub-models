#!/usr/bin/env bash
# Light smoke: genie KPIs present after a short refft-hexagon cli run.
set -euo pipefail
SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "${SCRIPTS_DIR}/env.sh"

LOG="${REPORT_DIR}/logs/chat_short.test.log"
mkdir -p "${REPORT_DIR}/logs"

log "Smoke: Who are you? (refft-hexagon)"
"${SCRIPTS_DIR}/run_cli.sh" \
  --prompt "Who are you?" \
  --max-new-tokens 8 \
  --log "${LOG}"

if grep -qE 'metrics\.genie\.query\.kpis' "${LOG}"; then
  log "PASS genie KPIs present"
else
  echo "---- log ----" >&2
  tail -40 "${LOG}" >&2 || true
  die "FAIL: no metrics.genie.query.kpis"
fi
log "tests ok"
