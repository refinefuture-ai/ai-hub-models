#!/usr/bin/env bash
# Light functional gate: gold first_token must be 151350.
set -euo pipefail
SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "${SCRIPTS_DIR}/env.sh"

LOG="${REPORT_DIR}/logs/gold_who_are_you.test.log"
mkdir -p "${REPORT_DIR}/logs"

log "Correctness gate: gold Who are you?"
"${SCRIPTS_DIR}/run_cli.sh" \
  --token-ids 151331,151333,151336,198,15179,525,498,30,151337,198 \
  --max-new-tokens 8 \
  --log "${LOG}"

if grep -q 'first_token=151350' "${LOG}"; then
  log "PASS first_token=151350"
else
  echo "---- log ----" >&2
  grep -E 'first_token|error|AEE' "${LOG}" | head -20 >&2 || true
  die "FAIL: expected first_token=151350 (check rope skel; soft_pair is wrong)"
fi

if grep -qE 'metrics.genie.query.kpis' "${LOG}"; then
  info "metrics.genie present"
else
  warn "no genie KPI line (process may have crashed after print)"
fi

log "tests ok"
