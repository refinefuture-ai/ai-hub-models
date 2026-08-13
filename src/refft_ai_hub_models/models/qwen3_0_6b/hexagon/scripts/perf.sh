#!/usr/bin/env bash
# =============================================================================
#  Qwen3-0.6B — official product metrics via `refft-hexagon cli --model`
#
#  Three separate measurements (not mixed into one run):
#
#    prefill C=64   exact 64 token_ids, just-fills prefill_C64
#    prefill C=128  exact 128 token_ids, just-fills prefill_C128
#    TTFT + TPS     "Who are you?"  max_new_tokens=12  ignore_eos
#
#  Prefill speed = [metrics.genie.query.kpis] prompt_processing_rate
#  TTFT          = [metrics.genie.query.kpis] time_to_first_token_ms
#  Decode TPS    = [metrics.genie.query.kpis] token_generation_rate
#
#  Usage:
#      scripts/perf.sh
#      scripts/perf.sh --world-size 1
#      scripts/perf.sh --world-size 2
#
#  1×HTP and 2×HTP are two devices in perf.yaml (same field layout as
#  lfm2_5_8b_a1b). Each successful run collects board system_info.
# =============================================================================
set -euo pipefail

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "${SCRIPTS_DIR}/env.sh"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --ssh-host) SSH_HOST="$2"; shift 2 ;;
    -w|--world-size|--world_size) WORLD_SIZE="$2"; shift 2 ;;
    -h|--help)  sed -n '2,24p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac
done
WORLD_SIZE="${WORLD_SIZE:-1}"
apply_world_paths "${WORLD_SIZE}"

ensure_venv
require_runtime
require_model

STAMP="$(date +%Y%m%d_%H%M%S)"
IDS64="$("${PYTHON_BIN}" "${SCRIPTS_DIR}/make_token_ids.py" --tokenizer "${QUANT_DIR}" --target-length 64)"
IDS128="$("${PYTHON_BIN}" "${SCRIPTS_DIR}/make_token_ids.py" --tokenizer "${QUANT_DIR}" --target-length 128)"
IDS64="${IDS64%%$'\n'*}"
IDS128="${IDS128%%$'\n'*}"
n64="$(awk -F, '{print NF}' <<<"${IDS64}")"
n128="$(awk -F, '{print NF}' <<<"${IDS128}")"
[[ "${n64}" == "64" ]] || die "expected 64 token ids, got ${n64}"
[[ "${n128}" == "128" ]] || die "expected 128 token ids, got ${n128}"

LOG64="${REPORT_DIR}/logs/prefill_c64_w${WORLD_SIZE}_${STAMP}.log"
LOG128="${REPORT_DIR}/logs/prefill_c128_w${WORLD_SIZE}_${STAMP}.log"
LOGWHO="${REPORT_DIR}/logs/who_are_you_w${WORLD_SIZE}_${STAMP}.log"

run_one() {
  local name="$1" log="$2"; shift 2
  log "${name} world=${WORLD_SIZE} → ${log}"
  set +e
  "${SCRIPTS_DIR}/cli.sh" --world-size "${WORLD_SIZE}" \
    --print-perf-metrics --log "${log}" "$@"
  local rc=$?
  set -e
  return "${rc}"
}

RC64=0 RC128=0 RCWHO=0
run_one prefill_c64 "${LOG64}" --token-ids "${IDS64}" --max-new-tokens 1 || RC64=$?
run_one prefill_c128 "${LOG128}" --token-ids "${IDS128}" --max-new-tokens 1 || RC128=$?
run_one who_are_you "${LOGWHO}" --ignore-eos --prompt "Who are you?" --max-new-tokens 12 || RCWHO=$?

RUN_JSON="${REPORT_DIR}/runs/${STAMP}.json"
log "record metrics → ${RUN_JSON}"
export WORLD_SIZE REFFT_VERSION REFFT_GH_RUN SSH_HOST DEVICE_ROOT DEVICE_MODEL
"${PYTHON_BIN}" - "${RUN_JSON}" "${DEVICE_MODEL}" "${LOG64}" "${LOG128}" "${LOGWHO}" <<'PY'
import json, re, sys
from pathlib import Path

out_path, model, log64, log128, log_who = sys.argv[1:6]


def coerce(raw: str):
    try:
        return int(raw)
    except ValueError:
        pass
    try:
        return float(raw)
    except ValueError:
        return raw


def parse(path: str) -> dict:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    metrics: dict[str, dict] = {}
    for line in text.splitlines():
        m = re.search(r"\[metrics\.([\w.]+)\]\s+(.*)", line)
        if not m:
            continue
        bucket = metrics.setdefault(m.group(1), {})
        for key, raw in re.findall(r"([A-Za-z_][\w.]*)=([^\s]+)", m.group(2)):
            bucket[key] = coerce(raw)
    pad = re.search(
        r"right-pad prompt (?P<n>\d+) → C=(?P<c>\d+) \(pad=id=(?P<pad>\d+)",
        text,
    )
    kpi = metrics.get("genie.query.kpis") or {}
    lat = metrics.get("vllm.latency") or {}
    rec = {
        "log": path,
        "metrics": metrics,
        "prompt_tokens": kpi.get("num_prompt_tokens"),
        "prefill_tok_s": kpi.get("prompt_processing_rate"),
        "ttft_ms": kpi.get("time_to_first_token_ms"),
        "tps": kpi.get("token_generation_rate"),
        "decode_ms": kpi.get("token_generation_time_ms"),
        "new_tokens": kpi.get("num_generated_tokens"),
        "tpot_ms": lat.get("mean_tpot_ms"),
    }
    if rec["tpot_ms"] is None and rec.get("tps"):
        rec["tpot_ms"] = 1000.0 / float(rec["tps"])
    if pad:
        rec["selected_c"] = int(pad.group("c"))
        rec["raw_prompt_tokens"] = int(pad.group("n"))
        rec["pad_id"] = int(pad.group("pad"))
        rec["just_filled"] = int(pad.group("n")) == int(pad.group("c"))
    elif rec.get("prompt_tokens") in (64, 128):
        rec["selected_c"] = rec["prompt_tokens"]
        rec["just_filled"] = True
    return rec


c64 = parse(log64)
c128 = parse(log128)
who = parse(log_who)
record = {
    "source": "refft-hexagon cli --model",
    "model": model,
    "date_utc": __import__("datetime").datetime.now(
        __import__("datetime").timezone.utc
    ).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "runtime_release": __import__("os").environ.get(
        "REFFT_VERSION", "0.6.5.dev682+g9833e0505"
    ),
    "runtime_run": (
        "https://github.com/refinefuture-ai/refft/actions/runs/"
        + __import__("os").environ.get("REFFT_GH_RUN", "31679317150")
    ),
    "device_world": int(__import__("os").environ.get("WORLD_SIZE", "1")),
    "prefill": {
        "c64": c64,
        "c128": c128,
    },
    "who_are_you": {
        "prompt": "Who are you?",
        "max_new_tokens": 12,
        "ignore_eos": True,
        **who,
    },
    "ttft_ms": who.get("ttft_ms"),
    "tps": who.get("tps"),
    "tpot_ms": who.get("tpot_ms"),
    "prefill_tok_s_c64": c64.get("prefill_tok_s"),
    "prefill_tok_s_c128": c128.get("prefill_tok_s"),
}

errs = []
if c64.get("prompt_tokens") != 64 or not c64.get("just_filled", False):
    errs.append(
        f"C=64 not just-filled: tokens={c64.get('prompt_tokens')} "
        f"selected={c64.get('selected_c')} just_filled={c64.get('just_filled')}"
    )
if c128.get("prompt_tokens") != 128 or not c128.get("just_filled", False):
    errs.append(
        f"C=128 not just-filled: tokens={c128.get('prompt_tokens')} "
        f"selected={c128.get('selected_c')} just_filled={c128.get('just_filled')}"
    )
if who.get("ttft_ms") is None or who.get("tps") is None:
    errs.append("Who are you? missing TTFT or TPS")
if who.get("new_tokens") != 12:
    errs.append(f"Who are you? new_tokens={who.get('new_tokens')} want 12")
record["ok"] = not errs
record["errors"] = errs

Path(out_path).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
Path(out_path).with_name("latest.json").write_text(
    json.dumps(record, indent=2) + "\n", encoding="utf-8"
)
print(
    f"prefill C=64  {record['prefill_tok_s_c64']} tok/s  "
    f"(tokens={c64.get('prompt_tokens')} C={c64.get('selected_c')})",
    file=sys.stderr,
)
print(
    f"prefill C=128 {record['prefill_tok_s_c128']} tok/s  "
    f"(tokens={c128.get('prompt_tokens')} C={c128.get('selected_c')})",
    file=sys.stderr,
)
print(
    f"Who are you?  TTFT={record['ttft_ms']} ms  "
    f"TPS={record['tps']}  TPOT={record['tpot_ms']} ms  "
    f"new={who.get('new_tokens')}",
    file=sys.stderr,
)
for e in errs:
    print(f"error: {e}", file=sys.stderr)
sys.exit(2 if errs else 0)
PY
PARSE_RC=$?

if [[ "${PARSE_RC}" -eq 0 ]]; then
  log "append perf.yaml world=${WORLD_SIZE} (1×/2× are separate devices)"
  "${PYTHON_BIN}" "${SCRIPTS_DIR}/write_perf_yaml.py" \
    --run-json "${RUN_JSON}" \
    --perf-yaml "${HARDWARE_ROOT}/perf.yaml" \
    --hardware-root "${HARDWARE_ROOT}" \
    --world-size "${WORLD_SIZE}" \
    --ssh-host "${SSH_HOST}" \
    --device-root "${DEVICE_ROOT}" \
    --device-model "${DEVICE_MODEL}"
fi

log "done"
info "logs: ${LOG64}"
info "      ${LOG128}"
info "      ${LOGWHO}"
info "metrics: ${RUN_JSON}"
info "perf.yaml: ${HARDWARE_ROOT}/perf.yaml"
if [[ "${RC64}" != "0" || "${RC128}" != "0" || "${RCWHO}" != "0" || "${PARSE_RC}" != "0" ]]; then
  exit 1
fi
