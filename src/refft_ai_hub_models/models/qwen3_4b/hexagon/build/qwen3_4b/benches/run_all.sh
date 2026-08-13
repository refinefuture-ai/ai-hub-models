#!/usr/bin/env bash
# Run all qwen3 op benches (smoke by default; pass --device for live DSP).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"  # visa/python
export PYTHONPATH="${ROOT}/src:${ROOT}${PYTHONPATH:+:$PYTHONPATH}"
cd "$(dirname "$0")"

MODE="${1:---smoke}"
ARGS=()
if [[ "${MODE}" == "--smoke" ]]; then
  ARGS=(--smoke)
elif [[ "${MODE}" == "--device" ]]; then
  ARGS=(--host "${HOST:-10.10.0.151}" --port "${PORT:-5599}")
else
  echo "usage: $0 [--smoke|--device]" >&2
  exit 2
fi

for b in bench_rmsnorm.py bench_rope.py bench_silu_mul.py bench_linear.py \
         bench_linear_deepk.py bench_sdpa.py bench_lm_head.py; do
  echo "=== ${b} ==="
  if [[ "${b}" == "bench_linear_deepk.py" ]]; then
    # DeepK: smoke always; on device also truth+bench M=12 (prefill hot path).
    if [[ "${MODE}" == "--device" ]]; then
      python3 -m models.qwen3.benches.bench_linear_deepk \
        --host "${HOST:-10.10.0.151}" --port "${PORT:-5599}" \
        --truth --bench --ms 12 --iters 6
    else
      python3 -m models.qwen3.benches.bench_linear_deepk --smoke --ms 1,12,64
    fi
  else
    python3 "${b}" "${ARGS[@]}"
  fi
done
