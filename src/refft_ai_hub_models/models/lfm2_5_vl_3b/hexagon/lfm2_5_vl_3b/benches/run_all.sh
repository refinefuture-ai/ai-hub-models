#!/usr/bin/env bash
# Run all lfm2_5_vl_3b op benches (smoke by default; pass --device for live DSP).
set -euo pipefail
HEXAGON="$(cd "$(dirname "$0")/../.." && pwd)"
export PYTHONPATH="${HEXAGON}${PYTHONPATH:+:$PYTHONPATH}"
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

PYTHON="${PYTHON:-python3}"

for b in bench_rmsnorm.py bench_rope.py bench_silu_mul.py bench_linear.py \
         bench_linear_deepk.py bench_sdpa.py bench_lm_head.py; do
  echo "=== ${b} ==="
  if [[ "${b}" == "bench_linear_deepk.py" ]]; then
    if [[ "${MODE}" == "--device" ]]; then
      "${PYTHON}" -m lfm2_5_vl_3b.benches.bench_linear_deepk \
        --host "${HOST:-10.10.0.151}" --port "${PORT:-5599}" \
        --truth --bench --ms 12 --iters 6
    else
      "${PYTHON}" -m lfm2_5_vl_3b.benches.bench_linear_deepk --smoke --ms 1,12,64
    fi
  else
    "${PYTHON}" "${b}" "${ARGS[@]}"
  fi
done
