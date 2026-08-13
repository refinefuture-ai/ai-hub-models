# Copyright 2026 REFFT authors.
"""Run all SmolVLM op benches (device). Optimize ops before full TTFT/TPS.

Usage::

    PYTHONPATH=refft/native/hexagon/python/src:refft/native/hexagon/python \\
      python -m smolvlm2.benches.run_all --host 127.0.0.1 --port 5610
"""

from __future__ import annotations

import argparse
import importlib
import sys

BENCHES: list[tuple[str, str]] = [
    ("rmsnorm", "smolvlm2.benches.bench_rmsnorm"),
    ("rope", "smolvlm2.benches.bench_rope"),
    ("silu_mul", "smolvlm2.benches.bench_silu_mul"),
    ("linear_hmx", "smolvlm2.benches.bench_linear_hmx"),
    ("sdpa", "smolvlm2.benches.bench_sdpa"),
    ("lm_head", "smolvlm2.benches.bench_lm_head"),
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5610)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument(
        "--only", default="", help="Comma list of bench names (default all)."
    )
    args = ap.parse_args(argv)
    only = {x.strip() for x in args.only.split(",") if x.strip()}
    rc = 0
    for name, mod in BENCHES:
        if only and name not in only:
            continue
        print(f"\n######## BENCH {name} ########", flush=True)
        m = importlib.import_module(mod)
        sub_argv = [
            "--host",
            args.host,
            "--port",
            str(args.port),
            "--iters",
            str(args.iters),
            "--warmup",
            str(args.warmup),
        ]
        try:
            r = m.main(sub_argv)
            if r:
                rc = r
        except SystemExit as e:
            if e.code:
                rc = int(e.code) if isinstance(e.code, int) else 1
        except Exception as e:
            print(f"BENCH {name} FAILED: {e}", file=sys.stderr)
            rc = 1
    print(
        "\n# Done. Next: full-model TTFT/TPS with smolvlm2.cli "
        "(default REFFT_LINEAR=hmx)."
    )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
