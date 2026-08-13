# Copyright 2026 REFFT authors.
"""Bench SmolVLM RMSNorm (native op emit_rmsnorm_loop)."""

from __future__ import annotations

import argparse
import sys

from refft.visa import DType, ProgramBuilder

from smolvlm2.benches.harness import (
    add_device_args,
    connect,
    print_results,
    run_builder_bench,
)
from smolvlm2.benches.workloads import DEFAULT_WL
from smolvlm2.ops import emit_rmsnorm_loop


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    add_device_args(ap)
    args = ap.parse_args(argv)
    wl = DEFAULT_WL
    cases = [
        ("decode_hidden", 1, wl.hidden_pad),
        ("prefill_hidden", wl.prefill_tokens, wl.hidden_pad),
        ("prefill_heads_q", wl.prefill_tokens * wl.heads, wl.head_dim),
    ]
    dev = connect(args.host, args.port)
    results = []
    for name, rows, width in cases:

        def build(b: ProgramBuilder, rows=rows, width=width) -> None:
            x = b.frame.alloc(DType.F16, rows * width, name="x")
            g = b.frame.alloc(DType.F16, width, name="g")
            y = b.frame.alloc(DType.F16, rows * width, name="y")
            emit_rmsnorm_loop(b, y, x, g, rows, width, wl.rms_eps)

        try:
            r = run_builder_bench(
                dev,
                f"rmsnorm.{name}_r{rows}_w{width}",
                build,
                iters=args.iters,
                warmup=args.warmup,
            )
            results.append(r)
            print(r.line(), flush=True)
        except Exception as e:
            print(f"SKIP {name}: {e}", file=sys.stderr)
    print_results("SmolVLM RMSNorm", results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
