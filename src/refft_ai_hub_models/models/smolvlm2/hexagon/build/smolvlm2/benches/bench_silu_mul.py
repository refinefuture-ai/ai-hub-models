# Copyright 2026 REFFT authors.
"""Bench SmolVLM SiLU×mul + quant (MLP gate/up → down act)."""

from __future__ import annotations

import argparse
import sys

from refft.visa import ProgramBuilder

from smolvlm2.benches.harness import (
    add_device_args,
    connect,
    print_results,
    run_builder_bench,
)
from smolvlm2.benches.workloads import DEFAULT_WL
from smolvlm2.ops import emit_silu_mul_quant


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    add_device_args(ap)
    args = ap.parse_args(argv)
    wl = DEFAULT_WL
    I = wl.intermediate_pad
    cases = [
        ("silu_mul_decode", 1, I),
        ("silu_mul_prefill", wl.prefill_tokens, I),
    ]
    dev = connect(args.host, args.port)
    results = []
    for name, rows, width in cases:

        def build(b: ProgramBuilder, rows=rows, width=width) -> None:
            gate = b.frame.alloc_bytes(rows * width * 2, "gate")
            up = b.frame.alloc_bytes(rows * width * 2, "up")
            out = b.frame.alloc_bytes(rows * width + rows * 4, "hu8")
            emit_silu_mul_quant(b, out, gate, up, rows, width)

        try:
            r = run_builder_bench(
                dev, f"silu_mul.{name}", build, iters=args.iters, warmup=args.warmup
            )
            results.append(r)
            print(r.line(), flush=True)
        except Exception as e:
            print(f"SKIP {name}: {e}", file=sys.stderr)
    print_results("SmolVLM SiLU×mul", results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
