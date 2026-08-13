# Copyright 2026 REFFT authors.
"""Bench SmolVLM RoPE (emit_rope) on Q/K decode + prefill shapes."""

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
from smolvlm2.ops import emit_rope


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    add_device_args(ap)
    args = ap.parse_args(argv)
    wl = DEFAULT_WL
    hd, qh, kvh = wl.head_dim, wl.heads, wl.kv_heads
    cases = [
        ("rope_q_decode", 1, qh, hd),
        ("rope_k_decode", 1, kvh, hd),
        ("rope_q_prefill", wl.prefill_tokens, qh, hd),
        ("rope_k_prefill", wl.prefill_tokens, kvh, hd),
    ]
    dev = connect(args.host, args.port)
    results = []
    for name, tokens, heads, head_dim in cases:

        def build(b: ProgramBuilder, T=tokens, H=heads, D=head_dim) -> None:
            x = b.frame.alloc_bytes(T * H * D * 2, "x")
            tab = b.frame.alloc_bytes(T * D * 2, "rope_tab")  # cos|sin half
            emit_rope(b, x, x, tab, D, H, T)

        try:
            r = run_builder_bench(
                dev, f"rope.{name}", build, iters=args.iters, warmup=args.warmup
            )
            results.append(r)
            print(r.line(), flush=True)
        except Exception as e:
            print(f"SKIP {name}: {e}", file=sys.stderr)
    print_results("SmolVLM RoPE", results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
