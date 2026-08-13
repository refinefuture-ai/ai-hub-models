#!/usr/bin/env python3
# Copyright 2026 REFFT authors.
"""Bench RoPE at Q (32×128) and K (8×128) widths."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [
    str(_HERE.parent.parent.parent / "src"),
    str(_HERE.parent.parent.parent),
]

from qwen3_4b.benches.common import connect, time_op  # noqa: E402
from qwen3_4b.config import HEAD_DIM, KV_HEADS, Q_HEADS  # noqa: E402
from refft.hexagon.ops import emit_rope  # noqa: E402

from refft import visa  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="10.10.0.151")
    ap.add_argument("--port", type=int, default=5599)
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    def make(heads):
        def emit(b):
            w = heads * HEAD_DIM
            x = b.frame.alloc_bytes(w * 2, "x")
            y = b.frame.alloc_bytes(w * 2, "y")
            tab = b.frame.alloc_bytes(HEAD_DIM * 2, "tab")
            emit_rope(b, y, x, tab, HEAD_DIM, heads, 1)

        return emit

    cases = [
        ("Rope_q_32x128", make(Q_HEADS)),
        ("Rope_k_8x128", make(KV_HEADS)),
        ("Rope_q_prefill_m12", None),
    ]

    def emit_prefill(b):
        heads, tok = Q_HEADS, 12
        w = heads * HEAD_DIM
        x = b.frame.alloc_bytes(tok * w * 2, "x")
        y = b.frame.alloc_bytes(tok * w * 2, "y")
        tab = b.frame.alloc_bytes(tok * HEAD_DIM * 2, "tab")
        emit_rope(b, y, x, tab, HEAD_DIM, heads, tok)

    if a.smoke:
        for name, fn in cases:
            b = visa.ProgramBuilder(1 << 20)
            (fn or emit_prefill)(b)
            b.halt()
            print(f"[smoke] {name}: {len(b.finish())} B")
        return
    dev, ctx = connect(a.host, a.port)
    for name, fn in cases:
        us = time_op(ctx, fn or emit_prefill, iters=a.iters)
        print(f"[bench] {name}: {us:.1f} us")
    dev.close()


if __name__ == "__main__":
    main()
