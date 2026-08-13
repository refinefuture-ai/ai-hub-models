#!/usr/bin/env python3
# Copyright 2026 REFFT authors.
"""Bench RMSNorm — workloads: hidden (H=2560), heads (hd=128×32/8)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_HEXAGON = Path(__file__).resolve().parents[2]
if str(_HEXAGON) not in sys.path:
    sys.path.insert(0, str(_HEXAGON))

from qwen3_4b.benches.common import connect, time_op  # noqa: E402
from qwen3_4b.config import (  # noqa: E402
    HEAD_DIM,
    HIDDEN,
    KV_HEADS,
    Q_HEADS,
    RMS_EPS,
)
from refft.hexagon.ops import emit_rmsnorm, emit_rmsnorm_heads  # noqa: E402

from refft import visa  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="10.10.0.151")
    ap.add_argument("--port", type=int, default=5599)
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument(
        "--smoke", action="store_true", help="only build programs (no device)"
    )
    a = ap.parse_args()

    cases = [
        ("RmsNorm_input_H2560_m1", lambda b: _case_hidden(b, 1)),
        ("RmsNorm_input_H2560_m12", lambda b: _case_hidden(b, 12)),
        ("RmsNormHead_q_32x128", lambda b: _case_heads(b, Q_HEADS)),
        ("RmsNormHead_k_8x128", lambda b: _case_heads(b, KV_HEADS)),
    ]
    if a.smoke:
        for name, fn in cases:
            b = visa.ProgramBuilder(1 << 20)
            fn(b)
            b.halt()
            print(f"[smoke] {name}: {len(b.finish())} B")
        return
    dev, ctx = connect(a.host, a.port)
    for name, fn in cases:
        us = time_op(ctx, fn, iters=a.iters)
        print(f"[bench] {name}: {us:.1f} us (best of {a.iters})")
    dev.close()


def _case_hidden(b, rows):
    x = b.frame.alloc_bytes(rows * HIDDEN * 2, "x")
    y = b.frame.alloc_bytes(rows * HIDDEN * 2, "y")
    g = b.frame.alloc_bytes(HIDDEN * 2, "g")
    if rows == 1:
        emit_rmsnorm(b, y, x, g, HIDDEN, RMS_EPS)
    else:
        from refft.hexagon.ops.rmsnorm import emit_rmsnorm_loop

        emit_rmsnorm_loop(b, y, x, g, rows, HIDDEN, RMS_EPS)


def _case_heads(b, heads):
    x = b.frame.alloc_bytes(heads * HEAD_DIM * 2, "x")
    g = b.frame.alloc_bytes(HEAD_DIM * 2, "g")
    emit_rmsnorm_heads(b, x, g, 1, heads, HEAD_DIM, RMS_EPS)


if __name__ == "__main__":
    main()
