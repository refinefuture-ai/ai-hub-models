#!/usr/bin/env python3
# Copyright 2026 REFFT authors.
"""Bench RMSNorm — workloads: hidden (H=2560), heads (hd=128×32/8)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [
    str(_HERE.parent.parent.parent / "src"),
    str(_HERE.parent.parent.parent),
]

from qwen3_4b.benches.common import connect, time_emit  # noqa: E402
from qwen3_4b.config import (  # noqa: E402
    HEAD_DIM,
    HIDDEN,
    KV_HEADS,
    Q_HEADS,
    RMS_EPS,
)
from qwen3_4b.ops.rmsnorm import emit_rmsnorm, emit_rmsnorm_heads  # noqa: E402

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
    dev = connect(a.host, a.port)
    for name, fn in cases:
        us = time_emit(dev, fn, iters=a.iters)
        print(f"[bench] {name}: {us:.1f} us (best of {a.iters})")
    dev.close()


def _case_hidden(b, rows):
    x = b.frame.alloc_bytes(rows * HIDDEN * 2, "x")
    y = b.frame.alloc_bytes(rows * HIDDEN * 2, "y")
    g = b.frame.alloc_bytes(HIDDEN * 2, "g")
    emit_rmsnorm(b, y, x, g, rows, HIDDEN, RMS_EPS)


def _case_heads(b, heads):
    x = b.frame.alloc_bytes(heads * HEAD_DIM * 2, "x")
    g = b.frame.alloc_bytes(HEAD_DIM * 2, "g")
    emit_rmsnorm_heads(b, x, g, 1, heads, HEAD_DIM, RMS_EPS)


if __name__ == "__main__":
    main()
