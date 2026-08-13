#!/usr/bin/env python3
# Copyright 2026 REFFT authors.
"""Bench SiLU*mul (+ quant) at MLP intermediate width 9728."""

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
from qwen3_4b.config import INTERMEDIATE  # noqa: E402
from refft.hexagon.ops.silu_mul import (  # noqa: E402
    emit_silu_mul_f16 as emit_silu_mul,
    emit_silu_mul_quant,
)

from refft import visa  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="10.10.0.151")
    ap.add_argument("--port", type=int, default=5599)
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    def case_silu(b):
        g = b.frame.alloc_bytes(INTERMEDIATE * 2, "g")
        u = b.frame.alloc_bytes(INTERMEDIATE * 2, "u")
        o = b.frame.alloc_bytes(INTERMEDIATE * 2, "o")
        emit_silu_mul(b, o, g, u, 1, INTERMEDIATE)

    def case_silu_q(b):
        g = b.frame.alloc_bytes(INTERMEDIATE * 2, "g")
        u = b.frame.alloc_bytes(INTERMEDIATE * 2, "u")
        o = b.frame.alloc_bytes(INTERMEDIATE + 4, "o")
        emit_silu_mul_quant(b, o, g, u, 1, INTERMEDIATE)

    cases = [
        ("SiluMul_m1_w9728", case_silu),
        ("SiluMulQuant_m1_w9728", case_silu_q),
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
        print(f"[bench] {name}: {us:.1f} us")
    dev.close()


if __name__ == "__main__":
    main()
