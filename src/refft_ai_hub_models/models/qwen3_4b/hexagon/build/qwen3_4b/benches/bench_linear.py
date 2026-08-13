#!/usr/bin/env python3
# Copyright 2026 REFFT authors.
"""Bench Linear WH-I4 — decode m=1 TP and prefill HMX at real Qwen3 shapes.

Workloads (k, n) from ``qwen3_4b.config``::

    q/o   : k=2560 n=4096 / k=4096 n=2560
    k/v   : k=2560 n=1024
    gate  : k=2560 n=9728
    down  : k=9728 n=2560
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path[:0] = [
    str(_HERE.parent.parent.parent / "src"),
    str(_HERE.parent.parent.parent),
]

from qwen3_4b.benches.common import (  # noqa: E402
    connect,
    epilogue_sideband_bytes,
    fake_wh_weight,
    time_op,
)
from qwen3_4b.config import (  # noqa: E402
    DECODE_TP_THREADS,
    HEAD_DIM,
    HIDDEN,
    INTERMEDIATE,
    KV_HEADS,
    Q_HEADS,
    WH_TILE,
)
from refft.hexagon.ops.linear import (  # noqa: E402
    ah_act_bytes,
    emit_linear_u8i4_mma,
    emit_linear_u8i4_mma_decode,
    emit_linear_u8i4_tp,
    fused_ah_out_elems,
)

from refft import visa  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="10.10.0.151")
    ap.add_argument("--port", type=int, default=5599)
    ap.add_argument("--iters", type=int, default=6)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--threads", type=int, default=DECODE_TP_THREADS)
    ap.add_argument(
        "--ms",
        default="1,12,64,128",
        help="Comma-separated M values for the prefill sweep.",
    )
    a = ap.parse_args()

    qw = Q_HEADS * HEAD_DIM
    kvw = KV_HEADS * HEAD_DIM
    decode_cases = [
        ("LinearDecode_q_m1_k2560_n4096", HIDDEN, qw),
        ("LinearDecode_kv_m1_k2560_n1024", HIDDEN, kvw),
        ("LinearDecode_o_m1_k4096_n2560", qw, HIDDEN),
        ("LinearDecode_gate_m1_k2560_n9728", HIDDEN, INTERMEDIATE),
        ("LinearDecode_down_m1_k9728_n2560", INTERMEDIATE, HIDDEN),
    ]
    # M sweep on the real projections: 1 (decode-shaped), 12 (short prompt),
    # 64 and 128 (prefill chunks). The HMX schedules only start to differ once
    # M covers more than one accumulator block, so a single M hides that.
    prefill_ms = [int(x) for x in a.ms.split(",") if x.strip()]
    prefill_cases = [
        (f"LinearPrefill_{tag}_m{m}_k{k}_n{n}", m, k, n)
        for m in prefill_ms
        for tag, k, n in (
            ("q", HIDDEN, qw),
            ("kv", HIDDEN, kvw),
            ("o", qw, HIDDEN),
            ("gate", HIDDEN, INTERMEDIATE),
            ("down", INTERMEDIATE, HIDDEN),
        )
    ]

    def make_decode(k, n):
        def emit(b):
            out = b.frame.alloc_bytes(n * 2, "out")
            # emit_linear_u8i4_tp reads the u8 codes and the f32 per-row scale
            # from one blob: [m*k codes][m*4 scale].
            act = b.frame.alloc_bytes(k + 4, "act")
            # weight_page=0 base=0 — bench only measures schedule emit + run shell
            emit_linear_u8i4_tp(b, out, act, 1, k, n, 0, 0, threads=a.threads)

        return emit

    def make_decode_hmx(k, n):
        """m=1 through the HMX strip path, the alternative to HVX vrmpy TP."""

        def emit(b):
            out = b.frame.alloc_bytes(
                fused_ah_out_elems(1, n) * 2, "out", align=visa.HMX_AH_KTILE_BYTES
            )
            ah = b.frame.alloc_bytes(
                ah_act_bytes(1, k), "ah", align=visa.HMX_AH_KTILE_BYTES
            )
            sc = b.frame.alloc_bytes(4, "sc")
            cfg = b.frame.alloc_bytes(
                visa.HMX_CONFIG_BYTES, "hmx", align=visa.HMX_AH_KTILE_BYTES
            )
            b.hmx_setup(cfg)
            emit_linear_u8i4_mma_decode(b, out, ah, sc, 1, k, n, 0, 0, hmx_config=cfg)

        return emit

    def make_prefill(m, k, n):
        def emit(b):
            # The HMX path writes its f16 output AH-tiled, not row-major.
            out = b.frame.alloc_bytes(
                fused_ah_out_elems(m, n) * 2, "out", align=visa.HMX_AH_KTILE_BYTES
            )
            # It also takes AH-tiled activations and the scale separately.
            ah = b.frame.alloc_bytes(
                ah_act_bytes(m, k), "ah", align=visa.HMX_AH_KTILE_BYTES
            )
            sc = b.frame.alloc_bytes(m * 4, "sc")
            cfg = b.frame.alloc_bytes(
                visa.HMX_CONFIG_BYTES, "hmx", align=visa.HMX_AH_KTILE_BYTES
            )
            b.hmx_setup(cfg)
            emit_linear_u8i4_mma(b, out, ah, sc, m, k, n, 0, 0, hmx_config=cfg)

        return emit

    if a.smoke:
        for name, k, n in decode_cases:
            b = visa.ProgramBuilder(8 << 20)
            make_decode(k, n)(b)
            b.halt()
            print(
                f"[smoke] {name}: {len(b.finish())} B  "
                f"(k%32={k % WH_TILE} n%32={n % WH_TILE})"
            )
        for name, k, n in decode_cases:
            b = visa.ProgramBuilder(8 << 20)
            make_decode_hmx(k, n)(b)
            b.halt()
            print(
                f"[smoke] {name.replace('LinearDecode', 'LinearDecodeHmx')}: "
                f"{len(b.finish())} B"
            )
        for name, m, k, n in prefill_cases:
            b = visa.ProgramBuilder(8 << 20)
            make_prefill(m, k, n)(b)
            b.halt()
            print(f"[smoke] {name}: {len(b.finish())} B")
        return

    # A weight page has to actually be bound: the emitters read the WH blob and
    # its sideband, so a program pointed at an unbound page 0 fails on device
    # with kErrBadMem (0x56530003) rather than measuring anything. Size the
    # page to the largest case and pad to a fixed 16 MiB so every case in this
    # run shares one FastRPC context size.
    max_wp = 0
    for _, k, n in decode_cases:
        max_wp = max(max_wp, len(fake_wh_weight(n, k)) + epilogue_sideband_bytes(n))
    for _, m, k, n in prefill_cases:
        max_wp = max(max_wp, len(fake_wh_weight(n, k)) + epilogue_sideband_bytes(n, m))
    k_fixed_wp = 16 << 20
    if max_wp > k_fixed_wp:
        raise ValueError(f"bench weight {max_wp} > fixed page {k_fixed_wp}")

    def weight_page(k, n, m=0):
        blob = fake_wh_weight(n, k)
        blob += bytes(epilogue_sideband_bytes(n, m))
        return blob + bytes(k_fixed_wp - len(blob))

    # connect() returns (Device, Context); time_op measures on the context.
    dev, ctx = connect(
        a.host,
        a.port,
        weight_pages=[
            weight_page(
                *max(
                    [(k, n) for _, k, n in decode_cases]
                    + [(k, n) for _, _, k, n in prefill_cases],
                    key=lambda kn: len(fake_wh_weight(kn[1], kn[0])),
                )
            )
        ],
        io_bytes=32 << 20,
        native_bytes=max(64 << 20, k_fixed_wp + (16 << 20)),
        cache_bytes=16 << 20,
    )
    print(
        f"=== BENCH linear variants  host={a.host}:{a.port} "
        f"iters={a.iters} threads={a.threads} ==="
    )
    print("  us = DSP PROF_COMPUTE (qtimer), median of iters")
    for name, k, n in decode_cases:
        us = time_op(ctx, make_decode(k, n), iters=a.iters)
        print(f"[bench] {name:<40} {us:9.1f} us   (tp x{a.threads})")
    for name, k, n in decode_cases:
        us = time_op(ctx, make_decode_hmx(k, n), iters=a.iters)
        print(
            f"[bench] {name.replace('LinearDecode', 'LinearDecodeHmx'):<40} "
            f"{us:9.1f} us   (hmx strip)"
        )
    for name, m, k, n in prefill_cases:
        us = time_op(ctx, make_prefill(m, k, n), iters=a.iters)
        print(f"[bench] {name:<40} {us:9.1f} us   (hmx strip mma)")
    dev.close()


if __name__ == "__main__":
    main()
