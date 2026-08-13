#!/usr/bin/env python3
# Copyright 2026 REFFT authors.
"""Bench every modeling op used by Qwen3 AppendLayer-style prefill/decode.

Reports DSP PROF_COMPUTE us, then a layer-cost estimate of decode ms/tok and
prefill TTFT for short prompt (C=12, 36 layers).

    python -m qwen3_4b.benches.bench_all_ops \\
        --host 10.10.0.151 --port 5599 --iters 8

Output is written to stdout and optionally ``--json results.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

_HEXAGON = Path(__file__).resolve().parents[2]
if str(_HEXAGON) not in sys.path:
    sys.path.insert(0, str(_HEXAGON))

from qwen3_4b.benches.common import (  # noqa: E402
    connect,
    decode_linear_shapes,
    fake_wh_weight,
    fmt_us,
    prefill_linear_shapes,
    time_op,
)
from qwen3_4b.config import (  # noqa: E402
    DECODE_TP_THREADS,
    HEAD_DIM,
    HIDDEN,
    INTERMEDIATE,
    KV_HEADS,
    KV_TILE,
    LAYERS,
    Q_HEADS,
    RMS_EPS,
    VOCAB,
)
from refft.hexagon.ops import (  # noqa: E402
    SDPA_PATH_FUSED_U8I8,
    emit_lm_head_argmax,
    emit_residual_add,
    emit_rmsnorm,
    emit_rmsnorm_heads,
    emit_rope,
    emit_sdpa,
)
from refft.hexagon.ops.silu_mul import emit_silu_mul_quant  # noqa: E402
from refft.hexagon.ops.linear import (  # noqa: E402
    ah_act_bytes,
    emit_linear_u8i4_mma as emit_linear_prefill,
    emit_linear_u8i4_tp as emit_linear_decode,
    emit_pack_act_to_ah,
)
from refft.hexagon.ops.quant import emit_quant_u8_per_token  # noqa: E402

from refft import visa  # noqa: E402


def sc(b, n, name):
    return b.frame.alloc_bytes(n, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=os.environ.get("VISA_HOST", "10.10.0.151"))
    ap.add_argument(
        "--port", type=int, default=int(os.environ.get("VISA_PORT", "5599"))
    )
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--tp", type=int, default=DECODE_TP_THREADS)
    ap.add_argument("--layers", type=int, default=LAYERS)
    ap.add_argument(
        "--prompt", type=int, default=12, help="prefill tokens for estimate"
    )
    ap.add_argument("--json", default="", help="write full results JSON path")
    ap.add_argument("--skip-linear", action="store_true")
    ap.add_argument("--skip-lmhead", action="store_true")
    a = ap.parse_args()

    results: dict[str, Any] = {
        "meta": {
            "host": a.host,
            "port": a.port,
            "iters": a.iters,
            "tp": a.tp,
            "layers": a.layers,
            "prompt": a.prompt,
            "t": time.time(),
        },
        "ops": {},
    }

    # Weight page sized for the largest decode linear (gate n=9728,k=2560).
    max_n, max_k = INTERMEDIATE, HIDDEN
    wblob = fake_wh_weight(max_n, max_k)
    # Also cover down: k=9728 n=2560 — may need larger page.
    wblob2 = fake_wh_weight(HIDDEN, INTERMEDIATE)
    if len(wblob2) > len(wblob):
        wblob = wblob2

    print(
        f"[bench_all] host={a.host}:{a.port} iters={a.iters} tp={a.tp} "
        f"weight_page={len(wblob) / 1e6:.1f}MB",
        flush=True,
    )
    dev, ctx = connect(a.host, a.port, weight_pages=[wblob], io_bytes=16 << 20)

    def measure(name: str, emit: Callable, **kw) -> float:
        us = time_op(ctx, emit, iters=a.iters, **kw)
        results["ops"][name] = us
        print(f"  {name:42s} {fmt_us(us)}", flush=True)
        return us

    print("\n=== elementwise / glue (decode m=1) ===", flush=True)
    measure(
        "rmsnorm_H2560_m1",
        lambda b: emit_rmsnorm(
            b,
            sc(b, HIDDEN * 2, "y"),
            sc(b, HIDDEN * 2, "x"),
            sc(b, HIDDEN * 2, "g"),
            HIDDEN,
            RMS_EPS,
        ),
    )
    measure(
        "rmsnorm_heads_q_32x128",
        lambda b: emit_rmsnorm_heads(
            b,
            sc(b, Q_HEADS * HEAD_DIM * 2, "q"),
            sc(b, HEAD_DIM * 2, "g"),
            1,
            Q_HEADS,
            HEAD_DIM,
            RMS_EPS,
        ),
    )
    measure(
        "rmsnorm_heads_k_8x128",
        lambda b: emit_rmsnorm_heads(
            b,
            sc(b, KV_HEADS * HEAD_DIM * 2, "k"),
            sc(b, HEAD_DIM * 2, "g"),
            1,
            KV_HEADS,
            HEAD_DIM,
            RMS_EPS,
        ),
    )
    measure(
        "quant_H2560_m1",
        lambda b: emit_quant_u8_per_token(
            b, sc(b, HIDDEN + 4, "d"), sc(b, HIDDEN * 2, "x"), 1, HIDDEN
        ),
    )
    measure(
        "quant_QW4096_m1",
        lambda b: emit_quant_u8_per_token(
            b,
            sc(b, Q_HEADS * HEAD_DIM + 4, "d"),
            sc(b, Q_HEADS * HEAD_DIM * 2, "x"),
            1,
            Q_HEADS * HEAD_DIM,
        ),
    )
    measure(
        "quant_I9728_m1",
        lambda b: emit_quant_u8_per_token(
            b,
            sc(b, INTERMEDIATE + 4, "d"),
            sc(b, INTERMEDIATE * 2, "x"),
            1,
            INTERMEDIATE,
        ),
    )
    measure(
        "rope_q_32x128",
        lambda b: emit_rope(
            b,
            sc(b, Q_HEADS * HEAD_DIM * 2, "y"),
            sc(b, Q_HEADS * HEAD_DIM * 2, "x"),
            sc(b, HEAD_DIM * 2, "t"),
            HEAD_DIM,
            Q_HEADS,
            1,
        ),
    )
    measure(
        "rope_k_8x128",
        lambda b: emit_rope(
            b,
            sc(b, KV_HEADS * HEAD_DIM * 2, "y"),
            sc(b, KV_HEADS * HEAD_DIM * 2, "x"),
            sc(b, HEAD_DIM * 2, "t"),
            HEAD_DIM,
            KV_HEADS,
            1,
        ),
    )
    measure(
        "silu_mul_quant_I9728",
        lambda b: emit_silu_mul_quant(
            b,
            sc(b, INTERMEDIATE + 4, "o"),
            sc(b, INTERMEDIATE * 2, "g"),
            sc(b, INTERMEDIATE * 2, "u"),
            1,
            INTERMEDIATE,
        ),
    )
    measure(
        "residual_add_H2560",
        lambda b: emit_residual_add(
            b,
            sc(b, HIDDEN * 2, "y"),
            sc(b, HIDDEN * 2, "a"),
            sc(b, HIDDEN * 2, "bb"),
            HIDDEN,
        ),
    )
    measure(
        "broadcast_act_k2560",
        lambda b: b.broadcast_act_u32(
            sc(b, (HIDDEN // 4) * 128, "bc"), sc(b, HIDDEN, "codes"), 1, HIDDEN
        ),
    )
    measure(
        "broadcast_act_k9728",
        lambda b: b.broadcast_act_u32(
            sc(b, (INTERMEDIATE // 4) * 128, "bc"),
            sc(b, INTERMEDIATE, "codes"),
            1,
            INTERMEDIATE,
        ),
    )

    print("\n=== SDPA decode (int8 KV, GQA 32/8) ===", flush=True)
    cap = KV_TILE
    for pos in (1, 12, 32, 64, 127):

        def make_sdpa(pos=pos):
            def e(b):
                qw = Q_HEADS * HEAD_DIM
                kvw = KV_HEADS * HEAD_DIM
                q = sc(b, qw * 2, "q")
                y = sc(b, qw * 2, "y")
                layer_bytes = (2 * cap * kvw) + (2 * cap * KV_HEADS * 4)
                kv_pack = sc(b, layer_bytes, "kv")
                ks = sc(b, cap * KV_HEADS * 4, "ks")
                vs = sc(b, cap * KV_HEADS * 4, "vs")
                b.load_gpr(14, pos)
                b.load_gpr_f32(3, 1.0 / (HEAD_DIM**0.5))
                emit_sdpa(
                    b,
                    y,
                    q,
                    kv_pack,
                    kv_pack,
                    HEAD_DIM,
                    Q_HEADS,
                    KV_HEADS,
                    1,
                    3,
                    KV_TILE,
                    base_pos_gpr=14,
                    kv_capacity=cap,
                    k_scale=ks,
                    v_scale=vs,
                    path=SDPA_PATH_FUSED_U8I8,
                )

            return e

        measure(f"sdpa_decode_pos{pos}", make_sdpa())

    if not a.skip_linear:
        print(f"\n=== Linear decode m=1 HVX-TP thr={a.tp} ===", flush=True)
        for name, k, n in decode_linear_shapes():

            def make_lin(k=k, n=n, thr=a.tp):
                def e(b):
                    out = sc(b, n * 2, "out")
                    act = sc(b, k + 4, "act")
                    emit_linear_decode(b, out, act, 1, k, n, 0, 0, threads=thr)

                return e

            measure(f"linear_decode_{name}_k{k}_n{n}", make_lin())

        print("\n=== Linear prefill HMX (m=12) ===", flush=True)
        for name, m, k, n in prefill_linear_shapes(12):

            def make_pf(m=m, k=k, n=n):
                def e(b):
                    out = sc(b, m * n * 2, "out")
                    ah = b.frame.alloc_bytes(
                        ah_act_bytes(m, k), "ah", align=visa.HMX_AH_KTILE_BYTES
                    )
                    act_scale = sc(b, m * 4, "sc")
                    cfg = b.frame.alloc_bytes(
                        visa.HMX_CONFIG_BYTES, "hmx", align=visa.HMX_AH_KTILE_BYTES
                    )
                    b.hmx_setup(cfg)
                    emit_linear_prefill(
                        b, out, ah, act_scale, m, k, n, 0, 0, hmx_config=cfg
                    )

                return e

            measure(f"linear_prefill_{name}", make_pf())

        print("\n=== pack_act_to_ah (prefill glue) ===", flush=True)
        for m, k in ((1, HIDDEN), (12, HIDDEN), (12, INTERMEDIATE)):

            def make_pack(m=m, k=k):
                def e(b):
                    planar = sc(b, m * k, "p")
                    ah = b.frame.alloc_bytes(
                        ah_act_bytes(m, k), "ah", align=visa.HMX_AH_KTILE_BYTES
                    )
                    emit_pack_act_to_ah(b, ah, planar, m, k)

                return e

            measure(f"pack_ah_m{m}_k{k}", make_pack())

    if not a.skip_lmhead:
        print("\n=== lm_head (multi-proxy fit; default thr/tile) ===", flush=True)
        # Full vocab ~390MB — measure 2k/4k/8k and fit a+b*V.
        LM_THR = 4
        LM_TILE = 1024

        proxies = (2048, 4096, 8192)
        pts = []
        try:
            dev.free(ctx.id)
        except Exception:
            pass
        try:
            dev.close()
        except Exception:
            pass
        for pv in proxies:
            w_lm = bytearray(pv * HIDDEN + pv * 2)
            for i in range(0, len(w_lm), 64):
                w_lm[i] = (i * 13) & 0xFF
            dev2, ctx2 = connect(
                a.host, a.port, weight_pages=[bytes(w_lm)], io_bytes=4 << 20
            )

            def make_lm(v=pv):
                def e(b):
                    h = sc(b, HIDDEN * 2, "h")
                    emit_lm_head_argmax(
                        b,
                        40,
                        h,
                        HIDDEN,
                        0,
                        0,
                        v * HIDDEN,
                        v,
                        LM_TILE,
                    )

                return e

            us_p = time_op(ctx2, make_lm(), iters=a.iters)
            results["ops"][f"lm_head_proxy_v{pv}_t{LM_TILE}_thr{LM_THR}"] = us_p
            print(
                f"  lm_head_v{pv}_t{LM_TILE}_thr{LM_THR:1d}               "
                f"{fmt_us(us_p)}",
                flush=True,
            )
            if us_p > 0:
                pts.append((pv, us_p))
            try:
                dev2.free(ctx2.id)
                dev2.close()
            except Exception:
                pass
        if len(pts) >= 2:
            pts = sorted(pts)
            v0, u0 = pts[0]
            v1, u1 = pts[-1]
            bcoef = (u1 - u0) / (v1 - v0)
            a0 = u0 - bcoef * v0
            us_full = a0 + bcoef * VOCAB
        elif pts:
            us_full = pts[0][1] * (VOCAB / pts[0][0])
        else:
            us_full = -1
        results["ops"]["lm_head_v151936_est"] = us_full
        print(f"  {'lm_head_v151936_EST (fit)':42s} {fmt_us(us_full)}", flush=True)
        ctx = None
        dev, ctx = connect(a.host, a.port, weight_pages=[wblob], io_bytes=4 << 20)

    # ---- cost model ----
    print("\n=== cost model (36-layer decode / prefill C=12) ===", flush=True)
    o = results["ops"]

    def g(key, default=0.0):
        v = o.get(key, default)
        return v if v and v > 0 else default

    # Per-layer decode cost (us)
    lin_dec = sum(
        g(f"linear_decode_{n}_k{k}_n{n2}")
        for n, k, n2 in [
            ("q", HIDDEN, Q_HEADS * HEAD_DIM),
            ("k", HIDDEN, KV_HEADS * HEAD_DIM),
            ("v", HIDDEN, KV_HEADS * HEAD_DIM),
            ("o", Q_HEADS * HEAD_DIM, HIDDEN),
            ("gate", HIDDEN, INTERMEDIATE),
            ("up", HIDDEN, INTERMEDIATE),
            ("down", INTERMEDIATE, HIDDEN),
        ]
    )

    # Prefer measured names exactly as stored
    def lin(name, k, n):
        return g(f"linear_decode_{name}_k{k}_n{n}")

    lin_dec = (
        lin("q", HIDDEN, Q_HEADS * HEAD_DIM)
        + lin("k", HIDDEN, KV_HEADS * HEAD_DIM)
        + lin("v", HIDDEN, KV_HEADS * HEAD_DIM)
        + lin("o", Q_HEADS * HEAD_DIM, HIDDEN)
        + lin("gate", HIDDEN, INTERMEDIATE)
        + lin("up", HIDDEN, INTERMEDIATE)
        + lin("down", INTERMEDIATE, HIDDEN)
    )

    glue_dec = (
        g("rmsnorm_H2560_m1") * 2  # in + post
        + g("rmsnorm_heads_q_32x128")
        + g("rmsnorm_heads_k_8x128")
        + g("quant_H2560_m1") * 2
        + g("quant_QW4096_m1")
        + g("quant_I9728_m1")
        + g("rope_q_32x128")
        + g("rope_k_8x128")
        + g("silu_mul_quant_I9728")
        + g("residual_add_H2560") * 2
        + g("broadcast_act_k2560") * 2  # qkv + gate/up share
        + g("broadcast_act_k9728") * 0  # down has own quant path
    )
    sdpa_dec = g("sdpa_decode_pos12")
    layer_dec_us = lin_dec + glue_dec + sdpa_dec
    layers = a.layers
    lm = g("lm_head_v151936_est")
    decode_us = layer_dec_us * layers + lm
    decode_ms = decode_us / 1000.0
    tps = 1000.0 / decode_ms if decode_ms > 0 else 0.0

    # Prefill rough: m=12 HMX linears * layers + glue * m scale
    def lin_pf(tag):
        # keys like linear_prefill_q_m12
        for k, v in o.items():
            if k.startswith(f"linear_prefill_{tag}"):
                return v if v > 0 else 0.0
        return 0.0

    lin_pf_sum = (
        lin_pf("q_m12")
        + lin_pf("k_m12")
        + lin_pf("v_m12")
        + lin_pf("o_m12")
        + lin_pf("gate_m12")
        + lin_pf("up_m12")
        + lin_pf("down_m12")
    )
    # glue prefill scaled ~ m from m=1 (rough)
    m = a.prompt
    glue_pf = glue_dec * m  # overestimate for elementwise; SDPA prefill separate
    # use pos~m for sdpa if available else pos12
    sdpa_pf = g(f"sdpa_decode_pos{m}", g("sdpa_decode_pos12")) * m  # rough
    prefill_us = (lin_pf_sum + glue_pf + sdpa_pf) * layers + lm
    ttft_ms = prefill_us / 1000.0

    est = {
        "layer_linear_decode_us": lin_dec,
        "layer_glue_decode_us": glue_dec,
        "layer_sdpa_decode_us": sdpa_dec,
        "layer_total_decode_us": layer_dec_us,
        "lm_head_us_est": lm,
        "decode_ms_per_tok": decode_ms,
        "tps_est": tps,
        "prefill_ms_est_C": ttft_ms,
        "prompt": m,
        "layers": layers,
    }
    results["estimate"] = est

    print(f"  per-layer linear decode : {lin_dec / 1000:.2f} ms")
    print(f"  per-layer glue          : {glue_dec / 1000:.2f} ms")
    print(f"  per-layer sdpa(pos12)   : {sdpa_dec / 1000:.2f} ms")
    print(f"  per-layer TOTAL         : {layer_dec_us / 1000:.2f} ms")
    print(f"  × {layers} layers       : {layer_dec_us * layers / 1000:.2f} ms")
    print(f"  + lm_head (est)         : {lm / 1000:.2f} ms")
    print(f"  DECODE ms/tok           : {decode_ms:.2f} ms   →  TPS≈{tps:.2f}")
    print(f"  PREFILL TTFT (C={m}, rough): {ttft_ms:.1f} ms")
    print()
    gate_ttft = 800.0
    gate_tps = 15.0
    print(f"  submit gates: TTFT<{gate_ttft}ms  TPS>{gate_tps}")
    print(
        f"    TTFT {'PASS' if ttft_ms < gate_ttft else 'FAIL'}  "
        f"TPS {'PASS' if tps > gate_tps else 'FAIL'}"
    )

    if a.json:
        Path(a.json).write_text(json.dumps(results, indent=2))
        print(f"\n[bench_all] wrote {a.json}")

    try:
        if ctx is not None:
            dev.free(ctx.id)
    except Exception:
        pass
    try:
        dev.close()
    except Exception:
        pass
    return 0 if (tps > gate_tps and ttft_ms < gate_ttft) else 1


if __name__ == "__main__":
    sys.exit(main())
