#!/usr/bin/env python3
# Copyright 2026 REFFT authors.
"""Prefill operators, one at a time, via ``refft.hexagon.ops`` on the VM.

Shapes are the Qwen3-4B prefill ladder at ``M`` (default 12 = golden
"Who are you?"). Each case builds a tiny VISA program and runs it through
``Device.create_context`` — no 2 GiB pin-all.

Usage::

    scripts/prefill.sh
    scripts/prefill.sh --only rmsnorm,rope
    scripts/prefill.sh --m 12 --iters 4
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable

import numpy as np
from refft.client import Device
from refft.hexagon.ops import (
    LinearBuilder,
    OpBuilder,
    QuantBuilder,
    ResidualBuilder,
    RmsNormBuilder,
    RopeBuilder,
    SdpaBuilder,
    SiluMulBuilder,
    SDPA_PATH_FLASH_HMX,
    emit_linear_u8i4_deepk_dualacc,
    emit_sdpa,
)
from refft.hexagon.ops.linear.layout import (
    ah_act_bytes,
    epilogue_sideband_bytes,
    wh_pure_bytes,
)

from refft import visa

H, I, HD, QH, KVH = 2560, 9728, 128, 32, 8
QW, KVW = QH * HD, KVH * HD
EPS = 1e-6
QTIMER_HZ = 19_200_000
SCRATCH = 8 << 20


def _dummy_wh(n: int, k: int) -> bytes:
    pure = wh_pure_bytes(n, k)
    side = epilogue_sideband_bytes(n, m=0, per_row=False)
    blob = bytearray(pure + side)
    for i in range(0, pure, 17):
        blob[i] = (i * 31 + 7) & 0xFF
    return bytes(blob)


def _connect(host: str, port: int, weight: bytes | None = None):
    dev = Device(host, port)
    native, cache, io = 64 << 20, 16 << 20, 8 << 20
    dev.runtime_config(native=native, cache=cache, io=io)
    pages = [weight if weight is not None else bytes(4096)]
    ctx = dev.create_context(weight_pages=pages, io_bytes=io, cache_bytes=0)
    return dev, ctx


def _time(ctx, emit: Callable, iters: int, warmup: int = 1) -> float:
    b = visa.ProgramBuilder(SCRATCH)
    b.profile_mark(visa.PROF_COMPUTE)
    emit(b)
    b.profile_mark(visa.PROFILE_WHOLE_PROGRAM)
    b.reserve_profile_slots(visa.PROF_KERNEL_END)
    b.set_profile_io_offset(0)
    b.require_caps(visa.CAP_DMA_ASYNC | visa.CAP_HVX | visa.CAP_HMX)
    b.halt()
    prog = b.finish()
    io = bytes(4096)
    samples: list[float] = []
    for i in range(warmup + iters):
        t0 = time.perf_counter()
        out = ctx.run(prog, io)
        ap_us = (time.perf_counter() - t0) * 1e6
        if isinstance(out, (list, tuple)):
            out = out[0]
        ctr = visa.parse_profile(out, 0, visa.PROF_KERNEL_END)
        cyc = int(ctr[visa.PROF_COMPUTE].cycles) if len(ctr) > visa.PROF_COMPUTE else 0
        if cyc <= 0 and ctr:
            cyc = int(ctr[0].cycles)
        if i >= warmup:
            samples.append(cyc / QTIMER_HZ * 1e6 if cyc > 0 else ap_us)
    samples.sort()
    return samples[len(samples) // 2] if samples else -1.0


def _fmt(us: float) -> str:
    if us < 0:
        return "FAIL"
    if us >= 1000:
        return f"{us / 1000:.2f} ms"
    return f"{us:.1f} us"


def case_rmsnorm(m: int):
    def emit(b):
        ob = OpBuilder(b)
        y = b.frame.alloc_bytes(m * H * 2, "y")
        x = b.frame.alloc_bytes(m * H * 2, "x")
        g = b.frame.alloc_bytes(H * 2, "g")
        RmsNormBuilder(ob, eps=EPS)(y, x, g, m, H)

    return emit


def case_rmsnorm_heads(m: int, heads: int):
    def emit(b):
        ob = OpBuilder(b)
        x = b.frame.alloc_bytes(m * heads * HD * 2, "x")
        g = b.frame.alloc_bytes(HD * 2, "g")
        RmsNormBuilder(ob, eps=EPS).build_heads(x, g, m, heads, HD)

    return emit


def case_residual(m: int):
    def emit(b):
        ob = OpBuilder(b)
        o = b.frame.alloc_bytes(m * H * 2, "o")
        a = b.frame.alloc_bytes(m * H * 2, "a")
        c = b.frame.alloc_bytes(m * H * 2, "c")
        ResidualBuilder(ob)(o, a, c, m * H)

    return emit


def case_rope(m: int, heads: int):
    def emit(b):
        ob = OpBuilder(b)
        w = heads * HD
        y = b.frame.alloc_bytes(m * w * 2, "y")
        x = b.frame.alloc_bytes(m * w * 2, "x")
        # Prefill table is [tokens][head_dim] cos‖sin, not a single row.
        tab = b.frame.alloc_bytes(m * HD * 2, "tab")
        RopeBuilder(ob)(y, x, tab, HD, heads, m)

    return emit


def case_quant(m: int):
    def emit(b):
        ob = OpBuilder(b)
        dst = b.frame.alloc_bytes(ah_act_bytes(m, H) + 64, "ah")
        src = b.frame.alloc_bytes(m * H * 2, "x")
        QuantBuilder(ob)(dst, src, m, H)

    return emit


def case_silu(m: int):
    def emit(b):
        ob = OpBuilder(b)
        out = b.frame.alloc_bytes(m * I * 2, "o")
        g = b.frame.alloc_bytes(m * I * 2, "g")
        u = b.frame.alloc_bytes(m * I * 2, "u")
        SiluMulBuilder(ob, variant="f16")(out, g, u, m, I)

    return emit


def case_linear(m: int, k: int, n: int):
    def emit(b):
        ob = OpBuilder(b, profile=False)
        out = b.frame.alloc_bytes(m * n * 2, "out")
        ah = b.frame.alloc_bytes(ah_act_bytes(m, k), "ah")
        sc = b.frame.alloc_bytes(m * 4, "sc")
        lin = LinearBuilder(
            ob,
            emit=emit_linear_u8i4_deepk_dualacc,
            m=m,
            vtcm_bytes=2 << 20,
        )
        lin(out=out, ah=ah, scales=sc, n=n, k=k, page=0, off=0)

    return emit


def case_sdpa_flash(m: int):
    def emit(b):
        ob = OpBuilder(b)
        q = b.frame.alloc_bytes(m * QW * 2, "q")
        k = b.frame.alloc_bytes(m * KVW * 2, "k")
        v = b.frame.alloc_bytes(m * KVW * 2, "v")
        o = b.frame.alloc_bytes(m * QW * 2, "o")
        b.load_gpr_f32(3, 1.0 / (HD**0.5))
        SdpaBuilder(ob, emit=emit_sdpa, causal=True, kernel="flash_hmx")(
            o,
            q,
            k,
            v,
            HD,
            QH,
            KVH,
            m,
            tokens=m,
            kv_heads=KVH,
            scale_gpr=3,
            kv_tile=0,
            path=SDPA_PATH_FLASH_HMX,
        )

    return emit


def catalog(m: int) -> list[tuple[str, Callable, bytes | None]]:
    # LinearBuilder n,k = out_cols, in_cols. Dummy WH is pack(n, k).
    q_w = _dummy_wh(QW, H)
    kv_w = _dummy_wh(KVW, H)
    o_w = _dummy_wh(H, QW)
    gate_w = _dummy_wh(I, H)
    down_w = _dummy_wh(H, I)
    return [
        ("rmsnorm_H2560", case_rmsnorm(m), None),
        ("rmsnorm_q_heads", case_rmsnorm_heads(m, QH), None),
        ("rmsnorm_k_heads", case_rmsnorm_heads(m, KVH), None),
        ("residual_H2560", case_residual(m), None),
        ("rope_q", case_rope(m, QH), None),
        ("rope_k", case_rope(m, KVH), None),
        ("quant_ah_H2560", case_quant(m), None),
        ("silu_mul_I9728", case_silu(m), None),
        ("linear_deepk_q", case_linear(m, H, QW), q_w),
        ("linear_deepk_k", case_linear(m, H, KVW), kv_w),
        ("linear_deepk_v", case_linear(m, H, KVW), kv_w),
        ("linear_deepk_o", case_linear(m, QW, H), o_w),
        ("linear_deepk_gate", case_linear(m, H, I), gate_w),
        ("linear_deepk_up", case_linear(m, H, I), gate_w),
        ("linear_deepk_down", case_linear(m, I, H), down_w),
        ("sdpa_flash_fp16", case_sdpa_flash(m), None),
    ]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="10.10.0.151")
    ap.add_argument("--port", type=int, default=5599)
    ap.add_argument("--m", type=int, default=12, help="prefill rows (golden=12)")
    ap.add_argument("--iters", type=int, default=4)
    ap.add_argument("--only", default="", help="comma names, empty = all")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)

    want = {x.strip() for x in args.only.split(",") if x.strip()}
    cases = [(n, e, w) for n, e, w in catalog(args.m) if not want or n in want]
    if not cases:
        print("no matching cases", file=sys.stderr)
        return 2

    print(f"prefill ops  M={args.m}  host={args.host}:{args.port}", flush=True)
    failed = 0
    if args.smoke:
        for name, emit, _ in cases:
            b = visa.ProgramBuilder(SCRATCH)
            emit(b)
            b.halt()
            print(f"  [smoke] {name:22} {len(b.finish()):6d} B", flush=True)
        return 0

    # One TCP session; recreate the context when the weight page changes.
    dev = None
    ctx = None
    cur_w: bytes | None = object()  # type: ignore[assignment]
    try:
        for name, emit, weight in cases:
            if dev is None or weight != cur_w:
                if dev is not None:
                    try:
                        ctx.free()
                    except Exception:
                        pass
                    dev.close()
                try:
                    dev, ctx = _connect(args.host, args.port, weight)
                    cur_w = weight
                except Exception as e:
                    print(f"  [FAIL ] {name:22} connect: {e}", flush=True)
                    failed += 1
                    dev = None
                    continue
            try:
                us = _time(ctx, emit, iters=args.iters)
                if us < 0:
                    print(f"  [FAIL ] {name:22} run returned no sample", flush=True)
                    failed += 1
                else:
                    print(f"  [ok   ] {name:22} {_fmt(us):>10}  (med {args.iters})", flush=True)
            except Exception as e:
                print(f"  [FAIL ] {name:22} {e}", flush=True)
                failed += 1
    finally:
        if ctx is not None:
            try:
                ctx.free()
            except Exception:
                pass
        if dev is not None:
            try:
                dev.close()
            except Exception:
                pass

    print(f"{len(cases) - failed}/{len(cases)} ok", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    # numpy imported so a missing wheel fails before we touch the DSP
    _ = np
    raise SystemExit(main())
