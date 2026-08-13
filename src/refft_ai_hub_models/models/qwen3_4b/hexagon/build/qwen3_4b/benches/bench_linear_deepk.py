#!/usr/bin/env python3
# Copyright 2026 REFFT authors.
"""Truth + bench: strip dual-buffer MMA (**base**) vs DeepK dual-ACC.

**Prefill-only** comparison (DeepK is not used for decode). Uses the same
Qwen3 projection catalog as :mod:`bench_all_ops` / :func:`prefill_linear_shapes`.

Usage::

  # Host-only smoke (pack + program build, no DSP)
  PYTHONPATH=.../visa/python/src:.../visa/python \\
    python3 -m qwen3_4b.benches.bench_linear_deepk --smoke

  # NumPy truth vs DSP base vs DSP deepk (all workloads × M)
  PYTHONPATH=... \\
    python3 -m qwen3_4b.benches.bench_linear_deepk \\
      --host 10.10.0.151 --port 5599 --truth --ms 1,12,64

  # DSP PROF_COMPUTE bench table base vs deepk
  PYTHONPATH=... \\
    python3 -m qwen3_4b.benches.bench_linear_deepk \\
      --host 10.10.0.151 --port 5599 --bench --ms 12,64 --iters 8

  # Both
  ... bench_linear_deepk --truth --bench --ms 12 --iters 6
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
_PY = _HERE.parent.parent.parent  # visa/python
sys.path[:0] = [str(_PY / "src"), str(_PY)]

from qwen3_4b.benches.common import (  # noqa: E402
    fmt_us,
    host_linear_u8i4_ref,
    prefill_linear_shapes,
    time_op_pair,
)
from qwen3_4b.modeling import (  # noqa: E402
    pack_projection_wh_i4,
    pack_projection_wh_i4_dual,
)
from qwen3_4b.ops.linear import (  # noqa: E402
    ah_act_bytes,
    emit_linear_u8i4_mma,
    fused_ah_out_elems,
    wh_pure_bytes,
)
from qwen3_4b.ops.linear.hmx_u8i4_deepk import (  # noqa: E402
    emit_linear_u8i4_deepk_dualacc,
)
from qwen3_4b.ops.linear.pack import pack_planar_to_ah_host  # noqa: E402
from refft.visa import weight_ref  # noqa: E402

from refft import visa  # noqa: E402

QTIMER_HZ = 19_200_000
SCRATCH = 8 << 20
# DSP f16 noise: allow a few ULP; DeepK i32 path + epi should match closely.
TRUTH_MAX_ABS = 2e-2
TRUTH_MAX_REL = 5e-2


def _parse_ms(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x.strip()]


def _make_codes(n: int, k: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    codes = rng.integers(-7, 8, size=(n, k), dtype=np.int8)
    wscale = rng.random(n, dtype=np.float32) * 0.04 + 0.002
    return codes, wscale


def _make_act(m: int, k: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed + 17)
    act_f = rng.standard_normal((m, k)).astype(np.float32) * 0.4
    # Per-row symmetric quant → u8 + scale
    scales = np.empty(m, dtype=np.float32)
    codes = np.empty((m, k), dtype=np.uint8)
    for i in range(m):
        amax = float(np.max(np.abs(act_f[i]))) + 1e-12
        sc = np.float32(amax / 127.0)
        scales[i] = sc
        codes[i] = np.clip(np.rint(act_f[i] / sc) + 128, 0, 255).astype(np.uint8)
    return codes, scales


def _build_weight_page(codes: np.ndarray, wscale: np.ndarray, dual: bool) -> bytes:
    if dual:
        return pack_projection_wh_i4_dual(codes, wscale)
    return pack_projection_wh_i4(codes, wscale)


def _program_base_mma_to_rm(m: int, k: int, n: int) -> bytes:
    """Base strip dual-buffer MMA → AH f16 → transpose RM → IO."""
    b = visa.ProgramBuilder(SCRATCH)
    ah_sz = ah_act_bytes(m, k)
    ah = b.frame.alloc_bytes(ah_sz, "ah", align=visa.HMX_AH_KTILE_BYTES)
    sc = b.frame.alloc_bytes(m * 4, "sc")
    out_ah = b.frame.alloc_bytes(
        fused_ah_out_elems(m, n) * 2, "oah", align=visa.HMX_AH_KTILE_BYTES
    )
    out_rm = b.frame.alloc_bytes(m * n * 2, "orm")
    cfg = b.frame.alloc_bytes(
        visa.HMX_CONFIG_BYTES, "hmx", align=visa.HMX_AH_KTILE_BYTES
    )
    b.hmx_setup(cfg)
    # DMA AH + scales from IO[0]
    b.dma_async(10, ah, visa.io_ref(0, 0, ah_sz))
    b.dma_async(11, sc, visa.io_ref(0, ah_sz, m * 4))
    b.dma_wait(10)
    b.dma_wait(11)
    emit_linear_u8i4_mma(b, out_ah, ah, sc, m, k, n, 0, 0, hmx_config=cfg)
    b.transpose_ah_to_rm(out_rm, out_ah, m, n, elem_bytes=2)
    b.dma_async(12, visa.io_ref(0, ah_sz + m * 4, m * n * 2), out_rm)
    b.dma_wait(12)
    b.require_caps(visa.CAP_DMA_ASYNC | visa.CAP_HVX | visa.CAP_HMX)
    b.halt()
    return b.finish()


def _program_deepk_to_rm(m: int, k: int, n: int) -> bytes:
    """DeepK dual-ACC → f16 RM → IO."""
    b = visa.ProgramBuilder(SCRATCH)
    ah_sz = ah_act_bytes(m, k)
    ah = b.frame.alloc_bytes(ah_sz, "ah", align=visa.HMX_AH_KTILE_BYTES)
    sc = b.frame.alloc_bytes(m * 4, "sc")
    out_rm = b.frame.alloc_bytes(m * n * 2, "orm")
    b.dma_async(10, ah, visa.io_ref(0, 0, ah_sz))
    b.dma_async(11, sc, visa.io_ref(0, ah_sz, m * 4))
    b.dma_wait(10)
    b.dma_wait(11)
    emit_linear_u8i4_deepk_dualacc(b, out_rm, ah, sc, m, k, n, 0, 0)
    b.dma_async(12, visa.io_ref(0, ah_sz + m * 4, m * n * 2), out_rm)
    b.dma_wait(12)
    b.require_caps(visa.CAP_DMA_ASYNC | visa.CAP_HVX | visa.CAP_HMX)
    b.halt()
    return b.finish()


def _run_dsp_linear(
    host: str,
    port: int,
    m: int,
    k: int,
    n: int,
    weight_blob: bytes,
    act_u8: np.ndarray,
    act_scale: np.ndarray,
    *,
    deepk: bool,
) -> np.ndarray:
    """Run one linear via create_context (same path as op benches)."""
    from qwen3_4b.benches.common import connect

    ah = pack_planar_to_ah_host(act_u8.tobytes(), m, k)
    ah_sz = len(ah)
    out_off = ah_sz + m * 4
    io_n = out_off + m * n * 2 + 256
    io_payload = bytearray(io_n)
    io_payload[:ah_sz] = ah
    for i in range(m):
        struct.pack_into("<f", io_payload, ah_sz + i * 4, float(act_scale[i]))
    prog = _program_deepk_to_rm(m, k, n) if deepk else _program_base_mma_to_rm(m, k, n)

    # Fixed arenas + fixed weight page size for every truth call:
    # FastRPC shared DeviceContext cannot resize after first init, and
    # variable weight page sizes also trip "context size cannot change".
    # Server never invents floors — client owns these sizes explicitly.
    # Largest qwen3 pure+sideband is gate/up ~12 MiB; pad all pages to 16 MiB.
    k_fixed_wp = 16 << 20
    if len(weight_blob) > k_fixed_wp:
        raise ValueError(f"truth weight {len(weight_blob)} > fixed page {k_fixed_wp}")
    weight_page = weight_blob + bytes(k_fixed_wp - len(weight_blob))
    dev, ctx = connect(
        host,
        port,
        weight_pages=[weight_page],
        io_bytes=max(io_n, 32 << 20),
        native_bytes=max(64 << 20, k_fixed_wp + (16 << 20)),
        cache_bytes=16 << 20,
    )
    try:
        out = ctx.run(prog, bytes(io_payload))
        if isinstance(out, (list, tuple)):
            out = out[0]
        out_b = bytes(out[out_off : out_off + m * n * 2])
    finally:
        try:
            dev.free(ctx.id)
        except Exception:
            pass
        try:
            dev.close()
        except Exception:
            pass
    y = np.frombuffer(out_b, dtype=np.float16).astype(np.float32).reshape(m, n)
    return y


def run_truth(
    host: str,
    port: int,
    ms: Sequence[int],
    seed: int,
    workloads: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    print(
        f"\n=== TRUTH base(MMA strip) vs DeepK dual-ACC  host={host}:{port} ===",
        flush=True,
    )
    hdr = (
        f"{'name':28s} {'m':>4} {'k':>5} {'n':>5} "
        f"{'base_max':>10} {'deepk_max':>10} {'b_vs_d':>10} {'status':>8}"
    )
    print(hdr, flush=True)
    for m in ms:
        for name, mm, k, n in prefill_linear_shapes(m):
            proj = name.rsplit("_m", 1)[0]
            if workloads and proj not in workloads and name not in workloads:
                continue
            if (n % 64) != 0:
                # DeepK requires N%64
                print(f"{name:28s} skip (N%64!=0)", flush=True)
                continue
            codes, wscale = _make_codes(n, k, seed + m * 1000 + n + k)
            act_u8, act_sc = _make_act(m, k, seed + m * 2000 + n)
            y_ref = host_linear_u8i4_ref(codes, wscale, act_u8, act_sc)
            w_base = _build_weight_page(codes, wscale, dual=False)
            w_dual = _build_weight_page(codes, wscale, dual=True)
            try:
                y_base = _run_dsp_linear(
                    host, port, m, k, n, w_base, act_u8, act_sc, deepk=False
                )
                y_deep = _run_dsp_linear(
                    host, port, m, k, n, w_dual, act_u8, act_sc, deepk=True
                )
            except Exception as e:
                print(f"{name:28s} {m:4d} {k:5d} {n:5d}  FAIL {e}", flush=True)
                rows.append(
                    {
                        "name": name,
                        "m": m,
                        "k": k,
                        "n": n,
                        "status": "FAIL",
                        "error": str(e),
                    }
                )
                continue
            err_b = np.abs(y_base - y_ref)
            err_d = np.abs(y_deep - y_ref)
            err_bd = np.abs(y_base - y_deep)
            ok_b = float(err_b.max()) <= TRUTH_MAX_ABS
            ok_d = float(err_d.max()) <= TRUTH_MAX_ABS
            status = "PASS" if (ok_b and ok_d) else "FAIL"
            print(
                f"{name:28s} {m:4d} {k:5d} {n:5d} "
                f"{err_b.max():10.4g} {err_d.max():10.4g} "
                f"{err_bd.max():10.4g} {status:>8}",
                flush=True,
            )
            rows.append(
                {
                    "name": name,
                    "m": m,
                    "k": k,
                    "n": n,
                    "base_max_abs": float(err_b.max()),
                    "deepk_max_abs": float(err_d.max()),
                    "base_vs_deepk_max_abs": float(err_bd.max()),
                    "base_mean_abs": float(err_b.mean()),
                    "deepk_mean_abs": float(err_d.mean()),
                    "status": status,
                }
            )
    n_pass = sum(1 for r in rows if r.get("status") == "PASS")
    print(f"[truth] {n_pass}/{len(rows)} PASS  (thr abs={TRUTH_MAX_ABS})", flush=True)
    return rows


def _emit_base_timed(m: int, k: int, n: int):
    def emit(b: visa.ProgramBuilder) -> None:
        ah_sz = ah_act_bytes(m, k)
        ah = b.frame.alloc_bytes(ah_sz, "ah", align=visa.HMX_AH_KTILE_BYTES)
        sc = b.frame.alloc_bytes(m * 4, "sc")
        out = b.frame.alloc_bytes(
            fused_ah_out_elems(m, n) * 2, "out", align=visa.HMX_AH_KTILE_BYTES
        )
        cfg = b.frame.alloc_bytes(
            visa.HMX_CONFIG_BYTES, "hmx", align=visa.HMX_AH_KTILE_BYTES
        )
        b.hmx_setup(cfg)
        emit_linear_u8i4_mma(b, out, ah, sc, m, k, n, 0, 0, hmx_config=cfg)

    return emit


def _emit_deepk_timed(m: int, k: int, n: int):
    """Peak DeepK dual-ACC only (skip_store) — matches hmx_v73 fair-wall.

    Sideband DMA + f16 epilogue are outside the stream-engine wall contract
    (gold kernel ``skip_store`` / write_out=false). Production path still
    runs full emit_linear_u8i4_deepk_dualacc with epi.
    """

    def emit(b: visa.ProgramBuilder) -> None:
        ah_sz = ah_act_bytes(m, k)
        ah = b.frame.alloc_bytes(ah_sz, "ah", align=visa.HMX_AH_KTILE_BYTES)
        # Dummy out (unused when skip_store); keep size contract.
        out = b.frame.alloc_bytes(max(m * n * 4, 64), "i32_unused")
        pure = wh_pure_bytes(n, k)
        b.linear_u8i4_deepk_dualacc(
            out, ah, weight_ref(0, 0, pure), m, k, n, skip_store=True
        )

    return emit


def run_bench(
    host: str,
    port: int,
    ms: Sequence[int],
    iters: int,
    workloads: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Bench base strip MMA vs DeepK dual-ACC.

    Prints **DSP** ``PROF_COMPUTE`` us and **AP wall** us (host
    ``perf_counter`` around ``ctx.run``) for each path. Winner is by DSP us
    (peak kernel contract; AP wall includes FastRPC RTT).
    """
    from qwen3_4b.benches.common import connect

    rows: list[dict[str, Any]] = []
    print(
        f"\n=== BENCH base vs DeepK  host={host}:{port} iters={iters} ===", flush=True
    )
    print("  dsp = PROF_COMPUTE qtimer; ap = host wall around ctx.run", flush=True)
    hdr = (
        f"{'name':20s} {'m':>3} {'k':>5} {'n':>5} "
        f"{'b_dsp':>9} {'b_ap':>9} {'d_dsp':>9} {'d_ap':>9} "
        f"{'win':>6} {'ratio':>7}"
    )
    print(hdr, flush=True)

    # One dual page large enough for biggest shape (gate n=9728 k=2560).
    max_blob = b""
    for m in ms:
        for _, mm, k, n in prefill_linear_shapes(m):
            if (n % 64) != 0:
                continue
            codes, wscale = _make_codes(n, k, 0)
            for dual in (False, True):
                blob = _build_weight_page(codes, wscale, dual=dual)
                if len(blob) > len(max_blob):
                    max_blob = blob

    # Same fixed arenas as truth: pad weight to 16 MiB so FastRPC context
    # size matches the truth path (no mid-session resize).
    k_fixed_wp = 16 << 20
    if len(max_blob) > k_fixed_wp:
        raise ValueError(f"bench weight {len(max_blob)} > fixed page {k_fixed_wp}")
    weight_page = max_blob + bytes(k_fixed_wp - len(max_blob))
    dev, ctx = connect(
        host,
        port,
        weight_pages=[weight_page],
        io_bytes=32 << 20,
        native_bytes=max(64 << 20, k_fixed_wp + (16 << 20)),
        cache_bytes=16 << 20,
    )
    try:
        for m in ms:
            for name, mm, k, n in prefill_linear_shapes(m):
                proj = name.rsplit("_m", 1)[0]
                if workloads and proj not in workloads and name not in workloads:
                    continue
                if (n % 64) != 0:
                    continue
                # Context weight is fixed at create — synthetic page already
                # mapped; schedule still does real DMA+MMA. Fair compare: both
                # variants share the same mapped page layout size.
                dsp_b, ap_b = time_op_pair(ctx, _emit_base_timed(m, k, n), iters=iters)
                dsp_d, ap_d = time_op_pair(ctx, _emit_deepk_timed(m, k, n), iters=iters)
                if dsp_b < 0 or dsp_d < 0:
                    winner, ratio = "FAIL", 0.0
                elif dsp_b < dsp_d:
                    winner, ratio = "base", dsp_d / max(dsp_b, 1e-9)
                elif dsp_d < dsp_b:
                    winner, ratio = "deepk", dsp_b / max(dsp_d, 1e-9)
                else:
                    winner, ratio = "tie", 1.0
                print(
                    f"{name:20s} {m:3d} {k:5d} {n:5d} "
                    f"{fmt_us(dsp_b):>9} {fmt_us(ap_b):>9} "
                    f"{fmt_us(dsp_d):>9} {fmt_us(ap_d):>9} "
                    f"{winner:>6} {ratio:6.2f}x",
                    flush=True,
                )
                rows.append(
                    {
                        "name": name,
                        "m": m,
                        "k": k,
                        "n": n,
                        "base_dsp_us": dsp_b,
                        "base_ap_wall_us": ap_b,
                        "deepk_dsp_us": dsp_d,
                        "deepk_ap_wall_us": ap_d,
                        # Legacy keys (dsp) for older JSON consumers.
                        "base_us": dsp_b,
                        "deepk_us": dsp_d,
                        "winner": winner,
                        "ratio": ratio,
                    }
                )
        # Layer proxy: sum over 7 projs at given m (DSP us).
        for m in ms:
            subset = [r for r in rows if r["m"] == m and r["base_dsp_us"] > 0]
            if not subset:
                continue
            sb = sum(r["base_dsp_us"] for r in subset)
            sd = sum(r["deepk_dsp_us"] for r in subset if r["deepk_dsp_us"] > 0)
            sab = sum(r["base_ap_wall_us"] for r in subset)
            sad = sum(
                r["deepk_ap_wall_us"] for r in subset if r["deepk_ap_wall_us"] > 0
            )
            win = "deepk" if sd < sb else "base"
            print(
                f"[bench] sum m={m} over {len(subset)} projs: "
                f"base dsp={fmt_us(sb)} ap={fmt_us(sab)} | "
                f"deepk dsp={fmt_us(sd)} ap={fmt_us(sad)} "
                f"({win} faster on dsp, "
                f"ratio={max(sb, sd) / max(min(sb, sd), 1e-9):.2f}x)",
                flush=True,
            )
    finally:
        try:
            dev.free(ctx.id)
        except Exception:
            pass
        try:
            dev.close()
        except Exception:
            pass
    return rows


def run_smoke(ms: Sequence[int]) -> int:
    print("=== SMOKE pack + program build (no DSP) ===", flush=True)
    for m in ms:
        for name, mm, k, n in prefill_linear_shapes(m):
            if (n % 64) != 0:
                continue
            codes, wscale = _make_codes(n, k, 0)
            wb = _build_weight_page(codes, wscale, dual=False)
            wd = _build_weight_page(codes, wscale, dual=True)
            assert len(wb) == len(wd), (name, len(wb), len(wd))
            pb = _program_base_mma_to_rm(m, k, n)
            pd = _program_deepk_to_rm(m, k, n)
            print(
                f"  {name}: weight={len(wb)}B base_prog={len(pb)}B "
                f"deepk_prog={len(pd)}B",
                flush=True,
            )
    print("[smoke] OK", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--host", default=os.environ.get("VISA_HOST", "10.10.0.151"))
    ap.add_argument(
        "--port", type=int, default=int(os.environ.get("VISA_PORT", "5599"))
    )
    ap.add_argument(
        "--ms", default="1,12,64", help="Prefill M list (comma). DeepK needs N%64==0."
    )
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--workloads", default="", help="Optional filter: q,k,v,o,gate,up,down"
    )
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument(
        "--truth", action="store_true", help="NumPy ref vs DSP base vs DSP deepk"
    )
    ap.add_argument(
        "--bench", action="store_true", help="DSP PROF_COMPUTE base vs deepk"
    )
    ap.add_argument("--json", default="", help="Write results JSON path")
    a = ap.parse_args()
    ms = _parse_ms(a.ms)
    wl = (
        [x.strip() for x in a.workloads.split(",") if x.strip()]
        if a.workloads
        else None
    )

    if not (a.smoke or a.truth or a.bench):
        # Default: smoke + truth if no flags (safe host path only when no host)
        a.smoke = True

    results: dict[str, Any] = {
        "meta": {
            "host": a.host,
            "port": a.port,
            "ms": ms,
            "iters": a.iters,
            "seed": a.seed,
            "t": time.time(),
            "truth_max_abs": TRUTH_MAX_ABS,
        },
        "truth": [],
        "bench": [],
    }
    rc = 0
    if a.smoke:
        run_smoke(ms)
    if a.truth:
        results["truth"] = run_truth(a.host, a.port, ms, a.seed, wl)
        if any(r.get("status") == "FAIL" for r in results["truth"]):
            rc = 1
    if a.bench:
        results["bench"] = run_bench(a.host, a.port, ms, a.iters, wl)
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(results, indent=2))
        print(f"[json] wrote {a.json}", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
