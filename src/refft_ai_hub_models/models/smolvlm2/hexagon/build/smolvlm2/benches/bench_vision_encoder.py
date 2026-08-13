#!/usr/bin/env python3
# Copyright 2026 REFFT authors.
"""Device bench: full ViT encoder (N layers + post-LN) on visa_server.

Reports wall ``prog_run`` and **vision prefill speed**:
  * patch_tok/s  — input patches T / encoder_s  (T=1024 for 512/16)
  * ms/layer     — encoder_ms / layers
  * vision_tok/s — tokens after pixel-shuffle (Tv=64 for scale=4) / encoder_s
                   (geometry-only; connector not in this program)

Requires HTP with LAYER_NORM / GELU / non-causal flash. Prefer a **fresh**
visa_server process (arena/DMA pollution across large programs).

Example::

  PYTHONPATH=… \\
    python3 -m smolvlm2.benches.bench_vision_encoder \\
      --host 127.0.0.1 --port 5599 --tokens 1024 --layers 12 --chunk 64
"""

from __future__ import annotations

import argparse
import math
import os
import struct
import sys
import time

import numpy as np
from refft.client import Access, Device, PageRole
from refft.visa.program import HEADER_FORMAT

from smolvlm2.benches.bench_vision_layer import _synth_layer
from smolvlm2.benches.harness import BenchResult, add_device_args, print_results
from smolvlm2.vision_program import (
    VisionIoLayout,
    VisionLayerWeights,
    VisionProgramConfig,
    VisionWeightSlot,
    build_vision_encoder_program,
    estimate_chunk_peak_bytes,
    pack_vision_layer_weights,
    program_stats,
)


def pack_encoder_pages(
    cfg: VisionProgramConfig, seed: int = 0
) -> tuple[bytes, list[VisionLayerWeights], VisionIoLayout, int, bytes]:
    """One weight page (all layers) + IO (resid|q|kv|per-layer meta|post_ln)."""
    io = VisionIoLayout.plan(cfg.tokens, cfg.hidden)
    T, H = cfg.tokens, cfg.hidden
    blob = bytearray()
    layer_ws: list[VisionLayerWeights] = []
    meta_cur = io.meta
    io_parts: list[tuple[int, bytes]] = []  # (offset, bytes) for meta fill

    for li in range(cfg.layers):
        ly = _synth_layer(cfg.hidden, cfg.intermediate, seed=seed + li * 17)
        packed = pack_vision_layer_weights(ly, cfg)
        slots = {}
        for name in ("q", "k", "v", "o", "fc1", "fc2"):
            off = len(blob)
            blob.extend(packed[name]["wh_i4"])
            while len(blob) % 64:
                blob.append(0)
            slots[name] = VisionWeightSlot(
                page=0,
                offset=off,
                n=packed[name]["n"],
                k=packed[name]["k"],
                bias_io_offset=None,
            )
        ln1_io = meta_cur
        ln2_io = meta_cur + H * 4
        meta_cur = ln2_io + H * 4
        io_parts.append((ln1_io, packed["ln1"]))
        io_parts.append((ln2_io, packed["ln2"]))
        for name in ("q", "k", "v", "o", "fc1", "fc2"):
            b = packed[name]["bias_f16"]
            if b:
                slots[name] = VisionWeightSlot(
                    page=0,
                    offset=slots[name].offset,
                    n=slots[name].n,
                    k=slots[name].k,
                    bias_io_offset=meta_cur,
                )
                io_parts.append((meta_cur, b))
                meta_cur += slots[name].n * 2
        layer_ws.append(
            VisionLayerWeights(
                ln1_affine_io=ln1_io,
                ln2_affine_io=ln2_io,
                q=slots["q"],
                k=slots["k"],
                v=slots["v"],
                o=slots["o"],
                fc1=slots["fc1"],
                fc2=slots["fc2"],
            )
        )

    post_io = meta_cur
    # post LN affine (ones/zeros)
    post_aff = pack_affine_ones(H)
    io_parts.append((post_io, post_aff))
    meta_end = post_io + H * 4

    io_buf = bytearray(meta_end)
    # residual random f16
    resid = (
        (
            np.random.default_rng(seed + 99).standard_normal(T * H, dtype=np.float32)
            * 0.3
        )
        .astype(np.float16)
        .tobytes()
    )
    io_buf[io.resid : io.resid + len(resid)] = resid
    for off, data in io_parts:
        io_buf[off : off + len(data)] = data

    return bytes(blob), layer_ws, io, post_io, bytes(io_buf)


def pack_affine_ones(h: int) -> bytes:
    g = np.ones(h, dtype=np.float16)
    b = np.zeros(h, dtype=np.float16)
    return np.concatenate([g, b]).tobytes()


def vision_tokens_after_shuffle(tokens: int, scale: int = 4) -> int:
    """Tv after pixel-shuffle: (side/scale)^2 when tokens = side^2."""
    side = int(round(math.sqrt(tokens)))
    if side * side != tokens or side % scale != 0:
        return tokens  # unknown geometry — report as-is
    s = side // scale
    return s * s


def run_encoder_bench(
    dev: Device,
    cfg: VisionProgramConfig,
    *,
    iters: int,
    warmup: int,
) -> BenchResult:
    weight_blob, lws, io_layout, post_io, io_init = pack_encoder_pages(cfg)
    t_build0 = time.perf_counter()
    img = build_vision_encoder_program(
        cfg, lws, post_ln_affine_io=post_io, io=io_layout
    )
    build_ms = (time.perf_counter() - t_build0) * 1e3
    st = program_stats(img)
    chunk = cfg.resolved_chunk()
    hdr = struct.unpack_from(HEADER_FORMAT, img, 0)
    scratch_hdr = int(hdr[5]) if len(hdr) > 5 else 0
    tv = vision_tokens_after_shuffle(cfg.tokens)
    notes = (
        f"L={cfg.layers} chunk={chunk} n_chunks={math.ceil(cfg.tokens / chunk)} "
        f"instrs={st['instrs']} flash={st['has_flash']} "
        f"scratch={scratch_hdr // 1024}KiB w={len(weight_blob) // 1024}KiB "
        f"io={len(io_init) // 1024}KiB build={build_ms:.0f}ms Tv={tv}"
    )

    io_need = max(len(io_init) + 256 * 1024, 8 << 20)
    if len(io_init) < io_need:
        io_init = io_init + b"\x00" * (io_need - len(io_init))

    sess = dev.session()
    w_id = sess.alloc_page(PageRole.WEIGHT, Access.READ_ONLY, len(weight_blob))
    sess.page_write(w_id, 0, weight_blob)
    sess.page_map(w_id)
    io_id = sess.alloc_page(PageRole.IO, Access.READ_WRITE, io_need)
    sess.page_write(io_id, 0, io_init)
    sess.page_map(io_id)

    try:
        prog_id = sess.prog_register(img, io_id, [w_id])
    except Exception as e:
        try:
            sess.page_unmap(w_id)
            sess.free_page(w_id)
            sess.page_unmap(io_id)
            sess.free_page(io_id)
        except Exception:
            pass
        raise RuntimeError(f"prog_register failed: {e}") from e

    times: list[float] = []
    try:
        for i in range(warmup + iters):
            t0 = time.perf_counter()
            sess.prog_run(prog_id)
            dt = (time.perf_counter() - t0) * 1e6
            if i >= warmup:
                times.append(dt)
    finally:
        try:
            sess.prog_drop(prog_id)
        except Exception:
            pass
        try:
            sess.page_unmap(w_id)
            sess.free_page(w_id)
            sess.page_unmap(io_id)
            sess.free_page(io_id)
        except Exception:
            pass

    arr = np.asarray(times, dtype=np.float64)
    return BenchResult(
        name=f"vision_enc_T{cfg.tokens}_L{cfg.layers}_C{chunk}",
        us_mean=float(arr.mean()) if arr.size else float("nan"),
        us_std=float(arr.std()) if arr.size else float("nan"),
        iters=int(arr.size),
        notes=notes,
    )


def print_prefill_speed(cfg: VisionProgramConfig, us_mean: float) -> None:
    """Vision prefill speed scoreboard (patch + post-shuffle token rates)."""
    s = us_mean * 1e-6
    if s <= 0 or not math.isfinite(s):
        print("prefill_speed: n/a")
        return
    T = cfg.tokens
    L = cfg.layers
    tv = vision_tokens_after_shuffle(T)
    patch_tps = T / s
    vision_tps = tv / s
    ms_layer = (us_mean * 1e-3) / max(L, 1)
    print()
    print("=== ViT prefill speed ===")
    print(f"  encoder_ms          = {us_mean * 1e-3:.2f}")
    print(f"  ms_per_layer        = {ms_layer:.2f}")
    print(f"  patch_tokens T      = {T}")
    print(f"  patch_tok/s         = {patch_tps:.1f}   (patches through encoder / wall)")
    print(f"  vision_tokens Tv    = {tv}  (after pixel-shuffle scale=4 if T=side^2)")
    print(
        f"  vision_tok/s        = {vision_tps:.1f}   "
        f"(Tv / encoder_s; connector not included)"
    )
    print(
        f"  host_dense_ref      = ~311 ms/layer @ T=1024 "
        f"→ ~{311 * L:.0f} ms full / "
        f"~{T / (0.311 * L):.0f} patch_tok/s"
    )
    print(f"  speedup_vs_host     = {(311.0 * L) / (us_mean * 1e-3):.2f}x  (time)")
    print(
        f"BASELINE vision_prefill encoder_ms={us_mean * 1e-3:.2f} "
        f"patch_tok/s={patch_tps:.1f} vision_tok/s={vision_tps:.1f} "
        f"ms/layer={ms_layer:.2f}"
    )


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    add_device_args(ap)
    ap.add_argument("--tokens", type=int, default=1024)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=768)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--intermediate", type=int, default=3072)
    ap.add_argument("--scratch-mb", type=int, default=8)
    args = ap.parse_args(argv)

    dev = Device(args.host, args.port)
    # Large weight (~12×3.5MB) + IO (~6MB staging)
    dev.runtime_config(native=96 << 20, cache=16 << 20, io=48 << 20)

    cfg = VisionProgramConfig(
        tokens=args.tokens,
        hidden=args.hidden,
        heads=args.heads,
        intermediate=args.intermediate,
        layers=args.layers,
        chunk_tokens=args.chunk if args.chunk > 0 else 64,
        scratch_bytes=args.scratch_mb << 20,
        sdpa_path=os.environ.get("REFFT_VISION_SDPA_PATH", "flash_hmx"),
    )
    chunk = cfg.resolved_chunk()
    print(
        f"[bench_vision_encoder] T={cfg.tokens} L={cfg.layers} "
        f"H={cfg.hidden} I={cfg.intermediate} chunk={chunk} "
        f"n_chunks={math.ceil(cfg.tokens / chunk)} "
        f"sdpa={cfg.sdpa_path} host={args.host}:{args.port}",
        flush=True,
    )
    print(
        f"  peak_est~{estimate_chunk_peak_bytes(chunk, cfg.tokens, cfg.hidden, cfg.intermediate) // 1024}KiB "
        f"Tv_after_shuffle={vision_tokens_after_shuffle(cfg.tokens)}",
        flush=True,
    )

    try:
        r = run_encoder_bench(dev, cfg, iters=args.iters, warmup=args.warmup)
    except Exception as e:
        print(f"FAIL: {e}", file=sys.stderr, flush=True)
        return 1

    print_results("SmolVLM ViT full encoder (device)", [r])
    print_prefill_speed(cfg, r.us_mean)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
