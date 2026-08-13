#!/usr/bin/env python3
# Copyright 2026 REFFT authors.
"""Device bench: one ViT encoder layer (chunked VISA program) on visa_server.

Measures wall ``prog_run`` us for production-shaped vision Tile IR:
  LN → QKV HMX → non-causal flash → O → residual → LN → FC1 → GELU → FC2

Requires HTP skel with LAYER_NORM / GELU / FLAG_NON_CAUSAL (rebuild after
opcode changes). Server: ``tasks/hexagon/v81/sm8850/visa/run_server.sh``.

Example::

  PYTHONPATH=…/visa/python/src:…/visa/python \\
    python3 -m smolvlm2.benches.bench_vision_layer \\
      --host 127.0.0.1 --port 5599 --tokens 64 --iters 5
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np
from refft.client import Access, Device, PageRole

from smolvlm2.benches.harness import (
    BenchResult,
    add_device_args,
    print_results,
)
from smolvlm2.vision_program import (
    VisionIoLayout,
    VisionLayerWeights,
    VisionProgramConfig,
    VisionWeightSlot,
    build_vision_layer_program,
    estimate_chunk_peak_bytes,
    pack_vision_layer_weights,
    program_stats,
)


def _synth_layer(hidden: int, intermediate: int, seed: int = 0):
    rng = np.random.default_rng(seed)

    def w(n, k):
        return rng.standard_normal((n, k), dtype=np.float32) * 0.02

    def b(n):
        return rng.standard_normal(n, dtype=np.float32) * 0.01

    return {
        "ln1_w": np.ones(hidden, dtype=np.float32),
        "ln1_b": np.zeros(hidden, dtype=np.float32),
        "ln2_w": np.ones(hidden, dtype=np.float32),
        "ln2_b": np.zeros(hidden, dtype=np.float32),
        "q_w": w(hidden, hidden),
        "q_b": b(hidden),
        "k_w": w(hidden, hidden),
        "k_b": b(hidden),
        "v_w": w(hidden, hidden),
        "v_b": b(hidden),
        "o_w": w(hidden, hidden),
        "o_b": b(hidden),
        "fc1_w": w(intermediate, hidden),
        "fc1_b": b(intermediate),
        "fc2_w": w(hidden, intermediate),
        "fc2_b": b(hidden),
    }


def pack_layer_pages(
    cfg: VisionProgramConfig, seed: int = 0
) -> tuple[bytes, VisionLayerWeights, VisionIoLayout, bytes]:
    """WH-I4 weight page + IO (meta affines/biases + zero resid/q/kv)."""
    ly = _synth_layer(cfg.hidden, cfg.intermediate, seed=seed)
    packed = pack_vision_layer_weights(ly, cfg)
    io = VisionIoLayout.plan(cfg.tokens, cfg.hidden)

    # Weight page: sequential projections q,k,v,o,fc1,fc2
    blob = bytearray()
    slots = {}
    for name in ("q", "k", "v", "o", "fc1", "fc2"):
        off = len(blob)
        blob.extend(packed[name]["wh_i4"])
        # 64 B align
        while len(blob) % 64:
            blob.append(0)
        slots[name] = VisionWeightSlot(
            page=0,
            offset=off,
            n=packed[name]["n"],
            k=packed[name]["k"],
            bias_io_offset=None,  # fill after meta layout
        )

    # IO: resid | q | kv | meta(ln1,ln2,biases)
    T, H = cfg.tokens, cfg.hidden
    meta = io.meta
    ln1_io = meta
    ln2_io = meta + H * 4
    cur = ln2_io + H * 4
    bias_offs = {}
    for name in ("q", "k", "v", "o", "fc1", "fc2"):
        bias_offs[name] = cur
        cur += slots[name].n * 2

    io_bytes = cur
    io_buf = bytearray(io_bytes)
    # residual: random f16
    resid = (
        (np.random.default_rng(seed + 1).standard_normal(T * H, dtype=np.float32) * 0.3)
        .astype(np.float16)
        .tobytes()
    )
    io_buf[io.resid : io.resid + len(resid)] = resid
    # LN affines
    io_buf[ln1_io : ln1_io + H * 4] = packed["ln1"]
    io_buf[ln2_io : ln2_io + H * 4] = packed["ln2"]
    for name in ("q", "k", "v", "o", "fc1", "fc2"):
        b = packed[name]["bias_f16"]
        if b:
            off = bias_offs[name]
            io_buf[off : off + len(b)] = b
            slots[name] = VisionWeightSlot(
                page=0,
                offset=slots[name].offset,
                n=slots[name].n,
                k=slots[name].k,
                bias_io_offset=off,
            )

    lw = VisionLayerWeights(
        ln1_affine_io=ln1_io,
        ln2_affine_io=ln2_io,
        q=slots["q"],
        k=slots["k"],
        v=slots["v"],
        o=slots["o"],
        fc1=slots["fc1"],
        fc2=slots["fc2"],
    )
    return bytes(blob), lw, io, bytes(io_buf)


def run_layer_bench(
    dev: Device,
    cfg: VisionProgramConfig,
    *,
    iters: int,
    warmup: int,
    name: str,
) -> BenchResult:
    weight_blob, lw, io_layout, io_init = pack_layer_pages(cfg)
    img = build_vision_layer_program(cfg, lw, io=io_layout)
    st = program_stats(img)
    chunk = cfg.resolved_chunk()
    peak = estimate_chunk_peak_bytes(chunk, cfg.tokens, cfg.hidden, cfg.intermediate)
    # header scratch_bytes after finish_vision_program tight packing
    import struct

    from refft.visa import HEADER_FORMAT

    # scratch_bytes is field index 5 in header (after magic,ver,n,off,end)
    hdr = struct.unpack_from(HEADER_FORMAT, img, 0)
    scratch_hdr = int(hdr[5]) if len(hdr) > 5 else 0
    notes = (
        f"chunk={chunk} n_chunks={math.ceil(cfg.tokens / chunk)} "
        f"instrs={st['instrs']} flash={st['has_flash']} "
        f"sdpa_fp16={st['has_sdpa_fp16']} "
        f"peak_est~{peak // 1024}KiB scratch_hdr={scratch_hdr // 1024}KiB "
        f"w={len(weight_blob) // 1024}KiB io={len(io_init) // 1024}KiB"
    )

    # IO page must hold full resid|q|kv|meta
    io_need = max(
        len(io_init), io_layout.meta + 256 * 1024, 2 * cfg.tokens * cfg.hidden * 2 * 3
    )
    # Pad IO to at least program staging size
    io_need = max(io_need, 8 << 20)
    if len(io_init) < io_need:
        io_init = io_init + b"\x00" * (io_need - len(io_init))

    sess = dev.session()
    w_id = sess.alloc_page(PageRole.WEIGHT, Access.READ_ONLY, len(weight_blob))
    sess.page_write(w_id, 0, weight_blob)
    sess.page_map(w_id)
    io_id = sess.alloc_page(PageRole.IO, Access.READ_WRITE, io_need)
    sess.page_write(io_id, 0, io_init)
    sess.page_map(io_id)

    # CAP: program already requires HVX|HMX|DMA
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
            # re-seed residual each iter for fairness (optional); skip for pure
            # compute wall (weights/kv stage rewrite dominates otherwise)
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
        name=name,
        us_mean=float(arr.mean()) if arr.size else float("nan"),
        us_std=float(arr.std()) if arr.size else float("nan"),
        iters=int(arr.size),
        notes=notes,
    )


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    add_device_args(ap)
    ap.add_argument(
        "--tokens", type=int, default=64, help="patch tokens (prod=1024; start with 64)"
    )
    ap.add_argument(
        "--layers-geo",
        type=int,
        default=1,
        help="only 1 layer is emitted (geo.layers for future multi)",
    )
    ap.add_argument("--chunk", type=int, default=0, help="0=auto")
    ap.add_argument("--hidden", type=int, default=768)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--intermediate", type=int, default=3072)
    ap.add_argument("--scratch-mb", type=int, default=8)
    args = ap.parse_args(argv)

    # Larger arenas for vision IO + weight
    dev = Device(args.host, args.port)
    dev.runtime_config(native=64 << 20, cache=16 << 20, io=32 << 20)

    cfg = VisionProgramConfig(
        tokens=args.tokens,
        hidden=args.hidden,
        heads=args.heads,
        intermediate=args.intermediate,
        layers=1,
        chunk_tokens=args.chunk,
        scratch_bytes=args.scratch_mb << 20,
        sdpa_path=os.environ.get("REFFT_VISION_SDPA_PATH", "flash_hmx"),
    )
    chunk = cfg.resolved_chunk()
    print(
        f"[bench_vision_layer] T={cfg.tokens} H={cfg.hidden} "
        f"I={cfg.intermediate} chunk={chunk} "
        f"n_chunks={math.ceil(cfg.tokens / chunk)} "
        f"sdpa={cfg.sdpa_path} host={args.host}:{args.port}",
        flush=True,
    )

    try:
        r = run_layer_bench(
            dev,
            cfg,
            iters=args.iters,
            warmup=args.warmup,
            name=f"vision_layer_T{cfg.tokens}_C{chunk}",
        )
    except Exception as e:
        print(f"FAIL: {e}", file=sys.stderr, flush=True)
        return 1

    print_results("SmolVLM ViT layer (device)", [r])
    # Compare to host dense ~311 ms/layer on workstation
    ms = r.us_mean / 1e3
    print(
        f"\nBASELINE device_layer_ms={ms:.2f}  "
        f"(host_dense_ref~311 ms/layer on workstation)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
