# Copyright 2026 REFFT authors.
"""Bench SmolVLM DSP lm_head + argmax (HVX vrmpy dual-buffer)."""

from __future__ import annotations

import argparse
import sys

import numpy as np
from refft.visa import ProgramBuilder

from smolvlm2.benches.harness import (
    add_device_args,
    connect,
    print_results,
    run_builder_bench,
)
from smolvlm2.benches.workloads import DEFAULT_WL
from smolvlm2.ops import emit_lm_head_argmax_vrmpy


def _fake_lm_page_v6(vocab: int, k: int, tile: int, seed: int = 0) -> bytes:
    """Pack v6: codes i8[V,K] || tile-major (f32 nsum_neg[tile] || f32 scale[tile])."""
    rng = np.random.default_rng(seed)
    codes = rng.integers(-127, 127, size=(vocab, k), dtype=np.int8).tobytes()
    n_tiles = vocab // tile
    side = bytearray()
    for _ in range(n_tiles):
        nsum = rng.standard_normal(tile).astype(np.float32)
        scale = rng.random(tile).astype(np.float32) * 0.02 + 0.001
        side += nsum.tobytes()
        side += scale.tobytes()
    return codes + bytes(side)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    add_device_args(ap)
    ap.add_argument(
        "--vocab-tiles",
        type=int,
        default=4,
        help="vocab = tiles * lm_head_tile (default 4 for speed).",
    )
    args = ap.parse_args(argv)
    wl = DEFAULT_WL
    tile = wl.lm_head_tile
    vocab = tile * max(1, args.vocab_tiles)
    k = wl.hidden_pad
    codes_bytes = vocab * k
    wblob = _fake_lm_page_v6(vocab, k, tile)
    # nsum plane starts after codes (tile-major with scale interleaved per tile;
    # emit uses nsum_off as base of sideband when tile-major).
    nsum_off = codes_bytes
    scale_off = (
        codes_bytes  # pack v6: tile-major nsum||scale; scale_off = sideband base
    )

    def build(b: ProgramBuilder) -> None:
        hid = b.frame.alloc_bytes(k * 2, "hid")
        emit_lm_head_argmax_vrmpy(
            b,
            40,
            hid,
            k,
            weight_page=0,
            codes_off=0,
            scale_off=scale_off,
            vocab=vocab,
            tile_rows=tile,
            nsum_off=nsum_off,
            online_nsum=False,
            sideband_tile_major=True,
            scale_is_f32=True,
            nsum_is_f32=True,
            threads=1,
            compute_threads=1,  # serial compute for micro-bench stability
        )

    dev = connect(args.host, args.port)
    try:
        r = run_builder_bench(
            dev,
            f"lm_head.vrmpy_v{vocab}_k{k}_tile{tile}",
            build,
            weight_blob=wblob,
            iters=args.iters,
            warmup=args.warmup,
            scratch=8 << 20,
        )
        print(r.line(), flush=True)
        print_results("SmolVLM lm_head", [r])
    except Exception as e:
        print(f"SKIP lm_head: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
