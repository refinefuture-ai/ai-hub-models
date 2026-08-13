# Copyright 2026 REFFT authors.
"""Device bench harness for SmolVLM VISA ops (ResourceSession + wall time)."""

from __future__ import annotations

import argparse
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from refft.client import Access, Device, PageRole
from refft.visa import (
    CAP_DMA_ASYNC,
    CAP_HVX,
    PROF_COMPUTE,
    PROFILE_WHOLE_PROGRAM,
    ProgramBuilder,
)


@dataclass
class BenchResult:
    name: str
    us_mean: float
    us_std: float
    iters: int
    notes: str = ""

    def line(self) -> str:
        return (
            f"{self.name:44s}  {self.us_mean:10.1f} ± {self.us_std:7.1f} us"
            f"  n={self.iters}  {self.notes}"
        )


def add_device_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--host", default=os.environ.get("VISA_HOST", "127.0.0.1"))
    ap.add_argument(
        "--port", type=int, default=int(os.environ.get("VISA_PORT", "5610"))
    )
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)


def connect(host: str, port: int) -> Device:
    d = Device(host, port)
    # Lean arenas; weights map dynamically.
    d.runtime_config(native=32 << 20, cache=64 << 20, io=32 << 20)
    return d


def run_builder_bench(
    dev: Device,
    name: str,
    build_fn: Callable[[ProgramBuilder], None],
    *,
    scratch: int = 4 << 20,
    weight_blob: bytes | None = None,
    iters: int = 20,
    warmup: int = 3,
) -> BenchResult:
    """Build a VISA program, register via ResourceSession, time ``prog_run``."""
    b = ProgramBuilder(scratch)
    # Caps: HVX+DMA for all; HMX only when build_fn uses HMX ops.
    b.require_caps(CAP_DMA_ASYNC | CAP_HVX)
    try:
        b.reserve_profile_slots(8)
        b.profile_mark(PROF_COMPUTE)
    except Exception:
        pass
    build_fn(b)
    try:
        b.profile_mark(PROFILE_WHOLE_PROGRAM)
    except Exception:
        pass
    image = b.finish()

    sess = dev.session()
    io_sz = max(2 << 20, 64 << 10)
    io_id = sess.alloc_page(PageRole.IO, Access.READ_WRITE, io_sz)
    sess.page_map(io_id)
    sess.page_zero(io_id)

    # Server RegisterProgram requires ≥1 weight page even for pure-act ops.
    blob = (
        weight_blob
        if (weight_blob is not None and len(weight_blob) > 0)
        else b"\x00" * 4096
    )
    w_id = sess.alloc_page(PageRole.WEIGHT, Access.READ_ONLY, len(blob))
    sess.page_map(w_id)
    sess.page_write(w_id, 0, blob)

    prog_id = sess.prog_register(image, io_id, [w_id])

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
        except Exception:
            pass
        try:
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
    )


def random_wh_i4_page(n: int, k: int, seed: int = 0) -> bytes:
    """Synthetic WH-I4 pure + sideband (sums i32[n] | wscale f32[n])."""
    from smolvlm2.ops.linear.layout import (
        wh_pure_bytes,
    )

    rng = np.random.default_rng(seed)
    pure = wh_pure_bytes(n, k)
    codes = rng.integers(0, 256, size=pure, dtype=np.uint8).tobytes()
    sums = rng.integers(-100, 100, size=n, dtype=np.int32).tobytes()
    wsc = rng.standard_normal(n).astype(np.float32).tobytes()
    return codes + sums + wsc


def print_results(title: str, results: Sequence[BenchResult]) -> None:
    print(f"\n=== {title} ===")
    for r in results:
        print(r.line())
    if results:
        total = sum(r.us_mean for r in results)
        print(f"{'TOTAL':44s}  {total:10.1f} us")
