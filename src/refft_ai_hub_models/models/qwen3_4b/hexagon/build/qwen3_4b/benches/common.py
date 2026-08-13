# Copyright 2026 REFFT authors.
"""Shared DSP PROF_COMPUTE timing for models/qwen3 operator benches.

Uses ``Device.create_context`` + ``Context.run`` so reported us is pure
on-device kernel time (qtimer), not FastRPC RTT.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_PY = _HERE.parent.parent.parent  # visa/python
_SRC = _PY / "src"
for p in (str(_SRC), str(_PY)):
    if p not in sys.path:
        sys.path.insert(0, p)

from qwen3_4b.config import (  # noqa: E402
    HEAD_DIM,
    HIDDEN,
    INTERMEDIATE,
    KV_HEADS,
    Q_HEADS,
    WH_TILE,
)
from refft.hexagon.ops.linear.layout import (  # noqa: E402
    epilogue_sideband_bytes,
    wh_pure_bytes,
)
from refft.client import Device  # noqa: E402

from refft import visa  # noqa: E402

QTIMER_HZ = 19_200_000
SCRATCH = 8 << 20


def connect(
    host: str,
    port: int,
    weight_pages: Sequence[bytes] | None = None,
    io_bytes: int = 8 << 20,
    native_bytes: int = 64 << 20,
    cache_bytes: int = 16 << 20,
) -> tuple[Device, object]:
    """Return (Device, Context). Client always sets arenas via runtime_config."""
    dev = Device(host, port)
    # Mandatory: server never invents NATIVE/CACHE/IO sizes.
    dev.runtime_config(native=native_bytes, cache=cache_bytes, io=io_bytes)
    pages = list(weight_pages) if weight_pages else [bytes(4096)]
    ctx = dev.create_context(weight_pages=pages, io_bytes=io_bytes, cache_bytes=0)
    return dev, ctx


def fake_wh_weight(n: int, k: int) -> bytes:
    """Minimal WH-I4 page: pure strips + sums + wscale (zeros, valid layout)."""
    pure = wh_pure_bytes(n, k)
    side = epilogue_sideband_bytes(n, m=0, per_row=False)
    # Non-zero-ish pattern so DMA/compute is not optimized away.
    blob = bytearray(pure + side)
    for i in range(0, pure, 17):
        blob[i] = (i * 31 + 7) & 0xFF
    return bytes(blob)


def fake_wh_dual_weight(n: int, k: int) -> bytes:
    """WH-I4 dual-interleaved pure (DeepK) + sideband; same size as strip."""
    pure = wh_pure_bytes(n, k)
    side = epilogue_sideband_bytes(n, m=0, per_row=False)
    blob = bytearray(pure + side)
    for i in range(0, pure, 13):
        blob[i] = (i * 17 + 11) & 0xFF
    return bytes(blob)


def host_linear_u8i4_ref(
    codes_nk,  # np.ndarray [N, K] int8 in [-8, 7]
    wscale_f32,  # [N]
    act_u8_mk,  # [M, K] uint8
    act_scale_m,  # [M] float32
):
    """NumPy truth for HMX U8×I4 + zp sums epi (f16-round at end).

    ``y = (A_u8 @ W^T - 128 * sum_k(W)) * act_scale * wscale`` then cast f16.
    Matches DSP ``EpiKind.ZP_SCALE_F16`` over full i32[M][N].
    """
    import numpy as np

    W = np.asarray(codes_nk, dtype=np.float64)
    A = np.asarray(act_u8_mk, dtype=np.float64)
    sc_a = np.asarray(act_scale_m, dtype=np.float64).reshape(-1)
    sc_w = np.asarray(wscale_f32, dtype=np.float64).reshape(-1)
    raw = A @ W.T  # [M, N]
    sums = W.sum(axis=1) * 128.0  # [N]
    y = (raw - sums[None, :]) * sc_a[:, None] * sc_w[None, :]
    return y.astype(np.float32).astype(np.float16).astype(np.float32)


def host_unpack_ah_f16(ah_bytes: bytes, m: int, n: int):
    """Unpack f16 AH grid [mblock][ntile][64][32] → planar f32[M, N]."""
    import numpy as np
    from refft.visa import HMX_ACC_ROWS

    tile = WH_TILE
    n_tiles = n // tile
    mblocks = (m + HMX_ACC_ROWS - 1) // HMX_ACC_ROWS
    need = mblocks * n_tiles * HMX_ACC_ROWS * tile * 2
    if len(ah_bytes) < need:
        raise ValueError(f"AH f16 too small: {len(ah_bytes)} < {need}")
    u16 = np.frombuffer(ah_bytes[:need], dtype=np.uint16)
    grid = (
        u16.view(np.float16)
        .astype(np.float32)
        .reshape(mblocks, n_tiles, HMX_ACC_ROWS, tile)
    )
    out = np.zeros((m, n), dtype=np.float32)
    for mb in range(mblocks):
        r0 = mb * HMX_ACC_ROWS
        rows = min(HMX_ACC_ROWS, m - r0)
        for nt in range(n_tiles):
            c0 = nt * tile
            out[r0 : r0 + rows, c0 : c0 + tile] = grid[mb, nt, :rows, :]
    return out


def time_op(
    ctx,
    emit: Callable,
    iters: int = 10,
    warmup: int = 2,
    caps: int = None,
    reduce: str = "median",
) -> float:
    """``emit(b)`` builds the body between PROF_COMPUTE marks.

    Returns DSP PROF_COMPUTE microseconds. Default ``reduce='median'`` (robust
    to occasional short-cycle outliers on multi-worker programs); use
    ``reduce='min'`` for best-effort peak.
    """
    dsp_us, _ap_us = time_op_pair(
        ctx, emit, iters=iters, warmup=warmup, caps=caps, reduce=reduce
    )
    return dsp_us


def time_op_pair(
    ctx,
    emit: Callable,
    iters: int = 10,
    warmup: int = 2,
    caps: int = None,
    reduce: str = "median",
) -> tuple[float, float]:
    """Time one emit body; return ``(dsp_us, ap_wall_us)``.

    * **dsp_us**: median/min DSP ``PROF_COMPUTE`` qtimer (kernel body only).
    * **ap_wall_us**: median/min host ``perf_counter`` around ``ctx.run``
      (FastRPC RTT + DSP). Failures return ``(-1.0, -1.0)``.
    """
    import time as _time

    if caps is None:
        caps = visa.CAP_DMA_ASYNC | visa.CAP_HVX | visa.CAP_HMX | visa.CAP_WORKER_POOL
    ctr_slots = visa.PROF_KERNEL_END
    ctr_bytes = ctr_slots * visa.PROFILE_BYTES
    ctr_off = 0

    b = visa.ProgramBuilder(SCRATCH)
    b.profile_mark(visa.PROF_COMPUTE)
    emit(b)
    b.profile_mark(visa.PROFILE_WHOLE_PROGRAM)
    b.reserve_profile_slots(ctr_slots)
    b.set_profile_io_offset(ctr_off)
    b.require_caps(caps)
    b.halt()
    prog = b.finish()
    io = bytes(max(ctr_bytes + 64, 4096))

    dsp_samples: list[float] = []
    ap_samples: list[float] = []
    for i in range(warmup + iters):
        try:
            t0 = _time.perf_counter()
            out = ctx.run(prog, io)
            ap_us = (_time.perf_counter() - t0) * 1e6
            if isinstance(out, (list, tuple)):
                out = out[0]
        except Exception as e:
            if i == 0:
                print(f"  [time_op] run failed: {e}", flush=True)
            return -1.0, -1.0
        ctr = visa.parse_profile(out, ctr_off, ctr_slots)
        cyc = 0
        if len(ctr) > visa.PROF_COMPUTE:
            cyc = int(ctr[visa.PROF_COMPUTE].cycles)
        if cyc <= 0 and ctr:
            cyc = int(ctr[0].cycles)
        if i >= warmup:
            if cyc > 0:
                dsp_samples.append(cyc / QTIMER_HZ * 1e6)
            ap_samples.append(ap_us)
    if not ap_samples:
        return 0.0, 0.0
    dsp_samples.sort()
    ap_samples.sort()
    if reduce == "min":
        dsp_us = dsp_samples[0] if dsp_samples else 0.0
        ap_us = ap_samples[0]
    else:
        dsp_us = dsp_samples[len(dsp_samples) // 2] if dsp_samples else 0.0
        ap_us = ap_samples[len(ap_samples) // 2]
    return dsp_us, ap_us


def fmt_us(us: float) -> str:
    if us < 0:
        return "  FAIL"
    if us >= 1000:
        return f"{us / 1000:7.2f}ms"
    return f"{us:7.1f}us"


# Workload catalog used by estimate + benches.
def decode_linear_shapes():
    qw = Q_HEADS * HEAD_DIM
    kvw = KV_HEADS * HEAD_DIM
    return [
        ("q", HIDDEN, qw),
        ("k", HIDDEN, kvw),
        ("v", HIDDEN, kvw),
        ("o", qw, HIDDEN),
        ("gate", HIDDEN, INTERMEDIATE),
        ("up", HIDDEN, INTERMEDIATE),
        ("down", INTERMEDIATE, HIDDEN),
    ]


def prefill_linear_shapes(m: int):
    qw = Q_HEADS * HEAD_DIM
    kvw = KV_HEADS * HEAD_DIM
    return [
        (f"q_m{m}", m, HIDDEN, qw),
        (f"k_m{m}", m, HIDDEN, kvw),
        (f"v_m{m}", m, HIDDEN, kvw),
        (f"o_m{m}", m, qw, HIDDEN),
        (f"gate_m{m}", m, HIDDEN, INTERMEDIATE),
        (f"up_m{m}", m, HIDDEN, INTERMEDIATE),
        (f"down_m{m}", m, INTERMEDIATE, HIDDEN),
    ]
