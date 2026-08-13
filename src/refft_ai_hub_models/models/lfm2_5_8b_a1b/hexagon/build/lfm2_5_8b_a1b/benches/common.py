# Copyright 2026 REFFT authors.
"""Shared DSP timing helpers for LFM2.5 benches (mirrors qwen3.benches.common)."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_PY = _HERE.parent.parent.parent  # hexagon/python
_SRC = _PY / "src"
for p in (str(_SRC), str(_PY)):
    if p not in sys.path:
        sys.path.insert(0, p)

from refft.client import Device  # noqa: E402

from lfm2_5_8b_a1b.config import (  # noqa: E402
    HIDDEN,
    MOE_INTERMEDIATE,
    NUM_EXPERTS,
    TOP_K,
)
from refft import visa  # noqa: E402

# Re-export LFM geometry under short names used by benches.
H = HIDDEN
I_MOE = MOE_INTERMEDIATE
E = NUM_EXPERTS
KTOP = TOP_K

QTIMER_HZ = 19_200_000
# PROFILE_MARK / TRACE record PCYCLES, not qtimer. IQ-9075 CDSP nominal.
CORE_HZ = 1_420_000_000
SCRATCH = 8 << 20


def connect(
    host: str,
    port: int,
    weight_pages: Sequence[bytes] | None = None,
    io_bytes: int = 8 << 20,
    native_bytes: int = 16 << 20,
    cache_bytes: int = 8 << 20,
) -> tuple[Device, object]:
    """Legacy (Device, Context) path — prefer :func:`open_session`.

    ``Context.run(prog, io)`` re-sends the program image and full IO every
    call over the control plane. New benches/tests must use ResourceSession:
    pre-register program + map weight/IO pages once; runtime only
    ``page_write`` inputs + ``prog_run(prog_id)`` (RPC = descriptors).

    Defaults (native/cache/io = 16/8/8 MiB) must stay fixed for the life of a
    visa_server process: FastRPC sticky context rejects size changes on the
    next create_context (bench suites run several contexts in one session).
    """
    dev = Device(host, port)
    dev.runtime_config(native=native_bytes, cache=cache_bytes, io=io_bytes)
    pages = list(weight_pages) if weight_pages else [bytes(4096)]
    ctx = dev.create_context(weight_pages=pages, io_bytes=io_bytes, cache_bytes=0)
    return dev, ctx


def open_session(
    host: str,
    port: int,
    *,
    io_bytes: int = 16 << 20,
    native_bytes: int = 16 << 20,
    cache_bytes: int = 8 << 20,
) -> tuple[Device, object]:
    """Open Device + ResourceSession (preferred control plane).

    Caller owns pre-init (``alloc_page`` / ``page_write`` weights /
    ``prog_register``) and runtime (``page_write`` inputs / ``prog_run``).
    Never ship program or bulk tensors on the per-run RPC path.
    """
    from refft.client import Device as _Device  # local alias; already imported

    dev = _Device(host, port)
    dev.runtime_config(native=native_bytes, cache=cache_bytes, io=io_bytes)
    return dev, dev.session()


def fmt_us(us: float) -> str:
    if us < 0:
        return "n/a"
    if us >= 1000.0:
        return f"{us / 1000.0:.2f} ms"
    return f"{us:.1f} us"


def qtimer_ticks_to_us(ticks: int) -> float:
    """Convert true qtimer ticks (19.2 MHz) to microseconds."""
    return float(ticks) / QTIMER_HZ * 1e6


def pcycles_to_us(pcycles: int, core_hz: float = CORE_HZ) -> float:
    """Convert PCYCLES (PROFILE_MARK / TRACE) to microseconds."""
    if pcycles <= 0 or core_hz <= 0:
        return -1.0
    return float(pcycles) / float(core_hz) * 1e6


def cycles_to_us(cycles: int) -> float:
    """Deprecated alias: PROFILE slots are PCYCLES — use :func:`pcycles_to_us`.

    Kept so old call sites keep compiling; intentionally maps PCYCLES→us via
    CORE_HZ (not QTIMER_HZ). Dividing PCYCLES by 19.2 MHz inflates time ~74×.
    """
    return pcycles_to_us(cycles, CORE_HZ)


def profile_dsp_us(out: bytes, ctr_off: int = 0) -> tuple[float, float]:
    """Read PROF_COMPUTE DSP time from profile IO.

    PROFILE_MARK stores PCYCLES. Prefer calibrating core Hz from
    ``sum(regions) / (PROF_QTIMER_TICKS / 19.2e6)`` when ticks are present;
    else fall back to :data:`CORE_HZ`.

    Returns ``(dsp_us, core_hz)``; ``dsp_us < 0`` if no usable counter.
    """
    ctr = visa.parse_profile(out, ctr_off, visa.PROF_KERNEL_END)
    if not ctr:
        return -1.0, float(CORE_HZ)
    cyc = int(ctr[visa.PROF_COMPUTE].cycles) if len(ctr) > visa.PROF_COMPUTE else 0
    if cyc <= 0:
        cyc = int(ctr[0].cycles)
    if cyc <= 0:
        return -1.0, float(CORE_HZ)
    # Sum pcycle regions excluding the qtimer slot (mirrors bench_linear).
    total = sum(int(c.cycles) for i, c in enumerate(ctr) if i != visa.PROF_QTIMER_TICKS)
    ticks = (
        int(ctr[visa.PROF_QTIMER_TICKS].cycles)
        if len(ctr) > visa.PROF_QTIMER_TICKS
        else 0
    )
    if total > 0 and ticks > 0:
        hz = total / (ticks / float(QTIMER_HZ))
    else:
        hz = float(CORE_HZ)
    return pcycles_to_us(cyc, hz), hz


# Must match engine ``ir::kMoeTpColShardWorld`` (HVX TP down pack world).
MOE_TP_COL_SHARD_WORLD = 4


def expert_bank_bytes(h: int = H, i: int = I_MOE) -> int:
    """w1|s1|w3|s3|w2|s2 WH-I8 codes + f32 scales (layout-agnostic size)."""
    return i * h + i * 4 + i * h + i * 4 + h * i + h * 4


def split_contiguous(total: int, ranks: int, rank: int) -> tuple:
    """Host mirror of ``ir::SplitContiguous`` (remainder to low ranks)."""
    if ranks <= 0:
        ranks = 1
    if rank < 0 or rank >= ranks:
        return total, total
    base = total // ranks
    rem = total % ranks
    begin = rank * base + (rank if rank < rem else rem)
    end = begin + base + (1 if rank < rem else 0)
    return begin, end


def repack_wh_i8_down_col_shard(
    wh: bytes,
    n: int,
    k: int,
    world: int = MOE_TP_COL_SHARD_WORLD,
) -> bytes:
    """Repack classic WH-I8 down (full-K strip / N-tile) → TP col-shard packed.

    **Required on AP before HVX MoE TP** (``kFusedMoEExperts`` default path).
    Device column-parallel Gemv streams each rank's contiguous
    ``[N-tile × K_local]``; without this pack, partial-K slices are scattered
    across N and DMA issues once per N-tile.

    Layout (same total ``n*k`` bytes as classic)::

        for rank r in 0..world-1:          # SplitContiguous(K/32, world, r)
          for n_tile in 0..N/32-1:
            store classic[n_tile][kb_r:ke_r]   # (ke-kb)*1024 B

    @p world must equal runtime HVX nw (``MOE_TP_COL_SHARD_WORLD`` / 4).
    """
    import numpy as np

    tile = 32
    strip_tile = 1024
    if n <= 0 or k <= 0 or (n % tile) != 0 or (k % tile) != 0:
        raise ValueError(f"WH-I8 col-shard pack needs N,K % 32==0, got N={n} K={k}")
    if world <= 0:
        raise ValueError(f"world must be > 0 (got {world})")
    n_tiles, k_tiles = n // tile, k // tile
    need = n_tiles * k_tiles * strip_tile
    if len(wh) != need:
        raise ValueError(
            f"repack_wh_i8_down_col_shard: len={len(wh)} != N*K={need} (N={n} K={k})"
        )
    if k_tiles < world:
        raise ValueError(f"K-tiles={k_tiles} < world={world}: cannot col-shard pack")
    arr = np.frombuffer(wh, dtype=np.int8).reshape(n_tiles, k_tiles, strip_tile)
    parts: list = []
    for r in range(world):
        kb, ke = split_contiguous(k_tiles, world, r)
        if ke <= kb:
            raise ValueError(f"empty K-shard for rank {r} world={world}")
        # Contiguous on N for this rank's local K.
        parts.append(np.ascontiguousarray(arr[:, kb:ke, :]).tobytes())
    out = b"".join(parts)
    if len(out) != need:
        raise RuntimeError(f"col-shard pack size {len(out)} != classic {need}")
    return out


def validate_moe_tp_down_geometry(
    h: int,
    i: int,
    expert_stride: int,
    world: int = MOE_TP_COL_SHARD_WORLD,
) -> None:
    """Raise if AP bank contract does not match device TP checks."""
    if h <= 0 or i <= 0 or (h % 32) != 0 or (i % 32) != 0:
        raise ValueError(f"H={h} I={i} must be >0 and %32==0")
    need = expert_bank_bytes(h, i)
    if expert_stride != need:
        raise ValueError(f"expert_stride={expert_stride} != MoeExpertBankBytes={need}")
    if world != MOE_TP_COL_SHARD_WORLD:
        raise ValueError(
            f"TP down pack world={world} != MOE_TP_COL_SHARD_WORLD="
            f"{MOE_TP_COL_SHARD_WORLD}"
        )
    if (i // 32) < world:
        raise ValueError(f"I/32={i // 32} < world={world}")


def fake_expert_bank(
    h: int = H,
    i: int = I_MOE,
    seed: int = 1,
    *,
    down_tp_world: int | None = None,
) -> bytes:
    """Synthetic WH-I8 expert bank matching production ``pack_wh`` layout.

    Planes: ``w1[I,H] WH-I8 | s1 f32[I] | w3[I,H] | s3 | w2[H,I] | s2``.
    Same total bytes as planar u8+scale; codes are WH-I8 for MatvecWhI8.

    Args:
      down_tp_world: If set (use ``MOE_TP_COL_SHARD_WORLD`` for HVX-TP),
        **repack w2** on the AP into col-shard-packed layout for that world.
        **Mandatory for MoE TP bench / production TP path.** Leave ``None``
        for EP / HMX (classic full-K strip down).
    """
    import numpy as np

    from lfm2_5_8b_a1b.pack_wh import planar_u8_to_wh_i8

    parts: list = []
    for rows, cols, s in ((i, h, seed), (i, h, seed + 1), (h, i, seed + 2)):
        rng = np.random.RandomState(s)
        u8 = rng.randint(0, 256, size=(rows, cols), dtype=np.uint8)
        wh = planar_u8_to_wh_i8(u8)
        wh_b = wh.tobytes()
        # w2 is the third plane (rows=H, cols=I): TP needs col-shard pack.
        if down_tp_world is not None and rows == h and cols == i:
            wh_b = repack_wh_i8_down_col_shard(wh_b, n=h, k=i, world=int(down_tp_world))
        sc = np.full((rows,), 0.01, dtype=np.float32)
        parts.append(wh_b)
        parts.append(sc.tobytes())
    return b"".join(parts)


def fake_gate_wh(n: int, k: int) -> bytes:
    """Minimal WH-I4 dual page for gate (zeros + pattern)."""
    from refft.hexagon.ops.linear.layout import (
        epilogue_sideband_bytes,
        wh_pure_bytes,
    )

    pure = wh_pure_bytes(n, k)
    side = epilogue_sideband_bytes(n, m=0, per_row=False)
    blob = bytearray(pure + side)
    for i in range(0, pure, 13):
        blob[i] = (i * 17 + 11) & 0xFF
    return bytes(blob)
