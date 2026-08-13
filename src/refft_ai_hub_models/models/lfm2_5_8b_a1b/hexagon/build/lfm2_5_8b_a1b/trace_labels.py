# Copyright 2026 REFFT authors.
"""Canonical TRACE label names — keep in step with isa/program.h + hex_dma.h.

Every capture script (trace_qwen3, trace_moe_timeline, …) and the sole HTML
renderer (plot_timeline.py) must use this table. Do not fork scope name maps.

Contract summary (see engine/htp/ir/common/trace_contract.h):
  * lane unit: HVX 0..3, HMX 8, DMA Even 16 / Odd 17, Config 0xFFFD
  * thread in lane high byte (TraceLane)
  * DMA label = dma_trace_id(src, seq) = (src<<13)|(seq&0x1FFF)
  * compute label = kScope* (0xF000+)
"""

from __future__ import annotations

# Units (low 8 bits of lane)
LANE_HMX = 8
LANE_DMA_EVEN = 16
LANE_DMA_ODD = 17
LANE_CFG = 0xFFFD
LANE_VERDICT = 0xFFFE
LANE_ARMED = 0xFFFF

SCOPE_ACCUM = 0x0800
SCOPE_FIRST = 0xF000

# isa/program.h kScope*
SCOPES: dict[int, str] = {
    0xF000: "deepk run",
    0xF001: "deepk open wave",
    0xF002: "weight wait",
    0xF003: "mma pair",
    0xF004: "acc drain",
    0xF005: "ah stage",
    0xF010: "sdpa dequant K",
    0xF011: "sdpa dequant V",
    0xF012: "sdpa q.k",
    0xF013: "sdpa softmax",
    0xF014: "sdpa p.v",
    0xF015: "sdpa out",
    0xF016: "sdpa head",
    0xF017: "sdpa kv loop",
    0xF018: "sdpa deq K row",
    0xF019: "sdpa deq V row",
    0xF01A: "sdpa online",
    0xF030: "moe run",
    0xF031: "moe quant act",
    0xF032: "moe pack AH",
    0xF033: "moe gemv gate",
    0xF034: "moe gemv up",
    0xF035: "moe silu",
    0xF036: "moe quant mid",
    0xF037: "moe gemv down",
    0xF038: "moe axpy",
    0xF039: "moe gemv DMA",
    0xF03A: "moe gemv MMA",
    0xF03B: "moe gemv epi",
    0xF040: "coll barrier",
    0xF041: "coll allreduce",
}

# hex_dma.h kDmaSrc*
DMA_SRC: dict[int, str] = {
    0: "dma q0",
    1: "dma q1",
    2: "dma q2",
    3: "dma q3",
    4: "dma q4",
    5: "weight dma",
    6: "ah stage dma",
    7: "inline dma",
}

# isa/program.h kCfg*
CFG_KEYS: dict[int, str] = {
    1: "slots",
    2: "strips",
    3: "ranks",
    4: "tile_kernel",
    5: "desc_bytes",
    6: "qtimer_ticks",
    0xFF: "SENTINEL(want 12648430)",
}


def unit_of(lane: int) -> int:
    return int(lane) & 0xFF


def thread_of(lane: int, explicit: int | None = None) -> int:
    if explicit is not None:
        return int(explicit)
    thr = (int(lane) >> 8) & 0xFF
    u = unit_of(lane)
    # Legacy traces without thread bits: HVX unit was the thread.
    if thr == 0 and u < 4:
        return u
    return thr


def is_dma_unit(unit: int) -> bool:
    return unit in (LANE_DMA_EVEN, LANE_DMA_ODD)


def is_reserved_unit(unit: int) -> bool:
    return unit >= 0xF0


def dma_name(label: int) -> str:
    """Standard DMA transfer name: 'weight dma #N' / 'dma q0 #N' / …"""
    src, seq = (int(label) >> 13) & 7, int(label) & 0x1FFF
    return f"{DMA_SRC.get(src, f'dma q{src}')} #{seq}"


def scope_name(label: int) -> str | None:
    base = int(label) & ~SCOPE_ACCUM
    if base < SCOPE_FIRST:
        return None
    name = SCOPES.get(base)
    if name is None:
        name = f"scope[0x{base:04x}]"
    if int(label) & SCOPE_ACCUM:
        return name + " (sum)"
    return name


def event_op_name(
    label: int, lane: int, opcode_names: dict[int, str] | None = None
) -> str:
    """Human-readable op string for plot_timeline / JSON."""
    u = unit_of(lane)
    if is_dma_unit(u):
        return dma_name(label)
    sn = scope_name(label)
    if sn is not None:
        return sn
    if opcode_names is not None:
        if int(label) in opcode_names:
            return opcode_names[int(label)]
    return f"op[0x{int(label):04x}]"


def normalize_raw_event(
    lane: int,
    label: int,
    start: int,
    dur: int,
    *,
    t0: int = 0,
    core_hz: float = 1_420_000_000.0,
    opcode_names: dict[int, str] | None = None,
    drop_accum: bool = True,
    drop_reserved: bool = True,
) -> dict | None:
    """One plot_timeline-ready event dict, or None if dropped."""
    u = unit_of(lane)
    if drop_reserved and is_reserved_unit(u):
        return None
    if drop_accum and (int(label) & SCOPE_ACCUM):
        return None
    rel = int(start) - int(t0)
    return {
        "lane": u,
        "thread": thread_of(lane),
        "label": int(label),
        "op": event_op_name(label, lane, opcode_names),
        "start": rel,
        "dur": int(dur),
        "s_us": rel / core_hz * 1e6,
        "d_us": int(dur) / core_hz * 1e6,
    }
