# Copyright 2026 REFFT authors.
"""MoE TRACE phase helpers: silu+mul+quant and Linear dtype contract.

Used by ``moe_bench`` and ``trace_moe_timeline``. Scope names match
``misc/trace_labels.py`` (``moe silu``, ``moe quant mid``, …).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

# TRACE op names (trace_labels.SCOPES).
PHASE_MOE_RUN = "moe run"
PHASE_QUANT_ACT = "moe quant act"
PHASE_PACK_AH = "moe pack AH"
PHASE_GEMV_GATE = "moe gemv gate"
PHASE_GEMV_UP = "moe gemv up"
PHASE_SILU = "moe silu"  # silu(gate)*up (mul included)
PHASE_QUANT_MID = "moe quant mid"  # mid f32→i8 (+ broadcast/pack in path)
PHASE_GEMV_DOWN = "moe gemv down"
PHASE_AXPY = "moe axpy"
PHASE_GEMV_DMA = "moe gemv DMA"
PHASE_GEMV_MMA = "moe gemv MMA"
PHASE_GEMV_EPI = "moe gemv epi"

# ---------------------------------------------------------------------------
# MoE I/O datatype contract (boundary + every Linear + mid path)
# ---------------------------------------------------------------------------

# Opcode / program boundary tensors.
MOE_BOUNDARY_DTYPES: list[dict[str, str]] = [
    {
        "tensor": "act (Src0)",
        "dtype": "f16",
        "shape": "[M, H]  (HVX M=1 plane; HMX fused M∈{1,64,128})",
        "role": "token hidden (pre-quant)",
    },
    {
        "tensor": "router (Src1)",
        "dtype": "u32[top_k] | f32[top_k]",
        "shape": "8 * top_k bytes",
        "role": "expert ids + top-k weights",
    },
    {
        "tensor": "expert bank (weight page)",
        "dtype": "WH-I8 codes + f32 scales",
        "shape": "per expert: w1|s1|w3|s3|w2|s2",
        "role": "gate/up/down weights (DDR; DMA→VTCM)",
    },
    {
        "tensor": "mix (Dst)",
        "dtype": "f16",
        "shape": "[M, H]",
        "role": "weighted expert residual delta",
    },
]

# Linear I/O dtypes inside MoE expert MLP (HVX + HMX).
# Act is always quantized before Linear; Linear never sees f16.
LINEAR_DTYPE_CONTRACT: list[dict[str, str]] = [
    {
        "linear": "gate",
        "act_in": "u8 AH (from f16→i8 act + scale)",
        "weight": "WH-I8 + f32[N] scale",
        "out": "f32[I]",
        "out_features": "intermediate (I)",
        "in_features": "hidden (H)",
    },
    {
        "linear": "up",
        "act_in": "u8 AH (same act as gate)",
        "weight": "WH-I8 + f32[N] scale",
        "out": "f32[I]",
        "out_features": "intermediate (I)",
        "in_features": "hidden (H)",
    },
    {
        "linear": "down",
        "act_in": "u8 AH (from mid f32 silu*mul → i8 + scale)",
        "weight": "WH-I8 + f32[N] scale",
        "out": "f32[H]",
        "out_features": "hidden (H)",
        "in_features": "intermediate (I)",
    },
]


def format_linear_dtype_table() -> str:
    """Human-readable MoE I/O + Linear dtype contract for console/md."""
    lines = [
        "MoE I/O datatypes:",
        "  boundary:",
        "    act_f16     : f16[M,H]     (opcode Src0)",
        "    router      : u32[top_k] | f32[top_k]  (ids + weights)",
        "    expert bank : WH-I8 + f32 scales  (w1|s1|w3|s3|w2|s2 per expert)",
        "    mix_f16     : f16[M,H]     (opcode Dst residual delta)",
        "  Linear (inside expert; never f16):",
        "    gate : act=u8(AH) × weight=i8(WH) → out=f32[I]",
        "    up   : act=u8(AH) × weight=i8(WH) → out=f32[I]",
        "    down : act=u8(AH) × weight=i8(WH) → out=f32[H]",
        "  mid path:",
        "    silu(gate_f32)*up_f32 → mid_f32 → quant i8 → AH for down",
        "    mix_acc_f32 += topk_w * down_f32;  narrow → mix_f16",
    ]
    return "\n".join(lines)


def weight_codes_bytes_per_expert(hidden: int, intermediate: int) -> int:
    """i8 WH codes only (gate+up+down); scales are small DDR reads, not strip DMA."""
    # gate I×H + up I×H + down H×I
    return 3 * int(hidden) * int(intermediate)


def weight_dma_bytes(
    *,
    m: int,
    engine: str,
    parallel: str,
    top_k: int,
    hidden: int,
    intermediate: int,
    world: int = 4,
) -> dict[str, Any]:
    """Estimate weight-code DDR→VTCM bytes for one MoE op.

    HMX fused batch shares weights across M rows → bytes independent of M.
    HVX M>1 is serial M×M1 → bytes scale with M.
    TP/EP concurrent ranks: aggregate bytes = full top_k experts (shards cover
    full weight once); crit-path rank bytes = aggregate / world (EP: ≈1 expert).
    """
    per_exp = weight_codes_bytes_per_expert(hidden, intermediate)
    eng = str(engine).lower()
    pl = str(parallel).lower()
    tk = int(top_k)
    mm = max(1, int(m))
    nw = max(1, int(world))

    # Full activated weight codes (all top_k experts, full N×K).
    full_codes = tk * per_exp
    if eng == "hmx":
        # Fused batch: stream each expert once for the whole [M,*] plane.
        aggregate = full_codes
        crit = full_codes  # single HMX rank
        note = "hmx_fused: weights once per expert (shared across M)"
    else:
        # HVX: M serial tokens.
        if pl == "tp":
            # Every rank streams all top_k experts at 1/world of N or K.
            crit = mm * (full_codes // nw)
            aggregate = mm * full_codes
            note = f"hvx-tp: M serial × top_k; {nw}-way N/K shard"
        else:
            # EP: ranks partition experts; aggregate still all top_k.
            crit = mm * (per_exp * ((tk + nw - 1) // nw))  # ceil experts/rank
            aggregate = mm * full_codes
            note = f"hvx-ep: M serial; rank owns ~ceil(top_k/{nw}) experts"
    return {
        "weight_dma_bytes_aggregate": int(aggregate),
        "weight_dma_bytes_crit": int(crit),
        "weight_codes_per_expert": int(per_exp),
        "note": note,
    }


def dma_gbps(bytes_: int, wall_us: float) -> float:
    """Effective bandwidth GB/s = bytes / wall_s / 1e9."""
    if bytes_ <= 0 or wall_us <= 0:
        return -1.0
    return float(bytes_) / (float(wall_us) * 1e-6) / 1e9


def fmt_gbps(g: float) -> str:
    if g < 0:
        return "n/a"
    return f"{g:.1f} GB/s"


def _thread_key(ev: dict[str, Any]) -> int:
    thr = ev.get("thread")
    if thr is not None:
        return int(thr)
    return int(ev.get("lane", 0))


def sum_phase_by_thread(
    events: Iterable[dict[str, Any]], phase: str
) -> dict[int, float]:
    """Sum d_us of ``phase`` events per TRACE thread."""
    out: dict[int, float] = {}
    for e in events:
        if e.get("op") != phase:
            continue
        t = _thread_key(e)
        out[t] = out.get(t, 0.0) + float(e.get("d_us", 0.0))
    return out


def max_thread_sum(by_thr: dict[int, float]) -> float:
    return max(by_thr.values()) if by_thr else 0.0


def total_sum(by_thr: dict[int, float]) -> float:
    return float(sum(by_thr.values()))


def summarize_silu_quant(
    events: list[dict[str, Any]],
    *,
    wall_us: float | None = None,
) -> dict[str, Any]:
    """Critical-path (max-thread) and total work for silu+mul+quant mid.

    * ``moe silu`` already is silu(gate)*up (mul fused).
    * ``moe quant mid`` is mid f32→i8 (+ path broadcast/pack under that scope).

    Multi-rank: crit = max over threads of that thread's sum (approx wall share
    when ranks run concurrent); total = sum over all threads (total work).
    """
    silu_t = sum_phase_by_thread(events, PHASE_SILU)
    quant_t = sum_phase_by_thread(events, PHASE_QUANT_MID)
    act_t = sum_phase_by_thread(events, PHASE_QUANT_ACT)
    run_t = sum_phase_by_thread(events, PHASE_MOE_RUN)
    gate_t = sum_phase_by_thread(events, PHASE_GEMV_GATE)
    up_t = sum_phase_by_thread(events, PHASE_GEMV_UP)
    down_t = sum_phase_by_thread(events, PHASE_GEMV_DOWN)

    # Same-thread silu+quant for true critical path of the mid epilogue.
    threads = set(silu_t) | set(quant_t)
    silu_quant_by_thr = {t: silu_t.get(t, 0.0) + quant_t.get(t, 0.0) for t in threads}

    silu_crit = max_thread_sum(silu_t)
    quant_crit = max_thread_sum(quant_t)
    silu_quant_crit = max_thread_sum(silu_quant_by_thr)
    run_crit = max_thread_sum(run_t)
    denom = (
        run_crit
        if run_crit > 0
        else (float(wall_us) if wall_us and wall_us > 0 else 0.0)
    )

    def pct(x: float) -> float:
        return (100.0 * x / denom) if denom > 0 else -1.0

    return {
        "silu_us_crit": silu_crit,
        "quant_mid_us_crit": quant_crit,
        "silu_mul_quant_us_crit": silu_quant_crit,
        "silu_us_total": total_sum(silu_t),
        "quant_mid_us_total": total_sum(quant_t),
        "silu_mul_quant_us_total": total_sum(silu_quant_by_thr),
        "quant_act_us_crit": max_thread_sum(act_t),
        "moe_run_us_crit": run_crit,
        "gemv_gate_us_crit": max_thread_sum(gate_t),
        "gemv_up_us_crit": max_thread_sum(up_t),
        "gemv_down_us_crit": max_thread_sum(down_t),
        "silu_mul_quant_pct_of_moe_run": pct(silu_quant_crit),
        "silu_pct_of_moe_run": pct(silu_crit),
        "quant_mid_pct_of_moe_run": pct(quant_crit),
        "denom_us": denom,
        "denom_kind": "moe_run_crit"
        if run_crit > 0
        else ("wall_us" if wall_us and wall_us > 0 else "none"),
        "n_threads_silu": len(silu_t),
        "n_events_silu": sum(1 for e in events if e.get("op") == PHASE_SILU),
        "n_events_quant_mid": sum(1 for e in events if e.get("op") == PHASE_QUANT_MID),
    }


def format_silu_quant_line(s: dict[str, Any]) -> str:
    """One-line console summary."""
    sq = float(s.get("silu_mul_quant_us_crit", -1))
    silu = float(s.get("silu_us_crit", -1))
    q = float(s.get("quant_mid_us_crit", -1))
    pct = float(s.get("silu_mul_quant_pct_of_moe_run", -1))
    denom = float(s.get("denom_us", -1))
    kind = s.get("denom_kind", "?")
    if sq < 0:
        return "silu+mul+quant: n/a (no TRACE scopes)"
    pct_s = f"{pct:.1f}%" if pct >= 0 else "n/a"
    return (
        f"silu+mul+quant crit={sq:.1f} us "
        f"(silu={silu:.1f} + quant_mid={q:.1f})  "
        f"{pct_s} of {kind}={denom:.1f} us"
    )
