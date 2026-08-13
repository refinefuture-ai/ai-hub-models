#!/usr/bin/env python3
# Copyright 2026 REFFT authors.
"""Bench LFM2.5 MoE expert paths — wall time is always **dsp(op)**.

Primary ranking metric::

    wall = dsp(op)   # PROF_COMPUTE on DSP only (not AP/RPC, not Python TCP)

Paths:

  * **OneToken** (``kFusedMoE``): HVX-EP / HVX-TP / HMX — **M=1 only**.
  * **Standard** (``kFusedMoE`` multi-token / outer entry): random hidden +
    router_logits||bias → **device** SelectTopk → Align → experts (T>1).
    T==1 uses OneToken EP monomorph (still device SelectTopk).

Production geometry::

    H=2048  I=1792  top_k=4  weight=WH-I8  act=f16→i8

**HVX-TP weight contract:** AP col-shard-packs ``w2`` for world=4.
HVX-EP / HMX use classic full-K strip ``w2``.

Variants: HVX-TP, HVX-EP, HMX

Linear dtypes (inside MoE)::

    gate/up/down Linear: act=u8(AH) × weight=i8(WH) → out=f32
    silu+mul on f32; quant mid f32→i8 for down; mix boundary f16

    PYTHONPATH=refft/native/hexagon/python/src:refft/native/hexagon/python \\
      python3 -m lfm2_5_8b_a1b.benches.moe_bench \\
        --host 10.10.0.151 --port 5601 \\
        --json reports/moe_bench.json --md reports/moe_bench.md
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_HERE = Path(__file__).resolve().parent
_PY = _HERE.parent.parent.parent  # .../python (package root for models.*)
sys.path[:0] = [str(_PY / "src"), str(_PY), str(_PY / "misc")]


# Prefer repo root when checked out as refft/.../python/...; fall back when
# staged under /tmp/... (push_151_public layout).
def _find_repo_root() -> Path:
    for p in _HERE.parents:
        if (p / "refft" / "native" / "hexagon").is_dir() and (p / "tasks").is_dir():
            return p
    # staged bench tree: write reports next to the python package
    return _PY.parent


_REPO_ROOT = _find_repo_root()
_REPORTS_DIR = _REPO_ROOT / "reports"


def _resolve_report_path(path_str: str) -> Path:
    """Relative report paths → repo-root; absolute paths unchanged."""
    p = Path(path_str)
    if p.is_absolute():
        return p
    if p.parts and p.parts[0] == "reports":
        return _REPO_ROOT / p
    return _REPORTS_DIR / p


from lfm2_5_8b_a1b.trace_labels import normalize_raw_event, unit_of  # noqa: E402

from lfm2_5_8b_a1b.benches.common import (  # noqa: E402
    CORE_HZ,
    I_MOE,
    KTOP,
    MOE_TP_COL_SHARD_WORLD,
    SCRATCH,
    H,
    connect,
    expert_bank_bytes,
    fake_expert_bank,
    fmt_us,
    profile_dsp_us,
    validate_moe_tp_down_geometry,
)
from lfm2_5_8b_a1b.benches.moe_phases import (  # noqa: E402
    LINEAR_DTYPE_CONTRACT,
    MOE_BOUNDARY_DTYPES,
    dma_gbps,
    fmt_gbps,
    format_linear_dtype_table,
    format_silu_quant_line,
    summarize_silu_quant,
    weight_dma_bytes,
)
from lfm2_5_8b_a1b.ops.moe import (  # noqa: E402
    emit_fused_one_token_moe,
    fused_moe_experts_topk_pack_bytes,
    fused_moe_router_in_bytes,
)
from refft import visa  # noqa: E402

# --- Geometry / dtype ------------------------------------------------------
DEFAULT_MS: tuple[int, ...] = (1,)
DTYPE_ACT = "f16→i8"
DTYPE_WEIGHT = "WH-I8"
DTYPE_MID = "f32→i8"
DTYPE_OUT = "f16"
# TRACE capacity for per-expert silu/quant/gemv bars (multi-rank).
_TRACE_CAP = 16384
_OPNAMES = {int(o): o.name.lower() for o in visa.Opcode}


def _gemv_specs(m: int) -> list[dict[str, Any]]:
    """GEMM shapes; Linear I/O dtypes are always u8×i8→f32 (see moe_phases)."""
    return [
        {
            "name": "gate",
            "M": m,
            "N": I_MOE,
            "K": H,
            "act_in": "u8(AH)",
            "weight": "i8(WH)",
            "out": "f32",
            "boundary_act": DTYPE_ACT,
        },
        {
            "name": "up",
            "M": m,
            "N": I_MOE,
            "K": H,
            "act_in": "u8(AH)",
            "weight": "i8(WH)",
            "out": "f32",
            "boundary_act": DTYPE_ACT,
        },
        {
            "name": "down",
            "M": m,
            "N": H,
            "K": I_MOE,
            "act_in": "u8(AH from mid f32→i8)",
            "weight": "i8(WH)",
            "out": "f32",
            "boundary_mid": DTYPE_MID,
            "mix_out": DTYPE_OUT,
        },
    ]


def _run_prog(
    host: str, port: int, weight: bytes, emit, io_bytes: int = 8 << 20, iters: int = 5
) -> dict[str, float]:
    """Run with PROF_COMPUTE; primary metric is dsp(op)."""
    empty = {
        "wall_us": -1.0,
        "dsp_op_us": -1.0,
        "ap_us": -1.0,
        "core_hz": -1.0,
    }
    dev, ctx = connect(
        host,
        port,
        weight_pages=[weight],
        io_bytes=io_bytes,
        native_bytes=16 << 20,
        cache_bytes=8 << 20,
    )
    ctr_slots = visa.PROF_KERNEL_END
    b = visa.ProgramBuilder(SCRATCH)
    b.profile_mark(visa.PROF_COMPUTE)
    try:
        emit(b)
    except Exception as e:
        print(f"  build fail: {e}", flush=True)
        try:
            dev.close()
        except Exception:
            pass
        return dict(empty)
    b.profile_mark(visa.PROFILE_WHOLE_PROGRAM)
    b.reserve_profile_slots(ctr_slots)
    b.set_profile_io_offset(0)
    b.require_caps(visa.CAP_DMA_ASYNC | visa.CAP_HVX | visa.CAP_HMX)
    b.halt()
    prog = b.finish()
    io = bytes(max(ctr_slots * visa.PROFILE_BYTES + 64, 4096))

    best_dsp: float | None = None
    best_ap: float | None = None
    best_phases: dict[str, float] | None = None
    core_hz = -1.0
    # Warmup + timed: for large M use fewer timed iters.
    for i in range(1 + iters):
        try:
            out = ctx.run(prog, io)
            if isinstance(out, (list, tuple)):
                out = out[0]
        except Exception as e:
            print(f"  run fail: {e}", flush=True)
            best_dsp = None
            best_ap = None
            break
        timing = getattr(ctx, "last_timing", None)
        if timing is not None and timing.has_dsp:
            dsp_us = float(timing.dsp_us)
            ap_us = float(timing.ap_us)
            hz = float(timing.core_hz) if timing.core_hz > 0 else -1.0
            phases = {
                "flush_us": float(timing.flush_us),
                "launch_us": float(timing.launch_us),
                "inv_us": float(timing.inv_us),
            }
        else:
            dsp_us, hz = profile_dsp_us(out, 0)
            ap_us = float(timing.ap_us) if timing is not None else -1.0
            phases = None
        if i >= 1:
            if dsp_us > 0 and (best_dsp is None or dsp_us < best_dsp):
                best_dsp = dsp_us
                core_hz = hz
            if ap_us > 0 and (best_ap is None or ap_us < best_ap):
                best_ap = ap_us
                best_phases = phases
    try:
        dev.free(ctx.id)
        dev.close()
    except Exception:
        pass

    dsp = float(best_dsp) if best_dsp is not None else -1.0
    ap = float(best_ap) if best_ap is not None else -1.0
    out_m: dict[str, float] = {
        "wall_us": dsp,  # primary comparison wall = dsp(op)
        "dsp_op_us": dsp,
        "ap_us": ap,
        "core_hz": float(core_hz),
    }
    if best_phases:
        out_m.update(best_phases)
    return out_m


def _seed_router_logits_bias(
    n_experts: int, preferred: Sequence[int] | None = None
) -> bytes:
    """ISA src1: f16 logits[E] || f32 bias[E] (device SelectTopk)."""
    e = int(n_experts)
    pref = list(preferred) if preferred is not None else list(range(min(KTOP, e)))
    logits = [0.0] * e
    for i, idx in enumerate(pref):
        if 0 <= int(idx) < e:
            logits[int(idx)] = 8.0 - 0.1 * float(i)
    bias_off = (e * 2 + 3) & ~3
    buf = bytearray(fused_moe_router_in_bytes(e))
    for i, v in enumerate(logits):
        struct.pack_into("<e", buf, i * 2, float(v))
    for i in range(e):
        struct.pack_into("<f", buf, bias_off + i * 4, 0.0)
    return bytes(buf)


def _seed_topk_ids_weights(
    num_tokens: int,
    n_experts: int,
    top_k: int = KTOP,
    preferred: Sequence[int] | None = None,
) -> bytes:
    """Standard experts pack: u32 ids[T*K] || f32 weights[T*K] (fixed ids)."""
    T = int(num_tokens)
    K = int(top_k)
    E = int(n_experts)
    pref = list(preferred) if preferred is not None else list(range(min(K, E)))
    while len(pref) < K:
        pref.append(pref[-1] % E if pref else 0)
    pref = [int(x) % E for x in pref[:K]]
    flat = T * K
    buf = bytearray(fused_moe_experts_topk_pack_bytes(T, K))
    w = 1.0 / float(K)
    for t in range(T):
        rot = [(pref[i] + t) % E for i in range(K)]
        for k, eid in enumerate(rot):
            struct.pack_into("<I", buf, (t * K + k) * 4, int(eid))
        for k in range(K):
            struct.pack_into("<f", buf, flat * 4 + (t * K + k) * 4, w)
    return bytes(buf)


def _rand_hidden_f16(num_tokens: int, hidden: int = H, *, seed: int = 1) -> bytes:
    """Random f16[T*H] activations (finite, modest range for quant→i8)."""
    import numpy as np

    rng = np.random.RandomState(int(seed))
    # N(0, 0.5) clipped — matches typical RMS-norm-ish pre-FFN scale.
    x = rng.randn(int(num_tokens) * int(hidden)).astype(np.float32)
    x = np.clip(x * 0.5, -8.0, 8.0).astype(np.float16)
    return np.ascontiguousarray(x).tobytes()


def _rand_fused_moe_router_pack(
    num_tokens: int,
    n_experts: int,
    *,
    seed: int = 7,
    bias_scale: float = 0.05,
) -> bytes:
    """ISA src1 for ``kFusedMoE``: f16 logits[T*E] || f32 bias[E].

    Device runs SelectTopk (sigmoid + bias). AP must **not** pre-select topk.
    """
    import numpy as np

    T = int(num_tokens)
    E = int(n_experts)
    need = fused_moe_router_in_bytes(E, T)
    rng = np.random.RandomState(int(seed))
    logits = rng.randn(T, E).astype(np.float32) * 1.5
    bias = rng.randn(E).astype(np.float32) * float(bias_scale)
    bias_off = (T * E * 2 + 3) & ~3
    buf = bytearray(need)
    buf[0 : T * E * 2] = np.ascontiguousarray(logits.astype(np.float16)).tobytes()
    buf[bias_off : bias_off + E * 4] = np.ascontiguousarray(bias).tobytes()
    return bytes(buf)


def capture_silu_quant_phases(
    host: str,
    port: int,
    *,
    m: int,
    parallel: str,
    engine: str,
    n_experts_bank: int = 4,
    wall_us: float | None = None,
) -> dict[str, Any]:
    """One TRACE run: silu+mul+quant mid (and related) phase times.

    FusedOneTokenMoE: M must be 1 (EP/TP/HMX).
    """
    eng = str(engine).lower().strip()
    pl = str(parallel).lower().strip()
    if m != 1:
        return {"error": f"FusedOneTokenMoE requires M=1 (got {m})"}
    if eng == "hmx":
        pl = "serial"
    n_bank = max(n_experts_bank, KTOP)
    stride = expert_bank_bytes(H, I_MOE)
    tp_pack = eng == "hvx" and pl == "tp"
    bank = b"".join(
        fake_expert_bank(
            H,
            I_MOE,
            seed=e + 1,
            down_tp_world=MOE_TP_COL_SHARD_WORLD if tp_pack else None,
        )
        for e in range(n_bank)
    )
    router_bytes = _seed_router_logits_bias(n_bank)
    router_off = 0
    router_pad = (128 - (len(router_bytes) % 128)) % 128
    trace_off = (router_off + len(router_bytes) + router_pad + 127) & ~127
    io_need = trace_off + _TRACE_CAP * visa.TRACE_BYTES + 256
    io_size = max(io_need, 8 << 20)
    row_b = H * 2

    dev, ctx = connect(
        host,
        port,
        weight_pages=[bank],
        io_bytes=io_size,
        native_bytes=16 << 20,
        cache_bytes=8 << 20,
    )
    b = visa.ProgramBuilder(SCRATCH)
    b.reserve_trace(trace_off, _TRACE_CAP)
    act = b.frame.alloc_bytes(m * row_b, "act")
    mix = b.frame.alloc_bytes(m * row_b, "mix")
    router_scr = b.frame.alloc_bytes(len(router_bytes), "router_in")
    b.dma_async(9, router_scr, visa.io_ref(0, router_off, len(router_bytes)))
    b.dma_wait(9)
    if eng == "hmx":
        emit_fused_one_token_moe(
            b,
            mix,
            act,
            router_scr,
            hidden_size=H,
            intermediate_size=I_MOE,
            top_k=KTOP,
            num_experts=n_bank,
            weight_page=0,
            expert0_base=0,
            expert_stride=stride,
            parallel="serial",
            engine="hmx",
        )
    else:
        a0 = act.slice(0, row_b)
        o0 = mix.slice(0, row_b)
        emit_fused_one_token_moe(
            b,
            o0,
            a0,
            router_scr,
            hidden_size=H,
            intermediate_size=I_MOE,
            top_k=KTOP,
            num_experts=n_bank,
            weight_page=0,
            expert0_base=0,
            expert_stride=stride,
            parallel=pl,
            engine=eng,
        )
    b.require_caps(visa.CAP_DMA_ASYNC | visa.CAP_HVX | visa.CAP_HMX)
    b.halt()
    prog = b.finish()
    io_img = bytearray(io_size)
    io_img[router_off : router_off + len(router_bytes)] = router_bytes

    try:
        # warmup + measure
        for i in range(2):
            out = ctx.run(prog, bytes(io_img))
            if isinstance(out, (list, tuple)):
                out = out[0]
            if i == 1:
                io_out = out
        events_raw = visa.parse_trace(io_out, trace_off, _TRACE_CAP)
        work = [e for e in events_raw if unit_of(e.lane) < 0xF0 and e.start != 0]
        t0 = min((e.start for e in work), default=0)
        rows: list[dict] = []
        for e in events_raw:
            row = normalize_raw_event(
                e.lane,
                e.label,
                e.start,
                e.dur,
                t0=t0,
                core_hz=float(CORE_HZ),
                opcode_names=_OPNAMES,
            )
            if row is not None:
                rows.append(row)
        summary = summarize_silu_quant(rows, wall_us=wall_us)
        summary["trace_events"] = len(rows)
        summary["M_trace"] = m
        return summary
    except Exception as ex:
        return {"error": str(ex)}
    finally:
        try:
            dev.free(ctx.id)
            dev.close()
        except Exception:
            pass


def bench_topk(
    host: str,
    port: int,
    iters: int,
    *,
    m: int,
    parallel: str,
    engine: str,
    n_experts_bank: int = 4,
    trace_phases: bool = True,
) -> dict[str, Any]:
    """OneToken product path (``kFusedMoE``): M=1 only."""
    if m != 1:
        raise ValueError(f"FusedOneTokenMoE requires M=1 (got {m}); use bench_standard")
    pl = str(parallel).lower().strip()
    eng = str(engine).lower().strip()
    if eng == "hmx":
        pl = "serial"
    n_bank = max(n_experts_bank, KTOP)
    stride = expert_bank_bytes(H, I_MOE)
    # HVX-TP only: AP col-shard pack.
    tp_pack = eng == "hvx" and pl == "tp"
    if tp_pack:
        validate_moe_tp_down_geometry(H, I_MOE, stride, MOE_TP_COL_SHARD_WORLD)
    bank = b"".join(
        fake_expert_bank(
            H,
            I_MOE,
            seed=e + 1,
            down_tp_world=MOE_TP_COL_SHARD_WORLD if tp_pack else None,
        )
        for e in range(n_bank)
    )
    row_b = H * 2  # f16[H]

    def emit(b):
        act = b.frame.alloc_bytes(m * row_b, "act")
        mix = b.frame.alloc_bytes(m * row_b, "mix")
        router = b.frame.alloc_bytes(fused_moe_router_in_bytes(n_bank), "router_in")
        emit_fused_one_token_moe(
            b,
            mix,
            act,
            router,
            hidden_size=H,
            intermediate_size=I_MOE,
            top_k=KTOP,
            num_experts=n_bank,
            weight_page=0,
            expert0_base=0,
            expert_stride=stride,
            parallel=("serial" if eng == "hmx" else pl),
            engine=eng,
        )

    timed = iters
    io_b = max(8 << 20, m * row_b * 4 + (1 << 20))
    metrics = _run_prog(host, port, bank, emit, io_bytes=io_b, iters=timed)
    wall = float(metrics.get("dsp_op_us", -1.0))
    per_tok = (wall / m) if wall > 0 else -1.0
    if eng == "hmx":
        impl = "HMX"
        batch_mode = "deepk_m1"
    else:
        impl = f"{eng.upper()}-{pl.upper()}"
        batch_mode = "M1"

    phases: dict[str, Any] = {}
    if trace_phases:
        phases = capture_silu_quant_phases(
            host,
            port,
            m=1,
            parallel=pl,
            engine=eng,
            n_experts_bank=n_bank,
            wall_us=wall,
        )

    # Weight-code DDR→VTCM estimate (gate+up+down i8); bandwidth vs wall.
    dma = weight_dma_bytes(
        m=m,
        engine=eng,
        parallel=pl if eng == "hvx" else "serial",
        top_k=KTOP,
        hidden=H,
        intermediate=I_MOE,
        world=MOE_TP_COL_SHARD_WORLD,
    )
    w_bytes = int(dma["weight_dma_bytes_aggregate"])
    w_gbps = dma_gbps(w_bytes, wall) if wall > 0 else -1.0
    # Crit-path rank bandwidth (lower for multi-rank concurrent).
    w_gbps_crit = (
        dma_gbps(int(dma["weight_dma_bytes_crit"]), wall) if wall > 0 else -1.0
    )

    return {
        "impl": impl,
        "path": "OneToken",
        "opcode": "kFusedMoE",
        "engine": eng,
        "parallel": pl if eng == "hvx" else "serial",
        "batch_mode": batch_mode,
        "M": m,
        "N_gate": I_MOE,
        "K_gate": H,
        "N_down": H,
        "K_down": I_MOE,
        "H": H,
        "I": I_MOE,
        "E_bank": n_bank,
        "top_k": KTOP,
        "dtype_act": DTYPE_ACT,
        "dtype_weight": DTYPE_WEIGHT,
        "dtype_mid": DTYPE_MID,
        "dtype_out": DTYPE_OUT,
        "moe_boundary_dtype": MOE_BOUNDARY_DTYPES,
        "linear_dtype": LINEAR_DTYPE_CONTRACT,
        # Explicit: TP bank has AP col-shard-packed down; EP/HMX do not.
        "down_weight_layout": (
            f"WH-I8-col_shard_packed_w{MOE_TP_COL_SHARD_WORLD}"
            if tp_pack
            else "WH-I8-full_K_strip"
        ),
        "gemv": _gemv_specs(m),
        "wall_us": wall,  # total dsp(op) over M tokens
        "wall_per_token_us": per_tok,
        "dsp_op_us": wall,
        "dsp_op_per_token_us": per_tok,
        "ap_us": float(metrics.get("ap_us", -1.0)),
        "core_hz": float(metrics.get("core_hz", -1.0)),
        "flush_us": float(metrics.get("flush_us", -1.0)),
        "launch_us": float(metrics.get("launch_us", -1.0)),
        "inv_us": float(metrics.get("inv_us", -1.0)),
        "weight_dma_bytes": w_bytes,
        "weight_dma_bytes_crit": int(dma["weight_dma_bytes_crit"]),
        "weight_dma_gbps": w_gbps,  # aggregate codes / wall
        "weight_dma_gbps_crit": w_gbps_crit,  # crit-path rank codes / wall
        "weight_dma_note": dma["note"],
        "phases": phases,
    }


def bench_standard(
    host: str, port: int, iters: int, *, m: int, n_experts_bank: int = 4, seed: int = 42
) -> dict[str, Any]:
    """Standard FusedMoE: random hidden + router_logits, **device** SelectTopk.

    Opcode ``kFusedMoE`` outer entry (same bag as OneToken):
      * f16 ``hidden_states[T, H]`` (random)
      * f16 ``router_logits[T, E]`` || f32 ``expert_bias[E]`` (random)
      * device: SelectTopk → (T>1 Align) → HVX experts

    AP does **not** precompute topk_ids. ``kFusedMoEExperts`` is apply-only.
    """
    if m < 1:
        raise ValueError(f"Standard path requires M>=1 (got {m})")
    n_bank = max(n_experts_bank, KTOP)
    stride = expert_bank_bytes(H, I_MOE)
    bank = b"".join(
        fake_expert_bank(H, I_MOE, seed=e + 1 + int(seed), down_tp_world=None)
        for e in range(n_bank)
    )
    row_b = H * 2
    act_bytes = _rand_hidden_f16(m, H, seed=int(seed) + 11)
    router_bytes = _rand_fused_moe_router_pack(m, n_bank, seed=int(seed) + 3)
    # IO: [router pack | pad | act_f16]
    router_off = 0
    router_pad = (128 - (len(router_bytes) % 128)) % 128
    act_off = router_off + len(router_bytes) + router_pad
    act_pad = (128 - (len(act_bytes) % 128)) % 128

    def emit(b):
        act = b.frame.alloc_bytes(m * row_b, "act")
        mix = b.frame.alloc_bytes(m * row_b, "mix")
        router = b.frame.alloc_bytes(len(router_bytes), "router_in")
        b.dma_async(8, router, visa.io_ref(0, router_off, len(router_bytes)))
        b.dma_async(9, act, visa.io_ref(0, act_off, len(act_bytes)))
        b.dma_wait(8)
        b.dma_wait(9)
        # T>1 → device Standard (SelectTopk+Align+experts); T==1 → OneToken EP
        # (still device SelectTopk). parallel/engine only matter for T==1.
        emit_fused_one_token_moe(
            b,
            mix,
            act,
            router,
            hidden_size=H,
            intermediate_size=I_MOE,
            top_k=KTOP,
            num_experts=n_bank,
            weight_page=0,
            expert0_base=0,
            expert_stride=stride,
            parallel="ep",
            engine="hvx",
            norm_topk_prob=True,
            num_tokens=m,
        )

    # Act+router in IO; M=128 → ~0.5MiB act; keep headroom for profile.
    io_need = act_off + len(act_bytes) + act_pad + (1 << 20)
    io_size = max(16 << 20, io_need)
    # Frame: act+mix+router (~2*M*H*2 + router); M=128 ≈ 1MiB, SCRATCH=8MiB.
    dev, ctx = connect(
        host,
        port,
        weight_pages=[bank],
        io_bytes=io_size,
        native_bytes=16 << 20,
        cache_bytes=8 << 20,
    )
    b = visa.ProgramBuilder(SCRATCH)
    b.profile_mark(visa.PROF_COMPUTE)
    try:
        emit(b)
    except Exception as e:
        print(f"  build fail: {e}", flush=True)
        try:
            dev.close()
        except Exception:
            pass
        return {
            "impl": "STANDARD",
            "path": "Standard",
            "opcode": "kFusedMoE",
            "M": m,
            "error": str(e),
            "dsp_op_us": -1.0,
            "dsp_op_per_token_us": -1.0,
            "ap_us": -1.0,
            "wall_us": -1.0,
            "wall_per_token_us": -1.0,
            "phases": {},
        }
    b.profile_mark(visa.PROFILE_WHOLE_PROGRAM)
    ctr_slots = visa.PROF_KERNEL_END
    b.reserve_profile_slots(ctr_slots)
    b.set_profile_io_offset(0)
    b.require_caps(visa.CAP_DMA_ASYNC | visa.CAP_HVX | visa.CAP_HMX)
    b.halt()
    prog = b.finish()
    io_img = bytearray(io_size)
    io_img[router_off : router_off + len(router_bytes)] = router_bytes
    io_img[act_off : act_off + len(act_bytes)] = act_bytes

    best_dsp: float | None = None
    best_ap: float | None = None
    core_hz = -1.0
    for i in range(1 + iters):
        try:
            out = ctx.run(prog, bytes(io_img))
            if isinstance(out, (list, tuple)):
                out = out[0]
        except Exception as e:
            print(f"  run fail: {e}", flush=True)
            best_dsp = None
            break
        timing = getattr(ctx, "last_timing", None)
        if timing is not None and timing.has_dsp:
            dsp_us = float(timing.dsp_us)
            ap_us = float(timing.ap_us)
            hz = float(timing.core_hz) if timing.core_hz > 0 else -1.0
        else:
            dsp_us, hz = profile_dsp_us(out, 0)
            ap_us = float(timing.ap_us) if timing is not None else -1.0
        if i >= 1:
            if dsp_us > 0 and (best_dsp is None or dsp_us < best_dsp):
                best_dsp = dsp_us
                core_hz = hz
            if ap_us > 0 and (best_ap is None or ap_us < best_ap):
                best_ap = ap_us
    try:
        dev.free(ctx.id)
        dev.close()
    except Exception:
        pass

    wall = float(best_dsp) if best_dsp is not None else -1.0
    ap = float(best_ap) if best_ap is not None else -1.0
    per_tok = (wall / m) if wall > 0 else -1.0
    path_note = (
        "device_SelectTopk+Align+Experts" if m > 1 else "device_SelectTopk+OneTokenEP"
    )
    return {
        "impl": "STANDARD",
        "path": "Standard",
        "opcode": "kFusedMoE",
        "engine": "hvx_wh_i8",
        "parallel": "device_router",
        "batch_mode": path_note,
        "input": "rand_hidden+rand_router_logits",
        "seed": int(seed),
        "router_pack_bytes": len(router_bytes),
        "M": m,
        "N_gate": I_MOE,
        "K_gate": H,
        "N_down": H,
        "K_down": I_MOE,
        "H": H,
        "I": I_MOE,
        "E_bank": n_bank,
        "top_k": KTOP,
        "dtype_act": DTYPE_ACT,
        "dtype_weight": DTYPE_WEIGHT,
        "dtype_mid": DTYPE_MID,
        "dtype_out": DTYPE_OUT,
        "moe_boundary_dtype": MOE_BOUNDARY_DTYPES,
        "linear_dtype": LINEAR_DTYPE_CONTRACT,
        "down_weight_layout": "WH-I8-full_K_strip",
        "gemv": _gemv_specs(m),
        "wall_us": wall,
        "wall_per_token_us": per_tok,
        "dsp_op_us": wall,
        "dsp_op_per_token_us": per_tok,
        "ap_us": ap,
        "core_hz": float(core_hz),
        "weight_dma_bytes": -1,
        "weight_dma_gbps": -1.0,
        "phases": {},
        "note": "vLLM Standard: MoeAlignBlockSize + FusedExpertsKernel",
    }


def _fmt(us: float) -> str:
    return fmt_us(us) if us >= 0 else "n/a"


def _print_report(rows: list[dict[str, Any]], meta: dict[str, Any]) -> None:
    e_bank = int(meta.get("n_experts_bank", 0) or 0)
    n_hvx = int(meta.get("n_hvx_ranks", 4) or 4)
    print()
    print("=" * 100)
    print("MoE bench — wall = dsp(op)  [DSP PROF_COMPUTE only]")
    print("=" * 100)
    print(f"H={H} I={I_MOE}  W={DTYPE_WEIGHT}  act={DTYPE_ACT}")
    print(
        f"Activated experts (router top_k) = {KTOP}   "
        f"weight bank size (E_bank) = {e_bank}"
    )
    print(
        f"HVX hardware ranks used (nw) ≈ min({n_hvx}, top_k) for EP / "
        f"min({n_hvx}, threads) for TP"
    )
    print()
    print(format_linear_dtype_table())
    print()
    print("Parallelism (same top_k for every impl — not different expert counts):")
    print(
        f"  HVX-EP: expert-parallel — rank r owns experts "
        f"r, r+nw, …  (when top_k={KTOP} and nw={KTOP}: 1 full expert / rank)"
    )
    print("  HVX-TP: tensor-parallel — EVERY rank runs ALL top_k experts;")
    print("          each expert: gate/up RowParallel (shard N=I/nw),")
    print("          down ColumnParallel (shard K=I/nw),")
    print("          local acc += topk_weight[e] * down_partial;")
    print("          **one** AllReduce(acc) after all experts (not per-expert)")
    print(
        f"          **AP pre-repacks down w2** col-shard-packed "
        f"(world={MOE_TP_COL_SHARD_WORLD}); device validates stride/nw"
    )
    print("  HMX:    rank0 fused monomorph, full N/K; M=1 (FusedOneTokenMoE)")
    print()
    print("All paths: FusedOneTokenMoE / M=1 only.")
    print()
    print(f"GEMM per activated expert (× top_k={KTOP}):")
    print(f"  gate/up  M  N={I_MOE}  K={H}   act=u8(AH) × W=i8(WH) → f32")
    print(f"  down     M  N={H}  K={I_MOE}   act=u8(AH) × W=i8(WH) → f32")
    print()
    print(
        "DMA GB/s = aggregate WH-I8 code bytes (gate+up+down × top_k × "
        "M-factor) / wall; HMX M does not multiply weight traffic."
    )
    print()
    hdr = (
        f"{'impl':<12} {'M':>5} {'mode':<14} "
        f"{'wall=dsp(op)':>14} {'wall/M':>12} {'ap(rpc)':>10} "
        f"{'vs M=1':>8} {'DMA GB/s':>10}"
    )
    print(hdr)
    print("-" * len(hdr))

    # Baseline: per-impl wall at M=1 for vs-M1 column.
    m1 = {
        r["impl"]: float(r["dsp_op_us"])
        for r in rows
        if r.get("M") == 1 and float(r.get("dsp_op_us", -1)) > 0
    }

    def sort_key(r: dict[str, Any]):
        return (int(r.get("M", 0)), float(r.get("dsp_op_us", 1e99)))

    for r in sorted(rows, key=sort_key):
        w = float(r.get("dsp_op_us", -1))
        if w <= 0:
            continue
        m = int(r["M"])
        pt = float(r.get("dsp_op_per_token_us", -1))
        ap = float(r.get("ap_us", -1))
        base = m1.get(r["impl"], -1.0)
        # Ideal serial scaling: wall(M) / (M * wall(1)); fused HMX should be <<1.
        scale = (w / (m * base)) if (base > 0 and m > 0) else float("nan")
        scale_s = f"{scale:.2f}x" if base > 0 else "n/a"
        gbps = float(r.get("weight_dma_gbps", -1.0))
        print(
            f"{r['impl']:<12} {m:5d} {r.get('batch_mode', ''):<14} "
            f"{_fmt(w):>14} {_fmt(pt):>12} {_fmt(ap):>10} {scale_s:>8} "
            f"{fmt_gbps(gbps):>10}"
        )
    print("-" * len(hdr))
    print("vs M=1 = wall(M) / (M × wall(M=1)); fused HMX should be << 1.00x.")
    print("DMA GB/s = weight i8 codes / wall (aggregate across ranks).")
    print("Ranking within each M: lower wall=dsp(op) is better.")
    print()
    print("silu+mul+quant (TRACE crit-path = max over HVX/HMX threads):")
    ph = (
        f"{'impl':<12} {'M':>5} {'silu':>10} {'quant_mid':>10} "
        f"{'silu+q':>10} {'% moe_run':>10} {'gate':>10} {'up':>10} {'down':>10}"
    )
    print(ph)
    print("-" * len(ph))
    for r in sorted(rows, key=sort_key):
        p = r.get("phases") or {}
        if p.get("error") or float(p.get("silu_mul_quant_us_crit", -1)) < 0:
            err = p.get("error", "no scopes")
            print(f"{r['impl']:<12} {int(r['M']):5d}  ({err})")
            continue
        pct = float(p.get("silu_mul_quant_pct_of_moe_run", -1))
        pct_s = f"{pct:.1f}%" if pct >= 0 else "n/a"
        print(
            f"{r['impl']:<12} {int(r['M']):5d} "
            f"{_fmt(float(p.get('silu_us_crit', -1))):>10} "
            f"{_fmt(float(p.get('quant_mid_us_crit', -1))):>10} "
            f"{_fmt(float(p.get('silu_mul_quant_us_crit', -1))):>10} "
            f"{pct_s:>10} "
            f"{_fmt(float(p.get('gemv_gate_us_crit', -1))):>10} "
            f"{_fmt(float(p.get('gemv_up_us_crit', -1))):>10} "
            f"{_fmt(float(p.get('gemv_down_us_crit', -1))):>10}"
        )
    print("-" * len(ph))
    print("  silu = silu(gate)*up (mul fused); quant_mid = mid f32→i8 (+pack).")
    print("  % = silu+quant crit / moe_run crit (else wall/token if no moe_run).")
    print("=" * 100)


def _md_report(rows: list[dict[str, Any]], meta: dict[str, Any]) -> str:
    e_bank = int(meta.get("n_experts_bank", 0) or 0)
    n_hvx = int(meta.get("n_hvx_ranks", 4) or 4)
    lines = [
        "# MoE expert bench report",
        "",
        "Primary wall: **`dsp(op)`** (DSP `PROF_COMPUTE`). AP/RPC is diagnostic only.",
        "",
        "## Expert activation (read this first)",
        "",
        "| quantity | value | meaning |",
        "|---|---:|---|",
        f"| **top_k (activated)** | **{KTOP}** | router selects this many experts **per token** |",
        f"| E_bank (weight page) | {e_bank} | how many expert weight packs are loaded (capacity) |",
        f"| HVX ranks (nw) | ≤{n_hvx} | EP: `nw=min(threads, top_k)`; TP: `nw=min(threads, 4)` |",
        "| model catalog E | from config | full model expert count (bench bank may be smaller) |",
        "",
        "**EP and TP both process the same `top_k` activated experts.** "
        "They do not activate different counts; only the *schedule* differs.",
        "",
        "### HVX-EP (expert-parallel)",
        "",
        f"- Rank `r` owns experts `r, r+nw, …` among the `top_k={KTOP}` ids.",
        "- When `top_k == nw == 4` (this default bench): **each of 4 HVX ranks runs "
        "exactly 1 full expert** (full I×H gate/up/down), then one final acc reduce.",
        "- Critical path ≈ **1 full expert MLP** + light reduce.",
        "",
        "### HMX fused (rank0)",
        "",
        "- Single rank; full N/K; M=1 FusedOneTokenMoE_HMX. No HMX-TP/EP.",
        "",
        "### HVX-TP (tensor-parallel)",
        "",
        f"- **Every rank runs all `top_k={KTOP}` experts**, in sequence.",
        "- Per expert: gate/up **RowParallelLinear** (shard N=I/nw), local silu/quant, "
        "down **ColumnParallelLinear** (shard K=I/nw), "
        "`acc += topk_weight[e] * down_partial` (local).",
        "- After the expert loop: **one** `AllReduce(acc)` on H "
        "(linear: same as per-expert AR then weighted sum).",
        f"- **AP must pre-repack down `w2`** into col-shard-packed WH-I8 for "
        f"`world={MOE_TP_COL_SHARD_WORLD}` (`repack_wh_i8_down_col_shard` / "
        f"`fake_expert_bank(down_tp_world=…)`). Device checks "
        f"`expert_stride == MoeExpertBankBytes` and `nw == {MOE_TP_COL_SHARD_WORLD}`.",
        "- Critical path ≈ **top_k × (1/nw of one expert)** + **1 H allreduce** "
        "+ light per-expert mid-scale max.",
        "",
        "### Why EP can still be faster than TP",
        "",
        "Ideal FLOPs on the critical path are similar when `top_k == nw` "
        "(EP: 1 full expert; TP: 4× quarter-expert).  "
        "Both use **one** `RunSpmdRanks` (pool only starts ranks). TP mid max and "
        "final H AR are in-body `SpmdAllReduce*`. Residual gap is shard/DMA shape "
        "and collective sync — not 8× pool re-join.  "
        "EP is *not* faster because it activates fewer experts.",
        "",
        "## Geometry / dtype",
        "",
        f"- H={H}, I={I_MOE}, **top_k={KTOP} (activated)**, E_bank={e_bank}",
        "- FusedOneTokenMoE only (M=1) for HVX-EP / HVX-TP / HMX",
        f"- host: `{meta.get('host', '')}`",
        "",
        "### MoE boundary I/O datatypes",
        "",
        "| tensor | dtype | shape | role |",
        "|---|---|---|---|",
        "| **act (Src0)** | **f16** | `[M, H]` | token hidden pre-quant |",
        f"| **router (Src1)** | **u32[top_k] \\| f32[top_k]** | "
        f"`{KTOP}*8` B | expert ids + top-k weights |",
        "| **expert bank** | **WH-I8 + f32 scales** | "
        "`w1\\|s1\\|w3\\|s3\\|w2\\|s2` / expert | gate/up/down weights |",
        "| **mix (Dst)** | **f16** | `[M, H]` | weighted residual delta |",
        "",
        "### Linear I/O datatypes (inside expert MLP)",
        "",
        "| linear | act in | weight | out |",
        "|---|---|---|---|",
        "| **gate** | **u8 AH** (from act f16→i8) | **WH-I8** + f32[I] scale | **f32[I]** |",
        "| **up** | **u8 AH** (same as gate) | **WH-I8** + f32[I] scale | **f32[I]** |",
        "| **down** | **u8 AH** (mid f32→i8) | **WH-I8** + f32[H] scale | **f32[H]** |",
        "",
        "mid: `silu(gate_f32)*up_f32 → mid_f32 → quant i8 → AH`.  "
        "Then `mix_acc_f32 += w * down_f32` → **narrow f16** to mix.  "
        "**Linear never sees f16.**",
        "",
        "## GEMM shapes (per **activated** expert × top_k)",
        "",
        "| name | M | N | K | act_in dtype | weight dtype | out dtype |",
        "|---|---:|---:|---:|---|---|---|",
    ]
    for g in _gemv_specs(1):
        lines.append(
            f"| {g['name']} | {g['M']} | {g['N']} | {g['K']} | "
            f"**{g['act_in']}** | **{g['weight']}** | **{g['out']}** |"
        )
    lines += [
        "",
        f"Total expert MLPs per token = **top_k = {KTOP}** "
        f"(EP schedules them across ranks; TP schedules each across ranks).",
        "",
        "### DMA bandwidth definition",
        "",
        "``DMA GB/s = aggregate WH-I8 code bytes / wall``.  "
        "Codes = gate+up+down = `3·H·I` per expert × top_k.  "
        "Multi-rank TP/EP: aggregate is full weight (shards cover all N/K).",
        "",
        "## Results (wall = dsp(op))",
        "",
        "| impl | M | mode | wall=dsp(op) | wall/M | ap(rpc) | "
        "wall(M)/(M·wall1) | DMA GB/s |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    m1 = {
        r["impl"]: float(r["dsp_op_us"])
        for r in rows
        if r.get("M") == 1 and float(r.get("dsp_op_us", -1)) > 0
    }
    for r in sorted(
        rows, key=lambda x: (int(x.get("M", 0)), float(x.get("dsp_op_us", 1e99)))
    ):
        w = float(r.get("dsp_op_us", -1))
        if w <= 0:
            continue
        m = int(r["M"])
        pt = float(r.get("dsp_op_per_token_us", -1))
        ap = float(r.get("ap_us", -1))
        base = m1.get(r["impl"], -1.0)
        scale = (w / (m * base)) if (base > 0 and m > 0) else float("nan")
        scale_s = f"{scale:.2f}x" if base > 0 else "n/a"
        gbps = float(r.get("weight_dma_gbps", -1.0))
        lines.append(
            f"| {r['impl']} | {m} | {r.get('batch_mode', '')} | "
            f"{_fmt(w)} | {_fmt(pt)} | {_fmt(ap)} | {scale_s} | "
            f"{fmt_gbps(gbps)} |"
        )
    lines += [
        "",
        "### Best wall=dsp(op) per M",
        "",
    ]
    for m in sorted({int(r["M"]) for r in rows}):
        cand = [
            r for r in rows if int(r["M"]) == m and float(r.get("dsp_op_us", -1)) > 0
        ]
        if not cand:
            continue
        best = min(cand, key=lambda r: float(r["dsp_op_us"]))
        lines.append(
            f"- **M={m}**: `{best['impl']}`  wall={_fmt(float(best['dsp_op_us']))}"
            f"  ({_fmt(float(best['dsp_op_per_token_us']))}/tok)"
        )
    lines += [
        "",
        "## silu+mul+quant (TRACE critical path)",
        "",
        "``moe silu`` = silu(gate)×up (mul fused); ``moe quant mid`` = mid f32→i8.",
        "crit = max over HVX/HMX threads of that phase's sum.",
        "",
        "| impl | M | silu us | quant_mid us | silu+quant us | % moe_run | "
        "gate us | up us | down us |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sorted(
        rows, key=lambda x: (int(x.get("M", 0)), float(x.get("dsp_op_us", 1e99)))
    ):
        p = r.get("phases") or {}
        if p.get("error") or float(p.get("silu_mul_quant_us_crit", -1)) < 0:
            lines.append(
                f"| {r['impl']} | {int(r['M'])} | — | — | — | "
                f"{p.get('error', 'n/a')} | — | — | — |"
            )
            continue
        pct = float(p.get("silu_mul_quant_pct_of_moe_run", -1))
        pct_s = f"{pct:.1f}%" if pct >= 0 else "n/a"
        lines.append(
            f"| {r['impl']} | {int(r['M'])} | "
            f"{_fmt(float(p.get('silu_us_crit', -1)))} | "
            f"{_fmt(float(p.get('quant_mid_us_crit', -1)))} | "
            f"{_fmt(float(p.get('silu_mul_quant_us_crit', -1)))} | "
            f"{pct_s} | "
            f"{_fmt(float(p.get('gemv_gate_us_crit', -1)))} | "
            f"{_fmt(float(p.get('gemv_up_us_crit', -1)))} | "
            f"{_fmt(float(p.get('gemv_down_us_crit', -1)))} |"
        )
    lines.append("")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="47.95.169.117")
    ap.add_argument("--port", type=int, default=5599)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument(
        "--ms",
        default="1",
        help="token batch M list for OneToken (must be 1) and "
        "Standard (M>=1), e.g. 1,2,4",
    )
    ap.add_argument("--n-experts-bank", type=int, default=4)
    ap.add_argument(
        "--only", default="", help="comma: hvx-tp,hvx-ep,hmx,standard (default all)"
    )
    ap.add_argument("--json", default="reports/moe_bench.json")
    ap.add_argument("--md", default="reports/moe_bench.md")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument(
        "--no-trace-phases",
        action="store_true",
        help="skip TRACE silu+mul+quant phase capture",
    )
    a = ap.parse_args(argv)

    Ms = tuple(int(x) for x in a.ms.split(",") if x.strip())
    if not Ms:
        Ms = DEFAULT_MS

    all_onetoken: list[tuple[str, str, str]] = [
        ("hvx-tp", "hvx", "tp"),
        ("hvx-ep", "hvx", "ep"),
        ("hmx", "hmx", "serial"),
    ]
    only = {x.strip().lower() for x in a.only.split(",") if x.strip()}
    if not only:
        variants = list(all_onetoken)
        do_standard = True
    else:
        variants = [v for v in all_onetoken if v[0] in only]
        do_standard = bool(only & {"standard", "std"})

    do_trace = not bool(a.no_trace_phases)
    print(
        f"[moe_bench] wall=dsp(op)  H={H} I={I_MOE}  "
        f"activated_top_k={KTOP}  E_bank={a.n_experts_bank}  "
        f"M={list(Ms)}  W={DTYPE_WEIGHT}  host={a.host}:{a.port}  "
        f"trace_phases={do_trace}  "
        f"paths=OneToken({len(variants)})+Standard({do_standard})",
        flush=True,
    )
    print(format_linear_dtype_table(), flush=True)

    if a.smoke:
        b = visa.ProgramBuilder(SCRATCH)
        act = b.frame.alloc_bytes(H * 2, "a1")
        mix = b.frame.alloc_bytes(H * 2, "x1")
        router = b.frame.alloc_bytes(fused_moe_router_in_bytes(4), "r")
        emit_fused_one_token_moe(
            b,
            mix,
            act,
            router,
            hidden_size=H,
            intermediate_size=I_MOE,
            top_k=KTOP,
            num_experts=4,
            weight_page=0,
            expert0_base=0,
            expert_stride=expert_bank_bytes(),
            parallel="tp",
            engine="hvx",
        )
        b.halt()
        print(f"[moe_bench] smoke OK prog={len(b.finish())}B (OneToken)", flush=True)
        return 0

    rows: list[dict[str, Any]] = []
    # --- OneToken product path (M=1 only) ---
    Ms_one = tuple(m for m in Ms if m == 1)
    for m in Ms_one:
        for key, engine, parallel in variants:
            label = f"{key.upper()} M={m} [OneToken]"
            print(f"[moe_bench] {label} …", flush=True)
            try:
                row = bench_topk(
                    a.host,
                    a.port,
                    a.iters,
                    m=m,
                    parallel=parallel,
                    engine=engine,
                    n_experts_bank=a.n_experts_bank,
                    trace_phases=do_trace,
                )
            except Exception as e:
                print(f"  FAIL: {e}", flush=True)
                continue
            rows.append(row)
            print(
                f"  wall=dsp(op)={_fmt(float(row['dsp_op_us']))}  "
                f"wall/M={_fmt(float(row['dsp_op_per_token_us']))}  "
                f"ap={_fmt(float(row['ap_us']))}",
                flush=True,
            )
            if do_trace and row.get("phases"):
                print(f"  {format_silu_quant_line(row['phases'])}", flush=True)

    # --- Standard path (Align + FusedExpertsKernel), multi-token OK ---
    if do_standard:
        for m in Ms:
            if m < 1:
                continue
            label = f"STANDARD M={m} [Align+Experts]"
            print(f"[moe_bench] {label} …", flush=True)
            try:
                row = bench_standard(
                    a.host, a.port, a.iters, m=m, n_experts_bank=a.n_experts_bank
                )
            except Exception as e:
                print(f"  FAIL: {e}", flush=True)
                continue
            rows.append(row)
            if row.get("error"):
                print(f"  FAIL: {row['error']}", flush=True)
            else:
                print(
                    f"  wall=dsp(op)={_fmt(float(row['dsp_op_us']))}  "
                    f"wall/M={_fmt(float(row['dsp_op_per_token_us']))}  "
                    f"ap={_fmt(float(row['ap_us']))}",
                    flush=True,
                )

    meta = {
        "wall_metric": "dsp(op)",
        "wall_definition": (
            "PROF_COMPUTE on DSP; OneToken (kFusedMoE M=1) + "
            "Standard (kFusedMoE M>1 device SelectTopk+Align+FusedExpertsKernel)"
        ),
        "host": f"{a.host}:{a.port}",
        "iters": a.iters,
        "Ms": list(Ms),
        "H": H,
        "I": I_MOE,
        "top_k": KTOP,
        "top_k_meaning": "activated experts per token (router)",
        "n_experts_bank": int(a.n_experts_bank),
        "n_experts_bank_meaning": "expert weight packs in the bank page",
        "n_hvx_ranks": 4,
        "parallel_note": (
            "OneToken: HVX EP/TP/HMX M=1; "
            "Standard: serial FusedExpertsKernel after per-expert pad align"
        ),
        "dtype_act": DTYPE_ACT,
        "dtype_weight": DTYPE_WEIGHT,
        "moe_boundary_dtype": MOE_BOUNDARY_DTYPES,
        "linear_dtype": LINEAR_DTYPE_CONTRACT,
        "dma_bandwidth_def": (
            "weight_dma_gbps = aggregate WH-I8 gate+up+down code bytes / dsp(op) wall"
        ),
        "trace_phases": do_trace,
        "paths": ["OneToken", "Standard"],
    }
    _print_report(rows, meta)
    payload = {"meta": meta, "results": rows}
    if a.json:
        out = _resolve_report_path(a.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"[moe_bench] wrote {out}", flush=True)
    if a.md:
        md = _resolve_report_path(a.md)
        md.parent.mkdir(parents=True, exist_ok=True)
        md.write_text(_md_report(rows, meta))
        print(f"[moe_bench] wrote {md}", flush=True)

    return 0 if any(float(r.get("dsp_op_us", -1)) > 0 for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
