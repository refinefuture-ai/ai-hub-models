# Copyright 2026 REFFT authors.
"""GLM-4.6V-Flash text decoder on VISA (Qwen3-style TP / program construction).

Architecture (text path of HF ``Glm4vTextDecoderLayer``):

* **Host (Python)** — safetensors (W4DA16 PCQ dequant) → WH-I4 pack, bind
  paged programs, write prefill IO / zero KV (no schedule, no token loop,
  no host lm_head / argmax).
* **Server** — ``sess.generate``: ring page schedule (PagedPipeline) +
  prefill Run + auto-decode (HOST embed ReadPage, DSP lm_head token).
* **DSP (VISA)** — Tile-IR: input RMSNorm / QKV(+bias) HMX / partial RoPE /
  SDPA / o_proj / **post_self_attn RMSNorm** / residual / post_attn RMSNorm /
  gate_up·SiLU·down / **post_mlp RMSNorm** / residual / final RMSNorm /
  DSP lm_head+argmax.

Sandwich residual (GLM-4 vs Qwen3 pre-norm only)::

    x = x + post_self_attn_ln(attn(input_ln(x)))
    x = x + post_mlp_ln(mlp(post_attention_ln(x)))

Geometry: H=4096, hd=128, I=13696, GQA 32/2, partial_rotary=0.5 (rotary_dim=64).
Device default: **10.10.0.213** (never 151).

Example::

    from glm46v.modeling import create_model, Glm46vConfig
    m = create_model(device, quant_dir=..., layers=40)
    toks = m.generate(prompt_ids, max_new_tokens=16)  # server sess.generate
"""

from __future__ import annotations

import hashlib
import json
import math
import mmap
import os
import struct
import subprocess
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from refft.client import Access, Device, DeviceError, PageRole, ResourceSession

# Qwen3-local ops (VISA only — never visa_ops / refft.hexagon.ops).
from glm46v import ops
from glm46v.ops import (
    HMX_ACC_ROWS,
    MAX_LAUNCH_THREADS,
    ah_act_bytes,
    ah_band_bytes,
    deepk_tail_bytes,
    emit_linear_u8i4_mma,
    emit_quant_u8_ah,
    emit_residual_add,
    fused_ah_out_elems,
)
from glm46v.ops.linear.hmx_u8i4_deepk import (
    emit_linear_gate_up_u8i4_deepk,
    emit_linear_qkv_u8i4_deepk,
    emit_linear_u8i4_deepk_dualacc,
    prefill_linear_deepk_enabled,
)

# P1/P2 fused linear contracts (llama.cpp QKV / FFN pair family).
# Prefill and decode use **separate** Python emits so decode tuning cannot
# regress the validated prefill schedule (AGENTS: split ownership).
from glm46v.ops.linear.hmx_u8i4_mma import (
    emit_linear_gate_up_u8i4,
    emit_linear_gate_up_u8i4_decode,
    emit_linear_qkv_u8i4,
    emit_linear_qkv_u8i4_decode,
    emit_linear_u8i4_mma_decode,
)
from refft import visa

# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

WH_TILE = 32
WH_TILE_BYTES = 512

# ---------------------------------------------------------------------------
# Weight partition — PagedPipeline ring (NOT pin-all)
# ---------------------------------------------------------------------------
# GLM-4.6V H=4096 I=13696 ≈ 98 MiB/layer WH-I4; 40L + lm_head (~622 MiB)
# cannot pin-all into the FastRPC window. Pack weight pages by **capacity**
# (fill ≤ PAGE_LIMIT, target ≥ PAGE_SOFT_MIN) and run via resident_window
# ring — denser pages ⇒ fewer ring map/unmap RPCs.
# Python only packs/binds; prefill+decode loop lives in server sess.generate.
WEIGHT_PAGE_ALIGN_BYTES = 2 << 20  # 2 MiB


# Hard cap per weight page (≤ 1 GiB). Soft fill target ≥ 960 MiB when possible.
# Env override (MiB): REFFT_GLM46V_PAGE_LIMIT_MIB / REFFT_GLM46V_PAGE_SOFT_MIN_MIB
# for ring/map A/B without code edits (must FORCE_REPACK after change).
def _page_limit_bytes() -> int:
    raw = os.environ.get("REFFT_GLM46V_PAGE_LIMIT_MIB", "").strip()
    if raw:
        return max(128, int(raw)) << 20
    return 1 << 30


def _page_soft_min_bytes() -> int:
    raw = os.environ.get("REFFT_GLM46V_PAGE_SOFT_MIN_MIB", "").strip()
    if raw:
        return max(64, int(raw)) << 20
    return 960 << 20


PAGE_LIMIT = _page_limit_bytes()
PAGE_SOFT_MIN = min(_page_soft_min_bytes(), PAGE_LIMIT)
MAX_WEIGHT_PAGE_BYTES = PAGE_LIMIT
# Nominal layers/page for docs/logging only (capacity-fill overrides).
# 10 × ~98 MiB ≈ 976 MiB ∈ [960 MiB, 1 GiB].
LAYERS_PER_PART = 10
LAYER_WH_BUNDLE_BYTES = 50_708_480  # legacy name; H=4096 pack is larger
# Ring: map 2 pages (sliding); scheduler is fully server-side (PagedPipeline).
DEFAULT_RESIDENT_WINDOW = 2

# ---------------------------------------------------------------------------
# FastRPC VA ownership (client-only; server never invents pages)
# ---------------------------------------------------------------------------
FASTRPC_VA_CAP_BYTES = 4 << 30
FASTRPC_VA_PLAN_BYTES = 7 << 29  # 3.5 GiB
FASTRPC_DMA_WINDOW_BYTES = (38 << 30) // 10  # 3.8 GiB
NATIVE_ARENA_BYTES = 64 << 20
CACHE_PAGE_BYTES = 896 << 20
IO_PAGE_BYTES = 128 << 20
# Peak weight VA for ring = window × PAGE_LIMIT (not full model).
WEIGHT_RING_BUDGET_BYTES = DEFAULT_RESIDENT_WINDOW * PAGE_LIMIT


def _align_up(n: int, a: int) -> int:
    if a <= 0:
        raise ValueError("align")
    return ((int(n) + a - 1) // a) * a


def resolve_runtime_arenas(
    *,
    cache_need: int = 0,
    io_need: int = 0,
) -> tuple[int, int, int]:
    """Client-owned ResourceSession arenas (bytes): native, cache, io.

    Mirrors CLI_fast: arenas are sized to **need** (plus small floor), not
    padded to the full CAP — EnsureRuntime mmaps the whole arena and every
    wasted MiB steals weight pin-all VA.

    Env ``REFFT_{NATIVE,CACHE,IO}_MB`` overrides when set. Sum with weight
    budget must stay ≤ :data:`FASTRPC_VA_PLAN_BYTES`.
    """
    native = int(os.environ.get("REFFT_NATIVE_MB", str(NATIVE_ARENA_BYTES >> 20))) << 20
    # Floors: enough for short-prompt golden; grow with layout need up to cap.
    cache_floor = 16 << 20
    io_floor = 16 << 20
    if "REFFT_CACHE_MB" in os.environ:
        cache = int(os.environ["REFFT_CACHE_MB"]) << 20
    else:
        cache = min(CACHE_PAGE_BYTES, max(cache_floor, int(cache_need)))
        cache = _align_up(cache, WEIGHT_PAGE_ALIGN_BYTES)
    if "REFFT_IO_MB" in os.environ:
        io = int(os.environ["REFFT_IO_MB"]) << 20
    else:
        io = min(IO_PAGE_BYTES, max(io_floor, int(io_need)))
        io = _align_up(io, WEIGHT_PAGE_ALIGN_BYTES)
    if native <= 0 or cache <= 0 or io <= 0:
        raise ValueError(
            f"runtime arenas must be > 0 (got native={native} cache={cache} io={io})"
        )
    if cache > CACHE_PAGE_BYTES or io > IO_PAGE_BYTES:
        raise ValueError(
            f"arena exceeds cap: cache={cache} (cap {CACHE_PAGE_BYTES}) "
            f"io={io} (cap {IO_PAGE_BYTES})"
        )
    planned = native + cache + io + WEIGHT_RING_BUDGET_BYTES
    if planned > FASTRPC_VA_PLAN_BYTES:
        raise ValueError(
            f"VA plan overflow: native+cache+io+weight_ring "
            f"={planned >> 20} MiB > plan {FASTRPC_VA_PLAN_BYTES >> 20} MiB "
            f"(cap {FASTRPC_VA_CAP_BYTES >> 20} MiB / dma window "
            f"{FASTRPC_DMA_WINDOW_BYTES >> 20} MiB). Reduce REFFT_*_MB."
        )
    return native, cache, io


# Decode SDPA KV tile (capacity must be a multiple).
KV_TILE = 128
# Prefill **token** M (activation rows) is always designed around the HMX
# 64-row AH band (:data:`PREFILL_CHUNK_ALIGN` == HMX_ACC_ROWS).
#
# Why 64, not 36:
#   * Every HMX MMA dump is m64; AH mblock height is 64. A "full" prefill
#     slice that is not a multiple of 64 either under-fills a band (M=36
#     still pays m64) or forces extra mblocks on long prompts. Multi-chunk
#     plan size is therefore always 64/128/… — never a tok/s-sweep oddity.
#   * Short single-chunk prompts (C=14 quality gate) still use **real** C:
#     mblocks = ceil(C/64) = 1 same as C=64, so no extra band; SDPA/KV stay
#     correct without pad-token pollution. The band is simply not full.
#
# Override with ``REFFT_PREFILL_CHUNK``:
#   auto | 0  — multi-chunk plan size = PREFILL_CHUNK_AUTO (64)
#   64|128|…  — force (non-multiples rounded up to ALIGN)
#
# sm8850 targets (product gates):
#   prefill ≥1630 tok/s  ⇔  C=128 TTFT ≤78 ms  (128/0.078 ≈ 1641)
#   decode  ≥31 tok/s    ⇔  ≤32.3 ms/tok
PREFILL_CHUNK_ALIGN = 64  # HMX_ACC_ROWS / AH mblock height — hard invariant
# HMX strip MMA on this device rejects M∉{32,64,…} (C≤24 → kErrBadMem).
# Short prompts are right-padded to this M with pad_token embeddings (not
# zeros — zero pad collapses AH quant and drifts last-token residual).
# Causal attn still keeps pad keys out of the real last-token window.
# Decode prompt_len stays real C.
PREFILL_M_ALIGN = 32


def align_prefill_m(n_tokens: int) -> int:
    """Ceil prompt length to :data:`PREFILL_M_ALIGN` (min one full tile)."""
    a = int(PREFILL_M_ALIGN)
    n = max(1, int(n_tokens))
    return ((n + a - 1) // a) * a


# Live VTCM stack at the prefill frame high-water (REFFT_FRAME_TRACE=1).
_LAST_PF_PEAK_STACK: list[tuple] = []


def _lm_scratch_budget(b, k_max: int) -> int:
    """VTCM the lm_head may take, leaving the DeepK engine its tail.

    The program header carries a single ``scratch_bytes`` — the whole
    program's high-water — and every ``linear_u8i4_deepk_dualacc`` carves its
    workspace from ``[scratch_bytes, vtcm_capacity)``. lm_head runs after the
    last layer and shares nothing with them, but its frame peak still sets
    that number, so an unbudgeted lm_head makes the *layers* fail with
    kErrNotImpl. Hand it what is left after the tail is reserved.
    """
    tail = deepk_tail_bytes(k_max, slots=3)
    return max(0, int(b.frame.capacity) - int(b.frame.used) - tail)


PREFILL_CHUNK_CANDIDATES: tuple[int, ...] = (64, 128)
# Default multi-chunk size (must be % PREFILL_CHUNK_ALIGN == 0).
PREFILL_CHUNK_AUTO = 64
PREFILL_CHUNK_MAX = 128
EXPECTED_TTFT_MS_CHUNK128 = 78.0  # ⇔ ~1630 prefill tok/s at C=128
TARGET_PREFILL_TOK_S = 1630.0
TARGET_DECODE_TOK_S = 31.0


def build_vlm_metrics(
    *,
    prompt_tokens: int,
    prefill_m: int,
    new_tokens: int,
    ttft_ms: float,
    llm_prefill_ms: float,
    llm_decode_ms: float,
    llm_decode_steps: int,
    client_rpc_ms: float,
    mode: str,
    prefill_chunks: int = 1,
    prefill_chunk_sz: int = 0,
    resident_window: int = 0,
    vision_prefill_ms: float = 0.0,
    vision_tokens: int = 0,
    vision_prefill_speed: float | None = None,
) -> dict[str, Any]:
    """Build explicit VLM timing metrics (vision vs LLM stages).

    Stages are never collapsed into a single ``prefill_*``:

    * **vision_prefill_*** — ViT/encoder wall before LLM prefill (0 on text-only).
    * **llm_prefill_***    — text decoder prefill (server ``prefill_ms``).
    * **llm_decode_***     — auto-decode after first token.

    ``ttft_ms`` remains end-to-end first-token latency (vision + llm prefill +
    first lm_head when measured on the server path).

    Example (text-only L40)::

        m = build_vlm_metrics(
            prompt_tokens=10, prefill_m=32, new_tokens=16,
            ttft_ms=197.0, llm_prefill_ms=164.0,
            llm_decode_ms=1680.0, llm_decode_steps=15,
            client_rpc_ms=1900.0, mode="server_sess_generate")
        # m["llm_decode_tps"] ≈ 8.9, m["vision_prefill_ms"] == 0.0
    """
    llm_pf_ms = float(llm_prefill_ms)
    llm_pf_speed = (1000.0 * float(prompt_tokens) / llm_pf_ms) if llm_pf_ms > 0 else 0.0
    n_dec = int(llm_decode_steps)
    dec_ms = float(llm_decode_ms)
    ms_per = (dec_ms / n_dec) if n_dec > 0 else float("nan")
    tps = (1000.0 / ms_per) if n_dec > 0 and ms_per > 0 else 0.0
    vis_ms = float(vision_prefill_ms)
    vis_n = int(vision_tokens)
    if vision_prefill_speed is not None:
        vis_speed = float(vision_prefill_speed)
    elif vis_ms > 0 and vis_n > 0:
        vis_speed = 1000.0 * float(vis_n) / vis_ms
    else:
        vis_speed = 0.0
    return {
        # ---- vision encoder (pre-LLM) ----
        "vision_prefill_ms": vis_ms,
        "vision_prefill_speed": float(vis_speed),
        "vision_tokens": vis_n,
        # ---- LLM text decoder ----
        "llm_prefill_ms": llm_pf_ms,
        "llm_prefill_speed": float(llm_pf_speed),
        "llm_decode_ms": dec_ms,
        "llm_decode_steps": n_dec,
        "llm_decode_ms_per_tok": float(ms_per),
        "llm_decode_tps": float(tps),
        # ---- aggregate / session ----
        "prompt_tokens": int(prompt_tokens),
        "prefill_m": int(prefill_m),
        "new_tokens": int(new_tokens),
        "ttft_ms": float(ttft_ms),
        "client_rpc_ms": float(client_rpc_ms),
        "mode": str(mode),
        "prefill_chunks": int(prefill_chunks),
        "prefill_chunk_sz": int(prefill_chunk_sz),
        "resident_window": int(resident_window),
    }


def format_vlm_metrics_line(timing: dict[str, Any]) -> str:
    """One-line metrics string with vision / LLM stages explicit."""
    vis_ms = float(timing.get("vision_prefill_ms") or 0.0)
    vis_s = float(timing.get("vision_prefill_speed") or 0.0)
    llm_pf_ms = float(timing.get("llm_prefill_ms") or 0.0)
    llm_pf_s = float(timing.get("llm_prefill_speed") or 0.0)
    llm_tps = float(timing.get("llm_decode_tps") or 0.0)
    return (
        f"vision_prefill_ms={vis_ms:.1f}  "
        f"vision_prefill_speed={vis_s:.1f}  "
        f"llm_prefill_ms={llm_pf_ms:.1f}  "
        f"llm_prefill_speed={llm_pf_s:.1f}  "
        f"llm_decode_tps={llm_tps:.2f}"
    )


def _align_prefill_chunk(n: int) -> int:
    """Ceil ``n`` to a multiple of :data:`PREFILL_CHUNK_ALIGN` (min one band)."""
    a = int(PREFILL_CHUNK_ALIGN)
    n = max(1, int(n))
    return ((n + a - 1) // a) * a


def resolve_prefill_chunk(prompt_len: int = 0) -> int:
    """Resolve prefill **token** chunk size (HMX-M-backed).

    * Explicit ``REFFT_PREFILL_CHUNK=N``: full-chunk size, always a multiple of
      64 (rounded up). Illegal sizes like 36 become 64.
    * ``auto`` / unset:
        - ``0 < prompt_len ≤ PREFILL_CHUNK_MAX``: one chunk of **real** length
          (may be <64; still a single HMX mblock).
        - Else: :data:`PREFILL_CHUNK_AUTO` (**64**).
    * Forced N with ``prompt_len ≤ N`` collapses to one real-length chunk.
    """
    raw = os.environ.get("REFFT_PREFILL_CHUNK", "auto").strip().lower()
    if raw in ("", "auto", "0"):
        if prompt_len > 0 and prompt_len <= PREFILL_CHUNK_MAX:
            return int(prompt_len)
        return int(PREFILL_CHUNK_AUTO)
    chunk = _align_prefill_chunk(int(raw))
    if prompt_len > 0 and prompt_len <= chunk:
        return int(prompt_len)
    return int(chunk)


# Back-compat name used across the file: dynamic default at import time.
PREFILL_CHUNK = PREFILL_CHUNK_AUTO
# QuantizeFp16ToU8PerTokenFn requires width % 128 == 0 (HVX 128-lane pack).
# Python pads residual / head / intermediate widths; kernels only see aligned
# Residual / intermediate widths pad to QUANT_ALIGN. head_dim stays native
# (64): QUANT of head-shaped rows uses emit_quant_u8_per_token pad-to-128.
# Avoids 2× SDPA/QKV waste from RoPE-interleave pad 64→128.
QUANT_ALIGN = 128
RMS_EPS = 1e-5
ROPE_THETA = 5.0e5  # GLM-4.6V-Flash
PROJ_ORDER = ("q", "k", "v", "o", "gate", "up", "down")
# SDPA (same as smolvlm): production Flash-Attention HMX prefill
# (REFFT_SDPA_PATH=flash_hmx); decode falls back to fused_fp16 (hd=64|128).
# A/B: fused_u8i8 / hmx_u8i8. auto prefill → fused_fp16.
# Do NOT go back to f16 exp2-gather for this model without re-checking quality —
# post-RoPE |Q|~5–10 makes that path diverge (cos~0.75) while host/f32 is fine.

# Decode DSP profile regions (aggregate across all layers). Region 0 = whole
# program (engine default). Marks close the previous open region.
PROF_LOAD = 1  # DMA resid / norms / rope into VTCM
PROF_ATTN_IN = 2  # input RMSNorm + quant + Q/K/V linears
PROF_ROPE = 3  # RoPE on Q and K
PROF_KV_EXPORT = 4  # quant K/V + write KV cache
PROF_SDPA = 5  # causal SDPA (int8 cache path on decode)
PROF_O_PROJ = 6  # quant attn + O linear + residual
# Prefill bottleneck split (was single PROF_MLP): device profile showed mlp
# ~38–53% of DSP — need pack vs gate/up vs silu vs down to target work.
PROF_MLP_IN = 7  # post RMSNorm + quant (+ AH pack for gate/up)
PROF_MLP_GATE_UP = 8  # gate + up HMX linears
PROF_MLP_SILU = 9  # silu(gate)*up + quant
PROF_MLP_DOWN = 10  # down HMX linear + residual
PROF_FINAL = 11  # final RMSNorm
PROF_LMHEAD = 12  # DSP lm_head + argmax (always; no host fallback)
# DeepK's own split, reported by the engine (kFlagEngineTiming) rather than
# inferred from marks: the whole linear is ONE opcode, so a mark around it
# says nothing about whether it is waiting on weight DMA or on the HMX unit.
# These three carry **microseconds**, not qtimer cycles.
PROF_DEEPK_WALL = 13
PROF_DEEPK_DMA = 14
PROF_DEEPK_COMPUTE = 15
# The ZP_SCALE_F16 epilogue is a *separate* opcode from the DeepK linear, so
# it sits inside the surrounding mark but outside deepk_wall. Splitting it out
# is the only way to see how much of a "linear" region is actually epilogue.
PROF_DEEPK_EPI = 16
# Decode-only linear isolation (same ids as qwen3/modeling.py).
# PROF_ATTN_IN / PROF_O_PROJ / PROF_MLP_DOWN bracket linears WITH
# norm/quant/residual; these carve the pure linears and AH scatters out.
PROF_QKV_LIN = 17  # decode: Q/K/V DeepK linears alone
PROF_O_LIN = 18  # decode: O linear alone
PROF_DOWN_LIN = 19  # decode: down linear alone (no AH pack, no residual)
PROF_O_QUANT = 20  # decode: quant_u8_ah of the attn output (AH scatter)
PROF_DOWN_PACK = 21  # decode: pack_act_to_ah of the MLP hidden (AH scatter)
PROF_SLOTS = 22
# Slots whose "cycles" field is already microseconds (engine-reported).
PROF_US_REGIONS = frozenset((PROF_DEEPK_WALL, PROF_DEEPK_DMA, PROF_DEEPK_COMPUTE))
# Legacy alias for decode program (maps to whole post-attn MLP span).
PROF_MLP = PROF_MLP_IN
PROF_NAMES = {
    0: "whole",
    PROF_LOAD: "load_io",
    PROF_ATTN_IN: "attn_in",
    PROF_ROPE: "rope",
    PROF_KV_EXPORT: "kv_export",
    PROF_SDPA: "sdpa",
    PROF_O_PROJ: "o_proj",
    PROF_MLP_IN: "mlp_in",
    PROF_MLP_GATE_UP: "mlp_gate_up",
    PROF_MLP_SILU: "mlp_silu",
    PROF_MLP_DOWN: "mlp_down",
    PROF_FINAL: "final",
    PROF_LMHEAD: "lm_head",
    PROF_DEEPK_WALL: "deepk_wall_us",
    PROF_DEEPK_DMA: "deepk_dma_us",
    PROF_DEEPK_COMPUTE: "deepk_compute_us",
    PROF_DEEPK_EPI: "deepk_epilogue",
    PROF_QKV_LIN: "  qkv_linear",
    PROF_O_LIN: "  o_linear",
    PROF_DOWN_LIN: "  down_linear",
    PROF_O_QUANT: "  o_quant_ah",
    PROF_DOWN_PACK: "  down_pack_ah",
}
# lm_head vocab tile for emit_lm_head_argmax_vrmpy (vocab must be % this).
# Must be mult of 32 and divide native V=151552 (148 tiles at 1024).
# thr=1 + tile=1024 dual codes OOM the 8 MiB frame (2×1024×4096).
# thr=1 + tile=512 fits and uses engine MatvecU8I8Fan, but measured ~8.82 TPS
# (more tile-loop DMA issues) vs thr=4 + tile=1024 at ~8.9 TPS — keep thr=4.
LM_HEAD_TILE_ROWS = 1024
LM_HEAD_VOCAB_PAD = 151552  # native vocab
# AP launch_group ranks for Tile IR that is single-thread on DSP (residual /
# rope / silu / quant / sdpa). Override with REFFT_*_THREADS envs in ops.
HVX_TP_THREADS = MAX_LAUNCH_THREADS
# Column(N) tile-TP thr=4: each rank dual-buffers a VTCM-sized slot of its
# vocab shard. Engine matvec fan is off inside nested launch ranks (inline_fan);
# parallelism is across ranks. cw=1 (no per-tile launch.async tax).
LM_HEAD_TP_THREADS = 4
LM_HEAD_COMPUTE_THREADS = 1
# Packed weight cache format (bump when pack layout / lm_head layout changes).
# v2: CLI-aligned 12L parts, real payload pages (2 MiB align), lm_head on last.
# v3: weight pages hard-capped at PAGE_LIMIT (≤1 GiB); lm_head may be own page.
# v4: dual-layout keys (``_wh`` / ``_rm``) for HMX prefill + RM decode.
# v5: RM wscale plane is fp16 (gold LinearColumnProj); blob size still pure+N*8
#     (f16 + pad) so WH/RM layer_map offsets stay identical.
# v6: WH pure may be dual-interleaved (DeepK dual-ACC prefill); same pure size
#     as strip-major, but tile order differs — cache keys must not mix.
# v7: capacity-fill pages (soft ≥960 MiB, hard ≤1 GiB); variable layers/part.
# v9: lm_head codes_off pad to 128 B (HVX vrmpy) when shared after layer blobs.
PACK_BIN_VERSION = 9
# Server-local default (IQ-9075 ubuntu visa_server). Override:
#   REFFT_GLM46V_BIN_DIR=/tmp/refft_hexagon_ops_iq9075/visa/glm46v_bins
# Host-side manifest (weight_map + page sizes) lives under
#   REFFT_GLM46V_HOST_BIN_DIR (default: <repo>/.tmp/glm46v_bins).
DEFAULT_SERVER_BIN_DIR = "/tmp/refft_hexagon_ops_iq9075/visa/glm46v_bins"
DEFAULT_HOST_BIN_DIR = (
    "/workspace/research/agents/feature-add-glm-4.6v-flash/refft/.tmp/glm46v_bins"
)
# Hexagon QTimer used by VISA ProfileCounter (same as misc/prof_linear.py).
QTIMER_HZ = 19_200_000
# Bytes reserved at end of IO page for profile counters (independent of layout).
PROFILE_IO_TAIL = 4096


def prefill_chunk_plan(
    n_tokens: int, chunk: int | None = None
) -> list[tuple[int, int]]:
    """Split a prompt into prefill chunks ``(base_pos, length)``.

    Full chunks have ``length == chunk``. The **tail** (if any) keeps the real
    remaining length — never padded up to ``chunk``.

    Example (chunk=64, HMX band-aligned)::

        prefill_chunk_plan(14)   -> [(0, 14)]          # single short chunk
        prefill_chunk_plan(64)   -> [(0, 64)]
        prefill_chunk_plan(100)  -> [(0, 64), (64, 36)]  # tail may be <64
        prefill_chunk_plan(128)  -> [(0, 64), (64, 64)]
    """
    if n_tokens <= 0:
        return []
    if chunk is None:
        chunk = resolve_prefill_chunk(n_tokens)
    if chunk <= 0:
        raise ValueError(f"prefill chunk must be > 0, got {chunk}")
    # Multi-chunk full slices must be HMX 64-row aligned.
    if chunk < n_tokens:
        if (chunk % PREFILL_CHUNK_ALIGN) != 0:
            chunk = _align_prefill_chunk(chunk)
        if (chunk % PREFILL_CHUNK_ALIGN) != 0:
            raise ValueError(
                f"prefill full-chunk size {chunk} not multiple of "
                f"HMX band {PREFILL_CHUNK_ALIGN}"
            )
    out: list[tuple[int, int]] = []
    pos = 0
    while pos < n_tokens:
        n = min(chunk, n_tokens - pos)
        out.append((pos, n))
        pos += n
    return out


def align_up(n: int, a: int = QUANT_ALIGN) -> int:
    """Ceil ``n`` to a multiple of ``a`` (Python-side activation padding)."""
    if a <= 0:
        raise ValueError("align")
    return ((int(n) + a - 1) // a) * a


def pad_nk(w: np.ndarray, n_pad: int, k_pad: int) -> np.ndarray:
    """Zero-pad weight [N,K] → [n_pad,k_pad] (extra rows/cols are zero)."""
    w = np.asarray(w)
    n, k = int(w.shape[0]), int(w.shape[1])
    if n_pad < n or k_pad < k:
        raise ValueError(f"pad_nk shrink {w.shape} → {(n_pad, k_pad)}")
    if n == n_pad and k == k_pad:
        return w
    out = np.zeros((n_pad, k_pad), dtype=w.dtype)
    out[:n, :k] = w
    return out


def pad_vec(v: np.ndarray, n_pad: int, fill: float = 0.0) -> np.ndarray:
    """Zero/fill-pad a 1-D vector to ``n_pad``."""
    v = np.asarray(v).reshape(-1)
    if v.size == n_pad:
        return v
    out = np.full((n_pad,), fill, dtype=v.dtype)
    out[: v.size] = v
    return out


@dataclass
class Glm46vConfig:
    """GLM-4.6V-Flash text geometry (HF ``text_config``).

    *Native* sizes match the checkpoint. *Padded* sizes are what VISA programs
    use so every Quant/Linear width is a multiple of :data:`QUANT_ALIGN` (128)
    and WH tiles stay multiples of 32.

    H=4096, hd=128, I=13696 are already QUANT_ALIGN-aligned (padded == native).
    ``partial_rotary_factor=0.5`` → :attr:`rotary_dim` = 64 for RoPE table.
    """

    # text — native (GLM-4.6V-Flash)
    hidden: int = 4096
    layers: int = 40
    heads: int = 32
    kv_heads: int = 2
    head_dim: int = 128
    intermediate: int = 13696
    vocab: int = 151552
    rms_eps: float = RMS_EPS
    rope_theta: float = ROPE_THETA
    partial_rotary_factor: float = 0.5
    # specials (GLM chat)
    eos_token_id: int = 151329
    bos_token_id: int = 151329
    pad_token_id: int = 151329

    @property
    def q_width(self) -> int:
        return self.heads * self.head_dim

    @property
    def kv_width_native(self) -> int:
        """On-disk GQA width (before expand)."""
        return self.kv_heads * self.head_dim

    @property
    def kv_width(self) -> int:
        """Native GQA width (unpadded): ``kv_heads * head_dim``."""
        return self.kv_heads * self.head_dim

    @property
    def group(self) -> int:
        return self.heads // self.kv_heads

    @property
    def rotary_dim(self) -> int:
        """Dims that participate in RoPE (``head_dim * partial_rotary_factor``)."""
        d = int(self.head_dim * float(self.partial_rotary_factor))
        if d <= 0 or d % 2 != 0 or d > self.head_dim:
            raise ValueError(
                f"rotary_dim={d} invalid for head_dim={self.head_dim} "
                f"factor={self.partial_rotary_factor}"
            )
        return d

    # ---- VISA padded geometry (Python pads; kernels never see ragged widths) -
    @property
    def hidden_pad(self) -> int:
        return align_up(self.hidden, QUANT_ALIGN)

    @property
    def head_dim_pad(self) -> int:
        # Native head_dim (128). Already %64 for flash_hmx.
        return self.head_dim

    @property
    def intermediate_pad(self) -> int:
        return align_up(self.intermediate, QUANT_ALIGN)

    @property
    def q_width_pad(self) -> int:
        return self.heads * self.head_dim_pad

    @property
    def kv_width_pad(self) -> int:
        """Native GQA width after head_dim pad: ``kv_heads * head_dim_pad``.

        Cache and K/V projections stay GQA (not MHA-expanded). SDPA maps each
        Q head to a KV head via ``h // group`` (group need not be a power of two).
        """
        return self.kv_heads * self.head_dim_pad

    def bias_bytes_per_layer(self) -> int:
        """f16 Q/K/V bias plane size for one layer."""
        return (self.q_width_pad + 2 * self.kv_width_pad) * 2

    def gamma_bytes_per_layer(self) -> int:
        """f16 sandwich γ plane: input | post_self_attn | post_attn | post_mlp."""
        return 4 * self.hidden_pad * 2


# ---------------------------------------------------------------------------
# Host numerics (pack/embed only — no host argmax)
# ---------------------------------------------------------------------------


def f32_to_f16_bits(f: np.ndarray) -> np.ndarray:
    f = np.asarray(f, dtype=np.float32)
    x = f.view(np.uint32)
    sign = (x >> 16) & 0x8000
    exp = ((x >> 23) & 0xFF).astype(np.int32) - 127 + 15
    man = x & 0x7FFFFF
    out = np.zeros_like(x, dtype=np.uint16)
    out[exp <= 0] = sign[exp <= 0].astype(np.uint16)
    out[exp >= 31] = (sign[exp >= 31] | 0x7C00).astype(np.uint16)
    mid = (exp > 0) & (exp < 31)
    out[mid] = (
        sign[mid] | (exp[mid].astype(np.uint32) << 10) | (man[mid] >> 13)
    ).astype(np.uint16)
    return out


def fill_rope_table(
    tokens: int,
    head_dim: int,
    theta: float = ROPE_THETA,
    logical_head_dim: int | None = None,
) -> np.ndarray:
    """RoPE cos/sin f16 table ``[tokens, head_dim]``.

    **GLM-4.6V (default when ``logical_head_dim < head_dim``)** — HF interleaved
    partial RoPE (``rotate_half_llm`` + ``repeat_interleave``)::

        freqs = pos * theta**(-2i/rotary_dim),  i=0..rd/2-1
        cos_i = [c0,c0,c1,c1,...,c_{n-1},c_{n-1}]   length = rotary_dim
        sin_i = [s0,s0,...,s_{n-1},s_{n-1}]
        table = cos_i || sin_i || 0…               (fits head_dim when rd=hd/2)

    DSP ``kRopeFp16`` with ``imm2=rotary_dim`` applies interleaved rotation on
    ``q[..., :rotary_dim]`` and leaves ``q[..., rotary_dim:]`` unchanged.

    **Legacy half-split** (``logical_head_dim is None`` or ``== head_dim``)::

        table = cos[hd/2] || sin[hd/2]   (Llama-style kRopeFp16 default)
    """
    if head_dim <= 0 or head_dim % 2 != 0:
        raise ValueError(f"head_dim must be positive even, got {head_dim}")
    logical = int(logical_head_dim) if logical_head_dim is not None else head_dim
    if logical <= 0 or logical % 2 != 0 or logical > head_dim:
        raise ValueError(f"logical_head_dim={logical} invalid for head_dim={head_dim}")
    half_l = logical // 2
    inv = theta ** (-2.0 * np.arange(half_l, dtype=np.float64) / logical)
    t = np.arange(tokens, dtype=np.float64)[:, None]
    ang = t * inv[None, :]
    cos_f = np.cos(ang)  # [T, half_l]
    sin_f = np.sin(ang)
    table = np.zeros((tokens, head_dim), dtype=np.float32)
    if logical < head_dim:
        # Interleaved partial: pair-duplicate each freq (HF repeat_interleave).
        cos_i = np.repeat(cos_f, 2, axis=1)  # [T, logical]
        sin_i = np.repeat(sin_f, 2, axis=1)
        if 2 * logical > head_dim:
            raise ValueError(
                f"interleaved table needs 2*rotary_dim={2 * logical} "
                f"<= head_dim={head_dim}"
            )
        table[:, :logical] = cos_i
        table[:, logical : 2 * logical] = sin_i
    else:
        # Full half-split Llama layout.
        half_p = head_dim // 2
        table[:, :half_p] = cos_f
        table[:, half_p:] = sin_f
    return f32_to_f16_bits(table)


def pack_tile32(src_k32: np.ndarray) -> np.ndarray:
    src = np.asarray(src_k32, dtype=np.int8)
    dst = np.empty(WH_TILE_BYTES, dtype=np.uint8)
    off = 0
    for kb in range(0, WH_TILE, 8):
        for cb in range(0, WH_TILE, 8):
            cols = src[kb : kb + 8, cb : cb + 8]
            lo = cols[0:4, :].astype(np.uint8) & 0x0F
            hi = cols[4:8, :].astype(np.uint8) & 0x0F
            dst[off : off + 32] = (lo | (hi << 4)).T.reshape(-1)
            off += 32
    return dst


def quant_i4_per_channel(w_nk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """FP weight [N,K] → int8 codes in [-8,7] + f32 scale[N] (debug only)."""
    w = np.asarray(w_nk, dtype=np.float32)
    amax = np.maximum(np.max(np.abs(w), axis=1), 1e-8)
    scale = amax / 7.0
    codes = np.clip(np.rint(w / scale[:, None]), -8, 7).astype(np.int8)
    return codes, scale


def quant_i8_per_row(w_vk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """FP weight [V,K] → int8 codes in [-127,127] + f32 scale[V] (debug only)."""
    w = np.asarray(w_vk, dtype=np.float32)
    amax = np.maximum(np.max(np.abs(w), axis=1), 1e-8)
    scale = amax / 127.0
    codes = np.clip(np.rint(w / scale[:, None]), -127, 127).astype(np.int8)
    return codes, scale


def _i4_codes_scale_from_ufixed4x2(
    packed_u8: np.ndarray,
    scale_f32: np.ndarray,
    *,
    zp: int,
    out_cols: int,
) -> tuple[np.ndarray, np.ndarray]:
    """ufixed4x2 U8 nibbles + F32 scale → signed i4 codes + scale (no f32 mat).

    Codes are already 4-bit: ``code = nibble - zp`` (zp=8 → [-8,7]).
    """
    u4 = _unpack_ufixed4x2_u4(packed_u8, out_cols=out_cols)
    codes = (u4.astype(np.int16) - int(zp)).astype(np.int8)
    sc = np.asarray(scale_f32, dtype=np.float32).reshape(-1)
    if sc.size != codes.shape[0]:
        raise ValueError(f"scale len {sc.size} != N {codes.shape[0]}")
    return codes, sc


def _i4_codes_scale_from_ufixed8(
    u8: np.ndarray,
    scale_f32: np.ndarray,
    *,
    zp: int,
) -> tuple[np.ndarray, np.ndarray]:
    """ufixed8 U8 + F32 scale → re-quantized signed i4 + new scale (no f32 mat).

    Works in int16 residual domain: ``q = u8 - zp``, then
    ``code = round(q * 7 / amax_q)``, ``scale_i4 = scale * amax_q / 7``.
    """
    q = np.asarray(u8, dtype=np.uint8).astype(np.int16) - int(zp)
    amax_q = np.maximum(np.max(np.abs(q), axis=1), 1).astype(np.float32)
    sc = np.asarray(scale_f32, dtype=np.float32).reshape(-1)
    if sc.size != q.shape[0]:
        raise ValueError(f"scale len {sc.size} != N {q.shape[0]}")
    scale_i4 = sc * amax_q / 7.0
    codes = np.clip(
        np.rint(q.astype(np.float32) * (7.0 / amax_q[:, None])), -8, 7
    ).astype(np.int8)
    return codes, scale_i4


def _i8_codes_scale_from_ufixed8(
    u8: np.ndarray,
    scale_f32: np.ndarray,
    *,
    zp: int,
) -> tuple[np.ndarray, np.ndarray]:
    """ufixed8 → signed i8 codes + same F32 scale (native, no expand).

    ``code = u8 - zp`` (zp=128 → [-128,127]); real = code * scale.
    """
    codes = (np.asarray(u8, dtype=np.uint8).astype(np.int16) - int(zp)).astype(np.int8)
    sc = np.asarray(scale_f32, dtype=np.float32).reshape(-1)
    if sc.size != codes.shape[0]:
        raise ValueError(f"scale len {sc.size} != N {codes.shape[0]}")
    return codes, sc


def _i8_codes_scale_from_ufixed4x2(
    packed_u8: np.ndarray,
    scale_f32: np.ndarray,
    *,
    zp: int,
    out_cols: int,
) -> tuple[np.ndarray, np.ndarray]:
    """ufixed4x2 → signed i8 codes + same F32 scale (W4DA16-PERF path).

    Nibbles are already 4-bit centered (zp=8 → ``[-8,7]``).  Keeping the same
    channel scale makes ``real = code_i8 * scale`` bit-identical to the W4
    dequant — DSP lm_head still consumes planar int8.
    """
    u4 = _unpack_ufixed4x2_u4(packed_u8, out_cols=out_cols)
    codes = (u4.astype(np.int16) - int(zp)).astype(np.int8)
    sc = np.asarray(scale_f32, dtype=np.float32).reshape(-1)
    if sc.size != codes.shape[0]:
        raise ValueError(f"scale len {sc.size} != N {codes.shape[0]}")
    return codes, sc


def pcq_weight_to_i4(
    pkg: SafeTensorsRepo,
    name: str,
    *,
    n_pad: int,
    k_pad: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Load PCQ weight at native U8 + F32 scale → padded i4 codes + f32 scale.

    Never materialises a full f32 [N,K] matrix.
    """
    enc = pkg.encoding(name) or {}
    kind = enc.get("quant_dtype")
    if kind not in ("ufixed4x2", "ufixed8"):
        raise TypeError(
            f"{name}: pack expects ufixed4x2/ufixed8, got {kind!r} "
            f"(dtype={pkg.st_dtype(name) if pkg.has(name) else '?'})"
        )
    zp = int(enc.get("zero_point", 8 if kind == "ufixed4x2" else 128))
    raw = pkg.u8(name)
    sc = pkg.scale_f32(name)
    if kind == "ufixed4x2":
        # Logical K from encoding shape or 2 * packed cols.
        orig = enc.get("shape")
        out_cols = (
            int(orig[1])
            if orig is not None and len(orig) == 2
            else (int(raw.shape[1]) * 2)
        )
        codes, scale = _i4_codes_scale_from_ufixed4x2(raw, sc, zp=zp, out_cols=out_cols)
    else:
        codes, scale = _i4_codes_scale_from_ufixed8(raw, sc, zp=zp)
    n, k = int(codes.shape[0]), int(codes.shape[1])
    # W4 pack may zero-pad K to a multiple of 256 (e.g. I=13696 → 13824).
    # Crop back to the VISA logical/padded width before WH-I4 layout.
    if k > k_pad:
        codes = codes[:, :k_pad]
        k = k_pad
    if n > n_pad:
        raise ValueError(f"{name}: got N={n} want ≤{n_pad}")
    if n == n_pad and k == k_pad:
        return codes, scale
    out = np.zeros((n_pad, k_pad), dtype=np.int8)
    out[:n, :k] = codes
    sc_pad = np.zeros((n_pad,), dtype=np.float32)
    sc_pad[:n] = scale
    # Avoid /0 on pure pad rows in WH sideband.
    sc_pad[n:] = 1e-8
    return out, sc_pad


def pack_lm_head_int8(pkg: SafeTensorsRepo, cfg: Glm46vConfig) -> bytes:
    """Pack lm_head from PCQ U8/W4 + F32 scale → signed i8 (no f32 matrix).

    Accepts ``ufixed8`` (quality recipe) and ``ufixed4x2`` (PERF size recipe).
    """
    if pkg.has("lm_head.weight"):
        key = "lm_head.weight"
    elif pkg.has("model.language_model.embed_tokens.weight"):
        key = "model.language_model.embed_tokens.weight"
    else:
        raise KeyError("lm_head.weight not found")
    enc = pkg.encoding(key) or {}
    kind = enc.get("quant_dtype", "ufixed8")
    if kind not in ("ufixed8", "ufixed4x2"):
        raise TypeError(f"lm_head expect ufixed8/ufixed4x2, got {kind}")
    zp = int(enc.get("zero_point", 8 if kind == "ufixed4x2" else 128))
    raw = pkg.u8(key)
    sc = pkg.scale_f32(key)
    if raw.ndim != 2:
        raise ValueError(f"lm_head rank {raw.ndim}")
    if kind == "ufixed4x2":
        orig = enc.get("shape")
        out_cols = (
            int(orig[1])
            if orig is not None and len(orig) == 2
            else (int(raw.shape[1]) * 2)
        )
        codes_n, scale_n = _i8_codes_scale_from_ufixed4x2(
            raw, sc, zp=zp, out_cols=out_cols
        )
    else:
        codes_n, scale_n = _i8_codes_scale_from_ufixed8(raw, sc, zp=zp)
    v_native, hn = int(codes_n.shape[0]), int(codes_n.shape[1])
    hp = cfg.hidden_pad
    tr = LM_HEAD_TILE_ROWS
    v_pad = int(LM_HEAD_VOCAB_PAD)
    if v_native != cfg.vocab:
        raise ValueError(f"lm_head vocab {v_native} != cfg {cfg.vocab}")
    if v_pad < v_native:
        raise ValueError(f"LM_HEAD_VOCAB_PAD {v_pad} < native V {v_native}")
    if v_pad % tr:
        raise ValueError(f"lm_head vocab_pad {v_pad} not a multiple of tile_rows {tr}")
    if tr % 32:
        raise ValueError(f"lm_head tile_rows {tr} must be a multiple of 32")
    if hp % 128:
        raise ValueError(f"lm_head k={hp} not a multiple of 128 (vrmpy)")
    take_k = min(hn, hp)
    codes = np.zeros((v_pad, hp), dtype=np.int8)
    codes[:v_native, :take_k] = codes_n[:, :take_k]
    scale = np.zeros((v_pad,), dtype=np.float32)
    scale[:v_native] = scale_n
    scale[v_native:] = 1e-8
    codes = np.ascontiguousarray(codes, dtype=np.int8)
    row_sum = codes.astype(np.int32).sum(axis=1)
    nsum_neg = (-128.0 * row_sum.astype(np.float32)).astype(np.float32)
    sc_f32 = np.ascontiguousarray(scale, dtype=np.float32)
    n_tiles = v_pad // tr
    side = bytearray()
    for ti in range(n_tiles):
        lo, hi = ti * tr, (ti + 1) * tr
        side.extend(np.ascontiguousarray(nsum_neg[lo:hi]).tobytes())
        side.extend(sc_f32[lo:hi].tobytes())
    return codes.tobytes() + bytes(side)


def pack_projection_wh_i4(
    codes_nk: np.ndarray, scale_f32: np.ndarray, *, dual_interleaved: bool = False
) -> bytes:
    """Vectorized WH-I4 pack: pure tiles | sums i32[N] | wscale f32[N].

    * ``dual_interleaved=False`` (default): column-strip major
      ``[ct][kt][tile]`` for dual-buffer Loop / strip HMX.
    * ``dual_interleaved=True``: DeepK dual-ACC layout — for each N-pair and
      each K-tile: ``tile(n0,kt) || tile(n1,kt)``. Pure byte size is identical
      (N%64==0 required). Matches C++ ``wh_i4::PackDualInterleavedNK``.
    """
    n, k = int(codes_nk.shape[0]), int(codes_nk.shape[1])
    if n % WH_TILE or k % WH_TILE:
        raise ValueError(f"projection {n}x{k} not multiple of 32")
    if dual_interleaved and (n % (2 * WH_TILE)):
        raise ValueError(f"dual-interleaved WH needs N%64==0, got N={n}")
    pure = (n // WH_TILE) * (k // WH_TILE) * WH_TILE_BYTES
    out = np.empty(pure + n * 4 + n * 4, dtype=np.uint8)
    n_tiles, k_tiles = n // WH_TILE, k // WH_TILE
    codes = np.asarray(codes_nk, dtype=np.int8)
    # tiles[ct, kt, lk, lc] = codes[ct*32+lc, kt*32+lk]  == block.T
    tiles = (
        codes.reshape(n_tiles, WH_TILE, k_tiles, WH_TILE)
        .transpose(0, 2, 3, 1)  # [ct, kt, lk, lc]
        .astype(np.uint8, copy=False)
        & np.uint8(0x0F)
    )
    # 4×4 subblocks of 8×8: kb/cb step 8 → index 0..3
    # packed[ct,kt,ib,jb,lc,lk4] = lo[lk4,lc] | (hi[lk4,lc]<<4)
    # lo = tiles[..., kb:kb+4, cb:cb+8]; hi = tiles[..., kb+4:kb+8, cb:cb+8]
    sub = tiles.reshape(n_tiles, k_tiles, 4, 8, 4, 8)  # kb8, lk8, cb8, lc8
    # axes: ct, kt, ib, lk_in_8, jb, lc_in_8
    lo = sub[:, :, :, 0:4, :, :]
    hi = sub[:, :, :, 4:8, :, :]
    packed = (lo | (hi << 4)).transpose(0, 1, 2, 4, 5, 3)  # lc-major then lk
    strip = packed.reshape(n_tiles, k_tiles, WH_TILE_BYTES)
    if dual_interleaved:
        # pair-major: for each (pair, kt): tile n0 then tile n1
        n_pairs = n_tiles // 2
        dual = np.empty((n_pairs, k_tiles, 2, WH_TILE_BYTES), dtype=np.uint8)
        dual[:, :, 0, :] = strip[0::2]
        dual[:, :, 1, :] = strip[1::2]
        out[:pure] = dual.reshape(-1)
    else:
        out[:pure] = strip.reshape(-1)
    row_sums = (codes.astype(np.int32).sum(axis=1) * 128).astype(np.int32)
    out[pure : pure + n * 4] = np.ascontiguousarray(row_sums).view(np.uint8)
    sc = np.asarray(scale_f32, dtype=np.float32)
    out[pure + n * 4 : pure + n * 8] = np.ascontiguousarray(sc).view(np.uint8)
    return out.tobytes()


def pack_projection_wh_i4_dual(codes_nk: np.ndarray, scale_f32: np.ndarray) -> bytes:
    """WH-I4 dual-interleaved pure (DeepK dual-ACC) + sideband."""
    return pack_projection_wh_i4(codes_nk, scale_f32, dual_interleaved=True)


def pack_projection_row_major(codes_nk: np.ndarray, scale_f32: np.ndarray) -> bytes:
    """Planar int8[N,K] (-8..7) → row-major zp8 int4 | sums i32[N] | wscale f16[N].

    Matches v0.6.3 CLI ``PackSignedInt4`` / ``LinearColumnProj`` weight page:
    nibble = value+8; low nibble = even k, high = odd k. Pure size equals
    WH-I4 pure (N*K/2) so dual-layout bins share the same layer_map offsets.

    Sideband (total N*8 bytes, same as WH so layer_map offsets match)::

        sums i32[N] | wscale f16[N] | pad zeros[N*2]

    Gold DMAs only the f16 plane (``n_rows * 2``); pad is unused. Kernel epi
    uses ``Fp16ToFp32Low`` like ``LinearQ4Int8Fp16Worker``.
    """
    n, k = int(codes_nk.shape[0]), int(codes_nk.shape[1])
    if k % 2 != 0:
        raise ValueError(f"row-major pack needs even K, got {k}")
    if k % 256 != 0:
        raise ValueError(f"row-major pack needs K mult of 256, got {k}")
    codes = np.asarray(codes_nk, dtype=np.int8)
    u = (codes.astype(np.int16) + 8).astype(np.uint8) & np.uint8(0x0F)
    lo = u[:, 0::2]
    hi = u[:, 1::2]
    packed = (lo | (hi << 4)).astype(np.uint8)  # [N, K/2]
    pure = n * (k // 2)
    # pure | sums i32[N] | wscale f16[N] | pad[N*2]  → same total as WH.
    out = np.empty(pure + n * 8, dtype=np.uint8)
    out[:pure] = packed.reshape(-1)
    row_sums = (codes.astype(np.int32).sum(axis=1) * 128).astype(np.int32)
    out[pure : pure + n * 4] = np.ascontiguousarray(row_sums).view(np.uint8)
    sc = np.asarray(scale_f32, dtype=np.float32)
    if sc.size != n:
        raise ValueError(f"row-major scale len {sc.size} != N {n}")
    sc_f16 = np.ascontiguousarray(sc.astype(np.float16))
    out[pure + n * 4 : pure + n * 6] = sc_f16.view(np.uint8)
    out[pure + n * 6 : pure + n * 8] = 0  # pad — keeps blob == WH pure+sideband
    return out.tobytes()


def expand_gqa_weight(
    w: np.ndarray, kv_heads: int, head_dim: int, group: int
) -> np.ndarray:
    """[kv_heads*hd, H] → [q_heads*hd, H] by repeating each KV head `group`×."""
    h = w.shape[1]
    x = w.reshape(kv_heads, head_dim, h)
    x = np.repeat(x, group, axis=0)
    return x.reshape(kv_heads * group * head_dim, h)


def expand_gqa_scale(
    sc: np.ndarray, kv_heads: int, head_dim: int, group: int
) -> np.ndarray:
    x = sc.reshape(kv_heads, head_dim)
    x = np.repeat(x, group, axis=0)
    return x.reshape(-1)


# ---------------------------------------------------------------------------
# Safetensors
# ---------------------------------------------------------------------------


def _unpack_ufixed4x2_u4(packed: np.ndarray, out_cols: int | None = None) -> np.ndarray:
    """Unpack refft-quantize ufixed4x2 nibble storage → uint8 codes [N, K].

    Storage layout (K multiple of 256): packed [N, K/2] as groups of
    ``[K/256][4][32]`` bytes; low nibble then high nibble expand to 8 cols.
    Does **not** promote to float — codes stay uint8 in ``[0, 15]``.
    """
    rows, packed_cols = int(packed.shape[0]), int(packed.shape[1])
    cols = int(out_cols) if out_cols is not None else packed_cols * 2
    if cols % 256 != 0:
        raise ValueError(f"cols must be multiple of 256, got {cols}")
    if packed_cols * 2 != cols:
        raise ValueError(
            f"ufixed4x2 packed cols {packed_cols} ≠ out_cols/2 {cols // 2}"
        )
    p = np.asarray(packed, dtype=np.uint8).reshape(rows, cols // 256, 4, 32)
    low = p & np.uint8(0x0F)
    high = (p >> 4) & np.uint8(0x0F)
    return np.concatenate([low, high], axis=2).reshape(rows, cols)


def _dequant_ufixed4x2_numpy(
    packed: np.ndarray,
    scales: np.ndarray,
    zero_point: int = 8,
    out_cols: int | None = None,
) -> np.ndarray:
    """Inverse of refft-quantize ufixed4x2 (only when an f32 view is required)."""
    q = _unpack_ufixed4x2_u4(packed, out_cols=out_cols).astype(np.float32)
    return (q - float(zero_point)) * np.asarray(scales, dtype=np.float32)[:, None]


class SafeTensorsRepo:
    """Memory-map a safetensors file (FP or refft-quantize mixed export).

    **Precision rule**: readers return the **on-disk dtype**. PCQ weights stay
    ``U8`` (+ ``F32`` scale sidecar); dense norms stay ``BF16``/``F16``/``F32``.
    Full-matrix f32 dequant is opt-in via :meth:`f32` and is **not** cached by
    default — packing must never inflate U8→f32 for all layers at once.
    """

    def __init__(self, path: str, quant_meta_path: str | None = None) -> None:
        if os.path.isdir(path):
            st = os.path.join(path, "model.safetensors")
            meta = os.path.join(path, "refft_quantization_metadata.json")
            if quant_meta_path is None and os.path.isfile(meta):
                quant_meta_path = meta
            path = st
        self.path = path
        self._fh = open(path, "rb")
        n = struct.unpack("<Q", self._fh.read(8))[0]
        self._meta = json.loads(self._fh.read(n))
        self._data0 = 8 + n
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        self._encodings: dict[str, dict] = {}
        # Optional f32 materialisation only (default off; pack must not use).
        self._f32_cache: dict[str, np.ndarray] = {}
        if quant_meta_path and os.path.isfile(quant_meta_path):
            qmeta = json.loads(open(quant_meta_path, encoding="utf-8").read())
            self._encodings = dict(qmeta.get("param_encodings", {}))

    def close(self) -> None:
        self._f32_cache.clear()
        try:
            self._mm.close()
        except BufferError:
            pass
        self._fh.close()

    def has(self, name: str) -> bool:
        return name in self._meta and name != "__metadata__"

    def encoding(self, name: str) -> dict | None:
        """PCQ encoding dict for ``name``, or None if dense / unknown."""
        return self._encodings.get(name)

    def st_dtype(self, name: str) -> str:
        """Safetensors on-disk dtype string (``U8``/``F32``/``BF16``/…)."""
        return str(self._meta[name]["dtype"])

    def st_shape(self, name: str) -> tuple[int, ...]:
        return tuple(int(x) for x in self._meta[name]["shape"])

    def int8(self, name: str) -> np.ndarray:
        """Planar int8 tensor (native ``I8`` only — no promotion)."""
        arr = self._raw_array(name)
        if arr.dtype != np.int8:
            raise TypeError(f"{name}: want I8 got {arr.dtype}")
        return arr

    def u8(self, name: str) -> np.ndarray:
        """Planar uint8 tensor (native ``U8`` only — PCQ codes stay U8)."""
        arr = self._raw_array(name)
        if arr.dtype != np.uint8:
            raise TypeError(f"{name}: want U8 got {arr.dtype}")
        return arr

    def fp16(self, name: str) -> np.ndarray:
        """Planar float16 tensor (native ``F16`` only)."""
        arr = self._raw_array(name)
        if arr.dtype != np.float16:
            raise TypeError(f"{name}: want F16 got {arr.dtype}")
        return arr

    def bf16_bits(self, name: str) -> np.ndarray:
        """Native BF16 payload as uint16 bit patterns (no expand to f32)."""
        info, buf = self._buf(name)
        if info["dtype"] != "BF16":
            raise TypeError(f"{name}: want BF16 got {info['dtype']}")
        return np.frombuffer(buf, dtype=np.uint16).reshape(info["shape"]).copy()

    def f32_native(self, name: str) -> np.ndarray:
        """Native ``F32`` tensor only (e.g. PCQ ``*.scale`` sidecars)."""
        arr = self._raw_array(name)
        if arr.dtype != np.float32:
            raise TypeError(f"{name}: want F32 got {arr.dtype}")
        return arr

    def scale_f32(self, name: str) -> np.ndarray:
        """Per-channel PCQ scale as native f32 ``[N]``.

        Prefers on-disk ``{name}.scale`` (F32). Falls back to encoding
        ``scale_channel`` / scalar ``scale`` lists — still f32, never upcasts
        the weight payload.
        """
        scale_name = f"{name}.scale"
        if self.has(scale_name):
            return self.f32_native(scale_name).reshape(-1)
        enc = self._encodings.get(name) or {}
        if enc.get("scale_channel") is not None:
            return np.asarray(enc["scale_channel"], dtype=np.float32).reshape(-1)
        if enc.get("scale") is not None:
            return np.asarray([enc["scale"]], dtype=np.float32)
        raise ValueError(f"{name}: missing PCQ scale")

    def _buf(self, name: str) -> tuple[dict, memoryview]:
        info = self._meta[name]
        o0, o1 = info["data_offsets"]
        return info, memoryview(self._mm)[self._data0 + o0 : self._data0 + o1]

    def _raw_array(self, name: str) -> np.ndarray:
        """Read tensor at **on-disk dtype**. BF16 stays uint16 bits via
        :meth:`bf16_bits`; this path raises on BF16 to block silent promote.
        """
        info, buf = self._buf(name)
        dt = info["dtype"]
        shape = info["shape"]
        if dt == "F32":
            return np.frombuffer(buf, dtype=np.float32).reshape(shape).copy()
        if dt == "F16":
            return np.frombuffer(buf, dtype=np.float16).reshape(shape).copy()
        if dt == "BF16":
            # Do not silently expand BF16→f32 (old behaviour blew precision).
            raise TypeError(
                f"{name}: BF16 — use bf16_bits() / dense_f16_bits(), "
                f"do not expand to f32"
            )
        if dt == "U8":
            return np.frombuffer(buf, dtype=np.uint8).reshape(shape).copy()
        if dt == "I8":
            return np.frombuffer(buf, dtype=np.int8).reshape(shape).copy()
        raise TypeError(f"{name}: unsupported dtype {dt}")

    def dense_f16_bits(self, name: str) -> np.ndarray:
        """Dense γ/bias → IEEE f16 **bits** (uint16), native read path.

        * ``BF16``: bit-cast promote via f32 **only for this small vector**
          (H≈4k), not for weight matrices.
        * ``F16``: native bits
        * ``F32``: down-convert to f16 bits
        """
        info = self._meta[name]
        dt = info["dtype"]
        if dt == "F16":
            return self.fp16(name).view(np.uint16).reshape(-1).copy()
        if dt == "F32":
            return f32_to_f16_bits(self.f32_native(name).reshape(-1))
        if dt == "BF16":
            u = self.bf16_bits(name).reshape(-1)
            f32 = (u.astype(np.uint32) << 16).view(np.float32)
            return f32_to_f16_bits(np.asarray(f32, dtype=np.float32))
        # PCQ dense with unexpected storage
        enc = self._encodings.get(name) or {}
        if enc.get("quant_dtype") == "dense":
            raise TypeError(
                f"{name}: dense quant but dtype={dt}; expected BF16/F16/F32"
            )
        raise TypeError(f"{name}: dense_f16_bits unsupported dtype {dt}")

    def f32(self, name: str, *, use_cache: bool = False) -> np.ndarray:
        """Optional full f32 dequant (default **no cache**).

        Prefer native readers + WH-I4 pack helpers. Full-matrix f32 is only for
        debug / tiny vectors — never pack 40 layers through this path.
        """
        if use_cache and name in self._f32_cache:
            return self._f32_cache[name]
        out = self._f32_uncached(name)
        if use_cache:
            self._f32_cache[name] = out
        return out

    def _f32_uncached(self, name: str) -> np.ndarray:
        enc = self._encodings.get(name)
        if enc is None:
            info = self._meta[name]
            dt = info["dtype"]
            if dt == "F32":
                return self.f32_native(name)
            if dt == "F16":
                return self.fp16(name).astype(np.float32)
            if dt == "BF16":
                u = self.bf16_bits(name)
                return (u.astype(np.uint32) << 16).view(np.float32).copy()
            raise TypeError(f"{name}: expected float, got {dt} (no quant encoding)")
        kind = enc.get("quant_dtype", "dense")
        if kind == "dense":
            info = self._meta[name]
            dt = info["dtype"]
            if dt == "F32":
                return self.f32_native(name)
            if dt == "F16":
                return self.fp16(name).astype(np.float32)
            if dt == "BF16":
                u = self.bf16_bits(name)
                return (u.astype(np.uint32) << 16).view(np.float32).copy()
            raise TypeError(f"{name}: dense dtype {dt}")

        packed = self.u8(name) if self.st_dtype(name) == "U8" else self._raw_array(name)
        scales = self.scale_f32(name)
        zp = int(enc.get("zero_point", 0))
        orig_shape = enc.get("shape")
        if kind == "ufixed8":
            q = packed.astype(np.float32)
            if scales.size == 1:
                return (q - zp) * float(scales.item())
            return (q - zp) * scales.reshape(-1, *([1] * (q.ndim - 1)))
        if kind == "ufixed4x2":
            if enc.get("scale_granularity") == "block":
                raise NotImplementedError(f"{name}: LPBQ block dequant")
            out_cols = None
            if orig_shape is not None and len(orig_shape) == 2:
                out_cols = int(orig_shape[1])
            return _dequant_ufixed4x2_numpy(
                packed, scales, zero_point=zp, out_cols=out_cols
            )
        raise ValueError(f"{name}: unsupported quant_dtype {kind}")


# ---------------------------------------------------------------------------
# Layout + pack
# ---------------------------------------------------------------------------


@dataclass
class Layout:
    cfg: Glm46vConfig
    layers: int
    weights: list[dict[str, tuple[int, int]]]
    # prefill io
    pf_resid: int
    pf_rope: int
    pf_norms: int
    pf_in: int
    pf_out: int
    # Prefill DSP lm_head token u32 (after C×H hidden dump at pf_in).
    pf_token_out: int
    # Host-written u32: residual row index for final RMS / lm_head handoff.
    # Right-padded short prompts use C_real-1 (not C-1). Offset sits just
    # after pf_token_out so packing never collides with norms/resid.
    pf_lm_token_row: int
    # decode io
    dc_hidden: int
    dc_pos: int
    dc_rope: int
    dc_norms: int
    dc_in: int
    dc_hidden_out: int
    # kv
    kv_capacity: int
    kv_width: int
    kv_kv_heads: int
    kv_layer_bytes: int
    # DSP lm_head (codes || nsum_neg || scale on a weight page); -1 = unset.
    lm_page: int = -1
    lm_codes_off: int = 0
    lm_nsum_off: int = 0
    lm_scale_off: int = 0

    @property
    def hidden(self) -> int:
        """Padded residual width used by VISA programs."""
        return self.cfg.hidden_pad

    @property
    def hidden_native(self) -> int:
        return self.cfg.hidden

    @property
    def head_dim(self) -> int:
        """Padded head dim (QUANT_ALIGN) used by VISA programs."""
        return self.cfg.head_dim_pad

    @property
    def heads(self) -> int:
        return self.cfg.heads

    @property
    def kv_heads(self) -> int:
        """Native GQA KV head count (not MHA-expanded)."""
        return self.cfg.kv_heads

    @property
    def intermediate(self) -> int:
        return self.cfg.intermediate_pad

    # Multi-part (ring): set by attach_weight_parts after pack.
    # part_first_page[p] = global page index of first weight page of part p;
    # part_first_page[num_parts] = one-past-last (sentinel).
    part_first_page: list[int] = field(default_factory=lambda: [0, 1])
    # Explicit [lo, hi) per part from capacity-fill pack (variable L/page).
    # Empty list falls back to fixed layers_per_part_val (legacy).
    part_layer_ranges: list[tuple[int, int]] = field(default_factory=list)
    layers_per_part_val: int = LAYERS_PER_PART

    @property
    def num_parts(self) -> int:
        n = len(self.part_first_page)
        return max(1, n - 1) if n >= 2 else 1

    @property
    def layers_per_part(self) -> int:
        """Nominal max layers/part (capacity-fill; for logs / env only)."""
        return int(self.layers_per_part_val)

    def part_layers(self, part: int) -> tuple[int, int]:
        """[layer_lo, layer_hi) for a layer-weight part (not lm_head-only)."""
        if self.part_layer_ranges:
            if part < 0 or part >= len(self.part_layer_ranges):
                raise IndexError(
                    f"part {part} out of range ranges={len(self.part_layer_ranges)}"
                )
            return self.part_layer_ranges[int(part)]
        lpp = self.layers_per_part
        lo = int(part) * lpp
        hi = min(lo + lpp, self.layers)
        return lo, hi

    def local_weights(self, part: int) -> list[dict[str, tuple[int, int]]]:
        """Per-layer proj map with **local** page indices for this part."""
        if not self.weights:
            return []
        lo, hi = self.part_layers(part)
        if lo >= hi:
            return []
        pbase = int(self.part_first_page[part]) if self.part_first_page else 0
        out: list[dict[str, tuple[int, int]]] = []
        for l in range(lo, hi):
            entry = self.weights[l]
            out.append(
                {name: (int(pg) - pbase, int(off)) for name, (pg, off) in entry.items()}
            )
        return out


def resolve_resident_window() -> int:
    """PagedPipeline resident_window (0=pin-all forbidden; default 2)."""
    raw = os.environ.get(
        "REFFT_GLM46V_RESIDENT_WINDOW", str(DEFAULT_RESIDENT_WINDOW)
    ).strip()
    try:
        w = int(raw)
    except ValueError:
        w = DEFAULT_RESIDENT_WINDOW
    if w <= 0:
        # Explicit pin-all refused for this model size.
        print(
            "[glm46v] warn: resident_window<=0 forced to "
            f"{DEFAULT_RESIDENT_WINDOW} (no pin-all)",
            flush=True,
        )
        return int(DEFAULT_RESIDENT_WINDOW)
    return w


def attach_weight_parts(
    lay: Layout,
    layer_map: list[dict[str, tuple[int, int]]],
    lm_meta: dict[str, Any],
) -> None:
    """Fill Layout multi-part fields from packed layer_map + lm_meta.

    One pipeline child per layer weight page; lm_head (own page) is a final
    child that only maps the lm_head weight — keeps ring peak ≈ max(part, lm).

    Capacity-fill pack yields a **variable** layer count per page; ranges are
    recovered from ``layer_map`` page indices (not a fixed ``LAYERS_PER_PART``).
    """
    lay.weights = layer_map
    layer_pages = (
        sorted({int(pg) for e in layer_map for pg, _ in e.values()})
        if layer_map
        else []
    )
    # page -> [lo, hi)
    page_ranges: dict[int, list[int]] = {}
    for l, entry in enumerate(layer_map):
        if not entry:
            continue
        pg = int(next(iter(entry.values()))[0])
        if pg not in page_ranges:
            page_ranges[pg] = [l, l + 1]
        else:
            page_ranges[pg][1] = l + 1
    ranges: list[tuple[int, int]] = []
    max_lpp = 0
    for pg in layer_pages:
        lo, hi = page_ranges.get(pg, [0, 0])
        ranges.append((int(lo), int(hi)))
        max_lpp = max(max_lpp, int(hi) - int(lo))
    lm_page = int(lm_meta.get("page", -1))
    part_first = list(layer_pages)
    if lm_page >= 0 and lm_page not in layer_pages:
        part_first.append(lm_page)
        part_first.append(lm_page + 1)
        ranges.append((int(lay.layers), int(lay.layers)))  # lm-only: empty
    elif layer_pages:
        part_first.append(layer_pages[-1] + 1)
    else:
        part_first = [0, 0]
    lay.part_first_page = part_first
    lay.part_layer_ranges = ranges
    lay.layers_per_part_val = max_lpp if max_lpp > 0 else LAYERS_PER_PART
    lay.lm_page = lm_page
    if lm_page >= 0:
        lay.lm_codes_off = int(lm_meta.get("codes_off", 0))
        lay.lm_nsum_off = int(lm_meta.get("nsum_off") or lm_meta.get("side_off") or 0)
        lay.lm_scale_off = int(lm_meta.get("scale_off") or lm_meta.get("side_off") or 0)


def part_weight_global_ids(
    weight_ids: Sequence[int],
    lay: Layout,
    part: int,
) -> list[int]:
    """Global ResourceSession page ids for one pipeline child."""
    if part < 0 or part >= lay.num_parts:
        raise IndexError(f"part {part} out of range num_parts={lay.num_parts}")
    p0 = int(lay.part_first_page[part])
    p1 = int(lay.part_first_page[part + 1])
    out = []
    for g in range(p0, p1):
        if g < 0 or g >= len(weight_ids):
            raise IndexError(
                f"part {part} global page {g} not in weight_ids (n={len(weight_ids)})"
            )
        out.append(int(weight_ids[g]))
    if not out:
        raise RuntimeError(f"part {part} has no weight pages")
    return out


def is_lm_head_only_part(lay: Layout, part: int) -> bool:
    """True when this child only maps the lm_head page (no transformer layers)."""
    lo, hi = lay.part_layers(part)
    if lo < hi:
        return False
    return lay.lm_page >= 0 and int(lay.part_first_page[part]) == int(lay.lm_page)


def make_layouts(
    cfg: Glm46vConfig,
    layers: int,
    tokens: int,
    new_tokens: int,
    *,
    kv_tokens: int | None = None,
) -> Layout:
    """Build IO + KV layout.

    ``tokens`` sizes the **prefill IO window** (resid/rope for one chunk of
    real length ``tokens`` — never pad a tail chunk to :data:`PREFILL_CHUNK`).

    ``kv_tokens`` (default ``tokens + new_tokens``) sizes the KV capacity so a
    multi-chunk prefill of a long prompt still covers the full sequence.
    """
    # All io / kv extents use *padded* geometry so Quant width is always
    # a multiple of QUANT_ALIGN on the DSP.
    H, hd = cfg.hidden_pad, cfg.head_dim_pad
    resid = tokens * H * 2
    rope = tokens * hd * 2
    # Sandwich γ (4×H) + Q/K/V bias per layer | final γ
    per = cfg.gamma_bytes_per_layer() + cfg.bias_bytes_per_layer()
    norms = layers * per + H * 2
    pf_in = resid + rope + norms
    pf_out = tokens * H * 2
    # Token u32 from DSP lm_head sits just after the C hidden rows.
    pf_token_out = pf_in + pf_out
    # Host selects which residual row feeds final RMS / lm_head (C_real-1).
    pf_lm_token_row = pf_token_out + 4

    dc_h = H * 2
    dc_pos = dc_h
    dc_rope = dc_pos + 4
    dc_norms = dc_rope + hd * 2
    dc_in = dc_norms + layers * per + H * 2
    dc_hout = dc_in

    kv_src = int(kv_tokens) if kv_tokens is not None else (tokens + new_tokens)
    if kv_src < tokens:
        raise ValueError(f"kv_tokens={kv_src} < tokens={tokens}")
    kv_cap = ((kv_src + KV_TILE - 1) // KV_TILE) * KV_TILE
    if kv_cap == 0:
        kv_cap = KV_TILE
    # Native GQA: kv_heads stay at cfg.kv_heads (8 for GLM-4.6V-Flash), not expanded.
    kv_w = cfg.kv_width_pad
    kv_heads = cfg.kv_heads
    code = kv_cap * kv_w
    scale = kv_cap * kv_heads * 4
    layer_b = 2 * (code + scale)

    return Layout(
        cfg=cfg,
        layers=layers,
        weights=[],
        pf_resid=resid,
        pf_rope=rope,
        pf_norms=norms,
        pf_in=pf_in,
        pf_out=pf_out,
        pf_token_out=pf_token_out,
        pf_lm_token_row=pf_lm_token_row,
        dc_hidden=dc_h,
        dc_pos=dc_pos,
        dc_rope=dc_rope,
        dc_norms=dc_norms,
        dc_in=dc_in,
        dc_hidden_out=dc_hout,
        kv_capacity=kv_cap,
        kv_width=kv_w,
        kv_kv_heads=kv_heads,
        kv_layer_bytes=layer_b,
    )


def pad_heads_rope(w: np.ndarray, heads: int, hd: int, hd_pad: int) -> np.ndarray:
    """Pad each head for half-split RoPE: [heads*hd, K] → [heads*hd_pad, K].

    Physical layout per head (hd_pad >= hd, both even)::

        [x[0:hd/2] | 0… | x[hd/2:hd] | 0…]

    Contiguous ``[x | 0]`` padding is **wrong**: kRopeFp16 uses half=hd_pad/2, so
    the second half would be all zeros and destroy rotation. See
    :func:`fill_rope_table` (``logical_head_dim``).
    """
    if hd_pad < hd or hd % 2 or hd_pad % 2:
        raise ValueError(f"pad_heads_rope hd={hd} hd_pad={hd_pad}")
    k = int(w.shape[1])
    x = w.reshape(heads, hd, k)
    out = np.zeros((heads, hd_pad, k), dtype=w.dtype)
    half = hd // 2
    half_p = hd_pad // 2
    out[:, :half, :] = x[:, :half, :]
    out[:, half_p : half_p + half, :] = x[:, half:, :]
    return out.reshape(heads * hd_pad, k)


# Backward-compatible name used by debug scripts.
_pad_heads_nk = pad_heads_rope


def pad_o_proj_k_rope(
    w: np.ndarray, heads: int, hd: int, hd_pad: int, hidden: int
) -> np.ndarray:
    """Pad o_proj K (input) dim with the same RoPE-interleaved head layout.

    ``w`` is native ``[hidden, heads*hd]`` → ``[hidden, heads*hd_pad]``.
    """
    if w.shape != (hidden, heads * hd):
        raise ValueError(f"o_proj shape {w.shape} != ({hidden}, {heads * hd})")
    x = w.reshape(hidden, heads, hd)
    out = np.zeros((hidden, heads, hd_pad), dtype=w.dtype)
    half = hd // 2
    half_p = hd_pad // 2
    out[:, :, :half] = x[:, :, :half]
    out[:, :, half_p : half_p + half] = x[:, :, half:]
    return out.reshape(hidden, heads * hd_pad)


def rms_gamma_pad(gamma: np.ndarray, hidden_native: int, hidden_pad: int) -> np.ndarray:
    """Pad RMSNorm γ and correct the mean-length bias from zero-padding.

    RMS over padded width under-scales by ``sqrt(H_native/H_pad)`` when the pad
    lanes are zero. Multiply native γ by that factor so the effective norm
    matches the unpadded model.
    """
    g = np.asarray(gamma, dtype=np.float32).reshape(-1)
    if g.size != hidden_native:
        raise ValueError(f"gamma len {g.size} != hidden {hidden_native}")
    if hidden_pad < hidden_native:
        raise ValueError("hidden_pad < hidden_native")
    scale = math.sqrt(float(hidden_native) / float(hidden_pad))
    return pad_vec(g * scale, hidden_pad, fill=0.0)


def pack_text_weights(
    pkg: SafeTensorsRepo,
    cfg: Glm46vConfig,
    layers: int,
    workers: int = 1,
    layout: str = "wh",
) -> tuple[list[bytes], list[dict[str, tuple[int, int]]], dict[str, int]]:
    """Pack projections into ring pages (WH-I4 or row-major).

    **Precision**: reads PCQ weights as native ``U8`` + ``F32`` scale — never
    expands a full weight matrix to f32. Default ``workers=1`` keeps peak RSS
    ≈ one page (~0.8 GiB) + one projection.

    ``layout``:

      * ``wh`` (default): strip-major WH-I4 for dual-buffer HMX Loop
      * ``wh_dual`` / ``dual``: dual-interleaved WH-I4 for DeepK dual-ACC
      * ``rm`` / ``row_major``: planar zp8 int4 for v0.6.3 LinearColumnProj
    """
    del workers  # sequential only — parallel dequant was the OOM path
    pages: list[bytearray] = [bytearray()]
    layer_map: list[dict[str, tuple[int, int]]] = []
    H, Hp = cfg.hidden, cfg.hidden_pad
    hd, hdp = cfg.head_dim, cfg.head_dim_pad
    I, Ip = cfg.intermediate, cfg.intermediate_pad
    qw, qwp = cfg.q_width, cfg.q_width_pad
    kvp = cfg.kv_width_pad  # native GQA padded width
    lay = str(layout).lower()
    use_rm = lay in ("rm", "row_major", "planar")
    use_dual = lay in ("wh_dual", "dual", "dual_interleaved")
    if use_rm:
        pack_fn = pack_projection_row_major
    elif use_dual:
        pack_fn = pack_projection_wh_i4_dual
    else:
        pack_fn = pack_projection_wh_i4
    shapes_pad = {
        "q": (qwp, Hp),
        "k": (kvp, Hp),
        "v": (kvp, Hp),
        "o": (Hp, qwp),
        "gate": (Ip, Hp),
        "up": (Ip, Hp),
        "down": (Hp, Ip),
    }

    def pack_one(layer: int, proj: str, gate_up_cache: dict[str, Any]) -> bytes:
        n, k = shapes_pad[proj]
        if proj in ("gate", "up"):
            key = f"model.language_model.layers.{layer}.mlp.gate_up_proj.weight"
            # Fused [2I,H] U8 — convert once, split, pad each half to [Ip,Hp].
            if "pair" not in gate_up_cache:
                c_full, s_full = pcq_weight_to_i4(pkg, key, n_pad=2 * I, k_pad=H)
                mid = I
                gate_up_cache["pair"] = (c_full, s_full, mid)
            c_full, s_full, mid = gate_up_cache["pair"]
            if proj == "gate":
                c_n, s_n = c_full[:mid], s_full[:mid]
            else:
                c_n, s_n = c_full[mid : 2 * mid], s_full[mid : 2 * mid]
            codes = np.zeros((n, k), dtype=np.int8)
            sc = np.full((n,), 1e-8, dtype=np.float32)
            codes[: c_n.shape[0], : c_n.shape[1]] = c_n[:, : min(c_n.shape[1], k)]
            sc[: s_n.shape[0]] = s_n
        elif proj == "down":
            key = f"model.language_model.layers.{layer}.mlp.down_proj.weight"
            codes, sc = pcq_weight_to_i4(pkg, key, n_pad=n, k_pad=k)
        else:
            key = f"model.language_model.layers.{layer}.self_attn.{proj}_proj.weight"
            codes, sc = pcq_weight_to_i4(pkg, key, n_pad=n, k_pad=k)
        return pack_fn(codes, sc)

    def seal_page() -> None:
        """Pad current page to 2 MiB so rpcmem size == payload."""
        cur = len(pages[-1])
        if cur == 0:
            return
        pad = _align_up(cur, WEIGHT_PAGE_ALIGN_BYTES) - cur
        if pad:
            pages[-1].extend(b"\x00" * pad)

    def pack_layer_blob(layer: int) -> tuple[bytearray, dict[str, int]]:
        """Pack one layer's projs into a contiguous blob; return (blob, local_offs)."""
        blob = bytearray()
        offs: dict[str, int] = {}
        gate_up_cache: dict[str, Any] = {}
        for proj in PROJ_ORDER:
            piece = pack_one(layer, proj, gate_up_cache)
            offs[proj] = len(blob)
            blob.extend(piece)
            del piece
        gate_up_cache.clear()
        return blob, offs

    print(
        f"[glm46v] VISA pad: H {H}→{Hp} hd {hd}→{hdp} "
        f"I {I}→{Ip} qw {qw}→{qwp} kvh={cfg.kv_heads} kvp={kvp} "
        f"gqa_group={cfg.group} page_fill=[{PAGE_SOFT_MIN >> 20},{PAGE_LIMIT >> 20}]MiB "
        f"sdpa_scale=1/sqrt({hd}) "
        f"layout={'rm' if use_rm else ('wh_dual' if use_dual else 'wh')} "
        f"(native U8+F32 scale → WH-I4, no f32 expand)",
        flush=True,
    )
    # Production path: capacity-fill layers, then append lm_head as its own
    # page (standalone child). Opportunistic share of the last layer page only
    # when residual capacity already fits codes + sideband (no force-colocate).
    print("[glm46v] pack lm_head (native U8+F32 → i8)…", flush=True)
    lm_blob = pack_lm_head_int8(pkg, cfg)
    lm_need = len(lm_blob)
    if lm_need >= PAGE_LIMIT:
        raise RuntimeError(f"lm_head {lm_need} B alone exceeds PAGE_LIMIT={PAGE_LIMIT}")

    t_pack0 = time.time()
    page_layer_counts: list[int] = [0]

    def _seal_current(after_layer: int) -> None:
        sealed = len(pages[-1])
        seal_page()
        if sealed < PAGE_SOFT_MIN:
            print(
                f"[glm46v] warn: sealed page {len(pages) - 1} "
                f"{sealed / (1 << 20):.1f} MiB < soft_min "
                f"{PAGE_SOFT_MIN >> 20} MiB (layers={page_layer_counts[-1]})",
                flush=True,
            )
        else:
            print(
                f"[glm46v] pack sealed page {len(pages) - 1} "
                f"{len(pages[-1]) / (1 << 20):.1f} MiB "
                f"layers={page_layer_counts[-1]} "
                f"(after layer {after_layer})",
                flush=True,
            )
        pages.append(bytearray())
        page_layer_counts.append(0)

    for l in range(layers):
        t_l0 = time.time()
        layer_blob, local_offs = pack_layer_blob(l)
        need = len(layer_blob)
        if need > PAGE_LIMIT:
            raise RuntimeError(
                f"layer {l} alone is {need} B > PAGE_LIMIT={PAGE_LIMIT}; "
                f"geometry too large for 1 GiB page"
            )
        if pages[-1] and len(pages[-1]) + need > PAGE_LIMIT:
            _seal_current(after_layer=l - 1)
        base = len(pages[-1])
        pages[-1].extend(layer_blob)
        del layer_blob
        entry = {
            proj: (len(pages) - 1, base + int(off)) for proj, off in local_offs.items()
        }
        layer_map.append(entry)
        page_layer_counts[-1] += 1
        if (l % 4) == 0 or l + 1 == layers:
            print(
                f"[glm46v] pack layer {l + 1}/{layers} "
                f"{(time.time() - t_l0) * 1000:.0f} ms "
                f"page={len(pages) - 1} cur={len(pages[-1]) / (1 << 20):.1f} MiB "
                f"L_on_page={page_layer_counts[-1]}",
                flush=True,
            )

    # Attach lm_head. HVX vrmpy requires codes_off % 128 == 0.
    _lm_codes_align = 128

    def _pad_page_for_lm(page: bytearray) -> int:
        pad = (-len(page)) % _lm_codes_align
        if pad:
            page.extend(b"\x00" * pad)
        return len(page)

    if not pages[-1]:
        raise RuntimeError("pack produced empty last page before lm_head")
    need_with_pad = lm_need + ((-len(pages[-1])) % _lm_codes_align)
    if len(pages[-1]) + need_with_pad <= PAGE_LIMIT:
        lm_page = len(pages) - 1
        lm_codes_off = _pad_page_for_lm(pages[-1])
        pages[-1].extend(lm_blob)
        print(
            f"[glm46v] lm_head on last layer page {lm_page} "
            f"(layers={page_layer_counts[-1]} + lm_head; "
            f"codes_off={lm_codes_off}; "
            f"{len(pages[-1]) / (1 << 20):.1f} MiB)",
            flush=True,
        )
    else:
        seal_page()
        if pages[-1] and len(pages[-1]) < PAGE_SOFT_MIN:
            print(
                f"[glm46v] warn: last layer page {len(pages) - 1} "
                f"{len(pages[-1]) / (1 << 20):.1f} MiB < soft_min "
                f"{PAGE_SOFT_MIN >> 20} MiB (layers={page_layer_counts[-1]})",
                flush=True,
            )
        pages.append(bytearray())
        page_layer_counts.append(0)
        lm_page = len(pages) - 1
        lm_codes_off = _pad_page_for_lm(pages[-1])
        pages[-1].extend(lm_blob)
        print(
            f"[glm46v] lm_head standalone page {lm_page} "
            f"({lm_need / (1 << 20):.1f} MiB)",
            flush=True,
        )
    lm_side_off = lm_codes_off + LM_HEAD_VOCAB_PAD * Hp
    lm_nsum_off = lm_side_off
    lm_scale_off = lm_side_off
    lm_meta = {
        "page": lm_page,
        "codes_off": lm_codes_off,
        "side_off": lm_side_off,
        "nsum_off": lm_nsum_off,
        "scale_off": lm_scale_off,
        "vocab": cfg.vocab,
        "vocab_pad": LM_HEAD_VOCAB_PAD,
        "k": Hp,
        "tile_rows": LM_HEAD_TILE_ROWS,
        "sideband_tile_major": 1,
        "bytes": len(lm_blob),
    }
    seal_page()
    # Convert page-by-page to bytes so we don't double peak (bytearray+bytes).
    out_pages: list[bytes] = []
    for i, p in enumerate(pages):
        if not p:
            continue
        out_pages.append(bytes(p))
        pages[i] = bytearray()  # release
    sizes_mib = [round(len(p) / (1 << 20), 2) for p in out_pages]
    under_min = [
        (i, s)
        for i, s in enumerate(sizes_mib)
        if s * (1 << 20) < PAGE_SOFT_MIN and s > 0
    ]
    print(
        f"[glm46v] lm_head int8 page={lm_page} codes_off={lm_codes_off} "
        f"side_off={lm_side_off} V={cfg.vocab}→{LM_HEAD_VOCAB_PAD} K={Hp} "
        f"tile={LM_HEAD_TILE_ROWS} "
        f"n_tiles={LM_HEAD_VOCAB_PAD // LM_HEAD_TILE_ROWS} "
        f"({lm_meta['bytes'] / 1e6:.1f} MB)",
        flush=True,
    )
    print(
        f"[glm46v] weight pages (capacity-fill ≤{PAGE_LIMIT >> 20}MiB "
        f"soft≥{PAGE_SOFT_MIN >> 20}MiB, L/page={page_layer_counts}): "
        f"{sizes_mib} MiB "
        f"total={sum(len(p) for p in out_pages) / (1 << 20):.1f} MiB "
        f"pack_wall={time.time() - t_pack0:.1f}s",
        flush=True,
    )
    return out_pages, layer_map, lm_meta


# ---------------------------------------------------------------------------
# Server-side packed weight bins (qwen3/local.py pattern)
# ---------------------------------------------------------------------------
#
# Pack once → write page_N.bin + metadata.json (host + server). Later runs
# only re-check quant metadata SHA-256 + geometry; on match, repo_to_page the
# existing server bins (no host repack, no re-upload).


def quant_metadata_sha256(source: str) -> str:
    """SHA-256 of ``refft_quantization_metadata.json`` (empty if missing)."""
    meta = os.path.join(source, "refft_quantization_metadata.json")
    if not os.path.isfile(meta):
        return ""
    h = hashlib.sha256()
    with open(meta, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _legacy_mtime_cache_key(cfg: Glm46vConfig, layers: int, source: str) -> str:
    """Pre-hash key form ``…_t{mtime}`` still on some devices."""
    src = os.path.abspath(source) if source else "fp"
    base = os.path.basename(src.rstrip("/")) or "src"
    mtime = 0
    meta = os.path.join(src, "refft_quantization_metadata.json")
    st_path = os.path.join(src, "model.safetensors")
    for p in (meta, st_path):
        try:
            mtime = max(mtime, int(os.path.getmtime(p)))
        except OSError:
            pass
    return (
        f"v{PACK_BIN_VERSION}_L{layers}_H{cfg.hidden_pad}"
        f"_hd{cfg.head_dim_pad}_kv{cfg.kv_heads}_{base}_t{mtime}"
    )


def pack_cache_key(
    cfg: Glm46vConfig, layers: int, source: str, layout: str = "wh"
) -> str:
    """Stable cache id for pack geometry + quant source + weight layout.

    Uses quant-metadata content hash (12 hex) when present so rebuilds of the
    PCQ export invalidate the key; falls back to mtime of safetensors.
    ``layout`` is ``wh`` (strip), ``wh_dual`` (DeepK), or ``rm`` (column-proj).
    """
    src = os.path.abspath(source) if source else "fp"
    base = os.path.basename(src.rstrip("/")) or "src"
    raw = str(layout).lower()
    if raw in ("rm", "row_major", "planar"):
        lay = "rm"
    elif raw in ("wh_dual", "dual", "dual_interleaved"):
        lay = "wh_dual"
    else:
        lay = "wh"
    qh = quant_metadata_sha256(src)
    if qh:
        tag = qh[:12]
    else:
        return _legacy_mtime_cache_key(cfg, layers, source) + f"_{lay}"
    # Page fill size is part of the pack geometry (ring map cost / part count).
    pl_mib = int(PAGE_LIMIT) >> 20
    return (
        f"v{PACK_BIN_VERSION}_L{layers}_H{cfg.hidden_pad}"
        f"_hd{cfg.head_dim_pad}_kv{cfg.kv_heads}_{base}_{tag}_{lay}"
        f"_p{pl_mib}"
    )


def _server_bin_dir(key: str) -> str:
    root = os.environ.get("REFFT_GLM46V_BIN_DIR", DEFAULT_SERVER_BIN_DIR)
    return os.path.join(root, key)


def _host_bin_dir(key: str) -> str:
    root = os.environ.get("REFFT_GLM46V_HOST_BIN_DIR", DEFAULT_HOST_BIN_DIR)
    return os.path.join(root, key)


def _host_manifest_path(key: str) -> str:
    """Legacy path kept as alias of host metadata.json."""
    return os.path.join(_host_bin_dir(key), "metadata.json")


def _host_legacy_manifest_path(key: str) -> str:
    return os.path.join(_host_bin_dir(key), "manifest.json")


def _weight_map_to_json(
    layer_map: list[dict[str, tuple[int, int]]],
) -> list[dict[str, list[int]]]:
    return [
        {p: [int(pg), int(off)] for p, (pg, off) in row.items()} for row in layer_map
    ]


def _weight_map_from_json(
    raw: list[dict[str, list[int]]],
) -> list[dict[str, tuple[int, int]]]:
    return [{p: (int(v[0]), int(v[1])) for p, v in row.items()} for row in raw]


def _proj_tensor_specs(cfg: Glm46vConfig) -> dict[str, dict[str, Any]]:
    """Per-projection dtype/layout/shape for the packed WH-I4 index."""
    H, Hp = cfg.hidden, cfg.hidden_pad
    hd, hdp = cfg.head_dim, cfg.head_dim_pad
    I, Ip = cfg.intermediate, cfg.intermediate_pad
    qw, qwp = cfg.q_width, cfg.q_width_pad
    kvp = cfg.kv_width_pad
    return {
        "q": {
            "dtype": "wh_i4",
            "layout": "wh_tile32",
            "shape": [qwp, Hp],
            "native_shape": [qw, H],
        },
        "k": {
            "dtype": "wh_i4",
            "layout": "wh_tile32",
            "shape": [kvp, Hp],
            "native_shape": [cfg.kv_heads * hd, H],
        },
        "v": {
            "dtype": "wh_i4",
            "layout": "wh_tile32",
            "shape": [kvp, Hp],
            "native_shape": [cfg.kv_heads * hd, H],
        },
        "o": {
            "dtype": "wh_i4",
            "layout": "wh_tile32",
            "shape": [Hp, qwp],
            "native_shape": [H, qw],
        },
        "gate": {
            "dtype": "wh_i4",
            "layout": "wh_tile32",
            "shape": [Ip, Hp],
            "native_shape": [I, H],
        },
        "up": {
            "dtype": "wh_i4",
            "layout": "wh_tile32",
            "shape": [Ip, Hp],
            "native_shape": [I, H],
        },
        "down": {
            "dtype": "wh_i4",
            "layout": "wh_tile32",
            "shape": [Hp, Ip],
            "native_shape": [H, I],
        },
    }


def _build_tensor_index(
    cfg: Glm46vConfig,
    layers: int,
    layer_map: list[dict[str, tuple[int, int]]],
    lm_meta: dict[str, int],
) -> list[dict[str, Any]]:
    """Flat name → page/offset/dtype/layout/shape index for packed bins."""
    specs = _proj_tensor_specs(cfg)
    out: list[dict[str, Any]] = []
    for li, entry in enumerate(layer_map):
        for proj in PROJ_ORDER:
            if proj not in entry:
                continue
            pg, off = entry[proj]
            sp = specs[proj]
            out.append(
                {
                    "name": f"layers.{li}.{proj}",
                    "page": int(pg),
                    "offset": int(off),
                    "dtype": sp["dtype"],
                    "layout": sp["layout"],
                    "shape": list(sp["shape"]),
                    "native_shape": list(sp["native_shape"]),
                }
            )
    out.append(
        {
            "name": "lm_head",
            "page": int(lm_meta["page"]),
            "offset": int(lm_meta["codes_off"]),
            "dtype": "i8_per_token",
            "layout": "row_major_codes_sideband",
            "shape": [
                int(lm_meta.get("vocab", cfg.vocab)),
                int(lm_meta.get("k", cfg.hidden_pad)),
            ],
            "side_off": int(lm_meta.get("side_off", lm_meta.get("nsum_off", 0))),
            "tile_rows": int(lm_meta.get("tile_rows", LM_HEAD_TILE_ROWS)),
            "bytes": int(lm_meta.get("bytes", 0)),
        }
    )
    return out


def _ensure_server_parent_dir(server_dir: str) -> None:
    """Best-effort mkdir on the device (FileRepo does not create parents)."""
    import subprocess

    # IQ-9075 ubuntu: ssh mkdir. sm8850: adb shell mkdir.
    remote = os.environ.get("REFFT_REMOTE_HOST", "root@10.10.0.213")
    if "151" in remote.split("@")[-1].split(".")[-1] or remote.endswith(".151"):
        raise RuntimeError(
            f"REFUSED: REFFT_REMOTE_HOST must not target 151 (got {remote!r}); "
            f"use root@10.10.0.213"
        )
    try:
        import shutil as _shutil

        _pw = os.environ.get("REFFT_SSH_PASSWORD", "oelinux123")
        if _shutil.which("sshpass"):
            _cmd = [
                "sshpass",
                "-p",
                _pw,
                "ssh",
                "-o",
                "StrictHostKeyChecking=accept-new",
                "-o",
                "ConnectTimeout=5",
                remote,
                f"mkdir -p {server_dir}",
            ]
        else:
            _cmd = [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "StrictHostKeyChecking=accept-new",
                "-o",
                "ConnectTimeout=5",
                remote,
                f"mkdir -p {server_dir}",
            ]
        subprocess.run(_cmd, check=False, capture_output=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        pass
    adb = os.environ.get("ADB") or "adb"
    try:
        subprocess.run(
            [adb, "shell", "mkdir", "-p", server_dir],
            check=False,
            capture_output=True,
            timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired):
        pass


def _write_json_host_and_server(
    sess: ResourceSession,
    host_path: str,
    server_path: str,
    obj: dict[str, Any],
) -> None:
    """Write the same JSON to host disk and server-local path via repo_write."""
    blob = json.dumps(obj, indent=2, sort_keys=True).encode("utf-8")
    os.makedirs(os.path.dirname(host_path), exist_ok=True)
    with open(host_path, "wb") as f:
        f.write(blob)
    # Keep legacy manifest.json name as a hardlink/copy for older tools.
    legacy = os.path.join(os.path.dirname(host_path), "manifest.json")
    if os.path.abspath(legacy) != os.path.abspath(host_path):
        with open(legacy, "wb") as f:
            f.write(blob)
    try:
        rid, _ = sess.repo_open(server_path, writable=True)
        try:
            sess.repo_write(rid, 0, blob)
            sess.repo_save(rid)
        finally:
            sess.repo_close(rid)
    except DeviceError as e:
        print(f"[glm46v] warn: could not write server {server_path}: {e}", flush=True)


def build_bin_metadata(
    *,
    key: str,
    layers: int,
    cfg: Glm46vConfig,
    source: str,
    server_dir: str,
    page_paths: Sequence[str],
    page_sizes: Sequence[int],
    layer_map: list[dict[str, tuple[int, int]]],
    lm_meta: dict[str, int],
    layout: str = "wh",
) -> dict[str, Any]:
    """Full pack index: geometry, quant hash, tensor name→offset table."""
    src = os.path.abspath(source) if source else ""
    raw = str(layout).lower()
    if raw in ("rm", "row_major", "planar"):
        lay = "rm"
    elif raw in ("wh_dual", "dual", "dual_interleaved"):
        lay = "wh_dual"
    else:
        lay = "wh"
    return {
        "version": PACK_BIN_VERSION,
        "key": key,
        "layout": lay,
        "layers": layers,
        "hidden": cfg.hidden,
        "hidden_pad": cfg.hidden_pad,
        "head_dim": cfg.head_dim,
        "head_dim_pad": cfg.head_dim_pad,
        "heads": cfg.heads,
        "kv_heads": cfg.kv_heads,
        "intermediate": cfg.intermediate,
        "intermediate_pad": cfg.intermediate_pad,
        "vocab": cfg.vocab,
        "source": src,
        "quant_metadata_sha256": quant_metadata_sha256(src) if src else "",
        "server_dir": server_dir,
        "page_paths": list(page_paths),
        "page_sizes": [int(x) for x in page_sizes],
        "weight_map": _weight_map_to_json(layer_map),
        "lm_meta": {k: int(v) for k, v in lm_meta.items()},
        "tensors": _build_tensor_index(cfg, layers, layer_map, lm_meta),
    }


def _stamp_metadata_alias(
    sess: ResourceSession,
    *,
    src_key: str,
    dst_key: str,
    layers: int,
    cfg: Glm46vConfig,
    source: str,
    layer_map: list[dict[str, tuple[int, int]]],
    lm_meta: dict[str, int],
) -> None:
    """Write hash-keyed metadata that reuses existing server page_*.bin paths.

    Used when a legacy ``…_t{mtime}`` bin directory is still valid: no
    re-upload of ~200 MB pages, only a small metadata.json under the new key.
    """
    src_man = _load_bin_metadata(src_key)
    if src_man is None:
        return
    page_paths = list(src_man.get("page_paths") or [])
    page_sizes = [int(x) for x in (src_man.get("page_sizes") or [])]
    if not page_paths:
        return
    # Prefer the existing server_dir of the source bins (pages stay put).
    server_dir = str(src_man.get("server_dir") or _server_bin_dir(src_key))
    meta = build_bin_metadata(
        key=dst_key,
        layers=layers,
        cfg=cfg,
        source=source,
        server_dir=server_dir,
        page_paths=page_paths,
        page_sizes=page_sizes,
        layer_map=layer_map,
        lm_meta=lm_meta,
    )
    host_meta = _host_manifest_path(dst_key)
    # Also refresh source metadata with hash so future legacy loads are strict.
    _write_json_host_and_server(sess, host_meta, f"{server_dir}/metadata.json", meta)
    print(
        f"[glm46v] stamped metadata alias {src_key} → {dst_key} "
        f"(hash={meta['quant_metadata_sha256'][:12]}, no bin re-upload)",
        flush=True,
    )


def save_weight_bins(
    sess: ResourceSession,
    pages: Sequence[bytes],
    layer_map: list[dict[str, tuple[int, int]]],
    lm_meta: dict[str, int],
    *,
    key: str,
    layers: int,
    cfg: Glm46vConfig,
    source: str,
    layout: str = "wh",
) -> str:
    """Upload packed pages once + write host/server ``metadata.json``.

    Subsequent runs only validate ``quant_metadata_sha256`` + geometry and
    ``repo_to_page`` existing bins — no re-pack, no re-upload.
    """
    server_dir = _server_bin_dir(key)
    host_meta = _host_manifest_path(key)
    os.makedirs(os.path.dirname(host_meta), exist_ok=True)
    _ensure_server_parent_dir(server_dir)

    page_paths: list[str] = []
    page_sizes: list[int] = []
    t0 = time.time()
    # repo_write only grows files — must delete previous page_*.bin or a
    # smaller rewrite leaves a stale larger file (size mismatch forever).
    try:
        import shutil as _shutil

        remote = os.environ.get("REFFT_REMOTE_HOST", "root@10.10.0.213")
        _pw = os.environ.get("REFFT_SSH_PASSWORD", "oelinux123")
        rm_cmd = f"rm -f {server_dir}/page_*.bin"
        if _shutil.which("sshpass"):
            subprocess.run(
                [
                    "sshpass",
                    "-p",
                    _pw,
                    "ssh",
                    "-o",
                    "StrictHostKeyChecking=accept-new",
                    "-o",
                    "ConnectTimeout=8",
                    remote,
                    rm_cmd,
                ],
                check=False,
                capture_output=True,
                timeout=30,
            )
        else:
            subprocess.run(
                [
                    "ssh",
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "StrictHostKeyChecking=accept-new",
                    "-o",
                    "ConnectTimeout=8",
                    remote,
                    rm_cmd,
                ],
                check=False,
                capture_output=True,
                timeout=30,
            )
    except (OSError, subprocess.TimeoutExpired):
        pass
    for i, blob in enumerate(pages):
        path = f"{server_dir}/page_{i}.bin"
        page_paths.append(path)
        page_sizes.append(len(blob))
        print(f"[glm46v] upload bin {path} ({len(blob) / 1e6:.1f} MB)…", flush=True)
        rid, _ = sess.repo_open(path, writable=True)
        try:
            sess.repo_write(rid, 0, blob)
            sess.repo_save(rid)
        finally:
            sess.repo_close(rid)

    meta = build_bin_metadata(
        key=key,
        layers=layers,
        cfg=cfg,
        source=source,
        server_dir=server_dir,
        page_paths=page_paths,
        page_sizes=page_sizes,
        layer_map=layer_map,
        lm_meta=lm_meta,
        layout=layout,
    )
    server_meta = f"{server_dir}/metadata.json"
    _write_json_host_and_server(sess, host_meta, server_meta, meta)
    print(
        f"[glm46v] saved {len(pages)} page bin(s) + metadata "
        f"layout={meta['layout']} "
        f"hash={meta['quant_metadata_sha256'][:12] or 'none'} "
        f"({time.time() - t0:.1f}s) host={host_meta}",
        flush=True,
    )
    return host_meta


def _load_bin_metadata(key: str) -> dict[str, Any] | None:
    """Load host metadata.json (or legacy manifest.json)."""
    for path in (_host_manifest_path(key), _host_legacy_manifest_path(key)):
        if not os.path.isfile(path):
            continue
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            print(f"[glm46v] bin metadata unreadable {path}: {e}", flush=True)
            return None
    return None


def try_load_weight_bins(
    sess: ResourceSession,
    *,
    key: str,
    layers: int,
    cfg: Glm46vConfig,
    source: str = "",
) -> tuple[list[int], list[dict[str, tuple[int, int]]], dict[str, int]] | None:
    """Load weight pages from server bins if metadata hash + sizes match.

    Gate: ``quant_metadata_sha256`` must equal the live quant export hash
    (when both are available). Geometry/version must match. Server page sizes
    must match the index. On success: ``repo_to_page`` only — no pack/upload.

    Returns ``(weight_ids, layer_map, lm_meta)`` or ``None`` to force repack.
    """
    man = _load_bin_metadata(key)
    if man is None:
        return None

    if (
        int(man.get("version", -1)) != PACK_BIN_VERSION
        or int(man.get("layers", -1)) != layers
        or int(man.get("hidden_pad", -1)) != cfg.hidden_pad
        or int(man.get("head_dim_pad", -1)) != cfg.head_dim_pad
        or int(man.get("kv_heads", -1)) != cfg.kv_heads
        or int(man.get("vocab", -1)) != cfg.vocab
    ):
        print("[glm46v] bin metadata geometry/version mismatch; repack", flush=True)
        return None

    # Content-address quant export: mismatch → must repack.
    if source:
        want = quant_metadata_sha256(os.path.abspath(source))
        got = str(man.get("quant_metadata_sha256") or "")
        if want and got and want != got:
            print(
                f"[glm46v] quant metadata hash mismatch "
                f"(bin={got[:12]}… live={want[:12]}…); repack",
                flush=True,
            )
            return None
        if want and not got:
            # Legacy manifest without hash: accept if key/geometry matched,
            # but stamp a warning once so next save_weight_bins upgrades it.
            print(
                "[glm46v] bin metadata lacks quant hash (legacy); "
                "using geometry match only",
                flush=True,
            )

    page_paths = list(man.get("page_paths") or [])
    page_sizes = [int(x) for x in (man.get("page_sizes") or [])]
    if not page_paths or len(page_paths) != len(page_sizes):
        return None
    if "weight_map" not in man or "lm_meta" not in man:
        return None
    layer_map = _weight_map_from_json(man["weight_map"])
    lm_meta = {k: int(v) for k, v in man["lm_meta"].items()}
    if len(layer_map) != layers:
        return None

    # Verify every server bin exists and matches expected size.
    for path, want_sz in zip(page_paths, page_sizes):
        try:
            rid, size = sess.repo_open(path, writable=False)
            sess.repo_close(rid)
        except DeviceError as e:
            print(f"[glm46v] bin missing on server {path}: {e}; repack", flush=True)
            return None
        if int(size) != int(want_sz):
            print(
                f"[glm46v] bin size mismatch {path}: got {size} want {want_sz}; repack",
                flush=True,
            )
            return None

    t0 = time.time()
    weight_ids: list[int] = []
    for path, nbytes in zip(page_paths, page_sizes):
        print(f"[glm46v] load bin {path} ({nbytes / 1e6:.1f} MB)…", flush=True)
        pid = sess.alloc_page(PageRole.WEIGHT, Access.READ_ONLY, nbytes)
        rid, _ = sess.repo_open(path, writable=False)
        try:
            sess.repo_to_page(rid, 0, pid, 0, nbytes)
        finally:
            sess.repo_close(rid)
        # Leave unmapped: prog_register(retain=pin-all) maps once.
        weight_ids.append(pid)
    qh = str(man.get("quant_metadata_sha256") or "")
    print(
        f"[glm46v] loaded {len(weight_ids)} weight page(s) from bins in "
        f"{time.time() - t0:.1f}s (skip pack"
        f"{', hash=' + qh[:12] if qh else ''})",
        flush=True,
    )
    return weight_ids, layer_map, lm_meta


# ---------------------------------------------------------------------------
# VISA program builders (text decoder)
# ---------------------------------------------------------------------------


def cache_offsets(m: Layout, layer: int) -> tuple[int, int, int, int]:
    code = m.kv_capacity * m.kv_width
    scale = m.kv_capacity * m.kv_kv_heads * 4
    kc = layer * m.kv_layer_bytes
    ks = kc + code
    vc = ks + scale
    vs = vc + code
    return kc, ks, vc, vs


# Production decode Linear default (must stay aligned with cli.py --linear).
# Device multi-run gate (32L, new_tokens=24): HMX dual-buffer mean TPS≥20,
# first_token=339. Override with REFFT_LINEAR=tp only for HVX A/B.
DEFAULT_LINEAR_MODE = "hmx"


def _linear_mode() -> str:
    """REFFT_LINEAR: hmx/mma (default) | tp | vrmpy.

    **Default is HMX dual-buffer MMA** (:data:`DEFAULT_LINEAR_MODE`) for large
    M/N (Qwen3 decode N is H/I padded 1024/2560). Target: multi-run TPS≥20.
    Set ``REFFT_LINEAR=tp`` only for A/B of N-sharded HVX vrmpy. Prefill (m>1)
    always uses HMX when mode is hmx/mma/tp (TP is decode-only).
    """
    return os.environ.get("REFFT_LINEAR", DEFAULT_LINEAR_MODE).lower()


def _use_mma() -> bool:
    """True when Linear should use HMX dual-buffer MMA (prefill / default decode)."""
    mode = _linear_mode()
    return mode not in ("vrmpy", "from_quant", "0", "false")


def silu_lut_enabled() -> bool:
    """Gather silu from a VTCM table (default on). REFFT_SILU_LUT=0 to disable.

    Off falls back to Fp32FastSigmoidGuard, which is what the table entries
    are built from — so this trades speed for nothing but the f16 rounding of
    the silu result before the multiply by `up`.
    """
    raw = os.environ.get("REFFT_SILU_LUT", "1").strip().lower()
    return raw not in ("0", "false", "off", "no")


def _sdpa_cache_flash() -> bool:
    """Read the KV cache with flash tiling (default) or the fused kernel.

    Env: ``REFFT_SDPA_CACHE=fused_u8i8`` restores the pre-flash path.
    Prefill multi-chunk / long-C prefer flash_i8 (O(1) VTCM in kv_len).
    Decode follows qwen3: fused_u8i8 (skel kMaxGqaGroup=16 covers GLM g=16).
    """
    return (
        os.environ.get("REFFT_SDPA_CACHE", "flash_i8").strip().lower() != "fused_u8i8"
    )


def _use_decode_tp() -> bool:
    """Decode m=1: N-sharded HVX only when REFFT_LINEAR=tp (opt-in A/B).

    Default is HMX MMA (large-N principle). TP remains available via env.
    """
    mode = _linear_mode()
    if mode in ("tp", "hvx_tp", "async"):
        return True
    return False


def _require_dsp_lm_meta(m: Layout) -> None:
    """Hard-require DSP lm_head weight page offsets (host argmax is forbidden)."""
    if m.lm_page < 0 or m.lm_scale_off <= m.lm_codes_off:
        raise RuntimeError(
            "DSP lm_head metadata missing (lm_page/codes/scale); "
            "pack must include int8 lm_head — host lm_head is forbidden"
        )


def sdpa_softmax_scale(head_dim_native: int) -> float:
    """Causal SDPA scale: ``1/sqrt(native head_dim)``.

    Must use the model head_dim (64 for Qwen3), never the QUANT_ALIGN-padded
    width (128). Pad lanes are zero under RoPE-interleave, so Q·K already equals
    the native product; ``1/sqrt(128)`` would incorrectly soften attention.
    """
    return 1.0 / math.sqrt(float(head_dim_native))


def build_prefill_program(
    m: Layout,
    C: int,
    *,
    base_pos: int = 0,
    run_lm_head: bool = True,
    part: int = 0,
    profile: bool = False,
    profile_io_offset: int = 0,
    trace_off: int = 0,
    trace_cap: int = 0,
    lm_token_row: int | None = None,
) -> bytes:
    """Prefill one weight-part for chunk length ``C`` at global ``base_pos``.

    Multi-part ring: each ``part`` is a PagedPipeline child with **local**
    weight page indices. Resid is handed off on IO offset 0 between parts.
    ``run_lm_head`` only on the last token-chunk **and** the lm_head child.

    ``lm_token_row`` is the **default** residual row for final RMS / lm_head
    when the host omits a runtime write (default ``C-1``). Serving and the
    Python generate path right-pad short prompts to ``C`` and write
    ``C_real-1`` into :attr:`Layout.pf_lm_token_row` so trailing pad rows are
    ignored. The program always loads the row index from that IO slot at run
    time (compile-time value is only the host-side default filler).
    """
    global _LAST_PF_PEAK_STACK
    if C <= 0:
        raise ValueError(f"prefill C must be > 0, got {C}")
    if base_pos < 0:
        raise ValueError(f"prefill base_pos must be >= 0, got {base_pos}")
    # Compile-time default is validated for host fillers; the DSP program
    # always loads the live row from Layout.pf_lm_token_row at run time.
    _lm_row_default = int(C - 1 if lm_token_row is None else lm_token_row)
    if _lm_row_default < 0 or _lm_row_default >= C:
        raise ValueError(f"lm_token_row={_lm_row_default} out of range for C={C}")
    cfg = m.cfg
    H, hd, qh, I = cfg.hidden_pad, cfg.head_dim_pad, cfg.heads, cfg.intermediate_pad
    kvh = cfg.kv_heads
    qw, kvw = cfg.q_width_pad, cfg.kv_width_pad
    nl = m.layers
    lo, hi = m.part_layers(part)
    lm_only = is_lm_head_only_part(m, part)
    is_last_part = part == m.num_parts - 1
    is_first_part = part == 0
    cap = m.kv_capacity
    if base_pos + C > cap:
        raise ValueError(
            f"prefill chunk [{base_pos}, {base_pos + C}) exceeds kv_capacity={cap}"
        )
    b = visa.ProgramBuilder(8 << 20)
    use_mma = _use_mma()
    use_deepk = prefill_linear_deepk_enabled()
    sdpa_path = ops.resolve_sdpa_path(default=ops.SDPA_PATH_FUSED_FP16)
    _sdpa_reads_cache = not (
        base_pos == 0
        and sdpa_path
        in (ops.SDPA_PATH_FUSED_FP16, ops.SDPA_PATH_FLASH_HMX, ops.SDPA_PATH_AUTO)
    )
    hmx_cfg = None
    if (not lm_only) and ((not use_deepk) or _sdpa_reads_cache):
        hmx_cfg = b.frame.alloc_bytes(
            visa.HMX_CONFIG_BYTES, "hmx", align=visa.HMX_AH_KTILE_BYTES
        )
        b.hmx_setup(hmx_cfg)
    lw = m.local_weights(part) if not lm_only else []

    dk_prof = PROF_DEEPK_WALL if profile else 0

    def mark(region: int) -> None:
        if profile:
            b.profile_mark(region)

    if m.pf_resid != C * H * 2:
        raise ValueError(
            f"layout.pf_resid={m.pf_resid} != C*H*2={C * H * 2}; "
            f"bind_programs must rebuild layout for this chunk length"
        )

    # ---- lm_head-only child (ring maps only lm page) ----
    if lm_only:
        mark(PROF_FINAL)
        _require_dsp_lm_meta(m)
        last = b.frame.alloc_bytes(H * 2, "y_last")
        b.dma_async(10, last, visa.io_ref(0, 0, H * 2))
        b.dma_wait(10)
        mark(PROF_LMHEAD)
        tok = b.frame.alloc_bytes(4, "lm_tok")
        lm_thr = min(
            4, int(os.environ.get("REFFT_LMHEAD_TP_THREADS", str(LM_HEAD_TP_THREADS)))
        )
        lm_cw = min(
            4,
            int(
                os.environ.get(
                    "REFFT_LMHEAD_COMPUTE_THREADS", str(LM_HEAD_COMPUTE_THREADS)
                )
            ),
        )
        ops.emit_lm_head_argmax_vrmpy(
            b,
            40,
            last,
            H,
            0,
            m.lm_codes_off,
            m.lm_scale_off,
            LM_HEAD_VOCAB_PAD,
            LM_HEAD_TILE_ROWS,
            nsum_off=m.lm_nsum_off,
            online_nsum=False,
            sideband_tile_major=True,
            scale_is_f32=True,
            nsum_is_f32=True,
            threads=lm_thr,
            compute_threads=lm_cw,
            scratch_budget=_lm_scratch_budget(b, I),
            regs=(41, 42, 43),
            dma=(10, 11, 12, 13),
        )
        b.store_gpr_mem(tok, 40)
        b.dma_async(14, visa.io_ref(0, m.pf_token_out, 4), tok)
        b.dma_wait(14)
        if profile:
            b.profile_mark(0)
            b.reserve_profile_slots(PROF_SLOTS)
            b.set_profile_io_offset(int(profile_io_offset))
        b.require_caps(visa.CAP_DMA_ASYNC | visa.CAP_HVX | visa.CAP_HMX)
        b.halt()
        _LAST_PF_PEAK_STACK = list(b.frame.peak_stack)
        return b.finish()

    resid = b.frame.alloc_bytes(C * H * 2, "resid")
    rope = b.frame.alloc_bytes(C * hd * 2, "rope")
    gbytes = cfg.gamma_bytes_per_layer()
    bbytes = cfg.bias_bytes_per_layer()
    per = gbytes + bbytes
    # One layer of γ|bias at a time (DMA each iteration). Holding 8×41 KiB
    # permanently was enough to tip C=64 H=4096 dual-buffer over 8 MiB VTCM.
    need_final = part == (
        (m.num_parts - 2)
        if any(is_lm_head_only_part(m, p) for p in range(m.num_parts))
        else (m.num_parts - 1)
    )
    norms_layer = b.frame.alloc_bytes(per, "norms_l")
    # Fixed slots inside the single-layer plane (always index 0 / li unused).
    in_g0 = norms_layer.slice(0, H * 2)
    psa_g0 = norms_layer.slice(H * 2, H * 2)
    post_g0 = norms_layer.slice(2 * H * 2, H * 2)
    pmlp_g0 = norms_layer.slice(3 * H * 2, H * 2)
    q_b0 = norms_layer.slice(gbytes, qw * 2)
    k_b0 = norms_layer.slice(gbytes + qw * 2, kvw * 2)
    v_b0 = norms_layer.slice(gbytes + qw * 2 + kvw * 2, kvw * 2)
    final_g = b.frame.alloc_bytes(H * 2, "final_g") if need_final else None

    mark(PROF_LOAD)
    # Resid at IO[0]: first part = packed embed; later parts = prior handoff.
    b.dma_async(10, resid, visa.io_ref(0, 0, C * H * 2))
    b.dma_async(11, rope, visa.io_ref(0, m.pf_resid, C * hd * 2))
    if need_final and final_g is not None:
        b.dma_async(
            12, final_g, visa.io_ref(0, m.pf_resid + m.pf_rope + nl * per, H * 2)
        )
        b.dma_wait(12)
    b.dma_wait(10)
    b.dma_wait(11)
    b.load_gpr_f32(3, sdpa_softmax_scale(cfg.head_dim))
    BASE_POS = 14
    b.load_gpr(BASE_POS, base_pos)

    exp2_tbl = None
    if sdpa_path == ops.SDPA_PATH_HMX_U8I8:
        exp2_tbl = b.frame.alloc_bytes(
            ops.SOFTMAX_TABLE_BYTES, "exp2", align=ops.SOFTMAX_TABLE_ALIGN
        )
        b.softmax_table_init(exp2_tbl)

    silu_tbl = None
    silu_stage = None
    if use_deepk and silu_lut_enabled():
        silu_tbl = b.frame.alloc_bytes(
            ops.SOFTMAX_TABLE_BYTES, "silu_lut", align=ops.SOFTMAX_TABLE_ALIGN
        )
        b.softmax_table_init(silu_tbl, kind=1)
        silu_stage = [
            b.frame.alloc_bytes(ops.SILU_LUT_STAGE_BYTES, f"silu_stage_{t}", align=128)
            for t in range(MAX_LAUNCH_THREADS)
        ]

    def _u8_ah_bytes(kk: int) -> int:
        return ah_act_bytes(C, kk) + C * 4

    def _f16_ah_bytes(nn: int) -> int:
        return fused_ah_out_elems(C, nn) * 2 + 128

    def linear_ah(out_ah_f16, ah_u8, sc, k, n, proj, lix: int):
        page, off = lw[lix][proj]
        need = fused_ah_out_elems(C, n) * 2
        emit_linear_u8i4_mma(
            b,
            out_ah_f16.resized(need),
            ah_u8,
            sc,
            C,
            k,
            n,
            page,
            off,
            hmx_config=hmx_cfg,
        )

    def dk_epi(resume: int):
        return (PROF_DEEPK_EPI, resume) if profile else None

    def linear_deepk_rm(
        out_rm_f16, ah_u8, sc, k, n, proj, lix: int, m=None, resume: int = 0
    ):
        page, off = lw[lix][proj]
        mm = C if m is None else m
        emit_linear_u8i4_deepk_dualacc(
            b,
            out_rm_f16.resized(mm * n * 2),
            ah_u8,
            sc,
            mm,
            k,
            n,
            page,
            off,
            profile_region=dk_prof,
            epi_marks=dk_epi(resume),
        )

    def ah_to_rm(rm: visa.MemRef, ah_f16: visa.MemRef, n: int) -> None:
        need = fused_ah_out_elems(C, n) * 2
        b.transpose_ah_to_rm(rm, ah_f16.resized(need), C, n, elem_bytes=2)

    if not use_mma:
        raise RuntimeError(
            "Qwen3 Tile-IR requires HMX (REFFT_LINEAR=hmx): AH chain has no "
            "planar pack_act_to_ah fallback"
        )

    for li, i in enumerate(range(lo, hi)):
        # Prefill IO: γ|bias for layer i sits at pf_resid+pf_rope + i*per.
        b.dma_async(
            12, norms_layer, visa.io_ref(0, m.pf_resid + m.pf_rope + i * per, per)
        )
        b.dma_wait(12)
        with b.frame.scope():
            # Residual entry: quant produces u8 AH (Tile-IR producer).
            act = b.frame.alloc_bytes(
                _u8_ah_bytes(H), "a_ah", align=visa.HMX_AH_KTILE_BYTES
            )
            # RM views for RoPE / SDPA / residual (DeepK writes RM; strip path
            # fills them via transpose_ah_to_rm after AH MMA).
            q = b.frame.alloc_bytes(C * qw * 2, "q")
            kv_f16 = b.frame.alloc_bytes(
                2 * C * kvw * 2, "kv_f16", align=visa.HVX_VEC_BYTES
            )
            k = kv_f16.slice(0, C * kvw * 2)
            v = kv_f16.slice(C * kvw * 2, C * kvw * 2)
            attn = b.frame.alloc_bytes(C * qw * 2, "attn")
            act2 = b.frame.alloc_bytes(
                _u8_ah_bytes(qw), "a2_ah", align=visa.HMX_AH_KTILE_BYTES
            )
            proj = b.frame.alloc_bytes(C * H * 2, "o")
            if not use_deepk:
                q_ah = b.frame.alloc_bytes(
                    _f16_ah_bytes(qw), "q_ah", align=visa.HMX_AH_KTILE_BYTES
                )
                k_ah = b.frame.alloc_bytes(
                    _f16_ah_bytes(kvw), "k_ah", align=visa.HMX_AH_KTILE_BYTES
                )
                v_ah = b.frame.alloc_bytes(
                    _f16_ah_bytes(kvw), "v_ah", align=visa.HMX_AH_KTILE_BYTES
                )
                proj_ah = b.frame.alloc_bytes(
                    _f16_ah_bytes(H), "o_ah", align=visa.HMX_AH_KTILE_BYTES
                )

            mark(PROF_ATTN_IN)
            # `normed` dies at the quant below; keep it *above* the long-lived
            # buffers so the bump allocator can actually hand it back.
            with b.frame.scope():
                normed = b.frame.alloc_bytes(C * H * 2, "n")
                ops.emit_rmsnorm_loop(b, normed, resid, in_g0, C, H, cfg.rms_eps)
                emit_quant_u8_ah(b, act, normed, C, H)
            ah_qkv = act.resized(ah_act_bytes(C, H))
            sc_h = act.slice(ah_act_bytes(C, H), C * 4)
            pq, oq = lw[li]["q"]
            pk, ok = lw[li]["k"]
            pv, ov = lw[li]["v"]
            if use_deepk:
                # Peak: native DeepK dual-ACC → f16 RM (no AH transpose).
                #
                # Row-blocked at one HMX mblock for the same reason as the MLP:
                # DeepK's i32 accumulator is m*n*4, and Q (n=qw) is the widest
                # accumulator in the attention block. SDPA still sees all C
                # rows — only the projections are blocked, and Q/K/V are all
                # complete before it runs.
                band_h = ah_band_bytes(H)
                for rb in range(0, C, HMX_ACC_ROWS):
                    rows = min(HMX_ACC_ROWS, C - rb)
                    emit_linear_qkv_u8i4_deepk(
                        b,
                        q.slice(rb * qw * 2, rows * qw * 2),
                        k.slice(rb * kvw * 2, rows * kvw * 2),
                        v.slice(rb * kvw * 2, rows * kvw * 2),
                        ah_qkv.slice((rb // HMX_ACC_ROWS) * band_h, band_h),
                        sc_h.slice(rb * 4, rows * 4),
                        rows,
                        H,
                        qw,
                        kvw,
                        kvw,
                        pq,
                        oq,
                        pk,
                        ok,
                        pv,
                        ov,
                        profile_region=dk_prof,
                        epi_marks=dk_epi(PROF_ATTN_IN),
                    )
            else:
                # P1: fused QKV over one residual AH (llama op_matmul_qkv).
                emit_linear_qkv_u8i4(
                    b,
                    q_ah.resized(fused_ah_out_elems(C, qw) * 2),
                    k_ah.resized(fused_ah_out_elems(C, kvw) * 2),
                    v_ah.resized(fused_ah_out_elems(C, kvw) * 2),
                    ah_qkv,
                    sc_h,
                    C,
                    H,
                    qw,
                    kvw,
                    kvw,
                    pq,
                    oq,
                    pk,
                    ok,
                    pv,
                    ov,
                    hmx_config=hmx_cfg,
                )

                # AH→RM boundary: Q || K || V on 3 HVX ranks.
                def _ah_q(bb):
                    need = fused_ah_out_elems(C, qw) * 2
                    bb.transpose_ah_to_rm(q, q_ah.resized(need), C, qw, elem_bytes=2)

                def _ah_k(bb):
                    need = fused_ah_out_elems(C, kvw) * 2
                    bb.transpose_ah_to_rm(k, k_ah.resized(need), C, kvw, elem_bytes=2)

                def _ah_v(bb):
                    need = fused_ah_out_elems(C, kvw) * 2
                    bb.transpose_ah_to_rm(v, v_ah.resized(need), C, kvw, elem_bytes=2)

                if C > 1:
                    b.launch_group([(0, _ah_q), (1, _ah_k), (2, _ah_v)])
                else:
                    _ah_q(b)
                    _ah_k(b)
                    _ah_v(b)
            # GLM: Q/K/V bias after proj (no q_norm/k_norm).
            ops.emit_bias_add_f16(b, q, q, q_b0, C, qw)
            ops.emit_bias_add_f16(b, k, k, k_b0, C, kvw)
            ops.emit_bias_add_f16(b, v, v, v_b0, C, kvw)
            # Debug early-exit: dump Q after bias / before RoPE.
            # REFFT_GLM_LAYER_DUMP=q_prerope|q|attn|o_resid
            _layer_dump = os.environ.get("REFFT_GLM_LAYER_DUMP", "").strip().lower()
            if _layer_dump == "q_prerope" and li == 0:
                b.dma_async(10, visa.io_ref(0, m.pf_in, C * qw * 2), q)
                b.dma_wait(10)
                b.require_caps(visa.CAP_DMA_ASYNC | visa.CAP_HVX | visa.CAP_HMX)
                b.halt()
                _LAST_PF_PEAK_STACK = list(b.frame.peak_stack)
                return b.finish()
            mark(PROF_ROPE)

            # RoPE: one native op per tensor (full C), Q || K when pool free.
            def _rope_q(bb):
                ops.emit_rope(bb, q, q, rope, hd, qh, C, rotary_dim=cfg.rotary_dim)

            def _rope_k(bb):
                ops.emit_rope(bb, k, k, rope, hd, kvh, C, rotary_dim=cfg.rotary_dim)

            if C > 1:
                b.launch_group([(0, _rope_q), (1, _rope_k)])
            else:
                _rope_q(b)
                _rope_k(b)

            # Prefill SDPA path selection (REFFT_SDPA_PATH) — **same as smolvlm**.
            # Scratch-f16 paths (fused_fp16 / flash_hmx / auto @ base_pos==0)
            # run SDPA **before** int8 kv_export so quant+DMA can overlap
            # o_proj/mlp (llama.cpp-style: hide transfer behind compute).
            # Int8 SDPA paths must export first — they read the cache.
            # auto → fused_fp16 (ExecSdpaFp16 supports hd=64 and hd=128).
            use_scratch_f16_sdpa = base_pos == 0 and sdpa_path in (
                ops.SDPA_PATH_FUSED_FP16,
                ops.SDPA_PATH_FLASH_HMX,
                ops.SDPA_PATH_AUTO,
            )

            kc, ks, vc, vs = cache_offsets(m, i)
            kv_code_off = base_pos * kvw
            kv_sc_off = base_pos * kvh * 4
            kq = b.frame.alloc_bytes(C * kvw + C * kvh * 4, "kq")
            vq = b.frame.alloc_bytes(C * kvw + C * kvh * 4, "vq")
            kv_export_pending = False

            def _emit_kv_quant_and_issue_dma() -> None:
                """Quant K||V (4-way row fan) then issue 4 DMA (no wait).

                Prefill profile: kv_export ~20% DSP @ C=64 is almost all planar
                quant (DMA is hidden under o_proj/mlp). Fan K+V row shards
                across thr≤4; native H=64 path skips 128-lane pad.
                """
                ops.emit_kv_quant_u8_fan(b, kq, k, vq, v, C * kvh, hd)
                # Depth-2-ish: issue all four async; wait later over o_proj/mlp.
                b.dma_async(
                    10, visa.io_ref(1, kc + kv_code_off, C * kvw), kq.resized(C * kvw)
                )
                b.dma_async(
                    11,
                    visa.io_ref(1, ks + kv_sc_off, C * kvh * 4),
                    kq.slice(C * kvw, C * kvh * 4),
                )
                b.dma_async(
                    12, visa.io_ref(1, vc + kv_code_off, C * kvw), vq.resized(C * kvw)
                )
                b.dma_async(
                    13,
                    visa.io_ref(1, vs + kv_sc_off, C * kvh * 4),
                    vq.slice(C * kvw, C * kvh * 4),
                )

            def _wait_kv_dma() -> None:
                b.dma_wait(10)
                b.dma_wait(11)
                b.dma_wait(12)
                b.dma_wait(13)

            if use_scratch_f16_sdpa:
                # Critical path: SDPA on resident f16 K/V (no cache yet).
                # flash_hmx is wrong for tiny C on Qwen3 (C=12 golden prompt
                # yields first_token=9707 vs 40). Gate: C≥32 + hd%64==0 only.
                mark(PROF_SDPA)
                flash_ok = C >= 32 and (hd % 64) == 0
                if sdpa_path == ops.SDPA_PATH_FLASH_HMX:
                    scratch_path = (
                        ops.SDPA_PATH_FLASH_HMX
                        if flash_ok
                        else ops.SDPA_PATH_FUSED_FP16
                    )
                elif sdpa_path == ops.SDPA_PATH_AUTO:
                    scratch_path = (
                        ops.SDPA_PATH_FLASH_HMX
                        if flash_ok
                        else ops.SDPA_PATH_FUSED_FP16
                    )
                else:
                    scratch_path = sdpa_path
                # Debug early-exit: dump Q (after bias+RoPE) for host compare.
                if _layer_dump == "q" and li == 0:
                    b.dma_async(10, visa.io_ref(0, m.pf_in, C * qw * 2), q)
                    b.dma_wait(10)
                    b.require_caps(visa.CAP_DMA_ASYNC | visa.CAP_HVX | visa.CAP_HMX)
                    b.halt()
                    _LAST_PF_PEAK_STACK = list(b.frame.peak_stack)
                    return b.finish()
                ops.emit_sdpa(
                    b,
                    attn,
                    q,
                    k,
                    v,
                    hd,
                    qh,
                    kvh,
                    C,
                    scale_gpr=3,
                    kv_tile=0,
                    path=scratch_path,
                    threads=4 if (kvh % 4) == 0 else max(1, min(4, kvh)),
                )
                if _layer_dump == "attn" and li == 0:
                    b.dma_async(10, visa.io_ref(0, m.pf_in, C * qw * 2), attn)
                    b.dma_wait(10)
                    b.require_caps(visa.CAP_DMA_ASYNC | visa.CAP_HVX | visa.CAP_HMX)
                    b.halt()
                    _LAST_PF_PEAK_STACK = list(b.frame.peak_stack)
                    return b.finish()
                # Export for decode; DMA flies under o_proj/mlp.
                mark(PROF_KV_EXPORT)
                _emit_kv_quant_and_issue_dma()
                kv_export_pending = True
            else:
                # Int8 SDPA / multi-chunk: must materialize cache first.
                mark(PROF_KV_EXPORT)
                _emit_kv_quant_and_issue_dma()
                _wait_kv_dma()
                mark(PROF_SDPA)
                # Int8 KV cache branch — same remap as qwen3:
                # flash_hmx/auto + hd>64 → flash_i8 (default) or fused_u8i8.
                # fused_u8i8 supports GLM GQA group=16 after skel kMaxGqaGroup=16.
                cache_flash = _sdpa_cache_flash()
                if sdpa_path in (ops.SDPA_PATH_FLASH_HMX, ops.SDPA_PATH_AUTO):
                    if hd > 64:
                        cache_path = (
                            ops.SDPA_PATH_FLASH_I8
                            if cache_flash
                            else ops.SDPA_PATH_FUSED_U8I8
                        )
                    else:
                        cache_path = ops.SDPA_PATH_FUSED_FP16
                elif sdpa_path == ops.SDPA_PATH_FUSED_FP16 and hd > 64:
                    cache_path = (
                        ops.SDPA_PATH_FLASH_I8
                        if cache_flash
                        else ops.SDPA_PATH_FUSED_U8I8
                    )
                else:
                    cache_path = sdpa_path
                if cache_path in (ops.SDPA_PATH_FUSED_U8I8, ops.SDPA_PATH_FLASH_I8):
                    layer_bytes = 2 * cap * kvw + 2 * cap * kvh * 4
                    layer = visa.io_ref(1, kc, layer_bytes)
                    ops.emit_sdpa(
                        b,
                        attn,
                        q,
                        layer,
                        layer,
                        hd,
                        qh,
                        kvh,
                        C,
                        scale_gpr=3,
                        kv_tile=KV_TILE,
                        base_pos_gpr=BASE_POS,
                        kv_capacity=cap,
                        k_scale=visa.io_ref(1, ks, cap * kvh * 4),
                        v_scale=visa.io_ref(1, vs, cap * kvh * 4),
                        hmx_config=hmx_cfg,
                        path=cache_path,
                    )
                elif cache_path == ops.SDPA_PATH_HMX_U8I8:
                    ops.emit_sdpa(
                        b,
                        attn,
                        q,
                        visa.io_ref(1, kc, cap * kvw),
                        visa.io_ref(1, vc, cap * kvw),
                        hd,
                        qh,
                        kvh,
                        C,
                        scale_gpr=3,
                        kv_tile=KV_TILE,
                        base_pos_gpr=BASE_POS,
                        kv_capacity=cap,
                        k_scale=visa.io_ref(1, ks, cap * kvh * 4),
                        v_scale=visa.io_ref(1, vs, cap * kvh * 4),
                        hmx_config=hmx_cfg,
                        exp2_table=exp2_tbl,
                        path=cache_path,
                    )
                else:
                    ops.emit_sdpa(
                        b,
                        attn,
                        q,
                        visa.io_ref(1, kc, cap * kvw),
                        visa.io_ref(1, vc, cap * kvw),
                        hd,
                        qh,
                        kvh,
                        C,
                        scale_gpr=3,
                        kv_tile=KV_TILE,
                        base_pos_gpr=BASE_POS,
                        kv_capacity=cap,
                        k_scale=visa.io_ref(1, ks, cap * kvh * 4),
                        v_scale=visa.io_ref(1, vs, cap * kvh * 4),
                        hmx_config=hmx_cfg,
                        path=cache_path,
                    )

            mark(PROF_O_PROJ)
            emit_quant_u8_ah(b, act2, attn, C, qw)
            if use_deepk:
                band_qw = ah_band_bytes(qw)
                ah2_bytes = ah_act_bytes(C, qw)
                for rb in range(0, C, HMX_ACC_ROWS):
                    rows = min(HMX_ACC_ROWS, C - rb)
                    linear_deepk_rm(
                        proj.slice(rb * H * 2, rows * H * 2),
                        act2.slice((rb // HMX_ACC_ROWS) * band_qw, band_qw),
                        act2.slice(ah2_bytes + rb * 4, rows * 4),
                        qw,
                        H,
                        "o",
                        li,
                        m=rows,
                        resume=PROF_O_PROJ,
                    )
            else:
                linear_ah(
                    proj_ah,
                    act2.resized(ah_act_bytes(C, qw)),
                    act2.slice(ah_act_bytes(C, qw), C * 4),
                    qw,
                    H,
                    "o",
                    li,
                )
                ah_to_rm(proj, proj_ah, H)
            # Sandwich: post_self_attn_ln(attn_out) then residual.
            if os.environ.get("REFFT_GLM_SKIP_SANDWICH", "").strip() not in (
                "1",
                "true",
                "yes",
                "on",
            ):
                ops.emit_rmsnorm_loop(b, proj, proj, psa_g0, C, H, cfg.rms_eps)
            emit_residual_add(b, resid, resid, proj, C * H)
            _layer_dump2 = os.environ.get("REFFT_GLM_LAYER_DUMP", "").strip().lower()
            if _layer_dump2 == "o_resid" and li == 0:
                # Dump residual after attn block (before MLP).
                b.dma_async(10, visa.io_ref(0, m.pf_in, C * H * 2), resid)
                b.dma_wait(10)
                b.require_caps(visa.CAP_DMA_ASYNC | visa.CAP_HVX | visa.CAP_HMX)
                b.halt()
                _LAST_PF_PEAK_STACK = list(b.frame.peak_stack)
                return b.finish()
            # KV DMA stays in flight across o_proj + entire MLP (below).

        with b.frame.scope():
            mark(PROF_MLP_IN)
            act = b.frame.alloc_bytes(
                _u8_ah_bytes(H), "a_ah", align=visa.HMX_AH_KTILE_BYTES
            )
            # `normed` dies at the quant below, but the frame is a bump
            # allocator: it only comes back if it sits *above* `act`. At
            # C=128 that C*H*2 (640 KiB) is the difference between the MLP
            # fitting the 8 MiB VTCM frame and overflowing it.
            with b.frame.scope():
                normed = b.frame.alloc_bytes(C * H * 2, "n")
                ops.emit_rmsnorm_loop(b, normed, resid, post_g0, C, H, cfg.rms_eps)
                emit_quant_u8_ah(b, act, normed, C, H)
            ah_mlp = act.resized(ah_act_bytes(C, H))
            sc_h = act.slice(ah_act_bytes(C, H), C * 4)
            pg, og = lw[li]["gate"]
            pu, ou = lw[li]["up"]
            if use_deepk:
                # DeepK → f16 RM gate/up; silu·mul → AH quant → down.
                #
                # Row-blocked at one HMX mblock (64 rows). The MLP is by far
                # the widest N in the layer (I=9728), and DeepK's i32
                # accumulator is m*n*4 — 4.75 MiB at C=128 — on top of
                # gate_rm+up_rm (m*I*2 each). The full-C form overflows the
                # 8 MiB VTCM frame for any C>64; blocking caps every MLP
                # buffer at its C=64 size regardless of chunk length.
                #
                # An mblock is exactly one AH band, so each operand below is a
                # contiguous slice of the full-chunk buffer, and the
                # arithmetic is bit-identical: u8 quant is per token, and each
                # row's down-proj still accumulates over the whole of I in
                # one i32 pass.
                band_h = ah_band_bytes(H)
                band_i = ah_band_bytes(I)
                for rb in range(0, C, HMX_ACC_ROWS):
                    rows = min(HMX_ACC_ROWS, C - rb)
                    with b.frame.scope():
                        ah_blk = ah_mlp.slice((rb // HMX_ACC_ROWS) * band_h, band_h)
                        sc_blk = sc_h.slice(rb * 4, rows * 4)
                        gate_rm = b.frame.alloc_bytes(rows * I * 2, "g_rm")
                        up_rm = b.frame.alloc_bytes(rows * I * 2, "u_rm")
                        mark(PROF_MLP_GATE_UP)
                        emit_linear_gate_up_u8i4_deepk(
                            b,
                            gate_rm,
                            up_rm,
                            ah_blk,
                            sc_blk,
                            rows,
                            H,
                            I,
                            pg,
                            og,
                            pu,
                            ou,
                            profile_region=dk_prof,
                            epi_marks=dk_epi(PROF_MLP_GATE_UP),
                        )
                        # Allocated *after* gate/up, not before: the frame peak
                        # is the gate linear (its i32 acc is rows*I*4), and
                        # neither buffer below is read until the silu. Holding
                        # them across the linear costs the VTCM tail the DeepK
                        # engine needs for the down-proj's resident AH.
                        #
                        # RM silu·mul then AH quant, not the one-op AH form:
                        # the fused version walks a token's row across 304
                        # tiles at 2048 B stride for its per-token amax, and
                        # that costs more than the pass it saves (mlp_silu
                        # 57.0 -> 70.2 ms at C=128).
                        mark(PROF_MLP_SILU)
                        h_f16 = b.frame.alloc_bytes(rows * I * 2, "h_f16")
                        ops.emit_silu_mul_f16(
                            b,
                            h_f16,
                            gate_rm,
                            up_rm,
                            rows,
                            I,
                            table=silu_tbl,
                            stages=silu_stage,
                        )
                        ah_down = b.frame.alloc_bytes(
                            band_i + rows * 4, "down_ah", align=visa.HMX_AH_KTILE_BYTES
                        )
                        emit_quant_u8_ah(b, ah_down, h_f16, rows, I)
                        mark(PROF_MLP_DOWN)
                        # Allocated after the quant so it sits past the
                        # gate/up accumulator, and one mblock wide: the
                        # residual add is elementwise, so folding it into the
                        # block loop keeps C*H*2 out of the frame entirely.
                        mlp_blk = b.frame.alloc_bytes(rows * H * 2, "m_blk")
                        linear_deepk_rm(
                            mlp_blk,
                            ah_down.resized(band_i),
                            ah_down.slice(band_i, rows * 4),
                            I,
                            H,
                            "down",
                            li,
                            m=rows,
                            resume=PROF_MLP_DOWN,
                        )
                        resid_blk = resid.slice(rb * H * 2, rows * H * 2)
                        # Sandwich: post_mlp_ln(mlp_out) then residual.
                        if os.environ.get(
                            "REFFT_GLM_SKIP_SANDWICH", ""
                        ).strip() not in ("1", "true", "yes", "on"):
                            ops.emit_rmsnorm_loop(
                                b, mlp_blk, mlp_blk, pmlp_g0, rows, H, cfg.rms_eps
                            )
                        emit_residual_add(b, resid_blk, resid_blk, mlp_blk, rows * H)
            else:
                # gate/up f16 AH → silu_mul_quant_ah → down u8 AH (zero pack).
                mlp = b.frame.alloc_bytes(C * H * 2, "m")
                gate_ah = b.frame.alloc_bytes(
                    _f16_ah_bytes(I), "g_ah", align=visa.HMX_AH_KTILE_BYTES
                )
                up_ah = b.frame.alloc_bytes(
                    _f16_ah_bytes(I), "u_ah", align=visa.HMX_AH_KTILE_BYTES
                )
                h_u8 = b.frame.alloc_bytes(
                    _u8_ah_bytes(I), "h_ah", align=visa.HMX_AH_KTILE_BYTES
                )
                mlp_ah = b.frame.alloc_bytes(
                    _f16_ah_bytes(H), "m_ah", align=visa.HMX_AH_KTILE_BYTES
                )
                mark(PROF_MLP_GATE_UP)
                emit_linear_gate_up_u8i4(
                    b,
                    gate_ah.resized(fused_ah_out_elems(C, I) * 2),
                    up_ah.resized(fused_ah_out_elems(C, I) * 2),
                    ah_mlp,
                    sc_h,
                    C,
                    H,
                    I,
                    pg,
                    og,
                    pu,
                    ou,
                    hmx_config=hmx_cfg,
                )
                mark(PROF_MLP_SILU)
                ops.emit_silu_mul_quant_ah(
                    b,
                    h_u8,
                    gate_ah.resized(fused_ah_out_elems(C, I) * 2),
                    up_ah.resized(fused_ah_out_elems(C, I) * 2),
                    C,
                    I,
                )
                mark(PROF_MLP_DOWN)
                linear_ah(
                    mlp_ah,
                    h_u8.resized(ah_act_bytes(C, I)),
                    h_u8.slice(ah_act_bytes(C, I), C * 4),
                    I,
                    H,
                    "down",
                    li,
                )
                ah_to_rm(mlp, mlp_ah, H)
                if os.environ.get("REFFT_GLM_SKIP_SANDWICH", "").strip() not in (
                    "1",
                    "true",
                    "yes",
                    "on",
                ):
                    ops.emit_rmsnorm_loop(b, mlp, mlp, pmlp_g0, C, H, cfg.rms_eps)
                emit_residual_add(b, resid, resid, mlp, C * H)
            # Drain KV DMA after layer compute so handles 10..13 free for next
            # layer / lm_head. Quant cost remains after SDPA; DMA is hidden.
            if kv_export_pending:
                _wait_kv_dma()

    # Part tail: hand off resid, final RMS, or DSP lm_head (same-part only).
    #
    # When lm_head is a *standalone* child (has_lm_child), the last *layer*
    # part has run_lm_head=False (only the lm-only child sets it True). That
    # part must still write final-RMS of the real last token to IO[0] for the
    # lm_head child to consume. The previous condition required run_lm_head
    # too, so layer parts fell into the "host debug dump" branch and never
    # overwrote IO[0] — lm_head then scored the original embed row0 (gMASK
    # → first_token=151331). L1 colocated lm_head (parts=1) avoided this.
    has_lm_child = any(is_lm_head_only_part(m, p) for p in range(m.num_parts))
    last_layer_part = (m.num_parts - 2) if has_lm_child else (m.num_parts - 1)
    # Debug: REFFT_GLM_DUMP_FULL_RESID=1 writes final-RMS [C,H] to pf_in so the
    # host can page_read residual after generate (IO[0] alone may be last-token
    # handoff or still-embed on colocated lm_head).
    dump_full_resid = os.environ.get(
        "REFFT_GLM_DUMP_FULL_RESID", ""
    ).strip().lower() in ("1", "true", "yes", "on")
    mark(PROF_FINAL)
    # Match Python bind_programs: bake lm_token_row at program build time
    # (generate passes C_real-1). Serving re-exports per ladder C with
    # host-written pf_lm_token_row kept for diagnostics; selection is the
    # compile-time slice below (same as validated first_token=151350 path).
    lm_row = int(_lm_row_default)
    if part == last_layer_part and has_lm_child:
        # Final RMSNorm on **real** last token row → IO[0] for lm_head child.
        if dump_full_resid and final_g is not None:
            y_full = b.frame.alloc_bytes(C * H * 2, "y_dump")
            ops.emit_rmsnorm_loop(b, y_full, resid, final_g, C, H, cfg.rms_eps)
            b.dma_async(10, visa.io_ref(0, m.pf_in, C * H * 2), y_full)
            b.dma_wait(10)
            last = y_full.slice(lm_row * H * 2, H * 2)
            b.dma_async(11, visa.io_ref(0, 0, H * 2), last)
            b.dma_wait(11)
        else:
            last_in = resid.slice(lm_row * H * 2, H * 2)
            last = b.frame.alloc_bytes(H * 2, "y_last")
            ops.emit_rmsnorm_loop(b, last, last_in, final_g, 1, H, cfg.rms_eps)
            b.dma_async(10, visa.io_ref(0, 0, H * 2), last)
            b.dma_wait(10)
    elif part == last_layer_part and run_lm_head and not has_lm_child:
        _require_dsp_lm_meta(m)
        if dump_full_resid and final_g is not None:
            y_full = b.frame.alloc_bytes(C * H * 2, "y_dump")
            ops.emit_rmsnorm_loop(b, y_full, resid, final_g, C, H, cfg.rms_eps)
            b.dma_async(10, visa.io_ref(0, m.pf_in, C * H * 2), y_full)
            b.dma_wait(10)
            last = y_full.slice(lm_row * H * 2, H * 2)
        else:
            last_in = resid.slice(lm_row * H * 2, H * 2)
            last = b.frame.alloc_bytes(H * 2, "y_last")
            ops.emit_rmsnorm_loop(b, last, last_in, final_g, 1, H, cfg.rms_eps)
        mark(PROF_LMHEAD)
        tok = b.frame.alloc_bytes(4, "lm_tok")
        lm_thr = min(
            4, int(os.environ.get("REFFT_LMHEAD_TP_THREADS", str(LM_HEAD_TP_THREADS)))
        )
        lm_cw = min(
            4,
            int(
                os.environ.get(
                    "REFFT_LMHEAD_COMPUTE_THREADS", str(LM_HEAD_COMPUTE_THREADS)
                )
            ),
        )
        pbase = int(m.part_first_page[part])
        lm_local = int(m.lm_page) - pbase
        ops.emit_lm_head_argmax_vrmpy(
            b,
            40,
            last,
            H,
            lm_local,
            m.lm_codes_off,
            m.lm_scale_off,
            LM_HEAD_VOCAB_PAD,
            LM_HEAD_TILE_ROWS,
            nsum_off=m.lm_nsum_off,
            online_nsum=False,
            sideband_tile_major=True,
            scale_is_f32=True,
            nsum_is_f32=True,
            threads=lm_thr,
            compute_threads=lm_cw,
            scratch_budget=_lm_scratch_budget(b, I),
            regs=(41, 42, 43),
            dma=(10, 11, 12, 13),
        )
        b.store_gpr_mem(tok, 40)
        b.dma_async(14, visa.io_ref(0, m.pf_token_out, 4), tok)
        b.dma_wait(14)
    elif part == last_layer_part and not run_lm_head and not has_lm_child:
        # Intermediate token-chunk (no standalone lm child): dump full resid.
        y = b.frame.alloc_bytes(C * H * 2, "y")
        ops.emit_rmsnorm_loop(b, y, resid, final_g, C, H, cfg.rms_eps)
        b.dma_async(10, visa.io_ref(0, m.pf_in, C * H * 2), y)
        b.dma_wait(10)
    else:
        # Intermediate weight part: resid handoff for the next ring child.
        b.dma_async(10, visa.io_ref(0, 0, C * H * 2), resid)
        b.dma_wait(10)
    if profile:
        b.profile_mark(0)
        b.reserve_profile_slots(PROF_SLOTS)
        b.set_profile_io_offset(int(profile_io_offset))
    if trace_cap > 0:
        if int(trace_off) < 0:
            raise ValueError("trace_off must be >= 0")
        b.reserve_trace(int(trace_off), int(trace_cap))
    b.require_caps(visa.CAP_DMA_ASYNC | visa.CAP_HVX | visa.CAP_HMX)
    b.halt()
    _LAST_PF_PEAK_STACK = list(b.frame.peak_stack)
    return b.finish()


def resolve_decode_profile() -> str:
    """Decode program profile.

    * ``hmx`` (default): Tile-IR HMX M=1 dual-chunk (Smol-style AH chain).
    * ``cli_fast_v063``: v0.6.3 ``glm46v_cli_fast`` AppendLayer graph —
      fused HVX ``linear_hvx_column_proj`` + XOP + int8 SDPA.

    Env: ``REFFT_DECODE_PROFILE=hmx|cli_fast_v063`` (aliases: ``v063``,
    ``cli_fast``, ``column_proj`` → cli_fast_v063).
    """
    raw = os.environ.get("REFFT_DECODE_PROFILE", "hmx").strip().lower()
    if raw in ("cli_fast_v063", "v063", "cli_fast", "column_proj", "appendlayer", "tp"):
        return "cli_fast_v063"
    return "hmx"


def _decode_stage_limit() -> int:
    """Bisect decode graph: ``REFFT_DECODE_STAGE`` = 0..8 (empty → full=99).

    0 load only · 1 +hmx_setup · 2 +rms/quant · 3 +Q linear · 4 +QKV/rope/KV
    5 +sdpa · 6 +o_proj · 7 +mlp · 8+ full (final/lm handoff).
    First failing stage on device isolates BadMem without recompiling skel.
    """
    raw = os.environ.get("REFFT_DECODE_STAGE", "").strip()
    if not raw:
        return 99
    try:
        return int(raw)
    except ValueError as e:
        raise ValueError(f"REFFT_DECODE_STAGE must be int, got {raw!r}") from e


def build_decode_program(
    m: Layout,
    kv_tile: int = KV_TILE,
    profile: bool = False,
    profile_io_offset: int = 0,
    part: int = 0,
) -> bytes:
    """One-token decode for one weight-part (PagedPipeline child).

    Schedule mirrors latest ``qwen3/modeling.py::build_decode_program``:

    * **DeepK dual-ACC** Q/K/V, O, gate/up, down → f16 RM (default; requires
      dual-interleaved WH pack from ``REFFT_VISA_LINEAR_DEEPK=1``).
    * planar ``silu_mul_quant`` + LUT + ``pack_act_to_ah`` before down.
    * decode SDPA ``fused_u8i8`` when ``hd>64`` (GLM gqa_group=16).

    GLM-only deltas kept explicit: QKV bias, partial RoPE, sandwich norms
    (post_self_attn / post_mlp), multi-part ring resid handoff on IO[0].

    Strip-MMA fallback only when ``REFFT_VISA_LINEAR_DEEPK=0`` (A/B).
    """
    if resolve_decode_profile() == "cli_fast_v063":
        if part != 0 or m.num_parts > 1:
            raise RuntimeError(
                "cli_fast_v063 decode is pin-all only; use REFFT_DECODE_PROFILE=hmx"
            )
        from glm46v.decode_cli_fast_v063 import (
            build_decode_cli_fast_v063,
        )

        return build_decode_cli_fast_v063(
            m, kv_tile=kv_tile, profile=profile, profile_io_offset=profile_io_offset
        )

    stage_lim = _decode_stage_limit()
    cfg = m.cfg
    H, hd, qh, I = cfg.hidden_pad, cfg.head_dim_pad, cfg.heads, cfg.intermediate_pad
    kvh = cfg.kv_heads
    qw, kvw = cfg.q_width_pad, cfg.kv_width_pad
    nl = m.layers
    lo, hi = m.part_layers(part)
    lm_only = is_lm_head_only_part(m, part)
    b = visa.ProgramBuilder(8 << 20)
    use_tp = _use_decode_tp()
    use_mma = (not use_tp) and _use_mma()
    # Pack dual + DeepK is the qwen3 production path (default ON).
    use_deepk = prefill_linear_deepk_enabled()
    lw = m.local_weights(part) if not lm_only else []
    POS, KVOFF, ROWB, SCROWB, SCOFF = 14, 15, 16, 17, 18

    def mark(region: int) -> None:
        if profile:
            b.profile_mark(region)

    gbytes = cfg.gamma_bytes_per_layer()
    bbytes = cfg.bias_bytes_per_layer()
    per = gbytes + bbytes
    resid = b.frame.alloc_bytes(H * 2, "resid")
    rope = b.frame.alloc_bytes(hd * 2, "rope")
    need_final = part == (
        (m.num_parts - 2)
        if any(is_lm_head_only_part(m, p) for p in range(m.num_parts))
        else (m.num_parts - 1)
    )
    # Batch-load all part norms once (was per-layer DMA wait; 10× small
    # transfers added serial host/DSP queue latency on every token).
    n_part_layers = max(0, hi - lo)
    norms_part = (
        b.frame.alloc_bytes(n_part_layers * per, "norms_part")
        if n_part_layers > 0
        else None
    )
    final_g = b.frame.alloc_bytes(H * 2, "final_g") if need_final else None

    def _finish_dc_early(write_resid: bool = True) -> bytes:
        """Stage bisect exit: optional resid handoff + halt (no lm_head)."""
        if write_resid:
            b.dma_async(10, visa.io_ref(0, 0, H * 2), resid)
            b.dma_wait(10)
        if profile:
            b.profile_mark(0)
            b.reserve_profile_slots(PROF_SLOTS)
            b.set_profile_io_offset(int(profile_io_offset))
        b.require_caps(visa.CAP_DMA_ASYNC | visa.CAP_HVX | visa.CAP_HMX)
        b.halt()
        return b.finish()

    # Decode silu LUT: planar silu_mul_f16 path. M=1 element-shards across
    # 4 HVX ranks, so each rank needs a private gather stage buffer.
    # Strip AH path uses emit_silu_mul_quant_ah (no table) — skip LUT there.
    dc_silu_tbl = None
    dc_silu_stages = None
    if (not lm_only) and use_deepk and silu_lut_enabled():
        dc_silu_tbl = b.frame.alloc_bytes(
            ops.SOFTMAX_TABLE_BYTES, "dc_silu_lut", align=ops.SOFTMAX_TABLE_ALIGN
        )
        b.softmax_table_init(dc_silu_tbl, kind=1)
        dc_silu_stages = [
            b.frame.alloc_bytes(
                ops.SILU_LUT_STAGE_BYTES, f"dc_silu_stage_{t}", align=128
            )
            for t in range(4)
        ]

    mark(PROF_LOAD)
    b.dma_async(10, resid, visa.io_ref(0, 0, H * 2))
    if need_final and final_g is not None:
        b.dma_async(11, final_g, visa.io_ref(0, m.dc_norms + nl * per, H * 2))
        b.dma_wait(11)
    b.dma_async(12, rope, visa.io_ref(0, m.dc_rope, hd * 2))
    b.load_gpr_mem(POS, visa.io_ref(0, m.dc_pos, 4))
    b.dma_wait(10)
    b.dma_wait(12)
    b.load_gpr(ROWB, kvw)
    b.gpr_mul(KVOFF, POS, ROWB)
    b.load_gpr(SCROWB, kvh * 4)
    b.gpr_mul(SCOFF, POS, SCROWB)
    b.load_gpr_f32(3, sdpa_softmax_scale(cfg.head_dim))
    if stage_lim <= 0 and not lm_only:
        return _finish_dc_early(write_resid=True)
    hmx_cfg = None
    if not lm_only:
        # DeepK configures HMX itself; still need setup for strip fallback /
        # HMX U8I8 SDPA A/B. Cheap 16 KiB — always allocate when not lm_only.
        hmx_cfg = b.frame.alloc_bytes(
            visa.HMX_CONFIG_BYTES, "hmx", align=visa.HMX_AH_KTILE_BYTES
        )
        b.hmx_setup(hmx_cfg)
        if stage_lim <= 1:
            return _finish_dc_early(write_resid=True)
    sdpa_path = ops.resolve_sdpa_path(default=ops.SDPA_PATH_FUSED_FP16)
    exp2_tbl = None
    if (not lm_only) and sdpa_path == ops.SDPA_PATH_HMX_U8I8:
        exp2_tbl = b.frame.alloc_bytes(
            ops.SOFTMAX_TABLE_BYTES, "exp2", align=ops.SOFTMAX_TABLE_ALIGN
        )
        b.softmax_table_init(exp2_tbl)

    if lm_only:
        mark(PROF_FINAL)
        _require_dsp_lm_meta(m)
        y = resid  # prior part wrote final-RMS row to IO[0]
        mark(PROF_LMHEAD)
        tok = b.frame.alloc_bytes(4, "lm_tok")
        lm_thr = min(
            4, int(os.environ.get("REFFT_LMHEAD_TP_THREADS", str(LM_HEAD_TP_THREADS)))
        )
        lm_cw = min(
            4,
            int(
                os.environ.get(
                    "REFFT_LMHEAD_COMPUTE_THREADS", str(LM_HEAD_COMPUTE_THREADS)
                )
            ),
        )
        ops.emit_lm_head_argmax_vrmpy(
            b,
            40,
            y,
            H,
            0,
            m.lm_codes_off,
            m.lm_scale_off,
            LM_HEAD_VOCAB_PAD,
            LM_HEAD_TILE_ROWS,
            nsum_off=m.lm_nsum_off,
            online_nsum=False,
            sideband_tile_major=True,
            scale_is_f32=True,
            nsum_is_f32=True,
            threads=lm_thr,
            compute_threads=lm_cw,
            scratch_budget=_lm_scratch_budget(b, I),
            regs=(41, 42, 43),
            dma=(10, 11, 12, 13),
        )
        b.store_gpr_mem(tok, 40)
        b.dma_async(14, visa.io_ref(0, m.dc_hidden_out, 4), tok)
        b.dma_wait(14)
        if profile:
            b.profile_mark(0)
            b.reserve_profile_slots(PROF_SLOTS)
            b.set_profile_io_offset(int(profile_io_offset))
        b.require_caps(visa.CAP_DMA_ASYNC | visa.CAP_HVX | visa.CAP_HMX)
        b.halt()
        return b.finish()

    def _u8_ah_bytes_dc(kk: int) -> int:
        return ah_act_bytes(1, kk) + 4

    def _f16_ah_bytes_dc(nn: int) -> int:
        return fused_ah_out_elems(1, nn) * 2 + 128

    def linear_rm(out_rm_f16, ah_u8, sc, k, n, proj, lix: int):
        """Decode linear → f16 RM (DeepK dual-ACC, qwen3 production path)."""
        page, off = lw[lix][proj]
        emit_linear_u8i4_deepk_dualacc(
            b,
            out_rm_f16.resized(n * 2),
            ah_u8,
            sc,
            1,
            k,
            n,
            page,
            off,
            profile_region=PROF_DEEPK_WALL if profile else 0,
        )

    def linear_rm_strip(out_rm_f16, ah_u8, sc, k, n, proj, lix: int):
        """A/B strip MMA → AH out → transpose RM (DEEPK=0 only)."""
        page, off = lw[lix][proj]
        need = fused_ah_out_elems(1, n) * 2
        tmp = b.frame.alloc_bytes(need + 128, "lin_ah", align=visa.HMX_AH_KTILE_BYTES)
        emit_linear_u8i4_mma_decode(
            b, tmp.resized(need), ah_u8, sc, 1, k, n, page, off, hmx_config=hmx_cfg
        )
        b.transpose_ah_to_rm(
            out_rm_f16.resized(n * 2), tmp.resized(need), 1, n, elem_bytes=2
        )

    def ah_to_rm_dc(rm, ah_f16, n: int) -> None:
        need = fused_ah_out_elems(1, n) * 2
        b.transpose_ah_to_rm(rm, ah_f16.resized(need), 1, n, elem_bytes=2)

    if use_tp:
        raise RuntimeError(
            "HMX AH decode rejects REFFT_LINEAR=tp; "
            "use REFFT_DECODE_PROFILE=cli_fast_v063 for HVX column-proj"
        )
    if not use_mma:
        raise RuntimeError("Tile-IR requires HMX (REFFT_LINEAR=hmx)")

    if norms_part is not None and n_part_layers > 0:
        b.dma_async(
            11, norms_part, visa.io_ref(0, m.dc_norms + lo * per, n_part_layers * per)
        )
        b.dma_wait(11)

    for li, i in enumerate(range(lo, hi)):
        assert norms_part is not None
        norms_layer = norms_part.slice(li * per, per)
        in_g0 = norms_layer.slice(0, H * 2)
        psa_g0 = norms_layer.slice(H * 2, H * 2)
        post_g0 = norms_layer.slice(2 * H * 2, H * 2)
        pmlp_g0 = norms_layer.slice(3 * H * 2, H * 2)
        q_b0 = norms_layer.slice(gbytes, qw * 2)
        k_b0 = norms_layer.slice(gbytes + qw * 2, kvw * 2)
        v_b0 = norms_layer.slice(gbytes + qw * 2 + kvw * 2, kvw * 2)
        # Attn + MLP as separate scopes so I=13696 gate/up does not share
        # VTCM with QKV (8 MiB frame) — same split as qwen3 / prior glm.
        with b.frame.scope():
            attn = b.frame.alloc_bytes(qw * 2, "attn")
            proj = b.frame.alloc_bytes(H * 2, "o")
            # Q/K/V + SDPA in inner scope; free k/v buffers before O proj.
            with b.frame.scope():
                normed = b.frame.alloc_bytes(H * 2, "n")
                act = b.frame.alloc_bytes(
                    _u8_ah_bytes_dc(H), "a_ah", align=visa.HMX_AH_KTILE_BYTES
                )
                q = b.frame.alloc_bytes(qw * 2, "q")
                k = b.frame.alloc_bytes(kvw * 2, "k")
                v = b.frame.alloc_bytes(kvw * 2, "v")
                if not use_deepk:
                    q_ah = b.frame.alloc_bytes(
                        _f16_ah_bytes_dc(qw), "q_ah", align=visa.HMX_AH_KTILE_BYTES
                    )
                    k_ah = b.frame.alloc_bytes(
                        _f16_ah_bytes_dc(kvw), "k_ah", align=visa.HMX_AH_KTILE_BYTES
                    )
                    v_ah = b.frame.alloc_bytes(
                        _f16_ah_bytes_dc(kvw), "v_ah", align=visa.HMX_AH_KTILE_BYTES
                    )
                mark(PROF_ATTN_IN)
                ops.emit_rmsnorm_loop(b, normed, resid, in_g0, 1, H, cfg.rms_eps)
                emit_quant_u8_ah(b, act, normed, 1, H)
                if stage_lim <= 2:
                    return _finish_dc_early(write_resid=True)
                ah_qkv = act.resized(ah_act_bytes(1, H))
                sc_h = act.slice(ah_act_bytes(1, H), 4)
                pq, oq = lw[li]["q"]
                pk, ok = lw[li]["k"]
                pv, ov = lw[li]["v"]
                mark(PROF_QKV_LIN)
                if use_deepk:
                    emit_linear_u8i4_deepk_dualacc(
                        b,
                        q,
                        ah_qkv,
                        sc_h,
                        1,
                        H,
                        qw,
                        pq,
                        oq,
                        profile_region=PROF_DEEPK_WALL if profile else 0,
                    )
                    if stage_lim <= 3:
                        return _finish_dc_early(write_resid=True)
                    emit_linear_u8i4_deepk_dualacc(
                        b,
                        k,
                        ah_qkv,
                        sc_h,
                        1,
                        H,
                        kvw,
                        pk,
                        ok,
                        profile_region=PROF_DEEPK_WALL if profile else 0,
                    )
                    emit_linear_u8i4_deepk_dualacc(
                        b,
                        v,
                        ah_qkv,
                        sc_h,
                        1,
                        H,
                        kvw,
                        pv,
                        ov,
                        profile_region=PROF_DEEPK_WALL if profile else 0,
                    )
                else:
                    if stage_lim <= 3:
                        emit_linear_u8i4_mma_decode(
                            b,
                            q_ah.resized(fused_ah_out_elems(1, qw) * 2),
                            ah_qkv,
                            sc_h,
                            1,
                            H,
                            qw,
                            pq,
                            oq,
                            hmx_config=hmx_cfg,
                        )
                        ah_to_rm_dc(q, q_ah, qw)
                        return _finish_dc_early(write_resid=True)
                    emit_linear_qkv_u8i4_decode(
                        b,
                        q_ah.resized(fused_ah_out_elems(1, qw) * 2),
                        k_ah.resized(fused_ah_out_elems(1, kvw) * 2),
                        v_ah.resized(fused_ah_out_elems(1, kvw) * 2),
                        ah_qkv,
                        sc_h,
                        1,
                        H,
                        qw,
                        kvw,
                        kvw,
                        pq,
                        oq,
                        pk,
                        ok,
                        pv,
                        ov,
                        hmx_config=hmx_cfg,
                    )
                    ah_to_rm_dc(q, q_ah, qw)
                    ah_to_rm_dc(k, k_ah, kvw)
                    ah_to_rm_dc(v, v_ah, kvw)
                mark(PROF_ATTN_IN)
                ops.emit_bias_add_f16(b, q, q, q_b0, 1, qw)
                ops.emit_bias_add_f16(b, k, k, k_b0, 1, kvw)
                ops.emit_bias_add_f16(b, v, v, v_b0, 1, kvw)
                mark(PROF_ROPE)
                kq = b.frame.alloc_bytes(kvw + kvh * 4, "kq")
                vq = b.frame.alloc_bytes(kvw + kvh * 4, "vq")
                ops.emit_rope(
                    b, q, q, rope, hd, qh, 1, threads=4, rotary_dim=cfg.rotary_dim
                )
                ops.emit_rope(
                    b, k, k, rope, hd, kvh, 1, threads=4, rotary_dim=cfg.rotary_dim
                )
                ops.emit_kv_quant_u8_fan(b, kq, k, vq, v, kvh, hd)
                mark(PROF_KV_EXPORT)
                kc, ks, vc, vs = cache_offsets(m, i)
                b.memcpy(visa.io_ref(1, kc, kvw), kq.resized(kvw))
                b.index_last(dst=KVOFF)
                b.memcpy(visa.io_ref(1, ks, kvh * 4), kq.slice(kvw, kvh * 4))
                b.index_last(dst=SCOFF)
                b.memcpy(visa.io_ref(1, vc, kvw), vq.resized(kvw))
                b.index_last(dst=KVOFF)
                b.memcpy(visa.io_ref(1, vs, kvh * 4), vq.slice(kvw, kvh * 4))
                b.index_last(dst=SCOFF)
                if stage_lim <= 4:
                    return _finish_dc_early(write_resid=True)
                mark(PROF_SDPA)
                cap = m.kv_capacity
                if sdpa_path in (ops.SDPA_PATH_FLASH_HMX, ops.SDPA_PATH_AUTO):
                    decode_sdpa_path = (
                        ops.SDPA_PATH_FUSED_U8I8
                        if hd > 64
                        else ops.SDPA_PATH_FUSED_FP16
                    )
                elif sdpa_path == ops.SDPA_PATH_FUSED_FP16 and hd > 64:
                    decode_sdpa_path = ops.SDPA_PATH_FUSED_U8I8
                else:
                    decode_sdpa_path = sdpa_path
                if decode_sdpa_path == ops.SDPA_PATH_HMX_U8I8 and exp2_tbl is None:
                    exp2_tbl = b.frame.alloc_bytes(
                        ops.SOFTMAX_TABLE_BYTES, "exp2", align=ops.SOFTMAX_TABLE_ALIGN
                    )
                    b.softmax_table_init(exp2_tbl)
                sdpa_thr = 4 if (kvh % 4) == 0 else max(1, min(4, kvh))
                sdpa_thr = max(
                    1,
                    min(
                        sdpa_thr,
                        int(os.environ.get("REFFT_DECODE_SDPA_THREADS", str(sdpa_thr))),
                    ),
                )
                hmx_tile = kv_tile
                if decode_sdpa_path == ops.SDPA_PATH_HMX_U8I8:
                    hmx_tile = 64 if (cap % 64) == 0 else 32
                    if (cap % hmx_tile) != 0:
                        raise RuntimeError(
                            f"decode HMX SDPA: cap={cap} not divisible by "
                            f"tile={hmx_tile}"
                        )
                if decode_sdpa_path in (
                    ops.SDPA_PATH_FUSED_U8I8,
                    ops.SDPA_PATH_FLASH_I8,
                ):
                    layer_bytes = 2 * cap * kvw + 2 * cap * kvh * 4
                    layer = visa.io_ref(1, kc, layer_bytes)
                    ops.emit_sdpa(
                        b,
                        attn,
                        q,
                        layer,
                        layer,
                        hd,
                        qh,
                        kvh,
                        1,
                        scale_gpr=3,
                        kv_tile=kv_tile,
                        base_pos_gpr=POS,
                        kv_capacity=cap,
                        k_scale=visa.io_ref(1, ks, cap * kvh * 4),
                        v_scale=visa.io_ref(1, vs, cap * kvh * 4),
                        hmx_config=hmx_cfg,
                        path=decode_sdpa_path,
                        threads=sdpa_thr,
                    )
                else:
                    ops.emit_sdpa(
                        b,
                        attn,
                        q,
                        visa.io_ref(1, kc, cap * kvw),
                        visa.io_ref(1, vc, cap * kvw),
                        hd,
                        qh,
                        kvh,
                        1,
                        scale_gpr=3,
                        kv_tile=hmx_tile,
                        base_pos_gpr=POS,
                        kv_capacity=cap,
                        k_scale=visa.io_ref(1, ks, cap * kvh * 4),
                        v_scale=visa.io_ref(1, vs, cap * kvh * 4),
                        hmx_config=hmx_cfg,
                        exp2_table=exp2_tbl,
                        path=decode_sdpa_path,
                        threads=sdpa_thr,
                    )
                if stage_lim <= 5:
                    return _finish_dc_early(write_resid=True)
            # O proj: only attn lives from the inner scope.
            mark(PROF_O_PROJ)
            mark(PROF_O_QUANT)
            act2 = b.frame.alloc_bytes(
                _u8_ah_bytes_dc(qw), "a2_ah", align=visa.HMX_AH_KTILE_BYTES
            )
            emit_quant_u8_ah(b, act2, attn, 1, qw)
            mark(PROF_O_LIN)
            if use_deepk:
                linear_rm(
                    proj,
                    act2.resized(ah_act_bytes(1, qw)),
                    act2.slice(ah_act_bytes(1, qw), 4),
                    qw,
                    H,
                    "o",
                    li,
                )
            else:
                linear_rm_strip(
                    proj,
                    act2.resized(ah_act_bytes(1, qw)),
                    act2.slice(ah_act_bytes(1, qw), 4),
                    qw,
                    H,
                    "o",
                    li,
                )
            mark(PROF_O_PROJ)
            # Sandwich post_self_attn RMSNorm (GLM vs Qwen3). Opt-out for
            # perf ceiling A/B only: REFFT_GLM_SKIP_SANDWICH=1 (breaks match).
            if os.environ.get("REFFT_GLM_SKIP_SANDWICH", "").strip() not in (
                "1",
                "true",
                "yes",
                "on",
            ):
                ops.emit_rmsnorm_loop(b, proj, proj, psa_g0, 1, H, cfg.rms_eps)
            emit_residual_add(b, resid, resid, proj, H, threads=4)
            if stage_lim <= 6:
                return _finish_dc_early(write_resid=True)

        with b.frame.scope():
            mark(PROF_MLP_IN)
            mlp = b.frame.alloc_bytes(H * 2, "m")
            pg, og = lw[li]["gate"]
            pu, ou = lw[li]["up"]
            if use_deepk:
                # DeepK gate/up (f16 RM) → silu_mul_f16 → quant_u8_ah → DeepK
                # down. quant_u8_ah writes the AH grid directly (no pack_act_to_ah
                # pass over I=13696).
                #
                # Frame order matters for the DeepK VTCM tail:
                #   * h_f16 is only ~27 KiB (planar I) — live across gate/up is fine
                #   * ah_down is ah_act_bytes(1,I)≈856 KiB (full 64-row mblock) —
                #     must NOT be allocated during gate/up, or the stream engine
                #     loses most of its dual-buffer slots on K=I
                # Nested scopes free gate/up + act AH before ah_down / down.
                h_f16 = b.frame.alloc_bytes(I * 2, "h_f16")
                with b.frame.scope():
                    normed = b.frame.alloc_bytes(H * 2, "n")
                    act = b.frame.alloc_bytes(
                        _u8_ah_bytes_dc(H), "a_ah", align=visa.HMX_AH_KTILE_BYTES
                    )
                    ops.emit_rmsnorm_loop(b, normed, resid, post_g0, 1, H, cfg.rms_eps)
                    emit_quant_u8_ah(b, act, normed, 1, H)
                    ah_mlp = act.resized(ah_act_bytes(1, H))
                    sc_h = act.slice(ah_act_bytes(1, H), 4)
                    with b.frame.scope():
                        gate_rm = b.frame.alloc_bytes(I * 2, "g_rm")
                        up_rm = b.frame.alloc_bytes(I * 2, "u_rm")
                        mark(PROF_MLP_GATE_UP)
                        emit_linear_gate_up_u8i4_deepk(
                            b,
                            gate_rm,
                            up_rm,
                            ah_mlp,
                            sc_h,
                            1,
                            H,
                            I,
                            pg,
                            og,
                            pu,
                            ou,
                            profile_region=(PROF_DEEPK_WALL if profile else 0),
                        )
                        mark(PROF_MLP_SILU)
                        ops.emit_silu_mul_f16(
                            b,
                            h_f16,
                            gate_rm,
                            up_rm,
                            1,
                            I,
                            table=dc_silu_tbl,
                            stages=dc_silu_stages,
                        )
                mark(PROF_MLP_DOWN)
                ah_down = b.frame.alloc_bytes(
                    _u8_ah_bytes_dc(I), "down_ah", align=visa.HMX_AH_KTILE_BYTES
                )
                mark(PROF_DOWN_PACK)
                emit_quant_u8_ah(b, ah_down, h_f16, 1, I)
                mark(PROF_DOWN_LIN)
                linear_rm(
                    mlp,
                    ah_down.resized(ah_act_bytes(1, I)),
                    ah_down.slice(ah_act_bytes(1, I), 4),
                    I,
                    H,
                    "down",
                    li,
                )
                mark(PROF_MLP_DOWN)
            else:
                normed = b.frame.alloc_bytes(H * 2, "n")
                act = b.frame.alloc_bytes(
                    _u8_ah_bytes_dc(H), "a_ah", align=visa.HMX_AH_KTILE_BYTES
                )
                ops.emit_rmsnorm_loop(b, normed, resid, post_g0, 1, H, cfg.rms_eps)
                emit_quant_u8_ah(b, act, normed, 1, H)
                ah_mlp = act.resized(ah_act_bytes(1, H))
                sc_h = act.slice(ah_act_bytes(1, H), 4)
                h_u8 = b.frame.alloc_bytes(
                    _u8_ah_bytes_dc(I), "h_ah", align=visa.HMX_AH_KTILE_BYTES
                )
                with b.frame.scope():
                    gate_ah = b.frame.alloc_bytes(
                        _f16_ah_bytes_dc(I), "g_ah", align=visa.HMX_AH_KTILE_BYTES
                    )
                    up_ah = b.frame.alloc_bytes(
                        _f16_ah_bytes_dc(I), "u_ah", align=visa.HMX_AH_KTILE_BYTES
                    )
                    mark(PROF_MLP_GATE_UP)
                    emit_linear_gate_up_u8i4_decode(
                        b,
                        gate_ah.resized(fused_ah_out_elems(1, I) * 2),
                        up_ah.resized(fused_ah_out_elems(1, I) * 2),
                        ah_mlp,
                        sc_h,
                        1,
                        H,
                        I,
                        pg,
                        og,
                        pu,
                        ou,
                        hmx_config=hmx_cfg,
                    )
                    mark(PROF_MLP_SILU)
                    ops.emit_silu_mul_quant_ah(
                        b,
                        h_u8,
                        gate_ah.resized(fused_ah_out_elems(1, I) * 2),
                        up_ah.resized(fused_ah_out_elems(1, I) * 2),
                        1,
                        I,
                    )
                mark(PROF_MLP_DOWN)
                linear_rm_strip(
                    mlp,
                    h_u8.resized(ah_act_bytes(1, I)),
                    h_u8.slice(ah_act_bytes(1, I), 4),
                    I,
                    H,
                    "down",
                    li,
                )
            # Sandwich post_mlp RMSNorm (GLM). See REFFT_GLM_SKIP_SANDWICH.
            if os.environ.get("REFFT_GLM_SKIP_SANDWICH", "").strip() not in (
                "1",
                "true",
                "yes",
                "on",
            ):
                ops.emit_rmsnorm_loop(b, mlp, mlp, pmlp_g0, 1, H, cfg.rms_eps)
            emit_residual_add(b, resid, resid, mlp, H, threads=4)
            if stage_lim <= 7:
                return _finish_dc_early(write_resid=True)

    has_lm_child = any(is_lm_head_only_part(m, p) for p in range(m.num_parts))
    last_layer_part = (m.num_parts - 2) if has_lm_child else (m.num_parts - 1)
    mark(PROF_FINAL)
    if part == last_layer_part and has_lm_child:
        y = b.frame.alloc_bytes(H * 2, "y")
        ops.emit_rmsnorm_loop(b, y, resid, final_g, 1, H, cfg.rms_eps)
        b.dma_async(10, visa.io_ref(0, 0, H * 2), y)
        b.dma_wait(10)
    elif part == last_layer_part:
        _require_dsp_lm_meta(m)
        y = b.frame.alloc_bytes(H * 2, "y")
        ops.emit_rmsnorm_loop(b, y, resid, final_g, 1, H, cfg.rms_eps)
        mark(PROF_LMHEAD)
        tok = b.frame.alloc_bytes(4, "lm_tok")
        lm_thr = min(
            4, int(os.environ.get("REFFT_LMHEAD_TP_THREADS", str(LM_HEAD_TP_THREADS)))
        )
        lm_cw = min(
            4,
            int(
                os.environ.get(
                    "REFFT_LMHEAD_COMPUTE_THREADS", str(LM_HEAD_COMPUTE_THREADS)
                )
            ),
        )
        pbase = int(m.part_first_page[part])
        lm_local = int(m.lm_page) - pbase
        ops.emit_lm_head_argmax_vrmpy(
            b,
            40,
            y,
            H,
            lm_local,
            m.lm_codes_off,
            m.lm_scale_off,
            LM_HEAD_VOCAB_PAD,
            LM_HEAD_TILE_ROWS,
            nsum_off=m.lm_nsum_off,
            online_nsum=False,
            sideband_tile_major=True,
            scale_is_f32=True,
            nsum_is_f32=True,
            threads=lm_thr,
            compute_threads=lm_cw,
            scratch_budget=_lm_scratch_budget(b, cfg.intermediate_pad),
            regs=(41, 42, 43),
            dma=(10, 11, 12, 13),
        )
        b.store_gpr_mem(tok, 40)
        b.dma_async(14, visa.io_ref(0, m.dc_hidden_out, 4), tok)
        b.dma_wait(14)
    else:
        b.dma_async(10, visa.io_ref(0, 0, H * 2), resid)
        b.dma_wait(10)
    if profile:
        b.profile_mark(0)
        b.reserve_profile_slots(PROF_SLOTS)
        b.set_profile_io_offset(int(profile_io_offset))
    b.require_caps(visa.CAP_DMA_ASYNC | visa.CAP_HVX | visa.CAP_HMX)
    b.halt()
    return b.finish()


# ---------------------------------------------------------------------------
# Host IO + embed (token ids always from DSP lm_head; no host argmax)
# ---------------------------------------------------------------------------


def embed_ids(
    pkg: SafeTensorsRepo,
    cfg: Glm46vConfig,
    ids: Sequence[int],
    vision_tokens: np.ndarray | None = None,
    image_token_id: int | None = None,
) -> np.ndarray:
    """ids → f16 residual [T, H_pad] from native U8 embed + F32 scale.

    Dequants **only the selected rows** — never materialises V×H f32.
    """
    del vision_tokens, image_token_id  # text-only
    key = "model.language_model.embed_tokens.weight"
    enc = pkg.encoding(key) or {}
    kind = enc.get("quant_dtype", "ufixed8")
    if kind not in ("ufixed8", "ufixed4x2"):
        raise TypeError(f"embed expect ufixed8/ufixed4x2, got {kind}")
    zp = int(enc.get("zero_point", 8 if kind == "ufixed4x2" else 128))
    raw = pkg.u8(key)
    scales = pkg.scale_f32(key)
    Hp = cfg.hidden_pad
    Hn = cfg.hidden
    if kind == "ufixed4x2":
        orig = enc.get("shape")
        out_cols = (
            int(orig[1])
            if orig is not None and len(orig) == 2
            else (int(raw.shape[1]) * 2)
        )
        # Unpack once; host embed only touches selected rows' codes.
        codes = _unpack_ufixed4x2_u4(raw, out_cols=out_cols)
    else:
        codes = raw  # [V, H] native U8
    take = min(int(codes.shape[1]), Hn, Hp)
    out = np.zeros((len(ids), Hp), dtype=np.float32)
    for ti, tid in enumerate(ids):
        tid = int(tid)
        if tid < 0 or tid >= cfg.vocab:
            raise ValueError(f"token {tid} OOB")
        # real = (code - zp) * scale  — row only
        row = (codes[tid, :take].astype(np.int16) - zp).astype(np.float32)
        out[ti, :take] = row * float(scales[tid])
    return f32_to_f16_bits(out)


def pack_prefill_io(
    pkg: SafeTensorsRepo,
    m: Layout,
    resid_f16: np.ndarray,
    *,
    base_pos: int = 0,
    lm_token_row: int | None = None,
) -> bytes:
    """Pack one prefill-chunk IO window (real length, absolute RoPE).

    ``resid_f16`` is ``[C, H_pad]`` for **this chunk only**. ``base_pos`` is the
    absolute sequence start so RoPE angles are for positions
    ``[base_pos, base_pos+C)`` (required for multi-chunk prefill).

    ``lm_token_row`` selects the residual row for final RMS / lm_head (default
    ``C-1``). Right-padded short prompts pass ``C_real-1``.
    """
    cfg = m.cfg
    C = int(resid_f16.shape[0])
    if base_pos < 0:
        raise ValueError(f"base_pos must be >= 0, got {base_pos}")
    lm_row = int(C - 1 if lm_token_row is None else lm_token_row)
    if lm_row < 0 or lm_row >= C:
        raise ValueError(f"lm_token_row={lm_row} out of range for C={C}")
    Hp, hdp = cfg.hidden_pad, cfg.head_dim_pad
    # Room for token u32 + runtime lm_token_row u32 past the hidden dump.
    total = max(m.pf_in + m.pf_out, int(m.pf_lm_token_row) + 4)
    io = bytearray(total)
    raw = np.asarray(resid_f16, dtype=np.uint16).reshape(-1)
    if raw.size * 2 != m.pf_resid:
        raise ValueError(f"resid size {raw.size * 2} != pf_resid {m.pf_resid}")
    io[0 : m.pf_resid] = raw.tobytes()
    # Absolute RoPE: build [0, base_pos+C) then slice the chunk window.
    # Env REFFT_GLM_ROTARY_DIM: 0 / head_dim → half-split table; else partial.
    _rd_env = os.environ.get("REFFT_GLM_ROTARY_DIM", "").strip()
    _rd = int(_rd_env) if _rd_env != "" else int(cfg.rotary_dim)
    if _rd == 0 or _rd == hdp:
        _logical = hdp  # half-split full-head table
    else:
        _logical = _rd
    rope_full = fill_rope_table(
        base_pos + C, hdp, cfg.rope_theta, logical_head_dim=_logical
    )
    rope_chunk = rope_full[base_pos : base_pos + C]
    io[m.pf_resid : m.pf_resid + m.pf_rope] = rope_chunk.tobytes()
    off = m.pf_resid + m.pf_rope
    qw_p, kv_p = cfg.q_width_pad, cfg.kv_width_pad
    for l in range(m.layers):
        p = f"model.language_model.layers.{l}."
        # Sandwich order matches build_prefill/decode slices.
        for name in (
            "input_layernorm.weight",
            "post_self_attn_layernorm.weight",
            "post_attention_layernorm.weight",
            "post_mlp_layernorm.weight",
        ):
            g = rms_gamma_pad(_gamma_f32(pkg, p + name), cfg.hidden, Hp)
            io[off : off + Hp * 2] = f32_to_f16_bits(g).tobytes()
            off += Hp * 2
        # Q/K/V attention bias (HF attention_bias=true).
        for bname, width in (
            ("self_attn.q_proj.bias", qw_p),
            ("self_attn.k_proj.bias", kv_p),
            ("self_attn.v_proj.bias", kv_p),
        ):
            blob = _dense_f16_bits_vec(pkg, p + bname, width)
            io[off : off + width * 2] = blob
            off += width * 2
    g = rms_gamma_pad(
        _gamma_f32(pkg, "model.language_model.norm.weight"), cfg.hidden, Hp
    )
    io[off : off + Hp * 2] = f32_to_f16_bits(g).tobytes()
    # Runtime final-token row for DSP prefill (right-pad aware).
    if int(m.pf_lm_token_row) + 4 > len(io):
        io.extend(b"\x00" * (int(m.pf_lm_token_row) + 4 - len(io)))
    struct.pack_into("<I", io, int(m.pf_lm_token_row), lm_row)
    return bytes(io)


def pack_decode_io(
    pkg: SafeTensorsRepo,
    m: Layout,
    resid_row_f16: np.ndarray,
    pos: int,
    norms_f16: bytes | None = None,
) -> bytes:
    """One-token decode IO: resid | pos | rope[pos] | γ… | (out room).

    ``norms_f16`` is the packed f16 gamma blob (all layers + final). Pass a
    cached blob from :func:`pack_norm_gammas_f16` — re-building 2L+1 norms every
    decode step is pure host waste (γ never changes across steps).
    """
    cfg = m.cfg
    Hp, hdp = cfg.hidden_pad, cfg.head_dim_pad
    total = m.dc_in + Hp * 2
    io = bytearray(total)
    row = np.asarray(resid_row_f16, dtype=np.uint16).reshape(-1)
    if row.size * 2 != m.dc_hidden:
        raise ValueError(f"decode resid {row.size * 2} != {m.dc_hidden}")
    io[0 : m.dc_hidden] = row.tobytes()
    struct.pack_into("<I", io, m.dc_pos, pos)
    # Only need rope at `pos`; still build table 0..pos for correct angles.
    _rd_env = os.environ.get("REFFT_GLM_ROTARY_DIM", "").strip()
    _rd = int(_rd_env) if _rd_env != "" else int(cfg.rotary_dim)
    if _rd == 0 or _rd == hdp:
        _logical = hdp
    else:
        _logical = _rd
    rope = fill_rope_table(pos + 1, hdp, cfg.rope_theta, logical_head_dim=_logical)
    io[m.dc_rope : m.dc_rope + hdp * 2] = rope[pos].tobytes()
    if norms_f16 is None:
        norms_f16 = pack_norm_gammas_f16(pkg, m)
    n_bytes = m.dc_in - m.dc_norms
    if len(norms_f16) != n_bytes:
        raise ValueError(f"norms blob {len(norms_f16)} != layout {n_bytes}")
    io[m.dc_norms : m.dc_norms + n_bytes] = norms_f16
    return bytes(io)


def _dense_f16_bits_vec(pkg: SafeTensorsRepo, name: str, n_pad: int) -> bytes:
    """Dense γ/bias → padded f16 bits (native BF16/F16/F32 read, no weight expand)."""
    if not pkg.has(name):
        raise KeyError(name)
    bits = pkg.dense_f16_bits(name).reshape(-1)
    n = int(bits.size)
    if n > n_pad:
        raise ValueError(f"{name}: len {n} > pad {n_pad}")
    if n == n_pad:
        return bits.astype(np.uint16).tobytes()
    out = np.zeros((n_pad,), dtype=np.uint16)
    out[:n] = bits
    return out.tobytes()


def _gamma_f32(pkg: SafeTensorsRepo, name: str) -> np.ndarray:
    """Load dense γ / bias as f32 for rms_gamma_pad math only (small vectors)."""
    if not pkg.has(name):
        raise KeyError(name)
    # Round-trip f16 bits → f32 for pad scaling (H≈4k, not a weight matrix).
    bits = pkg.dense_f16_bits(name).reshape(-1)
    return np.frombuffer(
        np.asarray(bits, dtype=np.uint16).tobytes(), dtype=np.float16
    ).astype(np.float32)


def pack_norm_gammas_f16(pkg: SafeTensorsRepo, m: Layout) -> bytes:
    """Pack sandwich γ + QKV bias + final γ as f16 (cached across decode steps)."""
    cfg = m.cfg
    Hp = cfg.hidden_pad
    qw_p, kv_p = cfg.q_width_pad, cfg.kv_width_pad
    parts: list[bytes] = []
    for l in range(m.layers):
        p = f"model.language_model.layers.{l}."
        for name in (
            "input_layernorm.weight",
            "post_self_attn_layernorm.weight",
            "post_attention_layernorm.weight",
            "post_mlp_layernorm.weight",
        ):
            # RMS pad may scale; use f32 path for correctness on tiny vectors.
            g = rms_gamma_pad(_gamma_f32(pkg, p + name), cfg.hidden, Hp)
            parts.append(f32_to_f16_bits(g).tobytes())
        for bname, width in (
            ("self_attn.q_proj.bias", qw_p),
            ("self_attn.k_proj.bias", kv_p),
            ("self_attn.v_proj.bias", kv_p),
        ):
            parts.append(_dense_f16_bits_vec(pkg, p + bname, width))
    g = rms_gamma_pad(
        _gamma_f32(pkg, "model.language_model.norm.weight"), cfg.hidden, Hp
    )
    parts.append(f32_to_f16_bits(g).tobytes())
    return b"".join(parts)


# ---------------------------------------------------------------------------
# Session: ResourceSession + VISA text model
# ---------------------------------------------------------------------------


class Glm46vVisaModel:
    """Host-owned Qwen3 runner: pack text WH-I4 → VISA DSP (text-only).

    Prefer constructing via :func:`create_model` (sets ``_weight_map``).
    """

    def __init__(self, *args, **kwargs) -> None:
        raise RuntimeError("use create_model(...)")

    def _register_programs(self, C: int) -> None:
        if self._pf_prog is not None and self._pf_C == C:
            return
        if self._pf_prog is not None:
            self.sess.prog_drop(self._pf_prog)
            self.sess.prog_drop(self._dc_prog)
        # rebuild layout extents for this C
        self.layout = make_layouts(self.cfg, self.n_layers, C, self.max_new)
        # weights map already set
        pages, lmap = [], self.layout.weights  # keep weights
        # re-fetch weights from previous layout - fix: store weights separately
        raise RuntimeError("internal: use _bind_programs")

    def _apply_lm_meta(self, lay: Layout) -> None:
        """Copy DSP lm_head page offsets from create_model onto ``lay``."""
        lm = getattr(self, "_lm_meta", None) or {}
        lay.lm_page = int(lm.get("page", -1))
        lay.lm_codes_off = int(lm.get("codes_off", 0))
        lay.lm_nsum_off = int(lm.get("nsum_off", 0))
        lay.lm_scale_off = int(lm.get("scale_off", 0))
        if lay.lm_nsum_off <= 0 and lay.lm_scale_off > lay.lm_codes_off:
            lay.lm_nsum_off = lay.lm_scale_off - lay.cfg.vocab * 4

    def bind_programs(
        self,
        C: int,
        weight_map: list[dict[str, tuple[int, int]]],
        *,
        profile_decode: bool = False,
        prefill_only: bool = False,
        lm_token_row: int | None = None,
        kv_tokens: int | None = None,
    ) -> None:
        """Register paged prefill/decode (ring weight scheduler, not pin-all).

        One prefill program for program length ``C`` (may be M-aligned pad).
        ``lm_token_row`` selects the real last token when ``C`` is padded.
        """
        for pid in list((getattr(self, "_pf_progs", None) or {}).values()):
            try:
                self.sess.prog_drop(int(pid))
            except Exception:
                pass
        if self._pf_prog is not None:
            try:
                self.sess.prog_drop(self._pf_prog)
            except Exception:
                pass
        if self._dc_prog is not None:
            try:
                self.sess.prog_drop(self._dc_prog)
            except Exception:
                pass
        self._pf_progs = {}
        self._pf_prog = None

        if C <= 0:
            raise ValueError("empty prompt")
        # Server generate takes a single prefill program — always one chunk.
        chunk_sz = C
        chunks = [(0, C)]
        kv_cap = int(kv_tokens) if kv_tokens is not None else (C + self.max_new)
        lay = make_layouts(self.cfg, self.n_layers, C, self.max_new, kv_tokens=kv_cap)
        attach_weight_parts(lay, weight_map, getattr(self, "_lm_meta", {}) or {})
        self.layout = lay
        self._prompt_len = C
        self._prefill_chunks = chunks
        self._prefill_chunk_sz = chunk_sz
        self._lm_token_row = int(C - 1) if lm_token_row is None else int(lm_token_row)
        window = resolve_resident_window()

        need = max(
            lay.pf_token_out + 4,
            lay.dc_in + self.cfg.hidden_pad * 2,
        )
        if need > self._profile_io_offset:
            raise RuntimeError(
                f"io need {need} > profile base {self._profile_io_offset}; "
                f"raise max_prompt"
            )

        extras = [self.cache_id]
        n_parts = lay.num_parts
        total_pf_bytes = 0
        pf_lay = lay
        parts: list[tuple[bytes, list[int]]] = []
        for p in range(n_parts):
            run_lm = bool(
                is_lm_head_only_part(pf_lay, p)
                or (
                    not any(is_lm_head_only_part(pf_lay, q) for q in range(n_parts))
                    and p == n_parts - 1
                )
            )
            img = build_prefill_program(
                pf_lay,
                C,
                base_pos=0,
                run_lm_head=run_lm,
                part=p,
                lm_token_row=self._lm_token_row,
            )
            wids = part_weight_global_ids(self.weight_ids, pf_lay, p)
            parts.append((img, wids))
            total_pf_bytes += len(img)
        pid = self.sess.prog_register_paged(
            self.io_id, parts, extras, resident_window=window
        )
        self._pf_progs[(0, C, True)] = pid
        self._pf_prog = pid
        self._pf_chunk_layout = pf_lay
        if parts:
            self._pf_scratch = struct.unpack_from("<11I", parts[0][0], 0)[5]

        dc_bytes = 0
        if prefill_only:
            self._dc_prog = None
        else:
            dc_parts: list[tuple[bytes, list[int]]] = []
            for p in range(n_parts):
                img = build_decode_program(
                    lay,
                    profile=profile_decode,
                    profile_io_offset=(
                        self._profile_io_offset if profile_decode else 0
                    ),
                    part=p,
                )
                wids = part_weight_global_ids(self.weight_ids, lay, p)
                dc_parts.append((img, wids))
                dc_bytes += len(img)
            self._dc_prog = self.sess.prog_register_paged(
                self.io_id, dc_parts, extras, resident_window=window
            )
        self._pf_C = C
        self._dc_profiled = profile_decode
        print(
            f"[glm46v] registered paged parts={n_parts} "
            f"window={window} prefill_chunks=1 "
            f"progs=1 decode={dc_bytes}B "
            f"pf_images={total_pf_bytes}B"
            f"{' (prefill_only)' if prefill_only else ''} "
            f"C={C} layers={lay.layers} "
            f"H={lay.hidden} hd={lay.head_dim} "
            f"pf_scratch={getattr(self, '_pf_scratch', 0)}B "
            f"(vtcm tail={(8 << 20) - getattr(self, '_pf_scratch', 0)}B)"
            f"{' profile=on' if profile_decode else ''}",
            flush=True,
        )

    def _ensure_embed_page(self) -> int:
        """Upload f16[V][H_pad] embed table once for server ``sess.generate``.

        Streams native **U8 codes + F32 scale** → f16 rows (no full V×H f32).
        ``PageRole.HOST`` — AP-only embed lookup.
        """
        eid = getattr(self, "_embed_page_id", None)
        if eid is not None:
            return int(eid)
        key = "model.language_model.embed_tokens.weight"
        enc = self.pkg.encoding(key) or {}
        zp = int(enc.get("zero_point", 128))
        codes = self.pkg.u8(key)
        scales = self.pkg.scale_f32(key)
        V, Hn = int(codes.shape[0]), int(codes.shape[1])
        Hp = self.cfg.hidden_pad
        if V != self.cfg.vocab:
            raise ValueError(f"embed vocab {V} != cfg {self.cfg.vocab}")
        take = min(Hn, Hp)
        total = V * Hp * 2
        pid = self.sess.alloc_page(PageRole.HOST, Access.READ_ONLY, total)
        chunk = 2048
        for lo in range(0, V, chunk):
            hi = min(V, lo + chunk)
            q = codes[lo:hi, :take].astype(np.int16) - zp
            rows = q.astype(np.float32) * scales[lo:hi, None]
            if take < Hp:
                pad = np.zeros((hi - lo, Hp), dtype=np.float32)
                pad[:, :take] = rows
                rows = pad
            blob = f32_to_f16_bits(rows).tobytes()
            self.sess.page_write(pid, lo * Hp * 2, blob)
        self.sess.page_map(pid)
        self._embed_page_id = pid
        print(
            f"[glm46v] embed table page={pid} "
            f"{total / 1e6:.1f} MB f16[{V},{Hp}] (HOST, U8 stream)",
            flush=True,
        )
        return pid

    def switch_weight_layout(self, layout: str) -> None:
        """Refill pin-all weight pages in place (WH ↔ RM, same offsets).

        Server-local ``repo_to_page`` — no host re-upload. Used after prefill
        so decode can run v0.6.3 row-major LinearColumnProj without a second
        pin-all set (VA budget).
        """
        raw = str(layout).lower()
        want_rm = raw in ("rm", "row_major", "planar")
        live = getattr(self, "_weight_layout_live", "wh")
        live_rm = live == "rm"
        if live_rm == want_rm:
            return
        paths = (
            getattr(self, "_rm_page_paths", None)
            if want_rm
            else getattr(self, "_wh_page_paths", None)
        )
        sizes = getattr(self, "_page_nbytes", None) or []
        if not paths or len(paths) != len(self.weight_ids):
            raise RuntimeError(
                f"switch_weight_layout({layout}): missing dual bins "
                f"(paths={len(paths or [])} weights={len(self.weight_ids)})"
            )
        t0 = time.time()
        for pid, path, nbytes in zip(self.weight_ids, paths, sizes):
            rid, _ = self.sess.repo_open(path, writable=False)
            try:
                self.sess.repo_to_page(rid, 0, pid, 0, int(nbytes))
            finally:
                self.sess.repo_close(rid)
        # Prefill WH may be dual-interleaved (DeepK); keep the dual tag so a
        # later generate does not re-copy the same page as a no-op miss.
        if want_rm:
            self._weight_layout_live = "rm"
        else:
            self._weight_layout_live = (
                "wh_dual" if prefill_linear_deepk_enabled() else "wh"
            )
        print(
            f"[glm46v] weight layout → {self._weight_layout_live} "
            f"({len(paths)} pages, {(time.time() - t0) * 1000:.0f} ms)",
            flush=True,
        )

    def generate(
        self,
        input_ids: Sequence[int],
        max_new_tokens: int | None = None,
        image_path: str | None = None,
        prefill_only: bool = False,
    ) -> list[int]:
        """Init + stage pages, then **server** ``sess.generate`` only.

        Python owns pack/bind/IO write/cache zero. Ring page schedule and the
        prefill+decode token loop run entirely on the visa_server (AP steady
        clock). No client ``prog_run`` loop and no host-embed per-token RPC.
        """
        max_new = max_new_tokens or self.max_new
        if prefill_only:
            max_new = 1
        ids = list(input_ids)
        if image_path:
            raise ValueError("GLM-4.6V text path does not support image_path")

        C_real = len(ids)
        if C_real > self._max_prompt:
            raise ValueError(f"prompt {C_real} > max_prompt {self._max_prompt}")
        # HMX strip MMA requires M∈{32,64,…} on this skel; right-pad resid.
        C_prog = align_prefill_m(C_real)
        if C_prog > self._max_prompt:
            raise ValueError(
                f"aligned prefill M={C_prog} > max_prompt={self._max_prompt}; "
                f"raise --max_prompt"
            )
        # Prefill always needs WH-I4 HMX weights.
        try:
            self.switch_weight_layout("wh")
        except RuntimeError:
            pass  # single-layout sessions (legacy)
        profile_dc = bool(getattr(self, "_want_profile_decode", False))
        if not profile_dc:
            env = os.environ.get("REFFT_PROFILE_DECODE", "").strip().lower()
            profile_dc = env not in ("", "0", "false", "off", "no")
        # Prefill writes M-aligned rows into KV; decode prompt_len is C_real.
        self.bind_programs(
            C_prog,
            self._weight_map,
            profile_decode=profile_dc,
            prefill_only=False,
            lm_token_row=C_real - 1,
            kv_tokens=C_prog + self.max_new,
        )
        if self._pf_prog is None:
            raise RuntimeError("bind_programs did not register prefill")
        if self._dc_prog is None and max_new > 1:
            raise RuntimeError("bind_programs did not register decode")

        t0 = time.time()
        resid = embed_ids(self.pkg, self.cfg, ids)
        if C_prog > C_real:
            # Right-pad to HMX M-align. Prefer pad_token embeddings over
            # all-zero rows: zero residuals make AH/per-token quant scales
            # collapse and multi-row HMX tiles share those rows with real
            # tokens — measured residual@last drifts (cos≈0.95 vs host) and
            # flips first_token (16645 vs host 70725). Causal SDPA still
            # keeps pad keys out of the real last-token window; pad embeds
            # only stabilize the multi-row tile path. Override with
            # REFFT_PREFILL_PAD_ZEROS=1 for A/B.
            n_pad = C_prog - C_real
            use_zero = os.environ.get(
                "REFFT_PREFILL_PAD_ZEROS", ""
            ).strip().lower() in ("1", "true", "yes", "on")
            if use_zero:
                pad = np.zeros((n_pad, resid.shape[1]), dtype=resid.dtype)
            else:
                pad_id = int(self.cfg.pad_token_id)
                pad = embed_ids(self.pkg, self.cfg, [pad_id] * n_pad)
            resid = np.concatenate([resid, pad], axis=0)
        norms_blob = pack_norm_gammas_f16(self.pkg, self.layout)
        self.sess.page_zero(self.cache_id)
        pf_lay = getattr(self, "_pf_chunk_layout", self.layout)
        io = pack_prefill_io(
            self.pkg, pf_lay, resid, base_pos=0, lm_token_row=C_real - 1
        )
        need = max(self.io_bytes, int(getattr(pf_lay, "pf_lm_token_row", 0)) + 4)
        if len(io) < need:
            io = io + b"\x00" * (need - len(io))
        self.sess.page_write(self.io_id, 0, io[: max(self.io_bytes, need)])
        # HOST embed: AP RAM only — never FastRPC VA (lm_head may use VA).
        embed_page = int(self._ensure_embed_page()) if max_new > 1 else 0
        t_setup = time.time() - t0
        print(
            f"[glm46v] generate setup {t_setup * 1000:.0f} ms  "
            f"C_real={C_real} C_prog={C_prog} max_new={max_new} "
            f"window={resolve_resident_window()} "
            f"dsp_lmhead=on embed=HOST(no VA) mode=server_sess.generate",
            flush=True,
        )

        t_rpc0 = time.time()
        hdp = self.cfg.head_dim_pad
        r = self.sess.generate(
            int(self._pf_prog),
            int(self._dc_prog or 0),
            int(self.io_id),
            max_new=int(max_new),
            eos_id=int(self.cfg.eos_token_id),
            prompt_len=int(C_real),
            pf_token_off=int(pf_lay.pf_token_out),
            dc_token_off=int(self.layout.dc_hidden_out),
            dc_pos_off=int(self.layout.dc_pos),
            dc_hidden_bytes=int(self.cfg.hidden_pad) * 2,
            dc_rope_off=int(self.layout.dc_rope),
            embed_page=int(embed_page),
            hidden_pad=int(self.cfg.hidden_pad),
            head_dim_pad=int(hdp),
            rope_theta=float(self.cfg.rope_theta),
            # GLM partial rotary: only ROTARY_DIM dims get angles (rest identity).
            # REFFT_GLM_ROTARY_DIM: empty→cfg; 0→full head_dim (half-split A/B).
            logical_head_dim=(
                int(self.cfg.head_dim_pad)
                if os.environ.get("REFFT_GLM_ROTARY_DIM", "").strip() == "0"
                else int(
                    os.environ.get("REFFT_GLM_ROTARY_DIM", "").strip()
                    or self.cfg.rotary_dim
                )
            ),
            dc_norms_off=int(self.layout.dc_norms),
            norms_bytes=norms_blob,
        )
        t_rpc = time.time() - t_rpc0
        generated = list(r["tokens"])
        n_dec = int(r["decode_steps"])
        # Text path: no vision encoder yet. When vision lands, measure its
        # wall separately and pass vision_prefill_ms / vision_tokens here —
        # never fold vision into llm_prefill_*.
        vision_prefill_ms = float(getattr(self, "_last_vision_prefill_ms", 0.0) or 0.0)
        vision_tokens = int(getattr(self, "_last_vision_tokens", 0) or 0)
        timing = build_vlm_metrics(
            prompt_tokens=C_real,
            prefill_m=C_prog,
            new_tokens=len(generated),
            ttft_ms=float(r["ttft_ms"]),
            llm_prefill_ms=float(r["prefill_ms"]),
            llm_decode_ms=float(r["decode_ms"]),
            llm_decode_steps=n_dec,
            client_rpc_ms=t_rpc * 1000.0,
            mode="server_sess_generate",
            prefill_chunks=1,
            prefill_chunk_sz=C_prog,
            resident_window=resolve_resident_window(),
            vision_prefill_ms=vision_prefill_ms,
            vision_tokens=vision_tokens,
        )
        self.last_timing = timing
        print(
            f"[glm46v] server-scheduled: first_token="
            f"{generated[0] if generated else -1}  "
            f"TTFT={timing['ttft_ms']:.1f} ms  "
            f"vision_prefill={timing['vision_prefill_ms']:.1f} ms  "
            f"llm_prefill={timing['llm_prefill_ms']:.1f} ms  "
            f"llm_prefill_speed={timing['llm_prefill_speed']:.1f}  "
            f"llm_decode={timing['llm_decode_ms']:.1f} ms/{n_dec} steps  "
            f"(AP steady_clock)",
            flush=True,
        )
        if C_real == PREFILL_CHUNK_MAX:
            delta = timing["ttft_ms"] - EXPECTED_TTFT_MS_CHUNK128
            print(
                f"[glm46v] TTFT vs aspirational@{PREFILL_CHUNK_MAX}: "
                f"{timing['ttft_ms']:.1f} ms "
                f"(target ~{EXPECTED_TTFT_MS_CHUNK128:.0f}, "
                f"delta={delta:+.1f} ms)",
                flush=True,
            )
        if n_dec > 0:
            print(
                f"[glm46v] llm_decode {n_dec} steps: "
                f"{timing['llm_decode_ms_per_tok']:.1f} ms/tok  "
                f"llm_decode_tps={timing['llm_decode_tps']:.2f}  "
                f"(mode={timing['mode']}; "
                f"client_rpc={timing['client_rpc_ms']:.1f} ms)",
                flush=True,
            )
        print(
            f"[glm46v] metrics  {format_vlm_metrics_line(timing)}  "
            f"C_real={C_real} C_prog={C_prog}  "
            f"(targets llm_pf≥{TARGET_PREFILL_TOK_S:.0f} "
            f"llm_dec≥{TARGET_DECODE_TOK_S:.0f})",
            flush=True,
        )
        print(
            f"[glm46v] TTFT={timing['ttft_ms']:.1f} ms  "
            f"total_new={len(generated)}  ids={generated}",
            flush=True,
        )
        return generated

    def free(self) -> None:
        """Release every DSP program + page this model owns.

        Drop paged prefill/decode first so PagedPipeline unmaps weight ring
        pages, then unmap IO/cache/embed. Server FreeConnection is the safety
        net if the TCP socket drops before free() runs.
        """
        drop_ids = set()
        if self._dc_prog is not None:
            drop_ids.add(int(self._dc_prog))
        if self._pf_prog is not None:
            drop_ids.add(int(self._pf_prog))
        for pid in (getattr(self, "_pf_progs", None) or {}).values():
            drop_ids.add(int(pid))
        for pid in drop_ids:
            try:
                self.sess.prog_drop(pid)
            except Exception as e:
                print(f"[glm46v] warn: prog_drop({pid}): {e}", flush=True)
        self._dc_prog = None
        self._pf_prog = None
        self._pf_progs = {}
        extra = []
        eid = getattr(self, "_embed_page_id", None)
        if eid is not None:
            extra.append(int(eid))
        for pid in (
            list(getattr(self, "weight_ids", []) or [])
            + [
                getattr(self, "io_id", None),
                getattr(self, "cache_id", None),
            ]
            + extra
        ):
            if pid is None:
                continue
            try:
                self.sess.page_unmap(int(pid))
            except Exception as e:
                print(f"[glm46v] warn: page_unmap({pid}): {e}", flush=True)
        self._embed_page_id = None
        self.weight_ids = []
        try:
            self.pkg.close()
        except Exception:
            pass
        fp = getattr(self, "_fp_pkg", None)
        if fp is not None:
            try:
                fp.close()
            except Exception:
                pass

    def close(self) -> None:
        """Alias for :meth:`free` (cli / context-manager style)."""
        self.free()


def create_model(
    dev: Device,
    repo: str,
    layers: int = 40,
    max_prompt: int = 64,
    max_new: int = 16,
    quant_dir: str | None = None,
    repack: bool = False,
    force_repack: bool = False,
) -> Glm46vVisaModel:
    """Factory: pack text WH-I4 from hexagon w4 ``repo`` (I8+f16 scale).

    ``quant_dir`` is an optional alias for the weight root (same layout).

    Packed WH-I4 + int8 lm_head pages are persisted on the **server** as
    ``page_N.bin`` + ``metadata.json`` (quant SHA-256, tensor name/layout/
    dtype/shape index). Default: try server bins first when metadata hash
    matches; pack+upload only on miss or ``force_repack=True``.
    ``repack=False`` is the default and means "prefer cache" (not "never pack").
    """
    m = Glm46vVisaModel.__new__(Glm46vVisaModel)
    m.cfg = Glm46vConfig()
    m.n_layers = layers
    # Weight source: quant export dequants PCQ → f32 for WH-I4 repack.
    weight_root = quant_dir if quant_dir else repo
    meta = None
    # Qwen3 hexagon w4 export is planar I8+f16 scale (no PCQ encodings required).
    # Optional refft_quantization_metadata.json is still accepted for cache keys.
    if quant_dir:
        cand = os.path.join(quant_dir, "refft_quantization_metadata.json")
        if os.path.isfile(cand):
            meta = cand
    m.pkg = SafeTensorsRepo(weight_root, quant_meta_path=meta)
    # Dense sidecars (if quant export omitted some) fall back to fp repo.
    m._fp_pkg: SafeTensorsRepo | None = None
    if (
        quant_dir
        and os.path.isdir(repo)
        and os.path.abspath(repo) != os.path.abspath(quant_dir)
    ):
        try:
            m._fp_pkg = SafeTensorsRepo(repo)
        except Exception:
            m._fp_pkg = None
    m.dev = dev
    m.max_new = max_new
    m._max_prompt = max_prompt
    m._pf_prog = None
    m._pf_progs: dict[tuple[int, int, bool], int] = {}
    m._dc_prog = None
    m._pf_C = 0
    m._prefill_chunks: list[tuple[int, int]] = []
    m._prompt_len = 0

    # Layout first → size arenas to **need** (CLI_fast style: do not mmap 1G
    # cache when short-prompt KV is only a few MiB).
    prelim = make_layouts(m.cfg, layers, max_prompt, max_new)
    need_io = (
        max(prelim.pf_token_out + 4, prelim.dc_in + m.cfg.hidden_pad * 2)
        + PROFILE_IO_TAIL
    )
    need_io = align_up(need_io, 64)
    need_cache = prelim.kv_layer_bytes * layers
    native_b, cache_b, io_b = resolve_runtime_arenas(
        cache_need=need_cache, io_need=need_io
    )
    print(
        f"[glm46v] runtime_config native={native_b >> 20} "
        f"cache={cache_b >> 20} io={io_b >> 20} MiB "
        f"(need cache={need_cache} io={need_io}; "
        f"VA plan {FASTRPC_VA_PLAN_BYTES >> 20} MiB / "
        f"dma window {FASTRPC_DMA_WINDOW_BYTES >> 20} MiB; "
        f"CLI 12L parts; embed=host)",
        flush=True,
    )
    # Fail hard: skipping would leave server defaults and steal weight VA.
    dev.runtime_config(native=native_b, cache=cache_b, io=io_b)
    m.sess = dev.session()

    # One WH pack serves both paths: prefill and decode read the same
    # dual-interleaved pages. DeepK is the only schedule either side uses.
    wh_layout = "wh_dual" if prefill_linear_deepk_enabled() else "wh"
    cache_key_wh = pack_cache_key(m.cfg, layers, weight_root, layout=wh_layout)
    cache_key_rm = pack_cache_key(m.cfg, layers, weight_root, layout="rm")
    m._pack_key = cache_key_wh
    m._pack_key_rm = cache_key_rm
    m._weight_layout_live = wh_layout
    m._rm_page_paths: list[str] = []
    m._wh_page_paths: list[str] = []
    m._page_nbytes: list[int] = []
    loaded = None
    # Always prefer existing server bins unless forced to rebuild.
    if not force_repack:
        print(f"[glm46v] try load server bins key={cache_key_wh}…", flush=True)
        loaded = try_load_weight_bins(
            m.sess, key=cache_key_wh, layers=layers, cfg=m.cfg, source=weight_root
        )

    if loaded is not None:
        m.weight_ids, lmap, lm_meta = loaded
        m._weight_map = lmap
        m._lm_meta = lm_meta
        man_wh = _load_bin_metadata(cache_key_wh) or {}
        m._wh_page_paths = list(man_wh.get("page_paths") or [])
        m._page_nbytes = [int(x) for x in (man_wh.get("page_sizes") or [])]
    else:
        if force_repack:
            print("[glm46v] force_repack → pack + upload bins", flush=True)
        else:
            print("[glm46v] cache miss → pack + upload bins", flush=True)
        print(
            f"[glm46v] pack text WH-I4 layout={wh_layout} layers={layers} "
            f"(capacity-fill ≤{PAGE_LIMIT >> 20}MiB soft≥{PAGE_SOFT_MIN >> 20}MiB)…",
            flush=True,
        )
        pages, lmap, lm_meta = pack_text_weights(m.pkg, m.cfg, layers, layout=wh_layout)
        m._weight_map = lmap
        m._lm_meta = lm_meta
        print(
            f"[glm46v] packed WH {sum(len(p) for p in pages) / 1e6:.1f} MB", flush=True
        )
        m.weight_ids = []
        m._page_nbytes = []
        for blob in pages:
            pid = m.sess.alloc_page(PageRole.WEIGHT, Access.READ_ONLY, len(blob))
            m.sess.page_write(pid, 0, blob)
            # Leave unmapped: PagedPipeline ring maps one part at a time.
            m.weight_ids.append(pid)
            m._page_nbytes.append(len(blob))
        try:
            save_weight_bins(
                m.sess,
                pages,
                lmap,
                lm_meta,
                key=cache_key_wh,
                layers=layers,
                cfg=m.cfg,
                source=weight_root,
                layout=wh_layout,
            )
            man_wh = _load_bin_metadata(cache_key_wh) or {}
            m._wh_page_paths = list(man_wh.get("page_paths") or [])
        except DeviceError as e:
            print(f"[glm46v] warn: could not save WH bins: {e}", flush=True)

    # RM dual-layout bins only when decode profile needs LinearColumnProj.
    need_rm = resolve_decode_profile() == "cli_fast_v063"
    if need_rm:
        man_rm = None if force_repack else _load_bin_metadata(cache_key_rm)
        rm_ok = False
        if man_rm is not None:
            paths = list(man_rm.get("page_paths") or [])
            sizes = [int(x) for x in (man_rm.get("page_sizes") or [])]
            if (
                len(paths) == len(m.weight_ids)
                and sizes == m._page_nbytes
                and int(man_rm.get("version", -1)) == PACK_BIN_VERSION
            ):
                m._rm_page_paths = paths
                rm_ok = True
                print(f"[glm46v] RM bins ready key={cache_key_rm}", flush=True)
        if not rm_ok:
            print(f"[glm46v] pack text RM (row-major) layers={layers}…", flush=True)
            pages_rm, lmap_rm, lm_rm = pack_text_weights(
                m.pkg, m.cfg, layers, layout="rm"
            )
            if lmap_rm != m._weight_map:
                # Offsets must match WH pure size (same N*K/2 + sideband).
                raise RuntimeError(
                    "RM layer_map diverged from WH; pure sizes must match"
                )
            try:
                save_weight_bins(
                    m.sess,
                    pages_rm,
                    lmap_rm,
                    lm_rm,
                    key=cache_key_rm,
                    layers=layers,
                    cfg=m.cfg,
                    source=weight_root,
                    layout="rm",
                )
                man_rm = _load_bin_metadata(cache_key_rm) or {}
                m._rm_page_paths = list(man_rm.get("page_paths") or [])
            except DeviceError as e:
                print(f"[glm46v] warn: could not save RM bins: {e}", flush=True)

    m.layout = prelim
    attach_weight_parts(m.layout, m._weight_map, m._lm_meta)
    m._profile_io_offset = align_up(
        max(m.layout.pf_token_out + 4, m.layout.dc_in + m.cfg.hidden_pad * 2), 64
    )
    win = resolve_resident_window()
    print(
        f"[glm46v] client pages: IO={io_b >> 20} MiB  CACHE={cache_b >> 20} MiB  "
        f"weights={len(m.weight_ids)} ring_window={win}  "
        f"native={native_b >> 20} MiB  "
        f"(parts={m.layout.num_parts} capacity-fill + lm_head; "
        f"L/part max={m.layout.layers_per_part})",
        flush=True,
    )
    m.io_id = m.sess.alloc_page(PageRole.IO, Access.READ_WRITE, io_b)
    m.cache_id = m.sess.alloc_page(PageRole.CACHE, Access.READ_WRITE, cache_b)
    m.sess.page_zero(m.cache_id)
    m.sess.page_map(m.io_id)
    m.sess.page_map(m.cache_id)
    m.io_bytes = io_b
    m._dc_profiled = False
    m.last_timing = {}
    m.last_dsp_profile = None
    # Vision encoder wall (set by vision path before LLM prefill; 0 = text-only).
    m._last_vision_prefill_ms = 0.0
    m._last_vision_tokens = 0
    return m
