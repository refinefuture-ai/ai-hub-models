# Copyright 2026 REFFT authors.
"""Qwen3-4B text decoder on VISA via ``refft.hexagon.ops``.

* **Host** — safetensors load, WH-I4 pack, embed/RoPE/γ IO packing (no host
  lm_head / argmax — tokens always from DSP).
* **DSP (VISA)** — full text decoder Tile-IR: RMSNorm / QKV+gate_up HMX /
  q_norm+k_norm / RoPE / flash SDPA / SiLU-MLP / residual / DSP lm_head+argmax.

Geometry is QUANT_ALIGN-aligned (H=2560, hd=128, I=9728); tied embed for
lm_head. Official TTFT / TPOT / TPS come from ``sess.generate``.

Example::

    from lfm2_5_vl_3b.modeling import create_model, Qwen3Config
    m = create_model(device, repo, layers=30)
    out = m.generate(prompt_ids, max_new_tokens=16)
    toks = out["tokens"]  # also ttft_ms / tpot_ms / tps
"""

from __future__ import annotations

import hashlib
import json
import math
import mmap
import os
import struct
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
from refft.client import Access, Device, DeviceError, PageRole, ResourceSession
from refft.hexagon import ir
from refft.hexagon.ops import (
    GateUpBuilder,
    KvCacheBuilder,
    KvQuantBuilder,
    LinearBuilder,
    LmHeadBuilder,
    OpBuilder,
    QkvBuilder,
    QuantBuilder,
    ResidualBuilder,
    RmsNormBuilder,
    RopeBuilder,
    SdpaBuilder,
    SiluMulBuilder,
    SDPA_PATH_FLASH_HMX,
    SDPA_PATH_FLASH_I8,
    SDPA_PATH_FUSED_U8I8,
    SOFTMAX_TABLE_ALIGN,
    SOFTMAX_TABLE_BYTES,
    emit_lm_head_argmax,
    emit_lm_head_argmax_vrmpy,
    emit_quant_u8_ah,
    emit_residual_add,
    emit_sdpa,
    emit_silu_mul_f16,
)
from refft.hexagon.ops.linear import (
    HMX_ACC_ROWS,
    MAX_LAUNCH_THREADS,
    LinearChainStep,
    _dequant_ufixed4x2_numpy,
    ah_act_bytes,
    ah_band_bytes,
    deepk_tail_bytes,
    emit_linear_gate_up_u8i4,
    emit_linear_gate_up_u8i4_deepk,
    emit_linear_qkv_u8i4,
    emit_linear_qkv_u8i4_deepk,
    emit_linear_u8i4_chain,
    emit_linear_u8i4_deepk_dualacc,
    emit_linear_u8i4_mma,
    fused_ah_out_elems,
    pack_projection_wh_i4,
    prefill_linear_deepk_enabled,
    quant_i4_per_channel,
    shared_slot_half_bytes,
)
from refft.hexagon.ops.silu_mul import SILU_LUT_STAGE_BYTES, emit_silu_mul_quant_ah
from refft import visa

# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

WH_TILE = 32
WH_TILE_BYTES = 512

# ---------------------------------------------------------------------------
# Weight partition — mirrors ``lfm2_5_vl_3b_cli_fast.cc`` PipelineParts
# ---------------------------------------------------------------------------
# Three explicit 12-layer parts (layers 0..11 / 12..23 / 24..35). Each page is
# sized to **real payload** (2 MiB aligned), never padded out to 896 MiB —
# rpcmem reserves DSP VA at the allocation size, and the CLI comment is
# explicit: fixed 896 MiB pages wasted ~954 MiB of the mappable window.
LAYERS_PER_PART = 10
WEIGHT_PAGE_ALIGN_BYTES = 2 << 20  # 2 MiB
# Hard cap per weight page (CLI / FastRPC-friendly). 12L part ≈ 582 MiB;
# never pad to this size — real payload only, 2 MiB aligned.
PAGE_LIMIT = 896 << 20
# lm_head appends on last part only when the sealed page stays ≤ PAGE_LIMIT;
# otherwise lm_head gets its own page (no 1000+ MiB mega-page).
MAX_WEIGHT_PAGE_BYTES = PAGE_LIMIT
# CLI kLayerPackedWeightBytes == 50534912; our WH+sideband pack is slightly larger.
LAYER_WH_BUNDLE_BYTES = 43_000_000  # attn or conv+FFN WH-I4 for H=2048

# ---------------------------------------------------------------------------
# FastRPC VA ownership (client-only; server never invents pages)
# ---------------------------------------------------------------------------
# From backend.h: mappable window max = 3.8 GiB; plan to 3.5 GiB.
# Same pin-all contract as qwen3_4b (not 8B PagedPipeline):
#   * 3× real-sized weight parts + lm_head on last / separate
#   * prog_register pins every weight page; one decode/prefill program
#     holds all 30 layers. 1.5 GiB WH-I4 fits the FastRPC window.
#   * runtime native/cache/output/workspace = 1 MiB floors
#   * constant (program images) = 64 MiB
#   * input arena sized to act/KV need only (not 1 GiB)
# Embed is host-only — never mapped into DSP VA.
FASTRPC_VA_CAP_BYTES = 4 << 30
FASTRPC_VA_PLAN_BYTES = 7 << 29  # 3.5 GiB
# DMA window used by ReserveDmaMappedBytes (backend kDefaultHexagonDmaWindowMax).
FASTRPC_DMA_WINDOW_BYTES = (38 << 30) // 10  # 3.8 GiB (backend default)
# Program-image arena (CLI constant arena = 64 MiB).
NATIVE_ARENA_BYTES = 64 << 20
# Caps for client IO/CACHE pages (long-context headroom). Actual sizes are
# layout-driven in create_model — never force-map full caps for short prompts.
# 896 MiB matches weight PAGE_LIMIT; short golden only needs tens of MiB.
CACHE_PAGE_BYTES = 896 << 20
IO_PAGE_BYTES = 128 << 20  # cap 128 MiB
# 3×12L WH + lm_head sideband (see pack_text_weights).
WEIGHT_PINALL_BUDGET_BYTES = 2200 << 20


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
    planned = native + cache + io + WEIGHT_PINALL_BUDGET_BYTES
    if planned > FASTRPC_VA_PLAN_BYTES:
        raise ValueError(
            f"VA plan overflow: native+cache+io+weights "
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
    # slots=3 reserves ONE strip per slot -- the bare minimum for the triple
    # buffer to exist at all. That is why DeepK's weight descriptors come out at
    # 573-608 KiB, and this DDR wants >= 2 MiB to reach its 54 GB/s (measured
    # single engine: 64 KiB 26.4, 256 KiB 42.8, 1 MiB 51.2, 4 MiB 54.0 GB/s).
    #
    # (`slots` here is a strip-count for the RESERVATION, not a slot count: the
    # engine always builds 3 slots and splits whatever tail it gets, so slots=9
    # means 3 slots of 3 strips.)
    #
    # Raising it does widen them, and it does buy bandwidth -- and it still
    # LOSES. Measured (REFFT_DEEPK_TAIL_SLOTS, 2 reps each):
    #
    #   slots  tail MB  dma_wait  compute  open_wave  4 linears  TTFT
    #     3      2.31    14.80      2.07     0.99      48.3-48.8  83-84
    #     9      4.94    12.47      4.86     2.64      49.4-50.1  85.3-85.5
    #    15      6.26    12.69       -        -        49.4       85.3
    #
    # dma_wait drops 16% exactly as the bandwidth curve predicts, then saturates
    # at 9. But `compute` more than doubles: that is not compute getting slower,
    # it is compute the DMA used to hide becoming exposed. Descriptor width and
    # pipeline depth compete for the same fixed n_pairs -- gate_up has 152 dual
    # pairs, so slot_cap=7 gives ~22 overlap boundaries and slot_cap=21 gives
    # ~7. Fewer, fatter transfers overlap worse than more, thinner ones.
    #
    # So 3 stays. The way to have both is more DMA engines at the SMALL size,
    # not one engine at a large one: measured 64 KiB 26.4 GB/s on one engine
    # against 39.7 on four, 256 KiB 42.8 against 49.2.
    slots = max(3, int(os.environ.get("REFFT_DEEPK_TAIL_SLOTS", "3")))
    tail = deepk_tail_bytes(k_max, slots=slots)
    return max(0, int(b.frame.capacity) - int(b.frame.used) - tail)


PREFILL_CHUNK_CANDIDATES: tuple[int, ...] = (64, 128)
# Default multi-chunk size (must be % PREFILL_CHUNK_ALIGN == 0).
#
# 128, not 64: this was pinned to 64 because the fused int8 SDPA materialises a
# full score row per token, so its VTCM grows with kv_len and a wider chunk
# blew the DeepK tail. The flash cache path is O(1) in kv_len, which removes
# that constraint -- the chunk-128 program leaves the same 1335296 B VTCM tail
# the single-chunk C=128 path already runs on.
#
# Measured C=512 (flash cache, device 151): 8 x 64 = 1686.4 ms / 303.6 tok/s
# vs 4 x 128 = 1589.1 ms / 322.2 tok/s. The win is halved per-chunk fixed cost,
# not attention itself (the per-chunk slope per token is unchanged).
#
# Forcing the fused cache path (REFFT_SDPA_CACHE=fused_u8i8) may need
# REFFT_PREFILL_CHUNK=64 back, since that kernel's VTCM appetite is what set
# this number in the first place.
PREFILL_CHUNK_AUTO = 128
PREFILL_CHUNK_MAX = 128
EXPECTED_TTFT_MS_CHUNK128 = 78.0  # ⇔ ~1630 prefill tok/s at C=128
TARGET_PREFILL_TOK_S = 1630.0
TARGET_DECODE_TOK_S = 31.0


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
ROPE_THETA = 1.0e6  # LFM2.5-VL-3B text_config.rope_theta (2.6B is 1e7)
PROJ_ORDER = ("q", "k", "v", "o", "gate", "up", "down")
CONV_PROJ_ORDER = ("in_proj", "out_proj", "gate", "up", "down")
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
# 22, NOT 16: the engine writes open_cyc to imm_op+3, and imm_op is
# PROF_DEEPK_WALL (13), so 16 is already the opening wave. Prefill passes
# epi_marks and decode does not, so the two only ever collided on the prefill
# profile -- where "deepk_epi" was silently epilogue + opening wave summed.
PROF_DEEPK_EPI = 22
PROF_DEEPK_OPEN = 16  # imm_op+3, written by the engine
# Decode-only linear isolation. PROF_ATTN_IN / PROF_O_PROJ / PROF_MLP_DOWN each
# bracket a linear TOGETHER with the norm/quant/residual around it, so their
# ms/tok cannot be turned into a weight-streaming rate -- comparing them against
# PROF_MLP_GATE_UP (the one region that IS only linears) attributes the
# surrounding elementwise work to the linear. These three carve the linears back
# out. Emitted by the decode program only; prefill marks are untouched.
PROF_QKV_LIN = 17  # decode: Q/K/V DeepK linears alone
PROF_O_LIN = 18  # decode: O linear alone
PROF_DOWN_LIN = 19  # decode: down linear alone (no AH pack, no residual)
# The two AH-scatter ops. Per-layer cost is wildly non-uniform across the
# elementwise ops (rope ~8us, KV memcpy ~2.6us, but the quant/pack regions
# 30-52us), and both outliers write the HMX AH tile layout -- a strided
# scatter, not a linear write. These isolate the scatter from the plain
# elementwise op sharing its region.
PROF_O_QUANT = 20  # decode: quant_u8_ah of the attn output (AH scatter)
PROF_DOWN_PACK = 21  # decode: pack_act_to_ah of the MLP hidden (AH scatter)
# SdpaFlash phases, written by the kernel itself (isa/program.h
# kProfSdpaFlashBase + FlashPhase). A VISA mark cannot reach inside one opcode,
# and one number for a whole KV head cannot tell the HMX matmuls from the
# softmax from waiting on KV. Enabled per-op, not per-program.
PROF_QTIMER_TICKS = 32  # qtimer @19.2 MHz (clock calib); 31 is fa_epilogue

# ---------------------------------------------------------------------------
# PER-PROJECTION engine timing. The four decode linears shared ONE base, so
# their wall / DMA / compute counters SUMMED and "is this projection's compute
# hidden under its DMA" could not be asked -- only "is the total".
#
# It cannot be answered from the marks either: dividing each mark by its weight
# bytes gives gate_up 61.0 and down 60.2 GB/s against a part whose measured
# peak is 58.58, because cross-op prefetch moves bytes outside the mark that
# names them. A number above the wall is proof the denominator is wrong, not
# that the DDR went faster.
#
# Each base reserves FOUR consecutive slots, which is the engine's own layout:
#   +0 wall   +1 weight DMA   +2 compute   +3 open wave
PROF_ENG_QKV = 33
PROF_ENG_O = 37
PROF_ENG_GU = 41
PROF_ENG_DOWN = 45
PROF_ENG_BASES = (
    (PROF_ENG_QKV, "qkv"),
    (PROF_ENG_O, "o"),
    (PROF_ENG_GU, "gate_up"),
    (PROF_ENG_DOWN, "down"),
)
#: Prefill only: the per-head q/k RMSNorms, split out of attn_in.
#:
#: attn_in was 59.43 Mcyc against ~32 for the operators believed to be in it,
#: and the 27 Mcyc gap is structural rather than mysterious: QKV passes
#: `epi_marks` with resume=PROF_ATTN_IN, so every DeepK epilogue RESUMES into
#: attn_in and the linears' out-of-engine remainder lands there too. Count 252
#: = 36 layers x (1 mark + 3 projections x 2 row blocks) says exactly that.
#: Without a mark between them the norms and that remainder cannot be told
#: apart, and 6.6% of prefill has no owner.
PROF_HEAD_NORM = 23

PROF_FA_BASE = 24
PROF_FA_NAMES = (
    "fa_setup",
    "fa_loadq",
    "fa_loadkt",
    "fa_qk",
    "fa_softmax",
    "fa_loadv",
    "fa_pv",
    "fa_epilogue",
)
PROF_SLOTS = 49
# The engine fills these three itself (AddProfileSample) rather than by mark,
# but in the SAME unit as the marks -- raw pcycles -- so nothing special is
# needed to read them. They OVERLAP the surrounding marks (they measure inside
# one opcode), so they must stay out of the total.
PROF_ENGINE_REGIONS = frozenset(
    {
        PROF_DEEPK_WALL,
        PROF_DEEPK_DMA,
        PROF_DEEPK_COMPUTE,
        PROF_DEEPK_EPI,
        PROF_DEEPK_OPEN,
        PROF_QTIMER_TICKS,
    }
    | {base + i for base, _ in PROF_ENG_BASES for i in range(4)}
)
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
    PROF_DEEPK_WALL: "  deepk_wall",
    PROF_DEEPK_DMA: "  deepk_dma_wait",
    PROF_DEEPK_COMPUTE: "  deepk_compute",
    PROF_DEEPK_OPEN: "  deepk_open_wave",
    PROF_DEEPK_EPI: "  deepk_epi",
    PROF_QKV_LIN: "  qkv_linear",
    PROF_O_LIN: "  o_linear",
    PROF_DOWN_LIN: "  down_linear",
    PROF_HEAD_NORM: "  head_norm",
    PROF_O_QUANT: "  o_quant_ah",
    PROF_DOWN_PACK: "  down_pack_ah",
    **{PROF_FA_BASE + i: "  " + n for i, n in enumerate(PROF_FA_NAMES)},
    **{
        base + i: f"  eng.{nm}.{fld}"
        for base, nm in PROF_ENG_BASES
        for i, fld in enumerate(("wall", "dma", "compute", "open"))
    },
}
# lm_head vocab tile for emit_lm_head_argmax_vrmpy (vocab must be % this).
# Must be mult of 32. Native V=151936 is not a multiple of large tiles —
# pack pads to LM_HEAD_VOCAB_PAD so V_pad % tile == 0.
# tile=1024 → V_pad=152576 (149 tiles); dual-buffer 2*1024*2560 ≈ 5.0 MB.
LM_HEAD_TILE_ROWS = 1024
LM_HEAD_VOCAB_PAD = 128000  # LFM V=128000 is already a multiple of 1024
# AP launch_group ranks for Tile IR that is single-thread on DSP (residual /
# rope / silu / quant / sdpa). Override with REFFT_*_THREADS envs in ops.
HVX_TP_THREADS = MAX_LAUNCH_THREADS
# HVX vocab *tile* shards (launch.async). Default 1 — single dual-buffer DMA
# stream. thr>1 private dual-buffers oversubscribe DMA and did not beat thr=1.
# Column(N)-parallel TP over the vocab: 4 ranks, each re-blocking its own
# shard along N to whatever VTCM it was given (lm_tp_slot_rows). At thr=1 the
# emit keeps 2 full 1024-row code slots + the whole tile-major sideband
# resident — 6.2 MiB — which is also what starves the DeepK engine's VTCM
# tail in a C=128 prefill (see deepk_tail_bytes).
# Rank count for decode's small elementwise ops (rope, kv-quant, residual add).
# ONE, not four. At m=1 these carry 1024-4096 elements -- tens of HVX cycles --
# while each launch.wait costs a DmaDrain plus a worker_pool submit and drain.
# Measured over 3 reps each, total Mcyc/token:
#   threads=4  76.38 / 76.34 / 75.36   (mean 76.03, spread 1.02)
#   threads=1  75.31 / 75.13 / 75.17   (mean 75.20, spread 0.18)
# 0.83 Mcyc = 0.57 ms, golden-clean. The spread is the other half of the story:
# the fan was also the source of the run-to-run bimodality that made every other
# ~1 Mcyc measurement on this model ambiguous. n==1 skips the pool entirely
# (launch_exec.h requires n > 1), which is where both effects come from.
DECODE_EW_THREADS = max(1, min(4, int(os.environ.get("REFFT_DECODE_EW_THREADS", "1"))))

#: VTCM the decode frame leaves the weight stream, past the program header's
#: scratch_bytes. The builders' solvers plan descriptor widths against this.
#:
#: MEASURED from the runtime's own report: dc_scratch 6076416 B of the 8 MiB
#: window. It is a declaration, not a derivation -- the frame high-water is only
#: known after emission, and this is needed during it. The engine clamps any
#: plan to the VTCM it actually has, so an overestimate is corrected on device
#: and an underestimate merely leaves bandwidth unused; neither is a
#: correctness risk. If cli.py's dc_scratch line moves, update this and re-check
#: with REFFT_FRAME_TRACE, because a stale value silently plans for VTCM that
#: another op is holding.
DECODE_WEIGHT_VTCM = (8 << 20) - 6_076_416

#: Same, for prefill. MEASURED: pf_scratch 6062080 B.
PREFILL_WEIGHT_VTCM = (8 << 20) - 6_062_080


#: Frame room the DeepK i32 accumulator (rows x n x 4) may take.
#:
#: This is what forces a wide-N projection to be emitted in row blocks, and it
#: is a DECLARATION of what the frame tolerates -- set to exactly what the
#: current layout already peaks at, one HMX accumulator block of the widest
#: projection: 64 x intermediate x 4. Raising it lets the solver emit fewer,
#: larger blocks and raises the frame high-water, which shrinks the VTCM tail
#: the weight stream gets; lowering it does the reverse. Both are real trades,
#: which is why the number is here and visible rather than inside a loop bound.
#:
#: At this value the solver keeps gate/up at 64 rows (its accumulator is the
#: binding one) while letting Q/K/V, o and down run a 128-row chunk in ONE
#: call instead of two -- same high-water, half the pipeline fills.
#: ``REFFT_DEEPK_ACC_BUDGET`` overrides it in bytes. It is a real machine
#: quantity, not a debug flag: lowering it forces smaller row blocks (more
#: pipeline fills, smaller frame), raising it does the reverse. It is also how
#: the blocking change is A/B'd on device, since the golden sequence only
#: covers a 12-token prompt and C=12 never reaches a second block.
def _prefill_acc_budget(cfg) -> int:
    env = os.environ.get("REFFT_DEEPK_ACC_BUDGET", "")
    if env:
        return max(1, int(env))
    return HMX_ACC_ROWS * cfg.intermediate_pad * 4


LM_HEAD_TP_THREADS = 4
# Within-tile row workers via launch.async: default OFF. Engine matvec_u8_i8
# fans 4 HVX workers internally (gold LmHeadVrmpyWorker). 149× launch_group
# was the ~16 ms→~8 ms gap. Override REFFT_LMHEAD_COMPUTE_THREADS=4 to restore.
LM_HEAD_COMPUTE_THREADS = 1
# Packed weight cache format (bump when pack layout / lm_head layout changes).
# v2: CLI-aligned 12L parts, real payload pages (2 MiB align), lm_head on last.
# v3: weight pages hard-capped at PAGE_LIMIT (896 MiB); lm_head may be own page.
# v4: dual-layout keys (``_wh`` / ``_rm``) for HMX prefill + RM decode.
# v5: RM wscale plane is fp16 (gold LinearColumnProj); blob size still pure+N*8
#     (f16 + pad) so WH/RM layer_map offsets stay identical.
# v6: WH pure may be dual-interleaved (DeepK dual-ACC prefill); same pure size
#     as strip-major, but tile order differs — cache keys must not mix.
PACK_BIN_VERSION = 6
# Server-local default (IQ-9075 ubuntu visa_server). Override:
#   REFFT_QWEN3_BIN_DIR=/tmp/refft_hexagon_ops_iq9075/visa/qwen3_bins
# Host-side manifest (weight_map + page sizes) lives under
#   REFFT_QWEN3_HOST_BIN_DIR (default: <repo>/.tmp/qwen3_bins).
DEFAULT_SERVER_BIN_DIR = "/tmp/refft_hexagon_ops_iq9075/visa/qwen3_bins"
DEFAULT_HOST_BIN_DIR = "/workspace/research/agents/A/refft/.tmp/qwen3_bins"
# Hexagon QTimer used by VISA ProfileCounter (same as misc/prof_linear.py).
# Wall clock only. The PROFILE_MARK slots count PCYCLES (see
# PCyclesNow in engine/htp/support/machine_helpers.h) and are
# reported as cycles -- pcycles is DVFS-sensitive, so converting
# it to time would invent a frequency the run does not report.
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
class Qwen3Config:
    """LFM2.5-VL-3B text geometry (class name kept for the qwen3_4b pack path).

    *Native* sizes match HF LiquidAI/LFM2.5-VL-3B ``text_config``. *Padded*
    sizes are what VISA programs use so every Quant/Linear width is a
    multiple of :data:`QUANT_ALIGN` (128) and WH tiles stay multiples of 32.

    H=2048 and I=10752 are already QUANT_ALIGN-aligned. ``head_dim_pad`` stays
    native 64 — flash_hmx requires ``hd % 64 == 0``.
    """

    hidden: int = 2048
    layers: int = 30
    heads: int = 32
    kv_heads: int = 8
    head_dim: int = 64
    intermediate: int = 10752
    vocab: int = 128000
    rms_eps: float = RMS_EPS
    rope_theta: float = ROPE_THETA
    conv_l_cache: int = 3
    layer_types: tuple = (
        "conv",
        "conv",
        "full_attention",
        "conv",
        "conv",
        "full_attention",
        "conv",
        "conv",
        "conv",
        "full_attention",
        "conv",
        "conv",
        "conv",
        "full_attention",
        "conv",
        "conv",
        "conv",
        "full_attention",
        "conv",
        "conv",
        "conv",
        "full_attention",
        "conv",
        "conv",
        "full_attention",
        "conv",
        "conv",
        "full_attention",
        "conv",
        "conv",
    )
    # specials (LFM chat)
    eos_token_id: int = 124900  # <|im_end|>
    bos_token_id: int = 124894
    pad_token_id: int = 124893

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

    def is_attention(self, layer: int) -> bool:
        types = self.layer_types
        if int(layer) < 0 or int(layer) >= len(types):
            return False
        return types[int(layer)] == "full_attention"

    @property
    def n_attn(self) -> int:
        return sum(1 for t in self.layer_types if t == "full_attention")

    @property
    def n_conv(self) -> int:
        return sum(1 for t in self.layer_types if t == "conv")

    def attn_slot(self, layer: int) -> int:
        if not self.is_attention(layer):
            return -1
        return sum(1 for t in self.layer_types[: int(layer)] if t == "full_attention")

    def conv_slot(self, layer: int) -> int:
        if self.is_attention(layer):
            return -1
        return sum(1 for t in self.layer_types[: int(layer)] if t == "conv")

    # ---- VISA padded geometry (Python pads; kernels never see ragged widths) -
    @property
    def hidden_pad(self) -> int:
        return align_up(self.hidden, QUANT_ALIGN)

    @property
    def head_dim_pad(self) -> int:
        # Native head_dim (128 for Qwen3). Already %64 for flash_hmx.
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
    """cos||sin f16 [tokens, head_dim] — half-split Llama RoPE.

    When ``logical_head_dim`` is set and smaller than ``head_dim`` (the physical
    buffer width after QUANT_ALIGN pad), frequencies and non-zero cos/sin slots
    follow the *logical* dim. Layout matches :func:`pad_heads_rope`::

        [cos[0:L/2] | 0… | sin[0:L/2] | 0…]

    so kRopeFp16 half-split over physical ``head_dim`` still rotates the real
    (x_lo, x_hi) pairs and leaves pad lanes at zero.
    """
    if head_dim <= 0 or head_dim % 2 != 0:
        raise ValueError(f"head_dim must be positive even, got {head_dim}")
    logical = int(logical_head_dim) if logical_head_dim is not None else head_dim
    if logical <= 0 or logical % 2 != 0 or logical > head_dim:
        raise ValueError(f"logical_head_dim={logical} invalid for head_dim={head_dim}")
    half_l = logical // 2
    half_p = head_dim // 2
    inv = theta ** (-2.0 * np.arange(half_l, dtype=np.float64) / logical)
    t = np.arange(tokens, dtype=np.float64)[:, None]
    ang = t * inv[None, :]
    table = np.zeros((tokens, head_dim), dtype=np.float32)
    table[:, :half_l] = np.cos(ang)
    table[:, half_p : half_p + half_l] = np.sin(ang)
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


def quant_i8_per_row(w_vk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """FP weight [V,K] → int8 codes in [-127,127] + f32 scale[V].

    Layout for :func:`refft.hexagon.emit_lm_head_argmax_vrmpy`: planar i8 codes then
    f16 scales. Pad K columns should be zero so they do not affect argmax.
    """
    w = np.asarray(w_vk, dtype=np.float32)
    amax = np.maximum(np.max(np.abs(w), axis=1), 1e-8)
    scale = amax / 127.0
    codes = np.clip(np.rint(w / scale[:, None]), -127, 127).astype(np.int8)
    return codes, scale


def pack_lm_head_int8(pkg: SafeTensorsRepo, cfg: Qwen3Config) -> bytes:
    """Pack tied embed as DSP vrmpy lm_head (codes || tile-major sideband).

    Reference for refft-quantize ufixed8 zp=128: signed I8 = U8 - 128,
    **keep the original per-row scale**. Not a speed knob — DSP vrmpy is
    the same (``nsum_neg = -128 * sum(i8)`` is the activation zp). Do not
    dequant+requant to amax/127 (that is the 4B *product I8* source
    format). Copying 4B requant onto this table flipped Qwen3-0.6B/1.7B
    first token from ``<think>`` (151667) to ``.`` (13).

    Layout::

        int8 codes[V * H_pad]
        || tile-major sideband for t in n_tiles:
              f32 nsum_neg[tile_rows] || f32 scale[tile_rows]
    """
    raw = pkg._raw_array("model.embed_tokens.weight")  # [V, H]
    if raw.ndim != 2:
        raise ValueError(f"embed rank {raw.ndim}")
    v_native, hn = int(raw.shape[0]), int(raw.shape[1])
    hp = cfg.hidden_pad
    tr = LM_HEAD_TILE_ROWS
    v_pad = int(LM_HEAD_VOCAB_PAD)
    if v_native != cfg.vocab:
        raise ValueError(f"embed vocab {v_native} != cfg {cfg.vocab}")
    if v_pad < v_native:
        raise ValueError(f"LM_HEAD_VOCAB_PAD {v_pad} < native V {v_native}")
    if v_pad % tr:
        raise ValueError(f"lm_head vocab_pad {v_pad} not a multiple of tile_rows {tr}")
    if tr % 32:
        raise ValueError(f"lm_head tile_rows {tr} must be a multiple of 32")
    if hp % 128:
        raise ValueError(f"lm_head k={hp} not a multiple of 128 (vrmpy)")
    if raw.dtype == np.int8:
        codes_in = raw
    elif raw.dtype == np.uint8:
        codes_in = (raw.astype(np.int16) - 128).astype(np.int8)
    else:
        raise TypeError(f"embed dtype {raw.dtype}")
    # Pad V (dummy rows never win argmax) and K if needed.
    codes = np.zeros((v_pad, hp), dtype=np.int8)
    take_k = min(hn, hp)
    codes[:v_native, :take_k] = codes_in[:, :take_k]
    scale = np.zeros((v_pad,), dtype=np.float32)
    if pkg.has("model.embed_tokens.weight.scale"):
        sc_raw = pkg._raw_array("model.embed_tokens.weight.scale")
        sc = np.asarray(sc_raw, dtype=np.float32).reshape(-1)
    else:
        raise ValueError("embed missing .scale")
    if sc.size != v_native:
        raise ValueError(f"embed scale len {sc.size} != V {v_native}")
    scale[:v_native] = sc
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


def pack_projection_wh_i4_dual(codes_nk: np.ndarray, scale_f32: np.ndarray) -> bytes:
    """WH-I4 dual-interleaved pure (DeepK dual-ACC) + sideband."""
    return pack_projection_wh_i4(codes_nk, scale_f32, dual_interleaved=True)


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


class SafeTensorsRepo:
    """Memory-map a safetensors file (FP or refft-quantize mixed export).

    When ``quant_meta_path`` is set, quantized tensors (ufixed4x2 / ufixed8 /
    dense) are returned as float32 via explicit encodings — weight-only PCQ.

    VL checkpoints store the language backbone under
    ``model.language_model.*``. Remapped quant exports (and 2.6B) use
    ``model.*``. Lookups accept either spelling.
    """

    _VL_LM = "model.language_model."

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
        # Materialised f32 tensors (dequant is expensive for large PCQ tables).
        self._f32_cache: dict[str, np.ndarray] = {}
        if quant_meta_path and os.path.isfile(quant_meta_path):
            qmeta = json.loads(open(quant_meta_path, encoding="utf-8").read())
            self._encodings = dict(qmeta.get("param_encodings", {}))
            # Also index VL-prefixed encodings under the remapped 2.6B names.
            extra: dict[str, dict] = {}
            for k, v in list(self._encodings.items()):
                if k.startswith(self._VL_LM):
                    extra["model." + k[len(self._VL_LM) :]] = v
            self._encodings.update(extra)

    def _canon(self, name: str) -> str:
        """Resolve ``model.*`` against a VL ``model.language_model.*`` file."""
        if name in self._meta and name != "__metadata__":
            return name
        if name.startswith("model.") and not name.startswith(self._VL_LM):
            alt = self._VL_LM + name[len("model.") :]
            if alt in self._meta:
                return alt
        return name

    def close(self) -> None:
        self._f32_cache.clear()
        try:
            self._mm.close()
        except BufferError:
            pass
        self._fh.close()

    def has(self, name: str) -> bool:
        resolved = self._canon(name)
        return resolved in self._meta and resolved != "__metadata__"

    def int8(self, name: str) -> np.ndarray:
        """Planar int8 tensor (Qwen3 hexagon w4 codes)."""
        arr = self._raw_array(name)
        if arr.dtype != np.int8:
            raise TypeError(f"{name}: want I8 got {arr.dtype}")
        return arr

    def fp16(self, name: str) -> np.ndarray:
        """Planar float16 tensor (Qwen3 scale / gamma)."""
        arr = self._raw_array(name)
        if arr.dtype != np.float16:
            # raw_array converts F16 → float16
            if arr.dtype == np.float32 and self._meta[name]["dtype"] == "F16":
                return arr.astype(np.float16)
            raise TypeError(f"{name}: want F16 got {arr.dtype}")
        return arr

    def _buf(self, name: str) -> tuple[dict, memoryview]:
        name = self._canon(name)
        info = self._meta[name]
        o0, o1 = info["data_offsets"]
        return info, memoryview(self._mm)[self._data0 + o0 : self._data0 + o1]

    def _raw_array(self, name: str) -> np.ndarray:
        info, buf = self._buf(name)
        dt = info["dtype"]
        shape = info["shape"]
        if dt == "F32":
            return np.frombuffer(buf, dtype=np.float32).reshape(shape).copy()
        if dt == "F16":
            return np.frombuffer(buf, dtype=np.float16).reshape(shape).copy()
        if dt == "BF16":
            u = np.frombuffer(buf, dtype=np.uint16).reshape(shape)
            return (u.astype(np.uint32) << 16).view(np.float32).copy()
        if dt == "U8":
            return np.frombuffer(buf, dtype=np.uint8).reshape(shape).copy()
        if dt == "I8":
            return np.frombuffer(buf, dtype=np.int8).reshape(shape).copy()
        raise TypeError(f"{name}: unsupported dtype {dt}")

    def f32(self, name: str, *, use_cache: bool = True) -> np.ndarray:
        """Return float32 weight; dequant PCQ tensors when encodings present.

        Hot path (decode embed / lm_head) must not re-dequant every token:
        full ufixed8 embed is ~80–120 ms. Cache materialised tensors on this
        repo instance unless ``use_cache=False``.
        """
        if use_cache and name in self._f32_cache:
            return self._f32_cache[name]
        out = self._f32_uncached(name)
        if use_cache:
            self._f32_cache[name] = out
        return out

    def _f32_uncached(self, name: str) -> np.ndarray:
        enc = self._encodings.get(name) or self._encodings.get(self._canon(name))
        if enc is None:
            arr = self._raw_array(name)
            if arr.dtype == np.float32:
                return arr
            if arr.dtype == np.float16:
                return arr.astype(np.float32)
            raise TypeError(
                f"{name}: expected float, got {arr.dtype} (no quant encoding)"
            )
        kind = enc.get("quant_dtype", "dense")
        if kind == "dense":
            arr = self._raw_array(name)
            return arr.astype(np.float32) if arr.dtype != np.float32 else arr

        packed = self._raw_array(name)
        # Scale: prefer sidecar tensor, else metadata channel list.
        scale_name = f"{name}.scale"
        if self.has(scale_name):
            scales = self._raw_array(scale_name).astype(np.float32).reshape(-1)
        elif enc.get("scale_channel") is not None:
            scales = np.asarray(enc["scale_channel"], dtype=np.float32)
        elif enc.get("scale") is not None:
            scales = np.asarray([enc["scale"]], dtype=np.float32)
        else:
            raise ValueError(f"{name}: missing scale for {kind}")
        zp = int(enc.get("zero_point", 0))
        orig_shape = enc.get("shape")  # original [N,K] before pack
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
    cfg: Qwen3Config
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
    # decode io
    dc_hidden: int
    dc_pos: int
    dc_rope: int
    dc_norms: int
    dc_conv_hist: int
    dc_norms_bytes: int
    dc_in: int
    dc_hidden_out: int
    # kv (attention layers only) on the cache page
    kv_capacity: int
    kv_width: int
    kv_kv_heads: int
    kv_layer_bytes: int
    n_attn: int
    n_conv: int
    conv_ring_bytes: int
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

    @property
    def num_parts(self) -> int:
        return 1

    @property
    def layers_per_part(self) -> int:
        return self.layers

    def part_layers(self, part: int) -> tuple[int, int]:
        return 0, self.layers

    def local_weights(self, part: int) -> list[dict[str, tuple[int, int]]]:
        return self.weights


def make_layouts(
    cfg: Qwen3Config,
    layers: int,
    tokens: int,
    new_tokens: int,
    *,
    kv_tokens: int | None = None,
    io_ring_base: int | None = None,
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
    # input_γ | post_γ | q_norm_γ | k_norm_γ  (Qwen3 has per-head norms)
    per = (2 * H + 2 * hd) * 2
    norms = layers * per + H * 2
    pf_in = resid + rope + norms
    pf_out = tokens * H * 2
    # Token u32 from DSP lm_head sits just after the C hidden rows.
    pf_token_out = pf_in + pf_out

    dc_h = H * 2
    dc_pos = dc_h
    dc_rope = dc_pos + 4
    dc_norms = dc_rope + hd * 2
    n_attn = sum(1 for i in range(layers) if cfg.is_attention(i))
    n_conv = layers - n_attn
    # 8B contract: 3-tap rings persist on IO page 0 (not the cache page).
    # Place them past decode-norms AND this layout's prefill window so a
    # C-token pack_prefill_io cannot land on history. bind_programs pins a
    # stable base from max_prompt so every chunk/decode program agrees.
    conv_ring = cfg.conv_l_cache * cfg.hidden * 2
    dc_norms_bytes = layers * per + H * 2
    auto_ring = max(dc_norms + dc_norms_bytes, pf_in)
    dc_conv_hist = int(io_ring_base) if io_ring_base is not None else auto_ring
    dc_in = dc_conv_hist + n_conv * conv_ring
    dc_hout = dc_in

    kv_src = int(kv_tokens) if kv_tokens is not None else (tokens + new_tokens)
    if kv_src < tokens:
        raise ValueError(f"kv_tokens={kv_src} < tokens={tokens}")
    kv_cap = ((kv_src + KV_TILE - 1) // KV_TILE) * KV_TILE
    if kv_cap == 0:
        kv_cap = KV_TILE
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
        dc_hidden=dc_h,
        dc_pos=dc_pos,
        dc_rope=dc_rope,
        dc_norms=dc_norms,
        dc_conv_hist=dc_conv_hist,
        dc_norms_bytes=dc_norms_bytes,
        dc_in=dc_in,
        dc_hidden_out=dc_hout,
        kv_capacity=kv_cap,
        kv_width=kv_w,
        kv_kv_heads=kv_heads,
        kv_layer_bytes=layer_b,
        n_attn=n_attn,
        n_conv=n_conv,
        conv_ring_bytes=conv_ring,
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


def load_proj_i8_scale(
    pkg: SafeTensorsRepo, key: str, n_pad: int, k_pad: int
) -> tuple[np.ndarray, np.ndarray]:
    """Load a linear as signed I8 codes [N,K] + f32 scale[N] for WH-I4 pack.

    Accepts the hexagon I8+F16 product export and refft-quantize native
    (planar U8 / packed ufixed4x2 + F32 scale). Packed W4 is dequantized
    then re-quantized to signed I4 so WH tiles stay in [-8, 7].
    """
    scale_key = key + ".scale"
    if pkg.has(key) and pkg.has(scale_key):
        codes_raw = pkg._raw_array(key)
        sc = np.asarray(pkg._raw_array(scale_key), dtype=np.float32).reshape(-1)
        if codes_raw.dtype == np.int8 and codes_raw.ndim == 2:
            codes = codes_raw
            if codes.shape != (n_pad, k_pad):
                pad = np.zeros((n_pad, k_pad), dtype=np.int8)
                pad[: codes.shape[0], : codes.shape[1]] = codes
                codes = pad
                sc_pad = np.zeros((n_pad,), dtype=np.float32)
                sc_pad[: sc.size] = sc
                sc = sc_pad
            if sc.size != n_pad:
                raise ValueError(f"{key}.scale len {sc.size} != N {n_pad}")
            return codes, sc
        # U8 planar (ufixed8) or packed ufixed4x2 — go through f32.
        # Never cache: export would pin the whole model in RAM.
    w = np.asarray(pkg.f32(key, use_cache=False), dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"{key}: expected rank-2, got {w.shape}")
    w = pad_nk(w, n_pad, k_pad)
    return quant_i4_per_channel(w)


def pack_text_weights(
    pkg: SafeTensorsRepo,
    cfg: Qwen3Config,
    layers: int,
    workers: int = 1,
    layout: str = "wh",
) -> tuple[list[bytes], list[dict[str, tuple[int, int]]], dict[str, int]]:
    """Pack projections into CLI_fast 12-layer pages (WH-I4 or row-major).

    Mirrors ``lfm2_5_vl_3b_cli_fast.cc`` page breaks. ``layout``:

      * ``wh`` (default): strip-major WH-I4 for dual-buffer HMX Loop
      * ``wh_dual`` / ``dual``: dual-interleaved WH-I4 for DeepK dual-ACC

    Pure+sideband byte size is identical for WH/WH-dual/RM, so ``layer_map``
    offsets match and the same weight page fds can be refilled in place.
    """
    pages: list[bytearray] = [bytearray()]
    layer_map: list[dict[str, tuple[int, int]]] = []
    H, Hp = cfg.hidden, cfg.hidden_pad
    hd, hdp = cfg.head_dim, cfg.head_dim_pad
    I, Ip = cfg.intermediate, cfg.intermediate_pad  # noqa: E741
    qw, qwp = cfg.q_width, cfg.q_width_pad
    kvp = cfg.kv_width_pad  # native GQA padded width
    in_n = 3 * Hp
    lay = str(layout).lower()
    use_dual = lay in ("wh_dual", "dual", "dual_interleaved")
    pack_fn = pack_projection_wh_i4_dual if use_dual else pack_projection_wh_i4
    shapes_pad = {
        "q": (qwp, Hp),
        "k": (kvp, Hp),
        "v": (kvp, Hp),
        "o": (Hp, qwp),
        "gate": (Ip, Hp),
        "up": (Ip, Hp),
        "down": (Hp, Ip),
        "in_proj": (in_n, Hp),
        "out_proj": (Hp, Hp),
    }
    attn_name = {
        "q": "self_attn.q_proj.weight",
        "k": "self_attn.k_proj.weight",
        "v": "self_attn.v_proj.weight",
        "o": "self_attn.out_proj.weight",
        "gate": "feed_forward.w1.weight",
        "up": "feed_forward.w3.weight",
        "down": "feed_forward.w2.weight",
    }
    conv_name = {
        "in_proj": "conv.in_proj.weight",
        "out_proj": "conv.out_proj.weight",
        "gate": "feed_forward.w1.weight",
        "up": "feed_forward.w3.weight",
        "down": "feed_forward.w2.weight",
    }

    def one(layer: int, proj: str) -> tuple[str, bytes]:
        names = attn_name if cfg.is_attention(layer) else conv_name
        key = f"model.layers.{layer}.{names[proj]}"
        n, k = shapes_pad[proj]
        codes, sc = load_proj_i8_scale(pkg, key, n, k)
        return proj, pack_fn(codes, sc)

    def one_conv_kernel(layer: int) -> bytes:
        key = f"model.layers.{layer}.conv.conv.weight"
        raw = _gamma_f32(pkg, key).reshape(-1)
        # HF [C, 1, K] or [C, K] → tap-major f16 [K, C]
        if raw.size == cfg.hidden * cfg.conv_l_cache:
            ker = raw.reshape(cfg.hidden, cfg.conv_l_cache)
        else:
            raise ValueError(f"{key}: size {raw.size} != {cfg.hidden}*{cfg.conv_l_cache}")
        taps = np.ascontiguousarray(ker.T.astype(np.float16))  # [K, C]
        return taps.tobytes(order="C")

    def seal_page() -> None:
        """Pad current page to 2 MiB (CLI kPageAlign) so rpcmem size == payload."""
        cur = len(pages[-1])
        if cur == 0:
            return
        pad = _align_up(cur, WEIGHT_PAGE_ALIGN_BYTES) - cur
        if pad:
            pages[-1].extend(b"\x00" * pad)

    print(
        f"[lfm2] VISA pad: H {H}→{Hp} hd {hd}→{hdp} "
        f"I {I}→{Ip} qw {qw}→{qwp} kvh={cfg.kv_heads} kvp={kvp} "
        f"gqa_group={cfg.group} parts={LAYERS_PER_PART}L "
        f"attn={cfg.n_attn} conv={cfg.n_conv} "
        f"sdpa_scale=1/sqrt({hd}) "
        f"layout={'wh_dual' if use_dual else 'wh'}",
        flush=True,
    )
    # CLI_fast: hard page break every LAYERS_PER_PART (not "fill 896 MiB").
    for l in range(layers):  # noqa: E741
        if l > 0 and (l % LAYERS_PER_PART) == 0:
            seal_page()
            pages.append(bytearray())
        entry: dict[str, tuple[int, int]] = {}
        order = PROJ_ORDER if cfg.is_attention(l) else CONV_PROJ_ORDER
        with ThreadPoolExecutor(max_workers=workers) as pool:
            packed = list(pool.map(lambda p: one(l, p), order))
        for proj, blob in packed:
            if pages[-1] and len(pages[-1]) + len(blob) > PAGE_LIMIT:
                raise RuntimeError(
                    f"layer {l} proj {proj} overflows part page "
                    f"({len(pages[-1])}+{len(blob)} > PAGE_LIMIT); "
                    f"check LAYERS_PER_PART / geometry"
                )
            off = len(pages[-1])
            pages[-1].extend(blob)
            entry[proj] = (len(pages) - 1, off)
        if not cfg.is_attention(l):
            ker = one_conv_kernel(l)
            # 8B packs every tensor at 128 B; FastRPC DMA of the kernel
            # requires the same alignment.
            pad = (-len(pages[-1])) % 128
            if pad:
                pages[-1].extend(b"\x00" * pad)
            off = len(pages[-1])
            pages[-1].extend(ker)
            entry["conv"] = (len(pages) - 1, off)
        layer_map.append(entry)
        pkg._f32_cache.clear()

    # lm_head: append on last part when under MAX_WEIGHT_PAGE_BYTES (CLI style).
    lm_blob = pack_lm_head_int8(pkg, cfg)
    if not pages[-1] or len(pages[-1]) + len(lm_blob) > MAX_WEIGHT_PAGE_BYTES:
        seal_page()
        pages.append(bytearray())
    lm_page = len(pages) - 1
    lm_codes_off = len(pages[-1])
    pages[-1].extend(lm_blob)
    # codes[V*K] | tile-major sideband (nsum||scale per tile)
    lm_side_off = lm_codes_off + LM_HEAD_VOCAB_PAD * Hp
    # Legacy field names kept for emit: nsum_off==side_off; scale is in-sideband.
    lm_nsum_off = lm_side_off
    lm_scale_off = lm_side_off  # scale lives inside sideband tiles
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
    out_pages = [bytes(p) for p in pages]
    print(
        f"[qwen3] lm_head int8 page={lm_page} codes_off={lm_codes_off} "
        f"side_off={lm_side_off} V={cfg.vocab}→{LM_HEAD_VOCAB_PAD} K={Hp} "
        f"tile={LM_HEAD_TILE_ROWS} "
        f"n_tiles={LM_HEAD_VOCAB_PAD // LM_HEAD_TILE_ROWS} "
        f"({len(lm_blob) / 1e6:.1f} MB)",
        flush=True,
    )
    print(
        f"[qwen3] weight pages (CLI 12L parts, 2MiB-aligned): "
        f"{[round(len(p) / (1 << 20), 2) for p in out_pages]} MiB "
        f"total={sum(len(p) for p in out_pages) / (1 << 20):.1f} MiB",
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


def _legacy_mtime_cache_key(cfg: Qwen3Config, layers: int, source: str) -> str:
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
    cfg: Qwen3Config, layers: int, source: str, layout: str = "wh"
) -> str:
    """Stable cache id for pack geometry + quant source + weight layout.

    Uses quant-metadata content hash (12 hex) when present so rebuilds of the
    PCQ export invalidate the key; falls back to mtime of safetensors.
    ``layout`` is ``wh`` (strip), ``wh_dual`` (DeepK), or ``rm`` (column-proj).
    """
    src = os.path.abspath(source) if source else "fp"
    base = os.path.basename(src.rstrip("/")) or "src"
    raw = str(layout).lower()
    if raw in ("wh_dual", "dual", "dual_interleaved"):
        lay = "wh_dual"
    else:
        lay = "wh"
    qh = quant_metadata_sha256(src)
    if qh:
        tag = qh[:12]
    else:
        return _legacy_mtime_cache_key(cfg, layers, source) + f"_{lay}"
    return (
        f"v{PACK_BIN_VERSION}_L{layers}_H{cfg.hidden_pad}"
        f"_hd{cfg.head_dim_pad}_kv{cfg.kv_heads}_{base}_{tag}_{lay}"
    )


def _server_bin_dir(key: str) -> str:
    root = os.environ.get("REFFT_QWEN3_BIN_DIR", DEFAULT_SERVER_BIN_DIR)
    return os.path.join(root, key)


def _host_bin_dir(key: str) -> str:
    root = os.environ.get("REFFT_QWEN3_HOST_BIN_DIR", DEFAULT_HOST_BIN_DIR)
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


def _proj_tensor_specs(cfg: Qwen3Config) -> dict[str, dict[str, Any]]:
    """Per-projection dtype/layout/shape for the packed WH-I4 index."""
    H, Hp = cfg.hidden, cfg.hidden_pad
    hd, _hdp = cfg.head_dim, cfg.head_dim_pad
    I, Ip = cfg.intermediate, cfg.intermediate_pad  # noqa: E741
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
    cfg: Qwen3Config,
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
    remote = os.environ.get("REFFT_REMOTE_HOST", "ubuntu@10.10.0.151")
    try:
        subprocess.run(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "StrictHostKeyChecking=accept-new",
                "-o",
                "ConnectTimeout=5",
                remote,
                f"mkdir -p {server_dir}",
            ],
            check=False,
            capture_output=True,
            timeout=20,
        )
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
        print(f"[qwen3] warn: could not write server {server_path}: {e}", flush=True)


def build_bin_metadata(
    *,
    key: str,
    layers: int,
    cfg: Qwen3Config,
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
    if raw in ("wh_dual", "dual", "dual_interleaved"):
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
    cfg: Qwen3Config,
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
        f"[qwen3] stamped metadata alias {src_key} → {dst_key} "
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
    cfg: Qwen3Config,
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
    for i, blob in enumerate(pages):
        path = f"{server_dir}/page_{i}.bin"
        page_paths.append(path)
        page_sizes.append(len(blob))
        print(f"[qwen3] upload bin {path} ({len(blob) / 1e6:.1f} MB)…", flush=True)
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
        f"[qwen3] saved {len(pages)} page bin(s) + metadata "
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
            print(f"[qwen3] bin metadata unreadable {path}: {e}", flush=True)
            return None
    return None


def try_load_weight_bins(
    sess: ResourceSession,
    *,
    key: str,
    layers: int,
    cfg: Qwen3Config,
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
        print("[qwen3] bin metadata geometry/version mismatch; repack", flush=True)
        return None

    # Content-address quant export: mismatch → must repack.
    if source:
        want = quant_metadata_sha256(os.path.abspath(source))
        got = str(man.get("quant_metadata_sha256") or "")
        if want and got and want != got:
            print(
                f"[qwen3] quant metadata hash mismatch "
                f"(bin={got[:12]}… live={want[:12]}…); repack",
                flush=True,
            )
            return None
        if want and not got:
            # Legacy manifest without hash: accept if key/geometry matched,
            # but stamp a warning once so next save_weight_bins upgrades it.
            print(
                "[qwen3] bin metadata lacks quant hash (legacy); "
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
            print(f"[qwen3] bin missing on server {path}: {e}; repack", flush=True)
            return None
        if int(size) != int(want_sz):
            print(
                f"[qwen3] bin size mismatch {path}: got {size} want {want_sz}; repack",
                flush=True,
            )
            return None

    t0 = time.time()
    weight_ids: list[int] = []
    for path, nbytes in zip(page_paths, page_sizes):
        print(f"[qwen3] load bin {path} ({nbytes / 1e6:.1f} MB)…", flush=True)
        pid = sess.alloc_page(PageRole.WEIGHT, Access.READ_ONLY, nbytes)
        rid, _ = sess.repo_open(path, writable=False)
        try:
            sess.repo_to_page(rid, 0, pid, 0, nbytes)
        finally:
            sess.repo_close(rid)
        sess.page_map(pid)
        weight_ids.append(pid)
    qh = str(man.get("quant_metadata_sha256") or "")
    print(
        f"[qwen3] loaded {len(weight_ids)} weight page(s) from bins in "
        f"{time.time() - t0:.1f}s (skip pack"
        f"{', hash=' + qh[:12] if qh else ''})",
        flush=True,
    )
    return weight_ids, layer_map, lm_meta


# ---------------------------------------------------------------------------
# VISA program builders (text decoder)
# ---------------------------------------------------------------------------


def cache_offsets(m: Layout, layer: int) -> tuple[int, int, int, int]:
    slot = m.cfg.attn_slot(layer)
    if slot < 0:
        raise ValueError(f"cache_offsets: layer {layer} is not attention")
    code = m.kv_capacity * m.kv_width
    scale = m.kv_capacity * m.kv_kv_heads * 4
    kc = slot * m.kv_layer_bytes
    ks = kc + code
    vc = ks + scale
    vs = vc + code
    return kc, ks, vc, vs


def conv_ring_io_off(m: Layout, layer: int) -> int:
    """Byte offset of this conv layer's 3-tap ring on the IO page (8B)."""
    slot = m.cfg.conv_slot(layer)
    if slot < 0:
        raise ValueError(f"conv_ring_io_off: layer {layer} is not conv")
    return int(m.dc_conv_hist) + slot * int(m.conv_ring_bytes)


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


def _use_decode_tp() -> bool:
    """Decode m=1: N-sharded HVX only when REFFT_LINEAR=tp (opt-in A/B).

    Default is HMX MMA (large-N principle). TP remains available via env.
    """
    mode = _linear_mode()
    if mode in ("tp", "hvx_tp", "async"):
        return True
    return False


def _require_dsp_lm_meta(m: Layout) -> None:
    """Hard-require DSP lm_head weight page offsets (no host argmax fallback)."""
    if m.lm_page < 0 or m.lm_scale_off <= m.lm_codes_off:
        raise RuntimeError(
            "DSP lm_head metadata missing (lm_page/codes/scale); "
            "pack must include int8 lm_head — host argmax is forbidden"
        )


def emit_short_conv_mixer(
    b,
    resid,
    nrm,
    *,
    H: int,
    Hp: int,
    ah,
    tmp,
    mix,
    ring,
    ker,
    t0,
    t1,
    t2,
    in_page: int,
    in_off: int,
    out_page: int,
    out_off: int,
    ker_page: int,
    ker_off: int,
    ring_io_off: int,
) -> None:
    """Double-gated short-conv mixer + residual (M=1). Same graph as 8B.

    Composition of ``refft.hexagon.ops`` linears / quant / residual plus
    native f16 VZip MUL/ADD. History ring is 3 taps on IO page 0.
    """
    from refft.visa import DType, VZipOp, io_ref, weight_ref

    from refft.hexagon import ir
    from refft.visa import VMapOp

    if os.environ.get("REFFT_LFM_SKIP_CONV", "").strip().lower() in (
        "1",
        "true",
        "yes",
    ):
        return
    H_loc = int(H)
    emit_quant_u8_ah(b, ah, nrm, 1, Hp)
    mid_n = 3 * H_loc
    mid_np = ((mid_n + 31) // 32) * 32
    mid = tmp.resized(mid_np * 2)
    need_ah = ah_act_bytes(1, Hp)
    scales = ah.slice(need_ah, 1 * 4)
    emit_linear_u8i4_deepk_dualacc(
        b, mid, ah.resized(need_ah), scales, 1, Hp, mid_np, in_page, in_off
    )
    hl2 = H_loc * 2
    hf = H_loc * 4
    B = mid.slice(0, hl2)
    C = mid.slice(hl2, hl2)
    X = mid.slice(2 * hl2, hl2)
    ring_bytes = 3 * hl2
    h0 = ring.slice(0, hl2)
    h1 = ring.slice(hl2, hl2)
    h2 = ring.slice(2 * hl2, hl2)
    # v81 skel: f16 VZIP MUL AEE_UNKNOWN; f16 ADD and f32 MUL are fine.
    fa = b.frame.alloc_bytes(hf, "sc_fa")
    fb = b.frame.alloc_bytes(hf, "sc_fb")
    fd = b.frame.alloc_bytes(hf, "sc_fd")

    def _mul_f16(dst, a, c):
        ir.vmap(b, VMapOp.CONVERT, fa, a, H_loc, DType.F16, DType.F32)
        ir.vmap(b, VMapOp.CONVERT, fb, c, H_loc, DType.F16, DType.F32)
        ir.vzip_f32(b, VZipOp.MUL, fd, fa, fb, H_loc)
        ir.vmap(b, VMapOp.CONVERT, dst, fd, H_loc, DType.F32, DType.F16)

    b.dma_async(23, ring.resized(ring_bytes), io_ref(0, ring_io_off, ring_bytes))
    b.dma_wait(23)
    bx = t0.resized(hl2)
    _mul_f16(bx, B, X)
    b.memcpy(h0, h1)
    b.memcpy(h1, h2)
    b.memcpy(h2, bx)
    b.dma_async(24, io_ref(0, ring_io_off, ring_bytes), ring.resized(ring_bytes))
    b.dma_wait(24)
    b.dma_async(25, ker.resized(ring_bytes), weight_ref(ker_page, ker_off, ring_bytes))
    b.dma_wait(25)
    _mul_f16(t0.resized(hl2), ker.slice(0, hl2), h0)
    _mul_f16(t1.resized(hl2), ker.slice(hl2, hl2), h1)
    _mul_f16(t2.resized(hl2), ker.slice(2 * hl2, hl2), h2)
    acc = mix.resized(hl2)
    emit_residual_add(b, acc, t0.resized(hl2), t1.resized(hl2), H_loc)
    acc2 = t0.resized(hl2)
    emit_residual_add(b, acc2, acc, t2.resized(hl2), H_loc)
    y = mid.slice(2 * hl2, hl2)
    _mul_f16(y, C, acc2)
    emit_quant_u8_ah(b, ah, y, 1, H_loc)
    need_ah_y = ah_act_bytes(1, H_loc)
    scales_y = ah.slice(need_ah_y, 1 * 4)
    out = mix.resized(Hp * 2)
    emit_linear_u8i4_deepk_dualacc(
        b, out, ah.resized(need_ah_y), scales_y, 1, H_loc, Hp, out_page, out_off
    )
    emit_residual_add(b, resid, resid, out.resized(H * 2), H)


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
    profile: bool = False,
    profile_io_offset: int = 0,
    trace_off: int = 0,
    trace_cap: int = 0,
) -> bytes:
    """Prefill one chunk of real length ``C`` starting at global ``base_pos``.

    * ``C`` is the **true** token count for this chunk (never pad to
      :data:`PREFILL_CHUNK`). Full chunks use ``C == PREFILL_CHUNK``; the tail
      uses ``C == prompt_len % PREFILL_CHUNK`` (or full prompt when ≤ chunk).
    * ``base_pos`` is the absolute start index in the KV cache / sequence.
      ``base_pos == 0``: local VTCM causal SDPA (first / only chunk).
      ``base_pos > 0``: write K/V at ``base_pos``, then cache-aware SDPA so
      queries attend to all keys in ``[0, base_pos+C)``.
    * ``run_lm_head``: only the **last** chunk should set this True (TTFT token).
    * ``profile``: emit PROFILE_MARK stages (same region ids as decode) so a
      single prefill run yields per-stage DSP ms — for bottleneck analysis only.
    * ``trace_off`` / ``trace_cap``: when ``trace_cap > 0``, enable TRACE mode
      (per-op qtimer spans into IO at ``trace_off``) for
      ``misc/plot_timeline.py``. Mutually exclusive with ``profile`` region
      counters on the same IO range — place TRACE past prefill payloads.

    Expected device TTFT when the prompt is exactly one full chunk
    (``prompt_ids == PREFILL_CHUNK``): ~:data:`EXPECTED_TTFT_MS_CHUNK128` ms.
    """
    if C <= 0:
        raise ValueError(f"prefill C must be > 0, got {C}")
    if base_pos < 0:
        raise ValueError(f"prefill base_pos must be >= 0, got {base_pos}")
    cfg = m.cfg
    # Padded geometry only — Quant width must be % QUANT_ALIGN.
    H, hd, qh, I = cfg.hidden_pad, cfg.head_dim_pad, cfg.heads, cfg.intermediate_pad  # noqa: E741
    kvh = cfg.kv_heads  # native GQA
    qw, kvw = cfg.q_width_pad, cfg.kv_width_pad
    nl = m.layers
    cap = m.kv_capacity
    if base_pos + C > cap:
        raise ValueError(
            f"prefill chunk [{base_pos}, {base_pos + C}) exceeds kv_capacity={cap}"
        )
    b = visa.ProgramBuilder(8 << 20)
    use_mma = _use_mma()
    use_deepk = prefill_linear_deepk_enabled()
    # Shared HMX config, for what actually takes one: the non-DeepK linears,
    # and SDPA when it reads the int8 KV cache. A DeepK linear configures HMX
    # itself, and the first chunk's SDPA runs off f16 scratch — so a
    # single-chunk DeepK prefill has no consumer at all, and the 16 KiB block
    # would just be frame the DeepK engine cannot use.
    _sdpa_reads_cache = base_pos != 0
    hmx_cfg = None
    if (not use_deepk) or _sdpa_reads_cache:
        hmx_cfg = b.frame.alloc_bytes(
            visa.HMX_CONFIG_BYTES, "hmx", align=visa.HMX_AH_KTILE_BYTES
        )
        ir.hmx_setup(b, hmx_cfg)
    lw = m.local_weights(0)

    def mark(region: int) -> None:
        if profile:
            b.profile_mark(region)

    # Prefill IO for this chunk is always packed as if C tokens at offset 0
    # of the IO window (resid | rope_abs | norms); layout.pf_* match C.
    if m.pf_resid != C * H * 2:
        raise ValueError(
            f"layout.pf_resid={m.pf_resid} != C*H*2={C * H * 2}; "
            f"bind_programs must rebuild layout for this chunk length"
        )

    resid = b.frame.alloc_bytes(C * H * 2, "resid")
    rope = b.frame.alloc_bytes(C * hd * 2, "rope")
    # norms: per layer in_g | post_g | q_g | k_g  (Qwen3 head norms)
    per = (2 * H + 2 * hd) * 2
    norms_all = b.frame.alloc_bytes(nl * per + H * 2, "norms")
    in_g = [norms_all.slice(i * per, H * 2) for i in range(nl)]
    post_g = [norms_all.slice(i * per + H * 2, H * 2) for i in range(nl)]
    q_g = [norms_all.slice(i * per + 2 * H * 2, hd * 2) for i in range(nl)]
    k_g = [norms_all.slice(i * per + 2 * H * 2 + hd * 2, hd * 2) for i in range(nl)]
    final_g = norms_all.slice(nl * per, H * 2)

    mark(PROF_LOAD)
    b.dma_async(10, resid, visa.io_ref(0, 0, C * H * 2))
    b.dma_async(11, rope, visa.io_ref(0, m.pf_resid, C * hd * 2))
    b.dma_async(12, norms_all, visa.io_ref(0, m.pf_resid + m.pf_rope, nl * per + H * 2))
    b.dma_wait(10)
    b.dma_wait(11)
    b.dma_wait(12)
    # Softmax scale must use *native* head_dim (pad lanes are zero under RoPE-interleave).
    b.load_gpr_f32(3, sdpa_softmax_scale(cfg.head_dim))
    # Absolute base position for cache SDPA / KV write offset (GPR 14 free
    # of scale=3 and SdpaRegs defaults on the prefill path).
    BASE_POS = 14
    b.load_gpr(BASE_POS, base_pos)

    # The flash kernel carries its own softmax; the shared exp2 table was for
    # the multi-step hmx_u8i8 A/B, which the program no longer emits.

    # silu by gather instead of the ~30-op sigmoid polynomial. Measured worth
    # 30.3 of mlp_silu's 57.1 ms at C=128 (swap the sigmoid for a multiply:
    # same traffic, wrong numbers, mlp_silu 57.1 -> 26.8).
    #
    # A separate table from the softmax one on purpose. Sharing exp2 would
    # mean sigmoid(x) = t/(1+t) after the gather -- a reciprocal per vector,
    # which is the expensive half of the polynomial we are removing -- and in
    # this configuration (flash_hmx) there is no exp2 table allocated to share
    # anyway; it only exists on the HMX_U8I8 SDPA path.
    silu_tbl = None
    silu_stage = None
    if use_deepk and silu_lut_enabled():
        silu_tbl = b.frame.alloc_bytes(
            SOFTMAX_TABLE_BYTES, "silu_lut", align=SOFTMAX_TABLE_ALIGN
        )
        ir.softmax_table_init(b, silu_tbl, kind=1)
        # One staging buffer per HVX rank: the gather writes VTCM, and ranks
        # must not land in each other's.
        silu_stage = [
            b.frame.alloc_bytes(SILU_LUT_STAGE_BYTES, f"silu_stage_{t}", align=128)
            for t in range(MAX_LAUNCH_THREADS)
        ]

    # Tile-IR sizes: u8 AH + scales; f16 AH out (+128 slack for transpose LoadU).
    def _u8_ah_bytes(kk: int) -> int:
        return ah_act_bytes(C, kk) + C * 4

    def _f16_ah_bytes(nn: int) -> int:
        return fused_ah_out_elems(C, nn) * 2 + 128

    def linear_ah(out_ah_f16, ah_u8, sc, k, n, proj, i):
        """HMX linear: u8 AH act → f16 AH out (no pack_act_to_ah)."""
        page, off = lw[i][proj]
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
        """Bracket the DeepK epilogue out of `resume` when profiling."""
        return (PROF_DEEPK_EPI, resume) if profile else None

    # Prefill's builders. Same operators as decode, different M -- which is
    # the whole reason M is a construction parameter: the MMA issues per
    # ceil(M/64) block, so a chunk of 128 is two blocks against decode's one
    # and the two get genuinely different descriptor widths.
    ob = OpBuilder(b, profile=bool(profile), epi_region=PROF_DEEPK_EPI)
    pf_rms = RmsNormBuilder(ob, eps=cfg.rms_eps)
    pf_rope = RopeBuilder(ob)
    pf_res = ResidualBuilder(ob)
    pf_kvq = KvQuantBuilder(ob, head_dim=hd)
    _pf_lin_cache = {}

    def pf_lin(mm: int):
        """A LinearBuilder for this M. Row-blocked callers pass one HMX
        mblock; the full-chunk ones pass C, and they are different objects
        because M changes the answer, not just the arithmetic."""
        got = _pf_lin_cache.get(mm)
        if got is None:
            got = _pf_lin_cache[mm] = LinearBuilder(
                ob,
                emit=emit_linear_u8i4_deepk_dualacc,
                m=mm,
                vtcm_bytes=PREFILL_WEIGHT_VTCM,
                acc_budget_bytes=_prefill_acc_budget(cfg),
                engine_region=PROF_DEEPK_WALL,
            )
        return got

    pf_quant = QuantBuilder(ob, linear=pf_lin(HMX_ACC_ROWS), emit=emit_quant_u8_ah)
    pf_qkv = QkvBuilder(
        ob,
        linear=pf_lin(HMX_ACC_ROWS),
        vtcm_bytes=PREFILL_WEIGHT_VTCM,
        emit=emit_linear_qkv_u8i4_deepk,
    )
    pf_gu = GateUpBuilder(
        ob,
        linear=pf_lin(HMX_ACC_ROWS),
        vtcm_bytes=PREFILL_WEIGHT_VTCM,
        emit=emit_linear_gate_up_u8i4_deepk,
    )
    pf_sdpa = SdpaBuilder(
        ob,
        emit=emit_sdpa,
        causal=True,
        kernel="flash_hmx",
        vtcm_bytes=PREFILL_WEIGHT_VTCM,
    )
    # Prefill emits the f16 variant and quantises separately; decode fuses the
    # quantise into the same pass. Same operator, same solver, different
    # fusion -- which is what `emit=` is for.
    # variant= must match emit=: the f16 kernel shards 1.55x and the quant one
    # does not shard at all, so planning one with the other's constants moves
    # prefill by 20.5 Mcyc.
    pf_silu = SiluMulBuilder(ob, emit=emit_silu_mul_f16, variant="f16")

    def linear_deepk_rm(out_rm_f16, ah_u8, sc, k, n, proj, i, m=None, resume: int = 0):
        """Native DeepK dual-ACC: u8 AH act → f16 RM out.

        ``m`` defaults to the whole chunk; row-blocked callers (MLP) pass one
        HMX mblock so the ``m*n*4`` i32 accumulator stays inside VTCM.
        """
        page, off = lw[i][proj]
        mm = C if m is None else m
        pf_lin(mm).build(
            n=n,
            k=k,
            page=page,
            off=off,
            out=out_rm_f16.resized(mm * n * 2),
            ah=ah_u8,
            scales=sc,
            m=mm,
            resume=resume,
        )

    def ah_to_rm(rm: visa.MemRef, ah_f16: visa.MemRef, n: int) -> None:
        """Boundary only: AH f16 → row-major for residual / RoPE / SDPA."""
        need = fused_ah_out_elems(C, n) * 2
        ir.transpose_ah_to_rm(b, rm, ah_f16.resized(need), C, n, elem_bytes=2)

    if not use_mma:
        raise RuntimeError(
            "Qwen3 Tile-IR requires HMX (REFFT_LINEAR=hmx): AH chain has no "
            "planar pack_act_to_ah fallback"
        )

    for i in range(nl):
        kv_export_pending = False
        with b.frame.scope():
            # Residual entry: quant produces u8 AH (Tile-IR producer).
            act = b.frame.alloc_bytes(
                _u8_ah_bytes(H), "a_ah", align=visa.HMX_AH_KTILE_BYTES
            )
            if cfg.is_attention(i):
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
                    pf_rms(normed, resid, in_g[i], C, H)
                    pf_quant(act, normed, C, H)
                ah_qkv = act.resized(ah_act_bytes(C, H))
                sc_h = act.slice(ah_act_bytes(C, H), C * 4)
                pq, oq = lw[i]["q"]
                pk, ok = lw[i]["k"]
                pv, ov = lw[i]["v"]
                if use_deepk:
                    # Peak: native DeepK dual-ACC → f16 RM (no AH transpose).
                    #
                    # Row-blocked at one HMX mblock for the same reason as the MLP:
                    # DeepK's i32 accumulator is m*n*4, and Q (n=qw) is the widest
                    # accumulator in the attention block. SDPA still sees all C
                    # rows — only the projections are blocked, and Q/K/V are all
                    # complete before it runs.
                    band_h = ah_band_bytes(H)
                    # No row-block loop here: the builder solves the block size
                    # from the i32 accumulator budget and emits the calls. The
                    # slicers say where this model's bytes are, nothing more.
                    mark(PROF_QKV_LIN)
                    pf_qkv.build(
                        k=H,
                        n_q=qw,
                        n_k=kvw,
                        n_v=kvw,
                        pages=(pq, pk, pv),
                        offs=(oq, ok, ov),
                        q=lambda rb, r: q.slice(rb * qw * 2, r * qw * 2),
                        kk=lambda rb, r: k.slice(rb * kvw * 2, r * kvw * 2),
                        v=lambda rb, r: v.slice(rb * kvw * 2, r * kvw * 2),
                        ah=lambda rb, r: ah_qkv.slice(
                            (rb // HMX_ACC_ROWS) * band_h, band_h
                        ),
                        scales=lambda rb, r: sc_h.slice(rb * 4, r * 4),
                        # Resume into QKV's OWN region, not attn_in. The engine
                        # regions overlap the marks rather than closing them, so
                        # resuming into attn_in made it absorb the whole QKV
                        # execution -- 37.58 Mcyc for a region whose operators
                        # account for ~10. decode has always had this split;
                        # prefill did not, which is why prefill's profile had 27
                        # Mcyc that looked like it belonged to nobody.
                        m=C,
                        resume=PROF_QKV_LIN,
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
                        ir.transpose_ah_to_rm(
                            bb, q, q_ah.resized(need), C, qw, elem_bytes=2
                        )

                    def _ah_k(bb):
                        need = fused_ah_out_elems(C, kvw) * 2
                        ir.transpose_ah_to_rm(
                            bb, k, k_ah.resized(need), C, kvw, elem_bytes=2
                        )

                    def _ah_v(bb):
                        need = fused_ah_out_elems(C, kvw) * 2
                        ir.transpose_ah_to_rm(
                            bb, v, v_ah.resized(need), C, kvw, elem_bytes=2
                        )

                    if C > 1:
                        b.launch_group([(0, _ah_q), (1, _ah_k), (2, _ah_v)])
                    else:
                        _ah_q(b)
                        _ah_k(b)
                        _ah_v(b)
                # Qwen3 per-head RMSNorm (SmolVLM has none).
                mark(PROF_HEAD_NORM)
                pf_rms.heads(q, q_g[i], C, qh, hd)
                pf_rms.heads(k, k_g[i], C, kvh, hd)
                mark(PROF_ROPE)

                # RoPE: one native op per tensor (full C), Q || K when pool free.
                # Already fanned: Q and K are two ranks of one group, so each
                # body asks for a single thread rather than nesting a second fan.
                def _rope_q(bb):
                    pf_rope(q, q, rope, hd, qh, C, into=bb, threads=1)

                def _rope_k(bb):
                    pf_rope(k, k, rope, hd, kvh, C, into=bb, threads=1)

                if C > 1:
                    b.launch_group([(0, _rope_q), (1, _rope_k)])
                else:
                    _rope_q(b)
                    _rope_k(b)

                # The first chunk has no cache yet, so SDPA reads the resident
                # f16 K/V and runs BEFORE the int8 export, which lets the quant and
                # its DMA hide under o_proj and the MLP. A later chunk must export
                # first, because that is what it then reads. Same kernel either
                # way; what differs is which buffer holds the history.
                use_scratch_f16_sdpa = base_pos == 0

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
                    pf_kvq(kq, k, vq, v, C * kvh)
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
                    # This used to fall back to fused_fp16 below C=32, because
                    # flash gave first_token=9707 for the 12-token golden prompt.
                    # Retested: GOLDEN PASS at C=12 and TTFT 82.6 -> 67.9 ms. The
                    # gate outlived the defect it was routing around.
                    mark(PROF_SDPA)
                    pf_sdpa(
                        attn,
                        q,
                        k,
                        v,
                        hd,
                        qh,
                        kvh,
                        C,
                        tokens=C,
                        kv_heads=kvh,
                        scale_gpr=3,
                        kv_tile=0,
                        path=SDPA_PATH_FLASH_HMX,
                    )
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
                    # Reads the int8 KV cache. Same core as the branch
                    # above -- FlashAttentionF16Core -- with KvSourceI8 in front of
                    # it instead of the f16 scratch, because the DATA is int8 here,
                    # not because a different kernel was chosen. Flash is O(1) in
                    # kv_len where the fused kernel materialises a full score row
                    # per token.
                    layer_bytes = 2 * cap * kvw + 2 * cap * kvh * 4
                    pf_sdpa(
                        attn,
                        q,
                        visa.io_ref(1, kc, layer_bytes),
                        visa.io_ref(1, kc, layer_bytes),
                        hd,
                        qh,
                        kvh,
                        C,
                        tokens=C,
                        kv_heads=kvh,
                        scale_gpr=3,
                        kv_tile=KV_TILE,
                        base_pos_gpr=BASE_POS,
                        kv_capacity=cap,
                        k_scale=visa.io_ref(1, ks, cap * kvh * 4),
                        v_scale=visa.io_ref(1, vs, cap * kvh * 4),
                        hmx_config=hmx_cfg,
                        path=SDPA_PATH_FLASH_I8,
                    )

                mark(PROF_O_PROJ)
                pf_quant(act2, attn, C, qw)
                if use_deepk:
                    band_qw = ah_band_bytes(qw)
                    ah2_bytes = ah_act_bytes(C, qw)
                    po, oo = lw[i]["o"]
                    # One operator, so its row blocking is the builder's: it sizes
                    # the block from the i32 accumulator budget and emits however
                    # many calls that implies.
                    pf_lin(C).build(
                        n=H,
                        k=qw,
                        page=po,
                        off=oo,
                        out=lambda rb, r: proj.slice(rb * H * 2, r * H * 2),
                        ah=lambda rb, r: act2.slice(
                            (rb // HMX_ACC_ROWS) * band_qw,
                            ((r + HMX_ACC_ROWS - 1) // HMX_ACC_ROWS) * band_qw,
                        ),
                        scales=lambda rb, r: act2.slice(ah2_bytes + rb * 4, r * 4),
                        m=C,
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
                        i,
                    )
                    ah_to_rm(proj, proj_ah, H)
                pf_res(resid, resid, proj, C * H)
            # KV DMA stays in flight across o_proj + entire MLP (below).
            else:
                mark(PROF_ATTN_IN)
                with b.frame.scope():
                    normed = b.frame.alloc_bytes(C * H * 2, "n")
                    pf_rms(normed, resid, in_g[i], C, H)
                    mid_np = ((3 * H + 31) // 32) * 32
                    act_c = b.frame.alloc_bytes(
                        ah_act_bytes(1, H) + 4, "conv_ah", align=visa.HMX_AH_KTILE_BYTES
                    )
                    tmp_c = b.frame.alloc_bytes(mid_np * 2 + 256, "conv_tmp")
                    mix_c = b.frame.alloc_bytes(max(H, mid_np) * 2 + 256, "conv_mix")
                    ring = b.frame.alloc_bytes(3 * H * 2, "ring")
                    ker = b.frame.alloc_bytes(3 * H * 2, "ker")
                    t0 = b.frame.alloc_bytes(H * 2, "t0")
                    t1 = b.frame.alloc_bytes(H * 2, "t1")
                    t2 = b.frame.alloc_bytes(H * 2, "t2")
                    pin, oin = lw[i]["in_proj"]
                    po, oo = lw[i]["out_proj"]
                    pt, ot = lw[i]["conv"]
                    row = H * 2
                    for t in range(C):
                        emit_short_conv_mixer(
                            b,
                            resid.slice(t * row, row),
                            normed.slice(t * row, row),
                            H=cfg.hidden,
                            Hp=H,
                            ah=act_c,
                            tmp=tmp_c,
                            mix=mix_c,
                            ring=ring,
                            ker=ker,
                            t0=t0,
                            t1=t1,
                            t2=t2,
                            in_page=pin,
                            in_off=oin,
                            out_page=po,
                            out_off=oo,
                            ker_page=pt,
                            ker_off=ot,
                            ring_io_off=conv_ring_io_off(m, i),
                        )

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
                pf_rms(normed, resid, post_g[i], C, H)
                pf_quant(act, normed, C, H)
            ah_mlp = act.resized(ah_act_bytes(C, H))
            sc_h = act.slice(ah_act_bytes(C, H), C * 4)
            pg, og = lw[i]["gate"]
            pu, ou = lw[i]["up"]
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
                # The block size is solved, not typed: gate/up's i32
                # accumulator is what caps it. The LOOP stays here because it
                # is a cross-operator pipeline -- gate/up, silu, quant and
                # down all run per block -- which is the model's orchestration,
                # not any single operator's.
                mlp_step = pf_gu.row_block(I)
                for rb in range(0, C, mlp_step):
                    rows = min(mlp_step, C - rb)
                    with b.frame.scope():
                        ah_blk = ah_mlp.slice((rb // HMX_ACC_ROWS) * band_h, band_h)
                        sc_blk = sc_h.slice(rb * 4, rows * 4)
                        gate_rm = b.frame.alloc_bytes(rows * I * 2, "g_rm")
                        up_rm = b.frame.alloc_bytes(rows * I * 2, "u_rm")
                        mark(PROF_MLP_GATE_UP)
                        pf_gu.build(
                            k=H,
                            n_ff=I,
                            pages=(pg, pu),
                            offs=(og, ou),
                            gate=gate_rm,
                            up=up_rm,
                            ah=ah_blk,
                            scales=sc_blk,
                            m=rows,
                            resume=PROF_MLP_GATE_UP,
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
                        pf_silu(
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
                        pf_quant(ah_down, h_f16, rows, I)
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
                            i,
                            m=rows,
                            resume=PROF_MLP_DOWN,
                        )
                        resid_blk = resid.slice(rb * H * 2, rows * H * 2)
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
                emit_silu_mul_quant_ah(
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
                    i,
                )
                ah_to_rm(mlp, mlp_ah, H)
                pf_res(resid, resid, mlp, C * H)
            # Drain KV DMA after layer compute so handles 10..13 free for next
            # layer / lm_head. Quant cost remains after SDPA; DMA is hidden.
            if kv_export_pending:
                _wait_kv_dma()

    mark(PROF_FINAL)
    if run_lm_head:
        _require_dsp_lm_meta(m)
        # Score resid[C-1]: last row of *this program's* C. Last *real*
        # token only when the prompt just-fills C. LFM Who-are-you is 13
        # tokens padded to C=16; this model still greets from the pad row.
        # Thinking Qwen3 cannot — they ship prefill_C12. Do not replace
        # this slice with memcpy+index_last (broke 0.6B/1.7B first token).
        last_in = resid.slice((C - 1) * H * 2, H * 2)
        last = b.frame.alloc_bytes(H * 2, "y_last")
        pf_rms(last, last_in, final_g, 1, H)
        # Nothing but the KV cache and the token itself goes back to DDR.
        # This dump exists so the host can cross-check its f32 argmax against
        # the DSP's u8-vrmpy one; that is a debugging aid, not part of the
        # computation, so it is off unless asked for.
        if os.environ.get("REFFT_QWEN3_DUMP_LAST_NORM", "") not in ("", "0"):
            b.dma_async(15, visa.io_ref(0, m.pf_in, H * 2), last)
            b.dma_wait(15)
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
        # Vocab arg is padded rows (tile-aligned); native V ≤ pad (same contract
        # as smol when V % tile == 0 uses cfg.vocab).
        # REFFT_LMHEAD_F32=1: f32·i8 path (matches host argmax / golden token);
        # default stays u8-vrmpy (fast; may flip argmax under act quant).
        use_f32_lm = os.environ.get("REFFT_LMHEAD_F32", "0").strip() not in (
            "",
            "0",
            "false",
            "False",
            "no",
        )
        if use_f32_lm:
            # f32·i8 matches host golden argmax (no act u8 quant).
            emit_lm_head_argmax(
                b,
                40,
                last,
                H,
                m.lm_page,
                m.lm_codes_off,
                m.lm_scale_off,
                LM_HEAD_VOCAB_PAD,
                LM_HEAD_TILE_ROWS,
                sideband_tile_major=True,
                scale_is_f32=True,
                nsum_off=m.lm_nsum_off,
                regs=(41, 42, 43),
                dma=(10, 11, 12, 13),
            )
        else:
            emit_lm_head_argmax_vrmpy(
                b,
                40,
                last,
                H,
                m.lm_page,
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
    else:
        # Intermediate prefill chunk: no token; leave residual for next chunk.
        y = b.frame.alloc_bytes(C * H * 2, "y")
        pf_rms(y, resid, final_g, C, H)
        b.dma_async(10, visa.io_ref(0, m.pf_in, C * H * 2), y)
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
    global _LAST_PF_PEAK_STACK
    _LAST_PF_PEAK_STACK = list(b.frame.peak_stack)
    return b.finish()


def build_decode_program(
    m: Layout,
    kv_tile: int = KV_TILE,
    profile: bool = False,
    profile_io_offset: int = 0,
    trace_off: int = 0,
    trace_cap: int = 0,
) -> bytes:
    """One-token decode program for all layers.

    When ``profile=True``, emit PROFILE_MARK around major stages and write
    aggregate counters (summed over all layers) into IO at
    ``profile_io_offset``. See :data:`PROF_NAMES`.

    Decode is independent of prefill DeepK (``REFFT_VISA_LINEAR_DEEPK`` only
    changes prefill linears + dual WH pack).
    """
    cfg = m.cfg
    H, hd, qh, I = cfg.hidden_pad, cfg.head_dim_pad, cfg.heads, cfg.intermediate_pad  # noqa: E741
    kvh = cfg.kv_heads  # native GQA (5 for Qwen3); SDPA maps Q→KV via group
    qw, kvw = cfg.q_width_pad, cfg.kv_width_pad
    nl = m.layers
    b = visa.ProgramBuilder(8 << 20)
    use_tp = _use_decode_tp()
    use_mma = (not use_tp) and _use_mma()
    lw = m.local_weights(0)
    POS, KVOFF, ROWB, SCROWB, SCOFF = 14, 15, 16, 17, 18
    # TP launch bodies reuse gpr 20..28; keep POS/KVOFF etc. outside that range.
    tp_threads = min(
        MAX_LAUNCH_THREADS,
        int(os.environ.get("REFFT_LINEAR_TP_THREADS", str(MAX_LAUNCH_THREADS))),
    )

    # Orchestration state the emitters cannot hold: which activation is staged
    # in the DeepK arena, which profile region is open, and how many HVX ranks
    # a shape justifies. ob.b IS this ProgramBuilder, so anything not migrated
    # keeps working untouched.
    ob = OpBuilder(b, profile=bool(profile), epi_region=PROF_DEEPK_EPI)

    # Each operator's builder owns its own solver -- rope counts element pairs,
    # kv_quant counts head rows, residual counts streamed bytes -- so the rank
    # choice comes from the operator rather than from a shared threshold that
    # fits none of them.
    ew_rope = RopeBuilder(ob)
    ew_kvq = KvQuantBuilder(ob, head_dim=hd)
    ew_res = ResidualBuilder(ob)
    ew_rms = RmsNormBuilder(ob, eps=cfg.rms_eps)
    ew_silu = SiluMulBuilder(ob)
    kv_wb = KvCacheBuilder(
        ob, kv_heads=kvh, head_dim=hd, writeback_flags=visa.FLAG_DMA_VIA_ENGINE
    )

    # The linears plan their own descriptor widths against the frame tail and
    # send the result to the engine in ra/rb. QKV and gate/up do NOT reuse the
    # single-projection plan: QKV refills its pipeline three times over unequal
    # groups (Q is 64 strips, K and V 16 each) and gate/up twice over equal
    # ones, so they solve separately and reach different widths.
    def _dk_lin(region: int):
        return LinearBuilder(
            ob,
            emit=emit_linear_u8i4_deepk_dualacc,
            m=1,
            vtcm_bytes=DECODE_WEIGHT_VTCM,
            # m=1, so the accumulator is n*4 and can never force a block.
            # Declared anyway so row_block is derived rather than defaulted.
            acc_budget_bytes=HMX_ACC_ROWS * I * 4,
            engine_region=region,
        )

    # FOUR BUILDERS, FOUR ENGINE BASES. One builder meant one base meant one
    # summed counter, and "is o_proj's compute hidden under o_proj's DMA" was
    # not a question this program could answer. The fused Qkv/GateUp builders
    # read their linear's base (`self._lin._engine`), so giving each its own
    # LinearBuilder is all it takes.
    dk_lin = _dk_lin(PROF_DEEPK_WALL)  # kept: the aggregate, unchanged
    dk_lin_o = _dk_lin(PROF_ENG_O)
    dk_lin_dn = _dk_lin(PROF_ENG_DOWN)
    dk_qkv = QkvBuilder(
        ob,
        linear=_dk_lin(PROF_ENG_QKV),
        vtcm_bytes=DECODE_WEIGHT_VTCM,
        emit=emit_linear_qkv_u8i4_deepk,
    )
    dk_gu = GateUpBuilder(
        ob,
        linear=_dk_lin(PROF_ENG_GU),
        vtcm_bytes=DECODE_WEIGHT_VTCM,
        emit=emit_linear_gate_up_u8i4_deepk,
    )
    ew_quant = QuantBuilder(ob, linear=dk_lin, emit=emit_quant_u8_ah)
    sdpa_b = SdpaBuilder(
        ob,
        emit=emit_sdpa,
        causal=True,
        kernel="fused_u8i8",
        vtcm_bytes=DECODE_WEIGHT_VTCM,
    )

    def mark(region: int) -> None:
        if profile:
            b.profile_mark(region)

    def dk_epi(resume: int):
        """Bracket the DeepK ZP epilogue out of `resume` when profiling.

        The prefill builder has had this since the epilogue was measured at
        ~2.4x the gemm at m=64; decode never did, so everything between the
        linear's mark and the engine's own wall -- epilogue, requant, opcode
        dispatch -- arrived as one 9.1 ms/token residual.
        """
        return (PROF_DEEPK_EPI, resume) if profile else None

    per = (2 * H + 2 * hd) * 2
    resid = b.frame.alloc_bytes(H * 2, "resid")
    rope = b.frame.alloc_bytes(hd * 2, "rope")
    norms = b.frame.alloc_bytes(nl * per + H * 2, "norms")
    # Decode was left on SiluMulFp16's sigmoid polynomial while prefill has
    # gathered from a VTCM table since the DeepK MLP landed. The kernel notes
    # the polynomial as 30.3 of mlp_silu's 57.1 ms at C=128; nothing about
    # that is prefill-specific. m=1 runs one rank, so one staging buffer.
    dc_silu_tbl = None
    dc_silu_stage = None
    if silu_lut_enabled():
        dc_silu_tbl = b.frame.alloc_bytes(
            SOFTMAX_TABLE_BYTES, "dc_silu_lut", align=SOFTMAX_TABLE_ALIGN
        )
        ir.softmax_table_init(b, dc_silu_tbl, kind=1)
        dc_silu_stage = b.frame.alloc_bytes(
            SILU_LUT_STAGE_BYTES, "dc_silu_stage", align=128
        )
    in_g = [norms.slice(i * per, H * 2) for i in range(nl)]
    post_g = [norms.slice(i * per + H * 2, H * 2) for i in range(nl)]
    q_g = [norms.slice(i * per + 2 * H * 2, hd * 2) for i in range(nl)]
    k_g = [norms.slice(i * per + 2 * H * 2 + hd * 2, hd * 2) for i in range(nl)]
    final_g = norms.slice(nl * per, H * 2)

    mark(PROF_LOAD)
    b.dma_async(10, resid, visa.io_ref(0, 0, H * 2))
    b.dma_async(11, norms, visa.io_ref(0, m.dc_norms, nl * per + H * 2))
    b.dma_async(12, rope, visa.io_ref(0, m.dc_rope, hd * 2))
    b.load_gpr_mem(POS, visa.io_ref(0, m.dc_pos, 4))
    b.dma_wait(10)
    b.dma_wait(11)
    b.dma_wait(12)
    b.load_gpr(ROWB, kvw)
    b.gpr_mul(KVOFF, POS, ROWB)
    b.load_gpr(SCROWB, kvh * 4)
    b.gpr_mul(SCOFF, POS, SCROWB)
    # Softmax scale: native head_dim (see sdpa_softmax_scale).
    b.load_gpr_f32(3, sdpa_softmax_scale(cfg.head_dim))
    # HMX config for linears; exp2 only when A/B HMX U8I8 SDPA is selected.
    hmx_cfg = b.frame.alloc_bytes(
        visa.HMX_CONFIG_BYTES, "hmx", align=visa.HMX_AH_KTILE_BYTES
    )
    ir.hmx_setup(b, hmx_cfg)

    def _tp_strips_per_dma(n: int, thr: int) -> int:
        """Largest B in {4,2,1} that divides every N-shard tile count."""
        n_tiles = n // 32
        base, rem = divmod(n_tiles, thr)
        # Shard sizes are base or base+1.
        for B in (4, 2, 1):
            if base % B == 0 and (base + 1) % B == 0:
                return B
            if rem == 0 and base % B == 0:
                return B
        return 1

    def _u8_ah_bytes_dc(kk: int) -> int:
        return ah_act_bytes(1, kk) + 4

    def _f16_ah_bytes_dc(nn: int) -> int:
        return fused_ah_out_elems(1, nn) * 2 + 128

    def linear_rm(
        out_rm_f16, ah_u8, sc, k, n, proj, i, resume: int = 0, lin=None, **kw
    ):
        """Decode: u8 AH x dual-interleaved WH-I4 -> f16 row-major.

        DeepK dual-ACC, the same schedule prefill runs, so both read one WH
        pack. It writes row-major directly, so the AH->RM transpose the strip
        path needed here is gone.
        """
        page, off = lw[i][proj]
        # The builder supplies the engine accounting (wall/DMA/compute plus the
        # slot count) AND the solved tiling. Decode is weight-bandwidth bound,
        # so whether the stream engine got the slots the emitter planned -- or
        # silently fell back to 1 -- is the number that explains its throughput.
        (lin or dk_lin).build(
            n=n,
            k=k,
            page=page,
            off=off,
            out=out_rm_f16.resized(n * 2),
            ah=ah_u8,
            scales=sc,
            m=1,
            resume=resume,
            **kw,
        )

    def ah_to_rm_dc(rm, ah_f16, n: int) -> None:
        need = fused_ah_out_elems(1, n) * 2
        ir.transpose_ah_to_rm(b, rm, ah_f16.resized(need), 1, n, elem_bytes=2)

    # -----------------------------------------------------------------
    # GEMV decode chain (REFFT_LINEAR=tp): every linear is HVX vrmpy over
    # the SAME WH-I4 pack prefill reads. No HMX in the layer loop at all.
    # -----------------------------------------------------------------
    #
    # WHAT CHANGES AGAINST THE HMX CHAIN, and it is only the two ends:
    #
    #   activation  planar u8 codes[k] || scale f32, from `quant.u8.per_token`.
    #               The HMX chain stages AH (64 rows x 32 k per 2048 B
    #               crouton) because that is what the array reads; vrmpy takes
    #               a BROADCAST plane instead -- one 128 B vector per FOUR k,
    #               each 4-byte group splatted over 32 lanes -- and the chain
    #               builds that itself from the planar codes.
    #   `down`      loses its `pack_act_to_ah`. silu_mul_quant already writes
    #               planar u8, which the HMX path then had to re-pack into AH;
    #               the chain consumes it directly.
    #
    # WHAT DOES NOT CHANGE: the weights. Both paths read WH-I4 strips plus the
    # `sums i32[n] | wscale f32[n]` sideband at the same offsets on the same
    # pin-all pages -- one pack, two readers. That was already true before this
    # branch existed and is the reason the switch is a linear swap and not a
    # repack.
    #
    # The outputs are f16 row-major from the fused zp-scale epilogue, which is
    # byte-for-byte the shape `linear_rm` produced, so rope / sdpa / silu /
    # residual are untouched.
    if use_tp:
        # One dual-buffer half must hold the WIDEST strip any projection
        # streams, and that is set by K alone: down reads K=I (152 KiB at
        # I=9728) against 40 KiB for the K=H shapes. Sizing this from H would
        # make `down` fail the chain's own strip > half check at build time.
        chain_shapes = [(H, qw), (H, kvw), (qw, H), (H, I), (I, H)]
        chain_dual = prefill_linear_deepk_enabled()
        # A DUAL BATCH IS A PAIR, so one half must hold TWO strips of the
        # widest K -- `down` at K=I is 152 KiB, so 304. Sized from one strip
        # the kernel's `B &= ~1` lands on zero and the op refuses; that is a
        # build-time property of the shape, not a runtime edge.
        half = shared_slot_half_bytes(chain_shapes) * (2 if chain_dual else 1)
        max_tiles = max(n // 32 for _, n in chain_shapes)

        def _ws_bytes(thr: int) -> int:
            cols = ((max_tiles + thr - 1) // thr) * 32
            return 2 * half + cols * 8 + 4

        # Threads come from the VTCM budget, not from a constant. Doubling the
        # half for the dual pack is what makes this bind: four ranks of two
        # `down` strips each does not fit, three does.
        chain_threads = tp_threads
        while (
            chain_threads > 1
            and chain_threads * _ws_bytes(chain_threads) > DECODE_WEIGHT_VTCM
        ):
            chain_threads -= 1
        ws_bytes = _ws_bytes(chain_threads)
        chain_slots = [
            b.frame.alloc_bytes(ws_bytes, f"gemv_ws{r}", align=128)
            for r in range(chain_threads)
        ]

        # chain_dual: read the pack PREFILL leaves. Both layouts are called
        # "WH-I4" and are not interchangeable -- DeepK stores
        # tile(n0,kt) || tile(n1,kt) per N-PAIR, column-strip major stores one
        # n-tile's k-tiles adjacent. Reading the wrong one returns a full,
        # non-zero, entirely wrong result: measured, as all-zero logits after a
        # correct first token.
        def chain(steps, resume: int = 0):
            del resume  # the fused op carries no per-step profile region
            emit_linear_u8i4_chain(
                b,
                steps,
                threads=chain_threads,
                ext_slots=chain_slots,
                slot_half_bytes=half,
                dual_il=chain_dual,
            )

        def _planar_bytes(kk: int) -> int:
            """u8 codes[k] || f32 scale -- what quant.u8.per_token writes."""
            return kk + 4

        for i in range(nl):
            with b.frame.scope():
                normed = b.frame.alloc_bytes(H * 2, "n")
                act = b.frame.alloc_bytes(_planar_bytes(H), "a_p", align=128)
                act2 = b.frame.alloc_bytes(_planar_bytes(qw), "a2_p", align=128)
                proj = b.frame.alloc_bytes(H * 2, "o")
                q = b.frame.alloc_bytes(qw * 2, "q")
                k = b.frame.alloc_bytes(kvw * 2, "k")
                v = b.frame.alloc_bytes(kvw * 2, "v")
                attn = b.frame.alloc_bytes(qw * 2, "attn")

                mark(PROF_ATTN_IN)
                ew_rms(normed, resid, in_g[i], 1, H)
                ir.quant(b, visa.QuantScheme.U8_PER_TOKEN, act, normed, 1, H)
                pq, oq = lw[i]["q"]
                pk, ok = lw[i]["k"]
                pv, ov = lw[i]["v"]
                mark(PROF_QKV_LIN)
                # Q, K and V in ONE launch_group. Three separate chains would
                # pay three launch_waits and re-broadcast the shared activation
                # three times; the chain caches the broadcast per (act, k).
                chain(
                    [
                        LinearChainStep(
                            out=q,
                            act_blob=act,
                            k=H,
                            n=qw,
                            weight_page=pq,
                            weight_base=oq,
                        ),
                        LinearChainStep(
                            out=k,
                            act_blob=act,
                            k=H,
                            n=kvw,
                            weight_page=pk,
                            weight_base=ok,
                        ),
                        LinearChainStep(
                            out=v,
                            act_blob=act,
                            k=H,
                            n=kvw,
                            weight_page=pv,
                            weight_base=ov,
                        ),
                    ]
                )

                mark(PROF_ATTN_IN)
                ew_rms.heads(q, q_g[i], 1, qh, hd)
                ew_rms.heads(k, k_g[i], 1, kvh, hd)
                mark(PROF_ROPE)
                kq = b.frame.alloc_bytes(kvw + kvh * 4, "kq")
                vq = b.frame.alloc_bytes(kvw + kvh * 4, "vq")
                ew_rope(q, q, rope, hd, qh, 1)
                ew_rope(k, k, rope, hd, kvh, 1)
                ew_kvq(kq, k, vq, v, kvh)
                mark(PROF_KV_EXPORT)
                kc, ks, vc, vs = cache_offsets(m, i)
                kv_wb.writeback(
                    lambda off, n: visa.io_ref(1, off, n),
                    kq,
                    vq,
                    (kc, ks, vc, vs),
                    (KVOFF, SCOFF),
                )
                mark(PROF_SDPA)
                cap = m.kv_capacity
                layer_bytes = 2 * cap * kvw + 2 * cap * kvh * 4
                layer = visa.io_ref(1, kc, layer_bytes)
                sdpa_b(
                    attn,
                    q,
                    layer,
                    layer,
                    hd,
                    qh,
                    kvh,
                    1,
                    tokens=1,
                    kv_heads=kvh,
                    scale_gpr=3,
                    kv_tile=kv_tile,
                    base_pos_gpr=POS,
                    kv_capacity=cap,
                    k_scale=visa.io_ref(1, ks, cap * kvh * 4),
                    v_scale=visa.io_ref(1, vs, cap * kvh * 4),
                    hmx_config=hmx_cfg,
                    path=SDPA_PATH_FUSED_U8I8,
                )

                mark(PROF_O_PROJ)
                mark(PROF_O_QUANT)
                ir.quant(b, visa.QuantScheme.U8_PER_TOKEN, act2, attn, 1, qw)
                po, oo = lw[i]["o"]
                mark(PROF_O_LIN)
                chain(
                    [
                        LinearChainStep(
                            out=proj,
                            act_blob=act2,
                            k=qw,
                            n=H,
                            weight_page=po,
                            weight_base=oo,
                        )
                    ]
                )
                mark(PROF_O_PROJ)
                ew_res(resid, resid, proj, H)

                mark(PROF_MLP_IN)
                ew_rms(normed, resid, post_g[i], 1, H)
                ir.quant(b, visa.QuantScheme.U8_PER_TOKEN, act, normed, 1, H)
                mlp = b.frame.alloc_bytes(H * 2, "m")
                gate_rm = b.frame.alloc_bytes(I * 2, "g_rm")
                up_rm = b.frame.alloc_bytes(I * 2, "u_rm")
                h_u8_p = b.frame.alloc_bytes(_planar_bytes(I), "h_u8p")
                pg, og = lw[i]["gate"]
                pu, ou = lw[i]["up"]
                mark(PROF_MLP_GATE_UP)
                chain(
                    [
                        LinearChainStep(
                            out=gate_rm,
                            act_blob=act,
                            k=H,
                            n=I,
                            weight_page=pg,
                            weight_base=og,
                        ),
                        LinearChainStep(
                            out=up_rm,
                            act_blob=act,
                            k=H,
                            n=I,
                            weight_page=pu,
                            weight_base=ou,
                        ),
                    ]
                )
                mark(PROF_MLP_SILU)
                ew_silu(
                    h_u8_p, gate_rm, up_rm, 1, I, table=dc_silu_tbl, stage=dc_silu_stage
                )
                mark(PROF_MLP_DOWN)
                pd, od = lw[i]["down"]
                mark(PROF_DOWN_LIN)
                # NO pack_act_to_ah. silu_mul_quant already wrote planar u8
                # codes || scale, which is exactly what the chain consumes --
                # the HMX path had to re-pack that into AH for the array.
                chain(
                    [
                        LinearChainStep(
                            out=mlp,
                            act_blob=h_u8_p,
                            k=I,
                            n=H,
                            weight_page=pd,
                            weight_base=od,
                        )
                    ]
                )
                mark(PROF_MLP_DOWN)
                ew_res(resid, resid, mlp, H)

    if not use_tp and not use_mma:
        raise RuntimeError("Qwen3 Tile-IR requires HMX (REFFT_LINEAR=hmx)")

    for i in range(0 if use_tp else nl):
        with b.frame.scope():
            normed = b.frame.alloc_bytes(H * 2, "n")
            act = b.frame.alloc_bytes(
                _u8_ah_bytes_dc(H), "a_ah", align=visa.HMX_AH_KTILE_BYTES
            )
            # No q_ah / k_ah / v_ah / o_ah / g_ah / u_ah / h_ah / m_ah here.
            # Decode allocated all eight and referenced none -- they are the
            # prefill path's fused-AH buffers, and this loop runs the DeepK
            # row-major chain (gate_rm / up_rm / h_u8p / down_ah) instead.
            # Worth 4.4 MiB of frame, though NOT of high-water: removing them
            # moved dc_scratch only 6.46 -> 6.08 MB, because the peak is owned
            # by lm_head's 5.24 MB of per-rank column buffers, not by the layer.
            mark(PROF_ATTN_IN)
            ew_rms(normed, resid, in_g[i], 1, H)
            # QuantBuilder drops the ACT residency claim itself. The frame is
            # LIFO, so every layer's AH lands at the SAME offset -- identical
            # (space, binding, offset, m, k) with entirely different contents.
            # Without that, the claim survives into the next layer and QKV
            # reads the PREVIOUS layer's activation: first_token still 40,
            # every token after it garbage.
            ew_quant(act, normed, 1, H)
            if cfg.is_attention(i):
                q = b.frame.alloc_bytes(qw * 2, "q")
                k = b.frame.alloc_bytes(kvw * 2, "k")
                v = b.frame.alloc_bytes(kvw * 2, "v")
                attn = b.frame.alloc_bytes(qw * 2, "attn")
                act2 = b.frame.alloc_bytes(
                    _u8_ah_bytes_dc(qw), "a2_ah", align=visa.HMX_AH_KTILE_BYTES
                )
                proj = b.frame.alloc_bytes(H * 2, "o")
                ah_qkv = act.resized(ah_act_bytes(1, H))
                sc_h = act.slice(ah_act_bytes(1, H), 4)
                pq, oq = lw[i]["q"]
                pk, ok = lw[i]["k"]
                pv, ov = lw[i]["v"]
                # DeepK reads the dual-interleaved pack prefill leaves on the
                # pin-all pages -- one WH set serves both paths -- and writes f16
                # row-major, so the three AH->RM transposes this used to need are
                # gone with it.
                mark(PROF_QKV_LIN)
                # Bracket the ZP epilogue out of the linear regions. Only prefill
                # did this; decode's 9.1 ms of "inside the mark, outside the engine"
                # was one undifferentiated residual, and the epilogue is the largest
                # thing in there (pure HVX over m*n, ~2.4x the gemm at m=64).
                # The fused QKV emitter, not three raw dualacc calls: it stages
                # the shared activation ONCE. The engine re-DMAs the whole AH per
                # call and ah_bytes is k_tiles*2048 regardless of M, so three calls
                # moved the same 160 KiB to the same address three times -- 11.5 MB
                # a token of pure repetition at 36 layers.
                dk_qkv.build(
                    k=H,
                    n_q=qw,
                    n_k=kvw,
                    n_v=kvw,
                    pages=(pq, pk, pv),
                    offs=(oq, ok, ov),
                    q=q,
                    kk=k,
                    v=v,
                    ah=ah_qkv,
                    scales=sc_h,
                    m=1,
                    resume=PROF_QKV_LIN,
                )
                mark(PROF_ATTN_IN)
                ew_rms.heads(q, q_g[i], 1, qh, hd)
                ew_rms.heads(k, k_g[i], 1, kvh, hd)
                # CROSS-OP PREFETCH BELONGS HERE and is NOT wired: o_proj's
                # weights depend on nothing computed between this point and its own
                # call, so its opening wave could fly during rope + kv_quant +
                # kv_export + SDPA -- the layer's largest DMA-idle stretch. The
                # engine plumbing for it exists (kFlagDeepKPrefetchOnly /
                # kFlagDeepKPrefetched); placing it here returned "ReadPage out of
                # range" and the cause is not yet isolated, so it is not wired.
                mark(PROF_ROPE)
                kq = b.frame.alloc_bytes(kvw + kvh * 4, "kq")
                vq = b.frame.alloc_bytes(kvw + kvh * 4, "vq")
                ew_rope(q, q, rope, hd, qh, 1)
                ew_rope(k, k, rope, hd, kvh, 1)
                ew_kvq(kq, k, vq, v, kvh)
                mark(PROF_KV_EXPORT)
                kc, ks, vc, vs = cache_offsets(m, i)
                # Through the DMA engine, not std::memcpy. MEMCPY's synchronous
                # path is a scalar copy at a measured 0.85 GB/s, and decode writes
                # back 4160 B per layer -- 150 KB/token, ~0.18 ms of the 0.49 ms
                # this region costs. Prefill already uses dma_async here; decode
                # was the odd one out. The flag keeps the op count and the
                # synchronous contract and only changes who moves the bytes.
                kv_wb.writeback(
                    lambda off, n: visa.io_ref(1, off, n),
                    kq,
                    vq,
                    (kc, ks, vc, vs),
                    (KVOFF, SCOFF),
                )
                mark(PROF_SDPA)
                cap = m.kv_capacity
                # fused_u8i8, unconditionally. MEASURED against the flash core on
                # this exact shape: sdpa 4.46 vs 6.45 Mcyc/token, decode 52.6 vs
                # 54.1 ms. Flash is O(1) in kv_len and wins eventually, but at the
                # context this program serves it does not, and the program does not
                # get to decide at build time -- one operator, chosen here, with
                # the number that chose it. Prefill's program picks flash for the
                # same reason in reverse.
                # Measured (36 layers, ctx<=24): sdpa is 12.18 / 5.96 / 3.03 ms per
                # token at 1 / 2 / 4 ranks -- 2.04x and 4.02x, linear. That rules
                # out the launch_group fan as the cost and makes 4 (the HW thread
                # count) the floor this knob reaches.
                #
                # It does NOT mean compute-bound, which is how this comment first
                # read. One rank spends ~338 us/layer on ~147K MACs = ~1.4
                # MAC/cycle, far off HVX peak, and linear thread scaling is just as
                # consistent with memory LATENCY that each extra thread hides with
                # its own outstanding misses. The mechanism: sdpa_u8i8 maps the KV
                # MemRef and reads DDR with no prefetch at all, while both flash
                # sources l2fetch the next KV block ahead of the tile loads
                # (flash_attention_f16.h L2Fetch). Fixing that belongs with the
                # move to flash, not with this knob.
                # One ref spanning K||k_scale||V||v_scale -- the layer plane.
                layer_bytes = 2 * cap * kvw + 2 * cap * kvh * 4
                layer = visa.io_ref(1, kc, layer_bytes)
                sdpa_b(
                    attn,
                    q,
                    layer,
                    layer,
                    hd,
                    qh,
                    kvh,
                    1,
                    tokens=1,
                    kv_heads=kvh,
                    scale_gpr=3,
                    kv_tile=kv_tile,
                    base_pos_gpr=POS,
                    kv_capacity=cap,
                    k_scale=visa.io_ref(1, ks, cap * kvh * 4),
                    v_scale=visa.io_ref(1, vs, cap * kvh * 4),
                    hmx_config=hmx_cfg,
                    path=SDPA_PATH_FUSED_U8I8,
                )
                mark(PROF_O_PROJ)
                mark(PROF_O_QUANT)
                ew_quant(act2, attn, 1, qw)
                mark(PROF_O_LIN)
                linear_rm(
                    proj,
                    act2.resized(ah_act_bytes(1, qw)),
                    act2.slice(ah_act_bytes(1, qw), 4),
                    qw,
                    H,
                    "o",
                    i,
                    resume=PROF_O_LIN,
                    lin=dk_lin_o,
                )
                mark(PROF_O_PROJ)
                ew_res(resid, resid, proj, H)

            else:
                mark(PROF_ATTN_IN)
                mid_np = ((3 * H + 31) // 32) * 32
                tmp_c = b.frame.alloc_bytes(mid_np * 2 + 256, "conv_tmp")
                mix_c = b.frame.alloc_bytes(max(H, mid_np) * 2 + 256, "conv_mix")
                ring = b.frame.alloc_bytes(3 * H * 2, "ring")
                ker = b.frame.alloc_bytes(3 * H * 2, "ker")
                t0 = b.frame.alloc_bytes(H * 2, "t0")
                t1 = b.frame.alloc_bytes(H * 2, "t1")
                t2 = b.frame.alloc_bytes(H * 2, "t2")
                pin, oin = lw[i]["in_proj"]
                po, oo = lw[i]["out_proj"]
                pt, ot = lw[i]["conv"]
                emit_short_conv_mixer(
                    b,
                    resid,
                    normed,
                    H=cfg.hidden,
                    Hp=H,
                    ah=act,
                    tmp=tmp_c,
                    mix=mix_c,
                    ring=ring,
                    ker=ker,
                    t0=t0,
                    t1=t1,
                    t2=t2,
                    in_page=pin,
                    in_off=oin,
                    out_page=po,
                    out_off=oo,
                    ker_page=pt,
                    ker_off=ot,
                    ring_io_off=conv_ring_io_off(m, i),
                )

            mark(PROF_MLP_IN)
            ew_rms(normed, resid, post_g[i], 1, H)
            ew_quant(act, normed, 1, H)
            ah_mlp = act.resized(ah_act_bytes(1, H))
            sc_h = act.slice(ah_act_bytes(1, H), 4)
            mlp = b.frame.alloc_bytes(H * 2, "m")
            # Decode gate/up: sequential dual-chunk (cost-planned nchunk).
            mark(PROF_MLP_GATE_UP)
            pg, og = lw[i]["gate"]
            pu, ou = lw[i]["up"]
            # Same DeepK chain the prefill MLP runs: RM gate/up -> planar
            # silu+quant -> pack AH -> full-N down. The strip path could keep
            # gate/up in AH and let silu_mul_quant_ah read it directly; DeepK
            # writes RM, so the pack comes back. It buys reading the one WH
            # pack prefill left on the pages.
            gate_rm = b.frame.alloc_bytes(I * 2, "g_rm")
            up_rm = b.frame.alloc_bytes(I * 2, "u_rm")
            h_u8_p = b.frame.alloc_bytes(I + 4, "h_u8p")
            dk_gu.build(
                k=H,
                n_ff=I,
                pages=(pg, pu),
                offs=(og, ou),
                gate=gate_rm,
                up=up_rm,
                ah=ah_mlp,
                scales=sc_h,
                m=1,
                resume=PROF_MLP_GATE_UP,
            )
            # gate_up is half the decode weight traffic and was the one DeepK
            # linear with no engine timing at all, so deepk_wall described a
            # fraction of the stream and could not be reconciled against bytes:
            # 17.28 Mcyc for the other three would be 77 GB/s, past this DDR's
            # measured 54.4 ceiling. The builder supplies the region.
            mark(PROF_MLP_SILU)
            ew_silu(
                h_u8_p, gate_rm, up_rm, 1, I, table=dc_silu_tbl, stage=dc_silu_stage
            )
            mark(PROF_MLP_DOWN)
            ah_down = b.frame.alloc_bytes(
                ah_act_bytes(1, I), "down_ah", align=visa.HMX_AH_KTILE_BYTES
            )
            mark(PROF_DOWN_PACK)
            ir.pack_act_to_ah(b, ah_down, h_u8_p.resized(I), 1, I)
            mark(PROF_DOWN_LIN)
            linear_rm(
                mlp,
                ah_down,
                h_u8_p.slice(I, 4),
                I,
                H,
                "down",
                i,
                resume=PROF_DOWN_LIN,
                lin=dk_lin_dn,
            )
            mark(PROF_MLP_DOWN)
            ew_res(resid, resid, mlp, H)

    mark(PROF_FINAL)
    _require_dsp_lm_meta(m)
    y = b.frame.alloc_bytes(H * 2, "y")
    ew_rms(y, resid, final_g, 1, H)
    # HVX vrmpy int8 lm_head + argmax. Token u32 at dc_hidden_out.
    # GPRs 40..49 free of POS/TP/SdpaRegs; DMA 10/11 freed after layer loop.
    mark(PROF_LMHEAD)
    tok = b.frame.alloc_bytes(4, "lm_tok")
    lm_head = LmHeadBuilder(
        ob,
        emit=emit_lm_head_argmax_vrmpy,
        tp_threads=min(
            4, int(os.environ.get("REFFT_LMHEAD_TP_THREADS", str(LM_HEAD_TP_THREADS)))
        ),
        compute_threads=min(
            4,
            int(
                os.environ.get(
                    "REFFT_LMHEAD_COMPUTE_THREADS", str(LM_HEAD_COMPUTE_THREADS)
                )
            ),
        ),
        vtcm_bytes=DECODE_WEIGHT_VTCM,
    )
    lm_head(
        40,
        y,
        H,
        m.lm_page,
        m.lm_codes_off,
        m.lm_scale_off,
        LM_HEAD_VOCAB_PAD,
        LM_HEAD_TILE_ROWS,
        nsum_off=m.lm_nsum_off,
        online_nsum=False,
        sideband_tile_major=True,
        scale_is_f32=True,
        nsum_is_f32=True,
        scratch_budget=_lm_scratch_budget(b, cfg.intermediate_pad),
        regs=(41, 42, 43),
        dma=(10, 11, 12, 13),
    )
    b.store_gpr_mem(tok, 40)
    b.dma_async(14, visa.io_ref(0, m.dc_hidden_out, 4), tok)
    b.dma_wait(14)
    if profile:  # noqa: SIM102 — profile block kept adjacent to smol layout
        # Close last stage into whole-program bucket for a clean halt.
        b.profile_mark(0)
        b.reserve_profile_slots(PROF_SLOTS)
        b.set_profile_io_offset(int(profile_io_offset))
    if trace_cap > 0:
        # Same buffer as the counters, read as spans instead of sums: the
        # header's top offset bit says which. See ProgramBuilder.reserve_trace.
        b.reserve_trace(int(trace_off), int(trace_cap))
    b.require_caps(visa.CAP_DMA_ASYNC | visa.CAP_HVX | visa.CAP_HMX)
    b.halt()
    return b.finish()


# ---------------------------------------------------------------------------
# Host IO + embed (token ids always from DSP lm_head; no host argmax)
# ---------------------------------------------------------------------------


def embed_ids(
    pkg: SafeTensorsRepo,
    cfg: Qwen3Config,
    ids: Sequence[int],
    vision_tokens: np.ndarray | None = None,
    image_token_id: int | None = None,
) -> np.ndarray:
    """ids → f16 residual [T, H_pad] from tied I8 embed.

    ``<image>`` slots (``image_token_id``, default 124907) are replaced in
    order from ``vision_tokens`` ``[Tv, H]``.
    """
    raw = pkg._raw_array("model.embed_tokens.weight")  # [V, H]
    sc_raw = pkg._raw_array("model.embed_tokens.weight.scale")
    scale = np.asarray(sc_raw, dtype=np.float32).reshape(-1)
    if raw.dtype == np.int8:
        codes = raw.astype(np.float32)
    elif raw.dtype == np.uint8:
        codes = raw.astype(np.float32) - 128.0
    else:
        raise TypeError(f"embed dtype {raw.dtype}")
    Hp = cfg.hidden_pad
    Hn = cfg.hidden
    img_id = int(image_token_id) if image_token_id is not None else 124907
    vi = 0
    out = np.zeros((len(ids), Hp), dtype=np.float32)
    for ti, tid in enumerate(ids):
        tid = int(tid)
        if vision_tokens is not None and tid == img_id:
            if vi >= vision_tokens.shape[0]:
                raise ValueError("more <image> tokens than vision features")
            row = np.asarray(vision_tokens[vi], dtype=np.float32).reshape(-1)
            out[ti, : min(Hn, row.size)] = row[:Hn]
            vi += 1
            continue
        if tid < 0 or tid >= cfg.vocab:
            raise ValueError(f"token {tid} OOB")
        out[ti, :Hn] = codes[tid, :Hn] * float(scale[tid])
    if vision_tokens is not None and vi != vision_tokens.shape[0]:
        raise ValueError(
            f"vision features {vision_tokens.shape[0]} but filled {vi} <image> slots"
        )
    return f32_to_f16_bits(out)


def pack_prefill_io(
    pkg: SafeTensorsRepo, m: Layout, resid_f16: np.ndarray, *, base_pos: int = 0
) -> bytes:
    """Pack one prefill-chunk IO window (real length, absolute RoPE).

    ``resid_f16`` is ``[C, H_pad]`` for **this chunk only**. ``base_pos`` is the
    absolute sequence start so RoPE angles are for positions
    ``[base_pos, base_pos+C)`` (required for multi-chunk prefill).
    """
    cfg = m.cfg
    C = int(resid_f16.shape[0])
    if base_pos < 0:
        raise ValueError(f"base_pos must be >= 0, got {base_pos}")
    Hp, hdp = cfg.hidden_pad, cfg.head_dim_pad
    total = m.pf_in + m.pf_out
    io = bytearray(total)
    raw = np.asarray(resid_f16, dtype=np.uint16).reshape(-1)
    if raw.size * 2 != m.pf_resid:
        raise ValueError(f"resid size {raw.size * 2} != pf_resid {m.pf_resid}")
    io[0 : m.pf_resid] = raw.tobytes()
    # Absolute RoPE: build [0, base_pos+C) then slice the chunk window.
    rope_full = fill_rope_table(
        base_pos + C, hdp, cfg.rope_theta, logical_head_dim=cfg.head_dim
    )
    rope_chunk = rope_full[base_pos : base_pos + C]
    io[m.pf_resid : m.pf_resid + m.pf_rope] = rope_chunk.tobytes()
    off = m.pf_resid + m.pf_rope
    hdp = cfg.head_dim_pad
    for l in range(m.layers):  # noqa: E741
        p = f"model.layers.{l}."
        for name in ("operator_norm.weight", "ffn_norm.weight"):
            g = rms_gamma_pad(_gamma_f32(pkg, p + name), cfg.hidden, Hp)
            io[off : off + Hp * 2] = f32_to_f16_bits(g).tobytes()
            off += Hp * 2
        # q/k layernorm only on attention layers; zeros on conv layers.
        if cfg.is_attention(l):
            for name in (
                "self_attn.q_layernorm.weight",
                "self_attn.k_layernorm.weight",
            ):
                g = pad_vec(_gamma_f32(pkg, p + name), hdp, fill=0.0)
                io[off : off + hdp * 2] = f32_to_f16_bits(g).tobytes()
                off += hdp * 2
        else:
            io[off : off + 2 * hdp * 2] = b"\x00" * (2 * hdp * 2)
            off += 2 * hdp * 2
    g = rms_gamma_pad(_gamma_f32(pkg, "model.embedding_norm.weight"), cfg.hidden, Hp)
    io[off : off + Hp * 2] = f32_to_f16_bits(g).tobytes()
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
    # Stop before conv rings so a decode page_write cannot wipe history (8B).
    total = m.dc_conv_hist
    io = bytearray(total)
    row = np.asarray(resid_row_f16, dtype=np.uint16).reshape(-1)
    if row.size * 2 != m.dc_hidden:
        raise ValueError(f"decode resid {row.size * 2} != {m.dc_hidden}")
    io[0 : m.dc_hidden] = row.tobytes()
    struct.pack_into("<I", io, m.dc_pos, pos)
    # Only need rope at `pos`; still build table 0..pos for correct angles.
    rope = fill_rope_table(pos + 1, hdp, cfg.rope_theta, logical_head_dim=cfg.head_dim)
    io[m.dc_rope : m.dc_rope + hdp * 2] = rope[pos].tobytes()
    if norms_f16 is None:
        norms_f16 = pack_norm_gammas_f16(pkg, m)
    if len(norms_f16) != m.dc_norms_bytes:
        raise ValueError(f"norms blob {len(norms_f16)} != layout {m.dc_norms_bytes}")
    io[m.dc_norms : m.dc_norms + m.dc_norms_bytes] = norms_f16
    return bytes(io)


def _gamma_f32(pkg: SafeTensorsRepo, name: str) -> np.ndarray:
    """Load RMSNorm γ as f32 (repo stores F16)."""
    if pkg.has(name):
        try:
            return pkg.fp16(name).astype(np.float32).reshape(-1)
        except TypeError:
            return np.asarray(pkg.f32(name), dtype=np.float32).reshape(-1)
    raise KeyError(name)


def pack_norm_gammas_f16(pkg: SafeTensorsRepo, m: Layout) -> bytes:
    """Pack input/post/q/k/final RMSNorm γ as f16 (cached across decode steps)."""
    cfg = m.cfg
    Hp = cfg.hidden_pad
    hdp = cfg.head_dim_pad
    parts: list[bytes] = []
    for l in range(m.layers):  # noqa: E741
        p = f"model.layers.{l}."
        for name in ("operator_norm.weight", "ffn_norm.weight"):
            g = rms_gamma_pad(_gamma_f32(pkg, p + name), cfg.hidden, Hp)
            parts.append(f32_to_f16_bits(g).tobytes())
        if cfg.is_attention(l):
            for name in (
                "self_attn.q_layernorm.weight",
                "self_attn.k_layernorm.weight",
            ):
                g = pad_vec(_gamma_f32(pkg, p + name), hdp, fill=0.0)
                parts.append(f32_to_f16_bits(g).tobytes())
        else:
            parts.append(b"\x00" * (hdp * 2))
            parts.append(b"\x00" * (hdp * 2))
    g = rms_gamma_pad(_gamma_f32(pkg, "model.embedding_norm.weight"), cfg.hidden, Hp)
    parts.append(f32_to_f16_bits(g).tobytes())
    return b"".join(parts)


# ---------------------------------------------------------------------------
# Session: ResourceSession + VISA text model
# ---------------------------------------------------------------------------


def _metrics_from_clocks(
    tokens: Sequence[int],
    *,
    prompt_tokens: int,
    ttft_ms: float,
    prefill_ms: float,
    decode_ms: float,
    decode_steps: int,
    mode: str,
    prefill_chunks: int = 1,
    prefill_chunk_sz: int = 0,
) -> dict[str, Any]:
    """Official generate metrics. Clocks are AP-side generate time only.

    Init (load, register, embed upload, IO page_write) is not included.
    TPOT = decode_ms / decode_steps; TPS = 1000 / TPOT.
    """
    toks = list(tokens)
    tpot = (float(decode_ms) / float(decode_steps)) if decode_steps > 0 else float("nan")
    tps = (1000.0 / tpot) if decode_steps > 0 and tpot > 0 else float("nan")
    pf_tps = (1000.0 * prompt_tokens / prefill_ms) if prefill_ms > 0 else 0.0
    return {
        "tokens": toks,
        "ttft_ms": float(ttft_ms),
        "tpot_ms": float(tpot),
        "tps": float(tps),
        "prefill_ms": float(prefill_ms),
        "prefill_tok_s": float(pf_tps),
        "decode_ms": float(decode_ms),
        "decode_steps": int(decode_steps),
        "prompt_tokens": int(prompt_tokens),
        "new_tokens": len(toks),
        "mode": mode,
        "prefill_chunks": int(prefill_chunks),
        "prefill_chunk_sz": int(prefill_chunk_sz),
    }


class Qwen3VisaModel:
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
        _pages, _lmap = [], self.layout.weights  # keep weights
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
    ) -> None:
        """Register decode + prefill program(s) for prompt length ``C``.

        Prefill is chunked by :func:`resolve_prefill_chunk` (default auto→64).
        Each chunk program uses the **real** length (tail not padded). Decode
        is bound once against full-prompt KV capacity.

        ``prefill_only`` skips the decode registration entirely. Each
        prog_register maps the whole pin-all weight set, so at 36 layers
        (~2.1 GiB) registering both walks past the FastRPC window and the
        second mapping fails with err=1. Dropping decode buys back one full
        pass and is enough to reach a first token.
        """
        # Drop previous prefill chunk progs + decode.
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

        chunk_sz = resolve_prefill_chunk(C)
        chunks = prefill_chunk_plan(C, chunk_sz)
        if not chunks:
            raise ValueError("empty prompt")
        ring_base = getattr(self, "_io_ring_base", None)
        if ring_base is None:
            ring_base = make_layouts(
                self.cfg, self.n_layers, self._max_prompt, self.max_new
            ).dc_conv_hist
            self._io_ring_base = ring_base
        # Decode layout: full prompt + max_new KV capacity.
        lay = make_layouts(
            self.cfg,
            self.n_layers,
            C,
            self.max_new,
            kv_tokens=C + self.max_new,
            io_ring_base=ring_base,
        )
        lay.weights = weight_map
        self._apply_lm_meta(lay)
        self.layout = lay
        self._prompt_len = C
        self._prefill_chunks = chunks
        self._prefill_chunk_sz = chunk_sz

        # IO page must fit the largest single prefill chunk window + decode.
        max_chunk = max(n for _, n in chunks)
        need = max(
            make_layouts(
                self.cfg,
                self.n_layers,
                max_chunk,
                self.max_new,
                kv_tokens=C + self.max_new,
                io_ring_base=ring_base,
            ).pf_token_out
            + 4,
            lay.dc_in + self.cfg.hidden_pad * 2,
        )
        if need > self._profile_io_offset:
            raise RuntimeError(
                f"io need {need} > profile base {self._profile_io_offset}; "
                f"raise max_prompt"
            )

        extras = [self.cache_id]
        # One prefill program per (base_pos, length): base_pos is baked into
        # the binary (KV write offset + cache SDPA). is_last only on final chunk.
        last_base, last_n = chunks[-1]
        for base, n in chunks:
            is_last = base == last_base and n == last_n
            key = (base, n, is_last)
            # Prefill IO window sized to real chunk length; KV capacity full.
            pf_lay = make_layouts(
                self.cfg,
                self.n_layers,
                n,
                self.max_new,
                kv_tokens=C + self.max_new,
                io_ring_base=ring_base,
            )
            pf_lay.weights = weight_map
            self._apply_lm_meta(pf_lay)
            pf = build_prefill_program(pf_lay, n, base_pos=base, run_lm_head=is_last)
            # Prefill and decode share the **same** weight page fds (WH-I4
            # pin-all). Both retain=True so the first run maps once and the
            # second shares via already-mapped (no unmap/re-pin between pf→dc).
            # retain=False on prefill was a smolvlm leftover that forced a
            # full unmap after prefill — pointless and harmful for 2.1 GiB.
            pid = self.sess.prog_register(
                pf, self.io_id, self.weight_ids, extras, retain=True
            )
            self._pf_progs[key] = pid
            # Scratch high-water vs VTCM: the DeepK stream engine and flash
            # SDPA carve their arenas from the tail past scratch_bytes, so a
            # program that nearly fills VTCM builds fine and then fails on
            # device with kErrNotImpl. Report the tail so that shows up here.
            pf_scratch = struct.unpack_from("<11I", pf, 0)[5]
            self._pf_scratch = pf_scratch
            if os.environ.get("REFFT_FRAME_TRACE", "") not in ("", "0"):
                print(
                    f"[qwen3] prefill frame peak stack (base={base} n={n}):", flush=True
                )
                for off, nb, nm in _LAST_PF_PEAK_STACK:
                    print(f"    {off:>9} +{nb:>9}  {nm}", flush=True)
            if is_last:
                # Single-chunk server generate uses this id as the prefill prog.
                self._pf_prog = pid
                self._pf_chunk_layout = pf_lay

        if prefill_only:
            dc = b""
            self._dc_prog = None
        else:
            dc = build_decode_program(
                lay,
                profile=profile_decode,
                profile_io_offset=(self._profile_io_offset if profile_decode else 0),
            )
            # Decode's own scratch high-water, not prefill's. This is what
            # decides how much VTCM tail DeepK gets DURING DECODE, and so how
            # wide its weight descriptors are -- and descriptor width is what
            # DMA bandwidth turns on (64 KiB 26 GB/s, 1 MiB 51, 4 MiB 54). Only
            # pf_scratch was ever reported, so the decode number was invisible.
            self._dc_scratch = struct.unpack_from("<11I", dc, 0)[5]
            self._dc_prog = self.sess.prog_register(
                dc, self.io_id, self.weight_ids, extras, retain=True
            )
        self._pf_C = C
        self._dc_profiled = profile_decode
        n_pf = len(self._pf_progs)
        print(
            f"[qwen3] registered prefill_chunks={len(chunks)} "
            f"progs={n_pf} decode={len(dc)}B"
            f"{' (prefill_only)' if prefill_only else ''} "
            f"C={C} chunk={chunk_sz} layers={lay.layers} "
            f"H={lay.hidden} hd={lay.head_dim} "
            f"pf_scratch={getattr(self, '_pf_scratch', 0)}B "
            f"(tail={(8 << 20) - getattr(self, '_pf_scratch', 0)}B) "
            f"dc_scratch={getattr(self, '_dc_scratch', 0)}B "
            f"(tail={(8 << 20) - getattr(self, '_dc_scratch', 0)}B)"
            f"{' profile=on' if profile_decode else ''}",
            flush=True,
        )

    def profile_decode_step(
        self, pos: int, token_id: int, norms_blob: bytes
    ) -> dict[str, Any]:
        """Run one profiled decode step; return DSP region us/tok totals.

        Program must already be bound with ``profile_decode=True``. Counters
        aggregate all layers in that single token's forward. Next token is
        always the DSP lm_head u32 (no host argmax).
        """
        if not getattr(self, "_dc_profiled", False):
            raise RuntimeError("bind_programs(..., profile_decode=True) first")
        # Zero profile slots so this step is clean.
        z = b"\x00" * (PROF_SLOTS * visa.PROFILE_BYTES)
        self.sess.page_write(self.io_id, self._profile_io_offset, z)
        row = embed_ids(self.pkg, self.cfg, [token_id])
        dio = pack_decode_io(
            self.pkg, self.layout, row.reshape(-1), pos, norms_f16=norms_blob
        )
        self.sess.page_write(self.io_id, 0, dio[: self.layout.dc_conv_hist])
        t0 = time.time()
        self.sess.prog_run(self._dc_prog)
        wall_s = time.time() - t0
        prof_raw = self.sess.page_read(
            self.io_id, self._profile_io_offset, PROF_SLOTS * visa.PROFILE_BYTES
        )
        counters = visa.parse_profile(prof_raw, 0, PROF_SLOTS)
        rows = []
        total_cyc = sum(c.cycles for c in counters)
        for c in counters:
            rows.append(
                {
                    "region": c.region,
                    "name": PROF_NAMES.get(c.region, str(c.region)),
                    "count": c.count,
                    "cycles": c.cycles,
                    # PCYCLES, not time: the profiling clock is the pcycle counter
                    # (see PCyclesNow). Absolute wall time comes from the AP clock
                    # around the call; these answer where the cycles go.
                    "mcyc": c.cycles / 1e6,
                    "pct": (100.0 * c.cycles / total_cyc) if total_cyc else 0.0,
                }
            )
        raw = self.sess.page_read(self.io_id, self.layout.dc_hidden_out, 4)
        tok = int(struct.unpack_from("<I", raw, 0)[0])
        return {
            "next_token": tok,
            "wall_ms": wall_s * 1000.0,
            "dsp_total_mcyc": total_cyc / 1e6,
            # Effective core clock, measured not assumed: the qtimer is fixed
            # at 19.2 MHz, every other slot is pcycles, so the ratio is the
            # frequency this run actually ran at.
            "qtimer_ticks": next(
                (c.cycles for c in counters if c.region == PROF_QTIMER_TICKS), 0
            ),
            "regions": rows,
        }

    def trace_run(
        self, prompt_ids: Sequence[int], *, kind: str = "prefill", cap: int = 4096
    ) -> dict[str, Any]:
        """Run once in TRACE mode and return the REAL per-op spans.

        Not a model and not an aggregate: the engine timestamps every opcode
        with the qtimer as it issues and retires it, tagged with the lane that
        ran it -- HVX worker 0..3, the serial HMX unit, or the DMA handle. That
        is the only view in this codebase where an idle lane is a fact rather
        than an inference.

        The stage is 4096 events on the DSP, so a long program truncates rather
        than growing unboundedly; the caller gets what fit and the count says
        whether it was everything.
        """
        C = len(prompt_ids)
        if C <= 0:
            raise ValueError("trace_run: empty prompt")
        if not self._weight_map:
            raise RuntimeError("trace_run: model not loaded")
        # No bind_programs here: create_model already registered the shipping
        # pair, and registering the weight pages a second time walks into the
        # DSP's ~1 GB resident mmap cap (err=26).
        lay = make_layouts(
            self.cfg, self.n_layers, C, self.max_new, kv_tokens=C + self.max_new
        )
        lay.weights = self._weight_map
        self._apply_lm_meta(lay)
        off = self._profile_io_offset
        zeros = b"\x00" * (int(cap) * visa.TRACE_BYTES)
        if kind == "decode":
            # A decode step needs the shipping pair bound: the prefill program
            # to warm the cache, and the layout that pair was built against.
            # create_model maps the weights but binds nothing.
            if self._pf_prog is None:
                self.bind_programs(C, self._weight_map)
            # Then give the untraced decode program's mapping back before
            # registering the traced one. Three programs' weight pages exceed
            # the DSP's ~1 GB resident mmap cap and RegisterProgram returns
            # err=26 -- which is what the first attempt at this hit.
            if self._dc_prog is not None:
                try:
                    self.sess.prog_drop(self._dc_prog)
                except Exception:
                    pass
                self._dc_prog = None
        if kind == "prefill":
            img = build_prefill_program(
                lay, C, base_pos=0, run_lm_head=True, trace_off=off, trace_cap=int(cap)
            )
        else:
            # A decode step reads a WARM cache and a decode-shaped io. Feeding
            # it the prefill io over a zeroed cache is not a smaller version of
            # the same thing -- it faults, because kv_len and the position come
            # out of bytes nobody wrote. So prefill first, untraced, exactly as
            # a real step is preceded by one.
            lay = self.layout
            img = build_decode_program(
                lay, kv_tile=KV_TILE, trace_off=off, trace_cap=int(cap)
            )
        pid = self.sess.prog_register(
            img, self.io_id, self.weight_ids, [self.cache_id], retain=True
        )
        try:
            if kind == "prefill":
                resid = embed_ids(self.pkg, self.cfg, list(prompt_ids))
                io = pack_prefill_io(self.pkg, lay, resid, base_pos=0)
                self.sess.page_write(self.io_id, 0, io)
                self.sess.page_zero(self.cache_id)
            else:
                print("[trace_run] decode: warming the cache", flush=True)
                self.sess.page_zero(self.cache_id)
                # The bound prefill program has ONE chunk length baked in, so
                # the warm-up must use exactly that many tokens -- feeding it
                # the caller's prompt length fails the resid size check.
                pf_lay0 = getattr(self, "_pf_chunk_layout", lay)
                # Derive the count from the LAYOUT, not from a cached C: the
                # bound program's resid size is the thing that has to match,
                # and _pf_C has been seen to disagree with it.
                pc = int(pf_lay0.pf_resid) // (int(self.cfg.hidden_pad) * 2)
                warm = (list(prompt_ids) * ((pc // max(1, C)) + 1))[:pc]
                resid = embed_ids(self.pkg, self.cfg, warm)
                pio = pack_prefill_io(self.pkg, pf_lay0, resid, base_pos=0)
                self.sess.page_write(self.io_id, 0, pio)
                # The single-chunk handle, which is what a C<=max_prompt
                # model binds; generate() takes the same branch.
                print(
                    f"[trace_run]   warm prefill pc={pc} "
                    f"resid={resid.size * 2}B pf_prog={self._pf_prog}",
                    flush=True,
                )
                self.sess.prog_run(self._pf_prog)
                tok_raw = self.sess.page_read(self.io_id, pf_lay0.pf_token_out, 4)
                tok = int(struct.unpack_from("<I", tok_raw, 0)[0])
                norms = pack_norm_gammas_f16(self.pkg, lay)
                row = embed_ids(self.pkg, self.cfg, [tok])
                dio = pack_decode_io(
                    self.pkg, lay, row.reshape(-1), pc, norms_f16=norms
                )
                print(
                    f"[trace_run]   first_token={tok} dio={len(dio)}B "
                    f"dc_in={lay.dc_in} traced_prog={pid}",
                    flush=True,
                )
                self.sess.page_write(self.io_id, 0, dio[: lay.dc_conv_hist])
            self.sess.page_write(self.io_id, off, zeros)
            print(
                f"[trace_run] running traced {kind} prog={pid} "
                f"trace_off={off} cap={cap}",
                flush=True,
            )
            t0 = time.time()
            self.sess.prog_run(pid)
            wall_ms = (time.time() - t0) * 1000.0
            print(f"[trace_run] traced {kind} returned in {wall_ms:.1f} ms", flush=True)
            raw = self.sess.page_read(self.io_id, off, int(cap) * visa.TRACE_BYTES)
        finally:
            self.sess.prog_drop(pid)
        # The sink is partitioned (leader in front, one slice per worker), so
        # a gap of zeros in the middle is normal and must not end the scan.
        ev = []
        for i in range(int(cap)):
            lane, label, dur, start = struct.unpack_from(
                visa.TRACE_FORMAT, raw, i * visa.TRACE_BYTES
            )
            if (lane, label, dur, start) != (0, 0, 0, 0):
                ev.append({"lane": lane, "label": label, "dur": dur, "start": start})
        # Rebase timestamps to the first EVENT, not to the first record.
        #
        # Reserved lanes (>= 0xFF00) do not carry timestamps: the config lane
        # keeps a VALUE in `start`, the drop verdict keeps a literal 1, and the
        # arming marker keeps a qtimer read. Including them in the baseline
        # made the verdict's 1 the minimum, so every config value came back
        # exactly one low -- descriptor sizes as 2^k-1, `strips 1` as `strips
        # 0`. That cost several device runs and nearly became a conclusion
        # about slot depth; the sentinels are what caught it.
        real = [e for e in ev if e["lane"] < 0xFF00]
        t0 = min((e["start"] for e in real), default=0)
        for e in real:
            e["start"] -= t0
        return {
            "kind": kind,
            "C": C,
            "wall_ms": wall_ms,
            "cap": int(cap),
            "truncated": len(ev) >= int(cap),
            "events": ev,
        }

    def profile_prefill(self, prompt_ids: Sequence[int]) -> dict[str, Any]:
        """One-shot **profiled** single-chunk prefill; return per-stage DSP ms.

        Builds a dedicated profiled prefill program (does not replace production
        progs permanently — drops the temporary after read). Use to locate
        prefill bottlenecks; region names match :data:`PROF_NAMES`.
        """
        C = len(prompt_ids)
        if C <= 0:
            raise ValueError("profile_prefill: empty prompt")
        if C > self._max_prompt:
            raise ValueError(f"profile_prefill: C={C} > max_prompt={self._max_prompt}")
        # Ensure layout/weights exist (decode bind also fine).
        if not self._weight_map:
            raise RuntimeError("profile_prefill: model not loaded")
        self.bind_programs(C, self._weight_map)
        pf_lay = make_layouts(
            self.cfg,
            self.n_layers,
            C,
            self.max_new,
            kv_tokens=C + self.max_new,
            io_ring_base=getattr(self, "_io_ring_base", None),
        )
        pf_lay.weights = self._weight_map
        self._apply_lm_meta(pf_lay)
        pf_img = build_prefill_program(
            pf_lay,
            C,
            base_pos=0,
            run_lm_head=True,
            profile=True,
            profile_io_offset=self._profile_io_offset,
        )
        # Same extras as bind_programs: KV cache is extra IO page.
        extras = [self.cache_id]
        pid = self.sess.prog_register(
            pf_img, self.io_id, self.weight_ids, extras, retain=True
        )
        try:
            resid = embed_ids(self.pkg, self.cfg, list(prompt_ids))
            io = pack_prefill_io(self.pkg, pf_lay, resid, base_pos=0)
            z = b"\x00" * (PROF_SLOTS * visa.PROFILE_BYTES)
            self.sess.page_write(self.io_id, 0, io)
            self.sess.page_write(self.io_id, self._profile_io_offset, z)
            self.sess.page_zero(self.cache_id)
            t0 = time.time()
            self.sess.prog_run(pid)
            wall_s = time.time() - t0
            prof_raw = self.sess.page_read(
                self.io_id, self._profile_io_offset, PROF_SLOTS * visa.PROFILE_BYTES
            )
            counters = visa.parse_profile(prof_raw, 0, PROF_SLOTS)
            rows = []
            # Everything is PCYCLES. The engine's own DeepK split arrives via
            # AddProfileSample instead of a mark, but in the same unit; it
            # OVERLAPS the surrounding marks (measured inside one opcode) so it
            # stays out of the total.
            total_cyc = sum(
                c.cycles for c in counters if c.region not in PROF_ENGINE_REGIONS
            )
            for c in counters:
                is_engine = c.region in PROF_ENGINE_REGIONS
                rows.append(
                    {
                        "region": c.region,
                        "name": PROF_NAMES.get(c.region, str(c.region)),
                        "count": c.count,
                        "cycles": c.cycles,
                        "mcyc": c.cycles / 1e6,
                        "pct": 0.0
                        if is_engine
                        else ((100.0 * c.cycles / total_cyc) if total_cyc else 0.0),
                    }
                )
            raw = self.sess.page_read(self.io_id, pf_lay.pf_token_out, 4)
            tok = int(struct.unpack_from("<I", raw, 0)[0])
            wall_ms = wall_s * 1000.0
            return {
                "C": C,
                "first_token": tok,
                "wall_ms": wall_ms,
                "dsp_total_mcyc": total_cyc / 1e6,
                # From the AP clock, not from cycles: pcycles is DVFS-sensitive
                # so it cannot be turned back into a rate.
                "prefill_tok_s": (1000.0 * C / wall_ms) if wall_ms > 0 else 0.0,
                "regions": rows,
            }
        finally:
            try:
                self.sess.prog_drop(int(pid))
            except Exception:
                pass

    def _ensure_embed_page(self) -> int:
        """Upload f16[V][H_pad] embed table once (smolvlm ``_ensure_embed_page``).

        Used by ``sess.generate`` and multi-chunk host decode. Stream dequant
        so host peak stays low. Shared weight pin-all + this page must stay
        under the FastRPC 4 GiB window (~2.1 GiB WH + ~0.74 GiB embed).
        """
        eid = getattr(self, "_embed_page_id", None)
        if eid is not None:
            return int(eid)
        raw = self.pkg._raw_array("model.embed_tokens.weight")  # [V, H]
        sc = np.asarray(
            self.pkg._raw_array("model.embed_tokens.weight.scale"), dtype=np.float32
        ).reshape(-1)
        if raw.dtype == np.int8:
            codes_f = raw.astype(np.float32)
        elif raw.dtype == np.uint8:
            codes_f = raw.astype(np.float32) - 128.0
        else:
            raise TypeError(f"embed dtype {raw.dtype}")
        V, Hn = int(raw.shape[0]), int(raw.shape[1])
        Hp = self.cfg.hidden_pad
        if V != self.cfg.vocab:
            raise ValueError(f"embed vocab {V} != cfg {self.cfg.vocab}")
        take = min(Hn, Hp)
        total = V * Hp * 2
        # PageRole.HOST: the server reads a row per decode token from the AP
        # and the DSP never sees this table, so it must not take DSP VA. As a
        # WEIGHT page its 778 MiB sat on top of a ~2.1 GiB pin-all weight set
        # that already fails to map its fourth page -- which is why the decode
        # loop had to run from the client instead of the server.
        pid = self.sess.alloc_page(PageRole.HOST, Access.READ_ONLY, total)
        chunk = 2048
        for lo in range(0, V, chunk):
            hi = min(V, lo + chunk)
            rows = codes_f[lo:hi, :take] * sc[lo:hi, None]
            if take < Hp:
                pad = np.zeros((hi - lo, Hp), dtype=np.float32)
                pad[:, :take] = rows
                rows = pad
            blob = f32_to_f16_bits(rows).tobytes()
            self.sess.page_write(pid, lo * Hp * 2, blob)
        self.sess.page_map(pid)
        self._embed_page_id = pid
        print(
            f"[qwen3] embed table page={pid} "
            f"{total / 1e6:.1f} MB f16[{V},{Hp}] (streamed)",
            flush=True,
        )
        return pid

    def generate(
        self,
        input_ids: Sequence[int],
        max_new_tokens: int | None = None,
        image_path: str | None = None,
        vision_tokens: np.ndarray | None = None,
        prefill_only: bool = False,
    ) -> dict[str, Any]:
        """Prefill + decode. Returns ``sess.generate`` metrics plus tokens.

        Return keys: ``tokens``, ``ttft_ms``, ``tpot_ms``, ``tps``,
        ``prefill_ms``, ``decode_ms``, ``decode_steps``. Those clocks are
        generate-time only — load / register / embed upload / IO staging
        are not included.

        ``vision_tokens`` ``[Tv, H]`` replace ``<image>`` slots in ``input_ids``.
        ``image_path`` is accepted only so callers can pass a path; encoding
        happens on the host (see ``vision_encoder.encode_tile``).
        """
        max_new = max_new_tokens or self.max_new
        ids = list(input_ids)
        if image_path and vision_tokens is None:
            raise ValueError(
                "pass vision_tokens from vision_encoder.encode_tile; "
                "DSP ViT is not in this pack (SigLIP2 hd=72)"
            )

        C = len(ids)
        if C > self._max_prompt:
            raise ValueError(f"prompt {C} > max_prompt {self._max_prompt}")
        # Bind profiled decode when requested (env or prior create_model flag).
        # Avoid post-generate rebind — FastRPC pin-all remaps often fail err=26.
        profile_dc = bool(getattr(self, "_want_profile_decode", False))
        if not profile_dc:
            env = os.environ.get("REFFT_PROFILE_DECODE", "").strip().lower()
            profile_dc = env not in ("", "0", "false", "off", "no")
        self.bind_programs(
            C, self._weight_map, profile_decode=profile_dc, prefill_only=prefill_only
        )
        # Intentionally no _ensure_embed_page(): host embeds each decode token.
        chunk_sz = int(
            getattr(self, "_prefill_chunk_sz", 0) or resolve_prefill_chunk(C)
        )
        chunks = list(
            getattr(self, "_prefill_chunks", None) or prefill_chunk_plan(C, chunk_sz)
        )

        t0 = time.time()
        resid = embed_ids(self.pkg, self.cfg, ids, vision_tokens=vision_tokens)
        norms_blob = pack_norm_gammas_f16(self.pkg, self.layout)
        self.sess.page_zero(self.cache_id)
        ring_n = int(self.layout.n_conv) * int(self.layout.conv_ring_bytes)
        if ring_n:
            self.sess.page_write(
                self.io_id, self.layout.dc_conv_hist, b"\x00" * ring_n
            )
        t_setup = time.time() - t0
        print(
            f"[qwen3] generate setup {t_setup * 1000:.0f} ms  "
            f"C={C} chunk={chunk_sz} chunks={[(b, n) for b, n in chunks]} "
            f"max_new={max_new} dsp_lmhead=on host_embed=1",
            flush=True,
        )

        # ---- Server-scheduled generate ----
        # Official TTFT / TPS come from this RPC's AP steady_clock.
        # create_model, pack, prog_register, embed-table upload, and the
        # prefill IO page_write are all init and must stay outside that clock.
        # decode_prog is required (cmd 50 rejects 0 without consuming the
        # norms payload — leftover bytes then look like a bad frame).
        if (
            not prefill_only
            and len(chunks) == 1
            and self._pf_prog is not None
            and self._dc_prog is not None
        ):
            base, n = chunks[0]
            pf_lay = getattr(self, "_pf_chunk_layout", self.layout)
            io = pack_prefill_io(self.pkg, pf_lay, resid, base_pos=base)
            self.sess.page_write(self.io_id, 0, io)
            hdp = self.cfg.head_dim_pad
            r = self.sess.generate(
                int(self._pf_prog),
                int(self._dc_prog or 0),
                int(self.io_id),
                max_new=int(max_new),
                eos_id=int(self.cfg.eos_token_id),
                prompt_len=int(C),
                pf_token_off=int(pf_lay.pf_token_out),
                # The decode program DMAs its argmax token u32 here
                # (build_decode_program's dma_async 14).
                dc_token_off=int(self.layout.dc_hidden_out),
                dc_pos_off=int(self.layout.dc_pos),
                dc_hidden_bytes=int(self.cfg.hidden_pad) * 2,
                dc_rope_off=int(self.layout.dc_rope),
                # max_new == 1 never enters the server's decode loop, so the
                # embed page it would read is not needed. Anything else has to
                # supply one.
                embed_page=int(self._ensure_embed_page()) if max_new > 1 else 0,
                hidden_pad=int(self.cfg.hidden_pad),
                head_dim_pad=int(hdp),
                rope_theta=float(self.cfg.rope_theta),
                logical_head_dim=int(self.cfg.head_dim),
                dc_norms_off=int(self.layout.dc_norms),
                norms_bytes=norms_blob,
            )
            gen = list(r["tokens"])
            # THE SAME CROSS-CHECK THE HOST-DECODE PATH HAS, on this path too.
            # It only ever ran in the Python loop, so a server-scheduled run --
            # which is every real run -- could not tell "the token buffer was
            # never written" from "the hidden state is degenerate". Both show
            # up as token 0.
            #
            # REQUIRES REFFT_QWEN3_DUMP_LAST_NORM=1 as well: the final-norm row
            # only reaches pf_in when the prefill program was built with that
            # dump. Without it this reads an untouched buffer and reports
            # h_norm=0 for a perfectly healthy run, which is worse than not
            # reporting at all.
            if os.environ.get("REFFT_HOST_ARGMAX_CHECK", "0").strip() not in (
                "",
                "0",
                "false",
                "False",
                "no",
            ):
                try:
                    import numpy as _np

                    if os.environ.get("REFFT_QWEN3_DUMP_LAST_NORM", "") in ("", "0"):
                        raise RuntimeError("needs REFFT_QWEN3_DUMP_LAST_NORM=1 as well")
                    Hn = int(self.cfg.hidden_pad)
                    raw_h = self.sess.page_read(self.io_id, pf_lay.pf_in, Hn * 2)
                    h_f = _np.frombuffer(raw_h, dtype=_np.float16).astype(_np.float32)
                    codes = self.pkg.int8("model.embed_tokens.weight")
                    sc = self.pkg.fp16("model.embed_tokens.weight.scale").astype(
                        _np.float32
                    )
                    take = min(int(codes.shape[1]), Hn)
                    W = codes[:, :take].astype(_np.float32) * sc[:, None]
                    if take < Hn:
                        Wp = _np.zeros((W.shape[0], Hn), dtype=_np.float32)
                        Wp[:, :take] = W
                        W = Wp
                    host_tok = int(_np.argmax(W @ h_f[:Hn]))
                    nz = int(_np.count_nonzero(h_f[:Hn]))
                    print(
                        f"[qwen3] host_argmax_check dsp_tok="
                        f"{gen[0] if gen else -1} host_tok={host_tok} "
                        f"h_norm={float(_np.linalg.norm(h_f)):.4f} "
                        f"h_nonzero={nz}/{Hn}",
                        flush=True,
                    )
                except Exception as exc:  # noqa: BLE001
                    print(f"[qwen3] host_argmax_check failed: {exc}", flush=True)
            out = _metrics_from_clocks(
                gen,
                prompt_tokens=C,
                ttft_ms=float(r["ttft_ms"]),
                prefill_ms=float(r["prefill_ms"]),
                decode_ms=float(r["decode_ms"]),
                decode_steps=int(r["decode_steps"]),
                mode="generate",
                prefill_chunk_sz=chunk_sz,
            )
            self.last_timing = out
            print(
                f"[qwen3] generate: first_token={gen[0] if gen else -1}"
                f"  TTFT={out['ttft_ms']:.1f} ms  TPOT={out['tpot_ms']:.1f} ms"
                f"  TPS={out['tps']:.2f}  prefill={out['prefill_ms']:.1f} ms"
                f"  decode={out['decode_ms']:.1f} ms/{out['decode_steps']} steps"
                f"  (AP steady_clock; init excluded)",
                flush=True,
            )
            return out

        # Fallback (multi-chunk): time only prog_run. page_write is init.
        # ---- Prefill (one or more chunks) ----
        prefill_ms = 0.0
        last_pf_lay = None
        for base, n in chunks:
            is_last = (base, n) == chunks[-1]
            if len(chunks) == 1:
                pid = self._pf_prog
                pf_lay = getattr(self, "_pf_chunk_layout", self.layout)
                chunk_resid = resid
            else:
                key = (base, n, is_last)
                pid = self._pf_progs[key]
                pf_lay = make_layouts(
                    self.cfg,
                    self.n_layers,
                    n,
                    self.max_new,
                    kv_tokens=C + self.max_new,
                    io_ring_base=getattr(self, "_io_ring_base", None),
                )
                pf_lay.weights = self._weight_map
                self._apply_lm_meta(pf_lay)
                chunk_resid = resid[base : base + n]
            io = pack_prefill_io(self.pkg, pf_lay, chunk_resid, base_pos=base)
            self.sess.page_write(self.io_id, 0, io)
            t_c0 = time.time()
            self.sess.prog_run(pid)
            prefill_ms += (time.time() - t_c0) * 1000.0
            last_pf_lay = pf_lay
            if len(chunks) > 1:
                print(
                    f"[qwen3] prefill chunk base={base} n={n} "
                    f"{'lm_head' if is_last else 'no_lm'} "
                    f"{(time.time() - t_c0) * 1000:.1f} ms",
                    flush=True,
                )
        assert last_pf_lay is not None
        tok_raw = self.sess.page_read(self.io_id, last_pf_lay.pf_token_out, 4)
        first = int(struct.unpack_from("<I", tok_raw, 0)[0])
        # Host f32 argmax cross-check on dumped final RMSNorm row (pf_in).
        if os.environ.get("REFFT_HOST_ARGMAX_CHECK", "0").strip() not in (
            "",
            "0",
            "false",
            "False",
            "no",
        ):
            try:
                import numpy as _np

                Hn = int(self.cfg.hidden_pad)
                raw_h = self.sess.page_read(self.io_id, last_pf_lay.pf_in, Hn * 2)
                _np.frombuffer(raw_h, dtype=_np.uint16).astype(_np.uint32)
                # IEEE f16 bits → f32 via numpy float16
                h_f = _np.frombuffer(raw_h, dtype=_np.float16).astype(_np.float32)
                codes = self.pkg.int8("model.embed_tokens.weight")
                sc = self.pkg.fp16("model.embed_tokens.weight.scale").astype(
                    _np.float32
                )
                take = min(int(codes.shape[1]), Hn)
                W = codes[:, :take].astype(_np.float32) * sc[:, None]
                if take < Hn:
                    # pad columns zero — match DSP hidden_pad layout
                    Wp = _np.zeros((W.shape[0], Hn), dtype=_np.float32)
                    Wp[:, :take] = W
                    W = Wp
                host_tok = int(_np.argmax(W @ h_f[:Hn]))
                print(
                    f"[qwen3] host_argmax_check dsp_tok={first} "
                    f"host_tok={host_tok} match={first == host_tok} "
                    f"h_norm={float(_np.linalg.norm(h_f)):.3f}",
                    flush=True,
                )
            except Exception as exc:
                print(f"[qwen3] host_argmax_check failed: {exc}", flush=True)
        # Official TTFT is DSP prefill only (same clock as generate.prefill_ms).
        ttft_ms = float(prefill_ms)
        generated = [first]
        decode_ms = 0.0
        n_dec = 0
        token = first
        if prefill_only:
            out = _metrics_from_clocks(
                generated,
                prompt_tokens=C,
                ttft_ms=ttft_ms,
                prefill_ms=prefill_ms,
                decode_ms=0.0,
                decode_steps=0,
                mode="generate",
                prefill_chunks=len(chunks),
                prefill_chunk_sz=chunk_sz,
            )
            self.last_timing = out
            print(
                f"[qwen3] prefill_only: first_token={first}  "
                f"TTFT={out['ttft_ms']:.1f} ms  prefill={out['prefill_ms']:.1f} ms  "
                f"prefill_tok/s={out['prefill_tok_s']:.1f}",
                flush=True,
            )
            return out

        # ---- Host-embed decode loop (no DSP embed page) ----
        for step in range(max_new - 1):
            if token == self.cfg.eos_token_id:
                break
            pos = C + step
            row = embed_ids(self.pkg, self.cfg, [token]).reshape(-1)
            dio = pack_decode_io(self.pkg, self.layout, row, pos, norms_f16=norms_blob)
            # Write only decode-input payload (resid|pos|rope|γ ≈ dc_in). Never
            # pad/write the whole IO page (was 16 MiB/step) — same as profile path.
            self.sess.page_write(self.io_id, 0, dio[: self.layout.dc_conv_hist])
            t_d0 = time.time()
            self.sess.prog_run(self._dc_prog)
            decode_ms += (time.time() - t_d0) * 1000.0
            tb = self.sess.page_read(self.io_id, self.layout.dc_hidden_out, 4)
            token = int(struct.unpack_from("<I", tb, 0)[0])
            generated.append(token)
            n_dec += 1
        out = _metrics_from_clocks(
            generated,
            prompt_tokens=C,
            ttft_ms=ttft_ms,
            prefill_ms=prefill_ms,
            decode_ms=decode_ms,
            decode_steps=n_dec,
            mode="generate",
            prefill_chunks=len(chunks),
            prefill_chunk_sz=chunk_sz,
        )
        self.last_timing = out
        print(
            f"[qwen3] generate: first_token={generated[0] if generated else -1}"
            f"  TTFT={out['ttft_ms']:.1f} ms  TPOT={out['tpot_ms']:.1f} ms"
            f"  TPS={out['tps']:.2f}  prefill={out['prefill_ms']:.1f} ms"
            f"  decode={out['decode_ms']:.1f} ms/{out['decode_steps']} steps",
            flush=True,
        )
        return out

    def free(self) -> None:
        """Release every DSP program + page this model owns.

        Order matters: drop decode (retain pin-all) first so the runtime
        reclaims FastRPC weight maps, then prefill, then unmap pages. The
        server FreeConnection path is the safety net if the TCP socket drops
        before free() runs — it must still fully reclaim Runtime + mapper.
        """
        # Decode first: retain=True pin-all holds the heavy FastRPC maps.
        # Unique prog ids (last-chunk prefill is both _pf_prog and in _pf_progs).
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
                print(f"[qwen3] warn: prog_drop({pid}): {e}", flush=True)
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
                print(f"[qwen3] warn: page_unmap({pid}): {e}", flush=True)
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


def create_model(
    dev: Device,
    repo: str,
    layers: int = 30,
    max_prompt: int = 64,
    max_new: int = 16,
    quant_dir: str | None = None,
    repack: bool = False,
    force_repack: bool = False,
) -> Qwen3VisaModel:
    """Factory: pack text WH-I4 from hexagon w4 ``repo`` (I8+f16 scale).

    ``quant_dir`` is an optional alias for the weight root (same layout).

    Packed WH-I4 + int8 lm_head pages are persisted on the **server** as
    ``page_N.bin`` + ``metadata.json`` (quant SHA-256, tensor name/layout/
    dtype/shape index). Default: try server bins first when metadata hash
    matches; pack+upload only on miss or ``force_repack=True``.
    ``repack=False`` is the default and means "prefer cache" (not "never pack").
    """
    m = Qwen3VisaModel.__new__(Qwen3VisaModel)
    m.cfg = Qwen3Config()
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
    m._io_ring_base = prelim.dc_conv_hist
    need_cache = prelim.kv_layer_bytes * prelim.n_attn
    native_b, cache_b, io_b = resolve_runtime_arenas(
        cache_need=need_cache, io_need=need_io
    )
    print(
        f"[qwen3] runtime_config native={native_b >> 20} "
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
    m._pack_key = cache_key_wh
    m._wh_page_paths: list[str] = []
    m._page_nbytes: list[int] = []
    loaded = None
    # Always prefer existing server bins unless forced to rebuild.
    if not force_repack:
        print(f"[qwen3] try load server bins key={cache_key_wh}…", flush=True)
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
            print("[qwen3] force_repack → pack + upload bins", flush=True)
        else:
            print("[qwen3] cache miss → pack + upload bins", flush=True)
        print(
            f"[qwen3] pack text WH-I4 layout={wh_layout} layers={layers} "
            f"(CLI {LAYERS_PER_PART}L parts)…",
            flush=True,
        )
        pages, lmap, lm_meta = pack_text_weights(m.pkg, m.cfg, layers, layout=wh_layout)
        m._weight_map = lmap
        m._lm_meta = lm_meta
        print(
            f"[qwen3] packed WH {sum(len(p) for p in pages) / 1e6:.1f} MB", flush=True
        )
        m.weight_ids = []
        m._page_nbytes = []
        for blob in pages:
            pid = m.sess.alloc_page(PageRole.WEIGHT, Access.READ_ONLY, len(blob))
            m.sess.page_write(pid, 0, blob)
            m.sess.page_map(pid)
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
            print(f"[qwen3] warn: could not save WH bins: {e}", flush=True)

    m.layout = prelim
    m.layout.weights = m._weight_map
    m.layout.lm_page = int(m._lm_meta["page"])
    m.layout.lm_codes_off = int(m._lm_meta["codes_off"])
    m.layout.lm_nsum_off = int(
        m._lm_meta.get(
            "nsum_off", m.layout.lm_codes_off + m.cfg.vocab * m.cfg.hidden_pad
        )
    )
    m.layout.lm_scale_off = int(m._lm_meta["scale_off"])
    m._profile_io_offset = align_up(
        max(m.layout.pf_token_out + 4, m.layout.dc_in + m.cfg.hidden_pad * 2), 64
    )
    print(
        f"[qwen3] client pages: IO={io_b >> 20} MiB  CACHE={cache_b >> 20} MiB  "
        f"weights={len(m.weight_ids)} pin-all  "
        f"native={native_b >> 20} MiB  "
        f"(parts={LAYERS_PER_PART}L × "
        f"{(layers + LAYERS_PER_PART - 1) // LAYERS_PER_PART})",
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
    return m
