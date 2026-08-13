# Copyright 2026 REFFT authors.
"""SmolVLM2-500M text decoder on VISA + host vision tower.

Architecture (aligned with ``models.qwen3.modeling`` performance stack):

* **Host (Python/numpy)** — image preprocessing, SigLIP-style vision encoder,
  pixel-shuffle + modality projection; WH-I4 dual-interleaved pack (DeepK).
* **DSP (VISA)** — Llama text decoder Tile-IR: RMSNorm / RoPE / flash SDPA /
  **DeepK dual-ACC linears** (prefill + decode, one dual WH pack) /
  SiLU-MLP (silu LUT) / residual / DSP lm_head+argmax.

GQA (15q / 5kv, group=3) uses a small i32 map ``kv_of[h]=h//group`` in
emit_sdpa (not shift-only). K/V weights and the cache stay native GQA width
(5 heads); Q stays 15 heads. No q_norm/k_norm (unlike Qwen3).

Default production path: ``REFFT_VISA_LINEAR_DEEPK=1`` (opt-out strip MMA with
``=0``). Prefill and decode share dual-interleaved WH-I4 so pin-all pages are
not rewritten between phases.

Example::

    from smolvlm2.modeling_smolvlm import create_model
    m = create_model(device, repo, layers=32)
    toks = m.generate(prompt_ids, max_new_tokens=16)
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

# SmolVLM-local ops (VISA only — never visa_ops / refft.hexagon.ops).
from smolvlm2 import ops
from smolvlm2.ops import (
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
from smolvlm2.ops.linear.hmx_u8i4_deepk import (
    emit_linear_gate_up_u8i4_deepk,
    emit_linear_qkv_u8i4_deepk,
    emit_linear_u8i4_deepk_dualacc,
    prefill_linear_deepk_enabled,
)

# P1/P2 fused linear contracts (llama.cpp QKV / FFN pair family).
# Prefill and decode use **separate** Python emits so decode tuning cannot
# regress the validated prefill schedule (AGENTS: split ownership).
from smolvlm2.ops.linear.hmx_u8i4_mma import (
    emit_linear_gate_up_u8i4,
    emit_linear_qkv_u8i4,
)
from refft import visa

# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

WH_TILE = 32
WH_TILE_BYTES = 512
PAGE_LIMIT = 512 << 20
# Decode SDPA KV tile (capacity must be a multiple). 64 → one tile for
# short-prompt pos < 64 (tile=32 forces 2 tiles near the end of max_new=24).
KV_TILE = 64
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
#   auto | 0  — multi-chunk plan size = PREFILL_CHUNK_AUTO (128)
#   64|128|…  — force (non-multiples rounded up to ALIGN)
#
# sm8850 targets (product gates):
#   prefill ≥1630 tok/s  ⇔  C=128 TTFT ≤78 ms  (128/0.078 ≈ 1641)
#   decode  ≥31 tok/s    ⇔  ≤32.3 ms/tok
PREFILL_CHUNK_ALIGN = 64  # HMX_ACC_ROWS / AH mblock height — hard invariant
PREFILL_CHUNK_CANDIDATES: tuple[int, ...] = (64, 128)
# Default multi-chunk size (must be % PREFILL_CHUNK_ALIGN == 0).
#
# 128, not 64: fused int8 SDPA materialises a full score row per token so VTCM
# grows with kv_len; flash_i8 cache path is O(1) in kv_len and leaves the same
# VTCM tail as single-chunk C=128. Wider chunks also amortize per-chunk fixed
# cost (see qwen3 modeling PREFILL_CHUNK_AUTO notes).
#
# Forcing REFFT_SDPA_CACHE=fused_u8i8 may need REFFT_PREFILL_CHUNK=64 again.
PREFILL_CHUNK_AUTO = 128
PREFILL_CHUNK_MAX = 128
EXPECTED_TTFT_MS_CHUNK128 = 78.0  # ⇔ ~1630 prefill tok/s at C=128
TARGET_PREFILL_TOK_S = 1630.0
TARGET_DECODE_TOK_S = 31.0
# Product KV VA budget for **all layers** (K+V codes + scales). Used to reverse
# max context length on device: multi-chunk prefill still needs full-capacity
# KV pages even though each prefill chunk only writes a slice.
DEFAULT_KV_VA_BUDGET_BYTES = 1 << 30  # 1 GiB


def kv_bytes_per_token_all_layers(cfg: SmolVLMConfig, layers: int) -> int:
    """KV cache bytes per sequence token across ``layers`` (native GQA).

    Per layer: K codes + K scales + V codes + V scales
    ``2 * (kv_width_pad + kv_heads * 4)`` bytes per token.
    """
    if layers <= 0:
        raise ValueError(f"layers must be > 0, got {layers}")
    per_layer = 2 * (int(cfg.kv_width_pad) + int(cfg.kv_heads) * 4)
    return per_layer * int(layers)


def max_ctx_from_kv_va_budget(
    cfg: SmolVLMConfig,
    layers: int,
    *,
    budget_bytes: int = DEFAULT_KV_VA_BUDGET_BYTES,
) -> int:
    """Largest KV capacity (tokens) that fits in ``budget_bytes`` for all layers.

    Capacity is floored to a multiple of :data:`KV_TILE` (decode SDPA tile).
    Prefill multi-chunk still allocates this full capacity so every chunk can
    write into the shared KV page.
    """
    if budget_bytes <= 0:
        raise ValueError(f"budget_bytes must be > 0, got {budget_bytes}")
    bpt = kv_bytes_per_token_all_layers(cfg, layers)
    raw = int(budget_bytes) // bpt
    if raw < 1:
        raise ValueError(
            f"KV budget {budget_bytes} B too small for one token "
            f"({bpt} B/tok × {layers}L)"
        )
    cap = (raw // KV_TILE) * KV_TILE
    if cap < KV_TILE:
        raise ValueError(
            f"KV budget {budget_bytes} B yields cap={raw} < KV_TILE={KV_TILE}"
        )
    return int(cap)


def max_prefill_io_tokens(max_prompt: int) -> int:
    """Largest **single prefill chunk** token count (IO window, not full ctx).

    Multi-chunk prefill reuses one IO window of this size while KV stays at
    full :func:`max_ctx_from_kv_va_budget` capacity.
    """
    mp = max(1, int(max_prompt))
    raw = os.environ.get("REFFT_PREFILL_CHUNK", "auto").strip().lower()
    if raw in ("", "auto", "0"):
        # auto: C≤PREFILL_CHUNK_MAX → one real-length chunk; longer → AUTO=128.
        return min(mp, int(PREFILL_CHUNK_MAX))
    return min(mp, _align_prefill_chunk(int(raw)))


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
        - Else: :data:`PREFILL_CHUNK_AUTO` (**128**).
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
ROPE_THETA = 100000.0
PROJ_ORDER = ("q", "k", "v", "o", "gate", "up", "down")
# SDPA: production Flash-Attention HMX prefill (REFFT_SDPA_PATH=flash_hmx);
# decode falls back to fused_fp16. A/B: fused_u8i8 / hmx_u8i8.
# Do NOT go back to f16 exp2-gather for this model without re-checking quality —
# post-RoPE |Q|~5–10 makes that path diverge (cos~0.75) while host/f32 is fine.

# Decode DSP profile regions (aggregate across all layers). Region 0 = whole
# program (engine default). Marks close the previous open region.
# Aligned with qwen3/modeling.py (same slot ids for shared tooling).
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
# DeepK engine-reported split (pcycles / engine regions).
PROF_DEEPK_WALL = 13
PROF_DEEPK_DMA = 14
PROF_DEEPK_COMPUTE = 15
PROF_DEEPK_EPI = 16
# Decode-only linear isolation (matches qwen3).
PROF_QKV_LIN = 17  # decode: Q/K/V DeepK linears alone
PROF_O_LIN = 18  # decode: O linear alone
PROF_DOWN_LIN = 19  # decode: down linear alone (no AH pack, no residual)
PROF_O_QUANT = 20  # decode: quant_u8_ah of the attn output
PROF_DOWN_PACK = 21  # decode: pack_act_to_ah of the MLP hidden
PROF_FA_BASE = 24
# Must match FlashPhase order in flash_attention_f16.h (8 ids).
PROF_FA_NAMES = (
    "fa_setup",  # 0
    "fa_loadq",  # 1
    "fa_loadkt",  # 2  (includes dual-buffer K wait when marked before drain)
    "fa_qk",  # 3  HMX Q.K^T
    "fa_softmax",  # 4  Softmax + m/l/diag (+ LoadV wait if not fully hidden)
    "fa_loadv",  # 5  submit only when LoadV is async before QK
    "fa_pv",  # 6  HMX rescale + P.V
    "fa_epilogue",  # 7  diag(1/l) + store
)
PROF_QTIMER_TICKS = 32
PROF_SLOTS = 33
# Engine-reported regions (not host qtimer convert).
PROF_ENGINE_REGIONS = frozenset(
    (
        PROF_DEEPK_WALL,
        PROF_DEEPK_DMA,
        PROF_DEEPK_COMPUTE,
        PROF_DEEPK_EPI,
        PROF_QTIMER_TICKS,
    )
)
# Legacy alias.
PROF_MLP = PROF_MLP_IN
PROF_US_REGIONS = PROF_ENGINE_REGIONS  # back-compat name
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
    PROF_DEEPK_EPI: "  deepk_open_wave",
    PROF_QKV_LIN: "  qkv_linear",
    PROF_O_LIN: "  o_linear",
    PROF_DOWN_LIN: "  down_linear",
    PROF_O_QUANT: "  o_quant_ah",
    PROF_DOWN_PACK: "  down_pack_ah",
    **{PROF_FA_BASE + i: "  " + n for i, n in enumerate(PROF_FA_NAMES)},
}
# lm_head vocab tile for emit_lm_head_argmax_vrmpy (vocab must be % this).
# Must be mult of 32. V=49280, K=1024 → tile=2464 ⇒ 20 tiles.
# Dual-buffer codes: 2*2464*1024 ≈ 5.0 MB (fits 8 MiB frame). Device sweep:
# tile=2464 thr=1 dual-buffer is the only config that reliably sits ~8 ms;
# smaller tiles waste DMA setup; multi-thread TP oversubscribes DMA.
LM_HEAD_TILE_ROWS = 2464
# AP launch_group ranks for Tile IR that is single-thread on DSP (residual /
# rope / silu / quant / sdpa). Override with REFFT_*_THREADS envs in ops.
HVX_TP_THREADS = MAX_LAUNCH_THREADS
# HVX vocab *tile* shards (launch.async). Default 1 — single dual-buffer DMA
# stream. thr>1 private dual-buffers oversubscribe DMA and did not beat thr=1.
LM_HEAD_TP_THREADS = 1
# Within-tile row workers (native LmHeadVrmpy column-shard). Matches qwen3
# default (1 compute thr; thr=4 oversubscribes DMA on this pack).
LM_HEAD_COMPUTE_THREADS = 1
# Decode small elementwise ops (rope / residual / kv quant fan): default 1
# rank — measured that 4-way fan does not pay on m=1 (qwen3 de58be1f).
DECODE_EW_THREADS = max(1, min(4, int(os.environ.get("REFFT_DECODE_EW_THREADS", "1"))))
# Packed weight cache format (bump when pack layout / lm_head layout changes).
# v7: native head_dim=64 (no RoPE pad) + lm_head pack v6 sideband.
# v8: dual-interleaved WH-I4 (DeepK dual-ACC prefill+decode); pure size same
#     as strip, tile order differs — cache keys must not mix with v7 strip.
PACK_BIN_VERSION = 8
# Server-local default (device path for sm8850 visa_server). Override:
#   REFFT_SMOLVLM_BIN_DIR=/data/local/tmp/.../smolvlm_bins
# Host-side manifest (weight_map + page sizes) lives under
#   REFFT_SMOLVLM_HOST_BIN_DIR (default: <repo>/.tmp/smolvlm_bins).
DEFAULT_SERVER_BIN_DIR = "/data/local/tmp/refft_hexagon_v81_ops/visa/smolvlm_bins"
# Host-side metadata default: repo-local .tmp (override REFFT_SMOLVLM_HOST_BIN_DIR).
# file dir smolvlm → models → python → hexagon → native → refft → repo root (6×..)
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 6)))
DEFAULT_HOST_BIN_DIR = os.path.join(_REPO_ROOT, ".tmp", "smolvlm_bins")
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
class SmolVLMConfig:
    """SmolVLM2-500M-Video-Instruct text + vision geometry.

    *Native* sizes match the HF checkpoint. *Padded* sizes are what VISA
    programs use so every Quant/Linear width is a multiple of
    :data:`QUANT_ALIGN` (128) and WH tiles stay multiples of 32.
    """

    # text (Llama) — native
    hidden: int = 960
    layers: int = 32
    heads: int = 15
    kv_heads: int = 5
    head_dim: int = 64
    intermediate: int = 2560
    vocab: int = 49280
    rms_eps: float = RMS_EPS
    rope_theta: float = ROPE_THETA
    # vision
    vision_hidden: int = 768
    vision_layers: int = 12
    vision_heads: int = 12
    patch_size: int = 16
    image_size: int = 512
    scale_factor: int = 4  # pixel shuffle
    # specials
    image_token_id: int = 49190
    eos_token_id: int = 49279
    bos_token_id: int = 1
    pad_token_id: int = 2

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

    # ---- VISA padded geometry (Python pads; kernels never see ragged widths) -
    @property
    def hidden_pad(self) -> int:
        return align_up(self.hidden, QUANT_ALIGN)

    @property
    def head_dim_pad(self) -> int:
        # Native head_dim (64). QUANT of head rows pads to 128 at the op site
        # (emit_quant_u8_per_token) so SDPA/QKV stay 1× native cost.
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

    @property
    def patches_per_side(self) -> int:
        return self.image_size // self.patch_size

    @property
    def num_patches(self) -> int:
        return self.patches_per_side**2

    @property
    def vision_tokens_after_shuffle(self) -> int:
        # spatial side becomes patches/scale_factor after pixel_shuffle
        s = self.patches_per_side // self.scale_factor
        return s * s

    @property
    def connector_in(self) -> int:
        return self.vision_hidden * (self.scale_factor**2)


# ---------------------------------------------------------------------------
# Host numerics
# ---------------------------------------------------------------------------


def f16_to_f32(h: np.ndarray) -> np.ndarray:
    h = np.asarray(h, dtype=np.uint16)
    sign = (h.astype(np.uint32) & 0x8000) << 16
    exp = (h.astype(np.uint32) >> 10) & 0x1F
    man = h.astype(np.uint32) & 0x3FF
    out = np.zeros_like(h, dtype=np.uint32)
    sub, inf = exp == 0, exp == 31
    norm = ~(sub | inf)
    out[sub] = sign[sub]
    out[inf] = sign[inf] | 0x7F800000 | (man[inf] << 13)
    out[norm] = sign[norm] | ((exp[norm] + 112) << 23) | (man[norm] << 13)
    return out.view(np.float32)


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


def quant_i4_per_channel(w_nk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """FP weight [N,K] → int8 codes in [-8,7] + f32 scale[N]."""
    w = np.asarray(w_nk, dtype=np.float32)
    amax = np.maximum(np.max(np.abs(w), axis=1), 1e-8)
    scale = amax / 7.0
    codes = np.clip(np.rint(w / scale[:, None]), -8, 7).astype(np.int8)
    return codes, scale


def quant_i8_per_row(w_vk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """FP weight [V,K] → int8 codes in [-127,127] + f32 scale[V].

    Layout for :func:`smolvlm2.ops.emit_lm_head_argmax_vrmpy`: planar i8 codes then
    f16 scales. Pad K columns should be zero so they do not affect argmax.
    """
    w = np.asarray(w_vk, dtype=np.float32)
    amax = np.maximum(np.max(np.abs(w), axis=1), 1e-8)
    scale = amax / 127.0
    codes = np.clip(np.rint(w / scale[:, None]), -127, 127).astype(np.int8)
    return codes, scale


def pack_lm_head_int8(pkg: SafeTensorsRepo, cfg: SmolVLMConfig) -> bytes:
    """Pack ``lm_head.weight`` for DSP vrmpy argmax (pack v6).

    Layout::

        int8 codes[V * H_pad]
        || tile-major sideband for t in n_tiles:
              f32 nsum_neg[tile_rows] || f32 scale[tile_rows]

    ``nsum_neg[v] = float(-128 * sum_d codes[v][d])`` (precomputed). Sideband
    is tile-major so each dual-buffer issue is **one** side DMA (nsum||scale),
    matching HMX linear's one-weight-DMA-per-issue rhythm. Both planes are f32
    so the DSP skips per-tile converts (lm_head budget ≤8 ms).
    """
    w = pkg.f32("lm_head.weight")  # [V, H_native]
    if w.ndim != 2:
        raise ValueError(f"lm_head.weight rank {w.ndim}")
    v, hn = int(w.shape[0]), int(w.shape[1])
    hp = cfg.hidden_pad
    tr = LM_HEAD_TILE_ROWS
    if v % tr:
        raise ValueError(f"lm_head vocab {v} not a multiple of tile_rows {tr}")
    if tr % 32:
        raise ValueError(f"lm_head tile_rows {tr} must be a multiple of 32")
    if hp % 128:
        raise ValueError(f"lm_head k={hp} not a multiple of 128 (vrmpy)")
    w_pad = np.zeros((v, hp), dtype=np.float32)
    take = min(hn, hp, cfg.hidden)
    w_pad[:, :take] = w[:, :take]
    codes, scale = quant_i8_per_row(w_pad)
    row_sum = codes.astype(np.int32).sum(axis=1)
    # f32 so DSP skips convert.f32.s32 on the sideband plane.
    nsum_neg = (-128.0 * row_sum.astype(np.float32)).astype(np.float32)
    sc_f32 = np.ascontiguousarray(scale, dtype=np.float32)
    n_tiles = v // tr
    side = bytearray()
    for t in range(n_tiles):
        lo, hi = t * tr, (t + 1) * tr
        side.extend(np.ascontiguousarray(nsum_neg[lo:hi]).tobytes())
        side.extend(sc_f32[lo:hi].tobytes())
    return np.ascontiguousarray(codes).tobytes() + bytes(side)


def pack_projection_wh_i4(
    codes_nk: np.ndarray, scale_f32: np.ndarray, *, dual_interleaved: bool = False
) -> bytes:
    """Vectorized WH-I4 pack: pure tiles | sums i32[N] | wscale f32[N].

    * ``dual_interleaved=False``: column-strip major ``[ct][kt][tile]`` for
      dual-buffer Loop / strip HMX MMA.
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
    tiles = (
        codes.reshape(n_tiles, WH_TILE, k_tiles, WH_TILE)
        .transpose(0, 2, 3, 1)  # [ct, kt, lk, lc]
        .astype(np.uint8, copy=False)
        & np.uint8(0x0F)
    )
    sub = tiles.reshape(n_tiles, k_tiles, 4, 8, 4, 8)
    lo = sub[:, :, :, 0:4, :, :]
    hi = sub[:, :, :, 4:8, :, :]
    packed = (lo | (hi << 4)).transpose(0, 1, 2, 4, 5, 3)
    strip = packed.reshape(n_tiles, k_tiles, WH_TILE_BYTES)
    if dual_interleaved:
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


def _dequant_ufixed4x2_numpy(
    packed: np.ndarray,
    scales: np.ndarray,
    zero_point: int = 8,
    out_cols: int | None = None,
) -> np.ndarray:
    """Inverse of refft-quantize ufixed4x2 nibble pack (K multiple of 256)."""
    rows, packed_cols = packed.shape
    cols = out_cols if out_cols is not None else packed_cols * 2
    if cols % 256 != 0:
        raise ValueError(f"cols must be multiple of 256, got {cols}")
    p = packed.reshape(rows, cols // 256, 4, 32).astype(np.uint8)
    low = p & 0x0F
    high = (p >> 4) & 0x0F
    q = np.concatenate([low, high], axis=2).reshape(rows, cols).astype(np.float32)
    return (q - float(zero_point)) * scales.astype(np.float32)[:, None]


class SafeTensorsRepo:
    """Memory-map a safetensors file (FP or refft-quantize mixed export).

    When ``quant_meta_path`` is set, quantized tensors (ufixed4x2 / ufixed8 /
    dense) are returned as float32 via explicit encodings — weight-only PCQ.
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
        # Materialised f32 tensors (dequant is expensive for large PCQ tables).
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

    def _buf(self, name: str) -> tuple[dict, memoryview]:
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

        Hot path (host embed table build) must not re-dequant every call:
        full ufixed8 embed is ~80–120 ms. Token scoring is **DSP-only**
        (no host lm_head). Cache materialised tensors on this repo instance
        unless ``use_cache=False``.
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
    cfg: SmolVLMConfig
    layers: int
    weights: list[dict[str, tuple[int, int]]]
    # prefill io
    pf_resid: int
    pf_rope: int
    pf_norms: int
    # u32 absolute KV start for multi-chunk (written by host each Run).
    pf_base_pos: int
    pf_in: int
    pf_out: int
    # Prefill DSP lm_head token u32 (after C×H hidden dump at pf_in).
    pf_token_out: int
    # decode io
    dc_hidden: int
    dc_pos: int
    dc_rope: int
    dc_norms: int
    dc_in: int
    # Legacy name: u32 next-token id after DSP lm_head (kept for ABI).
    dc_hidden_out: int
    # kv
    kv_capacity: int
    kv_width: int
    kv_kv_heads: int
    kv_layer_bytes: int
    # Optional FP16[H_pad] final RMSNorm hidden for host logits/sampling.
    # -1 = not exported (token-only bundles). Must follow required fields
    # (dataclass defaults cannot sit before non-default fields).
    dc_final_hidden: int = -1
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
    cfg: SmolVLMConfig,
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
    per = (2 * H) * 2  # input_γ + post_γ only (no q/k norm)
    norms = layers * per + H * 2
    pf_base_pos = resid + rope + norms  # host writes u32 base_pos here
    pf_in = pf_base_pos + 4
    pf_out = tokens * H * 2
    # Token u32 from DSP lm_head sits just after the C hidden rows.
    pf_token_out = pf_in + pf_out

    dc_h = H * 2
    dc_pos = dc_h
    dc_rope = dc_pos + 4
    dc_norms = dc_rope + hd * 2
    dc_in = dc_norms + layers * per + H * 2
    # Token u32 stays at dc_in (legacy dc_hidden_out). Final hidden FP16 row
    # is placed just after so host can export logits without a second program.
    dc_hout = dc_in
    dc_final_hidden = dc_in + 64  # 64B pad after token for alignment

    kv_src = int(kv_tokens) if kv_tokens is not None else (tokens + new_tokens)
    if kv_src < tokens:
        raise ValueError(f"kv_tokens={kv_src} < tokens={tokens}")
    kv_cap = ((kv_src + KV_TILE - 1) // KV_TILE) * KV_TILE
    if kv_cap == 0:
        kv_cap = KV_TILE
    # Native GQA: kv_heads stay at cfg.kv_heads (5 for SmolVLM), not expanded.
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
        pf_base_pos=pf_base_pos,
        pf_in=pf_in,
        pf_out=pf_out,
        pf_token_out=pf_token_out,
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
        dc_final_hidden=dc_final_hidden,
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
    cfg: SmolVLMConfig,
    layers: int,
    workers: int = 4,
    *,
    layout: str = "auto",
) -> tuple[list[bytes], list[dict[str, tuple[int, int]]], dict[str, int]]:
    """Pad to QUANT_ALIGN, re-quant I4, WH-I4 pack for VISA (native GQA).

    Pipeline per projection: dequant PCQ export → RoPE-interleave head pad →
    N/K zero-pad → per-channel I4 → WH tile pack. K/V stay native GQA width
    (``kv_heads * head_dim_pad``); SDPA maps Q heads via ``h // group``.
    Prefer a single weight page so every linear uses weight_page index 0.

    ``layout``:
      * ``auto``: dual-interleaved when DeepK is enabled (default), else strip
      * ``wh`` / ``strip``: column-strip major (HMX dual-buffer MMA)
      * ``wh_dual`` / ``dual``: dual-interleaved WH-I4 for DeepK dual-ACC

    Also appends int8 lm_head (codes || f16 scales) for DSP
    :func:`smolvlm2.ops.emit_lm_head_argmax_vrmpy`. Returns ``lm_meta`` with
    ``page``, ``codes_off``, ``scale_off``, ``vocab``.
    """
    pages: list[bytearray] = [bytearray()]
    layer_map: list[dict[str, tuple[int, int]]] = []
    H, Hp = cfg.hidden, cfg.hidden_pad
    hd, hdp = cfg.head_dim, cfg.head_dim_pad
    I, Ip = cfg.intermediate, cfg.intermediate_pad
    qw, qwp = cfg.q_width, cfg.q_width_pad
    kvp = cfg.kv_width_pad  # native GQA padded width
    lay = (layout or "auto").strip().lower()
    if lay in ("auto", ""):
        dual = prefill_linear_deepk_enabled()
    elif lay in ("wh_dual", "dual", "dual_interleaved"):
        dual = True
    elif lay in ("wh", "strip", "strip_major"):
        dual = False
    else:
        raise ValueError(f"pack_text_weights layout={layout!r}; use auto|wh|wh_dual")
    shapes_pad = {
        "q": (qwp, Hp),
        "k": (kvp, Hp),
        "v": (kvp, Hp),
        "o": (Hp, qwp),
        "gate": (Ip, Hp),
        "up": (Ip, Hp),
        "down": (Hp, Ip),
    }
    name = {
        "q": "self_attn.q_proj.weight",
        "k": "self_attn.k_proj.weight",
        "v": "self_attn.v_proj.weight",
        "o": "self_attn.o_proj.weight",
        "gate": "mlp.gate_proj.weight",
        "up": "mlp.up_proj.weight",
        "down": "mlp.down_proj.weight",
    }

    def one(layer: int, proj: str) -> tuple[str, bytes]:
        key = f"model.text_model.layers.{layer}.{name[proj]}"
        w = pkg.f32(key)  # native shape
        if proj in ("k", "v"):
            # file is [kv_heads*hd, H] → RoPE-interleave pad heads (no MHA expand)
            w = pad_heads_rope(w, cfg.kv_heads, hd, hdp)  # [kvp, H]
            w = pad_nk(w, kvp, Hp)
        elif proj == "q":
            w = pad_heads_rope(w, cfg.heads, hd, hdp)
            w = pad_nk(w, qwp, Hp)
        elif proj == "o":
            # [H, qw] → RoPE-interleave pad K (attn heads) then pad N (hidden)
            w = pad_o_proj_k_rope(w, cfg.heads, hd, hdp, H)
            w = pad_nk(w, Hp, qwp)
        elif proj in ("gate", "up"):
            w = pad_nk(w, Ip, Hp)
        elif proj == "down":
            w = pad_nk(w, Hp, Ip)
        n, k = shapes_pad[proj]
        if w.shape != (n, k):
            raise ValueError(f"{key}: after pad got {w.shape} want {(n, k)}")
        codes, scale = quant_i4_per_channel(w)
        return proj, pack_projection_wh_i4(codes, scale, dual_interleaved=dual)

    print(
        f"[smolvlm] VISA pad: H {H}→{Hp} hd {hd}→{hdp} (RoPE-interleave) "
        f"I {I}→{Ip} qw {qw}→{qwp} kvh={cfg.kv_heads} kvp={kvp} "
        f"gqa_group={cfg.group} sdpa_scale=1/sqrt({hd}) "
        f"wh={'dual' if dual else 'strip'}",
        flush=True,
    )
    # Pack all layers into as few weight pages as possible (prefer one page).
    # Multi weight-page bind has been flaky on this HTP path (kErrDiv/kErrBadMem
    # on 2-layer even when each page alone is fine); a single page keeps the
    # program's weight_page index at 0 for every linear. Spill only at PAGE_LIMIT.
    for l in range(layers):
        entry: dict[str, tuple[int, int]] = {}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            packed = list(pool.map(lambda p: one(l, p), PROJ_ORDER))
        for proj, blob in packed:
            if pages[-1] and len(pages[-1]) + len(blob) > PAGE_LIMIT:
                pages.append(bytearray())
            off = len(pages[-1])
            pages[-1].extend(blob)
            entry[proj] = (len(pages) - 1, off)
        layer_map.append(entry)

    # Int8 lm_head for DSP vrmpy argmax (append after layers; may spill a page).
    lm_blob = pack_lm_head_int8(pkg, cfg)
    if pages[-1] and len(pages[-1]) + len(lm_blob) > PAGE_LIMIT:
        pages.append(bytearray())
    lm_page = len(pages) - 1
    lm_codes_off = len(pages[-1])
    pages[-1].extend(lm_blob)
    # codes[V*K] | tile-major sideband (nsum||scale per tile)
    lm_side_off = lm_codes_off + cfg.vocab * Hp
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
        "k": Hp,
        "tile_rows": LM_HEAD_TILE_ROWS,
        "sideband_tile_major": 1,
        "bytes": len(lm_blob),
    }
    print(
        f"[smolvlm] lm_head int8 page={lm_page} codes_off={lm_codes_off} "
        f"side_off={lm_side_off} V={cfg.vocab} K={Hp} "
        f"tile={LM_HEAD_TILE_ROWS} n_tiles={cfg.vocab // LM_HEAD_TILE_ROWS} "
        f"({len(lm_blob) / 1e6:.1f} MB)",
        flush=True,
    )
    return [bytes(p) for p in pages], layer_map, lm_meta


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


def _legacy_mtime_cache_key(cfg: SmolVLMConfig, layers: int, source: str) -> str:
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
    cfg: SmolVLMConfig, layers: int, source: str, layout: str = "wh"
) -> str:
    """Stable cache id for pack geometry + quant source + weight layout.

    Uses quant-metadata content hash (12 hex) when present so rebuilds of the
    PCQ export invalidate the key; falls back to mtime of safetensors.
    ``layout`` is ``wh`` (strip) or ``wh_dual`` (DeepK dual-interleaved).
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
    root = os.environ.get("REFFT_SMOLVLM_BIN_DIR", DEFAULT_SERVER_BIN_DIR)
    return os.path.join(root, key)


def _host_bin_dir(key: str) -> str:
    root = os.environ.get("REFFT_SMOLVLM_HOST_BIN_DIR", DEFAULT_HOST_BIN_DIR)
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


def _proj_tensor_specs(cfg: SmolVLMConfig) -> dict[str, dict[str, Any]]:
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
    cfg: SmolVLMConfig,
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

    # Prefer adb when visa_server is on-device (sm8850). No-op if adb missing.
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
        print(f"[smolvlm] warn: could not write server {server_path}: {e}", flush=True)


def build_bin_metadata(
    *,
    key: str,
    layers: int,
    cfg: SmolVLMConfig,
    source: str,
    server_dir: str,
    page_paths: Sequence[str],
    page_sizes: Sequence[int],
    layer_map: list[dict[str, tuple[int, int]]],
    lm_meta: dict[str, int],
) -> dict[str, Any]:
    """Full pack index: geometry, quant hash, tensor name→offset table."""
    src = os.path.abspath(source) if source else ""
    return {
        "version": PACK_BIN_VERSION,
        "key": key,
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
    cfg: SmolVLMConfig,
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
        f"[smolvlm] stamped metadata alias {src_key} → {dst_key} "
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
    cfg: SmolVLMConfig,
    source: str,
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
        print(f"[smolvlm] upload bin {path} ({len(blob) / 1e6:.1f} MB)…", flush=True)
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
    )
    server_meta = f"{server_dir}/metadata.json"
    _write_json_host_and_server(sess, host_meta, server_meta, meta)
    print(
        f"[smolvlm] saved {len(pages)} page bin(s) + metadata "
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
            print(f"[smolvlm] bin metadata unreadable {path}: {e}", flush=True)
            return None
    return None


def try_load_weight_bins(
    sess: ResourceSession,
    *,
    key: str,
    layers: int,
    cfg: SmolVLMConfig,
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
        print("[smolvlm] bin metadata geometry/version mismatch; repack", flush=True)
        return None

    # Content-address quant export: mismatch → must repack.
    if source:
        want = quant_metadata_sha256(os.path.abspath(source))
        got = str(man.get("quant_metadata_sha256") or "")
        if want and got and want != got:
            print(
                f"[smolvlm] quant metadata hash mismatch "
                f"(bin={got[:12]}… live={want[:12]}…); repack",
                flush=True,
            )
            return None
        if want and not got:
            # Legacy manifest without hash: accept if key/geometry matched,
            # but stamp a warning once so next save_weight_bins upgrades it.
            print(
                "[smolvlm] bin metadata lacks quant hash (legacy); "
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
            print(f"[smolvlm] bin missing on server {path}: {e}; repack", flush=True)
            return None
        if int(size) != int(want_sz):
            print(
                f"[smolvlm] bin size mismatch {path}: got {size} "
                f"want {want_sz}; repack",
                flush=True,
            )
            return None

    t0 = time.time()
    weight_ids: list[int] = []
    for path, nbytes in zip(page_paths, page_sizes):
        print(f"[smolvlm] load bin {path} ({nbytes / 1e6:.1f} MB)…", flush=True)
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
        f"[smolvlm] loaded {len(weight_ids)} weight page(s) from bins in "
        f"{time.time() - t0:.1f}s (skip pack"
        f"{', hash=' + qh[:12] if qh else ''})",
        flush=True,
    )
    return weight_ids, layer_map, lm_meta


# ---------------------------------------------------------------------------
# Host vision tower — full module: smolvlm2.vision_encoder
# ---------------------------------------------------------------------------
from smolvlm2.vision_encoder import (  # noqa: E402
    HostVisionEncoder,
    geometry_from_smolvlm_cfg,
)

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
    M/N (SmolVLM decode N is H/I padded 1024/2560). Target: multi-run TPS≥20.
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

    Off falls back to Fp32FastSigmoidGuard; table entries are built from the
    same polynomial, so this only trades speed for f16 rounding before ×up.
    """
    raw = os.environ.get("REFFT_SILU_LUT", "1").strip().lower()
    return raw not in ("0", "false", "off", "no")


def _lm_scratch_budget(b, k_max: int) -> int:
    """VTCM the lm_head may take, leaving the DeepK engine its tail.

    The program header carries a single ``scratch_bytes`` — the whole
    program's high-water — and every ``linear_u8i4_deepk_dualacc`` carves its
    workspace from ``[scratch_bytes, vtcm_capacity)``. lm_head runs after the
    last layer and shares nothing with them, but its frame peak still sets
    that number, so an unbudgeted lm_head makes the *layers* fail with
    kErrNotImpl. Hand it what is left after the tail is reserved.

    ``REFFT_DEEPK_TAIL_SLOTS`` (default 3) is a strip-count for the
    reservation — same knob/measurement as qwen3 (widening loses; keep 3).
    """
    slots = max(3, int(os.environ.get("REFFT_DEEPK_TAIL_SLOTS", "3")))
    tail = deepk_tail_bytes(k_max, slots=slots)
    return max(0, int(b.frame.capacity) - int(b.frame.used) - tail)


def _use_decode_tp() -> bool:
    """Decode m=1: N-sharded HVX only when REFFT_LINEAR=tp (opt-in A/B).

    Default is HMX MMA (large-N principle). TP remains available via env.
    """
    mode = _linear_mode()
    if mode in ("tp", "hvx_tp", "async"):
        return True
    return False


def _require_dsp_lm_meta(m: Layout) -> None:
    """Hard-require DSP lm_head weight page offsets (no host argmax)."""
    if m.lm_page < 0 or m.lm_scale_off <= m.lm_codes_off:
        raise RuntimeError(
            "DSP lm_head metadata missing (lm_page/codes/scale); "
            "pack must include int8 lm_head — host argmax is forbidden"
        )


def _sdpa_cache_flash() -> bool:
    """Read the KV cache with flash tiling (default) or the fused kernel.

    Env: ``REFFT_SDPA_CACHE=fused_u8i8`` restores the pre-flash path.
    """
    return (
        os.environ.get("REFFT_SDPA_CACHE", "flash_i8").strip().lower() != "fused_u8i8"
    )


def sdpa_softmax_scale(head_dim_native: int) -> float:
    """Causal SDPA scale: ``1/sqrt(native head_dim)``.

    Must use the model head_dim (64 for SmolVLM), never the QUANT_ALIGN-padded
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
    runtime_base_pos: bool = False,
    profile: bool = False,
    profile_io_offset: int = 0,
    trace_off: int = 0,
    trace_cap: int = 0,
) -> bytes:
    """Prefill one chunk of real length ``C``.

    * ``C`` is the **true** token count for this chunk (never pad to
      :data:`PREFILL_CHUNK`). Full chunks use ``C == PREFILL_CHUNK``; the tail
      uses ``C == prompt_len % PREFILL_CHUNK`` (or full prompt when ≤ chunk).
    * ``base_pos``: compile-time default when ``runtime_base_pos`` is False.
      When ``runtime_base_pos`` is True, host writes absolute KV start into
      ``layout.pf_base_pos`` each Run (one reusable graph for all chunks).
    * ``run_lm_head``: only the **last** chunk should set this True (TTFT token).
    * ``profile`` / ``trace_*``: profiling / timeline (see prior docs).

    Expected device TTFT when the prompt is exactly one full chunk
    (``prompt_ids == PREFILL_CHUNK``): ~:data:`EXPECTED_TTFT_MS_CHUNK128` ms.
    """
    if C <= 0:
        raise ValueError(f"prefill C must be > 0, got {C}")
    if base_pos < 0:
        raise ValueError(f"prefill base_pos must be >= 0, got {base_pos}")
    cfg = m.cfg
    # Padded geometry only — Quant width must be % QUANT_ALIGN.
    H, hd, qh, I = cfg.hidden_pad, cfg.head_dim_pad, cfg.heads, cfg.intermediate_pad
    kvh = cfg.kv_heads  # native GQA
    qw, kvw = cfg.q_width_pad, cfg.kv_width_pad
    nl = m.layers
    cap = m.kv_capacity
    if (not runtime_base_pos) and base_pos + C > cap:
        raise ValueError(
            f"prefill chunk [{base_pos}, {base_pos + C}) exceeds kv_capacity={cap}"
        )
    if runtime_base_pos and C > cap:
        raise ValueError(f"prefill C={C} exceeds kv_capacity={cap}")
    b = visa.ProgramBuilder(8 << 20)
    use_mma = _use_mma()
    use_deepk = prefill_linear_deepk_enabled()
    sdpa_path = ops.resolve_sdpa_path()
    # Shared HMX config only when strip MMA or int8-cache SDPA needs it.
    # DeepK configures HMX itself; scratch-f16 first-chunk SDPA needs no cfg.
    _sdpa_reads_cache = not (
        (not runtime_base_pos)
        and base_pos == 0
        and sdpa_path
        in (ops.SDPA_PATH_FUSED_FP16, ops.SDPA_PATH_FLASH_HMX, ops.SDPA_PATH_AUTO)
    )
    hmx_cfg = None
    if (not use_deepk) or _sdpa_reads_cache:
        hmx_cfg = b.frame.alloc_bytes(
            visa.HMX_CONFIG_BYTES, "hmx", align=visa.HMX_AH_KTILE_BYTES
        )
        b.hmx_setup(hmx_cfg)
    lw = m.local_weights(0)
    dk_prof = PROF_DEEPK_WALL if profile else 0

    def mark(region: int) -> None:
        if profile:
            b.profile_mark(region)

    # Prefill IO for this chunk is always packed as if C tokens at offset 0
    # of the IO window (resid | rope_abs | norms | base_pos u32); layout.pf_*.
    if m.pf_resid != C * H * 2:
        raise ValueError(
            f"layout.pf_resid={m.pf_resid} != C*H*2={C * H * 2}; "
            f"bind_programs must rebuild layout for this chunk length"
        )

    resid = b.frame.alloc_bytes(C * H * 2, "resid")
    rope = b.frame.alloc_bytes(C * hd * 2, "rope")
    # norms: per layer in_g | post_g  (no q/k — Llama / SmolVLM)
    per = 2 * H * 2
    norms_all = b.frame.alloc_bytes(nl * per + H * 2, "norms")
    in_g = [norms_all.slice(i * per, H * 2) for i in range(nl)]
    post_g = [norms_all.slice(i * per + H * 2, H * 2) for i in range(nl)]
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
    if runtime_base_pos:
        # Host CausalLM/ConditionalGeneration writes u32 each chunk Run.
        b.load_gpr_mem(BASE_POS, visa.io_ref(0, m.pf_base_pos, 4))
    else:
        b.load_gpr(BASE_POS, base_pos)

    exp2_tbl = None
    if sdpa_path == ops.SDPA_PATH_HMX_U8I8:
        exp2_tbl = b.frame.alloc_bytes(
            ops.SOFTMAX_TABLE_BYTES, "exp2", align=ops.SOFTMAX_TABLE_ALIGN
        )
        b.softmax_table_init(exp2_tbl)

    # silu gather LUT (DeepK MLP epilogue). Separate table from softmax.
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

    def linear_deepk_rm(out_rm_f16, ah_u8, sc, k, n, proj, i, m=None, resume: int = 0):
        """Native DeepK dual-ACC: u8 AH act → f16 RM out."""
        page, off = lw[i][proj]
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
        """Boundary only: AH f16 → row-major for residual / RoPE / SDPA."""
        need = fused_ah_out_elems(C, n) * 2
        b.transpose_ah_to_rm(rm, ah_f16.resized(need), C, n, elem_bytes=2)

    if not use_mma:
        raise RuntimeError(
            "SmolVLM Tile-IR requires HMX (REFFT_LINEAR=hmx): AH chain has no "
            "planar pack_act_to_ah fallback"
        )

    for i in range(nl):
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
            # `normed` dies at the quant below; keep it above long-lived bufs.
            with b.frame.scope():
                normed = b.frame.alloc_bytes(C * H * 2, "n")
                ops.emit_rmsnorm_loop(b, normed, resid, in_g[i], C, H, cfg.rms_eps)
                emit_quant_u8_ah(b, act, normed, C, H)
            ah_qkv = act.resized(ah_act_bytes(C, H))
            sc_h = act.slice(ah_act_bytes(C, H), C * 4)
            pq, oq = lw[i]["q"]
            pk, ok = lw[i]["k"]
            pv, ov = lw[i]["v"]
            if use_deepk:
                # Peak: native DeepK dual-ACC → f16 RM (no AH transpose).
                # Row-blocked at one HMX mblock so i32 acc fits VTCM.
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
            mark(PROF_ROPE)

            # RoPE: one native op per tensor (full C), Q || K when pool free.
            def _rope_q(bb):
                ops.emit_rope(bb, q, q, rope, hd, qh, C)

            def _rope_k(bb):
                ops.emit_rope(bb, k, k, rope, hd, kvh, C)

            if C > 1:
                b.launch_group([(0, _rope_q), (1, _rope_k)])
            else:
                _rope_q(b)
                _rope_k(b)

            # Prefill SDPA path selection (REFFT_SDPA_PATH) — aligned with qwen3.
            # Scratch-f16 paths (fused_fp16 / flash_hmx / auto @ base_pos==0)
            # run SDPA **before** int8 kv_export so quant+DMA can overlap
            # o_proj/mlp. Runtime-base multi-chunk programs always use the
            # cache path (base_pos from IO; one reusable graph for all chunks).
            use_scratch_f16_sdpa = (
                (not runtime_base_pos)
                and base_pos == 0
                and sdpa_path
                in (
                    ops.SDPA_PATH_FUSED_FP16,
                    ops.SDPA_PATH_FLASH_HMX,
                    ops.SDPA_PATH_AUTO,
                )
            )

            kc, ks, vc, vs = cache_offsets(m, i)
            # Compile-time offset only for baked base_pos programs.
            kv_code_off = 0 if runtime_base_pos else (base_pos * kvw)
            kv_sc_off = 0 if runtime_base_pos else (base_pos * kvh * 4)
            # Runtime-base: byte offsets base_pos*row via index_last (decode style).
            ROWB, SCROWB, KVOFF, SCOFF = 15, 16, 17, 18
            if runtime_base_pos:
                b.load_gpr(ROWB, kvw)
                b.load_gpr(SCROWB, kvh * 4)
                b.gpr_mul(KVOFF, BASE_POS, ROWB)
                b.gpr_mul(SCOFF, BASE_POS, SCROWB)
            kq = b.frame.alloc_bytes(C * kvw + C * kvh * 4, "kq")
            vq = b.frame.alloc_bytes(C * kvw + C * kvh * 4, "vq")
            kv_export_pending = False

            def _emit_kv_quant_and_issue_dma() -> None:
                """Quant K||V (4-way row fan) then issue 4 DMA (no wait)."""
                ops.emit_kv_quant_u8_fan(b, kq, k, vq, v, C * kvh, hd)
                b.dma_async(
                    10, visa.io_ref(1, kc + kv_code_off, C * kvw), kq.resized(C * kvw)
                )
                if runtime_base_pos:
                    b.index_last(dst=KVOFF)
                b.dma_async(
                    11,
                    visa.io_ref(1, ks + kv_sc_off, C * kvh * 4),
                    kq.slice(C * kvw, C * kvh * 4),
                )
                if runtime_base_pos:
                    b.index_last(dst=SCOFF)
                b.dma_async(
                    12, visa.io_ref(1, vc + kv_code_off, C * kvw), vq.resized(C * kvw)
                )
                if runtime_base_pos:
                    b.index_last(dst=KVOFF)
                b.dma_async(
                    13,
                    visa.io_ref(1, vs + kv_sc_off, C * kvh * 4),
                    vq.slice(C * kvw, C * kvh * 4),
                )
                if runtime_base_pos:
                    b.index_last(dst=SCOFF)

            def _wait_kv_dma() -> None:
                b.dma_wait(10)
                b.dma_wait(11)
                b.dma_wait(12)
                b.dma_wait(13)

            if use_scratch_f16_sdpa:
                # Critical path: SDPA on resident f16 K/V (no cache yet).
                # flash_hmx is wrong for tiny C (golden short prompts) — fall
                # back to fused_fp16 when C < 32 (same gate as qwen3).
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
                    engine_timing=profile,
                )
                # Export for decode; DMA flies under o_proj/mlp.
                mark(PROF_KV_EXPORT)
                _emit_kv_quant_and_issue_dma()
                kv_export_pending = True
            else:
                # Int8 SDPA / multi-chunk: must materialize cache first.
                # Remap flash_hmx/auto to flash_i8 (default) over the same
                # int8 planes — fused_u8i8 VTCM grows with kv_len; flash is
                # O(1). REFFT_SDPA_CACHE=fused_u8i8 for A/B.
                mark(PROF_KV_EXPORT)
                _emit_kv_quant_and_issue_dma()
                _wait_kv_dma()
                mark(PROF_SDPA)
                cache_flash = _sdpa_cache_flash()
                if sdpa_path in (ops.SDPA_PATH_FLASH_HMX, ops.SDPA_PATH_AUTO):
                    # SmolVLM hd=64: flash_i8 requires hd%64==0 (ok). Prefer
                    # flash over fused_u8i8 for long multi-chunk prefill.
                    cache_path = (
                        ops.SDPA_PATH_FLASH_I8
                        if cache_flash
                        else ops.SDPA_PATH_FUSED_U8I8
                    )
                elif sdpa_path == ops.SDPA_PATH_FUSED_FP16 and (
                    runtime_base_pos or C > 1
                ):
                    # Multi-chunk / runtime-base always reads int8 cache;
                    # fused_fp16 dequant path is decode C=1 only.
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
                        engine_timing=profile,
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
                        engine_timing=profile,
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
                        engine_timing=profile,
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
                        i,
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
                    i,
                )
                ah_to_rm(proj, proj_ah, H)
            emit_residual_add(b, resid, resid, proj, C * H)
            # KV DMA stays in flight across o_proj + entire MLP (below).

        with b.frame.scope():
            mark(PROF_MLP_IN)
            act = b.frame.alloc_bytes(
                _u8_ah_bytes(H), "a_ah", align=visa.HMX_AH_KTILE_BYTES
            )
            with b.frame.scope():
                normed = b.frame.alloc_bytes(C * H * 2, "n")
                ops.emit_rmsnorm_loop(b, normed, resid, post_g[i], C, H, cfg.rms_eps)
                emit_quant_u8_ah(b, act, normed, C, H)
            ah_mlp = act.resized(ah_act_bytes(C, H))
            sc_h = act.slice(ah_act_bytes(C, H), C * 4)
            pg, og = lw[i]["gate"]
            pu, ou = lw[i]["up"]
            if use_deepk:
                # DeepK → f16 RM gate/up; silu·mul → AH quant → down.
                # Row-block at one HMX mblock so i32 acc fits 8 MiB VTCM.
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
                    i,
                )
                ah_to_rm(mlp, mlp_ah, H)
                emit_residual_add(b, resid, resid, mlp, C * H)
            # Drain KV DMA after layer compute so handles 10..13 free for next
            # layer / lm_head. Quant cost remains after SDPA; DMA is hidden.
            if kv_export_pending:
                _wait_kv_dma()

    mark(PROF_FINAL)
    if run_lm_head:
        _require_dsp_lm_meta(m)
        # TTFT path: only the **last** residual row needs final RMSNorm +
        # DSP lm_head argmax. Skip (C-1) rows of final RMS.
        last_in = resid.slice((C - 1) * H * 2, H * 2)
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
            ops.emit_lm_head_argmax(
                b,
                40,
                last,
                H,
                m.lm_page,
                m.lm_codes_off,
                m.lm_scale_off,
                cfg.vocab,
                LM_HEAD_TILE_ROWS,
                sideband_tile_major=True,
                scale_is_f32=True,
                nsum_off=m.lm_nsum_off,
                regs=(41, 42, 43),
                dma=(10, 11, 12, 13),
            )
        else:
            ops.emit_lm_head_argmax_vrmpy(
                b,
                40,
                last,
                H,
                m.lm_page,
                m.lm_codes_off,
                m.lm_scale_off,
                cfg.vocab,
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
        # Also dump last-token final hidden for host logits (overwrites last
        # resid row slot under pf_in).
        last_off = int(m.pf_in) + int(C - 1) * int(H) * 2
        b.dma_async(15, visa.io_ref(0, last_off, H * 2), last)
        b.dma_wait(15)
    else:
        # Intermediate prefill chunk: no token; leave residual for next chunk.
        y = b.frame.alloc_bytes(C * H * 2, "y")
        ops.emit_rmsnorm_loop(b, y, resid, final_g, C, H, cfg.rms_eps)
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
    return b.finish()


def build_decode_program(
    m: Layout, kv_tile: int = KV_TILE, profile: bool = False, profile_io_offset: int = 0
) -> bytes:
    """One-token decode program for all layers.

    Orchestration aligned with ``models.qwen3.modeling.build_decode_program``
    (DeepK dual-ACC only; no strip A/B, no unused AH buffers). Model-specific
    differences kept explicit:

    * no Q/K head RMSNorm (Llama / SmolVLM has none; Qwen3 does)
    * norms pack is ``in_g | post_g`` only (no q_g/k_g)
    * lm_head vocab/tile uses SmolVLM pack geometry
    * large KV capacity: prefer flash_i8 / fused_u8i8 over fused_fp16 dequant
      when full f16 pack would overflow VTCM

    When ``profile=True``, emit PROFILE_MARK around major stages and write
    aggregate counters (summed over all layers) into IO at
    ``profile_io_offset``. See :data:`PROF_NAMES`.
    """
    cfg = m.cfg
    H, hd, qh, I = cfg.hidden_pad, cfg.head_dim_pad, cfg.heads, cfg.intermediate_pad
    kvh = cfg.kv_heads  # native GQA (5 for SmolVLM); SDPA maps Q→KV via group
    qw, kvw = cfg.q_width_pad, cfg.kv_width_pad
    nl = m.layers
    b = visa.ProgramBuilder(8 << 20)
    use_tp = _use_decode_tp()
    use_mma = (not use_tp) and _use_mma()
    lw = m.local_weights(0)
    POS, KVOFF, ROWB, SCROWB, SCOFF = 14, 15, 16, 17, 18

    def mark(region: int) -> None:
        if profile:
            b.profile_mark(region)

    # SmolVLM: per layer in_g | post_g only (no q_g/k_g — model-specific).
    per = 2 * H * 2
    resid = b.frame.alloc_bytes(H * 2, "resid")
    rope = b.frame.alloc_bytes(hd * 2, "rope")
    norms = b.frame.alloc_bytes(nl * per + H * 2, "norms")
    # Decode silu LUT (same as qwen3): m=1 → one staging buffer.
    dc_silu_tbl = None
    dc_silu_stage = None
    if silu_lut_enabled():
        dc_silu_tbl = b.frame.alloc_bytes(
            ops.SOFTMAX_TABLE_BYTES, "dc_silu_lut", align=ops.SOFTMAX_TABLE_ALIGN
        )
        b.softmax_table_init(dc_silu_tbl, kind=1)
        dc_silu_stage = b.frame.alloc_bytes(
            ops.SILU_LUT_STAGE_BYTES, "dc_silu_stage", align=128
        )
    in_g = [norms.slice(i * per, H * 2) for i in range(nl)]
    post_g = [norms.slice(i * per + H * 2, H * 2) for i in range(nl)]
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
    b.load_gpr_f32(3, sdpa_softmax_scale(cfg.head_dim))
    # HMX config for SDPA A/B paths that need it (DeepK configures itself).
    hmx_cfg = b.frame.alloc_bytes(
        visa.HMX_CONFIG_BYTES, "hmx", align=visa.HMX_AH_KTILE_BYTES
    )
    b.hmx_setup(hmx_cfg)
    sdpa_path = ops.resolve_sdpa_path()
    exp2_tbl = None
    if sdpa_path == ops.SDPA_PATH_HMX_U8I8:
        exp2_tbl = b.frame.alloc_bytes(
            ops.SOFTMAX_TABLE_BYTES, "exp2", align=ops.SOFTMAX_TABLE_ALIGN
        )
        b.softmax_table_init(exp2_tbl)

    def _u8_ah_bytes_dc(kk: int) -> int:
        return ah_act_bytes(1, kk) + 4

    def linear_rm(out_rm_f16, ah_u8, sc, k, n, proj, i):
        """Decode: u8 AH x dual-interleaved WH-I4 -> f16 row-major.

        DeepK dual-ACC, the same schedule prefill runs, so both read one WH
        pack. It writes row-major directly (no AH→RM transpose).
        """
        page, off = lw[i][proj]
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

    if use_tp:
        raise RuntimeError("HMX AH decode rejects REFFT_LINEAR=tp")
    if not use_mma:
        raise RuntimeError("SmolVLM Tile-IR requires HMX (REFFT_LINEAR=hmx)")

    for i in range(nl):
        with b.frame.scope():
            normed = b.frame.alloc_bytes(H * 2, "n")
            act = b.frame.alloc_bytes(
                _u8_ah_bytes_dc(H), "a_ah", align=visa.HMX_AH_KTILE_BYTES
            )
            # No q_ah/k_ah/v_ah/o_ah/g_ah/u_ah — DeepK RM chain only (qwen3
            # be24fdd2: those eight AH buffers were allocated and never used).
            q = b.frame.alloc_bytes(qw * 2, "q")
            k = b.frame.alloc_bytes(kvw * 2, "k")
            v = b.frame.alloc_bytes(kvw * 2, "v")
            attn = b.frame.alloc_bytes(qw * 2, "attn")
            act2 = b.frame.alloc_bytes(
                _u8_ah_bytes_dc(qw), "a2_ah", align=visa.HMX_AH_KTILE_BYTES
            )
            proj = b.frame.alloc_bytes(H * 2, "o")
            mark(PROF_ATTN_IN)
            ops.emit_rmsnorm_loop(b, normed, resid, in_g[i], 1, H, cfg.rms_eps)
            emit_quant_u8_ah(b, act, normed, 1, H)
            ah_qkv = act.resized(ah_act_bytes(1, H))
            sc_h = act.slice(ah_act_bytes(1, H), 4)
            pq, oq = lw[i]["q"]
            pk, ok = lw[i]["k"]
            pv, ov = lw[i]["v"]
            # DeepK reads dual-interleaved pack prefill left on pin-all pages.
            mark(PROF_QKV_LIN)
            emit_linear_u8i4_deepk_dualacc(b, q, ah_qkv, sc_h, 1, H, qw, pq, oq)
            emit_linear_u8i4_deepk_dualacc(b, k, ah_qkv, sc_h, 1, H, kvw, pk, ok)
            emit_linear_u8i4_deepk_dualacc(b, v, ah_qkv, sc_h, 1, H, kvw, pv, ov)
            mark(PROF_ATTN_IN)
            # No emit_rmsnorm_heads — SmolVLM has no Q/K head norms.
            mark(PROF_ROPE)
            kq = b.frame.alloc_bytes(kvw + kvh * 4, "kq")
            vq = b.frame.alloc_bytes(kvw + kvh * 4, "vq")
            ops.emit_rope(b, q, q, rope, hd, qh, 1, threads=DECODE_EW_THREADS)
            ops.emit_rope(b, k, k, rope, hd, kvh, 1, threads=DECODE_EW_THREADS)
            ops.emit_kv_quant_u8_fan(
                b, kq, k, vq, v, kvh, hd, threads=DECODE_EW_THREADS
            )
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
            mark(PROF_SDPA)
            cap = m.kv_capacity
            # Decode SDPA path (qwen3 structure + SmolVLM capacity guard):
            # * flash_hmx/auto: flash_i8 when REFFT_SDPA_CACHE allows and
            #   hd%64==0 (SmolVLM always); else fused_u8i8 if hd>64 else
            #   fused_fp16 (qwen3).
            # * Large cap: fused_fp16 full dequant overflows VTCM → flash_i8
            #   or fused_u8i8 (product 4k+ KV).
            cache_flash = _sdpa_cache_flash()
            if sdpa_path in (ops.SDPA_PATH_FLASH_HMX, ops.SDPA_PATH_AUTO):
                if cache_flash and (hd % 64) == 0:
                    decode_sdpa_path = ops.SDPA_PATH_FLASH_I8
                elif hd > 64:
                    decode_sdpa_path = ops.SDPA_PATH_FUSED_U8I8
                else:
                    decode_sdpa_path = ops.SDPA_PATH_FUSED_FP16
            elif sdpa_path == ops.SDPA_PATH_FUSED_FP16 and hd > 64:
                decode_sdpa_path = (
                    ops.SDPA_PATH_FLASH_I8 if cache_flash else ops.SDPA_PATH_FUSED_U8I8
                )
            else:
                decode_sdpa_path = sdpa_path
            f16_kv_bytes = 2 * int(cap) * int(kvw) * 2
            long_kv = f16_kv_bytes > (3 << 20)
            if decode_sdpa_path == ops.SDPA_PATH_FUSED_FP16 and long_kv:
                decode_sdpa_path = (
                    ops.SDPA_PATH_FLASH_I8 if cache_flash else ops.SDPA_PATH_FUSED_U8I8
                )
            sdpa_thr = 4 if (kvh % 4) == 0 else max(1, min(4, kvh))
            if decode_sdpa_path in (ops.SDPA_PATH_FUSED_U8I8, ops.SDPA_PATH_FLASH_I8):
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
                    engine_timing=profile,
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
                    kv_tile=kv_tile,
                    base_pos_gpr=POS,
                    kv_capacity=cap,
                    k_scale=visa.io_ref(1, ks, cap * kvh * 4),
                    v_scale=visa.io_ref(1, vs, cap * kvh * 4),
                    hmx_config=hmx_cfg,
                    exp2_table=exp2_tbl,
                    path=decode_sdpa_path,
                    threads=sdpa_thr,
                    engine_timing=profile,
                )
            mark(PROF_O_PROJ)
            mark(PROF_O_QUANT)
            emit_quant_u8_ah(b, act2, attn, 1, qw)
            mark(PROF_O_LIN)
            linear_rm(
                proj,
                act2.resized(ah_act_bytes(1, qw)),
                act2.slice(ah_act_bytes(1, qw), 4),
                qw,
                H,
                "o",
                i,
            )
            mark(PROF_O_PROJ)
            emit_residual_add(b, resid, resid, proj, H, threads=DECODE_EW_THREADS)

            mark(PROF_MLP_IN)
            ops.emit_rmsnorm_loop(b, normed, resid, post_g[i], 1, H, cfg.rms_eps)
            emit_quant_u8_ah(b, act, normed, 1, H)
            ah_mlp = act.resized(ah_act_bytes(1, H))
            sc_h = act.slice(ah_act_bytes(1, H), 4)
            mlp = b.frame.alloc_bytes(H * 2, "m")
            mark(PROF_MLP_GATE_UP)
            pg, og = lw[i]["gate"]
            pu, ou = lw[i]["up"]
            # Same DeepK chain prefill MLP: RM gate/up → planar silu+quant
            # → pack AH → full-N down (one WH pack for both paths).
            gate_rm = b.frame.alloc_bytes(I * 2, "g_rm")
            up_rm = b.frame.alloc_bytes(I * 2, "u_rm")
            h_u8_p = b.frame.alloc_bytes(I + 4, "h_u8p")
            emit_linear_gate_up_u8i4_deepk(
                b, gate_rm, up_rm, ah_mlp, sc_h, 1, H, I, pg, og, pu, ou
            )
            mark(PROF_MLP_SILU)
            ops.emit_silu_mul_quant(
                b, h_u8_p, gate_rm, up_rm, 1, I, table=dc_silu_tbl, stage=dc_silu_stage
            )
            mark(PROF_MLP_DOWN)
            ah_down = b.frame.alloc_bytes(
                ah_act_bytes(1, I), "down_ah", align=visa.HMX_AH_KTILE_BYTES
            )
            mark(PROF_DOWN_PACK)
            b.pack_act_to_ah(ah_down, h_u8_p.resized(I), 1, I)
            mark(PROF_DOWN_LIN)
            linear_rm(mlp, ah_down, h_u8_p.slice(I, 4), I, H, "down", i)
            mark(PROF_MLP_DOWN)
            emit_residual_add(b, resid, resid, mlp, H, threads=DECODE_EW_THREADS)

    mark(PROF_FINAL)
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
            os.environ.get("REFFT_LMHEAD_COMPUTE_THREADS", str(LM_HEAD_COMPUTE_THREADS))
        ),
    )
    ops.emit_lm_head_argmax_vrmpy(
        b,
        40,
        y,
        H,
        m.lm_page,
        m.lm_codes_off,
        m.lm_scale_off,
        cfg.vocab,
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
    # Token at legacy dc_hidden_out; final RMSNorm hidden for host logits.
    b.dma_async(14, visa.io_ref(0, m.dc_hidden_out, 4), tok)
    b.dma_wait(14)
    if int(getattr(m, "dc_final_hidden", -1)) >= 0:
        b.dma_async(15, visa.io_ref(0, int(m.dc_final_hidden), H * 2), y)
        b.dma_wait(15)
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
    cfg: SmolVLMConfig,
    ids: Sequence[int],
    vision_tokens: np.ndarray | None = None,
    image_token_id: int | None = None,
) -> np.ndarray:
    """ids → f16 residual [T, H_pad]. Replace <image> slots with vision_tokens."""
    emb = pkg.f32("model.text_model.embed_tokens.weight")  # [V, H_native]
    Hp = cfg.hidden_pad
    Hn = cfg.hidden
    out = np.zeros((len(ids), Hp), dtype=np.float32)
    img_id = image_token_id if image_token_id is not None else cfg.image_token_id
    vi = 0
    for t, tid in enumerate(ids):
        tid = int(tid)
        if vision_tokens is not None and tid == img_id:
            if vi >= vision_tokens.shape[0]:
                raise ValueError("more <image> tokens than vision features")
            row = vision_tokens[vi]
            out[t, : min(Hn, row.shape[0])] = row[:Hn]
            vi += 1
        else:
            if tid < 0 or tid >= cfg.vocab:
                raise ValueError(f"token {tid} OOB")
            out[t, :Hn] = emb[tid]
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
    for l in range(m.layers):
        p = f"model.text_model.layers.{l}."
        for name in ("input_layernorm.weight", "post_attention_layernorm.weight"):
            g = rms_gamma_pad(pkg.f32(p + name), cfg.hidden, Hp)
            io[off : off + Hp * 2] = f32_to_f16_bits(g).tobytes()
            off += Hp * 2
    g = rms_gamma_pad(pkg.f32("model.text_model.norm.weight"), cfg.hidden, Hp)
    io[off : off + Hp * 2] = f32_to_f16_bits(g).tobytes()
    # Runtime multi-chunk: absolute KV start for the program (GPR load).
    struct.pack_into("<I", io, m.pf_base_pos, int(base_pos))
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
    rope = fill_rope_table(pos + 1, hdp, cfg.rope_theta, logical_head_dim=cfg.head_dim)
    io[m.dc_rope : m.dc_rope + hdp * 2] = rope[pos].tobytes()
    if norms_f16 is None:
        norms_f16 = pack_norm_gammas_f16(pkg, m)
    n_bytes = m.dc_in - m.dc_norms
    if len(norms_f16) != n_bytes:
        raise ValueError(f"norms blob {len(norms_f16)} != layout {n_bytes}")
    io[m.dc_norms : m.dc_norms + n_bytes] = norms_f16
    return bytes(io)


def pack_norm_gammas_f16(pkg: SafeTensorsRepo, m: Layout) -> bytes:
    """Pack all input/post/final RMSNorm γ as f16 (cached across decode steps)."""
    cfg = m.cfg
    Hp = cfg.hidden_pad
    parts: list[bytes] = []
    for l in range(m.layers):
        p = f"model.text_model.layers.{l}."
        for name in ("input_layernorm.weight", "post_attention_layernorm.weight"):
            g = rms_gamma_pad(pkg.f32(p + name), cfg.hidden, Hp)
            parts.append(f32_to_f16_bits(g).tobytes())
    g = rms_gamma_pad(pkg.f32("model.text_model.norm.weight"), cfg.hidden, Hp)
    parts.append(f32_to_f16_bits(g).tobytes())
    return b"".join(parts)


# ---------------------------------------------------------------------------
# Session: ResourceSession + VISA text model
# ---------------------------------------------------------------------------


class SmolVLMVisaModel:
    """Host-owned SmolVLM runner: pack text weights → VISA DSP, vision on host.

    Prefer constructing via :func:`create_model` (sets ``_weight_map``).
    """

    def __init__(self, *args, **kwargs) -> None:
        raise RuntimeError("use create_model(...)")

    def _ensure_vision(self) -> HostVisionEncoder:
        if self.vision is None:
            print("[smolvlm] load host vision encoder (full ViT)…", flush=True)
            self.vision = HostVisionEncoder(
                self.pkg, geometry_from_smolvlm_cfg(self.cfg)
            )
        return self.vision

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
    ) -> None:
        """Register decode + prefill program(s) for prompt length ``C``.

        Prefill is chunked by :func:`resolve_prefill_chunk` (default auto→128).
        Each chunk program uses the **real** length (tail not padded). Decode
        is bound once against full-prompt KV capacity.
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
        # Decode layout: full prompt + max_new KV capacity.
        lay = make_layouts(
            self.cfg, self.n_layers, C, self.max_new, kv_tokens=C + self.max_new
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
        # Multi-chunk: one reusable program per (chunk_len, run_lm_head) with
        # runtime base_pos (host writes pf_base_pos each Run). Avoids
        # registering O(C/chunk) graphs for long context.
        # Single-chunk: bake base_pos=0 (server auto-generate path).
        last_base, last_n = chunks[-1]
        multi = len(chunks) > 1
        self._pf_runtime_base = bool(multi)
        self._pf_layouts: dict[Any, Layout] = {}
        for base, n in chunks:
            is_last = base == last_base and n == last_n
            # Dedup key: multi uses (n, is_last); single keeps (base, n, is_last).
            key = (n, is_last) if multi else (base, n, is_last)
            if key in self._pf_progs:
                continue
            pf_lay = make_layouts(
                self.cfg, self.n_layers, n, self.max_new, kv_tokens=C + self.max_new
            )
            pf_lay.weights = weight_map
            self._apply_lm_meta(pf_lay)
            pf = build_prefill_program(
                pf_lay,
                n,
                base_pos=0 if multi else base,
                run_lm_head=is_last,
                runtime_base_pos=multi,
            )
            pid = self.sess.prog_register(
                pf, self.io_id, self.weight_ids, extras, retain=False
            )
            self._pf_progs[key] = pid
            self._pf_layouts[key] = pf_lay
            if is_last:
                self._pf_prog = pid
                self._pf_chunk_layout = pf_lay

        dc = build_decode_program(
            lay,
            profile=profile_decode,
            profile_io_offset=self._profile_io_offset if profile_decode else 0,
        )
        self._dc_prog = self.sess.prog_register(
            dc, self.io_id, self.weight_ids, extras, retain=True
        )
        self._pf_C = C
        self._dc_profiled = profile_decode
        n_pf = len(self._pf_progs)
        print(
            f"[smolvlm] registered prefill_chunks={len(chunks)} "
            f"progs={n_pf} runtime_base={multi} decode={len(dc)}B "
            f"C={C} chunk={chunk_sz} layers={lay.layers} "
            f"H={lay.hidden} hd={lay.head_dim}"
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
        self.sess.page_write(self.io_id, 0, dio[: self.layout.dc_in])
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
            us = 1e6 * c.cycles / QTIMER_HZ
            rows.append(
                {
                    "region": c.region,
                    "name": PROF_NAMES.get(c.region, str(c.region)),
                    "count": c.count,
                    "cycles": c.cycles,
                    "us": us,
                    "ms": us / 1000.0,
                    "pct": (100.0 * c.cycles / total_cyc) if total_cyc else 0.0,
                }
            )
        raw = self.sess.page_read(self.io_id, self.layout.dc_hidden_out, 4)
        tok = int(struct.unpack_from("<I", raw, 0)[0])
        return {
            "next_token": tok,
            "wall_ms": wall_s * 1000.0,
            "dsp_total_ms": 1e3 * total_cyc / QTIMER_HZ,
            "regions": rows,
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
            self.cfg, self.n_layers, C, self.max_new, kv_tokens=C + self.max_new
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
            pf_img, self.io_id, self.weight_ids, extras, retain=False
        )
        try:
            resid = embed_ids(self.pkg, self.cfg, list(prompt_ids))
            io = pack_prefill_io(self.pkg, pf_lay, resid, base_pos=0)
            if len(io) < self.io_bytes:
                io = io + b"\x00" * (self.io_bytes - len(io))
            z = b"\x00" * (PROF_SLOTS * visa.PROFILE_BYTES)
            self.sess.page_write(self.io_id, 0, io[: self.io_bytes])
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
            total_cyc = sum(c.cycles for c in counters)
            for c in counters:
                us = 1e6 * c.cycles / QTIMER_HZ
                rows.append(
                    {
                        "region": c.region,
                        "name": PROF_NAMES.get(c.region, str(c.region)),
                        "count": c.count,
                        "cycles": c.cycles,
                        "us": us,
                        "ms": us / 1000.0,
                        "pct": (100.0 * c.cycles / total_cyc) if total_cyc else 0.0,
                    }
                )
            raw = self.sess.page_read(self.io_id, pf_lay.pf_token_out, 4)
            tok = int(struct.unpack_from("<I", raw, 0)[0])
            dsp_ms = 1e3 * total_cyc / QTIMER_HZ
            return {
                "C": C,
                "first_token": tok,
                "wall_ms": wall_s * 1000.0,
                "dsp_total_ms": dsp_ms,
                "prefill_tok_s": (1000.0 * C / dsp_ms) if dsp_ms > 0 else 0.0,
                "regions": rows,
            }
        finally:
            try:
                self.sess.prog_drop(int(pid))
            except Exception:
                pass

    def _ensure_embed_page(self) -> int:
        """Upload f16[V][H_pad] embed table once for server-side auto-decode."""
        eid = getattr(self, "_embed_page_id", None)
        if eid is not None:
            return int(eid)
        emb = self.pkg.f32("model.text_model.embed_tokens.weight")  # [V, H]
        V, Hn = int(emb.shape[0]), int(emb.shape[1])
        Hp = self.cfg.hidden_pad
        if V != self.cfg.vocab:
            raise ValueError(f"embed vocab {V} != cfg {self.cfg.vocab}")
        pad = np.zeros((V, Hp), dtype=np.float32)
        pad[:, : min(Hn, Hp)] = emb[:, : min(Hn, Hp)]
        blob = f32_to_f16_bits(pad).tobytes()
        pid = self.sess.alloc_page(PageRole.WEIGHT, Access.READ_ONLY, len(blob))
        self.sess.page_write(pid, 0, blob)
        self.sess.page_map(pid)
        self._embed_page_id = pid
        print(
            f"[smolvlm] embed table page={pid} {len(blob) / 1e6:.1f} MB f16[{V},{Hp}]",
            flush=True,
        )
        return pid

    def generate(
        self,
        input_ids: Sequence[int],
        max_new_tokens: int | None = None,
        image_path: str | None = None,
    ) -> list[int]:
        """Prefill (chunked) + auto-decode; return generated ids (no prompt).

        Prefill is split by :func:`resolve_prefill_chunk` (default **auto→128**
        for best prefill tok/s). Each chunk uses its **real** length (tail not
        padded). Metrics reported:

        * **prefill tok/s** = ``C / prefill_s``
        * **decode tok/s**  = decode TPS (tokens after first)

        * Single chunk: server-owned prefill + decode (no per-token RPC).
        * Multi-chunk: host runs each prefill chunk, then decode loop.
        """
        max_new = max_new_tokens or self.max_new
        ids = list(input_ids)
        vision = None
        if image_path:
            ve = self._ensure_vision()
            t_vis = time.time()
            # Full ViT + HF preprocess when available (image splitting).
            fp = getattr(self, "fp_repo", None) or getattr(self, "repo", None)
            vision = ve.encode_path(
                image_path,
                fp_repo=str(fp) if fp else None,
                use_hf=True,
            )
            print(
                f"[smolvlm] vision tokens {vision.shape} "
                f"encode={time.time() - t_vis:.2f}s (ViT+connector)",
                flush=True,
            )

        C = len(ids)
        if C > self._max_prompt:
            raise ValueError(f"prompt {C} > max_prompt {self._max_prompt}")
        self.bind_programs(C, self._weight_map)
        embed_page = self._ensure_embed_page()
        chunk_sz = int(
            getattr(self, "_prefill_chunk_sz", 0) or resolve_prefill_chunk(C)
        )
        chunks = list(
            getattr(self, "_prefill_chunks", None) or prefill_chunk_plan(C, chunk_sz)
        )

        t0 = time.time()
        resid = embed_ids(self.pkg, self.cfg, ids, vision, self.cfg.image_token_id)
        norms_blob = pack_norm_gammas_f16(self.pkg, self.layout)
        self.sess.page_zero(self.cache_id)
        t_setup = time.time() - t0
        print(
            f"[smolvlm] generate setup {t_setup * 1000:.0f} ms  "
            f"C={C} chunk={chunk_sz} chunks={[(b, n) for b, n in chunks]} "
            f"max_new={max_new} dsp_lmhead=always",
            flush=True,
        )

        t_rpc0 = time.time()
        if len(chunks) == 1:
            # ---- Single chunk: server prefill + auto-decode ----
            base, n = chunks[0]
            assert base == 0 and n == C
            pf_lay = getattr(self, "_pf_chunk_layout", self.layout)
            io = pack_prefill_io(self.pkg, pf_lay, resid, base_pos=0)
            if len(io) < self.io_bytes:
                io = io + b"\x00" * (self.io_bytes - len(io))
            self.sess.page_write(self.io_id, 0, io[: self.io_bytes])
            res = self.sess.generate(
                self._pf_prog,
                self._dc_prog,
                self.io_id,
                max_new=max_new,
                eos_id=self.cfg.eos_token_id,
                prompt_len=C,
                pf_token_off=pf_lay.pf_token_out,
                dc_token_off=self.layout.dc_hidden_out,
                dc_pos_off=self.layout.dc_pos,
                dc_hidden_bytes=self.cfg.hidden_pad * 2,
                dc_rope_off=self.layout.dc_rope,
                embed_page=embed_page,
                hidden_pad=self.cfg.hidden_pad,
                head_dim_pad=self.cfg.head_dim_pad,
                rope_theta=float(self.cfg.rope_theta),
                logical_head_dim=self.cfg.head_dim,
                dc_norms_off=self.layout.dc_norms,
                norms_bytes=norms_blob,
            )
            t_rpc = time.time() - t_rpc0
            generated = list(res["tokens"])
            n_dec = int(res["decode_steps"])
            prefill_ms = float(res["prefill_ms"])
            prefill_tok_s = (1000.0 * C / prefill_ms) if prefill_ms > 0 else 0.0
            timing: dict[str, Any] = {
                "prompt_tokens": C,
                "new_tokens": len(generated),
                "ttft_ms": float(res["ttft_ms"]),
                "prefill_ms": prefill_ms,
                "prefill_tok_s": prefill_tok_s,
                "decode_ms": float(res["decode_ms"]),
                "decode_steps": n_dec,
                "ms_per_tok": float(res["ms_per_tok"]),
                "tps": float(res["tps"]),
                "decode_tok_s": float(res["tps"]),
                "client_rpc_ms": t_rpc * 1000.0,
                "mode": "server_auto_generate",
                "prefill_chunks": 1,
                "prefill_chunk_sz": chunk_sz,
            }
        else:
            # ---- Multi-chunk prefill (host) + server decode from first token ----
            prefill_ms = 0.0
            last_pf_lay = None
            last_pid = None
            runtime_base = bool(getattr(self, "_pf_runtime_base", False))
            for base, n in chunks:
                is_last = (base, n) == chunks[-1]
                key = (n, is_last) if runtime_base else (base, n, is_last)
                pid = self._pf_progs[key]
                pf_lay = (getattr(self, "_pf_layouts", {}) or {}).get(key)
                if pf_lay is None:
                    pf_lay = make_layouts(
                        self.cfg,
                        self.n_layers,
                        n,
                        self.max_new,
                        kv_tokens=C + self.max_new,
                    )
                    pf_lay.weights = self._weight_map
                    self._apply_lm_meta(pf_lay)
                chunk_resid = resid[base : base + n]
                # pack_prefill_io writes absolute base_pos into pf_base_pos for
                # runtime_base multi-chunk programs.
                io = pack_prefill_io(self.pkg, pf_lay, chunk_resid, base_pos=base)
                if len(io) < self.io_bytes:
                    io = io + b"\x00" * (self.io_bytes - len(io))
                self.sess.page_write(self.io_id, 0, io[: self.io_bytes])
                t_c0 = time.time()
                self.sess.prog_run(pid)
                prefill_ms += (time.time() - t_c0) * 1000.0
                last_pf_lay = pf_lay
                last_pid = pid
                # Progress: first/last always; otherwise every 8th chunk.
                chunk_i = 0
                for i, (b0, _) in enumerate(chunks):
                    if b0 == base:
                        chunk_i = i
                        break
                if len(chunks) <= 8 or is_last or base == 0 or (chunk_i % 8) == 0:
                    print(
                        f"[smolvlm] prefill chunk {chunk_i + 1}/{len(chunks)} "
                        f"base={base} n={n} "
                        f"{'lm_head' if is_last else 'no_lm'} "
                        f"{(time.time() - t_c0) * 1000:.1f} ms",
                        flush=True,
                    )
            assert last_pf_lay is not None and last_pid is not None
            # First token already produced by last chunk's lm_head.
            tok_raw = self.sess.page_read(self.io_id, last_pf_lay.pf_token_out, 4)
            first = int(struct.unpack_from("<I", tok_raw, 0)[0])
            ttft_ms = (time.time() - t_rpc0) * 1000.0
            # Install decode norms, then server-style decode via generate with
            # a no-op: re-use last prefill prog would re-run lm_head wrong.
            # Client decode loop (DSP prog_run) for remaining tokens.
            self.sess.page_write(self.io_id, self.layout.dc_norms, norms_blob)
            generated = [first]
            decode_ms = 0.0
            n_dec = 0
            token = first
            for step in range(max_new - 1):
                if token == self.cfg.eos_token_id:
                    break
                pos = C + step
                emb_off = token * self.cfg.hidden_pad * 2
                emb = self.sess.page_read(embed_page, emb_off, self.cfg.hidden_pad * 2)
                self.sess.page_write(self.io_id, 0, emb)
                self.sess.page_write(
                    self.io_id, self.layout.dc_pos, struct.pack("<I", pos)
                )
                rope = fill_rope_table(
                    pos + 1,
                    self.cfg.head_dim_pad,
                    self.cfg.rope_theta,
                    logical_head_dim=self.cfg.head_dim,
                )
                self.sess.page_write(
                    self.io_id, self.layout.dc_rope, rope[pos].tobytes()
                )
                t_d0 = time.time()
                self.sess.prog_run(self._dc_prog)
                decode_ms += (time.time() - t_d0) * 1000.0
                tb = self.sess.page_read(self.io_id, self.layout.dc_hidden_out, 4)
                token = int(struct.unpack_from("<I", tb, 0)[0])
                generated.append(token)
                n_dec += 1
            t_rpc = time.time() - t_rpc0
            ms_per = (decode_ms / n_dec) if n_dec > 0 else float("nan")
            tps = (1000.0 / ms_per) if n_dec > 0 and ms_per > 0 else 0.0
            prefill_tok_s = (1000.0 * C / prefill_ms) if prefill_ms > 0 else 0.0
            timing = {
                "prompt_tokens": C,
                "new_tokens": len(generated),
                "ttft_ms": float(ttft_ms),
                "prefill_ms": float(prefill_ms),
                "prefill_tok_s": float(prefill_tok_s),
                "decode_ms": float(decode_ms),
                "decode_steps": n_dec,
                "ms_per_tok": float(ms_per),
                "tps": float(tps),
                "decode_tok_s": float(tps),
                "client_rpc_ms": t_rpc * 1000.0,
                "mode": "multi_chunk_prefill",
                "prefill_chunks": len(chunks),
                "prefill_chunk_sz": chunk_sz,
            }

        self.last_timing = timing
        pf_s = float(timing.get("prefill_tok_s") or 0.0)
        print(
            f"[smolvlm] first_token={generated[0] if generated else -1}  "
            f"TTFT={timing['ttft_ms']:.1f} ms  "
            f"prefill={timing['prefill_ms']:.1f} ms  "
            f"prefill_tok/s={pf_s:.1f}",
            flush=True,
        )
        if C == PREFILL_CHUNK_MAX and len(chunks) == 1:
            delta = timing["ttft_ms"] - EXPECTED_TTFT_MS_CHUNK128
            print(
                f"[smolvlm] TTFT vs aspirational@{PREFILL_CHUNK_MAX}: "
                f"{timing['ttft_ms']:.1f} ms "
                f"(target ~{EXPECTED_TTFT_MS_CHUNK128:.0f}, "
                f"delta={delta:+.1f} ms)",
                flush=True,
            )
        if timing.get("decode_steps", 0) > 0:
            print(
                f"[smolvlm] decode {timing['decode_steps']} steps: "
                f"{timing['ms_per_tok']:.1f} ms/tok  "
                f"decode_tok/s={timing['tps']:.2f}  "
                f"(mode={timing['mode']}; "
                f"client_rpc={timing['client_rpc_ms']:.1f} ms)",
                flush=True,
            )
        dec_s = float(timing.get("tps") or 0.0)
        print(
            f"[smolvlm] metrics  prefill_tok/s={pf_s:.1f}  "
            f"decode_tok/s={dec_s:.2f}  "
            f"chunk={chunk_sz}  C={C}  "
            f"(targets pf≥{TARGET_PREFILL_TOK_S:.0f} dec≥{TARGET_DECODE_TOK_S:.0f})",
            flush=True,
        )
        print(
            f"[smolvlm] TTFT={timing['ttft_ms']:.1f} ms  "
            f"total_new={len(generated)}  ids={generated}",
            flush=True,
        )
        return generated

    def free(self) -> None:
        """Release every DSP program + page this model owns.

        Order matters: drop decode (retain pin-all) first so ~PagedPipeline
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
                print(f"[smolvlm] warn: prog_drop({pid}): {e}", flush=True)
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
                print(f"[smolvlm] warn: page_unmap({pid}): {e}", flush=True)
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
    layers: int = 2,
    max_prompt: int = 64,
    max_new: int = 16,
    quant_dir: str | None = None,
    repack: bool = False,
    force_repack: bool = False,
) -> SmolVLMVisaModel:
    """Factory: pack text WH-I4 from ``repo`` or weight-only PCQ ``quant_dir``.

    Prefer ``quant_dir`` (refft-quantize export). Dense norms / embed may still
    be read from ``repo`` if missing in the quant product (should be present).

    Packed WH-I4 + int8 lm_head pages are persisted on the **server** as
    ``page_N.bin`` + ``metadata.json`` (quant SHA-256, tensor name/layout/
    dtype/shape index). Default: try server bins first when metadata hash
    matches; pack+upload only on miss or ``force_repack=True``.
    ``repack=False`` is the default and means "prefer cache" (not "never pack").
    """
    m = SmolVLMVisaModel.__new__(SmolVLMVisaModel)
    m.cfg = SmolVLMConfig()
    m.n_layers = layers
    m.fp_repo = repo  # HF root for processor / chat template (vision)
    # Weight source: quant export dequants PCQ → f32 for WH-I4 repack.
    weight_root = quant_dir if quant_dir else repo
    meta = None
    if quant_dir:
        meta = os.path.join(quant_dir, "refft_quantization_metadata.json")
        if not os.path.isfile(meta):
            raise FileNotFoundError(meta)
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
    # KV is always allocated to **full** max_prompt capacity (multi-chunk
    # prefill writes slices into one shared KV page). Default arena floors
    # scale with that need; env REFFT_*_MB still overrides.
    kv_tokens = int(max_prompt) + int(max_new)
    kv_need = (
        make_layouts(m.cfg, layers, 1, max_new, kv_tokens=kv_tokens).kv_layer_bytes
        * layers
    )
    # Prefill IO is per-chunk only (not full ctx resid).
    io_tok = max_prefill_io_tokens(max_prompt)
    io_need = (
        make_layouts(m.cfg, layers, io_tok, max_new, kv_tokens=kv_tokens).pf_token_out
        + 4
        + PROFILE_IO_TAIL
    )
    cache_mb_default = max(64, (kv_need + (1 << 20) - 1) >> 20)
    io_mb_default = max(32, (io_need + (1 << 20) - 1) >> 20)
    # Scratch/VTCM arenas for ResourceSession (must set before first alloc).
    # Only apply when unset: re-config after first alloc throws on HTP.
    try:
        dev.runtime_config(
            native=int(os.environ.get("REFFT_NATIVE_MB", "32")) << 20,
            cache=int(os.environ.get("REFFT_CACHE_MB", str(cache_mb_default))) << 20,
            io=int(os.environ.get("REFFT_IO_MB", str(io_mb_default))) << 20,
        )
    except DeviceError as e:
        print(f"[smolvlm] runtime_config skipped: {e}", flush=True)
    m.sess = dev.session()
    m.max_new = max_new
    m._max_prompt = max_prompt
    m.vision = None
    m._pf_prog = None
    m._pf_progs: dict[tuple[int, int, bool], int] = {}
    m._dc_prog = None
    m._pf_C = 0
    m._prefill_chunks: list[tuple[int, int]] = []
    m._prompt_len = 0

    # DeepK dual-ACC (default ON) shares one dual-interleaved WH pack for
    # prefill + decode. Strip pack only when REFFT_VISA_LINEAR_DEEPK=0.
    wh_layout = "wh_dual" if prefill_linear_deepk_enabled() else "wh"
    cache_key = pack_cache_key(m.cfg, layers, weight_root, layout=wh_layout)
    m._pack_key = cache_key
    m._wh_layout = wh_layout
    loaded = None
    # Always prefer existing server bins unless forced to rebuild.
    if not force_repack:
        print(
            f"[smolvlm] try load server bins key={cache_key} layout={wh_layout}…",
            flush=True,
        )
        loaded = try_load_weight_bins(
            m.sess, key=cache_key, layers=layers, cfg=m.cfg, source=weight_root
        )

    if loaded is not None:
        m.weight_ids, lmap, lm_meta = loaded
        m._weight_map = lmap
        m._lm_meta = lm_meta
    else:
        if force_repack:
            print("[smolvlm] force_repack → pack + upload bins", flush=True)
        else:
            print("[smolvlm] cache miss → pack + upload bins", flush=True)
        print(
            f"[smolvlm] pack text WH-I4 layers={layers} "
            f"layout={wh_layout} from={'quant' if quant_dir else 'fp'}…",
            flush=True,
        )
        pages, lmap, lm_meta = pack_text_weights(m.pkg, m.cfg, layers, layout=wh_layout)
        m._weight_map = lmap
        m._lm_meta = lm_meta
        print(f"[smolvlm] packed {sum(len(p) for p in pages) / 1e6:.1f} MB", flush=True)
        m.weight_ids = []
        for blob in pages:
            pid = m.sess.alloc_page(PageRole.WEIGHT, Access.READ_ONLY, len(blob))
            m.sess.page_write(pid, 0, blob)
            m.sess.page_map(pid)
            m.weight_ids.append(pid)
        # Persist server bins for next run (best-effort).
        try:
            save_weight_bins(
                m.sess,
                pages,
                lmap,
                lm_meta,
                key=cache_key,
                layers=layers,
                cfg=m.cfg,
                source=weight_root,
            )
        except DeviceError as e:
            print(f"[smolvlm] warn: could not save server bins: {e}", flush=True)

    # Full-capacity KV for max_prompt (multi-chunk writes into this page).
    # Prefill IO window is only one chunk high (io_tok), not full ctx.
    m.layout = make_layouts(m.cfg, layers, io_tok, max_new, kv_tokens=kv_tokens)
    m.layout.weights = m._weight_map
    m.layout.lm_page = int(m._lm_meta["page"])
    m.layout.lm_codes_off = int(m._lm_meta["codes_off"])
    m.layout.lm_nsum_off = int(
        m._lm_meta.get(
            "nsum_off", m.layout.lm_codes_off + m.cfg.vocab * m.cfg.hidden_pad
        )
    )
    m.layout.lm_scale_off = int(m._lm_meta["scale_off"])
    payload = max(m.layout.pf_token_out + 4, m.layout.dc_in + m.cfg.hidden_pad * 2)
    # Profile counters live after the normal IO payload so profiling can be
    # enabled without reallocating pages mid-session.
    m._profile_io_offset = align_up(payload, 64)
    io_bytes = m._profile_io_offset + PROFILE_IO_TAIL
    cache_bytes = m.layout.kv_layer_bytes * layers
    print(
        f"[smolvlm] pages: max_prompt={max_prompt} io_tok={io_tok} "
        f"kv_cap={m.layout.kv_capacity} "
        f"cache={cache_bytes / (1 << 20):.1f} MiB "
        f"io={io_bytes / (1 << 20):.2f} MiB",
        flush=True,
    )
    m.io_id = m.sess.alloc_page(PageRole.IO, Access.READ_WRITE, io_bytes)
    m.cache_id = m.sess.alloc_page(PageRole.CACHE, Access.READ_WRITE, cache_bytes)
    m.sess.page_zero(m.cache_id)
    m.sess.page_map(m.io_id)
    m.sess.page_map(m.cache_id)
    m.io_bytes = io_bytes
    m._dc_profiled = False
    m.last_timing = {}
    m.last_dsp_profile = None
    return m
