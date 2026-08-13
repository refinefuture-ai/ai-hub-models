# Copyright 2026 REFFT authors.
"""LFM2.5-2.6B geometry + constants (shared by modeling / cli / benches).

Production shapes match HF LiquidAI/LFM2.5-2.6B. Hybrid decoder: 22
double-gated short-conv mixers + 8 GQA layers, dense SwiGLU on every layer.
Native dims are QUANT_ALIGN-aligned (H=2048, I=10752); head_dim stays 64.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Model geometry (LiquidAI/LFM2.5-2.6B)
# ---------------------------------------------------------------------------

HIDDEN = 2048
HEAD_DIM = 64
Q_HEADS = 32
KV_HEADS = 8
INTERMEDIATE = 10752
VOCAB = 128000
LAYERS = 30
RMS_EPS = 1e-5
ROPE_BASE = 1.0e7
CONV_L_CACHE = 3

Q_WIDTH = Q_HEADS * HEAD_DIM  # 2048
KV_WIDTH = KV_HEADS * HEAD_DIM  # 512
GQA_GROUP = Q_HEADS // KV_HEADS  # 4
CONV_IN_PROJ_ROWS = 3 * HIDDEN  # 6144

BOS_TOKEN_ID = 124894
EOS_TOKEN_ID = 124900  # <|im_end|>
PAD_TOKEN_ID = 124893

# config.json "layer_types"
LAYER_TYPES: tuple[str, ...] = (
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
assert len(LAYER_TYPES) == LAYERS

ATTENTION_LAYERS: tuple[int, ...] = tuple(
    i for i, t in enumerate(LAYER_TYPES) if t == "full_attention"
)
CONV_LAYERS: tuple[int, ...] = tuple(
    i for i, t in enumerate(LAYER_TYPES) if t == "conv"
)

# WH-I4 tile edge
WH_TILE = 32
WH_TILE_BYTES = 512

# KV cache staging tile (capacity must be a multiple).
KV_TILE = 128

# "Who are you?" with the LFM2.5 chat template (bos / im_start / im_end).
DEFAULT_PROMPT_IDS = [
    124894,
    124899,
    5922,
    207,
    16907,
    437,
    509,
    39,
    124900,
    207,
    124899,
    63514,
    207,
]

# Packed WH-I4 keys. Attention layers use q/k/v/o; conv layers use in/out.
PROJ_ORDER = ("q", "k", "v", "o", "gate", "up", "down")
CONV_PROJ_ORDER = ("in_proj", "out_proj", "gate", "up", "down")

MAX_HVX_THREADS = 4
# Must divide LFM N-dims (H=2048, I=10752, qw=2048) and KV work (kvh=8).
DECODE_TP_THREADS = 4
DECODE_LINEAR_ENGINE = "hmx"


def is_attention(layer: int) -> bool:
    return LAYER_TYPES[int(layer)] == "full_attention"


def conv_slot(layer: int) -> int:
    """History-ring slot for a conv layer, or -1 for attention."""
    if LAYER_TYPES[int(layer)] != "conv":
        return -1
    return sum(1 for t in LAYER_TYPES[: int(layer)] if t == "conv")


def attn_slot(layer: int) -> int:
    """KV-cache slot for an attention layer, or -1 for conv."""
    if LAYER_TYPES[int(layer)] != "full_attention":
        return -1
    return sum(1 for t in LAYER_TYPES[: int(layer)] if t == "full_attention")


def kv_capacity(prompt_len: int, new_tokens: int, tile: int = KV_TILE) -> int:
    """Round capacity up to a multiple of ``tile``."""
    need = prompt_len + new_tokens
    if need <= 0:
        return tile
    return ((need + tile - 1) // tile) * tile
