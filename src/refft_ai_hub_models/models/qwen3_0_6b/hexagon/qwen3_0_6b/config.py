# Copyright 2026 REFFT authors.
"""Qwen3-0.6B geometry + constants (shared by modeling / cli / benches).

Production shapes match HF Qwen3-0.6B. Modeling pads only when
needed for QUANT_ALIGN; native dims are already aligned.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Model geometry (Qwen3-0.6B)
# ---------------------------------------------------------------------------

HIDDEN = 1024
HEAD_DIM = 128
Q_HEADS = 16
KV_HEADS = 8
INTERMEDIATE = 3072
VOCAB = 151936
LAYERS = 28
RMS_EPS = 1e-6
ROPE_BASE = 1.0e6

Q_WIDTH = Q_HEADS * HEAD_DIM  # 2048
KV_WIDTH = KV_HEADS * HEAD_DIM  # 1024
GQA_GROUP = Q_HEADS // KV_HEADS  # 2

# WH-I4 tile edge
WH_TILE = 32
WH_TILE_BYTES = 512

# KV cache staging tile (capacity must be a multiple).
KV_TILE = 128

# Default chat prompt token ids for "Who are you?"
DEFAULT_PROMPT_IDS = [
    151644,
    872,
    198,
    15191,
    525,
    498,
    30,
    151645,
    198,
    151644,
    77091,
    198,
]

PROJ_ORDER = ("q", "k", "v", "o", "gate", "up", "down")

MAX_HVX_THREADS = 4
# Must divide Qwen3 N-dims (H=1024, I=3072, qw=2048) and KV work (kvh=8).
# thr=3 leaves uneven shards and diverges from thr=2/4 golden sequence.
DECODE_TP_THREADS = 4
DECODE_LINEAR_ENGINE = "hmx"


def kv_capacity(prompt_len: int, new_tokens: int, tile: int = KV_TILE) -> int:
    """Round capacity up to a multiple of ``tile``."""
    need = prompt_len + new_tokens
    if need <= 0:
        return tile
    return ((need + tile - 1) // tile) * tile
