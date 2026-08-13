# Copyright 2026 REFFT authors.
"""GLM-4.6V-Flash text decoder geometry (shared by modeling / cli / benches).

Matches HF ``ZhipuAI/GLM-4.6V-Flash`` text_config. Modeling pads only for
QUANT_ALIGN / WH-I4 tile constraints when needed.

Device default for this model is **10.10.0.213** (never 151).
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Device (explicit — do not inherit 151 defaults from other models)
# ---------------------------------------------------------------------------

DEFAULT_VISA_HOST = "10.10.0.213"
DEFAULT_VISA_PORT = 5599
DEFAULT_REMOTE_USER_HOST = "root@10.10.0.213"
DEFAULT_SSH_PASSWORD = "oelinux123"  # only for scripts that must scp to 213

# ---------------------------------------------------------------------------
# Model geometry (GLM-4.6V-Flash text)
# ---------------------------------------------------------------------------

HIDDEN = 4096
HEAD_DIM = 128
Q_HEADS = 32
KV_HEADS = 2
INTERMEDIATE = 13696
VOCAB = 151552
LAYERS = 40
RMS_EPS = 1e-5
ROPE_BASE = 500_000.0
# partial_rotary_factor=0.5 → rotary dims = 64 of 128 (text path uses
# half-split table with logical_head_dim = HEAD_DIM * factor).
PARTIAL_ROTARY_FACTOR = 0.5
ROTARY_DIM = int(HEAD_DIM * PARTIAL_ROTARY_FACTOR)  # 64

Q_WIDTH = Q_HEADS * HEAD_DIM  # 4096
KV_WIDTH = KV_HEADS * HEAD_DIM  # 256
GQA_GROUP = Q_HEADS // KV_HEADS  # 16

WH_TILE = 32
WH_TILE_BYTES = 512
KV_TILE = 128

# Legacy fixed break (kept for env override docs). Pack is capacity-fill to
# PAGE_LIMIT (~1 GiB); ~10 WH-I4 layers ≈ 976 MiB ≥ PAGE_SOFT_MIN (960 MiB).
LAYERS_PER_PART = 10

PROJ_ORDER = ("q", "k", "v", "o", "gate", "up", "down")

MAX_HVX_THREADS = 4
DECODE_TP_THREADS = 4
DECODE_LINEAR_ENGINE = "hmx"

# Quant product: size-first almost-all W4 (≤5 GiB). Quality-first e2e-KL
# export remains at GLM-4.6V-Flash-W4DA16 (~7.2 GiB).
DEFAULT_QUANT_DIR = "/workspace/research/tmp/GLM-4.6V-Flash-W4DA16-PERF"
DEFAULT_FP_REPO = "/workspace/research/projects/reft-ai/models/ZhipuAI/GLM-4.6V-Flash"


def kv_capacity(prompt_len: int, new_tokens: int, tile: int = KV_TILE) -> int:
    need = prompt_len + new_tokens
    if need <= 0:
        return tile
    return ((need + tile - 1) // tile) * tile
