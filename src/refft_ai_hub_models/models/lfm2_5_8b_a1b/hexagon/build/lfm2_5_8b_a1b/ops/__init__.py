# Copyright 2026 REFFT authors.
"""LFM2.5 VISA operators.

Shared / already-proven Tile-IR ops are **imported from** ``refft.hexagon.ops``
(same contract as qwen3 ``modeling.py``). LFM-only kernels live here:

* :mod:`lfm2_5_8b_a1b.ops.moe` — ``moe_router`` + ``fused_moe_experts`` / ``fused_moe`` (+ gate)
* :mod:`lfm2_5_8b_a1b.ops.short_conv` — hybrid short-conv mixer composition

New LFM ops must ship with a bench under ``models/lfm25/benches/`` before any
model wiring (see ``moe_bench.py``).
"""

from __future__ import annotations

from lfm2_5_8b_a1b.ops.moe import (  # noqa: F401
    emit_fused_moe,
    emit_fused_one_token_moe,
    emit_moe_block,
    emit_moe_topk_swiglu,
    emit_moe_topk_swiglu_u8,
    fused_moe_experts_topk_pack_bytes,
)
from lfm2_5_8b_a1b.ops.short_conv import (  # noqa: F401
    emit_short_conv_mixer,
)

# --- Re-export qwen3 / shared stack (do not fork) ---------------------------
from refft.hexagon.ops import (  # noqa: F401
    emit_lm_head_argmax,
    emit_lm_head_argmax_vrmpy,
    emit_quant_u8_ah,
    emit_residual_add,
    emit_rmsnorm,
    emit_rmsnorm_heads,
    emit_rope,
    emit_sdpa,
    emit_silu_mul_f16,
    resolve_sdpa_path,
)

# DeepK lives under qwen3.ops.linear (same path as qwen3/modeling.py).
from refft.hexagon.ops.linear.hmx_u8i4_deepk import (  # noqa: F401
    emit_linear_u8i4_deepk_dualacc,
)
from refft.hexagon.ops.linear.layout import (  # noqa: F401
    ah_act_bytes,
    deepk_tail_bytes,
)

__all__ = [
    "ah_act_bytes",
    "deepk_tail_bytes",
    "emit_lm_head_argmax",
    "emit_lm_head_argmax_vrmpy",
    "emit_linear_u8i4_deepk_dualacc",
    "emit_quant_u8_ah",
    "emit_residual_add",
    "emit_rmsnorm",
    "emit_rmsnorm_heads",
    "emit_rope",
    "emit_sdpa",
    "emit_silu_mul_f16",
    "resolve_sdpa_path",
    "emit_fused_moe",
    "emit_fused_one_token_moe",
    "emit_moe_block",
    "fused_moe_experts_topk_pack_bytes",
    "emit_moe_topk_swiglu",
    "emit_moe_topk_swiglu_u8",
    "emit_short_conv_mixer",
]
