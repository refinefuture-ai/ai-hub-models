# Copyright 2026 REFFT authors.
"""Qwen3 VISA operators — self-contained, **no** ``visa_ops`` / ``refft.hexagon.ops``.

Independent copy of the SmolVLM Tile-IR op stack (linear prefill/decode split,
quant AH, silu AH, flash/fused SDPA). Qwen3 program builders import only from
this package; never from ``models.smolvlm``.

Ops
---
* :mod:`qwen3_4b.ops.linear` — HMX MMA (prefill + decode schedules), HVX TP
* rmsnorm / rope / quant / silu_mul / sdpa / lm_head / residual / dump
"""

# One builder per operator, each owning its own solver, lives in refft.hexagon.ops
# (model-neutral). Re-exported so existing call sites keep working.
from refft.hexagon.ops import (  # noqa: F401
    Arena,
    Cap,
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
)

from qwen3_4b.ops.dump import emit_dump
from qwen3_4b.ops.linear import (
    HMX_ACC_ROWS,
    MAX_LAUNCH_THREADS,
    WH_TILE,
    WH_TILE_BYTES,
    LinearChainStep,
    LinearHmxU8I4Mma,
    LinearHmxU8I4MmaDecode,
    LinearHvxU8I4Tp,
    ah_act_bytes,
    ah_band_bytes,
    deepk_tail_bytes,
    dual_buffer_bytes,
    emit_linear_gate_up_u8i4,
    emit_linear_gate_up_u8i4_decode,
    emit_linear_qkv_u8i4,
    emit_linear_qkv_u8i4_decode,
    emit_linear_u8i4_chain,
    emit_linear_u8i4_mma,
    emit_linear_u8i4_mma_decode,
    emit_linear_u8i4_pair_async,
    emit_linear_u8i4_tp,
    first_strip_bytes,
    fused_ah_out_elems,
    resolve_hmx_nchunk,
    shared_slot_half_bytes,
)
from qwen3_4b.ops.linear_from_quant import emit_linear_u8i4_from_quant
from qwen3_4b.ops.lm_head import (
    emit_lm_head_argmax,
    emit_lm_head_argmax_vrmpy,
)
from qwen3_4b.ops.quant import (
    QUANT_AH_THREADS,
    QUANT_PLANAR_THREADS,
    emit_kv_quant_u8_fan,
    emit_quant_u8_ah,
    emit_quant_u8_per_token,
)
from qwen3_4b.ops.residual import RESIDUAL_THREADS, emit_residual_add
from qwen3_4b.ops.rmsnorm import (
    emit_rmsnorm,
    emit_rmsnorm_heads,
    emit_rmsnorm_loop,
)
from qwen3_4b.ops.rope import ROPE_THREADS, emit_rope
from qwen3_4b.ops.sdpa import (
    SDPA_FP16_THREADS,
    SDPA_PATH_AUTO,
    SDPA_PATH_F16_SCORES,
    SDPA_PATH_FLASH_HMX,
    SDPA_PATH_FLASH_I8,
    SDPA_PATH_FUSED_FP16,
    SDPA_PATH_FUSED_U8I8,
    SDPA_PATH_HMX_U8I8,
    SDPA_PATH_STEPS_F32,
    SOFTMAX_TABLE_ALIGN,
    SOFTMAX_TABLE_BYTES,
    SdpaRegs,
    emit_sdpa,
    emit_sdpa_hmx_u8i8,
    resolve_sdpa_path,
)
from qwen3_4b.ops.silu_mul import (
    SILU_LUT_STAGE_BYTES,
    SILU_MUL_QUANT_AH_THREADS,
    emit_silu_mul_f16,
    emit_silu_mul_quant,
    emit_silu_mul_quant_ah,
)

# Optional: heads-then-rope helper used by some benches (if present).
try:
    from qwen3_4b.ops.rmsnorm import emit_rmsnorm_heads_then_rope  # type: ignore
except ImportError:  # pragma: no cover
    emit_rmsnorm_heads_then_rope = None  # type: ignore

__all__ = [
    "emit_quant_u8_per_token",
    "emit_quant_u8_ah",
    "emit_kv_quant_u8_fan",
    "QUANT_AH_THREADS",
    "QUANT_PLANAR_THREADS",
    "emit_rmsnorm",
    "emit_rmsnorm_loop",
    "emit_rmsnorm_heads",
    "emit_rmsnorm_heads_then_rope",
    "emit_rope",
    "ROPE_THREADS",
    "emit_residual_add",
    "RESIDUAL_THREADS",
    "SILU_LUT_STAGE_BYTES",
    "emit_silu_mul_f16",
    "emit_silu_mul_quant",
    "emit_silu_mul_quant_ah",
    "SILU_MUL_QUANT_AH_THREADS",
    "emit_linear_u8i4_from_quant",
    "SdpaRegs",
    "SDPA_FP16_THREADS",
    "SDPA_PATH_AUTO",
    "SDPA_PATH_FUSED_FP16",
    "SDPA_PATH_FUSED_U8I8",
    "SDPA_PATH_FLASH_HMX",
    "SDPA_PATH_FLASH_I8",
    "SDPA_PATH_STEPS_F32",
    "SDPA_PATH_F16_SCORES",
    "SDPA_PATH_HMX_U8I8",
    "SOFTMAX_TABLE_BYTES",
    "SOFTMAX_TABLE_ALIGN",
    "emit_sdpa",
    "emit_sdpa_hmx_u8i8",
    "resolve_sdpa_path",
    "emit_dump",
    "emit_lm_head_argmax",
    "emit_lm_head_argmax_vrmpy",
    "WH_TILE",
    "WH_TILE_BYTES",
    "MAX_LAUNCH_THREADS",
    "ah_act_bytes",
    "ah_band_bytes",
    "deepk_tail_bytes",
    "OpBuilder",
    "Arena",
    "Cap",
    "LinearBuilder",
    "ElementwiseBuilder",
    "KvBuilder",
    "OpTable",
    "HMX_ACC_ROWS",
    "fused_ah_out_elems",
    "emit_linear_u8i4_mma",
    "emit_linear_u8i4_mma_decode",
    "emit_linear_qkv_u8i4",
    "emit_linear_qkv_u8i4_decode",
    "emit_linear_gate_up_u8i4",
    "emit_linear_gate_up_u8i4_decode",
    "emit_linear_u8i4_tp",
    "emit_linear_u8i4_chain",
    "emit_linear_u8i4_pair_async",
    "LinearChainStep",
    "dual_buffer_bytes",
    "first_strip_bytes",
    "shared_slot_half_bytes",
    "LinearHmxU8I4Mma",
    "LinearHmxU8I4MmaDecode",
    "LinearHvxU8I4Tp",
    "resolve_hmx_nchunk",
]
