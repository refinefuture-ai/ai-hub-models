# Copyright 2026 REFFT authors.
"""SmolVLM VISA operators — self-contained, **no** ``visa_ops`` / ``refft.hexagon.ops``.

All program composition for the text decoder lives here and is built only on
:mod:`refft.visa` (ProgramBuilder / ISA). Prefer these symbols from modeling
and benches; never import ``visa_ops`` from SmolVLM code.

Ops
---
* :mod:`smolvlm2.ops.linear` — HMX dual-buffer MMA, DeepK dual-ACC, HVX TP
* rmsnorm / rope / quant / silu_mul / sdpa / lm_head / dump
* vision helpers: layernorm / gelu / bias

Benches under ``models/smolvlm/benches`` drive per-op optimization against
real SmolVLM workloads (dtype + shapes) before full-model TTFT/TPS.
"""

from smolvlm2.ops.bias import emit_bias_add_f16
from smolvlm2.ops.dump import emit_dump
from smolvlm2.ops.gelu import emit_gelu_f16, emit_gelu_f32
from smolvlm2.ops.layernorm import (
    emit_layernorm,
    emit_layernorm_loop,
    pack_affine_f16,
)
from smolvlm2.ops.linear import (
    HMX_ACC_ROWS,
    MAX_LAUNCH_THREADS,
    WH_TILE,
    WH_TILE_BYTES,
    LinearHmxU8I4Mma,
    LinearHvxU8I4Tp,
    ah_act_bytes,
    ah_band_bytes,
    deepk_tail_bytes,
    emit_linear_gate_up_u8i4,
    emit_linear_gate_up_u8i4_decode,
    emit_linear_gate_up_u8i4_deepk,
    emit_linear_qkv_u8i4,
    emit_linear_qkv_u8i4_decode,
    emit_linear_qkv_u8i4_deepk,
    emit_linear_u8i4_deepk_dualacc,
    emit_linear_u8i4_mma,
    emit_linear_u8i4_mma_decode,
    emit_linear_u8i4_pair_async,
    emit_linear_u8i4_tp,
    fused_ah_out_elems,
    prefill_linear_deepk_enabled,
)
from smolvlm2.ops.linear_from_quant import emit_linear_u8i4_from_quant
from smolvlm2.ops.lm_head import (
    emit_lm_head_argmax,
    emit_lm_head_argmax_vrmpy,
)
from smolvlm2.ops.quant import (
    QUANT_AH_THREADS,
    QUANT_PLANAR_THREADS,
    emit_kv_quant_u8_fan,
    emit_quant_u8_ah,
    emit_quant_u8_per_token,
)
from smolvlm2.ops.residual import RESIDUAL_THREADS, emit_residual_add
from smolvlm2.ops.rmsnorm import (
    emit_rmsnorm,
    emit_rmsnorm_heads,
    emit_rmsnorm_loop,
)
from smolvlm2.ops.rope import ROPE_THREADS, emit_rope
from smolvlm2.ops.sdpa import (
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
from smolvlm2.ops.silu_mul import (
    SILU_LUT_STAGE_BYTES,
    SILU_MUL_QUANT_AH_THREADS,
    emit_silu_mul_f16,
    emit_silu_mul_quant,
    emit_silu_mul_quant_ah,
)

__all__ = [
    "emit_quant_u8_per_token",
    "emit_quant_u8_ah",
    "emit_kv_quant_u8_fan",
    "QUANT_AH_THREADS",
    "QUANT_PLANAR_THREADS",
    "emit_rmsnorm",
    "emit_rmsnorm_loop",
    "emit_rmsnorm_heads",
    "emit_layernorm",
    "emit_layernorm_loop",
    "pack_affine_f16",
    "emit_gelu_f16",
    "emit_gelu_f32",
    "emit_bias_add_f16",
    "emit_rope",
    "ROPE_THREADS",
    "emit_residual_add",
    "RESIDUAL_THREADS",
    "emit_silu_mul_quant",
    "emit_silu_mul_quant_ah",
    "emit_silu_mul_f16",
    "SILU_MUL_QUANT_AH_THREADS",
    "SILU_LUT_STAGE_BYTES",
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
    "HMX_ACC_ROWS",
    "MAX_LAUNCH_THREADS",
    "ah_act_bytes",
    "ah_band_bytes",
    "deepk_tail_bytes",
    "fused_ah_out_elems",
    "emit_linear_u8i4_mma",
    "emit_linear_u8i4_mma_decode",
    "emit_linear_u8i4_tp",
    "emit_linear_u8i4_pair_async",
    "emit_linear_qkv_u8i4",
    "emit_linear_qkv_u8i4_decode",
    "emit_linear_gate_up_u8i4",
    "emit_linear_gate_up_u8i4_decode",
    "prefill_linear_deepk_enabled",
    "emit_linear_u8i4_deepk_dualacc",
    "emit_linear_qkv_u8i4_deepk",
    "emit_linear_gate_up_u8i4_deepk",
    "LinearHmxU8I4Mma",
    "LinearHvxU8I4Tp",
]
