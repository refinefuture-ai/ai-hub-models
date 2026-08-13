# Copyright 2026 REFFT authors.
"""Qwen3 HMX u8×i4 MMA linear — thin re-export.

Consolidated in ``refft.hexagon.ops.linear.hmx_u8i4_mma`` (the shipping core;
a device A/B on 213 measured it ~2x faster than the earlier Stage-3a baseline).
Every model consumes that one op; this forwards.
"""

from refft.hexagon.ops.linear.hmx_u8i4_mma import (  # noqa: F401
    LinearHmxU8I4Mma,
    LinearHmxU8I4MmaDecode,
    emit_linear_gate_up_u8i4,
    emit_linear_gate_up_u8i4_decode,
    emit_linear_pair_interleaved,
    emit_linear_qkv_u8i4,
    emit_linear_qkv_u8i4_decode,
    emit_linear_u8i4_mma,
    emit_linear_u8i4_mma_decode,
    plan_optimal_nchunk,
    resolve_hmx_nchunk,
)
