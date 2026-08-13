# Copyright 2026 REFFT authors.
"""Qwen3 HVX u8×i4 tensor-parallel linear — thin re-export.

Consolidated in ``refft.hexagon.ops.linear.hvx_u8i4_tp`` (the shipping core; a
device A/B on 213 measured it faster than the Stage-3a baseline on every decode
projection). Every model consumes that one op; this forwards.
"""

from refft.hexagon.ops.linear.hvx_u8i4_tp import (  # noqa: F401
    MAX_LAUNCH_THREADS,
    LinearChainStep,
    LinearHvxU8I4Tp,
    dual_buffer_bytes,
    emit_linear_u8i4_chain,
    emit_linear_u8i4_pair_async,
    emit_linear_u8i4_tp,
    emit_xop_prefetch,
    first_strip_bytes,
    shard_n_tiles,
    shared_slot_half_bytes,
)
