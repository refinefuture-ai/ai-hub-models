# Copyright 2026 REFFT authors.
"""Qwen3 DeepK linear — thin re-export.

The DeepK dual-ACC linear family (deepk_dualacc / qkv_deepk / gate_up_deepk +
prefill gate) is consolidated in ``refft.hexagon.ops.linear.hmx_u8i4_deepk``,
built on ``refft.hexagon.ir.linear_u8i4_deepk_dualacc`` + ``ir.epilogue``. Every
model consumes that one op; this forwards. Call sites unchanged.
"""

from refft.hexagon.ops.linear.hmx_u8i4_deepk import (  # noqa: F401
    deepk_epi_threads,
    emit_linear_gate_up_u8i4_deepk,
    emit_linear_qkv_u8i4_deepk,
    emit_linear_u8i4_deepk_dualacc,
    prefill_linear_deepk_enabled,
)
