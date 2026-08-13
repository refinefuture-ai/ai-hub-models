# Copyright 2026 REFFT authors.
"""smolvlm view of the shared silu_mul ops.

Reconciled onto the qwen3 implementation (the superset) and moved to
refft.hexagon.ops. Call sites are unchanged.
"""

from refft.hexagon.ops.silu_mul import (  # noqa: F401
    SILU_LUT_STAGE_BYTES,
    SILU_LUT_STAGE_VECS,
    SILU_MUL_QUANT_AH_THREADS,
    emit_silu_mul_f16,
    emit_silu_mul_quant,
    emit_silu_mul_quant_ah,
)
