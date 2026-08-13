# Copyright 2026 REFFT authors.
"""smolvlm view of the shared quant ops.

This module was a byte-identical fork of the other model
one, headed "no visa_ops / refft.hexagon.ops". The op has no model coupling --
only refft.visa -- so it now lives in refft.hexagon.ops and this re-exports it.
Call sites are unchanged; a fix here reaches every model instead of one.
"""

from refft.hexagon.ops.quant import (  # noqa: F401
    QUANT_AH_THREADS,
    QUANT_PLANAR_THREADS,
    emit_kv_quant_u8_fan,
    emit_quant_u8_ah,
    emit_quant_u8_per_token,
)
