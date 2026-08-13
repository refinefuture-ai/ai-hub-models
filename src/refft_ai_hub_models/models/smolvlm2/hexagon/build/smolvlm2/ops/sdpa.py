# Copyright 2026 REFFT authors.
"""SmolVLM SDPA — thin re-export.

The unified SDPA (free-function dispatcher `emit_sdpa` — the superset that
parameterizes `causal` for text and vision, `resolve_sdpa_path`, `SdpaRegs`,
the TP-sharded fused/flash emitters and `SDPA_PATH_*` constants) lives in
``refft.hexagon.ops.sdpa``, built on the refft.hexagon.ir SDPA kernels. Every
model consumes that one op; this module forwards. Call sites are unchanged.
"""

from refft.hexagon.ops.sdpa import (  # noqa: F401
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
