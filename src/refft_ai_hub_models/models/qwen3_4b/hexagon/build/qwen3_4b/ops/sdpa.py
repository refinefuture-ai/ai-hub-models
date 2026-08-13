# Copyright 2026 REFFT authors.
"""Qwen3 SDPA — thin re-export.

The implementation (free-function dispatcher `emit_sdpa`, `resolve_sdpa_path`,
`SdpaRegs`, the TP-sharded fused/flash emitters and `SDPA_PATH_*` constants)
was promoted verbatim into ``refft.hexagon.ops.sdpa`` so every model shares one
home. This module forwards; call sites are unchanged.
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
