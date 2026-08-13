# Copyright 2026 REFFT authors.
"""GLM-4.6V SDPA — thin re-export.

The unified SDPA lives in ``refft.hexagon.ops.sdpa`` (the superset:
causal-parameterized text+vision, on the refft.hexagon.ir SDPA kernels). GLM's
default-path preference (fused_fp16 for GQA 32/2 correctness) is passed at the
call site via ``resolve_sdpa_path(default=SDPA_PATH_FUSED_FP16)`` — a model
config, not an operator fork. This module forwards; call sites unchanged.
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
