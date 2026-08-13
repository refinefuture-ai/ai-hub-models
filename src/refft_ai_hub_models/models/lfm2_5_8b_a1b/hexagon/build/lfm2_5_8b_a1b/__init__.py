# Copyright 2026 REFFT authors.
"""LFM2.5-8B-A1B Python orchestration package (VISA / visa_server only).

* ``config``   — hybrid geometry constants and ``Lfm25Config``
* ``weights``  — mmap'd safetensors reader (int8 / ufixed4x2 / bf16)
* ``modeling`` — VISA engine path (prefill/decode programs + create_model)
* ``cli``      — inference entry (``python -m lfm2_5_8b_a1b.cli`` → DSP)
"""

from lfm2_5_8b_a1b.config import (  # noqa: F401
    DEFAULT_PROMPT_IDS,
    EOS_TOKEN_ID,
    HIDDEN,
    NUM_LAYERS,
    Lfm25Config,
    is_attention,
    is_moe,
)

__all__ = [
    "DEFAULT_PROMPT_IDS",
    "EOS_TOKEN_ID",
    "HIDDEN",
    "NUM_LAYERS",
    "Lfm25Config",
    "is_attention",
    "is_moe",
]
