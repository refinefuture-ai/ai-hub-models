# Copyright 2026 REFFT authors.
"""LFM2.5-VL-3B VISA package for refft-hexagon.

* ``config``   — geometry constants (text + SigLIP2)
* ``modeling`` — layout / pack / prefill+decode via ``refft.hexagon.ops``
* ``vision_encoder`` — host SigLIP2 + gelu projector (debug ``--image``)
* ``cli``      — inference entry (``python -m lfm2_5_vl_3b.cli``)

Official TTFT / TPOT / TPS come from ``sess.generate``.
"""

from lfm2_5_vl_3b.config import (  # noqa: F401
    DEFAULT_PROMPT_IDS,
    HEAD_DIM,
    HIDDEN,
    IMAGE_TOKEN_ID,
    INTERMEDIATE,
    KV_HEADS,
    Q_HEADS,
    RMS_EPS,
)
from lfm2_5_vl_3b.modeling import (  # noqa: F401
    DEFAULT_LINEAR_MODE,
    PREFILL_CHUNK,
    Qwen3Config,
    Qwen3VisaModel,
    build_decode_program,
    build_prefill_program,
    create_model,
    resolve_prefill_chunk,
)

__all__ = [
    "DEFAULT_PROMPT_IDS",
    "DEFAULT_LINEAR_MODE",
    "PREFILL_CHUNK",
    "HIDDEN",
    "IMAGE_TOKEN_ID",
    "HEAD_DIM",
    "Q_HEADS",
    "KV_HEADS",
    "INTERMEDIATE",
    "RMS_EPS",
    "Qwen3Config",
    "Qwen3VisaModel",
    "build_decode_program",
    "build_prefill_program",
    "create_model",
    "resolve_prefill_chunk",
]
