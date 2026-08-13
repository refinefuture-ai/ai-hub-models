# Copyright 2026 REFFT authors.
"""Qwen3 VISA package — SmolVLM-style modeling (independent ops copy).

* ``config``   — geometry constants
* ``ops``      — tile emitters (independent copy of SmolVLM stack)
* ``modeling`` — Layout / pack / prefill+decode programs / create_model
* ``cli``      — inference entry (``python -m qwen3_4b.cli``)
"""

from qwen3_4b.config import (  # noqa: F401
    DEFAULT_PROMPT_IDS,
    HEAD_DIM,
    HIDDEN,
    INTERMEDIATE,
    KV_HEADS,
    Q_HEADS,
    RMS_EPS,
)
from qwen3_4b.modeling import (  # noqa: F401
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
