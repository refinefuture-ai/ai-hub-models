# Copyright 2026 REFFT authors.
"""Qwen3-1.7B VISA package for refft-hexagon vm.

* ``config``   — geometry constants
* ``modeling`` — layout / pack / prefill+decode via ``refft.hexagon.ops``
* ``cli``      — inference entry (``python -m qwen3_1_7b.cli``)

Official TTFT / TPOT / TPS come from ``sess.generate``.
"""

from qwen3_1_7b.config import (  # noqa: F401
    DEFAULT_PROMPT_IDS,
    HEAD_DIM,
    HIDDEN,
    INTERMEDIATE,
    KV_HEADS,
    Q_HEADS,
    RMS_EPS,
)
from qwen3_1_7b.modeling import (  # noqa: F401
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
