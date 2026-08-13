# Copyright 2026 REFFT authors.
"""GLM-4.6V-Flash on VISA (Python): W4DA16 weights + Qwen3-style TP programs.

* Quantize / eval: ``scripts/`` + ``tools/quantization/refft-quantize``
* Device CLI: ``python -m glm46v.cli --host 10.10.0.213`` (never 151)
"""

from typing import Any

__all__ = [
    "Glm46vConfig",
    "Glm46vVisaModel",
    "create_model",
    "DEFAULT_VISA_HOST",
    "DEFAULT_QUANT_DIR",
]


def __getattr__(name: str) -> Any:
    if name in ("Glm46vConfig", "Glm46vVisaModel", "create_model"):
        from glm46v import modeling as _m

        return getattr(_m, name)
    if name in ("DEFAULT_VISA_HOST", "DEFAULT_QUANT_DIR"):
        from glm46v import config as _c

        return getattr(_c, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
