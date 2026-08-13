# Copyright 2026 REFFT authors.
"""SmolVLM2 on VISA (Python debug path).

Visa modeling is imported lazily so pure-torch helpers (``torch_cli``,
``torch_quant_ops``) work without a built ``refft.visa`` extension.
"""

from typing import Any

__all__ = [
    "SmolVLMConfig",
    "SmolVLMVisaModel",
    "build_prefill_program",
    "build_decode_program",
    "create_model",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from smolvlm2 import modeling_smolvlm as _m

        return getattr(_m, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
