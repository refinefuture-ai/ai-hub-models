# Copyright 2026 REFFT authors.
"""qwen3 hmx_u8i4_deepk_tp — thin re-export of the shared canonical op."""

import refft.hexagon.ops.linear.hmx_u8i4_deepk_tp as _m  # noqa: F401

globals().update({k: getattr(_m, k) for k in dir(_m) if not k.startswith("__")})
