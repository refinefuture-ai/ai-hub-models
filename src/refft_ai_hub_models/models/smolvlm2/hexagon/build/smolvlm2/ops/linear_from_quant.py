# Copyright 2026 REFFT authors.
"""smolvlm linear_from_quant — thin re-export of the shared canonical op."""

import refft.hexagon.ops.linear.linear_from_quant as _m  # noqa: F401

globals().update({k: getattr(_m, k) for k in dir(_m) if not k.startswith("__")})
