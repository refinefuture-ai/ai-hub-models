# Copyright 2026 REFFT authors.
"""qwen3 linear.layout — thin re-export of the shared canonical helper."""

from refft.hexagon.ops.linear import layout as _m  # noqa: F401

globals().update({k: getattr(_m, k) for k in dir(_m) if not k.startswith("__")})
