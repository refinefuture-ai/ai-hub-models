# Copyright 2026 REFFT authors.
"""smolvlm linear.hmx_u8i4_deepk — thin re-export of the shared canonical op.

Consolidated in refft.hexagon.ops.linear.hmx_u8i4_deepk (the shipping core; device A/B on
213 picked it over the Stage-3a baseline). Models consume the one shared op.
"""

from refft.hexagon.ops.linear import hmx_u8i4_deepk as _m  # noqa: F401

globals().update({k: getattr(_m, k) for k in dir(_m) if not k.startswith("__")})
