# Copyright 2026 REFFT authors.
"""smolvlm linear.hvx_u8i4_tp — thin re-export of the shared canonical op.

Consolidated in refft.hexagon.ops.linear.hvx_u8i4_tp (the shipping core; device A/B on
213 picked it over the Stage-3a baseline). Models consume the one shared op.
"""

from refft.hexagon.ops.linear import hvx_u8i4_tp as _m  # noqa: F401

globals().update({k: getattr(_m, k) for k in dir(_m) if not k.startswith("__")})
