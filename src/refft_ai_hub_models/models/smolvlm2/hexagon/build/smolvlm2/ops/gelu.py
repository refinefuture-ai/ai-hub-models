# Copyright 2026 REFFT authors.
"""smolvlm gelu — thin re-export of the shared canonical vision op.

Consolidated in refft.hexagon.ops.gelu (built on refft.hexagon.ir vmap/vzip).
Models consume the one shared op.
"""

from refft.hexagon.ops import gelu as _m  # noqa: F401

globals().update({k: getattr(_m, k) for k in dir(_m) if not k.startswith("__")})
