# Copyright 2026 REFFT authors.
"""glm46v residual — thin re-export of the shared canonical op.

Consolidated in refft.hexagon.ops.residual. glm46v previously kept its own copy in
the older b.<op> style; the shared version emits the same device program (b.<op>
forwards to refft.hexagon.ir) and is the superset. Models consume the one op.
"""

from refft.hexagon.ops import residual as _m  # noqa: F401

globals().update({k: getattr(_m, k) for k in dir(_m) if not k.startswith("__")})
