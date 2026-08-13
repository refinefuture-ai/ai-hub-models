# Copyright 2026 REFFT authors.
"""smolvlm view of the shared rmsnorm ops.

This module was a byte-identical fork of the other model
one, headed "no visa_ops / refft.hexagon.ops". The op has no model coupling --
only refft.visa -- so it now lives in refft.hexagon.ops and this re-exports it.
Call sites are unchanged; a fix here reaches every model instead of one.
"""

from refft.hexagon.ops.rmsnorm import (  # noqa: F401
    emit_rmsnorm,
    emit_rmsnorm_heads,
    emit_rmsnorm_loop,
)
