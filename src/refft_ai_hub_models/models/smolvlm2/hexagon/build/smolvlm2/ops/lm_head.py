# Copyright 2026 REFFT authors.
"""smolvlm view of the shared lm_head ops.

Reconciled onto the qwen3 implementation (the superset) and moved to
refft.hexagon.ops. Call sites are unchanged.
"""

from refft.hexagon.ops.lm_head import (  # noqa: F401
    emit_lm_head_argmax,
    emit_lm_head_argmax_vrmpy,
    lm_tp_slot_rows,
)
