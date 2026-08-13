# Copyright 2026 REFFT authors.
"""Cross-program residual contract for LFM multi-child pipelines.

Why this exists
---------------
HTP runs each PagedPipeline **child as a separate program Launch**. VTCM does
**not** survive Launch (proven: skipping IO handoff corrupts dual decode gold).
Qwen3 ``build_decode_program`` keeps residual in VTCM only because it is **one**
program for all layers — there is no second Launch.

Therefore multi-child LFM **must** declare an explicit cross-program contract.
The proven handoff medium is the shared resident **IO page** (same protocol as
``runtime_selftest`` two-part paged chain).

Contract (decode M=1)
---------------------
Slot: ``IO[dc_hidden]`` as f16[H] (see :class:`Layout`).

* **Producer (non-lm child)**: after layers, DMA residual → slot.
* **Consumer (every child)**: at entry, DMA residual ← slot.
* **First child of a token**: slot holds token embed (auto_decode / host).
* **lm_head child**: load residual from slot; write **token u32** to
  ``IO[dc_hidden_out]`` only (does not re-export residual).
* **Host between children**: **forbidden** to rewrite residual. Host may only
  write token inputs (embed / pos / rope) at the **token boundary**.

Dual-HTP
--------
Each physical HTP has its own IO mapping. After DeviceCollective AllReduce the
residual is full-H on every rank; each rank's program reads/writes **its** IO
slot. auto_decode fans embed/pos/rope to all ranks; residual handoff stays
**DSP-side** on that slot.

Multi-token prefill
-------------------
Uses the layer-stationary residual **plane** (``mt_resid_off``), not the
single-row decode slot. Separate from this contract.

Example
-------
>>> from lfm2_5_8b_a1b.cross_program_contract import CrossProgramResidRole
>>> CrossProgramResidRole.for_layer_child(0, n_layer_parts=6, with_lm_head=True)
<CrossProgramResidRole.FIRST: 'first'>
>>> CrossProgramResidRole.LM_HEAD.must_load_resid_from_io()
True
>>> CrossProgramResidRole.LM_HEAD.must_store_resid_to_io()
False
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from lfm2_5_8b_a1b.modeling import Layout


class CrossProgramResidRole(str, Enum):
    """Role of one program image inside a multi-child decode pipeline.

    Encodes load/store obligations against the residual slot. Values are stable
    strings for logs and tests.
    """

    #: First weight child of a token: slot = embed (host/auto_decode).
    FIRST = "first"
    #: Intermediate weight child: slot = prior child export.
    MIDDLE = "middle"
    #: Last weight child when there is no lm child (body-only pipeline).
    LAST_BODY = "last_body"
    #: lm_head child: consume slot, write token only.
    LM_HEAD = "lm_head"
    #: Standalone lm after dual_mt_seq reclaim (slot written by host/plane handoff).
    LM_ONLY_EXTERNAL = "lm_only_external"

    @staticmethod
    def for_layer_child(
        index: int,
        *,
        n_layer_parts: int,
        with_lm_head: bool,
    ) -> CrossProgramResidRole:
        """Map layer-part index to role inside ``prog_register_paged``.

        Args:
            index: 0-based index among non-empty layer parts.
            n_layer_parts: number of layer parts in this pipeline.
            with_lm_head: True when an lm child follows layer parts.
        """
        if n_layer_parts <= 0:
            raise ValueError("n_layer_parts must be > 0")
        if index < 0 or index >= n_layer_parts:
            raise ValueError(
                f"layer child index {index} out of range [0,{n_layer_parts})"
            )
        if index == 0:
            return CrossProgramResidRole.FIRST
        if index == n_layer_parts - 1 and not with_lm_head:
            return CrossProgramResidRole.LAST_BODY
        return CrossProgramResidRole.MIDDLE

    def must_load_resid_from_io(self) -> bool:
        """True: program entry DMA residual ← contract slot."""
        return True  # every Launch starts cold VTCM; slot is the only source

    def must_store_resid_to_io(self) -> bool:
        """True: program exit DMA residual → contract slot for next program."""
        return self in (
            CrossProgramResidRole.FIRST,
            CrossProgramResidRole.MIDDLE,
            CrossProgramResidRole.LAST_BODY,
        )

    def is_first_part(self) -> bool:
        """Compat flag for builders that still take is_first_part."""
        return self in (
            CrossProgramResidRole.FIRST,
            CrossProgramResidRole.LM_ONLY_EXTERNAL,
        )

    def is_last_part(self) -> bool:
        """Compat flag for builders that still take is_last_part."""
        return self in (
            CrossProgramResidRole.LAST_BODY,
            CrossProgramResidRole.LM_HEAD,
            CrossProgramResidRole.LM_ONLY_EXTERNAL,
        )

    def run_lm_head(self) -> bool:
        return self in (
            CrossProgramResidRole.LM_HEAD,
            CrossProgramResidRole.LM_ONLY_EXTERNAL,
        )


@dataclass(frozen=True)
class CrossProgramResidContract:
    """Immutable description of the residual slot for one :class:`Layout`.

    Attributes:
        slot_off: byte offset of residual in IO page (``lay.dc_hidden``).
        slot_bytes: ``H * 2`` (f16[H]).
        token_out_off: lm_head token u32 offset (``lay.dc_hidden_out``).
        token_out_bytes: 4.
    """

    slot_off: int
    slot_bytes: int
    token_out_off: int
    token_out_bytes: int = 4

    @staticmethod
    def from_layout(lay: Layout) -> CrossProgramResidContract:
        """Build contract from decode layout (single source of truth)."""
        h = int(lay.cfg.hidden)
        slot_bytes = h * 2
        off = int(lay.dc_hidden)
        tok = int(lay.dc_hidden_out)
        if off < 0 or tok < 0:
            raise ValueError(
                f"invalid residual contract offsets dc_hidden={off} dc_hidden_out={tok}"
            )
        if slot_bytes <= 0:
            raise ValueError(f"invalid residual slot_bytes={slot_bytes}")
        return CrossProgramResidContract(
            slot_off=off,
            slot_bytes=slot_bytes,
            token_out_off=tok,
            token_out_bytes=4,
        )

    def validate_role(self, role: CrossProgramResidRole) -> None:
        """Raise if role/slot pairing is inconsistent (defensive)."""
        del role  # all roles share the same slot geometry
        if self.slot_bytes % 2 != 0:
            raise ValueError(
                f"residual slot_bytes must be even f16, got {self.slot_bytes}"
            )
        if self.token_out_bytes != 4:
            raise ValueError("token_out_bytes must be 4 (u32)")


__all__ = [
    "CrossProgramResidRole",
    "CrossProgramResidContract",
]
