# Copyright 2026 REFFT authors.
"""SmolVLM-local VISA op module (dump) — no visa_ops / refft.hexagon.ops."""

from __future__ import annotations

from refft.visa import (
    MemRef,
    ProgramBuilder,
)


def emit_dump(
    b: ProgramBuilder, src: MemRef, io_off: int, nbytes: int, handle: int = 15
) -> None:
    """Debug tap: DMA any VTCM/Scratch region to io page 0 at io_off, so the
    Python client can read the DSP's VTCM state after the run (a poor man's
    'inspect VTCM at any point'). src may be a Scratch buffer; nbytes<=src size.
    Compute ops can't write Io, but a move (DMA) can -- that's what this is."""
    b.dma_async(
        handle, __import__("visa").io_ref(0, io_off, nbytes), src.resized(nbytes)
    )
    b.dma_wait(handle)
