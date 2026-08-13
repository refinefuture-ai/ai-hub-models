# Copyright 2026 REFFT authors.
"""Shared base for LFM2.5 HF-aligned VISA builders (Python only).

Each builder binds a single :class:`refft.visa.ProgramBuilder` and injects
Tile-IR ops into it. Semantics mirror HuggingFace ``Lfm2Moe*`` modules so a
call site reads like modeling, not raw opcode emission.
"""

from __future__ import annotations

from refft.visa import ProgramBuilder


class BuilderBase:
    """Bind one ProgramBuilder. Subclasses are pure emit / no global state."""

    def __init__(self, b: ProgramBuilder) -> None:
        if b is None:
            raise ValueError(f"{type(self).__name__}: ProgramBuilder is required")
        self._b = b

    @property
    def b(self) -> ProgramBuilder:
        return self._b
