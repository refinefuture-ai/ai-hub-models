# Copyright 2026 REFFT authors.
"""RmsNormBuilder — HF ``Lfm2MoeRMSNorm`` / pre-norm on residual stream.

Official LFM places RMSNorm as:

* ``operator_norm`` before token-mixer (attn or short-conv)
* ``ffn_norm`` before dense MLP / MoE
* ``q_layernorm`` / ``k_layernorm`` inside attention (per-head)
* final ``embedding_norm`` before lm_head

Example::

    rms = RmsNormBuilder(b, eps=cfg.rms_eps)
    rms(nrm, resid, gamma, width=H)           # stream norm
    rms.heads(q, gq, heads=qh, head_dim=hd)  # QK-Norm
"""

from __future__ import annotations

from refft.visa import MemRef, weight_ref

from lfm2_5_8b_a1b.builders.base import BuilderBase


class RmsNormBuilder(BuilderBase):
    """Pre-norm RMSNorm (native opcode when width aligns)."""

    def __init__(self, b, *, eps: float) -> None:
        super().__init__(b)
        self._eps = float(eps)

    def build(
        self,
        y: MemRef,
        x: MemRef,
        gamma: MemRef,
        *,
        width: int,
        rows: int = 1,
        eps_gpr: int = 4,
    ) -> None:
        """``y = rmsnorm(x, gamma)`` over ``rows × width``.

        Caller loads eps once via ``b.load_gpr_f32(eps_gpr, eps)`` (LFM uses 4).
        """
        self.b.rmsnorm(y, x, gamma, int(rows), int(width), int(eps_gpr))

    def load_gamma(
        self,
        gamma: MemRef,
        *,
        page: int,
        off: int,
        width: int,
        dma_tag: int = 20,
    ) -> None:
        """DMA f16 gamma[width] from weight page into ``gamma`` scratch."""
        nbytes = int(width) * 2
        self.b.dma_async(int(dma_tag), gamma, weight_ref(int(page), int(off), nbytes))
        self.b.dma_wait(int(dma_tag))

    def heads(
        self,
        x: MemRef,
        gamma: MemRef,
        *,
        heads: int,
        head_dim: int,
        tokens: int = 1,
    ) -> None:
        """In-place per-head QK-Norm (HF attention ``q_layernorm`` / ``k_layernorm``)."""
        # Native multi-row rmsnorm: rows = tokens * heads, width = head_dim.
        self.b.rmsnorm(x, x, gamma, int(tokens) * int(heads), int(head_dim), 4)

    __call__ = build
