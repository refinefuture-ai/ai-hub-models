# Copyright 2026 REFFT authors.
"""Lfm25Ops — HF-aligned operator suite bound to one ProgramBuilder.

Mirrors the module breakdown of HuggingFace ``Lfm2MoeForCausalLM``:

| HF module / op              | Builder              |
|----------------------------|----------------------|
| nn.Linear (projections)    | LinearBuilder        |
| Lfm2MoeRMSNorm             | RmsNormBuilder       |
| residual add               | ResidualBuilder      |
| dynamic act quant (VISA)   | QuantBuilder         |
| SwiGLU mid (silu * up)     | SiluMulBuilder       |
| Lfm2MoeAttention           | AttentionBuilder     |
| gated short-conv block     | ShortConvBuilder     |
| dense MLP (layers 0,1)     | DenseMLPBuilder      |
| SparseMoeBlock             | FusedMoEBuilder      |
| embedding_norm + lm_head   | LmHeadBuilder        |

Example::

    b = visa.ProgramBuilder(...)
    ops = Lfm25Ops(b, rms_eps=cfg.rms_eps)
    ops.linear(out, ah, n=..., k=..., page=..., off=...)
    ops.attention(resid, nrm, cfg, lay, layer, wm, rope, ...)
"""

from __future__ import annotations

from refft.visa import ProgramBuilder

from lfm2_5_8b_a1b.builders.attention import AttentionBuilder
from lfm2_5_8b_a1b.builders.dense_mlp import DenseMLPBuilder
from lfm2_5_8b_a1b.builders.fused_moe import FusedMoEBuilder
from lfm2_5_8b_a1b.builders.linear import LinearBuilder
from lfm2_5_8b_a1b.builders.lm_head import LmHeadBuilder
from lfm2_5_8b_a1b.builders.quant import QuantBuilder
from lfm2_5_8b_a1b.builders.residual import ResidualBuilder
from lfm2_5_8b_a1b.builders.rmsnorm import RmsNormBuilder
from lfm2_5_8b_a1b.builders.short_conv import ShortConvBuilder
from lfm2_5_8b_a1b.builders.silu_mul import SiluMulBuilder


class Lfm25Ops:
    """One-stop HF-semantic op suite for LFM2.5 VISA programs."""

    def __init__(self, b: ProgramBuilder, *, rms_eps: float) -> None:
        self.b = b
        self.linear = LinearBuilder(b)
        self.rms_norm = RmsNormBuilder(b, eps=rms_eps)
        self.residual = ResidualBuilder(b)
        self.quant = QuantBuilder(b)
        self.silu_mul = SiluMulBuilder(b)
        # Composite blocks take ``self`` so they share the same primitive suite.
        self.attention = AttentionBuilder(self)
        self.short_conv = ShortConvBuilder(self)
        self.dense_mlp = DenseMLPBuilder(self)
        self.fused_moe = FusedMoEBuilder(self)
        self.lm_head = LmHeadBuilder(self)
