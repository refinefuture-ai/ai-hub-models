# Copyright 2026 REFFT authors.
"""HF-aligned VISA builders for LFM2.5 (Python ProgramBuilder injectors).

Maps one-to-one onto official LFM / HuggingFace module semantics so program
graphs are written like modeling, not raw emit soup. See :class:`Lfm25Ops`.
"""

from lfm2_5_8b_a1b.builders.attention import AttentionBuilder
from lfm2_5_8b_a1b.builders.dense_mlp import DenseMLPBuilder
from lfm2_5_8b_a1b.builders.fused_moe import FusedMoEBuilder
from lfm2_5_8b_a1b.builders.linear import LinearBuilder
from lfm2_5_8b_a1b.builders.lm_head import LmHeadBuilder
from lfm2_5_8b_a1b.builders.ops import Lfm25Ops
from lfm2_5_8b_a1b.builders.quant import QuantBuilder
from lfm2_5_8b_a1b.builders.residual import ResidualBuilder
from lfm2_5_8b_a1b.builders.rmsnorm import RmsNormBuilder
from lfm2_5_8b_a1b.builders.short_conv import ShortConvBuilder
from lfm2_5_8b_a1b.builders.silu_mul import SiluMulBuilder

__all__ = [
    "Lfm25Ops",
    "LinearBuilder",
    "RmsNormBuilder",
    "ResidualBuilder",
    "QuantBuilder",
    "SiluMulBuilder",
    "AttentionBuilder",
    "ShortConvBuilder",
    "DenseMLPBuilder",
    "FusedMoEBuilder",
    "LmHeadBuilder",
]
