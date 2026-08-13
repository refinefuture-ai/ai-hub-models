# Copyright 2026 REFFT authors.
"""Real SmolVLM geometry for op benches (padded widths as VISA sees them)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SmolVLMWorkload:
    """Native + padded shapes used by the production decoder."""

    hidden: int = 960
    hidden_pad: int = 1024
    intermediate: int = 2560
    intermediate_pad: int = 2560  # already % 128
    heads: int = 15
    kv_heads: int = 5
    head_dim: int = 64
    head_dim_pad: int = 64  # native; no RoPE pad
    vocab: int = 49280
    layers: int = 32
    # Typical CLI / multi-run gate prompt
    prefill_tokens: int = 14
    decode_m: int = 1
    kv_tile: int = 64
    lm_head_tile: int = 2464
    quant_align: int = 128
    rms_eps: float = 1e-5

    @property
    def q_width(self) -> int:
        return self.heads * self.head_dim  # 960

    @property
    def q_width_pad(self) -> int:
        return self.heads * self.head_dim_pad  # 960; pad residual to 1024 for H

    @property
    def kv_width(self) -> int:
        return self.kv_heads * self.head_dim  # 320

    def linear_shapes(self) -> list[tuple[str, int, int, int]]:
        """(name, m, k, n) for decode (m=1) and one prefill (m=C)."""
        H, I = self.hidden_pad, self.intermediate_pad
        qw = (
            (self.heads * self.head_dim + self.quant_align - 1)
            // self.quant_align
            * self.quant_align
        )
        kvw = (
            (self.kv_heads * self.head_dim + self.quant_align - 1)
            // self.quant_align
            * self.quant_align
        )
        # Match modeling_smolvlm padded q/kv widths used by programs.
        from smolvlm2.modeling_smolvlm import SmolVLMConfig

        cfg = SmolVLMConfig()
        qw = cfg.q_width_pad
        kvw = cfg.kv_width_pad
        H = cfg.hidden_pad
        I = cfg.intermediate_pad
        C = self.prefill_tokens
        shapes = []
        for m, tag in ((1, "decode"), (C, "prefill")):
            shapes.extend(
                [
                    (f"q_{tag}", m, H, qw),
                    (f"k_{tag}", m, H, kvw),
                    (f"v_{tag}", m, H, kvw),
                    (f"o_{tag}", m, qw, H),
                    (f"gate_{tag}", m, H, I),
                    (f"up_{tag}", m, H, I),
                    (f"down_{tag}", m, I, H),
                ]
            )
        return shapes


DEFAULT_WL = SmolVLMWorkload()
