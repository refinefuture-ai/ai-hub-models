# Copyright 2026 REFFT authors.
"""FusedMoEBuilder — HF SparseMoeBlock (single + dual intermediate TP)."""

from __future__ import annotations

from refft.visa import MemRef

from lfm2_5_8b_a1b.builders.base import BuilderBase
from lfm2_5_8b_a1b.config import Lfm25Config
from lfm2_5_8b_a1b.ops.moe import emit_fused_moe
from lfm2_5_8b_a1b.pack import expert_bank_bytes

WMap = dict[str, tuple[int, int, int]]


def _w(m: WMap, name: str) -> tuple[int, int]:
    page, off, _ = m[name]
    return int(page), int(off)


class FusedMoEBuilder(BuilderBase):
    """Sparse MoE FFN + residual / optional deferred TP partial."""

    def __init__(self, ops) -> None:
        super().__init__(ops.b)
        self._ops = ops

    def build(
        self,
        resid: MemRef,
        nrm: MemRef,
        wm: WMap,
        cfg: Lfm25Config,
        *,
        ah: MemRef,
        logits: MemRef,
        bias_e: MemRef,
        mix: MemRef,
        phase: str = "decode",
        router: MemRef | None = None,
        device_world: int = 1,
        apply_tp_reduce: bool = True,
        out_partial: MemRef | None = None,
    ) -> None:
        world = max(1, int(device_world))
        I_full = int(cfg.moe_intermediate)
        if world > 1:
            if (I_full % world) != 0:
                raise ValueError(
                    f"moe_intermediate {I_full} not divisible by world {world}"
                )
            I_loc = I_full // world
        else:
            I_loc = I_full
        ph = str(phase).lower().strip()
        if ph == "prefill":
            engine = str(cfg.moe_prefill_engine)
            parallel = str(cfg.moe_prefill_parallel)
        else:
            engine = str(cfg.moe_decode_engine)
            parallel = str(cfg.moe_decode_parallel)
        # Dual HMX monomorphs are serial-only.
        if world > 1 and engine == "hmx":
            parallel = "serial"
        pg, og = _w(wm, "feed_forward.gate.weight")
        pb, ob = _w(wm, "feed_forward.expert_bias")
        pe, oe = _w(wm, "feed_forward.experts_bank")
        emit_fused_moe(
            self.b,
            resid,
            nrm,
            hidden_size=cfg.hidden,
            intermediate_size=I_loc,
            n_experts=cfg.n_experts,
            top_k=cfg.top_k,
            norm_topk_prob=cfg.norm_topk_prob,
            ah=ah,
            gate_page=pg,
            gate_off=og,
            bias_scratch=bias_e,
            bias_page=pb,
            bias_off=ob,
            logits_scratch=logits,
            router_scratch=router,
            mix_scratch=mix,
            expert_page=pe,
            expert0_base=oe,
            expert_stride=expert_bank_bytes(cfg, intermediate=I_loc),
            parallel=parallel,
            engine=engine,
            num_tokens=1,
            device_world=world,
            apply_tp_reduce=bool(apply_tp_reduce),
            out_partial=out_partial,
        )

    __call__ = build
