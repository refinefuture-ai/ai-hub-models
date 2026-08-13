# Copyright 2026 REFFT authors.
"""LFM2.5 FusedMoE emitters.

ISA / IR:
  * ``kFusedMoE`` — hidden + router_logits||bias; device does top-k then experts
  * ``kFusedMoEExperts`` — multi-token experts only (topk already decided)

OneToken monomorphs (inherit FusedOneTokenMoE → FusedMoE):
  * FusedOneTokenMoE_EP_HVX_V73 — decode
  * FusedOneTokenMoE_TP_HVX_V73 — bench TP
  * FusedOneTokenMoE_HMX_V73 — prefill

Weights: w1/w3/w2 separate (no gate_up merge).
"""

from __future__ import annotations

from refft.visa import MemRef, ProgramBuilder, weight_ref

from refft.hexagon.ops import emit_quant_u8_ah, emit_residual_add
from refft.hexagon.ops.linear.hmx_u8i4_deepk import emit_linear_u8i4_deepk_dualacc
from refft.hexagon.ops.linear.layout import ah_act_bytes


def fused_moe_router_in_bytes(num_experts: int, num_tokens: int = 1) -> int:
    """Bytes for ISA src1: f16 logits[T*E] || f32 bias[E] (bias 4-aligned).

    OneToken T=1: logits[E]||bias[E]. Multi-token Standard: logits[T*E]||bias[E].
    """
    e = int(num_experts)
    t = int(num_tokens)
    if e <= 0 or t <= 0:
        raise ValueError(f"fused_moe_router_in_bytes: E={e} T={t}")
    bias_off = (t * e * 2 + 3) & ~3
    return bias_off + e * 4


def emit_fused_moe(
    b: ProgramBuilder,
    resid_f16: MemRef,
    nrm_f16: MemRef,
    *,
    hidden_size: int,
    intermediate_size: int,
    n_experts: int,
    top_k: int,
    norm_topk_prob: bool,
    ah: MemRef,
    gate_page: int,
    gate_off: int,
    bias_scratch: MemRef,
    bias_page: int,
    bias_off: int,
    logits_scratch: MemRef,
    mix_scratch: MemRef,
    expert_page: int,
    expert0_base: int,
    expert_stride: int,
    dma_tag: int = 22,
    parallel: str = "ep",
    engine: str = "hvx",
    num_tokens: int = 1,
    router_scratch: MemRef | None = None,
    device_world: int = 1,
    apply_tp_reduce: bool = True,
    out_partial: MemRef | None = None,
) -> None:
    """Full FusedMoE block: quant → gate → pack logits||bias → kFusedMoE → residual.

    kFusedMoE receives hidden_states + **router_logits||expert_bias** only.
    Device runs LFM sigmoid+bias top-k then Experts (RunExperts). No
    ``kMoeRouterFp16`` and no topk_ids/topk_weights program operands.

    ``logits_scratch`` must hold at least :func:`fused_moe_router_in_bytes`(E).
    Gate writes f16 logits at offset 0; bias is DMA'd to align4(E*2).
    ``router_scratch`` is ignored (kept for call-site compatibility).

    When ``device_world>1``, ``intermediate_size`` is the **local** I shard.
    Default ``apply_tp_reduce=True``: DeviceCollective AllReduce + residual add
    (decode / token-serial). Multi-token dual-HTP prefill sets
    ``apply_tp_reduce=False`` and ``out_partial`` so the caller can batch
    AllReduce over C tokens (one AR per residual site, Megatron-style).
    """
    del router_scratch  # no longer a separate topk pack buffer
    from refft.visa import CollReduceOp, DType

    H = int(hidden_size)
    I = int(intermediate_size)
    E = int(n_experts)
    K = int(top_k)
    M = max(1, int(num_tokens))
    world = max(1, int(device_world))
    do_tp = bool(apply_tp_reduce)
    Hp = ((H + 31) // 32) * 32
    Ep = ((E + 63) // 64) * 64
    need_router_in = fused_moe_router_in_bytes(E)
    if int(logits_scratch.nbytes) < need_router_in:
        raise RuntimeError(
            f"emit_fused_moe: logits_scratch bytes={logits_scratch.nbytes} "
            f"need>={need_router_in}"
        )
    if not do_tp and world > 1 and out_partial is None:
        raise ValueError(
            "emit_fused_moe: apply_tp_reduce=False with device_world>1 "
            "requires out_partial"
        )

    nrm_m1 = nrm_f16 if M == 1 else nrm_f16.slice((M - 1) * H * 2, H * 2)
    emit_quant_u8_ah(b, ah, nrm_m1, 1, Hp)
    need_ah = ah_act_bytes(1, Hp)
    scales = ah.slice(need_ah, 1 * 4)
    gate_out = logits_scratch.resized(Ep * 2)
    emit_linear_u8i4_deepk_dualacc(
        b, gate_out, ah.resized(need_ah), scales, 1, Hp, Ep, gate_page, gate_off
    )

    bias_off_bytes = (E * 2 + 3) & ~3
    bias_dst = logits_scratch.slice(bias_off_bytes, E * 4)
    b.dma_async(dma_tag, bias_dst, weight_ref(bias_page, bias_off, E * 4))
    b.dma_wait(dma_tag)

    act_plane = nrm_f16.resized(M * H * 2)
    out = mix_scratch.resized(M * H * 2)
    router_in = logits_scratch.resized(need_router_in)
    emit_fused_one_token_moe(
        b,
        out,
        act_plane,
        router_in,
        hidden_size=H,
        intermediate_size=I,
        top_k=K,
        num_experts=E,
        weight_page=expert_page,
        expert0_base=expert0_base,
        expert_stride=expert_stride,
        parallel=str(parallel),
        engine=str(engine),
        norm_topk_prob=bool(norm_topk_prob),
    )
    # Multi-HTP intermediate TP: sum expert mix shards before residual.
    # F16 AllReduce (DeviceCollective) — half slot bytes, no VMap convert pair.
    if world > 1 and M == 1 and do_tp:
        b.device_collective_all_reduce(
            out.resized(H * 2), out.resized(H * 2), H * 2, DType.F16, CollReduceOp.SUM
        )
    if world > 1 and M == 1 and not do_tp:
        # Deferred batch AR: stash local partial for the caller's C×H plane.
        b.memcpy(out_partial.resized(H * 2), out.resized(H * 2))
        return
    if M == 1:
        emit_residual_add(b, resid_f16, resid_f16, out, H)
    else:
        if world > 1:
            raise ValueError("emit_fused_moe: device_world>1 requires num_tokens==1")
        for r in range(M):
            off = r * H * 2
            emit_residual_add(
                b,
                resid_f16.slice(off, H * 2),
                resid_f16.slice(off, H * 2),
                out.slice(off, H * 2),
                H,
            )


def emit_fused_one_token_moe(
    b: ProgramBuilder,
    output: MemRef,
    hidden_states: MemRef,
    router_logits_bias: MemRef,
    *,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    num_experts: int,
    weight_page: int,
    expert0_base: int,
    expert_stride: int,
    parallel: str = "ep",
    engine: str = "hvx",
    norm_topk_prob: bool = True,
    num_tokens: int = 1,
) -> None:
    """Emit ``kFusedMoE``: hidden + logits||bias (device SelectTopk + experts).

    * ``num_tokens==1``: OneToken monomorph (EP/TP/HMX by parallel/engine).
    * ``num_tokens>1``: Standard FusedMoE (device SelectTopk → Align → experts).
    """
    b.fused_moe(
        output,
        hidden_states,
        router_logits_bias,
        hidden_size=int(hidden_size),
        intermediate_size=int(intermediate_size),
        top_k=int(top_k),
        num_experts=int(num_experts),
        weight_page=int(weight_page),
        expert0_base=int(expert0_base),
        expert_stride=int(expert_stride),
        parallel=str(parallel),
        engine=str(engine),
        norm_topk_prob=bool(norm_topk_prob),
        num_tokens=int(num_tokens),
    )


def fused_moe_experts_topk_pack_bytes(num_tokens: int, top_k: int) -> int:
    """Bytes for Standard experts pack: u32 ids[T*K] || f32 weights[T*K]."""
    flat = int(num_tokens) * int(top_k)
    return flat * 4 + flat * 4


def emit_moe_topk_swiglu(
    b: ProgramBuilder,
    mix_f16: MemRef,
    act_f16: MemRef,
    router: MemRef,
    *,
    hidden: int,
    intermediate: int,
    top_k: int,
    weight_page: int,
    expert0_base: int,
    expert_stride: int,
    parallel: str = "ep",
    engine: str = "hvx",
    num_experts: int = 0,
    norm_topk_prob: bool = True,
) -> None:
    """Deprecated alias — ``router`` must be logits||bias, not topk pack."""
    if num_experts <= 0:
        raise RuntimeError("emit_moe_topk_swiglu: pass num_experts>0")
    emit_fused_one_token_moe(
        b,
        mix_f16,
        act_f16,
        router,
        hidden_size=hidden,
        intermediate_size=intermediate,
        top_k=top_k,
        num_experts=num_experts,
        weight_page=weight_page,
        expert0_base=expert0_base,
        expert_stride=expert_stride,
        parallel=parallel,
        engine=engine,
        norm_topk_prob=norm_topk_prob,
    )


emit_moe_topk_swiglu_u8 = emit_moe_topk_swiglu


def emit_moe_block(
    b: ProgramBuilder,
    resid_f16: MemRef,
    nrm_f16: MemRef,
    *,
    hidden: int,
    intermediate: int,
    n_experts: int,
    top_k: int,
    norm_topk_prob: bool,
    ah: MemRef,
    gate_page: int,
    gate_off: int,
    bias_scratch: MemRef,
    bias_page: int,
    bias_off: int,
    logits_scratch: MemRef,
    router_scratch: MemRef,
    mix_scratch: MemRef,
    expert_page: int,
    expert0_base: int,
    expert_stride: int,
    dma_tag: int = 22,
    parallel: str = "ep",
    engine: str = "hvx",
    batch_rows: int = 1,
) -> None:
    """Deprecated alias of :func:`emit_fused_moe`."""
    emit_fused_moe(
        b,
        resid_f16,
        nrm_f16,
        hidden_size=hidden,
        intermediate_size=intermediate,
        n_experts=n_experts,
        top_k=top_k,
        norm_topk_prob=norm_topk_prob,
        ah=ah,
        gate_page=gate_page,
        gate_off=gate_off,
        bias_scratch=bias_scratch,
        bias_page=bias_page,
        bias_off=bias_off,
        logits_scratch=logits_scratch,
        router_scratch=router_scratch,
        mix_scratch=mix_scratch,
        expert_page=expert_page,
        expert0_base=expert0_base,
        expert_stride=expert_stride,
        dma_tag=dma_tag,
        parallel=parallel,
        engine=engine,
        num_tokens=batch_rows,
    )
