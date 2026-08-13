# Copyright 2026 REFFT authors.
"""LmHeadBuilder — HF tied ``lm_head`` + argmax (embedding-tied codes).

HF::

    h = embedding_norm(x)
    logits = lm_head(h)   # tied to embed table
    token = argmax(logits)

Dual (``device_world>1``): local vocab shard argmax then two AllReduce Max
to pick the global token (score Max + token-id Max).

Example::

    head = LmHeadBuilder(ops)
    head(resid, nrm, gamma, lm_meta, token_io_off=lay.dc_hidden_out,
         device_world=world, ...)
"""

from __future__ import annotations

from collections.abc import Sequence

from refft.visa import CollReduceOp, DType, MemRef, io_ref

from lfm2_5_8b_a1b.builders.base import BuilderBase
from refft.hexagon.ops import emit_lm_head_argmax, emit_lm_head_argmax_vrmpy
from refft.hexagon.ops.linear.layout import deepk_tail_bytes

_LM_HEAD_TILE_CANDIDATES = (1024, 512, 256, 128, 64)


def _lm_head_tile_rows(
    vocab: int, k: int, frame_used: int, capacity: int, k_max: int, *, vrmpy: bool
) -> int:
    need_tail = 0
    if k_max > k:
        need_tail = deepk_tail_bytes(k_max, slots=3) + (256 << 10)
    for tr in _LM_HEAD_TILE_CANDIDATES:
        if vocab % tr != 0:
            continue
        if vrmpy and (tr % 32) != 0:
            continue
        if vrmpy:
            peak = frame_used + k + 4 + 2 * tr * k + 2 * (tr * 4 + tr * 4) + 5 * tr * 4
        else:
            peak = frame_used + k * 4 + 2 * tr * k + 2 * tr * 2 + tr * 4 + tr * 4
        if peak + need_tail <= capacity:
            return tr
    for tr in reversed(_LM_HEAD_TILE_CANDIDATES):
        if vocab % tr != 0:
            continue
        if vrmpy and (tr % 32) != 0:
            continue
        return tr
    return 64


def _emit_lm_head_dual_token_merge(
    b,
    best_idx_gpr: int,
    best_val_gpr: int,
    *,
    world: int,
    vocab_local: int,
) -> None:
    """After local lm_head argmax: pick global token via two AllReduce Max.

    Contract:
      * ``best_idx_gpr`` local index → rewritten to **global** token id
      * ``best_val_gpr`` local best f32 score bits (lm_head BVAL)

    Algorithm (ties: higher global token id wins)::

      1) global_tok = rank * V_loc + local_idx
      2) AllReduce MAX f32 scores → max_score on every rank
      3) if local_score bits != max_score bits: global_tok = 0
      4) AllReduce MAX i32 tokens → winning global_tok on every rank

    Uses **AllReduce only** (same primitive as residual TP). Rank is read
    from Io bootstrap (offset 4).
    """
    if world < 2:
        return
    # GPRs free of lm_head (40..47 used by emit) and POS/KVOFF.
    g_rank = 48
    g_vloc = 49
    g_tmp = 50
    g_slocal = 52
    g_smax = 53

    rank_slot = b.frame.alloc_bytes(4, "lm_rank")
    b.dma_async(33, rank_slot, io_ref(0, 4, 4))
    b.dma_wait(33)
    b.load_gpr_mem(g_rank, rank_slot)
    b.load_gpr(g_vloc, int(vocab_local))
    b.gpr_mul(g_tmp, g_rank, g_vloc)
    b.gpr_add(best_idx_gpr, g_tmp, best_idx_gpr)  # global token candidate

    score_mem = b.frame.alloc_bytes(4, "lm_score")
    max_score_mem = b.frame.alloc_bytes(4, "lm_score_max")
    b.store_gpr_mem(score_mem, best_val_gpr)
    b.device_collective_all_reduce(
        max_score_mem, score_mem, 4, DType.F32, CollReduceOp.MAX
    )

    b.load_gpr_mem(g_slocal, score_mem)
    b.load_gpr_mem(g_smax, max_score_mem)
    br_eq_pc = b.here()
    b.br_eq(g_slocal, g_smax, 0)  # equal → keep (skip zero)
    b.load_gpr(best_idx_gpr, 0)
    jmp_after = b.here()
    b.jmp(0)
    keep_pc = b.here()
    after_pc = b.here()
    b.patch_branch_target(br_eq_pc, keep_pc)
    b.patch_branch_target(jmp_after, after_pc)

    tok_mem = b.frame.alloc_bytes(4, "lm_tok")
    b.store_gpr_mem(tok_mem, best_idx_gpr)
    b.device_collective_all_reduce(tok_mem, tok_mem, 4, DType.I32, CollReduceOp.MAX)
    b.load_gpr_mem(best_idx_gpr, tok_mem)


class LmHeadBuilder(BuilderBase):
    """embedding_norm + tied lm_head argmax → u32 token on IO.

    When ``device_world>1``, runs vocab-TP merge after local argmax so every
    rank holds the same global token id before the IO store.
    """

    def __init__(self, ops) -> None:
        super().__init__(ops.b)
        self._ops = ops

    def build(
        self,
        resid: MemRef,
        nrm: MemRef,
        gamma: MemRef,
        lm_meta: dict[str, int],
        *,
        best_gpr: int,
        regs: Sequence[int],
        dma: Sequence[int],
        token_io_off: int,
        k_budget: int,
        hidden: int,
        device_world: int = 1,
    ) -> None:
        ops = self._ops
        b = self.b
        world = max(1, int(device_world))
        en_p = int(lm_meta["embedding_norm_page"])
        en_o = int(lm_meta["embedding_norm_off"])
        ops.rms_norm.load_gamma(gamma, page=en_p, off=en_o, width=hidden, dma_tag=31)
        ops.rms_norm(nrm, resid, gamma, width=hidden)

        vocab = int(lm_meta["vocab"])
        k_lm = int(lm_meta["hidden"])
        use_vrmpy = (
            int(lm_meta.get("nsum_off", -1)) >= 0
            and int(lm_meta.get("nsum_is_f32", 0)) == 1
            and int(lm_meta.get("scale_is_f32", 0)) == 1
        )
        tile_rows = _lm_head_tile_rows(
            vocab, k_lm, b.frame.used, b.frame.capacity, int(k_budget), vrmpy=use_vrmpy
        )
        bval, ibase, neg128 = int(regs[0]), int(regs[1]), int(regs[2])
        if use_vrmpy:
            # Dual: single HVX thread for stable BVAL score before collective merge.
            vrmpy_kw = {}
            if world > 1:
                vrmpy_kw["threads"] = 1
                vrmpy_kw["compute_threads"] = 1
            emit_lm_head_argmax_vrmpy(
                b,
                int(best_gpr),
                nrm,
                k_lm,
                int(lm_meta["page"]),
                int(lm_meta["codes_off"]),
                int(lm_meta["scale_off"]),
                vocab,
                tile_rows=tile_rows,
                nsum_off=int(lm_meta["nsum_off"]),
                online_nsum=False,
                sideband_tile_major=False,
                scale_is_f32=True,
                nsum_is_f32=True,
                regs=(bval, ibase, neg128),
                dma=tuple(int(x) for x in dma),
                **vrmpy_kw,
            )
        else:
            emit_lm_head_argmax(
                b,
                int(best_gpr),
                nrm,
                k_lm,
                int(lm_meta["page"]),
                int(lm_meta["codes_off"]),
                int(lm_meta["scale_off"]),
                vocab,
                tile_rows=tile_rows,
                sideband_tile_major=False,
                scale_is_f32=False,
                regs=(bval, ibase, neg128),
                dma=tuple(int(x) for x in dma),
            )
        if world > 1:
            _emit_lm_head_dual_token_merge(
                b, int(best_gpr), bval, world=world, vocab_local=vocab
            )
        tok = b.frame.alloc_bytes(4, "tok")
        b.store_gpr_mem(tok, int(best_gpr))
        b.dma_async(32, io_ref(0, int(token_io_off), 4), tok)
        b.dma_wait(32)

    __call__ = build
