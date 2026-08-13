# Copyright 2026 REFFT authors.
"""LFM2.5-8B-A1B VISA engine path (device only — no host-CPU forward).

Builds prefill/decode VISA program images for the 24-layer hybrid decoder and
drives them through ``refft.client`` / ``ProgramBuilder`` like
``refft.hexagon.ops.linear`` / ``models.smolvlm.modeling_smolvlm``. Host only packs
weights and embeds tokens; all layer compute is DSP via ``visa_server``.

Status: in progress (see PORT_PLAN.md). This module currently defines the IO/KV
**Layout** — the byte map programs and packers share. LFM is hybrid: per-conv
3-deep history rings + KV only for the 6 attention layers.

Remaining: 24-layer program builders, weight packing, ``Lfm25VisaModel``. Shared
ops reuse the engine (RMSNorm, RoPE, GQA SDPA, linear, SiLU-mul, lm_head);
LFM-specific pieces are the composed short-conv block and engine MoE
(``kMoeRouterFp16`` + expert dispatch under ``engine/htp/ir/moe_*``).
"""

from __future__ import annotations

import struct
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from refft.client import Access, Device, PageRole

from lfm2_5_8b_a1b.config import Lfm25Config
from lfm2_5_8b_a1b.weights import SafeTensors

# KV capacity granularity (tokens), matching the qwen3 KV tiling.
KV_TILE = 128
# fp16 element size.
_F16 = 2


def _align_up(n: int, a: int) -> int:
    return ((n + a - 1) // a) * a


def conv_layer_slots(cfg: Lfm25Config) -> list[int]:
    """Map each layer index to its conv history slot, or -1 for attention.

    The 18 conv layers get slots 0..17 in layer order; attention layers get -1.
    The history ring for a conv layer lives at ``conv_hist + slot*ring_bytes``.
    """
    slots: list[int] = []
    nxt = 0
    for layer in range(cfg.n_layers):
        if cfg.is_attention(layer):
            slots.append(-1)
        else:
            slots.append(nxt)
            nxt += 1
    return slots


def attention_layer_slots(cfg: Lfm25Config) -> list[int]:
    """Map each layer index to its KV slot, or -1 for conv layers."""
    slots: list[int] = []
    nxt = 0
    for layer in range(cfg.n_layers):
        if cfg.is_attention(layer):
            slots.append(nxt)
            nxt += 1
        else:
            slots.append(-1)
    return slots


@dataclass
class Layout:
    """Byte map of the IO page (+ KV cache page) shared by programs and packers.

    All widths are native (LFM dims are 128-aligned in H and the MoE/dense
    intermediates; head_dim is 64). Offsets are byte offsets within the page.
    """

    cfg: Lfm25Config
    layers: int
    n_conv: int
    n_attn: int

    # --- prefill IO window (chunk of `tokens` rows) ---
    pf_resid: int  # tokens * H * 2   (fp16 residual stream in)
    pf_rope: int  # tokens * hd * 2
    pf_norms: int  # per-layer gammas + final embedding_norm
    pf_in: int  # total prefill input bytes (resid|rope|norms)
    pf_out: int  # tokens * H * 2   (hidden dump)
    pf_token_out: int  # u32 argmax token, just past pf_out

    # --- decode IO window (one token) ---
    dc_hidden: int  # H * 2   (embed row in)
    dc_pos: int  # u32 position
    dc_rope: int  # hd * 2
    dc_norms: int  # per-layer gammas + final embedding_norm
    dc_conv_hist: int  # n_conv * (3 * H * 2)  history rings (persist across tokens)
    dc_in: int  # total decode input bytes
    dc_hidden_out: int  # u32 argmax token

    # --- KV cache (attention layers only), fp16 K+V ---
    kv_capacity: int
    kv_width: int  # kv_heads * head_dim
    kv_layer_bytes: int  # 2 * (kv_capacity * kv_width * 2)   (K + V, fp16)

    # per-layer gamma block bytes: operator_norm|q_norm|k_norm|ffn_norm
    per_norm: int

    conv_slots: list[int] = field(default_factory=list)
    attn_slots: list[int] = field(default_factory=list)

    # DSP lm_head sideband (tied embed on a weight page); -1 = unset.
    lm_page: int = -1
    lm_codes_off: int = 0
    lm_scale_off: int = 0

    # Multi-token prefill plane (absolute IO offsets). Capacity ``mt_cap`` rows;
    # active length is set per generate() as ``mt_tokens`` (≤ mt_cap).
    # resid f16[mt_cap,H] then rope f16[mt_cap,hd]. 0 = plane absent.
    mt_cap: int = 0
    mt_resid_off: int = 0
    mt_rope_off: int = 0

    @property
    def hidden(self) -> int:
        return self.cfg.hidden

    @property
    def head_dim(self) -> int:
        return self.cfg.head_dim

    @property
    def conv_ring_bytes(self) -> int:
        return self.cfg.conv_l_cache * self.cfg.hidden * _F16

    def conv_ring_offset(self, layer: int) -> int:
        """Byte offset of this conv layer's history ring within the IO page."""
        slot = self.conv_slots[layer]
        if slot < 0:
            raise ValueError(f"layer {layer} is not a conv layer")
        return self.dc_conv_hist + slot * self.conv_ring_bytes

    def kv_layer_offset(self, layer: int) -> int:
        """Byte offset of this attention layer's KV within the cache page."""
        slot = self.attn_slots[layer]
        if slot < 0:
            raise ValueError(f"layer {layer} is not an attention layer")
        return slot * self.kv_layer_bytes


def make_layout(
    cfg: Lfm25Config,
    layers: int,
    tokens: int,
    new_tokens: int,
    *,
    kv_tokens: int = 0,
    device_world: int = 1,
) -> Layout:
    """Build the IO + KV byte map for a `tokens`-row prefill chunk.

    ``kv_tokens`` (default ``tokens + new_tokens``) sizes KV capacity so a
    long prompt's full sequence fits. LFM's short-conv state is a fixed-size
    per-layer ring, independent of sequence length.

    When ``device_world>1``, reserve 16 bytes at IO[0] for
    DeviceCollectiveIoBootstrap (magic/rank/world/max_slot); residual starts
    at offset 16 so bootstrap and embed never collide.
    """
    H, hd = cfg.hidden, cfg.head_dim
    n_conv = sum(1 for i in range(layers) if not cfg.is_attention(i))
    n_attn = layers - n_conv

    # gammas: operator_norm(H) | q_norm(hd) | k_norm(hd) | ffn_norm(H) per layer,
    # then one final embedding_norm(H). Conv layers leave q/k unused; the uniform
    # block keeps per-layer indexing trivial.
    per = (2 * H + 2 * hd) * _F16
    norms = layers * per + H * _F16

    # prefill window
    resid = tokens * H * _F16
    rope = tokens * hd * _F16
    pf_in = resid + rope + norms
    pf_out = tokens * H * _F16
    pf_token_out = pf_in + pf_out

    # decode window (+ persistent conv history rings)
    # Multi-HTP: [0,16) DeviceCollective bootstrap; residual after.
    boot = 16 if int(device_world) > 1 else 0
    dc_hidden = boot
    dc_pos = dc_hidden + H * _F16
    dc_rope = dc_pos + 4
    dc_norms = dc_rope + hd * _F16
    dc_conv_hist = dc_norms + norms
    ring = cfg.conv_l_cache * H * _F16
    dc_in = dc_conv_hist + n_conv * ring
    dc_hidden_out = dc_in  # u32 token written here

    # Multi-token prefill plane past decode window: resid[T,H] || rope[T,hd].
    # ``tokens`` is the plane **capacity** (create_model uses prefill_chunk).
    # generate() may activate a shorter prefix. One map of each weight page
    # then loops T times inside the program (layer-stationary prefill).
    mt_cap = max(0, int(tokens))
    if mt_cap > 1:
        mt_resid_off = _align_up(dc_hidden_out + 4, 128)
        mt_rope_off = mt_resid_off + mt_cap * H * _F16
        dc_in = mt_rope_off + mt_cap * hd * _F16
    else:
        mt_cap = 0
        mt_resid_off = 0
        mt_rope_off = 0

    # KV capacity (attention layers), fp16 K+V.
    # Dual head-TP: each rank stores only its local KV heads (per-HTP cache).
    kv_src = kv_tokens if kv_tokens else (tokens + new_tokens)
    if kv_src < tokens:
        raise ValueError(f"kv_tokens={kv_src} < tokens={tokens}")
    kv_cap = _align_up(kv_src, KV_TILE) or KV_TILE
    world_kv = max(1, int(device_world))
    if world_kv > 1:
        if (cfg.kv_heads % world_kv) != 0:
            raise ValueError(
                f"kv_heads {cfg.kv_heads} not divisible by device_world {world_kv}"
            )
        kv_w = (cfg.kv_heads // world_kv) * cfg.head_dim
    else:
        kv_w = cfg.kv_width
    kv_layer_bytes = 2 * (kv_cap * kv_w * _F16)

    return Layout(
        cfg=cfg,
        layers=layers,
        n_conv=n_conv,
        n_attn=n_attn,
        pf_resid=resid,
        pf_rope=rope,
        pf_norms=norms,
        pf_in=pf_in,
        pf_out=pf_out,
        pf_token_out=pf_token_out,
        dc_hidden=dc_hidden,
        dc_pos=dc_pos,
        dc_rope=dc_rope,
        dc_norms=dc_norms,
        dc_conv_hist=dc_conv_hist,
        dc_in=dc_in,
        dc_hidden_out=dc_hidden_out,
        kv_capacity=kv_cap,
        kv_width=kv_w,
        kv_layer_bytes=kv_layer_bytes,
        per_norm=per,
        conv_slots=conv_layer_slots(cfg),
        attn_slots=attention_layer_slots(cfg),
        mt_cap=mt_cap,
        mt_resid_off=mt_resid_off,
        mt_rope_off=mt_rope_off,
    )


def _f32_to_f16_bytes(arr: np.ndarray) -> bytes:
    return np.asarray(arr, dtype=np.float16).tobytes(order="C")


def fill_rope_one(pos: int, head_dim: int, theta: float) -> bytes:
    """NeoX half-rotate table: cos||sin as f16[head_dim] (half cos + half sin)."""
    half = head_dim // 2
    freq = 1.0 / (theta ** (np.arange(half, dtype=np.float64) / half))
    ang = pos * freq
    cos = np.cos(ang).astype(np.float16)
    sin = np.sin(ang).astype(np.float16)
    # rope_fp16 expects cos||sin interleaved or half-half? Check kernel.
    # Portable NeoX typically uses cos[half]|sin[half] matching x[:half], x[half:].
    return cos.tobytes() + sin.tobytes()


def embed_token(st: SafeTensors, cfg: Lfm25Config, token_id: int) -> bytes:
    """Host embed only: one f16[H] row from tied U8 zp=128 embed table."""
    codes = st.u8("model.embed_tokens.weight")
    scale = st.f32("model.embed_tokens.weight.scale")
    row = (codes[token_id].astype(np.float32) - 128.0) * float(scale[token_id])
    return _f32_to_f16_bytes(row)


class Lfm25VisaModel:
    """Device-backed LFM2.5 runner (visa_server). Prefer :func:`create_model`."""

    def __init__(self) -> None:
        raise RuntimeError("use create_model(...)")

    def free(self) -> None:
        dropped: set = set()
        for attr in ("_body_prog", "_full_prog", "_pf_prog", "_lm_prog"):
            pid = getattr(self, attr, None)
            if pid is not None and pid not in dropped:
                try:
                    self.sess.prog_drop(pid)
                except Exception:
                    pass
                dropped.add(pid)
            setattr(self, attr, None)
        for pid in list(getattr(self, "_body_part_progs", None) or []):
            try:
                self.sess.prog_drop(int(pid))
            except Exception:
                pass
        self._body_part_progs = None
        eid = getattr(self, "_embed_page_id", None)
        if eid is not None:
            try:
                self.sess.page_unmap(int(eid))
            except Exception:
                pass
            self._embed_page_id = None
        for pid in getattr(self, "weight_ids", []) or []:
            try:
                self.sess.page_unmap(pid)
            except Exception:
                pass
        for pid in (getattr(self, "io_id", None), getattr(self, "cache_id", None)):
            if pid is not None:
                try:
                    self.sess.page_unmap(pid)
                except Exception:
                    pass

    def _ensure_embed_page(self) -> int:
        """Upload f16[V][H] embed table once for server auto-decode.

        HOST page (no DSP VA). LFM embed is U8 zp=128 + f32 scale — dequant
        streamed on the client, server only ``ReadPage`` one row per token.
        """
        eid = getattr(self, "_embed_page_id", None)
        if eid is not None:
            return int(eid)
        codes = self.st.u8("model.embed_tokens.weight")  # [V, H]
        scale = self.st.f32("model.embed_tokens.weight.scale")  # [V]
        V, Hn = int(codes.shape[0]), int(codes.shape[1])
        H = int(self.cfg.hidden)
        if V != int(self.cfg.vocab):
            raise ValueError(f"embed vocab {V} != cfg {self.cfg.vocab}")
        if Hn != H:
            raise ValueError(f"embed hidden {Hn} != cfg {H}")
        total = V * H * 2
        pid = self.sess.alloc_page(PageRole.HOST, Access.READ_ONLY, total)
        chunk = 2048
        for lo in range(0, V, chunk):
            hi = min(V, lo + chunk)
            rows = (codes[lo:hi].astype(np.float32) - 128.0) * scale[lo:hi, None]
            blob = np.asarray(rows, dtype=np.float16).tobytes(order="C")
            self.sess.page_write(pid, lo * H * 2, blob)
        self.sess.page_map(pid)
        self._embed_page_id = pid
        print(
            f"[lfm25] embed table page={pid} "
            f"{total / (1 << 20):.1f} MiB f16[{V},{H}] (HOST, auto_decode)",
            flush=True,
        )
        return pid

    def generate(
        self,
        prompt_ids: Sequence[int],
        max_new_tokens: int = 16,
        *,
        decode_mode: str | None = None,
    ) -> list[int]:
        """Prefill (client) + decode via ``prog_run`` or server auto_decode.

        Weight ownership (single set)::

          * ``self.weight_ids`` — uploaded once in :func:`create_model`
          * **body / full / lm_only progs** — share the same weight handles

        Decode mode (``decode_mode`` or env ``LFM25_DECODE_MODE``)::

          * ``prog_run`` — client per-token loop (production single default)
          * ``auto_decode`` — server ``CMD_GENERATE`` after client prefill

        world=1 defaults to production single: token-serial prefill + prog_run.
        world>1 may use multi-token prefill ring; still only program adds
        DeviceCollective — page schedule is shared with single.
        """
        import os as _os

        mode_raw = (
            decode_mode
            if decode_mode is not None
            else _os.environ.get("LFM25_DECODE_MODE", "prog_run")
        )
        mode = str(mode_raw).strip().lower()
        if mode in ("auto", "server", "generate"):
            mode = "auto_decode"
        if mode not in ("prog_run", "auto_decode"):
            raise ValueError(
                f"decode_mode must be prog_run|auto_decode (got {mode_raw!r})"
            )

        ids = [int(t) for t in prompt_ids]
        if not ids:
            raise ValueError("empty prompt")
        max_new = int(max_new_tokens)
        C = len(ids)
        world = int(getattr(self, "device_world", 1) or 1)
        max_prompt = int(getattr(self, "_max_prompt", self.cfg.prefill_chunk))
        # Layout must match create_model arenas: world=1 has no mt plane;
        # world>1 reserves mt resid||rope capacity for layer-stationary prefill.
        lay_tokens = 1 if world == 1 else max_prompt
        lay = make_layout(
            self.cfg,
            self.cfg.n_layers,
            lay_tokens,
            max_new,
            kv_tokens=max(C, max_prompt) + max_new,
            device_world=world,
        )
        self.layout = lay
        # Layer-stationary multi-token prefill when plane fits the prompt.
        # Dual default: **one multi-child body pipeline** (serial Launch +
        # 2-page ring) — same Execute path as decode. Avoids host-seq
        # Run+Reclaim per part (dominated TTFT). Opt out: LFM25_PREFILL_MT=0.
        # Legacy host-seq: LFM25_DUAL_MT_SEQ=1.
        #
        # world=1 matches production single: token-serial prefill by default
        # (no mt_ring). Opt in: LFM25_PREFILL_MT=1.
        import os as _os

        mt_env = _os.environ.get("LFM25_PREFILL_MT", "").strip().lower()
        if world == 1:
            mt_allow = mt_env in ("1", "true", "yes", "on")
            use_mt = (
                mt_allow
                and C >= 2
                and int(lay.mt_cap) >= C
                and int(lay.mt_resid_off) > 0
            )
        else:
            mt_deny = mt_env in ("0", "false", "no", "off")
            use_mt = (
                C >= 2
                and int(lay.mt_cap) >= C
                and int(lay.mt_resid_off) > 0
                and not mt_deny
            )
        seq_env = _os.environ.get("LFM25_DUAL_MT_SEQ", "").strip().lower()
        dual_mt_seq = bool(
            use_mt and world > 1 and seq_env in ("1", "true", "yes", "on")
        )

        window = resolve_resident_window(device_world=world)
        # Rebuild program images only when geometry changes; weight pages are
        # model-lifetime and always shared by body + full.
        layout_key = (
            C,
            max_new,
            tuple(self.layer_list),
            window,
            len(self.weight_ids),
            world,
            use_mt,
            dual_mt_seq,
        )
        if getattr(self, "_gen_layout_key", None) != layout_key:
            for attr in ("_pf_prog", "_body_prog", "_full_prog", "_lm_prog"):
                old = getattr(self, attr, None)
                if old is not None:
                    try:
                        self.sess.prog_drop(old)
                    except Exception:
                        pass
                    setattr(self, attr, None)
            for pid in list(getattr(self, "_body_part_progs", None) or []):
                try:
                    self.sess.prog_drop(int(pid))
                except Exception:
                    pass
            self._body_part_progs = None
            self._gen_layout_key = layout_key

        # Prefill body: multi-token (n_tok=C) or token-serial; MoE HMX fused.
        # Decode full: M=1 + lm_head (lm may be folded into last weight page).
        if world == 1 and not use_mt:
            # Match production single program images + pack.
            body_parts = self._build_paged_parts_single(
                lay, with_lm_head=False, phase="prefill"
            )
            full_parts = self._build_paged_parts_single(
                lay, with_lm_head=True, phase="decode"
            )
            lm_parts = []
        else:
            body_parts = self._build_paged_parts(
                lay,
                with_lm_head=False,
                phase="prefill",
                num_tokens=(C if use_mt else 1),
            )
            full_parts = self._build_paged_parts(
                lay, with_lm_head=True, phase="decode", num_tokens=1
            )
            lm_parts = self._build_lm_only_part(lay) if use_mt else []
        # Sanity: every body/full child weight id is model weight or collective.
        shared = set(int(x) for x in self.weight_ids)
        coll_id = getattr(self, "collective_id", None)
        if coll_id is not None:
            shared.add(int(coll_id))
        for tag, parts in (
            ("body", body_parts),
            ("full", full_parts),
            ("lm", lm_parts),
        ):
            for _img, wids in parts:
                for w in wids:
                    if int(w) not in shared:
                        raise RuntimeError(
                            f"[lfm25] {tag} weight id {w} not in "
                            f"shared weight_ids={self.weight_ids} "
                            f"collective_id={coll_id}"
                        )
        prefill_mode = (
            "dual_mt_seq" if dual_mt_seq else ("mt_ring" if use_mt else "token_serial")
        )
        print(
            f"[lfm25] paged body={len(body_parts)} full={len(full_parts)} "
            f"lm_only={len(lm_parts)} window={window} "
            f"shared_weight_pages={len(self.weight_ids)} "
            f"collective_id={coll_id} "
            f"prefill_mt={'yes n=' + str(C) if use_mt else 'no'} "
            f"prefill_mode={prefill_mode} "
            f"prefill_chunk={self.cfg.prefill_chunk} "
            f"moe_prefill={self.cfg.moe_prefill_engine}/"
            f"{self.cfg.moe_prefill_parallel} "
            f"moe_decode={self.cfg.moe_decode_engine}/"
            f"{self.cfg.moe_decode_parallel}",
            flush=True,
        )

        extras = [self.cache_id]
        # Register before TTFT; keep handles (no cold re-register).
        if dual_mt_seq:
            # Legacy: one registered program per weight page + host reclaim.
            self._body_prog = None
            if getattr(self, "_body_part_progs", None) is None:
                progs: list[int] = []
                for part in body_parts:
                    pid = self.sess.prog_register_paged(
                        self.io_id,
                        [part],
                        extra_io_page_ids=extras,
                        resident_window=window,
                    )
                    progs.append(int(pid))
                self._body_part_progs = progs
                print(
                    f"[lfm25] registered dual body parts={len(progs)} "
                    f"window={window} (legacy seq+reclaim)",
                    flush=True,
                )
        elif getattr(self, "_body_prog", None) is None:
            # Default (single + dual): multi-child body, map-under-Launch ring.
            self._body_part_progs = None
            self._body_prog = self.sess.prog_register_paged(
                self.io_id, body_parts, extra_io_page_ids=extras, resident_window=window
            )
            print(
                f"[lfm25] registered body={self._body_prog} "
                f"parts={len(body_parts)} window={window} "
                f"(paged multi-child, map-under-Launch)",
                flush=True,
            )
        if getattr(self, "_full_prog", None) is None:
            self._full_prog = self.sess.prog_register_paged(
                self.io_id, full_parts, extra_io_page_ids=extras, resident_window=window
            )
            print(
                f"[lfm25] registered full={self._full_prog} "
                f"(shared weights, map-under-Launch)",
                flush=True,
            )
        if use_mt and getattr(self, "_lm_prog", None) is None:
            self._lm_prog = self.sess.prog_register_paged(
                self.io_id, lm_parts, extra_io_page_ids=extras, resident_window=window
            )
            print(f"[lfm25] registered lm_only={self._lm_prog}", flush=True)
        self._pf_prog = self._body_prog

        self.sess.page_zero(self.cache_id)
        self.sess.page_zero(self.io_id)

        def _write_io_payload(payload: bytes) -> None:
            max_slot = int(getattr(self, "collective_max_slot", 0) or 0)
            if world > 1:
                for r in range(world):
                    self.sess.page_write_device(self.io_id, r, 0, payload)
                    if max_slot > 0:
                        boot = struct.pack("<4I", 0x44434254, r, world, max_slot)
                        self.sess.page_write_device(self.io_id, r, 0, boot)
            else:
                self.sess.page_write(self.io_id, 0, payload)

        ap_prog_us: list[float] = []
        ap_write_us: list[float] = []

        def _run_token_serial(token_id: int, pos: int, *, sample: bool) -> int:
            """Token-serial step matching production single (page_write + prog_run).

            When ``sample``, records pure ``prog_run`` wall (same meter as single
            17.x TPS gate) plus page_write separately.
            """
            row = embed_token(self.st, self.cfg, token_id)
            rope = fill_rope_one(pos, self.cfg.head_dim, self.cfg.rope_theta)
            # Same write window as production single: through conv_hist start.
            # (history rings stay on device after page_zero; only act/pos/rope.)
            end = max(int(lay.dc_rope) + len(rope), int(lay.dc_pos) + 4)
            end = max(end, int(lay.dc_hidden) + len(row))
            # Match single: write up to dc_conv_hist (includes norms slot zeros).
            end = max(end, int(lay.dc_conv_hist))
            io = bytearray(end)
            io[lay.dc_hidden : lay.dc_hidden + len(row)] = row
            struct.pack_into("<I", io, lay.dc_pos, pos)
            io[lay.dc_rope : lay.dc_rope + len(rope)] = rope
            tw0 = time.time()
            _write_io_payload(bytes(io))
            tw1 = time.time()
            prog = int(self._full_prog) if sample else int(self._body_prog)
            tr0 = time.time()
            self.sess.prog_run(prog)
            tr1 = time.time()
            if sample:
                ap_write_us.append((tw1 - tw0) * 1e6)
                ap_prog_us.append((tr1 - tr0) * 1e6)
            if not sample:
                return -1
            raw = self.sess.page_read(self.io_id, lay.dc_hidden_out, 4)
            return int(struct.unpack_from("<I", raw, 0)[0])

        t0 = time.time()
        next_id = 0
        prefill_prog_for_auto = 0  # 0 ⇒ server skips prefill Run
        if use_mt:
            # Layer-stationary: map each weight page once for all C tokens.
            H = self.cfg.hidden
            hd = self.cfg.head_dim
            resid_blob = bytearray()
            rope_blob = bytearray()
            for i, tid in enumerate(ids):
                resid_blob.extend(embed_token(self.st, self.cfg, tid))
                rope_blob.extend(fill_rope_one(i, hd, self.cfg.rope_theta))
            # Write multi-token plane + bootstrap; conv hist zeroed by page_zero.
            io = bytearray(self.io_bytes)
            io[lay.mt_resid_off : lay.mt_resid_off + len(resid_blob)] = resid_blob
            io[lay.mt_rope_off : lay.mt_rope_off + len(rope_blob)] = rope_blob
            end = max(lay.mt_rope_off + len(rope_blob), lay.dc_conv_hist)
            _write_io_payload(bytes(io[:end]))
            part_progs = getattr(self, "_body_part_progs", None)
            if part_progs:
                # Legacy dual_mt_seq: Run+Reclaim each part (peak 1 page).
                for pid in part_progs:
                    self.sess.prog_run(int(pid))
                    self.sess.prog_reclaim_prefetch(int(pid))
                mt_tag = f"mt_seq×{len(part_progs)}+lm×1"
            else:
                # Multi-child ring Execute (single + dual default): one Run
                # slides weight pages under Launch — much lower TTFT than seq.
                self.sess.prog_run(int(self._body_prog))
                try:
                    self.sess.prog_reclaim_prefetch(int(self._body_prog))
                except Exception:
                    pass
                n_parts = len(body_parts)
                mt_tag = f"mt_ring×{n_parts}+lm×1"
            # Last residual row → decode window for lm_head.
            last_off = lay.mt_resid_off + (C - 1) * H * 2
            last_row = self.sess.page_read(self.io_id, last_off, H * 2)
            if world > 1:
                for r in range(world):
                    self.sess.page_write_device(self.io_id, r, lay.dc_hidden, last_row)
            else:
                self.sess.page_write(self.io_id, lay.dc_hidden, last_row)
            self.sess.prog_run(int(self._lm_prog))
            try:
                self.sess.prog_reclaim_prefetch(int(self._lm_prog))
            except Exception:
                pass
            raw = self.sess.page_read(self.io_id, lay.dc_hidden_out, 4)
            next_id = int(struct.unpack_from("<I", raw, 0)[0])
            ttft = time.time() - t0
            print(
                f"[lfm25] TTFT={ttft * 1000:.1f}ms (prefill n={C} {mt_tag})", flush=True
            )
            prefill_prog_for_auto = 0
        else:
            # Token-serial prefill on client; first sample token at dc_hidden_out.
            for i, tid in enumerate(ids):
                next_id = _run_token_serial(tid, i, sample=(i == C - 1))
            try:
                self.sess.prog_reclaim_prefetch(int(self._full_prog))
            except Exception:
                pass
            ttft = time.time() - t0
            print(
                f"[lfm25] TTFT={ttft * 1000:.1f}ms (prefill n={C} "
                f"body×{max(0, C - 1)}+full×1)",
                flush=True,
            )
            prefill_prog_for_auto = 0

        out = list(ids)
        if next_id == self.cfg.eos_token_id or max_new <= 1:
            if next_id != self.cfg.eos_token_id and max_new >= 1:
                out.append(next_id)
            return out
        out.append(next_id)

        if mode == "prog_run":
            # Production single path: client per-token page_write + prog_run.
            t1 = time.time()
            for step in range(1, max_new):
                pos = len(out) - 1
                next_id = _run_token_serial(out[-1], pos, sample=True)
                if next_id == self.cfg.eos_token_id:
                    break
                out.append(next_id)
            dt = time.time() - t1
            n_dec = max(1, len(out) - C - 1)
            print(
                f"[lfm25] decode {len(out) - C} new (after first) in "
                f"{dt:.2f}s ({dt / n_dec:.2f}s/tok) mode=prog_run",
                flush=True,
            )
            if ap_prog_us:
                mean_prog = sum(ap_prog_us) / len(ap_prog_us)
                mean_wr = sum(ap_write_us) / max(1, len(ap_write_us))
                print(
                    f"[lfm25.attr] AP sample tokens={len(ap_prog_us)} "
                    f"mean page_write={mean_wr:.0f}us "
                    f"mean prog_run={mean_prog:.0f}us "
                    f"({1000.0 / (mean_prog / 1000.0):.1f} TPS if only "
                    f"prog_run)",
                    flush=True,
                )
            return out

        # ---- auto_decode: server CMD_GENERATE after client prefill ----
        norms_blob = b"\x00\x00\x00\x00"
        embed_pid = self._ensure_embed_page()
        max_slot = int(getattr(self, "collective_max_slot", 0) or 0)
        if world > 1 and max_slot > 0:
            for r in range(world):
                boot = struct.pack("<4I", 0x44434254, r, world, max_slot)
                self.sess.page_write_device(self.io_id, r, 0, boot)

        r = self.sess.generate(
            int(prefill_prog_for_auto),
            int(self._full_prog),
            int(self.io_id),
            max_new=int(max_new),
            eos_id=int(self.cfg.eos_token_id),
            prompt_len=int(C),
            pf_token_off=int(lay.dc_hidden_out),
            dc_token_off=int(lay.dc_hidden_out),
            dc_pos_off=int(lay.dc_pos),
            dc_hidden_bytes=int(self.cfg.hidden) * 2,
            dc_rope_off=int(lay.dc_rope),
            embed_page=int(embed_pid),
            hidden_pad=int(self.cfg.hidden),
            head_dim_pad=int(self.cfg.head_dim),
            rope_theta=float(self.cfg.rope_theta),
            logical_head_dim=int(self.cfg.head_dim),
            dc_norms_off=int(lay.dc_norms),
            norms_bytes=norms_blob,
        )
        gen = list(r["tokens"])
        if not gen:
            raise RuntimeError("[lfm25] auto_decode returned empty tokens")
        if int(gen[0]) != int(next_id):
            print(
                f"[lfm25] warn: auto_decode first_tok={gen[0]} "
                f"!= prefill {next_id} (using server list)",
                flush=True,
            )
            out = list(ids) + [int(t) for t in gen]
        else:
            out.extend(int(t) for t in gen[1:])
        dec_ms = float(r.get("decode_ms", 0.0))
        dec_steps = int(r.get("decode_steps", 0))
        n_new = max(0, len(out) - C)
        if dec_steps > 0 and dec_ms > 0:
            print(
                f"[lfm25] auto_decode {dec_steps} steps in {dec_ms / 1000:.2f}s "
                f"({dec_ms / dec_steps:.1f}ms/tok server) "
                f"tps={float(r.get('tps', float('nan'))):.2f} "
                f"new={n_new}",
                flush=True,
            )
        else:
            print(
                f"[lfm25] auto_decode new={n_new} (no extra decode steps)", flush=True
            )
        return out

    def _build_paged_parts_single(
        self,
        lay: Layout,
        *,
        with_lm_head: bool = True,
        phase: str = "decode",
    ) -> list[tuple[bytes, list[int]]]:
        """world=1: same program build as production single (no resid_role)."""
        from lfm2_5_8b_a1b.program_wh_single import build_token_program_wh

        parts: list[tuple[bytes, list[int]]] = []
        ranges = list(getattr(self, "part_layer_ranges", []) or [])
        for pi, (lo, hi) in enumerate(ranges):
            layer_ids = [li for li in range(lo, hi) if li in set(self.layer_list)]
            if not layer_ids:
                continue
            local_maps = _rebase_maps_local(self.layer_maps, layer_ids, global_page=pi)
            img = build_token_program_wh(
                lay,
                self.cfg,
                layer_ids,
                local_maps,
                lm_meta=None,
                run_lm_head=False,
                phase=phase,
            )
            wids = [int(self.weight_ids[pi])]
            parts.append((img, wids))
            if with_lm_head:
                print(
                    f"[lfm25] part {pi} layers=[{lo},{hi}) phase={phase} "
                    f"prog={len(img)}B weight={wids}",
                    flush=True,
                )
        if with_lm_head:
            lm_page = int(self.lm_meta["page"])
            lm_local = {
                "page": 0,
                "codes_off": int(self.lm_meta["codes_off"]),
                "nsum_off": int(self.lm_meta.get("nsum_off", -1)),
                "scale_off": int(self.lm_meta["scale_off"]),
                "vocab": int(self.lm_meta["vocab"]),
                "hidden": int(self.lm_meta["hidden"]),
                "tile_rows": int(self.lm_meta.get("tile_rows", 1024)),
                "nsum_is_f32": int(self.lm_meta.get("nsum_is_f32", 0)),
                "scale_is_f32": int(self.lm_meta.get("scale_is_f32", 0)),
                "embedding_norm_page": 0,
                "embedding_norm_off": int(self.lm_meta["embedding_norm_off"]),
            }
            empty_maps: list[dict[str, tuple[int, int, int]]] = [
                {} for _ in range(self.cfg.n_layers)
            ]
            img_lm = build_token_program_wh(
                lay,
                self.cfg,
                [],
                empty_maps,
                lm_meta=lm_local,
                run_lm_head=True,
                phase="decode",
            )
            wids_lm = [int(self.weight_ids[lm_page])]
            parts.append((img_lm, wids_lm))
            print(
                f"[lfm25] part lm page={lm_page} prog={len(img_lm)}B weight={wids_lm}",
                flush=True,
            )
        return parts

    def _build_lm_only_part(
        self,
        lay: Layout,
    ) -> list[tuple[bytes, list[int]]]:
        """Single-token lm_head child (after multi-token body handoff)."""
        from lfm2_5_8b_a1b.program_wh import build_token_program_wh

        world = int(getattr(self, "device_world", 1) or 1)
        coll_id = getattr(self, "collective_id", None)
        lm_page = int(self.lm_meta["page"])
        lm_local = {
            "page": 0,
            "codes_off": int(self.lm_meta["codes_off"]),
            "nsum_off": int(self.lm_meta.get("nsum_off", -1)),
            "scale_off": int(self.lm_meta["scale_off"]),
            "vocab": int(self.lm_meta["vocab"]),
            "vocab_base": int(self.lm_meta.get("vocab_base", 0)),
            "hidden": int(self.lm_meta["hidden"]),
            "tile_rows": int(self.lm_meta.get("tile_rows", 1024)),
            "nsum_is_f32": int(self.lm_meta.get("nsum_is_f32", 0)),
            "scale_is_f32": int(self.lm_meta.get("scale_is_f32", 0)),
            "embedding_norm_page": 0,
            "embedding_norm_off": int(self.lm_meta["embedding_norm_off"]),
        }
        # Separate registered program after dual_mt_seq reclaim — residual is
        # on the contract slot (host wrote last residual row to IO[dc_hidden]).
        from lfm2_5_8b_a1b.cross_program_contract import CrossProgramResidRole

        img = build_token_program_wh(
            lay,
            self.cfg,
            layers=[],
            layer_maps=[],
            lm_meta=lm_local,
            run_lm_head=True,
            phase="decode",
            device_world=world,
            num_tokens=1,
            resid_role=CrossProgramResidRole.LM_ONLY_EXTERNAL,
        )
        wids = [int(self.weight_ids[lm_page])]
        if world > 1 and coll_id is not None:
            wids.append(int(coll_id))
        print(
            f"[lfm25] part lm_only page={lm_page} prog={len(img)}B weight={wids}",
            flush=True,
        )
        return [(img, wids)]

    def _build_paged_parts(
        self,
        lay: Layout,
        *,
        with_lm_head: bool = True,
        phase: str = "decode",
        num_tokens: int = 1,
    ) -> list[tuple[bytes, list[int]]]:
        """Build (program, weight_page_ids) for ``prog_register_paged``.

        ``with_lm_head=False`` yields layer-only body (prefill intermediate
        tokens) — skips mapping the 254 MiB lm page and full vocab argmax.

        ``phase``: ``"prefill"`` → MoE HMX fused; ``"decode"`` → MoE HVX-EP.
        ``num_tokens``: ``>1`` multi-token prefill body (layer-stationary).

        Decode M=1 multi-child **must** use
        :class:`~lfm2_5_8b_a1b.cross_program_contract.CrossProgramResidRole`
        (residual slot ``IO[dc_hidden]``). Cross-program without that contract
        is invalid.

        When ``device_world>1``, every part binds
        ``weights=[layer_or_lm, collective]`` so skel bootstrap can wire
        DeviceCollective (weights[1]).
        """
        from lfm2_5_8b_a1b.cross_program_contract import CrossProgramResidRole
        from lfm2_5_8b_a1b.program_wh import build_token_program_wh

        world = int(getattr(self, "device_world", 1) or 1)
        n_tok = max(1, int(num_tokens))
        coll_id = getattr(self, "collective_id", None)
        parts: list[tuple[bytes, list[int]]] = []
        op_specs: list[list[tuple[str, int]]] = list(
            getattr(self, "part_op_specs", None) or []
        )
        if not op_specs:
            # Compat: rebuild full-layer steps from part_layer_ranges.
            ranges = list(getattr(self, "part_layer_ranges", []) or [])
            for lo, hi in ranges:
                steps = []
                for li in range(lo, hi):
                    if li in set(self.layer_list):
                        steps.append(("mixer", li))
                        steps.append(("ffn", li))
                if steps:
                    op_specs.append(steps)
        n_body = len(op_specs)
        lm_page = int(self.lm_meta["page"]) if with_lm_head else -1
        lm_colocated = bool(
            with_lm_head
            and self.lm_meta.get("colocated_with_body", False)
            and 0 <= lm_page < n_body
        )
        # When lm_head shares the last body weight page, fold it into that
        # child (one less Launch). Separate lm child only if dedicated page.
        separate_lm = bool(with_lm_head and not lm_colocated)

        def _lm_local_meta() -> dict[str, int]:
            return {
                "page": 0,
                "codes_off": int(self.lm_meta["codes_off"]),
                "nsum_off": int(self.lm_meta.get("nsum_off", -1)),
                "scale_off": int(self.lm_meta["scale_off"]),
                "vocab": int(self.lm_meta["vocab"]),
                "vocab_base": int(self.lm_meta.get("vocab_base", 0)),
                "hidden": int(self.lm_meta["hidden"]),
                "tile_rows": int(self.lm_meta.get("tile_rows", 1024)),
                "nsum_is_f32": int(self.lm_meta.get("nsum_is_f32", 0)),
                "scale_is_f32": int(self.lm_meta.get("scale_is_f32", 0)),
                "embedding_norm_page": 0,
                "embedding_norm_off": int(self.lm_meta["embedding_norm_off"]),
            }

        for idx, steps in enumerate(op_specs):
            layer_ids = sorted({int(li) for _, li in steps})
            local_maps = _rebase_maps_local(self.layer_maps, layer_ids, global_page=idx)
            fold_lm = bool(lm_colocated and idx == lm_page and n_tok == 1)
            # Prefill body must not run lm_head even if weights co-located.
            fold_lm = fold_lm and with_lm_head and phase == "decode"
            role = None
            if n_tok == 1:
                if fold_lm:
                    role = CrossProgramResidRole.LM_HEAD
                else:
                    role = CrossProgramResidRole.for_layer_child(
                        idx, n_layer_parts=n_body, with_lm_head=separate_lm
                    )
            lm_arg = _lm_local_meta() if fold_lm else None
            img = build_token_program_wh(
                lay,
                self.cfg,
                layer_ids,
                local_maps,
                lm_meta=lm_arg,
                run_lm_head=fold_lm,
                phase=phase,
                device_world=world,
                num_tokens=n_tok,
                resid_role=role,
                layer_steps=steps,
            )
            wids = [int(self.weight_ids[idx])]
            if world > 1 and coll_id is not None:
                wids.append(int(coll_id))
            parts.append((img, wids))
            if with_lm_head or n_tok > 1:
                role_s = role.value if role is not None else "mt_plane"
                atoms = ",".join(f"{k[0]}{li}" for k, li in steps)
                lm_tag = "+lm_head" if fold_lm else ""
                print(
                    f"[lfm25] part {idx} atoms=[{atoms}]{lm_tag} "
                    f"phase={phase} world={world} n_tok={n_tok} "
                    f"resid_role={role_s} "
                    f"prog={len(img)}B weight={wids}",
                    flush=True,
                )

        if separate_lm:
            empty_maps: list[dict[str, tuple[int, int, int]]] = [
                {} for _ in range(self.cfg.n_layers)
            ]
            img_lm = build_token_program_wh(
                lay,
                self.cfg,
                [],
                empty_maps,
                lm_meta=_lm_local_meta(),
                run_lm_head=True,
                phase="decode",
                device_world=world,
                num_tokens=1,
                resid_role=CrossProgramResidRole.LM_HEAD,
            )
            wids_lm = [int(self.weight_ids[lm_page])]
            if world > 1 and coll_id is not None:
                wids_lm.append(int(coll_id))
            parts.append((img_lm, wids_lm))
            print(
                f"[lfm25] part lm page={lm_page} prog={len(img_lm)}B "
                f"weight={wids_lm} resid_role=lm_head (dedicated page)",
                flush=True,
            )
        if not parts:
            raise RuntimeError("no paged parts built")
        return parts


def resolve_resident_window(*, device_world: int = 1) -> int:
    """Server PagedPipeline rolling contract (K in 1..N-1 → TokenPrefetch).

    Hardcoded (no ENV) — matches Python dual ~27 / single ~21 product path:

      * world=1 → ``K=1`` (2-page TokenPrefetch ring)
      * world≥2 → ``K=2`` (same peak-2 pipeline; dual TP weight remap)

    Pin-all (``K=0``) is never used for multi-hundred-MiB LFM pages.
    """
    return 2 if int(device_world) > 1 else 1


def _rebase_maps_local(
    layer_maps: Sequence[dict[str, tuple[int, int, int]]],
    layer_ids: Sequence[int],
    *,
    global_page: int,
) -> list[dict[str, tuple[int, int, int]]]:
    """Copy maps for weights that live on ``global_page``; local page index 0.

    Operator-atom packing may place mixer and ffn of the same layer on
    different pages — only tensors on this part's page are rebound.
    """
    out: list[dict[str, tuple[int, int, int]]] = [{} for _ in range(len(layer_maps))]
    for li in layer_ids:
        for name, (pg, off, nb) in layer_maps[li].items():
            if int(pg) != int(global_page):
                continue  # other atom of this layer lives on another page
            out[li][name] = (0, int(off), int(nb))
    return out


def create_model(
    dev: Device,
    *,
    repo: str,
    max_new: int = 16,
    max_prompt: int | None = None,
    layers: list[int] | None = None,
    device_world: int | None = None,
    **kwargs,
) -> Lfm25VisaModel:
    """Pack multi-page WH-I4 weights and map them for paged generate.

    Default runs the full 24-layer hybrid graph. Pass ``layers=[0,1]`` for a
    dense-only smoke, or ``layers=[3]`` for a single MoE layer (real
    ``moe_router`` + expert SwiGLU over all 32 experts).

    Prefill MoE = HMX fused; decode MoE = HVX-EP. Expert bank is classic
    full-K WH-I8 (no TP col-shard). ``max_prompt`` defaults to
    ``cfg.prefill_chunk`` (128).

    ``device_world`` / env ``LFM25_DEVICE_WORLD``: 1 (default) or 2 for multi-HTP
    TP. Dual needs visa_server with ``REFFT_HEXAGON_PHYSICAL_HTP_COUNT=2``.
    world>1: dense FFN + MoE intermediate (I//world) + F16 DeviceCollective
    AllReduce; Attn GQA **head-TP** (Q/K/V column-shard heads, O row-shard +
    F16 AllReduce; local KV cache per rank); tied lm_head **vocab-TP**
    (V//world + AllReduce MAX score/token); short-conv / router full-
    replicate. world=1 stays rank0-only even on a dual physical server.
    """
    import os

    from lfm2_5_8b_a1b.pack_wh import pack_model_pages

    cfg = Lfm25Config.from_env()
    if max_prompt is None:
        max_prompt = int(cfg.prefill_chunk)
    world = int(
        device_world
        if device_world is not None
        else os.environ.get("LFM25_DEVICE_WORLD", "1")
    )
    if world not in (1, 2):
        raise ValueError(f"device_world must be 1 or 2 (got {world})")
    st = SafeTensors(repo)
    layer_list = list(layers) if layers is not None else list(range(cfg.n_layers))
    print(
        f"[lfm25] packing WH multi-page layers={layer_list} "
        f"from {repo}… world={world} (one weight set for prefill+decode; "
        f"prefill_chunk={cfg.prefill_chunk} "
        f"moe_prefill={cfg.moe_prefill_engine}/{cfg.moe_prefill_parallel} "
        f"moe_decode={cfg.moe_decode_engine}/{cfg.moe_decode_parallel})",
        flush=True,
    )
    t0 = time.time()
    # world=1: use the same capacity-fill pack as production single (contiguous
    # layer ranges, dedicated lm page) — not dual atom=mixer|ffn packing.
    # world>1: multi-HTP atom pack with TP shards per rank.
    pages_by_rank: list[list[bytes]]
    part_op_specs: Any
    if world == 1:
        from lfm2_5_8b_a1b.pack_wh_single import (
            pack_model_pages as pack_model_pages_single,
        )

        pages, layer_maps, lm_meta, part_ranges = pack_model_pages_single(
            st, cfg, layer_list
        )
        # Compat with atom builder: full-layer mixer+ffn steps per page.
        part_op_specs = None
        pages_by_rank = [pages]
        pack_tag = "single_layer_pack"
    else:
        # Rank0 maps define page layout; rank1 re-packs TP shards into same offsets.
        pages, layer_maps, lm_meta, part_ranges, part_op_specs = pack_model_pages(
            st, cfg, layer_list, device_rank=0, device_world=world
        )
        pages_by_rank = [pages]
        for r in range(1, world):
            pr, _, _, _, _ = pack_model_pages(
                st, cfg, layer_list, device_rank=r, device_world=world
            )
            if len(pr) != len(pages):
                raise RuntimeError(
                    f"rank {r} pack page count {len(pr)} != rank0 {len(pages)}"
                )
            for i, (a, b) in enumerate(zip(pages, pr)):
                if len(a) != len(b):
                    raise RuntimeError(
                        f"rank {r} page {i} size {len(b)} != rank0 {len(a)}"
                    )
            pages_by_rank.append(pr)
        pack_tag = "atom=mixer|ffn"
    n_body = len(part_op_specs) if part_op_specs is not None else len(part_ranges)
    print(
        f"[lfm25] packed {len(pages)} pages × world={world} in "
        f"{time.time() - t0:.1f}s "
        f"total={sum(len(p) for p in pages) / (1 << 20):.1f} MiB/rank "
        f"body_pages={n_body} layer_spans={part_ranges} "
        f"lm_page={lm_meta['page']} ({pack_tag}; shared body+full)",
        flush=True,
    )

    # world=1: match production single layout (no multi-token plane).
    # world>1: tokens=max_prompt reserves mt resid||rope for layer-stationary
    # prefill (map each weight page once for the whole prompt).
    lay_tokens = 1 if world == 1 else max_prompt
    lay = make_layout(
        cfg,
        cfg.n_layers,
        lay_tokens,
        max_new,
        kv_tokens=max_prompt + max_new,
        device_world=world,
    )
    io_need = max(lay.dc_in + 64, lay.dc_hidden_out + 4) + 4096
    io_need = _align_up(io_need, 2 << 20)
    cache_need = max(8 << 20, lay.kv_layer_bytes * max(1, lay.n_attn))
    cache_need = _align_up(cache_need, 2 << 20)
    # Arenas sized to need — every MiB steals from weight ring (glm46v rule).
    native = int(os.environ.get("REFFT_NATIVE_MB", "8")) << 20
    cache_need = min(cache_need, int(os.environ.get("REFFT_CACHE_MB", "16")) << 20)
    io_need = min(io_need, int(os.environ.get("REFFT_IO_MB", "4")) << 20)
    print(
        f"[lfm25] runtime native={native >> 20} cache={cache_need >> 20} "
        f"io={io_need >> 20} MiB "
        f"window={resolve_resident_window(device_world=world)} "
        f"device_world={world}",
        flush=True,
    )
    dev.runtime_config(native=native, cache=cache_need, io=io_need)
    sess = dev.session()

    weight_ids = []
    for pi, blob0 in enumerate(pages_by_rank[0]):
        pid = sess.alloc_page(PageRole.WEIGHT, Access.READ_ONLY, len(blob0))
        chunk = 8 << 20
        for r, rank_pages in enumerate(pages_by_rank):
            blob = rank_pages[pi]
            for off in range(0, len(blob), chunk):
                piece = blob[off : off + chunk]
                if world > 1:
                    sess.page_write_device(pid, r, off, piece)
                else:
                    sess.page_write(pid, off, piece)
        weight_ids.append(pid)
        print(
            f"[lfm25] weight page id={pid} {len(blob0) >> 20} MiB "
            f"×{world} ranks (upload once; body+full share; ring maps)",
            flush=True,
        )

    # DeviceCollective communicator (shared uncached arena across HTPs).
    collective_id = None
    collective_max_slot = 0
    if world > 1:
        # Decode residual AR: f16[H] = H*2 (legacy f32 pad H*4).
        # Multi-token prefill batch AR: f16[C,H] = mt_cap * H * 2 so one
        # AllReduce covers the whole prompt plane (Megatron-style count).
        mt_plane = max(0, int(lay.mt_cap)) * int(cfg.hidden) * 2
        collective_max_slot = max(8192, int(cfg.hidden) * 4, mt_plane)
        # Match C++ DeviceCollectiveSharedHeader v3 geometry (128B flags × 8).
        flag_bytes = 128
        max_world = 4
        header_raw = 32 + 2 * max_world * flag_bytes  # arrive + leave
        header_bytes = (header_raw + 127) & ~127
        slot_stride = (collective_max_slot + 127) & ~127
        arena_bytes = header_bytes + slot_stride * world
        arena_bytes = max(arena_bytes, 64 << 10)
        collective_id = sess.alloc_weight_uncached(arena_bytes)
        sess.page_zero(collective_id)
        # DeviceCollectiveSharedHeader (v3) first fields only; rest zeroed.
        hdr = bytearray(header_bytes)
        struct.pack_into(
            "<8I",
            hdr,
            0,
            0x44434F4C,  # magic 'DCOL'
            3,  # kDeviceCollectiveSharedVersion
            world,
            collective_max_slot,
            slot_stride,
            header_bytes,
            0,  # aborted
            0,  # pad0
        )
        sess.page_write(collective_id, 0, bytes(hdr))
        print(
            f"[lfm25] collective page id={collective_id} "
            f"arena={arena_bytes} header={header_bytes} "
            f"max_slot={collective_max_slot}",
            flush=True,
        )

    io_id = sess.alloc_page(PageRole.IO, Access.READ_WRITE, io_need)
    cache_id = sess.alloc_page(PageRole.CACHE, Access.READ_WRITE, cache_need)
    sess.page_zero(cache_id)
    sess.page_map(io_id)
    sess.page_map(cache_id)

    m = Lfm25VisaModel.__new__(Lfm25VisaModel)
    m.cfg = cfg
    m.st = st
    m.dev = dev
    m.sess = sess
    m.weight_ids = weight_ids
    m.collective_id = collective_id
    m.collective_max_slot = collective_max_slot
    m.device_world = world
    m.io_id = io_id
    m.cache_id = cache_id
    m.io_bytes = io_need
    m.layout = lay
    m.layer_maps = layer_maps
    m.lm_meta = lm_meta
    m.part_layer_ranges = part_ranges
    m.part_op_specs = part_op_specs  # List[List[(mixer|ffn, layer)]]
    m.parts = part_ranges  # alias for debug
    m.layer_list = layer_list
    m.max_new = max_new
    m._pf_prog = None
    m._max_prompt = max_prompt
    return m


__all__ = [
    "Layout",
    "make_layout",
    "conv_layer_slots",
    "attention_layer_slots",
    "create_model",
    "Lfm25VisaModel",
    "Lfm25Config",
    "embed_token",
    "fill_rope_one",
    "resolve_resident_window",
]
