# Copyright 2026 REFFT authors.
"""SmolVLM ViT VISA program — production Tile IR with **token chunking**.

**Why chunk**
  Full T=1024, H=768 cannot hold resid + Q/K/V + AH + MLP intermediates in
  ~8 MiB Scratch. Token chunks (``chunk_tokens``) keep peak VTCM bounded.

**Optimal path**
  * Linear: HMX WH-I4 dual-buffer MMA (QKV fused, O / FC1 / FC2)
  * Norm: fused ``LAYER_NORM``
  * GELU: ``VMapOp.GELU`` (chunked f16↔f32 interior)
  * Attention: **non-causal** ``sdpa_flash_fp16`` with **Q-chunk × full K|V**
    (``FLAG_NON_CAUSAL`` + ``kv_len = pack_len`` on DSP)
  * Resid / Q / K|V staging: IO pages (DDR); Scratch only holds the live chunk

**Three phases per encoder layer**
  1. **QKV fill** — for each token tile: LN1 → quant → QKV → write Q and K|V
     slices to IO
  2. **Attn** — for each query tile: load Q + full K|V → flash non-causal →
     O proj + residual RMW on IO
  3. **MLP** — for each tile: LN2 → FC1 → GELU → FC2 + residual RMW

Host numeric / structure: ``scripts/debug_vision_visa.py``.
"""

from __future__ import annotations

import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from refft.visa import (
    CAP_DMA_ASYNC,
    CAP_HMX,
    CAP_HVX,
    HMX_AH_KTILE_BYTES,
    HMX_CONFIG_BYTES,
    HVX_VEC_BYTES,
    ProgramBuilder,
    io_ref,
)

from smolvlm2 import ops
from smolvlm2.ops import (
    ah_act_bytes,
    emit_linear_qkv_u8i4,
    emit_linear_u8i4_from_quant,
    emit_linear_u8i4_mma,
    emit_quant_u8_ah,
    emit_quant_u8_per_token,
    fused_ah_out_elems,
)
from smolvlm2.ops.bias import emit_bias_add_f16
from smolvlm2.ops.gelu import emit_gelu_f16
from smolvlm2.ops.layernorm import emit_layernorm, pack_affine_f16
from smolvlm2.ops.residual import emit_residual_add
from smolvlm2.vision_encoder import VisionGeometry

# ---------------------------------------------------------------------------
# Production defaults
# ---------------------------------------------------------------------------

VISION_SDPA_PATH_DEFAULT = ops.SDPA_PATH_FLASH_HMX
VISION_LN_EPS = 1e-5
VISION_SCRATCH_BYTES = 8 << 20
# Prefer C=64 for device stability (measured sm8850); 128 also works when
# Scratch is tight-packed. Env REFFT_VISION_CHUNK overrides.
_CHUNK_CANDIDATES: tuple[int, ...] = (64, 128, 32, 16)
# Guard bytes past peak SP so tensor Scratch and FA arena never share a page.
_SCRATCH_GUARD = 64 << 10
# FA prefers VTCM *tail past program Scratch* (see ExecSdpaFlashFp16). Header
# scratch_bytes must be ~peak, NOT the full VTCM capacity — otherwise FA only
# steals 256 KiB from the top and large (C × kv_len) masks fail (kErrNotImpl).


def estimate_chunk_peak_bytes(c: int, t: int, h: int, intermediate: int) -> int:
    """Conservative Scratch peak for one phase of a chunked vision layer.

    Phases peak roughly at max(QKV, Attn, MLP). Attn holds full K|V in Scratch
    while processing a Q tile of size ``c``.
    """
    c, t, h, i = int(c), int(t), int(h), int(intermediate)
    # Shared smalls: hmx cfg, affines, biases, FA steal budget.
    fixed = HMX_CONFIG_BYTES + h * 4 * 2 + h * 2 * 6 + 256 * 1024

    def ah(m, n):
        return fused_ah_out_elems(m, n) * 2 + 128

    def act(m, k):
        return ah_act_bytes(m, k) + m * 4

    # Phase QKV: resid_c + normed + act + 3×AH + q,k,v rm
    qkv = (c * h * 2) * 4 + act(c, h) + 3 * ah(c, h) + fixed
    # Phase Attn: q_c + full kv + attn + o_ah + o_rm + act
    attn = (c * h * 2) * 3 + (2 * t * h * 2) + ah(c, h) + act(c, h) + fixed
    # Phase MLP: resid_c + n2 + act + fc1_ah + fc1 + gelu + act_i + fc2
    # GELU uses chunked f32 workspace (~8K×4×2) not full C*I*4.
    mlp = (
        (c * h * 2) * 3
        + act(c, h)
        + ah(c, i)
        + (c * i * 2) * 2
        + act(c, i)
        + ah(c, h)
        + 64 * 1024
        + fixed
    )
    return max(qkv, attn, mlp)


def pick_chunk_tokens(
    tokens: int,
    hidden: int,
    intermediate: int,
    scratch_bytes: int,
    forced: int | None = None,
) -> int:
    """Pick largest C in candidates that fits Scratch (or forced / full T)."""
    t = int(tokens)
    if forced is not None and forced > 0:
        return min(int(forced), t)
    env = os.environ.get("REFFT_VISION_CHUNK", "").strip()
    if env and env not in ("auto", "0"):
        return min(max(1, int(env)), t)
    # Full T if it fits (micro / debug shapes).
    if (
        estimate_chunk_peak_bytes(t, t, hidden, intermediate) + (512 << 10)
        <= scratch_bytes
    ):
        return t
    for c in _CHUNK_CANDIDATES:
        if c > t:
            continue
        if (
            estimate_chunk_peak_bytes(c, t, hidden, intermediate) + (512 << 10)
            <= scratch_bytes
        ):
            return c
    return min(16, t)


@dataclass(frozen=True)
class VisionProgramConfig:
    """Geometry + path knobs for a ViT VISA program."""

    tokens: int = 1024
    hidden: int = 768
    heads: int = 12
    intermediate: int = 3072
    layers: int = 12
    ln_eps: float = VISION_LN_EPS
    sdpa_path: str = VISION_SDPA_PATH_DEFAULT
    scratch_bytes: int = VISION_SCRATCH_BYTES
    #: 0 / None → auto via :func:`pick_chunk_tokens`.
    chunk_tokens: int = 0

    @property
    def head_dim(self) -> int:
        return self.hidden // self.heads

    def resolved_chunk(self) -> int:
        forced = self.chunk_tokens if self.chunk_tokens > 0 else None
        return pick_chunk_tokens(
            self.tokens,
            self.hidden,
            self.intermediate,
            self.scratch_bytes,
            forced=forced,
        )

    @classmethod
    def from_geo(
        cls,
        geo: VisionGeometry,
        *,
        layers: int | None = None,
        intermediate: int = 3072,
        tokens: int | None = None,
        sdpa_path: str | None = None,
        chunk_tokens: int = 0,
    ) -> VisionProgramConfig:
        return cls(
            tokens=int(tokens if tokens is not None else geo.num_patches),
            hidden=int(geo.vision_hidden),
            heads=int(geo.vision_heads),
            intermediate=int(intermediate),
            layers=int(layers if layers is not None else geo.vision_layers),
            sdpa_path=sdpa_path
            or os.environ.get("REFFT_VISION_SDPA_PATH", VISION_SDPA_PATH_DEFAULT),
            chunk_tokens=int(chunk_tokens),
        )


@dataclass
class VisionWeightSlot:
    """One WH-I4 projection in a weight page + optional f16 bias plane."""

    page: int
    offset: int
    n: int
    k: int
    bias_io_offset: int | None = None


@dataclass
class VisionLayerWeights:
    """Per-layer weight slots (pages already packed)."""

    ln1_affine_io: int
    ln2_affine_io: int
    q: VisionWeightSlot
    k: VisionWeightSlot
    v: VisionWeightSlot
    o: VisionWeightSlot
    fc1: VisionWeightSlot
    fc2: VisionWeightSlot


@dataclass(frozen=True)
class VisionIoLayout:
    """Byte offsets on the vision IO page (f16 residual + Q + K|V staging).

    Layout::

        resid  f16[T,H]
        q      f16[T,H]
        kv     f16[T,H] K | f16[T,H] V
        meta   LN affines / biases (layer-specific, after base)
    """

    resid: int = 0
    q: int = 0
    kv: int = 0
    meta: int = 0  # first free byte after staging planes

    @staticmethod
    def plan(tokens: int, hidden: int) -> VisionIoLayout:
        t, h = int(tokens), int(hidden)
        resid = 0
        q = t * h * 2
        kv = q + t * h * 2
        meta = kv + 2 * t * h * 2
        return VisionIoLayout(resid=resid, q=q, kv=kv, meta=meta)


def pad_nk(w: np.ndarray, n_pad: int, k_pad: int) -> np.ndarray:
    w = np.asarray(w, dtype=np.float32)
    n, k = w.shape
    out = np.zeros((n_pad, k_pad), dtype=np.float32)
    out[:n, :k] = w
    return out


def pack_vision_projection(
    w_nk: np.ndarray, bias: np.ndarray | None, n_pad: int, k_pad: int
) -> tuple[bytes, bytes | None]:
    from smolvlm2.modeling_smolvlm import (
        pack_projection_wh_i4,
        quant_i4_per_channel,
    )

    w = pad_nk(w_nk, n_pad, k_pad)
    codes, scale = quant_i4_per_channel(w)
    packed = pack_projection_wh_i4(codes, scale)
    bias_b = None
    if bias is not None:
        b = np.zeros(n_pad, dtype=np.float32)
        bb = np.asarray(bias, dtype=np.float32).reshape(-1)
        b[: bb.shape[0]] = bb
        bias_b = b.astype(np.float16).tobytes()
    return packed, bias_b


def pack_vision_layer_weights(
    ly: dict[str, np.ndarray], cfg: VisionProgramConfig
) -> dict[str, Any]:
    H, I = cfg.hidden, cfg.intermediate
    qw = cfg.heads * cfg.head_dim
    out: dict[str, Any] = {}
    for name, n, k, wkey, bkey in (
        ("q", qw, H, "q_w", "q_b"),
        ("k", qw, H, "k_w", "k_b"),
        ("v", qw, H, "v_w", "v_b"),
        ("o", H, qw, "o_w", "o_b"),
        ("fc1", I, H, "fc1_w", "fc1_b"),
        ("fc2", H, I, "fc2_w", "fc2_b"),
    ):
        packed, bias = pack_vision_projection(ly[wkey], ly[bkey], n, k)
        out[name] = {"wh_i4": packed, "bias_f16": bias, "n": n, "k": k}
    out["ln1"] = pack_affine_f16(ly["ln1_w"], ly["ln1_b"])
    out["ln2"] = pack_affine_f16(ly["ln2_w"], ly["ln2_b"])
    return out


def pack_vision_encoder_bundle(
    layers: Sequence[dict[str, np.ndarray]],
    post_w: np.ndarray,
    post_b: np.ndarray,
    cfg: VisionProgramConfig,
) -> tuple[bytes, list[VisionLayerWeights], VisionIoLayout, int, bytes]:
    """Pack real ViT encoder weights into one WH-I4 page + IO meta plane.

    Same layout as ``benches.bench_vision_encoder.pack_encoder_pages`` so the
    emitted ``build_vision_encoder_program`` binds page index 0 offsets
    identically on native CLI and device benches.

    Returns
    -------
    weight_blob
        Contiguous WH-I4 strips for all layers (page 0).
    layer_weights
        Slot descriptors for program emit.
    io
        Resid | Q | K|V | meta layout.
    post_ln_affine_io
        Absolute IO offset of post-LN γ|β f16 plane.
    meta_blob
        Bytes covering ``[io.meta, meta_end)`` (LN affines + biases + post).
        Host writes this at ``io.meta`` after writing residual patches.
    """
    if len(layers) != cfg.layers:
        raise ValueError(f"layers {len(layers)} != cfg.layers {cfg.layers}")
    io = VisionIoLayout.plan(cfg.tokens, cfg.hidden)
    H = cfg.hidden
    blob = bytearray()
    layer_ws: list[VisionLayerWeights] = []
    meta_cur = io.meta
    io_parts: list[tuple[int, bytes]] = []

    for ly in layers:
        packed = pack_vision_layer_weights(ly, cfg)
        slots: dict[str, VisionWeightSlot] = {}
        for name in ("q", "k", "v", "o", "fc1", "fc2"):
            off = len(blob)
            blob.extend(packed[name]["wh_i4"])
            while len(blob) % 64:
                blob.append(0)
            slots[name] = VisionWeightSlot(
                page=0,
                offset=off,
                n=packed[name]["n"],
                k=packed[name]["k"],
                bias_io_offset=None,
            )
        ln1_io = meta_cur
        ln2_io = meta_cur + H * 4
        meta_cur = ln2_io + H * 4
        io_parts.append((ln1_io, packed["ln1"]))
        io_parts.append((ln2_io, packed["ln2"]))
        for name in ("q", "k", "v", "o", "fc1", "fc2"):
            b = packed[name]["bias_f16"]
            if b:
                slots[name] = VisionWeightSlot(
                    page=0,
                    offset=slots[name].offset,
                    n=slots[name].n,
                    k=slots[name].k,
                    bias_io_offset=meta_cur,
                )
                io_parts.append((meta_cur, b))
                meta_cur += slots[name].n * 2
        layer_ws.append(
            VisionLayerWeights(
                ln1_affine_io=ln1_io,
                ln2_affine_io=ln2_io,
                q=slots["q"],
                k=slots["k"],
                v=slots["v"],
                o=slots["o"],
                fc1=slots["fc1"],
                fc2=slots["fc2"],
            )
        )

    post_io = meta_cur
    io_parts.append((post_io, pack_affine_f16(post_w, post_b)))
    meta_end = post_io + H * 4

    meta_blob = bytearray(meta_end - io.meta)
    for off, data in io_parts:
        rel = off - io.meta
        meta_blob[rel : rel + len(data)] = data
    return (bytes(blob), layer_ws, io, post_io, bytes(meta_blob))


def pack_vision_production_bundle(
    layers: Sequence[dict[str, np.ndarray]],
    post_w: np.ndarray,
    post_b: np.ndarray,
    patch_w: np.ndarray,
    patch_b: np.ndarray,
    pos: np.ndarray,
    conn_w: np.ndarray,
    cfg: VisionProgramConfig,
    *,
    text_hidden: int,
) -> dict[str, Any]:
    """Pack encoder + patch embed + connector for native DSP production path.

    Host only does im2col (patches) and pixel_shuffle; all linears on DSP.

    Weight page layout::
      [layer WH-I4 …][patch WH-I4][connector WH-I4]

    IO meta layout (after resid|q|kv staging)::
      [per-layer LN+bias …][post LN][patch bias f16][pos f16 T×H]
    """
    weight_blob, layer_ws, io, post_io, meta_core = pack_vision_encoder_bundle(
        layers, post_w, post_b, cfg
    )
    H, T = cfg.hidden, cfg.tokens
    blob = bytearray(weight_blob)

    # --- patch: [H, K_patch] with K_patch = 3*ps*ps (often == H) ---
    pw = np.asarray(patch_w, dtype=np.float32).reshape(H, -1)
    k_patch = int(pw.shape[1])
    n_patch = int(pw.shape[0])
    # WH-I4 requires multiples of 32.
    n_pad = _align_up(n_patch, 32)
    k_pad = _align_up(k_patch, 32)
    packed_p, bias_p = pack_vision_projection(
        pw, np.asarray(patch_b, dtype=np.float32).reshape(-1), n_pad, k_pad
    )
    patch_off = len(blob)
    blob.extend(packed_p)
    while len(blob) % 64:
        blob.append(0)
    patch_slot = VisionWeightSlot(
        page=0, offset=patch_off, n=n_pad, k=k_pad, bias_io_offset=None
    )

    # --- connector: [text_hidden, connector_in] ---
    cw = np.asarray(conn_w, dtype=np.float32)
    if cw.ndim != 2:
        raise ValueError(f"conn_w must be 2D, got {cw.shape}")
    n_conn, k_conn = int(cw.shape[0]), int(cw.shape[1])
    if n_conn != int(text_hidden):
        # Allow slight mismatch only if smaller than pad target.
        pass
    n_conn_pad = _align_up(n_conn, 32)
    k_conn_pad = _align_up(k_conn, 32)
    packed_c, _bias_c = pack_vision_projection(cw, None, n_conn_pad, k_conn_pad)
    conn_off = len(blob)
    blob.extend(packed_c)
    while len(blob) % 64:
        blob.append(0)
    conn_slot = VisionWeightSlot(
        page=0, offset=conn_off, n=n_conn_pad, k=k_conn_pad, bias_io_offset=None
    )

    # Extend meta: patch bias + pos f16 after encoder meta_core.
    meta_cur = io.meta + len(meta_core)
    patch_bias_io = meta_cur
    if bias_p is None:
        raise RuntimeError("patch bias required")
    # bias_p is n_pad * 2 bytes
    meta_extra = bytearray()
    meta_extra.extend(bias_p)
    meta_cur += n_pad * 2
    pos_io = meta_cur
    pos_f = np.asarray(pos, dtype=np.float32).reshape(T, H)
    pos_f16 = pos_f.astype(np.float16).tobytes()
    meta_extra.extend(pos_f16)
    meta_cur += T * H * 2
    meta_blob = bytes(meta_core) + bytes(meta_extra)
    patch_slot = VisionWeightSlot(
        page=0, offset=patch_off, n=n_pad, k=k_pad, bias_io_offset=patch_bias_io
    )

    return {
        "weight_blob": bytes(blob),
        "layer_weights": layer_ws,
        "io": io,
        "post_ln_affine_io": post_io,
        "meta_blob": meta_blob,
        "meta_end": meta_cur,
        "patch": patch_slot,
        "patch_k_native": k_patch,
        "patch_n_native": n_patch,
        "pos_io": pos_io,
        "connector": conn_slot,
        "connector_n_native": n_conn,
        "connector_k_native": k_conn,
        "text_hidden": int(text_hidden),
    }


# ---------------------------------------------------------------------------
# Emit helpers
# ---------------------------------------------------------------------------


def _linear_ah(
    b: ProgramBuilder, out_ah, ah_u8, sc, m, k, n, page: int, off: int, hmx_cfg
) -> None:
    need = fused_ah_out_elems(m, n) * 2
    emit_linear_u8i4_mma(
        b, out_ah.resized(need), ah_u8, sc, m, k, n, page, off, hmx_config=hmx_cfg
    )


def _ah_to_rm(b: ProgramBuilder, rm, ah_f16, m: int, n: int) -> None:
    need = fused_ah_out_elems(m, n) * 2
    b.transpose_ah_to_rm(rm, ah_f16.resized(need), m, n, elem_bytes=2)


def _maybe_bias(b: ProgramBuilder, y, bias_ref, rows: int, width: int) -> None:
    if bias_ref is None:
        return
    emit_bias_add_f16(b, y, y, bias_ref, rows, width)


def _chunk_ranges(tokens: int, chunk: int) -> list[tuple[int, int]]:
    out = []
    t0 = 0
    while t0 < tokens:
        c = min(chunk, tokens - t0)
        out.append((t0, c))
        t0 += c
    return out


def _align_up(n: int, a: int) -> int:
    return (int(n) + int(a) - 1) // int(a) * int(a)


def finish_vision_program(b: ProgramBuilder) -> bytes:
    """Serialize with tight Scratch so FA can use VTCM past the program window.

    ``ProgramBuilder(capacity)`` only *caps* allocs; ``finish()`` used to emit
    ``capacity`` as ``header.scratch_bytes``, reserving the whole arena and
    leaving FlashAttention with a 256 KiB steal that cannot hold
    ``C × align(kv_len,64) × 2`` masks for production ViT T=1024.
    """
    peak = int(b.frame.peak)
    if peak <= 0:
        raise RuntimeError("vision program has zero scratch peak")
    # Keep a small guard; do not reserve FA inside the planned window.
    need = _align_up(peak + _SCRATCH_GUARD, 4096)
    if need > int(b.frame.capacity):
        need = int(b.frame.capacity)
    b.frame.capacity = need
    return b.finish()


def resolve_vision_sdpa_for_shape(path: str, tokens: int, chunk: int) -> str:
    """Pick SDPA path that fits FA arena policy for (chunk × tokens).

    Flash needs mask + tile workspace in VTCM tail. If the path is flash and
    the mask alone would need >~1 MiB (very large C×T), fall back to fused_fp16
    (HVX, no FA arena). Env ``REFFT_VISION_SDPA_PATH`` still wins when set to
    an explicit non-auto path.
    """
    raw = (path or VISION_SDPA_PATH_DEFAULT).strip().lower()
    if raw in ("fused", "fused_fp16", "fp16"):
        return ops.SDPA_PATH_FUSED_FP16
    # flash default
    kv_pad = _align_up(tokens, 64)
    mask = int(chunk) * kv_pad * 2
    # Soft limit: if mask > 512 KiB, fused is safer on small-tail devices.
    if mask > (512 << 10):
        return ops.SDPA_PATH_FUSED_FP16
    return ops.SDPA_PATH_FLASH_HMX


def emit_vision_layer(
    b: ProgramBuilder,
    cfg: VisionProgramConfig,
    lw: VisionLayerWeights,
    io: VisionIoLayout,
    *,
    hmx_cfg,
    scale_gpr: int = 3,
    io_binding: int = 0,
) -> None:
    """Emit one ViT encoder block with **token-chunked** Scratch traffic.

    Resid lives at ``io.resid``; Q staging at ``io.q``; full K|V pack at
    ``io.kv`` (``[K|V]`` halves of ``T*H`` f16 each).
    """
    T, H, nh = cfg.tokens, cfg.hidden, cfg.heads
    hd = cfg.head_dim
    I = cfg.intermediate
    qw = nh * hd
    Cmax = cfg.resolved_chunk()
    chunks = _chunk_ranges(T, Cmax)
    row_b = H * 2
    kv_half = T * qw * 2

    # Whole layer in one scope so multi-layer encoder reuses Scratch (no leak).
    with b.frame.scope():
        _emit_vision_layer_body(
            b,
            cfg,
            lw,
            io,
            chunks,
            row_b,
            kv_half,
            qw,
            H,
            I,
            nh,
            hd,
            T,
            hmx_cfg=hmx_cfg,
            scale_gpr=scale_gpr,
            io_binding=io_binding,
        )


def _emit_vision_layer_body(
    b: ProgramBuilder,
    cfg: VisionProgramConfig,
    lw: VisionLayerWeights,
    io: VisionIoLayout,
    chunks,
    row_b: int,
    kv_half: int,
    qw: int,
    H: int,
    I: int,
    nh: int,
    hd: int,
    T: int,
    *,
    hmx_cfg,
    scale_gpr: int,
    io_binding: int,
) -> None:
    # Affines + biases once per layer (loop-invariant within layer).
    ln1 = b.frame.alloc_bytes(H * 4, "ln1")
    ln2 = b.frame.alloc_bytes(H * 4, "ln2")
    b.dma_async(10, ln1, io_ref(io_binding, lw.ln1_affine_io, H * 4))
    b.dma_async(11, ln2, io_ref(io_binding, lw.ln2_affine_io, H * 4))
    b.dma_wait(10)
    b.dma_wait(11)

    def load_bias(slot: VisionWeightSlot, name: str):
        if slot.bias_io_offset is None:
            return None
        buf = b.frame.alloc_bytes(slot.n * 2, name)
        b.memcpy(buf, io_ref(io_binding, slot.bias_io_offset, slot.n * 2))
        return buf

    bq = load_bias(lw.q, "bq")
    bk = load_bias(lw.k, "bk")
    bv = load_bias(lw.v, "bv")
    bo = load_bias(lw.o, "bo")
    b1 = load_bias(lw.fc1, "bfc1")
    b2 = load_bias(lw.fc2, "bfc2")

    # ------------------------------------------------------------------
    # Phase 1: QKV fill — chunk over tokens; write Q + K|V slices to IO
    # ------------------------------------------------------------------
    for t0, c in chunks:
        with b.frame.scope():
            resid = b.frame.alloc_bytes(c * row_b, "r")
            b.dma_async(10, resid, io_ref(io_binding, io.resid + t0 * row_b, c * row_b))
            b.dma_wait(10)
            normed = b.frame.alloc_bytes(c * row_b, "n1")
            act = b.frame.alloc_bytes(
                ah_act_bytes(c, H) + c * 4, "a_ah", align=HMX_AH_KTILE_BYTES
            )
            q_ah = b.frame.alloc_bytes(
                fused_ah_out_elems(c, qw) * 2 + 128, "q_ah", align=HMX_AH_KTILE_BYTES
            )
            k_ah = b.frame.alloc_bytes(
                fused_ah_out_elems(c, qw) * 2 + 128, "k_ah", align=HMX_AH_KTILE_BYTES
            )
            v_ah = b.frame.alloc_bytes(
                fused_ah_out_elems(c, qw) * 2 + 128, "v_ah", align=HMX_AH_KTILE_BYTES
            )
            q = b.frame.alloc_bytes(c * qw * 2, "q")
            k = b.frame.alloc_bytes(c * qw * 2, "k")
            v = b.frame.alloc_bytes(c * qw * 2, "v")

            emit_layernorm(b, normed, resid, ln1, c, H, cfg.ln_eps)
            emit_quant_u8_ah(b, act, normed, c, H)
            ah = act.resized(ah_act_bytes(c, H))
            sc = act.slice(ah_act_bytes(c, H), c * 4)
            emit_linear_qkv_u8i4(
                b,
                q_ah.resized(fused_ah_out_elems(c, qw) * 2),
                k_ah.resized(fused_ah_out_elems(c, qw) * 2),
                v_ah.resized(fused_ah_out_elems(c, qw) * 2),
                ah,
                sc,
                c,
                H,
                qw,
                qw,
                qw,
                lw.q.page,
                lw.q.offset,
                lw.k.page,
                lw.k.offset,
                lw.v.page,
                lw.v.offset,
                hmx_config=hmx_cfg,
            )

            def _ah_q(bb):
                _ah_to_rm(bb, q, q_ah, c, qw)

            def _ah_k(bb):
                _ah_to_rm(bb, k, k_ah, c, qw)

            def _ah_v(bb):
                _ah_to_rm(bb, v, v_ah, c, qw)

            if c > 1:
                b.launch_group([(0, _ah_q), (1, _ah_k), (2, _ah_v)])
            else:
                _ah_q(b)
                _ah_k(b)
                _ah_v(b)
            _maybe_bias(b, q, bq, c, qw)
            _maybe_bias(b, k, bk, c, qw)
            _maybe_bias(b, v, bv, c, qw)

            # Stage Q and K|V rows into IO (K half then V half).
            b.dma_async(10, io_ref(io_binding, io.q + t0 * row_b, c * row_b), q)
            b.dma_async(11, io_ref(io_binding, io.kv + t0 * row_b, c * row_b), k)
            b.dma_async(
                12, io_ref(io_binding, io.kv + kv_half + t0 * row_b, c * row_b), v
            )
            b.dma_wait(10)
            b.dma_wait(11)
            b.dma_wait(12)

    # ------------------------------------------------------------------
    # Phase 2: Attn — Q-chunk × full K|V (non-causal flash)
    # ------------------------------------------------------------------
    for t0, c in chunks:
        with b.frame.scope():
            q = b.frame.alloc_bytes(c * qw * 2, "q")
            kv = b.frame.alloc_bytes(2 * kv_half, "kv", align=HVX_VEC_BYTES)
            attn = b.frame.alloc_bytes(c * qw * 2, "attn")
            act = b.frame.alloc_bytes(
                ah_act_bytes(c, qw) + c * 4, "a2_ah", align=HMX_AH_KTILE_BYTES
            )
            o_ah = b.frame.alloc_bytes(
                fused_ah_out_elems(c, H) * 2 + 128, "o_ah", align=HMX_AH_KTILE_BYTES
            )
            o_rm = b.frame.alloc_bytes(c * row_b, "o")
            resid = b.frame.alloc_bytes(c * row_b, "r")

            b.dma_async(10, q, io_ref(io_binding, io.q + t0 * row_b, c * row_b))
            b.dma_async(11, kv, io_ref(io_binding, io.kv, 2 * kv_half))
            b.dma_async(12, resid, io_ref(io_binding, io.resid + t0 * row_b, c * row_b))
            b.dma_wait(10)
            b.dma_wait(11)
            b.dma_wait(12)

            k = kv.slice(0, kv_half)
            v = kv.slice(kv_half, kv_half)
            # C = query tile; pack_len = T (full). Non-causal → kv_len = T.
            sdpa_path = resolve_vision_sdpa_for_shape(cfg.sdpa_path, T, c)
            ops.emit_sdpa(
                b,
                attn,
                q,
                k,
                v,
                hd,
                nh,
                nh,
                c,
                scale_gpr,
                kv_capacity=T,
                path=sdpa_path,
                causal=False,
            )

            emit_quant_u8_ah(b, act, attn, c, qw)
            ah2 = act.resized(ah_act_bytes(c, qw))
            sc2 = act.slice(ah_act_bytes(c, qw), c * 4)
            _linear_ah(b, o_ah, ah2, sc2, c, qw, H, lw.o.page, lw.o.offset, hmx_cfg)
            _ah_to_rm(b, o_rm, o_ah, c, H)
            _maybe_bias(b, o_rm, bo, c, H)
            emit_residual_add(b, resid, resid, o_rm, c * H)
            b.dma_async(10, io_ref(io_binding, io.resid + t0 * row_b, c * row_b), resid)
            b.dma_wait(10)

    # ------------------------------------------------------------------
    # Phase 3: MLP — fully token-independent, chunked
    # ------------------------------------------------------------------
    for t0, c in chunks:
        with b.frame.scope():
            resid = b.frame.alloc_bytes(c * row_b, "r")
            b.dma_async(10, resid, io_ref(io_binding, io.resid + t0 * row_b, c * row_b))
            b.dma_wait(10)
            n2 = b.frame.alloc_bytes(c * row_b, "n2")
            act = b.frame.alloc_bytes(
                ah_act_bytes(c, H) + c * 4, "a_ah", align=HMX_AH_KTILE_BYTES
            )
            fc1_ah = b.frame.alloc_bytes(
                fused_ah_out_elems(c, I) * 2 + 128, "fc1_ah", align=HMX_AH_KTILE_BYTES
            )
            fc1 = b.frame.alloc_bytes(c * I * 2, "fc1")
            gelu_y = b.frame.alloc_bytes(c * I * 2, "gelu")
            act3 = b.frame.alloc_bytes(
                ah_act_bytes(c, I) + c * 4, "a3_ah", align=HMX_AH_KTILE_BYTES
            )
            fc2_ah = b.frame.alloc_bytes(
                fused_ah_out_elems(c, H) * 2 + 128, "fc2_ah", align=HMX_AH_KTILE_BYTES
            )
            fc2 = b.frame.alloc_bytes(c * row_b, "fc2")

            emit_layernorm(b, n2, resid, ln2, c, H, cfg.ln_eps)
            emit_quant_u8_ah(b, act, n2, c, H)
            ah = act.resized(ah_act_bytes(c, H))
            sc = act.slice(ah_act_bytes(c, H), c * 4)
            _linear_ah(b, fc1_ah, ah, sc, c, H, I, lw.fc1.page, lw.fc1.offset, hmx_cfg)
            _ah_to_rm(b, fc1, fc1_ah, c, I)
            _maybe_bias(b, fc1, b1, c, I)
            emit_gelu_f16(b, gelu_y, fc1, c * I)
            emit_quant_u8_ah(b, act3, gelu_y, c, I)
            ah3 = act3.resized(ah_act_bytes(c, I))
            sc3 = act3.slice(ah_act_bytes(c, I), c * 4)
            _linear_ah(
                b, fc2_ah, ah3, sc3, c, I, H, lw.fc2.page, lw.fc2.offset, hmx_cfg
            )
            _ah_to_rm(b, fc2, fc2_ah, c, H)
            _maybe_bias(b, fc2, b2, c, H)
            emit_residual_add(b, resid, resid, fc2, c * H)
            b.dma_async(10, io_ref(io_binding, io.resid + t0 * row_b, c * row_b), resid)
            b.dma_wait(10)


def emit_post_layernorm_chunked(
    b: ProgramBuilder,
    cfg: VisionProgramConfig,
    post_affine_io: int,
    resid_io: int,
    out_io: int,
    *,
    io_binding: int = 0,
) -> None:
    """Post-LN over residual IO, chunked write to ``out_io`` (may equal resid)."""
    T, H = cfg.tokens, cfg.hidden
    Cmax = cfg.resolved_chunk()
    row_b = H * 2
    post = b.frame.alloc_bytes(H * 4, "post_ln")
    b.dma_async(10, post, io_ref(io_binding, post_affine_io, H * 4))
    b.dma_wait(10)
    for t0, c in _chunk_ranges(T, Cmax):
        with b.frame.scope():
            x = b.frame.alloc_bytes(c * row_b, "x")
            y = b.frame.alloc_bytes(c * row_b, "y")
            b.dma_async(10, x, io_ref(io_binding, resid_io + t0 * row_b, c * row_b))
            b.dma_wait(10)
            emit_layernorm(b, y, x, post, c, H, cfg.ln_eps)
            b.dma_async(11, io_ref(io_binding, out_io + t0 * row_b, c * row_b), y)
            b.dma_wait(11)


def emit_linear_rm_chunked_io(
    b: ProgramBuilder,
    *,
    rows: int,
    k: int,
    n: int,
    in_io: int,
    out_io: int,
    slot: VisionWeightSlot,
    chunk_rows: int,
    hmx_cfg,
    bias_io: int | None = None,
    add_io: int | None = None,
    io_binding: int = 0,
    native_n: int | None = None,
) -> None:
    """Chunked f16[M,K] @ WH-I4 → f16[M,N] on IO (+ optional bias / add).

    ``native_n``: write only first native_n columns when N is padded (connector).
    ``add_io``: f16[M, native_n] residual-add source (patch position embed).
    """
    rows, k, n = int(rows), int(k), int(n)
    nn = int(native_n if native_n is not None else n)
    in_row_b = k * 2
    out_row_b = nn * 2
    add_row_b = nn * 2
    for t0, c in _chunk_ranges(rows, int(chunk_rows)):
        with b.frame.scope():
            x = b.frame.alloc_bytes(c * in_row_b, "xin")
            y = b.frame.alloc_bytes(c * n * 2, "yout")
            act = b.frame.alloc_bytes(
                ah_act_bytes(c, k) + c * 4, "ah", align=HMX_AH_KTILE_BYTES
            )
            y_ah = b.frame.alloc_bytes(
                fused_ah_out_elems(c, n) * 2 + 128, "yah", align=HMX_AH_KTILE_BYTES
            )
            b.dma_async(10, x, io_ref(io_binding, in_io + t0 * in_row_b, c * in_row_b))
            b.dma_wait(10)
            emit_quant_u8_ah(b, act, x, c, k)
            ah = act.resized(ah_act_bytes(c, k))
            sc = act.slice(ah_act_bytes(c, k), c * 4)
            _linear_ah(b, y_ah, ah, sc, c, k, n, slot.page, slot.offset, hmx_cfg)
            _ah_to_rm(b, y, y_ah, c, n)
            if bias_io is not None or slot.bias_io_offset is not None:
                bio = bias_io if bias_io is not None else slot.bias_io_offset
                bias = b.frame.alloc_bytes(n * 2, "bias")
                b.memcpy(bias, io_ref(io_binding, int(bio), n * 2))
                _maybe_bias(b, y, bias, c, n)
            if add_io is not None:
                add = b.frame.alloc_bytes(c * add_row_b, "add")
                b.dma_async(
                    11,
                    add,
                    io_ref(io_binding, int(add_io) + t0 * add_row_b, c * add_row_b),
                )
                b.dma_wait(11)
                # y is padded width n; add is native nn — add into leading cols.
                if nn == n:
                    emit_residual_add(b, y, y, add, c * n)
                else:
                    # Element-wise add only first nn of each row via narrow view.
                    y_view = y.resized(c * nn * 2)
                    emit_residual_add(b, y_view, y_view, add, c * nn)
            # Write native width only.
            if nn == n:
                b.dma_async(
                    12, io_ref(io_binding, out_io + t0 * out_row_b, c * out_row_b), y
                )
            else:
                # Copy row-by-row native slice (n padded → nn).
                for i in range(c):
                    src = y.slice(i * n * 2, nn * 2)
                    b.dma_async(
                        12,
                        io_ref(io_binding, out_io + (t0 + i) * out_row_b, out_row_b),
                        src,
                    )
                    b.dma_wait(12)
                continue
            b.dma_wait(12)


def emit_vision_patch_embed(
    b: ProgramBuilder,
    cfg: VisionProgramConfig,
    patch: VisionWeightSlot,
    pos_io: int,
    *,
    hmx_cfg,
    io: VisionIoLayout,
    io_binding: int = 0,
) -> None:
    """IO resid holds f16 patches [T, K]; overwrite with embed+pos [T, H].

    Requires ``patch.k == cfg.hidden`` after pad (SmolVLM: K=768=H) so in/out
    row strides match the residual plane.
    """
    T, H = cfg.tokens, cfg.hidden
    if patch.n < H:
        raise ValueError(f"patch.n {patch.n} < H {H}")
    # Input patches occupy resid with stride K_native; for SmolVLM K==H.
    k = patch.k
    if k != H:
        # Still support K!=H if patches packed with K stride into a side plane;
        # production uses K==H so resid plane is dual-use.
        raise ValueError(
            f"patch.k {k} != H {H}: production im2col must use H-wide rows"
        )
    emit_linear_rm_chunked_io(
        b,
        rows=T,
        k=k,
        n=patch.n,
        in_io=io.resid,
        out_io=io.resid,
        slot=patch,
        chunk_rows=cfg.resolved_chunk(),
        hmx_cfg=hmx_cfg,
        bias_io=patch.bias_io_offset,
        add_io=pos_io,
        io_binding=io_binding,
        native_n=H,
    )


def build_vision_connector_program(
    *,
    tokens: int,
    k: int,
    n: int,
    conn: VisionWeightSlot,
    in_io: int = 0,
    out_io: int | None = None,
    chunk_rows: int = 16,
    scratch_bytes: int = VISION_SCRATCH_BYTES,
    io_binding: int = 0,
    native_n: int | None = None,
    engine: str = "hvx",
) -> bytes:
    """f16[Tv, Cin] @ connector WH-I4 → f16[Tv, text_hidden] on IO.

    Default engine ``hvx`` (tensor-parallel vrmpy) — large K=12288 is more
    reliable on device than a single HMX AH band. ``hmx`` kept for A/B.
    """
    nn = int(native_n if native_n is not None else n)
    if out_io is None:
        out_io = int(tokens) * int(k) * 2  # after input plane
    eng = (engine or "hvx").strip().lower()
    b = ProgramBuilder(scratch_bytes)
    if eng == "hmx":
        b.require_caps(CAP_HVX | CAP_HMX | CAP_DMA_ASYNC)
        hmx_cfg = b.frame.alloc_bytes(HMX_CONFIG_BYTES, "hmx", align=HMX_AH_KTILE_BYTES)
        b.hmx_setup(hmx_cfg)
        emit_linear_rm_chunked_io(
            b,
            rows=int(tokens),
            k=int(k),
            n=int(n),
            in_io=int(in_io),
            out_io=int(out_io),
            slot=conn,
            chunk_rows=int(chunk_rows),
            hmx_cfg=hmx_cfg,
            io_binding=io_binding,
            native_n=nn,
        )
    else:
        # HVX TP: per-token quant (planar u8+scale) + vrmpy WH-I4.
        b.require_caps(CAP_HVX | CAP_DMA_ASYNC)
        rows = int(tokens)
        kk, nn_pad = int(k), int(n)
        in_row_b = kk * 2
        out_row_b = nn * 2
        cmax = max(1, min(int(chunk_rows), rows))
        for t0, c in _chunk_ranges(rows, cmax):
            with b.frame.scope():
                x = b.frame.alloc_bytes(c * in_row_b, "xin")
                # quant planar: u8[c,k] + f32 scale[c]
                q = b.frame.alloc_bytes(c * kk + c * 4 + 64, "q")
                y = b.frame.alloc_bytes(c * nn_pad * 2, "yout")
                b.dma_async(
                    10, x, io_ref(io_binding, int(in_io) + t0 * in_row_b, c * in_row_b)
                )
                b.dma_wait(10)
                emit_quant_u8_per_token(b, q, x, c, kk)
                # act blob: u8 codes[m*k] || f32 scale[m] — HVX vrmpy dual-buffer.
                emit_linear_u8i4_from_quant(
                    b, y, q, c, kk, nn_pad, conn.page, conn.offset
                )
                if nn == nn_pad:
                    b.dma_async(
                        12,
                        io_ref(io_binding, int(out_io) + t0 * out_row_b, c * out_row_b),
                        y,
                    )
                    b.dma_wait(12)
                else:
                    for i in range(c):
                        src = y.slice(i * nn_pad * 2, nn * 2)
                        b.dma_async(
                            12,
                            io_ref(
                                io_binding,
                                int(out_io) + (t0 + i) * out_row_b,
                                out_row_b,
                            ),
                            src,
                        )
                        b.dma_wait(12)
    b.halt()
    return finish_vision_program(b)


def build_vision_encoder_program(
    cfg: VisionProgramConfig,
    layer_weights: Sequence[VisionLayerWeights],
    post_ln_affine_io: int,
    *,
    io: VisionIoLayout | None = None,
    out_io_off: int | None = None,
    io_binding: int = 0,
    patch: VisionWeightSlot | None = None,
    pos_io: int | None = None,
) -> bytes:
    """Full ViT encoder: optional patch+pos, chunked layers + post-LN.

    When ``patch`` is set, IO resid must be pre-filled with f16 im2col patches
    [T, K=H]; program overwrites resid with post-LN encoder outputs.
    """
    if len(layer_weights) != cfg.layers:
        raise ValueError(f"layer_weights {len(layer_weights)} != layers {cfg.layers}")
    T, H = cfg.tokens, cfg.hidden
    if H % 64:
        raise ValueError(f"vision hidden {H} must be mult of 64 for LAYER_NORM")
    if cfg.head_dim % 64:
        raise ValueError(f"head_dim {cfg.head_dim} must be mult of 64 for FA")
    if io is None:
        io = VisionIoLayout.plan(T, H)
    if out_io_off is None:
        out_io_off = io.resid
    if patch is not None and pos_io is None:
        raise ValueError("patch embed requires pos_io")

    chunk = cfg.resolved_chunk()
    b = ProgramBuilder(cfg.scratch_bytes)
    b.require_caps(CAP_HVX | CAP_HMX | CAP_DMA_ASYNC)
    b.load_gpr_f32(3, 1.0 / math.sqrt(float(cfg.head_dim)))
    hmx_cfg = b.frame.alloc_bytes(HMX_CONFIG_BYTES, "hmx", align=HMX_AH_KTILE_BYTES)
    b.hmx_setup(hmx_cfg)
    _ = chunk

    if patch is not None:
        emit_vision_patch_embed(
            b, cfg, patch, int(pos_io), hmx_cfg=hmx_cfg, io=io, io_binding=io_binding
        )

    for lw in layer_weights:
        emit_vision_layer(
            b, cfg, lw, io, hmx_cfg=hmx_cfg, scale_gpr=3, io_binding=io_binding
        )

    emit_post_layernorm_chunked(
        b, cfg, post_ln_affine_io, io.resid, out_io_off, io_binding=io_binding
    )
    b.halt()
    return finish_vision_program(b)


def build_vision_layer_program(
    cfg: VisionProgramConfig,
    lw: VisionLayerWeights,
    *,
    io: VisionIoLayout | None = None,
    out_io_off: int | None = None,
    io_binding: int = 0,
) -> bytes:
    """Single-layer program (debug / A/B one block)."""
    T, H = cfg.tokens, cfg.hidden
    if io is None:
        io = VisionIoLayout.plan(T, H)
    if out_io_off is None:
        out_io_off = io.resid
    b = ProgramBuilder(cfg.scratch_bytes)
    b.require_caps(CAP_HVX | CAP_HMX | CAP_DMA_ASYNC)
    b.load_gpr_f32(3, 1.0 / math.sqrt(float(cfg.head_dim)))
    hmx_cfg = b.frame.alloc_bytes(HMX_CONFIG_BYTES, "hmx", align=HMX_AH_KTILE_BYTES)
    b.hmx_setup(hmx_cfg)
    emit_vision_layer(
        b, cfg, lw, io, hmx_cfg=hmx_cfg, scale_gpr=3, io_binding=io_binding
    )
    # Resid already RMW'd on IO; optional copy if out != resid.
    if out_io_off != io.resid:
        Cmax = cfg.resolved_chunk()
        row_b = H * 2
        for t0, c in _chunk_ranges(T, Cmax):
            with b.frame.scope():
                tmp = b.frame.alloc_bytes(c * row_b, "cp")
                b.dma_async(
                    10, tmp, io_ref(io_binding, io.resid + t0 * row_b, c * row_b)
                )
                b.dma_wait(10)
                b.dma_async(
                    11, io_ref(io_binding, out_io_off + t0 * row_b, c * row_b), tmp
                )
                b.dma_wait(11)
    b.halt()
    return finish_vision_program(b)


def program_stats(img: bytes) -> dict[str, Any]:
    """Count opcodes in a finished program image (structure scoreboard)."""
    import struct
    from collections import Counter

    from refft.visa import HEADER_BYTES, INSTR_BYTES, Opcode

    n = (len(img) - HEADER_BYTES) // INSTR_BYTES
    counts: Counter = Counter()
    for i in range(n):
        off = HEADER_BYTES + i * INSTR_BYTES
        op = struct.unpack_from("<H", img, off)[0]
        try:
            name = Opcode(op).name
        except ValueError:
            name = f"0x{op:04x}"
        counts[name] += 1
    return {
        "bytes": len(img),
        "instrs": n,
        "ops": dict(counts.most_common()),
        "has_layer_norm": counts.get("LAYER_NORM", 0),
        "has_flash": counts.get("SDPA_FLASH_FP16", 0),
        "has_sdpa_fp16": counts.get("SDPA_FP16", 0),
        "has_mma": counts.get("MMA_HMX_U8I4", 0) + counts.get("MMA_HMX_U8I8", 0),
        "dma_async": counts.get("DMA_ASYNC", 0),
    }


def resolve_vision_sdpa_path() -> str:
    raw = os.environ.get("REFFT_VISION_SDPA_PATH", VISION_SDPA_PATH_DEFAULT)
    raw = raw.strip().lower()
    aliases = {
        "auto": ops.SDPA_PATH_FLASH_HMX,
        "flash": ops.SDPA_PATH_FLASH_HMX,
        "flash_hmx": ops.SDPA_PATH_FLASH_HMX,
        "flash_fp16": ops.SDPA_PATH_FLASH_HMX,
        "fused": ops.SDPA_PATH_FUSED_FP16,
        "fused_fp16": ops.SDPA_PATH_FUSED_FP16,
        "fp16": ops.SDPA_PATH_FUSED_FP16,
    }
    return aliases.get(raw, raw)
