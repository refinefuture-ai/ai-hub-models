# Copyright 2026 REFFT authors.
"""LFM2.5 weight packing for VISA (planar U8 zp=128 + f32 scale).

Packs each projection as ``u8 codes[N*K] || f32 scale[N]`` on weight pages.
MoE experts are packed as a contiguous bank per layer::

    for e in experts:
      w1|s1|w3|s3|w2|s2

Tied lm_head is packed as int8 codes (u8-128) + f16 scale for
``emit_lm_head_argmax``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from lfm2_5_8b_a1b.config import Lfm25Config
from lfm2_5_8b_a1b.weights import SafeTensors

# Per-page cap: ≤1 GiB (product contract). Not the legacy 896 MiB CLI ceiling.
WEIGHT_PAGE_BYTES = 1 << 30
WEIGHT_PAGE_ALIGN = 2 << 20
_U8_ZP = 128


def _align_up(n: int, a: int) -> int:
    return ((n + a - 1) // a) * a


def expert_bank_bytes(cfg: Lfm25Config, *, intermediate: int | None = None) -> int:
    """Bytes for one expert (w1|s1|w3|s3|w2|s2).

    ``intermediate`` defaults to full ``cfg.moe_intermediate``; multi-HTP TP
    packs use ``I // device_world`` for local shards.
    """
    H = cfg.hidden
    I = int(intermediate if intermediate is not None else cfg.moe_intermediate)
    w13 = I * H
    w2 = H * I
    return w13 + I * 4 + w13 + I * 4 + w2 + H * 4


def pack_u8_scale(codes: np.ndarray, scale: np.ndarray) -> bytes:
    """Pack row-major u8 codes [N,K] + f32 scale [N]."""
    if codes.dtype != np.uint8:
        codes = codes.astype(np.uint8, copy=False)
    if scale.dtype != np.float32:
        scale = scale.astype(np.float32)
    if codes.ndim != 2 or scale.shape[0] != codes.shape[0]:
        raise ValueError(f"pack_u8_scale shape codes={codes.shape} scale={scale.shape}")
    return codes.tobytes(order="C") + scale.tobytes(order="C")


def pack_proj(st: SafeTensors, wname: str, sname: str) -> bytes:
    return pack_u8_scale(st.u8(wname), st.f32(sname))


def pack_expert(st: SafeTensors, prefix: str) -> bytes:
    """One expert bank: w1|s1|w3|s3|w2|s2."""
    parts = []
    for w, s in (("w1", "w1"), ("w3", "w3"), ("w2", "w2")):
        parts.append(pack_proj(st, f"{prefix}{w}.weight", f"{prefix}{w}.weight.scale"))
    return b"".join(parts)


def pack_conv_kernel_taps(
    st: SafeTensors, name: str, hidden: int, l_cache: int = 3
) -> bytes:
    """Repack depthwise conv weight [C,1,K] bf16 → K tap-major f16 vectors [K][C]."""
    raw = st.bf16(name).reshape(hidden, l_cache)  # f32 from bf16 helper
    # Store as f16 bit-pattern bytes, tap-major: for k in K: f16[C]
    taps = np.ascontiguousarray(raw.T.astype(np.float16))  # [K, C]
    return taps.tobytes(order="C")


def pack_lm_head_i8_f16(st: SafeTensors, cfg: Lfm25Config) -> bytes:
    """Tied embed → int8 (u8-128) codes + f16 scale[V] for emit_lm_head_argmax."""
    codes_u8 = st.u8("model.embed_tokens.weight")  # [V, H]
    scale = st.f32("model.embed_tokens.weight.scale")
    codes_i8 = (codes_u8.astype(np.int16) - _U8_ZP).astype(np.int8)
    sc_f16 = scale.astype(np.float16)
    return codes_i8.tobytes(order="C") + sc_f16.tobytes(order="C")


@dataclass
class PackedPart:
    """One weight page + per-layer offset map."""

    first_layer: int
    last_layer: int
    blob: bytes
    # layer -> name -> (page_local_offset, nbytes)
    offsets: dict[int, dict[str, tuple[int, int]]] = field(default_factory=dict)
    # model-level (final part only)
    model_offsets: dict[str, tuple[int, int]] = field(default_factory=dict)


def _append(blob: bytearray, data: bytes, align: int = 128) -> int:
    pad = (-len(blob)) % align
    if pad:
        blob.extend(b"\x00" * pad)
    off = len(blob)
    blob.extend(data)
    return off


def layer_disk_budget(cfg: Lfm25Config, layer: int) -> int:
    """Upper bound packed bytes for one layer (for part splitting)."""
    H = cfg.hidden
    if cfg.is_attention(layer):
        # q,k,v,o + norms small
        q = cfg.q_width * H + cfg.q_width * 4
        kv = cfg.kv_width * H + cfg.kv_width * 4
        o = H * cfg.q_width + H * 4
        mixer = q + 2 * kv + o
    else:
        # in_proj 3H, out_proj, conv taps
        mixer = (3 * H) * H + 3 * H * 4 + H * H + H * 4 + 3 * H * 2
    if cfg.is_moe(layer):
        ffn = (
            cfg.n_experts * expert_bank_bytes(cfg)
            + cfg.n_experts * H
            + cfg.n_experts * 4  # gate
            + cfg.n_experts * 4
        )  # bias
    else:
        I = cfg.dense_intermediate
        ffn = 2 * (I * H + I * 4) + (H * I + H * 4)
    return mixer + ffn + 4 * H * 2  # norms slack


def build_parts(cfg: Lfm25Config) -> list[tuple[int, int]]:
    """Return (first, last) inclusive layer ranges under WEIGHT_PAGE_BYTES."""
    parts: list[tuple[int, int]] = []
    start = 0
    acc = 0
    for layer in range(cfg.n_layers):
        need = layer_disk_budget(cfg, layer)
        if acc > 0 and acc + need > WEIGHT_PAGE_BYTES:
            parts.append((start, layer - 1))
            start = layer
            acc = 0
        acc += need
    parts.append((start, cfg.n_layers - 1))
    return parts


def pack_layer(
    st: SafeTensors, cfg: Lfm25Config, layer: int, blob: bytearray
) -> dict[str, tuple[int, int]]:
    """Append one layer's tensors; return name→(off, nbytes)."""
    p = f"model.layers.{layer}."
    off: dict[str, tuple[int, int]] = {}

    def put(key: str, data: bytes) -> None:
        o = _append(blob, data)
        off[key] = (o, len(data))

    # norms (bf16 → f16 bits for rmsnorm gamma)
    for nkey in ("operator_norm.weight", "ffn_norm.weight"):
        g = st.bf16(p + nkey).astype(np.float16)
        put(nkey, g.tobytes(order="C"))

    if cfg.is_attention(layer):
        for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
            w = f"self_attn.{proj}.weight"
            put(w, pack_proj(st, p + w, p + w + ".scale"))
        for nkey in ("self_attn.q_layernorm.weight", "self_attn.k_layernorm.weight"):
            g = st.bf16(p + nkey).astype(np.float16)
            put(nkey, g.tobytes(order="C"))
    else:
        put(
            "conv.in_proj.weight",
            pack_proj(st, p + "conv.in_proj.weight", p + "conv.in_proj.weight.scale"),
        )
        put(
            "conv.out_proj.weight",
            pack_proj(st, p + "conv.out_proj.weight", p + "conv.out_proj.weight.scale"),
        )
        put(
            "conv.conv.weight",
            pack_conv_kernel_taps(
                st, p + "conv.conv.weight", cfg.hidden, cfg.conv_l_cache
            ),
        )

    if cfg.is_moe(layer):
        put(
            "feed_forward.gate.weight",
            pack_proj(
                st, p + "feed_forward.gate.weight", p + "feed_forward.gate.weight.scale"
            ),
        )
        bias = st.f32(p + "feed_forward.expert_bias").astype(np.float32)
        put("feed_forward.expert_bias", bias.tobytes(order="C"))
        # Expert bank as one contiguous blob for stride addressing.
        bank = bytearray()
        stride = expert_bank_bytes(cfg)
        for e in range(cfg.n_experts):
            ep = p + f"feed_forward.experts.{e}."
            raw = pack_expert(st, ep)
            if len(raw) != stride:
                # pad if any alignment drift
                if len(raw) > stride:
                    raise ValueError(f"expert bank size {len(raw)} > stride {stride}")
                raw = raw + b"\x00" * (stride - len(raw))
            bank.extend(raw)
        put("feed_forward.experts_bank", bytes(bank))
        off["feed_forward.expert_stride"] = (stride, 0)  # sentinel size 0
    else:
        for w in ("w1", "w3", "w2"):
            wn = f"feed_forward.{w}.weight"
            put(wn, pack_proj(st, p + wn, p + wn + ".scale"))
    return off


def pack_all(
    st: SafeTensors, cfg: Lfm25Config
) -> tuple[
    list[bytes],
    list[dict[str, tuple[int, int]]],
    dict[str, tuple[int, int]],
    list[tuple[int, int]],
]:
    """Pack full model into weight page blobs.

    Returns:
      pages: list of page bytes
      layer_maps: per-layer dict name→(page_idx_local_off is absolute within page;
                  page index is separate via parts)
      Actually: layer_maps[layer] = name → (page_index, offset, nbytes)
      lm_meta: page, codes_off, scale_off for tied lm_head
      parts: (first, last) layer ranges
    """
    parts = build_parts(cfg)
    pages: list[bytes] = []
    # layer -> name -> (page, off, nbytes)
    layer_maps: list[dict[str, tuple[int, int, int]]] = [
        {} for _ in range(cfg.n_layers)
    ]
    lm_meta: dict[str, int] = {}

    for pi, (first, last) in enumerate(parts):
        blob = bytearray()
        for layer in range(first, last + 1):
            offs = pack_layer(st, cfg, layer, blob)
            for name, (o, n) in offs.items():
                if name == "feed_forward.expert_stride":
                    layer_maps[layer][name] = (pi, o, 0)
                else:
                    layer_maps[layer][name] = (pi, o, n)
        if last == cfg.n_layers - 1:
            g = st.bf16("model.embedding_norm.weight").astype(np.float16)
            o = _append(blob, g.tobytes(order="C"))
            lm_meta["embedding_norm_off"] = o
            lm_meta["embedding_norm_page"] = pi
            lm = pack_lm_head_i8_f16(st, cfg)
            o = _append(blob, lm, align=WEIGHT_PAGE_ALIGN)
            lm_meta["page"] = pi
            lm_meta["codes_off"] = o
            lm_meta["scale_off"] = o + cfg.vocab * cfg.hidden
            lm_meta["vocab"] = cfg.vocab
            lm_meta["hidden"] = cfg.hidden
        # seal page
        sealed = bytes(blob)
        sealed = sealed + b"\x00" * (
            _align_up(len(sealed), WEIGHT_PAGE_ALIGN) - len(sealed)
        )
        if len(sealed) > WEIGHT_PAGE_BYTES:
            raise RuntimeError(
                f"lfm25 part {pi} layers {first}-{last} "
                f"{len(sealed)} > {WEIGHT_PAGE_BYTES}"
            )
        pages.append(sealed)
        print(
            f"[lfm25.pack] part {pi} layers {first}-{last} "
            f"{len(sealed) / (1 << 20):.1f} MiB",
            flush=True,
        )
    return pages, layer_maps, lm_meta, parts


__all__ = [
    "WEIGHT_PAGE_BYTES",
    "expert_bank_bytes",
    "pack_all",
    "pack_u8_scale",
    "build_parts",
]
