# Copyright 2026 REFFT authors.
"""WH-I4 dual-interleaved multi-page pack for LFM2.5 (PagedPipeline ring).

Mirrors ``models.glm46v`` capacity-fill packing:
  * layer weights fill pages under ``PAGE_LIMIT`` (default 1 GiB);
  * ``lm_head`` (+ embedding_norm) always lands on its **own** final page;
  * maps store global ``(page, offset, nbytes)``; program parts rebase to local 0.

Mixer / dense FFN projections use WH-I4 DeepK. Sparse MoE uses the real
engine contract (planar U8 zp=128 expert bank + gate + expert_bias) for
``kMoeRouterFp16`` / ``kFusedMoEExperts`` / ``kLinearU8PlanarM1F16``.

Python only packs/binds; multi-part map/unmap is owned by server
``prog_register_paged`` + ``resident_window``.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from lfm2_5_8b_a1b.config import Lfm25Config
from lfm2_5_8b_a1b.pack import expert_bank_bytes, pack_u8_scale
from lfm2_5_8b_a1b.weights import SafeTensors
from refft.hexagon.ops.linear import (
    WH_TILE,
    _dequant_ufixed4x2_numpy,
    pack_projection_wh_i4,
    quant_i4_per_channel,
)

WEIGHT_PAGE_ALIGN = 2 << 20  # 2 MiB
_U8_ZP = 128
_U4_ZP = 8


def _page_limit_bytes() -> int:
    """Max sealed weight page size (capacity-fill soft ceiling).

    Hardcoded **1 GiB** (no ENV). Prefill (body) and decode (full) **share**
    the same uploaded page set — packing once, never duplicating bytes.
    """
    return 1 << 30


def _page_soft_min_bytes() -> int:
    return 256 << 20


# Import-time snapshot (tests / legacy).
WEIGHT_PAGE_BYTES = _page_limit_bytes()
PAGE_SOFT_MIN = min(_page_soft_min_bytes(), WEIGHT_PAGE_BYTES)


def _align_up(n: int, a: int) -> int:
    return ((n + a - 1) // a) * a


def _append(blob: bytearray, data: bytes, align: int = 128) -> int:
    pad = (-len(blob)) % align
    if pad:
        blob.extend(b"\x00" * pad)
    off = len(blob)
    blob.extend(data)
    return off


def _seal(blob: bytearray, page_limit: int | None = None) -> bytes:
    limit = int(page_limit) if page_limit is not None else _page_limit_bytes()
    sealed = bytes(blob)
    sealed += b"\x00" * (_align_up(len(sealed), WEIGHT_PAGE_ALIGN) - len(sealed))
    if len(sealed) > limit:
        raise RuntimeError(f"pack_wh page {len(sealed)} > PAGE_LIMIT {limit}")
    return sealed


def _load_param_encodings(st: SafeTensors) -> dict[str, dict]:
    """Optional refft_quantization_metadata.json next to the safetensors."""
    meta_path = Path(st.path).parent / "refft_quantization_metadata.json"
    if not meta_path.is_file():
        return {}
    try:
        qmeta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return dict(qmeta.get("param_encodings", {}) or {})


def dequant_pcq_row(
    st: SafeTensors,
    wname: str,
    sname: str,
    *,
    encodings: dict[str, dict] | None = None,
    logical_k: int | None = None,
) -> np.ndarray:
    """[N,K] f32 from ufixed8 (zp=128) or ufixed4x2 (packed K/2, zp=8)."""
    codes = st.u8(wname)
    sc = st.f32(sname).astype(np.float32)
    if codes.ndim != 2 or sc.shape[0] != codes.shape[0]:
        raise ValueError(f"dequant shape {wname} {codes.shape} {sc.shape}")
    enc = (encodings or {}).get(wname) or {}
    kind = str(enc.get("quant_dtype", "") or "")
    _n_rows, k_disk = int(codes.shape[0]), int(codes.shape[1])
    del _n_rows  # shape checked via sc / codes ndim above
    if kind == "ufixed4x2" or (
        not kind and logical_k is not None and k_disk * 2 == int(logical_k)
    ):
        zp = int(enc.get("zero_point", _U4_ZP))
        out_cols = int(logical_k) if logical_k is not None else k_disk * 2
        return _dequant_ufixed4x2_numpy(codes, sc, zero_point=zp, out_cols=out_cols)
    # Planar ufixed8 (default for mixer / dense / gate / many experts).
    zp = int(enc.get("zero_point", _U8_ZP))
    return (codes.astype(np.float32) - float(zp)) * sc[:, None]


def dequant_u8_row(st: SafeTensors, wname: str, sname: str) -> np.ndarray:
    """[N,K] f32 from planar U8 zp=128 + f32 per-row scale (mixer/dense)."""
    return dequant_pcq_row(st, wname, sname)


def pack_proj_wh(
    st: SafeTensors,
    wname: str,
    sname: str,
    *,
    encodings: dict[str, dict] | None = None,
    logical_k: int | None = None,
) -> bytes:
    w = dequant_pcq_row(st, wname, sname, encodings=encodings, logical_k=logical_k)
    n, k = w.shape
    # DeepK dual-interleaved needs N multiple of 2*WH_TILE (64).
    npad = _align_up(n, 2 * WH_TILE)
    kpad = _align_up(k, WH_TILE)
    if npad != n or kpad != k:
        ww = np.zeros((npad, kpad), np.float32)
        ww[:n, :k] = w
        w = ww
    codes, scale = quant_i4_per_channel(w)
    return pack_projection_wh_i4(codes, scale, dual_interleaved=True)


def quant_u8_planar_zp128(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-row absmax → planar u8 zp=128 + f32 scale[N] (MoE kernel contract)."""
    if w.ndim != 2:
        raise ValueError(f"quant_u8_planar wants [N,K], got {w.shape}")
    amax = np.max(np.abs(w.astype(np.float32)), axis=1)
    amax = np.maximum(amax, 1.0e-8)
    scale = (amax / 127.0).astype(np.float32)
    q = np.rint(w.astype(np.float32) / scale[:, None]) + float(_U8_ZP)
    codes = np.clip(q, 0.0, 255.0).astype(np.uint8)
    return codes, scale


def pack_proj_u8_planar(
    st: SafeTensors,
    wname: str,
    sname: str,
    *,
    encodings: dict[str, dict] | None = None,
    logical_k: int | None = None,
) -> bytes:
    """Planar u8 codes[N*K] || f32 scale[N] for gate / expert bank."""
    codes_raw = st.u8(wname)
    sc = st.f32(sname).astype(np.float32)
    enc = (encodings or {}).get(wname) or {}
    kind = str(enc.get("quant_dtype", "") or "")
    n, k_disk = int(codes_raw.shape[0]), int(codes_raw.shape[1])
    # Fast path: already planar ufixed8 zp=128 with full K — no re-roundtrip.
    if kind in ("", "ufixed8") and (logical_k is None or k_disk == int(logical_k)):
        zp = int(enc.get("zero_point", _U8_ZP))
        if zp == _U8_ZP and sc.shape[0] == n:
            return pack_u8_scale(codes_raw, sc)
    w = dequant_pcq_row(st, wname, sname, encodings=encodings, logical_k=logical_k)
    codes, scale = quant_u8_planar_zp128(w)
    return pack_u8_scale(codes, scale)


def planar_u8_to_wh_i8(codes_u8: np.ndarray) -> np.ndarray:
    """Repack planar u8 zp128 [N,K] → WH-I8 for m1n32 vrmpy (N,K % 32 == 0).

    Layout: for each n-tile (32 cols) and k-tile (32):
      8 vectors of 128 B, vector bb holds cols[32] × k[bb*4:bb*4+4] as i8.
    Same byte count as planar N*K. Vectorized (no Python tile loops).
    """
    if codes_u8.ndim != 2:
        raise ValueError(f"planar_u8_to_wh_i8 wants [N,K], got {codes_u8.shape}")
    n, k = int(codes_u8.shape[0]), int(codes_u8.shape[1])
    if (n % 32) != 0 or (k % 32) != 0:
        raise ValueError(f"WH-I8 needs N,K % 32 == 0, got N={n} K={k}")
    i8 = (codes_u8.astype(np.int16) - _U8_ZP).astype(np.int8)
    n_tiles, k_tiles = n // 32, k // 32
    # [nt, 32, kt, 8, 4] → [nt, kt, 8, 32, 4]
    blk = i8.reshape(n_tiles, 32, k_tiles, 8, 4)
    out = np.transpose(blk, (0, 2, 3, 1, 4))
    return out.reshape(-1)


def pack_proj_wh_i8(
    st: SafeTensors,
    wname: str,
    sname: str,
    *,
    encodings: dict[str, dict] | None = None,
    logical_k: int | None = None,
    rows: int | None = None,
) -> bytes:
    """WH-I8 codes[N*K] || f32 scale[N] for MoE expert GEMV (m1n32)."""
    # Get planar u8 first, then repack.
    planar = pack_proj_u8_planar(
        st, wname, sname, encodings=encodings, logical_k=logical_k
    )
    n = int(rows if rows is not None else st.u8(wname).shape[0])
    k = int(logical_k if logical_k is not None else st.u8(wname).shape[1])
    codes = np.frombuffer(planar[: n * k], dtype=np.uint8).reshape(n, k)
    scale = np.frombuffer(planar[n * k :], dtype=np.float32).copy()
    if scale.shape[0] != n:
        raise ValueError(f"{wname}: scale {scale.shape} vs N={n}")
    wh = planar_u8_to_wh_i8(codes)
    return wh.tobytes(order="C") + scale.tobytes(order="C")


def pack_expert_u8(
    st: SafeTensors,
    prefix: str,
    cfg: Lfm25Config,
    *,
    encodings: dict[str, dict] | None = None,
    down_tp_world: int = 0,
) -> bytes:
    """One expert bank: w1|s1|w3|s3|w2|s2 as **WH-I8**.

    Production LFM uses **classic full-K w2** (HVX-EP decode + HMX fused
    prefill). Set ``down_tp_world=4`` only for moe_bench HVX-TP col-shard pack.
    """
    H, interm = cfg.hidden, cfg.moe_intermediate
    parts: list[bytes] = []
    for w, rows, cols in (
        ("w1", interm, H),
        ("w3", interm, H),
        ("w2", H, interm),
    ):
        wname = f"{prefix}{w}.weight"
        sname = f"{prefix}{w}.weight.scale"
        blob = pack_proj_wh_i8(
            st, wname, sname, encodings=encodings, logical_k=cols, rows=rows
        )
        need = rows * cols + rows * 4
        if len(blob) != need:
            raise ValueError(
                f"{wname}: packed {len(blob)} bytes, expected {need} "
                f"(rows={rows} cols={cols} WH-I8)"
            )
        if w == "w2" and down_tp_world and int(down_tp_world) > 1:
            from lfm2_5_8b_a1b.benches.common import repack_wh_i8_down_col_shard

            codes = blob[: rows * cols]
            scale = blob[rows * cols :]
            codes = repack_wh_i8_down_col_shard(
                codes, n=rows, k=cols, world=int(down_tp_world)
            )
            blob = codes + scale
            if len(blob) != need:
                raise ValueError(f"{wname}: col-shard pack size {len(blob)} != {need}")
        parts.append(blob)
    return b"".join(parts)


def pack_lm_i8(st: SafeTensors, cfg: Lfm25Config) -> tuple[bytes, dict[str, int]]:
    """Tied embed for u8×i8 lm_head vrmpy + argmax.

    Layout (planar, contiguous planes)::

        int8  codes[vocab * hidden]     # (u8 - 128) signed
        f32   nsum_neg[vocab]           # -128 * sum_k codes[v,k]
        f32   scale[vocab]              # weight row scale

    Matches ``emit_lm_head_argmax_vrmpy`` with ``online_nsum=False``,
    ``nsum_is_f32=True``, ``scale_is_f32=True``, ``sideband_tile_major=False``.
    """
    codes_u8 = st.u8("model.embed_tokens.weight")
    sc = st.f32("model.embed_tokens.weight.scale")
    v, h = codes_u8.shape
    tr = 1024
    vp = _align_up(v, tr)
    hp = _align_up(h, 128)
    codes = np.zeros((vp, hp), np.int8)
    codes[:v, :h] = (codes_u8.astype(np.int16) - _U8_ZP).astype(np.int8)
    # zp128 act correction: sum((a-128)*w) = sum(a*w) + (-128*sum(w)).
    nsum = (-float(_U8_ZP) * codes.astype(np.int32).sum(axis=1)).astype(np.float32)
    scale = np.zeros((vp,), np.float32)
    scale[:v] = sc.astype(np.float32)
    codes_bytes = vp * hp
    nsum_bytes = vp * 4
    blob = codes.tobytes(order="C") + nsum.tobytes(order="C") + scale.tobytes(order="C")
    meta = {
        "codes_off": 0,
        "nsum_off": codes_bytes,
        "scale_off": codes_bytes + nsum_bytes,
        "vocab": vp,
        "hidden": hp,
        "tile_rows": tr,
        "nsum_is_f32": 1,
        "scale_is_f32": 1,
    }
    return blob, meta


def _pack_one_layer(
    st: SafeTensors,
    cfg: Lfm25Config,
    layer: int,
    *,
    encodings: dict[str, dict] | None = None,
) -> dict[str, bytes]:
    """Materialize all tensors for one hybrid layer.

    Dense FFN / mixer: WH-I4. MoE layers: real planar-U8 expert bank + gate
    (``kMoeRouterFp16`` + ``kFusedMoEExperts``), not expert-0 smoke.
    """
    p = f"model.layers.{layer}."
    enc = encodings or {}
    out: dict[str, bytes] = {}
    for nk in ("operator_norm.weight", "ffn_norm.weight"):
        out[nk] = st.bf16(p + nk).astype(np.float16).tobytes()
    if cfg.is_attention(layer):
        for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
            w = f"self_attn.{proj}.weight"
            out[w] = pack_proj_wh(st, p + w, p + w + ".scale", encodings=enc)
        for nk in ("self_attn.q_layernorm.weight", "self_attn.k_layernorm.weight"):
            out[nk] = st.bf16(p + nk).astype(np.float16).tobytes()
    else:
        out["conv.in_proj.weight"] = pack_proj_wh(
            st,
            p + "conv.in_proj.weight",
            p + "conv.in_proj.weight.scale",
            encodings=enc,
        )
        out["conv.out_proj.weight"] = pack_proj_wh(
            st,
            p + "conv.out_proj.weight",
            p + "conv.out_proj.weight.scale",
            encodings=enc,
        )
        raw = st.bf16(p + "conv.conv.weight").reshape(cfg.hidden, 3)
        out["conv.conv.weight"] = np.ascontiguousarray(
            raw.T.astype(np.float16)
        ).tobytes()
    if cfg.is_moe(layer):
        # Gate: WH-I4 DeepK (N=n_experts=32, K=H). Not planar — planar
        # kLinearU8PlanarM1F16 is currently kErrNotImpl on the v73 skel path
        # used by LFM; experts still use planar U8 for moe_topk_swiglu_u8.
        out["feed_forward.gate.weight"] = pack_proj_wh(
            st,
            p + "feed_forward.gate.weight",
            p + "feed_forward.gate.weight.scale",
            encodings=enc,
            logical_k=cfg.hidden,
        )
        bias = st.f32(p + "feed_forward.expert_bias").astype(np.float32)
        if bias.shape[0] != cfg.n_experts:
            raise ValueError(
                f"layer {layer} expert_bias {bias.shape} != E={cfg.n_experts}"
            )
        out["feed_forward.expert_bias"] = bias.tobytes(order="C")
        stride = expert_bank_bytes(cfg)
        bank = bytearray()
        for e in range(cfg.n_experts):
            ep = p + f"feed_forward.experts.{e}."
            raw = pack_expert_u8(st, ep, cfg, encodings=enc)
            if len(raw) != stride:
                raise ValueError(
                    f"layer {layer} expert {e}: bank {len(raw)} != stride {stride}"
                )
            bank.extend(raw)
        out["feed_forward.experts_bank"] = bytes(bank)
        print(
            f"[lfm25.pack_wh] layer {layer} MoE bank "
            f"{len(bank) / (1 << 20):.1f} MiB "
            f"(E={cfg.n_experts} stride={stride})",
            flush=True,
        )
    else:
        for w in ("w1", "w3", "w2"):
            wn = f"feed_forward.{w}.weight"
            out[wn] = pack_proj_wh(st, p + wn, p + wn + ".scale", encodings=enc)
    return out


def pack_model_pages(
    st: SafeTensors,
    cfg: Lfm25Config,
    layers: Sequence[int],
) -> tuple[
    list[bytes],
    list[dict[str, tuple[int, int, int]]],
    dict[str, Any],
    list[tuple[int, int]],
]:
    """Capacity-fill pack: layer pages + dedicated lm_head page.

    Returns
    -------
    pages
        Sealed weight page blobs (global index order).
    layer_maps
        Per global layer index → name → (page, off, nbytes). Empty for
        layers not in ``layers``.
    lm_meta
        lm_head offsets on the **last** page (global page index).
    part_layer_ranges
        ``[lo, hi)`` layer index range for each **layer** weight page (not
        including the lm-only page).
    """
    layer_list = [int(x) for x in layers]
    if not layer_list:
        raise ValueError("pack_model_pages: empty layers")

    page_limit = _page_limit_bytes()
    encodings = _load_param_encodings(st)
    pages: list[bytes] = []
    maps: list[dict[str, tuple[int, int, int]]] = [{} for _ in range(cfg.n_layers)]
    part_ranges: list[tuple[int, int]] = []

    cur = bytearray()
    cur_page = 0
    range_lo = layer_list[0]
    last_layer = layer_list[0]

    def flush_page(hi_layer_exclusive: int) -> None:
        nonlocal cur, cur_page, range_lo
        if not cur and range_lo >= hi_layer_exclusive:
            return
        sealed = _seal(cur, page_limit)
        pages.append(sealed)
        part_ranges.append((range_lo, hi_layer_exclusive))
        print(
            f"[lfm25.pack_wh] layer_page={cur_page} "
            f"layers=[{range_lo},{hi_layer_exclusive}) "
            f"{len(sealed) / (1 << 20):.1f} MiB "
            f"(limit={page_limit >> 20} MiB)",
            flush=True,
        )
        cur = bytearray()
        cur_page += 1

    print(
        f"[lfm25.pack_wh] capacity-fill page_limit={page_limit >> 20} MiB "
        f"(peak1: one page mapped; prefill/decode share these pages)",
        flush=True,
    )

    for li in layer_list:
        items = _pack_one_layer(st, cfg, li, encodings=encodings)
        need = sum(len(v) + 128 for v in items.values())
        # Capacity-fill: seal when next layer would exceed limit. MoE bank
        # ~337 MiB; with 2 GiB limit several layers share one page.
        if cur and len(cur) + need > page_limit:
            flush_page(li)
            range_lo = li
        if need > page_limit:
            raise RuntimeError(
                f"layer {li} alone needs ~{need / (1 << 20):.1f} MiB > "
                f"PAGE_LIMIT {page_limit / (1 << 20):.0f} MiB"
            )
        for key, data in items.items():
            o = _append(cur, data)
            maps[li][key] = (cur_page, o, len(data))
        last_layer = li

    if cur:
        flush_page(last_layer + 1)

    # Dedicated lm_head page (never co-located with layers — keeps ring peak
    # ≈ max(layer_page, lm_page) like glm46v). Same page set is referenced by
    # both body (prefill) and full (decode) pipelines — never duplicated.
    lm_blob_raw, lm_meta = pack_lm_i8(st, cfg)
    lm_page_blob = bytearray()
    g = st.bf16("model.embedding_norm.weight").astype(np.float16)
    en_off = _append(lm_page_blob, g.tobytes())
    lm_off = _append(lm_page_blob, lm_blob_raw, align=WEIGHT_PAGE_ALIGN)
    lm_page = len(pages)
    lm_meta["page"] = lm_page
    lm_meta["codes_off"] = lm_off + int(lm_meta["codes_off"])
    lm_meta["nsum_off"] = lm_off + int(lm_meta["nsum_off"])
    lm_meta["scale_off"] = lm_off + int(lm_meta["scale_off"])
    lm_meta["embedding_norm_page"] = lm_page
    lm_meta["embedding_norm_off"] = en_off
    sealed_lm = _seal(lm_page_blob, page_limit)
    pages.append(sealed_lm)
    print(
        f"[lfm25.pack_wh] lm_page={lm_page} "
        f"{len(sealed_lm) / (1 << 20):.1f} MiB "
        f"vocab={lm_meta['vocab']} pages_total={len(pages)}",
        flush=True,
    )
    return pages, maps, lm_meta, part_ranges


def pack_dense_slice(
    st: SafeTensors, cfg: Lfm25Config, layers: list[int]
) -> tuple[bytes, list[dict[str, tuple[int, int, int]]], dict[str, int]]:
    """Legacy single-page pack (layers + lm). Prefer :func:`pack_model_pages`."""
    pages, maps, lm_meta, _ = pack_model_pages(st, cfg, layers)
    if len(pages) != 1:
        # Collapse only when layers+lm fit one page (rare for full lm).
        # Keep API: return first page only is wrong — raise.
        raise RuntimeError(
            f"pack_dense_slice needs single page; got {len(pages)} "
            f"(use pack_model_pages + prog_register_paged)"
        )
    return pages[0], maps, lm_meta


__all__ = [
    "pack_model_pages",
    "pack_dense_slice",
    "pack_proj_wh",
    "pack_lm_i8",
    "pack_proj_u8_planar",
    "pack_expert_u8",
    "expert_bank_bytes",
    "WEIGHT_PAGE_BYTES",
    "WEIGHT_PAGE_ALIGN",
    "dequant_u8_row",
    "dequant_pcq_row",
    "quant_u8_planar_zp128",
]
