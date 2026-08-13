# Copyright 2026 REFFT authors.
"""WH-I4 dual-interleaved multi-page pack for LFM2.5 (PagedPipeline ring).

Capacity-fill packing under ``PAGE_LIMIT``:

  * **Atom** = one complete operator's weights (must not split across pages):
    - ``mixer``: operator_norm + attn (Q/K/V/O + q/k LN) **or** short-conv
    - ``ffn``: ffn_norm + dense SwiGLU **or** MoE (gate + bias + expert bank)
  * Atoms are packed in layer order (mixer then ffn) to fill each page.
  * Granularity is **not** a full layer: a MoE bank may alone fill a page while
    the next page starts with that layer's following work — actually mixer
    always precedes ffn for the same layer; ffn may land on a later page if
    the bank does not fit with prior atoms.
  * ``lm_head`` (+ embedding_norm) **merges into the last body weight page**
    when it fits under the fill limit; otherwise its own final page.
  * maps store global ``(page, offset, nbytes)``; program parts rebase to 0.

Mixer / dense FFN: WH-I4 DeepK. MoE: planar U8 expert bank + gate + bias.

Python only packs/binds; multi-part map/unmap is owned by server
``prog_register_paged`` + ``resident_window``.
"""

from __future__ import annotations

import json
import os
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


def _page_limit_bytes(*, device_world: int = 1) -> int:
    """Max sealed weight page size (capacity-fill soft ceiling).

    Hardcoded (no ENV) — Python dual ~27 / single ~21 path:

    * **single** (``device_world==1``): **1 GiB**
    * **dual** (``device_world>1``): **448 MiB** — TP halves MoE banks; map/unmap
      hides under depth-2 peak-2 DSP queue.
    """
    if int(device_world) > 1:
        return 448 << 20
    return 1 << 30


def _page_soft_min_bytes() -> int:
    return 256 << 20


# Import-time snapshot (tests / legacy); pack_model_pages re-reads each call.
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


def pack_f32_wh_i4(w: np.ndarray) -> bytes:
    """Quantize + WH-I4 DeepK-pack a float32 [N,K] matrix (pads N/K to tiles)."""
    if w.ndim != 2:
        raise ValueError(f"pack_f32_wh_i4 wants [N,K], got {w.shape}")
    n, k = int(w.shape[0]), int(w.shape[1])
    # DeepK dual-interleaved needs N multiple of 2*WH_TILE (64).
    npad = _align_up(n, 2 * WH_TILE)
    kpad = _align_up(k, WH_TILE)
    if npad != n or kpad != k:
        ww = np.zeros((npad, kpad), np.float32)
        ww[:n, :k] = w.astype(np.float32, copy=False)
        w = ww
    else:
        w = np.ascontiguousarray(w, dtype=np.float32)
    codes, scale = quant_i4_per_channel(w)
    return pack_projection_wh_i4(codes, scale, dual_interleaved=True)


def pack_proj_wh(
    st: SafeTensors,
    wname: str,
    sname: str,
    *,
    encodings: dict[str, dict] | None = None,
    logical_k: int | None = None,
    row_slice: tuple[int, int] | None = None,
    col_slice: tuple[int, int] | None = None,
) -> bytes:
    """WH-I4 DeepK pack. Optional TP shard via row_slice / col_slice on f32.

    * Column-parallel (up/gate): ``row_slice=(n0, n1)`` keeps rows [n0,n1).
    * Row-parallel (down): ``col_slice=(k0, k1)`` keeps cols [k0,k1).
    """
    w = dequant_pcq_row(st, wname, sname, encodings=encodings, logical_k=logical_k)
    if row_slice is not None:
        w = w[int(row_slice[0]) : int(row_slice[1]), :]
    if col_slice is not None:
        w = w[:, int(col_slice[0]) : int(col_slice[1])]
    return pack_f32_wh_i4(w)


def pack_conv_in_proj_channel_tp(
    st: SafeTensors,
    wname: str,
    sname: str,
    *,
    hidden: int,
    device_rank: int,
    device_world: int,
    encodings: dict[str, dict] | None = None,
) -> bytes:
    """Column-TP pack for short-conv ``in_proj`` [3H, H] → local [3·H/w, H].

    Full layout is concatenated ``B||C||x`` (each H rows). Rank ``r`` keeps
    channel block ``[r·H_loc, (r+1)·H_loc)`` from each of the three blocks and
    restacks them as local ``B||C||x`` of width ``H_loc = H // world``.
    """
    world = max(1, int(device_world))
    rank = int(device_rank)
    H = int(hidden)
    if world < 2:
        return pack_proj_wh(st, wname, sname, encodings=encodings)
    if (H % world) != 0:
        raise ValueError(f"conv TP: hidden {H} not divisible by world {world}")
    if rank < 0 or rank >= world:
        raise ValueError(f"conv TP: device_rank {rank} out of world {world}")
    w = dequant_pcq_row(st, wname, sname, encodings=encodings)
    if w.shape[0] < 3 * H or w.shape[1] < H:
        raise ValueError(f"conv.in_proj expected >=[{3 * H},{H}], got {w.shape}")
    H_loc = H // world
    c0 = rank * H_loc
    c1 = c0 + H_loc
    b_rows = w[c0:c1, :H]
    c_rows = w[H + c0 : H + c1, :H]
    x_rows = w[2 * H + c0 : 2 * H + c1, :H]
    w_loc = np.concatenate([b_rows, c_rows, x_rows], axis=0)
    return pack_f32_wh_i4(w_loc)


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
    row_slice: tuple[int, int] | None = None,
    col_slice: tuple[int, int] | None = None,
) -> bytes:
    """WH-I8 codes[N*K] || f32 scale[N] for MoE expert GEMV (m1n32).

    Optional ``row_slice`` / ``col_slice`` on the dequantized f32 matrix for
    multi-HTP intermediate TP (w1/w3 row-shard N, w2 col-shard K).
    """
    # Dequant path when TP-slicing so slices stay exact on f32 before re-quant.
    if row_slice is not None or col_slice is not None:
        w = dequant_pcq_row(st, wname, sname, encodings=encodings, logical_k=logical_k)
        if row_slice is not None:
            w = w[int(row_slice[0]) : int(row_slice[1]), :]
        if col_slice is not None:
            w = w[:, int(col_slice[0]) : int(col_slice[1])]
        codes, scale = quant_u8_planar_zp128(w)
        wh = planar_u8_to_wh_i8(codes)
        return wh.tobytes(order="C") + scale.astype(np.float32).tobytes(order="C")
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
    intermediate_slice: tuple[int, int] | None = None,
) -> bytes:
    """One expert bank: w1|s1|w3|s3|w2|s2 as **WH-I8**.

    Production LFM uses **classic full-K w2** (HVX-EP decode + HMX fused
    prefill). Set ``down_tp_world=4`` only for moe_bench HVX-TP col-shard pack.

    Multi-HTP intermediate TP: pass ``intermediate_slice=(i0, i1)`` so this
    rank packs local I_loc = i1-i0 (w1/w3 rows, w2 cols).
    """
    H = cfg.hidden
    I_full = cfg.moe_intermediate
    if intermediate_slice is not None:
        i0, i1 = int(intermediate_slice[0]), int(intermediate_slice[1])
        if i0 < 0 or i1 > I_full or i1 <= i0:
            raise ValueError(f"bad intermediate_slice={(i0, i1)} vs I={I_full}")
        interm = i1 - i0
        row_sl = (i0, i1)
        col_sl = (i0, i1)
    else:
        interm = I_full
        row_sl = None
        col_sl = None
    parts: list[bytes] = []
    for w, rows, cols, rsl, csl in (
        ("w1", interm, H, row_sl, None),
        ("w3", interm, H, row_sl, None),
        ("w2", H, interm, None, col_sl),
    ):
        wname = f"{prefix}{w}.weight"
        sname = f"{prefix}{w}.weight.scale"
        # Full geometry before slice: w1/w3 [I_full,H], w2 [H,I_full].
        full_rows = I_full if w in ("w1", "w3") else H
        full_cols = H if w in ("w1", "w3") else I_full
        blob = pack_proj_wh_i8(
            st,
            wname,
            sname,
            encodings=encodings,
            logical_k=full_cols,
            rows=full_rows,
            row_slice=rsl,
            col_slice=csl,
        )
        need = rows * cols + rows * 4
        if len(blob) != need:
            raise ValueError(
                f"{wname}: packed {len(blob)} bytes, expected {need} "
                f"(rows={rows} cols={cols} WH-I8 slice={rsl}/{csl})"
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


def pack_lm_i8(
    st: SafeTensors,
    cfg: Lfm25Config,
    *,
    device_rank: int = 0,
    device_world: int = 1,
) -> tuple[bytes, dict[str, int]]:
    """Tied embed for u8×i8 lm_head vrmpy + argmax.

    Layout (planar, contiguous planes)::

        int8  codes[vocab_local * hidden]     # (u8 - 128) signed
        f32   nsum_neg[vocab_local]           # -128 * sum_k codes[v,k]
        f32   scale[vocab_local]              # weight row scale

    When ``device_world>1``, rows are **column-TP sharded** on vocab::

        global row g = device_rank * vocab_local + local
        each rank packs only its V//world rows (must divide evenly).

    Matches ``emit_lm_head_argmax_vrmpy`` with ``online_nsum=False``,
    ``nsum_is_f32=True``, ``scale_is_f32=True``, ``sideband_tile_major=False``.
    """
    codes_u8 = st.u8("model.embed_tokens.weight")
    sc = st.f32("model.embed_tokens.weight.scale")
    v_full, h = int(codes_u8.shape[0]), int(codes_u8.shape[1])
    world = max(1, int(device_world))
    rank = int(device_rank)
    if world > 1:
        if (v_full % world) != 0:
            raise ValueError(
                f"pack_lm_i8: vocab {v_full} not divisible by world {world}"
            )
        if rank < 0 or rank >= world:
            raise ValueError(f"pack_lm_i8: device_rank {rank} out of {world}")
        v_loc = v_full // world
        row0 = rank * v_loc
        row1 = row0 + v_loc
        codes_u8 = codes_u8[row0:row1]
        sc = sc[row0:row1]
    else:
        v_loc = v_full
        row0 = 0
    # Tile must divide local vocab (dual V/2=64000 → prefer 512 not 1024).
    tr = 1024
    for cand in (1024, 512, 256, 128, 64):
        if (v_loc % cand) == 0:
            tr = cand
            break
    else:
        raise ValueError(
            f"pack_lm_i8: vocab_local {v_loc} not divisible by any tile "
            f"in (1024,512,256,128,64)"
        )
    vp = v_loc  # no pad when tile divides exactly
    hp = _align_up(h, 128)
    codes = np.zeros((vp, hp), np.int8)
    codes[:v_loc, :h] = (codes_u8.astype(np.int16) - _U8_ZP).astype(np.int8)
    # zp128 act correction: sum((a-128)*w) = sum(a*w) + (-128*sum(w)).
    nsum = (-float(_U8_ZP) * codes.astype(np.int32).sum(axis=1)).astype(np.float32)
    scale = np.zeros((vp,), np.float32)
    scale[:v_loc] = sc.astype(np.float32)
    codes_bytes = vp * hp
    nsum_bytes = vp * 4
    blob = codes.tobytes(order="C") + nsum.tobytes(order="C") + scale.tobytes(order="C")
    meta = {
        "codes_off": 0,
        "nsum_off": codes_bytes,
        "scale_off": codes_bytes + nsum_bytes,
        "vocab": vp,
        "vocab_full": v_full,
        "vocab_base": row0,
        "device_world": world,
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
    device_rank: int = 0,
    device_world: int = 1,
) -> dict[str, bytes]:
    """Materialize all tensors for one hybrid layer.

    Dense FFN / mixer: WH-I4. MoE layers: real planar-U8 expert bank + gate
    (``kMoeRouterFp16`` + ``kFusedMoEExperts``), not expert-0 smoke.

    When ``device_world>1``:
      * Dense FFN: w1/w3 row-shard N, w2 col-shard K
      * MoE experts: intermediate TP (I//world) — w1/w3 row-shard, w2 col-shard
      * Attn GQA: head-TP — Q/K/V column-shard heads, O row-shard K
      * Short-conv: channel-TP — in_proj column on B||C||x channels, depthwise
        kernel channel-shard, out_proj row-parallel on K=H_loc (AR after)
      * Router gate: full replicate
    """
    p = f"model.layers.{layer}."
    enc = encodings or {}
    world = max(1, int(device_world))
    rank = int(device_rank)
    if world > 1 and (rank < 0 or rank >= world):
        raise ValueError(f"device_rank {rank} out of world {world}")
    out: dict[str, bytes] = {}
    for nk in ("operator_norm.weight", "ffn_norm.weight"):
        out[nk] = st.bf16(p + nk).astype(np.float16).tobytes()
    if cfg.is_attention(layer):
        # Head-TP (Megatron column-QKV + row-O). Requires q/kv heads % world.
        q_w = int(cfg.q_width)
        kv_w = int(cfg.kv_width)
        q_slice = kv_slice = None
        if world > 1:
            if (cfg.q_heads % world) != 0 or (cfg.kv_heads % world) != 0:
                raise ValueError(
                    f"attn TP: q_heads={cfg.q_heads} kv_heads={cfg.kv_heads} "
                    f"not divisible by world={world}"
                )
            q_loc = q_w // world
            kv_loc = kv_w // world
            q0 = rank * q_loc
            kv0 = rank * kv_loc
            q_slice = (q0, q0 + q_loc)
            kv_slice = (kv0, kv0 + kv_loc)
            print(
                f"[lfm25.pack_wh] layer {layer} attn TP "
                f"q_rows={q_slice} kv_rows={kv_slice} "
                f"o_cols={q_slice} world={world} rank={rank}",
                flush=True,
            )
        out["self_attn.q_proj.weight"] = pack_proj_wh(
            st,
            p + "self_attn.q_proj.weight",
            p + "self_attn.q_proj.weight.scale",
            encodings=enc,
            row_slice=q_slice,
        )
        out["self_attn.k_proj.weight"] = pack_proj_wh(
            st,
            p + "self_attn.k_proj.weight",
            p + "self_attn.k_proj.weight.scale",
            encodings=enc,
            row_slice=kv_slice,
        )
        out["self_attn.v_proj.weight"] = pack_proj_wh(
            st,
            p + "self_attn.v_proj.weight",
            p + "self_attn.v_proj.weight.scale",
            encodings=enc,
            row_slice=kv_slice,
        )
        # out_proj [H, Q]: row-parallel on K (= local Q width).
        out["self_attn.out_proj.weight"] = pack_proj_wh(
            st,
            p + "self_attn.out_proj.weight",
            p + "self_attn.out_proj.weight.scale",
            encodings=enc,
            col_slice=q_slice,
        )
        for nk in ("self_attn.q_layernorm.weight", "self_attn.k_layernorm.weight"):
            # Per-head gamma (head_dim) — full replicate, tiny.
            out[nk] = st.bf16(p + nk).astype(np.float16).tobytes()
    else:
        # Channel-TP short-conv (world>1): each rank owns H_loc = H//world
        # channels of B/C/x + depthwise + out_proj K; full residual after AR.
        # Disable with LFM25_CONV_CHANNEL_TP=0 for A/B.
        H = int(cfg.hidden)
        conv_tp = world > 1
        if conv_tp:
            raw_env = os.environ.get("LFM25_CONV_CHANNEL_TP", "1").strip()
            conv_tp = raw_env not in ("0", "false", "False", "no", "off")
        if conv_tp:
            if (H % world) != 0:
                raise ValueError(f"conv TP: hidden {H} not divisible by world {world}")
            H_loc = H // world
            c0 = rank * H_loc
            ch_slice = (c0, c0 + H_loc)
            print(
                f"[lfm25.pack_wh] layer {layer} conv channel-TP "
                f"ch={ch_slice} in_N={3 * H_loc} out_K={H_loc} "
                f"world={world} rank={rank}",
                flush=True,
            )
            out["conv.in_proj.weight"] = pack_conv_in_proj_channel_tp(
                st,
                p + "conv.in_proj.weight",
                p + "conv.in_proj.weight.scale",
                hidden=H,
                device_rank=rank,
                device_world=world,
                encodings=enc,
            )
            out["conv.out_proj.weight"] = pack_proj_wh(
                st,
                p + "conv.out_proj.weight",
                p + "conv.out_proj.weight.scale",
                encodings=enc,
                col_slice=ch_slice,
            )
            raw = st.bf16(p + "conv.conv.weight").reshape(H, 3)
            raw = raw[ch_slice[0] : ch_slice[1], :]
            out["conv.conv.weight"] = np.ascontiguousarray(
                raw.T.astype(np.float16)
            ).tobytes()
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
            raw = st.bf16(p + "conv.conv.weight").reshape(H, 3)
            out["conv.conv.weight"] = np.ascontiguousarray(
                raw.T.astype(np.float16)
            ).tobytes()
    if cfg.is_moe(layer):
        # Gate: WH-I4 DeepK (N=n_experts=32, K=H). Full replicate (small).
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
        I_full = int(cfg.moe_intermediate)
        if world > 1:
            if (I_full % world) != 0:
                raise ValueError(
                    f"moe_intermediate {I_full} not divisible by world {world}"
                )
            I_loc = I_full // world
            i0 = rank * I_loc
            i1 = i0 + I_loc
            inter_slice = (i0, i1)
        else:
            I_loc = I_full
            inter_slice = None
        stride = expert_bank_bytes(cfg, intermediate=I_loc)
        bank = bytearray()
        for e in range(cfg.n_experts):
            ep = p + f"feed_forward.experts.{e}."
            raw = pack_expert_u8(
                st, ep, cfg, encodings=enc, intermediate_slice=inter_slice
            )
            if len(raw) != stride:
                raise ValueError(
                    f"layer {layer} expert {e}: bank {len(raw)} != stride "
                    f"{stride} (I_loc={I_loc})"
                )
            bank.extend(raw)
        out["feed_forward.experts_bank"] = bytes(bank)
        print(
            f"[lfm25.pack_wh] layer {layer} MoE bank "
            f"{len(bank) / (1 << 20):.1f} MiB "
            f"(E={cfg.n_experts} stride={stride} I_loc={I_loc} "
            f"world={world} rank={rank})",
            flush=True,
        )
    else:
        interm = int(cfg.dense_intermediate)
        I_loc = interm // world if world > 1 else interm
        if world > 1 and (interm % world) != 0:
            raise ValueError(
                f"dense_intermediate {interm} not divisible by world {world}"
            )
        n0 = rank * I_loc
        n1 = n0 + I_loc
        # w1/w3: [I, H] column-shard rows; w2: [H, I] row-shard cols.
        out["feed_forward.w1.weight"] = pack_proj_wh(
            st,
            p + "feed_forward.w1.weight",
            p + "feed_forward.w1.weight.scale",
            encodings=enc,
            row_slice=(n0, n1) if world > 1 else None,
        )
        out["feed_forward.w3.weight"] = pack_proj_wh(
            st,
            p + "feed_forward.w3.weight",
            p + "feed_forward.w3.weight.scale",
            encodings=enc,
            row_slice=(n0, n1) if world > 1 else None,
        )
        out["feed_forward.w2.weight"] = pack_proj_wh(
            st,
            p + "feed_forward.w2.weight",
            p + "feed_forward.w2.weight.scale",
            encodings=enc,
            col_slice=(n0, n1) if world > 1 else None,
        )
    return out


# Operator-atom kinds: one complete operator's weights (atomic page unit).
ATOM_MIXER = "mixer"  # operator_norm + attn OR short-conv
ATOM_FFN = "ffn"  # ffn_norm + dense SwiGLU OR MoE (gate+bias+bank)


def _split_layer_atoms(
    items: dict[str, bytes],
) -> list[tuple[str, dict[str, bytes]]]:
    """Split one layer's tensors into ordered (kind, items) atoms.

    Mixer always precedes FFN so program order matches residual flow.
    """
    mixer: dict[str, bytes] = {}
    ffn: dict[str, bytes] = {}
    for key, data in items.items():
        if key == "ffn_norm.weight" or key.startswith("feed_forward."):
            ffn[key] = data
        else:
            mixer[key] = data
    out: list[tuple[str, dict[str, bytes]]] = []
    if mixer:
        out.append((ATOM_MIXER, mixer))
    if ffn:
        out.append((ATOM_FFN, ffn))
    if not out:
        raise ValueError("layer produced no weight atoms")
    return out


def _atom_nbytes(items: dict[str, bytes]) -> int:
    """Bytes needed to append atom (payload + per-tensor align slack)."""
    return sum(len(v) + 128 for v in items.values())


def pack_model_pages(
    st: SafeTensors,
    cfg: Lfm25Config,
    layers: Sequence[int],
    *,
    device_rank: int = 0,
    device_world: int = 1,
) -> tuple[
    list[bytes],
    list[dict[str, tuple[int, int, int]]],
    dict[str, Any],
    list[tuple[int, int]],
    list[list[tuple[str, int]]],
]:
    """Capacity-fill pack by **operator atom** + dedicated lm_head page.

    Returns
    -------
    pages
        Sealed weight page blobs (global index order).
    layer_maps
        Per global layer index → name → (page, off, nbytes).
    lm_meta
        lm_head offsets on the **last** page (global page index).
    part_layer_ranges
        ``[lo, hi)`` layer span covered by each **body** weight page
        (compat / logging; may span partial layers when mixer|ffn split).
    part_op_specs
        For each body page: ordered list of ``(atom_kind, layer)`` with
        ``atom_kind in {mixer, ffn}``. Program parts emit exactly these steps.
    """
    layer_list = [int(x) for x in layers]
    if not layer_list:
        raise ValueError("pack_model_pages: empty layers")

    page_limit = _page_limit_bytes(device_world=device_world)
    # Soft fill ceiling: keep body pages mappable under 2-page ring peak
    # (~1.5 GiB). 768 MiB → 2×page ≤ 1.5 GiB dual-map budget (no ENV).
    fill_limit = min(page_limit, 768 << 20)
    encodings = _load_param_encodings(st)
    pages: list[bytes] = []
    maps: list[dict[str, tuple[int, int, int]]] = [{} for _ in range(cfg.n_layers)]
    part_ranges: list[tuple[int, int]] = []
    part_ops: list[list[tuple[str, int]]] = []

    cur = bytearray()
    cur_page = 0
    cur_ops: list[tuple[str, int]] = []

    def flush_page(*, as_body: bool = True) -> None:
        """Seal ``cur``. Body pages append to ``part_ops``; lm-only skips."""
        nonlocal cur, cur_page, cur_ops
        if not cur:
            return
        sealed = _seal(cur, page_limit)
        pages.append(sealed)
        if as_body and cur_ops:
            layers_on = [li for _, li in cur_ops]
            lo = min(layers_on)
            hi = max(layers_on) + 1
            part_ranges.append((lo, hi))
            part_ops.append(list(cur_ops))
            ops_s = ",".join(f"{k[0]}{li}" for k, li in cur_ops)
            print(
                f"[lfm25.pack_wh] weight_page={cur_page} "
                f"layers=[{lo},{hi}) atoms=[{ops_s}] "
                f"{len(sealed) / (1 << 20):.1f} MiB "
                f"(fill≤{fill_limit >> 20} hard≤{page_limit >> 20} MiB)",
                flush=True,
            )
        elif not as_body:
            print(
                f"[lfm25.pack_wh] weight_page={cur_page} lm_only "
                f"{len(sealed) / (1 << 20):.1f} MiB",
                flush=True,
            )
        cur = bytearray()
        cur_ops = []
        cur_page += 1

    print(
        f"[lfm25.pack_wh] capacity-fill fill_limit={fill_limit >> 20} MiB "
        f"hard_limit={page_limit >> 20} MiB atom=mixer|ffn "
        f"(peak1: one page mapped; prefill/decode share these pages)",
        flush=True,
    )

    for li in layer_list:
        items = _pack_one_layer(
            st,
            cfg,
            li,
            encodings=encodings,
            device_rank=device_rank,
            device_world=device_world,
        )
        for kind, atom_items in _split_layer_atoms(items):
            need = _atom_nbytes(atom_items)
            if cur and len(cur) + need > fill_limit:
                flush_page()
            if need > fill_limit:
                # Atom larger than soft fill but ≤ hard: own page (still one op).
                if need > page_limit:
                    raise RuntimeError(
                        f"layer {li} atom {kind} needs "
                        f"~{need / (1 << 20):.1f} MiB > PAGE_LIMIT "
                        f"{page_limit / (1 << 20):.0f} MiB "
                        f"(operator weights must fit one page)"
                    )
            for key, data in atom_items.items():
                o = _append(cur, data)
                maps[li][key] = (cur_page, o, len(data))
            cur_ops.append((kind, li))
            # If this atom alone pushed past fill (oversized atom path), seal.
            if len(cur) > fill_limit:
                flush_page()

    # lm_head (= embedding_norm + tied vocab projection). Prefer co-locate on
    # the **last open body page** to drop one ring child / Launch. Fall back to
    # a dedicated page only when it does not fit the fill budget.
    lm_blob_raw, lm_meta = pack_lm_i8(
        st, cfg, device_rank=device_rank, device_world=device_world
    )
    g = st.bf16("model.embedding_norm.weight").astype(np.float16)
    g_bytes = g.tobytes()
    # Size estimate: gamma + align slack + lm blob (matches append order below).
    lm_need = len(g_bytes) + 128 + WEIGHT_PAGE_ALIGN + len(lm_blob_raw) + 128

    colocated = False
    if cur and (len(cur) + lm_need) <= fill_limit:
        colocated = True
        lm_page = cur_page
    else:
        if cur:
            flush_page()
        lm_page = cur_page  # new empty page (or after flush)

    en_off = _append(cur, g_bytes)
    lm_off = _append(cur, lm_blob_raw, align=WEIGHT_PAGE_ALIGN)
    lm_meta["page"] = lm_page
    lm_meta["codes_off"] = lm_off + int(lm_meta["codes_off"])
    lm_meta["nsum_off"] = lm_off + int(lm_meta["nsum_off"])
    lm_meta["scale_off"] = lm_off + int(lm_meta["scale_off"])
    lm_meta["embedding_norm_page"] = lm_page
    lm_meta["embedding_norm_off"] = en_off
    lm_meta["colocated_with_body"] = bool(colocated)

    if colocated:
        # Seal body atoms + lm_head as the last body page (one ring child).
        flush_page(as_body=True)
        print(
            f"[lfm25.pack_wh] lm_head COLLOCATED on weight_page={lm_page} "
            f"(+{lm_need / (1 << 20):.1f} MiB est) "
            f"vocab_local={lm_meta['vocab']} base={lm_meta['vocab_base']} "
            f"world={device_world} body_pages={len(part_ops)} "
            f"pages_total={len(pages)}",
            flush=True,
        )
    else:
        flush_page(as_body=False)
        print(
            f"[lfm25.pack_wh] lm_page={lm_page} dedicated "
            f"{len(pages[lm_page]) / (1 << 20):.1f} MiB "
            f"vocab_local={lm_meta['vocab']} vocab_full={lm_meta['vocab_full']} "
            f"base={lm_meta['vocab_base']} world={device_world} "
            f"body_pages={len(part_ops)} pages_total={len(pages)}",
            flush=True,
        )
    return pages, maps, lm_meta, part_ranges, part_ops


def pack_dense_slice(
    st: SafeTensors, cfg: Lfm25Config, layers: list[int]
) -> tuple[bytes, list[dict[str, tuple[int, int, int]]], dict[str, int]]:
    """Legacy single-page pack (layers + lm). Prefer :func:`pack_model_pages`."""
    pages, maps, lm_meta, _, _ = pack_model_pages(st, cfg, layers)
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
    "ATOM_MIXER",
    "ATOM_FFN",
    "WEIGHT_PAGE_BYTES",
    "WEIGHT_PAGE_ALIGN",
    "dequant_u8_row",
    "dequant_pcq_row",
    "quant_u8_planar_zp128",
]
