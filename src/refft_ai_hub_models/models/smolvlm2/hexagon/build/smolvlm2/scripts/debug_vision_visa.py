#!/usr/bin/env python3
# Copyright 2026 REFFT authors.
"""Debug / optimize SmolVLM ViT VISA programs on the Python side.

Levels
------
* **host** — numpy ViT reference (dense f32) + build optimal Tile IR program
  structure (counts, FLAG_NON_CAUSAL flash, LN/GELU). No DSP.
* **layer** — host numpy one-layer residual vs dequant-aware WH-I4 host sim
  (structure for numeric A/B before device).
* **device** — optional register+run on visa_server (requires rebuild with
  LAYER_NORM / GELU / NON_CAUSAL).

Example::

  PYTHONPATH=refft/native/hexagon/python/src:refft/native/hexagon/python \\
    python3 -m smolvlm2.scripts.debug_vision_visa --level host \\
      --tokens 64 --layers 1

  # production geometry structure
  python3 -m smolvlm2.scripts.debug_vision_visa --level host \\
      --tokens 1024 --layers 12
"""

from __future__ import annotations

import argparse
import math
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
_PY = _HERE.parent.parent.parent
_SRC = _PY / "src"
for p in (str(_SRC), str(_PY)):
    if p not in sys.path:
        sys.path.insert(0, p)

from smolvlm2.ops.gelu import emit_gelu_f16  # noqa: E402
from smolvlm2.ops.layernorm import emit_layernorm  # noqa: E402
from smolvlm2.vision_encoder import (  # noqa: E402
    gelu,
    layer_norm,
    multi_head_attention,
)
from smolvlm2.vision_program import (  # noqa: E402
    VisionIoLayout,
    VisionLayerWeights,
    VisionProgramConfig,
    VisionWeightSlot,
    build_vision_encoder_program,
    build_vision_layer_program,
    estimate_chunk_peak_bytes,
    pack_vision_layer_weights,
    program_stats,
    resolve_vision_sdpa_path,
)
from refft.visa import (  # noqa: E402
    FLAG_NON_CAUSAL,
    HEADER_BYTES,
    INSTR_BYTES,
    Opcode,
    VMapOp,
)

# ---------------------------------------------------------------------------
# Host dense reference (one layer)
# ---------------------------------------------------------------------------


def host_layer(
    x: np.ndarray, ly: dict[str, np.ndarray], n_heads: int, eps: float = 1e-5
) -> np.ndarray:
    """Dense f32 ViT block — matches HostVisionEncoder encode loop body."""
    h1 = layer_norm(x, ly["ln1_w"], ly["ln1_b"], eps=eps)
    a = multi_head_attention(
        h1,
        ly["q_w"],
        ly["q_b"],
        ly["k_w"],
        ly["k_b"],
        ly["v_w"],
        ly["v_b"],
        ly["o_w"],
        ly["o_b"],
        n_heads,
    )
    x = x + a
    h2 = layer_norm(x, ly["ln2_w"], ly["ln2_b"], eps=eps)
    x = x + (gelu(h2 @ ly["fc1_w"].T + ly["fc1_b"]) @ ly["fc2_w"].T + ly["fc2_b"])
    return x


def synth_layer(hidden: int, intermediate: int, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)

    def w(n, k):
        return rng.standard_normal((n, k), dtype=np.float32) * 0.02

    def b(n):
        return rng.standard_normal(n, dtype=np.float32) * 0.01

    return {
        "ln1_w": np.ones(hidden, dtype=np.float32),
        "ln1_b": np.zeros(hidden, dtype=np.float32),
        "ln2_w": np.ones(hidden, dtype=np.float32),
        "ln2_b": np.zeros(hidden, dtype=np.float32),
        "q_w": w(hidden, hidden),
        "q_b": b(hidden),
        "k_w": w(hidden, hidden),
        "k_b": b(hidden),
        "v_w": w(hidden, hidden),
        "v_b": b(hidden),
        "o_w": w(hidden, hidden),
        "o_b": b(hidden),
        "fc1_w": w(intermediate, hidden),
        "fc1_b": b(intermediate),
        "fc2_w": w(hidden, intermediate),
        "fc2_b": b(hidden),
    }


def dummy_layer_weights(
    cfg: VisionProgramConfig, layer_idx: int = 0, io_base: int = 0
) -> tuple[VisionLayerWeights, int]:
    """Synthetic page layout: sequential WH-I4 offsets + IO affine/bias plane.

    Offsets are structural only (zero-filled pages on device until packed).
    """
    H, I = cfg.hidden, cfg.intermediate

    # Approximate pure strip sizes: n_tiles * k_tiles * 512 + sideband
    def pure(n, k):
        return (n // 32) * (k // 32) * 512 + n * 8

    page = 0
    off = 0
    slots = {}
    io = io_base
    # LN affines first in IO
    ln1_io, ln2_io = io, io + H * 4
    io = ln2_io + H * 4

    for name, n, k in (
        ("q", H, H),
        ("k", H, H),
        ("v", H, H),
        ("o", H, H),
        ("fc1", I, H),
        ("fc2", H, I),
    ):
        bias_io = io
        io += n * 2
        slots[name] = VisionWeightSlot(
            page=page, offset=off, n=n, k=k, bias_io_offset=bias_io
        )
        off += pure(n, k)
        # 64-byte align
        off = (off + 63) & ~63

    lw = VisionLayerWeights(
        ln1_affine_io=ln1_io,
        ln2_affine_io=ln2_io,
        q=slots["q"],
        k=slots["k"],
        v=slots["v"],
        o=slots["o"],
        fc1=slots["fc1"],
        fc2=slots["fc2"],
    )
    return lw, io


def score_optimal(stats: dict[str, Any], cfg: VisionProgramConfig) -> list[str]:
    """Checklist for production-shaped vision program (chunked)."""
    notes: list[str] = []
    ops_c = stats["ops"]
    chunk = cfg.resolved_chunk()
    n_chunks = math.ceil(cfg.tokens / chunk)
    expect_sdpa = n_chunks * cfg.layers

    # Prefer flash for large T; one flash op per (layer, query-chunk)
    n_flash = stats["has_flash"]
    n_fused = stats["has_sdpa_fp16"]
    if n_flash > 0:
        ok = "OK" if n_flash == expect_sdpa else "WARN"
        notes.append(
            f"{ok} flash SDPA x{n_flash} (expect {expect_sdpa} = "
            f"L{cfg.layers}×chunks{n_chunks}, C={chunk}, T={cfg.tokens})"
        )
    elif n_fused > 0:
        notes.append(f"WARN fused_fp16 x{n_fused} — prefer flash for T={cfg.tokens}")
    else:
        notes.append("FAIL no fused SDPA opcode")

    ln = stats["has_layer_norm"]
    # ln1+ln2 per (layer,chunk) + post per chunk
    expect_ln = cfg.layers * 2 * n_chunks + n_chunks
    if ln >= cfg.layers * 2 * n_chunks:
        notes.append(f"OK LAYER_NORM x{ln} (expect ~{expect_ln} chunked)")
    else:
        notes.append(f"WARN LAYER_NORM x{ln} < 2*L*chunks={cfg.layers * 2 * n_chunks}")

    notes.append(f"info VMAP x{ops_c.get('VMAP', 0)} (GELU convert + …)")
    notes.append(f"info MMA x{stats['has_mma']} DMA_ASYNC x{stats.get('dma_async', 0)}")
    notes.append(f"info program {stats['bytes']} B / {stats['instrs']} instrs")
    return notes


def run_host_structure(cfg: VisionProgramConfig) -> int:
    chunk = cfg.resolved_chunk()
    peak = estimate_chunk_peak_bytes(chunk, cfg.tokens, cfg.hidden, cfg.intermediate)
    print(
        f"[vision] cfg T={cfg.tokens} H={cfg.hidden} heads={cfg.heads} "
        f"I={cfg.intermediate} L={cfg.layers} sdpa={cfg.sdpa_path}"
    )
    print(
        f"[vision] chunk_tokens={chunk} peak_est={peak / 1024:.0f} KiB "
        f"scratch={cfg.scratch_bytes / 1024:.0f} KiB "
        f"n_chunks={math.ceil(cfg.tokens / chunk)}"
    )
    assert int(FLAG_NON_CAUSAL) == 0x4000
    assert int(Opcode.LAYER_NORM) == 0x0714
    assert int(VMapOp.GELU) == 12

    # --- micro: LN + GELU only ---
    from refft.visa import CAP_HVX, DType, ProgramBuilder

    b = ProgramBuilder(1 << 20)
    b.require_caps(CAP_HVX)
    x = b.frame.alloc(DType.F16, cfg.hidden, name="x")
    aff = b.frame.alloc(DType.F16, cfg.hidden * 2, name="aff")
    y = b.frame.alloc(DType.F16, cfg.hidden, name="y")
    emit_layernorm(b, y, x, aff, 1, cfg.hidden, cfg.ln_eps)
    emit_gelu_f16(b, y, y, cfg.hidden)
    b.halt()
    micro = b.finish()
    print(f"[micro LN+GELU] {program_stats(micro)}")

    # --- one layer program (chunked) ---
    io = VisionIoLayout.plan(cfg.tokens, cfg.hidden)
    lw, _ = dummy_layer_weights(cfg, io_base=io.meta)
    t0 = time.time()
    layer_img = build_vision_layer_program(cfg, lw, io=io)
    t_layer = time.time() - t0
    st_layer = program_stats(layer_img)
    print(f"[layer program] build={t_layer * 1e3:.1f}ms {st_layer}")
    for n in score_optimal(
        st_layer,
        VisionProgramConfig(
            tokens=cfg.tokens,
            hidden=cfg.hidden,
            heads=cfg.heads,
            intermediate=cfg.intermediate,
            layers=1,
            sdpa_path=cfg.sdpa_path,
            chunk_tokens=cfg.chunk_tokens,
            scratch_bytes=cfg.scratch_bytes,
        ),
    ):
        print(f"  {n}")

    # Non-causal flag present on SDPA instrs; count == n_chunks for flash
    n_noncausal = 0
    n_sdpa = 0
    n_instr = (len(layer_img) - HEADER_BYTES) // INSTR_BYTES
    for i in range(n_instr):
        off = HEADER_BYTES + i * INSTR_BYTES
        op, imm_op, flags = struct.unpack_from("<HHH", layer_img, off)
        if op in (int(Opcode.SDPA_FLASH_FP16), int(Opcode.SDPA_FP16)):
            n_sdpa += 1
            if flags & int(FLAG_NON_CAUSAL):
                n_noncausal += 1
    n_chunks = math.ceil(cfg.tokens / chunk)
    print(
        f"[layer] SDPA ops={n_sdpa} non_causal_flag={n_noncausal} "
        f"expect_chunks={n_chunks}"
    )
    if n_sdpa and n_noncausal != n_sdpa:
        print("FAIL: vision SDPA must set FLAG_NON_CAUSAL")
        return 1
    if n_sdpa != n_chunks:
        print(f"FAIL: SDPA count {n_sdpa} != n_chunks {n_chunks}")
        return 1

    # --- full encoder structure ---
    lws = []
    io_cursor = io.meta
    for i in range(cfg.layers):
        lw_i, io_cursor = dummy_layer_weights(cfg, i, io_base=io_cursor)
        lws.append(lw_i)
    post_io = io_cursor
    t0 = time.time()
    enc_img = build_vision_encoder_program(cfg, lws, post_ln_affine_io=post_io, io=io)
    t_enc = time.time() - t0
    st_enc = program_stats(enc_img)
    print(f"[encoder program] build={t_enc * 1e3:.1f}ms {st_enc}")
    for n in score_optimal(st_enc, cfg):
        print(f"  {n}")

    # Host dense numeric smoke (tiny T)
    T_small = min(8, cfg.tokens)
    H = cfg.hidden
    ly = synth_layer(H, cfg.intermediate, seed=7)
    x = np.random.default_rng(3).standard_normal((T_small, H), dtype=np.float32) * 0.5
    y = host_layer(x, ly, cfg.heads, eps=cfg.ln_eps)
    print(
        f"[host dense layer] T={T_small} y_mean={float(y.mean()):.5f} "
        f"y_std={float(y.std()):.5f}"
    )

    # Pack weights for one real layer (size report)
    packed = pack_vision_layer_weights(ly, cfg)
    total = sum(len(packed[k]["wh_i4"]) for k in ("q", "k", "v", "o", "fc1", "fc2"))
    print(f"[pack WH-I4 one layer] pure+side={total} B ln1={len(packed['ln1'])}B")

    print("HOST_OK")
    return 0


def run_layer_numeric(cfg: VisionProgramConfig) -> int:
    """Compare host dense residual vs host WH-I4 dequant linear (approx)."""
    from smolvlm2.modeling_smolvlm import quant_i4_per_channel

    H, I, nh = cfg.hidden, cfg.intermediate, cfg.heads
    T = min(cfg.tokens, 16)
    ly = synth_layer(H, I, seed=11)
    x = np.random.default_rng(5).standard_normal((T, H), dtype=np.float32) * 0.3
    y_ref = host_layer(x, ly, nh, eps=cfg.ln_eps)

    def deq_linear(xin, w, b):
        codes, sc = quant_i4_per_channel(w)
        w_hat = codes.astype(np.float32) * sc[:, None]
        return xin @ w_hat.T + b

    def layer_q(x0):
        h1 = layer_norm(x0, ly["ln1_w"], ly["ln1_b"], eps=cfg.ln_eps)
        q = deq_linear(h1, ly["q_w"], ly["q_b"])
        k = deq_linear(h1, ly["k_w"], ly["k_b"])
        v = deq_linear(h1, ly["v_w"], ly["v_b"])
        # reuse multi_head_attention with fake identity-scale weights via
        # precomputed qkv: reshape path
        t, h = h1.shape
        hd = h // nh
        qq = q.reshape(t, nh, hd).transpose(1, 0, 2)
        kk = k.reshape(t, nh, hd).transpose(1, 0, 2)
        vv = v.reshape(t, nh, hd).transpose(1, 0, 2)
        scale = 1.0 / math.sqrt(hd)
        att = np.matmul(qq, kk.transpose(0, 2, 1)) * scale
        att = att - att.max(axis=-1, keepdims=True)
        att = np.exp(att)
        att = att / att.sum(axis=-1, keepdims=True)
        y = np.matmul(att, vv).transpose(1, 0, 2).reshape(t, h)
        o = deq_linear(y, ly["o_w"], ly["o_b"])
        x1 = x0 + o
        h2 = layer_norm(x1, ly["ln2_w"], ly["ln2_b"], eps=cfg.ln_eps)
        h = gelu(deq_linear(h2, ly["fc1_w"], ly["fc1_b"]))
        return x1 + deq_linear(h, ly["fc2_w"], ly["fc2_b"])

    y_q = layer_q(x)
    err = float(np.max(np.abs(y_ref - y_q)))
    cos = float(
        np.dot(y_ref.ravel(), y_q.ravel())
        / (np.linalg.norm(y_ref) * np.linalg.norm(y_q) + 1e-12)
    )
    print(
        f"[layer numeric] T={T} max_err={err:.5f} cos={cos:.6f} "
        f"(WH-I4 dequant vs dense — expect small drift)"
    )
    if cos < 0.95:
        print("WARN: cos < 0.95 — check quant / synth scales")
        return 1
    print("LAYER_OK")
    return 0


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--level", default="host", choices=("host", "layer", "all", "device")
    )
    ap.add_argument(
        "--tokens",
        type=int,
        default=64,
        help="patch tokens (prod=1024; use 64 for fast structure)",
    )
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--hidden", type=int, default=768)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--intermediate", type=int, default=3072)
    ap.add_argument(
        "--sdpa",
        default=None,
        help="flash_hmx|fused_fp16 (default env/production flash)",
    )
    ap.add_argument(
        "--chunk",
        type=int,
        default=0,
        help="token chunk (0=auto; env REFFT_VISION_CHUNK)",
    )
    args = ap.parse_args(argv)

    path = args.sdpa or resolve_vision_sdpa_path()
    cfg = VisionProgramConfig(
        tokens=args.tokens,
        hidden=args.hidden,
        heads=args.heads,
        intermediate=args.intermediate,
        layers=args.layers,
        sdpa_path=path,
        chunk_tokens=args.chunk,
    )
    rc = 0
    if args.level in ("host", "all"):
        rc |= run_host_structure(cfg)
    if args.level in ("layer", "all"):
        rc |= run_layer_numeric(cfg)
    if args.level == "device":
        print(
            "device full ViT e2e: rebuild HTP with NON_CAUSAL/LN/GELU, "
            "then extend this harness with ResourceSession (see "
            "test_visa_numeric). Structure path is --level host."
        )
        rc |= run_host_structure(cfg)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
