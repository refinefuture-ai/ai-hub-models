#!/usr/bin/env python3
# Copyright 2026 REFFT authors.
"""Bisect L0 Q pre-rope vs post-rope on device without full HF load.

Dumps ``REFFT_GLM_LAYER_DUMP=q_prerope`` and ``=q`` via L2 generate halt,
then:
  1) device post-rope vs host-numpy RoPE(device pre-rope)  → isolates RoPE
  2) optional: host W4+AH Q (layer0 only) vs device pre-rope → isolates QKV

Usage (repo root, conda torch):
  PYTHONPATH=refft/native/hexagon/python/src:refft/native/hexagon/python \\
    python3 refft/native/hexagon/python/models/glm46v/scripts/bisect_q_rope_dump.py
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np

# Ensure model package imports.
_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../../.."))
_PY = os.path.join(_REPO, "refft/native/hexagon/python")
sys.path[:0] = [os.path.join(_PY, "src"), _PY]

from refft.client.device import Device  # noqa: E402

from glm46v.modeling import (  # noqa: E402
    Glm46vConfig,
    SafeTensorsRepo,
    align_prefill_m,
    create_model,
    embed_ids,
    fill_rope_table,
    pcq_weight_to_i4,
)

DEVICE = os.environ.get("REFFT_GLM46V_HOST", "10.10.0.213")
PORT = int(os.environ.get("REFFT_GLM46V_PORT", "5599"))
QUANT = os.environ.get(
    "QUANT_DIR", "/workspace/research/tmp/GLM-4.6V-Flash-W4DA16-PERF"
)
FP_REPO = os.environ.get("FP_REPO", QUANT)
# Chat-template "Who are you?" token ids (C_real=10) — no tokenizer needed.
DEFAULT_IDS = [
    151331,
    151333,
    151336,
    198,
    15179,
    525,
    498,
    30,
    151337,
    198,
]


def _f16u_to_f32(bits: np.ndarray) -> np.ndarray:
    return bits.view(np.float16).astype(np.float32)


def _cos_rows(a: np.ndarray, b: np.ndarray) -> list[float]:
    out = []
    for i in range(min(a.shape[0], b.shape[0])):
        x, y = a[i].astype(np.float64), b[i].astype(np.float64)
        nx, ny = np.linalg.norm(x), np.linalg.norm(y)
        if nx < 1e-12 or ny < 1e-12:
            out.append(float("nan"))
        else:
            out.append(float(np.dot(x, y) / (nx * ny)))
    return out


def rope_interleaved_numpy(
    q: np.ndarray, table_f16u: np.ndarray, *, heads: int, hd: int, rd: int
) -> np.ndarray:
    """Match DSP pair formula: table = cos_i[rd]||sin_i[rd] (pair-dup)."""
    c, width = q.shape
    assert width == heads * hd
    tab = _f16u_to_f32(table_f16u.reshape(c, hd))
    y = q.copy()
    n_pairs = rd // 2
    for t in range(c):
        cos_row = tab[t, :rd]
        sin_row = tab[t, rd : 2 * rd]
        for h in range(heads):
            base = h * hd
            x = y[t, base : base + hd]
            for p in range(n_pairs):
                x0, x1 = float(x[2 * p]), float(x[2 * p + 1])
                cf, sf = float(cos_row[2 * p]), float(sin_row[2 * p])
                x[2 * p] = x0 * cf - x1 * sf
                x[2 * p + 1] = x1 * cf + x0 * sf
            y[t, base : base + hd] = x
    return y


def rmsnorm_numpy(x: np.ndarray, gamma: np.ndarray, eps: float) -> np.ndarray:
    # x [C,H] f32, gamma [H]
    var = np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True)
    inv = 1.0 / np.sqrt(var + eps)
    return (x.astype(np.float64) * inv * gamma.astype(np.float64)).astype(np.float32)


def quant_u8_ah_numpy(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-row absmax u8 (zp=128) matching typical AH quant."""
    amax = np.maximum(np.max(np.abs(x), axis=1), 1e-8).astype(np.float32)
    scale = amax / 127.0
    q = np.clip(np.rint(x / scale[:, None]) + 128, 0, 255).astype(np.uint8)
    return q, scale


def host_q_prerope(
    pkg: SafeTensorsRepo, cfg: Glm46vConfig, ids: list[int], c_prog: int
) -> np.ndarray:
    """W4 weight-only + per-row AH act quant → Q after bias (no RoPE)."""
    resid = embed_ids(pkg, cfg, ids)  # f16 bits [T,H]
    resid_f = _f16u_to_f32(resid)
    if c_prog > resid_f.shape[0]:
        pad_id = int(cfg.pad_token_id)
        pad = embed_ids(pkg, cfg, [pad_id] * (c_prog - resid_f.shape[0]))
        resid_f = np.concatenate([resid_f, _f16u_to_f32(pad)], axis=0)
    # input_layernorm
    g = pkg.f32("model.language_model.layers.0.input_layernorm.weight")
    if g.shape[0] < cfg.hidden_pad:
        g = np.pad(g, (0, cfg.hidden_pad - g.shape[0]))
    g = g[: cfg.hidden_pad]
    normed = rmsnorm_numpy(resid_f, g, cfg.rms_eps)
    # Only first hidden dims participate if pad zeros on gamma/resid.
    act_u8, act_sc = quant_u8_ah_numpy(normed[:, : cfg.hidden])
    # Q weight
    codes, wsc = pcq_weight_to_i4(
        pkg,
        "model.language_model.layers.0.self_attn.q_proj.weight",
        n_pad=cfg.q_width_pad,
        k_pad=cfg.hidden_pad,
    )
    # crop to real K
    k = cfg.hidden
    w = codes[:, :k].astype(np.float32) * wsc[:, None]
    # y = (act-128)*scale @ W.T  → act is [C,K], W is [N,K]
    a = (act_u8[:, :k].astype(np.float32) - 128.0) * act_sc[:, None]
    q = a @ w[: cfg.q_width, :k].T  # [C, N]
    # bias
    bias = pkg.f32("model.language_model.layers.0.self_attn.q_proj.bias")
    if bias.shape[0] < cfg.q_width_pad:
        bias = np.pad(bias, (0, cfg.q_width_pad - bias.shape[0]))
    q = q + bias[: cfg.q_width]
    if cfg.q_width_pad > cfg.q_width:
        q = np.pad(q, ((0, 0), (0, cfg.q_width_pad - cfg.q_width)))
    return q.astype(np.float32)


def dump_device(layer_dump: str, ids: list[int], layers: int = 2) -> np.ndarray:
    os.environ["REFFT_GLM_LAYER_DUMP"] = layer_dump
    os.environ.setdefault("REFFT_GLM_ROTARY_DIM", "64")
    os.environ.setdefault("REFFT_SDPA_PATH", "fused_fp16")
    os.environ.setdefault("REFFT_VISA_LINEAR_DEEPK", "1")
    os.environ.setdefault("REFFT_REMOTE_HOST", "root@10.10.0.213")
    os.environ.setdefault("REFFT_SSH_PASSWORD", "oelinux123")
    print(f"[dump] LAYER_DUMP={layer_dump} layers={layers}", flush=True)
    dev = Device(DEVICE, PORT)
    m = create_model(
        dev,
        repo=FP_REPO,
        quant_dir=QUANT,
        layers=layers,
        max_prompt=64,
        max_new=2,
        force_repack=False,
    )
    t0 = time.time()
    try:
        _ = m.generate(ids, max_new_tokens=1)
    except Exception as e:
        print(
            f"[dump] generate raised (ok if halt): {type(e).__name__}: {e}", flush=True
        )
    # Read IO[0] at pf_in — size C_prog * qw * 2
    c_real = len(ids)
    c_prog = align_prefill_m(c_real)
    qw = m.cfg.q_width_pad
    nbytes = c_prog * qw * 2
    # After bind, layout may be chunk layout
    lay = getattr(m, "_pf_chunk_layout", None) or m.layout
    pf_in = lay.pf_in
    raw = m.sess.page_read(m.io_id, pf_in, nbytes)
    print(
        f"[dump] page_read io off={pf_in} n={nbytes} ({time.time() - t0:.1f}s)",
        flush=True,
    )
    bits = np.frombuffer(raw, dtype=np.uint16).reshape(c_prog, qw)
    try:
        m.close()
    except Exception:
        pass
    return _f16u_to_f32(bits)


def main() -> int:
    ids = [
        int(x)
        for x in os.environ.get("PROMPT_IDS", ",".join(map(str, DEFAULT_IDS))).split(
            ","
        )
        if x
    ]
    c_real = len(ids)
    c_prog = align_prefill_m(c_real)
    cfg = Glm46vConfig()
    # Override from quant config if present
    print(f"[bisect] ids={ids} C_real={c_real} C_prog={c_prog}", flush=True)

    # --- Device dumps (two quick L2 runs; bins should already be cached) ---
    q_pre = dump_device("q_prerope", ids, layers=2)
    q_post = dump_device("q", ids, layers=2)

    # --- Host RoPE applied to device pre-rope ---
    table = fill_rope_table(
        c_prog, cfg.head_dim_pad, cfg.rope_theta, logical_head_dim=cfg.rotary_dim
    )
    q_post_from_pre = rope_interleaved_numpy(
        q_pre, table, heads=cfg.heads, hd=cfg.head_dim_pad, rd=cfg.rotary_dim
    )

    print("\n=== Device post-rope vs host-RoPE(device pre-rope) ===", flush=True)
    cos = _cos_rows(q_post[:c_real], q_post_from_pre[:c_real])
    for i, c in enumerate(cos):
        d = float(np.max(np.abs(q_post[i] - q_post_from_pre[i])))
        print(f"  tok{i}: cos={c:.6f} max_abs={d:.5f}", flush=True)

    # --- Host W4 Q pre-rope vs device pre-rope (light; no full model) ---
    print("\n=== Device pre-rope vs host W4+AH Q (layer0) ===", flush=True)
    pkg = SafeTensorsRepo(QUANT)
    try:
        hq = host_q_prerope(pkg, cfg, ids, c_prog)
        cos2 = _cos_rows(q_pre[:c_real], hq[:c_real])
        for i, c in enumerate(cos2):
            d = float(np.max(np.abs(q_pre[i] - hq[i])))
            print(
                f"  tok{i}: cos={c:.6f} max_abs={d:.5f} "
                f"dev_std={q_pre[i].std():.4f} host_std={hq[i].std():.4f}",
                flush=True,
            )
    except Exception as e:
        print(f"[host_q] skipped: {type(e).__name__}: {e}", flush=True)

    # Save for follow-up
    np.savez(
        "/tmp/glm46v_q_bisect.npz",
        q_pre=q_pre,
        q_post=q_post,
        q_post_from_pre=q_post_from_pre,
        ids=np.array(ids, dtype=np.int64),
    )
    print("\n[bisect] saved /tmp/glm46v_q_bisect.npz", flush=True)
    return 0


if __name__ == "__main__":
    # Clear dump env for create_model weight path cleanliness between runs
    sys.exit(main())
