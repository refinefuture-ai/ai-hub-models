#!/usr/bin/env python3
# Copyright 2026 REFFT authors.
"""Offline gate: DSP workspace half-split layout == HF interleaved RoPE.

Also checks ProgramBuilder dual-channel packing:
  imm0 = head_dim | (rotary_dim << 16), imm2 = rotary_dim.

Run:
  PYTHONPATH=refft/native/hexagon/python/src:refft/native/hexagon/python \\
    python3 refft/native/hexagon/python/models/glm46v/scripts/test_rope_interleaved_layout.py
"""

from __future__ import annotations

import sys

import numpy as np


def _f16_round(x: np.ndarray) -> np.ndarray:
    return x.astype(np.float16).astype(np.float32)


def hf_interleaved(
    x: np.ndarray, cos_pair: np.ndarray, sin_pair: np.ndarray, rd: int
) -> np.ndarray:
    y = x.copy()
    for i in range(rd // 2):
        c, s = float(cos_pair[2 * i]), float(sin_pair[2 * i])
        a, b = float(x[2 * i]), float(x[2 * i + 1])
        y[2 * i] = a * c - b * s
        y[2 * i + 1] = b * c + a * s
    return y


def dsp_workspace_layout(
    x: np.ndarray,
    cos_pair: np.ndarray,
    sin_pair: np.ndarray,
    rd: int,
    hd: int = 128,
) -> np.ndarray:
    """Mirror rope_fp16.h interleaved branch (safe reinterleave).

    Half-split results land in disjoint slots (cos/sin planes) so writing
    y[2p]/y[2p+1] never clobbers unread lo/hi — the prior in-place bug.
    """
    n_pairs = rd // 2
    yb = np.zeros(hd, np.float32)
    for p in range(n_pairs):
        yb[p] = x[2 * p]
        yb[n_pairs + p] = x[2 * p + 1]
        yb[64 + p] = cos_pair[2 * p]
        yb[96 + p] = sin_pair[2 * p]
    lo = yb[:n_pairs].copy()
    hi = yb[n_pairs : 2 * n_pairs].copy()
    c = yb[64 : 64 + n_pairs].copy()
    s = yb[96 : 96 + n_pairs].copy()
    y_lo = lo * c - hi * s
    y_hi = hi * c + lo * s
    # Disjoint store (matches DSP writing into cos/sin slots).
    yb[64 : 64 + n_pairs] = y_lo
    yb[96 : 96 + n_pairs] = y_hi
    y = np.zeros(hd, np.float32)
    for p in range(n_pairs):
        y[2 * p] = yb[64 + p]
        y[2 * p + 1] = yb[96 + p]
    y[rd:] = x[rd:]
    return y


def dsp_inplace_reint_buggy(
    x: np.ndarray,
    cos_pair: np.ndarray,
    sin_pair: np.ndarray,
    rd: int,
) -> np.ndarray:
    """Former bug: reinterleave into the same buffer as lo/hi results."""
    n_pairs = rd // 2
    yb = np.zeros(128, np.float32)
    for p in range(n_pairs):
        yb[p] = x[2 * p]
        yb[n_pairs + p] = x[2 * p + 1]
    c = np.array([cos_pair[2 * p] for p in range(n_pairs)], np.float32)
    s = np.array([sin_pair[2 * p] for p in range(n_pairs)], np.float32)
    lo = yb[:n_pairs].copy()
    hi = yb[n_pairs : 2 * n_pairs].copy()
    yb[:n_pairs] = lo * c - hi * s
    yb[n_pairs : 2 * n_pairs] = hi * c + lo * s
    for p in range(n_pairs):
        lo_v = yb[p]
        hi_v = yb[n_pairs + p]
        yb[2 * p] = lo_v
        yb[2 * p + 1] = hi_v
    y = x.copy()
    y[:rd] = yb[:rd]
    return y


def test_layout() -> None:
    np.random.seed(0)
    hd, rd = 128, 64
    uniq = np.linspace(0.1, 0.9, rd // 2).astype(np.float32)
    cos_pair = _f16_round(np.repeat(np.cos(uniq), 2))
    sin_pair = _f16_round(np.repeat(np.sin(uniq), 2))
    x = _f16_round(np.random.randn(hd).astype(np.float32))
    y_hf = hf_interleaved(x, cos_pair, sin_pair, rd)
    y_dsp = dsp_workspace_layout(x, cos_pair, sin_pair, rd, hd)
    err = float(np.max(np.abs(y_hf - y_dsp)))
    assert err == 0.0, f"layout err {err}"
    print(f"[ok] workspace vs HF interleaved max_abs={err}")
    y_bug = dsp_inplace_reint_buggy(x, cos_pair, sin_pair, rd)
    bug_err = float(np.max(np.abs(y_hf - y_bug)))
    assert bug_err > 1e-3, f"buggy in-place reint should diverge from HF, got {bug_err}"
    print(f"[ok] in-place reint bug fingerprint max_abs={bug_err:.4f}")


def test_program_pack() -> None:
    from refft.visa.program import ProgramBuilder

    from glm46v.ops.rope import emit_rope

    b = ProgramBuilder(scratch_capacity=8 << 20)
    q = b.frame.alloc_bytes(32 * 32 * 128 * 2, "q")
    r = b.frame.alloc_bytes(32 * 128 * 2, "rope")
    emit_rope(b, q, q, r, 128, 32, 32, rotary_dim=64)
    ins = b._code[0]
    hd = ins.imm0 & 0xFFFF
    rd_hi = ins.imm0 >> 16
    # imm0 must stay pure head_dim; rotary only in imm2 (IQ-9075 hang if high).
    assert hd == 128 and rd_hi == 0 and ins.imm2 == 64, (
        f"imm0={hex(ins.imm0)} imm2={ins.imm2}"
    )
    print(f"[ok] pack imm0={hex(ins.imm0)} imm2={ins.imm2}")


def main() -> int:
    test_layout()
    test_program_pack()
    print("ALL_PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
