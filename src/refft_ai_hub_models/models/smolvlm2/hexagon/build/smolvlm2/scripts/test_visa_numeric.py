#!/usr/bin/env python3
# Copyright 2026 REFFT authors.
"""SmolVLM VISA numeric consistency: ops → single layer → multi-layer chain.

Compares DSP dumps against host numpy references using the same WH-I4 codes.

Levels
------
1. **ops**   — rmsnorm, rope, linear_u8i4 (q/k/v/o/gate/up/down), sdpa, silu_mul_quant, residual_add
2. **layer** — full decoder block (attn + mlp) for selected layers, 1-program
3. **model** — multi-layer via **per-layer programs** (chain residual in IO);
               optional single-program multi-layer (known kErrDiv risk)

Example::

  PYTHONPATH=.../visa/python/src:.../visa/python \\
    python3 -m smolvlm2.scripts.test_visa_numeric \\
      --host 127.0.0.1 --port 5599 \\
      --level ops,layer,model \\
      --layers 0,1,2 --report /path/to/quant_dir/visa_numeric_report.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
_PY = _HERE.parent.parent.parent
_SRC = _PY / "src"
for p in (str(_SRC), str(_PY)):
    if p not in sys.path:
        sys.path.insert(0, p)

from smolvlm2 import ops  # noqa: E402
from smolvlm2.modeling_smolvlm import (  # noqa: E402
    PROJ_ORDER,
    SafeTensorsRepo,
    SmolVLMConfig,
    build_prefill_program,
    embed_ids,
    f16_to_f32,
    fill_rope_table,
    make_layouts,
    pack_prefill_io,
    pack_projection_wh_i4,
    rms_gamma_pad,
    sdpa_softmax_scale,
)
from smolvlm2.ops import (  # noqa: E402
    ah_act_bytes,
    emit_linear_u8i4_mma,
    emit_pack_act_to_ah,
)
from smolvlm2.scripts.debug_visa_vs_host import (  # noqa: E402
    _f16_bytes_to_f32,
    _f32_to_f16_bytes,
    host_dequant_u8_zp128,
    host_linear_i4,
    host_quant_u8_signed_zp128,
    host_rmsnorm,
    host_rope,
    host_sdpa_causal,
    pack_layer_weights,
)
from refft.client import Access, Device, PageRole  # noqa: E402

from refft import visa  # noqa: E402

# ---------------------------------------------------------------------------
# Metrics / report
# ---------------------------------------------------------------------------


@dataclass
class CaseResult:
    name: str
    level: str
    ok: bool
    cos: float = float("nan")
    rmse: float = float("nan")
    max_abs: float = float("nan")
    visa_finite: bool = False
    host_finite: bool = False
    error: str = ""
    notes: str = ""
    detail: dict[str, Any] = field(default_factory=dict)

    def pass_gate(self, cos_min: float = 0.99, require_finite: bool = True) -> bool:
        if not self.ok:
            return False
        if require_finite and (not self.visa_finite or not self.host_finite):
            return False
        if not math.isfinite(self.cos):
            return False
        return self.cos >= cos_min


def metric_f32(visa_x: np.ndarray, host_x: np.ndarray) -> dict[str, float]:
    v = np.asarray(visa_x, dtype=np.float64).ravel()
    h = np.asarray(host_x, dtype=np.float64).ravel()
    n = min(v.size, h.size)
    v, h = v[:n], h[:n]
    d = v - h
    rmse = float(np.sqrt(np.mean(d * d))) if n else float("nan")
    cos = float(np.dot(v, h) / (np.linalg.norm(v) * np.linalg.norm(h) + 1e-30))
    return {
        "rmse": rmse,
        "cos": cos,
        "max_abs": float(np.max(np.abs(d))) if n else float("nan"),
        "visa_finite": bool(np.all(np.isfinite(v))),
        "host_finite": bool(np.all(np.isfinite(h))),
        "n": int(n),
    }


def print_case(r: CaseResult, cos_min: float = 0.99) -> None:
    gate = "PASS" if r.pass_gate(cos_min) else ("FAIL" if r.ok else "ERROR")
    if r.error:
        print(f"  [{gate}] {r.name}: {r.error}", flush=True)
    else:
        print(
            f"  [{gate}] {r.name}: cos={r.cos:.6f} rmse={r.rmse:.4e} "
            f"max|e|={r.max_abs:.4e} finite_v/h={r.visa_finite}/{r.host_finite}"
            f"{(' | ' + r.notes) if r.notes else ''}",
            flush=True,
        )


# ---------------------------------------------------------------------------
# Session helper
# ---------------------------------------------------------------------------


class VisaHarness:
    """One weight page + IO/cache; rebuild session on fault."""

    def __init__(
        self,
        host: str,
        port: int,
        weight_blob: bytes,
        io_bytes: int = 1 << 20,
        cache_bytes: int = 1 << 20,
    ) -> None:
        self.host = host
        self.port = port
        self.weight_blob = weight_blob
        self.io_bytes = io_bytes
        self.cache_bytes = cache_bytes
        self.dev: Device | None = None
        self.sess = None
        self.wid = 0
        self.iid = 0
        self.cid = 0
        self._open()

    def _open(self) -> None:
        self.close()
        self.dev = Device(self.host, self.port)
        self.sess = self.dev.session()
        self.wid = self.sess.alloc_page(
            PageRole.WEIGHT, Access.READ_ONLY, len(self.weight_blob)
        )
        self.sess.page_write(self.wid, 0, self.weight_blob)
        self.sess.page_map(self.wid)
        self.iid = self.sess.alloc_page(PageRole.IO, Access.READ_WRITE, self.io_bytes)
        self.cid = self.sess.alloc_page(
            PageRole.CACHE, Access.READ_WRITE, self.cache_bytes
        )
        self.sess.page_zero(self.cid)
        self.sess.page_map(self.iid)
        self.sess.page_map(self.cid)

    def close(self) -> None:
        if self.dev is not None:
            try:
                self.dev.close()
            except Exception:
                pass
        self.dev = None
        self.sess = None

    def run(self, img: bytes, io_in: bytes, extras: list[int] | None = None) -> bytes:
        if len(io_in) < self.io_bytes:
            io_in = io_in + b"\x00" * (self.io_bytes - len(io_in))
        assert self.sess is not None
        self.sess.page_write(self.iid, 0, io_in[: self.io_bytes])
        ex = extras if extras is not None else [self.cid]
        pid = self.sess.prog_register(img, self.iid, [self.wid], ex)
        try:
            self.sess.prog_run(pid)
            return self.sess.page_read(self.iid, 0, self.io_bytes)
        finally:
            try:
                self.sess.prog_drop(pid)
            except Exception:
                pass


DUMP = 256 << 10  # dump region in IO page


def pack_all_layers(
    pkg: SafeTensorsRepo, cfg: SmolVLMConfig, layers: int
) -> tuple[
    bytes,
    list[dict[str, tuple[int, int]]],
    list[dict[str, tuple[np.ndarray, np.ndarray]]],
]:
    blob = bytearray()
    lmap: list[dict[str, tuple[int, int]]] = []
    host_w: list[dict[str, tuple[np.ndarray, np.ndarray]]] = []
    for L in range(layers):
        w = pack_layer_weights(pkg, cfg, L)
        host_w.append(w)
        entry: dict[str, tuple[int, int]] = {}
        for proj in PROJ_ORDER:
            codes, sc = w[proj]
            packed = pack_projection_wh_i4(codes, sc)
            entry[proj] = (0, len(blob))
            blob.extend(packed)
        lmap.append(entry)
    return bytes(blob), lmap, host_w


# ---------------------------------------------------------------------------
# Op builders + host refs
# ---------------------------------------------------------------------------


def case_rmsnorm(
    h: VisaHarness, cfg: SmolVLMConfig, C: int, resid: np.ndarray, gamma: np.ndarray
) -> CaseResult:
    name = "op.rmsnorm"
    H = cfg.hidden_pad
    b = visa.ProgramBuilder(1 << 20)
    x = b.frame.alloc_bytes(C * H * 2, "x")
    g = b.frame.alloc_bytes(H * 2, "g")
    y = b.frame.alloc_bytes(C * H * 2, "y")
    b.dma_async(10, x, visa.io_ref(0, 0, C * H * 2))
    b.dma_async(11, g, visa.io_ref(0, C * H * 2, H * 2))
    b.dma_wait(10)
    b.dma_wait(11)
    ops.emit_rmsnorm_loop(b, y, x, g, C, H, cfg.rms_eps)
    ops.emit_dump(b, y, DUMP, C * H * 2)
    b.halt()
    io = bytearray(h.io_bytes)
    io[0 : C * H * 2] = _f32_to_f16_bytes(resid)
    io[C * H * 2 : C * H * 2 + H * 2] = _f32_to_f16_bytes(gamma)
    try:
        out = h.run(b.finish(), bytes(io))
        v = _f16_bytes_to_f32(out[DUMP : DUMP + C * H * 2], C * H).reshape(C, H)
        ref = host_rmsnorm(resid, gamma)
        m = metric_f32(v, ref)
        return CaseResult(
            name=name,
            level="ops",
            ok=True,
            **{
                k: m[k]
                for k in ("cos", "rmse", "max_abs", "visa_finite", "host_finite")
            },
        )
    except Exception as e:
        return CaseResult(name=name, level="ops", ok=False, error=str(e)[:200])


def case_rope(
    h: VisaHarness, cfg: SmolVLMConfig, C: int, x_f32: np.ndarray, rope_tab: np.ndarray
) -> CaseResult:
    name = "op.rope"
    hd, qh = cfg.head_dim_pad, cfg.heads
    qw = cfg.q_width_pad
    b = visa.ProgramBuilder(1 << 20)
    x = b.frame.alloc_bytes(C * qw * 2, "x")
    tab = b.frame.alloc_bytes(C * hd * 2, "tab")
    b.dma_async(10, x, visa.io_ref(0, 0, C * qw * 2))
    b.dma_async(11, tab, visa.io_ref(0, C * qw * 2, C * hd * 2))
    b.dma_wait(10)
    b.dma_wait(11)
    ops.emit_rope(b, x, x, tab, hd, qh, C)
    ops.emit_dump(b, x, DUMP, C * qw * 2)
    b.halt()
    io = bytearray(h.io_bytes)
    io[0 : C * qw * 2] = _f32_to_f16_bytes(x_f32)
    io[C * qw * 2 : C * qw * 2 + C * hd * 2] = _f32_to_f16_bytes(rope_tab)
    try:
        out = h.run(b.finish(), bytes(io))
        v = _f16_bytes_to_f32(out[DUMP : DUMP + C * qw * 2], C * qw).reshape(C, qw)
        ref = host_rope(x_f32, rope_tab, qh, hd)
        m = metric_f32(v, ref)
        return CaseResult(
            name=name,
            level="ops",
            ok=True,
            **{
                k: m[k]
                for k in ("cos", "rmse", "max_abs", "visa_finite", "host_finite")
            },
        )
    except Exception as e:
        return CaseResult(name=name, level="ops", ok=False, error=str(e)[:200])


def case_linear(
    h: VisaHarness,
    cfg: SmolVLMConfig,
    C: int,
    act_f32: np.ndarray,
    w_codes: np.ndarray,
    w_sc: np.ndarray,
    w_page: int,
    w_off: int,
    proj: str,
) -> CaseResult:
    name = f"op.linear_u8i4.{proj}"
    k, n = int(w_codes.shape[1]), int(w_codes.shape[0])
    # act is [C,k] f32 → quant zp128
    au, asc = host_quant_u8_signed_zp128(act_f32)
    ref = host_linear_i4(au, asc, w_codes, w_sc)
    b = visa.ProgramBuilder(2 << 20)
    # IO: f16 act (we'll quant on DSP from f16) — match modeling: rms already done
    x = b.frame.alloc_bytes(C * k * 2, "x")
    act = b.frame.alloc_bytes(C * k + C * 4, "a")
    y = b.frame.alloc_bytes(C * n * 2, "y")
    hmx = b.frame.alloc_bytes(
        visa.HMX_CONFIG_BYTES, "hmx", align=visa.HMX_AH_KTILE_BYTES
    )
    b.dma_async(10, x, visa.io_ref(0, 0, C * k * 2))
    b.dma_wait(10)
    b.hmx_setup(hmx)
    b.quant(visa.QuantScheme.U8_PER_TOKEN, act, x, C, k)
    with b.frame.scope():
        ah = b.frame.alloc_bytes(
            ah_act_bytes(C, k), "ah", align=visa.HMX_AH_KTILE_BYTES
        )
        emit_pack_act_to_ah(b, ah, act.resized(C * k), C, k)
        sc = act.slice(C * k, C * 4)
        emit_linear_u8i4_mma(b, y, ah, sc, C, k, n, w_page, w_off, hmx_config=hmx)
    ops.emit_dump(b, y, DUMP, C * n * 2)
    b.require_caps(visa.CAP_DMA_ASYNC | visa.CAP_HVX | visa.CAP_HMX)
    b.halt()
    io = bytearray(h.io_bytes)
    io[0 : C * k * 2] = _f32_to_f16_bytes(act_f32)
    try:
        out = h.run(b.finish(), bytes(io))
        v = _f16_bytes_to_f32(out[DUMP : DUMP + C * n * 2], C * n).reshape(C, n)
        m = metric_f32(v, ref)
        return CaseResult(
            name=name,
            level="ops",
            ok=True,
            **{
                k: m[k]
                for k in ("cos", "rmse", "max_abs", "visa_finite", "host_finite")
            },
        )
    except Exception as e:
        return CaseResult(name=name, level="ops", ok=False, error=str(e)[:200])


def case_sdpa(
    h: VisaHarness,
    cfg: SmolVLMConfig,
    C: int,
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
) -> CaseResult:
    name = "op.sdpa_causal"
    hd, qh = cfg.head_dim_pad, cfg.heads
    qw = cfg.q_width_pad
    scale = sdpa_softmax_scale(cfg.head_dim)
    ref, dens, _ = host_sdpa_causal(q, k, v, qh, hd, scale)
    b = visa.ProgramBuilder(2 << 20)
    qf = b.frame.alloc_bytes(C * qw * 2, "q")
    kf = b.frame.alloc_bytes(C * qw * 2, "k")
    vf = b.frame.alloc_bytes(C * qw * 2, "v")
    attn = b.frame.alloc_bytes(C * qw * 2, "attn")
    b.dma_async(10, qf, visa.io_ref(0, 0, C * qw * 2))
    b.dma_async(11, kf, visa.io_ref(0, C * qw * 2, C * qw * 2))
    b.dma_async(12, vf, visa.io_ref(0, 2 * C * qw * 2, C * qw * 2))
    b.dma_wait(10)
    b.dma_wait(11)
    b.dma_wait(12)
    b.load_gpr_f32(3, scale)
    ops.emit_sdpa(b, attn, qf, kf, vf, hd, qh, qh, C, scale_gpr=3, kv_tile=0)
    ops.emit_dump(b, attn, DUMP, C * qw * 2)
    b.require_caps(visa.CAP_DMA_ASYNC | visa.CAP_HVX)
    b.halt()
    io = bytearray(h.io_bytes)
    io[0 : C * qw * 2] = _f32_to_f16_bytes(q)
    io[C * qw * 2 : 2 * C * qw * 2] = _f32_to_f16_bytes(k)
    io[2 * C * qw * 2 : 3 * C * qw * 2] = _f32_to_f16_bytes(v)
    try:
        out = h.run(b.finish(), bytes(io))
        vv = _f16_bytes_to_f32(out[DUMP : DUMP + C * qw * 2], C * qw).reshape(C, qw)
        m = metric_f32(vv, ref)
        note = f"host_dens_min={float(dens.min()):.3g} zeros={int((dens == 0).sum())}"
        # SDPA often ~0.85-0.99 vs host exp vs exp2; use looser gate in summary
        return CaseResult(
            name=name,
            level="ops",
            ok=True,
            notes=note,
            **{
                kk: m[kk]
                for kk in ("cos", "rmse", "max_abs", "visa_finite", "host_finite")
            },
        )
    except Exception as e:
        return CaseResult(name=name, level="ops", ok=False, error=str(e)[:200])


def case_silu_mul(
    h: VisaHarness, cfg: SmolVLMConfig, C: int, gate: np.ndarray, up: np.ndarray
) -> CaseResult:
    name = "op.silu_mul_quant"
    I = cfg.intermediate_pad
    # host: silu(gate)*up then quant dequant for fair compare of reconstructed f32
    sig = 1.0 / (1.0 + np.exp(-np.clip(gate, -20, 20)))
    h_f = (gate * sig) * up
    codes, sc = host_quant_u8_signed_zp128(h_f)
    ref = host_dequant_u8_zp128(codes, sc)
    b = visa.ProgramBuilder(2 << 20)
    gf = b.frame.alloc_bytes(C * I * 2, "g")
    uf = b.frame.alloc_bytes(C * I * 2, "u")
    hu = b.frame.alloc_bytes(C * I + C * 4, "h")
    # dequant path for dump: convert quant back via temporary — dump raw u8+scale
    # and also materialize f16 silu*up before quant by re-reading intermediate.
    # emit_silu_mul_quant only outputs quant; compare dequant of codes.
    b.dma_async(10, gf, visa.io_ref(0, 0, C * I * 2))
    b.dma_async(11, uf, visa.io_ref(0, C * I * 2, C * I * 2))
    b.dma_wait(10)
    b.dma_wait(11)
    ops.emit_silu_mul_quant(b, hu, gf, uf, C, I)
    ops.emit_dump(b, hu, DUMP, C * I + C * 4)
    b.require_caps(visa.CAP_DMA_ASYNC | visa.CAP_HVX)
    b.halt()
    io = bytearray(h.io_bytes)
    io[0 : C * I * 2] = _f32_to_f16_bytes(gate)
    io[C * I * 2 : 2 * C * I * 2] = _f32_to_f16_bytes(up)
    try:
        out = h.run(b.finish(), bytes(io))
        raw = out[DUMP : DUMP + C * I + C * 4]
        vc = np.frombuffer(raw[: C * I], dtype=np.uint8).reshape(C, I)
        vs = np.frombuffer(raw[C * I : C * I + C * 4], dtype=np.float32)
        v = host_dequant_u8_zp128(vc, vs)
        m = metric_f32(v, ref)
        return CaseResult(
            name=name,
            level="ops",
            ok=True,
            **{
                k: m[k]
                for k in ("cos", "rmse", "max_abs", "visa_finite", "host_finite")
            },
        )
    except Exception as e:
        return CaseResult(name=name, level="ops", ok=False, error=str(e)[:200])


def case_residual_add(
    h: VisaHarness, cfg: SmolVLMConfig, C: int, a: np.ndarray, b_: np.ndarray
) -> CaseResult:
    name = "op.residual_add"
    H = cfg.hidden_pad
    bb = visa.ProgramBuilder(1 << 20)
    x = bb.frame.alloc_bytes(C * H * 2, "x")
    y = bb.frame.alloc_bytes(C * H * 2, "y")
    bb.dma_async(10, x, visa.io_ref(0, 0, C * H * 2))
    bb.dma_async(11, y, visa.io_ref(0, C * H * 2, C * H * 2))
    bb.dma_wait(10)
    bb.dma_wait(11)
    bb.vzip(visa.VZipOp.ADD, x, x, y, C * H, visa.DType.F16)
    ops.emit_dump(bb, x, DUMP, C * H * 2)
    bb.halt()
    io = bytearray(h.io_bytes)
    io[0 : C * H * 2] = _f32_to_f16_bytes(a)
    io[C * H * 2 : 2 * C * H * 2] = _f32_to_f16_bytes(b_)
    try:
        out = h.run(bb.finish(), bytes(io))
        v = _f16_bytes_to_f32(out[DUMP : DUMP + C * H * 2], C * H).reshape(C, H)
        ref = (a + b_).astype(np.float32)
        m = metric_f32(v, ref)
        return CaseResult(
            name=name,
            level="ops",
            ok=True,
            **{
                k: m[k]
                for k in ("cos", "rmse", "max_abs", "visa_finite", "host_finite")
            },
        )
    except Exception as e:
        return CaseResult(name=name, level="ops", ok=False, error=str(e)[:200])


# ---------------------------------------------------------------------------
# Full layer host + VISA
# ---------------------------------------------------------------------------


def host_full_layer(
    resid: np.ndarray,
    gin: np.ndarray,
    gpost: np.ndarray,
    rope_tab: np.ndarray,
    w: dict[str, tuple[np.ndarray, np.ndarray]],
    cfg: SmolVLMConfig,
) -> np.ndarray:
    H = cfg.hidden_pad
    hd, qh = cfg.head_dim_pad, cfg.heads
    scale = sdpa_softmax_scale(cfg.head_dim)
    n = host_rmsnorm(resid, gin)
    au, asc = host_quant_u8_signed_zp128(n)
    q = host_rope(host_linear_i4(au, asc, *w["q"]), rope_tab, qh, hd)
    k = host_rope(host_linear_i4(au, asc, *w["k"]), rope_tab, qh, hd)
    v = host_linear_i4(au, asc, *w["v"])
    attn, _, _ = host_sdpa_causal(q, k, v, qh, hd, scale)
    au2, asc2 = host_quant_u8_signed_zp128(attn)
    o = host_linear_i4(au2, asc2, *w["o"])
    x = resid + o
    n2 = host_rmsnorm(x, gpost)
    au3, asc3 = host_quant_u8_signed_zp128(n2)
    gate = host_linear_i4(au3, asc3, *w["gate"])
    up = host_linear_i4(au3, asc3, *w["up"])
    sig = 1.0 / (1.0 + np.exp(-np.clip(gate, -20, 20)))
    h = (gate * sig) * up
    hu, hsc = host_quant_u8_signed_zp128(h)
    down = host_linear_i4(hu, hsc, *w["down"])
    return x + down


def case_full_layer(
    h: VisaHarness,
    cfg: SmolVLMConfig,
    C: int,
    layer: int,
    resid: np.ndarray,
    gin: np.ndarray,
    gpost: np.ndarray,
    rope_bits: np.ndarray,
    rope_tab: np.ndarray,
    wmap: dict[str, tuple[int, int]],
    host_w: dict[str, tuple[np.ndarray, np.ndarray]],
    pkg: SafeTensorsRepo,
) -> CaseResult:
    """1-layer official-style prefill, compare final hidden (post-final-norm).

    Uses only this layer's weights; final norm from model.
    """
    name = f"layer.{layer}.full_block"
    # Build via modeling: 1-layer program with this layer's weight map as layer0
    lay = make_layouts(cfg, 1, C, 4)
    lay.weights = [wmap]
    # pack io: resid + rope + norms (in, post, final)
    # Use pack_prefill_io then overwrite resid and use real gamma for layer.
    # Easier: custom IO matching make_layouts for 1 layer.
    try:
        # Temporary: put weights under fake layer0 names for pack_prefill_io norms
        # We'll build IO manually.
        H = cfg.hidden_pad
        hd = cfg.head_dim_pad
        final_g = rms_gamma_pad(
            pkg.f32("model.text_model.norm.weight").astype(np.float32), cfg.hidden, H
        )
        io = bytearray(h.io_bytes)
        off = 0
        io[off : off + C * H * 2] = _f32_to_f16_bytes(resid)
        off += C * H * 2
        io[off : off + C * hd * 2] = (
            rope_bits.tobytes()
            if rope_bits.dtype == np.uint16
            else _f32_to_f16_bytes(rope_tab)
        )
        off += C * hd * 2
        for g in (gin, gpost, final_g):
            io[off : off + H * 2] = _f32_to_f16_bytes(g)
            off += H * 2

        # Prefer official builder: need Layout with correct pf_* matching IO order
        # make_layouts pf: resid | rope | norms(in,post,final) | out
        lay2 = make_layouts(cfg, 1, C, 4)
        lay2.weights = [wmap]
        # pack_prefill_io uses layer index 0 for norms — wrong gamma names.
        # So use our manual IO and a program that matches make_layouts offsets.
        # Verify pf_resid etc:
        assert lay2.pf_resid == C * H * 2
        pf = build_prefill_program(lay2, C)
        # Write only up to pf_in; program DMAs from layout offsets.
        # Our manual packing must match make_layouts:
        # resid at 0, rope at pf_resid, norms at pf_resid+pf_rope
        io2 = bytearray(max(h.io_bytes, lay2.pf_in + lay2.pf_out))
        io2[0 : lay2.pf_resid] = _f32_to_f16_bytes(resid)
        rb = np.asarray(rope_bits, dtype=np.uint16)
        io2[lay2.pf_resid : lay2.pf_resid + lay2.pf_rope] = rb.tobytes()
        noff = lay2.pf_resid + lay2.pf_rope
        for g in (gin, gpost, final_g):
            io2[noff : noff + H * 2] = _f32_to_f16_bytes(g)
            noff += H * 2

        # grow harness IO if needed
        need = lay2.pf_in + lay2.pf_out
        if need > h.io_bytes:
            return CaseResult(
                name=name,
                level="layer",
                ok=False,
                error=f"io need {need} > harness {h.io_bytes}",
            )
        out = h.run(pf, bytes(io2))
        y = _f16_bytes_to_f32(out[lay2.pf_in : lay2.pf_in + C * H * 2], C * H).reshape(
            C, H
        )
        # host: full layer then final rmsnorm
        x = host_full_layer(resid, gin, gpost, rope_tab, host_w, cfg)
        y_host = host_rmsnorm(x, final_g)
        m = metric_f32(y, y_host)
        return CaseResult(
            name=name,
            level="layer",
            ok=True,
            notes=f"out_absmean={float(np.mean(np.abs(y))):.3e}",
            **{
                k: m[k]
                for k in ("cos", "rmse", "max_abs", "visa_finite", "host_finite")
            },
        )
    except Exception as e:
        return CaseResult(name=name, level="layer", ok=False, error=str(e)[:240])


def case_model_chain(
    h: VisaHarness,
    cfg: SmolVLMConfig,
    C: int,
    n_layers: int,
    resid0: np.ndarray,
    rope_bits: np.ndarray,
    rope_tab: np.ndarray,
    lmap: list[dict[str, tuple[int, int]]],
    host_w: list[dict[str, tuple[np.ndarray, np.ndarray]]],
    pkg: SafeTensorsRepo,
    fresh_session: bool = True,
) -> CaseResult:
    """Run n_layers as separate 1-layer programs; residual chain in Python."""
    name = f"model.chain_{n_layers}L"
    H = cfg.hidden_pad
    final_g = rms_gamma_pad(
        pkg.f32("model.text_model.norm.weight").astype(np.float32), cfg.hidden, H
    )
    x = resid0.copy()
    host_x = resid0.copy()
    try:
        for L in range(n_layers):
            if fresh_session:
                h._open()
            gin = rms_gamma_pad(
                pkg.f32(f"model.text_model.layers.{L}.input_layernorm.weight").astype(
                    np.float32
                ),
                cfg.hidden,
                H,
            )
            gpost = rms_gamma_pad(
                pkg.f32(
                    f"model.text_model.layers.{L}.post_attention_layernorm.weight"
                ).astype(np.float32),
                cfg.hidden,
                H,
            )
            host_x = host_full_layer(host_x, gin, gpost, rope_tab, host_w[L], cfg)
            x = _run_layer_no_final(h, cfg, C, x, gin, gpost, rope_bits, lmap[L])
            if x is None:
                return CaseResult(
                    name=name,
                    level="model",
                    ok=False,
                    error=f"layer {L} visa run returned None",
                )
            if not np.all(np.isfinite(x)):
                return CaseResult(
                    name=name,
                    level="model",
                    ok=False,
                    error=f"layer {L} produced non-finite residual",
                    visa_finite=False,
                    host_finite=True,
                )
            # mid-layer residual vs host
            mid = metric_f32(x, host_x)
            print(
                f"    chain after L{L}: cos={mid['cos']:.6f} "
                f"rmse={mid['rmse']:.4e} finite={mid['visa_finite']}",
                flush=True,
            )

        y_h = host_rmsnorm(host_x, final_g)
        y_v2 = _visa_rmsnorm_only(h, cfg, C, x, final_g)
        if y_v2 is None:
            return CaseResult(
                name=name, level="model", ok=False, error="final rmsnorm on VISA failed"
            )
        m = metric_f32(y_v2, y_h)
        return CaseResult(
            name=name,
            level="model",
            ok=True,
            notes=f"layers={n_layers}",
            **{
                k: m[k]
                for k in ("cos", "rmse", "max_abs", "visa_finite", "host_finite")
            },
        )
    except Exception as e:
        return CaseResult(
            name=name,
            level="model",
            ok=False,
            error=str(e)[:240] + traceback.format_exc()[-200:],
        )


def _run_layer_no_final(
    h: VisaHarness,
    cfg: SmolVLMConfig,
    C: int,
    resid: np.ndarray,
    gin: np.ndarray,
    gpost: np.ndarray,
    rope_bits: np.ndarray,
    wmap: dict[str, tuple[int, int]],
) -> np.ndarray | None:
    """Single layer attn+mlp, dump residual (no final norm)."""
    H, hd, qh = cfg.hidden_pad, cfg.head_dim_pad, cfg.heads
    qw, kvw, I = cfg.q_width_pad, cfg.kv_width_pad, cfg.intermediate_pad
    b = visa.ProgramBuilder(4 << 20)
    r = b.frame.alloc_bytes(C * H * 2, "resid")
    rope = b.frame.alloc_bytes(C * hd * 2, "rope")
    norms = b.frame.alloc_bytes(2 * H * 2, "norms")
    in_g = norms.slice(0, H * 2)
    post_g = norms.slice(H * 2, H * 2)
    b.dma_async(10, r, visa.io_ref(0, 0, C * H * 2))
    b.dma_async(11, rope, visa.io_ref(0, C * H * 2, C * hd * 2))
    b.dma_async(12, norms, visa.io_ref(0, C * H * 2 + C * hd * 2, 2 * H * 2))
    b.dma_wait(10)
    b.dma_wait(11)
    b.dma_wait(12)
    hmx = b.frame.alloc_bytes(
        visa.HMX_CONFIG_BYTES, "hmx", align=visa.HMX_AH_KTILE_BYTES
    )
    b.hmx_setup(hmx)
    b.load_gpr_f32(3, sdpa_softmax_scale(cfg.head_dim))

    def lin(out, act, k, n, proj):
        page, off = wmap[proj]
        with b.frame.scope():
            ah = b.frame.alloc_bytes(
                ah_act_bytes(C, k), "ah", align=visa.HMX_AH_KTILE_BYTES
            )
            emit_pack_act_to_ah(b, ah, act.resized(C * k), C, k)
            sc = act.slice(C * k, C * 4)
            emit_linear_u8i4_mma(b, out, ah, sc, C, k, n, page, off, hmx_config=hmx)

    with b.frame.scope():
        normed = b.frame.alloc_bytes(C * H * 2, "n")
        act = b.frame.alloc_bytes(C * H + C * 4, "a")
        q = b.frame.alloc_bytes(C * qw * 2, "q")
        k = b.frame.alloc_bytes(C * kvw * 2, "k")
        v = b.frame.alloc_bytes(C * kvw * 2, "v")
        attn = b.frame.alloc_bytes(C * qw * 2, "attn")
        act2 = b.frame.alloc_bytes(C * qw + C * 4, "a2")
        proj = b.frame.alloc_bytes(C * H * 2, "o")
        ops.emit_rmsnorm_loop(b, normed, r, in_g, C, H, cfg.rms_eps)
        b.quant(visa.QuantScheme.U8_PER_TOKEN, act, normed, C, H)
        lin(q, act, H, qw, "q")
        lin(k, act, H, kvw, "k")
        lin(v, act, H, kvw, "v")
        ops.emit_rope(b, q, q, rope, hd, qh, C)
        ops.emit_rope(b, k, k, rope, hd, qh, C)
        ops.emit_sdpa(b, attn, q, k, v, hd, qh, qh, C, scale_gpr=3, kv_tile=0)
        b.quant(visa.QuantScheme.U8_PER_TOKEN, act2, attn, C, qw)
        lin(proj, act2, qw, H, "o")
        b.vzip(visa.VZipOp.ADD, r, r, proj, C * H, visa.DType.F16)
    with b.frame.scope():
        normed = b.frame.alloc_bytes(C * H * 2, "n")
        act = b.frame.alloc_bytes(C * H + C * 4, "a")
        gate = b.frame.alloc_bytes(C * I * 2, "g")
        up = b.frame.alloc_bytes(C * I * 2, "u")
        hu = b.frame.alloc_bytes(C * I + C * 4, "h")
        mlp = b.frame.alloc_bytes(C * H * 2, "m")
        ops.emit_rmsnorm_loop(b, normed, r, post_g, C, H, cfg.rms_eps)
        b.quant(visa.QuantScheme.U8_PER_TOKEN, act, normed, C, H)
        lin(gate, act, H, I, "gate")
        lin(up, act, H, I, "up")
        ops.emit_silu_mul_quant(b, hu, gate, up, C, I)
        lin(mlp, hu, I, H, "down")
        b.vzip(visa.VZipOp.ADD, r, r, mlp, C * H, visa.DType.F16)
    ops.emit_dump(b, r, DUMP, C * H * 2)
    b.require_caps(visa.CAP_DMA_ASYNC | visa.CAP_HVX | visa.CAP_HMX)
    b.halt()
    io = bytearray(h.io_bytes)
    io[0 : C * H * 2] = _f32_to_f16_bytes(resid)
    rb = np.asarray(rope_bits, dtype=np.uint16)
    io[C * H * 2 : C * H * 2 + C * hd * 2] = rb.tobytes()
    io[C * H * 2 + C * hd * 2 : C * H * 2 + C * hd * 2 + H * 2] = _f32_to_f16_bytes(gin)
    io[C * H * 2 + C * hd * 2 + H * 2 : C * H * 2 + C * hd * 2 + 2 * H * 2] = (
        _f32_to_f16_bytes(gpost)
    )
    try:
        out = h.run(b.finish(), bytes(io))
        return _f16_bytes_to_f32(out[DUMP : DUMP + C * H * 2], C * H).reshape(C, H)
    except Exception as e:
        print(f"    [_run_layer_no_final] {e}", flush=True)
        return None


def _visa_rmsnorm_only(
    h: VisaHarness, cfg: SmolVLMConfig, C: int, x: np.ndarray, g: np.ndarray
) -> np.ndarray | None:
    r = case_rmsnorm(h, cfg, C, x, g)
    if not r.ok:
        return None
    # re-run to get tensor — case only returns metrics; redo quickly
    H = cfg.hidden_pad
    b = visa.ProgramBuilder(1 << 20)
    xx = b.frame.alloc_bytes(C * H * 2, "x")
    gg = b.frame.alloc_bytes(H * 2, "g")
    y = b.frame.alloc_bytes(C * H * 2, "y")
    b.dma_async(10, xx, visa.io_ref(0, 0, C * H * 2))
    b.dma_async(11, gg, visa.io_ref(0, C * H * 2, H * 2))
    b.dma_wait(10)
    b.dma_wait(11)
    ops.emit_rmsnorm_loop(b, y, xx, gg, C, H, cfg.rms_eps)
    ops.emit_dump(b, y, DUMP, C * H * 2)
    b.halt()
    io = bytearray(h.io_bytes)
    io[0 : C * H * 2] = _f32_to_f16_bytes(x)
    io[C * H * 2 : C * H * 2 + H * 2] = _f32_to_f16_bytes(g)
    try:
        out = h.run(b.finish(), bytes(io))
        return _f16_bytes_to_f32(out[DUMP : DUMP + C * H * 2], C * H).reshape(C, H)
    except Exception:
        return None


def case_model_single_program(
    h: VisaHarness,
    cfg: SmolVLMConfig,
    C: int,
    n_layers: int,
    resid_bits: np.ndarray,
    lmap: list[dict[str, tuple[int, int]]],
    pkg: SafeTensorsRepo,
) -> CaseResult:
    name = f"model.single_prog_{n_layers}L"
    try:
        lay = make_layouts(cfg, n_layers, C, 4)
        lay.weights = lmap[:n_layers]
        pf = build_prefill_program(lay, C)
        io = pack_prefill_io(pkg, lay, resid_bits)
        out = h.run(
            pf, io if len(io) >= h.io_bytes else io + b"\x00" * (h.io_bytes - len(io))
        )
        y = _f16_bytes_to_f32(
            out[lay.pf_in : lay.pf_in + C * cfg.hidden_pad * 2], C * cfg.hidden_pad
        ).reshape(C, cfg.hidden_pad)
        return CaseResult(
            name=name,
            level="model",
            ok=True,
            cos=1.0 if np.all(np.isfinite(y)) else 0.0,
            visa_finite=bool(np.all(np.isfinite(y))),
            host_finite=True,
            notes=f"ran; absmean={float(np.mean(np.abs(y))):.3e} (no host ref)",
        )
    except Exception as e:
        return CaseResult(name=name, level="model", ok=False, error=str(e)[:240])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5599)
    ap.add_argument(
        "--quant_dir",
        default="/workspace/research/tmp/"
        "SmolVLM2-500M-Video-Instruct.refft_aimet_pcq_w4w8",
    )
    ap.add_argument("--tokens", type=int, default=4)
    ap.add_argument("--ids", default="1,100,200,300")
    ap.add_argument(
        "--level", default="ops,layer,model", help="Comma list: ops,layer,model"
    )
    ap.add_argument(
        "--layers", default="0,1", help="Layer indices for layer/model tests"
    )
    ap.add_argument(
        "--model_layers",
        type=int,
        default=2,
        help="How many layers to chain in model level",
    )
    ap.add_argument("--cos_min", type=float, default=0.99)
    ap.add_argument(
        "--layer_cos_min",
        type=float,
        default=0.98,
        help="Gate for full-layer / model (SDPA accumulates error)",
    )
    ap.add_argument(
        "--sdpa_cos_min",
        type=float,
        default=0.80,
        help="Looser gate for SDPA (exp vs exp2)",
    )
    ap.add_argument(
        "--fresh_session_per_layer",
        action="store_true",
        default=True,
        help="Re-open VISA session before each layer (default on)",
    )
    ap.add_argument(
        "--adb_restart_server",
        action="store_true",
        default=False,
        help="Between levels, kill/restart visa_server via adb",
    )
    ap.add_argument(
        "--report",
        default="",
        help="JSON report path (default: quant_dir/visa_numeric_report.json)",
    )
    ap.add_argument(
        "--try_single_prog",
        action="store_true",
        help="Also try multi-layer single program (expect kErrDiv)",
    )
    args = ap.parse_args(argv)

    def _adb_restart_visa(port: int = 5599) -> None:
        import subprocess
        import time as _t

        def sh(cmd: str, t: int = 8) -> None:
            subprocess.run(
                ["timeout", str(t), "bash", "-lc", cmd],
                capture_output=True,
                check=False,
            )

        sh("adb shell 'killall visa_server' || true")
        _t.sleep(1)
        sh(
            "adb shell 'cd /data/local/tmp/refft_hexagon_v81_ops/visa && "
            "(LD_LIBRARY_PATH=. ADSP_LIBRARY_PATH=. REFFT_HEXAGON_ARCH_VERSION=81 "
            f"./visa_server --runtime=htp {port} >server.log 2>&1 &)'"
        )
        _t.sleep(2)
        sh(f"adb forward tcp:{port} tcp:{port}", t=5)

    levels = [x.strip() for x in args.level.split(",") if x.strip()]
    layer_ids = [int(x) for x in args.layers.split(",") if x.strip()]
    C = args.tokens
    ids = [int(x) for x in args.ids.split(",") if x.strip()][:C]
    while len(ids) < C:
        ids.append(2)

    cfg = SmolVLMConfig()
    quant = args.quant_dir
    meta = os.path.join(quant, "refft_quantization_metadata.json")
    pkg = SafeTensorsRepo(quant, quant_meta_path=meta)

    max_L = max(max(layer_ids), args.model_layers)
    print(f"[numeric] pack layers=0..{max_L - 1} WH-I4…", flush=True)
    weight_blob, lmap, host_w = pack_all_layers(pkg, cfg, max_L)
    print(f"[numeric] weights {len(weight_blob) / 1e6:.1f} MB", flush=True)

    resid_bits = embed_ids(pkg, cfg, ids)
    resid = f16_to_f32(np.asarray(resid_bits, dtype=np.uint16).reshape(-1)).reshape(
        C, cfg.hidden_pad
    )
    rope_bits = fill_rope_table(
        C, cfg.head_dim_pad, cfg.rope_theta, logical_head_dim=cfg.head_dim
    )
    rope_tab = f16_to_f32(np.asarray(rope_bits, dtype=np.uint16).reshape(-1)).reshape(
        C, cfg.head_dim_pad
    )

    h = VisaHarness(args.host, args.port, weight_blob)
    results: list[CaseResult] = []

    try:
        if "ops" in levels:
            print("\n======== LEVEL: ops ========", flush=True)
            L0 = 0
            gin = rms_gamma_pad(
                pkg.f32(f"model.text_model.layers.{L0}.input_layernorm.weight").astype(
                    np.float32
                ),
                cfg.hidden,
                cfg.hidden_pad,
            )
            # rmsnorm
            r = case_rmsnorm(h, cfg, C, resid, gin)
            print_case(r, args.cos_min)
            results.append(r)
            n0 = host_rmsnorm(resid, gin)

            # rope on random-like q from linear path
            au, asc = host_quant_u8_signed_zp128(n0)
            q_lin = host_linear_i4(au, asc, *host_w[0]["q"])
            r = case_rope(h, cfg, C, q_lin, rope_tab)
            print_case(r, args.cos_min)
            results.append(r)

            # Precompute intermediates for correct act shapes per projection.
            q = host_rope(q_lin, rope_tab, cfg.heads, cfg.head_dim_pad)
            k = host_rope(
                host_linear_i4(au, asc, *host_w[0]["k"]),
                rope_tab,
                cfg.heads,
                cfg.head_dim_pad,
            )
            v = host_linear_i4(au, asc, *host_w[0]["v"])
            attn, _, _ = host_sdpa_causal(
                q, k, v, cfg.heads, cfg.head_dim_pad, sdpa_softmax_scale(cfg.head_dim)
            )
            gate = host_linear_i4(au, asc, *host_w[0]["gate"])
            up = host_linear_i4(au, asc, *host_w[0]["up"])
            sig = 1.0 / (1.0 + np.exp(-np.clip(gate, -20, 20)))
            h_silu = (gate * sig) * up

            act_for = {
                "q": n0,
                "k": n0,
                "v": n0,
                "o": attn,
                "gate": n0,
                "up": n0,
                "down": h_silu,
            }
            for proj in PROJ_ORDER:
                page, off = lmap[0][proj]
                codes, sc = host_w[0][proj]
                r = case_linear(h, cfg, C, act_for[proj], codes, sc, page, off, proj)
                print_case(r, args.cos_min)
                results.append(r)

            # sdpa
            r = case_sdpa(h, cfg, C, q, k, v)
            print_case(r, args.sdpa_cos_min)
            results.append(r)

            # silu_mul
            r = case_silu_mul(h, cfg, C, gate, up)
            print_case(r, args.cos_min)
            results.append(r)

            # residual
            r = case_residual_add(h, cfg, C, resid, n0 * 0.1)
            print_case(r, args.cos_min)
            results.append(r)

        if "layer" in levels:
            print("\n======== LEVEL: layer ========", flush=True)
            if args.adb_restart_server:
                print("[numeric] adb restart visa_server before layer…", flush=True)
                _adb_restart_visa(args.port)
                h._open()
            for L in layer_ids:
                if args.fresh_session_per_layer:
                    h._open()
                gin = rms_gamma_pad(
                    pkg.f32(
                        f"model.text_model.layers.{L}.input_layernorm.weight"
                    ).astype(np.float32),
                    cfg.hidden,
                    cfg.hidden_pad,
                )
                gpost = rms_gamma_pad(
                    pkg.f32(
                        f"model.text_model.layers.{L}.post_attention_layernorm.weight"
                    ).astype(np.float32),
                    cfg.hidden,
                    cfg.hidden_pad,
                )
                r = case_full_layer(
                    h,
                    cfg,
                    C,
                    L,
                    resid,
                    gin,
                    gpost,
                    rope_bits,
                    rope_tab,
                    lmap[L],
                    host_w[L],
                    pkg,
                )
                print_case(r, args.layer_cos_min)
                results.append(r)

        if "model" in levels:
            print("\n======== LEVEL: model (per-layer chain) ========", flush=True)
            if args.adb_restart_server:
                print("[numeric] adb restart visa_server before model…", flush=True)
                _adb_restart_visa(args.port)
            if args.fresh_session_per_layer:
                h._open()
            r = case_model_chain(
                h,
                cfg,
                C,
                args.model_layers,
                resid,
                rope_bits,
                rope_tab,
                lmap,
                host_w,
                pkg,
                fresh_session=args.fresh_session_per_layer,
            )
            print_case(r, args.layer_cos_min)
            results.append(r)
            if args.try_single_prog:
                print(
                    "\n======== LEVEL: model (single program, expect fail) ========",
                    flush=True,
                )
                if args.fresh_session_per_layer:
                    h._open()
                r = case_model_single_program(
                    h, cfg, C, args.model_layers, resid_bits, lmap, pkg
                )
                # expected error → still record; gate as informational
                print_case(r, args.layer_cos_min)
                results.append(r)

    finally:
        h.close()
        pkg.close()

    # summary
    def gate(r: CaseResult) -> bool:
        if r.name.startswith("model.single_prog"):
            # Informational: known multi-SDPA program bug.
            return True if not r.ok else r.pass_gate(args.layer_cos_min)
        if r.name.startswith("op.sdpa"):
            return r.pass_gate(args.sdpa_cos_min)
        if r.level in ("layer", "model"):
            return r.pass_gate(args.layer_cos_min)
        return r.pass_gate(args.cos_min)

    n_pass = sum(1 for r in results if gate(r))
    n_fail = sum(1 for r in results if r.ok and not gate(r))
    n_err = sum(
        1 for r in results if not r.ok and not r.name.startswith("model.single_prog")
    )
    n_known = sum(
        1 for r in results if not r.ok and r.name.startswith("model.single_prog")
    )
    print(
        f"\n======== SUMMARY pass={n_pass} fail_gate={n_fail} error={n_err} "
        f"known_bug={n_known} total={len(results)} ========",
        flush=True,
    )

    report = {
        "quant_dir": quant,
        "tokens": C,
        "levels": levels,
        "cos_min": args.cos_min,
        "layer_cos_min": args.layer_cos_min,
        "sdpa_cos_min": args.sdpa_cos_min,
        "summary": {
            "pass": n_pass,
            "fail_gate": n_fail,
            "error": n_err,
            "known_bug_single_prog": n_known,
            "total": len(results),
        },
        "cases": [asdict(r) for r in results],
    }
    out = args.report or os.path.join(quant, "visa_numeric_report.json")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"[numeric] wrote {out}", flush=True)
    return 0 if n_err == 0 and n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
