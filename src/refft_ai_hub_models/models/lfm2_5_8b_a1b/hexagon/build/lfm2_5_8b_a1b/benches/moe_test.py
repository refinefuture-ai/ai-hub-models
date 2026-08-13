#!/usr/bin/env python3
# Copyright 2026 REFFT authors.
"""Numeric truth test for LFM MoE on DSP (OneToken + Standard).

Host reference mirrors device math:
  * LFM router: sigmoid(logits)+bias stable top-k; weights = renormed sigmoid
  * Linear WH-I8: y = act_scale * w_scale * (act_i8 · w_i8)  (planar i8 ref)
  * silu(gate)*up with exact sigmoid (device uses FastSigmoid — loose rtol)
  * mix = sum_k w_k * down_k → f16

**Deep coverage is driven only by logits** (and bias=0). Crafting logits forces
device SelectTopk → Align block layout → batch GEMM / OneToken paths:

  * T=1 E=128 K=4          — large router, OneToken / Standard-M1
  * T=64 E=128 K=4         — Standard Align + block-major fused_experts
  * group-same-expert      — every G tokens share the same topk expert set
                            (Align packs full block_m=16 blocks, few experts)
  * single-expert all slots — all top_k pick the same expert (pad blocks)
  * scattered experts      — each token distinct experts (many thin blocks)

Usage (device running visa_server)::

    PYTHONPATH=refft/native/hexagon/python/src:refft/native/hexagon/python \\
      python3 -m lfm2_5_8b_a1b.benches.moe_test \\
        --host 127.0.0.1 --port 5599

    # deep suite only (logits-forced patterns)
    python3 -m lfm2_5_8b_a1b.benches.moe_test --only deep

    # production H/I
    python3 -m lfm2_5_8b_a1b.benches.moe_test --prod --only deep
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
_PY = _HERE.parent.parent.parent
sys.path[:0] = [str(_PY / "src"), str(_PY), str(_PY / "misc")]

from refft.client import Access, Device, PageRole  # noqa: E402

from lfm2_5_8b_a1b.benches.common import (
    I_MOE as PROD_I,
)
from lfm2_5_8b_a1b.benches.common import (
    KTOP,
    SCRATCH,
    expert_bank_bytes,
)
from lfm2_5_8b_a1b.benches.common import (  # noqa: E402
    H as PROD_H,
)
from lfm2_5_8b_a1b.ops.moe import (  # noqa: E402
    emit_fused_one_token_moe,
    fused_moe_router_in_bytes,
)
from lfm2_5_8b_a1b.pack_wh import planar_u8_to_wh_i8  # noqa: E402
from refft import visa  # noqa: E402

# Default small geometry (fast, still %32). --prod uses H=2048 I=1792.
_DEFAULT_H = 128
_DEFAULT_I = 128
_DEFAULT_E = 4
_DEFAULT_TOPK = 4

# Align / Standard product caps (must match engine).
_ALIGN_BLOCK_M = 16
_MAX_TOPK_FLAT = 512  # T * top_k
_MAX_E = 128


# ---------------------------------------------------------------------------
# Host reference (LFM router + WH-I8 SwiGLU expert)
# ---------------------------------------------------------------------------


def quantize_f32_to_i8(x: np.ndarray) -> tuple[np.ndarray, float]:
    """Mirror QuantizeF32ToI8: x ≈ xi8 * sx, xi8 in [-127,127]."""
    x = np.asarray(x, dtype=np.float32).ravel()
    amax = float(np.max(np.abs(x))) if x.size else 0.0
    if not (amax > 1e-12):
        return np.zeros_like(x, dtype=np.int8), 1.0
    sx = amax / 127.0
    q = np.clip(np.rint(x / sx), -127, 127).astype(np.int8)
    return q, float(sx)


def gemv_i8(
    w_i8: np.ndarray,
    w_scale: np.ndarray,
    act_i8: np.ndarray,
    act_scale: float,
) -> np.ndarray:
    """y[N] = act_scale * w_scale[n] * sum_k act_i8[k]*w_i8[n,k]."""
    w = np.asarray(w_i8, dtype=np.int8)
    a = np.asarray(act_i8, dtype=np.int8).ravel()
    sc = np.asarray(w_scale, dtype=np.float32).ravel()
    acc = a.astype(np.int32) @ w.T.astype(np.int32)
    return acc.astype(np.float32) * float(act_scale) * sc


def silu_mul(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
    g = np.asarray(gate, dtype=np.float32)
    u = np.asarray(up, dtype=np.float32)
    return g * (1.0 / (1.0 + np.exp(-g))) * u


def lfm_select_topk(
    logits: np.ndarray,
    bias: np.ndarray,
    top_k: int,
    *,
    norm: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Stable LFM router (same as MoeRouter host golden)."""
    logits = np.asarray(logits, dtype=np.float32).ravel()
    bias = np.asarray(bias, dtype=np.float32).ravel()
    E = int(logits.shape[0])
    K = int(top_k)
    sig = 1.0 / (1.0 + np.exp(-logits))
    score = sig + bias
    used = np.zeros(E, dtype=bool)
    ids = np.zeros(K, dtype=np.uint32)
    w = np.zeros(K, dtype=np.float32)
    wsum = 0.0
    for t in range(K):
        best = -1
        best_s = -1e30
        for e in range(E):
            if used[e]:
                continue
            if best < 0 or score[e] > best_s:
                best = e
                best_s = float(score[e])
        used[best] = True
        ids[t] = best
        w[t] = float(sig[best])
        wsum += float(sig[best])
    if norm:
        w *= 1.0 / (wsum + 1.0e-6)
    return ids, w


def expert_swiglu_ref(
    act_f32: np.ndarray,
    w1: np.ndarray,
    s1: np.ndarray,
    w3: np.ndarray,
    s3: np.ndarray,
    w2: np.ndarray,
    s2: np.ndarray,
) -> np.ndarray:
    """One expert SwiGLU: gate/up/down Linear i8 + silu*mul."""
    ai, sx = quantize_f32_to_i8(act_f32)
    gate = gemv_i8(w1, s1, ai, sx)
    up = gemv_i8(w3, s3, ai, sx)
    mid = silu_mul(gate, up)
    mi, sm = quantize_f32_to_i8(mid)
    return gemv_i8(w2, s2, mi, sm)


def make_expert_bank(
    h: int, i: int, n_experts: int, *, seed: int = 1
) -> tuple[
    bytes,
    list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
]:
    """WH-I8 bank for device + planar i8 planes for host ref."""
    parts: list[bytes] = []
    experts: list[Any] = []
    for e in range(int(n_experts)):
        planes = []
        for rows, cols, s_off in (
            (i, h, seed + e * 10 + 1),
            (i, h, seed + e * 10 + 2),
            (h, i, seed + e * 10 + 3),
        ):
            rng = np.random.RandomState(s_off)
            u8 = rng.randint(0, 256, size=(rows, cols), dtype=np.uint8)
            i8 = (u8.astype(np.int16) - 128).astype(np.int8)
            sc = np.full((rows,), 0.01, dtype=np.float32)
            planes.append((i8, sc))
            parts.append(planar_u8_to_wh_i8(u8).tobytes())
            parts.append(sc.tobytes())
        (w1, s1), (w3, s3), (w2, s2) = planes
        experts.append((w1, s1, w3, s3, w2, s2))
    return b"".join(parts), experts


def ref_moe_tokens(
    act_f16: np.ndarray,
    logits_f16: np.ndarray,
    bias_f32: np.ndarray,
    experts: Sequence[Any],
    top_k: int,
    *,
    norm: bool = True,
) -> np.ndarray:
    """Reference mix f32[T,H] for T tokens (planar experts)."""
    act = np.asarray(act_f16, dtype=np.float16).astype(np.float32)
    if act.ndim == 1:
        act = act.reshape(1, -1)
    T, H = act.shape
    logits = np.asarray(logits_f16, dtype=np.float16).astype(np.float32)
    if logits.ndim == 1:
        logits = logits.reshape(1, -1)
    bias = np.asarray(bias_f32, dtype=np.float32).ravel()
    out = np.zeros((T, H), dtype=np.float32)
    for t in range(T):
        ids, ws = lfm_select_topk(logits[t], bias, top_k, norm=norm)
        acc = np.zeros(H, dtype=np.float32)
        for k in range(int(top_k)):
            e = int(ids[k])
            w1, s1, w3, s3, w2, s2 = experts[e]
            down = expert_swiglu_ref(act[t], w1, s1, w3, s3, w2, s2)
            acc += float(ws[k]) * down
        out[t] = acc
    return out


# ---------------------------------------------------------------------------
# Logits-only patterns (force SelectTopk / Align / batch GEMM layouts)
# ---------------------------------------------------------------------------

_HI = 8.0  # strong positive → high sigmoid
_LO = -8.0  # strong negative → near-zero score


def logits_force_experts(
    T: int,
    E: int,
    per_token_experts: Sequence[Sequence[int]],
) -> np.ndarray:
    """Build f16 logits[T,E] so stable top-k = given expert lists (bias=0).

    Only logits matter: selected experts get decreasing HI values so order is
    stable and matches host lfm_select_topk; all others get LO.
    """
    if len(per_token_experts) != T:
        raise ValueError(f"per_token_experts len={len(per_token_experts)} != T={T}")
    logits = np.full((T, E), _LO, dtype=np.float32)
    for t, experts in enumerate(per_token_experts):
        for rank, e in enumerate(experts):
            e = int(e)
            if e < 0 or e >= E:
                raise ValueError(f"expert {e} out of range E={E}")
            # Higher score for earlier rank (stable top-k order).
            logits[t, e] = _HI - 0.1 * float(rank)
    return logits.astype(np.float16)


def pattern_topk_ids(
    T: int, E: int, top_k: int, *, mode: str, group: int = _ALIGN_BLOCK_M
) -> list[list[int]]:
    """Per-token expert id lists for logits_force_experts.

    Modes:
      sequential   — token t uses experts (t*K ..) % E  (scatter / thin blocks)
      group_block  — every `group` tokens share the same K experts
                     (Align fills full block_m when group==16 and K slots align)
      single       — all tokens / all slots force expert 0 (heavy pad on others)
      one_token_k  — T must be 1; experts 0..K-1
    """
    K = int(top_k)
    mode = str(mode).lower().strip()
    out: list[list[int]] = []
    if mode == "one_token_k":
        if T != 1:
            raise ValueError("one_token_k requires T=1")
        return [list(range(K))]
    if mode == "single":
        return [[0] * K for _ in range(T)]
    if mode == "group_block":
        g = max(1, int(group))
        for t in range(T):
            blk = t // g
            # Distinct experts per group; wrap in E.
            base = (blk * K) % max(E, 1)
            ids = [(base + k) % E for k in range(K)]
            out.append(ids)
        return out
    if mode == "sequential":
        for t in range(T):
            base = (t * K) % max(E, 1)
            out.append([(base + k) % E for k in range(K)])
        return out
    raise ValueError(f"unknown pattern mode {mode!r}")


def make_act(T: int, H: int, *, seed: int) -> np.ndarray:
    rng = np.random.RandomState(seed)
    return np.clip(rng.randn(T, H).astype(np.float32) * 0.5, -8, 8).astype(np.float16)


def make_bias_zero(E: int) -> np.ndarray:
    return np.zeros(E, dtype=np.float32)


# ---------------------------------------------------------------------------
# Device run
# ---------------------------------------------------------------------------


def _pack_router(logits_f16: np.ndarray, bias_f32: np.ndarray) -> bytes:
    T, E = logits_f16.shape
    need = fused_moe_router_in_bytes(E, T)
    bias_off = (T * E * 2 + 3) & ~3
    buf = bytearray(need)
    buf[0 : T * E * 2] = np.ascontiguousarray(logits_f16).tobytes()
    buf[bias_off : bias_off + E * 4] = np.ascontiguousarray(
        bias_f32.astype(np.float32)
    ).tobytes()
    return bytes(buf)


# FastRPC domain is sticky for the life of visa_server. Arenas must be fixed
# once per connection; reconnecting with new runtime_config still leaves prior
# domain maps. Keep one session for the suite and unmap pages every case.
_NATIVE_BYTES = 8 << 20
_CACHE_BYTES = 2 << 20
_IO_BYTES = 16 << 20


class MoeDeviceSession:
    """Long-lived ResourceSession for MoE truth tests (one FastRPC domain).

    Weight + IO pages are allocated **once** at max capacity and reused via
    ``page_write`` / ``page_zero``. Only the program image is re-registered
    when geometry changes. This avoids linear-arena exhaustion from
    alloc/free thrash on sticky FastRPC arenas.
    """

    # Max bank for deep suite: E=128 H=128 I=128 → ~6.2 MiB (+ pad).
    # Keep under ~7 MiB so FastRPC domain still maps IO/native arenas.
    _MAX_WEIGHT = 7 << 20

    def __init__(self, host: str, port: int) -> None:
        self.dev = Device(host, port)
        self.dev.runtime_config(native=_NATIVE_BYTES, cache=_CACHE_BYTES, io=_IO_BYTES)
        self.sess = self.dev.session()
        self.w_id = self.sess.alloc_page(
            PageRole.WEIGHT, Access.READ_ONLY, self._MAX_WEIGHT
        )
        self.io_id = self.sess.alloc_page(PageRole.IO, Access.READ_WRITE, _IO_BYTES)
        self._prog_id: int | None = None

    def close(self) -> None:
        try:
            if self._prog_id is not None:
                self.sess.prog_drop(self._prog_id)
        except Exception:
            pass
        for pid in (getattr(self, "io_id", None), getattr(self, "w_id", None)):
            if pid is None:
                continue
            try:
                self.sess.page_unmap(pid)
            except Exception:
                try:
                    self.sess.free_page(pid)
                except Exception:
                    pass
        try:
            self.dev.close()
        except Exception:
            pass

    def hard_heal(self) -> None:
        """Recycle DSP session when FastRPC page maps stall."""
        try:
            if self._prog_id is not None:
                self.sess.prog_drop(self._prog_id)
        except Exception:
            pass
        self._prog_id = None
        try:
            self.dev.heal(hard=True)
        except Exception:
            pass
        try:
            self.dev.runtime_config(
                native=_NATIVE_BYTES, cache=_CACHE_BYTES, io=_IO_BYTES
            )
            self.sess = self.dev.session()
            self.w_id = self.sess.alloc_page(
                PageRole.WEIGHT, Access.READ_ONLY, self._MAX_WEIGHT
            )
            self.io_id = self.sess.alloc_page(PageRole.IO, Access.READ_WRITE, _IO_BYTES)
        except Exception:
            pass

    def run_moe(
        self,
        *,
        act_f16: np.ndarray,
        router_pack: bytes,
        bank: bytes,
        h: int,
        i: int,
        top_k: int,
        n_experts: int,
        parallel: str = "ep",
        engine: str = "hvx",
    ) -> np.ndarray:
        """Rewrite bank/inputs on resident pages; register prog; run; read mix."""
        T = int(act_f16.shape[0]) if act_f16.ndim == 2 else 1
        if act_f16.ndim == 1:
            act_f16 = act_f16.reshape(1, -1)
            T = 1
        if len(bank) > self._MAX_WEIGHT:
            raise RuntimeError(
                f"weight bank {len(bank)} > session cap {self._MAX_WEIGHT}"
            )
        row_b = h * 2
        act_bytes = np.ascontiguousarray(act_f16.astype(np.float16)).tobytes()
        stride = expert_bank_bytes(h, i)

        mix_bytes = T * row_b
        mix_off = 0
        mix_pad = (128 - (mix_bytes % 128)) % 128
        router_off = mix_off + mix_bytes + mix_pad
        router_pad = (128 - (len(router_pack) % 128)) % 128
        act_off = router_off + len(router_pack) + router_pad
        need_io = act_off + len(act_bytes) + 256
        if need_io > _IO_BYTES:
            raise RuntimeError(
                f"IO need {need_io} > fixed arena {_IO_BYTES}; shrink T/E"
            )

        def emit(b: visa.ProgramBuilder) -> None:
            act = b.frame.alloc_bytes(T * row_b, "act")
            mix = b.frame.alloc_bytes(T * row_b, "mix")
            router = b.frame.alloc_bytes(len(router_pack), "router")
            b.dma_async(8, router, visa.io_ref(0, router_off, len(router_pack)))
            b.dma_async(9, act, visa.io_ref(0, act_off, len(act_bytes)))
            b.dma_wait(8)
            b.dma_wait(9)
            emit_fused_one_token_moe(
                b,
                mix,
                act,
                router,
                hidden_size=h,
                intermediate_size=i,
                top_k=top_k,
                num_experts=n_experts,
                weight_page=0,
                expert0_base=0,
                expert_stride=stride,
                parallel=parallel,
                engine=engine,
                norm_topk_prob=True,
                num_tokens=T,
            )
            b.dma_async(10, visa.io_ref(0, mix_off, mix_bytes), mix)
            b.dma_wait(10)

        b = visa.ProgramBuilder(SCRATCH)
        emit(b)
        b.require_caps(visa.CAP_DMA_ASYNC | visa.CAP_HVX | visa.CAP_HMX)
        b.halt()
        prog_image = b.finish()

        sess = self.sess
        # Drop previous program (releases weight pin for re-register).
        if self._prog_id is not None:
            try:
                sess.prog_drop(self._prog_id)
            except Exception:
                pass
            self._prog_id = None

        sess.page_zero(self.io_id)
        # retain=True: keep weight maps across runs on this session.
        self._prog_id = sess.prog_register(
            prog_image, self.io_id, [self.w_id], retain=True
        )
        # Write weight *after* register so HAP map sees filled bytes (not a
        # pre-map staging buffer that some runtimes drop on map).
        sess.page_write(self.w_id, 0, bank)
        sess.page_write(self.io_id, router_off, router_pack)
        sess.page_write(self.io_id, act_off, act_bytes)
        sess.prog_run(self._prog_id)
        mix_raw = sess.page_read(self.io_id, mix_off, mix_bytes)
        return np.frombuffer(mix_raw, dtype=np.float16).reshape(T, h).astype(np.float32)


def run_device_moe(
    host: str,
    port: int,
    *,
    act_f16: np.ndarray,
    router_pack: bytes,
    bank: bytes,
    h: int,
    i: int,
    top_k: int,
    n_experts: int,
    parallel: str = "ep",
    engine: str = "hvx",
    session: MoeDeviceSession | None = None,
) -> np.ndarray:
    """Run kFusedMoE; return mix f16[T,H]. Prefer a shared @p session."""
    own = session is None
    sess = session if session is not None else MoeDeviceSession(host, port)
    try:
        return sess.run_moe(
            act_f16=act_f16,
            router_pack=router_pack,
            bank=bank,
            h=h,
            i=i,
            top_k=top_k,
            n_experts=n_experts,
            parallel=parallel,
            engine=engine,
        )
    finally:
        if own:
            sess.close()


def compare(
    name: str,
    dsp: np.ndarray,
    ref: np.ndarray,
    *,
    rtol: float,
    atol: float,
) -> dict[str, Any]:
    d = np.asarray(dsp, dtype=np.float32)
    r = np.asarray(ref, dtype=np.float32)
    if d.shape != r.shape:
        return {
            "name": name,
            "ok": False,
            "error": f"shape dsp={d.shape} ref={r.shape}",
        }
    diff = np.abs(d - r)
    max_abs = float(np.max(diff)) if diff.size else 0.0
    denom = np.maximum(np.abs(r), 1e-6)
    max_rel = float(np.max(diff / denom)) if diff.size else 0.0
    ok = bool(np.allclose(d, r, rtol=rtol, atol=atol))
    ok = ok or (max_abs <= max(atol, 0.05) and max_rel <= max(rtol, 0.08))
    corr = float("nan")
    if d.size > 1 and float(np.std(d)) > 1e-8 and float(np.std(r)) > 1e-8:
        corr = float(np.corrcoef(d.ravel(), r.ravel())[0, 1])
    return {
        "name": name,
        "ok": ok,
        "max_abs": max_abs,
        "max_rel": max_rel,
        "mean_abs": float(np.mean(diff)) if diff.size else 0.0,
        "corr": corr,
        "rtol": rtol,
        "atol": atol,
        "shape": list(d.shape),
    }


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------


def run_case(
    host: str,
    port: int,
    *,
    name: str,
    T: int,
    H: int,
    I: int,
    E: int,
    top_k: int,
    parallel: str,
    engine: str,
    seed: int,
    rtol: float,
    atol: float,
    logits: np.ndarray | None = None,
    bias: np.ndarray | None = None,
    act: np.ndarray | None = None,
    note: str = "",
    session: MoeDeviceSession | None = None,
) -> dict[str, Any]:
    """Run one truth case. If logits is set, only those drive routing."""
    if T * top_k > _MAX_TOPK_FLAT:
        return {
            "name": name,
            "ok": False,
            "error": f"T*top_k={T * top_k} > max_flat={_MAX_TOPK_FLAT}",
            "T": T,
            "E": E,
            "top_k": top_k,
            "note": note,
        }
    if E > _MAX_E:
        return {
            "name": name,
            "ok": False,
            "error": f"E={E} > max_E={_MAX_E}",
            "T": T,
            "E": E,
            "top_k": top_k,
            "note": note,
        }

    bank, experts = make_expert_bank(H, I, E, seed=seed)
    if act is None:
        act = make_act(T, H, seed=seed + 17)
    if bias is None:
        bias = make_bias_zero(E)
    if logits is None:
        rng = np.random.RandomState(seed + 19)
        logits = (rng.randn(T, E).astype(np.float32) * 1.5).astype(np.float16)

    # Host-side topk preview (debug / note).
    ids0, _ = lfm_select_topk(
        np.asarray(logits[0], dtype=np.float32), bias, top_k, norm=True
    )

    router = _pack_router(logits, bias)
    ref = ref_moe_tokens(act, logits, bias, experts, top_k, norm=True)
    try:
        dsp = run_device_moe(
            host,
            port,
            act_f16=act,
            router_pack=router,
            bank=bank,
            h=H,
            i=I,
            top_k=top_k,
            n_experts=E,
            parallel=parallel,
            engine=engine,
            session=session,
        )
    except Exception as e:
        # Domain map pressure: hard heal once and retry.
        if session is not None and (
            "mmap failed" in str(e) or "arena exhausted" in str(e)
        ):
            try:
                session.hard_heal()
                dsp = run_device_moe(
                    host,
                    port,
                    act_f16=act,
                    router_pack=router,
                    bank=bank,
                    h=H,
                    i=I,
                    top_k=top_k,
                    n_experts=E,
                    parallel=parallel,
                    engine=engine,
                    session=session,
                )
            except Exception as e2:
                return {
                    "name": name,
                    "ok": False,
                    "error": str(e2),
                    "T": T,
                    "E": E,
                    "top_k": top_k,
                    "note": note,
                    "topk0": list(map(int, ids0)),
                }
        else:
            return {
                "name": name,
                "ok": False,
                "error": str(e),
                "T": T,
                "E": E,
                "top_k": top_k,
                "note": note,
                "topk0": list(map(int, ids0)),
            }
    c = compare(name, dsp, ref, rtol=rtol, atol=atol)
    c["T"] = T
    c["H"] = H
    c["I"] = I
    c["E"] = E
    c["top_k"] = top_k
    c["parallel"] = parallel
    c["engine"] = engine
    c["note"] = note
    c["topk0"] = list(map(int, ids0))
    return c


def run_logits_case(
    host: str,
    port: int,
    *,
    name: str,
    T: int,
    H: int,
    I: int,
    E: int,
    top_k: int,
    mode: str,
    seed: int,
    rtol: float,
    atol: float,
    group: int = _ALIGN_BLOCK_M,
    parallel: str = "ep",
    engine: str = "hvx",
    session: MoeDeviceSession | None = None,
) -> dict[str, Any]:
    """Case fully specified by logits pattern mode."""
    per = pattern_topk_ids(T, E, top_k, mode=mode, group=group)
    logits = logits_force_experts(T, E, per)
    note = f"logits={mode} group={group} experts0={per[0]}"
    return run_case(
        host,
        port,
        name=name,
        T=T,
        H=H,
        I=I,
        E=E,
        top_k=top_k,
        parallel=parallel,
        engine=engine,
        seed=seed,
        rtol=rtol,
        atol=atol,
        logits=logits,
        note=note,
        session=session,
    )


def deep_suite_specs() -> list[dict[str, Any]]:
    """Deep path specs: only logits patterns vary (plus T/E/K geometry).

    Covers:
      SelectTopk (large E), Align full blocks, pad blocks, thin blocks,
      OneToken T=1 vs Standard T>1.
    """
    specs: list[dict[str, Any]] = [
        # --- OneToken / Standard T=1, large E ---
        {
            "name": "Deep_T1_E128_K4",
            "T": 1,
            "E": 128,
            "top_k": 4,
            "mode": "one_token_k",
            "note": "SelectTopk large E; OneToken path",
        },
        {
            "name": "Deep_T1_E128_K4_single",
            "T": 1,
            "E": 128,
            "top_k": 4,
            "mode": "single",
            "note": "all topk → expert0 (degenerate)",
        },
        # --- Standard multi-token, Align + batch GEMM ---
        {
            "name": "Deep_T16_E32_K4_group16",
            "T": 16,
            "E": 32,
            "top_k": 4,
            "mode": "group_block",
            "group": 16,
            "note": "one full Align block_m=16 per expert in set",
        },
        {
            "name": "Deep_T64_E128_K4_group16",
            "T": 64,
            "E": 128,
            "top_k": 4,
            "mode": "group_block",
            "group": 16,
            "note": "64 tok × group16 same experts → full blocks, large E",
        },
        {
            "name": "Deep_T64_E128_K4_group8",
            "T": 64,
            "E": 128,
            "top_k": 4,
            "mode": "group_block",
            "group": 8,
            "note": "group=8 → pad to block_m=16 inside Align",
        },
        {
            "name": "Deep_T64_E128_K4_seq",
            "T": 64,
            "E": 128,
            "top_k": 4,
            "mode": "sequential",
            "note": "scatter experts → many thin/padded blocks",
        },
        {
            "name": "Deep_T32_E128_K4_single",
            "T": 32,
            "E": 128,
            "top_k": 4,
            "mode": "single",
            "note": "all mass on expert0; other experts empty",
        },
        {
            "name": "Deep_T4_E128_K4_group4",
            "T": 4,
            "E": 128,
            "top_k": 4,
            "mode": "group_block",
            "group": 4,
            "note": "small M Standard + pad to 16",
        },
        {
            "name": "Deep_T128_E32_K4_group16",
            "T": 128,
            "E": 32,
            "top_k": 4,
            "mode": "group_block",
            "group": 16,
            "note": "max T, full blocks (E=32 product-like)",
        },
    ]
    return specs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5599)
    ap.add_argument(
        "--prod",
        action="store_true",
        help=f"use production H={PROD_H} I={PROD_I} (slow bank)",
    )
    ap.add_argument(
        "--ms",
        default="1,2,4",
        help="legacy Standard multi-token M list when only=standard",
    )
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--rtol", type=float, default=5e-2)
    ap.add_argument("--atol", type=float, default=5e-2)
    ap.add_argument(
        "--only",
        default="deep",
        help="comma: deep,onetoken-ep,onetoken-hmx,standard,smoke,all (default deep)",
    )
    ap.add_argument("--H", type=int, default=0, help="override hidden (0=default/prod)")
    ap.add_argument(
        "--I", type=int, default=0, help="override intermediate (0=default/prod)"
    )
    a = ap.parse_args()

    H = int(a.H) if a.H > 0 else (PROD_H if a.prod else _DEFAULT_H)
    I = int(a.I) if a.I > 0 else (PROD_I if a.prod else _DEFAULT_I)
    if (H % 32) != 0 or (I % 32) != 0:
        print(f"[moe_test] H={H} I={I} must be multiples of 32", flush=True)
        return 2

    only = {x.strip().lower() for x in str(a.only).split(",") if x.strip()}
    if not only or "all" in only:
        only = {"deep", "onetoken-ep", "standard"}

    print(
        f"[moe_test] host={a.host}:{a.port} H={H} I={I} only={sorted(only)} "
        f"rtol={a.rtol} atol={a.atol} seed={a.seed}",
        flush=True,
    )

    cases: list[dict[str, Any]] = []
    # One connection / runtime_config for the suite (FastRPC domain sticky).
    moe_sess = MoeDeviceSession(a.host, a.port)
    try:
        # --- Deep suite: logits-only patterns ---
        if "deep" in only:
            for spec in deep_suite_specs():
                T = int(spec["T"])
                E = int(spec["E"])
                K = int(spec["top_k"])
                if T * K > _MAX_TOPK_FLAT:
                    print(f"  [skip] {spec['name']}: T*K overflow", flush=True)
                    continue
                cases.append(
                    run_logits_case(
                        a.host,
                        a.port,
                        name=str(spec["name"]),
                        T=T,
                        H=H,
                        I=I,
                        E=E,
                        top_k=K,
                        mode=str(spec["mode"]),
                        group=int(spec.get("group", _ALIGN_BLOCK_M)),
                        seed=a.seed + T + E,
                        rtol=a.rtol,
                        atol=a.atol,
                        parallel="ep",
                        engine="hvx",
                        session=moe_sess,
                    )
                )

        # --- Smoke: small random logits (legacy) ---
        if "smoke" in only or "onetoken-ep" in only:
            if "onetoken-ep" in only or "smoke" in only:
                cases.append(
                    run_case(
                        a.host,
                        a.port,
                        name="Smoke_OneToken-EP",
                        T=1,
                        H=H,
                        I=I,
                        E=_DEFAULT_E,
                        top_k=min(KTOP, _DEFAULT_E),
                        parallel="ep",
                        engine="hvx",
                        seed=a.seed,
                        rtol=a.rtol,
                        atol=a.atol,
                        note="random logits",
                        session=moe_sess,
                    )
                )
        if "onetoken-hmx" in only:
            cases.append(
                run_case(
                    a.host,
                    a.port,
                    name="Smoke_OneToken-HMX",
                    T=1,
                    H=H,
                    I=I,
                    E=_DEFAULT_E,
                    top_k=min(KTOP, _DEFAULT_E),
                    parallel="serial",
                    engine="hmx",
                    seed=a.seed,
                    rtol=a.rtol,
                    atol=a.atol,
                    note="random logits HMX",
                    session=moe_sess,
                )
            )
        if "standard" in only:
            Ms = [int(x) for x in str(a.ms).split(",") if x.strip()]
            for m in Ms:
                if m < 1:
                    continue
                cases.append(
                    run_case(
                        a.host,
                        a.port,
                        name=f"Smoke_Standard-M{m}",
                        T=m,
                        H=H,
                        I=I,
                        E=_DEFAULT_E,
                        top_k=min(KTOP, _DEFAULT_E),
                        parallel="ep",
                        engine="hvx",
                        seed=a.seed + m,
                        rtol=a.rtol,
                        atol=a.atol,
                        note="random logits Standard",
                        session=moe_sess,
                    )
                )
    finally:
        moe_sess.close()

    n_fail = 0
    for c in cases:
        if c.get("error"):
            print(
                f"  FAIL {c['name']}: {c['error']}  "
                f"T={c.get('T')} E={c.get('E')} K={c.get('top_k')} "
                f"note={c.get('note', '')}",
                flush=True,
            )
            n_fail += 1
            continue
        status = "PASS" if c["ok"] else "FAIL"
        if not c["ok"]:
            n_fail += 1
        corr = c.get("corr", float("nan"))
        corr_s = f"{corr:.4f}" if corr == corr else "nan"
        print(
            f"  {status} {c['name']}  T={c.get('T')} E={c.get('E')} "
            f"K={c.get('top_k')} topk0={c.get('topk0')}  "
            f"max_abs={c['max_abs']:.4g} corr={corr_s}  "
            f"{c.get('note', '')}",
            flush=True,
        )

    print(
        f"[moe_test] {len(cases) - n_fail}/{len(cases)} passed",
        flush=True,
    )
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
