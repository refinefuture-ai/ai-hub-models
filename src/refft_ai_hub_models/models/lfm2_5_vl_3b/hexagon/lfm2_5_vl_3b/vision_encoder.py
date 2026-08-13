# Copyright 2026 REFFT authors.
"""Host SigLIP2-so400m + gelu projector for LFM2.5-VL-3B.

Debug path: numpy forward from the original VL safetensors (BF16), then
inject ``[Tv, 2048]`` rows into ``<image>`` slots before DSP prefill.
DSP ViT is not in this pack — flash SDPA in refft.hexagon.ops wants
``head_dim % 64 == 0`` and SigLIP2 is hd=72.

Single 512×512 tile → 32×32 patches → pixel-unshuffle ×2 → 256 tokens.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from lfm2_5_vl_3b.config import (
    HIDDEN,
    VISION_DOWNSAMPLE,
    VISION_HEADS,
    VISION_HIDDEN,
    VISION_LAYERS,
    VISION_LN_EPS,
    VISION_MEAN,
    VISION_PATCH,
    VISION_POS_GRID,
    VISION_STD,
    VISION_TILE,
)

_P = "model.vision_tower.vision_model."
_PR = "model.multi_modal_projector."


def gelu_erf(x: np.ndarray) -> np.ndarray:
    """HF ``gelu`` (projector)."""
    x = np.asarray(x, dtype=np.float32)
    return 0.5 * x * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def gelu_tanh(x: np.ndarray) -> np.ndarray:
    """HF ``gelu_pytorch_tanh`` (SigLIP2 MLP)."""
    x = np.asarray(x, dtype=np.float32)
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x**3)))


def layer_norm(
    x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = VISION_LN_EPS
) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * w + b


def bilinear_resize_hwc(src: np.ndarray, ht: int, wt: int) -> np.ndarray:
    """Resize [Hs, Ws, C] → [Ht, Wt, C] (bilinear, align_corners=False)."""
    hs, ws, c = src.shape
    if hs == ht and ws == wt:
        return src
    ys = (np.arange(ht, dtype=np.float32) + 0.5) * hs / ht - 0.5
    xs = (np.arange(wt, dtype=np.float32) + 0.5) * ws / wt - 0.5
    ys = np.clip(ys, 0.0, hs - 1.001)
    xs = np.clip(xs, 0.0, ws - 1.001)
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, hs - 1)
    x1 = np.minimum(x0 + 1, ws - 1)
    wy = (ys - y0).reshape(ht, 1, 1)
    wx = (xs - x0).reshape(1, wt, 1)
    ia = src[y0][:, x0]
    ib = src[y0][:, x1]
    ic = src[y1][:, x0]
    id_ = src[y1][:, x1]
    top = ia * (1.0 - wx) + ib * wx
    bot = ic * (1.0 - wx) + id_ * wx
    return top * (1.0 - wy) + bot * wy


def pixel_unshuffle(feat_hwc: np.ndarray, factor: int = VISION_DOWNSAMPLE) -> np.ndarray:
    """HF Lfm2VlMultiModalProjector.pixel_unshuffle: [1,H,W,C] → [1,H/f,W/f,C*f²]."""
    if feat_hwc.ndim != 3:
        raise ValueError(f"want [H,W,C] got {feat_hwc.shape}")
    h, w, c = feat_hwc.shape
    f = int(factor)
    if h % f or w % f:
        raise ValueError(f"spatial {h}x{w} not divisible by {f}")
    x = feat_hwc.reshape(h, w // f, f, c)
    x = x.transpose(1, 0, 2, 3)  # [W/f, H, f, C]
    x = x.reshape(w // f, h // f, f, f, c)
    x = x.transpose(1, 0, 2, 3, 4)  # [H/f, W/f, f, f, C]
    return x.reshape(h // f, w // f, c * f * f)


def load_ppm_or_image(path: str) -> np.ndarray:
    """RGB uint8 [H,W,3]. PPM needs no extra dep; PNG/JPEG uses PIL if present."""
    p = Path(path)
    raw = p.read_bytes()
    if raw[:2] == b"P6":
        header, _, body = raw.partition(b"\n")
        # skip comments
        rest = body
        while rest.startswith(b"#"):
            _, _, rest = rest.partition(b"\n")
        dims, _, rest = rest.partition(b"\n")
        maxv, _, rest = rest.partition(b"\n")
        w, h = (int(x) for x in dims.split())
        if int(maxv) != 255:
            raise ValueError(f"PPM maxval {maxv}")
        arr = np.frombuffer(rest[: w * h * 3], dtype=np.uint8).reshape(h, w, 3)
        return arr.copy()
    from PIL import Image

    return np.asarray(Image.open(path).convert("RGB"))


def write_stripe_ppm(path: str, size: int = VISION_TILE) -> str:
    """Write a red / green / blue vertical-stripe PPM for smoke tests."""
    h = w = int(size)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    third = w // 3
    img[:, :third] = (220, 32, 32)
    img[:, third : 2 * third] = (32, 200, 32)
    img[:, 2 * third :] = (32, 64, 220)
    header = f"P6\n{w} {h}\n255\n".encode("ascii")
    Path(path).write_bytes(header + img.tobytes())
    return path


def preprocess_tile(image_path: str, tile: int = VISION_TILE) -> np.ndarray:
    """Resize to tile×tile, normalize mean/std 0.5 → CHW float32 in [-1, 1]."""
    rgb = load_ppm_or_image(image_path)
    if rgb.shape[0] != tile or rgb.shape[1] != tile:
        try:
            from PIL import Image

            rgb = np.asarray(
                Image.fromarray(rgb).resize((tile, tile), Image.Resampling.BICUBIC)
            )
        except ImportError:
            # nearest-neighbor fallback
            ys = (np.arange(tile) * rgb.shape[0] // tile)
            xs = (np.arange(tile) * rgb.shape[1] // tile)
            rgb = rgb[ys][:, xs]
    x = rgb.astype(np.float32) / 255.0
    mean = np.array(VISION_MEAN, dtype=np.float32)
    std = np.array(VISION_STD, dtype=np.float32)
    x = (x - mean) / std
    return np.ascontiguousarray(x.transpose(2, 0, 1))  # CHW


def patchify(chw: np.ndarray, patch: int = VISION_PATCH) -> np.ndarray:
    """CHW → [N, 3*p*p] row-major patches."""
    c, h, w = chw.shape
    if h % patch or w % patch:
        raise ValueError(f"image {h}x{w} not divisible by patch {patch}")
    ph, pw = h // patch, w // patch
    x = chw.reshape(c, ph, patch, pw, patch)
    # HF convert_image_to_patches: [ph, pw, p, p, C] → [N, p*p*C]
    x = x.transpose(1, 3, 2, 4, 0)
    return x.reshape(ph * pw, patch * patch * c)


def _f32(pkg, name: str) -> np.ndarray:
    arr = pkg.f32(name) if hasattr(pkg, "f32") else None
    if arr is None:
        raise KeyError(name)
    return np.asarray(arr, dtype=np.float32)


def encode_tile(pkg, image_path: str) -> np.ndarray:
    """Return projector output ``[Tv, 2048]`` for one 512 tile (Tv=256)."""
    chw = preprocess_tile(image_path)
    patches = patchify(chw)  # [1024, 768]
    ph = pw = VISION_TILE // VISION_PATCH  # 32
    w_pe = _f32(pkg, _P + "embeddings.patch_embedding.weight")  # [1152, 768]
    b_pe = _f32(pkg, _P + "embeddings.patch_embedding.bias")
    x = patches @ w_pe.T + b_pe  # [1024, 1152]
    pos = _f32(pkg, _P + "embeddings.position_embedding.weight")  # [256, 1152]
    pos = pos.reshape(VISION_POS_GRID, VISION_POS_GRID, VISION_HIDDEN)
    pos = bilinear_resize_hwc(pos, ph, pw).reshape(ph * pw, VISION_HIDDEN)
    x = x + pos

    for li in range(VISION_LAYERS):
        p = f"{_P}encoder.layers.{li}."
        n1w = _f32(pkg, p + "layer_norm1.weight")
        n1b = _f32(pkg, p + "layer_norm1.bias")
        y = layer_norm(x, n1w, n1b)
        wq = _f32(pkg, p + "self_attn.q_proj.weight")
        bq = _f32(pkg, p + "self_attn.q_proj.bias")
        wk = _f32(pkg, p + "self_attn.k_proj.weight")
        bk = _f32(pkg, p + "self_attn.k_proj.bias")
        wv = _f32(pkg, p + "self_attn.v_proj.weight")
        bv = _f32(pkg, p + "self_attn.v_proj.bias")
        wo = _f32(pkg, p + "self_attn.out_proj.weight")
        bo = _f32(pkg, p + "self_attn.out_proj.bias")
        t, h = y.shape
        hd = h // VISION_HEADS
        q = (y @ wq.T + bq).reshape(t, VISION_HEADS, hd).transpose(1, 0, 2)
        k = (y @ wk.T + bk).reshape(t, VISION_HEADS, hd).transpose(1, 0, 2)
        v = (y @ wv.T + bv).reshape(t, VISION_HEADS, hd).transpose(1, 0, 2)
        att = np.matmul(q, k.transpose(0, 2, 1)) * (hd**-0.5)
        att = att - att.max(axis=-1, keepdims=True)
        att = np.exp(att)
        att = att / att.sum(axis=-1, keepdims=True)
        y = np.matmul(att, v).transpose(1, 0, 2).reshape(t, h)
        x = x + (y @ wo.T + bo)
        n2w = _f32(pkg, p + "layer_norm2.weight")
        n2b = _f32(pkg, p + "layer_norm2.bias")
        y = layer_norm(x, n2w, n2b)
        w1 = _f32(pkg, p + "mlp.fc1.weight")
        b1 = _f32(pkg, p + "mlp.fc1.bias")
        w2 = _f32(pkg, p + "mlp.fc2.weight")
        b2 = _f32(pkg, p + "mlp.fc2.bias")
        y = gelu_tanh(y @ w1.T + b1)
        x = x + (y @ w2.T + b2)

    pw_ = _f32(pkg, _P + "post_layernorm.weight")
    pb_ = _f32(pkg, _P + "post_layernorm.bias")
    x = layer_norm(x, pw_, pb_)
    feat = x.reshape(ph, pw, VISION_HIDDEN)
    feat = pixel_unshuffle(feat)  # [16, 16, 4608]
    flat = feat.reshape(-1, feat.shape[-1])
    w1 = _f32(pkg, _PR + "linear_1.weight")
    b1 = _f32(pkg, _PR + "linear_1.bias")
    w2 = _f32(pkg, _PR + "linear_2.weight")
    b2 = _f32(pkg, _PR + "linear_2.bias")
    y = gelu_erf(flat @ w1.T + b1)
    y = y @ w2.T + b2
    if y.shape[-1] != HIDDEN:
        raise ValueError(f"projector out {y.shape[-1]} != text H {HIDDEN}")
    return np.ascontiguousarray(y, dtype=np.float32)


def image_chat_text(text: str, n_vision: int) -> str:
    """Single-tile chat wrap: ``<|image_start|><image>×N<|image_end|>``."""
    return (
        f"<|startoftext|><|im_start|>user\n"
        f"<|image_start|>{'<image>' * int(n_vision)}<|image_end|>\n"
        f"{text}<|im_end|>\n<|im_start|>assistant\n"
    )


def image_prompt_ids(tokenizer_json: str, text: str, n_vision: int) -> list[int]:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(tokenizer_json)
    return list(tok.encode(image_chat_text(text, n_vision)).ids)
