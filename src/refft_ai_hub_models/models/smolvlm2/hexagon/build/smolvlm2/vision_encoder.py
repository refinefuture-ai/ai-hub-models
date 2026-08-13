# Copyright 2026 REFFT authors.
"""SmolVLM vision tower (host) — SigLIP-style ViT + pixel-shuffle connector.

**Role (Python debug path)**
  * Full ViT forward for performance / numeric debugging of the vision path.
  * Image *processing* prefers HuggingFace ``SmolVLMProcessor`` when available
    (resize, normalize, **image splitting**). Fallback: simple square resize.
  * DSP vision path: VISA Tile IR (``LAYER_NORM``, ``VMapOp.GELU``, non-causal
    ``SDPA_FLASH_FP16``) with **token chunking** (see ``vision_program.py``).
    Until the full ViT program is registered on device, host still injects
    tokens into text embed slots before DSP prefill.

**Contract**
  * Input: RGB image path(s) or CHW float32 in [-1, 1] (mean=std=0.5).
  * Output: f32 ``[Tv, text_hidden]`` (native 960) ready for
    :func:`embed_ids` ``<image>`` slot replacement.

Native twin: ``refft/native/hexagon/cmd/smolvlm/vision_encoder.*``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Numerics (HVX-friendly pure numpy; match native CPU reference)
# ---------------------------------------------------------------------------


def layer_norm(
    x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5
) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * w + b


def gelu(x: np.ndarray) -> np.ndarray:
    """tanh GELU approximation (HF / native parity target)."""
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x**3)))


def multi_head_attention(
    x: np.ndarray,
    wq: np.ndarray,
    bq: np.ndarray,
    wk: np.ndarray,
    bk: np.ndarray,
    wv: np.ndarray,
    bv: np.ndarray,
    wo: np.ndarray,
    bo: np.ndarray,
    n_heads: int,
) -> np.ndarray:
    """Bidirectional MHA (vision — no causal mask). x [T, H]."""
    t, h = x.shape
    hd = h // n_heads
    q = (x @ wq.T + bq).reshape(t, n_heads, hd).transpose(1, 0, 2)
    k = (x @ wk.T + bk).reshape(t, n_heads, hd).transpose(1, 0, 2)
    v = (x @ wv.T + bv).reshape(t, n_heads, hd).transpose(1, 0, 2)
    scale = 1.0 / math.sqrt(hd)
    att = np.matmul(q, k.transpose(0, 2, 1)) * scale
    att = att - att.max(axis=-1, keepdims=True)
    att = np.exp(att)
    att = att / att.sum(axis=-1, keepdims=True)
    y = np.matmul(att, v).transpose(1, 0, 2).reshape(t, h)
    return y @ wo.T + bo


def pixel_shuffle(x: np.ndarray, scale: int) -> np.ndarray:
    """[N=s*s*Tv, C] spatial grid → [Tv, C*s*s]."""
    n, c = x.shape
    side = int(math.sqrt(n))
    if side * side != n:
        raise ValueError(f"pixel_shuffle: N={n} not a square")
    if side % scale != 0:
        raise ValueError(f"pixel_shuffle: side={side} not divisible by {scale}")
    s = scale
    ns = side // s
    x = x.reshape(side, side, c)
    x = x.reshape(ns, s, ns, s, c).transpose(0, 2, 1, 3, 4)
    return x.reshape(ns * ns, s * s * c)


# ---------------------------------------------------------------------------
# Config slice (avoids circular import with modeling_smolvlm)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VisionGeometry:
    """Vision + connector geometry (SmolVLM2-500M defaults)."""

    vision_hidden: int = 768
    vision_layers: int = 12
    vision_heads: int = 12
    patch_size: int = 16
    image_size: int = 512
    scale_factor: int = 4  # pixel shuffle
    text_hidden: int = 960  # connector out = text hidden native
    image_mean: tuple[float, float, float] = (0.5, 0.5, 0.5)
    image_std: tuple[float, float, float] = (0.5, 0.5, 0.5)

    @property
    def patches_per_side(self) -> int:
        return self.image_size // self.patch_size

    @property
    def num_patches(self) -> int:
        return self.patches_per_side**2

    @property
    def vision_tokens_after_shuffle(self) -> int:
        s = self.patches_per_side // self.scale_factor
        return s * s

    @property
    def connector_in(self) -> int:
        return self.vision_hidden * (self.scale_factor**2)


def geometry_from_smolvlm_cfg(cfg: Any) -> VisionGeometry:
    return VisionGeometry(
        vision_hidden=int(cfg.vision_hidden),
        vision_layers=int(cfg.vision_layers),
        vision_heads=int(cfg.vision_heads),
        patch_size=int(cfg.patch_size),
        image_size=int(cfg.image_size),
        scale_factor=int(cfg.scale_factor),
        text_hidden=int(cfg.hidden),
    )


# ---------------------------------------------------------------------------
# Preprocess
# ---------------------------------------------------------------------------


def preprocess_simple(image_path: str, geo: VisionGeometry) -> np.ndarray:
    """Square resize + mean/std 0.5 → CHW float32. Debug fallback."""
    from PIL import Image

    img = Image.open(image_path).convert("RGB")
    img = img.resize((geo.image_size, geo.image_size), Image.Resampling.BILINEAR)
    x = np.asarray(img, dtype=np.float32) / 255.0
    mean = np.array(geo.image_mean, dtype=np.float32)
    std = np.array(geo.image_std, dtype=np.float32)
    x = (x - mean) / std
    return x.transpose(2, 0, 1)


def preprocess_hf_tiles(
    fp_repo: str,
    image_path: str,
    text: str = "Describe the image.",
) -> tuple[list[np.ndarray], Any]:
    """HF ``SmolVLMProcessor``: may return multiple 512 tiles (image splitting).

    Returns
    -------
    tiles
        List of CHW float32 crops (already normalized by HF when available).
    processor_out
        Raw processor batch (for debugging).
    """
    try:
        from PIL import Image
        from transformers import AutoProcessor  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "HF preprocess requires transformers+PIL in the active env "
            f"(e.g. conda torch): {exc}"
        ) from exc

    processor = AutoProcessor.from_pretrained(fp_repo)
    image = Image.open(image_path).convert("RGB")
    # Official chat template path when processor supports it.
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": text},
            ],
        }
    ]
    try:
        prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
        batch = processor(text=prompt, images=[image], return_tensors="np")
    except Exception:
        batch = processor(text=text, images=image, return_tensors="np")

    tiles: list[np.ndarray] = []
    if "pixel_values" in batch:
        pv = np.asarray(batch["pixel_values"])
        # Common shapes: [B, C, H, W] or [B, N_tiles, C, H, W]
        if pv.ndim == 4:
            tiles.append(pv[0].astype(np.float32))
        elif pv.ndim == 5:
            for i in range(pv.shape[1]):
                tiles.append(pv[0, i].astype(np.float32))
        else:
            raise ValueError(f"unexpected pixel_values ndim={pv.ndim}")
    else:
        raise ValueError("HF processor output missing pixel_values")
    return tiles, batch


# ---------------------------------------------------------------------------
# Encoder
# ---------------------------------------------------------------------------


class HostVisionEncoder:
    """Full host ViT + pixel-shuffle + modality projection (numpy).

    Weights loaded from the same safetensors package as the text decoder
    (``model.vision_model.*``, ``model.connector.modality_projection.proj``).
    """

    def __init__(self, pkg: Any, geo: VisionGeometry) -> None:
        self.geo = geo
        p = "model.vision_model."
        self.patch_w = pkg.f32(p + "embeddings.patch_embedding.weight")
        self.patch_b = pkg.f32(p + "embeddings.patch_embedding.bias")
        self.pos = pkg.f32(p + "embeddings.position_embedding.weight")
        self.layers = []
        for i in range(geo.vision_layers):
            b = f"{p}encoder.layers.{i}."
            self.layers.append(
                {
                    "ln1_w": pkg.f32(b + "layer_norm1.weight"),
                    "ln1_b": pkg.f32(b + "layer_norm1.bias"),
                    "ln2_w": pkg.f32(b + "layer_norm2.weight"),
                    "ln2_b": pkg.f32(b + "layer_norm2.bias"),
                    "q_w": pkg.f32(b + "self_attn.q_proj.weight"),
                    "q_b": pkg.f32(b + "self_attn.q_proj.bias"),
                    "k_w": pkg.f32(b + "self_attn.k_proj.weight"),
                    "k_b": pkg.f32(b + "self_attn.k_proj.bias"),
                    "v_w": pkg.f32(b + "self_attn.v_proj.weight"),
                    "v_b": pkg.f32(b + "self_attn.v_proj.bias"),
                    "o_w": pkg.f32(b + "self_attn.out_proj.weight"),
                    "o_b": pkg.f32(b + "self_attn.out_proj.bias"),
                    "fc1_w": pkg.f32(b + "mlp.fc1.weight"),
                    "fc1_b": pkg.f32(b + "mlp.fc1.bias"),
                    "fc2_w": pkg.f32(b + "mlp.fc2.weight"),
                    "fc2_b": pkg.f32(b + "mlp.fc2.bias"),
                }
            )
        self.post_w = pkg.f32(p + "post_layernorm.weight")
        self.post_b = pkg.f32(p + "post_layernorm.bias")
        # Connector may be PCQ — pkg.f32 dequants when scale present.
        self.conn_w = pkg.f32(
            "model.connector.modality_projection.proj.weight"
        )  # [H_text, C_in]

    def preprocess(self, image_path: str) -> np.ndarray:
        """Simple square preprocess (legacy / no HF)."""
        return preprocess_simple(image_path, self.geo)

    def encode_chw(self, image_chw: np.ndarray) -> np.ndarray:
        """Single tile CHW → f32 [Tv, text_hidden]."""
        geo = self.geo
        c, h, w = image_chw.shape
        if h != geo.image_size or w != geo.image_size:
            raise ValueError(
                f"encode expects {geo.image_size}x{geo.image_size}, got {h}x{w}"
            )
        ps = geo.patch_size
        gh, gw = h // ps, w // ps
        patches = (
            image_chw.reshape(c, gh, ps, gw, ps)
            .transpose(1, 3, 0, 2, 4)
            .reshape(gh * gw, c * ps * ps)
        )
        kw = self.patch_w.reshape(geo.vision_hidden, -1)
        x = patches @ kw.T + self.patch_b
        npos = x.shape[0]
        if self.pos.shape[0] < npos:
            raise ValueError(f"position embed {self.pos.shape[0]} < patches {npos}")
        x = x + self.pos[:npos]
        nh = geo.vision_heads
        for ly in self.layers:
            h1 = layer_norm(x, ly["ln1_w"], ly["ln1_b"])
            x = x + multi_head_attention(
                h1,
                ly["q_w"],
                ly["q_b"],
                ly["k_w"],
                ly["k_b"],
                ly["v_w"],
                ly["v_b"],
                ly["o_w"],
                ly["o_b"],
                nh,
            )
            h2 = layer_norm(x, ly["ln2_w"], ly["ln2_b"])
            x = x + (
                gelu(h2 @ ly["fc1_w"].T + ly["fc1_b"]) @ ly["fc2_w"].T + ly["fc2_b"]
            )
        x = layer_norm(x, self.post_w, self.post_b)
        x = pixel_shuffle(x, geo.scale_factor)
        # conn_w [text_hidden, connector_in]
        if self.conn_w.shape[1] != x.shape[1]:
            raise ValueError(
                f"connector in {self.conn_w.shape[1]} != shuffled {x.shape[1]}"
            )
        y = x @ self.conn_w.T
        if y.shape[1] != geo.text_hidden:
            # Allow quant/export slight width pad later at embed inject.
            pass
        return y.astype(np.float32)

    def encode(self, image_chw: np.ndarray) -> np.ndarray:
        """Alias for :meth:`encode_chw` (backward compatible)."""
        return self.encode_chw(image_chw)

    def encode_path(
        self,
        image_path: str,
        *,
        fp_repo: str | None = None,
        text: str = "Describe the image.",
        use_hf: bool = True,
    ) -> np.ndarray:
        """Image path → concatenated vision tokens ``[sum Tv, H_text]``.

        When ``use_hf`` and ``fp_repo`` set, uses HF processor (image splitting).
        Otherwise simple resize to ``image_size``.
        """
        tiles: list[np.ndarray]
        if use_hf and fp_repo:
            try:
                tiles, _ = preprocess_hf_tiles(fp_repo, image_path, text=text)
            except Exception as exc:
                print(
                    f"[smolvlm.vision] HF preprocess failed ({exc}); "
                    f"fallback simple resize",
                    flush=True,
                )
                tiles = [self.preprocess(image_path)]
        else:
            tiles = [self.preprocess(image_path)]
        outs = [self.encode_chw(t) for t in tiles]
        return np.concatenate(outs, axis=0)


def encode_prompt_with_vision(
    fp_repo: str,
    text: str,
    image_path: str | None,
    *,
    encode_text_fn,
) -> tuple[list[int], np.ndarray | None]:
    """Build token ids (+ optional vision features) for generate.

    Processing / chat template: HF when image is set; pure text falls back to
    ``encode_text_fn(fp_repo, text)`` (existing CLI tokenizer path).
    """
    if not image_path:
        return list(encode_text_fn(fp_repo, text)), None
    try:
        from PIL import Image
        from transformers import AutoProcessor  # type: ignore

        processor = AutoProcessor.from_pretrained(fp_repo)
        image = Image.open(image_path).convert("RGB")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": text},
                ],
            }
        ]
        prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
        batch = processor(text=prompt, images=[image], return_tensors="np")
        ids = [int(x) for x in np.asarray(batch["input_ids"]).reshape(-1)]
        return ids, None  # vision features re-encoded by HostVisionEncoder
    except Exception as exc:
        print(
            f"[smolvlm.vision] HF prompt failed ({exc}); "
            f"text-only encode + simple image",
            flush=True,
        )
        return list(encode_text_fn(fp_repo, text)), None
