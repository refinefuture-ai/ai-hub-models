# Copyright 2026 REFFT authors.
"""LFM2.5-8B-A1B (LiquidAI Lfm2MoeForCausalLM) geometry.

Values are the HuggingFace ``config.json`` for the device export, cross-checked
against the native catalog ``cmd/lfm2_5_8b_a1b/config.h``. LFM2 is a *hybrid*
decoder: every layer is a token-mixer (short causal conv OR GQA attention)
followed by a feed-forward (dense SwiGLU on the first ``NUM_DENSE_LAYERS``,
sparse MoE thereafter). The final ``embedding_norm`` is applied once after all
layers (HF places it there, not on the embedding), and the LM head is tied to
the embedding table.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# --- Architecture constants (HF config.json / native config.h) --------------
VOCAB = 128000
HIDDEN = 2048
DENSE_INTERMEDIATE = 7168
MOE_INTERMEDIATE = 1792
NUM_LAYERS = 24
NUM_DENSE_LAYERS = 2  # layers [0, NUM_DENSE_LAYERS) use a dense SwiGLU FFN
NUM_EXPERTS = 32
TOP_K = 4
Q_HEADS = 32
KV_HEADS = 8
HEAD_DIM = 64  # HIDDEN / Q_HEADS
Q_PROJ_ROWS = Q_HEADS * HEAD_DIM  # 2048
KV_PROJ_ROWS = KV_HEADS * HEAD_DIM  # 512
CONV_L_CACHE = 3  # short causal depthwise conv kernel length
CONV_IN_PROJ_ROWS = 3 * HIDDEN  # 6144 -> split into (B, C, x)
RMS_EPS = 1.0e-5
ROPE_THETA = 5.0e6
NORM_TOPK_PROB = True
USE_EXPERT_BIAS = True
TIE_WORD_EMBEDDINGS = True
ROUTED_SCALING_FACTOR = 1.0

BOS_TOKEN_ID = 124894
EOS_TOKEN_ID = 124900  # <|im_end|>
PAD_TOKEN_ID = 124893

# config.json "layer_types": exact per-layer token-mixer choice.
LAYER_TYPES: tuple[str, ...] = (
    "conv",
    "conv",
    "full_attention",
    "conv",
    "conv",
    "conv",
    "full_attention",
    "conv",
    "conv",
    "conv",
    "full_attention",
    "conv",
    "conv",
    "conv",
    "full_attention",
    "conv",
    "conv",
    "conv",
    "full_attention",
    "conv",
    "conv",
    "full_attention",
    "conv",
    "conv",
)
assert len(LAYER_TYPES) == NUM_LAYERS

# Indices of the 6 attention layers, for quick reference: {2,6,10,14,18,21}.
ATTENTION_LAYERS: tuple[int, ...] = tuple(
    i for i, t in enumerate(LAYER_TYPES) if t == "full_attention"
)

# Prefill chunk size for attention/token-mixer; MoE *FusedMoEExperts still M==1
# (one token activates top_k; multi-token shared topk is a future product).
PREFILL_CHUNK = 128

# FusedMoE execution policy (Experts product paths; num_tokens must be 1):
#   prefill → kFusedMoE  (FusedOneTokenMoE_HMX_V73)
#   decode  → default HMX (same monomorph; M==1). Override with env:
#     LFM25_MOE_DECODE_ENGINE=hvx|hmx
#     LFM25_MOE_DECODE_PARALLEL=ep|serial|tp  (hvx only; hmx forces serial)
# Decode default matches single-HTP production (HVX-EP). Dual HTP must use the
# same engine/parallel; only Program adds DeviceCollective for TP residual.
MOE_PREFILL_ENGINE = "hmx"
MOE_PREFILL_PARALLEL = "serial"
MOE_DECODE_ENGINE = "hvx"
MOE_DECODE_PARALLEL = "ep"


def is_attention(layer: int) -> bool:
    """True if ``layer`` is a full_attention token-mixer (else short conv)."""
    return LAYER_TYPES[layer] == "full_attention"


def is_moe(layer: int) -> bool:
    """True if ``layer`` uses the sparse MoE FFN (else dense SwiGLU)."""
    return layer >= NUM_DENSE_LAYERS


# "Who are you?" with the LFM2.5 chat template, pre-tokenized with the real
# tokenizer.json (bos=124894, <|im_start|>=124899, <|im_end|>=124900). Used only
# as a last resort when no tokenizer is importable at run time.
DEFAULT_PROMPT_IDS: tuple[int, ...] = (
    124894,
    124899,
    5922,
    207,
    16907,
    437,
    509,
    39,
    124900,
    207,
    124899,
    63514,
    207,
)


@dataclass(frozen=True)
class Lfm25Config:
    """Live config object mirroring the module constants above.

    Kept as a dataclass (rather than only module globals) so the orchestration
    can pass one value around and so a future variant can override a field
    without editing call sites.
    """

    vocab: int = VOCAB
    hidden: int = HIDDEN
    dense_intermediate: int = DENSE_INTERMEDIATE
    moe_intermediate: int = MOE_INTERMEDIATE
    n_layers: int = NUM_LAYERS
    n_dense_layers: int = NUM_DENSE_LAYERS
    n_experts: int = NUM_EXPERTS
    top_k: int = TOP_K
    prefill_chunk: int = PREFILL_CHUNK
    moe_prefill_engine: str = MOE_PREFILL_ENGINE
    moe_prefill_parallel: str = MOE_PREFILL_PARALLEL
    moe_decode_engine: str = MOE_DECODE_ENGINE
    moe_decode_parallel: str = MOE_DECODE_PARALLEL
    q_heads: int = Q_HEADS
    kv_heads: int = KV_HEADS
    head_dim: int = HEAD_DIM
    conv_l_cache: int = CONV_L_CACHE
    rms_eps: float = RMS_EPS
    rope_theta: float = ROPE_THETA
    norm_topk_prob: bool = NORM_TOPK_PROB
    use_expert_bias: bool = USE_EXPERT_BIAS
    tie_word_embeddings: bool = TIE_WORD_EMBEDDINGS
    routed_scaling_factor: float = ROUTED_SCALING_FACTOR
    eos_token_id: int = EOS_TOKEN_ID
    bos_token_id: int = BOS_TOKEN_ID
    pad_token_id: int = PAD_TOKEN_ID
    layer_types: tuple[str, ...] = field(default=LAYER_TYPES)

    @property
    def q_width(self) -> int:
        return self.q_heads * self.head_dim

    @property
    def kv_width(self) -> int:
        return self.kv_heads * self.head_dim

    @property
    def group(self) -> int:
        return self.q_heads // self.kv_heads

    @property
    def conv_in_proj_rows(self) -> int:
        return 3 * self.hidden

    def is_attention(self, layer: int) -> bool:
        return self.layer_types[layer] == "full_attention"

    def is_moe(self, layer: int) -> bool:
        return layer >= self.n_dense_layers

    def attention_layers(self) -> list[int]:
        return [i for i, t in enumerate(self.layer_types) if t == "full_attention"]

    @staticmethod
    def from_env() -> Lfm25Config:
        """Build config with optional env overrides for MoE engine A/B.

        * ``LFM25_MOE_DECODE_ENGINE`` — ``hmx`` (default) or ``hvx``
        * ``LFM25_MOE_DECODE_PARALLEL`` — ``serial`` / ``ep`` / ``tp``
        * ``LFM25_MOE_PREFILL_ENGINE`` / ``LFM25_MOE_PREFILL_PARALLEL`` — same
        """
        import os

        def _get(name: str, default: str) -> str:
            raw = os.environ.get(name, "").strip().lower()
            return raw if raw else default

        dec_eng = _get("LFM25_MOE_DECODE_ENGINE", MOE_DECODE_ENGINE)
        dec_par = _get("LFM25_MOE_DECODE_PARALLEL", MOE_DECODE_PARALLEL)
        if dec_eng == "hmx":
            # HMX monomorph is rank0-only serial.
            dec_par = "serial"
        pre_eng = _get("LFM25_MOE_PREFILL_ENGINE", MOE_PREFILL_ENGINE)
        pre_par = _get("LFM25_MOE_PREFILL_PARALLEL", MOE_PREFILL_PARALLEL)
        if pre_eng == "hmx":
            pre_par = "serial"
        return Lfm25Config(
            moe_prefill_engine=pre_eng,
            moe_prefill_parallel=pre_par,
            moe_decode_engine=dec_eng,
            moe_decode_parallel=dec_par,
        )
