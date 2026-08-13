# Copyright 2026 REFFT authors.
"""Qwen3-local Linear stack (HMX MMA + HVX TP + pack/layout).

Depends only on :mod:`refft.visa`. Copied and specialized from
``refft.hexagon.ops.linear`` so Qwen3 never imports ``refft.hexagon.ops`` or ``visa_ops``.
"""

from refft.visa import HMX_ACC_ROWS, HMX_AH_KTILE_BYTES  # noqa: F401

from .hmx_u8i4_deepk import (  # noqa: F401
    emit_linear_gate_up_u8i4_deepk,
    emit_linear_qkv_u8i4_deepk,
    emit_linear_u8i4_deepk_dualacc,
    prefill_linear_deepk_enabled,
)
from .hmx_u8i4_mma import (  # noqa: F401
    LinearHmxU8I4Mma,
    LinearHmxU8I4MmaDecode,
    emit_linear_gate_up_u8i4,
    emit_linear_gate_up_u8i4_decode,
    emit_linear_qkv_u8i4,
    emit_linear_qkv_u8i4_decode,
    emit_linear_u8i4_mma,
    emit_linear_u8i4_mma_decode,
    plan_optimal_nchunk,
    resolve_hmx_nchunk,
)
from .hvx_u8i4_tp import (  # noqa: F401
    MAX_LAUNCH_THREADS,
    LinearChainStep,
    LinearHvxU8I4Tp,
    dual_buffer_bytes,
    emit_linear_u8i4_chain,
    emit_linear_u8i4_pair_async,
    emit_linear_u8i4_tp,
    emit_xop_prefetch,
    first_strip_bytes,
    shard_n_tiles,
    shared_slot_half_bytes,
)
from .layout import (  # noqa: F401
    WH_TILE,
    WH_TILE_BYTES,
    ah_act_bytes,
    ah_band_bytes,
    deepk_tail_bytes,
    epilogue_sideband_bytes,
    fused_ah_out_elems,
    weight_page_bytes,
    wh_column_strip_bytes,
    wh_pure_bytes,
)
from .pack import (  # noqa: F401
    make_ah_act_io,
    pack_planar_to_ah_host,
)

__all__ = [
    "WH_TILE",
    "WH_TILE_BYTES",
    "HMX_ACC_ROWS",
    "HMX_AH_KTILE_BYTES",
    "wh_pure_bytes",
    "wh_column_strip_bytes",
    "epilogue_sideband_bytes",
    "ah_act_bytes",
    "ah_band_bytes",
    "deepk_tail_bytes",
    "fused_ah_out_elems",
    "weight_page_bytes",
    "pack_planar_to_ah_host",
    "make_ah_act_io",
    "LinearHmxU8I4Mma",
    "LinearHmxU8I4MmaDecode",
    "emit_linear_u8i4_mma",
    "emit_linear_u8i4_mma_decode",
    "emit_linear_qkv_u8i4",
    "emit_linear_qkv_u8i4_decode",
    "emit_linear_gate_up_u8i4",
    "emit_linear_gate_up_u8i4_decode",
    "prefill_linear_deepk_enabled",
    "emit_linear_u8i4_deepk_dualacc",
    "emit_linear_qkv_u8i4_deepk",
    "emit_linear_gate_up_u8i4_deepk",
    "resolve_hmx_nchunk",
    "plan_optimal_nchunk",
    "MAX_LAUNCH_THREADS",
    "shard_n_tiles",
    "dual_buffer_bytes",
    "first_strip_bytes",
    "shared_slot_half_bytes",
    "LinearHvxU8I4Tp",
    "LinearChainStep",
    "emit_linear_u8i4_tp",
    "emit_linear_u8i4_chain",
    "emit_linear_u8i4_pair_async",
    "emit_xop_prefetch",
]
