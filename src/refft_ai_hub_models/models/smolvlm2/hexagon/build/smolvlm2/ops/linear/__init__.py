# Copyright 2026 REFFT authors.
"""SmolVLM-local Linear stack (HMX MMA + DeepK dual-ACC + HVX TP + pack/layout).

Depends only on :mod:`refft.visa`. Never imports ``refft.hexagon.ops`` or ``visa_ops``.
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
    resolve_hmx_nchunk,
)
from .hvx_u8i4_tp import (  # noqa: F401
    MAX_LAUNCH_THREADS,
    LinearHvxU8I4Tp,
    emit_linear_u8i4_pair_async,
    emit_linear_u8i4_tp,
    shard_n_tiles,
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
    "MAX_LAUNCH_THREADS",
    "shard_n_tiles",
    "LinearHvxU8I4Tp",
    "emit_linear_u8i4_tp",
    "emit_linear_u8i4_pair_async",
]
