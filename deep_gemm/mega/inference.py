# Copyright (c) 2026, DeepSeek
"""Public TP MegaMoE interface backed by compute and reduce-scatter modules."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .compute import compute as _compute
from .reduce_scatter import reduce_scatter as _reduce_scatter

if TYPE_CHECKING:
    from torch import Tensor
    from torch.distributed import ProcessGroup

    WeightPair = tuple[Tensor, Tensor]


def mega_moe_tp(
    x: Tensor,
    x_sf: Tensor,
    topk_idx: Tensor,
    topk_weights: Tensor,
    l1_weights: WeightPair,
    l2_weights: WeightPair,
    group: ProcessGroup,
    *,
    activation_clamp: float | None = None,
    output: Tensor | None = None,
) -> Tensor:
    """Run TP MegaMoE end to end.

    Internally calls the local pure-computation module and then the reduce-scatter module.
    Inputs:
      x: FP8 E4M3 [T, H] on NPU.
      x_sf: E8M0 scale bytes [T, H/32] uint8, or packed int16 [T, H/64] / int32 [T, H/128].
      topk_idx: int64 [T, K], -1 ignores the route, otherwise [0, E).
      topk_weights: FP32 [T, K].
      l1_weights/l2_weights: raw ND local TP weight shards (packed FP4 E2M1).
        l1 weight [E, 2*I_local, H/2] int8/uint8, l2 weight [E, H, I_local/2] int8/uint8;
        scales are E8M0 bytes of shape [E, N, K/32] (uint8 or packed int16/int32).
    Internal compute is an Ascend C device kernel (deep_gemm/include/deep_gemm/mega_moe_tp.hpp).
    Returns BF16 [T / TP, H] after token-dimension SUM reduce-scatter.
    """
    partial_y = _compute(
        x,
        x_sf,
        topk_idx,
        topk_weights,
        l1_weights,
        l2_weights,
        activation_clamp,
    )
    return _reduce_scatter(partial_y, group, output)
