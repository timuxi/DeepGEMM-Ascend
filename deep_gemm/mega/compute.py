# Copyright (c) 2026, DeepSeek
"""Internal compute module: local TP pure expert computation, no communication."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .. import _C

if TYPE_CHECKING:
    from torch import Tensor

    WeightPair = tuple[Tensor, Tensor]


def compute(
    x: Tensor,
    x_sf: Tensor,
    topk_idx: Tensor,
    topk_weights: Tensor,
    l1_weights: WeightPair,
    l2_weights: WeightPair,
    activation_clamp: float | None = None,
) -> Tensor:
    return _C._mega_moe_tp_compute(
        x, x_sf, topk_idx, topk_weights, l1_weights, l2_weights, activation_clamp
    )
