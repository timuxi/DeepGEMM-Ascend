# Copyright (c) 2026, DeepSeek
"""Internal reduce-scatter module: sum partial outputs across the TP group."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

if TYPE_CHECKING:
    from torch import Tensor
    from torch.distributed import ProcessGroup


def reduce_scatter(partial_y: Tensor, group: ProcessGroup, output: Tensor | None = None) -> Tensor:
    if partial_y.dim() != 2:
        raise ValueError(f"partial_y must be 2D [T, H], got shape {tuple(partial_y.shape)}")
    if partial_y.dtype != torch.bfloat16:
        raise ValueError(f"partial_y must be BF16, got {partial_y.dtype}")
    if not partial_y.is_contiguous():
        partial_y = partial_y.contiguous()
    tp_size = dist.get_world_size(group)
    tokens, hidden = partial_y.shape
    if tokens == 0 or tokens % tp_size != 0:
        raise ValueError(f"partial_y rows ({tokens}) must be positive and divisible by TP size ({tp_size})")
    expected_shape = (tokens // tp_size, hidden)
    if output is None:
        output = torch.empty(expected_shape, dtype=partial_y.dtype, device=partial_y.device)
    elif tuple(output.shape) != expected_shape or output.dtype != partial_y.dtype or not output.is_contiguous():
        raise ValueError(f"output must be contiguous BF16 {expected_shape}, got {tuple(output.shape)} {output.dtype}")
    work = dist.reduce_scatter_tensor(
        output,
        partial_y,
        op=dist.ReduceOp.SUM,
        group=group,
        async_op=False,
    )
    if work is not None:
        work.wait()
    return output
