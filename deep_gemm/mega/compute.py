# Copyright (c) 2026, DeepSeek
"""Internal compute module: original MegaMoE Ascend C pipeline, local TP only."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from .. import _C

if TYPE_CHECKING:
    from torch import Tensor

    WeightPair = tuple[Tensor, Tensor]

BLOCK_N = 64


def _transform_weight_nz(t: Tensor) -> Tensor:
    shape = t.shape
    num_packed_cols = 16
    blocks = t.view(torch.uint8).reshape(
        *shape[:-2], shape[-2], shape[-1] // num_packed_cols, num_packed_cols)
    return blocks.transpose(-3, -2).contiguous().view(shape).view(t.dtype)


def _pad_rows(t: Tensor, rows: int) -> Tensor:
    missing = rows - t.size(-2)
    if missing <= 0:
        return t.contiguous()
    pad = torch.zeros(*t.shape[:-2], missing, t.shape[-1], dtype=t.dtype, device=t.device)
    return torch.cat((t, pad), dim=-2)


def _interleave_weights(t: Tensor) -> Tensor:
    dtype = t.dtype
    *batch, n, k = t.shape
    half = n // 2
    gran = BLOCK_N // 2
    assert n % 2 == 0
    num_n_blocks = (half + gran - 1) // gran
    padded_half = num_n_blocks * gran
    gate = _pad_rows(t[..., :half, :], padded_half).reshape(*batch, num_n_blocks, gran, k)
    up = _pad_rows(t[..., half:, :], padded_half).reshape(*batch, num_n_blocks, gran, k)
    return torch.stack((gate, up), dim=-3).reshape(*batch, num_n_blocks, BLOCK_N, k).view(dtype)


def _reshape_weights(t: Tensor) -> Tensor:
    *batch, n, k = t.shape
    assert n % BLOCK_N == 0
    return t.reshape(*batch, n // BLOCK_N, BLOCK_N, k)


def _scale_fp4_weight_sf(sf: Tensor) -> Tensor:
    exponent_bias = 6
    max_finite_exponent = 254
    exponent = sf.view(torch.uint8)
    valid = (exponent <= max_finite_exponent - exponent_bias) | (exponent == 255)
    if not valid.all().item():
        raise ValueError('FP4 weight scale exponent must be 0..248 or 255')
    exponent = torch.where(exponent == 255, exponent, exponent + exponent_bias)
    return exponent.contiguous().view(torch.int16)


def _normalize_pair(pair: WeightPair, name: str) -> WeightPair:
    weight, scale = pair
    if not isinstance(weight, torch.Tensor) or not isinstance(scale, torch.Tensor):
        raise TypeError(f'{name} must be a (weight, scale) tensor pair')
    if weight.dtype == torch.uint8:
        weight = weight.view(torch.int8)
    if weight.dtype != torch.int8:
        raise TypeError(f'{name} weight must be packed FP4 int8/uint8')
    scale = scale.contiguous()
    if scale.dtype == torch.uint8:
        scale = scale.view(torch.int16)
    elif scale.dtype == torch.int32:
        scale = scale.view(torch.int16)
    if scale.dtype != torch.int16:
        raise TypeError(f'{name} scale must be uint8 or packed int16/int32 E8M0')
    if weight.shape[:-2] != scale.shape[:-2] or weight.shape[-2] != scale.shape[-2]:
        raise ValueError(f'{name} weight/scale shape mismatch')
    if weight.shape[-1] * 2 != scale.shape[-1] * 64:
        raise ValueError(f'{name} weight K {weight.shape[-1] * 2} must match scale K {scale.shape[-1] * 64}')
    return weight.contiguous(), scale.contiguous()


def _transform_weights(l1_weights: WeightPair, l2_weights: WeightPair):
    l1_w, l1_sf = _normalize_pair(l1_weights, 'l1_weights')
    intermediate_hidden = l1_w.shape[-2] // 2
    l1_w = _interleave_weights(l1_w)
    l1_sf = _interleave_weights(l1_sf).transpose(-1, -2).contiguous()
    l1_w = _transform_weight_nz(l1_w)
    l1_sf = _scale_fp4_weight_sf(l1_sf)
    # Linear2 is disabled in the current kernel; keep its input opaque.
    return (l1_w, l1_sf), l2_weights, intermediate_hidden


def compute(
    x: Tensor,
    x_sf: Tensor,
    topk_idx: Tensor,
    topk_weights: Tensor,
    l1_weights: WeightPair,
    l2_weights: WeightPair,
    activation_clamp: float | None = None,
) -> Tensor:
    transformed_l1, transformed_l2, intermediate_hidden = _transform_weights(l1_weights, l2_weights)
    return _C._mega_moe_tp_compute(
        x, x_sf, topk_idx, topk_weights, transformed_l1, transformed_l2,
        intermediate_hidden, activation_clamp
    )
