# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the LICENSE file
# of https://github.com/fla-org/flash-linear-attention (v0.5.1); vendored here
# with dual-index in-place state-pool addressing added for the flat KV cache.

"""Triton KDA recurrent decode, verify, and split pre-convolution ring update kernels."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from tokenspeed_kernel.ops.conv._triton.ring import retained_conv1d_update

if TYPE_CHECKING:
    from tokenspeed_kernel.ops.attention.kda import KdaQkvRing


def fused_kda_verify_conv_update(
    qkv_raw: torch.Tensor,
    conv_w: torch.Tensor,
    read_indices: torch.Tensor,
    *,
    live_indices: torch.Tensor,
    qkv_ring: KdaQkvRing,
    record_slots: torch.Tensor,
    page_count: int,
    num_heads: int,
    head_dim: int,
    draft_token_num: int,
    query_start_loc: torch.Tensor,
    bias: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    block_c: int = 512,
    num_warps: int = 4,
) -> torch.Tensor:
    """Compute KDA verify convolution over its execution-slot ring."""
    channels = 3 * num_heads * head_dim
    if qkv_raw.shape[-1] != channels or conv_w.shape != (channels, 4):
        raise ValueError(f"KDA verify convolution needs {channels} channels and 4 taps")
    if conv_w.dtype != qkv_raw.dtype:
        raise ValueError(f"conv_w must have dtype {qkv_raw.dtype}, got {conv_w.dtype}")
    return retained_conv1d_update(
        qkv_raw,
        conv_w,
        read_indices,
        live_indices=live_indices,
        ring=qkv_ring.rows,
        ring_heads=qkv_ring.heads,
        record_slots=record_slots,
        page_count=page_count,
        conv_state=None,
        activation="silu",
        draft_token_num=draft_token_num,
        query_start_loc=query_start_loc,
        bias=bias,
        out=out,
        block_c=block_c,
        num_warps=num_warps,
    )
