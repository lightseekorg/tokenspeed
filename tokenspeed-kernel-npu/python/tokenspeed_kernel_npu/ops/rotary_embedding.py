# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Ascend rotary embedding operator."""

from __future__ import annotations

import torch
import torch_npu


def apply_rope(
    *,
    positions: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    head_size: int,
    cos_sin_cache: torch.Tensor,
    is_neox: bool = True,
    q_rope_out: torch.Tensor | None = None,
    k_rope_out: torch.Tensor | None = None,
) -> None:
    """Apply RoPE to Q and K, writing into outputs or the inputs in place."""
    if not positions.numel():
        return
    key_only = not q.numel()
    # aclnnRopeWithSinCosCache requires a nonempty query even for K-only RoPE.
    native_q = k.new_zeros((positions.numel(), head_size)) if key_only else q
    native_positions = positions
    cache = cos_sin_cache
    if cache.dtype != native_q.dtype:
        # Select live rows before casting: long-context tables can be hundreds
        # of MB, while a decode touches only a few positions. Local positions
        # address the selected table and preserve the original cast rounding.
        index = positions.reshape(-1)
        if index.dtype != torch.int64:
            index = index.to(torch.int64)
        cache = cache.index_select(0, index).to(native_q.dtype)
        native_positions = torch.arange(
            positions.numel(), device=positions.device, dtype=torch.int64
        ).reshape_as(positions)
    elif native_positions.dtype != torch.int64:
        # aclnnRopeWithSinCosCacheV2 only supports int64 positions.
        native_positions = native_positions.to(torch.int64)
    q_out, k_out = torch_npu.npu_mrope(
        native_positions,
        native_q,
        k,
        cache,
        head_size,
        mrope_section=[0, 0, 0],
        rotary_mode="half" if is_neox else "interleave",
    )
    if not key_only:
        (q if q_rope_out is None else q_rope_out).copy_(q_out)
    (k if k_rope_out is None else k_rope_out).copy_(k_out)


__all__ = ["apply_rope"]
