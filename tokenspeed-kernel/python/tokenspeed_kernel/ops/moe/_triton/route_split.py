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

"""One pass over a packed FP32 router + routed projection: contiguous FP32 logits and the routed latent."""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton

_BLOCK = 1024


@triton.jit
def _route_split_kernel(
    packed,
    logits,
    latent,
    EXPERTS: tl.constexpr,
    LATENT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Copy one block of one row: router columns stay FP32, latent columns round once."""
    width: tl.constexpr = EXPERTS + LATENT
    row = tl.program_id(0).to(tl.int64)
    column = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    in_row = column < width
    value = tl.load(packed + row * width + column, mask=in_row)
    tl.store(logits + row * EXPERTS + column, value, mask=column < EXPERTS)
    tl.store(
        latent + row * LATENT + (column - EXPERTS),
        value.to(latent.dtype.element_ty),
        mask=in_row & (column >= EXPERTS),
    )


def split_route_projections(
    packed: torch.Tensor, experts: int, latent_dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split a contiguous FP32 ``[rows, experts + latent]`` projection in one launch.

    Args:
        packed: FP32 router logits followed by the FP32 routed latent, per row.
        experts: Router columns at the start of each row.
        latent_dtype: Dtype the routed latent rounds to (round to nearest even).

    Returns:
        ``(logits, latent)``: contiguous FP32 ``[rows, experts]`` and contiguous
        ``[rows, latent]`` in ``latent_dtype``.
    """
    if packed.dtype != torch.float32 or packed.ndim != 2 or not packed.is_contiguous():
        raise ValueError("the packed projection must be a contiguous FP32 [rows, N]")
    rows, width = packed.shape
    logits = packed.new_empty((rows, experts))
    latent = torch.empty(
        (rows, width - experts), dtype=latent_dtype, device=packed.device
    )
    if rows:
        _route_split_kernel[(rows, triton.cdiv(width, _BLOCK))](
            packed,
            logits,
            latent,
            EXPERTS=experts,
            LATENT=width - experts,
            BLOCK=_BLOCK,
        )
    return logits, latent
