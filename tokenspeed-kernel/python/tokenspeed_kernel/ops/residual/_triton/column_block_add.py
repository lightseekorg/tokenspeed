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

"""Portable Triton kernel for the in-place add into a column block."""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.platform import (
    CapabilityRequirement,
    current_platform,
    pdl_enabled,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures

_FLOAT_DTYPES = {torch.float16, torch.bfloat16, torch.float32}
_SIGNATURES = format_signatures(("target", "source"), "dense", _FLOAT_DTYPES)

# 16 x 128 tiles over 4 warps: 16 elements per thread, in 16-byte vectors.
_BLOCK_ROWS = 16
_BLOCK_COLS = 128


@triton.jit(do_not_specialize=["rows"])
def _column_block_add_kernel(
    target_ptr,
    source_ptr,
    rows,
    target_row_stride,
    source_row_stride,
    WIDTH: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    cols = tl.program_id(1) * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    mask = (row[:, None] < rows) & (cols[None, :] < WIDTH)
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    # Row offsets in int64 (a row stride need not be a model dimension); column offsets stay int32.
    target = target_ptr + (row * target_row_stride)[:, None] + cols[None, :]
    source = source_ptr + (row * source_row_stride)[:, None] + cols[None, :]
    # torch's add: both operands in FP32, one rounding to the target dtype.
    total = tl.load(target, mask=mask).to(tl.float32) + tl.load(source, mask=mask).to(
        tl.float32
    )
    tl.store(target, total.to(target_ptr.dtype.element_ty), mask=mask)


@register_kernel(
    "residual",
    "column_block_add",
    name="triton_column_block_add",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=_SIGNATURES,
    priority=Priority.PERFORMANT,
)
def triton_column_block_add(target: torch.Tensor, source: torch.Tensor) -> None:
    """Add ``source`` into ``target`` in place, one rounding per element.

    Args:
        target: GPU ``[rows, width]`` tensor with unit column stride, such as a
            column block of a wider tensor.
        source: GPU ``[rows, width]`` tensor of the same dtype with unit column
            stride.
    """
    rows, width = target.shape
    use_pdl = pdl_enabled() and current_platform().is_nvidia
    grid = (triton.cdiv(rows, _BLOCK_ROWS), triton.cdiv(width, _BLOCK_COLS))
    _column_block_add_kernel[grid](
        target,
        source,
        rows,
        target.stride(0),
        source.stride(0),
        WIDTH=width,
        BLOCK_ROWS=_BLOCK_ROWS,
        BLOCK_COLS=_BLOCK_COLS,
        ENABLE_PDL=use_pdl,
        num_warps=4,
        **({"launch_pdl": True} if use_pdl else {}),
    )
