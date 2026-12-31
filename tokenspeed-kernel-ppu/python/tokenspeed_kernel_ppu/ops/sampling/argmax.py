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

"""Greedy sampling from split logits on PPU."""

import torch
from tokenspeed_kernel_ppu._triton import tl, triton


@triton.jit
def _argmax_tiles_kernel(
    logits,
    tile_values,
    indices,
    columns,
    row_stride,
    col_stride,
    splits,
    index_stride,
    BLOCK: tl.constexpr,
    PARTIAL: tl.constexpr,
    REPEAT: tl.constexpr,
    WIDE_INDEX: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    base = logits + row * row_stride
    lane = tl.arange(0, BLOCK)
    index_type: tl.constexpr = tl.int64 if WIDE_INDEX else tl.int32
    best = tl.full((BLOCK,), -float("inf"), tl.float32)
    picked = tl.full((BLOCK,), columns, index_type)
    # Capping the number of splits bounds the temporary storage for large vocabularies.
    passes = tl.cdiv(tl.cdiv(columns, BLOCK) - split, splits) if REPEAT else 1
    for turn in range(passes):
        tile = split + turn * splits
        column = tile.to(index_type) * BLOCK + lane
        value = tl.load(
            base + column.to(tl.int64) * col_stride,
            mask=column < columns,
            other=-float("inf"),
        ).to(tl.float32)
        valid = (column < columns) & (value == value)
        take = valid & ((value > best) | ((value == best) & (column < picked)))
        picked = tl.where(take, column, picked)
        best = tl.where(take, value, best)
    maximum = tl.max(best, axis=0)
    token = tl.min(tl.where(best == maximum, picked, columns), axis=0)
    if PARTIAL:
        offset = row * splits + split
        tl.store(tile_values + offset, maximum)
        tl.store(indices + offset, token)
    else:
        tl.store(indices + row * index_stride, tl.where(token == columns, -1, token))


@triton.jit
def _argmax_merge_kernel(
    tile_values, tile_indices, out, splits, columns, out_stride, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, BLOCK)
    offset = row * splits + lane
    values = tl.load(tile_values + offset, mask=lane < splits, other=-float("inf"))
    indices = tl.load(tile_indices + offset, mask=lane < splits, other=columns)
    maximum = tl.max(values, axis=0)
    token = tl.min(tl.where(values == maximum, indices, columns), axis=0)
    tl.store(out + row * out_stride, tl.where(token == columns, -1, token))


def split_vocab_argmax(
    logits: torch.Tensor, *, out: torch.Tensor | None = None
) -> torch.Tensor:
    """Return the first maximum index per logits row, or -1 for all-NaN rows."""
    rows, columns = logits.shape
    if out is not None:
        if out.shape != (rows,):
            raise ValueError(
                f"out must have shape (M,)={(rows,)}, got {tuple(out.shape)}"
            )
        if out.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"out must be int32 or int64; got {out.dtype}")
        if out.device != logits.device:
            raise ValueError("out must be on the same device as logits")
        if rows > 1 and out.stride(0) == 0:
            raise ValueError("out must store an independent index for each row")
    if columns == 0:
        raise IndexError("argmax requires a nonempty vocabulary")
    if out is None:
        out = logits.new_empty(rows, dtype=torch.int64)
    wide_index = columns > torch.iinfo(torch.int32).max
    if wide_index and out.dtype == torch.int32:
        raise ValueError("this vocabulary requires int64 output indices")
    # A single row tile avoids scratch for narrow vocabularies. Wider rows share
    # their bandwidth across CTAs, including single-request graph replay.
    block = triton.next_power_of_2(columns) if columns <= 8192 else 4096
    tiles = triton.cdiv(columns, block)
    splits = min(tiles, 256)
    partial = splits > 1
    if partial:
        values = logits.new_empty((rows, splits), dtype=torch.float32)
        indices = logits.new_empty(
            (rows, splits), dtype=torch.int64 if wide_index else torch.int32
        )
    else:
        values = indices = out
    _argmax_tiles_kernel[(rows, splits)](
        logits,
        values,
        indices,
        columns,
        logits.stride(0),
        logits.stride(1),
        splits,
        out.stride(0),
        block,
        partial,
        tiles > splits,
        wide_index,
        num_warps=4,
    )
    if partial:
        _argmax_merge_kernel[(rows,)](
            values,
            indices,
            out,
            splits,
            columns,
            out.stride(0),
            triton.next_power_of_2(splits),
            num_warps=1,
        )
    return out
