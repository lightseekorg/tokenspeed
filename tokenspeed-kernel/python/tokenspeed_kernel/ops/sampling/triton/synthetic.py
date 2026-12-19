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

"""Synthetic-acceptance verify outputs and inverse-CDF target draws."""

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.platform import CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures
from tokenspeed_kernel.thirdparty.triton.vllm_gumbel import _uniform64


@triton.jit(
    do_not_specialize=["row_stride", "step_stride", "col_stride"],
    do_not_specialize_on_alignment=[
        "row_stride",
        "step_stride",
        "col_stride",
    ],
)
def _synthetic_target_partials(
    probs,
    lengths,
    tile_mass,
    row_stride,
    step_stride,
    col_stride,
    V: tl.constexpr,
    PAD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    columns = tile * BLOCK + tl.arange(0, BLOCK)
    length = tl.load(lengths + row).to(tl.int64)
    base = probs + row * row_stride + (length - 1) * step_stride
    p = tl.load(
        base + columns.to(tl.int64) * col_stride,
        columns < V,
        other=0.0,
    ).to(tl.float64)
    tl.store(tile_mass + row * PAD + tile, tl.sum(p, axis=0))


@triton.jit(
    do_not_specialize=["row_stride", "step_stride", "col_stride", "slot_stride"],
    do_not_specialize_on_alignment=[
        "row_stride",
        "step_stride",
        "col_stride",
        "slot_stride",
    ],
)
def _synthetic_target_reduce(
    probs,
    lengths,
    slots,
    seeds,
    frontiers,
    tile_mass,
    out,
    row_stride,
    step_stride,
    col_stride,
    slot_stride,
    V: tl.constexpr,
    TILES: tl.constexpr,
    PAD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    length = tl.load(lengths + row).to(tl.int64)
    slot = tl.load(slots + row * slot_stride).to(tl.int64)
    seed = tl.load(seeds + slot)
    position = tl.load(frontiers + slot).to(tl.int64) + length
    u = _uniform64(seed, position, tl.zeros((), dtype=tl.uint32))

    tile = tl.arange(0, PAD)
    tile_mask = tile < TILES
    masses = tl.load(tile_mass + row * PAD + tile, tile_mask, other=0.0)
    total = tl.sum(masses, axis=0)
    target = u * total
    tile_cum = tl.cumsum(masses, axis=0)
    tile_pre = tile_cum - masses
    # Pick the earliest positive-mass tile whose cumulative mass crosses target.
    tile_hit = tile_mask & (masses > 0.0) & (tile_cum > target)
    chosen_tile = tl.min(tl.where(tile_hit, tile, TILES), axis=0)
    last_tile = tl.max(tl.where(tile_mask & (masses > 0.0), tile, 0), axis=0)
    win_tile = tl.where(chosen_tile < TILES, chosen_tile, last_tile)
    prefix = tl.sum(tl.where(tile == win_tile, tile_pre, 0.0), axis=0)
    rem = tl.maximum(target - prefix, 0.0)

    columns = win_tile * BLOCK + tl.arange(0, BLOCK)
    col_mask = columns < V
    base = probs + row * row_stride + (length - 1) * step_stride
    p = tl.load(base + columns.to(tl.int64) * col_stride, col_mask, other=0.0).to(
        tl.float64
    )
    col_cum = tl.cumsum(p, axis=0)
    col_hit = col_mask & (p > 0.0) & (col_cum > rem)
    chosen_col = tl.min(tl.where(col_hit, columns, V), axis=0)
    last_col = tl.max(tl.where(col_mask & (p > 0.0), columns, 0), axis=0)
    token = tl.where(chosen_col < V, chosen_col, last_col)
    tl.store(out + row, token.to(tl.int64))


@register_kernel(
    "sampling",
    "synthetic_targets",
    name="triton_synthetic_targets",
    solution="triton",
    signatures=format_signatures("probs", "dense", {torch.float32}),
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    priority=Priority.PERFORMANT,
)
def triton_synthetic_targets(probs, lengths, slots, seeds, frontiers):
    """Draw synthetic target tokens via a two-pass FP64 inverse-CDF scan.

    Args:
        probs: FP32 ``[rows, width, vocab]`` filtered target probabilities.
        lengths: ``[rows]`` acceptance lengths in ``[1, width]``.
        slots: ``[rows]`` request-pool indices in target row order.
        seeds: Pool-indexed int64 request seeds.
        frontiers: Pool-indexed accepted input lengths before this forward.

    Returns:
        Int64 ``[rows]`` sampled target token IDs. Zero-probability tokens
        cannot win.
    """
    rows, _, vocab = probs.shape
    block = 2048
    tiles = triton.cdiv(vocab, block)
    pad = max(64, triton.next_power_of_2(tiles))
    tile_mass = torch.empty((rows, pad), device=probs.device, dtype=torch.float64)
    out = torch.empty(rows, device=probs.device, dtype=torch.int64)
    if rows:
        _synthetic_target_partials[(rows, tiles)](
            probs,
            lengths,
            tile_mass,
            *probs.stride(),
            V=vocab,
            PAD=pad,
            BLOCK=block,
            num_warps=4,
        )
        _synthetic_target_reduce[(rows,)](
            probs,
            lengths,
            slots,
            seeds,
            frontiers,
            tile_mass,
            out,
            *probs.stride(),
            slots.stride(0),
            V=vocab,
            TILES=tiles,
            PAD=pad,
            BLOCK=block,
            num_warps=4,
        )
    return out


# A mixed batch commits its decode rows from slices at its first decode
# request; one binary serves every offset.
@triton.jit(do_not_specialize_on_alignment=["candidates", "targets", "lengths"])
def _write_synthetic_outputs(
    candidates,
    targets,
    lengths,
    predict,
    accept_index,
    accept_length,
    candidates_stride,
    targets_stride,
    WIDTH: tl.constexpr,
    TARGET_ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    length = tl.minimum(tl.load(lengths + row).to(tl.int32), WIDTH)
    if TARGET_ROWS:
        target = tl.load(targets + row * targets_stride + length - 1)
    else:
        target = tl.load(targets + row * targets_stride)
    prefix = col < length - 1
    draft = tl.load(candidates + row * candidates_stride + col + 1, prefix, 0)
    token = tl.where(prefix, draft, tl.where(col == length - 1, target, 0))
    live = col < WIDTH
    tl.store(predict + row * WIDTH + col, token.to(predict.dtype.element_ty), live)
    index = tl.where(col < length, row * WIDTH + col, -1)
    tl.store(
        accept_index + row * WIDTH + col, index.to(accept_index.dtype.element_ty), live
    )
    tl.store(accept_length + row, (length - 1).to(accept_length.dtype.element_ty))


def write_synthetic_outputs(
    candidates, targets, lengths, predict, accept_index, accept_length
):
    rows, width = candidates.shape
    _write_synthetic_outputs[(rows,)](
        candidates,
        targets,
        lengths,
        predict,
        accept_index,
        accept_length,
        candidates.stride(0),
        targets.stride(0),
        WIDTH=width,
        TARGET_ROWS=targets.ndim == 2,
        BLOCK=triton.next_power_of_2(width),
    )
