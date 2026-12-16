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

"""Synthetic-acceptance verify outputs in one launch."""

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.sampling.triton._pdl import (
    pdl_launch_options,
    wait_for_predecessor,
)
from tokenspeed_kernel.platform import CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures
from tokenspeed_kernel.thirdparty.triton.vllm_gumbel import gumbel_noise


@triton.jit(
    do_not_specialize=["row_stride", "step_stride", "col_stride", "slot_stride"],
    do_not_specialize_on_alignment=[
        "row_stride",
        "step_stride",
        "col_stride",
        "slot_stride",
    ],
)
def _synthetic_target_partials(
    probs,
    lengths,
    slots,
    seeds,
    frontiers,
    partial_scores,
    partial_ids,
    row_stride,
    step_stride,
    col_stride,
    slot_stride,
    V: tl.constexpr,
    TILES: tl.constexpr,
    BLOCK: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    wait_for_predecessor(enable_pdl)
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    columns = tile * BLOCK + tl.arange(0, BLOCK)
    length = tl.load(lengths + row).to(tl.int64)
    slot = tl.load(slots + row * slot_stride).to(tl.int64)
    seed = tl.load(seeds + slot)
    position = tl.load(frontiers + slot).to(tl.int64) + length
    base = probs + row * row_stride + (length - 1) * step_stride
    p = tl.load(
        base + columns.to(tl.int64) * col_stride,
        columns < V,
        other=0.0,
    )
    scores = tl.log(p) + gumbel_noise(seed, position, columns)
    score = tl.max(scores, 0)
    token = tl.min(
        tl.where((columns < V) & (p > 0) & (scores == score), columns, 2147483647),
        0,
    )
    tl.store(partial_scores + row * TILES + tile, score)
    tl.store(partial_ids + row * TILES + tile, token)


@triton.jit
def _synthetic_target_reduce(
    partial_scores,
    partial_ids,
    out,
    TILES: tl.constexpr,
    PAD: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    wait_for_predecessor(enable_pdl)
    row = tl.program_id(0).to(tl.int64)
    tile = tl.arange(0, PAD)
    scores = tl.load(
        partial_scores + row * TILES + tile, tile < TILES, other=-float("inf")
    )
    ids = tl.load(partial_ids + row * TILES + tile, tile < TILES, other=2147483647)
    best = tl.max(scores, 0)
    token = tl.min(tl.where(scores == best, ids, 2147483647), 0)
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
    rows, _, vocab = probs.shape
    block = 1024
    tiles = triton.cdiv(vocab, block)
    partial_scores = torch.empty(
        (rows, tiles), device=probs.device, dtype=torch.float32
    )
    partial_ids = torch.empty((rows, tiles), device=probs.device, dtype=torch.int32)
    out = torch.empty(rows, device=probs.device, dtype=torch.int64)
    enable_pdl, launch_options = pdl_launch_options()
    if rows:
        _synthetic_target_partials[(rows, tiles)](
            probs,
            lengths,
            slots,
            seeds,
            frontiers,
            partial_scores,
            partial_ids,
            *probs.stride(),
            slots.stride(0),
            V=vocab,
            TILES=tiles,
            BLOCK=block,
            enable_pdl=enable_pdl,
            **launch_options,
        )
        _synthetic_target_reduce[(rows,)](
            partial_scores,
            partial_ids,
            out,
            TILES=tiles,
            PAD=triton.next_power_of_2(tiles),
            enable_pdl=enable_pdl,
            **launch_options,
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
    enable_pdl: tl.constexpr,
):
    wait_for_predecessor(enable_pdl)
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
    enable_pdl, launch_options = pdl_launch_options()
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
        enable_pdl=enable_pdl,
        **launch_options,
    )
