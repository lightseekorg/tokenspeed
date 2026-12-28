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
from tokenspeed_kernel.ops.sampling._deferred_target import (
    DEFERRED_TARGET_UNCUT,
    DeferredTargetProbs,
)
from tokenspeed_kernel.platform import CapabilityRequirement, pdl_enabled
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures
from tokenspeed_kernel.thirdparty.triton.vllm_gumbel import exp_noise

_DEFERRED_UNCUT = tl.constexpr(DEFERRED_TARGET_UNCUT)


# Keep ``logits_ptr`` and ``logits_row_stride`` alignment-specialized so
# deferred BF16/FP16 logit reads vectorize to 128-bit loads; keep variable
# batch/width strides and 1D pointers unspecialized to avoid recompilation.
@triton.jit(
    do_not_specialize=[
        "row_stride",
        "step_stride",
        "col_stride",
        "slot_stride",
        "width",
    ],
    do_not_specialize_on_alignment=[
        "row_stride",
        "step_stride",
        "col_stride",
        "slot_stride",
        "width",
        "row_state_ptr",
        "row_stats_ptr",
    ],
)
def _synthetic_target_partials(
    probs,
    lengths,
    slots,
    seeds,
    frontiers,
    logits_ptr,
    row_state_ptr,
    row_stats_ptr,
    partial_scores,
    partial_ids,
    row_stride,
    step_stride,
    col_stride,
    slot_stride,
    logits_row_stride,
    width,
    vocab_size: tl.constexpr,
    tiles: tl.constexpr,
    block_size: tl.constexpr,
    contiguous_cols: tl.constexpr,
    has_deferred: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    tile_start = tile * block_size
    columns = tile_start + tl.arange(0, block_size)
    mask = columns < vocab_size
    length = tl.load(lengths + row).to(tl.int64)
    if has_deferred:
        flat_row = row * width + (length - 1)
        state = tl.load(row_state_ptr + flat_row)
        if state >= 0:
            in_tile = (
                (state < vocab_size)
                & (state >= tile_start)
                & (state < tile_start + block_size)
            )
            score_out = tl.where(in_tile, 1.0, -float("inf")).to(tl.float32)
            id_out = tl.where(in_tile, state, 2147483647).to(tl.int32)
            tl.store(partial_scores + row * tiles + tile, score_out)
            tl.store(partial_ids + row * tiles + tile, id_out)
            if enable_pdl:
                tl.extra.cuda.gdc_launch_dependents()
            return
        if state == _DEFERRED_UNCUT:
            stats_base = flat_row * 3
            gshift = tl.load(row_stats_ptr + stats_base)
            inv_t = tl.load(row_stats_ptr + stats_base + 1)
            inv_sum = tl.load(row_stats_ptr + stats_base + 2)
            x = tl.load(
                logits_ptr + flat_row * logits_row_stride + columns.to(tl.int64),
                mask=mask,
                other=-float("inf"),
                eviction_policy="evict_first",
            ).to(tl.float32)
            has_mass = inv_sum == inv_sum
            zero_inv_t = inv_t == 0.0
            p = tl.where(
                mask,
                tl.where(
                    has_mass,
                    tl.where(
                        (x != -float("inf")) | zero_inv_t,
                        tl.exp2((x - gshift) * inv_t) * inv_sum,
                        0.0,
                    ),
                    float("nan"),
                ),
                0.0,
            ).to(tl.float32)
        else:
            base = probs + row * row_stride + (length - 1) * step_stride
            if contiguous_cols:
                col_offsets = columns.to(tl.int64)
            else:
                col_offsets = columns.to(tl.int64) * col_stride
            p = tl.load(
                base + col_offsets,
                mask,
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
    else:
        base = probs + row * row_stride + (length - 1) * step_stride
        if contiguous_cols:
            col_offsets = columns.to(tl.int64)
        else:
            col_offsets = columns.to(tl.int64) * col_stride
        p = tl.load(
            base + col_offsets,
            mask,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
    # Top-k / top-p masked distributions leave most tiles zero; skip RNG work.
    if tl.max(p, 0) <= 0.0:
        tl.store(partial_scores + row * tiles + tile, -float("inf"))
        tl.store(partial_ids + row * tiles + tile, 2147483647)
        if enable_pdl:
            tl.extra.cuda.gdc_launch_dependents()
        return
    slot = tl.load(slots + row * slot_stride).to(tl.int64)
    seed = tl.load(seeds + slot)
    position = tl.load(frontiers + slot).to(tl.int64) + length
    # argmax_i (log(p_i) - log(E_i)) == argmax_i (p_i / E_i) for E_i ~ Exp(1).
    scores = tl.where(p > 0.0, p / exp_noise(seed, position, columns), -1.0)
    score = tl.max(scores, 0)
    token = tl.min(
        tl.where(
            mask & (p > 0.0) & (scores == score),
            columns,
            2147483647,
        ),
        0,
    )
    tl.store(partial_scores + row * tiles + tile, score)
    tl.store(partial_ids + row * tiles + tile, token)
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit(do_not_specialize_on_alignment=["partial_scores", "partial_ids", "out"])
def _synthetic_target_reduce(
    partial_scores,
    partial_ids,
    out,
    tiles: tl.constexpr,
    pad_tiles: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    tile = tl.arange(0, pad_tiles)
    scores = tl.load(
        partial_scores + row * tiles + tile, tile < tiles, other=-float("inf")
    )
    ids = tl.load(partial_ids + row * tiles + tile, tile < tiles, other=2147483647)
    best = tl.max(scores, 0)
    token = tl.min(tl.where(scores == best, ids, 2147483647), 0)
    tl.store(out + row, token.to(tl.int64))
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@register_kernel(
    "sampling",
    "synthetic_targets",
    name="triton_synthetic_targets",
    solution="triton",
    signatures=format_signatures("probs", "dense", {torch.float32}),
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    priority=Priority.PERFORMANT,
)
def triton_synthetic_targets(
    probs: torch.Tensor,
    lengths: torch.Tensor,
    slots: torch.Tensor,
    seeds: torch.Tensor,
    frontiers: torch.Tensor,
    *,
    deferred_target: DeferredTargetProbs | None = None,
) -> torch.Tensor:
    """Draw synthetic cutoff targets with optional deferred softmax evaluation.

    Uses 1024-token tiles (4 warps) with PDL handoffs when enabled, keeping
    sparse zero-tile skips tight for filtered rows while vectorizing deferred
    logit reads.

    Args:
        probs: FP32 ``[rows, width, vocab]`` target probabilities (filtered
            rows only when ``deferred_target`` is provided).
        lengths: ``[rows]`` int32 acceptance lengths in ``[1, width]``.
        slots: ``[rows]`` request-pool indices in target row order.
        seeds: Pool-indexed int64 request seeds.
        frontiers: Pool-indexed accepted input lengths before this forward.
        deferred_target: Optional deferred target descriptors for uncut and
            greedy rows.

    Returns:
        Int64 ``[rows]`` sampled target token IDs.
    """
    rows, width, vocab = probs.shape
    block = 1024
    num_warps = 4
    tiles = triton.cdiv(vocab, block)
    partial_scores = torch.empty(
        (rows, tiles), device=probs.device, dtype=torch.float32
    )
    partial_ids = torch.empty((rows, tiles), device=probs.device, dtype=torch.int32)
    out = torch.empty(rows, device=probs.device, dtype=torch.int64)
    if rows:
        use_pdl = pdl_enabled()
        pdl_kw = {"launch_pdl": True} if use_pdl else {}
        has_deferred = deferred_target is not None
        if has_deferred:
            logits_ptr = deferred_target.logits
            row_state_ptr = deferred_target.row_state
            row_stats_ptr = deferred_target.row_stats
            logits_row_stride = deferred_target.logits.stride(0)
        else:
            logits_ptr = probs
            row_state_ptr = lengths
            row_stats_ptr = partial_scores
            logits_row_stride = 0
        _synthetic_target_partials[(rows, tiles)](
            probs,
            lengths,
            slots,
            seeds,
            frontiers,
            logits_ptr,
            row_state_ptr,
            row_stats_ptr,
            partial_scores,
            partial_ids,
            *probs.stride(),
            slots.stride(0),
            logits_row_stride,
            width,
            vocab_size=vocab,
            tiles=tiles,
            block_size=block,
            contiguous_cols=probs.stride(2) == 1,
            has_deferred=has_deferred,
            enable_pdl=use_pdl,
            num_warps=num_warps,
            **pdl_kw,
        )
        _synthetic_target_reduce[(rows,)](
            partial_scores,
            partial_ids,
            out,
            tiles=tiles,
            pad_tiles=triton.next_power_of_2(tiles),
            enable_pdl=use_pdl,
            **pdl_kw,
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
