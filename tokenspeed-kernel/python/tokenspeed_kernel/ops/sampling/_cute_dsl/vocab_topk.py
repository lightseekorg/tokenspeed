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

"""Exact vocabulary top-k with GVR on fixed-width tiles."""

import torch
from tokenspeed_kernel._optional import has_optional_package
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.sampling.triton.vocab_topk import (
    _ordered_key16,
    _ordered_key32,
)
from tokenspeed_kernel.platform import ArchVersion, CapabilityRequirement, pdl_enabled
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures

# 16 score bits and 15 reversed column bits fit in a positive int32.
_MAX_TILE = 1 << 15
# Use shorter FP32 tiles: at 32K columns the extra cutoff scan makes tall
# batches substantially slower for some allocation alignments on SM103.
_MAX_FP32_TILE = 28 * 1024
_REFINE_BLOCK = 1024


@triton.jit
def _score(logits, offset, valid, scale, SCALE: tl.constexpr):
    x = tl.load(logits + offset, valid, other=0.0)
    if SCALE:
        x = (x.to(tl.float32) * scale).to(logits.dtype.element_ty)
    return x


@triton.jit(do_not_specialize=["scale"])
def _encode_vocab_keys(
    logits,
    keys,
    starts,
    ends,
    stride_l,
    scale,
    COLUMNS: tl.constexpr,
    TILE: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tile_row = tl.program_id(0).to(tl.int64) // tl.cdiv(TILE, BLOCK)
    block = tl.program_id(0) % tl.cdiv(TILE, BLOCK)
    row = tile_row // tl.cdiv(COLUMNS, TILE)
    tile = tile_row % tl.cdiv(COLUMNS, TILE)
    lane = block * BLOCK + tl.arange(0, BLOCK)
    col = tile * TILE + lane
    value = _score(
        logits, row * stride_l + col, (lane < TILE) & (col < COLUMNS), scale, SCALE
    )
    if logits.dtype.element_ty == tl.float32:
        # All 24-bit integers are exactly representable in FP32. GVR selects
        # the high bits; only the cutoff bin can need the remaining eight.
        encoded_key = (_ordered_key32(value).to(tl.uint32) >> 8).to(tl.float32)
    else:
        packed = (_ordered_key16(value) << 15) | (32767 - lane)
        # Map the 31-bit key monotonically into finite, normal FP32 numbers.
        # The bias keeps even adjacent keys around zero distinct under fast math.
        centered = packed - 0x40000000
        bits = (tl.abs(centered) + 0x20000000) | (centered.to(tl.uint32) & 0x80000000)
        encoded_key = bits.to(tl.uint32).to(tl.float32, bitcast=True)
    tl.store(keys + tile_row * TILE + lane, encoded_key, lane < TILE)
    if block == 0:
        tl.store(starts + tile_row, 0)
        tl.store(ends + tile_row, tl.minimum(TILE, COLUMNS - tile * TILE).to(tl.int32))


@triton.jit(do_not_specialize=["scale"])
def _refine_vocab_cutoff(
    logits,
    indices,
    keys,
    counts,
    candidates,
    stride_l,
    scale,
    COLUMNS: tl.constexpr,
    TILE: tl.constexpr,
    SCALE: tl.constexpr,
    PICKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    blocks = tl.cdiv(TILE, BLOCK)
    program = tl.program_id(0).to(tl.int64)
    tile_row = program // blocks
    row = tile_row // tl.cdiv(COLUMNS, TILE)
    tile = tile_row % tl.cdiv(COLUMNS, TILE)
    rank = tl.arange(0, PICKS)
    chosen = tl.load(indices + tile_row * PICKS + rank)
    chosen_keys = tl.load(
        keys + tile_row * TILE + chosen, chosen >= 0, other=float("inf")
    )
    pivot = tl.min(chosen_keys, 0)
    lane = (program % blocks) * BLOCK + tl.arange(0, BLOCK)
    col = tile * TILE + lane
    valid = (lane < TILE) & (col < COLUMNS)
    prefix = tl.load(keys + tile_row * TILE + lane, valid, other=-1.0)
    matches = valid & (prefix == pivot)
    count = tl.sum(matches.to(tl.int32), 0)
    tl.store(counts + program, count)
    if count > 0:
        value = _score(logits, row * stride_l + col, matches, scale, SCALE)
        value_key = _ordered_key32(value).to(tl.uint32)
        # Bits below the cutoff prefix, then lowest local column first.
        key = ((value_key & 255).to(tl.int32) << 15) | (32767 - lane.to(tl.int32))
        if PICKS < BLOCK:
            best = tl.topk(tl.where(matches, key, -1), PICKS)
        else:
            # Keeping the whole block needs no local sort.
            best = tl.where(matches, key, -1)
        tl.store(candidates + program * PICKS + rank, best)


@triton.jit
def _resolve_vocab_cutoff(
    keys,
    counts,
    candidates,
    local,
    row,
    TILES: tl.constexpr,
    TILE: tl.constexpr,
    TILES_PAD: tl.constexpr,
    PICKS: tl.constexpr,
    BLOCKS: tl.constexpr,
    BLOCKS_PAD: tl.constexpr,
):
    tile = tl.arange(0, TILES_PAD)
    tile_row = row * TILES + tile
    live = tile < TILES
    ids = tl.reshape(local, (TILES_PAD, PICKS))
    selected = live[:, None] & (ids >= 0)
    high = tl.load(keys + tile_row[:, None] * TILE + ids, selected, other=float("inf"))
    tied = selected & (high == tl.min(high, 1)[:, None])
    block_ids = tl.arange(0, BLOCKS_PAD)
    count = tl.load(
        counts + tile_row[:, None] * BLOCKS + block_ids[None, :],
        live[:, None] & (block_ids[None, :] < BLOCKS),
        other=0,
    )
    # When GVR selected every member of the cutoff bin, its IDs are exact.
    replace = live & (tl.sum(count, 1) > tl.sum(tied.to(tl.int32), 1))
    if tl.max(replace.to(tl.int32), 0):
        if BLOCKS * PICKS < TILE:
            slot = tl.arange(0, BLOCKS_PAD * PICKS)
            index = tile_row[:, None] * BLOCKS + slot[None, :] // PICKS
            mask = replace[:, None] & (slot[None, :] // PICKS < BLOCKS)
            nonempty = tl.load(counts + index, mask, other=0) > 0
            choices = tl.load(
                candidates + index * PICKS + slot[None, :] % PICKS,
                nonempty,
                other=-1,
            )
            best = tl.topk(choices, PICKS)
        else:
            # A block keeps every lane at this size. Merge its list into the
            # running top-k instead of compiling one tile-wide sorting network.
            lane = tl.arange(0, PICKS)
            best = tl.full((TILES_PAD, PICKS), -1, tl.int32)
            for block in tl.range(0, BLOCKS):
                index = tile_row[:, None] * BLOCKS + block
                nonempty = tl.load(counts + index, replace[:, None], other=0) > 0
                choices = tl.load(
                    candidates + index * PICKS + lane[None, :], nonempty, other=-1
                )
                merged = tl.reshape(tl.join(best, choices), (TILES_PAD, 2 * PICKS))
                best = tl.topk(merged, PICKS)
        best = 32767 - (best & 32767)
        rank = tl.maximum(tl.cumsum(tied.to(tl.int32), 1) - 1, 0)
        ids = tl.where(replace[:, None] & tied, tl.gather(best, rank, 1), ids)
    return tl.reshape(ids, (TILES_PAD * PICKS,))


@triton.jit(do_not_specialize=["scale", "vocab_start"])
def _pack_vocab_topk(
    logits,
    indices,
    keys,
    counts,
    candidates,
    out,
    stride_l,
    stride_o,
    scale,
    vocab_start,
    COLUMNS: tl.constexpr,
    TILE: tl.constexpr,
    SCALE: tl.constexpr,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
    PICKS: tl.constexpr,
    SLOTS: tl.constexpr,
    BLOCKS: tl.constexpr,
    BLOCKS_PAD: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    slot = tl.arange(0, SLOTS)
    tiles = tl.cdiv(COLUMNS, TILE)
    valid = slot < tiles * PICKS
    local = tl.load(indices + row * tiles * PICKS + slot, valid, other=-1)
    if logits.dtype.element_ty == tl.float32 and PICKS < TILE:
        local = _resolve_vocab_cutoff(
            keys,
            counts,
            candidates,
            local,
            row,
            tiles,
            TILE,
            SLOTS // PICKS,
            PICKS,
            BLOCKS,
            BLOCKS_PAD,
        )
    col = (slot // PICKS) * TILE + local
    valid = valid & (local >= 0) & (col < COLUMNS)
    value = _score(logits, row * stride_l + col, valid, scale, SCALE)
    if logits.dtype.element_ty == tl.float32:
        value_key = _ordered_key32(value)
    else:
        value_key = _ordered_key16(value).to(tl.int64)
    key = (value_key << 24) | (0xFFFFFF - col)
    best = tl.topk(tl.where(valid, key, -1), K_PAD)
    winners = 0xFFFFFF - (best & 0xFFFFFF).to(tl.int32)
    rank = tl.arange(0, K_PAD)
    value = _score(logits, row * stride_l + winners, rank < K, scale, SCALE)
    tl.store(out + row * stride_o + rank, value.to(tl.float32), rank < K)
    tl.store(
        out + row * stride_o + K + rank,
        (vocab_start + winners).to(tl.float32),
        rank < K,
    )


def _supports_gvr_vocab_workload(m: int, n: int, k: int) -> bool:
    """Keep small workloads on Triton to avoid regressions seen in SM103 sweeps."""
    return m * n >= (1 << 20)


@register_kernel(
    "sampling",
    "vocab_shard_topk",
    name="cute_dsl_gvr_vocab_shard_topk",
    solution="cute_dsl",
    signatures=format_signatures(
        "logits", "dense", {torch.float16, torch.bfloat16, torch.float32}
    ),
    # GVR's Blackwell/Rubin prefill engine serves SM 10.0, 10.3 and 10.7
    # (matching DSA's GVR top-k); Hopper stays on Triton.
    capability=CapabilityRequirement(
        vendors=frozenset({"nvidia"}),
        min_arch_version=ArchVersion(10, 0),
        max_arch_version=ArchVersion(10, 7),
    ),
    traits={
        "n_min": {8192},
        # Keep k <= 8 on Triton by SM103 sweeps, and cap at GVR's validated
        # k <= 2048 envelope (larger k falls back to Triton).
        "k_min": {9},
        "k_max": {2048},
        "mnk_problem_filter": frozenset({_supports_gvr_vocab_workload}),
        "halo_out": {False},
        "softcap": {False},
        "softcap_form": {None},
        "values_out": {False},
        "vocab_mask": {False},
    },
    availability=lambda: has_optional_package("cutlass"),
    priority=Priority.SPECIALIZED,
)
def cute_dsl_gvr_vocab_shard_topk(
    logits: torch.Tensor,
    k: int,
    logit_scale: float | None,
    vocab_start: int,
    out: torch.Tensor,
    *,
    softcap: float | None,
    softcap_form: str | None,
    vocab_mask: torch.Tensor | None,
    values_out: torch.Tensor | None,
    halo_out: torch.Tensor | None,
) -> None:
    """Write each row's ``k`` best scaled scores and global IDs using GVR.

    Args:
        logits: ``[M, N]`` 16-bit or fp32 shard logits with unit column stride.
        k: Candidates kept per row (``1 <= k <= N``).
        logit_scale: Optional multiplier applied before selection and rounded to
            the logits' dtype.
        vocab_start: Global vocabulary ID of shard column 0.
        out: ``[M, 2 * k]`` fp32 destination with unit column stride receiving
            descending values followed by global token IDs (lowest column first
            among equal values).
        softcap: Must be None (softcapping stays on Triton).
        softcap_form: Must be None.
        vocab_mask: Must be None (masked selection stays on Triton).
        values_out: Must be None (full-logit outputs stay on Triton).
        halo_out: Must be None.
    """
    from tokenspeed_kernel.thirdparty.cute_dsl.gvr_topk import (
        gvr_topk_decode_self_sampling_host as host,
    )
    from tokenspeed_kernel.thirdparty.cute_dsl.gvr_topk.workspace import gvr_workspace

    rows, columns = logits.shape
    if any(
        arg is not None
        for arg in (softcap, softcap_form, vocab_mask, values_out, halo_out)
    ):
        raise ValueError("GVR vocabulary top-k requires uncapped, unmasked pair output")
    if not 1 <= k <= columns <= (1 << 24) or logits.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        raise ValueError(
            "GVR vocabulary top-k takes FP16, BF16 or FP32 logits, 1 <= k <= columns <= 2**24"
        )
    if (
        logits.stride(1) != 1
        or out.stride(1) != 1
        or out.shape != (rows, 2 * k)
        or out.dtype != torch.float32
        or out.device != logits.device
    ):
        raise ValueError(
            "GVR vocabulary top-k needs unit column strides and fp32 [rows, 2*k] output on the logits device"
        )
    if not rows:
        return
    max_tile = _MAX_FP32_TILE if logits.dtype == torch.float32 else _MAX_TILE
    tiles = triton.cdiv(columns, max_tile)
    tile = triton.cdiv(triton.cdiv(columns, tiles), 4) * 4
    k_pad = triton.next_power_of_2(k)
    # GVR writes multiples of four; local selection need not exceed a tile.
    picks = min(max(4, k_pad), triton.next_power_of_2(tile))
    pdl = pdl_enabled()
    host.warmup_fixed_prefill(logits.get_device(), tile, picks, pdl=pdl)
    keys = torch.empty((rows * tiles, tile), device=logits.device, dtype=torch.float32)
    indices = torch.empty(
        (rows * tiles, picks), device=logits.device, dtype=torch.int32
    )
    starts = torch.empty((rows * tiles,), dtype=torch.int32, device=logits.device)
    ends = torch.empty_like(starts)
    scale = 1.0 if logit_scale is None else float(logit_scale)
    _encode_vocab_keys[(rows * tiles * triton.cdiv(tile, 512),)](
        logits,
        keys,
        starts,
        ends,
        logits.stride(0),
        scale,
        columns,
        tile,
        logit_scale is not None,
        512,
    )
    host.run_prefill(
        keys,
        starts,
        ends,
        indices,
        max_row_len=tile,
        workspace=gvr_workspace(logits.device),
        pdl=pdl,
    )
    refine_block = max(_REFINE_BLOCK, picks)
    blocks = triton.cdiv(tile, refine_block)
    counts = candidates = None
    if logits.dtype == torch.float32 and picks < tile:
        groups = rows * tiles * blocks
        counts = torch.empty((groups,), dtype=torch.int32, device=logits.device)
        candidates = torch.empty(
            (groups, picks), dtype=torch.int32, device=logits.device
        )
        _refine_vocab_cutoff[(groups,)](
            logits,
            indices,
            keys,
            counts,
            candidates,
            logits.stride(0),
            scale,
            columns,
            tile,
            logit_scale is not None,
            picks,
            refine_block,
        )
    _pack_vocab_topk[(rows,)](
        logits,
        indices,
        keys,
        counts,
        candidates,
        out,
        logits.stride(0),
        out.stride(0),
        scale,
        vocab_start,
        columns,
        tile,
        logit_scale is not None,
        k,
        k_pad,
        picks,
        triton.next_power_of_2(tiles) * picks,
        blocks,
        triton.next_power_of_2(blocks),
    )
