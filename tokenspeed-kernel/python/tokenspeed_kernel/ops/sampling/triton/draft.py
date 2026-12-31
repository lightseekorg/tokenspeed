# SPDX-License-Identifier: MIT AND Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 LightSeek Foundation
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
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

"""Tiled Gumbel sampling and direct normalized proposal writes."""

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.sampling.draft import (
    DRAFT_SAMPLE_BLOCK,
    DraftGreedyWorkspace,
    DraftSampleWorkspace,
)
from tokenspeed_kernel.ops.sampling.triton.rejection import DRAFT_SAMPLE_OFFSET_SALT
from tokenspeed_kernel.ops.sampling.triton.vocab_topk import _ordered_key32
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

_DRAFT_SALT = tl.constexpr(DRAFT_SAMPLE_OFFSET_SALT)


@triton.jit
def _draft_logits(
    logits,
    bias,
    row,
    columns,
    mask,
    row_stride,
    col_stride,
    bias_row_stride,
    bias_col_stride,
    ALIGNED_ROWS: tl.constexpr,
):
    start = row * row_stride
    if ALIGNED_ROWS:
        start = tl.multiple_of(start, 8)
    values = tl.load(
        logits + start + columns.to(tl.int64) * col_stride,
        mask,
        other=float("-inf"),
    )
    if bias is not None:
        bias_start = row * bias_row_stride
        if ALIGNED_ROWS:
            bias_start = tl.multiple_of(bias_start, 8)
        correction = tl.load(
            bias + bias_start + columns.to(tl.int64) * bias_col_stride,
            mask,
            other=0,
        ).to(values.dtype)
        values = (values.to(tl.float32) + correction.to(tl.float32)).to(values.dtype)
    return values.to(tl.float32)


@triton.jit(
    do_not_specialize=[
        "row_stride",
        "col_stride",
        "bias_row_stride",
        "bias_col_stride",
        "step",
        "offset_scale",
        "bs",
    ]
)
def _draft_sample_partials(
    logits,
    bias,
    slots,
    temperature,
    top_k,
    seeds,
    valid_lengths,
    round_offsets,
    partials,
    partial_ids,
    row_stride,
    col_stride,
    bias_row_stride,
    bias_col_stride,
    step,
    offset_scale,
    bs,
    PACKED_STEP: tl.constexpr,
    V: tl.constexpr,
    TILES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    columns = tile * BLOCK + tl.arange(0, BLOCK)
    mask = columns < V
    request = row if PACKED_STEP else row % bs
    slot = tl.load(slots + request).to(tl.int64)
    temp = tl.maximum(tl.load(temperature + slot), 1.0e-20)
    greedy = tl.load(top_k + slot) == 1
    values = _draft_logits(
        logits,
        bias,
        row,
        columns,
        mask,
        row_stride,
        1 if PACKED_STEP else col_stride,
        bias_row_stride,
        1 if PACKED_STEP else bias_col_stride,
        ALIGNED_ROWS=False,
    )
    scaled = values / temp
    bad = (
        tl.sum((mask & ((scaled != scaled) | (scaled == float("inf")))).to(tl.int32), 0)
        > 0
    )
    maximum = tl.max(scaled, 0)
    safe_maximum = tl.where(maximum == float("-inf"), 0.0, maximum)
    total = tl.sum(tl.exp(scaled - safe_maximum), 0)
    if greedy:
        scores = tl.where(mask & (values == values), values, float("-inf"))
    else:
        seed = tl.load(seeds + slot).to(tl.int64)
        block_step = tl.full((), 0, tl.int64) if PACKED_STEP else row // bs
        if round_offsets is None:
            position = tl.load(valid_lengths + slot).to(tl.int64)
            offset = position * offset_scale + _DRAFT_SALT + step + block_step
        else:
            offset = tl.where(
                slot == 0, 0, tl.load(round_offsets + request) + step + block_step
            )
        mixed_seed = tl.randint(seed, offset)
        uniform = tl.maximum(tl.rand(mixed_seed, columns), 1.0e-7)
        scores = tl.where(mask, scaled - tl.log(-tl.log(uniform)), float("-inf"))
    score = tl.max(scores, 0)
    eligible = mask
    if greedy:
        eligible = eligible & (values == values)
    token = tl.min(tl.where(eligible & (scores == score), columns, 2147483647), 0)
    base = (row * TILES + tile) * 3
    tl.store(partials + base, tl.where(bad, float("nan"), maximum))
    tl.store(partials + base + 1, total)
    tl.store(partials + base + 2, score)
    tl.store(partial_ids + row * TILES + tile, token)


def _embedding_args(table, dest):
    return table, dest, table.shape[0], table.stride(), dest.stride()


@triton.jit
def _gather_embedding(token, row, embedding, RANK: tl.constexpr):
    table, dest, vocab, src_stride, dst_stride = embedding
    token = tl.minimum(tl.maximum(token, 0), vocab - 1).to(tl.int64)
    cols = tl.arange(0, triton.next_power_of_2(RANK)).to(tl.int64)
    src = table + token * src_stride[0] + cols * src_stride[1]
    dst = dest + row * dst_stride[0] + cols * dst_stride[1]
    tl.store(dst, tl.load(src, cols < RANK, 0), cols < RANK)


@triton.jit(do_not_specialize=["token_stride", "anchor_stride"])
def _draft_embedding_kernel(
    tokens, token_stride, anchor_out, anchor_stride, embedding, RANK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    token = tl.load(tokens + row * token_stride)
    if anchor_out is not None:
        tl.store(anchor_out + row * anchor_stride, tl.maximum(token, 0))
    _gather_embedding(token, row, embedding, RANK)


def gather_draft_embedding(table, tokens, dest, *, anchor_out=None):
    if tokens.numel():
        _draft_embedding_kernel[(tokens.numel(),)](
            tokens,
            tokens.stride(0),
            anchor_out,
            anchor_out.stride(0) if anchor_out is not None else 0,
            _embedding_args(table, dest),
            table.shape[1],
        )


@triton.jit(do_not_specialize=["out_stride", "out_step_stride", "bs"])
def _draft_sample_reduce(
    partials,
    partial_ids,
    slots,
    top_k,
    normalizers,
    out,
    out_stride,
    out_step_stride,
    bs,
    embedding,
    RANK: tl.constexpr,
    V: tl.constexpr,
    TILES: tl.constexpr,
    PAD: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.arange(0, PAD)
    mask = tile < TILES
    base = (row * TILES + tile) * 3
    maxima = tl.load(partials + base, mask, other=float("-inf"))
    sums = tl.load(partials + base + 1, mask, other=0)
    maximum = tl.max(tl.where(maxima == maxima, maxima, float("-inf")), 0)
    total = tl.sum(sums * tl.exp(maxima - maximum), 0)
    valid = (maximum > float("-inf")) & (maximum < float("inf"))
    valid = valid & (tl.sum((mask & (maxima != maxima)).to(tl.int32), 0) == 0)
    tl.store(normalizers + row * 2, maximum)
    tl.store(normalizers + row * 2 + 1, tl.where(valid, 1.0 / total, -1.0))
    scores = tl.load(partials + base + 2, mask, other=float("-inf"))
    ids = tl.load(partial_ids + row * TILES + tile, mask, other=2147483647)
    best = tl.max(scores, 0)
    token = tl.min(tl.where(mask & (scores == best), ids, 2147483647), 0)
    slot = tl.load(slots + row % bs).to(tl.int64)
    greedy = tl.load(top_k + slot) == 1
    token = tl.where(greedy & (token == 2147483647), 0, tl.minimum(token, V - 1))
    tl.store(out + (row % bs) * out_stride + (row // bs) * out_step_stride, token)
    if embedding is not None:
        _gather_embedding(token, row, embedding, RANK)


@triton.jit(
    do_not_specialize=[
        "row_stride",
        "col_stride",
        "bias_row_stride",
        "bias_col_stride",
        "out_stride",
        "out_step_stride",
        "bs",
        "step",
    ]
)
def _draft_sample_record(
    logits,
    bias,
    slots,
    write_slots,
    temperature,
    top_k,
    inverse_map,
    normalizers,
    tokens,
    q,
    row_stride,
    col_stride,
    bias_row_stride,
    bias_col_stride,
    q_pool_stride,
    q_step_stride,
    out_stride,
    out_step_stride,
    bs,
    step,
    sentinel,
    PACKED_STEP: tl.constexpr,
    V_RECORD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    columns = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = columns < V_RECORD
    if inverse_map is None:
        draft_columns = columns
        mapped = mask
    else:
        draft_columns = tl.load(inverse_map + columns, mask, other=-1)
        mapped = mask & (draft_columns >= 0)
    slot = tl.load(slots + row % bs).to(tl.int64)
    write_slot = tl.load(write_slots + row % bs).to(tl.int64)
    temp = tl.maximum(tl.load(temperature + slot), 1.0e-20)
    greedy = tl.load(top_k + slot) == 1
    maximum = tl.load(normalizers + row * 2)
    inverse_sum = tl.load(normalizers + row * 2 + 1)
    # Expose row alignment only here. Vectorizing the partials load
    # would change which lanes add which probabilities.
    values = _draft_logits(
        logits,
        bias,
        row,
        draft_columns,
        mapped,
        row_stride,
        1 if PACKED_STEP else col_stride,
        bias_row_stride,
        1 if PACKED_STEP else bias_col_stride,
        ALIGNED_ROWS=PACKED_STEP,
    )
    probabilities = tl.exp(values / temp - maximum) * inverse_sum
    if greedy:
        chosen = tl.load(
            tokens + (row % bs) * out_stride + (row // bs) * out_step_stride
        )
        probabilities = (draft_columns == chosen).to(tl.float32)
    probabilities = tl.where(inverse_sum > 0, probabilities, sentinel)
    probabilities = tl.where(mapped, probabilities, 0.0)
    base = (
        q + write_slot * q_pool_stride + (step + row // bs).to(tl.int64) * q_step_stride
    )
    tl.store(base + columns, probabilities, mask)


@register_kernel(
    "sampling",
    "draft_sample_and_record",
    name="triton_draft_sample_and_record",
    solution="triton",
    priority=Priority.PORTABLE,
    traits={"probability_order": frozenset({"tiled"})},
    signatures=frozenset(
        format_signature(
            logits=dense_tensor_format(dtype), q=dense_tensor_format(torch.float32)
        )
        for dtype in (torch.float16, torch.bfloat16, torch.float32)
    ),
)
def triton_draft_sample_and_record(
    logits,
    slots,
    write_slots,
    temperature,
    top_k,
    seed,
    valid_cache_lengths,
    round_offsets,
    q,
    workspace: DraftSampleWorkspace,
    *,
    step,
    offset_scale,
    sentinel,
    inverse_vocab_map,
    bias,
    out,
    next_embedding,
):
    bs = logits.shape[-2]
    # DSpark slices [batch, steps, vocab] one step at a time. Columns are
    # contiguous, but logits and bias need not have the same row stride.
    packed_step = logits.ndim == 2 and all(
        x.stride(1) == 1 and x.stride(0) % 8 == 0
        for x in (logits, bias)
        if x is not None
    )
    if logits.ndim == 3:
        logits = logits.reshape(-1, logits.shape[-1])
        if bias is not None:
            bias = bias.reshape(-1, bias.shape[-1])
    rows, vocab = logits.shape
    tiles = workspace.partial_ids.shape[1]
    strides = (
        logits.stride(0),
        logits.stride(1),
        0 if bias is None else bias.stride(0),
        0 if bias is None else bias.stride(1),
    )
    _draft_sample_partials[(rows, tiles)](
        logits,
        bias,
        slots,
        temperature,
        top_k,
        seed,
        valid_cache_lengths,
        round_offsets,
        workspace.partial_stats,
        workspace.partial_ids,
        *strides,
        step,
        offset_scale,
        bs,
        PACKED_STEP=packed_step,
        V=vocab,
        TILES=tiles,
        BLOCK=DRAFT_SAMPLE_BLOCK,
    )
    _draft_sample_reduce[(rows,)](
        workspace.partial_stats,
        workspace.partial_ids,
        slots,
        top_k,
        workspace.normalizers,
        out,
        out.stride(0),
        0 if out.ndim == 1 else out.stride(1),
        bs,
        _embedding_args(*next_embedding) if next_embedding is not None else None,
        RANK=next_embedding[0].shape[1] if next_embedding is not None else 0,
        V=vocab,
        TILES=tiles,
        PAD=triton.next_power_of_2(tiles),
    )
    _draft_sample_record[(rows, triton.cdiv(q.shape[2], DRAFT_SAMPLE_BLOCK))](
        logits,
        bias,
        slots,
        write_slots,
        temperature,
        top_k,
        inverse_vocab_map,
        workspace.normalizers,
        out,
        q,
        *strides,
        q.stride(0),
        q.stride(1),
        out.stride(0),
        0 if out.ndim == 1 else out.stride(1),
        bs,
        step,
        sentinel,
        PACKED_STEP=packed_step,
        V_RECORD=q.shape[2],
        BLOCK=DRAFT_SAMPLE_BLOCK,
        num_warps=2,
    )
    return out


@triton.jit(
    do_not_specialize=[
        "row_stride",
        "col_stride",
        "bias_row_stride",
        "bias_col_stride",
        "out_stride",
        "vocab_start",
    ]
)
def _draft_greedy_step(
    logits,
    bias,
    keys,
    arrivals,
    out,
    key_out,
    row_stride,
    col_stride,
    bias_row_stride,
    bias_col_stride,
    out_stride,
    vocab_start,
    embedding,
    RANK: tl.constexpr,
    V: tl.constexpr,
    TILES: tl.constexpr,
    BLOCK: tl.constexpr,
    SIGNED_KEYS: tl.constexpr,
):
    """The greedy draw of ``_draft_sample_partials`` and ``_draft_sample_reduce`` in one launch.

    Each tile packs its best score and lowest best id (``vocab_start`` plus
    the column) into one key and raises the row's key; the row's last tile to
    arrive reads it and re-arms the row for the next step. It then writes the
    token and the next Markov embedding, or with ``key_out`` the key itself,
    for the pick over every vocabulary shard: with ``SIGNED_KEYS`` its top bit
    flipped, so that int64 MAX orders the keys as uint64 MAX does.
    """
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    columns = tile * BLOCK + tl.arange(0, BLOCK)
    mask = columns < V
    values = _draft_logits(
        logits,
        bias,
        row,
        columns,
        mask,
        row_stride,
        col_stride,
        bias_row_stride,
        bias_col_stride,
        ALIGNED_ROWS=False,
    )
    eligible = mask & (values == values)
    scores = tl.where(eligible, values, float("-inf"))
    score = tl.max(scores, 0)
    best_ids = eligible & (scores == score)
    token = tl.min(tl.where(best_ids, columns + vocab_start, 2147483647), 0)
    # Signed zeros tie as the two-launch reduce's compare does.
    score = tl.where(score == 0.0, 0.0, score)
    key = (_ordered_key32(score).to(tl.uint64) << 32) | (2147483647 - token).to(
        tl.uint64
    )
    # One thread raises the key and then arrives, so the release orders the two.
    tl.atomic_max(keys + row, key, sem="relaxed", scope="gpu")
    arrived = tl.atomic_add(arrivals + row, 1, sem="acq_rel", scope="gpu")
    if arrived == TILES - 1:
        best = tl.atomic_xchg(keys + row, 0, sem="relaxed", scope="gpu")
        tl.atomic_xchg(arrivals + row, 0, sem="relaxed", scope="gpu")
        if key_out is not None:
            if SIGNED_KEYS:
                best = best ^ 0x8000000000000000
            tl.store(key_out + row, best.to(tl.int64, bitcast=True))
        else:
            token = 2147483647 - (best & 0xFFFFFFFF).to(tl.int32)
            token = tl.where(token == 2147483647, 0, tl.minimum(token, V - 1))
            tl.store(out + row * out_stride, token)
            if embedding is not None:
                _gather_embedding(token, row, embedding, RANK)


def _launch_greedy_step(
    logits, workspace, bias, out, key_out, vocab_start, embedding, signed_keys
):
    rows, vocab = logits.shape
    _draft_greedy_step[(rows, triton.cdiv(vocab, DRAFT_SAMPLE_BLOCK))](
        logits,
        bias,
        workspace.keys,
        workspace.arrivals,
        out,
        key_out,
        logits.stride(0),
        logits.stride(1),
        0 if bias is None else bias.stride(0),
        0 if bias is None else bias.stride(1),
        0 if out is None else out.stride(0),
        vocab_start,
        _embedding_args(*embedding) if embedding is not None else None,
        RANK=embedding[0].shape[1] if embedding is not None else 0,
        V=vocab,
        TILES=triton.cdiv(vocab, DRAFT_SAMPLE_BLOCK),
        BLOCK=DRAFT_SAMPLE_BLOCK,
        SIGNED_KEYS=signed_keys,
    )


@register_kernel(
    "sampling",
    "draft_greedy_step",
    name="triton_draft_greedy_step",
    solution="triton",
    priority=Priority.PORTABLE,
    signatures=frozenset(
        format_signature(logits=dense_tensor_format(dtype))
        for dtype in (torch.float16, torch.bfloat16, torch.float32)
    ),
)
def triton_draft_greedy_step(
    logits, workspace: DraftGreedyWorkspace, *, bias, out, next_embedding
):
    _launch_greedy_step(logits, workspace, bias, out, None, 0, next_embedding, False)
    return out


@register_kernel(
    "sampling",
    "draft_greedy_shard_keys",
    name="triton_draft_greedy_shard_keys",
    solution="triton",
    priority=Priority.PORTABLE,
    signatures=frozenset(
        format_signature(logits=dense_tensor_format(dtype))
        for dtype in (torch.float16, torch.bfloat16, torch.float32)
    ),
)
def triton_draft_greedy_shard_keys(
    logits, workspace: DraftGreedyWorkspace, *, bias, vocab_start, out
):
    _launch_greedy_step(logits, workspace, bias, None, out, vocab_start, None, False)
    return out


@triton.jit(do_not_specialize=["shard_stride", "out_stride"])
def _draft_greedy_pick(
    keys,
    out,
    shard_stride,
    out_stride,
    embedding,
    RANK: tl.constexpr,
    SHARDS: tl.constexpr,
    SIGNED_KEYS: tl.constexpr,
):
    """A row's largest key over every shard, decoded to its token (0 for none).

    ``SIGNED_KEYS``: the keys carry a flipped top bit and order as int64.
    """
    row = tl.program_id(0).to(tl.int64)
    shards = tl.arange(0, triton.next_power_of_2(SHARDS)).to(tl.int64)
    if SIGNED_KEYS:
        shard_keys = tl.load(
            keys + shards * shard_stride + row, shards < SHARDS, -(2**63)
        )
        best = tl.max(shard_keys, 0)
    else:
        shard_keys = tl.load(keys + shards * shard_stride + row, shards < SHARDS, 0)
        best = tl.max(shard_keys.to(tl.uint64, bitcast=True), 0)
    token = 2147483647 - (best & 0xFFFFFFFF).to(tl.int32)
    token = tl.where(token == 2147483647, 0, token)
    tl.store(out + row * out_stride, token)
    if embedding is not None:
        _gather_embedding(token, row, embedding, RANK)


@register_kernel(
    "sampling",
    "draft_greedy_pick",
    name="triton_draft_greedy_pick",
    solution="triton",
    priority=Priority.PORTABLE,
    signatures=frozenset({format_signature(keys=dense_tensor_format(torch.int64))}),
)
def triton_draft_greedy_pick(keys, *, out, next_embedding):
    _launch_greedy_pick(keys, out, next_embedding, False)
    return out


def _launch_greedy_pick(keys, out, next_embedding, signed_keys):
    shards, rows = keys.shape
    _draft_greedy_pick[(rows,)](
        keys,
        out,
        keys.stride(0),
        out.stride(0),
        _embedding_args(*next_embedding) if next_embedding is not None else None,
        RANK=next_embedding[0].shape[1] if next_embedding is not None else 0,
        SHARDS=shards,
        SIGNED_KEYS=signed_keys,
    )


@register_kernel(
    "sampling",
    "draft_markov_pick",
    name="triton_draft_markov_pick",
    solution="triton",
    priority=Priority.PORTABLE,
    signatures=frozenset({format_signature(keys=dense_tensor_format(torch.int64))}),
)
def triton_draft_markov_pick(keys, *, out):
    _launch_greedy_pick(keys, out, None, True)
    return out


@register_kernel(
    "sampling",
    "draft_markov_shard_keys",
    name="triton_draft_markov_shard_keys",
    solution="triton",
    priority=Priority.PORTABLE,
    signatures=frozenset(
        format_signature(logits=dense_tensor_format(dtype))
        for dtype in (torch.float16, torch.bfloat16, torch.float32)
    ),
)
def triton_draft_markov_shard_keys(
    logits,
    previous,
    embedding,
    projection,
    workspace: DraftGreedyWorkspace,
    *,
    vocab_start,
    tokens_out,
    out,
):
    """The unfused step: the previous tokens and their Markov rows (the anchor
    gather or the pick), the bias GEMM, then the shard keys."""
    rows, columns = logits.shape
    latent = embedding.new_empty((rows, embedding.shape[1]))
    if previous.ndim == 1:
        gather_draft_embedding(embedding, previous, latent, anchor_out=tokens_out)
    else:
        _launch_greedy_pick(previous, tokens_out, (embedding, latent), True)
    bias = torch.matmul(latent, projection.T)
    if projection.shape[0] < columns:
        # Columns past the projection have no Markov correction.
        padded = bias.new_zeros((rows, columns))
        padded[:, : projection.shape[0]] = bias
        bias = padded
    _launch_greedy_step(logits, workspace, bias, None, out, vocab_start, None, True)
    return out
