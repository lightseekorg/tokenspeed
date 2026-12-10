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

"""Fused Kimi K3 AttnRes mixing and optional output RMSNorm for gfx1250."""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, tl, triton

cdna5 = gl.amd.cdna5

# Hidden sizes up to 8192 fit one padded row. BF16 rows are read as 32-bit
# words: each word holds an (even, odd) element pair, which converts to FP32
# with one shift or mask per element. Each lane owns 4 words (one 128-bit load)
# per 128 * NUM_WARPS words.
_BLOCK_P = gl.constexpr(4096)
_WORDS = gl.constexpr(4)


@gluon.jit
def _add_pair(a0, a1, b0, b1):
    return a0 + b0, a1 + b1


@gluon.jit
def _add_triple(a0, a1, a2, b0, b1, b2):
    return a0 + b0, a1 + b1, a2 + b2


@gluon.jit
def _unpack(words):
    """Split BF16 pairs held in int32 words into (even, odd) FP32 values."""
    even = (words << 16).to(gl.float32, bitcast=True)
    odd = (words & -65536).to(gl.float32, bitcast=True)
    return even, odd


@gluon.jit
def _pack(even, odd):
    """Round (even, odd) FP32 values to BF16 pairs packed in int32 words."""
    even = even.to(gl.bfloat16).to(gl.int16, bitcast=True).to(gl.int32) & 65535
    odd = odd.to(gl.bfloat16).to(gl.int16, bitcast=True).to(gl.int32) << 16
    return even | odd


@gluon.jit
def _load_pairs(ptr, offsets, mask):
    """Load BF16 elements (2p, 2p + 1) for each pair index p as (even, odd) FP32."""
    gl.static_assert(ptr.dtype.element_ty == gl.bfloat16, "pairs are BF16")
    words = cdna5.buffer_load(
        ptr.to(gl.pointer_type(gl.int32)), offsets.to(gl.int32), mask=mask, other=0
    )
    return _unpack(words)


@gluon.jit
def _store_pairs(ptr, offsets, mask, even, odd):
    """Store (even, odd) FP32 values as BF16 pairs to a BF16 tensor."""
    cdna5.buffer_store(
        _pack(even, odd),
        ptr.to(gl.pointer_type(gl.int32)),
        offsets.to(gl.int32),
        mask=mask,
    )


@gluon.jit
def _load_snapshot(
    words,
    row: gl.constexpr,
    token_offsets,
    pair_mask,
    stride_row,
    NUM_BLOCKS: gl.constexpr,
):
    """Load one snapshot row of words; rows past NUM_BLOCKS are zero."""
    if row < NUM_BLOCKS:
        # A 64-bit scalar row base keeps the 32-bit buffer offsets small.
        return cdna5.buffer_load(
            words + row * stride_row, token_offsets, mask=pair_mask, other=0
        )
    else:
        return gl.zeros_like(token_offsets)


@gluon.jit
def _join_rows(
    words,
    token_offsets,
    pair_mask,
    stride_row,
    NUM_BLOCKS: gl.constexpr,
    ROWS: gl.constexpr,
    base: gl.constexpr,
    step: gl.constexpr,
):
    """Join rows base, base + step, ... (ROWS of them) into [P, 2, ..., 2].

    Rows pair in bit-reversed order so a row-major reshape of the trailing
    dims yields ascending rows.
    """
    if ROWS == 1:
        return _load_snapshot(
            words, base, token_offsets, pair_mask, stride_row, NUM_BLOCKS
        )
    else:
        HALF: gl.constexpr = ROWS // 2
        low = _join_rows(
            words,
            token_offsets,
            pair_mask,
            stride_row,
            NUM_BLOCKS,
            HALF,
            base,
            step * 2,
        )
        high = _join_rows(
            words,
            token_offsets,
            pair_mask,
            stride_row,
            NUM_BLOCKS,
            HALF,
            base + step,
            step * 2,
        )
        return gl.join(low, high)


@gluon.jit
def _snapshot_tile(
    block_residual,
    token_pairs,
    pair_mask,
    stride_block_n,
    NUM_BLOCKS: gl.constexpr,
    BLOCK_ROWS: gl.constexpr,
    tile_layout: gl.constexpr,
):
    """One token's snapshots over the ``token_pairs`` columns as a
    [BLOCK_ROWS, columns] tile of BF16-pair words with every row of a column
    in the same lane; rows past NUM_BLOCKS are zero.
    """
    words = _join_rows(
        block_residual.to(gl.pointer_type(gl.int32)),
        token_pairs.to(gl.int32),
        pair_mask,
        stride_block_n.to(gl.int64) // 2,
        NUM_BLOCKS,
        BLOCK_ROWS,
        0,
        1,
    )
    if BLOCK_ROWS == 1:
        words = gl.expand_dims(words, 0)
    else:
        words = gl.permute(
            gl.reshape(words, [token_pairs.shape[0], BLOCK_ROWS]), [1, 0]
        )
    return gl.convert_layout(words, tile_layout, assert_trivial=True)


@gluon.jit
def _store_padding_row(
    layer_residual,
    block_residual,
    output_rms_weight,
    output,
    token,
    stride_layer_t: gl.constexpr,
    stride_block_t: gl.constexpr,
    stride_block_n,
    stride_output_t: gl.constexpr,
    H: gl.constexpr,
    BLOCK_WRITE_IDX: gl.constexpr,
    HAS_DELTA: gl.constexpr,
    WRITE_BLOCK: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    OUTPUT_NORM: gl.constexpr,
):
    """A padding row's stores, which its zero candidates and delta make: the
    zero residual (and snapshot) and the zero mix, times the output RMSNorm
    weight when there is one, signed as the full mix rounds it."""
    layout: gl.constexpr = gl.BlockedLayout([_WORDS], [32], [NUM_WARPS], [0])
    pairs = gl.arange(0, _BLOCK_P, layout=layout)
    mask = pairs < H // 2
    zero = gl.zeros([_BLOCK_P], gl.float32, layout)
    if HAS_DELTA:
        _store_pairs(
            layer_residual, token * (stride_layer_t // 2) + pairs, mask, zero, zero
        )
    if WRITE_BLOCK:
        _store_pairs(
            block_residual + BLOCK_WRITE_IDX * stride_block_n.to(gl.int64),
            token * (stride_block_t // 2) + pairs,
            mask,
            zero,
            zero,
        )
    out_even = zero
    out_odd = zero
    if OUTPUT_NORM:
        weight_even, weight_odd = _load_pairs(output_rms_weight, pairs, mask)
        out_even = zero * weight_even
        out_odd = zero * weight_odd
    _store_pairs(
        output,
        token * (stride_output_t // 2) + pairs,
        mask,
        out_even,
        out_odd,
    )


def _launch_metadata(grid, kernel, args):
    """Report the modeled HBM traffic of one AttnRes launch to Proton.

    Every token reads its N candidates (plus delta, read and written back
    when present), optionally writes the new snapshot, and writes the output;
    the three weight vectors are read once.
    """
    tokens = grid[0]
    hidden = args["H"]
    row_reads = args["N"] + (1 if args["HAS_DELTA"] else 0)
    row_writes = 1 + (1 if args["HAS_DELTA"] else 0) + (1 if args["WRITE_BLOCK"] else 0)
    return {
        "name": f"{kernel.name}_n{args['N']}",
        "flops": tokens * hidden * (6 * args["N"] + 6),
        "bytes": 2 * hidden * (tokens * (row_reads + row_writes) + 3),
    }


@gluon.jit(launch_metadata=_launch_metadata)
def gluon_attn_res_fwd_gfx1250(
    layer_residual,
    delta,
    block_residual,
    res_weight,
    score_rms_weight,
    output_rms_weight,
    output,
    live_rows,
    live_floor,
    stride_layer_t: gl.constexpr,
    stride_delta_t: gl.constexpr,
    stride_block_t: gl.constexpr,
    stride_block_n: tl.int64,
    stride_output_t: gl.constexpr,
    H: gl.constexpr,
    N: gl.constexpr,
    BLOCK_ROWS: gl.constexpr,
    BLOCK_WRITE_IDX: gl.constexpr,
    HAS_DELTA: gl.constexpr,
    WRITE_BLOCK: gl.constexpr,
    SCORE_EPS: gl.constexpr,
    OUTPUT_EPS: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    HAS_LIVE_ROWS: gl.constexpr = False,
    OUTPUT_NORM: gl.constexpr = True,
):
    # One workgroup per token. The N - 1 snapshots form one [BLOCK_ROWS, H/2]
    # tile of BF16 pairs whose rows all live in the same lane: every load is
    # issued up front, one reduction scores all rows, and the softmax mix is
    # lane-local. A spare tile row, when there is one, holds the current
    # residual so it is scored by the same reduction.
    token = gl.program_id(0)
    if HAS_LIVE_ROWS:
        live = gl.load(live_rows, mask=token >= live_floor, other=2147483647)
        if token >= live:
            _store_padding_row(
                layer_residual,
                block_residual,
                output_rms_weight,
                output,
                token,
                stride_layer_t,
                stride_block_t,
                stride_block_n,
                stride_output_t,
                H,
                BLOCK_WRITE_IDX,
                HAS_DELTA,
                WRITE_BLOCK,
                NUM_WARPS,
                OUTPUT_NORM,
            )
            return
    tile_layout: gl.constexpr = gl.BlockedLayout(
        [BLOCK_ROWS, _WORDS], [1, 32], [1, NUM_WARPS], [1, 0]
    )
    pair_layout: gl.constexpr = gl.SliceLayout(0, tile_layout)
    row_layout: gl.constexpr = gl.SliceLayout(1, tile_layout)
    pairs = gl.arange(0, _BLOCK_P, layout=pair_layout)
    pair_mask = pairs < H // 2
    NUM_BLOCKS: gl.constexpr = N - 1
    PREFIX_IN_TILE: gl.constexpr = NUM_BLOCKS < BLOCK_ROWS

    # Issue every load before the first store: the compiler cannot move a
    # load above a store that may alias it, and each dependent round trip
    # costs a full memory latency in this latency-bound kernel.
    if NUM_BLOCKS > 0:
        rows = gl.arange(0, BLOCK_ROWS, layout=row_layout)
        words = _snapshot_tile(
            block_residual,
            token * (stride_block_t // 2) + pairs,
            pair_mask,
            stride_block_n,
            NUM_BLOCKS,
            BLOCK_ROWS,
            tile_layout,
        )
        res_even, res_odd = _load_pairs(res_weight, pairs, pair_mask)
        score_even, score_odd = _load_pairs(score_rms_weight, pairs, pair_mask)
    prefix_words = cdna5.buffer_load(
        layer_residual.to(gl.pointer_type(gl.int32)),
        (token * (stride_layer_t // 2) + pairs).to(gl.int32),
        mask=pair_mask,
        other=0,
    )
    if HAS_DELTA:
        delta_words = cdna5.buffer_load(
            delta.to(gl.pointer_type(gl.int32)),
            (token * (stride_delta_t // 2) + pairs).to(gl.int32),
            mask=pair_mask,
            other=0,
        )
    if OUTPUT_NORM:
        out_even, out_odd = _load_pairs(output_rms_weight, pairs, pair_mask)

    prefix_even, prefix_odd = _unpack(prefix_words)
    if HAS_DELTA:
        delta_even, delta_odd = _unpack(delta_words)
        prefix_even = (prefix_even + delta_even).to(gl.bfloat16).to(gl.float32)
        prefix_odd = (prefix_odd + delta_odd).to(gl.bfloat16).to(gl.float32)
        _store_pairs(
            layer_residual,
            token * (stride_layer_t // 2) + pairs,
            pair_mask,
            prefix_even,
            prefix_odd,
        )
    if WRITE_BLOCK:
        _store_pairs(
            block_residual + BLOCK_WRITE_IDX * stride_block_n.to(gl.int64),
            token * (stride_block_t // 2) + pairs,
            pair_mask,
            prefix_even,
            prefix_odd,
        )

    if NUM_BLOCKS == 0:
        mixed_even = prefix_even
        mixed_odd = prefix_odd
    else:
        even, odd = _unpack(words)
        if PREFIX_IN_TILE:
            is_prefix = gl.expand_dims(rows == NUM_BLOCKS, 1)
            even = gl.where(is_prefix, gl.expand_dims(prefix_even, 0), even)
            odd = gl.where(is_prefix, gl.expand_dims(prefix_odd, 0), odd)
        scorer_even = gl.expand_dims(res_even * score_even, 0)
        scorer_odd = gl.expand_dims(res_odd * score_odd, 0)
        square_sums, dots = gl.reduce(
            (even * even + odd * odd, even * scorer_even + odd * scorer_odd),
            1,
            _add_pair,
        )
        scores = dots * gl.rsqrt(square_sums * (1.0 / H) + SCORE_EPS)
        scores = gl.where(rows < NUM_BLOCKS + PREFIX_IN_TILE, scores, -float("inf"))
        max_score = gl.max(scores, axis=0)
        if not PREFIX_IN_TILE:
            prefix_square_sum, prefix_dot = gl.reduce(
                (
                    prefix_even * prefix_even + prefix_odd * prefix_odd,
                    prefix_even * (res_even * score_even)
                    + prefix_odd * (res_odd * score_odd),
                ),
                0,
                _add_pair,
            )
            prefix_score = prefix_dot * gl.rsqrt(
                prefix_square_sum * (1.0 / H) + SCORE_EPS
            )
            max_score = gl.maximum(max_score, prefix_score)
            prefix_weight = gl.exp(prefix_score - max_score)
        weights = gl.exp(scores - max_score)
        # Normalize the few weights rather than every mixed element.
        denominator = gl.sum(weights, axis=0)
        if not PREFIX_IN_TILE:
            denominator += prefix_weight
        inverse_denominator = 1.0 / denominator
        weights = gl.expand_dims(weights * inverse_denominator, 1)
        mixed_even = gl.sum(weights * even, axis=0)
        mixed_odd = gl.sum(weights * odd, axis=0)
        if not PREFIX_IN_TILE:
            prefix_weight *= inverse_denominator
            mixed_even += prefix_weight * prefix_even
            mixed_odd += prefix_weight * prefix_odd

    # Preserve the AttnRes BF16 boundary before output RMSNorm.
    mixed_even = mixed_even.to(gl.bfloat16).to(gl.float32)
    mixed_odd = mixed_odd.to(gl.bfloat16).to(gl.float32)
    if OUTPUT_NORM:
        inverse_rms = gl.rsqrt(
            gl.sum(mixed_even * mixed_even + mixed_odd * mixed_odd, axis=0) * (1.0 / H)
            + OUTPUT_EPS
        )
        mixed_even = mixed_even * inverse_rms * out_even
        mixed_odd = mixed_odd * inverse_rms * out_odd
    _store_pairs(
        output,
        token * (stride_output_t // 2) + pairs,
        pair_mask,
        mixed_even,
        mixed_odd,
    )


@gluon.jit(launch_metadata=_launch_metadata)
def gluon_attn_res_staged_fwd_gfx1250(
    layer_residual,
    delta,
    block_residual,
    res_weight,
    score_rms_weight,
    output_rms_weight,
    output,
    live_rows,
    live_floor,
    stride_layer_t: gl.constexpr,
    stride_delta_t: gl.constexpr,
    stride_block_t: gl.constexpr,
    stride_block_n: tl.int64,
    stride_output_t: gl.constexpr,
    H: gl.constexpr,
    N: gl.constexpr,
    BLOCK_ROWS: gl.constexpr,
    BLOCK_WRITE_IDX: gl.constexpr,
    HAS_DELTA: gl.constexpr,
    WRITE_BLOCK: gl.constexpr,
    SCORE_EPS: gl.constexpr,
    OUTPUT_EPS: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    HAS_LIVE_ROWS: gl.constexpr = False,
    OUTPUT_NORM: gl.constexpr = True,
):
    # gluon_attn_res_fwd_gfx1250 with the token's snapshots staged in LDS by
    # one TDM load and read back in column chunks, once to score and once to
    # mix, every row of a column in one lane as there. Registers then hold a
    # chunk of the snapshots rather than all of them, so two tokens'
    # workgroups share a compute unit.
    token = gl.program_id(0)
    if HAS_LIVE_ROWS:
        live = gl.load(live_rows, mask=token >= live_floor, other=2147483647)
        if token >= live:
            _store_padding_row(
                layer_residual,
                block_residual,
                output_rms_weight,
                output,
                token,
                stride_layer_t,
                stride_block_t,
                stride_block_n,
                stride_output_t,
                H,
                BLOCK_WRITE_IDX,
                HAS_DELTA,
                WRITE_BLOCK,
                NUM_WARPS,
                OUTPUT_NORM,
            )
            return
    NUM_BLOCKS: gl.constexpr = N - 1
    gl.static_assert(NUM_BLOCKS > 0, "the staged mix needs a snapshot")
    CHUNK: gl.constexpr = 32 * _WORDS * NUM_WARPS
    CHUNKS: gl.constexpr = _BLOCK_P // CHUNK
    tile_layout: gl.constexpr = gl.BlockedLayout(
        [BLOCK_ROWS, _WORDS], [1, 32], [1, NUM_WARPS], [1, 0]
    )
    pair_layout: gl.constexpr = gl.SliceLayout(0, tile_layout)
    row_layout: gl.constexpr = gl.SliceLayout(1, tile_layout)
    shared_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    tile = gl.allocate_shared_memory(gl.int32, [BLOCK_ROWS, _BLOCK_P], shared_layout)
    # Rows past NUM_BLOCKS and pairs past H / 2 load as zero.
    snapshots = cdna5.tdm.make_tensor_descriptor(
        base=block_residual.to(gl.pointer_type(gl.int32))
        + token * (stride_block_t // 2),
        shape=(NUM_BLOCKS, H // 2),
        strides=(stride_block_n // 2, 1),
        block_shape=(BLOCK_ROWS, _BLOCK_P),
        layout=shared_layout,
    )
    cdna5.tdm.async_load(snapshots, [0, 0], tile)

    # Every load issues before the first store and before any wait.
    chunk_pairs = gl.arange(0, CHUNK, layout=pair_layout)
    res_words = ()
    score_words = ()
    prefix_words = ()
    delta_words = ()
    out_words = ()
    for chunk in gl.static_range(CHUNKS):
        pairs = chunk * CHUNK + chunk_pairs
        mask = pairs < H // 2
        res_words += (
            cdna5.buffer_load(
                res_weight.to(gl.pointer_type(gl.int32)), pairs, mask=mask, other=0
            ),
        )
        score_words += (
            cdna5.buffer_load(
                score_rms_weight.to(gl.pointer_type(gl.int32)),
                pairs,
                mask=mask,
                other=0,
            ),
        )
        prefix_words += (
            cdna5.buffer_load(
                layer_residual.to(gl.pointer_type(gl.int32)),
                (token * (stride_layer_t // 2) + pairs).to(gl.int32),
                mask=mask,
                other=0,
            ),
        )
        if HAS_DELTA:
            delta_words += (
                cdna5.buffer_load(
                    delta.to(gl.pointer_type(gl.int32)),
                    (token * (stride_delta_t // 2) + pairs).to(gl.int32),
                    mask=mask,
                    other=0,
                ),
            )
        if OUTPUT_NORM:
            out_words += (
                cdna5.buffer_load(
                    output_rms_weight.to(gl.pointer_type(gl.int32)),
                    pairs,
                    mask=mask,
                    other=0,
                ),
            )

    prefix_even = ()
    prefix_odd = ()
    scorer_even = ()
    scorer_odd = ()
    prefix_square = gl.zeros([CHUNK], gl.float32, pair_layout)
    prefix_dot = gl.zeros([CHUNK], gl.float32, pair_layout)
    for chunk in gl.static_range(CHUNKS):
        pairs = chunk * CHUNK + chunk_pairs
        mask = pairs < H // 2
        even, odd = _unpack(prefix_words[chunk])
        if HAS_DELTA:
            delta_even, delta_odd = _unpack(delta_words[chunk])
            even = (even + delta_even).to(gl.bfloat16).to(gl.float32)
            odd = (odd + delta_odd).to(gl.bfloat16).to(gl.float32)
            _store_pairs(
                layer_residual, token * (stride_layer_t // 2) + pairs, mask, even, odd
            )
        if WRITE_BLOCK:
            # The appended row is past the NUM_BLOCKS rows the TDM load reads.
            _store_pairs(
                block_residual + BLOCK_WRITE_IDX * stride_block_n.to(gl.int64),
                token * (stride_block_t // 2) + pairs,
                mask,
                even,
                odd,
            )
        res_even, res_odd = _unpack(res_words[chunk])
        score_even, score_odd = _unpack(score_words[chunk])
        weight_even = res_even * score_even
        weight_odd = res_odd * score_odd
        prefix_square += even * even + odd * odd
        prefix_dot += even * weight_even + odd * weight_odd
        prefix_even += (even,)
        prefix_odd += (odd,)
        scorer_even += (weight_even,)
        scorer_odd += (weight_odd,)
    prefix_square_sum, prefix_dot_sum = gl.reduce(
        (prefix_square, prefix_dot), 0, _add_pair
    )
    prefix_score = prefix_dot_sum * gl.rsqrt(prefix_square_sum * (1.0 / H) + SCORE_EPS)

    cdna5.tdm.async_wait(0)
    square = gl.zeros([BLOCK_ROWS, CHUNK], gl.float32, tile_layout)
    dot = gl.zeros([BLOCK_ROWS, CHUNK], gl.float32, tile_layout)
    for chunk in gl.static_range(CHUNKS):
        even, odd = _unpack(tile.slice(chunk * CHUNK, CHUNK, 1).load(tile_layout))
        square += even * even + odd * odd
        dot += even * gl.expand_dims(scorer_even[chunk], 0) + odd * gl.expand_dims(
            scorer_odd[chunk], 0
        )
    square_sums, dots = gl.reduce((square, dot), 1, _add_pair)
    rows = gl.arange(0, BLOCK_ROWS, layout=row_layout)
    scores = dots * gl.rsqrt(square_sums * (1.0 / H) + SCORE_EPS)
    scores = gl.where(rows < NUM_BLOCKS, scores, -float("inf"))
    max_score = gl.maximum(gl.max(scores, axis=0), prefix_score)
    prefix_weight = gl.exp(prefix_score - max_score)
    weights = gl.exp(scores - max_score)
    # Normalize the few weights rather than every mixed element.
    inverse_denominator = 1.0 / (gl.sum(weights, axis=0) + prefix_weight)
    weights = gl.expand_dims(weights * inverse_denominator, 1)
    prefix_weight *= inverse_denominator

    # The mix reads the chunks from LDS again; without the barrier they would
    # be kept live in registers from the scoring pass.
    gl.barrier()
    mixed_square = gl.zeros([CHUNK], gl.float32, pair_layout)
    mixed_even = ()
    mixed_odd = ()
    for chunk in gl.static_range(CHUNKS):
        even, odd = _unpack(tile.slice(chunk * CHUNK, CHUNK, 1).load(tile_layout))
        # Preserve the AttnRes BF16 boundary before output RMSNorm.
        mix_even = (
            (gl.sum(weights * even, axis=0) + prefix_weight * prefix_even[chunk])
            .to(gl.bfloat16)
            .to(gl.float32)
        )
        mix_odd = (
            (gl.sum(weights * odd, axis=0) + prefix_weight * prefix_odd[chunk])
            .to(gl.bfloat16)
            .to(gl.float32)
        )
        if OUTPUT_NORM:
            mixed_square += mix_even * mix_even + mix_odd * mix_odd
        mixed_even += (mix_even,)
        mixed_odd += (mix_odd,)
    if OUTPUT_NORM:
        inverse_rms = gl.rsqrt(gl.sum(mixed_square, axis=0) * (1.0 / H) + OUTPUT_EPS)
    for chunk in gl.static_range(CHUNKS):
        pairs = chunk * CHUNK + chunk_pairs
        store_even = mixed_even[chunk]
        store_odd = mixed_odd[chunk]
        if OUTPUT_NORM:
            out_even, out_odd = _unpack(out_words[chunk])
            store_even = store_even * inverse_rms * out_even
            store_odd = store_odd * inverse_rms * out_odd
        _store_pairs(
            output,
            token * (stride_output_t // 2) + pairs,
            pairs < H // 2,
            store_even,
            store_odd,
        )


# The ring kernels stage H = 7168's 3584 pairs per row as TDM blocks of 2048,
# 1024 and 512 pairs (512-pair chunks 0-3, 4-5 and 6), none of them padding.
_SEGMENT_A = gl.constexpr(2048)
_SEGMENT_B = gl.constexpr(1024)
_SEGMENT_C = gl.constexpr(512)
_TILE_SHARED = gl.constexpr(gl.SwizzledSharedLayout(1, 1, 1, [1, 0]))
_ROW_SHARED = gl.constexpr(gl.SwizzledSharedLayout(1, 1, 1, [0]))


@gluon.jit
def _ring_tiles(ROWS: gl.constexpr):
    return (
        gl.allocate_shared_memory(gl.int32, [ROWS, _SEGMENT_A], _TILE_SHARED),
        gl.allocate_shared_memory(gl.int32, [ROWS, _SEGMENT_B], _TILE_SHARED),
        gl.allocate_shared_memory(gl.int32, [ROWS, _SEGMENT_C], _TILE_SHARED),
    )


@gluon.jit
def _ring_rows():
    return (
        gl.allocate_shared_memory(gl.int32, [_SEGMENT_A], _ROW_SHARED),
        gl.allocate_shared_memory(gl.int32, [_SEGMENT_B], _ROW_SHARED),
        gl.allocate_shared_memory(gl.int32, [_SEGMENT_C], _ROW_SHARED),
    )


@gluon.jit
def _issue_snapshot_segment(
    block_words,
    tile,
    token,
    live,
    START: gl.constexpr,
    WIDTH: gl.constexpr,
    stride_block_t: gl.constexpr,
    stride_block_n,
    H: gl.constexpr,
    NUM_BLOCKS: gl.constexpr,
    BLOCK_ROWS: gl.constexpr,
):
    """Load pairs [START, START + WIDTH) of a token's snapshot rows into
    ``tile``; rows past NUM_BLOCKS load as zero."""
    snapshots = cdna5.tdm.make_tensor_descriptor(
        base=block_words + token * (stride_block_t // 2),
        shape=(NUM_BLOCKS, H // 2),
        strides=(stride_block_n // 2, 1),
        block_shape=(BLOCK_ROWS, WIDTH),
        layout=_TILE_SHARED,
    )
    cdna5.tdm.async_load(snapshots, [0, START], tile, pred=live)


@gluon.jit
def _issue_snapshot(
    block_words,
    tiles,
    token,
    live,
    stride_block_t: gl.constexpr,
    stride_block_n,
    H: gl.constexpr,
    NUM_BLOCKS: gl.constexpr,
    BLOCK_ROWS: gl.constexpr,
    SEGMENT: gl.constexpr = -1,
):
    """Load a token's snapshot rows into the three tile segments, or only
    segment SEGMENT."""
    if SEGMENT < 0 or SEGMENT == 0:
        _issue_snapshot_segment(
            block_words,
            tiles[0],
            token,
            live,
            0,
            _SEGMENT_A,
            stride_block_t,
            stride_block_n,
            H,
            NUM_BLOCKS,
            BLOCK_ROWS,
        )
    if SEGMENT < 0 or SEGMENT == 1:
        _issue_snapshot_segment(
            block_words,
            tiles[1],
            token,
            live,
            _SEGMENT_A,
            _SEGMENT_B,
            stride_block_t,
            stride_block_n,
            H,
            NUM_BLOCKS,
            BLOCK_ROWS,
        )
    if SEGMENT < 0 or SEGMENT == 2:
        _issue_snapshot_segment(
            block_words,
            tiles[2],
            token,
            live,
            _SEGMENT_A + _SEGMENT_B,
            _SEGMENT_C,
            stride_block_t,
            stride_block_n,
            H,
            NUM_BLOCKS,
            BLOCK_ROWS,
        )


@gluon.jit
def _issue_row_segment(
    words,
    row_segment,
    token,
    live,
    START: gl.constexpr,
    WIDTH: gl.constexpr,
    stride_t: gl.constexpr,
    H: gl.constexpr,
):
    """Load pairs [START, START + WIDTH) of a token's row of ``words``."""
    row = cdna5.tdm.make_tensor_descriptor(
        base=words + token * (stride_t // 2),
        shape=(H // 2,),
        strides=(1,),
        block_shape=(WIDTH,),
        layout=_ROW_SHARED,
    )
    cdna5.tdm.async_load(row, [START], row_segment, pred=live)


@gluon.jit
def _issue_row(words, rows, token, live, stride_t: gl.constexpr, H: gl.constexpr):
    """Load a token's row of ``words`` into the three row segments."""
    _issue_row_segment(words, rows[0], token, live, 0, _SEGMENT_A, stride_t, H)
    _issue_row_segment(words, rows[1], token, live, _SEGMENT_A, _SEGMENT_B, stride_t, H)
    _issue_row_segment(
        words,
        rows[2],
        token,
        live,
        _SEGMENT_A + _SEGMENT_B,
        _SEGMENT_C,
        stride_t,
        H,
    )


@gluon.jit
def _tile_chunk(tiles, chunk: gl.constexpr, CHUNK: gl.constexpr):
    """A 512-pair chunk of the staged snapshot tile."""
    if chunk < _SEGMENT_A // CHUNK:
        return tiles[0].slice(chunk * CHUNK, CHUNK, 1)
    elif chunk < (_SEGMENT_A + _SEGMENT_B) // CHUNK:
        return tiles[1].slice(chunk * CHUNK - _SEGMENT_A, CHUNK, 1)
    else:
        return tiles[2].slice(chunk * CHUNK - _SEGMENT_A - _SEGMENT_B, CHUNK, 1)


@gluon.jit
def _row_chunk(rows, chunk: gl.constexpr, CHUNK: gl.constexpr):
    """A 512-pair chunk of a staged residual row."""
    if chunk < _SEGMENT_A // CHUNK:
        return rows[0].slice(chunk * CHUNK, CHUNK, 0)
    elif chunk < (_SEGMENT_A + _SEGMENT_B) // CHUNK:
        return rows[1].slice(chunk * CHUNK - _SEGMENT_A, CHUNK, 0)
    else:
        return rows[2].slice(chunk * CHUNK - _SEGMENT_A - _SEGMENT_B, CHUNK, 0)


def _ring_launch_metadata(grid, kernel, args):
    """_launch_metadata for the persistent ring kernels, whose grid is
    programs rather than tokens."""
    return _launch_metadata((args["tokens"],), kernel, args)


@gluon.jit
def _live_count(live_rows, tokens, HAS_LIVE_ROWS: gl.constexpr):
    if HAS_LIVE_ROWS:
        return gl.minimum(gl.load(live_rows), tokens)
    else:
        return tokens


@gluon.jit(launch_metadata=_ring_launch_metadata, do_not_specialize=("tokens",))
def gluon_attn_res_ring_fwd_gfx1250(
    layer_residual,
    delta,
    block_residual,
    res_weight,
    score_rms_weight,
    output_rms_weight,
    output,
    live_rows,
    tokens,
    stride_layer_t: gl.constexpr,
    stride_delta_t: gl.constexpr,
    stride_block_t: gl.constexpr,
    stride_block_n: tl.int64,
    stride_output_t: gl.constexpr,
    H: gl.constexpr,
    N: gl.constexpr,
    BLOCK_ROWS: gl.constexpr,
    BLOCK_WRITE_IDX: gl.constexpr,
    HAS_DELTA: gl.constexpr,
    WRITE_BLOCK: gl.constexpr,
    SCORE_EPS: gl.constexpr,
    OUTPUT_EPS: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    HOLD: gl.constexpr,
    HAS_LIVE_ROWS: gl.constexpr = False,
    OUTPUT_NORM: gl.constexpr = True,
):
    # gluon_attn_res_staged_fwd_gfx1250's mix, token for token and bit for
    # bit, in persistent programs that load the next token's snapshots,
    # residual and delta while they mix the current one. HOLD keeps the
    # scored chunks in registers for the mix, so the tile reloads after
    # scoring; otherwise the mix rereads them and each segment reloads once
    # the mix has read it. The weights load once per program.
    NUM_BLOCKS: gl.constexpr = N - 1
    gl.static_assert(NUM_BLOCKS > 0, "the staged mix needs a snapshot")
    gl.static_assert(H == 7168, "the ring stages seven 512-pair chunks")
    CHUNK: gl.constexpr = 32 * _WORDS * NUM_WARPS
    gl.static_assert(CHUNK == _SEGMENT_C, "a chunk per 512 pairs")
    CHUNKS: gl.constexpr = (H // 2) // CHUNK
    SEGMENT_END_A: gl.constexpr = _SEGMENT_A // CHUNK - 1
    SEGMENT_END_B: gl.constexpr = (_SEGMENT_A + _SEGMENT_B) // CHUNK - 1
    tile_layout: gl.constexpr = gl.BlockedLayout(
        [BLOCK_ROWS, _WORDS], [1, 32], [1, NUM_WARPS], [1, 0]
    )
    pair_layout: gl.constexpr = gl.SliceLayout(0, tile_layout)
    row_layout: gl.constexpr = gl.SliceLayout(1, tile_layout)
    tiles = _ring_tiles(BLOCK_ROWS)
    prefix_rows = _ring_rows()
    if HAS_DELTA:
        delta_rows = _ring_rows()
    else:
        delta_rows = prefix_rows
    block_words = block_residual.to(gl.pointer_type(gl.int32))
    layer_words = layer_residual.to(gl.pointer_type(gl.int32))
    delta_words = delta.to(gl.pointer_type(gl.int32))
    first = gl.program_id(0)
    programs = gl.num_programs(0)
    live = _live_count(live_rows, tokens, HAS_LIVE_ROWS)
    _issue_snapshot(
        block_words,
        tiles,
        first,
        first < live,
        stride_block_t,
        stride_block_n,
        H,
        NUM_BLOCKS,
        BLOCK_ROWS,
    )
    _issue_row(layer_words, prefix_rows, first, first < live, stride_layer_t, H)
    if HAS_DELTA:
        _issue_row(delta_words, delta_rows, first, first < live, stride_delta_t, H)

    chunk_pairs = gl.arange(0, CHUNK, layout=pair_layout)
    scorer_even = ()
    scorer_odd = ()
    out_words = ()
    for chunk in gl.static_range(CHUNKS):
        pairs = chunk * CHUNK + chunk_pairs
        res_even, res_odd = _unpack(
            cdna5.buffer_load(res_weight.to(gl.pointer_type(gl.int32)), pairs)
        )
        score_even, score_odd = _unpack(
            cdna5.buffer_load(score_rms_weight.to(gl.pointer_type(gl.int32)), pairs)
        )
        scorer_even += (res_even * score_even,)
        scorer_odd += (res_odd * score_odd,)
        if OUTPUT_NORM:
            out_words += (
                cdna5.buffer_load(
                    output_rms_weight.to(gl.pointer_type(gl.int32)), pairs
                ),
            )
    rows = gl.arange(0, BLOCK_ROWS, layout=row_layout)

    for token in range(first, tokens, programs):
        if token >= live:
            _store_padding_row(
                layer_residual,
                block_residual,
                output_rms_weight,
                output,
                token,
                stride_layer_t,
                stride_block_t,
                stride_block_n,
                stride_output_t,
                H,
                BLOCK_WRITE_IDX,
                HAS_DELTA,
                WRITE_BLOCK,
                NUM_WARPS,
                OUTPUT_NORM,
            )
        else:
            following = token + programs
            reload = following < live
            next_token = gl.minimum(following, live - 1)
            cdna5.tdm.async_wait(0)
            gl.barrier()
            prefix_even = ()
            prefix_odd = ()
            prefix_square = gl.zeros([CHUNK], gl.float32, pair_layout)
            prefix_dot = gl.zeros([CHUNK], gl.float32, pair_layout)
            square = gl.zeros([BLOCK_ROWS, CHUNK], gl.float32, tile_layout)
            dot = gl.zeros([BLOCK_ROWS, CHUNK], gl.float32, tile_layout)
            held = ()
            for chunk in gl.static_range(CHUNKS):
                pairs = chunk * CHUNK + chunk_pairs
                mask = pairs < H // 2
                even, odd = _unpack(
                    _row_chunk(prefix_rows, chunk, CHUNK).load(pair_layout)
                )
                if HAS_DELTA:
                    delta_even, delta_odd = _unpack(
                        _row_chunk(delta_rows, chunk, CHUNK).load(pair_layout)
                    )
                    even = (even + delta_even).to(gl.bfloat16).to(gl.float32)
                    odd = (odd + delta_odd).to(gl.bfloat16).to(gl.float32)
                    _store_pairs(
                        layer_residual,
                        token * (stride_layer_t // 2) + pairs,
                        mask,
                        even,
                        odd,
                    )
                if WRITE_BLOCK:
                    _store_pairs(
                        block_residual + BLOCK_WRITE_IDX * stride_block_n.to(gl.int64),
                        token * (stride_block_t // 2) + pairs,
                        mask,
                        even,
                        odd,
                    )
                prefix_square += even * even + odd * odd
                prefix_dot += even * scorer_even[chunk] + odd * scorer_odd[chunk]
                prefix_even += (even,)
                prefix_odd += (odd,)
                words = _tile_chunk(tiles, chunk, CHUNK).load(tile_layout)
                if HOLD:
                    held += (words,)
                even, odd = _unpack(words)
                square += even * even + odd * odd
                dot += even * gl.expand_dims(
                    scorer_even[chunk], 0
                ) + odd * gl.expand_dims(scorer_odd[chunk], 0)
            # The residual rows are read; with HOLD so is the tile.
            gl.barrier()
            if HOLD:
                _issue_snapshot(
                    block_words,
                    tiles,
                    next_token,
                    reload,
                    stride_block_t,
                    stride_block_n,
                    H,
                    NUM_BLOCKS,
                    BLOCK_ROWS,
                )
            _issue_row(layer_words, prefix_rows, next_token, reload, stride_layer_t, H)
            if HAS_DELTA:
                _issue_row(
                    delta_words, delta_rows, next_token, reload, stride_delta_t, H
                )
            prefix_square_sum, prefix_dot_sum = gl.reduce(
                (prefix_square, prefix_dot), 0, _add_pair
            )
            prefix_score = prefix_dot_sum * gl.rsqrt(
                prefix_square_sum * (1.0 / H) + SCORE_EPS
            )
            square_sums, dots = gl.reduce((square, dot), 1, _add_pair)
            scores = dots * gl.rsqrt(square_sums * (1.0 / H) + SCORE_EPS)
            scores = gl.where(rows < NUM_BLOCKS, scores, -float("inf"))
            max_score = gl.maximum(gl.max(scores, axis=0), prefix_score)
            prefix_weight = gl.exp(prefix_score - max_score)
            weights = gl.exp(scores - max_score)
            # Normalize the few weights rather than every mixed element.
            inverse_denominator = 1.0 / (gl.sum(weights, axis=0) + prefix_weight)
            weights = gl.expand_dims(weights * inverse_denominator, 1)
            prefix_weight *= inverse_denominator

            mixed_square = gl.zeros([CHUNK], gl.float32, pair_layout)
            mixed_even = ()
            mixed_odd = ()
            for chunk in gl.static_range(CHUNKS):
                if HOLD:
                    even, odd = _unpack(held[chunk])
                else:
                    even, odd = _unpack(
                        _tile_chunk(tiles, chunk, CHUNK).load(tile_layout)
                    )
                # Preserve the AttnRes BF16 boundary before output RMSNorm.
                mix_even = (
                    (
                        gl.sum(weights * even, axis=0)
                        + prefix_weight * prefix_even[chunk]
                    )
                    .to(gl.bfloat16)
                    .to(gl.float32)
                )
                mix_odd = (
                    (gl.sum(weights * odd, axis=0) + prefix_weight * prefix_odd[chunk])
                    .to(gl.bfloat16)
                    .to(gl.float32)
                )
                if OUTPUT_NORM:
                    mixed_square += mix_even * mix_even + mix_odd * mix_odd
                mixed_even += (mix_even,)
                mixed_odd += (mix_odd,)
                if not HOLD and (
                    chunk == SEGMENT_END_A
                    or chunk == SEGMENT_END_B
                    or chunk == CHUNKS - 1
                ):
                    gl.barrier()
                    _issue_snapshot(
                        block_words,
                        tiles,
                        next_token,
                        reload,
                        stride_block_t,
                        stride_block_n,
                        H,
                        NUM_BLOCKS,
                        BLOCK_ROWS,
                        (chunk > SEGMENT_END_A) + (chunk > SEGMENT_END_B),
                    )
            if OUTPUT_NORM:
                inverse_rms = gl.rsqrt(
                    gl.sum(mixed_square, axis=0) * (1.0 / H) + OUTPUT_EPS
                )
            for chunk in gl.static_range(CHUNKS):
                pairs = chunk * CHUNK + chunk_pairs
                store_even = mixed_even[chunk]
                store_odd = mixed_odd[chunk]
                if OUTPUT_NORM:
                    out_even, out_odd = _unpack(out_words[chunk])
                    store_even = store_even * inverse_rms * out_even
                    store_odd = store_odd * inverse_rms * out_odd
                _store_pairs(
                    output,
                    token * (stride_output_t // 2) + pairs,
                    pairs < H // 2,
                    store_even,
                    store_odd,
                )
    cdna5.tdm.async_wait(0)


@gluon.jit(launch_metadata=_ring_launch_metadata, do_not_specialize=("tokens",))
def gluon_attn_res_ring_register_fwd_gfx1250(
    layer_residual,
    delta,
    block_residual,
    res_weight,
    score_rms_weight,
    output_rms_weight,
    output,
    live_rows,
    tokens,
    stride_layer_t: gl.constexpr,
    stride_delta_t: gl.constexpr,
    stride_block_t: gl.constexpr,
    stride_block_n: tl.int64,
    stride_output_t: gl.constexpr,
    H: gl.constexpr,
    N: gl.constexpr,
    BLOCK_ROWS: gl.constexpr,
    BLOCK_WRITE_IDX: gl.constexpr,
    HAS_DELTA: gl.constexpr,
    WRITE_BLOCK: gl.constexpr,
    SCORE_EPS: gl.constexpr,
    OUTPUT_EPS: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    HAS_LIVE_ROWS: gl.constexpr = False,
    OUTPUT_NORM: gl.constexpr = True,
):
    # gluon_attn_res_fwd_gfx1250's mix on its register tile, token for token
    # and bit for bit, in persistent programs: each token's snapshots,
    # residual and delta stage in LDS by TDM, and once they are in registers
    # the next token's load into the same LDS while the current one mixes.
    tile_layout: gl.constexpr = gl.BlockedLayout(
        [BLOCK_ROWS, _WORDS], [1, 32], [1, NUM_WARPS], [1, 0]
    )
    pair_layout: gl.constexpr = gl.SliceLayout(0, tile_layout)
    row_layout: gl.constexpr = gl.SliceLayout(1, tile_layout)
    pairs = gl.arange(0, _BLOCK_P, layout=pair_layout)
    pair_mask = pairs < H // 2
    NUM_BLOCKS: gl.constexpr = N - 1
    gl.static_assert(NUM_BLOCKS > 0, "the ring mixes snapshots")
    PREFIX_IN_TILE: gl.constexpr = NUM_BLOCKS < BLOCK_ROWS
    tiles = gl.allocate_shared_memory(gl.int32, [BLOCK_ROWS, _BLOCK_P], _TILE_SHARED)
    prefix_rows = gl.allocate_shared_memory(gl.int32, [_BLOCK_P], _ROW_SHARED)
    if HAS_DELTA:
        delta_rows = gl.allocate_shared_memory(gl.int32, [_BLOCK_P], _ROW_SHARED)
    else:
        delta_rows = prefix_rows
    block_words = block_residual.to(gl.pointer_type(gl.int32))
    layer_words = layer_residual.to(gl.pointer_type(gl.int32))
    delta_words = delta.to(gl.pointer_type(gl.int32))
    first = gl.program_id(0)
    programs = gl.num_programs(0)
    live = _live_count(live_rows, tokens, HAS_LIVE_ROWS)
    _issue_register_token(
        block_words,
        layer_words,
        delta_words,
        tiles,
        prefix_rows,
        delta_rows,
        first,
        first < live,
        stride_layer_t,
        stride_delta_t,
        stride_block_t,
        stride_block_n,
        H,
        NUM_BLOCKS,
        BLOCK_ROWS,
        HAS_DELTA,
    )
    res_even, res_odd = _load_pairs(res_weight, pairs, pair_mask)
    score_even, score_odd = _load_pairs(score_rms_weight, pairs, pair_mask)
    weight_even = res_even * score_even
    weight_odd = res_odd * score_odd
    if OUTPUT_NORM:
        out_even, out_odd = _load_pairs(output_rms_weight, pairs, pair_mask)
    rows = gl.arange(0, BLOCK_ROWS, layout=row_layout)

    for token in range(first, tokens, programs):
        if token >= live:
            _store_padding_row(
                layer_residual,
                block_residual,
                output_rms_weight,
                output,
                token,
                stride_layer_t,
                stride_block_t,
                stride_block_n,
                stride_output_t,
                H,
                BLOCK_WRITE_IDX,
                HAS_DELTA,
                WRITE_BLOCK,
                NUM_WARPS,
                OUTPUT_NORM,
            )
        else:
            following = token + programs
            cdna5.tdm.async_wait(0)
            gl.barrier()
            words = tiles.load(tile_layout)
            prefix_words = prefix_rows.load(pair_layout)
            if HAS_DELTA:
                delta_words_t = delta_rows.load(pair_layout)
            gl.barrier()
            _issue_register_token(
                block_words,
                layer_words,
                delta_words,
                tiles,
                prefix_rows,
                delta_rows,
                gl.minimum(following, live - 1),
                following < live,
                stride_layer_t,
                stride_delta_t,
                stride_block_t,
                stride_block_n,
                H,
                NUM_BLOCKS,
                BLOCK_ROWS,
                HAS_DELTA,
            )

            prefix_even, prefix_odd = _unpack(prefix_words)
            if HAS_DELTA:
                delta_even, delta_odd = _unpack(delta_words_t)
                prefix_even = (prefix_even + delta_even).to(gl.bfloat16).to(gl.float32)
                prefix_odd = (prefix_odd + delta_odd).to(gl.bfloat16).to(gl.float32)
                _store_pairs(
                    layer_residual,
                    token * (stride_layer_t // 2) + pairs,
                    pair_mask,
                    prefix_even,
                    prefix_odd,
                )
            if WRITE_BLOCK:
                _store_pairs(
                    block_residual + BLOCK_WRITE_IDX * stride_block_n.to(gl.int64),
                    token * (stride_block_t // 2) + pairs,
                    pair_mask,
                    prefix_even,
                    prefix_odd,
                )
            even, odd = _unpack(words)
            if PREFIX_IN_TILE:
                is_prefix = gl.expand_dims(rows == NUM_BLOCKS, 1)
                even = gl.where(is_prefix, gl.expand_dims(prefix_even, 0), even)
                odd = gl.where(is_prefix, gl.expand_dims(prefix_odd, 0), odd)
            scorer_even = gl.expand_dims(weight_even, 0)
            scorer_odd = gl.expand_dims(weight_odd, 0)
            square_sums, dots = gl.reduce(
                (even * even + odd * odd, even * scorer_even + odd * scorer_odd),
                1,
                _add_pair,
            )
            scores = dots * gl.rsqrt(square_sums * (1.0 / H) + SCORE_EPS)
            scores = gl.where(rows < NUM_BLOCKS + PREFIX_IN_TILE, scores, -float("inf"))
            max_score = gl.max(scores, axis=0)
            if not PREFIX_IN_TILE:
                prefix_square_sum, prefix_dot = gl.reduce(
                    (
                        prefix_even * prefix_even + prefix_odd * prefix_odd,
                        prefix_even * weight_even + prefix_odd * weight_odd,
                    ),
                    0,
                    _add_pair,
                )
                prefix_score = prefix_dot * gl.rsqrt(
                    prefix_square_sum * (1.0 / H) + SCORE_EPS
                )
                max_score = gl.maximum(max_score, prefix_score)
                prefix_weight = gl.exp(prefix_score - max_score)
            weights = gl.exp(scores - max_score)
            # Normalize the few weights rather than every mixed element.
            denominator = gl.sum(weights, axis=0)
            if not PREFIX_IN_TILE:
                denominator += prefix_weight
            inverse_denominator = 1.0 / denominator
            weights = gl.expand_dims(weights * inverse_denominator, 1)
            mixed_even = gl.sum(weights * even, axis=0)
            mixed_odd = gl.sum(weights * odd, axis=0)
            if not PREFIX_IN_TILE:
                prefix_weight *= inverse_denominator
                mixed_even += prefix_weight * prefix_even
                mixed_odd += prefix_weight * prefix_odd
            # Preserve the AttnRes BF16 boundary before output RMSNorm.
            mixed_even = mixed_even.to(gl.bfloat16).to(gl.float32)
            mixed_odd = mixed_odd.to(gl.bfloat16).to(gl.float32)
            if OUTPUT_NORM:
                inverse_rms = gl.rsqrt(
                    gl.sum(mixed_even * mixed_even + mixed_odd * mixed_odd, axis=0)
                    * (1.0 / H)
                    + OUTPUT_EPS
                )
                mixed_even = mixed_even * inverse_rms * out_even
                mixed_odd = mixed_odd * inverse_rms * out_odd
            _store_pairs(
                output,
                token * (stride_output_t // 2) + pairs,
                pair_mask,
                mixed_even,
                mixed_odd,
            )
    cdna5.tdm.async_wait(0)


@gluon.jit
def _issue_register_token(
    block_words,
    layer_words,
    delta_words,
    tiles,
    prefix_rows,
    delta_rows,
    token,
    live,
    stride_layer_t: gl.constexpr,
    stride_delta_t: gl.constexpr,
    stride_block_t: gl.constexpr,
    stride_block_n,
    H: gl.constexpr,
    NUM_BLOCKS: gl.constexpr,
    BLOCK_ROWS: gl.constexpr,
    HAS_DELTA: gl.constexpr,
):
    """Load a token's register tile, residual and delta into LDS; rows past
    NUM_BLOCKS and pairs past H / 2 load as zero."""
    snapshots = cdna5.tdm.make_tensor_descriptor(
        base=block_words + token * (stride_block_t // 2),
        shape=(NUM_BLOCKS, H // 2),
        strides=(stride_block_n // 2, 1),
        block_shape=(BLOCK_ROWS, _BLOCK_P),
        layout=_TILE_SHARED,
    )
    cdna5.tdm.async_load(snapshots, [0, 0], tiles, pred=live)
    prefix = cdna5.tdm.make_tensor_descriptor(
        base=layer_words + token * (stride_layer_t // 2),
        shape=(H // 2,),
        strides=(1,),
        block_shape=(_BLOCK_P,),
        layout=_ROW_SHARED,
    )
    cdna5.tdm.async_load(prefix, [0], prefix_rows, pred=live)
    if HAS_DELTA:
        update = cdna5.tdm.make_tensor_descriptor(
            base=delta_words + token * (stride_delta_t // 2),
            shape=(H // 2,),
            strides=(1,),
            block_shape=(_BLOCK_P,),
            layout=_ROW_SHARED,
        )
        cdna5.tdm.async_load(update, [0], delta_rows, pred=live)


def attn_res_rmsnorm_gfx1250(
    *,
    layer_residual: torch.Tensor,
    block_residual: torch.Tensor,
    res_weight: torch.Tensor,
    score_rms_weight: torch.Tensor,
    score_eps: float,
    output_rms_weight: torch.Tensor | None,
    output_eps: float,
    num_valid_blocks: int,
    delta: torch.Tensor | None = None,
    block_write_idx: int = -1,
    live_rows: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mix AttnRes candidates and apply the following RMSNorm in one launch.

    Without ``output_rms_weight`` the mixture itself is returned, rounded to
    BF16 as the norm would read it.

    ``live_rows``, an int32 device count, marks the rows from it on as zero
    padding (zero residual, delta and snapshots): their workgroups store
    what those zeros make without reading anything but the output weight.
    """
    tokens, hidden = layer_residual.shape
    if layer_residual.dtype != torch.bfloat16 or hidden not in {
        4096,
        5120,
        6144,
        7168,
        8192,
    }:
        raise ValueError(
            "gfx1250 AttnRes requires BF16 input with "
            "H in {4096, 5120, 6144, 7168, 8192}"
        )
    if not 0 <= num_valid_blocks <= 11:
        raise ValueError("gfx1250 AttnRes supports at most 11 block snapshots")
    if (
        block_residual.ndim != 3
        or block_residual.shape[0] != tokens
        or block_residual.shape[2] != hidden
    ):
        raise ValueError(
            "gfx1250 AttnRes requires token-major block storage [T, blocks, H]"
        )
    if block_residual.shape[1] < num_valid_blocks:
        raise ValueError("num_valid_blocks is outside block_residual")
    if block_write_idx >= 0 and (
        block_write_idx != num_valid_blocks
        or block_write_idx >= block_residual.shape[1]
    ):
        raise ValueError("block_write_idx must append within block_residual")
    if delta is not None and (
        delta.shape != layer_residual.shape
        or delta.dtype != layer_residual.dtype
        or delta.device != layer_residual.device
        or delta.stride(1) != 1
    ):
        raise ValueError("gfx1250 AttnRes delta must match layer_residual")
    if layer_residual.stride(1) != 1 or block_residual.stride(2) != 1:
        raise ValueError("gfx1250 AttnRes requires a contiguous hidden dimension")
    weights = (res_weight, score_rms_weight)
    if output_rms_weight is not None:
        weights += (output_rms_weight,)
    if any(
        w.dtype != torch.bfloat16 or w.shape != (hidden,) or w.stride(0) != 1
        for w in weights
    ):
        raise ValueError("gfx1250 AttnRes weights must be contiguous BF16 [H]")
    delta_tensor = layer_residual if delta is None else delta
    pair_views = (layer_residual, delta_tensor, block_residual, *weights)
    if any(t.data_ptr() % 4 for t in pair_views) or any(
        stride % 2 for t in pair_views for stride in t.stride()[:-1]
    ):
        raise ValueError("gfx1250 AttnRes reads BF16 rows as 4-byte pairs")
    if live_rows is not None and (
        live_rows.dtype != torch.int32
        or live_rows.numel() != 1
        or live_rows.device != layer_residual.device
    ):
        raise ValueError("gfx1250 AttnRes live_rows must be one int32 on the device")

    output = torch.empty_like(layer_residual)
    output_norm = output_rms_weight is not None
    output_weight = output_rms_weight if output_norm else res_weight
    ring = _ring_plan(
        tokens, hidden, num_valid_blocks, delta is not None, block_write_idx
    )
    if ring is not None:
        kernel, programs_per_cu, hold = ring
        kernel[(min(tokens, programs_per_cu * _NUM_CUS),)](
            layer_residual,
            delta_tensor,
            block_residual,
            res_weight,
            score_rms_weight,
            output_weight,
            output,
            layer_residual if live_rows is None else live_rows,
            tokens,
            stride_layer_t=layer_residual.stride(0),
            stride_delta_t=delta_tensor.stride(0),
            stride_block_t=block_residual.stride(0),
            stride_block_n=block_residual.stride(1),
            stride_output_t=output.stride(0),
            H=hidden,
            N=num_valid_blocks + 1,
            BLOCK_ROWS=triton.next_power_of_2(num_valid_blocks),
            BLOCK_WRITE_IDX=max(block_write_idx, 0),
            HAS_DELTA=delta is not None,
            WRITE_BLOCK=block_write_idx >= 0,
            SCORE_EPS=score_eps,
            OUTPUT_EPS=output_eps,
            NUM_WARPS=_STAGED_NUM_WARPS,
            HAS_LIVE_ROWS=live_rows is not None,
            OUTPUT_NORM=output_norm,
            num_warps=_STAGED_NUM_WARPS,
            **({} if hold is None else {"HOLD": hold}),
        )
        return output
    if _use_staged_tile(tokens, num_valid_blocks):
        kernel = gluon_attn_res_staged_fwd_gfx1250
        num_warps = _STAGED_NUM_WARPS
    else:
        kernel = gluon_attn_res_fwd_gfx1250
        num_warps = _num_warps(tokens, num_valid_blocks, delta is not None, hidden)
    kernel[(tokens,)](
        layer_residual,
        delta_tensor,
        block_residual,
        res_weight,
        score_rms_weight,
        output_weight,
        output,
        layer_residual if live_rows is None else live_rows,
        0 if live_rows is None else _live_floor(tokens),
        stride_layer_t=layer_residual.stride(0),
        stride_delta_t=delta_tensor.stride(0),
        stride_block_t=block_residual.stride(0),
        stride_block_n=block_residual.stride(1),
        stride_output_t=output.stride(0),
        H=hidden,
        N=num_valid_blocks + 1,
        BLOCK_ROWS=triton.next_power_of_2(max(num_valid_blocks, 1)),
        BLOCK_WRITE_IDX=max(block_write_idx, 0),
        HAS_DELTA=delta is not None,
        WRITE_BLOCK=block_write_idx >= 0,
        SCORE_EPS=score_eps,
        OUTPUT_EPS=output_eps,
        NUM_WARPS=num_warps,
        HAS_LIVE_ROWS=live_rows is not None,
        OUTPUT_NORM=output_norm,
        num_warps=num_warps,
    )
    return output


def _partial_launch_metadata(grid, kernel, args):
    """Report the modeled HBM traffic of one dual-partial launch to Proton.

    Every token reads its snapshots and writes two FP32 accumulator rows; the
    two score vectors are read once. A combine also reads each token's prefix
    and FP32 partial and writes its mix, and reads two more vectors.
    """
    hidden = args["H"]
    blocks = args["NUM_BLOCKS"]
    tokens = grid[0] // _programs_per_token(
        hidden,
        blocks,
        args.get("COLUMN_PAIRS", 0),
        args.get("SPLIT_COMBINE", False),
        args.get("NEXT_SCORES", False),
    )
    combine = args["COMBINE"]
    return {
        "name": f"{kernel.name}_n{blocks}" + ("_combine" if combine else ""),
        "flops": tokens * hidden * (10 * blocks + (10 if combine else 0)),
        "bytes": tokens * hidden * (2 * blocks + 8 + (8 if combine else 0))
        + (8 if combine else 4) * hidden,
    }


@gluon.jit
def _store_partial(
    scores, even, odd, max_ptr, sum_ptr, accumulator_ptr, token, offsets, mask
):
    """Store one side's unnormalized softmax partial over the tile rows."""
    max_score = gl.max(scores, axis=0)
    weights = gl.exp(scores - max_score)
    lane_weights = gl.expand_dims(weights, 1)
    accumulator = gl.join(
        gl.sum(lane_weights * even, axis=0), gl.sum(lane_weights * odd, axis=0)
    )
    accumulator = gl.convert_layout(
        gl.reshape(accumulator, [offsets.shape[0]]),
        offsets.type.layout,
        assert_trivial=True,
    )
    cdna5.buffer_store(accumulator, accumulator_ptr, offsets, mask=mask)
    gl.store(max_ptr + token, max_score)
    gl.store(sum_ptr + token, gl.sum(weights, axis=0))


@gluon.jit
def _store_column_partial(
    scores, even, odd, max_ptr, sum_ptr, accumulator_ptr, token, chunk, offsets, mask
):
    """``_store_partial`` over one chunk of columns. Every chunk of a token
    computes the same maximum and sum; the first one stores them."""
    max_score = gl.max(scores, axis=0)
    weights = gl.exp(scores - max_score)
    lane_weights = gl.expand_dims(weights, 1)
    accumulator = gl.join(
        gl.sum(lane_weights * even, axis=0), gl.sum(lane_weights * odd, axis=0)
    )
    accumulator = gl.convert_layout(
        gl.reshape(accumulator, [offsets.shape[0]]),
        offsets.type.layout,
        assert_trivial=True,
    )
    cdna5.buffer_store(accumulator, accumulator_ptr, offsets, mask=mask)
    if chunk == 0:
        gl.store(max_ptr + token, max_score)
        gl.store(sum_ptr + token, gl.sum(weights, axis=0))


@gluon.jit
def _column_partials(
    block_residual,
    scores,
    max_a,
    sum_a,
    accumulator_a,
    max_b,
    sum_b,
    accumulator_b,
    token,
    chunk,
    stride_block_t: gl.constexpr,
    stride_block_n,
    STRIDE_SCORE_KIND: gl.constexpr,
    STRIDE_SCORE_BLOCK: gl.constexpr,
    H: gl.constexpr,
    NUM_BLOCKS: gl.constexpr,
    BLOCK_ROWS: gl.constexpr,
    COLUMN_PAIRS: gl.constexpr,
    COLUMN_WORDS: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    """Both sides' partials over one chunk of a token's pair columns, from
    the snapshot dots and inverse RMS that an earlier launch's score programs
    reduced as the partial programs do. They are stored apart and multiplied
    here, as there, so the softmax rounds alike."""
    tile_layout: gl.constexpr = gl.BlockedLayout(
        [BLOCK_ROWS, COLUMN_WORDS], [1, 32], [1, NUM_WARPS], [1, 0]
    )
    row_layout: gl.constexpr = gl.SliceLayout(1, tile_layout)
    pairs = chunk * COLUMN_PAIRS + gl.arange(
        0, COLUMN_PAIRS, layout=gl.SliceLayout(0, tile_layout)
    )
    words = _snapshot_tile(
        block_residual,
        token * (stride_block_t // 2) + pairs,
        pairs < H // 2,
        stride_block_n,
        NUM_BLOCKS,
        BLOCK_ROWS,
        tile_layout,
    )
    rows = gl.arange(0, BLOCK_ROWS, layout=row_layout)
    valid = rows < NUM_BLOCKS
    score_offsets = rows * STRIDE_SCORE_BLOCK + token
    dots_a = cdna5.buffer_load(scores, score_offsets, mask=valid, other=0.0)
    dots_b = cdna5.buffer_load(
        scores, score_offsets + STRIDE_SCORE_KIND, mask=valid, other=0.0
    )
    inverse_rms = cdna5.buffer_load(
        scores, score_offsets + 2 * STRIDE_SCORE_KIND, mask=valid, other=0.0
    )
    even, odd = _unpack(words)
    element_layout: gl.constexpr = gl.BlockedLayout(
        [2 * COLUMN_WORDS], [32], [NUM_WARPS], [0]
    )
    elements = chunk * (2 * COLUMN_PAIRS) + gl.arange(
        0, 2 * COLUMN_PAIRS, layout=element_layout
    )
    offsets = token * H + elements
    mask = elements < H
    _store_column_partial(
        gl.where(valid, dots_a * inverse_rms, -float("inf")),
        even,
        odd,
        max_a,
        sum_a,
        accumulator_a,
        token,
        chunk,
        offsets,
        mask,
    )
    _store_column_partial(
        gl.where(valid, dots_b * inverse_rms, -float("inf")),
        even,
        odd,
        max_b,
        sum_b,
        accumulator_b,
        token,
        chunk,
        offsets,
        mask,
    )


@gluon.jit
def _snapshot_scores(
    block_residual,
    score_weight_a,
    score_weight_b,
    scores,
    eps,
    token,
    block,
    stride_block_t: gl.constexpr,
    stride_block_n,
    STRIDE_SCORE_KIND: gl.constexpr,
    STRIDE_SCORE_BLOCK: gl.constexpr,
    H: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    """One snapshot row's dots with two score vectors and its inverse RMS,
    reduced in the partial programs' tile at this warp count, which fixes
    every row's reduction tree: ``_column_partials``' inputs, bit for bit."""
    tile_layout: gl.constexpr = gl.BlockedLayout(
        [1, _WORDS], [1, 32], [1, NUM_WARPS], [1, 0]
    )
    pairs = gl.arange(0, _BLOCK_P, layout=gl.SliceLayout(0, tile_layout))
    pair_mask = pairs < H // 2
    words = _snapshot_tile(
        block_residual + block.to(gl.int64) * stride_block_n,
        token * (stride_block_t // 2) + pairs,
        pair_mask,
        stride_block_n,
        1,
        1,
        tile_layout,
    )
    a_even, a_odd = _load_pairs(score_weight_a, pairs, pair_mask)
    b_even, b_odd = _load_pairs(score_weight_b, pairs, pair_mask)
    even, odd = _unpack(words)
    a_even = gl.expand_dims(a_even, 0)
    a_odd = gl.expand_dims(a_odd, 0)
    b_even = gl.expand_dims(b_even, 0)
    b_odd = gl.expand_dims(b_odd, 0)
    square_sums, dots_a, dots_b = gl.reduce(
        (
            even * even + odd * odd,
            even * a_even + odd * a_odd,
            even * b_even + odd * b_odd,
        ),
        1,
        _add_triple,
    )
    inverse_rms = gl.rsqrt(square_sums * (1.0 / H) + eps)
    offsets = (
        block * STRIDE_SCORE_BLOCK
        + token
        + gl.arange(0, 1, layout=gl.SliceLayout(1, tile_layout))
    )
    gl.store(scores + offsets, dots_a)
    gl.store(scores + STRIDE_SCORE_KIND + offsets, dots_b)
    gl.store(scores + 2 * STRIDE_SCORE_KIND + offsets, inverse_rms)


@gluon.jit
def _load_combine_operands(
    prefix,
    combine_weight,
    output_rms_weight,
    combine_max,
    combine_sum,
    combine_accumulator,
    token,
    pairs,
    pair_mask,
    stride_prefix_t: gl.constexpr,
    H: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    """Issue the combine's loads: prefix words, block partial and weights."""
    prefix_words = cdna5.buffer_load(
        prefix.to(gl.pointer_type(gl.int32)),
        (token * (stride_prefix_t // 2) + pairs).to(gl.int32),
        mask=pair_mask,
        other=0,
    )
    element_layout: gl.constexpr = gl.BlockedLayout(
        [2 * _WORDS], [32], [NUM_WARPS], [0]
    )
    elements = gl.arange(0, 2 * _BLOCK_P, layout=element_layout)
    accumulator = cdna5.buffer_load(
        combine_accumulator, token * H + elements, mask=elements < H, other=0.0
    )
    block_max = gl.load(combine_max + token)
    block_sum = gl.load(combine_sum + token)
    weight_words = cdna5.buffer_load(
        combine_weight.to(gl.pointer_type(gl.int32)),
        pairs.to(gl.int32),
        mask=pair_mask,
        other=0,
    )
    out_words = cdna5.buffer_load(
        output_rms_weight.to(gl.pointer_type(gl.int32)),
        pairs.to(gl.int32),
        mask=pair_mask,
        other=0,
    )
    return prefix_words, accumulator, block_max, block_sum, weight_words, out_words


@gluon.jit
def _combine_prefix(
    prefix_words,
    accumulator,
    block_max,
    block_sum,
    weight_words,
    out_words,
    output,
    combine_eps,
    output_eps,
    token,
    pairs,
    pair_mask,
    stride_output_t: gl.constexpr,
    H: gl.constexpr,
):
    """Fold the prefix into a block partial and store the out-normed mix:
    ``attnres_combine``'s math (one term, BF16-rounded mix, output RMSNorm)."""
    weight_even, weight_odd = _unpack(weight_words)
    out_even, out_odd = _unpack(out_words)
    accumulator_even, accumulator_odd = gl.split(gl.reshape(accumulator, [_BLOCK_P, 2]))
    accumulator_even = gl.convert_layout(accumulator_even, pairs.type.layout)
    accumulator_odd = gl.convert_layout(accumulator_odd, pairs.type.layout)
    prefix_even, prefix_odd = _unpack(prefix_words)
    square_sum, dot = gl.reduce(
        (
            prefix_even * prefix_even + prefix_odd * prefix_odd,
            prefix_even * weight_even + prefix_odd * weight_odd,
        ),
        0,
        _add_pair,
    )
    score = dot * gl.rsqrt(square_sum / H + combine_eps)
    mix_max = gl.maximum(block_max, score)
    correction = gl.exp(block_max - mix_max)
    prefix_weight = gl.exp(score - mix_max)
    inverse_sum = 1.0 / (block_sum * correction + prefix_weight)
    mixed_even = (accumulator_even * correction + prefix_weight * prefix_even) * (
        inverse_sum
    )
    mixed_odd = (accumulator_odd * correction + prefix_weight * prefix_odd) * (
        inverse_sum
    )
    # Preserve the AttnRes BF16 boundary before output RMSNorm.
    mixed_even = mixed_even.to(gl.bfloat16).to(gl.float32)
    mixed_odd = mixed_odd.to(gl.bfloat16).to(gl.float32)
    inverse_rms = gl.rsqrt(
        gl.div_rn(
            gl.sum(mixed_even * mixed_even + mixed_odd * mixed_odd, axis=0),
            gl.full([], H, gl.float32),
        )
        + output_eps
    )
    _store_pairs(
        output,
        token * (stride_output_t // 2) + pairs,
        pair_mask,
        mixed_even * inverse_rms * out_even,
        mixed_odd * inverse_rms * out_odd,
    )


@gluon.jit(launch_metadata=_partial_launch_metadata)
def gluon_attn_res_partial_dual_gfx1250(
    block_residual,
    score_weight_a,
    score_weight_b,
    max_a,
    sum_a,
    accumulator_a,
    max_b,
    sum_b,
    accumulator_b,
    eps,
    prefix,
    combine_weight,
    output_rms_weight,
    combine_max,
    combine_sum,
    combine_accumulator,
    output,
    combine_eps,
    output_eps,
    scores,
    next_score_weight_a,
    next_score_weight_b,
    next_scores,
    stride_block_t: gl.constexpr,
    stride_block_n: tl.int64,
    stride_prefix_t: gl.constexpr,
    stride_output_t: gl.constexpr,
    H: gl.constexpr,
    NUM_BLOCKS: gl.constexpr,
    BLOCK_ROWS: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    COMBINE: gl.constexpr,
    SPLIT_COMBINE: gl.constexpr = False,
    COLUMN_PAIRS: gl.constexpr = 0,
    COLUMN_WORDS: gl.constexpr = 0,
    NEXT_SCORES: gl.constexpr = False,
    STRIDE_SCORE_KIND: gl.constexpr = 0,
    STRIDE_SCORE_BLOCK: gl.constexpr = 0,
):
    # Both block-side softmax partials of one token in the forward kernel's
    # tile: every snapshot load issues up front, one reduction yields each
    # row's square sum and both score dots, and both weighted sums are
    # lane-local. Each side stores the unnormalized (max, sum, accumulator)
    # that the AttnRes combine folds with the prefix candidate.
    #
    # COMBINE also runs that combine for this token's own input, whose block
    # partial may sit in side B's buffers: its loads issue ahead of the
    # snapshots', so it finishes while they are in flight, and the barrier
    # keeps the partial stores behind every wave's reads. SPLIT_COMBINE (a
    # combine partial in neither side's buffers) gives the combines the
    # programs after the sweeps instead, beside them.
    #
    # With SPLIT_COMBINE, COLUMN_PAIRS > 0 replaces each token's sweep by
    # programs over that many pair columns that take the snapshot scores from
    # ``scores``, and NEXT_SCORES adds a program per token and snapshot after
    # the combines that stores the scores for ``next_score_weight_a/b``.
    token = gl.program_id(0)
    tile_layout: gl.constexpr = gl.BlockedLayout(
        [BLOCK_ROWS, _WORDS], [1, 32], [1, NUM_WARPS], [1, 0]
    )
    pair_layout: gl.constexpr = gl.SliceLayout(0, tile_layout)
    row_layout: gl.constexpr = gl.SliceLayout(1, tile_layout)
    pairs = gl.arange(0, _BLOCK_P, layout=pair_layout)
    pair_mask = pairs < H // 2
    CHUNKS: gl.constexpr = (
        (H // 2 + COLUMN_PAIRS - 1) // COLUMN_PAIRS if COLUMN_PAIRS > 0 else 1
    )
    gl.static_assert(
        COLUMN_PAIRS == 0 or SPLIT_COMBINE, "column programs need split combines"
    )
    gl.static_assert(not NEXT_SCORES or SPLIT_COMBINE, "scores follow the combines")
    if SPLIT_COMBINE:
        tokens = gl.num_programs(0) // (CHUNKS + 1 + (NUM_BLOCKS if NEXT_SCORES else 0))
        if NEXT_SCORES:
            if token >= tokens * (CHUNKS + 1):
                row = token - tokens * (CHUNKS + 1)
                _snapshot_scores(
                    block_residual,
                    next_score_weight_a,
                    next_score_weight_b,
                    next_scores,
                    eps,
                    row // NUM_BLOCKS,
                    row % NUM_BLOCKS,
                    stride_block_t,
                    stride_block_n,
                    STRIDE_SCORE_KIND,
                    STRIDE_SCORE_BLOCK,
                    H,
                    NUM_WARPS,
                )
                return
        if token >= tokens * CHUNKS:
            combine_token = token - tokens * CHUNKS
            (
                prefix_words,
                combine_partial,
                combine_partial_max,
                combine_partial_sum,
                combine_words,
                out_words,
            ) = _load_combine_operands(
                prefix,
                combine_weight,
                output_rms_weight,
                combine_max,
                combine_sum,
                combine_accumulator,
                combine_token,
                pairs,
                pair_mask,
                stride_prefix_t,
                H,
                NUM_WARPS,
            )
            _combine_prefix(
                prefix_words,
                combine_partial,
                combine_partial_max,
                combine_partial_sum,
                combine_words,
                out_words,
                output,
                combine_eps,
                output_eps,
                combine_token,
                pairs,
                pair_mask,
                stride_output_t,
                H,
            )
            return
    if COLUMN_PAIRS > 0:
        _column_partials(
            block_residual,
            scores,
            max_a,
            sum_a,
            accumulator_a,
            max_b,
            sum_b,
            accumulator_b,
            token // CHUNKS,
            token % CHUNKS,
            stride_block_t,
            stride_block_n,
            STRIDE_SCORE_KIND,
            STRIDE_SCORE_BLOCK,
            H,
            NUM_BLOCKS,
            BLOCK_ROWS,
            COLUMN_PAIRS,
            COLUMN_WORDS,
            NUM_WARPS,
        )
        return
    if COMBINE and not SPLIT_COMBINE:
        (
            prefix_words,
            combine_partial,
            combine_partial_max,
            combine_partial_sum,
            combine_words,
            out_words,
        ) = _load_combine_operands(
            prefix,
            combine_weight,
            output_rms_weight,
            combine_max,
            combine_sum,
            combine_accumulator,
            token,
            pairs,
            pair_mask,
            stride_prefix_t,
            H,
            NUM_WARPS,
        )
    words = _snapshot_tile(
        block_residual,
        token * (stride_block_t // 2) + pairs,
        pair_mask,
        stride_block_n,
        NUM_BLOCKS,
        BLOCK_ROWS,
        tile_layout,
    )
    a_even, a_odd = _load_pairs(score_weight_a, pairs, pair_mask)
    b_even, b_odd = _load_pairs(score_weight_b, pairs, pair_mask)
    if COMBINE and not SPLIT_COMBINE:
        _combine_prefix(
            prefix_words,
            combine_partial,
            combine_partial_max,
            combine_partial_sum,
            combine_words,
            out_words,
            output,
            combine_eps,
            output_eps,
            token,
            pairs,
            pair_mask,
            stride_output_t,
            H,
        )
        gl.barrier()

    even, odd = _unpack(words)
    a_even = gl.expand_dims(a_even, 0)
    a_odd = gl.expand_dims(a_odd, 0)
    b_even = gl.expand_dims(b_even, 0)
    b_odd = gl.expand_dims(b_odd, 0)
    square_sums, dots_a, dots_b = gl.reduce(
        (
            even * even + odd * odd,
            even * a_even + odd * a_odd,
            even * b_even + odd * b_odd,
        ),
        1,
        _add_triple,
    )
    inverse_rms = gl.rsqrt(square_sums * (1.0 / H) + eps)
    valid = gl.arange(0, BLOCK_ROWS, layout=row_layout) < NUM_BLOCKS
    # Pair p's FP32 results land at elements (2p, 2p + 1): interleaving the
    # lane's 4 pairs gives 8 consecutive elements, which this layout states
    # so the accumulator stores vectorize.
    element_layout: gl.constexpr = gl.BlockedLayout(
        [2 * _WORDS], [32], [NUM_WARPS], [0]
    )
    elements = gl.arange(0, 2 * _BLOCK_P, layout=element_layout)
    offsets = token * H + elements
    mask = elements < H
    _store_partial(
        gl.where(valid, dots_a * inverse_rms, -float("inf")),
        even,
        odd,
        max_a,
        sum_a,
        accumulator_a,
        token,
        offsets,
        mask,
    )
    _store_partial(
        gl.where(valid, dots_b * inverse_rms, -float("inf")),
        even,
        odd,
        max_b,
        sum_b,
        accumulator_b,
        token,
        offsets,
        mask,
    )


def _check_partial_inputs(
    blocks: torch.Tensor, score_weight_a: torch.Tensor, score_weight_b: torch.Tensor
) -> None:
    hidden = blocks.shape[2]
    if blocks.dtype != torch.bfloat16 or hidden not in {4096, 5120, 6144, 7168, 8192}:
        raise ValueError(
            "gfx1250 AttnRes partials require BF16 snapshots with "
            "H in {4096, 5120, 6144, 7168, 8192}"
        )
    if blocks.shape[0] > 11:
        raise ValueError("gfx1250 AttnRes supports at most 11 block snapshots")
    if any(
        w.dtype != torch.bfloat16 or w.shape != (hidden,) or w.stride(0) != 1
        for w in (score_weight_a, score_weight_b)
    ):
        raise ValueError("gfx1250 AttnRes score weights must be contiguous BF16 [H]")
    if (
        blocks.stride(2) != 1
        or any(t.data_ptr() % 4 for t in (blocks, score_weight_a, score_weight_b))
        or any(stride % 2 for stride in blocks.stride()[:2])
    ):
        raise ValueError("gfx1250 AttnRes reads BF16 rows as 4-byte pairs")


def attn_res_partial_dual_gfx1250(
    blocks: torch.Tensor,
    score_weight_a: torch.Tensor,
    score_weight_b: torch.Tensor,
    eps: float,
    scratch_a: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    scratch_b: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> None:
    """Both AttnRes block-side softmax partials over one snapshot set.

    Args:
        blocks: Block-major BF16 snapshots ``[KB, T, H]``, at most 11.
        score_weight_a: Side A's ``rms_weight * res_weight``, BF16 ``[H]``.
        score_weight_b: Side B's product, likewise.
        eps: Score RMS epsilon.
        scratch_a: Side A's FP32 ``(max [T], sum [T], accumulator [T, H])``,
            overwritten with ``max_k s_k``, ``sum_k exp(s_k - max)`` and
            ``sum_k exp(s_k - max) v_k`` over the snapshot scores ``s_k``.
        scratch_b: Side B's outputs, likewise.
    """
    _check_partial_inputs(blocks, score_weight_a, score_weight_b)
    num_blocks, tokens, hidden = blocks.shape
    if tokens == 0:
        return
    if num_blocks == 0:
        for max_score, total, accumulator in (scratch_a, scratch_b):
            max_score.fill_(-float("inf"))
            total.zero_()
            accumulator.zero_()
        return
    num_warps = _partial_num_warps(tokens, num_blocks)
    # Without COMBINE the combine operands are never read, nor the scores
    # without COLUMN_PAIRS or NEXT_SCORES.
    gluon_attn_res_partial_dual_gfx1250[(tokens,)](
        blocks,
        score_weight_a,
        score_weight_b,
        *scratch_a,
        *scratch_b,
        float(eps),
        blocks,
        score_weight_a,
        score_weight_a,
        *scratch_a,
        blocks,
        1.0,
        1.0,
        scratch_a[0],
        score_weight_a,
        score_weight_a,
        scratch_a[0],
        stride_block_t=blocks.stride(1),
        stride_block_n=blocks.stride(0),
        stride_prefix_t=0,
        stride_output_t=0,
        H=hidden,
        NUM_BLOCKS=num_blocks,
        BLOCK_ROWS=triton.next_power_of_2(num_blocks),
        NUM_WARPS=num_warps,
        COMBINE=False,
        num_warps=num_warps,
    )


def attn_res_combine_partial_dual_gfx1250(
    prefix: torch.Tensor,
    combine_weight: torch.Tensor,
    output_rms_weight: torch.Tensor,
    combine_eps: float,
    output_eps: float,
    combine_scratch: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    output: torch.Tensor,
    blocks: torch.Tensor,
    score_weight_a: torch.Tensor,
    score_weight_b: torch.Tensor,
    eps: float,
    scratch_a: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    scratch_b: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    scores: torch.Tensor | None = None,
    next_scores: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """``attnres_combine`` and then ``attn_res_partial_dual_gfx1250`` in one
    launch.

    Each token folds ``prefix`` into ``combine_scratch``'s block partial and
    stores the out-normed mix in ``output`` before it overwrites
    ``scratch_a``/``scratch_b``, so ``combine_scratch`` may be either of them;
    one workgroup per token then runs both. Otherwise every token's combine
    runs on a workgroup of its own beside the token's partials, with the same
    results.

    Where :func:`attn_res_column_partials_serve` holds and the combine has
    programs of its own, the partials can split each token's columns over
    many programs instead, given every snapshot's score dots and inverse RMS:
    ``next_scores`` stores them for another pair of score vectors over the
    same snapshots, and a later launch at the same size takes them as
    ``scores``, with the same partials as without them.

    Args:
        prefix: BF16 residual rows ``[T, H]``.
        combine_weight: The combine's ``rms_weight * res_weight``, BF16 ``[H]``.
        output_rms_weight: Output RMSNorm weight, BF16 ``[H]``.
        combine_eps: Prefix score RMS epsilon.
        output_eps: Output RMSNorm epsilon.
        combine_scratch: FP32 ``(max [T], sum [T], accumulator [T, H])``.
        output: Contiguous BF16 ``[T, H]`` destination.
        blocks, score_weight_a, score_weight_b, eps, scratch_a, scratch_b:
            As for ``attn_res_partial_dual_gfx1250``; at least one snapshot.
        scores: FP32 ``[3, KB, T]`` (side A's dots, side B's dots, inverse
            RMS) for ``score_weight_a``/``score_weight_b`` over ``blocks``,
            from an earlier launch's ``next_scores``.
        next_scores: ``(score_weight_a, score_weight_b, scores)`` of a later
            launch over ``blocks``: BF16 ``[H]`` vectors and the FP32
            ``[3, KB, T]`` destination of their scores.

    Returns:
        ``output``.
    """
    _check_partial_inputs(blocks, score_weight_a, score_weight_b)
    num_blocks, tokens, hidden = blocks.shape
    if num_blocks == 0:
        raise ValueError("the fused AttnRes combine needs at least one snapshot")
    if (
        prefix.dtype != torch.bfloat16
        or prefix.shape != (tokens, hidden)
        or prefix.stride(1) != 1
        or prefix.stride(0) % 2
        or prefix.data_ptr() % 4
    ):
        raise ValueError("gfx1250 AttnRes prefix must be BF16 [T, H] rows of pairs")
    if (
        output.dtype != torch.bfloat16
        or output.shape != (tokens, hidden)
        or not output.is_contiguous()
    ):
        raise ValueError("gfx1250 AttnRes output must be contiguous BF16 [T, H]")
    if any(
        w.dtype != torch.bfloat16
        or w.shape != (hidden,)
        or w.stride(0) != 1
        or w.data_ptr() % 4
        for w in (combine_weight, output_rms_weight)
    ):
        raise ValueError("gfx1250 AttnRes combine weights must be contiguous BF16 [H]")
    for scratch in (combine_scratch, scratch_a, scratch_b):
        max_score, total, accumulator = scratch
        if (
            any(t.dtype != torch.float32 for t in scratch)
            or max_score.shape != (tokens,)
            or total.shape != (tokens,)
            or accumulator.shape != (tokens, hidden)
            or not all(t.is_contiguous() for t in scratch)
        ):
            raise ValueError(
                "gfx1250 AttnRes scratch must be contiguous FP32 (T, T, [T, H])"
            )
    if tokens == 0:
        return output
    num_warps = _combine_partial_num_warps(num_blocks)
    # A combine partial apart from both sides' outputs needs no ordering
    # against their stores, so its tokens take programs of their own.
    split = not any(
        _overlaps(read, written)
        for read in combine_scratch
        for written in (*scratch_a, *scratch_b)
    )
    next_weight_a, next_weight_b, next_out = (
        (score_weight_a, score_weight_b, None) if next_scores is None else next_scores
    )
    score_views = [t for t in (scores, next_out) if t is not None]
    if score_views:
        if not split or not attn_res_column_partials_serve(tokens, num_blocks):
            raise ValueError(
                "gfx1250 AttnRes column partials need combines apart from "
                "the partials, at a size attn_res_column_partials_serve takes"
            )
        _check_partial_inputs(blocks, next_weight_a, next_weight_b)
        if any(
            t.dtype != torch.float32
            or t.shape != (3, num_blocks, tokens)
            or t.stride(2) != 1
            or t.stride()[:2] != score_views[0].stride()[:2]
            for t in score_views
        ):
            raise ValueError(
                "gfx1250 AttnRes scores must be FP32 [3, KB, T] views with "
                "contiguous tokens and one layout"
            )
    column_pairs, column_words = (
        _COLUMN_TILES[num_warps] if scores is not None else (0, 0)
    )
    grid = tokens * _programs_per_token(
        hidden, num_blocks, column_pairs, split, next_out is not None
    )
    gluon_attn_res_partial_dual_gfx1250[(grid,)](
        blocks,
        score_weight_a,
        score_weight_b,
        *scratch_a,
        *scratch_b,
        float(eps),
        prefix,
        combine_weight,
        output_rms_weight,
        *combine_scratch,
        output,
        float(combine_eps),
        float(output_eps),
        scratch_a[0] if scores is None else scores,
        next_weight_a,
        next_weight_b,
        scratch_a[0] if next_out is None else next_out,
        stride_block_t=blocks.stride(1),
        stride_block_n=blocks.stride(0),
        stride_prefix_t=prefix.stride(0),
        stride_output_t=output.stride(0),
        H=hidden,
        NUM_BLOCKS=num_blocks,
        BLOCK_ROWS=triton.next_power_of_2(num_blocks),
        NUM_WARPS=num_warps,
        COMBINE=True,
        SPLIT_COMBINE=split,
        COLUMN_PAIRS=column_pairs,
        COLUMN_WORDS=column_words,
        NEXT_SCORES=next_out is not None,
        STRIDE_SCORE_KIND=score_views[0].stride(0) if score_views else 0,
        STRIDE_SCORE_BLOCK=score_views[0].stride(1) if score_views else 0,
        num_warps=num_warps,
    )
    return output


# Pair columns per column-partial program and words per lane, by the
# combined launch's warp count. With one word per lane the accumulators
# round differently from the sweep's four-word lanes.
_COLUMN_TILES = {4: (512, 4), 8: (512, 2)}
_COLUMN_MAX_TOKENS = 32


def attn_res_column_partials_serve(tokens: int, num_blocks: int) -> bool:
    """Whether ``attn_res_combine_partial_dual_gfx1250`` takes and stores
    snapshot scores for column partials at this size.

    A snapshot score is a row reduction whose order follows the launch's
    warp count, which follows the snapshot count, so the scores a launch
    stores serve a later launch over the same snapshots. One snapshot's
    sixteen-warp launch already runs at the combines' pace.
    """
    return (
        0 < tokens <= _COLUMN_MAX_TOKENS
        and 1 <= num_blocks <= 11
        and _combine_partial_num_warps(num_blocks) in _COLUMN_TILES
    )


def _programs_per_token(
    hidden: int, num_blocks: int, column_pairs: int, split: bool, next_scores: bool
) -> int:
    """A token's programs in a dual-partial launch: its sweep (or column
    chunks), then its combine and its snapshot score programs."""
    sweeps = (hidden // 2 + column_pairs - 1) // column_pairs if column_pairs else 1
    if not split:
        return sweeps
    return sweeps + 1 + (num_blocks if next_scores else 0)


def _overlaps(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Whether two tensors' storage spans share any byte."""
    a_start, b_start = a.data_ptr(), b.data_ptr()
    a_end = a_start + a.numel() * a.element_size()
    b_end = b_start + b.numel() * b.element_size()
    return a_start < b_end and b_start < a_end


# This package runs on gfx1250, and that part has 256 CUs.
_NUM_CUS = 256
_STAGED_NUM_WARPS = 4


def _use_staged_tile(tokens: int, num_valid_blocks: int) -> bool:
    """Whether the snapshots stage through LDS rather than registers.

    From four snapshots the register tile fills a compute unit's registers
    with one token, so past one token per CU the rest wait a whole round. The
    LDS-staged kernel (at most eight snapshots, 128 KB) fits two tokens per
    CU: 1.1-1.6x from 257 to 3072 tokens at 4-8 snapshots (288 tokens, eight
    snapshots: 9.0 -> 7.1 us, 10.1 -> 7.6 us with delta), even at four
    without delta. Through a token per CU the register tile is as fast.
    """
    return tokens > _NUM_CUS and 4 <= num_valid_blocks <= 8


_RING_MIN_TOKENS = 512


def _ring_plan(
    tokens: int,
    hidden: int,
    num_valid_blocks: int,
    has_delta: bool,
    block_write_idx: int,
):
    """The persistent ring launch for a mix, as ``(kernel, programs per CU,
    HOLD)`` (HOLD None for the register ring), or None to run one workgroup
    per token.

    A ring program loads its next token while it mixes the current one, and
    mixes as the per-token kernel does, bit for bit. On MI455X it is faster
    from 1024 to 8192 tokens with two snapshots, one or two with delta, and
    four to eight without delta or four with it, by 4-21% per mix: a K3.1
    forward's 187 mixes take 2.22/5.65/14.45 ms at 1024/3072/8192 tokens on
    the per-token kernels and 2.10/5.31/13.55 ms so. The other mixes keep the
    per-token kernels, which the ring matches or trails.
    """
    if tokens < _RING_MIN_TOKENS or hidden != 7168 or block_write_idx >= 0:
        return None
    if has_delta:
        if num_valid_blocks in (1, 2):
            return gluon_attn_res_ring_register_fwd_gfx1250, 2, None
        if num_valid_blocks == 4:
            return gluon_attn_res_ring_fwd_gfx1250, 3, False
        return None
    if num_valid_blocks == 2:
        return gluon_attn_res_ring_register_fwd_gfx1250, 2, None
    if num_valid_blocks == 4:
        # Four rows' chunks fit in registers for the mix.
        return gluon_attn_res_ring_fwd_gfx1250, 2, True
    if 5 <= num_valid_blocks <= 8:
        return gluon_attn_res_ring_fwd_gfx1250, 2, False
    return None


def _live_floor(tokens: int) -> int:
    """The first row whose workgroup reads the live-row count.

    A prefill graph's buckets at most double, so a replay's live rows exceed
    half its bucket, and the workgroups of the rows before need not wait for
    the count: a zero padding row among them runs the full mix, which stores
    the same zeros.
    """
    return tokens // 2


def _num_warps(
    tokens: int, num_valid_blocks: int, has_delta: bool = False, hidden: int = 0
) -> int:
    """Pick the workgroup size; every token runs on one workgroup.

    Long prefills are bandwidth-bound: four warps (one per SIMD) give each
    lane a wide register tile, so loads stay in flight without cross-warp
    reductions. Past nine snapshots four warps' registers no longer hold
    every row's loads in flight, and eight warps share the tile. Decode
    grids leave most WGPs idle and each workgroup is VALU-bound: eight warps
    suit small batches and small tiles, while wider tiles at larger batches
    spread over sixteen warps. Kimi K3's 7168-wide rows with five to eight
    snapshots run fastest on four warps, or eight with delta (48-96 rows on
    MI455X, us: eight snapshots 4.37-4.51 -> 3.42-3.60, with delta
    4.37-4.52 -> 4.26-4.36; five with delta 4.56-4.69 -> 3.61-3.73).
    """
    if tokens >= 256:
        return 8 if num_valid_blocks >= 10 else 4
    if tokens <= 16 or num_valid_blocks <= 4:
        return 8
    if hidden == 7168 and num_valid_blocks <= 8:
        return 8 if has_delta else 4
    return 16


def _partial_num_warps(tokens: int, num_blocks: int) -> int:
    """Pick the dual partial's workgroup size; every token runs on one.

    Four warps are fastest through 256 tokens except where their tile spills
    registers, at 7, 9 and 11 snapshots, and with at most two snapshots, where
    sixteen warps spread the short reduction. Longer prefills take eight warps,
    or sixteen with at most three snapshots.
    """
    if num_blocks <= 2:
        return 16
    if tokens > 256:
        return 16 if num_blocks == 3 else 8
    return 8 if num_blocks in (7, 9, 11) else 4


def _combine_partial_num_warps(num_blocks: int) -> int:
    """Pick the combined launch's workgroup size; it serves 1 to 32 tokens.

    The combine's registers make four warps spill from five snapshots on, so
    eight warps run three or more; one snapshot takes sixteen and two take
    four, as measured on MI455X.
    """
    if num_blocks == 1:
        return 16
    return 4 if num_blocks == 2 else 8


__all__ = [
    "attn_res_column_partials_serve",
    "attn_res_combine_partial_dual_gfx1250",
    "attn_res_partial_dual_gfx1250",
    "attn_res_rmsnorm_gfx1250",
]
