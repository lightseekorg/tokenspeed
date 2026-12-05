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

"""Fused Kimi K3 AttnRes mixing and output RMSNorm for gfx1250."""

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
    """One token's snapshots as a [BLOCK_ROWS, H/2] tile of BF16-pair words
    with every row of a column in the same lane; rows past NUM_BLOCKS are zero.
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
        words = gl.permute(gl.reshape(words, [_BLOCK_P, BLOCK_ROWS]), [1, 0])
    return gl.convert_layout(words, tile_layout, assert_trivial=True)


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
):
    # One workgroup per token. The N - 1 snapshots form one [BLOCK_ROWS, H/2]
    # tile of BF16 pairs whose rows all live in the same lane: every load is
    # issued up front, one reduction scores all rows, and the softmax mix is
    # lane-local. A spare tile row, when there is one, holds the current
    # residual so it is scored by the same reduction.
    token = gl.program_id(0)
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
    inverse_rms = gl.rsqrt(
        gl.sum(mixed_even * mixed_even + mixed_odd * mixed_odd, axis=0) * (1.0 / H)
        + OUTPUT_EPS
    )
    _store_pairs(
        output,
        token * (stride_output_t // 2) + pairs,
        pair_mask,
        mixed_even * inverse_rms * out_even,
        mixed_odd * inverse_rms * out_odd,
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
):
    # gluon_attn_res_fwd_gfx1250 with the token's snapshots staged in LDS by
    # one TDM load and read back in column chunks, once to score and once to
    # mix, every row of a column in one lane as there. Registers then hold a
    # chunk of the snapshots rather than all of them, so two tokens'
    # workgroups share a compute unit.
    token = gl.program_id(0)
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
        mixed_square += mix_even * mix_even + mix_odd * mix_odd
        mixed_even += (mix_even,)
        mixed_odd += (mix_odd,)
    inverse_rms = gl.rsqrt(gl.sum(mixed_square, axis=0) * (1.0 / H) + OUTPUT_EPS)
    for chunk in gl.static_range(CHUNKS):
        pairs = chunk * CHUNK + chunk_pairs
        out_even, out_odd = _unpack(out_words[chunk])
        _store_pairs(
            output,
            token * (stride_output_t // 2) + pairs,
            pairs < H // 2,
            mixed_even[chunk] * inverse_rms * out_even,
            mixed_odd[chunk] * inverse_rms * out_odd,
        )


def attn_res_rmsnorm_gfx1250(
    *,
    layer_residual: torch.Tensor,
    block_residual: torch.Tensor,
    res_weight: torch.Tensor,
    score_rms_weight: torch.Tensor,
    score_eps: float,
    output_rms_weight: torch.Tensor,
    output_eps: float,
    num_valid_blocks: int,
    delta: torch.Tensor | None = None,
    block_write_idx: int = -1,
) -> torch.Tensor:
    """Mix AttnRes candidates and apply the following RMSNorm in one launch."""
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
    weights = (res_weight, score_rms_weight, output_rms_weight)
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

    output = torch.empty_like(layer_residual)
    if _use_staged_tile(tokens, num_valid_blocks):
        kernel = gluon_attn_res_staged_fwd_gfx1250
        num_warps = _STAGED_NUM_WARPS
    else:
        kernel = gluon_attn_res_fwd_gfx1250
        num_warps = _num_warps(tokens, num_valid_blocks)
    kernel[(tokens,)](
        layer_residual,
        delta_tensor,
        block_residual,
        res_weight,
        score_rms_weight,
        output_rms_weight,
        output,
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
        num_warps=num_warps,
    )
    return output


def _partial_launch_metadata(grid, kernel, args):
    """Report the modeled HBM traffic of one dual-partial launch to Proton.

    Every token reads its snapshots and writes two FP32 accumulator rows; the
    two score vectors are read once. A combine also reads each token's prefix
    and FP32 partial and writes its mix, and reads two more vectors.
    """
    tokens = grid[0] // 2 if args.get("SPLIT_COMBINE") else grid[0]
    hidden = args["H"]
    blocks = args["NUM_BLOCKS"]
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
    # grid's second half instead, beside the sweeps.
    token = gl.program_id(0)
    tile_layout: gl.constexpr = gl.BlockedLayout(
        [BLOCK_ROWS, _WORDS], [1, 32], [1, NUM_WARPS], [1, 0]
    )
    pair_layout: gl.constexpr = gl.SliceLayout(0, tile_layout)
    row_layout: gl.constexpr = gl.SliceLayout(1, tile_layout)
    pairs = gl.arange(0, _BLOCK_P, layout=pair_layout)
    pair_mask = pairs < H // 2
    if SPLIT_COMBINE:
        tokens = gl.num_programs(0) // 2
        if token >= tokens:
            combine_token = token - tokens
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
    # Without COMBINE the combine operands are never read.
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
) -> torch.Tensor:
    """``attnres_combine`` and then ``attn_res_partial_dual_gfx1250`` in one
    launch.

    Each token folds ``prefix`` into ``combine_scratch``'s block partial and
    stores the out-normed mix in ``output`` before it overwrites
    ``scratch_a``/``scratch_b``, so ``combine_scratch`` may be either of them;
    one workgroup per token then runs both. Otherwise every token's combine
    runs on a workgroup of its own beside the token's partials, with the same
    results.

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
    gluon_attn_res_partial_dual_gfx1250[(2 * tokens if split else tokens,)](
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
        num_warps=num_warps,
    )
    return output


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


def _num_warps(tokens: int, num_valid_blocks: int) -> int:
    """Pick the workgroup size; every token runs on one workgroup.

    Long prefills are bandwidth-bound: four warps (one per SIMD) give each
    lane a wide register tile, so loads stay in flight without cross-warp
    reductions. Past nine snapshots four warps' registers no longer hold
    every row's loads in flight, and eight warps share the tile. Decode
    grids leave most WGPs idle and each workgroup is VALU-bound: eight warps
    suit small batches and small tiles, while wider tiles at larger batches
    spread over sixteen warps.
    """
    if tokens >= 256:
        return 8 if num_valid_blocks >= 10 else 4
    if tokens <= 16 or num_valid_blocks <= 4:
        return 8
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
    "attn_res_combine_partial_dual_gfx1250",
    "attn_res_partial_dual_gfx1250",
    "attn_res_rmsnorm_gfx1250",
]
