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

"""PPU scoring for ragged groups of up to eight queries and wide prefill tiles."""

from tokenspeed_kernel_ppu._triton import tl, triton
from tokenspeed_kernel_ppu.ops.attention.qsa.topk import (
    score_groups,
    score_query_groups,
    score_tile,
)


@triton.jit(do_not_specialize=["num_query_groups"])
def score_blocks_kernel(
    query,
    key_cache,
    page_table,
    request_indices,
    complete_blocks,
    logits,
    num_heads,
    head_dim,
    num_blocks,
    num_query_groups,
    page_size,
    stride_q_n,
    stride_q_h,
    stride_q_d,
    stride_k_n,
    stride_k_d,
    stride_request,
    stride_complete,
    stride_pt_b,
    stride_pt_c,
    stride_l_n,
    BLOCK_N: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    QUERY_GROUP_SIZE: tl.constexpr,
    LOOP_QUERY_GROUPS: tl.constexpr,
):
    QUERY_TILE: tl.constexpr = triton.next_power_of_2(QUERY_GROUP_SIZE)
    group_start = tl.program_id(0)
    group_step = tl.num_programs(0)
    if LOOP_QUERY_GROUPS:
        group_iterations = tl.cdiv(num_query_groups - group_start, group_step)
    else:
        group_iterations = 1
    for iteration in range(group_iterations):
        group = group_start + iteration * group_step
        row = group.to(tl.int64) * QUERY_GROUP_SIZE
        tile = tl.program_id(1)
        # Every group stays within one request, but each query keeps its own
        # complete-block frontier and output row.
        request = tl.load(request_indices + row * stride_request).to(tl.int64)
        query_offsets = tl.arange(0, QUERY_TILE)
        complete = tl.load(
            complete_blocks + (row + query_offsets) * stride_complete,
            mask=query_offsets < QUERY_GROUP_SIZE,
            other=0,
        ).to(tl.int64)
        max_complete = tl.minimum(tl.max(complete, axis=0), num_blocks)
        # The grid stays bounded during graph replay. Each CTA walks only its
        # valid tiles, reusing Q when a request outgrows the launch width.
        if tile * BLOCK_N < max_complete:
            head_offsets = tl.arange(0, BLOCK_H * QUERY_TILE)
            dim_offsets = tl.arange(0, BLOCK_D)
            head_mask = head_offsets % BLOCK_H < num_heads
            if QUERY_GROUP_SIZE != QUERY_TILE:
                head_mask &= head_offsets < BLOCK_H * QUERY_GROUP_SIZE
            dim_mask = dim_offsets < head_dim
            q = tl.load(
                query
                + (row + head_offsets[:, None] // BLOCK_H) * stride_q_n
                + (head_offsets[:, None] % BLOCK_H) * stride_q_h
                + dim_offsets[None, :] * stride_q_d,
                mask=head_mask[:, None] & dim_mask[None, :],
                other=0.0,
            )
            if key_cache.dtype.element_ty == tl.float8e4nv:
                q = q.to(tl.float8e4nv)
            for start in range(
                tile * BLOCK_N, max_complete, tl.num_programs(1) * BLOCK_N
            ):
                block_ids = start + tl.arange(0, BLOCK_N)
                valid = block_ids < max_complete
                columns = (block_ids // page_size).to(tl.int64)
                offsets = block_ids % page_size
                pages = tl.load(
                    page_table + request * stride_pt_b + columns * stride_pt_c,
                    mask=valid,
                    other=0,
                ).to(tl.int64)
                slots = pages * page_size + offsets
                keys = tl.load(
                    key_cache
                    + slots[None, :] * stride_k_n
                    + dim_offsets[:, None] * stride_k_d,
                    mask=valid[None, :] & dim_mask[:, None],
                    other=0.0,
                )
                scores = tl.dot(q, keys, out_dtype=tl.float32)
                scores = tl.maximum(scores, 0.0)
                scores = tl.sum(
                    tl.reshape(
                        tl.where(head_mask[:, None], scores, 0.0),
                        (QUERY_TILE, BLOCK_H, BLOCK_N),
                    ),
                    axis=1,
                )
                tl.store(
                    logits
                    + (row + query_offsets[:, None]) * stride_l_n
                    + block_ids[None, :],
                    scores,
                    mask=valid[None, :] & (block_ids[None, :] < complete[:, None]),
                )


def score_blocks_into(
    query,
    key_cache,
    page_table,
    request_indices,
    complete_blocks,
    logits,
    *,
    page_size,
    queries_per_request,
    score_grid,
    max_active_ctas,
    sm_count,
    warming,
):
    """Score variable-width query groups using the resident PPU grid."""
    rows, num_blocks = logits.shape
    group, limit = score_query_groups(query, rows, num_blocks, queries_per_request)
    groups = rows // group
    heads, dim = query.shape[1:3]
    block_h = 1 << (heads - 1).bit_length()
    block_d = 1 << (dim - 1).bit_length()
    args = (
        query,
        key_cache,
        page_table,
        request_indices,
        complete_blocks,
        logits,
        heads,
        dim,
        num_blocks,
        groups,
        page_size,
        query.stride(0),
        query.stride(1),
        query.stride(2),
        key_cache.stride(0),
        key_cache.stride(2),
        request_indices.stride(0),
        complete_blocks.stride(0),
        page_table.stride(0),
        page_table.stride(1),
        logits.stride(0),
    )

    def specialize(inputs, width, loop):
        block_n, stages = score_tile(width)
        constants = (block_n, block_h, block_d, width, loop)
        compiled = score_blocks_kernel.warmup(
            *inputs, *constants, grid=(1,), num_warps=4, num_stages=stages
        )
        return compiled, constants

    if warming:
        # Compile every reachable stride class for ragged and grouped requests.
        warm_args = list(args)
        for columns in ((1,) if page_size % 16 == 0 else (1, 16, 17)):
            warm_args[8] = warm_args[-1] = columns * page_size
            for stride in (1, 16, 17):
                warm_args[-3] = stride
                for width in score_groups(limit):
                    for loop in (False, True):
                        variant, _ = specialize(warm_args, width, loop)
                        max_active_ctas(variant)

    # The loop costs registers even on a single iteration. Only enable it
    # when the loop-free specialization cannot cover all groups in its grid.
    compiled, constants = specialize(args, group, False)
    block_n = constants[0]
    tiles = (num_blocks + block_n - 1) // block_n
    grid = score_grid(compiled, groups, tiles, sm_count)
    if grid[0] < groups:
        compiled, constants = specialize(args, group, True)
        grid = score_grid(compiled, groups, tiles, sm_count)
    compiled[grid](*args, *constants)
