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


"""In-house MoE block-aligned expert sort for the gfx950 A4W4 prefill path.

Produces the block-aligned sorted routing metadata the package prefill stage
kernels consume. It launches entirely on the *caller's* CUDA stream and
performs **no** device-to-host synchronization, so the whole prefill path is
CUDA-graph capturable.

The routing buffers are sized to the worst case. Valid expert blocks and every
slot within their padded ranges are written by the scatter stage; padding token
IDs use ``(topk << 24) | M``. The stage kernels use the device-side valid count
and mask token fields ``>= M``, so launch grids remain deterministic with no
host readback.

Implemented in Triton Gluon (``@gluon.jit``) to match the AMD-kernel convention
for this package. The algorithm is a four-stage block-aligned sort: vectorized
per-chunk expert histograms, a column prefix sum, block-padded per-expert
offsets, and a vectorized scatter. Chunk prefix sums preserve source-token
locality across chunks; atomics assign ranks only among routes in the same
chunk.

Output contract::

    max_num_tokens_padded = floor((R + min(E, R) * (B - 1)) / B) * B
                            where R = M * TOPK
    max_num_m_blocks      = ceil(max_num_tokens_padded / B)
    sorted_ids            (max_num_tokens_padded,) int32
        low 24 bits = token_id, high bits = topk slot; padding = (TOPK << 24) | M
    sorted_weights        (max_num_tokens_padded,) float32; padding is unused
    sorted_expert_ids     (max_num_m_blocks,)       int32; valid blocks are written
    num_valid_ids         (2,) int32; [0] = total padded slots, [1] = M
    out                   (M, model_dim) uninitialized ``out_dtype`` buffer
                          (stage2 overwrites/zeros it; see wrapper note)
"""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.launch_cache import cached_launch

# Warp count for the vectorized (prefix-sum) stages. Must match the hardcoded
# ``warps_per_cta`` (the ``4`` in ``gl.BlockedLayout([1], [64], [4], [0])``)
# inside stage2/stage3 -- Gluon kernels cannot read plain Python globals, so the
# layout literal and this launch constant are kept in sync by hand.
_SCAN_NUM_WARPS = 4
# Routes per vector step (4-warp layout width), fixed so one binary serves every chunk.
_ROUTE_TILE = 256
# Route tile of the one-chunk histogram program.
_SINGLE_CHUNK_HIST_TILE = 1024


def _small_sort_launch_metadata(grid, kernel, args):
    """Report single-chunk route-sort traffic to Proton."""
    numel = args["numel"]
    num_experts = args["num_experts"]
    int_bytes = args["topk_ids_ptr"].element_size()
    return {
        "name": kernel.name,
        "bytes": (numel + 3 * num_experts + 3) * int_bytes,
    }


def _max_padded_route_capacity(
    num_routes: int,
    num_experts: int,
    block_size: int,
) -> int:
    """Bound block-padded routes by the maximum number of nonempty experts."""

    if num_routes < 0 or num_experts < 0 or block_size <= 0:
        raise ValueError(
            "route/expert counts must be nonnegative and block_size positive"
        )
    max_nonempty_experts = min(num_routes, num_experts)
    upper_bound = num_routes + max_nonempty_experts * (block_size - 1)
    # The actual padded extent is block-aligned, so the largest multiple no
    # greater than the per-expert padding bound is sufficient.
    return upper_bound // block_size * block_size


@gluon.jit
def _route_chunk(pid, HALF_OWNER_CHUNKS: gl.constexpr):
    # Visit all four owners' early halves before any late half. Counts
    # and scatter share this permutation, keeping route IDs physical.
    if HALF_OWNER_CHUNKS:
        half = pid // HALF_OWNER_CHUNKS
        return (
            (half % 4) * 2 + half // 4
        ) * HALF_OWNER_CHUNKS + pid % HALF_OWNER_CHUNKS
    return pid


@cached_launch
@gluon.jit(do_not_specialize=("numel", "tokens_per_program"))
def _moe_sorting_stage1_kernel(
    topk_ids_ptr,  # (numel,) int32, row-major (M, TOPK)
    tokens_cnts_ptr,  # (num_programs + 1, E) int32
    num_experts: gl.constexpr,
    # Route and program counts follow the batch; runtime so shapes share one binary.
    numel,
    tokens_per_program,
    EXPERT_START: gl.constexpr,
    ROUTE_TILE: gl.constexpr,
    EXPERT_PAD: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    HALF_OWNER_CHUNKS: gl.constexpr,
):
    """Vectorized per-program expert histogram.

    Program ``pid`` counts its input chunk and writes row ``pid + 1`` of
    ``tokens_cnts``. The column scan starts at the zero row and follows
    program order even when the programs visit chunks out of order.
    """
    pid = gl.program_id(0)
    input_chunk = _route_chunk(pid, HALF_OWNER_CHUNKS)
    route_layout: gl.constexpr = gl.BlockedLayout([1], [64], [NUM_WARPS], [0])
    expert_layout: gl.constexpr = gl.BlockedLayout([1], [64], [NUM_WARPS], [0])
    route = gl.arange(0, ROUTE_TILE, layout=route_layout)
    histogram = gl.zeros([EXPERT_PAD], gl.int32, layout=expert_layout)
    for start in range(0, tokens_per_program, ROUTE_TILE):
        idx = input_chunk * tokens_per_program + start + route
        valid = (start + route < tokens_per_program) & (idx < numel)
        expert_id = gl.load(
            topk_ids_ptr + idx,
            mask=valid,
            other=EXPERT_START + num_experts,
        )
        expert_id -= EXPERT_START
        valid &= (expert_id >= 0) & (expert_id < num_experts)
        safe_expert = gl.where(valid, expert_id, num_experts)
        histogram += gl.histogram(
            safe_expert,
            EXPERT_PAD,
            mask=valid,
            layout=expert_layout,
        ).to(gl.int32)
    expert = gl.arange(0, EXPERT_PAD, layout=expert_layout)
    off_c = (pid + 1) * num_experts
    if pid == 0:
        gl.store(
            tokens_cnts_ptr + expert,
            gl.zeros([EXPERT_PAD], gl.int32, layout=expert_layout),
            mask=expert < num_experts,
        )
    gl.store(
        tokens_cnts_ptr + off_c + expert,
        histogram,
        mask=expert < num_experts,
    )


@gluon.jit(
    launch_metadata=_small_sort_launch_metadata,
    do_not_specialize=("m_total", "numel", "block_shift"),
)
def gluon_mxfp4_moe_sort_histogram_prefix_gfx950(
    topk_ids_ptr,
    tokens_cnts_ptr,
    cumsum_ptr,
    num_valid_ids_ptr,
    m_total,
    num_experts: gl.constexpr,
    numel,
    block_shift,
    EXPERT_START: gl.constexpr,
    ROUTE_TILE: gl.constexpr,
    EXPERT_PAD: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    """Fuse the one-chunk histogram and padded expert prefix scan."""
    layout: gl.constexpr = gl.BlockedLayout([1], [64], [NUM_WARPS], [0])
    route = gl.arange(0, ROUTE_TILE, layout=layout)
    histogram = gl.zeros([EXPERT_PAD], gl.int32, layout=layout)
    for start in range(0, numel, ROUTE_TILE):
        valid = start + route < numel
        expert_id = gl.load(
            topk_ids_ptr + start + route,
            mask=valid,
            other=EXPERT_START + num_experts,
        )
        expert_id -= EXPERT_START
        valid &= (expert_id >= 0) & (expert_id < num_experts)
        safe_expert = gl.where(valid, expert_id, num_experts)
        histogram += gl.histogram(
            safe_expert,
            EXPERT_PAD,
            mask=valid,
            layout=layout,
        ).to(gl.int32)

    expert = gl.arange(0, EXPERT_PAD, layout=layout)
    expert_valid = expert < num_experts
    gl.store(
        tokens_cnts_ptr + expert,
        gl.zeros([EXPERT_PAD], gl.int32, layout=layout),
        mask=expert_valid,
    )
    gl.store(
        tokens_cnts_ptr + num_experts + expert,
        histogram,
        mask=expert_valid,
    )
    padded = ((histogram + (1 << block_shift) - 1) >> block_shift) << block_shift
    padded = gl.where(expert_valid, padded, 0)
    inclusive = gl.cumsum(padded, 0)
    gl.store(cumsum_ptr, 0)
    gl.store(cumsum_ptr + 1 + expert, inclusive, mask=expert_valid)
    gl.store(num_valid_ids_ptr, gl.sum(padded))
    gl.store(num_valid_ids_ptr + 1, m_total)


@cached_launch
@gluon.jit(do_not_specialize=("num_programs",))
def _moe_sorting_stage2_kernel(
    tokens_cnts_ptr,  # (num_programs + 1, E) int32
    num_experts: gl.constexpr,
    # Route and program counts follow the batch; runtime so shapes share one binary.
    num_programs,
    PROGRAM_PAD: gl.constexpr,
):
    """Column-wise inclusive prefix sum over programs (vectorized).

    Program ``pid`` owns expert column ``pid`` and turns per-program counts into
    the running start offset of each program's tokens *within* that expert:
    after this pass ``tokens_cnts[p][pid]`` == number of expert-``pid`` tokens
    contributed by programs ``0..p-1``. Row 0 stays the zero base.
    """
    pid = gl.program_id(0)
    layout: gl.constexpr = gl.BlockedLayout([1], [64], [4], [0])
    rows = gl.arange(0, PROGRAM_PAD, layout=layout)
    mask = rows < num_programs
    offs = (rows + 1) * num_experts + pid
    cnt = gl.load(tokens_cnts_ptr + offs, mask=mask, other=0)
    inclusive = gl.cumsum(cnt, 0)
    gl.store(tokens_cnts_ptr + offs, inclusive, mask=mask)


@cached_launch
@gluon.jit(do_not_specialize=("m_total", "num_programs", "block_shift"))
def _moe_sorting_stage3_kernel(
    num_valid_ids_ptr,  # (2,) int32
    tokens_cnts_ptr,  # (num_programs + 1, E) int32
    cumsum_ptr,  # (E + 1,) int32
    m_total,  # python int -> int32 scalar
    num_experts: gl.constexpr,
    # Route and program counts follow the batch; runtime so shapes share one binary.
    num_programs,
    block_shift,
    E_PAD: gl.constexpr,
):
    """Block-aligned per-expert slot offsets (single program, vectorized).

    ``cumsum[e + 1]`` becomes the first sorted slot owned by expert ``e + 1``
    (``cumsum[0] == 0``); each expert's token run is padded up to a multiple of
    ``1 << block_shift`` so the next expert starts on a block boundary.
    ``num_valid_ids[0]`` is the total padded extent; ``num_valid_ids[1]``
    carries ``M`` (the token count) in the second slot.
    """
    layout: gl.constexpr = gl.BlockedLayout([1], [64], [4], [0])
    e = gl.arange(0, E_PAD, layout=layout)
    mask = e < num_experts
    off_last = num_programs * num_experts
    cnt = gl.load(tokens_cnts_ptr + off_last + e, mask=mask, other=0)
    padded = ((cnt + (1 << block_shift) - 1) >> block_shift) << block_shift
    inclusive = gl.cumsum(padded, 0)
    gl.store(cumsum_ptr, 0)
    gl.store(cumsum_ptr + 1 + e, inclusive, mask=mask)
    gl.store(num_valid_ids_ptr + 0, gl.sum(padded))
    gl.store(num_valid_ids_ptr + 1, m_total)


@gluon.jit
def _earlier_same_expert_routes(
    topk_ids_ptr,
    chunk_start,
    chunk_routes,
    first_route,
    expert_id,
    ROUTE_TILE: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    route_layout: gl.constexpr,
):
    """Count, for each route of a tile, the earlier chunk routes with its expert.

    The tile holds chunk routes ``first_route + [0, ROUTE_TILE)``. Each lane
    keeps one route and compares it with 64 chunk IDs per step held in its
    own registers, so the count needs no cross-lane reduction.
    """
    COLUMNS: gl.constexpr = 64
    matrix: gl.constexpr = gl.BlockedLayout(
        [1, COLUMNS], [64, 1], [NUM_WARPS, 1], [1, 0]
    )
    rows: gl.constexpr = gl.SliceLayout(1, matrix)
    columns: gl.constexpr = gl.SliceLayout(0, matrix)
    route = first_route + gl.arange(0, ROUTE_TILE, layout=rows)
    expert = gl.convert_layout(expert_id, rows)
    count = gl.zeros([ROUTE_TILE], gl.int32, layout=rows)
    # Routes after this tile's last one are never earlier.
    for first in range(0, gl.minimum(chunk_routes, first_route + ROUTE_TILE), COLUMNS):
        column = first + gl.arange(0, COLUMNS, layout=columns)
        other = gl.load(
            topk_ids_ptr + chunk_start + column, mask=column < chunk_routes, other=-1
        )
        same = (expert[:, None] == other[None, :]) & (column[None, :] < route[:, None])
        count += gl.sum(same.to(gl.int32), 1)
    return gl.convert_layout(count, route_layout)


@cached_launch
@gluon.jit(
    do_not_specialize=("num_programs", "block_shift", "numel", "tokens_per_program")
)
def _moe_sorting_stage4_kernel(
    topk_ids_ptr,  # (numel,) int32
    topk_weights_ptr,  # (numel,) float32
    sorted_ids_ptr,  # (max_num_tokens_padded,) int32
    sorted_weights_ptr,  # (max_num_tokens_padded,) float32
    expert_ids_ptr,  # (max_num_m_blocks,) int32
    tokens_cnts_ptr,  # (num_programs + 1, E) int32
    cumsum_ptr,  # (E + 1,) int32
    route_rank_ptr,  # (numel,) int32 when WRITE_RANKS
    num_experts: gl.constexpr,
    # Route and program counts follow the batch; runtime so shapes share one binary.
    num_programs,
    block_shift,
    numel,
    tokens_per_program,
    TOPK: gl.constexpr,
    EXPERT_START: gl.constexpr,
    ROUTE_TILE: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    DETERMINISTIC: gl.constexpr,
    SINGLE_CHUNK: gl.constexpr,
    WRITE_RANKS: gl.constexpr,
    WRITE_LOCAL_MAP: gl.constexpr,
    HALF_OWNER_CHUNKS: gl.constexpr,
):
    """Fill ``expert_ids`` block map and scatter routed rows + weights.

    Expert programs write their block maps and padding, while route programs
    scatter one input chunk. Stage 2 gives each chunk a disjoint sub-range of
    every expert. Within a chunk, atomics assign ranks in arrival order, or,
    with ``DETERMINISTIC``, each route takes the count of earlier routes in the
    chunk with the same expert, so the sorted order depends only on the IDs.

    With ``SINGLE_CHUNK`` every route belongs to one chunk, counted by the
    one-program histogram, and the route programs scatter slices of it. With
    ``WRITE_RANKS`` each route also records its sorted slot (-1 when not
    local) in ``route_rank``. With ``WRITE_LOCAL_MAP`` that destination holds
    the input index for local routes instead.
    """
    pid = gl.program_id(0)

    if pid < num_experts:
        # Initialize only padding so these writes never overlap real routes.
        start_slot = gl.load(cumsum_ptr + pid)
        end_slot = gl.load(cumsum_ptr + pid + 1)
        padding_layout: gl.constexpr = gl.BlockedLayout([1], [64], [NUM_WARPS], [0])
        tile_offsets = gl.arange(0, ROUTE_TILE, layout=padding_layout)
        padding_id = (TOPK << 24) | (numel // TOPK)
        for slot in range(start_slot, end_slot, 1 << block_shift):
            gl.store(expert_ids_ptr + (slot >> block_shift), pid)
        if SINGLE_CHUNK:
            total_count = gl.load(tokens_cnts_ptr + num_experts + pid)
        else:
            total_count = gl.load(tokens_cnts_ptr + num_programs * num_experts + pid)
        for padding_start in range(start_slot + total_count, end_slot, ROUTE_TILE):
            padding_slots = padding_start + tile_offsets
            gl.store(
                sorted_ids_ptr + padding_slots,
                padding_id,
                mask=padding_slots < end_slot,
            )

    if pid < num_programs:
        input_chunk = _route_chunk(pid, HALF_OWNER_CHUNKS)
        route_layout: gl.constexpr = gl.BlockedLayout([1], [64], [NUM_WARPS], [0])
        route = gl.arange(0, ROUTE_TILE, layout=route_layout)
        one = gl.full([ROUTE_TILE], 1, gl.int32, layout=route_layout)
        for start in range(0, tokens_per_program, ROUTE_TILE):
            idx = input_chunk * tokens_per_program + start + route
            valid = (start + route < tokens_per_program) & (idx < numel)
            expert_id = gl.load(topk_ids_ptr + idx, mask=valid, other=EXPERT_START)
            expert_id -= EXPERT_START
            valid &= (expert_id >= 0) & (expert_id < num_experts)
            safe_expert = gl.where(valid, expert_id, 0)
            # The chunk's cursor row in tokens_cnts and its route range.
            if SINGLE_CHUNK:
                chunk = 0
                chunk_start = 0
                chunk_routes = numel
                first_route = input_chunk * tokens_per_program + start
            else:
                chunk = pid
                chunk_start = input_chunk * tokens_per_program
                chunk_routes = gl.minimum(
                    tokens_per_program, numel - input_chunk * tokens_per_program
                )
                first_route = start
            if DETERMINISTIC:
                cursor = gl.load(
                    tokens_cnts_ptr + chunk * num_experts + safe_expert,
                    mask=valid,
                    other=0,
                ) + _earlier_same_expert_routes(
                    topk_ids_ptr,
                    chunk_start,
                    chunk_routes,
                    first_route,
                    expert_id + EXPERT_START,
                    ROUTE_TILE,
                    NUM_WARPS,
                    route_layout,
                )
            else:
                cursor = gl.atomic_add(
                    tokens_cnts_ptr + chunk * num_experts + safe_expert,
                    one,
                    mask=valid,
                    sem="relaxed",
                    scope="gpu",
                )
            rank = cursor + gl.load(cumsum_ptr + safe_expert, mask=valid, other=0)
            token_id = idx // TOPK
            topk_id = idx % TOPK
            packed = (topk_id << 24) | token_id
            gl.store(sorted_ids_ptr + rank, packed, mask=valid)
            weight = gl.load(topk_weights_ptr + idx, mask=valid, other=0.0)
            gl.store(sorted_weights_ptr + rank, weight, mask=valid)
            if WRITE_RANKS:
                gl.store(
                    route_rank_ptr + idx,
                    gl.where(valid, idx if WRITE_LOCAL_MAP else rank, -1),
                    mask=(start + route < tokens_per_program) & (idx < numel),
                )


def route_chunks(
    numel: int,
    num_experts: int,
    *,
    use_minimum_route_chunks: bool,
    runtime_rows: bool,
) -> tuple[int, int, int]:
    """Split ``numel`` routes into sort programs.

    Returns:
        ``(programs, routes per program, route tile width)``; the tile width is
        a compile-time value of the sort kernels.
    """
    # Keep route chunks at a practical vector width. The chunk prefix scan
    # preserves their source order even when there are fewer experts than
    # required route programs.
    max_routes_per_program = 32 if runtime_rows else 1024
    num_programs = triton.cdiv(numel, max_routes_per_program)
    if not use_minimum_route_chunks:
        num_programs = max(num_experts, num_programs)
    tokens_per_program = triton.cdiv(numel, num_programs)
    # A lone program holds at most 1024 routes, where one vector beats looping over 256.
    route_tile = (
        max(_ROUTE_TILE, triton.next_power_of_2(tokens_per_program))
        if num_programs == 1
        else _ROUTE_TILE
    )
    return num_programs, tokens_per_program, route_tile


def single_chunk_histogram_tile(numel: int) -> int:
    """Route tile of the one-program histogram for a one-chunk sort of numel routes."""
    return max(_ROUTE_TILE, min(_SINGLE_CHUNK_HIST_TILE, triton.next_power_of_2(numel)))


def gluon_moe_sorting(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    num_experts: int,
    model_dim: int,
    out_dtype: torch.dtype,
    block_size: int,
    *,
    use_minimum_route_chunks: bool,
    runtime_rows: bool,
    deterministic_order: bool,
    single_chunk: bool,
    owner_rows: int | None = None,
    expert_start: int = 0,
    out: torch.Tensor | None = None,
    route_rank: torch.Tensor | None = None,
    local_route_map: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Block-aligned expert sort producing sorted routing metadata.

    Runs four small Gluon kernels on the *current* CUDA stream with no
    device-to-host synchronization (see the module docstring for the output
    contract).

    Args:
        topk_ids: ``(M, TOPK)`` int32 expert assignments. IDs outside the
            contiguous local expert range are treated as unrouted and skipped.
        topk_weights: ``(M, TOPK)`` float32 routing weights, same layout.
        num_experts: number of local experts ``E`` represented by this sort.
        model_dim: hidden dim of the ``out`` buffer.
        out_dtype: dtype of the ``out`` buffer (bf16 in production).
        block_size: per-expert padding granularity ``B`` (the stage BLOCK_M).
        use_minimum_route_chunks: use the minimum route-program count and fuse
            the one-program histogram and prefix scan. Short prefills select
            this; larger prefills preserve their locality-oriented chunk count.
        runtime_rows: retain the fixed 32-route bound for medium batches.
            Every path already passes row and chunk counts as runtime values.
        deterministic_order: order the routes of each expert by their flat
            top-k index, so identical IDs give identical sorted rows on every
            rank and call. Otherwise routes within a chunk keep arrival order.
            Each route is compared with every earlier route of its chunk, so
            the cost grows with the chunk length.
        owner_rows: optional rows per owner. Group the first half of every
            owner before any second half, keeping physical token IDs.
        expert_start: global ID of local expert zero.
        out: optional preallocated ``(M, model_dim)`` output buffer.
        single_chunk: sort every route as one chunk in two launches: the
            one-program histogram and prefix scan, then the scatter, with
            route programs sharing the chunk's cursors. For decode-sized
            route counts, where the histogram is short.
        route_rank: optional contiguous int32 ``(M * TOPK,)`` destination for
            each route's sorted slot, -1 for routes outside the local experts.
        local_route_map: alternative destination of the same shape and type
            for each local route's input index, -1 for nonlocal routes. The
            destination must be disjoint from the sort inputs.

    Returns:
        ``(sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, out)``
        with shapes/semantics matching ``moe_sorting(..., accumulate=True)``.
    """
    assert topk_ids.dim() == 2, "topk_ids must be (M, TOPK)"
    assert topk_weights.shape == topk_ids.shape, "topk_weights must match topk_ids"
    device = topk_ids.device

    M, topk = topk_ids.shape
    numel = M * topk
    E = int(num_experts)
    B = int(block_size)
    if expert_start < 0:
        raise ValueError("expert_start must be non-negative")
    if B <= 0 or B & (B - 1):
        raise ValueError("block_size must be a power of two")
    # The padding block follows the row tile; kernels take it as a runtime shift.
    block_shift = B.bit_length() - 1

    # Only experts receiving at least one route contribute a padding block.
    # Bounding that count by min(E, routes) avoids scaling activation-sized
    # consumers with every expert when a small prefill touches only a few.
    max_num_tokens_padded = _max_padded_route_capacity(numel, E, B)
    max_num_m_blocks = triton.cdiv(max_num_tokens_padded, B)

    topk_ids = topk_ids.to(torch.int32).contiguous()
    topk_weights = topk_weights.to(torch.float32).contiguous()

    # Stage 4 writes every routed/padding ID and every valid expert block.
    # Padding weights are masked before stores by the consumers.
    sorted_ids = torch.empty((max_num_tokens_padded,), dtype=torch.int32, device=device)
    sorted_weights = torch.empty(
        (max_num_tokens_padded,), dtype=torch.float32, device=device
    )
    sorted_expert_ids = torch.empty(
        (max_num_m_blocks,), dtype=torch.int32, device=device
    )
    num_valid_ids = torch.empty((2,), dtype=torch.int32, device=device)
    # ``out`` does not need zeroing: stage2's reduce epilogue overwrites every
    # token row, and its small-M atomic epilogue zeroes ``out`` itself. Zeroing
    # here would redundantly clear up to tens of MB at large M.
    if out is None:
        out = torch.empty((M, model_dim), dtype=out_dtype, device=device)
    elif (
        tuple(out.shape) != (M, model_dim)
        or out.dtype != out_dtype
        or out.device != device
        or out.stride(1) != 1
        or out.stride(0) < model_dim
    ):
        raise ValueError(
            "MoE output must be a row-major, colocated (M, model_dim) tensor"
        )

    if local_route_map is not None:
        if route_rank is not None:
            raise ValueError("Choose one of route_rank and local_route_map")
        route_rank = local_route_map
    if route_rank is not None and (
        route_rank.shape != (numel,)
        or route_rank.dtype != torch.int32
        or route_rank.device != device
        or not route_rank.is_contiguous()
    ):
        raise ValueError("route_rank must be a contiguous int32 (M * TOPK,) tensor")
    # Stage 4 addresses routes and sorted slots, including route_rank, with
    # 32-bit offsets; every route and slot index is below this capacity.
    if max_num_tokens_padded >= 2**31:
        raise ValueError("MoE sorting supports fewer than 2**31 sorted slots")
    hist_tile = None
    if single_chunk:
        # One histogram program loops over wide route tiles; the scatter
        # programs take one 256-route tile each.
        num_programs, tokens_per_program, route_tile = (
            triton.cdiv(numel, _ROUTE_TILE),
            _ROUTE_TILE,
            _ROUTE_TILE,
        )
        hist_tile = single_chunk_histogram_tile(numel)
    else:
        num_programs, tokens_per_program, route_tile = route_chunks(
            numel,
            E,
            use_minimum_route_chunks=use_minimum_route_chunks,
            runtime_rows=runtime_rows,
        )
    if owner_rows is not None and (
        owner_rows * 4 != M
        or owner_rows % 256
        or deterministic_order
        or (topk, E, block_size, tokens_per_program) != (8, 64, 64, 1024)
        or single_chunk
        or route_rank is not None
        or local_route_map is not None
    ):
        raise ValueError(
            "split owners require whole 1024-route chunks per half and a separate route map"
        )
    expert_pad = triton.next_power_of_2(E + 1)
    program_pad = triton.next_power_of_2(num_programs)

    # Scratch: per-chunk histograms + per-expert padded prefix sums.
    chunks = 1 if single_chunk else num_programs
    tokens_cnts = torch.empty((chunks + 1, E), dtype=torch.int32, device=device)
    cumsum = torch.empty((E + 1,), dtype=torch.int32, device=device)

    if chunks == 1:
        gluon_mxfp4_moe_sort_histogram_prefix_gfx950[(1,)](
            topk_ids,
            tokens_cnts,
            cumsum,
            num_valid_ids,
            int(M),
            E,
            numel,
            block_shift,
            EXPERT_START=int(expert_start),
            ROUTE_TILE=route_tile if hist_tile is None else hist_tile,
            EXPERT_PAD=expert_pad,
            NUM_WARPS=_SCAN_NUM_WARPS,
            num_warps=_SCAN_NUM_WARPS,
        )
    else:
        route_grid = (num_programs,)
        _moe_sorting_stage1_kernel[route_grid](
            topk_ids,
            tokens_cnts,
            E,
            numel,
            tokens_per_program,
            HALF_OWNER_CHUNKS=0 if owner_rows is None else owner_rows // 256,
            EXPERT_START=int(expert_start),
            ROUTE_TILE=route_tile,
            EXPERT_PAD=expert_pad,
            NUM_WARPS=_SCAN_NUM_WARPS,
            num_warps=_SCAN_NUM_WARPS,
        )
        expert_grid = (E,)
        _moe_sorting_stage2_kernel[expert_grid](
            tokens_cnts,
            E,
            num_programs,
            program_pad,
            num_warps=_SCAN_NUM_WARPS,
        )
        _moe_sorting_stage3_kernel[(1,)](
            num_valid_ids,
            tokens_cnts,
            cumsum,
            int(M),
            E,
            num_programs,
            block_shift,
            expert_pad,
            num_warps=_SCAN_NUM_WARPS,
        )
    _moe_sorting_stage4_kernel[(max(E, num_programs),)](
        topk_ids,
        topk_weights,
        sorted_ids,
        sorted_weights,
        sorted_expert_ids,
        tokens_cnts,
        cumsum,
        sorted_ids if route_rank is None else route_rank,
        E,
        num_programs,
        block_shift,
        numel,
        tokens_per_program,
        int(topk),
        HALF_OWNER_CHUNKS=0 if owner_rows is None else owner_rows // 256,
        EXPERT_START=int(expert_start),
        ROUTE_TILE=route_tile,
        NUM_WARPS=_SCAN_NUM_WARPS,
        DETERMINISTIC=deterministic_order,
        SINGLE_CHUNK=single_chunk,
        WRITE_RANKS=route_rank is not None,
        WRITE_LOCAL_MAP=local_route_map is not None,
        num_warps=_SCAN_NUM_WARPS,
    )

    return sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, out
