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

"""MXFP8 x MXFP4 SiTU MoE on TensorRT-LLM's vendored CuTe DSL GEMM.

FC1 fuses SiTU and group-32 MXFP8 requantization into its FP32 epilogue.
FC2 rounds each route to BF16; routes are summed in FP32 before the BF16 store.
FC1 gathers quantized input rows and their scales with CP-async instead of
expanding them by top-k. All working tensors belong to one invocation,
including route metadata. Short FC2 groups use weights on M and 64/192 route
rows on N; input-row offsets bridge FC1's 128-row groups without a copy.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import lcm

import torch
from tokenspeed_kernel._triton import tl, triton

_TILE_M = 128
_COUNT_SHARDS = 8


@dataclass(frozen=True)
class Mxfp4SiTUState:
    hidden: int
    intermediate: int
    beta: float
    linear_beta: float


def swizzle_scales(scales: torch.Tensor) -> torch.Tensor:
    """Convert expert-major E8M0 [E, N, K/32] bytes to the MMA atom layout."""
    experts, rows, cols = scales.shape
    return (
        scales.view(experts, rows // 128, 4, 32, cols // 4, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .contiguous()
        .view(experts, rows, cols)
    )


@triton.jit
def _route_offsets(
    Counts,
    Offsets,
    Count,
    TileCount,
    Fc2Offsets,
    Fc2TileCount,
    FC2_TILE_ROWS: tl.constexpr,
    SHARDS: tl.constexpr,
    EXPERTS: tl.constexpr,
    BLOCK: tl.constexpr,
    TILE_M: tl.constexpr,
    ADAPTIVE_TILES: tl.constexpr,
):
    expert = tl.arange(0, BLOCK)
    shard = tl.arange(0, SHARDS)
    shard_counts = tl.load(
        Counts + shard[:, None] * EXPERTS + expert[None, :],
        expert[None, :] < EXPERTS,
        other=0,
    )
    counts = tl.sum(shard_counts, 0)
    if ADAPTIVE_TILES:
        padded192 = tl.cdiv(counts, 192) * 192
        padded256 = tl.cdiv(counts, 256) * 256
        use192 = padded192 < padded256
        narrow = tl.where(use192, padded192, 0)
        wide = tl.where(use192, 0, padded256)
        narrow_rows = tl.sum(narrow)
        # Both regions start on a complete 128-row scale atom.
        wide_start = tl.cdiv(narrow_rows, 384) * 384
        offsets = tl.where(
            use192,
            tl.cumsum(narrow) - narrow,
            wide_start + tl.cumsum(wide) - wide,
        )
        total = wide_start + tl.sum(wide)
        tl.store(Count + 4, wide_start)
        tl.store(Count + 8, narrow_rows)
        tl.store(TileCount, narrow_rows // 192)
        tl.store(TileCount + 4, tl.sum(wide) // 256)
        tl.store(TileCount + 8, 0)
        tl.store(TileCount + 12, wide_start)
        tl.store(Fc2TileCount, narrow_rows // 192)
        tl.store(Fc2TileCount + 4, tl.sum(wide) // 256)
        tl.store(Fc2TileCount + 8, 0)
        tl.store(Fc2TileCount + 12, wide_start)
        fc2_offsets = offsets
    else:
        padded = tl.cdiv(counts, TILE_M) * TILE_M
        offsets = tl.cumsum(padded) - padded
        total = tl.sum(padded)
        tl.store(TileCount, total // TILE_M)
        fc2_padded = tl.cdiv(counts, FC2_TILE_ROWS) * FC2_TILE_ROWS
        tl.store(Fc2TileCount, tl.sum(fc2_padded) // FC2_TILE_ROWS)
        fc2_offsets = tl.cumsum(fc2_padded) - fc2_padded
    # Shards share each expert's padding; only their live rows get separate ranges.
    shard_offsets = tl.cumsum(shard_counts, 0) - shard_counts
    tl.store(
        Offsets + shard[:, None] * EXPERTS + expert[None, :],
        offsets[None, :] + shard_offsets,
        expert[None, :] < EXPERTS,
    )
    tl.store(Count, total)
    tl.store(Fc2Offsets + expert, fc2_offsets, expert < EXPERTS)


@triton.jit(do_not_specialize=["routes"])
def _route_scatter(
    Ids,
    Offsets,
    Fc2Offsets,
    Cursors,
    Gather,
    Inverse,
    routes,
    TOP_K: tl.constexpr,
    SHARDS: tl.constexpr,
    EXPERTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    route = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    expert = tl.load(Ids + route, route < routes, other=-1)
    live = (expert >= 0) & (expert < EXPERTS)
    shard = (route // TOP_K) % SHARDS
    shard_row = tl.atomic_add(
        Cursors + shard * EXPERTS + expert, 1, live, sem="relaxed"
    )
    expert_start = tl.load(Offsets + expert, live, other=0).to(tl.int64)
    shard_start = tl.load(Offsets + shard * EXPERTS + expert, live, other=0).to(
        tl.int64
    )
    expert_row = shard_start - expert_start + shard_row
    tl.store(
        Gather + expert_start + expert_row,
        (route // TOP_K).to(tl.int32),
        live,
    )
    out_start = tl.load(Fc2Offsets + expert, live, other=0).to(tl.int64)
    # Finalization reads one inverse index for every top-k slot, including padding.
    output_row = tl.where(live, out_start + expert_row, -1)
    tl.store(Inverse + route, output_row.to(tl.int32), route < routes)


@triton.jit(do_not_specialize=["routes", "rows"])
def _route_tiles(
    Counts,
    Count,
    Offsets,
    Experts,
    Fc2Offsets,
    Fc2Experts,
    Fc2InputRows,
    Gather,
    WideExperts,
    WideInputRows,
    routes,
    rows,
    TOP_K: tl.constexpr,
    FC2_TILE_ROWS: tl.constexpr,
    SHARDS: tl.constexpr,
    EXPERTS: tl.constexpr,
    TILE_M: tl.constexpr,
    ADAPTIVE_TILES: tl.constexpr,
):
    expert = tl.program_id(0)
    shard = tl.arange(0, SHARDS)
    count = tl.sum(tl.load(Counts + shard * EXPERTS + expert))
    if ADAPTIVE_TILES:
        use192 = tl.cdiv(count, 192) * 192 < tl.cdiv(count, 256) * 256
        tile_rows = tl.where(use192, 192, 256)
        region_start = tl.where(use192, 0, tl.load(Count + 4))
        if use192:
            expert_output = Experts
            input_output = Fc2InputRows
        else:
            expert_output = WideExperts
            input_output = WideInputRows
    else:
        tile_rows = TILE_M
        region_start = 0
        expert_output = Experts
    fc2_tile_rows = tile_rows if ADAPTIVE_TILES else FC2_TILE_ROWS
    row_start = tl.load(Offsets + expert).to(tl.int64)
    start = (row_start - region_start) // tile_rows
    tiles = tl.cdiv(count, tile_rows)
    lane = tl.arange(0, 128)
    for base in range(0, tiles, 128):
        tl.store(expert_output + start + base + lane, expert, base + lane < tiles)
        if ADAPTIVE_TILES:
            tl.store(
                input_output + start + base + lane,
                (row_start + (base + lane).to(tl.int64) * tile_rows).to(tl.int32),
                base + lane < tiles,
            )
    # Only the expert tail needs a padding sentinel; live rows were scattered.
    padding = count + tl.arange(
        0, 256 if ADAPTIVE_TILES else triton.next_power_of_2(TILE_M)
    )
    tl.store(
        Gather + row_start + padding,
        -1,
        padding < tiles * tile_rows,
    )
    if expert == EXPERTS - 1:
        for tail in range(2):
            tail_row = tl.load(Count).to(tl.int64) + tail * 128 + lane
            tl.store(Gather + tail_row, -1, tail_row < rows)
            if ADAPTIVE_TILES:
                gap_row = tl.load(Count + 8).to(tl.int64) + tail * 128 + lane
                tl.store(Gather + gap_row, -1, gap_row < tl.load(Count + 4))
    if not ADAPTIVE_TILES:
        fc2_start = tl.load(Fc2Offsets + expert) // fc2_tile_rows
        fc2_tiles = tl.cdiv(count, fc2_tile_rows)
        for base in range(0, fc2_tiles, 128):
            tile = base + lane
            tl.store(Fc2Experts + fc2_start + tile, expert, tile < fc2_tiles)
            tl.store(
                Fc2InputRows + fc2_start + tile,
                (row_start + tile.to(tl.int64) * fc2_tile_rows).to(tl.int32),
                tile < fc2_tiles,
            )


def sort_routes(
    topk_ids,
    experts,
    counts,
    cursors,
    *,
    fc2_tile_rows: int,
    fc1_tile_rows: int,
    adaptive_tiles: bool,
):
    """Build source-token and inverse-output maps from precomputed route counts.

    ``counts`` is [shards, experts], with source token ``t`` counted in
    shard ``t % shards``. ``cursors`` has the same number of elements and
    is zero-initialized per-invocation scatter working storage.
    Adaptive tiles choose 192 or 256 rows per expert on GPU. Each geometry has
    separate tile tables and 16-byte-aligned counts and output-row offsets.
    """
    ids = topk_ids.to(torch.int32).contiguous()
    routes = ids.numel()
    if adaptive_tiles and (fc1_tile_rows, fc2_tile_rows) != (256, 256):
        raise ValueError("adaptive route tiles require 256-row capacity bounds")
    # Routing indices and padded row counts are int32; byte offsets in the
    # GEMMs remain int64. Leave room for both rounding and expert tails.
    if routes > (2**31 - 1) - (experts + 1) * (768 if adaptive_tiles else 384):
        raise ValueError("padded MoE route count exceeds int32")
    capacity = min(routes * fc1_tile_rows, routes + experts * (fc1_tile_rows - 1))
    if adaptive_tiles:
        capacity += 384
    # The allocation also contains complete 128-row scale atoms. An odd
    # number of 192-row route tiles would otherwise leave a partial atom.
    row_alignment = 768 if adaptive_tiles else lcm(fc1_tile_rows, _TILE_M)
    rows = triton.cdiv(capacity, row_alignment) * row_alignment
    fc2_rows = (
        rows
        if adaptive_tiles
        else (
            triton.cdiv(
                min(routes * fc2_tile_rows, routes + experts * (fc2_tile_rows - 1)),
                fc2_tile_rows,
            )
            * fc2_tile_rows
        )
    )
    fc2_offsets = torch.empty(experts, dtype=torch.int32, device=ids.device)
    count_size = 16 if adaptive_tiles else 1
    fc2_tile_count = torch.empty(count_size, dtype=torch.int32, device=ids.device)
    fc2_experts = torch.empty(
        fc2_rows // (192 if adaptive_tiles else fc2_tile_rows),
        dtype=torch.int32,
        device=ids.device,
    )
    fc2_input_rows = torch.empty_like(fc2_experts)
    inverse = torch.empty(routes, dtype=torch.int32, device=ids.device)
    offsets = torch.empty_like(counts)
    count = torch.empty(count_size, dtype=torch.int32, device=ids.device)
    tile_count = torch.empty_like(count)
    gather_indices = torch.empty(rows, dtype=torch.int32, device=ids.device)
    expert_ids = torch.empty(
        rows // (192 if adaptive_tiles else fc1_tile_rows),
        dtype=torch.int32,
        device=ids.device,
    )
    if adaptive_tiles:
        expert_ids = (
            expert_ids,
            torch.empty(rows // 256, dtype=torch.int32, device=ids.device),
        )
        fc2_experts = expert_ids
        fc2_input_rows = (
            fc2_input_rows,
            torch.empty(rows // 256, dtype=torch.int32, device=ids.device),
        )
    _route_offsets[(1,)](
        counts,
        offsets,
        count,
        tile_count,
        fc2_offsets,
        fc2_tile_count,
        fc2_tile_rows,
        counts.shape[0],
        experts,
        triton.next_power_of_2(experts),
        fc1_tile_rows,
        adaptive_tiles,
    )
    _route_scatter[(triton.cdiv(routes, 256),)](
        ids,
        offsets,
        fc2_offsets,
        cursors,
        gather_indices,
        inverse,
        routes,
        ids.shape[1],
        counts.shape[0],
        experts,
        256,
    )
    _route_tiles[(experts,)](
        counts,
        count,
        offsets,
        expert_ids[0] if adaptive_tiles else expert_ids,
        fc2_offsets,
        fc2_experts[0] if adaptive_tiles else fc2_experts,
        fc2_input_rows[0] if adaptive_tiles else fc2_input_rows,
        gather_indices,
        expert_ids[1] if adaptive_tiles else expert_ids,
        fc2_input_rows[1] if adaptive_tiles else fc2_input_rows,
        routes,
        rows,
        ids.shape[1],
        fc2_tile_rows,
        counts.shape[0],
        experts,
        fc1_tile_rows,
        adaptive_tiles,
    )
    return (
        gather_indices,
        expert_ids,
        count,
        tile_count,
        fc2_experts,
        fc2_input_rows,
        fc2_tile_count,
        inverse,
    )


@triton.jit
def _quantize_mxfp8_group(values):
    # E8M0 rounds the block maximum / 448 upward to a power of two. Code
    # zero represents 2^-127, with the same tiny/zero convention as FlashInfer.
    bits = (tl.max(tl.abs(values), -1) * (1.0 / 448.0)).to(tl.uint32, bitcast=True)
    biased = bits >> 23
    mantissa = bits & 0x7FFFFF
    tiny = (biased == 0) & (mantissa <= 0x400000)
    scale = tl.minimum(biased + tl.where(tiny, 0, mantissa != 0), 254)
    inverse = ((254 - scale) << 23).to(tl.float32, bitcast=True)
    inverse = tl.where(scale == 0, 0.0, inverse)
    return (values * inverse[:, None]).to(tl.float8e4nv), scale.to(tl.uint8)


@triton.jit(do_not_specialize=["tokens"])
def _quantize_and_count_routes(
    X,
    A,
    SF,
    Ids,
    Counts,
    tokens,
    H: tl.constexpr,
    TOP_K: tl.constexpr,
    EXPERTS: tl.constexpr,
    SHARDS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    # Issue route atomics before quantization to overlap their completion.
    slot = tl.arange(0, triton.next_power_of_2(TOP_K))
    expert = tl.load(Ids + row * TOP_K + slot, slot < TOP_K, other=-1)
    tl.atomic_add(
        Counts + (row % SHARDS) * EXPERTS + expert,
        1,
        (expert >= 0) & (expert < EXPERTS),
        sem="relaxed",
    )
    group = tl.arange(0, triton.next_power_of_2(H // 32))
    cols = group[:, None] * 32 + tl.arange(0, 32)[None, :]
    values = tl.load(X + row * H + cols, cols < H, other=0).to(tl.float32)
    quantized, scale = _quantize_mxfp8_group(values)
    tl.store(A + row * H + cols, quantized, cols < H)
    tl.store(SF + row * (H // 32) + group, scale, group < H // 32)


@triton.jit(do_not_specialize=["row_start", "col_start"])
def _expand_fc1_tile(
    A,
    SF,
    Gather,
    Count,
    Expanded,
    ExpandedSF,
    row_start,
    col_start,
    H: tl.constexpr,
    R: tl.constexpr,
    C: tl.constexpr,
):
    active_rows = tl.load(Count).to(tl.int64)
    scale_rows = tl.cdiv(active_rows, 128) * 128
    if row_start.to(tl.int64) < scale_rows:
        row = row_start.to(tl.int64) + tl.arange(0, R)
        col = col_start + tl.arange(0, C)
        token = tl.load(Gather + row, row < active_rows, other=-1)
        values = tl.load(
            A + token[:, None].to(tl.int64) * H + col[None, :],
            (token[:, None] >= 0) & ((col[None, :] < H) & (row[:, None] < active_rows)),
            other=0.0,
        )
        tl.store(
            Expanded + row[:, None] * H + col[None, :],
            values,
            (col[None, :] < H) & (row[:, None] < active_rows),
        )
        group = col_start // 32 + tl.arange(0, C // 32)
        scale = tl.load(
            SF + token[:, None].to(tl.int64) * (H // 32) + group[None, :],
            (token[:, None] >= 0) & (group[None, :] < H // 32),
            other=0,
        )
        offset = (
            (row[:, None] // 128) * (128 * (H // 32))
            + (group[None, :] // 4) * 512
            + (row[:, None] % 32) * 16
            + (row[:, None] % 128 // 32) * 4
            + group[None, :] % 4
        )
        tl.store(
            ExpandedSF + offset,
            scale,
            (group[None, :] < H // 32) & (row[:, None] < scale_rows),
        )


@triton.jit
def _expand_fc1(
    A,
    SF,
    Gather,
    Count,
    Expanded,
    ExpandedSF,
    H: tl.constexpr,
    R: tl.constexpr,
    C: tl.constexpr,
):
    _expand_fc1_tile(
        A,
        SF,
        Gather,
        Count,
        Expanded,
        ExpandedSF,
        tl.program_id(0).to(tl.int64) * R,
        tl.program_id(1) * C,
        H,
        R,
        C,
    )


@triton.jit(do_not_specialize=["nbytes"])
def _demote_input_l2(X, nbytes, BLOCK: tl.constexpr):
    # Reset the L2 eviction priority of each consumed 128-byte FC1 input line
    # to evict_normal.
    offset = (tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)) * 128
    tl.inline_asm_elementwise(
        "{ .reg .pred p; setp.ne.u32 p,$2,0; "
        "@p applypriority.global.L2::evict_normal [$1],128; mov.u32 $0,0; }",
        constraints="=r,l,r",
        args=[X + offset, (offset < nbytes).to(tl.int32)],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _finalize(
    Routes,
    Inverse,
    Weights,
    Out,
    H: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    result = tl.full((BLOCK,), 0, tl.float32)
    # Four routes overlap independent loads without keeping the full top-k
    # live in registers. Accumulation still follows FP32 slot order.
    for k in tl.range(TOP_K, loop_unroll_factor=4):
        route = row * TOP_K + k
        sorted_row = tl.load(Inverse + route).to(tl.int64)
        live = sorted_row >= 0
        weight = tl.load(Weights + route, live, other=0).to(tl.float32)
        values = tl.load(Routes + sorted_row * H + cols, live & (cols < H), other=0)
        values = values.to(tl.bfloat16).to(tl.float32)
        result = result + weight * values
    tl.store(Out + row * H + cols, result, cols < H)


@lru_cache(maxsize=None)
def _gemm_compiled(
    device_index: int,
    enable_pdl: bool,
    output_dtype: torch.dtype,
    situ: tuple[float, float] | None,
    n: int,
    k: int,
    swap_ab: bool,
    route_tile_rows: int,
    offset_output_rows: bool,
):
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_ptr
    from tokenspeed_kernel.thirdparty.cute_dsl.mxfp4_grouped_moe import (
        Sm100BlockScaledContiguousGroupedGemmKernel,
    )

    # Prefer fewer feature tiles when they do not add more padded columns.
    # FC1's interleaved up/gate width is always a multiple of 256.
    feature_tile = (
        256
        if situ is not None or triton.cdiv(n, 256) * 256 <= triton.cdiv(n, 192) * 192
        else 192
    )
    if swap_ab:
        mma_tiler_mn = (128, 64) if route_tile_rows == 64 else (256, route_tile_rows)
    else:
        mma_tiler_mn = (route_tile_rows, feature_tile)
    cluster_shape_mn = (2, 1) if mma_tiler_mn[0] == 256 else (1, 1)
    kernel = Sm100BlockScaledContiguousGroupedGemmKernel(
        sf_vec_size=32,
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
        raster_along_m=swap_ab,
        enable_pdl=enable_pdl,
        situ=situ,
        swap_ab=swap_ab,
        mask_padding=swap_ab and situ is None and k >= 1024,
        adaptive_n=swap_ab and route_tile_rows in (192, 256),
        offset_output_rows=offset_output_rows,
    )

    def ptr(dtype):
        return make_ptr(dtype, 0, cute.AddressSpace.gmem, assumed_align=16)

    sms = torch.cuda.get_device_properties(device_index).multi_processor_count
    # Weight dimensions are fixed for a model. Route counts and padded row
    # counts remain runtime arguments, including in captured graphs.
    compiled = cute.compile(
        kernel.wrapper,
        ptr(cutlass.Float8E4M3FN),
        ptr(cutlass.Float4E2M1FN),
        ptr(cutlass.Float8E8M0FNU),
        ptr(cutlass.Float8E8M0FNU),
        ptr(cutlass.Uint8),
        ptr(cutlass.Int32),
        ptr(cutlass.Int32),
        cutlass.Int64(128),
        ptr(
            cutlass.Float32
            if situ is not None or output_dtype == torch.float32
            else cutlass.BFloat16
        ),
        ptr(cutlass.Int32),
        cutlass.Int64(128),
        ptr(cutlass.Int32),
        ptr(cutlass.Int32),
        cutlass.Int64(128),
        n,
        k,
        cutlass.Int64(1),
        route_tile_rows,
        32,
        sms // cluster_shape_mn[0],
        cuda.CUstream(0),
    )
    return compiled


def grouped_gemm(
    a,
    a_sf,
    weight,
    weight_sf,
    expert_ids,
    count,
    output,
    *,
    enable_pdl: bool,
    situ: tuple[float, float] | None,
    output_scales: torch.Tensor | None,
    gather_indices: torch.Tensor | None,
    route_input_rows: torch.Tensor | None,
    swap_ab: bool,
    route_tile_rows: int,
    output_row_offset: torch.Tensor | None = None,
):
    """Run the grouped GEMM, optionally fusing SiTU and MXFP8 output scales.

    Gathered FC1 uses linear source-token scales in ``a_sf``. Other
    configurations use the MMA scale layout. ``gather_indices`` maps grouped
    rows to source tokens, with negative entries marking padding.
    ``route_tile_rows`` selects 128/256 rows with original operands or
    64/192/256 with swapped operands. Swapped GEMMs require
    ``route_input_rows`` to locate input groups.
    ``output_row_offset`` optionally supplies a GPU scalar offset into the
    output arena; omitting it starts at row zero.
    """
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_ptr

    def ptr(t, dtype):
        return make_ptr(dtype, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)

    if route_tile_rows not in ((64, 192, 256) if swap_ab else (128, 256)):
        raise ValueError("route tile rows must match the MMA operand order")
    if not swap_ab and route_input_rows is not None:
        raise ValueError(
            "gathered FC1 uses source-token indices instead of row offsets"
        )
    experts, n, half_k = weight.shape
    activation_rows, k = a.shape
    m = expert_ids.numel() * route_tile_rows
    if situ is not None and gather_indices is None:
        raise ValueError("FC1 requires source-token gather indices")
    if swap_ab and (route_input_rows is None or gather_indices is None):
        raise ValueError(
            "Swapped GEMMs require the source route map and input-row offsets"
        )
    if k != 2 * half_k:
        raise ValueError("MXFP8 activation and MXFP4 weight K dimensions differ")
    _gemm_compiled(
        a.device.index,
        enable_pdl,
        output.dtype,
        situ,
        n,
        k,
        swap_ab,
        route_tile_rows,
        output_row_offset is not None,
    )(
        ptr(a, cutlass.Float8E4M3FN),
        ptr(weight, cutlass.Float4E2M1FN),
        ptr(a_sf, cutlass.Float8E8M0FNU),
        ptr(weight_sf, cutlass.Float8E8M0FNU),
        ptr(output_scales if output_scales is not None else a_sf, cutlass.Uint8),
        ptr(
            gather_indices if gather_indices is not None else expert_ids, cutlass.Int32
        ),
        ptr(
            route_input_rows if route_input_rows is not None else expert_ids,
            cutlass.Int32,
        ),
        activation_rows,
        ptr(
            output,
            (
                cutlass.Float32
                if situ is not None or output.dtype == torch.float32
                else cutlass.BFloat16
            ),
        ),
        ptr(
            output_row_offset if output_row_offset is not None else count, cutlass.Int32
        ),
        output.shape[0],
        ptr(expert_ids, cutlass.Int32),
        ptr(count, cutlass.Int32),
        m,
        experts,
        cuda.CUstream(torch.cuda.current_stream(a.device).cuda_stream),
    )


def _grouped_gemm_tiles(
    a,
    a_sf,
    weight,
    weight_sf,
    expert_ids,
    counts,
    output,
    *,
    enable_pdl: bool,
    situ: tuple[float, float] | None,
    output_scales: torch.Tensor | None,
    gather_indices: torch.Tensor,
    route_input_rows: torch.Tensor | None,
    swap_ab: bool,
    route_tile_rows: tuple[int, ...],
):
    for index, tile_rows in enumerate(route_tile_rows):
        ids = expert_ids
        input_rows = route_input_rows
        if len(route_tile_rows) > 1:
            ids = ids[index]
            input_rows = input_rows[index]
        grouped_gemm(
            a,
            a_sf,
            weight,
            weight_sf,
            ids,
            counts[index * 4 : index * 4 + 1],
            output,
            enable_pdl=enable_pdl,
            situ=situ,
            output_scales=output_scales,
            gather_indices=gather_indices,
            route_input_rows=input_rows,
            swap_ab=swap_ab,
            route_tile_rows=tile_rows,
            output_row_offset=(
                counts[8 + index * 4 : 9 + index * 4]
                if len(route_tile_rows) > 1
                else None
            ),
        )


def apply_mxfp4_situ(x, w, topk_weights, topk_ids, *, output, enable_pdl: bool):
    """Compute routed experts from canonical packed weights and precomputed routes.

    Returns BF16 [tokens, hidden]. The caller owns top-k selection and tensor-parallel collectives.
    """
    state = w._moe_backend_state
    if not isinstance(state, Mxfp4SiTUState):
        raise TypeError("MXFP4 SiTU weights were not prepared for CuTe DSL")
    tokens, hidden = x.shape
    top_k = topk_ids.shape[1]
    routes = tokens * top_k
    if routes > (2**31 - 1) - (w.num_experts + 1) * 384:
        raise ValueError("padded MoE route count exceeds int32")
    if tokens == 0:
        return x.new_empty((0, hidden))
    topk_ids = topk_ids.to(torch.int32).contiguous()
    # Route-density buckets select a bounded set of MMA geometries. A token
    # power-of-two bucket spans too much padding around 128 routes/expert.
    route_bucket = triton.cdiv(routes, w.num_experts * 32) * 32
    # Expanded input pays off once FC1 has enough output features; the
    # narrower geometry instead shares weights between two gathered CTAs.
    adaptive_tiles = 320 < route_bucket <= 640
    swap_fc1 = route_bucket <= 384 or adaptive_tiles
    # Pair 128-row route tiles when the density bucket already rounds to
    # an even number of them. This shares the weight tile across two CTAs
    # without increasing the estimated padded route count.
    gather_tile_rows = 256 if triton.cdiv(route_bucket, 128) % 2 == 0 else 128
    fc1_tile_rows = 256 if adaptive_tiles else (192 if swap_fc1 else gather_tile_rows)
    # FC2 always swaps operands. With at most 64 routes in the batch, a
    # 64-row group adds no expert tiles, including skewed routing and
    # repeated expert ids.
    fc2_tile_rows = (
        256
        if adaptive_tiles
        else (64 if routes <= 64 else (192 if route_bucket <= 384 else 256))
    )
    a = torch.empty((tokens, hidden), dtype=torch.float8_e4m3fn, device=x.device)
    input_sf = torch.empty((tokens, hidden // 32), dtype=torch.uint8, device=x.device)
    # Shards spread atomics across cache lines; grouping reduces them in
    # its existing prefix scan, without a separate histogram kernel.
    counters = torch.zeros(
        (2 * _COUNT_SHARDS, w.num_experts), dtype=torch.int32, device=x.device
    )
    counts, cursors = counters[:_COUNT_SHARDS], counters[_COUNT_SHARDS:]
    _quantize_and_count_routes[(tokens,)](
        x,
        a,
        input_sf,
        topk_ids,
        counts,
        tokens,
        hidden,
        top_k,
        w.num_experts,
        _COUNT_SHARDS,
    )
    (
        gather_indices,
        expert_ids,
        count,
        tile_count,
        fc2_experts,
        fc2_input_rows,
        fc2_tile_count,
        inverse,
    ) = sort_routes(
        topk_ids,
        w.num_experts,
        counts,
        cursors,
        fc2_tile_rows=fc2_tile_rows,
        fc1_tile_rows=fc1_tile_rows,
        adaptive_tiles=adaptive_tiles,
    )
    rows = gather_indices.numel()
    intermediate = torch.empty(
        (rows, state.intermediate), dtype=torch.float8_e4m3fn, device=x.device
    )
    intermediate_sf = torch.empty(
        (rows, state.intermediate // 32), dtype=torch.uint8, device=x.device
    )
    if swap_fc1:
        expanded_a = torch.empty((rows, hidden), dtype=a.dtype, device=x.device)
        expanded_sf = torch.empty(
            (rows, hidden // 32), dtype=torch.uint8, device=x.device
        )
        _expand_fc1[(triton.cdiv(rows, 32), triton.cdiv(hidden, 512))](
            a, input_sf, gather_indices, count, expanded_a, expanded_sf, hidden, 32, 512
        )
        a, input_sf = expanded_a, expanded_sf
    _grouped_gemm_tiles(
        a,
        input_sf,
        w.w13_weight,
        w.w13_weight_scale,
        expert_ids,
        tile_count,
        intermediate,
        enable_pdl=enable_pdl,
        situ=(state.beta, state.linear_beta),
        output_scales=intermediate_sf,
        gather_indices=gather_indices,
        route_input_rows=fc2_input_rows if swap_fc1 else None,
        swap_ab=swap_fc1,
        route_tile_rows=(192, 256) if adaptive_tiles else (fc1_tile_rows,),
    )
    if not swap_fc1:
        _demote_input_l2[(triton.cdiv(a.numel(), 128 * 256),)](a, a.numel(), 256)
    # Release FC1 inputs and aliases before FC2 allocation to reduce peak memory.
    # Stream ordering keeps queued reads safe when the allocator reuses their storage.
    if swap_fc1:
        del expanded_a, expanded_sf
    del a, input_sf
    fc2 = torch.empty(
        (rows if adaptive_tiles else fc2_experts.numel() * fc2_tile_rows, hidden),
        dtype=torch.bfloat16,
        device=x.device,
    )
    _grouped_gemm_tiles(
        intermediate,
        intermediate_sf,
        w.w2_weight,
        w.w2_weight_scale,
        fc2_experts,
        fc2_tile_count,
        fc2,
        enable_pdl=enable_pdl,
        situ=None,
        output_scales=None,
        gather_indices=gather_indices,
        route_input_rows=fc2_input_rows,
        swap_ab=True,
        route_tile_rows=(192, 256) if adaptive_tiles else (fc2_tile_rows,),
    )
    if output is None:
        output = torch.empty_like(x)
    _finalize[(tokens, triton.cdiv(hidden, 512))](
        fc2,
        inverse,
        topk_weights,
        output,
        hidden,
        top_k,
        512,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return output
