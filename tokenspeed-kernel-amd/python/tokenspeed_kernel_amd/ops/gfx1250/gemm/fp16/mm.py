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

"""Dense16 WMMA GEMM epilogues for gfx1250."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, tl, triton

_LARGEM_MIN_M = 512
# K tiles a 128-row warp pipeline tile keeps in LDS. Three keep two tiles'
# copies in flight, so a step does not wait out a copy's latency.
_SMALL_WAVE_RING = 3
_LARGEM_BLOCK_M_CROSSOVER = 12288
_LARGEM_WIDE_N = 3072
# From this many rows the 256 x 256 warp pipeline tile fills the device.
_LARGEM_WIDE_M = 4096
_LARGEM_BLOCK_K = 128
_LARGEM_WARP_PIPELINE_GROUP_M = 4
_LARGEM_WARP_PIPELINE_MIN_N = 1536
# A 2 x 2 CTA cluster multicasts each A and B panel to two CTAs, halving
# their L2 reads; it measured best across the K3 shapes, ragged ones included.
_LARGEM_WARP_PIPELINE_CLUSTER = (2, 2)
# Its 256 x 256 tile does four 128 x 128 tiles' work in about twice their time,
# so below _LARGEM_WIDE_M rows it runs when it needs under half the 128 x 128
# kernel's waves, in the first of these clusters that pads the output to the
# fewest waves.
_LARGEM_WARP_PIPELINE_CLUSTERS = ((2, 2), (2, 1), (1, 2), (1, 1))
# MI450 has eight XCDs, each with its own L2; workgroups are dispatched
# round-robin over them.
_LARGEM_NUM_XCDS = 8
# When all but at most this many trailing columns fill whole waves of warp
# pipeline CTAs, those columns run on one wave of dense tiles instead of a last
# wave that leaves most CUs idle. The dense tiles re-read all of A, so only a
# narrow strip pays.
_LARGEM_TAIL_MAX_N = 256
# Likewise, fewer rows than the large-M kernels take past the most 256-row
# tiles that one round fewer of warp pipeline CTAs holds run as their own row
# count would, instead of in a mostly idle extra round, on reductions this
# deep, and below _LARGEM_ROW_TAIL_NARROW_K deep only on outputs this wide.
_LARGEM_ROW_TAIL_MIN_K = 768
_LARGEM_ROW_TAIL_NARROW_K = 3584
_LARGEM_ROW_TAIL_NARROW_MIN_N = 4096
# On these shapes below _LARGEM_WIDE_M rows, a tail of exactly _LARGEM_MIN_M
# rows past such a lead runs on the large-M kernel's own 128 x 128 tiles, which
# round like the warp pipeline kernel, so the output keeps the single launch's
# bits.
_LARGEM_ROW_TAIL_LARGEM_SHAPES = {(7168, 6288)}
_DENSE_M64_MIN_M = 17
_DENSE_MAX_M = 64
_DENSE_M64_MAX_N = 8192
# 17-64 rows run one 64-row tile per program. Through this many columns a
# 64 x 32 grid leaves the CUs short of B bandwidth, so 64 x 64 tiles split K
# instead, as deep as one wave of them allows while each split keeps
# _DENSE_M64_SPLIT_MIN_K_TILES 128-deep K tiles.
_DENSE_M64_SPLIT_MAX_N = 4096
# Seven keeps the shared gate/up's split 8 and leaves the 1536-deep
# 2304-column projection whole.
_DENSE_M64_SPLIT_MIN_K_TILES = 7
# The K3.1 TP8 decode projections the 64-row tile gives 32 columns instead
# run 32-row tiles of 32 columns through 32 rows and of 64 columns from 33,
# their row tiles adjacent on one XCD, on the same K tiles and split, so
# every output keeps its sum.
_DENSE_M32_WEIGHTS = frozenset(
    {(6288, 7168), (7168, 3584), (7168, 1536), (6400, 1536), (7168, 768)}
)
_DENSE_M32_NARROW_MAX_M = 32
# 1-16 rows run one 16-row tile per program, and through this many columns
# 16 x 64 tiles split K by the same rule, on 256-deep K tiles when each split
# still gets _DENSE_M64_SPLIT_MIN_K_TILES of them.
_DENSE_M16_SPLIT_MAX_N = 4096
# Shallower K pipelines too few 256-deep tiles and keeps 128-deep ones.
_DENSE_M16_MIN_K_256 = 1536
# Unsplit outputs of 6144 or more columns through this K take 16 x 64 tiles
# on four warps, half the programs of 16 x 32 tiles, each re-reading A.
# Deeper K keeps 32 columns, which do not double each program's B stream.
_DENSE_M16_WIDE_MAX_K = 1536
# The K3.1 TP8 o_proj, shared down, latent up and qkvfab give each XCD a
# contiguous run of their 16-row tiles' columns; the tiles, so every sum,
# stay.
_DENSE_M16_XCD_WEIGHTS = frozenset(
    {(7168, 1536), (7168, 768), (7168, 3584), (6288, 7168)}
)
# Mid-M (65-511 row) tiles as (block_m, block_n, block_k), in preference
# order; the first whose grid fits one wave over the CUs with at least the
# listed programs runs, on four warps and the deepest ring LDS allows. Through
# _DENSE_MID_M_SHORT_K, 64 x 128 tiles come first: they keep each program's
# B stream long. Deeper K re-reads B from L2 once per row tile, so 128-row
# tiles come first and need more programs.
_DENSE_MID_M_SHORT_K = 3584
_DENSE_MID_M_SHORT_K_TILES = ((64, 128, 128), (128, 128, 128))
_DENSE_MID_M_SHORT_K_MIN_PROGRAMS = 100
_DENSE_MID_M_LONG_K_TILES = (
    (128, 64, 128),
    (64, 64, 128),
    (64, 128, 128),
    (64, 32, 256),
)
_DENSE_MID_M_LONG_K_MIN_PROGRAMS = 130
# Other shapes: past the 64-row tile, 128-row tiles take the widest column
# block that still leaves this many programs; fewer starve the 256 CUs of B
# bandwidth.
_DENSE_MID_M_MIN_PROGRAMS = 150
# Through these many columns the 64-row tile stays.
_DENSE_MID_M_NARROW_N = 2304
# 128-row tiles this deep or deeper read A and B from separate LDS partitions
# (_dense_layouts); shallower K keeps one partition.
_DENSE_MID_M_PARTITIONED_MIN_K = 3584
# The same K3.1 TP8 decode projections read partitioned LDS on the rule's
# 64-row tiles of 64 or more columns through 192 rows, and through 128 rows
# on 64 x 64 tiles; the K tiles and the unsplit sum stay, so every output
# keeps its bits.
_DENSE_MID_M_PARTITIONED_WEIGHTS = _DENSE_M32_WEIGHTS
_DENSE_MID_M_PARTITIONED_MAX_M = 192
_DENSE_MID_M_NARROW_TILE_MAX_M = 128
# The K3.1 TP8 DSpark draft fc, as (N, K), has 140 K tiles, whose unrolled
# code would not fit the instruction cache, so it loops over them instead.
_DENSE_ROLLED_K_WEIGHTS = frozenset({(896, 35840)})
# Past this many K tiles a program, a launch that does not say loops over
# them, for the same reason.
_DENSE_UNROLLED_MAX_K_TILES = 64
# The K3.1 TP8 layer 0 dense MLP gate/up, as (N, K), is wider than
# _DENSE_M64_MAX_N. Through _K3_DENSE_GATE_UP_MAX_M rows the decode entry
# runs it on these tiles, one K split, XCD-ordered. K is summed in another
# order than the vendor GEMM's, with the same error against an FP32 product.
_K3_DENSE_GATE_UP = (8448, 7168)
_K3_DENSE_GATE_UP_MAX_M = 288
# This package runs on gfx1250, and that part has 256 CUs.
_NUM_CUS = 256
_REDUCE_BLOCK_N = 512
_MID_M_SPLIT_K = (5, 4, 2)
_LDS_BYTES = 320 * 1024
# Requested TDM buffers; _dense_num_buffers caps them by K and LDS.
_DENSE_BUFFERS = 8
# Projections, as (N, K) of their weights, that the dense kernel streams with
# non-temporal (".cs") weight loads from this many rows on: each weight is read
# once, and caching it evicts the activation rows every program rereads.
_DENSE_STREAMED_WEIGHTS = frozenset(
    {(6288, 7168), (3808, 7168), (7168, 3584), (7168, 1536), (6400, 1536), (7168, 768)}
)
_DENSE_STREAMED_MIN_ROWS = 17
_WARP_BASES_1 = ()
_WARP_BASES_2 = ((0, 1),)
_WARP_BASES_N4 = ((0, 1), (0, 2))
_WARP_BASES_M2 = ((1, 0),)
_WARP_BASES_M4 = ((1, 0), (2, 0))
_WARP_BASES_M8 = ((1, 0), (2, 0), (4, 0))
_WARP_BASES_4 = ((0, 1), (1, 0))
_WARP_BASES_8 = ((0, 1), (1, 0), (2, 0))
_WARP_BASES_N8 = ((0, 1), (0, 2), (0, 4))
# K3.1 TP8 c48 decode steps verify 288 rows (48 x 6). Through these rows
# from _K31_C48_ROWS[0] these projections, as (N, K), run on these tiles as
# (block_m, block_n, warp_bases, partitioned), XCD-ordered, instead of the
# mid-M rule's. The latent up's epilogue reads the add3 operands fresh from
# memory, and its 32-row tiles read fewer rows of them a program than
# 128-row tiles would. The K tile and split stay, so every output keeps its
# bits.
_K31_C48_ROWS = (257, 288)
_K31_C48_TILES = {
    (7168, 3584): (32, 256, _WARP_BASES_N4, False),
    (6400, 1536): (64, 128, _WARP_BASES_4, True),
    (7168, 768): (128, 128, _WARP_BASES_4, True),
}
# At c48's rows these projections, as (N, K), loop over their K tiles: the
# step fetches each kernel's code cold, and unrolled code is larger. The
# latent up add3 and the 7168 x 1536 o-projections stay unrolled.
_K31_C48_ROLLED_K_WEIGHTS = frozenset(
    {
        (6288, 7168),
        (3808, 7168),
        (6400, 1536),
        (8448, 7168),
        (7168, 4224),
    }
)
_LARGEM_SHAPES = {
    (512, 3072),
    (768, 7168),
    (1536, 7168),
    (1536, 2304),
    (3584, 7168),
    (4224, 7168),
    (7168, 1536),
    (7168, 2112),
    (7168, 3584),
    (7168, 3648),
    (7168, 6288),
    (7168, 8448),
}
# Past these rows the shared expert gate/up leaves its 128 x 128 tiles for
# hipBLASLt.
_LARGEM_MAX_M = {(7168, 1536): 4095}
# From this K the 128 x 64 dense tiles run where one wave of them covers the
# output; shorter K keeps the large-M kernel's 128 x 128 tiles.
_LARGEM_DENSE_MIN_K = 1024
# The K3 MLA [qkv_a | gate] weight (2112 + 1536 rows) runs as one GEMM over
# the packed weight at these rows, on kernels without CTA clusters: one wave
# of the dense kernel's 128 x 64 tiles where it covers the output, else of its
# 128 x 128 tiles, up to _MLA_QKV_GATE_PACKED_DENSE_MAX_M rows, then the
# large-M kernel's own tiles (256 x 256 from 4096 rows). Other rows keep two
# GEMMs. It stores the two GEMMs' bits at 641-1024 (the gate half splits K
# through 640 rows) and 2689-3072; elsewhere only the order of the K sums
# differs.
_MLA_QKV_GATE_PACKED_SHAPE = (7168, 3648)
_MLA_QKV_GATE_PACKED_ROWS = ((512, 3072), (4096, 4352), (5889, 7168))
_MLA_QKV_GATE_PACKED_DENSE_MAX_M = 1024
# K3.1's DSA input projection packs the indexer's rows after [qkv_a | gate]
# (3648 + 160 rows). From _LARGEM_MIN_M rows it takes the packed [qkv_a | gate]
# projection's dense tiles through _MLA_QKV_GATE_PACKED_DENSE_MAX_M rows, then
# the large-M kernels as any other wide projection does.
_K31_INPUT_PACKED_SHAPE = (7168, 3808)


def use_gluon_largem_gfx1250(m: int, k: int, n: int) -> bool:
    """Return whether CDNA5 large-M WMMA accepts this K3 projection shape."""

    return (
        m >= _LARGEM_MIN_M
        and (k, n) in _LARGEM_SHAPES
        and m <= _LARGEM_MAX_M.get((k, n), m)
    )


def use_gluon_mla_qkv_gate_packed_gfx1250(m: int, k: int, n: int) -> bool:
    """Return whether the K3 MLA QKV-a/gate projection runs as one CDNA5 GEMM
    over its packed weight (``_MLA_QKV_GATE_PACKED_ROWS``)."""

    return (k, n) == _MLA_QKV_GATE_PACKED_SHAPE and any(
        lo <= m <= hi for lo, hi in _MLA_QKV_GATE_PACKED_ROWS
    )


def _wmma_tdm_dense_launch_metadata(grid, kernel, args):
    """Report dense WMMA work, partial or output stores, and add3 operand reads."""
    m = args["ACTUAL_M"]
    n = args["N"] * args["GROUPS"]
    k = args["K"]
    split_k = args["SPLIT_K"]
    output = args["partial_ptr"] if split_k > 1 else args["out_ptr"]
    addends = 2 if args["ADD3"] else 0
    return {
        "name": kernel.name,
        "flops16": 2 * m * n * k,
        "bytes": grid[0] * m * k * args["a_ptr"].element_size()
        + grid[2] * n * k * args["b_ptr"].element_size()
        + split_k * m * n * output.element_size()
        + addends * m * n * args["out_ptr"].element_size(),
    }


@gluon.constexpr_function
def _dense_layouts(block_m, block_n, block_k, warp_bases, partitioned):
    """Return the A and B LDS layouts and the WMMA layout of a dense tile.

    ``partitioned`` puts each half of the A rows and of the B columns in its
    own LDS partition and lets the WMMA layout place the warps, so paired
    waves read both partitions in the same instruction; it needs at least 64
    rows and 32 columns. Otherwise ``warp_bases`` places the warps.
    """
    padded_a = gl.PaddedSharedLayout.with_identity_for(
        [[block_k, 8]], [block_m, block_k], [1, 0]
    )
    padded_b = gl.PaddedSharedLayout.with_identity_for(
        [[block_k, 8]], [block_n, block_k], [1, 0]
    )
    if partitioned:
        return gl.amd.cdna5.make_partitioned_dot_layouts(
            block_m,
            block_n,
            padded_a,
            padded_b,
            1 << len(warp_bases),
            [16, 16, 32],
            a_transposed=False,
            b_transposed=True,
            transposed=True,
        )
    wmma_layout = gl.amd.AMDWMMALayout(
        version=3,
        transposed=True,
        warp_bases=warp_bases,
        reg_bases=[],
        instr_shape=[16, 16, 32],
    )
    return padded_a, padded_b, wmma_layout


@gluon.jit
def _dense_addends(
    addend_a_ptr, addend_b_ptr, stride_addend_am, stride_addend_bm, tile_m, tile_n, mask
):
    addend_a = gl.amd.cdna5.buffer_load(
        addend_a_ptr,
        (tile_m[:, None] * stride_addend_am + tile_n[None, :]).to(gl.int32),
        mask=mask,
    )
    addend_b = gl.amd.cdna5.buffer_load(
        addend_b_ptr,
        (tile_m[:, None] * stride_addend_bm + tile_n[None, :]).to(gl.int32),
        mask=mask,
    )
    return addend_a, addend_b


@gluon.jit
def _wmma_tdm_dense_tile(
    pid_n,
    pid_split,
    pid_m,
    column_programs,
    row_tiles,
    a_ptr,
    b_ptr,
    out_ptr,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
    stride_om,
    stride_on,
    partial_ptr,
    split_stride,
    partial_row_stride,
    addend_a_ptr,
    addend_b_ptr,
    stride_addend_am,
    stride_addend_bm,
    stride_ag,
    stride_bg,
    stride_og,
    gate_ptr,
    stride_gate_m,
    sigmoid_ptr,
    stride_sigmoid_m,
    sigmoid_start,
    sigmoid_end,
    ACTUAL_M,
    N,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    K: gl.constexpr,
    SPLIT_K: gl.constexpr,
    WARP_BASES: gl.constexpr,
    EVEN_N: gl.constexpr,
    ADD3: gl.constexpr,
    GROUPS: gl.constexpr,
    GATE: gl.constexpr = False,
    NUM_XCDS: gl.constexpr = 1,
    PARTITIONED: gl.constexpr = False,
    SIGMOID_COLUMNS: gl.constexpr = False,
    B_CACHE_MODIFIER: gl.constexpr = "",
    ROLLED_K: gl.constexpr = False,
    query_codes_ptr=None,
    query_scales_ptr=None,
    query_start=None,
    QUERY_HEADS: gl.constexpr = 0,
):
    """``_wmma_tdm_dense_kernel``'s program ``(pid_n, pid_split, pid_m)`` of a
    grid of ``column_programs`` column programs and ``row_tiles`` row tiles,
    for a launch that runs the tile among other programs."""
    if NUM_XCDS > 1:
        # Workgroups are dispatched round-robin over the XCDs. Give each XCD a
        # contiguous run of tiles with a column strip's row tiles adjacent, so
        # they read its B through one L2.
        num_tiles = column_programs * SPLIT_K * row_tiles
        pid = pid_n + column_programs * (pid_split + SPLIT_K * pid_m)
        xcd = pid % NUM_XCDS
        tile = (
            xcd * (num_tiles // NUM_XCDS)
            + gl.minimum(xcd, num_tiles % NUM_XCDS)
            + pid // NUM_XCDS
        )
        pid_m = tile % row_tiles
        pid_split = tile // row_tiles % SPLIT_K
        pid_n = tile // row_tiles // SPLIT_K
    off_m = pid_m * BLOCK_M
    if GROUPS > 1:
        n_tiles = gl.cdiv(N, BLOCK_N)
        group = pid_n // n_tiles
        pid_n = pid_n % n_tiles
        a_ptr += group * stride_ag
        b_ptr += group * stride_bg
        out_ptr += group * stride_og
        partial_ptr += group * N
        if GATE:
            gate_ptr += group * stride_og

    gl.static_assert(
        BLOCK_M == 16 or BLOCK_M == 32 or BLOCK_M == 64 or BLOCK_M == 128,
        "row tile is 16, 32, 64 or 128 rows",
    )
    gl.static_assert(
        BLOCK_N == 16
        or BLOCK_N == 32
        or BLOCK_N == 64
        or BLOCK_N == 128
        or BLOCK_N == 256,
        "column tile is one, two, four, eight or sixteen WMMA output tiles",
    )
    gl.static_assert(
        BLOCK_K == 128 or BLOCK_K == 256, "candidate uses 128- or 256-wide K tiles"
    )
    gl.static_assert(K % BLOCK_K == 0, "K must tile exactly into BLOCK_K")
    gl.static_assert((K // BLOCK_K) % SPLIT_K == 0, "split-K must divide the K tiles")
    gl.static_assert(not ADD3 or SPLIT_K == 1, "add3 needs the complete K sum")
    gl.static_assert(not GATE or SPLIT_K == 1, "the gate needs the complete K sum")
    gl.static_assert(
        not SIGMOID_COLUMNS or (SPLIT_K == 1 and GROUPS == 1 and not ADD3 and not GATE),
        "the sigmoid columns take one unsplit product's stored values",
    )

    layouts: gl.constexpr = _dense_layouts(
        BLOCK_M, BLOCK_N, BLOCK_K, WARP_BASES, PARTITIONED
    )
    shared_layout_a: gl.constexpr = layouts[0]
    shared_layout_b: gl.constexpr = layouts[1]
    wmma_layout: gl.constexpr = layouts[2]
    dot_layout_a: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=wmma_layout, k_width=8
    )
    dot_layout_b: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=wmma_layout, k_width=8
    )

    a_smem = gl.allocate_shared_memory(
        a_ptr.dtype.element_ty,
        [NUM_BUFFERS, BLOCK_M, BLOCK_K],
        shared_layout_a,
    )
    b_smem = gl.allocate_shared_memory(
        b_ptr.dtype.element_ty,
        [NUM_BUFFERS, BLOCK_N, BLOCK_K],
        shared_layout_b,
    )
    a_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=a_ptr + off_m * stride_am,
        shape=(ACTUAL_M - off_m, K),
        strides=(stride_am, stride_ak),
        block_shape=(BLOCK_M, BLOCK_K),
        layout=shared_layout_a,
    )
    if EVEN_N:
        b_rows = BLOCK_N
    else:
        b_rows = N - pid_n * BLOCK_N
    b_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=b_ptr + (pid_n * BLOCK_N).to(gl.int64) * stride_bn,
        shape=(b_rows, K),
        strides=(stride_bn, stride_bk),
        block_shape=(BLOCK_N, BLOCK_K),
        layout=shared_layout_b,
    )

    num_k_tiles: gl.constexpr = K // BLOCK_K // SPLIT_K
    k_base = pid_split * num_k_tiles
    # Each K tile is one A and one B TDM load into buffer tile % NUM_BUFFERS;
    # NUM_BUFFERS - 1 tiles stay in flight ahead of the tile being read.
    for tile in gl.static_range(min(NUM_BUFFERS - 1, num_k_tiles)):
        offset = (k_base + tile) * BLOCK_K
        gl.amd.cdna5.tdm.async_load(a_desc, [0, offset], a_smem.index(tile))
        gl.amd.cdna5.tdm.async_load(
            b_desc, [0, offset], b_smem.index(tile), cache_modifier=B_CACHE_MODIFIER
        )

    # The loop reads tile t + 1 from LDS while tile t's WMMAs run, and splits
    # each K tile into two halves with separate accumulators, so neither the
    # LDS latency nor one long dependent WMMA chain serializes a tile.
    half_k: gl.constexpr = BLOCK_K // 2
    acc = gl.zeros((BLOCK_M, BLOCK_N), gl.float32, wmma_layout)
    acc_hi = gl.zeros((BLOCK_M, BLOCK_N), gl.float32, wmma_layout)
    gl.amd.cdna5.tdm.async_wait(2 * (min(NUM_BUFFERS - 1, num_k_tiles) - 1))
    a_lo = a_smem.index(0).slice(0, half_k, 1).load(layout=dot_layout_a)
    b_lo = b_smem.index(0).slice(0, half_k, 1).permute([1, 0]).load(layout=dot_layout_b)
    a_hi = a_smem.index(0).slice(half_k, half_k, 1).load(layout=dot_layout_a)
    b_hi = (
        b_smem.index(0)
        .slice(half_k, half_k, 1)
        .permute([1, 0])
        .load(layout=dot_layout_b)
    )
    # Unrolled code past the instruction cache runs at the rate it streams in.
    rolled_tiles: gl.constexpr = num_k_tiles - (NUM_BUFFERS - 1) if ROLLED_K else 0
    if ROLLED_K:
        gl.static_assert(rolled_tiles > 0, "the rolled loop needs a full ring")
        for tile in range(rolled_tiles):
            offset = (k_base + tile + NUM_BUFFERS - 1) * BLOCK_K
            buffer = (tile + NUM_BUFFERS - 1) % NUM_BUFFERS
            gl.amd.cdna5.tdm.async_load(a_desc, [0, offset], a_smem.index(buffer))
            gl.amd.cdna5.tdm.async_load(
                b_desc,
                [0, offset],
                b_smem.index(buffer),
                cache_modifier=B_CACHE_MODIFIER,
            )
            gl.amd.cdna5.tdm.async_wait(2 * (NUM_BUFFERS - 2))
            buffer = (tile + 1) % NUM_BUFFERS
            next_a_lo = (
                a_smem.index(buffer).slice(0, half_k, 1).load(layout=dot_layout_a)
            )
            next_b_lo = (
                b_smem.index(buffer)
                .slice(0, half_k, 1)
                .permute([1, 0])
                .load(layout=dot_layout_b)
            )
            next_a_hi = (
                a_smem.index(buffer).slice(half_k, half_k, 1).load(layout=dot_layout_a)
            )
            next_b_hi = (
                b_smem.index(buffer)
                .slice(half_k, half_k, 1)
                .permute([1, 0])
                .load(layout=dot_layout_b)
            )
            acc = gl.amd.cdna5.wmma(a_lo, b_lo, acc)
            acc_hi = gl.amd.cdna5.wmma(a_hi, b_hi, acc_hi)
            a_lo = next_a_lo
            b_lo = next_b_lo
            a_hi = next_a_hi
            b_hi = next_b_hi
    tile_m = off_m + gl.arange(0, BLOCK_M, gl.SliceLayout(1, wmma_layout))
    offs_n = gl.arange(0, BLOCK_N, gl.SliceLayout(0, wmma_layout))
    tile_n = pid_n * BLOCK_N + offs_n
    mask = tile_m[:, None] < ACTUAL_M
    if not EVEN_N:
        mask = mask & (tile_n[None, :] < N)

    # On the partitioned latent up tile, issue the residual loads with four
    # K tiles left. Keep both additions after the projection rounds to BF16.
    prefetch_addends: gl.constexpr = (
        ADD3
        and PARTITIONED
        and BLOCK_M == 64
        and BLOCK_N == 64
        and BLOCK_K == 128
        and K == 3584
        and not ROLLED_K
    )
    if prefetch_addends:
        addend_a = gl.zeros((BLOCK_M, BLOCK_N), gl.bfloat16, wmma_layout)
        addend_b = gl.zeros((BLOCK_M, BLOCK_N), gl.bfloat16, wmma_layout)
    for tile in gl.static_range(rolled_tiles, num_k_tiles):
        if prefetch_addends and tile == num_k_tiles - 4:
            addend_a, addend_b = _dense_addends(
                addend_a_ptr,
                addend_b_ptr,
                stride_addend_am,
                stride_addend_bm,
                tile_m,
                tile_n,
                mask,
            )
        if tile + NUM_BUFFERS - 1 < num_k_tiles:
            # This buffer held tile - 1, which is already in registers.
            offset = (k_base + tile + NUM_BUFFERS - 1) * BLOCK_K
            buffer = (tile + NUM_BUFFERS - 1) % NUM_BUFFERS
            gl.amd.cdna5.tdm.async_load(a_desc, [0, offset], a_smem.index(buffer))
            gl.amd.cdna5.tdm.async_load(
                b_desc,
                [0, offset],
                b_smem.index(buffer),
                cache_modifier=B_CACHE_MODIFIER,
            )
        if tile + 1 < num_k_tiles:
            # Wait for tile + 1 only; later tiles' A/B pairs stay in flight.
            gl.amd.cdna5.tdm.async_wait(
                2 * (min(tile + NUM_BUFFERS - 1, num_k_tiles - 1) - tile - 1)
            )
            buffer = (tile + 1) % NUM_BUFFERS
            next_a_lo = (
                a_smem.index(buffer).slice(0, half_k, 1).load(layout=dot_layout_a)
            )
            next_b_lo = (
                b_smem.index(buffer)
                .slice(0, half_k, 1)
                .permute([1, 0])
                .load(layout=dot_layout_b)
            )
            next_a_hi = (
                a_smem.index(buffer).slice(half_k, half_k, 1).load(layout=dot_layout_a)
            )
            next_b_hi = (
                b_smem.index(buffer)
                .slice(half_k, half_k, 1)
                .permute([1, 0])
                .load(layout=dot_layout_b)
            )
        acc = gl.amd.cdna5.wmma(a_lo, b_lo, acc)
        acc_hi = gl.amd.cdna5.wmma(a_hi, b_hi, acc_hi)
        if tile + 1 < num_k_tiles:
            a_lo = next_a_lo
            b_lo = next_b_lo
            a_hi = next_a_hi
            b_hi = next_b_hi
    acc = acc + acc_hi
    gl.amd.cdna5.tdm.async_wait(0)

    if SPLIT_K == 1:
        output_offsets = (tile_m[:, None] * stride_om + tile_n[None, :] * stride_on).to(
            gl.int32
        )
        result = acc.to(out_ptr.dtype.element_ty)
        if SIGMOID_COLUMNS:
            first = pid_n * BLOCK_N
            if (first + BLOCK_N > sigmoid_start) & (first < sigmoid_end):
                # exp2 skips exp's range scaling; with BF16 inputs every
                # sigmoid keeps its bits (checked over all 65536 of them).
                gl.amd.cdna5.buffer_store(
                    1 / (1 + gl.exp2(result.to(gl.float32) * -1.4426950408889634)),
                    sigmoid_ptr,
                    (
                        tile_m[:, None] * stride_sigmoid_m
                        + (tile_n[None, :] - sigmoid_start)
                    ).to(gl.int32),
                    mask=mask
                    & (tile_n[None, :] >= sigmoid_start)
                    & (tile_n[None, :] < sigmoid_end),
                )
        if ADD3:
            # Preserve the materialized BF16 projection boundary used by torch.mm.
            if not prefetch_addends:
                addend_a, addend_b = _dense_addends(
                    addend_a_ptr,
                    addend_b_ptr,
                    stride_addend_am,
                    stride_addend_bm,
                    tile_m,
                    tile_n,
                    mask,
                )
            result = (result + addend_a + addend_b).to(gl.bfloat16)
        if GATE:
            gate = gl.amd.cdna5.buffer_load(
                gate_ptr,
                (tile_m[:, None] * stride_gate_m + tile_n[None, :]).to(gl.int32),
                mask=mask,
            ).to(gl.float32)
            result = (result.to(gl.float32) * (1.0 / (1.0 + gl.exp(-gate)))).to(
                out_ptr.dtype.element_ty
            )
        gl.amd.cdna5.buffer_store(result, out_ptr, output_offsets, mask=mask)
        if QUERY_HEADS > 0:
            first = pid_n * BLOCK_N
            if (first + BLOCK_N > query_start) & (
                first < query_start + 128 * QUERY_HEADS
            ):
                _pack_index_query_tile(
                    result,
                    off_m,
                    first,
                    query_start,
                    ACTUAL_M,
                    query_codes_ptr,
                    query_scales_ptr,
                    QUERY_HEADS,
                    BLOCK_M,
                    BLOCK_N,
                )
    else:
        partial_offsets = (
            pid_split * split_stride
            + tile_m[:, None] * partial_row_stride
            + tile_n[None, :]
        ).to(gl.int32)
        gl.amd.cdna5.buffer_store(acc, partial_ptr, partial_offsets, mask=mask)


@gluon.jit(
    launch_metadata=_wmma_tdm_dense_launch_metadata,
    do_not_specialize=["ACTUAL_M", "split_stride"],
)
def _wmma_tdm_dense_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
    stride_om,
    stride_on,
    partial_ptr,
    split_stride,
    partial_row_stride,
    addend_a_ptr,
    addend_b_ptr,
    stride_addend_am,
    stride_addend_bm,
    stride_ag,
    stride_bg,
    stride_og,
    gate_ptr,
    stride_gate_m,
    sigmoid_ptr,
    stride_sigmoid_m,
    sigmoid_start,
    sigmoid_end,
    ACTUAL_M,
    N,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    K: gl.constexpr,
    SPLIT_K: gl.constexpr,
    WARP_BASES: gl.constexpr,
    EVEN_N: gl.constexpr,
    ADD3: gl.constexpr,
    GROUPS: gl.constexpr,
    GATE: gl.constexpr = False,
    NUM_XCDS: gl.constexpr = 1,
    PARTITIONED: gl.constexpr = False,
    SIGMOID_COLUMNS: gl.constexpr = False,
    B_CACHE_MODIFIER: gl.constexpr = "",
    ROLLED_K: gl.constexpr = False,
    query_codes_ptr=None,
    query_scales_ptr=None,
    query_start=None,
    QUERY_HEADS: gl.constexpr = 0,
):
    """CDNA5 dense projection with an optional add3 or sigmoid-gate epilogue.

    Program ``(n, split, m)`` owns one BLOCK_M-row, BLOCK_N-column output tile
    over one K partition, so B streams once per row tile. WARP_BASES places the
    warps on 16x16 WMMA tiles; the tiles they leave repeat in registers. Rows
    past ACTUAL_M and, unless EVEN_N, columns past N load as zero and are not
    stored. A single partition stores in ``out_ptr``'s dtype; several store
    FP32 partials for a separate reduction.

    ``GROUPS > 1`` runs that many independent GEMMs in one launch: axis 0 holds
    every group's column tiles, group g reads A, B and writes the output at
    element offsets g * stride_ag/bg/og, and its partials are columns
    [g * N, (g + 1) * N) of ``GROUPS * N``-wide partial rows.

    ``GATE`` multiplies the output-dtype product by the sigmoid of the gate
    element at its position (rows ``stride_gate_m`` apart, group g at
    g * stride_og), in FP32.

    ``SIGMOID_COLUMNS`` also stores the FP32 sigmoid of the output-dtype
    product of columns [sigmoid_start, sigmoid_end), as ``tl.sigmoid`` of the
    stored value computes it, at ``sigmoid_ptr`` (column sigmoid_start first,
    rows ``stride_sigmoid_m`` apart).

    ``ROLLED_K`` loops over the K tiles that issue a load instead of
    unrolling them, with the same WMMAs in the same order, so every output
    keeps its sum.

    ``QUERY_HEADS > 0`` also packs the stored product's columns
    ``[query_start, query_start + 128 * QUERY_HEADS)`` as
    ``pack_index_queries`` does (``_pack_index_query_tile``).
    """
    _wmma_tdm_dense_tile(
        gl.program_id(0),
        gl.program_id(1),
        gl.program_id(2),
        gl.num_programs(0),
        gl.num_programs(2),
        a_ptr=a_ptr,
        b_ptr=b_ptr,
        out_ptr=out_ptr,
        stride_am=stride_am,
        stride_ak=stride_ak,
        stride_bn=stride_bn,
        stride_bk=stride_bk,
        stride_om=stride_om,
        stride_on=stride_on,
        partial_ptr=partial_ptr,
        split_stride=split_stride,
        partial_row_stride=partial_row_stride,
        addend_a_ptr=addend_a_ptr,
        addend_b_ptr=addend_b_ptr,
        stride_addend_am=stride_addend_am,
        stride_addend_bm=stride_addend_bm,
        stride_ag=stride_ag,
        stride_bg=stride_bg,
        stride_og=stride_og,
        gate_ptr=gate_ptr,
        stride_gate_m=stride_gate_m,
        sigmoid_ptr=sigmoid_ptr,
        stride_sigmoid_m=stride_sigmoid_m,
        sigmoid_start=sigmoid_start,
        sigmoid_end=sigmoid_end,
        ACTUAL_M=ACTUAL_M,
        N=N,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        NUM_BUFFERS=NUM_BUFFERS,
        K=K,
        SPLIT_K=SPLIT_K,
        WARP_BASES=WARP_BASES,
        EVEN_N=EVEN_N,
        ADD3=ADD3,
        GROUPS=GROUPS,
        GATE=GATE,
        NUM_XCDS=NUM_XCDS,
        PARTITIONED=PARTITIONED,
        SIGMOID_COLUMNS=SIGMOID_COLUMNS,
        B_CACHE_MODIFIER=B_CACHE_MODIFIER,
        ROLLED_K=ROLLED_K,
        query_codes_ptr=query_codes_ptr,
        query_scales_ptr=query_scales_ptr,
        query_start=query_start,
        QUERY_HEADS=QUERY_HEADS,
    )


def _gluon_wmma_dense_reduce_gfx1250_launch_metadata(grid, kernel, args):
    """Report the FP32 partial reduction and output store to Proton."""
    rows = grid[0]
    n = args["n"]
    split_k = args["SPLIT_K"]
    values = rows * n
    return {
        "name": kernel.name,
        "flops32": values * (split_k - 1),
        "bytes": values * split_k * args["partial_ptr"].element_size()
        + values * args["out_ptr"].element_size(),
    }


@gluon.jit(launch_metadata=_gluon_wmma_dense_reduce_gfx1250_launch_metadata)
def gluon_wmma_dense_reduce_gfx1250(
    partial_ptr,
    out_ptr,
    split_stride,
    row_stride,
    out_stride,
    n,
    SPLIT_K: gl.constexpr,
    BLOCK: gl.constexpr,
):
    """Sum split-K fp32 partials in split order and store one row tile in
    ``out_ptr``'s dtype."""
    row = gl.program_id(0)
    tile = gl.program_id(1)
    # 4 warps x 32 threads x 4 elements = 512 columns, one 16-byte buffer load.
    gl.static_assert(BLOCK == 512, "vectorized reduction tile is 512 columns")
    layout: gl.constexpr = gl.BlockedLayout([4], [32], [4], [0])
    offs = tile * BLOCK + gl.arange(0, BLOCK, layout=layout)
    mask = offs < n
    acc = gl.zeros([BLOCK], gl.float32, layout)
    base = row * row_stride
    for split in range(0, SPLIT_K):
        acc += gl.amd.cdna5.buffer_load(
            partial_ptr + split * split_stride + base,
            offs.to(gl.int32),
            mask=mask,
            other=0.0,
        )
    gl.amd.cdna5.buffer_store(
        acc.to(out_ptr.dtype.element_ty),
        out_ptr + row * out_stride,
        offs.to(gl.int32),
        mask=mask,
    )


@gluon.jit(launch_metadata=_gluon_wmma_dense_reduce_gfx1250_launch_metadata)
def gluon_wmma_dense_reduce_silu_and_mul_gfx1250(
    partial_ptr,
    out_ptr,
    split_stride,
    row_stride,
    out_stride,
    n,
    SPLIT_K: gl.constexpr,
    BLOCK: gl.constexpr,
):
    """Sum split-K fp32 partials of ``[gate | up]`` rows ``2 * n`` wide in
    split order, round both halves to ``out_ptr``'s dtype as the plain
    reduction stores them, and store ``silu_and_mul``'s
    ``gate * sigmoid(gate) * up`` of one row tile."""
    row = gl.program_id(0)
    tile = gl.program_id(1)
    gl.static_assert(BLOCK == 512, "vectorized reduction tile is 512 columns")
    layout: gl.constexpr = gl.BlockedLayout([4], [32], [4], [0])
    offs = tile * BLOCK + gl.arange(0, BLOCK, layout=layout)
    mask = offs < n
    gate = gl.zeros([BLOCK], gl.float32, layout)
    up = gl.zeros([BLOCK], gl.float32, layout)
    base = row * row_stride
    for split in range(0, SPLIT_K):
        gate += gl.amd.cdna5.buffer_load(
            partial_ptr + split * split_stride + base,
            offs.to(gl.int32),
            mask=mask,
            other=0.0,
        )
        up += gl.amd.cdna5.buffer_load(
            partial_ptr + split * split_stride + base + n,
            offs.to(gl.int32),
            mask=mask,
            other=0.0,
        )
    gate = gate.to(out_ptr.dtype.element_ty).to(gl.float32)
    up = up.to(out_ptr.dtype.element_ty).to(gl.float32)
    gl.amd.cdna5.buffer_store(
        (gate * (1 / (1 + gl.exp(-gate))) * up).to(out_ptr.dtype.element_ty),
        out_ptr + row * out_stride,
        offs.to(gl.int32),
        mask=mask,
    )


def _gluon_wmma_dense_reduce_fp8_gfx1250_launch_metadata(grid, kernel, args):
    """Report the FP32 partial reduction and the codes and scales it stores."""
    rows = grid[0]
    n = args["n"]
    split_k = args["SPLIT_K"]
    values = rows * n
    return {
        "name": kernel.name,
        "flops32": values * (split_k - 1),
        "bytes": values * split_k * args["partial_ptr"].element_size()
        + values
        + values // 32,
    }


@gluon.jit(launch_metadata=_gluon_wmma_dense_reduce_fp8_gfx1250_launch_metadata)
def gluon_wmma_dense_reduce_fp8_gfx1250(
    partial_ptr,
    codes_ptr,
    scales_ptr,
    split_stride,
    row_stride,
    n,
    SPLIT_K: gl.constexpr,
    BLOCK: gl.constexpr,
):
    """Sum split-K FP32 partials in split order, round to BF16, and store the
    row tile as group-32 E4M3 codes and UE8M0 scales.

    Rounded like ``gluon_quantize_fp8_group32_ue8m0_gfx1250`` reading the BF16
    result, so it matches the unfused reduction and quantization exactly. Each
    thread loads four contiguous partials; eight threads hold one group.
    """
    row = gl.program_id(0)
    tile = gl.program_id(1)
    gl.static_assert(BLOCK == 512, "vectorized reduction tile is 512 columns")
    layout: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [4, 1], [1, 0])
    groups = tile * (BLOCK // 32) + gl.arange(
        0, BLOCK // 32, layout=gl.SliceLayout(1, layout)
    )
    lanes = gl.arange(0, 32, layout=gl.SliceLayout(0, layout))
    offs = groups[:, None] * 32 + lanes[None, :]
    mask = offs < n
    acc = gl.zeros([BLOCK // 32, 32], gl.float32, layout)
    base = row * row_stride
    for split in range(0, SPLIT_K):
        acc += gl.amd.cdna5.buffer_load(
            partial_ptr + split * split_stride + base,
            offs.to(gl.int32),
            mask=mask,
            other=0.0,
        )
    values = acc.to(gl.bfloat16).to(gl.float32)
    amax = gl.maximum(gl.max(gl.abs(values), axis=1), 1.0e-4)
    bits = (amax * (1.0 / 448.0)).to(gl.int32, bitcast=True)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(gl.int32)
    scale = (exponent << 23).to(gl.float32, bitcast=True)
    codes = gl.div_rn(values, scale[:, None]).to(gl.float8e4nv)
    gl.amd.cdna5.buffer_store(codes, codes_ptr + row * n, offs.to(gl.int32), mask=mask)
    gl.amd.cdna5.buffer_store(
        exponent.to(gl.uint8),
        scales_ptr + row * (n // 32),
        groups.to(gl.int32),
        mask=groups < n // 32,
    )


@gluon.jit
def _e2m1_codes(x):
    """``_e2m1_encode``: nearest E2M1 codes, ties to the even code."""
    a = gl.minimum(gl.abs(x), 6.0)
    code = (
        (a > 0.25).to(gl.int32)
        + (a >= 0.75).to(gl.int32)
        + (a > 1.25).to(gl.int32)
        + (a >= 1.75).to(gl.int32)
        + (a > 2.5).to(gl.int32)
        + (a >= 3.5).to(gl.int32)
        + (a > 5.0).to(gl.int32)
    )
    return (code | ((x.to(gl.int32, bitcast=True) >> 28) & 8)).to(gl.uint8)


@gluon.jit
def _ue8m0_exponents(scaled_max):
    """``_ue8m0_exponent``: the biased exponent of 2**ceil(log2(x))."""
    bits = scaled_max.to(gl.int32, bitcast=True)
    return ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(gl.int32)


@gluon.jit
def _mxfp4_groups(groups, ROWS: gl.constexpr, GROUPS: gl.constexpr):
    """``_mxfp4_index_rows`` of FP32 ``[ROWS, GROUPS, 32]`` index groups:
    nibble-packed E2M1 codes ``[ROWS, GROUPS, 16]`` (even element low) and
    the int32 exponents ``[ROWS, GROUPS]``."""
    amax = gl.maximum(gl.max(gl.abs(groups), axis=2), 6 * 2.0**-126)
    exponent = _ue8m0_exponents(gl.div_rn(amax, 6.0))
    scale = (exponent << 23).to(gl.float32, bitcast=True)
    codes = _e2m1_codes(gl.div_rn(groups, scale[:, :, None])).to(gl.int32)
    low, high = gl.split(codes.reshape([ROWS, GROUPS, 16, 2]))
    return (low + (high << 4)).to(gl.uint8), exponent


@gluon.jit
def _pack_index_query_tile(
    result,
    off_m,
    first,
    query_start,
    ACTUAL_M,
    codes_ptr,
    scales_ptr,
    HEADS: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
):
    """``pack_index_queries`` of the index-query columns in a stored output
    tile: query row ``t * HEADS + h`` is columns ``query_start + 128 * h`` on of
    output row ``t``, each 32-column group gets its UE8M0 scale byte, and the
    tile's ``BLOCK_N`` columns (from ``first``, group-aligned) store their E2M1
    codes in ``codes_ptr`` (``[M, HEADS, 64]``) and their scale bytes in
    ``scales_ptr`` (the bytes of int32 ``[M, HEADS]``). A group's maximum and
    codes do not depend on the order of its elements, so every byte is the
    Triton row kernel's."""
    gl.static_assert(BLOCK_N % 32 == 0 and BLOCK_N <= 256)
    GROUPS: gl.constexpr = BLOCK_N // 32
    layout: gl.constexpr = gl.BlockedLayout(
        [1, 8], [32 // (BLOCK_N // 8), BLOCK_N // 8], [gl.num_warps(), 1], [1, 0]
    )
    values = gl.convert_layout(result, layout).to(gl.float32)
    values = values.reshape([BLOCK_M, GROUPS, 32])
    amax = gl.maximum(gl.max(gl.abs(values), axis=2), 6 * 2.0**-126)
    exponent = _ue8m0_exponents(gl.div_rn(amax, 6.0))
    # Dividing by the scale 2**(e - 127) is multiplying by 2**(127 - e), a
    # normal float for every finite group (e <= 253), with the same rounding
    # (denormals are kept); an infinite group's 0 gives x / inf's zeros and
    # NaNs.
    inverse = gl.where(
        exponent < 254, ((254 - exponent) << 23).to(gl.float32, bitcast=True), 0.0
    )
    codes = _e2m1_codes(values * inverse[:, :, None]).to(gl.int32)
    low, high = gl.split(codes.reshape([BLOCK_M, GROUPS, 16, 2]))
    packed = (low + (high << 4)).to(gl.uint8)
    code_layout: gl.constexpr = packed.type.layout
    rows = off_m + gl.arange(
        0, BLOCK_M, layout=gl.SliceLayout(1, gl.SliceLayout(2, code_layout))
    )
    group = (first - query_start) // 32 + gl.arange(
        0, GROUPS, layout=gl.SliceLayout(0, gl.SliceLayout(2, code_layout))
    )
    byte = gl.arange(0, 16, layout=gl.SliceLayout(0, gl.SliceLayout(1, code_layout)))
    row_group = (rows[:, None] * HEADS + group[None, :] // 4).to(gl.int64) * 64 + (
        group[None, :] % 4
    ) * 16
    stored = (rows[:, None] < ACTUAL_M) & (group[None, :] >= 0)
    stored = stored & (group[None, :] < 4 * HEADS)
    gl.store(
        codes_ptr + row_group[:, :, None] + byte[None, None, :],
        packed,
        mask=stored[:, :, None],
    )
    scale_layout: gl.constexpr = exponent.type.layout
    rows = off_m + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, scale_layout))
    group = (first - query_start) // 32 + gl.arange(
        0, GROUPS, layout=gl.SliceLayout(0, scale_layout)
    )
    stored = (rows[:, None] < ACTUAL_M) & (group[None, :] >= 0)
    stored = stored & (group[None, :] < 4 * HEADS)
    gl.store(
        scales_ptr
        + (rows[:, None] * HEADS + group[None, :] // 4).to(gl.int64) * 4
        + group[None, :] % 4,
        exponent.to(gl.uint8),
        mask=stored,
    )


@gluon.jit(
    launch_metadata=_gluon_wmma_dense_reduce_gfx1250_launch_metadata,
    do_not_specialize=["key_column", "page_bytes", "scale_base_off"],
)
def gluon_wmma_dense_reduce_index_k_gfx1250(
    partial_ptr,
    out_ptr,
    split_stride,
    row_stride,
    out_stride,
    n,
    key_column,
    fp8_buf_ptr,
    scale_buf_ptr,
    norm_weight_ptr,
    norm_bias_ptr,
    loc_ptr,
    write_mask_ptr,
    page_bytes,
    scale_base_off,
    eps,
    SPLIT_K: gl.constexpr,
    BLOCK: gl.constexpr,
    HAS_WRITE_MASK: gl.constexpr,
    PAGE_SIZE: gl.constexpr,
):
    """``gluon_wmma_dense_reduce_gfx1250`` over every row tile, and in one
    more program a row: ``index_k_layernorm_fp8_scatter`` (MXFP4, group 32)
    of the row's 128 key columns from ``key_column`` on. The key program sums
    those columns' partials in split order and rounds them as the tile stores
    them, then normalizes them in the scatter kernel's one-warp layout, which
    every warp repeats, so its sums and bytes are that kernel's."""
    row = gl.program_id(0)
    tile = gl.program_id(1)
    gl.static_assert(BLOCK == 512, "vectorized reduction tile is 512 columns")
    base = row * row_stride
    if tile < gl.num_programs(1) - 1:
        layout: gl.constexpr = gl.BlockedLayout([4], [32], [4], [0])
        offs = tile * BLOCK + gl.arange(0, BLOCK, layout=layout)
        mask = offs < n
        acc = gl.zeros([BLOCK], gl.float32, layout)
        for split in range(0, SPLIT_K):
            acc += gl.amd.cdna5.buffer_load(
                partial_ptr + split * split_stride + base,
                offs.to(gl.int32),
                mask=mask,
                other=0.0,
            )
        gl.amd.cdna5.buffer_store(
            acc.to(out_ptr.dtype.element_ty),
            out_ptr + row * out_stride,
            offs.to(gl.int32),
            mask=mask,
        )
    else:
        key_layout: gl.constexpr = gl.BlockedLayout(
            [1, 4], [4, 8], [1, gl.num_warps()], [1, 0]
        )
        d = (
            gl.arange(0, 4, layout=gl.SliceLayout(1, key_layout))[:, None] * 32
            + gl.arange(0, 32, layout=gl.SliceLayout(0, key_layout))[None, :]
        )
        x = gl.zeros([4, 32], gl.float32, key_layout)
        for split in range(0, SPLIT_K):
            x += gl.amd.cdna5.buffer_load(
                partial_ptr + split * split_stride + base,
                (key_column + d).to(gl.int32),
            )
        x = x.to(out_ptr.dtype.element_ty).to(gl.float32)
        mean = gl.sum(gl.sum(x, axis=1), axis=0) / 128
        centered = x - mean
        var = gl.sum(gl.sum(centered * centered, axis=1), axis=0) / 128
        rstd = 1.0 / gl.sqrt(var + eps)
        weight = gl.load(norm_weight_ptr + d).to(gl.float32)
        bias = gl.load(norm_bias_ptr + d).to(gl.float32)
        y = (centered * rstd * weight + bias).to(out_ptr.dtype.element_ty)
        packed, exponent = _mxfp4_groups(y.to(gl.float32).reshape([1, 4, 32]), 1, 4)
        write = True
        if HAS_WRITE_MASK:
            write = gl.load(write_mask_ptr + row).to(gl.int1)
        loc = gl.load(loc_ptr + row).to(gl.int64)
        page = loc // PAGE_SIZE
        slot = loc % PAGE_SIZE
        code_layout: gl.constexpr = gl.BlockedLayout([1], [32], [gl.num_warps()], [0])
        gl.store(
            fp8_buf_ptr
            + page * page_bytes
            + slot * 64
            + gl.arange(0, 64, layout=code_layout),
            gl.convert_layout(packed.reshape([64]), code_layout),
            mask=write,
        )
        exponent = exponent.reshape([4])
        shift = gl.arange(0, 4, layout=exponent.type.layout) * 8
        word = gl.sum(exponent.to(gl.uint32) << shift.to(gl.uint32), axis=0)
        gl.store(
            scale_buf_ptr + page * (page_bytes // 4) + scale_base_off + slot,
            word.to(gl.int32),
            mask=write,
        )


def _dense_split_k(
    n: int,
    block_n: int,
    k_tiles: int,
    num_buffers: int,
) -> int:
    """Return the largest split that divides the K tiles and fits on the CUs.

    Each split keeps at least eight K tiles, and at least one full buffer pipeline.
    """

    ctas = triton.cdiv(n, block_n)
    min_tiles = max(num_buffers, 8)
    for split in (8, 4, 2):
        if (
            k_tiles % split == 0
            and k_tiles // split >= min_tiles
            and ctas * split <= _NUM_CUS
        ):
            return split
    return 1


def _dense_num_buffers(
    requested: int,
    k_tiles: int,
    ctas: int,
    *,
    block_m: int,
    block_n: int,
    block_k: int,
) -> int:
    """Return the TDM buffer count: the request, capped by K and by LDS.

    Decode streams B once, so the buffers ahead of the WMMAs set the bytes in
    flight. A grid past 256 CUs keeps two programs resident on a CU, which
    then split its 320 KB; deeper buffers beat a third resident program. The
    padded layout adds 8 elements per K row.
    """
    stage_bytes = (block_m + block_n) * (block_k + 8) * 2
    per_cta = _LDS_BYTES // min(triton.cdiv(ctas, _NUM_CUS), 2)
    return max(2, min(requested, k_tiles, per_cta // stage_bytes))


def _launch_wmma_tdm_dense_tiles(
    A: torch.Tensor,
    B: torch.Tensor,
    out: torch.Tensor,
    *,
    block_n: int,
    block_k: int,
    split_k: int | None,
    num_buffers: int,
    block_m: int,
    warp_bases: tuple[tuple[int, int], ...],
    addends: tuple[torch.Tensor, torch.Tensor] | None = None,
    fp8_out: tuple[torch.Tensor, torch.Tensor] | None = None,
    num_xcds: int = 1,
    gate: torch.Tensor | None = None,
    partitioned: bool = False,
    silu_and_mul_out: torch.Tensor | None = None,
    sigmoid_columns: tuple[torch.Tensor, int] | None = None,
    rolled_k: bool | None = None,
    index_key: IndexKeyWrite | None = None,
    index_query: IndexQueryPack | None = None,
    tile_launch=None,
) -> None:
    """Launch one dense WMMA grid over every ``block_m``-row tile of ``A``.

    ``tile_launch(grid, args, kwargs)``, when given, receives the tile
    kernel's grid and arguments in place of the launch, for a launch that
    runs the tiles among other programs (``_wmma_tdm_dense_tile``); it takes
    one K split without a reduction.

    ``warp_bases`` places the warps on 16x16 WMMA tiles. ``addends`` fuses
    ``bf16(A @ B.T) + addends[0] + addends[1]`` and needs one K split.
    The result is stored in ``out``'s dtype.
    ``silu_and_mul_out`` (``[M, N / 2]``) replaces ``out`` with
    ``silu_and_mul`` of the result's ``[gate | up]`` halves, applied by the
    split-K reduction, so it needs more than one K split.

    A ``[M, G, K]`` ``A`` with ``[G, N, K]`` ``B`` and contiguous
    ``[M, G, N]`` ``out`` runs the G group products in the same grid.
    ``fp8_out`` (codes ``[M, G * N]``, scales ``[M, G * N / 32]``) replaces
    ``out`` with the group-32 FP8 quantization of the BF16 result, written by
    the split-K reduction, so it needs more than one K split.
    ``gate`` (``[M, G * N]`` with unit column stride) scales the product
    stored in ``out``'s dtype by its sigmoid in FP32, and needs one K split.
    ``sigmoid_columns`` ``(sigmoids, start)`` also stores the FP32 sigmoid
    of the stored product's columns ``[start, start + W)`` in the FP32
    ``[M, W]`` ``sigmoids``, and needs one K split of one product.
    ``rolled_k`` loops over the K tiles instead of unrolling them, on the
    same sums; unset, a program with more than
    ``_DENSE_UNROLLED_MAX_K_TILES`` K tiles loops.
    ``index_key`` makes its write in the split-K reduction of one product, so
    it needs more than one K split; ``index_query`` packs in the epilogue of
    one unsplit product.
    """
    grouped = A.ndim == 3
    groups = A.shape[1] if grouped else 1
    m = A.shape[0]
    k_tiles = A.shape[-1] // block_k
    n = B.shape[-2]
    if split_k is None:
        split_k = (
            1
            if addends is not None or gate is not None
            else _dense_split_k(groups * n, block_n, k_tiles, num_buffers)
        )
    if gate is not None and (
        split_k != 1
        or addends is not None
        or fp8_out is not None
        or gate.stride(-1) != 1
        or (grouped and out.stride(-2) != n)
    ):
        raise ValueError(
            "the gate epilogue needs split_k=1, no other epilogue, a unit "
            "column stride and contiguous groups"
        )
    if k_tiles % split_k != 0:
        raise ValueError(f"split_k={split_k} must divide K/{block_k}={k_tiles}")
    if split_k > 1 and k_tiles // split_k < 2:
        raise ValueError(
            "each split needs at least two K tiles for a full TDM pipeline"
        )
    if split_k > 1 and addends is not None:
        raise ValueError("the add3 epilogue needs split_k=1")
    if fp8_out is not None and split_k == 1:
        raise ValueError("the FP8 output is quantized by the split-K reduction")
    if silu_and_mul_out is not None and (
        split_k == 1
        or grouped
        or addends is not None
        or fp8_out is not None
        or gate is not None
    ):
        raise ValueError(
            "silu_and_mul is applied by the split-K reduction of one product"
        )
    if sigmoid_columns is not None and (
        split_k != 1
        or grouped
        or addends is not None
        or fp8_out is not None
        or gate is not None
        or sigmoid_columns[0].stride(-1) != 1
    ):
        raise ValueError(
            "the sigmoid columns need one unsplit product without another "
            "epilogue and a unit column stride"
        )
    others = (addends, fp8_out, gate, silu_and_mul_out, sigmoid_columns)
    if index_key is not None and (
        split_k == 1 or grouped or any(x is not None for x in others)
    ):
        raise ValueError(
            "the index key is written by the split-K reduction of one product"
        )
    query_args = {}
    if index_query is not None:
        if split_k != 1 or grouped or any(x is not None for x in others):
            raise ValueError(
                "index queries pack in the epilogue of one unsplit product "
                "without another epilogue"
            )
        query_args = _index_query_args(index_query, m, n, block_n)
    if rolled_k is None:
        rolled_k = k_tiles // split_k > _DENSE_UNROLLED_MAX_K_TILES
    num_buffers = _dense_num_buffers(
        num_buffers,
        k_tiles // split_k,
        groups * triton.cdiv(n, block_n) * split_k * triton.cdiv(m, block_m),
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
    )
    if split_k > 1:
        # Rows padded to 64 FP32 columns keep every 256-byte partial row
        # segment on one cache line.
        partial = torch.empty(
            (split_k, m, triton.cdiv(groups * n, 64) * 64),
            device=A.device,
            dtype=torch.float32,
        )[..., : groups * n]
    else:
        partial = out
    if out is None:
        # Every program stores a partial; the FP8 reduction writes the result.
        out = partial
    if grouped:
        group_strides = (A.stride(1), B.stride(0), out.stride(-2))
        A, B = A[:, 0], B[0]
        tile_out = out if out is partial else out[:, 0]
    else:
        group_strides = (0, 0, 0)
        tile_out = out
    if addends is None:
        # None compiles the unused add3 operands out of the kernel arguments.
        addend_args = (None, None, None, None)
    else:
        addend_args = (*addends, addends[0].stride(0), addends[1].stride(0))
    tile_grid = (groups * triton.cdiv(n, block_n), split_k, triton.cdiv(m, block_m))
    tile_args = (
        A,
        B,
        tile_out,
        A.stride(0),
        A.stride(1),
        B.stride(0),
        B.stride(1),
        tile_out.stride(0),
        tile_out.stride(-1),
        partial,
        partial.stride(0),
        partial.stride(1),
        *addend_args,
        *group_strides,
        gate,
        0 if gate is None else gate.stride(0),
        *(
            (None, 0, 0, 0)
            if sigmoid_columns is None
            else (
                sigmoid_columns[0],
                sigmoid_columns[0].stride(0),
                sigmoid_columns[1],
                sigmoid_columns[1] + sigmoid_columns[0].shape[1],
            )
        ),
    )
    tile_kwargs = dict(
        ACTUAL_M=m,
        N=n,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        NUM_BUFFERS=num_buffers,
        K=A.shape[1],
        SPLIT_K=split_k,
        WARP_BASES=warp_bases,
        EVEN_N=n % block_n == 0,
        ADD3=addends is not None,
        GROUPS=groups,
        GATE=gate is not None,
        NUM_XCDS=num_xcds,
        PARTITIONED=partitioned,
        SIGMOID_COLUMNS=sigmoid_columns is not None,
        B_CACHE_MODIFIER=(
            ".cs"
            if (
                m >= _DENSE_STREAMED_MIN_ROWS
                and (n, A.shape[1]) in _DENSE_STREAMED_WEIGHTS
            )
            or (m == 8 and (n, A.shape[1]) == (3808, 7168) and index_key is not None)
            or (
                sigmoid_columns is not None
                and (n, A.shape[1]) == (6288, 7168)
                and sigmoid_columns[1] == 4608
                and sigmoid_columns[0].shape[1] == 1536
            )
            else ""
        ),
        ROLLED_K=rolled_k,
        **query_args,
        num_warps=1 << len(warp_bases),
        num_stages=1,
        waves_per_eu=1,
    )
    if tile_launch is not None:
        if split_k != 1:
            raise ValueError("a carried dense grid takes one K split")
        tile_launch(tile_grid, tile_args, tile_kwargs)
        return
    _wmma_tdm_dense_kernel[tile_grid](*tile_args, **tile_kwargs)
    if fp8_out is not None:
        codes, scales = fp8_out
        gluon_wmma_dense_reduce_fp8_gfx1250[
            (m, triton.cdiv(groups * n, _REDUCE_BLOCK_N))
        ](
            partial,
            codes,
            scales,
            partial.stride(0),
            partial.stride(1),
            groups * n,
            SPLIT_K=split_k,
            BLOCK=_REDUCE_BLOCK_N,
            num_warps=4,
            num_stages=1,
        )
    elif silu_and_mul_out is not None:
        gluon_wmma_dense_reduce_silu_and_mul_gfx1250[
            (m, triton.cdiv(n // 2, _REDUCE_BLOCK_N))
        ](
            partial,
            silu_and_mul_out,
            partial.stride(0),
            partial.stride(1),
            silu_and_mul_out.stride(0),
            n // 2,
            SPLIT_K=split_k,
            BLOCK=_REDUCE_BLOCK_N,
            num_warps=4,
            num_stages=1,
        )
    elif split_k > 1:
        _reduce_dense_partials(
            partial, out.view(m, groups * n) if grouped else out, index_key
        )


@dataclass(frozen=True)
class IndexKeyWrite:
    """The MXFP4 index-key write a split projection's reduction makes:
    ``index_k_layernorm_fp8_scatter(buf, out[:, column:column + 128],
    norm_weight, norm_bias, loc, eps=eps, page_size=page_size, group_size=32,
    write_mask=write_mask, index_k_format="mxfp4")`` of the stored ``out``."""

    column: int
    buf: torch.Tensor
    norm_weight: torch.Tensor
    norm_bias: torch.Tensor
    loc: torch.Tensor
    eps: float
    page_size: int
    write_mask: torch.Tensor | None = None


@dataclass(frozen=True)
class IndexQueryPack:
    """``pack_index_queries`` of a projection's index-query columns
    ``out[:, column:column + 128 * H]``, made by its epilogue into
    contiguous uint8 ``codes`` ``[M, H, 64]`` and int32 ``scales``
    ``[M, H]``."""

    column: int
    codes: torch.Tensor
    scales: torch.Tensor


def _index_query_args(
    index_query: IndexQueryPack, m: int, n: int, block_n: int
) -> dict[str, object]:
    """The dense epilogues' index-query arguments, checked."""
    codes, scales = index_query.codes, index_query.scales
    heads = codes.shape[1] if codes.ndim == 3 else 0
    if (
        heads == 0
        or codes.dtype != torch.uint8
        or tuple(codes.shape) != (m, heads, 64)
        or not codes.is_contiguous()
        or scales.dtype != torch.int32
        or tuple(scales.shape) != (m, heads)
        or not scales.is_contiguous()
        or index_query.column % 32
        or block_n % 32
        or not 0 <= index_query.column <= n - 128 * heads
    ):
        raise ValueError(
            f"index queries pack into uint8 [{m}, H, 64] codes and int32 "
            f"[{m}, H] scales from 32-aligned columns of the {n}-column "
            f"product; got codes {tuple(codes.shape)}, scales "
            f"{tuple(scales.shape)}, column {index_query.column}"
        )
    return dict(
        query_codes_ptr=codes,
        query_scales_ptr=scales.view(torch.uint8),
        query_start=index_query.column,
        QUERY_HEADS=heads,
    )


def _reduce_dense_partials(
    partial: torch.Tensor,
    out: torch.Tensor,
    index_key: IndexKeyWrite | None = None,
) -> None:
    """Sum ``[split_k, M, N]`` FP32 partials into ``out``'s dtype, making
    ``index_key``'s write from the same partials."""
    split_k, m, n = partial.shape
    if index_key is not None:
        from tokenspeed_kernel.ops.kvcache.triton import (
            _index_k_layernorm_fp8_scatter_args,
        )

        column = index_key.column
        if out.dtype != torch.bfloat16 or not 0 <= column <= n - 128:
            raise ValueError(
                f"the index key is 128 BF16 columns of the product; got "
                f"{out.dtype} with column {column} of {n}"
            )
        key_args, constexprs = _index_k_layernorm_fp8_scatter_args(
            index_key.buf,
            out[:, column : column + 128],
            index_key.norm_weight,
            index_key.norm_bias,
            index_key.loc,
            eps=index_key.eps,
            page_size=index_key.page_size,
            group_size=32,
            write_mask=index_key.write_mask,
            index_k_format="mxfp4",
        )
        buf, scale_buf, _, weight, bias, loc, write_mask, _, *scatter = key_args
        gluon_wmma_dense_reduce_index_k_gfx1250[
            (m, triton.cdiv(n, _REDUCE_BLOCK_N) + 1)
        ](
            partial,
            out,
            partial.stride(0),
            partial.stride(1),
            out.stride(0),
            n,
            column,
            buf,
            scale_buf,
            weight,
            bias,
            loc,
            write_mask,
            *scatter,
            SPLIT_K=split_k,
            BLOCK=_REDUCE_BLOCK_N,
            HAS_WRITE_MASK=constexprs["HAS_WRITE_MASK"],
            PAGE_SIZE=constexprs["PAGE_SIZE"],
            num_warps=4,
            num_stages=1,
        )
        return
    gluon_wmma_dense_reduce_gfx1250[(m, triton.cdiv(n, _REDUCE_BLOCK_N))](
        partial,
        out,
        partial.stride(0),
        partial.stride(1),
        out.stride(0),
        n,
        SPLIT_K=split_k,
        BLOCK=_REDUCE_BLOCK_N,
        num_warps=4,
        num_stages=1,
    )


def _use_dense_m64_tile(m: int) -> bool:
    return _DENSE_M64_MIN_M <= m <= _DENSE_MAX_M


def _use_dense_mid_m_tiles(m: int) -> bool:
    return _DENSE_MAX_M < m < _LARGEM_MIN_M


def _dense_m64_tiles(
    k: int, n: int
) -> tuple[int, int, tuple[tuple[int, int], ...], int | None]:
    """Return ``(block_n, block_k, warp_bases, split_k)`` for 17-64 rows.

    A ``split_k`` of None leaves the split to ``_dense_split_k``.
    """
    if n <= _DENSE_M64_SPLIT_MAX_N:
        k_tiles = k // 128
        for split in (8, 4, 2):
            if (
                k_tiles % split == 0
                and k_tiles // split >= _DENSE_M64_SPLIT_MIN_K_TILES
                and triton.cdiv(n, 64) * split <= _NUM_CUS
            ):
                return 64, 128, _WARP_BASES_4, split
    return 32, 256 if k % 256 == 0 else 128, _WARP_BASES_4, None


def _dense_m64_launch(
    m: int, k: int, n: int
) -> tuple[int, int, int, tuple[tuple[int, int], ...], int | None, int]:
    """Return ``(block_m, block_n, block_k, warp_bases, split_k, num_xcds)``
    for 17-64 rows: ``_dense_m64_tiles``' 64-row tile, or for
    ``_DENSE_M32_WEIGHTS`` 32-row tiles over the same K tiles and split.

    A ``split_k`` of None leaves the split to ``_dense_split_k``.
    """
    block_n, block_k, warp_bases, split_k = _dense_m64_tiles(k, n)
    if (n, k) not in _DENSE_M32_WEIGHTS:
        return 64, block_n, block_k, warp_bases, split_k, 1
    if split_k is None:
        # The split the 64 x 32 grid takes, which fixes every output's sum.
        split_k = _dense_split_k(n, block_n, k // block_k, _DENSE_BUFFERS)
    block_n = 32 if m <= _DENSE_M32_NARROW_MAX_M else 64
    return 32, block_n, block_k, _WARP_BASES_4, split_k, _LARGEM_NUM_XCDS


def _dense_m16_tiles(
    k: int, n: int
) -> tuple[int, int, tuple[tuple[int, int], ...], int | None]:
    """Return ``(block_n, block_k, warp_bases, split_k)`` for 1-16 rows.

    A ``split_k`` of None leaves the split to ``_dense_split_k``.
    """
    if n <= _DENSE_M16_SPLIT_MAX_N:
        k_tiles = k // 128
        for split in (8, 4, 2):
            per_split = k_tiles // split
            if (
                k_tiles % split == 0
                and per_split >= _DENSE_M64_SPLIT_MIN_K_TILES
                and triton.cdiv(n, 64) * split <= _NUM_CUS
            ):
                deep = (
                    per_split % 2 == 0
                    and per_split // 2 >= _DENSE_M64_SPLIT_MIN_K_TILES
                )
                return 64, 256 if deep else 128, _WARP_BASES_N4, split
    block_k = 256 if k % 256 == 0 and k >= _DENSE_M16_MIN_K_256 else 128
    # One warp per 16-column WMMA tile along N.
    if n // 32 >= 192:
        if k <= _DENSE_M16_WIDE_MAX_K:
            return 64, block_k, _WARP_BASES_N4, None
        return 32, block_k, _WARP_BASES_2, None
    return 16, block_k, _WARP_BASES_1, None


def _dense_m16_launch(
    k: int, n: int
) -> tuple[int, int, tuple[tuple[int, int], ...], int, int]:
    """Return ``(block_n, block_k, warp_bases, split_k, num_buffers)``, the
    tiles ``gluon_wmma_tdm_dense_gfx1250`` runs 1-16 rows on unless the
    caller fixes the split, with ``num_buffers`` the TDM ring it requests."""
    if _use_128_column_tiles(16, n):
        return 128, 128, _WARP_BASES_N8, _dense_split_k(n, 128, k // 128, 6), 6
    block_n, block_k, warp_bases, split_k = _dense_m16_tiles(k, n)
    if split_k is None:
        split_k = _dense_split_k(n, block_n, k // block_k, _DENSE_BUFFERS)
    return block_n, block_k, warp_bases, split_k, _DENSE_BUFFERS


def _dense_mid_m_tiles(
    m: int, k: int, n: int
) -> tuple[int, int, int, tuple[tuple[int, int], ...], int]:
    """Return ``(block_m, block_n, block_k, warp_bases, buffers)`` for 65-511 rows.

    The first ``_DENSE_MID_M_*_TILES`` candidate for this K whose grid fits
    one wave with enough programs wins. Otherwise narrow outputs, and
    7168-deep outputs through 4096 columns up to 128 rows, keep the 64-row
    tile, and other shapes take 128-row tiles, widening the column block while
    the grid keeps ``_DENSE_MID_M_MIN_PROGRAMS`` programs.
    """
    if k <= _DENSE_MID_M_SHORT_K:
        candidates = _DENSE_MID_M_SHORT_K_TILES
        min_programs = _DENSE_MID_M_SHORT_K_MIN_PROGRAMS
    else:
        candidates = _DENSE_MID_M_LONG_K_TILES
        min_programs = _DENSE_MID_M_LONG_K_MIN_PROGRAMS
    for block_m, block_n, block_k in candidates:
        programs = triton.cdiv(m, block_m) * triton.cdiv(n, block_n)
        if k % block_k == 0 and min_programs <= programs <= _NUM_CUS:
            return block_m, block_n, block_k, _WARP_BASES_4, _DENSE_BUFFERS
    if k % 256 == 0 and (
        (n <= _DENSE_MID_M_NARROW_N and m <= 192)
        or (k >= 4096 and n <= 4096 and m <= 128)
    ):
        return 64, 32, 256, _WARP_BASES_4, _DENSE_BUFFERS
    row_tiles = triton.cdiv(m, 128)
    # 128 x 128 tiles run a 64 x 64 block per warp on four warps.
    if row_tiles * triton.cdiv(n, 128) >= _DENSE_MID_M_MIN_PROGRAMS:
        return 128, 128, 128, _WARP_BASES_4, 4
    if row_tiles * triton.cdiv(n, 64) >= _DENSE_MID_M_MIN_PROGRAMS:
        return 128, 64, 128, _WARP_BASES_8, 4
    return 128, 32, 128, _WARP_BASES_4, 6


def _k31_c48_tiles(
    m: int, k: int, n: int
) -> tuple[int, int, tuple[tuple[int, int], ...], bool] | None:
    """Return ``_K31_C48_TILES``' ``(block_m, block_n, warp_bases,
    partitioned)`` for this projection at c48's rows, or None."""
    lo, hi = _K31_C48_ROWS
    return _K31_C48_TILES.get((n, k)) if lo <= m <= hi else None


def _dense_rolled_k(m: int, k: int, n: int) -> bool:
    """Return whether this projection's mid-M tiles loop over their K tiles."""
    lo, hi = _K31_C48_ROWS
    return (n, k) in _DENSE_ROLLED_K_WEIGHTS or (
        lo <= m <= hi and (n, k) in _K31_C48_ROLLED_K_WEIGHTS
    )


def _launch_dense_mid_m(
    A: torch.Tensor,
    B: torch.Tensor,
    out: torch.Tensor,
    split_k: int | None = None,
    tile_launch=None,
) -> None:
    m, k = A.shape
    n = B.shape[0]
    block_m, block_n, block_k, warp_bases, num_buffers = _dense_mid_m_tiles(m, k, n)
    partitioned = block_m == 128 and k >= _DENSE_MID_M_PARTITIONED_MIN_K
    c48 = _k31_c48_tiles(m, k, n)
    if c48 is not None:
        block_m, block_n, warp_bases, partitioned = c48
        num_buffers = _DENSE_BUFFERS
    elif (
        (n, k) in _DENSE_MID_M_PARTITIONED_WEIGHTS
        and m <= _DENSE_MID_M_PARTITIONED_MAX_M
        and block_m == 64
        and block_n >= 64
    ):
        partitioned = True
        if m <= _DENSE_MID_M_NARROW_TILE_MAX_M:
            block_n, warp_bases = 64, _WARP_BASES_4
    _launch_wmma_tdm_dense_tiles(
        A,
        B,
        out,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        warp_bases=warp_bases,
        split_k=1 if split_k is None else split_k,
        num_buffers=num_buffers,
        # A column strip's row tiles then share its B reads in one L2.
        num_xcds=_LARGEM_NUM_XCDS,
        partitioned=partitioned,
        # Reuse the 64 x 128 loop from the C48 verification batch before
        # switching to the packed input's 128 x 128 loop at 321 rows.
        rolled_k=_dense_rolled_k(m, k, n)
        or (
            289 <= m < _LARGEM_MIN_M and (n, k) == (6288, 7168) and split_k in (None, 1)
        ),
        tile_launch=tile_launch,
    )


def use_gluon_wmma_dense_gfx1250(m: int, k: int, n: int) -> bool:
    """Return whether CDNA5 dense WMMA accepts this K3 projection shape.

    Up to 16 rows run as one 16-row tile. Past that, two 16-row tiles would
    each re-read all of B, so 17 to 64 rows run as one 64-row tile that
    streams B once. From 65 rows until the large-M kernel takes over at 512,
    ``_dense_mid_m_tiles`` picks 64- or 128-row tiles. Through 8192 columns
    the 64-row tile gives each of the 256 CUs one 32-column block; wider
    outputs need a second round of blocks, and rocBLAS keeps those from 17
    rows. Preferring this over the M == 1 row-CTA GEMV is the registry's
    choice, not this predicate's.
    """
    if k % 128 != 0 or n % 16 != 0:
        return False
    if _use_dense_m64_tile(m) or _use_dense_mid_m_tiles(m):
        return n <= _DENSE_M64_MAX_N
    return 1 <= m < _DENSE_M64_MIN_M


def use_gluon_wmma_dense_decode_gfx1250(m: int, k: int, n: int) -> bool:
    """Return whether ``gluon_wmma_tdm_dense_gfx1250`` takes this decode
    projection: what ``use_gluon_wmma_dense_gfx1250`` accepts, and the K3.1
    dense MLP gate/up through ``_K3_DENSE_GATE_UP_MAX_M`` rows. Only the
    decode entry takes the latter, so large-M row tails keep their rule."""
    return use_gluon_wmma_dense_gfx1250(m, k, n) or (
        (n, k) == _K3_DENSE_GATE_UP and _DENSE_M64_MIN_M <= m <= _K3_DENSE_GATE_UP_MAX_M
    )


def _k3_dense_gate_up_tiles(
    m: int,
) -> tuple[int, int, int, tuple[tuple[int, int], ...], bool]:
    """Return ``(block_m, block_n, block_k, warp_bases, partitioned)`` for
    the K3.1 dense MLP gate/up at 17-288 rows."""
    if m <= 32:
        return 32, 64, 256, _WARP_BASES_4, False
    if m <= 64:
        return 64, 64, 128, _WARP_BASES_4, False
    if m <= 192:
        return 64, 128, 128, _WARP_BASES_4, True
    return 128, 128, 128, _WARP_BASES_4, True


def _check_projection_rows(m: int) -> None:
    if not 1 <= m <= _DENSE_MAX_M:
        raise ValueError(f"A must contain 1 to {_DENSE_MAX_M} rows, got {m}")


def gluon_wmma_tdm_dense_gfx1250(
    A: torch.Tensor,
    B: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    split_k: int | None,
    index_key: IndexKeyWrite | None = None,
    index_query: IndexQueryPack | None = None,
    tile_launch=None,
) -> torch.Tensor:
    """Compute a decode-sized (1-511 row) dense BF16 projection on CDNA5.

    Args:
        A: Contiguous BF16 activations shaped ``[M, K]``.
        B: Contiguous BF16 weights shaped ``[N, K]`` on A's device.
        out: Optional BF16 destination with contiguous columns.
        split_k: One of 1, 2, 4, or 8 partitions, or ``None`` for CU-based selection.
        index_key: Optional index-key write from the product's columns, made
            by its split-K reduction (1-64 rows, split products only).
        index_query: Optional index-query pack of the product's columns,
            made by its epilogue (1-64 rows, unsplit products only).
        tile_launch: Optional ``tile_launch(grid, args, kwargs)`` that takes
            the tile kernel's grid and arguments in place of the launch (see
            ``_launch_wmma_tdm_dense_tiles``).

    Returns:
        The BF16 ``[M, N]`` projection, using ``out`` when supplied.
    """
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError("A and B must be 2D")
    m, k = A.shape
    n = B.shape[0]
    if B.shape[1] != k:
        raise ValueError(f"B must be [N, {k}], got {tuple(B.shape)}")
    for name, tensor in (("A", A), ("B", B)):
        if (
            tensor.dtype != torch.bfloat16
            or not tensor.is_cuda
            or not tensor.is_contiguous()
            or tensor.device != A.device
        ):
            raise ValueError(f"{name} must be contiguous GPU BF16 colocated with A")
    if split_k not in (None, 1, 2, 4, 8):
        raise ValueError("split_k must be one of 1, 2, 4, or 8")
    if not use_gluon_wmma_dense_decode_gfx1250(m, k, n):
        raise ValueError(
            f"dense WMMA needs 1 <= M < {_LARGEM_MIN_M}, K % 128 == 0, "
            f"N % 16 == 0 and, from M={_DENSE_M64_MIN_M}, N <= "
            f"{_DENSE_M64_MAX_N}; got M={m}, K={k}, N={n}"
        )

    if out is None:
        out = A.new_empty((m, n))
    elif (
        tuple(out.shape) != (m, n)
        or out.dtype != torch.bfloat16
        or not out.is_cuda
        or out.device != A.device
        or out.stride(-1) != 1
        or out.stride(0) < n
    ):
        raise ValueError(
            f"out must be GPU BF16 ({m}, {n}) with unit row stride colocated with A"
        )

    folds = {"index_key": index_key, "index_query": index_query}
    if (index_key is not None or index_query is not None) and (
        m > _DENSE_MAX_M or ((n, k) == _K3_DENSE_GATE_UP and m >= _DENSE_M64_MIN_M)
    ):
        raise ValueError("the index-key and index-query folds take 1-64 rows")
    if (n, k) == _K3_DENSE_GATE_UP and m >= _DENSE_M64_MIN_M:
        block_m, block_n, block_k, warp_bases, partitioned = _k3_dense_gate_up_tiles(m)
        _launch_wmma_tdm_dense_tiles(
            A,
            B,
            out,
            block_m=block_m,
            block_n=block_n,
            block_k=block_k,
            warp_bases=warp_bases,
            split_k=1 if split_k is None else split_k,
            num_buffers=_DENSE_BUFFERS,
            num_xcds=_LARGEM_NUM_XCDS,
            partitioned=partitioned,
            rolled_k=_dense_rolled_k(m, k, n),
            tile_launch=tile_launch,
        )
        return out
    if _use_dense_mid_m_tiles(m):
        _launch_dense_mid_m(A, B, out, split_k, tile_launch)
        return out
    if _use_dense_m64_tile(m):
        block_m, block_n, block_k, warp_bases, m64_split, num_xcds = _dense_m64_launch(
            m, k, n
        )
        _launch_wmma_tdm_dense_tiles(
            A,
            B,
            out,
            block_m=block_m,
            block_n=block_n,
            block_k=block_k,
            warp_bases=warp_bases,
            split_k=m64_split if split_k is None else split_k,
            num_buffers=_DENSE_BUFFERS,
            num_xcds=num_xcds,
            tile_launch=tile_launch,
            **folds,
        )
        return out
    block_n, block_k, warp_bases, m16_split, num_buffers = _dense_m16_launch(k, n)
    _launch_wmma_tdm_dense_tiles(
        A,
        B,
        out,
        block_m=16,
        block_n=block_n,
        block_k=block_k,
        warp_bases=warp_bases,
        split_k=m16_split if split_k is None else split_k,
        num_buffers=num_buffers,
        num_xcds=_LARGEM_NUM_XCDS if (n, k) in _DENSE_M16_XCD_WEIGHTS else 1,
        tile_launch=tile_launch,
        **folds,
    )
    return out


def use_gluon_wmma_dense_silu_and_mul_gfx1250(m: int, n: int, k: int) -> bool:
    """Return whether the SiLU-and-mul GEMV takes this shape: 2-16 rows of a
    ``[gate | up]`` projection whose ``gluon_wmma_tdm_dense_gfx1250`` GEMV
    splits K, so that its reduction can apply the activation."""
    return (
        2 <= m < _DENSE_M64_MIN_M
        and n % 8 == 0
        and use_gluon_wmma_dense_gfx1250(m, k, n)
        and _dense_m16_launch(k, n)[3] > 1
    )


def gluon_wmma_tdm_dense_silu_and_mul_gfx1250(
    A: torch.Tensor, B: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """Compute ``silu_and_mul(A @ B.T)`` on CDNA5 in the GEMV's launches, bit
    for bit ``gluon_wmma_tdm_dense_gfx1250`` followed by ``silu_and_mul``:
    the split-K reduction rounds the gate and up halves and applies the
    activation.

    Args:
        A: Contiguous BF16 activations ``[M, K]`` for M in 2-16.
        B: Contiguous BF16 ``[N, K]`` weight, gate rows above up rows.
        out: BF16 ``[M, N / 2]`` destination with a unit inner stride.

    Returns:
        ``out``.
    """
    m, k = A.shape
    n = B.shape[0]
    if (
        any(t.dtype != torch.bfloat16 for t in (A, B, out))
        or not A.is_contiguous()
        or not B.is_contiguous()
        or B.shape[1] != k
        or out.shape != (m, n // 2)
        or out.stride(1) != 1
        or any(t.device != A.device for t in (B, out))
        or not use_gluon_wmma_dense_silu_and_mul_gfx1250(m, n, k)
    ):
        raise ValueError(
            "the SiLU-and-mul GEMV needs BF16 A [2-16, K], a [gate | up] weight "
            f"whose GEMV splits K and out [M, N / 2]; got A {tuple(A.shape)}, "
            f"weight {tuple(B.shape)}, out {tuple(out.shape)}"
        )
    block_n, block_k, warp_bases, split_k, num_buffers = _dense_m16_launch(k, n)
    _launch_wmma_tdm_dense_tiles(
        A,
        B,
        None,
        block_m=16,
        block_n=block_n,
        block_k=block_k,
        warp_bases=warp_bases,
        split_k=split_k,
        num_buffers=num_buffers,
        silu_and_mul_out=out,
    )
    return out


@gluon.jit
def _rmsnorm_rows(
    ptr,
    norm_w_ptr,
    M,
    stride_m,
    eps,
    WIDTH: gl.constexpr,
    BLOCK: gl.constexpr,
    NORM_M: gl.constexpr,
):
    """RMS-normalize the first ``NORM_M`` of the ``[M, WIDTH]`` rows at ``ptr``
    as ``rmsnorm_fused_parallel``'s one-row program does, bit for bit: each
    row spread as its Triton 1-D layout spreads it (up to 8 values a lane,
    then the lanes, then the warps), so every sum of squares runs in its
    order. Returns the normalized FP32 rows with their row and column
    indices and mask; rows past M are zero.

    Buffer loads mask lanes by offset: a masked global load runs under its
    own EXEC branch, whose exit waits for the load's address, one at a time.
    """
    values, norm_w, rows, cols, mask = _load_rmsnorm_rows(
        ptr, norm_w_ptr, M, stride_m, WIDTH, BLOCK, NORM_M
    )
    return _apply_rmsnorm(values, norm_w, eps, WIDTH), rows, cols, mask


@gluon.jit
def _load_rmsnorm_rows(
    ptr,
    norm_w_ptr,
    M,
    stride_m,
    WIDTH: gl.constexpr,
    BLOCK: gl.constexpr,
    NORM_M: gl.constexpr,
):
    """``_rmsnorm_rows``' loads: the raw rows and the weight in its layout,
    with the row and column indices and mask."""
    per_lane: gl.constexpr = max(1, min(8, BLOCK // (32 * gl.num_warps())))
    layout: gl.constexpr = gl.BlockedLayout(
        [1, per_lane], [1, 32], [1, gl.num_warps()], [1, 0]
    )
    rows = gl.arange(0, NORM_M, gl.SliceLayout(1, layout))[:, None]
    cols = gl.arange(0, BLOCK, gl.SliceLayout(0, layout))[None, :]
    mask = (rows < M) & (cols < WIDTH)
    values = gl.amd.cdna5.buffer_load(
        ptr, (rows * stride_m + cols).to(gl.int32), mask=mask, other=0.0
    )
    norm_w = gl.amd.cdna5.buffer_load(
        norm_w_ptr, cols.to(gl.int32), mask=cols < WIDTH, other=0.0
    )
    return values, norm_w, rows, cols, mask


@gluon.jit
def _apply_rmsnorm(values, norm_w, eps, WIDTH: gl.constexpr):
    values = values.to(gl.float32)
    inverse_rms = gl.rsqrt(gl.sum(values * values, axis=1) / WIDTH + eps)
    return values * inverse_rms[:, None] * norm_w.to(gl.float32)


@gluon.jit(do_not_specialize=["ACTUAL_M"])
def _wmma_tdm_rmsnorm_dense_kernel(
    x_ptr,
    norm_w_ptr,
    b_ptr,
    out_ptr,
    x_norm_ptr,
    kv_ptr,
    kv_norm_w_ptr,
    stride_xm,
    stride_bn,
    stride_om,
    stride_nm,
    stride_kvm,
    eps,
    ACTUAL_M,
    N,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    K: gl.constexpr,
    BLOCK_X: gl.constexpr,
    KV: gl.constexpr,
    BLOCK_KV: gl.constexpr,
    NORM_M: gl.constexpr,
    WARP_BASES: gl.constexpr,
    EVEN_N: gl.constexpr,
    B_CACHE_MODIFIER: gl.constexpr,
    query_codes_ptr=None,
    query_scales_ptr=None,
    query_start=None,
    QUERY_HEADS: gl.constexpr = 0,
):
    """``_wmma_tdm_dense_kernel``'s unsplit 16-row tile on ``rmsnorm(x)``.

    Every column program issues its first weight tiles, normalizes the first
    ``NORM_M`` rows of x into LDS as ``rmsnorm_fused_parallel`` rounds them,
    and runs the dense kernel's K loop on them, whose K tiles fix every
    output's summation order, so the result is bit for bit the separate norm
    and projection. Program 0 also stores the normalized rows to x_norm. With
    ``KV > 0`` one more program normalizes the ``[M, KV]`` rows of kv in place
    instead. Rows from ACTUAL_M on are not stored; LDS rows from NORM_M on stay
    unwritten, as they only feed those. ``QUERY_HEADS`` packs index queries
    as ``_wmma_tdm_dense_kernel``'s does.
    """
    BLOCK_M: gl.constexpr = 16
    pid_n = gl.program_id(0)
    if KV > 0:
        if pid_n == gl.num_programs(0) - 1:
            normed, rows, cols, mask = _rmsnorm_rows(
                kv_ptr, kv_norm_w_ptr, ACTUAL_M, stride_kvm, eps, KV, BLOCK_KV, NORM_M
            )
            gl.amd.cdna5.buffer_store(
                normed.to(kv_ptr.dtype.element_ty),
                kv_ptr,
                (rows * stride_kvm + cols).to(gl.int32),
                mask=mask,
            )
            return
    # The rows load ahead of the weight tiles, which would otherwise queue in
    # front of them.
    x_rows, x_norm_w, rows, cols, mask = _load_rmsnorm_rows(
        x_ptr, norm_w_ptr, ACTUAL_M, stride_xm, K, BLOCK_X, NORM_M
    )
    wmma_layout: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3,
        transposed=True,
        warp_bases=WARP_BASES,
        reg_bases=[],
        instr_shape=[16, 16, 32],
    )
    dot_layout_a: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=wmma_layout, k_width=8
    )
    dot_layout_b: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=wmma_layout, k_width=8
    )
    # One 16-byte pad a row, as the dense kernel's K tiles have: the WMMA
    # operand reads of 16 rows at one K offset then fall in distinct banks.
    shared_layout_a: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[BLOCK_X, 8]], [BLOCK_M, BLOCK_X], [1, 0]
    )
    shared_layout_b: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[BLOCK_K, 8]], [BLOCK_N, BLOCK_K], [1, 0]
    )
    num_k_tiles: gl.constexpr = K // BLOCK_K
    a_smem = gl.allocate_shared_memory(
        x_ptr.dtype.element_ty, [BLOCK_M, BLOCK_X], shared_layout_a
    )
    b_smem = gl.allocate_shared_memory(
        b_ptr.dtype.element_ty, [NUM_BUFFERS, BLOCK_N, BLOCK_K], shared_layout_b
    )
    if EVEN_N:
        b_rows = BLOCK_N
    else:
        b_rows = N - pid_n * BLOCK_N
    b_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=b_ptr + (pid_n * BLOCK_N).to(gl.int64) * stride_bn,
        shape=(b_rows, K),
        strides=(stride_bn, 1),
        block_shape=(BLOCK_N, BLOCK_K),
        layout=shared_layout_b,
    )
    prefetched: gl.constexpr = min(NUM_BUFFERS - 1, num_k_tiles)
    for tile in gl.static_range(prefetched):
        gl.amd.cdna5.tdm.async_load(
            b_desc,
            [0, tile * BLOCK_K],
            b_smem.index(tile),
            cache_modifier=B_CACHE_MODIFIER,
        )

    normed = _apply_rmsnorm(x_rows, x_norm_w, eps, K).to(x_ptr.dtype.element_ty)
    if pid_n == 0:
        gl.amd.cdna5.buffer_store(
            normed, x_norm_ptr, (rows * stride_nm + cols).to(gl.int32), mask=mask
        )
    a_smem.slice(0, NORM_M, 0).store(normed)
    gl.barrier()

    # The dense kernel's K loop, reading A from the normalized rows: tile t + 1
    # loads from LDS while tile t's WMMAs run, each K tile in two halves with
    # separate accumulators.
    half_k: gl.constexpr = BLOCK_K // 2
    acc = gl.zeros((BLOCK_M, BLOCK_N), gl.float32, wmma_layout)
    acc_hi = gl.zeros((BLOCK_M, BLOCK_N), gl.float32, wmma_layout)
    gl.amd.cdna5.tdm.async_wait(prefetched - 1)
    a_lo = a_smem.slice(0, half_k, 1).load(layout=dot_layout_a)
    b_lo = b_smem.index(0).slice(0, half_k, 1).permute([1, 0]).load(layout=dot_layout_b)
    a_hi = a_smem.slice(half_k, half_k, 1).load(layout=dot_layout_a)
    b_hi = (
        b_smem.index(0)
        .slice(half_k, half_k, 1)
        .permute([1, 0])
        .load(layout=dot_layout_b)
    )
    for tile in gl.static_range(num_k_tiles):
        if tile + NUM_BUFFERS - 1 < num_k_tiles:
            # This buffer held tile - 1, which is already in registers.
            gl.amd.cdna5.tdm.async_load(
                b_desc,
                [0, (tile + NUM_BUFFERS - 1) * BLOCK_K],
                b_smem.index((tile + NUM_BUFFERS - 1) % NUM_BUFFERS),
                cache_modifier=B_CACHE_MODIFIER,
            )
        if tile + 1 < num_k_tiles:
            gl.amd.cdna5.tdm.async_wait(
                min(tile + NUM_BUFFERS - 1, num_k_tiles - 1) - tile - 1
            )
            buffer = (tile + 1) % NUM_BUFFERS
            next_a_lo = a_smem.slice((tile + 1) * BLOCK_K, half_k, 1).load(
                layout=dot_layout_a
            )
            next_b_lo = (
                b_smem.index(buffer)
                .slice(0, half_k, 1)
                .permute([1, 0])
                .load(layout=dot_layout_b)
            )
            next_a_hi = a_smem.slice((tile + 1) * BLOCK_K + half_k, half_k, 1).load(
                layout=dot_layout_a
            )
            next_b_hi = (
                b_smem.index(buffer)
                .slice(half_k, half_k, 1)
                .permute([1, 0])
                .load(layout=dot_layout_b)
            )
        acc = gl.amd.cdna5.wmma(a_lo, b_lo, acc)
        acc_hi = gl.amd.cdna5.wmma(a_hi, b_hi, acc_hi)
        if tile + 1 < num_k_tiles:
            a_lo = next_a_lo
            b_lo = next_b_lo
            a_hi = next_a_hi
            b_hi = next_b_hi
    acc = acc + acc_hi
    gl.amd.cdna5.tdm.async_wait(0)

    tile_m = gl.arange(0, BLOCK_M, gl.SliceLayout(1, wmma_layout))
    tile_n = pid_n * BLOCK_N + gl.arange(0, BLOCK_N, gl.SliceLayout(0, wmma_layout))
    out_mask = tile_m[:, None] < ACTUAL_M
    if not EVEN_N:
        out_mask = out_mask & (tile_n[None, :] < N)
    result = acc.to(out_ptr.dtype.element_ty)
    gl.amd.cdna5.buffer_store(
        result,
        out_ptr,
        (tile_m[:, None] * stride_om + tile_n[None, :]).to(gl.int32),
        mask=out_mask,
    )
    if QUERY_HEADS > 0:
        first = pid_n * BLOCK_N
        if (first + BLOCK_N > query_start) & (first < query_start + 128 * QUERY_HEADS):
            _pack_index_query_tile(
                result,
                0,
                first,
                query_start,
                ACTUAL_M,
                query_codes_ptr,
                query_scales_ptr,
                QUERY_HEADS,
                BLOCK_M,
                BLOCK_N,
            )


# rmsnorm_fused_parallel's one-row programs run 4 warps, which the norm's sums
# need; they take one 16-column WMMA tile each. The GEMV's K tiles, not its
# column tiles, set every output's summation order.
_RMSNORM_WARPS = 4
_RMSNORM_DENSE_BLOCK_N = 64
_RMSNORM_DENSE_WARP_BASES = _WARP_BASES_N4


def _rmsnorm_dense_buffers(n: int, k: int) -> int:
    """Return the RMSNorm GEMV's TDM ring for ``[n, k]`` weights, or 0 where
    it would have fewer than two stages: a weight one K tile deep, or
    normalized rows that leave LDS no two weight stages. The kernel's first
    weight tile only arrives ahead of its K loop from a ring of two."""
    _, block_k, _, _, requested = _dense_m16_launch(k, n)
    rows_bytes = 16 * (triton.next_power_of_2(k) + 8) * 2
    stage_bytes = _RMSNORM_DENSE_BLOCK_N * (block_k + 8) * 2
    ctas = triton.cdiv(n, _RMSNORM_DENSE_BLOCK_N) + 1
    per_cta = _LDS_BYTES // min(triton.cdiv(ctas, _NUM_CUS), 2)
    stages = (per_cta - rows_bytes) // stage_bytes
    buffers = min(requested, k // block_k, stages)
    return buffers if buffers >= 2 else 0


def use_gluon_wmma_rmsnorm_dense_gfx1250(m: int, n: int, k: int) -> bool:
    """Return whether the RMSNorm dense kernel takes this shape: 2-16 rows
    whose ``gluon_wmma_tdm_dense_gfx1250`` GEMV runs unsplit, with the rows
    fitting in LDS beside two weight stages."""
    if not (2 <= m <= 16 and use_gluon_wmma_dense_gfx1250(m, k, n)):
        return False
    return _dense_m16_launch(k, n)[3] == 1 and _rmsnorm_dense_buffers(n, k) > 0


def gluon_wmma_tdm_rmsnorm_dense_gfx1250(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    x_norm: torch.Tensor,
    eps: float,
    kv: torch.Tensor | None = None,
    kv_norm_weight: torch.Tensor | None = None,
    index_query: IndexQueryPack | None = None,
) -> torch.Tensor:
    """Compute ``rmsnorm_fused_parallel(x, norm_weight, x_norm, kv,
    kv_norm_weight, kv, eps)`` and then ``x_norm @ weight.T`` on CDNA5 in
    one launch, bit for bit the Triton norm followed by
    ``gluon_wmma_tdm_dense_gfx1250``.

    Args:
        x: BF16 rows ``[M, K]`` for M in 2-16, unit inner stride.
        norm_weight: Contiguous ``[K]`` RMSNorm weight.
        weight: Contiguous BF16 ``[N, K]`` weight.
        out: BF16 ``[M, N]`` destination with a unit inner stride.
        x_norm: BF16 ``[M, K]`` destination of the normalized rows.
        eps: Epsilon added to each row's variance (both norms).
        kv: Optional BF16 ``[M, KV]`` rows normalized in place.
        kv_norm_weight: ``[KV]`` RMSNorm weight of ``kv``.
        index_query: Optional index-query pack of the product's columns,
            made by its epilogue.

    Returns:
        ``out``.
    """
    m, k = x.shape
    n = weight.shape[0]
    kv_width = 0 if kv is None else kv.shape[1]
    tensors = (x, norm_weight, weight, out, x_norm) + (
        () if kv is None else (kv, kv_norm_weight)
    )
    if (
        any(t.dtype != torch.bfloat16 for t in (x, weight, out, x_norm))
        or x.stride(1) != 1
        or norm_weight.shape != (k,)
        or not norm_weight.is_contiguous()
        or not weight.is_contiguous()
        or weight.shape[1] != k
        or out.shape != (m, n)
        or out.stride(1) != 1
        or x_norm.shape != (m, k)
        or x_norm.stride(1) != 1
        or (kv is None) != (kv_norm_weight is None)
        or (
            kv is not None
            and (
                kv.dtype != torch.bfloat16
                or kv.shape[0] != m
                or kv.stride(1) != 1
                or kv_norm_weight.shape != (kv_width,)
                or not kv_norm_weight.is_contiguous()
            )
        )
        or any(t.device != x.device for t in tensors)
        or not use_gluon_wmma_rmsnorm_dense_gfx1250(m, n, k)
    ):
        raise ValueError(
            "RMSNorm dense projection needs BF16 x [2-16, K] and an unsplit GEMV; "
            f"got x {tuple(x.shape)}, weight {tuple(weight.shape)}, kv "
            f"{None if kv is None else tuple(kv.shape)}"
        )
    _, block_k, _, _, _ = _dense_m16_launch(k, n)
    query_args = (
        {}
        if index_query is None
        else _index_query_args(index_query, m, n, _RMSNORM_DENSE_BLOCK_N)
    )
    columns = triton.cdiv(n, _RMSNORM_DENSE_BLOCK_N)
    _wmma_tdm_rmsnorm_dense_kernel[(columns + (kv is not None),)](
        x,
        norm_weight,
        weight,
        out,
        x_norm,
        x if kv is None else kv,
        norm_weight if kv is None else kv_norm_weight,
        x.stride(0),
        weight.stride(0),
        out.stride(0),
        x_norm.stride(0),
        x.stride(0) if kv is None else kv.stride(0),
        eps,
        ACTUAL_M=m,
        N=n,
        BLOCK_N=_RMSNORM_DENSE_BLOCK_N,
        BLOCK_K=block_k,
        NUM_BUFFERS=_rmsnorm_dense_buffers(n, k),
        K=k,
        BLOCK_X=triton.next_power_of_2(k),
        KV=kv_width,
        BLOCK_KV=triton.next_power_of_2(max(kv_width, 1)),
        NORM_M=8 if m <= 8 else 16,
        WARP_BASES=_RMSNORM_DENSE_WARP_BASES,
        EVEN_N=n % _RMSNORM_DENSE_BLOCK_N == 0,
        B_CACHE_MODIFIER=(
            ".cs"
            if m <= 8
            and (n, k, kv_width) == (6400, 1536, 512)
            and (index_query is None or m == 8)
            else ""
        ),
        **query_args,
        num_warps=_RMSNORM_WARPS,
        num_stages=1,
        waves_per_eu=1,
    )
    return out


@gluon.jit
def _gated_norm_load_rows(
    x_ptr,
    sigmoid_ptr,
    norm_w_ptr,
    stride_xm,
    stride_sm,
    rows,
    cols,
    mask,
    K: gl.constexpr,
    HEAD_DIM: gl.constexpr,
):
    x_heads = ()
    sigmoid_heads = ()
    for head in gl.static_range(K // HEAD_DIM):
        x_heads += (
            gl.amd.cdna5.buffer_load(
                x_ptr,
                (rows * stride_xm + head * HEAD_DIM + cols).to(gl.int32),
                mask=mask,
                other=0.0,
            ),
        )
        sigmoid_heads += (
            gl.amd.cdna5.buffer_load(
                sigmoid_ptr,
                (rows * stride_sm + head * HEAD_DIM + cols).to(gl.int32),
                mask=mask,
                other=0.0,
            ),
        )
    norm_w = gl.amd.cdna5.buffer_load(norm_w_ptr, cols.to(gl.int32))
    return x_heads, sigmoid_heads, norm_w


@gluon.jit(do_not_specialize=["ACTUAL_M"])
def _wmma_tdm_gated_norm_dense_kernel(
    x_ptr,
    sigmoid_ptr,
    norm_w_ptr,
    b_ptr,
    out_ptr,
    stride_xm,
    stride_sm,
    stride_bn,
    stride_om,
    eps,
    ACTUAL_M,
    N,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    K: gl.constexpr,
    BLOCK_X: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    NORM_M: gl.constexpr,
    WARP_BASES: gl.constexpr,
    EVEN_N: gl.constexpr,
    B_CACHE_MODIFIER: gl.constexpr,
    PREFETCH_ALL: gl.constexpr,
):
    """``_wmma_tdm_dense_kernel``'s unsplit 16-row tile on the gated norm of x.

    The activations are ``rmsnorm_gated_sigmoid(x, gate, norm_w)`` over
    ``HEAD_DIM``-wide heads, with the gate given as its FP32 sigmoid. Every
    column program normalizes and gates the first ``NORM_M`` rows into LDS in
    that Triton kernel's tile (each head's sum of squares over eight values a
    lane, then sixteen lanes) and operation order, and runs the dense
    kernel's K loop on them, so the result is bit for bit the separate norm
    and projection. Rows from ACTUAL_M on are not stored; LDS rows from
    NORM_M on stay unwritten, as they only feed those.
    """
    BLOCK_M: gl.constexpr = 16
    pid_n = gl.program_id(0)
    lanes_per_head: gl.constexpr = HEAD_DIM // 8
    norm_layout: gl.constexpr = gl.BlockedLayout(
        [1, 8], [32 // lanes_per_head, lanes_per_head], [gl.num_warps(), 1], [1, 0]
    )
    rows = gl.arange(0, NORM_M, gl.SliceLayout(1, norm_layout))[:, None]
    cols = gl.arange(0, HEAD_DIM, gl.SliceLayout(0, norm_layout))[None, :]
    mask = (rows < ACTUAL_M) & (cols < HEAD_DIM)
    if not PREFETCH_ALL:
        x_heads, sigmoid_heads, norm_w = _gated_norm_load_rows(
            x_ptr,
            sigmoid_ptr,
            norm_w_ptr,
            stride_xm,
            stride_sm,
            rows,
            cols,
            mask,
            K,
            HEAD_DIM,
        )
    wmma_layout: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3,
        transposed=True,
        warp_bases=WARP_BASES,
        reg_bases=[],
        instr_shape=[16, 16, 32],
    )
    dot_layout_a: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=wmma_layout, k_width=8
    )
    dot_layout_b: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=wmma_layout, k_width=8
    )
    shared_layout_a: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[BLOCK_X, 8]], [BLOCK_M, BLOCK_X], [1, 0]
    )
    shared_layout_b: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[BLOCK_K, 8]], [BLOCK_N, BLOCK_K], [1, 0]
    )
    num_k_tiles: gl.constexpr = K // BLOCK_K
    a_smem = gl.allocate_shared_memory(
        x_ptr.dtype.element_ty, [BLOCK_M, BLOCK_X], shared_layout_a
    )
    b_smem = gl.allocate_shared_memory(
        b_ptr.dtype.element_ty, [NUM_BUFFERS, BLOCK_N, BLOCK_K], shared_layout_b
    )
    if EVEN_N:
        b_rows = BLOCK_N
    else:
        b_rows = N - pid_n * BLOCK_N
    b_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=b_ptr + (pid_n * BLOCK_N).to(gl.int64) * stride_bn,
        shape=(b_rows, K),
        strides=(stride_bn, 1),
        block_shape=(BLOCK_N, BLOCK_K),
        layout=shared_layout_b,
    )
    # With six to eight rows, a full ring hides more of the weight transfer
    # behind normalization. Shorter batches benefit from loading inputs first.
    prefetched: gl.constexpr = (
        num_k_tiles if PREFETCH_ALL else min(NUM_BUFFERS - 1, num_k_tiles)
    )
    for tile in gl.static_range(prefetched):
        gl.amd.cdna5.tdm.async_load(
            b_desc,
            [0, tile * BLOCK_K],
            b_smem.index(tile),
            cache_modifier=B_CACHE_MODIFIER,
        )
    if PREFETCH_ALL:
        x_heads, sigmoid_heads, norm_w = _gated_norm_load_rows(
            x_ptr,
            sigmoid_ptr,
            norm_w_ptr,
            stride_xm,
            stride_sm,
            rows,
            cols,
            mask,
            K,
            HEAD_DIM,
        )

    weight = norm_w.to(gl.float32)
    for head in gl.static_range(K // HEAD_DIM):
        values = x_heads[head].to(gl.float32)
        variance = gl.sum(values * values, axis=1) / HEAD_DIM
        gated = (
            values * gl.rsqrt(variance + eps)[:, None] * weight * sigmoid_heads[head]
        )
        a_smem.slice(0, NORM_M, 0).slice(head * HEAD_DIM, HEAD_DIM, 1).store(
            gated.to(x_ptr.dtype.element_ty)
        )
    gl.barrier()

    # The dense kernel's K loop, reading A from the normalized rows: tile t + 1
    # loads from LDS while tile t's WMMAs run, each K tile in two halves with
    # separate accumulators.
    half_k: gl.constexpr = BLOCK_K // 2
    acc = gl.zeros((BLOCK_M, BLOCK_N), gl.float32, wmma_layout)
    acc_hi = gl.zeros((BLOCK_M, BLOCK_N), gl.float32, wmma_layout)
    gl.amd.cdna5.tdm.async_wait(prefetched - 1)
    a_lo = a_smem.slice(0, half_k, 1).load(layout=dot_layout_a)
    b_lo = b_smem.index(0).slice(0, half_k, 1).permute([1, 0]).load(layout=dot_layout_b)
    a_hi = a_smem.slice(half_k, half_k, 1).load(layout=dot_layout_a)
    b_hi = (
        b_smem.index(0)
        .slice(half_k, half_k, 1)
        .permute([1, 0])
        .load(layout=dot_layout_b)
    )
    for tile in gl.static_range(num_k_tiles):
        if not PREFETCH_ALL and tile + NUM_BUFFERS - 1 < num_k_tiles:
            # This buffer held tile - 1, which is already in registers.
            gl.amd.cdna5.tdm.async_load(
                b_desc,
                [0, (tile + NUM_BUFFERS - 1) * BLOCK_K],
                b_smem.index((tile + NUM_BUFFERS - 1) % NUM_BUFFERS),
                cache_modifier=B_CACHE_MODIFIER,
            )
        if tile + 1 < num_k_tiles:
            gl.amd.cdna5.tdm.async_wait(
                min(tile + NUM_BUFFERS - 1, num_k_tiles - 1) - tile - 1
            )
            buffer = (tile + 1) % NUM_BUFFERS
            next_a_lo = a_smem.slice((tile + 1) * BLOCK_K, half_k, 1).load(
                layout=dot_layout_a
            )
            next_b_lo = (
                b_smem.index(buffer)
                .slice(0, half_k, 1)
                .permute([1, 0])
                .load(layout=dot_layout_b)
            )
            next_a_hi = a_smem.slice((tile + 1) * BLOCK_K + half_k, half_k, 1).load(
                layout=dot_layout_a
            )
            next_b_hi = (
                b_smem.index(buffer)
                .slice(half_k, half_k, 1)
                .permute([1, 0])
                .load(layout=dot_layout_b)
            )
        acc = gl.amd.cdna5.wmma(a_lo, b_lo, acc)
        acc_hi = gl.amd.cdna5.wmma(a_hi, b_hi, acc_hi)
        if tile + 1 < num_k_tiles:
            a_lo = next_a_lo
            b_lo = next_b_lo
            a_hi = next_a_hi
            b_hi = next_b_hi
    acc = acc + acc_hi
    gl.amd.cdna5.tdm.async_wait(0)

    tile_m = gl.arange(0, BLOCK_M, gl.SliceLayout(1, wmma_layout))
    tile_n = pid_n * BLOCK_N + gl.arange(0, BLOCK_N, gl.SliceLayout(0, wmma_layout))
    out_mask = tile_m[:, None] < ACTUAL_M
    if not EVEN_N:
        out_mask = out_mask & (tile_n[None, :] < N)
    gl.amd.cdna5.buffer_store(
        acc.to(out_ptr.dtype.element_ty),
        out_ptr,
        (tile_m[:, None] * stride_om + tile_n[None, :]).to(gl.int32),
        mask=out_mask,
    )


# rmsnorm_gated_sigmoid's heads are 128 wide; its tile spreads a head's row
# over sixteen lanes of eight values.
_GATED_NORM_HEAD_DIM = 128


def use_gluon_wmma_gated_norm_dense_gfx1250(
    m: int, n: int, k: int, head_dim: int
) -> bool:
    """Return whether the gated-norm dense kernel takes this shape: 2-16 rows
    of 128-wide heads whose ``gluon_wmma_tdm_dense_gfx1250`` GEMV runs
    unsplit, with the rows fitting in LDS beside two weight stages."""
    return (
        head_dim == _GATED_NORM_HEAD_DIM
        and k % head_dim == 0
        and use_gluon_wmma_rmsnorm_dense_gfx1250(m, n, k)
    )


def gluon_wmma_tdm_gated_norm_dense_gfx1250(
    x: torch.Tensor,
    gate_sigmoid: torch.Tensor,
    norm_weight: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Compute ``rmsnorm_gated_sigmoid(x, gate, norm_weight) @ weight.T`` on
    CDNA5 in one launch from the gate's FP32 sigmoid, bit for bit the Triton
    norm followed by ``gluon_wmma_tdm_dense_gfx1250``.

    Args:
        x: Contiguous BF16 rows ``[M, K]`` for M in 2-16.
        gate_sigmoid: FP32 ``tl.sigmoid`` of the BF16 gate logits, x's shape,
            unit inner stride.
        norm_weight: Contiguous ``[128]`` RMSNorm weight of every head.
        weight: Contiguous BF16 ``[N, K]`` weight.
        out: BF16 ``[M, N]`` destination with a unit inner stride.
        eps: Epsilon added to each head's variance.

    Returns:
        ``out``.
    """
    m, k = x.shape
    n = weight.shape[0]
    if (
        any(t.dtype != torch.bfloat16 for t in (x, weight, out))
        or gate_sigmoid.dtype != torch.float32
        or not x.is_contiguous()
        or gate_sigmoid.shape != x.shape
        or gate_sigmoid.stride(1) != 1
        or norm_weight.ndim != 1
        or not norm_weight.is_contiguous()
        or not weight.is_contiguous()
        or weight.shape[1] != k
        or out.shape != (m, n)
        or out.stride(1) != 1
        or any(t.device != x.device for t in (gate_sigmoid, norm_weight, weight, out))
        or not use_gluon_wmma_gated_norm_dense_gfx1250(m, n, k, norm_weight.shape[0])
    ):
        raise ValueError(
            "gated-norm dense projection needs BF16 x [2-16, K] with its gate's "
            "FP32 sigmoid, a 128-wide norm and an unsplit GEMV; got x "
            f"{tuple(x.shape)}, sigmoid {gate_sigmoid.dtype} "
            f"{tuple(gate_sigmoid.shape)}, norm {tuple(norm_weight.shape)}, "
            f"weight {tuple(weight.shape)}"
        )
    _, block_k, _, _, _ = _dense_m16_launch(k, n)
    buffers = _rmsnorm_dense_buffers(n, k)
    stream_weights = m <= 8 and (n, k) == (7168, 1536)
    _wmma_tdm_gated_norm_dense_kernel[(triton.cdiv(n, _RMSNORM_DENSE_BLOCK_N),)](
        x,
        gate_sigmoid,
        norm_weight,
        weight,
        out,
        x.stride(0),
        gate_sigmoid.stride(0),
        weight.stride(0),
        out.stride(0),
        eps,
        ACTUAL_M=m,
        N=n,
        BLOCK_N=_RMSNORM_DENSE_BLOCK_N,
        BLOCK_K=block_k,
        NUM_BUFFERS=buffers,
        K=k,
        BLOCK_X=triton.next_power_of_2(k),
        HEAD_DIM=_GATED_NORM_HEAD_DIM,
        NORM_M=8 if m <= 8 else 16,
        WARP_BASES=_RMSNORM_DENSE_WARP_BASES,
        EVEN_N=n % _RMSNORM_DENSE_BLOCK_N == 0,
        B_CACHE_MODIFIER=".cs" if stream_weights else "",
        PREFETCH_ALL=stream_weights and m >= 6 and buffers == k // block_k,
        num_warps=_RMSNORM_WARPS,
        num_stages=1,
        waves_per_eu=1,
    )
    return out


def gluon_wmma_tdm_mla_qkv_gate_gfx1250(
    A: torch.Tensor,
    B: torch.Tensor,
) -> torch.Tensor:
    """Run the CDNA5 MLA QKV/gate projection candidate."""
    _check_projection_rows(A.shape[0])
    for name, tensor, shape in (
        ("A", A, (A.shape[0], 7168)),
        ("B", B, (3648, 7168)),
    ):
        if (
            tuple(tensor.shape) != shape
            or tensor.dtype != torch.bfloat16
            or not tensor.is_cuda
            or not tensor.is_contiguous()
            or tensor.device != A.device
        ):
            raise ValueError(
                f"{name} must be contiguous GPU BF16 {shape} colocated with A"
            )

    out = A.new_empty((A.shape[0], 3648))
    if _use_dense_m64_tile(A.shape[0]):
        block_m = 64
        block_n, block_k, warp_bases, split_k = _dense_m64_tiles(7168, 3648)
    else:
        block_m = 16
        block_n, block_k, warp_bases, split_k = _dense_m16_tiles(7168, 3648)
    _launch_wmma_tdm_dense_tiles(
        A,
        B,
        out,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        warp_bases=warp_bases,
        split_k=split_k,
        num_buffers=_DENSE_BUFFERS,
    )
    return out


def gluon_wmma_tdm_kda_qkvfab_gfx1250(
    A: torch.Tensor,
    B: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    gate_sigmoid: tuple[torch.Tensor, int] | None = None,
) -> torch.Tensor:
    """Run the CDNA5 KDA QKVFAB projection candidate.

    ``gate_sigmoid`` ``(sigmoids, start)`` also stores the FP32 sigmoid of
    the output gate's columns ``[start, start + W)`` in ``[M, W]``
    ``sigmoids``, from 1-16 rows' projection launch.
    """
    _check_projection_rows(A.shape[0])
    for name, tensor, shape in (
        ("A", A, (A.shape[0], 7168)),
        ("B", B, (6288, 7168)),
    ):
        if (
            tuple(tensor.shape) != shape
            or tensor.dtype != torch.bfloat16
            or not tensor.is_cuda
            or not tensor.is_contiguous()
            or tensor.device != A.device
        ):
            raise ValueError(
                f"{name} must be contiguous GPU BF16 {shape} colocated with A"
            )

    if out is None:
        out = A.new_empty((A.shape[0], 6288))
    elif (
        tuple(out.shape) != (A.shape[0], 6288)
        or out.dtype != torch.bfloat16
        or not out.is_cuda
        or not out.is_contiguous()
        or out.device != A.device
    ):
        raise ValueError(
            f"out must be contiguous GPU BF16 ({A.shape[0]}, 6288) " "colocated with A"
        )
    if gate_sigmoid is not None and not (
        A.shape[0] < _DENSE_M64_MIN_M
        and gate_sigmoid[0].dtype == torch.float32
        and gate_sigmoid[0].shape[0] == A.shape[0]
        and gate_sigmoid[0].device == A.device
        and 0 <= gate_sigmoid[1] <= 6288 - gate_sigmoid[0].shape[1]
    ):
        raise ValueError(
            "the QKVFAB gate sigmoids need 1-16 rows and FP32 [M, W] storage "
            "for output columns inside the projection"
        )
    if _use_dense_m64_tile(A.shape[0]):
        # 6288 columns leave a 16-column tail in the last column tile.
        block_m, block_n, block_k, warp_bases, split_k, num_xcds = _dense_m64_launch(
            A.shape[0], 7168, 6288
        )
        _launch_wmma_tdm_dense_tiles(
            A,
            B,
            out,
            block_m=block_m,
            block_n=block_n,
            block_k=block_k,
            warp_bases=warp_bases,
            split_k=split_k,
            num_buffers=_DENSE_BUFFERS,
            num_xcds=num_xcds,
        )
        return out
    block_n, block_k, warp_bases, split_k = _dense_m16_tiles(7168, 6288)
    _launch_wmma_tdm_dense_tiles(
        A,
        B,
        out,
        block_m=16,
        block_n=block_n,
        block_k=block_k,
        warp_bases=warp_bases,
        split_k=split_k,
        num_buffers=_DENSE_BUFFERS,
        num_xcds=_LARGEM_NUM_XCDS,
        sigmoid_columns=gate_sigmoid,
    )
    return out


@gluon.jit
def _wmma_tdm_add3_m16_kernel(
    a_ptr,
    b_ptr,
    addend_a_ptr,
    addend_b_ptr,
    out_ptr,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
    stride_addend_am,
    stride_addend_an,
    stride_addend_bm,
    stride_addend_bn,
    stride_om,
    stride_on,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
):
    """Fixed-shape CDNA5 TDM/LDS/WMMA projection-plus-add3 kernel."""
    M: gl.constexpr = 16
    K: gl.constexpr = 3584
    pid_n = gl.program_id(0)

    gl.static_assert(
        BLOCK_N == 16 or BLOCK_N == 32,
        "candidate supports one or two WMMA output tiles",
    )
    gl.static_assert(
        BLOCK_K == 128 or BLOCK_K == 256, "candidate uses 128- or 256-wide K tiles"
    )
    gl.static_assert(
        K % BLOCK_K == 0 and K // BLOCK_K >= NUM_BUFFERS - 1 and NUM_BUFFERS >= 2,
        "the TDM prologue must fit inside K",
    )

    # One warp per 16-column WMMA tile, laid out along N.
    warp_bases: gl.constexpr = [] if BLOCK_N == 16 else [[0, 1]]
    wmma_layout: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3,
        transposed=True,
        warp_bases=warp_bases,
        reg_bases=[],
        instr_shape=[16, 16, 32],
    )
    dot_layout_a: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=wmma_layout, k_width=8
    )
    dot_layout_b: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=wmma_layout, k_width=8
    )
    shared_layout_a: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[256, 8]], [M, BLOCK_K], [1, 0]
    )
    shared_layout_b: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[256, 8]], [BLOCK_N, BLOCK_K], [1, 0]
    )

    a_smem = gl.allocate_shared_memory(
        a_ptr.dtype.element_ty,
        [NUM_BUFFERS, M, BLOCK_K],
        shared_layout_a,
    )
    b_smem = gl.allocate_shared_memory(
        b_ptr.dtype.element_ty,
        [NUM_BUFFERS, BLOCK_N, BLOCK_K],
        shared_layout_b,
    )
    a_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=a_ptr,
        shape=(M, K),
        strides=(stride_am, stride_ak),
        block_shape=(M, BLOCK_K),
        layout=shared_layout_a,
    )
    b_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=b_ptr + pid_n * BLOCK_N * stride_bn,
        shape=(BLOCK_N, K),
        strides=(stride_bn, stride_bk),
        block_shape=(BLOCK_N, BLOCK_K),
        layout=shared_layout_b,
    )

    # NUM_BUFFERS - 1 tiles are prefetched before the issue/wait/WMMA loop.
    for tile in gl.static_range(NUM_BUFFERS - 1):
        gl.amd.cdna5.tdm.async_load(a_desc, [0, tile * BLOCK_K], a_smem.index(tile))
        gl.amd.cdna5.tdm.async_load(b_desc, [0, tile * BLOCK_K], b_smem.index(tile))

    acc = gl.zeros((M, BLOCK_N), gl.float32, wmma_layout)
    num_k_tiles: gl.constexpr = K // BLOCK_K
    gl.amd.cdna5.tdm.async_wait(2 * (NUM_BUFFERS - 2))
    for tile in gl.static_range(num_k_tiles):
        with gl.amd.warp_pipeline_stage("tdm+lds", priority=1):
            a = a_smem.index(tile % NUM_BUFFERS).load(layout=dot_layout_a)
            b = (
                b_smem.index(tile % NUM_BUFFERS)
                .permute([1, 0])
                .load(layout=dot_layout_b)
            )
            gl.amd.cdna5.tdm.async_load(
                a_desc,
                [0, (tile + NUM_BUFFERS - 1) * BLOCK_K],
                a_smem.index((tile + NUM_BUFFERS - 1) % NUM_BUFFERS),
                pred=tile + NUM_BUFFERS - 1 < num_k_tiles,
            )
            gl.amd.cdna5.tdm.async_load(
                b_desc,
                [0, (tile + NUM_BUFFERS - 1) * BLOCK_K],
                b_smem.index((tile + NUM_BUFFERS - 1) % NUM_BUFFERS),
                pred=tile + NUM_BUFFERS - 1 < num_k_tiles,
            )
        # Keep up to NUM_BUFFERS - 2 A/B batches in flight while consuming the oldest.
        gl.amd.cdna5.tdm.async_wait(2 * (NUM_BUFFERS - 2))
        with gl.amd.warp_pipeline_stage("wmma", priority=0):
            acc = gl.amd.cdna5.wmma(a, b, acc)
    gl.amd.cdna5.tdm.async_wait(0)

    offs_m = gl.arange(0, M, gl.SliceLayout(1, wmma_layout))
    offs_n = gl.arange(0, BLOCK_N, gl.SliceLayout(0, wmma_layout))
    tile_n = pid_n * BLOCK_N + offs_n
    addend_a_offsets = (
        offs_m[:, None] * stride_addend_am + tile_n[None, :] * stride_addend_an
    ).to(gl.int32)
    addend_b_offsets = (
        offs_m[:, None] * stride_addend_bm + tile_n[None, :] * stride_addend_bn
    ).to(gl.int32)
    output_offsets = (offs_m[:, None] * stride_om + tile_n[None, :] * stride_on).to(
        gl.int32
    )

    # Preserve the materialized BF16 projection boundary used by torch.mm.
    projected = acc.to(gl.bfloat16)
    addend_a = gl.amd.cdna5.buffer_load(addend_a_ptr, addend_a_offsets)
    addend_b = gl.amd.cdna5.buffer_load(addend_b_ptr, addend_b_offsets)
    gl.amd.cdna5.buffer_store(
        (projected + addend_a + addend_b).to(gl.bfloat16),
        out_ptr,
        output_offsets,
    )


def gluon_wmma_tdm_add3_m16_gfx1250(
    A: torch.Tensor,
    B: torch.Tensor,
    addend_a: torch.Tensor,
    addend_b: torch.Tensor,
) -> torch.Tensor:
    """Run the Kimi-K3 M=16 CDNA5 TDM/LDS/WMMA projection-plus-add3 path."""
    for name, tensor, shape in (
        ("A", A, (16, 3584)),
        ("B", B, (7168, 3584)),
    ):
        if (
            tuple(tensor.shape) != shape
            or tensor.dtype != torch.bfloat16
            or not tensor.is_cuda
            or not tensor.is_contiguous()
            or tensor.device != A.device
        ):
            raise ValueError(
                f"{name} must be contiguous GPU BF16 {shape} colocated with A"
            )
    for name, tensor in (("addend_a", addend_a), ("addend_b", addend_b)):
        if (
            tuple(tensor.shape) != (16, 7168)
            or tensor.dtype != torch.bfloat16
            or not tensor.is_cuda
            or tensor.device != A.device
            or tensor.stride(1) != 1
        ):
            raise ValueError(
                f"{name} must be GPU BF16 (16, 7168) with unit inner stride "
                "colocated with A"
            )

    out = A.new_empty((16, 7168))
    block_n, block_k, num_buffers = 32, 256, 6
    _wmma_tdm_add3_m16_kernel[(7168 // block_n,)](
        A,
        B,
        addend_a,
        addend_b,
        out,
        A.stride(0),
        A.stride(1),
        B.stride(0),
        B.stride(1),
        addend_a.stride(0),
        addend_a.stride(1),
        addend_b.stride(0),
        addend_b.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        NUM_BUFFERS=num_buffers,
        num_warps=block_n // 16,
        num_stages=1,
        waves_per_eu=1,
    )
    return out


def gluon_wmma_tdm_add3_gfx1250(
    A: torch.Tensor,
    B: torch.Tensor,
    addend_a: torch.Tensor,
    addend_b: torch.Tensor,
) -> torch.Tensor:
    """Run the Kimi-K3 CDNA5 projection-plus-add3 path on up to 511 rows.

    Up to 16 rows run as one 16-row tile, 17 to 64 rows as one 64-row tile and
    more on the dense mid-M tiles without a K split. The sum keeps the M16
    kernel's rounding: the projection is materialized in BF16 before each BF16
    addition.
    """
    m = A.shape[0] if A.ndim == 2 else 0
    if not 1 <= m < _LARGEM_MIN_M:
        raise ValueError(
            f"A must hold 1 to {_LARGEM_MIN_M - 1} rows, got {tuple(A.shape)}"
        )
    for name, tensor, shape in (
        ("A", A, (m, 3584)),
        ("B", B, (7168, 3584)),
    ):
        if (
            tuple(tensor.shape) != shape
            or tensor.dtype != torch.bfloat16
            or not tensor.is_cuda
            or not tensor.is_contiguous()
            or tensor.device != A.device
        ):
            raise ValueError(
                f"{name} must be contiguous GPU BF16 {shape} colocated with A"
            )
    for name, tensor in (("addend_a", addend_a), ("addend_b", addend_b)):
        if (
            tuple(tensor.shape) != (m, 7168)
            or tensor.dtype != torch.bfloat16
            or not tensor.is_cuda
            or tensor.device != A.device
            or tensor.stride(1) != 1
        ):
            raise ValueError(
                f"{name} must be GPU BF16 ({m}, 7168) with unit inner stride "
                "colocated with A"
            )

    out = A.new_empty((m, 7168))
    block_n, block_k, num_buffers = 32, 256, _DENSE_BUFFERS
    num_xcds, partitioned = 1, False
    if _use_dense_mid_m_tiles(m):
        block_m, block_n, block_k, warp_bases, num_buffers = _dense_mid_m_tiles(
            m, 3584, 7168
        )
        c48 = _k31_c48_tiles(m, 3584, 7168)
        if c48 is not None:
            block_m, block_n, warp_bases, partitioned = c48
            num_buffers, num_xcds = _DENSE_BUFFERS, _LARGEM_NUM_XCDS
        elif m <= _DENSE_MID_M_NARROW_TILE_MAX_M:
            # Through 128 rows the latent up takes the partitioned 64 x 64
            # tiles that _DENSE_MID_M_PARTITIONED_WEIGHTS gives its plain
            # projection, XCD-ordered; the K tiles and unsplit sum stay, so
            # every output keeps its bits.
            block_n, warp_bases, partitioned = 64, _WARP_BASES_4, True
            num_xcds = _LARGEM_NUM_XCDS
    elif _use_dense_m64_tile(m):
        block_m, warp_bases = 64, _WARP_BASES_4
    else:
        block_m, warp_bases = 16, _WARP_BASES_2
    _launch_wmma_tdm_dense_tiles(
        A,
        B,
        out,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        warp_bases=warp_bases,
        split_k=1,
        num_buffers=num_buffers,
        addends=(addend_a, addend_b),
        num_xcds=num_xcds,
        partitioned=partitioned,
    )
    return out


@triton.jit
def _mm_a16w16_add3_m16_kernel(
    A,
    B,
    AddendA,
    AddendB,
    Out,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_aam: tl.constexpr,
    stride_aan: tl.constexpr,
    stride_abm: tl.constexpr,
    stride_abn: tl.constexpr,
    stride_om: tl.constexpr,
    stride_on: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BF16_BOUNDARY: tl.constexpr,
):
    """Wave32 WMMA projection with a BF16-boundary add3 epilogue."""

    pid_n = tl.program_id(0)
    offs_m = tl.arange(0, 16)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((16, BLOCK_N), dtype=tl.float32)

    a_ptrs = A + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
    for _ in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs, mask=offs_n[None, :] < N, other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    output_mask = offs_n[None, :] < N
    if BF16_BOUNDARY:
        # Match torch.mm's materialized BF16 output before the add3 operation.
        projected = acc.to(tl.bfloat16)
    else:
        # Match gfx950's fused MFMA epilogue: add in FP32, cast at store.
        projected = acc
    add_a = tl.load(
        AddendA + offs_m[:, None] * stride_aam + offs_n[None, :] * stride_aan,
        mask=output_mask,
    )
    add_b = tl.load(
        AddendB + offs_m[:, None] * stride_abm + offs_n[None, :] * stride_abn,
        mask=output_mask,
    )
    tl.store(
        Out + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
        projected + add_a + add_b,
        mask=output_mask,
    )


def triton_mm_a16w16_add3_m16_gfx1250(
    A: torch.Tensor,
    B: torch.Tensor,
    addend_a: torch.Tensor,
    addend_b: torch.Tensor,
    *,
    block_n: int = 32,
    block_k: int = 32,
    num_warps: int = 2,
    num_stages: int = 1,
    waves_per_eu: int = 1,
    bf16_boundary: bool = True,
) -> torch.Tensor:
    """Compute the Kimi K3 M16 projection-plus-add3 with wave32 WMMA."""

    if A.shape != (16, 3584) or B.shape != (7168, 3584):
        raise ValueError(
            "gfx1250 add3 requires A [16,3584] and B [7168,3584], "
            f"got {tuple(A.shape)} and {tuple(B.shape)}"
        )
    for name, tensor, expected_shape in (
        ("addend_a", addend_a, (16, 7168)),
        ("addend_b", addend_b, (16, 7168)),
    ):
        if tensor.shape != expected_shape:
            raise ValueError(f"{name} must have shape {expected_shape}")
    for name, tensor in (("B", B), ("addend_a", addend_a), ("addend_b", addend_b)):
        if tensor.device != A.device or tensor.dtype != A.dtype:
            raise ValueError(f"{name} must be colocated with A and have A's dtype")
    if A.dtype != torch.bfloat16 or not A.is_cuda or not A.is_contiguous():
        raise ValueError("A must be a contiguous GPU BF16 tensor")
    if not B.is_contiguous():
        raise ValueError("B must be contiguous")
    if addend_a.stride(1) != 1 or addend_b.stride(1) != 1:
        raise ValueError("addends must have unit inner stride")
    if block_n not in (16, 32, 64, 128) or block_k not in (
        16,
        32,
        64,
        128,
        256,
    ):
        raise ValueError("unsupported add3 output or K tile")
    if num_stages not in (1, 2, 3, 4):
        raise ValueError("num_stages must be between 1 and 4")

    out = torch.empty_like(addend_a)
    _mm_a16w16_add3_m16_kernel[(triton.cdiv(B.shape[0], block_n),)](
        A,
        B,
        addend_a,
        addend_b,
        out,
        A.stride(0),
        A.stride(1),
        B.stride(0),
        B.stride(1),
        addend_a.stride(0),
        addend_a.stride(1),
        addend_b.stride(0),
        addend_b.stride(1),
        out.stride(0),
        out.stride(1),
        N=B.shape[0],
        K=A.shape[1],
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        BF16_BOUNDARY=bf16_boundary,
        num_warps=num_warps,
        num_stages=num_stages,
        waves_per_eu=waves_per_eu,
        matrix_instr_nonkdim=16,
    )
    return out


@gluon.jit
def _largem_swizzle2d(pid, grid_m, grid_n, GROUP_M: gl.constexpr):
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = gl.minimum(grid_m - group_id * GROUP_M, GROUP_M)
    gl.assume(group_size >= 0)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // group_size
    return pid_m, pid_n


@gluon.jit
def _wmma_tdm_dense_largem_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
    stride_om,
    stride_on,
    M,
    N,
    K,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    GROUP_M: gl.constexpr,
    NUM_BUFFERS: gl.constexpr,
    WARP_BASES: gl.constexpr,
):
    """Dense BF16 CDNA5 TDM/WMMA GEMM for large K3 projections.

    M and N need not be multiples of the block shape. The TDM descriptors are
    bounded by the M and N passed in, so a trailing partial tile loads only
    the rows that exist, and the output store is masked against the same
    bounds, so whatever fills the rest of the tile cannot reach memory.
    """
    gl.static_assert(BLOCK_K == 128, "large-M path is tuned for 128-wide K tiles")
    gl.static_assert(NUM_BUFFERS == 2, "large-M path uses a double-buffer TDM pipeline")

    pid = gl.program_id(0)
    grid_m = gl.cdiv(M, BLOCK_M)
    grid_n = gl.cdiv(N, BLOCK_N)
    pid_m, pid_n = _largem_swizzle2d(pid, grid_m, grid_n, GROUP_M)
    off_m = pid_m * BLOCK_M
    off_n = pid_n * BLOCK_N

    wmma_layout: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3,
        transposed=True,
        warp_bases=WARP_BASES,
        reg_bases=[],
        instr_shape=[16, 16, 32],
    )
    dot_layout_a: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=wmma_layout, k_width=8
    )
    dot_layout_b: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=wmma_layout, k_width=8
    )
    shared_layout_a: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[BLOCK_K, 8]], [BLOCK_M, BLOCK_K], [1, 0]
    )
    shared_layout_b: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[BLOCK_K, 8]], [BLOCK_N, BLOCK_K], [1, 0]
    )

    a_smem = gl.allocate_shared_memory(
        a_ptr.dtype.element_ty,
        [NUM_BUFFERS, BLOCK_M, BLOCK_K],
        shared_layout_a,
    )
    b_smem = gl.allocate_shared_memory(
        b_ptr.dtype.element_ty,
        [NUM_BUFFERS, BLOCK_N, BLOCK_K],
        shared_layout_b,
    )
    a_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=a_ptr + off_m * stride_am,
        shape=(M - off_m, K),
        strides=(stride_am, stride_ak),
        block_shape=(BLOCK_M, BLOCK_K),
        layout=shared_layout_a,
    )
    b_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=b_ptr + off_n * stride_bn,
        shape=(N - off_n, K),
        strides=(stride_bn, stride_bk),
        block_shape=(BLOCK_N, BLOCK_K),
        layout=shared_layout_b,
    )

    gl.amd.cdna5.tdm.async_load(a_desc, [0, 0], a_smem.index(0))
    gl.amd.cdna5.tdm.async_load(b_desc, [0, 0], b_smem.index(0))

    acc = gl.zeros((BLOCK_M, BLOCK_N), gl.float32, wmma_layout)
    num_k_tiles = gl.cdiv(K, BLOCK_K)
    gl.assume(num_k_tiles > 0)
    for i in range(0, num_k_tiles - 1):
        next_idx = i + 1
        gl.amd.cdna5.tdm.async_load(
            a_desc,
            [0, next_idx * BLOCK_K],
            a_smem.index(next_idx % NUM_BUFFERS),
        )
        gl.amd.cdna5.tdm.async_load(
            b_desc,
            [0, next_idx * BLOCK_K],
            b_smem.index(next_idx % NUM_BUFFERS),
        )
        gl.amd.cdna5.tdm.async_wait(2)
        a = a_smem.index(i % NUM_BUFFERS).load(layout=dot_layout_a)
        b = b_smem.index(i % NUM_BUFFERS).permute([1, 0]).load(layout=dot_layout_b)
        acc = gl.amd.cdna5.wmma(a, b, acc)

    gl.amd.cdna5.tdm.async_wait(0)
    last_idx = num_k_tiles - 1
    a = a_smem.index(last_idx % NUM_BUFFERS).load(layout=dot_layout_a)
    b = b_smem.index(last_idx % NUM_BUFFERS).permute([1, 0]).load(layout=dot_layout_b)
    acc = gl.amd.cdna5.wmma(a, b, acc)

    offs_m = off_m + gl.arange(0, BLOCK_M, gl.SliceLayout(1, wmma_layout))
    offs_n = off_n + gl.arange(0, BLOCK_N, gl.SliceLayout(0, wmma_layout))
    output_offsets = (offs_m[:, None] * stride_om + offs_n[None, :] * stride_on).to(
        gl.int32
    )
    gl.amd.cdna5.buffer_store(
        acc.to(out_ptr.dtype.element_ty),
        out_ptr,
        output_offsets,
        mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
    )


def _wmma_tdm_dense_largem_warp_pipeline_launch_metadata(grid, kernel, args):
    """Report useful FLOPs and the issued A/B tile reads plus the BF16 store."""
    m, n, k = args["M"], args["N"], args["K"]
    block_m, block_n = 256 * args["CTA_M"], 256 * args["CTA_N"]
    elem = args["a_ptr"].element_size()
    grid_m = triton.cdiv(m, block_m)
    grid_n = triton.cdiv(n, block_n)
    return {
        "name": f"{kernel.name} [M={m}, N={n}, K={k}]",
        "flops16": 2 * m * n * k,
        # Every cluster streams its A row panel and B column panel once; the
        # multicast hands each to all of the cluster's CTAs.
        "bytes": (grid_n * m + grid_m * n) * k * elem + m * n * elem,
    }


@gluon.jit
def _largem_warp_pipeline_xcd_tile(
    pid, grid_m, grid_n, NUM_XCDS: gl.constexpr, GROUP_M: gl.constexpr
):
    # Workgroups are dispatched round-robin over the XCDs. Give each XCD a
    # contiguous run of tile ids, then group GROUP_M row tiles per column
    # sweep, so tiles that share A rows or B columns run on the same L2.
    num_tiles = grid_m * grid_n
    xcd = pid % NUM_XCDS
    tile = (
        xcd * (num_tiles // NUM_XCDS)
        + gl.minimum(xcd, num_tiles % NUM_XCDS)
        + pid // NUM_XCDS
    )
    width = GROUP_M * grid_n
    first_m = (tile // width) * GROUP_M
    group_size = gl.minimum(grid_m - first_m, GROUP_M)
    pid_m = first_m + (tile % width) % group_size
    pid_n = (tile % width) // group_size
    return pid_m, pid_n


@gluon.jit
def _largem_warp_pipeline_consume(
    a_smem,
    b_smem,
    slot,
    refill_slot,
    a_desc,
    b_desc,
    acc,
    DOT_A: gl.constexpr,
    DOT_B: gl.constexpr,
    BLOCK_K: gl.constexpr,
    REFILL: gl.constexpr,
    CLUSTER: gl.constexpr,
    AHEAD: gl.constexpr = 0,
    refill=None,
):
    # One K tile in two half-K steps. The two waves sharing a SIMD alternate
    # between stage0 (TDM issue + LDS reads) and stage1 (WMMA), so one wave's
    # LDS reads overlap the other wave's matrix work. AHEAD later K tiles'
    # copies may still be in flight. ``refill`` predicates the refill: a
    # predicated-off copy moves nothing but still counts for the waits.
    HALF_K: gl.constexpr = BLOCK_K // 2
    gl.amd.cdna5.tdm.async_wait(2 * AHEAD)
    with gl.amd.warp_pipeline_stage("stage0"):
        if REFILL:
            # Waves 0-3 (one per SIMD) issue the refill of the other slot.
            if refill is None:
                gl.amd.cdna5.tdm.async_load(
                    a_desc, [0, 0], a_smem.index(refill_slot), warp_used_hint=0b1111
                )
                gl.amd.cdna5.tdm.async_load(
                    b_desc, [0, 0], b_smem.index(refill_slot), warp_used_hint=0b1111
                )
            else:
                gl.amd.cdna5.tdm.async_load(
                    a_desc,
                    [0, 0],
                    a_smem.index(refill_slot),
                    warp_used_hint=0b1111,
                    pred=refill,
                )
                gl.amd.cdna5.tdm.async_load(
                    b_desc,
                    [0, 0],
                    b_smem.index(refill_slot),
                    warp_used_hint=0b1111,
                    pred=refill,
                )
        a = a_smem.index(slot).slice(0, HALF_K, 1).load(layout=DOT_A)
        b = b_smem.index(slot).slice(0, HALF_K, 1).permute([1, 0]).load(layout=DOT_B)
    with gl.amd.warp_pipeline_stage("stage1"):
        acc = gl.amd.cdna5.wmma(a, b, acc)
    with gl.amd.warp_pipeline_stage("stage0"):
        a = a_smem.index(slot).slice(HALF_K, HALF_K, 1).load(layout=DOT_A)
        b = (
            b_smem.index(slot)
            .slice(HALF_K, HALF_K, 1)
            .permute([1, 0])
            .load(layout=DOT_B)
        )
        if REFILL:
            a_desc = gl.amd.cdna5.tdm.update_tensor_descriptor(
                a_desc, add_offsets=[0, BLOCK_K]
            )
            b_desc = gl.amd.cdna5.tdm.update_tensor_descriptor(
                b_desc, add_offsets=[0, BLOCK_K]
            )
        if CLUSTER:
            # Keep the cluster's CTAs within one K tile of each other so
            # each multicast refill finds every destination slot free.
            gl.amd.cdna5.cluster.arrive()
    with gl.amd.warp_pipeline_stage("stage1"):
        acc = gl.amd.cdna5.wmma(a, b, acc)
        if CLUSTER:
            gl.amd.cdna5.cluster.wait()
    return a_desc, b_desc, acc


@gluon.constexpr_function
def _largem_warp_pipeline_layouts(cta_m, cta_n, block_k, num_warps, tile_m=256):
    """LDS and WMMA layouts for a ``cta_m x cta_n`` cluster of ``tile_m`` x 256
    tiles (256 x 256 unless ``tile_m`` says otherwise).

    The layouts span the whole cluster tile, and their CGA part places each
    CTA's 256 x 256 slice, so one TDM load multicasts an A row panel to the
    CTAs of a cluster row and a B column panel to those of a cluster column.
    """
    tile = 256
    block_m, block_n = cta_m * tile_m, cta_n * tile
    # CTA-id bits walk M first, then N; the same bases as
    # make_cga_layout([cta_m, cta_n], [cta_m, cta_n], [0, 1]).
    cga = [[1 << i, 0] for i in range(cta_m.bit_length() - 1)] + [
        [0, 1 << i] for i in range(cta_n.bit_length() - 1)
    ]
    padded_a = gl.PaddedSharedLayout.with_identity_for(
        [[block_k, 8]], [block_m, block_k], [1, 0]
    )
    padded_b = gl.PaddedSharedLayout.with_identity_for(
        [[block_k, 8]], [block_n, block_k], [1, 0]
    )
    # Splitting the A rows and B columns across the two LDS partitions lets
    # paired waves read different partitions in the same instruction.
    _, _, local = gl.amd.cdna5.make_partitioned_dot_layouts(
        block_m,
        block_n,
        padded_a,
        padded_b,
        num_warps,
        [16, 16, 32],
        a_transposed=False,
        b_transposed=True,
        slice_m=tile_m,
        slice_n=tile,
        transposed=True,
    )
    wmma_layout = gl.amd.AMDWMMALayout(
        3, local.transposed, local.warp_bases, local.reg_bases, local.instr_shape, cga
    )
    cga_a = gl.DotOperandLayout(0, wmma_layout, 8).cga_layout
    # B sits in LDS as [N, K], so its CGA bases swap the operand's (K, N).
    cga_b = [[x[1], x[0]] for x in gl.DotOperandLayout(1, wmma_layout, 8).cga_layout]
    shared_a, shared_b, _ = gl.amd.cdna5.make_partitioned_dot_layouts(
        tile_m,
        tile,
        gl.PaddedSharedLayout.with_identity_for(
            [[block_k, 8]], [block_m, block_k], [1, 0], cga_a
        ),
        gl.PaddedSharedLayout.with_identity_for(
            [[block_k, 8]], [block_n, block_k], [1, 0], cga_b
        ),
        num_warps,
        [16, 16, 32],
        a_transposed=False,
        b_transposed=True,
        slice_m=tile_m,
        slice_n=tile,
        transposed=True,
    )
    shared_out = gl.PaddedSharedLayout.with_identity_for(
        [[tile, 8]], [block_m, block_n], [1, 0], cga
    )
    return shared_a, shared_b, shared_out, wmma_layout


# The live row count varies with the prefill chunk, so it must not split the
# compile cache on its divisibility.
@gluon.jit(
    launch_metadata=_wmma_tdm_dense_largem_warp_pipeline_launch_metadata,
    do_not_specialize=["M"],
)
def _wmma_tdm_dense_largem_warp_pipeline_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    stride_am,
    stride_bn,
    stride_om,
    M,
    N,
    K,
    CTA_M: gl.constexpr,
    CTA_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    GROUP_M: gl.constexpr,
    NUM_XCDS: gl.constexpr,
    TILE_M: gl.constexpr = 256,
    RING: gl.constexpr = 2,
):
    """Eight-wave warp pipeline BF16 CDNA5 GEMM for wide large-M projections.

    Computes ``out = A @ B.T`` for unit-inner-stride A ``[M, K]``, B ``[N, K]``
    and out ``[M, N]``; K must be a multiple of BLOCK_K. Each program is a
    ``CTA_M x CTA_N`` cluster of CTAs, one 256 x 256 output tile each, that
    share A and B panels through TDM multicast. Ragged M and N edges are
    handled by bounding the TDM descriptors at the real M and N, which
    zero-fills the loads past the edge and clips the TDM store; CTAs wholly
    past the edge still run the loop, so every cluster barrier completes.

    ``TILE_M`` rows per CTA (256, or 128 for one wave of a few hundred rows)
    and ``RING`` K tiles in LDS: with two, one tile's copies are in flight
    while the tile before it multiplies; a 128-row tile's step is short next
    to a copy, so it keeps three.
    """
    gl.static_assert(gl.num_warps() == 8, "the warp pipeline needs two waves per SIMD")
    gl.static_assert(gl.num_ctas() == CTA_M * CTA_N, "one CTA per cluster tile")
    BLOCK_M: gl.constexpr = CTA_M * TILE_M
    BLOCK_N: gl.constexpr = CTA_N * 256
    CLUSTER: gl.constexpr = CTA_M * CTA_N > 1
    # Built here rather than passed in: layout objects are not valid launch
    # arguments for the JIT hooks (compile monitor) that serialize them.
    layouts: gl.constexpr = _largem_warp_pipeline_layouts(
        CTA_M, CTA_N, BLOCK_K, 8, TILE_M
    )
    SHARED_A: gl.constexpr = layouts[0]
    SHARED_B: gl.constexpr = layouts[1]
    SHARED_OUT: gl.constexpr = layouts[2]
    WMMA_LAYOUT: gl.constexpr = layouts[3]
    pid = gl.program_id(0)
    grid_m = gl.cdiv(M, BLOCK_M)
    grid_n = gl.cdiv(N, BLOCK_N)
    pid_m, pid_n = _largem_warp_pipeline_xcd_tile(
        pid, grid_m, grid_n, NUM_XCDS, GROUP_M
    )
    if (
        BLOCK_M == 512
        and BLOCK_N == 512
        and NUM_XCDS == 8
        and a_ptr.dtype.element_ty == gl.bfloat16
        and out_ptr.dtype.element_ty == gl.bfloat16
    ):
        # For these projections, let each XCD pair finish one row of
        # clusters before moving on. Each XCD reuses one A panel across
        # seven columns. Keep the row count out of the compilation key.
        grouped_k = (K == 768) | (K == 1536) | (K == 3584)
        if (grid_m == 16) & (N == 7168) & grouped_k:
            xcd = pid % NUM_XCDS
            local = pid // NUM_XCDS
            pid_m = (local // 7) * 4 + xcd // 2
            pid_n = (xcd % 2) * 7 + local % 7
    off_m = pid_m * BLOCK_M
    off_n = pid_n * BLOCK_N
    dot_a: gl.constexpr = gl.DotOperandLayout(0, WMMA_LAYOUT, 8)
    dot_b: gl.constexpr = gl.DotOperandLayout(1, WMMA_LAYOUT, 8)

    a_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=a_ptr + off_m * stride_am,
        shape=(M - off_m, K),
        strides=(stride_am, 1),
        block_shape=(BLOCK_M, BLOCK_K),
        layout=SHARED_A,
    )
    b_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=b_ptr + off_n * stride_bn,
        shape=(N - off_n, K),
        strides=(stride_bn, 1),
        block_shape=(BLOCK_N, BLOCK_K),
        layout=SHARED_B,
    )
    a_smem = gl.allocate_shared_memory(
        a_ptr.dtype.element_ty, [RING, BLOCK_M, BLOCK_K], SHARED_A
    )
    b_smem = gl.allocate_shared_memory(
        b_ptr.dtype.element_ty, [RING, BLOCK_N, BLOCK_K], SHARED_B
    )

    if RING == 2:
        gl.amd.cdna5.tdm.async_load(
            a_desc, [0, 0], a_smem.index(0), warp_used_hint=0b1111
        )
        gl.amd.cdna5.tdm.async_load(
            b_desc, [0, 0], b_smem.index(0), warp_used_hint=0b1111
        )
        a_desc = gl.amd.cdna5.tdm.update_tensor_descriptor(
            a_desc, add_offsets=[0, BLOCK_K]
        )
        b_desc = gl.amd.cdna5.tdm.update_tensor_descriptor(
            b_desc, add_offsets=[0, BLOCK_K]
        )
        acc = gl.zeros((BLOCK_M, BLOCK_N), gl.float32, WMMA_LAYOUT)
        num_k_tiles = gl.cdiv(K, BLOCK_K)
        gl.assume(num_k_tiles > 0)
        # Double buffer: consuming K tile i refills the other slot with tile
        # i + 1.
        for i in range(0, num_k_tiles - 1):
            a_desc, b_desc, acc = _largem_warp_pipeline_consume(
                a_smem,
                b_smem,
                i % 2,
                (i + 1) % 2,
                a_desc,
                b_desc,
                acc,
                dot_a,
                dot_b,
                BLOCK_K,
                True,
                CLUSTER,
            )
        a_desc, b_desc, acc = _largem_warp_pipeline_consume(
            a_smem,
            b_smem,
            (num_k_tiles - 1) % 2,
            0,
            a_desc,
            b_desc,
            acc,
            dot_a,
            dot_b,
            BLOCK_K,
            False,
            CLUSTER,
        )
    else:
        gl.static_assert(not CLUSTER, "a deeper ring runs without a cluster")
        num_k_tiles = gl.cdiv(K, BLOCK_K)
        gl.assume(num_k_tiles >= RING)
        # RING - 1 K tiles lead the one being multiplied.
        for lead in gl.static_range(RING - 1):
            gl.amd.cdna5.tdm.async_load(
                a_desc, [0, 0], a_smem.index(lead), warp_used_hint=0b1111
            )
            gl.amd.cdna5.tdm.async_load(
                b_desc, [0, 0], b_smem.index(lead), warp_used_hint=0b1111
            )
            a_desc = gl.amd.cdna5.tdm.update_tensor_descriptor(
                a_desc, add_offsets=[0, BLOCK_K]
            )
            b_desc = gl.amd.cdna5.tdm.update_tensor_descriptor(
                b_desc, add_offsets=[0, BLOCK_K]
            )
        acc = gl.zeros((BLOCK_M, BLOCK_N), gl.float32, WMMA_LAYOUT)
        # Consuming K tile i refills the slot tile i - 1 left with tile
        # i + RING - 1. The last RING - 1 tiles refill nothing: their copies
        # are predicated off, so every step waits on the same count (a wait
        # may not sit between the stages of two tiles outside the loop).
        for i in range(0, num_k_tiles):
            a_desc, b_desc, acc = _largem_warp_pipeline_consume(
                a_smem,
                b_smem,
                i % RING,
                (i + RING - 1) % RING,
                a_desc,
                b_desc,
                acc,
                dot_a,
                dot_b,
                BLOCK_K,
                True,
                False,
                RING - 2,
                (i + RING - 1 < num_k_tiles).to(gl.int32),
            )

    # The operand buffers are dead here, so the output staging tile reuses
    # their LDS; one TDM store then writes the clipped tile.
    out_smem = gl.allocate_shared_memory(
        out_ptr.dtype.element_ty, [BLOCK_M, BLOCK_N], SHARED_OUT
    )
    out_smem.store(acc.to(out_ptr.dtype.element_ty))
    out_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=out_ptr + off_m * stride_om + off_n,
        shape=(M - off_m, N - off_n),
        strides=(stride_om, 1),
        block_shape=(BLOCK_M, BLOCK_N),
        layout=SHARED_OUT,
    )
    gl.amd.cdna5.tdm.async_store(out_desc, [0, 0], out_smem)
    gl.amd.cdna5.tdm.async_wait(0)


def gluon_mm_a16w16_largem_gfx1250(
    A: torch.Tensor,
    B: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run K3 BF16 projections on CDNA5 WMMA kernels.

    From ``_LARGEM_WIDE_M`` rows this is the eight-wave warp pipeline kernel with
    256 x 256 tiles; fewer rows use it when it needs under half the waves of
    the four-warp 128 x 128 kernel, and that kernel otherwise, unless one wave
    of the general GEMM's dense tiles covers a narrow output (see
    ``_LARGEM_DENSE_MIN_K``) or of the dense kernel's 128 x 128 tiles covers
    the output. Each covers the whole output, including ragged M
    and N edges, rather than having the caller peel them off into vendor calls.
    """

    if A.ndim != 2 or B.ndim != 2 or A.shape[1] != B.shape[1]:
        raise ValueError("gfx1250 large-M projection expects A [M,K], B [N,K]")
    m, k = map(int, A.shape)
    n = int(B.shape[0])
    if not use_gluon_largem_gfx1250(m, k, n):
        raise ValueError(
            f"gfx1250 large-M projection requires M >= {_LARGEM_MIN_M} "
            f"and a K3 shape, got M={m} N={n} K={k}"
        )
    if (
        A.dtype != torch.bfloat16
        or B.dtype != torch.bfloat16
        or not A.is_cuda
        or A.device != B.device
        or not A.is_contiguous()
        or not B.is_contiguous()
    ):
        raise ValueError(
            "gfx1250 large-M projection requires contiguous GPU BF16 inputs"
        )
    if k % 128 != 0:
        raise ValueError(
            f"gfx1250 large-M projection requires K divisible by 128, got K={k}"
        )

    if out is None:
        out = A.new_empty((m, n))
    elif (
        out.shape != (m, n)
        or out.dtype != A.dtype
        or out.device != A.device
        or not out.is_contiguous()
    ):
        raise ValueError(
            "gfx1250 large-M output must be contiguous BF16 with shape "
            f"{(m, n)} on {A.device}"
        )
    tiles = _mm_a16w16_tiles(m, n, k) if k >= _LARGEM_DENSE_MIN_K else None
    if tiles is None:
        _launch_largem(A, B, out)
        return out
    block_m, block_n, block_k, num_buffers, warp_bases, split_k = tiles
    _launch_wmma_tdm_dense_tiles(
        A,
        B,
        out,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        num_buffers=num_buffers,
        warp_bases=warp_bases,
        split_k=split_k,
    )
    return out


def gluon_mm_a16w16_mla_qkv_gate_packed_gfx1250(
    A: torch.Tensor, B: torch.Tensor
) -> torch.Tensor:
    """Project K3 MLA QKV-a and gate rows with one GEMM over the packed weight,
    at the rows ``use_gluon_mla_qkv_gate_packed_gfx1250`` admits.
    """

    if A.ndim != 2 or B.ndim != 2 or A.shape[1] != B.shape[1]:
        raise ValueError("gfx1250 MLA packed projection expects A [M,K], B [N,K]")
    m, k = map(int, A.shape)
    n = int(B.shape[0])
    if not use_gluon_mla_qkv_gate_packed_gfx1250(m, k, n):
        raise ValueError(
            "gfx1250 MLA packed projection requires B [3648,7168] and M in "
            f"{_MLA_QKV_GATE_PACKED_ROWS}, got M={m} N={n} K={k}"
        )
    if (
        A.dtype != torch.bfloat16
        or B.dtype != torch.bfloat16
        or not A.is_cuda
        or A.device != B.device
        or not A.is_contiguous()
        or not B.is_contiguous()
    ):
        raise ValueError(
            "gfx1250 MLA packed projection requires contiguous GPU BF16 inputs"
        )
    out = A.new_empty((m, n))
    _launch_packed_projection(A, B, out)
    return out


def _launch_packed_projection(
    A: torch.Tensor, B: torch.Tensor, out: torch.Tensor
) -> None:
    """Store a packed K3 projection on kernels without CTA clusters: one wave
    of the dense kernel's 128 x 64 tiles where it covers the output, else its
    128 x 128 tiles through ``_MLA_QKV_GATE_PACKED_DENSE_MAX_M`` rows, then the
    large-M kernel's own tiles."""
    m, k = map(int, A.shape)
    n = int(B.shape[0])
    if m > _MLA_QKV_GATE_PACKED_DENSE_MAX_M:
        _launch_largem_tiles(A, B, out)
    elif triton.cdiv(m, 128) * triton.cdiv(n, 64) > _NUM_CUS:
        _launch_wmma_tdm_dense_tiles(
            A,
            B,
            out,
            block_m=128,
            block_n=128,
            block_k=128,
            warp_bases=_WARP_BASES_4,
            split_k=1,
            num_buffers=4,
            num_xcds=_LARGEM_NUM_XCDS,
            partitioned=k >= _DENSE_MID_M_PARTITIONED_MIN_K,
            # Keep the 56-tile input projection loop compact. The K order
            # and the four-stage TDM pipeline stay the same.
            rolled_k=True if (k, n) == _K31_INPUT_PACKED_SHAPE else None,
        )
    else:
        _launch_wmma_tdm_dense_tiles(
            A,
            B,
            out,
            block_m=128,
            block_n=64,
            block_k=128,
            num_buffers=4,
            warp_bases=_WARP_BASES_8,
            split_k=1,
        )


def _largem_warp_pipeline_cluster(m: int, n: int) -> tuple[int, int] | None:
    """Return the warp pipeline kernel's CTA cluster for an ``[m, n]`` output,
    or None when the other large-M kernels should run it."""
    # Narrower outputs leave the warp pipeline kernel's 256-wide grid underfilled.
    if n < _LARGEM_WARP_PIPELINE_MIN_N:
        return None
    if m >= _LARGEM_WIDE_M:
        return _LARGEM_WARP_PIPELINE_CLUSTER

    def waves(cluster: tuple[int, int]) -> int:
        cta_m, cta_n = cluster
        clusters = triton.cdiv(m, 256 * cta_m) * triton.cdiv(n, 256 * cta_n)
        return triton.cdiv(clusters * cta_m * cta_n, _NUM_CUS)

    cluster = min(_LARGEM_WARP_PIPELINE_CLUSTERS, key=waves)
    small_tiles = triton.cdiv(m, 128) * triton.cdiv(n, 128)
    if 2 * waves(cluster) < triton.cdiv(small_tiles, _NUM_CUS):
        return cluster
    return None


def _largem_warp_pipeline_bulk_n(
    m: int, n: int, k: int, cluster: tuple[int, int]
) -> int:
    """Return the leading columns of an ``[m, n]`` output that the warp
    pipeline kernel runs in ``cluster``, or ``n`` for all of them.

    Fewer columns are returned when they fill whole waves of CTAs and the
    remaining ones, at most ``_LARGEM_TAIL_MAX_N``, fit one wave of dense tiles.
    """
    cta_m, cta_n = cluster
    column_ctas = cta_m * cta_n * triton.cdiv(m, 256 * cta_m)
    step = 256 * cta_n * (_NUM_CUS // math.gcd(_NUM_CUS, column_ctas))
    bulk_n = n // step * step
    if (
        bulk_n == 0
        or n - bulk_n > _LARGEM_TAIL_MAX_N
        or _mm_a16w16_tiles(m, n - bulk_n, k) is None
    ):
        return n
    return bulk_n


def _warp_pipeline_rounds(m: int, n: int, k: int, cluster: tuple[int, int]) -> int:
    cta_m, cta_n = cluster
    bulk_n = _largem_warp_pipeline_bulk_n(m, n, k, cluster)
    clusters = triton.cdiv(m, 256 * cta_m) * triton.cdiv(bulk_n, 256 * cta_n)
    return triton.cdiv(clusters * cta_m * cta_n, _NUM_CUS)


def _warp_pipeline_lead(m: int, n: int, k: int, cluster: tuple[int, int]) -> int:
    """Return the leading rows of an ``[m, n]`` output that the warp pipeline
    kernel runs in ``cluster``, or ``m`` for all of them (see
    ``_LARGEM_ROW_TAIL_MIN_K``)."""
    if k < _LARGEM_ROW_TAIL_MIN_K or (
        k < _LARGEM_ROW_TAIL_NARROW_K and n < _LARGEM_ROW_TAIL_NARROW_MIN_N
    ):
        return m
    rounds = _warp_pipeline_rounds(m, n, k, cluster)
    lead = (m - 1) // 256 * 256
    while lead > 0 and m - lead < _LARGEM_MIN_M:
        lead_cluster = _largem_warp_pipeline_cluster(lead, n)
        if lead_cluster is None:
            break
        if _warp_pipeline_rounds(lead, n, k, lead_cluster) < rounds:
            return lead if use_gluon_wmma_dense_gfx1250(m - lead, k, n) else m
        lead -= 256
    if (
        m - lead == _LARGEM_MIN_M
        and m < _LARGEM_WIDE_M
        and (k, n) in _LARGEM_ROW_TAIL_LARGEM_SHAPES
    ):
        lead_cluster = _largem_warp_pipeline_cluster(lead, n)
        if (
            lead_cluster is not None
            and _warp_pipeline_rounds(lead, n, k, lead_cluster) < rounds
        ):
            return lead
    # A longer tail that one wave of 128-row warp pipeline tiles holds also
    # replaces the extra round, with the single launch's bits. The wave barely
    # slows with its rows while the lead's rounds shorten with theirs, so the
    # tail takes as many rows as one wave holds.
    best = m
    while lead > 0 and triton.cdiv(m - lead, 128) * triton.cdiv(n, 256) <= _NUM_CUS:
        if _largem_small_wave(m - lead, n, k):
            lead_cluster = _largem_warp_pipeline_cluster(lead, n)
            if (
                lead_cluster is not None
                and _warp_pipeline_rounds(lead, n, k, lead_cluster) < rounds
            ):
                best = lead
        lead -= 256
    return best


def _largem_small_wave(m: int, n: int, k: int) -> bool:
    """Whether an ``[m, n]`` large-M output runs as one wave of 128-row warp
    pipeline tiles: they hold it, one wave of the dense kernel's 128 x 128
    tiles does not, and the reduction is deep enough for their ring."""
    return (
        n >= _LARGEM_WARP_PIPELINE_MIN_N
        and k % _LARGEM_BLOCK_K == 0
        and k // _LARGEM_BLOCK_K >= _SMALL_WAVE_RING
        and triton.cdiv(m, 128) * triton.cdiv(n, 256) <= _NUM_CUS
        and triton.cdiv(m, 128) * triton.cdiv(n, 128) > _NUM_CUS
    )


def _small_wave_takes(A: torch.Tensor, out: torch.Tensor) -> bool:
    """Whether the warp pipeline kernel takes these operands: its TDM store
    needs a contiguous BF16 output, its loads a contiguous A."""
    return out.is_contiguous() and A.is_contiguous() and out.dtype == torch.bfloat16


def _launch_small_wave(A: torch.Tensor, B: torch.Tensor, out: torch.Tensor) -> None:
    """One wave of 128-row warp pipeline tiles on a three-slot K ring."""
    m, k = A.shape
    n = B.shape[0]
    _wmma_tdm_dense_largem_warp_pipeline_kernel[
        (triton.cdiv(m, 128) * triton.cdiv(n, 256),)
    ](
        A,
        B,
        out,
        A.stride(0),
        B.stride(0),
        out.stride(0),
        m,
        n,
        k,
        CTA_M=1,
        CTA_N=1,
        BLOCK_K=_LARGEM_BLOCK_K,
        GROUP_M=8,
        NUM_XCDS=_LARGEM_NUM_XCDS,
        TILE_M=128,
        RING=_SMALL_WAVE_RING,
        num_warps=8,
        waves_per_eu=2,
        num_ctas=1,
    )


def _largem_row_plan(
    m: int, n: int, k: int
) -> tuple[bool, tuple[int, int] | None, int]:
    """Select a small wave or a cluster and leading rows for contiguous BF16."""
    if _largem_small_wave(m, n, k):
        return True, None, m
    cluster = _largem_warp_pipeline_cluster(m, n)
    lead = _warp_pipeline_lead(m, n, k, cluster) if cluster is not None else m
    return False, cluster, lead


# Projections repeat their shapes across layers. Keep only integer dimensions,
# never operands or symbolic shapes, and bound the number of prompt lengths.
_cached_largem_row_plan = lru_cache(maxsize=128)(_largem_row_plan)


def _launch_largem(A: torch.Tensor, B: torch.Tensor, out: torch.Tensor) -> None:
    """Store ``A @ B.T`` in ``out``'s dtype with the large-M kernels."""
    m, k = A.shape
    n = B.shape[0]
    if _small_wave_takes(A, out):
        if type(m) is int and type(n) is int and type(k) is int:
            small, cluster, lead = _cached_largem_row_plan(m, n, k)
        else:
            small, cluster, lead = _largem_row_plan(m, n, k)
        if small:
            _launch_small_wave(A, B, out)
            return
        if lead < m:
            _launch_largem(A[:lead], B, out[:lead])
            if m - lead < _LARGEM_MIN_M:
                gluon_wmma_tdm_dense_gfx1250(A[lead:], B, out=out[lead:], split_k=None)
            elif _largem_small_wave(m - lead, n, k) and _small_wave_takes(
                A[lead:], out[lead:]
            ):
                # The same bits as the large-M 128 x 128 tiles, in one wave.
                _launch_small_wave(A[lead:], B, out[lead:])
            else:
                _launch_largem_tiles(A[lead:], B, out[lead:])
            return
    else:
        # The warp pipeline's TDM store needs a contiguous output.
        cluster = _largem_warp_pipeline_cluster(m, n) if out.is_contiguous() else None
    if cluster is not None:
        cta_m, cta_n = cluster
        bulk_n = _largem_warp_pipeline_bulk_n(m, n, k, cluster)
        grid = triton.cdiv(m, 256 * cta_m) * triton.cdiv(bulk_n, 256 * cta_n)
        _wmma_tdm_dense_largem_warp_pipeline_kernel[(grid,)](
            A,
            B,
            out,
            A.stride(0),
            B.stride(0),
            out.stride(0),
            m,
            bulk_n,
            k,
            CTA_M=cta_m,
            CTA_N=cta_n,
            BLOCK_K=_LARGEM_BLOCK_K,
            GROUP_M=_LARGEM_WARP_PIPELINE_GROUP_M,
            NUM_XCDS=_LARGEM_NUM_XCDS,
            num_warps=8,
            waves_per_eu=2,
            num_ctas=cta_m * cta_n,
        )
        if bulk_n < n:
            block_m, block_n, block_k, num_buffers, warp_bases, split_k = (
                _mm_a16w16_tiles(m, n - bulk_n, k)
            )
            _launch_wmma_tdm_dense_tiles(
                A,
                B[bulk_n:],
                out[:, bulk_n:],
                block_m=block_m,
                block_n=block_n,
                block_k=block_k,
                num_buffers=num_buffers,
                warp_bases=warp_bases,
                split_k=split_k,
            )
        return

    if triton.cdiv(m, 128) * triton.cdiv(n, 128) <= _NUM_CUS:
        # One wave of the dense kernel's 128 x 128 tiles, on its four-deep
        # ring, runs the output it covers; past one wave this kernel does.
        _launch_wmma_tdm_dense_tiles(
            A,
            B,
            out,
            block_m=128,
            block_n=128,
            block_k=128,
            warp_bases=_WARP_BASES_4,
            split_k=1,
            num_buffers=4,
            num_xcds=_LARGEM_NUM_XCDS,
            partitioned=k >= _DENSE_MID_M_PARTITIONED_MIN_K,
            # The KDA projection uses this same four-stage loop at 321-511 rows.
            rolled_k=True if (n, k) == (6288, 7168) and 512 <= m <= 640 else None,
        )
        return
    _launch_largem_tiles(A, B, out)


def _launch_largem_tiles(A: torch.Tensor, B: torch.Tensor, out: torch.Tensor) -> None:
    """Store ``A @ B.T`` with the large-M kernel's 128- or 256-row tiles."""
    m, k = A.shape
    n = B.shape[0]
    if m >= _LARGEM_WIDE_M and n >= _LARGEM_WIDE_N:
        block_m, block_n = 256, 256
        warp_bases, num_warps = _WARP_BASES_8, 8
        # A 256-wide tile already spans enough columns that grouping rows
        # for L2 reuse costs more than it returns.
        group_m = 1
    else:
        block_m = 128 if m < _LARGEM_BLOCK_M_CROSSOVER else 256
        # Only the block shape has to divide evenly here. Ragged M and N edges
        # are handled inside the kernel: its TDM descriptors are bounded by the
        # real M and N, so the trailing partial tiles load only the rows that
        # exist, and its stores are masked against the same bounds.
        block_n = block_m if n % block_m == 0 else 128
        warp_bases, num_warps = _WARP_BASES_4, 4
        group_m = 8
    grid = triton.cdiv(m, block_m) * triton.cdiv(n, block_n)
    _wmma_tdm_dense_largem_kernel[(grid,)](
        A,
        B,
        out,
        A.stride(0),
        A.stride(1),
        B.stride(0),
        B.stride(1),
        out.stride(0),
        out.stride(1),
        m,
        n,
        k,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=128,
        GROUP_M=group_m,
        NUM_BUFFERS=2,
        WARP_BASES=warp_bases,
        num_warps=num_warps,
        num_stages=1,
    )


def _select_split_k(ctas: int, k_tiles: int, candidates: tuple[int, ...]) -> int:
    """Return the first candidate that divides the K tiles, leaves at least
    two per split, and keeps the grid within one wave on the CUs."""
    for split in candidates:
        if k_tiles % split == 0 and k_tiles // split >= 2 and ctas * split <= _NUM_CUS:
            return split
    return 1


def _mm_a16w16_tiles(
    m: int, n: int, k: int
) -> tuple[int, int, int, int, tuple[tuple[int, int], ...], int] | None:
    """Return ``(block_m, block_n, block_k, num_buffers, warp_bases, split_k)``
    for the dense kernel, or None once 128x64 tiles alone fill the CUs."""
    if m <= 32:
        block_k = 256 if k % 256 == 0 else 128
        if m <= 16:
            return 16, 16, block_k, 6, _WARP_BASES_1, 1
        return 32, 16, block_k, 6, _WARP_BASES_M2, 1
    if m <= 128:
        block_m = 64 if m <= 64 else 128
        block_k = 256 if block_m == 64 and k % 256 == 0 else 128
        m_tiles = triton.cdiv(m, block_m)
        k_tiles = k // block_k
        split_k = _select_split_k(m_tiles * triton.cdiv(n, 16), k_tiles, _MID_M_SPLIT_K)
        if split_k == _MID_M_SPLIT_K[0]:
            warp_bases = _WARP_BASES_M4 if block_m == 64 else _WARP_BASES_M8
            return block_m, 16, block_k, 4, warp_bases, split_k
        split_k = _select_split_k(m_tiles * triton.cdiv(n, 32), k_tiles, _MID_M_SPLIT_K)
        return block_m, 32, block_k, 4, _WARP_BASES_4, split_k
    ctas = triton.cdiv(m, 128) * triton.cdiv(n, 64)
    if ctas > _NUM_CUS:
        return None
    k_tiles = k // 128
    split_k = 2 if k_tiles % 2 == 0 and k_tiles >= 16 and 2 * ctas <= _NUM_CUS else 1
    return 128, 64, 128, 4, _WARP_BASES_8, split_k


def _use_128_column_tiles(block_m: int, n: int) -> bool:
    """Return whether unsplit 128-column tiles beat the narrower choices.

    They read each activation tile once per 128 weight rows. Covering half
    the CUs or fewer leaves CUs idle, and past one wave two resident
    128-row programs keep only two TDM buffers each.
    """
    tiles = triton.cdiv(n, 128)
    return tiles > _NUM_CUS // 2 and (block_m < 128 or tiles <= _NUM_CUS)


def _mm_a16w16_wide_tiles(
    m: int, n: int
) -> tuple[int, int, int, int, tuple[tuple[int, int], ...], int] | None:
    """Return 128-column dense tiles for a wide output of up to 128 rows."""
    if m > 128:
        return None
    block_m = 16 if m <= 16 else 32 if m <= 32 else 64 if m <= 64 else 128
    if not _use_128_column_tiles(block_m, n):
        return None
    if block_m == 128:
        return 128, 128, 128, 4, _WARP_BASES_8, 1
    return block_m, 128, 128, 6 if block_m == 16 else 4, _WARP_BASES_N8, 1


def use_gluon_mm_a16w16_gfx1250(m: int, k: int, n: int) -> bool:
    """Return whether the general CDNA5 BF16 GEMM accepts this shape."""
    return m >= 1 and n % 16 == 0 and k % 128 == 0


def gluon_mm_a16w16_gfx1250(
    A: torch.Tensor,
    B: torch.Tensor,
    out_dtype: torch.dtype,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``A @ B.T`` from BF16 operands with FP32 accumulation on CDNA5.

    Batches the dense kernel can tile within one wave of the CUs run there,
    split along K while the tiles leave CUs idle; larger ones run on the
    large-M kernel.

    Args:
        A: BF16 activations shaped ``[M, K]`` with unit column stride.
        B: Contiguous BF16 weights shaped ``[N, K]`` on A's device.
        out_dtype: FP32 or BF16 result dtype.
        out: Optional ``[M, N]`` destination of ``out_dtype`` with unit column
            stride.

    Returns:
        The ``[M, N]`` projection, using ``out`` when supplied.
    """
    if out_dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"out_dtype must be FP32 or BF16, got {out_dtype}")
    if A.ndim != 2 or B.ndim != 2:
        raise ValueError("A and B must be 2D")
    m, k = A.shape
    n = B.shape[0]
    if B.shape[1] != k:
        raise ValueError(f"B must be [N, {k}], got {tuple(B.shape)}")
    if (
        A.dtype != torch.bfloat16
        or B.dtype != torch.bfloat16
        or not A.is_cuda
        or B.device != A.device
        or A.stride(1) != 1
        or not B.is_contiguous()
    ):
        raise ValueError(
            "A must be GPU BF16 with unit column stride and B contiguous GPU "
            "BF16 colocated with A"
        )
    if not use_gluon_mm_a16w16_gfx1250(m, k, n):
        raise ValueError(
            f"BF16 GEMM needs M >= 1, N % 16 == 0 and K % 128 == 0, "
            f"got M={m}, N={n}, K={k}"
        )
    if out is None:
        out = torch.empty((m, n), device=A.device, dtype=out_dtype)
    elif (
        tuple(out.shape) != (m, n)
        or out.dtype != out_dtype
        or out.device != A.device
        or out.stride(1) != 1
    ):
        raise ValueError(
            f"out must be GPU {out_dtype} ({m}, {n}) with unit column stride"
        )

    if (
        (k, n) == _K31_INPUT_PACKED_SHAPE
        and m >= _LARGEM_MIN_M
        and out_dtype == torch.bfloat16
        and A.is_contiguous()
        and out.is_contiguous()
    ):
        if m > _MLA_QKV_GATE_PACKED_DENSE_MAX_M:
            _launch_largem(A, B, out)
        else:
            _launch_packed_projection(A, B, out)
        return out
    tiles = _mm_a16w16_wide_tiles(m, n) or _mm_a16w16_tiles(m, n, k)
    if tiles is None:
        _launch_largem(A, B, out)
        return out
    block_m, block_n, block_k, num_buffers, warp_bases, split_k = tiles
    _launch_wmma_tdm_dense_tiles(
        A,
        B,
        out,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        num_buffers=num_buffers,
        warp_bases=warp_bases,
        split_k=split_k,
    )
    return out


def _mm_a16w16_fp8_tiles(
    m: int, n: int, k: int
) -> tuple[int, int, int, int, tuple[tuple[int, int], ...], int] | None:
    """Return the dense tiles for a quantized ``[M, N]`` result, or None.

    The split-K reduction writes the codes, so up to 32 rows trade the
    unsplit tiles for 32-column tiles split K in two.
    """
    if m <= 32:
        block_k = 256 if k % 256 == 0 else 128
        if (k // block_k) % 2 or k // block_k < 4:
            return None
        if m <= 16:
            return 16, 32, block_k, 6, _WARP_BASES_2, 2
        return 32, 32, block_k, 6, _WARP_BASES_4, 2
    tiles = _mm_a16w16_tiles(m, n, k)
    return tiles if tiles is not None and tiles[5] > 1 else None


def supports_gluon_grouped_mm_a16w16_fp8_gfx1250(
    m: int, g: int, n: int, k: int
) -> bool:
    """Return whether the grouped GEMM can quantize its output here: the
    dense tiles split K, so the reduction writes the codes."""
    if not use_gluon_mm_a16w16_gfx1250(m, k, n) or n % 32:
        return False
    return _mm_a16w16_fp8_tiles(m, g * n, k) is not None


def gluon_grouped_mm_a16w16_gfx1250(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    out: torch.Tensor | None,
    quantize: bool,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Compute ``out[:, g] = x[:, g] @ weight[g].T`` for every group in one grid.

    Batches the dense tiles cover run every group in one launch (plus the
    split-K reduction); larger ones run ``gluon_mm_a16w16_gfx1250`` per group.

    Args:
        x: BF16 ``[M, G, K]`` with unit inner stride; token and group strides
            are free (e.g. a slice of padded attention heads).
        weight: Contiguous BF16 ``[G, N, K]`` on x's device.
        out: Optional contiguous BF16 ``[M, G, N]`` destination; None with
            ``quantize``.
        quantize: Return instead the group-32 E4M3 codes ``[M, G * N]`` and
            uint8 UE8M0 scales ``[M, G * N / 32]`` of the BF16 result, which
            needs ``supports_gluon_grouped_mm_a16w16_fp8_gfx1250``.

    Returns:
        BF16 ``[M, G, N]``, or (codes, scales) with ``quantize``.
    """
    if x.ndim != 3 or weight.ndim != 3:
        raise ValueError("grouped GEMM expects [M, G, K] and [G, N, K]")
    m, g, k = x.shape
    n = weight.shape[1]
    if weight.shape[0] != g or weight.shape[2] != k:
        raise ValueError("grouped GEMM group/K mismatch")
    if (
        x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or not x.is_cuda
        or weight.device != x.device
        or x.stride(2) != 1
        or not weight.is_contiguous()
    ):
        raise ValueError(
            "x must be GPU BF16 with unit inner stride and weight contiguous "
            "GPU BF16 colocated with x"
        )
    if not use_gluon_mm_a16w16_gfx1250(m, k, n):
        raise ValueError(
            f"grouped GEMM needs M >= 1, N % 16 == 0 and K % 128 == 0, "
            f"got M={m}, N={n}, K={k}"
        )
    if quantize:
        if out is not None:
            raise ValueError("the quantized grouped GEMM allocates its output")
        if not supports_gluon_grouped_mm_a16w16_fp8_gfx1250(m, g, n, k):
            raise ValueError(f"no split-K grouped tiles for M={m} G={g} N={n} K={k}")
        tiles = _mm_a16w16_fp8_tiles(m, g * n, k)
        fp8_out = (
            torch.empty((m, g * n), dtype=torch.float8_e4m3fn, device=x.device),
            torch.empty((m, g * n // 32), dtype=torch.uint8, device=x.device),
        )
    else:
        tiles = _mm_a16w16_tiles(m, g * n, k)
        fp8_out = None
        if out is None:
            out = torch.empty((m, g, n), dtype=x.dtype, device=x.device)
        elif (
            tuple(out.shape) != (m, g, n)
            or out.dtype != x.dtype
            or out.device != x.device
            or not out.is_contiguous()
        ):
            raise ValueError(f"out must be contiguous GPU BF16 ({m}, {g}, {n})")
        if tiles is None:
            for group in range(g):
                gluon_mm_a16w16_gfx1250(
                    x[:, group], weight[group], x.dtype, out=out[:, group]
                )
            return out
    block_m, block_n, block_k, num_buffers, warp_bases, split_k = tiles
    _launch_wmma_tdm_dense_tiles(
        x,
        weight,
        out,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        num_buffers=num_buffers,
        warp_bases=warp_bases,
        split_k=split_k,
        fp8_out=fp8_out,
    )
    return out if fp8_out is None else fp8_out


__all__ = [
    "use_gluon_largem_gfx1250",
    "use_gluon_mla_qkv_gate_packed_gfx1250",
    "use_gluon_mm_a16w16_gfx1250",
    "supports_gluon_grouped_mm_a16w16_fp8_gfx1250",
    "gluon_grouped_mm_a16w16_gfx1250",
    "use_gluon_wmma_dense_gfx1250",
    "use_gluon_wmma_dense_decode_gfx1250",
    "gluon_mm_a16w16_gfx1250",
    "gluon_mm_a16w16_largem_gfx1250",
    "gluon_mm_a16w16_mla_qkv_gate_packed_gfx1250",
    "gluon_wmma_tdm_dense_gfx1250",
    "gluon_wmma_tdm_kda_qkvfab_gfx1250",
    "gluon_wmma_tdm_mla_qkv_gate_gfx1250",
    "gluon_wmma_tdm_add3_m16_gfx1250",
    "triton_mm_a16w16_add3_m16_gfx1250",
]
