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

"""Dynamic-MXFP4-activation (A4W4) SiLU MoE stages on N16 weights for gfx950.

Serves checkpoints whose experts quantize activations to MXFP4 at runtime
(for example Quark MXFP4 with dynamic activations): both GEMMs are
``e2m1 x e2m1`` scaled MFMAs with E8M0 block scales on both operands.

Pipeline (all launches on the caller's stream, no host synchronization):

1. ``..._prep`` quantizes the BF16 tokens to MXFP4. For decode-sized route
   sets (up to ``_GROUPED_MAX_ROUTES``) one extra program groups the routes
   by expert; for larger sets extra programs count chunks of routes per
   expert and ``..._sort`` then places the routes into expert blocks.
2. ``..._stage1`` gathers each block's tokens, runs the gate/up GEMM, applies
   ``SiLU(gate) * up`` and requantizes the intermediate to MXFP4 in
   sorted-route order; one extra program splits the blocks into the down
   GEMM's chunks.
3. ``..._stage2`` runs the down GEMM and writes BF16 per-route outputs.
4. ``..._combine`` reduces each token's routes in FP32 top-k slot order;
   with ``do_finalize=False`` the per-route outputs are returned instead.
   After the chunked sort, with the chunked (not the persistent) stage 2,
   the finalize keeps the per-route outputs in the sort's compact route
   order (each block's routes on consecutive rows) and the combine finds
   each route's row through the sort's route map; returned (deferred)
   outputs stay in token order.

Decode route sets run ``..._decode_stage2``: one program per (expert group,
N tile) first issues the loads of its weight fragments over the whole K, so
every expert's weights are read once and all of them are in flight together,
then runs the group's routes 16 at a time against them. Nothing reuses the
decode stages' weights, so they load them non-temporally (``.cg``).
``..._decode_stage1`` does the same for the gate/up GEMM where a wave's
fragments over the whole hidden width fit its registers (a tile's
activations staged in LDS that the waves share), for the route sets
``_decode_config`` picks; other route sets stream their weights through
the 16-route block stage 1 instead. Larger sets (prefill)
run a block-tiled gate/up GEMM whose 32- or 64-route blocks share
activations through LDS, and a down GEMM that holds 512 W2 columns in
registers over chunks of up to 128 sorted rows of one expert (512 for the
largest sets). When their BF16 route outputs outgrow the Infinity Cache,
stage 2 and the combine alternate over column slices of the output so the
combine reads them back from the cache. For large route sets, stage 2 is
``..._stage2_persistent``: ranges of route blocks per program, an expert's
W2 held in registers across them. The block stages stream W2 non-temporally
(each program reads its W2 columns once), and W13 too while experts average
at most half a route block (``_STREAM_S1_MAX_BLOCK_FILL``); with more, the
blocks of an expert re-read its W13 from L2. Every schedule produces the
same bits.

An optional shared expert runs in the same launches as one more expert
that every token routes to (its blocks lead the sorted order), and the
combine adds its BF16 output to the BF16 routed sum.

Numerics match the portable Triton path: per-32 E8M0 scale
``2**(floor(log2(amax rounded to a power of two)) - 2)`` (the checkpoint's
Quark "even" mode) with saturating round-to-nearest-even E2M1, gate and up
rounded to BF16, ``SiLU(gate)`` rounded to BF16, the product rounded to BF16
before requantization, and BF16 per-route outputs summed in FP32. A positive
``SWIGLU_LIMIT`` selects the clamped SwiGLU: the BF16 gate is capped at the
limit and the BF16 up value clamped to ``[-limit, limit]`` before the SiLU.

Weights use the N16 bank of ``n16_weights.py`` (shared with the MXFP8
SiTU pipelines), so every wave reads its MFMA weight fragment as one
contiguous 1 KiB load. This is the E2M1-activation counterpart of
``mxfp8_gemm.py``.
"""

from __future__ import annotations

import dataclasses
import functools
from dataclasses import dataclass

import torch
from tokenspeed_kernel_amd._extern import (
    extern_compile_options,
    shared_load_i32_masked,
    shared_store_i32_masked,
)
from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.deferred import validate_deferred_out
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.n16_weights import (
    _n16_weight_offset,
    _n32_scale_offset,
    n16_mxfp4_shape,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.prefill_stage1 import (
    a_operand_lds_layout,
    lds_copy_layout,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.quantize_gluon import (
    _mxfp4_quantize_tile_impl,
    scaled_downcast_layout,
)

_MXFP4_BLOCK = gl.constexpr(32)
# At I=1024 the block stages transfer eight E8M0 scales per lane in two
# words. The 16-row decode stages keep linear scales.
_QUAD_SCALE_INTER = gl.constexpr(1024)
# gfx950 (MI350/MI355) dispatches workgroups round-robin over 8 XCDs.
_NUM_XCDS = 8
# Route sets up to this size are grouped by expert in one program of the
# quantization launch, in 16-route panels for the decode stages or in route
# blocks for the block stages; larger sets run the chunked sort
# (gluon_mxfp4_a4w4_moe_apply_sort_gfx950) after it.
_GROUPED_MAX_ROUTES = 8192
# Route sets up to this size take the decode stages. They also beat the
# block stages on small prefill chunks; from about 1024 tokens the block
# stages win.
_DECODE_MAX_ROUTES = 8192
# Waves of the quantization launch (and of its route grouping program).
_PREP_WARPS = 4
# Larger route sets are sorted in this many chunks of consecutive routes:
# the quantization launch counts each chunk's routes per expert, and one
# sort launch, a program a chunk, places them
# (gluon_mxfp4_a4w4_moe_apply_sort_gfx950).
_SORT_CHUNKS = gl.constexpr(64)
# Rows of the decode stages' route tiles, and the height of the expert
# panels the grouping lays the routes out in.
_DECODE_TILE = gl.constexpr(16)
# Shared-expert routes per decode-stage group: every token routes to the
# shared expert, so one group of all of them would trail the launch.
_SHARED_GROUP_ROUTES = gl.constexpr(64)
# Stage 2 and the combine run over column slices of the output whose BF16
# route outputs fit the Infinity Cache (256 MiB on MI350X / MI355X), so the
# combine reads them back from it rather than from HBM.
_ROUTE_OUT_CHUNK_BYTES = 256 << 20


# ---------------------------------------------------------------------------
# Layouts and device helpers
# ---------------------------------------------------------------------------


@gluon.constexpr_function
def _mfma_layouts(warps_m, warps_n, block_m, block_n):
    """MFMA 16x16x128 layouts for one 128-K step of a ``[BM, BN]`` tile."""
    mfma = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 128],
        transposed=True,
        warps_per_cta=[warps_m, warps_n],
    )
    dot_a = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=16)
    dot_b = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=16)
    a_scale = gl.amd.cdna4.get_mfma_scale_layout(dot_a, [block_m, 4])
    b_scale = gl.amd.cdna4.get_mfma_scale_layout(dot_b, [block_n, 4])
    return mfma, dot_a, dot_b, a_scale, b_scale


@gluon.jit
def _store_mxfp4_tile(
    packed,
    scale,
    q_ptr,
    s_ptr,
    row_start,
    col_start,
    num_rows,
    stride_q,
    stride_s,
    QUAD_MAJOR: gl.constexpr,
):
    """Store packed E2M1 values and their E8M0 scales for one tile.

    With ``QUAD_MAJOR`` a row's scales are stored as ``[4, groups / 4]``: the
    scales one MFMA lane quad reads over consecutive 128-K steps are
    contiguous, so a lane fetches four steps with one 32-bit load.
    """
    BM: gl.constexpr = packed.shape[0]
    BN_PK: gl.constexpr = packed.shape[1]
    q_layout: gl.constexpr = packed.type.layout
    s_layout: gl.constexpr = scale.type.layout
    q_rows = row_start + gl.arange(0, BM, gl.SliceLayout(1, q_layout))
    q_cols = col_start // 2 + gl.arange(0, BN_PK, gl.SliceLayout(0, q_layout))
    gl.store(
        q_ptr + q_rows[:, None].to(gl.int64) * stride_q + q_cols[None, :],
        packed,
        mask=q_rows[:, None] < num_rows,
    )
    s_rows = row_start + gl.arange(0, BM, gl.SliceLayout(1, s_layout))
    s_cols = col_start // _MXFP4_BLOCK + gl.arange(
        0, BN_PK // 16, gl.SliceLayout(0, s_layout)
    )
    if QUAD_MAJOR:
        s_cols = (s_cols % 4) * (stride_s // 4) + s_cols // 4
    gl.store(
        s_ptr + s_rows[:, None].to(gl.int64) * stride_s + s_cols[None, :],
        scale,
        mask=s_rows[:, None] < num_rows,
    )


@gluon.jit
def _xcd_local_pid(
    num_valid,
    shared_rows,
    BLOCK_M: gl.constexpr,
    NUM_N: gl.constexpr,
    NUM_XCDS: gl.constexpr,
):
    """Renumber programs so consecutive ids run on one XCD (and its L2).

    Workgroups are dispatched round-robin over the XCDs; renumbering keeps
    the programs that share a route block's activations and an expert's
    weights on the same L2. Only the programs of the ``num_valid`` sorted
    rows are renumbered: the grid covers the worst-case padding, and
    grouping over the whole grid would leave the trailing XCDs the empty
    blocks while the leading ones run every expert. The shared expert's
    ``shared_rows`` lead and keep the dispatch order: they all read one
    expert, and grouping them would put every token's shared work on a
    single XCD. Programs past the valid ones keep ids past them.
    """
    pid = gl.program_id(0)
    if NUM_XCDS == 1:
        return pid
    first = shared_rows // BLOCK_M * NUM_N
    num_pids = num_valid // BLOCK_M * NUM_N - first
    # The grouped programs keep a fixed offset from the XCD they run on, so
    # each contiguous range still lands on one XCD.
    rel = gl.maximum(pid - first, 0)
    per_xcd = num_pids // NUM_XCDS
    xcd = rel % NUM_XCDS
    # The first ``num_pids % NUM_XCDS`` XCDs run one extra program.
    extra = num_pids - per_xcd * NUM_XCDS
    grouped = first + xcd * per_xcd + gl.minimum(xcd, extra) + rel // NUM_XCDS
    return gl.where((pid < first) | (rel >= num_pids), pid, grouped)


@gluon.jit
def _route_block(
    num_valid_ids_ptr,
    M,
    BLOCK_M: gl.constexpr,
    HAS_SHARED: gl.constexpr,
):
    """``(shared_rows, num_valid)`` of the row layout the stages share.

    With ``HAS_SHARED`` the shared expert's rows lead the sorted order
    without being sorted: rows ``[0, shared_rows)`` are the tokens in order
    (slot ``TOP_K``), padded to whole ``BLOCK_M`` blocks, and the sorted
    routed rows follow. ``num_valid`` counts both.
    """
    shared_rows = 0
    if HAS_SHARED:
        shared_rows = gl.cdiv(M, BLOCK_M) * BLOCK_M
    return shared_rows, gl.load(num_valid_ids_ptr) + shared_rows


@gluon.jit
def _block_expert(
    sorted_expert_ids_ptr,
    block,
    shared_rows,
    E: gl.constexpr,
    BLOCK_M: gl.constexpr,
    HAS_SHARED: gl.constexpr,
):
    """Local expert of ``BLOCK_M``-row block ``block``; ``E`` is the shared
    expert."""
    if HAS_SHARED:
        shared_blocks = shared_rows // BLOCK_M
        expert = gl.load(sorted_expert_ids_ptr + gl.maximum(block - shared_blocks, 0))
        return gl.where(block < shared_blocks, E, expert)
    else:
        return gl.load(sorted_expert_ids_ptr + block)


@gluon.jit
def _block_route_ids(
    sorted_ids_ptr,
    rows,
    shared_rows,
    M,
    TOP_K: gl.constexpr,
    HAS_SHARED: gl.constexpr,
    BUFFER_LOAD: gl.constexpr,
):
    """Route ids ``(slot << 24) | token`` of absolute rows ``rows``.

    A shared row is its token's shared route; rows past the tokens carry
    the padding id ``(TOP_K << 24) | M`` like the sort's padding. With
    ``BUFFER_LOAD`` masked lanes fetch nothing without branching around the
    load: in a loop the branches serialize the prefetch; a one-shot load is
    faster as a plain load.
    """
    if HAS_SHARED:
        shared = rows < shared_rows
        if BUFFER_LOAD:
            routed = gl.amd.cdna4.buffer_load(
                sorted_ids_ptr, gl.maximum(rows - shared_rows, 0), mask=~shared, other=0
            )
        else:
            routed = gl.load(
                sorted_ids_ptr + gl.maximum(rows - shared_rows, 0),
                mask=~shared,
                other=0,
            )
        return gl.where(shared, (TOP_K << 24) | gl.minimum(rows, M), routed)
    elif BUFFER_LOAD:
        return gl.amd.cdna4.buffer_load(sorted_ids_ptr, rows)
    else:
        return gl.load(sorted_ids_ptr + rows)


@gluon.jit
def _route_row(ids, M, TOP_K: gl.constexpr, HAS_SHARED: gl.constexpr):
    """Per-route output row of route ids ``(slot << 24) | token``.

    Routed rows are in token order (``token * TOP_K + slot``); with
    ``HAS_SHARED`` one shared-expert row per token follows them
    (``M * TOP_K + token``). Padding ids map past both.
    """
    tok = ids & 0xFFFFFF
    slot = ids >> 24
    if HAS_SHARED:
        return gl.where(slot == TOP_K, M * TOP_K + tok, tok * TOP_K + slot)
    else:
        return tok * TOP_K + slot


@gluon.jit
def _sorted_route_rows(ids, rows, block_row, M, TOP_K: gl.constexpr):
    """Per-route output rows of route ids ``ids`` at offsets ``rows`` from
    the first row of a sorted block whose first compact row is
    ``block_row``: routed rows take the compact order of the chunked sort
    (``gluon_mxfp4_a4w4_moe_apply_sort_gfx950``), shared-expert rows
    (slot ``TOP_K``) row ``M * TOP_K + token`` as in ``_route_row``. Padding
    rows are never stored."""
    tok = ids & 0xFFFFFF
    return gl.where((ids >> 24) == TOP_K, M * TOP_K + tok, block_row + rows)


@gluon.jit
def _decode_group(
    groups_ptr,
    num_groups_ptr,
    pid_m,
    M,
    E: gl.constexpr,
    HAS_SHARED: gl.constexpr,
):
    """``(first row, route count, expert, live)`` of decode-stage group
    ``pid_m``.

    The rows are absolute (the shared expert's rows lead). With
    ``HAS_SHARED`` the first ``cdiv(M, _SHARED_GROUP_ROUTES)`` groups are the
    shared expert's (``E``), ``_SHARED_GROUP_ROUTES`` tokens each; the
    grouping's groups follow. Programs past the device-side group count are
    not ``live``. The descriptor is loaded together with the group count, so
    the loads share one round trip.
    """
    if HAS_SHARED:
        SG: gl.constexpr = _SHARED_GROUP_ROUTES
        shared_groups = gl.cdiv(M, SG)
        g = gl.maximum(pid_m - shared_groups, 0)
        row0 = gl.load(groups_ptr + g * 4) + gl.cdiv(M, _DECODE_TILE) * _DECODE_TILE
        count = gl.load(groups_ptr + g * 4 + 1)
        expert = gl.load(groups_ptr + g * 4 + 2)
        num_groups = gl.load(num_groups_ptr)
        shared = pid_m < shared_groups
        row0 = gl.where(shared, pid_m * SG, row0)
        count = gl.where(shared, gl.minimum(M - pid_m * SG, SG), count)
        expert = gl.where(shared, E, expert)
        return row0, count, expert, shared | (pid_m - shared_groups < num_groups)
    else:
        row0 = gl.load(groups_ptr + pid_m * 4)
        count = gl.load(groups_ptr + pid_m * 4 + 1)
        expert = gl.load(groups_ptr + pid_m * 4 + 2)
        return row0, count, expert, pid_m < gl.load(num_groups_ptr)


# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------


@gluon.jit
def _lds_address(descriptor):
    # asm: an empty template (no instruction), the type bridge of
    # kimi_k3/moe_tail/_stages/lds.py. Gluon has no op that exposes a
    # shared-memory allocation's LDS address. Keep the allocation as an
    # operand at every use, which keeps it alive.
    return gl.inline_asm("", "=s,0", (descriptor,), gl.int32, is_pure=False)


@gluon.jit
def _lds_increment(descriptor, index):
    """Add 1 to int32 LDS element ``index`` in every lane; return the old
    values. Lanes of one address get distinct, consecutive old values."""
    # asm: ds_add_rtn_u32. Gluon has no shared-memory atomics.
    return gl.inline_asm_elementwise(
        "ds_add_rtn_u32 $0, $1, $2\ns_waitcnt lgkmcnt(0)",
        "=v,v,v",
        [_lds_address(descriptor) + index * 4, gl.full_like(index, 1)],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _group_routes_one_program(
    topk_ids_ptr,
    sorted_ids_ptr,
    panel_experts_ptr,
    num_valid_ids_ptr,
    groups_ptr,
    num_groups_ptr,
    M,
    E: gl.constexpr,
    TOP_K: gl.constexpr,
    PANEL: gl.constexpr,
    NUM_CHUNKS: gl.constexpr,
    EXPERT_PAD: gl.constexpr,
    BLOCK_VIEW: gl.constexpr,
):
    """Group up to ``NUM_CHUNKS * 64 * num_warps`` routes by expert.

    Each routed expert's routes get ``ceil(count / PANEL) * PANEL``
    consecutive rows of ``sorted_ids`` (``(slot << 24) | token``) and form
    one group for the decode stages (``PANEL`` 16): ``groups[g] = (first
    row, route count, expert, 0)``; ``num_groups[0]`` holds the group count.
    With ``BLOCK_VIEW`` the rows are also the ``PANEL``-row block sort of
    ``gluon_moe_sorting``, which the block stage-1 kernel reads: rows past
    each count hold the padding id ``(TOP_K << 24) | M``,
    ``panel_experts[p]`` is the expert of rows ``[PANEL p, PANEL (p + 1))``
    and ``num_valid_ids[0]`` the row count. Without it those rows and
    outputs are left unwritten: the register-resident decode stages read only
    the groups and each group's ``count`` rows, and the view's stores
    lengthen this program, which the stages wait for.

    Each route takes its rank among its expert's routes from an LDS atomic
    increment of the expert's counter; the final counts then give each
    expert's first row. LDS atomics stay cheap when a popular expert's
    routes collide (global atomics on per-expert cursors serialized them
    for microseconds). The order within an expert depends on the atomics'
    arrival, but every route row is computed on its own and the combine
    sums in top-k slot order, so the results do not.
    """
    W: gl.constexpr = gl.num_warps()
    CHUNK: gl.constexpr = 64 * W
    T: gl.constexpr = _DECODE_TILE
    gl.static_assert(PANEL % T == 0)
    layout: gl.constexpr = gl.BlockedLayout([1], [64], [W], [0])
    num_routes = M * TOP_K
    # Counters per expert, then 64 spare slots that invalid routes bump
    # (allocations are powers of two).
    lds = gl.allocate_shared_memory(
        gl.int32, [2 * EXPERT_PAD], gl.SwizzledSharedLayout(1, 1, 1, [0])
    )
    expert = gl.arange(0, EXPERT_PAD, layout=layout)
    every = (expert >= 0).to(gl.int32)
    shared_store_i32_masked(_lds_address(lds), expert, expert * 0, every)
    shared_store_i32_masked(
        _lds_address(lds),
        EXPERT_PAD + expert % 64,
        expert * 0,
        (expert < 64).to(gl.int32),
    )
    # Issue every chunk's ID loads before the opaque LDS calls, which later
    # loads could not move above. ".cv": a fused router's other programs may
    # have written the IDs in this launch (through to memory, possibly from
    # another XCD).
    lane = gl.arange(0, CHUNK, layout=layout)
    loaded = ()
    for j in gl.static_range(NUM_CHUNKS):
        route = j * CHUNK + lane
        loaded += (
            gl.amd.cdna4.buffer_load(
                topk_ids_ptr, route, mask=route < num_routes, other=E, cache=".cv"
            ).to(gl.int32),
        )
    gl.barrier()
    slots = ()
    ranks = ()
    for j in gl.static_range(NUM_CHUNKS):
        expert_id = loaded[j]
        valid = (j * CHUNK + lane < num_routes) & (expert_id >= 0) & (expert_id < E)
        # Invalid lanes (mostly the padding of the power-of-two route block)
        # spread over the spare slots: on one address their atomics would
        # serialize, thousands of them at a few hundred tokens.
        slot = gl.where(valid, expert_id, EXPERT_PAD + lane % 64)
        slots += (slot,)
        ranks += (gl.where(valid, _lds_increment(lds, slot), -1),)
    gl.barrier()

    count = shared_load_i32_masked(_lds_address(lds), expert, every)
    count = gl.where(expert < E, count, 0)
    rows = (count + PANEL - 1) // PANEL * PANEL
    row_start = gl.cumsum(rows, 0) - rows
    gl.barrier()
    shared_store_i32_masked(_lds_address(lds), expert, row_start, every)

    # Experts with more than one 16-route tile run longest: number them
    # first, so they start first and do not trail the stage launches.
    multi = (count > T).to(gl.int32)
    single = (count > 0).to(gl.int32) - multi
    group = gl.where(
        count > T,
        gl.cumsum(multi, 0) - multi,
        gl.sum(multi, 0) + gl.cumsum(single, 0) - single,
    )
    gl.store(num_groups_ptr, gl.sum(multi + single, 0))
    desc = groups_ptr + group * 4
    gl.store(desc, row_start, mask=count > 0)
    gl.store(desc + 1, count, mask=count > 0)
    gl.store(desc + 2, expert, mask=count > 0)
    if BLOCK_VIEW:
        # The block sort's view of the same rows: panel experts, padding ids
        # and the row count.
        gl.store(num_valid_ids_ptr, gl.sum(rows, 0))
        for j in range(0, gl.max(rows, 0) // PANEL):
            gl.store(
                panel_experts_ptr + row_start // PANEL + j,
                expert,
                mask=j * PANEL < rows,
            )
        for j in gl.static_range(PANEL - 1):
            gl.store(
                sorted_ids_ptr + row_start + count + j,
                gl.full_like(count, (TOP_K << 24)) | M,
                mask=count + j < rows,
            )
    gl.barrier()
    for j in gl.static_range(NUM_CHUNKS):
        route = j * CHUNK + lane
        rank = ranks[j]
        row = rank + shared_load_i32_masked(
            _lds_address(lds), slots[j], (rank >= 0).to(gl.int32)
        )
        gl.store(
            sorted_ids_ptr + row,
            ((route % TOP_K) << 24) | (route // TOP_K),
            mask=rank >= 0,
        )


@gluon.jit
def _quantize_rows_program(
    x_ptr,
    xq_ptr,
    xs_ptr,
    pid,
    M,
    stride_xm,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_K: gl.constexpr,
):
    """Quantize tile ``pid`` (``BLOCK_M`` rows x ``BLOCK_K`` columns) of ``x``.

    Packed E2M1 rows ``[M, K / 2]`` and quad-major E8M0 scales, the layout
    stage 1 reads. Returns the tile's row and column indices.
    """
    pid_m = pid // (K // BLOCK_K)
    pid_k = pid % (K // BLOCK_K)
    layout: gl.constexpr = scaled_downcast_layout(BLOCK_M, BLOCK_K, gl.num_warps())
    rows = pid_m * BLOCK_M + gl.arange(0, BLOCK_M, gl.SliceLayout(1, layout))
    cols = pid_k * BLOCK_K + gl.arange(0, BLOCK_K, gl.SliceLayout(0, layout))
    vals = gl.load(
        x_ptr + rows[:, None].to(gl.int64) * stride_xm + cols[None, :],
        mask=rows[:, None] < M,
        other=0.0,
    ).to(gl.float32)
    packed, scale = _mxfp4_quantize_tile_impl(vals)
    _store_mxfp4_tile(
        packed,
        scale,
        xq_ptr,
        xs_ptr,
        pid_m * BLOCK_M,
        pid_k * BLOCK_K,
        M,
        K // 2,
        K // _MXFP4_BLOCK,
        True,
    )
    return rows, cols


@gluon.jit
def _count_chunk_routes_program(
    topk_ids_ptr,
    chunk_counts_ptr,
    chunk,
    chunk_routes,
    num_routes,
    E: gl.constexpr,
    EXPERT_PAD: gl.constexpr,
):
    """Count the routes of chunk ``chunk`` (routes ``[chunk * chunk_routes,
    (chunk + 1) * chunk_routes)``) per expert into row ``chunk`` of
    ``chunk_counts`` (``[_SORT_CHUNKS, E]``); ids outside ``[0, E)`` are not
    counted."""
    W: gl.constexpr = gl.num_warps()
    layout: gl.constexpr = gl.BlockedLayout([1], [64], [W], [0])
    lane = gl.arange(0, 64 * W, layout=layout)
    first = chunk * chunk_routes
    end = gl.minimum(first + chunk_routes, num_routes)
    counts = gl.zeros([EXPERT_PAD], gl.int32, layout=layout)
    for start in range(first, end, 64 * W):
        route = start + lane
        expert = gl.load(topk_ids_ptr + route, mask=route < end, other=-1).to(gl.int32)
        valid = (route < end) & (expert >= 0) & (expert < E)
        counts += gl.histogram(
            gl.where(valid, expert, 0), EXPERT_PAD, mask=valid, layout=layout
        ).to(gl.int32)
    expert = gl.arange(0, EXPERT_PAD, layout=layout)
    gl.store(chunk_counts_ptr + chunk * E + expert, counts, mask=expert < E)


def _sort_launch_metadata(grid, kernel, args):
    routes = args["num_routes"]
    # Top-k ids in, one sorted row per route out, plus the chunk counts
    # every program reads.
    return {
        "name": kernel.name,
        "bytes": routes * 8 + grid[0] * _SORT_CHUNKS.value * args["E"] * 4,
    }


@gluon.jit(
    launch_metadata=_sort_launch_metadata,
    do_not_specialize=("M", "num_routes", "chunk_routes"),
)
def gluon_mxfp4_a4w4_moe_apply_sort_gfx950(
    topk_ids_ptr,
    chunk_counts_ptr,
    sorted_ids_ptr,
    sorted_expert_ids_ptr,
    num_valid_ids_ptr,
    route_rows_ptr,
    block_rows_ptr,
    M,
    num_routes,
    chunk_routes,
    E: gl.constexpr,
    TOP_K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    EXPERT_PAD: gl.constexpr,
):
    """Sort the routes into ``BLOCK_M``-row expert blocks, a program a chunk.

    Writes the block stages' sorted layout from the per-chunk expert
    counts of the quantization launch (``_count_chunk_routes_program``):
    each expert's routes take ``ceil(count / BLOCK_M) * BLOCK_M``
    consecutive rows of ``sorted_ids`` (``(slot << 24) | token``, padding
    rows ``(TOP_K << 24) | M``), ``sorted_expert_ids[b]`` is the expert of
    block ``b`` and ``num_valid_ids[0]`` the row count. Every program reads
    all chunk counts to find where each expert's rows start and where its
    own chunk's routes of that expert go, after the earlier chunks'; it then
    places its routes, ranked by LDS atomics, and writes the block experts
    and padding of the experts ``e`` with ``e % _SORT_CHUNKS`` equal to its
    chunk. Routes of one expert keep chunk order; within a chunk their order
    depends on the atomics' arrival, but every route row is computed on its
    own and the combine sums in top-k slot order, so the results do not.

    The routes' compact order (the sorted order without padding rows) also
    numbers the rows of the sorted per-route outputs (``_sorted_route_rows``):
    ``route_rows[token * TOP_K + slot]`` is a route's compact row (-1 for
    ids outside ``[0, E)``) and ``block_rows[b]`` that of block ``b``'s
    first row; a block's routes take consecutive compact rows.
    """
    W: gl.constexpr = gl.num_warps()
    C: gl.constexpr = _SORT_CHUNKS
    TILE: gl.constexpr = 64
    OWN: gl.constexpr = _next_power_of_2((E + C - 1) // C)
    chunk = gl.program_id(0)
    # LDS (a power-of-two allocation): [0, EXPERT_PAD) this chunk's next
    # row per expert, then 64 spare counters invalid routes bump; [2, 3) *
    # EXPERT_PAD the experts' first rows; [3, 4) * EXPERT_PAD their route
    # counts; [4, 5) * EXPERT_PAD their first compact row minus their first
    # row.
    lds = gl.allocate_shared_memory(
        gl.int32, [8 * EXPERT_PAD], gl.SwizzledSharedLayout(1, 1, 1, [0])
    )
    tile_l: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [W, 1], [1, 0])
    vec_l: gl.constexpr = gl.BlockedLayout([1], [64], [W], [0])
    q = gl.arange(0, C, gl.SliceLayout(1, tile_l))
    row_start = 0
    compact_start = 0
    # Every count tile's loads go out before the first is reduced.
    tiles = ()
    for t in gl.static_range((E + TILE - 1) // TILE):
        te = t * TILE + gl.arange(0, TILE, gl.SliceLayout(0, tile_l))
        tiles += (
            gl.load(
                chunk_counts_ptr + q[:, None] * E + te[None, :],
                mask=(te < E)[None, :],
                other=0,
            ),
        )
    for t in gl.static_range((E + TILE - 1) // TILE):
        counts = tiles[t]
        # Scans need a plain blocked layout.
        e = t * TILE + gl.arange(0, TILE, vec_l)
        total = gl.convert_layout(gl.sum(counts, 0), vec_l)
        before = gl.convert_layout(
            gl.sum(gl.where((q < chunk)[:, None], counts, 0), 0), vec_l
        )
        rows = (total + BLOCK_M - 1) // BLOCK_M * BLOCK_M
        start = row_start + gl.cumsum(rows, 0) - rows
        row_start += gl.sum(rows, 0)
        compact = compact_start + gl.cumsum(total, 0) - total
        compact_start += gl.sum(total, 0)
        live = (e < E).to(gl.int32)
        shared_store_i32_masked(_lds_address(lds), e, start + before, live)
        shared_store_i32_masked(_lds_address(lds), 2 * EXPERT_PAD + e, start, live)
        shared_store_i32_masked(_lds_address(lds), 3 * EXPERT_PAD + e, total, live)
        shared_store_i32_masked(
            _lds_address(lds), 4 * EXPERT_PAD + e, compact - start, live
        )
    if chunk == 0:
        gl.store(num_valid_ids_ptr, row_start)
    layout: gl.constexpr = gl.BlockedLayout([1], [64], [W], [0])
    lane = gl.arange(0, 64 * W, layout=layout)
    shared_store_i32_masked(
        _lds_address(lds),
        EXPERT_PAD + lane % 64,
        lane * 0,
        (lane < 64).to(gl.int32),
    )
    gl.barrier()

    # This program's experts chunk + k * C: their padding rows and block
    # experts.
    k = gl.arange(0, OWN, gl.SliceLayout(1, tile_l))
    e_own = chunk + k * C
    own = e_own < E
    first_row = shared_load_i32_masked(
        _lds_address(lds), 2 * EXPERT_PAD + e_own, own.to(gl.int32)
    )
    count = shared_load_i32_masked(
        _lds_address(lds), 3 * EXPERT_PAD + e_own, own.to(gl.int32)
    )
    to_compact = shared_load_i32_masked(
        _lds_address(lds), 4 * EXPERT_PAD + e_own, own.to(gl.int32)
    )
    rows = (count + BLOCK_M - 1) // BLOCK_M * BLOCK_M
    j = gl.arange(0, BLOCK_M, gl.SliceLayout(0, tile_l))
    gl.store(
        sorted_ids_ptr + (first_row + count)[:, None] + j[None, :],
        gl.full([OWN, BLOCK_M], (TOP_K << 24), gl.int32, tile_l) | M,
        mask=own[:, None] & (count[:, None] + j[None, :] < rows[:, None]),
    )
    blocks = rows // BLOCK_M
    b = gl.arange(0, 64, gl.SliceLayout(0, tile_l))
    for b0 in range(0, gl.max(blocks, 0), 64):
        block = (first_row // BLOCK_M)[:, None] + b0 + b[None, :]
        in_expert = own[:, None] & (b0 + b[None, :] < blocks[:, None])
        gl.store(
            sorted_expert_ids_ptr + block,
            gl.zeros([OWN, 64], gl.int32, tile_l) + e_own[:, None],
            mask=in_expert,
        )
        gl.store(
            block_rows_ptr + block,
            block * BLOCK_M + to_compact[:, None],
            mask=in_expert,
        )

    first = chunk * chunk_routes
    end = gl.minimum(first + chunk_routes, num_routes)
    # Each step's IDs load one step ahead, before the step's LDS atomics.
    expert_next = gl.load(
        topk_ids_ptr + first + lane, mask=first + lane < end, other=-1
    ).to(gl.int32)
    for base in range(first, end, 64 * W):
        route = base + lane
        expert = expert_next
        expert_next = gl.load(
            topk_ids_ptr + route + 64 * W, mask=route + 64 * W < end, other=-1
        ).to(gl.int32)
        valid = (route < end) & (expert >= 0) & (expert < E)
        # Invalid lanes spread over the spare counters: on one address their
        # atomics would serialize.
        slot = gl.where(valid, expert, EXPERT_PAD + lane % 64)
        row = _lds_increment(lds, slot)
        gl.store(
            sorted_ids_ptr + row,
            ((route % TOP_K) << 24) | (route // TOP_K),
            mask=valid,
        )
        delta = shared_load_i32_masked(
            _lds_address(lds), 4 * EXPERT_PAD + slot, valid.to(gl.int32)
        )
        gl.store(
            route_rows_ptr + route,
            gl.where(valid, row + delta, -1),
            mask=route < end,
        )


def _prep_launch_metadata(grid, kernel, args):
    m = args["M"]
    k = args["K"]
    # BF16 rows in, E2M1 rows and scales out; grouping reads the top-k IDs
    # and writes one sorted row per route, chunk counting only reads them.
    routes = m * args["TOP_K"]
    route_bytes = routes * 8 if args["GROUP_ROUTES"] else 0
    route_bytes += routes * 4 if args["SORT_CHUNKS"] else 0
    return {
        "name": kernel.name,
        "bytes": m * k * 2 + m * (k // 2 + k // 32) + route_bytes,
    }


@gluon.jit(
    launch_metadata=_prep_launch_metadata, do_not_specialize=("M", "chunk_routes")
)
def gluon_mxfp4_a4w4_moe_apply_prep_gfx950(
    x_ptr,
    xq_ptr,
    xs_ptr,
    topk_ids_ptr,
    sorted_ids_ptr,
    panel_experts_ptr,
    num_valid_ids_ptr,
    groups_ptr,
    num_groups_ptr,
    route_out_ptr,
    chunk_counts_ptr,
    M,
    stride_xm,
    chunk_routes,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_K: gl.constexpr,
    GROUP_ROUTES: gl.constexpr,
    SORT_CHUNKS: gl.constexpr,
    ZERO_DROPPED: gl.constexpr,
    E: gl.constexpr,
    TOP_K: gl.constexpr,
    PANEL: gl.constexpr,
    ROUTE_BLOCK: gl.constexpr,
    EXPERT_PAD: gl.constexpr,
    BLOCK_VIEW: gl.constexpr,
):
    """Quantize BF16 rows ``[M, K]`` to packed E2M1 and quad-major scales.

    With ``ZERO_DROPPED`` also zero the per-route output rows (``route_out``,
    whose row ``token * TOP_K + slot`` holds that route, ``K`` wide) of
    routes to experts outside ``[0, E)``, so every routed row of a deferred
    output is defined. With ``GROUP_ROUTES`` the last program instead groups
    the routes by expert into ``PANEL``-row panels
    (``_group_routes_one_program``, with its block-sort view when
    ``BLOCK_VIEW``), saving the stages a sorting launch. With
    ``SORT_CHUNKS`` (larger route sets) the first ``SORT_CHUNKS`` programs
    count chunks of ``chunk_routes`` routes per expert
    (``_count_chunk_routes_program``) for
    ``gluon_mxfp4_a4w4_moe_apply_sort_gfx950``.
    """
    gl.static_assert(not (GROUP_ROUTES and SORT_CHUNKS > 0))
    pid = gl.program_id(0)
    if SORT_CHUNKS > 0:
        if pid < SORT_CHUNKS:
            _count_chunk_routes_program(
                topk_ids_ptr,
                chunk_counts_ptr,
                pid,
                chunk_routes,
                M * TOP_K,
                E,
                EXPERT_PAD,
            )
            return
        pid -= SORT_CHUNKS
    if GROUP_ROUTES:
        if pid == gl.num_programs(0) - 1:
            _group_routes_one_program(
                topk_ids_ptr,
                sorted_ids_ptr,
                panel_experts_ptr,
                num_valid_ids_ptr,
                groups_ptr,
                num_groups_ptr,
                M,
                E,
                TOP_K,
                PANEL,
                ROUTE_BLOCK // (64 * gl.num_warps()),
                EXPERT_PAD,
                BLOCK_VIEW,
            )
            return
    rows, cols = _quantize_rows_program(
        x_ptr, xq_ptr, xs_ptr, pid, M, stride_xm, K, BLOCK_M, BLOCK_K
    )
    if ZERO_DROPPED:
        # Routes to experts outside [0, E) are never computed; their rows
        # hold zeros instead.
        layout: gl.constexpr = scaled_downcast_layout(BLOCK_M, BLOCK_K, gl.num_warps())
        zeros = gl.zeros([BLOCK_M, BLOCK_K], route_out_ptr.dtype.element_ty, layout)
        for slot in gl.static_range(TOP_K):
            route = rows * TOP_K + slot
            expert = gl.load(topk_ids_ptr + route, mask=rows < M, other=0)
            dropped = (rows < M) & ((expert < 0) | (expert >= E))
            gl.store(
                route_out_ptr + route[:, None].to(gl.int64) * K + cols[None, :],
                zeros,
                mask=dropped[:, None],
            )


@gluon.jit
def _stage1_load_b_fragments(kt, w_expert, b_off, up_off, CACHE: gl.constexpr):
    """Load the W13 gate/up fragments of 256-wide K step ``kt``.

    ``up_off`` is the byte distance from a gate row's fragment to its up
    row's. ``CACHE`` is the weight loads' cache modifier: the decode stages
    read each expert's weights once and stream them non-temporally
    (``.cg``), which keeps them from evicting what L2 does reuse and reads
    them at about the rate of a plain read of the same fragments; the block
    stages re-read them for every block of the expert and keep the default
    policy, which lets L2 serve the re-reads.
    """
    g0 = gl.amd.cdna4.buffer_load(w_expert, b_off + kt * 2048, cache=CACHE)
    g1 = gl.amd.cdna4.buffer_load(w_expert, b_off + (kt * 2048 + 1024), cache=CACHE)
    u0 = gl.amd.cdna4.buffer_load(w_expert, b_off + (up_off + kt * 2048), cache=CACHE)
    u1 = gl.amd.cdna4.buffer_load(
        w_expert, b_off + (up_off + kt * 2048 + 1024), cache=CACHE
    )
    return g0, g1, u0, u1


@gluon.jit
def _stage1_load_b(kt, w_expert, ws_expert, b_off, bs_off, up_off, CACHE: gl.constexpr):
    """Load W13 gate/up fragments and scale words of 256-wide K step ``kt``
    (``_stage1_load_b_fragments``)."""
    g0, g1, u0, u1 = _stage1_load_b_fragments(kt, w_expert, b_off, up_off, CACHE)
    # One word holds this step's gate/up scales for both MFMA K steps.
    words = gl.amd.cdna4.buffer_load(ws_expert, bs_off + kt * 64)
    return g0, g1, u0, u1, words


@gluon.jit
def _stage1_issue_step(
    kt,
    xq_ptr,
    a_off,
    smem,
    xs_words,
    as_off,
    w_expert,
    ws_expert,
    b_off,
    bs_off,
    up_off,
    A_VIA_LDS: gl.constexpr,
    WEIGHT_CACHE: gl.constexpr,
):
    """Issue every load of 256-wide K step ``kt`` of the block stage 1.

    Returns ``(a, b, s)``: ``_stage1_issue_a``'s activations, the weight
    fragments and scale word of ``_stage1_load_b``, and a tuple holding the
    activation scale word of steps ``kt`` and ``kt + 1`` when ``kt`` is even
    (empty otherwise). The scale words are issued first: the compiler
    unpacks a scale word as soon as it arrives, and vmcnt retires in issue
    order, so waiting for the scale words then never waits for the
    fragments issued after them, which stay in flight under the current
    step's MFMAs. ``WEIGHT_CACHE`` is the cache modifier of the weight
    fragments and scale words (``_stage1_load_b_fragments``).
    """
    s = ()
    if kt % 2 == 0:
        s = (gl.amd.cdna4.buffer_load(xs_words, as_off + kt // 2),)
    words = gl.amd.cdna4.buffer_load(ws_expert, bs_off + kt * 64, cache=WEIGHT_CACHE)
    a = _stage1_issue_a(kt, xq_ptr, a_off, smem, A_VIA_LDS)
    g0, g1, u0, u1 = _stage1_load_b_fragments(kt, w_expert, b_off, up_off, WEIGHT_CACHE)
    return a, ((g0, g1, u0, u1, words),), s


@gluon.jit
def _stage1_issue_a(kt, xq_ptr, a_off, smem, A_VIA_LDS: gl.constexpr):
    """Start fetching the activations of 256-wide K step ``kt``.

    Via LDS this starts an async copy into ``smem`` and returns nothing;
    otherwise it returns both 128-K MFMA operands, loaded into registers.
    """
    if A_VIA_LDS:
        gl.amd.cdna4.async_copy.buffer_load_to_shared(smem, xq_ptr, a_off + kt * 128)
        gl.amd.cdna4.async_copy.commit_group()
        return ()
    else:
        a0 = gl.amd.cdna4.buffer_load(xq_ptr, a_off + kt * 128)
        a1 = gl.amd.cdna4.buffer_load(xq_ptr, a_off + (kt * 128 + 64))
        return ((a0, a1),)


@gluon.jit
def _stage1_step(gate, up, a0, a1, a_word, b, kt):
    """Accumulate one 256-wide K step (two scaled MFMAs each for gate, up)."""
    g0, g1, u0, u1, words = b
    shift = (kt % 2) * 16
    as0 = (a_word >> shift).to(gl.uint8)
    as1 = (a_word >> (shift + 8)).to(gl.uint8)
    gate = gl.amd.cdna4.mfma_scaled(
        a0, as0, "e2m1", g0, words.to(gl.uint8), "e2m1", gate
    )
    up = gl.amd.cdna4.mfma_scaled(
        a0, as0, "e2m1", u0, (words >> 8).to(gl.uint8), "e2m1", up
    )
    gate = gl.amd.cdna4.mfma_scaled(
        a1, as1, "e2m1", g1, (words >> 16).to(gl.uint8), "e2m1", gate
    )
    up = gl.amd.cdna4.mfma_scaled(
        a1, as1, "e2m1", u1, (words >> 24).to(gl.uint8), "e2m1", up
    )
    return gate, up


@gluon.jit
def _stage1_weights(
    w_ptr,
    ws_ptr,
    shared_w_ptr,
    shared_ws_ptr,
    expert,
    n0,
    E: gl.constexpr,
    H: gl.constexpr,
    I: gl.constexpr,
    BLOCK_N: gl.constexpr,
    dot_b: gl.constexpr,
    b_scale_l: gl.constexpr,
    HAS_SHARED: gl.constexpr,
):
    """``(w_expert, ws_expert, b_off, bs_off, up_off)`` of W13 columns
    ``[n0, n0 + BLOCK_N)`` of ``expert`` for ``_stage1_load_b``.

    Routed experts read the N16 bank, whose 16-row group ``2j`` holds gate
    rows ``[16j, 16j + 16)`` and ``2j + 1`` the matching up rows. With
    ``HAS_SHARED`` expert ``E`` is the shared expert: its weight is the dense
    gate/up projection's ``[2I, H/2]`` MFMA-tile weight
    (``preshuffle_mxfp4_weight``, the N16 row-group order with the up rows
    stacked below the gate rows), its scales an N16 single-expert bank.
    """
    H_PK: gl.constexpr = H // 2
    H_SC: gl.constexpr = H // _MXFP4_BLOCK
    NUM_K: gl.constexpr = H // 256
    w_expert = w_ptr + expert.to(gl.int64) * (2 * I * H_PK)
    ws_expert = ws_ptr.to(gl.pointer_type(gl.uint32)) + expert.to(gl.int64) * (
        2 * I * H_SC // 4
    )
    bn = n0 + gl.arange(0, BLOCK_N, gl.SliceLayout(0, dot_b))
    bk = gl.arange(0, 64, gl.SliceLayout(1, dot_b))
    b_off = _n16_weight_offset(
        bn[None, :] + (bn[None, :] // 16) * 16, bk[:, None], H_PK
    )
    up_off = expert * 0 + H_PK * 16
    if HAS_SHARED:
        if expert == E:
            w_expert = shared_w_ptr
            ws_expert = shared_ws_ptr.to(gl.pointer_type(gl.uint32))
            b_off = _n16_weight_offset(bn[None, :], bk[:, None], H_PK)
            up_off = expert * 0 + I * H_PK
    # N16 W13 scale words: [i16, K / 256, lane quad, n % 16] holding bytes
    # (gate, up) x (first, second MFMA K step).
    bsn = n0 + gl.arange(0, BLOCK_N, gl.SliceLayout(1, b_scale_l))
    bsq = gl.arange(0, 4, gl.SliceLayout(0, b_scale_l))
    bs_off = (bsn[:, None] // 16) * (NUM_K * 64) + bsq[None, :] * 16 + bsn[:, None] % 16
    return w_expert, ws_expert, b_off, bs_off, up_off


@gluon.jit
def _silu_and_mul(
    gate,
    up,
    expert,
    E: gl.constexpr,
    HAS_SHARED: gl.constexpr,
    SWIGLU_LIMIT: gl.constexpr,
):
    """``SiLU(gate) * up`` of FP32 accumulators, BF16-rounded.

    Routed experts round like the portable reference (gate, up, ``SiLU``
    and the product each to BF16); with ``HAS_SHARED`` the shared expert
    ``E`` rounds like the dense ``silu_and_mul`` after the dense GEMMs (gate
    and up to BF16, then one rounding of ``silu(gate) * up``). A positive
    ``SWIGLU_LIMIT`` first clamps the BF16-rounded projections of every
    expert, the shared one included: ``gate = min(gate, limit)`` and
    ``up = clamp(up, -limit, limit)``; 0 keeps the unclamped activation.
    """
    gate = gate.to(gl.bfloat16).to(gl.float32)
    up = up.to(gl.bfloat16).to(gl.float32)
    if SWIGLU_LIMIT > 0.0:
        gate = gl.minimum(gate, SWIGLU_LIMIT)
        up = gl.clamp(up, -SWIGLU_LIMIT, SWIGLU_LIMIT)
    silu = (gate / (1.0 + gl.exp(-gate))).to(gl.bfloat16).to(gl.float32)
    act = (silu * up).to(gl.bfloat16).to(gl.float32)
    if HAS_SHARED:
        if expert == E:
            act = (gate * (1.0 / (1.0 + gl.exp(-gate))) * up).to(gl.bfloat16)
            act = act.to(gl.float32)
    return act


def _stage1_launch_metadata(grid, kernel, args):
    shared = int(args["HAS_SHARED"])
    routes = args["M"] * (args["TOP_K"] + shared)
    h = args["H"]
    i = args["I"]
    experts = min(args["E"], args["M"] * args["TOP_K"]) + shared
    weight_bytes = experts * 2 * i * (h // 2 + h // 32)
    act_bytes = routes * (h // 2 + h // 32 + i // 2 + i // 32)
    return {
        "name": kernel.name,
        "flops": 2 * routes * h * 2 * i,
        "bytes": weight_bytes + act_bytes,
    }


@gluon.jit(launch_metadata=_stage1_launch_metadata, do_not_specialize=("M",))
def gluon_mxfp4_a4w4_moe_apply_stage1_gfx950(
    xq_ptr,
    xs_ptr,
    w_ptr,
    ws_ptr,
    shared_w_ptr,
    shared_ws_ptr,
    sorted_ids_ptr,
    sorted_expert_ids_ptr,
    num_valid_ids_ptr,
    out_q_ptr,
    out_s_ptr,
    chunks_ptr,
    num_chunks_ptr,
    M,
    E: gl.constexpr,
    TOP_K: gl.constexpr,
    H: gl.constexpr,
    I: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    WARPS_M: gl.constexpr,
    WARPS_N: gl.constexpr,
    A_VIA_LDS: gl.constexpr,
    PREFETCH: gl.constexpr,
    NUM_XCDS: gl.constexpr,
    HAS_SHARED: gl.constexpr,
    WEIGHT_CACHE: gl.constexpr,
    CHUNK_BLOCKS: gl.constexpr,
    NUM_SORT_BLOCKS: gl.constexpr,
    SWIGLU_LIMIT: gl.constexpr,
):
    """Gate/up GEMM + SiLU-and-mul + MXFP4 requant for one route block.

    A positive ``SWIGLU_LIMIT`` clamps the BF16-rounded projections before
    ``SiLU(gate) * up``: ``gate = min(gate, limit)`` and
    ``up = clamp(up, -limit, limit)`` (GLM-5.3-Flash: 10.0); 0 keeps the
    unclamped activation. The limit is fixed per model, so it is compiled in.

    Program ``(block, n)`` computes intermediate columns
    ``[n * BLOCK_N, (n + 1) * BLOCK_N)`` for the ``BLOCK_M`` sorted routes of
    one expert and writes them in sorted-route order. Waves stream their W13
    fragments straight into registers, ``PREFETCH`` 256-K steps ahead.
    ``A_VIA_LDS`` stages the gathered activations through an LDS ring (async
    copies) so the ``WARPS_N`` waves share them; otherwise each wave loads
    its activation fragments directly, which is cheaper for the few rows of
    a decode block. With ``HAS_SHARED`` expert ``E`` is the shared expert
    (see ``_stage1_weights`` and ``_silu_and_mul``). ``WEIGHT_CACHE`` is the
    weight loads' cache modifier (``_stage1_load_b_fragments``). With
    ``CHUNK_BLOCKS`` the launch's last program instead splits the blocks into
    the chunked stage 2's chunks (``_chunk_blocks_one_program``, at most
    ``NUM_SORT_BLOCKS`` blocks), saving it a launch.
    """
    # Quad-major activation scale words cover 512 K values.
    gl.static_assert(H % 512 == 0)
    gl.static_assert(I % BLOCK_N == 0)
    gl.static_assert(BLOCK_N % _MXFP4_BLOCK == 0)
    NUM_N: gl.constexpr = I // BLOCK_N
    H_PK: gl.constexpr = H // 2
    H_SC: gl.constexpr = H // _MXFP4_BLOCK
    NUM_K: gl.constexpr = H // 256

    if CHUNK_BLOCKS > 0:
        if gl.program_id(0) == gl.num_programs(0) - 1:
            _chunk_blocks_one_program(
                sorted_expert_ids_ptr,
                num_valid_ids_ptr,
                chunks_ptr,
                num_chunks_ptr,
                M,
                E,
                NUM_SORT_BLOCKS,
                BLOCK_M,
                CHUNK_BLOCKS,
                HAS_SHARED,
            )
            return
    shared_rows, num_valid = _route_block(num_valid_ids_ptr, M, BLOCK_M, HAS_SHARED)
    pid = _xcd_local_pid(num_valid, shared_rows, BLOCK_M, NUM_N, NUM_XCDS)
    pid_m = pid // NUM_N
    pid_n = pid % NUM_N
    if pid_m * BLOCK_M >= num_valid:
        return
    expert = _block_expert(
        sorted_expert_ids_ptr, pid_m, shared_rows, E, BLOCK_M, HAS_SHARED
    )
    row0 = pid_m * BLOCK_M

    layouts: gl.constexpr = _mfma_layouts(WARPS_M, WARPS_N, BLOCK_M, BLOCK_N)
    mfma: gl.constexpr = layouts[0]
    dot_a: gl.constexpr = layouts[1]
    dot_b: gl.constexpr = layouts[2]
    a_scale_l: gl.constexpr = layouts[3]
    b_scale_l: gl.constexpr = layouts[4]

    # Padding routes read token 0; their results are never stored.
    if A_VIA_LDS:
        # Each wave copies whole 128-byte rows, 8 rows per instruction.
        a_l: gl.constexpr = gl.BlockedLayout(
            [1, 16], [8, 8], [WARPS_M * WARPS_N, 1], [1, 0]
        )
        A_COLS: gl.constexpr = 128
        smem = gl.allocate_shared_memory(
            gl.uint8,
            [PREFETCH + 1, BLOCK_M, 128],
            gl.SwizzledSharedLayout(16, 1, 8, [1, 0]),
        )
    else:
        a_l: gl.constexpr = dot_a
        A_COLS: gl.constexpr = 64
        smem = 0
    tok_a = _block_route_ids(
        sorted_ids_ptr,
        row0 + gl.arange(0, BLOCK_M, gl.SliceLayout(1, a_l)),
        shared_rows,
        M,
        TOP_K,
        HAS_SHARED,
        False,
    )
    tok_a = (tok_a & 0xFFFFFF).to(gl.int32)
    a_off = (
        gl.where(tok_a < M, tok_a, 0)[:, None] * H_PK
        + gl.arange(0, A_COLS, gl.SliceLayout(0, a_l))[None, :]
    )
    # Quad-major activation scales: word (token, quad, j) holds the scales
    # of 128-K steps 4j .. 4j + 3, i.e. of 256-K steps 2j and 2j + 1.
    tok_s = _block_route_ids(
        sorted_ids_ptr,
        row0 + gl.arange(0, BLOCK_M, gl.SliceLayout(1, a_scale_l)),
        shared_rows,
        M,
        TOP_K,
        HAS_SHARED,
        False,
    )
    tok_s = (tok_s & 0xFFFFFF).to(gl.int32)
    xs_words = xs_ptr.to(gl.pointer_type(gl.uint32))
    as_off = gl.where(tok_s < M, tok_s, 0)[:, None] * (H_SC // 4) + gl.arange(
        0, 4, gl.SliceLayout(0, a_scale_l)
    )[None, :] * (H_SC // 16)

    w_expert, ws_expert, b_off, bs_off, up_off = _stage1_weights(
        w_ptr,
        ws_ptr,
        shared_w_ptr,
        shared_ws_ptr,
        expert,
        pid_n * BLOCK_N,
        E,
        H,
        I,
        BLOCK_N,
        dot_b,
        b_scale_l,
        HAS_SHARED,
    )

    gate = gl.zeros((BLOCK_M, BLOCK_N), gl.float32, mfma)
    up = gl.zeros((BLOCK_M, BLOCK_N), gl.float32, mfma)
    SLOTS: gl.constexpr = PREFETCH + 1
    bufs_a = ()
    bufs_b = ()
    bufs_s = ()
    for kt in gl.static_range(PREFETCH):
        slot = smem.index(kt) if A_VIA_LDS else smem
        a, b, s = _stage1_issue_step(
            kt,
            xq_ptr,
            a_off,
            slot,
            xs_words,
            as_off,
            w_expert,
            ws_expert,
            b_off,
            bs_off,
            up_off,
            A_VIA_LDS,
            WEIGHT_CACHE,
        )
        bufs_a += a
        bufs_b += b
        bufs_s += s
    for kt in gl.static_range(NUM_K):
        if kt + PREFETCH < NUM_K:
            slot = smem.index((kt + PREFETCH) % SLOTS) if A_VIA_LDS else smem
            a, b, s = _stage1_issue_step(
                kt + PREFETCH,
                xq_ptr,
                a_off,
                slot,
                xs_words,
                as_off,
                w_expert,
                ws_expert,
                b_off,
                bs_off,
                up_off,
                A_VIA_LDS,
                WEIGHT_CACHE,
            )
            bufs_a += a
            bufs_b += b
            bufs_s += s
        if A_VIA_LDS:
            # Copies issued after step kt's may stay outstanding.
            gl.amd.cdna4.async_copy.wait_group(min(PREFETCH, NUM_K - 1 - kt))
            stage = smem.index(kt % SLOTS)
            a0 = stage.slice(0, 64, 1).load(dot_a)
            a1 = stage.slice(64, 64, 1).load(dot_a)
        else:
            a0, a1 = bufs_a[0]
            bufs_a = bufs_a[1:]
        gate, up = _stage1_step(gate, up, a0, a1, bufs_s[0], bufs_b[0], kt)
        bufs_b = bufs_b[1:]
        if kt % 2 == 1:
            bufs_s = bufs_s[1:]

    act = _silu_and_mul(gate, up, expert, E, HAS_SHARED, SWIGLU_LIMIT)
    act = gl.convert_layout(
        act, scaled_downcast_layout(BLOCK_M, BLOCK_N, gl.num_warps())
    )
    packed, scale = _mxfp4_quantize_tile_impl(act)
    _store_mxfp4_tile(
        packed,
        scale,
        out_q_ptr,
        out_s_ptr,
        row0,
        pid_n * BLOCK_N,
        num_valid,
        I // 2,
        I // _MXFP4_BLOCK,
        BLOCK_M != _DECODE_TILE and I == _QUAD_SCALE_INTER,
    )


def _stage2_launch_metadata(grid, kernel, args):
    shared = int(args["HAS_SHARED"])
    routes = args["M"] * (args["TOP_K"] + shared)
    h = args["N_CHUNK"]
    i = args["I"]
    experts = min(args["E"], args["M"] * args["TOP_K"]) + shared
    weight_bytes = experts * h * (i // 2 + i // 32)
    act_bytes = routes * (i // 2 + i // 32 + 2 * h)
    return {
        "name": kernel.name,
        "flops": 2 * routes * h * i,
        "bytes": weight_bytes + act_bytes,
    }


@gluon.jit
def _stage2_weights(
    w_ptr,
    ws_ptr,
    shared_w_ptr,
    shared_ws_ptr,
    expert,
    E: gl.constexpr,
    H: gl.constexpr,
    I: gl.constexpr,
    HAS_SHARED: gl.constexpr,
):
    """W2 and its scale words of ``expert``. With ``HAS_SHARED`` expert ``E``
    is the shared expert: the dense down projection's ``[H, I/2]`` MFMA-tile
    weight (the N16 W2 order when ``I`` is a multiple of 128) and an N16
    single-expert scale bank."""
    I_PK: gl.constexpr = I // 2
    I_SC: gl.constexpr = I // _MXFP4_BLOCK
    # W2 scales pad K to whole 8-group cells.
    I_SC_PAD: gl.constexpr = (I_SC + 7) // 8 * 8
    w_expert = w_ptr + expert.to(gl.int64) * (H * I_PK)
    ws_words = (ws_ptr + expert.to(gl.int64) * (H * I_SC_PAD)).to(
        gl.pointer_type(gl.uint32)
    )
    if HAS_SHARED:
        if expert == E:
            w_expert = shared_w_ptr
            ws_words = shared_ws_ptr.to(gl.pointer_type(gl.uint32))
    return w_expert, ws_words


@gluon.jit
def _stage2_b_offsets(
    n0, I: gl.constexpr, BN_HALF: gl.constexpr, dot_b: gl.constexpr, b_scale_l
):
    """W2 fragment and scale-word offsets of output columns from ``n0``.

    Two accumulators split each 32-row group of W2: ``NI = 0`` takes rows
    n % 32 < 16, ``NI = 1`` the rest (at ``16 * I / 2`` bytes further). One
    N16 scale word holds both halves' scales for two 128-K steps, so every
    MFMA picks a constant byte; padded groups of the last 8-group cell hold
    unit scales.
    """
    I_PK: gl.constexpr = I // 2
    I_SC: gl.constexpr = I // _MXFP4_BLOCK
    I_SC_PAD: gl.constexpr = (I_SC + 7) // 8 * 8
    bk = gl.arange(0, 64, gl.SliceLayout(1, dot_b))
    bn = gl.arange(0, BN_HALF, gl.SliceLayout(0, dot_b))
    bn = n0 + bn // 16 * 32 + bn % 16
    b_off = _n16_weight_offset(bn[None, :], bk[:, None], I_PK)
    bsk = gl.arange(0, 4, gl.SliceLayout(0, b_scale_l))
    bsn = gl.arange(0, BN_HALF, gl.SliceLayout(1, b_scale_l))
    bsn = n0 + bsn // 16 * 32 + bsn % 16
    bs_off = _n32_scale_offset(bsn[:, None], bsk[None, :], I_SC_PAD) // 4
    return bk, b_off, bs_off


@gluon.jit
def _join_halves(acc0, acc1, BLOCK_M: gl.constexpr, BLOCK_N: gl.constexpr):
    """Interleave the two accumulators' 16-column groups back into row
    order."""
    BN_HALF: gl.constexpr = BLOCK_N // 2
    return (
        gl.join(
            acc0.reshape(BLOCK_M, BN_HALF // 16, 16),
            acc1.reshape(BLOCK_M, BN_HALF // 16, 16),
        )
        .permute(0, 1, 3, 2)
        .reshape(BLOCK_M, BLOCK_N)
    )


@gluon.jit
def _max_combine(a, b):
    return gl.maximum(a, b)


@gluon.jit
def _min_combine(a, b):
    return gl.minimum(a, b)


@gluon.jit
def _chunk_block_experts(
    sorted_expert_ids_ptr,
    blocks,
    mask,
    shared_blocks,
    E: gl.constexpr,
    HAS_SHARED: gl.constexpr,
):
    """Experts of route blocks ``blocks`` (-1 where ``mask`` is off); with
    ``HAS_SHARED`` the first ``shared_blocks`` are the shared expert ``E``'s."""
    if HAS_SHARED:
        shared = blocks < shared_blocks
        routed = gl.load(
            sorted_expert_ids_ptr + gl.maximum(blocks - shared_blocks, 0),
            mask=mask & ~shared,
            other=-1,
        )
        return gl.where(mask & shared, E, routed)
    else:
        return gl.load(sorted_expert_ids_ptr + blocks, mask=mask, other=-1)


@gluon.jit
def _chunk_blocks_one_program(
    sorted_expert_ids_ptr,
    num_valid_ids_ptr,
    chunks_ptr,
    num_chunks_ptr,
    M,
    E: gl.constexpr,
    NB: gl.constexpr,
    SORT_BLOCK: gl.constexpr,
    CHUNK_BLOCKS: gl.constexpr,
    HAS_SHARED: gl.constexpr,
):
    """Split the route blocks into chunks of at most ``CHUNK_BLOCKS``
    consecutive blocks of one expert, for the block-path down GEMM.

    The blocks are the stages' row layout (``_route_block``: with
    ``HAS_SHARED`` the shared expert ``E``'s blocks lead). ``chunks[c] =
    (first block, block count, expert, 0)`` and ``num_chunks[0]`` the chunk
    count. ``NB`` (a power of two) bounds the block count.
    """
    W: gl.constexpr = gl.num_warps()
    layout: gl.constexpr = gl.BlockedLayout([NB // (64 * W)], [64], [W], [0])
    b = gl.arange(0, NB, layout)
    shared_rows, num_valid = _route_block(num_valid_ids_ptr, M, SORT_BLOCK, HAS_SHARED)
    num_blocks = gl.cdiv(num_valid, SORT_BLOCK)
    shared_blocks = shared_rows // SORT_BLOCK
    valid = b < num_blocks
    e = _chunk_block_experts(
        sorted_expert_ids_ptr, b, valid, shared_blocks, E, HAS_SHARED
    )
    e_prev = _chunk_block_experts(
        sorted_expert_ids_ptr, b - 1, valid & (b > 0), shared_blocks, E, HAS_SHARED
    )
    e_next = _chunk_block_experts(
        sorted_expert_ids_ptr, b + 1, b + 1 < num_blocks, shared_blocks, E, HAS_SHARED
    )
    first = valid & ((b == 0) | (e != e_prev))
    last = valid & ((b + 1 >= num_blocks) | (e_next != e))
    # First block of each block's expert, and the end of the expert's run.
    seg_first = gl.associative_scan(gl.where(first, b, 0), 0, _max_combine)
    seg_end = gl.associative_scan(
        gl.where(last, b + 1, NB), 0, _min_combine, reverse=True
    )
    start = valid & ((b - seg_first) % CHUNK_BLOCKS == 0)
    starts = start.to(gl.int32)
    idx = gl.cumsum(starts, 0) - starts
    desc = chunks_ptr + idx * 4
    gl.store(desc, b, mask=start)
    gl.store(desc + 1, gl.minimum(seg_end - b, CHUNK_BLOCKS), mask=start)
    gl.store(desc + 2, e, mask=start)
    gl.store(num_chunks_ptr, gl.sum(starts, 0))


@gluon.jit
def _stage2_scale_words(is_ptr, offsets, I_SC: gl.constexpr):
    """Read four consecutive 128-K steps per word from quad-major scales.

    ``offsets`` addresses step zero of each lane in linear bytes. The
    corresponding word starts at the same row and lane quad. Both callers
    load whole tiles within the intermediate's padded rows.
    """
    gl.static_assert(I_SC % 16 == 0)
    words = is_ptr.to(gl.pointer_type(gl.uint32))
    row = offsets // I_SC
    quad = offsets % I_SC
    start = row * (I_SC // 4) + quad * (I_SC // 16)
    scales = ()
    for j in gl.static_range(I_SC // 16):
        scales += (gl.amd.cdna4.buffer_load(words, start + j),)
    return scales


@gluon.jit
def _stage2_load_chunk_tile(
    row0,
    iq_ptr,
    is_ptr,
    sorted_ids_ptr,
    shared_rows,
    M,
    TOP_K: gl.constexpr,
    I: gl.constexpr,
    BLOCK_N: gl.constexpr,
    WARPS_N: gl.constexpr,
    HAS_SHARED: gl.constexpr,
):
    """Issue one 16-row tile's intermediate loads (whole K) and route ids."""
    I_PK: gl.constexpr = I // 2
    I_SC: gl.constexpr = I // _MXFP4_BLOCK
    layouts: gl.constexpr = _mfma_layouts(1, WARPS_N, 16, BLOCK_N // 2)
    mfma: gl.constexpr = layouts[0]
    dot_a: gl.constexpr = layouts[1]
    a_scale_l: gl.constexpr = layouts[3]
    ak = gl.arange(0, 64, gl.SliceLayout(0, dot_a))
    am = gl.arange(0, 16, gl.SliceLayout(1, dot_a))
    a_off = (row0 + am)[:, None] * I_PK + ak[None, :]
    ask = gl.arange(0, 4, gl.SliceLayout(0, a_scale_l))
    asm = gl.arange(0, 16, gl.SliceLayout(1, a_scale_l))
    as_off = (row0 + asm)[:, None] * I_SC + ask[None, :]
    if I == _QUAD_SCALE_INTER:
        scale_words = _stage2_scale_words(is_ptr, as_off, I_SC)
    a_bufs = ()
    for kt in gl.static_range(gl.cdiv(I, 128)):
        a = gl.amd.cdna4.buffer_load(
            iq_ptr,
            a_off + kt * 64,
            mask=(ak + kt * 64 < I_PK)[None, :] & (am >= 0)[:, None],
            other=0,
        )
        if I == _QUAD_SCALE_INTER:
            a_s = (scale_words[kt // 4] >> (8 * (kt % 4))).to(gl.uint8)
        else:
            a_s = gl.amd.cdna4.buffer_load(
                is_ptr,
                as_off + kt * 4,
                mask=(ask + kt * 4 < I_SC)[None, :] & (asm >= 0)[:, None],
                other=127,
            )
        a_bufs += ((a, a_s),)
    cm = gl.arange(0, 16, gl.SliceLayout(1, mfma))
    ids = _block_route_ids(
        sorted_ids_ptr, row0 + cm, shared_rows, M, TOP_K, HAS_SHARED, True
    )
    return a_bufs, ids


@gluon.jit(launch_metadata=_stage2_launch_metadata, do_not_specialize=("M",))
def gluon_mxfp4_a4w4_moe_apply_stage2_gfx950(
    iq_ptr,
    is_ptr,
    w_ptr,
    ws_ptr,
    shared_w_ptr,
    shared_ws_ptr,
    sorted_ids_ptr,
    chunks_ptr,
    num_chunks_ptr,
    block_rows_ptr,
    route_out_ptr,
    M,
    n_start,
    E: gl.constexpr,
    TOP_K: gl.constexpr,
    H: gl.constexpr,
    I: gl.constexpr,
    N_CHUNK: gl.constexpr,
    BLOCK_N: gl.constexpr,
    WARPS_N: gl.constexpr,
    SORT_BLOCK: gl.constexpr,
    CHUNK_BLOCKS: gl.constexpr,
    NUM_XCDS: gl.constexpr,
    HAS_SHARED: gl.constexpr,
    SORTED_OUT: gl.constexpr,
    W2_CACHE: gl.constexpr,
):
    """Down GEMM for one chunk of an expert's route blocks
    (``_chunk_blocks_one_program``); writes BF16 per-route outputs.

    Program ``(chunk, n)`` loads the expert's W2 fragments of output columns
    ``n_start + [n * BLOCK_N, (n + 1) * BLOCK_N)`` over the whole K into
    registers once, then streams the chunk's routes through them 16 at a
    time. A one-tile-per-program down GEMM re-read W2 from L2 for every 32
    routes; holding it over a chunk cuts that traffic by the chunk height.
    Each output tile is redistributed so every route row leaves as
    contiguous 16-byte runs. Every route row is computed with the MFMAs and
    K order of the decode down GEMM, so the outputs match it bit for bit.
    The launch covers output columns ``[n_start, n_start + N_CHUNK)``;
    ``route_out_ptr`` rows hold those ``N_CHUNK`` columns, at the rows of
    ``_route_row``. With ``HAS_SHARED`` expert ``E`` is the shared expert
    (``_stage2_weights``), whose blocks lead.
    """
    gl.static_assert(H % N_CHUNK == 0)
    gl.static_assert(N_CHUNK % BLOCK_N == 0)
    gl.static_assert(I % 64 == 0)
    gl.static_assert(SORT_BLOCK % 16 == 0)
    NUM_N: gl.constexpr = N_CHUNK // BLOCK_N
    NUM_KI: gl.constexpr = (I + 127) // 128
    I_PK: gl.constexpr = I // 2
    TILES: gl.constexpr = SORT_BLOCK // 16

    # Chunk c runs on XCD c % NUM_XCDS with its N tiles in consecutive
    # slots there (they share its activations in L2). The grid covers the
    # worst-case chunk count; spreading chunks round-robin keeps the real
    # ones, a prefix, balanced over the XCDs.
    pid = gl.program_id(0)
    slot = pid // NUM_XCDS
    pid_c = (slot // NUM_N) * NUM_XCDS + pid % NUM_XCDS
    pid_n = slot % NUM_N
    b0 = gl.load(chunks_ptr + pid_c * 4)
    nblk = gl.load(chunks_ptr + pid_c * 4 + 1)
    expert = gl.load(chunks_ptr + pid_c * 4 + 2)
    if pid_c >= gl.load(num_chunks_ptr):
        return

    BN_HALF: gl.constexpr = BLOCK_N // 2
    layouts: gl.constexpr = _mfma_layouts(1, WARPS_N, 16, BN_HALF)
    mfma: gl.constexpr = layouts[0]
    dot_b: gl.constexpr = layouts[2]
    b_scale_l: gl.constexpr = layouts[4]

    # N16 W2: a K width that is not a multiple of 128 ends in a half chunk
    # whose upper lane quads are masked, so they fetch nothing and add zero.
    w_expert, ws_words = _stage2_weights(
        w_ptr, ws_ptr, shared_w_ptr, shared_ws_ptr, expert, E, H, I, HAS_SHARED
    )
    bk, b_off, bs_off = _stage2_b_offsets(
        n_start + pid_n * BLOCK_N, I, BN_HALF, dot_b, b_scale_l
    )
    w_bufs = ()
    for kt in gl.static_range(NUM_KI):
        b_mask = (bk + kt * 64 < I_PK)[:, None]
        b0w = gl.amd.cdna4.buffer_load(
            w_expert, b_off + kt * 1024, mask=b_mask, other=0, cache=W2_CACHE
        )
        b1w = gl.amd.cdna4.buffer_load(
            w_expert,
            b_off + (16 * I_PK + kt * 1024),
            mask=b_mask,
            other=0,
            cache=W2_CACHE,
        )
        if kt % 2 == 0:
            words = gl.amd.cdna4.buffer_load(ws_words, bs_off + kt // 2 * 64)
        w_bufs += ((b0w, b1w, words),)

    # Routes lead each expert's padded range, so the tiles with routes are
    # a prefix of the chunk: count the tiles whose first row is a route.
    shared_rows = 0
    if HAS_SHARED:
        shared_rows = gl.cdiv(M, SORT_BLOCK) * SORT_BLOCK
    tl_layout: gl.constexpr = gl.BlockedLayout([1], [64], [WARPS_N], [0])
    t = gl.arange(0, TILES * CHUNK_BLOCKS, tl_layout)
    t_rows = b0 * SORT_BLOCK + t * 16
    t_live = t < nblk * TILES
    if HAS_SHARED:
        t_shared = t_rows < shared_rows
        first_ids = gl.amd.cdna4.buffer_load(
            sorted_ids_ptr,
            gl.maximum(t_rows - shared_rows, 0),
            mask=t_live & ~t_shared,
            other=0xFFFFFF,
        )
        first_ids = gl.where(t_shared, gl.minimum(t_rows, M), first_ids)
    else:
        first_ids = gl.amd.cdna4.buffer_load(
            sorted_ids_ptr, t_rows, mask=t_live, other=0xFFFFFF
        )
    num_tiles = gl.sum((t_live & ((first_ids & 0xFFFFFF) < M)).to(gl.int32), 0)

    row0 = b0 * SORT_BLOCK
    # An expert's routes take consecutive compact rows over its blocks.
    chunk_row = 0
    if SORTED_OUT:
        chunk_row = gl.load(
            block_rows_ptr + gl.maximum(b0 - shared_rows // SORT_BLOCK, 0)
        )
    for tile in range(0, num_tiles):
        a_bufs, ids = _stage2_load_chunk_tile(
            row0 + tile * 16,
            iq_ptr,
            is_ptr,
            sorted_ids_ptr,
            shared_rows,
            M,
            TOP_K,
            I,
            BLOCK_N,
            WARPS_N,
            HAS_SHARED,
        )
        acc0 = gl.zeros((16, BN_HALF), gl.float32, mfma)
        acc1 = gl.zeros((16, BN_HALF), gl.float32, mfma)
        for kt in gl.static_range(NUM_KI):
            a, a_s = a_bufs[kt]
            bw0, bw1, words = w_bufs[kt]
            acc0 = gl.amd.cdna4.mfma_scaled(
                a, a_s, "e2m1", bw0, (words >> (kt % 2 * 16)).to(gl.uint8), "e2m1", acc0
            )
            acc1 = gl.amd.cdna4.mfma_scaled(
                a,
                a_s,
                "e2m1",
                bw1,
                (words >> (kt % 2 * 16 + 8)).to(gl.uint8),
                "e2m1",
                acc1,
            )
        acc = _join_halves(acc0, acc1, 16, BLOCK_N)
        # Each route row leaves as contiguous 16-byte runs.
        store_l: gl.constexpr = gl.BlockedLayout(
            [1, 8], [64 // (BLOCK_N // 8), BLOCK_N // 8], [WARPS_N, 1], [1, 0]
        )
        out = gl.convert_layout(acc.to(gl.bfloat16), store_l)
        sid = gl.convert_layout(ids, gl.SliceLayout(1, store_l))
        if SORTED_OUT:
            route = _sorted_route_rows(
                sid,
                tile * 16 + gl.arange(0, 16, gl.SliceLayout(1, store_l)),
                chunk_row,
                M,
                TOP_K,
            )
        else:
            route = _route_row(sid, M, TOP_K, HAS_SHARED)
        scn = pid_n * BLOCK_N + gl.arange(0, BLOCK_N, gl.SliceLayout(0, store_l))
        gl.store(
            route_out_ptr + route[:, None].to(gl.int64) * N_CHUNK + scn[None, :],
            out,
            mask=((sid & 0xFFFFFF) < M)[:, None],
        )


@gluon.constexpr_function
def _stage2_a_smem_layout(dot_a, block_m, row_bytes):
    """Padded LDS layout of a stage-2 A tile ``[block_m, row_bytes]`` with rows
    in order, copied whole by async copies."""
    api = gl.amd.cdna4.compute_efficient_padded_shared_layout(
        dot_a, [block_m, row_bytes], gl.uint8, is_k_contig=True
    )
    pairs = list(api.interval_padding_pairs)
    return gl.PaddedSharedLayout.with_identity_for(
        [[int(pairs[0][0]), int(pairs[0][1])]], [block_m, row_bytes], [1, 0]
    )


@gluon.jit
def _stage2_load_b(
    w_expert,
    ws_words,
    b_off,
    bs_off,
    I_PK: gl.constexpr,
    NK: gl.constexpr,
    CACHE: gl.constexpr,
):
    """One expert's W2 fragments and scale words for every 128-K step of a
    whole-128 K width."""
    bs = ()
    for kt in gl.static_range(NK):
        b0 = gl.amd.cdna4.buffer_load(w_expert, b_off + kt * 1024, cache=CACHE)
        b1 = gl.amd.cdna4.buffer_load(
            w_expert, b_off + (16 * I_PK + kt * 1024), cache=CACHE
        )
        if kt % 2 == 0:
            words = gl.amd.cdna4.buffer_load(ws_words, bs_off + kt // 2 * 64)
        bs += ((b0, b1, words),)
    return bs


@gluon.jit
def _block_expert_vec(
    sorted_expert_ids_ptr,
    blk,
    shared_rows,
    E: gl.constexpr,
    BLOCK_M: gl.constexpr,
    HAS_SHARED: gl.constexpr,
    LAYOUT: gl.constexpr,
):
    """``_block_expert`` as a one-element tensor: the load stays a vector
    load, so reading the value later waits only for it, not for every
    memory operation issued since (a scalar load is read back at once)."""
    one = gl.zeros([1], gl.int32, LAYOUT) + blk
    if HAS_SHARED:
        shared_blocks = shared_rows // BLOCK_M
        expert = gl.amd.cdna4.buffer_load(
            sorted_expert_ids_ptr, gl.maximum(one - shared_blocks, 0)
        )
        return gl.where(one < shared_blocks, E, expert)
    else:
        return gl.amd.cdna4.buffer_load(sorted_expert_ids_ptr, one)


@gluon.jit
def _stage2_load_a_scales(is_ptr, as_off, row0, I_SC: gl.constexpr, NK: gl.constexpr):
    """A block's activation scales, packed for quad-major rows."""
    if I_SC * _MXFP4_BLOCK == _QUAD_SCALE_INTER:
        a_ss = _stage2_scale_words(is_ptr, as_off + row0 * I_SC, I_SC)
    else:
        a_ss = ()
        for kt in gl.static_range(NK):
            a_ss += (gl.amd.cdna4.buffer_load(is_ptr, as_off + (row0 * I_SC + kt * 4)),)
    return a_ss


@gluon.jit(
    launch_metadata=_stage2_launch_metadata, do_not_specialize=("M", "num_ranges")
)
def gluon_mxfp4_a4w4_moe_apply_stage2_persistent_gfx950(
    iq_ptr,
    is_ptr,
    w_ptr,
    ws_ptr,
    shared_w_ptr,
    shared_ws_ptr,
    sorted_ids_ptr,
    sorted_expert_ids_ptr,
    num_valid_ids_ptr,
    route_out_ptr,
    M,
    n_start,
    num_ranges,
    E: gl.constexpr,
    TOP_K: gl.constexpr,
    H: gl.constexpr,
    I: gl.constexpr,
    N_CHUNK: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    WARPS_M: gl.constexpr,
    WARPS_N: gl.constexpr,
    A_STAGES: gl.constexpr,
    HAS_SHARED: gl.constexpr,
    W2_CACHE: gl.constexpr,
):
    """Stage 2 over a range of route blocks per program.

    Program ``(range, n)`` runs the down GEMM of output columns ``n_start +
    [n * BLOCK_N, (n + 1) * BLOCK_N)`` for the consecutive route blocks of
    range ``range`` (one of ``num_ranges`` equal splits of the valid blocks),
    one block after another: an expert's W2 fragments stay in registers
    across its blocks, and async copies stage the next ``A_STAGES - 1``
    blocks' MXFP4 rows in LDS while a block computes and stores. Every
    output element is computed as ``gluon_mxfp4_a4w4_moe_apply_stage2_gfx950``
    computes it. Requires ``I % 128 == 0``.
    """
    gl.static_assert(H % N_CHUNK == 0)
    gl.static_assert(N_CHUNK % BLOCK_N == 0)
    gl.static_assert(I % 128 == 0)
    NK: gl.constexpr = I // 128
    I_PK: gl.constexpr = I // 2
    I_SC: gl.constexpr = I // _MXFP4_BLOCK
    NUM_N: gl.constexpr = N_CHUNK // BLOCK_N
    WARPS: gl.constexpr = WARPS_M * WARPS_N

    shared_rows, num_valid = _route_block(num_valid_ids_ptr, M, BLOCK_M, HAS_SHARED)
    num_blocks = num_valid // BLOCK_M
    pid = gl.program_id(0)
    pid_n = pid % NUM_N
    per_range = gl.cdiv(num_blocks, num_ranges)
    first = pid // NUM_N * per_range
    last = gl.minimum(first + per_range, num_blocks)
    if first >= last:
        return

    BN_HALF: gl.constexpr = BLOCK_N // 2
    layouts: gl.constexpr = _mfma_layouts(WARPS_M, WARPS_N, BLOCK_M, BN_HALF)
    mfma: gl.constexpr = layouts[0]
    dot_a: gl.constexpr = layouts[1]
    dot_b: gl.constexpr = layouts[2]
    a_scale_l: gl.constexpr = layouts[3]
    b_scale_l: gl.constexpr = layouts[4]

    # A blocks are contiguous rows of the intermediate, copied in whole
    # 16-byte pieces per lane. Rows of 256 bytes or more take the
    # conflict-free operand layout, with copies that follow its row order.
    # 128-byte rows in order read with 2-way conflicts only, and measured
    # slower reordered (GLM-5.3 TP8 prefill), so they keep the row order.
    if I_PK >= 256:
        a_smem_l: gl.constexpr = a_operand_lds_layout(dot_a, BLOCK_M, I_PK)
        copy_l: gl.constexpr = lds_copy_layout(a_smem_l, WARPS)
    else:
        a_smem_l: gl.constexpr = _stage2_a_smem_layout(dot_a, BLOCK_M, I_PK)
        copy_l: gl.constexpr = gl.BlockedLayout(
            [1, 16], [64 // (I_PK // 16), I_PK // 16], [WARPS, 1], [1, 0]
        )
    cr = gl.arange(0, BLOCK_M, gl.SliceLayout(1, copy_l))
    cc = gl.arange(0, I_PK, gl.SliceLayout(0, copy_l))
    copy_off = cr[:, None] * I_PK + cc[None, :]
    a_smem = gl.allocate_shared_memory(gl.uint8, [A_STAGES, BLOCK_M, I_PK], a_smem_l)
    ask = gl.arange(0, 4, gl.SliceLayout(0, a_scale_l))
    asm = gl.arange(0, BLOCK_M, gl.SliceLayout(1, a_scale_l))
    as_off = asm[:, None] * I_SC + ask[None, :]
    bk, b_off, bs_off = _stage2_b_offsets(
        n_start + pid_n * BLOCK_N, I, BN_HALF, dot_b, b_scale_l
    )

    store_l: gl.constexpr = gl.BlockedLayout(
        [1, 8], [64 // (BLOCK_N // 8), BLOCK_N // 8], [WARPS, 1], [1, 0]
    )
    cm = gl.arange(0, BLOCK_M, gl.SliceLayout(1, store_l))
    cn = pid_n * BLOCK_N + gl.arange(0, BLOCK_N, gl.SliceLayout(0, store_l))

    # Stage the first blocks' rows.
    for s in gl.static_range(A_STAGES - 1):
        blk = gl.minimum(first + s, last - 1)
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            a_smem.index(s), iq_ptr, copy_off + blk * (BLOCK_M * I_PK)
        )
        gl.amd.cdna4.async_copy.commit_group()

    one_l: gl.constexpr = gl.BlockedLayout([1], [64], [WARPS], [0])
    expert_now = _block_expert(
        sorted_expert_ids_ptr, first, shared_rows, E, BLOCK_M, HAS_SHARED
    )
    w_expert, ws_words = _stage2_weights(
        w_ptr, ws_ptr, shared_w_ptr, shared_ws_ptr, expert_now, E, H, I, HAS_SHARED
    )
    bs = _stage2_load_b(w_expert, ws_words, b_off, bs_off, I_PK, NK, W2_CACHE)
    # Per-block scales, route ids and experts load two blocks ahead, after
    # the stores of the block before: vmcnt retires in issue order, so
    # waiting for them never waits for the latest stores.
    a_ss = _stage2_load_a_scales(is_ptr, as_off, first * BLOCK_M, I_SC, NK)
    ids = _block_route_ids(
        sorted_ids_ptr, first * BLOCK_M + cm, shared_rows, M, TOP_K, HAS_SHARED, True
    )
    second = gl.minimum(first + 1, last - 1)
    a_ss_1 = _stage2_load_a_scales(is_ptr, as_off, second * BLOCK_M, I_SC, NK)
    ids_1 = _block_route_ids(
        sorted_ids_ptr, second * BLOCK_M + cm, shared_rows, M, TOP_K, HAS_SHARED, True
    )
    expert_1 = _block_expert_vec(
        sorted_expert_ids_ptr, second, shared_rows, E, BLOCK_M, HAS_SHARED, one_l
    )
    for blk in range(first, last):
        i = blk - first
        # Refill the slot the previous block read.
        nxt = gl.minimum(blk + A_STAGES - 1, last - 1)
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            a_smem.index((i + A_STAGES - 1) % A_STAGES),
            iq_ptr,
            copy_off + nxt * (BLOCK_M * I_PK),
        )
        gl.amd.cdna4.async_copy.commit_group()
        gl.amd.cdna4.async_copy.wait_group(A_STAGES - 1)
        stage = a_smem.index(i % A_STAGES)
        acc0 = gl.zeros((BLOCK_M, BN_HALF), gl.float32, mfma)
        acc1 = gl.zeros((BLOCK_M, BN_HALF), gl.float32, mfma)
        for kt in gl.static_range(NK):
            a = stage.slice(kt * 64, 64, 1).load(dot_a)
            b0, b1, words = bs[kt]
            if I == _QUAD_SCALE_INTER:
                a_s = (a_ss[kt // 4] >> (8 * (kt % 4))).to(gl.uint8)
            else:
                a_s = a_ss[kt]
            acc0 = gl.amd.cdna4.mfma_scaled(
                a,
                a_s,
                "e2m1",
                b0,
                (words >> (kt % 2 * 16)).to(gl.uint8),
                "e2m1",
                acc0,
            )
            acc1 = gl.amd.cdna4.mfma_scaled(
                a,
                a_s,
                "e2m1",
                b1,
                (words >> (kt % 2 * 16 + 8)).to(gl.uint8),
                "e2m1",
                acc1,
            )
        acc = _join_halves(acc0, acc1, BLOCK_M, BLOCK_N)
        out = gl.convert_layout(acc.to(gl.bfloat16), store_l)
        route = _route_row(ids, M, TOP_K, HAS_SHARED)
        gl.store(
            route_out_ptr + route[:, None].to(gl.int64) * N_CHUNK + cn[None, :],
            out,
            mask=((ids & 0xFFFFFF) < M)[:, None],
        )
        # Rotate the per-block data and fetch block blk + 2's.
        ahead = gl.minimum(blk + 2, last - 1)
        a_ss = a_ss_1
        ids = ids_1
        expert = gl.max(expert_1, axis=0)
        a_ss_1 = _stage2_load_a_scales(is_ptr, as_off, ahead * BLOCK_M, I_SC, NK)
        ids_1 = _block_route_ids(
            sorted_ids_ptr,
            ahead * BLOCK_M + cm,
            shared_rows,
            M,
            TOP_K,
            HAS_SHARED,
            True,
        )
        expert_1 = _block_expert_vec(
            sorted_expert_ids_ptr, ahead, shared_rows, E, BLOCK_M, HAS_SHARED, one_l
        )
        # The next block's expert: reload its W2 now this block's MFMAs are done.
        if expert != expert_now:
            w_expert, ws_words = _stage2_weights(
                w_ptr, ws_ptr, shared_w_ptr, shared_ws_ptr, expert, E, H, I, HAS_SHARED
            )
            bs = _stage2_load_b(w_expert, ws_words, b_off, bs_off, I_PK, NK, W2_CACHE)
            expert_now = expert


# ---------------------------------------------------------------------------
# Decode stages (route sets up to _DECODE_MAX_ROUTES)
# ---------------------------------------------------------------------------


@gluon.constexpr_function
def _next_power_of_2(n):
    return triton.next_power_of_2(n)


@gluon.jit
def _decode_stage1_tokens(
    tile,
    sorted_ids_ptr,
    row0,
    count,
    M,
    TOP_K: gl.constexpr,
    WARPS_N: gl.constexpr,
    HAS_SHARED: gl.constexpr,
):
    """Load one 16-route tile's route ids in the activation-load layout and
    in the MFMA scale layout. Buffer loads: no branch forces a wait for
    every load in flight. The scale layout's rows past the group's count
    read token 0 (their results are not stored)."""
    a_l: gl.constexpr = gl.BlockedLayout([1, 16], [16, 4], [1, WARPS_N], [1, 0])
    layouts: gl.constexpr = _mfma_layouts(1, WARPS_N, 16, 16 * WARPS_N)
    a_scale_l: gl.constexpr = layouts[3]
    shared_rows = 0
    if HAS_SHARED:
        shared_rows = gl.cdiv(M, _DECODE_TILE) * _DECODE_TILE
    a_row = tile * 16 + gl.arange(0, 16, gl.SliceLayout(1, a_l))
    tok_a = _block_route_ids(
        sorted_ids_ptr, row0 + a_row, shared_rows, M, TOP_K, HAS_SHARED, True
    )
    s_row = tile * 16 + gl.arange(0, 16, gl.SliceLayout(1, a_scale_l))
    tok_s = _block_route_ids(
        sorted_ids_ptr, row0 + s_row, shared_rows, M, TOP_K, HAS_SHARED, True
    )
    tok_s = gl.where(s_row < count, tok_s & 0xFFFFFF, 0)
    return tok_a, tok_s


@gluon.jit
def _decode_stage1_load_a(
    tile,
    tok_a,
    tok_s,
    xq_ptr,
    xs_ptr,
    count,
    H: gl.constexpr,
    WARPS_N: gl.constexpr,
):
    """Issue the MXFP4 activation loads of one 16-route tile over the whole K.

    Each wave loads ``1 / WARPS_N`` of the tile (it goes to LDS, which the
    waves share) and its own MFMA lanes' scale words.
    """
    H_PK: gl.constexpr = H // 2
    H_SC: gl.constexpr = H // _MXFP4_BLOCK
    NUM_K: gl.constexpr = H // 256
    a_l: gl.constexpr = gl.BlockedLayout([1, 16], [16, 4], [1, WARPS_N], [1, 0])
    layouts: gl.constexpr = _mfma_layouts(1, WARPS_N, 16, 16 * WARPS_N)
    a_scale_l: gl.constexpr = layouts[3]

    # Rows past the group's count load nothing; their results are not stored.
    a_row = tile * 16 + gl.arange(0, 16, gl.SliceLayout(1, a_l))
    a_off = (tok_a & 0xFFFFFF)[:, None] * H_PK + gl.arange(
        0, 256, gl.SliceLayout(0, a_l)
    )[None, :]
    a_mask = (a_row < count)[:, None] & (a_off >= 0)
    # One [16, 256]-byte chunk (two 256-K steps) per LDS slot.
    a = ()
    for j in gl.static_range(NUM_K // 2):
        a += (gl.amd.cdna4.buffer_load(xq_ptr, a_off + j * 256, mask=a_mask, other=0),)
    # Quad-major activation scales: word (token, quad, j) holds the scales
    # of 128-K steps 4j .. 4j + 3, i.e. of 256-K steps 2j and 2j + 1.
    xs_words = xs_ptr.to(gl.pointer_type(gl.uint32))
    as_off = tok_s[:, None] * (H_SC // 4) + gl.arange(
        0, 4, gl.SliceLayout(0, a_scale_l)
    )[None, :] * (H_SC // 16)
    words = ()
    for j in gl.static_range(NUM_K // 2):
        words += (gl.amd.cdna4.buffer_load(xs_words, as_off + j),)
    return a, words


@gluon.jit
def _decode_stage1_tile(
    tile,
    a_smem,
    words,
    w_bufs,
    out_q_ptr,
    out_s_ptr,
    row0,
    count,
    pid_n,
    expert,
    E: gl.constexpr,
    H: gl.constexpr,
    I: gl.constexpr,
    BLOCK_N: gl.constexpr,
    WARPS_N: gl.constexpr,
    HAS_SHARED: gl.constexpr,
    SWIGLU_LIMIT: gl.constexpr,
):
    """Gate/up GEMM, SiLU-and-mul and MXFP4 requant of one 16-route tile.

    ``a_smem`` holds the tile's activations over the whole K and ``w_bufs``
    the wave's W13 fragments, loaded once for all of the group's tiles.
    ``SWIGLU_LIMIT`` is the block stage's SwiGLU clamp (0 for none).
    """
    NUM_K: gl.constexpr = H // 256
    layouts: gl.constexpr = _mfma_layouts(1, WARPS_N, 16, BLOCK_N)
    mfma: gl.constexpr = layouts[0]
    dot_a: gl.constexpr = layouts[1]

    gate = gl.zeros((16, BLOCK_N), gl.float32, mfma)
    up = gl.zeros((16, BLOCK_N), gl.float32, mfma)
    for kt in gl.static_range(NUM_K):
        stage = a_smem.index(kt // 2)
        a0 = stage.slice(kt % 2 * 128, 64, 1).load(dot_a)
        a1 = stage.slice(kt % 2 * 128 + 64, 64, 1).load(dot_a)
        gate, up = _stage1_step(gate, up, a0, a1, words[kt // 2], w_bufs[kt], kt)

    act = _silu_and_mul(gate, up, expert, E, HAS_SHARED, SWIGLU_LIMIT)
    act = gl.convert_layout(act, scaled_downcast_layout(16, BLOCK_N, gl.num_warps()))
    packed, scale = _mxfp4_quantize_tile_impl(act)
    _store_mxfp4_tile(
        packed,
        scale,
        out_q_ptr,
        out_s_ptr,
        row0 + tile * 16,
        pid_n * BLOCK_N,
        row0 + count,
        I // 2,
        I // _MXFP4_BLOCK,
        False,
    )


@gluon.jit(launch_metadata=_stage1_launch_metadata, do_not_specialize=("M",))
def gluon_mxfp4_a4w4_moe_apply_decode_stage1_gfx950(
    xq_ptr,
    xs_ptr,
    w_ptr,
    ws_ptr,
    shared_w_ptr,
    shared_ws_ptr,
    sorted_ids_ptr,
    groups_ptr,
    num_groups_ptr,
    out_q_ptr,
    out_s_ptr,
    M,
    E: gl.constexpr,
    TOP_K: gl.constexpr,
    H: gl.constexpr,
    I: gl.constexpr,
    BLOCK_N: gl.constexpr,
    WARPS_N: gl.constexpr,
    HAS_SHARED: gl.constexpr,
    SWIGLU_LIMIT: gl.constexpr,
):
    """Gate/up GEMM + SiLU-and-mul + MXFP4 requant for one route group.

    ``SWIGLU_LIMIT`` clamps the activation as in the block stage
    (``gluon_mxfp4_a4w4_moe_apply_stage1_gfx950``); 0 keeps it unclamped.

    Program ``(group, n)`` computes intermediate columns
    ``[n * BLOCK_N, (n + 1) * BLOCK_N)`` for its group's routes
    (``_decode_group``), 16 at a time, and writes them in sorted-route order.
    Each wave issues the loads of its first tile's route ids, then of its
    W13 fragments over the whole K (the expert's weights are read once, all
    in flight together; ``H / 16`` VGPRs a lane), then of the tile's
    activations, which LDS shares between the waves. vmcnt retires in issue
    order, so the activation loads wait only for the ids and land right
    behind the weights; issued later, they would wait for every weight load
    before even starting.
    """
    # Quad-major activation scale words cover 512 K values.
    gl.static_assert(H % 512 == 0)
    gl.static_assert(I % BLOCK_N == 0)
    gl.static_assert(BLOCK_N % _MXFP4_BLOCK == 0)
    NUM_N: gl.constexpr = I // BLOCK_N
    NUM_K: gl.constexpr = H // 256

    pid = gl.program_id(0)
    pid_m = pid // NUM_N
    pid_n = pid % NUM_N
    row0, count, expert, live = _decode_group(
        groups_ptr, num_groups_ptr, pid_m, M, E, HAS_SHARED
    )
    if not live:
        return
    tok_a, tok_s = _decode_stage1_tokens(
        0, sorted_ids_ptr, row0, count, M, TOP_K, WARPS_N, HAS_SHARED
    )

    layouts: gl.constexpr = _mfma_layouts(1, WARPS_N, 16, BLOCK_N)
    dot_b: gl.constexpr = layouts[2]
    b_scale_l: gl.constexpr = layouts[4]
    w_expert, ws_expert, b_off, bs_off, up_off = _stage1_weights(
        w_ptr,
        ws_ptr,
        shared_w_ptr,
        shared_ws_ptr,
        expert,
        pid_n * BLOCK_N,
        E,
        H,
        I,
        BLOCK_N,
        dot_b,
        b_scale_l,
        HAS_SHARED,
    )

    w_bufs = ()
    for kt in gl.static_range(NUM_K):
        w_bufs += (
            _stage1_load_b(kt, w_expert, ws_expert, b_off, bs_off, up_off, ".cg"),
        )
    a, words = _decode_stage1_load_a(0, tok_a, tok_s, xq_ptr, xs_ptr, count, H, WARPS_N)
    a_smem = gl.allocate_shared_memory(
        gl.uint8,
        [_next_power_of_2(NUM_K // 2), 16, 256],
        gl.SwizzledSharedLayout(16, 1, 8, [1, 0]),
    )
    for j in gl.static_range(NUM_K // 2):
        a_smem.index(j).store(a[j])
    gl.barrier()
    _decode_stage1_tile(
        0,
        a_smem,
        words,
        w_bufs,
        out_q_ptr,
        out_s_ptr,
        row0,
        count,
        pid_n,
        expert,
        E,
        H,
        I,
        BLOCK_N,
        WARPS_N,
        HAS_SHARED,
        SWIGLU_LIMIT,
    )
    for tile in range(1, gl.cdiv(count, 16)):
        tok_a, tok_s = _decode_stage1_tokens(
            tile, sorted_ids_ptr, row0, count, M, TOP_K, WARPS_N, HAS_SHARED
        )
        a, words = _decode_stage1_load_a(
            tile, tok_a, tok_s, xq_ptr, xs_ptr, count, H, WARPS_N
        )
        # Every wave has read the previous tile's activations.
        gl.barrier()
        for j in gl.static_range(NUM_K // 2):
            a_smem.index(j).store(a[j])
        gl.barrier()
        _decode_stage1_tile(
            tile,
            a_smem,
            words,
            w_bufs,
            out_q_ptr,
            out_s_ptr,
            row0,
            count,
            pid_n,
            expert,
            E,
            H,
            I,
            BLOCK_N,
            WARPS_N,
            HAS_SHARED,
            SWIGLU_LIMIT,
        )


@gluon.jit
def _decode_stage2_load_a(
    tile,
    iq_ptr,
    is_ptr,
    sorted_ids_ptr,
    row0,
    count,
    M,
    TOP_K: gl.constexpr,
    I: gl.constexpr,
    BLOCK_N: gl.constexpr,
    WARPS_N: gl.constexpr,
    HAS_SHARED: gl.constexpr,
):
    """Issue one 16-route tile's intermediate loads over the whole K and
    its route ids (for the output rows)."""
    I_PK: gl.constexpr = I // 2
    I_SC: gl.constexpr = I // _MXFP4_BLOCK
    layouts: gl.constexpr = _mfma_layouts(1, WARPS_N, 16, BLOCK_N // 2)
    mfma: gl.constexpr = layouts[0]
    dot_a: gl.constexpr = layouts[1]
    a_scale_l: gl.constexpr = layouts[3]

    # The intermediate rows of a group are contiguous (sorted order); rows
    # past its count load nothing.
    ak = gl.arange(0, 64, gl.SliceLayout(0, dot_a))
    am = tile * 16 + gl.arange(0, 16, gl.SliceLayout(1, dot_a))
    a_off = (row0 + am)[:, None] * I_PK + ak[None, :]
    ask = gl.arange(0, 4, gl.SliceLayout(0, a_scale_l))
    asm = tile * 16 + gl.arange(0, 16, gl.SliceLayout(1, a_scale_l))
    as_off = (row0 + asm)[:, None] * I_SC + ask[None, :]
    a_bufs = ()
    for kt in gl.static_range(gl.cdiv(I, 128)):
        a = gl.amd.cdna4.buffer_load(
            iq_ptr,
            a_off + kt * 64,
            mask=(am < count)[:, None] & (ak + kt * 64 < I_PK)[None, :],
            other=0,
        )
        a_s = gl.amd.cdna4.buffer_load(
            is_ptr,
            as_off + kt * 4,
            mask=(asm < count)[:, None] & (ask + kt * 4 < I_SC)[None, :],
            other=127,
        )
        a_bufs += ((a, a_s),)
    shared_rows = 0
    if HAS_SHARED:
        shared_rows = gl.cdiv(M, _DECODE_TILE) * _DECODE_TILE
    cm = tile * 16 + gl.arange(0, 16, gl.SliceLayout(1, mfma))
    ids = _block_route_ids(
        sorted_ids_ptr, row0 + cm, shared_rows, M, TOP_K, HAS_SHARED, True
    )
    return a_bufs, ids


@gluon.jit
def _decode_stage2_tile(
    tile,
    a_bufs,
    ids,
    w_bufs,
    route_out_ptr,
    count,
    pid_n,
    M,
    TOP_K: gl.constexpr,
    I: gl.constexpr,
    N_CHUNK: gl.constexpr,
    BLOCK_N: gl.constexpr,
    WARPS_N: gl.constexpr,
    HAS_SHARED: gl.constexpr,
):
    """Down GEMM of one 16-route tile against the wave's W2 fragments;
    ``a_bufs`` and ``ids`` are ``_decode_stage2_load_a``'s."""
    BN_HALF: gl.constexpr = BLOCK_N // 2
    layouts: gl.constexpr = _mfma_layouts(1, WARPS_N, 16, BN_HALF)
    mfma: gl.constexpr = layouts[0]

    acc0 = gl.zeros((16, BN_HALF), gl.float32, mfma)
    acc1 = gl.zeros((16, BN_HALF), gl.float32, mfma)
    for kt in gl.static_range(gl.cdiv(I, 128)):
        a, a_s = a_bufs[kt]
        b0, b1, words = w_bufs[kt]
        acc0 = gl.amd.cdna4.mfma_scaled(
            a, a_s, "e2m1", b0, (words >> (kt % 2 * 16)).to(gl.uint8), "e2m1", acc0
        )
        acc1 = gl.amd.cdna4.mfma_scaled(
            a,
            a_s,
            "e2m1",
            b1,
            (words >> (kt % 2 * 16 + 8)).to(gl.uint8),
            "e2m1",
            acc1,
        )
    acc = _join_halves(acc0, acc1, 16, BLOCK_N)

    out = gl.convert_layout(acc.to(gl.bfloat16), mfma)
    cm = tile * 16 + gl.arange(0, 16, gl.SliceLayout(1, mfma))
    cn = pid_n * BLOCK_N + gl.arange(0, BLOCK_N, gl.SliceLayout(0, mfma))
    route = _route_row(ids, M, TOP_K, HAS_SHARED)
    gl.store(
        route_out_ptr + route[:, None].to(gl.int64) * N_CHUNK + cn[None, :],
        out,
        mask=(cm < count)[:, None],
    )


@gluon.jit(launch_metadata=_stage2_launch_metadata, do_not_specialize=("M",))
def gluon_mxfp4_a4w4_moe_apply_decode_stage2_gfx950(
    iq_ptr,
    is_ptr,
    w_ptr,
    ws_ptr,
    shared_w_ptr,
    shared_ws_ptr,
    sorted_ids_ptr,
    groups_ptr,
    num_groups_ptr,
    route_out_ptr,
    M,
    n_start,
    E: gl.constexpr,
    TOP_K: gl.constexpr,
    H: gl.constexpr,
    I: gl.constexpr,
    N_CHUNK: gl.constexpr,
    BLOCK_N: gl.constexpr,
    WARPS_N: gl.constexpr,
    HAS_SHARED: gl.constexpr,
    W2_SCALE_CACHE: gl.constexpr,
):
    """Down GEMM for one route group; writes BF16 per-route outputs.

    Like the decode stage 1, each wave issues its W2 fragments over the
    whole K first and then runs the group's 16-route tiles. A tile's
    intermediate and route-id loads are all issued before its first MFMA
    (the first tile's right behind the weights): interleaved with the
    MFMAs, each would wait for every earlier load, one round trip per K
    step. The launch covers output columns ``[n_start, n_start + N_CHUNK)``,
    stored at the rows of ``_route_row``. ``W2_SCALE_CACHE`` is the cache
    modifier of the W2 scale-word loads (the fragments always stream with
    ``.cg``).
    """
    gl.static_assert(H % N_CHUNK == 0)
    gl.static_assert(N_CHUNK % BLOCK_N == 0)
    gl.static_assert(I % 64 == 0)
    NUM_N: gl.constexpr = N_CHUNK // BLOCK_N
    I_PK: gl.constexpr = I // 2

    pid = gl.program_id(0)
    pid_m = pid // NUM_N
    pid_n = pid % NUM_N
    row0, count, expert, live = _decode_group(
        groups_ptr, num_groups_ptr, pid_m, M, E, HAS_SHARED
    )
    if not live:
        return

    BN_HALF: gl.constexpr = BLOCK_N // 2
    layouts: gl.constexpr = _mfma_layouts(1, WARPS_N, 16, BN_HALF)
    dot_b: gl.constexpr = layouts[2]
    b_scale_l: gl.constexpr = layouts[4]

    # N16 W2: a K width that is not a multiple of 128 ends in a half chunk
    # whose upper lane quads are masked, so they fetch nothing and add zero.
    w_expert, ws_words = _stage2_weights(
        w_ptr, ws_ptr, shared_w_ptr, shared_ws_ptr, expert, E, H, I, HAS_SHARED
    )
    bk, b_off, bs_off = _stage2_b_offsets(
        n_start + pid_n * BLOCK_N, I, BN_HALF, dot_b, b_scale_l
    )

    # Each expert's W2 fragments are read once: stream them non-temporally.
    w_bufs = ()
    for kt in gl.static_range(gl.cdiv(I, 128)):
        b_mask = (bk + kt * 64 < I_PK)[:, None]
        b0 = gl.amd.cdna4.buffer_load(
            w_expert, b_off + kt * 1024, mask=b_mask, other=0, cache=".cg"
        )
        b1 = gl.amd.cdna4.buffer_load(
            w_expert, b_off + (16 * I_PK + kt * 1024), mask=b_mask, other=0, cache=".cg"
        )
        if kt % 2 == 0:
            words = gl.amd.cdna4.buffer_load(
                ws_words, bs_off + kt // 2 * 64, cache=W2_SCALE_CACHE
            )
        w_bufs += ((b0, b1, words),)
    a_bufs, ids = _decode_stage2_load_a(
        0,
        iq_ptr,
        is_ptr,
        sorted_ids_ptr,
        row0,
        count,
        M,
        TOP_K,
        I,
        BLOCK_N,
        WARPS_N,
        HAS_SHARED,
    )
    _decode_stage2_tile(
        0,
        a_bufs,
        ids,
        w_bufs,
        route_out_ptr,
        count,
        pid_n,
        M,
        TOP_K,
        I,
        N_CHUNK,
        BLOCK_N,
        WARPS_N,
        HAS_SHARED,
    )
    for tile in range(1, gl.cdiv(count, 16)):
        a_bufs, ids = _decode_stage2_load_a(
            tile,
            iq_ptr,
            is_ptr,
            sorted_ids_ptr,
            row0,
            count,
            M,
            TOP_K,
            I,
            BLOCK_N,
            WARPS_N,
            HAS_SHARED,
        )
        _decode_stage2_tile(
            tile,
            a_bufs,
            ids,
            w_bufs,
            route_out_ptr,
            count,
            pid_n,
            M,
            TOP_K,
            I,
            N_CHUNK,
            BLOCK_N,
            WARPS_N,
            HAS_SHARED,
        )


def _combine_launch_metadata(grid, kernel, args):
    m = args["M"]
    h = args["N_CHUNK"]
    k = args["TOP_K"] + int(args["HAS_SHARED"])
    return {"name": kernel.name, "bytes": m * k * (2 * h + 8) + 2 * m * h}


@gluon.jit(launch_metadata=_combine_launch_metadata, do_not_specialize=("M",))
def gluon_mxfp4_a4w4_moe_apply_combine_gfx950(
    route_out_ptr,
    topk_weights_ptr,
    topk_ids_ptr,
    route_rows_ptr,
    out_ptr,
    M,
    n_start,
    E: gl.constexpr,
    TOP_K: gl.constexpr,
    H: gl.constexpr,
    N_CHUNK: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    HAS_SHARED: gl.constexpr,
    SORTED_OUT: gl.constexpr,
):
    """Sum each token's BF16 route outputs in FP32 top-k slot order.

    ``route_out_ptr`` rows (``_route_row``) hold output columns
    ``[n_start, n_start + N_CHUNK)`` of ``H``. Routed slots accumulate in
    FP32 with one FMA per route (the arithmetic of ``moe_finalize_gate_add``
    and of the row-owned all-reduce's folded finalize, so a deferred
    finalize reproduces this one bit for bit) and round to BF16; with
    ``HAS_SHARED`` the shared expert's BF16 row is then added in FP32 and
    the sum rounded again, as the separate ``routed + shared`` addition does.
    With ``SORTED_OUT`` the routed rows are in the chunked sort's compact
    order: ``route_rows[token * TOP_K + slot]`` gives each route's row (-1
    when it was never computed).
    """
    layout: gl.constexpr = gl.BlockedLayout(
        [1, 8], [1, 64], [gl.num_warps(), 1], [1, 0]
    )
    rows = gl.program_id(0) * BLOCK_M + gl.arange(0, BLOCK_M, gl.SliceLayout(1, layout))
    cols = gl.program_id(1) * BLOCK_N + gl.arange(0, BLOCK_N, gl.SliceLayout(0, layout))
    row_mask = rows < M
    acc = gl.zeros((BLOCK_M, BLOCK_N), gl.float32, layout)
    for slot in gl.static_range(TOP_K):
        route = rows * TOP_K + slot
        weight = gl.load(topk_weights_ptr + route, mask=row_mask, other=0.0)
        if SORTED_OUT:
            out_row = gl.load(route_rows_ptr + route, mask=row_mask, other=-1)
            live = out_row >= 0
        else:
            out_row = route
            expert = gl.load(topk_ids_ptr + route, mask=row_mask, other=-1)
            # Routes to experts outside [0, E) were never computed: they add 0.
            live = row_mask & (expert >= 0) & (expert < E)
        vals = gl.load(
            route_out_ptr + out_row[:, None].to(gl.int64) * N_CHUNK + cols[None, :],
            mask=live[:, None],
            other=0.0,
        )
        acc = gl.fma(vals.to(gl.float32), weight[:, None], acc)
    result = acc.to(out_ptr.dtype.element_ty)
    if HAS_SHARED:
        shared = gl.load(
            route_out_ptr
            + (M * TOP_K + rows)[:, None].to(gl.int64) * N_CHUNK
            + cols[None, :],
            mask=row_mask[:, None],
            other=0.0,
        )
        result = (result.to(gl.float32) + shared.to(gl.float32)).to(
            out_ptr.dtype.element_ty
        )
    gl.store(
        out_ptr + n_start + rows[:, None].to(gl.int64) * H + cols[None, :],
        result,
        mask=row_mask[:, None],
    )


# ---------------------------------------------------------------------------
# Host launcher
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _A4W4Config:
    """Block-tiled launch shape for one route-block height (rocprofv3-tuned
    on MI350X), for route sets past ``_DECODE_MAX_ROUTES``."""

    block_m: int
    s1_block_n: int
    s1_warps_m: int
    s1_warps_n: int
    s1_a_via_lds: bool
    s1_prefetch: int
    s2_block_n: int
    s2_warps_m: int
    s2_warps_n: int
    # Rows of the chunks of one expert's route blocks that a down-GEMM
    # program streams through its W2 columns (``s2_warps_m`` is 1 there).
    s2_chunk_rows: int
    num_xcds: int
    # Stage 2 as ranges of route blocks per program
    # (gluon_mxfp4_a4w4_moe_apply_stage2_persistent_gfx950, ``block_m``-row
    # blocks), this many programs a CU with ``s2_a_stages`` blocks of rows
    # staged; otherwise the chunked stage 2 and both counts unused.
    s2_persistent: bool
    s2_programs_per_cu: int
    s2_a_stages: int
    # Cache modifiers of the stage-1 W13 and stage-2 W2 fragment loads
    # (``_stage1_load_b_fragments``).
    s1_weight_cache: str
    s2_weight_cache: str


# Larger blocks share activations across N tiles and weights across the
# blocks of one expert, so they keep those programs on one L2; the XCD
# grouping covers only the valid blocks (see _xcd_local_pid). 32-route
# blocks run stage 1 on four waves over 64 columns, faster than two waves
# and than 128-column four-wave programs. 64-route blocks take 128
# intermediate columns over four waves (each still 32 gate + 32 up columns),
# so four waves share every activation tile staged in LDS, and keep two
# 256-K steps in flight, faster than two-wave 64-column programs; a third
# step (or 256-column, eight-wave programs) spills or loses occupancy.
# Intermediate widths that are not a multiple of 128 keep two-wave 64-column
# programs. The down GEMM keeps 512 output columns of W2 in registers (160
# VGPRs per wave) over chunks of one expert's rows: 256-column tiles (more
# programs, half the reuse) and prefetching the next 16-row tile (one wave
# per SIMD at 512 columns) measured slower. Below
# _PERSISTENT_S2_ROUTES_PER_EXPERT the chunks are 128 rows: a popular expert
# (GLM-5.3's real routers give one 1700 of 16K routes at 2048 tokens) then
# still spreads over many programs. 256-row chunks are slower with the real
# routers (uniform routing ties or favors 128 rows), and 64-row chunks lose
# as well.
_CONFIGS = {
    32: _A4W4Config(
        32, 64, 1, 4, True, 1, 512, 1, 4, 128, _NUM_XCDS, False, 0, 0, "", ".cg"
    ),
    64: _A4W4Config(
        64, 128, 1, 4, True, 2, 512, 1, 4, 128, _NUM_XCDS, False, 0, 0, "", ".cg"
    ),
}
# From _PERSISTENT_S2_ROUTES_PER_EXPERT, where the persistent stage 2 does
# not serve the width, 512-row chunks cut the W2 re-reads: Qwen3.8 shapes
# (I 640, uniform routing) at 8192 tokens run faster with 256- or 512-row
# chunks than with 128, and tie at 1024-4096 tokens.
_LONG_CHUNK_ROWS = 512
_NARROW_CONFIG_64 = dataclasses.replace(
    _CONFIGS[64], s1_block_n=64, s1_warps_n=2, s1_prefetch=1
)
# From 128 routes an expert (prefill chunks of 4096+ tokens), stage 2 runs
# ranges of route blocks per program, keeping an expert's W2 in registers
# across its blocks and staging the next block's rows while one computes
# and stores. Its tiles hold 16 KiB of W2 a wave: 65536 / (I / 2) columns
# over four waves.
_PERSISTENT_S2_ROUTES_PER_EXPERT = 128
_PERSISTENT_S2_B_BYTES = 65536


def _persistent_s2_block_n(inter: int) -> int | None:
    """Stage-2 columns a persistent program covers, or None when ``I`` has
    no such tile (it needs whole 128-K steps and 32-column tile halves)."""
    if inter % 128:
        return None
    block_n = _PERSISTENT_S2_B_BYTES // (inter // 2)
    if block_n < 64 or block_n > 512 or block_n & (block_n - 1):
        return None
    return block_n


# While experts average at most half a route block, the block stage 1
# streams W13 non-temporally (``.cg``): most experts then have one block and
# nothing re-reads their weights, and the hint keeps the stream at the full
# HBM rate (GLM-5.3-Flash TP4 at 1024 tokens: 124 -> 117 us). With more
# blocks an expert (real routers give a few experts tens of blocks) the
# blocks re-read its weights from L2, which the hint would evict: up to
# 1.3x slower at 2-4 blocks, and slower already at an average of 0.9 (TP8
# at 1024 tokens, TP4 at 2048).
_STREAM_S1_MAX_BLOCK_FILL = 0.5

# The block stages take 64-route blocks from this many routes per expert
# times I: a taller block halves the re-reads of its expert's weights, which
# grow with I, against more padding rows (the 32-route blocks win to 48
# routes an expert at GLM-5.3 TP8, I 256, but lose from 24 at TP4, I 512;
# Qwen3.8 shapes, I 320 and 640, tie or gain).
_TALL_BLOCK_ROUTES_TIMES_INTER = 48 * 256


def _block_m(num_routes: int, num_experts: int, inter: int) -> int:
    """Route-block height of the block stages, from the average routes per
    expert and the intermediate width ``I``."""
    if num_routes * inter <= _TALL_BLOCK_ROUTES_TIMES_INTER * num_experts:
        return 32
    return 64


def _select_config(
    num_routes: int, num_experts: int, inter: int, *, early_persistent: bool = False
) -> _A4W4Config:
    """Pick the block-tiled launch shape for a route set and intermediate
    width ``I``: the route-block height (``_block_m``), the stage-1 tile
    width ``I`` allows and its weight stream, then for the largest sets the
    persistent stage 2 or, where ``I`` has no persistent tile, longer
    down-GEMM chunks."""
    block_m = _block_m(num_routes, num_experts, inter)
    if block_m == 32:
        cfg = _CONFIGS[32]
    elif inter % _CONFIGS[64].s1_block_n == 0:
        cfg = _CONFIGS[64]
    else:
        cfg = _NARROW_CONFIG_64
    if num_routes <= _STREAM_S1_MAX_BLOCK_FILL * block_m * num_experts:
        cfg = dataclasses.replace(cfg, s1_weight_cache=".cg")
    if block_m == 32:
        return cfg
    if (
        not early_persistent
        and num_routes < _PERSISTENT_S2_ROUTES_PER_EXPERT * num_experts
    ):
        return cfg
    s2_block_n = _persistent_s2_block_n(inter)
    if s2_block_n is None:
        return dataclasses.replace(cfg, s2_chunk_rows=_LONG_CHUNK_ROWS)
    return dataclasses.replace(
        cfg,
        s2_block_n=s2_block_n,
        s2_persistent=True,
        s2_programs_per_cu=2,
        s2_a_stages=2,
    )


@dataclass(frozen=True)
class _A4W4DecodeConfig:
    """Decode-stage launch shape (tuned with HIP-graph replay).

    ``s1_resident`` runs ``..._decode_stage1`` (weights held in registers
    over the whole K, a tile's activations staged whole in LDS) and
    ``s1_prefetch`` is unused (0); otherwise the block stage 1 streams the
    weights over 16-route blocks, ``s1_prefetch`` 256-K weight steps ahead.
    ``s2_scale_cache`` is decode stage 2's W2 scale-word cache modifier:
    ``.cg`` next to a streamed stage 1, the default next to a resident one
    (each measured faster in its place).
    """

    s1_resident: bool
    s1_block_n: int
    s1_warps_n: int
    s1_prefetch: int
    s2_block_n: int
    s2_warps_n: int
    s2_scale_cache: str


# One group per expert: on Qwen3.8 decode routing (at most ~115 routes per
# expert at 320 tokens) splitting popular experts into 32- or 64-route
# groups gained nothing, and a single group reads every expert's weights
# exactly once. Placing an expert's N tiles on one XCD (to share
# activations in its L2) was up to 40% slower than the default
# round-robin, which spreads the weight streams. Narrower N tiles (32 and
# 64 columns) measured within noise, and 256-column down tiles slower.
_DECODE_CONFIG = _A4W4DecodeConfig(True, 64, 4, 0, 128, 4, "")
# A stage-1 wave's W13 fragments over the whole K take H / 16 VGPRs a lane:
# 160 at H 2560. Up to this width every decode route set runs the resident
# stage 1.
_DECODE_RESIDENT_MAX_HIDDEN = 3072
# At H 4096 (256 VGPRs) a resident wave still fits one a SIMD without
# spills; at 6144 it spills and streaming wins. Up to this width the
# resident stage 1 serves the route sets of _wide_resident_stage1; past it
# stage 1 streams.
_DECODE_WIDE_RESIDENT_MAX_HIDDEN = 4096
_DECODE_WIDE_RESIDENT_CONFIG = _A4W4DecodeConfig(True, 32, 2, 0, 128, 4, "")
# The SIMDs of a compute unit, each running one resident stage-1 wave.
_SIMDS_PER_CU = 4
# Routes per expert from which the resident stage 1 of the widths above
# beats the streamed one again (see _wide_resident_stage1).
_WIDE_RESIDENT_MIN_ROUTES_PER_EXPERT = 2
# With the resident stage 1 of the widths above, routes per expert up to
# which the decode stages beat the block stages (measured on real routing).
_DECODE_WIDE_MAX_ROUTES_PER_EXPERT = 12
# Streaming stage 1: route sets this small hit too few experts to fill the
# GPU with 64-column tiles; half-width tiles double the programs and a
# second 256-K step in flight keeps enough weight bytes outstanding. With
# non-temporal weight streams they win up to 256 routes, on skewed and
# uniform routing, and tie or lose beyond.
_TINY_ROUTES = 256
_DECODE_STREAM_TINY_CONFIG = _A4W4DecodeConfig(False, 32, 2, 2, 128, 4, ".cg")
_DECODE_STREAM_CONFIG = _A4W4DecodeConfig(False, 64, 4, 1, 128, 4, ".cg")
# Past _DECODE_WIDE_RESIDENT_MAX_HIDDEN, where stage 1 always streams,
# routes per expert up to which the decode stages beat the block stages on
# both skewed and uniform routing (GLM-5.3, H 6144). At 6 routes an expert
# skewed routing loses where uniform routing still gains: a popular
# expert's weights are re-read by each of its 16-route panels.
_DECODE_STREAM_MAX_ROUTES_PER_EXPERT = 5


@functools.lru_cache(maxsize=None)
def _num_cus(device: torch.device) -> int:
    """Compute units of ``device`` (queried once a device: every launch
    selects its schedule with it)."""
    return torch.cuda.get_device_properties(device).multi_processor_count


def _wide_resident_stage1(
    num_routes: int, num_experts: int, inter: int, num_cus: int
) -> bool:
    """Whether a decode route set of experts past
    ``_DECODE_RESIDENT_MAX_HIDDEN`` wide (up to
    ``_DECODE_WIDE_RESIDENT_MAX_HIDDEN``) runs the resident stage 1.

    Its waves take 16 intermediate columns of one route group each and run
    one a SIMD. While every routed group's waves fit the GPU at once, reading
    each expert's weights once over the whole K wins. Past that, the waves of
    mostly single-tile experts run in rounds, and the streamed stage 1, which
    keeps several waves a SIMD, wins until experts average
    ``_WIDE_RESIDENT_MIN_ROUTES_PER_EXPERT`` routes and the resident stage 1
    reads each popular expert's weights once for all its tiles.
    """
    num_groups = min(num_routes, num_experts)
    if num_groups * (inter // 16) <= _SIMDS_PER_CU * num_cus:
        return True
    return num_routes >= _WIDE_RESIDENT_MIN_ROUTES_PER_EXPERT * num_experts


def _decode_config(
    num_routes: int, num_experts: int, hidden: int, inter: int, num_cus: int
) -> _A4W4DecodeConfig:
    """Pick the decode-stage launch shape for a route set, the widths ``H``
    and ``I`` and the device's compute units."""
    if hidden <= _DECODE_RESIDENT_MAX_HIDDEN:
        return _DECODE_CONFIG
    if hidden <= _DECODE_WIDE_RESIDENT_MAX_HIDDEN and _wide_resident_stage1(
        num_routes, num_experts, inter, num_cus
    ):
        return _DECODE_WIDE_RESIDENT_CONFIG
    if num_routes <= _TINY_ROUTES:
        return _DECODE_STREAM_TINY_CONFIG
    return _DECODE_STREAM_CONFIG


_QUANT_BLOCK_M = 16
_QUANT_BLOCK_K = 512


def _use_decode_stages(num_routes: int, num_experts: int, hidden: int) -> bool:
    """Whether a route set runs the decode stages rather than the block
    stages."""
    if num_routes > _DECODE_MAX_ROUTES:
        return False
    if hidden <= _DECODE_RESIDENT_MAX_HIDDEN:
        return True
    if hidden <= _DECODE_WIDE_RESIDENT_MAX_HIDDEN:
        # The streamed stage 1 serves these widths only below
        # _WIDE_RESIDENT_MIN_ROUTES_PER_EXPERT (_wide_resident_stage1).
        return num_routes <= _DECODE_WIDE_MAX_ROUTES_PER_EXPERT * num_experts
    # A streamed stage 1 re-reads a popular expert's weights for every
    # 16-route block; the block stages share them over 32 or 64 routes.
    return num_routes <= _DECODE_STREAM_MAX_ROUTES_PER_EXPERT * num_experts


def _reads_block_view(
    num_routes: int, num_experts: int, hidden: int, inter: int, num_cus: int
) -> bool:
    """Whether a route set's stages read the grouping's block-sort view
    (panel experts, padding ids, row count): every block stage-1 launch does
    (the block stages and the streamed decode stage 1), the
    register-resident decode stages do not."""
    if not _use_decode_stages(num_routes, num_experts, hidden):
        return True
    return not _decode_config(
        num_routes, num_experts, hidden, inter, num_cus
    ).s1_resident


def _route_panel(num_routes: int, num_experts: int, hidden: int, inter: int) -> int:
    """Rows per expert panel of a route set's layout: the decode stages'
    16-route tiles, or the block stages' route blocks."""
    if _use_decode_stages(num_routes, num_experts, hidden):
        return _DECODE_TILE.value
    return _select_config(num_routes, num_experts, inter).block_m


@dataclass(frozen=True)
class A4W4PreparedRouting:
    """Quantized tokens and their expert grouping, the A4W4 prep launch's
    outputs for a route set of up to ``_GROUPED_MAX_ROUTES`` routes.

    ``prepare_gluon_mxfp4_a4w4_moe_routing_gfx950`` makes them for a fused
    router launch to fill, so the experts skip their prep launch. The
    grouping outputs are those of ``_group_routes_one_program`` with
    ``panel``-row panels, and with its block-sort view when ``block_view``
    (``_reads_block_view``).
    """

    num_tokens: int
    top_k: int
    num_experts: int
    hidden: int
    panel: int
    block_view: bool
    xq: torch.Tensor
    xs: torch.Tensor
    sorted_ids: torch.Tensor
    panel_experts: torch.Tensor
    num_valid_ids: torch.Tensor
    groups: torch.Tensor
    num_groups: torch.Tensor

    @property
    def route_block(self) -> int:
        """The grouping's power-of-two route bound (whole chunks of the
        prep launch's waves)."""
        return max(
            64 * _PREP_WARPS, triton.next_power_of_2(self.num_tokens * self.top_k)
        )

    @property
    def expert_pad(self) -> int:
        """The grouping's LDS counters, whole 64-lane rows."""
        return max(64, triton.next_power_of_2(self.num_experts))

    @property
    def padded_rows(self) -> int:
        """Rows ``sorted_ids`` holds: every route plus the panel padding."""
        return int(self.sorted_ids.shape[0])


def prepare_gluon_mxfp4_a4w4_moe_routing_gfx950(
    num_tokens: int,
    hidden: int,
    inter: int,
    top_k: int,
    num_experts: int,
    device: torch.device,
) -> A4W4PreparedRouting | None:
    """Buffers a router launch fills in place of the A4W4 prep launch.

    Args:
        num_tokens: Rows to route (positive).
        hidden: Token width ``H``, a multiple of 512.
        inter: Expert intermediate width ``I``.
        top_k: Routes per token.
        num_experts: Local routed experts ``E``.
        device: Device of the launch.

    Returns:
        The prepared routing, or None when the route set is not grouped in
        one program (``num_tokens * top_k`` past ``_GROUPED_MAX_ROUTES``).
    """
    num_routes = num_tokens * top_k
    if num_tokens <= 0 or num_routes > _GROUPED_MAX_ROUTES or hidden % 512:
        return None
    return _grouped_routing(
        num_tokens,
        hidden,
        inter,
        top_k,
        num_experts,
        _route_panel(num_routes, num_experts, hidden, inter),
        device,
    )


def _grouped_routing(
    num_tokens: int,
    hidden: int,
    inter: int,
    top_k: int,
    num_experts: int,
    panel: int,
    device: torch.device,
) -> A4W4PreparedRouting:
    """The prep launch's grouping outputs, unfilled. Each routed expert's
    routes take whole panels, so the rows are bounded by every route plus
    ``panel - 1`` padding rows per routed expert."""
    num_routes = num_tokens * top_k
    routed_experts = min(num_routes, num_experts)
    padded_rows = num_routes + routed_experts * (panel - 1)
    return A4W4PreparedRouting(
        num_tokens=num_tokens,
        top_k=top_k,
        num_experts=num_experts,
        hidden=hidden,
        panel=panel,
        block_view=_reads_block_view(
            num_routes, num_experts, hidden, inter, _num_cus(device)
        ),
        xq=torch.empty((num_tokens, hidden // 2), dtype=torch.uint8, device=device),
        xs=torch.empty((num_tokens, hidden // 32), dtype=torch.uint8, device=device),
        sorted_ids=torch.empty((padded_rows,), dtype=torch.int32, device=device),
        panel_experts=torch.empty(
            (triton.cdiv(padded_rows, panel),), dtype=torch.int32, device=device
        ),
        num_valid_ids=torch.empty((1,), dtype=torch.int32, device=device),
        groups=torch.empty((routed_experts, 4), dtype=torch.int32, device=device),
        num_groups=torch.empty((1,), dtype=torch.int32, device=device),
    )


def _check_shared_expert(
    shared: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    hidden: int,
    inter: int,
) -> None:
    w13, s13, w2, s2 = shared
    # Whole 64-byte K chunks make the dense down weight the N16 W2 order.
    if inter % 128:
        raise ValueError("a fused shared expert needs I divisible by 128")
    if (
        any(t.dtype != torch.uint8 or not t.is_contiguous() for t in shared)
        or w13.shape != (2 * inter, hidden // 2)
        or w2.shape != (hidden, inter // 2)
        or s13.shape != (1, inter // 16, hidden // 256, 4, 16, 4)
        or s2.shape != (1, hidden // 32, (inter + 255) // 256, 4, 16, 4)
    ):
        raise ValueError(
            "the shared expert needs dense [2I, H/2] / [H, I/2] MFMA-tile "
            "weights and single-expert N16 scales of the routed shape"
        )


def _check_routes(
    topk_weights: torch.Tensor, topk_ids: torch.Tensor, num_tokens: int
) -> None:
    # The kernels index routes as token * top_k + slot without bounds checks.
    if (
        topk_ids.ndim != 2
        or topk_ids.shape[0] != num_tokens
        or topk_weights.shape != topk_ids.shape
        or topk_ids.dtype not in (torch.int32, torch.int64)
        or not topk_weights.is_floating_point()
    ):
        raise ValueError(
            "A4W4 MoE requires integer topk_ids and floating topk_weights shaped "
            f"[{num_tokens}, top_k], got {topk_ids.dtype} "
            f"{tuple(topk_ids.shape)} and {topk_weights.dtype} "
            f"{tuple(topk_weights.shape)}"
        )


def _route_column_chunk(num_route_rows: int, hidden: int) -> int:
    """Output columns of one stage-2 + combine launch pair.

    The widest equal split of ``hidden`` (a multiple of 512) into whole
    512-column groups whose BF16 route outputs fit
    ``_ROUTE_OUT_CHUNK_BYTES``, so the combine reads them back from the
    Infinity Cache rather than HBM; 512 columns when none fits.
    """
    num_cols = hidden // 512
    for num_chunks in range(1, num_cols + 1):
        if num_cols % num_chunks:
            continue
        chunk = hidden // num_chunks
        if num_route_rows * chunk * 2 <= _ROUTE_OUT_CHUNK_BYTES:
            return chunk
    return 512


@dataclass(frozen=True)
class _MoEShape:
    """The sizes of one A4W4 launch."""

    num_tokens: int
    top_k: int
    num_experts: int
    hidden: int
    inter: int
    has_shared: bool

    @property
    def num_routes(self) -> int:
        return self.num_tokens * self.top_k

    @property
    def num_route_rows(self) -> int:
        """Rows of the per-route outputs: the routed rows, then one shared
        row per token."""
        return self.num_tokens * (self.top_k + int(self.has_shared))


@dataclass(frozen=True)
class _SortedRoutes:
    """Quantized tokens and their routes sorted into expert blocks, the
    block stages' input."""

    xq: torch.Tensor
    xs: torch.Tensor
    sorted_ids: torch.Tensor
    sorted_expert_ids: torch.Tensor
    num_valid_ids: torch.Tensor
    padded_rows: int
    # The chunked sort's compact route order: each route's row and each
    # block's first row; None for the one-program grouping.
    route_rows: torch.Tensor | None
    block_rows: torch.Tensor | None


@dataclass(frozen=True)
class _DecodeStage1Output:
    """Stage 1's MXFP4 intermediate over the decode grouping's rows."""

    iq: torch.Tensor
    i_s: torch.Tensor
    sorted_ids: torch.Tensor
    groups: torch.Tensor
    num_groups: torch.Tensor
    cfg: _A4W4DecodeConfig


@dataclass(frozen=True)
class _BlockStage1Output:
    """Stage 1's MXFP4 intermediate over the block sort's rows."""

    iq: torch.Tensor
    i_s: torch.Tensor
    sorted_ids: torch.Tensor
    sorted_expert_ids: torch.Tensor
    num_valid_ids: torch.Tensor
    # The chunked stage 2's chunk descriptors and count (unused by the
    # persistent stage 2).
    chunks: torch.Tensor
    num_chunks: torch.Tensor
    cfg: _A4W4Config
    num_blocks: int
    route_rows: torch.Tensor | None
    block_rows: torch.Tensor | None


def launch_gluon_mxfp4_a4w4_moe_apply_gfx950(
    x: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    do_finalize: bool,
    *,
    swiglu_limit: float,
    shared: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
    prepared: A4W4PreparedRouting | None,
    deferred_out: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, None]:
    """Run the dynamic-MXFP4 A4W4 SiLU MoE on N16-bank weights.

    Args:
        x: BF16 tokens ``[M, H]``. Rows with non-unit inner stride are copied.
        w13, w13_scale, w2, w2_scale: N16 banks from
            ``n16_weights.preprocess_n16_mxfp4_weights``; ``H`` must be a
            multiple of 512 and ``I`` of 64.
        topk_weights: Route weights ``[M, top_k]``.
        topk_ids: Expert ids ``[M, top_k]``; ids outside ``[0, E)`` add zero.
        do_finalize: Combine the routes into the token rows; otherwise
            return them for the caller's finalize.
        swiglu_limit: The model's SwiGLU clamp: ``gate`` is capped at the
            limit and ``up`` clamped to ``[-limit, limit]`` before
            ``SiLU(gate) * up``. 0 runs the unclamped activation. Compiled
            into the gate/up stages, so it must not vary between calls of
            one model.
        shared: A shared expert ``(w13, w13_scale, w2, w2_scale)`` every
            token routes to once more, or None. ``w13`` ``[2I, H/2]`` and
            ``w2`` ``[H, I/2]`` are the dense projections'
            ``preshuffle_mxfp4_weight`` weights (gate rows over up rows),
            read in place; the scales are single-expert N16 banks from
            ``n16_weights.shuffle_shared_expert_scales``. ``I`` must match
            the routed experts and be a multiple of 128. It runs the routed
            experts' SwiGLU, ``swiglu_limit`` included.
        prepared: The quantized tokens and expert grouping of these routes
            (``prepare_gluon_mxfp4_a4w4_moe_routing_gfx950``), filled by an
            earlier launch (a fused router, whose expert ids are all in
            ``[0, E)``), or None to run the prep launch.
        deferred_out: Contiguous BF16 destination in token order, including any
            appended shared expert rows. It must be disjoint from the inputs.
        out: Contiguous BF16 ``[M, H]`` destination of the finalized output
            (``do_finalize`` only), such as producer-direct all-reduce
            memory, or None for a new tensor.

    Returns:
        With ``do_finalize``, the ``[M, H]`` BF16 output (``out`` when
        given): each token's BF16 route outputs times their weights, summed
        in FP32 top-k slot order and rounded to BF16 once, plus the shared
        expert's BF16 output (in FP32, rounded again). Otherwise
        ``(route_outputs, route_weights, None)``: BF16 ``[M * top_k, H]``
        rows in token order (row ``token * top_k + slot``; zero for experts
        outside ``[0, E)``), followed with ``shared`` by the shared expert's
        ``[M, H]`` rows (row ``M * top_k + token``), and the FP32
        ``[M, top_k]`` weights: the ``MoELayer`` deferred contract with every
        row defined.
    """
    if swiglu_limit < 0.0:
        raise ValueError("A4W4 MoE needs a non-negative SwiGLU clamp limit")
    num_tokens, hidden = x.shape
    num_experts, weight_hidden, inter = n16_mxfp4_shape(w13, w13_scale, w2, w2_scale)
    _check_routes(topk_weights, topk_ids, num_tokens)
    if x.dtype != torch.bfloat16:
        raise ValueError("A4W4 MoE requires BF16 activations")
    # Quad-major activation scale words cover 512 K values.
    if weight_hidden != hidden or hidden % 512:
        raise ValueError("A4W4 MoE weights do not match the activation width")
    if shared is not None:
        _check_shared_expert(shared, hidden, inter)
    if out is not None and (
        not do_finalize
        or out.shape != (num_tokens, hidden)
        or out.dtype != torch.bfloat16
        or out.device != x.device
        or not out.is_contiguous()
    ):
        raise ValueError(
            "A4W4 MoE writes a finalized output only into a contiguous BF16 "
            "[tokens, hidden] destination"
        )
    # The stages gather MXFP4 token rows through buffer loads, whose byte
    # offsets are 32-bit; route ids hold the token in 24 bits.
    if num_tokens >= 1 << 24 or num_tokens * hidden // 2 >= 1 << 31:
        raise ValueError(
            "A4W4 MoE token rows too large for 32-bit gather offsets: "
            f"{num_tokens} tokens of width {hidden}"
        )
    device = x.device
    shape = _MoEShape(
        num_tokens=num_tokens,
        top_k=int(topk_ids.shape[1]),
        num_experts=num_experts,
        hidden=hidden,
        inter=inter,
        has_shared=shared is not None,
    )
    if deferred_out is not None:
        if do_finalize:
            raise ValueError("a deferred destination requires uncombined routes")
        routing_inputs = (
            (
                prepared.xq,
                prepared.xs,
                prepared.sorted_ids,
                prepared.panel_experts,
                prepared.num_valid_ids,
                prepared.groups,
                prepared.num_groups,
            )
            if prepared is not None
            else ()
        )
        validate_deferred_out(
            deferred_out,
            rows=shape.num_route_rows,
            width=hidden,
            device=device,
            inputs=(
                x,
                w13,
                w13_scale,
                w2,
                w2_scale,
                topk_weights,
                topk_ids,
                *(shared or ()),
                *routing_inputs,
            ),
        )
    # Check for input overlap before materializing any contiguous copies.
    if x.stride(1) != 1:
        x = x.contiguous()
    topk_ids = topk_ids.contiguous()
    topk_weights = topk_weights.to(torch.float32).contiguous()
    decode = _use_decode_stages(shape.num_routes, num_experts, hidden)
    panel = _route_panel(shape.num_routes, num_experts, hidden, inter)
    if prepared is not None and (
        prepared.num_tokens,
        prepared.top_k,
        prepared.num_experts,
        prepared.hidden,
        prepared.panel,
    ) != (num_tokens, shape.top_k, num_experts, hidden, panel):
        raise ValueError("the prepared A4W4 routing is for another route set")
    # The combine reads each column slice of the route outputs back from
    # the Infinity Cache; a deferred finalize takes them whole.
    n_chunk = (
        _route_column_chunk(shape.num_route_rows, hidden) if do_finalize else hidden
    )
    route_out = deferred_out
    if route_out is None:
        route_out = torch.empty(
            (shape.num_route_rows, n_chunk), dtype=x.dtype, device=device
        )
    if do_finalize and out is None:
        out = torch.empty((num_tokens, hidden), dtype=x.dtype, device=device)
    if num_tokens == 0:
        return out if do_finalize else (route_out, topk_weights, None)

    routing = prepared
    if routing is None and shape.num_routes <= _GROUPED_MAX_ROUTES:
        routing = _grouped_routing(
            num_tokens, hidden, inter, shape.top_k, num_experts, panel, device
        )
        _run_grouped_prep(x, topk_ids, route_out, routing, shape, not do_finalize)
    shared_weights = shared if shared is not None else (w13, w13_scale, w2, w2_scale)
    if decode:
        stage1 = _run_decode_stage1(
            routing,
            w13,
            w13_scale,
            shared_weights[0],
            shared_weights[1],
            shape,
            swiglu_limit,
        )
    else:
        if routing is None:
            sorted_routes = _run_sorted_prep(
                x, topk_ids, route_out, shape, panel, not do_finalize
            )
        else:
            sorted_routes = _SortedRoutes(
                xq=routing.xq,
                xs=routing.xs,
                sorted_ids=routing.sorted_ids,
                sorted_expert_ids=routing.panel_experts,
                num_valid_ids=routing.num_valid_ids,
                padded_rows=routing.padded_rows,
                route_rows=None,
                block_rows=None,
            )
        stage1 = _run_block_stage1(
            sorted_routes,
            w13,
            w13_scale,
            shared_weights[0],
            shared_weights[1],
            shape,
            swiglu_limit,
            deferred=not do_finalize,
        )
    stage2_weights = (w2, w2_scale, shared_weights[2], shared_weights[3])
    if not do_finalize:
        _run_stage2(stage1, stage2_weights, route_out, 0, shape, None)
        return route_out, topk_weights, None
    # With the chunked stage 2 the finalize keeps the chunked sort's routes
    # in their compact order: each chunk's outputs then leave as consecutive
    # rows rather than scattered over the token order (2-4% faster at
    # 2048-3072 tokens). The persistent stage 2 measured no faster that way
    # and keeps the token order.
    route_rows = (
        stage1.route_rows
        if isinstance(stage1, _BlockStage1Output) and not stage1.cfg.s2_persistent
        else None
    )
    for n_start in range(0, hidden, n_chunk):
        _run_stage2(stage1, stage2_weights, route_out, n_start, shape, route_rows)
        _run_combine(route_out, topk_weights, topk_ids, route_rows, out, n_start, shape)
    return out


def _run_grouped_prep(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    route_out: torch.Tensor,
    routing: A4W4PreparedRouting,
    shape: _MoEShape,
    zero_dropped: bool,
) -> None:
    """Quantize the tokens and group their routes into ``routing``."""
    num_tokens, hidden = x.shape
    quant_programs = triton.cdiv(num_tokens, _QUANT_BLOCK_M) * (
        hidden // _QUANT_BLOCK_K
    )
    gluon_mxfp4_a4w4_moe_apply_prep_gfx950[(quant_programs + 1,)](
        x,
        routing.xq,
        routing.xs,
        topk_ids,
        routing.sorted_ids,
        routing.panel_experts,
        routing.num_valid_ids,
        routing.groups,
        routing.num_groups,
        route_out,
        # Chunk counting is off (SORT_CHUNKS=0): unused.
        routing.num_groups,
        num_tokens,
        x.stride(0),
        0,
        K=hidden,
        BLOCK_M=_QUANT_BLOCK_M,
        BLOCK_K=_QUANT_BLOCK_K,
        GROUP_ROUTES=True,
        SORT_CHUNKS=0,
        ZERO_DROPPED=zero_dropped,
        E=shape.num_experts,
        TOP_K=shape.top_k,
        PANEL=routing.panel,
        # Power-of-two route blocks share compilations.
        ROUTE_BLOCK=routing.route_block,
        # The grouping's LDS counters fill whole 64-lane rows.
        EXPERT_PAD=routing.expert_pad,
        BLOCK_VIEW=routing.block_view,
        num_warps=_PREP_WARPS,
        **extern_compile_options(),
    )


def _run_sorted_prep(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    route_out: torch.Tensor,
    shape: _MoEShape,
    block_m: int,
    zero_dropped: bool,
) -> _SortedRoutes:
    """Quantize the tokens and sort the routes into ``block_m``-row expert
    blocks: the quantization launch also counts ``_SORT_CHUNKS`` chunks of
    routes per expert, then ``gluon_mxfp4_a4w4_moe_apply_sort_gfx950`` places
    them."""
    num_tokens, hidden = x.shape
    device = x.device
    num_routes = shape.num_routes
    num_experts = shape.num_experts
    # Each routed expert pads its routes to whole blocks.
    padded_rows = num_routes + min(num_experts, num_routes) * (block_m - 1)
    sorted_ids = torch.empty((padded_rows,), dtype=torch.int32, device=device)
    sorted_expert_ids = torch.empty(
        (triton.cdiv(padded_rows, block_m),), dtype=torch.int32, device=device
    )
    num_valid_ids = torch.empty((1,), dtype=torch.int32, device=device)
    route_rows = torch.empty((num_routes,), dtype=torch.int32, device=device)
    block_rows = torch.empty_like(sorted_expert_ids)
    chunk_counts = torch.empty(
        (_SORT_CHUNKS.value, num_experts), dtype=torch.int32, device=device
    )
    # Whole 256-route steps of the counting and placing programs.
    chunk_routes = triton.cdiv(triton.cdiv(num_routes, _SORT_CHUNKS.value), 256) * 256
    expert_pad = max(64, triton.next_power_of_2(num_experts))
    xq = torch.empty((num_tokens, hidden // 2), dtype=torch.uint8, device=device)
    xs = torch.empty((num_tokens, hidden // 32), dtype=torch.uint8, device=device)
    quant_programs = triton.cdiv(num_tokens, _QUANT_BLOCK_M) * (
        hidden // _QUANT_BLOCK_K
    )
    # Without the grouping its arguments are unused placeholders.
    gluon_mxfp4_a4w4_moe_apply_prep_gfx950[(_SORT_CHUNKS.value + quant_programs,)](
        x,
        xq,
        xs,
        topk_ids,
        sorted_ids,
        sorted_expert_ids,
        num_valid_ids,
        sorted_ids,
        num_valid_ids,
        route_out,
        chunk_counts,
        num_tokens,
        x.stride(0),
        chunk_routes,
        K=hidden,
        BLOCK_M=_QUANT_BLOCK_M,
        BLOCK_K=_QUANT_BLOCK_K,
        GROUP_ROUTES=False,
        SORT_CHUNKS=_SORT_CHUNKS.value,
        ZERO_DROPPED=zero_dropped,
        E=num_experts,
        TOP_K=shape.top_k,
        PANEL=block_m,
        ROUTE_BLOCK=64 * _PREP_WARPS,
        EXPERT_PAD=expert_pad,
        # Grouping is off (GROUP_ROUTES=False): unused.
        BLOCK_VIEW=False,
        num_warps=_PREP_WARPS,
        **extern_compile_options(),
    )
    gluon_mxfp4_a4w4_moe_apply_sort_gfx950[(_SORT_CHUNKS.value,)](
        topk_ids,
        chunk_counts,
        sorted_ids,
        sorted_expert_ids,
        num_valid_ids,
        route_rows,
        block_rows,
        num_tokens,
        num_routes,
        chunk_routes,
        E=num_experts,
        TOP_K=shape.top_k,
        BLOCK_M=block_m,
        EXPERT_PAD=expert_pad,
        num_warps=_PREP_WARPS,
        **extern_compile_options(),
    )
    return _SortedRoutes(
        xq=xq,
        xs=xs,
        sorted_ids=sorted_ids,
        sorted_expert_ids=sorted_expert_ids,
        num_valid_ids=num_valid_ids,
        padded_rows=padded_rows,
        route_rows=route_rows,
        block_rows=block_rows,
    )


def _run_decode_stage1(
    routing: A4W4PreparedRouting,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    shared_w13: torch.Tensor,
    shared_s13: torch.Tensor,
    shape: _MoEShape,
    swiglu_limit: float,
) -> _DecodeStage1Output:
    """The decode stage 1 over grouped routes."""
    num_tokens, hidden = shape.num_tokens, shape.hidden
    device = routing.xq.device
    cfg = _decode_config(
        shape.num_routes, shape.num_experts, hidden, shape.inter, _num_cus(device)
    )
    # Rows of both stages: the shared expert's, then the grouped ones.
    tile = _DECODE_TILE.value
    shared_rows = triton.cdiv(num_tokens, tile) * tile if shape.has_shared else 0
    total_rows = shared_rows + routing.padded_rows
    iq = torch.empty((total_rows, shape.inter // 2), dtype=torch.uint8, device=device)
    i_s = torch.empty((total_rows, shape.inter // 32), dtype=torch.uint8, device=device)
    if cfg.s1_resident:
        num_groups = int(routing.groups.shape[0]) + (
            triton.cdiv(num_tokens, _SHARED_GROUP_ROUTES.value)
            if shape.has_shared
            else 0
        )
        gluon_mxfp4_a4w4_moe_apply_decode_stage1_gfx950[
            (num_groups * (shape.inter // cfg.s1_block_n),)
        ](
            routing.xq,
            routing.xs,
            w13,
            w13_scale,
            shared_w13,
            shared_s13,
            routing.sorted_ids,
            routing.groups,
            routing.num_groups,
            iq,
            i_s,
            num_tokens,
            E=shape.num_experts,
            TOP_K=shape.top_k,
            H=hidden,
            I=shape.inter,
            BLOCK_N=cfg.s1_block_n,
            WARPS_N=cfg.s1_warps_n,
            HAS_SHARED=shape.has_shared,
            SWIGLU_LIMIT=float(swiglu_limit),
            num_warps=cfg.s1_warps_n,
        )
    else:
        gluon_mxfp4_a4w4_moe_apply_stage1_gfx950[
            (triton.cdiv(total_rows, tile) * (shape.inter // cfg.s1_block_n),)
        ](
            routing.xq,
            routing.xs,
            w13,
            w13_scale,
            shared_w13,
            shared_s13,
            routing.sorted_ids,
            routing.panel_experts,
            routing.num_valid_ids,
            iq,
            i_s,
            # Chunking is off (CHUNK_BLOCKS=0): unused.
            routing.groups,
            routing.num_groups,
            num_tokens,
            E=shape.num_experts,
            TOP_K=shape.top_k,
            H=hidden,
            I=shape.inter,
            BLOCK_M=tile,
            BLOCK_N=cfg.s1_block_n,
            WARPS_M=1,
            WARPS_N=cfg.s1_warps_n,
            A_VIA_LDS=False,
            PREFETCH=cfg.s1_prefetch,
            # Decode stages stream each expert's weights once; spreading
            # the streams over all XCDs is faster than sharing L2.
            NUM_XCDS=1,
            HAS_SHARED=shape.has_shared,
            WEIGHT_CACHE=".cg",
            CHUNK_BLOCKS=0,
            NUM_SORT_BLOCKS=64 * 4,
            SWIGLU_LIMIT=float(swiglu_limit),
            num_warps=cfg.s1_warps_n,
        )
    return _DecodeStage1Output(
        iq=iq,
        i_s=i_s,
        sorted_ids=routing.sorted_ids,
        groups=routing.groups,
        num_groups=routing.num_groups,
        cfg=cfg,
    )


def _run_block_stage1(
    routes: _SortedRoutes,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    shared_w13: torch.Tensor,
    shared_s13: torch.Tensor,
    shape: _MoEShape,
    swiglu_limit: float,
    *,
    deferred: bool,
) -> _BlockStage1Output:
    """The block-tiled stage 1 over sorted routes."""
    num_tokens, hidden = shape.num_tokens, shape.hidden
    device = routes.xq.device
    # Above 48 routes per expert this shape runs faster without chunking.
    # These partial prefills also reuse the full prefill's stage 1 instead
    # of compiling a larger chunk sort when the block bound exceeds 512.
    early_persistent = (
        deferred
        and not shape.has_shared
        and (hidden, shape.inter) == (4096, 1024)
        and (shape.num_experts, shape.top_k) == (256, 8)
        and shape.num_routes > 48 * shape.num_experts
    )
    cfg = _select_config(
        shape.num_routes,
        shape.num_experts,
        shape.inter,
        early_persistent=early_persistent,
    )
    # Rows of both stages: the shared expert's blocks, then the sorted ones.
    shared_rows = (
        triton.cdiv(num_tokens, cfg.block_m) * cfg.block_m if shape.has_shared else 0
    )
    total_rows = shared_rows + routes.padded_rows
    num_blocks = triton.cdiv(total_rows, cfg.block_m)
    # Stage 2 reads the intermediate rows through buffer loads (32-bit byte
    # offsets).
    if total_rows * shape.inter // 2 >= 1 << 31:
        raise ValueError(
            f"A4W4 MoE intermediate of {total_rows} rows too large for 32-bit "
            "gather offsets"
        )
    iq = torch.empty((total_rows, shape.inter // 2), dtype=torch.uint8, device=device)
    i_s = torch.empty((total_rows, shape.inter // 32), dtype=torch.uint8, device=device)
    # Chunked down GEMM: one extra stage-1 program splits the blocks into
    # runs of at most chunk_blocks blocks of one expert. Each expert (and
    # the shared one) adds at most one partial chunk; whole rounds of XCDs
    # let every stage-2 program decode to a chunk slot.
    chunk_blocks = 0 if cfg.s2_persistent else cfg.s2_chunk_rows // cfg.block_m
    if chunk_blocks:
        max_chunks = triton.cdiv(num_blocks, chunk_blocks) + min(
            shape.num_experts, shape.num_routes
        )
        max_chunks += int(shape.has_shared)
        max_chunks = triton.cdiv(max_chunks, cfg.num_xcds) * cfg.num_xcds
    else:
        max_chunks = 1
    chunks = torch.empty((max_chunks, 4), dtype=torch.int32, device=device)
    num_chunks = torch.empty((1,), dtype=torch.int32, device=device)
    # Power-of-two block bounds share compilations; without chunking the
    # bound is unused and fixed.
    num_sort_blocks = (
        max(64 * 4, triton.next_power_of_2(num_blocks)) if chunk_blocks else 64 * 4
    )
    gluon_mxfp4_a4w4_moe_apply_stage1_gfx950[
        (num_blocks * (shape.inter // cfg.s1_block_n) + int(chunk_blocks > 0),)
    ](
        routes.xq,
        routes.xs,
        w13,
        w13_scale,
        shared_w13,
        shared_s13,
        routes.sorted_ids,
        routes.sorted_expert_ids,
        routes.num_valid_ids,
        iq,
        i_s,
        chunks,
        num_chunks,
        num_tokens,
        E=shape.num_experts,
        TOP_K=shape.top_k,
        H=hidden,
        I=shape.inter,
        BLOCK_M=cfg.block_m,
        BLOCK_N=cfg.s1_block_n,
        WARPS_M=cfg.s1_warps_m,
        WARPS_N=cfg.s1_warps_n,
        A_VIA_LDS=cfg.s1_a_via_lds,
        PREFETCH=cfg.s1_prefetch,
        NUM_XCDS=cfg.num_xcds,
        HAS_SHARED=shape.has_shared,
        WEIGHT_CACHE=cfg.s1_weight_cache,
        CHUNK_BLOCKS=chunk_blocks,
        NUM_SORT_BLOCKS=num_sort_blocks,
        SWIGLU_LIMIT=float(swiglu_limit),
        num_warps=cfg.s1_warps_m * cfg.s1_warps_n,
    )
    return _BlockStage1Output(
        iq=iq,
        i_s=i_s,
        sorted_ids=routes.sorted_ids,
        sorted_expert_ids=routes.sorted_expert_ids,
        num_valid_ids=routes.num_valid_ids,
        chunks=chunks,
        num_chunks=num_chunks,
        cfg=cfg,
        num_blocks=num_blocks,
        route_rows=routes.route_rows,
        block_rows=routes.block_rows,
    )


def _run_stage2(
    stage1: _DecodeStage1Output | _BlockStage1Output,
    weights: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    route_out: torch.Tensor,
    n_start: int,
    shape: _MoEShape,
    route_rows: torch.Tensor | None,
) -> None:
    """Stage 2 for output columns ``[n_start, n_start + route_out width)``.

    Writes those columns of every route's BF16 output into ``route_out``:
    at row ``token * top_k + slot``, or with ``route_rows`` (the chunked
    sort's, chunked stage 2 only) at the route's row in the sort's compact
    order.
    ``weights`` is ``(w2, w2_scale, shared_w2, shared_w2_scale)``; the shared
    ones are unread without a shared expert.
    """
    w2, w2_scale, shared_w2, shared_s2 = weights
    n_chunk = int(route_out.shape[1])
    common = dict(
        E=shape.num_experts,
        TOP_K=shape.top_k,
        H=shape.hidden,
        I=shape.inter,
        N_CHUNK=n_chunk,
        HAS_SHARED=shape.has_shared,
    )
    if isinstance(stage1, _DecodeStage1Output):
        cfg = stage1.cfg
        num_groups = int(stage1.groups.shape[0]) + (
            triton.cdiv(shape.num_tokens, _SHARED_GROUP_ROUTES.value)
            if shape.has_shared
            else 0
        )
        gluon_mxfp4_a4w4_moe_apply_decode_stage2_gfx950[
            (num_groups * (n_chunk // cfg.s2_block_n),)
        ](
            stage1.iq,
            stage1.i_s,
            w2,
            w2_scale,
            shared_w2,
            shared_s2,
            stage1.sorted_ids,
            stage1.groups,
            stage1.num_groups,
            route_out,
            shape.num_tokens,
            n_start,
            BLOCK_N=cfg.s2_block_n,
            WARPS_N=cfg.s2_warps_n,
            W2_SCALE_CACHE=cfg.s2_scale_cache,
            num_warps=cfg.s2_warps_n,
            **common,
        )
        return
    cfg = stage1.cfg
    if cfg.s2_persistent:
        if route_rows is not None:
            raise ValueError("the persistent stage 2 writes token-order route rows")
        num_n = n_chunk // cfg.s2_block_n
        num_cus = torch.cuda.get_device_properties(
            route_out.device
        ).multi_processor_count
        # Ranges over the worst-case blocks; ranges past the valid blocks exit.
        num_ranges = max(
            1, min(stage1.num_blocks, num_cus * cfg.s2_programs_per_cu // num_n)
        )
        gluon_mxfp4_a4w4_moe_apply_stage2_persistent_gfx950[(num_ranges * num_n,)](
            stage1.iq,
            stage1.i_s,
            w2,
            w2_scale,
            shared_w2,
            shared_s2,
            stage1.sorted_ids,
            stage1.sorted_expert_ids,
            stage1.num_valid_ids,
            route_out,
            shape.num_tokens,
            n_start,
            num_ranges,
            BLOCK_M=cfg.block_m,
            BLOCK_N=cfg.s2_block_n,
            WARPS_M=cfg.s2_warps_m,
            WARPS_N=cfg.s2_warps_n,
            A_STAGES=cfg.s2_a_stages,
            W2_CACHE=cfg.s2_weight_cache,
            num_warps=cfg.s2_warps_m * cfg.s2_warps_n,
            # The default scheduler exceeds 256 registers, halving occupancy;
            # iterative-ilp stays within them.
            llvm_fn_attrs="amdgpu-sched-strategy=iterative-ilp",
            **common,
        )
        return
    num_n = n_chunk // cfg.s2_block_n
    gluon_mxfp4_a4w4_moe_apply_stage2_gfx950[(int(stage1.chunks.shape[0]) * num_n,)](
        stage1.iq,
        stage1.i_s,
        w2,
        w2_scale,
        shared_w2,
        shared_s2,
        stage1.sorted_ids,
        stage1.chunks,
        stage1.num_chunks,
        # Unread without route_rows (SORTED_OUT=False).
        stage1.chunks if route_rows is None else stage1.block_rows,
        route_out,
        shape.num_tokens,
        n_start,
        BLOCK_N=cfg.s2_block_n,
        WARPS_N=cfg.s2_warps_n,
        SORT_BLOCK=cfg.block_m,
        CHUNK_BLOCKS=cfg.s2_chunk_rows // cfg.block_m,
        NUM_XCDS=cfg.num_xcds,
        SORTED_OUT=route_rows is not None,
        W2_CACHE=cfg.s2_weight_cache,
        num_warps=cfg.s2_warps_n,
        **common,
    )


def _run_combine(
    route_out: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    route_rows: torch.Tensor | None,
    out: torch.Tensor,
    n_start: int,
    shape: _MoEShape,
) -> None:
    """Combine the route outputs of columns ``[n_start, n_start + width)``.

    ``route_out`` holds those columns of every route, at the rows
    ``_run_stage2`` wrote with the same ``route_rows``; ``topk_weights`` is
    contiguous FP32 and ``topk_ids`` contiguous.
    """
    n_chunk = int(route_out.shape[1])
    combine_block_m = 4
    combine_block_n = 512
    gluon_mxfp4_a4w4_moe_apply_combine_gfx950[
        (triton.cdiv(shape.num_tokens, combine_block_m), n_chunk // combine_block_n)
    ](
        route_out,
        topk_weights,
        topk_ids,
        # Unread without route_rows (SORTED_OUT=False).
        topk_ids if route_rows is None else route_rows,
        out,
        shape.num_tokens,
        n_start,
        E=shape.num_experts,
        TOP_K=shape.top_k,
        H=shape.hidden,
        N_CHUNK=n_chunk,
        BLOCK_M=combine_block_m,
        BLOCK_N=combine_block_n,
        HAS_SHARED=shape.has_shared,
        SORTED_OUT=route_rows is not None,
        num_warps=4,
    )
