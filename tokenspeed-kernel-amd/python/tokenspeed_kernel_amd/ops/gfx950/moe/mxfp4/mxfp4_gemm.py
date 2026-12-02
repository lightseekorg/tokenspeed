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
   sets (up to ``_DECODE_MAX_ROUTES``) one extra program groups the routes
   by expert; larger sets use ``gluon_moe_sorting`` before it, and one
   extra program splits its blocks into the down GEMM's chunks.
2. ``..._stage1`` gathers each block's tokens, runs the gate/up GEMM, applies
   ``SiLU(gate) * up`` and requantizes the intermediate to MXFP4 in
   sorted-route order.
3. ``..._stage2`` runs the down GEMM and writes BF16 per-route outputs.
4. ``..._combine`` reduces each token's routes in FP32 top-k slot order.

Decode route sets run ``..._decode_stage1`` / ``..._decode_stage2``: one
program per (expert group, N tile) first issues the loads of its weight
fragments over the whole K, so every expert's weights are read once and all
of them are in flight together, then runs the group's routes 16 at a time
against them. Larger sets (prefill) run a block-tiled gate/up GEMM whose
32- or 64-route blocks share activations through LDS, and a down GEMM that
holds 512 W2 columns in registers over chunks of up to 512 sorted rows of
one expert. Both produce the same bits.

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

from dataclasses import dataclass

import torch
from tokenspeed_kernel_amd._extern import (
    extern_compile_options,
    shared_load_i32_masked,
    shared_store_i32_masked,
)
from tokenspeed_kernel_amd._triton import cdna4_async_copy, gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.moe_sorting import gluon_moe_sorting
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.n16_weights import (
    _n16_weight_offset,
    _n32_scale_offset,
    n16_mxfp4_shape,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.quantize_gluon import (
    _mxfp4_quantize_tile_impl,
    scaled_downcast_layout,
)

_MXFP4_BLOCK = gl.constexpr(32)
# gfx950 (MI350/MI355) dispatches workgroups round-robin over 8 XCDs.
_NUM_XCDS = 8
# Route sets up to this size take the decode stages, grouped by one
# program of the quantization launch. They also beat the block stages on
# small prefill chunks (512 tokens: 15-25% on MI350X); from about 1024
# tokens the block stages win.
_DECODE_MAX_ROUTES = 8192
# Waves of the quantization launch (and of its route grouping program).
_PREP_WARPS = 4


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
def _xcd_local_pid(NUM_XCDS: gl.constexpr):
    """Renumber programs so consecutive ids run on one XCD (and its L2).

    Workgroups are dispatched round-robin over the XCDs; renumbering keeps
    the programs that share a route block's activations and an expert's
    weights on the same L2.
    """
    pid = gl.program_id(0)
    if NUM_XCDS == 1:
        return pid
    num_pids = gl.num_programs(0)
    per_xcd = num_pids // NUM_XCDS
    xcd = pid % NUM_XCDS
    # The first ``num_pids % NUM_XCDS`` XCDs run one extra program.
    extra = num_pids - per_xcd * NUM_XCDS
    return xcd * per_xcd + gl.minimum(xcd, extra) + pid // NUM_XCDS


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
    groups_ptr,
    num_groups_ptr,
    num_routes,
    E: gl.constexpr,
    TOP_K: gl.constexpr,
    NUM_CHUNKS: gl.constexpr,
    EXPERT_PAD: gl.constexpr,
):
    """Group up to ``NUM_CHUNKS * 64 * num_warps`` routes by expert.

    Each routed expert's routes get ``ceil(count / 16) * 16`` consecutive
    rows of ``sorted_ids`` (``(slot << 24) | token``; rows past the count
    are left unwritten) and form one group: ``groups[g] = (first row, route
    count, expert, 0)``. ``num_groups[0]`` holds the group count.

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
    layout: gl.constexpr = gl.BlockedLayout([1], [64], [W], [0])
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
    # loads could not move above.
    lane = gl.arange(0, CHUNK, layout=layout)
    loaded = ()
    for j in gl.static_range(NUM_CHUNKS):
        route = j * CHUNK + lane
        loaded += (
            gl.load(topk_ids_ptr + route, mask=route < num_routes, other=E).to(
                gl.int32
            ),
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
    rows = (count + 15) // 16 * 16
    row_start = gl.cumsum(rows, 0) - rows
    gl.barrier()
    shared_store_i32_masked(_lds_address(lds), expert, row_start, every)

    # Experts with more than one 16-route tile run longest: number them
    # first, so they start first and do not trail the stage launches.
    multi = (count > 16).to(gl.int32)
    single = (count > 0).to(gl.int32) - multi
    group = gl.where(
        count > 16,
        gl.cumsum(multi, 0) - multi,
        gl.sum(multi, 0) + gl.cumsum(single, 0) - single,
    )
    gl.store(num_groups_ptr, gl.sum(multi + single, 0))
    desc = groups_ptr + group * 4
    gl.store(desc, row_start, mask=count > 0)
    gl.store(desc + 1, count, mask=count > 0)
    gl.store(desc + 2, expert, mask=count > 0)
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


def _prep_launch_metadata(grid, kernel, args):
    m = args["M"]
    k = args["K"]
    # BF16 rows in, E2M1 rows and scales out; grouping reads the top-k IDs
    # and writes one sorted row per route.
    routes = m * args["TOP_K"] if args["GROUP_ROUTES"] else 0
    return {
        "name": kernel.name,
        "bytes": m * k * 2 + m * (k // 2 + k // 32) + routes * 8,
    }


@gluon.jit(launch_metadata=_prep_launch_metadata, do_not_specialize=("M",))
def gluon_mxfp4_a4w4_moe_apply_prep_gfx950(
    x_ptr,
    xq_ptr,
    xs_ptr,
    topk_ids_ptr,
    sorted_ids_ptr,
    groups_ptr,
    num_groups_ptr,
    sorted_expert_ids_ptr,
    num_valid_ids_ptr,
    chunks_ptr,
    num_chunks_ptr,
    route_out_ptr,
    M,
    stride_xm,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_K: gl.constexpr,
    GROUP_ROUTES: gl.constexpr,
    E: gl.constexpr,
    TOP_K: gl.constexpr,
    ROUTE_BLOCK: gl.constexpr,
    EXPERT_PAD: gl.constexpr,
    CHUNK_BLOCKS: gl.constexpr,
    NUM_SORT_BLOCKS: gl.constexpr,
    SORT_BLOCK: gl.constexpr,
):
    """Quantize BF16 rows ``[M, K]`` to packed E2M1 and quad-major scales,
    and zero the per-route output rows (``route_out``, ``[M * TOP_K, K]``) of
    routes to experts outside ``[0, E)``.

    One extra program prepares the stages' work list, saving them a
    launch: with ``GROUP_ROUTES`` the last program groups the routes by
    expert for the decode stages (``_group_routes_one_program``); with
    ``CHUNK_BLOCKS`` the first program splits the block sort into the down
    GEMM's chunks (``_chunk_blocks_one_program``), first so that it starts
    before the thousands of quantization programs of a long prefill.
    """
    pid = gl.program_id(0)
    if CHUNK_BLOCKS > 0:
        pid -= 1
        if pid < 0:
            _chunk_blocks_one_program(
                sorted_expert_ids_ptr,
                num_valid_ids_ptr,
                chunks_ptr,
                num_chunks_ptr,
                NUM_SORT_BLOCKS,
                SORT_BLOCK,
                CHUNK_BLOCKS,
            )
            return
    if GROUP_ROUTES:
        if pid == gl.num_programs(0) - 1:
            _group_routes_one_program(
                topk_ids_ptr,
                sorted_ids_ptr,
                groups_ptr,
                num_groups_ptr,
                M * TOP_K,
                E,
                TOP_K,
                ROUTE_BLOCK // (64 * gl.num_warps()),
                EXPERT_PAD,
            )
            return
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
    # Routes to experts outside [0, E) are never computed; their per-route
    # output rows hold zeros, so every row of the deferred output is defined.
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
def _stage1_load_b(
    kt, w_expert, ws_expert, b_off, bs_off, UP_OFF: gl.constexpr, CACHE: gl.constexpr
):
    """Load W13 gate/up fragments and scale words of 256-wide K step ``kt``.

    ``CACHE`` is the weight loads' cache modifier: the decode stages read
    each expert's weights once and stream them non-temporally (``.cg``);
    the block stages re-read them for every block of the expert and keep
    the default policy, which lets L2 serve the re-reads.
    """
    g0 = gl.amd.cdna4.buffer_load(w_expert, b_off + kt * 2048, cache=CACHE)
    g1 = gl.amd.cdna4.buffer_load(w_expert, b_off + (kt * 2048 + 1024), cache=CACHE)
    u0 = gl.amd.cdna4.buffer_load(w_expert, b_off + (UP_OFF + kt * 2048), cache=CACHE)
    u1 = gl.amd.cdna4.buffer_load(
        w_expert, b_off + (UP_OFF + kt * 2048 + 1024), cache=CACHE
    )
    # One word holds this step's gate/up scales for both MFMA K steps.
    words = gl.amd.cdna4.buffer_load(ws_expert, bs_off + kt * 64)
    return g0, g1, u0, u1, words


@gluon.jit
def _stage1_issue_a(kt, xq_ptr, a_off, smem, A_VIA_LDS: gl.constexpr):
    """Start fetching the activations of 256-wide K step ``kt``.

    Via LDS this starts an async copy into ``smem`` and returns nothing;
    otherwise it returns both 128-K MFMA operands, loaded into registers.
    """
    if A_VIA_LDS:
        cdna4_async_copy.buffer_load_to_shared(smem, xq_ptr, a_off + kt * 128)
        cdna4_async_copy.commit_group()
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


def _stage1_launch_metadata(grid, kernel, args):
    routes = args["M"] * args["TOP_K"]
    h = args["H"]
    i = args["I"]
    experts = min(args["E"], routes)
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
    sorted_ids_ptr,
    sorted_expert_ids_ptr,
    num_valid_ids_ptr,
    out_q_ptr,
    out_s_ptr,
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
    SWIGLU_LIMIT: gl.constexpr,
):
    """Gate/up GEMM + SiLU-and-mul + MXFP4 requant for one route block.

    A positive ``SWIGLU_LIMIT`` clamps the BF16-rounded projections before
    ``SiLU(gate) * up``: ``gate = min(gate, limit)`` and
    ``up = clamp(up, -limit, limit)`` (GLM-5.3-Flash: 10.0); 0 keeps the
    unclamped activation. The limit is fixed per model, so it is compiled in.

    Program ``(block, n)`` computes intermediate columns
    ``[n * BLOCK_N, (n + 1) * BLOCK_N)`` for the ``BLOCK_M`` sorted routes of
    one expert and writes them in sorted-route order. Waves load their W13
    fragments straight into registers. ``A_VIA_LDS`` stages the gathered
    activations through an LDS ring (async copies) so the ``WARPS_N`` waves
    share them; otherwise each wave loads its activation fragments directly,
    which is cheaper for the few rows of a decode block. ``PREFETCH`` 256-K
    steps stay in flight.
    """
    # Quad-major activation scale words cover 512 K values.
    gl.static_assert(H % 512 == 0)
    gl.static_assert(I % BLOCK_N == 0)
    gl.static_assert(BLOCK_N % _MXFP4_BLOCK == 0)
    NUM_N: gl.constexpr = I // BLOCK_N
    H_PK: gl.constexpr = H // 2
    H_SC: gl.constexpr = H // _MXFP4_BLOCK
    NUM_K: gl.constexpr = H // 256

    pid = _xcd_local_pid(NUM_XCDS)
    pid_m = pid // NUM_N
    pid_n = pid % NUM_N
    num_valid = gl.load(num_valid_ids_ptr)
    if pid_m * BLOCK_M >= num_valid:
        return
    expert = gl.load(sorted_expert_ids_ptr + pid_m)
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
    tok_a = gl.load(
        sorted_ids_ptr + row0 + gl.arange(0, BLOCK_M, gl.SliceLayout(1, a_l))
    )
    tok_a = (tok_a & 0xFFFFFF).to(gl.int32)
    a_off = (
        gl.where(tok_a < M, tok_a, 0)[:, None] * H_PK
        + gl.arange(0, A_COLS, gl.SliceLayout(0, a_l))[None, :]
    )
    # Quad-major activation scales: word (token, quad, j) holds the scales
    # of 128-K steps 4j .. 4j + 3, i.e. of 256-K steps 2j and 2j + 1.
    tok_s = gl.load(
        sorted_ids_ptr + row0 + gl.arange(0, BLOCK_M, gl.SliceLayout(1, a_scale_l))
    )
    tok_s = (tok_s & 0xFFFFFF).to(gl.int32)
    xs_words = xs_ptr.to(gl.pointer_type(gl.uint32))
    as_off = gl.where(tok_s < M, tok_s, 0)[:, None] * (H_SC // 4) + gl.arange(
        0, 4, gl.SliceLayout(0, a_scale_l)
    )[None, :] * (H_SC // 16)

    # N16 W13: 16-row group 2j holds gate rows [16j, 16j + 16), 2j + 1 the
    # matching up rows.
    w_expert = w_ptr + expert.to(gl.int64) * (2 * I * H_PK)
    bn = pid_n * BLOCK_N + gl.arange(0, BLOCK_N, gl.SliceLayout(0, dot_b))
    bk = gl.arange(0, 64, gl.SliceLayout(1, dot_b))
    b_off = _n16_weight_offset(
        bn[None, :] + (bn[None, :] // 16) * 16, bk[:, None], H_PK
    )
    # N16 W13 scale words: [i16, K / 256, lane quad, n % 16] holding bytes
    # (gate, up) x (first, second MFMA K step).
    ws_expert = ws_ptr.to(gl.pointer_type(gl.uint32)) + expert.to(gl.int64) * (
        2 * I * H_SC // 4
    )
    bsn = pid_n * BLOCK_N + gl.arange(0, BLOCK_N, gl.SliceLayout(1, b_scale_l))
    bsq = gl.arange(0, 4, gl.SliceLayout(0, b_scale_l))
    bs_off = (bsn[:, None] // 16) * (NUM_K * 64) + bsq[None, :] * 16 + bsn[:, None] % 16

    gate = gl.zeros((BLOCK_M, BLOCK_N), gl.float32, mfma)
    up = gl.zeros((BLOCK_M, BLOCK_N), gl.float32, mfma)
    SLOTS: gl.constexpr = PREFETCH + 1
    bufs_a = ()
    bufs_b = ()
    bufs_s = ()
    for kt in gl.static_range(PREFETCH):
        slot = smem.index(kt) if A_VIA_LDS else smem
        bufs_a += _stage1_issue_a(kt, xq_ptr, a_off, slot, A_VIA_LDS)
        bufs_b += (
            _stage1_load_b(kt, w_expert, ws_expert, b_off, bs_off, H_PK * 16, ""),
        )
        if kt % 2 == 0:
            bufs_s += (gl.amd.cdna4.buffer_load(xs_words, as_off + kt // 2),)
    for kt in gl.static_range(NUM_K):
        if kt + PREFETCH < NUM_K:
            slot = smem.index((kt + PREFETCH) % SLOTS) if A_VIA_LDS else smem
            bufs_a += _stage1_issue_a(kt + PREFETCH, xq_ptr, a_off, slot, A_VIA_LDS)
            bufs_b += (
                _stage1_load_b(
                    kt + PREFETCH, w_expert, ws_expert, b_off, bs_off, H_PK * 16, ""
                ),
            )
            if (kt + PREFETCH) % 2 == 0:
                bufs_s += (
                    gl.amd.cdna4.buffer_load(xs_words, as_off + (kt + PREFETCH) // 2),
                )
        if A_VIA_LDS:
            # Copies issued after step kt's may stay outstanding.
            cdna4_async_copy.wait_group(min(PREFETCH, NUM_K - 1 - kt))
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

    # SiLU(gate) * up with the BF16 roundings of the portable reference.
    gate = gate.to(gl.bfloat16).to(gl.float32)
    up = up.to(gl.bfloat16).to(gl.float32)
    if SWIGLU_LIMIT > 0.0:
        gate = gl.minimum(gate, SWIGLU_LIMIT)
        up = gl.clamp(up, -SWIGLU_LIMIT, SWIGLU_LIMIT)
    silu = (gate / (1.0 + gl.exp(-gate))).to(gl.bfloat16).to(gl.float32)
    act = (silu * up).to(gl.bfloat16).to(gl.float32)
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
        False,
    )


def _stage2_launch_metadata(grid, kernel, args):
    routes = args["M"] * args["TOP_K"]
    h = args["H"]
    i = args["I"]
    experts = min(args["E"], routes)
    weight_bytes = experts * h * (i // 2 + i // 32)
    act_bytes = routes * (i // 2 + i // 32 + 2 * h)
    return {
        "name": kernel.name,
        "flops": 2 * routes * h * i,
        "bytes": weight_bytes + act_bytes,
    }


@gluon.jit
def _max_combine(a, b):
    return gl.maximum(a, b)


@gluon.jit
def _min_combine(a, b):
    return gl.minimum(a, b)


@gluon.jit
def _chunk_blocks_one_program(
    sorted_expert_ids_ptr,
    num_valid_ids_ptr,
    chunks_ptr,
    num_chunks_ptr,
    NB: gl.constexpr,
    SORT_BLOCK: gl.constexpr,
    CHUNK_BLOCKS: gl.constexpr,
):
    """Split the sorted route blocks into chunks of at most ``CHUNK_BLOCKS``
    consecutive blocks of one expert, for the block-path down GEMM.

    ``chunks[c] = (first block, block count, expert, 0)`` and
    ``num_chunks[0]`` the chunk count. ``NB`` (a power of two) bounds the
    block count.
    """
    W: gl.constexpr = gl.num_warps()
    layout: gl.constexpr = gl.BlockedLayout([NB // (64 * W)], [64], [W], [0])
    b = gl.arange(0, NB, layout)
    num_blocks = (gl.load(num_valid_ids_ptr) + SORT_BLOCK - 1) // SORT_BLOCK
    valid = b < num_blocks
    e = gl.load(sorted_expert_ids_ptr + b, mask=valid, other=-1)
    e_prev = gl.load(sorted_expert_ids_ptr + b - 1, mask=valid & (b > 0), other=-1)
    e_next = gl.load(sorted_expert_ids_ptr + b + 1, mask=b + 1 < num_blocks, other=-1)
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
def _stage2_load_chunk_tile(
    row0,
    iq_ptr,
    is_ptr,
    sorted_ids_ptr,
    I: gl.constexpr,
    BLOCK_N: gl.constexpr,
    WARPS_N: gl.constexpr,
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
    a_bufs = ()
    for kt in gl.static_range(gl.cdiv(I, 128)):
        a = gl.amd.cdna4.buffer_load(
            iq_ptr,
            a_off + kt * 64,
            mask=(ak + kt * 64 < I_PK)[None, :] & (am >= 0)[:, None],
            other=0,
        )
        a_s = gl.amd.cdna4.buffer_load(
            is_ptr,
            as_off + kt * 4,
            mask=(ask + kt * 4 < I_SC)[None, :] & (asm >= 0)[:, None],
            other=127,
        )
        a_bufs += ((a, a_s),)
    cm = gl.arange(0, 16, gl.SliceLayout(1, mfma))
    ids = gl.amd.cdna4.buffer_load(sorted_ids_ptr, row0 + cm)
    return a_bufs, ids


@gluon.jit(launch_metadata=_stage2_launch_metadata, do_not_specialize=("M",))
def gluon_mxfp4_a4w4_moe_apply_stage2_gfx950(
    iq_ptr,
    is_ptr,
    w_ptr,
    ws_ptr,
    sorted_ids_ptr,
    chunks_ptr,
    num_chunks_ptr,
    route_out_ptr,
    M,
    E: gl.constexpr,
    TOP_K: gl.constexpr,
    H: gl.constexpr,
    I: gl.constexpr,
    BLOCK_N: gl.constexpr,
    WARPS_N: gl.constexpr,
    SORT_BLOCK: gl.constexpr,
    CHUNK_BLOCKS: gl.constexpr,
    NUM_XCDS: gl.constexpr,
):
    """Down GEMM for one chunk of an expert's sorted route blocks; writes
    BF16 per-route outputs.

    Program ``(chunk, n)`` loads the expert's W2 fragments of output columns
    ``[n * BLOCK_N, (n + 1) * BLOCK_N)`` over the whole K into registers
    once, then streams the chunk's routes through them 16 at a time. A
    one-tile-per-program down GEMM re-read W2 from L2 for every 32 routes;
    holding it over a chunk cuts that traffic by the chunk height. Each
    output tile is redistributed so every route row leaves as contiguous
    16-byte runs. Every route row is computed with the MFMAs and K order of
    the decode down GEMM, so the outputs match it bit for bit.
    """
    gl.static_assert(H % BLOCK_N == 0)
    gl.static_assert(I % 64 == 0)
    gl.static_assert(SORT_BLOCK % 16 == 0)
    NUM_N: gl.constexpr = H // BLOCK_N
    NUM_KI: gl.constexpr = (I + 127) // 128
    I_PK: gl.constexpr = I // 2
    I_SC: gl.constexpr = I // _MXFP4_BLOCK
    I_SC_PAD: gl.constexpr = (I_SC + 7) // 8 * 8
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

    w_expert = w_ptr + expert.to(gl.int64) * (H * I_PK)
    ws_words = (ws_ptr + expert.to(gl.int64) * (H * I_SC_PAD)).to(
        gl.pointer_type(gl.uint32)
    )
    bk = gl.arange(0, 64, gl.SliceLayout(1, dot_b))
    bn = gl.arange(0, BN_HALF, gl.SliceLayout(0, dot_b))
    bn = pid_n * BLOCK_N + bn // 16 * 32 + bn % 16
    b_off = _n16_weight_offset(bn[None, :], bk[:, None], I_PK)
    bsk = gl.arange(0, 4, gl.SliceLayout(0, b_scale_l))
    bsn = gl.arange(0, BN_HALF, gl.SliceLayout(1, b_scale_l))
    bsn = pid_n * BLOCK_N + bsn // 16 * 32 + bsn % 16
    bs_off = _n32_scale_offset(bsn[:, None], bsk[None, :], I_SC_PAD) // 4
    w_bufs = ()
    for kt in gl.static_range(NUM_KI):
        b_mask = (bk + kt * 64 < I_PK)[:, None]
        b0w = gl.amd.cdna4.buffer_load(
            w_expert, b_off + kt * 1024, mask=b_mask, other=0
        )
        b1w = gl.amd.cdna4.buffer_load(
            w_expert, b_off + (16 * I_PK + kt * 1024), mask=b_mask, other=0
        )
        if kt % 2 == 0:
            words = gl.amd.cdna4.buffer_load(ws_words, bs_off + kt // 2 * 64)
        w_bufs += ((b0w, b1w, words),)

    # Routes lead each expert's padded range, so the tiles with routes are
    # a prefix of the chunk: count the tiles whose first row is a route.
    tl_layout: gl.constexpr = gl.BlockedLayout([1], [64], [WARPS_N], [0])
    t = gl.arange(0, TILES * CHUNK_BLOCKS, tl_layout)
    first_ids = gl.amd.cdna4.buffer_load(
        sorted_ids_ptr,
        b0 * SORT_BLOCK + t * 16,
        mask=t < nblk * TILES,
        other=0xFFFFFF,
    )
    num_tiles = gl.sum(((first_ids & 0xFFFFFF) < M).to(gl.int32), 0)

    row0 = b0 * SORT_BLOCK
    for tile in range(0, num_tiles):
        a_bufs, ids = _stage2_load_chunk_tile(
            row0 + tile * 16, iq_ptr, is_ptr, sorted_ids_ptr, I, BLOCK_N, WARPS_N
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
        acc = (
            gl.join(
                acc0.reshape(16, BN_HALF // 16, 16),
                acc1.reshape(16, BN_HALF // 16, 16),
            )
            .permute(0, 1, 3, 2)
            .reshape(16, BLOCK_N)
        )
        # Each route row leaves as contiguous 16-byte runs.
        store_l: gl.constexpr = gl.BlockedLayout(
            [1, 8], [64 // (BLOCK_N // 8), BLOCK_N // 8], [WARPS_N, 1], [1, 0]
        )
        out = gl.convert_layout(acc.to(gl.bfloat16), store_l)
        sid = gl.convert_layout(ids, gl.SliceLayout(1, store_l))
        tok = sid & 0xFFFFFF
        route = tok * TOP_K + (sid >> 24)
        scn = pid_n * BLOCK_N + gl.arange(0, BLOCK_N, gl.SliceLayout(0, store_l))
        gl.store(
            route_out_ptr + route[:, None].to(gl.int64) * H + scn[None, :],
            out,
            mask=(tok < M)[:, None],
        )


# ---------------------------------------------------------------------------
# Decode stages (route sets up to _DECODE_MAX_ROUTES)
# ---------------------------------------------------------------------------


@gluon.constexpr_function
def _next_power_of_2(n):
    return triton.next_power_of_2(n)


@gluon.jit
def _decode_stage1_tokens(tile, sorted_ids_ptr, row0, count, WARPS_N: gl.constexpr):
    """Load one 16-route tile's sorted ids in the activation-load layout and
    in the MFMA scale layout. Buffer loads: masked rows fetch nothing, and
    no branch forces a wait for every load in flight."""
    a_l: gl.constexpr = gl.BlockedLayout([1, 16], [16, 4], [1, WARPS_N], [1, 0])
    layouts: gl.constexpr = _mfma_layouts(1, WARPS_N, 16, 16 * WARPS_N)
    a_scale_l: gl.constexpr = layouts[3]
    a_row = tile * 16 + gl.arange(0, 16, gl.SliceLayout(1, a_l))
    tok_a = gl.amd.cdna4.buffer_load(
        sorted_ids_ptr, row0 + a_row, mask=a_row < count, other=0
    )
    s_row = tile * 16 + gl.arange(0, 16, gl.SliceLayout(1, a_scale_l))
    tok_s = gl.amd.cdna4.buffer_load(
        sorted_ids_ptr, row0 + s_row, mask=s_row < count, other=0
    )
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
    as_off = (tok_s & 0xFFFFFF)[:, None] * (H_SC // 4) + gl.arange(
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
    H: gl.constexpr,
    I: gl.constexpr,
    BLOCK_N: gl.constexpr,
    WARPS_N: gl.constexpr,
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

    # SiLU(gate) * up with the BF16 roundings of the portable reference.
    gate = gate.to(gl.bfloat16).to(gl.float32)
    up = up.to(gl.bfloat16).to(gl.float32)
    if SWIGLU_LIMIT > 0.0:
        gate = gl.minimum(gate, SWIGLU_LIMIT)
        up = gl.clamp(up, -SWIGLU_LIMIT, SWIGLU_LIMIT)
    silu = (gate / (1.0 + gl.exp(-gate))).to(gl.bfloat16).to(gl.float32)
    act = (silu * up).to(gl.bfloat16).to(gl.float32)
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
    SWIGLU_LIMIT: gl.constexpr,
):
    """Gate/up GEMM + SiLU-and-mul + MXFP4 requant for one route group.

    ``SWIGLU_LIMIT`` clamps the activation as in the block stage
    (``gluon_mxfp4_a4w4_moe_apply_stage1_gfx950``); 0 keeps it unclamped.

    Program ``(group, n)`` computes intermediate columns
    ``[n * BLOCK_N, (n + 1) * BLOCK_N)`` for its group's routes, 16 at a
    time, and writes them in sorted-route order. Each wave issues the loads
    of its first tile's route ids, then of its W13 fragments over the whole
    K (the expert's weights are read once, all in flight together), then of
    the tile's activations, which LDS shares between the waves. vmcnt
    retires in issue order, so the activation loads wait only for the ids
    and land right behind the weights; issued later, they would wait for
    every weight load before even starting.
    """
    # Quad-major activation scale words cover 512 K values.
    gl.static_assert(H % 512 == 0)
    gl.static_assert(I % BLOCK_N == 0)
    gl.static_assert(BLOCK_N % _MXFP4_BLOCK == 0)
    NUM_N: gl.constexpr = I // BLOCK_N
    H_PK: gl.constexpr = H // 2
    H_SC: gl.constexpr = H // _MXFP4_BLOCK
    NUM_K: gl.constexpr = H // 256

    pid = gl.program_id(0)
    pid_m = pid // NUM_N
    pid_n = pid % NUM_N
    # Group descriptor: first sorted row, route count, expert. It is loaded
    # together with the group count (programs past it exit), so the two
    # loads share one round trip.
    row0 = gl.load(groups_ptr + pid_m * 4)
    count = gl.load(groups_ptr + pid_m * 4 + 1)
    expert = gl.load(groups_ptr + pid_m * 4 + 2)
    if pid_m >= gl.load(num_groups_ptr):
        return
    tok_a, tok_s = _decode_stage1_tokens(0, sorted_ids_ptr, row0, count, WARPS_N)

    layouts: gl.constexpr = _mfma_layouts(1, WARPS_N, 16, BLOCK_N)
    dot_b: gl.constexpr = layouts[2]
    b_scale_l: gl.constexpr = layouts[4]
    # N16 W13: 16-row group 2j holds gate rows [16j, 16j + 16), 2j + 1 the
    # matching up rows.
    w_expert = w_ptr + expert.to(gl.int64) * (2 * I * H_PK)
    bn = pid_n * BLOCK_N + gl.arange(0, BLOCK_N, gl.SliceLayout(0, dot_b))
    bk = gl.arange(0, 64, gl.SliceLayout(1, dot_b))
    b_off = _n16_weight_offset(
        bn[None, :] + (bn[None, :] // 16) * 16, bk[:, None], H_PK
    )
    # N16 W13 scale words: [i16, K / 256, lane quad, n % 16] holding bytes
    # (gate, up) x (first, second MFMA K step).
    ws_expert = ws_ptr.to(gl.pointer_type(gl.uint32)) + expert.to(gl.int64) * (
        2 * I * H_SC // 4
    )
    bsn = pid_n * BLOCK_N + gl.arange(0, BLOCK_N, gl.SliceLayout(1, b_scale_l))
    bsq = gl.arange(0, 4, gl.SliceLayout(0, b_scale_l))
    bs_off = (bsn[:, None] // 16) * (NUM_K * 64) + bsq[None, :] * 16 + bsn[:, None] % 16

    w_bufs = ()
    for kt in gl.static_range(NUM_K):
        w_bufs += (
            _stage1_load_b(kt, w_expert, ws_expert, b_off, bs_off, H_PK * 16, ".cg"),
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
        H,
        I,
        BLOCK_N,
        WARPS_N,
        SWIGLU_LIMIT,
    )
    for tile in range(1, gl.cdiv(count, 16)):
        tok_a, tok_s = _decode_stage1_tokens(tile, sorted_ids_ptr, row0, count, WARPS_N)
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
            H,
            I,
            BLOCK_N,
            WARPS_N,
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
    I: gl.constexpr,
    BLOCK_N: gl.constexpr,
    WARPS_N: gl.constexpr,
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
    cm = tile * 16 + gl.arange(0, 16, gl.SliceLayout(1, mfma))
    ids = gl.amd.cdna4.buffer_load(sorted_ids_ptr, row0 + cm, mask=cm < count, other=0)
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
    TOP_K: gl.constexpr,
    H: gl.constexpr,
    I: gl.constexpr,
    BLOCK_N: gl.constexpr,
    WARPS_N: gl.constexpr,
):
    """Down GEMM of one 16-route tile against the wave's W2 fragments."""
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
    # Interleave the halves' 16-column groups back into row order.
    acc = (
        gl.join(
            acc0.reshape(16, BN_HALF // 16, 16),
            acc1.reshape(16, BN_HALF // 16, 16),
        )
        .permute(0, 1, 3, 2)
        .reshape(16, BLOCK_N)
    )

    out = gl.convert_layout(acc.to(gl.bfloat16), mfma)
    cm = tile * 16 + gl.arange(0, 16, gl.SliceLayout(1, mfma))
    cn = pid_n * BLOCK_N + gl.arange(0, BLOCK_N, gl.SliceLayout(0, mfma))
    route = (ids & 0xFFFFFF) * TOP_K + (ids >> 24)
    gl.store(
        route_out_ptr + route[:, None].to(gl.int64) * H + cn[None, :],
        out,
        mask=(cm < count)[:, None],
    )


@gluon.jit(launch_metadata=_stage2_launch_metadata, do_not_specialize=("M",))
def gluon_mxfp4_a4w4_moe_apply_decode_stage2_gfx950(
    iq_ptr,
    is_ptr,
    w_ptr,
    ws_ptr,
    sorted_ids_ptr,
    groups_ptr,
    num_groups_ptr,
    route_out_ptr,
    M,
    E: gl.constexpr,
    TOP_K: gl.constexpr,
    H: gl.constexpr,
    I: gl.constexpr,
    BLOCK_N: gl.constexpr,
    WARPS_N: gl.constexpr,
):
    """Down GEMM for one route group; writes BF16 per-route outputs.

    Like stage 1, each wave issues its W2 fragments over the whole K first
    and then runs the group's 16-route tiles. A tile's intermediate and
    route-id loads are all issued before its first MFMA (the first tile's
    right behind the weights): interleaved with the MFMAs, each would wait
    for every earlier load, one round trip per K step.
    """
    gl.static_assert(H % BLOCK_N == 0)
    gl.static_assert(I % 64 == 0)
    NUM_N: gl.constexpr = H // BLOCK_N
    I_PK: gl.constexpr = I // 2
    I_SC: gl.constexpr = I // _MXFP4_BLOCK
    # W2 scales pad K to whole 8-group cells.
    I_SC_PAD: gl.constexpr = (I_SC + 7) // 8 * 8

    pid = gl.program_id(0)
    pid_m = pid // NUM_N
    pid_n = pid % NUM_N
    # Group descriptor: first sorted row, route count, expert. It is loaded
    # together with the group count (programs past it exit), so the two
    # loads share one round trip.
    row0 = gl.load(groups_ptr + pid_m * 4)
    count = gl.load(groups_ptr + pid_m * 4 + 1)
    expert = gl.load(groups_ptr + pid_m * 4 + 2)
    if pid_m >= gl.load(num_groups_ptr):
        return

    # Two accumulators split each 32-row group of W2: ``NI = 0`` takes rows
    # n % 32 < 16, ``NI = 1`` the rest. One N16 scale word holds both halves'
    # scales for two 128-K steps, so every MFMA picks a constant byte.
    BN_HALF: gl.constexpr = BLOCK_N // 2
    layouts: gl.constexpr = _mfma_layouts(1, WARPS_N, 16, BN_HALF)
    dot_b: gl.constexpr = layouts[2]
    b_scale_l: gl.constexpr = layouts[4]

    # N16 W2: a K width that is not a multiple of 128 ends in a half chunk
    # whose upper lane quads are masked, so they fetch nothing and add zero.
    w_expert = w_ptr + expert.to(gl.int64) * (H * I_PK)
    ws_words = (ws_ptr + expert.to(gl.int64) * (H * I_SC_PAD)).to(
        gl.pointer_type(gl.uint32)
    )
    bk = gl.arange(0, 64, gl.SliceLayout(1, dot_b))
    bn = gl.arange(0, BN_HALF, gl.SliceLayout(0, dot_b))
    bn = pid_n * BLOCK_N + bn // 16 * 32 + bn % 16
    b_off = _n16_weight_offset(bn[None, :], bk[:, None], I_PK)
    # Word of (rows n, n + 16) x (K groups j, j + 4); padded groups of the
    # last 8-group cell hold unit scales.
    bsk = gl.arange(0, 4, gl.SliceLayout(0, b_scale_l))
    bsn = gl.arange(0, BN_HALF, gl.SliceLayout(1, b_scale_l))
    bsn = pid_n * BLOCK_N + bsn // 16 * 32 + bsn % 16
    bs_off = _n32_scale_offset(bsn[:, None], bsk[None, :], I_SC_PAD) // 4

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
            words = gl.amd.cdna4.buffer_load(ws_words, bs_off + kt // 2 * 64)
        w_bufs += ((b0, b1, words),)
    a_bufs, ids = _decode_stage2_load_a(
        0, iq_ptr, is_ptr, sorted_ids_ptr, row0, count, I, BLOCK_N, WARPS_N
    )
    _decode_stage2_tile(
        0,
        a_bufs,
        ids,
        w_bufs,
        route_out_ptr,
        count,
        pid_n,
        TOP_K,
        H,
        I,
        BLOCK_N,
        WARPS_N,
    )
    for tile in range(1, gl.cdiv(count, 16)):
        a_bufs, ids = _decode_stage2_load_a(
            tile, iq_ptr, is_ptr, sorted_ids_ptr, row0, count, I, BLOCK_N, WARPS_N
        )
        _decode_stage2_tile(
            tile,
            a_bufs,
            ids,
            w_bufs,
            route_out_ptr,
            count,
            pid_n,
            TOP_K,
            H,
            I,
            BLOCK_N,
            WARPS_N,
        )


def _combine_launch_metadata(grid, kernel, args):
    m = args["M"]
    h = args["H"]
    k = args["TOP_K"]
    return {"name": kernel.name, "bytes": m * k * (2 * h + 8) + 2 * m * h}


@gluon.jit(launch_metadata=_combine_launch_metadata, do_not_specialize=("M",))
def gluon_mxfp4_a4w4_moe_apply_combine_gfx950(
    route_out_ptr,
    topk_weights_ptr,
    topk_ids_ptr,
    out_ptr,
    M,
    E: gl.constexpr,
    TOP_K: gl.constexpr,
    H: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
):
    """Sum each token's BF16 route outputs in FP32 top-k slot order."""
    layout: gl.constexpr = gl.BlockedLayout(
        [1, 8], [1, 64], [gl.num_warps(), 1], [1, 0]
    )
    rows = gl.program_id(0) * BLOCK_M + gl.arange(0, BLOCK_M, gl.SliceLayout(1, layout))
    cols = gl.program_id(1) * BLOCK_N + gl.arange(0, BLOCK_N, gl.SliceLayout(0, layout))
    row_mask = rows < M
    acc = gl.zeros((BLOCK_M, BLOCK_N), gl.float32, layout)
    for slot in gl.static_range(TOP_K):
        route = rows * TOP_K + slot
        expert = gl.load(topk_ids_ptr + route, mask=row_mask, other=-1)
        weight = gl.load(topk_weights_ptr + route, mask=row_mask, other=0.0)
        # Routes to experts outside [0, E) were never computed: they add 0.
        live = row_mask & (expert >= 0) & (expert < E)
        vals = gl.load(
            route_out_ptr + route[:, None].to(gl.int64) * H + cols[None, :],
            mask=live[:, None],
            other=0.0,
        )
        # One FMA per route, the arithmetic of moe_finalize_gate_add, so a
        # deferred finalize reproduces this one bit for bit.
        acc = gl.fma(vals.to(gl.float32), weight[:, None], acc)
    gl.store(
        out_ptr + rows[:, None].to(gl.int64) * H + cols[None, :],
        acc.to(out_ptr.dtype.element_ty),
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
    s2_warps_n: int
    s2_chunk_rows: int
    num_xcds: int


# Larger blocks share activations across N tiles and weights across the
# blocks of one expert, so they keep those programs on one L2. The down
# GEMM keeps 512 output columns of W2 in registers (160 VGPRs per wave) over
# chunks of up to 512 sorted rows of one expert: 256-column tiles (more
# programs, half the reuse), 256-row chunks and prefetching the next 16-row
# tile (one wave per SIMD at 512 columns) measured slower on MI355X.
#
# The gate/up GEMM takes 128 intermediate columns per program over four
# waves (each still 32 gate + 32 up columns), so four waves instead of two
# share every activation tile staged in LDS: on MI355X with Qwen3.8 shapes
# (uniform routing, cold weights) stage 1 runs 5-8% faster from 1K to 16K
# tokens, bit for bit. 64-row blocks keep two 256-K steps in
# flight; a third (or 256-column, eight-wave programs) spills or loses
# occupancy and runs far slower.
# Intermediate widths that are not a multiple of 128 keep the two-wave
# 64-column programs.
_CONFIGS = {
    32: _A4W4Config(32, 128, 1, 4, True, 1, 512, 4, 512, _NUM_XCDS),
    64: _A4W4Config(64, 128, 1, 4, True, 2, 512, 4, 512, _NUM_XCDS),
}
_NARROW_CONFIGS = {
    32: _A4W4Config(32, 64, 1, 2, True, 1, 512, 4, 512, _NUM_XCDS),
    64: _A4W4Config(64, 64, 1, 2, True, 1, 512, 4, 512, _NUM_XCDS),
}


def _select_config(num_routes: int, num_experts: int, inter: int) -> _A4W4Config:
    """Pick the route-block height from the average routes per expert."""
    configs = _CONFIGS if inter % _CONFIGS[64].s1_block_n == 0 else _NARROW_CONFIGS
    if num_routes <= 48 * num_experts:
        return configs[32]
    return configs[64]


@dataclass(frozen=True)
class _A4W4DecodeConfig:
    """Decode-stage launch shape (tuned on MI350X with HIP-graph replay)."""

    s1_block_n: int
    s1_warps_n: int
    s2_block_n: int
    s2_warps_n: int


# One group per expert: on Qwen3.8 decode routing (at most ~115 routes per
# expert at 320 tokens) splitting popular experts into 32- or 64-route
# groups gained nothing, and a single group reads every expert's weights
# exactly once. Placing an expert's N tiles on one XCD (to share
# activations in its L2) was up to 40% slower than the default
# round-robin, which spreads the weight streams. Narrower N tiles (32 and
# 64 columns) measured within noise, and 256-column down tiles slower.
_DECODE_CONFIG = _A4W4DecodeConfig(64, 4, 128, 4)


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
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, None]:
    """Run the dynamic-MXFP4 A4W4 SiLU MoE on N16-bank weights.

    Args:
        x: BF16 tokens ``[M, H]`` with unit stride along ``H``.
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

    Returns:
        With ``do_finalize``, the ``[M, H]`` BF16 output: each token's BF16
        route outputs times their weights, summed in FP32 top-k slot order
        and rounded to BF16 once. Otherwise ``(route_outputs, route_weights,
        None)``: BF16 ``[M * top_k, H]`` rows in token order (row
        ``token * top_k + slot``; zero for experts outside ``[0, E)``) and
        the FP32 ``[M, top_k]`` weights, the ``MoELayer`` deferred contract
        with every row defined.
    """
    if swiglu_limit < 0.0:
        raise ValueError("A4W4 MoE needs a non-negative SwiGLU clamp limit")
    num_tokens, hidden = x.shape
    num_experts, weight_hidden, inter = n16_mxfp4_shape(w13, w13_scale, w2, w2_scale)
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
    top_k = int(topk_ids.shape[1])
    device = x.device
    if x.dtype != torch.bfloat16 or x.stride(1) != 1:
        raise ValueError("A4W4 MoE requires BF16 activations with unit inner stride")
    # Quad-major activation scale words cover 512 K values.
    if weight_hidden != hidden or hidden % 512:
        raise ValueError("A4W4 MoE weights do not match the activation width")
    topk_ids = topk_ids.contiguous()
    topk_weights = topk_weights.to(torch.float32).contiguous()
    num_routes = num_tokens * top_k
    route_out = torch.empty((num_routes, hidden), dtype=x.dtype, device=device)
    out = torch.empty((num_tokens, hidden), dtype=x.dtype, device=device)
    if num_tokens == 0:
        return out if do_finalize else (route_out, topk_weights, None)

    xq = torch.empty((num_tokens, hidden // 2), dtype=torch.uint8, device=device)
    xs = torch.empty((num_tokens, hidden // 32), dtype=torch.uint8, device=device)
    if num_routes <= _DECODE_MAX_ROUTES:
        _launch_decode_stages(
            x,
            xq,
            xs,
            w13,
            w13_scale,
            w2,
            w2_scale,
            topk_ids,
            num_experts,
            inter,
            route_out,
            swiglu_limit,
        )
    else:
        _launch_block_stages(
            x,
            xq,
            xs,
            w13,
            w13_scale,
            w2,
            w2_scale,
            topk_ids,
            topk_weights,
            num_experts,
            inter,
            out,
            route_out,
            swiglu_limit,
        )
    if not do_finalize:
        return route_out, topk_weights, None

    combine_block_m = 4
    combine_block_n = 512
    gluon_mxfp4_a4w4_moe_apply_combine_gfx950[
        (triton.cdiv(num_tokens, combine_block_m), hidden // combine_block_n)
    ](
        route_out,
        topk_weights,
        topk_ids,
        out,
        num_tokens,
        E=num_experts,
        TOP_K=top_k,
        H=hidden,
        BLOCK_M=combine_block_m,
        BLOCK_N=combine_block_n,
        num_warps=4,
        **extern_compile_options(),
    )
    return out


_QUANT_BLOCK_M = 16
_QUANT_BLOCK_K = 512


def _launch_decode_stages(
    x: torch.Tensor,
    xq: torch.Tensor,
    xs: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    num_experts: int,
    inter: int,
    route_out: torch.Tensor,
    swiglu_limit: float,
) -> None:
    """Quantize and group, then run the decode stages into ``route_out``."""
    num_tokens, hidden = x.shape
    top_k = int(topk_ids.shape[1])
    num_routes = num_tokens * top_k
    device = x.device
    cfg = _DECODE_CONFIG
    # Each routed expert is one group whose routes take whole 16-row panels
    # of the sorted order (ceil(c / 16) * 16 rows for c routes).
    routed_experts = min(num_routes, num_experts)
    padded_rows = num_routes + routed_experts * 15
    max_groups = routed_experts
    sorted_ids = torch.empty((padded_rows,), dtype=torch.int32, device=device)
    groups = torch.empty((max_groups, 4), dtype=torch.int32, device=device)
    num_groups = torch.empty((1,), dtype=torch.int32, device=device)
    quant_programs = triton.cdiv(num_tokens, _QUANT_BLOCK_M) * (
        hidden // _QUANT_BLOCK_K
    )
    gluon_mxfp4_a4w4_moe_apply_prep_gfx950[(quant_programs + 1,)](
        x,
        xq,
        xs,
        topk_ids,
        sorted_ids,
        groups,
        num_groups,
        # Block-sort chunking is off (CHUNK_BLOCKS=0): unused.
        groups,
        num_groups,
        groups,
        num_groups,
        route_out,
        num_tokens,
        x.stride(0),
        K=hidden,
        BLOCK_M=_QUANT_BLOCK_M,
        BLOCK_K=_QUANT_BLOCK_K,
        GROUP_ROUTES=True,
        E=num_experts,
        TOP_K=top_k,
        # Power-of-two route blocks share compilations.
        ROUTE_BLOCK=max(64 * _PREP_WARPS, triton.next_power_of_2(num_routes)),
        # The grouping's LDS counters fill whole 64-lane rows.
        EXPERT_PAD=max(64, triton.next_power_of_2(num_experts)),
        CHUNK_BLOCKS=0,
        NUM_SORT_BLOCKS=64 * _PREP_WARPS,
        SORT_BLOCK=16,
        num_warps=_PREP_WARPS,
        **extern_compile_options(),
    )

    iq = torch.empty((padded_rows, inter // 2), dtype=torch.uint8, device=device)
    i_s = torch.empty((padded_rows, inter // 32), dtype=torch.uint8, device=device)
    gluon_mxfp4_a4w4_moe_apply_decode_stage1_gfx950[
        (max_groups * (inter // cfg.s1_block_n),)
    ](
        xq,
        xs,
        w13,
        w13_scale,
        sorted_ids,
        groups,
        num_groups,
        iq,
        i_s,
        num_tokens,
        E=num_experts,
        TOP_K=top_k,
        H=hidden,
        I=inter,
        BLOCK_N=cfg.s1_block_n,
        WARPS_N=cfg.s1_warps_n,
        SWIGLU_LIMIT=float(swiglu_limit),
        num_warps=cfg.s1_warps_n,
    )

    gluon_mxfp4_a4w4_moe_apply_decode_stage2_gfx950[
        (max_groups * (hidden // cfg.s2_block_n),)
    ](
        iq,
        i_s,
        w2,
        w2_scale,
        sorted_ids,
        groups,
        num_groups,
        route_out,
        num_tokens,
        E=num_experts,
        TOP_K=top_k,
        H=hidden,
        I=inter,
        BLOCK_N=cfg.s2_block_n,
        WARPS_N=cfg.s2_warps_n,
        num_warps=cfg.s2_warps_n,
    )


def _launch_block_stages(
    x: torch.Tensor,
    xq: torch.Tensor,
    xs: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    num_experts: int,
    inter: int,
    out: torch.Tensor,
    route_out: torch.Tensor,
    swiglu_limit: float,
) -> None:
    """Sort, quantize and run the block-tiled stages into ``route_out``."""
    num_tokens, hidden = x.shape
    top_k = int(topk_ids.shape[1])
    num_routes = num_tokens * top_k
    device = x.device
    cfg = _select_config(num_routes, num_experts, inter)
    sorted_ids, _, sorted_expert_ids, num_valid_ids, _ = gluon_moe_sorting(
        topk_ids.to(torch.int32).contiguous(),
        topk_weights,
        num_experts,
        hidden,
        x.dtype,
        cfg.block_m,
        use_minimum_route_chunks=False,
        runtime_rows=False,
        deterministic_order=False,
        out=out,
    )
    padded_rows = int(sorted_ids.shape[0])
    num_blocks = triton.cdiv(padded_rows, cfg.block_m)
    quant_programs = triton.cdiv(num_tokens, _QUANT_BLOCK_M) * (
        hidden // _QUANT_BLOCK_K
    )
    # Down GEMM chunks: runs of at most chunk_blocks sort blocks of one
    # expert. Each expert adds at most one partial chunk; whole rounds of
    # XCDs let every program decode to a chunk slot.
    chunk_blocks = cfg.s2_chunk_rows // cfg.block_m
    max_chunks = triton.cdiv(num_blocks, chunk_blocks) + min(num_experts, num_routes)
    max_chunks = triton.cdiv(max_chunks, cfg.num_xcds) * cfg.num_xcds
    chunks = torch.empty((max_chunks, 4), dtype=torch.int32, device=device)
    num_chunks = torch.empty((1,), dtype=torch.int32, device=device)
    gluon_mxfp4_a4w4_moe_apply_prep_gfx950[(quant_programs + 1,)](
        x,
        xq,
        xs,
        topk_ids,
        sorted_ids,
        # Decode route grouping is off (GROUP_ROUTES=False): unused.
        chunks,
        num_chunks,
        sorted_expert_ids,
        num_valid_ids,
        chunks,
        num_chunks,
        route_out,
        num_tokens,
        x.stride(0),
        K=hidden,
        BLOCK_M=_QUANT_BLOCK_M,
        BLOCK_K=_QUANT_BLOCK_K,
        GROUP_ROUTES=False,
        E=num_experts,
        TOP_K=top_k,
        ROUTE_BLOCK=64 * _PREP_WARPS,
        EXPERT_PAD=max(64, triton.next_power_of_2(num_experts)),
        CHUNK_BLOCKS=chunk_blocks,
        # Power-of-two block bounds share compilations.
        NUM_SORT_BLOCKS=max(64 * _PREP_WARPS, triton.next_power_of_2(num_blocks)),
        SORT_BLOCK=cfg.block_m,
        num_warps=_PREP_WARPS,
        **extern_compile_options(),
    )

    iq = torch.empty((padded_rows, inter // 2), dtype=torch.uint8, device=device)
    i_s = torch.empty((padded_rows, inter // 32), dtype=torch.uint8, device=device)
    gluon_mxfp4_a4w4_moe_apply_stage1_gfx950[(num_blocks * (inter // cfg.s1_block_n),)](
        xq,
        xs,
        w13,
        w13_scale,
        sorted_ids,
        sorted_expert_ids,
        num_valid_ids,
        iq,
        i_s,
        num_tokens,
        E=num_experts,
        TOP_K=top_k,
        H=hidden,
        I=inter,
        BLOCK_M=cfg.block_m,
        BLOCK_N=cfg.s1_block_n,
        WARPS_M=cfg.s1_warps_m,
        WARPS_N=cfg.s1_warps_n,
        A_VIA_LDS=cfg.s1_a_via_lds,
        PREFETCH=cfg.s1_prefetch,
        NUM_XCDS=cfg.num_xcds,
        SWIGLU_LIMIT=float(swiglu_limit),
        num_warps=cfg.s1_warps_m * cfg.s1_warps_n,
    )

    gluon_mxfp4_a4w4_moe_apply_stage2_gfx950[
        (max_chunks * (hidden // cfg.s2_block_n),)
    ](
        iq,
        i_s,
        w2,
        w2_scale,
        sorted_ids,
        chunks,
        num_chunks,
        route_out,
        num_tokens,
        E=num_experts,
        TOP_K=top_k,
        H=hidden,
        I=inter,
        BLOCK_N=cfg.s2_block_n,
        WARPS_N=cfg.s2_warps_n,
        SORT_BLOCK=cfg.block_m,
        CHUNK_BLOCKS=chunk_blocks,
        NUM_XCDS=cfg.num_xcds,
        num_warps=cfg.s2_warps_n,
    )
