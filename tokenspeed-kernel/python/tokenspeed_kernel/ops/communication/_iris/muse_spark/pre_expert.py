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


"""Two launches from the router and pre-expert inputs to the routed, quantized rows.

The regular path runs the router, the skinny pre-expert GEMM, that GEMM's
split-K sum, and the gather + RMSNorm + MXFP4 + top-k. Here

1. ``iris_router_and_projection_parts`` runs the GEMM's programs and the
   router's split-K programs side by side. Both only store FP32 parts.
2. ``iris_lamport_allgather_parts_rmsnorm_mxfp4_topk`` adds the GEMM's parts and
   sends the BF16 columns to every rank, gathers, normalizes and quantizes one
   row a program, and adds the router's parts of one row before its top-k.

The launch boundary says that the parts are complete, so no program waits for a
part. K slices, their order and every rounding are the regular kernels', so the
rows have the regular path's bits.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import gl, gluon, tl, triton
from tokenspeed_kernel.ops.communication._iris.all_gather import _iris_tile_stage
from tokenspeed_kernel.ops.communication._iris.all_reduce import (
    _iris_group_heap_base,
    _iris_sanitize_lamport_bf16x2,
    _iris_subgroup_any,
)
from tokenspeed_kernel.platform import current_platform

if current_platform().is_cdna4:
    from tokenspeed_kernel_amd._extern import release_wait_vmem
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16 import skinny
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.mm import _get_partial_scratch
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp16.skinny import (
        gluon_mm_a16w16_skinny_gfx950,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.fp32.router_gemv import (
        _PREFERRED_SPLITK_CONFIGS,
        _STREAM,
        buffer,
        extern_compile_options,
    )
    from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.decode import _remap_xcd
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.quantize_gluon import (
        _mxfp4_quantize_tile_in_layout,
        _mxfp4_store_cdna4_scale,
    )
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.routing import (
        sigmoid_bias_topk_row_gfx950,
    )

    cdna4 = gl.amd.cdna4
# Router programs of a launch, one a compute unit: beside each runs one of the GEMM's.
_ROUTER_PROGRAMS = 256
_XCDS = 8
# Rows and columns one sending program adds up.
_SEND_M, _SEND_N = 8, 64
# Past 96 rows the regular router is hipBLASLt, which rounds differently.
MAX_ROWS = 96
# One row count for each pair of router config and row tile, all the binaries.
ROW_BUCKETS = (48, 64, 96)


@gluon.constexpr_function
def _spread_layout(block_m, block_n, waves):
    # The whole tile over all lanes of the program, runs of consecutive columns a lane.
    run = block_m * block_n // (64 * waves)
    columns = block_n // run
    return gl.BlockedLayout(
        [1, 1, run], [1, 64 // columns, columns], [1, waves, 1], [2, 1, 0]
    )


@gluon.jit
def _load_rows(
    x_rows,
    m0,
    split,
    M,
    K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    K_WAVE: gl.constexpr,
    K_CHUNK: gl.constexpr,
    CHUNKS: gl.constexpr,
    layout: gl.constexpr,
):
    """One row tile of this program's K slice, a wave a quarter of it. Rows past M read row M - 1; the store drops them."""
    WAVES: gl.constexpr = gl.num_warps()
    xm = gl.minimum(
        gl.arange(0, BLOCK_M, gl.SliceLayout(0, gl.SliceLayout(2, layout))),
        gl.maximum(M - 1 - m0, 0),
    )
    xw = gl.arange(0, WAVES, gl.SliceLayout(1, gl.SliceLayout(2, layout)))
    xk = gl.arange(0, K_CHUNK, gl.SliceLayout(0, gl.SliceLayout(1, layout)))
    offs = (
        xm[None, :, None] * K
        + (split * WAVES + xw[:, None, None]) * K_WAVE
        + xk[None, None, :]
    )
    first = gl.minimum(m0, M - 1) * K
    x0 = buffer.load(x_rows, offs, soffset=first)
    x1 = x0
    if CHUNKS > 1:
        x1 = buffer.load(x_rows, offs + K_CHUNK, soffset=first)
    return x0, x1


@gluon.jit
def _router_parts_program(
    pid,
    x_ptr,
    weight_ptr,
    partial_ptr,
    M,
    K: gl.constexpr,
    N: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    SPLIT_K: gl.constexpr,
    CHUNKS: gl.constexpr,
    GROUPS: gl.constexpr,
    ROW_TILES: gl.constexpr,
    NUM_XCDS: gl.constexpr,
):
    """Program: 16 weight rows of one K slice, against the row tiles ``group, group + GROUPS, ...``."""
    WAVES: gl.constexpr = gl.num_warps()
    K_WAVE: gl.constexpr = K // (SPLIT_K * WAVES)
    K_CHUNK: gl.constexpr = K_WAVE // CHUNKS
    num_n: gl.constexpr = N // BLOCK_N
    TILE: gl.constexpr = BLOCK_M * BLOCK_N
    MINE: gl.constexpr = (ROW_TILES + GROUPS - 1) // GROUPS
    gl.static_assert(
        K_WAVE * SPLIT_K * WAVES == K
        and K_CHUNK % 16 == 0
        and (CHUNKS == 1 or CHUNKS == 2),
        "K must split evenly",
    )
    pid = _remap_xcd(pid, num_n * SPLIT_K * GROUPS, NUM_XCDS)
    split = pid // (num_n * GROUPS)
    group = (pid // num_n) % GROUPS
    column = pid % num_n

    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 4], transposed=True, warps_per_cta=[WAVES, 1, 1]
    )
    dot_x: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=4)
    dot_w: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=4)
    out_layout: gl.constexpr = _spread_layout(BLOCK_M, BLOCK_N, WAVES)
    gl.static_assert(WAVES == 4, "the sum over waves is written for four")
    sums = gl.allocate_shared_memory(
        gl.float32,
        [MINE, WAVES, BLOCK_M, BLOCK_N],
        gl.SwizzledSharedLayout(1, 1, 1, order=[2, 1, 0]),
    )
    x_rows = buffer.make_buffer_descriptor(x_ptr, M * K * 4)
    w_rows = buffer.make_buffer_descriptor(weight_ptr, N * K * 4)
    partials = buffer.make_buffer_descriptor(
        partial_ptr, SPLIT_K * ROW_TILES * num_n * TILE * 4
    )
    ww = gl.arange(0, WAVES, gl.SliceLayout(1, gl.SliceLayout(2, dot_w)))
    wk = gl.arange(0, K_CHUNK, gl.SliceLayout(0, gl.SliceLayout(2, dot_w)))
    wn = gl.arange(0, BLOCK_N, gl.SliceLayout(0, gl.SliceLayout(1, dot_w)))
    w_offs = (
        (column * BLOCK_N + wn[None, None, :]) * K
        + (split * WAVES + ww[:, None, None]) * K_WAVE
        + wk[None, :, None]
    )
    om = gl.arange(0, BLOCK_M, gl.SliceLayout(0, gl.SliceLayout(2, out_layout)))
    on = gl.arange(0, BLOCK_N, gl.SliceLayout(0, gl.SliceLayout(1, out_layout)))
    tile_offs = om[None, :, None] * BLOCK_N + on[None, None, :]

    w0 = buffer.load(w_rows, w_offs, cache_policy=_STREAM)
    w1 = w0
    if CHUNKS > 1:
        w1 = buffer.load(w_rows, w_offs + K_CHUNK, cache_policy=_STREAM)
    a0, a1 = _load_rows(
        x_rows, group * BLOCK_M, split, M, K, BLOCK_M, K_WAVE, K_CHUNK, CHUNKS, dot_x
    )
    b0, b1 = a0, a1
    if MINE > 1:
        b0, b1 = _load_rows(
            x_rows,
            (group + GROUPS) * BLOCK_M,
            split,
            M,
            K,
            BLOCK_M,
            K_WAVE,
            K_CHUNK,
            CHUNKS,
            dot_x,
        )
    # Keep the loads above the MFMAs: left free, the scheduler sinks them and waits on them one at a time.
    gl.amd.hint.sched_barrier()
    for t in gl.static_range(MINE):
        row_tile = group + t * GROUPS
        acc = gl.zeros((WAVES, BLOCK_M, BLOCK_N), gl.float32, mfma)
        acc = gl.amd.cdna4.mfma(a0, w0, acc)
        if CHUNKS > 1:
            acc = gl.amd.cdna4.mfma(a1, w1, acc)
        a0, a1 = b0, b1
        if t + 2 < MINE:
            b0, b1 = _load_rows(
                x_rows,
                (row_tile + 2 * GROUPS) * BLOCK_M,
                split,
                M,
                K,
                BLOCK_M,
                K_WAVE,
                K_CHUNK,
                CHUNKS,
                dot_x,
            )
        gl.amd.hint.sched_barrier()
        sums.index(t).store(acc)
    for t in gl.static_range(MINE):
        row_tile = group + t * GROUPS
        tile = sums.index(t)
        total = tile.slice(0, 1, 0).load(out_layout) + tile.slice(2, 1, 0).load(
            out_layout
        )
        total += tile.slice(1, 1, 0).load(out_layout) + tile.slice(3, 1, 0).load(
            out_layout
        )
        # Another XCD reads the parts, so they are stored past this one's L2.
        if row_tile < ROW_TILES:
            buffer.store(
                total,
                partials,
                tile_offs,
                soffset=((split * ROW_TILES + row_tile) * num_n + column) * TILE,
                scope="sys",
            )


@gluon.jit(do_not_specialize=("M", "a_ptr", "b_ptr", "pre_partial_ptr"))
def iris_router_and_projection_parts(
    a_ptr,
    b_ptr,
    pre_partial_ptr,
    x_ptr,
    weight_ptr,
    partial_ptr,
    M,
    PRE_PROGRAMS: gl.constexpr,
    PRE_N: gl.constexpr,
    K: gl.constexpr,
    PRE_BLOCK_M: gl.constexpr,
    PRE_BLOCK_N: gl.constexpr,
    PARTIAL_M: gl.constexpr,
    PRE_SPLIT_K: gl.constexpr,
    NUM_XCDS: gl.constexpr,
    ROW_TILED: gl.constexpr,
    N: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    SPLIT_K: gl.constexpr,
    CHUNKS: gl.constexpr,
    GROUPS: gl.constexpr,
    ROW_TILES: gl.constexpr,
):
    """Programs ``[0, PRE_PROGRAMS)`` are the skinny GEMM, the rest the router's parts. None of them waits."""
    pid = gl.program_id(0)
    if pid < PRE_PROGRAMS:
        gluon_mm_a16w16_skinny_gfx950(
            a_ptr,
            b_ptr,
            pre_partial_ptr,
            M,
            PRE_N,
            K,
            PRE_BLOCK_M,
            PRE_BLOCK_N,
            PARTIAL_M,
            PRE_SPLIT_K,
            NUM_XCDS,
            ROW_TILED,
        )
    else:
        _router_parts_program(
            pid - PRE_PROGRAMS,
            x_ptr,
            weight_ptr,
            partial_ptr,
            M,
            K,
            N,
            BLOCK_M,
            BLOCK_N,
            SPLIT_K,
            CHUNKS,
            GROUPS,
            ROW_TILES,
            NUM_XCDS,
        )


@gluon.jit
def _gather_row(
    row,
    weight,
    packed_output,
    scale_output,
    region,
    epochs,
    scale_stride_linear,
    scale_stride_mblock,
    WORLD_SIZE: gl.constexpr,
    local_width: gl.constexpr,
    total_width: gl.constexpr,
    eps: gl.constexpr,
    weight_offset: gl.constexpr,
    max_elements: gl.constexpr,
    WAIT_STORES: gl.constexpr,
):
    """Gather, normalize and quantize one row.

    As ``iris_fused_lamport_allgather_rmsnorm_mxfp4_topk`` does, except that this
    rank's own shard arrives through the mailbox as well.
    """
    REPS: gl.constexpr = total_width // 1024
    TILES: gl.constexpr = local_width // 512
    gl.static_assert(local_width % 512 == 0)
    # The mailbox layout (512-element tiles) must match
    # iris_lamport_bf16_allreduce word for word.
    gl.static_assert(max_elements % 512 == 0)
    gl.static_assert(total_width == local_width * WORLD_SIZE)
    # The eight-subgroup layout covers 1024 columns per repetition.
    gl.static_assert(total_width % 1024 == 0)
    gl.static_assert((total_width & (total_width - 1)) == 0)
    stages = ()
    for tile in gl.static_range(TILES):
        stages += (gl.load(epochs + row * TILES + tile).to(gl.uint32) % 3,)
    stage_words: gl.constexpr = WORLD_SIZE * max_elements // 2
    peer_words: gl.constexpr = max_elements // 2
    row_words = row * (local_width // 2)
    quant_layout: gl.constexpr = gl.BlockedLayout([1, 16], [1, 64], [1, 1], [1, 0])
    quant_columns = gl.arange(0, 1024, layout=gl.SliceLayout(0, quant_layout))
    norm_weights = ()
    for rep in gl.static_range(REPS):
        norm_weights += (gl.load(weight + rep * 1024 + quant_columns).to(gl.float32),)

    # Lane L holds columns 1024k + 16L + [0, 16) for every repetition k.
    layout: gl.constexpr = gl.BlockedLayout([1, 1, 8], [1, 64, 1], [1, 1, 1], [2, 1, 0])
    rep_index = gl.arange(0, REPS, layout=gl.SliceLayout(1, gl.SliceLayout(2, layout)))
    lane = gl.arange(0, 64, layout=gl.SliceLayout(0, gl.SliceLayout(2, layout)))
    word = gl.arange(0, 8, layout=gl.SliceLayout(0, gl.SliceLayout(1, layout)))
    column = rep_index[:, None] * 1024 + lane[None, :] * 16
    owner = column // local_width
    within = column % local_width
    shard_words = (within // 2)[:, :, None] + word[None, None, :]
    mailbox_offsets = (
        (_iris_tile_stage(stages, within // 512) * stage_words).to(gl.int32)
        + owner * peer_words
        + row_words
    )[:, :, None] + shard_words
    mailbox = tl.cast(region, gl.pointer_type(gl.uint32))
    # Issue all reads before checking any; arrived packs stay unchanged until
    # this rank clears them, so retries reread them all. Payload high halves are
    # never 0x8000, so those words are unwritten.
    incoming = cdna4.buffer_load(mailbox, mailbox_offsets, cache=".cv")
    missing = gl.max(((incoming >> 16) == 0x8000).to(gl.int32), 2)
    while _iris_subgroup_any(gl.max(missing, 0)):
        incoming = cdna4.buffer_load(mailbox, mailbox_offsets, cache=".cv")
        missing = gl.max(((incoming >> 16) == 0x8000).to(gl.int32), 2)
    cdna4.buffer_store(
        gl.full_like(incoming, 0x80000000), mailbox, mailbox_offsets, cache=".wt"
    )

    words = incoming
    low = (words & 0xFFFF).to(gl.uint16).to(gl.bfloat16, bitcast=True)
    high = (words >> 16).to(gl.uint16).to(gl.bfloat16, bitcast=True)
    values = gl.join(low, high).reshape([REPS, 64, 16]).to(gl.float32)
    # Sum each lane's registers in (k, column) order, then over n, then over w,
    # as the eight-subgroup reduction does.
    squares = gl.permute(values * values, (1, 0, 2)).reshape([8, 8, REPS * 16])
    variance = gl.sum(gl.sum(gl.sum(squares, 2), 1), 0) / total_width
    inv_rms = gl.rsqrt(variance + eps)

    value_rep = gl.arange(
        0, REPS, layout=gl.SliceLayout(1, gl.SliceLayout(2, values.type.layout))
    )
    for rep in gl.static_range(REPS):
        # Adding zeros from the other repetitions is exact.
        selected = gl.sum(gl.where((value_rep == rep)[:, None, None], values, 0.0), 0)
        normalized = gl.convert_layout(selected.reshape([1, 1024]), quant_layout)
        normalized *= inv_rms
        normalized *= (
            (norm_weights[rep] + weight_offset).to(gl.bfloat16).to(gl.float32)[None, :]
        )
        packed, scale_byte = _mxfp4_quantize_tile_in_layout(normalized)
        packed_columns = gl.arange(0, 512, layout=gl.SliceLayout(0, packed.type.layout))
        packed_rows = gl.arange(0, 1, layout=gl.SliceLayout(1, packed.type.layout))
        gl.store(
            packed_output
            + (row + packed_rows[:, None]) * (total_width // 2)
            + rep * 512
            + packed_columns[None, :],
            packed,
        )
        scale_groups = gl.arange(
            0, 32, layout=gl.SliceLayout(0, scale_byte.type.layout)
        )
        scale_rows = gl.arange(0, 1, layout=gl.SliceLayout(1, scale_byte.type.layout))
        _mxfp4_store_cdna4_scale(
            scale_output,
            scale_byte,
            row + scale_rows[:, None],
            rep * 32 + scale_groups[None, :],
            scale_stride_linear,
            scale_stride_mblock,
            scale_groups[None, :] >= 0,
            M_SWIZZLE=32,
            K_SWIZZLE=8,
        )

    # Finish clearing the consumed packs before advancing the row's stages.
    WAIT_STORES()
    for tile in gl.static_range(TILES):
        gl.store(epochs + row * TILES + tile, ((stages[tile] + 1) % 3).to(gl.int32))


@gluon.jit
def _add_and_send(
    program,
    part_ptr,
    epochs,
    regions,
    rows,
    rank: gl.constexpr,
    local_width: gl.constexpr,
    max_elements: gl.constexpr,
    PARTIAL_M: gl.constexpr,
    SPLIT_K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    PEER_SIGNAL_STORE_CACHE: gl.constexpr,
):
    """Add ``BLOCK_M`` rows of ``BLOCK_N`` columns over the K parts in split order, round to BF16, send to every rank."""
    WORLD_SIZE: gl.constexpr = len(regions)
    TILES: gl.constexpr = local_width // 512
    NUM_N: gl.constexpr = local_width // BLOCK_N
    row0 = (program // NUM_N) * BLOCK_M
    column0 = (program % NUM_N) * BLOCK_N
    layout: gl.constexpr = gl.BlockedLayout(
        [1, 8], [BLOCK_M, BLOCK_N // 8], [1, 1], [1, 0]
    )
    word_layout: gl.constexpr = gl.BlockedLayout(
        [1, 4], [BLOCK_M, BLOCK_N // 8], [1, 1], [1, 0]
    )
    offs_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, layout))
    offs_n = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, layout))
    valid = row0 + offs_m < rows
    # The stage of a row's mailbox tile. The gather of that row advances it only after this program's words arrived.
    word_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, word_layout))
    word_n = gl.arange(0, BLOCK_N // 2, layout=gl.SliceLayout(0, word_layout))
    word_valid = row0 + word_m < rows
    stage = (
        gl.load(
            epochs + (row0 + word_m) * TILES + column0 // 512, mask=word_valid, other=0
        ).to(gl.uint32)
        % 3
    )
    offsets = offs_m[:, None] * local_width + offs_n[None, :]
    base = gl.multiple_of(part_ptr + row0 * local_width + column0, 16)
    total = cdna4.buffer_load(ptr=base, offsets=offsets, mask=valid[:, None], other=0.0)
    for s in gl.static_range(1, SPLIT_K):
        total += cdna4.buffer_load(
            ptr=gl.multiple_of(base + s * (PARTIAL_M * local_width), 16),
            offsets=offsets,
            mask=valid[:, None],
            other=0.0,
        )
    low, high = gl.split(total.to(gl.bfloat16).reshape((BLOCK_M, BLOCK_N // 2, 2)))
    words = low.to(gl.uint16, bitcast=True).to(gl.uint32) | (
        high.to(gl.uint16, bitcast=True).to(gl.uint32) << 16
    )
    words = gl.convert_layout(_iris_sanitize_lamport_bf16x2(words), word_layout)
    stage_words: gl.constexpr = WORLD_SIZE * max_elements // 2
    peer_words: gl.constexpr = max_elements // 2
    slot = (
        ((stage * stage_words).to(gl.int32) + rank * peer_words)[:, None]
        + (row0 + word_m)[:, None] * (local_width // 2)
        + column0 // 2
        + word_n[None, :]
    )
    for delta in gl.static_range(1, WORLD_SIZE + 1):
        destination = _iris_group_heap_base((rank + delta) % WORLD_SIZE, regions)
        cdna4.buffer_store(
            words,
            gl.multiple_of(destination.to(gl.pointer_type(gl.uint32)), 16),
            slot,
            mask=word_valid[:, None],
            cache=PEER_SIGNAL_STORE_CACHE,
        )


@gluon.jit
def _route_row(
    row,
    partial_ptr,
    logits,
    bias,
    topk_ids,
    topk_weights,
    M,
    N: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    SPLIT_K: gl.constexpr,
    MULTIPLIER: gl.constexpr,
    TOPK: gl.constexpr,
    ROUTED_SCALING_FACTOR: gl.constexpr,
):
    """Add one row's router parts in split order, scale, store the logits, select the experts."""
    num_n: gl.constexpr = N // BLOCK_N
    TILE: gl.constexpr = BLOCK_M * BLOCK_N
    num_tiles = gl.cdiv(M, BLOCK_M) * num_n
    layout: gl.constexpr = gl.BlockedLayout([4], [64], [1], [0])
    column = gl.arange(0, N, layout=layout)
    offsets = (column // BLOCK_N) * TILE + column % BLOCK_N
    first = (row // BLOCK_M) * (num_n * TILE) + (row % BLOCK_M) * BLOCK_N
    partials = buffer.make_buffer_descriptor(
        partial_ptr, SPLIT_K * num_tiles * TILE * 4
    )
    total = buffer.load(partials, offsets, soffset=first, scope="sys")
    for split in gl.static_range(1, SPLIT_K):
        total += buffer.load(
            partials, offsets, soffset=first + split * num_tiles * TILE, scope="sys"
        )
    gl.store(logits + row * N + column, total * MULTIPLIER)
    # The top-k reads these logits back from other lanes: the fence keeps the
    # stores above the wait and the barrier keeps the loads below it.
    release_wait_vmem()
    gl.barrier()
    sigmoid_bias_topk_row_gfx950(
        row,
        logits,
        bias,
        topk_ids,
        topk_weights,
        N,
        1,
        1,
        TOPK,
        1,
        TOPK,
        1,
        N,
        TOPK,
        N,
        TOPK,
        True,
        ROUTED_SCALING_FACTOR,
        gl.float32,
        1,
    )


@gluon.jit(do_not_specialize=["rows", "part_ptr", "partial_ptr"])
def iris_lamport_allgather_parts_rmsnorm_mxfp4_topk(
    part_ptr,
    weight,
    packed_output,
    scale_output,
    region,
    epochs,
    regions,
    scale_stride_linear,
    scale_stride_mblock,
    logits,
    bias,
    topk_ids,
    topk_weights,
    partial_ptr,
    rows,
    rank: gl.constexpr,
    local_width: gl.constexpr,
    total_width: gl.constexpr,
    eps: gl.constexpr,
    weight_offset: gl.constexpr,
    max_elements: gl.constexpr,
    PARTIAL_M: gl.constexpr,
    SPLIT_K: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    PEER_SIGNAL_STORE_CACHE: gl.constexpr,
    WAIT_STORES: gl.constexpr,
    EXPERTS: gl.constexpr,
    TOPK: gl.constexpr,
    ROUTED_SCALING_FACTOR: gl.constexpr,
    ROUTER_BLOCK_M: gl.constexpr,
    ROUTER_BLOCK_N: gl.constexpr,
    ROUTER_SPLIT_K: gl.constexpr,
    MULTIPLIER: gl.constexpr,
):
    """The senders come first and wait for nobody, so the gathers behind them always get their words."""
    program = gl.program_id(0)
    senders = gl.cdiv(rows, BLOCK_M) * (local_width // BLOCK_N)
    if program < senders:
        _add_and_send(
            program,
            part_ptr,
            epochs,
            regions,
            rows,
            rank,
            local_width,
            max_elements,
            PARTIAL_M,
            SPLIT_K,
            BLOCK_M,
            BLOCK_N,
            PEER_SIGNAL_STORE_CACHE,
        )
    elif program < senders + rows:
        _gather_row(
            program - senders,
            weight,
            packed_output,
            scale_output,
            region,
            epochs,
            scale_stride_linear,
            scale_stride_mblock,
            len(regions),
            local_width,
            total_width,
            eps,
            weight_offset,
            max_elements,
            WAIT_STORES,
        )
    else:
        _route_row(
            program - senders - rows,
            partial_ptr,
            logits,
            bias,
            topk_ids,
            topk_weights,
            rows,
            EXPERTS,
            ROUTER_BLOCK_M,
            ROUTER_BLOCK_N,
            ROUTER_SPLIT_K,
            MULTIPLIER,
            TOPK,
            ROUTED_SCALING_FACTOR,
        )


def _router_config(rows: int, experts: int, hidden: int) -> tuple[int, ...]:
    """The split-K router's config; past its last bucket, the widest one."""
    buckets = _PREFERRED_SPLITK_CONFIGS[(experts, hidden)]
    return buckets[min((b for b in buckets if rows <= b), default=max(buckets))]


def supports_parts(rows: int, local_width: int, hidden: int, experts: int) -> bool:
    """Whether both launches take this problem."""
    key = (local_width, hidden)
    if not (
        rows <= MAX_ROWS
        and skinny.supports_gluon_mm_a16w16_skinny_gfx950(rows, *key)
        and skinny._SKINNY_CONFIGS[key].num_xcds == _XCDS
        and (experts, hidden) in _PREFERRED_SPLITK_CONFIGS
        and _router_config(rows, experts, hidden) is not None
    ):
        return False
    block_m, block_n, split_k, _, _ = _router_config(rows, experts, hidden)
    _, scratch_n, scratch_split_k, _, _ = _router_config(MAX_ROWS, experts, hidden)
    tiles = experts // block_n
    return (
        # The router programs take its column tiles and K slices whole.
        tiles * block_n == experts
        and _ROUTER_PROGRAMS % (tiles * split_k) == 0
        # Its parts, padded to whole row tiles, fit the scratch of MAX_ROWS rows.
        and split_k * triton.cdiv(rows, block_m) * block_m * experts
        <= experts // scratch_n * scratch_split_k * scratch_n * MAX_ROWS
    )


def _router_scratch(device: torch.device, experts: int, hidden: int) -> torch.Tensor:
    # Its key differs from the GEMM's scratch: both hold live parts at once.
    _, block_n, split_k, _, _ = _router_config(MAX_ROWS, experts, hidden)
    return _get_partial_scratch(
        device, experts // block_n, split_k, block_n, MAX_ROWS
    ).view(-1)


def launch_parts(
    hidden_states: torch.Tensor,
    projection: torch.Tensor,
    router_input: torch.Tensor,
    router_weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Store the pre-expert GEMM's and the router's FP32 parts; returns both."""
    rows, hidden = hidden_states.shape
    local_width, experts = projection.shape[0], router_weight.shape[0]
    device = hidden_states.device
    gemm_parts = skinny._partials(device, local_width, hidden)
    router_parts = _router_scratch(device, experts, hidden)
    skinny._check_aligned(
        activation=hidden_states, weight=projection, scratch=gemm_parts
    )
    row_tile = next(t for t in skinny.SKINNY_ROW_TILES if rows <= t)
    gemm = skinny._main_options(local_width, hidden, row_tile)
    block_m, block_n, split_k, waves, chunks = _router_config(rows, experts, hidden)
    row_tiles = triton.cdiv(rows, block_m)
    groups = _ROUTER_PROGRAMS // (experts // block_n * split_k)
    programs = local_width // skinny.SKINNY_BLOCK_N * gemm["SPLIT_K"]
    if waves != gemm["num_warps"]:
        raise RuntimeError("the router and the skinny GEMM need equal waves a program")
    iris_router_and_projection_parts[(programs + _ROUTER_PROGRAMS,)](
        hidden_states,
        projection,
        gemm_parts,
        router_input,
        router_weight,
        router_parts,
        rows,
        PRE_PROGRAMS=programs,
        PRE_N=local_width,
        K=hidden,
        PRE_BLOCK_M=gemm["BLOCK_M"],
        PRE_BLOCK_N=gemm["BLOCK_N"],
        PARTIAL_M=gemm["PARTIAL_M"],
        PRE_SPLIT_K=gemm["SPLIT_K"],
        NUM_XCDS=_XCDS,
        ROW_TILED=gemm["ROW_TILED"],
        N=experts,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        SPLIT_K=split_k,
        CHUNKS=chunks,
        GROUPS=groups,
        ROW_TILES=row_tiles,
        num_warps=waves,
        **extern_compile_options(),
    )
    return gemm_parts, router_parts


def launch_gather_parts(
    gemm_parts: torch.Tensor,
    router_parts: torch.Tensor,
    norm_weight: torch.Tensor,
    out: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    bias: torch.Tensor,
    regions: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    hidden: int,
    local_width: int,
    rank: int,
    eps: float,
    weight_offset: float,
    multiplier: float,
    routed_scaling_factor: float,
    max_elements: int,
    signal_store,
    wait_stores,
) -> None:
    """Fill ``out``: packed rows, scales, logits, top-k weights and ids."""
    packed, scales, logits, topk_weights, topk_ids = out
    region, epochs, peers = regions
    rows, experts = logits.shape
    block_m, block_n, split_k, _, _ = _router_config(rows, experts, hidden)
    senders = triton.cdiv(rows, _SEND_M) * (local_width // _SEND_N)
    iris_lamport_allgather_parts_rmsnorm_mxfp4_topk[(senders + 2 * rows,)](
        gemm_parts.view(-1),
        norm_weight,
        packed,
        scales,
        region,
        epochs,
        peers,
        scales.stride(0),
        scales.stride(1),
        logits,
        bias,
        topk_ids,
        topk_weights,
        router_parts,
        rows,
        rank=rank,
        local_width=local_width,
        total_width=norm_weight.shape[0],
        eps=eps,
        weight_offset=weight_offset,
        max_elements=max_elements,
        PARTIAL_M=skinny.SKINNY_PARTIAL_M,
        SPLIT_K=skinny._SKINNY_CONFIGS[(local_width, hidden)].split_k,
        BLOCK_M=_SEND_M,
        BLOCK_N=_SEND_N,
        PEER_SIGNAL_STORE_CACHE=signal_store,
        WAIT_STORES=wait_stores,
        EXPERTS=experts,
        TOPK=topk_ids.shape[1],
        ROUTED_SCALING_FACTOR=float(routed_scaling_factor),
        ROUTER_BLOCK_M=block_m,
        ROUTER_BLOCK_N=block_n,
        ROUTER_SPLIT_K=split_k,
        MULTIPLIER=float(multiplier),
        num_warps=1,
        **extern_compile_options(),
    )
