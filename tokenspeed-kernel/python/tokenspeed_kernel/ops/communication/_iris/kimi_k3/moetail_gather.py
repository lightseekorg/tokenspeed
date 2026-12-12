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

"""Project K3 decode rows' up-projection columns per rank and gather them.

The reduced routed latent is replicated on every rank after the MoE
all-reduce, so each rank normalizes it, projects only its column block of the
replicated ``[7168, 3584]`` up-projection (one eighth of the weight bytes),
adds the residual and the reduced shared-expert output, and pushes the block
through the K3 Lamport mailbox. One reducer program per row then waits for
every rank's block.

Past four rows the GEMV senders' per-row work outgrows the weight read, so
MFMA senders project 16 x 16 tiles instead and push each as one contiguous
block; reducers then gather 1024 elements of every slot at a time. CDNA5
projects the same tiles with WMMA senders at every row count.
"""

from tokenspeed_kernel._triton import gl, gluon, triton
from tokenspeed_kernel.ops.communication._iris.all_reduce import (
    _iris_lamport_push,
    _iris_sanitize_lamport_bf16,
    _iris_subgroup_any,
)
from tokenspeed_kernel.ops.communication._iris.kimi_k3 import (
    _K3_GATHER_GEMV_BLOCKS,
    _k3_gather_warmup_variants,
)
from tokenspeed_kernel.warmup import register_triton_warmup

hip_utils = triton.language.extra.hip.utils

# Each row's block starts on its own pair of 512-element Lamport tiles.
K3_GATHER_ROW_STRIDE = 1024
_ROW_STRIDE = gl.constexpr(K3_GATHER_ROW_STRIDE)
# _attnres_combine_kernel's chunk: two cover a 7168-wide row.
_MIX_BLOCK = gl.constexpr(4096)


@gluon.jit
def _k3moe_gather_send(
    latent_ptr,
    norm_weight_ptr,
    weight_ptr,
    prefix_ptr,
    shared_ptr,
    epochs,
    regions,
    program,
    M,
    latent_stride,
    prefix_stride,
    shared_stride,
    eps,
    RANK: gl.constexpr,
    WORLD_SIZE: gl.constexpr,
    K: gl.constexpr,
    LOCAL_WIDTH: gl.constexpr,
    ROW_STRIDE: gl.constexpr,
    MAX_ELEMENTS: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_K: gl.constexpr,
    WAVES_PER_OUTPUT: gl.constexpr,
    HAS_NORM: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    PEER_SIGNAL_STORE_CACHE: gl.constexpr,
):
    """Project OUTPUTS columns of every row into slot RANK of every mailbox.

    The program stages its normalized latent rows in LDS once, so the latent
    is read from L2 once per program rather than once per output subgroup.
    """
    OUTPUTS: gl.constexpr = NUM_WARPS // WAVES_PER_OUTPUT
    VECTOR: gl.constexpr = BLOCK_K // (64 * WAVES_PER_OUTPUT)
    layout: gl.constexpr = gl.BlockedLayout(
        [BLOCK_M, 1, VECTOR],
        [1, 1, 64],
        [1, OUTPUTS, WAVES_PER_OUTPUT],
        [2, 1, 0],
    )
    w_layout: gl.constexpr = gl.SliceLayout(0, layout)
    x_layout: gl.constexpr = gl.SliceLayout(1, layout)
    first = program * OUTPUTS
    outputs = first + gl.arange(0, OUTPUTS, layout=gl.SliceLayout(1, w_layout))
    w_columns = gl.arange(0, BLOCK_K, layout=gl.SliceLayout(0, w_layout))
    w_offsets = (outputs[:, None] * K + w_columns[None, :]).to(gl.int32)
    STEPS: gl.constexpr = K // BLOCK_K
    # One subgroup stages each K step of the latent, eight elements a lane.
    gl.static_assert(STEPS <= NUM_WARPS and BLOCK_K == 8 * 64)

    # Issue all weight loads first so the cold loads overlap the latent staging.
    weights = ()
    for step in gl.static_range(STEPS):
        weights += (
            gl.amd.cdna4.buffer_load(
                weight_ptr, w_offsets + step * BLOCK_K, cache=".cg"
            ),
        )

    # The epilogue operands and stages load behind the weights.
    store_layout: gl.constexpr = gl.BlockedLayout(
        [1, OUTPUTS], [64, 1], [NUM_WARPS, 1], [1, 0]
    )
    out_rows = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, store_layout))
    out_columns = first + gl.arange(0, OUTPUTS, layout=gl.SliceLayout(0, store_layout))
    valid = (out_rows < M)[:, None] & (out_columns >= 0)[None, :]
    columns = RANK * LOCAL_WIDTH + out_columns
    prefix = gl.amd.cdna4.buffer_load(
        prefix_ptr,
        (gl.multiple_of(out_rows * prefix_stride, 8)[:, None] + columns[None, :]).to(
            gl.int32
        ),
        mask=valid,
        other=0.0,
    )
    shared = gl.amd.cdna4.buffer_load(
        shared_ptr,
        (gl.multiple_of(out_rows * shared_stride, 8)[:, None] + columns[None, :]).to(
            gl.int32
        ),
        mask=valid,
        other=0.0,
    )
    elements = out_rows[:, None] * ROW_STRIDE + out_columns[None, :]
    # OUTPUTS divides the 512-element tile, so one store never spans two stages.
    stage = gl.load(epochs + elements // 512, mask=valid, other=0).to(gl.uint32) % 3

    # Stage the BF16 latent rows in LDS once per program; subgroup s loads K step s.
    latent_layout: gl.constexpr = gl.BlockedLayout(
        [1, 1, 8], [1, 1, 64], [NUM_WARPS, 1, 1], [2, 1, 0]
    )
    steps = gl.arange(
        0, NUM_WARPS, layout=gl.SliceLayout(1, gl.SliceLayout(2, latent_layout))
    )
    latent_rows = gl.arange(
        0, BLOCK_M, layout=gl.SliceLayout(0, gl.SliceLayout(2, latent_layout))
    )
    latent_columns = gl.arange(
        0, BLOCK_K, layout=gl.SliceLayout(0, gl.SliceLayout(1, latent_layout))
    )
    k_index = steps[:, None, None] * BLOCK_K + latent_columns[None, None, :]
    latent_valid = (steps < STEPS)[:, None, None] & (latent_rows < M)[None, :, None]
    # Strides are multiples of eight elements, so row loads stay 16-byte vectors.
    latent = gl.amd.cdna4.buffer_load(
        latent_ptr,
        (gl.multiple_of(latent_rows * latent_stride, 8)[None, :, None] + k_index).to(
            gl.int32
        ),
        mask=latent_valid,
        other=0.0,
    )
    if HAS_NORM:
        # Triton RMSNorm's FP32 ops and one BF16 rounding; only the sum order differs.
        x = latent.to(gl.float32)
        inverse_rms = gl.rsqrt(gl.sum(gl.sum(x * x, axis=2), axis=0) / K + eps)
        weight_steps = gl.arange(
            0, NUM_WARPS, layout=gl.SliceLayout(1, gl.SliceLayout(1, latent_layout))
        )
        norm_weight = gl.amd.cdna4.buffer_load(
            norm_weight_ptr,
            (weight_steps[:, None] * BLOCK_K + latent_columns[None, :]).to(gl.int32),
            mask=(weight_steps < STEPS)[:, None],
            other=0.0,
        ).to(gl.float32)
        latent = ((x * inverse_rms[None, :, None]) * norm_weight[:, None, :]).to(
            gl.bfloat16
        )
    staged = gl.allocate_shared_memory(
        gl.bfloat16,
        [NUM_WARPS * BLOCK_M, BLOCK_K],
        gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0]),
    )
    staged.store(gl.reshape(latent, [NUM_WARPS * BLOCK_M, BLOCK_K]))
    gl.barrier()

    accumulator = gl.zeros((BLOCK_M, OUTPUTS, BLOCK_K), gl.float32, layout=layout)
    for step in gl.static_range(STEPS):
        x = staged.slice(step * BLOCK_M, BLOCK_M, dim=0).load(x_layout).to(gl.float32)
        accumulator += x[:, None, :] * weights[step].to(gl.float32)[None, :, :]
    sums = gl.sum(accumulator, axis=2)

    # Add residual then shared output before one BF16 rounding, as the add3 epilogue.
    sums = gl.convert_layout(sums, store_layout)
    sums += prefix.to(gl.float32)
    sums += shared.to(gl.float32)
    values = _iris_sanitize_lamport_bf16(sums.to(gl.bfloat16))

    offsets = (
        (stage * (WORLD_SIZE * MAX_ELEMENTS)).to(gl.int32)
        + RANK * MAX_ELEMENTS
        + elements
    )
    published = ()
    for _ in gl.static_range(1, WORLD_SIZE):
        published += (values,)
    _iris_lamport_push(
        published,
        regions,
        0,
        offsets,
        valid,
        gl.program_id(0),
        RANK,
        WORLD_SIZE,
        PEER_SIGNAL_STORE_CACHE,
    )
    # Write through: the reducer may poll the own slot from another XCD.
    own = gl.multiple_of(regions[RANK].to(gl.pointer_type(gl.bfloat16)), 16)
    gl.amd.cdna4.buffer_store(values, own, offsets, mask=valid, cache=".wt")


@gluon.jit
def _k3moe_mfma_tile(
    latent_ptr,
    weight_ptr,
    prefix_ptr,
    shared_ptr,
    epochs,
    regions,
    staged_norm,
    staged_weights,
    row_tile,
    first_column,
    M,
    latent_stride,
    prefix_stride,
    shared_stride,
    eps,
    RANK: gl.constexpr,
    WORLD_SIZE: gl.constexpr,
    K: gl.constexpr,
    LOCAL_WIDTH: gl.constexpr,
    MAX_ELEMENTS: gl.constexpr,
    CHUNK: gl.constexpr,
    HAS_NORM: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    PEER_SIGNAL_STORE_CACHE: gl.constexpr,
    ROW_LAYOUT: gl.constexpr,
    COPY_WEIGHTS: gl.constexpr,
):
    """Project row tile ``row_tile`` against the column block staged in LDS.

    Returns the tile's sanitized values, mailbox offsets and mask for
    ``_iris_lamport_push``. ``COPY_WEIGHTS`` issues the block's copy behind
    this tile's latent loads; later tiles of the program find it complete.
    """
    STEPS: gl.constexpr = K // (NUM_WARPS * CHUNK)
    COLUMN_TILES: gl.constexpr = LOCAL_WIDTH // 16
    first_row = row_tile * 16
    mfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[NUM_WARPS, 1, 1],
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mfma, k_width=8)
    dot_b: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=mfma, k_width=8)

    # Every lane stores whole 32-bit words, so the reducers' empty test stays exact.
    store_layout: gl.constexpr = gl.BlockedLayout(
        [1, 4], [16, 4], [NUM_WARPS, 1], [1, 0]
    )
    tile_rows = gl.arange(0, 16, layout=gl.SliceLayout(1, store_layout))
    tile_columns = gl.arange(0, 16, layout=gl.SliceLayout(0, store_layout))
    out_rows = first_row + tile_rows
    out_columns = first_column + tile_columns
    # A run's tiles past the last row store nothing.
    valid = (out_rows < M)[:, None] & (out_columns >= 0)[None, :]
    columns = RANK * LOCAL_WIDTH + out_columns
    prefix = gl.amd.cdna4.buffer_load(
        prefix_ptr,
        (gl.multiple_of(out_rows * prefix_stride, 8)[:, None] + columns[None, :]).to(
            gl.int32
        ),
        mask=valid,
        other=0.0,
    )
    shared = gl.amd.cdna4.buffer_load(
        shared_ptr,
        (gl.multiple_of(out_rows * shared_stride, 8)[:, None] + columns[None, :]).to(
            gl.int32
        ),
        mask=valid,
        other=0.0,
    )
    if ROW_LAYOUT:
        # 16 columns never span the 512-column tile boundary of a row's block.
        elements = out_rows[:, None] * _ROW_STRIDE + out_columns[None, :]
        stage = gl.load(epochs + elements // 512, mask=valid, other=0).to(gl.uint32) % 3
    else:
        # One contiguous 256-element tile: 512-byte stores per peer, in one Lamport tile.
        block = (row_tile * COLUMN_TILES + first_column // 16) * 256
        elements = block + tile_rows[:, None] * 16 + tile_columns[None, :]
        stage = (
            gl.load(epochs + block // 512, mask=first_row < M, other=0).to(gl.uint32)
            % 3
        )

    # Load latent as whole 128-byte lines and move it to the operand layout through LDS.
    latent_layout: gl.constexpr = gl.BlockedLayout(
        [1, 1, 8], [1, 8, 8], [NUM_WARPS, 1, 1], [2, 1, 0]
    )
    a_slices = gl.arange(
        0, NUM_WARPS, layout=gl.SliceLayout(1, gl.SliceLayout(2, latent_layout))
    )
    a_rows = first_row + gl.arange(
        0, 16, layout=gl.SliceLayout(0, gl.SliceLayout(2, latent_layout))
    )
    a_k = gl.arange(
        0, CHUNK, layout=gl.SliceLayout(0, gl.SliceLayout(1, latent_layout))
    )
    k_offsets = a_slices[:, None, None] * CHUNK + a_k[None, None, :]
    # Rows past M repeat row M - 1 instead of masking; rows never mix or get stored.
    a_rows = gl.minimum(a_rows, M - 1)
    # Strides are multiples of eight elements, so row loads stay 16-byte vectors.
    a_offsets = (
        gl.multiple_of(a_rows * latent_stride, 8)[None, :, None] + k_offsets
    ).to(gl.int32)
    latent = ()
    for step in gl.static_range(STEPS):
        latent += (
            gl.amd.cdna4.buffer_load(latent_ptr, a_offsets + step * NUM_WARPS * CHUNK),
        )
    operands = ()
    for step in gl.static_range(STEPS):
        operands += (gl.convert_layout(latent[step], dot_a),)
    latent = operands
    if COPY_WEIGHTS:
        # Copy the weight block to LDS in whole 128-byte lines before the norm runs.
        copy_layout: gl.constexpr = gl.BlockedLayout(
            [1, 8, 1], [1, 8, 8], [NUM_WARPS, 1, 1], [1, 2, 0]
        )
        b_slices = gl.arange(
            0, NUM_WARPS, layout=gl.SliceLayout(1, gl.SliceLayout(2, copy_layout))
        )
        b_k = gl.arange(
            0, CHUNK, layout=gl.SliceLayout(0, gl.SliceLayout(2, copy_layout))
        )
        b_columns = first_column + gl.arange(
            0, 16, layout=gl.SliceLayout(0, gl.SliceLayout(1, copy_layout))
        )
        b_offsets = (
            b_slices[:, None, None] * CHUNK
            + b_k[None, :, None]
            + b_columns[None, None, :] * K
        ).to(gl.int32)
        for step in gl.static_range(STEPS):
            gl.amd.cdna4.async_copy.buffer_load_to_shared(
                staged_weights[step],
                weight_ptr,
                b_offsets + step * NUM_WARPS * CHUNK,
                cache_modifier=".cg",
            )
            gl.amd.cdna4.async_copy.commit_group()

    if HAS_NORM:
        # Triton RMSNorm's FP32 ops and one BF16 rounding; only the sum order differs.
        gl.amd.cdna4.async_copy.wait_group(STEPS)
        gl.barrier()
        squares = gl.zeros((NUM_WARPS, 16), gl.float32, gl.SliceLayout(2, dot_a))
        for step in gl.static_range(STEPS):
            x = latent[step].to(gl.float32)
            squares += gl.sum(x * x, axis=2)
        inverse_rms = gl.rsqrt(gl.sum(squares, axis=0) / K + eps)
        normalized = ()
        for step in gl.static_range(STEPS):
            x = latent[step].to(gl.float32)
            normalized += (
                (
                    (x * inverse_rms[None, :, None])
                    * gl.amd.cdna4.async_copy.load_shared_relaxed(
                        staged_norm.index(step), dot_a
                    ).to(gl.float32)
                ).to(gl.bfloat16),
            )
        latent = normalized

    accumulator = gl.zeros((NUM_WARPS, 16, 16), gl.float32, mfma)
    for step in gl.static_range(STEPS):
        # Subgroup s reads only the slice it copied itself.
        gl.amd.cdna4.async_copy.wait_group(STEPS - 1 - step)
        weights = gl.amd.cdna4.async_copy.load_shared_relaxed(
            staged_weights[step], dot_b
        )
        accumulator = gl.amd.cdna4.mfma(latent[step], weights, accumulator)
    sums = gl.convert_layout(gl.sum(accumulator, axis=0), store_layout)

    # Add residual then shared output before one BF16 rounding, as the add3 epilogue.
    sums += prefix.to(gl.float32)
    sums += shared.to(gl.float32)
    values = _iris_sanitize_lamport_bf16(sums.to(gl.bfloat16))
    offsets = (
        (stage * (WORLD_SIZE * MAX_ELEMENTS)).to(gl.int32)
        + RANK * MAX_ELEMENTS
        + elements
    )
    return values, offsets, valid


@gluon.jit
def _k3moe_mfma_send(
    latent_ptr,
    norm_weight_ptr,
    weight_ptr,
    prefix_ptr,
    shared_ptr,
    epochs,
    regions,
    program,
    M,
    latent_stride,
    prefix_stride,
    shared_stride,
    eps,
    RANK: gl.constexpr,
    WORLD_SIZE: gl.constexpr,
    K: gl.constexpr,
    LOCAL_WIDTH: gl.constexpr,
    MAX_ELEMENTS: gl.constexpr,
    CHUNK: gl.constexpr,
    HAS_NORM: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    PEER_SIGNAL_STORE_CACHE: gl.constexpr,
    ROW_LAYOUT: gl.constexpr,
    RUN: gl.constexpr,
):
    """Project a 16-column tile of RUN row tiles into slot RANK of every mailbox.

    Subgroup s owns the CHUNK-wide K slices s, s + NUM_WARPS, ... of a tile:
    it copies their weights to LDS, loads their latent and moves it into MFMA
    operand registers, and runs one MFMA chain over them; the subgroups'
    partial tiles are then summed. The program's whole weight block is in
    flight at once and serves each of its row tiles. Every tile is pushed
    after the last one is projected, because a load's wait also waits for
    the stores issued before it. ``ROW_LAYOUT`` stores each row of a tile in
    that row's block, as ``_k3moe_gather_send`` does, instead of the tile as
    one block.
    """
    gl.static_assert(K % (NUM_WARPS * CHUNK) == 0)
    STEPS: gl.constexpr = K // (NUM_WARPS * CHUNK)
    COLUMN_TILES: gl.constexpr = LOCAL_WIDTH // 16
    first_tile = (program // COLUMN_TILES) * RUN
    first_column = (program % COLUMN_TILES) * 16

    # L2 operands load before the weights, as loads complete in order; norm via LDS.
    norm_layout: gl.constexpr = gl.BlockedLayout(
        [1, 1, 8], [8, 1, 8], [1, 1, NUM_WARPS], [2, 1, 0]
    )
    staged_norm = gl.allocate_shared_memory(
        norm_weight_ptr.dtype.element_ty,
        [STEPS, NUM_WARPS, 1, CHUNK],
        gl.SwizzledSharedLayout(1, 1, 1, order=[2, 1, 0]),
    )
    if HAS_NORM:
        n_slices = gl.arange(
            0, NUM_WARPS, layout=gl.SliceLayout(1, gl.SliceLayout(2, norm_layout))
        )
        n_k = gl.arange(
            0, CHUNK, layout=gl.SliceLayout(0, gl.SliceLayout(1, norm_layout))
        )
        n_offsets = (n_slices[:, None, None] * CHUNK + n_k[None, None, :]).to(gl.int32)
        for step in gl.static_range(STEPS):
            gl.amd.cdna4.async_copy.buffer_load_to_shared(
                staged_norm.index(step),
                norm_weight_ptr,
                n_offsets + step * NUM_WARPS * CHUNK,
            )
        gl.amd.cdna4.async_copy.commit_group()
    gl.static_assert(CHUNK == 64)
    staged_weights = ()
    for step in gl.static_range(STEPS):
        staged_weights += (
            gl.allocate_shared_memory(
                weight_ptr.dtype.element_ty,
                [NUM_WARPS, CHUNK, 16],
                gl.SwizzledSharedLayout(8, 1, 8, order=[1, 2, 0]),
            ),
        )
    tiles = ()
    for run in gl.static_range(RUN):
        tiles += (
            _k3moe_mfma_tile(
                latent_ptr,
                weight_ptr,
                prefix_ptr,
                shared_ptr,
                epochs,
                regions,
                staged_norm,
                staged_weights,
                first_tile + run,
                first_column,
                M,
                latent_stride,
                prefix_stride,
                shared_stride,
                eps,
                RANK,
                WORLD_SIZE,
                K,
                LOCAL_WIDTH,
                MAX_ELEMENTS,
                CHUNK,
                HAS_NORM,
                NUM_WARPS,
                PEER_SIGNAL_STORE_CACHE,
                ROW_LAYOUT,
                run == 0,
            ),
        )
    own = gl.multiple_of(regions[RANK].to(gl.pointer_type(gl.bfloat16)), 16)
    for run in gl.static_range(RUN):
        values, offsets, valid = tiles[run]
        published = ()
        for _ in gl.static_range(1, WORLD_SIZE):
            published += (values,)
        _iris_lamport_push(
            published,
            regions,
            0,
            offsets,
            valid,
            gl.program_id(0),
            RANK,
            WORLD_SIZE,
            PEER_SIGNAL_STORE_CACHE,
        )
        # Write through: the reducer may poll the own slot from another XCD.
        gl.amd.cdna4.buffer_store(values, own, offsets, mask=valid, cache=".wt")


@gluon.jit
def _k3moe_wmma_send(
    latent_ptr,
    norm_weight_ptr,
    weight_ptr,
    prefix_ptr,
    shared_ptr,
    epochs,
    regions,
    program,
    M,
    latent_stride,
    prefix_stride,
    shared_stride,
    eps,
    RANK: gl.constexpr,
    WORLD_SIZE: gl.constexpr,
    K: gl.constexpr,
    LOCAL_WIDTH: gl.constexpr,
    MAX_ELEMENTS: gl.constexpr,
    CHUNK: gl.constexpr,
    HAS_NORM: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    PEER_SIGNAL_STORE_CACHE: gl.constexpr,
):
    """``_k3moe_mfma_send``'s contiguous tile with CDNA5 WMMA.

    Subgroup s owns the CHUNK-wide K slices s, s + NUM_WARPS, ... of the tile:
    it copies their weights to LDS, loads their latent straight into WMMA
    operand registers, and runs one WMMA chain over them; the subgroups'
    partial tiles are then summed. A tile's whole weight block is in flight
    at once.
    """
    gl.static_assert(NUM_WARPS == 8 and CHUNK == 64)
    gl.static_assert(K % (NUM_WARPS * CHUNK) == 0)
    STEPS: gl.constexpr = K // (NUM_WARPS * CHUNK)
    COLUMN_TILES: gl.constexpr = LOCAL_WIDTH // 16
    first_row = (program // COLUMN_TILES) * 16
    first_column = (program % COLUMN_TILES) * 16
    # One subgroup a batch of the [slice, row, column] accumulator.
    wmma: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3,
        transposed=True,
        warp_bases=[[1, 0, 0], [2, 0, 0], [4, 0, 0]],
        reg_bases=[],
        instr_shape=[16, 16, 32],
        rank=3,
    )
    dot_a: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=wmma, k_width=8)
    dot_b: gl.constexpr = gl.DotOperandLayout(operand_index=1, parent=wmma, k_width=8)

    # Copies complete apart from loads: the norm group, then the weight block,
    # go first, so the weights' HBM latency overlaps the latent's L2 latency.
    if HAS_NORM:
        norm_layout: gl.constexpr = gl.BlockedLayout(
            [1, 1, 8], [4, 1, 8], [1, 1, NUM_WARPS], [2, 1, 0]
        )
        n_slices = gl.arange(
            0, NUM_WARPS, layout=gl.SliceLayout(1, gl.SliceLayout(2, norm_layout))
        )
        n_k = gl.arange(
            0, CHUNK, layout=gl.SliceLayout(0, gl.SliceLayout(1, norm_layout))
        )
        n_offsets = n_slices[:, None, None] * CHUNK + n_k[None, None, :]
        staged_norm = gl.allocate_shared_memory(
            norm_weight_ptr.dtype.element_ty,
            [STEPS, NUM_WARPS, 1, CHUNK],
            gl.SwizzledSharedLayout(1, 1, 1, order=[2, 1, 0]),
        )
        for step in gl.static_range(STEPS):
            gl.amd.cdna5.async_copy.global_to_shared(
                staged_norm.index(step),
                norm_weight_ptr + n_offsets + step * NUM_WARPS * CHUNK,
            )
        gl.amd.cdna5.async_copy.commit_group()
    copy_layout: gl.constexpr = gl.BlockedLayout(
        [1, 8, 1], [1, 8, 4], [NUM_WARPS, 1, 1], [1, 2, 0]
    )
    b_slices = gl.arange(
        0, NUM_WARPS, layout=gl.SliceLayout(1, gl.SliceLayout(2, copy_layout))
    )
    b_k = gl.arange(0, CHUNK, layout=gl.SliceLayout(0, gl.SliceLayout(2, copy_layout)))
    b_columns = first_column + gl.arange(
        0, 16, layout=gl.SliceLayout(0, gl.SliceLayout(1, copy_layout))
    )
    b_offsets = (
        b_slices[:, None, None] * CHUNK
        + b_k[None, :, None]
        + b_columns[None, None, :] * K
    )
    staged_weights = ()
    for step in gl.static_range(STEPS):
        staged_weights += (
            gl.allocate_shared_memory(
                weight_ptr.dtype.element_ty,
                [NUM_WARPS, CHUNK, 16],
                gl.SwizzledSharedLayout(8, 1, 8, order=[1, 2, 0]),
            ),
        )
    for step in gl.static_range(STEPS):
        gl.amd.cdna5.async_copy.global_to_shared(
            staged_weights[step],
            weight_ptr + b_offsets + step * NUM_WARPS * CHUNK,
            cache_modifier=".cg",
        )
    gl.amd.cdna5.async_copy.commit_group()

    # Every lane stores whole 32-bit words, so the reducers' empty test stays exact.
    store_layout: gl.constexpr = gl.BlockedLayout(
        [1, 4], [8, 4], [NUM_WARPS, 1], [1, 0]
    )
    tile_rows = gl.arange(0, 16, layout=gl.SliceLayout(1, store_layout))
    tile_columns = gl.arange(0, 16, layout=gl.SliceLayout(0, store_layout))
    out_rows = first_row + tile_rows
    out_columns = first_column + tile_columns
    valid = (out_rows < M)[:, None] & (out_columns >= 0)[None, :]
    columns = RANK * LOCAL_WIDTH + out_columns
    prefix = gl.amd.cdna4.buffer_load(
        prefix_ptr,
        (gl.multiple_of(out_rows * prefix_stride, 8)[:, None] + columns[None, :]).to(
            gl.int32
        ),
        mask=valid,
        other=0.0,
    )
    shared = gl.amd.cdna4.buffer_load(
        shared_ptr,
        (gl.multiple_of(out_rows * shared_stride, 8)[:, None] + columns[None, :]).to(
            gl.int32
        ),
        mask=valid,
        other=0.0,
    )
    # One contiguous 256-element tile: 512-byte stores per peer, in one Lamport tile.
    block = program * 256
    elements = block + tile_rows[:, None] * 16 + tile_columns[None, :]
    stage = gl.load(epochs + block // 512).to(gl.uint32) % 3

    a_slices = gl.arange(
        0, NUM_WARPS, layout=gl.SliceLayout(1, gl.SliceLayout(2, dot_a))
    )
    a_rows = first_row + gl.arange(
        0, 16, layout=gl.SliceLayout(0, gl.SliceLayout(2, dot_a))
    )
    a_k = gl.arange(0, CHUNK, layout=gl.SliceLayout(0, gl.SliceLayout(1, dot_a)))
    # Rows past M repeat row M - 1 instead of masking; rows never mix or get stored.
    a_rows = gl.minimum(a_rows, M - 1)
    # Strides are multiples of eight elements, so row loads stay 16-byte vectors.
    a_offsets = (
        gl.multiple_of(a_rows * latent_stride, 8)[None, :, None]
        + a_slices[:, None, None] * CHUNK
        + a_k[None, None, :]
    ).to(gl.int32)
    latent = ()
    for step in gl.static_range(STEPS):
        latent += (
            gl.amd.cdna4.buffer_load(latent_ptr, a_offsets + step * NUM_WARPS * CHUNK),
        )
    # Keep the norm from starting before every copy and load has issued.
    gl.amd.hint.sched_barrier()

    if HAS_NORM:
        # Triton RMSNorm's FP32 ops and one BF16 rounding; only the sum order differs.
        # The sum of squares' exchange publishes every subgroup's norm copy.
        gl.amd.cdna5.async_copy.wait_group(1)
        squares = gl.zeros((NUM_WARPS, 16), gl.float32, gl.SliceLayout(2, dot_a))
        for step in gl.static_range(STEPS):
            x = latent[step].to(gl.float32)
            squares += gl.sum(x * x, axis=2)
        inverse_rms = gl.rsqrt(gl.sum(squares, axis=0) / K + eps)
        normalized = ()
        for step in gl.static_range(STEPS):
            x = latent[step].to(gl.float32)
            normalized += (
                (
                    (x * inverse_rms[None, :, None])
                    * staged_norm.index(step).load(dot_a).to(gl.float32)
                ).to(gl.bfloat16),
            )
        latent = normalized

    # The block lands at once; a chain of waits would add a barrier a step.
    gl.amd.cdna5.async_copy.wait_group(0)
    accumulator = gl.zeros((NUM_WARPS, 16, 16), gl.float32, wmma)
    for step in gl.static_range(STEPS):
        accumulator = gl.amd.cdna5.wmma(
            latent[step], staged_weights[step].load(dot_b), accumulator
        )
    # Sum the subgroups' partial tiles in one LDS exchange: each thread reads
    # every subgroup's copy of its store_layout elements.
    sum_layout: gl.constexpr = gl.BlockedLayout(
        [NUM_WARPS, 1, 4], [1, 8, 4], [1, NUM_WARPS, 1], [2, 1, 0]
    )
    partials = gl.allocate_shared_memory(
        gl.float32,
        [NUM_WARPS, 16, 16],
        gl.SwizzledSharedLayout(1, 1, 1, order=[2, 1, 0]),
    )
    partials.store(accumulator)
    gl.barrier()
    sums = gl.convert_layout(
        gl.sum(partials.load(sum_layout), axis=0), store_layout
    )

    # Add residual then shared output before one BF16 rounding, as the add3 epilogue.
    sums += prefix.to(gl.float32)
    sums += shared.to(gl.float32)
    values = _iris_sanitize_lamport_bf16(sums.to(gl.bfloat16))

    offsets = (
        (stage * (WORLD_SIZE * MAX_ELEMENTS)).to(gl.int32)
        + RANK * MAX_ELEMENTS
        + elements
    )
    published = ()
    for _ in gl.static_range(1, WORLD_SIZE):
        published += (values,)
    _iris_lamport_push(
        published,
        regions,
        0,
        offsets,
        valid,
        gl.program_id(0),
        RANK,
        WORLD_SIZE,
        PEER_SIGNAL_STORE_CACHE,
    )
    # Write through: the reducer may poll the own slot from another XCD.
    own = gl.multiple_of(regions[RANK].to(gl.pointer_type(gl.bfloat16)), 16)
    gl.amd.cdna4.buffer_store(values, own, offsets, mask=valid, cache=".wt")


@gluon.jit
def _k3moe_gather_reduce(
    region,
    epochs,
    out_ptr,
    row,
    WORLD_SIZE: gl.constexpr,
    LOCAL_WIDTH: gl.constexpr,
    ROW_STRIDE: gl.constexpr,
    MAX_ELEMENTS: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    """Wait for, copy out and clear every slot's block of ``row``."""
    gl.static_assert(WORLD_SIZE == 8)
    # One subgroup polls each slot.
    gl.static_assert(NUM_WARPS == WORLD_SIZE)
    gl.static_assert(ROW_STRIDE == 1024 and LOCAL_WIDTH <= ROW_STRIDE)
    SLOT_WORDS: gl.constexpr = ROW_STRIDE // 2
    WORDS: gl.constexpr = SLOT_WORDS // 64
    # Thread t polls WORDS words of slot t // 64, so a retry votes with one lane mask.
    layout: gl.constexpr = gl.BlockedLayout([1, WORDS], [64, 1], [NUM_WARPS, 1], [1, 0])
    thread = gl.arange(0, 64 * NUM_WARPS, layout=gl.SliceLayout(1, layout))
    word = gl.arange(0, WORDS, layout=gl.SliceLayout(0, layout))
    slot = thread // 64
    first = (thread % 64) * WORDS
    valid = (first < LOCAL_WIDTH // 2)[:, None] & (word >= 0)[None, :]
    # The block's two tiles may sit on different stages.
    tile = (row * ROW_STRIDE) // 512
    low_stage = gl.load(epochs + tile).to(gl.uint32) % 3
    high_stage = gl.load(epochs + tile + 1).to(gl.uint32) % 3
    stage = gl.where(first < 256, low_stage, high_stage)
    base = (
        (stage * (WORLD_SIZE * MAX_ELEMENTS // 2)).to(gl.int32)
        + slot * (MAX_ELEMENTS // 2)
        + row * SLOT_WORDS
        + first
    )
    mailbox = gl.multiple_of(base, WORDS)[:, None] + word[None, :]
    words_ptr = gl.multiple_of(region.to(gl.pointer_type(gl.uint32), bitcast=True), 16)
    # Payloads exclude -0.0 and words are whole, so a high half of 0x8000 means empty.
    payload = gl.amd.cdna4.buffer_load(
        words_ptr, mailbox, mask=valid, other=0, cache=".cv"
    )
    while _iris_subgroup_any(
        gl.max((valid & ((payload >> 16) == 0x8000)).to(gl.int32), 1)
    ):
        payload = gl.amd.cdna4.buffer_load(
            words_ptr, mailbox, mask=valid, other=0, cache=".cv"
        )
    gl.amd.cdna4.buffer_store(
        gl.full_like(payload, 0x80000000), words_ptr, mailbox, mask=valid, cache=".wt"
    )
    out_words = gl.multiple_of(out_ptr.to(gl.pointer_type(gl.uint32), bitcast=True), 16)
    out_base = row * (WORLD_SIZE * LOCAL_WIDTH // 2) + slot * (LOCAL_WIDTH // 2) + first
    gl.amd.cdna4.buffer_store(
        payload,
        out_words,
        (gl.multiple_of(out_base, WORDS)[:, None] + word[None, :]).to(gl.int32),
        mask=valid,
    )
    # All subgroups have left the poll, so local senders have read this row's stages.
    gl.barrier()
    gl.store(epochs + tile, ((low_stage + 1) % 3).to(gl.int32))
    gl.store(epochs + tile + 1, ((high_stage + 1) % 3).to(gl.int32))


@gluon.jit
def _k3moe_tile_gather_reduce(
    region,
    epochs,
    out_ptr,
    reducer,
    M,
    WORLD_SIZE: gl.constexpr,
    LOCAL_WIDTH: gl.constexpr,
    MAX_ELEMENTS: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    """Wait for, copy out and clear every slot's 1024 elements of ``reducer``.

    A slot holds each 16-row tile of its rows as LOCAL_WIDTH // 16 blocks of
    16 x 16 elements, so block elements ``[reducer * 1024, reducer * 1024 +
    1024)`` are four column tiles of one row tile.
    """
    gl.static_assert(WORLD_SIZE == 8)
    # One subgroup polls each slot.
    gl.static_assert(NUM_WARPS == WORLD_SIZE)
    gl.static_assert((16 * LOCAL_WIDTH) % 1024 == 0)
    REDUCERS_PER_ROW_TILE: gl.constexpr = 16 * LOCAL_WIDTH // 1024
    SUBGROUP_SIZE: gl.constexpr = hip_utils.num_threads() // hip_utils.num_warps()
    # Thread t polls 8 words of slot t // 64, so a wave64 retry votes with one
    # lane mask; a wave32 lane owns threads 2l and 2l + 1.
    layout: gl.constexpr = gl.BlockedLayout(
        [64 // SUBGROUP_SIZE, 8], [SUBGROUP_SIZE, 1], [NUM_WARPS, 1], [1, 0]
    )
    thread = gl.arange(0, 64 * NUM_WARPS, layout=gl.SliceLayout(1, layout))
    word = gl.arange(0, 8, layout=gl.SliceLayout(0, layout))
    slot = thread // 64
    lane = thread % 64
    within = (reducer % REDUCERS_PER_ROW_TILE) * 1024 + lane * 16
    row = (reducer // REDUCERS_PER_ROW_TILE) * 16 + (within % 256) // 16
    column = slot * LOCAL_WIDTH + (within // 256) * 16
    valid = (row < M)[:, None] & (word >= 0)[None, :]
    # The block's two tiles may sit on different stages.
    tile = reducer * 2
    low_stage = gl.load(epochs + tile).to(gl.uint32) % 3
    high_stage = gl.load(epochs + tile + 1).to(gl.uint32) % 3
    stage = gl.where(lane < 32, low_stage, high_stage)
    base = (
        (stage * (WORLD_SIZE * MAX_ELEMENTS // 2)).to(gl.int32)
        + slot * (MAX_ELEMENTS // 2)
        + reducer * 512
        + lane * 8
    )
    mailbox = gl.multiple_of(base, 8)[:, None] + word[None, :]
    words_ptr = gl.multiple_of(region.to(gl.pointer_type(gl.uint32), bitcast=True), 16)
    # Payloads exclude -0.0 and words are whole, so a high half of 0x8000 means empty.
    payload = gl.amd.cdna4.buffer_load(
        words_ptr, mailbox, mask=valid, other=0, cache=".cv"
    )
    while _iris_subgroup_any(
        gl.max((valid & ((payload >> 16) == 0x8000)).to(gl.int32), 1)
    ):
        payload = gl.amd.cdna4.buffer_load(
            words_ptr, mailbox, mask=valid, other=0, cache=".cv"
        )
    gl.amd.cdna4.buffer_store(
        gl.full_like(payload, 0x80000000), words_ptr, mailbox, mask=valid, cache=".wt"
    )
    out_words = gl.multiple_of(out_ptr.to(gl.pointer_type(gl.uint32), bitcast=True), 16)
    out_base = (row * (WORLD_SIZE * LOCAL_WIDTH) + column) // 2
    gl.amd.cdna4.buffer_store(
        payload,
        out_words,
        (gl.multiple_of(out_base, 8)[:, None] + word[None, :]).to(gl.int32),
        mask=valid,
    )
    # All subgroups have left the poll, so local senders have read this block's stage.
    gl.barrier()
    gl.store(epochs + tile, ((low_stage + 1) % 3).to(gl.int32))
    gl.store(epochs + tile + 1, ((high_stage + 1) % 3).to(gl.int32))


@gluon.jit
def _k3moe_row_slots(
    columns,
    row,
    low_stage,
    high_stage,
    WORLD_SIZE: gl.constexpr,
    LOCAL_WIDTH: gl.constexpr,
    MAX_ELEMENTS: gl.constexpr,
):
    """Mailbox elements of ``row``'s output ``columns``, eight a lane: column c
    is item c % LOCAL_WIDTH of slot c // LOCAL_WIDTH's row block."""
    local = columns % LOCAL_WIDTH
    stage = gl.where(local < 512, low_stage, high_stage)
    slots = (
        (stage * (WORLD_SIZE * MAX_ELEMENTS)).to(gl.int32)
        + (columns // LOCAL_WIDTH) * MAX_ELEMENTS
        + row * _ROW_STRIDE
        + local
    )
    # A lane's eight columns share a slot and a tile, so its loads stay 16-byte words.
    return gl.max_contiguous(gl.multiple_of(slots, 8), 8)


@gluon.jit
def _k3moe_row_missing(values, columns, mask):
    """One flag a lane: whether any of its words still holds the empty marker."""
    # Payloads exclude -0.0 and words are whole, so a high half of 0x8000 means empty.
    empty = mask & (columns % 2 == 1) & (values.to(gl.uint16, bitcast=True) == 0x8000)
    return gl.max(gl.reshape(empty.to(gl.int32), [columns.shape[0] // 8, 8]), axis=1)


@gluon.jit
def _k3moe_mix_finish(
    region,
    epochs,
    out_ptr,
    row,
    mix_weight_ptr,
    mix_norm_ptr,
    mix_m_ptr,
    mix_s_ptr,
    mix_acc_ptr,
    mixed_ptr,
    mix_eps,
    WORLD_SIZE: gl.constexpr,
    LOCAL_WIDTH: gl.constexpr,
    MAX_ELEMENTS: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    """Gather ``row`` as ``_k3moe_gather_reduce`` does, then mix it into the
    next layer's attention input.

    The mix is ``_attnres_combine_kernel``'s with one term, the rounded mix
    and the out-norm, in that kernel's 4096-wide chunks, layout and operation
    order, so its bits match: weights ``mix_weight_ptr``, out-norm weights
    ``mix_norm_ptr`` and the block partial (``mix_m_ptr``, ``mix_s_ptr``,
    ``mix_acc_ptr``) by row.
    """
    HIDDEN: gl.constexpr = WORLD_SIZE * LOCAL_WIDTH
    gl.static_assert(_MIX_BLOCK < HIDDEN and HIDDEN <= 2 * _MIX_BLOCK)
    gl.static_assert(LOCAL_WIDTH % 8 == 0 and LOCAL_WIDTH <= _ROW_STRIDE)
    gl.static_assert(8 * 64 * NUM_WARPS == _MIX_BLOCK)
    layout: gl.constexpr = gl.BlockedLayout([8], [64], [NUM_WARPS], [0])
    col0 = gl.arange(0, _MIX_BLOCK, layout=layout)
    col1 = _MIX_BLOCK + col0
    mask0 = col0 < HIDDEN
    mask1 = col1 < HIDDEN
    row_offsets = row * HIDDEN
    # None of the mix operands depends on the gather.
    wp0 = gl.amd.cdna4.buffer_load(mix_weight_ptr, col0, mask=mask0, other=0.0)
    wp1 = gl.amd.cdna4.buffer_load(mix_weight_ptr, col1, mask=mask1, other=0.0)
    ow0 = gl.amd.cdna4.buffer_load(mix_norm_ptr, col0, mask=mask0, other=0.0)
    ow1 = gl.amd.cdna4.buffer_load(mix_norm_ptr, col1, mask=mask1, other=0.0)
    m_b = gl.load(mix_m_ptr + row)
    s_b = gl.load(mix_s_ptr + row)
    a0 = gl.amd.cdna4.buffer_load(
        mix_acc_ptr, row_offsets + col0, mask=mask0, other=0.0
    )
    a1 = gl.amd.cdna4.buffer_load(
        mix_acc_ptr, row_offsets + col1, mask=mask1, other=0.0
    )

    low_stage = gl.load(epochs + 2 * row).to(gl.uint32) % 3
    high_stage = gl.load(epochs + 2 * row + 1).to(gl.uint32) % 3
    slots0 = _k3moe_row_slots(
        col0, row, low_stage, high_stage, WORLD_SIZE, LOCAL_WIDTH, MAX_ELEMENTS
    )
    slots1 = _k3moe_row_slots(
        col1, row, low_stage, high_stage, WORLD_SIZE, LOCAL_WIDTH, MAX_ELEMENTS
    )
    v0 = gl.amd.cdna4.buffer_load(region, slots0, mask=mask0, other=0.0, cache=".cv")
    v1 = gl.amd.cdna4.buffer_load(region, slots1, mask=mask1, other=0.0, cache=".cv")
    while _iris_subgroup_any(
        _k3moe_row_missing(v0, col0, mask0) | _k3moe_row_missing(v1, col1, mask1)
    ):
        v0 = gl.amd.cdna4.buffer_load(
            region, slots0, mask=mask0, other=0.0, cache=".cv"
        )
        v1 = gl.amd.cdna4.buffer_load(
            region, slots1, mask=mask1, other=0.0, cache=".cv"
        )
    sentinel = (
        gl.where(col0 % 2 == 0, 0, 0x8000).to(gl.uint16).to(gl.bfloat16, bitcast=True)
    )
    gl.amd.cdna4.buffer_store(sentinel, region, slots0, mask=mask0, cache=".wt")
    gl.amd.cdna4.buffer_store(sentinel, region, slots1, mask=mask1, cache=".wt")
    gl.amd.cdna4.buffer_store(v0, out_ptr, row_offsets + col0, mask=mask0)
    gl.amd.cdna4.buffer_store(v1, out_ptr, row_offsets + col1, mask=mask1)
    # All subgroups have left the poll, so local senders have read this row's stages.
    gl.barrier()
    gl.store(epochs + 2 * row, ((low_stage + 1) % 3).to(gl.int32))
    gl.store(epochs + 2 * row + 1, ((high_stage + 1) % 3).to(gl.int32))

    v0 = v0.to(gl.float32)
    v1 = v1.to(gl.float32)
    square_sum = gl.sum(v0 * v0, axis=0) + gl.sum(v1 * v1, axis=0)
    dot = gl.sum(v0 * wp0.to(gl.float32), axis=0) + gl.sum(
        v1 * wp1.to(gl.float32), axis=0
    )
    logit = dot * gl.rsqrt(square_sum / HIDDEN + mix_eps)
    maximum = gl.maximum(m_b, logit)
    correction = gl.exp(m_b - maximum)
    weight = gl.exp(logit - maximum)
    inverse_sum = 1.0 / (s_b * correction + weight)
    mix0 = ((a0 * correction + weight * v0) * inverse_sum).to(gl.bfloat16)
    mix1 = ((a1 * correction + weight * v1) * inverse_sum).to(gl.bfloat16)
    mix0 = mix0.to(gl.float32)
    mix1 = mix1.to(gl.float32)
    mix_square_sum = gl.sum(mix0 * mix0, axis=0) + gl.sum(mix1 * mix1, axis=0)
    inverse_rms = gl.rsqrt(gl.div_rn(mix_square_sum, HIDDEN) + mix_eps)
    gl.amd.cdna4.buffer_store(
        (mix0 * inverse_rms * ow0.to(gl.float32)).to(mixed_ptr.dtype.element_ty),
        mixed_ptr,
        row_offsets + col0,
        mask=mask0,
    )
    gl.amd.cdna4.buffer_store(
        (mix1 * inverse_rms * ow1.to(gl.float32)).to(mixed_ptr.dtype.element_ty),
        mixed_ptr,
        row_offsets + col1,
        mask=mask1,
    )


@gluon.jit
def _k3moe_bank_finish(
    region,
    epochs,
    out_ptr,
    row,
    block_ptr,
    stride_block_n,
    stride_block_t,
    res_weight_ptr,
    rms_weight_ptr,
    out_norm_ptr,
    snapshot_ptr,
    mixed_ptr,
    score_eps,
    out_eps,
    BLOCKS: gl.constexpr,
    CHUNK: gl.constexpr,
    WRITE_SNAPSHOT: gl.constexpr,
    WORLD_SIZE: gl.constexpr,
    LOCAL_WIDTH: gl.constexpr,
    MAX_ELEMENTS: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    """Gather ``row`` as ``_k3moe_mix_finish`` does and mix it into the next
    layer's attention input over the block snapshots itself.

    While the senders project, the row's first BLOCKS snapshots of
    ``block_ptr`` (``[blocks, rows, hidden]`` strides ``stride_block_n``,
    ``stride_block_t``) are scored CHUNK at a time into an online softmax;
    the gathered row joins it as the last candidate, and the mix is
    RMS-normalized with ``out_norm_ptr``, as ``attn_res_fwd`` with an output
    norm computes it up to FP32 summation order. ``WRITE_SNAPSHOT`` also
    stores the gathered row at ``snapshot_ptr``.
    """
    HIDDEN: gl.constexpr = WORLD_SIZE * LOCAL_WIDTH
    gl.static_assert(_MIX_BLOCK < HIDDEN and HIDDEN <= 2 * _MIX_BLOCK)
    gl.static_assert(LOCAL_WIDTH % 8 == 0 and LOCAL_WIDTH <= _ROW_STRIDE)
    gl.static_assert(8 * 64 * NUM_WARPS == _MIX_BLOCK)
    layout: gl.constexpr = gl.BlockedLayout([8], [64], [NUM_WARPS], [0])
    col0 = gl.arange(0, _MIX_BLOCK, layout=layout)
    col1 = _MIX_BLOCK + col0
    mask0 = col0 < HIDDEN
    mask1 = col1 < HIDDEN
    row_offsets = row * HIDDEN
    s0 = gl.amd.cdna4.buffer_load(res_weight_ptr, col0, mask=mask0, other=0.0).to(
        gl.float32
    ) * gl.amd.cdna4.buffer_load(rms_weight_ptr, col0, mask=mask0, other=0.0).to(
        gl.float32
    )
    s1 = gl.amd.cdna4.buffer_load(res_weight_ptr, col1, mask=mask1, other=0.0).to(
        gl.float32
    ) * gl.amd.cdna4.buffer_load(rms_weight_ptr, col1, mask=mask1, other=0.0).to(
        gl.float32
    )
    ow0 = gl.amd.cdna4.buffer_load(out_norm_ptr, col0, mask=mask0, other=0.0)
    ow1 = gl.amd.cdna4.buffer_load(out_norm_ptr, col1, mask=mask1, other=0.0)
    # K3AttentionBank.supports keeps the token stride a multiple of 8 elements.
    token = gl.multiple_of(row.to(gl.int64) * stride_block_t, 8)
    if BLOCKS > 0:
        snapshots: gl.constexpr = gl.BlockedLayout(
            [1, 8], [1, 64], [1, NUM_WARPS], [1, 0]
        )
        hidden: gl.constexpr = gl.SliceLayout(0, snapshots)
        h0 = gl.arange(0, _MIX_BLOCK, layout=hidden)
        h1 = _MIX_BLOCK + h0
        hmask0 = h0 < HIDDEN
        hmask1 = h1 < HIDDEN
        hs0 = gl.convert_layout(s0, hidden)
        hs1 = gl.convert_layout(s1, hidden)
        candidate = gl.arange(0, CHUNK, layout=gl.SliceLayout(1, snapshots))
        for chunk in gl.static_range((BLOCKS + CHUNK - 1) // CHUNK):
            index = chunk * CHUNK + candidate
            live = index < BLOCKS
            base = block_ptr + index.to(gl.int64)[:, None] * stride_block_n + token
            b0 = gl.load(
                base + h0[None, :], mask=live[:, None] & hmask0[None, :], other=0.0
            ).to(gl.float32)
            b1 = gl.load(
                base + h1[None, :], mask=live[:, None] & hmask1[None, :], other=0.0
            ).to(gl.float32)
            square_sum = gl.sum(b0 * b0, axis=1) + gl.sum(b1 * b1, axis=1)
            dot = gl.sum(b0 * hs0[None, :], axis=1) + gl.sum(b1 * hs1[None, :], axis=1)
            score = gl.where(
                live, dot * gl.rsqrt(square_sum / HIDDEN + score_eps), float("-inf")
            )
            chunk_m = gl.max(score, axis=0)
            if chunk == 0:
                m_b = chunk_m
                weight = gl.exp(score - m_b)
                s_b = gl.sum(weight, axis=0)
                a0 = gl.convert_layout(gl.sum(weight[:, None] * b0, axis=0), layout)
                a1 = gl.convert_layout(gl.sum(weight[:, None] * b1, axis=0), layout)
            else:
                maximum = gl.maximum(m_b, chunk_m)
                correction = gl.exp(m_b - maximum)
                weight = gl.exp(score - maximum)
                s_b = s_b * correction + gl.sum(weight, axis=0)
                a0 = a0 * correction + gl.convert_layout(
                    gl.sum(weight[:, None] * b0, axis=0), layout
                )
                a1 = a1 * correction + gl.convert_layout(
                    gl.sum(weight[:, None] * b1, axis=0), layout
                )
                m_b = maximum

    low_stage = gl.load(epochs + 2 * row).to(gl.uint32) % 3
    high_stage = gl.load(epochs + 2 * row + 1).to(gl.uint32) % 3
    slots0 = _k3moe_row_slots(
        col0, row, low_stage, high_stage, WORLD_SIZE, LOCAL_WIDTH, MAX_ELEMENTS
    )
    slots1 = _k3moe_row_slots(
        col1, row, low_stage, high_stage, WORLD_SIZE, LOCAL_WIDTH, MAX_ELEMENTS
    )
    v0 = gl.amd.cdna4.buffer_load(region, slots0, mask=mask0, other=0.0, cache=".cv")
    v1 = gl.amd.cdna4.buffer_load(region, slots1, mask=mask1, other=0.0, cache=".cv")
    while _iris_subgroup_any(
        _k3moe_row_missing(v0, col0, mask0) | _k3moe_row_missing(v1, col1, mask1)
    ):
        v0 = gl.amd.cdna4.buffer_load(
            region, slots0, mask=mask0, other=0.0, cache=".cv"
        )
        v1 = gl.amd.cdna4.buffer_load(
            region, slots1, mask=mask1, other=0.0, cache=".cv"
        )
    sentinel = (
        gl.where(col0 % 2 == 0, 0, 0x8000).to(gl.uint16).to(gl.bfloat16, bitcast=True)
    )
    gl.amd.cdna4.buffer_store(sentinel, region, slots0, mask=mask0, cache=".wt")
    gl.amd.cdna4.buffer_store(sentinel, region, slots1, mask=mask1, cache=".wt")
    gl.amd.cdna4.buffer_store(v0, out_ptr, row_offsets + col0, mask=mask0)
    gl.amd.cdna4.buffer_store(v1, out_ptr, row_offsets + col1, mask=mask1)
    if WRITE_SNAPSHOT:
        snapshot = snapshot_ptr + token
        gl.amd.cdna4.buffer_store(v0, snapshot, col0, mask=mask0)
        gl.amd.cdna4.buffer_store(v1, snapshot, col1, mask=mask1)
    # All subgroups have left the poll, so local senders have read this row's stages.
    gl.barrier()
    gl.store(epochs + 2 * row, ((low_stage + 1) % 3).to(gl.int32))
    gl.store(epochs + 2 * row + 1, ((high_stage + 1) % 3).to(gl.int32))

    v0 = v0.to(gl.float32)
    v1 = v1.to(gl.float32)
    if BLOCKS > 0:
        square_sum = gl.sum(v0 * v0, axis=0) + gl.sum(v1 * v1, axis=0)
        dot = gl.sum(v0 * s0, axis=0) + gl.sum(v1 * s1, axis=0)
        logit = dot * gl.rsqrt(square_sum / HIDDEN + score_eps)
        maximum = gl.maximum(m_b, logit)
        correction = gl.exp(m_b - maximum)
        weight = gl.exp(logit - maximum)
        inverse_sum = 1.0 / (s_b * correction + weight)
        mix0 = ((a0 * correction + weight * v0) * inverse_sum).to(gl.bfloat16)
        mix1 = ((a1 * correction + weight * v1) * inverse_sum).to(gl.bfloat16)
        mix0 = mix0.to(gl.float32)
        mix1 = mix1.to(gl.float32)
    else:
        mix0 = v0
        mix1 = v1
    mix_square_sum = gl.sum(mix0 * mix0, axis=0) + gl.sum(mix1 * mix1, axis=0)
    inverse_rms = gl.rsqrt(gl.div_rn(mix_square_sum, HIDDEN) + out_eps)
    gl.amd.cdna4.buffer_store(
        (mix0 * inverse_rms * ow0.to(gl.float32)).to(mixed_ptr.dtype.element_ty),
        mixed_ptr,
        row_offsets + col0,
        mask=mask0,
    )
    gl.amd.cdna4.buffer_store(
        (mix1 * inverse_rms * ow1.to(gl.float32)).to(mixed_ptr.dtype.element_ty),
        mixed_ptr,
        row_offsets + col1,
        mask=mask1,
    )


@gluon.jit(do_not_specialize=("M", "latent_stride", "prefix_stride", "shared_stride"))
def iris_k3moe_gemv_lamport_gather(
    latent_ptr,
    norm_weight_ptr,
    weight_ptr,
    prefix_ptr,
    shared_ptr,
    out_ptr,
    region,
    epochs,
    regions,
    M,
    latent_stride,
    prefix_stride,
    shared_stride,
    eps,
    RANK: gl.constexpr,
    WORLD_SIZE: gl.constexpr,
    K: gl.constexpr,
    LOCAL_WIDTH: gl.constexpr,
    ROW_STRIDE: gl.constexpr,
    MAX_ELEMENTS: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_K: gl.constexpr,
    WAVES_PER_OUTPUT: gl.constexpr,
    HAS_NORM: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    PEER_SIGNAL_STORE_CACHE: gl.constexpr,
):
    """Normalize, project, add and gather M <= BLOCK_M decode rows of the K3 tail.

    ``weight_ptr`` holds this rank's LOCAL_WIDTH rows of the ``[N, K]``
    up-projection. Grid ``(LOCAL_WIDTH // OUTPUTS + M,)`` with OUTPUTS =
    NUM_WARPS // WAVES_PER_OUTPUT: each sender projects OUTPUTS columns of
    every row and stores row m's block at elements
    ``[m * ROW_STRIDE, m * ROW_STRIDE + LOCAL_WIDTH)`` of slot RANK in every
    rank's Lamport mailbox, its own included. The last M programs, one per
    row, wait for all slots of their row, write it to ``out_ptr`` (contiguous
    ``[M, N]``), clear the slots and advance the row's two tile epochs. The
    mailbox and epochs are the routed/shared all-reduce's, used in the same
    stream order on every rank.
    """
    OUTPUTS: gl.constexpr = NUM_WARPS // WAVES_PER_OUTPUT
    gl.static_assert(OUTPUTS % 2 == 0 and 512 % OUTPUTS == 0)
    gl.static_assert(LOCAL_WIDTH % OUTPUTS == 0 and K % BLOCK_K == 0)
    gl.static_assert(BLOCK_K % (64 * WAVES_PER_OUTPUT) == 0)
    gl.static_assert(BLOCK_M * ROW_STRIDE <= MAX_ELEMENTS)
    program = gl.program_id(0)
    # Reducers are the last programs, so every sender dispatches before they spin.
    if program >= LOCAL_WIDTH // OUTPUTS:
        _k3moe_gather_reduce(
            region,
            epochs,
            out_ptr,
            program - LOCAL_WIDTH // OUTPUTS,
            WORLD_SIZE,
            LOCAL_WIDTH,
            ROW_STRIDE,
            MAX_ELEMENTS,
            NUM_WARPS,
        )
    else:
        _k3moe_gather_send(
            latent_ptr,
            norm_weight_ptr,
            weight_ptr,
            prefix_ptr,
            shared_ptr,
            epochs,
            regions,
            program,
            M,
            latent_stride,
            prefix_stride,
            shared_stride,
            eps,
            RANK,
            WORLD_SIZE,
            K,
            LOCAL_WIDTH,
            ROW_STRIDE,
            MAX_ELEMENTS,
            BLOCK_M,
            BLOCK_K,
            WAVES_PER_OUTPUT,
            HAS_NORM,
            NUM_WARPS,
            PEER_SIGNAL_STORE_CACHE,
        )


@gluon.jit(do_not_specialize=("M", "latent_stride", "prefix_stride", "shared_stride"))
def iris_k3moe_mfma_lamport_gather(
    latent_ptr,
    norm_weight_ptr,
    weight_ptr,
    prefix_ptr,
    shared_ptr,
    out_ptr,
    region,
    epochs,
    regions,
    M,
    latent_stride,
    prefix_stride,
    shared_stride,
    eps,
    mix_weight_ptr,
    mix_norm_ptr,
    mix_m_ptr,
    mix_s_ptr,
    mix_acc_ptr,
    mixed_ptr,
    mix_eps,
    bank_block_ptr,
    bank_stride_n,
    bank_stride_t,
    bank_res_ptr,
    bank_rms_ptr,
    bank_norm_ptr,
    bank_snapshot_ptr,
    bank_score_eps,
    bank_out_eps,
    RANK: gl.constexpr,
    WORLD_SIZE: gl.constexpr,
    K: gl.constexpr,
    LOCAL_WIDTH: gl.constexpr,
    MAX_ELEMENTS: gl.constexpr,
    CHUNK: gl.constexpr,
    HAS_NORM: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    PEER_SIGNAL_STORE_CACHE: gl.constexpr,
    HAS_MIX: gl.constexpr,
    RUN: gl.constexpr,
    HAS_BANK: gl.constexpr,
    BANK_BLOCKS: gl.constexpr,
    BANK_CHUNK: gl.constexpr,
    BANK_SNAPSHOT: gl.constexpr,
):
    """Normalize, project, add and gather M decode rows of the K3 tail with MFMA.

    The contract of ``iris_k3moe_gemv_lamport_gather`` for any M with
    ``cdiv(M, 16) * 16 * LOCAL_WIDTH <= MAX_ELEMENTS``. The row tiles split
    into runs of RUN, and each of the first ``cdiv(cdiv(M, 16), RUN) *
    LOCAL_WIDTH // 16`` programs projects one 16-column tile of every row
    tile in a run, storing each 16 x 16 tile as a
    contiguous 256-element block of its slot (tile ``t`` of the row-major
    tile grid at ``t * 256``). Each of the ``cdiv(M, 16) * LOCAL_WIDTH //
    64`` programs after them gathers 1024 elements of every slot.

    ``HAS_MIX`` (``M * 1024 <= MAX_ELEMENTS``) instead has M programs after
    the senders, and also writes the next layer's AttnRes attention input to
    ``mixed_ptr``: senders store rows in the GEMV senders' row blocks, and
    each of the last M programs gathers one row and mixes it as
    ``_k3moe_mix_finish`` does. The ``mix_*`` operands are unused otherwise.
    ``HAS_BANK`` (same bound) lays rows out the same way and mixes each over
    its BANK_BLOCKS block snapshots as ``_k3moe_bank_finish`` does instead,
    storing the residual rows at ``bank_snapshot_ptr`` too with
    ``BANK_SNAPSHOT``; the ``bank_*`` operands are unused otherwise.
    """
    gl.static_assert(LOCAL_WIDTH % 32 == 0)
    senders = (LOCAL_WIDTH // 16) * (((M + 15) // 16 + RUN - 1) // RUN)
    program = gl.program_id(0)
    # Reducers are the last programs, so every sender dispatches before they spin.
    if program >= senders:
        if HAS_BANK:
            _k3moe_bank_finish(
                region,
                epochs,
                out_ptr,
                program - senders,
                bank_block_ptr,
                bank_stride_n,
                bank_stride_t,
                bank_res_ptr,
                bank_rms_ptr,
                bank_norm_ptr,
                bank_snapshot_ptr,
                mixed_ptr,
                bank_score_eps,
                bank_out_eps,
                BANK_BLOCKS,
                BANK_CHUNK,
                BANK_SNAPSHOT,
                WORLD_SIZE,
                LOCAL_WIDTH,
                MAX_ELEMENTS,
                NUM_WARPS,
            )
        elif HAS_MIX:
            _k3moe_mix_finish(
                region,
                epochs,
                out_ptr,
                program - senders,
                mix_weight_ptr,
                mix_norm_ptr,
                mix_m_ptr,
                mix_s_ptr,
                mix_acc_ptr,
                mixed_ptr,
                mix_eps,
                WORLD_SIZE,
                LOCAL_WIDTH,
                MAX_ELEMENTS,
                NUM_WARPS,
            )
        else:
            _k3moe_tile_gather_reduce(
                region,
                epochs,
                out_ptr,
                program - senders,
                M,
                WORLD_SIZE,
                LOCAL_WIDTH,
                MAX_ELEMENTS,
                NUM_WARPS,
            )
    else:
        _k3moe_mfma_send(
            latent_ptr,
            norm_weight_ptr,
            weight_ptr,
            prefix_ptr,
            shared_ptr,
            epochs,
            regions,
            program,
            M,
            latent_stride,
            prefix_stride,
            shared_stride,
            eps,
            RANK,
            WORLD_SIZE,
            K,
            LOCAL_WIDTH,
            MAX_ELEMENTS,
            CHUNK,
            HAS_NORM,
            NUM_WARPS,
            PEER_SIGNAL_STORE_CACHE,
            HAS_MIX or HAS_BANK,
            RUN,
        )


@gluon.jit(do_not_specialize=("M", "latent_stride", "prefix_stride", "shared_stride"))
def iris_k3moe_wmma_lamport_gather(
    latent_ptr,
    norm_weight_ptr,
    weight_ptr,
    prefix_ptr,
    shared_ptr,
    out_ptr,
    region,
    epochs,
    regions,
    M,
    latent_stride,
    prefix_stride,
    shared_stride,
    eps,
    RANK: gl.constexpr,
    WORLD_SIZE: gl.constexpr,
    K: gl.constexpr,
    LOCAL_WIDTH: gl.constexpr,
    MAX_ELEMENTS: gl.constexpr,
    CHUNK: gl.constexpr,
    HAS_NORM: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    PEER_SIGNAL_STORE_CACHE: gl.constexpr,
):
    """``iris_k3moe_mfma_lamport_gather`` without ``HAS_MIX``, for CDNA5.

    Same contract, grid and mailbox layout, with WMMA senders.
    """
    gl.static_assert(LOCAL_WIDTH % 32 == 0)
    senders = (LOCAL_WIDTH // 16) * ((M + 15) // 16)
    program = gl.program_id(0)
    # Reducers are the last programs, so every sender dispatches before they spin.
    if program >= senders:
        _k3moe_tile_gather_reduce(
            region,
            epochs,
            out_ptr,
            program - senders,
            M,
            WORLD_SIZE,
            LOCAL_WIDTH,
            MAX_ELEMENTS,
            NUM_WARPS,
        )
    else:
        _k3moe_wmma_send(
            latent_ptr,
            norm_weight_ptr,
            weight_ptr,
            prefix_ptr,
            shared_ptr,
            epochs,
            regions,
            program,
            M,
            latent_stride,
            prefix_stride,
            shared_stride,
            eps,
            RANK,
            WORLD_SIZE,
            K,
            LOCAL_WIDTH,
            MAX_ELEMENTS,
            CHUNK,
            HAS_NORM,
            NUM_WARPS,
            PEER_SIGNAL_STORE_CACHE,
        )


register_triton_warmup(
    iris_k3moe_gemv_lamport_gather,
    variants=({"BLOCK_M": _K3_GATHER_GEMV_BLOCKS},),
)
register_triton_warmup(
    iris_k3moe_mfma_lamport_gather, variants=_k3_gather_warmup_variants
)
