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


"""Pack and gather Muse's 4096-feature, eight-route expert inputs."""

from tokenspeed_kernel._triton import gl, gluon, tl
from tokenspeed_kernel.ops.communication._iris.all_gather import (
    iris_fused_lamport_allgather_rmsnorm_mxfp4,
)
from tokenspeed_kernel.ops.communication._iris.all_reduce import (
    _iris_peer_pointers,
    _iris_rendezvous,
)
from tokenspeed_kernel.platform import current_platform

if current_platform().is_cdna4:
    # Fused owned-row gather reuses gfx950's exact MXFP4 quantizer and top-k body.
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.quantize_gluon import (
        _mxfp4_quantize_tile_in_layout,
        scaled_downcast_layout,
    )
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.routing import (
        sigmoid_bias_topk_row_gfx950,
    )


@gluon.jit
def _mxfp4_scale_offset(row, group):
    """Address CDNA4-swizzled scales for 4096-feature MXFP4 token rows."""
    swizzled = (
        ((group // 8 * 4 + group % 4) * 16 + row % 16) * 2 + group % 8 // 4
    ) * 2 + row % 32 // 16
    return row // 32 * 4096 + swizzled


@gluon.jit(do_not_specialize=["rows", "valid_rows"])
def iris_pack_moe_inputs(
    data,
    scales,
    ids,
    weights,
    packet,
    rows,
    valid_rows,
    QUANTIZED: gl.constexpr,
    BLOCK: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    """Pack 4096-feature token rows and eight expert IDs/weights per row.

    data, scales, ids and weights are byte views of the owned input tensors.
    QUANTIZED selects MXFP4 with CDNA4 scales; otherwise activations are BF16.
    packet holds rows entries, zeroing entries beyond valid_rows. Write-through
    stores let the following all-gather read packet without a staging copy.
    """
    DATA_BYTES: gl.constexpr = 2048 if QUANTIZED else 8192
    SCALE_BYTES: gl.constexpr = 128 if QUANTIZED else 0
    PACKET_BYTES: gl.constexpr = DATA_BYTES + SCALE_BYTES + 64
    offsets = gl.program_id(0) * BLOCK + gl.arange(
        0, BLOCK, layout=gl.BlockedLayout([16], [64], [NUM_WARPS], [0])
    )
    row = offsets // PACKET_BYTES
    field = offsets % PACKET_BYTES
    valid = row < valid_rows
    values = gl.amd.cdna4.buffer_load(
        data, row * DATA_BYTES + field, valid & (field < DATA_BYTES), 0
    )
    if QUANTIZED:
        group = field - DATA_BYTES
        scale = gl.amd.cdna4.buffer_load(
            scales,
            _mxfp4_scale_offset(row, group),
            valid & (group >= 0) & (group < 128),
            0,
        )
        values = gl.where(
            (field >= DATA_BYTES) & (field < DATA_BYTES + 128), scale, values
        )
    route_byte = field - DATA_BYTES - SCALE_BYTES
    id_byte = gl.amd.cdna4.buffer_load(
        ids, row * 32 + route_byte, valid & (route_byte >= 0) & (route_byte < 32), 0
    )
    weight_byte = gl.amd.cdna4.buffer_load(
        weights,
        row * 32 + route_byte - 32,
        valid & (route_byte >= 32) & (route_byte < 64),
        0,
    )
    values = gl.where(
        route_byte >= 0, gl.where(route_byte < 32, id_byte, weight_byte), values
    )
    gl.amd.cdna4.buffer_store(
        values, packet, offsets, offsets < rows * PACKET_BYTES, cache=".wt"
    )


@gluon.jit(do_not_specialize=["rows"])
def iris_pull_allgather_moe_inputs(
    packet,
    data,
    scales,
    ids,
    weights,
    ready_flags,
    heaps,
    rows,
    RANK: gl.constexpr,
    QUANTIZED: gl.constexpr,
    EXIT_BARRIER: gl.constexpr,
    FLAG_ROWS: gl.constexpr,
    BLOCK: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    WAIT_VMEM: gl.constexpr,
):
    """All-gather packed MoE rows and restore their original token order.

    Each rank supplies ceil(rows / WORLD_SIZE) packet rows. Unpack the 4096-feature
    activations and eight route IDs/weights into data, scales, ids and weights,
    ignoring the last owner's padding. Restore CDNA4 scales without requantization.
    ready_flags coordinate publication; EXIT_BARRIER also finishes peer reads
    before packet reuse. Without it the caller must not write packet before the
    group's next collective has passed its entry wait.
    """
    WORLD_SIZE: gl.constexpr = len(heaps)
    DATA_BYTES: gl.constexpr = 2048 if QUANTIZED else 8192
    SCALE_BYTES: gl.constexpr = 128 if QUANTIZED else 0
    PACKET_BYTES: gl.constexpr = DATA_BYTES + SCALE_BYTES + 64
    program = gl.program_id(0)
    peers = _iris_peer_pointers(packet, heaps, RANK)
    epoch = (
        gl.atomic_add(
            ready_flags + program * WORLD_SIZE + RANK, 1, sem="relaxed", scope="gpu"
        )
        + 1
    )
    WAIT_VMEM()
    gl.barrier()
    _iris_rendezvous(ready_flags, heaps, program, epoch, RANK, NUM_WARPS, False)
    local_rows = gl.cdiv(rows, WORLD_SIZE)
    local_bytes = local_rows * PACKET_BYTES
    lanes = gl.arange(0, BLOCK, layout=gl.BlockedLayout([16], [64], [NUM_WARPS], [0]))
    for tile in range(program, gl.cdiv(local_bytes, BLOCK), gl.num_programs(0)):
        offsets = tile * BLOCK + lanes
        local_row = offsets // PACKET_BYTES
        field = offsets % PACKET_BYTES
        # All peer loads first, then the stores (see iris_pull_allgather_rows).
        loaded = ()
        for step in gl.static_range(WORLD_SIZE):
            row = ((RANK + step) % WORLD_SIZE) * local_rows + local_row
            valid = (offsets < local_bytes) & (row < rows)
            loaded += (
                gl.amd.cdna4.buffer_load(
                    peers[(RANK + step) % WORLD_SIZE], offsets, valid, 0, cache=".cg"
                ),
            )
        for step in gl.static_range(WORLD_SIZE):
            row = ((RANK + step) % WORLD_SIZE) * local_rows + local_row
            valid = (offsets < local_bytes) & (row < rows)
            values = loaded[step]
            gl.amd.cdna4.buffer_store(
                values, data, row * DATA_BYTES + field, valid & (field < DATA_BYTES)
            )
            if QUANTIZED:
                group = field - DATA_BYTES
                gl.amd.cdna4.buffer_store(
                    values,
                    scales,
                    _mxfp4_scale_offset(row, group),
                    valid & (group >= 0) & (group < 128),
                )
            route_byte = field - DATA_BYTES - SCALE_BYTES
            gl.amd.cdna4.buffer_store(
                values,
                ids,
                row * 32 + route_byte,
                valid & (route_byte >= 0) & (route_byte < 32),
            )
            gl.amd.cdna4.buffer_store(
                values,
                weights,
                row * 32 + route_byte - 32,
                valid & (route_byte >= 32) & (route_byte < 64),
            )
    if EXIT_BARRIER:
        WAIT_VMEM()
        gl.barrier()
        _iris_rendezvous(
            ready_flags + FLAG_ROWS * WORLD_SIZE,
            heaps,
            program,
            epoch,
            RANK,
            NUM_WARPS,
            False,
        )


@gluon.jit(do_not_specialize=["rows"])
def iris_fused_lamport_allgather_rmsnorm_mxfp4_topk(
    local_input,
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
    rows,
    rank: gl.constexpr,
    local_width: gl.constexpr,
    total_width: gl.constexpr,
    eps: gl.constexpr,
    weight_offset: gl.constexpr,
    max_elements: gl.constexpr,
    PEER_SIGNAL_STORE_CACHE: gl.constexpr,
    WAIT_STORES: gl.constexpr,
    EXPERTS: gl.constexpr,
    TOPK: gl.constexpr,
    ROUTED_SCALING_FACTOR: gl.constexpr,
):
    """Gather, normalize and quantize the expert inputs, and route the same rows.

    Programs ``[0, rows)`` are ``iris_fused_lamport_allgather_rmsnorm_mxfp4``
    for their row; programs ``[rows, 2 * rows)`` select row ``program - rows``'s
    biased-sigmoid top-k from ``logits`` as the gfx950 top-k kernel does
    (normalized weights scaled by ``ROUTED_SCALING_FACTOR``). The two halves
    share nothing, so routing costs no launch of its own. Single-subgroup
    programs.
    """
    program = gl.program_id(0)
    if program < rows:
        iris_fused_lamport_allgather_rmsnorm_mxfp4(
            local_input, weight, packed_output, scale_output, region, epochs,
            regions, rank, local_width, total_width, eps, weight_offset,
            scale_stride_linear, scale_stride_mblock, max_elements,
            PEER_SIGNAL_STORE_CACHE, WAIT_STORES
        )  # fmt: skip
    else:
        sigmoid_bias_topk_row_gfx950(
            program - rows, logits, bias, topk_ids, topk_weights, EXPERTS, 1, 1,
            TOPK, 1, TOPK, 1, EXPERTS, TOPK, EXPERTS, TOPK, True,
            ROUTED_SCALING_FACTOR, gl.float32, 1, ""
        )  # fmt: skip


@gluon.jit(
    do_not_specialize=[
        "rows",
        "valid_rows",
        "eps",
        "weight_offset",
        "routed_scaling_factor",
    ]
)
def iris_fused_rmsnorm_mxfp4_topk_allgather_moe_inputs(
    local_input,
    norm_weight,
    logits,
    bias,
    packet,
    data,
    scales,
    ids,
    weights,
    ready_flags,
    heaps,
    rows,
    valid_rows,
    eps,
    weight_offset,
    routed_scaling_factor,
    RANK: gl.constexpr,
    EXIT_BARRIER: gl.constexpr,
    FLAG_ROWS: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    WAIT_VMEM: gl.constexpr,
    EXPERTS: gl.constexpr,
    TOPK: gl.constexpr,
):
    """Fuse RMSNorm + MXFP4 quant + biased-sigmoid top-k + pack + pull all-gather.

    Replaces four launches per seq-parallel MoE layer (rmsnorm_mxfp4_quant,
    sigmoid_bias_topk, iris_pack_moe_inputs, iris_pull_allgather_moe_inputs)
    with one bit-exact launch. Each CTA ``program`` computes and writes its own
    strided subset of ``local_rows`` directly into ``packet`` (``.wt``),
    participates in its per-CTA rendezvous, and pulls those same ``local_rows``
    from every peer before unpacking into token order.
    """
    WORLD_SIZE: gl.constexpr = len(heaps)
    WIDTH: gl.constexpr = 4096
    DATA_BYTES: gl.constexpr = 2048
    SCALE_BYTES: gl.constexpr = 128
    TAIL_BYTES: gl.constexpr = SCALE_BYTES + 64
    PACKET_BYTES: gl.constexpr = DATA_BYTES + TAIL_BYTES
    program = gl.program_id(0)
    num_programs = gl.num_programs(0)
    peers = _iris_peer_pointers(packet, heaps, RANK)
    local_rows = gl.cdiv(rows, WORLD_SIZE)

    quant_layout: gl.constexpr = scaled_downcast_layout(1, WIDTH, NUM_WARPS)
    col_offsets = gl.arange(0, WIDTH, layout=gl.SliceLayout(0, quant_layout))
    w_row = (
        (gl.load(norm_weight + col_offsets).to(gl.float32) + weight_offset)
        .to(gl.bfloat16)
        .to(gl.float32)
    )
    DATA_VEC: gl.constexpr = DATA_BYTES // (64 * NUM_WARPS)
    TAIL_LANES: gl.constexpr = 64 * NUM_WARPS
    data_lanes = gl.arange(
        0, DATA_BYTES, layout=gl.BlockedLayout([DATA_VEC], [64], [NUM_WARPS], [0])
    )
    tail_lanes = gl.arange(
        0, TAIL_LANES, layout=gl.BlockedLayout([1], [64], [NUM_WARPS], [0])
    )
    tail_mask = tail_lanes < TAIL_BYTES
    zero_data = gl.zeros([DATA_BYTES], gl.uint8, data_lanes.type.layout)
    zero_tail = gl.zeros([TAIL_LANES], gl.uint8, tail_lanes.type.layout)

    # Phase 1: per-CTA local compute & write-through pack into symmetric packet.
    for local_row in range(program, local_rows, num_programs):
        pkt_base = local_row.to(gl.int64) * PACKET_BYTES
        pkt_row = packet + pkt_base
        if local_row < valid_rows:
            values = gl.load(
                local_input + local_row.to(gl.int64) * WIDTH + col_offsets
            ).to(gl.float32)
            variance = gl.sum(values * values, axis=0) / WIDTH
            values *= gl.rsqrt(variance + eps)
            values *= w_row
            packed, scale_byte = _mxfp4_quantize_tile_in_layout(
                values.reshape((1, WIDTH))
            )
            packed_offsets = gl.arange(
                0, DATA_BYTES, layout=gl.SliceLayout(0, packed.type.layout)
            )
            gl.amd.cdna4.buffer_store(
                packed, pkt_row, packed_offsets[None, :], cache=".wt"
            )
            scale_offsets = gl.arange(
                0, SCALE_BYTES, layout=gl.SliceLayout(0, scale_byte.type.layout)
            )
            gl.amd.cdna4.buffer_store(
                scale_byte,
                pkt_row + DATA_BYTES,
                scale_offsets[None, :],
                cache=".wt",
            )
            ids_dst = tl.cast(
                pkt_row + DATA_BYTES + SCALE_BYTES, gl.pointer_type(gl.int32)
            )
            weights_dst = tl.cast(
                pkt_row + DATA_BYTES + SCALE_BYTES + 32, gl.pointer_type(gl.float32)
            )
            sigmoid_bias_topk_row_gfx950(
                0,
                logits + local_row.to(gl.int64) * EXPERTS,
                bias,
                ids_dst,
                weights_dst,
                EXPERTS,
                1,
                1,
                0,
                1,
                0,
                1,
                EXPERTS,
                TOPK,
                EXPERTS,
                TOPK,
                True,
                routed_scaling_factor,
                gl.float32,
                NUM_WARPS,
                ".wt",
            )
        else:
            gl.amd.cdna4.buffer_store(zero_data, pkt_row, data_lanes, cache=".wt")
            gl.amd.cdna4.buffer_store(
                zero_tail, pkt_row + DATA_BYTES, tail_lanes, mask=tail_mask, cache=".wt"
            )

    # Phase 2: per-CTA rendezvous (every rank's CTA `program` published its strided rows).
    epoch = (
        gl.atomic_add(
            ready_flags + program * WORLD_SIZE + RANK, 1, sem="relaxed", scope="gpu"
        )
        + 1
    )
    WAIT_VMEM()
    gl.barrier()
    _iris_rendezvous(ready_flags, heaps, program, epoch, RANK, NUM_WARPS, False)

    # Phase 3: pull same strided local_rows from all peers (all loads first, then stores).
    is_scale = tail_lanes < SCALE_BYTES
    is_id = (tail_lanes >= SCALE_BYTES) & (tail_lanes < SCALE_BYTES + 32)
    is_weight = (tail_lanes >= SCALE_BYTES + 32) & (tail_lanes < TAIL_BYTES)
    for local_row in range(program, local_rows, num_programs):
        pkt_base = local_row.to(gl.int64) * PACKET_BYTES
        loaded_data = ()
        loaded_tail = ()
        for step in gl.static_range(WORLD_SIZE):
            row = ((RANK + step) % WORLD_SIZE) * local_rows + local_row
            valid = row < rows
            peer_row = peers[(RANK + step) % WORLD_SIZE] + pkt_base
            loaded_data += (
                gl.amd.cdna4.buffer_load(
                    peer_row, data_lanes, mask=valid, other=0, cache=".cg"
                ),
            )
            loaded_tail += (
                gl.amd.cdna4.buffer_load(
                    peer_row + DATA_BYTES,
                    tail_lanes,
                    mask=valid & tail_mask,
                    other=0,
                    cache=".cg",
                ),
            )
        for step in gl.static_range(WORLD_SIZE):
            row = ((RANK + step) % WORLD_SIZE) * local_rows + local_row
            valid = row < rows
            row64 = row.to(gl.int64)
            gl.amd.cdna4.buffer_store(
                loaded_data[step], data + row64 * DATA_BYTES, data_lanes, mask=valid
            )
            tail_val = loaded_tail[step]
            scale_swizzle = (
                ((tail_lanes // 8 * 4 + tail_lanes % 4) * 16 + row % 16) * 2
                + tail_lanes % 8 // 4
            ) * 2 + row % 32 // 16
            gl.amd.cdna4.buffer_store(
                tail_val,
                scales + (row64 // 32) * 4096,
                scale_swizzle,
                mask=valid & is_scale,
            )
            gl.amd.cdna4.buffer_store(
                tail_val,
                ids + row64 * 32,
                tail_lanes - SCALE_BYTES,
                mask=valid & is_id,
            )
            gl.amd.cdna4.buffer_store(
                tail_val,
                weights + row64 * 32,
                tail_lanes - (SCALE_BYTES + 32),
                mask=valid & is_weight,
            )

    if EXIT_BARRIER:
        WAIT_VMEM()
        gl.barrier()
        _iris_rendezvous(
            ready_flags + FLAG_ROWS * WORLD_SIZE,
            heaps,
            program,
            epoch,
            RANK,
            NUM_WARPS,
            False,
        )


@gluon.jit(
    do_not_specialize=[
        "rows",
        "post_eps",
        "post_weight_offset",
        "pre_eps",
        "pre_weight_offset",
    ]
)
def iris_fused_owned_mlp_boundary_allgather_rows(
    branch_ptr,
    stream_ptr,
    post_w_ptr,
    alpha_ptr,
    beta_ptr,
    pre_w_ptr,
    out_stream_ptr,
    scratch_ptr,
    output_ptr,
    ready_flags,
    heaps,
    rows,
    post_eps,
    post_weight_offset,
    pre_eps,
    pre_weight_offset,
    RANK: gl.constexpr,
    WIDTH: gl.constexpr,
    EXIT_BARRIER: gl.constexpr,
    FLAG_ROWS: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    WAIT_VMEM: gl.constexpr,
):
    """Run Muse's owned-row MLP boundary and all-gather the next attention input.

    Each program computes its owned rows' weighted post-norm, gated residual
    update and pre-norm (bitwise identical to ``post_norm_residual_pre_norm_bf16``
    at ``WIDTH=8192, num_warps=16``), stores the rounded BF16 rows both into the
    symmetric pull scratch (write-through) and into this rank's slice of
    ``output_ptr``, synchronizes through ``ready_flags``, and pulls the
    remaining ``WORLD_SIZE - 1`` peers' rows per owning program in two
    4096-element half-rows.
    """
    WORLD_SIZE: gl.constexpr = len(heaps)
    gl.static_assert(WIDTH == 8 * 64 * NUM_WARPS)
    peers = _iris_peer_pointers(scratch_ptr, heaps, RANK)
    pid = gl.program_id(0)
    nprogs = gl.num_programs(0)
    local_rows = gl.cdiv(rows, WORLD_SIZE)
    layout: gl.constexpr = gl.BlockedLayout([8], [64], [NUM_WARPS], [0])
    cols = gl.arange(0, WIDTH, layout=layout)

    post_w = (
        (gl.load(post_w_ptr + cols).to(gl.float32) + post_weight_offset)
        .to(gl.bfloat16)
        .to(gl.float32)
    )
    alpha = gl.load(alpha_ptr + cols).to(gl.float32)
    beta = gl.load(beta_ptr + cols).to(gl.float32)
    pre_w = (
        (gl.load(pre_w_ptr + cols).to(gl.float32) + pre_weight_offset)
        .to(gl.bfloat16)
        .to(gl.float32)
    )

    for r in range(pid, local_rows, nprogs):
        row_base = r.to(gl.int64) * WIDTH
        branch = gl.load(branch_ptr + row_base + cols).to(gl.float32) * post_w
        stream = gl.load(stream_ptr + row_base + cols).to(gl.float32)
        post_ms = gl.sum(branch * branch, axis=0) / WIDTH
        post_norm = branch * gl.rsqrt(post_ms + post_eps)
        updated = gl.fma(beta, post_norm, alpha * stream)
        gl.store(out_stream_ptr + row_base + cols, updated)

        pre_ms = gl.sum(updated * updated, axis=0) / WIDTH
        pre_bf16 = ((updated * gl.rsqrt(pre_ms + pre_eps)) * pre_w).to(gl.bfloat16)
        gl.amd.cdna4.buffer_store(pre_bf16, scratch_ptr + row_base, cols, cache=".wt")
        dst_row = RANK * local_rows + r
        if dst_row < rows:
            gl.amd.cdna4.buffer_store(
                pre_bf16, output_ptr + dst_row.to(gl.int64) * WIDTH, cols
            )

    epoch = (
        gl.atomic_add(
            ready_flags + pid * WORLD_SIZE + RANK, 1, sem="relaxed", scope="gpu"
        )
        + 1
    )
    WAIT_VMEM()
    gl.barrier()
    _iris_rendezvous(ready_flags, heaps, pid, epoch, RANK, NUM_WARPS, False)

    # Each program pulls only the rows r == pid (mod nprogs) that peer program
    # pid published before the per-pid rendezvous, in two 4096-element halves
    # so live peer-load VGPRs are halved without crossing CTA boundaries.
    half_layout: gl.constexpr = gl.BlockedLayout([4], [64], [NUM_WARPS], [0])
    half_cols = gl.arange(0, WIDTH // 2, layout=half_layout)
    for r in range(pid, local_rows, nprogs):
        for half in gl.static_range(2):
            half_off = half * (WIDTH // 2)
            src_base = r.to(gl.int64) * WIDTH + half_off
            loaded = ()
            for step in gl.static_range(1, WORLD_SIZE):
                dst_row = ((RANK + step) % WORLD_SIZE) * local_rows + r
                valid = dst_row < rows
                loaded += (
                    gl.amd.cdna4.buffer_load(
                        peers[(RANK + step) % WORLD_SIZE] + src_base,
                        half_cols,
                        valid,
                        0,
                        cache=".cg",
                    ),
                )
            for step in gl.static_range(1, WORLD_SIZE):
                dst_row = ((RANK + step) % WORLD_SIZE) * local_rows + r
                valid = dst_row < rows
                gl.amd.cdna4.buffer_store(
                    loaded[step - 1],
                    output_ptr + dst_row.to(gl.int64) * WIDTH + half_off,
                    half_cols,
                    valid,
                )

    if EXIT_BARRIER:
        WAIT_VMEM()
        gl.barrier()
        _iris_rendezvous(
            ready_flags + FLAG_ROWS * WORLD_SIZE,
            heaps,
            pid,
            epoch,
            RANK,
            NUM_WARPS,
            False,
        )
