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

from tokenspeed_kernel._triton import gl, gluon
from tokenspeed_kernel.ops.communication._iris.all_gather import (
    iris_fused_lamport_allgather_rmsnorm_mxfp4,
)
from tokenspeed_kernel.ops.communication._iris.all_reduce import (
    _iris_peer_pointers,
    _iris_rendezvous,
)
from tokenspeed_kernel.platform import current_platform

if current_platform().is_cdna4:
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.quantize_gluon import (
        _rmsnorm_mxfp4_row,
    )

    # Route programs run the gfx950 top-k kernel's per-token body.
    from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.routing import (
        sigmoid_bias_topk_row_gfx950,
    )

_MXFP4_DATA_BYTES = gl.constexpr(2048)
_MXFP4_SCALE_BYTES = gl.constexpr(128)
_BF16_DATA_BYTES = gl.constexpr(8192)


@gluon.jit
def _mxfp4_scale_offset(row, group):
    """Address CDNA4-swizzled scales for 4096-feature MXFP4 token rows."""
    swizzled = (
        ((group // 8 * 4 + group % 4) * 16 + row % 16) * 2 + group % 8 // 4
    ) * 2 + row % 32 // 16
    return row // 32 * 4096 + swizzled


def _packet_metadata(grid, kernel, args):
    return {"name": f"{kernel.name} (rows={grid[0]})"}


@gluon.jit(launch_metadata=_packet_metadata, do_not_specialize=["valid_rows"])
def gluon_rmsnorm_mxfp4_packet_gfx950(
    x_ptr,
    weight_ptr,
    ids,
    scores,
    packet,
    valid_rows,
    width: gl.constexpr,
    eps: gl.constexpr,
    weight_offset: gl.constexpr,
    BLOCK_K: gl.constexpr,
):
    """Write one Muse Spark packet per owner row, including zero padding."""
    gl.static_assert(width == 4096 and BLOCK_K == 4096)
    gl.static_assert(gl.num_warps() == 8)
    row, packed, scale_byte, packed_rows, packed_offsets = _rmsnorm_mxfp4_row(
        x_ptr, weight_ptr, width, eps, weight_offset, BLOCK_K
    )
    # The gather restores the global swizzle from each rank's linear scales.
    DATA_BYTES: gl.constexpr = _MXFP4_DATA_BYTES
    SCALE_BYTES: gl.constexpr = _MXFP4_SCALE_BYTES
    PACKET_BYTES: gl.constexpr = DATA_BYTES + SCALE_BYTES + 64
    base = row * PACKET_BYTES
    live = row < valid_rows
    byte = base + packed_rows[:, None] * PACKET_BYTES + packed_offsets[None, :]
    gl.amd.cdna4.buffer_store(
        gl.where(live, packed, 0).to(gl.uint8), packet, byte, cache=".wt"
    )
    groups = gl.arange(0, SCALE_BYTES, layout=gl.SliceLayout(0, scale_byte.type.layout))
    srow = gl.arange(0, 1, layout=gl.SliceLayout(1, scale_byte.type.layout))
    sb = base + DATA_BYTES + srow[:, None] * SCALE_BYTES + groups[None, :]
    gl.amd.cdna4.buffer_store(
        gl.where(live, scale_byte, 0).to(gl.uint8), packet, sb, cache=".wt"
    )
    # Half a subgroup copies the eight int32 IDs and eight FP32 weights.
    i = gl.arange(0, 512, layout=gl.BlockedLayout([1], [64], [8], [0]))
    id_bytes = gl.amd.cdna4.buffer_load(ids, row * 32 + i, (i < 32) & live, 0)
    score_bytes = gl.amd.cdna4.buffer_load(scores, row * 32 + i, (i < 32) & live, 0)
    routes = base + DATA_BYTES + SCALE_BYTES
    gl.amd.cdna4.buffer_store(id_bytes, packet, routes + i, i < 32, cache=".wt")
    gl.amd.cdna4.buffer_store(score_bytes, packet, routes + 32 + i, i < 32, cache=".wt")


@gluon.jit(do_not_specialize=["rows", "valid_rows"])
def iris_pack_moe_inputs(
    data,
    ids,
    weights,
    packet,
    rows,
    valid_rows,
    BLOCK: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    """Pack BF16 rows and eight expert IDs/weights, zeroing padded rows."""
    DATA_BYTES: gl.constexpr = _BF16_DATA_BYTES
    PACKET_BYTES: gl.constexpr = DATA_BYTES + 64
    offsets = gl.program_id(0) * BLOCK + gl.arange(
        0, BLOCK, layout=gl.BlockedLayout([16], [64], [NUM_WARPS], [0])
    )
    row = offsets // PACKET_BYTES
    field = offsets % PACKET_BYTES
    valid = row < valid_rows
    values = gl.amd.cdna4.buffer_load(
        data, row * DATA_BYTES + field, valid & (field < DATA_BYTES), 0
    )
    route_byte = field - DATA_BYTES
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
    DATA_BYTES: gl.constexpr = _MXFP4_DATA_BYTES if QUANTIZED else _BF16_DATA_BYTES
    SCALE_BYTES: gl.constexpr = _MXFP4_SCALE_BYTES if QUANTIZED else 0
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
                    valid & (group >= 0) & (group < SCALE_BYTES),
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
            ROUTED_SCALING_FACTOR, gl.float32, 1
        )  # fmt: skip
