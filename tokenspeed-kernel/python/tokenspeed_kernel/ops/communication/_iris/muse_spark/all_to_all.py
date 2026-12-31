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


"""Muse TP4/TP8 QKVG all-to-all from token owners to attention-head owners.

With P ranks, each source row packs P Q/K/V/gate bundles of widths
8192/P, 1024/P, 1024/P, 8192/P. Exchange [ceil(M/P), 18432] BF16 inputs
for this rank's head features over all M rows, masking the last owner's tail.
Without the gate, only each bundle's leading Q/K/V columns move: the token
owner keeps its gate and applies it after the heads come back.
"""

from tokenspeed_kernel._triton import gl, gluon
from tokenspeed_kernel.ops.communication._iris.all_reduce import (
    _iris_peer_pointers,
    _iris_rendezvous,
)
from tokenspeed_kernel.ops.communication._iris.payload import load_int8_block16


@gluon.jit(do_not_specialize=["rows"])
def iris_a2a_transpose_qkvg(
    source,
    source_scales,
    output,
    ready_flags,
    heaps,
    rows,
    RANK: gl.constexpr,
    WIDTH: gl.constexpr,
    FLAG_ROWS: gl.constexpr,
    BLOCK: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    INT8_BLOCK16: gl.constexpr,
    WAIT_VMEM: gl.constexpr,
):
    """Exchange complete owned Q/K/V/gate rows for this rank's attention heads.

    source contains ceil(rows / WORLD_SIZE) BF16 rows, with one head bundle
    per destination rank. Pull the leading WIDTH columns of this rank's bundle
    from every row owner into output [rows, WIDTH], masking padding: the whole
    bundle (18432 / WORLD_SIZE) or its Q/K/V without the gate
    (10240 / WORLD_SIZE). ready_flags publish
    source writes and wait for peer reads before the next projection reuses source.
    INT8_BLOCK16: source holds the rows' INT8 codes and source_scales their
    block-16 scales (payload.py), decoded to BF16 on arrival; otherwise
    source_scales is unused.
    """
    WORLD_SIZE: gl.constexpr = len(heaps)
    BUNDLE_WIDTH: gl.constexpr = 18432 // WORLD_SIZE
    program = gl.program_id(0)
    peers = _iris_peer_pointers(source, heaps, RANK)
    if INT8_BLOCK16:
        scale_peers = _iris_peer_pointers(source_scales, heaps, RANK)
    epoch = (
        gl.atomic_add(
            ready_flags + program * WORLD_SIZE + RANK, 1, sem="relaxed", scope="gpu"
        )
        + 1
    )
    # hipBLAS writes the symmetric source through ordinary write-back caches.
    _iris_rendezvous(ready_flags, heaps, program, epoch, RANK, NUM_WARPS, True)
    local_elements = gl.cdiv(rows, WORLD_SIZE) * WIDTH
    lanes = gl.arange(0, BLOCK, layout=gl.BlockedLayout([8], [64], [NUM_WARPS], [0]))
    for tile in range(program, gl.cdiv(local_elements, BLOCK), gl.num_programs(0)):
        offsets = tile * BLOCK + lanes
        source_offsets = (
            (offsets // WIDTH) * 18432 + RANK * BUNDLE_WIDTH + offsets % WIDTH
        )
        # All peer loads first, then the stores (see iris_pull_allgather_rows).
        loaded = ()
        for step in gl.static_range(WORLD_SIZE):
            destination = ((RANK + step) % WORLD_SIZE) * local_elements + offsets
            mask = (offsets < local_elements) & (destination < rows * WIDTH)
            if INT8_BLOCK16:
                values = load_int8_block16(
                    peers[(RANK + step) % WORLD_SIZE],
                    scale_peers[(RANK + step) % WORLD_SIZE],
                    source_offsets,
                    mask,
                )
            else:
                values = gl.amd.cdna4.buffer_load(
                    peers[(RANK + step) % WORLD_SIZE],
                    source_offsets,
                    mask,
                    0,
                    cache=".cg",
                )
            loaded += (values,)
        for step in gl.static_range(WORLD_SIZE):
            destination = ((RANK + step) % WORLD_SIZE) * local_elements + offsets
            mask = (offsets < local_elements) & (destination < rows * WIDTH)
            gl.amd.cdna4.buffer_store(loaded[step], output, destination, mask)
    # The output projection may immediately overwrite this buffer. Every reader
    # must finish before any rank returns to that producer on the main stream.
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


@gluon.jit(do_not_specialize=["local_rows"])
def iris_a2a_fp8_qkv(
    packet,
    query,
    key,
    value,
    slots,
    ready_flags,
    heaps,
    local_rows,
    RANK: gl.constexpr,
    FLAG_ROWS: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    WAIT_VMEM: gl.constexpr,
):
    """Pull two query rows or sixteen K/V rows per 4 KiB tile from each TP4 source.

    The four consecutive bundles of a token belong to ranks 0 through 3.
    Only the destination knows the physical slot for each token.
    """
    # Units are 32-bit words. Q, K and V planes stay disjoint until exit.
    program = gl.program_id(0)
    peers = _iris_peer_pointers(packet, heaps, RANK)
    epoch = (
        gl.atomic_add(ready_flags + program * 4 + RANK, 1, sem="relaxed", scope="gpu")
        + 1
    )
    _iris_rendezvous(ready_flags, heaps, program, epoch, RANK, NUM_WARPS, True)
    lanes = gl.arange(0, 1024, layout=gl.BlockedLayout([4], [64], [NUM_WARPS], [0]))
    # 2 x 2048-byte queries per tile. local_rows is a multiple of 16.
    for i in range(program, local_rows // 2, gl.num_programs(0)):
        src = ((2 * i + lanes // 512) * 4 + RANK) * 512 + lanes % 512
        parts = ()
        for step in gl.static_range(4):
            parts += (
                gl.amd.cdna4.buffer_load(peers[(RANK + step) % 4], src, cache=".cg"),
            )
        for step in gl.static_range(4):
            dst = ((RANK + step) % 4 * local_rows + 2 * i) * 512 + lanes
            gl.amd.cdna4.buffer_store(parts[step], query, dst)
    # 16 x 256 bytes per tile. slots already describe receiver-local placement.
    for i in range(program, local_rows // 16, gl.num_programs(0)):
        rows = 16 * i + lanes // 64
        ch = lanes % 64
        src = local_rows * 2048 + (4 * rows + RANK) * 64 + ch
        keys = ()
        values = ()
        destinations = ()
        for step in gl.static_range(4):
            peer = (RANK + step) % 4
            off = gl.load(slots + peer * local_rows + rows).to(gl.int64) * 64 + ch
            destinations += (off,)
            keys += (
                gl.amd.cdna4.buffer_load(peers[(RANK + step) % 4], src, cache=".cg"),
            )
            values += (
                gl.amd.cdna4.buffer_load(
                    peers[(RANK + step) % 4], src + local_rows * 256, cache=".cg"
                ),
            )
        for step in gl.static_range(4):
            gl.store(key + destinations[step], keys[step])
            gl.store(value + destinations[step], values[step])
    # The very next attention launch can write heads over any peer's packet.
    WAIT_VMEM()
    gl.barrier()
    _iris_rendezvous(
        ready_flags + FLAG_ROWS * 4, heaps, program, epoch, RANK, NUM_WARPS, False
    )


@gluon.jit(do_not_specialize=["rows"])
def iris_a2a_heads_to_owners(
    source,
    output,
    ready_flags,
    heaps,
    rows,
    RANK: gl.constexpr,
    WIDTH: gl.constexpr,
    FLAG_ROWS: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    WAIT_VMEM: gl.constexpr,
):
    """Send every token owner its rows of each rank's attention heads.

    source holds this rank's heads for all rows, [rows, WIDTH] BF16 in
    symmetric memory, WIDTH the model's attention output width over
    WORLD_SIZE. Owner RANK pulls its ceil(rows / WORLD_SIZE) rows from every
    rank into output [ceil(rows / WORLD_SIZE), WIDTH * WORLD_SIZE], rank r's
    heads at columns [r * WIDTH, (r + 1) * WIDTH),
    the order of the full output projection's input. NUM_WARPS waves cover
    one source row. Padding rows past rows are left unwritten. ready_flags
    publish the source and hold its reuse until every peer has read it.
    """
    WORLD_SIZE: gl.constexpr = len(heaps)
    program = gl.program_id(0)
    peers = _iris_peer_pointers(source, heaps, RANK)
    epoch = (
        gl.atomic_add(
            ready_flags + program * WORLD_SIZE + RANK, 1, sem="relaxed", scope="gpu"
        )
        + 1
    )
    # The source is written by ordinary write-back stores.
    _iris_rendezvous(ready_flags, heaps, program, epoch, RANK, NUM_WARPS, True)
    local_rows = gl.cdiv(rows, WORLD_SIZE)
    first = gl.minimum(RANK * local_rows, rows)
    owned = gl.minimum(rows - first, local_rows)
    lanes = gl.arange(0, WIDTH, layout=gl.BlockedLayout([8], [64], [NUM_WARPS], [0]))
    # One (row, source rank) pair a job. Row bases are int64, since row x
    # width grows with the batch; lanes stay int32 within a row.
    for job in range(program, owned * WORLD_SIZE, gl.num_programs(0)):
        row = job // WORLD_SIZE
        step = job - row * WORLD_SIZE
        peer = peers[RANK]
        for delta in gl.static_range(1, WORLD_SIZE):
            peer = gl.where(step == delta, peers[(RANK + delta) % WORLD_SIZE], peer)
        source_rank = (RANK + step) % WORLD_SIZE
        source_row = peer + (first + row).to(gl.int64) * WIDTH
        output_row = (
            output + row.to(gl.int64) * (WIDTH * WORLD_SIZE) + source_rank * WIDTH
        )
        values = gl.amd.cdna4.buffer_load(source_row, lanes, cache=".cg")
        gl.amd.cdna4.buffer_store(values, output_row, lanes)
    # The source buffer is reused right after: every reader must finish first.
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
def iris_fused_a2a_transpose_qkvg_norm_rope(
    source,
    source_scales,
    query,
    key,
    value,
    gate,
    positions,
    cos_sin_cache,
    ready_flags,
    heaps,
    rows,
    RANK: gl.constexpr,
    FLAG_ROWS: gl.constexpr,
    ROPE: gl.constexpr,
    GATE: gl.constexpr,
    EPS: gl.constexpr,
    Q_SCALE: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    INT8_BLOCK16: gl.constexpr,
    WAIT_VMEM: gl.constexpr,
):
    """Exchange owned QKVG rows and normalize/rotate the received Q and K heads.

    Read this rank's heads from each source row. Apply head-width-64 RMSNorm,
    Q_SCALE to queries, and optional RoPE using positions and cos_sin_cache;
    compute in FP32 and round once to BF16. Write query/key/value outputs and,
    with GATE, the gate output, copying V and gate unchanged. Without GATE the
    gate columns are not read (the token owner applies its own gate) and gate
    is unused. ready_flags protect source reuse. The attention
    prologue still owns the KV-cache write. INT8_BLOCK16: source holds INT8
    codes and source_scales their block-16 scales (payload.py), decoded to BF16
    on arrival; otherwise source_scales is unused.
    """
    WORLD_SIZE: gl.constexpr = len(heaps)
    BUNDLE_WIDTH: gl.constexpr = 18432 // WORLD_SIZE
    Q_WIDTH: gl.constexpr = 8192 // WORLD_SIZE
    KV_WIDTH: gl.constexpr = 1024 // WORLD_SIZE
    Q_HEADS: gl.constexpr = 128 // WORLD_SIZE
    QK_HEADS: gl.constexpr = 144 // WORLD_SIZE
    program = gl.program_id(0)
    peers = _iris_peer_pointers(source, heaps, RANK)
    if INT8_BLOCK16:
        scale_peers = _iris_peer_pointers(source_scales, heaps, RANK)
    epoch = (
        gl.atomic_add(
            ready_flags + program * WORLD_SIZE + RANK, 1, sem="relaxed", scope="gpu"
        )
        + 1
    )
    # The completed hipBLAS producer uses ordinary write-back stores.
    _iris_rendezvous(ready_flags, heaps, program, epoch, RANK, NUM_WARPS, True)
    local_rows = gl.cdiv(rows, WORLD_SIZE)
    # Match the portable head64 prologue's per-head reduction association.
    head_layout: gl.constexpr = gl.BlockedLayout([1, 8], [8, 8], [NUM_WARPS, 1], [1, 0])
    heads = gl.arange(0, 64, layout=gl.SliceLayout(1, head_layout))
    channels = gl.arange(0, 64, layout=gl.SliceLayout(0, head_layout))
    copy_lanes = gl.arange(
        0, 4096, layout=gl.BlockedLayout([8], [64], [NUM_WARPS], [0])
    )
    for job in range(program, local_rows * WORLD_SIZE, gl.num_programs(0)):
        owner = job % WORLD_SIZE
        local_row = job // WORLD_SIZE
        row = owner * local_rows + local_row
        if row < rows:
            peer = peers[0]
            for candidate in gl.static_range(1, WORLD_SIZE):
                peer = gl.where(owner == candidate, peers[candidate], peer)
            if INT8_BLOCK16:
                scale_peer = scale_peers[0]
                for candidate in gl.static_range(1, WORLD_SIZE):
                    scale_peer = gl.where(
                        owner == candidate, scale_peers[candidate], scale_peer
                    )
            source_row = local_row * 18432 + RANK * BUNDLE_WIDTH
            offsets = source_row + heads[:, None] * 64 + channels[None, :]
            if INT8_BLOCK16:
                raw = load_int8_block16(
                    peer, scale_peer, offsets, heads[:, None] < QK_HEADS
                )
            else:
                raw = gl.amd.cdna4.buffer_load(
                    peer, offsets, heads[:, None] < QK_HEADS, 0, cache=".cg"
                )
            fp32 = raw.to(gl.float32)
            inverse = gl.rsqrt(gl.sum(fp32 * fp32, 1) / 64 + EPS)
            normalized = fp32 * inverse[:, None]
            normalized = normalized * gl.where(heads < Q_HEADS, Q_SCALE, 1.0)[:, None]
            if ROPE:
                position = gl.load(positions + row).to(gl.int64)
                cos = gl.load(cos_sin_cache + position * 64 + channels // 2)
                sin = gl.load(cos_sin_cache + position * 64 + 32 + channels // 2)
                even_indices = heads[:, None] * 0 + (channels & ~1)[None, :]
                odd_indices = heads[:, None] * 0 + (channels | 1)[None, :]
                x1 = gl.gather(normalized, even_indices, 1)
                x2 = gl.gather(normalized, odd_indices, 1)
                # Match the attention prologue's explicit rotation association.
                first = gl.fma(x1, cos[None, :], -x2 * sin[None, :])
                second = gl.fma(x2, cos[None, :], x1 * sin[None, :])
                normalized = gl.where((channels & 1)[None, :] == 0, first, second)
            result = normalized.to(gl.bfloat16)
            gl.amd.cdna4.buffer_store(
                result,
                query,
                row * Q_WIDTH + heads[:, None] * 64 + channels[None, :],
                heads[:, None] < Q_HEADS,
            )
            gl.amd.cdna4.buffer_store(
                result,
                key,
                row * KV_WIDTH + (heads[:, None] - Q_HEADS) * 64 + channels[None, :],
                (heads[:, None] >= Q_HEADS) & (heads[:, None] < QK_HEADS),
            )
            tail_offsets = source_row + (Q_WIDTH + KV_WIDTH) + copy_lanes
            if GATE:
                tail_mask = copy_lanes < (Q_WIDTH + KV_WIDTH)
            else:
                tail_mask = copy_lanes < KV_WIDTH
            if INT8_BLOCK16:
                tail = load_int8_block16(peer, scale_peer, tail_offsets, tail_mask)
            else:
                tail = gl.amd.cdna4.buffer_load(
                    peer, tail_offsets, tail_mask, 0, cache=".cg"
                )
            gl.amd.cdna4.buffer_store(
                tail, value, row * KV_WIDTH + copy_lanes, copy_lanes < KV_WIDTH
            )
            if GATE:
                gl.amd.cdna4.buffer_store(
                    tail,
                    gate,
                    row * Q_WIDTH + copy_lanes - KV_WIDTH,
                    (copy_lanes >= KV_WIDTH) & (copy_lanes < (Q_WIDTH + KV_WIDTH)),
                )
    # All QKVG reads finish before the output projection reuses the producer buffer.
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


@gluon.jit
def iris_join_owner_heads(
    flags, heaps, RANK: gl.constexpr, NUM_WARPS: gl.constexpr, WAIT_VMEM: gl.constexpr
):
    """Publish the attention stores with both epochs of the heads exchange."""
    gl.static_assert(len(heaps) == 4)
    program = gl.program_id(0)
    epoch = gl.atomic_add(flags + program * 4 + RANK, 1, sem="relaxed", scope="gpu") + 1
    _iris_rendezvous(flags, heaps, program, epoch, RANK, NUM_WARPS, True)
    WAIT_VMEM()
    gl.barrier()
    _iris_rendezvous(
        flags + gl.num_programs(0) * 4, heaps, program, epoch, RANK, NUM_WARPS, False
    )
