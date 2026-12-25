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

"""KVP8 decode value tail on gfx950: LSE combine and W_UV projection in one launch.

Every rank of an eight-rank KVP group holds BF16 latent partials ``x_r`` and
natural-log LSEs of all ``8 * heads`` gathered query heads (head ``d * heads +
j`` is local head ``j`` of rank ``d``) over its own KV pages. Rank ``d`` keeps
its heads' combined, projected values. Values project before they merge:
every rank projects each head's partial through that head's ``W_UV``, ``v_r =
bf16(x_r @ W_UV)`` with FP32 accumulation, and pushes ``v_r`` and the LSE into
the owner's slot; the owner weighs the eight sources as
``combine_dcp_attention_partials`` does (an infinite LSE drops its source, a
NaN LSE makes the row NaN) and sums them in rank order in FP32, rounded once,
then optionally times ``sigmoid(gate)``.

Hand-off protocol: each rank owns one uncached peer buffer (a control block,
then two slots), which the peers map. A call takes ``seq = counter + 1`` from
its control block and slot ``seq & 1``.

* Projection programs (``8 * heads * 2``; program ``p`` serves owner ``p %
  8``, local head ``p // 16`` and value half ``p // 8 % 2``): four waves split
  the head's latent, hold their quarter of ``W_UV`` in registers, project one
  16-row tile at a time with the next two tiles in flight, and store the BF16
  values straight into the owner's slot. The first half's programs store the
  LSEs. After its last tile a program waits for its stores and writes ``seq``
  into its own flag of the owner's control block. No read-modify-write
  atomics.
* Combine programs (16 output rows each) wait until all ``8 * heads * 2``
  flags of their control block reach ``seq``, then read the eight sources
  from local memory.
* Every program writes ``seq`` into its start word after reading the counter;
  the last program waits for every start word, then advances the counter. A
  CUDA graph so replays with no host state, and the row count may change
  between calls. A slot is rewritten two calls later, after every peer's
  flags of the call in between, which a peer writes only after its own
  previous call finished.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._extern import (
    extern_compile_options,
    realtime_clock,
    release_wait_vmem,
    sleep_one,
    stop_on_fault,
)
from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.kimi_k3.moe_tail.peer_memory import PeerBuffer

cdna4 = gl.amd.cdna4

WORLD = 8
LATENT = 512
VALUE = 128
_L = gl.constexpr(LATENT)
_V = gl.constexpr(VALUE)
_HALF = gl.constexpr(VALUE // 2)
_TILE = gl.constexpr(16)
_NUM_WARPS = 4
# Control block int32 words: one flag per projection program, the counter,
# then one start word per program.
CTL_BYTES = 8192
_SEQ_WORD = gl.constexpr(256)
_START_WORD = gl.constexpr(512)
_CTL_BYTES = gl.constexpr(CTL_BYTES)
_MAX_PROGRAMS = CTL_BYTES // 4 - 512


def _slot_bytes(heads: int, max_rows: int) -> int:
    return -(-WORLD * heads * max_rows * (2 * VALUE + 4) // 256) * 256


def _num_programs(heads: int, rows: int) -> int:
    return 2 * WORLD * heads + triton.cdiv(rows * heads, 16) + 1


def dcp_value_tail_supported(heads: int, rows: int) -> bool:
    """Whether the local heads and rows fit the tail's control block.

    The block holds projection flags below its counter and one start word per
    program.
    """
    return (
        heads > 0
        and rows > 0
        and 2 * WORLD * heads <= _SEQ_WORD.value
        and _num_programs(heads, rows) <= _MAX_PROGRAMS
    )


@gluon.jit
def _thread_ids(NUM_WARPS: gl.constexpr):
    return gl.arange(
        0, 64 * NUM_WARPS, layout=gl.BlockedLayout([1], [64], [NUM_WARPS], [0])
    )


@gluon.jit
def _peer_base(peers, rank):
    """The buffer address of a rank known only at run time."""
    base = peers[0]
    for r in gl.static_range(1, len(peers)):
        base = gl.where(rank == r, peers[r], base)
    return base.to(gl.uint64)


@gluon.jit
def _read_seq(ctl):
    return gl.load(ctl + _SEQ_WORD, volatile=True) + 1


@gluon.jit
def _put_word(desc, index, value, NUM_WARPS: gl.constexpr):
    """Store ``value`` at int32 word ``index`` of ``desc`` from one thread."""
    tid = _thread_ids(NUM_WARPS)
    cdna4.buffer.atomic_store(
        gl.full(tid.shape, value, gl.int32, tid.type.layout),
        desc,
        gl.full(tid.shape, index, gl.int32, tid.type.layout),
        mask=tid == 0,
        sem="relaxed",
        scope="sys",
    )


@gluon.jit
def _wait_words(desc, first, count, seq, timeout_ticks, NUM_WARPS: gl.constexpr):
    """Spin until words ``first .. first + count`` of ``desc`` reach ``seq``
    (newer values across int32 wraparound count as reached).

    A wait that takes ``timeout_ticks`` of the 100 MHz clock stops the launch
    with an illegal memory access, which the next runtime call raises; None
    waits without a limit. Only every 64th poll reads the clock, and the 64th
    starts it.
    """
    tid = _thread_ids(NUM_WARPS)
    for base in range(0, count, 64 * NUM_WARPS):
        live = base + tid < count
        seen = cdna4.buffer.atomic_load(
            desc, first + base + tid, mask=live, sem="relaxed", scope="sys"
        )
        pending = gl.max(gl.where(live & ((seen - seq) < 0), 1, 0), axis=0)
        polls, start = 0, gl.full((), 0, gl.int64)
        while pending != 0:
            sleep_one()
            seen = cdna4.buffer.atomic_load(
                desc, first + base + tid, mask=live, sem="relaxed", scope="sys"
            )
            pending = gl.max(gl.where(live & ((seen - seq) < 0), 1, 0), axis=0)
            if timeout_ticks is not None:
                polls += 1
                if polls % 64 == 0:
                    now = realtime_clock()
                    start = gl.where(polls == 64, now, start)
                    if now - start > timeout_ticks:
                        stop_on_fault()


@gluon.jit
def _source_weights(lses, MIN_NORMAL: gl.constexpr):
    """Each source's softmax weight, as ``combine_dcp_attention_partials``
    computes it; ``lses`` hold -inf for an empty source, and one NaN makes
    every weight NaN."""
    SOURCES: gl.constexpr = len(lses)
    gl.static_assert((SOURCES == 8) | (SOURCES == 9))
    maximum = lses[0]
    has_nan = lses[0] != lses[0]
    for source in gl.static_range(1, SOURCES):
        maximum = gl.maximum(maximum, lses[source])
        has_nan = has_nan | (lses[source] != lses[source])
    safe_max = gl.where(maximum == -float("inf"), 0.0, maximum)
    scaled = ()
    for source in gl.static_range(SOURCES):
        scaled += (gl.exp(lses[source] - safe_max),)
    # Paired as the records combine sums its sources: each round adds the upper
    # half onto the lower, so a ninth source meets the first.
    first = scaled[0]
    if SOURCES == 9:
        first = first + scaled[8]
    total = ((first + scaled[4]) + (scaled[2] + scaled[6])) + (
        (scaled[1] + scaled[5]) + (scaled[3] + scaled[7])
    )
    denominator = gl.maximum(total, MIN_NORMAL)
    weights = ()
    for source in gl.static_range(SOURCES):
        weights += (gl.where(has_nan, float("nan"), scaled[source] / denominator),)
    return weights


@gluon.jit
def _x_tile(x_desc, x_rows, x_columns, x_row_stride, tile, rows):
    """Tile ``tile``'s rows of the partials; rows past ``rows`` read zero out of
    bounds (an ``other`` would wait on the load where it is issued)."""
    r = x_rows + tile * _TILE
    offsets = gl.max_contiguous(
        gl.multiple_of(r * x_row_stride + x_columns, [1, 1, 8]), [1, 1, 8]
    )
    return cdna4.buffer.load(x_desc, offsets, mask=r < rows)


@gluon.jit
def _project_tile(
    x,
    weight,
    buffer,
    v_desc,
    unit_base,
    sm,
    sn,
    tile,
    rows,
    MFMA: gl.constexpr,
    RED: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    """Project one tile, add the waves' partial sums and store the BF16 values
    into the owner's slot."""
    acc = cdna4.mfma(x, weight, gl.zeros([NUM_WARPS, _TILE, _HALF], gl.float32, MFMA))
    buffer.store(acc)
    gl.barrier()
    value = gl.sum(buffer.load(RED), axis=0).to(gl.bfloat16)
    t = tile * _TILE + sm
    offsets = gl.max_contiguous(
        gl.multiple_of((unit_base + t[:, None]) * _HALF + sn[None, :], [1, 4]), [1, 4]
    )
    cdna4.buffer.store(value, v_desc, offsets, mask=(t < rows)[:, None], scope="sys")


def _launch_metadata(grid, kernel, args):
    rows, heads = args["rows"], args["HEADS"]
    sources = args["WORLD_SIZE"] * heads
    return {
        "name": kernel.name,
        "flops16": 2 * rows * sources * LATENT * VALUE,
        # The partials, LSEs and W_UV read, the projected values and LSEs
        # pushed to and read back from their owners, and the output (and gate).
        "bytes": rows * sources * (LATENT * 2 + 4)
        + sources * VALUE * LATENT * 2
        + 2 * rows * sources * (VALUE * 2 + 4)
        + rows * heads * VALUE * 2 * (2 if args["GATED"] else 1),
    }


@gluon.jit(
    launch_metadata=_launch_metadata,
    do_not_specialize=["rows", "x_rank_stride", "lse_rank_stride"],
)
def gluon_mla_dcp_value_gfx950(
    x_ptr,
    lse_ptr,
    weight_ptr,
    gate_ptr,
    out_ptr,
    peers,
    rows,
    x_rank_stride,
    x_row_stride,
    x_head_stride,
    lse_rank_stride,
    lse_row_stride,
    lse_head_stride,
    gate_row_stride,
    out_row_stride,
    RANK: gl.constexpr,
    WORLD_SIZE: gl.constexpr,
    HEADS: gl.constexpr,
    MAX_ROWS: gl.constexpr,
    SLOT_BYTES: gl.constexpr,
    GATED: gl.constexpr,
    MIN_NORMAL: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    """Project every source's latent partial, exchange it, and merge by LSE.

    Pointer and stride operands describe rank-major BF16 partials, FP32 LSEs,
    replicated W_UV weights, an optional gate, output rows, and peer buffers.
    Compile-time parameters fix the rank, TP8 head geometry, slot capacity,
    gating, and launch width. The owning-rank finisher writes merged BF16
    values to ``out_ptr``.
    """
    UNITS: gl.constexpr = 2 * WORLD_SIZE * HEADS
    KCHUNK: gl.constexpr = _L // NUM_WARPS
    DATA_BYTES: gl.constexpr = WORLD_SIZE * HEADS * MAX_ROWS * _V * 2
    pid = gl.program_id(0)
    last = gl.num_programs(0) - 1
    own = peers[RANK].to(gl.uint64)
    own_ctl = own.to(gl.pointer_type(gl.int32))
    own_ctl_desc = cdna4.buffer.make_buffer_descriptor(own_ctl, _CTL_BYTES)
    seq = _read_seq(own_ctl)
    slot = (seq & 1).to(gl.uint64)
    if pid < last:
        _put_word(own_ctl_desc, _START_WORD + pid, seq, NUM_WARPS)

    if pid < UNITS:
        owner = pid % WORLD_SIZE
        unit = pid // WORLD_SIZE
        head = unit // 2
        half = unit % 2
        mfma: gl.constexpr = gl.amd.AMDMFMALayout(
            version=4,
            instr_shape=[16, 16, 32],
            transposed=True,
            warps_per_cta=[NUM_WARPS, 1, 1],
        )
        a_layout: gl.constexpr = gl.DotOperandLayout(0, mfma, 8)
        b_layout: gl.constexpr = gl.DotOperandLayout(1, mfma, 8)

        # Wave w holds W_UV^T[head, half * 64 + n, w * KCHUNK + k] as B[w, k, n].
        bw = gl.arange(
            0, NUM_WARPS, layout=gl.SliceLayout(1, gl.SliceLayout(2, b_layout))
        )
        bk = gl.arange(0, KCHUNK, layout=gl.SliceLayout(0, gl.SliceLayout(2, b_layout)))
        bn = gl.arange(0, _HALF, layout=gl.SliceLayout(0, gl.SliceLayout(1, b_layout)))
        w_base = weight_ptr + ((owner * HEADS + head) * _V + half * _HALF) * _L
        w_desc = cdna4.buffer.make_buffer_descriptor(
            gl.multiple_of(w_base, 16), _HALF * _L * 2
        )
        w_offsets = (
            bn[None, None, :] * _L + bw[:, None, None] * KCHUNK + bk[None, :, None]
        )
        w_offsets = gl.max_contiguous(gl.multiple_of(w_offsets, [1, 8, 1]), [1, 8, 1])
        weight = cdna4.buffer.load(w_desc, w_offsets)

        # Wave w reads x[owner, row, head, w * KCHUNK + k] as A[w, row, k].
        aw = gl.arange(
            0, NUM_WARPS, layout=gl.SliceLayout(1, gl.SliceLayout(2, a_layout))
        )
        am = gl.arange(0, _TILE, layout=gl.SliceLayout(0, gl.SliceLayout(2, a_layout)))
        ak = gl.arange(0, KCHUNK, layout=gl.SliceLayout(0, gl.SliceLayout(1, a_layout)))
        x_base = x_ptr + owner * x_rank_stride + head * x_head_stride
        # Unit-stride runs of 8 elements; a record row is only 4-byte aligned,
        # which the buffer loads accept.
        x_desc = cdna4.buffer.make_buffer_descriptor(
            gl.multiple_of(x_base, 16), ((rows - 1) * x_row_stride + _L) * 2
        )
        x_columns = aw[:, None, None] * KCHUNK + ak[None, None, :]

        tiles = gl.cdiv(rows, _TILE)
        x_rows = am[None, :, None]
        xa = _x_tile(x_desc, x_rows, x_columns, x_row_stride, 0, rows)
        xb = _x_tile(x_desc, x_rows, x_columns, x_row_stride, 1, rows)

        peer = _peer_base(peers, owner)
        slot_base = peer + _CTL_BYTES + slot * SLOT_BYTES
        v_desc = cdna4.buffer.make_buffer_descriptor(
            gl.multiple_of(slot_base.to(gl.pointer_type(gl.bfloat16)), 16), DATA_BYTES
        )
        if half == 0:
            l_desc = cdna4.buffer.make_buffer_descriptor(
                (slot_base + DATA_BYTES).to(gl.pointer_type(gl.float32)),
                WORLD_SIZE * HEADS * MAX_ROWS * 4,
            )
            tid = _thread_ids(NUM_WARPS)
            for base in range(0, rows, 64 * NUM_WARPS):
                t = base + tid
                live = t < rows
                lse = gl.load(
                    lse_ptr
                    + owner * lse_rank_stride
                    + t * lse_row_stride
                    + head * lse_head_stride,
                    mask=live,
                )
                cdna4.buffer.store(
                    lse,
                    l_desc,
                    (t * HEADS + head) * WORLD_SIZE + RANK,
                    mask=live,
                    scope="sys",
                )

        # The waves' partial sums meet in shared memory (one buffer per tile
        # in flight, one barrier a tile) and each thread adds its elements'
        # four in wave order.
        red_layout: gl.constexpr = gl.BlockedLayout(
            [NUM_WARPS, 1, 4], [1, 4, 16], [1, NUM_WARPS, 1], [2, 1, 0]
        )
        store_layout: gl.constexpr = gl.SliceLayout(0, red_layout)
        red = gl.allocate_shared_memory(
            gl.float32,
            [3, NUM_WARPS, _TILE, _HALF],
            gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0]),
        )
        sm = gl.arange(0, _TILE, layout=gl.SliceLayout(1, store_layout))
        sn = gl.arange(0, _HALF, layout=gl.SliceLayout(0, store_layout))
        unit_base = ((RANK * HEADS + head) * 2 + half) * MAX_ROWS
        # Three tiles a trip, so each tile loads straight into the registers
        # it is projected from, two tiles ahead.
        for tile in range(0, tiles, 3):
            xc = _x_tile(x_desc, x_rows, x_columns, x_row_stride, tile + 2, rows)
            _project_tile(
                xa,
                weight,
                red.index(0),
                v_desc,
                unit_base,
                sm,
                sn,
                tile,
                rows,
                mfma,
                red_layout,
                NUM_WARPS,
            )
            xa = _x_tile(x_desc, x_rows, x_columns, x_row_stride, tile + 3, rows)
            if tile + 1 < tiles:
                _project_tile(
                    xb,
                    weight,
                    red.index(1),
                    v_desc,
                    unit_base,
                    sm,
                    sn,
                    tile + 1,
                    rows,
                    mfma,
                    red_layout,
                    NUM_WARPS,
                )
            xb = _x_tile(x_desc, x_rows, x_columns, x_row_stride, tile + 4, rows)
            if tile + 2 < tiles:
                _project_tile(
                    xc,
                    weight,
                    red.index(2),
                    v_desc,
                    unit_base,
                    sm,
                    sn,
                    tile + 2,
                    rows,
                    mfma,
                    red_layout,
                    NUM_WARPS,
                )
        release_wait_vmem()
        gl.barrier()
        peer_ctl = cdna4.buffer.make_buffer_descriptor(
            peer.to(gl.pointer_type(gl.int32)), _CTL_BYTES
        )
        _put_word(peer_ctl, RANK * 2 * HEADS + unit, seq, NUM_WARPS)
    elif pid < last:
        layout: gl.constexpr = gl.BlockedLayout([1, 8], [4, 16], [NUM_WARPS, 1], [1, 0])
        rr = gl.arange(0, _TILE, layout=gl.SliceLayout(1, layout))
        cc = gl.arange(0, _V, layout=gl.SliceLayout(0, layout))
        row = (pid - UNITS) * _TILE + rr
        live = row < rows * HEADS
        t = row // HEADS
        j = row % HEADS
        out_offsets = t[:, None] * out_row_stride + j[:, None] * _V + cc[None, :]
        if GATED:
            gate = gl.load(
                gate_ptr + t[:, None] * gate_row_stride + j[:, None] * _V + cc[None, :],
                mask=live[:, None],
                other=0.0,
            ).to(gl.float32)
        _wait_words(own_ctl_desc, 0, UNITS, seq, None, NUM_WARPS)

        slot_base = own + _CTL_BYTES + slot * SLOT_BYTES
        v_desc = cdna4.buffer.make_buffer_descriptor(
            gl.multiple_of(slot_base.to(gl.pointer_type(gl.bfloat16)), 16), DATA_BYTES
        )
        l_desc = cdna4.buffer.make_buffer_descriptor(
            (slot_base + DATA_BYTES).to(gl.pointer_type(gl.float32)),
            WORLD_SIZE * HEADS * MAX_ROWS * 4,
        )
        v_cols = (cc[None, :] // _HALF) * (MAX_ROWS * _HALF) + cc[None, :] % _HALF
        lses = ()
        values = ()
        for source in gl.static_range(WORLD_SIZE):
            lse = cdna4.buffer.load(
                l_desc, (t * HEADS + j) * WORLD_SIZE + source, mask=live, scope="sys"
            )
            lses += (gl.where(lse == float("inf"), -float("inf"), lse),)
            v_offsets = (
                (source * HEADS + j[:, None]) * 2 * MAX_ROWS + t[:, None]
            ) * _HALF + v_cols
            v_offsets = gl.max_contiguous(gl.multiple_of(v_offsets, [1, 8]), [1, 8])
            values += (
                cdna4.buffer.load(
                    v_desc, v_offsets, mask=live[:, None], scope="sys"
                ).to(gl.float32),
            )
        weights = _source_weights(lses, MIN_NORMAL)
        acc = gl.zeros([_TILE, _V], gl.float32, layout)
        for source in gl.static_range(WORLD_SIZE):
            empty = (lses[source] == -float("inf"))[:, None]
            acc = acc + gl.where(empty, 0.0, values[source]) * weights[source][:, None]
        result = acc.to(gl.bfloat16)
        if GATED:
            result = (result.to(gl.float32) * (1.0 / (1.0 + gl.exp(-gate)))).to(
                gl.bfloat16
            )
        gl.store(out_ptr + out_offsets, result, mask=live[:, None])
    else:
        _wait_words(own_ctl_desc, _START_WORD, last, seq, None, NUM_WARPS)
        _put_word(own_ctl_desc, _SEQ_WORD, seq, NUM_WARPS)


class GluonDcpValueTail:
    """An eight-rank KVP group's decode value tail on gfx950.

    Holds this rank's uncached peer buffer (a control block and two slots of
    ``8 * heads * max_rows`` projected rows) and every rank's buffer address.
    Construction is collective over ``group``, a CPU (gloo) group of the
    eight ranks, before graph capture. Every rank then makes the same calls in
    the same order on one stream.

    Attributes:
        heads: Local value heads per rank.
        max_rows: Maximum rows accepted by one call.
        rank: This rank's index in the eight-rank group.
        slot_bytes: Bytes in each alternating projected-value mailbox slot.
        peers: Owner of this rank's peer-visible control block and slots.
        addresses: Device addresses of every rank's peer allocation.
        value_dim: Value width of the projecting calls.
    """

    value_dim = VALUE

    def __init__(
        self, group, rank: int, device: torch.device, *, heads: int, max_rows: int
    ):
        """Collectively allocate an eight-rank value-tail communicator.

        Args:
            group: CPU process group called collectively by all eight ranks.
            rank: This rank's index in ``group``.
            device: Device on which this rank allocates its peer buffer.
            heads: Local value heads on every rank.
            max_rows: Row capacity imposed on every call.
        """
        if group.size() != WORLD:
            raise ValueError(
                f"the DCP value tail runs on {WORLD} ranks, got {group.size()}"
            )
        if not dcp_value_tail_supported(heads, max_rows):
            raise ValueError(
                f"the DCP value tail cannot serve {heads} heads x {max_rows} rows"
            )
        self.heads = heads
        self.max_rows = max_rows
        self.rank = rank
        self.slot_bytes = _slot_bytes(heads, max_rows)
        self.peers = PeerBuffer(
            CTL_BYTES + 2 * self.slot_bytes, group, rank, WORLD, device
        )
        self.addresses = tuple(self.peers.addresses.tolist())
        torch.cuda.synchronize(device)

    def serves(
        self,
        rows: int,
        weight: torch.Tensor,
        gate: torch.Tensor | None,
        out: torch.Tensor,
    ) -> bool:
        """Whether these host-visible operands fit one collective call.

        Every rank must reach the same result.
        """
        width = self.heads * VALUE
        return (
            0 < rows <= self.max_rows
            and weight.dtype == torch.bfloat16
            and weight.shape == (WORLD * self.heads, VALUE, LATENT)
            and weight.is_contiguous()
            and out.dtype == torch.bfloat16
            and out.shape == (rows, width)
            and out.stride(1) == 1
            and (
                gate is None
                or (
                    gate.dtype == torch.bfloat16
                    and gate.shape == (rows, width)
                    and gate.stride(1) == 1
                )
            )
        )

    def serves_partials(
        self,
        partials: torch.Tensor,
        lse: torch.Tensor,
        weight: torch.Tensor,
        gate: torch.Tensor | None,
        out: torch.Tensor,
    ) -> bool:
        """Whether :meth:`project_partials` serves these operands."""
        return (
            partials.dim() == 3
            and partials.dtype == torch.bfloat16
            and partials.shape[1:] == (WORLD * self.heads, LATENT)
            and partials.stride(2) == 1
            and lse.shape == partials.shape[:2]
            and lse.dtype == torch.float32
            and self.serves(partials.shape[0], weight, gate, out)
        )

    def serves_records(
        self,
        records: torch.Tensor,
        weight: torch.Tensor,
        gate: torch.Tensor | None,
        out: torch.Tensor,
    ) -> bool:
        """Whether :meth:`project_records` serves these operands."""
        return (
            records.dim() == 4
            and records.dtype == torch.int32
            and records.shape[0] == WORLD
            and records.shape[2:] == (self.heads, LATENT // 2 + 1)
            and records.is_contiguous()
            and self.serves(records.shape[1], weight, gate, out)
        )

    def project_partials(
        self,
        partials: torch.Tensor,
        lse: torch.Tensor,
        weight: torch.Tensor,
        gate: torch.Tensor | None,
        out: torch.Tensor,
    ) -> torch.Tensor:
        """Project and merge latent attention partials into ``out``.

        Args:
            partials: BF16 ``[rows, 8 * heads, 512]`` with unit inner stride.
            lse: FP32 natural-log LSEs ``[rows, 8 * heads]``.
            weight: Rank-major BF16 W_UV ``[8 * heads, 128, 512]``.
            gate: Optional BF16 sigmoid gate shaped like ``out``.
            out: BF16 destination mutated in place.

        Returns:
            ``out``, containing this rank's optionally gated projected heads.
        """
        if not self.serves_partials(partials, lse, weight, gate, out):
            raise ValueError(
                "the DCP value tail takes [rows, 8 * heads, 512] BF16 partials"
            )
        launch_gluon_mla_dcp_value_gfx950(
            self,
            partials,
            (self.heads * partials.stride(1), partials.stride(0), partials.stride(1)),
            lse,
            (self.heads * lse.stride(1), lse.stride(0), lse.stride(1)),
            weight,
            gate,
            out,
        )
        return out

    def project_records(
        self,
        records: torch.Tensor,
        weight: torch.Tensor,
        gate: torch.Tensor | None,
        out: torch.Tensor,
    ) -> torch.Tensor:
        """Project and merge packed DCP records into ``out``.

        Args:
            records: Contiguous int32 ``[8, rows, heads, 257]`` in
                ``dispatch_dcp_attention_partials`` layout.
            weight: Rank-major BF16 W_UV ``[8 * heads, 128, 512]``.
            gate: Optional BF16 sigmoid gate shaped like ``out``.
            out: BF16 destination mutated in place.

        Returns:
            ``out``, containing this rank's optionally gated projected heads.
        """
        if not self.serves_records(records, weight, gate, out):
            raise ValueError(
                "the DCP value tail takes contiguous [8, rows, heads, 257] records"
            )
        words = records.shape[1] * self.heads * (LATENT // 2 + 1)
        head_words = LATENT // 2 + 1
        launch_gluon_mla_dcp_value_gfx950(
            self,
            records.view(torch.bfloat16)[..., :LATENT],
            (2 * words, 2 * self.heads * head_words, 2 * head_words),
            records[..., LATENT // 2].view(torch.float32),
            (words, self.heads * head_words, head_words),
            weight,
            gate,
            out,
        )
        return out


def launch_gluon_mla_dcp_value_gfx950(
    tail: GluonDcpValueTail,
    x: torch.Tensor,
    x_strides: tuple[int, int, int],
    lse: torch.Tensor,
    lse_strides: tuple[int, int, int],
    weight: torch.Tensor,
    gate: torch.Tensor | None,
    out: torch.Tensor,
) -> None:
    """One call of ``tail``: BF16 partials ``x`` and FP32 ``lse`` of every
    source head, at (rank, row, head) element strides, into ``out``."""
    rows = x.shape[1] if x.dim() == 4 else x.shape[0]
    if not tail.serves(rows, weight, gate, out):
        raise ValueError("the DCP value tail does not serve these operands")
    gluon_mla_dcp_value_gfx950[(_num_programs(tail.heads, rows),)](
        x,
        lse,
        weight,
        out if gate is None else gate,
        out,
        tail.addresses,
        rows,
        *x_strides,
        *lse_strides,
        0 if gate is None else gate.stride(0),
        out.stride(0),
        RANK=tail.rank,
        WORLD_SIZE=WORLD,
        HEADS=tail.heads,
        MAX_ROWS=tail.max_rows,
        SLOT_BYTES=tail.slot_bytes,
        GATED=gate is not None,
        MIN_NORMAL=torch.finfo(torch.float32).tiny,
        NUM_WARPS=_NUM_WARPS,
        num_warps=_NUM_WARPS,
        **extern_compile_options(),
    )


__all__ = ["GluonDcpValueTail"]
