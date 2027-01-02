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

"""Lamport all-reduce MAX of one int64 word per row, in one launch."""

import torch
from tokenspeed_kernel._triton import gl, gluon, triton
from tokenspeed_kernel.ops.communication._iris import IrisGroup, allocation_bytes
from tokenspeed_kernel.ops.communication._iris.all_reduce import (
    _iris_peer_pointers,
    _iris_subgroup_any,
    iris_arch_policy,
)
from tokenspeed_kernel.platform import current_platform


class LamportWordMax:
    """Own the mailboxes of one group's all-reduce MAX of int64 words.

    Every rank pushes each word into its own slot of every rank's mailbox,
    waits for every rank's slot, keeps the largest word and restores the
    slots' empty markers. A word travels as four 16-bit pieces, each in a
    32-bit mailbox word that never equals the empty marker, so every int64
    value is exchanged exactly and a partly arrived word reads as missing.

    Calls alternate between two mailbox stages by a per-rank call count.
    Finishing a call needs every peer's words of that call, so no rank gets
    more than one call ahead of a peer: the stage a call writes was read and
    restored by every peer one call earlier. Every rank makes the same calls
    in one stream order.
    """

    NUM_WARPS = 4
    MAX_ROWS = 4096
    ARGMAX_BLOCK = 4096
    ARGMAX_MAX_SPLITS = 64

    @staticmethod
    def supported(world_size: int) -> bool:
        """Whether the kernel serves a group of ``world_size`` ranks."""
        return current_platform().is_cdna4 and world_size in (4, 8)

    @staticmethod
    def heap_bytes(max_rows: int, world_size: int) -> int:
        return allocation_bytes((2, world_size, max_rows, 4), torch.uint32)

    def __init__(self, peers: IrisGroup, max_rows: int):
        if not self.supported(peers.world_size) or not (1 <= max_rows <= self.MAX_ROWS):
            raise ValueError(
                f"unsupported Iris word max: world={peers.world_size}, "
                f"max_rows={max_rows}"
            )
        self.peers = peers
        self.max_rows = max_rows
        # mailbox[stage][source rank][row] holds the row's four pieces.
        self.mailbox = peers.ctx.empty(
            (2, peers.world_size, max_rows, 4), dtype=torch.uint32
        )
        self.mailbox.fill_(0x80000000)
        self.calls = torch.zeros((1,), dtype=torch.int32, device=peers.device)
        self._policy = iris_arch_policy()
        # The argmax's per-row split partials and arrival counts, and its
        # count of finished rows (the counts return to zero).
        self._partial_values = torch.empty(
            (max_rows, self.ARGMAX_MAX_SPLITS), dtype=torch.float32, device=peers.device
        )
        self._partial_indices = torch.empty(
            (max_rows, self.ARGMAX_MAX_SPLITS), dtype=torch.int32, device=peers.device
        )
        self._row_counts = torch.zeros(
            (max_rows,), dtype=torch.int32, device=peers.device
        )
        self._done = torch.zeros((1,), dtype=torch.int32, device=peers.device)

    def run(self, words: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        """Return every rank's ``words`` reduced with MAX, into ``out``.

        ``out`` may be ``words`` itself; a new tensor when None.
        """
        rows = words.shape[0]
        assert words.dtype == torch.int64 and words.dim() == 1
        assert 0 < rows <= self.max_rows and words.is_contiguous()
        if out is None:
            out = torch.empty_like(words)
        assert out.shape == words.shape and out.dtype == torch.int64
        assert out.is_contiguous()
        world_size = self.peers.world_size
        iris_lamport_word_max[(1,)](
            words,
            out,
            self.mailbox,
            self.calls,
            self.peers.addresses[:world_size],
            rows,
            RANK=self.peers.rank,
            MAX_ROWS=self.max_rows,
            NUM_WARPS=self.NUM_WARPS,
            PEER_SIGNAL_STORE_CACHE=self._policy.peer_signal_store,
            num_warps=self.NUM_WARPS,
        )
        return out

    def can_argmax(self, logits: torch.Tensor) -> bool:
        """Whether :meth:`argmax` serves ``logits``."""
        return (
            logits.dim() == 2
            and logits.device == self.peers.device
            and logits.dtype in (torch.float32, torch.bfloat16, torch.float16)
            and logits.stride(1) == 1
            and 0 < logits.shape[0] <= self.max_rows
            and 0 < logits.shape[1]
            and triton.cdiv(logits.shape[1], self.ARGMAX_BLOCK)
            <= self.ARGMAX_MAX_SPLITS
        )

    def argmax(
        self,
        logits: torch.Tensor,
        vocab_offset: int,
        out: torch.Tensor,
        block: int | None = None,
    ) -> torch.Tensor:
        """Each row's argmax over every rank's vocabulary shard, in one launch.

        The tokens are those of the packed-key MAX all-reduce
        (``vocab_parallel_argmax_keys``, :meth:`run`, ``argmax_key_index``):
        the largest value, the lowest global index among equal ones, NaN
        never chosen, ``-1`` for a row without a number on any rank. The call
        is one of this state's calls (it alternates the mailbox stage).

        Args:
            logits: This rank's ``[rows, shard]`` logits (:meth:`can_argmax`).
            vocab_offset: Global vocabulary index of the shard's first column.
            out: ``[rows]`` int64 destination.
            block: Columns a program (default: ``ARGMAX_BLOCK`` up to 12 rows,
                twice that past them).

        Returns:
            ``out``.
        """
        rows, columns = logits.shape
        assert self.can_argmax(logits)
        assert out.shape == (rows,) and out.dtype == torch.int64
        assert 0 <= vocab_offset and vocab_offset + columns <= 0xFFFFFFFF
        if block is None:
            block = self.ARGMAX_BLOCK * (1 if rows <= 12 else 2)
        splits = triton.cdiv(columns, block)
        assert splits <= self.ARGMAX_MAX_SPLITS
        world_size = self.peers.world_size
        iris_lamport_vocab_argmax[(rows, splits)](
            logits,
            logits.stride(0),
            self._partial_values,
            self._partial_indices,
            self._row_counts,
            self._done,
            out,
            self.mailbox,
            self.calls,
            self.peers.addresses[:world_size],
            rows,
            vocab_offset,
            N=columns,
            NUM_SPLITS=splits,
            SPLITS=triton.next_power_of_2(splits),
            PARTIAL_STRIDE=self.ARGMAX_MAX_SPLITS,
            BLOCK=block,
            LOAD_ELEMS=128 // (8 * logits.element_size()),
            RANK=self.peers.rank,
            MAX_ROWS=self.max_rows,
            PEER_SIGNAL_STORE_CACHE=self._policy.peer_signal_store,
            num_warps=self.NUM_WARPS,
        )
        return out


@gluon.jit
def _argmax_combine(value1, index1, value2, index2):
    take1 = (value1 > value2) | ((value1 == value2) & (index1 < index2))
    return gl.where(take1, value1, value2), gl.where(take1, index1, index2)


@gluon.jit(do_not_specialize=["stride_m", "rows", "vocab_offset"])
def iris_lamport_vocab_argmax(
    logits,
    stride_m,
    partial_values,
    partial_indices,
    row_counts,
    done,
    out,
    mailbox,
    calls_ptr,
    heaps,
    rows,
    vocab_offset,
    N: gl.constexpr,
    NUM_SPLITS: gl.constexpr,
    SPLITS: gl.constexpr,
    PARTIAL_STRIDE: gl.constexpr,
    BLOCK: gl.constexpr,
    LOAD_ELEMS: gl.constexpr,
    RANK: gl.constexpr,
    MAX_ROWS: gl.constexpr,
    PEER_SIGNAL_STORE_CACHE: gl.constexpr,
):
    """Argmax over a vocabulary sharded across TP4/TP8, in one launch.

    Program (row, split) takes the row's largest number of its ``BLOCK``
    columns (NaN skipped, the lowest column among equal ones) to the row's
    partials; the row's last split to arrive combines them, packs the
    row's key (``argmax_key``), pushes it to every rank's mailbox slot of
    this rank and row as :func:`iris_lamport_word_max` does, waits for every
    rank's slot, keeps the largest key, restores the slots and decodes the
    index. The last row to finish advances the call count.
    """
    WORLD_SIZE: gl.constexpr = len(heaps)
    SLOT: gl.constexpr = MAX_ROWS * 4
    empty: gl.constexpr = 0x80000000
    no_index: gl.constexpr = 0x7FFFFFFF
    row = gl.program_id(0)
    split = gl.program_id(1)
    vl: gl.constexpr = gl.BlockedLayout([LOAD_ELEMS], [64], [gl.num_warps()], [0])
    cols = split * BLOCK + gl.arange(0, BLOCK, layout=vl)
    live = cols < N
    vals = gl.load(
        logits + row.to(gl.int64) * stride_m + cols, mask=live, other=float("-inf")
    ).to(gl.float32)
    live = live & (vals == vals)
    vals = gl.where(live, vals, float("-inf"))
    index = gl.where(live, cols, no_index)
    best, at = gl.reduce((vals, index), 0, _argmax_combine)
    gl.store(partial_values + row * PARTIAL_STRIDE + split, best)
    gl.store(partial_indices + row * PARTIAL_STRIDE + split, at)
    arrived = gl.atomic_add(row_counts + row, 1, sem="acq_rel", scope="gpu")
    if arrived == NUM_SPLITS - 1:
        sl: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
        s = gl.arange(0, SPLITS, layout=sl)
        part = s < NUM_SPLITS
        values = gl.load(
            partial_values + row * PARTIAL_STRIDE + s,
            mask=part,
            other=float("-inf"),
            volatile=True,
        )
        indices = gl.load(
            partial_indices + row * PARTIAL_STRIDE + s,
            mask=part,
            other=no_index,
            volatile=True,
        )
        best, at = gl.reduce((values, indices), 0, _argmax_combine)
        gl.store(row_counts + row, 0)
        bits = best.to(gl.int32, bitcast=True)
        bits = gl.where(best == 0.0, 0, bits)
        ordered = gl.where(bits < 0, bits ^ 0x7FFFFFFF, bits).to(gl.int64)
        key = (ordered << 32) | (0xFFFFFFFF - (at.to(gl.int64) + vocab_offset))
        key = gl.where(at == no_index, -0x7FFFFFFFFFFFFFFF - 1, key)
        # One source rank a lane (the first WORLD_SIZE lanes), its four
        # pieces in one 16-byte access: every word has one owner.
        LANES: gl.constexpr = 64 * gl.num_warps()
        xl: gl.constexpr = gl.BlockedLayout(
            [1, 4], [64, 1], [gl.num_warps(), 1], [1, 0]
        )
        lane = gl.arange(0, LANES, layout=gl.SliceLayout(1, xl))
        rank = lane[:, None]
        piece = gl.arange(0, 4, layout=gl.SliceLayout(0, xl))[None, :]
        owned = (rank < WORLD_SIZE) & (piece < 4)
        shift = (16 * piece).to(gl.int64)
        pieces = ((key >> shift) & 0xFFFF).to(gl.uint32) + gl.zeros(
            [LANES, 4], gl.uint32, xl
        )
        calls = gl.load(calls_ptr)
        # The int32 count wraps negative; & keeps the parity where % would not.
        stage = (calls & 1) * (WORLD_SIZE * SLOT)
        offset = mailbox.to(gl.uint64) - heaps[RANK]
        bases = gl.full([LANES, 4], heaps[0], gl.uint64, xl)
        for peer in gl.static_range(1, WORLD_SIZE):
            bases = gl.where(rank == peer, heaps[peer], bases)
        slots = (bases + offset).to(gl.pointer_type(gl.uint32))
        gl.store(
            slots + (stage + RANK * SLOT + row * 4 + piece),
            pieces,
            mask=owned,
            cache_modifier=PEER_SIGNAL_STORE_CACHE,
        )
        source = gl.minimum(rank, WORLD_SIZE - 1)
        here = mailbox + (stage + source * SLOT + row * 4 + piece)
        # Each wave retries alone (no workgroup barrier in the loop).
        got = gl.load(here, mask=owned, other=0, cache_modifier=".cv", volatile=True)
        waiting = _iris_subgroup_any(gl.max((got == empty).to(gl.int32), 1))
        while waiting:
            got = gl.load(
                here, mask=owned, other=0, cache_modifier=".cv", volatile=True
            )
            waiting = _iris_subgroup_any(gl.max((got == empty).to(gl.int32), 1))
        # Disjoint pieces: their sum is the word, its top bit included.
        words = gl.sum(got.to(gl.int64) << shift, 1)
        key = gl.max(gl.where(lane < WORLD_SIZE, words, -0x7FFFFFFFFFFFFFFF - 1), 0)
        gl.store(
            here,
            gl.full([LANES, 4], empty, gl.uint32, xl),
            mask=owned,
            cache_modifier=".wt",
        )
        found = gl.where(
            key == -0x7FFFFFFFFFFFFFFF - 1, -1, 0xFFFFFFFF - (key & 0xFFFFFFFF)
        )
        gl.store(out + row, found)
        finished = gl.atomic_add(done, 1, sem="acq_rel", scope="gpu")
        if finished == rows - 1:
            gl.store(done, 0)
            gl.store(calls_ptr, calls + 1)


@gluon.jit(do_not_specialize=["rows"])
def iris_lamport_word_max(
    words_ptr,
    out_ptr,
    mailbox,
    calls_ptr,
    heaps,
    rows,
    RANK: gl.constexpr,
    MAX_ROWS: gl.constexpr,
    NUM_WARPS: gl.constexpr,
    PEER_SIGNAL_STORE_CACHE: gl.constexpr,
):
    """All-reduce MAX of int64 words across TP4/TP8.

    One workgroup; each lane owns a row at a time. All of a rank's pushes are
    issued before it waits, and its subgroups wait independently. ``out``
    may alias ``words``: a row is stored only after every row was pushed.
    Mailbox traffic uses buffer instructions: global loads and stores with
    these cache modifiers each wait for completion before the next issues.
    """
    WORLD_SIZE: gl.constexpr = len(heaps)
    BLOCK: gl.constexpr = 64 * NUM_WARPS
    SLOT: gl.constexpr = MAX_ROWS * 4
    empty: gl.constexpr = 0x80000000
    layout: gl.constexpr = gl.BlockedLayout([1, 4], [64, 1], [NUM_WARPS, 1], [1, 0])
    lane = gl.arange(0, BLOCK, layout=gl.SliceLayout(1, layout))
    piece = gl.arange(0, 4, layout=gl.SliceLayout(0, layout))
    shift = (16 * piece).to(gl.int64)[None, :]
    calls = gl.load(calls_ptr)
    # The int32 count wraps negative; & keeps the parity where % would not.
    stage = (calls & 1) * (WORLD_SIZE * SLOT)
    peers = _iris_peer_pointers(mailbox, heaps, RANK)
    for start in range(0, rows, BLOCK):
        row = start + lane
        in_rows = row < rows
        word = gl.load(words_ptr + row, mask=in_rows, other=0)
        pieces = ((word[:, None] >> shift) & 0xFFFF).to(gl.uint32)
        offsets = stage + RANK * SLOT + row[:, None] * 4 + piece[None, :]
        for peer in gl.static_range(WORLD_SIZE):
            gl.amd.cdna4.buffer_store(
                pieces,
                peers[peer],
                offsets,
                mask=in_rows[:, None],
                cache=PEER_SIGNAL_STORE_CACHE,
            )
    for start in range(0, rows, BLOCK):
        row = start + lane
        in_rows = row < rows
        offsets = stage + row[:, None] * 4 + piece[None, :]
        received = ()
        for _ in gl.static_range(WORLD_SIZE):
            received += (gl.zeros([BLOCK, 4], gl.uint32, layout),)
        waiting = True
        while waiting:
            # Issue every source's read before checking any; arrived words
            # stay until this rank restores them, so retries reread all.
            missing = gl.zeros_like(lane)
            loaded = ()
            for source in gl.static_range(WORLD_SIZE):
                arrived = gl.amd.cdna4.buffer_load(
                    mailbox,
                    source * SLOT + offsets,
                    mask=in_rows[:, None],
                    other=0,
                    cache=".cv",
                )
                loaded += (arrived,)
                missing |= gl.max((arrived == empty).to(gl.int32), 1)
            received = loaded
            waiting = _iris_subgroup_any(missing)
        # Disjoint pieces: their sum is the word, its top bit included.
        best = gl.sum(received[0].to(gl.int64) << shift, 1)
        for source in gl.static_range(1, WORLD_SIZE):
            best = gl.maximum(best, gl.sum(received[source].to(gl.int64) << shift, 1))
        for source in gl.static_range(WORLD_SIZE):
            gl.amd.cdna4.buffer_store(
                gl.full([BLOCK, 4], empty, gl.uint32, layout),
                mailbox,
                source * SLOT + offsets,
                mask=in_rows[:, None],
                cache=".wt",
            )
        gl.store(out_ptr + row, best, mask=in_rows)
    gl.store(calls_ptr, calls + 1)
