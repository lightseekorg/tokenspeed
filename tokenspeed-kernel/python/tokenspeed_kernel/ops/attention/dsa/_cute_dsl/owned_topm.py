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

"""A KVP rank's share of a merged top-k from every rank's best ``sent`` scores.

The owned selection (``owned_selection``) reads every rank's ``width`` scores
of a row. Here every rank gathers only its best ``sent`` (``OwnedTopMSend``),
and ``OwnedSelectTopM`` finds the threshold over those. A rank that sent
``sent`` live keys, all at or above it, may hold more of the merged top-k:
the selection reads that rank's full row from its memory and takes the
threshold again. Every other rank sent each of its keys at or above the first
threshold, which is at most the merged k-th key, so the union then holds every
key at or above the merged k-th with its ties, and the owned selection's radix
digits, tie quota and candidate-order output give its result bit for bit. A
row with at most ``width`` live keys in all reads every rank that sent
``sent``, so its keep-every-live-key shortcut holds too.
"""

from __future__ import annotations

import functools

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint32
from tokenspeed_kernel.ops.attention.dsa._cute_dsl.owned_selection import (
    MAX_KEYS_PER_THREAD,
    _live_key,
)
from tokenspeed_kernel.platform import pdl_enabled
from tokenspeed_kernel.thirdparty.cute_dsl.k3_decode.common.primitives import (
    bits_float,
    load_words,
)
from tokenspeed_kernel.thirdparty.cute_dsl.k3_decode.dsa.indexer import (
    BINS,
    LOW_BINS,
    block_exclusive,
    shared_add,
    table_entry,
    topdown,
    warp_sum,
)

THREADS = 256
WARPS = THREADS // 32
NEG_INF_BITS = 0xFF800000
# Pulled rows load as 16-byte words.
PULL_WORDS = 4
# Rows the selection keeps resident per SM: one wave covers 3 * SMs rows.
CTAS_PER_SM = 3


class _RadixRow:
    """The radix threshold one CTA finds over a row's keys; subclasses
    histogram their key sources in ``digit``."""

    @cute.jit
    def clear(self, hist, info, tid):
        """Zero the histogram and the digit's outputs between barriers."""
        cute.arch.sync_threads()
        for b in cutlass.range(tid, BINS, THREADS, unroll=1):
            hist[b] = Uint32(0)
        if tid == 0:
            info[2] = Int32(0)
            info[3] = Int32(0)
        cute.arch.sync_threads()

    @cute.jit
    def count(self, hist, key, shift, mask, match_shift, match):
        """Histogram ``key``'s digit when it is live and under the prefix."""
        hit = Int32(0)
        if key != Uint32(0):
            hit = Int32(1)
        if cutlass.const_expr(match_shift < 32):
            if (key >> Uint32(match_shift)) != match:
                hit = Int32(0)
        if hit != Int32(0):
            shared_add(hist.iterator + ((key >> Uint32(shift)) & mask), 1)

    @cute.jit
    def threshold(self, hist, info, scan, sources, need, tid, warp, lane):
        """The ``need``-th largest live key of ``sources`` in three radix digits
        of 11, 11 and 10 bits, and the ties at it still to take."""
        self.digit(hist, info, sources, 21, 0x7FF, 32, Uint32(0), tid)
        topdown(hist, BINS, need, info, scan, tid, warp, lane, THREADS)
        c0 = Uint32(info[2])
        need -= Uint32(info[3])
        self.digit(hist, info, sources, 10, 0x7FF, 21, c0, tid)
        topdown(hist, BINS, need, info, scan, tid, warp, lane, THREADS)
        c1 = Uint32(info[2])
        need -= Uint32(info[3])
        prefix = (c0 << Uint32(11)) | c1
        self.digit(hist, info, sources, 0, 0x3FF, 10, prefix, tid)
        topdown(hist, LOW_BINS, need, info, scan, tid, warp, lane, THREADS)
        return (prefix << Uint32(10)) | Uint32(info[2]), need - Uint32(info[3])

    @cute.jit
    def block_count(self, info, slot, value, tid, lane):
        """info[slot] = ``value`` summed over the CTA."""
        value = warp_sum(value)
        if tid == 0:
            info[slot] = Int32(0)
        cute.arch.sync_threads()
        if lane == 0:
            shared_add(info.iterator + slot, value)
        cute.arch.sync_threads()
        return Uint32(info[slot])


class OwnedTopMSend(_RadixRow):
    """Each row's best ``sent`` of ``width`` local scores, one CTA per row.

    Writes the FP32 scores of the row's ``sent`` largest live keys (all of
    them when it has fewer; at a tie at the cut, as many as fit) in no
    particular order, then ``-inf``.
    """

    def __init__(self, width: int, sent: int, enable_pdl: bool):
        self.width, self.sent = width, sent
        self.keys = width // THREADS
        self.enable_pdl = enable_pdl

    @cute.jit
    def __call__(self, scores: cute.Tensor, out: cute.Tensor, stream):
        self.kernel(scores, out).launch(
            grid=(out.shape[0], 1, 1),
            block=(THREADS, 1, 1),
            stream=stream,
            use_pdl=self.enable_pdl,
        )

    @cute.jit
    def digit(self, hist, info, sources, shift, mask, match_shift, match, tid):
        self.clear(hist, info, tid)
        for i in cutlass.range_constexpr(self.keys):
            self.count(hist, sources[i], shift, mask, match_shift, match)
        cute.arch.sync_threads()

    @cute.kernel
    def kernel(self, scores, out):
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(tid // 32)
        lane = tid % 32
        smem = cutlass.memory.SmemAllocator()
        hist = smem.allocate_tensor(Uint32, cute.make_layout(BINS), 16)
        scan = smem.allocate_tensor(Uint32, cute.make_layout(WARPS), 16)
        info = smem.allocate_tensor(Int32, cute.make_layout(8), 16)
        values = []
        keys = []
        live = Uint32(0)
        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_wait()
        for i in cutlass.range_constexpr(self.keys):
            value = scores[row, tid + THREADS * i]
            key = _live_key(value)
            if key != Uint32(0):
                live += Uint32(1)
            values.append(value)
            keys.append(key)
        live = self.block_count(info, 4, live, tid, lane)

        threshold = Uint32(0)
        take = Uint32(0)
        tie_rank = Uint32(0)
        if live > Uint32(self.sent):
            threshold, take = self.threshold(
                hist, info, scan, keys, Uint32(self.sent), tid, warp, lane
            )
            ties = Uint32(0)
            for i in cutlass.range_constexpr(self.keys):
                if keys[i] == threshold:
                    ties += Uint32(1)
            tie_rank, _ = block_exclusive(ties, scan, warp, lane, WARPS)
        kept = Uint32(0)
        keep = []
        for i in cutlass.range_constexpr(self.keys):
            k = Int32(0)
            if keys[i] > threshold:
                k = Int32(1)
            if keys[i] == threshold and keys[i] != Uint32(0):
                if tie_rank < take:
                    k = Int32(1)
                tie_rank += Uint32(1)
            kept += Uint32(k)
            keep.append(k)
        at, count = block_exclusive(kept, scan, warp, lane, WARPS)
        for i in cutlass.range_constexpr(self.keys):
            if keep[i] != Int32(0):
                out[row, Int32(at)] = values[i]
                at += Uint32(1)
        for c in cutlass.range(tid, self.sent, THREADS, unroll=1):
            if c >= Int32(count):
                out[row, c] = bits_float(Uint32(NEG_INF_BITS))
        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_launch_dependents()


class OwnedSelectTopM(_RadixRow):
    """Select one rank's share of the merged top-k from every rank's best
    ``sent`` scores, one CTA per row.

    Reads ``degree`` ranks' gathered FP32 ``[degree, rows, sent]`` best scores
    and, for a rank whose best ones cannot vouch for the rest, that rank's
    FP32 ``[rows, width]`` scores at its ``peers`` address (this rank's own
    among them). Writes what the owned selection writes from every rank's full
    scores: local slots ``[rows, width]`` and counts ``[rows]``.
    """

    def __init__(self, degree: int, width: int, sent: int, page: int, enable_pdl: bool):
        self.degree, self.width, self.sent, self.page = degree, width, sent, page
        self.own = width // THREADS
        self.got = degree * sent // THREADS
        self.enable_pdl = enable_pdl

    @cute.jit
    def __call__(
        self,
        gathered: cute.Tensor,
        peers: cute.Tensor,
        positions: cute.Tensor,
        table: cute.Tensor,
        requests: cute.Tensor,
        out: cute.Tensor,
        lens: cute.Tensor,
        rank: Int32,
        stream,
    ):
        self.kernel(
            gathered, peers, positions, table, requests, out, lens, rank
        ).launch(
            grid=(out.shape[0], 1, 1),
            block=(THREADS, 1, 1),
            stream=stream,
            use_pdl=self.enable_pdl,
            min_blocks_per_mp=CTAS_PER_SM,
        )

    def got_rank(self, i: int) -> int:
        """The rank of a thread's gathered key ``i``: every thread's ``i``-th
        lies in one rank's ``sent``."""
        return THREADS * i // self.sent

    @cute.jit
    def pulled_key(self, pulled, q, j: int, tid):
        return pulled[q * Int32(self.width) + tid + THREADS * j]

    @cute.jit
    def digit(self, hist, info, sources, shift, mask, match_shift, match, tid):
        got, pulled, pulled_ranks = sources
        self.clear(hist, info, tid)
        for i in cutlass.range_constexpr(self.got):
            if ((pulled_ranks >> Uint32(self.got_rank(i))) & Uint32(1)) == Uint32(0):
                self.count(hist, got[i], shift, mask, match_shift, match)
        for q in cutlass.range(self.degree, unroll=1):
            if ((pulled_ranks >> Uint32(q)) & Uint32(1)) != Uint32(0):
                for j in cutlass.range_constexpr(self.own):
                    key = self.pulled_key(pulled, q, j, tid)
                    self.count(hist, key, shift, mask, match_shift, match)
        cute.arch.sync_threads()

    @cute.jit
    def union_keys(self, sources, threshold, rank, tid):
        """This thread's live keys of the union, and (high half) its keys at
        ``threshold`` of ranks below ``rank``."""
        got, pulled, pulled_ranks = sources
        live = Uint32(0)
        for i in cutlass.range_constexpr(self.got):
            q = self.got_rank(i)
            if ((pulled_ranks >> Uint32(q)) & Uint32(1)) == Uint32(0):
                if got[i] != Uint32(0):
                    live += Uint32(1)
                    if got[i] == threshold and Int32(q) < rank:
                        live += Uint32(1 << 16)
        for q in cutlass.range(self.degree, unroll=1):
            if ((pulled_ranks >> Uint32(q)) & Uint32(1)) != Uint32(0):
                for j in cutlass.range_constexpr(self.own):
                    key = self.pulled_key(pulled, q, j, tid)
                    if key != Uint32(0):
                        live += Uint32(1)
                        if key == threshold and q < rank:
                            live += Uint32(1 << 16)
        return live

    @cute.jit
    def cut(self, hist, info, scan, sources, rank, tid, warp, lane):
        """The union's threshold key, the ties at it to take, and the ties at
        it on ranks below ``rank``, as the owned selection finds them over
        every rank's scores; threshold 0 keeps every live key of a union of at
        most ``width``."""
        threshold = Uint32(0)
        take = Uint32(0)
        lower = Uint32(0)
        live = self.block_count(
            info,
            4,
            self.union_keys(sources, Uint32(0), rank, tid) & Uint32(0xFFFF),
            tid,
            lane,
        )
        if live > Uint32(self.width):
            threshold, take = self.threshold(
                hist, info, scan, sources, Uint32(self.width), tid, warp, lane
            )
            lower = self.block_count(
                info,
                6,
                self.union_keys(sources, threshold, rank, tid) >> Uint32(16),
                tid,
                lane,
            )
        return threshold, take, lower

    @cute.jit
    def unvouched(self, info, counts, got, threshold, tid, lane):
        """Ranks whose gathered scores may miss some of their merged top-k:
        ``sent`` live ones, all at or above ``threshold``. The pull
        (:meth:`pull`) reads their full rows."""
        if tid < 2 * self.degree:
            counts[tid] = Uint32(0)
        cute.arch.sync_threads()
        # Word q // 2, bytes from 16 * (q % 2): rank q's live gathered keys, those at or above it.
        for k in cutlass.range_constexpr(self.degree // 2):
            word = Uint32(0)
            for i in cutlass.range_constexpr(self.got):
                q = self.got_rank(i)
                if cutlass.const_expr(q // 2 == k):
                    if got[i] != Uint32(0):
                        word += Uint32(1 << (16 * (q % 2)))
                        if got[i] >= threshold:
                            word += Uint32(1 << (16 * (q % 2) + 8))
            word = warp_sum(word)
            if lane == 0:
                for h in cutlass.range_constexpr(2):
                    q = 2 * k + h
                    shared_add(
                        counts.iterator + q, (word >> Uint32(16 * h)) & Uint32(0xFF)
                    )
                    shared_add(
                        counts.iterator + self.degree + q,
                        (word >> Uint32(16 * h + 8)) & Uint32(0xFF),
                    )
        cute.arch.sync_threads()
        if tid == 0:
            ranks = Uint32(0)
            for q in cutlass.range_constexpr(self.degree):
                if (
                    counts[q] == Uint32(self.sent)
                    and counts[self.degree + q] == counts[q]
                ):
                    ranks |= Uint32(1 << q)
            info[5] = Int32(ranks)
        cute.arch.sync_threads()
        return Uint32(info[5])

    @cute.jit
    def pull(self, pulled, peers, pulled_ranks, row, tid):
        """Read the full rows of ``pulled_ranks`` from their owners' memory
        into ``pulled`` as live keys."""
        for q in cutlass.range(self.degree, unroll=1):
            if ((pulled_ranks >> Uint32(q)) & Uint32(1)) != Uint32(0):
                base = peers[q] + Int64(row) * Int64(self.width * 4)
                for j in cutlass.range_constexpr(self.own // PULL_WORDS):
                    column = (tid + THREADS * j) * PULL_WORDS
                    words = load_words(
                        base + Int64(column * 4), count=PULL_WORDS, scope="sys"
                    )
                    for w in cutlass.range_constexpr(PULL_WORDS):
                        pulled[q * Int32(self.width) + column + w] = _live_key(
                            bits_float(Uint32(words[w]))
                        )
        cute.arch.sync_threads()

    @cute.kernel
    def kernel(self, gathered, peers, positions, table, requests, out, lens, rank):
        W = self.width
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(tid // 32)
        lane = tid % 32

        smem = cutlass.memory.SmemAllocator()
        hist = smem.allocate_tensor(Uint32, cute.make_layout(BINS), 16)
        scan = smem.allocate_tensor(Uint32, cute.make_layout(WARPS), 16)
        info = smem.allocate_tensor(Int32, cute.make_layout(8), 16)
        counts = smem.allocate_tensor(Uint32, cute.make_layout(2 * self.degree), 16)
        pulled = smem.allocate_tensor(Uint32, cute.make_layout(self.degree * W), 16)
        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_wait()

        # Gathered key i of a thread: rank got_rank(i)'s at column (THREADS * i) % sent + tid.
        got = []
        for i in cutlass.range_constexpr(self.got):
            column = (THREADS * i) % self.sent + tid
            source_rank = self.got_rank(i)
            score = gathered[source_rank, row, column]
            got.append(_live_key(score))
        threshold, take, lower = self.cut(
            hist, info, scan, (got, pulled, Uint32(0)), rank, tid, warp, lane
        )
        pulled_ranks = self.unvouched(info, counts, got, threshold, tid, lane)
        if pulled_ranks != Uint32(0):
            self.pull(pulled, peers, pulled_ranks, row, tid)
            threshold, take, lower = self.cut(
                hist, info, scan, (got, pulled, pulled_ranks), rank, tid, warp, lane
            )

        # Own candidates [tid * own, tid * own + own): above the threshold, then ties in turn.
        first = tid * self.own
        base = peers[rank] + Int64(row) * Int64(W * 4)
        own_keys = []
        ties = Uint32(0)
        for v in cutlass.range_constexpr(self.own // PULL_WORDS):
            words = load_words(
                base + Int64((first + v * PULL_WORDS) * 4),
                count=PULL_WORDS,
                mutable=True,
            )
            for w in cutlass.range_constexpr(PULL_WORDS):
                key = _live_key(bits_float(Uint32(words[w])))
                if key == threshold and key != Uint32(0):
                    ties += Uint32(1)
                own_keys.append(key)
        tie_rank, _ = block_exclusive(ties, scan, warp, lane, WARPS)
        tie_rank += lower
        request = requests[row]
        kept = Uint32(0)
        kept_slots = []
        for e in cutlass.range_constexpr(self.own):
            key = own_keys[e]
            keep = Int32(0)
            if key > threshold:
                keep = Int32(1)
            if key == threshold and key != Uint32(0):
                if tie_rank < take:
                    keep = Int32(1)
                tie_rank += Uint32(1)
            slot = Int32(-1)
            if keep != Int32(0):
                position = positions[row, first + e]
                if position >= Int32(0):
                    page = table_entry(table, request, position // Int32(self.page))
                    if page >= Int32(0):
                        slot = page * Int32(self.page) + position % Int32(self.page)
            if slot >= Int32(0):
                kept += Uint32(1)
            kept_slots.append(slot)
        at, count = block_exclusive(kept, scan, warp, lane, WARPS)
        for e in cutlass.range_constexpr(self.own):
            if kept_slots[e] >= Int32(0):
                out[row, Int32(at)] = kept_slots[e]
                at += Uint32(1)
        for c in cutlass.range(tid, W, THREADS, unroll=1):
            if c >= Int32(count):
                out[row, c] = Int32(-1)
        if tid == 0:
            lens[row] = Int32(count)


def _fake(dtype, shape, stride, align):
    return cute.runtime.make_fake_tensor(
        dtype, shape, stride=stride, assumed_align=align
    )


@functools.cache
def compile_owned_topm_send(width: int, sent: int, enable_pdl: bool):
    """Compile the best-``sent`` pass over ``width`` local scores per row.
    Rows and the row strides are runtime values."""
    sym = cute.sym_int
    scores = _fake(cutlass.Float32, (sym(), width), (cute.sym_int64(), 1), 16)
    out = _fake(cutlass.Float32, (sym(), sent), (cute.sym_int64(), 1), 16)
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        OwnedTopMSend(width, sent, enable_pdl=enable_pdl),
        scores,
        out,
        stream,
        options="--enable-tvm-ffi",
    )


@functools.cache
def compile_owned_select_topm(
    degree: int, width: int, sent: int, page: int, enable_pdl: bool
):
    """Compile the owned selection from best-``sent`` scores for a rank
    count, width and page size. Rows, strides, the table and the rank are
    runtime values."""
    sym = cute.sym_int
    gathered = _fake(
        cutlass.Float32, (degree, sym(), sent), (cute.sym_int64(), sent, 1), 4
    )
    peers = _fake(cutlass.Int64, (degree,), (1,), 8)
    positions = _fake(Int32, (sym(), width), (cute.sym_int64(), 1), 4)
    table = _fake(Int32, (sym(), sym()), (cute.sym_int64(), 1), 4)
    requests = _fake(Int32, (sym(),), (1,), 4)
    out = _fake(Int32, (sym(), width), (width, 1), 4)
    lens = _fake(Int32, (sym(),), (1,), 4)
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return cute.compile(
        OwnedSelectTopM(degree, width, sent, page, enable_pdl=enable_pdl),
        gathered,
        peers,
        positions,
        table,
        requests,
        out,
        lens,
        Int32(0),
        stream,
        options="--enable-tvm-ffi",
    )


def owned_topm_supported(*, ranks: int, topk: int, sent: int) -> bool:
    """Whether the best-``sent`` selection takes ``ranks`` ranks' top-``topk``.

    ``sent`` must split into whole CTA rows (so each gathered key's rank is
    fixed per thread), every rank's gathered keys must fit the CTA's
    registers, and ``CTAS_PER_SM`` CTAs must fit an SM's shared memory with
    every rank's full row. Host values only.
    """
    return (
        ranks >= 2
        and ranks & (ranks - 1) == 0
        and topk & (topk - 1) == 0
        and topk % (THREADS * PULL_WORDS) == 0
        and 0 < sent < topk
        and sent % THREADS == 0
        # A warp's per-rank counts share a word a byte each (unvouched).
        and 32 * (sent // THREADS) < 256
        and ranks * sent // THREADS <= MAX_KEYS_PER_THREAD
        and CTAS_PER_SM * _shared_bytes(ranks, topk) <= _shared_per_sm()
    )


def _shared_bytes(ranks: int, topk: int) -> int:
    """Shared memory of one selection CTA: every rank's pulled row, the
    histogram, and a kilobyte for the scans, counts and the driver."""
    return (ranks * topk + BINS) * 4 + 1024


@functools.cache
def _shared_per_sm() -> int:
    return torch.cuda.get_device_properties(
        torch.cuda.current_device()
    ).shared_memory_per_multiprocessor


def cute_dsl_send_owned_topm(scores: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Write each row's best ``out.shape[1]`` FP32 ``scores`` (live ones in
    column order, then ``-inf``) into ``out`` in one launch."""
    rows, width = scores.shape
    if rows:
        compile_owned_topm_send(width, out.shape[1], pdl_enabled())(scores, out)
    return out


def cute_dsl_select_owned_topm(
    gathered: torch.Tensor,
    peers: torch.Tensor,
    positions: torch.Tensor,
    local_page_table: torch.Tensor,
    query_requests: torch.Tensor,
    *,
    rank: int,
    topk: int,
    page_size: int,
    out: torch.Tensor,
    lens_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """This rank's share of the merged top-``topk`` in one launch, from every
    rank's gathered best FP32 ``[ranks, rows, sent]`` scores and, where those
    cannot vouch for a rank, its FP32 ``[rows, topk]`` scores at its ``peers``
    address (this rank's own included)."""
    degree, rows, sent = gathered.shape
    if rows:
        compile_owned_select_topm(degree, topk, sent, page_size, pdl_enabled())(
            gathered,
            peers,
            positions,
            local_page_table,
            query_requests,
            out,
            lens_out,
            rank,
        )
    return out, lens_out
