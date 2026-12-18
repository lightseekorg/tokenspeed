# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Vendored from vLLM's Kimi-K3.1 specialized decode (cutedsl/mla/dcp.py): DcpValue's
# BF16 exchange, without the query mailbox, the projected exchange and the rows a
# sparse decode pushes. Modified:
# - Row counts are runtime values: one compile per head count, degree, capacity and
#   gate kind.
# - The merge is combine_dcp_attention_partials' bit for bit (natural-log LSEs, +inf
#   as -inf, ex2.approx of (lse - max) log2(e), Triton's sum over eight lanes,
#   div.full, sources added in rank order with unfused products), every row is sent
#   and polled, and the projection and gate are MlaValue's (value.py): a call gives
#   the bits of an all-to-all, that combine and mla_value.
# - A use's parity comes from a call count in device memory, so any sequence of
#   calls alternates parities, graph replays included.
# - NaN LSEs are sent canonical, so no sent LSE is the sentinel.
# - Every poll is bounded by a timeout: a peer that never sends traps the kernel.
# - Without projection (dcp_merge) a call stores the merged BF16 latent: the bits of
#   the all-to-all and that combine.
# - A merge past the capacity runs its rounds in one launch, gated by peers' credits.
# - Projected 128-wide values (dcp_value_merge) go through the first 128 columns of the
#   same mailbox slots and merge into BF16 values times the optional sigmoid gate.
# - Compiled with TVM-FFI: calls pass torch tensors and ints on the current stream.

"""The DCP tail of a sparse MLA decode: partials to their head owners, merged and projected.

Every rank of a KVP group holds attention partials of all ``D * H`` gathered heads
over its own keys: BF16 rows ``[B, D * H, 512]`` and natural-log LSEs ``[B, D * H]``.
Head ``gh`` belongs to rank ``gh // H``. One launch per rank:

  push   every CTA stores its share of the rows and LSEs into slot ``[parity][rank]``
         of their owners' Lamport mailboxes (peer stores; a row's negative BF16
         zeros go as +0, a NaN LSE as the canonical NaN, so neither is a sentinel)
  merge  CTA (h, tile) polls the D sources of 16 rows of local head h, re-arms what
         it read, merges them in FP32 as combine_dcp_attention_partials does, rounds
         to BF16, and projects them through W_UV with the optional sigmoid gate as
         MlaValue does (or, unprojected, stores the BF16 latent ``[B, H, 512]``)

Rows already projected through W_UV (``[B, D * H, 128]``, in the first 128 columns of
each mailbox slot) merge the same way into the BF16 values ``[B, H * 128]``, times
the optional sigmoid gate.

The mailbox's data marks its own arrival, so no rank waits on a barrier. A rank
publishes into parity ``p`` again only after the use between, which every peer
starts after its merge of this use: no slot is overwritten while it is read. A
poll still unanswered past the call's timeout traps, as a hung NCCL kernel would
end the group.

A call of more rows than the capacity ``cap`` runs ``ceil(B / cap)`` rounds, each
a use of the next parity, in one launch: CTAs of pusher 0 only merge, round after
round, and the other pushers only push, so round ``i + 1`` is in flight while
round ``i`` merges. Round ``i`` refills the parity of round ``i - 2``, so a rank
sends it to an owner only once that owner's credit, the last use it has merged
and re-armed (published to every peer with ``red.max``), reaches that use. Such a
call publishes its rank's credit when it starts and after each round, and ends
only once every peer has merged all of its rounds but the last: a following
call's first round, which waits for no credit, refills a parity no peer still
reads.
"""

import math
from functools import cache

import cutlass
import cutlass.cute as cute
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
from cutlass import BFloat16, Float32, Int32, Int64, Uint32, Uint64
from cutlass.cute.runtime import make_fake_stream
from tokenspeed_kernel.thirdparty.cute_dsl.k3_decode.common.host import (
    architecture,
    fake,
)
from tokenspeed_kernel.thirdparty.cute_dsl.k3_decode.common.primitives import (
    add_rn,
    alloc,
    asm,
    at,
    bf16x2,
    bits_float,
    float_bits,
    launch,
    load_words,
    mma_into,
    no_neg_zero,
    pack_pair,
    published,
    store_relaxed,
    store_words,
    unpack_bf16,
    zeros,
)
from tokenspeed_kernel.thirdparty.cute_dsl.k3_decode.mla.value import (
    LATENT,
    VALUE,
    triton_sigmoid,
)

LSE_SENT = 0xFFFFFFFF  # a NaN no sender stores
PAIR_SENT = 0x80000000  # BF16 pair (+0, -0); sent pairs have no negative zero
CANONICAL_NAN = 0x7FC00000
THREADS = 512
ROWS = 16  # rows per merge tile
LOG2E = 0x3FB8AA3B
MIN_NORMAL = 0x00800000


@asm(Float32, pure=True)
def sub_rn(a, b):
    return "sub.rn.f32 $0,$1,$2;", "=f,f,f", (Float32(a), Float32(b))


@asm(Float32, pure=True)
def mul_rn(a, b):
    return "mul.rn.f32 $0,$1,$2;", "=f,f,f", (Float32(a), Float32(b))


@asm(Float32, pure=True)
def max_f32(a, b):
    return "max.f32 $0,$1,$2;", "=f,f,f", (Float32(a), Float32(b))


@asm(Float32, pure=True)
def triton_exp(value):
    """``tl.exp``: ex2.approx of the value times log2(e)."""
    code = f"{{ .reg .f32 t; mul.rn.f32 t,$1,0f{LOG2E:08X}; ex2.approx.f32 $0,t; }}"
    return code, "=f,f", (Float32(value),)


@asm(Float32, pure=True)
def triton_divide(a, b):
    """``a / max(b, FLT_MIN)`` as Triton's division of the weights."""
    code = f"{{ .reg .f32 t; max.f32 t,$2,0f{MIN_NORMAL:08X}; div.full.f32 $0,$1,t; }}"
    return code, "=f,f,f", (Float32(a), Float32(b))


@asm(Uint64)
def load_count(ctrl):
    return "ld.relaxed.gpu.global.u64 $0, [$1];", "=l,l", (ctrl,)


@asm(Uint64)
def global_timer():
    return "mov.u64 $0, %globaltimer;", "=l", ()


@asm()
def trap_after(deadline):
    """Trap once the ``%globaltimer`` clock passes ``deadline``."""
    code = (
        "{ .reg .u64 now; .reg .pred late;\n"
        "mov.u64 now, %globaltimer;\n"
        "setp.gt.u64 late, now, $0;\n"
        "@late trap; }"
    )
    return code, "l", (Uint64(deadline),)


@asm()
def finish(ctrl, grid, count):
    """Count this CTA in; the last one resets the ticket and publishes ``count``."""
    code = (
        "{ .reg .u32 seen; .reg .pred last;\n"
        "atom.add.acq_rel.gpu.global.u32 seen, [$0+8], 1;\n"
        "add.u32 seen, seen, 1;\n"
        "setp.eq.u32 last, seen, $1;\n"
        "@last st.relaxed.gpu.global.u32 [$0+8], 0;\n"
        "@last st.relaxed.gpu.global.u64 [$0], $2; }"
    )
    return code, "l,r,l", (ctrl, Uint32(grid), Uint64(count))


def parity(use):
    return Int32(use & Uint64(1))


def rows_from(tensor, start):
    """``tensor`` from row ``start`` on, its base advanced in 64 bits."""
    offset = Int64(start) * Int64(tensor.stride[0])
    return cute.make_tensor(tensor.iterator + offset, tensor.layout)


@asm(Uint32)
def arrive(counter):
    """Count this CTA in at ``counter``: the count before it."""
    return "atom.add.acq_rel.gpu.global.u32 $0, [$1], 1;", "=r,l", (counter,)


@asm(Uint64)
def load_credit(address):
    return "ld.acquire.sys.global.u64 $0, [$1];", "=l,l", (address,)


@asm()
def publish_credit(address, use):
    """Raise a peer's credit of this rank to ``use``, after this rank's prior writes.

    The re-arms it covers are stores to this GPU's own memory: once they reach its
    L2 (GPU scope), a peer's refill, issued after it reads the credit, lands after
    them."""
    code = "fence.acq_rel.gpu; red.relaxed.sys.global.max.u64 [$0], $1;"
    return code, "l,l", (address, Uint64(use))


class DcpValue:
    """One 512-thread CTA per (local head, merge tile, pusher): grid ``(H, tiles,
    pushers)``. Every CTA pushes its share first; CTAs of pusher 0 then merge the
    16-row tiles ``tile, tile + tiles, ..`` of their head. Warp ``r`` weights row
    ``t0 + r`` over the D sources; warp ``w`` then owns outputs ``32 (w // 4) + 8
    (w % 4) .. + 7`` of the head, as CTA ``w // 4``'s warp ``w % 4`` of MlaValue.
    The grid holds at most one CTA per SM, so every CTA's pushes land while the
    merging CTAs poll. Unprojected, ``w_uv`` and ``gate`` are never read and the
    merged rows go straight to ``output``. A call past the capacity runs its rounds in
    the same grid: CTAs of pusher 0 merge them, the others push them. Rows are
    ``width`` wide: 512 (the latent) or 128 (projected values, merged into ``output``
    ``[B, H * 128]``); either fills its slots' first ``width`` columns."""

    def __init__(self, heads: int, size: int, cap: int, gated: bool, projected: bool, width: int):  # fmt: skip
        self.heads, self.size, self.cap, self.gated = heads, size, cap, gated
        self.projected, self.width = projected, width
        self.chunks = width // 8  # 16 B chunks per row

    @cute.jit
    def __call__(self, rows, lse, box, lbox, peers, lpeers, w_uv, gate, output, ctrl: Int64, batch: Int32, rank: Int32, tiles: Int32, pushers: Int32, timeout: Int64, stream):  # fmt: skip
        args = (rows, lse, box, lbox, peers, lpeers, w_uv, gate, output, ctrl)
        args += (batch, rank, tiles, pushers, timeout, stream)
        launch(self.kernel, args, (self.heads, tiles, pushers), THREADS)

    @cute.kernel
    def kernel(self, args):
        w_uv, ctrl, tiles, pushers = args[6], args[9], args[12], args[13]
        smem = cutlass.utils.SmemAllocator()
        latent = alloc(smem, BFloat16, (ROWS, LATENT + 32), 128)
        weights = alloc(smem, Float32, (ROWS, 8))
        tid, _, _ = cute.arch.thread_idx()
        head, tile, pusher = cute.arch.block_idx()
        lane, warp = tid % 32, tid // 32
        group, quarter = lane // 4, lane % 4
        v = 32 * (warp // 4) + 8 * (warp % 4) + group
        # B fragments: 8 latent values per 32-wide chunk; A uses the same permutation.
        # Only merging CTAs project.
        wb = []
        for c in cutlass.range_constexpr(16 if self.projected else 0):
            words = (Uint32(0),) * 4
            if pusher == 0:
                words = load_words(at(w_uv, head, 32 * c + 8 * quarter, v), count=4)
            wb.append(words)
        cute.arch.griddepcontrol_wait()
        deadline = global_timer() + Uint64(args[14])
        done = load_count(ctrl)  # uses so far; round i is use done + 1 + i
        rounds = (args[10] + self.cap - 1) // self.cap
        first = (*args[:10], min(args[10], self.cap), *args[11:])  # round 0
        H = self.heads
        lead = Int32(0)  # planes that only merge
        if rounds > 1:
            lead = Int32(1)
            if head + tile + pusher == 0 and tid < self.size:
                # Every earlier use is merged here: peers may refill round 1's parity.
                publish_credit(self.credits(args, tid) + Int64(args[11]) * 8, done)
        me = (((pusher - lead) * tiles + tile) * H + head) * THREADS + tid
        threads = H * tiles * (pushers - lead) * THREADS
        if pusher >= lead:
            self.push(first, parity(done + Uint64(1)), me, threads)
        cute.arch.griddepcontrol_launch_dependents()
        if rounds > 1:
            self.run_rounds(
                args, latent, weights, wb, done, rounds, me, threads, deadline
            )
        elif pusher == 0:
            for t in range(tile, (first[10] + ROWS - 1) // ROWS, tiles):
                self.merge(first, latent, weights, wb, parity(done + Uint64(1)), deadline, t, tid)  # fmt: skip
        cute.arch.sync_threads()
        if tid == 0:
            finish(ctrl, H * tiles * pushers, done + Uint64(rounds))

    @cute.jit
    def run_rounds(
        self, args, latent, weights, wb, done, rounds, me, threads, deadline
    ):
        """A call past the capacity after round 0's push: pushing CTAs push rounds
        ``1 ..``, merging CTAs merge every round and publish its credit; then every
        CTA waits until a following call may refill this call's parities."""
        rank, tiles = args[11], args[12]
        tid, _, _ = cute.arch.thread_idx()
        head, tile, pusher = cute.arch.block_idx()
        if pusher > 0:
            for i in range(1, rounds):
                use = done + Uint64(i + 1)
                # Round i refills the parity of use - 2, once every owner merged it.
                self.wait_credits(self.credits(args, rank), use - Uint64(2), deadline, tid)  # fmt: skip
                self.push(self.round(args, i), parity(use), me, threads)
        else:
            for i in range(rounds):
                use = done + Uint64(i + 1)
                part = self.round(args, i)
                for t in range(tile, (part[10] + ROWS - 1) // ROWS, tiles):
                    self.merge(part, latent, weights, wb, parity(use), deadline, t, tid)
                cute.arch.sync_threads()
                if tid < 32:
                    self.credit(args, use, i, rounds, self.heads * tiles, tid)
        # A following call's first round refills the parity of this call's last but one.
        self.wait_credits(self.credits(args, rank), done + Uint64(rounds - 1), deadline, tid)  # fmt: skip

    @cute.jit
    def round(self, args, i):
        """``args`` of round ``i``: its rows of ``rows``, ``lse``, ``gate`` and ``output``
        from a 64-bit row offset, and its row count."""
        start = i * self.cap
        rows, lse, gate, output = (rows_from(args[k], start) for k in (0, 1, 7, 8))
        batch = min(args[10] - start, self.cap)
        return (rows, lse, *args[2:7], gate, output, args[9], batch, *args[11:])

    @cute.jit
    def wait_credits(self, credits, need, deadline, tid):
        """Wait until every owner's credit in this rank's ``credits`` reaches ``need``."""
        if tid < self.size:
            while load_credit(credits + Int64(tid) * 8) < need:
                trap_after(deadline)
        cute.arch.sync_threads()

    def credits(self, args, rank):
        """Address of rank ``rank``'s credits, past its LSE mailbox."""
        return args[5][rank] + Int64(2 * self.size * self.cap * self.heads * 4)

    @cute.jit
    def credit(self, args, use, i, rounds, merges, lane):
        """Warp 0 counts this merging CTA's round ``i`` in; in the last, lane ``s``
        raises peer ``s``'s credit of this rank to ``use``, and after the last round
        lane 0 resets the counters. A CTA is at most one round ahead of the last,
        so two counters alternate."""
        rank = args[11]
        arrivals = self.credits(args, rank) + Int64(8 * self.size)
        seen = Uint32(0)
        if lane == 0:
            seen = arrive(arrivals + Int64(4 * (i % 2))) + Uint32(1)
        seen = cute.arch.shuffle_sync(seen, 0)
        if seen == Uint32(merges * (i // 2 + 1)):
            if lane < self.size:
                publish_credit(self.credits(args, lane) + Int64(rank) * 8, use)
            if lane == 0 and i == rounds - 1:
                store_words(arrivals, (Uint32(0), Uint32(0)), scope="gpu")

    @cute.jit
    def push(self, args, parity, me, threads):
        """Pushing thread ``me``'s share (every ``threads``-th) of every LSE, then of
        every row (16 B chunks), into slot ``[parity][rank][row][gh % H]`` of head
        ``gh``'s owner's mailbox: the owners weight the sources while the rows are
        in flight."""
        rows, lse, peers, lpeers = args[0], args[1], args[4], args[5]
        batch, rank = args[10], args[11]
        H, D, cap = self.heads, self.size, self.cap
        for i in range(me, batch * D * H, threads):
            b, gh = i // (D * H), i % (D * H)
            value = lse[b, gh]
            bits = Uint32(float_bits(value))
            if value != value:
                bits = Uint32(CANONICAL_NAN)
            slot = ((parity * D + rank) * cap + b) * H + gh % H
            store_relaxed(lpeers[gh // H] + Int64(slot) * 4, (bits,))
        for i in range(me, batch * D * H * self.chunks, threads):
            r, k = i // self.chunks, i % self.chunks
            b, gh = r // (D * H), r % (D * H)
            words = load_words(at(rows, b, gh, 8 * k), count=4, mutable=True)
            slot = ((parity * D + rank) * cap + b) * H + gh % H
            address = peers[gh // H] + (Int64(slot) * LATENT + 8 * k) * 2
            store_relaxed(address, tuple(no_neg_zero(w) for w in words))

    @cute.jit
    def merge(self, args, latent, weights, wb, parity, deadline, t, tid):
        """Rows ``16 t ..`` of this head: weights, polled merge, W_UV and gate."""
        box, lbox, gate, output, batch = args[2], args[3], args[7], args[8], args[10]
        D = self.size
        head, _, _ = cute.arch.block_idx()
        lane, warp = tid % 32, tid // 32
        group, quarter = lane // 4, lane % 4
        t0 = t * ROWS
        col = head * VALUE + 32 * (warp // 4) + 8 * (warp % 4) + 2 * quarter
        gates = []
        if cutlass.const_expr(self.gated and self.projected):
            for r in cutlass.range_constexpr(2):
                bits = Uint32(0)
                if t0 + group + 8 * r < batch:
                    bits = load_words(
                        at(gate, t0 + group + 8 * r, col), count=1, mutable=True
                    )[0]
                gates.append(unpack_bf16(bits))
        if t0 + warp < batch:  # warp r: the source weights of row t0 + r
            value = Float32(-math.inf)
            source = at(lbox, parity, min(lane, D - 1), t0 + warp, head)
            word = Uint32(LSE_SENT)
            if lane < D:
                word = load_words(source, count=1, volatile=True, word_type="u32")[0]
                while word == Uint32(LSE_SENT):
                    trap_after(deadline)
                    word = load_words(source, count=1, volatile=True, word_type="u32")[0]  # fmt: skip
                store_words(source, (Uint32(LSE_SENT),))
                value = bits_float(word)
                if value == Float32(math.inf):
                    value = Float32(-math.inf)
            # Triton's eight-lane reductions: lane s holds source s.
            top = value
            nan = Int32(value != value)
            for shift in cutlass.range_constexpr(2, -1, -1):
                top = max_f32(top, cute.arch.shuffle_sync_bfly(top, 1 << shift))
                nan = nan | cute.arch.shuffle_sync_bfly(nan, 1 << shift)
            if top == Float32(-math.inf):
                top = Float32(0)
            scaled = triton_exp(sub_rn(value, top))
            total = scaled
            for shift in cutlass.range_constexpr(2, -1, -1):
                total = add_rn(total, cute.arch.shuffle_sync_bfly(total, 1 << shift))
            weight = triton_divide(scaled, total)
            if nan != 0:
                weight = bits_float(Uint32(CANONICAL_NAN))
            if value == Float32(-math.inf):
                weight = -weight - Float32(1)  # empty: its partial adds 0 * weight
            if lane < D:
                weights[warp, lane] = weight
        cute.arch.sync_threads()
        chunk = tid % self.chunks
        # Latent rows r and r + 8 of 64 chunks each; value rows r < 16 of 16 chunks.
        for half in cutlass.range_constexpr(max(1, ROWS * self.chunks // THREADS)):
            r = tid // self.chunks + THREADS // self.chunks * half
            merged = zeros(8, Float32)
            live = t0 + r < batch
            if cutlass.const_expr(self.chunks * ROWS < THREADS):
                live = live & (r < ROWS)
            if live:
                sources = [
                    at(box, parity, s, t0 + r, head, 8 * chunk) for s in range(D)
                ]
                loads = [
                    load_words(s, count=4, volatile=True, word_type="u32")
                    for s in sources
                ]
                for s in cutlass.range_constexpr(D):
                    self.add_source(
                        sources[s], loads[s], weights[r, s], merged, deadline
                    )
            pairs = tuple(
                pack_pair(merged[2 * e], merged[2 * e + 1], policy=None)
                for e in range(4)
            )
            if cutlass.const_expr(self.projected):
                store_words(latent.iterator + r * (LATENT + 32) + 8 * chunk, pairs, shared=True)  # fmt: skip
            elif cutlass.const_expr(self.width == VALUE):
                if live:
                    self.store_values(gate, output, t0 + r, head * VALUE + 8 * chunk, merged)  # fmt: skip
            elif t0 + r < batch:
                store_words(at(output, t0 + r, head, 8 * chunk), pairs)
        cute.arch.sync_threads()
        if cutlass.const_expr(self.projected):
            parts = zeros((2, 4), Float32)  # two accumulation chains
            for c in cutlass.range_constexpr(16):
                x, y = (
                    load_words(
                        latent.iterator + r * (LATENT + 32) + 32 * c + 8 * quarter,
                        count=4,
                        shared=True,
                    )
                    for r in (group, group + 8)
                )
                for s in cutlass.range_constexpr(2):
                    a = (x[2 * s], y[2 * s], x[2 * s + 1], y[2 * s + 1])
                    b = (wb[c][2 * s], wb[c][2 * s + 1])
                    mma_into(parts[s, None], a, b, bf16=True)
            acc = [parts[0, k] + parts[1, k] for k in range(4)]
            for r in cutlass.range_constexpr(2):
                row = t0 + group + 8 * r
                if row < batch:
                    lo, hi = (Float32(BFloat16(acc[2 * r + e])) for e in range(2))
                    if cutlass.const_expr(self.gated):
                        lo = lo * triton_sigmoid(gates[r][0])
                        hi = hi * triton_sigmoid(gates[r][1])
                    store_words(at(output, row, col), (bf16x2(lo, hi),))
            cute.arch.sync_threads()  # the next tile rewrites the latent and weights

    @cute.jit
    def store_values(self, gate, output, row, col, merged):
        """Eight merged values of ``row`` from column ``col``, rounded to BF16 and, when
        gated, times ``sigmoid(gate)`` as MlaValue applies it."""
        for e in cutlass.range_constexpr(4):
            lo, hi = merged[2 * e], merged[2 * e + 1]
            if cutlass.const_expr(self.gated):
                bits = load_words(at(gate, row, col + 2 * e), count=1, mutable=True)[0]
                raw = unpack_bf16(bits)
                lo = Float32(BFloat16(lo)) * triton_sigmoid(raw[0])
                hi = Float32(BFloat16(hi)) * triton_sigmoid(raw[1])
            store_words(at(output, row, col + 2 * e), (bf16x2(lo, hi),))

    @cute.jit
    def add_source(self, source, words, weight, merged, deadline):
        """Poll a source's 16 B chunk until published, re-arm it and add its eight
        values times ``weight`` (an empty source's ``-1 - weight``: zeros) to
        ``merged``, unfused, as the combine's ``acc + values * weight``."""
        while not published(words, sentinel=PAIR_SENT):
            trap_after(deadline)
            words = load_words(source, count=4, volatile=True, word_type="u32")
        store_words(source, (Uint32(PAIR_SENT),) * 4)
        empty = weight < Float32(0)
        if empty:
            weight = -weight - Float32(1)
        for e in cutlass.range_constexpr(4):
            pair = unpack_bf16(words[e])
            for k in cutlass.range_constexpr(2):
                value = pair[k]
                if empty:
                    value = Float32(0)
                merged[2 * e + k] = add_rn(merged[2 * e + k], mul_rn(value, weight))


class DcpValueMailbox:
    """A KVP group's DcpValue state: two parities of BF16 partial rows ``[2, D, cap,
    H, 512]`` and FP32 LSEs ``[2, D, cap, H]`` in symmetric memory, sentinel-armed,
    the LSEs followed by every peer's credit (the last use it merged) and this
    rank's merging CTAs' arrivals at even and odd rounds, their peers' addresses,
    the use count and the bound of every in-kernel wait (``timeout_ns``). Creation
    is collective over ``group`` (eagerly, outside graph capture)."""

    def __init__(self, group: dist.ProcessGroup, device: torch.device, *, heads: int, cap: int, timeout_ns: int) -> None:  # fmt: skip
        self.size, self.rank = dist.get_world_size(group), dist.get_rank(group)
        self.heads, self.cap, self.device = heads, cap, device
        self.timeout_ns = timeout_ns
        shape = (2, self.size, cap, heads)
        with torch.cuda.device(device):
            self.partial = symm_mem.empty((*shape, LATENT), dtype=torch.bfloat16, device=device)  # fmt: skip
            words = math.prod(shape)
            # Past the LSEs: D credits (u64) and two round arrival counters (u32).
            lse = symm_mem.empty(words + 2 * self.size + 2, dtype=torch.float32, device=device)  # fmt: skip
            self.lse = lse[:words].view(shape)
            handles = [symm_mem.rendezvous(t, group=group) for t in (self.partial, lse)]  # fmt: skip
            i64 = dict(dtype=torch.int64, device=device)
            self.peers = torch.tensor(list(handles[0].buffer_ptrs), **i64)
            self.lse_peers = torch.tensor(list(handles[1].buffer_ptrs), **i64)
            self.handles = handles
            self.partial.view(torch.int32).fill_(PAIR_SENT - (1 << 32))
            self.lse.view(torch.int32).fill_(-1)
            lse[words:].zero_()
            # The call count, then the CTA ticket in the low half of word 1.
            self.ctrl = torch.zeros(2, dtype=torch.int64, device=device)
            self.sms = torch.cuda.get_device_properties(device).multi_processor_count
            self.arch = architecture(device)
            torch.cuda.synchronize(device)
        # Every rank's mailbox is armed before any peer stores into it.
        dist.barrier(group=group)

    def grid(self, batch: int, width: int) -> tuple[int, int]:
        """(merge tiles, pushers) of a ``batch``-row call of ``width``-wide rows: at
        most one CTA per SM. Past one round, merging CTAs take half the SMs and
        pushers the rest."""
        if batch > self.cap:
            tiles = min(-(-self.cap // ROWS), max(1, self.sms // 2 // self.heads))
            pushers = self.sms // (self.heads * tiles)
            if pushers < 2:
                raise ValueError(
                    f"A {batch}-row merge needs a push plane: {self.heads} heads on {self.sms} SMs"
                )
            return tiles, pushers
        tiles = min(-(-batch // ROWS), max(1, self.sms // self.heads))
        merge = self.heads * tiles
        chunks = batch * self.size * self.heads * (width // 8)
        pushers = min(max(1, self.sms // merge), -(-chunks // (merge * THREADS)))
        return tiles, max(1, pushers)


@cache
def compile_dcp_value(
    heads: int, size: int, cap: int, gated: bool, projected: bool, arch: str, width: int
):
    """DcpValue over runtime row counts and row strides."""

    def rows(rank, align):
        shape = tuple(cute.sym_int() for _ in range(rank))
        return fake(
            shape, (*(cute.sym_int(64) for _ in range(rank - 1)), 1), align=align
        )

    def lses():
        shape = (cute.sym_int(), cute.sym_int())
        return fake(shape, (cute.sym_int(), 1), torch.float32, 4)

    # The first ``width`` columns of every slot.
    box = fake((2, size, cap, heads, width), (size * cap * heads * LATENT, cap * heads * LATENT, heads * LATENT, LATENT, 1))  # fmt: skip
    lbox = fake((2, size, cap, heads), None, torch.float32, 4)
    peers = fake((size,), None, torch.int64, 8)
    # Unprojected, the latent output also fills the W_UV and gate slots.
    outputs = (rows(3, 16),) * 3
    if projected:
        w_uv = fake((heads, LATENT, VALUE), (LATENT * VALUE, 1, LATENT))
        outputs = (w_uv, rows(2, 4), rows(2, 4))
    elif width == VALUE:
        # Merged values: the output also fills the W_UV slot; the gate has its own rows.
        values = rows(2, 4)
        outputs = (values, rows(2, 4), values)
    args = (rows(3, 16), lses(), box, lbox, peers, peers, *outputs)
    args += (Int64(0), Int32(0), Int32(0), Int32(1), Int32(1), Int64(0))
    args += (make_fake_stream(use_tvm_ffi_env_stream=True),)
    return cute.compile(
        DcpValue(heads, size, cap, gated, projected, width),
        *args,
        options=f"--gpu-arch={arch} --enable-tvm-ffi",
    )


def dcp_value(rows, lse, mailbox: DcpValueMailbox, w_uv, gate, output):
    """Merge every rank's ``rows`` / ``lse`` partials of this rank's heads and
    project them: ``output = bf16(merge @ w_uv)``, times ``sigmoid(gate)`` when given.

    ``rows`` is ``[batch, >= D * H, 512]`` BF16 with unit inner stride and 16-byte
    aligned rows, ``lse`` ``[batch, >= D * H]`` FP32 natural-log with unit inner
    stride, ``w_uv`` ``[H, 512, 128]`` with the latent axis contiguous, ``gate``
    ``[batch, H * 128]`` (or None) and ``output`` ``[batch, H * 128]`` BF16 with unit
    inner stride and 4-byte aligned rows. ``batch`` is at most the mailbox capacity.
    Runs on the current stream. Every rank of the group makes the same calls."""
    batch = rows.shape[0]
    tiles, pushers = mailbox.grid(batch, LATENT)
    code = compile_dcp_value(
        mailbox.heads,
        mailbox.size,
        mailbox.cap,
        gate is not None,
        True,
        mailbox.arch,
        LATENT,
    )
    # An ungated launch passes the output for the gate, which it never reads.
    code(
        rows,
        lse,
        mailbox.partial,
        mailbox.lse,
        mailbox.peers,
        mailbox.lse_peers,
        w_uv,
        output if gate is None else gate,
        output,
        mailbox.ctrl.data_ptr(),
        batch,
        mailbox.rank,
        tiles,
        pushers,
        mailbox.timeout_ns,
    )


def dcp_merge(rows, lse, mailbox: DcpValueMailbox, output):
    """Merge every rank's ``rows`` / ``lse`` partials of this rank's heads into
    ``output``, the BF16 latent ``[batch, H, 512]`` with unit inner stride and
    16-byte aligned rows; ``rows`` and ``lse`` are as :func:`dcp_value` takes them,
    but ``batch`` is any row count: one launch merges them in rounds of the mailbox
    capacity, each a use of the mailbox, and offsets rows past them in 64 bits.
    Runs on the current stream. Every rank of the group makes the same calls;
    merges and :func:`dcp_value` calls share the mailbox and its use count."""
    batch = rows.shape[0]
    tiles, pushers = mailbox.grid(batch, LATENT)
    code = compile_dcp_value(
        mailbox.heads,
        mailbox.size,
        mailbox.cap,
        False,
        False,
        mailbox.arch,
        LATENT,
    )
    code(
        rows,
        lse,
        mailbox.partial,
        mailbox.lse,
        mailbox.peers,
        mailbox.lse_peers,
        output,
        output,
        output,
        mailbox.ctrl.data_ptr(),
        batch,
        mailbox.rank,
        tiles,
        pushers,
        mailbox.timeout_ns,
    )


def dcp_value_merge(values, lse, mailbox: DcpValueMailbox, gate, output):
    """Merge every rank's projected ``values`` / ``lse`` of this rank's heads into
    ``output`` ``[batch, H * 128]`` BF16, times ``sigmoid(gate)`` when given.

    ``values`` is ``[batch, >= D * H, 128]`` BF16 (each source's partial projected
    through its head's W_UV) with unit inner stride and 16-byte aligned rows, ``lse``
    as :func:`dcp_value` takes it, ``gate`` ``[batch, H * 128]`` (or None) and
    ``output`` with unit inner stride and 4-byte aligned rows. Any ``batch``: past the
    capacity it merges in rounds, as :func:`dcp_merge`. Runs on the current stream.
    Every rank of the group makes the same calls; they share the mailbox and its use
    count with :func:`dcp_value` and :func:`dcp_merge`."""
    batch = values.shape[0]
    tiles, pushers = mailbox.grid(batch, VALUE)
    code = compile_dcp_value(
        mailbox.heads,
        mailbox.size,
        mailbox.cap,
        gate is not None,
        False,
        mailbox.arch,
        VALUE,
    )
    # An ungated launch passes the output for the gate, which it never reads.
    code(
        values,
        lse,
        mailbox.partial[..., :VALUE],
        mailbox.lse,
        mailbox.peers,
        mailbox.lse_peers,
        output,
        output if gate is None else gate,
        output,
        mailbox.ctrl.data_ptr(),
        batch,
        mailbox.rank,
        tiles,
        pushers,
        mailbox.timeout_ns,
    )
