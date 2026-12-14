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

"""One-hop all-gather, all-to-all and broadcast over symmetric memory.

The payloads are small. Every rank owns a receive workspace
``[2 parities][ranks][cap units][32 B]`` mapped by every peer. A 16-byte
payload unit travels as four 64-bit LL
elements, each holding one payload word in its low half and the call's epoch
in its high half, in one 32-byte relaxed system-scope store into the
receiver's slot ``[parity][sender][unit]`` (all-gather: one store through the
NVLink multicast address reaches every rank). The receiver loads the four
elements until each carries the epoch, then stores the words. An aligned
64-bit element is single-copy atomic, so a matching epoch proves its word is
this call's: no flag, fence or sentinel, and any payload bits pass.

Calls alternate the two parity slots by a 64-bit call count. A rank writes
parity ``p`` of call ``n + 2`` only after receiving its peers' call ``n + 1``,
which each peer sends after finishing call ``n``, so no slot is overwritten
while it is read. Call ``n``'s epoch is ``(n - 1) mod (2**32 - 1) + 1``: never
0, the zeroed workspace's, so an element no call wrote never matches. A stale
element matches only where the slot's last write came a multiple of
``2 * (2**32 - 1)`` calls earlier and the read beats the call's own store. The
count lives in device memory: the last CTA of a call publishes it, so graph
replays need no host state. Every wait is bounded by ``%globaltimer``; a
timeout traps, as a hung NCCL kernel would end the group.

A float gather with a rider (``RiderGather``) moves the same units, but each
receiver stores a payload's leading units rank-major and the rest, the
rider's rows, token-major into a padded matrix, rank ``r``'s row ``t`` at
``[t][r * row units]``; it also zeroes the matrix past every rank's row.

A broadcast (``LLBroadcast``) has its own workspace, slots and call count:
only the root stores, so its peers ack each call into the root's workspace,
and the root waits for the acks of call ``n - 1`` at the end of call ``n``
before its next call may reuse that parity.
"""

from __future__ import annotations

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
from cutlass import Int32, Int64, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import from_dlpack, make_fake_compact_tensor, make_fake_stream
from cutlass.cutlass_dsl import T, dsl_user_op

# Payload bytes per unit; a unit occupies twice that in a receive slot.
UNIT = 16
THREADS = 512
# Fewer CTAs than SMs, so a call's grid fits beside the kernels around it.
MAX_CTAS = 64
# Per-rank float-gather payloads from which a call takes every SM.
WIDE_FLOAT_BYTES = 256 << 10
# An owned-score region's head: every rank's scores address, the scores 128-byte aligned.
_SCORE_HEAD = 128


def _asm(code, constraints, operands, loc, ip):
    llvm.inline_asm(
        None,
        [operand.ir_value(loc=loc, ip=ip) for operand in operands],
        code,
        constraints,
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _push_unit(src, dst, epoch, *, loc=None, ip=None):
    """Store the 16 payload bytes at ``src`` as four LL elements at ``dst``."""
    code = (
        "{ .reg .b32 w0, w1, w2, w3; .reg .b64 a, b, c, d;\n"
        "ld.global.nc.v4.b32 {w0, w1, w2, w3}, [$0];\n"
        "mov.b64 a, {w0, $2}; mov.b64 b, {w1, $2};\n"
        "mov.b64 c, {w2, $2}; mov.b64 d, {w3, $2};\n"
        "st.relaxed.sys.global.v4.b64 [$1], {a, b, c, d}; }"
    )
    _asm(code, "l,l,r", [src, dst, epoch], loc, ip)


@dsl_user_op
def _push_words(src, dst, epoch, words, *, loc=None, ip=None):
    """Store the first ``words`` (1 to 3) words at ``src`` as an LL unit.

    The unit lands at ``dst``.
    """
    code = (
        "{ .reg .b32 w0, w1, w2, z; .reg .b64 a, b, c, d; .reg .pred p;\n"
        "mov.b32 w1, 0; mov.b32 w2, 0; mov.b32 z, 0;\n"
        "ld.global.nc.b32 w0, [$0];\n"
        "setp.gt.s32 p, $3, 1; @p ld.global.nc.b32 w1, [$0+4];\n"
        "setp.gt.s32 p, $3, 2; @p ld.global.nc.b32 w2, [$0+8];\n"
        "mov.b64 a, {w0, $2}; mov.b64 b, {w1, $2};\n"
        "mov.b64 c, {w2, $2}; mov.b64 d, {z, $2};\n"
        "st.relaxed.sys.global.v4.b64 [$1], {a, b, c, d}; }"
    )
    _asm(code, "l,l,r,r", [src, dst, epoch, words], loc, ip)


# Spin until the four LL elements at $0 carry epoch $2, or trap past deadline $3.
_LL_WAIT = (
    "{ .reg .b64 a, b, c, d, now; .reg .b32 l0, h0, l1, h1, l2, h2, l3, h3;\n"
    ".reg .pred p;\n"
    "LL_WAIT${:uid}:\n"
    "ld.relaxed.sys.global.v4.b64 {a, b, c, d}, [$0];\n"
    "mov.b64 {l0, h0}, a; mov.b64 {l1, h1}, b;\n"
    "mov.b64 {l2, h2}, c; mov.b64 {l3, h3}, d;\n"
    "setp.ne.u32 p, h0, $2; @p bra LL_LATE${:uid};\n"
    "setp.ne.u32 p, h1, $2; @p bra LL_LATE${:uid};\n"
    "setp.ne.u32 p, h2, $2; @p bra LL_LATE${:uid};\n"
    "setp.ne.u32 p, h3, $2; @p bra LL_LATE${:uid};\n"
    "bra.uni LL_DONE${:uid};\n"
    "LL_LATE${:uid}:\n"
    "mov.u64 now, %globaltimer;\n"
    "setp.lt.u64 p, now, $3; @p bra LL_WAIT${:uid};\n"
    "trap;\n"
    "LL_DONE${:uid}:\n"
)


@dsl_user_op
def _poll_unit(slot, out, epoch, deadline, *, loc=None, ip=None):
    """Wait until the four LL elements at ``slot`` carry ``epoch``, store the words."""
    code = _LL_WAIT + "st.global.v4.b32 [$1], {l0, l1, l2, l3}; }"
    _asm(code, "l,l,r,l", [slot, out, epoch, deadline], loc, ip)


@dsl_user_op
def _poll_words(slot, out, epoch, deadline, words, *, loc=None, ip=None):
    """``_poll_unit``, storing only the first ``words`` (1 to 3) words."""
    code = _LL_WAIT + (
        "st.global.b32 [$1], l0;\n"
        "setp.gt.s32 p, $4, 1; @p st.global.b32 [$1+4], l1;\n"
        "setp.gt.s32 p, $4, 2; @p st.global.b32 [$1+8], l2; }"
    )
    _asm(code, "l,l,r,l,r", [slot, out, epoch, deadline, words], loc, ip)


# The float exchange's armed word: a NaN no sender stores (it sends 0x7FFFFFFF).
SENTINEL = 0xFFFFFFFF


@dsl_user_op
def _push_float_unit(src, dst, *, loc=None, ip=None):
    """Store the 16 bytes at ``src`` at ``dst``, a sentinel as 0x7FFFFFFF."""
    code = "{ .reg .b32 w0, w1, w2, w3; .reg .pred p;\n"
    code += "ld.global.nc.v4.b32 {w0, w1, w2, w3}, [$0];\n"
    for w in range(4):
        code += f"setp.eq.u32 p, w{w}, {SENTINEL}; @p mov.b32 w{w}, 0x7FFFFFFF;\n"
    code += "st.relaxed.sys.global.v4.b32 [$1], {w0, w1, w2, w3}; }"
    _asm(code, "l,l", [src, dst], loc, ip)


@dsl_user_op
def _poll_float_unit(slot, out, deadline, *, loc=None, ip=None):
    """Wait for every word at ``slot`` to land, store them, and re-arm it."""
    code = "{ .reg .b32 w0, w1, w2, w3; .reg .b64 now; .reg .pred p;\n"
    code += "SENT_WAIT${:uid}:\n"
    code += "ld.relaxed.sys.global.v4.b32 {w0, w1, w2, w3}, [$0];\n"
    for w in range(4):
        code += f"setp.eq.u32 p, w{w}, {SENTINEL}; @p bra SENT_LATE${{:uid}};\n"
    code += "bra.uni SENT_DONE${:uid};\n"
    code += "SENT_LATE${:uid}:\n"
    code += "mov.u64 now, %globaltimer;\n"
    code += "setp.lt.u64 p, now, $2; @p bra SENT_WAIT${:uid};\n"
    code += "trap;\n"
    code += "SENT_DONE${:uid}:\n"
    code += "st.global.v4.b32 [$1], {w0, w1, w2, w3};\n"
    code += (
        f"st.global.v4.b32 [$0], {{{SENTINEL}, {SENTINEL}, {SENTINEL}, {SENTINEL}}}; }}"
    )
    _asm(code, "l,l,l", [slot, out, deadline], loc, ip)


@dsl_user_op
def _store_zero_unit(dst, *, loc=None, ip=None):
    """Store 16 zero bytes at ``dst``."""
    _asm("st.global.v4.b32 [$0], {0, 0, 0, 0};", "l", [dst], loc, ip)


@dsl_user_op
def _globaltimer(*, loc=None, ip=None):
    """The ``%globaltimer`` nanosecond clock that bounds every wait."""
    value = llvm.inline_asm(
        T.i64(),
        [],
        "mov.u64 $0, %globaltimer;",
        "=l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Int64(value)


@dsl_user_op
def _load_count(ctrl, *, loc=None, ip=None):
    """The call count the last call's final CTA published at ``ctrl``."""
    value = llvm.inline_asm(
        T.i64(),
        [ctrl.ir_value(loc=loc, ip=ip)],
        "ld.relaxed.gpu.global.u64 $0, [$1];",
        "=l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint64(value)


@dsl_user_op
def _finish(ctrl, grid, count, *, loc=None, ip=None):
    """Count this CTA in; the last one resets the ticket and publishes ``count``."""
    code = (
        "{ .reg .u32 seen; .reg .pred last;\n"
        "atom.add.acq_rel.gpu.global.u32 seen, [$0+8], 1;\n"
        "add.u32 seen, seen, 1;\n"
        "setp.eq.u32 last, seen, $1;\n"
        "@last st.relaxed.gpu.global.u32 [$0+8], 0;\n"
        "@last st.relaxed.gpu.global.u64 [$0], $2; }"
    )
    _asm(code, "l,r,l", [ctrl, grid, count], loc, ip)


@dsl_user_op
def _arrive(ctrl, *, loc=None, ip=None):
    """Count this CTA in at ``ctrl``'s ticket; return how many CTAs arrived so far."""
    value = llvm.inline_asm(
        T.i32(),
        [ctrl.ir_value(loc=loc, ip=ip)],
        "atom.add.acq_rel.gpu.global.u32 $0, [$1+8], 1;",
        "=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint32(value) + Uint32(1)


@dsl_user_op
def _publish(ctrl, count, *, loc=None, ip=None):
    """Reset ``ctrl``'s ticket and publish ``count`` for the next call."""
    code = "st.relaxed.gpu.global.u32 [$0+8], 0; st.relaxed.gpu.global.u64 [$0], $1;"
    _asm(code, "l,l", [ctrl, count], loc, ip)


@dsl_user_op
def _release_u64(addr, value, *, loc=None, ip=None):
    """Store ``value`` at ``addr`` after every memory access before it, system-wide."""
    _asm("st.release.sys.global.u64 [$0], $1;", "l,l", [addr, value], loc, ip)


@dsl_user_op
def _wait_at_least(addr, value, deadline, *, loc=None, ip=None):
    """Wait until the u64 at ``addr`` reaches ``value``, or trap past ``deadline``."""
    code = (
        "{ .reg .b64 v, now; .reg .pred p;\n"
        "ACK_WAIT${:uid}:\n"
        "ld.acquire.sys.global.u64 v, [$0];\n"
        "setp.ge.u64 p, v, $1; @p bra ACK_DONE${:uid};\n"
        "mov.u64 now, %globaltimer;\n"
        "setp.lt.u64 p, now, $2; @p bra ACK_WAIT${:uid};\n"
        "trap;\n"
        "ACK_DONE${:uid}: }"
    )
    _asm(code, "l,l,l", [addr, value, deadline], loc, ip)


class LLExchange:
    """One call: push this rank's units, then receive every rank's."""

    def __init__(self, ranks: int, gather: bool, multicast: bool, floats: bool):
        self.ranks = ranks
        self.gather = gather
        self.multicast = multicast
        # Float words travel as themselves (see SENTINEL), else as LL elements.
        self.floats = floats
        self.slot = UNIT if floats else 2 * UNIT

    @cute.jit
    def __call__(self, src: Int64, out: Int64, peers: cute.Tensor, ctrl: Int64, units: Int32, cap: Int32, rank: Int32, grid: Int32, multicast: Int64, timeout: Int64, stream: cuda.CUstream):  # fmt: skip
        self.kernel(
            src, out, peers, ctrl, units, cap, rank, grid, multicast, timeout
        ).launch(  # fmt: skip
            grid=(grid, 1, 1), block=(THREADS, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, src: Int64, out: Int64, peers: cute.Tensor, ctrl: Int64, units: Int32, cap: Int32, rank: Int32, grid: Int32, multicast: Int64, timeout: Int64):  # fmt: skip
        """Push this rank's units for the call's parity, then poll every rank's."""
        tid, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        deadline = _globaltimer() + timeout
        count = _load_count(ctrl) + Uint64(1)
        epoch = Uint32((count - Uint64(1)) % Uint64(0xFFFFFFFF) + Uint64(1))
        parity = Int64(count & Uint64(1))
        sender_row = (parity * self.ranks + Int64(rank)) * Int64(cap)
        total = Int64(self.ranks) * Int64(units)
        start = Int64(block) * THREADS + Int64(tid)
        stride = Int64(grid) * THREADS
        # Push: unit j for rank d into d's slot [parity][rank][j].
        i = start
        if cutlass.const_expr(self.multicast):
            while i < Int64(units):
                self.push(src + i * UNIT, multicast + (sender_row + i) * self.slot, epoch)  # fmt: skip
                i = i + stride
        else:
            while i < total:
                d = i // Int64(units)
                j = i - d * Int64(units)
                source = src + (j if self.gather else i) * UNIT
                self.push(source, peers[Int32(d)] + (sender_row + j) * self.slot, epoch)  # fmt: skip
                i = i + stride
        # Receive: unit j of rank s from this rank's slot [parity][s][j].
        mine = peers[rank]
        parity_row = parity * self.ranks
        i = start
        while i < total:
            s = i // Int64(units)
            j = i - s * Int64(units)
            slot = mine + ((parity_row + s) * Int64(cap) + j) * self.slot
            if cutlass.const_expr(self.floats):
                _poll_float_unit(slot, out + i * UNIT, deadline)
            else:
                _poll_unit(slot, out + i * UNIT, epoch, deadline)
            i = i + stride
        cute.arch.sync_threads()
        if tid == 0:
            _finish(ctrl, Uint32(grid), count)

    @cute.jit
    def push(self, src: Int64, dst: Int64, epoch: Uint32):
        if cutlass.const_expr(self.floats):
            _push_float_unit(src, dst)
        else:
            _push_unit(src, dst, epoch)


class RiderGather:
    """One float gather whose payload's tail rows land token-major in a padded matrix."""

    def __init__(self, ranks: int, multicast: bool):
        self.ranks = ranks
        self.multicast = multicast

    @cute.jit
    def __call__(self, src: Int64, out: Int64, rows_out: Int64, peers: cute.Tensor, ctrl: Int64, units: Int32, lead: Int32, row_units: Int32, pitch: Int32, cap: Int32, rank: Int32, grid: Int32, multicast: Int64, timeout: Int64, stream: cuda.CUstream):  # fmt: skip
        self.kernel(
            src,
            out,
            rows_out,
            peers,
            ctrl,
            units,
            lead,
            row_units,
            pitch,
            cap,
            rank,
            grid,
            multicast,
            timeout,
        ).launch(  # fmt: skip
            grid=(grid, 1, 1), block=(THREADS, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, src: Int64, out: Int64, rows_out: Int64, peers: cute.Tensor, ctrl: Int64, units: Int32, lead: Int32, row_units: Int32, pitch: Int32, cap: Int32, rank: Int32, grid: Int32, multicast: Int64, timeout: Int64):  # fmt: skip
        """Push as the float gather does; unit ``j`` of rank ``s`` lands at ``out`` below ``lead``, else in ``rows_out``."""
        tid, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        deadline = _globaltimer() + timeout
        count = _load_count(ctrl) + Uint64(1)
        parity = Int64(count & Uint64(1))
        sender_row = (parity * self.ranks + Int64(rank)) * Int64(cap)
        total = Int64(self.ranks) * Int64(units)
        start = Int64(block) * THREADS + Int64(tid)
        stride = Int64(grid) * THREADS
        i = start
        if cutlass.const_expr(self.multicast):
            while i < Int64(units):
                _push_float_unit(src + i * UNIT, multicast + (sender_row + i) * UNIT)
                i = i + stride
        else:
            while i < total:
                d = i // Int64(units)
                j = i - d * Int64(units)
                _push_float_unit(src + j * UNIT, peers[Int32(d)] + (sender_row + j) * UNIT)  # fmt: skip
                i = i + stride
        mine = peers[rank]
        parity_row = parity * self.ranks
        # 32-bit (64-bit divides dominate): calls move < 2**31 units; serves_rider bounds the zeroing.
        rows = (units - lead) // row_units
        width = pitch - Int32(self.ranks) * row_units
        k = Int32(block) * THREADS + Int32(tid)
        step = grid * THREADS
        while k < Int32(self.ranks) * units:
            s = k // units
            j = k - s * units
            slot = mine + ((parity_row + Int64(s)) * Int64(cap) + Int64(j)) * UNIT
            target = out + Int64(s * lead + j) * UNIT
            if j >= lead:
                t = (j - lead) // row_units
                w = j - lead - t * row_units
                target = (
                    rows_out
                    + (Int64(t) * Int64(pitch) + Int64(s * row_units + w)) * UNIT
                )
            _poll_float_unit(slot, target, deadline)
            k = k + step
        # Past every rank's row, the padded matrix is zero.
        k = Int32(block) * THREADS + Int32(tid)
        while k < rows * width:
            t = k // width
            _store_zero_unit(rows_out + (Int64(t) * Int64(pitch) + Int64(Int32(self.ranks) * row_units + (k - t * width))) * UNIT)  # fmt: skip
            k = k + step
        cute.arch.sync_threads()
        if tid == 0:
            _finish(ctrl, Uint32(grid), count)


@functools.cache
def _compiled_rider(ranks: int, multicast: bool, device_index: int):
    with torch.cuda.device(device_index):
        peers = make_fake_compact_tensor(cutlass.Int64, (ranks,), assumed_align=8)
        args = (Int64(0), Int64(0), Int64(0), peers, Int64(0), Int32(1), Int32(0))
        args += (Int32(1), Int32(1), Int32(1), Int32(0), Int32(1), Int64(0), Int64(1))
        return cute.compile(RiderGather(ranks, multicast), *args, make_fake_stream())


@functools.cache
def _compiled(ranks: int, gather: bool, multicast: bool, floats: bool, device_index: int):  # fmt: skip
    with torch.cuda.device(device_index):
        peers = make_fake_compact_tensor(cutlass.Int64, (ranks,), assumed_align=8)
        args = (Int64(0), Int64(0), peers, Int64(0), Int32(1), Int32(1), Int32(0))
        args += (Int32(1), Int64(0), Int64(1), make_fake_stream())
        return cute.compile(LLExchange(ranks, gather, multicast, floats), *args)


class LLExchangeState:
    """A group's receive workspace, epoch and compiled calls; see the module docstring."""

    def __init__(
        self,
        group: dist.ProcessGroup,
        device: torch.device,
        *,
        cap_bytes: int,
        float_cap_bytes: int,
        score_cap_bytes: int,
        multicast: bool,
        timeout_ns: int,
    ) -> None:
        """Allocate, rendezvous, and compile the group's exchange (collective).

        Every rank calls this before graph capture; the workspace starts zeroed.
        """
        self.ranks = group.size()
        self.rank = group.rank()
        self.device = device
        self.cap_units = cap_bytes // UNIT
        self.cap_bytes = self.cap_units * UNIT
        self.float_cap_units = float_cap_bytes // UNIT
        self.float_cap_bytes = self.float_cap_units * UNIT
        self.timeout_ns = timeout_ns
        with torch.cuda.device(device):
            # Epoch 0 marks every LL element unwritten; no call's epoch is 0.
            self.workspace, self.handle, self.peers = self._workspace(
                group, self.cap_units * 2 * UNIT, 0, device
            )
            self.multicast_ptr = int(self.handle.multicast_ptr or 0) if multicast else 0
            # Each workspace's call count, then the CTA ticket in the low half
            # of word 1.
            self.ctrl = torch.zeros(2, dtype=torch.int64, device=device)
            self.peers_view = from_dlpack(self.peers, assumed_align=8)
            self.sms = torch.cuda.get_device_properties(device).multi_processor_count
            for gather in (True, False):
                _compiled(
                    self.ranks,
                    gather,
                    gather and (self.multicast_ptr != 0),
                    False,
                    device.index,
                )
            # A float cap's slots start armed with the sentinel.
            self.float_workspace: torch.Tensor | None = None
            self.float_handle = None
            self.float_peers: torch.Tensor | None = None
            self.float_peers_view = None
            self.float_multicast_ptr = 0
            self.float_ctrl: torch.Tensor | None = None
            # The owned-score region trails the float workspace: one mapping.
            score_tail = _SCORE_HEAD + score_cap_bytes if score_cap_bytes else 0
            if self.float_cap_units:
                self.float_workspace, self.float_handle, self.float_peers = (
                    self._workspace(
                        group, self.float_cap_units * UNIT, 0xFF, device, score_tail
                    )
                )
                self.float_peers_view = from_dlpack(self.float_peers, assumed_align=8)
                self.float_multicast_ptr = (
                    int(self.float_handle.multicast_ptr or 0) if multicast else 0
                )
                self.float_ctrl = torch.zeros(2, dtype=torch.int64, device=device)
                _compiled(
                    self.ranks,
                    True,
                    self.float_multicast_ptr != 0,
                    True,
                    device.index,
                )
                _compiled_rider(self.ranks, self.float_multicast_ptr != 0, device.index)
            # Scores peers read in place, after every rank's scores address (no ordinary storage).
            self.score_cap_bytes = score_cap_bytes
            self.score_region: torch.Tensor | None = None
            if score_cap_bytes:
                start = 2 * self.ranks * self.float_cap_units * UNIT
                self.score_region = self.float_workspace[start : start + score_tail]
                bases = torch.tensor(
                    [
                        ptr + start + _SCORE_HEAD
                        for ptr in self.float_handle.buffer_ptrs
                    ],
                    dtype=torch.int64,
                )
                self.score_region[: 8 * self.ranks].copy_(bases.view(torch.uint8))
            torch.cuda.synchronize(device)
        # Every rank's workspaces are set before any peer stores into them.
        dist.barrier(group=group)

    def _workspace(
        self, group, slot_bytes: int, fill: int, device, tail_bytes: int = 0
    ):
        """Return a mapped workspace as (workspace, handle, peer addresses).

        It holds two parities of ``slot_bytes`` per rank, then ``tail_bytes``,
        filled with ``fill`` and mapped by every rank.
        """
        workspace = symm_mem.empty(
            (2 * self.ranks * max(slot_bytes, UNIT) + tail_bytes,),
            dtype=torch.uint8,
            device=device,
        )
        workspace.fill_(fill)
        handle = symm_mem.rendezvous(workspace, group=group)
        peers = torch.tensor(list(handle.buffer_ptrs), dtype=torch.int64, device=device)
        return workspace, handle, peers

    def scores(self, nbytes: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        """The first ``nbytes`` of this rank's owned-score region and every
        rank's region address (int64 ``[ranks]``), or None when the region is
        smaller.

        Peers read the region in place, so between their reads and this rank's
        next write to it the group must pass a collective every rank enters
        after its reads.
        """
        if self.score_region is None or nbytes > self.score_cap_bytes:
            return None
        peers = self.score_region[: 8 * self.ranks].view(torch.int64)
        return self.score_region[_SCORE_HEAD : _SCORE_HEAD + nbytes], peers

    def serves(self, payload_bytes: int, *, floats: bool) -> bool:
        """Whether a per-rank payload of this size fits one call.

        ``floats`` asks for a payload of float words (an all-gather).
        """
        cap = self.float_cap_bytes if floats else self.cap_bytes
        return 0 < payload_bytes <= cap and payload_bytes % UNIT == 0

    def serves_rider(
        self, payload_bytes: int, *, rows: int, row_bytes: int, pitch_bytes: int
    ) -> bool:
        """Whether :meth:`launch_rider` serves a float gather of ``payload_bytes``
        whose last ``rows`` rows of ``row_bytes`` land token-major in a
        ``[rows, pitch_bytes]`` matrix. Sizes only, so every rank of a call
        decides alike."""
        lead = payload_bytes - rows * row_bytes
        # The zeroing loop's 32-bit index covers rows * pitch units plus one grid stride.
        stride = max(self.sms, MAX_CTAS) * THREADS
        return (
            self.serves(payload_bytes, floats=True)
            and rows > 0
            and row_bytes > 0
            and row_bytes % UNIT == 0
            and lead >= 0
            and lead % UNIT == 0
            and pitch_bytes % UNIT == 0
            and pitch_bytes >= self.ranks * row_bytes
            and rows * (pitch_bytes // UNIT) + stride < 2**31
        )

    def launch_rider(
        self,
        src: torch.Tensor,
        out: torch.Tensor,
        rows_out: torch.Tensor,
        lead_bytes: int,
        row_bytes: int,
    ) -> None:
        """Run one float gather with a rider; the public entry validates the tensors first.

        Each rank's first ``lead_bytes`` land rank-major in ``out``; its
        ``row_bytes`` rows after them land token-major in ``rows_out``.
        """
        payload = src.numel() * src.element_size()
        units = payload // UNIT
        cap = self.sms if payload >= WIDE_FLOAT_BYTES else MAX_CTAS
        grid = max(1, min(cap, -(-self.ranks * units // THREADS)))
        _compiled_rider(self.ranks, self.float_multicast_ptr != 0, self.device.index)(
            Int64(src.data_ptr()),
            Int64(out.data_ptr()),
            Int64(rows_out.data_ptr()),
            self.float_peers_view,
            Int64(self.float_ctrl.data_ptr()),
            Int32(units),
            Int32(lead_bytes // UNIT),
            Int32(row_bytes // UNIT),
            Int32(rows_out.shape[-1] * rows_out.element_size() // UNIT),
            Int32(self.float_cap_units),
            Int32(self.rank),
            Int32(grid),
            Int64(self.float_multicast_ptr),
            Int64(self.timeout_ns),
            cuda.CUstream(torch.cuda.current_stream(self.device).cuda_stream),
        )

    def launch(
        self, src: torch.Tensor, out: torch.Tensor, *, gather: bool, floats: bool
    ) -> None:
        """Run one call; the public entries validate the tensors first.

        ``floats`` (gathers only) sends float words as themselves.
        """
        payload = src.numel() * src.element_size() // (1 if gather else self.ranks)
        units = payload // UNIT
        # A large float gather is bandwidth-bound and takes every SM it can
        # use; smaller calls leave SMs to the kernels they overlap.
        cap = self.sms if floats and payload >= WIDE_FLOAT_BYTES else MAX_CTAS
        grid = max(1, min(cap, -(-self.ranks * units // THREADS)))
        stream = cuda.CUstream(torch.cuda.current_stream(self.device).cuda_stream)
        multicast_ptr = self.float_multicast_ptr if floats else self.multicast_ptr
        multicast = gather and multicast_ptr != 0
        _compiled(self.ranks, gather, multicast, floats, self.device.index)(
            Int64(src.data_ptr()),
            Int64(out.data_ptr()),
            self.float_peers_view if floats else self.peers_view,
            Int64((self.float_ctrl if floats else self.ctrl).data_ptr()),
            Int32(units),
            Int32(self.float_cap_units if floats else self.cap_units),
            Int32(self.rank),
            Int32(grid),
            Int64(multicast_ptr),
            Int64(self.timeout_ns),
            stream,
        )


def build_ll_exchange_state(
    group: dist.ProcessGroup,
    device: torch.device,
    *,
    cap_bytes: int,
    float_cap_bytes: int,
    score_cap_bytes: int,
    multicast: bool,
    timeout_ns: int,
) -> LLExchangeState:
    """Allocate, rendezvous and compile a group's LL exchange (collective)."""
    return LLExchangeState(
        group,
        device,
        cap_bytes=cap_bytes,
        float_cap_bytes=float_cap_bytes,
        score_cap_bytes=score_cap_bytes,
        multicast=multicast,
        timeout_ns=timeout_ns,
    )


# Broadcast workspace head: call count and CTA ticket (16 B), peer addresses, peer acks.
_BROADCAST_PEERS = 16


def _broadcast_acks(ranks: int) -> int:
    """Byte offset of the acks in a broadcast workspace of ``ranks`` ranks."""
    return _BROADCAST_PEERS + 8 * ranks


def _broadcast_slots(ranks: int) -> int:
    """Byte offset of the two parity slots, past the head, 128-byte aligned."""
    return -(-(_broadcast_acks(ranks) + 8 * ranks) // 128) * 128


class LLBroadcast:
    """One call: the root pushes its words; each peer polls its own slot.

    The root stores into every peer's slot.
    Words travel as LL units like the exchange's, in the call's parity slot;
    a final unit with fewer than four words carries zeros past them. A peer
    acks the call into the root's head after all its CTAs read their units,
    and the root's call ``n`` ends only once every peer acked call ``n - 1``,
    so call ``n + 1`` never overwrites a parity slot a peer still reads.
    """

    def __init__(self, ranks: int, multicast: bool) -> None:
        self.ranks = ranks
        self.multicast = multicast
        self.acks = _broadcast_acks(ranks)
        self.slots = _broadcast_slots(ranks)

    @cute.jit
    def __call__(self, data: Int64, peers: cute.Tensor, words: Int32, cap: Int32, rank: Int32, root: Int32, grid: Int32, multicast: Int64, timeout: Int64, stream: cuda.CUstream):  # fmt: skip
        self.kernel(
            data, peers, words, cap, rank, root, grid, multicast, timeout
        ).launch(  # fmt: skip
            grid=(grid, 1, 1), block=(THREADS, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, data: Int64, peers: cute.Tensor, words: Int32, cap: Int32, rank: Int32, root: Int32, grid: Int32, multicast: Int64, timeout: Int64):  # fmt: skip
        """Push the root's units for the call's parity, or poll this peer's."""
        tid, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        deadline = _globaltimer() + timeout
        mine = peers[rank]
        count = _load_count(mine) + Uint64(1)
        epoch = Uint32((count - Uint64(1)) % Uint64(0xFFFFFFFF) + Uint64(1))
        slots = self.slots + Int64(count & Uint64(1)) * Int64(cap) * (2 * UNIT)
        full = Int64(words) // 4
        units = (Int64(words) + 3) // 4
        start = Int64(block) * THREADS + Int64(tid)
        stride = Int64(grid) * THREADS
        i = start
        if rank == root:
            if cutlass.const_expr(self.multicast):
                while i < units:
                    self.push(data, multicast + slots, i, full, words, epoch)
                    i = i + stride
            else:
                # Unit j for the d-th peer, skipping the root.
                while i < (self.ranks - 1) * units:
                    d = i // units
                    j = i - d * units
                    if d >= Int64(root):
                        d = d + 1
                    self.push(data, peers[Int32(d)] + slots, j, full, words, epoch)
                    i = i + stride
        else:
            while i < units:
                slot = mine + slots + i * (2 * UNIT)
                if i < full:
                    _poll_unit(slot, data + i * UNIT, epoch, deadline)
                else:
                    tail = Int32(Int64(words) - i * 4)
                    _poll_words(slot, data + i * UNIT, epoch, deadline, tail)
                i = i + stride
        cute.arch.sync_threads()
        if tid == 0:
            if _arrive(mine) == Uint32(grid):
                if rank == root:
                    for d in cutlass.range_constexpr(self.ranks):
                        if Int32(d) != root:
                            target = count - Uint64(1)
                            _wait_at_least(mine + (self.acks + 8 * d), target, deadline)
                else:
                    _release_u64(peers[root] + self.acks + Int64(rank) * 8, count)
                _publish(mine, count)

    @cute.jit
    def push(self, data: Int64, slots: Int64, j: Int64, full: Int64, words: Int32, epoch: Uint32):  # fmt: skip
        if j < full:
            _push_unit(data + j * UNIT, slots + j * (2 * UNIT), epoch)
        else:
            tail = Int32(Int64(words) - j * 4)
            _push_words(data + j * UNIT, slots + j * (2 * UNIT), epoch, tail)


@functools.cache
def _compiled_broadcast(ranks: int, multicast: bool, device_index: int):
    with torch.cuda.device(device_index):
        peers = make_fake_compact_tensor(cutlass.Int64, (ranks,), assumed_align=8)
        args = (Int64(0), peers, Int32(1), Int32(1), Int32(0), Int32(0), Int32(1))
        args += (Int64(0), Int64(1), make_fake_stream())
        return cute.compile(LLBroadcast(ranks, multicast), *args)


class LLBroadcastState:
    """A group's broadcast workspace, root and compiled call; see ``LLBroadcast``."""

    def __init__(
        self,
        group: dist.ProcessGroup,
        device: torch.device,
        *,
        root: int,
        cap_bytes: int,
        multicast: bool,
        timeout_ns: int,
    ) -> None:
        """Allocate, rendezvous, and compile the group's broadcast (collective).

        Every rank calls this before graph capture; the workspace starts zeroed.
        """
        self.ranks = group.size()
        self.rank = group.rank()
        self.root = root
        self.device = device
        self.cap_units = cap_bytes // UNIT
        self.cap_bytes = self.cap_units * UNIT
        self.timeout_ns = timeout_ns
        with torch.cuda.device(device):
            # Zeroed: call count 0, every ack 0, and every LL element unwritten.
            self.workspace = symm_mem.empty(
                (_broadcast_slots(self.ranks) + 2 * self.cap_units * 2 * UNIT,),
                dtype=torch.uint8,
                device=device,
            )
            self.workspace.zero_()
            self.handle = symm_mem.rendezvous(self.workspace, group=group)
            # Peer addresses live in the head: the state holds no other device memory.
            peers = self.workspace[
                _BROADCAST_PEERS : _BROADCAST_PEERS + 8 * self.ranks
            ].view(torch.int64)
            peers.copy_(torch.tensor(list(self.handle.buffer_ptrs), dtype=torch.int64))
            self.peers_view = from_dlpack(peers, assumed_align=8)
            self.multicast_ptr = int(self.handle.multicast_ptr or 0) if multicast else 0
            _compiled_broadcast(self.ranks, self.multicast_ptr != 0, device.index)
            torch.cuda.synchronize(device)
        # Every rank's workspace is set before any peer stores into it.
        dist.barrier(group=group)

    def serves(self, payload_bytes: int) -> bool:
        """Whether a payload of this size, whole 32-bit words, fits one call."""
        return 0 < payload_bytes <= self.cap_bytes and payload_bytes % 4 == 0

    def launch(self, data: torch.Tensor) -> None:
        """Run one call in place; the public entry validates the tensor first."""
        words = data.numel() * data.element_size() // 4
        units = -(-words // 4)
        targets = 1 if self.multicast_ptr else self.ranks - 1
        work = units * targets if self.rank == self.root else units
        grid = max(1, min(MAX_CTAS, -(-work // THREADS)))
        stream = cuda.CUstream(torch.cuda.current_stream(self.device).cuda_stream)
        _compiled_broadcast(self.ranks, self.multicast_ptr != 0, self.device.index)(
            Int64(data.data_ptr()),
            self.peers_view,
            Int32(words),
            Int32(self.cap_units),
            Int32(self.rank),
            Int32(self.root),
            Int32(grid),
            Int64(self.multicast_ptr),
            Int64(self.timeout_ns),
            stream,
        )
