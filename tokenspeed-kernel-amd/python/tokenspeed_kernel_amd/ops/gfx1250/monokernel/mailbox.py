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


"""Tagged-pair mailboxes on gfx1250: how monokernel CTAs hand values to each other.

The protocol is gfx950's (``ops/gfx950/monokernel/mailbox.py``). Each 32-bit
value that one CTA gives another is an aligned 8-byte pair
``(tag << 32) | payload``, written by one 64-bit store. The tag is unique per
launch (:func:`launch_tag`), so a pair is its own ready flag, and nothing
clears the buffer.

Memory rules on gfx1250:

* A put is a relaxed agent-scope atomic store. A poll re-loads at device
  scope (``.cg``, volatile), past the CU's caches, which could otherwise
  serve a stale line forever.
* The 64-bit store and load are single-copy atomic, so a pair never mixes an
  old payload with a new tag.
* A poll round is one trip to device-scope memory (about 0.5-0.7 us on
  MI455X), and while weights stream it competes with them: poll after the
  stage's own weight loads, not before.
* Each round reduces the CTA's stale pairs to one count, so all waves of a
  CTA leave a poll at the same round.

Fail-stop: a poll reads the realtime clock every ``Plan.poll_check`` rounds
and gives up after ``POLL_TIMEOUT_MANTISSA << Plan.poll_timeout_shift``
clock ticks. Without a fail word it then executes ``s_trap 2``, and the
process stops with a GPU exception. A mailbox made with a fail word
(``int32 [1]``, zeroed) instead adds one to the word per CTA that gave up and
goes on, with that poll's payloads undefined. Every poll checks the word at
its clock checks and gives up as soon as it is set, so a broken test or bench
ends its launch instead of hanging the GPU.

Bulk values go as untagged words under one flag (``store_words``,
``raise_flag``, ``poll_flags``, ``load_words``). Not ported yet: peer
regions (plans of ``world`` > 1), throttled polls (``pre_poll``) and
stuck-poll records.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import aggregate, gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel import schedule
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import LAYER_SLOTS as _SLOTS
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import POLL_TIMEOUT_MANTISSA
from tokenspeed_kernel_amd.ops.gfx1250.monokernel import trace

LAYER_SLOTS = gl.constexpr(_SLOTS)  # the device copy of plan.LAYER_SLOTS


@gluon.jit
def launch_tag(step_ptr, layer):
    """This launch's tag: ``step * LAYER_SLOTS + layer + 1`` (wraps at 2**32).

    ``step_ptr`` points at the device step counter that a step's metadata
    kernel advances, so graph replays advance it too.
    """
    return gl.load(step_ptr) * LAYER_SLOTS + layer + 1


@gluon.jit
def _put(ptrs, payload, tag, mask):
    bits = payload.to(gl.int32, bitcast=True).to(gl.int64) & 0xFFFFFFFF
    pair = (tag.to(gl.int64) << 32) | bits
    gl.atomic_store(ptrs, pair, mask=mask, sem="relaxed", scope="gpu")


@gluon.jit
def put(scratch, offsets, payload, tag, mask=None):
    """Publish ``payload`` (32-bit values) at pair ``offsets`` of ``scratch``.

    Args:
        scratch: ``int64`` pointer to the mailbox buffer.
        offsets: Pair indices, any distributed layout.
        payload: ``int32``/``uint32``/``float32`` values, layout of ``offsets``.
        tag: This launch's tag.
        mask: Optional lanes to publish.
    """
    _put(scratch + offsets, payload, tag, mask)


@gluon.jit
def _wait_stores():
    """Wait until this wave's global stores are acknowledged (gfx12 counts
    stores apart from loads: ``s_wait_storecnt``)."""
    gl.inline_asm_elementwise(
        asm="s_wait_storecnt 0x0",
        constraints="=v,0",
        args=[gl.arange(0, 32, gl.BlockedLayout([1], [32], [gl.num_warps()], [0]))],
        dtype=gl.int32,
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _trap():
    """The fail-stop of a stuck poll (``s_trap 2``)."""
    # asm: llvm.trap is noreturn, so the compiler would treat the code after
    # it as unreachable and reshape the caller around it.
    gl.inline_asm("s_trap 2\ns_mov_b32 $0, 0", "=s", [], gl.int32, is_pure=False)


@gluon.constexpr_function
def _no_buffer(buf):
    """Whether ``buf`` is the "no buffer" ``None`` (plain or constexpr)."""
    return buf is None or (isinstance(buf, gl.constexpr) and buf.value is None)


@gluon.constexpr_function
def _timeout_ticks(plan):
    return POLL_TIMEOUT_MANTISSA << plan.plan.poll_timeout_shift


@gluon.jit
def _cta_count(flags):
    """The CTA's number of set ``flags`` (any shape and layout)."""
    n = flags.to(gl.int32)
    for _ in gl.static_range(len(flags.shape)):
        n = gl.sum(n, 0)
    return n


@gluon.jit
def _cta_any(value):
    """Whether the per-wave scalar ``value`` is set in any wave of the CTA."""
    lanes: gl.constexpr = trace.lane_layout(gl.num_warps())
    v = gl.full([32 * gl.num_warps()], 0, gl.int32, lanes) + value.to(gl.int32)
    return gl.max(v, 0) != 0


@gluon.jit
def _stale(pairs, want):
    return ((pairs >> 32) & 0xFFFFFFFF) != want


@gluon.jit
def _poll(ptrs, tag, fail, plan: gl.constexpr):
    """Spin until every pair at ``ptrs`` carries ``tag``. Return the pairs."""
    # The pair's high dword holds the tag's 32 bits: compare zero-extended,
    # or a tag past bit 31 never matches.
    want = tag.to(gl.int64) & 0xFFFFFFFF
    pairs = gl.load(ptrs, cache_modifier=".cg", volatile=True)
    stale = _stale(pairs, want)
    late = _cta_count(stale)
    if late != 0:
        start = trace.now()
        tries = 0
        while late != 0:
            pairs = gl.load(
                ptrs, mask=stale, other=pairs, cache_modifier=".cg", volatile=True
            )
            stale = _stale(pairs, want)
            late = _cta_count(stale)
            tries += 1
            if (late != 0) & (tries >= schedule.poll_check(plan)):
                tries = 0
                # Per-wave clock and fail-word reads: decide for the whole CTA.
                expired = _cta_any(trace.now() - start > _timeout_ticks(plan))
                if _no_buffer(fail):
                    if expired:
                        _trap()
                        late = 0
                else:
                    if expired:
                        gl.atomic_add(fail, 1, sem="relaxed", scope="gpu")
                        late = 0
                    elif _cta_any(gl.load(fail, cache_modifier=".cg", volatile=True)):
                        late = 0
    return pairs


@gluon.jit
def poll(scratch, offsets, tag, plan: gl.constexpr, fail=None):
    """Spin until every pair at ``offsets`` carries ``tag``. Return the payloads.

    Every thread polls the pairs that it holds in ``offsets``'s layout; every
    thread of the CTA must call it.

    Args:
        scratch: ``int64`` pointer to the mailbox buffer.
        offsets: Pair indices, any distributed layout.
        tag: This launch's tag.
        plan: Compile-time plan key, including the poll bound.
        fail: Optional ``int32`` fail word (see the module docstring).

    Returns:
        ``int32`` payloads in ``offsets``'s layout.
    """
    return (_poll(scratch + offsets, tag, fail, plan) & 0xFFFFFFFF).to(gl.int32)


# ``plan`` below is a ``PlanKey`` (see gfx950's plan.py).
@aggregate
class Mailbox:
    """A launch's mailbox buffer, tag and plan, an optional stamp table
    (``trace.allocate``) and an optional fail word (see the module docstring).

    A caller addresses a region by name, with pair indices relative to the
    region's row 0. :meth:`row` gives the view of another row, so a stage
    written for one row serves any row through that view.
    """

    scratch: gl.tensor
    tag: gl.tensor
    plan: gl.constexpr
    trace: gl.tensor | gl.constexpr
    fail: gl.tensor | gl.constexpr

    @gluon.constexpr_function
    def __init__(self, scratch, tag, plan, trace_table, fail=None):
        self.scratch = scratch
        self.tag = tag
        self.plan = gl.constexpr(plan)
        self.trace = gl.constexpr(None) if trace.disabled(trace_table) else trace_table
        self.fail = gl.constexpr(None) if _no_buffer(fail) else fail

    @gluon.jit
    def row_offset(self, row):
        """Pair offset of row ``row``'s copy of every region (any tensor of
        rows). Rows past the launch's rows are padding: they map to its last
        row, which a poll may read. A put must mask them."""
        return gl.minimum(row, schedule.rows(self.plan) - 1) * schedule.row_pairs(
            self.plan
        )

    @gluon.jit
    def row(self, row):
        """This mailbox as seen by row ``row``: every region index addresses
        that row's copy of the region."""
        return Mailbox(
            self.scratch + row * schedule.row_pairs(self.plan),
            self.tag,
            self.plan,
            self.trace,
            self.fail,
        )

    @gluon.jit
    def stamp(self, stage: gl.constexpr, point: gl.constexpr):
        """Trace ``point`` of ``stage`` for this CTA (see ``trace.py``)."""
        trace.stamp(self.trace, schedule.stage_event(self.plan, stage, point))

    @gluon.jit
    def _base(self, region: gl.constexpr):
        gl.static_assert(
            not schedule.is_peer(self.plan, region),
            "peer regions are not ported to gfx1250",
        )
        return schedule.region(self.plan, region)

    @gluon.jit
    def put(self, region: gl.constexpr, index, payload, mask=None):
        """Publish ``payload`` at ``index`` of ``region``."""
        _put(self.scratch + self._base(region) + index, payload, self.tag, mask)

    @gluon.jit
    def _words(self, region: gl.constexpr):
        """``int32`` base pointer of ``region``'s 32-bit words (a region of
        ``n`` pairs holds ``2 n`` words)."""
        return (self.scratch + self._base(region)).to(
            gl.pointer_type(gl.int32), bitcast=True
        )

    @gluon.jit
    def store_words(self, region: gl.constexpr, index, values, mask=None):
        """Store 32-bit ``values`` at word ``index`` of ``region`` without
        tags, for a producer that writes many values and one flag
        (:meth:`raise_flag`) instead of a tagged pair each. The stores write
        through to memory, so a consumer on another XCD reads them past its
        L2 after it sees the flag (:meth:`load_words`). Row ``r``'s copy
        starts at word ``2 * row_offset(r)``."""
        gl.amd.cdna5.buffer_store(
            values.to(gl.int32, bitcast=True),
            self._words(region),
            index,
            mask=mask,
            cache=".wt",
        )

    @gluon.jit
    def raise_flag(self, region: gl.constexpr, index):
        """Publish the CTA's earlier :meth:`store_words` with the flag pair
        ``index`` of ``region``: every wave waits for its stores to land,
        the CTA meets at a barrier, then one thread puts the pair."""
        _wait_stores()
        gl.barrier()
        lanes = gl.arange(0, 32 * gl.num_warps(), trace.lane_layout(gl.num_warps()))
        _put(
            self.scratch + self._base(region) + index + lanes * 0,
            gl.full(lanes.shape, 1, gl.int32, lanes.type.layout),
            self.tag,
            lanes == 0,
        )

    @gluon.jit
    def release_flag(self, region: gl.constexpr, index):
        """Publish the CTA's earlier plain (cached) global stores with the
        flag pair ``index`` of ``region``: every wave waits for its stores,
        the CTA meets at a barrier, then one thread puts the pair with a
        device-scope release, which writes this XCD's dirty L2 lines back to
        memory first. A consumer polls the flag and reads the data past its
        caches. Partial-line stores then cost what cached stores cost, where
        write-through ones (:meth:`store_words`) write each line through."""
        _wait_stores()
        gl.barrier()
        lanes = gl.arange(0, 32 * gl.num_warps(), trace.lane_layout(gl.num_warps()))
        bits = gl.full(lanes.shape, 1, gl.int64, lanes.type.layout)
        pair = (self.tag.to(gl.int64) << 32) | bits
        gl.atomic_xchg(
            self.scratch + self._base(region) + index + lanes * 0,
            pair,
            mask=lanes == 0,
            sem="release",
            scope="gpu",
        )

    @gluon.jit
    def poll_flags(self, region: gl.constexpr, indices):
        """Wait for the flag pairs at ``indices`` of ``region`` (any layout),
        then meet at a barrier, so no :meth:`load_words` issues before every
        wave saw them."""
        _poll(self.scratch + self._base(region) + indices, self.tag, self.fail, self.plan)
        gl.barrier()

    @gluon.jit
    def load_words(self, region: gl.constexpr, index, mask=None):
        """Load the 32-bit words at ``index`` of ``region`` (int32) that a
        producer published with :meth:`raise_flag`, past the caches. Call it
        after :meth:`poll_flags`."""
        if mask is None:
            words = gl.amd.cdna5.buffer_load(self._words(region), index, cache=".cg")
        else:
            words = gl.amd.cdna5.buffer_load(
                self._words(region), index, mask=mask, other=0, cache=".cg"
            )
        return words

    @gluon.jit
    def poll(self, region: gl.constexpr, index):
        """Wait for the pairs at ``index`` of ``region``; return their
        ``int32`` payloads in ``index``'s layout."""
        pairs = _poll(
            self.scratch + self._base(region) + index, self.tag, self.fail, self.plan
        )
        return (pairs & 0xFFFFFFFF).to(gl.int32)


__all__ = ["LAYER_SLOTS", "Mailbox", "launch_tag", "poll", "put"]
