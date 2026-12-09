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

"""Tagged-pair mailboxes on RDNA4: how monokernel CTAs hand values to each other.

The protocol is the gfx950 one (``gfx950/monokernel/mailbox.py``): each 32-bit
value is an aligned 8-byte pair ``(tag << 32) | payload``, written by one
64-bit store, and the consumer reloads it until the tag matches. The tag is
unique per launch, so a pair is its own ready flag and nothing clears the
buffer.

Memory rules on RDNA4: puts are relaxed device-scope atomic stores, and polls
are relaxed device-scope atomic loads, which bypass the non-coherent
per-WGP caches. Both are single-copy atomic 64-bit accesses. A poll checks
every pair of the CTA, sleeps between retries so the poll loads do not starve
the producers' stores, and traps after ``MAX_RETRIES`` retries so a
deadlock stops the process instead of hanging it.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import aggregate, gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel import schedule
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import LAYER_SLOTS as _SLOTS

LAYER_SLOTS = gl.constexpr(_SLOTS)
# Retries before a poll traps; a retry takes well over 0.1 us, so this is
# at least several seconds, far longer than a launch.
MAX_RETRIES = gl.constexpr(1 << 26)


@gluon.jit
def launch_tag(step_ptr, layer):
    """This launch's tag: ``step * LAYER_SLOTS + layer + 1`` (wraps at 2**32)."""
    return gl.load(step_ptr) * LAYER_SLOTS + layer + 1


@gluon.jit
def is_reader(plan: gl.constexpr):
    """Whether this CTA is a reader (:func:`.mx.read_tasks`).

    A plan's grid may be smaller than the launch. Its compute CTAs are then
    the launch's first ``grid`` CTAs, one per WGP (CTAs ``i`` and ``i + launch /
    2`` share a WGP; the second CTAs of those WGPs do nothing), and both CTAs
    of the remaining WGPs are readers."""
    return gl.program_id(0) % (gl.num_programs(0) // 2) >= schedule.grid(plan)


@gluon.jit
def reader(plan: gl.constexpr):
    """This reader CTA's index among the launch's readers."""
    half = gl.num_programs(0) // 2
    spare = half - schedule.grid(plan)
    return (
        gl.program_id(0) % half - schedule.grid(plan) + gl.program_id(0) // half * spare
    )


@gluon.jit
def put(scratch, offsets, payload, tag, mask=None, sem: gl.constexpr = "relaxed"):
    """Publish ``payload`` (32-bit values) at pair ``offsets`` of ``scratch``.

    ``sem="release"`` also publishes this thread's earlier global stores to a
    consumer that polls the pair with ``sem="acquire"``.
    """
    bits = payload.to(gl.int32, bitcast=True).to(gl.int64) & 0xFFFFFFFF
    pair = (tag.to(gl.int64) << 32) | bits
    gl.atomic_store(scratch + offsets, pair, mask=mask, sem=sem, scope="gpu")


@gluon.jit
def _stale(pairs, tag):
    return gl.sum(((pairs >> 32) != tag).to(gl.int32), 0)


@gluon.jit
def poll(scratch, offsets, tag, sem: gl.constexpr = "relaxed"):
    """Spin until every pair at ``offsets`` carries ``tag``; return the int32 payloads.

    ``offsets`` is 1-D, best one pair per thread (a wider layout costs LDS for a
    layout conversion); every thread of the CTA must call it. With
    ``sem="acquire"`` the loads after the poll see the producers' stores
    before their release ``put``: the spin uses relaxed loads and one acquire
    load follows, since an acquire load also invalidates the CTA's caches.
    """
    expected = tag.to(gl.int64) & 0xFFFFFFFF
    pairs = gl.atomic_load(scratch + offsets, sem="relaxed", scope="gpu")
    retries = 0
    while _stale(pairs, expected) > 0:
        gl.inline_asm("s_sleep 32")
        retries += 1
        if retries > MAX_RETRIES:
            gl.inline_asm("s_trap 2")
        pairs = gl.atomic_load(scratch + offsets, sem="relaxed", scope="gpu")
    if sem == "acquire":
        pairs = gl.atomic_load(scratch + offsets, sem="acquire", scope="gpu")
    return (pairs & 0xFFFFFFFF).to(gl.int32)


@gluon.constexpr_function
def lane_layout(num_warps):
    """One-element-per-thread 1-D layout of a wave32 CTA."""
    return gl.BlockedLayout([1], [32], [num_warps], [0])


@aggregate
class Mailbox:
    """A launch's mailbox buffer, tag and plan; regions are addressed by name
    with pair indices relative to the region's row 0."""

    scratch: gl.tensor
    tag: gl.tensor
    plan: gl.constexpr

    @gluon.constexpr_function
    def __init__(self, scratch, tag, plan):
        self.scratch = scratch
        self.tag = tag
        self.plan = gl.constexpr(plan)

    @gluon.jit
    def row_offset(self, row):
        """Pair offset of row ``row``'s copy of every region; rows past the
        launch's rows map to its last row (a put must mask them)."""
        return gl.minimum(row, schedule.rows(self.plan) - 1) * schedule.row_pairs(
            self.plan
        )

    @gluon.jit
    def row(self, row):
        """This mailbox as seen by row ``row``."""
        return Mailbox(
            self.scratch + row * schedule.row_pairs(self.plan), self.tag, self.plan
        )

    @gluon.jit
    def put(
        self,
        region: gl.constexpr,
        index,
        payload,
        mask=None,
        sem: gl.constexpr = "relaxed",
    ):
        put(
            self.scratch + schedule.region(self.plan, region),
            index,
            payload,
            self.tag,
            mask,
            sem,
        )

    @gluon.jit
    def poll(self, region: gl.constexpr, index, sem: gl.constexpr = "relaxed"):
        return poll(
            self.scratch + schedule.region(self.plan, region), index, self.tag, sem
        )


__all__ = [
    "LAYER_SLOTS",
    "Mailbox",
    "is_reader",
    "lane_layout",
    "launch_tag",
    "poll",
    "put",
    "reader",
]
