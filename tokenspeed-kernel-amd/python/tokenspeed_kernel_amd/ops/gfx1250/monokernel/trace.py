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


"""Per-wave event timestamps inside a gfx1250 monokernel.

The interface of gfx950's ``trace.py``: each task of a stage stamps
``START``, ``READY``, ``COMPUTED`` and ``END``. The trace buffer is
``int64 [grid, EVENTS, num_warps]``, and 0 means "not reached".
Instrumentation compiles away when the kernel's trace buffer is the
constexpr ``None``.

Stamps read the realtime clock (``MSG_RTN_GET_REALTIME``, a constant-rate
clock shared by all CUs), so CTAs line up on one timeline. A stamp goes
straight to the trace buffer: gfx12 counts stores apart from loads, so the
store does not hold up the loads after it. gfx950 stages its stamps in LDS
instead, because its ``vmcnt`` counts both.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import gl, gluon

EVENTS = gl.constexpr(128)  # 4 points of up to 32 stages
# The points of a stage that each of its tasks stamps (Mailbox.stamp).
START = gl.constexpr(0)  # the task starts
READY = gl.constexpr(1)  # the task polled its inputs
COMPUTED = gl.constexpr(2)  # the task computed its result
END = gl.constexpr(3)  # the task published its outputs
TICK_NS = 10  # MSG_RTN_GET_REALTIME period


@gluon.constexpr_function
def disabled(buf):
    """Whether ``buf`` is the "no trace" ``None`` (plain or constexpr)."""
    return buf is None or (isinstance(buf, gl.constexpr) and buf.value is None)


@gluon.constexpr_function
def lane_layout(num_warps):
    """One-element-per-thread 1-D layout: thread ``i`` holds element ``i``."""
    return gl.BlockedLayout([1], [32], [num_warps], [0])


@gluon.jit
def now():
    """This wave's realtime clock value."""
    # asm: Gluon has no clock op.
    return gl.inline_asm(
        "s_sendmsg_rtn_b64 $0, sendmsg(MSG_RTN_GET_REALTIME)\ns_wait_kmcnt 0x0",
        "=s",
        [],
        gl.int64,
        is_pure=False,
    )


@gluon.jit
def allocate(buf):
    """The CTA's stamp table: ``buf`` itself, or None when ``buf`` is None."""
    if disabled(buf):
        table = gl.constexpr(None)
    else:
        table = buf
    return table


@gluon.jit
def stamp(table, event: gl.constexpr):
    """Record this wave's time of ``event`` in the trace buffer."""
    if not disabled(table):
        lanes: gl.constexpr = lane_layout(gl.num_warps())
        i = gl.arange(0, 32 * gl.num_warps(), lanes)
        slot = (gl.program_id(0) * EVENTS + event) * gl.num_warps() + i // 32
        t = gl.full(i.shape, 0, gl.int64, lanes) + now()
        gl.store(table + slot, t, mask=i % 32 == 0)


@gluon.jit
def flush(table, buf):
    """Nothing to copy: stamps are stored as they are taken (gfx950's
    interface)."""
    pass


__all__ = [
    "COMPUTED",
    "END",
    "EVENTS",
    "READY",
    "START",
    "TICK_NS",
    "allocate",
    "disabled",
    "flush",
    "lane_layout",
    "now",
    "stamp",
]
