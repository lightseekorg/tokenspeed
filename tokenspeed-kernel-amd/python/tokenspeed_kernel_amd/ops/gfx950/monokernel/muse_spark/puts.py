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

"""Muse Spark's mailbox puts: with no branch around the store up to 8 token
rows, the :class:`Mailbox` methods past 8 rows.

A masked put stores in a then-block. Up to 8 rows these functions put through
:func:`mailbox.put_branch_free` and its kin: the same pairs at the same
addresses, with no branch around the store. Past 8 rows they call the
:class:`Mailbox` methods: launches of 16 rows are slower with the branch-free
puts, launches of 8 rows faster.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, mx, schedule

# The most token rows at which the stages put with no branch around the store.
BRANCH_FREE_ROWS = gl.constexpr(8)


@gluon.jit
def put(mb, region: gl.constexpr, index, payload, mask=None):
    """:meth:`Mailbox.put`, branch-free up to 8 rows."""
    if schedule.rows(mb.plan) <= BRANCH_FREE_ROWS:
        mailbox.put_branch_free(mb, region, index, payload, mask)
    else:
        mb.put(region, index, payload, mask)


@gluon.jit
def put_peer(mb, region: gl.constexpr, peer, index, payload, mask=None):
    """:meth:`Mailbox.put_peer`, branch-free up to 8 rows."""
    if schedule.rows(mb.plan) <= BRANCH_FREE_ROWS:
        mailbox.put_peer_branch_free(mb, region, peer, index, payload, mask)
    else:
        mb.put_peer(region, peer, index, payload, mask)


@gluon.jit
def raise_flag(mb, region: gl.constexpr, index):
    """:meth:`Mailbox.raise_flag`, branch-free up to 8 rows."""
    if schedule.rows(mb.plan) <= BRANCH_FREE_ROWS:
        mailbox.raise_flag_branch_free(mb, region, index)
    else:
        mb.raise_flag(region, index)


@gluon.jit
def raise_flags(mb, region: gl.constexpr, indices, mask):
    """:meth:`Mailbox.raise_flags`, branch-free up to 8 rows."""
    if schedule.rows(mb.plan) <= BRANCH_FREE_ROWS:
        mailbox.raise_flags_branch_free(mb, region, indices, mask)
    else:
        mb.raise_flags(region, indices, mask)


@gluon.jit
def put_bf16(mb, region: gl.constexpr, pair0, values):
    """:func:`mx.put_bf16`, branch-free up to 8 rows."""
    if schedule.rows(mb.plan) <= BRANCH_FREE_ROWS:
        N: gl.constexpr = values.shape[0]
        # split needs a pair's two values in one thread.
        pairs: gl.constexpr = gl.BlockedLayout([2], [64], [gl.num_warps()], [0])
        values = gl.convert_layout(values.to(gl.bfloat16), pairs)
        word = mx.pack_bf16_pairs(gl.reshape(values, [N // 2, 2]))
        mailbox.put_branch_free(
            mb, region, pair0 + gl.arange(0, N // 2, word.type.layout), word
        )
    else:
        mx.put_bf16(mb, region, pair0, values)
