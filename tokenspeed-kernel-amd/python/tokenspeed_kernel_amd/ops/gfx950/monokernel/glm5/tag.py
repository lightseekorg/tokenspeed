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
"""The launch counter that gives a GLM-5.3 launch its tag and its peer copy.

Every CTA counts the launches of one launch state in a word of its own
(``counts``, int32 ``[grid]``, zero when made): it reads the count when it
starts and stores the next one before it ends. Every launch on a state runs
the whole grid, so all counts of a rank agree, and every rank runs the same
launches, so the ranks' counts agree too. No host value, layer slot or step
enters the tag.

* tag: ``count + 1``, never 0 (a pair that was never written).
* copy: ``count & 1``. Peer regions (and the words of ``words.py``) hold two
  copies. A rank can start launch ``n + 1`` while a slower rank still reads
  launch ``n``, but not launch ``n + 2``, because finishing ``n + 1`` needs
  every rank's part of it. So the two launches that can overlap take different
  copies, whatever the number of launches in a step.

The count wraps from ``COUNTS - 1`` to 0. ``COUNTS`` is even, so the copies
alternate through the wrap as well.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._extern import load_i32_agent, wave_uniform_i32
from tokenspeed_kernel_amd._triton import gl, gluon

COUNTS = 2**32 - 2  # launches before a tag comes back
_LAST = gl.constexpr(COUNTS - 1)


@gluon.jit
def load_count(counts):
    """This launch's count (uint32), the same on every wave. The first use
    waits for the load and for those before it, so issue the launch's first
    weights ahead of that use. Launch with
    ``_extern.extern_compile_options``."""
    # Not a volatile load (".cv"), for which the compiler waits on the spot,
    # nor gl.atomic_load, which adds a CTA barrier.
    base = counts.to(gl.int64, bitcast=True)
    return load_i32_agent(base, gl.program_id(0) * 4).to(gl.uint32)


@gluon.jit
def tag_of(count):
    """The tag of launch ``count``."""
    return count + 1


@gluon.jit
def copy_of(count):
    """The peer copy (0 or 1) that launch ``count`` writes and reads, in an
    SGPR: so the places of the words need no vector arithmetic."""
    return wave_uniform_i32((count & 1).to(gl.int32))


@gluon.jit
def next_of(count):
    """The count (uint32) after ``count``."""
    return gl.where(count >= _LAST, 0, count + 1).to(gl.uint32)


@gluon.jit
def store_next(counts, count):
    """Count this launch. Call it once per launch, on every CTA, after every
    wave has used ``count``: the barrier keeps a slow wave's load from
    reading the next launch's count."""
    gl.barrier()
    following = next_of(count).to(gl.int32)
    gl.store(counts + gl.program_id(0), following, cache_modifier=".wt")


__all__ = ["COUNTS", "copy_of", "load_count", "next_of", "store_next", "tag_of"]
