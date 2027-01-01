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
"""The attention launch's local hand-offs: 64-bit words between CTAs of a rank.

They follow the protocol of ``words.py`` (a stored word is never 0, launch
``count`` uses copy ``count & 1``) over one buffer of two copies. A copy holds
``MAX_ROWS`` rows, and a row holds every region of the plan
(``Plan.regions``, whose pairs are these 64-bit words), so a region's place
does not depend on the launch's rows. The launch zeroes its whole other copy
(:func:`clear_share`, a share a CTA): the launch before may have had more rows.

A word carries four BF16 values, eight E4M3 codes or two FP32 values, the
first in the low bits.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import aggregate, gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel import schedule
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5 import dims, words

MAX_ROWS = gl.constexpr(dims.MAX_ROWS)


def buffer_words(plan) -> int:
    """int64 words of the local buffer of ``plan`` (the same for every row
    count of one tensor-parallel size)."""
    return 2 * dims.MAX_ROWS * plan.row_pairs


@aggregate
class Local:
    """A launch's view of the local buffer."""

    base: gl.tensor  # int64* the buffer
    copy: gl.tensor  # int32: this launch's copy, 0 or 1

    @gluon.jit
    def at(self, plan: gl.constexpr, region: gl.constexpr, row, index):
        """Word indices of ``index`` in ``region`` of rows ``row`` (tensors
        that broadcast together)."""
        ROW: gl.constexpr = schedule.row_pairs(plan)
        first = self.copy * (MAX_ROWS * ROW) + schedule.region(plan, region)
        return first + (row * ROW + index)

    @gluon.jit
    def store(self, at, payload, mask):
        words.store(self.base + at, payload, mask, "gpu")

    @gluon.jit
    def poll(self, mb, indices, spin):
        """The payloads at the word indices ``indices`` (a tuple, from
        :meth:`at`), once all of them are in."""
        return words.poll(mb, self.base, indices, spin, "gpu")


@gluon.jit
def clear_share(local, plan: gl.constexpr):
    """Zero this CTA's share of the launch's other copy."""
    NW: gl.constexpr = gl.num_warps()
    WORDS: gl.constexpr = MAX_ROWS * schedule.row_pairs(plan)
    BLOCK: gl.constexpr = 2 * 64 * NW
    SHARE: gl.constexpr = (WORDS + schedule.grid(plan) * BLOCK - 1) // (
        schedule.grid(plan) * BLOCK
    )
    i = gl.arange(0, BLOCK, gl.BlockedLayout([2], [64], [NW], [0]))
    first = gl.program_id(0) * (SHARE * BLOCK)
    for k in gl.static_range(SHARE):
        o = first + k * BLOCK + i
        words.clear(local.base, (1 - local.copy) * WORDS + o, o < WORDS)


# --- Payloads ----------------------------------------------------------------


@gluon.jit
def _low16(x):
    return x.to(gl.int16, bitcast=True).to(gl.int32) & 0xFFFF


@gluon.jit
def _word(lo, hi):
    return (lo.to(gl.int64) & 0xFFFFFFFF) | (hi.to(gl.int64) << 32)


@gluon.constexpr_function
def _bits(size):
    return size.bit_length() - 1


@gluon.constexpr_function
def wave_copy(m, n, run, lead=0):
    """``[m, n]`` that every wave holds whole: ``run`` consecutive columns in
    a lane's registers, then the columns and the rows over the lanes. A store
    of such a tensor stores once. ``lead`` dimensions of one element come
    first."""
    columns = [[0, 1 << i] for i in range(_bits(n))]
    rows = [[1 << i, 0] for i in range(_bits(m))]
    rest = columns[_bits(run) :] + rows
    ones = [0] * lead
    return gl.DistributedLinearLayout(
        reg_bases=[ones + b for b in columns[: _bits(run)] + rest[6:]],
        lane_bases=[ones + b for b in rest[:6] + [[0, 0]] * (6 - len(rest[:6]))],
        warp_bases=[ones + [0, 0]] * _bits(dims.NUM_WARPS),
        block_bases=[],
        shape=[1] * lead + [m, n],
    )


@gluon.jit
def columns4(v):
    """``v [M, N]`` as four tensors ``[M, N / 4]``, column ``4 i + c`` in the
    ``c``-th. A lane must hold runs of four columns."""
    M: gl.constexpr = v.shape[0]
    N: gl.constexpr = v.shape[1]
    even, odd = gl.split(gl.reshape(v, [M, N // 4, 2, 2]))
    v0, v2 = gl.split(even)
    v1, v3 = gl.split(odd)
    return v0, v1, v2, v3


@gluon.jit
def word_bf16(v):
    """Four FP32 or BF16 tensors as BF16, a value of each a word."""
    lo = _low16(v[0].to(gl.bfloat16)) | (_low16(v[1].to(gl.bfloat16)) << 16)
    hi = _low16(v[2].to(gl.bfloat16)) | (_low16(v[3].to(gl.bfloat16)) << 16)
    return _word(lo, hi)


@gluon.jit
def _low8(x):
    return x.to(gl.int8, bitcast=True).to(gl.int32) & 0xFF


@gluon.jit
def word_e4m3(v):
    """E4M3 ``v [M, N]`` as words ``[M, N / 8]``. A lane must hold runs of
    eight columns."""
    M: gl.constexpr = v.shape[0]
    N: gl.constexpr = v.shape[1]
    even, odd = gl.split(gl.reshape(v, [M, N // 8, 2, 2, 2]))
    e0, e1 = gl.split(even)  # columns 0, 4 and 2, 6
    o0, o1 = gl.split(odd)  # columns 1, 5 and 3, 7
    v0, v4 = gl.split(e0)
    v2, v6 = gl.split(e1)
    v1, v5 = gl.split(o0)
    v3, v7 = gl.split(o1)
    lo = _low8(v0) | (_low8(v1) << 8) | (_low8(v2) << 16) | (_low8(v3) << 24)
    hi = _low8(v4) | (_low8(v5) << 8) | (_low8(v6) << 16) | (_low8(v7) << 24)
    return _word(lo, hi)


@gluon.jit
def pack_f32(a, b):
    """Two FP32 values a word."""
    return _word(a.to(gl.int32, bitcast=True), b.to(gl.int32, bitcast=True))


@gluon.jit
def unpack_f32(w):
    """The two FP32 values of each word."""
    return (
        w.to(gl.int32).to(gl.float32, bitcast=True),
        (w >> 32).to(gl.int32).to(gl.float32, bitcast=True),
    )


@gluon.jit
def unpack_bf16(w):
    """The four BF16 values of each word, as FP32 tensors."""
    lo = w.to(gl.int32)
    hi = (w >> 32).to(gl.int32)
    return (
        (lo << 16).to(gl.float32, bitcast=True),
        (lo & -65536).to(gl.float32, bitcast=True),
        (hi << 16).to(gl.float32, bitcast=True),
        (hi & -65536).to(gl.float32, bitcast=True),
    )


@gluon.constexpr_function
def _joined_shape(shape, width):
    return list(shape[:-1]) + [shape[-1] * width]


@gluon.jit
def join4(v):
    """Four tensors ``[..., N]`` as ``[..., 4 N]``: element ``4 i + c`` is
    ``v[c][..., i]``."""
    out = gl.join(gl.join(v[0], v[2]), gl.join(v[1], v[3]))
    return gl.reshape(out, _joined_shape(v[0].shape, 4))


@gluon.jit
def unpack_e4m3(w):
    """Words ``[..., N]`` as E4M3 codes ``[..., 8 N]``."""
    b = ()
    for c in gl.static_range(8):
        b += ((w >> (8 * c)).to(gl.int8).to(gl.float8e4nv, bitcast=True),)
    even = gl.join(gl.join(b[0], b[4]), gl.join(b[2], b[6]))
    odd = gl.join(gl.join(b[1], b[5]), gl.join(b[3], b[7]))
    return gl.reshape(gl.join(even, odd), _joined_shape(w.shape, 8))


__all__ = [
    "Local",
    "buffer_words",
    "clear_share",
    "join4",
    "columns4",
    "pack_f32",
    "unpack_bf16",
    "unpack_e4m3",
    "unpack_f32",
    "wave_copy",
    "word_bf16",
    "word_e4m3",
]
