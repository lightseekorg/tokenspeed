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
"""The all-reduce at the end of a GLM-5.3 FFN launch, one hop.

Every CTA owns the same ``hidden / GRID`` columns on every rank. Wave ``p``
stores this rank's part of the columns into rank ``p``'s words (``mp``), and
takes rank ``p``'s part from this rank's. The CTA then sums the parts in rank
order in FP32, so every rank gets the same bits, rounds to BF16 and adds the
residual. A CTA waits only for its own columns' CTA of every other rank.

A rank's part of a tile starts on a cache line and fills whole lines: words
past the last row pad it, and no one reads them.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5 import (
    dims,
    ffn_input,
    words,
)

cdna4 = gl.amd.cdna4

GRID = gl.constexpr(dims.GRID)
LINE = gl.constexpr(8)  # words of a padded row: 32 columns


def regions(hidden: int, world: int) -> tuple[tuple[str, int], ...]:
    # [tile][source rank][row][tile / 4], a part in whole cache lines
    return (("mp", dims.GRID * world * _part_words(hidden // dims.GRID // 4)),)


@gluon.constexpr_function
def _part_words(row_words, rows=dims.MAX_ROWS):
    """Words of a rank's part of a tile: its rows, padded to 128 bytes."""
    return -(-int(rows) * int(row_words) // 16) * 16


@gluon.constexpr_function
def _layout(num_warps):
    """``[peer, row, word, 4]``: a wave a peer; a lane holds a word."""
    return gl.BlockedLayout(
        [1, 1, 1, 4], [1, 8, 8, 1], [num_warps, 1, 1, 1], [3, 2, 1, 0]
    )


@gluon.constexpr_function
def tile_layout(num_warps):
    """``[row, column]`` layout of the CTA's columns, padded to 32: every
    wave holds them, 4 a lane."""
    return gl.BlockedLayout([1, 4], [8, 8], [1, num_warps], [1, 0])


@gluon.constexpr_function
def word_layout(num_warps):
    """``[row, word]`` layout of the CTA's columns as words of four, padded to
    a line: every wave holds them, a word a lane, as :func:`push` stores them."""
    return gl.BlockedLayout([1, 1], [8, 8], [1, num_warps], [1, 0])


@gluon.jit
def _index(first, R: gl.constexpr, W: gl.constexpr, TW: gl.constexpr, PW: gl.constexpr, RP: gl.constexpr):  # fmt: skip
    """``(peer, word index, live)`` over ``[peer, row, word]``. The index is
    that of a rank's part of a tile, which starts at word ``first``."""
    NW: gl.constexpr = gl.num_warps()
    p = gl.arange(0, NW, gl.SliceLayout(1, gl.SliceLayout(2, PW)))[:, None, None]
    r = gl.arange(0, RP, gl.SliceLayout(0, gl.SliceLayout(2, PW)))[None, :, None]
    w = gl.arange(0, LINE, gl.SliceLayout(0, gl.SliceLayout(1, PW)))[None, None, :]
    at = gl.minimum(r, R - 1) * TW + gl.minimum(w, TW - 1)
    return p, at + first, (r < R) & (w < TW) & (p < W)


@gluon.jit
def push(peers, wbuf, MP, partial, RANK: gl.constexpr, R: gl.constexpr, W: gl.constexpr, H: gl.constexpr):  # fmt: skip
    """Store the CTA's columns ``partial`` (int64 ``[RP, 8]`` in
    :func:`word_layout`, four BF16 values each) into every rank's words.
    ``MP``: first word of this launch's copy of ``mp``."""
    NW: gl.constexpr = gl.num_warps()
    RP: gl.constexpr = ffn_input.padded_rows(R)
    TW: gl.constexpr = H // GRID // 4
    PW: gl.constexpr = gl.SliceLayout(3, _layout(NW))
    word = gl.convert_layout(partial, gl.SliceLayout(0, PW), assert_trivial=True)
    wide, _ = gl.broadcast(
        gl.expand_dims(word, 0), gl.zeros([NW, RP, LINE], gl.int64, PW)
    )
    first = (gl.program_id(0) * W + RANK) * _part_words(TW)
    p, at, live = _index(first, R, W, TW, PW, RP)
    ptrs = peers.translate_lanes(wbuf + MP + at + p * 0, p + at * 0)
    words.store(ptrs, wide, live, "sys")


@gluon.jit
def residual_rows(a, R: gl.constexpr, H: gl.constexpr):
    """The CTA's columns of ``a`` (BF16 ``[R, H]``) as FP32, in
    :func:`tile_layout`."""
    T: gl.constexpr = H // GRID
    TL: gl.constexpr = tile_layout(gl.num_warps())
    r = gl.arange(0, ffn_input.padded_rows(R), gl.SliceLayout(1, TL))[:, None]
    c = gl.arange(0, 4 * LINE, gl.SliceLayout(0, TL))[None, :]
    at = gl.minimum(r, R - 1) * H + gl.program_id(0) * T + gl.minimum(c, T - 1)
    return cdna4.buffer_load(a, at).to(gl.float32)


@gluon.jit
def residual_words(wbuf, A, R: gl.constexpr, H: gl.constexpr):
    """:func:`residual_rows` for rows that arrive as words
    (``ffn_input.row_regions``). This CTA stored its columns itself, so they
    are there."""
    TW: gl.constexpr = H // GRID // 4
    NW: gl.constexpr = gl.num_warps()
    WL: gl.constexpr = word_layout(gl.num_warps())
    r = gl.arange(0, ffn_input.padded_rows(R), gl.SliceLayout(1, WL))[:, None]
    w = gl.arange(0, LINE, gl.SliceLayout(0, WL))[None, :]
    word = gl.program_id(0) * TW + gl.minimum(w, TW - 1)
    at = A + ffn_input.row_place(gl.minimum(r, R - 1), word, H)
    rows = words.unpack4(cdna4.buffer_load(wbuf, at) ^ -1)
    return gl.convert_layout(rows, tile_layout(NW), assert_trivial=True)


@gluon.jit
def pull(mb, wbuf, MP, residual, out, R: gl.constexpr, W: gl.constexpr, H: gl.constexpr, STAGE: gl.constexpr):  # fmt: skip
    """Sum every rank's part of the CTA's columns, add ``residual``
    (:func:`residual_rows` or :func:`residual_words`) and store them to
    ``out``, BF16 ``[R, H]``."""
    NW: gl.constexpr = gl.num_warps()
    RP: gl.constexpr = ffn_input.padded_rows(R)
    T: gl.constexpr = H // GRID
    TW: gl.constexpr = T // 4
    PL: gl.constexpr = _layout(NW)
    PW: gl.constexpr = gl.SliceLayout(3, PL)
    TL: gl.constexpr = tile_layout(NW)
    r = gl.arange(0, RP, gl.SliceLayout(1, TL))[:, None]
    c = gl.arange(0, 4 * LINE, gl.SliceLayout(0, TL))[None, :]
    place = gl.minimum(r, R - 1) * H + gl.program_id(0) * T + gl.minimum(c, T - 1)
    p, at, live = _index(gl.program_id(0) * (W * _part_words(TW)), R, W, TW, PW, RP)
    index = MP + at + gl.minimum(p, W - 1) * _part_words(TW)
    spin = (gl.arange(0, 64 * NW, mailbox.lane_layout(NW)) // 64 < W).to(gl.int32)
    got = words.poll(mb, wbuf, (index,), spin, "sys")[0]
    mb.stamp(STAGE, trace.READY)
    words.clear(wbuf, index, live)
    smem = gl.allocate_shared_memory(
        gl.int64, [NW, RP, LINE], gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    )
    smem.store(got)
    AL: gl.constexpr = gl.BlockedLayout([NW, 1, 1], [1, 8, 8], [1, NW, 1], [0, 2, 1])
    v = smem.load(AL)
    s = gl.arange(0, NW, gl.SliceLayout(1, gl.SliceLayout(2, AL)))[:, None, None]
    total = words.unpack4(gl.sum(gl.where(s == 0, v, 0), axis=0))
    for k in gl.static_range(1, W):
        total += words.unpack4(gl.sum(gl.where(s == k, v, 0), axis=0))
    total = total.to(gl.bfloat16).to(gl.float32)
    total = gl.convert_layout(total, TL)
    total = (total + residual).to(gl.bfloat16)
    cdna4.buffer_store(total, out, place, mask=(r < R) & (c < T))


__all__ = [
    "pull",
    "push",
    "regions",
    "residual_rows",
    "residual_words",
    "tile_layout",
]
