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
"""The input rows of a GLM-5.3 FFN launch.

An up task multiplies whole rows, so every CTA needs every row, normed and in
MXFP4. One CTA a row (:func:`row_stage`), the one that picks the row's
experts, reads the un-normed row, takes its RMS, quantizes the normed row and
publishes it as words (``xq``). The others load a quarter of the BF16 row's
bytes (:func:`receive`) and compute nothing. The router tasks read their slice
of the un-normed rows themselves (:func:`issue_columns`): they start before
the words can be there.

The arithmetic is the regular path's: ``x = bf16(a * rsqrt(mean(a^2) + eps) *
w)``, then MXFP4 blocks of 32 values with the "even" exponent rule. Only the
order of the FP32 sum of squares differs.

The rows load as pairs of BF16 values and split into parts of a power of two,
so no lane works on padding.

LDS layout: the rows' K in pieces of ``PIECE`` values, each uint8
``[RP, 16, 64]`` packed E2M1 (16 k-iterations of 128 values) and ``[RP, 16,
4]`` UE8M0 exponents. An up task splits K over ``SPLIT`` waves. In every ``2
SPLIT`` k-iterations, iteration ``2 s + i`` sits at place ``SPLIT i + s``: the
waves read adjacent places, and each runs the iteration pair ``(2 s, 2 s +
1)``, whose weight exponents share a word.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, mx, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5 import dims, wave_lds, words

cdna4 = gl.amd.cdna4

PIECE = gl.constexpr(2048)  # K values of an LDS piece
EPS = gl.constexpr(dims.RMS_EPS)
GRID = gl.constexpr(dims.GRID)

# A row's words in an LDS piece: codes and exponents. The strides of a piece's
# rows, padding included, in 32-bit elements.
CODE_WORDS = gl.constexpr(128)
EXPONENT_WORDS = gl.constexpr(8)
CODE_PAD = gl.constexpr(32)  # bytes behind a row's codes
EXPONENT_PAD = gl.constexpr(4)
CODE_STRIDE = gl.constexpr(2 * int(CODE_WORDS) + int(CODE_PAD) // 4)
EXPONENT_STRIDE = gl.constexpr(2 * int(EXPONENT_WORDS) + int(EXPONENT_PAD) // 4)

FLIPPED = gl.constexpr(0x7777777777777777)  # the code bits that travel flipped
MINUS_ZEROS = gl.constexpr(0x8888888888888888 - 2**64)  # sixteen codes of -0


@gluon.constexpr_function
def padded_rows(rows):
    """Rows that the LDS pieces and the MFMA tiles hold: 4, 8 or 16."""
    return max(4, triton.next_power_of_2(int(rows)))


@gluon.constexpr_function
def row_parts(rows):
    """``(first row, rows)`` of the parts: powers of two, at most 8."""
    parts = []
    first = 0
    while first < int(rows):
        count = min(8, 1 << ((int(rows) - first).bit_length() - 1))
        parts.append((first, count))
        first += count
    return tuple(parts)


@gluon.constexpr_function
def _layout(rows, num_warps, run):
    """``[rows, elements]``, ``run`` consecutive elements a lane."""
    return gl.BlockedLayout(
        [1, int(run)], [int(rows), 64 // int(rows)], [1, num_warps], [1, 0]
    )


@gluon.jit
def allocate(RP: gl.constexpr, H: gl.constexpr):
    """The LDS pieces of ``RP`` rows: ``(tiles, exponents)``, a tuple of
    each."""
    tiles = ()
    exponents = ()
    for _ in gl.static_range(H // PIECE):
        # Rows end in 32 bytes of padding: rows that start on one LDS bank
        # conflict in a multi-row MFMA tile.
        tiles += (
            gl.allocate_shared_memory(
                gl.uint8, [RP, 16, 64], mx._padded_rows([RP, 16, 64], 1024, CODE_PAD)
            ),
        )
        exponents += (
            gl.allocate_shared_memory(
                gl.uint8, [RP, 16, 4], mx._padded_rows([RP, 16, 4], 64, EXPONENT_PAD)
            ),
        )
    return tiles, exponents


@gluon.jit
def _issue_part(
    a,
    norm,
    first,
    FIRST: gl.constexpr,
    P: gl.constexpr,
    N: gl.constexpr,
    H: gl.constexpr,
):
    """Columns ``first .. first + N`` of rows ``FIRST .. FIRST + P``."""
    # 4 pairs a lane: the scaled downcast needs 8 consecutive values on one.
    L: gl.constexpr = _layout(P, gl.num_warps(), 4)
    r = FIRST + gl.arange(0, P, gl.SliceLayout(1, L))
    c = first // 2 + gl.arange(0, N // 2, gl.SliceLayout(0, L))
    x = cdna4.buffer_load(a, (r * (H // 2))[:, None] + c[None, :])
    return x, cdna4.buffer_load(norm, c)


@gluon.jit
def issue_columns(a, norm, first, N: gl.constexpr, R: gl.constexpr, H: gl.constexpr):
    """Issue the loads of columns ``first .. first + N`` of the rows and of
    the norm's weight: for each part of the rows, both as int32 pairs."""
    PARTS: gl.constexpr = row_parts(R)
    a_pairs = a.to(gl.pointer_type(gl.int32), bitcast=True)
    norm_pairs = norm.to(gl.pointer_type(gl.int32), bitcast=True)
    out = ()
    for part in gl.static_range(len(PARTS)):
        out += (
            _issue_part(
                a_pairs, norm_pairs, first, PARTS[part][0], PARTS[part][1], N, H
            ),
        )
    return out


@gluon.constexpr_function
def tile_words(hidden):
    """Words of a tile's rows in the region ``a``: whole cache lines."""
    return -(-dims.MAX_ROWS * int(hidden) // dims.GRID // 4 // 16) * 16


def row_regions(hidden: int) -> tuple[tuple[str, int], ...]:
    # [tile of hidden / GRID columns][row][tile / 4]
    return (("a", dims.GRID * int(tile_words(hidden))),)


@gluon.jit
def row_place(row, word, H: gl.constexpr):
    """Index in ``a`` of BF16 columns ``4 word .. 4 word + 3`` of ``row``."""
    TW: gl.constexpr = H // GRID // 4
    return word // TW * tile_words(H) + row * TW + word % TW


@gluon.jit
def issue_norm(norm, first, N: gl.constexpr, R: gl.constexpr):
    """Issue the norm's weight for :func:`poll_columns`."""
    PARTS: gl.constexpr = row_parts(R)
    norm_pairs = norm.to(gl.pointer_type(gl.int32), bitcast=True)
    out = ()
    for part in gl.static_range(len(PARTS)):
        out += (_norm_part(norm_pairs, first, PARTS[part][1], N, 2),)
    return out


@gluon.jit
def _norm_part(norm_pairs, first, P: gl.constexpr, N: gl.constexpr, RUN: gl.constexpr):  # fmt: skip
    L: gl.constexpr = _layout(P, gl.num_warps(), RUN)
    c = first // 2 + gl.arange(0, N // 2, gl.SliceLayout(0, L))
    return cdna4.buffer_load(norm_pairs, c)


@gluon.jit
def _word_part(A, first, FIRST: gl.constexpr, P: gl.constexpr, N: gl.constexpr, H: gl.constexpr, RUN: gl.constexpr):  # fmt: skip
    """Indices of the words of columns ``first .. first + N`` of rows ``FIRST
    .. FIRST + P``."""
    L: gl.constexpr = _layout(P, gl.num_warps(), RUN)
    r = FIRST + gl.arange(0, P, gl.SliceLayout(1, L))
    w = first // 4 + gl.arange(0, N // 4, gl.SliceLayout(0, L))
    return A + row_place(r[:, None], w[None, :], H)


@gluon.jit
def _pairs(word, RUN: gl.constexpr):
    """int64 words ``[P, N]``, ``RUN`` a lane (:func:`_layout`), as int32
    pairs ``[P, 2 N]`` on the same lanes."""
    P: gl.constexpr = word.shape[0]
    pairs = gl.join(word.to(gl.int32), (word >> 32).to(gl.int32))
    return gl.convert_layout(
        gl.reshape(pairs, [P, 2 * word.shape[1]]),
        _layout(P, gl.num_warps(), 2 * RUN),
        assert_trivial=True,
    )


@gluon.jit
def poll_columns(mb, wbuf, A, weights, first, N: gl.constexpr, R: gl.constexpr, H: gl.constexpr):  # fmt: skip
    """:func:`issue_columns` for rows that arrive as words (:func:`row_regions`,
    this launch's copy from word ``A`` on): waits for them. ``weights``: from
    :func:`issue_norm`. A lane holds one word a row, so that the poll loads
    whole cache lines."""
    PARTS: gl.constexpr = row_parts(R)
    index = ()
    for part in gl.static_range(len(PARTS)):
        index += (_word_part(A, first, PARTS[part][0], PARTS[part][1], N, H, 1),)
    got = words.poll(mb, wbuf, index, words.everyone(), "gpu")
    out = ()
    for part in gl.static_range(len(PARTS)):
        out += ((_pairs(got[part], 1), weights[part]),)
    return out


@gluon.jit
def _halves(pairs):
    """int32 pairs of BF16 values as two FP32 tensors: even, odd columns."""
    MASK: gl.constexpr = -65536
    return (
        (pairs << 16).to(gl.float32, bitcast=True),
        (pairs & MASK).to(gl.float32, bitcast=True),
    )


@gluon.jit
def weighted(piece):
    """A part's columns times the norm's weight alone, FP32."""
    x, w = piece
    even, odd = _halves(x)
    w_even, w_odd = _halves(w)
    return gl.reshape(
        gl.join(even * w_even[None, :], odd * w_odd[None, :]),
        [x.shape[0], 2 * x.shape[1]],
    )


@gluon.jit
def _normed(piece, scale):
    """A row's columns times ``scale`` and the norm's weight, FP32."""
    x, w = piece
    even, odd = _halves(x)
    w_even, w_odd = _halves(w)
    even = even * scale * w_even[None, :]
    odd = odd * scale * w_odd[None, :]
    return gl.reshape(gl.join(even, odd), [x.shape[0], 2 * x.shape[1]])


@gluon.jit
def _quantize(x):
    """MXFP4 of ``bf16(x)``: packed E2M1 bytes and the UE8M0 exponents of the
    blocks of 32 columns, by the regular quantizer's rule."""
    blocks = gl.reshape(x, [x.shape[0], x.shape[1] // 32, 32])
    # The largest rounded value is the largest value, rounded.
    top = gl.max(gl.abs(blocks), axis=2).to(gl.bfloat16)
    bits = top.to(gl.int16, bitcast=True).to(gl.int32)
    exponent = gl.minimum(gl.maximum(((bits + 0x20) >> 7) - 2, 0), 254).to(gl.uint8)
    return cdna4.scaled_downcast(x.to(gl.bfloat16), exponent, "e2m1", axis=1), exponent


@gluon.jit
def _places(x, V: gl.constexpr, SPLIT: gl.constexpr):
    """``[P, 16 V]`` as ``[P, 16, V]`` in the places of the module's LDS
    layout. No data moves."""
    P: gl.constexpr = x.shape[0]
    x = gl.reshape(x, [P, 8 // SPLIT, SPLIT, 2, V])
    return gl.reshape(gl.permute(x, (0, 1, 3, 2, 4)), [P, 16, V])


@gluon.constexpr_function
def row_words(hidden):
    """Words of a row in ``xq``: the codes of its LDS pieces, then their
    exponents, in whole cache lines."""
    used = int(hidden) // int(PIECE) * (int(CODE_WORDS) + int(EXPONENT_WORDS))
    return -(-used // 16) * 16


def regions(hidden: int) -> tuple[tuple[str, int], ...]:
    # [row]: [piece][code words], then [piece][exponent words]
    return (("xq", dims.MAX_ROWS * int(row_words(hidden))),)


@gluon.jit
def issue_row(a, norm, row, H: gl.constexpr):
    """Issue the loads of the whole ``row`` of ``a`` (BF16 ``[R, H]``) and of
    the norm's weight, for :func:`row_stage`."""
    a_pairs = a.to(gl.pointer_type(gl.int32), bitcast=True) + row * (H // 2)
    norm_pairs = norm.to(gl.pointer_type(gl.int32), bitcast=True)
    loaded = ()
    for c in gl.static_range(H // PIECE):
        loaded += (_issue_part(a_pairs, norm_pairs, c * PIECE, 0, 1, PIECE, H),)
    return loaded


@gluon.jit
def poll_row(mb, wbuf, A, norm, row, H: gl.constexpr):
    """:func:`issue_row` for a row that arrives as words, as in
    :func:`poll_columns`."""
    norm_pairs = norm.to(gl.pointer_type(gl.int32), bitcast=True)
    weights = ()
    index = ()
    for c in gl.static_range(H // PIECE):
        weights += (_norm_part(norm_pairs, c * PIECE, 1, PIECE, 4),)
        index += (_word_part(A + row * (H // GRID // 4), c * PIECE, 0, 1, PIECE, H, 2),)
    got = words.poll(mb, wbuf, index, words.everyone(), "gpu")
    out = ()
    for c in gl.static_range(H // PIECE):
        out += ((_pairs(got[c], 2), weights[c]),)
    return out


@gluon.jit
def row_stage(
    mb,
    loaded,
    row,
    wbuf,
    XQ,
    H: gl.constexpr,
    SPLIT: gl.constexpr,
    STAGE: gl.constexpr,
):
    """Row task ``row``: norm and quantize the row and publish it.

    Args:
        loaded: The row, from :func:`issue_row`.
        XQ: First word of this launch's copy of ``xq``.
        SPLIT: K-split waves of the up tasks that will read the row.

    Returns:
        The row's ``rsqrt(mean square + eps)``, an FP32 scalar.
    """
    mb.stamp(STAGE, trace.START)
    PIECES: gl.constexpr = H // PIECE
    even, odd = _halves(loaded[0][0])
    evens = even * even
    odds = odd * odd
    for c in gl.static_range(1, PIECES):
        even, odd = _halves(loaded[c][0])
        evens = gl.fma(even, even, evens)
        odds = gl.fma(odd, odd, odds)
    square = gl.sum(gl.sum(evens + odds, axis=1), axis=0)
    scale = gl.rsqrt(square / H + EPS)
    lds = allocate(1, H)
    for c in gl.static_range(PIECES):
        packed, exponent = _quantize(_normed(loaded[c], scale))
        lds[0][c].store(_places(packed, 64, SPLIT))
        lds[1][c].store(_places(exponent, 4, SPLIT))
    gl.barrier()  # read through wave_lds
    NW: gl.constexpr = gl.num_warps()
    lane = gl.arange(0, 64 * NW, mailbox.lane_layout(NW))
    codes = gl.zeros([64 * NW], gl.int64, lane.type.layout)
    exponents = codes
    for c in gl.static_range(PIECES):
        at = lane - c * CODE_WORDS
        codes |= wave_lds.load_i64(lds[0][c], at, (at >= 0) & (at < CODE_WORDS))
        at = lane - PIECES * CODE_WORDS - c * EXPONENT_WORDS
        exponents |= wave_lds.load_i64(lds[1][c], at, (at >= 0) & (at < EXPONENT_WORDS))
    # A payload must not be all ones (words.py). Exponents are at most 254.
    # Sixteen codes of -6 are all ones, so the codes travel with every bit but
    # the signs flipped. Then only sixteen of -0 would be: they become +0.
    codes = gl.where(codes == MINUS_ZEROS, 0, codes) ^ FLIPPED
    payload = gl.where(lane < PIECES * CODE_WORDS, codes, exponents)
    live = lane < PIECES * (CODE_WORDS + EXPONENT_WORDS)
    words.store(wbuf + XQ + row * row_words(H) + lane, payload, live, "gpu")
    mb.stamp(STAGE, trace.END)
    return scale


@gluon.jit
def receive(
    mb,
    wbuf,
    XQ,
    lds,
    R: gl.constexpr,
    H: gl.constexpr,
    EARLY: gl.constexpr,
):
    """Load every row's words into ``lds`` (:func:`allocate`), one row a wave
    at a time. No CTA leaves before all rows are in.

    ``EARLY``: the caller gets here before a row can be published. It polls the
    row's last word before it loads the row through the caches, because zeros
    that it loads would stay there for the CTAs that come later. A word that
    is late all the same is read again past the caches."""
    NW: gl.constexpr = gl.num_warps()
    PIECES: gl.constexpr = H // PIECE
    # Two words a lane. Every wave has a tensor of its own: its row's.
    L: gl.constexpr = gl.BlockedLayout([2], [64], [NW], [0])
    n = gl.arange(0, CODE_WORDS, L)
    lane = gl.arange(0, 64 * NW, mailbox.lane_layout(NW))
    gl.barrier()  # the rows can take LDS that a wave still reads
    for i in gl.static_range((R + NW - 1) // NW):
        row = wave_lds.wave_index() + NW * i
        if row < R:
            first = XQ + row * row_words(H)
            if EARLY:
                last = PIECES * (CODE_WORDS + EXPONENT_WORDS) - 1
                words.poll(
                    mb, wbuf, (first + last + lane * 0,), words.everyone(), "gpu"
                )
            index = ()
            for c in gl.static_range(PIECES):
                index += (first + c * CODE_WORDS + n,)
            # The exponents of all pieces; the last lanes repeat the last one.
            index += (
                first
                + PIECES * CODE_WORDS
                + gl.minimum(n, PIECES * EXPONENT_WORDS - 1),
            )
            got = ()
            late = gl.zeros([CODE_WORDS], gl.int32, L)
            for k in gl.static_range(PIECES + 1):
                raw = cdna4.buffer_load(wbuf, index[k])
                late |= (raw == 0).to(gl.int32)
                got += (raw ^ -1,)
            if wave_lds.any_lane(gl.max(gl.reshape(late, [64, 2]), axis=1)) != 0:
                got = words.poll(mb, wbuf, index, words.everyone(), "gpu")
            for c in gl.static_range(PIECES):
                _store_words(
                    lds[0][c], row * CODE_STRIDE + n * 2, got[c] ^ FLIPPED, n >= 0
                )
                at = n - c * EXPONENT_WORDS
                _store_words(
                    lds[1][c],
                    row * EXPONENT_STRIDE + at * 2,
                    got[PIECES],
                    (at >= 0) & (at < EXPONENT_WORDS),
                )
    gl.barrier()  # the waves stored through wave_lds


@gluon.jit
def _store_words(smem, at, word, live):
    """Store int64 ``word`` at the 32-bit elements ``at`` and ``at + 1``."""
    wave_lds.store_i32(smem, at, word.to(gl.int32), live)
    wave_lds.store_i32(smem, at + 1, (word >> 32).to(gl.int32), live)


__all__ = [
    "PIECE",
    "allocate",
    "issue_columns",
    "issue_norm",
    "issue_row",
    "padded_rows",
    "poll_columns",
    "poll_row",
    "receive",
    "regions",
    "row_parts",
    "row_place",
    "row_regions",
    "row_stage",
    "row_words",
    "tile_words",
    "weighted",
]
