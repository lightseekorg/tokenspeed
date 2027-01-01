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
"""The index half of an indexer layer's front launch: the index query with its
scales and head weights, and the write of the new index keys.

* ikw, ``6 x 5`` tasks: 32 columns of ``wk | weights_proj`` (BF16, 128 key
  columns and 32 head weights) over a sixth of the hidden width. As in qa, the
  input is the un-normed residual times the input norm's weight.
* ik, a task a row: sums ikw's slices, applies the input's reciprocal RMS, and
  stores the head weights and the index key: LayerNorm, RoPE of its first 64
  channels, E4M3 codes with one FP32 scale.
* iqb, ``4 x 32`` tasks: ``attn_proj.qb_stage`` with the indexer's ``wq_b``: a
  K slice of 512 q latents times 128 columns, a head's index query.
* iq, 16 tasks: two heads' index queries of every row: sums iqb's slices,
  turns the first 64 channels, and stores E4M3 codes with one FP32 scale a head.

In a launch that also selects (``index_select.py``), ik and iq send what they
store as words as well.

The roundings are the regular path's, but for the partial sums between CTAs,
which are BF16 except for the head weights, and the products' inputs, which
carry no reciprocal RMS.
"""

from __future__ import annotations

from typing import Any, NamedTuple

from tokenspeed_kernel_amd import _extern
from tokenspeed_kernel_amd._triton import aggregate, gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.monokernel import schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5 import (
    attn_proj,
    attn_words,
    dims,
    words,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5.index_plane import (
    HEADS,
    KEY_DIM,
    PAGE,
    PAGE_BYTES,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage

cdna4 = gl.amd.cdna4

LINE = gl.constexpr(16)  # words of a cache line
COLUMNS = gl.constexpr(int(HEADS) * int(KEY_DIM))  # of all heads' queries
# BF16 and E4M3 words of a head's query and of a key.
HEAD_WORDS = gl.constexpr(int(KEY_DIM) // 4)
CODE_WORDS = gl.constexpr(int(KEY_DIM) // 8)
# The words of "ikey": the key's codes, the head weights in pairs, the scale.
KEY_WEIGHTS = gl.constexpr(int(CODE_WORDS))
KEY_SCALE = gl.constexpr(int(KEY_WEIGHTS) + int(HEADS) // 2)
TURNED_WORDS = gl.constexpr(64 // 4)  # the words of the channels that turn
PAGE_WORDS = gl.constexpr(int(PAGE_BYTES) // 4)  # int32

IKW_SPAN = gl.constexpr(32)
IKP_WORDS = gl.constexpr(int(HEAD_WORDS) + int(HEADS) // 2)
IKW_TILES = gl.constexpr((int(KEY_DIM) + int(HEADS)) // int(IKW_SPAN))
IKW_SLICES = gl.constexpr(6)
IKW_WAVES = gl.constexpr(4)  # waves that split a task's K
IQB_SPAN = gl.constexpr(128)  # columns of an iqb task
IQB_TASKS = int(attn_proj.QB_SLICES) * int(COLUMNS) // int(IQB_SPAN)
IQ_HEADS = gl.constexpr(2)  # heads of an iq task
IQ_TASKS = int(HEADS) // int(IQ_HEADS)

FP8_MAX = gl.constexpr(448.0)


def regions() -> tuple[tuple[str, int], ...]:
    """Words of a row, each region on whole cache lines."""
    line, heads = int(LINE), int(HEADS)
    scale_lines = -(-IQ_TASKS // dims.MAX_ROWS)
    return (
        # [slice][48]: 128 key columns in BF16, then 32 head weights in FP32
        ("ikp", int(IKW_SLICES) * int(IKP_WORDS)),
        # [slice][head][32], BF16
        ("iqp", int(attn_proj.QB_SLICES) * heads * int(HEAD_WORDS)),
        # For the score tasks. Every line has one writer: a line that several
        # CTAs write is fetched again after each of them, by all its readers.
        ("ikey", int(KEY_SCALE) + line),  # the index key and its head weights
        ("iqry", heads * int(CODE_WORDS)),  # [head][16] the index query's codes
        # The queries' scales, [task][row] and not by rows: scale_at().
        ("iqsc", scale_lines * line),
    )


def stages(rows: int, base: dict[str, int]) -> tuple[Stage, ...]:
    return (
        Stage("ikw", int(IKW_SLICES) * int(IKW_TILES), base["ikw"], writes=("ikp",)),
        Stage("ik", rows, base["ik"], reads=("ikp", "rx"), writes=("ikey",)),
        Stage("iqb", IQB_TASKS, base["iqb"], reads=("lat",), writes=("iqp",)),
        Stage("iq", IQ_TASKS, base["iq"], reads=("iqp", "fq"), writes=("iqry", "iqsc")),
    )


@aggregate
class IndexOps:
    """Operands of the index stages (global memory)."""

    w_iq: gl.tensor  # E4M3 [4096, 2048] the indexer's wq_b
    s_iq: gl.tensor  # FP32 [32, 16]
    w_ik: gl.tensor  # BF16 [160, hidden] wk | weights_proj
    ln_w: gl.tensor  # FP32 [128] the key norm's weight
    ln_b: gl.tensor  # FP32 [128] and bias
    plane: gl.tensor  # uint8 [pages, 64 * 132] the layer's index plane
    slots: gl.tensor  # int64 [R] the rows' slots of the plane
    positions: gl.tensor  # int64 [R] the rows' token positions
    cos_sin: gl.tensor  # FP32 [turns, 64] the indexer's rotary table
    q: gl.tensor  # E4M3 [R, 32, 128] the index queries
    q_scales: gl.tensor  # FP32 [R, 32]
    weights: gl.tensor  # BF16 [R, 32] the head weights
    plane_slots: gl.tensor  # int32: the plane's slots
    turns: gl.tensor  # int32: the rotary table's positions
    key_eps: gl.constexpr  # the key norm's epsilon


class IndexTensors(NamedTuple):
    """The tensors of :class:`IndexOps` as a kernel's argument."""

    w_iq: Any
    s_iq: Any
    w_ik: Any
    ln_w: Any
    ln_b: Any
    plane: Any
    slots: Any
    positions: Any
    cos_sin: Any
    q: Any
    q_scales: Any
    weights: Any


# See ``attn_proj.ProjTensors``.
IndexTensors.__triton_do_not_specialize__ = ("slots", "positions")


# --- The key and the head weights --------------------------------------------


@gluon.jit
def ikw_weights(task, active, ops, P: gl.constexpr):
    """The 32 columns of task ``task`` over its K slice, in steps of 32 a
    wave. A CTA that is not ``active`` reads no memory."""
    H: gl.constexpr = schedule.dims(P).hidden
    K: gl.constexpr = H // IKW_SLICES
    EACH: gl.constexpr = K // IKW_WAVES
    mfma: gl.constexpr = attn_proj.bf16_mfma(gl.num_warps(), IKW_WAVES)
    dot_b: gl.constexpr = gl.DotOperandLayout(1, mfma, 8)
    s = gl.arange(0, IKW_WAVES, gl.SliceLayout(1, gl.SliceLayout(2, dot_b)))
    k = gl.arange(0, 32, gl.SliceLayout(0, gl.SliceLayout(2, dot_b)))
    n = gl.arange(0, IKW_SPAN, gl.SliceLayout(0, gl.SliceLayout(1, dot_b)))
    offs = (n * H)[None, None, :] + (s * EACH)[:, None, None] + k[None, :, None]
    offs = gl.max_contiguous(gl.multiple_of(offs, [1, 8, 1]), [1, 8, 1])
    w0 = ops.w_ik + task % IKW_TILES * (IKW_SPAN * H) + task // IKW_TILES * K
    ws = ()
    for i in gl.static_range(EACH // 32):
        ws += (
            cdna4.buffer_load(
                w0 + i * 32, offs, mask=((n >= 0) & active)[None, None, :],
                cache=".cg",
            ),
        )  # fmt: skip
    return ws


@gluon.jit
def ikw_rows(task, active, ops, P: gl.constexpr):
    """The task's input words and norm weight words ``[waves, rows, words]``.
    ``ops`` are the attention's operands. A CTA that is not ``active`` reads
    no memory."""
    R: gl.constexpr = schedule.rows(P)
    RP: gl.constexpr = triton.next_power_of_2(R)
    H: gl.constexpr = schedule.dims(P).hidden
    K: gl.constexpr = H // IKW_SLICES
    WORDS: gl.constexpr = K // IKW_WAVES // 4
    lay: gl.constexpr = gl.BlockedLayout(
        [1, 1, 2], [1, 2, 32], [IKW_WAVES, gl.num_warps() // IKW_WAVES, 1], [2, 1, 0]
    )
    s = gl.arange(0, IKW_WAVES, gl.SliceLayout(1, gl.SliceLayout(2, lay)))
    r = gl.arange(0, RP, gl.SliceLayout(0, gl.SliceLayout(2, lay)))[None, :, None]
    c = gl.arange(0, WORDS, gl.SliceLayout(0, gl.SliceLayout(1, lay)))
    k0 = task // IKW_TILES * K
    cols = (s * WORDS)[:, None, None] + c[None, None, :]
    x = cdna4.buffer_load(
        attn_proj.as_words(ops.x + k0), r * (H // 4) + cols, mask=(r < R) & active
    )
    n = cdna4.buffer_load(
        attn_proj.as_words(ops.w_in + k0), cols, mask=(cols >= 0) & active
    )
    return x, n


@gluon.jit
def ikw_stage(mb, local, task, rows, ws, STAGE: gl.constexpr):
    """Columns ``32 (task % 5) ..`` of the key and head weight projection over
    K slice ``task / 5``."""
    mb.stamp(STAGE, trace.START)
    P: gl.constexpr = mb.plan
    R: gl.constexpr = schedule.rows(P)
    RP: gl.constexpr = triton.next_power_of_2(R)
    EACH: gl.constexpr = schedule.dims(P).hidden // IKW_SLICES // IKW_WAVES
    x = attn_words.unpack_bf16(rows[0])
    n = attn_words.unpack_bf16(rows[1])
    v = ()
    for j in gl.static_range(4):
        v += ((x[j] * n[j]).to(gl.bfloat16),)
    buf = attn_proj.bf16_buffer(IKW_WAVES, EACH)
    buf.slice(0, RP, dim=1).store(attn_words.join4(v))
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    acc = attn_proj.bf16_product(buf, ws, IKW_SPAN, IKW_WAVES)
    mb.stamp(STAGE, trace.COMPUTED)
    v = attn_words.columns4(attn_proj.sum_slices(acc, RP))
    m = gl.arange(0, RP, gl.SliceLayout(1, v[0].type.layout))[:, None]
    o = gl.arange(0, IKW_SPAN // 4, gl.SliceLayout(0, v[0].type.layout))[None, :]
    first = task // IKW_TILES * IKP_WORDS + task % IKW_TILES * (IKW_SPAN // 4) + o
    # The last tile, the head weights: its first and its last eight words.
    heads = task % IKW_TILES == IKW_TILES - 1
    w = gl.where(heads, attn_words.pack_f32(v[0], v[1]), attn_words.word_bf16(v))
    local.store(local.at(P, "ikp", m, first), w, m < R)
    w = attn_words.pack_f32(v[2], v[3])
    local.store(local.at(P, "ikp", m, first + IKW_SPAN // 4), w, (m < R) & heads)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _pair_bf16(a, b):
    """Two FP32 tensors as BF16 in int32 words, the first in the low bits."""
    lo = a.to(gl.bfloat16).to(gl.int16, bitcast=True).to(gl.int32) & 0xFFFF
    hi = b.to(gl.bfloat16).to(gl.int16, bitcast=True).to(gl.int32)
    return lo | (hi << 16)


@gluon.jit
def _pack4(codes):
    """Four E4M3 tensors as int32 words, the first in the low bits."""
    word = gl.zeros(codes[0].shape, gl.int32, codes[0].type.layout)
    for j in gl.static_range(4):
        byte = codes[j].to(gl.int8, bitcast=True).to(gl.int32) & 0xFF
        word = word | (byte << (8 * j))
    return word


@gluon.jit
def _pairs(w):
    """int32 ``w [M, N]``, a lane each, as int64 ``[M, N / 2]``."""
    M: gl.constexpr = w.shape[0]
    N: gl.constexpr = w.shape[1]
    wide: gl.constexpr = gl.BlockedLayout([1, 2], [4, 16], [gl.num_warps(), 1], [1, 0])
    w = gl.reshape(gl.convert_layout(w, wide), [M, N // 2, 2])
    lo, hi = gl.split(w)
    return (lo.to(gl.int64) & 0xFFFFFFFF) | (hi.to(gl.int64) << 32)


@gluon.jit
def scale_at(local, plan: gl.constexpr, task, row):
    """The word of row ``row``'s scales of iq task ``task``: a line a task,
    whatever the rows."""
    MOST: gl.constexpr = dims.MAX_ROWS
    return local.at(plan, "iqsc", task % MOST, task // MOST * LINE + row)


@gluon.jit
def _turned(v, cos, sin, c):
    """The BF16 channels ``4 c + j`` (``v[j]``), those below 64 turned, in
    FP32 with BF16 precision: the regular path rounds before and after."""
    p0, p1 = attn_proj.rotate(v[0], v[1], cos[0], sin[0])
    p2, p3 = attn_proj.rotate(v[2], v[3], cos[1], sin[1])
    p = (p0, p1, p2, p3)
    out = ()
    for j in gl.static_range(4):
        z = gl.where(c < TURNED_WORDS, p[j].to(gl.bfloat16), v[j])
        out += (z.to(gl.float32),)
    return out


@gluon.jit
def _turn_words(ops, row, c):
    """The cosines and sines of the channel pairs in words ``c`` of token rows
    ``row``, two of each a word."""
    table = attn_proj.as_words(ops.cos_sin) + attn_proj.turn_of(ops, row) * (
        2 * TURNED_WORDS
    )
    pair = gl.minimum(c, TURNED_WORDS - 1)
    cos = attn_words.unpack_f32(gl.load(table + pair))
    sin = attn_words.unpack_f32(gl.load(table + TURNED_WORDS + pair))
    return cos, sin


@gluon.jit
def _largest(v):
    """Each lane's largest magnitude, as FP32 bits: they order as integers."""
    a = gl.maximum(
        gl.maximum(gl.abs(v[0]), gl.abs(v[1])), gl.maximum(gl.abs(v[2]), gl.abs(v[3]))
    )
    return a.to(gl.int32, bitcast=True)


@gluon.jit
def ik_stage(mb, local, row, ops, STAGE: gl.constexpr):
    """Row ``row``'s head weights, and its key into the index plane."""
    mb.stamp(STAGE, trace.START)
    P: gl.constexpr = mb.plan
    NW: gl.constexpr = gl.num_warps()
    lay: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [1, NW], [1, 0])
    one = gl.arange(0, 1, gl.SliceLayout(1, lay))[:, None]
    c = gl.arange(0, 64, gl.SliceLayout(0, lay))[None, :]
    is_key = c < HEAD_WORDS
    k = gl.minimum(c, HEAD_WORDS - 1)
    gain = ()
    bias = ()
    for j in gl.static_range(4):
        gain += (gl.load(ops.ln_w + 4 * k + j),)
        bias += (gl.load(ops.ln_b + 4 * k + j),)
    cos, sin = _turn_words(ops, row, c)
    slot = gl.load(ops.slots + row).to(gl.int64)
    cached = (slot >= 0) & (slot < ops.plane_slots)  # a padding row may have none
    at = ()
    for s in gl.static_range(IKW_SLICES):
        word = s * IKP_WORDS + gl.minimum(c, IKP_WORDS - 1)
        at += (local.at(P, "ikp", row, word + one),)
    at += (local.at(P, "rx", row, c * 0 + one),)
    got = local.poll(mb, at, words.everyone())
    mb.stamp(STAGE, trace.READY)
    rx = attn_words.unpack_f32(got[IKW_SLICES])[0]
    v = attn_words.unpack_bf16(got[0])
    h = attn_words.unpack_f32(got[0])
    for s in gl.static_range(IKW_SLICES - 1):
        p = attn_words.unpack_bf16(got[s + 1])
        v = (v[0] + p[0], v[1] + p[1], v[2] + p[2], v[3] + p[3])
        p = attn_words.unpack_f32(got[s + 1])
        h = (h[0] + p[0], h[1] + p[1])
    # Words i and i + 8 of the head weights hold 4 i, 4 i + 1 and the next two.
    i = c - HEAD_WORDS
    is_pair = (i >= 0) & (i < HEADS // 2)
    pair = i % 8 * 2 + i // 8
    gl.store(
        ops.weights.to(gl.pointer_type(gl.int32), bitcast=True)
        + row * (HEADS // 2)
        + pair,
        _pair_bf16(h[0] * rx, h[1] * rx),
        mask=is_pair,
    )
    if schedule.has_stage(P, "score"):
        w = attn_words.pack_f32(
            (h[0] * rx).to(gl.bfloat16).to(gl.float32),
            (h[1] * rx).to(gl.bfloat16).to(gl.float32),
        )
        at = local.at(P, "ikey", row, KEY_WEIGHTS + pair + one)
        local.store(at, w, is_pair & (one == 0))
    # The projection's output is BF16.
    b = ()
    for j in gl.static_range(4):
        b += ((v[j] * rx).to(gl.bfloat16),)
    total = gl.zeros(b[0].shape, gl.float32, lay)
    for j in gl.static_range(4):
        total += b[j].to(gl.float32)
    mean = gl.sum(gl.where(is_key, total, 0.0), axis=1)[:, None] / KEY_DIM
    total = gl.zeros(b[0].shape, gl.float32, lay)
    for j in gl.static_range(4):
        d = b[j].to(gl.float32) - mean
        total = gl.fma(d, d, total)
    var = gl.sum(gl.where(is_key, total, 0.0), axis=1)[:, None] / KEY_DIM
    rstd = gl.rsqrt(var + ops.key_eps)
    y = ()
    for j in gl.static_range(4):
        z = (b[j].to(gl.float32) - mean) * rstd * gain[j] + bias[j]
        y += (z.to(gl.bfloat16),)
    y = _turned(y, cos, sin, c)
    top = gl.max(gl.where(is_key, _largest(y), 0), axis=1)[:, None]
    scale = gl.maximum(top.to(gl.float32, bitcast=True), 1e-10) / FP8_MAX
    codes = ()
    for j in gl.static_range(4):
        z = gl.minimum(gl.maximum(y[j] / scale, -FP8_MAX), FP8_MAX)
        codes += (z.to(gl.float8e4nv),)
    page = ops.plane.to(gl.pointer_type(gl.int32), bitcast=True) + (
        slot // PAGE * PAGE_WORDS
    )
    place = slot % PAGE
    gl.store(page + place * HEAD_WORDS + c, _pack4(codes), mask=is_key & cached)
    gl.store(
        page + PAGE * HEAD_WORDS + place + one,
        scale.to(gl.int32, bitcast=True),
        mask=(one == 0) & cached,
    )
    if schedule.has_stage(P, "score"):
        w = _pairs(_pack4(codes))
        i = gl.arange(0, w.shape[1], gl.SliceLayout(0, w.type.layout))[None, :]
        local.store(local.at(P, "ikey", row, i), w, i < CODE_WORDS)
        w = attn_words.pack_f32(scale, scale)
        at = local.at(P, "ikey", row, KEY_SCALE + one)
        local.store(at, w, one == 0)
    mb.stamp(STAGE, trace.END)


# --- The index query ---------------------------------------------------------


@gluon.jit
def iq_stage(mb, local, task, ops, STAGE: gl.constexpr):
    """The index queries of heads ``2 task`` and ``2 task + 1`` of every
    row."""
    mb.stamp(STAGE, trace.START)
    P: gl.constexpr = mb.plan
    R: gl.constexpr = schedule.rows(P)
    RP: gl.constexpr = triton.next_power_of_2(R)
    lay: gl.constexpr = gl.BlockedLayout([1, 1], [2, 32], [gl.num_warps(), 1], [1, 0])
    i = gl.arange(0, IQ_HEADS * RP, gl.SliceLayout(1, lay))
    c = gl.arange(0, HEAD_WORDS, gl.SliceLayout(0, lay))[None, :]
    head = (task * IQ_HEADS + i // RP)[:, None]
    r = i % RP
    rows = gl.minimum(r, R - 1)[:, None]
    # Known before the launch: they land long before the poll below ends.
    cos, sin = _turn_words(ops, rows, c)
    at = ()
    for s in gl.static_range(attn_proj.QB_SLICES):
        first = s * (HEADS * HEAD_WORDS)
        at += (local.at(P, "iqp", rows, first + head * HEAD_WORDS + c),)
    at += (local.at(P, "fq", rows, c * 0),)
    got = local.poll(mb, at, words.everyone())
    mb.stamp(STAGE, trace.READY)
    factor = attn_words.unpack_f32(got[4])[0]
    p0 = attn_words.unpack_bf16(got[0])
    p1 = attn_words.unpack_bf16(got[1])
    p2 = attn_words.unpack_bf16(got[2])
    p3 = attn_words.unpack_bf16(got[3])
    q = ()
    for j in gl.static_range(4):
        q += (((p0[j] + p1[j] + p2[j] + p3[j]) * factor).to(gl.bfloat16),)
    q = _turned(q, cos, sin, c)
    top = gl.maximum(gl.max(_largest(q), axis=1), attn_proj.AMAX_BITS)
    top = top.to(gl.float32, bitcast=True)
    inverse = (_extern.hw_rcp(top) * FP8_MAX)[:, None]
    codes = ()
    for j in gl.static_range(4):
        codes += ((q[j] * inverse).to(gl.float8e4nv),)
    mb.stamp(STAGE, trace.COMPUTED)
    gl.store(
        ops.q.to(gl.pointer_type(gl.int32), bitcast=True)
        + (rows * HEADS + head) * HEAD_WORDS
        + c,
        _pack4(codes),
        mask=(r < R)[:, None],
    )
    gl.store(
        ops.q_scales + rows * HEADS + head + c,
        (top * (1.0 / FP8_MAX))[:, None],
        mask=(r < R)[:, None] & (c == 0),
    )
    if schedule.has_stage(P, "score"):
        w = _pairs(_pack4(codes))
        i = gl.arange(0, IQ_HEADS * RP, gl.SliceLayout(1, w.type.layout))[:, None]
        c = gl.arange(0, CODE_WORDS, gl.SliceLayout(0, w.type.layout))[None, :]
        first = (task * IQ_HEADS + i // RP) * CODE_WORDS
        local.store(local.at(P, "iqry", i % RP, first + c), w, i % RP < R)
        # A row's two scales side by side, so that one wave writes the line.
        scales = gl.reshape(top * (1.0 / FP8_MAX), [IQ_HEADS, RP])
        line: gl.constexpr = gl.BlockedLayout(
            [1, 2], [64, 1], [gl.num_warps(), 1], [1, 0]
        )
        scales = gl.convert_layout(gl.permute(scales, [1, 0]), line)
        w = attn_words.pack_f32(*gl.split(scales))
        r = gl.arange(0, RP, w.type.layout)
        local.store(scale_at(local, P, task, r), w, r < R)
    mb.stamp(STAGE, trace.END)


__all__ = [
    "IndexOps",
    "ik_stage",
    "ikw_rows",
    "ikw_stage",
    "ikw_weights",
    "iq_stage",
    "regions",
    "stages",
]
