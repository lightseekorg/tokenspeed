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

"""Full-attention decode stages of TokenSpeed's ``Qwen3_5AttentionDecoderLayer`` (one token).

* projection: the MXFP4 ``qkv_proj`` GEMV (:func:`mx.gemv`) to the BF16 row
  ``qkv`` (``mx.put_row_bf16``): per head ``[q | gate]``, then ``k`` and ``v``.
* attention: one task per KV head and split of the cached tokens. A task
  applies the Gemma RMS norm and the NeoX RoPE of the first ``ROTARY`` dims
  to its query heads and to the token's key in FP32, rounding once to BF16 as
  the attention prologue does. The split with task index 0 writes the
  token's key and value to the cache; the split holding the token attends it from
  registers (a write by another CTA of the launch need not be visible). Each
  warp runs its own online softmax over every 16th token of the split, as
  the regular decode kernel does over a split: FP32 scores of BF16 operands,
  BF16 probabilities times BF16 values. The warps combine their partials at
  the end; the task stores its partial output and LSE.
* merge: one task per query head. It merges its KV head's splits by LSE,
  rounds to BF16, applies the sigmoid output gate in FP32 (``sigmoid_mul``)
  and publishes the BF16-rounded result as the MXFP4 input of ``o_proj``.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx120x.monokernel import mailbox, mx
from tokenspeed_kernel_amd.ops.gfx950.monokernel import schedule

HEADS = gl.constexpr(24)
KV_HEADS = gl.constexpr(4)
GROUP = gl.constexpr(6)  # query heads per KV head
HEAD = gl.constexpr(256)
ROTARY = gl.constexpr(64)
PROJ = gl.constexpr(14336)  # 24 x [q | gate], k, v
K_ = gl.constexpr(12288)
V_ = gl.constexpr(13312)
VALUE = gl.constexpr(6144)  # o_proj input
SPLITS = gl.constexpr(16)
# Query heads of a task, padded to a power of two.
GPAD = gl.constexpr(8)
EPS = gl.constexpr(1e-6)


def regions() -> tuple[tuple[str, int], ...]:
    """The stages' mailbox regions (pairs per row)."""
    return (
        ("qkv", int(PROJ) // 32),
        ("part", int(KV_HEADS) * int(SPLITS)),
        ("o", mx.region_pairs(int(VALUE))),
    )


@gluon.jit
def _norm_rope(row, base, weight, cos_sin, pos, d, eps):
    """``[rows, HEAD]`` values at ``row + base + d`` (``base`` a column,
    ``d`` a row of ``HEAD`` indices) normalized with ``1 + weight`` and rotated, in FP32.
    """
    half: gl.constexpr = ROTARY // 2
    partner = gl.where(d < half, d + half, gl.where(d < ROTARY, d - half, d))
    x = gl.load(row + base + d).to(gl.float32)
    xp = gl.load(row + base + partner).to(gl.float32)
    rstd = gl.rsqrt(gl.sum(x * x, 1, keep_dims=True) / HEAD + eps)
    x = x * rstd * (1.0 + gl.load(weight + d).to(gl.float32))
    xp = xp * rstd * (1.0 + gl.load(weight + partner).to(gl.float32))
    table = cos_sin + pos.to(gl.int64) * ROTARY + d % half
    cos = gl.load(table, mask=d < ROTARY, other=1.0)
    sin = gl.load(table + half, mask=d < ROTARY, other=0.0)
    return gl.where(d < half, x * cos - xp * sin, x * cos + xp * sin)


@gluon.jit
def _halves(x):
    """``[W, H, D]`` to its even and odd heads (in-register: heads are
    per thread)."""
    H2: gl.constexpr = x.shape[1] // 2
    x = gl.reshape(x, [x.shape[0], H2, 2, x.shape[2]])
    x = gl.permute(x, [0, 1, 3, 2])
    return gl.split(x)


@gluon.jit
def _store_pair(ptr, stride, y):
    """Store two heads' ``[2, HEAD]`` partials at ``ptr`` and ``ptr + stride``."""
    head = gl.arange(0, 2, gl.SliceLayout(1, y.type.layout))
    d = gl.arange(0, HEAD, gl.SliceLayout(0, y.type.layout))
    gl.store(ptr + head[:, None] * stride + d[None, :], y)


@gluon.constexpr_function
def _tile(heads):
    """``[tokens, heads, HEAD]``: a token per warp, ``heads`` heads of 8 dims
    per thread."""
    return gl.BlockedLayout([1, heads, 8], [1, 1, 32], [16, 1, 1], [2, 1, 0])


@gluon.jit
def _queries(qkv_row, first, q_w, cos_sin, pos, eps, HEADS_: gl.constexpr):
    """The normalized, rotated and scaled queries of heads ``first ..`` as
    ``[HEADS_, HEAD]``."""
    QL: gl.constexpr = gl.SliceLayout(0, _tile(HEADS_))
    heads = first + gl.arange(0, HEADS_, gl.SliceLayout(1, QL))
    d = gl.arange(0, HEAD, gl.SliceLayout(0, QL))
    q = _norm_rope(
        qkv_row, heads[:, None] * 2 * HEAD, q_w, cos_sin, pos, d[None, :], eps
    )
    # The 1 / sqrt(HEAD) score scale is a power of two: exact on the query.
    return q.to(gl.bfloat16).to(gl.float32) * (1.0 / 16.0)


@gluon.jit
def _empty(HEADS_: gl.constexpr):
    """The running maximum, sum and accumulator of ``HEADS_`` heads."""
    L3: gl.constexpr = _tile(HEADS_)
    SL: gl.constexpr = gl.SliceLayout(2, L3)
    return (
        gl.full([16, HEADS_], -1e30, gl.float32, SL),
        gl.zeros([16, HEADS_], gl.float32, SL),
        gl.zeros([16, HEADS_, HEAD], gl.float32, L3),
    )


@gluon.jit
def _attend(q, k, v, live, m, l, acc):
    """One step of 16 tokens (FP32 ``k`` and ``v``, a token per warp; ``live``
    marks the tokens of the split) for the heads of ``q``."""
    L3: gl.constexpr = acc.type.layout
    KL: gl.constexpr = gl.SliceLayout(1, L3)
    k = gl.convert_layout(k, KL)
    v = gl.convert_layout(v, KL)
    s = gl.sum(q[None, :, :] * k[:, None, :], 2)
    alive = gl.convert_layout(live, gl.SliceLayout(1, gl.SliceLayout(2, L3)))
    s = gl.where(alive[:, None], s, float("-inf"))
    m_n = gl.maximum(m, s)
    alpha = gl.exp(m - m_n)
    p = gl.exp(s - m_n)
    l = l * alpha + p
    p = p.to(gl.bfloat16).to(gl.float32)
    acc = acc * alpha[:, :, None] + p[:, :, None] * v[:, None, :]
    return m_n, l, acc


@gluon.jit
def _finish(m, l, acc):
    """Normalize a split's accumulator over its tokens; returns it and the
    heads' log-sum-exp."""
    top = gl.max(m, 0)
    f = gl.exp(m - gl.max(m, 0, keep_dims=True))
    total = gl.sum(l * f, 0)
    acc = acc * (f / gl.maximum(total, 1e-30)[None, :])[:, :, None]
    return acc, gl.where(total > 0, top + gl.log(total), float("-inf"))


@gluon.jit
def attention(mb, stage: gl.constexpr, ctx, SPREAD: gl.constexpr = 0):
    """This CTA's tasks of stage ``stage`` (``SPLITS`` per row and KV head), from row
    buffer ``qkv`` (flags ``qkv``) to the partial buffers (flags ``part``).

    ``ctx`` is ``(qkv, q_norm, k_norm, cos_sin, positions, k_cache, v_cache,
    page_table, page_table_stride, seq_lens, cache_loc, part_o, part_lse, eps,
    PAGE)``: the BF16 ``[rows, PROJ]`` projection rows, the BF16 norm weights,
    the FP32 ``[positions, ROTARY]`` cos | sin table, each row's position,
    the BF16 ``[slots, KV_HEADS, HEAD]`` caches, the rows' page tables of
    ``PAGE``-token pages, each row's length with its token and its token's
    slot, and FP32 ``[rows * KV_HEADS * SPLITS, GPAD, HEAD]`` / ``[..,
    GPAD]`` partial buffers. A task serves one row.

    A one-row launch with readers passes ``SPREAD``: with more tokens than
    that, every CTA of the launch (the readers and the idle second CTAs of
    the compute WGPs too) takes one task, as in a launch without readers. A
    long context's attention is bound by its cache stream, which 64 CTAs
    carry better than the compute CTAs and the readers ahead of them.
    """
    (
        qkv,
        q_w,
        k_w,
        cos_sin,
        positions,
        k_cache,
        v_cache,
        page_table,
        page_stride,
        seq_lens,
        loc,
        part,
        lse,
        eps,
        PAGE,
    ) = ctx
    gl.static_assert(gl.num_warps() == 16, "a task's warps take every 16th token")
    W: gl.constexpr = 16
    # A token's key or value row: a token per warp, 8 dims per thread.
    KL: gl.constexpr = gl.BlockedLayout([1, 8], [1, 32], [W, 1], [1, 0])
    wk = gl.arange(0, W, gl.SliceLayout(1, KL))
    dk = gl.arange(0, HEAD, gl.SliceLayout(0, KL))
    lanes = gl.arange(0, 32 * W, mailbox.lane_layout(W))
    task, rounds = schedule.stage_rounds(mb.plan, stage)
    if SPREAD:
        spread = gl.load(seq_lens) > SPREAD
        mine = gl.where(gl.program_id(0) < schedule.grid(mb.plan), rounds, 0)
        rounds = gl.where(
            spread, (gl.program_id(0) < KV_HEADS * SPLITS).to(gl.int32), mine
        )
        task = gl.where(spread, gl.program_id(0), task)
    for _ in range(rounds):
        row = task // (KV_HEADS * SPLITS)
        kvh = task // SPLITS % KV_HEADS
        split = task % SPLITS
        pos = gl.load(positions + row)
        n = gl.load(seq_lens + row)
        slot = gl.load(loc + row).to(gl.int64)
        pages = page_table + row.to(gl.int64) * page_stride
        qkv_row = qkv + row * PROJ
        mb_row = mb.row(row)
        cache = kvh * HEAD + dk
        per = gl.cdiv(gl.cdiv(n, SPLITS), W) * W
        start = split * per
        end = gl.minimum(start + per, n)
        # The cached tokens need no mailbox input: their loads issue first.
        p_k = gl.minimum(start + wk, n - 1)
        page = gl.load(pages + p_k // PAGE).to(gl.int64) * PAGE + p_k % PAGE
        off = page[:, None] * (KV_HEADS * HEAD) + cache[None, :]
        k = gl.load(k_cache + off)
        v = gl.load(v_cache + off)
        # The q rows of the group's heads, then k and v (8 flags each).
        i = gl.minimum(lanes, 63)
        flag = gl.where(
            i < 48,
            (kvh * GROUP + i // 8) * 16 + i % 8,
            gl.where(i < 56, K_ // 32 + kvh * 8 + i - 48, V_ // 32 + kvh * 8 + i - 56),
        )
        mb_row.poll("qkv", flag, sem="acquire")
        # The group's six heads run as four and two: a padded tile of eight
        # would hold a quarter of its registers for nothing.
        qa = _queries(qkv_row, kvh * GROUP, q_w, cos_sin, pos, eps, 4)
        qb = _queries(qkv_row, kvh * GROUP + 4, q_w, cos_sin, pos, eps, 2)
        dk1 = dk[None, :]
        k_cur = _norm_rope(qkv_row, K_ + kvh * HEAD, k_w, cos_sin, pos, dk1, eps)
        k_cur = k_cur.to(gl.bfloat16)
        v_cur = gl.load(qkv_row + V_ + kvh * HEAD + dk1)
        if split == 0:
            gl.store(k_cache + slot * (KV_HEADS * HEAD) + cache[None, :], k_cur)
            gl.store(v_cache + slot * (KV_HEADS * HEAD) + cache[None, :], v_cur)
        ma, la, acca = _empty(4)
        mb_, lb, accb = _empty(2)
        for n0 in range(start, end, W):
            # Issue the next 16 tokens' loads before this step's math.
            p_n = gl.minimum(n0 + W + wk, n - 1)
            page = gl.load(pages + p_n // PAGE).to(gl.int64) * PAGE + p_n % PAGE
            off = page[:, None] * (KV_HEADS * HEAD) + cache[None, :]
            k_n = gl.load(k_cache + off)
            v_n = gl.load(v_cache + off)
            # The token itself comes from registers; tokens past the split
            # (clamped loads) must not reach the values as NaN.
            cur = (n0 + wk == n - 1)[:, None]
            live = n0 + wk < end
            k = gl.where(cur, k_cur, k).to(gl.float32)
            v = gl.where(live[:, None], v, 0.0)
            v = gl.where(cur, v_cur, v).to(gl.float32)
            ma, la, acca = _attend(qa, k, v, live, ma, la, acca)
            mb_, lb, accb = _attend(qb, k, v, live, mb_, lb, accb)
            k = k_n
            v = v_n
        out = part + task.to(gl.int64) * GPAD * HEAD
        # Sum the warps two heads at a time: a pair's reduction fits LDS next
        # to the activation. Every reduction comes before the first store: a
        # reduction's barrier waits for the stores before it.
        acca, lse_a = _finish(ma, la, acca)
        even, odd = _halves(acca)
        even = gl.sum(even, 0)
        odd = gl.sum(odd, 0)
        accb, lse_b = _finish(mb_, lb, accb)
        pair = gl.sum(accb, 0)
        gl.store(lse + task * GPAD + gl.arange(0, 4, lse_a.type.layout), lse_a)
        gl.store(lse + task * GPAD + 4 + gl.arange(0, 2, lse_b.type.layout), lse_b)
        _store_pair(out, 2 * HEAD, even)
        _store_pair(out + HEAD, 2 * HEAD, odd)
        _store_pair(out + 4 * HEAD, HEAD, pair)
        gl.barrier()
        one = gl.arange(0, 1, mailbox.lane_layout(W))
        mb_row.put("part", task % (KV_HEADS * SPLITS) + one, one, sem="release")
        task += schedule.grid(mb.plan)


@gluon.jit
def read_cache(ctx, sink, reader, READERS: gl.constexpr):
    """A reader CTA's share (every ``READERS``-th block of 16 tokens) of row
    0's cached keys and values, into the memory-side cache: the attention
    tasks then wait for no cold load. ``ctx`` is :func:`attention`'s and
    ``sink`` :func:`..mx.warm`'s."""
    k_cache = ctx[5]
    v_cache = ctx[6]
    page_table = ctx[7]
    seq_lens = ctx[9]
    PAGE: gl.constexpr = ctx[14]
    W: gl.constexpr = gl.num_warps()
    L: gl.constexpr = gl.BlockedLayout([1, 32], [1, 32], [W, 1], [1, 0])
    wk = gl.arange(0, W, gl.SliceLayout(1, L))
    d = gl.arange(0, KV_HEADS * HEAD, gl.SliceLayout(0, L))
    n = gl.load(seq_lens)
    acc = gl.zeros([W, KV_HEADS * HEAD], gl.int32, L)
    for start in range(reader * W, n, READERS * W):
        p = gl.minimum(start + wk, n - 1)
        page = gl.load(page_table + p // PAGE).to(gl.int64) * PAGE + p % PAGE
        off = page[:, None] * (KV_HEADS * HEAD) + d[None, :]
        acc ^= gl.load(k_cache + off).to(gl.int16, bitcast=True).to(gl.int32)
        acc ^= gl.load(v_cache + off).to(gl.int16, bitcast=True).to(gl.int32)
    total = gl.sum(gl.sum(acc, 1), 0)
    one = gl.arange(0, 1, gl.SliceLayout(1, L))
    gl.store(sink + one, total + one * 0, mask=total == gl.load(sink + 1))


@gluon.jit
def merge(mb, stage: gl.constexpr, ctx):
    """This CTA's tasks of stage ``stage`` (one per row and query head), from the
    partial buffers to region ``o``. ``ctx`` is :func:`attention`'s."""
    qkv = ctx[0]
    part = ctx[11]
    lse = ctx[12]
    W: gl.constexpr = 16
    ML: gl.constexpr = gl.BlockedLayout([1, 8], [1, 32], [W, 1], [1, 0])
    sp = gl.arange(0, SPLITS, gl.SliceLayout(1, ML))
    d = gl.arange(0, HEAD, gl.SliceLayout(0, ML))
    lanes = gl.arange(0, 32 * W, mailbox.lane_layout(W))
    # A head's eight groups over a warp's lanes, one word per thread.
    QL: gl.constexpr = gl.BlockedLayout([1, 1, 8], [8, 4, 1], [W, 1, 1], [2, 1, 0])
    group = gl.arange(0, 8, gl.SliceLayout(1, gl.SliceLayout(2, QL)))
    word = gl.arange(0, 4, gl.SliceLayout(0, gl.SliceLayout(2, QL)))
    task, rounds = schedule.stage_rounds(mb.plan, stage)
    for _ in range(rounds):
        row = task // HEADS
        h = task % HEADS
        kvh = h // GROUP
        mb_row = mb.row(row)
        src = (row * KV_HEADS + kvh) * SPLITS + sp
        mb_row.poll("part", kvh * SPLITS + gl.minimum(lanes, SPLITS - 1), sem="acquire")
        mb_row.poll("qkv", h * 16 + 8 + gl.minimum(lanes, 7), sem="acquire")
        w = gl.load(lse + src * GPAD + h % GROUP)
        top = gl.max(w, 0)
        w = gl.exp(w - top)
        o = gl.load(part + ((src * GPAD + h % GROUP) * HEAD)[:, None] + d[None, :])
        o = gl.sum(o * w[:, None], 0) / gl.sum(w, 0)
        o = o.to(gl.bfloat16).to(gl.float32)
        gate = gl.load(qkv + row * PROJ + h * 2 * HEAD + HEAD + d).to(gl.float32)
        y = (o * (1.0 / (1.0 + gl.exp(-gate)))).to(gl.bfloat16)
        q_words, q_scale = mx.quantize(
            gl.convert_layout(gl.reshape(y.to(gl.float32), [8, 4, 8]), QL)
        )
        groups = h * 8 + group
        mb_row.put("o", groups[:, None] * 4 + word[None, :], q_words)
        mb_row.put("o", VALUE // 8 + groups, q_scale)
        task += schedule.grid(mb.plan)


__all__ = ["attention", "merge", "read_cache", "regions"]
