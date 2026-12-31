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

"""The cached keys of one split of a long full layer, for an FP8 cache.

Each of the 8 waves takes keys of its own: of a chunk of ``CHUNK`` keys, wave
``w`` copies, scores and sums keys ``32 w .. 32 w + 31`` for all 64 MFMA rows
(8 token rows of 8 q heads). A CTA then loads and converts a key once, and a
wave reads only LDS that it wrote. The loop needs no barrier a chunk, but the
compiler still adds one where a chunk's copies reuse a slot of the ring.

The softmax keeps no running maximum. q and k are head-normalized, so a score
in log2 units lies within ``|q| |k| QK_SCALE`` = 63 of 0 (a little more after
the FP8 rounding), and a sum of ``exp2(score)`` times values stays far inside
FP32's range at any length. Each wave adds ``exp2(score)`` and ``exp2(score)
V`` as they are, and :func:`reduce` adds the waves' sums once a split. Each
``exp2(score)`` rounds to BF16 for the product with V. With a maximum
subtracted the largest one would be 1, which is exact: here it rounds too.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._extern import wave_index, wave_uniform_i32
from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel.muse_spark.dims import (
    HEAD_DIM,
    KV,
    PAGE,
    QK_SCALE,
)

cdna4 = gl.amd.cdna4

HEAD = HEAD_DIM
ROWS = gl.constexpr(64)  # MFMA rows: 8 token rows of 8 q heads
KEYS = gl.constexpr(32)  # keys a wave takes of a chunk: K of one FP8 MFMA
CHUNK = gl.constexpr(8 * KEYS)  # one MFMA a wave, in 8 waves
SLOTS = gl.constexpr(3)  # chunks in LDS: two in flight while one is computed
# Rows of the launch's k and v: half a step. own_step masks those past its
# tokens.
OWN_KEYS = gl.constexpr(16)


@gluon.constexpr_function
def mma_layout(nw):
    """``[wave, 64 rows, columns]``: every wave its own 64 rows."""
    return gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[nw, 1, 1],
    )


@gluon.constexpr_function
def q_layout(nw):
    """The FP8 q ``[64 rows, 64]`` of :func:`attend` and :func:`own_step`: one
    wave's slice of the QK operand, the same in every wave."""
    return gl.SliceLayout(0, gl.DotOperandLayout(0, mma_layout(nw), 8))


@gluon.constexpr_function
def _copy_layout(nw):
    """``[wave, 32 keys, 64]`` FP8 copies: 16 bytes a thread, 2 a thread."""
    return gl.BlockedLayout([1, 1, 16], [1, 16, 4], [nw, 1, 1], [2, 1, 0])


@gluon.constexpr_function
def _k_ring_layout():
    """K's 16-byte blocks XOR-swizzled by ``(key // 4) % 4``: the lanes of an
    MFMA operand read keys 4 apart, which would share LDS banks."""
    return gl.SwizzledSharedLayout(16, 4, 4, [2, 1, 0])


@gluon.jit
def ring(dtype: gl.constexpr):
    """The LDS slots of K and of V: ``SLOTS`` each of ``[wave, 32 keys, 64]``."""
    nw: gl.constexpr = gl.num_warps()
    gl.static_assert(nw * KEYS == CHUNK, "a chunk is one step of every wave")
    plain: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    k = ()
    v = ()
    for _ in gl.static_range(SLOTS):
        k += (gl.allocate_shared_memory(dtype, [nw, KEYS, HEAD], _k_ring_layout()),)
        v += (gl.allocate_shared_memory(dtype, [nw, KEYS, HEAD], plain),)
    return k, v


@gluon.jit
def _value_key(row):
    """The key (of a wave's 32) whose value lies in row ``row`` of a V slot.

    A thread's scores are those of keys ``4 h .. 4 h + 3`` and ``16 + 4 h ..``
    of one row. The PV MFMA's K = 32 operand takes 8 consecutive ones a
    thread, so its K index is ``8 h + 4 (key // 16) + key % 4``: the
    probabilities need no exchange between threads, and the values are copied
    from the cache in that order."""
    return 16 * (row // 4 % 2) + 4 * (row // 8) + row % 4


@gluon.jit
def page_of(table, c, hi):
    """The page-table entry of key ``c``, clamped to the split's last key
    (or key 0)."""
    return gl.load(table + gl.maximum(gl.minimum(c, hi - 1), 0) // PAGE)


@gluon.jit
def _issue(k_slot, v_slot, page, first, hi, g, k_cache, v_cache, k_at, v_at):
    """Copy the wave's keys ``first ..`` (32, in page ``page``) of KV head
    ``g`` into a ring slot as one commit group. The descriptors end at key
    ``hi``: a key past it reads as zero, without a memory access."""
    n = wave_uniform_i32(gl.minimum(gl.maximum(hi - first, 0), KEYS))
    at = (wave_uniform_i32(page).to(gl.int64) * PAGE + first % PAGE) * KV
    kd = cdna4.buffer.make_buffer_descriptor(k_cache + at, n * KV)
    vd = cdna4.buffer.make_buffer_descriptor(v_cache + at, n * KV)
    cdna4.buffer.load_to_shared(k_slot, kd, k_at, soffset=g * HEAD)
    cdna4.buffer.load_to_shared(v_slot, vd, v_at, soffset=g * HEAD)
    cdna4.async_copy.commit_group()


@gluon.jit
def _add(q_w, keys, values, valid, l16, acc, MASK: gl.constexpr):
    """``l16 [wave, 64, 16]`` and ``acc [wave, 64, 64]`` with ``exp2(score)``
    and ``exp2(score) V`` of 32 keys a wave added. ``valid`` counts only with
    ``MASK``. ``keys`` and ``values`` are the MFMA operands, the values in
    :func:`_value_key`'s order. A row's 16 sums in ``l16`` each stay in a
    thread: :func:`reduce` adds them up once a split."""
    nw: gl.constexpr = gl.num_warps()
    mma: gl.constexpr = acc.type.layout
    scores = cdna4.mfma(q_w, keys, gl.zeros([nw, ROWS, KEYS], gl.float32, mma))
    p = gl.exp2(scores * QK_SCALE)
    if MASK:
        p = gl.where(valid, p, 0.0)
    l16 += gl.sum(gl.reshape(p, [nw, ROWS, 2, 16]), axis=2)
    pk = gl.reshape(p.to(gl.bfloat16), [nw, ROWS, 2, 4, 4])
    pk = gl.reshape(gl.permute(pk, [0, 1, 3, 2, 4]), [nw, ROWS, KEYS])
    pk = gl.convert_layout(pk, gl.DotOperandLayout(0, mma, 8))
    return l16, cdna4.mfma(pk, values.to(gl.bfloat16), acc)


@gluon.jit
def _step(q_w, k_slot, v_slot, first, hi, l16, acc, MASK: gl.constexpr):
    """The wave's cached keys ``first ..`` from a ring slot (:func:`_add`)."""
    mma: gl.constexpr = acc.type.layout
    keys = k_slot.permute([0, 2, 1]).load(gl.DotOperandLayout(1, mma, 8))
    values = v_slot.load(gl.DotOperandLayout(1, mma, 8))
    j = gl.arange(0, KEYS, gl.SliceLayout(0, gl.SliceLayout(1, mma)))
    valid = (first + j < hi)[None, None, :]
    return _add(q_w, keys, values, valid, l16, acc, MASK)


@gluon.jit
def _offsets():
    """Offsets of a wave's K and V copies from its first key's slot."""
    nw: gl.constexpr = gl.num_warps()
    cl: gl.constexpr = _copy_layout(nw)
    r = gl.arange(0, KEYS, gl.SliceLayout(0, gl.SliceLayout(2, cl)))[None, :, None]
    c = gl.arange(0, HEAD, gl.SliceLayout(0, gl.SliceLayout(1, cl)))[None, None, :]
    z = gl.zeros([nw, KEYS, HEAD], gl.int32, cl)
    return r * KV + c + z, _value_key(r) * KV + c + z


@gluon.jit
def first_pages(table, lo, hi):
    """The wave's pages of the first four chunks of the keys ``lo .. hi``."""
    first = lo + wave_index() * KEYS
    pages = ()
    for i in gl.static_range(SLOTS + 1):
        pages += (page_of(table, first + i * CHUNK, hi),)
    return pages


@gluon.jit
def begin(k_ring, v_ring, pages, k_cache, v_cache, g, lo, hi):
    """Issue the copies of the first two chunks of the keys ``lo .. hi`` into
    slots 0 and 1 (``pages``: :func:`first_pages`)."""
    k_at, v_at = _offsets()
    first = lo + wave_index() * KEYS
    for i in gl.static_range(SLOTS - 1):
        _issue(
            k_ring[i],
            v_ring[i],
            pages[i],
            first + i * CHUNK,
            hi,
            g,
            k_cache,
            v_cache,
            k_at,
            v_at,
        )


@gluon.jit
def _wave_q(q8):
    """Every wave's copy of the FP8 q (:func:`q_layout`)."""
    nw: gl.constexpr = gl.num_warps()
    op: gl.constexpr = q8.type.layout.parent
    q_w, _ = gl.broadcast(q8[None, :, :], gl.zeros([nw, ROWS, HEAD], q8.dtype, op))
    return q_w


@gluon.jit
def attend(q8, k_ring, v_ring, table, pages, k_cache, v_cache, g, lo, hi):
    """The cached keys ``lo .. hi`` (``lo`` a multiple of ``CHUNK``) of one
    split, begun by :func:`begin`, for the FP8 q ``q8`` (:func:`q_layout`).
    Returns each wave's sums ``(l16, acc)`` (:func:`_add`)."""
    nw: gl.constexpr = gl.num_warps()
    mma: gl.constexpr = mma_layout(nw)
    q_w = _wave_q(q8)
    acc = gl.zeros([nw, ROWS, HEAD], gl.float32, mma)
    # Zero in the layout of _add's sums of p.
    l16 = gl.zeros([nw, ROWS, KEYS], gl.float32, mma)
    l16 = gl.sum(gl.reshape(l16, [nw, ROWS, 2, 16]), axis=2)
    k_at, v_at = _offsets()
    first = lo + wave_index() * KEYS
    p2 = pages[2]
    p3 = pages[3]
    for c0 in range(lo, hi, SLOTS * CHUNK):
        for b in gl.static_range(SLOTS):
            at = first + (c0 - lo) + b * CHUNK
            # Chunk b has landed once only the next one is outstanding. A page
            # loads two copies ahead of the one it locates: a wave's loads,
            # copies included, retire in issue order (vmcnt).
            cdna4.async_copy.wait_group(1)
            p4 = page_of(table, at + 4 * CHUNK, hi)
            _issue(
                k_ring[(b + 2) % SLOTS],
                v_ring[(b + 2) % SLOTS],
                p2,
                at + 2 * CHUNK,
                hi,
                g,
                k_cache,
                v_cache,
                k_at,
                v_at,
            )
            p2 = p3
            p3 = p4
            # Only the split's last chunk can have keys past its end.
            if c0 + (b + 1) * CHUNK <= hi:
                l16, acc = _step(q_w, k_ring[b], v_ring[b], at, hi, l16, acc, False)
            elif c0 + b * CHUNK < hi:
                l16, acc = _step(q_w, k_ring[b], v_ring[b], at, hi, l16, acc, True)
    # No copy may still write LDS when the ring is used again.
    cdna4.async_copy.wait_group(0)
    return l16, acc


@gluon.jit
def store_own(k, v):
    """The launch's ``k`` and ``v [16, 64]`` (the cache's FP8) in LDS as the
    keys and values ``[32, 64]`` of :func:`own_step`'s 32-key step, which
    masks the scores of the 16 key rows left unwritten."""
    plain: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    own_k = gl.allocate_shared_memory(k.dtype, [KEYS, HEAD], plain)
    own_v = gl.allocate_shared_memory(v.dtype, [KEYS, HEAD], plain)
    own_k.slice(0, OWN_KEYS).store(k)
    # Keys 4 h .. 4 h + 3 lie in rows 8 h .. (_value_key), and again in rows
    # 8 h + 4 .., whose probabilities are zero.
    x = gl.reshape(v, [OWN_KEYS // 4, 4, HEAD])
    x = gl.permute(gl.join(x, x), [0, 3, 1, 2])
    own_v.store(gl.reshape(x, [KEYS, HEAD]))
    return own_k, own_v


@gluon.jit
def own_step(q8, own_k, own_v, l16, acc, C: gl.constexpr):
    """:func:`attend`'s sums with the launch's ``C`` tokens as keys added
    (:func:`store_own`): row ``t`` attends tokens ``u <= t``. Every wave
    computes the step and wave 0 adds it."""
    mma: gl.constexpr = acc.type.layout
    op: gl.constexpr = gl.DotOperandLayout(1, mma, 8)
    nw: gl.constexpr = gl.num_warps()
    keys = own_k.permute([1, 0]).load(gl.SliceLayout(0, op))
    values = own_v.load(gl.SliceLayout(0, op))
    zero = gl.zeros([nw, HEAD, KEYS], keys.dtype, op)
    keys, _ = gl.broadcast(keys[None, :, :], zero)
    zero = gl.zeros([nw, KEYS, HEAD], values.dtype, op)
    values, _ = gl.broadcast(values[None, :, :], zero)
    w = gl.arange(0, nw, gl.SliceLayout(1, gl.SliceLayout(2, mma)))[:, None, None]
    r = gl.arange(0, ROWS, gl.SliceLayout(0, gl.SliceLayout(2, mma)))[None, :, None]
    u = gl.arange(0, KEYS, gl.SliceLayout(0, gl.SliceLayout(1, mma)))[None, None, :]
    valid = (w == 0) & (u <= r // (ROWS // C)) & (u < C)
    return _add(_wave_q(q8), keys, values, valid, l16, acc, True)


@gluon.jit
def reduce(l16, acc):
    """The waves' sums (:func:`attend`, :func:`own_step`) added up through
    LDS: ``l [64]`` and ``acc [64, 64]``."""
    nw: gl.constexpr = gl.num_warps()
    # [wave, 64 rows, 64]: the 8 waves' sums of a word in one thread.
    lay: gl.constexpr = gl.BlockedLayout([8, 1, 8], [1, 8, 8], [1, nw, 1], [2, 1, 0])
    # Rows are 64 words apart, a multiple of the LDS banks: without the
    # swizzle the same columns of all rows of an access share their banks.
    banks: gl.constexpr = gl.SwizzledSharedLayout(4, 1, 8, [2, 1, 0])
    a = gl.allocate_shared_memory(gl.float32, [nw, ROWS, HEAD], banks)
    plain: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    b = gl.allocate_shared_memory(gl.float32, [nw, ROWS], plain)
    a.store(acc)
    b.store(gl.sum(l16, axis=2))
    acc = gl.sum(a.load(lay), axis=0)
    l = gl.sum(b.load(gl.SliceLayout(2, lay)), axis=0)
    return gl.convert_layout(l, gl.SliceLayout(1, gl.SliceLayout(0, lay))), acc
