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

"""MXFP4-weight x MXFP4-activation decode GEMV building blocks on RDNA4.

A stage computes ``y[n] = sum_k x[k] W[n, k]`` for each token row of the
launch (each weight streams once for all rows) and publishes
``y`` rounded to BF16, then quantized to MXFP4 with the ``mxfp4_quantize``
recipe, so the next stage reads exactly what the regular path's next GEMM
reads.

* Activations: a region of ``K / 8`` packed E2M1 words followed by
  ``K / 32`` UE8M0 scales (:func:`region_pairs`). :func:`load_activation`
  polls it and expands E2M1 exactly to twice its value as int8 into LDS, once
  per CTA, as the decode GEMM's unpacked mode does.
* Weights: the checkpoint's ``[N, K/2]`` E2M1 bytes (read as int32 words)
  and ``[N, K/32]`` UE8M0 scales, read in place.
* Tasks: 32 output rows each, so a task's output is one MXFP4 group. Each
  lane reduces four words of one group per K chunk with ``v_dot4_i32_iu8``,
  in the decode GEMM's order, so results equal the regular path bit for bit.
  A task issues the next chunk's (or its next task's first chunk's) weight
  loads before it computes the current one, and the K loop stays rolled so a
  CTA fits few registers and many waves.
"""

from __future__ import annotations

from tokenspeed_kernel_amd._triton import aggregate, gl, gluon
from tokenspeed_kernel_amd.ops.gfx120x.gemm.mxfp4_decode import _dot8, _perm
from tokenspeed_kernel_amd.ops.gfx120x.gemm.mxfp4_decode import _unpack as unpack_select
from tokenspeed_kernel_amd.ops.gfx120x.monokernel import mailbox
from tokenspeed_kernel_amd.ops.gfx950.monokernel import schedule

# Output rows of a task: one MXFP4 group of the next stage's input.
TASK_ROWS = gl.constexpr(32)
# Groups (32 K values) per lane per K chunk is one; a chunk spans 32 groups.
CHUNK_GROUPS = gl.constexpr(32)


@gluon.jit
def _signed_e2m1_x2(nibbles):
    """Four E2M1 codes (one per byte) as twice their value in int8.

    ``v_perm_b32`` returns table byte ``s`` for a selector ``s`` of 0-7, the
    sign (0x00 or 0xFF) of table byte 1, 3, 5 or 7 for 8-11, 0x00 for 12 and
    0xFF for 13-15. One lookup takes the code, the other the code with its
    sign bit flipped, so each code reads its value from one table and a
    constant from the other. The tables hold the value XOR that constant, and
    the XOR of the two lookups is the value.
    """
    positive = _perm(0xF3F7F904, 0x030201FF, nibbles)
    negative = _perm(0x0B0705FC, 0x0201FF00, nibbles ^ 0x08080808)
    return positive ^ negative


@gluon.jit
def unpack(word):
    """A packed word's low and high E2M1 nibbles as int8 x 4 each, in four
    instructions a nibble set (``unpack_select``, the decode GEMM's, takes
    seven)."""
    return (
        _signed_e2m1_x2(word & 0x0F0F0F0F),
        _signed_e2m1_x2((word >> 4) & 0x0F0F0F0F),
    )


def region_pairs(k: int) -> int:
    """Mailbox pairs of one MXFP4 activation of ``k`` values."""
    return k // 8 + k // 32


@gluon.jit
def quantize(vals):
    """``[G, 4, 8]`` FP32 groups to (``[G, 4]`` packed E2M1 words, ``[G]`` UE8M0).

    The ``mxfp4_quantize`` recipe: the scale exponent is the group amax
    rounded up at the third mantissa bit, minus two, clamped to [-127, 127];
    values round to nearest even E2M1 and saturate at 6.
    """
    amax = gl.max(gl.max(gl.abs(vals), 2), 1)
    amax = (
        (amax.to(gl.int32, bitcast=True) + 0x200000).to(gl.uint32, bitcast=True)
        & 0xFF800000
    ).to(gl.float32, bitcast=True)
    e = gl.minimum(gl.maximum(gl.floor(gl.log2(amax)) - 2, -127.0), 127.0)
    qx = (vals * gl.exp2(-e)[:, None, None]).to(gl.uint32, bitcast=True)
    sign = qx & 0x80000000
    qx = qx ^ sign
    qf = qx.to(gl.float32, bitcast=True)
    saturate = qf >= 6.0
    denormal = (not saturate) & (qf < 1.0)
    normal = not (saturate | denormal)
    sub = ((qf + 4194304.0).to(gl.uint32, bitcast=True) - (149 << 23)) & 0xFF
    nor = ((qx + 0xC11FFFFF + ((qx >> 22) & 1)) >> 22) & 0xFF
    code = gl.where(normal, nor, gl.where(denormal, sub, 7)) | (sign >> 28)
    shift = gl.arange(0, 8, gl.SliceLayout(0, gl.SliceLayout(1, vals.type.layout)))
    words = gl.sum((code & 0xF) << (shift * 4)[None, None, :], 2)
    return words.to(gl.int32, bitcast=True), (e + 127.0).to(gl.int32)


@aggregate
class Activation:
    """One CTA's LDS copy of the MXFP4 activations of a launch's rows,
    expanded to int8 once (as the decode GEMM's unpacked mode does).

    ``lo`` and ``hi`` hold the low and high nibbles of each packed word as
    four int8 values, chunk-major: ``[chunks, ROWS_P, CHUNK_GROUPS, 4]``
    int32, so one chunk of every row is one load; ``scales`` holds the
    UE8M0 exponents as ``[chunks, ROWS_P, CHUNK_GROUPS]``. Chunks below
    ``NA`` live in the head buffers, the rest in the ``tail_*`` buffers
    (power-of-two buffers: 17 chunks take 16 + 1, not 32).
    """

    lo: gl.shared_memory_descriptor
    hi: gl.shared_memory_descriptor
    scales: gl.shared_memory_descriptor
    tail_lo: gl.shared_memory_descriptor
    tail_hi: gl.shared_memory_descriptor
    tail_scales: gl.shared_memory_descriptor
    NA: gl.constexpr

    @gluon.constexpr_function
    def __init__(self, lo, hi, scales, tail_lo, tail_hi, tail_scales, NA):
        self.lo = lo
        self.hi = hi
        self.scales = scales
        self.tail_lo = tail_lo
        self.tail_hi = tail_hi
        self.tail_scales = tail_scales
        self.NA = gl.constexpr(NA)

    @gluon.jit
    def chunk(self, base, layout: gl.constexpr, scale_layout: gl.constexpr):
        """Chunk ``base // CHUNK_GROUPS`` (a head chunk) of every row: (lo,
        hi, scales) as ``[ROWS_P, CHUNK_GROUPS, 4]`` int8x4 words and
        ``[ROWS_P, CHUNK_GROUPS]`` exponents."""
        index = base // CHUNK_GROUPS
        lo = self.lo.index(index).load(layout)
        hi = self.hi.index(index).load(layout)
        scales = self.scales.index(index).load(scale_layout)
        return lo.to(gl.uint32), hi.to(gl.uint32), scales

    @gluon.jit
    def tail_chunk(self, base, layout: gl.constexpr, scale_layout: gl.constexpr):
        """:meth:`chunk` for a chunk past ``NA``."""
        index = base // CHUNK_GROUPS - self.NA
        lo = self.tail_lo.index(index).load(layout)
        hi = self.tail_hi.index(index).load(layout)
        scales = self.tail_scales.index(index).load(scale_layout)
        return lo.to(gl.uint32), hi.to(gl.uint32), scales

    @gluon.jit
    def store(self, row, chunk: gl.constexpr, words, scales):
        """Expand ``[n, CHUNK_GROUPS, 4]`` packed words and store them with
        their ``[n, CHUNK_GROUPS]`` scales as chunks ``chunk ..`` of row
        ``row`` (within one buffer)."""
        n: gl.constexpr = words.shape[0]
        lo, hi = unpack(words.to(gl.uint32))
        lo = gl.reshape(lo.to(gl.int32, bitcast=True), [n, 1, CHUNK_GROUPS, 4])
        hi = gl.reshape(hi.to(gl.int32, bitcast=True), [n, 1, CHUNK_GROUPS, 4])
        scales = gl.reshape(scales, [n, 1, CHUNK_GROUPS])
        if chunk < self.NA:
            _store_rows(self.lo, chunk, row, lo)
            _store_rows(self.hi, chunk, row, hi)
            _store_rows(self.scales, chunk, row, scales)
        else:
            _store_rows(self.tail_lo, chunk - self.NA, row, lo)
            _store_rows(self.tail_hi, chunk - self.NA, row, hi)
            _store_rows(self.tail_scales, chunk - self.NA, row, scales)


@gluon.jit
def _store_rows(buffer, chunk: gl.constexpr, row, value):
    """Store ``value`` (``[n, 1, ...]``) as chunks ``chunk ..`` of row ``row``."""
    n: gl.constexpr = value.shape[0]
    _full_rank(buffer).slice(chunk, n).slice(row, 1, dim=1).store(value)


@gluon.jit
def _full_rank(buffer):
    """``buffer`` (row-major, chunk layout of one rank less) as a row-major
    buffer of its full rank, for stores that span chunks."""
    order: gl.constexpr = list(range(len(buffer.shape) - 1, -1, -1))
    return buffer.reinterpret(
        buffer.dtype, buffer.shape, gl.SwizzledSharedLayout(1, 1, 1, order)
    )


@gluon.constexpr_function
def _pow2(n):
    return 1 << max(n - 1, 0).bit_length()


@gluon.constexpr_function
def _head_chunks(chunks, rows):
    """Chunks of the head buffer: the power of two at or above ``chunks``
    when that fits (one row, or little waste), else the one below (the rest
    go to the tail buffer)."""
    up = _pow2(chunks)
    return up if rows == 1 or up - chunks <= 4 else up // 2


@gluon.jit
def allocate_activation(ROWS: gl.constexpr, K: gl.constexpr):
    """LDS for ``ROWS`` MXFP4 activations of up to ``K`` values."""
    G: gl.constexpr = K // 32
    chunks: gl.constexpr = (G + CHUNK_GROUPS - 1) // CHUNK_GROUPS
    NA: gl.constexpr = _head_chunks(chunks, ROWS)
    NB: gl.constexpr = _pow2(chunks - NA) if chunks > NA else 1
    RP: gl.constexpr = _pow2(ROWS)
    # Layouts of one chunk: the leading (chunk) dimension is indexed.
    w4: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [2, 1, 0])
    s3: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    return Activation(
        gl.allocate_shared_memory(gl.int32, [NA, RP, CHUNK_GROUPS, 4], w4),
        gl.allocate_shared_memory(gl.int32, [NA, RP, CHUNK_GROUPS, 4], w4),
        gl.allocate_shared_memory(gl.int32, [NA, RP, CHUNK_GROUPS], s3),
        gl.allocate_shared_memory(gl.int32, [NB, RP, CHUNK_GROUPS, 4], w4),
        gl.allocate_shared_memory(gl.int32, [NB, RP, CHUNK_GROUPS, 4], w4),
        gl.allocate_shared_memory(gl.int32, [NB, RP, CHUNK_GROUPS], s3),
        NA,
    )


@gluon.constexpr_function
def _load_steps(chunks, num_warps, NA):
    """``(first chunk, chunks)`` steps that cover ``chunks`` chunks, each a
    power of two of at most ``num_warps`` chunks within one LDS buffer."""
    steps, c = [], 0
    while c < chunks:
        limit = min(num_warps, chunks - c, NA - c if c < NA else num_warps)
        n = 1 << (limit.bit_length() - 1)
        steps.append((c, n))
        c += n
    return tuple(steps)


@gluon.jit
def _load_chunks(
    mb,
    region: gl.constexpr,
    act,
    row,
    K: gl.constexpr,
    c0: gl.constexpr,
    n: gl.constexpr,
):
    """Poll chunks ``c0 .. c0 + n`` of an activation into row ``row`` of ``act``."""
    G: gl.constexpr = K // 32
    g0: gl.constexpr = c0 * CHUNK_GROUPS
    flat = gl.arange(
        0, 4 * n * CHUNK_GROUPS, gl.BlockedLayout([4], [32], [gl.num_warps()], [0])
    )
    group = gl.arange(0, n * CHUNK_GROUPS, mailbox.lane_layout(gl.num_warps()))
    words = mb.poll(region, gl.minimum(4 * g0 + flat, 4 * G - 1))
    scales = mb.poll(region, K // 8 + gl.minimum(g0 + group, G - 1))
    act.store(
        row,
        c0,
        gl.reshape(words, [n, CHUNK_GROUPS, 4]),
        gl.reshape(scales, [n, CHUNK_GROUPS]),
    )


@gluon.jit
def _chunk_pairs(
    mb, region: gl.constexpr, K: gl.constexpr, c0: gl.constexpr, n: gl.constexpr
):
    """One relaxed read of the pairs of chunks ``c0 .. c0 + n`` of an
    activation: (packed words, scales)."""
    G: gl.constexpr = K // 32
    g0: gl.constexpr = c0 * CHUNK_GROUPS
    flat = gl.arange(
        0, 4 * n * CHUNK_GROUPS, gl.BlockedLayout([4], [32], [gl.num_warps()], [0])
    )
    group = gl.arange(0, n * CHUNK_GROUPS, mailbox.lane_layout(gl.num_warps()))
    at = mb.scratch + schedule.region(mb.plan, region)
    words = gl.atomic_load(
        at + gl.minimum(4 * g0 + flat, 4 * G - 1), sem="relaxed", scope="gpu"
    )
    scales = gl.atomic_load(
        at + K // 8 + gl.minimum(g0 + group, G - 1), sem="relaxed", scope="gpu"
    )
    return words, scales


@gluon.jit
def _load_two(mb, region: gl.constexpr, act, row, K: gl.constexpr, steps: gl.constexpr):
    """:func:`_load_chunks` for two steps in one round trip: every read
    issues before any is checked."""
    expected = mb.tag.to(gl.int64) & 0xFFFFFFFF
    a, sa = _chunk_pairs(mb, region, K, steps[0][0], steps[0][1])
    b, sb = _chunk_pairs(mb, region, K, steps[1][0], steps[1][1])
    retries = 0
    while (
        mailbox._stale(a, expected)
        + mailbox._stale(sa, expected)
        + mailbox._stale(b, expected)
        + mailbox._stale(sb, expected)
    ) > 0:
        gl.inline_asm("s_sleep 32")
        retries += 1
        if retries > mailbox.MAX_RETRIES:
            gl.inline_asm("s_trap 2")
        a, sa = _chunk_pairs(mb, region, K, steps[0][0], steps[0][1])
        b, sb = _chunk_pairs(mb, region, K, steps[1][0], steps[1][1])
    act.store(
        row,
        steps[0][0],
        gl.reshape((a & 0xFFFFFFFF).to(gl.int32), [steps[0][1], CHUNK_GROUPS, 4]),
        gl.reshape((sa & 0xFFFFFFFF).to(gl.int32), [steps[0][1], CHUNK_GROUPS]),
    )
    act.store(
        row,
        steps[1][0],
        gl.reshape((b & 0xFFFFFFFF).to(gl.int32), [steps[1][1], CHUNK_GROUPS, 4]),
        gl.reshape((sb & 0xFFFFFFFF).to(gl.int32), [steps[1][1], CHUNK_GROUPS]),
    )


@gluon.jit
def load_activation(mb, region: gl.constexpr, act, K: gl.constexpr):
    """Poll every row's MXFP4 activation in ``region`` into ``act``.

    Every thread of the CTA must call it. It starts and ends with a CTA
    barrier, so it may replace the activation of the previous stage.
    """
    gl.barrier()
    G: gl.constexpr = K // 32
    NW: gl.constexpr = gl.num_warps()
    steps: gl.constexpr = _load_steps(
        (G + CHUNK_GROUPS - 1) // CHUNK_GROUPS, NW, act.NA
    )
    for r in gl.static_range(schedule.rows(mb.plan)):
        row = mb.row(r)
        if len(steps) == 2:
            _load_two(row, region, act, r, K, steps)
        else:
            for i in gl.static_range(len(steps)):
                _load_chunks(row, region, act, r, K, steps[i][0], steps[i][1])
    gl.barrier()


@gluon.jit
def put_mxfp4(mb, region: gl.constexpr, task, y, N: gl.constexpr, ctx, row):
    """Epilogue: publish a task's 32 BF16-rounded rows as one MXFP4 group of
    ``region`` (an activation of ``N`` values, :func:`region_pairs`)."""
    # One value per lane: a warp quantizes the group once.
    QL: gl.constexpr = gl.BlockedLayout(
        [1, 1, 1], [1, 4, 8], [gl.num_warps(), 1, 1], [2, 1, 0]
    )
    q_words, q_scale = quantize(
        gl.convert_layout(gl.reshape(y.to(gl.float32), [1, 4, 8]), QL)
    )
    group = gl.arange(0, 1, gl.SliceLayout(1, gl.SliceLayout(2, QL)))
    index = gl.arange(0, 4, gl.SliceLayout(0, gl.SliceLayout(2, QL)))
    mb.put(region, (task + group)[:, None] * 4 + index[None, :], q_words)
    mb.put(region, N // 8 + task + group, q_scale)


@gluon.jit
def put_row_bf16(mb, region: gl.constexpr, task, y, N: gl.constexpr, ctx, row):
    """Epilogue: store a task's 32 BF16 rows to row ``row`` of the
    ``[rows, N]`` buffer ``ctx[0]`` and
    publish the task's flag in ``region`` with release semantics (a reader
    polls the flags with ``sem="acquire"``, then loads the row; see
    ``norm.load_row``)."""
    L: gl.constexpr = gl.BlockedLayout([1], [32], [gl.num_warps()], [0])
    out = ctx[0] + row * N + task * 32
    gl.store(out + gl.arange(0, 32, L), gl.convert_layout(y, L))
    gl.barrier()
    one = gl.arange(0, 1, L)
    mb.put(region, task + one, one, sem="release")


@gluon.jit
def store_bf16(mb, region: gl.constexpr, task, y, N: gl.constexpr, ctx, row):
    """Epilogue: store a task's 32 BF16 rows to row ``row`` of the global
    ``[rows, N]`` ``ctx[0]``."""
    L: gl.constexpr = gl.BlockedLayout([1], [32], [gl.num_warps()], [0])
    out = ctx[0] + row * N + task * 32
    gl.store(out + gl.arange(0, 32, L), gl.convert_layout(y, L))


@gluon.jit
def put_swiglu_mxfp4(mb, region: gl.constexpr, task, y, N: gl.constexpr, ctx, row):
    """Epilogue of a ``PAIR`` GEMV: ``silu(gate) * up`` of the task's BF16 gate
    and up rows (the ``silu_and_mul`` order), rounded to BF16 and published
    as one MXFP4 group (:func:`put_mxfp4`)."""
    gate, up = gl.split(gl.permute(gl.reshape(y.to(gl.float32), [2, 32]), [1, 0]))
    out = (gate * (1.0 / (1.0 + gl.exp(-gate))) * up).to(gl.bfloat16)
    put_mxfp4(mb, region, task, out, N, ctx, row)


@gluon.jit
def warm(W, sink, N: gl.constexpr, K: gl.constexpr):
    """Read one 32-row task of this CTA of the next launch's GEMV (``W``,
    ``[N, K/8]`` int32) into the memory-side cache, so it streams from cache.

    A launch's CTAs ``i`` and ``i + grid / 2`` share a WGP, and the first
    one's waves win the WGP's ALUs. The first CTA reads its first task, the
    second its second task: were both tasks cached at once, the second CTA
    would crawl through its cached task while the first already streams.
    The XOR of the words goes to ``sink`` only in the unlikely case that it
    equals ``sink[1]``, which keeps the loads alive (the store is harmless
    either way)."""
    L: gl.constexpr = gl.BlockedLayout([1, 4], [1, 32], [gl.num_warps(), 1], [1, 0])
    r = gl.arange(0, TASK_ROWS, gl.SliceLayout(1, L))
    words = gl.arange(0, 128, gl.SliceLayout(0, L))
    acc = gl.zeros([TASK_ROWS, 128], gl.int32, L)
    second = gl.program_id(0) // (gl.num_programs(0) // 2)
    task = gl.program_id(0) + second * gl.num_programs(0)
    rows = gl.minimum(task * TASK_ROWS + r, N - 1).to(gl.int64)
    for base in range(0, K // 8, 128):
        acc ^= gl.load(
            W + rows[:, None] * (K // 8) + gl.minimum(base + words, K // 8 - 1)[None, :]
        )
    total = gl.sum(gl.sum(acc, 1), 0)
    gl.store(
        sink + gl.arange(0, 1, gl.SliceLayout(1, L)),
        total + gl.zeros([1], gl.int32, gl.SliceLayout(1, L)),
        mask=total == gl.load(sink + 1),
    )


@gluon.constexpr_function
def _gemv_layout(rows, num_warps):
    """``[ROWS_P, R, CHUNK_GROUPS, 4]``: activation rows per thread, weight
    rows over warps, a lane per group, a group's four words per thread."""
    return gl.BlockedLayout(
        [rows, 1, 1, 4], [1, 1, 32, 1], [1, num_warps, 1, 1], [3, 2, 1, 0]
    )


@gluon.jit
def _task_rows(
    task, N: gl.constexpr, R: gl.constexpr, PAIR: gl.constexpr, layout: gl.constexpr
):
    """Weight rows of 32-row task ``task`` (and its up rows with ``PAIR``)."""
    r = gl.arange(0, R, layout)
    half = r // TASK_ROWS * PAIR + r % TASK_ROWS
    return (gl.minimum(task * TASK_ROWS, N - TASK_ROWS) + half).to(gl.int64)


@gluon.jit
def _words(layout: gl.constexpr):
    """``[CHUNK_GROUPS, 4]`` word offsets of a chunk in ``layout``."""
    return (
        gl.arange(0, CHUNK_GROUPS, gl.SliceLayout(1, layout))[:, None] * 4
        + gl.arange(0, 4, gl.SliceLayout(0, layout))[None, :]
    )


@gluon.jit
def gemv_first(
    mb,
    stage: gl.constexpr,
    W,
    WS,
    N: gl.constexpr,
    K: gl.constexpr,
    PAIR: gl.constexpr = 0,
):
    """Issue the loads of this CTA's first chunk of stage ``stage``'s weights
    (``first`` of :func:`gemv`). The weights need no mailbox input, so a
    caller issues them before it polls or normalizes the stage's input."""
    G: gl.constexpr = K // 32
    L: gl.constexpr = _gemv_layout(_pow2(schedule.rows(mb.plan)), gl.num_warps())
    WL: gl.constexpr = gl.SliceLayout(0, L)
    SL: gl.constexpr = gl.SliceLayout(2, WL)
    R: gl.constexpr = 2 * TASK_ROWS if PAIR else TASK_ROWS
    task, _ = schedule.stage_rounds(mb.plan, stage)
    rows = _task_rows(task, N, R, PAIR, gl.SliceLayout(1, SL))
    groups = gl.arange(0, CHUNK_GROUPS, gl.SliceLayout(0, SL))
    packed = gl.load(
        W + rows[:, None, None] * (K // 8) + _words(gl.SliceLayout(0, WL))[None, :, :]
    )
    ws = gl.load(WS + rows[:, None] * G + groups[None, :])
    return packed, ws


@gluon.jit
def _gemv_step(
    acc,
    a,
    packed,
    ws,
    base,
    task,
    rows,
    W,
    WS,
    N: gl.constexpr,
    K: gl.constexpr,
    PAIR: gl.constexpr,
    words,
    groups,
    UNPACK: gl.constexpr,
):
    """One chunk of a task: issue the next chunk's weight loads (or the next
    task's first chunk's), then add this chunk's dot products to ``acc``."""
    G: gl.constexpr = K // 32
    R: gl.constexpr = acc.shape[1]
    G_ = gl.num_programs(0)
    last = base + CHUNK_GROUPS >= G
    nbase = gl.where(last, 0, base + CHUNK_GROUPS)
    nrows = gl.where(last, _task_rows(task + G_, N, R, PAIR, rows.type.layout), rows)
    nwords = gl.minimum(nbase * 4 + words, 4 * G - 1)
    packed_n = gl.load(W + nrows[:, None, None] * (K // 8) + nwords[None, :, :])
    ws_n = gl.load(WS + nrows[:, None] * G + gl.minimum(nbase + groups, G - 1)[None, :])
    a0, a1, a_scale = a
    w0, w1 = UNPACK(packed.to(gl.uint32))
    dot32 = gl.sum(_dot8(a0[:, None, :, :], a1[:, None, :, :], w0[None], w1[None]), 3)
    value_layout: gl.constexpr = dot32.type.layout
    # The 2x of both operands is removed with the -2 in the bias.
    value = gl.inline_asm_elementwise(
        "v_ldexp_f32 $0, $1, $2;",
        constraints="=v,v,v",
        args=[
            dot32.to(gl.float32),
            gl.expand_dims(a_scale, 1)
            + gl.convert_layout(ws.to(gl.int32), gl.SliceLayout(0, value_layout))[None]
            - 256,
        ],
        dtype=gl.float32,
        is_pure=True,
        pack=1,
    )
    valid = gl.convert_layout(
        (base + groups < G)[None, :], gl.SliceLayout(0, value_layout)
    )
    acc += gl.where(valid[None], value, 0.0)
    return acc, packed_n, ws_n


@gluon.jit
def gemv(
    mb,
    stage: gl.constexpr,
    act,
    W,
    WS,
    N: gl.constexpr,
    K: gl.constexpr,
    epilogue: gl.constexpr,
    region: gl.constexpr,
    ctx,
    PAIR: gl.constexpr = 0,
    first=None,
    UNPACK: gl.constexpr = unpack,
):
    """This CTA's tasks of stage ``stage``: ``y = x @ W.T`` for every row of
    the launch over 32-row tasks, so each weight streams once.

    Each task rounds each row's outputs to BF16 and calls
    ``epilogue(mb.row(r), region, task, y, N, ctx, r)``, for example
    :func:`put_mxfp4`. With ``PAIR``, task ``t`` also computes rows
    ``PAIR + 32 t ..`` (the up rows of a stacked ``[gate; up]`` weight) and
    ``y`` holds the 32 rows of each half (:func:`put_swiglu_mxfp4`).

    Args:
        act: The stage's input, already in LDS (:func:`load_activation`).
        W: ``[N, K/8]`` int32 view of the packed E2M1 weight.
        WS: ``[N, K/32]`` UE8M0 weight scales.
        ctx: The epilogue's operands.
        first: :func:`gemv_first`'s loads, when the caller issued them.
        UNPACK: The weight decode, :func:`unpack` or ``unpack_select``.
    """
    G: gl.constexpr = K // 32
    ROWS: gl.constexpr = schedule.rows(mb.plan)
    RP: gl.constexpr = _pow2(ROWS)
    L: gl.constexpr = _gemv_layout(RP, gl.num_warps())
    WL: gl.constexpr = gl.SliceLayout(0, L)
    AL: gl.constexpr = gl.SliceLayout(1, L)
    YL: gl.constexpr = gl.SliceLayout(3, L)
    SL: gl.constexpr = gl.SliceLayout(2, WL)
    RSL: gl.constexpr = gl.SliceLayout(1, SL)
    words = _words(gl.SliceLayout(0, WL))
    groups = gl.arange(0, CHUNK_GROUPS, gl.SliceLayout(0, SL))
    R: gl.constexpr = 2 * TASK_ROWS if PAIR else TASK_ROWS
    a_rows = gl.arange(0, RP, gl.SliceLayout(1, gl.SliceLayout(2, YL)))
    task, rounds = schedule.stage_rounds(mb.plan, stage)
    G_: gl.constexpr = schedule.grid(mb.plan)
    rows = _task_rows(task, N, R, PAIR, RSL)
    if first is None:
        first = gemv_first(mb, stage, W, WS, N, K, PAIR)
    packed, ws = first
    # Chunks past the head buffer (``act.NA``) read the tail buffer.
    GH: gl.constexpr = G if G < act.NA * CHUNK_GROUPS else act.NA * CHUNK_GROUPS
    for i in range(rounds):
        acc = gl.zeros([RP, R, CHUNK_GROUPS], gl.float32, YL)
        for base in range(0, GH, CHUNK_GROUPS):
            a = act.chunk(base, AL, gl.SliceLayout(1, YL))
            acc, packed, ws = _gemv_step(
                acc,
                a,
                packed,
                ws,
                base,
                task,
                rows,
                W,
                WS,
                N,
                K,
                PAIR,
                words,
                groups,
                UNPACK,
            )
        for base in range(GH, G, CHUNK_GROUPS):
            a = act.tail_chunk(base, AL, gl.SliceLayout(1, YL))
            acc, packed, ws = _gemv_step(
                acc,
                a,
                packed,
                ws,
                base,
                task,
                rows,
                W,
                WS,
                N,
                K,
                PAIR,
                words,
                groups,
                UNPACK,
            )
        y = gl.sum(acc, 2)
        for row in gl.static_range(ROWS):
            y_row = gl.sum(gl.where((a_rows == row)[:, None], y, 0.0), 0)
            epilogue(mb.row(row), region, task, y_row.to(gl.bfloat16), N, ctx, row)
        task += G_
        rows = _task_rows(task, N, R, PAIR, RSL)


__all__ = [
    "Activation",
    "allocate_activation",
    "gemv",
    "gemv_first",
    "load_activation",
    "put_row_bf16",
    "put_mxfp4",
    "put_swiglu_mxfp4",
    "quantize",
    "region_pairs",
    "store_bf16",
    "unpack",
    "unpack_select",
    "warm",
]
