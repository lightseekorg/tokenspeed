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
"""The projections of the attention launch: the layer input to the core's query and the KV write.

* rms, one task: the input rows' reciprocal RMS.
* qa, ``3 x 82`` tasks: 32 columns of ``fused_qkv_a`` (FP8, block-128 scales)
  over a third of the hidden width. The input is the un-normed residual: a
  task scales its K slice by the input norm's weight and quantizes each group
  of 128 columns. The reciprocal RMS is a factor of the whole row, so later
  stages apply it.
* qb, ``4 x columns / span`` tasks: a K slice of 512 q latents, summed from the
  three qa slices, times the q norm's weight, in E4M3 groups of 128, times
  ``span`` columns of ``q_b`` (FP8, block-128 scales). The norms' reciprocal
  RMS stays out here too. The span is 128, or 64 where the grid has room: half
  the weights a CTA.
* kvn, a task a row: both latent norms of the row. It hands the q latent's
  factor to abs. The normed kv latent and its 64 position channels, which have
  no norm but turn to the row's position (RoPE over neighbouring pairs), go as
  E4M3 into the cache and to the core.
* abs, ``heads x 5`` tasks: a head's query columns, summed from the four qb
  slices and scaled, times 128 columns of ``w_kc`` (BF16). The last ``heads``
  tasks turn a head's 64 position channels and hand them over.

The regular path rounds the normed input and the normed q latent to BF16
before it quantizes them. These stages quantize the unrounded product, and the
partial sums between CTAs are BF16.

A wave issues one instruction at a time, and its CU's other waves share the
issue slots, so the stages keep the instructions and the LDS exchanges on the
critical path few: K is split over waves only where one wave cannot hold the
weights, and a split sum takes one exchange.
"""

from __future__ import annotations

from typing import Any, NamedTuple

from tokenspeed_kernel_amd import _extern
from tokenspeed_kernel_amd._triton import aggregate, gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.monokernel import schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5 import attn_words, dims, words
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage

cdna4 = gl.amd.cdna4

GROUP = gl.constexpr(128)  # columns of an activation scale and of a weight block
GROUP_WORDS = gl.constexpr(32)  # the group's BF16 words
KS = gl.constexpr(4)  # groups of a step: the waves that split K
BLOCK_M = gl.constexpr(16)  # rows of an MFMA
FP8_MAX = gl.constexpr(448.0)
AMAX_BITS = gl.constexpr(0x2EDBE6FF)  # 1e-10 as FP32 bits: the least group maximum

Q_LORA = gl.constexpr(2048)
KV_LORA = gl.constexpr(512)
KV_DIM = gl.constexpr(576)  # E4M3 bytes of a cached key: 512 latents, 64 channels
NOPE = gl.constexpr(192)  # a head's query columns without the position channels
HEAD_Q = gl.constexpr(256)  # q_b columns of a head

LATENTS = gl.constexpr(int(Q_LORA) + int(KV_DIM))  # columns of fused_qkv_a

QA_SLICES = gl.constexpr(3)
QA_SPAN = gl.constexpr(32)
QA_TILES = gl.constexpr(int(LATENTS) // int(QA_SPAN))
LAT_WORDS = gl.constexpr(int(LATENTS) // 4)  # words of a row's latents a slice
QB_SLICES = gl.constexpr(4)
ABS_TASKS = gl.constexpr(32)  # abs tasks with weights, for the latents of every head


def regions(d: dims.Dims) -> tuple[tuple[str, int], ...]:
    """Words of a row."""
    return (
        ("rx", 1),  # the input's reciprocal RMS, FP32
        # [qa slice][656] q and kv latents, BF16
        ("lat", int(QA_SLICES) * int(LAT_WORDS)),
        ("fq", 1),  # the factor of the q latent's partial products, FP32
        # [qb slice][head][64] query columns, BF16
        ("qp", int(QB_SLICES) * d.attn // 4),
        ("nkey", int(KV_DIM) // 8),  # the row's new cache key, E4M3, stored as it is
        ("nok", 1),  # a word once nkey has landed
        ("qry", d.heads * int(KV_DIM) // 8),  # [head][72] the core's query, E4M3
    )


@gluon.constexpr_function
def abs_tiles(d: dims.Dims) -> int:
    """Abs tasks of a head's latents."""
    return int(ABS_TASKS) // d.heads


def stages(
    d: dims.Dims, rows: int, base: dict[str, int], qb_tasks: int
) -> tuple[Stage, ...]:
    """``qb_tasks``: 4 K slices times the tiles of q_b's columns."""
    return (
        Stage("rms", 1, base["rms"], writes=("rx",)),
        Stage("qa", int(QA_SLICES) * int(QA_TILES), base["qa"], writes=("lat",)),
        Stage(
            "kvn",
            rows,
            base["kvn"],
            reads=("lat", "rx"),
            writes=("fq", "nkey", "nok"),
        ),
        Stage(
            "qb",
            qb_tasks,
            base["qb"],
            reads=("lat",),
            writes=("qp",),
        ),
        Stage(
            "abs",
            int(ABS_TASKS) + d.heads,
            base["abs"],
            reads=("qp", "fq"),
            writes=("qry",),
        ),
    )


@aggregate
class ProjOps:
    """Operands of the projections (global memory)."""

    x: gl.tensor  # BF16 [R, hidden] the layer input, not normed
    w_in: gl.tensor  # BF16 [hidden] the input norm's weight
    w_qkv: gl.tensor  # E4M3 [2688, hidden] fused_qkv_a
    s_qkv: gl.tensor  # FP32 [21, hidden / 128]
    w_qn: gl.tensor  # BF16 [2048] the q latent norm's weight
    w_kvn: gl.tensor  # BF16 [512] the kv latent norm's weight
    w_qb: gl.tensor  # E4M3 [heads x 256, 2048]
    s_qb: gl.tensor  # FP32 [heads x 2, 16]
    w_kc: gl.tensor  # BF16 [heads, 512, 192]
    kv: gl.tensor  # E4M3 [slots, 576] the layer's cache
    locs: gl.tensor  # int64 [R] the rows' cache slots
    positions: gl.tensor  # int64 [R] the rows' token positions
    cos_sin: gl.tensor  # FP32 [turns, 64] the rotary table: 32 cos, 32 sin
    kv_slots: gl.tensor  # int32: the cache's slots
    turns: gl.tensor  # int32: the rotary table's positions


class ProjTensors(NamedTuple):
    """The tensors of :class:`ProjOps` as a kernel's argument."""

    x: Any
    w_in: Any
    w_qkv: Any
    s_qkv: Any
    w_qn: Any
    w_kvn: Any
    w_qb: Any
    s_qb: Any
    w_kc: Any
    kv: Any
    locs: Any
    positions: Any
    cos_sin: Any


# Triton compiles a kernel anew for a pointer that is not aligned to 16 bytes.
# A batch's rows of these can start anywhere in a longer tensor. The cache keeps
# its alignment, which the loads into LDS need.
ProjTensors.__triton_do_not_specialize__ = ("locs", "positions")


@gluon.jit
def turn_of(ops, row):
    """The rotary table's index of token row ``row``. A padding row can have a
    position outside the table: it takes the nearest one inside."""
    position = gl.load(ops.positions + row).to(gl.int64)
    return gl.minimum(gl.maximum(position, 0), ops.turns.to(gl.int64) - 1)


# --- Rows in E4M3 groups -----------------------------------------------------


@gluon.constexpr_function
def group_layout(num_warps, groups, group_waves, rows, run):
    """``[groups, rows, 32 words]``: ``group_waves`` waves over the groups,
    the rest over the rows. A group spreads over as few lanes as fill the
    wave, but at least eight, for loads of 64 bytes: that keeps its maximum
    short.
    ``run`` is the number of consecutive words in a lane, at most two. With
    two, a plain load takes 16 bytes a lane. A poll loads one word at a time
    and needs a run of one, for loads that cover whole cache lines."""
    row_lanes = max(rows * group_waves // num_warps, 1)
    of_wave = row_lanes * (groups // group_waves)
    lane_words = min(max(64 // of_wave, 8), 32)
    return gl.BlockedLayout(
        [1, 1, min(run, 32 // lane_words)],
        [64 // (row_lanes * lane_words), row_lanes, lane_words],
        [group_waves, num_warps // group_waves, 1],
        [2, 1, 0],
    )


@gluon.jit
def group_index(layout: gl.constexpr, GROUPS: gl.constexpr, RP: gl.constexpr):
    """``(group, row, word)`` index tensors of ``[GROUPS, RP, 32]``."""
    g = gl.arange(0, GROUPS, gl.SliceLayout(1, gl.SliceLayout(2, layout)))
    r = gl.arange(0, RP, gl.SliceLayout(0, gl.SliceLayout(2, layout)))
    c = gl.arange(0, GROUP_WORDS, gl.SliceLayout(0, gl.SliceLayout(1, layout)))
    return g[:, None, None], r[None, :, None], c[None, None, :]


@gluon.jit
def quantize4(v):
    """The E4M3 codes ``[I, R, 128]`` and FP32 scales ``[I, R]`` of
    groups given as four tensors ``[I, R, 32]``
    (:func:`attn_words.unpack_bf16`)."""
    amax = gl.maximum(
        gl.maximum(gl.abs(v[0]), gl.abs(v[1])), gl.maximum(gl.abs(v[2]), gl.abs(v[3]))
    )
    # The bits of non-negative floats order as integers do, whose maximum
    # needs no NaN handling a step.
    bits = gl.max(amax.to(gl.int32, bitcast=True), axis=2)
    amax = gl.maximum(bits, AMAX_BITS).to(gl.float32, bitcast=True)
    inverse = _extern.hw_rcp(amax) * FP8_MAX
    # In the pairs that share a register, which one conversion takes.
    by = inverse[:, :, None]
    lo = gl.join(v[0] * by, v[1] * by).to(gl.float8e4nv)
    hi = gl.join(v[2] * by, v[3] * by).to(gl.float8e4nv)
    codes = gl.permute(gl.join(lo, hi), [0, 1, 2, 4, 3])
    I: gl.constexpr = codes.shape[0]
    R: gl.constexpr = codes.shape[1]
    N: gl.constexpr = codes.shape[2] * 4
    return gl.reshape(codes, [I, R, N]), amax * (1.0 / FP8_MAX)


@gluon.constexpr_function
def row_step(rows):
    """Rows of a part of the ``rows``. A tensor has a power of two of them:
    parts of two or four rows serve 6 and 12 without padding rows, whose
    instructions would cost as much as the others'."""
    return max(rows & -rows, 2)


@gluon.constexpr_function
def row_parts(rows):
    return -(-rows // row_step(rows))


@gluon.jit
def stage_rows(parts, GROUPS: gl.constexpr, RS: gl.constexpr):
    """Quantize rows, ``RS`` a part ``[GROUPS, RS, 32]`` (:func:`quantize4`),
    into LDS: the codes ``[GROUPS, BLOCK_M, 128]`` and the scales. A barrier
    must follow. The rows after the parts' stay unwritten: they only reach
    output rows that no one reads."""
    smem_a = gl.allocate_shared_memory(
        gl.float8e4nv,
        [GROUPS, BLOCK_M, GROUP],
        # Padded: the rows that an MFMA loads together would share banks.
        gl.PaddedSharedLayout.with_identity_for(
            [[GROUP, 16]], [GROUPS, BLOCK_M, GROUP], [2, 1, 0]
        ),
    )
    smem_s = gl.allocate_shared_memory(
        gl.float32, [GROUPS, BLOCK_M], gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0])
    )
    for p in gl.static_range(len(parts)):
        codes, scale = quantize4(parts[p])
        smem_a.slice(p * RS, RS, dim=1).store(codes)
        smem_s.slice(p * RS, RS, dim=1).store(scale)
    return smem_a, smem_s


# --- The FP8 product ---------------------------------------------------------


@gluon.constexpr_function
def fp8_mfma(num_warps, k_waves):
    """``[k_waves, BLOCK_M, columns]``: ``k_waves`` waves split K, the rest
    the columns."""
    return gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 128],
        transposed=True,
        warps_per_cta=[k_waves, 1, num_warps // k_waves],
    )


@gluon.jit
def fp8_weights(w_ptr, s_ptr, col0, k0, active, WIDTH: gl.constexpr, K: gl.constexpr, SPAN: gl.constexpr, LIVE: gl.constexpr, KW: gl.constexpr,):  # fmt: skip
    """The codes and block scales of columns ``[col0, col0 + LIVE)`` over
    ``[k0, k0 + K)``: a pair a step of ``KW`` groups. ``WIDTH`` is the
    weight's whole K. Columns past ``LIVE``, and every column of a task that
    is not ``active``, read zeros and no memory: a masked buffer load is out
    of bounds, and ``other=`` would only add a select that waits for it."""
    NW: gl.constexpr = gl.num_warps()
    mfma: gl.constexpr = fp8_mfma(NW, KW)
    dot_b: gl.constexpr = gl.DotOperandLayout(1, mfma, 32)
    bs_l: gl.constexpr = gl.SliceLayout(1, mfma)
    STEPS: gl.constexpr = K // (KW * GROUP)
    gl.static_assert(STEPS * KW * GROUP == K, "K is whole steps")
    s = gl.arange(0, KW, gl.SliceLayout(1, gl.SliceLayout(2, dot_b)))
    k = gl.arange(0, GROUP, gl.SliceLayout(0, gl.SliceLayout(2, dot_b)))
    n = gl.arange(0, SPAN, gl.SliceLayout(0, gl.SliceLayout(1, dot_b)))
    offs = (n * WIDTH)[None, None, :] + (s * GROUP)[:, None, None] + k[None, :, None]
    offs = gl.max_contiguous(gl.multiple_of(offs, [1, 16, 1]), [1, 16, 1])
    ss = gl.arange(0, KW, gl.SliceLayout(1, bs_l))
    sn = gl.arange(0, SPAN, gl.SliceLayout(0, bs_l))
    s_offs = ((col0 + sn) // GROUP * (WIDTH // GROUP))[None, :] + ss[:, None]
    # In int64: the row offset of a wide weight passes an int32 byte offset.
    w0 = w_ptr + (col0.to(gl.int64) * WIDTH + k0)
    s0 = s_ptr + k0 // GROUP
    ws = ()
    for i in gl.static_range(STEPS):
        ws += (
            (
                cdna4.buffer_load(
                    w0 + i * (KW * GROUP), offs, mask=((n < LIVE) & active)[None, None, :],
                    cache=".cg",
                ),
                cdna4.buffer_load(
                    s0 + i * KW, s_offs, mask=((sn < LIVE) & active)[None, :],
                    cache=".cg",
                ),
            ),
        )  # fmt: skip
    return ws


@gluon.jit
def no_fp8_weights(K: gl.constexpr, SPAN: gl.constexpr, KW: gl.constexpr):
    """Zeros in the form of :func:`fp8_weights`, for a branch that loads the
    weights elsewhere or not at all."""
    mfma: gl.constexpr = fp8_mfma(gl.num_warps(), KW)
    dot_b: gl.constexpr = gl.DotOperandLayout(1, mfma, 32)
    ws = ()
    for i in gl.static_range(K // (KW * GROUP)):
        codes = gl.zeros([KW, GROUP, SPAN], gl.float8e4nv, dot_b)
        ws += ((codes, gl.zeros([KW, SPAN], gl.float32, gl.SliceLayout(1, mfma))),)
    return ws


@gluon.jit
def fp8_product(staged, ws, SPAN: gl.constexpr, KW: gl.constexpr):
    """``[KW, BLOCK_M, SPAN]`` FP32: the staged rows times the weights ``ws``,
    a partial sum a K wave."""
    NW: gl.constexpr = gl.num_warps()
    mfma: gl.constexpr = fp8_mfma(NW, KW)
    dot_a: gl.constexpr = gl.DotOperandLayout(0, mfma, 32)
    as_l: gl.constexpr = gl.SliceLayout(2, mfma)
    acc = gl.zeros((KW, BLOCK_M, SPAN), gl.float32, mfma)
    for i in gl.static_range(len(ws)):
        a = staged[0].slice(i * KW, KW, dim=0).load(dot_a)
        a_s = staged[1].slice(i * KW, KW, dim=0).load(as_l)
        partial = cdna4.mfma_scaled(
            a, None, "e4m3", ws[i][0], None, "e4m3",
            gl.zeros((KW, BLOCK_M, SPAN), gl.float32, mfma),
        )  # fmt: skip
        acc = gl.fma(partial * a_s[:, :, None], ws[i][1][:, None, :], acc)
    return acc


@gluon.jit
def sum_slices(acc, RP: gl.constexpr):
    """Rows ``< RP`` of the K waves' partial sums ``acc [KW, BLOCK_M, N]``
    added up in every wave: ``[RP, N]`` in :func:`attn_words.wave_copy`."""
    KW: gl.constexpr = acc.shape[0]
    N: gl.constexpr = acc.shape[2]
    lay: gl.constexpr = attn_words.wave_copy(RP, N, 4)
    smem = gl.allocate_shared_memory(
        gl.float32,
        [KW * BLOCK_M, N],
        gl.PaddedSharedLayout.with_identity_for([[N, 4]], [KW * BLOCK_M, N], [1, 0]),
    )
    smem.store(gl.reshape(acc, [KW * BLOCK_M, N]))
    gl.barrier()
    total = smem.slice(0, RP, dim=0).load(lay)
    for s in gl.static_range(KW - 1):
        total += smem.slice((s + 1) * BLOCK_M, RP, dim=0).load(lay)
    return total


# --- The BF16 product --------------------------------------------------------


@gluon.constexpr_function
def bf16_mfma(num_warps, k_waves):
    return gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[k_waves, 1, num_warps // k_waves],
    )


@gluon.jit
def bf16_weights(w_ptr, col0, active, WIDTH: gl.constexpr, SPAN: gl.constexpr, KW: gl.constexpr, CACHE: gl.constexpr):  # fmt: skip
    """BF16 columns ``[col0, col0 + SPAN)`` of ``w_ptr [columns, WIDTH]``:
    K wave ``s`` takes its ``WIDTH / KW`` in steps of 32. A task that is not
    ``active`` reads zeros and no memory. ``CACHE``: ``".cg"`` streams weights
    that one CTA reads past the caches; "" keeps those that several read."""
    NW: gl.constexpr = gl.num_warps()
    dot_b: gl.constexpr = gl.DotOperandLayout(1, bf16_mfma(NW, KW), 8)
    EACH: gl.constexpr = WIDTH // KW
    s = gl.arange(0, KW, gl.SliceLayout(1, gl.SliceLayout(2, dot_b)))
    k = gl.arange(0, 32, gl.SliceLayout(0, gl.SliceLayout(2, dot_b)))
    n = gl.arange(0, SPAN, gl.SliceLayout(0, gl.SliceLayout(1, dot_b)))
    offs = (n * WIDTH)[None, None, :] + (s * EACH)[:, None, None] + k[None, :, None]
    offs = gl.max_contiguous(gl.multiple_of(offs, [1, 8, 1]), [1, 8, 1])
    w0 = w_ptr + col0.to(gl.int64) * WIDTH
    ws = ()
    for i in gl.static_range(EACH // 32):
        ws += (
            cdna4.buffer_load(
                w0 + i * 32, offs, mask=((n >= 0) & active)[None, None, :],
                cache=CACHE,
            ),
        )  # fmt: skip
    return ws


@gluon.jit
def bf16_buffer(KW: gl.constexpr, K: gl.constexpr):
    """LDS for BF16 rows ``[KW, BLOCK_M, K]``, padded so that an MFMA's rows
    fall in different banks."""
    return gl.allocate_shared_memory(
        gl.bfloat16,
        [KW, BLOCK_M, K],
        gl.PaddedSharedLayout.with_identity_for([[K, 8]], [KW, BLOCK_M, K], [2, 1, 0]),
    )


@gluon.jit
def bf16_product(buf, ws, SPAN: gl.constexpr, KW: gl.constexpr):
    """``[KW, BLOCK_M, SPAN]`` FP32: the staged rows times the weights ``ws``,
    a partial sum a K wave."""
    NW: gl.constexpr = gl.num_warps()
    mfma: gl.constexpr = bf16_mfma(NW, KW)
    dot_a: gl.constexpr = gl.DotOperandLayout(0, mfma, 8)
    acc = gl.zeros((KW, BLOCK_M, SPAN), gl.float32, mfma)
    for i in gl.static_range(len(ws)):
        acc = cdna4.mfma(buf.slice(i * 32, 32, dim=2).load(dot_a), ws[i], acc)
    return acc


@gluon.jit
def as_words(ptr):
    """A contiguous BF16 or E4M3 tensor's pointer, 64 bits at a time."""
    return ptr.to(gl.pointer_type(gl.int64), bitcast=True)


@gluon.jit
def rotate(x, y, cos, sin):
    """The rotated pairs of channels ``(x, y)``, BF16 or FP32, in FP32. The
    products and their order are the regular prologue's."""
    x = x.to(gl.float32)
    y = y.to(gl.float32)
    return gl.fma(x, cos, -y * sin), gl.fma(y, cos, x * sin)


# --- Stages ------------------------------------------------------------------


@gluon.jit
def rms_stage(mb, local, ops, EPS: gl.constexpr, STAGE: gl.constexpr):
    """The input rows' ``rsqrt(mean square + eps)``."""
    mb.stamp(STAGE, trace.START)
    P: gl.constexpr = mb.plan
    R: gl.constexpr = schedule.rows(P)
    RP: gl.constexpr = triton.next_power_of_2(R)
    H: gl.constexpr = schedule.dims(P).hidden
    NW: gl.constexpr = gl.num_warps()
    PART: gl.constexpr = H // QA_SLICES // 4
    lay: gl.constexpr = gl.BlockedLayout([1, 2], [1, 64], [1, NW], [1, 0])
    r = gl.arange(0, RP, gl.SliceLayout(1, lay))
    c = gl.arange(0, PART, gl.SliceLayout(0, lay))
    total = gl.zeros([RP, PART], gl.float32, lay)
    xs = ()
    for s in gl.static_range(QA_SLICES):
        at = (r * (H // 4))[:, None] + c[None, :]
        xs += (
            cdna4.buffer_load(as_words(ops.x) + s * PART, at, mask=(r < R)[:, None]),
        )
    for s in gl.static_range(QA_SLICES):
        v = attn_words.unpack_bf16(xs[s])
        for j in gl.static_range(4):
            total = gl.fma(v[j], v[j], total)
    rx = gl.rsqrt(gl.sum(total, axis=1) / H + EPS)
    m = gl.arange(0, RP, rx.type.layout)
    local.store(
        local.at(P, "rx", m, 0), attn_words.pack_f32(rx, gl.zeros_like(rx)), m < R
    )
    mb.stamp(STAGE, trace.END)


@gluon.jit
def qa_weights(task, active, ops, P: gl.constexpr):
    H: gl.constexpr = schedule.dims(P).hidden
    K: gl.constexpr = H // QA_SLICES
    return fp8_weights(
        ops.w_qkv, ops.s_qkv, task % QA_TILES * QA_SPAN, task // QA_TILES * K, active,
        H, K, QA_SPAN, QA_SPAN, KS,
    )  # fmt: skip


@gluon.jit
def qa_rows(task, active, ops, P: gl.constexpr):
    """A qa task's input words, a tensor a part of the rows, and norm weight
    words. A CTA that is not ``active`` reads no memory: its columns lie past
    the end of both."""
    R: gl.constexpr = schedule.rows(P)
    RS: gl.constexpr = row_step(R)
    H: gl.constexpr = schedule.dims(P).hidden
    K: gl.constexpr = H // QA_SLICES
    lay: gl.constexpr = group_layout(gl.num_warps(), K // GROUP, 2 * KS, RS, 2)
    group, r, c = group_index(lay, K // GROUP, RS)
    k0 = task // QA_TILES * K
    cols = group * GROUP_WORDS + c
    x = ()
    for p in gl.static_range(row_parts(R)):
        row = p * RS + r
        x += (
            cdna4.buffer_load(
                as_words(ops.x + k0), row * (H // 4) + cols, mask=(row < R) & active
            ),
        )
    n = cdna4.buffer_load(as_words(ops.w_in + k0), cols, mask=(c >= 0) & active)
    return x, n


@gluon.jit
def qa_stage(mb, local, task, rows, ws, STAGE: gl.constexpr):
    """Columns ``32 t ..`` of the q and kv latents over the input's K slice
    ``task / 82``."""
    mb.stamp(STAGE, trace.START)
    P: gl.constexpr = mb.plan
    R: gl.constexpr = schedule.rows(P)
    RP: gl.constexpr = triton.next_power_of_2(R)
    GROUPS: gl.constexpr = schedule.dims(P).hidden // QA_SLICES // GROUP
    n = attn_words.unpack_bf16(rows[1])
    parts = ()
    for p in gl.static_range(row_parts(R)):
        x = attn_words.unpack_bf16(rows[0][p])
        parts += ((x[0] * n[0], x[1] * n[1], x[2] * n[2], x[3] * n[3]),)
    staged = stage_rows(parts, GROUPS, row_step(R))
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    acc = fp8_product(staged, ws, QA_SPAN, KS)
    mb.stamp(STAGE, trace.COMPUTED)
    w = attn_words.word_bf16(attn_words.columns4(sum_slices(acc, RP)))
    m = gl.arange(0, RP, gl.SliceLayout(1, w.type.layout))
    o = gl.arange(0, QA_SPAN // 4, gl.SliceLayout(0, w.type.layout))
    at = local.at(P, "lat", m[:, None], task * (QA_SPAN // 4) + o[None, :])
    local.store(at, w, (m < R)[:, None])
    mb.stamp(STAGE, trace.END)


@gluon.jit
def qb_weights(task, active, w, s, COLUMNS: gl.constexpr, SPAN: gl.constexpr):
    """The weights of a :func:`qb_stage` task: of ``w``, E4M3 ``[COLUMNS,
    2048]``, and its FP32 block scales ``s``."""
    TILES: gl.constexpr = COLUMNS // SPAN
    K: gl.constexpr = Q_LORA // QB_SLICES
    return fp8_weights(
        w, s, task % TILES * SPAN, task // TILES * K, active, Q_LORA, K, SPAN, SPAN,
        GROUP // SPAN,
    )  # fmt: skip


@gluon.jit
def qb_stage(mb, local, task, w_qn, ws, COLUMNS: gl.constexpr, SPAN: gl.constexpr, OUT: gl.constexpr, STAGE: gl.constexpr,):  # fmt: skip
    """``SPAN`` (64 or 128) of a projection's ``COLUMNS`` over q latents ``[512
    s, 512 s + 512)`` with the norm weight ``w_qn``, into region ``OUT``
    ``[s][column]``. The waves that a narrower span leaves free split K."""
    mb.stamp(STAGE, trace.START)
    P: gl.constexpr = mb.plan
    R: gl.constexpr = schedule.rows(P)
    RP: gl.constexpr = triton.next_power_of_2(R)
    TILES: gl.constexpr = COLUMNS // SPAN
    GROUPS: gl.constexpr = Q_LORA // QB_SLICES // GROUP
    # Of so few groups, parts of the rows would not fill the lanes.
    lay: gl.constexpr = group_layout(gl.num_warps(), GROUPS, GROUPS, RP, 1)
    group, r, c = group_index(lay, GROUPS, RP)
    cols = task // TILES * (GROUPS * GROUP_WORDS) + group * GROUP_WORDS + c
    n = attn_words.unpack_bf16(cdna4.buffer_load(as_words(w_qn), cols))
    rows = gl.minimum(r, R - 1)
    at = ()
    for s in gl.static_range(QA_SLICES):
        at += (local.at(P, "lat", rows, s * LAT_WORDS + cols),)
    got = local.poll(mb, at, words.everyone())
    mb.stamp(STAGE, trace.READY)
    p0 = attn_words.unpack_bf16(got[0])
    p1 = attn_words.unpack_bf16(got[1])
    p2 = attn_words.unpack_bf16(got[2])
    y = ()
    for j in gl.static_range(4):
        y += ((p0[j] + p1[j] + p2[j]) * n[j],)
    staged = stage_rows((y,), GROUPS, RP)
    gl.barrier()
    acc = fp8_product(staged, ws, SPAN, GROUP // SPAN)
    mb.stamp(STAGE, trace.COMPUTED)
    if SPAN == GROUP:
        part = gl.reshape(acc, [BLOCK_M, SPAN])
    else:
        part = sum_slices(acc, RP)
    w = attn_words.word_bf16(attn_words.columns4(part))
    m = gl.arange(0, w.shape[0], gl.SliceLayout(1, w.type.layout))
    o = gl.arange(0, SPAN // 4, gl.SliceLayout(0, w.type.layout))
    at_o = local.at(P, OUT, m[:, None], task * (SPAN // 4) + o[None, :])
    local.store(at_o, w, (m < R)[:, None])
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _slice_sum(got):
    """The FP32 values of three qa slices' words, added up."""
    p0 = attn_words.unpack_bf16(got[0])
    p1 = attn_words.unpack_bf16(got[1])
    p2 = attn_words.unpack_bf16(got[2])
    return (
        p0[0] + p1[0] + p2[0],
        p0[1] + p1[1] + p2[1],
        p0[2] + p1[2] + p2[2],
        p0[3] + p1[3] + p2[3],
    )


@gluon.jit
def _squares(v):
    """Each lane's sum of squares."""
    total = v[0] * v[0]
    for j in gl.static_range(3):
        total = gl.fma(v[j + 1], v[j + 1], total)
    return total


@gluon.jit
def kvn_stage(mb, local, row, ops, query, EPS: gl.constexpr, STAGE: gl.constexpr):
    """Row ``row``'s q latent factor for abs, and its new cache key. The core
    of the same launch (``query`` is None) also gets the key. ``EPS`` is the
    latent norms' epsilon."""
    mb.stamp(STAGE, trace.START)
    P: gl.constexpr = mb.plan
    NW: gl.constexpr = gl.num_warps()
    QW: gl.constexpr = Q_LORA // 4
    KW: gl.constexpr = KV_DIM // 4
    lay: gl.constexpr = gl.BlockedLayout([1, 2], [1, 64], [1, NW], [1, 0])
    one = gl.arange(0, 1, gl.SliceLayout(1, lay))[:, None]
    q = gl.arange(0, QW, gl.SliceLayout(0, lay))[None, :]
    c = gl.arange(0, 256, gl.SliceLayout(0, lay))[None, :]
    normed = c < KV_LORA // 4
    n = attn_words.unpack_bf16(
        gl.load(as_words(ops.w_kvn) + gl.minimum(c, KV_LORA // 4 - 1))
    )
    slot = gl.load(ops.locs + row).to(gl.int64)
    cached = (slot >= 0) & (slot < ops.kv_slots)  # a padding row may have no slot
    # A word holds two pairs of position channels, and a word of the rotary
    # table their two cosines or sines.
    turn = as_words(ops.cos_sin + turn_of(ops, row) * (KV_DIM - KV_LORA))
    pair = gl.minimum(gl.maximum(c - KV_LORA // 4, 0), (KV_DIM - KV_LORA) // 4 - 1)
    cos = attn_words.unpack_f32(gl.load(turn + pair))
    sin = attn_words.unpack_f32(gl.load(turn + (KV_DIM - KV_LORA) // 4 + pair))
    at = ()
    for s in gl.static_range(QA_SLICES):
        at += (local.at(P, "lat", row, s * LAT_WORDS + q + one),)
    for s in gl.static_range(QA_SLICES):
        cols = QW + gl.minimum(c, KW - 1)
        at += (local.at(P, "lat", row, s * LAT_WORDS + cols + one),)
    at += (local.at(P, "rx", row, c * 0 + one),)
    got = local.poll(mb, at, words.everyone())
    mb.stamp(STAGE, trace.READY)
    rx = attn_words.unpack_f32(got[6])[0]
    r0 = gl.max(rx, axis=1)
    sq = gl.sum(_squares(_slice_sum((got[0], got[1], got[2]))), axis=1)
    factor = gl.rsqrt(sq * r0 * r0 / Q_LORA + EPS) * r0
    o1 = gl.arange(0, 1, factor.type.layout)
    local.store(
        local.at(P, "fq", row + o1, 0),
        attn_words.pack_f32(factor, gl.zeros_like(factor)),
        o1 == 0,
    )
    mb.stamp(STAGE, trace.COMPUTED)
    k = _slice_sum((got[3], got[4], got[5]))
    v = (k[0] * rx, k[1] * rx, k[2] * rx, k[3] * rx)
    sk = gl.sum(gl.where(normed, _squares(v), 0.0), axis=1)
    rk = gl.rsqrt(sk / KV_LORA + EPS)[:, None]
    # Every channel rounds to BF16 first, as the regular projection and norm
    # write them. The rotated ones then go to E4M3 directly.
    y = ()
    for j in gl.static_range(4):
        y += (gl.where(normed, v[j] * rk * n[j], v[j]).to(gl.bfloat16),)
    p0, p1 = rotate(y[0], y[1], cos[0], sin[0])
    p2, p3 = rotate(y[2], y[3], cos[1], sin[1])
    turned = (p0, p1, p2, p3)
    codes = ()
    for j in gl.static_range(4):
        z = gl.where(normed, y[j].to(gl.float32), turned[j])
        codes += (z.to(gl.float8e4nv),)
    key = attn_words.word_e4m3(attn_words.join4(codes))
    m = gl.arange(0, 1, gl.SliceLayout(1, key.type.layout))[:, None]
    o = gl.arange(0, 128, gl.SliceLayout(0, key.type.layout))[None, :]
    live = o < KV_DIM // 8
    gl.store(as_words(ops.kv + slot * KV_DIM) + (o + m), key, mask=live & cached)
    if query is None:
        mail = local.base + local.at(P, "nkey", row + m, o)
        gl.store(mail, key, mask=live, cache_modifier=".wt")
        _extern.wait_vmem()
        gl.barrier()
        local.store(local.at(P, "nok", row + o1, 0), o1.to(gl.int64) + 1, o1 == 0)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _abs_place(task, P: gl.constexpr):
    """``(head, tile)`` of an abs task. All latent tiles come first, then the
    heads' position channels as tile :func:`abs_tiles`: those tasks load no
    weights, so a plan can place them on CTAs that hold another stage's."""
    TILES: gl.constexpr = abs_tiles(schedule.dims(P))
    latent = task < ABS_TASKS
    head = gl.where(latent, task // TILES, task - ABS_TASKS)
    return head, gl.where(latent, task % TILES, TILES)


@gluon.jit
def abs_weights(task, active, ops, P: gl.constexpr):
    head, tile = _abs_place(task, P)
    TILES: gl.constexpr = abs_tiles(schedule.dims(P))
    SPAN: gl.constexpr = KV_LORA // TILES
    col = head * KV_LORA + gl.minimum(tile, TILES - 1) * SPAN
    live = active & (tile < TILES)
    return bf16_weights(ops.w_kc, col, live, NOPE, SPAN, 1, ".cg")


@gluon.jit
def _turns(ops, P: gl.constexpr):
    """The rows' cosines and sines ``[rows, 32]`` of the position channels."""
    R: gl.constexpr = schedule.rows(P)
    RP: gl.constexpr = triton.next_power_of_2(R)
    PAIRS: gl.constexpr = (HEAD_Q - NOPE) // 2
    lay: gl.constexpr = attn_words.wave_copy(RP, PAIRS, 4)
    r = gl.minimum(gl.arange(0, RP, gl.SliceLayout(1, lay)), R - 1)
    i = gl.arange(0, PAIRS, gl.SliceLayout(0, lay))
    at = turn_of(ops, r)[:, None] * (2 * PAIRS) + i[None, :]
    return gl.load(ops.cos_sin + at), gl.load(ops.cos_sin + PAIRS + at)


@gluon.jit
def _store_query(local, query, row, word, codes, mask, P: gl.constexpr):
    """Store ``codes`` at word ``word`` of row ``row`` of the absorbed query,
    for the core of this launch, or for a later one in ``query``."""
    if query is None:
        local.store(local.at(P, "qry", row, word), codes, mask)
    else:
        ROW: gl.constexpr = schedule.dims(P).heads * (KV_DIM // 8)
        gl.store(as_words(query) + (row * ROW + word), codes, mask=mask)


@gluon.jit
def abs_stage(mb, local, task, ops, query, ws, STAGE: gl.constexpr):
    """A tile of a head's latent query columns, or its position channels
    (:func:`_abs_place`). ``query``: E4M3 ``[R, heads, 576]``, or None
    (:func:`_store_query`)."""
    mb.stamp(STAGE, trace.START)
    P: gl.constexpr = mb.plan
    R: gl.constexpr = schedule.rows(P)
    RP: gl.constexpr = triton.next_power_of_2(R)
    A: gl.constexpr = schedule.dims(P).attn
    NW: gl.constexpr = gl.num_warps()
    HW: gl.constexpr = HEAD_Q // 4
    TILES: gl.constexpr = abs_tiles(schedule.dims(P))
    SPAN: gl.constexpr = KV_LORA // TILES
    head, tile = _abs_place(task, P)
    # Known before the launch: they land long before the poll below ends.
    cos, sin = _turns(ops, P)
    lay: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [NW, 1], [1, 0])
    r = gl.arange(0, RP, gl.SliceLayout(1, lay))
    c = gl.arange(0, HW, gl.SliceLayout(0, lay))
    rows = gl.minimum(r, R - 1)[:, None]
    at = ()
    for s in gl.static_range(QB_SLICES):
        at += (local.at(P, "qp", rows, s * (A // 4) + head * HW + c[None, :]),)
    at += (local.at(P, "fq", rows, c[None, :] * 0),)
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
    buf = bf16_buffer(1, HEAD_Q)
    buf.slice(0, RP, dim=1).store(gl.reshape(attn_words.join4(q), [1, RP, HEAD_Q]))
    gl.barrier()
    first = head * (KV_DIM // 8)
    if tile < TILES:
        out = gl.reshape(bf16_product(buf, ws, SPAN, 1), [BLOCK_M, SPAN])
        mb.stamp(STAGE, trace.COMPUTED)
        # In words of eight codes: a lane of the product holds four.
        smem = gl.allocate_shared_memory(
            gl.float8e4nv,
            [BLOCK_M, SPAN],
            gl.PaddedSharedLayout.with_identity_for(
                [[SPAN, 8]], [BLOCK_M, SPAN], [1, 0]
            ),
        )
        smem.store(out.to(gl.bfloat16).to(gl.float8e4nv))
        gl.barrier()
        w = attn_words.word_e4m3(
            smem.slice(0, RP, dim=0).load(attn_words.wave_copy(RP, SPAN, 8))
        )
        m = gl.arange(0, RP, gl.SliceLayout(1, w.type.layout))[:, None]
        o = gl.arange(0, SPAN // 8, gl.SliceLayout(0, w.type.layout))[None, :]
        at_o = first + tile * (SPAN // 8) + o
        _store_query(local, query, m, at_o, w, m < R, P)
    else:
        PE: gl.constexpr = HEAD_Q - NOPE
        pe = buf.slice(0, RP, dim=1).slice(NOPE, PE, dim=2)
        lay_p: gl.constexpr = attn_words.wave_copy(RP, PE // 2, 4)
        v = gl.reshape(pe.load(attn_words.wave_copy(RP, PE, 8, 1)), [RP, PE // 2, 2])
        x, y = gl.split(v)
        x, y = rotate(
            gl.convert_layout(x, lay_p, assert_trivial=True),
            gl.convert_layout(y, lay_p, assert_trivial=True),
            cos,
            sin,
        )
        v = gl.reshape(gl.join(x, y), [RP, PE])
        wp = attn_words.word_e4m3(v.to(gl.float8e4nv))
        mp = gl.arange(0, RP, gl.SliceLayout(1, wp.type.layout))[:, None]
        op = gl.arange(0, PE // 8, gl.SliceLayout(0, wp.type.layout))[None, :]
        _store_query(local, query, mp, first + KV_LORA // 8 + op, wp, mp < R, P)
    mb.stamp(STAGE, trace.END)


__all__ = [
    "ProjOps",
    "ProjTensors",
    "abs_stage",
    "abs_weights",
    "as_words",
    "bf16_buffer",
    "bf16_product",
    "bf16_weights",
    "fp8_product",
    "fp8_weights",
    "group_index",
    "group_layout",
    "kvn_stage",
    "qa_rows",
    "qa_stage",
    "qa_weights",
    "qb_stage",
    "qb_weights",
    "regions",
    "rms_stage",
    "rotate",
    "stage_rows",
    "stages",
    "sum_slices",
]
