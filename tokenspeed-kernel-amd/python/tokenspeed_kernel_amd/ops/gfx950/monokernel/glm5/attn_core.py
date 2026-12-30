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
"""The attention launch's sparse core and the merge of its splits.

* core, ``rows x SPLITS`` tasks: a row's query against 128 of its 2048
  selected keys. The task gathers its keys into LDS (:func:`core_gather`)
  before the query exists. A row can select tokens that this same launch adds,
  itself for one: kvn's mailbox copy of their keys then replaces what the
  cache held at those slots. The products are the regular decode's FP8 ones,
  with one softmax tile a split and the probabilities in two E4M3 parts: a
  split hands over its normalized latent
  (BF16) and its natural-log LSE a head.
* merge, ``heads x 4`` tasks for every :func:`merge_rows` rows: 64 value
  columns of a head. The splits' latents are the rows of one BF16 product with
  ``w_vc``, and the products add up under the splits' softmax weights. The
  regular path adds the latents first and rounds the sum to BF16.
"""

from __future__ import annotations

from typing import Any, NamedTuple

from tokenspeed_kernel_amd import _extern
from tokenspeed_kernel_amd._triton import aggregate, gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.attention._common import (
    FP8_PROBABILITY_LOG2_SCALE,
    _mfma_unscaled_fp8,
)
from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.tile128 import _klora_shared_layout
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5 import (
    attn_proj,
    attn_words,
    dims,
    words,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import Stage

cdna4 = gl.amd.cdna4

TOPK = gl.constexpr(2048)  # slots a row selects at most
KEYS = gl.constexpr(128)  # keys of a split
SPLITS = gl.constexpr(16)
LATENT = attn_proj.KV_LORA
KV_DIM = attn_proj.KV_DIM
PE = gl.constexpr(int(KV_DIM) - int(LATENT))  # a key's position channels
VALUE = gl.constexpr(dims.VALUE_DIM)  # value columns of a head
MERGE_SPAN = gl.constexpr(64)
MERGE_TILES = gl.constexpr(4)  # merge tasks of a head
MERGE_KW = gl.constexpr(2)  # K waves of the value product
# Scale of the probabilities' second E4M3 part. A rounding error is at most
# 1/16 of its value.
RESIDUAL = gl.constexpr(16.0)
LOG2E = gl.constexpr(1.4426950408889634)
LN2 = gl.constexpr(0.6931471805599453)


def regions(d: dims.Dims) -> tuple[tuple[str, int], ...]:
    return (
        # [split][head][128] BF16 latents
        ("part", int(SPLITS) * d.heads * int(LATENT) // 4),
        ("lse", int(SPLITS) * d.heads),  # [split][head] FP32
        ("val", d.attn // 4),  # [head][64] the value columns, BF16
    )


@gluon.constexpr_function
def merge_rows(d: dims.Dims, rows: int) -> int:
    """Rows of a merge task: the smallest power of two whose tasks fit the
    grid. More rows wait for more of the core and take longer, but a second
    round of tasks takes longer still, and would load its weights again."""
    each = 1
    while _merge_tasks(d, rows, each) > dims.GRID:
        each *= 2
    return each


@gluon.constexpr_function
def _merge_tasks(d: dims.Dims, rows: int, each: int) -> int:
    return -(-rows // each) * d.heads * int(MERGE_TILES)


def stages(d: dims.Dims, rows: int, base: dict[str, int]) -> tuple[Stage, ...]:
    return (
        Stage(
            "core",
            rows * int(SPLITS),
            base["core"],
            reads=("qry", "nkey", "nok"),
            writes=("part", "lse"),
        ),
        Stage(
            "merge",
            _merge_tasks(d, rows, merge_rows(d, rows)),
            base["merge"],
            reads=("part", "lse"),
            writes=("val",),
        ),
    )


@aggregate
class CoreOps:
    """Operands of the core and the merge (global memory)."""

    kv: gl.tensor  # E4M3 [slots, 576] the layer's cache
    slots: gl.tensor  # int32 [R, 2048] the rows' selected slots, -1 for none
    lens: gl.tensor  # int32 [R] their count
    locs: gl.tensor  # int64 [R] the rows' own cache slots
    w_vc: gl.tensor  # BF16 [heads, 256, 512]
    finite: gl.tensor  # E4M3: any 576 finite codes, read for an empty slot
    kv_slots: gl.tensor  # int32: the cache's slots


class CoreTensors(NamedTuple):
    """The tensors of :class:`CoreOps` as a kernel's argument."""

    kv: Any
    slots: Any
    lens: Any
    locs: Any
    w_vc: Any
    finite: Any


# See ``attn_proj.ProjTensors``.
CoreTensors.__triton_do_not_specialize__ = ("slots", "lens", "locs")


def cache_is_wide(slots: int) -> bool:
    """Whether the offsets of a cache of ``slots`` keys pass 32 bits."""
    return slots * int(KV_DIM) >= 2**32


# --- The staged keys ---------------------------------------------------------


@gluon.constexpr_function
def _lat_gather():
    """The latent gather over eight waves: 16 bytes a lane, 32 lanes a key,
    lanes 32-63 key ``c + 16``: one instruction fills a 1 KB chunk of
    ``_klora_shared_layout``."""
    return gl.DistributedLinearLayout(
        reg_bases=[[1, 0], [2, 0], [4, 0], [8, 0], [0, 8], [0, 32], [0, 64]],
        lane_bases=[[16, 0], [32, 0], [64, 0], [128, 0], [256, 0], [0, 16]],
        warp_bases=[[0, 1], [0, 2], [0, 4]],
        block_bases=[],
        shape=[LATENT.value, KEYS.value],
    )


@gluon.constexpr_function
def _pe_shared():
    """The keys' 64 position channels in LDS, and 64 zero columns that fill
    the K of the score product. The channels come first, in rows ordered so
    that 16 consecutive keys fall in distinct banks."""
    channels = [[1 << b, 0] for b in range(6)]
    keys = [[0, 1], [0, 2], [0, 16], [0, 32], [0, 4], [0, 8], [0, 64]]
    return gl.PaddedSharedLayout(
        [[1024, 16]], channels + keys + [[64, 0]], [], [2 * PE.value, KEYS.value]
    )


@gluon.constexpr_function
def _pe_gather():
    """The position channels' gather: as ``_lat_gather`` for ``_pe_shared``."""
    return gl.DistributedLinearLayout(
        reg_bases=[[1, 0], [2, 0], [4, 0], [8, 0]],
        lane_bases=[[16, 0], [32, 0], [0, 1], [0, 2], [0, 16], [0, 32]],
        warp_bases=[[0, 4], [0, 8], [0, 64]],
        block_bases=[],
        shape=[PE.value, KEYS.value],
    )


@gluon.constexpr_function
def _each_wave(num_warps):
    """A vector that every wave holds whole, spread over its lanes."""
    return gl.SliceLayout(1, gl.BlockedLayout([1, 1], [64, 1], [1, num_warps], [1, 0]))


@aggregate
class Staged:
    """A core task's LDS."""

    slot: gl.shared_memory_descriptor  # int32 [KEYS] the split's slots, -1 for none
    lat: gl.shared_memory_descriptor  # E4M3 [LATENT, KEYS]
    pe: gl.shared_memory_descriptor  # E4M3 [2 PE, KEYS], channels and zeros
    qry: gl.shared_memory_descriptor  # E4M3 [16, LATENT]
    qpe: gl.shared_memory_descriptor  # E4M3 [16, 2 PE], channels and zeros


@gluon.jit
def core_buffers():
    flat: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[0])
    return Staged(
        gl.allocate_shared_memory(gl.int32, [KEYS], flat),
        gl.allocate_shared_memory(
            gl.float8e4nv, [LATENT, KEYS], _klora_shared_layout(LATENT, KEYS, 32)
        ),
        gl.allocate_shared_memory(gl.float8e4nv, [2 * PE, KEYS], _pe_shared()),
        gl.allocate_shared_memory(
            gl.float8e4nv,
            [16, LATENT],
            gl.PaddedSharedLayout.with_identity_for([[512, 16]], [16, LATENT], [1, 0]),
        ),
        gl.allocate_shared_memory(
            gl.float8e4nv,
            [16, 2 * PE],
            gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0]),
        ),
    )


@gluon.jit
def _gather(dest, ops, slots, columns, KV_WIDE: gl.constexpr):
    """Copy ``columns`` of the cached keys ``slots`` into ``dest [columns,
    slots]``. An empty slot (-1) stages finite values, never a stale key's NaN.

    A cache under 2**32 bytes takes buffer copies with unsigned 32-bit
    offsets, and an empty slot reads zeros. A larger one takes 64-bit copies
    of every lane, since a masked one would skip a wave's copy."""
    live = (slots >= 0)[None, :]
    slots = gl.maximum(slots, 0)[None, :]
    if KV_WIDE:
        at = slots.to(gl.int64) * KV_DIM + columns[:, None]
        cdna4.async_copy.global_load_to_shared(
            dest, gl.where(live, ops.kv + at, ops.finite + columns[:, None])
        )
    else:
        at = slots.to(gl.uint32) * KV_DIM + columns[:, None].to(gl.uint32)
        size = (ops.kv_slots.to(gl.uint32) * KV_DIM).to(gl.int32)
        cdna4.buffer.load_to_shared(
            dest,
            cdna4.buffer.make_buffer_descriptor(ops.kv, size),
            at,
            mask=live,
        )


@gluon.jit
def core_gather(mb, task, ops, lds, KV_WIDE: gl.constexpr, STAGE: gl.constexpr):
    """Issue the copies of a task's keys into LDS. Nothing waits for them
    here."""
    mb.stamp(STAGE, trace.START)
    NW: gl.constexpr = gl.num_warps()
    lat: gl.constexpr = _lat_gather()
    pe: gl.constexpr = _pe_gather()
    row = task // SPLITS
    first = task % SPLITS * KEYS
    k = gl.arange(0, KEYS, gl.BlockedLayout([1], [64], [NW], [0]))
    count = gl.load(ops.lens + row)
    slot = cdna4.buffer_load(ops.slots + row * TOPK, first + k)
    lds.qpe.store(
        gl.zeros(
            [16, 2 * PE],
            gl.float8e4nv,
            gl.BlockedLayout([1, 4], [2, 32], [NW, 1], [1, 0]),
        )
    )
    lds.pe.slice(PE, PE, 0).store(gl.zeros([PE, KEYS], gl.float8e4nv, pe))
    live = (first + k < count) & (slot >= 0) & (slot < ops.kv_slots)
    lds.slot.store(gl.where(live, slot, -1))
    gl.barrier()
    lat_d = gl.arange(0, LATENT, gl.SliceLayout(1, lat))
    pe_d = LATENT + gl.arange(0, PE, gl.SliceLayout(1, pe))
    _gather(lds.lat, ops, lds.slot.load(gl.SliceLayout(0, lat)), lat_d, KV_WIDE)
    _gather(
        lds.pe.slice(0, PE, 0), ops, lds.slot.load(gl.SliceLayout(0, pe)), pe_d, KV_WIDE
    )


@gluon.jit
def _copy_new_keys(local, P: gl.constexpr, dest, slots, columns, request, locs):
    """Copy ``columns`` of the keys that this launch adds, from kvn's plain
    copy, over the staged ones: only their lanes copy."""
    C: gl.constexpr = schedule.chain(P)
    token = gl.full(slots.shape, -1, gl.int32, slots.type.layout)
    for t in gl.static_range(C):
        token = gl.where(slots == locs[t], t, token)
    row = (request * C + gl.maximum(token, 0))[None, :]
    keys = (local.base + local.at(P, "nkey", 0, 0)).to(
        gl.pointer_type(gl.float8e4nv), bitcast=True
    )
    at = row * (8 * schedule.row_pairs(P)) + columns[:, None]
    cdna4.async_copy.global_load_to_shared(
        dest, keys + at, mask=(token >= 0)[None, :], cache_modifier=".cv"
    )


@gluon.jit
def _take_new_keys(mb, local, request, ops, lds):
    """Replace the staged keys of the tokens that this launch adds, once kvn
    has them."""
    P: gl.constexpr = mb.plan
    C: gl.constexpr = schedule.chain(P)
    NW: gl.constexpr = gl.num_warps()
    locs = ()
    for t in gl.static_range(C):
        # A padding row may have no slot: -2 equals no staged one.
        loc = gl.load(ops.locs + request * C + t).to(gl.int64)
        loc = gl.where((loc >= 0) & (loc < ops.kv_slots), loc, -2)
        locs += (loc.to(gl.int32),)
    all_slots = lds.slot.load(_each_wave(NW))
    hit = gl.zeros([KEYS], gl.int32, _each_wave(NW))
    for t in gl.static_range(C):
        hit = gl.where(all_slots == locs[t], 1, hit)
    if gl.max(hit, axis=0) > 0:
        lat: gl.constexpr = _lat_gather()
        pe: gl.constexpr = _pe_gather()
        lane = gl.arange(0, 64 * NW, mailbox.lane_layout(NW))
        rows = request * C + lane % C
        local.poll(mb, (local.at(P, "nok", rows, 0),), words.everyone())
        _copy_new_keys(
            local, P, lds.lat, lds.slot.load(gl.SliceLayout(0, lat)),
            gl.arange(0, LATENT, gl.SliceLayout(1, lat)), request, locs,
        )  # fmt: skip
        _copy_new_keys(
            local, P, lds.pe.slice(0, PE, 0), lds.slot.load(gl.SliceLayout(0, pe)),
            LATENT + gl.arange(0, PE, gl.SliceLayout(1, pe)), request, locs,
        )  # fmt: skip


@gluon.jit
def core_stage(mb, local, task, ops, query, lds, SCALE: gl.constexpr, STAGE: gl.constexpr):  # fmt: skip
    """Split ``task % SPLITS`` of row ``task / SPLITS``. ``query``: E4M3 ``[R,
    heads, 576]`` of an earlier launch, which also added the rows' keys to the
    cache, or None: both come from this launch."""
    P: gl.constexpr = mb.plan
    HEADS: gl.constexpr = schedule.dims(P).heads
    NW: gl.constexpr = gl.num_warps()
    row = task // SPLITS
    split = task % SPLITS
    if query is None:
        _take_new_keys(mb, local, row // schedule.chain(P), ops, lds)

    mfma_s: gl.constexpr = cdna4.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 128], transposed=True, warps_per_cta=[1, NW]
    )
    mfma_v: gl.constexpr = cdna4.AMDMFMALayout(
        version=4, instr_shape=[32, 32, 64], transposed=True, warps_per_cta=[1, NW]
    )
    dot_q: gl.constexpr = gl.DotOperandLayout(0, mfma_s, k_width=32)
    dot_k: gl.constexpr = gl.DotOperandLayout(1, mfma_s, k_width=32)
    dot_p: gl.constexpr = gl.DotOperandLayout(0, mfma_v, k_width=8)
    dot_v: gl.constexpr = gl.DotOperandLayout(1, mfma_v, k_width=8)
    rows_s: gl.constexpr = gl.SliceLayout(1, mfma_s)
    rows_v: gl.constexpr = gl.SliceLayout(1, mfma_v)
    # The keys' score operands, while the CTA waits for the query anyway. The
    # value operand would take more registers for no gain.
    _extern.wait_vmem()
    gl.barrier()
    member = lds.slot.load(gl.SliceLayout(0, mfma_s)) >= 0
    keys = ()
    for p in gl.static_range(4):
        keys += (lds.lat.slice(p * 128, 128, 0).load(dot_k),)
    k_pe = lds.pe.load(dot_k)

    # The query: 72 words a head, a head a wave.
    HP: gl.constexpr = 8 if HEADS <= 8 else 16
    ql: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [NW, 1], [1, 0])
    rl: gl.constexpr = gl.BlockedLayout([1, 1], [8, 8], [NW, 1], [1, 0])
    h = gl.arange(0, HP, gl.SliceLayout(1, ql))[:, None]
    w = gl.arange(0, LATENT // 8, gl.SliceLayout(0, ql))[None, :]
    hr = gl.arange(0, HP, gl.SliceLayout(1, rl))[:, None]
    wr = gl.arange(0, PE // 8, gl.SliceLayout(0, rl))[None, :]
    HQ: gl.constexpr = KV_DIM // 8
    if query is None:
        at = (
            local.at(P, "qry", row, h * HQ + w),
            local.at(P, "qry", row, hr * HQ + LATENT // 8 + wr),
        )
        got = local.poll(mb, at, words.everyone())
    else:
        q_row = attn_proj.as_words(query) + row * (HEADS * HQ)
        got = (
            cdna4.buffer_load(q_row, h * HQ + w, mask=h < HEADS),
            cdna4.buffer_load(q_row, hr * HQ + LATENT // 8 + wr, mask=hr < HEADS),
        )
        _extern.wait_vmem()
    mb.stamp(STAGE, trace.READY)
    lds.qry.slice(0, HP, dim=0).store(attn_words.unpack_e4m3(got[0]))
    lds.qpe.slice(0, HP, dim=0).slice(0, PE, dim=1).store(
        attn_words.unpack_e4m3(got[1])
    )
    gl.barrier()
    scores = gl.zeros([16, KEYS], gl.float32, mfma_s)
    for p in gl.static_range(4):
        q_p = lds.qry.slice(p * 128, 128, dim=1).load(dot_q)
        scores = cdna4.mfma_scaled(q_p, None, "e4m3", keys[p], None, "e4m3", scores)
    scores = cdna4.mfma_scaled(
        lds.qpe.load(dot_q), None, "e4m3", k_pe, None, "e4m3", scores
    )
    scores = gl.where(member[None, :], scores * (SCALE * LOG2E), float("-inf"))
    v = lds.lat.permute([1, 0]).load(dot_v)
    # The rows' maxima, then their sums, over the waves: a value a wave
    # through LDS, with the exchange that the products need anyway.
    flat: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, order=[0])
    smem_m = gl.allocate_shared_memory(gl.float32, [NW * 16], flat)
    part = gl.max(gl.reshape(scores, [16, NW, KEYS // NW]), 2)
    smem_m.store(gl.reshape(gl.permute(part, [1, 0]), [NW * 16]))
    gl.barrier()
    peak = smem_m.slice(0, 16).load(rows_s)
    for p in gl.static_range(NW - 1):
        peak = gl.maximum(peak, smem_m.slice((p + 1) * 16, 16).load(rows_s))
    some = peak > float("-inf")
    # exp2(score - peak) times 2^8 for the FP8 value product.
    shift = gl.where(some, peak, 0.0) - FP8_PROBABILITY_LOG2_SCALE
    probs = gl.exp2(scores - shift[:, None])
    smem_p = gl.allocate_shared_memory(
        gl.float8e4nv,
        [32, KEYS],
        gl.PaddedSharedLayout.with_identity_for([[KEYS, 8]], [32, KEYS], [1, 0]),
    )
    # The value product has 32 rows. Rows 16 .. 31 take what the rounding of
    # rows 0 .. 15 to E4M3 left over, RESIDUAL times larger, and so do their
    # row sums: both halves then add up to the unrounded probabilities.
    smem_t = gl.allocate_shared_memory(gl.float32, [2 * NW * 16], flat)
    smem_f = gl.allocate_shared_memory(gl.float32, [32], flat)
    code = probs.to(gl.float8e4nv)
    left = (probs - code.to(gl.float32)) * RESIDUAL
    smem_p.slice(0, 16, dim=0).store(code)
    smem_p.slice(16, 16, dim=0).store(left.to(gl.float8e4nv))
    sums = gl.sum(gl.reshape(probs, [16, NW, KEYS // NW]), 2)
    sums = gl.permute(sums, [1, 0])
    smem_t.reshape([NW, 32]).slice(0, 16, dim=1).store(sums)
    smem_t.reshape([NW, 32]).slice(16, 16, dim=1).store(sums * RESIDUAL)
    smem_f.slice(0, 16).store(shift)
    gl.barrier()
    acc = _mfma_unscaled_fp8(
        smem_p.load(dot_p), v, gl.zeros([32, LATENT], gl.float32, mfma_v)
    )
    total = smem_t.slice(0, 32).load(rows_v)
    for p in gl.static_range(NW - 1):
        total += smem_t.slice((p + 1) * 32, 32).load(rows_v)
    some_v = total > 0.0
    inverse = gl.where(some_v, _extern.hw_rcp(total), 0.0)
    mb.stamp(STAGE, trace.COMPUTED)
    # Through LDS, so that one store writes a head's whole row.
    smem_o = gl.allocate_shared_memory(
        gl.bfloat16,
        [32, LATENT],
        gl.PaddedSharedLayout.with_identity_for([[LATENT, 8]], [32, LATENT], [1, 0]),
    )
    smem_o.store((acc * inverse[:, None]).to(gl.bfloat16))
    lse = gl.where(
        some_v,
        (smem_f.load(rows_v) + gl.log2(gl.where(some_v, total, 1.0))) * LN2,
        float("-inf"),
    )
    hm = gl.arange(0, 32, rows_v)
    local.store(
        local.at(P, "lse", row, split * HEADS + hm),
        attn_words.pack_f32(lse, gl.zeros_like(lse)),
        hm < HEADS,
    )
    gl.barrier()
    ol: gl.constexpr = gl.BlockedLayout([1, 8], [1, 64], [NW, 1], [1, 0])
    v_o = smem_o.slice(0, HP, dim=0).load(ol).to(gl.float32)
    v_o += smem_o.slice(16, HP, dim=0).load(ol).to(gl.float32)
    out = attn_words.word_bf16(attn_words.columns4(v_o))
    m = gl.arange(0, HP, gl.SliceLayout(1, out.type.layout))[:, None]
    o = gl.arange(0, LATENT // 4, gl.SliceLayout(0, out.type.layout))[None, :]
    LW: gl.constexpr = LATENT // 4
    at_o = local.at(P, "part", row, (split * HEADS + m) * LW + o)
    local.store(at_o, out, m < HEADS)
    mb.stamp(STAGE, trace.END)


# --- The merge ---------------------------------------------------------------


@gluon.jit
def merge_weights(task, active, ops, P: gl.constexpr):
    HEADS: gl.constexpr = schedule.dims(P).heads
    head = task // MERGE_TILES % HEADS
    col = head * VALUE + task % MERGE_TILES * MERGE_SPAN
    # The tasks of all rows read the same columns, on CTAs of one XCD.
    return attn_proj.bf16_weights(
        ops.w_vc, col, active, LATENT, MERGE_SPAN, MERGE_KW, ""
    )


@gluon.jit
def _split_weights(word):
    """The splits' softmax weights from their LSE words."""
    lse = attn_words.unpack_f32(word)[0]
    peak = gl.max(lse, axis=0)
    weight = gl.where(lse > float("-inf"), gl.exp2((lse - peak) * LOG2E), 0.0)
    total = gl.sum(weight, axis=0)
    return weight * gl.where(total > 0.0, _extern.hw_rcp(total), 0.0)


@gluon.jit
def merge_stage(mb, local, task, ws, STAGE: gl.constexpr):
    """Value columns ``64 j ..`` of a head for the ``ROWS`` rows from ``ROWS x
    i`` on (``task = (i x heads + head) x 4 + j``)."""
    mb.stamp(STAGE, trace.START)
    P: gl.constexpr = mb.plan
    R: gl.constexpr = schedule.rows(P)
    ROWS: gl.constexpr = merge_rows(schedule.dims(P), R)
    HEADS: gl.constexpr = schedule.dims(P).heads
    NW: gl.constexpr = gl.num_warps()
    KW: gl.constexpr = MERGE_KW
    M: gl.constexpr = attn_proj.BLOCK_M
    HALF: gl.constexpr = LATENT // KW
    gl.static_assert(SPLITS == M, "a split is a row of the product")
    pair = task // MERGE_TILES
    tile = task % MERGE_TILES
    row0 = pair // HEADS * ROWS
    head = pair % HEADS
    lay: gl.constexpr = gl.BlockedLayout(
        [1, 1, 1], [1, 4, 16], [KW, NW // KW, 1], [2, 1, 0]
    )
    i = gl.arange(0, KW, gl.SliceLayout(1, gl.SliceLayout(2, lay)))[:, None, None]
    s = gl.arange(0, M, gl.SliceLayout(0, gl.SliceLayout(2, lay)))[None, :, None]
    w = gl.arange(0, HALF // 4, gl.SliceLayout(0, gl.SliceLayout(1, lay)))[
        None, None, :
    ]
    mfma: gl.constexpr = attn_proj.bf16_mfma(NW, KW)
    split_l: gl.constexpr = gl.SliceLayout(0, gl.SliceLayout(2, mfma))
    sm = gl.arange(0, M, split_l)
    LW: gl.constexpr = LATENT // 4
    latents, lses = (), ()
    for k in gl.static_range(ROWS):
        # The last task's rows may end early: it then merges the last again.
        row = row0 if ROWS == 1 else gl.minimum(row0 + k, R - 1)
        at = (s * HEADS + head) * LW + i * (HALF // 4) + w
        latents += (local.at(P, "part", row, at),)
        lses += (local.at(P, "lse", row, sm * HEADS + head),)
    got = local.poll(mb, latents + lses, words.everyone())
    mb.stamp(STAGE, trace.READY)
    bufs, weights = (), ()
    for k in gl.static_range(ROWS):
        buf = attn_proj.bf16_buffer(KW, HALF)
        v = attn_words.unpack_bf16(got[k])
        buf.store(
            attn_words.join4(
                (
                    v[0].to(gl.bfloat16),
                    v[1].to(gl.bfloat16),
                    v[2].to(gl.bfloat16),
                    v[3].to(gl.bfloat16),
                )
            )
        )
        bufs += (buf,)
        weights += (_split_weights(got[ROWS + k]),)
    gl.barrier()
    sums = gl.allocate_shared_memory(
        gl.float32,
        [ROWS * KW, MERGE_SPAN],
        gl.SwizzledSharedLayout(1, 1, 1, order=[1, 0]),
    )
    for k in gl.static_range(ROWS):
        acc = attn_proj.bf16_product(bufs[k], ws, MERGE_SPAN, KW)
        out = gl.sum(acc * weights[k][None, :, None], axis=1)
        sums.slice(k * KW, KW, dim=0).store(out)
    mb.stamp(STAGE, trace.COMPUTED)
    gl.barrier()
    halves = sums.reshape([ROWS, KW, MERGE_SPAN]).permute([1, 0, 2])
    one: gl.constexpr = attn_words.wave_copy(ROWS, MERGE_SPAN, 4, 1)
    total = halves.slice(0, 1, dim=0).load(one) + halves.slice(1, 1, dim=0).load(one)
    ol: gl.constexpr = attn_words.wave_copy(ROWS, MERGE_SPAN, 4)
    rows = gl.convert_layout(gl.reshape(total, [ROWS, MERGE_SPAN]), ol)
    value = attn_words.word_bf16(attn_words.columns4(rows))
    m = gl.arange(0, ROWS, gl.SliceLayout(1, value.type.layout))[:, None]
    o = gl.arange(0, MERGE_SPAN // 4, gl.SliceLayout(0, value.type.layout))[None, :]
    first = (head * VALUE + tile * MERGE_SPAN) // 4
    live = m == 0 if ROWS == 1 else row0 + m < R
    local.store(local.at(P, "val", row0 + m, first + o), value, live)
    mb.stamp(STAGE, trace.END)


__all__ = [
    "SPLITS",
    "CoreOps",
    "CoreTensors",
    "cache_is_wide",
    "core_buffers",
    "core_gather",
    "core_stage",
    "merge_rows",
    "merge_stage",
    "merge_weights",
    "regions",
    "stages",
]
