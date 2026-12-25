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


"""Single-rank attention front for ordinary GLM Loop visits."""

from collections import namedtuple
from dataclasses import dataclass, replace
from functools import cache

import torch
from tokenspeed_kernel_amd._extern import (
    arithmetic_fence,
    extern_compile_options,
    hw_rcp,
    wait_vmem,
)
from tokenspeed_kernel_amd._triton import aggregate, compile_ahead, gl, gluon, triton
from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.decode import (
    _copy_layout,
    _operand_shared_layout,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, mx, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm_loop import (
    dims,
    moe_ffn,
    mxfp8,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.plan import (
    DEFAULT_POLL_TIMEOUT_SHIFT,
    Plan,
    Stage,
)

INPUT_KEYS = {
    "S": (
        "hidden",
        "qkv_a_weight",
        "qkv_a_scale",
        "q_norm_weight",
        "kv_norm_weight",
        "q_b_weight",
        "q_b_scale",
        "w_kc",
        "positions",
        "rope_axes",
        "cos_sin_cache",
        "write_slots",
        "kv_cache",
    )
}
INPUT_KEYS["I"] = INPUT_KEYS["S"] + (
    "index_q_weight",
    "index_q_scale",
    "index_wk",
    "index_norm_weight",
    "index_norm_bias",
    "index_cos_sin_cache",
    "index_rope_axes",
    "index_write_slots",
    "index_cache",
    "index_head_weights",
)
INPUT_KEYS["Ib"] = INPUT_KEYS["I"][:-1]
OUTPUT_KEYS = {"S": ("query", "kv_cache")}
OUTPUT_KEYS["I"] = OUTPUT_KEYS["S"] + (
    "index_query",
    "index_head_weights",
    "index_cache",
)
OUTPUT_KEYS["Ib"] = OUTPUT_KEYS["I"]

# Triton specializes a pointer on its alignment and on whether its storage exceeds
# 2 GiB. The launches compile before the caches exist, whose storage exceeds it in
# serving, so the caches and the rows' places in them must not select the binary.
_CACHE_INPUTS = (
    "positions",
    "write_slots",
    "kv_cache",
    "index_write_slots",
    "index_cache",
)


def _operands_type(kind):
    operands = namedtuple("_Operands", INPUT_KEYS[kind])
    operands.__triton_do_not_specialize__ = tuple(
        name for name in INPUT_KEYS[kind] if name in _CACHE_INPUTS
    )
    return operands


_OPERANDS = {kind: _operands_type(kind) for kind in ("S", "I")}
INDEX_WEIGHTS_FP32_DEPTH = 24 + 6 + 2
MERGED_WK_FP32_DEPTH = 24 + 6 + 2
NUM_WARPS = 4
_GRID = 512
_QKV_WIDTH = dims.Q_LORA + dims.KV_LORA + dims.ROPE
_Q_WIDTH = dims.HEADS * (dims.NOPE + dims.ROPE)
_KV_WIDTH = dims.KV_LORA + dims.ROPE
_PROJ_COLUMNS = 32
_PROJ_SPLITS = 2
_PAGE = gl.constexpr(64)
_EPS = gl.constexpr(1e-5)
_H = gl.constexpr(dims.HIDDEN)
_Q = gl.constexpr(dims.Q_LORA)
_QKV = gl.constexpr(_QKV_WIDTH)
_Q_B = gl.constexpr(_Q_WIDTH)
_HEADS = gl.constexpr(dims.HEADS)
_HEAD = gl.constexpr(dims.NOPE + dims.ROPE)
_LATENT = gl.constexpr(512)
_ROPE = gl.constexpr(64)
_KV = gl.constexpr(576)
_NOPE = gl.constexpr(192)
_INDEX_HEADS = gl.constexpr(dims.INDEX_HEADS)
_INDEX_DIM = gl.constexpr(dims.INDEX_HEAD_DIM)
_INDEX_Q = gl.constexpr(dims.INDEX_HEADS * dims.INDEX_HEAD_DIM)
_WK_N = gl.constexpr(dims.INDEX_HEAD_DIM + dims.INDEX_HEADS)
_WK_SPLITS = gl.constexpr(8)


@cache
def attn_front_plan(kind: str, rows: int, *, poll_timeout_shift: int | None) -> Plan:
    """Return the plan for an ordinary visit with 1 to 16 token rows."""
    if kind not in INPUT_KEYS:
        raise ValueError(f"unsupported attention front kind {kind!r}")
    if not 1 <= rows <= 16:
        raise ValueError(f"attention front requires 1 to 16 rows, got {rows}")
    qa = Stage(
        "qkv_a",
        _QKV_WIDTH // _PROJ_COLUMNS * _PROJ_SPLITS,
        0,
        ("norm_codes", "norm_ready"),
        ("qa_partial", "qa_ready"),
    )
    qb = Stage(
        "q_b",
        _Q_WIDTH // _PROJ_COLUMNS * _PROJ_SPLITS,
        qa.tasks,
        ("q_codes", "q_codes_ready"),
        ("q_b_partial", "q_b_ready"),
    )
    quant = Stage(
        "attn_quant", 8 * rows, qb.base + qb.tasks, writes=("norm_codes", "norm_ready")
    )
    norm = Stage(
        "qkv_norm",
        rows,
        qb.base + qb.tasks + 8 * 16,
        ("qa_partial", "qa_ready"),
        ("q_codes", "q_codes_ready", "kv_norm"),
    )
    absorb = Stage("absorb", 64, _GRID - 64, ("q_b_partial", "q_b_ready"))
    rope = Stage("rope_store", 9 * rows, 0, ("q_b_partial", "q_b_ready", "kv_norm"))
    base_regions = (
        ("norm_codes", (dims.HIDDEN + dims.HIDDEN // dims.MXFP8_GROUP) // 8),
        ("qa_partial", _QKV_WIDTH * _PROJ_SPLITS // 2),
        ("qa_ready", qa.tasks),
        ("q_codes", (dims.Q_LORA + dims.Q_LORA // dims.MXFP8_GROUP) // 8),
        ("kv_norm", _KV_WIDTH // 2),
        ("q_b_partial", _Q_WIDTH * _PROJ_SPLITS // 2),
        ("q_b_ready", qb.tasks),
        ("norm_ready", 8),
        ("q_codes_ready", 1),
    )
    stages = (quant, qa, norm, qb, absorb, rope)
    if kind in ("I", "Ib"):
        ix_n = int(_INDEX_Q)
        ix = Stage(
            "index_q",
            ix_n // 32,
            qb.base + qb.tasks,
            ("q_codes", "q_codes_ready"),
            ("ix_q", "ix_q_ready"),
        )
        wk_base = ix.base + ix.tasks
        wk_tasks = int(_WK_N) // 32 * int(_WK_SPLITS)
        wk = Stage("index_wk", wk_tasks, wk_base, writes=("wk_partial", "wk_ready"))
        quant = replace(quant, tasks=rows, base=wk_base + wk_tasks)
        norm = replace(norm, base=quant.base + 16)
        # There are 524 projection tasks at multi-row shapes. Absorption and
        # the first 64 index Q tasks issue both weights before their polls.
        absorb = replace(absorb, base=ix.base)
        ix_out = Stage(
            "index_q_rope_hadamard", rows * int(_INDEX_HEADS), 0, ("ix_q", "ix_q_ready")
        )
        base_regions += (("ix_q", ix_n // 4), ("ix_q_ready", ix.tasks))
        wk_reads = ()
        stages = (quant, qa, norm, qb)
        if rows > 1:
            stages += (wk,)
            wk_reads = wk.writes
            base_regions += (
                ("wk_partial", int(_WK_N) * int(_WK_SPLITS) // 2),
                ("wk_ready", wk_tasks),
            )
        if kind == "Ib":
            heads = int(_INDEX_HEADS)
            if rows == 1:
                wk_reads = ("merged_wk",)
                merged = Stage(
                    "merged_wk", int(_INDEX_DIM) // 4, wk_base, writes=wk_reads
                )
                stages = (merged,) + stages
                base_regions += (("merged_wk", int(_WK_N)),)
            weights = Stage(
                "index_weights",
                heads,
                _GRID - heads,
                writes=wk_reads if rows == 1 else (),
            )
            stages = (weights,) + stages
        ix_k = Stage("index_k_norm_rope_store", rows, norm.base, wk_reads)
        stages += (ix, absorb, ix_out, ix_k, rope)
    return Plan(
        grid=_GRID,
        stages=stages,
        regions=base_regions,
        rows=rows,
        chain=1,
        poll_timeout_shift=(
            DEFAULT_POLL_TIMEOUT_SHIFT
            if poll_timeout_shift is None
            else poll_timeout_shift
        ),
    )


@dataclass(frozen=True)
class AttnFrontBuffers:
    """Reusable query, mailboxes and step counters for a single stream."""

    query: torch.Tensor
    scratch: torch.Tensor
    steps: torch.Tensor
    index_query: torch.Tensor | None
    index_head_weights: torch.Tensor | None

    @classmethod
    def allocate(cls, plan: Plan, device: torch.device | str) -> "AttnFrontBuffers":
        """Allocate the buffers for plan on device."""
        return cls(
            torch.empty(
                (plan.rows, int(_HEADS), int(_KV)), dtype=torch.bfloat16, device=device
            ),
            torch.zeros(plan.scratch_pairs, dtype=torch.int64, device=device),
            torch.zeros(plan.grid, dtype=torch.int32, device=device),
            (
                torch.empty(
                    (plan.rows, int(_INDEX_HEADS), int(_INDEX_DIM)),
                    dtype=torch.bfloat16,
                    device=device,
                )
                if plan.has_stage("index_q")
                else None
            ),
            (
                torch.empty(
                    (plan.rows, int(_INDEX_HEADS)), dtype=torch.float32, device=device
                )
                if plan.has_stage("index_weights")
                else None
            ),
        )


@aggregate
class _Rotary:
    positions: gl.tensor
    axes: gl.tensor
    table: gl.tensor
    stride_axis: gl.tensor
    stride_row: gl.tensor


@gluon.jit
def _write_codes(
    mb,
    codes,
    scales,
    chunk,
    K: gl.constexpr,
    GROUPS: gl.constexpr,
    OUT: gl.constexpr,
    READY: gl.constexpr,
):
    base = mb._words(OUT).to(gl.pointer_type(gl.uint8), bitcast=True)
    layout: gl.constexpr = codes.type.layout
    g = gl.arange(0, codes.shape[0], gl.SliceLayout(1, layout))
    c = gl.arange(0, 32, gl.SliceLayout(0, layout))
    index = chunk * GROUPS + g
    gl.amd.cdna4.buffer_store(
        codes.to(gl.uint8, bitcast=True),
        base,
        index[:, None] * 32 + c[None, :],
        mask=(g < GROUPS)[:, None],
        cache=".wt",
    )
    # Transpose each 4x4 block of scales: one word then holds the scales that one
    # lane needs for four consecutive K tiles. ``_projection`` reads this order.
    # A block can hold bytes of two chunks, so a reader polls every chunk's flag.
    scale_index = index // 16 * 16 + index % 4 * 4 + index // 4 % 4
    gl.amd.cdna4.buffer_store(
        scales, base + K, scale_index, mask=g < GROUPS, cache=".wt"
    )
    mb.raise_flag(READY, chunk)


@gluon.jit
def _input_quant(mb, task, hidden):
    STAGE: gl.constexpr = "attn_quant"
    mb.stamp(STAGE, trace.START)
    CHUNKS: gl.constexpr = 1 if schedule.has_stage(mb.plan, "index_q") else 8
    GROUPS: gl.constexpr = _H // (32 * CHUNKS)
    row, chunk, _ = schedule.row_task(mb.plan, task, CHUNKS)
    layout: gl.constexpr = mx.block_layout(gl.num_warps())
    g = gl.arange(0, 256 if CHUNKS == 1 else 32, gl.SliceLayout(1, layout))
    c = gl.arange(0, 32, gl.SliceLayout(0, layout))
    values = gl.load(
        hidden
        + row.to(gl.int64) * _H
        + (chunk * GROUPS + g[:, None]) * 32
        + c[None, :],
        mask=(g < GROUPS)[:, None],
        other=0.0,
    ).to(gl.float32)
    mb.stamp(STAGE, trace.READY)
    codes, scales = mxfp8.dense_codes(values)
    mb.stamp(STAGE, trace.COMPUTED)
    _write_codes(
        mb.row(row), codes, scales, chunk, _H, GROUPS, "norm_codes", "norm_ready"
    )
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _projection(
    mb,
    task,
    w,
    scale,
    K: gl.constexpr,
    N: gl.constexpr,
    SPLITS: gl.constexpr,
    INPUT: gl.constexpr,
    INPUT_READY: gl.constexpr,
    INPUT_FLAGS: gl.constexpr,
    OUT: gl.constexpr,
    READY: gl.constexpr,
    STAGE: gl.constexpr,
):
    mb.stamp(STAGE, trace.START)
    R: gl.constexpr = schedule.rows(mb.plan)
    # Same tile and K order as the regular two-wave decode GEMM. The extra
    # waves are replicas for the 16-row tile.
    mma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 128], transposed=True, warps_per_cta=[1, 4]
    )
    a_layout: gl.constexpr = gl.DotOperandLayout(0, mma, 16)
    b_layout: gl.constexpr = gl.DotOperandLayout(1, mma, 16)
    as_layout: gl.constexpr = gl.amd.cdna4.get_mfma_scale_layout(a_layout, [16, 4])
    bs_layout: gl.constexpr = gl.amd.cdna4.get_mfma_scale_layout(b_layout, [32, 4])
    load_b: gl.constexpr = _operand_shared_layout(b_layout, [128, 32], gl.float8e4nv, 0)
    copy_b: gl.constexpr = _copy_layout(load_b, [128, 32], gl.num_warps())
    SPAN: gl.constexpr = K // SPLITS
    TILES: gl.constexpr = SPAN // 128
    LDS_TILES: gl.constexpr = min(TILES, 16)
    lds = gl.allocate_shared_memory(gl.float8e4nv, [LDS_TILES, 128, 32], load_b)
    split = task % SPLITS
    n0 = task // SPLITS * 32
    w += n0.to(gl.int64) * K + split * SPAN
    scale += n0.to(gl.int64) * (K // 32) + split * (SPAN // 32)
    # Loads retire in order: issue the scales before the weight copies, so that
    # packing them overlaps the copies. Consecutive scale bytes stay together.
    scale_layout: gl.constexpr = gl.BlockedLayout([1, 16], [32, 2], [1, 4], [1, 0])
    sn_load = gl.arange(0, 32, gl.SliceLayout(1, scale_layout))
    sk_load = gl.arange(0, 128 if TILES > 8 else 32, gl.SliceLayout(0, scale_layout))
    scales = gl.amd.cdna4.buffer_load(
        scale,
        sn_load[:, None] * (K // 32) + sk_load[None, :],
        mask=(sk_load < SPAN // 32)[None, :],
        other=127,
    )
    gl.amd.hint.sched_barrier()
    bk = gl.arange(0, 128, gl.SliceLayout(1, copy_b))
    bn = gl.arange(0, 32, gl.SliceLayout(0, copy_b))
    at = bn[None, :] * K + bk[:, None]
    for tile in gl.static_range(LDS_TILES):
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            lds.index(tile), w + tile * 128, at
        )
    gl.amd.cdna4.async_copy.commit_group()

    bk_reg = gl.arange(0, 128, gl.SliceLayout(1, b_layout))
    bn_reg = gl.arange(0, 32, gl.SliceLayout(0, b_layout))
    tail = ()
    for tile in gl.static_range(LDS_TILES, TILES):
        tail += (
            gl.amd.cdna4.buffer_load(
                w + tile * 128, bn_reg[None, :] * K + bk_reg[:, None]
            ),
        )
    gl.amd.hint.sched_barrier()
    # Pack the scales of four K tiles into one word, in the order of the input scales.
    SCALE_GROUPS: gl.constexpr = scales.shape[1] // 16
    blocks = gl.permute(gl.reshape(scales, [32, SCALE_GROUPS, 4, 4]), (1, 0, 3, 2))
    even, odd = gl.split(gl.reshape(blocks, [SCALE_GROUPS * 32, 4, 2, 2]))
    s0, s2 = gl.split(even)
    s1, s3 = gl.split(odd)
    words = (
        s0.to(gl.uint32)
        | (s1.to(gl.uint32) << 8)
        | (s2.to(gl.uint32) << 16)
        | (s3.to(gl.uint32) << 24)
    )
    b_scales = gl.allocate_shared_memory(
        gl.uint32, words.shape, gl.SwizzledSharedLayout(1, 1, 1, [1, 0]), words
    )

    flag_layout: gl.constexpr = gl.BlockedLayout([1], [64], [gl.num_warps()], [0])
    f = gl.arange(0, 16 * INPUT_FLAGS, flag_layout)
    mb.poll_flags(
        INPUT_READY,
        mb.row_offset(gl.minimum(f // INPUT_FLAGS, R - 1)) + f % INPUT_FLAGS,
    )
    gl.amd.cdna4.async_copy.wait_group(0)
    gl.barrier()
    mb.stamp(STAGE, trace.READY)

    a = mb._words(INPUT).to(gl.pointer_type(gl.float8e4nv), bitcast=True) + split * SPAN
    am = gl.arange(0, 16, gl.SliceLayout(1, a_layout))
    ak = gl.arange(0, 128, gl.SliceLayout(0, a_layout))
    apos = 8 * mb.row_offset(gl.minimum(am, R - 1))[:, None] + ak[None, :]
    asm_row = gl.arange(0, 16, gl.SliceLayout(1, as_layout))
    ask = gl.arange(0, 4, gl.SliceLayout(0, as_layout))
    # Word positions; ``row_offset`` clamps the padding rows.
    aspos = 2 * mb.row_offset(asm_row)[:, None] + K // 4 + split * TILES + ask[None, :]
    acc = gl.zeros((16, 32), gl.float32, mma)
    # One ordered accumulator: the order of the sums is part of the result.
    gl.static_assert(TILES % 4 == 0)
    for group in gl.static_range(0, TILES, 4):
        packed = mb.load_words(INPUT, aspos + group)
        packed_b = b_scales.slice(group // 4 * 32, 32, dim=0).load(bs_layout)
        for tile in gl.static_range(group, group + 4):
            av = gl.amd.cdna4.buffer_load(a + tile * 128, apos, cache=".cv")
            avs = (packed >> (8 * (tile % 4))).to(gl.uint8)
            bvs = (packed_b >> (8 * (tile % 4))).to(gl.uint8)
            if tile < LDS_TILES:
                bv = lds.index(tile).load(b_layout)
            else:
                bv = tail[tile - LDS_TILES]
            acc = gl.amd.cdna4.mfma_scaled(av, avs, "e4m3", bv, bvs, "e4m3", acc)

    mb.stamp(STAGE, trace.COMPUTED)
    row = gl.arange(0, 16, gl.SliceLayout(1, mma))
    col = gl.arange(0, 32, gl.SliceLayout(0, mma))
    if SPLITS == 1:
        out = mb._words(OUT).to(gl.pointer_type(gl.bfloat16), bitcast=True)
        gl.amd.cdna4.buffer_store(
            acc.to(gl.bfloat16),
            out,
            (4 * mb.row_offset(row))[:, None] + n0 + col[None, :],
            mask=(row < R)[:, None],
            cache=".wt",
        )
    else:
        mb.store_words(
            OUT,
            (2 * mb.row_offset(row))[:, None] + split * N + n0 + col[None, :],
            acc,
            mask=(row < R)[:, None],
        )
    r = gl.arange(0, 16, flag_layout)
    mb.raise_flags_at(READY, mb.row_offset(r) + task, r < R)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _join(
    mb,
    tile,
    size: gl.constexpr,
    N: gl.constexpr,
    OUT: gl.constexpr,
    layout: gl.constexpr,
):
    return _join_at(mb, tile + gl.arange(0, size, layout), N, OUT)


@gluon.jit
def _join_at(mb, col, N: gl.constexpr, OUT: gl.constexpr):
    lo = mb.load_words(OUT, col).to(gl.float32, bitcast=True)
    hi = mb.load_words(OUT, N + col).to(gl.float32, bitcast=True)
    return (lo + hi).to(gl.bfloat16)


@gluon.jit
def _norm(mb, row, q_weight, kv_weight):
    STAGE: gl.constexpr = "qkv_norm"
    mb.stamp(STAGE, trace.START)
    # Match the blocked layouts of the two reductions in Triton.
    layout: gl.constexpr = gl.BlockedLayout([1], [64], [4], [0])
    row_mb = mb.row(row)
    q_layout: gl.constexpr = gl.BlockedLayout([8], [64], [4], [0])
    k_layout: gl.constexpr = gl.BlockedLayout([2], [64], [4], [0])
    qw = gl.load(q_weight + gl.arange(0, _Q, q_layout)).to(gl.float32)
    kw = gl.load(kv_weight + gl.arange(0, _LATENT, k_layout)).to(gl.float32)
    f = gl.arange(0, 256, layout)
    row_mb.poll_flags("qa_ready", gl.minimum(f, 163))
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    q = _join(row_mb, 0, _Q, _QKV, "qa_partial", q_layout).to(gl.float32)
    k = _join(row_mb, _Q, _LATENT, _QKV, "qa_partial", k_layout).to(gl.float32)
    q = (q * gl.rsqrt(gl.sum(q * q, 0) / _Q + _EPS) * qw).to(gl.bfloat16)
    k = (k * gl.rsqrt(gl.sum(k * k, 0) / _LATENT + _EPS) * kw).to(gl.bfloat16)
    qr = gl.reshape(q.to(gl.float32), [64, 32])
    qr = gl.convert_layout(qr, mx.block_layout(gl.num_warps()))
    k_rope = _join(row_mb, _Q + _LATENT, _ROPE, _QKV, "qa_partial", layout)
    codes, scales = mxfp8.dense_codes(qr)
    mb.stamp(STAGE, trace.COMPUTED)
    _write_codes(row_mb, codes, scales, 0, _Q, 64, "q_codes", "q_codes_ready")
    mx.put_bf16(row_mb, "kv_norm", 0, k)
    mx.put_bf16(row_mb, "kv_norm", _LATENT // 2, k_rope)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _absorb_issue(mb, task, w_kc, W0: gl.constexpr, WK: gl.constexpr, WN: gl.constexpr):
    STAGE: gl.constexpr = "absorb"
    mb.stamp(STAGE, trace.START)
    head = task // 8
    n0 = task % 8 * 64
    mma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[1, 4]
    )
    b_layout: gl.constexpr = gl.DotOperandLayout(1, mma, 8)
    k128 = gl.arange(0, 128, gl.SliceLayout(1, b_layout))
    k64 = gl.arange(0, 64, gl.SliceLayout(1, b_layout))
    n = gl.arange(0, 64, gl.SliceLayout(0, b_layout))
    w = w_kc + head * W0 + n0 * WN
    low = gl.load(w + k128[:, None] * WK + n[None, :] * WN)
    high = gl.load(w + (128 + k64[:, None]) * WK + n[None, :] * WN)
    gl.amd.hint.sched_barrier()
    return low, high


@gluon.jit
def _absorb_finish(mb, task, query, low, high):
    STAGE: gl.constexpr = "absorb"
    R: gl.constexpr = schedule.rows(mb.plan)
    head = task // 8
    n0 = task % 8 * 64
    mma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[1, 4]
    )
    a_layout: gl.constexpr = gl.DotOperandLayout(0, mma, 8)
    flag_layout: gl.constexpr = gl.BlockedLayout([1, 1], [4, 16], [4, 1], [1, 0])
    row = gl.arange(0, 16, gl.SliceLayout(1, flag_layout))
    flags = gl.arange(0, 16, gl.SliceLayout(0, flag_layout))
    row_at = mb.row_offset(gl.minimum(row, R - 1))
    mb.poll_flags(
        "q_b_ready", row_at[:, None] + head * 16 + gl.minimum(flags, 11)[None, :]
    )
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    # Each lane joins four consecutive K values.
    layout: gl.constexpr = gl.BlockedLayout([1, 4], [4, 16], [4, 1], [1, 0])
    row_at = gl.convert_layout(row_at, gl.SliceLayout(1, layout))
    k0 = gl.arange(0, 128, gl.SliceLayout(0, layout))
    k1 = gl.arange(0, 64, gl.SliceLayout(0, layout)) + 128
    a0 = 2 * row_at[:, None] + head * _HEAD + k0[None, :]
    a1 = 2 * row_at[:, None] + head * _HEAD + k1[None, :]
    x0 = _join_at(mb, a0, _Q_B, "q_b_partial")
    x1 = _join_at(mb, a1, _Q_B, "q_b_partial")
    acc = gl.amd.cdna4.mfma(
        gl.convert_layout(x0, a_layout), low, gl.zeros((16, 64), gl.float32, mma)
    )
    acc = gl.amd.cdna4.mfma(gl.convert_layout(x1, a_layout), high, acc)
    mb.stamp(STAGE, trace.COMPUTED)
    r = gl.arange(0, 16, gl.SliceLayout(1, mma))
    c = gl.arange(0, 64, gl.SliceLayout(0, mma))
    gl.store(
        query + r[:, None].to(gl.int64) * (_HEADS * _KV) + head * _KV + n0 + c[None, :],
        acc.to(gl.bfloat16),
        mask=(r < R)[:, None],
    )
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _absorb(
    mb, task, w_kc, query, W0: gl.constexpr, WK: gl.constexpr, WN: gl.constexpr
):
    low, high = _absorb_issue(mb, task, w_kc, W0, WK, WN)
    _absorb_finish(mb, task, query, low, high)


@gluon.jit
def _rotate_store(mb, task, rotary, query, cache, slots, page_stride):
    STAGE: gl.constexpr = "rope_store"
    mb.stamp(STAGE, trace.START)
    row, head, _ = schedule.row_task(mb.plan, task, _HEADS + 1)
    row_mb = mb.row(row)
    layout: gl.constexpr = gl.BlockedLayout([1], [64], [4], [0])
    c = gl.arange(0, 32, layout)
    cos_axis = gl.load(rotary.axes + c)
    sin_axis = gl.load(rotary.axes + c + 32)
    cos_pos = gl.load(
        rotary.positions
        + cos_axis * rotary.stride_axis
        + row.to(gl.int64) * rotary.stride_row
    )
    sin_pos = gl.load(
        rotary.positions
        + sin_axis * rotary.stride_axis
        + row.to(gl.int64) * rotary.stride_row
    )
    cos = gl.load(rotary.table + cos_pos * _ROPE + c).to(gl.float32)
    sin = gl.load(rotary.table + sin_pos * _ROPE + 32 + c).to(gl.float32)
    if head < _HEADS:
        f = gl.arange(0, 4, layout)
        row_mb.poll_flags("q_b_ready", head * 16 + 12 + f)
        gl.barrier()
        q0 = head * _HEAD + _NOPE + 2 * c
        mb.stamp(STAGE, trace.READY)
        x0 = _join_at(row_mb, q0, _Q_B, "q_b_partial").to(gl.float32)
        x1 = _join_at(row_mb, q0 + 1, _Q_B, "q_b_partial").to(gl.float32)
        dst = query + row.to(gl.int64) * (_HEADS * _KV) + head * _KV + _LATENT
    else:
        slot = gl.load(slots + row).to(gl.int64)
        dst = cache + slot // _PAGE * page_stride + slot % _PAGE * _KV + _LATENT
        k = gl.arange(0, _LATENT // 2, layout)
        latent, bits = row_mb.poll_many(("kv_norm", "kv_norm"), (k, _LATENT // 2 + c))
        mb.stamp(STAGE, trace.READY)
        gl.store(
            (dst - _LATENT).to(gl.pointer_type(gl.int32), bitcast=True) + k, latent
        )
        x0 = mx.bf16_half(bits, 0)
        x1 = mx.bf16_half(bits, 1)
    y0 = gl.fma(x0, cos, -x1 * sin)
    y1 = gl.fma(x1, cos, x0 * sin)
    mb.stamp(STAGE, trace.COMPUTED)
    gl.store(dst + 2 * c, y0)
    gl.store(dst + 2 * c + 1, y1)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _index_gemv(mb, vector, matrix, M: gl.constexpr, STAGE: gl.constexpr):
    mb.stamp(STAGE, trace.START)
    gl.static_assert(_H == 256 * 24 and M * _H * 2 < 2**31)
    MP: gl.constexpr = triton.next_power_of_2(M)
    layout: gl.constexpr = gl.BlockedLayout([1, 8], [1, 64], [1, 4], [1, 0])
    row = gl.arange(0, MP, gl.SliceLayout(1, layout))
    col = gl.arange(0, 2048, gl.SliceLayout(0, layout))
    # Match the router's 24 consecutive K values per lane and its reduction tree.
    k = col // 8 * 24 + col % 8
    a = ()
    b = ()
    for j in gl.static_range(3):
        at = k[None, :] + j * 8
        a += (gl.amd.cdna4.buffer_load(vector, at),)
        b += (
            gl.amd.cdna4.buffer_load(
                matrix, row[:, None] * _H + at, mask=(row < M)[:, None], other=0.0
            ),
        )
    # Without this hint the LLVM scheduler moves the first multiplies up between
    # these loads. Each of them then waits for its own load.
    gl.amd.hint.sched_barrier()
    mb.stamp(STAGE, trace.READY)
    for j in gl.static_range(3):
        x = moe_ffn._unpack(a[j])
        y = moe_ffn._unpack(b[j])
        if j == 0:
            acc = gl.zeros((MP, 256), gl.float32, y[0].type.layout)
        for i in gl.static_range(8):
            acc = gl.fma(x[i].to(gl.float32), y[i].to(gl.float32), acc)
    total = gl.sum(acc, 1)
    mb.stamp(STAGE, trace.COMPUTED)
    return gl.arange(0, MP, total.type.layout), total


@gluon.jit
def _index_weights(mb, hidden, weight, dst):
    R: gl.constexpr = schedule.rows(mb.plan)
    head, active = schedule.stage_task(mb.plan, "index_weights")
    if active:
        # The last 32 rows of merged WK are the head projection.
        n = _INDEX_DIM + head
        row, value = _index_gemv(
            mb, weight + n.to(gl.int64) * _H, hidden, R, "index_weights"
        )
        gl.store(dst + row.to(gl.int64) * _INDEX_HEADS + head, value, row < R)
        if R == 1:
            mb.put("merged_wk", n + row, value.to(gl.bfloat16).to(gl.float32))
        mb.stamp("index_weights", trace.END)
    if R == 1:
        task, projecting = schedule.stage_task(mb.plan, "merged_wk")
        if projecting:
            n0 = task * 4
            col, key = _index_gemv(
                mb, hidden, weight + n0.to(gl.int64) * _H, 4, "merged_wk"
            )
            mb.put("merged_wk", n0 + col, key.to(gl.bfloat16).to(gl.float32))
            mb.stamp("merged_wk", trace.END)


@gluon.jit
def _index_wk(mb, task, hidden, weight):
    STAGE: gl.constexpr = "index_wk"
    R: gl.constexpr = schedule.rows(mb.plan)
    mb.stamp(STAGE, trace.START)
    split = task % _WK_SPLITS
    n0 = task // _WK_SPLITS * 32
    k0 = split * (_H // _WK_SPLITS)
    mma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 32], transposed=True, warps_per_cta=[2, 2]
    )
    al: gl.constexpr = gl.DotOperandLayout(0, mma, 8)
    bl: gl.constexpr = gl.DotOperandLayout(1, mma, 8)
    bk = gl.arange(0, 256, gl.SliceLayout(1, bl))
    bn = gl.arange(0, 32, gl.SliceLayout(0, bl))
    w = weight + n0.to(gl.int64) * _H + k0
    b = ()
    for t in gl.static_range(3):
        b += (gl.amd.cdna4.buffer_load(w + t * 256, bk[:, None] + bn[None, :] * _H),)
    gl.amd.hint.sched_barrier()
    row = gl.arange(0, 32, gl.SliceLayout(1, al))
    k = gl.arange(0, 256, gl.SliceLayout(0, al))
    acc = gl.zeros((32, 32), gl.float32, mma)
    for t in gl.static_range(3):
        a = gl.amd.cdna4.buffer_load(
            hidden + k0 + t * 256,
            row[:, None] * _H + k[None, :],
            mask=(row < R)[:, None],
            other=0.0,
        )
        if t == 0:
            mb.stamp(STAGE, trace.READY)
        acc = gl.amd.cdna4.mfma(a, b[t], acc)
    mb.stamp(STAGE, trace.COMPUTED)
    m = gl.arange(0, 32, gl.SliceLayout(1, mma))
    n = gl.arange(0, 32, gl.SliceLayout(0, mma))
    mb.store_words(
        "wk_partial",
        (2 * mb.row_offset(m))[:, None] + split * _WK_N + n0 + n[None, :],
        acc,
        mask=(m < R)[:, None],
    )
    rows = gl.arange(0, 32, gl.BlockedLayout([1], [64], [4], [0]))
    mb.raise_flags_at("wk_ready", mb.row_offset(rows) + task, rows < R)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _merge_key_stats(mean, m2, lane, shift: gl.constexpr, count: gl.constexpr):
    peer = (lane + shift) % 32
    right_mean = gl.gather(mean, peer, 0)
    right_m2 = gl.gather(m2, peer, 0)
    delta = mean - right_mean
    m2 = gl.fma(arithmetic_fence(delta * delta) * count, 0.5, m2 + right_m2)
    mean = gl.fma(0.5, right_mean, arithmetic_fence(mean * 0.5))
    return mean, m2


@gluon.jit
def _key_layernorm(key, gain, bias):
    # ATen's float32 vectorized LayerNorm reads four adjacent values per
    # lane and combines Welford states in decreasing lane-distance order.
    layout: gl.constexpr = gl.BlockedLayout([1], [64], [4], [0])
    lane = gl.arange(0, 32, layout)
    packed = gl.convert_layout(key, gl.BlockedLayout([4], [64], [4], [0]))
    values = packed.reshape((32, 2, 2))
    even, odd = gl.split(values)
    a, c = gl.split(even)
    b, d = gl.split(odd)
    values4 = (a, b, c, d)
    mean = gl.full((32,), 0.0, gl.float32, layout)
    m2 = gl.full((32,), 0.0, gl.float32, layout)
    for j in gl.static_range(4):
        x = gl.convert_layout(values4[j], layout)
        delta = x - mean
        mean = gl.fma(delta, hw_rcp(gl.full((32,), j + 1, gl.float32, layout)), mean)
        m2 += arithmetic_fence(delta * (x - mean))
    # Lane 32 and the other waves hold empty states at width 128.
    mean = gl.fma(gl.full((32,), 0.0, gl.float32, layout), 0.0, mean)
    m2 = gl.fma(arithmetic_fence(mean * mean) * 0.0, 1.0, m2)
    for j in gl.static_range(5):
        mean, m2 = _merge_key_stats(mean, m2, lane, 16 >> j, 4 << j)
    first = gl.full((1,), 0, gl.int32, layout)
    center = gl.sum(gl.gather(mean, first, 0), 0)
    variance = gl.sum(gl.gather(m2, first, 0), 0) * (1.0 / 128.0)
    # Scaling by 2^-7 needs no fence. A scalar fence here can lose the
    # VGPR result on gfx950 and leave the unscaled M2 in the SGPR.
    inv = gl.rsqrt(variance + 1e-6)
    normalized = arithmetic_fence((key - center) * inv)
    return gl.fma(normalized, gain, bias).to(gl.bfloat16)


@gluon.jit
def _index_butterfly(values, columns, shift: gl.constexpr):
    peer = gl.gather(values, columns ^ shift, 0)
    return gl.where(columns & shift == 0, values + peer, peer - values)


@gluon.jit
def _index_rotate_hadamard(row, values, rotary):
    layout: gl.constexpr = values.type.layout
    c = gl.arange(0, _INDEX_DIM, layout)
    pair = (c % _ROPE) // 2
    cos_axis = gl.load(rotary.axes + pair)
    sin_axis = gl.load(rotary.axes + _ROPE // 2 + pair)
    base = rotary.positions + row.to(gl.int64) * rotary.stride_row
    cos_pos = gl.load(base + cos_axis * rotary.stride_axis)
    sin_pos = gl.load(base + sin_axis * rotary.stride_axis)
    cos = gl.load(rotary.table + cos_pos * _ROPE + pair).to(gl.float32)
    sin = gl.load(rotary.table + sin_pos * _ROPE + _ROPE // 2 + pair).to(gl.float32)
    x = values.to(gl.float32)
    mate = gl.gather(x, c ^ 1, 0)
    y = gl.fma(x, cos, gl.where(c % 2 == 0, -mate, mate) * sin)
    x = gl.where(c < _ROPE, y.to(gl.bfloat16), values).to(gl.float32)
    # Use the same butterfly order as the length-128 regular transform.
    for stride in gl.static_range(7):
        x = _index_butterfly(x, c, (8, 4, 2, 1, 16, 32, 64)[stride])
    return (x * (128**-0.5)).to(gl.bfloat16)


@gluon.jit
def _index_q_out(mb, task, dst, rotary):
    STAGE: gl.constexpr = "index_q_rope_hadamard"
    mb.stamp(STAGE, trace.START)
    row, head, _ = schedule.row_task(mb.plan, task, _INDEX_HEADS)
    row_mb = mb.row(row)
    layout: gl.constexpr = gl.BlockedLayout([2], [64], [4], [0])
    c = gl.arange(0, _INDEX_DIM, layout)
    tile = gl.arange(0, 4, layout)
    row_mb.poll_flags("ix_q_ready", head * 4 + tile)
    gl.barrier()
    mb.stamp(STAGE, trace.READY)
    src = row_mb._words("ix_q").to(gl.pointer_type(gl.bfloat16), bitcast=True)
    val = gl.amd.cdna4.buffer_load(src, head * _INDEX_DIM + c, cache=".cv")
    val = _index_rotate_hadamard(row, val, rotary)
    mb.stamp(STAGE, trace.COMPUTED)
    gl.store(dst + row.to(gl.int64) * _INDEX_Q + head * _INDEX_DIM + c, val)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _index_k_out(mb, row, wk, gain, bias, rotary, slots, cache, page_stride):
    STAGE: gl.constexpr = "index_k_norm_rope_store"
    mb.stamp(STAGE, trace.START)
    row_mb = mb.row(row)
    layout: gl.constexpr = gl.BlockedLayout([2], [64], [4], [0])
    c = gl.arange(0, _INDEX_DIM, layout)
    gamma = gl.load(gain + c)
    beta = gl.load(bias + c)
    slot = gl.load(slots + row).to(gl.int64)
    gl.amd.hint.sched_barrier()
    if schedule.has_stage(mb.plan, "merged_wk"):
        key = row_mb.poll("merged_wk", c).to(gl.float32, bitcast=True)
    elif schedule.rows(mb.plan) == 1:
        key = gl.load(wk + c).to(gl.float32)
    else:
        f = gl.arange(0, 32, layout)
        row_mb.poll_flags("wk_ready", f)
        gl.barrier()
        key = row_mb.load_words("wk_partial", c).to(gl.float32, bitcast=True)
        for split in gl.static_range(1, _WK_SPLITS):
            key += row_mb.load_words("wk_partial", split * _WK_N + c).to(
                gl.float32, bitcast=True
            )
        key = key.to(gl.bfloat16).to(gl.float32)
    mb.stamp(STAGE, trace.READY)
    key = _key_layernorm(key, gamma, beta)
    key = _index_rotate_hadamard(row, key, rotary).to(gl.float32)
    scale = gl.maximum(gl.max(gl.abs(key), 0), 1e-10) / 448.0
    codes = gl.clamp(key / scale, -448.0, 448.0).to(gl.float8e4nv)
    mb.stamp(STAGE, trace.COMPUTED)
    page = cache + slot // _PAGE * page_stride
    at = slot % _PAGE
    gl.store(page + at * _INDEX_DIM + c, codes.to(gl.uint8, bitcast=True))
    scale_ptr = (page + _PAGE * _INDEX_DIM).to(
        gl.pointer_type(gl.float32), bitcast=True
    )
    gl.store(scale_ptr + at, scale)
    mb.stamp(STAGE, trace.END)


@gluon.jit
def _index_q_project(mb, task, weight, scale):
    _projection(
        mb,
        task,
        weight,
        scale,
        _Q,
        _INDEX_Q,
        1,
        "q_codes",
        "q_codes_ready",
        1,
        "ix_q",
        "ix_q_ready",
        "index_q",
    )


@gluon.jit
def _index_front(
    mb,
    inputs,
    query,
    index_query,
    stride_axis,
    stride_row,
    index_page_stride,
    W0: gl.constexpr,
    WK: gl.constexpr,
    WN: gl.constexpr,
):
    task, projecting = schedule.stage_task(mb.plan, "index_q")
    absorb, absorbing = schedule.stage_task(mb.plan, "absorb")
    if absorbing:
        low, high = _absorb_issue(mb, absorb, inputs[7], W0, WK, WN)
        _index_q_project(mb, task, inputs[13], inputs[14])
        _absorb_finish(mb, absorb, query, low, high)
    elif projecting:
        _index_q_project(mb, task, inputs[13], inputs[14])
    rotary = _Rotary(inputs[8], inputs[19], inputs[18], stride_axis, stride_row)
    task, active = schedule.stage_task(mb.plan, "index_q_rope_hadamard")
    if active:
        _index_q_out(mb, task, index_query, rotary)
    task, active = schedule.stage_task(mb.plan, "index_k_norm_rope_store")
    if active:
        _index_k_out(
            mb,
            task,
            inputs[15],
            inputs[16],
            inputs[17],
            rotary,
            inputs[20],
            inputs[21],
            index_page_stride,
        )


def _launch_metadata(grid, kernel, args):
    return {"name": f"{kernel.name} (rows={args['PLAN'].plan.rows})"}


@gluon.jit(
    launch_metadata=_launch_metadata,
    do_not_specialize=["index_page_stride", "stride_axis", "stride_row", "page_stride"],
)
def gluon_glm_loop_attn_front_gfx950(
    scratch,
    steps,
    inputs,
    query,
    index_query,
    index_page_stride,
    stride_axis,
    stride_row,
    page_stride,
    ticks,
    stuck,
    W0: gl.constexpr,
    WK: gl.constexpr,
    WN: gl.constexpr,
    PLAN: gl.constexpr,
):
    counter = steps + gl.program_id(0)
    step = gl.load(counter, cache_modifier=".cv").to(gl.uint32)
    # Every wave must see the old counter before lane zero writes it.
    wait_vmem()
    gl.barrier()
    gl.store(counter, mailbox.next_count(step).to(gl.int32), cache_modifier=".wt")
    stamps = trace.allocate(ticks)
    mb = mailbox.Mailbox(scratch, mailbox.count_tag(step), PLAN, stamps, None, stuck)
    if not schedule.has_stage(PLAN, "index_q"):
        # Give the quantization stores a head start on the three weight streams.
        schedule.head_sleep(PLAN, "attn_quant", "qkv_norm", 64)
    if schedule.has_stage(PLAN, "index_weights"):
        _index_weights(mb, inputs[0], inputs[15], inputs[22])
    if schedule.has_stage(PLAN, "index_wk"):
        task, active = schedule.stage_task(PLAN, "index_wk")
        if active:
            _index_wk(mb, task, inputs[0], inputs[15])
    task, active = schedule.stage_task(PLAN, "attn_quant")
    if active:
        _input_quant(mb, task, inputs[0])
    task, active = schedule.stage_task(PLAN, "qkv_a")
    if active:
        _projection(
            mb,
            task,
            inputs[1],
            inputs[2],
            _H,
            _QKV,
            2,
            "norm_codes",
            "norm_ready",
            1 if schedule.has_stage(PLAN, "index_q") else 8,
            "qa_partial",
            "qa_ready",
            "qkv_a",
        )
    task, active = schedule.stage_task(PLAN, "qkv_norm")
    if active:
        _norm(mb, task, inputs[3], inputs[4])
    task, active = schedule.stage_task(PLAN, "q_b")
    if active:
        _projection(
            mb,
            task,
            inputs[5],
            inputs[6],
            _Q,
            _Q_B,
            2,
            "q_codes",
            "q_codes_ready",
            1,
            "q_b_partial",
            "q_b_ready",
            "q_b",
        )
    if schedule.has_stage(PLAN, "index_q"):
        _index_front(
            mb,
            inputs,
            query,
            index_query,
            stride_axis,
            stride_row,
            index_page_stride,
            W0,
            WK,
            WN,
        )
    else:
        task, active = schedule.stage_task(PLAN, "absorb")
        if active:
            _absorb(mb, task, inputs[7], query, W0, WK, WN)
    task, active = schedule.stage_task(PLAN, "rope_store")
    if active:
        _rotate_store(
            mb,
            task,
            _Rotary(*inputs[8:11], stride_axis, stride_row),
            query,
            inputs[12],
            inputs[11],
            page_stride,
        )
    trace.flush(stamps, ticks)


def _check_index_inputs(inputs, buffers, rows, kind):
    width, heads, head_dim = int(_INDEX_Q), int(_INDEX_HEADS), int(_INDEX_DIM)
    wk_columns = int(_WK_N)
    for name, shape, dtype in (
        ("index_q_weight", (width, 2048), torch.float8_e4m3fn),
        ("index_q_scale", (width, 64), torch.uint8),
        (
            "index_wk",
            (1, wk_columns) if kind == "I" and rows == 1 else (wk_columns, 6144),
            torch.bfloat16,
        ),
        ("index_norm_weight", (head_dim,), torch.float32),
        ("index_norm_bias", (head_dim,), torch.float32),
        ("index_rope_axes", (64,), torch.int64),
        ("index_write_slots", (rows,), torch.int64),
    ):
        value = inputs[name]
        if value.shape != shape or value.dtype != dtype or not value.is_contiguous():
            raise ValueError(f"expected contiguous {name} {shape} {dtype}")
    weights = (
        inputs["index_head_weights"] if kind == "I" else buffers.index_head_weights
    )
    if (
        weights is None
        or weights.shape != (rows, heads)
        or weights.dtype != torch.float32
        or weights.device != buffers.query.device
        or not weights.is_contiguous()
    ):
        raise ValueError("expected contiguous FP32 index_head_weights [rows, 32]")
    table = inputs["index_cos_sin_cache"]
    if (
        table.ndim != 2
        or table.shape[1] != 64
        or table.dtype not in (torch.bfloat16, torch.float32)
        or not table.is_contiguous()
    ):
        raise ValueError(
            "expected contiguous BF16 or FP32 index_cos_sin_cache [positions, 64]"
        )
    cache = inputs["index_cache"]
    if (
        cache.ndim != 2
        or cache.shape[1] != int(_PAGE) * (head_dim + 4)
        or cache.dtype != torch.uint8
        or cache.stride(1) != 1
        or cache.stride(0) % 4
        or cache.storage_offset() % 4
    ):
        raise ValueError("expected 4-byte-aligned uint8 index pages of 8448 bytes")
    query = buffers.index_query
    if (
        query is None
        or query.shape != (rows, heads, head_dim)
        or query.dtype != torch.bfloat16
        or query.device != cache.device
        or not query.is_contiguous()
    ):
        raise ValueError("expected contiguous BF16 index query [rows, 32, 128]")
    return cache.stride(0), weights


def launch_gluon_glm_loop_attn_front_gfx950(
    plan: Plan,
    buffers: AttnFrontBuffers,
    inputs: dict[str, torch.Tensor],
    *,
    ticks: torch.Tensor | None,
    stuck: torch.Tensor | None,
) -> dict[str, torch.Tensor]:
    """Run the planned attention front and return its live outputs.

    Args:
        plan: Attention front plan for this token row count.
        buffers: Reusable query, scratch and step tensors for the plan.
        inputs: Tensors in INPUT_KEYS for this kind. Slots index distinct rows.
            Pass the original RoPE table and its MRoPE axis indices.
        ticks: Optional int64 trace tensor [grid, EVENTS, NUM_WARPS].
        stuck: Optional int64 buffer for poll timeout records.

    Returns:
        The query and aliased cache. Kinds I and Ib add index query, weights and cache.
    """
    args, options, outputs = _front_call(plan, buffers, inputs, ticks, stuck)
    gluon_glm_loop_attn_front_gfx950[(plan.grid,)](*args, **options)
    return outputs


def compile_gluon_glm_loop_attn_front_gfx950(
    plan: Plan, buffers: AttnFrontBuffers, inputs: dict[str, torch.Tensor]
) -> None:
    """Compile and load the binary of the launch with these arguments."""
    args, options, _ = _front_call(plan, buffers, inputs, None, None)
    compile_ahead(gluon_glm_loop_attn_front_gfx950, *args, **options)


def _front_call(plan, buffers, inputs, ticks, stuck):
    """Check a launch. Return its arguments, compile options and outputs."""
    r = plan.rows
    kind = "I" if plan.has_stage("index_q") else "S"
    if plan.has_stage("index_weights"):
        kind = "Ib"
    if plan != attn_front_plan(kind, r, poll_timeout_shift=plan.poll_timeout_shift):
        raise ValueError(f"expected a complete kind {kind} plan")
    if inputs.keys() != set(INPUT_KEYS[kind]):
        raise ValueError(f"expected input keys {INPUT_KEYS[kind]}")
    device = buffers.query.device
    if (
        device.type == "cuda"
        and torch.cuda.get_device_properties(device).multi_processor_count * 2
        < plan.grid
    ):
        raise ValueError("attention front needs at least 256 available compute units")
    bf, q = torch.bfloat16, torch.float8_e4m3fn
    specs = (
        ((r, 6144), bf),
        ((2624, 6144), q),
        ((2624, 192), torch.uint8),
        ((2048,), bf),
        ((512,), bf),
        ((2048, 2048), q),
        ((2048, 64), torch.uint8),
    )
    for name, (shape, dtype) in zip(INPUT_KEYS["S"][:7], specs, strict=True):
        x = inputs[name]
        if x.shape != shape or x.dtype != dtype or not x.is_contiguous():
            raise ValueError(f"expected contiguous {name} {shape} {dtype}")

    w = inputs["w_kc"]
    pos = inputs["positions"]
    axes = inputs["rope_axes"]
    table = inputs["cos_sin_cache"]
    slots = inputs["write_slots"]
    cache_tensor = inputs["kv_cache"]
    if w.shape != (8, 192, 512) or w.dtype != bf:
        raise ValueError("expected BF16 w_kc [8, 192, 512]")
    if pos.shape not in ((r,), (3, r)) or pos.dtype != torch.int64:
        raise ValueError("expected int64 positions [rows] or [3, rows]")
    if axes.shape != (64,) or axes.dtype != torch.int64 or not axes.is_contiguous():
        raise ValueError("expected contiguous int64 rope_axes [64]")
    if (
        table.ndim != 2
        or table.shape[1] != 64
        or table.dtype not in (bf, torch.float32)
        or not table.is_contiguous()
    ):
        raise ValueError(
            "expected contiguous FP32 or BF16 cos_sin_cache [positions, 64]"
        )
    if slots.shape != (r,) or slots.dtype != torch.int64 or not slots.is_contiguous():
        raise ValueError("expected contiguous int64 write_slots [rows]")
    if (
        cache_tensor.ndim != 3
        or cache_tensor.shape[1:] != (64, 576)
        or cache_tensor.stride()[1:] != (576, 1)
        or cache_tensor.dtype != bf
    ):
        raise ValueError("expected BF16 kv_cache [pages, 64, 576] with dense pages")
    if any(x.device != device for x in inputs.values()):
        raise ValueError("all attention front inputs must share the buffer device")
    for x, shape, dtype in (
        (buffers.query, (r, 8, 576), bf),
        (buffers.scratch, (plan.scratch_pairs,), torch.int64),
        (buffers.steps, (plan.grid,), torch.int32),
        (ticks, (plan.grid, int(trace.EVENTS), NUM_WARPS), torch.int64),
        (stuck, (plan.grid * NUM_WARPS + 1, mailbox.STUCK_WORDS), torch.int64),
    ):
        if x is not None and (
            x.shape != shape
            or x.dtype != dtype
            # The stuck records are host memory (``stuck.stuck_buffer``).
            or (x is not stuck and x.device != device)
            or not x.is_contiguous()
        ):
            raise ValueError(f"expected contiguous buffer {shape} {dtype} on {device}")

    index_page_stride = 0
    operands = inputs
    if kind in ("I", "Ib"):
        index_page_stride, weights = _check_index_inputs(inputs, buffers, r, kind)
        operands = dict(inputs, index_head_weights=weights)

    args = (
        buffers.scratch,
        buffers.steps,
        _OPERANDS["S" if kind == "S" else "I"](**operands),
        buffers.query,
        buffers.index_query,
        index_page_stride,
        0 if pos.ndim == 1 else pos.stride(0),
        pos.stride(-1),
        cache_tensor.stride(0),
        ticks,
        stuck,
        *w.stride(),
        plan.key,
    )
    options = dict(
        num_warps=NUM_WARPS,
        **extern_compile_options(),
        llvm_cl_opts="vectorize-slp=false",
    )
    outputs = (buffers.query, cache_tensor)
    if kind in ("I", "Ib"):
        outputs += (
            buffers.index_query,
            weights,
            inputs["index_cache"],
        )
    return args, options, dict(zip(OUTPUT_KEYS[kind], outputs, strict=True))
