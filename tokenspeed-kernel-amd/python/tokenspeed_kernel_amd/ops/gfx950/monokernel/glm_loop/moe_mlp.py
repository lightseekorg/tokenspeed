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


"""Shared expert projections, route fold, BF16 combine and the output storage."""

from __future__ import annotations

import math
from functools import lru_cache
from itertools import accumulate

import torch
from tokenspeed_kernel_amd._triton import aggregate, gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.monokernel import mailbox, schedule, trace
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm_loop import dims, mxfp8
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm_loop.dims import (
    _BM,
    _BN,
    _H,
    _I,
    _TOP,
)

OUTPUT_KEYS = (
    "routes",
    "counts",
    "act_codes",
    "act_scales",
    "act",
    "gate_up",
    "down",
    "fold",
    "suq",
    "suq_scales",
    "su",
    "silu",
    "sdq",
    "sdq_scales",
    "sd",
    "partial",
)
_SPLITS = gl.constexpr(8)
_TILES = gl.constexpr(2 * dims.SHARED_INTER // 64)
_MFMA = gl.constexpr(
    gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 128], transposed=True, warps_per_cta=[1, 4]
    )
)
_OUT = gl.constexpr(gl.BlockedLayout([1, 4], [4, 16], [4, 1], [1, 0]))


def _output_specs(r):
    h, i, e = dims.HIDDEN, dims.ROUTED_INTER, dims.EXPERTS
    p = r * dims.TOP_K
    bf, fp, u8 = torch.bfloat16, torch.float8_e4m3fn, torch.uint8
    return (
        ((e, p), torch.int32),
        ((e,), torch.int32),
        ((r, h), fp),
        ((r, h // 32), u8),
        ((r, h), bf),
        ((p, 2 * i), bf),
        ((p, h), bf),
        ((r, h), bf),
        ((r, h), fp),
        ((r, h // 32), u8),
        ((r, 2 * i), bf),
        ((r, i), bf),
        ((r, i), fp),
        ((r, i // 32), u8),
        ((r, h), bf),
        ((r, h), bf),
    )


@lru_cache(maxsize=16)
def _output_sizes(r):
    # Keep all starting pointers 16-byte aligned, including after sdq_scales.
    return tuple(
        (math.prod(shape) * dtype.itemsize + 15) // 16 * 16
        for shape, dtype in _output_specs(r)
    )


@lru_cache(maxsize=16)
def _output_offsets(rows):
    return tuple(accumulate(_output_sizes(rows), initial=0))[:-1]


@aggregate
class _Shared:
    w13: gl.tensor
    w13_scale: gl.tensor
    w2: gl.tensor
    w2_scale: gl.tensor
    suq: gl.tensor
    suq_scales: gl.tensor
    su: gl.tensor
    silu: gl.tensor
    sdq: gl.tensor
    sdq_scales: gl.tensor
    sd: gl.tensor
    partial: gl.tensor
    splits: gl.tensor


@gluon.jit
def _output_views(storage, offsets: gl.constexpr):
    # Types in OUTPUT_KEYS order. The host derives offsets from the
    # same aligned sizes it uses to construct the returned tensor views.
    i32: gl.constexpr = gl.pointer_type(gl.int32)
    u8: gl.constexpr = gl.pointer_type(gl.uint8)
    bf: gl.constexpr = gl.pointer_type(gl.bfloat16)
    fp: gl.constexpr = gl.pointer_type(gl.float8e4nv)
    types: gl.constexpr = (
        i32,
        i32,
        fp,
        u8,
        bf,
        bf,
        bf,
        bf,
        fp,
        u8,
        bf,
        bf,
        fp,
        u8,
        bf,
        bf,
    )
    outputs = ()
    for i in gl.static_range(len(offsets)):
        outputs += ((storage + offsets[i]).to(types[i], bitcast=True),)
    return outputs


@gluon.jit
def _weights(w, scales, n, k0, K: gl.constexpr, TILES: gl.constexpr):
    # The complete shared matrices are at most 512 x 6144 bytes.
    gl.static_assert((2 * _I if K == _H else _H) * K < 2**31)
    b: gl.constexpr = gl.DotOperandLayout(1, _MFMA, 16)
    bs: gl.constexpr = gl.amd.cdna4.get_mfma_scale_layout(b, [_BN, 4])
    row = n * _BN + gl.arange(0, _BN, gl.SliceLayout(0, b))
    k = k0 + gl.arange(0, 128, gl.SliceLayout(1, b))
    sr = n * _BN + gl.arange(0, _BN, gl.SliceLayout(1, bs))
    sk = k0 // 32 + gl.arange(0, 4, gl.SliceLayout(0, bs))
    weights = ()
    for j in gl.static_range(TILES):
        codes = gl.amd.cdna4.buffer_load(w, row[None, :] * K + k[:, None] + j * 128)
        exps = gl.amd.cdna4.buffer_load(
            scales, sr[:, None] * (K // 32) + sk[None, :] + j * 4
        )
        weights += ((codes, exps),)
    gl.amd.hint.sched_barrier()
    return weights


@gluon.jit
def _shared_dot(
    x,
    weights,
    ops,
    hidden,
    k0,
    save,
    SAVE: gl.constexpr,
    UP: gl.constexpr,
    R: gl.constexpr,
):
    # Reuse just the activation ring. Slot zero of the weight ring
    # already holds the first routed down tile.
    slots = x.reinterpret(
        gl.float8e4nv, [8, _BM, 128], gl.SwizzledSharedLayout(16, 1, 8, [1, 0])
    )
    a: gl.constexpr = gl.DotOperandLayout(0, _MFMA, 16)
    sa: gl.constexpr = gl.amd.cdna4.get_mfma_scale_layout(a, [_BM, 4])
    layout: gl.constexpr = gl.BlockedLayout([1, 8], [16, 4], [4, 1], [1, 0])
    group = gl.arange(0, _BM * 4, gl.SliceLayout(1, layout))
    col = gl.arange(0, 32, gl.SliceLayout(0, layout))
    row = group // 4
    live = row < R
    width: gl.constexpr = _H if UP else _I
    tiles: gl.constexpr = width // (128 * _SPLITS) if UP else width // 128
    # Issue the whole split before using any input. Interleaving the
    # quantizer and optional stores with loads serialized the six reads.
    inputs = ()
    for j in gl.static_range(tiles):
        g = group % 4 + j * 4
        if UP:
            idx = row * (_H // 32) + k0 // 32 + g
            at = idx[:, None] * 32 + col[None, :]
            inputs += (
                gl.amd.cdna4.buffer_load(hidden, at, mask=live[:, None], other=0.0),
            )
        else:
            idx = row * (_I // 32) + g
            at = idx[:, None] * 32 + col[None, :]
            gate_at = at + row[:, None] * _I
            gate = gl.amd.cdna4.buffer_load(
                ops.su, gate_at, mask=live[:, None], other=0.0, cache=".cv"
            )
            up = gl.amd.cdna4.buffer_load(
                ops.su, gate_at + _I, mask=live[:, None], other=0.0, cache=".cv"
            )
            inputs += ((gate, up),)
    gl.amd.hint.sched_barrier()
    scales = ()
    for j in gl.static_range(tiles):
        if UP:
            values = inputs[j]
        else:
            gate32 = inputs[j][0].to(gl.float32)
            up32 = inputs[j][1].to(gl.float32)
            sigmoid = 1.0 / (1.0 + gl.exp(-gate32))
            values = (gate32 * sigmoid * up32).to(gl.bfloat16)
        codes, exps = mxfp8.dense_codes_no_div(values.to(gl.float32))
        slots.index(j).store(gl.reshape(codes, [_BM, 128]))
        scales += (gl.convert_layout(gl.reshape(exps, [_BM, 4]), sa),)
        if SAVE:
            if save:
                idx = row * (width // 32) + k0 // 32 + group % 4 + j * 4
                at = idx[:, None] * 32 + col[None, :]
                if UP:
                    gl.store(ops.suq + at, codes, live[:, None])
                    gl.store(ops.suq_scales + idx, exps, live)
                else:
                    gl.store(ops.silu + at, values, live[:, None])
                    gl.store(ops.sdq + at, codes, live[:, None])
                    gl.store(ops.sdq_scales + idx, exps, live)
    gl.barrier()
    acc = gl.zeros((_BM, _BN), gl.float32, _MFMA)
    for j in gl.static_range(tiles):
        b, bs = weights[j]
        acc = gl.amd.cdna4.mfma_scaled(
            slots.index(j).load(a), scales[j], "e4m3", b, bs, "e4m3", acc
        )
    # The conversion can reuse the LDS that other waves still read above.
    gl.barrier()
    return gl.convert_layout(acc, _OUT)


@gluon.jit
def _offsets(n, width: gl.constexpr):
    row = gl.arange(0, _BM, gl.SliceLayout(1, _OUT))
    col = n * _BN + gl.arange(0, _BN, gl.SliceLayout(0, _OUT))
    return row[:, None] * width + col[None, :], row


@gluon.jit
def _shared_up(mb, task, ops, hidden, x, R: gl.constexpr):
    SAVE: gl.constexpr = schedule.has_stage(mb.plan, "act")
    mb.stamp("shared_up", trace.START)
    n = task % _TILES
    s = task // _TILES
    k0 = s * (_H // _SPLITS)
    weights = _weights(ops.w13, ops.w13_scale, n, k0, _H, 6)
    mb.stamp("shared_up", trace.READY)
    acc = _shared_dot(x, weights, ops, hidden, k0, n == 0, SAVE, True, R)
    at, row = _offsets(n, 2 * _I)
    gl.amd.cdna4.buffer_store(
        acc, ops.splits, s * (R * 2 * _I) + at, mask=(row < R)[:, None], cache=".wt"
    )
    mb.raise_flag("su_part", n * _SPLITS + s)
    mb.stamp("shared_up", trace.END)


@gluon.jit
def _sum_splits(parts):
    # Starting with +0 instead would lose a negative zero in split zero.
    p0, p1, p2, p3, p4, p5, p6, p7 = parts
    return p0 + p1 + p2 + p3 + p4 + p5 + p6 + p7


@gluon.jit
def _shared_reduce(mb, n, ops, R: gl.constexpr):
    mb.stamp("shared_reduce", trace.START)
    lanes: gl.constexpr = mailbox.lane_layout(gl.num_warps())
    mb.poll_flags("su_part", n * _SPLITS + gl.arange(0, _SPLITS, lanes))
    gl.barrier()
    mb.stamp("shared_reduce", trace.READY)
    at, row = _offsets(n, 2 * _I)
    live = (row < R)[:, None]
    parts = ()
    for s in gl.static_range(_SPLITS):
        parts += (
            gl.amd.cdna4.buffer_load(
                ops.splits, s * (R * 2 * _I) + at, mask=live, other=0.0, cache=".cv"
            ),
        )
    gl.amd.hint.sched_barrier()
    acc = _sum_splits(parts)
    gl.amd.cdna4.buffer_store(acc.to(gl.bfloat16), ops.su, at, mask=live, cache=".wt")
    mb.raise_flag("su_ready", n)
    mb.stamp("shared_reduce", trace.END)


@gluon.jit
def _shared_down(mb, n, ops, x, R: gl.constexpr):
    SAVE: gl.constexpr = schedule.has_stage(mb.plan, "act")
    mb.stamp("shared_down", trace.START)
    weights = _weights(ops.w2, ops.w2_scale, n, 0, _I, 2)
    lanes: gl.constexpr = mailbox.lane_layout(gl.num_warps())
    mb.poll_flags("su_ready", gl.arange(0, _TILES, lanes))
    gl.barrier()
    mb.stamp("shared_down", trace.READY)
    sd = _shared_dot(x, weights, ops, None, 0, n == 0, SAVE, False, R).to(gl.bfloat16)
    if SAVE:
        at, row = _offsets(n, _H)
        gl.store(ops.sd + at, sd, (row < R)[:, None])
    mb.stamp("shared_down", trace.END)
    return sd


@gluon.jit
def _fold(mb, ops, n, total, sd, partial, R: gl.constexpr):
    mb.stamp("fold", trace.START)
    lanes: gl.constexpr = mailbox.lane_layout(gl.num_warps())
    u = gl.arange(0, _BM * _TOP, lanes)
    mb.poll_flags("down_ready", n * (R * _TOP) + gl.where(u < total, u, 0))
    gl.barrier()
    mb.stamp("fold", trace.READY)
    layout: gl.constexpr = _OUT
    # Buffer offsets span the fixed 16 x 8 route tile, at most 1.5 MiB.
    gl.static_assert(_BM * _TOP * _H * 2 < 2**31)
    row = gl.arange(0, _BM, gl.SliceLayout(1, layout))
    col = n * _BN + gl.arange(0, _BN, gl.SliceLayout(0, layout))
    # Issue all eight slots together. Global .cv loads wait after each slot.
    slots = ()
    for j in gl.static_range(_TOP):
        at = (row[:, None] * _TOP + j) * _H + col[None, :]
        slots += (
            gl.amd.cdna4.buffer_load(
                ops.down, at, mask=(row < R)[:, None], other=0.0, cache=".cv"
            ),
        )
    gl.amd.hint.sched_barrier()
    acc = gl.zeros((_BM, _BN), gl.float32, layout)
    for j in gl.static_range(_TOP):
        acc += slots[j].to(gl.float32)
    mb.stamp("fold", trace.COMPUTED)

    at = row[:, None] * _H + col[None, :]
    fold = acc.to(gl.bfloat16)
    if schedule.has_stage(mb.plan, "act"):
        gl.store(ops.fold + at, fold, (row < R)[:, None])
    combined = fold.to(gl.float32) + sd.to(gl.float32)
    gl.store(partial + at, combined.to(gl.bfloat16), (row < R)[:, None])
    mb.stamp("fold", trace.END)
