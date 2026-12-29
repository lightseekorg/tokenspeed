# SPDX-License-Identifier: MIT AND Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 LightSeek Foundation
# SPDX-FileCopyrightText: Copyright 2026 SGLang contributors
#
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


"""The router, shared-expert gate/up and latent projections.

They read the post-attention rows in quarters of 1792 columns, with
zero-seeded wave sums and BF16 handoffs. The router takes the mixed rows
times the norm weight before the norm's 1 / rms is known and scales its
logits by it; the latent and shared projections take the normalized rows.
The latent rows are quantized to MXFP4 with the ceil(amax / 6) E8M0 scale
rule.

Modified from sgl-amd-mono (https://github.com/sgl-project/sgl-amd-mono, Apache
License 2.0) at b9f40eb562f449ce08c030df200f97c7ea716511:
``kimi_k3/gfx950/layer.py`` and ``stages/moe.py``.
"""

from tokenspeed_kernel_amd._triton import gl, gluon
from tokenspeed_kernel_amd.ops.gfx950.kimi_k3.moe_tail._stages.common import (
    bf16_round,
    gemv_dot,
    gemv_dot_part,
    gemv_loads_strided,
    gemv_reduce,
    put_pair,
    thread_ids,
    wave_pending,
)
from tokenspeed_kernel_amd.ops.gfx950.kimi_k3.moe_tail._stages.lds import store_mask_i32
from tokenspeed_kernel_amd.ops.gfx950.kimi_k3.moe_tail._stages.polls import poll_pairs
from tokenspeed_kernel_amd.ops.gfx950.kimi_k3.moe_tail._stages.route import shuffle
from tokenspeed_kernel_amd.ops.gfx950.kimi_k3.moe_tail._stages.staging import (
    poll_rows_to_lds,
    rows_to_lds,
)


@gluon.jit
def row_sum(red, row, token):
    value = gl.full(row.shape, 0, gl.float32, row.type.layout)
    for wave in gl.static_range(8):
        value = value + red.gather(wave * 256 + row // 4 * 64 + token * 4 + row % 4, 0)
    return value


@gluon.jit
def row_rs(msq, red, token, tag, S: gl.constexpr, OUT_EPS: gl.constexpr, guard):
    """Each row's post-attention-norm 1 / rms from the mix slices' published
    sums of squares, by :func:`stage_mix`'s steps (the same bits)."""
    tid = thread_ids()
    g, tt = tid // S, tid % S
    idx = ()
    for k in gl.static_range(7):
        idx += (((g * 7 + k) * S + tt),)
    got = poll_pairs(msq, idx, tag, tid < 8 * S, "gpu", guard)
    total = got[0]
    for k in gl.static_range(1, 7):
        total = total + got[k]
    red.scatter(total, gl.where(tid < 8 * S, 128 + tid, 1024 + tid), 0)
    gl.barrier()
    total = red.gather(128 + token, 0)
    for g in gl.static_range(1, 8):
        total = total + red.gather(128 + g * S + token, 0)
    rs = gl.rsqrt(total * (1.0 / 7168) + OUT_EPS)
    gl.barrier()
    return rs


@gluon.jit
def router(
    w_gate,
    xt,
    xl,
    red,
    regions,
    rank,
    group,
    q,
    tag,
    S: gl.constexpr,
    guard,
    msq,
    OUT_EPS: gl.constexpr,
):
    weights = gemv_loads_strided(
        w_gate, rank * 112 + group * 16, 1792, True, False, 7168, q * 1792
    )
    # The rows are the mixed rows times the norm weight, published before the
    # norm's sums of squares meet: the logits take the norm's 1 / rms here.
    rs = row_rs(msq, red, gl.minimum(thread_ids() // 16, S - 1), tag, S, OUT_EPS, guard)
    poll_rows_to_lds(xt, xl, q, tag, S, guard)
    gl.barrier()
    acc = gemv_dot(xl, weights, 1792, S, False)
    gemv_reduce(acc, red, S)
    tid = thread_ids()
    token, row = gl.minimum(tid // 16, S - 1), tid % 16
    value = row_sum(red, row, token) * rs
    at = ((rank * 4 + q) * S + token) * 112 + group * 16 + row
    for peer in gl.static_range(8):
        put_pair(regions[peer], at, value, tag, tid < 16 * S, "sys")
    gl.barrier()
    # This second barrier is not needed for correctness; removing it changes
    # the compiled code.
    gl.barrier()


@gluon.jit
def shared_gate_up(w_sgu, xbuf, xrdy, sgu, xl, red, group, tag, S: gl.constexpr, guard):
    weights = gemv_loads_strided(w_sgu, group * 16, 7168, True, False, 7168, 0)
    tid = thread_ids()
    poll_pairs(xrdy, (tid,), tag, tid < 56, "gpu", guard)
    gl.barrier()
    if S > 8:
        # Past 8 rows the rows' 7168 columns do not fit the LDS at once: they
        # are staged and multiplied half at a time.
        ML: gl.constexpr = gl.amd.AMDMFMALayout(
            version=4,
            instr_shape=[16, 16, 32],
            transposed=False,
            warps_per_cta=[8, 1, 1],
        )
        acc = gl.full([8, 16, 16], 0, gl.float32, ML)
        rows_to_lds(xbuf, xl, 3584, S, 7168, 0, "gpu")
        acc = gemv_dot_part(xl, weights, acc, 7168, S, 0, 28)
        gl.barrier()
        rows_to_lds(xbuf, xl, 3584, S, 7168, 3584, "gpu")
        acc = gemv_dot_part(xl, weights, acc, 7168, S, 28, 56)
    else:
        rows_to_lds(xbuf, xl, 7168, S, 7168, 0, "gpu")
        acc = gemv_dot(xl, weights, 7168, S, False)
    gemv_reduce(acc, red, S)
    token, pair = gl.minimum(tid // 8, S - 1), tid % 8
    lo = bf16_round(row_sum(red, pair * 2, token))
    hi = bf16_round(row_sum(red, pair * 2 + 1, token))
    word = lo.to(gl.bfloat16).to(gl.uint16, bitcast=True).to(gl.uint32) | (
        hi.to(gl.bfloat16).to(gl.uint16, bitcast=True).to(gl.uint32) << 16
    )
    put_pair(sgu, token * 768 + group * 8 + pair, word, tag, tid < 8 * S, "gpu")
    gl.barrier()


@gluon.jit
def quantize_latent(av, regions, rank, group, tag, S: gl.constexpr):
    tid = thread_ids()
    # Four lanes per row, each with 8 of the row's 32 values, so a row's four
    # payload words reach each peer as one contiguous write.
    if wave_pending(tid < 4 * S):
        L: gl.constexpr = gl.BlockedLayout([1, 8], [64, 1], [8, 1], [1, 0])
        ids = gl.arange(0, 512, layout=gl.SliceLayout(1, L))
        first = gl.minimum(ids // 4, S - 1) * 32 + ids % 4 * 8
        col = gl.arange(0, 8, layout=gl.SliceLayout(0, L))
        values = gl.reshape(
            av.gather(gl.reshape(first[:, None] + col[None, :], [4096]), 0),
            [512, 8],
        )
        values = gl.convert_layout(values, L)
        bits = values.to(gl.uint32, bitcast=True) & 0x7FFFFFFF
        amax = gl.convert_layout(gl.max(bits, 1), tid.type.layout, assert_trivial=True)
        lane = tid % 64
        amax = gl.maximum(amax, shuffle(amax, lane ^ 1))
        amax = gl.maximum(amax, shuffle(amax, lane ^ 2)).to(gl.float32, bitcast=True)
        code = gl.minimum(
            ((amax * (1.0 / 6.0)).to(gl.uint32, bitcast=True) + 0x7FFFFF) >> 23 & 255,
            254,
        )
        scale = gl.convert_layout(code, gl.SliceLayout(1, L), assert_trivial=True)
        packed = gl.amd.cdna4.scaled_downcast(
            values.to(gl.bfloat16), scale[:, None].to(gl.uint8), "e2m1", axis=1
        )
        # Pack four sequential bytes, retaining even-value low nibbles.
        b0, b1 = gl.split(gl.reshape(packed.to(gl.uint32), [512, 2, 2]))
        pairs = b0 | (b1 << 8)
        p0, p1 = gl.split(pairs)
        payload = gl.convert_layout(
            p0 | (p1 << 16), tid.type.layout, assert_trivial=True
        )
        token = gl.minimum(tid // 4, S - 1)
        word = tid % 4
        live = tid < 4 * S
        for peer in gl.static_range(8):
            put_pair(
                regions[peer],
                token * 560 + (rank * 14 + group) * 4 + word,
                payload,
                tag,
                live,
                "sys",
            )
        for peer in gl.static_range(8):
            put_pair(
                regions[peer],
                token * 560 + 448 + rank * 14 + group,
                code,
                tag,
                live & (word == 0),
                "sys",
            )


@gluon.jit
def latent(
    w_ld,
    xbuf,
    xrdy,
    lpart,
    xl,
    red,
    av,
    regions,
    rank,
    group,
    q,
    tag,
    S: gl.constexpr,
    guard,
):
    weights0 = gemv_loads_strided(
        w_ld, rank * 448 + group * 32, 1792, True, False, 7168, q * 1792
    )
    weights1 = gemv_loads_strided(
        w_ld, rank * 448 + group * 32 + 16, 1792, True, False, 7168, q * 1792
    )
    # The normalized BF16 rows, once the quarter's 14 slices have published.
    tid = thread_ids()
    poll_pairs(xrdy, (q * 14 + gl.minimum(tid, 13),), tag, tid < 14, "gpu", guard)
    gl.barrier()
    rows_to_lds(xbuf, xl, 1792, S, 7168, q * 1792, "gpu")
    acc0 = gemv_dot(xl, weights0, 1792, S, False)
    acc1 = gemv_dot(xl, weights1, 1792, S, False)
    token, row = gl.minimum(tid // 16, S - 1), tid % 16
    # Both 16-row halves' partials are out before quarter 0 waits, so it
    # waits once for all six.
    values = ()
    for h in gl.static_range(2):
        gemv_reduce(acc0 if h == 0 else acc1, red, S)
        value = row_sum(red, row, token)
        values += (value,)
        # Only the waves holding live rows run this. Every workgroup barrier
        # stays outside this wave guard.
        if wave_pending(tid < S * 16):
            if q > 0:
                put_pair(
                    lpart,
                    ((group * 4 + q) * S + token) * 32 + h * 16 + row,
                    value,
                    tag,
                    tid < S * 16,
                    "gpu",
                )
        gl.barrier()
    if q == 0:
        # The masked LDS stores add no barrier inside the wave guard.
        if wave_pending(tid < S * 16):
            indices = ()
            for h in gl.static_range(2):
                for qq in gl.static_range(1, 4):
                    indices += (((group * 4 + qq) * S + token) * 32 + h * 16 + row,)
            got = poll_pairs(lpart, indices, tag, tid < S * 16, "gpu", guard)
            for h in gl.static_range(2):
                value = values[h]
                for qq in gl.static_range(3):
                    value = value + got[3 * h + qq]
                store_mask_i32(
                    av,
                    token * 32 + h * 16 + row,
                    bf16_round(value).to(gl.int32, bitcast=True),
                    tid < S * 16,
                )
        gl.barrier()
        quantize_latent(av, regions, rank, group, tag, S)
    gl.barrier()
