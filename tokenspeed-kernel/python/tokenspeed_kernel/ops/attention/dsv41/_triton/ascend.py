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

"""Ascend vector tiles for the V4.1 planar SWA cache."""

from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.quantization._triton_mxfp4 import (
    _e2m1_decode,
    _ue8m0_exponent,
)


@triton.jit
def _ascend_e4m3_to_fp32(quantized):
    bits = quantized.to(tl.uint8, bitcast=True).to(tl.int32)
    exp = (bits >> 3) & 15
    mant = bits & 7
    magnitude = tl.where(
        exp == 0,
        mant.to(tl.float32) * (2.0**-9),
        (((exp + 120) << 23) | (mant << 20)).to(tl.float32, bitcast=True),
    )
    return tl.where((bits & 128) != 0, -magnitude, magnitude)


@triton.jit(do_not_specialize=["row_stride", "channel_stride"])
def _ascend_swa_square(X, SQUARE, row_stride, channel_stride):
    row = tl.program_id(0).to(tl.int64)
    channels = tl.arange(0, 512)
    x = tl.load(X + row * row_stride + channels * channel_stride).to(tl.float32)
    tl.store(SQUARE + row * 512 + channels, x * x)


@triton.jit
def _swa_rstd(x, eps: tl.constexpr):
    return tl.rsqrt(tl.sum(x * x, axis=1) * (1.0 / 512) + eps)


@triton.jit(do_not_specialize=["N", "NP", "X0", "O0"])
def _ascend_swa_prefill_rows(
    X,
    WEIGHT,
    EPS: tl.constexpr,
    POS,
    CS,
    SLOTS,
    CACHE,
    OUT,
    SRC,
    DST,
    N,
    NP,
    X0,
    O0,
    X1: tl.constexpr,
    POS0: tl.constexpr,
    CS0: tl.constexpr,
    S0: tl.constexpr,
    C0: tl.constexpr,
    MAX_POS: tl.constexpr,
    GROUP: tl.constexpr,
    VALUES: tl.constexpr,
    SCALE_BYTES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Keep the local vector tile contiguous while each row uses its own
    # physical cache slot and workspace destination.
    rows = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    live = rows < N
    src = tl.load(SRC + rows, live, 0).to(tl.int64)
    dst = tl.load(DST + rows, live, 0).to(tl.int64)
    pos = tl.maximum(tl.load(POS + src * POS0, live, 0).to(tl.int64), 0)
    tl.device_assert((pos < MAX_POS) | ~live, "SWA position exceeds RoPE table")
    d = tl.arange(0, 512)
    x = tl.load(X + (src * X0)[:, None] + d[None, :] * X1, live[:, None], 0).to(
        tl.float32
    )
    inv = _swa_rstd(x, EPS)
    w = tl.load(WEIGHT + d).to(tl.float32)
    x = (x * inv[:, None] * w[None, :]).to(tl.bfloat16).to(tl.float32)
    even, odd = tl.split(tl.reshape(x, (BLOCK, 256, 2)))
    partner = tl.reshape(tl.join(odd, even), (BLOCK, 512))
    pair = (d - 448) // 2
    rope = (d >= 448)[None, :]
    cs = CS + (pos * CS0)[:, None] + pair[None, :]
    cos = tl.load(cs, rope & (pos < MAX_POS)[:, None], 1.0)
    sin = tl.load(cs + 32, rope & (pos < MAX_POS)[:, None], 0.0)
    odd_lane = ((d & 1) != 0)[None, :]
    rot = tl.where(
        odd_lane, tl.fma(partner, sin, x * cos), tl.fma(x, cos, partner * -sin)
    )
    rotated = tl.where(rope, rot.to(tl.bfloat16), x.to(tl.bfloat16))
    groups: tl.constexpr = 512 // GROUP
    v = tl.reshape(rotated.to(tl.float32), (BLOCK, groups, GROUP))
    exponent = _ue8m0_exponent(tl.maximum(tl.max(tl.abs(v), 2), 1.0e-4) * (1.0 / 448.0))
    scale = (exponent << 23).to(tl.float32, bitcast=True)
    q = tl.reshape(tl.div_rn(v, scale[:, :, None]), (BLOCK, 512)).to(tl.float8e4nv)
    bits = q.to(tl.uint8, bitcast=True).to(tl.int32)
    decoded = tl.reshape(_ascend_e4m3_to_fp32(q), (BLOCK, groups, GROUP))
    restored = tl.reshape(decoded * scale[:, :, None], (BLOCK, 512))
    tl.store(
        OUT + (dst * O0)[:, None] + d[None, :],
        tl.where(d[None, :] < VALUES, restored, rotated.to(tl.float32)).to(tl.bfloat16),
        live[:, None],
    )
    slot = tl.load(SLOTS + src * S0, live, -1).to(tl.int64)
    retain = live & (slot >= 64) & (slot < NP.to(tl.int64) * 64)
    page = CACHE + ((tl.maximum(slot, 0) // 64) * C0)[:, None]
    index = tl.maximum(slot, 0) % 64
    data_bytes: tl.constexpr = VALUES + 2 * (512 - VALUES)
    data = page + (index * data_bytes)[:, None]
    tl.store(
        data + d[None, :], bits.to(tl.uint8), retain[:, None] & (d < VALUES)[None, :]
    )
    if VALUES < 512:
        word = rotated.to(tl.uint16, bitcast=True)
        tail = data + VALUES + (d - VALUES)[None, :] * 2
        keep = retain[:, None] & (d >= VALUES)[None, :]
        tl.store(tail, (word & 255).to(tl.uint8), keep)
        tl.store(tail + 1, (word >> 8).to(tl.uint8), keep)
    g = tl.arange(0, SCALE_BYTES)
    tl.store(
        page + 64 * data_bytes + (index * SCALE_BYTES)[:, None] + g[None, :],
        tl.where((g < VALUES // GROUP)[None, :], exponent, 0).to(tl.uint8),
        retain[:, None],
    )


@triton.jit(do_not_specialize=["N", "T0", "TC", "C0", "C1", "C2", "PAGES", "O0", "O1"])
def _ascend_load_global_history(
    C, Table, Out, N, T0, TC, C0, C1, C2, PAGES, O0, O1, B: tl.constexpr
):
    _load_global_history_tile(C, Table, Out, N, T0, TC, C0, C1, C2, PAGES, O0, O1, B)


@triton.jit(
    do_not_specialize=["T0", "TC", "TR", "T1", "C0", "C1", "C2", "PAGES", "O0", "O1"]
)
def _ascend_load_strided_histories(
    C, Table, Spans, Out, TR, TC, T0, T1, C0, C1, C2, PAGES, O0, O1, B: tl.constexpr
):
    span = tl.program_id(1).to(tl.int64) * 3
    request = tl.load(Spans + span)
    first = tl.load(Spans + span + 1)
    n = tl.load(Spans + span + 2)
    if tl.program_id(0).to(tl.int64) * B < n:
        width = tl.where((request >= 0) & (request < TR), TC, 0)
        _load_global_history_tile(
            C,
            Table + request * T0,
            Out + first * O0,
            n,
            T1,
            width,
            C0,
            C1,
            C2,
            PAGES,
            O0,
            O1,
            B,
        )


@triton.jit
def _load_global_history_tile(
    C, Table, Out, N, T0, TC, C0, C1, C2, PAGES, O0, O1, B: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    page_col = row // 64
    physical = tl.load(Table + page_col * T0, (row < N) & (page_col < TC), 0).to(
        tl.int64
    )
    live = (physical > 0) & (physical < PAGES) & (row < N)
    base = C + tl.where(live, physical, 0) * C0
    pair = tl.arange(0, 256)
    offset = (row % 64)[:, None] * 256 + pair[None, :]
    packed = tl.load(
        base[:, None] + (offset // 288) * C1 + (offset % 288) * C2, live[:, None], 0
    )
    group = tl.arange(0, 32)
    sf = 64 * 256 + (row % 64)[:, None] * 32 + group[None, :]
    byte = tl.load(base[:, None] + (sf // 288) * C1 + (sf % 288) * C2, live[:, None], 0)
    # Global cache stores the E4M3 byte actually used to quantize each group of 16.
    scale = byte.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    low = _e2m1_decode(packed & 15).reshape(B, 32, 8) * scale[:, :, None]
    high = _e2m1_decode(packed >> 4).reshape(B, 32, 8) * scale[:, :, None]
    values = tl.join(low.reshape(B, 256), high.reshape(B, 256)).reshape(B, 512)
    tl.store(
        Out + row[:, None] * O0 + tl.arange(0, 512)[None, :] * O1,
        values,
        (row < N)[:, None],
    )
