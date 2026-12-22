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

"""Small grouped projection with one or more CTA contributions per 128 outputs."""

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.quantization._triton_mxfp4 import _ue8m0_word


@triton.jit
def _unpack(words, M: tl.constexpr, K: tl.constexpr):
    return tl.reshape(
        ((words[:, :, None] >> (8 * tl.arange(0, 4))[None, None, :]) & 255).to(
            tl.uint8
        ),
        (M, K // 32),
    )


@triton.jit(do_not_specialize=["m", "aligned"])
def _wo_tiles(
    X,
    XS,
    W,
    WS,
    P,
    m,
    aligned,
    G: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    ROWS: tl.constexpr,
    SPLITS: tl.constexpr,
    BK: tl.constexpr,
    PDL: tl.constexpr,
):
    # N is the wide operand. Placing the short token axis on the right
    # permits a full 128-channel tensor-core tile at low batch sizes.
    pid = tl.program_id(0)
    split = tl.program_id(1)
    group = pid // (N // 128)
    i = tl.arange(0, ROWS)
    j = (pid % (N // 128)) * 128 + tl.arange(0, 128)
    xbase = X + group.to(tl.int64) * m * K
    xsbase = XS + group.to(tl.int64) * aligned * (K // 128)
    wbase = W + group.to(tl.int64) * N * K
    wsbase = WS + group.to(tl.int64) * N * (K // 128)
    acc = tl.full((128, ROWS), 0.0, tl.float32)
    for it in tl.static_range(0, K // SPLITS, BK):
        start = split * (K // SPLITS) + it
        d = start + tl.arange(0, BK)
        word = start // 128 + tl.arange(0, BK // 128)
        # These are read-only parameter tensors. Only the activation and
        # its packed scales depend on the preceding decode kernel.
        w = tl.load(wbase + j[:, None] * K + d[None, :])
        ws = tl.load(wsbase + j[:, None] + word[None, :] * N)
        if PDL and it == 0:
            tl.extra.cuda.gdc_wait()
        x = tl.load(xbase + i[:, None] * K + d[None, :], i[:, None] < m, 0.0)
        xs = tl.load(xsbase + i[:, None] + word[None, :] * aligned, i[:, None] < m, 0)
        acc = tl.dot_scaled(
            w,
            _unpack(ws, 128, BK),
            "e4m3",
            tl.trans(x),
            _unpack(xs, ROWS, BK),
            "e4m3",
            acc=acc,
        )
    if PDL:
        tl.extra.cuda.gdc_launch_dependents()
    ptr = (
        P
        + ((pid.to(tl.int64) * SPLITS + split) * ROWS + i[:, None]) * 128
        + tl.arange(0, 128)[None, :]
    )
    tl.store(ptr, tl.trans(acc))


@triton.jit(do_not_specialize=["m", "aligned"])
def _wo_pack(
    P,
    D,
    DS,
    m,
    aligned,
    G: tl.constexpr,
    N: tl.constexpr,
    ROWS: tl.constexpr,
    SPLITS: tl.constexpr,
    R: tl.constexpr,
    PDL: tl.constexpr,
):
    block = tl.program_id(0)
    row = tl.program_id(1) * R + tl.arange(0, R)
    col = tl.arange(0, 128)
    part = tl.arange(0, SPLITS)
    if PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    p = tl.load(
        P
        + (
            (block.to(tl.int64) * SPLITS + part[:, None, None]) * ROWS
            + row[None, :, None]
        )
        * 128
        + col[None, None, :]
    )
    values = tl.sum(p, 0).to(tl.bfloat16)
    dest = D + row[:, None].to(tl.int64) * (G * N) + block * 128 + col[None, :]
    if DS is None:
        tl.store(dest, values, row[:, None] < m)
    else:
        tiles = tl.reshape(values.to(tl.float32), (R, 4, 32))
        amax = tl.max(tl.abs(tiles), 2)
        # The mantissa of 448 is 1.75. Add a carry for larger mantissas and
        # keep the minimum encoded exponent of the grouped E4M3 projection.
        exp = tl.maximum((amax.to(tl.int32, bitcast=True) + 0x1FFFFF) >> 23, 113) - 8
        q = tiles * ((254 - exp) << 23).to(tl.float32, bitcast=True)[:, :, None]
        tl.store(dest, tl.reshape(q, (R, 128)).to(tl.float8e4nv), row[:, None] < m)
        tl.store(
            DS + block.to(tl.int64) * aligned + row,
            tl.where(row < m, _ue8m0_word(exp), 0),
            row < aligned,
        )


def supports_split_projection(x, xs, w, ws, out, scales):
    """Whether a small group of long reductions has the tiled operand layout."""
    m, g, k = x.shape
    n = w.shape[1]
    aligned = triton.cdiv(m, 4) * 4
    # A 1024-channel projection stays competitive through 64 rows, a
    # 2048-channel one through 32. Bound the total partial reduction work.
    return (
        0 < m <= 64
        and n % 128 == 0
        and 0 < g * n <= 2048
        and (m <= 32 or g * n <= 1024)
        and k == 4096
        and x.stride() == (k, m * k, 1)
        and w.is_contiguous()
        and xs.shape == (m, g, k // 128)
        and xs.stride() == (1, aligned * (k // 128), aligned)
        and ws.shape == (g, n, k // 128)
        and ws.stride() == (n * (k // 128), 1, n)
        and xs.dtype == ws.dtype == torch.int32
        and out.is_contiguous()
        and all(t.device == x.device for t in (w, xs, ws, out))
        and (
            scales is None
            or (
                scales.dtype == torch.int32
                and scales.stride() == (1, aligned)
                and scales.device == x.device
            )
        )
    )


def split_projection(x, xs, w, ws, out, scales, *, enable_pdl):
    """Reduce CTA partials to BF16 and optionally quantize the result to MXFP8."""
    m, g, k = x.shape
    n = w.shape[1]
    bm = max(16, triton.next_power_of_2(m))
    aligned = triton.cdiv(m, 4) * 4
    # Sixteen independent K tiles also keep the smallest row bucket busy.
    bk = 256
    split = k // bk
    partial = torch.empty(
        (g * n // 128, split, bm, 128), device=x.device, dtype=torch.float32
    )
    _wo_tiles[(g * n // 128, split)](
        x,
        xs,
        w,
        ws,
        partial,
        m,
        aligned,
        g,
        n,
        k,
        bm,
        split,
        bk,
        enable_pdl,
        launch_pdl=enable_pdl,
        num_warps=8,
        num_stages=1,
    )
    _wo_pack[(g * n // 128, aligned)](
        partial,
        out,
        scales,
        m,
        aligned,
        g,
        n,
        bm,
        split,
        1,
        enable_pdl,
        launch_pdl=enable_pdl,
        num_warps=1,
    )
    return out
