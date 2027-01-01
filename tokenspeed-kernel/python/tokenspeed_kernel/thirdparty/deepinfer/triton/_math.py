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

"""FP32 arithmetic for the DeepInfer probability and Top-P calculations.

One ULP at a cutoff can add a whole token. A change of one integer unit
can also change which Philox words pass rejection. Keep the CUDA order of
rounding, including the fractional exponential, on the Ascend vector cores.
"""

import torch
from tokenspeed_kernel._triton import tl, triton

_NATIVE_FMA = tl.constexpr(bool(torch.version.hip))


@triton.jit
def _fma(a, b, c):
    # The scalar unit fuses FP32 multiply-add. Vector vmadd rounds
    # the product first, so only vectors need residual compensation.
    if _NATIVE_FMA or tl.constexpr(a.numel == 1):
        return tl.fma(a, b, c)
    a = a * tl.full((), 1.0, tl.float32)
    b = b * tl.full((), 1.0, tl.float32)
    c = c * tl.full((), 1.0, tl.float32)
    product = a * b
    ah = (a.to(tl.int32, bitcast=True) & -4096).to(tl.float32, bitcast=True)
    bh = (b.to(tl.int32, bitcast=True) & -4096).to(tl.float32, bitcast=True)
    al, bl = a - ah, b - bh
    e1 = product - ah * bh
    e2 = e1 - al * bh
    e3 = e2 - ah * bl
    product_error = al * bl - e3
    total = product + c
    virtual = total - product
    sum_error = (product - (total - virtual)) + (c - virtual)
    # Round the residual to odd. A nearest-even sum can land exactly on
    # half an ULP of total, dropping the bit that decides the final tie.
    correction = product_error + sum_error
    high = correction - product_error
    low = (product_error - (correction - high)) + (sum_error - high)
    bits = correction.to(tl.int32, bitcast=True)
    step = tl.where((correction < 0) == (low < 0), 1, -1)
    odd = bits + tl.where((low != 0) & ((bits & 1) == 0), step, 0)
    result = total + odd.to(tl.float32, bitcast=True)
    return tl.where(
        (tl.abs(product) < float("inf")) & (tl.abs(total) < float("inf")), result, total
    )


@triton.jit
def _bits(value: tl.constexpr):
    return tl.full((), value, tl.int32).to(tl.float32, bitcast=True)


# Quadratic coefficients fitted to B300 ex2.approx.ftz.f32 outputs on
# the entire Q23 grid in [0, 1). Each of the 64 segments covers 2**17
# consecutive inputs. The device math test checks the complete grid against frozen CUDA results.
# fmt: off
EXP2_COEFFICIENTS = (
    (
        33736633, 34103999, 34475368, 34850780, 35230280, 35613914, 36001723, 36393757,
        36790057, 37190675, 37595655, 38005044, 38418893, 38837248, 39260156, 39687672,
        40119842, 40556718, 40998353, 41444795, 41896099, 42352318, 42813505, 43279714,
        43750998, 44227416, 44709020, 45195871, 45688020, 46185530, 46688456, 47196862,
        47710802, 48230340, 48755532, 49286446, 49823139, 50365677, 50914123, 51468543,
        52028998, 52595555, 53168285, 53747250, 54332519, 54924160, 55522246, 56126843,
        56738024, 57355860, 57980426, 58611792, 59250030, 59895223, 60547438, 61206757,
        61873253, 62547009, 63228103, 63916610, 64612618, 65316201, 66027448, 66746440,
    ),
    (
        91346, 92341, 93346, 94363, 95390, 96429, 97479, 98540,
        99613, 100698, 101795, 102903, 104024, 105156, 106301, 107459,
        108629, 109812, 111008, 112217, 113439, 114674, 115923, 117185,
        118461, 119751, 121055, 122373, 123706, 125053, 126414, 127791,
        129183, 130589, 132011, 133449, 134902, 136371, 137856, 139357,
        140875, 142409, 143959, 145527, 147112, 148714, 150333, 151970,
        153625, 155298, 156989, 158698, 160426, 162173, 163939, 165724,
        167529, 169353, 171197, 173062, 174946, 176851, 178777, 180724,
    ),
    (
        494, 501, 506, 511, 518, 521, 527, 532,
        541, 546, 551, 559, 564, 568, 577, 583,
        589, 596, 600, 609, 615, 622, 627, 633,
        641, 647, 655, 661, 670, 677, 686, 691,
        699, 705, 715, 721, 730, 739, 748, 753,
        763, 773, 779, 787, 796, 806, 813, 822,
        833, 842, 849, 858, 870, 877, 887, 896,
        909, 917, 925, 938, 946, 959, 969, 980,
    ),
)
# fmt: on


@triton.jit
def _coefficient(table, segment):
    # Triton Ascend's gather supports FP32, but not int32. Both casts are
    # bit-preserving, including for coefficients larger than 2**24.
    row = tl.load(table + tl.arange(0, 64)).to(tl.float32, bitcast=True)
    return tl.gather(row, segment, 0).to(tl.int32, bitcast=True)


@triton.jit
def _exp2_mantissa(q, table):
    # Piecewise quadratic in a signed 17-bit coordinate. Each segment
    # uses the diagonal and cross terms visible in a truncated square.
    segment = (q >> 17) & 63
    u = q & 131071
    a = _coefficient(table, segment)
    b = _coefficient(table + 64, segment)
    c = _coefficient(table + 128, segment)
    upper = u >> 9
    square = 32768 - u + 2 * (upper * upper - (upper & 1))
    for bit in tl.static_range(2, 9):
        square += 4 * ((u >> bit) & 1) * (u >> (18 - bit))
    # Compute (a * 2**15 + b * d + c * square + 24456) >> 17.
    # Splitting the slope at bit 14 keeps every product in int32.
    d = u - 65536
    hi = (b >> 14) * d
    lo = (b & 16383) * d + ((hi & 7) << 14) + c * square
    lo += ((a & 3) << 15) + 24456
    return (a >> 2) + (hi >> 3) + (lo >> 17)


@triton.jit
def _exp(value, table):
    # Reduce to an integer exponent and a Q23 fractional argument.
    z = tl.maximum(value, -104.0)
    a = tl.maximum(_fma(z, _bits(0x3BBB989D), 0.5), 0.0)
    # floor(252*a) must not round up at an integer boundary. 256*a
    # and 4*a are exact powers-of-two shifts.
    m = (a * 252.0).to(tl.int32)
    m -= tl.where(256.0 * a - m.to(tl.float32) < 4.0 * a, 1, 0)
    # The high and low parts of log2(e) keep the small remainder
    # after subtracting an integral power of two.
    d = (m - 126).to(tl.float32)
    r = _fma(z, _bits(0x32A57060), _fma(z, _bits(0x3FB8AA3B), -d))
    q = (r * 8388608.0).to(tl.int32)
    # Negative fractional inputs use the reflected Q23 bin. A range
    # reduction very close to a power of two can leave r just below zero.
    q -= tl.where((q < 0) & ((q & 8388607) != 0), 1, 0)
    mant = _exp2_mantissa(q, table)
    # Keep both factors normal until the final power-of-two scaling.
    fraction = (mant + ((126 + (q >> 23)) << 23)).to(tl.float32, bitcast=True)
    scale = ((m + 1) << 23).to(tl.float32, bitcast=True)
    return fraction * scale


@triton.jit
def _log(value):
    # Reduce the positive normalizer to 2**n * (1+f) with |f| <= 1/3.
    # Use the coefficients and evaluation order of the CUDA FP32 log.
    raw = value.to(tl.int32, bitcast=True)
    e = (raw - 1059760811) & -8388608
    f = (raw - e).to(tl.float32, bitcast=True) - 1.0
    n = (e >> 23).to(tl.float32)
    p = _fma(f, _bits(0xBE055027), _bits(0x3E1039F6))
    p = _fma(p, f, _bits(0xBDF8CDCC))
    p = _fma(p, f, _bits(0x3E0F2955))
    p = _fma(p, f, _bits(0xBE2AD8B9))
    p = _fma(p, f, _bits(0x3E4CED0B))
    p = _fma(p, f, _bits(0xBE7FFF22))
    p = _fma(p, f, _bits(0x3EAAAA78))
    p = _fma(p, f, _bits(0xBF000000))
    p = _fma(f * p, f, f)
    return tl.where(value > 0, _fma(n, _bits(0x3F317218), p), -float("inf"))
