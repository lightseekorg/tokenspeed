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

"""Compute Q/K Gram products once for all value tiles of a query head."""

from tokenspeed_kernel_ppu._triton import tl, triton


@triton.jit(do_not_specialize=["T"])
def gdn_chain_gram_kernel(
    q,
    k,
    meta,
    T,
    sq,
    sk,
    scale,
    H: tl.constexpr,
    K: tl.constexpr,
    BS: tl.constexpr,
    BK: tl.constexpr,
    NORMALIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    nodes = tl.arange(0, BS)
    valid = nodes < T
    rows = row * T + tl.where(valid, nodes, 0)
    p_q = q + rows[:, None] * sq + h * K
    p_k = k + rows[:, None] * sk + h * K
    r_q = tl.where(valid, scale, 0.0)
    r_k = tl.where(valid, 1.0, 0.0)
    if NORMALIZE:
        sq_q = tl.zeros([BS], dtype=tl.float32)
        sq_k = tl.zeros([BS], dtype=tl.float32)
        for kc in tl.static_range(0, K, BK):
            o_k = kc + tl.arange(0, BK)
            x_q = tl.load(p_q + o_k[None, :]).to(tl.float32)
            x_k = tl.load(p_k + o_k[None, :]).to(tl.float32)
            sq_q += tl.sum(x_q * x_q, 1)
            sq_k += tl.sum(x_k * x_k, 1)
        r_q = r_q / tl.sqrt(sq_q + 1e-6)
        r_k = r_k / tl.sqrt(sq_k + 1e-6)

    kk = tl.zeros([BS, BS], dtype=tl.float32)
    qk = tl.zeros([BS, BS], dtype=tl.float32)
    for kc in tl.range(0, K, BK):
        o_k = kc + tl.arange(0, BK)
        c_q = (tl.load(p_q + o_k[None, :]).to(tl.float32) * r_q[:, None]).to(
            q.dtype.element_ty
        )
        raw_k = tl.load(p_k + o_k[None, :])
        c_kf = raw_k.to(tl.float32) * r_k[:, None]
        c_k = c_kf.to(q.dtype.element_ty)
        # What rounding the normalized key lost, as a second key operand.
        c_kr = (c_kf - c_k.to(tl.float32)).to(q.dtype.element_ty)
        c_kT = tl.trans(c_k)
        c_krT = tl.trans(c_kr)
        kk += tl.dot(c_k, c_kT)
        kk += tl.dot(c_k, c_krT)
        kk += tl.dot(c_kr, c_kT)
        qk += tl.dot(c_q, c_kT)
        qk += tl.dot(c_q, c_krT)
    base = meta + (row * H + h) * (BS * BS * 2 + BS * 2)
    matrix = nodes[:, None] * BS + nodes[None, :]
    tl.store(base + matrix, kk)
    tl.store(base + BS * BS + matrix, qk)
    tl.store(base + 2 * BS * BS + nodes, r_q)
    tl.store(base + 2 * BS * BS + BS + nodes, r_k)
