# Copyright (c) 2026 LightSeek Foundation
# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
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

"""Chunked BF16 Gated DeltaNet prefill on RDNA 3.5.

Use the portable scan's chunk algebra, triangular inverse and rounding
boundaries. Parallelize WY and output across the heads of each chunk.
Only the state walk crosses chunks, holding a slice of the state in VGPRs.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._triton import gl, gluon


def _prefill_metadata(grid, kernel, args):
    return {"name": kernel.name}


@gluon.jit
def _bounds(CU, Plan, ct, BT: gl.constexpr):
    # A replay may have fewer real chunks than the captured grid. The
    # caller skips those with no rows left before indexing token storage.
    row = gl.load(Plan + ct * 2).to(gl.int64)
    block = gl.load(Plan + ct * 2 + 1).to(gl.int64)
    start = gl.load(CU + row).to(gl.int64) + block * BT
    left = gl.load(CU + row + 1).to(gl.int64) - start
    return start, left, block


@gluon.jit(launch_metadata=_prefill_metadata, do_not_specialize=["rows"])
def gluon_gdn_chunk_prefill_norm_gfx1151(X, Y, eps, rows):
    L: gl.constexpr = gl.BlockedLayout([1, 8], [2, 16], [8, 1], [1, 0])
    r = gl.arange(0, 16, layout=gl.SliceLayout(1, L))
    c = gl.arange(0, 128, layout=gl.SliceLayout(0, L))
    row = gl.program_id(0).to(gl.int64) * 16 + r
    off = row[:, None] * 128 + c[None, :]
    x = gl.load(X + off, mask=row[:, None] < rows, other=0.0).to(gl.float32)
    gl.store(
        Y + off, x / gl.sqrt(gl.sum(x * x, 1) + eps)[:, None], mask=row[:, None] < rows
    )


@gluon.jit(launch_metadata=_prefill_metadata)
def gluon_gdn_chunk_prefill_cumsum_gfx1151(G, S, CU, Plan, H: gl.constexpr):
    L: gl.constexpr = gl.BlockedLayout([1], [32], [2], [0])
    start, left, _ = _bounds(CU, Plan, gl.program_id(0).to(gl.int64), 64)
    if left <= 0:
        return
    i = gl.arange(0, 64, layout=L)
    p = (start + i) * H + gl.program_id(1)
    g = gl.load(G + p, mask=i < left, other=0.0).to(gl.float32)
    gl.store(S + p, gl.cumsum(g, axis=0), mask=i < left)


@gluon.jit(launch_metadata=_prefill_metadata)
def gluon_gdn_chunk_prefill_kkt_gfx1151(
    K, B, G, A, CU, Plan, H: gl.constexpr, HG: gl.constexpr
):
    D: gl.constexpr = gl.amd.AMDWMMALayout(1, True, [[0, 1], [0, 2], [1, 0]])
    L: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [8, 1], [1, 0])
    h = gl.program_id(1)
    start, left, _ = _bounds(CU, Plan, gl.program_id(0).to(gl.int64), 64)
    if left <= 0:
        return
    r = gl.arange(0, 64, layout=gl.SliceLayout(1, L))
    c = gl.arange(0, 64, layout=gl.SliceLayout(0, L))
    kk = gl.full((64, 64), 0.0, gl.float32, D)
    for part in gl.static_range(2):
        z = gl.load(
            K
            + ((start + r[:, None]) * HG + h // (H // HG)) * 128
            + 64 * part
            + c[None, :],
            mask=r[:, None] < left,
            other=0.0,
        )
        q = gl.convert_layout(z, gl.DotOperandLayout(0, D, 16))
        t = gl.convert_layout(gl.permute(z, (1, 0)), gl.DotOperandLayout(1, D, 16))
        kk = gl.amd.rdna3.wmma(q, t, kk)
    i = gl.arange(0, 64, layout=gl.SliceLayout(1, D))
    j = gl.arange(0, 64, layout=gl.SliceLayout(0, D))
    off = (start + i) * H + h
    gi = gl.load(G + off, mask=i < left, other=0.0)
    gj = gl.load(G + (start + j) * H + h, mask=j < left, other=0.0)
    beta = gl.load(B + off, mask=i < left, other=0.0)
    v = kk * gl.exp(gl.minimum(gi[:, None] - gj[None, :], 0.0)) * beta[:, None]
    gl.store(
        A + off[:, None] * 64 + j[None, :],
        gl.where(i[:, None] > j[None, :], v, 0.0),
        mask=i[:, None] < left,
    )


@gluon.jit(launch_metadata=_prefill_metadata)
def gluon_gdn_chunk_prefill_diagonal_gfx1151(A, Ad, CU, Plan, H: gl.constexpr):
    L: gl.constexpr = gl.BlockedLayout([1, 4], [8, 4], [1, 1], [1, 0])
    h = gl.program_id(1)
    start, left, chunk = _bounds(CU, Plan, gl.program_id(0).to(gl.int64), 16)
    if left <= 0:
        return
    row = gl.arange(0, 16, layout=gl.SliceLayout(1, L))
    col = gl.arange(0, 16, layout=gl.SliceLayout(0, L))
    base = A + (start * H + h) * 64 + (chunk % 4) * 16
    # KKT is strictly lower triangular, including the last partial block.
    v = -gl.load(
        base + row[:, None] * (H * 64) + col[None, :],
        mask=row[:, None] < left,
        other=0.0,
    )
    for i in range(1, gl.minimum(16, left).to(gl.int32)):
        a = -gl.load(base + i * (H * 64) + row)
        z = gl.convert_layout(a, gl.SliceLayout(0, L)) + gl.sum(a[:, None] * v, 0)
        v = gl.where(row[:, None] == i, z[None, :], v)
    gl.store(
        Ad + ((start + row[:, None]) * H + h) * 16 + col[None, :],
        v + (row[:, None] == col[None, :]),
        mask=row[:, None] < left,
    )


@gluon.jit
def _mm(a, b, c):
    D: gl.constexpr = gl.BlockedLayout([1, 1], [2, 16], [4, 1], [1, 0])
    return gl.dot_fma(
        gl.convert_layout(a, gl.DotOperandLayout(0, D, 0)),
        gl.convert_layout(b, gl.DotOperandLayout(1, D, 0)),
        c,
    )


@gluon.jit(launch_metadata=_prefill_metadata)
def gluon_gdn_chunk_prefill_inverse_gfx1151(A, Ad, Ai, CU, Plan, H: gl.constexpr):
    D: gl.constexpr = gl.BlockedLayout([1, 1], [2, 16], [4, 1], [1, 0])
    h = gl.program_id(1)
    start, left, _ = _bounds(CU, Plan, gl.program_id(0).to(gl.int64), 64)
    if left <= 0:
        return
    i = gl.arange(0, 16, layout=gl.SliceLayout(1, D))
    j = gl.arange(0, 16, layout=gl.SliceLayout(0, D))
    p = ((start + i[:, None]) * H + h) * 64 + j[None, :]
    diag = ((start + i[:, None]) * H + h) * 16 + j[None, :]
    z = gl.full((16, 16), 0.0, gl.float32, D)
    d0 = gl.load(Ad + diag, mask=i[:, None] < left, other=0.0)
    d1 = gl.load(Ad + diag + 16 * 16 * H, mask=i[:, None] + 16 < left, other=0.0)
    d2 = gl.load(Ad + diag + 32 * 16 * H, mask=i[:, None] + 32 < left, other=0.0)
    d3 = gl.load(Ad + diag + 48 * 16 * H, mask=i[:, None] + 48 < left, other=0.0)
    a10 = gl.load(A + p + 16 * 64 * H, mask=i[:, None] + 16 < left, other=0.0)
    a21 = gl.load(A + p + 32 * 64 * H + 16, mask=i[:, None] + 32 < left, other=0.0)
    a32 = gl.load(A + p + 48 * 64 * H + 32, mask=i[:, None] + 48 < left, other=0.0)
    a20 = gl.load(A + p + 32 * 64 * H, mask=i[:, None] + 32 < left, other=0.0)
    a31 = gl.load(A + p + 48 * 64 * H + 16, mask=i[:, None] + 48 < left, other=0.0)
    a30 = gl.load(A + p + 48 * 64 * H, mask=i[:, None] + 48 < left, other=0.0)
    d10 = -_mm(_mm(d1, a10, z), d0, z)
    d21 = -_mm(_mm(d2, a21, z), d1, z)
    d32 = -_mm(_mm(d3, a32, z), d2, z)
    d20 = -_mm(d2, _mm(a21, d10, _mm(a20, d0, z)), z)
    d31 = -_mm(d3, _mm(a32, d21, _mm(a31, d1, z)), z)
    d30 = -_mm(d3, _mm(a32, d20, _mm(a31, d10, _mm(a30, d0, z))), z)
    # Each lower-triangular block keeps the portable FP32 dot and accumulation order.
    rows = (d0, z, z, z, d10, d1, z, z, d20, d21, d2, z, d30, d31, d32, d3)
    for t in gl.static_range(16):
        gl.store(
            Ai + p + (t // 4) * 16 * H * 64 + (t % 4) * 16,
            rows[t],
            mask=i[:, None] + (t // 4) * 16 < left,
        )


@gluon.jit(launch_metadata=_prefill_metadata)
def gluon_gdn_chunk_prefill_wy_gfx1151(
    K, V, Beta, W, U, A, G, CU, Plan, H: gl.constexpr, HG: gl.constexpr
):
    # Interleave heads before columns. The eight tiles of one chunk
    # reuse the same inverse while it is still hot in L2.
    BW: gl.constexpr = 32
    DOT: gl.constexpr = gl.amd.AMDWMMALayout(1, True, [[0, 1], [1, 0]])
    L: gl.constexpr = gl.BlockedLayout([1, 8], [8, 4], [4, 1], [1, 0])
    DA: gl.constexpr = gl.DotOperandLayout(0, DOT, 16)
    DB: gl.constexpr = gl.DotOperandLayout(1, DOT, 16)
    pid = gl.program_id(0)
    h = pid % H
    tile = (pid // H) % 8
    start, left, _ = _bounds(CU, Plan, pid.to(gl.int64) // (8 * H), 64)
    if left <= 0:
        return
    row = gl.arange(0, 64, layout=gl.SliceLayout(1, L))
    col = gl.arange(0, 64, layout=gl.SliceLayout(0, L))
    a = gl.load(
        A + (start * H + h) * 64 + row[:, None] * (H * 64) + col[None, :],
        mask=row[:, None] < left,
        other=0.0,
    )
    c = (tile % (128 // BW)) * BW + gl.arange(0, BW, layout=gl.SliceLayout(0, L))
    beta = gl.load(Beta + start * H + h + row * H, mask=row < left, other=0.0)
    if tile < 128 // BW:
        ptr = V + (start * H + h) * 128
        stride = H * 128
        dst = U
    else:
        ptr = K + (start * HG + h // (H // HG)) * 128
        stride = HG * 128
        dst = W
    data = gl.load(
        ptr + row[:, None] * stride + c[None, :], mask=row[:, None] < left, other=0.0
    )
    # With BF16 beta, round this product before applying the FP32 decay.
    value = (data * beta[:, None]).to(gl.float32)
    if tile >= 128 // BW:
        decay = gl.load(G + start * H + h + row * H, mask=row < left, other=0.0)
        value = value * gl.exp(decay[:, None])
    av = gl.convert_layout(a, DA)
    bv = gl.convert_layout(value.to(gl.bfloat16), DB)
    z = gl.full((64, BW), 0.0, gl.float32, DOT)
    o = gl.amd.rdna3.wmma(av, bv, z)
    rr = gl.arange(0, 64, layout=gl.SliceLayout(1, DOT))
    cc = (tile % (128 // BW)) * BW + gl.arange(0, BW, layout=gl.SliceLayout(0, DOT))
    gl.store(
        dst + (start * H + h) * 128 + rr[:, None] * (H * 128) + cc[None, :],
        o,
        mask=rr[:, None] < left,
    )


@gluon.jit(launch_metadata=_prefill_metadata)
def gluon_gdn_chunk_prefill_state_gfx1151(
    K, W, U, G, S0, S, Vnew, Final, CU, Offsets, H: gl.constexpr, HG: gl.constexpr
):
    # Keep two 64 x 32 state tiles in FP32 across all chunks of a request.
    BW: gl.constexpr = 32
    D: gl.constexpr = gl.amd.AMDWMMALayout(1, False, [[0, 1], [1, 0], [2, 0]])
    DA: gl.constexpr = gl.DotOperandLayout(0, D, 16)
    DB: gl.constexpr = gl.DotOperandLayout(1, D, 16)
    L: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [8, 1], [1, 0])
    R: gl.constexpr = gl.BlockedLayout([4, 1], [16, 2], [1, 8], [0, 1])
    p = gl.program_id(0) % 4
    nh = gl.program_id(0).to(gl.int64) // 4
    req = nh // H
    h = (nh % H).to(gl.int32)
    start = gl.load(CU + req).to(gl.int64)
    end = gl.load(CU + req + 1).to(gl.int64)
    ct = gl.load(Offsets + req).to(gl.int64)
    ri = gl.arange(0, 64, layout=gl.SliceLayout(1, R))
    rj = gl.arange(0, BW, layout=gl.SliceLayout(0, R)) + p * BW
    origin = nh * 128 * 128 + rj[None, :] * 128 + ri[:, None]
    s0 = gl.convert_layout(gl.load(S0 + origin).to(gl.float32), D)
    s1 = gl.convert_layout(gl.load(S0 + origin + 64).to(gl.float32), D)
    i = gl.arange(0, 64, layout=gl.SliceLayout(1, D))
    j = gl.arange(0, BW, layout=gl.SliceLayout(0, D)) + p * BW
    r = gl.arange(0, 64, layout=gl.SliceLayout(1, L))
    c = gl.arange(0, 64, layout=gl.SliceLayout(0, L))
    for step in range(((end - start + 63) // 64).to(gl.int32)):
        block = step.to(gl.int64)
        at = start + block * 64
        left = end - at
        addr = S + ((ct + block) * H + h) * 128 * 128 + i[:, None] * 128 + j[None, :]
        # Stash the input state for parallel output. Only the copy and
        # WMMA operands are rounded, never the live recurrent state.
        old0 = s0.to(gl.bfloat16)
        old1 = s1.to(gl.bfloat16)
        gl.store(addr, old0)
        gl.store(addr + 64 * 128, old1)
        wt = W + ((at + r[:, None]) * H + h) * 128 + c[None, :]
        w0 = gl.load(wt, mask=r[:, None] < left, other=0.0)
        w1 = gl.load(wt + 64, mask=r[:, None] < left, other=0.0)
        pred = gl.amd.rdna3.wmma(
            gl.convert_layout(w0, DA),
            gl.convert_layout(old0, DB),
            gl.full((64, BW), 0.0, gl.float32, D),
        )
        pred = gl.amd.rdna3.wmma(
            gl.convert_layout(w1, DA), gl.convert_layout(old1, DB), pred
        )
        token = ((at + i[:, None]) * H + h) * 128 + j[None, :]
        resid = (
            gl.load(U + token, mask=i[:, None] < left, other=0.0).to(gl.float32) - pred
        )
        gl.store(Vnew + token, resid, mask=i[:, None] < left)
        last = gl.load(G + (gl.minimum(end, at + 64) - 1) * H + h)
        g = gl.load(G + (at + i) * H + h, mask=i < left, other=0.0)
        delta = gl.convert_layout(
            (resid * gl.exp(gl.minimum(last - g, 0.0))[:, None]).to(gl.bfloat16), DB
        )
        kt = K + ((at + r[:, None]) * HG + h // (H // HG)) * 128 + c[None, :]
        k0 = gl.load(kt, mask=r[:, None] < left, other=0.0)
        k1 = gl.load(kt + 64, mask=r[:, None] < left, other=0.0)
        s0 = gl.amd.rdna3.wmma(
            gl.convert_layout(gl.permute(k0, (1, 0)), DA), delta, s0 * gl.exp(last)
        )
        s1 = gl.amd.rdna3.wmma(
            gl.convert_layout(gl.permute(k1, (1, 0)), DA), delta, s1 * gl.exp(last)
        )
    if Final is not None:
        gl.store(Final + origin, gl.convert_layout(s0, R))
        gl.store(Final + origin + 64, gl.convert_layout(s1, R))


@gluon.jit(launch_metadata=_prefill_metadata, do_not_specialize=["rows"])
def gluon_gdn_chunk_prefill_gfx1151(
    Q, K, V, S, G, O, CU, Plan, scale, rows, H: gl.constexpr, HG: gl.constexpr
):
    # Two query tiles per 64-token chunk. Read a full value head per tile.
    BW: gl.constexpr = 128
    BK: gl.constexpr = 64
    BT: gl.constexpr = 32
    DOT: gl.constexpr = gl.amd.AMDWMMALayout(1, False, [[0, 1], [0, 2], [1, 0]])
    DA: gl.constexpr = gl.DotOperandLayout(0, DOT, 16)
    DB: gl.constexpr = gl.DotOperandLayout(1, DOT, 16)
    LK: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [8, 1], [1, 0])
    LV: gl.constexpr = gl.BlockedLayout([1, 8], [2, 16], [8, 1], [1, 0])
    pid = gl.program_id(0)
    ct = pid.to(gl.int64) // (2 * H)
    h = pid % H
    start, left, _ = _bounds(CU, Plan, ct, 64)
    token = (pid // H) % 2 * BT
    if token >= left:
        return
    qi = token + gl.arange(0, BT, layout=gl.SliceLayout(1, LK))
    ki = gl.arange(0, 64, layout=gl.SliceLayout(1, LK))
    dk = gl.arange(0, BK, layout=gl.SliceLayout(0, LK))
    si = gl.arange(0, BK, layout=gl.SliceLayout(1, LV))
    dv = gl.arange(0, BW, layout=gl.SliceLayout(0, LV))
    key = (start * HG + h // (H // HG)) * 128
    state = (ct * H + h) * 128 * 128
    scores = gl.full((BT, 64), 0.0, gl.float32, DOT)
    out = gl.full((BT, BW), 0.0, gl.float32, DOT)
    for u in gl.static_range(0, 128, BK):
        q = gl.load(
            Q + key + qi[:, None] * HG * 128 + u + dk[None, :],
            mask=qi[:, None] < left,
            other=0.0,
        )
        k = gl.load(
            K + key + ki[:, None] * HG * 128 + u + dk[None, :],
            mask=ki[:, None] < left,
            other=0.0,
        )
        old = gl.load(S + state + (si[:, None] + u) * 128 + dv[None, :])
        a = gl.convert_layout(q, DA)
        b = gl.convert_layout(gl.permute(k, (1, 0)), DB)
        d = gl.convert_layout(old, DB)
        scores = gl.amd.rdna3.wmma(a, b, scores)
        out = gl.amd.rdna3.wmma(a, d, out)
    i = token + gl.arange(0, BT, layout=gl.SliceLayout(1, DOT))
    j = gl.arange(0, 64, layout=gl.SliceLayout(0, DOT))
    gp = G + start * H + h
    gi = gl.load(gp + i * H, mask=i < left, other=0.0)
    gj = gl.load(gp + j * H, mask=j < left, other=0.0)
    out = out * gl.exp(gi[:, None])
    low = i[:, None] >= j[None, :]
    factors = gl.exp(gl.minimum(gi[:, None] - gj[None, :], 0.0))
    scores = gl.where(low, scores * factors, 0.0)
    vi = gl.arange(0, 64, layout=gl.SliceLayout(1, LV))
    val = (start * H + h) * 128
    v = gl.load(
        V + val + vi[:, None] * H * 128 + dv[None, :],
        mask=vi[:, None] < left,
        other=0.0,
    )
    prob = gl.convert_layout(scores.to(gl.bfloat16), DA)
    value = gl.convert_layout(v, DB)
    zero = gl.full((BT, BW), 0.0, gl.float32, DOT)
    corr = gl.amd.rdna3.wmma(prob, value, zero)
    # Match the FMA order of the portable output kernel. Only its 16-row
    # tile contracts the state term. Tile size depends on the packed batch.
    if rows <= 16:
        r = gl.fma(out, scale, corr * scale)
    else:
        r = gl.fma(corr, scale, out * scale)
    oc = gl.arange(0, BW, layout=gl.SliceLayout(0, DOT))
    gl.store(O + val + i[:, None] * H * 128 + oc[None, :], r, mask=i[:, None] < left)


def validate_prefill_inputs(q, k, v, g, beta, initial_state, cu_seqlens) -> None:
    """Check packed GDN tensors, including zero-token batches without a plan."""
    batch, rows, hg, dim = q.shape
    h, value_dim = v.shape[2:]
    n = cu_seqlens.numel() - 1
    if (
        batch != 1
        or dim != 128
        or value_dim != 128
        or not hg
        or not h
        or h % hg
        or k.shape != q.shape
        or v.shape[:2] != (1, rows)
        or {q.dtype, k.dtype, v.dtype} != {torch.bfloat16}
        or g.shape != v.shape[:-1]
        or beta.shape != g.shape
        or not isinstance(initial_state, torch.Tensor)
        or initial_state.shape != (n, h, 128, 128)
        or not q.is_cuda
        or any(t.device != q.device for t in (k, v, g, beta, initial_state))
    ):
        raise ValueError(
            "Expected packed BF16 GDN with 128-wide heads and a dense K-last state"
        )


def launch_gluon_gdn_chunk_prefill_gfx1151(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    chunks: torch.Tensor,
    subchunks: torch.Tensor,
    offsets: torch.Tensor,
    scale: float,
    qk_l2norm: bool,
    output_final_state: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return BF16 token outputs and, if requested, the FP32 K-last state."""
    validate_prefill_inputs(q, k, v, g, beta, initial_state, cu_seqlens)
    h, hg = v.shape[2], k.shape[2]
    n = len(cu_seqlens) - 1
    if (
        cu_seqlens.ndim != 1
        or offsets.shape != cu_seqlens.shape
        or chunks.shape[1:] != (2,)
        or subchunks.shape[1:] != (2,)
        or any(
            t.device != q.device
            or not t.is_contiguous()
            or t.dtype not in (torch.int32, torch.int64)
            for t in (cu_seqlens, chunks, subchunks, offsets)
        )
    ):
        raise ValueError("Expected packed sequence offsets and two-column chunk plans")
    nt = len(chunks)
    q, k, v, g, beta, initial_state = (
        x.contiguous() for x in (q, k, v, g, beta, initial_state)
    )
    if qk_l2norm:
        q0, k0 = q, k
        q, k = torch.empty_like(q), torch.empty_like(k)
        for src, dst in ((q0, q), (k0, k)):
            rows = src.numel() // 128
            gluon_gdn_chunk_prefill_norm_gfx1151[((rows + 15) // 16,)](
                src, dst, 1e-6, rows, num_warps=8
            )

    # Chunk plans belong to the caller. Release each scratch tensor after
    # its last use so the next stage can reuse its storage.
    grid = (nt, h)
    s = torch.empty_like(g, dtype=torch.float32)
    a = g.new_empty(*g.shape, 64, dtype=torch.float32)
    ad = g.new_empty(*g.shape, 16, dtype=torch.float32)
    ai = torch.empty_like(a, dtype=k.dtype)
    gluon_gdn_chunk_prefill_cumsum_gfx1151[grid](
        g, s, cu_seqlens, chunks, h, num_warps=2
    )
    gluon_gdn_chunk_prefill_kkt_gfx1151[grid](
        k, beta, s, a, cu_seqlens, chunks, h, hg, num_warps=8
    )
    gluon_gdn_chunk_prefill_diagonal_gfx1151[(len(subchunks), h)](
        a, ad, cu_seqlens, subchunks, h, num_warps=1, num_stages=1
    )
    gluon_gdn_chunk_prefill_inverse_gfx1151[grid](
        a, ad, ai, cu_seqlens, chunks, h, num_warps=4
    )
    del a, ad

    w, u = torch.empty_like(v), torch.empty_like(v)
    gluon_gdn_chunk_prefill_wy_gfx1151[(nt * h * 8,)](
        k, v, beta, w, u, ai, s, cu_seqlens, chunks, h, hg, num_warps=4, num_stages=1
    )
    del ai
    states = k.new_empty(1, nt, h, 128, 128)
    resid = torch.empty_like(v)
    final = (
        k.new_empty(n, h, 128, 128, dtype=torch.float32) if output_final_state else None
    )
    gluon_gdn_chunk_prefill_state_gfx1151[(n * h * 4,)](
        k,
        w,
        u,
        s,
        initial_state,
        states,
        resid,
        final,
        cu_seqlens,
        offsets,
        h,
        hg,
        num_warps=8,
        num_stages=1,
    )
    del w, u
    out = torch.empty_like(v)
    gluon_gdn_chunk_prefill_gfx1151[(nt * h * 2,)](
        q,
        k,
        resid,
        states,
        s,
        out,
        cu_seqlens,
        chunks,
        scale,
        q.shape[1],
        h,
        hg,
        num_warps=8,
        num_stages=1,
        llvm_cl_opts="slp-schedule-budget=100",
    )
    return out, final
