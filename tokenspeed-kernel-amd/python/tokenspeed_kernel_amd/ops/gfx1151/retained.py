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


"""Short-chain GDN verify with retained FP32 history on RDNA 3.5."""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._triton import gl, gluon


def _metadata(grid, kernel, args):
    return {"name": kernel.name}


@gluon.jit
def _dot(a, b, c):
    layout: gl.constexpr = c.type.layout
    return gl.dot_fma(
        gl.convert_layout(a, gl.DotOperandLayout(0, layout, 0)),
        gl.convert_layout(b, gl.DotOperandLayout(1, layout, 0)),
        c,
    )


@gluon.jit
def _scales(Q, K, T, sq, sk, scale, NORM: gl.constexpr, BT: gl.constexpr):
    # Keep the portable kernel's groups of 32 and its FP32 reduction order.
    L: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [1, 1], [1, 0])
    r = gl.arange(0, BT, layout=gl.SliceLayout(1, L))
    c = gl.arange(0, 32, layout=gl.SliceLayout(0, L))
    if NORM:
        nq = gl.full((BT,), 0.0, gl.float32, gl.SliceLayout(1, L))
        nk = gl.full((BT,), 0.0, gl.float32, gl.SliceLayout(1, L))
        for k in gl.static_range(0, 128, 32):
            q = gl.load(
                Q + r[:, None].to(gl.int64) * sq + k + c[None, :], r[:, None] < T, 0.0
            ).to(gl.float32)
            key = gl.load(
                K + r[:, None].to(gl.int64) * sk + k + c[None, :], r[:, None] < T, 0.0
            ).to(gl.float32)
            nq += gl.sum(q * q, 1)
            nk += gl.sum(key * key, 1)
        return scale / gl.sqrt(nq + 1e-6), 1.0 / gl.sqrt(nk + 1e-6)
    else:
        ones = gl.full((BT,), 1.0, gl.float32, gl.SliceLayout(1, L))
        return ones * scale, ones


@gluon.jit
def _history_decay(gates, length, width: gl.constexpr):
    # Each correction decays only through later rows of the same tile.
    L: gl.constexpr = gl.BlockedLayout([1], [32], [1], [0])
    i = gl.arange(0, 16, layout=L)
    g = gl.load(gates + i * width, i < length, 0.0)
    suffix = gl.cumsum(g, axis=0, reverse=True)
    after = gl.gather(suffix, gl.minimum(i + 1, 15), axis=0)
    return gl.exp(gl.sum(g, 0)), gl.exp(gl.where(i < 15, after, 0.0))


@gluon.jit(
    launch_metadata=_metadata,
    do_not_specialize=["T", "rs", "ss", "nslots", "si", "sq", "sk", "sv", "sa", "sb"],
    do_not_specialize_on_alignment=["A", "B"],
)
def gluon_gdn_decode_mtp_retained_gfx1151(
    Q,
    K,
    V,
    A,
    B,
    ALog,
    Bias,
    State,
    Index,
    Records,
    Slots,
    Prev,
    Lens,
    Y,
    T,
    rs,
    ss,
    nslots,
    si,
    scale,
    sq,
    sk,
    sv,
    sa,
    sb,
    H: gl.constexpr,
    HV: gl.constexpr,
    NORM: gl.constexpr,
):
    BT: gl.constexpr = 4
    BV: gl.constexpr = 32
    W: gl.constexpr = H * 128 + HV * 129
    L: gl.constexpr = gl.BlockedLayout([1, 4], [8, 4], [1, 1], [1, 0])
    D: gl.constexpr = gl.BlockedLayout([1, 1], [2, 16], [1, 1], [1, 0])
    G: gl.constexpr = gl.BlockedLayout([1, 1], [8, 4], [1, 1], [1, 0])
    tile = gl.program_id(0)
    batch = (gl.program_id(1) // HV).to(gl.int64)
    h = gl.program_id(1) % HV
    kh = h // (HV // H)
    page = gl.load(Index + batch * si).to(gl.int64)
    slot = gl.load(Slots + batch)
    active = (page >= 0) & (slot > 0) & (slot < nslots - 1)
    previous = gl.load(Prev + batch).to(gl.int64)
    length = gl.load(Lens + previous, active & (previous >= 0), 0).to(gl.int64)
    rec = Records + slot * rs
    candidates = rec + length * W

    # Each wave projects a K-last slice of the page for all four rows.
    row = batch * T
    q0 = Q + row * sq + kh * 128
    k0 = K + row * sk + kh * 128
    rq, rk = _scales(q0, k0, T, sq, sk, scale, NORM, BT)
    rq = gl.convert_layout(rq, gl.SliceLayout(1, L))
    rk = gl.convert_layout(rk, gl.SliceLayout(1, L))
    p = gl.arange(0, BT, layout=gl.SliceLayout(1, L))
    c = gl.arange(0, 16, layout=gl.SliceLayout(0, L))
    z = tile * BV + gl.arange(0, BV, layout=gl.SliceLayout(1, L))
    pq = q0 + p[:, None].to(gl.int64) * sq + c[None, :]
    pk = k0 + p[:, None].to(gl.int64) * sk + c[None, :]
    ptr = State + page * ss + h * 16384 + z[:, None] * 128 + c[None, :]
    qh = gl.full((BT, BV), 0.0, gl.float32, D)
    key_h = gl.full((BT, BV), 0.0, gl.float32, D)
    qk = gl.full((BT, BT), 0.0, gl.float32, G)
    kk = gl.full((BT, BT), 0.0, gl.float32, G)
    for k in range(0, 128, 16):
        s = gl.load(ptr + k, page >= 0, 0.0)
        x = gl.load(pq + k, p[:, None] < T, 0.0).to(gl.float32) * rq[:, None]
        y = gl.load(pk + k, p[:, None] < T, 0.0).to(gl.float32) * rk[:, None]
        qh = _dot(x, gl.permute(s, (1, 0)), qh)
        key_h = _dot(y, gl.permute(s, (1, 0)), key_h)
        qk = _dot(x, gl.permute(y, (1, 0)), qk)
        kk = _dot(y, gl.permute(y, (1, 0)), kk)
        if active & (tile == 0) & (h % (HV // H) == 0):
            gl.store(
                candidates + p[:, None] * W + kh * 128 + c[None, :] + k,
                y,
                p[:, None] < T,
            )

    # Replay accepted updates in projection space. The page stays read-only.
    for start in range(0, length, 16):
        history = rec + start.to(gl.int64) * W
        base, weights = _history_decay(
            history + H * 128 + HV * 128 + h, length - start, W
        )
        r = gl.arange(0, 16, layout=gl.SliceLayout(1, L))
        mask = r[:, None] < length - start
        hk = gl.full((BT, 16), 0.0, gl.float32, D)
        hq = gl.full((BT, 16), 0.0, gl.float32, D)
        for k in range(0, 128, 16):
            past = gl.load(
                history + r[:, None] * W + kh * 128 + c[None, :] + k, mask, 0.0
            )
            x = gl.load(pq + k, p[:, None] < T, 0.0).to(gl.float32) * rq[:, None]
            y = gl.load(pk + k, p[:, None] < T, 0.0).to(gl.float32) * rk[:, None]
            hq = _dot(x, gl.permute(past, (1, 0)), hq)
            hk = _dot(y, gl.permute(past, (1, 0)), hk)
        cols = tile * BV + gl.arange(0, BV, layout=gl.SliceLayout(0, L))
        updates = gl.load(
            history + r[:, None] * W + H * 128 + h * 128 + cols[None, :], mask, 0.0
        )
        updates *= gl.convert_layout(weights, gl.SliceLayout(1, L))[:, None]
        qh = _dot(hq, updates, gl.where(base > 0, qh * base, 0.0))
        key_h = _dot(hk, updates, gl.where(base > 0, key_h * base, 0.0))

    i = gl.arange(0, BT, layout=gl.SliceLayout(1, G))
    j = gl.arange(0, BT, layout=gl.SliceLayout(0, G))
    a = gl.load(A + (row + i) * sa + h, i < T, 0.0).to(gl.float32)
    b = gl.load(B + (row + i) * sb + h, i < T, 0.0).to(gl.float32)
    dt = a + gl.load(Bias + h).to(gl.float32)
    softplus = gl.where(dt <= 20.0, gl.log(1.0 + gl.exp(dt)), dt)
    gate = gl.maximum(-gl.exp(gl.load(ALog + h).to(gl.float32)) * softplus, -1e30)
    gate = gl.where(i < T, gate, 0.0)
    beta = gl.where(i < T, 1.0 / (1.0 + gl.exp(-b)), 0.0)
    if active & (tile == 0):
        gl.store(candidates + i * W + H * 128 + HV * 128 + h, gate, i < T)

    # Sum gates on each subchain directly to avoid subtracting large logs.
    causal = i[:, None] >= j[None, :]
    prefix = gl.where(
        causal, gl.convert_layout(gate, gl.SliceLayout(0, G))[None, :], 0.0
    )
    decay0 = gl.convert_layout(gl.exp(gl.sum(prefix, 1)), gl.SliceLayout(1, D))[:, None]
    zeros = gl.full((BT, BT), 0.0, gl.float32, G)
    segment = _dot(prefix, gl.permute(gl.where(causal, 0.0, 1.0), (1, 0)), zeros)
    decay = gl.where(causal, gl.exp(segment), 0.0)

    # Invert the two unit lower triangular 2x2 blocks, then their coupling.
    block = i[:, None] ^ j[None, :]
    m = gl.where(i[:, None] > j[None, :], beta[:, None] * decay * kk, 0.0)
    inv = (block == 0).to(gl.float32) - gl.where(block == 1, m, 0.0)
    inv -= _dot(inv, _dot(gl.where(block >= 2, m, 0.0), inv, zeros), zeros)

    t = gl.arange(0, BT, layout=gl.SliceLayout(1, D))
    v = tile * BV + gl.arange(0, BV, layout=gl.SliceLayout(0, D))
    val = gl.load(
        V + (row + t[:, None]) * sv + h * 128 + v[None, :], t[:, None] < T, 0.0
    ).to(gl.float32)
    key_h = gl.where(decay0 > 0, decay0 * key_h, 0.0)
    qh = gl.where(decay0 > 0, decay0 * qh, 0.0)
    residual = gl.convert_layout(beta, gl.SliceLayout(1, D))[:, None] * (val - key_h)
    u = _dot(inv, residual, gl.full((BT, BV), 0.0, gl.float32, D))
    gl.store(
        candidates + t[:, None] * W + H * 128 + h * 128 + v[None, :],
        u,
        active & (t[:, None] < T),
    )
    o = _dot(decay * qk, u, qh)
    gl.store(
        Y + ((row + t[:, None]) * HV + h) * 128 + v[None, :],
        gl.where(page >= 0, o, 0.0),
        t[:, None] < T,
    )


def launch_gluon_gdn_decode_mtp_retained_gfx1151(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    A_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    b: torch.Tensor,
    initial_state: torch.Tensor,
    initial_state_indices: torch.Tensor,
    records: torch.Tensor,
    slots: torch.Tensor,
    previous_rows: torch.Tensor,
    previous_lengths: torch.Tensor,
    scale: float,
    use_qk_l2norm: bool,
) -> torch.Tensor:
    """Verify a dense chain and append FP32 corrections to the caller's arena."""
    batch, tokens, heads, dim = q.shape
    value_heads, value_dim = v.shape[2:]
    if (
        not 1 <= tokens <= 4
        or dim != 128
        or value_dim != 128
        or not heads
        or not value_heads
        or value_heads % heads
        or k.shape != q.shape
        or v.shape[:2] != (batch, tokens)
        or a.shape != (batch, tokens, value_heads)
        or b.shape != a.shape
        or A_log.shape != (value_heads,)
        or dt_bias.shape != A_log.shape
        or {q.dtype, k.dtype, v.dtype} != {torch.bfloat16}
        or not {a.dtype, b.dtype, A_log.dtype, dt_bias.dtype}
        <= {torch.float16, torch.bfloat16, torch.float32}
        or not q.is_cuda
        or any(t.data_ptr() % 8 or t.stride(1) % 4 for t in (q, k))
        or any(t.stride(2) != 128 for t in (q, k, v))
        or any(
            t.device != q.device
            or t.stride(-1) != 1
            or (batch > 1 and t.stride(0) != tokens * t.stride(1))
            for t in (q, k, v, a, b)
        )
    ):
        raise ValueError("Expected 1-4 dense BF16 rows with aligned 128-wide heads")
    if (
        initial_state.dtype != torch.float32
        or initial_state.shape[1:] != (value_heads, 128, 128)
        or initial_state.stride()[1:] != (16384, 128, 1)
        or initial_state.device != q.device
        or initial_state_indices.device != q.device
        or initial_state_indices.shape != (batch,)
        or initial_state_indices.dtype not in (torch.int32, torch.int64)
        or records.dtype != torch.float32
        or records.ndim != 3
        or records.shape[1] < tokens
        or records.shape[2] != heads * 128 + value_heads * 129
        or slots.shape != (batch,)
        or slots.dtype != torch.int64
        or previous_rows.shape != (batch,)
        or previous_lengths.ndim != 2
        or previous_lengths.shape[0] != 2
        or previous_lengths.shape[1] < batch
        or previous_rows.dtype != torch.int32
        or previous_lengths.dtype != torch.int32
        or any(
            t.device != q.device or not t.is_contiguous()
            for t in (A_log, dt_bias, records, slots, previous_rows, previous_lengths)
        )
    ):
        raise ValueError("Expected K-last FP32 pages and packed retained GDN history")
    out = q.new_empty(v.shape)
    if batch:
        gluon_gdn_decode_mtp_retained_gfx1151[(4, batch * value_heads)](
            q,
            k,
            v,
            a,
            b,
            A_log,
            dt_bias,
            initial_state,
            initial_state_indices,
            records,
            slots,
            previous_rows,
            previous_lengths,
            out,
            tokens,
            records.stride(0),
            initial_state.stride(0),
            records.shape[0],
            initial_state_indices.stride(0),
            scale,
            q.stride(1),
            k.stride(1),
            v.stride(1),
            a.stride(1),
            b.stride(1),
            heads,
            value_heads,
            use_qk_l2norm,
            num_warps=1,
            num_stages=1,
        )
    return out
