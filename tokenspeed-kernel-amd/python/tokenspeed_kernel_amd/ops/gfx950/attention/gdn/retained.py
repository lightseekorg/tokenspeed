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

"""Short GDN chain verification against a checkpoint and accepted FP32 records."""

from tokenspeed_kernel_amd._triton import gl, gluon, triton

cdna4 = gl.amd.cdna4


def _launch_metadata(grid, kernel, args):
    """Count the checkpoint products and compulsory traffic for an empty history."""
    q, v, state = args["q"], args["v"], args["state"]
    batch, tokens, heads, key_dim = q.shape
    channels = v.shape[2] * v.shape[3]
    records = batch * tokens * (heads * key_dim + channels + v.shape[2])
    return {
        "name": kernel.name,
        "flops32": 4 * batch * tokens * channels * key_dim,
        "bytes": batch * channels * key_dim * state.element_size()
        + 2 * (q.numel() + v.numel()) * q.element_size()
        + 4 * records,
    }


@gluon.jit
def _square_norm(x, L: gl.constexpr):
    # Match the four successive K32 reductions of the FP32 chunked verifier.
    partial = gl.sum(gl.reshape(x * x, (8, 4, 32)), 2)
    partial = gl.convert_layout(
        partial, gl.BlockedLayout([1, 4], [64, 1], [1, 1], [1, 0])
    )
    ac, bd = gl.split(gl.reshape(partial, (8, 2, 2)))
    a, c = gl.split(ac)
    b, d = gl.split(bd)
    return gl.convert_layout(a + b + c + d, L)


@gluon.jit
def _dot(x, y, acc):
    M: gl.constexpr = gl.amd.AMDMFMALayout(4, [16, 16, 4], False, [1, 1])
    return cdna4.mfma(
        gl.convert_layout(x, gl.DotOperandLayout(0, M, k_width=1)),
        gl.convert_layout(y, gl.DotOperandLayout(1, M, k_width=1)),
        gl.convert_layout(acc, M),
    )


@gluon.jit
def _interleave(x, y):
    # For each token, pack two rows from x followed by two rows from y.
    a = gl.reshape(x, (4, 2, 128))
    b = gl.reshape(y, (4, 2, 128))
    return gl.reshape(gl.permute(gl.join(a, b), (0, 3, 1, 2)), (16, 128))


@gluon.jit
def _query_key(products, L: gl.constexpr):
    # Keep rows 4t (query) and 4t+1 (key), discarding their replicas.
    groups = gl.permute(gl.reshape(products, (4, 4, 16)), (0, 2, 1))
    even, odd = gl.split(gl.reshape(groups, (64, 2, 2)))
    q, _ = gl.split(even)
    k, _ = gl.split(odd)
    return gl.convert_layout(q, L), gl.convert_layout(k, L)


@gluon.jit
def _entry(x, t: gl.constexpr, j: gl.constexpr, L: gl.constexpr):
    return gl.gather(x, gl.full((64,), 16 * t + 4 * j + 3, gl.int32, layout=L), 0)


@gluon.jit
def _solve(value, qh, kh, qk, kk, gate, beta, lane, L: gl.constexpr):
    # Each 16-lane group owns a token. Column 4j+3 holds its dot with key j.
    t, j = lane // 16, lane // 4 % 4
    g0 = _entry(gate, 0, 0, L)
    g1 = gl.where(t >= 1, _entry(gate, 1, 0, L), 0.0)
    g2 = gl.where(t >= 2, _entry(gate, 2, 0, L), 0.0)
    g3 = gl.where(t >= 3, _entry(gate, 3, 0, L), 0.0)
    initial = gl.exp((g0 + g2) + (g1 + g3))
    # Sum each segment directly to avoid subtracting large log decays.
    segment = (
        gl.where(j < 1, g1, 0.0) + gl.where(j < 2, g2, 0.0) + gl.where(j < 3, g3, 0.0)
    )
    decay = gl.where(t >= j, gl.exp(segment), 0.0)
    m = beta * decay * kk
    m10 = _entry(m, 1, 0, L)
    m21 = _entry(m, 2, 1, L)
    m31 = _entry(m, 3, 1, L)
    m32 = _entry(m, 3, 2, L)
    # Invert the two 2x2 diagonal blocks, then the lower-left block.
    # Keep the same FP32 product and accumulation order as the block solve.
    p20 = gl.fma(m21, -m10, _entry(m, 2, 0, L))
    p30 = gl.fma(m31, -m10, _entry(m, 3, 0, L))
    # These products round before the subtraction (enable_fp_fusion=False).
    r30 = m32 * p20 - p30
    r31 = m32 * m21 - m31
    inv = (
        gl.where(t == 0, 1.0, gl.where(t == 1, -m10, gl.where(t == 2, -p20, r30))),
        gl.where(t == 0, 0.0, gl.where(t == 1, 1.0, gl.where(t == 2, -m21, r31))),
        gl.where(t < 2, 0.0, gl.where(t == 2, 1.0, -m32)),
        gl.where(t < 3, 0.0, 1.0),
    )
    rhs = beta * (value - gl.where(initial > 0.0, initial * kh, 0.0))
    update = gl.full((64,), 0.0, gl.float32, layout=L)
    for col in gl.static_range(4):
        r = gl.gather(rhs, col * 16 + lane % 16, 0)
        update = gl.fma(inv[col], r, update)
    out = gl.where(initial > 0.0, initial * qh, 0.0)
    mix = decay * qk
    for col in gl.static_range(4):
        weight = gl.gather(mix, 16 * t + 4 * col + 3, 0)
        u = gl.gather(update, col * 16 + lane % 16, 0)
        out = gl.fma(weight, u, out)
    return update, out


@gluon.jit
def _apply_history(
    proj,
    x,
    base,
    length,
    head,
    hv,
    values,
    H: gl.constexpr,
    HV: gl.constexpr,
    V: gl.constexpr,
):
    L: gl.constexpr = gl.BlockedLayout([1], [64], [1], [0])
    IO: gl.constexpr = gl.BlockedLayout([1, 1], [4, 16], [1, 1], [1, 0])
    READ: gl.constexpr = gl.BlockedLayout([1, 8], [4, 16], [1, 1], [1, 0])
    WIDTH: gl.constexpr = H * 128 + HV * (V + 1)
    # Bound reads to the accepted prefix. Candidate writes may already be in flight.
    history = cdna4.buffer.make_buffer_descriptor(
        base, gl.minimum(length, 16) * WIDTH * 4
    )
    rank = gl.arange(0, 16, layout=L)
    gates = cdna4.buffer.load(history, rank * WIDTH + H * 128 + HV * V + hv)
    row = gl.arange(0, 16, layout=gl.SliceLayout(1, IO))
    updates = cdna4.buffer.load(
        history, row[:, None] * WIDTH + H * 128 + hv * V + values[None, :]
    )
    past = gl.arange(0, 16, layout=gl.SliceLayout(1, READ))
    keys = gl.arange(0, 128, layout=gl.SliceLayout(0, READ))
    past_keys = cdna4.buffer.load(
        history, past[:, None] * WIDTH + head * 128 + keys[None, :]
    )
    # Each correction is weighted by decays strictly after its own record.
    suffix = gl.cumsum(gates, 0, reverse=True)
    after = gl.gather(suffix, gl.minimum(rank + 1, 15), 0)
    weights = gl.convert_layout(
        gl.exp(gl.where(rank < 15, after, 0.0)), gl.SliceLayout(1, IO)
    )
    decay = gl.exp(gl.sum(gates, 0))
    products = _dot(
        x, gl.permute(past_keys, (1, 0)), gl.zeros((16, 16), gl.float32, layout=IO)
    )
    return _dot(
        products, updates * weights[:, None], gl.where(decay > 0, proj * decay, 0.0)
    )


@gluon.jit(
    launch_metadata=_launch_metadata,
    do_not_specialize=[
        "T",
        "a_stride",
        "b_stride",
        "slot_stride",
        "slot_count",
        "index_stride",
    ],
    do_not_specialize_on_alignment=["a", "b", "indices", "slots", "previous_rows"],
)
def gluon_gdn_decode_mtp_retained_gfx950(
    q,
    k,
    v,
    a,
    b,
    A_log,
    dt_bias,
    out,
    state,
    indices,
    records,
    slots,
    previous_rows,
    previous_lengths,
    slot_stride,
    slot_count,
    state_stride,
    index_stride,
    q_stride,
    k_stride,
    v_stride,
    a_stride,
    b_stride,
    scale,
    T,
    H: gl.constexpr,
    HV: gl.constexpr,
    V: gl.constexpr,
    NORMALIZE: gl.constexpr,
    MULTI_TILE: gl.constexpr,
):
    """One wave projects four query/key pairs against eight checkpoint rows."""
    WIDTH: gl.constexpr = H * 128 + HV * (V + 1)
    X: gl.constexpr = gl.BlockedLayout([1, 2], [4, 16], [1, 1], [1, 0])
    READ: gl.constexpr = gl.BlockedLayout([1, 8], [4, 16], [1, 1], [1, 0])
    IO: gl.constexpr = gl.BlockedLayout([1, 1], [4, 16], [1, 1], [1, 0])
    L: gl.constexpr = gl.BlockedLayout([1], [64], [1], [0])
    tile, hv = gl.program_id(0), gl.program_id(1)
    n = gl.program_id(2).to(gl.int64)
    head = hv // (HV // H)
    page = gl.load(indices + n * index_stride).to(gl.int64)
    slot = gl.load(slots + n).to(gl.int64)
    previous = gl.load(previous_rows + n).to(gl.int64)
    live = (slot > 0) & (slot < slot_count - 1) & (page >= 0)
    length = gl.load(previous_lengths + previous, live & (previous >= 0), 0)
    base = records + slot * slot_stride

    state_base = state + page * state_stride + hv * V * 128
    channels = tile * 8 + gl.arange(0, 8, layout=gl.SliceLayout(1, READ))
    keys = gl.arange(0, 128, layout=gl.SliceLayout(0, READ))
    dense = cdna4.buffer_load(
        state_base,
        channels[:, None] * 128 + keys[None, :],
        mask=(page >= 0) & (channels[:, None] < V),
    ).to(gl.float32)

    pos = gl.arange(0, 8, layout=gl.SliceLayout(1, X))
    key = pos % 2 != 0
    node = pos // 2
    row = n * T + node
    ptr = gl.where(key, k + row * k_stride, q + row * q_stride) + head * 128
    keys = gl.arange(0, 128, layout=gl.SliceLayout(0, X))
    raw = gl.load(ptr[:, None] + keys[None, :], node[:, None] < T, 0).to(gl.float32)
    if NORMALIZE:
        d = gl.sqrt(_square_norm(raw, gl.SliceLayout(1, X)) + 1e-6)
        factor = gl.where(key, 1.0 / d, scale / d)
    else:
        factor = gl.where(key, 1.0, scale)
    normed = raw * factor[:, None]

    lane = gl.arange(0, 64, layout=L)
    t = lane // 16
    vc = tile * 8 + (lane % 16 // 4) * 2 + lane % 2
    token = n * T + t
    value = gl.load(v + token * v_stride + hv * V + vc, (t < T) & (vc < V), 0).to(
        gl.float32
    )
    z = gl.load(a + token * a_stride + hv, t < T, 0).to(gl.float32)
    logit = gl.load(b + token * b_stride + hv, t < T, 0).to(gl.float32)
    z += gl.load(dt_bias + hv).to(gl.float32)
    rate = gl.exp(gl.load(A_log + hv).to(gl.float32))
    softplus = gl.where(z <= 20.0, gl.log(1.0 + gl.exp(z)), z)
    gate = gl.where(t < T, gl.maximum(-rate * softplus, -1e30), 0.0)
    beta = gl.where(t < T, 1.0 / (1.0 + gl.exp(-logit)), 0.0)

    # Columns 4j, 4j+1 project the state. Column 4j+3 projects key j.
    # Save the Gram terms before updating the state projections with history.
    x = _interleave(normed, normed)
    rhs = _interleave(gl.convert_layout(dense, X), normed)
    proj = _dot(x, gl.permute(rhs, (1, 0)), gl.zeros((16, 16), gl.float32, layout=IO))
    qk, kk = _query_key(proj, L)
    col = gl.arange(0, 16, layout=gl.SliceLayout(0, IO))
    values = tile * 8 + (col // 4) * 2 + col % 2
    if V % 8:
        values = gl.minimum(values, V - 1)
    if length > 0:
        proj = _apply_history(proj, x, base, length, head, hv, values, H, HV, V)
    if MULTI_TILE:
        for start in range(16, length, 16):
            proj = _apply_history(
                proj,
                x,
                base + start.to(gl.int64) * WIDTH,
                length - start,
                head,
                hv,
                values,
                H,
                HV,
                V,
            )
    qh, kh = _query_key(proj, L)
    update, result = _solve(value, qh, kh, qk, kk, gate, beta, lane, L)

    candidates = base + length.to(gl.int64) * WIDTH
    if live & (tile == 0) & (hv % (HV // H) == 0):
        rows = candidates + node * WIDTH + head * 128
        gl.store(rows[:, None] + keys[None, :], normed, (key & (node < T))[:, None])
    write = (t < T) & (lane % 4 < 2) & (vc < V)
    rows = candidates + t * WIDTH + H * 128
    gl.store(rows + hv * V + vc, update, live & write)
    gl.store(rows + HV * V + hv, gate, live & (t < T) & (lane % 16 == 0) & (tile == 0))
    gl.store(out + (token * HV + hv) * V + vc, gl.where(page >= 0, result, 0.0), write)


def launch_gluon_gdn_decode_mtp_retained_gfx950(
    q,
    k,
    v,
    a,
    b,
    A_log,
    dt_bias,
    *,
    initial_state,
    initial_state_indices,
    records,
    slots,
    previous_rows,
    previous_lengths,
    scale,
    use_qk_l2norm,
):
    """Read checkpoint pages and accepted history, then append the candidate rows.

    Each live slot needs room after its accepted prefix for all candidate tokens.
    Return the verify output in query dtype and value shape. State pages are read-only.
    """
    batch, tokens, heads, _ = q.shape
    value_heads, dim = v.shape[2:]
    out = q.new_empty(v.shape)
    if batch == 0:
        return out
    gluon_gdn_decode_mtp_retained_gfx950[(triton.cdiv(dim, 8), value_heads, batch)](
        q,
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        out,
        initial_state,
        initial_state_indices,
        records,
        slots,
        previous_rows,
        previous_lengths,
        records.stride(0),
        records.shape[0],
        initial_state.stride(0),
        initial_state_indices.stride(0),
        q.stride(1),
        k.stride(1),
        v.stride(1),
        a.stride(1),
        b.stride(1),
        scale,
        tokens,
        heads,
        value_heads,
        dim,
        use_qk_l2norm,
        records.shape[1] > 16,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return out
