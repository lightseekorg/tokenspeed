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

"""Fuse accepted-prefix replay with a chain verify sharing one state read.

The triangular solve uses T previous keys and T new keys. Up to T=5, pack
the T queries into spare columns as well. For longer windows reuse the state
tile for a separate query product, keeping both coefficient axes at 16.
Only the accepted prefix is stored in the state pool.
"""

from tokenspeed_kernel_ppu._triton import tl, triton


@triton.jit
def _column16(tile, index: tl.constexpr):
    # Each split selects one index bit without a masked reduction over the tile.
    rows: tl.constexpr = tile.shape[0]
    for bit in tl.static_range(4):
        even, odd = tl.split(tl.reshape(tile, (rows, 8 >> bit, 2)))
        tile = odd if (index >> bit) & 1 else even
    return tl.reshape(tile, (rows,))


@triton.jit(
    do_not_specialize=["scale", "capacity", "payload_bank_stride", "page_bank_stride"]
)
def gdn_deferred_verify_kernel(
    Q,
    K,
    V,
    A,
    B,
    A_log,
    dt_bias,
    state_pool,
    indices,
    payload,
    pending_rows,
    steps,
    pages,
    output,
    scale,
    capacity,
    payload_bank_stride,
    page_bank_stride,
    q_strides: tl.constexpr,
    k_strides: tl.constexpr,
    v_strides: tl.constexpr,
    a_strides: tl.constexpr,
    b_strides: tl.constexpr,
    state_stride: tl.constexpr,
    index_stride: tl.constexpr,
    log_a_stride: tl.constexpr,
    bias_stride: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    D: tl.constexpr,
    T: tl.constexpr,
    BV: tl.constexpr,
    PREPARED_LENGTHS: tl.constexpr,
    NORMALIZE: tl.constexpr,
    TILES: tl.constexpr,
):
    hv = tl.program_id(1)
    row = tl.program_id(2).to(tl.int64)
    h = hv // (HV // H)
    keys = tl.arange(0, D)
    cols = tl.arange(0, 16)
    tl.static_assert(2 * T <= 16)
    Q_START: tl.constexpr = 2 * T if 3 * T <= 16 else T
    tok = cols % T
    is_new = (cols >= T) & (cols < 2 * T)
    is_query = (cols >= Q_START) & (cols < Q_START + T)
    page = tl.load(indices + row * index_stride).to(tl.int64)
    capacity64 = capacity.to(tl.int64)
    code = tl.load(pending_rows + row).to(tl.int64)
    bank = tl.maximum(code, 0) // capacity64
    old_row = tl.maximum(code, 0) % capacity64
    valid_code = (code >= 0) & (code < 2 * capacity64)
    if PREPARED_LENGTHS:
        # Snapshot already matched the live pages and reordered lengths by request.
        count = tl.load(steps + row)
    else:
        old_page = tl.load(
            pages + bank * page_bank_stride + old_row, mask=valid_code, other=-1
        )
        count = tl.load(
            steps + tl.maximum(code, 0),
            mask=(page > 0) & (old_page == page) & valid_code,
            other=0,
        )
    count = tl.maximum(0, tl.minimum(T, count))
    width: tl.constexpr = (H + HV) * D + 2 * HV
    base = payload + bank * payload_bank_stride + old_row * T * width
    prev_k = tl.load(
        base + tok[:, None] * width + h * D + keys[None, :],
        mask=cols[:, None] < count,
        other=0,
    )
    ck = tl.load(
        K
        + row * k_strides[0]
        + tok[:, None] * k_strides[1]
        + h * k_strides[2]
        + keys[None, :] * k_strides[3],
        mask=is_new[:, None],
        other=0,
    )
    cq = tl.load(
        Q
        + row * q_strides[0]
        + tok[:, None] * q_strides[1]
        + h * q_strides[2]
        + keys[None, :] * q_strides[3],
        mask=is_query[:, None],
        other=0,
    )
    if 3 * T <= 16:
        basis = tl.where(cols[:, None] < T, prev_k, tl.where(is_new[:, None], ck, cq))
        factor = tl.where(is_query, scale, 1.0)
    else:
        basis = tl.where(cols[:, None] < T, prev_k, ck)
        factor = tl.full((16,), 1.0, tl.float32)
    if NORMALIZE:
        f = basis.to(tl.float32)
        factor *= tl.rsqrt(tl.sum(f * f, 1) + 1e-6)
    gram = tl.dot(basis, tl.trans(basis)) * factor[:, None] * factor[None, :]
    if 3 * T <= 16:
        query_gram = gram
    else:
        query_factor = tl.full((16,), 1.0, tl.float32) * scale
        if NORMALIZE:
            qf = cq.to(tl.float32)
            query_factor *= tl.rsqrt(tl.sum(qf * qf, 1) + 1e-6)
        query_gram = (
            tl.dot(cq, tl.trans(basis)) * query_factor[:, None] * factor[None, :]
        )
    # Rejected prefix rows act as identity updates (decay one, beta zero).
    old_gates = base + (H + HV) * D + hv
    old_a = tl.load(old_gates + tok * width, mask=cols < count, other=0).to(tl.float32)
    old_b = tl.load(old_gates + tok * width + HV, mask=cols < count, other=0).to(
        tl.float32
    )
    now_a = tl.load(
        A + row * a_strides[0] + tok * a_strides[1] + hv * a_strides[2],
        mask=is_new,
        other=0,
    ).to(tl.float32)
    now_b = tl.load(
        B + row * b_strides[0] + tok * b_strides[1] + hv * b_strides[2],
        mask=is_new,
        other=0,
    ).to(tl.float32)
    active = (cols < count) | is_new
    gate_input = tl.where(cols < T, old_a, now_a) + tl.load(
        dt_bias + hv * bias_stride
    ).to(tl.float32)
    logd = tl.where(
        active,
        -tl.exp(tl.load(A_log + hv * log_a_stride).to(tl.float32))
        * tl.where(gate_input > 20.0, gate_input, tl.log(1.0 + tl.exp(gate_input))),
        0.0,
    )
    beta = tl.where(active, tl.sigmoid(tl.where(cols < T, old_b, now_b)), 0.0)
    # Query i sees the accepted prefix and current updates through i.
    target = tl.where(is_query, cols - Q_START + T, cols)
    segment = tl.zeros((16, 16), tl.float32)
    prefix = tl.zeros((16,), tl.float32)
    for j in tl.static_range(2 * T):
        g = tl.sum(tl.where(cols == j, logd, 0.0), 0)
        segment += tl.where((target[:, None] >= j) & (cols[None, :] < j), g, 0.0)
        prefix += tl.where(target >= j, g, 0.0)
    decay = tl.exp(segment)
    base_decay = tl.exp(prefix)
    d_old = tl.exp(tl.sum(tl.where(cols < T, logd, 0.0), 0))
    after_old = _column16(tl.trans(decay), T - 1)
    eye = cols[:, None] == cols[None, :]
    # For each value channel, the 2T token updates satisfy
    # (I + M) u = beta * (v - prefix_decay * initial_state @ key).
    m = tl.where(
        (cols[:, None] < 2 * T) & (cols[:, None] > cols[None, :]),
        beta[:, None] * decay * gram,
        0.0,
    )
    select = tl.where(
        (cols[:, None] < T) & eye,
        after_old[:, None],
        tl.where(
            is_query[:, None] & (target[:, None] >= cols[None, :]),
            decay * query_gram,
            0.0,
        ),
    )
    # Back substitution over the old and current keys.
    coef = select
    for j in tl.static_range(2 * T - 1, 0, -1):
        col_j = _column16(coef, j)
        row_j = _column16(tl.trans(m), j)
        coef -= col_j[:, None] * row_j[None, :]
    coef *= beta[None, :]
    # Keep the first-order residuals of both FP32 operands in the BF16 products.
    coef_hi = coef.to(tl.bfloat16)
    coef_lo = (coef - coef_hi.to(tl.float32)).to(tl.bfloat16)

    # Two tiles fit in a short unrolled loop. For longer runs keep the page
    # address invariant and pipeline the next read with this tile's products.
    UNROLL: tl.constexpr = TILES <= 2
    for offset in (tl.static_range if UNROLL else tl.range)(TILES):
        tile = tl.program_id(0) * TILES
        if UNROLL:
            tile += offset
        values = tile * BV + tl.arange(0, BV)
        pool = (
            state_pool
            + tl.maximum(page, 0) * state_stride
            + (hv * D + values[:, None]) * D
            + keys[None, :]
        )
        if not UNROLL:
            values += offset * BV
            pool += offset * BV * D
        state = tl.load(pool, mask=page >= 0, other=0)
        products = tl.dot(state, tl.trans(basis)) * factor[None, :]
        if 3 * T <= 16:
            query_products = products
        else:
            query_products = tl.dot(state, tl.trans(cq)) * query_factor[None, :]
        prev_v = tl.load(
            base + tok[None, :] * width + (H + hv) * D + values[:, None],
            mask=cols[None, :] < count,
            other=0,
        )
        now_v = tl.load(
            V
            + row * v_strides[0]
            + tok[None, :] * v_strides[1]
            + hv * v_strides[2]
            + values[:, None] * v_strides[3],
            mask=is_new[None, :],
            other=0,
        )
        delta = (
            tl.where(cols[None, :] < T, prev_v, now_v).to(tl.float32)
            - products * base_decay[None, :]
        )
        # First T columns reconstruct the accepted state. Query columns give
        # the current outputs without rounding that state or rereading its page.
        delta_hi = delta.to(tl.bfloat16)
        delta_lo = (delta - delta_hi.to(tl.float32)).to(tl.bfloat16)
        residual = tl.dot(delta_hi, tl.trans(coef_lo)) + tl.dot(
            delta_lo, tl.trans(coef_hi)
        )
        terms = tl.dot(delta_hi, tl.trans(coef_hi)) + residual
        out = terms + query_products * base_decay[None, :]
        out_ptr = output + ((row * T + tok[None, :]) * HV + hv) * D + values[:, None]
        tl.store(out_ptr, out, mask=is_query[None, :])
        if count > 0:
            # Keep both halves of the FP32 update when multiplying with BF16 keys.
            update = tl.where(cols[None, :] < T, terms * factor[None, :], 0.0)
            hi = update.to(tl.bfloat16)
            lo = (update - hi.to(tl.float32)).to(tl.bfloat16)
            h_new = d_old * state.to(tl.float32) + tl.dot(hi, basis) + tl.dot(lo, basis)
            tl.store(pool, h_new.to(tl.bfloat16))


def launch_gdn_deferred_verify(
    q,
    k,
    v,
    *,
    a,
    b,
    A_log,
    dt_bias,
    initial_state,
    initial_state_indices,
    pending,
    sm_count: int,
    warmup: bool,
    scale,
    use_qk_l2norm,
):
    batch, tokens, heads, dim = q.shape
    vheads = v.shape[2]
    if (
        initial_state.stride()[1:] != (dim * dim, dim, 1)
        or initial_state.stride(0) < vheads * dim * dim
    ):
        raise ValueError("pending replay requires dense K-last state rows")
    out = q.new_empty((batch, tokens, vheads, dim))
    if not batch:
        return out
    bv = 16
    args = (
        q,
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        initial_state,
        initial_state_indices,
        pending.payload[:, pending.layer],
        pending.rows,
        pending.steps,
        pending.pages[:, pending.layer],
        out,
        dim**-0.5 if scale is None else scale,
        pending.pages.shape[2],
        pending.payload.stride(0),
        pending.pages.stride(0),
        q.stride(),
        k.stride(),
        v.stride(),
        a.stride(),
        b.stride(),
        initial_state.stride(0),
        initial_state_indices.stride(0),
        A_log.stride(0),
        dt_bias.stride(0),
        heads,
        vheads,
        dim,
        tokens,
        bv,
        pending.steps.shape[0] == 1,
        use_qk_l2norm,
    )
    # Split the V axis only while more CTAs help hide state reads. Each
    # extra CTA repeats the per-head triangular solve.
    head_tiles = dim // bv
    heads_per_grid = batch * vheads
    split_tiles = head_tiles // 4
    if heads_per_grid < 4 * sm_count or (
        tokens == 4 and heads_per_grid == 4 * sm_count
    ):
        tiles = split_tiles
    elif tokens == 4 and heads_per_grid <= 8 * sm_count:
        tiles = head_tiles // 2
    else:
        tiles = head_tiles
    # Two stages prefetch one state tile. Deeper pipelines spill registers.
    num_stages = 2
    if warmup:
        groups = (split_tiles, head_tiles)
        if tokens == 4:
            groups += (head_tiles // 2,)
        for group in groups:
            grid = (head_tiles // group, vheads, batch)
            compiled = gdn_deferred_verify_kernel.warmup(
                *args, group, grid=grid, num_warps=1, num_stages=num_stages
            )
            if compiled is not None:
                compiled._init_handles()
    grid = (head_tiles // tiles, vheads, batch)
    gdn_deferred_verify_kernel[grid](*args, tiles, num_warps=1, num_stages=num_stages)
    return out
