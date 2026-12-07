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

"""gfx950 varlen prefill causal conv1d written to q, k and v rows.

``_causal_conv1d_fwd_rows_kernel`` leaves the values of ``_causal_conv1d_fwd_kernel``
followed by the q/k/v split. A program issues the loads of all its token rows,
and of the ``width - 1`` rows before them, ahead of any arithmetic or store.
"""

from tokenspeed_kernel_amd._triton import tl, triton


def _launch_metadata(grid, kernel, args):
    return {"name": kernel.name}


@triton.jit(launch_metadata=_launch_metadata)
def _causal_conv1d_fwd_rows_kernel(
    x_ptr,  # (dim, cu_seqlen), channel contiguous
    w_ptr,  # (dim, width)
    bias_ptr,
    conv_states_ptr,  # (num_cache_lines, dim, >= width - 1)
    cache_indices_ptr,
    has_initial_state_ptr,
    query_start_loc_ptr,
    batch_ptr,
    token_chunk_offset_ptr,
    q_ptr,  # (cu_seqlen, key_dim)
    k_ptr,  # (cu_seqlen, key_dim)
    v_ptr,  # (cu_seqlen, dim - 2 * key_dim)
    stride_x_token,
    stride_w_dim: tl.constexpr,
    stride_w_width: tl.constexpr,
    stride_state_seq: tl.constexpr,
    stride_state_dim: tl.constexpr,
    stride_state_tok: tl.constexpr,
    dim: tl.constexpr,
    key_dim: tl.constexpr,
    pad_slot_id: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    KERNEL_WIDTH: tl.constexpr,
    SILU_ACTIVATION: tl.constexpr,
    NP2_STATELEN: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    idx_seq = tl.load(batch_ptr + tl.program_id(0))
    if idx_seq == pad_slot_id:
        return
    state_row = tl.load(cache_indices_ptr + idx_seq).to(tl.int64)
    if state_row == pad_slot_id:
        return
    chunk = tl.load(token_chunk_offset_ptr + tl.program_id(0))
    seq_start = tl.load(query_start_loc_ptr + idx_seq).to(tl.int64)
    seqlen = (tl.load(query_start_loc_ptr + idx_seq + 1) - seq_start).to(tl.int32)
    load_init = tl.load(has_initial_state_ptr + idx_seq).to(tl.int1)
    state_len: tl.constexpr = KERNEL_WIDTH - 1
    block_start = tl.program_id(1) * BLOCK_N
    feats = block_start + tl.arange(0, BLOCK_N)
    x_rows = x_ptr + seq_start * stride_x_token + feats
    state_cols = (
        conv_states_ptr + state_row * stride_state_seq + feats * stride_state_dim
    )
    token0 = chunk * BLOCK_M

    # Row r holds token token0 + r - state_len; before the request the first
    # chunk reads the state window (zeros without an initial state).
    window = ()
    for r in tl.static_range(BLOCK_M + state_len):
        token = token0 + r - state_len
        row = tl.load(
            x_rows + token.to(tl.int64) * stride_x_token,
            mask=(token >= 0) & (token < seqlen),
            other=0.0,
        )
        if r < state_len:
            if chunk == 0:
                row = tl.load(
                    state_cols + (state_len + token) * stride_state_tok,
                    mask=load_init,
                    other=0.0,
                )
        window = window + (row,)
    taps = ()
    for j in tl.static_range(KERNEL_WIDTH):
        tap = tl.load(w_ptr + feats * stride_w_dim + j * stride_w_width)
        taps = taps + (tap.to(tl.float32),)
    if HAS_BIAS:
        bias = tl.load(bias_ptr + feats).to(tl.float32)
    else:
        bias = tl.zeros((BLOCK_N,), dtype=tl.float32)

    out_rows = ()
    for m in tl.static_range(BLOCK_M):
        acc = bias
        for j in tl.static_range(KERNEL_WIDTH):
            # The portable kernel forms each product in the input dtype; the
            # fp32 product is exact, so rounding it once leaves the same value.
            product = window[m + j].to(tl.float32) * taps[j]
            acc += product.to(x_ptr.dtype.element_ty, fp_downcast_rounding="rtne").to(
                tl.float32
            )
        if SILU_ACTIVATION:
            acc = acc / (1 + tl.exp(-acc))
        out_rows = out_rows + (acc.to(q_ptr.dtype.element_ty),)

    row0 = seq_start + token0
    if block_start < key_dim:
        for m in tl.static_range(BLOCK_M):
            tl.store(
                q_ptr + (row0 + m) * key_dim + feats,
                out_rows[m],
                mask=token0 + m < seqlen,
            )
    elif block_start < 2 * key_dim:
        for m in tl.static_range(BLOCK_M):
            tl.store(
                k_ptr + (row0 + m) * key_dim + (feats - key_dim),
                out_rows[m],
                mask=token0 + m < seqlen,
            )
    else:
        for m in tl.static_range(BLOCK_M):
            tl.store(
                v_ptr + (row0 + m) * (dim - 2 * key_dim) + (feats - 2 * key_dim),
                out_rows[m],
                mask=token0 + m < seqlen,
            )

    if chunk == 0:
        # The new window is the request's last state_len inputs, reaching back
        # into the old window when the request is shorter than it.
        cols = tl.arange(0, NP2_STATELEN)
        last = seqlen - state_len + cols
        live = cols < state_len
        from_x = tl.load(
            x_rows[None, :] + (last.to(tl.int64) * stride_x_token)[:, None],
            mask=(live & (last >= 0))[:, None],
            other=0.0,
        )
        from_state = tl.load(
            state_cols[None, :] + ((state_len + last) * stride_state_tok)[:, None],
            mask=(live & (last < 0) & load_init)[:, None],
            other=0.0,
        )
        # Every read of the old window precedes the first write of the new one.
        tl.debug_barrier()
        tl.store(
            state_cols[None, :] + (cols * stride_state_tok)[:, None],
            tl.where((last >= 0)[:, None], from_x, from_state),
            mask=live[:, None],
        )
