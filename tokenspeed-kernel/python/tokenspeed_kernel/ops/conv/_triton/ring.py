# SPDX-License-Identifier: MIT AND Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 LightSeek Foundation
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (c) 2024, Tri Dao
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

"""Verify convolution over a retained execution-slot ring."""

import torch
from tokenspeed_kernel._triton import tl, triton


# The input row, output row and ring row strides are compile-time values:
# they are fixed for a model, and folding them into the addresses lets each
# row's loads and stores vectorize. The ring's slot stride is a runtime value;
# QKV_RING_SLOT_ALIGN states the power of two that divides it, so the slot base
# keeps the alignment the row vectors need.
@triton.jit(
    do_not_specialize=[
        "query_stride",
        "read_stride",
        "live_stride",
        "slot_stride",
        "head_stride",
        "total_tokens",
        "pages",
        "slots",
        "qkv_ring_slot_stride",
        "conv_page_stride",
        "conv_channel_stride",
        "conv_tap_stride",
    ]
)
def retained_conv1d_update_kernel(
    qkv_raw,
    conv_w,
    conv_bias,
    qkv_ring,
    read_indices,
    live_indices,
    record_slots,
    qkv_ring_heads,
    conv_state,
    query_start_loc,
    query_stride,
    read_stride,
    live_stride,
    slot_stride,
    head_stride,
    total_tokens,
    pages,
    slots,
    qkv_ring_slot_stride,
    conv_page_stride,
    conv_channel_stride,
    conv_tap_stride,
    out,
    stride_raw_tok: tl.constexpr,
    stride_out_tok: tl.constexpr,
    stride_qkv_ring_row: tl.constexpr,
    QKV_RING_SLOT_ALIGN: tl.constexpr,
    T: tl.constexpr,
    BLOCK_T: tl.constexpr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    WIDTH: tl.constexpr,
    SEED: tl.constexpr,
    SILU: tl.constexpr,
):
    HISTORY: tl.constexpr = WIDTH - 1
    R: tl.constexpr = T + HISTORY
    T_TILES: tl.constexpr = (T + BLOCK_T - 1) // BLOCK_T
    # One program covers up to BLOCK_T tokens per (request, channel block) so metadata
    # loads once and tap reads issue before candidate stores; larger windows tile along
    # grid dim 0 (history and candidate ring rows are disjoint).
    if T_TILES == 1:
        i_n = tl.program_id(0).to(tl.int64)
        o_t = tl.arange(0, BLOCK_T)
    else:
        i_nt = tl.program_id(0).to(tl.int64)
        i_n = i_nt // T_TILES
        o_t = ((i_nt % T_TILES) * BLOCK_T).to(tl.int32) + tl.arange(0, BLOCK_T)
    i_c = tl.program_id(1).to(tl.int64)
    begin = tl.load(query_start_loc + i_n * query_stride).to(tl.int64)
    end = tl.load(query_start_loc + (i_n + 1) * query_stride).to(tl.int64)
    token_valid = (
        (begin >= 0) & (end <= total_tokens) & (end - begin <= T) & (o_t < end - begin)
    )
    o_c = i_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = token_valid[:, None] & (o_c < C)[None, :]
    b_read = tl.load(read_indices + i_n * read_stride).to(tl.int64)
    b_live = tl.load(live_indices + i_n * live_stride).to(tl.int64)
    slot = tl.load(record_slots + i_n * slot_stride).to(tl.int64)
    head = tl.load(qkv_ring_heads + i_n * head_stride).to(tl.int32)
    # A row takes part as in the retained prepare: its source and live pages
    # lie in the pool and its record slot is resident. Other rows are padding:
    # they read a zero history and keep the ring as it is.
    has_ring = (
        (b_read > 0)
        & (b_read < pages)
        & (b_live > 0)
        & (b_live < pages)
        & (slot >= 0)
        & (slot < slots)
    )
    if SEED:
        seed = head == 0
        head = tl.where(seed, HISTORY, head - 1)
        has_ring = (b_live > 0) & (b_live < pages) & (slot > 0) & (slot < slots - 1)
    # The slot's rows: one scalar base, so each row adds a scalar offset to
    # the channel vector and its loads and stores vectorize.
    slot_rows = (
        qkv_ring
        + slot * (qkv_ring_slot_stride // QKV_RING_SLOT_ALIGN) * QKV_RING_SLOT_ALIGN
    )
    rows = qkv_raw + begin * stride_raw_tok + o_c[None, :]
    acc = tl.zeros([BLOCK_T, BLOCK_C], dtype=tl.float32)
    for i_w in tl.static_range(WIDTH):
        i_window = o_t + i_w
        from_raw = (i_window >= HISTORY)[:, None]
        i_raw = i_window - HISTORY
        # Widen the ring row before scaling it by the row stride.
        i_past = head + i_raw
        i_past = tl.where(i_past < 0, i_past + R, i_past)
        b_state = tl.load(
            slot_rows
            + i_past.to(tl.int64)[:, None] * stride_qkv_ring_row
            + o_c[None, :],
            mask=mask_c & ~from_raw & has_ring & (~seed if SEED else True),
            other=0.0,
        ).to(tl.float32)
        if SEED:
            seed_value = tl.load(
                conv_state
                + b_read * conv_page_stride
                + o_c[None, :] * conv_channel_stride
                + i_window.to(tl.int64)[:, None] * conv_tap_stride,
                mask=mask_c
                & ~from_raw
                & has_ring
                & seed
                & (b_read > 0)
                & (b_read < pages),
                other=0.0,
            )
            b_state = tl.where(seed, seed_value.to(tl.float32), b_state)
        b_raw = tl.load(
            rows + i_raw.to(tl.int64)[:, None] * stride_raw_tok,
            mask=mask_c & from_raw,
            other=0.0,
        )
        if i_w == WIDTH - 1:
            # The last tap reads each row before convolution and SiLU.
            kept = b_raw
        b_w = tl.load(conv_w + o_c * WIDTH + i_w, mask=o_c < C, other=0.0).to(
            tl.float32
        )
        acc += tl.where(from_raw, b_raw.to(tl.float32), b_state) * b_w[None, :]
    if SEED:
        if seed & has_ring & (end > begin) & (tl.min(o_t, 0) == 0):
            for tap in tl.static_range(HISTORY):
                initial = tl.load(
                    conv_state
                    + b_read * conv_page_stride
                    + o_c * conv_channel_stride
                    + tap * conv_tap_stride,
                    mask=(o_c < C) & (b_read > 0) & (b_read < pages),
                    other=0.0,
                )
                tl.store(
                    slot_rows + tap * stride_qkv_ring_row + o_c,
                    initial,
                    mask=o_c < C,
                )
    # Candidate t is ring row (head + t) mod R. Stores follow every load.
    i_kept = head + o_t
    i_kept = tl.where(i_kept >= R, i_kept - R, i_kept)
    tl.store(
        slot_rows + i_kept.to(tl.int64)[:, None] * stride_qkv_ring_row + o_c[None, :],
        kept.to(qkv_ring.dtype.element_ty),
        mask=mask_c & has_ring,
    )
    if HAS_BIAS:
        acc += tl.load(conv_bias + o_c, mask=o_c < C, other=0.0).to(tl.float32)[None, :]
    if SILU:
        acc = acc * tl.sigmoid(acc)
    if SEED:
        # GDN verify uses one fixed-width output row per batch row, including padding.
        tl.store(
            out + (i_n * T + o_t.to(tl.int64))[:, None] * stride_out_tok + o_c[None, :],
            tl.where(token_valid[:, None], acc, 0.0).to(out.dtype.element_ty),
            mask=(o_t < T)[:, None] & (o_c < C)[None, :],
        )
    else:
        tl.store(
            out + (begin + o_t.to(tl.int64))[:, None] * stride_out_tok + o_c[None, :],
            acc.to(out.dtype.element_ty),
            mask=mask_c,
        )


def retained_conv1d_update(
    qkv_raw: torch.Tensor,
    conv_w: torch.Tensor,
    read_indices: torch.Tensor,
    *,
    live_indices: torch.Tensor,
    ring: torch.Tensor,
    ring_heads: torch.Tensor,
    record_slots: torch.Tensor,
    page_count: int,
    conv_state: torch.Tensor | None,
    activation: str | None,
    draft_token_num: int,
    query_start_loc: torch.Tensor,
    bias: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    block_c: int = 512,
    num_warps: int = 4,
) -> torch.Tensor:
    """Convolve the verify window and store raw candidates in its slot ring.

    With ``conv_state``, ring heads use zero for an unseeded slot and otherwise
    encode the next row plus one. The dense taps seed an unseeded ring.
    Output uses fixed-width verify windows and zeros the padded rows.
    Without it, the caller supplies the physical head of an initialized ring
    and the output follows the query boundaries.
    """
    T = draft_token_num
    C = qkv_raw.shape[-1]
    total = qkv_raw.shape[0]
    width = conv_w.shape[-1]
    history = width - 1
    if T <= 0:
        raise ValueError(f"draft_token_num={T} must be positive")
    N = read_indices.numel()
    if (
        query_start_loc.shape != (N + 1,)
        or query_start_loc.dtype not in (torch.int32, torch.int64)
        or query_start_loc.device != qkv_raw.device
    ):
        raise ValueError(
            "query_start_loc must be an integer [requests + 1] boundary vector"
        )
    if qkv_raw.shape != (total, C) or qkv_raw.stride(-1) != 1:
        raise ValueError(f"qkv_raw must have shape [{total}, {C}] and last stride 1")
    if qkv_raw.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"qkv_raw must have dtype FP16 or BF16, got {qkv_raw.dtype}")
    if conv_w.shape != (C, width) or width <= 0 or not conv_w.is_contiguous():
        raise ValueError(f"conv_w must be contiguous with shape [{C}, {width}]")
    if not conv_w.is_floating_point() or activation not in (None, "silu", "swish"):
        raise ValueError(
            "verify convolution requires floating weights and SiLU or no activation"
        )
    if ring.shape[1:] != (T + history, C) or ring.device != qkv_raw.device:
        raise ValueError(
            f"the pre-convolution ring must have shape [slots, {T + history}, {C}], got "
            f"{tuple(ring.shape)}"
        )
    if conv_state is not None:
        if total != N * T:
            raise ValueError("seeded verify convolution requires fixed-width windows")
        if (
            conv_state.shape != (page_count, C, history)
            or conv_state.dtype != ring.dtype
            or conv_state.device != qkv_raw.device
        ):
            raise ValueError(
                "the dense convolution state must match the ring geometry and dtype"
            )
    elif ring.dtype not in (qkv_raw.dtype, torch.bfloat16):
        raise ValueError(
            f"the pre-convolution ring must have dtype {qkv_raw.dtype} or "
            f"torch.bfloat16, got {ring.dtype}"
        )
    if read_indices.ndim != 1 or read_indices.numel() != N:
        raise ValueError(f"read_indices must have shape [{N}]")
    if any(
        x.shape != (N,) or x.dtype not in (torch.int32, torch.int64)
        for x in (read_indices, live_indices, record_slots, ring_heads)
    ):
        raise ValueError(
            "read_indices, live_indices, record_slots and ring heads must be "
            "integer [requests] vectors"
        )
    if (
        isinstance(page_count, bool)
        or not isinstance(page_count, int)
        or page_count < 1
    ):
        raise ValueError("page_count must be a positive page-pool size")
    if block_c <= 0 or block_c & (block_c - 1):
        raise ValueError(f"block_c={block_c} must be a positive power of two")
    if out is None:
        out = torch.empty_like(qkv_raw, memory_format=torch.contiguous_format)
    elif out.shape != (total, C) or out.stride(-1) != 1:
        raise ValueError(f"out must have shape [{total}, {C}] and last stride 1")
    elif out.dtype != qkv_raw.dtype:
        raise ValueError(f"out must have dtype {qkv_raw.dtype}, got {out.dtype}")
    if bias is not None and (
        bias.shape != (C,)
        or bias.stride(0) != 1
        or not bias.is_floating_point()
        or bias.device != qkv_raw.device
    ):
        raise ValueError(f"bias must be a unit-stride floating [{C}] vector")
    device = qkv_raw.device
    for operand in (conv_w, out, read_indices, live_indices, record_slots, ring_heads):
        if operand.device != device:
            raise ValueError("the verify convolution's operands must share one device")
    if N == 0:
        return out
    page_stride, channel_stride, tap_stride = (
        (0, 0, 0) if conv_state is None else conv_state.stride()
    )
    # 16-byte row vectors need the slot base 16-byte aligned.
    vector = 16 // ring.element_size()
    # Cap BLOCK_T so BLOCK_T * block_c stays well below Triton's per-program
    # element limit even for large T; decode windows (T <= 16) stay in one tile.
    max_block_t = min(16, max(1, (1 << 16) // block_c))
    block_t = triton.next_power_of_2(min(T, max_block_t))
    grid = (N * triton.cdiv(T, block_t), triton.cdiv(C, block_c))
    retained_conv1d_update_kernel[grid](
        qkv_raw=qkv_raw,
        conv_w=conv_w,
        conv_bias=bias,
        qkv_ring=ring,
        read_indices=read_indices,
        live_indices=live_indices,
        record_slots=record_slots,
        qkv_ring_heads=ring_heads,
        conv_state=conv_state,
        query_start_loc=query_start_loc,
        query_stride=query_start_loc.stride(0),
        read_stride=read_indices.stride(0),
        live_stride=live_indices.stride(0),
        slot_stride=record_slots.stride(0),
        head_stride=ring_heads.stride(0),
        total_tokens=total,
        pages=page_count,
        slots=ring.shape[0],
        qkv_ring_slot_stride=ring.stride(0),
        conv_page_stride=page_stride,
        conv_channel_stride=channel_stride,
        conv_tap_stride=tap_stride,
        out=out,
        stride_raw_tok=qkv_raw.stride(0),
        stride_out_tok=out.stride(0),
        stride_qkv_ring_row=ring.stride(1),
        QKV_RING_SLOT_ALIGN=vector if ring.stride(0) % vector == 0 else 1,
        T=T,
        BLOCK_T=block_t,
        C=C,
        BLOCK_C=block_c,
        HAS_BIAS=bias is not None,
        WIDTH=width,
        SEED=conv_state is not None,
        SILU=activation is not None,
        num_warps=num_warps,
    )
    return out
