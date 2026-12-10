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

"""Key-split stage 1 of the folded MHA decode on GFX1250: the Triton
``_fwd_folded_kernel_stage1``'s partials for the K3.1 DSpark drafter's
sliding-window groups (six 64-dim query heads per KV head, no sinks), with
each tile's keys gathered by TDM ahead of the compute."""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._triton import compile_ahead, gl, gluon

# Tiles whose K and V gathers are in flight while one is scored.
_KV_RING = 4

_WARP_SIZE = gl.constexpr(32)


@gluon.constexpr_function
def _gather_rows_layout(block_n, num_warps, warp_size):
    # TDM gathers take lane-uniform row indices; each warp gathers its own rows.
    rows_per_warp = block_n // num_warps
    return gl.DistributedLinearLayout(
        reg_bases=[[1 << i] for i in range(rows_per_warp.bit_length() - 1)],
        lane_bases=[[0]] * (warp_size.bit_length() - 1),
        warp_bases=[[rows_per_warp << i] for i in range(num_warps.bit_length() - 1)],
        block_bases=[],
        shape=[block_n],
    )


@gluon.constexpr_function
def _gather_load_layout(block_n, num_warps, warp_size):
    # One key a lane: warp w computes the rows it gathers.
    rows_per_warp = block_n // num_warps
    lane_bits = rows_per_warp.bit_length() - 1
    return gl.DistributedLinearLayout(
        reg_bases=[],
        lane_bases=[[1 << i] for i in range(lane_bits)]
        + [[0]] * (warp_size.bit_length() - 1 - lane_bits),
        warp_bases=[[rows_per_warp << i] for i in range(num_warps.bit_length() - 1)],
        block_bases=[],
        shape=[block_n],
    )


@gluon.jit
def _tile_rows(
    page_table,
    table_row,
    kv_lo,
    first_key,
    split_end,
    offsets,
    stride_p,
    stride_t,
    head_offset,
    empty_row,
    PAGE_SIZE: gl.constexpr,
    HEAD_DIM: gl.constexpr,
):
    """A tile's K (or V) rows in the 64-element view, out-of-range keys mapped
    to ``empty_row`` (TDM zero-fills it)."""
    keys = first_key + offsets
    valid = keys < split_end
    tokens = kv_lo + keys
    pages = gl.load(page_table + table_row + tokens // PAGE_SIZE, mask=valid, other=0)
    rows = (
        pages.to(gl.int64) * stride_p
        + (tokens % PAGE_SIZE).to(gl.int64) * stride_t
        + head_offset
    ) // HEAD_DIM
    return gl.where(valid, rows, empty_row).to(gl.int32)


@gluon.jit(do_not_specialize=("kv_splits",))
def gluon_mha_folded_stage1_gfx1250(
    q,
    k_buffer,
    v_buffer,
    sm_scale_log2,
    page_table,
    cache_seqlens,
    att_out,
    att_lse,
    kv_splits,
    stride_qbs,
    stride_qh,
    stride_kbs,
    stride_kh,
    stride_vbs,
    stride_vh,
    stride_kp,
    stride_vp,
    stride_mid_ob,
    stride_mid_oh,
    stride_mid_os,
    stride_lse_b,
    stride_lse_h,
    page_table_stride_b,
    k_rows,
    v_rows,
    PAGE_SIZE: gl.constexpr,
    MAX_SEQLEN_Q: gl.constexpr,
    WINDOW_LEFT: gl.constexpr,
    kv_group_num: gl.constexpr,
    ROW_BLOCKS: gl.constexpr,
    BLOCK_M: gl.constexpr,
    HEAD_DIM: gl.constexpr,
    BLOCK_N: gl.constexpr,
    KV_RING: gl.constexpr,
):
    NUM_WARPS: gl.constexpr = gl.num_warps()
    qk_layout: gl.constexpr = gl.amd.AMDWMMALayout(
        version=3,
        transposed=True,
        warp_bases=[[1, 0], [2, 0]],
        reg_bases=[],
        instr_shape=[16, 16, 32],
    )
    q_dot_layout: gl.constexpr = gl.DotOperandLayout(0, qk_layout, 8)
    k_dot_layout: gl.constexpr = gl.DotOperandLayout(1, qk_layout, 8)
    row_layout: gl.constexpr = gl.SliceLayout(1, qk_layout)
    col_layout: gl.constexpr = gl.SliceLayout(0, qk_layout)
    q_load_layout: gl.constexpr = gl.BlockedLayout(
        [1, 8], [4, 8], [NUM_WARPS, 1], [1, 0]
    )
    kv_shared_layout: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[HEAD_DIM, 8]], [BLOCK_N, HEAD_DIM], [1, 0]
    )
    gather_layout: gl.constexpr = _gather_rows_layout(BLOCK_N, NUM_WARPS, _WARP_SIZE)
    load_layout: gl.constexpr = _gather_load_layout(BLOCK_N, NUM_WARPS, _WARP_SIZE)

    cur_batch = gl.program_id(0)
    cur_kv_head = gl.program_id(1) // ROW_BLOCKS
    row_block = gl.program_id(1) % ROW_BLOCKS
    split_kv_id = gl.program_id(2)

    seq_len = gl.load(cache_seqlens + cur_batch)
    first_end = gl.maximum(seq_len - (MAX_SEQLEN_Q - 1), 0)
    kv_lo = gl.maximum(first_end - (WINDOW_LEFT + 1), 0)
    visible_len = seq_len - kv_lo
    kv_len_per_split = gl.cdiv(gl.cdiv(visible_len, kv_splits), BLOCK_N) * BLOCK_N
    split_start = kv_len_per_split * split_kv_id
    split_end = gl.minimum(split_start + kv_len_per_split, visible_len)
    num_tiles = gl.maximum(gl.cdiv(split_end - split_start, BLOCK_N), 0)

    table_row = cur_batch.to(gl.int64) * page_table_stride_b
    k_head = cur_kv_head.to(gl.int64) * stride_kh
    v_head = cur_kv_head.to(gl.int64) * stride_vh
    offsets = gl.arange(0, BLOCK_N, layout=load_layout)

    k_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=k_buffer,
        shape=[k_rows, HEAD_DIM],
        strides=[HEAD_DIM, 1],
        block_shape=[BLOCK_N, HEAD_DIM],
        layout=kv_shared_layout,
    )
    v_desc = gl.amd.cdna5.tdm.make_tensor_descriptor(
        base=v_buffer,
        shape=[v_rows, HEAD_DIM],
        strides=[HEAD_DIM, 1],
        block_shape=[BLOCK_N, HEAD_DIM],
        layout=kv_shared_layout,
    )
    k_ring = gl.allocate_shared_memory(
        k_buffer.dtype.element_ty, [KV_RING, BLOCK_N, HEAD_DIM], kv_shared_layout
    )
    v_ring = gl.allocate_shared_memory(
        v_buffer.dtype.element_ty, [KV_RING, BLOCK_N, HEAD_DIM], kv_shared_layout
    )

    # Rows (query position, head of the KV group) of this block; per row its
    # visible key range [row_start, row_end) in absolute token positions.
    rows_q = row_block * BLOCK_M + gl.arange(
        0, BLOCK_M, layout=gl.SliceLayout(1, q_load_layout)
    )
    dims = gl.arange(0, HEAD_DIM, layout=gl.SliceLayout(0, q_load_layout))
    row_ok_q = rows_q < MAX_SEQLEN_Q * kv_group_num
    token_q = cur_batch.to(gl.int64) * MAX_SEQLEN_Q + rows_q // kv_group_num
    head_q = cur_kv_head * kv_group_num + rows_q % kv_group_num
    q_val = gl.load(
        q
        + token_q[:, None] * stride_qbs
        + head_q[:, None].to(gl.int64) * stride_qh
        + dims[None, :],
        mask=row_ok_q[:, None],
        other=0.0,
    )
    q_dot = gl.convert_layout(q_val, q_dot_layout)

    rows = row_block * BLOCK_M + gl.arange(0, BLOCK_M, layout=row_layout)
    row_ok = rows < MAX_SEQLEN_Q * kv_group_num
    q_pos = rows // kv_group_num
    row_end = gl.maximum(seq_len - (MAX_SEQLEN_Q - 1 - q_pos), 0)
    row_start = gl.maximum(row_end - (WINDOW_LEFT + 1), 0)

    e_max = gl.full([BLOCK_M], -float("inf"), gl.float32, layout=row_layout)
    e_sum = gl.zeros([BLOCK_M], gl.float32, layout=row_layout)
    acc = gl.zeros([BLOCK_M, HEAD_DIM], gl.float32, layout=qk_layout)

    if num_tiles > 0:
        # Prologue: the first KV_RING - 1 tiles' gathers, then the next tile's rows.
        for ahead in gl.static_range(KV_RING - 1):
            kr = _tile_rows(
                page_table,
                table_row,
                kv_lo,
                split_start + ahead * BLOCK_N,
                split_end,
                offsets,
                stride_kp,
                stride_kbs,
                k_head,
                k_rows,
                PAGE_SIZE,
                HEAD_DIM,
            )
            vr = _tile_rows(
                page_table,
                table_row,
                kv_lo,
                split_start + ahead * BLOCK_N,
                split_end,
                offsets,
                stride_vp,
                stride_vbs,
                v_head,
                v_rows,
                PAGE_SIZE,
                HEAD_DIM,
            )
            gl.amd.cdna5.tdm.async_gather(
                k_desc, gl.convert_layout(kr, gather_layout), k_ring.index(ahead)
            )
            gl.amd.cdna5.tdm.async_gather(
                v_desc, gl.convert_layout(vr, gather_layout), v_ring.index(ahead)
            )
        next_k = _tile_rows(
            page_table,
            table_row,
            kv_lo,
            split_start + (KV_RING - 1) * BLOCK_N,
            split_end,
            offsets,
            stride_kp,
            stride_kbs,
            k_head,
            k_rows,
            PAGE_SIZE,
            HEAD_DIM,
        )
        next_v = _tile_rows(
            page_table,
            table_row,
            kv_lo,
            split_start + (KV_RING - 1) * BLOCK_N,
            split_end,
            offsets,
            stride_vp,
            stride_vbs,
            v_head,
            v_rows,
            PAGE_SIZE,
            HEAD_DIM,
        )
        for tile in range(num_tiles):
            later = (tile + KV_RING - 1) % KV_RING
            gl.amd.cdna5.tdm.async_gather(
                k_desc, gl.convert_layout(next_k, gather_layout), k_ring.index(later)
            )
            gl.amd.cdna5.tdm.async_gather(
                v_desc, gl.convert_layout(next_v, gather_layout), v_ring.index(later)
            )
            first_next = split_start + (tile + KV_RING) * BLOCK_N
            next_k = _tile_rows(
                page_table,
                table_row,
                kv_lo,
                first_next,
                split_end,
                offsets,
                stride_kp,
                stride_kbs,
                k_head,
                k_rows,
                PAGE_SIZE,
                HEAD_DIM,
            )
            next_v = _tile_rows(
                page_table,
                table_row,
                kv_lo,
                first_next,
                split_end,
                offsets,
                stride_vp,
                stride_vbs,
                v_head,
                v_rows,
                PAGE_SIZE,
                HEAD_DIM,
            )
            gl.amd.cdna5.tdm.async_wait(2 * (KV_RING - 1))
            slot = tile % KV_RING
            k_tile = k_ring.index(slot).permute([1, 0]).load(k_dot_layout)
            v_tile = v_ring.index(slot).load(k_dot_layout)
            qk = gl.amd.cdna5.wmma(
                q_dot,
                k_tile,
                gl.zeros([BLOCK_M, BLOCK_N], gl.float32, layout=qk_layout),
            )
            qk = qk * sm_scale_log2
            keys = (
                split_start + tile * BLOCK_N + gl.arange(0, BLOCK_N, layout=col_layout)
            )
            tokens = kv_lo + keys
            visible = (
                row_ok[:, None]
                & (keys < split_end)[None, :]
                & (tokens[None, :] >= row_start[:, None])
                & (tokens[None, :] < row_end[:, None])
            )
            qk = gl.where(visible, qk, -float("inf"))
            n_e_max = gl.maximum(gl.max(qk, axis=1), e_max)
            safe_max = gl.where(n_e_max == -float("inf"), 0.0, n_e_max)
            re_scale = gl.exp2(e_max - safe_max)
            p = gl.exp2(qk - safe_max[:, None])
            p_dot = gl.convert_layout(p.to(gl.bfloat16), q_dot_layout)
            # The rescaled accumulator enters the value product as its C
            # operand, as Triton folds it, which keeps the partials' bits.
            acc = gl.amd.cdna5.wmma(p_dot, v_tile, acc * re_scale[:, None])
            e_sum = e_sum * re_scale + gl.sum(p, axis=1)
            e_max = n_e_max
        gl.amd.cdna5.tdm.async_wait(0)

    has_keys = e_sum > 0.0
    out_rows = row_block * BLOCK_M + gl.arange(0, BLOCK_M, layout=row_layout)
    out_ok = out_rows < MAX_SEQLEN_Q * kv_group_num
    out_token = cur_batch.to(gl.int64) * MAX_SEQLEN_Q + out_rows // kv_group_num
    out_head = cur_kv_head * kv_group_num + out_rows % kv_group_num
    out_dims = gl.arange(0, HEAD_DIM, layout=col_layout)
    partial = gl.where(
        has_keys[:, None], acc / gl.where(has_keys, e_sum, 1.0)[:, None], 0.0
    )
    gl.store(
        att_out
        + out_token[:, None] * stride_mid_ob
        + out_head[:, None].to(gl.int64) * stride_mid_oh
        + split_kv_id * stride_mid_os
        + out_dims[None, :],
        partial,
        mask=out_ok[:, None],
    )
    gl.store(
        att_lse
        + out_token * stride_lse_b
        + out_head.to(gl.int64) * stride_lse_h
        + split_kv_id,
        gl.where(
            has_keys, e_max + gl.log2(gl.where(has_keys, e_sum, 1.0)), -float("inf")
        ),
        mask=out_ok,
    )


def _view_rows(buf: torch.Tensor) -> int:
    """Rows of ``buf``'s span as 64-element rows from its first element; that
    index is the empty row the gathers map masked keys to (TDM zero-fills)."""
    pages, page, heads, dim = buf.shape
    last = (pages - 1) * buf.stride(0) + (page - 1) * buf.stride(1)
    return (last + (heads - 1) * buf.stride(2)) // dim + 1


def gluon_mha_folded_stage1_supported_gfx1250(
    q: torch.Tensor,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    *,
    block_m: int,
    window_left: int,
    window_sink: int,
    logit_cap: float,
) -> bool:
    """Whether :func:`launch_gluon_mha_folded_stage1_gfx1250` takes this
    stage 1: BF16 64-dim heads over ``[pages, page, kv_heads, 64]`` caches
    whose strides are whole 64-element rows, a sliding window without sinks
    or a logit cap, a row block of at most 64 folded rows. Host values
    only."""
    if k_buffer.dim() != 4 or v_buffer.dim() != 4 or q.dim() != 3:
        return False
    caches_ok = all(
        b.dtype == torch.bfloat16
        and b.shape[-1] == 64
        and b.stride(3) == 1
        and all(s % 64 == 0 for s in b.stride()[:3])
        and _view_rows(b) < 1 << 31
        for b in (k_buffer, v_buffer)
    )
    return (
        caches_ok
        and q.dtype == torch.bfloat16
        and q.shape[-1] == 64
        and q.stride(-1) == 1
        and window_left >= 0
        and window_sink == 0
        and logit_cap == 0
        and block_m in (16, 32, 64)
    )


def launch_gluon_mha_folded_stage1_gfx1250(
    q: torch.Tensor,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    att_out: torch.Tensor,
    att_lse: torch.Tensor,
    kv_splits: int,
    *,
    sm_scale_log2: float,
    max_seqlen_q: int,
    page_size: int,
    window_left: int,
    kv_group_num: int,
    row_blocks: int,
    block_m: int,
    compile_only: bool = False,
) -> None:
    """Write the folded decode's ``att_out`` / ``att_lse`` partials as
    ``_fwd_folded_kernel_stage1`` with ``SINK_FREE`` and 64-key tiles does,
    bit for bit; :func:`gluon_mha_folded_stage1_supported_gfx1250` must
    hold. ``compile_only`` compiles this launch's kernel without running
    it."""
    bs = cache_seqlens.shape[0]
    kv_heads = k_buffer.shape[2]
    args = (
        q,
        k_buffer,
        v_buffer,
        float(sm_scale_log2),
        page_table,
        cache_seqlens,
        att_out,
        att_lse,
        kv_splits,
        q.stride(0),
        q.stride(1),
        k_buffer.stride(1),
        k_buffer.stride(2),
        v_buffer.stride(1),
        v_buffer.stride(2),
        k_buffer.stride(0),
        v_buffer.stride(0),
        att_out.stride(0),
        att_out.stride(1),
        att_out.stride(2),
        att_lse.stride(0),
        att_lse.stride(1),
        page_table.stride(0),
        _view_rows(k_buffer),
        _view_rows(v_buffer),
    )
    options = dict(
        PAGE_SIZE=page_size,
        MAX_SEQLEN_Q=max_seqlen_q,
        WINDOW_LEFT=window_left,
        kv_group_num=kv_group_num,
        ROW_BLOCKS=row_blocks,
        BLOCK_M=block_m,
        HEAD_DIM=64,
        BLOCK_N=64,
        KV_RING=_KV_RING,
        num_warps=4,
    )
    if compile_only:
        compile_ahead(gluon_mha_folded_stage1_gfx1250, *args, **options)
    else:
        gluon_mha_folded_stage1_gfx1250[(bs, kv_heads * row_blocks, kv_splits)](
            *args, **options
        )


__all__ = [
    "gluon_mha_folded_stage1_supported_gfx1250",
    "launch_gluon_mha_folded_stage1_gfx1250",
]
