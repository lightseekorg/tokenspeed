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

"""Native MXFP4 MSA index storage and scaled-MFMA scoring on gfx950."""

import torch
from tokenspeed_kernel_amd._triton import gl, gluon, triton


def _score_metadata(grid, kernel, args):
    return {
        "name": kernel.name,
        "bytes": grid[0] * args["max_blocks"] * 128 * args["stride_k_pos"],
    }


@gluon.jit
def _quantize_rows(x, FORMAT: gl.constexpr):
    rows: gl.constexpr = x.shape[0]
    dim: gl.constexpr = x.shape[1]
    magnitude = x.to(gl.int16, bitcast=True) & 0x7FFF
    bits = gl.max(magnitude.reshape((rows, dim // 32, 32)), 2).to(gl.int32) << 16
    exponent = ((bits + 0x200000) & 0x7F800000) >> 23
    if FORMAT == "e2m1":
        exponent = exponent - 2
    else:
        exponent = exponent - 8
    scales = gl.minimum(gl.maximum(exponent, 0), 254).to(gl.uint8)
    return gl.amd.cdna4.scaled_downcast(x, scales, FORMAT, axis=1), scales


def _store_metadata(grid, kernel, args):
    return {"name": kernel.name, "bytes": args["rows"] * (256 + 68)}


@gluon.jit(
    launch_metadata=_store_metadata,
    do_not_specialize=["rows", "stride_source", "stride_cache"],
)
def gluon_msa_mxfp4_store_gfx950(
    source, cache, slots, rows, stride_source, stride_cache
):
    layout: gl.constexpr = gl.BlockedLayout([1, 8], [4, 16], [4, 1], [1, 0])
    r = gl.program_id(0).to(gl.int64) * 16 + gl.arange(
        0, 16, layout=gl.SliceLayout(1, layout)
    )
    d = gl.arange(0, 128, layout=gl.SliceLayout(0, layout))
    x = gl.load(
        source + r[:, None] * stride_source + d[None, :],
        mask=(r < rows)[:, None],
        other=0,
    )
    packed, scales = _quantize_rows(x, "e2m1")
    pl: gl.constexpr = packed.type.layout
    sl: gl.constexpr = scales.type.layout
    pr = gl.program_id(0).to(gl.int64) * 16 + gl.arange(
        0, 16, layout=gl.SliceLayout(1, pl)
    )
    pd = gl.arange(0, 64, layout=gl.SliceLayout(0, pl))
    sr = gl.program_id(0).to(gl.int64) * 16 + gl.arange(
        0, 16, layout=gl.SliceLayout(1, sl)
    )
    sd = gl.arange(0, 4, layout=gl.SliceLayout(0, sl))
    pslot = gl.load(slots + pr, mask=pr < rows, other=0).to(gl.int64)
    sslot = gl.load(slots + sr, mask=sr < rows, other=0).to(gl.int64)
    gl.store(
        cache + pslot[:, None] * stride_cache + pd[None, :],
        packed,
        mask=(pr < rows)[:, None],
    )
    gl.store(
        cache + sslot[:, None] * stride_cache + 64 + sd[None, :],
        scales,
        mask=(sr < rows)[:, None],
    )


@gluon.jit(
    launch_metadata=_score_metadata,
    do_not_specialize=[
        "decode_query_len",
        "max_blocks",
        "stride_s_n",
        "stride_s_h",
        "stride_bt_b",
    ],
)
def gluon_msa_mxfp4_decode_scores_gfx950(
    index_q,
    index_k_cache,
    scores,
    block_table,
    seq_lens,
    scale,
    decode_query_len,
    max_blocks,
    stride_q_n,
    stride_q_h,
    stride_k_page,
    stride_k_pos,
    stride_s_n,
    stride_s_h,
    stride_bt_b,
    HEADS: gl.constexpr,
    DIM: gl.constexpr,
    QPAD: gl.constexpr,
    PACKED_Q: gl.constexpr,
    CHUNKS: gl.constexpr,
    INIT_BLOCKS: gl.constexpr,
    LOCAL_BLOCKS: gl.constexpr,
):
    request = gl.program_id(0).to(gl.int64)
    chunk = gl.program_id(1).to(gl.int64)
    seq_len = gl.load(seq_lens + request).to(gl.int64)
    visible_blocks = gl.minimum(gl.cdiv(gl.maximum(seq_len, 0), 128), max_blocks)
    per_chunk = gl.cdiv(visible_blocks, CHUNKS)
    first = chunk * per_chunk
    last = gl.minimum(first + per_chunk, visible_blocks)
    if first >= last:
        return
    mma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4, instr_shape=[16, 16, 128], transposed=True, warps_per_cta=[4, 1]
    )
    operand_a: gl.constexpr = gl.DotOperandLayout(0, mma, 16)
    operand_b: gl.constexpr = gl.DotOperandLayout(1, mma, 16)
    qlayout: gl.constexpr = gl.BlockedLayout([1, 8], [4, 16], [4, 1], [1, 0])
    qcol = gl.arange(0, PACKED_Q, layout=gl.SliceLayout(1, qlayout))
    dim = gl.arange(0, DIM, layout=gl.SliceLayout(0, qlayout))
    qhead, qoffset = qcol // QPAD, qcol % QPAD
    query = gl.load(
        index_q
        + (request * decode_query_len + qoffset)[:, None] * stride_q_n
        + qhead[:, None] * stride_q_h
        + dim[None, :],
        mask=((qhead < HEADS) & (qoffset < decode_query_len))[:, None],
        other=0.0,
    )
    query, query_scale = _quantize_rows(query, "e4m3")
    query = gl.convert_layout(query.T, operand_b)
    qs_layout: gl.constexpr = gl.amd.cdna4.get_mfma_scale_layout(
        operand_b, [PACKED_Q, DIM // 32]
    )
    query_scale = gl.convert_layout(query_scale, qs_layout)
    ks_layout: gl.constexpr = gl.amd.cdna4.get_mfma_scale_layout(
        operand_a, [128, DIM // 32]
    )
    kr = gl.arange(0, 128, layout=gl.SliceLayout(1, operand_a)).to(gl.int64)
    kp = gl.arange(0, DIM // 2, layout=gl.SliceLayout(0, operand_a))
    sr = gl.arange(0, 128, layout=gl.SliceLayout(1, ks_layout)).to(gl.int64)
    sc = gl.arange(0, DIM // 32, layout=gl.SliceLayout(0, ks_layout))
    # Runtime lengths determine work within a fixed graph-compatible grid.
    out_cols = gl.arange(0, PACKED_Q, layout=gl.SliceLayout(0, mma))
    out_heads, out_queries = out_cols // QPAD, out_cols % QPAD
    live = (out_heads < HEADS) & (out_queries < decode_query_len)
    visible = gl.maximum(seq_len - decode_query_len + out_queries + 1, 0)
    row_blocks = gl.cdiv(visible, 128)
    key_rows = gl.arange(0, 128, layout=gl.SliceLayout(1, mma))
    table = block_table + request * stride_bt_b
    for block in range(first, last):
        page = gl.load(table + block).to(gl.int64)
        base = index_k_cache + page * stride_k_page
        key = gl.load(base + kr[:, None] * stride_k_pos + kp[None, :])
        key_scale = gl.load(base + sr[:, None] * stride_k_pos + DIM // 2 + sc[None, :])
        dots = (
            gl.amd.cdna4.mfma_scaled(
                key,
                key_scale,
                "e2m1",
                query,
                query_scale,
                "e4m3",
                gl.zeros((128, PACKED_Q), gl.float32, mma),
            )
            * scale
        )
        dots = gl.where(
            (block * 128 + key_rows[:, None] < visible[None, :]) & live[None, :],
            dots,
            -float("inf"),
        )
        block_scores = gl.max(dots, axis=0)
        # Forced blocks must still be visible to each speculative query.
        forced = (block < row_blocks) & (
            (block < INIT_BLOCKS) | (block >= gl.maximum(0, row_blocks - LOCAL_BLOCKS))
        )
        block_scores = gl.where(forced, float("inf"), block_scores)
        gl.store(
            scores
            + (request * decode_query_len + out_queries) * stride_s_n
            + out_heads * stride_s_h
            + block,
            block_scores,
            mask=live,
        )


def launch_gluon_msa_mxfp4_store_gfx950(source, cache, slots):
    """Quantize BF16 key rows into caller-owned paged cache slots."""
    if (
        source.ndim != 2
        or source.shape[1] != 128
        or source.dtype != torch.bfloat16
        or source.stride(-1) != 1
    ):
        raise ValueError("MXFP4 storage requires channel-dense BF16 [tokens,128] keys")
    if (
        cache.ndim != 2
        or cache.shape[1] != 68
        or cache.dtype != torch.uint8
        or cache.stride(-1) != 1
    ):
        raise ValueError("MXFP4 cache must be uint8 [slots,68] with dense bytes")
    if (
        slots.ndim != 1
        or slots.numel() != source.shape[0]
        or not slots.is_contiguous()
        or slots.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("Slot mapping must be a contiguous integer vector over tokens")
    if source.device != cache.device or slots.device != source.device:
        raise ValueError("Keys, cache and slots must share a device")
    if source.shape[0]:
        gluon_msa_mxfp4_store_gfx950[(triton.cdiv(source.shape[0], 16),)](
            source,
            cache,
            slots,
            source.shape[0],
            source.stride(0),
            cache.stride(0),
            num_warps=4,
        )


def launch_gluon_msa_mxfp4_decode_scores_gfx950(
    index_q,
    index_k_cache,
    scores,
    block_table,
    seq_lens,
    *,
    decode_query_len,
    scale,
    init_blocks,
    local_blocks,
    chunks
):
    """Score E2M1/E8M0 key rows with per-32 MXFP8 queries; allocate no storage."""
    if (
        index_q.ndim != 3
        or index_q.dtype != torch.bfloat16
        or index_q.shape[-1] != 128
        or index_q.stride(-1) != 1
    ):
        raise ValueError("Queries must have dense BF16 128-channel heads")
    if decode_query_len <= 0 or chunks <= 0 or init_blocks < 0 or local_blocks < 0:
        raise ValueError("Invalid query width, partition or forced block counts")
    if (
        seq_lens.ndim != 1
        or not seq_lens.is_contiguous()
        or seq_lens.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("Sequence lengths must be a contiguous integer vector")
    if (
        block_table.ndim != 2
        or block_table.shape[0] != seq_lens.numel()
        or block_table.shape[1] <= 0
        or block_table.stride(-1) != 1
        or block_table.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("Page table must have one dense integer row per request")
    if index_q.shape[0] != seq_lens.numel() * decode_query_len or index_q.shape[1] <= 0:
        raise ValueError("Queries must match requests times query width")
    if (
        index_k_cache.ndim != 3
        or index_k_cache.dtype != torch.uint8
        or index_k_cache.shape[1:] != (128, 68)
        or index_k_cache.stride(-1) != 1
    ):
        raise ValueError(
            "MXFP4 cache must contain channel-dense uint8 [pages,128,68] rows"
        )
    if (
        scores.shape != (*index_q.shape[:2], block_table.shape[1])
        or scores.dtype != torch.float32
        or scores.stride(-1) != 1
    ):
        raise ValueError(
            "Scores must be FP32 and match query rows, heads and table width"
        )
    if any(
        t.device != index_q.device
        for t in (index_k_cache, scores, block_table, seq_lens)
    ):
        raise ValueError("Scoring tensors must share a device")
    if seq_lens.numel():
        qpad = triton.next_power_of_2(decode_query_len)
        heads = index_q.shape[1]
        gluon_msa_mxfp4_decode_scores_gfx950[(seq_lens.numel(), chunks)](
            index_q,
            index_k_cache,
            scores,
            block_table,
            seq_lens,
            scale,
            decode_query_len,
            block_table.shape[1],
            index_q.stride(0),
            index_q.stride(1),
            index_k_cache.stride(0),
            index_k_cache.stride(1),
            scores.stride(0),
            scores.stride(1),
            block_table.stride(0),
            HEADS=heads,
            DIM=128,
            QPAD=qpad,
            PACKED_Q=max(16, triton.next_power_of_2(heads * qpad)),
            CHUNKS=chunks,
            INIT_BLOCKS=init_blocks,
            LOCAL_BLOCKS=local_blocks,
            num_warps=4,
        )
