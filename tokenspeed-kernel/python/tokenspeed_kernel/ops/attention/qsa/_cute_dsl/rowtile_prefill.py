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

"""SM107 grouped sparse prefill over request-local, contiguous BF16 KV rows."""

import math

import torch

_ROWS = 10
_TILE = 128
_HEAD_DIM = 256
_KV_HEADS = 2
_QUERY_HEADS = 24
_MAX_BLOCKS = 512
_MAX_I32 = 2**31 - 1
# The service reserves the output separately. Bound all additional per-call
# temporaries (packed KV, unions, masks, group metadata and the work ticket).
_MAX_TEMPORARY_BYTES = 1 << 30


def _rowtile_geometry(extend_lens, host_seq_lens, topk, page_size, shared_limit):
    """Check host batch counts, CUDA grid/index bounds and the build CTA's shared memory."""
    if not (
        0 < len(extend_lens) == len(host_seq_lens) <= 65535
        and 0 < topk <= _MAX_BLOCKS
        and 0 < page_size <= _MAX_I32
        and page_size % 4 == 0
        and all(
            0 <= fresh <= length
            for fresh, length in zip(extend_lens, host_seq_lens, strict=True)
        )
    ):
        return None
    groups = sum((n + _ROWS - 1) // _ROWS for n in extend_lens)
    max_kv, total_kv = max(host_seq_lens), sum(host_seq_lens)
    words = (max_kv + 31) // 32 + 1
    # A query selects four tokens per completed block and at most three tail tokens.
    entries = min(_ROWS * (4 * topk + 3), 32 * words)
    capacity = (entries + _TILE - 1) // _TILE * _TILE
    mask_words = capacity // _TILE * _ROWS * 4
    # The build CTA shares 24 header words, two bitmaps and the current group's masks.
    shared_bytes = (24 + 2 * words + mask_words) * 4
    packed_kv_bytes = 2 * (total_kv + 1) * _KV_HEADS * _HEAD_DIM * 2
    union_bytes = groups * (capacity + mask_words + 4) * 4
    if (
        0 < groups <= _MAX_I32 // _ROWS
        and total_kv < _MAX_I32
        and max_kv < 1 << 30
        and shared_bytes <= shared_limit
        and packed_kv_bytes + union_bytes + 4 <= _MAX_TEMPORARY_BYTES
    ):
        return groups, capacity, total_kv, max_kv
    return None


def _rowtile_layout_supported(
    q, k, v, selected_blocks, positions, page_table, cu_q, seq_lens, out, *, rows, batch
):
    """Check the physical layouts and aliasing used by ten-row sparse prefill.

    The CUDA lengths may contain unused trailing request slots; only the first batch
    values are read. The other query/request dimensions describe exactly this call.
    """
    if out is None or cu_q is None or seq_lens is None or not q.is_cuda:
        return False
    from tokenspeed_kernel.thirdparty.cute_dsl.qsa_sparse import (
        _tensor_byte_ranges_overlap,
    )

    return (
        torch.cuda.get_device_capability(q.device) == (10, 7)
        and all(
            t.device == q.device
            for t in (out, k, v, selected_blocks, positions, page_table, cu_q, seq_lens)
        )
        and q.shape == (rows, _QUERY_HEADS, _HEAD_DIM)
        and k.ndim == 3
        and k.shape[1:] == (_KV_HEADS, _HEAD_DIM)
        and k.size(0) > 0
        and v.shape == k.shape
        and q.dtype == out.dtype == torch.bfloat16
        and out.shape == q.shape
        and k.dtype == v.dtype == torch.float8_e4m3fn
        and all(t.is_contiguous() and t.data_ptr() % 16 == 0 for t in (q, out, k, v))
        and selected_blocks.ndim == page_table.ndim == 2
        and selected_blocks.size(0) == rows
        and page_table.size(0) == batch
        and positions.shape == (rows,)
        and cu_q.shape == (batch + 1,)
        and seq_lens.ndim == 1
        and seq_lens.size(0) >= batch
        and positions.dtype in (torch.int32, torch.int64)
        and all(
            t.dtype == torch.int32
            for t in (selected_blocks, page_table, cu_q, seq_lens)
        )
        and all(t.is_contiguous() for t in (cu_q, seq_lens, positions))
        and all(
            t.stride(1) == 1 and t.stride(0) >= t.size(1)
            for t in (selected_blocks, page_table)
        )
        and not any(_tensor_byte_ranges_overlap(out, t) for t in (q, k, v))
    )


def cute_dsl_qsa_rowtile_prefill(
    q,
    k,
    v,
    selected_blocks,
    positions,
    page_table,
    cu_q,
    *,
    seq_lens,
    host_seq_lens,
    extend_lens,
    page_size,
    scale,
    out,
):
    """Attend to selected four-token blocks and each query's zero-to-three causal tail.

    Q and out are disjoint contiguous BF16 [queries,24,256]. K and V are contiguous
    E4M3FN [physical slots,2,256] at unit scale. Positions are inclusive int32/int64
    indices. The int32 block and page tables may have a padded row stride. A nonpositive
    page is absent. cu_q is the device prefix sum of the host extend_lens; seq_lens is
    the matching device int32 vector of complete host_seq_lens (cached plus new).
    The result aliases out. Unsupported layouts or per-call workspace return None.
    """

    batch = len(extend_lens)
    if not _rowtile_layout_supported(
        q,
        k,
        v,
        selected_blocks,
        positions,
        page_table,
        cu_q,
        seq_lens,
        out,
        rows=sum(extend_lens),
        batch=batch,
    ):
        return None
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("QSA softmax scale must be positive and finite")
    topk = selected_blocks.size(1)
    shared = torch.cuda.get_device_properties(q.device).shared_memory_per_block_optin
    geometry = _rowtile_geometry(extend_lens, host_seq_lens, topk, page_size, shared)
    if geometry is None:
        return None
    groups, capacity, total_kv, max_length = geometry
    if page_table.size(1) < (max_length + page_size - 1) // page_size:
        raise ValueError("QSA row-tile page table does not cover the longest request")

    from tokenspeed_kernel.thirdparty.cute_dsl._qsa_sparse.rowtile import attend
    from tokenspeed_kernel.thirdparty.cute_dsl._qsa_sparse.rowtile_prepare import (
        prepare,
    )

    with torch.cuda.device(q.device):
        slots = selected_blocks.new_empty((groups, capacity))
        masks = selected_blocks.new_empty((groups, capacity // _TILE, _ROWS, 4))
        meta = selected_blocks.new_empty((groups, 4))
        kv_shape = (total_kv + 1, _KV_HEADS, _HEAD_DIM)
        packed_k, packed_v = q.new_empty(kv_shape), q.new_empty(kv_shape)
        prepare(
            selected_blocks,
            positions,
            cu_q,
            seq_lens[:batch],
            page_table,
            k,
            v,
            slots,
            masks,
            meta,
            packed_k,
            packed_v,
            max_length,
            page_size,
        )
        return attend(
            q,
            packed_k,
            packed_v,
            slots,
            masks,
            meta,
            scale=scale,
            out=out,
        )
