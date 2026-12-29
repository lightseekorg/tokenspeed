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

"""Packed index-cache preparation and native sparse scoring for DeepGEMM."""

from __future__ import annotations

from functools import lru_cache

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.attention.dsv41._metadata import IndexGeometry, IndexMetadata
from tokenspeed_kernel.platform import pdl_enabled
from tokenspeed_kernel.thirdparty.cuda._deep_gemm_workspace import (
    DeepGemmStreamWorkspace,
)
from tokenspeed_kernel.thirdparty.deep_select import deep_select_alignment
from tokenspeed_kernel.warmup import kernel_launcher, register_triton_warmup

_sparse_workspace = DeepGemmStreamWorkspace("paged sparse MQA")


def _cache_row_bytes(cache_2d: torch.Tensor, page_size: int) -> int:
    if cache_2d.ndim != 2 or cache_2d.dtype != torch.uint8:
        raise ValueError(
            "index_k_cache must be a 2-D uint8 page matrix, got "
            f"{tuple(cache_2d.shape)} {cache_2d.dtype}"
        )
    if page_size <= 0 or cache_2d.shape[1] % page_size != 0:
        raise ValueError(
            "index-K cache row size must be divisible by page_size, got "
            f"shape={tuple(cache_2d.shape)}, page_size={page_size}"
        )
    return cache_2d.shape[1] // page_size


def _mxfp4_cache_view(cache_2d: torch.Tensor, page_size: int) -> torch.Tensor:
    row_bytes = _cache_row_bytes(cache_2d, page_size)
    return torch.as_strided(
        cache_2d,
        (cache_2d.shape[0], page_size, 1, row_bytes),
        (cache_2d.stride(0), row_bytes, row_bytes, 1),
    )


@triton.jit(
    do_not_specialize=["X0", "L0", "T0", "T1", "TC", "NP", "CAP", "STRIDE"],
)
def _clean_logits_block_max(
    X,
    L,
    T,
    O,
    S,
    E,
    X0,
    L0,
    T0,
    T1,
    TC,
    NP,
    CAP,
    STRIDE,
    PAGE: tl.constexpr,
    PAGED: tl.constexpr,
    BLOCKS: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    end = tl.minimum(tl.maximum(tl.load(L + row * L0), 0), CAP)
    block = tile * BLOCKS + tl.arange(0, BLOCKS)
    position = block[:, None] * 8 + tl.arange(0, 8)[None, :]
    valid = (position < CAP) & (position < end)
    if PAGED:
        page = tl.load(
            T + row * T0 + (position // PAGE) * T1,
            valid & (position // PAGE < TC),
            other=0,
        ).to(tl.int64)
        valid &= (page >= 0) & (page < NP) & (position // PAGE < TC)
    values = tl.load(X + row * X0 + position, valid, other=-float("inf"))
    tl.store(O + row * CAP + position, values, position < CAP)
    maxima = tl.max(values, axis=1, propagate_nan=tl.PropagateNan.ALL)
    maxima = tl.where(
        (end > 0) & (block == (end - 1) // 8) & (maxima > -float("inf")),
        float("inf"),
        maxima,
    )
    tl.store(S + row * STRIDE + block, maxima, block < STRIDE)
    if tile == 0:
        tl.store(E + row, tl.cdiv(end, 8))
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


def clean_logits_and_block_max(
    values, lengths, table, pages, capacity, page_size, input_alignment
):
    """Return fully cleaned logits, aligned eight-row maxima and block ends.

    FP32/BF16 values and integer lengths follow the internal clean_logits contract;
    table is the original logical page table (None for unpaged input). Invalid
    pages and future positions are -inf. Both output matrices, including their
    alignment tails, are completely initialized. The newest visible block is
    pinned to +inf only when its maximum is greater than -inf.

    input_alignment is the native selector's input row alignment in BYTES.
    The returned contiguous int32 ends are ceil(clamp(length, 0, capacity) / 8),
    for the block selector only; row Top-K must use the original token ends.
    """
    if (
        values.ndim != 2
        or values.shape[0] != lengths.numel()
        or values.shape[1] < capacity
        or values.stride(1) != 1
        or values.dtype not in (torch.float32, torch.bfloat16)
    ):
        raise RuntimeError("DeepGEMM returned incompatible score geometry")
    alignment = input_alignment // values.element_size()
    stride = triton.cdiv(triton.cdiv(capacity, 8), alignment) * alignment
    cleaned = torch.empty(
        (values.shape[0], capacity), device=values.device, dtype=values.dtype
    )
    blocks = torch.empty(
        (values.shape[0], stride), device=values.device, dtype=values.dtype
    )
    ends = torch.empty(values.shape[0], device=values.device, dtype=torch.int32)
    if values.shape[0] and capacity:
        # Alignment can extend block scores beyond the final logits tile.
        # Those programs initialize the entire native-prefetch padding to -inf.
        tiles = max(triton.cdiv(capacity, 1024), triton.cdiv(stride, 128))
        enable_pdl = pdl_enabled()
        _clean_logits_block_max[(values.shape[0], tiles)](
            values,
            lengths,
            table if table is not None else lengths,
            cleaned,
            blocks,
            ends,
            values.stride(0),
            lengths.stride(0),
            table.stride(0) if table is not None else 0,
            table.stride(1) if table is not None else 0,
            table.shape[1] if table is not None else 0,
            pages,
            capacity,
            stride,
            page_size,
            table is not None,
            128,
            enable_pdl=enable_pdl,
            num_warps=4,
            **({"launch_pdl": True} if enable_pdl else {}),
        )
    elif values.shape[0]:
        ends.zero_()
    return cleaned, blocks, ends


@triton.jit(
    do_not_specialize=["x_stride", "len_stride", "capacity", "s_stride"],
    do_not_specialize_on_alignment=["len_ptr"],
)
def _block_max_from_logits(
    x_ptr,
    len_ptr,
    s_ptr,
    e_ptr,
    x_stride,
    len_stride,
    capacity,
    s_stride,
    blocks: tl.constexpr,
    aligned_16b: tl.constexpr,
    vec_align: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    end = tl.minimum(
        tl.maximum(tl.load(len_ptr + row * len_stride.to(tl.int64)).to(tl.int64), 0),
        capacity.to(tl.int64),
    )
    block = tile * blocks + tl.arange(0, blocks).to(tl.int64)
    tile_start = tile * (blocks * 8)
    x_row_stride = tl.multiple_of(x_stride, vec_align) if aligned_16b else x_stride
    s_row_stride = tl.multiple_of(s_stride, vec_align) if aligned_16b else s_stride
    x_row = x_ptr + row * x_row_stride
    s_row = s_ptr + row * s_row_stride
    if tile_start + blocks * 8 <= end:
        raw_flat = tl.arange(0, blocks * 8)
        flat = (
            tl.max_contiguous(tl.multiple_of(raw_flat, vec_align), blocks * 8)
            if aligned_16b
            else raw_flat
        )
        values = tl.load(x_row + tile_start + flat)
        maxima = tl.max(
            tl.reshape(values, (blocks, 8)),
            axis=1,
            propagate_nan=tl.PropagateNan.ALL,
        )
        maxima = tl.where(
            (end > 0) & (block == (end - 1) // 8) & (maxima > -float("inf")),
            float("inf"),
            maxima,
        ).to(tl.float32)
    elif tile_start < end:
        raw_flat = tl.arange(0, blocks * 8)
        flat = (
            tl.max_contiguous(tl.multiple_of(raw_flat, vec_align), blocks * 8)
            if aligned_16b
            else raw_flat
        )
        pos = tile_start + flat.to(tl.int64)
        values = tl.load(x_row + pos, mask=pos < end, other=-float("inf"))
        maxima = tl.max(
            tl.reshape(values, (blocks, 8)),
            axis=1,
            propagate_nan=tl.PropagateNan.ALL,
        )
        maxima = tl.where(
            (end > 0) & (block == (end - 1) // 8) & (maxima > -float("inf")),
            float("inf"),
            maxima,
        ).to(tl.float32)
    else:
        maxima = tl.full((blocks,), -float("inf"), tl.float32)
    tl.store(s_row + block, maxima, mask=block < s_stride)
    if tile == 0:
        tl.store(e_ptr + row, ((end + 7) // 8).to(tl.int32))
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


def block_max_from_logits(
    values: torch.Tensor,
    lengths: torch.Tensor,
    capacity: int,
    input_alignment: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute aligned 8-row block maxima and block ends read-only from logits.

    Assumes live invalid pages inside ``[0, lengths[row])`` have already been
    masked to ``-inf`` in ``values`` (e.g. via ``mask_invalid_table_pages``),
    so no full cleaned copy of ``values`` is allocated or written.

    Args:
        values: FP32/BF16 score tensor ``[rows, >= capacity]`` with unit column
            stride.
        lengths: Integer ``[rows]`` visible token lengths.
        capacity: Maximum history width in tokens.
        input_alignment: Native selector input row alignment in bytes.

    Returns:
        Tuple ``(blocks, ends)`` where ``blocks`` is contiguous ``[rows,
        stride]`` in ``values.dtype`` (fully initialized, including alignment
        tails, with newest live block pinned to ``+inf`` when ``> -inf``) and
        ``ends`` is contiguous int32 ``ceil(clamp(lengths, 0, capacity) / 8)``.
    """
    if (
        values.ndim != 2
        or values.shape[0] != lengths.numel()
        or values.shape[1] < capacity
        or values.stride(1) != 1
        or values.dtype not in (torch.float32, torch.bfloat16)
    ):
        raise RuntimeError("DeepGEMM returned incompatible score geometry")
    elem_bytes = values.element_size()
    alignment = input_alignment // elem_bytes
    stride = triton.cdiv(triton.cdiv(capacity, 8), alignment) * alignment
    blocks = torch.empty(
        (values.shape[0], stride), device=values.device, dtype=values.dtype
    )
    ends = torch.empty(values.shape[0], device=values.device, dtype=torch.int32)
    if values.shape[0] and capacity:
        tile_blocks = 128
        tiles = triton.cdiv(stride, tile_blocks)
        vec_align = max(1, 16 // elem_bytes)
        aligned_16b = (
            (values.stride(0) * elem_bytes) % 16 == 0
            and values.data_ptr() % 16 == 0
            and (stride * elem_bytes) % 16 == 0
            and blocks.data_ptr() % 16 == 0
        )
        enable_pdl = pdl_enabled()
        kernel_launcher(_block_max_from_logits, (values.shape[0], tiles))(
            values,
            lengths,
            blocks,
            ends,
            values.stride(0),
            lengths.stride(0),
            capacity,
            stride,
            blocks=tile_blocks,
            aligned_16b=aligned_16b,
            vec_align=vec_align,
            enable_pdl=enable_pdl,
            num_warps=4,
            **({"launch_pdl": True} if enable_pdl else {}),
        )
    elif values.shape[0]:
        ends.zero_()
    return blocks, ends


@triton.jit(
    do_not_specialize=["C0", "T0", "N", "NP"],
    do_not_specialize_on_alignment=["FLAG"],
)
def _gather_index_pages(
    C,
    T,
    V,
    F,
    FLAG,
    C0,
    T0,
    N,
    NP,
    P: tl.constexpr,
    B: tl.constexpr,
    CR: tl.constexpr,
    CB: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    in_bounds = row < N
    page = tl.load(T + (row // P) * T0, in_bounds, other=-1).to(tl.int64)
    valid = in_bounds & (page >= 0) & (page < NP)
    if tl.max((in_bounds & (valid == 0)).to(tl.int32), axis=0) > 0:
        tl.atomic_or(FLAG, 1)
    offset = row % P
    d = tl.arange(0, 64)
    byte = offset[:, None] * 64 + d[None, :]
    data = tl.load(
        C + page[:, None] * C0 + (byte // 68) * CR + (byte % 68) * CB,
        valid[:, None],
        other=0,
    )
    tl.store(V + row[:, None] * 64 + d[None, :], data, in_bounds[:, None])
    b = tl.arange(0, 4)
    byte = P * 64 + offset[:, None] * 4 + b[None, :]
    sf = tl.load(
        C + page[:, None] * C0 + (byte // 68) * CR + (byte % 68) * CB,
        valid[:, None],
        other=127,
    ).to(tl.uint32)
    word = tl.sum(sf << (b[None, :] * 8), 1)
    tl.store(F + row, word.to(tl.int32), in_bounds)


@triton.jit(
    do_not_specialize=["cache_stride_vec", "table_stride", "num_pages"],
    do_not_specialize_on_alignment=["table_ptr", "invalid_flag_ptr"],
)
def _gather_index_pages_i32(
    cache_ptr,
    table_ptr,
    data_ptr,
    scales_ptr,
    invalid_flag_ptr,
    cache_stride_vec,
    table_stride,
    num_pages,
    page_size: tl.constexpr,
    enable_pdl: tl.constexpr,
):
    if enable_pdl:
        tl.extra.cuda.gdc_wait()
    logical_page = tl.program_id(0).to(tl.int64)
    physical_page = tl.load(table_ptr + logical_page * table_stride).to(tl.int64)
    valid = (physical_page >= 0) & (physical_page < num_pages)
    if (physical_page < 0) | (physical_page >= num_pages):
        tl.atomic_or(invalid_flag_ptr, 1)
    # Clamp invalid page IDs to 0 before scaling so INT64_MAX cannot overflow.
    safe_page = tl.where(valid, physical_page, 0)
    cache_i32 = cache_ptr.to(tl.pointer_type(tl.int32))
    data_i32 = data_ptr.to(tl.pointer_type(tl.int32))
    # cache_stride_vec is in 16-byte (4x int32) units, preserving 128-bit loads.
    src_base = cache_i32 + (safe_page * cache_stride_vec) * 4
    payload_words: tl.constexpr = page_size * 16
    payload_offs = tl.arange(0, payload_words)
    payload = tl.load(src_base + payload_offs, mask=valid, other=0)
    dst_data_base = data_i32 + logical_page * payload_words
    tl.store(dst_data_base + payload_offs, payload)
    scale_offs = tl.arange(0, page_size)
    scales = tl.load(
        src_base + payload_words + scale_offs,
        mask=valid,
        other=0x7F7F7F7F,
    )
    dst_scales_base = scales_ptr + logical_page * page_size
    tl.store(dst_scales_base + scale_offs, scales)
    if enable_pdl:
        tl.extra.cuda.gdc_launch_dependents()


def gather_index_pages_with_invalid_flag(
    cache: torch.Tensor, pages: torch.Tensor, page_size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather FP4 index pages and report whether any gathered page is invalid.

    Page zero is valid. Invalid pages (outside ``[0, cache.shape[0])``) yield
    zero payload, 127 scale bytes, and set ``has_invalid`` to 1 without an
    extra table pass.

    Args:
        cache: Uint8 ``[pages, 4352]`` or strided ``[pages, 64, 68]`` cache.
        pages: Integer ``[logical_pages]`` table on ``cache.device``.
        page_size: Tokens per page (64).

    Returns:
        Tuple ``(data, scales, has_invalid)`` where ``data`` is uint8
        ``[rows, 64]``, ``scales`` is int32 ``[rows]``, and ``has_invalid`` is
        a 0D int32 tensor on ``cache.device`` (1 if any entry in ``pages`` is
        out of range, else 0).
    """
    num_logical_pages = pages.numel()
    count = num_logical_pages * page_size
    data = torch.empty((count, 64), dtype=torch.uint8, device=cache.device)
    scales = torch.empty((count,), dtype=torch.int32, device=cache.device)
    has_invalid = torch.zeros((), dtype=torch.int32, device=cache.device)
    if count:
        row_stride = cache.stride(1) if cache.ndim == 3 else 68
        byte_stride = cache.stride(-1)
        vector_aligned = (
            cache.dtype == torch.uint8
            and row_stride == 68
            and byte_stride == 1
            and cache.stride(0) >= 0
            and cache.stride(0) % 16 == 0
            and cache.data_ptr() % 16 == 0
            and page_size > 0
            and (page_size & (page_size - 1)) == 0
        )
        if vector_aligned:
            enable_pdl = pdl_enabled()
            _gather_index_pages_i32[(num_logical_pages,)](
                cache,
                pages,
                data,
                scales,
                has_invalid,
                cache.stride(0) // 16,
                pages.stride(0),
                cache.shape[0],
                page_size=page_size,
                enable_pdl=enable_pdl,
                num_warps=2,
                **({"launch_pdl": True} if enable_pdl else {}),
            )
        else:
            _gather_index_pages[(triton.cdiv(count, 32),)](
                cache,
                pages,
                data,
                scales,
                has_invalid,
                cache.stride(0),
                pages.stride(0),
                count,
                cache.shape[0],
                page_size,
                32,
                row_stride,
                byte_stride,
                num_warps=4,
            )
    return data, scales, has_invalid


def gather_index_pages(
    cache: torch.Tensor, pages: torch.Tensor, page_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather validated FP4 pages into uint8 [rows,64] and int32 [rows] scales.

    The caller supplies uint8 [pages,4352] cache with contiguous page bytes
    or a strided [pages,64,68] field and an integer [logical_pages] table on
    the same device. page_size is 64.
    Page zero is valid. Invalid pages yield zero payload and 127 scale bytes.
    Each call reads current cache bytes, including padded or strided pages.
    """
    data, scales, _ = gather_index_pages_with_invalid_flag(cache, pages, page_size)
    return data, scales


@triton.jit(
    do_not_specialize=["C0", "C1", "L0", "T0", "T1", "PAGES", "NC", "CAP", "WIDTH"],
)
def _normalize_candidate_blocks(
    C,
    L,
    TABLE,
    NORMALIZED,
    SPARSE,
    CONTEXT,
    END,
    C0,
    C1,
    L0,
    T0,
    T1,
    PAGES,
    NC,
    CAP,
    WIDTH,
    SKIP_SCORE_TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    i = tl.arange(0, BLOCK)
    end = tl.minimum(tl.maximum(tl.load(L + row * L0), 0), CAP)
    candidate = tl.load(C + row * C0 + i * C1, i < NC, -1)
    valid = (candidate >= 0) & (candidate < tl.cdiv(end, 8))
    page = tl.load(TABLE + row * T0 + (candidate // 8).to(tl.int64) * T1, valid, -1)
    candidate = tl.where(
        valid & (page >= 0) & (page < PAGES), candidate, 2147483647
    ).to(tl.int32)
    previous = tl.gather(candidate, tl.maximum(i - 1, 0), axis=0)
    if tl.sum((candidate < previous).to(tl.int32), 0) != 0:
        candidate = tl.sort(candidate, descending=False)
    previous = tl.gather(candidate, tl.maximum(i - 1, 0), axis=0)
    valid = (candidate != 2147483647) & ((i == 0) | (candidate != previous))
    rank = tl.cumsum(valid.to(tl.int32)) - 1
    count = tl.sum(valid.to(tl.int32), 0)
    last = tl.max(tl.where(valid, candidate, 0), 0)
    tl.store(NORMALIZED + row * WIDTH + rank, candidate, valid)
    tl.store(NORMALIZED + row * WIDTH + i, -1, (i >= count) & (i < WIDTH))
    # Native metadata expects sorted block IDs, with the last block repeated
    # in vector-load padding. Its context counts candidate rows, not history.
    tl.store(SPARSE + row * WIDTH + rank, candidate, valid)
    tl.store(SPARSE + row * WIDTH + i, last, (i >= count) & (i < WIDTH))
    tail = tl.maximum(last * 8 + 8 - end, 0)
    candidate_end = tl.where(count > 0, count * 8 - tail, 0)
    # Every valid candidate is selected when it fits Top-K. Keep the true
    # selection length, but submit no scoring work for this query. The native
    # schedule already handles zero-length rows (including padded requests).
    tl.store(CONTEXT + row, tl.where(candidate_end <= SKIP_SCORE_TOPK, 0, count * 8))
    tl.store(END + row, candidate_end)


@triton.jit(
    do_not_specialize=["S0", "WIDTH"],
)
def _mask_candidate_logits(
    SCORES,
    END,
    S0,
    WIDTH,
    SKIP_SCORE_TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    end = tl.load(END + row)
    valid = (i < WIDTH) & (i < end)
    if end <= SKIP_SCORE_TOPK:
        # The scorer left these rows unwritten. Equal finite scores select
        # the entire normalized pool without reading uninitialized logits.
        score = tl.where(valid, 0.0, -float("inf"))
    else:
        score = tl.load(SCORES + row * S0 + i, valid, -float("inf")).to(tl.float32)
    tl.store(SCORES + row * S0 + i, score, i < WIDTH)


def _sparse_metadata(api, context, table, requests, candidates):
    # DeepGEMM retains scheduling counters on the first call on each stream.
    return _sparse_workspace.launch(
        context.device,
        lambda: api.get_paged_sparse_mqa_logits_metadata(
            context, table, requests, 64, candidates, torch.int8, 8
        ),
    )


@lru_cache(maxsize=32)
def _warmup_sparse_mqa(api, blocks, device, enable_pdl):
    """Compile sparse metadata/scoring before capture; retain no GPU tensors."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Warm up sparse indexer kernels before graph capture")
    api.set_pdl(enable_pdl)
    q = torch.zeros((32, 1, 32, 64), dtype=torch.int8, device=device)
    scales = torch.full((32, 1, 32), 0x7F7F7F7F, dtype=torch.int32, device=device)
    cache = torch.zeros((1, 4608), dtype=torch.uint8, device=device)
    cache[:, 4096:4352] = 127
    table = torch.zeros((32, 1), dtype=torch.int32, device=device)
    context = torch.ones(32, dtype=torch.int32, device=device)
    requests = torch.arange(32, dtype=torch.int32, device=device)
    candidates = torch.zeros((32, blocks), dtype=torch.int32, device=device)
    weights = torch.zeros((32, 32), dtype=torch.bfloat16, device=device)
    metadata = _sparse_metadata(api, context, table, requests, candidates)
    api.fp8_fp4_paged_sparse_mqa_logits(
        (q, scales),
        cache.as_strided((1, 64, 1, 68), (4608, 68, 68, 1)),
        weights,
        metadata,
        blocks,
        8,
    )


def _sparse_blocks(count: int) -> int:
    """Native sparse block slots for count candidates: DeepSelect-aligned rows."""
    alignment = deep_select_alignment()[0] // 2
    return triton.cdiv(count, alignment // 8) * (alignment // 8)


def _sparse_candidate_scores(
    queries: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    cache: torch.Tensor,
    page_table: torch.Tensor,
    visible: torch.Tensor,
    candidates: torch.Tensor,
    api: object,
    *,
    skip_score_topk: int,
    index_metadata: IndexMetadata | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return BF16 logits, candidate-row ends and sorted unique 8-row block IDs.

    index_topk supplies a query tile, 1..2048 candidate blocks, BF16 weights
    and FP4 cache pages with 512-byte aligned sub-2GiB strides. Native scoring
    reads K in place. index_metadata shares immutable candidate geometry and
    schedules within one invocation; queries, weights, KV values and logits
    are never cached.
    Invalid pages, duplicates and future blocks are removed; page zero is valid.

    skip_score_topk is the selection width, or zero for all scores. Pools that
    fit return zero valid logits and submit no scoring work, using live GPU
    lengths. Only the selected set is meaningful for those rows.
    """
    scores, ends, normalized = _sparse_candidate_logits(
        queries,
        weights,
        cache,
        page_table,
        visible,
        candidates,
        api,
        skip_score_topk=skip_score_topk,
        index_metadata=index_metadata,
    )
    tokens, count = candidates.shape
    width = _sparse_blocks(count) * 8
    _mask_candidate_logits[(tokens, triton.cdiv(width, 1024))](
        scores,
        ends,
        scores.stride(0),
        width,
        skip_score_topk,
        1024,
    )
    return scores, ends, normalized


def _sparse_candidate_logits(
    queries: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    cache: torch.Tensor,
    page_table: torch.Tensor,
    visible: torch.Tensor,
    candidates: torch.Tensor,
    api: object,
    *,
    skip_score_topk: int,
    index_metadata: IndexMetadata | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """_sparse_candidate_scores without its candidate mask.

    Only [0, end) of a row whose candidate end exceeds skip_score_topk holds
    logits; the rest of it, and every row whose pool fits skip_score_topk, is
    left as the native scorer wrote it (possibly uninitialized). The consumer
    selects a fitting pool whole without reading its logits
    (finish_write_selection's short_rows_unscored).
    """
    normalized, ends, schedule, blocks = _sparse_geometry(
        cache,
        page_table,
        visible,
        candidates,
        api,
        skip_score_topk=skip_score_topk,
        index_metadata=index_metadata,
    )
    scores = api.fp8_fp4_paged_sparse_mqa_logits(
        q=(
            queries[0].contiguous().view(torch.int8).unsqueeze(1),
            queries[1].contiguous().unsqueeze(1),
        ),
        kv_cache=cache.as_strided(
            (cache.shape[0], 64, 1, 68), (cache.stride(0), 68, 68, 1)
        ),
        weights=weights.contiguous(),
        metadata=schedule,
        num_max_sparse_blocks=blocks,
        sparse_block_kv=8,
    )
    return scores, ends, normalized


def _sparse_geometry(
    cache: torch.Tensor,
    page_table: torch.Tensor,
    visible: torch.Tensor,
    candidates: torch.Tensor,
    api: object,
    *,
    skip_score_topk: int,
    index_metadata: IndexMetadata | None,
) -> tuple[torch.Tensor, torch.Tensor, object, int]:
    """Normalized blocks, candidate-row ends, schedule and block width of a tile.

    The candidate geometry _sparse_candidate_logits scores against, built once
    per index_metadata for these exact table, length and candidate views
    (pointer-keyed) and reused by later calls, also from other streams;
    prepare_index_topk builds it ahead with the same arguments.
    """
    tokens, count = candidates.shape
    capacity = page_table.shape[1] * 64
    blocks = _sparse_blocks(count)
    _warmup_sparse_mqa(api, blocks, cache.device, api.get_pdl())
    key = (
        cache.shape[0],
        capacity,
        blocks,
        skip_score_topk,
        api.get_num_sms(),
        api.get_pdl(),
        tuple(
            (t.data_ptr(), t.shape, t.stride(), t.dtype)
            for t in (page_table, visible, candidates)
        ),
    )
    geometry = index_metadata.sparse.get(key) if index_metadata is not None else None
    if geometry is None:
        normalized = torch.empty(
            (tokens, blocks), dtype=torch.int32, device=cache.device
        )
        ends = torch.empty(tokens, dtype=torch.int32, device=cache.device)
        sparse = torch.empty_like(normalized)
        context = torch.empty_like(ends)
        kernel_launcher(_normalize_candidate_blocks, (tokens,))(
            candidates,
            visible,
            page_table,
            normalized,
            sparse,
            context,
            ends,
            *candidates.stride(),
            visible.stride(0),
            *page_table.stride(),
            cache.shape[0],
            count,
            capacity,
            blocks,
            skip_score_topk,
            triton.next_power_of_2(blocks),
            num_warps=4,
        )
        # A broadcast table proves request identity and permits native query-pair
        # reuse. Otherwise keep rows distinct, including reordered/strided views.
        requests = (
            torch.zeros(tokens, dtype=torch.int32, device=cache.device)
            if page_table.stride(0) == 0
            else torch.arange(tokens, dtype=torch.int32, device=cache.device)
        )
        table = page_table.to(torch.int32).contiguous()
        if table.stride(0) < table.shape[1]:
            # A one-row broadcast slice is "contiguous" to Torch despite its zero
            # row stride. Native metadata also uses that stride as its page bound.
            table = table.clone(memory_format=torch.contiguous_format)
        schedule = _sparse_metadata(api, context, table, requests, sparse)
        if index_metadata is not None:
            # Retain results and source views to keep pointer-based keys valid.
            # The schedule embeds the page mapping, so build scratch can expire.
            index_metadata.sparse[key] = IndexGeometry(
                (
                    normalized,
                    ends,
                    schedule,
                    page_table,
                    visible,
                    candidates,
                )
            )
    else:
        normalized, ends, schedule, *_ = geometry.acquire()
    return normalized, ends, schedule, blocks


# Candidate budgets up to 2048 bucket via next_power_of_2(blocks).
_NORMALIZE_BLOCKS = tuple(1 << bit for bit in range(12))
register_triton_warmup(
    _normalize_candidate_blocks,
    variants=({"BLOCK": _NORMALIZE_BLOCKS},),
)
register_triton_warmup(
    _block_max_from_logits,
    variants=({"aligned_16b": (False, True)},),
)
