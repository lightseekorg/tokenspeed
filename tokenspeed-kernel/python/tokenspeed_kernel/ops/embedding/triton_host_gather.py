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

"""Triton UVA gather of uint8 rows from a host-resident table."""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.tuning import is_warming_up
from tokenspeed_kernel.platform import CapabilityRequirement, current_platform
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

_CAPABILITY = CapabilityRequirement(vendors=frozenset({"nvidia", "amd"}))
_SIGNATURES = frozenset({format_signature(x=dense_tensor_format(torch.uint8))})


@triton.jit(
    do_not_specialize=["n_rows", "width", "table_stride", "out_stride"],
)
def _host_uint8_row_gather_kernel(
    table_ptr,
    indices_ptr,
    out_ptr,
    n_rows,
    width,
    table_stride,
    out_stride,
    INDEX_INT64: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    idx = tl.load(indices_ptr + row)
    if not INDEX_INT64:
        idx = idx.to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < width
    valid = (idx >= 0) & (idx < n_rows)
    host_row = tl.cast(table_ptr + idx * table_stride, tl.pointer_type(tl.uint8))
    values = tl.load(host_row + cols, mask=mask & valid, other=0)
    tl.store(out_ptr + row * out_stride + cols, values, mask=mask)


# Lookups with at least this many rows are sorted by table row first: random
# rows from a large small-page host table miss the GPU TLB on nearly every
# read, and neighbouring rows share page walks once sorted. Each distinct row
# is then read once. Below it, sorting costs more than it saves.
_SORT_MIN_ROWS = 32768
# Count lookup entries (tokens times hash columns), not tokens. Peer reads
# from host NUMA cost more than HBM reads, so deduplication pays off earlier.
_GROUP_HOST_DEDUP_MIN_ROWS = 1 << 15
_GROUP_HBM_DEDUP_MIN_ROWS = 1 << 17
_GROUP_MAX_BUCKETS = 1 << 21  # At most 8 MiB of temporary int32 positions.
# Rows per program on the sorted path and the vectorized canonical paths:
# their reads are issued together so more stay in flight while waiting on the
# host or peer link. Scalar unsorted lookups run one row per program.
_ROWS_PER_PROGRAM = 4
# Canonical UE8M0 exponent for an all-zero / invalid row under the 1e-4 amax
# floor: ceil_log2(1e-4 / 448.0) + 127 = 105 (2^-22).
_FLOOR_EXPONENT = 105
# Bound per-launch row span during in-place table canonicalization so a 100+ GB
# host table completes in short kernels without tripping GPU watchdogs.
_CANONICALIZE_CHUNK_ROWS = 4_194_304


@triton.jit
def _scale_ptrs(
    scales_ptr,
    entry,
    groups,
    n_columns,
    scale_stride,
    dim: tl.constexpr,
    packed_scales: tl.constexpr,
):
    # Byte addresses of lookup entry[e]'s group-32 exponents, [entries, groups].
    # Canonical scales are uint8 rows of columns * dim / 32 bytes per token,
    # dim / 32 per entry. Packed scales are MN-major int32 words: group g of a
    # token sits in byte g % 4 of word g // 4, and word w of token t at
    # w * scale_stride + t. entry is int64, so the offsets are too.
    if packed_scales:
        token = entry // n_columns
        group = (entry % n_columns)[:, None] * (dim // 32) + groups[None, :]
        ptrs = (
            scales_ptr.to(tl.pointer_type(tl.uint8))
            + ((group // 4) * scale_stride + token[:, None]) * 4
            + group % 4
        )
    else:
        ptrs = scales_ptr + entry[:, None] * (dim // 32) + groups[None, :]
    return ptrs


# Entry counts and tensor strides vary across batches and tables; keep them out
# of the specialization key and skip alignment checks on sliced views.
@triton.jit(
    do_not_specialize=[
        "n_entries",
        "n_rows",
        "n_columns",
        "index_stride_token",
        "index_stride_column",
        "table_stride",
        "scale_stride",
    ],
    do_not_specialize_on_alignment=[
        "table_ptr",
        "ids_ptr",
        "dst_ptr",
        "head_ptr",
        "codes_ptr",
        "scales_ptr",
    ],
)
def _host_mxfp8_row_gather_kernel(
    table_ptr,
    ids_ptr,
    dst_ptr,
    head_ptr,
    codes_ptr,
    scales_ptr,
    n_entries,
    n_rows,
    n_columns,
    index_stride_token,
    index_stride_column,
    table_stride,
    scale_stride,
    dim: tl.constexpr,
    block_dim: tl.constexpr,
    rows_per_program: tl.constexpr,
    is_sorted: tl.constexpr,
    canonical: tl.constexpr,
    packed_scales: tl.constexpr,
    vec_bytes: tl.constexpr,
    peer_mapped: tl.constexpr,
    floor_exponent: tl.constexpr,
):
    # Each program handles rows_per_program lookup entries. When canonical is
    # False, an entry loads a packed [codes | scales] row, rebuilds its FP32
    # values and quantizes them again with the group-32 UE8M0 rule (1e-4 amax
    # floor), as quantizing the dequantized BF16 row would. When canonical is
    # True, the table was already canonicalized in place once after load, so
    # valid rows copy their bytes directly and invalid ids emit zero codes
    # with floor_exponent. When vec_bytes >= 4 (4- or 8-byte aligned canonical
    # rows with power-of-two dim divisible by 128), codes transfer as 64-bit
    # or 32-bit words and four-group exponents transfer as 32-bit words. For
    # sorted lookups, _copy_duplicate_rows_kernel copies the first result of
    # each run to its duplicates. For hash-based group lookups,
    # _copy_group_rows_kernel copies matching rows in the original input order.
    entry = tl.program_id(0).to(tl.int64) * rows_per_program + tl.arange(
        0, rows_per_program
    )
    live = entry < n_entries
    if is_sorted:
        idx = tl.load(ids_ptr + entry, mask=live, other=-1).to(tl.int64)
        dst = tl.load(dst_ptr + entry, mask=live, other=0).to(tl.int64)
        live = live & (tl.load(head_ptr + entry, mask=live, other=-1) == entry)
    else:
        token = entry // n_columns
        column = entry % n_columns
        idx = tl.load(
            ids_ptr + token * index_stride_token + column * index_stride_column,
            mask=live,
            other=-1,
        ).to(tl.int64)
        dst = entry
        if peer_mapped and head_ptr is not None:
            live = live & (tl.load(head_ptr + entry, mask=live, other=-1) == entry)
    valid = live & (idx >= 0) & (idx < n_rows)
    row_base = table_ptr + tl.where(valid, idx, 0) * table_stride
    if canonical and vec_bytes >= 4:
        words_per_entry: tl.constexpr = dim // 128
        words = tl.arange(0, words_per_entry)
        eviction: tl.constexpr = "" if peer_mapped else "evict_first"
        if vec_bytes == 8:
            cols_vec = tl.arange(0, dim // 8)
            host_codes_vec = tl.cast(row_base, tl.pointer_type(tl.uint64))
            codes_out_vec = tl.cast(codes_ptr, tl.pointer_type(tl.uint64))
            vec_cols_per_row: tl.constexpr = dim // 8
        else:
            cols_vec = tl.arange(0, dim // 4)
            host_codes_vec = tl.cast(row_base, tl.pointer_type(tl.uint32))
            codes_out_vec = tl.cast(codes_ptr, tl.pointer_type(tl.uint32))
            vec_cols_per_row: tl.constexpr = dim // 4
        codes_vec = tl.load(
            host_codes_vec[:, None] + cols_vec[None, :],
            mask=valid[:, None],
            other=0,
            eviction_policy=eviction,
        )
        floor_word: tl.constexpr = floor_exponent * 0x01010101
        host_exp_u32 = tl.cast(row_base + dim, tl.pointer_type(tl.uint32))
        exp_ptrs = host_exp_u32[:, None] + words[None, :]
        if peer_mapped:
            # Issue both remote reads before either store. Repeated IDs can
            # reuse the cached rows without a separate copy of the padding row.
            exp_u32 = tl.load(exp_ptrs, mask=valid[:, None], other=floor_word)
        tl.store(
            codes_out_vec + dst[:, None] * vec_cols_per_row + cols_vec[None, :],
            codes_vec,
            mask=live[:, None],
        )
        if not peer_mapped:
            exp_u32 = tl.load(
                exp_ptrs,
                mask=valid[:, None],
                other=floor_word,
                eviction_policy="evict_first",
            )
        if packed_scales:
            dst_token = dst // n_columns
            dst_col = dst % n_columns
            word_idx = dst_col[:, None] * words_per_entry + words[None, :]
            tl.store(
                scales_ptr + word_idx * scale_stride + dst_token[:, None],
                exp_u32.to(tl.int32, bitcast=True),
                mask=live[:, None],
            )
        else:
            scales_out_u32 = tl.cast(scales_ptr, tl.pointer_type(tl.uint32))
            tl.store(
                scales_out_u32 + dst[:, None] * words_per_entry + words[None, :],
                exp_u32,
                mask=live[:, None],
            )
    else:
        host_rows = tl.cast(row_base, tl.pointer_type(tl.uint8))
        cols = tl.arange(0, block_dim)
        groups = tl.arange(0, block_dim // 32)
        col_mask = cols < dim
        group_mask = groups < (dim // 32)
        codes = tl.load(
            host_rows[:, None] + cols[None, :],
            mask=valid[:, None] & col_mask[None, :],
            other=0,
        )
        if canonical:
            exponents = tl.load(
                host_rows[:, None] + dim + groups[None, :],
                mask=valid[:, None] & group_mask[None, :],
                other=floor_exponent,
            )
            tl.store(
                codes_ptr + dst[:, None] * dim + cols[None, :],
                codes,
                mask=live[:, None] & col_mask[None, :],
            )
            tl.store(
                _scale_ptrs(
                    scales_ptr, dst, groups, n_columns, scale_stride, dim, packed_scales
                ),
                exponents,
                mask=live[:, None] & group_mask[None, :],
            )
        else:
            exponents = tl.load(
                host_rows[:, None] + dim + groups[None, :],
                mask=valid[:, None] & group_mask[None, :],
                other=0,
            )
            scale = (exponents.to(tl.int32) << 23).to(tl.float32, bitcast=True)
            values = tl.reshape(
                codes.to(tl.float8e4nv, bitcast=True).to(tl.float32),
                (rows_per_program, block_dim // 32, 32),
            ) * tl.expand_dims(scale, 2)
            amax = tl.maximum(tl.max(tl.abs(values), 2), 1.0e-4)
            bits = (amax * (1.0 / 448.0)).to(tl.int32, bitcast=True)
            exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
            inverse_scale = 1.0 / (exponent << 23).to(tl.float32, bitcast=True)
            quantized = (values * tl.expand_dims(inverse_scale, 2)).to(tl.float8e4nv)
            tl.store(
                codes_ptr + dst[:, None] * dim + cols[None, :],
                tl.reshape(
                    quantized.to(tl.uint8, bitcast=True), (rows_per_program, block_dim)
                ),
                mask=live[:, None] & col_mask[None, :],
            )
            tl.store(
                _scale_ptrs(
                    scales_ptr, dst, groups, n_columns, scale_stride, dim, packed_scales
                ),
                exponent.to(tl.uint8),
                mask=live[:, None] & group_mask[None, :],
            )


# Row bounds and table strides vary per table and chunk; exclude them from JIT.
@triton.jit(do_not_specialize=["start_row", "end_row", "table_stride"])
def _canonicalize_mxfp8_table_kernel(
    table_ptr,
    start_row,
    end_row,
    table_stride,
    dim: tl.constexpr,
    block_dim: tl.constexpr,
    rows_per_program: tl.constexpr,
):
    # Canonicalize [codes | scales] rows in place to the group-32 UE8M0
    # activation rule (1e-4 amax floor), matching _host_mxfp8_row_gather_kernel
    # bit for bit so canonical_mxfp8_row_gather needs no runtime requantization.
    row = (
        tl.program_id(0).to(tl.int64) * rows_per_program
        + tl.arange(0, rows_per_program)
        + start_row
    )
    live = row < end_row
    host_rows = tl.cast(
        table_ptr + tl.where(live, row, 0) * table_stride, tl.pointer_type(tl.uint8)
    )
    cols = tl.arange(0, block_dim)
    groups = tl.arange(0, block_dim // 32)
    col_mask = cols < dim
    group_mask = groups < (dim // 32)
    codes = tl.load(
        host_rows[:, None] + cols[None, :],
        mask=live[:, None] & col_mask[None, :],
        other=0,
    )
    exponents = tl.load(
        host_rows[:, None] + dim + groups[None, :],
        mask=live[:, None] & group_mask[None, :],
        other=0,
    )
    scale = (exponents.to(tl.int32) << 23).to(tl.float32, bitcast=True)
    values = tl.reshape(
        codes.to(tl.float8e4nv, bitcast=True).to(tl.float32),
        (rows_per_program, block_dim // 32, 32),
    ) * tl.expand_dims(scale, 2)
    amax = tl.maximum(tl.max(tl.abs(values), 2), 1.0e-4)
    bits = (amax * (1.0 / 448.0)).to(tl.int32, bitcast=True)
    exponent = ((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    inverse_scale = 1.0 / (exponent << 23).to(tl.float32, bitcast=True)
    quantized = (values * tl.expand_dims(inverse_scale, 2)).to(tl.float8e4nv)
    tl.store(
        host_rows[:, None] + cols[None, :],
        tl.reshape(quantized.to(tl.uint8, bitcast=True), (rows_per_program, block_dim)),
        mask=live[:, None] & col_mask[None, :],
    )
    tl.store(
        host_rows[:, None] + dim + groups[None, :],
        exponent.to(tl.uint8),
        mask=live[:, None] & group_mask[None, :],
    )


@triton.jit(
    do_not_specialize=["n_entries", "n_columns", "scale_stride"],
    do_not_specialize_on_alignment=["codes_ptr", "scales_ptr"],
)
def _copy_duplicate_rows_kernel(
    dst_ptr,
    head_ptr,
    codes_ptr,
    scales_ptr,
    n_entries,
    n_columns,
    scale_stride,
    dim: tl.constexpr,
    block_dim: tl.constexpr,
    rows_per_program: tl.constexpr,
    packed_scales: tl.constexpr,
):
    # Copy each sorted run's output row, written by its first entry, to the
    # output rows of the run's other entries.
    entry = tl.program_id(0).to(tl.int64) * rows_per_program + tl.arange(
        0, rows_per_program
    )
    live = entry < n_entries
    head = tl.load(head_ptr + entry, mask=live, other=0).to(tl.int64)
    duplicate = live & (head != entry)
    src = tl.load(dst_ptr + head, mask=duplicate, other=0).to(tl.int64)
    dst = tl.load(dst_ptr + entry, mask=duplicate, other=0).to(tl.int64)
    cols = tl.arange(0, block_dim)
    groups = tl.arange(0, block_dim // 32)
    col_mask = cols < dim
    group_mask = groups < (dim // 32)
    codes = tl.load(
        codes_ptr + src[:, None] * dim + cols[None, :],
        mask=duplicate[:, None] & col_mask[None, :],
    )
    tl.store(
        codes_ptr + dst[:, None] * dim + cols[None, :],
        codes,
        mask=duplicate[:, None] & col_mask[None, :],
    )
    scales = tl.load(
        _scale_ptrs(
            scales_ptr, src, groups, n_columns, scale_stride, dim, packed_scales
        ),
        mask=duplicate[:, None] & group_mask[None, :],
    )
    tl.store(
        _scale_ptrs(
            scales_ptr, dst, groups, n_columns, scale_stride, dim, packed_scales
        ),
        scales,
        mask=duplicate[:, None] & group_mask[None, :],
    )


def _warmup_compile(kernel, *args, **kwargs) -> None:
    compiled = kernel.warmup(*args, **kwargs, grid=(1,))
    if compiled is not None:
        compiled._init_handles()


def _vec_gather_bytes(
    *,
    canonical: bool,
    dim: int,
    block_dim: int,
    table_ptr: int,
    table_stride: int,
    codes_bytes: torch.Tensor,
    scales: torch.Tensor,
    packed_scales: bool,
) -> int:
    """Return code word width (8, 4, or 0) for canonical MXFP8 rows."""
    if not (
        canonical
        and dim == block_dim
        and dim % 128 == 0
        and (packed_scales or scales.data_ptr() % 4 == 0)
    ):
        return 0
    if table_ptr % 8 == 0 and table_stride % 8 == 0 and codes_bytes.data_ptr() % 8 == 0:
        return 8
    if table_ptr % 4 == 0 and table_stride % 4 == 0 and codes_bytes.data_ptr() % 4 == 0:
        return 4
    return 0


def _launch_mxfp8_row_gather(
    table: torch.Tensor,
    indices: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    *,
    canonical: bool,
    scale_layout: str,
) -> None:
    """Gather packed MXFP8 table rows into ``codes`` and ``scales`` in place.

    Lookups under ``_SORT_MIN_ROWS`` entries run unsorted (packing
    ``_ROWS_PER_PROGRAM`` rows per program on the aligned 64-bit canonical path,
    or one row per program otherwise); larger ones sort the ids on the device,
    read each distinct row once and copy it to the entries that repeat it. Ids
    outside ``[0, rows)`` yield zero codes with ``_FLOOR_EXPONENT`` scales.
    During warmup every eligible sorted/unsorted and vectorized/scalar variant
    is precompiled too.

    Args:
        table: GPU-visible uint8 ``[rows, D + D / 32]`` table; each row holds
            ``D`` E4M3 codes then ``D / 32`` UE8M0 exponents, and the row
            stride may exceed the packed width.
        indices: CUDA int32/int64 ``[tokens, columns]`` row ids, any strides.
        codes: Contiguous E4M3 ``[tokens, columns * D]`` output.
        scales: Contiguous uint8 ``[tokens, columns * D / 32]`` output for
            ``"canonical"`` scales, or MN-major int32
            ``[tokens, columns * D / 128]`` words (unit token stride) for
            ``"packed"`` ones.
        canonical: True requires rows already canonicalized in place by
            ``triton_host_canonicalize_mxfp8_table`` and copies them byte for
            byte. False accepts any packed rows and requantizes each one with
            the group-32 UE8M0 rule (1e-4 amax floor), matching quantization
            of the dequantized BF16 row.
        scale_layout: ``"canonical"`` or ``"packed"``, the layout of
            ``scales``.
    """
    dim = table.shape[1] // 33 * 32
    block_dim = _next_power_of_2(dim)
    entries = indices.shape[0] * indices.shape[1]
    if entries == 0:
        return
    packed_scales = scale_layout == "packed"
    # Packed words of one word column lie scale_stride words apart; canonical
    # rows do not read it.
    scale_stride = scales.stride(1) if packed_scales else 0
    table_ptr = current_platform().device_visible_data_ptr(table)
    codes_bytes = codes.view(torch.uint8)
    vec_bytes = _vec_gather_bytes(
        canonical=canonical,
        dim=dim,
        block_dim=block_dim,
        table_ptr=table_ptr,
        table_stride=table.stride(0),
        codes_bytes=codes_bytes,
        scales=scales,
        packed_scales=packed_scales,
    )
    vec_eligible = canonical and dim == block_dim and dim % 128 == 0
    unsorted_rpp = _ROWS_PER_PROGRAM if vec_bytes >= 4 else 1
    num_warps = 2 if vec_bytes >= 4 else 4
    if entries < _SORT_MIN_ROWS:
        _host_mxfp8_row_gather_kernel[(triton.cdiv(entries, unsorted_rpp),)](
            table_ptr=table_ptr,
            ids_ptr=indices,
            dst_ptr=indices,  # Unused when is_sorted=False.
            head_ptr=indices,  # Unused when is_sorted=False.
            codes_ptr=codes_bytes,
            scales_ptr=scales,
            n_entries=entries,
            n_rows=table.shape[0],
            n_columns=indices.shape[1],
            index_stride_token=indices.stride(0),
            index_stride_column=indices.stride(1),
            table_stride=table.stride(0),
            scale_stride=scale_stride,
            dim=dim,
            block_dim=block_dim,
            rows_per_program=unsorted_rpp,
            is_sorted=False,
            canonical=canonical,
            packed_scales=packed_scales,
            vec_bytes=vec_bytes,
            peer_mapped=False,
            floor_exponent=_FLOOR_EXPONENT,
            num_warps=num_warps,
        )
        if is_warming_up():
            # Startup dummy forwards rarely reach _SORT_MIN_ROWS; precompile
            # the sorted path, duplicate-row fanout, and alignment fallback.
            warm_i64 = torch.zeros((1,), dtype=torch.int64, device=codes.device)
            warm_ids = (
                warm_i64
                if indices.dtype == torch.int64
                else torch.zeros((1,), dtype=indices.dtype, device=codes.device)
            )
            vec_modes = (0, 4, 8) if vec_eligible else (0,)
            for warm_vec in vec_modes:
                warm_nw = 2 if warm_vec >= 4 else 4
                if warm_vec != vec_bytes:
                    _warmup_compile(
                        _host_mxfp8_row_gather_kernel,
                        table_ptr=table_ptr,
                        ids_ptr=indices,
                        dst_ptr=indices,
                        head_ptr=indices,
                        codes_ptr=codes_bytes,
                        scales_ptr=scales,
                        n_entries=entries,
                        n_rows=table.shape[0],
                        n_columns=indices.shape[1],
                        index_stride_token=indices.stride(0),
                        index_stride_column=indices.stride(1),
                        table_stride=table.stride(0),
                        scale_stride=scale_stride,
                        dim=dim,
                        block_dim=block_dim,
                        rows_per_program=_ROWS_PER_PROGRAM if warm_vec >= 4 else 1,
                        is_sorted=False,
                        canonical=canonical,
                        packed_scales=packed_scales,
                        vec_bytes=warm_vec,
                        peer_mapped=False,
                        floor_exponent=_FLOOR_EXPONENT,
                        num_warps=warm_nw,
                    )
                _warmup_compile(
                    _host_mxfp8_row_gather_kernel,
                    table_ptr=table_ptr,
                    ids_ptr=warm_ids,
                    dst_ptr=warm_i64,
                    head_ptr=warm_i64,
                    codes_ptr=codes_bytes,
                    scales_ptr=scales,
                    n_entries=1,
                    n_rows=table.shape[0],
                    n_columns=1,
                    index_stride_token=1,
                    index_stride_column=0,
                    table_stride=table.stride(0),
                    scale_stride=scale_stride,
                    dim=dim,
                    block_dim=block_dim,
                    rows_per_program=_ROWS_PER_PROGRAM,
                    is_sorted=True,
                    canonical=canonical,
                    packed_scales=packed_scales,
                    vec_bytes=warm_vec,
                    peer_mapped=False,
                    floor_exponent=_FLOOR_EXPONENT,
                    num_warps=warm_nw,
                )
            _warmup_compile(
                _copy_duplicate_rows_kernel,
                warm_i64,
                warm_i64,
                codes_bytes,
                scales,
                1,
                1,
                scale_stride,
                dim=dim,
                block_dim=block_dim,
                rows_per_program=_ROWS_PER_PROGRAM,
                packed_scales=packed_scales,
            )
        return
    # Everything below stays on the device: no host sync on the number of
    # distinct rows, so the grids do not depend on the ids.
    sorted_ids, dst = torch.sort(indices.reshape(-1))
    # head[e]: position of the first entry of e's run of equal ids.
    # These positions address dense outputs, not host-table rows. Kernels
    # widen them to int64 before multiplying by output strides.
    head = torch.searchsorted(sorted_ids, sorted_ids)
    grid = (triton.cdiv(entries, _ROWS_PER_PROGRAM),)
    _host_mxfp8_row_gather_kernel[grid](
        table_ptr=table_ptr,
        ids_ptr=sorted_ids,
        dst_ptr=dst,
        head_ptr=head,
        codes_ptr=codes_bytes,
        scales_ptr=scales,
        n_entries=entries,
        n_rows=table.shape[0],
        # Packed scales split dst into its token and column; the index
        # strides are unused when sorted.
        n_columns=indices.shape[1],
        index_stride_token=1,
        index_stride_column=0,
        table_stride=table.stride(0),
        scale_stride=scale_stride,
        dim=dim,
        block_dim=block_dim,
        rows_per_program=_ROWS_PER_PROGRAM,
        is_sorted=True,
        canonical=canonical,
        packed_scales=packed_scales,
        vec_bytes=vec_bytes,
        peer_mapped=False,
        floor_exponent=_FLOOR_EXPONENT,
        num_warps=num_warps,
    )
    _copy_duplicate_rows_kernel[grid](
        dst,
        head,
        codes_bytes,
        scales,
        entries,
        indices.shape[1],
        scale_stride,
        dim=dim,
        block_dim=block_dim,
        rows_per_program=_ROWS_PER_PROGRAM,
        packed_scales=packed_scales,
    )
    if is_warming_up():
        vec_modes = (0, 4, 8) if vec_eligible else (0,)
        for warm_vec in vec_modes:
            warm_nw = 2 if warm_vec >= 4 else 4
            if warm_vec != vec_bytes:
                _warmup_compile(
                    _host_mxfp8_row_gather_kernel,
                    table_ptr=table_ptr,
                    ids_ptr=sorted_ids,
                    dst_ptr=dst,
                    head_ptr=head,
                    codes_ptr=codes_bytes,
                    scales_ptr=scales,
                    n_entries=entries,
                    n_rows=table.shape[0],
                    n_columns=indices.shape[1],
                    index_stride_token=1,
                    index_stride_column=0,
                    table_stride=table.stride(0),
                    scale_stride=scale_stride,
                    dim=dim,
                    block_dim=block_dim,
                    rows_per_program=_ROWS_PER_PROGRAM,
                    is_sorted=True,
                    canonical=canonical,
                    packed_scales=packed_scales,
                    vec_bytes=warm_vec,
                    peer_mapped=False,
                    floor_exponent=_FLOOR_EXPONENT,
                    num_warps=warm_nw,
                )
            _warmup_compile(
                _host_mxfp8_row_gather_kernel,
                table_ptr=table_ptr,
                ids_ptr=indices,
                dst_ptr=indices,
                head_ptr=indices,
                codes_ptr=codes_bytes,
                scales_ptr=scales,
                n_entries=entries,
                n_rows=table.shape[0],
                n_columns=indices.shape[1],
                index_stride_token=indices.stride(0),
                index_stride_column=indices.stride(1),
                table_stride=table.stride(0),
                scale_stride=scale_stride,
                dim=dim,
                block_dim=block_dim,
                rows_per_program=_ROWS_PER_PROGRAM if warm_vec >= 4 else 1,
                is_sorted=False,
                canonical=canonical,
                packed_scales=packed_scales,
                vec_bytes=warm_vec,
                peer_mapped=False,
                floor_exponent=_FLOOR_EXPONENT,
                num_warps=warm_nw,
            )


@triton.jit(
    do_not_specialize=[
        "n_entries",
        "n_columns",
        "stride_token",
        "stride_column",
        "bucket_mask",
    ],
    do_not_specialize_on_alignment=["ids_ptr"],
)
def _group_row_heads_kernel(
    ids_ptr,
    buckets_ptr,
    heads_ptr,
    n_entries,
    n_columns,
    stride_token,
    stride_column,
    bucket_mask,
    match: tl.constexpr,
    block: tl.constexpr,
):
    # Store positions, never truncated IDs. The lowest position wins a bucket
    # and always reads its own row. A collision just costs an extra peer read.
    entry = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    live = entry < n_entries
    offset = entry // n_columns * stride_token + entry % n_columns * stride_column
    key = tl.load(ids_ptr + offset, mask=live, other=0)
    bucket = buckets_ptr + ((key ^ (key >> 16)) & bucket_mask)
    if match:
        first = tl.load(bucket, mask=live, other=0).to(tl.int64)
        src = first // n_columns * stride_token + first % n_columns * stride_column
        other = tl.load(ids_ptr + src, mask=live, other=0)
        head = tl.where(key == other, first, entry)
        tl.store(heads_ptr + entry, head.to(tl.int32), mask=live)
    else:
        # Only the first ID in a run down a column needs to compete. This
        # limits contention from graph padding and leaves a writer for every key.
        prev = tl.load(
            ids_ptr + offset - stride_token, mask=live & (entry >= n_columns), other=0
        )
        offer = live & ((entry < n_columns) | (key != prev))
        tl.atomic_min(bucket, entry.to(tl.int32), mask=offer, sem="relaxed")


@triton.jit(do_not_specialize=["n_entries", "n_columns", "scale_stride"])
def _copy_group_rows_kernel(
    heads_ptr,
    codes_ptr,
    scales_ptr,
    n_entries,
    n_columns,
    scale_stride,
    dim: tl.constexpr,
    packed_scales: tl.constexpr,
    block: tl.constexpr,
):
    # The group gather preserves entry order. Both its outputs are allocated
    # aligned and every row spans whole words, including the scale bytes.
    entry = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    first = tl.load(heads_ptr + entry, mask=entry < n_entries, other=0).to(tl.int64)
    duplicate = (entry < n_entries) & (first != entry)
    cols = tl.arange(0, dim // 4)
    codes = tl.load(
        codes_ptr + first[:, None] * (dim // 4) + cols[None, :],
        mask=duplicate[:, None],
        other=0,
    )
    words: tl.constexpr = dim // 128
    word = tl.arange(0, words)[None, :]
    if packed_scales:
        src = (
            first[:, None] // n_columns
            + ((first[:, None] % n_columns) * words + word) * scale_stride
        )
        dst = (
            entry[:, None] // n_columns
            + ((entry[:, None] % n_columns) * words + word) * scale_stride
        )
    else:
        src = first[:, None] * words + word
        dst = entry[:, None] * words + word
    scales = tl.load(scales_ptr + src, mask=duplicate[:, None], other=0)
    tl.store(
        codes_ptr + entry[:, None] * (dim // 4) + cols[None, :],
        codes,
        mask=duplicate[:, None],
    )
    tl.store(scales_ptr + dst, scales, mask=duplicate[:, None])


@register_kernel(
    "embedding",
    "group_mxfp8_row_gather",
    name="triton_group_mxfp8_row_gather",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia"})),
    signatures=_SIGNATURES,
    priority=Priority.PORTABLE,
)
def triton_group_mxfp8_row_gather(
    table: torch.Tensor,
    indices: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    *,
    host: bool,
    scale_layout: str,
) -> None:
    """Gather canonical rows across a CUDA FABRIC group in token order.

    Args:
        table: Global packed row mapping, including the local shard.
        indices: CUDA [tokens, columns] row IDs, with arbitrary strides.
        codes: Contiguous E4M3 output.
        scales: UE8M0 output in the requested layout.
        host: True for host NUMA shards, False for HBM.
        scale_layout: "canonical" or "packed".

    Returns:
        None. Writes codes and scales in place.
    """
    entries = indices.numel()
    if not entries:
        return
    dim = table.shape[1] // 33 * 32
    packed = scale_layout == "packed"
    ptr = current_platform().device_visible_data_ptr(table)
    code_bytes = codes.view(torch.uint8)
    vec_bytes = _vec_gather_bytes(
        canonical=True,
        dim=dim,
        block_dim=_next_power_of_2(dim),
        table_ptr=ptr,
        table_stride=table.stride(0),
        codes_bytes=code_bytes,
        scales=scales,
        packed_scales=packed,
    )
    if vec_bytes == 0:
        # Narrow rows and unaligned views need the bytewise path.
        return _launch_mxfp8_row_gather(
            table, indices, codes, scales, canonical=True, scale_layout=scale_layout
        )

    columns = indices.shape[1]
    scale_stride = scales.stride(1) if packed else 0
    threshold = _GROUP_HOST_DEDUP_MIN_ROWS if host else _GROUP_HBM_DEDUP_MIN_ROWS
    # Only the flattened output positions are int32. IDs and offsets keep
    # their full range, including for tables larger than 2 GiB.
    dedup = threshold <= entries <= torch.iinfo(torch.int32).max

    def run(*, deduplicate: bool, compile_only: bool) -> None:
        def launch(kernel, grid, *args, **kwargs):
            if compile_only:
                _warmup_compile(kernel, *args, **kwargs)
            else:
                kernel[grid](*args, **kwargs)

        heads = None
        if deduplicate:
            capacity = min(_next_power_of_2(entries * 4), _GROUP_MAX_BUCKETS)
            if compile_only:
                buckets = heads = indices.new_empty(1, dtype=torch.int32)
            else:
                heads = indices.new_empty(entries, dtype=torch.int32)
                buckets = indices.new_full((capacity,), entries, dtype=torch.int32)
            for match in (False, True):
                launch(
                    _group_row_heads_kernel,
                    (triton.cdiv(entries, 256),),
                    indices,
                    buckets,
                    heads,
                    entries,
                    columns,
                    indices.stride(0),
                    indices.stride(1),
                    capacity - 1,
                    match=match,
                    block=256,
                )
        launch(
            _host_mxfp8_row_gather_kernel,
            (triton.cdiv(entries, _ROWS_PER_PROGRAM),),
            table_ptr=ptr,
            ids_ptr=indices,
            dst_ptr=None,
            head_ptr=heads,
            codes_ptr=code_bytes,
            scales_ptr=scales,
            n_entries=entries,
            n_rows=table.shape[0],
            n_columns=columns,
            index_stride_token=indices.stride(0),
            index_stride_column=indices.stride(1),
            table_stride=table.stride(0),
            scale_stride=scale_stride,
            dim=dim,
            block_dim=dim,
            rows_per_program=_ROWS_PER_PROGRAM,
            is_sorted=False,
            canonical=True,
            packed_scales=packed,
            vec_bytes=vec_bytes,
            peer_mapped=True,
            floor_exponent=_FLOOR_EXPONENT,
            num_warps=2,
        )
        if deduplicate:
            launch(
                _copy_group_rows_kernel,
                (triton.cdiv(entries, 16),),
                heads,
                codes.view(torch.int32),
                scales.view(torch.int32),
                entries,
                columns,
                scale_stride,
                dim=dim,
                packed_scales=packed,
                block=16,
            )

    run(deduplicate=dedup, compile_only=False)
    if is_warming_up():
        run(deduplicate=not dedup, compile_only=True)


@register_kernel(
    "embedding",
    "host_mxfp8_row_gather",
    name="triton_host_mxfp8_row_gather",
    solution="triton",
    capability=_CAPABILITY,
    signatures=_SIGNATURES,
    priority=Priority.PORTABLE,
)
def triton_host_mxfp8_row_gather(
    table: torch.Tensor,
    indices: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    *,
    scale_layout: str,
) -> None:
    """Gather packed MXFP8 rows via Triton UVA reads, requantizing each row.

    Args:
        table: GPU-visible uint8 ``[rows, D + D / 32]`` packed table.
        indices: CUDA int32/int64 ``[tokens, columns]`` row IDs.
        codes: Contiguous E4M3 ``[tokens, columns * D]`` output tensor.
        scales: Output scale tensor in ``scale_layout``.
        scale_layout: ``"canonical"`` uint8 ``[tokens, columns * D / 32]``
            or ``"packed"`` MN-major int32 ``[tokens, columns * D / 128]``
            words, as ``host_gather.mxfp8_row_gather`` describes.

    Returns:
        None. Writes gathered codes and scales into ``codes`` and ``scales``.
    """
    _launch_mxfp8_row_gather(
        table, indices, codes, scales, canonical=False, scale_layout=scale_layout
    )


@register_kernel(
    "embedding",
    "host_canonical_mxfp8_row_gather",
    name="triton_host_canonical_mxfp8_row_gather",
    solution="triton",
    capability=_CAPABILITY,
    signatures=_SIGNATURES,
    priority=Priority.PORTABLE,
)
def triton_host_canonical_mxfp8_row_gather(
    table: torch.Tensor,
    indices: torch.Tensor,
    codes: torch.Tensor,
    scales: torch.Tensor,
    *,
    scale_layout: str,
) -> None:
    """Gather pre-canonicalized packed MXFP8 rows via Triton UVA reads.

    Args:
        table: GPU-visible uint8 ``[rows, D + D / 32]`` canonicalized table.
        indices: CUDA int32/int64 ``[tokens, columns]`` row IDs.
        codes: Contiguous E4M3 ``[tokens, columns * D]`` output tensor.
        scales: Output scale tensor in ``scale_layout``.
        scale_layout: ``"canonical"`` uint8 ``[tokens, columns * D / 32]``
            or ``"packed"`` MN-major int32 ``[tokens, columns * D / 128]``
            words, as ``host_gather.mxfp8_row_gather`` describes.

    Returns:
        None. Writes gathered codes and scales into ``codes`` and ``scales``.
    """
    _launch_mxfp8_row_gather(
        table, indices, codes, scales, canonical=True, scale_layout=scale_layout
    )


@register_kernel(
    "embedding",
    "host_canonicalize_mxfp8_table",
    name="triton_host_canonicalize_mxfp8_table",
    solution="triton",
    capability=_CAPABILITY,
    signatures=_SIGNATURES,
    priority=Priority.PORTABLE,
)
def triton_host_canonicalize_mxfp8_table(
    table: torch.Tensor,
    start_row: int,
    end_row: int,
    device: torch.device,
) -> None:
    """Canonicalize packed MXFP8 table rows in place with Triton on GPU.

    Processes ``[start_row, end_row)`` in bounded row chunks so large host
    tables complete without long-running kernel timeouts.

    Args:
        table: GPU-visible uint8 ``[rows, D + D / 32]`` packed MXFP8 table.
        start_row: Inclusive first row index to canonicalize.
        end_row: Exclusive last row index to canonicalize.
        device: CUDA/ROCm device on which to launch the canonicalization kernel.

    Returns:
        None. Rewrites ``table[start_row:end_row]`` in place.
    """
    dim = table.shape[1] // 33 * 32
    block_dim = _next_power_of_2(dim)
    if start_row >= end_row:
        return
    table_ptr = current_platform().device_visible_data_ptr(table)
    table_stride = table.stride(0)
    with torch.cuda.device(device):
        for chunk_start in range(start_row, end_row, _CANONICALIZE_CHUNK_ROWS):
            chunk_end = min(chunk_start + _CANONICALIZE_CHUNK_ROWS, end_row)
            grid = (triton.cdiv(chunk_end - chunk_start, _ROWS_PER_PROGRAM),)
            _canonicalize_mxfp8_table_kernel[grid](
                table_ptr=table_ptr,
                start_row=chunk_start,
                end_row=chunk_end,
                table_stride=table_stride,
                dim=dim,
                block_dim=block_dim,
                rows_per_program=_ROWS_PER_PROGRAM,
            )


def _next_power_of_2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


@register_kernel(
    "embedding",
    "host_uint8_row_gather",
    name="triton_host_uint8_row_gather",
    solution="triton",
    capability=_CAPABILITY,
    signatures=_SIGNATURES,
    priority=Priority.PORTABLE,
)
def triton_host_uint8_row_gather(
    table: torch.Tensor,
    indices: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    flat = indices.reshape(-1)
    width = table.shape[1]
    table_bytes = table.view(torch.uint8)
    table_ptr = current_platform().device_visible_data_ptr(table_bytes)
    grid = (flat.numel(),)
    _host_uint8_row_gather_kernel[grid](
        table_ptr,
        flat,
        out.reshape(-1, width),
        table.shape[0],
        width,
        table_bytes.stride(0),
        width,
        INDEX_INT64=flat.dtype == torch.int64,
        BLOCK=_next_power_of_2(width),
    )
    return out
