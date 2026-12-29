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

"""Blackwell exact QSA score/top-k dispatch and bounded workspaces."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import torch
from cutlass import cute
from cutlass.cute.runtime import from_dlpack
from tokenspeed_kernel._cute_trace_cache import TraceCompiler
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.thirdparty.cute_dsl import _qsa_stream_topk
from tokenspeed_kernel.thirdparty.cute_dsl._qsa_stream_topk import (
    prefill,
    prefill_dense,
    prefill_overlap,
    prefill_split,
    selector,
    small,
)

_QUERY_GROUP = 8
_HEADS = 4
_HEAD_DIM = 128
_TOPK = 512
_PAGE_SIZE = 64
_MAX_CAPACITY = 2048 * _PAGE_SIZE
_compile_kernel = TraceCompiler(_qsa_stream_topk.__name__)
_COMPILED = {}
_WARMED = set()


_Algorithm = Literal["small", "split", "prefill", "dense", "overlap"]
_GroupLayout = Literal["aligned", "uniform", "ragged"]


@dataclass(frozen=True)
class StreamConfig:
    """Static kernel choices, including the logical dtype before DLPack conversion."""

    key_dtype: torch.dtype
    algorithm: _Algorithm
    splits: int
    keep: int
    compact_ids: bool
    linear_bins: bool
    partition_width: int
    group_layout: _GroupLayout
    query_group: int
    overlap_pipeline: tuple[int, int] | None


def _workspace_bytes(rows: int, config: StreamConfig) -> int:
    if config.algorithm == "split":
        return rows * config.splits * _TOPK * 8
    if config.algorithm != "small":
        return 0
    per_split = 64 * 4
    if config.keep:
        per_split += config.keep * (6 if config.compact_ids else 8)
        per_split += (64 // config.partition_width) * 4
    return rows * config.splits * per_split


def _overlap_pipeline(query_group: int, capacity: int) -> tuple[int, int]:
    """Return K stages and score entries per row for a static query tile."""
    if query_group == 4:
        return 4, 1120
    return (3, 784) if capacity >= 32768 else (2, 1120)


def _small_grid_config(
    rows: int,
    capacity: int,
    queries_per_request: int | None,
    group_layout: _GroupLayout,
) -> StreamConfig:
    """Choose a BF16 split or independent-row kernel before checking scratch."""
    if queries_per_request is not None and queries_per_request >= 8 and capacity > 8192:
        splits = 1 << (((capacity + 4095) // 4096) - 1).bit_length()
        return StreamConfig(
            key_dtype=torch.bfloat16,
            algorithm="split",
            splits=splits,
            keep=0,
            compact_ids=False,
            linear_bins=False,
            partition_width=64,
            group_layout=group_layout,
            query_group=_QUERY_GROUP,
            overlap_pipeline=None,
        )

    splits = 1 << (((capacity + 63) // 64) - 1).bit_length()
    keep = 0
    compact_ids = False
    linear_bins = False
    partition_width = 64
    if capacity == 4096 and 2 <= rows <= 8:
        linear_bins = True
    elif capacity == 8192:
        keep = 16
        if rows == 1:
            linear_bins = True
            partition_width = 32
    elif capacity > 8192:
        keep = 8
        compact_ids = rows <= 8
    return StreamConfig(
        key_dtype=torch.bfloat16,
        algorithm="small",
        splits=splits,
        keep=keep,
        compact_ids=compact_ids,
        linear_bins=linear_bins,
        partition_width=partition_width,
        group_layout="aligned",  # Independent rows need only one specialization.
        query_group=_QUERY_GROUP,
        overlap_pipeline=None,
    )


def _overlap_query_group(
    rows: int, queries_per_request: int | None, sm_count: int
) -> int:
    if queries_per_request is None:
        return _QUERY_GROUP
    # Four-query tiles double K lookahead. Use them when the extra CTAs fit
    # in the same SM waves as eight-query tiles (one CTA per SM either way).
    requests = rows // queries_per_request
    groups_of_eight = requests * ((queries_per_request + 7) // 8)
    waves_of_eight = (groups_of_eight + sm_count - 1) // sm_count
    groups_of_four = requests * ((queries_per_request + 3) // 4)
    return 4 if groups_of_four <= waves_of_eight * sm_count else 8


def _stream_config(
    rows: int,
    capacity: int,
    queries_per_request: int | None,
    max_partial_bytes: int,
    sm_count: int,
    key_dtype: torch.dtype,
) -> StreamConfig | None:
    """Select the same static geometry for warmup and live requests."""
    if rows < 1 or not 0 < capacity <= _MAX_CAPACITY:
        return None
    group_layout: _GroupLayout
    if queries_per_request is None:
        group_layout = "ragged"
    elif queries_per_request % _QUERY_GROUP == 0:
        group_layout = "aligned"
    else:
        group_layout = "uniform"

    # Only overlap supports E4M3. BF16 can also use scratch-backed kernels
    # on small grids or shorter pipelines on short page tables.
    if key_dtype is torch.bfloat16 and rows <= 128:
        config = _small_grid_config(rows, capacity, queries_per_request, group_layout)
        if _workspace_bytes(rows, config) <= max_partial_bytes:
            return config

    algorithm: _Algorithm
    query_group = _QUERY_GROUP
    overlap_pipeline = None
    if key_dtype is torch.float8_e4m3fn or capacity > 4096:
        algorithm = "overlap"
        query_group = _overlap_query_group(rows, queries_per_request, sm_count)
        overlap_pipeline = _overlap_pipeline(query_group, capacity)
    else:
        algorithm = "prefill" if capacity <= 2048 else "dense"
    return StreamConfig(
        key_dtype=key_dtype,
        algorithm=algorithm,
        splits=1,
        keep=0,
        compact_ids=False,
        linear_bins=False,
        partition_width=64,
        group_layout=group_layout,
        query_group=query_group,
        overlap_pipeline=overlap_pipeline,
    )


def _meta(tensor: torch.Tensor, leading_dim: int) -> cute.Tensor:
    return from_dlpack(tensor, assumed_align=16).mark_layout_dynamic(
        leading_dim=leading_dim
    )


def _compile(
    query,
    keys,
    page_table,
    request_indices,
    complete_blocks,
    selected,
    scratch,
    queries_per_request: int | None,
    config: StreamConfig,
    enable_pdl: bool,
):
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    options = "--enable-tvm-ffi --opt-level 3"
    if config.algorithm == "small":
        if config.keep:
            score_op = small.GuardScore(
                config.splits,
                64,
                enable_pdl,
                config.keep,
                config.compact_ids,
                config.partition_width,
            )
            merge_op = small.GuardMerge(
                config.splits,
                64,
                enable_pdl,
                config.keep,
                config.compact_ids,
                config.linear_bins,
                config.partition_width,
            )
        else:
            score_op = small.WarpScore(config.splits, 64, enable_pdl)
            merge_op = selector.Merge32(
                config.splits,
                64,
                enable_pdl,
                config.linear_bins,
            )
        score = _compile_kernel(
            score_op,
            _meta(query, 2),
            _meta(keys, 2),
            _meta(page_table, 1),
            _meta(request_indices, 0),
            _meta(complete_blocks, 0),
            *(_meta(t, 1) for t in scratch),
            int(query.stride(0)),
            int(query.stride(1)),
            stream,
            options=options,
        )
        merge = _compile_kernel(
            merge_op,
            *(_meta(t, 1) for t in scratch),
            _meta(complete_blocks, 0),
            _meta(selected, 1),
            int(page_table.shape[1] * _PAGE_SIZE),
            stream,
            options=options,
        )
        return score, merge
    if config.algorithm == "split":
        op = prefill_split.SplitPrefillTopK(
            enable_pdl, config.splits, config.group_layout
        )
        target = scratch[0]
    else:
        if config.algorithm == "prefill":
            op = prefill.PrefillTopK(enable_pdl, config.group_layout)
        elif config.algorithm == "dense":
            op = prefill_dense.DensePrefillTopK(
                enable_pdl,
                1,
                config.group_layout,
            )
        else:
            assert config.overlap_pipeline is not None
            k_stages, stream_tile = config.overlap_pipeline
            op = prefill_overlap.OverlapPrefillTopK(
                enable_pdl,
                config.group_layout,
                config.query_group,
                k_stages,
                stream_tile,
                fp8=config.key_dtype is torch.float8_e4m3fn,
            )
        target = selected
    score = _compile_kernel(
        op,
        _meta(query, 2),
        _meta(keys, 2),
        _meta(page_table, 1),
        _meta(request_indices, 0),
        _meta(complete_blocks, 0),
        _meta(target, 1),
        int(query.stride(0)),
        int(query.stride(1)),
        int(queries_per_request or 0),
        _PAGE_SIZE,
        stream,
        options=options,
    )
    if config.algorithm == "split":
        merge = _compile_kernel(
            selector.PackedMerge(config.splits, _TOPK, enable_pdl),
            _meta(target, 1),
            _meta(complete_blocks, 0),
            _meta(selected, 1),
            int(page_table.shape[1] * _PAGE_SIZE),
            stream,
            options=options,
        )
        return score, merge
    return (score,)


def _get_compiled(
    query,
    keys,
    page_table,
    request_indices,
    complete_blocks,
    selected,
    scratch,
    queries_per_request,
    config,
    enable_pdl,
):
    """Cache one static geometry for both startup and serving calls."""
    key = (query.device.index, request_indices.dtype, enable_pdl, config)
    compiled = _COMPILED.get(key)
    if compiled is None:
        compiled = _compile(
            query,
            keys,
            page_table,
            request_indices,
            complete_blocks,
            selected,
            scratch,
            queries_per_request,
            config,
            enable_pdl,
        )
        _COMPILED[key] = compiled
    return compiled


def _warmup_configs(
    max_capacity: int, max_partial_bytes: int, sm_count: int, key_dtype: torch.dtype
) -> dict[StreamConfig, tuple[int, int, int | None]]:
    """Map each reachable specialization to one bounded sample shape."""
    capacities = {max_capacity}
    capacity = _PAGE_SIZE
    while capacity <= max_capacity:
        capacities.add(capacity)
        if capacity > _PAGE_SIZE:
            # Exact-capacity tactics can differ from the bucket interior.
            capacities.add(capacity - _PAGE_SIZE)
        capacity *= 2
    configurations = {}
    # Cover the BF16 row policies: singleton, both ends of 2..8,
    # the first row above 8, and the small-grid limit 128. Above that limit,
    # cover both aligned and partial query groups. Try ragged and
    # whole-request ownership for each row count. Width eight also covers
    # aligned four-query tiles when both halves fit in one SM wave.
    for capacity in sorted(capacities):
        for rows in (1, 2, 8, 9, 128, 135, 136):
            for width in (None, 1, 8, rows):
                if width is not None and rows % width:
                    continue
                config = _stream_config(
                    rows,
                    capacity,
                    width,
                    max_partial_bytes,
                    sm_count,
                    key_dtype,
                )
                if config is None:
                    continue
                shape = (rows, capacity, width)
                configurations.setdefault(config, shape)
                if config.query_group == 4 and width is not None and width > 4:
                    # Larger grids can require eight-query tiles. Warm them
                    # with the same bounded inputs, forcing only the tile size.
                    wide = replace(
                        config,
                        query_group=8,
                        overlap_pipeline=_overlap_pipeline(8, capacity),
                    )
                    configurations.setdefault(wide, shape)
    return configurations


def warmup(
    query, keys, request_indices, *, max_capacity, max_partial_bytes, enable_pdl
):
    """Warm algorithm/capacity buckets without reading request-owned cache rows.

    Args:
        query: BF16 query prototype supplying the CUDA device.
        keys: Existing compressed key cache, unchanged by warmup.
        request_indices: Prototype supplying the request-index dtype.
        max_capacity: Maximum compressed-block capacity; capped at 131072.
        max_partial_bytes: Caller budget for selection scratch.
        enable_pdl: Programmatic dependent launch setting to compile.

    Returns:
        None. Compiled configurations remain cached for subsequent calls.
    """
    max_capacity = min(max_capacity, _MAX_CAPACITY)
    key = (
        query.device.index,
        request_indices.dtype,
        keys.dtype,
        max_capacity,
        max_partial_bytes,
        enable_pdl,
    )
    if key in _WARMED:
        return
    sample = query.new_zeros((136, _HEADS, _HEAD_DIM))
    table = torch.zeros(
        (1, max_capacity // _PAGE_SIZE),
        dtype=torch.int32,
        device=query.device,
    )
    requests = request_indices.new_zeros(136)
    complete = requests.new_zeros(136, dtype=torch.int32)
    _validate_inputs(sample, keys, table, requests, complete, _PAGE_SIZE, _TOPK, None)
    configurations = _warmup_configs(
        max_capacity, max_partial_bytes, current_platform().sm_count, keys.dtype
    )
    for config, (rows, capacity, width) in configurations.items():
        _launch(
            sample[:rows],
            keys,
            table[:, : capacity // _PAGE_SIZE],
            requests[:rows],
            complete[:rows],
            queries_per_request=width,
            config=config,
            enable_pdl=enable_pdl,
        )
    _WARMED.add(key)


def _validate_inputs(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    page_table: torch.Tensor,
    request_indices: torch.Tensor,
    complete_blocks: torch.Tensor,
    page_size: int,
    block_topk: int,
    queries_per_request: int | None,
) -> None:
    if query.ndim != 3 or key_cache.ndim != 3:
        raise ValueError(
            "CuTe QSA stream kernel expects rank-three Q/K tensors",
        )
    if page_table.ndim != 2:
        raise ValueError("CuTe QSA stream kernel expects a rank-two page table")
    rows = query.shape[0]
    if request_indices.shape != (rows,) or complete_blocks.shape != (rows,):
        raise ValueError("CuTe QSA stream metadata must have one entry per row")
    tensors = (query, key_cache, page_table, request_indices, complete_blocks)
    same_device = all(tensor.device == query.device for tensor in tensors)
    if not query.is_cuda or not same_device:
        raise ValueError("CuTe QSA stream tensors must share one CUDA device")
    if block_topk != _TOPK or page_size != _PAGE_SIZE:
        raise ValueError(
            "CuTe QSA stream kernel requires page_size=64 and topk=512",
        )
    if queries_per_request is not None and (
        queries_per_request < 1 or rows % queries_per_request
    ):
        raise ValueError(
            "QSA queries_per_request must be positive and divide rows",
        )
    if query.shape[1:] != (_HEADS, _HEAD_DIM):
        raise ValueError("CuTe QSA stream kernel requires H=4 and D=128")
    if (
        key_cache.shape[0] < _PAGE_SIZE
        or key_cache.shape[0] % _PAGE_SIZE
        or key_cache.shape[1:] != (1, _HEAD_DIM)
    ):
        raise ValueError(
            "CuTe QSA stream kernel requires K shape [slots, 1, 128]",
        )
    # Slot ids and TMA row coordinates stay int32; derived offsets are int64.
    if key_cache.shape[0] >= 2**31:
        raise ValueError(
            "CuTe QSA stream kernel requires fewer than 2**31 K slots",
        )
    if query.dtype is not torch.bfloat16 or key_cache.dtype not in (
        torch.bfloat16,
        torch.float8_e4m3fn,
    ):
        raise TypeError("CuTe QSA stream kernel requires BF16 Q and BF16 or E4M3 K")
    if page_table.dtype is not torch.int32:
        raise TypeError("CuTe QSA stream kernel requires an int32 page table")
    if request_indices.dtype not in (torch.int32, torch.int64):
        raise TypeError(
            "CuTe QSA stream kernel requires int32 or int64 request ids",
        )
    if complete_blocks.dtype is not torch.int32:
        raise TypeError(
            "CuTe QSA stream kernel requires int32 complete-block counts",
        )
    if query.stride(2) != 1 or query.stride(0) % 8 or query.stride(1) % 8:
        raise ValueError(
            "CuTe QSA stream query vectors must be 16-byte aligned",
        )
    if query.data_ptr() % 16:
        raise ValueError(
            "CuTe QSA stream query storage must be 16-byte aligned",
        )
    if not key_cache.is_contiguous() or key_cache.data_ptr() % 16:
        raise ValueError(
            "CuTe QSA stream key cache must be contiguous and aligned",
        )
    if (
        page_table.stride(1) != 1
        or page_table.stride(0) < page_table.shape[1]
        or page_table.data_ptr() % 16
    ):
        raise ValueError(
            "CuTe QSA page-table columns must be contiguous and aligned",
        )
    if not all(
        tensor.is_contiguous() and tensor.data_ptr() % 16 == 0
        for tensor in (request_indices, complete_blocks)
    ):
        raise ValueError(
            "CuTe QSA stream metadata must be contiguous and aligned",
        )


def _launch(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    page_table: torch.Tensor,
    request_indices: torch.Tensor,
    complete_blocks: torch.Tensor,
    *,
    queries_per_request: int | None,
    config: StreamConfig,
    enable_pdl: bool,
) -> torch.Tensor:
    """Run one selected configuration for either warmup or serving."""
    rows = query.shape[0]
    selected = torch.empty(
        (rows, _TOPK),
        dtype=torch.int32,
        device=query.device,
    )
    scratch = []
    if config.algorithm == "split":
        scratch.append(
            torch.empty(
                (rows, config.splits * _TOPK),
                dtype=torch.int64,
                device=query.device,
            )
        )
    elif config.algorithm == "small":
        scratch.append(
            torch.empty(
                (rows, config.splits * 64),
                dtype=torch.uint32,
                device=query.device,
            )
        )
        if config.keep:
            dtype = torch.uint32 if config.compact_ids else torch.int64
            candidates = torch.empty(
                (rows, config.splits * config.keep),
                dtype=dtype,
                device=query.device,
            )
            # Packed candidates already carry ids; their unused id argument
            # aliases the same tensor and does not require another allocation.
            candidate_ids = (
                torch.empty_like(candidates, dtype=torch.uint16)
                if config.compact_ids
                else candidates
            )
            discarded = torch.empty(
                (rows, config.splits * (64 // config.partition_width)),
                dtype=torch.uint32,
                device=query.device,
            )
            scratch.extend((candidates, candidate_ids, discarded))

    # Only Q needs conversion. Byte views let DLPack transport E4M3 while
    # the compiler and its cache retain the logical dtype in config.
    if config.key_dtype is torch.float8_e4m3fn:
        query = query.to(config.key_dtype).view(torch.uint8)
        key_cache = key_cache.view(torch.uint8)
    compiled = _get_compiled(
        query,
        key_cache,
        page_table,
        request_indices,
        complete_blocks,
        selected,
        scratch,
        queries_per_request,
        config,
        enable_pdl,
    )
    target = [selected] if not scratch else scratch
    group_width = int(queries_per_request or 0)
    group_args = [] if config.algorithm == "small" else [group_width]
    compiled[0](
        query,
        key_cache,
        page_table,
        request_indices,
        complete_blocks,
        *target,
        int(query.stride(0)),
        int(query.stride(1)),
        *group_args,
    )
    if len(compiled) > 1:
        compiled[1](
            *scratch, complete_blocks, selected, int(page_table.shape[1] * _PAGE_SIZE)
        )
    return selected


def kernel(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    page_table: torch.Tensor,
    request_indices: torch.Tensor,
    complete_blocks: torch.Tensor,
    *,
    page_size: int,
    block_topk: int,
    queries_per_request: int | None,
    max_partial_bytes: int,
    enable_pdl: bool,
) -> torch.Tensor:
    """Select exact top-512 compressed blocks on Blackwell.

    Args:
        query: Aligned BF16 queries shaped ``[rows, 4, 128]``.
        key_cache: Contiguous BF16 or E4M3 keys shaped ``[slots, 1, 128]`` with
            complete 64-slot physical pages and fewer than ``2**31`` slots.
        page_table: Aligned int32 physical pages shaped ``[requests, pages]``
            with contiguous columns and a runtime row stride; at most 2048
            pages per request, including speculative context padding.
        request_indices: Contiguous int32 or int64 request id per query row.
        complete_blocks: Contiguous int32 valid compressed-block count per row.
            Counts are clamped to the page-table capacity on the device.
        page_size: Compressed blocks per page; must be 64.
        block_topk: Selected blocks per row; must be 512.
        queries_per_request: Uniform consecutive query-run width, or ``None``
            for ragged rows. Groups stop at request boundaries and mask tails.
        max_partial_bytes: Budget for global scratch, excluding the output.
            Grouped streaming needs none; split scoring respects this budget.
        enable_pdl: Explicit programmatic dependent launch ordering.

    Returns:
        Int32 logical block ids shaped ``[rows, 512]``, padded with ``-1``.
        Output order and equal-score block order are unspecified.
    """

    _validate_inputs(
        query,
        key_cache,
        page_table,
        request_indices,
        complete_blocks,
        page_size,
        block_topk,
        queries_per_request,
    )
    rows = query.shape[0]
    if rows == 0:
        return torch.empty((0, _TOPK), dtype=torch.int32, device=query.device)
    capacity = page_table.shape[1] * page_size
    config = _stream_config(
        rows,
        capacity,
        queries_per_request,
        max_partial_bytes,
        current_platform().sm_count,
        key_cache.dtype,
    )
    if config is None:
        raise ValueError(
            "Unsupported CuTe QSA layout or insufficient workspace budget",
        )
    return _launch(
        query,
        key_cache,
        page_table,
        request_indices,
        complete_blocks,
        queries_per_request=queries_per_request,
        config=config,
        enable_pdl=enable_pdl,
    )
