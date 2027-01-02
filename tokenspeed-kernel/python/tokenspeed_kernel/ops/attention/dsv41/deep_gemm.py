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

"""Bounded packed CSA2 scoring and DeepSelect through existing TS integrations."""

import os
from functools import lru_cache

import torch
from tokenspeed_kernel._optional import has_optional_package
from tokenspeed_kernel.ops.attention.dsa.gvr_topk import (
    gvr_row_decode_topk,
    has_gvr_topk,
)
from tokenspeed_kernel.ops.attention.dsv41._deep_gemm.indexer import (
    _mxfp4_cache_view,
    _sparse_candidate_logits,
    _sparse_geometry,
    block_max_from_logits,
    clean_logits_and_block_max,
    gather_index_pages_with_invalid_flag,
)
from tokenspeed_kernel.ops.attention.dsv41._inputs import (
    IndexQueryInput,
    PreparedIndexQuery,
)
from tokenspeed_kernel.ops.attention.dsv41._metadata import (
    DeferredCandidateExtraction,
    IndexGeometry,
    current_deferred_candidate_extraction,
    index_logit_rows,
)
from tokenspeed_kernel.ops.attention.dsv41._triton.rope import (
    triton_dsv41_index_query_rope_quant,
)
from tokenspeed_kernel.ops.attention.dsv41.cute_dsl import (
    sparse_index_scores,
    sparse_index_scores_supported,
)
from tokenspeed_kernel.ops.attention.dsv41.deep_select import (
    _candidate_picks,
    _native_indices,
    _prepared_picks,
    _topk_picks,
)
from tokenspeed_kernel.ops.attention.dsv41.triton import (
    _LAYOUTS,
    _finish_topk,
    _index_topk_outputs,
    block_maxima_with_lengths,
    candidate_scores,
    clean_block_maxima,
    clean_logits,
    clean_logits_for_selection,
    dense_ranges,
    finish_write_candidates,
    finish_write_selection,
    mask_invalid_pages,
    mask_invalid_table_pages,
    pack_index_inputs,
    prepare_native_block_scores,
    quantize_index_queries,
    safe_metadata,
    safe_metadata_with_invalid_flag,
)
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
    pdl_enabled,
    prepare_cuda_toolkit_env,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature
from tokenspeed_kernel.thirdparty.deep_select import deep_select_alignment

platform = current_platform()

if platform.is_ascend_950 and has_optional_package("tile_kernels"):
    from tokenspeed_kernel.thirdparty.ascend.paged_history import (
        ascend_tile_load_global_histories,
    )
    from tokenspeed_kernel.thirdparty.ascend.swa_prefill import (
        ascend_swa_decode,
        ascend_swa_prefill,
    )
    from tokenspeed_kernel.thirdparty.ascend.tile_kernels import (
        ascend_tile_index_query_rope_quant,
    )

    register_kernel(
        "attention",
        "dsv41_swa_prefill_rows",
        name="ascend_tile_swa_prefill_rows",
        solution="tile_kernels",
        capability=CapabilityRequirement(vendors=frozenset({"ascend"})),
        signatures=[format_signature(x=dense_tensor_format(torch.bfloat16))],
        traits={"simd_input": frozenset({True})},
        priority=Priority.SPECIALIZED,
    )(ascend_swa_prefill)

    register_kernel(
        "attention",
        "dsv41_swa_decode_rows",
        name="ascend_tile_swa_decode_rows",
        solution="tile_kernels",
        capability=CapabilityRequirement(vendors=frozenset({"ascend"})),
        signatures=[format_signature(x=dense_tensor_format(torch.bfloat16))],
        traits={"simd_input": frozenset({True})},
        priority=Priority.SPECIALIZED,
    )(ascend_swa_decode)

    register_kernel(
        "attention",
        "dsv41_load_global_histories",
        name="ascend_tile_load_global_histories",
        solution="tile_kernels",
        capability=CapabilityRequirement(vendors=frozenset({"ascend"})),
        signatures=[format_signature(x=dense_tensor_format(torch.uint8))],
        traits={"compact_page": frozenset({True})},
        priority=Priority.SPECIALIZED,
    )(ascend_tile_load_global_histories)

    register_kernel(
        "attention",
        "dsv41_index_query_rope_quant",
        name="ascend_tile_index_query_rope_quant",
        solution="tile_kernels",
        capability=CapabilityRequirement(vendors=frozenset({"ascend"})),
        signatures=[format_signature(x=dense_tensor_format(torch.bfloat16))],
        priority=Priority.SPECIALIZED,
    )(ascend_tile_index_query_rope_quant)


if (
    platform.is_ascend_950
    and has_optional_package("deep_gemm")
    and has_optional_package("tile_kernels")
):
    from tokenspeed_kernel.ops.attention.dsv41._deep_gemm.ascend import (
        ascend_deep_gemm_dsv41_index_topk,
    )

    register_kernel(
        "attention",
        "dsv41_index_topk",
        name="ascend_deep_gemm_dsv41_index_topk",
        solution="deep_gemm",
        capability=CapabilityRequirement(vendors=frozenset({"ascend"})),
        signatures=frozenset({format_signature(x=dense_tensor_format(torch.bfloat16))}),
        priority=Priority.SPECIALIZED,
        traits={
            "supports_selection_slots": frozenset({True}),
            "writes_dense_prefill_slots": frozenset({True}),
            "index_query_input_heads": frozenset(range(4, 65, 4)),
            "index_k_format": frozenset({"mxfp4"}),
            "index_shards": frozenset({1}),
            "index_heads": frozenset(range(4, 65, 4)),
        },
    )(ascend_deep_gemm_dsv41_index_topk)

if platform.is_blackwell and has_optional_package("deep_gemm"):
    prepare_cuda_toolkit_env()
    import deep_gemm

if platform.is_hopper:
    prepare_cuda_toolkit_env()
    if has_optional_package("deep_gemm"):
        import deep_gemm

    # The selector compiles with nvidia-cutlass-dsl, a CUDA-only dependency.
    from tokenspeed_kernel.ops.attention.dsa._cute_dsl import deep_select as row_select


def _warmup_fp8_fp4_mqa_logits(
    *,
    num_heads: int,
    index_head_dim: int,
    device: torch.device,
    max_kv_len: int,
    weights_dtype: torch.dtype,
    logits_dtype: torch.dtype,
) -> None:
    """Pre-compile the ragged prefill sparse-indexer kernel."""
    head_dim_bytes = index_head_dim // 2
    for num_tokens, scheduled in ((1, False), (256, True)):
        q_vals = torch.zeros(
            num_tokens, num_heads, head_dim_bytes, dtype=torch.uint8, device=device
        ).view(torch.int8)
        q_scales = torch.zeros(num_tokens, num_heads, dtype=torch.int32, device=device)
        k_vals = torch.zeros(
            max_kv_len, head_dim_bytes, dtype=torch.uint8, device=device
        ).view(torch.int8)
        k_scales = torch.zeros(max_kv_len, dtype=torch.int32, device=device)
        weights = torch.ones(num_tokens, num_heads, dtype=weights_dtype, device=device)
        cu_start = torch.zeros(num_tokens, dtype=torch.int32, device=device)
        cu_end = torch.full((num_tokens,), max_kv_len, dtype=torch.int32, device=device)

        schedule = (
            deep_gemm.get_mqa_logits_metadata(cu_start, cu_end, max_kv_len, num_heads)
            if scheduled
            else None
        )
        deep_gemm.fp8_fp4_mqa_logits(
            q=(q_vals, q_scales),
            kv=(k_vals, k_scales),
            weights=weights,
            cu_seq_len_k_start=cu_start,
            cu_seq_len_k_end=cu_end,
            max_seqlen_k=max_kv_len,
            logits_dtype=logits_dtype,
            schedule_meta=schedule,
        )


def _warmup_fp8_fp4_paged_mqa_logits(
    *,
    num_heads: int,
    index_head_dim: int,
    cache_block_size: int,
    max_decode_tokens: int,
    device: torch.device,
    weights_dtype: torch.dtype,
    logits_dtype: torch.dtype,
) -> None:
    """Pre-compile paged decode indexer and schedule-metadata kernels."""
    head_dim_bytes = index_head_dim // 2
    row_bytes = head_dim_bytes + 4
    num_sms = deep_gemm.get_num_sms()
    top_bucket = max(32, ((max_decode_tokens + 31) // 32) * 32)

    for num_tokens in range(32, top_bucket + 1, 32):
        num_blocks = max(1, num_tokens)
        q_values = torch.zeros(
            num_tokens, num_heads, head_dim_bytes, dtype=torch.uint8, device=device
        )
        q_scales = torch.zeros(num_tokens, num_heads, dtype=torch.int32, device=device)
        cache_2d = torch.zeros(
            num_blocks, cache_block_size * row_bytes, dtype=torch.uint8, device=device
        )
        kv_cache = torch.as_strided(
            cache_2d,
            (num_blocks, cache_block_size, 1, row_bytes),
            (cache_2d.stride(0), row_bytes, row_bytes, 1),
        )
        weights = torch.ones(num_tokens, num_heads, dtype=weights_dtype, device=device)
        context_lens = torch.full(
            (num_tokens, 1), cache_block_size, dtype=torch.int32, device=device
        )
        rows = torch.arange(num_tokens, dtype=torch.int32, device=device)
        # Compile both independent rows and request-grouped verify rows before
        # capture. Blackwell scores one query row per request entry and takes
        # the request of every row through ``indices``; rows of one group share
        # a physical history table. The group density is only a sample.
        for indices in (rows, rows // 4):
            block_table = indices.view(num_tokens, 1)
            schedule_meta = deep_gemm.get_paged_mqa_logits_metadata(
                context_lens, cache_block_size, num_sms, indices=indices
            )
            deep_gemm.fp8_fp4_paged_mqa_logits(
                q=(q_values.view(torch.int8).unsqueeze(1), q_scales.unsqueeze(1)),
                kv_cache=kv_cache,
                weights=weights,
                context_lens=context_lens,
                block_table=block_table,
                schedule_meta=schedule_meta,
                max_context_len=cache_block_size,
                logits_dtype=logits_dtype,
                indices=indices,
            )
    torch.cuda.synchronize()


def warmup_mqa_logits(
    *,
    num_heads: int,
    index_head_dim: int,
    cache_block_size: int,
    max_decode_tokens: int,
    device: torch.device,
    weights_dtype: torch.dtype,
    logits_dtype: torch.dtype,
) -> None:
    """Compile packed MQA scoring and paged metadata kernels before capture."""
    _warmup_fp8_fp4_mqa_logits(
        num_heads=num_heads,
        index_head_dim=index_head_dim,
        device=device,
        max_kv_len=4096,
        weights_dtype=weights_dtype,
        logits_dtype=logits_dtype,
    )
    _warmup_fp8_fp4_paged_mqa_logits(
        num_heads=num_heads,
        index_head_dim=index_head_dim,
        cache_block_size=cache_block_size,
        max_decode_tokens=max_decode_tokens,
        device=device,
        weights_dtype=weights_dtype,
        logits_dtype=logits_dtype,
    )


@lru_cache(maxsize=1)
def is_native_indexer_available() -> bool:
    """Whether the current platform supports packed DeepGEMM MQA scoring."""
    return platform.is_blackwell and has_optional_package("deep_gemm")


@lru_cache(maxsize=1)
def _full_mqa_weights_dtype() -> torch.dtype:
    # On Blackwell the head weights select the reduction precision.
    value = os.environ.get("TOKENSPEED_DSV41_MQA_REDUCE_DTYPE", "float32")
    if value == "float32":
        return torch.float32
    if value == "bfloat16":
        return torch.bfloat16
    raise ValueError(
        f"TOKENSPEED_DSV41_MQA_REDUCE_DTYPE must be float32 or bfloat16, got {value!r}"
    )


def mqa_weights_dtype(*, sparse: bool) -> torch.dtype:
    """Return the head-weight dtype for native sparse or Full MQA scoring."""
    return torch.bfloat16 if sparse else _full_mqa_weights_dtype()


@lru_cache(maxsize=32)
def _warmup_indexer(
    heads: int, device: torch.device, enable_pdl: bool, weights_dtype: torch.dtype
) -> None:
    """Compile packed MQA kernels before capture; retain no tensors."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Warm up packed indexer kernels before graph capture")
    deep_gemm.set_pdl(enable_pdl)
    warmup_mqa_logits(
        num_heads=heads,
        index_head_dim=128,
        cache_block_size=64,
        max_decode_tokens=32,
        device=device,
        weights_dtype=weights_dtype,
        logits_dtype=torch.bfloat16,
    )


def _api_for(heads, device):
    enabled = pdl_enabled()
    _warmup_indexer(heads, device, enabled, _full_mqa_weights_dtype())
    if deep_gemm.get_pdl() != enabled:
        deep_gemm.set_pdl(enabled)
    return deep_gemm


def _api(queries):
    return _api_for(queries[0].shape[1], queries[0].device)


def _padded_rows(logits, alignment):
    """View DeepGEMM's rows at the cleaned copy's padded width when they hold it.

    The cleaned copy is ``alignment``-element padded; DeepGEMM pads each row
    further (to 1024 bytes). Columns past the logits are never read: consumers
    stop at each row's end, which is within the logits.
    """
    rows, columns = logits.shape
    width = (columns + alignment - 1) // alignment * alignment
    needed = logits.storage_offset() + (rows - 1) * logits.stride(0) + width
    if (
        width == columns
        or width > logits.stride(0)
        or needed * logits.element_size() > logits.untyped_storage().nbytes()
    ):
        return logits
    return logits.as_strided((rows, width), (logits.stride(0), 1))


def _paged_geometry(
    api,
    cache,
    block_table,
    valid_lengths,
    capacity,
    page_size,
    index_metadata,
    tile_begin,
    tile_end,
):
    """Sanitized table, lengths, context lengths, schedule and request ids of a tile.

    Built once per index_metadata for each (tile, page count, capacity, page
    size, SM count) and reused by later calls, also from other streams;
    prepare_index_topk builds it ahead with the same arguments.
    """
    # Native TMA loads have no page upper-bound mask. Sanitize a scratch table
    # before launching, leaving the scheduler's LCM tables unchanged.
    key = (tile_begin, tile_end, cache.shape[0], capacity, page_size, api.get_num_sms())
    geometry = index_metadata.paged.get(key) if index_metadata is not None else None
    if geometry is not None:
        return geometry.acquire()
    table, lengths, has_invalid = safe_metadata_with_invalid_flag(
        block_table, valid_lengths, cache.shape[0], capacity, page_size
    )
    context_lens = lengths[:, None]
    request_indices = (
        index_metadata.source.acquire()[2] if index_metadata is not None else None
    )
    if request_indices is None:
        # Blackwell schedules one query row per request entry: without a
        # grouping every row is its own request.
        indices = torch.arange(lengths.numel(), device=cache.device, dtype=torch.int32)
    else:
        # Padding must not end an active request's run with a zero length:
        # the native scheduler sizes shared KV work from the run's last row.
        padding_start = torch.iinfo(torch.int32).min
        indices = torch.where(
            lengths > 0,
            request_indices[tile_begin:tile_end],
            torch.arange(
                padding_start,
                padding_start + lengths.numel(),
                device=cache.device,
                dtype=torch.int32,
            ),
        )
    schedule = api.get_paged_mqa_logits_metadata(
        context_lens, page_size, api.get_num_sms(), indices=indices
    )
    if index_metadata is not None:
        index_metadata.paged[key] = IndexGeometry(
            (table, lengths, context_lens, schedule, indices, has_invalid)
        )
    return table, lengths, context_lens, schedule, indices, has_invalid


def _paged_scores(
    queries,
    cache,
    weights,
    block_table,
    valid_lengths,
    capacity,
    page_size,
    index_metadata,
    tile_begin,
    tile_end,
    prepare_blocks,
):
    if cache.stride(0) >= 2**31 or cache.stride(0) % 16 or cache.data_ptr() % 16:
        raise ValueError(
            "DeepGEMM packed pages require aligned sub-2GiB strides; use the portable solution"
        )
    if queries[0].shape[0] == 0:
        return (
            torch.zeros((0, capacity), dtype=torch.bfloat16, device=cache.device),
            valid_lengths,
            None,
        )
    api = _api(queries)
    table, lengths, context_lens, schedule, indices, has_invalid = _paged_geometry(
        api,
        cache,
        block_table,
        valid_lengths,
        capacity,
        page_size,
        index_metadata,
        tile_begin,
        tile_end,
    )
    logits = api.fp8_fp4_paged_mqa_logits(
        q=(
            queries[0].contiguous().view(torch.int8).unsqueeze(1),
            queries[1].contiguous().unsqueeze(1),
        ),
        kv_cache=_mxfp4_cache_view(cache, page_size),
        weights=weights.contiguous(),
        context_lens=context_lens,
        block_table=table,
        schedule_meta=schedule,
        max_context_len=capacity,
        logits_dtype=torch.bfloat16,
        indices=indices,
    )
    input_alignment = deep_select_alignment()[0]
    alignment = input_alignment // logits.element_size()
    aligned_native = logits.stride(0) * logits.element_size() % input_alignment == 0
    if prepare_blocks:
        if aligned_native:
            # Reuse DeepGEMM's aligned rows read-only for block maxima after
            # flagging live holes in place, avoiding a full cleaned copy.
            mask_invalid_table_pages(
                logits, lengths, block_table, cache.shape[0], page_size, has_invalid
            )
            block_scores, block_ends = block_max_from_logits(
                logits, lengths, capacity, input_alignment
            )
            return _padded_rows(logits, alignment), lengths, (block_scores, block_ends)
        cleaned, block_scores, block_ends = clean_logits_and_block_max(
            logits,
            lengths,
            block_table,
            cache.shape[0],
            capacity,
            page_size,
            input_alignment,
        )
        return cleaned, lengths, (block_scores, block_ends)
    if aligned_native:
        # DeepSelect borrows rows whose stride meets its alignment and reads
        # [0, end); the block and candidate gathers mask at end too. Native
        # rows are unspecified past the context, as the cleaned copy is past
        # its last live tile, so only holes before end need -inf.
        mask_invalid_table_pages(
            logits, lengths, block_table, cache.shape[0], page_size, has_invalid
        )
        return _padded_rows(logits, alignment), lengths, None
    return (
        clean_logits_for_selection(
            logits,
            lengths,
            block_table,
            cache.shape[0],
            capacity,
            page_size,
            alignment,
        ),
        lengths,
        None,
    )


def _pack_index_keys(cache, page_table, history_rows, index_metadata=None):
    """Gather each request history once into one packed key buffer.

    history_rows gives the consecutive query rows sharing one history. Returns
    ``((keys, scales), pages, starts, has_invalid)`` for all histories back to
    back, where ``has_invalid`` is a 0D int32 device flag set to 1 if any
    gathered history page lies outside ``[0, cache.shape[0])``.
    Run boundaries reach the device through one pinned upload, or as host
    slices and fills under CUDA graph capture; neither waits for the stream,
    and geometry is cached within a shared IndexMetadata.
    """
    page_size = 64
    columns = page_table.shape[1]
    span = columns * page_size
    device = page_table.device
    entry = None if index_metadata is None else index_metadata.dense.get(columns)
    if entry is None:
        runs = len(history_rows)
        if runs == 1:
            pages = page_table[0]
            starts = torch.zeros(page_table.shape[0], dtype=torch.int32, device=device)
        else:
            first_rows = []
            first = 0
            for count in history_rows:
                first_rows.append(first)
                first += count
            if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
                # Captured copies would re-read the host buffer on replay.
                starts = torch.empty(
                    page_table.shape[0], dtype=torch.int32, device=device
                )
                for run, (row, count) in enumerate(
                    zip(first_rows, history_rows, strict=True)
                ):
                    starts[row : row + count].fill_(run * span)
                pages = torch.cat([page_table[row : row + 1] for row in first_rows])
                pages = pages.reshape(-1)
            else:
                host = torch.tensor(
                    first_rows + list(history_rows),
                    dtype=torch.int64,
                    pin_memory=device.type == "cuda",
                ).to(device, non_blocking=True)
                pages = page_table.index_select(0, host[:runs]).reshape(-1)
                starts = torch.repeat_interleave(
                    torch.arange(
                        0, runs * span, span, dtype=torch.int32, device=device
                    ),
                    host[runs:],
                    output_size=page_table.shape[0],
                )
        if index_metadata is not None:
            index_metadata.dense[columns] = IndexGeometry((pages, starts))
    else:
        pages, starts = entry.acquire()
    data, scales, has_invalid = gather_index_pages_with_invalid_flag(
        cache, pages, page_size
    )
    return (data, scales), pages, starts, has_invalid


def _dense_schedule(api, starts, ends, packed_rows, capacity, heads):
    """Use a range schedule when the KV work can repay the scan overhead."""
    # Packed histories vary more in length and benefit at shorter widths.
    min_columns = 131_072 if packed_rows == capacity else 16_384
    if capacity < min_columns:
        return None

    # DeepGEMM scans two int32 prefixes per 128-head block and eight warp sums.
    block_q = 128 // heads
    blocks = (starts.numel() + block_q - 1) // block_q
    shared_bytes = (2 * blocks + 8) * 4
    if (
        shared_bytes
        > torch.cuda.get_device_properties(starts.device).shared_memory_per_block_optin
    ):
        return None
    # The uint32 cost prefix charges three units per block and two per 384-key split.
    if blocks * (3 + 2 * ((packed_rows + 383) // 384)) >= 2**32:
        return None
    return api.get_mqa_logits_metadata(starts, ends, packed_rows, heads)


def _dense_geometry(
    api, lengths, capacity, offsets, packed_rows, heads, metadata, tile_begin
):
    """Share a Full tile's visible ranges and SM schedule across layers."""
    key = (
        "ranges",
        tile_begin,
        lengths.numel(),
        packed_rows,
        capacity,
        heads,
        api.get_num_sms(),
    )
    entry = metadata.dense.get(key) if metadata is not None else None
    if entry is not None:
        return entry.acquire()
    visible = lengths.clamp(0, capacity).to(torch.int32)
    starts, ends = dense_ranges(visible, capacity, offsets)
    schedule = _dense_schedule(api, starts, ends, packed_rows, capacity, heads)
    geometry = (visible, starts, ends, schedule)
    if metadata is not None:
        metadata.dense[key] = IndexGeometry(geometry)
    return geometry


def _dense_scores(
    queries,
    keys,
    weights,
    lengths,
    pages,
    capacity,
    offsets,
    history_pages,
    index_metadata,
    tile_begin,
    invalid_flag,
):
    api = _api(queries)
    visible, starts, packed_ends, schedule = _dense_geometry(
        api,
        lengths,
        capacity,
        offsets,
        keys[0].shape[0],
        queries[0].shape[1],
        index_metadata,
        tile_begin,
    )
    input_alignment = deep_select_alignment()[0]
    alignment = input_alignment // torch.bfloat16.itemsize
    aligned_capacity = (capacity + alignment - 1) // alignment * alignment
    # Align max_seqlen_k to DeepSelect's row-stride requirement whenever the
    # packed key buffer covers it so _prepared_picks borrows logits zero-copy
    # instead of copying them through _prepare_dense.
    mqa_max_seqlen_k = (
        aligned_capacity if aligned_capacity <= keys[0].shape[0] else capacity
    )
    logits = api.fp8_fp4_mqa_logits(
        q=(queries[0].contiguous().view(torch.int8), queries[1].contiguous()),
        kv=(keys[0].view(torch.int8), keys[1]),
        weights=weights,
        cu_seq_len_k_start=starts,
        cu_seq_len_k_end=packed_ends,
        max_seqlen_k=mqa_max_seqlen_k,
        logits_dtype=torch.bfloat16,
        schedule_meta=schedule,
    )
    if logits.shape[1] != capacity:
        logits = logits[:, :capacity]
    # DeepSelect reads only [0, end); mask holes there without copying logits.
    masked = mask_invalid_pages(
        logits, visible, history_pages, offsets, pages, 64, invalid_flag
    )
    return masked, visible


@register_kernel(
    "attention",
    "dsv41_index_topk",
    name="deep_gemm_dsv41_index_topk",
    solution="deep_gemm",
    signatures=[format_signature(x=dense_tensor_format(torch.bfloat16))],
    traits={
        "native_indexer": frozenset({True}),
        "supports_selection_slots": frozenset({True}),
        "index_query_input_heads": frozenset({32}),
        "prepared_index_query_heads": frozenset({32}),
    },
    capability=CapabilityRequirement(
        min_arch_version=ArchVersion(10, 0),
        max_arch_version=ArchVersion(10, 7),
        vendors=frozenset({"nvidia"}),
    ),
    priority=Priority.SPECIALIZED,
)
def index_topk(
    index_q,
    weights,
    index_cache,
    page_table,
    visible_lens,
    candidate_blocks,
    topk,
    candidate_topk,
    candidate_block_size,
    query_chunk_size,
    score_chunk_size,
    process_group,
    out,
    index_metadata,
    slots,
):
    """Score bounded query tiles; cache and selections remain caller owned.

    slots is a SelectionSlots for every query row, or None.
    """
    if process_group is not None or candidate_block_size != 8:
        raise ValueError(
            "Native CSA2 selection requires replicated heads and 8-row blocks"
        )
    out = _index_topk_outputs(
        index_q.values if isinstance(index_q, IndexQueryInput) else index_q,
        weights,
        index_cache,
        page_table,
        visible_lens,
        candidate_blocks,
        topk,
        candidate_topk,
        candidate_block_size,
        query_chunk_size,
        score_chunk_size,
        process_group,
        out,
    )
    rows, lengths, blocks, block_lengths = out
    n = rows.shape[0]
    capacity = page_table.shape[1] * 64
    if capacity == 0:
        rows.fill_(-1)
        lengths.zero_()
        blocks.fill_(-1)
        block_lengths.zero_()
        if slots is not None:
            slots.out.fill_(-1)
        return out
    # The caller bounds this call. Dense Full packs one or more request
    # histories; DeepSelect reads [0, end) of the MQA view without a cleaned copy.
    sparse = _use_sparse_candidate_scores(index_cache, candidate_blocks, candidate_topk)
    # Prefill callers declare which rows share a history (new_index_metadata
    # history_rows); those gather each history once and score densely.
    # Without that declaration (decode/verify) every row scores paged.
    # Only callers that explicitly declare replicated_kv=True enable GVR BF16;
    # sharded KV and unspecified callers keep DeepSelect tie breaking.
    history_rows = None if index_metadata is None else index_metadata.history_rows
    replicated_kv = False if index_metadata is None else index_metadata.replicated_kv
    is_decode = history_rows is None
    dense = not sparse and not is_decode
    use_gvr_decode = is_decode and replicated_kv
    # Dense selects block candidates from the MQA logits in place, keeping one
    # score matrix inside the index_logit_rows budget; paged prepares a copy.
    prepare_blocks = candidate_topk > 0 and capacity <= 65536 and not dense
    deferred = current_deferred_candidate_extraction()
    defer_candidates = (
        deferred is not None and candidate_topk > 0 and not sparse and not dense
    )
    # One packed history can serve multiple query tiles. The runtime bounds
    # each tile using the page-rounded width, including any padding.
    tile = max(1, query_chunk_size)
    if dense and min(n, tile) > index_logit_rows(capacity):
        raise ValueError(
            f"Dense index scoring of {min(n, tile)} rows x {capacity} columns "
            "exceeds TOKENSPEED_PREFILL_INDEX_LOGITS_MB; split the window"
        )
    cache = index_cache.as_strided(
        (index_cache.shape[0], 64 * 68), (index_cache.stride(0), 1)
    )
    weight_dtype = mqa_weights_dtype(sparse=sparse)
    if isinstance(index_q, PreparedIndexQuery):
        queries = (index_q.data, index_q.scales)
        # A Reindex layer can score a short window densely on a later replay.
        # The producer already applied BF16 rounding, so widening is exact.
        weights = weights.to(weight_dtype).contiguous()
    elif isinstance(index_q, IndexQueryInput):
        queries, weights = triton_dsv41_index_query_rope_quant(
            index_q.values,
            weights,
            index_q.positions,
            index_q.cos_sin_cache,
            index_q.weight_scale,
            weight_dtype,
        )
    else:
        queries, weights = pack_index_inputs(index_q, weights, weight_dtype)
    keys = None
    history_pages = None
    key_offsets = None
    dense_has_invalid = None
    if dense:
        # Capture must record the producers even if warmup populated the cache.
        if torch.cuda.is_current_stream_capturing():
            index_metadata = None
        keys, history_pages, key_offsets, dense_has_invalid = _pack_index_keys(
            cache, page_table, history_rows, index_metadata
        )
    for begin in range(0, n, tile):
        end = min(begin + tile, n)
        visible = visible_lens[begin:end]
        packed = (queries[0][begin:end], queries[1][begin:end])
        candidates = None if candidate_blocks is None else candidate_blocks[begin:end]
        tile_slots = None if slots is None else slots[begin:end]
        if sparse:
            # Each tile's picks finish straight into out (and slots) in one
            # kernel, which folds in the candidate mask: it takes a pool that
            # fits topk (left unscored) whole, and every consumer reads only
            # [0, end) of a scored row.
            logits, ends, normalized = _sparse_candidate_logits(
                packed,
                weights[begin:end],
                cache,
                page_table[begin:end],
                visible,
                candidates,
                _api(packed),
                skip_score_topk=topk,
                index_metadata=index_metadata,
            )
            indices = _select_decode_indices(
                logits,
                ends,
                topk,
                max_seq_len=logits.shape[1],
                decode=use_gvr_decode,
            )
            finish_write_selection(
                (indices, logits, ends, normalized, capacity, 8),
                None,
                tuple(tensor[begin:end] for tensor in out),
                tile_slots,
                True,
            )
            continue
        # Defer only the final tile so multi-tile calls release each earlier
        # logits matrix before allocating the next one (standard decode fits in
        # a single tile, so end == n holds on every decode call).
        defer_tile = defer_candidates and end == n
        if dense:
            logits, visible = _dense_scores(
                packed,
                keys,
                weights[begin:end],
                visible,
                index_cache.shape[0],
                capacity,
                key_offsets[begin:end],
                history_pages,
                index_metadata,
                begin,
                dense_has_invalid,
            )
            prepared_blocks = None
        else:
            logits, visible, prepared_blocks = _paged_scores(
                packed,
                cache,
                weights[begin:end],
                page_table[begin:end],
                visible,
                capacity,
                64,
                index_metadata,
                begin,
                end,
                prepare_blocks and not defer_tile,
            )
        _finish_tile(
            logits,
            visible,
            candidates,
            topk,
            candidate_topk,
            prepared_blocks,
            tuple(tensor[begin:end] for tensor in out),
            tile_slots,
            capacity=capacity,
            decode=use_gvr_decode,
            defer_candidates=deferred if defer_tile else None,
            use_block_max=prepare_blocks,
        )
        # Drop the old matrix before allocating the next full-budget tile.
        del logits
    return out


# Vendored GVR BF16 decode dispatch tables (pcw, code_radix, tallws,
# complement, and 16-bit route overrides) are specialized for these K values.
_GVR_BF16_DECODE_TOPK = frozenset({512, 1024, 2048})
# Above 16384 columns, vendored GVR BF16 switches to self-sampling R=1 where
# sparse or tied ReLU MQA logits overflow SCPB=8192 and fall into slow scalar
# re-sweeps (+0.2 to +3.1 ms/layer on GB300); <= 16384 stays cliff-free across
# all distributions (including Reindex 2048x8=16384) and beats DeepSelect.
_GVR_BF16_DECODE_MAX_SEQ_LEN = 16384


def _gvr_decode_eligible(
    scores: torch.Tensor,
    ends: torch.Tensor,
    topk: int,
    *,
    max_seq_len: int,
    decode: bool,
) -> bool:
    """Return whether ``scores`` and ``ends`` select via GVR BF16 decode.

    Args:
        scores: 2-D score matrix ``[rows, columns]``.
        ends: 1-D exclusive per-row valid column bounds ``[rows]``.
        topk: Number of columns selected per row.
        max_seq_len: Capture-stable upper bound of every row's valid length.
        decode: Whether the call serves decode/verify rather than prefill.

    Returns:
        True when Blackwell GVR BF16 decode can run in place on ``scores`` and
        fall back to GVR prefill plans on uncaptured serving batches.
    """
    if (
        not decode
        or not has_gvr_topk()
        or topk not in _GVR_BF16_DECODE_TOPK
        or max_seq_len > _GVR_BF16_DECODE_MAX_SEQ_LEN
        or not scores.is_cuda
        or scores.dtype != torch.bfloat16
        or scores.ndim != 2
        or scores.shape[1] == 0
        or scores.shape[1] > _GVR_BF16_DECODE_MAX_SEQ_LEN
        or scores.stride(1) != 1
        or scores.stride(0) < scores.shape[1]
        or scores.stride(0) % 8 != 0
        or (scores.shape[0] <= 1 and scores.shape[1] % 8 != 0)
        or scores.data_ptr() % 16 != 0
        or not ends.is_cuda
        or ends.dtype != torch.int32
        or not ends.is_contiguous()
        or ends.shape != (scores.shape[0],)
    ):
        return False
    if scores.shape[0] == 0:
        return True
    required = scores.storage_offset() + scores.shape[0] * scores.stride(0)
    available = scores.untyped_storage().nbytes() // scores.element_size()
    return available >= required


def _select_decode_indices(
    scores: torch.Tensor,
    ends: torch.Tensor,
    topk: int,
    *,
    max_seq_len: int,
    decode: bool,
) -> torch.Tensor:
    """Select per-row top-k column indices via GVR BF16 decode or DeepSelect.

    Args:
        scores: Aligned 2-D score matrix ``[rows, columns]``.
        ends: Contiguous int32 ``[rows]`` valid exclusive column bounds.
        topk: Number of indices to select per row.
        max_seq_len: Capture-stable upper bound of every row's valid length.
        decode: Whether this call serves decode/verify (enables GVR BF16) or
            prefill (keeps DeepSelect).

    Returns:
        Int32 ``[rows, topk]`` unsorted indices for selection finishing.
    """
    if _gvr_decode_eligible(scores, ends, topk, max_seq_len=max_seq_len, decode=decode):
        out = torch.empty(
            (scores.shape[0], topk), dtype=torch.int32, device=scores.device
        )
        return gvr_row_decode_topk(
            scores,
            ends,
            max_seq_len=max_seq_len,
            out=out,
        )
    return _native_indices(scores, ends, topk)


def _select_prepared_row_picks(
    logits: torch.Tensor,
    visible: torch.Tensor,
    topk: int,
    *,
    capacity: int,
    decode: bool,
):
    """Select full-history row picks, using GVR BF16 on eligible decode rows.

    Args:
        logits: 2-D score matrix ``[rows, width]``.
        visible: Int32 ``[rows]`` clamped visible column counts.
        topk: Number of row indices to select.
        capacity: Capture-stable upper bound of valid history columns.
        decode: Whether this call serves decode/verify rather than prefill.

    Returns:
        Tuple ``(indices, scores, ends, candidates)`` for finishing, or
        ``None`` when nothing is selectable.
    """
    if _gvr_decode_eligible(logits, visible, topk, max_seq_len=capacity, decode=decode):
        indices = _select_decode_indices(
            logits,
            visible,
            topk,
            max_seq_len=capacity,
            decode=True,
        )
        return indices, logits, visible, None
    return _prepared_picks(logits, visible, topk)


def _select_candidate_pool_picks(
    logits: torch.Tensor,
    visible: torch.Tensor,
    candidate_topk: int,
    prepared_blocks: tuple[torch.Tensor, torch.Tensor] | None,
    *,
    capacity: int,
    use_block_max: bool,
    decode: bool,
):
    """Reduce eight-row candidate block maxima and select top-k block indices.

    Args:
        logits: 2-D score matrix ``[rows, width]``.
        visible: Int32 ``[rows]`` clamped visible token counts.
        candidate_topk: Number of candidate blocks to select per row.
        prepared_blocks: Precomputed ``(block_scores, block_ends)``, or
            ``None`` to compute them from ``logits``.
        capacity: Capture-stable upper bound of valid token columns.
        use_block_max: Whether to compute block maxima with
            ``block_max_from_logits`` instead of
            ``prepare_native_block_scores`` when ``prepared_blocks`` is
            ``None``.
        decode: Whether this call serves decode/verify (enables GVR BF16) or
            prefill.

    Returns:
        Tuple ``(indices, block_scores, block_ends)`` for finishing, or
        ``None`` when nothing is selectable.
    """
    block_max_seq_len = (capacity + 7) // 8
    if prepared_blocks is not None:
        block_scores, block_ends = prepared_blocks
        return (
            _select_decode_indices(
                block_scores,
                block_ends,
                candidate_topk,
                max_seq_len=block_max_seq_len,
                decode=decode,
            ),
            block_scores,
            block_ends,
        )
    if logits.shape[0] == 0 or logits.shape[1] == 0:
        return None
    if decode:
        input_alignment = deep_select_alignment()[0]
        if use_block_max and logits.shape[1] >= capacity:
            block_scores, block_ends = block_max_from_logits(
                logits, visible, capacity, input_alignment
            )
        else:
            block_scores, block_ends = prepare_native_block_scores(
                logits, visible, 8, input_alignment // logits.element_size()
            )
        return (
            _select_decode_indices(
                block_scores,
                block_ends,
                candidate_topk,
                max_seq_len=block_max_seq_len,
                decode=True,
            ),
            block_scores,
            block_ends,
        )
    return _candidate_picks(logits, visible, candidate_topk, 8)


def _run_deferred_candidates(
    logits: torch.Tensor,
    visible: torch.Tensor,
    *,
    capacity: int,
    candidate_topk: int,
    use_block_max: bool,
    decode: bool,
    blocks_out: torch.Tensor,
    block_lengths_out: torch.Tensor,
) -> None:
    """Compute and write deferred candidate blocks on the current stream.

    Args:
        logits: Masked 2-D score matrix ``[rows, width]`` retained from the
            candidate-source scoring pass.
        visible: Int32 ``[rows]`` clamped visible token counts.
        capacity: Capture-stable upper bound of valid token columns.
        candidate_topk: Number of candidate blocks to select per row.
        use_block_max: Whether to use ``block_max_from_logits`` instead of
            ``prepare_native_block_scores``.
        decode: Whether to route eligible BF16 block top-k through GVR decode.
        blocks_out: Contiguous int32 ``[rows, candidate_topk]`` output.
        block_lengths_out: Contiguous int32 ``[rows]`` valid count output.
    """
    if logits.is_cuda:
        stream = torch.cuda.current_stream(logits.device)
        logits.record_stream(stream)
        visible.record_stream(stream)
    pool_picks = _select_candidate_pool_picks(
        logits,
        visible,
        candidate_topk,
        None,
        capacity=capacity,
        use_block_max=use_block_max,
        decode=decode,
    )
    if pool_picks is None:
        blocks_out.fill_(-1)
        block_lengths_out.zero_()
        return
    finish_write_candidates(pool_picks, blocks_out, block_lengths_out)


def _finish_tile(
    logits,
    visible,
    candidates,
    topk,
    candidate_topk,
    prepared_blocks,
    out,
    slots,
    *,
    capacity: int,
    decode: bool,
    defer_candidates: DeferredCandidateExtraction | None,
    use_block_max: bool,
):
    """Select a paged or dense tile and finish it in one launch.

    Runs row top-k (GVR BF16 on eligible decode rows, else DeepSelect) and,
    for a candidate source, block-maxima selection in the same order, then one
    ``finish_write_selection`` for the rows, the pool, and the requested slots.
    When ``defer_candidates`` is provided on a candidate-source tile, only row
    picks and slots finish immediately and block-maxima extraction is queued on
    ``defer_candidates`` so the caller can release the main stream first.

    Args:
        logits: 2-D score matrix ``[rows, width]``.
        visible: Int32 ``[rows]`` clamped visible token counts.
        candidates: Candidate block IDs ``[rows, blocks]`` or ``None``.
        topk: Number of row indices to select.
        candidate_topk: Number of candidate blocks to select, or ``0``.
        prepared_blocks: Optional precomputed ``(block_scores, block_ends)``.
        out: Four output tensors ``(rows, lengths, blocks, block_lengths)``.
        slots: Optional ``SelectionSlots`` destination for physical slots.
        capacity: Capture-stable upper bound of valid history columns.
        decode: Whether this tile serves decode/verify rather than prefill.
        defer_candidates: Collector for asynchronous candidate-block
            extraction, or ``None`` to extract candidates synchronously.
        use_block_max: Whether deferred or on-demand decode block reduction
            uses ``block_max_from_logits`` instead of
            ``prepare_native_block_scores``.
    """
    if candidates is None:
        row_picks = _select_prepared_row_picks(
            logits, visible, topk, capacity=capacity, decode=decode
        )
        block_size = 1
    else:
        row_picks = _topk_picks(logits, visible, candidates, topk, 8)
        block_size = 8
    if row_picks is None:
        # Nothing is selectable: a score row without columns (then no block
        # is either) or a Reindex pool without blocks (which sources none).
        # Store what writing finish_selection's all -1 picks stores.
        rows, lengths, blocks, block_lengths = out
        rows.fill_(-1)
        lengths.zero_()
        blocks.fill_(-1)
        block_lengths.zero_()
        if slots is not None:
            slots.out.fill_(-1)
        return
    if (
        defer_candidates is not None
        and candidate_topk
        and candidates is None
        and prepared_blocks is None
    ):
        finish_write_selection(
            (*row_picks, logits.shape[1], block_size),
            None,
            (out[0], out[1], out[2][:, :0], out[3]),
            slots,
            False,
        )
        tile_logits = logits
        tile_visible = visible
        tile_blocks = out[2]
        tile_block_lengths = out[3]

        def _extract() -> None:
            _run_deferred_candidates(
                tile_logits,
                tile_visible,
                capacity=capacity,
                candidate_topk=candidate_topk,
                use_block_max=use_block_max,
                decode=decode,
                blocks_out=tile_blocks,
                block_lengths_out=tile_block_lengths,
            )

        defer_candidates.defer(_extract)
        return
    pool_picks = None
    if candidate_topk:
        pool_picks = _select_candidate_pool_picks(
            logits,
            visible,
            candidate_topk,
            prepared_blocks,
            capacity=capacity,
            use_block_max=use_block_max,
            decode=decode,
        )
    if candidate_topk and pool_picks is None:
        # No block is selectable (a score row without columns): an all -1
        # pool, whose counts the kernel zeroes as for a pass without one.
        out[2].fill_(-1)
        out = (out[0], out[1], out[2][:, :0], out[3])
    finish_write_selection(
        (*row_picks, logits.shape[1], block_size),
        pool_picks,
        out,
        slots,
        False,
    )


@register_kernel(
    "attention",
    "dsv41_index_topk_prepare",
    name="deep_gemm_dsv41_index_topk_prepare",
    solution="deep_gemm",
    signatures=[format_signature(x=dense_tensor_format(torch.bfloat16))],
    traits={"native_indexer": frozenset({True})},
    capability=CapabilityRequirement(
        min_arch_version=ArchVersion(10, 0),
        max_arch_version=ArchVersion(10, 7),
        vendors=frozenset({"nvidia"}),
    ),
    priority=Priority.SPECIALIZED,
)
def prepare_index_topk(
    index_cache,
    page_table,
    visible_lens,
    candidate_blocks,
    topk,
    candidate_topk,
    query_heads,
    query_chunk_size,
    index_metadata,
):
    """Build the tile geometry deep_gemm_dsv41_index_topk reuses, ahead of it.

    For each query tile, paged Full scoring's sanitized table, lengths and
    schedule, or native sparse scoring's normalized candidates and schedule,
    keyed in index_metadata exactly as index_topk looks them up, from the
    same kernels on the same inputs. Unsupported page layouts are skipped.

    Dense Full (history_rows) skips this preparation. Within index_topk,
    each tile's geometry is built on demand and cached in index_metadata.dense
    outside CUDA graph capture.
    """
    n = page_table.shape[0]
    capacity = page_table.shape[1] * 64
    if n == 0 or capacity == 0:
        return
    sparse = _use_sparse_candidate_scores(index_cache, candidate_blocks, candidate_topk)
    if not sparse and (
        index_metadata.history_rows is not None
        or index_cache.stride(0) >= 2**31
        or index_cache.stride(0) % 16
        or index_cache.data_ptr() % 16
    ):
        return
    cache = index_cache.as_strided(
        (index_cache.shape[0], 64 * 68), (index_cache.stride(0), 1)
    )
    api = _api_for(query_heads, index_cache.device)
    tile = max(1, query_chunk_size)
    for begin in range(0, n, tile):
        end = min(begin + tile, n)
        if sparse:
            _sparse_geometry(
                cache,
                page_table[begin:end],
                visible_lens[begin:end],
                candidate_blocks[begin:end],
                api,
                skip_score_topk=topk,
                index_metadata=index_metadata,
            )
        else:
            _paged_geometry(
                api,
                cache,
                page_table[begin:end],
                visible_lens[begin:end],
                capacity,
                64,
                index_metadata,
                begin,
                end,
            )


# ---------------------------------------------------------------------------
# Hopper: FP8 index rows and DeepGEMM's FP8 MQA logits
#
# sm90 has no FP4 tensor cores, so the packed CSA2 path above cannot run there.
# It does carry DeepGEMM's DeepSeek-V3.2 logits kernels, which read index rows
# as 128 E4M3 values followed by one FP32 scale, page-planar. The "v4" cache
# format stores exactly those rows, so scoring moves onto tensor cores; the
# selection that follows runs on the in-tree CuTe DSL DeepSelect kernel, the
# upstream DeepSelect package being sm100-only.
# ---------------------------------------------------------------------------

_INDEX_ROW_BYTES = _LAYOUTS["index_v4"][3]
_INDEX_VALUE_BYTES = _LAYOUTS["index_v4"][2]


@lru_cache(maxsize=1)
def is_hopper_indexer_available() -> bool:
    """Whether this platform scores FP8 index rows with DeepGEMM."""
    return platform.is_hopper and has_optional_package("deep_gemm")


@lru_cache(maxsize=8)
def _warmup_hopper_indexer(heads: int, device: torch.device, enable_pdl: bool) -> None:
    """JIT the FP8 logits kernels before capture; retain no tensors."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Warm up the FP8 indexer kernels before graph capture")
    deep_gemm.set_pdl(enable_pdl)
    q = torch.zeros((1, heads, 128), dtype=torch.float8_e4m3fn, device=device)
    weights = torch.zeros((1, heads), dtype=torch.float32, device=device)
    keys = torch.zeros((64, 128), dtype=torch.float8_e4m3fn, device=device)
    scales = torch.zeros((64,), dtype=torch.float32, device=device)
    bounds = torch.zeros((1,), dtype=torch.int32, device=device)
    # sm90 scores FP8 rows with per-token FP32 scales: no MX query scales.
    deep_gemm.fp8_fp4_mqa_logits(
        q=(q, None),
        kv=(keys, scales),
        weights=weights,
        cu_seq_len_k_start=bounds,
        cu_seq_len_k_end=bounds + 64,
        max_seqlen_k=64,
    )
    cache = torch.zeros((1, 64, 1, _INDEX_ROW_BYTES), dtype=torch.uint8, device=device)
    context = torch.full((1, 1), 64, dtype=torch.int32, device=device)
    table = torch.zeros((1, 1), dtype=torch.int32, device=device)
    deep_gemm.fp8_fp4_paged_mqa_logits(
        (q.unsqueeze(1), None),
        cache,
        weights,
        context,
        table,
        deep_gemm.get_paged_mqa_logits_metadata(context, 64, deep_gemm.get_num_sms()),
        64,
    )
    # The selector compiles on first use, which cannot happen inside a capture:
    # compile every cluster variant of both selection capacities up front.
    row_select.warmup((_ROW_CAPACITY, _BLOCK_CAPACITY), device, enable_pdl=enable_pdl)


def _hopper_api(queries):
    enabled = pdl_enabled()
    _warmup_hopper_indexer(queries.shape[1], queries.device, enabled)
    if deep_gemm.get_pdl() != enabled:
        deep_gemm.set_pdl(enabled)
    return deep_gemm


def _index_pages(cache):
    """View a strided [pages, 64, 132] index field as its contiguous page bytes."""
    return cache.as_strided(
        (cache.shape[0], 64 * _INDEX_ROW_BYTES), (cache.stride(0), 1)
    )


def _index_planes(cache):
    """Split a page-planar FP8 index field into its value and scale planes."""
    pages = cache.shape[0]
    flat = _index_pages(cache)
    values = flat[:, : 64 * _INDEX_VALUE_BYTES]
    scales = flat[:, 64 * _INDEX_VALUE_BYTES :]
    return (
        values.reshape(pages, 64, _INDEX_VALUE_BYTES),
        scales.reshape(pages, 64 * 4).view(torch.float32),
    )


def _gather_index_fp8(cache, slots):
    """Read the selected physical slots as (E4M3 values, FP32 scales)."""
    values, scales = _index_planes(cache)
    live = (slots >= 0) & (slots < cache.shape[0] * 64)
    safe = slots.clamp_min(0)
    pages, rows = safe // 64, safe % 64
    gathered = values[pages, rows]
    gathered = torch.where(live[:, None], gathered, torch.zeros_like(gathered))
    row_scales = torch.where(live, scales[pages, rows], torch.zeros_like(live).float())
    return gathered.view(torch.float8_e4m3fn).contiguous(), row_scales.contiguous()


def _hopper_dense_scores(
    queries, keys, weights, lengths, table, pages, capacity, *, clean
):
    starts, ends = dense_ranges(lengths, capacity)
    logits = _hopper_api(queries[0]).fp8_fp4_mqa_logits(
        q=(queries[0], None),
        kv=keys,
        weights=weights,
        cu_seq_len_k_start=starts,
        cu_seq_len_k_end=ends,
        max_seqlen_k=capacity,
    )
    return clean_logits(logits, ends, table, pages, capacity, 64) if clean else logits


def _hopper_paged_scores(
    queries, cache, weights, block_table, valid_lengths, capacity, *, clean
):
    if cache.stride(0) >= 2**31 or cache.stride(0) % 16 or cache.data_ptr() % 16:
        raise ValueError(
            "DeepGEMM packed pages require aligned sub-2GiB strides; use the portable solution"
        )
    if queries[0].shape[0] == 0:
        return torch.zeros((0, capacity), dtype=torch.float32, device=cache.device)
    api = _hopper_api(queries[0])
    table, lengths = safe_metadata(
        block_table, valid_lengths, cache.shape[0], capacity, 64
    )
    # DeepGEMM's schedule generator faults when the batch holds no keys at all
    # (every context length 0), which a padded warmup batch is. Score block 0
    # for such rows -- safe_metadata made every page valid -- and let
    # clean_logits erase it below with the true lengths. No sync, so this
    # holds under graph capture too.
    context_lens = lengths.clamp_min(1)[:, None]
    schedule = api.get_paged_mqa_logits_metadata(context_lens, 64, api.get_num_sms())
    # DeepGEMM reads the fused [pages, block, 1, values + scale] tensor.
    flat = _index_pages(cache)
    view = flat.as_strided(
        (cache.shape[0], 64, 1, _INDEX_ROW_BYTES),
        (flat.stride(0), _INDEX_ROW_BYTES, _INDEX_ROW_BYTES, 1),
    )
    logits = api.fp8_fp4_paged_mqa_logits(
        (queries[0].unsqueeze(1), None),
        view,
        weights,
        context_lens,
        table,
        schedule,
        capacity,
    )
    if not clean:
        return logits.reshape(queries[0].shape[0], -1)[:, :capacity]
    return clean_logits(
        logits.reshape(queries[0].shape[0], -1)[:, :capacity],
        lengths,
        block_table,
        cache.shape[0],
        capacity,
        64,
    )


# V4.1 selects at most 512 rows and at most 2048 candidate blocks per query;
# each selection binds to one compiled survivor capacity so that warmup knows
# exactly which variants a capture may replay.
_ROW_CAPACITY = 512
_BLOCK_CAPACITY = 2048


def _select(scores, k, capacity, destination, lengths, candidates=None, ends=None):
    """Take the k best columns per row with the CuTe DSL DeepSelect kernel.

    ``ends`` bounds each row (default: the whole row); a row shorter than
    ``k`` is taken whole. ``candidates`` marks ``scores`` as
    candidate-compacted and maps the winning columns back to row ids. Ties at
    the k-th score break arbitrarily but deterministically; the op guarantees
    no particular tie order.
    """
    width = min(k, scores.shape[1])
    if width == 0:
        destination.fill_(-1)
        lengths.zero_()
        return
    if ends is None:
        ends = torch.full(
            (scores.shape[0],), scores.shape[1], dtype=torch.int32, device=scores.device
        )
    cluster_size = row_select.choose_cluster_size(
        scores.shape[0], scores.shape[1], capacity, platform.sm_count
    )
    indices, values = row_select.deepselect_topk(
        scores, ends, width, capacity=capacity, cluster_size=cluster_size
    )
    # Null blocks resolve to negative ids; their -inf score drops them below.
    _finish_topk(values, indices, destination, lengths, candidates)


def _native_select(
    logits, visible, candidates, topk, candidate_topk, out, scores, block_stats=None
):
    """Select rows, and blocks when this pass sources the candidate pool.

    ``scores`` is the candidate-compacted score matrix when it was produced
    directly, or None to gather it here from the dense ``logits``. A pass that
    sources candidates always needs the dense row, so it never supplies it.
    ``block_stats`` optionally supplies maxima and valid block counts already
    produced while cleaning logits; their unwritten tails are never selected.
    """
    rows, lengths, blocks, block_lengths = out
    if candidates is None:
        # Columns past a query's visible length are -inf; skipping them keeps
        # short contexts in a wide capacity cheap.
        _select(logits, topk, _ROW_CAPACITY, rows, lengths, ends=visible)
    else:
        if scores is None:
            scores = candidate_scores(logits, candidates)
        _select(scores, topk, _ROW_CAPACITY, rows, lengths, candidates)
    if candidate_topk:
        maxima, block_ends = (
            block_maxima_with_lengths(logits, visible)
            if block_stats is None
            else block_stats
        )
        _select(
            maxima,
            candidate_topk,
            _BLOCK_CAPACITY,
            blocks,
            block_lengths,
            ends=block_ends,
        )
    else:
        # Outputs may be uninitialized; a pass that sources no candidates still
        # owes the caller the empty pool every other solution writes.
        blocks.fill_(-1)
        block_lengths.zero_()


@register_kernel(
    "attention",
    "dsv41_index_topk",
    name="deep_gemm_hopper_dsv41_index_topk",
    solution="deep_gemm",
    signatures=[format_signature(x=dense_tensor_format(torch.bfloat16))],
    traits={"native_indexer": frozenset({True})},
    capability=CapabilityRequirement(
        min_arch_version=ArchVersion(9, 0),
        max_arch_version=ArchVersion(9, 0),
        vendors=frozenset({"nvidia"}),
    ),
    priority=Priority.SPECIALIZED,
)
def hopper_index_topk(
    index_q,
    weights,
    index_cache,
    page_table,
    visible_lens,
    candidate_blocks,
    topk,
    candidate_topk,
    candidate_block_size,
    query_chunk_size,
    score_chunk_size,
    process_group,
    out,
    index_metadata,
):
    """Score FP8 index rows on tensor cores, select with CuTe DSL DeepSelect."""
    del index_metadata
    if process_group is not None or candidate_block_size != 8:
        raise ValueError(
            "Native CSA2 selection requires replicated heads and 8-row blocks"
        )
    out = _index_topk_outputs(
        index_q,
        weights,
        index_cache,
        page_table,
        visible_lens,
        candidate_blocks,
        topk,
        candidate_topk,
        candidate_block_size,
        query_chunk_size,
        score_chunk_size,
        process_group,
        out,
    )
    n = index_q.shape[0]
    rows, lengths, blocks, block_lengths = out
    capacity = page_table.shape[1] * 64
    if capacity == 0:
        rows.fill_(-1)
        lengths.zero_()
        blocks.fill_(-1)
        block_lengths.zero_()
        return out
    dense = page_table.stride(0) == 0 and n > 1
    budget = (128 if dense else 32) << 20
    tile = min(query_chunk_size, max(1, budget // (capacity * 4)))
    # The logits kernels apply no query scale, so it rides in the weights.
    queries, folded = quantize_index_queries(index_q, weights)
    keys = None
    if dense:
        logical = torch.arange(capacity, dtype=torch.int64, device=index_q.device)
        pages = page_table[0, logical // 64]
        slots = (pages.to(torch.int64) * 64 + logical % 64).masked_fill(
            (pages < 0) | (pages >= index_cache.shape[0]), -1
        )
        keys = _gather_index_fp8(index_cache, slots)
    # A Reindex pass reads only its candidate pool, so scoring the whole
    # history and discarding the rest is pure waste. DeepGEMM has no sm90
    # sparse kernel, so the pool is scored by the CuTe DSL one. A pass that
    # also sources candidates still needs every row for the block maxima.
    sparse = (
        candidate_blocks is not None
        and not candidate_topk
        and not dense
        and sparse_index_scores_supported(queries, folded, page_table, candidate_blocks)
    )
    planes = None
    if sparse:
        values, scales = _index_planes(index_cache)
        planes = (values.view(torch.float8_e4m3fn), scales)
    for begin in range(0, n, tile):
        end = min(begin + tile, n)
        visible = visible_lens[begin:end].clamp(0, capacity).to(torch.int32)
        packed = (queries[begin:end],)
        if sparse:
            _native_select(
                None,
                visible,
                candidate_blocks[begin:end],
                topk,
                candidate_topk,
                tuple(tensor[begin:end] for tensor in out),
                sparse_index_scores(
                    queries[begin:end],
                    folded[begin:end],
                    planes[0],
                    planes[1],
                    page_table[begin:end],
                    visible,
                    candidate_blocks[begin:end],
                    pdl_enabled(),
                ),
            )
            continue
        # Candidate gathering can read past visible into a partial block. Keep
        # its fully initialized scores; only bounded selectors consume the
        # partially initialized output of the fused cleaner.
        bounded = bool(candidate_topk) and candidate_blocks is None
        if dense:
            logits = _hopper_dense_scores(
                packed,
                keys,
                folded[begin:end],
                visible,
                page_table[begin:end],
                index_cache.shape[0],
                capacity,
                clean=not bounded,
            )
        else:
            logits = _hopper_paged_scores(
                packed,
                index_cache,
                folded[begin:end],
                page_table[begin:end],
                visible,
                capacity,
                clean=not bounded,
            )
        block_stats = None
        if bounded:
            logits, maxima, block_ends = clean_block_maxima(
                logits, visible, page_table[begin:end], index_cache.shape[0]
            )
            block_stats = (maxima, block_ends)
        candidates = None if candidate_blocks is None else candidate_blocks[begin:end]
        _native_select(
            logits,
            visible,
            candidates,
            topk,
            candidate_topk,
            tuple(tensor[begin:end] for tensor in out),
            None,
            block_stats=block_stats,
        )
    return out


def sparse_candidate_pages_supported(cache):
    """Whether native sparse MQA can address the index pages directly."""
    return (
        cache.stride(0) % 512 == 0
        and cache.stride(0) < 2**31
        and cache.data_ptr() % 16 == 0
    )


def _use_sparse_candidate_scores(cache, candidates, candidate_topk):
    return (
        candidates is not None
        and candidates.shape[1] > 0
        and candidate_topk == 0
        and sparse_candidate_pages_supported(cache)
    )


def _candidate_topk(scores, topk):
    ends = torch.full(
        (scores.shape[0],), scores.shape[1], dtype=torch.int32, device=scores.device
    )
    cluster = row_select.choose_cluster_size(
        scores.shape[0], scores.shape[1], _ROW_CAPACITY, platform.sm_count
    )
    indices, values = row_select.deepselect_topk(
        scores.contiguous(),
        ends,
        min(topk, scores.shape[1]),
        capacity=_ROW_CAPACITY,
        cluster_size=cluster,
    )
    if indices.shape[1] < topk:
        padding = (0, topk - indices.shape[1])
        indices = torch.nn.functional.pad(indices, padding, value=-1)
        values = torch.nn.functional.pad(values, padding, value=-float("inf"))
    return indices.long(), values


@register_kernel(
    "attention",
    "dsv41_index_candidates",
    name="deep_gemm_hopper_dsv41_index_candidates",
    solution="deep_gemm",
    signatures=[format_signature(x=dense_tensor_format(torch.bfloat16))],
    capability=CapabilityRequirement(
        min_arch_version=ArchVersion(9, 0),
        max_arch_version=ArchVersion(9, 0),
        vendors=frozenset({"nvidia"}),
    ),
    priority=Priority.SPECIALIZED,
)
def index_candidates(index_q, weights, index_cache, table, visible, candidates, topk):
    queries, folded = quantize_index_queries(index_q, weights)
    _hopper_api(queries)
    if candidates is None:
        from tokenspeed_kernel.ops.attention.dsa._triton.index_candidates import (
            compact_index_pages,
            gather_index_candidates,
        )

        requests = torch.arange(table.shape[0], device=table.device, dtype=torch.int64)
        pages, positions, lengths = compact_index_pages(
            table, requests, visible, 64, query_group_size=1
        )
        scores = _hopper_paged_scores(
            (queries,),
            index_cache,
            folded,
            pages,
            lengths[:, 0],
            table.shape[1] * 64,
            clean=True,
        )
        offsets, _ = _candidate_topk(scores, topk)
        logical, selected = gather_index_candidates(offsets, scores, positions, 64)
    else:
        values, scales = _index_planes(index_cache)
        scores = sparse_index_scores(
            queries,
            folded,
            values.view(torch.float8_e4m3fn),
            scales,
            table,
            visible,
            candidates,
            pdl_enabled(),
        )
        offsets, selected = _candidate_topk(scores, topk)
        logical = (
            candidates.gather(1, offsets.clamp_min(0) // 8).long() * 8 + offsets % 8
        )
    logical = logical.to(torch.int32).masked_fill(selected == -float("inf"), -1)
    return torch.stack((logical, selected.contiguous().view(torch.int32)), dim=-1)


@register_kernel(
    "attention",
    "dsv41_merge_index_candidates",
    name="deep_gemm_hopper_dsv41_merge_index_candidates",
    solution="deep_gemm",
    signatures=[format_signature(x=dense_tensor_format(torch.int32))],
    capability=CapabilityRequirement(
        min_arch_version=ArchVersion(9, 0),
        max_arch_version=ArchVersion(9, 0),
        vendors=frozenset({"nvidia"}),
    ),
    priority=Priority.SPECIALIZED,
)
def merge_index_candidates(packed, rows, lengths):
    scores = packed[:, :, 1].contiguous().view(torch.float32)
    selected, values = _candidate_topk(scores, rows.shape[1])
    logical = packed[:, :, 0].gather(1, selected.clamp_min(0))
    _finish_topk(values, logical, rows, lengths)
    return rows, lengths
