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

"""PPU block scoring and top-k selection for query-sparse attention."""

from __future__ import annotations

import logging
import subprocess
from functools import cache
from math import gcd, sqrt
from pathlib import Path

import torch


@cache
def _load_fused_qsa_topk():
    from tokenspeed_kernel_ppu._native import load_hgcc

    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Warm up PPU QSA top-512 before graph capture")
    source = Path(__file__).with_name("native") / "fused_qsa_topk.cu"
    return load_hgcc(source, "tokenspeed_qsa_topk_")


def select_blocks_into(
    logits: torch.Tensor, lengths: torch.Tensor, output: torch.Tensor
) -> None:
    """Write the top 512 block IDs per row, excluding blocks beyond each length."""
    rows, cols = logits.shape
    if lengths.shape != (rows,) or lengths.device != logits.device:
        raise ValueError(
            "QSA lengths must have one element per row on the score device"
        )
    if lengths.dtype not in (torch.int32, torch.int64):
        raise ValueError("QSA lengths must be int32 or int64")
    if cols > torch.iinfo(torch.int32).max:
        raise ValueError("QSA block IDs must fit in int32")
    if rows == 0 or cols == 0:
        output.fill_(-1)
        return
    with torch.cuda.device(logits.device):
        _load_fused_qsa_topk().fused_qsa_topk(logits, lengths, output)


# Each 256-key span contributes 16 samples. The fused scoring pass keeps
# complete FP32 candidates and logical IDs. The exact repair reuses those slots.
CANDIDATES = 4096


_prefill_modules = {}


def _build_prefill_topk(dtype):
    from tokenspeed_kernel_ppu._native import load_hgcc

    directory = Path(__file__).with_name("native")
    headers = tuple(sorted(directory.glob("qsa_*.cuh")))
    try:
        return load_hgcc(
            directory / "fused_qsa_prefill.cu",
            "tokenspeed_qsa_",
            headers,
            defines=("QSA_INDEX_FP8",) if dtype is torch.float8_e4m3fn else (),
        )
    except (ImportError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        logging.getLogger(__name__).warning(
            "PPU QSA prefill build/load failed: %s", exc
        )
        return exc.with_traceback(None)


def load_prefill_topk(device, dtype, *, required: bool = True):
    """Load the dtype-specific scorer and selector before graph capture."""
    if dtype not in _prefill_modules:
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                if required:
                    raise RuntimeError("Warm up PPU QSA prefill before graph capture")
                return None
        _prefill_modules[dtype] = _build_prefill_topk(dtype)
    module = _prefill_modules[dtype]
    if isinstance(module, Exception):
        if required:
            raise RuntimeError("Could not load PPU QSA prefill") from module
        return None
    return module


def _prefill_sample_count(cols: int) -> int:
    return ((cols + 255) // 256) * 16


def prefill_row_bytes(cols: int, capacity: int = CANDIDATES) -> int:
    """Return sampling and candidate scratch bytes per query row."""
    return _prefill_sample_count(cols) * 4 + capacity * 8 + 8


def fused_prefill_into(
    query: torch.Tensor,
    keys: torch.Tensor,
    table: torch.Tensor,
    owners: torch.Tensor,
    lengths: torch.Tensor,
    output: torch.Tensor,
    page_size: int,
    queries_per_request: int | None,
    max_partial_bytes: int,
) -> None:
    """Score paged keys and write block IDs within the scratch budget."""
    rows = query.shape[0]
    # A single page-table row guarantees one owner. Each query keeps its frontier.
    if queries_per_request is None and table.shape[0] == 1:
        queries_per_request = rows
    cols = table.shape[1] * page_size
    # Use spare workspace to absorb heavier score tails without an extra row tile.
    capacity = (
        6144
        if rows * prefill_row_bytes(cols, 6144) <= max_partial_bytes
        else min(CANDIDATES, (max_partial_bytes - prefill_row_bytes(cols, 0)) // 8)
    )
    tile_rows = min(rows, max_partial_bytes // prefill_row_bytes(cols, capacity))
    # Each native CTA must stay inside one request. If the budget cuts a
    # request, process aligned subruns and never cross its last row.
    if queries_per_request is not None and tile_rows >= queries_per_request:
        tile_rows -= tile_rows % queries_per_request
    samples = query.new_empty(
        (tile_rows, _prefill_sample_count(cols)), dtype=torch.float32
    )
    thresholds = query.new_empty((tile_rows,), dtype=torch.float32)
    counts = query.new_empty((tile_rows,), dtype=torch.int32)
    values = query.new_empty((tile_rows, capacity), dtype=torch.float32)
    ids = query.new_empty((tile_rows, capacity), dtype=torch.int32)
    with torch.cuda.device(query.device):
        op = load_prefill_topk(query.device, query.dtype).fused_prefill_topk
        start = 0
        while start < rows:
            count = min(rows - start, tile_rows)
            if queries_per_request is not None and tile_rows < queries_per_request:
                count = min(count, queries_per_request - start % queries_per_request)
            end = start + count
            op(
                query[start:end],
                keys,
                table,
                owners[start:end],
                lengths[start:end],
                page_size,
                (
                    min(count, queries_per_request)
                    if queries_per_request is not None
                    else 0
                ),
                samples[:count],
                thresholds[:count],
                counts[:count],
                values[:count],
                ids[:count],
                output[start:end],
            )
            start = end


def ppu_qsa_block_topk_select(
    logits: torch.Tensor, topk: int, *, lengths: torch.Tensor, enable_pdl: bool
) -> torch.Tensor:
    """Return logical block IDs using the PPU current stream for dependencies."""
    if logits.ndim != 2 or logits.dtype != torch.float32 or topk != 512:
        raise ValueError("PPU QSA top-512 requires a 2D FP32 score matrix")
    output = logits.new_empty((logits.shape[0], topk), dtype=torch.int32)
    select_blocks_into(logits, lengths, output)
    return output


def _supports_score_layout(
    query: torch.Tensor,
    keys: torch.Tensor,
    table: torch.Tensor,
    owners: torch.Tensor,
    lengths: torch.Tensor,
    *,
    page_size: int,
) -> bool:
    cols = table.shape[1] * page_size
    return (
        query.shape[1:] == (4, 128)
        and keys.shape[1:] == (1, 128)
        and query.dtype == keys.dtype
        and query.dtype in (torch.bfloat16, torch.float8_e4m3fn)
        and table.dtype == owners.dtype == lengths.dtype == torch.int32
        and all(t.device == query.device for t in (keys, table, owners, lengths))
        and query.stride(-1) == keys.stride(-1) == 1
        and query.stride(0) * query.element_size() % 4
        == query.stride(1) * query.element_size() % 4
        == 0
        and keys.stride(0) * keys.element_size() % 16 == 0
        and query.data_ptr() % 4 == 0
        and keys.data_ptr() % 16 == 0
        and page_size > 0
        and page_size % 32 == 0  # Each bulk copy reads up to 32 keys from one page.
        and table.stride(1) == 1
        and table.shape[0] > 0
        and cols <= (1 << 31) - 1 - 512
    )


def can_use_prefill_topk(
    query: torch.Tensor,
    keys: torch.Tensor,
    table: torch.Tensor,
    owners: torch.Tensor,
    lengths: torch.Tensor,
    *,
    page_size: int,
    block_topk: int,
    max_partial_bytes: int,
) -> bool:
    """Check whether one native top-512 row fits the prefill budget."""
    return (
        block_topk == 512
        and _supports_score_layout(
            query, keys, table, owners, lengths, page_size=page_size
        )
        and max_partial_bytes
        >= prefill_row_bytes(table.shape[1] * page_size, 2 * block_topk)
    )


def can_use_grouped_scores(
    query: torch.Tensor,
    keys: torch.Tensor,
    table: torch.Tensor,
    owners: torch.Tensor,
    lengths: torch.Tensor,
    *,
    page_size: int,
    queries_per_request: int | None,
) -> bool:
    """Check row grouping, storage and availability for FP8 native scores."""
    # With one or two queries, half-empty MMA tiles lose to the portable
    # scorer when requests do not share key pages.
    return (
        queries_per_request is not None
        and queries_per_request >= 3
        and query.shape[0] > 0
        and table.shape[1] > 0
        and _supports_score_layout(
            query, keys, table, owners, lengths, page_size=page_size
        )
        and load_prefill_topk(query.device, query.dtype, required=False) is not None
    )


def prefer_prefill_topk(
    query: torch.Tensor,
    cols: int,
    queries_per_request: int | None,
    num_requests: int,
    *,
    max_partial_bytes: int,
    fits_logits: bool,
) -> bool:
    rows = query.shape[0]
    if fits_logits and query.dtype == torch.float8_e4m3fn:
        # Native FP8 logits use a separate cost model based on request alignment.
        logits_group = gcd(queries_per_request or 1, 32)
    else:
        tile_rows = rows if fits_logits else min(rows, max_partial_bytes // (cols * 4))
        if tile_rows < 1:
            return True
        logits_group, _ = score_query_groups(
            query, tile_rows, cols, queries_per_request
        )
    if queries_per_request is None:
        # Tile boundaries and ownership changes each start a ragged group.
        queries_per_tile = max(1.0, rows / ((rows + 31) // 32 + num_requests - 1))
    else:
        queries_per_tile = queries_per_request / ((queries_per_request + 31) // 32)
    # Account for MMA utilization, K reuse, and per-row candidate selection.
    effective_scores = rows * cols * (queries_per_tile / 32)
    score_fraction = cols / (cols + CANDIDATES)
    effective_scores *= score_fraction * sqrt(queries_per_tile / logits_group)
    return effective_scores > (4 << 20)


@cache
def score_groups(limit: int) -> tuple[int, ...]:
    """Return all launch groups to warm up, largest first."""
    # Up to eight queries share a full 128-column key tile on PPU. Larger
    # groups use narrow tiles, so keep those power-of-two shapes fully used.
    groups = {1 << i for i in range(limit.bit_length())}
    groups.update(range(1, min(limit, 8) + 1))
    return tuple(sorted(groups, reverse=True))


def score_tile(query_group_size: int) -> tuple[int, int]:
    """Return the score tile width and pipeline stage count for a group."""
    # Grouped PPU score tiles gain occupancy with a single pipeline stage.
    # The largest groups also need narrower column tiles to bound registers.
    if query_group_size >= 2:
        return (query_group_size if query_group_size >= 16 else 128), 1
    return 128, 2


def score_query_groups(
    query: torch.Tensor, rows: int, num_blocks: int, queries_per_request: int | None
) -> tuple[int, int]:
    """Return the PPU score tile's group size and the largest group to warm up."""
    block_h = 1 << (query.shape[1] - 1).bit_length()
    limit = max(1, min(4, 16 // block_h))
    warm_limit = limit
    min_rows = 1
    if (
        block_h == 4
        and query.shape[2] == 128
        and query.dtype in (torch.bfloat16, torch.float16, torch.float8_e4m3fn)
    ):
        warm_limit = 32
        if rows >= 32 and num_blocks >= 4096:
            limit = min_rows = 32
    width = queries_per_request or 1
    # Aligning a scratch tile to whole groups must keep it in the same launch bucket.
    group = next(
        g for g in score_groups(limit) if width % g == 0 and rows - rows % g >= min_rows
    )
    return group, warm_limit


def grouped_scores(
    query,
    key_cache,
    page_table,
    request_indices,
    complete_blocks,
    *,
    page_size,
    queries_per_request,
    current_platform,
    is_warming_up,
    warmup_score,
    enable_pdl,
):
    """Warm up the ragged path and score grouped queries into the same buffer."""
    inputs = (query, key_cache, page_table, request_indices, complete_blocks)
    scores = query.new_empty(
        (query.shape[0], page_table.shape[1] * page_size), dtype=torch.float32
    )
    if is_warming_up():
        # Later single-row and ragged batches still use the Triton scorer.
        warmup_score(inputs, scores, page_size, queries_per_request)
    platform = current_platform()
    with torch.cuda.device(query.device):
        load_prefill_topk(query.device, query.dtype).block_scores(
            *inputs,
            page_size,
            queries_per_request,
            platform.sm_count * platform.max_threads_per_sm,
            scores,
        )
    return scores


def stream_topk(
    query,
    key_cache,
    page_table,
    request_indices,
    complete_blocks,
    *,
    page_size,
    block_topk,
    queries_per_request,
    max_partial_bytes,
    enable_pdl,
    use_native_prefill,
    score_tile_into,
):
    """Bound FP32 scratch while keeping query groups within a single request."""
    rows = query.shape[0]
    cols = page_table.shape[1] * page_size
    selected = query.new_empty((rows, block_topk), dtype=torch.int32)
    if rows == 0 or cols == 0:
        return selected.fill_(-1)
    if use_native_prefill:
        fused_prefill_into(
            query,
            key_cache,
            page_table,
            request_indices,
            complete_blocks,
            selected,
            page_size,
            queries_per_request,
            max_partial_bytes,
        )
        return selected
    tile_rows = min(rows, max_partial_bytes // (cols * 4))
    if tile_rows < 1:
        raise ValueError("PPU QSA selection requires scratch for one FP32 score row")
    # Keep every score group within one request even when scratch splits a run.
    run, _ = score_query_groups(query, tile_rows, cols, queries_per_request)
    tile_rows -= tile_rows % run
    scores = query.new_empty((tile_rows, cols), dtype=torch.float32)
    for start in range(0, rows, tile_rows):
        end = min(start + tile_rows, rows)
        tile = scores[: end - start]
        lengths = complete_blocks[start:end]
        inputs = (
            query[start:end],
            key_cache,
            page_table,
            request_indices[start:end],
            lengths,
        )
        score_tile_into(inputs, tile, page_size, run)
        select_blocks_into(tile, lengths, selected[start:end])
    return selected


def use_native_topk(inputs, *, page_size, block_topk, max_partial_bytes, plan, warming):
    """Check the score budget and build only variants that can be reached."""
    query, _, table, _, _ = inputs
    if plan is not None:
        preferred = prefer_prefill_topk(
            query,
            plan.num_blocks,
            plan.queries_per_request,
            table.shape[0],
            max_partial_bytes=max_partial_bytes,
            fits_logits=plan.fits_logits,
        )
        if not (preferred or warming):
            return False
    if not can_use_prefill_topk(
        *inputs,
        page_size=page_size,
        block_topk=block_topk,
        max_partial_bytes=max_partial_bytes,
    ):
        return False
    if plan is None:
        return True
    # Short warmups prepare the native module but retain their normal route.
    module = load_prefill_topk(query.device, query.dtype, required=False)
    return preferred and module is not None
