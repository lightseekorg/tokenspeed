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

"""KPool cache planning, writes, and sparse-history selection for DSA."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from tokenspeed_kernel.ops.attention.dsa import dsa_merge_candidates
from tokenspeed_kernel.ops.attention.kpool import (
    kpool_decode_append,
    kpool_decode_expand_pools,
    kpool_decode_select_candidates,
    kpool_decode_topk,
    kpool_expand_pools,
    kpool_prefill_select_pools,
    kpool_prefill_tail_write,
    kpool_prefill_write,
)
from tokenspeed_kernel.ops.tuning import is_warming_up

from tokenspeed.runtime.distributed.comm_ops import all_gather_single
from tokenspeed.runtime.layers.attention.dsa.utils import DsaPrefillTopK
from tokenspeed.runtime.utils.env import global_server_args_dict

if TYPE_CHECKING:
    from tokenspeed.runtime.execution.context import ForwardContext


@dataclass(frozen=True)
class KPoolWritePlan:
    """Physical pooled-index writes and request-local tail updates."""

    pool_req_ids: torch.Tensor
    pool_n_from_tail: torch.Tensor
    pool_chunk_src: torch.Tensor
    pool_tail_logical_base: torch.Tensor
    pool_write_slots: torch.Tensor
    tail_req_ids: torch.Tensor
    tail_chunk_src: torch.Tensor
    tail_dst_positions: torch.Tensor
    tail_write_counts: torch.Tensor
    request_slots: torch.Tensor


@dataclass(frozen=True)
class KPoolPrefillPlan:
    """Layer-invariant KPool cache-write and ragged-selection metadata."""

    write: KPoolWritePlan
    num_prefill_tokens: int
    positions: torch.Tensor
    query_start_loc: torch.Tensor
    req_ids: torch.Tensor
    causal_lens: torch.Tensor
    pool_workspace_slots: torch.Tensor
    row_starts: torch.Tensor
    row_ends: torch.Tensor
    max_num_pools: int


# A prefill round splits its rows once the selection's work, rows times the
# batch's max_num_pools (the window every row's selection spans), reaches
# this many (row, pool) pairs. Each rank then selects only its share of the
# rows, but the split adds a fixed cost per layer (the all-gather of the pool
# ids, the re-ordering and extra launches) that only a large enough
# selection repays. Measured on the current selection kernels; re-measure
# when they change (docs/design/cache-concepts.md, "Splitting a KPool
# selection").
_PREFILL_SPLIT_MIN_ROW_POOLS = 1 << 24


# A decode round splits its rows' pages once it has this many rows. Each rank
# then scores only its share of every row's pages, a saving that grows with
# the rows and their histories, but the split adds a fixed cost per layer
# (the candidate selection, the all-gather and the merge). A captured graph
# sees only its row count, not the histories, so the gate is a row count
# chosen for typical serving histories. Measured on the current selection
# kernels; re-measure when they change (docs/design/cache-concepts.md,
# "Splitting a KPool selection").
_DECODE_SPLIT_MIN_ROWS = 96


@dataclass(frozen=True)
class KPoolDecodeAppendOperands:
    """A decode step's KPool append operands for one layer.

    Attributes:
        tail_k, tail_gate: The layer's request-local key and gate rings.
        seq_lens: The decode requests' lengths after the step (the backend's
            ``seq_lens_k`` rows).
        request_slots: The requests' pool rows (int64, as the runtime holds
            them).
        index_table: The requests' index page table rows.
        index_values, index_scales: The layer's index plane views.
    """

    tail_k: torch.Tensor
    tail_gate: torch.Tensor
    seq_lens: torch.Tensor
    request_slots: torch.Tensor
    index_table: torch.Tensor
    index_values: torch.Tensor
    index_scales: torch.Tensor


@dataclass(frozen=True)
class KPoolRowShare:
    """One attention-TP rank's rows of a split prefill selection.

    Rank ``r`` of ``P`` selects plan rows ``r, r + P, r + 2P, ...``. A row's
    selection cost follows its visible pools, and striding hands every rank
    the same mix of every request's rows, whatever the batch's prefixes.
    Share rows past the plan's live rows are empty (no visible pools), so
    every rank selects and gathers ``rows_per_rank`` rows.
    """

    rows_per_rank: int
    # The plan row of each share row (0 for an empty one), int64.
    rows: torch.Tensor
    # The plan's per-row selection inputs at ``rows``, empty rows zeroed.
    req_ids: torch.Tensor
    causal_lens: torch.Tensor
    row_starts: torch.Tensor
    row_ends: torch.Tensor


def splits_prefill_rows(
    *, num_rows: int, max_num_pools: int, topk_pools: int, tp_size: int
) -> bool:
    """Whether the attention-TP ranks split a prefill selection's rows.

    Host values equal on every rank of the group, so all ranks gather
    together. A batch whose rows select every pool scores nothing to split.
    """
    return (
        tp_size > 1
        and max_num_pools > topk_pools
        and num_rows * max_num_pools >= _PREFILL_SPLIT_MIN_ROW_POOLS
    )


def splits_decode_pages(*, num_rows: int, tp_size: int) -> bool:
    """Whether the attention-TP ranks split a decode selection's pages.

    The row count is static per captured graph and equal on every rank of
    the group, so all ranks gather together in every replay.
    """
    return tp_size > 1 and num_rows >= _DECODE_SPLIT_MIN_ROWS


def select_kpool_decode_pools_split(
    query: torch.Tensor,
    weights: torch.Tensor,
    index_cache: torch.Tensor,
    history_table: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    tp_group: tuple[int, ...],
    tp_rank: int,
    pool_size: int,
    topk_pools: int,
    softmax_scale: float,
    q_len_per_req: int,
    max_seq_len: int,
) -> torch.Tensor:
    """Decode rows' selected pool ids, the rows' pages split over ``tp_group``.

    Rank ``r`` scores every row's index pages ``r, r + P, ...`` and keeps
    their ``topk_pools`` best with scores; one all-gather hands every rank
    every rank's candidates, and each merges them to the rows' global
    ``topk_pools`` best (``dsa_merge_candidates``, identical on every rank).
    A rank scores a pool as the whole-row selection does, so the merge
    selects the pools a whole-row selection does (up to pools tied at a
    row's threshold within FP32 rounding).
    """
    candidates, scores = kpool_decode_select_candidates(
        query,
        index_cache,
        weights,
        seq_lens,
        history_table,
        part=tp_rank,
        num_parts=len(tp_group),
        pool_size=pool_size,
        page_size=index_cache.shape[1],
        topk_pools=topk_pools,
        softmax_scale=softmax_scale,
        q_len_per_req=q_len_per_req,
        apply_relu=True,
        max_seq_len=max_seq_len,
    )
    # (pool id, score bits) records, the merge's rank-major input.
    records = torch.stack((candidates, scores.view(torch.int32)), dim=-1)
    gathered = torch.empty(
        (len(tp_group), *records.shape), dtype=records.dtype, device=records.device
    )
    all_gather_single(gathered, records, tp_group)
    pool_ids, _ = dsa_merge_candidates(gathered, topk=topk_pools, solution=None)
    return pool_ids


def build_kpool_row_share(
    plan: KPoolPrefillPlan, *, tp_size: int, tp_rank: int
) -> KPoolRowShare:
    """This rank's strided share of ``plan``'s live rows (see KPoolRowShare)."""
    rows_per_rank = -(-plan.num_prefill_tokens // tp_size)
    device = plan.req_ids.device
    steps = (
        torch.arange(rows_per_rank, dtype=torch.int64, device=device) * tp_size
        + tp_rank
    )
    live = steps < plan.num_prefill_tokens
    rows = torch.where(live, steps, 0)

    def take(values: torch.Tensor) -> torch.Tensor:
        return torch.where(live, values.index_select(0, rows), 0).to(torch.int32)

    return KPoolRowShare(
        rows_per_rank=rows_per_rank,
        rows=rows,
        req_ids=take(plan.req_ids),
        causal_lens=take(plan.causal_lens),
        row_starts=take(plan.row_starts),
        row_ends=take(plan.row_ends),
    )


def select_kpool_prefill_pools(
    query: torch.Tensor,
    weights: torch.Tensor,
    index_cache: torch.Tensor,
    history_table: torch.Tensor,
    *,
    plan: KPoolPrefillPlan,
    share: KPoolRowShare | None,
    tp_group: tuple[int, ...],
    pool_size: int,
    topk_pools: int,
    softmax_scale: float,
    max_logits_bytes: int,
) -> torch.Tensor:
    """Every plan row's selected pool ids, int32 ``[query rows, topk_pools]``.

    Without a ``share`` this rank selects every row. With one it selects its
    share of ``tp_group``'s rows, the group all-gathers the shares' ids, and
    this puts them back in plan row order. Each row's ids are those a
    whole-batch selection gives it (up to pools tied at its threshold within
    FP32 rounding): ``kpool_prefill_select_pools`` selects rows
    independently under the batch's ``max_num_pools``.
    """

    def select(
        rows: torch.Tensor | None,
        req_ids: torch.Tensor,
        causal_lens: torch.Tensor,
        row_starts: torch.Tensor,
        row_ends: torch.Tensor,
    ) -> torch.Tensor:
        return kpool_prefill_select_pools(
            query.contiguous() if rows is None else query.index_select(0, rows),
            index_cache,
            weights if rows is None else weights.index_select(0, rows),
            history_table,
            req_ids=req_ids,
            causal_lens=causal_lens,
            pool_workspace_slots=plan.pool_workspace_slots,
            row_starts=row_starts,
            row_ends=row_ends,
            max_num_pools=plan.max_num_pools,
            pool_size=pool_size,
            page_size=index_cache.shape[1],
            topk_pools=topk_pools,
            softmax_scale=softmax_scale,
            apply_relu=True,
            max_logits_bytes=max_logits_bytes,
        )

    if share is None:
        return select(
            None, plan.req_ids, plan.causal_lens, plan.row_starts, plan.row_ends
        )
    local = select(
        share.rows,
        share.req_ids,
        share.causal_lens,
        share.row_starts,
        share.row_ends,
    )
    tp_size = len(tp_group)
    gathered = torch.empty(
        (tp_size, share.rows_per_rank, topk_pools),
        dtype=local.dtype,
        device=local.device,
    )
    all_gather_single(gathered, local, tp_group)
    # Rank r's i-th row is plan row i * tp_size + r. Rows past the live ones
    # are padding, whose zero causal length expands to nothing.
    capacity = query.shape[0]
    striped = tp_size * share.rows_per_rank
    pool_ids = torch.empty(
        (max(capacity, striped), topk_pools), dtype=local.dtype, device=local.device
    )
    pool_ids[:striped].view(share.rows_per_rank, tp_size, topk_pools).copy_(
        gathered.transpose(0, 1)
    )
    return pool_ids[:capacity]


def dsa_prefill_host_lengths(metadata: Any, num_extends: int) -> tuple[int, int]:
    """Return prefill token count and maximum sequence length from CPU mirrors."""
    prefix = metadata.extend_prefix_lens_cpu[:num_extends]
    extend = metadata.extend_seq_lens_cpu[:num_extends]
    if prefix.device.type != "cpu" or extend.device.type != "cpu":
        raise RuntimeError("DSA prefill length mirrors must remain on CPU")
    prefix_lens = [int(value) for value in prefix]
    extend_lens = [int(value) for value in extend]
    return sum(extend_lens), max(
        (p + e for p, e in zip(prefix_lens, extend_lens)), default=0
    )


# Each uploaded plan array starts on a 16-byte boundary: Triton specializes a
# pointer argument on that alignment, so a packed view at another offset
# would compile a second kernel variant.
_PLAN_ALIGNMENT_BYTES = 16


def _upload_plan_arrays(
    parts: tuple[np.ndarray, ...], device: torch.device
) -> tuple[torch.Tensor, ...]:
    """Copy host plan arrays to ``device`` in one non-blocking transfer.

    The arrays are built and staged with NumPy, which stays on this thread:
    small torch CPU ops can fork the whole intra-op thread pool, which costs
    milliseconds per op on a many-core host.

    Args:
        parts: 1-D host arrays in their final dtypes.
        device: Where the plan lives.

    Returns:
        Contiguous views on ``device``, one per part, each 16-byte aligned.
    """
    pin = device.type == "cuda"
    if pin and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("a KPool plan cannot be uploaded under CUDA graph capture")
    offsets = []
    total = 0
    for part in parts:
        offsets.append(total)
        total += -(-part.nbytes // _PLAN_ALIGNMENT_BYTES) * _PLAN_ALIGNMENT_BYTES
    # Pinned staging lets the transfer skip waiting for the stream (see
    # host_to_device); the caching host allocator keeps the buffer until the
    # copy has landed.
    host = torch.empty(max(total, 1), dtype=torch.uint8, pin_memory=pin)
    staging = host.numpy()
    for part, offset in zip(parts, offsets):
        staging[offset : offset + part.nbytes] = np.ascontiguousarray(part).view(
            np.uint8
        )
    uploaded = host.to(device, non_blocking=True)
    return tuple(
        uploaded[offset : offset + part.nbytes].view(_TORCH_DTYPES[part.dtype])
        for part, offset in zip(parts, offsets)
    )


_TORCH_DTYPES = {np.dtype(np.int32): torch.int32, np.dtype(np.int64): torch.int64}


def _segment_offsets(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For segments of ``counts`` elements laid end to end, each element's
    segment and its offset inside it."""
    segment = np.repeat(np.arange(counts.size, dtype=np.int64), counts)
    starts = np.cumsum(counts) - counts
    return segment, np.arange(segment.size, dtype=np.int64) - starts[segment]


def _write_plan_host(
    starts: np.ndarray, offsets: np.ndarray, kpool: int
) -> tuple[np.ndarray, ...]:
    """The host arrays of a ``KPoolWritePlan``, before the page lookup.

    Each request of ``length = offsets[r + 1] - offsets[r]`` new tokens from
    position ``starts[r]`` completes the pools its tokens fill: the first
    takes its first ``starts[r] % kpool`` keys from the request's tail. The
    tokens past the last completed pool go to the tail.

    Returns:
        ``(pool_req_ids, pool_n_from_tail, pool_chunk_src,
        pool_tail_logical_base, pool_ids, tail_req_ids, tail_chunk_src,
        tail_dst_positions, tail_write_counts)``.
    """
    lengths = np.maximum(offsets[1:] - offsets[:-1], 0)
    first_slot = starts % kpool
    base_pool = starts // kpool
    num_pools = np.where(lengths > 0, (starts + lengths) // kpool - base_pool, 0)
    consumed = np.where(num_pools > 0, num_pools * kpool - first_slot, 0)
    tail_count = np.where(lengths > 0, lengths - consumed, 0)

    pool_req, pool_index = _segment_offsets(num_pools)
    pool_ids = base_pool[pool_req] + pool_index
    pool_n_from_tail = np.where(pool_index == 0, first_slot[pool_req], 0)
    # The first pool reads the chunk from its start, after its tail keys.
    src_local = np.where(
        pool_index == 0, 0, kpool - first_slot[pool_req] + (pool_index - 1) * kpool
    )
    tail_req = np.flatnonzero(tail_count > 0)
    return (
        pool_req.astype(np.int32),
        pool_n_from_tail.astype(np.int32),
        (offsets[:-1][pool_req] + src_local).astype(np.int64),
        (pool_ids * kpool).astype(np.int64),
        pool_ids.astype(np.int64),
        tail_req.astype(np.int32),
        (offsets[1:][tail_req] - tail_count[tail_req]).astype(np.int64),
        (starts[tail_req] + consumed[tail_req]).astype(np.int64),
        tail_count[tail_req].astype(np.int32),
    )


def _pool_slots(
    req_ids: torch.Tensor,
    pool_ids: torch.Tensor,
    index_block_table: torch.Tensor,
    index_rows_per_page: int,
) -> torch.Tensor:
    """Physical index-cache slots of the given requests' logical pools."""
    if pool_ids.numel() == 0:
        return torch.empty(0, dtype=torch.int64, device=index_block_table.device)
    pages = index_block_table[
        req_ids.to(torch.int64),
        torch.div(pool_ids, index_rows_per_page, rounding_mode="floor"),
    ].to(torch.int64)
    return pages * index_rows_per_page + torch.remainder(pool_ids, index_rows_per_page)


def build_kpool_prefill_plan(
    *,
    prefix_lens_cpu: torch.Tensor,
    extend_lens_cpu: torch.Tensor,
    index_block_table: torch.Tensor,
    request_slots: torch.Tensor,
    kpool: int,
    index_rows_per_page: int,
    token_capacity: int | None = None,
) -> KPoolPrefillPlan:
    """Build cache-write and ragged-selection metadata for a prefill batch.

    The per-token and per-request arrays are computed with vectorized host
    ops and uploaded together without blocking. The selection workspace, a
    row per completed pool of every request's whole history, is laid out on
    the device from per-request offsets, so a long history uploads nothing
    per pool.

    Args:
        prefix_lens_cpu: Per-request prefix lengths on CPU.
        extend_lens_cpu: Per-request extend lengths on CPU.
        index_block_table: Logical-pool-page to physical-index-page table.
        request_slots: Stable request-pool row for each batch request.
        kpool: Raw tokens represented by one compressed index row.
        index_rows_per_page: Compressed rows stored in one index page.
        token_capacity: Optional fixed token-row capacity. Rows after the real
            prefill tokens are emitted as inactive padding metadata.

    Returns:
        Cache-write metadata plus the ragged selection workspace mapping.
    """
    if prefix_lens_cpu.device.type != "cpu" or extend_lens_cpu.device.type != "cpu":
        raise RuntimeError("KPool prefill plans require scheduler CPU length mirrors")
    starts = prefix_lens_cpu.numpy().astype(np.int64)
    lengths = extend_lens_cpu.numpy().astype(np.int64)
    if starts.size != lengths.size:
        raise ValueError(
            "KPool prefix and extend length counts differ: "
            f"{starts.size} != {lengths.size}"
        )
    if (starts < 0).any() or (lengths < 0).any():
        raise ValueError(
            "KPool prefill lengths must be non-negative, got "
            f"prefix={starts.tolist()}, extend={lengths.tolist()}"
        )

    query_offsets = np.concatenate(([0], np.cumsum(lengths))).astype(np.int64)
    num_prefill_tokens = int(query_offsets[-1])
    if token_capacity is None:
        token_capacity = num_prefill_tokens
    token_capacity = int(token_capacity)
    if token_capacity < num_prefill_tokens:
        raise ValueError(
            "KPool token capacity is smaller than the prefill token count: "
            f"capacity={token_capacity}, tokens={num_prefill_tokens}"
        )
    # Each request's history completes final_num_pools pools; its workspace
    # rows follow the earlier requests'.
    final_num_pools = (starts + lengths) // kpool
    workspace_offsets = np.concatenate(([0], np.cumsum(final_num_pools))).astype(
        np.int64
    )
    max_num_pools = int(final_num_pools.max()) if final_num_pools.size else 0

    # Padding rows past the real tokens stay zero: an empty range makes
    # selection a no-op, and a zero causal length keeps selected-slot
    # attention from reading cache entries for them.
    req, offset = _segment_offsets(lengths)
    causal = starts[req] + offset + 1
    token_arrays = np.zeros((5, token_capacity), dtype=np.int32)
    positions, req_ids, causal_lens, row_starts, row_ends = token_arrays
    positions[:num_prefill_tokens] = causal - 1
    req_ids[:num_prefill_tokens] = req
    causal_lens[:num_prefill_tokens] = causal
    row_starts[:num_prefill_tokens] = workspace_offsets[:-1][req]
    row_ends[:num_prefill_tokens] = workspace_offsets[:-1][req] + causal // kpool

    device = index_block_table.device
    write_parts = _write_plan_host(starts, query_offsets, kpool)
    uploaded = _upload_plan_arrays(
        (
            *write_parts,
            *token_arrays,
            query_offsets.astype(np.int32),
            workspace_offsets,
        ),
        device,
    )
    (
        pool_req_ids,
        pool_n_from_tail,
        pool_chunk_src,
        pool_tail_logical_base,
        pool_ids,
        tail_req_ids,
        tail_chunk_src,
        tail_dst_positions,
        tail_write_counts,
        positions,
        req_ids,
        causal_lens,
        row_starts,
        row_ends,
        query_start_loc,
        device_workspace_offsets,
    ) = uploaded

    # Workspace row w belongs to the request whose offsets bracket it, at
    # that request's pool w - offset.
    rows = torch.arange(int(workspace_offsets[-1]), dtype=torch.int64, device=device)
    workspace_req = torch.searchsorted(device_workspace_offsets[1:], rows, right=True)
    workspace_pool = rows - device_workspace_offsets[workspace_req]
    write = KPoolWritePlan(
        pool_req_ids=pool_req_ids,
        pool_n_from_tail=pool_n_from_tail,
        pool_chunk_src=pool_chunk_src,
        pool_tail_logical_base=pool_tail_logical_base,
        pool_write_slots=_pool_slots(
            pool_req_ids, pool_ids, index_block_table, index_rows_per_page
        ),
        tail_req_ids=tail_req_ids,
        tail_chunk_src=tail_chunk_src,
        tail_dst_positions=tail_dst_positions,
        tail_write_counts=tail_write_counts,
        request_slots=request_slots.to(device=device, dtype=torch.int64),
    )
    return KPoolPrefillPlan(
        write=write,
        num_prefill_tokens=num_prefill_tokens,
        positions=positions,
        query_start_loc=query_start_loc,
        req_ids=req_ids,
        causal_lens=causal_lens,
        pool_workspace_slots=_pool_slots(
            workspace_req, workspace_pool, index_block_table, index_rows_per_page
        ),
        row_starts=row_starts,
        row_ends=row_ends,
        max_num_pools=max_num_pools,
    )


def _warm_prefill_tail_write(
    key: torch.Tensor,
    gate: torch.Tensor,
    tail_k: torch.Tensor,
    tail_gate: torch.Tensor,
    pool_size: int,
) -> None:
    """Compile the prefill tail write over one inactive row, which writes
    nothing: no live count and a negative destination slot. Its metadata
    take the dtypes of a ``KPoolWritePlan``'s tail arrays."""
    device = key.device
    zeros = torch.zeros(1, dtype=torch.int64, device=device)
    kpool_prefill_tail_write(
        key,
        gate,
        tail_k,
        tail_gate,
        zeros,
        torch.full((1,), -1, dtype=torch.int64, device=device),
        zeros,
        torch.zeros(1, dtype=torch.int32, device=device),
        pool_size=pool_size,
    )


class KPoolRuntime:
    """Own KPool-derived state and operations for a DSA backend.

    ``tp_group`` is the attention-TP group, every rank of which holds the
    same indexer queries and index cache. A long prefill selection splits
    its rows over the group (:class:`KPoolRowShare`), a decode round every
    row's index pages (:func:`select_kpool_decode_pools_split`); a group of
    one rank selects every row whole.
    """

    def __init__(
        self,
        pool_size: int,
        index_topk: int,
        *,
        tp_group: tuple[int, ...],
        tp_rank: int,
    ) -> None:
        if not 0 <= tp_rank < len(tp_group):
            raise ValueError(f"tp_rank {tp_rank} is outside the group {tp_group}")
        self.pool_size = pool_size
        self.index_topk = index_topk
        self.tp_group = tp_group
        self.tp_rank = tp_rank
        self.prefill_plan: KPoolPrefillPlan | None = None
        # This rank's rows of the forward's prefill selection, or None when
        # every rank selects every row.
        self.prefill_row_share: KPoolRowShare | None = None
        self.req_pool_indices: torch.Tensor | None = None

    def reset_forward(self, req_pool_indices: torch.Tensor | None = None) -> None:
        """Reset KPool state for a new forward."""
        self.prefill_plan = None
        self.prefill_row_share = None
        self.req_pool_indices = req_pool_indices

    def ensure_prefill_plan(
        self,
        ctx: ForwardContext,
        backend: Any,
        layer_id: int,
        token_capacity: int | None = None,
    ) -> None:
        """Build the layer-invariant prefill plan once for the current forward."""
        if ctx.num_extends <= 0 or self.prefill_plan is not None:
            return

        metadata = backend.chunked_prefill_metadata
        index_table = backend.kpool_prefill_page_table(ctx.num_extends)
        # Only the index plane's shape: get_kpool_buffers would wait for the
        # layer's Host load here, before the projections that can overlap it.
        pool = ctx.token_to_kv_pool
        index_cache = pool.arena.compute_field(pool.layer_fields[layer_id, "index_k"])
        # The slots come from the backend's per-forward publication, not the
        # prefill metadata: paged leaves' metadata carries no pool indices.
        if self.req_pool_indices is None:
            raise RuntimeError("DSA KPool prefill requires request-pool indices")
        self.prefill_plan = build_kpool_prefill_plan(
            prefix_lens_cpu=metadata.extend_prefix_lens_cpu[: ctx.num_extends],
            extend_lens_cpu=metadata.extend_seq_lens_cpu[: ctx.num_extends],
            index_block_table=index_table,
            request_slots=self.req_pool_indices[: ctx.num_extends],
            kpool=self.pool_size,
            index_rows_per_page=index_cache.shape[1],
            token_capacity=token_capacity,
        )
        if splits_prefill_rows(
            num_rows=self.prefill_plan.num_prefill_tokens,
            max_num_pools=self.prefill_plan.max_num_pools,
            topk_pools=self.index_topk // self.pool_size,
            tp_size=len(self.tp_group),
        ):
            self.prefill_row_share = build_kpool_row_share(
                self.prefill_plan, tp_size=len(self.tp_group), tp_rank=self.tp_rank
            )

    def write_prefill(
        self,
        *,
        key: torch.Tensor,
        gate: torch.Tensor,
        compress_ape: torch.Tensor,
        ctx: ForwardContext,
        backend: Any,
        layer_id: int,
    ) -> None:
        """Write completed prefill pools and preserve their incomplete tails."""
        pool = ctx.token_to_kv_pool
        index_cache, tail_k, tail_gate = pool.get_kpool_buffers(layer_id)
        shared_plan = self.prefill_plan
        if shared_plan is None:
            raise RuntimeError("DSA KPool prefill plan was not initialized")
        plan = shared_plan.write

        num_pools = plan.pool_write_slots.numel()
        if num_pools > 0:
            offsets = torch.arange(
                self.pool_size,
                dtype=torch.int64,
                device=key.device,
            ).unsqueeze(0)
            from_tail = offsets < plan.pool_n_from_tail.to(torch.int64).unsqueeze(1)
            tail_rows = torch.remainder(
                plan.pool_tail_logical_base.unsqueeze(1) + offsets,
                tail_k.shape[1],
            )
            request_slots = plan.request_slots.index_select(
                0, plan.pool_req_ids.to(torch.int64)
            )
            tail_keys = tail_k[request_slots.unsqueeze(1), tail_rows]
            tail_scores = tail_gate[request_slots.unsqueeze(1), tail_rows]
            chunk_rows = plan.pool_chunk_src.unsqueeze(1) + torch.clamp(
                offsets - plan.pool_n_from_tail.to(torch.int64).unsqueeze(1),
                min=0,
            )
            chunk_keys = key.index_select(0, chunk_rows.reshape(-1)).view(
                num_pools, self.pool_size, -1
            )
            chunk_scores = gate.index_select(0, chunk_rows.reshape(-1)).view(
                num_pools, self.pool_size, -1
            )
            slot_keys = torch.where(from_tail.unsqueeze(2), tail_keys, chunk_keys)
            slot_scores = torch.where(from_tail.unsqueeze(2), tail_scores, chunk_scores)
            index_values, index_scales = pool.index_k_block_views(index_cache)
            kpool_prefill_write(
                slot_keys.contiguous(),
                slot_scores.contiguous(),
                plan.pool_write_slots,
                index_values,
                index_scales,
                compress_ape,
            )

        if plan.tail_write_counts.numel() > 0:
            destination_slots = plan.request_slots.index_select(
                0, plan.tail_req_ids.to(torch.int64)
            )
            kpool_prefill_tail_write(
                key,
                gate,
                tail_k,
                tail_gate,
                plan.tail_chunk_src,
                destination_slots,
                plan.tail_dst_positions,
                plan.tail_write_counts,
                pool_size=self.pool_size,
            )
        elif is_warming_up():
            # The startup's extends fill whole pools and leave no tail.
            _warm_prefill_tail_write(key, gate, tail_k, tail_gate, self.pool_size)

    def decode_append_operands(
        self,
        *,
        ctx: ForwardContext,
        backend: Any,
        layer_id: int,
        num_reqs: int,
    ) -> KPoolDecodeAppendOperands:
        """The caches and metadata a decode step's KPool append of layer
        ``layer_id`` writes and reads for its ``num_reqs`` decode requests:
        the regular append's (:meth:`write_decode`), or the operands a
        decode monokernel appends with."""
        metadata = backend.forward_decode_metadata
        row_start = int(metadata.num_extends or 0)
        request_slots = self.req_pool_indices
        if request_slots is None:
            raise RuntimeError("DSA KPool decode requires request-pool indices")
        pool = ctx.token_to_kv_pool
        index_cache, tail_k, tail_gate = pool.get_kpool_buffers(layer_id)
        index_values, index_scales = pool.index_k_block_views(index_cache)
        return KPoolDecodeAppendOperands(
            tail_k=tail_k,
            tail_gate=tail_gate,
            seq_lens=metadata.seq_lens_k[row_start : row_start + num_reqs],
            request_slots=request_slots[row_start : row_start + num_reqs],
            index_table=backend.kpool_decode_page_table(row_start, num_reqs),
            index_values=index_values,
            index_scales=index_scales,
        )

    def write_decode(
        self,
        *,
        key: torch.Tensor,
        gate: torch.Tensor,
        compress_ape: torch.Tensor,
        ctx: ForwardContext,
        backend: Any,
        layer_id: int,
        num_reqs: int,
        q_len_per_req: int,
    ) -> None:
        """Append decode tokens to request tails and flush completed pools."""
        operands = self.decode_append_operands(
            ctx=ctx, backend=backend, layer_id=layer_id, num_reqs=num_reqs
        )
        keys = key.view(num_reqs, q_len_per_req, -1)
        gates = gate.view(num_reqs, q_len_per_req, -1)

        kpool_decode_append(
            keys,
            gates,
            operands.tail_k,
            operands.tail_gate,
            operands.seq_lens.to(torch.int32),
            operands.request_slots.to(torch.int32),
            operands.index_table,
            operands.index_values,
            operands.index_scales,
            compress_ape,
        )

    def select_decode(
        self,
        *,
        query: torch.Tensor,
        weights: torch.Tensor,
        softmax_scale: float,
        ctx: ForwardContext,
        layer_id: int,
        seq_lens: torch.Tensor,
        page_table: torch.Tensor,
        q_len_per_req: int,
        decode_start: int,
        num_decode_tokens: int,
        out: torch.Tensor,
        lens_out: torch.Tensor,
    ) -> None:
        """Select decode history slots into caller-owned reusable workspaces.

        ``query`` and ``weights`` hold the forward's rows, of which the
        ``num_decode_tokens`` from ``decode_start`` decode; ``out`` and
        ``lens_out`` hold those decode rows' selections only.

        Long enough decode rounds split every row's pages over the
        attention-TP group (:func:`select_kpool_decode_pools_split`); the
        rest select each row whole on every rank.
        """
        if out.shape[0] != num_decode_tokens or lens_out.shape != (num_decode_tokens,):
            raise ValueError(
                f"decode selections of {num_decode_tokens} rows take "
                f"{tuple(out.shape)} and {tuple(lens_out.shape)} outputs"
            )
        history_table = page_table[: seq_lens.numel()]
        index_cache = ctx.token_to_kv_pool.get_kpool_buffers(layer_id)[0]
        rows = slice(decode_start, decode_start + num_decode_tokens)
        if splits_decode_pages(num_rows=num_decode_tokens, tp_size=len(self.tp_group)):
            pool_ids = select_kpool_decode_pools_split(
                query[rows].contiguous(),
                weights[rows],
                index_cache,
                history_table,
                seq_lens,
                tp_group=self.tp_group,
                tp_rank=self.tp_rank,
                pool_size=self.pool_size,
                topk_pools=self.index_topk // self.pool_size,
                softmax_scale=softmax_scale,
                q_len_per_req=q_len_per_req,
                max_seq_len=ctx.attn_backend.max_context_len,
            )
            kpool_decode_expand_pools(
                pool_ids,
                seq_lens,
                history_table,
                q_len_per_req=q_len_per_req,
                pool_size=self.pool_size,
                kv_page_size=ctx.token_to_kv_pool.arena.kv_page_size,
                append_tail=True,
                out=out,
                lens_out=lens_out,
            )
            return
        kpool_decode_topk(
            query[decode_start : decode_start + num_decode_tokens].contiguous(),
            index_cache,
            weights[decode_start : decode_start + num_decode_tokens],
            seq_lens,
            history_table,
            history_table,
            pool_size=self.pool_size,
            page_size=index_cache.shape[1],
            kv_page_size=ctx.token_to_kv_pool.arena.kv_page_size,
            topk_pools=self.index_topk // self.pool_size,
            softmax_scale=softmax_scale,
            q_len_per_req=q_len_per_req,
            max_seq_len=ctx.attn_backend.max_context_len,
            out=out,
            lens_out=lens_out,
        )

    def select_prefill(
        self,
        *,
        query: torch.Tensor,
        weights: torch.Tensor,
        softmax_scale: float,
        ctx: ForwardContext,
        backend: Any,
        layer_id: int,
        num_prefill_tokens: int,
    ) -> DsaPrefillTopK | None:
        """Select causal prefill history and return the generic DSA inputs."""
        if ctx.num_extends == 0:
            return None
        host_token_count, max_seq_len = dsa_prefill_host_lengths(
            backend.chunked_prefill_metadata, ctx.num_extends
        )
        if host_token_count != num_prefill_tokens:
            raise RuntimeError(
                "DSA KPool prefill token count mismatch: "
                f"metadata={host_token_count}, tokens={num_prefill_tokens}"
            )

        history_table = backend.kpool_prefill_page_table(ctx.num_extends)
        index_cache = ctx.token_to_kv_pool.get_kpool_buffers(layer_id)[0]
        shared_plan = self.prefill_plan
        if shared_plan is None:
            raise RuntimeError("DSA KPool prefill plan was not initialized")
        positions = shared_plan.positions
        if shared_plan.num_prefill_tokens != num_prefill_tokens:
            raise RuntimeError(
                "DSA KPool plan token count mismatch: "
                f"plan={shared_plan.num_prefill_tokens}, tokens={num_prefill_tokens}"
            )
        if positions.numel() != query.shape[0]:
            raise RuntimeError(
                "DSA KPool plan capacity mismatch: "
                f"plan={positions.numel()}, query_rows={query.shape[0]}"
            )
        pool_ids = select_kpool_prefill_pools(
            query,
            weights,
            index_cache,
            history_table,
            plan=shared_plan,
            share=self.prefill_row_share,
            tp_group=self.tp_group,
            pool_size=self.pool_size,
            topk_pools=self.index_topk // self.pool_size,
            softmax_scale=softmax_scale,
            max_logits_bytes=max(
                1,
                int(
                    global_server_args_dict["deepseek_v4_indexer_prefill_max_logits_mb"]
                ),
            )
            * 1024
            * 1024,
        )
        topk_slots, topk_lens = kpool_expand_pools(
            pool_ids,
            shared_plan.causal_lens,
            shared_plan.req_ids,
            history_table,
            pool_size=self.pool_size,
            kv_page_size=ctx.token_to_kv_pool.arena.kv_page_size,
            append_tail=True,
            out=None,
            lens_out=None,
        )
        return DsaPrefillTopK(
            topk_slots=topk_slots,
            topk_lens=topk_lens,
            kv_seq_lens=shared_plan.causal_lens,
            max_seq_len=max_seq_len,
        )
