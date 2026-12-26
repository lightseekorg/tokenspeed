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

"""Portable KPool decode and prefill selection entry points."""

from __future__ import annotations

import functools
from collections.abc import Callable

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.attention.kpool._triton.cache import (
    _triton_kpool_decode_append_impl,
    _triton_kpool_prefill_tail_write_impl,
    _triton_kpool_prefill_write_impl,
)
from tokenspeed_kernel.ops.attention.kpool._triton.expand import (
    expand_kpool_to_flat_kv,
)
from tokenspeed_kernel.ops.attention.kpool._triton.score import (
    score_kpool_dense,
    select_kpool_chunked,
)
from tokenspeed_kernel.platform import (
    CapabilityRequirement,
    current_platform,
    pdl_enabled,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

_DEFAULT_CHUNK_POOLS = 8192
_MAX_DENSE_LOGITS_BYTES = 64 * 1024 * 1024
_PERSISTENT_TOPK_POOLS = frozenset({512, 1024, 2048})

_TRAITS = {
    "head_dim": frozenset({128}),
    "page_size": frozenset({16, 64}),
    "pool_size": frozenset({2, 4, 8, 16}),
    "index_k_format": frozenset({"fp8_scaled"}),
    "score_activation": frozenset({"relu", "none"}),
    "topk_layout": frozenset({"global_slots"}),
}


@register_kernel(
    "attention",
    "kpool_prefill_write",
    name="triton_kpool_prefill_write",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=frozenset(
        {format_signature(slot_k=dense_tensor_format(torch.bfloat16))}
    ),
    traits={
        "head_dim": frozenset({128}),
        "pool_size": frozenset({2, 4, 8, 16}),
        "index_k_format": frozenset({"fp8_scaled"}),
        "rotate": frozenset({True}),
    },
    priority=Priority.PORTABLE,
)
def triton_kpool_prefill_write(
    slot_k: torch.Tensor,
    slot_score: torch.Tensor,
    write_slots: torch.Tensor,
    index_values: torch.Tensor,
    index_scales: torch.Tensor,
    ape: torch.Tensor,
) -> None:
    return _triton_kpool_prefill_write_impl(
        slot_k=slot_k,
        slot_score=slot_score,
        write_slots=write_slots,
        index_values=index_values,
        index_scales=index_scales,
        ape=ape,
    )


@register_kernel(
    "attention",
    "kpool_prefill_tail_write",
    name="triton_kpool_prefill_tail_write",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=frozenset({format_signature(k=dense_tensor_format(torch.bfloat16))}),
    traits={
        "head_dim": frozenset({128}),
        "pool_size": frozenset({2, 4, 8, 16}),
    },
    priority=Priority.PORTABLE,
)
def triton_kpool_prefill_tail_write(
    k: torch.Tensor,
    gate: torch.Tensor,
    tail_k: torch.Tensor,
    tail_gate: torch.Tensor,
    source_starts: torch.Tensor,
    destination_slots: torch.Tensor,
    destination_positions: torch.Tensor,
    valid_counts: torch.Tensor,
    *,
    pool_size: int,
) -> None:
    return _triton_kpool_prefill_tail_write_impl(
        k=k,
        gate=gate,
        tail_k=tail_k,
        tail_gate=tail_gate,
        source_starts=source_starts,
        destination_slots=destination_slots,
        destination_positions=destination_positions,
        valid_counts=valid_counts,
        pool_size=pool_size,
    )


@register_kernel(
    "attention",
    "kpool_decode_append",
    name="triton_kpool_decode_append",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=frozenset({format_signature(k=dense_tensor_format(torch.bfloat16))}),
    traits={
        "head_dim": frozenset({128}),
        "pool_size": frozenset({2, 4, 8, 16}),
        "index_k_format": frozenset({"fp8_scaled"}),
        "rotate": frozenset({True}),
    },
    priority=Priority.PERFORMANT,
)
def triton_kpool_decode_append(
    k: torch.Tensor,
    gate: torch.Tensor,
    tail_k: torch.Tensor,
    tail_gate: torch.Tensor,
    seq_lens: torch.Tensor,
    request_slots: torch.Tensor,
    index_block_table: torch.Tensor,
    index_values: torch.Tensor,
    index_scales: torch.Tensor,
    ape: torch.Tensor,
) -> None:
    return _triton_kpool_decode_append_impl(
        k=k,
        gate=gate,
        tail_k=tail_k,
        tail_gate=tail_gate,
        seq_lens=seq_lens,
        request_slots=request_slots,
        index_block_table=index_block_table,
        index_values=index_values,
        index_scales=index_scales,
        ape=ape,
    )


@functools.lru_cache(maxsize=1)
def _load_gvr_topk():
    from tokenspeed_kernel.ops.attention.dsa import gvr_topk

    return gvr_topk


def _use_gvr_topk(topk_pools: int) -> bool:
    # The FP32 prefill fallback stores four int32 indices per vector.
    return topk_pools % 4 == 0 and _load_gvr_topk().has_gvr_topk()


def warmup_dense_kpool_decode_fallback(topk_pools: int, device: torch.device) -> None:
    """Warm the first dense decode of a server that only prefills during startup."""
    if _use_gvr_topk(topk_pools):
        from tokenspeed_kernel.platform import pdl_enabled

        _load_gvr_topk().warmup_gvr_prefill_topk(
            topk_pools, torch.float32, device, pdl=pdl_enabled(), deterministic=False
        )


@functools.lru_cache(maxsize=1)
def _load_persistent_topk():
    try:
        from tokenspeed_kernel.ops.attention.dsa.cuda import (
            has_ragged_decode_topk,
            ragged_decode_topk,
        )
    except Exception:
        return None, (lambda: False)
    return ragged_decode_topk, has_ragged_decode_topk


@triton.jit(
    # The draft and verify forwards run 1 and K + 1 query rows a request:
    # runtime, so both share one binary. A mixed batch's decode lengths are
    # a slice at its first decode request.
    do_not_specialize=["num_tokens", "q_len_per_req", "max_num_pools"],
    do_not_specialize_on_alignment=["seq_lens"],
)
def _kpool_decode_metadata_kernel(
    seq_lens,
    req_ids,
    causal_lens,
    pool_lens,
    num_tokens,
    max_num_pools,
    q_len_per_req,
    POOL_SIZE: tl.constexpr,
    WRITE_POOL_LENS: tl.constexpr,
    CLAMP_POOL_LENS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = token < num_tokens
    req = token // q_len_per_req
    q_offset = token - req * q_len_per_req
    seq_len = tl.load(seq_lens + req, mask=mask, other=0).to(tl.int32)
    causal_len = tl.maximum(
        seq_len - (q_len_per_req - 1) + q_offset,
        0,
    )
    tl.store(req_ids + token, req, mask=mask)
    tl.store(causal_lens + token, causal_len, mask=mask)
    if WRITE_POOL_LENS:
        plen = causal_len // POOL_SIZE
        if CLAMP_POOL_LENS:
            plen = tl.minimum(plen, max_num_pools)
        tl.store(pool_lens + token, plen, mask=mask)


def _prepare_kpool_decode_metadata(
    seq_lens: torch.Tensor,
    num_tokens: int,
    q_len_per_req: int,
    *,
    pool_size: int = 1,
    max_num_pools: int | None = None,
    pool_lens_out: torch.Tensor | None = None,
    clamp_pool_lens: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build request ids, visible lengths, and optional clamped pool counts in one launch."""
    req_ids = torch.empty(num_tokens, dtype=torch.int32, device=seq_lens.device)
    causal_lens = torch.empty_like(req_ids)
    # One block size for every batch: a token count per binary would compile
    # on the forward thread.
    block = 256
    _kpool_decode_metadata_kernel[(triton.cdiv(num_tokens, block),)](
        seq_lens,
        req_ids,
        causal_lens,
        pool_lens_out if pool_lens_out is not None else causal_lens,
        num_tokens=num_tokens,
        max_num_pools=int(max_num_pools) if max_num_pools is not None else 0,
        q_len_per_req=q_len_per_req,
        POOL_SIZE=int(pool_size),
        WRITE_POOL_LENS=pool_lens_out is not None,
        CLAMP_POOL_LENS=clamp_pool_lens and max_num_pools is not None,
        BLOCK=block,
        num_warps=1,
        num_stages=1,
    )
    return req_ids, causal_lens


@triton.jit(
    do_not_specialize=["num_tokens", "part", "num_parts"],
)
def _kpool_decode_part_metadata_kernel(
    seq_lens,
    req_ids,
    part_causal_lens,
    part_pools,
    num_tokens,
    part,
    num_parts,
    q_len_per_req: tl.constexpr,
    pool_size: tl.constexpr,
    page_size: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # A row's part holds its visible pools on index pages part, part + P, ...
    token = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = token < num_tokens
    req = token // q_len_per_req
    q_offset = token - req * q_len_per_req
    seq_len = tl.load(seq_lens + req, mask=mask, other=0).to(tl.int32)
    causal_len = tl.maximum(seq_len - (q_len_per_req - 1) + q_offset, 0)
    pools = causal_len // pool_size
    full_pages = pools // page_size
    # Pages k < full_pages with k % num_parts == part; never negative for
    # part < num_parts.
    owned_full_pages = (full_pages - part + num_parts - 1) // num_parts
    partial = tl.where(full_pages % num_parts == part, pools % page_size, 0)
    owned = owned_full_pages * page_size + partial
    tl.store(req_ids + token, req, mask=mask)
    tl.store(part_causal_lens + token, owned * pool_size, mask=mask)
    tl.store(part_pools + token, owned, mask=mask)


@triton.jit(
    do_not_specialize=["logits_stride", "part", "num_parts"],
)
def _kpool_part_candidates_kernel(
    logits,
    positions,
    part_pools,
    pools_out,
    scores_out,
    logits_stride,
    part,
    num_parts,
    page_size: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # A row's selected local columns as request-local pool ids with scores:
    # local page k of part p is the row's page k * num_parts + p.
    row = tl.program_id(0)
    ranks = tl.arange(0, BLOCK)
    in_topk = ranks < TOPK
    column = tl.load(positions + row * TOPK + ranks, mask=in_topk, other=-1)
    valid = in_topk & (column >= 0) & (column < tl.load(part_pools + row))
    score = tl.load(
        logits + row.to(tl.int64) * logits_stride + column,
        mask=valid,
        other=-float("inf"),
    )
    local_page = column // page_size
    pool = (local_page * num_parts + part) * page_size + column - local_page * page_size
    tl.store(pools_out + row * TOPK + ranks, tl.where(valid, pool, -1), mask=in_topk)
    tl.store(
        scores_out + row * TOPK + ranks,
        tl.where(valid, score, -float("inf")),
        mask=in_topk,
    )


def _select_part_candidates_dense(
    q: torch.Tensor,
    pooled_k_cache: torch.Tensor,
    weights: torch.Tensor,
    seq_lens: torch.Tensor,
    index_block_table: torch.Tensor,
    *,
    part: int,
    num_parts: int,
    pool_size: int,
    page_size: int,
    topk_pools: int,
    softmax_scale: float,
    q_len_per_req: int,
    apply_relu: bool,
    max_seq_len: int,
    logical_topk: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One part's top pools of every decode row with their scores.

    Scores the part's pages through a table of only those pages (each pool
    scored as the whole-row scorer scores it), selects with
    ``logical_topk``, GVR, or ``torch.topk`` as the dense decode does, and
    maps the selected local columns back to request-local pool ids. The
    score width is the part's share of the static context bound, so graph
    replays reuse one launch shape.
    """
    pool_size, page_size, topk_pools = int(pool_size), int(page_size), int(topk_pools)
    q_len_per_req, part, num_parts = int(q_len_per_req), int(part), int(num_parts)
    num_tokens = q.shape[0]
    if q_len_per_req < 1 or num_tokens % q_len_per_req:
        raise ValueError(
            f"q_len_per_req={q_len_per_req} must divide tokens={num_tokens}"
        )
    if not 0 <= part < num_parts:
        raise ValueError(f"part {part} is outside {num_parts} parts")
    if seq_lens.numel() < num_tokens // q_len_per_req:
        raise ValueError(
            f"seq_lens must cover {num_tokens // q_len_per_req} requests, "
            f"got {seq_lens.numel()}"
        )
    device = q.device
    pools = torch.empty((num_tokens, topk_pools), dtype=torch.int32, device=device)
    scores = torch.empty((num_tokens, topk_pools), dtype=torch.float32, device=device)
    if num_tokens == 0:
        return pools, scores
    if not q.is_cuda:
        raise RuntimeError("KPool decode top-k requires CUDA tensors")

    req_ids = torch.empty(num_tokens, dtype=torch.int32, device=device)
    part_causal_lens = torch.empty_like(req_ids)
    part_pools = torch.empty_like(req_ids)
    block = min(triton.next_power_of_2(num_tokens), 1024)
    _kpool_decode_part_metadata_kernel[(triton.cdiv(num_tokens, block),)](
        seq_lens.to(device=device).contiguous(),
        req_ids,
        part_causal_lens,
        part_pools,
        num_tokens=num_tokens,
        part=part,
        num_parts=num_parts,
        q_len_per_req=q_len_per_req,
        pool_size=pool_size,
        page_size=page_size,
        BLOCK=block,
        num_warps=1,
        num_stages=1,
    )
    part_table = (
        index_block_table[:, part::num_parts].to(device=device, dtype=torch.int32)
    ).contiguous()
    # The part's share of the whole-row static bound, in whole pages.
    bound_pools = min(
        index_block_table.shape[1] * page_size, max(int(max_seq_len) // pool_size, 1)
    )
    bound_pages = triton.cdiv(bound_pools, page_size)
    max_num_pools = triton.cdiv(bound_pages, num_parts) * page_size

    use_gvr = logical_topk is None and _use_gvr_topk(topk_pools)
    bounded_topk = use_gvr or logical_topk is not None
    row_bytes = max_num_pools * torch.float32.itemsize
    rows_per_tile = min(num_tokens, max(1, _MAX_DENSE_LOGITS_BYTES // row_bytes))
    logits_workspace = torch.empty(
        (rows_per_tile, max_num_pools), dtype=torch.float32, device=device
    )
    # The logical selector pads every row's positions with -1 itself.
    positions = (
        torch.empty((num_tokens, topk_pools), dtype=torch.int32, device=device)
        if logical_topk is not None
        else torch.full((num_tokens, topk_pools), -1, dtype=torch.int32, device=device)
    )
    if logical_topk is not None:
        part_starts = torch.zeros_like(part_pools)
        selected_lens = torch.empty_like(part_pools)
    take = min(topk_pools, max_num_pools)
    for start in range(0, num_tokens, rows_per_tile):
        end = min(start + rows_per_tile, num_tokens)
        logits = score_kpool_dense(
            q[start:end].contiguous(),
            pooled_k_cache,
            weights[start:end].contiguous(),
            part_causal_lens[start:end],
            req_ids[start:end],
            part_table,
            pool_size=pool_size,
            page_size=page_size,
            softmax_scale=softmax_scale,
            apply_relu=apply_relu,
            max_num_pools=max_num_pools,
            out=logits_workspace[: end - start],
            length_masked_consumer=bounded_topk,
        )
        tile_positions = positions[start:end]
        if logical_topk is not None:
            logical_topk(
                logits,
                part_starts[start:end],
                part_pools[start:end],
                topk=topk_pools,
                out=tile_positions,
                lens_out=selected_lens[start:end],
            )
        elif use_gvr:
            _load_gvr_topk().gvr_decode_topk(
                logits,
                part_pools[start:end],
                q_len_per_req=1,
                max_seq_len=max_num_pools,
                out=tile_positions,
                deterministic=False,
            )
        else:
            tile_positions[:, :take].copy_(
                torch.topk(logits, k=take, dim=-1, sorted=False).indices
            )
        _kpool_part_candidates_kernel[(end - start,)](
            logits,
            tile_positions,
            part_pools[start:end],
            pools[start:end],
            scores[start:end],
            logits.stride(0),
            part,
            num_parts,
            page_size=page_size,
            TOPK=topk_pools,
            BLOCK=triton.next_power_of_2(topk_pools),
            num_warps=4,
            num_stages=1,
        )
    return pools, scores


def _empty_result(
    q: torch.Tensor,
    topk_pools: int,
    pool_size: int,
    append_tail: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    width = topk_pools * pool_size + (pool_size - 1 if append_tail else 0)
    return (
        torch.empty((0, width), dtype=torch.int32, device=q.device),
        torch.empty((0,), dtype=torch.int32, device=q.device),
    )


def _select_pools_dense(
    q: torch.Tensor,
    pooled_k_cache: torch.Tensor,
    weights: torch.Tensor,
    causal_lens: torch.Tensor,
    req_ids: torch.Tensor,
    index_block_table: torch.Tensor,
    *,
    pool_size: int,
    page_size: int,
    topk_pools: int,
    softmax_scale: float,
    apply_relu: bool,
    max_num_pools: int,
    use_gvr_topk: bool,
    use_persistent_topk: bool = False,
    logical_topk: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None = None,
    pool_lens: torch.Tensor | None = None,
) -> torch.Tensor:
    num_tokens = q.shape[0]
    if max_num_pools <= topk_pools:
        return torch.empty((num_tokens, topk_pools), dtype=torch.int32, device=q.device)

    # Bounded selectors read only each row's valid pools, so the scorer can
    # leave the padded columns uninitialized.
    bounded_topk = use_gvr_topk or use_persistent_topk or logical_topk is not None
    row_bytes = max_num_pools * torch.float32.itemsize
    rows_per_tile = min(num_tokens, max(1, _MAX_DENSE_LOGITS_BYTES // row_bytes))
    pool_indices = (
        torch.empty(
            (num_tokens, topk_pools),
            dtype=torch.int32 if bounded_topk else torch.int64,
            device=q.device,
        )
        if bounded_topk or rows_per_tile < num_tokens
        else None
    )
    logits_workspace = torch.empty(
        (rows_per_tile, max_num_pools), dtype=torch.float32, device=q.device
    )
    if bounded_topk and pool_lens is None:
        pool_lens = torch.div(causal_lens, pool_size, rounding_mode="floor").to(
            torch.int32
        )
        if logical_topk is not None or use_persistent_topk:
            pool_lens = pool_lens.clamp_(0, max_num_pools)
    if logical_topk is not None:
        assert pool_lens is not None
        pool_starts = torch.zeros_like(pool_lens)
        selected_lens = torch.empty_like(pool_lens)

    for start in range(0, num_tokens, rows_per_tile):
        end = min(start + rows_per_tile, num_tokens)
        logits = score_kpool_dense(
            q[start:end],
            pooled_k_cache,
            weights[start:end],
            causal_lens[start:end],
            req_ids[start:end],
            index_block_table,
            pool_size=pool_size,
            page_size=page_size,
            softmax_scale=softmax_scale,
            apply_relu=apply_relu,
            max_num_pools=max_num_pools,
            out=logits_workspace[: end - start],
            length_masked_consumer=bounded_topk,
        )
        if logical_topk is not None:
            logical_topk(
                logits,
                pool_starts[start:end],
                pool_lens[start:end],
                topk=topk_pools,
                out=pool_indices[start:end],
                lens_out=selected_lens[start:end],
            )
        elif use_gvr_topk:
            assert pool_indices is not None
            _load_gvr_topk().gvr_decode_topk(
                logits,
                pool_lens[start:end],
                q_len_per_req=1,
                max_seq_len=max_num_pools,
                out=pool_indices[start:end],
                deterministic=False,
            )
        elif use_persistent_topk:
            assert pool_indices is not None and pool_lens is not None
            ragged_decode_topk, _ = _load_persistent_topk()
            assert ragged_decode_topk is not None
            ragged_decode_topk(
                logits,
                pool_indices[start:end],
                topk_pools,
                lengths=pool_lens[start:end],
                max_seq_len=max_num_pools,
                q_len_per_req=1,
                enable_pdl=pdl_enabled(),
            )
        else:
            selected = torch.topk(logits, k=topk_pools, dim=-1, sorted=False).indices
            if pool_indices is None:
                return selected
            pool_indices[start:end].copy_(selected)
    assert pool_indices is not None
    return pool_indices


@register_kernel(
    "attention",
    "kpool_decode_topk",
    name="triton_dense_kpool_decode_topk",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=frozenset({format_signature(q=dense_tensor_format(torch.bfloat16))}),
    traits=_TRAITS,
    priority=Priority.PORTABLE,
)
def triton_dense_kpool_decode_topk(
    q: torch.Tensor,
    pooled_k_cache: torch.Tensor,
    weights: torch.Tensor,
    seq_lens: torch.Tensor,
    index_block_table: torch.Tensor,
    kv_block_table: torch.Tensor,
    *,
    pool_size: int,
    page_size: int,
    kv_page_size: int,
    topk_pools: int,
    softmax_scale: float,
    q_len_per_req: int = 1,
    apply_relu: bool = True,
    append_tail: bool = True,
    chunk_pools: int = _DEFAULT_CHUNK_POOLS,
    max_seq_len: int | None = None,
    out: torch.Tensor | None = None,
    lens_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select decode pools and expand them to global FlatKV slots.

    Args:
        q: Index queries shaped ``[tokens, heads, head_dim]``.
        pooled_k_cache: Packed paged FP8 KPool cache.
        weights: Per-query head weights.
        seq_lens: Final raw-token length per request.
        index_block_table: Pooled-cache page table.
        kv_block_table: FlatKV page table.
        pool_size: Raw tokens represented by each pool.
        page_size: Pooled rows per index page.
        kv_page_size: Raw tokens per FlatKV page.
        topk_pools: Number of pools to select.
        softmax_scale: Per-head score scale.
        q_len_per_req: Query rows per request.
        apply_relu: Apply the indexer ReLU.
        append_tail: Append the visible partial pool.
        chunk_pools: Accepted for compatibility with the bounded portable path.
        max_seq_len: Optional static context bound for CUDA Graph replay.
        out: Optional expanded-slot output.
        lens_out: Optional valid-count output.

    Returns:
        Global FlatKV slots and valid counts.
    """
    del chunk_pools
    return dense_kpool_decode_topk(
        q,
        pooled_k_cache,
        weights,
        seq_lens,
        index_block_table,
        kv_block_table,
        pool_size=pool_size,
        page_size=page_size,
        kv_page_size=kv_page_size,
        topk_pools=topk_pools,
        softmax_scale=softmax_scale,
        q_len_per_req=q_len_per_req,
        apply_relu=apply_relu,
        append_tail=append_tail,
        max_seq_len=max_seq_len,
        out=out,
        lens_out=lens_out,
        logical_topk=None,
    )


def dense_kpool_decode_topk(
    q: torch.Tensor,
    pooled_k_cache: torch.Tensor,
    weights: torch.Tensor,
    seq_lens: torch.Tensor,
    index_block_table: torch.Tensor,
    kv_block_table: torch.Tensor,
    *,
    pool_size: int,
    page_size: int,
    kv_page_size: int,
    topk_pools: int,
    softmax_scale: float,
    q_len_per_req: int,
    apply_relu: bool,
    append_tail: bool,
    max_seq_len: int | None,
    out: torch.Tensor | None,
    lens_out: torch.Tensor | None,
    logical_topk: Callable[..., tuple[torch.Tensor, torch.Tensor]] | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score every visible pool densely, select, and expand to FlatKV slots.

    Args:
        q: Index queries shaped ``[tokens, heads, head_dim]``.
        pooled_k_cache: Packed paged FP8 KPool cache.
        weights: Per-query head weights.
        seq_lens: Final raw-token length per request.
        index_block_table: Pooled-cache page table.
        kv_block_table: FlatKV page table.
        pool_size: Raw tokens represented by each pool.
        page_size: Pooled rows per index page.
        kv_page_size: Raw tokens per FlatKV page.
        topk_pools: Number of pools to select.
        softmax_scale: Per-head score scale.
        q_len_per_req: Query rows per request.
        apply_relu: Apply the indexer ReLU.
        append_tail: Append the visible partial pool.
        max_seq_len: Optional static context bound for CUDA Graph replay.
        out: Optional expanded-slot output.
        lens_out: Optional valid-count output.
        logical_topk: Bounded ``(logits, row_starts, row_ends, *, topk, out,
            lens_out)`` selector that reads only each row's valid pools and
            writes the selected pool ids to ``out`` and their counts to
            ``lens_out``. ``None`` keeps the GVR or ``torch.topk``
            selection.

    Returns:
        Global FlatKV slots and valid counts.
    """
    pool_size, topk_pools = int(pool_size), int(topk_pools)
    q_len_per_req = int(q_len_per_req)
    num_tokens = q.shape[0]
    if q_len_per_req < 1 or num_tokens % q_len_per_req:
        raise ValueError(
            f"q_len_per_req={q_len_per_req} must divide tokens={num_tokens}"
        )
    num_reqs = num_tokens // q_len_per_req
    if seq_lens.numel() < num_reqs:
        raise ValueError(
            f"seq_lens must cover {num_reqs} requests, got {seq_lens.numel()}"
        )
    if num_tokens == 0:
        return _empty_result(q, topk_pools, pool_size, append_tail)
    if not q.is_cuda:
        raise RuntimeError("KPool decode top-k requires CUDA tensors")

    device = q.device
    seq_lens = seq_lens.to(device=device).contiguous()
    use_gvr = logical_topk is None and _use_gvr_topk(topk_pools)
    _, has_persistent_topk = _load_persistent_topk()
    use_persistent = (
        logical_topk is None
        and not use_gvr
        and current_platform().is_hopper_plus
        and topk_pools in _PERSISTENT_TOPK_POOLS
        and has_persistent_topk()
    )
    bounded_topk = use_gvr or use_persistent or logical_topk is not None
    static_bound = bounded_topk or torch.cuda.is_current_stream_capturing()
    max_num_pools: int | None = None
    unpadded_max_num_pools: int | None = None
    if static_bound:
        max_num_pools = max(index_block_table.shape[1] * int(page_size), 1)
        if max_seq_len is not None:
            if int(max_seq_len) < 0:
                raise ValueError(f"max_seq_len must be non-negative, got {max_seq_len}")
            max_num_pools = min(
                max_num_pools,
                max(int(max_seq_len) // pool_size, 1),
            )
        unpadded_max_num_pools = max_num_pools
        if use_gvr or use_persistent:
            # GVR and persistent top-k issue 16-byte aligned FP32 vector loads,
            # requiring row stride to be a multiple of 4; pool_lens stays
            # clamped to unpadded_max_num_pools so padded columns stay unread.
            max_num_pools = -(-max_num_pools // 4) * 4
    pool_lens = (
        torch.empty(num_tokens, dtype=torch.int32, device=device)
        if bounded_topk
        else None
    )
    req_ids, causal_lens = _prepare_kpool_decode_metadata(
        seq_lens,
        num_tokens,
        q_len_per_req,
        pool_size=pool_size,
        max_num_pools=unpadded_max_num_pools,
        pool_lens_out=pool_lens,
        clamp_pool_lens=logical_topk is not None or use_persistent,
    )
    if max_num_pools is None:
        max_num_pools = max(int(causal_lens.max().item()) // pool_size, 1)

    pool_indices = _select_pools_dense(
        q.contiguous(),
        pooled_k_cache,
        weights.contiguous(),
        causal_lens,
        req_ids,
        index_block_table.to(device=device, dtype=torch.int32).contiguous(),
        pool_size=pool_size,
        page_size=int(page_size),
        topk_pools=topk_pools,
        softmax_scale=softmax_scale,
        apply_relu=apply_relu,
        max_num_pools=max_num_pools,
        use_gvr_topk=use_gvr,
        use_persistent_topk=use_persistent,
        logical_topk=logical_topk,
        pool_lens=pool_lens,
    )
    return expand_kpool_to_flat_kv(
        pool_indices,
        causal_lens,
        req_ids,
        kv_block_table.to(device=device, dtype=torch.int32).contiguous(),
        pool_size=pool_size,
        kv_page_size=int(kv_page_size),
        append_tail=append_tail,
        out=out,
        lens_out=lens_out,
    )


def _select_prefill_pools(
    q: torch.Tensor,
    pooled_k_cache: torch.Tensor,
    weights: torch.Tensor,
    causal_lens: torch.Tensor,
    req_ids: torch.Tensor,
    index_block_table: torch.Tensor,
    *,
    pool_size: int,
    page_size: int,
    topk_pools: int,
    softmax_scale: float,
    apply_relu: bool,
    max_num_pools: int,
    chunk_pools: int,
    max_logits_bytes: int | None,
) -> torch.Tensor:
    """Request-local prefill pool ids; rows of at most ``topk_pools`` pools
    are left unset, as the expansion takes every pool of such a row."""
    device = q.device
    max_num_pools = max(int(max_num_pools), 1)
    if max_num_pools <= topk_pools:
        return torch.empty((q.shape[0], topk_pools), dtype=torch.int32, device=device)
    return select_kpool_chunked(
        q.contiguous(),
        pooled_k_cache,
        weights.to(torch.float32).contiguous(),
        causal_lens,
        req_ids,
        index_block_table.to(device=device, dtype=torch.int32).contiguous(),
        pool_size=pool_size,
        page_size=page_size,
        topk_pools=topk_pools,
        softmax_scale=softmax_scale,
        apply_relu=apply_relu,
        max_num_pools=max_num_pools,
        chunk_pools=chunk_pools,
        max_logits_bytes=max_logits_bytes,
    )


@register_kernel(
    "attention",
    "kpool_prefill_topk",
    name="triton_kpool_prefill_topk",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=frozenset({format_signature(q=dense_tensor_format(torch.bfloat16))}),
    traits=_TRAITS,
    priority=Priority.PORTABLE,
)
def triton_kpool_prefill_topk(
    q: torch.Tensor,
    pooled_k_cache: torch.Tensor,
    weights: torch.Tensor,
    positions: torch.Tensor,
    query_start_loc: torch.Tensor,
    index_block_table: torch.Tensor,
    kv_block_table: torch.Tensor,
    *,
    pool_size: int,
    page_size: int,
    kv_page_size: int,
    topk_pools: int,
    softmax_scale: float,
    apply_relu: bool = True,
    append_tail: bool = True,
    chunk_pools: int = _DEFAULT_CHUNK_POOLS,
    req_ids: torch.Tensor | None = None,
    causal_lens: torch.Tensor | None = None,
    pool_workspace_slots: torch.Tensor | None = None,
    row_starts: torch.Tensor | None = None,
    row_ends: torch.Tensor | None = None,
    max_num_pools: int | None = None,
    max_logits_bytes: int | None = None,
    out: torch.Tensor | None = None,
    lens_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select ragged-prefill pools and expand them to FlatKV slots.

    Args:
        q: Packed index queries shaped ``[tokens, heads, head_dim]``.
        pooled_k_cache: Packed paged FP8 KPool cache.
        weights: Per-query head weights.
        positions: Absolute query positions.
        query_start_loc: Packed request boundaries.
        index_block_table: Pooled-cache page table.
        kv_block_table: FlatKV page table.
        pool_size: Raw tokens represented by each pool.
        page_size: Pooled rows per index page.
        kv_page_size: Raw tokens per FlatKV page.
        topk_pools: Number of pools to select.
        softmax_scale: Per-head score scale.
        apply_relu: Apply the indexer ReLU.
        append_tail: Append the visible partial pool.
        chunk_pools: Pools scored per bounded window.
        req_ids: Optional precomputed request ids.
        causal_lens: Optional precomputed visible lengths.
        pool_workspace_slots: Optional performant-path pool plan.
        row_starts: Optional performant-path row starts.
        row_ends: Optional performant-path row ends.
        max_num_pools: Optional host-known pool bound.
        max_logits_bytes: Optional cap for portable scoring and sort workspaces.
        out: Optional expanded-slot output.
        lens_out: Optional valid-count output.

    Returns:
        Global FlatKV slots and valid counts.
    """
    pool_size, topk_pools = int(pool_size), int(topk_pools)
    num_tokens = q.shape[0]
    if query_start_loc.dim() != 1 or query_start_loc.numel() < 2:
        raise ValueError("query_start_loc must contain request boundaries")
    if positions.numel() != num_tokens:
        raise ValueError(f"positions must have {num_tokens} entries")
    if num_tokens == 0:
        return _empty_result(q, topk_pools, pool_size, append_tail)
    if not q.is_cuda:
        raise RuntimeError("KPool prefill top-k requires CUDA tensors")

    del pool_workspace_slots, row_starts, row_ends
    device = q.device
    query_start_loc = query_start_loc.to(device=device, dtype=torch.int32).contiguous()
    if req_ids is None:
        query_lens = (query_start_loc[1:] - query_start_loc[:-1]).to(torch.long)
        if int(query_lens.sum().item()) != num_tokens:
            raise ValueError("query_start_loc does not cover every query token")
        req_ids = torch.repeat_interleave(
            torch.arange(query_lens.numel(), device=device, dtype=torch.int32),
            query_lens,
        )
    elif req_ids.numel() != num_tokens:
        raise ValueError(f"req_ids must have {num_tokens} entries")
    else:
        req_ids = req_ids.to(device=device, dtype=torch.int32).contiguous()

    if causal_lens is None:
        causal_lens = (
            positions.to(device=device, dtype=torch.int32).add(1).clamp_min_(0)
        )
    elif causal_lens.numel() != num_tokens:
        raise ValueError(f"causal_lens must have {num_tokens} entries")
    else:
        causal_lens = causal_lens.to(device=device, dtype=torch.int32).contiguous()

    if max_num_pools is None:
        max_num_pools = int(causal_lens.max().item()) // pool_size
    pool_indices = _select_prefill_pools(
        q,
        pooled_k_cache,
        weights,
        causal_lens,
        req_ids,
        index_block_table,
        pool_size=pool_size,
        page_size=int(page_size),
        topk_pools=topk_pools,
        softmax_scale=softmax_scale,
        apply_relu=apply_relu,
        max_num_pools=int(max_num_pools),
        chunk_pools=chunk_pools,
        max_logits_bytes=max_logits_bytes,
    )
    return expand_kpool_to_flat_kv(
        pool_indices,
        causal_lens,
        req_ids,
        kv_block_table.to(device=device, dtype=torch.int32).contiguous(),
        pool_size=pool_size,
        kv_page_size=int(kv_page_size),
        append_tail=append_tail,
        out=out,
        lens_out=lens_out,
    )


@register_kernel(
    "attention",
    "kpool_prefill_select_pools",
    name="triton_kpool_prefill_select_pools",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=frozenset({format_signature(q=dense_tensor_format(torch.bfloat16))}),
    traits={**_TRAITS, "topk_layout": frozenset({"pool_ids"})},
    priority=Priority.PORTABLE,
)
def triton_kpool_prefill_select_pools(
    q: torch.Tensor,
    pooled_k_cache: torch.Tensor,
    weights: torch.Tensor,
    index_block_table: torch.Tensor,
    *,
    req_ids: torch.Tensor,
    causal_lens: torch.Tensor,
    pool_workspace_slots: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    max_num_pools: int,
    pool_size: int,
    page_size: int,
    topk_pools: int,
    softmax_scale: float,
    apply_relu: bool,
    max_logits_bytes: int | None,
) -> torch.Tensor:
    """Select ragged-prefill pools as request-local ids through the page table.

    Args and returns as ``kpool_prefill_select_pools``; the portable scorer
    reads pools through ``index_block_table`` and ignores the workspace
    plan.
    """
    del pool_workspace_slots, row_starts, row_ends
    if q.shape[0] == 0:
        return torch.empty((0, int(topk_pools)), dtype=torch.int32, device=q.device)
    if not q.is_cuda:
        raise RuntimeError("KPool prefill top-k requires CUDA tensors")
    return _select_prefill_pools(
        q,
        pooled_k_cache,
        weights,
        causal_lens.to(device=q.device, dtype=torch.int32).contiguous(),
        req_ids.to(device=q.device, dtype=torch.int32).contiguous(),
        index_block_table,
        pool_size=int(pool_size),
        page_size=int(page_size),
        topk_pools=int(topk_pools),
        softmax_scale=softmax_scale,
        apply_relu=apply_relu,
        max_num_pools=int(max_num_pools),
        chunk_pools=_DEFAULT_CHUNK_POOLS,
        max_logits_bytes=max_logits_bytes,
    )


@register_kernel(
    "attention",
    "kpool_expand_pools",
    name="triton_kpool_expand_pools",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=frozenset(
        {format_signature(pool_indices=dense_tensor_format(torch.int32))}
    ),
    traits={
        "pool_size": frozenset({2, 4, 8, 16}),
        "topk_layout": frozenset({"global_slots"}),
    },
    priority=Priority.PORTABLE,
)
def triton_kpool_expand_pools(
    pool_indices: torch.Tensor,
    causal_lens: torch.Tensor,
    req_ids: torch.Tensor,
    kv_block_table: torch.Tensor,
    *,
    pool_size: int,
    kv_page_size: int,
    append_tail: bool,
    out: torch.Tensor | None,
    lens_out: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand selected pools into global FlatKV slots.

    Args and returns as ``kpool_expand_pools``.
    """
    device = pool_indices.device
    return expand_kpool_to_flat_kv(
        pool_indices,
        causal_lens.to(device=device, dtype=torch.int32).contiguous(),
        req_ids.to(device=device, dtype=torch.int32).contiguous(),
        kv_block_table.to(device=device, dtype=torch.int32).contiguous(),
        pool_size=int(pool_size),
        kv_page_size=int(kv_page_size),
        append_tail=append_tail,
        out=out,
        lens_out=lens_out,
    )


@register_kernel(
    "attention",
    "kpool_decode_select_candidates",
    name="triton_dense_kpool_decode_select_candidates",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=frozenset({format_signature(q=dense_tensor_format(torch.bfloat16))}),
    traits={**_TRAITS, "topk_layout": frozenset({"pool_candidates"})},
    priority=Priority.PORTABLE,
)
def triton_dense_kpool_decode_select_candidates(
    q: torch.Tensor,
    pooled_k_cache: torch.Tensor,
    weights: torch.Tensor,
    seq_lens: torch.Tensor,
    index_block_table: torch.Tensor,
    *,
    part: int,
    num_parts: int,
    pool_size: int,
    page_size: int,
    topk_pools: int,
    softmax_scale: float,
    q_len_per_req: int,
    apply_relu: bool,
    max_seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One part's decode candidates, scored densely, selected with GVR or
    ``torch.topk``. Args and returns as ``kpool_decode_select_candidates``."""
    return _select_part_candidates_dense(
        q,
        pooled_k_cache,
        weights,
        seq_lens,
        index_block_table,
        part=part,
        num_parts=num_parts,
        pool_size=pool_size,
        page_size=page_size,
        topk_pools=topk_pools,
        softmax_scale=softmax_scale,
        q_len_per_req=q_len_per_req,
        apply_relu=apply_relu,
        max_seq_len=max_seq_len,
        logical_topk=None,
    )


@register_kernel(
    "attention",
    "kpool_decode_expand_pools",
    name="triton_kpool_decode_expand_pools",
    solution="triton",
    capability=CapabilityRequirement(vendors=frozenset({"nvidia", "amd"})),
    signatures=frozenset(
        {format_signature(pool_indices=dense_tensor_format(torch.int32))}
    ),
    traits={
        "pool_size": frozenset({2, 4, 8, 16}),
        "topk_layout": frozenset({"global_slots"}),
    },
    priority=Priority.PORTABLE,
)
def triton_kpool_decode_expand_pools(
    pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    kv_block_table: torch.Tensor,
    *,
    q_len_per_req: int,
    pool_size: int,
    kv_page_size: int,
    append_tail: bool,
    out: torch.Tensor | None,
    lens_out: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand decode rows' selected pools into global FlatKV slots.

    Args and returns as ``kpool_decode_expand_pools``.
    """
    num_tokens = pool_indices.shape[0]
    q_len_per_req = int(q_len_per_req)
    if q_len_per_req < 1 or num_tokens % q_len_per_req:
        raise ValueError(
            f"q_len_per_req={q_len_per_req} must divide tokens={num_tokens}"
        )
    device = pool_indices.device
    if num_tokens == 0:
        req_ids = causal_lens = torch.empty(0, dtype=torch.int32, device=device)
    else:
        req_ids, causal_lens = _prepare_kpool_decode_metadata(
            seq_lens.to(device=device).contiguous(), num_tokens, q_len_per_req
        )
    return expand_kpool_to_flat_kv(
        pool_indices,
        causal_lens,
        req_ids,
        kv_block_table.to(device=device, dtype=torch.int32).contiguous(),
        pool_size=int(pool_size),
        kv_page_size=int(kv_page_size),
        append_tail=append_tail,
        out=out,
        lens_out=lens_out,
    )


__all__ = [
    "triton_dense_kpool_decode_select_candidates",
    "triton_kpool_decode_expand_pools",
    "triton_dense_kpool_decode_topk",
    "triton_kpool_prefill_topk",
    "triton_kpool_prefill_select_pools",
    "triton_kpool_expand_pools",
]
