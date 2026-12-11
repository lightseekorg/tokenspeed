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

"""PPU FlashAttention adapter for direct-slot QSA."""

from __future__ import annotations

import torch
from tokenspeed_kernel.import_ref import ImportRef
from tokenspeed_kernel.ops.tuning import is_warming_up
from tokenspeed_kernel.platform import (
    ArchVersion,
    CapabilityRequirement,
    current_platform,
)
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature
from tokenspeed_kernel.thirdparty.sail_attention import available, qsa_attention
from tokenspeed_kernel.workspace import zeroed_state

_COMMON_TRAITS = {
    "head_dim": frozenset({256}),
    "value_head_dim": frozenset({256}),
    "equal_head_dims": frozenset({True}),
    "q_heads_per_kv": frozenset(range(1, 33)),
    "scalar_scales": frozenset({True}),
    "kv_aligned_16": frozenset({True}),
}
PPU_QSA_CAPABILITY = CapabilityRequirement(
    vendors=frozenset({"thead"}), min_arch_version=ArchVersion(1, 5)
)


@register_kernel(
    "attention",
    "qsa_sparse_attention",
    name="ppu_flash_attention_qsa_fp8",
    solution="ppu",
    capability=PPU_QSA_CAPABILITY,
    signatures=frozenset(
        {
            format_signature(
                q=dense_tensor_format(query_dtype),
                k_cache=dense_tensor_format(torch.float8_e4m3fn),
                v_cache=dense_tensor_format(torch.float8_e4m3fn),
            )
            for query_dtype in (torch.bfloat16, torch.float8_e4m3fn)
        }
    ),
    traits=_COMMON_TRAITS,
    availability=available,
    features={"cuda_graph", "q_scale"},
    priority=Priority.PERFORMANT,
)
@register_kernel(
    "attention",
    "qsa_sparse_attention",
    name="ppu_flash_attention_qsa_bf16",
    solution="ppu",
    capability=PPU_QSA_CAPABILITY,
    signatures=frozenset(
        {
            format_signature(
                q=dense_tensor_format(torch.bfloat16),
                k_cache=dense_tensor_format(torch.bfloat16),
                v_cache=dense_tensor_format(torch.bfloat16),
            )
        }
    ),
    traits={**_COMMON_TRAITS, "unscaled_kv": frozenset({True})},
    availability=available,
    features={"cuda_graph"},
    priority=Priority.PERFORMANT,
)
def ppu_flash_attention_qsa(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    selected_slots: torch.Tensor,
    *,
    scale: float,
    max_seqlen_q: int,
    metadata_capacity_rows: int | None,
    k_scale: float | None,
    v_scale: float | None,
    q_scale: float | None = None,
) -> torch.Tensor:
    """Run SDK QSA on independent query rows, including compact MTP rows.

    Non-positive selected slots are padding. FP8 K/V use scalar descales and
    also round Q to E4M3FN with unit scale before native attention.
    """
    del max_seqlen_q, metadata_capacity_rows
    if q_scale is not None:
        scale *= q_scale
    if selected_slots.dtype not in (torch.int32, torch.int64):
        raise TypeError("PPU QSA slots must be int32 or int64")
    rows, width = selected_slots.shape
    if rows == 0 or width == 0:
        dtype = torch.bfloat16 if q.dtype is torch.float8_e4m3fn else q.dtype
        return torch.zeros_like(q, dtype=dtype)
    from tokenspeed_kernel_ppu.ops.attention.qsa.metadata import (
        prepare_metadata,
        sparse_decode_splits,
    )

    slots, counts, cu_seqlens_q, q_descale, k_descale, v_descale = prepare_metadata(
        q,
        k_cache,
        selected_slots,
        k_scale=k_scale,
        v_scale=v_scale,
        warming_up=is_warming_up(),
    )
    return qsa_attention(
        q,
        k_cache,
        v_cache,
        slots,
        counts,
        scale=scale,
        cu_seqlens_q=cu_seqlens_q,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        num_splits=sparse_decode_splits(q, k_cache, width),
    )


def _tilelang_available():
    if not current_platform().is_ppu:
        return False
    from tokenspeed_kernel_ppu.ops.attention.qsa.tilelang.common import is_available

    return is_available()


@register_kernel(
    "attention",
    "qsa_sparse_attention",
    name="ppu_tilelang_sparse_qsa",
    solution="ppu",
    capability=PPU_QSA_CAPABILITY,
    signatures=frozenset(
        format_signature(
            q=dense_tensor_format(q),
            k_cache=dense_tensor_format(k),
            v_cache=dense_tensor_format(k),
        )
        for q, k in (
            (torch.bfloat16, torch.float8_e4m3fn),
            (torch.float8_e4m3fn, torch.float8_e4m3fn),
            (torch.bfloat16, torch.bfloat16),
        )
    ),
    traits={
        **_COMMON_TRAITS,
        "ppu_tilelang_layout": frozenset({True}),
        "prefer_ppu_tilelang": frozenset({True}),
    },
    availability=_tilelang_available,
    features={
        "cuda_graph",
        "qsa_sparse_metadata",
        "q_scale",
    },
    priority=Priority.PERFORMANT + 1,
)
def ppu_tilelang_sparse_qsa(
    q,
    k_cache,
    v_cache,
    selected_slots,
    *,
    scale,
    max_seqlen_q,
    metadata_capacity_rows,
    k_scale,
    v_scale,
    allow_compile_fallback,
    q_scale=None,
    sparse_metadata=None,
):
    """Attend to unions of physical cache slots."""
    from tokenspeed_kernel_ppu.ops.attention.qsa.tilelang.op import (
        TileLangCompileError,
        attention,
    )

    if q_scale is not None:
        scale *= q_scale
    batches = (
        len(sparse_metadata.query_start_loc) - 1
        if sparse_metadata is not None
        else q.shape[0] // (max_seqlen_q or 1)
    )
    try:
        return attention(
            q,
            k_cache,
            v_cache,
            selected_slots,
            scale=scale,
            queries_per_req=max_seqlen_q,
            batches=batches,
            prefill_metadata=sparse_metadata,
            zeroed_state=zeroed_state,
        )
    except TileLangCompileError:
        if not allow_compile_fallback:
            raise
        return ppu_flash_attention_qsa(
            q,
            k_cache,
            v_cache,
            selected_slots,
            scale=scale,
            max_seqlen_q=max_seqlen_q,
            metadata_capacity_rows=metadata_capacity_rows,
            k_scale=k_scale,
            v_scale=v_scale,
        )


register_kernel(
    "attention",
    "qsa_block_topk_select",
    name="ppu_qsa_block_topk_select",
    solution="ppu",
    capability=CapabilityRequirement(vendors=frozenset({"thead"})),
    signatures=frozenset({format_signature(logits=dense_tensor_format(torch.float32))}),
    traits={"topk": frozenset({512})},
    priority=Priority.SPECIALIZED,
    features=frozenset({"logits"}),
)(
    ImportRef(
        "tokenspeed_kernel_ppu.ops.attention.qsa.topk", "ppu_qsa_block_topk_select"
    )
)


@register_kernel(
    "attention",
    "qsa_block_scores",
    name="ppu_qsa_block_scores",
    solution="ppu",
    capability=PPU_QSA_CAPABILITY,
    signatures=frozenset(
        {
            format_signature(
                query=dense_tensor_format(torch.float8_e4m3fn),
                key_cache=dense_tensor_format(torch.float8_e4m3fn),
            )
        }
    ),
    traits={"ppu_grouped_scores": frozenset({True})},
    priority=Priority.SPECIALIZED,
    features=frozenset({"logits"}),
)
def ppu_qsa_block_scores(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    page_table: torch.Tensor,
    request_indices: torch.Tensor,
    complete_blocks: torch.Tensor,
    *,
    page_size: int,
    queries_per_request: int,
    enable_pdl: bool,
) -> torch.Tensor:
    """Score grouped FP8 queries on the current stream, retaining FP32 logits."""
    from tokenspeed_kernel_ppu.ops.attention.qsa import topk as ppu_topk

    platform = current_platform()
    scores = query.new_empty(
        (query.shape[0], page_table.shape[1] * page_size), dtype=torch.float32
    )
    if is_warming_up():
        # Later single-row and ragged batches still use the Triton scorer.
        from tokenspeed_kernel.ops.attention.qsa.triton import score_qsa_blocks_into

        score_qsa_blocks_into(
            query,
            key_cache,
            page_table,
            request_indices,
            complete_blocks,
            scores,
            page_size=page_size,
            queries_per_request=queries_per_request,
            enable_pdl=enable_pdl,
        )
    with torch.cuda.device(query.device):
        ppu_topk.load_prefill_topk(query.device, query.dtype).block_scores(
            query,
            key_cache,
            page_table,
            request_indices,
            complete_blocks,
            page_size,
            queries_per_request,
            platform.sm_count * platform.max_threads_per_sm,
            scores,
        )
    return scores


@register_kernel(
    "attention",
    "qsa_block_topk_stream",
    name="ppu_qsa_block_topk_stream",
    solution="ppu",
    capability=CapabilityRequirement(vendors=frozenset({"thead"})),
    signatures=frozenset(
        {
            format_signature(
                query=dense_tensor_format(dtype), key_cache=dense_tensor_format(dtype)
            )
            for dtype in (torch.bfloat16, torch.float16, torch.float8_e4m3fn)
        }
    ),
    traits={"block_topk": frozenset({512}), "ppu_stream_fits": frozenset({True})},
    priority=Priority.SPECIALIZED,
    features=frozenset({"stream"}),
)
def ppu_qsa_block_topk_stream(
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
    use_native_prefill: bool,
) -> torch.Tensor:
    """Select logical blocks in row tiles. See ``qsa_block_topk_stream`` for arguments and returns."""
    from tokenspeed_kernel.ops.attention.qsa.triton import score_qsa_blocks_into
    from tokenspeed_kernel_ppu.ops.attention.qsa import topk as ppu_topk

    rows = query.shape[0]
    cols = page_table.shape[1] * page_size
    selected = query.new_empty((rows, block_topk), dtype=torch.int32)
    if rows == 0 or cols == 0:
        return selected.fill_(-1)
    if use_native_prefill:
        ppu_topk.fused_prefill_into(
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
    run, _ = ppu_topk.score_query_groups(query, tile_rows, cols, queries_per_request)
    tile_rows -= tile_rows % run
    scores = query.new_empty((tile_rows, cols), dtype=torch.float32)
    for start in range(0, rows, tile_rows):
        end = min(start + tile_rows, rows)
        tile = scores[: end - start]
        lengths = complete_blocks[start:end]
        score_qsa_blocks_into(
            query[start:end],
            key_cache,
            page_table,
            request_indices[start:end],
            lengths,
            tile,
            page_size=page_size,
            queries_per_request=run,
            enable_pdl=enable_pdl,
        )
        ppu_topk.select_blocks_into(tile, lengths, selected[start:end])
    return selected
