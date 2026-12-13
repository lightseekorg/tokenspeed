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

"""Ascend NPU wrappers for DFlash KV scatter."""

from __future__ import annotations

import functools

import torch


@functools.cache
def _resolve_custom_op(name: str):
    op = getattr(torch.ops.custom, name, None)
    if op is None:
        try:
            import flash_ops  # noqa: F401
        except ImportError:
            return None
        op = getattr(torch.ops.custom, name, None)
    return op


def _require_custom_op(name: str):
    op = _resolve_custom_op(name)
    if op is None:
        raise RuntimeError(
            f"Native AscendC custom::{name} is unavailable on NPU; rebuild flash_ops"
        )
    return op


def is_dflash_op_available_npu(name: str) -> bool:
    """Return whether native AscendC ``torch.ops.custom.<name>`` is registered."""
    return _resolve_custom_op(name) is not None


def supports_dflash_kv_scatter_npu(
    *,
    kv_dtype: torch.dtype,
    cache_dtype: torch.dtype,
    head_dim: int,
    rotary_dim: int,
    require_op: bool = False,
) -> bool:
    """Whether AscendC ``npu_dflash_kv_scatter`` supports this KV geometry and dtype."""
    return (
        kv_dtype in (torch.bfloat16, torch.float16)
        and cache_dtype == kv_dtype
        and head_dim <= 512
        and 0 <= rotary_dim <= head_dim
        and rotary_dim % 2 == 0
        and (not require_op or is_dflash_op_available_npu("npu_dflash_kv_scatter"))
    )


def dflash_kv_scatter_npu(
    kv: torch.Tensor,
    k_norm_weight: torch.Tensor,
    eps: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    loc: torch.Tensor,
    k_ptrs: torch.Tensor,
    v_ptrs: torch.Tensor,
    geometry: torch.Tensor,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    cache_dtype: torch.dtype,
) -> None:
    """Fused AscendC K RMSNorm + NEOX RoPE + paged multi-layer KV scatter."""
    if not supports_dflash_kv_scatter_npu(
        kv_dtype=kv.dtype,
        cache_dtype=cache_dtype,
        head_dim=head_dim,
        rotary_dim=rotary_dim,
    ):
        raise RuntimeError(
            "Ascend DFlash fused KV scatter requires BF16/FP16 matching KV cache with "
            "head_dim <= 512 and even rotary_dim in [0, head_dim]"
        )
    _require_custom_op("npu_dflash_kv_scatter")(
        kv,
        k_norm_weight,
        eps,
        cos_sin_cache,
        positions,
        loc,
        k_ptrs,
        v_ptrs,
        geometry,
        int(num_kv_heads),
        int(head_dim),
        int(rotary_dim),
    )


def has_dflash_embed_and_init_residual_npu() -> bool:
    return is_dflash_op_available_npu("npu_dflash_embed_and_init_residual")


def has_dflash_scatter_anchor_embed_and_init_residual_npu() -> bool:
    return is_dflash_op_available_npu("npu_dflash_scatter_anchor_and_init_residual")


def has_write_spec_candidates_drafted_npu() -> bool:
    return is_dflash_op_available_npu("npu_write_spec_candidates_drafted")


def has_extract_draft_proposal_hidden_npu() -> bool:
    return is_dflash_op_available_npu("npu_extract_draft_proposal_hidden")


def has_pack_context_taps_npu() -> bool:
    return is_dflash_op_available_npu("npu_pack_context_taps")


def has_mega_post_verify_dflash_prep_npu() -> bool:
    return is_dflash_op_available_npu("npu_mega_post_verify_dflash_prep")


def dflash_embed_and_init_residual_npu(
    anchor_ids: torch.Tensor,
    embed_weight: torch.Tensor,
    mask_embedding_partial: torch.Tensor,
    embeds_out: torch.Tensor,
    residual_out: torch.Tensor | None,
    *,
    num_embeddings: int,
    draft_query_width: int,
    zero_anchor: bool,
    vocab_start: int = 0,
    vocab_end: int = -1,
) -> torch.Tensor:
    return _require_custom_op("npu_dflash_embed_and_init_residual")(
        anchor_ids,
        embed_weight,
        mask_embedding_partial,
        embeds_out,
        residual_out,
        int(num_embeddings),
        int(draft_query_width),
        bool(zero_anchor),
        int(vocab_start),
        int(vocab_end),
    )


def dflash_scatter_anchor_embed_and_init_residual_npu(
    anchor_embeds: torch.Tensor,
    mask_embedding_partial: torch.Tensor,
    embeds_out: torch.Tensor,
    residual_out: torch.Tensor | None,
    *,
    draft_query_width: int,
) -> torch.Tensor:
    return _require_custom_op("npu_dflash_scatter_anchor_and_init_residual")(
        anchor_embeds,
        mask_embedding_partial,
        embeds_out,
        residual_out,
        int(draft_query_width),
    )


def write_spec_candidates_drafted_npu(
    future_input_map: torch.Tensor,
    spec_candidates_ready: torch.Tensor,
    req_pool_indices: torch.Tensor,
    candidate_ids: torch.Tensor,
) -> None:
    _require_custom_op("npu_write_spec_candidates_drafted")(
        future_input_map,
        spec_candidates_ready,
        req_pool_indices,
        candidate_ids,
    )


def extract_draft_proposal_hidden_npu(
    draft_hidden: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    op = _require_custom_op("npu_extract_draft_proposal_hidden")
    if out is None:
        bs, steps_plus_one, hidden = draft_hidden.shape
        out = torch.empty(
            ((steps_plus_one - 1) * bs, hidden),
            dtype=draft_hidden.dtype,
            device=draft_hidden.device,
        )
    return op(draft_hidden, out)


def pack_context_taps_npu(
    tap_planes: torch.Tensor,
    num_tokens: int,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    op = _require_custom_op("npu_pack_context_taps")
    if out is None:
        num_taps, _, hidden = tap_planes.shape
        out = torch.empty(
            (num_tokens, num_taps * hidden),
            dtype=tap_planes.dtype,
            device=tap_planes.device,
        )
    return op(tap_planes, out, int(num_tokens))


def mega_post_verify_dflash_prep_npu(
    stop_pool_indices: torch.Tensor | None,
    output_tokens: torch.Tensor,
    accept_lengths: torch.Tensor,
    valid_cache_lengths: torch.Tensor,
    stop_token_ids: torch.Tensor | None,
    token_limits: torch.Tensor | None,
    stopped: torch.Tensor | None,
    request_ends: torch.Tensor | None,
    nan_flags: torch.Tensor | None,
    req_pool_indices: torch.Tensor,
    draft_seq_lens: torch.Tensor,
    block_end_lens: torch.Tensor,
    block_ids: torch.Tensor,
    block_positions: torch.Tensor,
    leaf_seq_lens: torch.Tensor | None,
    draft_tables: torch.Tensor | None,
    draft_page_sizes: torch.Tensor | None,
    draft_decode_locs: torch.Tensor | None,
    embed_weight: torch.Tensor | None,
    mask_embedding_partial: torch.Tensor | None,
    embeds_out: torch.Tensor | None,
    residual_out: torch.Tensor | None,
    *,
    verify_width: int,
    draft_query_width: int,
    max_draft_prefix: int,
    padding_index: int,
    vocab_size: int,
    leaf_expansion: int = 1,
    leaf_min_len: int = 1,
    leaf_max_len: int = 131072,
    num_embeddings: int = 0,
    zero_anchor: bool = False,
    vocab_start: int = 0,
    vocab_end: int = -1,
    counts: torch.Tensor | None = None,
    counts_pool_indices: torch.Tensor | None = None,
) -> None:
    _require_custom_op("npu_mega_post_verify_dflash_prep")(
        stop_pool_indices,
        output_tokens,
        accept_lengths,
        valid_cache_lengths,
        stop_token_ids,
        token_limits,
        stopped,
        request_ends,
        nan_flags,
        req_pool_indices,
        draft_seq_lens,
        block_end_lens,
        block_ids,
        block_positions,
        leaf_seq_lens,
        draft_tables,
        draft_page_sizes,
        draft_decode_locs,
        embed_weight,
        mask_embedding_partial,
        embeds_out,
        residual_out,
        int(verify_width),
        int(draft_query_width),
        int(max_draft_prefix),
        int(padding_index),
        int(vocab_size),
        int(leaf_expansion),
        int(leaf_min_len),
        int(leaf_max_len),
        int(num_embeddings),
        bool(zero_anchor),
        int(vocab_start),
        int(vocab_end),
        counts,
        counts_pool_indices,
    )


__all__ = [
    "dflash_embed_and_init_residual_npu",
    "dflash_kv_scatter_npu",
    "dflash_scatter_anchor_embed_and_init_residual_npu",
    "extract_draft_proposal_hidden_npu",
    "has_dflash_embed_and_init_residual_npu",
    "has_dflash_scatter_anchor_embed_and_init_residual_npu",
    "has_extract_draft_proposal_hidden_npu",
    "has_mega_post_verify_dflash_prep_npu",
    "has_pack_context_taps_npu",
    "has_write_spec_candidates_drafted_npu",
    "is_dflash_op_available_npu",
    "mega_post_verify_dflash_prep_npu",
    "pack_context_taps_npu",
    "supports_dflash_kv_scatter_npu",
    "write_spec_candidates_drafted_npu",
]
