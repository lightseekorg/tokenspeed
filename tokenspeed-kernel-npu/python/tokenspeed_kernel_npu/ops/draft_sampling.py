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
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

"""Native AscendC draft sampling wrappers & clean CPU references (Zero-Triton)."""

from __future__ import annotations

import torch

_LOW_WORD = 0xFFFFFFFF
_I32_MAX = 0x7FFFFFFF


# ---------------------------------------------------------------------------
# Pure-Torch references (exact 0-bit contract, usable on CPU/GPU/NPU)
# ---------------------------------------------------------------------------


def draft_local_argmax_pack_ref(
    base_logits: torch.Tensor,
    org_vocab_start: int,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reference local argmax packed into sortable int64 ``(ordered_key << 32) | (0xFFFFFFFF - global_id)``.

    Guarantees:
    - Explicit NaN (+NaN and -NaN) handling matching ``torch.max`` (NaN outranks finite/+Inf,
      ties among NaNs break by lowest ``global_id``).
    - ``-0.0`` normalized to ``+0.0`` so ``-0.0 == +0.0`` ties break by lowest ``global_id``.
    - Exact finite/Inf monotonic int32 key so cross-rank max breaks ties by lowest ``global_id``.
    """
    rows = int(base_logits.shape[0])
    if out is None:
        out = torch.empty((rows,), dtype=torch.int64, device=base_logits.device)
    if rows == 0:
        return out
    val_f32 = base_logits.float()
    nan_mask = torch.isnan(val_f32)
    is_nan = nan_mask.any(dim=-1)
    nan_arg = nan_mask.to(torch.int64).argmax(dim=-1)
    norm_f32 = torch.where(val_f32 == 0.0, torch.zeros_like(val_f32), val_f32)
    local_max, local_arg = torch.max(norm_f32, dim=-1)
    best_arg = torch.where(is_nan, nan_arg, local_arg)
    v_bits = local_max.contiguous().view(torch.int32)
    v_bits = torch.where(local_max == 0.0, torch.zeros_like(v_bits), v_bits)
    ordered = torch.where(v_bits < 0, v_bits ^ _I32_MAX, v_bits)
    ordered = torch.where(is_nan, torch.full_like(ordered, _I32_MAX), ordered).to(
        torch.int64
    )
    global_id = best_arg.to(torch.int64) + int(org_vocab_start)
    packed = (ordered << 32) | (_LOW_WORD - global_id)
    out.copy_(packed)
    return out


def draft_reduce_and_publish_ref(
    gathered_packed: torch.Tensor,
    block_ids: torch.Tensor,
    next_tokens: torch.Tensor,
    *,
    indices: torch.Tensor | None = None,
    future_input_map: torch.Tensor | None = None,
    spec_candidates_ready: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reference cross-rank reduction + next_tokens write + optional runtime state publish."""
    bs = int(block_ids.shape[0])
    if bs == 0:
        return next_tokens
    spec_num_tokens = int(next_tokens.shape[1])
    num_steps = spec_num_tokens - 1
    best_words = gathered_packed.max(dim=0).values
    winners = (_LOW_WORD - (best_words & _LOW_WORD)).to(torch.int32)
    next_tokens[:, 0] = block_ids[:, 0].to(torch.int32)
    next_tokens[:, 1:] = winners.view(bs, num_steps)
    next_tokens.clamp_(min=0)
    if (
        indices is not None
        and future_input_map is not None
        and spec_candidates_ready is not None
    ):
        idx = indices.to(torch.int64)
        future_input_map[idx, :spec_num_tokens] = next_tokens
        spec_candidates_ready.index_fill_(0, idx, True)
    return next_tokens


def write_spec_candidates_drafted_ref(
    future_input_map: torch.Tensor,
    spec_candidates_ready: torch.Tensor,
    indices: torch.Tensor,
    next_tokens: torch.Tensor,
) -> None:
    """Reference runtime state candidate publish."""
    if indices.numel() == 0:
        return
    idx = indices.to(torch.int64)
    future_input_map[idx] = next_tokens.to(torch.int32)
    spec_candidates_ready.index_fill_(0, idx, True)


def dflash_embed_and_init_residual_ref(
    anchor_ids: torch.Tensor,
    embed_weight: torch.Tensor,
    mask_embedding_partial: torch.Tensor,
    embeds_out: torch.Tensor,
    residual_out: torch.Tensor | None,
    num_embeddings: int,
    draft_query_width: int,
    *,
    zero_anchor: bool = False,
) -> torch.Tensor:
    """Reference anchor-only embedding lookup + mask broadcast + residual zero."""
    bs = int(anchor_ids.shape[0])
    if bs == 0:
        return embeds_out
    view = embeds_out.view(bs, draft_query_width, -1)
    if zero_anchor:
        view[:, 0].zero_()
    else:
        valid = (anchor_ids >= 0) & (anchor_ids < num_embeddings)
        safe_ids = torch.where(valid, anchor_ids.to(torch.int64), 0)
        rows = torch.nn.functional.embedding(safe_ids, embed_weight)
        rows = torch.where(valid.unsqueeze(-1), rows, torch.zeros_like(rows))
        view[:, 0].copy_(rows)
    if draft_query_width > 1:
        view[:, 1:].copy_(mask_embedding_partial)
    if residual_out is not None:
        residual_out.zero_()
    return embeds_out


def dflash_scatter_anchor_embed_and_init_residual_ref(
    anchor_embeds: torch.Tensor,
    mask_embedding_partial: torch.Tensor,
    embeds_out: torch.Tensor,
    residual_out: torch.Tensor | None,
    draft_query_width: int,
) -> torch.Tensor:
    """Reference pre-looked-up anchor scatter + mask broadcast + residual zero."""
    bs = int(anchor_embeds.shape[0])
    if bs == 0:
        return embeds_out
    view = embeds_out.view(bs, draft_query_width, -1)
    view[:, 0].copy_(anchor_embeds)
    if draft_query_width > 1:
        view[:, 1:].copy_(mask_embedding_partial)
    if residual_out is not None:
        residual_out.zero_()
    return embeds_out


def pack_context_taps_ref(
    tap_planes: torch.Tensor,
    out: torch.Tensor,
    num_tokens: int,
) -> torch.Tensor:
    """Reference ``[tap_count, max_tokens, H] -> [num_tokens, tap_count * H]`` pack."""
    if num_tokens == 0:
        return out
    taps = tap_planes[:, :num_tokens, :]
    out.copy_(taps.permute(1, 0, 2).reshape(num_tokens, -1))
    return out


# ---------------------------------------------------------------------------
# Public Entry Points (Native AscendC C++ on NPU + clean Torch fallback)
# ---------------------------------------------------------------------------


def _resolve_custom_op(name: str):
    op = getattr(torch.ops.custom, name, None)
    if op is None:
        try:
            import flash_ops  # noqa: F401
        except ImportError:
            pass
        op = getattr(torch.ops.custom, name, None)
    return op


def draft_local_argmax_pack_npu(
    base_logits: torch.Tensor,
    org_vocab_start: int,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute per-row local argmax and pack ``(ordered_key << 32) | (0xFFFFFFFF - global_id)``."""
    if base_logits.ndim != 2:
        raise ValueError(f"Expected 2D base_logits, got {tuple(base_logits.shape)}")
    rows, vocab_size = base_logits.shape
    if out is None:
        out = torch.empty((rows,), dtype=torch.int64, device=base_logits.device)
    if rows == 0 or vocab_size == 0:
        return out
    if base_logits.device.type == "npu":
        if base_logits.dtype not in (
            torch.bfloat16,
            torch.float16,
            torch.float32,
        ):
            raise TypeError(
                f"npu_draft_local_argmax_pack requires bfloat16/float16/float32, got {base_logits.dtype}"
            )
        native_out = _resolve_custom_op("npu_draft_local_argmax_pack_out")
        if native_out is not None:
            return native_out(base_logits, int(org_vocab_start), out)
        native_fn = _resolve_custom_op("npu_draft_local_argmax_pack")
        if native_fn is not None:
            packed = native_fn(base_logits, int(org_vocab_start))
            out.copy_(packed)
            return out
        raise RuntimeError(
            "torch.ops.custom.npu_draft_local_argmax_pack{_out} is required on NPU"
        )
    return draft_local_argmax_pack_ref(base_logits, org_vocab_start, out=out)


def draft_reduce_and_publish_npu(
    gathered_packed: torch.Tensor,
    block_ids: torch.Tensor,
    next_tokens: torch.Tensor,
    *,
    indices: torch.Tensor | None = None,
    future_input_map: torch.Tensor | None = None,
    spec_candidates_ready: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reduce ``[tp_size, bs * num_steps]`` packed argmax words and write ``next_tokens`` (+ optional state)."""
    bs = int(block_ids.shape[0])
    if bs == 0:
        return next_tokens
    publish = (
        indices is not None
        and future_input_map is not None
        and spec_candidates_ready is not None
    )
    spec_num_tokens = int(next_tokens.shape[1])
    num_steps = spec_num_tokens - 1
    tp_size = int(gathered_packed.shape[0])
    if gathered_packed.device.type == "npu":
        native_fn = _resolve_custom_op("npu_draft_reduce_and_publish")
        if native_fn is None:
            raise RuntimeError(
                "torch.ops.custom.npu_draft_reduce_and_publish is required on NPU"
            )
        if not (
            num_steps > 0
            and tp_size > 0
            and gathered_packed.stride(1) == 1
            and next_tokens.stride(1) == 1
            and (not publish or future_input_map.stride(1) == 1)
            and (not publish or int(future_input_map.shape[1]) >= spec_num_tokens)
        ):
            raise ValueError(
                "npu_draft_reduce_and_publish requires positive num_steps/tp_size and contiguous last dim"
            )
        return native_fn(
            gathered_packed,
            block_ids,
            next_tokens,
            future_input_map if publish else None,
            spec_candidates_ready if publish else None,
            indices if publish else None,
            publish,
        )
    return draft_reduce_and_publish_ref(
        gathered_packed,
        block_ids,
        next_tokens,
        indices=indices,
        future_input_map=future_input_map,
        spec_candidates_ready=spec_candidates_ready,
    )


def write_spec_candidates_drafted_npu(
    future_input_map: torch.Tensor,
    spec_candidates_ready: torch.Tensor,
    indices: torch.Tensor,
    next_tokens: torch.Tensor,
) -> None:
    """Pure-Torch fallback until tokenspeed_kernel_npu.ops.dflash overrides it."""
    write_spec_candidates_drafted_ref(
        future_input_map, spec_candidates_ready, indices, next_tokens
    )


def extract_draft_proposal_hidden_npu(
    draft_hidden: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pure-Torch fallback until tokenspeed_kernel_npu.ops.dflash overrides it."""
    bs, width, hidden_size = draft_hidden.shape
    num_steps = width - 1
    if num_steps <= 0 or bs == 0:
        if out is not None:
            return out
        return draft_hidden.new_empty((0, hidden_size))
    sliced = draft_hidden[:, 1:, :].reshape(-1, hidden_size)
    if out is not None:
        out.copy_(sliced)
        return out
    return sliced.contiguous()


def dflash_embed_and_init_residual_npu(
    anchor_ids: torch.Tensor,
    embed_weight: torch.Tensor,
    mask_embedding_partial: torch.Tensor,
    embeds_out: torch.Tensor,
    residual_out: torch.Tensor | None,
    num_embeddings: int,
    draft_query_width: int,
    *,
    zero_anchor: bool = False,
) -> torch.Tensor:
    """Pure-Torch fallback until tokenspeed_kernel_npu.ops.dflash overrides it."""
    return dflash_embed_and_init_residual_ref(
        anchor_ids,
        embed_weight,
        mask_embedding_partial,
        embeds_out,
        residual_out,
        num_embeddings,
        draft_query_width,
        zero_anchor=zero_anchor,
    )


def dflash_scatter_anchor_embed_and_init_residual_npu(
    anchor_embeds: torch.Tensor,
    mask_embedding_partial: torch.Tensor,
    embeds_out: torch.Tensor,
    residual_out: torch.Tensor | None,
    draft_query_width: int,
) -> torch.Tensor:
    """Pure-Torch fallback until tokenspeed_kernel_npu.ops.dflash overrides it."""
    return dflash_scatter_anchor_embed_and_init_residual_ref(
        anchor_embeds,
        mask_embedding_partial,
        embeds_out,
        residual_out,
        draft_query_width,
    )


def pack_context_taps_npu(
    tap_planes: torch.Tensor,
    out: torch.Tensor,
    num_tokens: int,
) -> torch.Tensor:
    """Pure-Torch fallback until tokenspeed_kernel_npu.ops.dflash overrides it."""
    return pack_context_taps_ref(tap_planes, out, num_tokens)


# Keep DFlash prep lazy re-exports decoupled until M4b switches imports to ops.dflash.
try:
    from .dflash import (  # type: ignore[import-not-found]
        dflash_embed_and_init_residual_npu,
        dflash_scatter_anchor_embed_and_init_residual_npu,
        extract_draft_proposal_hidden_npu,
        pack_context_taps_npu,
        write_spec_candidates_drafted_npu,
    )
except ImportError:
    pass


__all__ = [
    "dflash_embed_and_init_residual_npu",
    "dflash_embed_and_init_residual_ref",
    "dflash_scatter_anchor_embed_and_init_residual_npu",
    "dflash_scatter_anchor_embed_and_init_residual_ref",
    "draft_local_argmax_pack_npu",
    "draft_local_argmax_pack_ref",
    "draft_reduce_and_publish_npu",
    "draft_reduce_and_publish_ref",
    "extract_draft_proposal_hidden_npu",
    "pack_context_taps_npu",
    "pack_context_taps_ref",
    "write_spec_candidates_drafted_npu",
    "write_spec_candidates_drafted_ref",
]
