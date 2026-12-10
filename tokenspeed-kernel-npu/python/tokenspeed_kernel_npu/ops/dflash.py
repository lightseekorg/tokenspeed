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

"""Ascend NPU wrappers for DFlash preparation, context, SwiGLU, and draft sampling ops."""

from __future__ import annotations

import functools
import logging

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)
_SHMEM_TP_UNAVAILABLE_LOGGED = False
_WRITE_CANDIDATES_FALLBACK_LOGGED = False

_LOW_WORD = 0xFFFFFFFF
_I32_MAX = 0x7FFFFFFF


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


def write_spec_candidates_drafted_npu(
    future_input_map: torch.Tensor,
    spec_candidates_ready: torch.Tensor,
    indices: torch.Tensor,
    next_tokens: torch.Tensor,
) -> None:
    if indices.numel() == 0:
        return
    if future_input_map.device.type == "npu":
        op = _resolve_custom_op("npu_write_spec_candidates_drafted")
        if op is not None:
            op(future_input_map, spec_candidates_ready, indices, next_tokens)
            return
        global _WRITE_CANDIDATES_FALLBACK_LOGGED
        if not _WRITE_CANDIDATES_FALLBACK_LOGGED:
            _WRITE_CANDIDATES_FALLBACK_LOGGED = True
            logger.warning(
                "Native AscendC custom::npu_write_spec_candidates_drafted is "
                "unavailable; falling back to eager candidate-state writes"
            )
    idx = indices.to(torch.int64)
    future_input_map[idx] = next_tokens.to(torch.int32)
    spec_candidates_ready.index_fill_(0, idx, True)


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
    vocab_start: int = 0,
    vocab_end: int = -1,
) -> torch.Tensor:
    bs = int(anchor_ids.shape[0])
    if bs == 0:
        return embeds_out
    if embeds_out.device.type == "npu":
        op = _require_custom_op("npu_dflash_embed_and_init_residual")
        if vocab_start != 0 or vocab_end != -1:
            return op(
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
        return op(
            anchor_ids,
            embed_weight,
            mask_embedding_partial,
            embeds_out,
            residual_out,
            int(num_embeddings),
            int(draft_query_width),
            bool(zero_anchor),
        )
    view = embeds_out.view(bs, draft_query_width, -1)
    if zero_anchor:
        view[:, 0].zero_()
    else:
        eff_end = num_embeddings if vocab_end < 0 else min(vocab_end, num_embeddings)
        valid = (anchor_ids >= vocab_start) & (anchor_ids < eff_end)
        local_ids = torch.where(valid, anchor_ids.to(torch.int64) - vocab_start, 0)
        rows = F.embedding(local_ids, embed_weight)
        view[:, 0].copy_(torch.where(valid.unsqueeze(-1), rows, torch.zeros_like(rows)))
    if draft_query_width > 1:
        view[:, 1:].copy_(mask_embedding_partial)
    if residual_out is not None:
        residual_out.zero_()
    return embeds_out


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


def dflash_scatter_anchor_embed_and_init_residual_npu(
    anchor_embeds: torch.Tensor,
    mask_embedding_partial: torch.Tensor,
    embeds_out: torch.Tensor,
    residual_out: torch.Tensor | None,
    draft_query_width: int,
) -> torch.Tensor:
    bs = int(anchor_embeds.shape[0])
    if bs == 0:
        return embeds_out
    if embeds_out.device.type == "npu":
        return _require_custom_op("npu_dflash_scatter_anchor_and_init_residual")(
            anchor_embeds,
            mask_embedding_partial,
            embeds_out,
            residual_out,
            int(draft_query_width),
        )
    view = embeds_out.view(bs, draft_query_width, -1)
    view[:, 0].copy_(anchor_embeds)
    if draft_query_width > 1:
        view[:, 1:].copy_(mask_embedding_partial)
    if residual_out is not None:
        residual_out.zero_()
    return embeds_out


def extract_draft_proposal_hidden_npu(
    draft_hidden: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    bs, width, hidden = draft_hidden.shape
    num_steps = width - 1
    if out is None:
        out = torch.empty(
            (bs * max(num_steps, 0), hidden),
            dtype=draft_hidden.dtype,
            device=draft_hidden.device,
        )
    if bs == 0 or num_steps <= 0:
        return out
    if draft_hidden.device.type == "npu":
        return _require_custom_op("npu_extract_draft_proposal_hidden")(
            draft_hidden, out
        )
    out.copy_(draft_hidden[:, 1:, :].reshape(bs * num_steps, hidden))
    return out


def pack_context_taps_npu(
    tap_planes: torch.Tensor,
    out: torch.Tensor,
    num_tokens: int,
) -> torch.Tensor:
    if num_tokens == 0:
        return out
    if tap_planes.device.type == "npu":
        return _require_custom_op("npu_pack_context_taps")(
            tap_planes, out, int(num_tokens)
        )
    out.copy_(tap_planes[:, :num_tokens, :].permute(1, 0, 2).reshape(num_tokens, -1))
    return out


def dflash_swiglu_npu(
    gate_up: torch.Tensor, out: torch.Tensor | None = None
) -> torch.Tensor:
    rows, two_width = gate_up.shape
    width = two_width // 2
    if out is None:
        out = torch.empty((rows, width), dtype=gate_up.dtype, device=gate_up.device)
    if rows == 0 or width == 0:
        return out
    if gate_up.device.type == "npu":
        return _require_custom_op("npu_dflash_swiglu")(gate_up, out)
    g, u = gate_up.chunk(2, dim=-1)
    out.copy_(F.silu(g) * u)
    return out


def draft_local_argmax_pack_npu(
    base_logits: torch.Tensor,
    org_vocab_start: int,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pack per-row local argmax into sortable int64 ``(ordered_key << 32) | (0xFFFFFFFF - global_id)``."""
    if base_logits.ndim != 2:
        raise ValueError(f"Expected 2D base_logits, got {tuple(base_logits.shape)}")
    rows, vocab_size = base_logits.shape
    if out is None:
        out = torch.empty((rows,), dtype=torch.int64, device=base_logits.device)
    if rows == 0 or vocab_size == 0:
        return out
    if base_logits.device.type == "npu":
        if base_logits.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise TypeError(
                f"npu_draft_local_argmax_pack requires bfloat16/float16/float32, got {base_logits.dtype}"
            )
        native_out = getattr(torch.ops.custom, "npu_draft_local_argmax_pack_out", None)
        if native_out is None:
            native_out = _require_custom_op("npu_draft_local_argmax_pack_out")
        return native_out(base_logits, int(org_vocab_start), out)
    val_f32 = base_logits.float()
    nan_mask = torch.isnan(val_f32)
    is_nan = nan_mask.any(dim=-1)
    norm_f32 = torch.where(val_f32 == 0.0, torch.zeros_like(val_f32), val_f32)
    local_max, local_arg = torch.max(norm_f32, dim=-1)
    best_arg = torch.where(is_nan, nan_mask.to(torch.int64).argmax(dim=-1), local_arg)
    v_bits = torch.where(
        local_max == 0.0,
        torch.zeros(rows, dtype=torch.int32, device=base_logits.device),
        local_max.contiguous().view(torch.int32),
    )
    ordered = torch.where(v_bits < 0, v_bits ^ _I32_MAX, v_bits)
    ordered = torch.where(is_nan, torch.full_like(ordered, _I32_MAX), ordered).to(
        torch.int64
    )
    out.copy_(
        (ordered << 32)
        | (_LOW_WORD - (best_arg.to(torch.int64) + int(org_vocab_start)))
    )
    return out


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
    if gathered_packed.device.type == "npu":
        if not (
            num_steps > 0
            and gathered_packed.shape[0] > 0
            and gathered_packed.stride(1) == 1
            and next_tokens.stride(1) == 1
            and (not publish or future_input_map.stride(1) == 1)
            and (not publish or int(future_input_map.shape[1]) >= spec_num_tokens)
        ):
            raise ValueError(
                "npu_draft_reduce_and_publish requires positive num_steps/tp_size and contiguous last dim"
            )
        return _require_custom_op("npu_draft_reduce_and_publish")(
            gathered_packed,
            block_ids,
            next_tokens,
            future_input_map if publish else None,
            spec_candidates_ready if publish else None,
            indices if publish else None,
            publish,
        )
    best_words = gathered_packed.max(dim=0).values
    winners = (_LOW_WORD - (best_words & _LOW_WORD)).to(torch.int32)
    next_tokens[:, 0] = block_ids[:, 0].to(torch.int32)
    next_tokens[:, 1:] = winners.view(bs, num_steps)
    next_tokens.clamp_(min=0)
    if publish:
        idx = indices.to(torch.int64)
        future_input_map[idx, :spec_num_tokens] = next_tokens
        spec_candidates_ready.index_fill_(0, idx, True)
    return next_tokens


def try_create_dflash_shmem_tp_owner(
    *,
    tp_rank: int,
    tp_size: int,
    group,
    max_tokens: int = 128,
    hidden_size: int = 4096,
):
    """Attach active SHMEM region 'dflash_shmem_tp' or initialize ACL IPC peer arena."""
    global _SHMEM_TP_UNAVAILABLE_LOGGED
    if not hasattr(torch.ops.custom, "npu_dflash_shmem_all_gather"):
        try:
            import flash_ops  # noqa: F401
        except ImportError:
            return None
    if not hasattr(torch.ops.custom, "npu_dflash_shmem_all_gather"):
        return None
    try:
        from flash_ops import shmem
        from flash_ops.dflash.shmem_tp import DflashShmemTp
    except ImportError as exc:
        if not _SHMEM_TP_UNAVAILABLE_LOGGED:
            _SHMEM_TP_UNAVAILABLE_LOGGED = True
            logger.warning(
                f"DFlash SHMEM TP8 unavailable (missing flash_ops.dflash.shmem_tp): {exc}"
            )
        return None

    if shmem.is_initialized():
        try:
            return DflashShmemTp.from_active_shmem(
                max_tokens=max_tokens, hidden_size=hidden_size
            )
        except (RuntimeError, OSError) as exc:
            logger.debug(
                f"Active SHMEM attachment for DFlash TP8 failed; falling back to ACL IPC: {exc}"
            )
    try:
        return DflashShmemTp.from_ipc_group(
            tp_rank=tp_rank,
            tp_size=tp_size,
            group=group,
            max_tokens=max_tokens,
            hidden_size=hidden_size,
        )
    except (RuntimeError, OSError) as exc:
        if not _SHMEM_TP_UNAVAILABLE_LOGGED:
            _SHMEM_TP_UNAVAILABLE_LOGGED = True
            logger.warning(
                f"DFlash SHMEM TP8 ACL IPC initialization failed; falling back to HCCL: {exc}"
            )
        return None


def kda_replay_commit_slice_npu(
    descriptors: torch.Tensor,
    raw: torch.Tensor,
    updates: torch.Tensor,
    reads: list[torch.Tensor] | tuple[torch.Tensor, ...],
    tables: list[torch.Tensor] | tuple[torch.Tensor, ...],
    accepted: torch.Tensor,
    anchor: torch.Tensor,
    *,
    heads: int,
    pages: int,
    state_page_stride: int,
    state_head_stride: int,
    conv_page_stride: int,
    conv_history_stride: int,
    max_blocks: int = 48,
    layer_begin: int = 0,
    layer_end: int = -1,
    bypass_l2: bool = True,
) -> None:
    """Commit layer slice ``[layer_begin, layer_end)`` of KDA ReplaySSM with optional L2 bypass."""
    op = _require_custom_op("npu_kda_replay_commit")
    eff_end = int(descriptors.shape[0]) if layer_end < 0 else int(layer_end)
    if layer_begin >= eff_end:
        return
    slice_op = getattr(op, "slice", None)
    if slice_op is not None:
        slice_op(
            descriptors,
            raw,
            updates,
            list(reads),
            list(tables),
            accepted,
            anchor,
            int(heads),
            int(pages),
            int(state_page_stride),
            int(state_head_stride),
            int(conv_page_stride),
            int(conv_history_stride),
            int(max_blocks),
            int(layer_begin),
            int(eff_end),
            bool(bypass_l2),
        )
        return
    if layer_begin != 0 or eff_end != int(descriptors.shape[0]):
        raise RuntimeError(
            "custom::npu_kda_replay_commit.slice is unavailable; rebuild flash_ops"
        )
    capped_op = getattr(op, "capped", None)
    if capped_op is not None:
        capped_op(
            descriptors,
            raw,
            updates,
            list(reads),
            list(tables),
            accepted,
            anchor,
            int(heads),
            int(pages),
            int(state_page_stride),
            int(state_head_stride),
            int(conv_page_stride),
            int(conv_history_stride),
            int(max_blocks),
        )
        return
    op(
        descriptors,
        raw,
        updates,
        list(reads),
        list(tables),
        accepted,
        anchor,
        int(heads),
        int(pages),
        int(state_page_stride),
        int(state_head_stride),
        int(conv_page_stride),
        int(conv_history_stride),
    )


__all__ = [
    "dflash_embed_and_init_residual_npu",
    "dflash_kv_scatter_npu",
    "dflash_scatter_anchor_embed_and_init_residual_npu",
    "dflash_swiglu_npu",
    "draft_local_argmax_pack_npu",
    "draft_reduce_and_publish_npu",
    "extract_draft_proposal_hidden_npu",
    "is_dflash_op_available_npu",
    "kda_replay_commit_slice_npu",
    "pack_context_taps_npu",
    "supports_dflash_kv_scatter_npu",
    "try_create_dflash_shmem_tp_owner",
    "write_spec_candidates_drafted_npu",
]
