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

"""Ascend NPU wrappers for DFlash preparation, context, and SwiGLU ops."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _resolve_custom_op(name: str):
    op = getattr(torch.ops.custom, name, None)
    if op is None:
        try:
            import flash_ops  # noqa: F401
        except ImportError:
            return None
        op = getattr(torch.ops.custom, name, None)
    return op


# ---------------------------------------------------------------------------
# PyTorch Golden References (CPU fallback & 0-bit parity ground truth)
# ---------------------------------------------------------------------------


def write_spec_candidates_drafted_ref(
    future_input_map: torch.Tensor,
    spec_candidates_ready: torch.Tensor,
    indices: torch.Tensor,
    next_tokens: torch.Tensor,
) -> None:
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
    bs = int(anchor_ids.shape[0])
    if bs == 0:
        return embeds_out
    view = embeds_out.view(bs, draft_query_width, -1)
    if zero_anchor:
        view[:, 0].zero_()
    else:
        valid = (anchor_ids >= 0) & (anchor_ids < num_embeddings)
        safe_ids = torch.where(valid, anchor_ids.to(torch.int64), 0)
        rows = F.embedding(safe_ids, embed_weight)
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


def extract_draft_proposal_hidden_ref(
    draft_hidden: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    bs = int(draft_hidden.shape[0])
    num_steps = int(draft_hidden.shape[1]) - 1
    hidden = int(draft_hidden.shape[2])
    if out is None:
        out = torch.empty(
            (bs * num_steps, hidden), dtype=draft_hidden.dtype, device=draft_hidden.device
        )
    if bs == 0 or num_steps <= 0:
        return out
    out.copy_(draft_hidden[:, 1:, :].reshape(bs * num_steps, hidden))
    return out


def pack_context_taps_ref(
    tap_planes: torch.Tensor,
    out: torch.Tensor,
    num_tokens: int,
) -> torch.Tensor:
    if num_tokens == 0:
        return out
    taps = tap_planes[:, :num_tokens, :]
    out.copy_(taps.permute(1, 0, 2).reshape(num_tokens, -1))
    return out


# ---------------------------------------------------------------------------
# Native AscendC Dispatch Wrappers (Zero Triton)
# ---------------------------------------------------------------------------


def _require_custom_op(name: str):
    op = getattr(torch.ops.custom, name, None)
    if op is None:
        try:
            import flash_ops  # noqa: F401
        except ImportError:
            pass
        op = getattr(torch.ops.custom, name, None)
    if op is None:
        raise RuntimeError(
            f"Native AscendC custom::{name} is unavailable on NPU; rebuild flash_ops"
        )
    return op


def write_spec_candidates_drafted_npu(
    future_input_map: torch.Tensor,
    spec_candidates_ready: torch.Tensor,
    indices: torch.Tensor,
    next_tokens: torch.Tensor,
) -> None:
    if indices.numel() == 0:
        return
    if future_input_map.device.type == "npu":
        _require_custom_op("npu_write_spec_candidates_drafted")(
            future_input_map, spec_candidates_ready, indices, next_tokens
        )
        return
    write_spec_candidates_drafted_ref(
        future_input_map, spec_candidates_ready, indices, next_tokens
    )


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
    if anchor_ids.shape[0] == 0:
        return embeds_out
    if embeds_out.device.type == "npu":
        return _require_custom_op("npu_dflash_embed_and_init_residual")(
            anchor_ids,
            embed_weight,
            mask_embedding_partial,
            embeds_out,
            residual_out,
            int(num_embeddings),
            int(draft_query_width),
            bool(zero_anchor),
        )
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
    if anchor_embeds.shape[0] == 0:
        return embeds_out
    if embeds_out.device.type == "npu":
        return _require_custom_op("npu_dflash_scatter_anchor_and_init_residual")(
            anchor_embeds,
            mask_embedding_partial,
            embeds_out,
            residual_out,
            int(draft_query_width),
        )
    return dflash_scatter_anchor_embed_and_init_residual_ref(
        anchor_embeds,
        mask_embedding_partial,
        embeds_out,
        residual_out,
        draft_query_width,
    )


def extract_draft_proposal_hidden_npu(
    draft_hidden: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    bs = int(draft_hidden.shape[0])
    num_steps = int(draft_hidden.shape[1]) - 1
    hidden = int(draft_hidden.shape[2])
    if out is None:
        out = torch.empty(
            (bs * num_steps, hidden), dtype=draft_hidden.dtype, device=draft_hidden.device
        )
    if bs == 0 or num_steps <= 0:
        return out
    if draft_hidden.device.type == "npu":
        return _require_custom_op("npu_extract_draft_proposal_hidden")(draft_hidden, out)
    return extract_draft_proposal_hidden_ref(draft_hidden, out)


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
    return pack_context_taps_ref(tap_planes, out, num_tokens)


def dflash_swiglu_npu(gate_up: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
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


__all__ = [
    "dflash_embed_and_init_residual_npu",
    "dflash_embed_and_init_residual_ref",
    "dflash_scatter_anchor_embed_and_init_residual_npu",
    "dflash_scatter_anchor_embed_and_init_residual_ref",
    "dflash_swiglu_npu",
    "extract_draft_proposal_hidden_npu",
    "extract_draft_proposal_hidden_ref",
    "pack_context_taps_npu",
    "pack_context_taps_ref",
    "write_spec_candidates_drafted_npu",
    "write_spec_candidates_drafted_ref",
]
