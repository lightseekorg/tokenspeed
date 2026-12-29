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

"""Record an Eagle chain draft step's tokens and advance the chain in one launch.

After draft step ``i`` the drafter writes the step's proposed ids (mapped to
the target vocabulary through ``hot_token_ids`` when the draft has its own)
into column ``i + 1`` of the verify window, and, before another step, moves
every request's draft position and draft sequence length one token on. CUDA
and ROCm run one Triton kernel in place of the copy and the two adds; other
devices run those tensor statements.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton

__all__ = ["advance_draft_chain_step"]

_BLOCK = 128


@triton.jit(do_not_specialize=["column", "batch_size", "advance"])
def _advance_draft_chain_step_kernel(
    ids_ptr,
    hot_ptr,
    tokens_ptr,
    tokens_row_stride,
    column,
    positions_ptr,
    seq_lens_ptr,
    batch_size,
    advance,
    HAS_HOT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = rows < batch_size
    ids = tl.load(ids_ptr + rows, mask=mask, other=0).to(tl.int64)
    if HAS_HOT:
        ids = tl.load(hot_ptr + ids, mask=mask, other=0)
    tl.store(
        tokens_ptr + rows.to(tl.int64) * tokens_row_stride + column,
        ids.to(tokens_ptr.dtype.element_ty),
        mask=mask,
    )
    if advance != 0:
        positions = tl.load(positions_ptr + rows, mask=mask, other=0)
        tl.store(positions_ptr + rows, positions + 1, mask=mask)
        seq_lens = tl.load(seq_lens_ptr + rows, mask=mask, other=0)
        tl.store(seq_lens_ptr + rows, seq_lens + 1, mask=mask)


def advance_draft_chain_step(
    draft_ids: torch.Tensor,
    hot_token_ids: torch.Tensor | None,
    next_tokens: torch.Tensor,
    column: int,
    positions: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    advance: bool,
) -> None:
    """``next_tokens[:, column] = hot_token_ids[draft_ids]`` (or the ids
    themselves) and, with ``advance``, ``positions += 1`` and
    ``seq_lens += 1``: the statements one Eagle chain draft step ends with.

    Args:
        draft_ids: ``[batch]`` integer ids the step proposed, in the draft
            vocabulary.
        hot_token_ids: ``[draft_vocab]`` integer target ids of the draft
            vocabulary, or None when the draft shares the target's.
        next_tokens: ``[batch, width]`` integer verify window with unit
            column stride; column ``column`` receives the ids.
        column: The step's window column.
        positions: ``[batch]`` int32 draft positions, advanced in place.
        seq_lens: ``[batch]`` int32 draft sequence lengths, advanced in place.
        advance: Whether another draft step follows.

    Returns:
        None. ``next_tokens``, ``positions`` and ``seq_lens`` are updated in
        place.

    Raises:
        ValueError: A tensor is not the shape, dtype or layout the update
            indexes with.
    """
    batch_size = draft_ids.shape[0]
    if draft_ids.ndim != 1 or draft_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("draft_ids must be a 1D int32/int64 tensor")
    if next_tokens.ndim != 2 or next_tokens.shape[0] != batch_size:
        raise ValueError(f"next_tokens must be [{batch_size}, width]")
    if next_tokens.stride(1) != 1 or not 0 <= column < next_tokens.shape[1]:
        raise ValueError("next_tokens needs a unit column stride and the column")
    for name, lengths in (("positions", positions), ("seq_lens", seq_lens)):
        if (
            lengths.shape != (batch_size,)
            or lengths.dtype != torch.int32
            or not lengths.is_contiguous()
        ):
            raise ValueError(f"{name} must be a contiguous [{batch_size}] int32 tensor")
    if hot_token_ids is not None and (
        hot_token_ids.ndim != 1 or not hot_token_ids.is_contiguous()
    ):
        raise ValueError("hot_token_ids must be a contiguous 1D tensor")
    tensors = [draft_ids, next_tokens, positions, seq_lens] + (
        [] if hot_token_ids is None else [hot_token_ids]
    )
    if any(t.device != draft_ids.device for t in tensors):
        raise ValueError("advance_draft_chain_step needs colocated tensors")
    if batch_size == 0:
        return
    if draft_ids.device.type != "cuda":
        next_tokens[:, column] = (
            draft_ids if hot_token_ids is None else hot_token_ids[draft_ids]
        )
        if advance:
            positions.add_(1)
            seq_lens.add_(1)
        return
    _advance_draft_chain_step_kernel[(triton.cdiv(batch_size, _BLOCK),)](
        draft_ids.contiguous(),
        draft_ids if hot_token_ids is None else hot_token_ids,
        next_tokens,
        next_tokens.stride(0),
        column,
        positions,
        seq_lens,
        batch_size,
        int(advance),
        HAS_HOT=hot_token_ids is not None,
        BLOCK=_BLOCK,
        num_warps=4,
    )
