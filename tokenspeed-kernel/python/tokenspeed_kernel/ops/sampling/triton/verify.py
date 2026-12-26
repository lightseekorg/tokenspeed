# SPDX-License-Identifier: MIT AND Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 LightSeek Foundation
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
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

# TokenSpeed samples target rows first, then verifies by token-id comparison.

from __future__ import annotations

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.platform import pdl_enabled


# A mixed batch verifies its decode rows from slices at its first decode
# request: the candidates, the target tokens and the active mask.
@triton.jit(
    do_not_specialize_on_alignment=[
        "candidates_ptr",
        "target_sampled_ptr",
        "active_mask_ptr",
    ],
    do_not_specialize=[
        "predicts_stride",
        "accept_index_row_stride",
        "accept_index_col_stride",
        "accept_token_num_stride",
        "candidates_row_stride",
        "candidates_col_stride",
        "target_sampled_stride",
        "row_accept_stride",
        "active_mask_stride",
    ],
)
def _verify_chain_target_sampled_kernel(
    predicts_ptr,
    accept_index_ptr,
    accept_token_num_ptr,
    candidates_ptr,
    target_sampled_ptr,
    row_accept_ptr,
    active_mask_ptr,
    predicts_stride,
    accept_index_row_stride,
    accept_index_col_stride,
    accept_token_num_stride,
    candidates_row_stride,
    candidates_col_stride,
    target_sampled_stride,
    row_accept_stride,
    active_mask_stride,
    NUM_DRAFT_TOKENS: tl.constexpr,
    WRITE_REJECTED_TARGETS: tl.constexpr,
    FROM_ROW_DECISIONS: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()

    row = tl.program_id(0).to(tl.int64)
    base = row * NUM_DRAFT_TOKENS

    enabled = True
    if active_mask_ptr is not None:
        enabled = tl.load(active_mask_ptr + row * active_mask_stride)
    if enabled:
        tl.store(accept_index_ptr + row * accept_index_row_stride, base)

        active = tl.full((), 1, tl.int32)
        num_accepted = tl.full((), 0, tl.int32)
        for i in tl.range(1, NUM_DRAFT_TOKENS):
            target_id = tl.load(
                target_sampled_ptr + (base + i - 1) * target_sampled_stride
            )
            if WRITE_REJECTED_TARGETS:
                # The Torch greedy reference converts target ids before comparing.
                target_id = target_id.to(tl.int32)
            draft_id = tl.load(
                candidates_ptr + row * candidates_row_stride + i * candidates_col_stride
            )
            if FROM_ROW_DECISIONS:
                # The row decided acceptance itself; an accepted row emits its
                # draft, a rejected one the token it would stop on.
                accepted = (
                    tl.load(row_accept_ptr + (base + i - 1) * row_accept_stride) != 0
                )
                match = (active != 0) & accepted
                target_id = tl.where(accepted, draft_id, target_id)
            else:
                match = (active != 0) & (draft_id == target_id)

            if WRITE_REJECTED_TARGETS:
                tl.store(predicts_ptr + (base + i - 1) * predicts_stride, target_id)
                tl.store(
                    accept_index_ptr
                    + row * accept_index_row_stride
                    + i * accept_index_col_stride,
                    tl.where(match, base + i, -1),
                )
            else:
                tl.store(
                    predicts_ptr + (base + i - 1) * predicts_stride,
                    target_id,
                    mask=match,
                )
                tl.store(
                    accept_index_ptr
                    + row * accept_index_row_stride
                    + i * accept_index_col_stride,
                    base + i,
                    mask=match,
                )

            num_accepted = tl.where(match, i, num_accepted)
            active = tl.where(match, 1, 0)

        if WRITE_REJECTED_TARGETS:
            last = base + NUM_DRAFT_TOKENS - 1
            tl.store(
                predicts_ptr + last * predicts_stride,
                tl.load(target_sampled_ptr + last * target_sampled_stride),
            )
        final_id = tl.load(
            target_sampled_ptr + (base + num_accepted) * target_sampled_stride
        )
        tl.store(accept_token_num_ptr + row * accept_token_num_stride, num_accepted)
        tl.store(predicts_ptr + (base + num_accepted) * predicts_stride, final_id)

    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def _check_chain_inputs(
    predicts: torch.Tensor,
    accept_index: torch.Tensor,
    accept_token_num: torch.Tensor,
    candidates: torch.Tensor,
    target_sampled: torch.Tensor,
) -> None:
    if candidates.ndim != 2:
        raise ValueError(f"candidates must be 2D, got {candidates.ndim}D")
    if accept_index.shape != candidates.shape:
        raise ValueError(
            f"accept_index shape {accept_index.shape} must match candidates {candidates.shape}"
        )
    bs, num_draft_tokens = candidates.shape
    if num_draft_tokens < 1:
        raise ValueError("A verification chain must contain its anchor token")
    total = bs * num_draft_tokens
    if predicts.ndim != 1 or accept_token_num.ndim != 1:
        raise ValueError(
            "Verification token and length outputs must be one-dimensional"
        )
    if predicts.shape[0] < total:
        raise ValueError(f"predicts is too small: {predicts.shape[0]} < {total}")
    if accept_token_num.shape[0] < bs:
        raise ValueError(
            f"accept_token_num is too small: {accept_token_num.shape[0]} < {bs}"
        )
    if target_sampled.numel() < total:
        raise ValueError(
            f"target_sampled is too small: {target_sampled.numel()} < {total}"
        )
    if candidates.dtype != torch.int32:
        raise ValueError(f"candidates must be int32, got {candidates.dtype}")
    if predicts.dtype != torch.int32:
        raise ValueError(f"predicts must be int32, got {predicts.dtype}")
    if accept_index.dtype != torch.int32:
        raise ValueError(f"accept_index must be int32, got {accept_index.dtype}")
    if accept_token_num.dtype != torch.int32:
        raise ValueError(
            f"accept_token_num must be int32, got {accept_token_num.dtype}"
        )
    if target_sampled.dtype not in (torch.int32, torch.int64):
        raise ValueError(
            f"target_sampled must be int32 or int64, got {target_sampled.dtype}"
        )
    if candidates.device.type != "cuda":
        raise ValueError("verify_chain_target_sampled requires CUDA tensors")
    if any(
        t.device != candidates.device
        for t in (predicts, accept_index, accept_token_num, target_sampled)
    ):
        raise ValueError("Verification inputs and outputs must share a device")


def verify_chain_target_sampled(
    predicts: torch.Tensor,
    accept_index: torch.Tensor,
    accept_token_num: torch.Tensor,
    candidates: torch.Tensor,
    target_sampled: torch.Tensor,
    *,
    write_rejected_targets: bool,
    active_mask: torch.Tensor | None = None,
    enable_pdl: bool | None = None,
) -> None:
    """Verify a chain against target token ids, with an explicit output policy.

    Args:
        predicts: Writable int32 [>= batch * width] target-token destination.
        accept_index: Writable int32 [batch,width] flattened accepted row ids.
        accept_token_num: Writable int32 [>= batch] accepted draft counts,
            excluding the bonus token (callers add one).
        candidates: Int32 [batch,width] draft chain; column zero is its anchor.
        target_sampled: Int32/int64 target ids with at least batch * width entries.
        write_rejected_targets: True writes every target id as int32, compares
            after the same int32 conversion, and fills rejected indices with -1,
            matching the Torch greedy reference. False preserves rejected token
            and index tails, so accept_index must be -1-filled on entry.
        active_mask: Optional bool [batch] mask on the same device. False rows
            leave every output unchanged. None verifies every request.
        enable_pdl: Override the platform PDL setting when supplied.

    Returns:
        None. Supplied outputs are updated in place; each chain emits its
        longest matching draft prefix and the target's following bonus token.
    """
    enable_pdl = pdl_enabled() if enable_pdl is None else enable_pdl
    _check_chain_inputs(
        predicts, accept_index, accept_token_num, candidates, target_sampled
    )
    bs, num_draft_tokens = candidates.shape
    if active_mask is not None and (
        active_mask.shape != (bs,)
        or active_mask.dtype != torch.bool
        or active_mask.device != candidates.device
    ):
        raise ValueError("active_mask must be bool [batch] on the candidates device")
    if bs == 0:
        return

    target_sampled = target_sampled.reshape(-1)
    extra_kwargs = {"launch_pdl": True} if enable_pdl else {}
    _verify_chain_target_sampled_kernel[(bs,)](
        predicts,
        accept_index,
        accept_token_num,
        candidates,
        target_sampled,
        None,
        active_mask,
        predicts.stride(0),
        *accept_index.stride(),
        accept_token_num.stride(0),
        *candidates.stride(),
        target_sampled.stride(0),
        0,
        0 if active_mask is None else active_mask.stride(0),
        NUM_DRAFT_TOKENS=num_draft_tokens,
        WRITE_REJECTED_TARGETS=write_rejected_targets,
        FROM_ROW_DECISIONS=False,
        ENABLE_PDL=enable_pdl,
        num_warps=1,
        **extra_kwargs,
    )


@triton.jit
def _verify_chain_greedy_finish_kernel(
    predicts_ptr,
    accept_index_ptr,
    accept_length_ptr,
    candidates_ptr,
    targets_ptr,
    lengths_ptr,
    force_ptr,
    candidates_stride,
    targets_stride,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    SYNTHETIC: tl.constexpr,
    FORCE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    live = col < WIDTH
    base = row * WIDTH
    if SYNTHETIC:
        # write_synthetic_outputs over the verify's outputs: the forced
        # prefix of drafts, then the target at the cutoff.
        length = tl.minimum(tl.load(lengths_ptr + row).to(tl.int32), WIDTH)
        target = tl.load(targets_ptr + row * targets_stride + length - 1)
        prefix = col < length - 1
        draft = tl.load(candidates_ptr + row * candidates_stride + col + 1, prefix, 0)
        token = tl.where(prefix, draft, tl.where(col == length - 1, target, 0))
        index = tl.where(col < length, base + col, -1)
        accepted = length
    else:
        # verify_chain_target_sampled (rejected targets written): every
        # target in place, the longest matching draft prefix accepted.
        token = tl.load(targets_ptr + row * targets_stride + col, live, 0).to(tl.int32)
        chained = col < WIDTH - 1
        draft = tl.load(candidates_ptr + row * candidates_stride + col + 1, chained, 0)
        miss = chained & (draft != token)
        accepted = tl.min(tl.where(miss, col, WIDTH - 1), axis=0) + 1
        index = tl.where(col < accepted, base + col, -1)
    tl.store(predicts_ptr + base + col, token.to(predicts_ptr.dtype.element_ty), live)
    tl.store(
        accept_index_ptr + base + col,
        index.to(accept_index_ptr.dtype.element_ty),
        live,
    )
    if FORCE:
        accepted = tl.where(tl.load(force_ptr + row) != 0, 1, accepted)
    tl.store(accept_length_ptr + row, accepted.to(accept_length_ptr.dtype.element_ty))


def verify_chain_greedy_finish(
    predicts: torch.Tensor,
    accept_index: torch.Tensor,
    accept_length: torch.Tensor,
    candidates: torch.Tensor,
    target_predict: torch.Tensor,
    synthetic_lengths: torch.Tensor | None = None,
    force_single: torch.Tensor | None = None,
) -> None:
    """A greedy chain's verify outputs with the bonus counted, in one launch.

    Without ``synthetic_lengths``: what :func:`verify_chain_target_sampled`
    (rejected targets written) and then ``accept_length += 1`` write. With
    them: what the forced-acceptance ``write_synthetic_outputs`` writes over
    the verify's outputs, then ``accept_length += 1``.

    Args:
        predicts: int32 ``[>= bs x N]`` flat outputs.
        accept_index: int32 ``[bs, N]`` contiguous.
        accept_length: int32 ``[>= bs]``: accepted drafts plus the bonus.
        candidates: int32 ``[bs, N]``, unit column stride: the anchor, then
            the drafts.
        target_predict: int32 or int64 ``[bs, N]``, unit column stride.
        synthetic_lengths: Optional ``[bs]`` forced lengths (past ``N`` count
            as ``N``).
        force_single: Optional bool ``[bs]``: rows whose accept length is 1.
    """
    _check_chain_inputs(
        predicts, accept_index, accept_length, candidates, target_predict
    )
    bs, width = candidates.shape
    if bs == 0:
        return
    targets = target_predict.reshape(bs, width)
    if (
        not accept_index.is_contiguous()
        or candidates.stride(1) != 1
        or targets.stride(1) != 1
        or predicts.stride(0) != 1
        or accept_length.stride(0) != 1
    ):
        raise ValueError("fused chain verify needs unit inner strides")
    _verify_chain_greedy_finish_kernel[(bs,)](
        predicts,
        accept_index,
        accept_length,
        candidates,
        targets,
        synthetic_lengths,
        force_single,
        candidates.stride(0),
        targets.stride(0),
        WIDTH=width,
        BLOCK=triton.next_power_of_2(width),
        SYNTHETIC=synthetic_lengths is not None,
        FORCE=force_single is not None,
        num_warps=1,
    )


def verify_chain_row_decisions(
    *,
    predicts: torch.Tensor,
    accept_index: torch.Tensor,
    accept_token_num: torch.Tensor,
    candidates: torch.Tensor,
    row_accept: torch.Tensor,
    row_token: torch.Tensor,
) -> None:
    """Walk a chain whose rows already decided acceptance.

    Row ``r`` of request ``b`` (flat row ``b * N + r``) accepted draft
    ``candidates[b, r + 1]`` when ``row_accept`` is nonzero, and emits
    ``row_token`` when the chain stops there. Outputs follow
    ``verify_chain_target_sampled(write_rejected_targets=False)``: each chain
    emits its accepted draft prefix, then the token of the first rejecting row
    (or of the last row); rejected index and token tails are left as they
    were, so ``accept_index`` must be -1-filled on entry.

    Args:
        predicts: Writable int32 ``[>= bs * N]`` emitted-token destination.
        accept_index: Writable int32 ``[bs, N]`` flattened accepted row ids.
        accept_token_num: Writable int32 ``[>= bs]`` accepted draft counts,
            excluding the bonus token (callers add one).
        candidates: Int32 ``[bs, N]`` draft chain; column zero is its anchor.
        row_accept: Int32 ``[>= bs * N]`` per-row accept decisions.
        row_token: Int32 ``[>= bs * N]`` per-row stop tokens.

    Returns:
        None. Supplied outputs are updated in place.
    """
    if row_accept.ndim != 1 or row_token.ndim != 1:
        raise ValueError("row_accept and row_token must be one-dimensional")
    if row_accept.dtype != torch.int32 or row_token.dtype != torch.int32:
        raise ValueError(
            f"row_accept and row_token must be int32, got {row_accept.dtype} and "
            f"{row_token.dtype}"
        )
    total = candidates.numel()
    if row_accept.shape[0] < total:
        raise ValueError(f"row_accept is too small: {row_accept.shape[0]} < {total}")
    if row_accept.device != candidates.device:
        raise ValueError("Verification inputs and outputs must share a device")
    _check_chain_inputs(predicts, accept_index, accept_token_num, candidates, row_token)
    bs, num_draft_tokens = candidates.shape
    if bs == 0:
        return

    enable_pdl = pdl_enabled()
    extra_kwargs = {"launch_pdl": True} if enable_pdl else {}
    _verify_chain_target_sampled_kernel[(bs,)](
        predicts,
        accept_index,
        accept_token_num,
        candidates,
        row_token,
        row_accept,
        None,
        predicts.stride(0),
        *accept_index.stride(),
        accept_token_num.stride(0),
        *candidates.stride(),
        row_token.stride(0),
        row_accept.stride(0),
        0,
        NUM_DRAFT_TOKENS=num_draft_tokens,
        WRITE_REJECTED_TARGETS=False,
        FROM_ROW_DECISIONS=True,
        ENABLE_PDL=enable_pdl,
        num_warps=1,
        **extra_kwargs,
    )
