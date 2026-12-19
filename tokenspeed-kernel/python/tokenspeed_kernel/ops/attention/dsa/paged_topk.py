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

"""Shared paged decode Top-K for the DeepGEMM and TRT-LLM scorers.

Each scorer supplies its schedule and logits. The common path selects
causally visible positions and maps them to physical KV slots.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from tokenspeed_kernel.ops.attention.dsa._triton.topk import (
    local_topk_to_global_slots,
    mark_forced_initial_local_logits,
)
from tokenspeed_kernel.ops.attention.dsa.cuda import (
    has_ragged_decode_topk,
    ragged_decode_topk,
)
from tokenspeed_kernel.ops.attention.dsa.flashinfer import (
    has_deterministic_decode_topk as has_flashinfer_topk,
)
from tokenspeed_kernel.ops.attention.dsa.flashinfer import (
    row_invariant_topk,
)
from tokenspeed_kernel.ops.attention.dsa.gvr_topk import (
    causal_row_lengths,
    gvr_decode_topk,
    has_gvr_topk,
)
from tokenspeed_kernel.platform import pdl_enabled

__all__ = [
    "DETERMINISTIC_DECODE_DTYPES",
    "PAGED_DECODE_TOPK_FEATURES",
    "decode_topk_from_logits",
    "decode_topk_policy",
    "paged_decode_topk",
]


# The two scorers share the same selector. GVR can provide deterministic
# FP32 decode even on FlashInfer builds without the tie-break API.
DETERMINISTIC_DECODE_DTYPES = frozenset(
    dtype
    for dtype in (torch.float32, torch.bfloat16)
    if (dtype == torch.float32 and has_gvr_topk()) or has_flashinfer_topk()
)
PAGED_DECODE_TOPK_FEATURES = frozenset(
    {"forced_initial_local", "requires_dsa_schedule", "cuda_graph"}
) | (frozenset({"batch_invariant"}) if DETERMINISTIC_DECODE_DTYPES else frozenset())


def decode_topk_policy(
    logits_dtype: torch.dtype, *, slot_order: str, batch_invariant: bool
) -> tuple[bool, bool]:
    """Return (use_gvr, deterministic) for both scheduling and selection."""
    deterministic = slot_order == "sorted" or batch_invariant
    use_gvr = has_gvr_topk() and (not deterministic or logits_dtype == torch.float32)
    return use_gvr, deterministic


def paged_decode_topk(
    score: Callable,
    q: torch.Tensor,
    weights: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    *,
    logits_dtype: torch.dtype,
    page_size: int,
    topk: int,
    softmax_scale: float,
    index_k_cache: torch.Tensor,
    slot_order: str,
    q_len_per_req: int,
    q_scales: torch.Tensor | None = None,
    index_k_format: str | None = None,
    seq_lens_2d: torch.Tensor | None = None,
    plan: object,
    out: torch.Tensor | None = None,
    lens_out: torch.Tensor | None = None,
    initial_tokens: int,
    local_tokens: int,
    batch_invariant: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the provider's paged scorer, then select and map visible KV slots."""
    max_seq_len = block_table.shape[1] * page_size
    if index_k_format == "mxfp4":
        if q_scales is None:
            raise TypeError("MXFP4 decode requires q_scales")
    elif q_scales is not None:
        raise TypeError("FP8 decode folds q_scales into the weights")
    logits = score(
        q,
        weights,
        seq_lens,
        block_table,
        index_k_cache=index_k_cache,
        q_scales=q_scales,
        index_k_format=index_k_format,
        seq_lens_2d=seq_lens_2d,
        page_size=page_size,
        q_len_per_req=q_len_per_req,
        topk=topk,
        softmax_scale=softmax_scale,
        logits_dtype=logits_dtype,
        plan=plan,
    )
    if logits is None:
        # The table bounds every causal prefix. No scores are needed.
        out, lens_out = _decode_topk_outputs(
            out, lens_out, tokens=q.shape[0], topk=topk, device=q.device
        )
        positions = torch.arange(topk, dtype=torch.int32, device=q.device)
        return local_topk_to_global_slots(
            local_topk_offsets=positions.expand(q.shape[0], -1),
            block_table=block_table,
            block_size=page_size,
            seq_lens=seq_lens,
            q_len_per_req=q_len_per_req,
            out=out,
            lens_out=lens_out,
        )
    return decode_topk_from_logits(
        logits,
        seq_lens,
        block_table,
        page_size=page_size,
        topk=topk,
        q_len_per_req=q_len_per_req,
        max_seq_len=max_seq_len,
        out=out,
        lens_out=lens_out,
        initial_tokens=initial_tokens,
        local_tokens=local_tokens,
        batch_invariant=batch_invariant,
        slot_order=slot_order,
    )


def _decode_topk_outputs(
    out: torch.Tensor | None,
    lens_out: torch.Tensor | None,
    *,
    tokens: int,
    topk: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The caller's slot rows and counts, or new ones.

    The slot rows are int32 ``[tokens, topk]`` with unit column stride and the
    counts int32 ``[tokens]``.
    """
    if out is None:
        out = torch.empty((tokens, topk), dtype=torch.int32, device=device)
    elif (
        out.shape != (tokens, topk)
        or out.dtype != torch.int32
        or out.device != device
        or out.stride(1) != 1
    ):
        raise ValueError(
            f"out must be int32 [{tokens}, {topk}] with unit column stride on "
            f"{device}, got {tuple(out.shape)} {out.dtype} {out.device} "
            f"strides {out.stride()}"
        )
    if lens_out is None:
        lens_out = torch.empty((tokens,), dtype=torch.int32, device=device)
    elif (
        lens_out.shape != (tokens,)
        or lens_out.dtype != torch.int32
        or lens_out.device != device
        or lens_out.stride(0) != 1
    ):
        raise ValueError(
            f"lens_out must be contiguous int32 [{tokens}] on {device}, got "
            f"{tuple(lens_out.shape)} {lens_out.dtype} {lens_out.device}"
        )
    return out, lens_out


def decode_topk_from_logits(
    logits: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    *,
    page_size: int,
    topk: int,
    q_len_per_req: int,
    max_seq_len: int,
    out: torch.Tensor | None,
    lens_out: torch.Tensor | None,
    initial_tokens: int,
    local_tokens: int,
    batch_invariant: bool,
    slot_order: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select visible columns of paged MQA logits and map them to cache slots.

    DeepGEMM and TRT-LLM can both pad the row stride past max_seq_len.
    Only the causal prefix is valid. Forced windows and deterministic
    selection modify the scores in place. Sorted output orders the selected
    logical positions before page lookup. Return the physical slot IDs and
    per-row counts, reusing the caller's buffers when supplied.
    """
    out, lens_out = _decode_topk_outputs(
        out, lens_out, tokens=logits.shape[0], topk=topk, device=logits.device
    )
    use_gvr, deterministic = decode_topk_policy(
        logits.dtype, slot_order=slot_order, batch_invariant=batch_invariant
    )
    use_ragged = (
        not (deterministic or use_gvr)
        and logits.dtype == torch.float32
        and has_ragged_decode_topk()
    )
    # Per-row lengths only where a consumer reads them, built once.
    row_lengths = (
        causal_row_lengths(seq_lens, q_len_per_req)
        if initial_tokens + local_tokens > 0 or not (use_gvr or use_ragged)
        else None
    )
    if initial_tokens + local_tokens > 0:
        mark_forced_initial_local_logits(
            logits,
            row_lengths,
            initial_tokens=initial_tokens,
            local_tokens=local_tokens,
        )
    local_topk_offsets = torch.empty_like(out)
    if use_gvr:
        # Length-aware like the ragged path below: no pre-masking needed.
        gvr_decode_topk(
            logits,
            seq_lens,
            q_len_per_req=q_len_per_req,
            max_seq_len=max_seq_len,
            out=local_topk_offsets,
            deterministic=deterministic,
        )
    elif use_ragged:
        ragged_decode_topk(
            logits,
            local_topk_offsets,
            topk,
            lengths=seq_lens,
            q_len_per_req=q_len_per_req,
            max_seq_len=max_seq_len,
            enable_pdl=pdl_enabled(),
        )
    else:
        # Batch-invariant selection, or no ragged CUDA top-k: mask each row
        # to its causal window first.
        row_invariant_topk(logits, row_lengths, local_topk_offsets, topk)
        if slot_order == "sorted":
            # Sort logical positions before translating through recycled pages.
            # Masked columns have offsets >= length and sort to the tail.
            local_topk_offsets = local_topk_offsets.sort(dim=-1).values

    return local_topk_to_global_slots(
        local_topk_offsets=local_topk_offsets,
        block_table=block_table,
        block_size=int(page_size),
        seq_lens=seq_lens,
        q_len_per_req=q_len_per_req,
        out=out,
        lens_out=lens_out,
    )
