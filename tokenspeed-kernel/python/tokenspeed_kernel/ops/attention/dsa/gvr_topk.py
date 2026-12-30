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

"""GVR selection for DSA decode, prefill, KVP candidates and KPool.

All paths share the per-device workspace in the runtime's zeroed state
region. Decode also uses the prefill entry point for unsupported batches.
"""

from __future__ import annotations

import torch
from tokenspeed_kernel.compile_monitor import is_serving
from tokenspeed_kernel.ops.attention.dsa._triton import index_candidates
from tokenspeed_kernel.ops.attention.dsa._workspace import grown_constant
from tokenspeed_kernel.ops.tuning import is_warming_up
from tokenspeed_kernel.platform import ArchVersion, current_platform, pdl_enabled

__all__ = [
    "causal_row_lengths",
    "gvr_decode_topk",
    "gvr_index_candidates",
    "gvr_prefill_topk",
    "gvr_row_decode_topk",
    "has_gvr_topk",
    "warmup_gvr_prefill_topk",
]


# TensorRT-LLM's self-sampling GVR exact top-k (thirdparty/cute_dsl/gvr_topk).
# Its plans also cover Hopper (SM 9.0), where TokenSpeed has not measured them
# against the leaves' other selectors.
_GVR_TOPK_ARCHS = frozenset(
    {ArchVersion(10, 0), ArchVersion(10, 3), ArchVersion(10, 7)}
)
_gvr_host = None
gvr_workspace = None
if current_platform().is_nvidia and current_platform().arch_version in _GVR_TOPK_ARCHS:
    from tokenspeed_kernel.thirdparty.cute_dsl.gvr_topk import (
        gvr_topk_decode_self_sampling_host as _gvr_host,
    )
    from tokenspeed_kernel.thirdparty.cute_dsl.gvr_topk.workspace import gvr_workspace


def has_gvr_topk() -> bool:
    """Whether the production DSA and KPool leaves select with GVR."""
    return _gvr_host is not None


def gvr_decode_topk(
    logits: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    q_len_per_req: int,
    max_seq_len: int,
    out: torch.Tensor,
    deterministic: bool,
) -> torch.Tensor:
    """Exact per-row top-k of decode indexer logits with the self-sampling GVR.

    Ordinary selection may choose any keys tied at the threshold.
    The row count fixes GVR's decode plan, so under kernel
    warmup the call first runs every smaller multiple of ``q_len_per_req`` rows
    of ``logits`` that is not compiled yet: a warmup decode at the largest batch
    compiles every batch. CUDA graph capture also prepares its decode batch sizes.
    A serving batch without a decode plan, such as an eager batch above the
    largest CUDA graph, selects through GVR's prefill plans
    (``_gvr_decode_topk_via_prefill``). Once those plans are warm, serving does
    not compile new per-batch decode plans. A prefill-only startup that bypasses
    GVR can leave the first eager serving call to compile prefill plans.

    Args:
        logits: FP32 or BF16 ``[requests * q_len_per_req, columns]`` scores with
            unit column stride, a row stride divisible by 4 (FP32) or 8 (BF16)
            and a 16-byte aligned base. Row ``r`` holds verify row
            ``r % q_len_per_req`` of request ``r // q_len_per_req``, whose
            candidates are its first ``seq_lens[r // q_len_per_req] -
            q_len_per_req + 1 + r % q_len_per_req`` columns.
        seq_lens: int32 ``[requests]`` context lengths.
        q_len_per_req: Query rows per request.
        max_seq_len: Upper bound of every row's candidate count, fixed for the
            server (the block-table capacity); it picks the launch plan.
        out: Contiguous, 16-byte aligned int32 ``[rows, topk]`` output.
        deterministic: For FP32, break ties by lowest position and return
            positions in ascending order across batch sizes and kernel routes.

    Returns:
        ``out``: each row's selected columns. A row of at
        most ``topk`` candidates gets ``0 .. n - 1`` and then ``-1``.

    Raises:
        RuntimeError: Under CUDA graph capture, when no eager call has
            allocated the device's workspace or compiled this batch's decode
            plan; run one eager call (kernel warmup) before capture.
    """
    workspace = gvr_workspace(logits.device)
    # Deterministic GVR requires PDL off. The plan key must match the launch,
    # including the prefill plans used for uncaptured serving batches.
    pdl = pdl_enabled() and not deterministic
    plan_args = dict(
        next_n=q_len_per_req,
        compress_ratio=1,
        max_seq_len=max_seq_len,
        deterministic=deterministic,
        pdl=pdl,
    )
    if not _gvr_host.varlen_ready(logits, out, **plan_args):
        if is_serving():
            return _gvr_decode_topk_via_prefill(
                logits,
                seq_lens,
                q_len_per_req=q_len_per_req,
                max_seq_len=max_seq_len,
                out=out,
                deterministic=deterministic,
            )
        if not torch.cuda.is_current_stream_capturing():
            warmup_gvr_prefill_topk(
                out.shape[1],
                logits.dtype,
                logits.device,
                pdl=pdl,
                deterministic=deterministic,
            )
    if is_warming_up():
        for rows in range(q_len_per_req, logits.shape[0], q_len_per_req):
            if not _gvr_host.varlen_ready(logits[:rows], out[:rows], **plan_args):
                _gvr_host.run_varlen(
                    logits[:rows],
                    seq_lens[: rows // q_len_per_req],
                    out[:rows],
                    workspace=workspace,
                    **plan_args,
                )
    # The native tie break fixes the set, but different routes emit it in
    # different orders. Sort logical positions before mapping recycled pages.
    _gvr_host.run_varlen(
        logits,
        seq_lens,
        out,
        workspace=workspace,
        sorting="ascending" if deterministic else None,
        **plan_args,
    )
    return out


def gvr_row_decode_topk(
    logits: torch.Tensor,
    row_lengths: torch.Tensor,
    *,
    max_seq_len: int,
    out: torch.Tensor,
) -> torch.Tensor:
    """Select exact per-row top-k decode scores with self-sampling GVR.

    Each row carries its own valid column count in ``row_lengths``
    (``next_n=1``). Unlike ``gvr_decode_topk``, kernel warmup precompiles the
    shared prefill fallback plans and the current batch shape without sweeping
    every smaller row count down to 1. CUDA graph capture compiles each
    captured batch's decode plan on its pre-capture eager pass, and any
    uncaptured serving batch selects through the warmed prefill plans without
    compiling.

    Args:
        logits: FP32 or BF16 ``[rows, columns]`` scores with unit column
            stride, a row stride divisible by 4 (FP32) or 8 (BF16), and a
            16-byte aligned base. Row ``r`` selects from columns
            ``[0, row_lengths[r])``.
        row_lengths: Contiguous int32 ``[rows]`` per-row valid counts.
        max_seq_len: Capture-stable upper bound of every row's valid count;
            it selects the GVR launch plan.
        out: Contiguous, 16-byte aligned int32 ``[rows, topk]`` output.

    Returns:
        ``out``: each row's selected column indices. A row of at most ``topk``
        valid columns receives ``0 .. n - 1`` followed by ``-1``.

    Raises:
        RuntimeError: Under CUDA graph capture, when no eager call has
            allocated the device's workspace or compiled this batch's decode
            plan; run one eager call before capture.
    """
    if logits.shape[0] == 0:
        return out
    workspace = gvr_workspace(logits.device)
    pdl = pdl_enabled()
    plan_args = dict(
        next_n=1,
        compress_ratio=1,
        max_seq_len=max_seq_len,
        deterministic=False,
        pdl=pdl,
    )
    if not _gvr_host.varlen_ready(logits, out, **plan_args):
        if is_serving():
            row_ends = row_lengths.clamp(0, logits.shape[1])
            return gvr_prefill_topk(
                logits,
                torch.zeros_like(row_ends),
                row_ends,
                max_row_keys=min(max_seq_len, logits.shape[1]),
                out=out,
                deterministic=False,
            )
        if not torch.cuda.is_current_stream_capturing():
            warmup_gvr_prefill_topk(
                out.shape[1],
                logits.dtype,
                logits.device,
                pdl=pdl,
                deterministic=False,
            )
    if is_warming_up() and not torch.cuda.is_current_stream_capturing():
        warmup_gvr_prefill_topk(
            out.shape[1],
            logits.dtype,
            logits.device,
            pdl=pdl,
            deterministic=False,
        )
    _gvr_host.run_varlen(
        logits,
        row_lengths,
        out,
        workspace=workspace,
        sorting=None,
        **plan_args,
    )
    return out


def causal_row_lengths(seq_lens: torch.Tensor, q_len_per_req: int) -> torch.Tensor:
    """Per-row causal candidate counts: verify row ``j`` of a request sees
    ``seq_lens[req] - (q_len_per_req - 1) + j`` columns."""
    if q_len_per_req == 1:
        return seq_lens
    offsets = torch.arange(
        1 - q_len_per_req, 1, device=seq_lens.device, dtype=torch.int32
    )
    return (seq_lens.unsqueeze(1) + offsets).reshape(-1)


def _gvr_decode_topk_via_prefill(
    logits: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    q_len_per_req: int,
    max_seq_len: int,
    out: torch.Tensor,
    deterministic: bool,
) -> torch.Tensor:
    """``gvr_decode_topk`` of a serving batch without a decode plan.

    GVR's decode plans follow the row count. This fallback uses prefill plans,
    keyed by the row count's tier and a power-of-two bucket of ``max_seq_len``.
    Once those plans are warm, new serving batch shapes need no decode-plan
    compilation. A startup that never reaches GVR may leave prefill plans
    unwarmed. Each row selects among its causal window ``[0, n)``: the same
    exact selection.
    """
    row_ends = causal_row_lengths(seq_lens, q_len_per_req).clamp_min(0)
    return gvr_prefill_topk(
        logits,
        torch.zeros_like(row_ends),
        row_ends,
        max_row_keys=max_seq_len,
        out=out,
        deterministic=deterministic,
    )


# A width past every plan GVR's prefill picks by row length: its power-of-two
# buckets stop at 32K, and BF16 rows strided past 64K take a 32-bit staging plan.
# Decode warms the prefill plans with the same width, so a role that also
# prefills compiles them once.
_GVR_PREFILL_WARMUP_COLUMNS = 1 << 20


def warmup_gvr_prefill_topk(
    topk: int,
    dtype: torch.dtype,
    device: torch.device,
    *,
    pdl: bool,
    deterministic: bool,
) -> None:
    """Warm the prefill and decode fallback plans for this K, score dtype and PDL mode.

    Args:
        topk: Number of selected elements per row.
        dtype: Logits score dtype (``torch.float32`` or ``torch.bfloat16``).
        device: Target CUDA device on which to allocate the workspace and compile.
        pdl: Whether to compile plans with Programmatic Dependent Launch enabled.
        deterministic: Compile deterministic FP32 plans with PDL disabled.

    Returns:
        None.
    """
    with torch.cuda.device(device):
        gvr_workspace(device)
        _gvr_host.warmup_prefill(
            topk,
            _GVR_PREFILL_WARMUP_COLUMNS,
            dtype=dtype,
            pdl=pdl,
            deterministic=deterministic,
        )


def gvr_prefill_topk(
    logits: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    *,
    max_row_keys: int,
    out: torch.Tensor,
    deterministic: bool,
) -> torch.Tensor:
    """Exact top-k of each prefill row's candidate range with the self-sampling GVR.

    Each row's selected values are exact; among keys tied at the threshold any
    may be selected in ordinary mode. Kernel warmup compiles every prefill
    plan GVR can pick: the plan follows the row count's tier and a power-of-two
    bucket of ``max_row_keys``, so later prefills do not compile.

    Args:
        logits: FP32 or BF16 ``[rows, columns]`` scores with unit column
            stride, a row stride divisible by 4 (FP32) or 8 (BF16) and a
            16-byte aligned base.
        row_starts: Contiguous int32 ``[rows]`` first candidate column.
        row_ends: Contiguous int32 ``[rows]`` end (exclusive) of the
            candidates, at most ``logits``' row stride.
        max_row_keys: The most candidates of any row; it picks the launch plan.
        out: Contiguous, 16-byte aligned int32 ``[rows, topk]`` output.
        deterministic: Match deterministic FP32 decode tie breaking and ordering.

    Returns:
        ``out``: each row's selected columns relative to its ``row_starts``.
        A row of at most ``topk`` candidates gets
        ``0 .. n - 1`` and then ``-1``.

    Raises:
        RuntimeError: Under CUDA graph capture, when no eager call has
            allocated the device's workspace; run one eager call (kernel
            warmup) before capture.
    """
    workspace = gvr_workspace(logits.device)
    pdl = pdl_enabled() and not deterministic
    if is_warming_up():
        warmup_gvr_prefill_topk(
            out.shape[1],
            logits.dtype,
            logits.device,
            pdl=pdl,
            deterministic=deterministic,
        )
    _gvr_host.run_prefill(
        logits,
        row_starts,
        row_ends,
        out,
        max_row_len=max_row_keys,
        deterministic=deterministic,
        sorting="ascending" if deterministic else None,
        pdl=pdl,
        workspace=workspace,
    )
    return out


_row_starts: dict[torch.device, list[torch.Tensor]] = {}


def _zero_row_starts(rows: int, device: torch.device) -> torch.Tensor:
    return grown_constant(
        _row_starts,
        device,
        rows,
        lambda size: torch.zeros(size, dtype=torch.int32, device=device),
    )


def gvr_index_candidates(
    logits: torch.Tensor,
    positions: torch.Tensor,
    lengths: torch.Tensor,
    causal_lens: torch.Tensor,
    *,
    page_size: int,
    topk: int,
    initial_tokens: int,
    local_tokens: int,
    scores_out: torch.Tensor | None,
    zero_scores_when_all_keys_fit: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select local offsets and return global positions and scores.

    The compact prefix of each row ends at its own local length. Only
    decode candidates may give zero scores to rows that fit K globally.
    """
    if initial_tokens or local_tokens:
        index_candidates.mask_index_scores(
            logits,
            positions,
            lengths,
            causal_lens,
            page_size,
            initial_tokens,
            local_tokens,
            mask_tail=False,
        )
    ends = lengths.reshape(-1)
    offsets = torch.empty(
        (logits.shape[0], topk), dtype=torch.int32, device=logits.device
    )
    gvr_prefill_topk(
        logits,
        _zero_row_starts(logits.shape[0], logits.device),
        ends,
        max_row_keys=logits.shape[1],
        out=offsets,
        deterministic=False,
    )
    return index_candidates.gather_index_candidates(
        offsets,
        logits,
        positions,
        page_size,
        lengths=lengths,
        global_lengths=causal_lens if zero_scores_when_all_keys_fit else None,
        scores_out=scores_out,
    )
