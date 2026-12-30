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

"""DSA top-k for AMD GFX950 with FlashInfer's tie order.

The scorers, selection kernels, launch plans and workspaces are those of
``sparse_mla``. The selections run with ``FLASHINFER_TIES``, which fills the
last places from the keys tied at the k-th score in the order of FlashInfer's
deterministic top-k, and one more launch puts each row in ascending position
order.
"""

from __future__ import annotations

from threading import Lock

import torch
from tokenspeed_kernel_amd._triton import triton
from tokenspeed_kernel_amd.ops.gfx950.attention.dsa.sparse_mla import (
    _MULTI_CTA_ONEBLOCK_MAX_COLS,
    _ONEBLOCK_DECODE_SHORT_MANUAL_MAX_COLS,
    _ONEBLOCK_RADIX_MAX_COLS,
    _PERSISTENT_BLOCK_N,
    _check_slot_order,
    _check_standard_decode_metadata,
    _check_standard_prefill_metadata,
    _check_standard_scorer_inputs,
    _check_topk_contract,
    _dsa_topk_plan,
    _fp8_rows_prefill_logits,
    _launch_dsa_topk_plan,
    _multi_cta_tiles_log2,
    _oneblock_launch_plan,
    _sort_topk_rows,
    _standard_decode_logits,
    _TopKLaunchPlan,
    _warm_prefill_topk,
    _whole_page_rows,
)

# The int32 walk over a row's tied keys (``_emit_flashinfer_ties``) ends here.
_MAX_ROW_KEYS = 2**30

_decode_topk_warmup_lock = Lock()


_warmed_decode_topk: set[
    tuple[torch.device, torch.dtype, int, int, int, int, int, int]
] = set()


def _launch_sorted_topk_plan(
    logits: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    *,
    block_table: torch.Tensor,
    block_table_cols: int,
    page_size: int,
    topk: int,
    q_len_per_req: int,
    is_decode: bool,
    plan: _TopKLaunchPlan,
    out: torch.Tensor,
    lens_out: torch.Tensor,
    compile_only: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    # A row of at most topk candidates selects them all, in order. The other
    # plans emit positions in no fixed order, and one more launch orders them.
    trivial = plan.kind == "trivial"
    _launch_dsa_topk_plan(
        logits,
        row_starts,
        row_ends,
        block_table=block_table if trivial else None,
        block_table_cols=block_table_cols if trivial else None,
        page_size=page_size,
        topk=topk,
        q_len_per_req=q_len_per_req,
        is_decode=is_decode,
        emit_positions=not (trivial and is_decode),
        flashinfer_ties=True,
        plan=plan,
        out=out,
        lens_out=lens_out,
        compile_only=compile_only,
    )
    if not trivial:
        _sort_topk_rows(
            out,
            block_table,
            row_starts,
            row_ends,
            block_table_cols=block_table_cols,
            page_size=page_size,
            topk=topk,
            q_len_per_req=q_len_per_req,
            is_decode=is_decode,
            compile_only=compile_only,
        )
    return out, lens_out


def _warm_decode_topk(
    logits: torch.Tensor,
    out: torch.Tensor,
    max_rows: int,
    max_cols: int,
    page_size: int,
    topk: int,
    q_len_per_req: int,
) -> None:
    # Take the first page width after each cutoff. Power-of-two widths bound
    # both persistent residency groups and the multi-CTA tile-count scan.
    cutoffs = {
        0,
        topk,
        _MULTI_CTA_ONEBLOCK_MAX_COLS,
        _ONEBLOCK_DECODE_SHORT_MANUAL_MAX_COLS,
        _ONEBLOCK_RADIX_MAX_COLS,
    }
    cutoff = _PERSISTENT_BLOCK_N
    while cutoff < max_cols:
        cutoffs.add(cutoff)
        cutoff *= 2
    variants: dict[tuple[_TopKLaunchPlan, int], tuple[int, int]] = {}
    for cutoff in sorted(cutoffs):
        cols = (cutoff // page_size + 1) * page_size
        if cols > max_cols:
            break
        for rows in range(q_len_per_req, max_rows + 1, q_len_per_req):
            plan = _dsa_topk_plan(rows, cols, topk, logits.device, is_decode=True)
            if plan.kind in ("multi-cta", "multi-cta-sampled") and page_size % 4:
                plan = _oneblock_launch_plan(cols, is_decode=True)
            tiles_log2 = (
                _multi_cta_tiles_log2(triton.cdiv(cols, plan.block_n))
                if plan.kind == "multi-cta"
                else 0
            )
            variants.setdefault((plan, tiles_log2), (rows, cols))

    # Reuse the scorer's buffers. The broadcast stride is unspecialized.
    logits = logits[:1, :1]
    out = out[:1]
    metadata = out[0, :2]
    for (plan, _), (rows, cols) in variants.items():
        # Mixed batches can shift input lengths and output lengths independently.
        offsets = (0, 1) if plan.kind in ("multi-cta", "multi-cta-sampled") else (0,)
        for row_offset in offsets:
            row_ends = metadata[row_offset:]
            for lens_offset in offsets:
                _launch_sorted_topk_plan(
                    logits.expand(rows, cols),
                    row_ends,
                    row_ends,
                    block_table=metadata[:1],
                    block_table_cols=cols // page_size,
                    page_size=page_size,
                    topk=topk,
                    q_len_per_req=q_len_per_req,
                    is_decode=True,
                    plan=plan,
                    out=out,
                    lens_out=metadata[lens_offset:],
                    compile_only=True,
                )


def _dsa_topk_indices(
    logits: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    *,
    topk: int,
    out: torch.Tensor,
    lens_out: torch.Tensor,
    block_table: torch.Tensor | None = None,
    page_size: int = 1,
    q_len_per_req: int = 1,
    warm_bounds: tuple[int, int] | None = None,
    warm_variants: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select each row's global slots (decode) or request-relative positions
    (prefill, without a ``block_table``), in ascending position order."""
    if block_table is None:
        is_decode = False
        block_table = row_starts
        block_table_cols = 0
        if warm_variants:
            _warm_prefill_topk(
                logits,
                row_starts,
                row_ends,
                topk=topk,
                out=out,
                lens_out=lens_out,
                page_size=page_size,
                q_len_per_req=q_len_per_req,
                emit_positions=True,
                flashinfer_ties=True,
            )
            _sort_topk_rows(
                out,
                block_table,
                row_starts,
                row_ends,
                block_table_cols=block_table_cols,
                page_size=page_size,
                topk=topk,
                q_len_per_req=q_len_per_req,
                is_decode=False,
                compile_only=True,
            )
    else:
        is_decode = True
        block_table_cols = block_table.shape[1]
        if warm_bounds is not None:
            max_requests, max_context = warm_bounds
            max_cols = triton.cdiv(max_context, page_size) * page_size
            # After prefill the draft can select one row per request even
            # when the dummy decode only selects the full verify window.
            with _decode_topk_warmup_lock:
                for warm_q_len in sorted({1, q_len_per_req}):
                    max_rows = max_requests * warm_q_len
                    key = (
                        logits.device,
                        logits.dtype,
                        max_rows,
                        max_cols,
                        page_size,
                        topk,
                        warm_q_len,
                        out.stride(0),
                    )
                    if key in _warmed_decode_topk:
                        continue
                    _warm_decode_topk(
                        logits, out, max_rows, max_cols, page_size, topk, warm_q_len
                    )
                    _warmed_decode_topk.add(key)

    rows, cols = logits.shape
    plan = _dsa_topk_plan(
        rows,
        cols,
        topk,
        logits.device,
        is_decode=is_decode,
    )
    if plan.kind in ("multi-cta", "multi-cta-sampled") and not _whole_page_rows(
        logits, page_size
    ):
        plan = _oneblock_launch_plan(cols, is_decode=is_decode)
    return _launch_sorted_topk_plan(
        logits,
        row_starts,
        row_ends,
        block_table=block_table,
        block_table_cols=block_table_cols,
        page_size=page_size,
        topk=topk,
        q_len_per_req=q_len_per_req,
        is_decode=is_decode,
        plan=plan,
        out=out,
        lens_out=lens_out,
        compile_only=False,
    )


def launch_gluon_dsa_decode_topk_flashinfer_gfx950(
    q: torch.Tensor,
    weights: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    *,
    page_size: int,
    topk: int,
    softmax_scale: float,
    q_len_per_req: int = 1,
    index_k_cache: torch.Tensor | None = None,
    q_scales: torch.Tensor | None = None,
    seq_lens_2d: torch.Tensor | None = None,
    plan: object | None = None,
    out: torch.Tensor | None = None,
    lens_out: torch.Tensor | None = None,
    slot_order: str,
    warm_bounds: tuple[int, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score the standard paged cache and return global top-k slots.

    ``slot_order`` is ``"selection"`` or ``"sorted"``. Both give each row's
    slots in ascending token position order.
    """
    del plan, seq_lens_2d
    _check_slot_order(slot_order)
    topk = int(topk)
    q_len_per_req = int(q_len_per_req)
    _check_topk_contract(topk)
    if not 1 <= q_len_per_req <= 8:
        raise ValueError(f"q_len_per_req must be in 1..8, got {q_len_per_req}")
    if index_k_cache is None:
        raise RuntimeError("standard-cache DSA scorer requires index_k_cache")
    _, page_stride_bytes, q_is_fp8 = _check_standard_scorer_inputs(
        q, q_scales, weights, index_k_cache, int(page_size)
    )
    _check_standard_decode_metadata(q, seq_lens, block_table, q_len_per_req)
    if out is None:
        out = torch.empty((q.shape[0], topk), dtype=torch.int32, device=q.device)
    if lens_out is None:
        lens_out = torch.empty((q.shape[0],), dtype=torch.int32, device=q.device)
    if q.shape[0] == 0:
        return out, lens_out

    max_candidates = int(block_table.shape[1]) * int(page_size)
    if max_candidates == 0:
        out.fill_(-1)
        lens_out.zero_()
        return out, lens_out
    logits = _standard_decode_logits(
        q,
        q_scales,
        index_k_cache,
        weights,
        seq_lens,
        block_table,
        page_size=int(page_size),
        page_stride_bytes=page_stride_bytes,
        q_is_fp8=q_is_fp8,
        softmax_scale=softmax_scale,
        q_len_per_req=q_len_per_req,
    )
    return _dsa_topk_indices(
        logits,
        seq_lens,
        seq_lens,
        block_table=block_table,
        page_size=int(page_size),
        topk=topk,
        q_len_per_req=q_len_per_req,
        out=out,
        lens_out=lens_out,
        warm_bounds=warm_bounds,
    )


def launch_gluon_dsa_prefill_topk_flashinfer_gfx950(
    q: torch.Tensor,
    weights: torch.Tensor,
    kv_workspace_slots: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    *,
    topk: int,
    softmax_scale: float,
    index_k_cache: torch.Tensor | None = None,
    page_size: int | None = None,
    index_k_fp8: torch.Tensor | None = None,
    index_k_scale: torch.Tensor | None = None,
    q_scales: torch.Tensor | None = None,
    max_logits_bytes: int | None = None,
    out: torch.Tensor | None = None,
    lens_out: torch.Tensor | None = None,
    warm_variants: bool = False,
    slot_order: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score workspace slots and return request-relative top-k positions.

    ``slot_order`` is ``"selection"`` or ``"sorted"``. Both give each row's
    ids in ascending order. ``warm_variants`` also compiles, without
    launching, the selection kernels other prefill batches pick (startup
    warmup). The multi-row scorer applies ``softmax_scale`` before the key
    scale and the ``standard`` leaf after it, so the two give the same score
    bits only where ``softmax_scale`` is a power of two, as it is for GLM-5.4.
    """
    del index_k_fp8, index_k_scale
    _check_slot_order(slot_order)
    topk = int(topk)
    _check_topk_contract(topk)
    if index_k_cache is None or page_size is None:
        raise RuntimeError("standard-cache DSA scorer requires cache and page_size")
    _, page_stride_bytes, _ = _check_standard_scorer_inputs(
        q, q_scales, weights, index_k_cache, int(page_size)
    )
    _check_standard_prefill_metadata(q, kv_workspace_slots, row_starts, row_ends)
    if out is None:
        out = torch.empty((q.shape[0], topk), dtype=torch.int32, device=q.device)
    if lens_out is None:
        lens_out = torch.empty((q.shape[0],), dtype=torch.int32, device=q.device)
    if q.shape[0] == 0:
        return out, lens_out
    workspace_rows = int(kv_workspace_slots.numel())
    if workspace_rows == 0:
        out.fill_(-1)
        lens_out.zero_()
        return out, lens_out
    if workspace_rows >= _MAX_ROW_KEYS:
        raise ValueError(
            f"a row holds fewer than {_MAX_ROW_KEYS} keys, got {workspace_rows}"
        )

    max_query_rows = q.shape[0]
    if max_logits_bytes is not None:
        max_query_rows = max(1, int(max_logits_bytes) // (max(workspace_rows, 1) * 4))
    for start in range(0, q.shape[0], max_query_rows):
        end = min(start + max_query_rows, q.shape[0])
        logits = _fp8_rows_prefill_logits(
            q[start:end],
            None if q_scales is None else q_scales[start:end],
            index_k_cache,
            weights[start:end],
            kv_workspace_slots,
            row_starts[start:end],
            row_ends[start:end],
            index_k_format="fp8_scaled",
            page_size=int(page_size),
            page_stride_bytes=page_stride_bytes,
            softmax_scale=softmax_scale,
            logits_width=workspace_rows,
            warm_relative=(),
        )
        _dsa_topk_indices(
            logits,
            row_starts[start:end],
            row_ends[start:end],
            topk=topk,
            out=out[start:end],
            lens_out=lens_out[start:end],
            warm_variants=warm_variants,
        )
    return out, lens_out
